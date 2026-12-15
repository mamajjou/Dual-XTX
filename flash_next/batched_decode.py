"""True Batched Multi-Sequence Decode (`B=2..8`) for Qwen3.8-Flash-Next on Dual RX 7900 XTX (`gfx1100`).

Eliminates sequential batch loops (`4 x T=1` -> single batched `T=B` 48-layer `@TinyJit` graph) by
combining already-batched dense kernels (`q8_gemv_t`, `hc_fused_decode`, `tq2_moe_decode`,
`gtt_allreduce_bf16`, `lm_head_q8_{argmax,topk}`) with `B`-indexed stateful RDNA3 kernels operating
over stacked `[max_slots, ...]` GPU arenas via `slot_ids[b]`:

  1. `batched_gdn_pre_decode`      -- B-indexed 4-tap conv1d + SiLU + f64 L2-Norm + softplus/sigmoid gates
  2. `batched_gdn_step`            -- B-indexed register-resident GDN update + f64 RMSNorm * sigmoid(z) (FP32/FP16)
  3. `batched_ple_conv_forward`    -- B-indexed Layer-1 PLE dilated 9-row FIFO conv1d (0 LDS, 0 BAR, 0 flat_load)
  4. `batched_qsa_prep_and_append` -- Per-seq pos/page_table RoPE + k8v4/T3-TCQ append (`wave_sum_f64`, 1-BAR FWHT)
  5. `batched_qsa_indexer_append_bf16` & `batched_qsa_indexer_q_prep_bf16` -- B-parallel BF16 indexer update
  6. `batched_qsa_indexer_bf16_topk` -- Dynamic bypass (`<=512` blocks/seq) + 0-LDS Wave32 pass1 + 8-bit radix pass2
  7. `batched_qsa_paged_decode_splitk` -- Per-seq page-table Split-K (`96 WGs` across 96 CUs) + 4-way f32x4 merge

Provides `BatchedDecodeExecutor(engine)` with both `decode_batch(...)` and `decode_step(...)` drop-in APIs.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.renderer import Estimates

from flash_next.drafters.base import VerifyOutcome
from flash_next.interfaces import SamplingParams, StepControl
from flash_next.kernels.compiler import (
  DEFAULT_ARCH,
  MAX_LDS_BYTES,
  RDNA3_PRELUDE,
  SUPPORTED_AMD_RELOCS,
  compile_and_inspect_gfx1100,
  get_device_arch,
  make_program_fxn,
)
from flash_next.kernels.gdn_kernels import _GDN_HEADER
from flash_next.kernels.gtt_hc import (
  gtt_allreduce_bf16,
  hc_fused_decode,
  hc_write_prefill,
  output_hc_collapse,
)
from flash_next.kernels.ple_kernels import (
  PLE_HC,
  PLE_HC_DIM,
  PLE_HIST_ROWS,
  PLE_N_EMBD,
  PLE_RMS_EPS,
  _PLE_HEADER,
  ple_iq4nl_dequant_and_forward_src,
  ple_iq4nl_dequant_and_proj,
)
from flash_next.kernels.q8_linear import (
  lm_head_q8_argmax,
  lm_head_q8_topk,
  q8_gemv_t,
  q8_gemv_t_fused3,
  q8_gemv_t_fused4,
  quantize_f32_to_q8_1,
)
from flash_next.kernels.qsa_kernels import (
  qsa_indexer_qk_proj_bf16,
  HEAD_DIM,
  IDX_BLOCK,
  IDX_KEY_DIM,
  IDX_Q_HEADS,
  IDX_TOP_K_BLOCKS,
  IDX_TOP_K_CELLS,
  K8V4_OFF_KQ,
  K8V4_OFF_KS,
  K8V4_OFF_VQ4,
  K8V4_PAGE_BYTES,
  KV_SEED_ROT,
  T3TCQ_OFF_K,
  T3TCQ_OFF_S,
  T3TCQ_OFF_V,
  T3TCQ_PAGE_BYTES,
  TCQ_ALPHA_K_DEFAULT,
  TCQ_ALPHA_V_DEFAULT,
  _QSA_HEADER,
  _decode_splitk_head_snippets,
  _swizzle_bitonic_512_c,
  get_tcq_codebook_tensors,
  qsa_decode_splitk_merge_src,
)
from flash_next.kernels.tq2_moe import (
  router_topk_group,
  shexp_decode,
  tq2_moe_decode,
)
from flash_next.loaders.gguf import ROLE_DOWN, ROLE_GATE


# ---------------------------------------------------------------------------
# 1. Batched GDN Stateful Kernels (`slot_ids[b]` -> stacked `[max_slots, ...]`)
# ---------------------------------------------------------------------------

def batched_gdn_pre_decode_src(
  B: int,
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence parallel GDN conv1d + SiLU + float64 L2-Norm + gates."""
  assert S == 128 and 1 <= B <= 32 and h_v % h_k == 0
  C = (2 * h_k + h_v) * S
  N_HEADS_TOTAL = 2 * h_k + h_v
  INV_SQRT_S = 1.0 / math.sqrt(float(S))
  kname = kernel_name or f"batched_gdn_pre_decode_b{B}_hk{h_k}_hv{h_v}"
  return _GDN_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    float* __restrict__ conv_state,
    const i32* __restrict__ slot_ids,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a) {{
  __attribute__((shared)) double smem[4];
  const u32 wgid     = wg_id();
  const u32 b        = wgid / {N_HEADS_TOTAL}u;
  const u32 head_idx = wgid % {N_HEADS_TOTAL}u;
  if (b >= {B}u) return;

  const u32 d    = tid();
  const u32 wave = d >> 5;
  const u32 lane = d & 31u;
  const i32 s_idx = slot_ids[b];

  const bool is_q = head_idx < {h_k}u;
  const bool is_k = (head_idx >= {h_k}u) && (head_idx < {2 * h_k}u);
  const u32  vh   = (head_idx >= {2 * h_k}u) ? (head_idx - {2 * h_k}u) : 0u;

  if (s_idx < 0) {{
    if (is_q) {{
      q_out[(u64)b * {h_k * S}ull + head_idx * {S}u + d] = 0.0f;
    }} else if (is_k) {{
      k_out[(u64)b * {h_k * S}ull + (head_idx - {h_k}u) * {S}u + d] = 0.0f;
    }} else {{
      v_out[(u64)b * {h_v * S}ull + vh * {S}u + d] = 0.0f;
      if (d == 0u) {{
        gate_out[(u64)b * {h_v}ull + vh] = 0.0f;
        beta_out[(u64)b * {h_v}ull + vh] = 0.0f;
      }}
    }}
    return;
  }}

  const u32 c = head_idx * {S}u + d;
  const u64 cs_base = ((u64)(u32)s_idx * {C}ull + (u64)c) * 3ull;
  const float s0 = conv_state[cs_base + 0u];
  const float s1 = conv_state[cs_base + 1u];
  const float s2 = conv_state[cs_base + 2u];
  const u64 cw_base = (u64)c * 4ull;
  const float w0 = conv_w[cw_base + 0u];
  const float w1 = conv_w[cw_base + 1u];
  const float w2 = conv_w[cw_base + 2u];
  const float w3 = conv_w[cw_base + 3u];

  const float x = qkv[(u64)b * {C}ull + c];
  const float conv_val = __builtin_fmaf(s0, w0, __builtin_fmaf(s1, w1, __builtin_fmaf(s2, w2, x * w3)));
  conv_state[cs_base + 0u] = s1;
  conv_state[cs_base + 1u] = s2;
  conv_state[cs_base + 2u] = x;

  const float y = gdn_silu(conv_val);
  if (is_q || is_k) {{
    double sq = (double)y * (double)y;
    sq += gdn_shfl_xor_f64(sq, 16u);
    sq += gdn_shfl_xor_f64(sq, 8u);
    sq += gdn_shfl_xor_f64(sq, 4u);
    sq += gdn_shfl_xor_f64(sq, 2u);
    sq += gdn_shfl_xor_f64(sq, 1u);
    if (lane == 0u) smem[wave] = sq;
    BAR();
    const double tot = smem[0] + smem[1] + smem[2] + smem[3];
    const float inv = (float)gdn_rsqrt_f64(tot + {eps!r});
    if (is_q) {{
      q_out[(u64)b * {h_k * S}ull + head_idx * {S}u + d] = y * inv * {INV_SQRT_S!r}f;
    }} else {{
      k_out[(u64)b * {h_k * S}ull + (head_idx - {h_k}u) * {S}u + d] = y * inv;
    }}
  }} else {{
    v_out[(u64)b * {h_v * S}ull + vh * {S}u + d] = y;
    if (d == 0u) {{
      const float ar = alpha_raw[(u64)b * {h_v}ull + vh] + dt_bias[vh];
      const float br = beta_raw[(u64)b * {h_v}ull + vh];
      gate_out[(u64)b * {h_v}ull + vh] = gdn_softplus(ar) * ssm_a[vh];
      beta_out[(u64)b * {h_v}ull + vh] = gdn_sigmoid(br);
    }}
  }}
}}
"""


def batched_gdn_step_src(
  B: int,
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  eps: float = 1e-6,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence parallel GDN recurrent state update (FP32 / FP16, 0 spills)."""
  assert S == 128 and 1 <= B <= 32 and h_v % h_k == 0 and state_dtype in ("fp32", "fp16")
  st_t = "float" if state_dtype == "fp32" else "f16"
  kname = kernel_name or f"batched_gdn_step_b{B}_hk{h_k}_hv{h_v}_{state_dtype}"

  def _ld_s(expr: str) -> str:
    return f"({expr})" if state_dtype == "fp32" else f"gdn_ld_f16(&({expr}))"

  def _st_s(lhs: str, rhs: str) -> str:
    return f"{lhs} = ({rhs});" if state_dtype == "fp32" else f"{lhs} = f32_to_f16_clamped({rhs});"

  def _off_blocks(base_ptr: str, init_off: str, row_fn) -> str:
    out = [f"{{ u64 gp_off = {init_off};"]
    for g in range(4):
      out.append('  asm volatile("" : "+v"(gp_off));')
      for r in range(8):
        out.append("  " + row_fn(g * 8 + r, f"{base_ptr}[gp_off + {r * 128}u]"))
      if g < 3:
        out.append("  gp_off += 1024u;")
    out.append("}")
    return "\n  ".join(out)

  load_lines = "float " + ", ".join(f"s{r}" for r in range(32)) + ";\n  " + _off_blocks(
    "state", "s_head + (u64)r0 * 128u + col",
    lambda idx, elem: f"s{idx} = {_ld_s(elem)};",
  )
  decay_kv_lines = "\n  ".join(
    f"s{r} *= g; kv = __builtin_fmaf(s{r}, sk[r0 + {r}u], kv);"
    for r in range(32)
  )
  upd_o_lines = "\n  ".join(
    f"s{r} = __builtin_fmaf(sk[r0 + {r}u], delta, s{r}); o_part = __builtin_fmaf(s{r}, sq[r0 + {r}u], o_part);"
    for r in range(32)
  )
  store_lines = _off_blocks(
    "state", "s_head + (u64)r0 * 128u + col",
    lambda idx, elem: _st_s(elem, f"s{idx}"),
  )

  return _GDN_HEADER + rf"""
KERNEL({kname}, 512)(
    float* __restrict__ y_out,
    {st_t}* __restrict__ state,
    const i32* __restrict__ slot_ids,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ z,
    const float* __restrict__ ssm_norm) {{
  __attribute__((shared)) float sk[128];
  __attribute__((shared)) float sq[128];
  __attribute__((shared)) float red_kv[4][128];
  __attribute__((shared)) float red_o[4][128];
  __attribute__((shared)) double smem_norm[4];

  const u32 wgid = wg_id();
  const u32 b    = wgid / {h_v}u;
  const u32 h    = wgid % {h_v}u;
  if (b >= {B}u) return;

  const u32 tidx = tid();
  const u32 col  = tidx & 127u;
  const u32 rg   = tidx >> 7;
  const u32 r0   = rg * 32u;
  const i32 s_idx = slot_ids[b];
  const u64 vh_off = (u64)b * {h_v * S}ull + (u64)h * {S}u + col;

  if (s_idx < 0) {{
    if (rg == 0u) y_out[vh_off] = 0.0f;
    return;
  }}

  const u32 qh = h % {h_k}u;
  if (tidx < {S}u) {{
    const u64 qk_off = (u64)b * {h_k * S}ull + (u64)qh * {S}u + tidx;
    sk[tidx] = k[qk_off];
    sq[tidx] = q[qk_off];
  }}
  BAR();

  const u64 s_head = ((u64)(u32)s_idx * {h_v}ull + (u64)h) * {S * S}ull;
  {load_lines}

  const float g = gdn_expf(gate[(u64)b * {h_v}ull + h]);
  const float bval = beta[(u64)b * {h_v}ull + h];

  float kv = 0.0f;
  {decay_kv_lines}
  red_kv[rg][col] = kv;
  BAR();

  const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
  const float delta = (v[vh_off] - kv_col) * bval;

  float o_part = 0.0f;
  {upd_o_lines}
  red_o[rg][col] = o_part;
  {store_lines}
  BAR();

  float oc = 0.0f;
  if (rg == 0u) {{
    oc = red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col];
    double s2 = (double)oc * (double)oc;
    s2 += gdn_shfl_xor_f64(s2, 16u);
    s2 += gdn_shfl_xor_f64(s2, 8u);
    s2 += gdn_shfl_xor_f64(s2, 4u);
    s2 += gdn_shfl_xor_f64(s2, 2u);
    s2 += gdn_shfl_xor_f64(s2, 1u);
    if ((col & 31u) == 0u) smem_norm[col >> 5] = s2;
  }}
  BAR();
  if (rg == 0u) {{
    const double tot = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
    const float inv = (float)gdn_rsqrt_f64(tot * (1.0 / 128.0) + {eps!r});
    y_out[vh_off] = oc * inv * ssm_norm[col] * gdn_sigmoid(z[vh_off]);
  }}
}}
"""


def batched_gdn_pre_decode(
  qkv: Tensor,
  conv_states: Tensor,
  slot_ids: Tensor,
  conv_w: Tensor,
  alpha_raw: Tensor,
  beta_raw: Tensor,
  dt_bias: Tensor,
  ssm_a: Tensor,
  *,
  h_k: int = 8,
  h_v: int = 24,
  eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Batched multi-sequence GDN pre-step indexing `conv_states [max_slots, C, 3]` via `slot_ids[B]`."""
  S = 128
  B = int(qkv.shape[0])
  C = (2 * h_k + h_v) * S
  max_slots = int(conv_states.shape[0])
  dev, arch = qkv.device, get_device_arch(qkv.device)
  kname = f"batched_gdn_pre_decode_b{B}_hk{h_k}_hv{h_v}"
  src = batched_gdn_pre_decode_src(B, h_k=h_k, h_v=h_v, S=S, eps=eps, kernel_name=kname)

  q_out = Tensor.empty(B * h_k * S, dtype=dtypes.float32, device=dev)
  k_out = Tensor.empty(B * h_k * S, dtype=dtypes.float32, device=dev)
  v_out = Tensor.empty(B * h_v * S, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(B * h_v, dtype=dtypes.float32, device=dev)
  beta_out = Tensor.empty(B * h_v, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=B * C * 14, mem=B * C * 20)
  prog = make_program_fxn(kname, src, B * (2 * h_k + h_v), 128, est, arch=arch)

  outs = q_out.custom_kernel(
    k_out, v_out, gate_out, beta_out, conv_states.reshape(-1),
    slot_ids.reshape(-1), qkv.reshape(-1), conv_w.reshape(-1),
    alpha_raw.reshape(-1), beta_raw.reshape(-1), dt_bias.reshape(-1), ssm_a.reshape(-1),
    fxn=prog,
  )
  return (
    outs[0].reshape(B, h_k, S),
    outs[1].reshape(B, h_k, S),
    outs[2].reshape(B, h_v, S),
    outs[3].reshape(B, h_v),
    outs[4].reshape(B, h_v),
    outs[5].reshape(max_slots, C, 3),
  )


def batched_gdn_step(
  states: Tensor,
  slot_ids: Tensor,
  q: Tensor,
  k: Tensor,
  v: Tensor,
  gate: Tensor,
  beta: Tensor,
  z: Tensor,
  ssm_norm: Tensor,
  *,
  h_k: int = 8,
  h_v: int = 24,
  eps: float = 1e-6,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
) -> Tuple[Tensor, Tensor]:
  """Batched multi-sequence GDN state update indexing `states [max_slots, h_v, 128, 128]` via `slot_ids[B]`."""
  S = 128
  B = int(v.shape[0])
  max_slots = int(states.shape[0])
  dev, arch = states.device, get_device_arch(states.device)
  kname = f"batched_gdn_step_b{B}_hk{h_k}_hv{h_v}_{state_dtype}"
  src = batched_gdn_step_src(B, h_k=h_k, h_v=h_v, S=S, eps=eps, state_dtype=state_dtype, kernel_name=kname)

  y_out = Tensor.empty(B * h_v * S, dtype=dtypes.float32, device=dev)
  eb = 4 if state_dtype == "fp32" else 2
  est = Estimates(ops=B * h_v * S * S * 6, mem=B * h_v * S * S * eb * 2)
  prog = make_program_fxn(kname, src, B * h_v, 512, est, arch=arch)

  outs = y_out.custom_kernel(
    states.reshape(-1), slot_ids.reshape(-1),
    q.reshape(-1), k.reshape(-1), v.reshape(-1), gate.reshape(-1), beta.reshape(-1),
    z.reshape(-1), ssm_norm.reshape(-1),
    fxn=prog,
  )
  return outs[0].reshape(B, h_v, S), outs[1].reshape(max_slots, h_v, S, S)


# ---------------------------------------------------------------------------
# 2. Batched Layer-1 PLE Dilated Conv Kernel (`slot_ids[b]` -> `[max_slots, 10240, 9]`)
# ---------------------------------------------------------------------------

def batched_ple_conv_forward_src(
  B: int,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence parallel Layer-1 PLE dilated 9-row conv1d + add3 (0 LDS, 0 BAR)."""
  assert 1 <= B <= 32
  wgs_per_tok = PLE_HC_DIM // 256  # 40
  kname = kernel_name or f"batched_ple_conv_forward_b{B}"
  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ out,
    float* __restrict__ hist,
    const i32* __restrict__ slot_ids,
    const float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ normalized,
    const u16* __restrict__ conv1d_f16) {{
  const u32 wgid = wg_id();
  const u32 b    = wgid / {wgs_per_tok}u;
  const u32 ch   = (wgid % {wgs_per_tok}u) * 256u + tid();
  if (b >= {B}u) return;

  const u64 off = (u64)b * {PLE_HC_DIM}ull + (u64)ch;
  const i32 s_idx = slot_ids[b];
  if (s_idx < 0) {{
    out[off] = hidden[off];
    return;
  }}

  const u64 hb = ((u64)(u32)s_idx * {PLE_HC_DIM}ull + (u64)ch) * {PLE_HIST_ROWS}ull;
  const float h0 = hist[hb + 0u], h1 = hist[hb + 1u], h2 = hist[hb + 2u];
  const float h3 = hist[hb + 3u], h4 = hist[hb + 4u], h5 = hist[hb + 5u];
  const float h6 = hist[hb + 6u], h7 = hist[hb + 7u], h8 = hist[hb + 8u];

  const u32x2 w_raw = *(const u32x2*)(conv1d_f16 + (u64)ch * 4ull);
  const float w0 = f16_to_f32(w_raw.x & 0xffffu);
  const float w1 = f16_to_f32(w_raw.x >> 16);
  const float w2 = f16_to_f32(w_raw.y & 0xffffu);
  const float w3 = f16_to_f32(w_raw.y >> 16);

  const float cur_n = normalized[off];
  const float conv_raw = __builtin_fmaf(w0, h0, __builtin_fmaf(w1, h3, __builtin_fmaf(w2, h6, w3 * cur_n)));
  out[off] = hidden[off] + gated[off] + ple_silu(conv_raw);

  hist[hb + 0u] = h1; hist[hb + 1u] = h2; hist[hb + 2u] = h3;
  hist[hb + 3u] = h4; hist[hb + 4u] = h5; hist[hb + 5u] = h6;
  hist[hb + 6u] = h7; hist[hb + 7u] = h8; hist[hb + 8u] = cur_n;
}}
"""


def batched_ple_iq4nl_dequant_and_forward(
  hidden: Tensor,
  hist_arena: Tensor,
  slot_ids: Tensor,
  w_norm_key: Tensor,
  w_norm_query: Tensor,
  w_norm_conv: Tensor,
  conv1d_f16: Tensor,
  *,
  raw_iq4nl: Tensor,
  w_key_bf16: Tensor,
  w_val_bf16: Tensor,
  eps: float = PLE_RMS_EPS,
) -> Tuple[Tensor, Tensor]:
  """Batched multi-sequence Layer-1 PLE forward indexing `hist_arena [max_slots, 10240, 9]` via `slot_ids[B]`."""
  B = int(hidden.shape[0])
  max_slots = int(hist_arena.shape[0])
  dev, arch = hidden.device, get_device_arch(hidden.device)
  proj_key, proj_value = ple_iq4nl_dequant_and_proj(raw_iq4nl, w_key_bf16, w_val_bf16)

  kname_ng = f"ple_iq4nl_dequant_and_forward_t{B}"
  src_ng = ple_iq4nl_dequant_and_forward_src(B, eps=eps, kernel_name=kname_ng)
  gated = Tensor.empty(B * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  normalized = Tensor.empty(B * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  est_ng = Estimates(ops=B * PLE_HC_DIM * 14, mem=B * PLE_HC_DIM * 16)
  ng_outs = gated.custom_kernel(
    normalized,
    proj_key.reshape(-1), proj_value.reshape(-1), hidden.reshape(-1),
    w_norm_key.reshape(-1), w_norm_query.reshape(-1), w_norm_conv.reshape(-1),
    fxn=make_program_fxn(kname_ng, src_ng, B * PLE_HC, 256, est_ng, arch=arch),
  )

  kname_c = f"batched_ple_conv_forward_b{B}"
  src_c = batched_ple_conv_forward_src(B, kernel_name=kname_c)
  out = Tensor.empty(B * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  est_c = Estimates(ops=B * PLE_HC_DIM * 12, mem=B * (PLE_HC_DIM * 16 + PLE_HC_DIM * PLE_HIST_ROWS * 8))
  c_outs = out.custom_kernel(
    hist_arena.reshape(-1), slot_ids.reshape(-1),
    hidden.reshape(-1), ng_outs[0], ng_outs[1], conv1d_f16.reshape(-1),
    fxn=make_program_fxn(kname_c, src_c, B * (PLE_HC_DIM // 256), 256, est_c, arch=arch),
  )
  return c_outs[0].reshape(B, PLE_HC_DIM), c_outs[1].reshape(max_slots, PLE_HC_DIM, PLE_HIST_ROWS)


# ---------------------------------------------------------------------------
# 3. Batched QSA Kernels (Prep/Append + Indexer Append/QPrep/TopK + Paged Split-K)
# ---------------------------------------------------------------------------

def batched_qsa_prep_and_append_k8v4_src(
  B: int,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence Q/K RMSNorm + YaRN RoPE + paged k8v4 append (guards pos<0 / seq_id<0)."""
  assert n_head % n_head_kv == 0 and B >= 1
  TOTAL_H = n_head + n_head_kv
  kname = kernel_name or f"batched_qsa_prep_and_append_k8v4_b{B}_h{n_head}_kv{n_head_kv}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    u8* __restrict__ kv_pool,
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ positions) {{
  __attribute__((shared)) double smem_d[8];
  __attribute__((shared)) float  buf_s[256];
  __attribute__((shared)) float  grp_max[8];

  const u32 idx = wg_id();
  const u32 t   = idx / {TOTAL_H}u;
  const u32 hi  = idx % {TOTAL_H}u;
  if (t >= {B}u) return;
  const u32 d    = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  const i32 pos  = positions[t];

  if (hi < {n_head}u) {{
    const u64 qo_base = ((u64)t * {n_head}ull + (u64)hi) * 256ull;
    if (pos < 0) {{
      q_out[qo_base + d] = 0.0f;
      gate_out[qo_base + d] = 0.0f;
      return;
    }}
    const u64 rope_off = (u64)pos * 32ull;
    const u64 qf_base = ((u64)t * {n_head}ull + (u64)hi) * 512ull;
    const float qv = q_full[qf_base + d];
    gate_out[qo_base + d] = q_full[qf_base + 256u + d];

    const double ws = wave_sum_f64((double)qv * (double)qv);
    if (lane == 0u) smem_d[wave] = ws;
    BAR();
    const double sum_sq = smem_d[0] + smem_d[1] + smem_d[2] + smem_d[3]
                        + smem_d[4] + smem_d[5] + smem_d[6] + smem_d[7];
    const float inv = (float)qsa_rsqrt_f64(sum_sq * (1.0 / 256.0) + {eps!r});
    buf_s[d] = qv * inv * w_q_norm[d];
    BAR();
    float out_v = buf_s[d];
    if (d < 32u) {{
      const float a = buf_s[d], b = buf_s[d + 32u];
      out_v = a * cos_tab[rope_off + d] - b * sin_tab[rope_off + d];
    }} else if (d < 64u) {{
      const u32 p = d - 32u;
      const float a = buf_s[p], b = buf_s[d];
      out_v = a * sin_tab[rope_off + p] + b * cos_tab[rope_off + p];
    }}
    q_out[qo_base + d] = out_v;
    return;
  }}

  if (pos < 0) return;
  const i32 seq_id = seq_ids[t];
  if (seq_id < 0) return;
  const u32 kvh = hi - {n_head}u;
  const i32 page_id = page_table[(u64)(u32)seq_id * {max_pages}ull + (u64)(pos >> 6)];
  if (page_id < 0) return;
  const u32 slot = (u32)(pos & 63);
  const u64 rope_off = (u64)pos * 32ull;
  u8* page_ptr = kv_pool + ((u64)page_id * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;

  const u64 kv_in_off = ((u64)t * {n_head_kv}ull + (u64)kvh) * 256ull;
  const float kv = k_in[kv_in_off + d];
  const double ws = wave_sum_f64((double)kv * (double)kv);
  if (lane == 0u) smem_d[wave] = ws;
  BAR();
  const double sum_sq = smem_d[0] + smem_d[1] + smem_d[2] + smem_d[3]
                      + smem_d[4] + smem_d[5] + smem_d[6] + smem_d[7];
  const float inv = (float)qsa_rsqrt_f64(sum_sq * (1.0 / 256.0) + {eps!r});
  buf_s[d] = kv * inv * w_k_norm[d];
  BAR();

  float k_rot = buf_s[d];
  if (d < 32u) {{
    const float a = buf_s[d], b = buf_s[d + 32u];
    k_rot = a * cos_tab[rope_off + d] - b * sin_tab[rope_off + d];
  }} else if (d < 64u) {{
    const u32 p = d - 32u;
    const float a = buf_s[p], b = buf_s[d];
    k_rot = a * sin_tab[rope_off + p] + b * cos_tab[rope_off + p];
  }}

  const float wmax = wave_max(__builtin_fabsf(k_rot));
  if (lane == 0u) grp_max[wave] = wmax;
  BAR();
  const u32 g64 = d >> 6;
  const float amax64 = __builtin_fmaxf(grp_max[g64 * 2u], grp_max[g64 * 2u + 1u]);
  const f16 ks_f16 = f32_to_f16_clamped(amax64 / 127.0f);
  const float ksf = (float)ks_f16;
  i32 kq = 0;
  if (ksf > 0.0f) {{
    kq = (i32)fast_rintf(k_rot / ksf);
    if (kq < -127) kq = -127;
    if (kq > 127)  kq = 127;
  }}
  ((i8*)(page_ptr + {K8V4_OFF_KQ}u))[(u64)slot * 256u + d] = (i8)kq;
  if ((d & 63u) == 0u) {{
    ((f16*)(page_ptr + {K8V4_OFF_KS}u))[(u64)slot * 4u + g64] = ks_f16;
  }}

  const float vr = fwht256_wg256_1bar(v_in[kv_in_off + d], buf_s, d);
  const float vmax = wave_max(__builtin_fabsf(vr));
  const f16 vd_f16 = f32_to_f16_clamped(vmax / 7.0f);
  const float vscale = (float)vd_f16;
  i32 vq = 8;
  if (vscale > 0.0f) {{
    vq = (i32)fast_rintf(vr / vscale) + 8;
    if (vq < 0)  vq = 0;
    if (vq > 15) vq = 15;
  }}
  const i32 vq_hi = shfl_xor_c_i32<16u>(vq);
  u8* vblk = page_ptr + {K8V4_OFF_VQ4}u + (u64)slot * 144u + (u64)wave * 18u;
  if (lane == 0u) {{
    const u16 bits = __builtin_bit_cast(u16, vd_f16);
    vblk[0] = (u8)(bits & 0xffu);
    vblk[1] = (u8)(bits >> 8);
  }}
  if (lane < 16u) {{
    vblk[2u + lane] = (u8)((vq & 0xf) | ((vq_hi & 0xf) << 4));
  }}
}}
"""


def batched_qsa_prep_and_append_t3tcq_src(
  B: int,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
  alpha_k: float = TCQ_ALPHA_K_DEFAULT,
  alpha_v: float = TCQ_ALPHA_V_DEFAULT,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence Q/K RMSNorm + YaRN RoPE + paged T3-TCQ append (guards pos<0 / seq_id<0)."""
  assert n_head % n_head_kv == 0 and B >= 1
  TOTAL_H = n_head + n_head_kv
  kname = kernel_name or f"batched_qsa_prep_and_append_t3tcq_b{B}_h{n_head}_kv{n_head_kv}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    u8* __restrict__ kv_pool,
    const float* __restrict__ q_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ positions,
    const float* __restrict__ cbk_g,
    const float* __restrict__ cbv_g) {{
  __attribute__((shared)) double smem_d[8];
  __attribute__((shared)) float  cbk_s[512];
  __attribute__((shared)) float  cbv_s[512];
  __attribute__((shared)) float  k_s[256];
  __attribute__((shared)) float  v_s[256];
  __attribute__((shared)) float  cost_s[4 * 512];
  __attribute__((shared)) float  cost_b_s[4 * 512];
  __attribute__((shared)) u8     bt_s[4 * 4096];
  __attribute__((shared)) u8     tcq_out_s[4 * 128];
  __attribute__((shared)) float  red_s[8];

  const u32 idx = wg_id();
  const u32 t   = idx / {TOTAL_H}u;
  const u32 hi  = idx % {TOTAL_H}u;
  if (t >= {B}u) return;
  const u32 d    = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  const i32 pos  = positions[t];

  if (hi < {n_head}u) {{
    const u64 qo_base = ((u64)t * {n_head}ull + (u64)hi) * 256ull;
    if (pos < 0) {{
      q_out[qo_base + d] = 0.0f;
      gate_out[qo_base + d] = 0.0f;
      return;
    }}
    const u64 rope_off = (u64)pos * 32ull;
    const u64 qf_base = ((u64)t * {n_head}ull + (u64)hi) * 512ull;
    const float qv = q_full[qf_base + d];
    gate_out[qo_base + d] = q_full[qf_base + 256u + d];

    const double ws = wave_sum_f64((double)qv * (double)qv);
    if (lane == 0u) smem_d[wave] = ws;
    BAR();
    const double sum_sq = smem_d[0] + smem_d[1] + smem_d[2] + smem_d[3]
                        + smem_d[4] + smem_d[5] + smem_d[6] + smem_d[7];
    const float inv = (float)qsa_rsqrt_f64(sum_sq * (1.0 / 256.0) + {eps!r});
    k_s[d] = qv * inv * w_q_norm[d];
    BAR();
    float out_v = k_s[d];
    if (d < 32u) {{
      const float a = k_s[d], b = k_s[d + 32u];
      out_v = a * cos_tab[rope_off + d] - b * sin_tab[rope_off + d];
    }} else if (d < 64u) {{
      const u32 p = d - 32u;
      const float a = k_s[p], b = k_s[d];
      out_v = a * sin_tab[rope_off + p] + b * cos_tab[rope_off + p];
    }}
    q_out[qo_base + d] = out_v;
    return;
  }}

  if (pos < 0) return;
  const i32 seq_id = seq_ids[t];
  if (seq_id < 0) return;
  const u32 kvh = hi - {n_head}u;
  const i32 page_id = page_table[(u64)(u32)seq_id * {max_pages}ull + (u64)(pos >> 6)];
  if (page_id < 0) return;
  const u32 slot = (u32)(pos & 63);
  const u64 rope_off = (u64)pos * 32ull;
  u8* page_ptr = kv_pool + ((u64)page_id * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;

  cbk_s[d] = cbk_g[d]; cbk_s[d + 256u] = cbk_g[d + 256u];
  cbv_s[d] = cbv_g[d]; cbv_s[d + 256u] = cbv_g[d + 256u];

  const u64 kv_in_off = ((u64)t * {n_head_kv}ull + (u64)kvh) * 256ull;
  const float kv = k_in[kv_in_off + d];
  const double ws = wave_sum_f64((double)kv * (double)kv);
  if (lane == 0u) smem_d[wave] = ws;
  BAR();
  const double sum_sq = smem_d[0] + smem_d[1] + smem_d[2] + smem_d[3]
                      + smem_d[4] + smem_d[5] + smem_d[6] + smem_d[7];
  const float inv = (float)qsa_rsqrt_f64(sum_sq * (1.0 / 256.0) + {eps!r});
  k_s[d] = kv * inv * w_k_norm[d];
  BAR();

  float k_rot = k_s[d];
  if (d < 32u) {{
    const float a = k_s[d], b = k_s[d + 32u];
    k_rot = a * cos_tab[rope_off + d] - b * sin_tab[rope_off + d];
  }} else if (d < 64u) {{
    const u32 p = d - 32u;
    const float a = k_s[p], b = k_s[d];
    k_rot = a * sin_tab[rope_off + p] + b * cos_tab[rope_off + p];
  }}
  BAR();

  const bool neg = kv_sgn(d, {KV_SEED_ROT}u);
  const float kf = fwht256_wg256_1bar(neg ? -k_rot : k_rot, k_s, d);
  const float vf = fwht256_wg256_1bar(neg ? -v_in[kv_in_off + d] : v_in[kv_in_off + d], v_s, d);
  BAR();
  k_s[d] = kf;
  v_s[d] = vf;
  BAR();

  u8* kq_dst   = page_ptr + {T3TCQ_OFF_K}u + (u64)slot * 104u;
  u8* vq_dst   = page_ptr + {T3TCQ_OFF_V}u + (u64)slot * 104u;
  float* s_dst = (float*)(page_ptr + {T3TCQ_OFF_S}u) + (u64)slot * 4u;
  tcq_encode_4groups_paged(k_s, v_s, kq_dst, vq_dst, s_dst,
                           cbk_s, cbv_s, {alpha_k!r}f, {alpha_v!r}f,
                           cost_s, cost_b_s, bt_s, tcq_out_s, red_s, d);
}}
"""


def batched_qsa_prep_and_append(
  q_full: Tensor,
  k_in: Tensor,
  v_in: Tensor,
  kv_pool: Tensor,
  w_q_norm: Tensor,
  w_k_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  page_tables: Tensor,
  seq_ids: Tensor,
  positions: Tensor,
  *,
  codec: Literal["k8v4", "t3tcq"] = "k8v4",
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
  alpha_k: float = TCQ_ALPHA_K_DEFAULT,
  alpha_v: float = TCQ_ALPHA_V_DEFAULT,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Batched multi-seq QSA prep+append dispatching `k8v4` or `t3tcq` with `pos<0`/`seq_id<0` safety."""
  B = int(q_full.shape[0])
  dev, arch = q_full.device, get_device_arch(q_full.device)
  q_out = Tensor.empty(B * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(B * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  if codec == "k8v4":
    kname = f"batched_qsa_prep_and_append_k8v4_b{B}_h{n_head}_kv{n_head_kv}"
    src = batched_qsa_prep_and_append_k8v4_src(
      B, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, eps=eps, kernel_name=kname,
    )
    est = Estimates(ops=B * (n_head + n_head_kv) * 2048, mem=B * (n_head + n_head_kv) * 2048)
    outs = q_out.custom_kernel(
      gate_out, kv_pool.reshape(-1),
      q_full.reshape(-1), k_in.reshape(-1), v_in.reshape(-1),
      w_q_norm.reshape(-1), w_k_norm.reshape(-1),
      cos_tab.reshape(-1), sin_tab.reshape(-1),
      page_tables.reshape(-1), seq_ids.reshape(-1), positions.reshape(-1),
      fxn=make_program_fxn(kname, src, B * (n_head + n_head_kv), 256, est, arch=arch),
    )
  elif codec == "t3tcq":
    cbk, cbv = get_tcq_codebook_tensors(dev)
    kname = f"batched_qsa_prep_and_append_t3tcq_b{B}_h{n_head}_kv{n_head_kv}"
    src = batched_qsa_prep_and_append_t3tcq_src(
      B, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, eps=eps,
      alpha_k=alpha_k, alpha_v=alpha_v, kernel_name=kname,
    )
    est = Estimates(ops=B * (n_head + n_head_kv) * 16384, mem=B * (n_head + n_head_kv) * 4096)
    outs = q_out.custom_kernel(
      gate_out, kv_pool.reshape(-1),
      q_full.reshape(-1), k_in.reshape(-1), v_in.reshape(-1),
      w_q_norm.reshape(-1), w_k_norm.reshape(-1),
      cos_tab.reshape(-1), sin_tab.reshape(-1),
      page_tables.reshape(-1), seq_ids.reshape(-1), positions.reshape(-1),
      cbk.reshape(-1), cbv.reshape(-1),
      fxn=make_program_fxn(kname, src, B * (n_head + n_head_kv), 256, est, arch=arch),
    )
  else:
    raise ValueError(f"Unsupported KV codec: {codec!r}")
  return outs[0].reshape(B, n_head, HEAD_DIM), outs[1].reshape(B, n_head, HEAD_DIM), outs[2].reshape(kv_pool.shape)


def batched_qsa_indexer_append_bf16_src(
  B: int,
  eps: float = 1e-6,
  max_blocks: int = 8192,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence parallel QSA BF16 indexer append (`slot_ids[b]`, `positions[b]`)."""
  assert B >= 1 and max_blocks >= 1
  kname = kernel_name or f"batched_qsa_indexer_append_bf16_b{B}_mb{max_blocks}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ idx_pooled_bf16,
    float* __restrict__ idx_tail,
    float* __restrict__ idx_dead,
    const i32* __restrict__ slot_ids,
    const float* __restrict__ idx_raw,
    const float* __restrict__ w_idx_k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions) {{
  __attribute__((shared)) double s_mean[128];
  __attribute__((shared)) double s_red[4];
  __attribute__((shared)) float  s_row[128];

  const u32 b = wg_id();
  if (b >= {B}u) return;
  const i32 s_idx = slot_ids[b];
  const i32 pos   = positions[b];
  if (s_idx < 0 || pos < 0) return;

  const u32 d    = tid();
  const u32 wave = d >> 5;
  const u32 lane = lane_id();
  const u32 slot = (u32)(pos & 3);
  const float rval = idx_raw[(u64)b * 128ull + d];

  const u64 p_base = (u64)(u32)s_idx * {max_blocks}ull * 128ull;
  const u64 t_base = (u64)(u32)s_idx * 3ull * 128ull;
  const u64 d_base = (u64)(u32)s_idx * 128ull;

  if (slot < 3u) {{
    idx_tail[t_base + (u64)slot * 128u + d] = rval;
  }}

  if (pos == 0) {{
    const double ws = wave_sum_f64((double)rval * (double)rval);
    if (lane == 0u) s_red[wave] = ws;
    BAR();
    const double inv = qsa_rsqrt_f64((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0 / 128.0) + {eps!r});
    float y = (float)((double)rval * inv * (double)w_idx_k_norm[d]);
    if (d < 64u) y *= cos_tab[d & 31u];
    idx_dead[d_base + d] = y;
    idx_pooled_bf16[p_base + d] = f32_to_bf16_bits(y);
  }}

  if (slot == 3u) {{
    const double m = ((double)idx_tail[t_base + 0u * 128u + d]
                    + (double)idx_tail[t_base + 1u * 128u + d]
                    + (double)idx_tail[t_base + 2u * 128u + d]
                    + (double)rval) * 0.25;
    s_mean[d] = m;
    const double ws = wave_sum_f64(m * m);
    if (lane == 0u) s_red[wave] = ws;
    BAR();
    const double inv = qsa_rsqrt_f64((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0 / 128.0) + {eps!r});
    s_row[d] = (float)(s_mean[d] * inv * (double)w_idx_k_norm[d]);
    BAR();

    const u32 blk = (u32)(pos >> 2);
    const u64 toff = (u64)(blk * 4u) * 32ull;
    float out_v = s_row[d];
    if (d < 32u) {{
      const float a = s_row[d], bv = s_row[d + 32u];
      out_v = a * cos_tab[toff + d] - bv * sin_tab[toff + d];
    }} else if (d < 64u) {{
      const u32 p = d - 32u;
      const float a = s_row[p], bv = s_row[d];
      out_v = a * sin_tab[toff + p] + bv * cos_tab[toff + p];
    }}
    if (blk < {max_blocks}u) {{
      idx_pooled_bf16[p_base + (u64)blk * 128ull + d] = f32_to_bf16_bits(out_v);
    }}
    if ((blk + 1u) < {max_blocks}u) {{
      idx_pooled_bf16[p_base + (u64)(blk + 1u) * 128ull + d] = f32_to_bf16_bits(idx_dead[d_base + d]);
    }}
  }}
}}
"""


def batched_qsa_indexer_append_bf16(
  idx_pooled_arena: Tensor,
  idx_tail_arena: Tensor,
  idx_dead_arena: Tensor,
  slot_ids: Tensor,
  idx_raw: Tensor,
  w_idx_k_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  positions: Tensor,
  *,
  eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Batched B-sequence QSA indexer pool update over stacked `[max_slots, max_blocks, 128]` arenas."""
  B = int(idx_raw.shape[0])
  max_slots = int(idx_pooled_arena.shape[0])
  max_blocks = int(idx_pooled_arena.shape[1])
  dev, arch = idx_raw.device, get_device_arch(idx_raw.device)
  kname = f"batched_qsa_indexer_append_bf16_b{B}_mb{max_blocks}"
  src = batched_qsa_indexer_append_bf16_src(B, eps=eps, max_blocks=max_blocks, kernel_name=kname)
  est = Estimates(ops=B * 2048, mem=B * 1024)
  outs = idx_pooled_arena.reshape(-1).custom_kernel(
    idx_tail_arena.reshape(-1), idx_dead_arena.reshape(-1),
    slot_ids.reshape(-1), idx_raw.reshape(-1), w_idx_k_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1), positions.reshape(-1),
    fxn=make_program_fxn(kname, src, B, 128, est, arch=arch),
  )
  return (
    outs[0].reshape(max_slots, max_blocks, IDX_KEY_DIM),
    outs[1].reshape(max_slots, 3, IDX_KEY_DIM),
    outs[2].reshape(max_slots, IDX_KEY_DIM),
  )


def batched_qsa_indexer_q_prep_bf16_src(
  B: int,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence QSA query RMSNorm + YaRN RoPE -> BF16 (safe on pos<0)."""
  assert B >= 1
  kname = kernel_name or f"batched_qsa_indexer_q_prep_bf16_b{B}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ q_idx_bf16,
    const float* __restrict__ q_idx_in,
    const float* __restrict__ w_idx_q_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions) {{
  __attribute__((shared)) double smem_d[4];
  __attribute__((shared)) float  s_row[128];

  const u32 idx  = wg_id();
  const u32 t    = idx >> 2;
  const u32 h    = idx & 3u;
  if (t >= {B}u) return;
  const u32 d    = tid();
  const u32 wave = d >> 5;
  const u32 lane = lane_id();
  const u64 off  = ((u64)t * 4ull + (u64)h) * 128ull;
  const i32 pos  = positions[t];
  if (pos < 0) {{
    q_idx_bf16[off + d] = 0u;
    return;
  }}

  const float x  = q_idx_in[off + d];
  const double ws = wave_sum_f64((double)x * (double)x);
  if (lane == 0u) smem_d[wave] = ws;
  BAR();
  const double inv_rms = qsa_rsqrt_f64((smem_d[0] + smem_d[1] + smem_d[2] + smem_d[3]) * (1.0 / 128.0) + {eps!r});
  s_row[d] = x * (float)inv_rms * w_idx_q_norm[d];
  BAR();

  const u64 toff = (u64)pos * 32ull;
  float out_v = s_row[d];
  if (d < 32u) {{
    const float a = s_row[d], b = s_row[d + 32u];
    out_v = a * cos_tab[toff + d] - b * sin_tab[toff + d];
  }} else if (d < 64u) {{
    const u32 p = d - 32u;
    const float a = s_row[p], b = s_row[d];
    out_v = a * sin_tab[toff + p] + b * cos_tab[toff + p];
  }}
  q_idx_bf16[off + d] = f32_to_bf16_bits(out_v);
}}
"""


def batched_qsa_indexer_q_prep_bf16(
  q_idx_in: Tensor,
  w_idx_q_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  positions: Tensor,
  *,
  eps: float = 1e-6,
) -> Tensor:
  """Batched B-sequence indexer query RMSNorm + YaRN RoPE -> BF16 [B, 4, 128]."""
  B = int(q_idx_in.shape[0])
  dev, arch = q_idx_in.device, get_device_arch(q_idx_in.device)
  kname = f"batched_qsa_indexer_q_prep_bf16_b{B}"
  src = batched_qsa_indexer_q_prep_bf16_src(B, eps=eps, kernel_name=kname)
  out = Tensor.empty(B * IDX_Q_HEADS * IDX_KEY_DIM, dtype=dtypes.uint16, device=dev)
  est = Estimates(ops=B * 4096, mem=B * 3072)
  return out.custom_kernel(
    q_idx_in.reshape(-1), w_idx_q_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1), positions.reshape(-1),
    fxn=make_program_fxn(kname, src, B * IDX_Q_HEADS, 128, est, arch=arch),
  )[0].reshape(B, IDX_Q_HEADS, IDX_KEY_DIM)


def batched_qsa_indexer_fast_bypass_src(
  B: int,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence zero-compute bypass when total_blocks <= 512 (0 LDS, 0 BAR)."""
  assert B >= 1
  kname = kernel_name or f"batched_qsa_indexer_fast_bypass_b{B}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    i32* __restrict__ selected_ids,
    i32* __restrict__ selected_blocks,
    i32* __restrict__ selected_counts,
    const i32* __restrict__ slot_ids,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  const u32 q = wg_id();
  if (q >= {B}u) return;
  const u32 t = tid();
  const i32 s_idx = slot_ids[q];
  const i32 pq = query_positions[q];
  const i32 total_blocks = total_blocks_dev[q];
  const i32 n_causal = (s_idx >= 0 && pq >= 0 && total_blocks > 0) ? ((pq >> 2) + 1) : 0;
  const i32 n_valid  = (n_causal < total_blocks) ? n_causal : ((total_blocks > 0) ? total_blocks : 0);
  const i32 width    = (n_valid < 512) ? n_valid : 512;

  const u64 blk_out = (u64)q * 512ull;
  const u64 id_out  = (u64)q * 2048ull;
  const i32 b0 = ((i32)(2u * t) < width) ? (i32)(2u * t) : -1;
  const i32 b1 = ((i32)(2u * t + 1u) < width) ? (i32)(2u * t + 1u) : -1;
  selected_blocks[blk_out + 2u * t]      = b0;
  selected_blocks[blk_out + 2u * t + 1u] = b1;
  #pragma unroll
  for (u32 c = 0u; c < 4u; ++c) {{
    selected_ids[id_out + (2u * t) * 4u + c]      = (b0 >= 0 && b0 * 4 + (i32)c <= pq) ? (b0 * 4 + (i32)c) : -1;
    selected_ids[id_out + (2u * t + 1u) * 4u + c] = (b1 >= 0 && b1 * 4 + (i32)c <= pq) ? (b1 * 4 + (i32)c) : -1;
  }}
  if (t == 0u) {{
    i32 cnt = 0;
    if (width > 0) {{
      const i32 tail_blk = pq >> 2;
      const i32 rem = (pq + 1) & 3;
      cnt = ((width - 1) == tail_blk && rem != 0) ? ((width - 1) * 4 + rem) : (width * 4);
    }}
    selected_counts[q] = cnt;
  }}
}}
"""


def batched_qsa_indexer_bf16_decode_pass1_src(
  B: int,
  idx_max_blocks: int,
  n_stripes: int,
  stripe_blocks: int,
  arena_stride_blocks: int,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence 0-LDS Wave32 BF16 indexer Pass 1 over stacked `[max_slots, ...]` arena."""
  assert B >= 1 and idx_max_blocks >= 1 and n_stripes >= 1 and stripe_blocks >= 4 and stripe_blocks % 4 == 0
  kname = kernel_name or f"batched_qsa_indexer_bf16_decode_pass1_b{B}_mb{idx_max_blocks}_s{n_stripes}_sb{stripe_blocks}_as{arena_stride_blocks}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ scores_out,
    const u16* __restrict__ idx_pooled_bf16,
    const u16* __restrict__ q_idx_bf16,
    const float* __restrict__ idx_dead,
    const i32* __restrict__ slot_ids,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  const u32 wgid = wg_id();
  const u32 b_seq = wgid / {n_stripes}u;
  const u32 st    = wgid % {n_stripes}u;
  if (b_seq >= {B}u) return;

  const i32 s_idx = slot_ids[b_seq];
  const i32 total_blocks = total_blocks_dev[b_seq];
  if (s_idx < 0 || total_blocks <= 512) return;
  const i32 pq = query_positions[b_seq];
  if (pq < 0) return;

  const i32 tail_b = pq >> 2;
  const i32 n_valid = (tail_b + 1 < total_blocks) ? (tail_b + 1) : total_blocks;
  const i32 b_start = (i32)(st * {stripe_blocks}u);
  const i32 b_end_raw = b_start + {stripe_blocks};
  const i32 b_end = (b_end_raw < n_valid) ? b_end_raw : n_valid;
  if (b_start >= b_end) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id();
  const u64 q_base = (u64)b_seq * 4ull * 128ull;
  const u32x2 qb0 = *(const u32x2*)(q_idx_bf16 + q_base + 0u * 128u + lane * 4u);
  const u32x2 qb1 = *(const u32x2*)(q_idx_bf16 + q_base + 1u * 128u + lane * 4u);
  const u32x2 qb2 = *(const u32x2*)(q_idx_bf16 + q_base + 2u * 128u + lane * 4u);
  const u32x2 qb3 = *(const u32x2*)(q_idx_bf16 + q_base + 3u * 128u + lane * 4u);
  const float q0a = bf16_to_f32(qb0.x), q0b = bf16_to_f32(qb0.x >> 16), q0c = bf16_to_f32(qb0.y), q0d = bf16_to_f32(qb0.y >> 16);
  const float q1a = bf16_to_f32(qb1.x), q1b = bf16_to_f32(qb1.x >> 16), q1c = bf16_to_f32(qb1.y), q1d = bf16_to_f32(qb1.y >> 16);
  const float q2a = bf16_to_f32(qb2.x), q2b = bf16_to_f32(qb2.x >> 16), q2c = bf16_to_f32(qb2.y), q2d = bf16_to_f32(qb2.y >> 16);
  const float q3a = bf16_to_f32(qb3.x), q3b = bf16_to_f32(qb3.x >> 16), q3c = bf16_to_f32(qb3.y), q3d = bf16_to_f32(qb3.y >> 16);

  const bool has_tail = (((pq + 1) & 3) != 0);
  const u64 p_base = (u64)(u32)s_idx * {arena_stride_blocks}ull * 128ull;
  const u64 d_base = (u64)(u32)s_idx * 128ull;
  float ds = 0.0f;
  if (has_tail && tail_b >= b_start && tail_b < b_end) {{
    const f32x4 dv = ld_f32x4(idx_dead + d_base + lane * 4u);
    const float dd0 = wave_sum(q0a*dv.x + q0b*dv.y + q0c*dv.z + q0d*dv.w);
    const float dd1 = wave_sum(q1a*dv.x + q1b*dv.y + q1c*dv.z + q1d*dv.w);
    const float dd2 = wave_sum(q2a*dv.x + q2b*dv.y + q2c*dv.z + q2d*dv.w);
    const float dd3 = wave_sum(q3a*dv.x + q3b*dv.y + q3c*dv.z + q3d*dv.w);
    ds = ((dd0 > 0.0f) ? dd0 : 0.0f) + ((dd1 > 0.0f) ? dd1 : 0.0f)
       + ((dd2 > 0.0f) ? dd2 : 0.0f) + ((dd3 > 0.0f) ? dd3 : 0.0f) + 1e9f;
  }}

  const u64 sc_base = (u64)b_seq * {idx_max_blocks}ull;
  #pragma nounroll
  for (i32 b = b_start + (i32)wave; b < b_end; b += 4) {{
    const u32x2 kv = *(const u32x2*)(idx_pooled_bf16 + p_base + (u64)b * 128ull + lane * 4u);
    const float k0 = bf16_to_f32(kv.x), k1 = bf16_to_f32(kv.x >> 16);
    const float k2 = bf16_to_f32(kv.y), k3 = bf16_to_f32(kv.y >> 16);
    const float d0 = wave_sum(q0a*k0 + q0b*k1 + q0c*k2 + q0d*k3);
    const float d1 = wave_sum(q1a*k0 + q1b*k1 + q1c*k2 + q1d*k3);
    const float d2 = wave_sum(q2a*k0 + q2b*k1 + q2c*k2 + q2d*k3);
    const float d3 = wave_sum(q3a*k0 + q3b*k1 + q3c*k2 + q3d*k3);
    if (lane == 0u) {{
      float sc = ((d0 > 0.0f) ? d0 : 0.0f) + ((d1 > 0.0f) ? d1 : 0.0f)
               + ((d2 > 0.0f) ? d2 : 0.0f) + ((d3 > 0.0f) ? d3 : 0.0f);
      if (has_tail && b == tail_b) sc = ds;
      scores_out[sc_base + (u64)b] = sc;
    }}
  }}
}}
"""


def batched_qsa_indexer_bf16_dense_topk_pass2_src(
  B: int,
  idx_max_blocks: int,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence exact 8-bit radix top-512 + tie-break + 512 swizzle-bitonic sort."""
  assert B >= 1 and idx_max_blocks >= 1
  kname = kernel_name or f"batched_qsa_indexer_bf16_dense_topk_pass2_b{B}_mb{idx_max_blocks}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    i32* __restrict__ selected_ids,
    i32* __restrict__ selected_blocks,
    i32* __restrict__ selected_counts,
    const float* __restrict__ scores_in,
    const i32* __restrict__ slot_ids,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  __attribute__((shared)) u32 s_hist[256];
  __attribute__((shared)) u32 s_wsum[8];
  __attribute__((shared)) u32 s_wsum2[8];
  __attribute__((shared)) i32 win_blk[512];
  __attribute__((shared)) u32 s_found_bin;
  __attribute__((shared)) u32 s_found_exc;
  __attribute__((shared)) u32 s_cgt;
  __attribute__((shared)) u32 s_ceq;

  const u32 q = wg_id();
  if (q >= {B}u) return;
  const u32 t = tid(), wave = t >> 5, lane = lane_id();
  const i32 s_idx = slot_ids[q];
  const i32 pq = query_positions[q];
  const i32 total_blocks = total_blocks_dev[q];
  const i32 n_causal = (s_idx >= 0 && pq >= 0 && total_blocks > 0) ? ((pq >> 2) + 1) : 0;
  const i32 n_valid  = (n_causal < total_blocks) ? n_causal : ((total_blocks > 0) ? total_blocks : 0);
  const i32 width    = (n_valid < 512) ? n_valid : 512;

  const u64 blk_out = (u64)q * 512ull;
  const u64 id_out  = (u64)q * 2048ull;

  if (n_valid <= 512) {{
    const i32 b0 = ((i32)(2u * t) < n_valid) ? (i32)(2u * t) : -1;
    const i32 b1 = ((i32)(2u * t + 1u) < n_valid) ? (i32)(2u * t + 1u) : -1;
    selected_blocks[blk_out + 2u * t]      = b0;
    selected_blocks[blk_out + 2u * t + 1u] = b1;
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {{
      selected_ids[id_out + (2u * t) * 4u + c]      = (b0 >= 0 && b0 * 4 + (i32)c <= pq) ? (b0 * 4 + (i32)c) : -1;
      selected_ids[id_out + (2u * t + 1u) * 4u + c] = (b1 >= 0 && b1 * 4 + (i32)c <= pq) ? (b1 * 4 + (i32)c) : -1;
    }}
    if (t == 0u) {{
      i32 cnt = 0;
      if (n_valid > 0) {{
        const i32 tail_blk = pq >> 2;
        const i32 rem = (pq + 1) & 3;
        cnt = ((n_valid - 1) == tail_blk && rem != 0) ? ((n_valid - 1) * 4 + rem) : (n_valid * 4);
      }}
      selected_counts[q] = cnt;
    }}
    return;
  }}

  const float* sc_row = scores_in + (u64)q * {idx_max_blocks}ull;
  s_hist[t] = 0u;
  win_blk[t] = 0x7fffffff;
  win_blk[t + 256u] = 0x7fffffff;
  BAR();

  u32 thr = 0u, mask = 0u, need = (u32)width;
  #pragma nounroll
  for (u32 pass = 0u; pass < 4u; ++pass) {{
    const u32 shift = 24u - pass * 8u;
    for (u32 i = t; i < (u32)n_valid; i += 256u) {{
      const u32 k = order_key_f32(sc_row[i]);
      if ((k & mask) == thr) {{
        __atomic_fetch_add(&s_hist[(k >> shift) & 0xffu], 1u, __ATOMIC_RELAXED);
      }}
    }}
    BAR();
    const u32 bin_id = 255u - t;
    const u32 c = s_hist[bin_id];
    s_hist[bin_id] = 0u;
    const u32 wp = wave_inc_scan_u32(c, lane);
    if (lane == 31u) s_wsum[wave] = wp;
    BAR();
    u32 prev = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) prev += s_wsum[w]; }}
    const u32 inc = prev + wp, exc = inc - c;
    if (exc < need && inc >= need) {{ s_found_bin = bin_id; s_found_exc = exc; }}
    BAR();
    thr  |= (s_found_bin << shift);
    mask |= (0xffu << shift);
    need -= s_found_exc;
  }}

  u32 gt = 0u, eq = 0u;
  for (u32 i = t; i < (u32)n_valid; i += 256u) {{
    const u32 k = order_key_f32(sc_row[i]);
    if (k > thr) ++gt;
    else if (k == thr) ++eq;
  }}
  const u32 wgt = wave_inc_scan_u32(gt, lane);
  const u32 weq = wave_inc_scan_u32(eq, lane);
  if (lane == 31u) {{ s_wsum[wave] = wgt; s_wsum2[wave] = weq; }}
  BAR();
  u32 p_gt = 0u, p_eq = 0u, tot_gt = 0u, tot_eq = 0u;
  #pragma unroll
  for (u32 w = 0u; w < 8u; ++w) {{
    if (w < wave) {{ p_gt += s_wsum[w]; p_eq += s_wsum2[w]; }}
    tot_gt += s_wsum[w]; tot_eq += s_wsum2[w];
  }}
  if (t == 0u) {{ s_cgt = tot_gt; s_ceq = tot_eq; }}
  BAR();

  if (s_cgt + s_ceq <= (u32)width) {{
    u32 pos = (p_gt + wgt - gt) + (p_eq + weq - eq);
    for (u32 i = t; i < (u32)n_valid; i += 256u) {{
      if (order_key_f32(sc_row[i]) >= thr) win_blk[pos++] = (i32)i;
    }}
  }} else {{
    u32 b_thr = 0u, b_mask = 0u, b_need = (u32)width - s_cgt;
    #pragma nounroll
    for (u32 pass = 0u; pass < 3u; ++pass) {{
      const u32 shift = 16u - pass * 8u;
      for (u32 i = t; i < (u32)n_valid; i += 256u) {{
        if (order_key_f32(sc_row[i]) == thr && ((i & b_mask) == b_thr)) {{
          __atomic_fetch_add(&s_hist[(i >> shift) & 0xffu], 1u, __ATOMIC_RELAXED);
        }}
      }}
      BAR();
      const u32 bin_id = t;
      const u32 c = s_hist[bin_id];
      s_hist[bin_id] = 0u;
      const u32 wp = wave_inc_scan_u32(c, lane);
      if (lane == 31u) s_wsum[wave] = wp;
      BAR();
      u32 prev = 0u;
      #pragma unroll
      for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) prev += s_wsum[w]; }}
      const u32 inc = prev + wp, exc = inc - c;
      if (exc < b_need && inc >= b_need) {{ s_found_bin = bin_id; s_found_exc = exc; }}
      BAR();
      b_thr  |= (s_found_bin << shift);
      b_mask |= (0xffu << shift);
      b_need -= s_found_exc;
    }}
    const u32 thr_blk = b_thr;
    u32 keep = 0u;
    for (u32 i = t; i < (u32)n_valid; i += 256u) {{
      const u32 k = order_key_f32(sc_row[i]);
      if (k > thr || (k == thr && i <= thr_blk)) ++keep;
    }}
    const u32 wk = wave_inc_scan_u32(keep, lane);
    if (lane == 31u) s_wsum[wave] = wk;
    BAR();
    u32 pk = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) pk += s_wsum[w]; }}
    u32 pos = pk + wk - keep;
    for (u32 i = t; i < (u32)n_valid; i += 256u) {{
      const u32 k = order_key_f32(sc_row[i]);
      if (k > thr || (k == thr && i <= thr_blk)) win_blk[pos++] = (i32)i;
    }}
  }}
  BAR();
  {_swizzle_bitonic_512_c("width")}
}}
"""


def batched_qsa_indexer_bf16_topk(
  idx_pooled_arena: Tensor,
  q_idx_bf16: Tensor,
  idx_dead_arena: Tensor,
  slot_ids: Tensor,
  query_positions: Tensor,
  total_blocks_per_seq: Tensor,
  *,
  max_blocks: int = 8192,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Batched multi-sequence BF16 QSA indexer block scoring + exact top-512 selection.

  Each sequence `b in 0..B-1` reads its own `idx_pooled_arena[slot_ids[b]]` and
  early-exits at `total_blocks_per_seq[b]` (`<=512` runs fast zero-compute bypass).
  """
  B = int(q_idx_bf16.shape[0])
  arena_stride_blocks = int(idx_pooled_arena.shape[1])
  dev, arch = q_idx_bf16.device, get_device_arch(q_idx_bf16.device)
  sel_ids = Tensor.empty(B * IDX_TOP_K_CELLS, dtype=dtypes.int32, device=dev)
  sel_blks = Tensor.empty(B * IDX_TOP_K_BLOCKS, dtype=dtypes.int32, device=dev)
  sel_cnt = Tensor.empty(B, dtype=dtypes.int32, device=dev)

  if max_blocks <= IDX_TOP_K_BLOCKS:
    kname_bp = f"batched_qsa_indexer_fast_bypass_b{B}"
    src_bp = batched_qsa_indexer_fast_bypass_src(B, kernel_name=kname_bp)
    est_bp = Estimates(ops=B * 2048, mem=B * 2560 * 4)
    outs = sel_ids.custom_kernel(
      sel_blks, sel_cnt, slot_ids.reshape(-1), query_positions.reshape(-1), total_blocks_per_seq.reshape(-1),
      fxn=make_program_fxn(kname_bp, src_bp, B, 256, est_bp, arch=arch),
    )
    return outs[0].reshape(B, IDX_TOP_K_CELLS), outs[1].reshape(B, IDX_TOP_K_BLOCKS), outs[2].reshape(B)

  target_stripes = max(1, (128 + B - 1) // B)
  eff_stripe = max(8, ((max_blocks + target_stripes - 1) // target_stripes + 3) // 4 * 4)
  n_stripes = max(1, (max_blocks + eff_stripe - 1) // eff_stripe)
  scores = Tensor.empty(B * max_blocks, dtype=dtypes.float32, device=dev)

  kname1 = f"batched_qsa_indexer_bf16_decode_pass1_b{B}_mb{max_blocks}_s{n_stripes}_sb{eff_stripe}_as{arena_stride_blocks}"
  src1 = batched_qsa_indexer_bf16_decode_pass1_src(
    B, max_blocks, n_stripes, eff_stripe, arena_stride_blocks, kernel_name=kname1,
  )
  est1 = Estimates(ops=B * max_blocks * 4 * 256, mem=B * (max_blocks * 256 + max_blocks * 4))
  outs1 = scores.custom_kernel(
    idx_pooled_arena.reshape(-1), q_idx_bf16.reshape(-1), idx_dead_arena.reshape(-1),
    slot_ids.reshape(-1), query_positions.reshape(-1), total_blocks_per_seq.reshape(-1),
    fxn=make_program_fxn(kname1, src1, B * n_stripes, 128, est1, arch=arch),
  )

  kname2 = f"batched_qsa_indexer_bf16_dense_topk_pass2_b{B}_mb{max_blocks}"
  src2 = batched_qsa_indexer_bf16_dense_topk_pass2_src(B, max_blocks, kernel_name=kname2)
  est2 = Estimates(ops=B * max_blocks * 8, mem=B * (max_blocks + 2560) * 4)
  outs2 = sel_ids.custom_kernel(
    sel_blks, sel_cnt, outs1[0],
    slot_ids.reshape(-1), query_positions.reshape(-1), total_blocks_per_seq.reshape(-1),
    fxn=make_program_fxn(kname2, src2, B, 256, est2, arch=arch),
  )
  return outs2[0].reshape(B, IDX_TOP_K_CELLS), outs2[1].reshape(B, IDX_TOP_K_BLOCKS), outs2[2].reshape(B)


def _batched_splitk_body_preamble(B: int, n_head: int, n_head_kv: int, n_splits: int, max_pages: int, max_sel: int) -> str:
  return rf"""
  const u32 wgid = wg_id();
  const u32 sp   = wgid % {n_splits}u;
  const u32 tmp  = wgid / {n_splits}u;
  const u32 kvh  = tmp % {n_head_kv}u;
  const u32 qi   = tmp / {n_head_kv}u;
  if (qi >= {B}u) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id();
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel_raw = selected_counts[qi];
  const i32 n_sel = (seq_id >= 0 && n_sel_raw > 0) ? n_sel_raw : 0;
  const u64 pb = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull;

  if (n_sel == 0) {{
    if (tidx < 12u) {{
      part_m[pb + tidx] = -1e30f;
      part_l[pb + tidx] = 0.0f;
    }}
    for (u32 h = 0u; h < 12u; ++h) {{
      const u64 ob = (pb + (u64)h) * 256ull;
      part_o[ob + tidx] = 0.0f;
      part_o[ob + 128u + tidx] = 0.0f;
    }}
    return;
  }}
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_tables + (u64)(u32)seq_id * {max_pages}ull;
"""


def batched_qsa_paged_decode_splitk_k8v4_src(
  B: int = 4,
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: int = 24,
  max_pages: int = 8192,
  max_sel: int = 2048,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence Split-K paged k8v4 decode (`seq_ids[b] < 0` safe, convergent `shfl_idx_u32`)."""
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and B >= 1 and n_splits >= 1
  kname = kernel_name or f"batched_qsa_paged_decode_splitk_k8v4_b{B}_h{n_head}_sp{n_splits}"
  acc_decl, head_loop, ml_store, epilogue_body = _decode_splitk_head_snippets()
  preamble = _batched_splitk_body_preamble(B, n_head, n_head_kv, n_splits, max_pages, max_sel)
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_tables,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts) {{
  __attribute__((shared)) float Q_s[12 * 256];
  __attribute__((shared)) float mw[4 * 12];
  __attribute__((shared)) float lw[4 * 12];
  __attribute__((shared)) float ww[4 * 12];

  {preamble}

  for (u32 e = tidx; e < 12u * 64u; e += 128u) {{
    const u32 hr = e >> 6, d4 = (e & 63u) * 4u;
    const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull + d4;
    st_f32x4(Q_s + hr * 256u + d4, ld_f32x4(q_in + qoff));
  }}
  BAR();

  const i32 chunk = (n_sel + {n_splits - 1}) / {n_splits};
  const i32 lo = (i32)sp * chunk;
  const i32 hi_raw = lo + chunk;
  const i32 hi = hi_raw < n_sel ? hi_raw : n_sel;

  {acc_decl}

  const u32 g0 = lane >> 4, g1 = 2u + (lane >> 4);
  const u32 vb0 = lane >> 3, vb1 = 4u + (lane >> 3);
  const u32 sh0 = ((lane >> 2) & 1u) * 4u;
  const u32 vs_w0 = (vb0 * 18u) >> 2, vs_s0 = ((vb0 * 18u) & 3u) * 8u;
  const u32 vs_w1 = (vb1 * 18u) >> 2, vs_s1 = ((vb1 * 18u) & 3u) * 8u;
  const u32 vd_off0 = vb0 * 18u + 2u + ((lane & 3u) * 4u);
  const u32 vd_off1 = vb1 * 18u + 2u + ((lane & 3u) * 4u);
  const u32 vw0 = vd_off0 >> 2, vs0_b = (vd_off0 & 3u) * 8u;
  const u32 vw1 = vd_off1 >> 2, vs1_b = (vd_off1 & 3u) * 8u;

  #pragma nounroll
  for (i32 ci = lo + (i32)wave; ci < hi; ci += 4) {{
    const i32 cell = sel_q[ci];
    if (cell < 0) continue;
    const i32 pg = pt_q[cell >> 6];
    if (pg < 0) continue;
    const u32 sl = (u32)(cell & 63);
    const u64 pg_base = ((u64)pg * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;
    const u32* kq_p = (const u32*)(kv_pool + pg_base + {K8V4_OFF_KQ}u + (u64)sl * 256ull);
    const u32* ks_p = (const u32*)(kv_pool + pg_base + {K8V4_OFF_KS}u + (u64)sl * 8ull);
    const u32* vq_p = (const u32*)(kv_pool + pg_base + {K8V4_OFF_VQ4}u + (u64)sl * 144ull);

    const u32 k0 = kq_p[lane], k1 = kq_p[32u + lane];
    const u32 ks_w = (lane < 2u) ? ks_p[lane] : 0u;
    const u32 ks0 = read_lane_u32(ks_w, 0u);
    const u32 ks1 = read_lane_u32(ks_w, 1u);
    const float sc0 = f16_to_f32((g0 == 0u) ? ks0 : (ks0 >> 16));
    const float sc1 = f16_to_f32((g1 == 2u) ? ks1 : (ks1 >> 16));
    const u32 v_w0 = vq_p[lane], v_w1 = (lane < 4u) ? vq_p[32u + lane] : 0u;

    const float kf0 = (float)(i32)(i8)(k0 & 0xffu) * sc0;
    const float kf1 = (float)(i32)(i8)((k0 >> 8) & 0xffu) * sc0;
    const float kf2 = (float)(i32)(i8)((k0 >> 16) & 0xffu) * sc0;
    const float kf3 = (float)(i32)(i8)((k0 >> 24) & 0xffu) * sc0;
    const float kf4 = (float)(i32)(i8)(k1 & 0xffu) * sc1;
    const float kf5 = (float)(i32)(i8)((k1 >> 8) & 0xffu) * sc1;
    const float kf6 = (float)(i32)(i8)((k1 >> 16) & 0xffu) * sc1;
    const float kf7 = (float)(i32)(i8)((k1 >> 24) & 0xffu) * sc1;

    const float vsc0 = f16_to_f32(shfl_idx_u32(v_w0, vs_w0) >> vs_s0);
    const float vsc1 = f16_to_f32(shfl_idx_u32(v_w0, vs_w1) >> vs_s1);
    const u32 dw0a = shfl_idx_u32(v_w0, vw0), dw0b = shfl_idx_u32(v_w0, vw0 + 1u);
    const u32 vb_0 = (vs0_b == 0u) ? dw0a : ((dw0a >> vs0_b) | (dw0b << (32u - vs0_b)));
    const u32 a1 = shfl_idx_u32(v_w0, vw1 & 31u);
    const u32 b1 = shfl_idx_u32(v_w1, vw1 & 31u);
    const u32 c1 = shfl_idx_u32(v_w0, (vw1 + 1u) & 31u);
    const u32 d1 = shfl_idx_u32(v_w1, (vw1 + 1u) & 31u);
    const u32 dw1a = (vw1 < 32u) ? a1 : b1;
    const u32 dw1b = ((vw1 + 1u) < 32u) ? c1 : d1;
    const u32 vb_1 = (vs1_b == 0u) ? dw1a : ((dw1a >> vs1_b) | (dw1b << (32u - vs1_b)));
    const f32x8 vf = {{
      (float)((i32)((vb_0 >> sh0) & 0xfu) - 8) * vsc0,
      (float)((i32)((vb_0 >> (8u + sh0)) & 0xfu) - 8) * vsc0,
      (float)((i32)((vb_0 >> (16u + sh0)) & 0xfu) - 8) * vsc0,
      (float)((i32)((vb_0 >> (24u + sh0)) & 0xfu) - 8) * vsc0,
      (float)((i32)((vb_1 >> sh0) & 0xfu) - 8) * vsc1,
      (float)((i32)((vb_1 >> (8u + sh0)) & 0xfu) - 8) * vsc1,
      (float)((i32)((vb_1 >> (16u + sh0)) & 0xfu) - 8) * vsc1,
      (float)((i32)((vb_1 >> (24u + sh0)) & 0xfu) - 8) * vsc1,
    }};

    {head_loop}
  }}

  if (lane == 0u) {{ {ml_store} }}
  BAR();
  if (tidx < 12u) {{
    float gm = -1e30f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) gm = __builtin_fmaxf(gm, mw[w * 12u + tidx]);
    float gl = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {{
      const float lval = lw[w * 12u + tidx];
      const float wv = (lval > 0.0f) ? qsa_expf(mw[w * 12u + tidx] - gm) : 0.0f;
      ww[w * 12u + tidx] = wv;
      gl += wv * lval;
    }}
    part_m[pb + tidx] = gm; part_l[pb + tidx] = gl;
  }}
  BAR();
  {epilogue_body}
}}
"""


def batched_qsa_paged_decode_splitk_t3tcq_src(
  B: int = 4,
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: int = 24,
  max_pages: int = 8192,
  max_sel: int = 2048,
  kernel_name: Optional[str] = None,
) -> str:
  """HIP source for B-sequence Split-K paged T3-TCQ decode (`seq_ids[b] < 0` safe, 0-BAR FWHT)."""
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and B >= 1 and n_splits >= 1
  kname = kernel_name or f"batched_qsa_paged_decode_splitk_t3tcq_b{B}_h{n_head}_sp{n_splits}"
  acc_decl, head_loop, ml_store, epilogue_body = _decode_splitk_head_snippets()
  preamble = _batched_splitk_body_preamble(B, n_head, n_head_kv, n_splits, max_pages, max_sel)
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_tables,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts,
    const float* __restrict__ cbk_g,
    const float* __restrict__ cbv_g) {{
  __attribute__((shared)) float cbk_s[512];
  __attribute__((shared)) float cbv_s[512];
  __attribute__((shared)) float Q_s[12 * 256];
  __attribute__((shared)) float mw[4 * 12];
  __attribute__((shared)) float lw[4 * 12];
  __attribute__((shared)) float ww[4 * 12];

  {preamble}

  #pragma unroll
  for (u32 i = 0u; i < 4u; ++i) {{
    cbk_s[tidx + i * 128u] = cbk_g[tidx + i * 128u];
    cbv_s[tidx + i * 128u] = cbv_g[tidx + i * 128u];
  }}

  const bool neg0 = kv_sgn(lane * 4u + 0u, {KV_SEED_ROT}u), neg1 = kv_sgn(lane * 4u + 1u, {KV_SEED_ROT}u);
  const bool neg2 = kv_sgn(lane * 4u + 2u, {KV_SEED_ROT}u), neg3 = kv_sgn(lane * 4u + 3u, {KV_SEED_ROT}u);
  const bool neg4 = kv_sgn(128u + lane * 4u + 0u, {KV_SEED_ROT}u), neg5 = kv_sgn(128u + lane * 4u + 1u, {KV_SEED_ROT}u);
  const bool neg6 = kv_sgn(128u + lane * 4u + 2u, {KV_SEED_ROT}u), neg7 = kv_sgn(128u + lane * 4u + 3u, {KV_SEED_ROT}u);
  #pragma nounroll
  for (u32 k = 0u; k < 3u; ++k) {{
    const u32 hr = wave * 3u + k;
    const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull;
    const f32x4 q0 = ld_f32x4(q_in + qoff + lane * 4u);
    const f32x4 q1 = ld_f32x4(q_in + qoff + 128u + lane * 4u);
    float fv[8] = {{
      neg0 ? -q0.x : q0.x, neg1 ? -q0.y : q0.y, neg2 ? -q0.z : q0.z, neg3 ? -q0.w : q0.w,
      neg4 ? -q1.x : q1.x, neg5 ? -q1.y : q1.y, neg6 ? -q1.z : q1.z, neg7 ? -q1.w : q1.w
    }};
    fwht256_wave32(fv, lane);
    const f32x4 s0 = {{fv[0], fv[1], fv[2], fv[3]}};
    const f32x4 s1 = {{fv[4], fv[5], fv[6], fv[7]}};
    st_f32x4(Q_s + hr * 256u + lane * 4u, s0);
    st_f32x4(Q_s + hr * 256u + 128u + lane * 4u, s1);
  }}
  BAR();

  const i32 chunk = (n_sel + {n_splits - 1}) / {n_splits};
  const i32 lo = (i32)sp * chunk;
  const i32 hi_raw = lo + chunk;
  const i32 hi = hi_raw < n_sel ? hi_raw : n_sel;

  {acc_decl}

  const u32 bit_off = 12u * lane, w_idx = bit_off >> 5, b_in_w = bit_off & 31u;

  #pragma nounroll
  for (i32 ci = lo + (i32)wave; ci < hi; ci += 4) {{
    const i32 cell = sel_q[ci];
    if (cell < 0) continue;
    const i32 pg = pt_q[cell >> 6];
    if (pg < 0) continue;
    const u32 sl = (u32)(cell & 63);
    const u64 pg_base = ((u64)pg * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;
    const u32* kp = (const u32*)(kv_pool + pg_base + {T3TCQ_OFF_K}u + (u64)sl * 104ull);
    const u32* vp = (const u32*)(kv_pool + pg_base + {T3TCQ_OFF_V}u + (u64)sl * 104ull);
    const float* np_p = (const float*)(kv_pool + pg_base + {T3TCQ_OFF_S}u + (u64)sl * 16ull);

    const u32 kw = (lane < 26u) ? kp[lane] : 0u;
    const u32 vw = (lane < 26u) ? vp[lane] : 0u;
    const float nrm = (lane < 4u) ? np_p[lane] : 0.0f;
    const float kn0 = read_lane_f32(nrm, 0u), kn1 = read_lane_f32(nrm, 1u);
    const float vn0 = read_lane_f32(nrm, 2u), vn1 = read_lane_f32(nrm, 3u);

    const u32 kw0a = shfl_idx_u32(kw, w_idx), kw0b = shfl_idx_u32(kw, w_idx + 1u);
    const u32 kb0 = (b_in_w <= 14u) ? (kw0a >> b_in_w) : ((kw0a >> b_in_w) | (kw0b << (32u - b_in_w)));
    const u32 kw1a = shfl_idx_u32(kw, 13u + w_idx), kw1b = shfl_idx_u32(kw, 14u + w_idx);
    const u32 kb1 = (b_in_w <= 14u) ? (kw1a >> b_in_w) : ((kw1a >> b_in_w) | (kw1b << (32u - b_in_w)));
    const float kf0 = cbk_s[kb0 & 0x1ffu] * kn0;
    const float kf1 = cbk_s[(kb0 >> 3) & 0x1ffu] * kn0;
    const float kf2 = cbk_s[(kb0 >> 6) & 0x1ffu] * kn0;
    const float kf3 = cbk_s[(kb0 >> 9) & 0x1ffu] * kn0;
    const float kf4 = cbk_s[kb1 & 0x1ffu] * kn1;
    const float kf5 = cbk_s[(kb1 >> 3) & 0x1ffu] * kn1;
    const float kf6 = cbk_s[(kb1 >> 6) & 0x1ffu] * kn1;
    const float kf7 = cbk_s[(kb1 >> 9) & 0x1ffu] * kn1;

    const u32 vw0a = shfl_idx_u32(vw, w_idx), vw0b = shfl_idx_u32(vw, w_idx + 1u);
    const u32 vb0 = (b_in_w <= 14u) ? (vw0a >> b_in_w) : ((vw0a >> b_in_w) | (vw0b << (32u - b_in_w)));
    const u32 vw1a = shfl_idx_u32(vw, 13u + w_idx), vw1b = shfl_idx_u32(vw, 14u + w_idx);
    const u32 vb1 = (b_in_w <= 14u) ? (vw1a >> b_in_w) : ((vw1a >> b_in_w) | (vw1b << (32u - b_in_w)));
    const f32x8 vf = {{
      cbv_s[vb0 & 0x1ffu] * vn0,
      cbv_s[(vb0 >> 3) & 0x1ffu] * vn0,
      cbv_s[(vb0 >> 6) & 0x1ffu] * vn0,
      cbv_s[(vb0 >> 9) & 0x1ffu] * vn0,
      cbv_s[vb1 & 0x1ffu] * vn1,
      cbv_s[(vb1 >> 3) & 0x1ffu] * vn1,
      cbv_s[(vb1 >> 6) & 0x1ffu] * vn1,
      cbv_s[(vb1 >> 9) & 0x1ffu] * vn1,
    }};

    {head_loop}
  }}

  if (lane == 0u) {{ {ml_store} }}
  BAR();
  if (tidx < 12u) {{
    float gm = -1e30f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) gm = __builtin_fmaxf(gm, mw[w * 12u + tidx]);
    float gl = 0.0f;
    #pragma unroll
    for (u32 w = 0u; w < 4u; ++w) {{
      const float lval = lw[w * 12u + tidx];
      const float wv = (lval > 0.0f) ? qsa_expf(mw[w * 12u + tidx] - gm) : 0.0f;
      ww[w * 12u + tidx] = wv;
      gl += wv * lval;
    }}
    part_m[pb + tidx] = gm; part_l[pb + tidx] = gl;
  }}
  BAR();
  {epilogue_body}
}}
"""


def batched_qsa_paged_decode_splitk(
  q_in: Tensor,
  gate_in: Tensor,
  kv_pool: Tensor,
  page_tables: Tensor,
  seq_ids: Tensor,
  selected_ids: Tensor,
  selected_counts: Tensor,
  *,
  codec: Literal["k8v4", "t3tcq"] = "k8v4",
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: Optional[int] = None,
  max_pages: int = 8192,
  max_sel: int = 2048,
) -> Tensor:
  """Batched multi-seq Split-K paged sparse decode attention + 4-way f32x4 merge (`B` seqs concurrently)."""
  B = int(q_in.shape[0])
  total_base = B * n_head_kv
  if n_splits is None:
    eff_splits = max(16, ((96 + total_base - 1) // total_base))
  else:
    eff_splits = int(n_splits)

  dev, arch = q_in.device, get_device_arch(q_in.device)
  part_o = Tensor.empty(B * n_head_kv * eff_splits * 12 * HEAD_DIM, dtype=dtypes.float32, device=dev)
  part_m = Tensor.empty(B * n_head_kv * eff_splits * 12, dtype=dtypes.float32, device=dev)
  part_l = Tensor.empty(B * n_head_kv * eff_splits * 12, dtype=dtypes.float32, device=dev)
  est1 = Estimates(ops=B * n_head * max_sel * HEAD_DIM * 4, mem=B * n_head_kv * max_sel * (408 if codec == "k8v4" else 224))

  if codec == "k8v4":
    kname1 = f"batched_qsa_paged_decode_splitk_k8v4_b{B}_h{n_head}_sp{eff_splits}"
    src1 = batched_qsa_paged_decode_splitk_k8v4_src(
      B, n_head=n_head, n_head_kv=n_head_kv, n_splits=eff_splits,
      max_pages=max_pages, max_sel=max_sel, kernel_name=kname1,
    )
    p_outs = part_o.custom_kernel(
      part_m, part_l,
      q_in.reshape(-1), kv_pool.reshape(-1), page_tables.reshape(-1),
      seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      fxn=make_program_fxn(kname1, src1, B * n_head_kv * eff_splits, 128, est1, arch=arch),
    )
  elif codec == "t3tcq":
    cbk, cbv = get_tcq_codebook_tensors(dev)
    kname1 = f"batched_qsa_paged_decode_splitk_t3tcq_b{B}_h{n_head}_sp{eff_splits}"
    src1 = batched_qsa_paged_decode_splitk_t3tcq_src(
      B, n_head=n_head, n_head_kv=n_head_kv, n_splits=eff_splits,
      max_pages=max_pages, max_sel=max_sel, kernel_name=kname1,
    )
    p_outs = part_o.custom_kernel(
      part_m, part_l,
      q_in.reshape(-1), kv_pool.reshape(-1), page_tables.reshape(-1),
      seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      cbk.reshape(-1), cbv.reshape(-1),
      fxn=make_program_fxn(kname1, src1, B * n_head_kv * eff_splits, 128, est1, arch=arch),
    )
  else:
    raise ValueError(f"Unsupported KV codec: {codec!r}")

  tag = "t3tcq" if codec == "t3tcq" else "k8v4"
  kname2 = f"batched_qsa_decode_splitk_merge_b{B}_h{n_head}_sp{eff_splits}_{tag}"
  src2 = qsa_decode_splitk_merge_src(
    B, n_head=n_head, n_head_kv=n_head_kv, n_splits=eff_splits,
    t3tcq_unrotate=(codec == "t3tcq"), kernel_name=kname2,
  )
  out = Tensor.empty(B * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  est2 = Estimates(ops=B * n_head * eff_splits * HEAD_DIM * 4, mem=B * n_head * eff_splits * HEAD_DIM * 4)
  return out.custom_kernel(
    p_outs[0], p_outs[1], p_outs[2], gate_in.reshape(-1),
    fxn=make_program_fxn(kname2, src2, B * n_head, 256, est2, arch=arch),
  )[0].reshape(B, n_head, HEAD_DIM)


# ---------------------------------------------------------------------------
# 4. Drop-in BatchedDecodeExecutor (`decode_batch` & `decode_step`)
# ---------------------------------------------------------------------------

class BatchedDecodeExecutor:
  """Executes multi-sequence `B=2..8` 48-layer decode in ONE 0-arg `@TinyJit` pass.

  Maintains a stacked `[max_slots, ...]` per-rank GPU state arena cleanly synchronized
  with `engine`'s `SequenceSlotState`s (0 D2D copies across steady batched decode steps;
  one-time sync when a sequence arrives from prefill or external single-seq decode).
  """

  def __init__(
    self,
    engine: Any,
    *,
    max_slots: Optional[int] = None,
    batch_buckets: Sequence[int] = (2, 4, 8),
    max_idx_blocks_cap: Optional[int] = None,
  ) -> None:
    self.engine = engine
    self.batch_buckets: Tuple[int, ...] = tuple(sorted(set(int(b) for b in batch_buckets if int(b) >= 2)))
    if not self.batch_buckets:
      self.batch_buckets = (4, 8)
    cfg_b = int(getattr(engine.cfg, "max_batch_size", 4))
    self.max_slots: int = int(max_slots) if max_slots is not None else max(cfg_b, max(self.batch_buckets))
    self.max_idx_blocks_cap: Optional[int] = int(max_idx_blocks_cap) if max_idx_blocks_cap is not None else None

    self._arena_ready: bool = False
    self._arena_idx_blocks: int = 0
    self._arena_max_pages: int = 0
    self._gdn_states_arena: List[List[Tensor]] = []
    self._gdn_convs_arena: List[List[Tensor]] = []
    self._ple_hist_arena: List[Tensor] = []
    self._idx_pooled_arena: List[List[Tensor]] = []
    self._idx_tails_arena: List[List[Tensor]] = []
    self._idx_deads_arena: List[List[Tensor]] = []

    self._slot_map: Dict[int, int] = {}
    self._free_arena_slots: List[int] = list(range(self.max_slots))
    self._synced_epoch: Dict[int, Tuple[int, int, int]] = {}
    self._jit_cache: Dict[Any, Any] = {}
    self._jit_io: Dict[Any, Dict[str, Any]] = {}
    self._jit_run_count: Dict[Any, int] = {}
    self._batch_seq_ids_dev: Dict[int, List[Tensor]] = {}

    self._batched_calls: int = 0
    self._batched_tokens: int = 0
    self._batched_ms: float = 0.0

  def select_bucket(self, n_valid: int) -> int:
    for b in self.batch_buckets:
      if b >= n_valid:
        return b
    return self.batch_buckets[-1]

  def _ensure_arena(self) -> None:
    if self._arena_ready or self.engine.mode != "gfx1100":
      return
    c = self.engine.model_cfg
    kv_cfg = self.engine.cfg.kv
    sp0 = self.engine.specs[0]
    h_k_l = len(sp0.gdn_k_heads)
    h_v_l = len(sp0.gdn_v_heads)
    c_local = (2 * h_k_l + h_v_l) * c.ssm_state_size
    s_dim = c.ssm_state_size
    n_gdn = c.n_gdn_layers
    n_qsa = c.n_qsa_layers
    tg_s_dt = dtypes.float32 if kv_cfg.gdn_state_dtype == "fp32" else dtypes.float16
    max_pages = max(1, math.ceil(kv_cfg.max_context / kv_cfg.page_tokens))
    raw_idx_blocks = max(1, math.ceil(kv_cfg.max_context / c.idx_block) + 2)
    idx_blocks = min(raw_idx_blocks, 49152)
    if self.max_idx_blocks_cap is not None:
      idx_blocks = min(idx_blocks, self.max_idx_blocks_cap)
    self._arena_idx_blocks = idx_blocks
    self._arena_max_pages = max_pages

    for dev in self.engine.devices:
      r_gdn = [
        Tensor.zeros(self.max_slots, h_v_l, s_dim, s_dim, dtype=tg_s_dt, device=dev).realize()
        for _ in range(n_gdn)
      ]
      r_conv = [
        Tensor.zeros(self.max_slots, c_local, c.ssm_d_conv - 1, dtype=dtypes.float32, device=dev).realize()
        for _ in range(n_gdn)
      ]
      self._gdn_states_arena.append(r_gdn)
      self._gdn_convs_arena.append(r_conv)
      self._ple_hist_arena.append(
        Tensor.zeros(self.max_slots, c.hc_dim, c.ple_hist_rows, dtype=dtypes.float32, device=dev).realize()
      )
      self._idx_pooled_arena.append([
        Tensor.zeros(self.max_slots, idx_blocks, c.idx_key_dim, dtype=dtypes.uint16, device=dev).realize()
        for _ in range(n_qsa)
      ])
      self._idx_tails_arena.append([
        Tensor.zeros(self.max_slots, 3, c.idx_key_dim, dtype=dtypes.float32, device=dev).realize()
        for _ in range(n_qsa)
      ])
      self._idx_deads_arena.append([
        Tensor.zeros(self.max_slots, c.idx_key_dim, dtype=dtypes.float32, device=dev).realize()
        for _ in range(n_qsa)
      ])
    self._arena_ready = True

  def _assign_arena_slot(self, seq_id: int) -> int:
    sid = int(seq_id)
    if sid in self._slot_map:
      return self._slot_map[sid]
    if not self._free_arena_slots:
      live_slots = getattr(self.engine, "_seq_slots", getattr(self.engine, "_slots", None))
      if isinstance(live_slots, dict):
        for stale_sid in [k for k in self._slot_map if k not in live_slots]:
          reclaimed = self._slot_map.pop(stale_sid)
          self._synced_epoch.pop(stale_sid, None)
          self._free_arena_slots.append(reclaimed)
        self._free_arena_slots.sort()
    slot = self.engine._get_or_create_slot(sid)
    pref = int(slot.slot_idx)
    if pref in self._free_arena_slots:
      self._free_arena_slots.remove(pref)
      a_idx = pref
    elif self._free_arena_slots:
      a_idx = self._free_arena_slots.pop(0)
    else:
      raise RuntimeError(f"BatchedDecodeExecutor exhausted max_slots={self.max_slots}")
    self._slot_map[sid] = a_idx
    return a_idx

  def _sync_slot_in_if_needed(self, slot: Any, a_idx: int) -> None:
    epoch = (id(slot), int(slot.model_pos), len(slot.token_history))
    if self._synced_epoch.get(slot.seq_id) == epoch:
      return
    cur_blocks = min(
      self._arena_idx_blocks,
      max(2, (int(slot.model_pos) + IDX_BLOCK - 1) // IDX_BLOCK + 2),
    )
    ops: List[Tensor] = []
    for r in range(self.engine.tp_size):
      for g in range(slot.n_gdn):
        ops.append(self._gdn_states_arena[r][g][a_idx].assign(slot.gdn_states[r][g]))
        ops.append(self._gdn_convs_arena[r][g][a_idx].assign(slot.gdn_conv_states[r][g]))
      ops.append(self._ple_hist_arena[r][a_idx].assign(slot.ple_hist[r]))
      for q in range(slot.n_qsa):
        ops.append(self._idx_tails_arena[r][q][a_idx].assign(slot.idx_tail[r][q]))
        ops.append(self._idx_deads_arena[r][q][a_idx].assign(slot.idx_dead[r][q]))
    if ops:
      Tensor.realize(*ops)
      for dev in self.engine.devices:
        Device[dev].synchronize()
    if cur_blocks > 0:
      from flash_next.engine import _tg_buf_copyout, _tg_buf_copyin
      stride_elems = self._arena_idx_blocks * self.engine.model_cfg.idx_key_dim
      copy_elems = cur_blocks * self.engine.model_cfg.idx_key_dim
      for r in range(self.engine.tp_size):
        for q in range(slot.n_qsa):
          arr = _tg_buf_copyout(slot.idx_pooled_bf16[r][q], (copy_elems,))
          _tg_buf_copyin(self._idx_pooled_arena[r][q], arr, offset_elems=a_idx * stride_elems)
    self._synced_epoch[slot.seq_id] = epoch

  def sync_to_engine_slot(self, seq_id: int) -> None:
    """Copy updated stacked arena slices back to `engine`'s `SequenceSlotState` (e.g. before fallback/snapshot)."""
    if self.engine.mode != "gfx1100" or int(seq_id) not in self._slot_map:
      return
    a_idx = self._slot_map[int(seq_id)]
    slot = self.engine._get_or_create_slot(int(seq_id))
    cur_blocks = min(
      self._arena_idx_blocks,
      max(2, (int(slot.model_pos) + IDX_BLOCK - 1) // IDX_BLOCK + 2),
    )
    ops: List[Tensor] = []
    for r in range(self.engine.tp_size):
      for g in range(slot.n_gdn):
        ops.append(slot.gdn_states[r][g].assign(self._gdn_states_arena[r][g][a_idx]))
        ops.append(slot.gdn_conv_states[r][g].assign(self._gdn_convs_arena[r][g][a_idx]))
      ops.append(slot.ple_hist[r].assign(self._ple_hist_arena[r][a_idx]))
      for q in range(slot.n_qsa):
        ops.append(slot.idx_tail[r][q].assign(self._idx_tails_arena[r][q][a_idx]))
        ops.append(slot.idx_dead[r][q].assign(self._idx_deads_arena[r][q][a_idx]))
    if ops:
      Tensor.realize(*ops)
      for dev in self.engine.devices:
        Device[dev].synchronize()
    if cur_blocks > 0:
      from flash_next.engine import _tg_buf_copyout, _tg_buf_copyin
      stride_elems = self._arena_idx_blocks * self.engine.model_cfg.idx_key_dim
      copy_elems = cur_blocks * self.engine.model_cfg.idx_key_dim
      for r in range(self.engine.tp_size):
        for q in range(slot.n_qsa):
          arr = _tg_buf_copyout(self._idx_pooled_arena[r][q], (copy_elems,), offset_elems=a_idx * stride_elems)
          _tg_buf_copyin(slot.idx_pooled_bf16[r][q], arr)
    if slot._last_pt_np is not None:
      slot.sync_page_table(slot._last_pt_np)
    self._synced_epoch.pop(int(seq_id), None)

  def sync_all_to_engine(self) -> None:
    for sid in list(self._slot_map.keys()):
      self.sync_to_engine_slot(sid)

  def release_arena_slot(self, seq_id: int) -> None:
    """Release only this executor's stacked-arena slot without calling back into `engine.release_sequence`."""
    sid = int(seq_id)
    a_idx = self._slot_map.pop(sid, None)
    self._synced_epoch.pop(sid, None)
    if a_idx is not None and a_idx not in self._free_arena_slots:
      self._free_arena_slots.append(a_idx)
      self._free_arena_slots.sort()

  def release_sequence(self, seq_id: int) -> None:
    sid = int(seq_id)
    self.release_arena_slot(sid)
    if hasattr(self.engine, "release_sequence"):
      self.engine.release_sequence(sid)

  def prefill_chunk(self, seq_ids: List[int], *args: Any, **kwargs: Any) -> Any:
    for sid in seq_ids:
      self._synced_epoch.pop(int(sid), None)
    return self.engine.prefill_chunk(seq_ids, *args, **kwargs)

  def snapshot_recurrent(self, seq_id: int, end_pos: int, boundary: Any) -> Any:
    self.sync_to_engine_slot(int(seq_id))
    return self.engine.snapshot_recurrent(seq_id, end_pos, boundary)

  def restore_recurrent(self, seq_id: int, checkpoint: Any) -> Any:
    self._synced_epoch.pop(int(seq_id), None)
    return self.engine.restore_recurrent(seq_id, checkpoint)

  def __getattr__(self, name: str) -> Any:
    return getattr(self.engine, name)

  def close(self) -> None:
    for io_map in self._jit_io.values():
      for arr in io_map.get("_all", ()):
        arr.deallocate()
    self._jit_io.clear()
    self._jit_cache.clear()
    self._jit_run_count.clear()
    self._batch_seq_ids_dev.clear()
    self._gdn_states_arena.clear()
    self._gdn_convs_arena.clear()
    self._ple_hist_arena.clear()
    self._idx_pooled_arena.clear()
    self._idx_tails_arena.clear()
    self._idx_deads_arena.clear()
    self._arena_ready = False
    for d in getattr(self.engine, "devices", ()):
      try:
        alloc = getattr(Device[d], "allocator", None)
        if alloc is not None and hasattr(alloc, "free_cache"):
          alloc.free_cache()
      except Exception:
        pass

  def stats(self) -> Dict[str, Any]:
    return {
      "max_slots": self.max_slots,
      "batch_buckets": list(self.batch_buckets),
      "batched_calls": self._batched_calls,
      "batched_tokens": self._batched_tokens,
      "batched_ms": round(self._batched_ms, 2),
      "jit_graphs": len(self._jit_cache),
    }

  def _build_rank_graph(
    self,
    rank: int,
    toks_dev: Tensor,
    pos_dev: Tensor,
    slot_ids_dev: Tensor,
    seq_ids_qsa_dev: Tensor,
    ple_raw_dev: Tensor,
    total_blocks_dev: Tensor,
    page_tables_dev: Tensor,
    B: int,
    *,
    greedy_lm: bool,
    idx_max_blocks: int,
  ) -> Dict[str, Any]:
    from flash_next.engine import _hc_init_r_src, _q8_0_emb_lookup_src

    eng = self.engine
    c = eng.model_cfg
    dev = eng.devices[rank]
    arch = get_device_arch(dev)
    spec = eng.specs[rank]
    use_ar = eng.tp_size == 2
    r_bf16 = eng.cfg.hw.use_bf16_residual
    codec = eng.cfg.kv.codec
    gdn_dt = eng.cfg.kv.gdn_state_dtype

    mbox_dec = eng.gtt_cluster.va_table("decode_bf16", rank) if use_ar else None
    mbox_lm = eng.gtt_cluster.va_table("lm_head", rank) if use_ar else None
    tag_buf = eng.gtt_cluster.bump_tag_uop(rank) if use_ar else eng.gtt_cluster.tag_buf(rank)
    err_dev = eng.gtt_cluster.err_dev(rank)
    scratch_ar = eng._get_hc_scratch(rank, B, do_ar=True)
    scratch_noar = eng._get_hc_scratch(rank, B, do_ar=False)
    v_local = spec.vocab_hi - spec.vocab_lo

    emb_local = Tensor.empty(B * c.n_embd, dtype=dtypes.float32, device=dev)
    emb_kname = f"q8_0_emb_lookup_t{B}_v0_{spec.vocab_lo}"
    emb_local = emb_local.custom_kernel(
      eng._w_raw(rank, "token_embd.weight").reshape(-1),
      toks_dev.reshape(-1),
      fxn=make_program_fxn(
        emb_kname,
        _q8_0_emb_lookup_src(B, c.n_embd, spec.vocab_lo, v_local, name=emb_kname),
        B * ((c.n_embd + 255) // 256),
        256,
        Estimates(ops=B * c.n_embd * 2, mem=B * (c.n_embd // 32) * 34),
        arch,
      ),
    )[0].reshape(B, c.n_embd)
    emb = gtt_allreduce_bf16(emb_local, mbox_dec, tag_buf, B, c.n_embd, call_id=240) if use_ar else emb_local

    r_dt = dtypes.uint16 if r_bf16 else dtypes.float32
    R = Tensor.empty(B * c.hc * c.n_embd, dtype=r_dt, device=dev)
    hc_init_name = f"hc_init_r_t{B}_{'bf16' if r_bf16 else 'f32'}"
    R = R.custom_kernel(
      emb.reshape(-1),
      fxn=make_program_fxn(
        hc_init_name,
        _hc_init_r_src(B, r_bf16=r_bf16, name=hc_init_name),
        (B * c.n_embd + 255) // 256,
        256,
        Estimates(ops=B * c.hc_dim, mem=B * c.hc_dim * (2 if r_bf16 else 4)),
        arch,
      ),
    )[0].reshape(B, c.hc, c.n_embd)

    pending_bo: Optional[Tensor] = None
    pending_inj: Optional[Tensor] = None
    pending_call_id = 0

    new_gdn_states: List[Tensor] = []
    new_gdn_convs: List[Tensor] = []
    new_ple_hist = self._ple_hist_arena[rank]
    new_idx_pooled: List[Tensor] = []
    new_idx_tails: List[Tensor] = []
    new_idx_deads: List[Tensor] = []
    new_kv_pools: List[Tensor] = []

    h_k_l = len(spec.gdn_k_heads)
    h_v_l = len(spec.gdn_v_heads)
    c_local = (2 * h_k_l + h_v_l) * c.ssm_state_size
    v_local_dim = h_v_l * c.ssm_state_size
    q_heads_l = len(spec.qsa_q_heads)
    kv_heads_l = len(spec.qsa_kv_heads)
    n_ff_sh_l = spec.shexp_hi - spec.shexp_lo

    for l in range(c.n_layers):
      p = f"blk.{l}"

      if l == c.ple_layer:
        if pending_bo is not None and pending_inj is not None:
          bo_sum = gtt_allreduce_bf16(pending_bo, mbox_dec, tag_buf, B, c.n_embd, call_id=pending_call_id) if use_ar else pending_bo
          R = hc_write_prefill(R, bo_sum, pending_inj, B, r_bf16=r_bf16)
          pending_bo = None
          pending_inj = None

        R_f32 = R.bitcast(dtypes.bfloat16).cast(dtypes.float32).contiguous() if r_bf16 else R
        R_ple, new_ple_hist = batched_ple_iq4nl_dequant_and_forward(
          R_f32.reshape(B, c.hc_dim),
          self._ple_hist_arena[rank],
          slot_ids_dev,
          eng._w_tensor(rank, f"{p}.ple_norm_key.weight"),
          eng._w_tensor(rank, f"{p}.ple_norm_query.weight"),
          eng._w_tensor(rank, f"{p}.ple_norm_conv.weight"),
          eng._ple_conv_f16_dev[rank],
          raw_iq4nl=ple_raw_dev,
          w_key_bf16=eng._ple_key_bf16_dev[rank],
          w_val_bf16=eng._ple_val_bf16_dev[rank],
          eps=c.rms_eps,
        )
        R = R_ple.cast(dtypes.bfloat16).bitcast(dtypes.uint16).reshape(B, c.hc, c.n_embd).contiguous() if r_bf16 else R_ple.reshape(B, c.hc, c.n_embd).contiguous()

      # 1. Attention HC Read (fused GTT AR + HC write)
      R, mixed_attn, inj_attn, xq_attn = hc_fused_decode(
        R,
        eng._w_tensor(rank, f"{p}.hc_attn_norm.weight"),
        eng._w_raw(rank, f"{p}.hc_attn_down.weight"),
        eng._w_raw(rank, f"{p}.hc_attn_up.weight"),
        scratch_ar if (use_ar and pending_bo is not None) else scratch_noar,
        err_dev,
        B,
        w_inj=eng._w_raw(rank, f"{p}.hc_attn_inject.weight"),
        bo_in=pending_bo,
        inj_prev=pending_inj,
        mbox_vas=mbox_dec if (use_ar and pending_bo is not None) else None,
        tag_buf=tag_buf if (use_ar and pending_bo is not None) else None,
        r_bf16=r_bf16,
        emit_q8=True,
        call_id=pending_call_id,
        eps=c.rms_eps,
      )

      # 2. Mixer (GDN or QSA)
      if c.is_qsa(l):
        q_ord = c.qsa_ordinal(l)
        q_full, k_in, v_in = q8_gemv_t_fused3(
          eng._w_raw(rank, f"{p}.attn_q.weight"),
          eng._w_raw(rank, f"{p}.attn_k.weight"),
          eng._w_raw(rank, f"{p}.attn_v.weight"),
          xq_attn, q_heads_l * 2 * c.head_dim, kv_heads_l * c.head_dim, kv_heads_l * c.head_dim, c.n_embd, B,
        )

        w_idx_k = eng._w_tensor(rank, f"{p}.indexer.k_proj.weight")
        w_idx_q = eng._w_tensor(rank, f"{p}.indexer.q_proj.weight")
        if B <= 16:
          idx_raw, q_idx_in = qsa_indexer_qk_proj_bf16(mixed_attn, w_idx_k, w_idx_q, B)
        else:
          mixed_bf16 = mixed_attn.cast(dtypes.bfloat16)
          idx_raw = (mixed_bf16 @ w_idx_k.T).cast(dtypes.float32).contiguous()
          q_idx_in = (mixed_bf16 @ w_idx_q.T).cast(dtypes.float32).contiguous()

        kv_layer = eng.kv_backing.kv_layer_tensor(rank, q_ord)
        q_rot, gate_t, kv_upd = batched_qsa_prep_and_append(
          q_full, k_in, v_in, kv_layer,
          eng._w_tensor(rank, f"{p}.attn_q_norm.weight"),
          eng._w_tensor(rank, f"{p}.attn_k_norm.weight"),
          eng._cos_tab_dev[rank], eng._sin_tab_dev[rank],
          page_tables_dev, seq_ids_qsa_dev, pos_dev,
          codec=codec, n_head=q_heads_l, n_head_kv=kv_heads_l,
          max_pages=self._arena_max_pages, eps=c.rms_eps,
        )
        new_kv_pools.append(kv_upd)

        idx_p_new, idx_t_new, idx_d_new = batched_qsa_indexer_append_bf16(
          self._idx_pooled_arena[rank][q_ord],
          self._idx_tails_arena[rank][q_ord],
          self._idx_deads_arena[rank][q_ord],
          slot_ids_dev, idx_raw,
          eng._w_tensor(rank, f"{p}.indexer.k_norm.weight"),
          eng._cos_tab_dev[rank], eng._sin_tab_dev[rank], pos_dev,
          eps=c.rms_eps,
        )
        new_idx_pooled.append(idx_p_new)
        new_idx_tails.append(idx_t_new)
        new_idx_deads.append(idx_d_new)

        q_idx_bf16 = batched_qsa_indexer_q_prep_bf16(
          q_idx_in,
          eng._w_tensor(rank, f"{p}.indexer.q_norm.weight"),
          eng._cos_tab_dev[rank], eng._sin_tab_dev[rank], pos_dev,
          eps=c.rms_eps,
        )
        sel_ids, _, sel_cnt = batched_qsa_indexer_bf16_topk(
          idx_p_new, q_idx_bf16, idx_d_new,
          slot_ids_dev, pos_dev, total_blocks_dev,
          max_blocks=min(self._arena_idx_blocks, idx_max_blocks),
        )
        attn_ctx = batched_qsa_paged_decode_splitk(
          q_rot, gate_t, kv_upd, page_tables_dev, seq_ids_qsa_dev,
          sel_ids, sel_cnt, codec=codec, n_head=q_heads_l, n_head_kv=kv_heads_l,
          max_pages=self._arena_max_pages, max_sel=c.idx_top_k,
        )
        ctx_q8 = quantize_f32_to_q8_1(attn_ctx.reshape(B, q_heads_l * c.head_dim), B, q_heads_l * c.head_dim)
        mixer_local = q8_gemv_t(eng._w_raw(rank, f"{p}.attn_output.weight"), ctx_q8, c.n_embd, q_heads_l * c.head_dim, B)
      else:
        g_ord = c.gdn_ordinal(l)
        qkv, z_raw, alpha_raw, beta_raw = q8_gemv_t_fused4(
          eng._w_raw(rank, f"{p}.attn_qkv.weight"),
          eng._w_raw(rank, f"{p}.attn_gate.weight"),
          eng._w_raw(rank, f"{p}.ssm_alpha.weight"),
          eng._w_raw(rank, f"{p}.ssm_beta.weight"),
          xq_attn, c_local, v_local_dim, h_v_l, h_v_l, c.n_embd, B,
        )

        q_g, k_g, v_g, gate_g, beta_g, conv_new = batched_gdn_pre_decode(
          qkv, self._gdn_convs_arena[rank][g_ord], slot_ids_dev,
          eng._w_tensor(rank, f"{p}.ssm_conv1d.weight"),
          alpha_raw, beta_raw,
          eng._w_tensor(rank, f"{p}.ssm_dt.bias"),
          eng._w_tensor(rank, f"{p}.ssm_a"),
          h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps,
        )
        y_gdn, st_new = batched_gdn_step(
          self._gdn_states_arena[rank][g_ord], slot_ids_dev,
          q_g, k_g, v_g, gate_g, beta_g,
          z_raw.reshape(B, h_v_l, c.ssm_state_size),
          eng._w_tensor(rank, f"{p}.ssm_norm.weight"),
          h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps, state_dtype=gdn_dt,
        )
        new_gdn_states.append(st_new)
        new_gdn_convs.append(conv_new)
        y_q8 = quantize_f32_to_q8_1(y_gdn.reshape(B, v_local_dim), B, v_local_dim)
        mixer_local = q8_gemv_t(eng._w_raw(rank, f"{p}.ssm_out.weight"), y_q8, c.n_embd, v_local_dim, B)

      # 3. FFN HC Read
      R, mixed_ffn, inj_ffn, xq_ffn = hc_fused_decode(
        R,
        eng._w_tensor(rank, f"{p}.hc_ffn_norm.weight"),
        eng._w_raw(rank, f"{p}.hc_ffn_down.weight"),
        eng._w_raw(rank, f"{p}.hc_ffn_up.weight"),
        scratch_ar if use_ar else scratch_noar,
        err_dev,
        B,
        w_inj=eng._w_raw(rank, f"{p}.hc_ffn_inject.weight"),
        bo_in=mixer_local,
        inj_prev=inj_attn,
        mbox_vas=mbox_dec if use_ar else None,
        tag_buf=tag_buf if use_ar else None,
        r_bf16=r_bf16,
        emit_q8=True,
        call_id=2 * l,
        eps=c.rms_eps,
      )

      # 4. MoE
      route = router_topk_group(
        mixed_ffn,
        eng._w_tensor(rank, f"{p}.ffn_gate_inp.weight"),
        B,
        e_start=spec.expert_lo,
        n_local_experts=spec.expert_hi - spec.expert_lo,
        w_sh_gate=eng._w_tensor(rank, f"{p}.ffn_gate_inp_shexp.weight"),
        top_k=int(eng.cfg.moe_top_k),
        k_train=int(eng.cfg.model.n_expert_used),
        norm_calibration=str(eng.cfg.moe_topk_norm_calibration),
      )
      shexp_local = shexp_decode(
        xq_ffn,
        eng._w_raw(rank, f"{p}.ffn_gate_shexp.weight"),
        eng._w_raw(rank, f"{p}.ffn_up_shexp.weight"),
        eng._w_raw(rank, f"{p}.ffn_down_shexp.weight"),
        B,
        n_ff_local=n_ff_sh_l,
        sh_logit=None,
      )
      gu_signs = eng._had_signs_embd_dev[rank] if (eng.hadamard is None or eng.hadamard.uses_hadamard(l, ROLE_GATE)) else None
      d_signs = eng._had_signs_ff_dev[rank] if (eng.hadamard is None or eng.hadamard.uses_hadamard(l, ROLE_DOWN)) else None
      moe_local = tq2_moe_decode(
        mixed_ffn, eng._w_raw(rank, f"{p}.experts_tq2_t"), route, B,
        gu_signs=gu_signs, d_signs=d_signs,
        shexp_out=shexp_local, sh_logit=route["sh_logit"],
      )
      pending_bo = moe_local
      pending_inj = inj_ffn
      pending_call_id = 2 * l + 1

    # 5. Output HC Collapse + LM Head
    final_mixed, final_q8 = output_hc_collapse(
      R,
      eng._w_tensor(rank, "output_hc_norm.weight"),
      eng._w_raw(rank, "output_hc_down.weight"),
      eng._w_raw(rank, "output_hc_up.weight"),
      B,
      scratch=(scratch_ar if use_ar else scratch_noar),
      err_dev=err_dev,
      bo_in=pending_bo,
      inj_prev=pending_inj,
      mbox_vas=mbox_dec if use_ar else None,
      tag_buf=tag_buf if use_ar else None,
      r_bf16=r_bf16,
      emit_q8=True,
      call_id=pending_call_id,
      eps=c.rms_eps,
      return_r=False,
    )

    if greedy_lm:
      lm_v, lm_i = lm_head_q8_argmax(
        eng._w_raw(rank, "output.weight"), final_q8, v_local, c.n_embd, B,
        v0=spec.vocab_lo, mbox_vas=mbox_lm, tag_buf=tag_buf if use_ar else None, call_id=251,
      )
      lm_v = lm_v.reshape(B, 1)
      lm_i = lm_i.reshape(B, 1)
    else:
      lm_v, lm_i = lm_head_q8_topk(
        eng._w_raw(rank, "output.weight"), final_q8, v_local, c.n_embd, B,
        v0=spec.vocab_lo, topk=64, mbox_vas=mbox_lm, tag_buf=tag_buf if use_ar else None, call_id=250,
      )

    return {
      "lm_v": lm_v,
      "lm_i": lm_i,
      "last_hidden": final_mixed,
      "gdn_states": new_gdn_states,
      "gdn_convs": new_gdn_convs,
      "ple_hist": new_ple_hist,
      "idx_pooled": new_idx_pooled,
      "idx_tails": new_idx_tails,
      "idx_deads": new_idx_deads,
      "kv_pools": new_kv_pools,
      "tag_next": tag_buf,
    }

  def _decode_batch_gfx1100(
    self,
    seq_ids: List[int],
    token_ids: List[int],
    positions: Optional[Sequence[int]],
    kv_page_tables: Optional[Sequence[np.ndarray]],
    sampling_params: Dict[int, SamplingParams],
    bucket_size: int,
  ) -> Dict[int, VerifyOutcome]:
    from flash_next.engine import (
      TOKEN_NULL,
      _HostPinnedArray,
      merge_topk_two_ranks,
      ngram_hash_rows,
      sample_from_topk,
    )

    eng = self.engine
    self._ensure_arena()
    B = int(bucket_size)
    n_valid = len(seq_ids)
    assert 1 <= n_valid <= B

    slots = [eng._get_or_create_slot(int(sid)) for sid in seq_ids]
    arena_slots = [self._assign_arena_slot(int(sid)) for sid in seq_ids]

    toks_np = np.zeros((B,), dtype=np.int32)
    pos_np = np.full((B,), -1, dtype=np.int32)
    slot_ids_np = np.full((B,), -1, dtype=np.int32)
    tb_np = np.zeros((B,), dtype=np.int32)
    pt_np = np.full((B, self._arena_max_pages), -1, dtype=np.int32)
    ple_raw_np = np.zeros((B, eng.model_cfg.ple_n_heads, eng.model_cfg.ple_row_bytes_iq4nl), dtype=np.uint8)
    n_prev = eng.model_cfg.ple_ngram_size - 1
    ple_prev_lists: List[List[int]] = []

    for i, (slot, a_idx, tok) in enumerate(zip(slots, arena_slots, token_ids)):
      self._sync_slot_in_if_needed(slot, a_idx)
      fwd_pos = int(slot.model_pos) if positions is None else int(positions[i])
      toks_np[i] = int(tok)
      pos_np[i] = fwd_pos
      slot_ids_np[i] = int(a_idx)
      tb_np[i] = min(self._arena_idx_blocks, (fwd_pos + IDX_BLOCK) // IDX_BLOCK)
      has_new_pt = kv_page_tables is not None and i < len(kv_page_tables)
      src_pt = kv_page_tables[i] if has_new_pt else slot._last_pt_np
      if src_pt is not None:
        n_cp = min(len(src_pt), self._arena_max_pages)
        if n_cp > 0:
          pt_np[i, :n_cp] = np.asarray(src_pt[:n_cp], dtype=np.int32)
        if has_new_pt:
          slot._last_pt_np = np.asarray(src_pt, dtype=np.int32).copy()

      prev_before = list(slot.ple_prev_tokens[-n_prev:]) if len(slot.ple_prev_tokens) >= n_prev else ([TOKEN_NULL] * (n_prev - len(slot.ple_prev_tokens)) + list(slot.ple_prev_tokens))
      ple_prev_lists.append(prev_before)
      if eng.ple_prefetcher is not None:
        ple_rows = ngram_hash_rows([int(tok)], pos=None, prev_tokens=prev_before, consts=eng.ple_prefetcher.table.consts)
        ple_raw_np[i] = np.asarray(eng.ple_prefetcher.table.gather_raw_iq4nl(ple_rows, n_threads=1, prefetch=False), dtype=np.uint8)[0]

    max_cur_blocks = max(1, int(np.max(tb_np[:n_valid])))
    idx_max_blocks = 512 if max_cur_blocks <= 512 else min(self._arena_idx_blocks, ((max_cur_blocks + 4095) // 4096) * 4096)
    greedy_lm = all(float(sampling_params.get(int(sid), SamplingParams(temperature=0.0)).temperature) <= 0.0 for sid in seq_ids)
    jit_key = (B, int(greedy_lm), int(idx_max_blocks))

    if jit_key not in self._jit_cache:
      k_lm = 1 if greedy_lm else 64
      hp_all: List[_HostPinnedArray] = []
      def _mk(dev: str, shape: Tuple[int, ...], tdt: Any, ndt: Any) -> _HostPinnedArray:
        arr = _HostPinnedArray(dev, shape, tdt, ndt)
        hp_all.append(arr)
        return arr

      hp_toks = [_mk(d, (B,), dtypes.int32, np.int32) for d in eng.devices]
      hp_pos = [_mk(d, (B,), dtypes.int32, np.int32) for d in eng.devices]
      hp_sids = [_mk(d, (B,), dtypes.int32, np.int32) for d in eng.devices]
      hp_tb = [_mk(d, (B,), dtypes.int32, np.int32) for d in eng.devices]
      hp_ple = [_mk(d, (B, eng.model_cfg.ple_n_heads, eng.model_cfg.ple_row_bytes_iq4nl), dtypes.uint8, np.uint8) for d in eng.devices]
      hp_pt = [_mk(d, (B, self._arena_max_pages), dtypes.int32, np.int32) for d in eng.devices]
      hp_lm_v = [_mk(d, (B, k_lm), dtypes.float32, np.float32) for d in eng.devices]
      hp_lm_i = [_mk(d, (B, k_lm), dtypes.int32, np.int32) for d in eng.devices]
      hp_lh = _mk(eng.devices[0], (B, eng.model_cfg.n_embd), dtypes.float32, np.float32)
      seq_qsa_devs = [Tensor(np.arange(B, dtype=np.int32), dtype=dtypes.int32, device=d).realize() for d in eng.devices]
      self._batch_seq_ids_dev[B] = seq_qsa_devs

      io_entry = {
        "toks": hp_toks, "pos": hp_pos, "sids": hp_sids, "tb": hp_tb,
        "ple": hp_ple, "pt": hp_pt, "lm_v": hp_lm_v, "lm_i": hp_lm_i, "lh": hp_lh,
        "_all": hp_all,
      }
      self._jit_io[jit_key] = io_entry

      @TinyJit
      def _jitted_batch():
        rr: List[Dict[str, Any]] = []
        for r_i in range(eng.tp_size):
          pt_vram = hp_pt[r_i].tensor.contiguous()
          rr.append(self._build_rank_graph(
            r_i,
            hp_toks[r_i].tensor,
            hp_pos[r_i].tensor,
            hp_sids[r_i].tensor,
            seq_qsa_devs[r_i],
            hp_ple[r_i].tensor,
            hp_tb[r_i].tensor,
            pt_vram,
            B,
            greedy_lm=greedy_lm,
            idx_max_blocks=idx_max_blocks,
          ))
        fl: List[Tensor] = []
        c_m = eng.model_cfg
        for l in range(c_m.n_layers):
          if l == c_m.ple_layer:
            for r_i in range(eng.tp_size):
              fl.append(rr[r_i]["ple_hist"])
          if c_m.is_qsa(l):
            qo = c_m.qsa_ordinal(l)
            for r_i in range(eng.tp_size):
              fl.extend([
                rr[r_i]["idx_pooled"][qo],
                rr[r_i]["idx_tails"][qo],
                rr[r_i]["idx_deads"][qo],
                rr[r_i]["kv_pools"][qo],
              ])
          else:
            go = c_m.gdn_ordinal(l)
            for r_i in range(eng.tp_size):
              fl.append(rr[r_i]["gdn_states"][go])
              fl.append(rr[r_i]["gdn_convs"][go])
        for r_i in range(eng.tp_size):
          fl.append(hp_lm_v[r_i].tensor.assign(rr[r_i]["lm_v"].reshape(hp_lm_v[r_i].shape)))
          fl.append(hp_lm_i[r_i].tensor.assign(rr[r_i]["lm_i"].reshape(hp_lm_i[r_i].shape)))
          fl.append(rr[r_i]["tag_next"])
        fl.append(hp_lh.tensor.assign(rr[0]["last_hidden"].reshape(hp_lh.shape)))
        Tensor.realize(*fl)
        return rr

      self._jit_cache[jit_key] = _jitted_batch
    else:
      io_entry = self._jit_io[jit_key]

    for r_i in range(eng.tp_size):
      io_entry["toks"][r_i].write(toks_np)
      io_entry["pos"][r_i].write(pos_np)
      io_entry["sids"][r_i].write(slot_ids_np)
      io_entry["tb"][r_i].write(tb_np)
      io_entry["ple"][r_i].write(ple_raw_np)
      io_entry["pt"][r_i].write(pt_np)

    self._jit_cache[jit_key]()
    for d in eng.devices:
      Device[d].synchronize()
    rc = self._jit_run_count.get(jit_key, 0) + 1
    self._jit_run_count[jit_key] = rc
    if rc <= 2:
      for d in eng.devices:
        alloc = getattr(Device[d], "allocator", None)
        if alloc is not None and hasattr(alloc, "free_cache"):
          alloc.free_cache()

    err_mask = eng.gtt_cluster.read_watchdog_error()
    if err_mask != 0:
      eng._watchdog_errors += 1
      rec = eng.gtt_cluster.recover_after_error()
      raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} in BatchedDecodeExecutor (B={B}, recovered={rec})")

    v0_np = io_entry["lm_v"][0].read_copy()
    i0_np = io_entry["lm_i"][0].read_copy()
    if eng.tp_size == 2:
      v1_np = io_entry["lm_v"][1].read_copy()
      i1_np = io_entry["lm_i"][1].read_copy()
      top_v, top_i = merge_topk_two_ranks(v0_np, i0_np, v1_np, i1_np, k=(1 if greedy_lm else 64))
    else:
      top_v, top_i = v0_np, i0_np
    lh_np = io_entry["lh"].read_copy()

    outcomes: Dict[int, VerifyOutcome] = {}
    for i, (sid, slot, tok, prev_before) in enumerate(zip(seq_ids, slots, token_ids, ple_prev_lists)):
      sp = sampling_params.get(int(sid), SamplingParams(temperature=0.0))
      seen_tokens = slot.generated_history if (sp.repetition_penalty != 1.0 or sp.presence_penalty != 0.0) else None
      next_tok = sample_from_topk(top_v[i], top_i[i], sp, seen_tokens=seen_tokens, rng=slot.rng)
      new_pos = int(pos_np[i]) + 1
      slot.model_pos = new_pos
      slot.token_history.append(int(tok))
      slot.generated_history.append(int(next_tok))
      slot.ple_prev_tokens = (prev_before + [int(tok)])[-n_prev:]
      self._synced_epoch[int(sid)] = (id(slot), new_pos, len(slot.token_history))
      eng._decode_tokens_emitted += 1
      outcomes[int(sid)] = VerifyOutcome(
        accepted_tokens=[int(next_tok)],
        n_drafts_proposed=0,
        n_drafts_accepted=0,
        tap_hiddens=None,
        last_hidden=lh_np[i].astype(np.float32, copy=True),
      )
    eng._decode_calls += 1
    return outcomes

  def decode_batch(
    self,
    seq_ids: Sequence[int],
    token_ids: Sequence[int],
    *,
    positions: Optional[Sequence[int]] = None,
    kv_page_tables: Optional[Sequence[np.ndarray]] = None,
    sampling_params: Optional[Dict[int, SamplingParams]] = None,
  ) -> Dict[int, VerifyOutcome]:
    """Decode one token per active sequence `[seq_ids[0..n-1]]` as a fused `T=B` batch."""
    t0 = time.perf_counter()
    sids = [int(s) for s in seq_ids]
    toks = [int(t) for t in token_ids]
    assert len(sids) == len(toks)
    sp_map = sampling_params or {}

    if not sids:
      return {}

    if self.engine.mode != "gfx1100":
      pos_list = list(positions) if positions is not None else [self.engine._get_or_create_slot(s).model_pos for s in sids]
      ctrl = StepControl(
        seq_ids=sids,
        positions=pos_list,
        n_valid=len(sids),
        is_prefill=False,
        kv_page_tables=list(kv_page_tables) if kv_page_tables is not None else None,
      )
      res = self.engine.decode_step(
        seq_ids=sids,
        input_tokens=[[t] for t in toks],
        positions=pos_list,
        step_ctrl=ctrl,
        bucket_size=self.select_bucket(len(sids)),
        sampling_params=sp_map,
      )
      self._batched_calls += 1
      self._batched_tokens += len(sids)
      self._batched_ms += (time.perf_counter() - t0) * 1000.0
      return res

    if len(sids) == 1 or len(sids) > self.max_slots:
      pos_list = list(positions) if positions is not None else [self.engine._get_or_create_slot(s).model_pos for s in sids]
      ctrl = StepControl(
        seq_ids=sids,
        positions=pos_list,
        n_valid=len(sids),
        is_prefill=False,
        kv_page_tables=list(kv_page_tables) if kv_page_tables is not None else None,
      )
      for s in sids:
        self.sync_to_engine_slot(s)
      return self.engine.decode_step(
        seq_ids=sids,
        input_tokens=[[t] for t in toks],
        positions=pos_list,
        step_ctrl=ctrl,
        bucket_size=1,
        sampling_params=sp_map,
      )

    bucket_size = self.select_bucket(len(sids))
    outcomes = self._decode_batch_gfx1100(
      sids, toks, positions, kv_page_tables, sp_map, bucket_size,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    self.engine._decode_ms += dt_ms
    self._batched_calls += 1
    self._batched_tokens += len(sids)
    self._batched_ms += dt_ms
    return outcomes

  def decode_step(
    self,
    seq_ids: List[int],
    input_tokens: List[List[int]],
    positions: List[int],
    step_ctrl: StepControl,
    bucket_size: int,
    sampling_params: Dict[int, SamplingParams],
  ) -> Dict[int, VerifyOutcome]:
    """Drop-in `BackendRunner.decode_step` wrapper routing 1-tok multi-seq batches to `decode_batch`."""
    can_batch = (
      self.engine.mode == "gfx1100"
      and 2 <= len(seq_ids) <= self.max_slots
      and all(len(ts) == 1 for ts in input_tokens)
    )
    if can_batch:
      # Authoritative forward position is slot.model_pos (scheduler `positions` holds next-token index = model_pos + 1).
      return self.decode_batch(
        seq_ids,
        [int(ts[0]) for ts in input_tokens],
        positions=None,
        kv_page_tables=step_ctrl.kv_page_tables,
        sampling_params=sampling_params,
      )
    for sid in seq_ids:
      self.sync_to_engine_slot(int(sid))
    return self.engine.decode_step(seq_ids, input_tokens, positions, step_ctrl, bucket_size, sampling_params)


# ---------------------------------------------------------------------------
# 5. Offline DEV=CPU UOp Graph Builder & gfx1100 Audit Registry
# ---------------------------------------------------------------------------

def build_batched_decode_uop_graph(
  *,
  B: int = 4,
  max_slots: int = 8,
  max_blocks: int = 8192,
  codec: Literal["k8v4", "t3tcq"] = "k8v4",
  gdn_state_dtype: Literal["fp32", "fp16"] = "fp32",
  device: str = "CPU",
) -> Dict[str, Tensor]:
  """Build full gfx1100 batched decode TinyGrad Ops.PROGRAM UOp graphs on DEV=CPU (0 GPU touch!)."""
  from flash_next.config import ModelConfig, ShardingSpec
  from flash_next.engine import GTTMailboxCluster
  from flash_next.kernels.gtt_hc import HC_DIM, HC_LR, hc_decode_scratch_floats
  from flash_next.kernels.q8_linear import Q8_0_BLOCK_BYTES
  from flash_next.kernels.tq2_moe import (
    EXPERT_BLOB_BYTES,
    N_EXPERT as GFX_N_EXPERT,
    N_EXPERT_LOCAL as GFX_N_EXPERT_LOCAL,
    N_FF as GFX_N_FF,
  )

  mcfg = ModelConfig()
  spec = ShardingSpec.for_rank(mcfg, 0, tp_size=2)
  h_k_l = len(spec.gdn_k_heads)
  h_v_l = len(spec.gdn_v_heads)
  c_local = (2 * h_k_l + h_v_l) * 128
  v_dim_l = h_v_l * 128
  nh_l = len(spec.qsa_q_heads)
  nkv_l = len(spec.qsa_kv_heads)
  n_ff_sh_l = spec.shexp_hi - spec.shexp_lo
  v_local = spec.vocab_hi - spec.vocab_lo
  max_pages = 32

  with GTTMailboxCluster((device, device), n_embd=mcfg.n_embd, max_prefill_t=64) as mbox:
    mbox_dec = mbox.va_table("decode_bf16", 0)
    mbox_lm = mbox.va_table("lm_head", 0)
    tag_buf = mbox.tag_buf(0)
    err_dev = mbox.err_dev(0)

    R = Tensor.empty(B, 4, mcfg.n_embd, dtype=dtypes.uint16, device=device)
    scratch = Tensor.empty(hc_decode_scratch_floats(B), dtype=dtypes.float32, device=device)
    w_hc_norm = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
    w_hc_down = Tensor.empty(HC_LR * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    w_hc_up = Tensor.empty(HC_DIM * (HC_LR // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    w_hc_inj = Tensor.empty(4 * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)

    slot_ids = Tensor.empty(B, dtype=dtypes.int32, device=device)
    seq_ids = Tensor.empty(B, dtype=dtypes.int32, device=device)
    pos_t = Tensor.empty(B, dtype=dtypes.int32, device=device)
    tb_t = Tensor.empty(B, dtype=dtypes.int32, device=device)

    # 1. Layer-0 Batched GDN (stacked [max_slots, ...])
    R1, mixed_gdn, inj_gdn, xq_gdn = hc_fused_decode(
      R, w_hc_norm, w_hc_down, w_hc_up, scratch, err_dev, B,
      w_inj=w_hc_inj, r_bf16=True, emit_q8=True,
    )
    w_qkv = Tensor.empty(c_local * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    w_z = Tensor.empty(v_dim_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    w_ab = Tensor.empty(h_v_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    w_ssm_out = Tensor.empty(mcfg.n_embd * (v_dim_l // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    qkv = q8_gemv_t(w_qkv, xq_gdn, c_local, mcfg.n_embd, B)
    z_g = q8_gemv_t(w_z, xq_gdn, v_dim_l, mcfg.n_embd, B)
    a_g = q8_gemv_t(w_ab, xq_gdn, h_v_l, mcfg.n_embd, B)
    b_g = q8_gemv_t(w_ab, xq_gdn, h_v_l, mcfg.n_embd, B)

    conv_arena = Tensor.empty(max_slots, c_local, 3, dtype=dtypes.float32, device=device)
    conv_w = Tensor.empty(c_local, 4, dtype=dtypes.float32, device=device)
    dt_b = Tensor.empty(h_v_l, dtype=dtypes.float32, device=device)
    ssm_a = Tensor.empty(h_v_l, dtype=dtypes.float32, device=device)
    st_dt = dtypes.float32 if gdn_state_dtype == "fp32" else dtypes.float16
    gdn_arena = Tensor.empty(max_slots, h_v_l, 128, 128, dtype=st_dt, device=device)
    ssm_n = Tensor.empty(128, dtype=dtypes.float32, device=device)

    q_g, k_g, v_g, gate_g, beta_g, conv_new = batched_gdn_pre_decode(
      qkv, conv_arena, slot_ids, conv_w, a_g, b_g, dt_b, ssm_a, h_k=h_k_l, h_v=h_v_l,
    )
    y_gdn, st_new = batched_gdn_step(
      gdn_arena, slot_ids, q_g, k_g, v_g, gate_g, beta_g, z_g.reshape(B, h_v_l, 128), ssm_n,
      h_k=h_k_l, h_v=h_v_l, state_dtype=gdn_state_dtype,
    )
    gdn_out = q8_gemv_t(w_ssm_out, quantize_f32_to_q8_1(y_gdn.reshape(B, v_dim_l), B, v_dim_l), mcfg.n_embd, v_dim_l, B)

    # 2. Layer-1 Batched PLE (stacked [max_slots, 10240, 9])
    ple_raw = Tensor.empty(B, 16, 90, dtype=dtypes.uint8, device=device)
    ple_hist_arena = Tensor.empty(max_slots, HC_DIM, PLE_HIST_ROWS, dtype=dtypes.float32, device=device)
    ple_wk = Tensor.empty(HC_DIM, mcfg.n_embd, dtype=dtypes.uint16, device=device)
    ple_wv = Tensor.empty(mcfg.n_embd, mcfg.n_embd, dtype=dtypes.uint16, device=device)
    ple_nk = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
    ple_nq = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
    ple_nc = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
    ple_cw = Tensor.empty(HC_DIM, 4, dtype=dtypes.float16, device=device)
    ple_out, ple_h_new = batched_ple_iq4nl_dequant_and_forward(
      Tensor.empty(B, HC_DIM, dtype=dtypes.float32, device=device),
      ple_hist_arena, slot_ids, ple_nk, ple_nq, ple_nc, ple_cw,
      raw_iq4nl=ple_raw, w_key_bf16=ple_wk, w_val_bf16=ple_wv,
    )

    # 3. Layer-3 Batched QSA (k8v4 / t3tcq, bypass + 2-pass top-512, per-seq Split-K)
    q_full = Tensor.empty(B, nh_l * 2 * HEAD_DIM, dtype=dtypes.float32, device=device)
    k_in = Tensor.empty(B, nkv_l * HEAD_DIM, dtype=dtypes.float32, device=device)
    v_in = Tensor.empty(B, nkv_l * HEAD_DIM, dtype=dtypes.float32, device=device)
    page_bytes = T3TCQ_PAGE_BYTES if codec == "t3tcq" else K8V4_PAGE_BYTES
    kv_pool = Tensor.empty(max_slots * max_pages * nkv_l * page_bytes, dtype=dtypes.uint8, device=device)
    w_qn = Tensor.empty(HEAD_DIM, dtype=dtypes.float32, device=device)
    w_kn = Tensor.empty(HEAD_DIM, dtype=dtypes.float32, device=device)
    cos_t = Tensor.empty(128, 32, dtype=dtypes.float32, device=device)
    sin_t = Tensor.empty(128, 32, dtype=dtypes.float32, device=device)
    pt_t = Tensor.empty(B, max_pages, dtype=dtypes.int32, device=device)
    q_r, gate_r, kv_u = batched_qsa_prep_and_append(
      q_full, k_in, v_in, kv_pool, w_qn, w_kn, cos_t, sin_t, pt_t, seq_ids, pos_t,
      codec=codec, n_head=nh_l, n_head_kv=nkv_l, max_pages=max_pages,
    )
    idx_p, idx_t, idx_d = batched_qsa_indexer_append_bf16(
      Tensor.empty(max_slots, max_blocks, IDX_KEY_DIM, dtype=dtypes.uint16, device=device),
      Tensor.empty(max_slots, 3, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
      Tensor.empty(max_slots, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
      slot_ids,
      Tensor.empty(B, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
      Tensor.empty(IDX_KEY_DIM, dtype=dtypes.float32, device=device),
      cos_t, sin_t, pos_t,
    )
    q_idx_bf16 = batched_qsa_indexer_q_prep_bf16(
      Tensor.empty(B, IDX_Q_HEADS, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
      Tensor.empty(IDX_KEY_DIM, dtype=dtypes.float32, device=device),
      cos_t, sin_t, pos_t,
    )
    sel_ids, sel_blks, sel_cnt = batched_qsa_indexer_bf16_topk(
      idx_p, q_idx_bf16, idx_d, slot_ids, pos_t, tb_t, max_blocks=max_blocks,
    )
    sel_ids_bp, sel_blks_bp, sel_cnt_bp = batched_qsa_indexer_bf16_topk(
      idx_p, q_idx_bf16, idx_d, slot_ids, pos_t, tb_t, max_blocks=512,
    )
    qsa_out = batched_qsa_paged_decode_splitk(
      q_r, gate_r, kv_u, pt_t, seq_ids, sel_ids, sel_cnt,
      codec=codec, n_head=nh_l, n_head_kv=nkv_l, max_pages=max_pages,
    )

    # 4. Downstream Fused HC + MoE + LM Head
    R2, mixed_ffn, inj_ffn, xq_ffn = hc_fused_decode(
      R1, w_hc_norm, w_hc_down, w_hc_up, scratch, err_dev, B,
      w_inj=w_hc_inj, bo_in=gdn_out, inj_prev=inj_gdn,
      mbox_vas=mbox_dec, tag_buf=tag_buf, r_bf16=True, emit_q8=True, call_id=0,
    )
    route = router_topk_group(
      mixed_ffn,
      Tensor.empty(GFX_N_EXPERT, mcfg.n_embd, dtype=dtypes.float32, device=device),
      B,
      e_start=0,
      n_local_experts=GFX_N_EXPERT_LOCAL,
      w_sh_gate=Tensor.empty(mcfg.n_embd, dtype=dtypes.float32, device=device),
    )
    sh_out = shexp_decode(
      xq_ffn,
      Tensor.empty(n_ff_sh_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device),
      Tensor.empty(n_ff_sh_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device),
      Tensor.empty(mcfg.n_embd * (n_ff_sh_l // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device),
      B,
      n_ff_local=n_ff_sh_l,
    )
    moe_out = tq2_moe_decode(
      mixed_ffn,
      Tensor.empty(GFX_N_EXPERT_LOCAL * EXPERT_BLOB_BYTES, dtype=dtypes.uint8, device=device),
      route,
      B,
      gu_signs=Tensor.empty(mcfg.n_embd, dtype=dtypes.float32, device=device),
      d_signs=Tensor.empty(GFX_N_FF, dtype=dtypes.float32, device=device),
      shexp_out=sh_out,
      sh_logit=route["sh_logit"],
    )
    final_h, final_q8 = output_hc_collapse(
      R2, w_hc_norm, w_hc_down, w_hc_up, B,
      scratch=scratch, err_dev=err_dev, bo_in=moe_out, inj_prev=inj_ffn,
      mbox_vas=mbox_dec, tag_buf=tag_buf, r_bf16=True, emit_q8=True, call_id=95,
    )
    w_lm = Tensor.empty(v_local * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
    lm_v, lm_i = lm_head_q8_topk(
      w_lm, final_q8, v_local, mcfg.n_embd, B, v0=0, topk=64, mbox_vas=mbox_lm, tag_buf=tag_buf, call_id=250,
    )
    arg_v, arg_i = lm_head_q8_argmax(
      w_lm, final_q8, v_local, mcfg.n_embd, B, v0=0, mbox_vas=mbox_lm, tag_buf=tag_buf, call_id=251,
    )
    return {
      "gdn_conv_arena": conv_new,
      "gdn_state_arena": st_new,
      "gdn_out": gdn_out,
      "ple_out": ple_out,
      "ple_hist_arena": ple_h_new,
      "qsa_kv_pool": kv_u,
      "idx_pooled_arena": idx_p,
      "idx_tail_arena": idx_t,
      "idx_dead_arena": idx_d,
      "sel_ids": sel_ids,
      "sel_blks": sel_blks,
      "sel_cnt": sel_cnt,
      "sel_ids_bypass": sel_ids_bp,
      "sel_blks_bypass": sel_blks_bp,
      "sel_cnt_bypass": sel_cnt_bp,
      "qsa_out": qsa_out,
      "moe_out": moe_out,
      "final_hidden": final_h,
      "lm_topk_val": lm_v,
      "lm_topk_id": lm_i,
      "lm_argmax_val": arg_v,
      "lm_argmax_id": arg_i,
    }


def list_batched_decode_kernels_for_audit() -> List[Tuple[str, str]]:
  """Returns (kernel_name, HIP_source) pairs covering all batched decode kernels for gfx1100 auditing."""
  return [
    ("batched_gdn_pre_decode_b2_hk8_hv24",                     batched_gdn_pre_decode_src(2, h_k=8, h_v=24)),
    ("batched_gdn_pre_decode_b4_hk8_hv24",                     batched_gdn_pre_decode_src(4, h_k=8, h_v=24)),
    ("batched_gdn_pre_decode_b8_hk8_hv24",                     batched_gdn_pre_decode_src(8, h_k=8, h_v=24)),
    ("batched_gdn_step_b2_hk8_hv24_fp32",                      batched_gdn_step_src(2, h_k=8, h_v=24, state_dtype="fp32")),
    ("batched_gdn_step_b4_hk8_hv24_fp32",                      batched_gdn_step_src(4, h_k=8, h_v=24, state_dtype="fp32")),
    ("batched_gdn_step_b4_hk8_hv24_fp16",                      batched_gdn_step_src(4, h_k=8, h_v=24, state_dtype="fp16")),
    ("batched_gdn_step_b8_hk8_hv24_fp16",                      batched_gdn_step_src(8, h_k=8, h_v=24, state_dtype="fp16")),
    ("batched_ple_conv_forward_b4",                            batched_ple_conv_forward_src(4)),
    ("batched_ple_conv_forward_b8",                            batched_ple_conv_forward_src(8)),
    ("batched_qsa_prep_and_append_k8v4_b4_h12_kv1",            batched_qsa_prep_and_append_k8v4_src(4, n_head=12, n_head_kv=1)),
    ("batched_qsa_prep_and_append_t3tcq_b4_h12_kv1",           batched_qsa_prep_and_append_t3tcq_src(4, n_head=12, n_head_kv=1)),
    ("batched_qsa_indexer_append_bf16_b4_mb8192",              batched_qsa_indexer_append_bf16_src(4, max_blocks=8192)),
    ("batched_qsa_indexer_q_prep_bf16_b4",                     batched_qsa_indexer_q_prep_bf16_src(4)),
    ("batched_qsa_indexer_fast_bypass_b4",                     batched_qsa_indexer_fast_bypass_src(4)),
    ("batched_qsa_indexer_bf16_decode_pass1_b4_mb8192_s32_sb256_as8192", batched_qsa_indexer_bf16_decode_pass1_src(4, 8192, 32, 256, 8192)),
    ("batched_qsa_indexer_bf16_dense_topk_pass2_b4_mb8192",    batched_qsa_indexer_bf16_dense_topk_pass2_src(4, 8192)),
    ("batched_qsa_paged_decode_splitk_k8v4_b2_h12_sp48",       batched_qsa_paged_decode_splitk_k8v4_src(2, n_head=12, n_head_kv=1, n_splits=48)),
    ("batched_qsa_paged_decode_splitk_k8v4_b4_h12_sp24",       batched_qsa_paged_decode_splitk_k8v4_src(4, n_head=12, n_head_kv=1, n_splits=24)),
    ("batched_qsa_paged_decode_splitk_k8v4_b8_h12_sp16",       batched_qsa_paged_decode_splitk_k8v4_src(8, n_head=12, n_head_kv=1, n_splits=16)),
    ("batched_qsa_paged_decode_splitk_t3tcq_b4_h12_sp24",      batched_qsa_paged_decode_splitk_t3tcq_src(4, n_head=12, n_head_kv=1, n_splits=24)),
  ]

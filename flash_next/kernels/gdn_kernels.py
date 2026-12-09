"""RDNA3 (gfx1100) Custom HIP->LLVM-IR Kernel Suite for Qwen3.8-Flash-Next GDN (Gated Delta-Net).

Supports both 2-GPU TP sharding (h_k=8, h_v=24, C=5120) and single-GPU unsharded (h_k=16, h_v=48, C=10240),
using modulo head pairing (k_head = v_head % h_k) throughout.

Kernels:
  1. gdn_pre_decode_kernel         -- Fused 4-tap Conv1d + SiLU-before-split + float64 L2-Norm (Q, K only; NOT V!)
                                      + 1/sqrt(128) Q-scale + softplus/sigmoid gates + conv-state snapshot (T=1..16)
  2. gdn_pre_prefill_kernel        -- Parallel chunked prefill Conv1d + SiLU + float64 L2-Norm + gates (race-free)
  3. gdn_step_snap_kernel          -- Register-resident multi-token GDN decode (T=1..16) with decay-before-update,
                                      fused RMSNorm * sigmoid(z) (SIGMOID, NOT SiLU!), in-kernel snapshot for t < T-1,
                                      supporting both FP32 and FP16 recurrent state
  4. gdn_rollback_kernel           -- Instant vectorized GDN state rollback from snap_state[accept_idx] (FP32 / FP16)
  5. gdn_conv_rollback_kernel      -- Instant vectorized GDN conv_state rollback from snap_conv[accept_idx]
  6. gdn_chunk64_wy_prefill_kernel -- Register-resident WY Chunk-64 prefill via RDNA3 v_wmma_f32_16x16x16_{f16,bf16}
  7. gdn_out_norm_prefill_kernel   -- Fused float64 RMSNorm(oc, ssm_norm) * sigmoid(z) across prefill tokens
"""
from __future__ import annotations

import math
from typing import List, Literal, Optional, Tuple

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.renderer import Estimates

from flash_next.kernels.compiler import (
  DEFAULT_ARCH,
  MAX_LDS_BYTES,
  RDNA3_PRELUDE,
  SUPPORTED_AMD_RELOCS,
  KernelInspection,
  compile_and_inspect_gfx1100,
  get_device_arch,
  hip_to_llvm_ir,
  make_program_fxn,
)


# ---------------------------------------------------------------------------
# GDN Device Helpers (appended to RDNA3_PRELUDE; 0 libcalls, 0 spills)
# ---------------------------------------------------------------------------

GDN_EXTRA_DEV = r"""
DEV float gdn_expf(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
DEV float gdn_logf(float x) { return __builtin_amdgcn_logf(x) * 0.6931471805599453f; }
DEV float gdn_sigmoid(float x) { return 1.0f / (1.0f + gdn_expf(-x)); }
DEV float gdn_silu(float x) { return x * gdn_sigmoid(x); }
DEV float gdn_softplus(float x) { return x > 20.0f ? x : gdn_logf(1.0f + gdn_expf(x)); }

// Full 53-bit IEEE float64 reciprocal square root via hardware v_rsq_f64 + 2 Newton-Raphson steps
DEV double gdn_rsqrt_f64(double x) {
  double y = __builtin_amdgcn_rsq(x);
  y = y * (1.5 - 0.5 * x * y * y);
  y = y * (1.5 - 0.5 * x * y * y);
  return y;
}

DEV float gdn_ld_f16(const f16* p) {
  return f16_to_f32(ld_u16((const u8*)p));
}
"""

_GDN_HEADER = RDNA3_PRELUDE + GDN_EXTRA_DEV


# ---------------------------------------------------------------------------
# 1. Fused GDN Pre-Step: Conv1d + SiLU-before-split + float64 L2-Norm (Q, K)
#    + 1/sqrt(128) Q-scale + softplus/sigmoid gates + conv-state snapshot
# ---------------------------------------------------------------------------

def gdn_pre_decode_src(
  T: int,
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  eps: float = 1e-6,
  emit_snap: bool = True,
  kernel_name: Optional[str] = None,
) -> str:
  assert S == 128 and 1 <= T <= 32 and h_v % h_k == 0
  C = (2 * h_k + h_v) * S
  N_HEADS_TOTAL = 2 * h_k + h_v
  INV_SQRT_S = 1.0 / math.sqrt(float(S))
  kname = kernel_name or f"gdn_pre_decode_t{T}_hk{h_k}_hv{h_v}" + ("_snap" if emit_snap else "")
  snap_arg = "float* __restrict__ snap_conv, " if emit_snap else ""
  if emit_snap and T > 1:
    snap_write = f"""if (t + 1u < {T}u) {{
      const u64 sb = ((u64)t * {C}ull + (u64)c) * 3ull;
      snap_conv[sb + 0u] = s0;
      snap_conv[sb + 1u] = s1;
      snap_conv[sb + 2u] = s2;
    }}"""
  else:
    snap_write = ""

  return _GDN_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    float* __restrict__ conv_state,
    {snap_arg}const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a) {{
  __attribute__((shared)) double smem[128];
  const u32 head_idx = wg_id();
  if (head_idx >= {N_HEADS_TOTAL}u) return;
  const u32 d = tid();
  const u32 c = head_idx * {S}u + d;

  const u64 cs_base = (u64)c * 3ull;
  float s0 = conv_state[cs_base + 0u];
  float s1 = conv_state[cs_base + 1u];
  float s2 = conv_state[cs_base + 2u];
  const u64 cw_base = (u64)c * 4ull;
  const float w0 = conv_w[cw_base + 0u];
  const float w1 = conv_w[cw_base + 1u];
  const float w2 = conv_w[cw_base + 2u];
  const float w3 = conv_w[cw_base + 3u];

  const bool is_q = head_idx < {h_k}u;
  const bool is_k = (head_idx >= {h_k}u) && (head_idx < {2 * h_k}u);
  const bool is_v = head_idx >= {2 * h_k}u;
  const u32 vh = is_v ? (head_idx - {2 * h_k}u) : 0u;
  const float dt_h = (is_v && d == 0u) ? dt_bias[vh] : 0.0f;
  const float a_h  = (is_v && d == 0u) ? ssm_a[vh] : 0.0f;

  for (u32 t = 0u; t < {T}u; ++t) {{
    const float x = qkv[(u64)t * {C}ull + c];
    const float conv_val = __builtin_fmaf(s0, w0, __builtin_fmaf(s1, w1, __builtin_fmaf(s2, w2, x * w3)));
    s0 = s1; s1 = s2; s2 = x;
    {snap_write}
    // SiLU BEFORE split on ALL channels (Q, K, V)
    const float y = gdn_silu(conv_val);

    if (is_q || is_k) {{
      // Exact float64 L2-Norm on Q and K ONLY (NOT V!)
      smem[d] = (double)y * (double)y;
      BAR();
      if (d < 64u) smem[d] += smem[d + 64u];
      BAR();
      if (d < 32u) smem[d] += smem[d + 32u];
      BAR();
      if (d < 16u) smem[d] += smem[d + 16u];
      BAR();
      if (d < 8u)  smem[d] += smem[d + 8u];
      BAR();
      if (d < 4u)  smem[d] += smem[d + 4u];
      BAR();
      if (d < 2u)  smem[d] += smem[d + 2u];
      BAR();
      if (d == 0u) smem[0] = gdn_rsqrt_f64(smem[0] + smem[1] + {eps!r});
      BAR();
      const float inv = (float)smem[0];
      if (is_q) {{
        q_out[(u64)t * {h_k * S}ull + head_idx * {S}u + d] = y * inv * {INV_SQRT_S!r}f;
      }} else {{
        k_out[(u64)t * {h_k * S}ull + (head_idx - {h_k}u) * {S}u + d] = y * inv;
      }}
    }} else {{
      // V: SiLU only, NO L2-Norm!
      v_out[(u64)t * {h_v * S}ull + vh * {S}u + d] = y;
      if (d == 0u) {{
        const float ar = alpha_raw[(u64)t * {h_v}ull + vh] + dt_h;
        const float br = beta_raw[(u64)t * {h_v}ull + vh];
        gate_out[(u64)t * {h_v}ull + vh] = gdn_softplus(ar) * a_h;
        beta_out[(u64)t * {h_v}ull + vh] = gdn_sigmoid(br);
      }}
    }}
  }}
  conv_state[cs_base + 0u] = s0;
  conv_state[cs_base + 1u] = s1;
  conv_state[cs_base + 2u] = s2;
}}
"""


def gdn_pre_prefill_src(
  T: int,
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  assert S == 128 and T >= 1 and h_v % h_k == 0
  C = (2 * h_k + h_v) * S
  N_HEADS_TOTAL = 2 * h_k + h_v
  INV_SQRT_S = 1.0 / math.sqrt(float(S))
  kname = kernel_name or f"gdn_pre_prefill_t{T}_hk{h_k}_hv{h_v}"
  return _GDN_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    float* __restrict__ conv_state_out,
    const float* __restrict__ conv_state_in,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a) {{
  __attribute__((shared)) double smem[128];
  const u32 idx = wg_id();
  const u32 t = idx / {N_HEADS_TOTAL}u;
  const u32 head_idx = idx % {N_HEADS_TOTAL}u;
  if (t >= {T}u) return;
  const u32 d = tid();
  const u32 c = head_idx * {S}u + d;

  const u64 cs_base = (u64)c * 3ull;
  const float x0 = (t >= 3u) ? qkv[(u64)(t - 3u) * {C}ull + c] : conv_state_in[cs_base + t];
  const float x1 = (t >= 2u) ? qkv[(u64)(t - 2u) * {C}ull + c] : conv_state_in[cs_base + t + 1u];
  const float x2 = (t >= 1u) ? qkv[(u64)(t - 1u) * {C}ull + c] : conv_state_in[cs_base + t + 2u];
  const float x3 = qkv[(u64)t * {C}ull + c];

  const u64 cw_base = (u64)c * 4ull;
  const float conv_val = __builtin_fmaf(x0, conv_w[cw_base + 0u],
                         __builtin_fmaf(x1, conv_w[cw_base + 1u],
                         __builtin_fmaf(x2, conv_w[cw_base + 2u],
                                        x3 * conv_w[cw_base + 3u])));

  if (t + 1u == {T}u) {{
    conv_state_out[cs_base + 0u] = x1;
    conv_state_out[cs_base + 1u] = x2;
    conv_state_out[cs_base + 2u] = x3;
  }}

  const float y = gdn_silu(conv_val);
  if (head_idx < {2 * h_k}u) {{
    smem[d] = (double)y * (double)y;
    BAR();
    if (d < 64u) smem[d] += smem[d + 64u];
    BAR();
    if (d < 32u) smem[d] += smem[d + 32u];
    BAR();
    if (d < 16u) smem[d] += smem[d + 16u];
    BAR();
    if (d < 8u)  smem[d] += smem[d + 8u];
    BAR();
    if (d < 4u)  smem[d] += smem[d + 4u];
    BAR();
    if (d < 2u)  smem[d] += smem[d + 2u];
    BAR();
    if (d == 0u) smem[0] = gdn_rsqrt_f64(smem[0] + smem[1] + {eps!r});
    BAR();
    const float inv = (float)smem[0];
    if (head_idx < {h_k}u) {{
      q_out[(u64)t * {h_k * S}ull + head_idx * {S}u + d] = y * inv * {INV_SQRT_S!r}f;
    }} else {{
      k_out[(u64)t * {h_k * S}ull + (head_idx - {h_k}u) * {S}u + d] = y * inv;
    }}
  }} else {{
    const u32 vh = head_idx - {2 * h_k}u;
    v_out[(u64)t * {h_v * S}ull + vh * {S}u + d] = y;
    if (d == 0u) {{
      const float ar = alpha_raw[(u64)t * {h_v}ull + vh] + dt_bias[vh];
      const float br = beta_raw[(u64)t * {h_v}ull + vh];
      gate_out[(u64)t * {h_v}ull + vh] = gdn_softplus(ar) * ssm_a[vh];
      beta_out[(u64)t * {h_v}ull + vh] = gdn_sigmoid(br);
    }}
  }}
}}
"""


# ---------------------------------------------------------------------------
# 2. Register-Resident GDN Multi-Token Decode + In-Kernel Snapshot (T=1..16)
#    Decay BEFORE update: S *= exp(g); d = (v - S@k)*beta; S += k*d^T; o = S@q
#    Fused output: y = rms_norm_f64(o, ssm_norm, eps) * sigmoid(z) [SIGMOID!]
# ---------------------------------------------------------------------------

def gdn_step_snap_src(
  T: int,
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  eps: float = 1e-6,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
  emit_snap: bool = True,
  kernel_name: Optional[str] = None,
) -> str:
  assert S == 128 and 1 <= T <= 32 and h_v % h_k == 0 and state_dtype in ("fp32", "fp16")
  st_t = "float" if state_dtype == "fp32" else "f16"
  kname = kernel_name or f"gdn_step_snap_t{T}_hk{h_k}_hv{h_v}_{state_dtype}" + ("_snap" if emit_snap else "")
  snap_arg = f"{st_t}* __restrict__ snap_state, " if emit_snap else ""

  def _ld_s(expr: str) -> str:
    return f"({expr})" if state_dtype == "fp32" else f"gdn_ld_f16(&({expr}))"

  def _st_s(lhs: str, rhs: str) -> str:
    return f"{lhs} = ({rhs});" if state_dtype == "fp32" else f"{lhs} = f32_to_f16_clamped({rhs});"

  load_lines = "\n  ".join(
    f"float s{r} = {_ld_s(f'state[s_head + (u64)(r0 + {r}u) * {S}u + col]')};"
    for r in range(32)
  )
  decay_kv_lines = "\n    ".join(
    f"s{r} *= g; kv = __builtin_fmaf(s{r}, sk[r0 + {r}u], kv);"
    for r in range(32)
  )
  upd_o_lines = "\n    ".join(
    f"s{r} = __builtin_fmaf(sk[r0 + {r}u], delta, s{r}); o_part = __builtin_fmaf(s{r}, sq[r0 + {r}u], o_part);"
    for r in range(32)
  )
  if emit_snap and T > 1:
    snap_body = "\n      ".join(
      _st_s(f"snap_state[snap_base + (u64)(r0 + {r}u) * {S}u + col]", f"s{r}")
      for r in range(32)
    )
    snap_block = f"""if (t + 1u < {T}u) {{
      const u64 snap_base = ((u64)t * {h_v}ull + (u64)h) * {S * S}ull;
      {snap_body}
    }}"""
  else:
    snap_block = ""

  store_lines = "\n  ".join(
    _st_s(f"state[s_head + (u64)(r0 + {r}u) * {S}u + col]", f"s{r}")
    for r in range(32)
  )

  return _GDN_HEADER + rf"""
KERNEL({kname}, 512)(
    float* __restrict__ y_out,
    {st_t}* __restrict__ state,
    {snap_arg}const float* __restrict__ q,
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
  __attribute__((shared)) double smem_norm[128];

  const u32 h = wg_id();
  if (h >= {h_v}u) return;
  const u32 tidx = tid();
  const u32 col = tidx & 127u;
  const u32 rg  = tidx >> 7;
  const u32 r0  = rg * 32u;
  const u32 qh  = h % {h_k}u;       // MODULO head pairing!
  const u64 s_head = (u64)h * {S * S}ull;

  // Hold 32 state rows/thread in VGPRs across all T tokens (0 scratch spills!)
  {load_lines}

  #pragma nounroll
  for (u32 t = 0u; t < {T}u; ++t) {{
    if (tidx < {S}u) {{
      const u64 qk_off = (u64)t * {h_k * S}ull + (u64)qh * {S}u + tidx;
      sk[tidx] = k[qk_off];
      sq[tidx] = q[qk_off];
    }}
    BAR();

    const float g = gdn_expf(gate[(u64)t * {h_v}ull + h]);
    const float b = beta[(u64)t * {h_v}ull + h];

    // Step 1: Decay BEFORE update + partial S @ k
    float kv = 0.0f;
    {decay_kv_lines}
    red_kv[rg][col] = kv;
    BAR();

    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const u64 vh_off = (u64)t * {h_v * S}ull + (u64)h * {S}u + col;
    const float delta = (v[vh_off] - kv_col) * b;

    // Step 2: Rank-1 update S += k * delta^T + output readout o = S @ q
    float o_part = 0.0f;
    {upd_o_lines}
    {snap_block}
    red_o[rg][col] = o_part;
    BAR();

    // Step 3: Exact float64 RMSNorm(o, ssm_norm, eps) * sigmoid(z) [SIGMOID, NOT SiLU!]
    float oc = 0.0f;
    if (rg == 0u) {{
      oc = red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col];
      smem_norm[col] = (double)oc * (double)oc;
    }}
    BAR();
    if (rg == 0u && col < 64u) smem_norm[col] += smem_norm[col + 64u];
    BAR();
    if (rg == 0u && col < 32u) smem_norm[col] += smem_norm[col + 32u];
    BAR();
    if (rg == 0u && col < 16u) smem_norm[col] += smem_norm[col + 16u];
    BAR();
    if (rg == 0u && col < 8u)  smem_norm[col] += smem_norm[col + 8u];
    BAR();
    if (rg == 0u && col < 4u)  smem_norm[col] += smem_norm[col + 4u];
    BAR();
    if (rg == 0u && col < 2u)  smem_norm[col] += smem_norm[col + 2u];
    BAR();
    if (tidx == 0u) smem_norm[0] = gdn_rsqrt_f64((smem_norm[0] + smem_norm[1]) * (1.0 / 128.0) + {eps!r});
    BAR();
    if (rg == 0u) {{
      const float inv = (float)smem_norm[0];
      y_out[vh_off] = oc * inv * ssm_norm[col] * gdn_sigmoid(z[vh_off]);
    }}
    BAR();
  }}

  // Write final state ONCE
  {store_lines}
}}
"""


# ---------------------------------------------------------------------------
# 3. Instant Speculative Rollback Kernels (State + Conv State)
# ---------------------------------------------------------------------------

def gdn_rollback_src(
  h_v: int = 24,
  S: int = 128,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
  kernel_name: Optional[str] = None,
) -> str:
  assert state_dtype in ("fp32", "fp16")
  elem_bytes = 4 if state_dtype == "fp32" else 2
  total_bytes = h_v * S * S * elem_bytes
  assert total_bytes % 16 == 0
  n_vec16 = total_bytes // 16
  kname = kernel_name or f"gdn_rollback_hv{h_v}_{state_dtype}"
  return _GDN_HEADER + rf"""
KERNEL({kname}, 256)(
    u8* __restrict__ state,
    const u8* __restrict__ snap_state,
    const i32* __restrict__ accept_idx) {{
  const u32 i = wg_id() * 256u + tid();
  if (i >= {n_vec16}u) return;
  const i32 idx = accept_idx[0];
  if (idx < 0) return;
  const u64 src_off = (u64)idx * {total_bytes}ull + (u64)i * 16ull;
  u32x4 v;
  __builtin_memcpy(&v, snap_state + src_off, 16);
  __builtin_memcpy(state + (u64)i * 16ull, &v, 16);
}}
"""


def gdn_conv_rollback_src(
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  kernel_name: Optional[str] = None,
) -> str:
  C = (2 * h_k + h_v) * S
  total_bytes = C * 3 * 4
  assert total_bytes % 16 == 0
  n_vec16 = total_bytes // 16
  kname = kernel_name or f"gdn_conv_rollback_hk{h_k}_hv{h_v}"
  return _GDN_HEADER + rf"""
KERNEL({kname}, 256)(
    u8* __restrict__ conv_state,
    const u8* __restrict__ snap_conv,
    const i32* __restrict__ accept_idx) {{
  const u32 i = wg_id() * 256u + tid();
  if (i >= {n_vec16}u) return;
  const i32 idx = accept_idx[0];
  if (idx < 0) return;
  const u64 src_off = (u64)idx * {total_bytes}ull + (u64)i * 16ull;
  u32x4 v;
  __builtin_memcpy(&v, snap_conv + src_off, 16);
  __builtin_memcpy(conv_state + (u64)i * 16ull, &v, 16);
}}
"""


# ---------------------------------------------------------------------------
# 4. Register-Resident GDN Chunk-64 WY Prefill (RDNA3 WMMA f16 / bf16)
#    + Fused Prefill Out-Norm * Sigmoid(z)
# ---------------------------------------------------------------------------

def gdn_chunk64_wy_prefill_src(
  T: int,
  h_k: int = 8,
  h_v: int = 24,
  S: int = 128,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
  use_bf16: bool = False,
  kernel_name: Optional[str] = None,
) -> str:
  assert S == 128 and T >= 1 and h_v % h_k == 0 and state_dtype in ("fp32", "fp16")
  nchunks = (T + 63) // 64
  st_t = "float" if state_dtype == "fp32" else "f16"
  wt = "i16" if use_bf16 else "f16"
  wvec = "bf16x16" if use_bf16 else "f16x16"
  wmma_op = "wmma_bf16_f32" if use_bf16 else "wmma_f16_f32"
  to_w = "(i16)f32_to_bf16_bits" if use_bf16 else "f32_to_f16_clamped"
  from_w = "bf16_to_f32((u16)" if use_bf16 else "(float)("
  tag = "bf16" if use_bf16 else "f16"
  kname = kernel_name or f"gdn_chunk64_wy_prefill_t{T}_hk{h_k}_hv{h_v}_{state_dtype}_{tag}"

  ld_st = lambda expr: f"({expr})" if state_dtype == "fp32" else f"gdn_ld_f16(&({expr}))"
  st_st = lambda lhs, rhs: f"{lhs} = ({rhs});" if state_dtype == "fp32" else f"{lhs} = f32_to_f16_clamped({rhs});"

  return _GDN_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ oc_out,
    {st_t}* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta) {{
  // Total LDS = 16KB (Ks) + 16KB (Qs/dlt16_T) + 16KB (scratch_u) + 8KB (dlt) + 0.5KB (gcum/beta) = 56.5 KB <= 64 KB!
  __attribute__((shared)) {wt} Ks[64 * 128];
  __attribute__((shared)) {wt} Qs[64 * 128];
  __attribute__((shared)) u8   scratch_u[16384];
  __attribute__((shared)) float dlt[64 * 32];
  __attribute__((shared)) float gcum[64];
  __attribute__((shared)) float beta_s[64];

  {wt}* W16       = ({wt}*)scratch_u;
  {wt}* As        = ({wt}*)scratch_u;
  {wt}* Ps        = ({wt}*)scratch_u;
  {wt}* Ks_T      = ({wt}*)scratch_u;
  float* qW_buf   = (float*)(scratch_u + 8192);
  {wt}* dlt16_T   = Qs;

  const u32 idx  = wg_id();
  const u32 hh   = idx >> 2;
  const u32 sl   = idx & 3u;
  if (hh >= {h_v}u) return;
  const u32 j0   = sl * 32u;
  const u32 qh   = hh % {h_k}u;       // MODULO head pairing!
  const u32 tidx = tid();
  const u32 wave = tidx >> 5;
  const u32 lane = lane_id();
  const u32 l16  = lane & 15u;
  const u32 half = lane >> 4;
  const u64 s_head = (u64)hh * {S * S}ull;

  // Register-resident state slice W[128, 32]: 2x2 WMMA tiles/wave = 32 VGPRs across ALL chunks
  f32x8 w00, w01, w10, w11;
  #pragma unroll
  for (u32 i = 0u; i < 8u; ++i) {{
    const u32 r0 = wave * 32u + 2u * i + half;
    const u32 r1 = r0 + 16u;
    const u32 c0 = j0 + l16;
    const u32 c1 = c0 + 16u;
    w00[i] = {ld_st("state[s_head + (u64)r0 * 128u + c0]")};
    w01[i] = {ld_st("state[s_head + (u64)r0 * 128u + c1]")};
    w10[i] = {ld_st("state[s_head + (u64)r1 * 128u + c0]")};
    w11[i] = {ld_st("state[s_head + (u64)r1 * 128u + c1]")};
  }}

  #pragma nounroll
  for (u32 ch = 0u; ch < {nchunks}u; ++ch) {{
    const u32 t0 = ch * 64u;
    const u32 n  = ({T}u - t0) < 64u ? ({T}u - t0) : 64u;

    if (tidx < 64u) {{
      gcum[tidx]   = (tidx < n) ? gate[(u64)(t0 + tidx) * {h_v}ull + hh] : 0.0f;
      beta_s[tidx] = (tidx < n) ? beta[(u64)(t0 + tidx) * {h_v}ull + hh] : 0.0f;
    }}
    #pragma nounroll
    for (u32 e = tidx; e < 64u * 128u; e += 128u) {{
      const u32 tr = e >> 7;
      const u32 dd = e & 127u;
      if (tr < n) {{
        const u64 qk_off = (u64)(t0 + tr) * {h_k * S}ull + (u64)qh * 128u + dd;
        Ks[e] = {to_w}(k[qk_off]);
        Qs[e] = {to_w}(q[qk_off]);
      }} else {{
        Ks[e] = {to_w}(0.0f);
        Qs[e] = {to_w}(0.0f);
      }}
    }}
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 r0 = wave * 32u + 2u * i + half;
      const u32 r1 = r0 + 16u;
      W16[(l16)       * 128u + r0] = {to_w}(w00[i]);
      W16[(l16 + 16u) * 128u + r0] = {to_w}(w01[i]);
      W16[(l16)       * 128u + r1] = {to_w}(w10[i]);
      W16[(l16 + 16u) * 128u + r1] = {to_w}(w11[i]);
    }}
    BAR();

    // Kogge-Stone inclusive cumsum over gcum[0..63]
    #pragma nounroll
    for (u32 off = 1u; off < 64u; off <<= 1u) {{
      const float add = (tidx < 64u && tidx >= off) ? gcum[tidx - off] : 0.0f;
      BAR();
      if (tidx < 64u) gcum[tidx] += add;
      BAR();
    }}

    // Phase 1a: Inter-chunk kW = K @ W_in -> dlt = beta * (v - exp(c_t) * kW)
    {{
      f32x8 kw0 = {{0,0,0,0,0,0,0,0}}, kw1 = {{0,0,0,0,0,0,0,0}};
      #pragma nounroll
      for (u32 ks = 0u; ks < 8u; ++ks) {{
        {wvec} ak, b;
        __builtin_memcpy(&ak, Ks + (wave * 16u + l16) * 128u + ks * 16u, 32);
        __builtin_memcpy(&b, W16 + l16 * 128u + ks * 16u, 32);
        kw0 = {wmma_op}(ak, b, kw0);
        __builtin_memcpy(&b, W16 + (l16 + 16u) * 128u + ks * 16u, 32);
        kw1 = {wmma_op}(ak, b, kw1);
      }}
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 tr = wave * 16u + 2u * i + half;
        const float ect = (tr < n) ? gdn_expf(gcum[tr]) : 0.0f;
        const float bt  = (tr < n) ? beta_s[tr] : 0.0f;
        const float v0  = (tr < n) ? v[(u64)(t0 + tr) * {h_v * S}ull + (u64)hh * 128u + j0 + l16] : 0.0f;
        const float v1  = (tr < n) ? v[(u64)(t0 + tr) * {h_v * S}ull + (u64)hh * 128u + j0 + l16 + 16u] : 0.0f;
        dlt[tr * 32u + l16]       = bt * (v0 - ect * kw0[i]);
        dlt[tr * 32u + l16 + 16u] = bt * (v1 - ect * kw1[i]);
      }}
    }}
    // Phase 1b: Inter-chunk qW = Q @ W_in -> qW_buf = exp(c_t) * qW
    {{
      f32x8 qw0 = {{0,0,0,0,0,0,0,0}}, qw1 = {{0,0,0,0,0,0,0,0}};
      #pragma nounroll
      for (u32 ks = 0u; ks < 8u; ++ks) {{
        {wvec} aq, b;
        __builtin_memcpy(&aq, Qs + (wave * 16u + l16) * 128u + ks * 16u, 32);
        __builtin_memcpy(&b, W16 + l16 * 128u + ks * 16u, 32);
        qw0 = {wmma_op}(aq, b, qw0);
        __builtin_memcpy(&b, W16 + (l16 + 16u) * 128u + ks * 16u, 32);
        qw1 = {wmma_op}(aq, b, qw1);
      }}
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 tr = wave * 16u + 2u * i + half;
        const float ect = (tr < n) ? gdn_expf(gcum[tr]) : 0.0f;
        qW_buf[tr * 32u + l16]       = ect * qw0[i];
        qW_buf[tr * 32u + l16 + 16u] = ect * qw1[i];
      }}
    }}
    BAR();

    // Phase 2: Intra-chunk A = strict_lower(beta_t * exp(c_t - c_s) * (K @ K^T))
    #pragma nounroll
    for (u32 ct = 0u; ct < 4u; ++ct) {{
      if (ct <= wave) {{
        f32x8 acc = {{0,0,0,0,0,0,0,0}};
        #pragma nounroll
        for (u32 ks = 0u; ks < 8u; ++ks) {{
          {wvec} a, b;
          __builtin_memcpy(&a, Ks + (wave * 16u + l16) * 128u + ks * 16u, 32);
          __builtin_memcpy(&b, Ks + (ct   * 16u + l16) * 128u + ks * 16u, 32);
          acc = {wmma_op}(a, b, acc);
        }}
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
          const u32 tr = wave * 16u + 2u * i + half;
          const u32 sc = ct * 16u + l16;
          float val = 0.0f;
          if (sc < tr && tr < n) {{
            val = beta_s[tr] * gdn_expf(gcum[tr] - gcum[sc]) * acc[i];
          }}
          As[tr * 64u + sc] = {to_w}(val);
        }}
      }} else {{
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
          const u32 tr = wave * 16u + 2u * i + half;
          As[tr * 64u + ct * 16u + l16] = {to_w}(0.0f);
        }}
      }}
    }}
    BAR();

    // Lower-triangular WY solve: (I + strict_lower(A)) delta = b
    if (wave == 0u) {{
      const u32 c = lane;
      #pragma nounroll
      for (u32 t = 1u; t < n; ++t) {{
        float d = dlt[t * 32u + c];
        const {wt}* arow = As + t * 64u;
        #pragma nounroll
        for (u32 s = 0u; s < t; ++s) {{
          d = __builtin_fmaf(-{from_w}arow[s]), dlt[s * 32u + c], d);
        }}
        dlt[t * 32u + c] = d;
      }}
    }}
    BAR();

    // Phase 3: Intra-chunk P = lower(exp(c_t - c_s) * (Q @ K^T)) (reuses As -> Ps)
    #pragma nounroll
    for (u32 ct = 0u; ct < 4u; ++ct) {{
      if (ct <= wave) {{
        f32x8 acc = {{0,0,0,0,0,0,0,0}};
        #pragma nounroll
        for (u32 ks = 0u; ks < 8u; ++ks) {{
          {wvec} a, b;
          __builtin_memcpy(&a, Qs + (wave * 16u + l16) * 128u + ks * 16u, 32);
          __builtin_memcpy(&b, Ks + (ct   * 16u + l16) * 128u + ks * 16u, 32);
          acc = {wmma_op}(a, b, acc);
        }}
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
          const u32 tr = wave * 16u + 2u * i + half;
          const u32 sc = ct * 16u + l16;
          float val = 0.0f;
          if (sc <= tr && tr < n) {{
            val = gdn_expf(gcum[tr] - gcum[sc]) * acc[i];
          }}
          Ps[tr * 64u + sc] = {to_w}(val);
        }}
      }} else {{
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
          const u32 tr = wave * 16u + 2u * i + half;
          Ps[tr * 64u + ct * 16u + l16] = {to_w}(0.0f);
        }}
      }}
    }}
    BAR();

    // Reuse Qs as dlt16_T[32][64], compute o = exp(c_t)*qW + P @ delta
    #pragma nounroll
    for (u32 e = tidx; e < 32u * 64u; e += 128u) {{
      const u32 c = e >> 6;
      const u32 s = e & 63u;
      dlt16_T[e] = (s < n) ? {to_w}(dlt[s * 32u + c]) : {to_w}(0.0f);
    }}
    BAR();

    {{
      f32x8 o0 = {{0,0,0,0,0,0,0,0}}, o1 = {{0,0,0,0,0,0,0,0}};
      #pragma nounroll
      for (u32 ks = 0u; ks <= wave; ++ks) {{
        {wvec} ap, b;
        __builtin_memcpy(&ap, Ps + (wave * 16u + l16) * 64u + ks * 16u, 32);
        __builtin_memcpy(&b, dlt16_T + l16 * 64u + ks * 16u, 32);
        o0 = {wmma_op}(ap, b, o0);
        __builtin_memcpy(&b, dlt16_T + (l16 + 16u) * 64u + ks * 16u, 32);
        o1 = {wmma_op}(ap, b, o1);
      }}
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 tr = wave * 16u + 2u * i + half;
        if (tr < n) {{
          const u64 out_row = (u64)(t0 + tr) * {h_v * S}ull + (u64)hh * 128u + j0;
          oc_out[out_row + l16]       = qW_buf[tr * 32u + l16]       + o0[i];
          oc_out[out_row + l16 + 16u] = qW_buf[tr * 32u + l16 + 16u] + o1[i];
        }}
      }}
    }}
    BAR();

    // Phase 4: Inter-chunk state update W_out = exp(sigma) * W_in + K^T @ (exp(sigma - c_s) * delta)
    const float sigma = gcum[n - 1u];
    const float sig_exp = gdn_expf(sigma);
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      w00[i] *= sig_exp; w01[i] *= sig_exp; w10[i] *= sig_exp; w11[i] *= sig_exp;
    }}
    #pragma nounroll
    for (u32 e = tidx; e < 128u * 64u; e += 128u) {{
      const u32 dd = e >> 6;
      const u32 s  = e & 63u;
      Ks_T[e] = Ks[s * 128u + dd];
    }}
    #pragma nounroll
    for (u32 e = tidx; e < 32u * 64u; e += 128u) {{
      const u32 c = e >> 6;
      const u32 s = e & 63u;
      dlt16_T[e] = (s < n) ? {to_w}(dlt[s * 32u + c] * gdn_expf(sigma - gcum[s])) : {to_w}(0.0f);
    }}
    BAR();

    #pragma nounroll
    for (u32 ks = 0u; ks < 4u; ++ks) {{
      {wvec} ak, bd0, bd1;
      __builtin_memcpy(&bd0, dlt16_T + l16         * 64u + ks * 16u, 32);
      __builtin_memcpy(&bd1, dlt16_T + (l16 + 16u) * 64u + ks * 16u, 32);
      __builtin_memcpy(&ak, Ks_T + (wave * 32u + l16)       * 64u + ks * 16u, 32);
      w00 = {wmma_op}(ak, bd0, w00);
      w01 = {wmma_op}(ak, bd1, w01);
      __builtin_memcpy(&ak, Ks_T + (wave * 32u + 16u + l16) * 64u + ks * 16u, 32);
      w10 = {wmma_op}(ak, bd0, w10);
      w11 = {wmma_op}(ak, bd1, w11);
    }}
    BAR();
  }}

  // Store final register-resident state slice ONCE
  #pragma unroll
  for (u32 i = 0u; i < 8u; ++i) {{
    const u32 r0 = wave * 32u + 2u * i + half;
    const u32 r1 = r0 + 16u;
    const u32 c0 = j0 + l16;
    const u32 c1 = c0 + 16u;
    {st_st("state[s_head + (u64)r0 * 128u + c0]", "w00[i]")}
    {st_st("state[s_head + (u64)r0 * 128u + c1]", "w01[i]")}
    {st_st("state[s_head + (u64)r1 * 128u + c0]", "w10[i]")}
    {st_st("state[s_head + (u64)r1 * 128u + c1]", "w11[i]")}
  }}
}}
"""


def gdn_out_norm_prefill_src(
  T: int,
  h_v: int = 24,
  S: int = 128,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  assert S == 128 and T >= 1
  kname = kernel_name or f"gdn_out_norm_prefill_t{T}_hv{h_v}"
  return _GDN_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ y_out,
    const float* __restrict__ oc,
    const float* __restrict__ z,
    const float* __restrict__ ssm_norm) {{
  __attribute__((shared)) double smem[128];
  const u32 idx = wg_id();
  const u32 t = idx / {h_v}u;
  const u32 h = idx % {h_v}u;
  if (t >= {T}u) return;
  const u32 d = tid();
  const u64 off = ((u64)t * {h_v}ull + (u64)h) * 128ull + d;
  const float o = oc[off];
  smem[d] = (double)o * (double)o;
  BAR();
  if (d < 64u) smem[d] += smem[d + 64u];
  BAR();
  if (d < 32u) smem[d] += smem[d + 32u];
  BAR();
  if (d < 16u) smem[d] += smem[d + 16u];
  BAR();
  if (d < 8u)  smem[d] += smem[d + 8u];
  BAR();
  if (d < 4u)  smem[d] += smem[d + 4u];
  BAR();
  if (d < 2u)  smem[d] += smem[d + 2u];
  BAR();
  if (d == 0u) smem[0] = gdn_rsqrt_f64((smem[0] + smem[1]) * (1.0 / 128.0) + {eps!r});
  BAR();
  const float inv = (float)smem[0];
  y_out[off] = o * inv * ssm_norm[d] * gdn_sigmoid(z[off]);
}}
"""


# ---------------------------------------------------------------------------
# TinyGrad Tensor.custom_kernel Wrappers
# ---------------------------------------------------------------------------

def gdn_pre_decode(
  qkv: Tensor,
  conv_state: Tensor,
  conv_w: Tensor,
  alpha_raw: Tensor,
  beta_raw: Tensor,
  dt_bias: Tensor,
  ssm_a: Tensor,
  *,
  h_k: int = 8,
  h_v: int = 24,
  eps: float = 1e-6,
  emit_snap: bool = True,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
  """Fused GDN decode pre-step (T=1..16).

  Returns (q_out, k_out, v_out, gate_out, beta_out, conv_state_new, snap_conv_or_none).
  """
  S = 128
  C = (2 * h_k + h_v) * S
  T = int(qkv.shape[0])
  dev, arch = qkv.device, get_device_arch(qkv.device)
  kname = f"gdn_pre_decode_t{T}_hk{h_k}_hv{h_v}" + ("_snap" if emit_snap else "")
  src = gdn_pre_decode_src(T, h_k=h_k, h_v=h_v, S=S, eps=eps, emit_snap=emit_snap, kernel_name=kname)

  q_out = Tensor.empty(T * h_k * S, dtype=dtypes.float32, device=dev)
  k_out = Tensor.empty(T * h_k * S, dtype=dtypes.float32, device=dev)
  v_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(T * h_v, dtype=dtypes.float32, device=dev)
  beta_out = Tensor.empty(T * h_v, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * C * 14, mem=T * C * 16 + C * 24)
  prog = make_program_fxn(kname, src, 2 * h_k + h_v, 128, est, arch=arch)

  if emit_snap:
    snap_rows = max(1, T - 1)
    snap_conv = Tensor.empty(snap_rows * C * 3, dtype=dtypes.float32, device=dev)
    outs = q_out.custom_kernel(
      k_out, v_out, gate_out, beta_out, conv_state.reshape(-1), snap_conv,
      qkv.reshape(-1), conv_w.reshape(-1), alpha_raw.reshape(-1), beta_raw.reshape(-1),
      dt_bias.reshape(-1), ssm_a.reshape(-1),
      fxn=prog,
    )
    return (
      outs[0].reshape(T, h_k, S),
      outs[1].reshape(T, h_k, S),
      outs[2].reshape(T, h_v, S),
      outs[3].reshape(T, h_v),
      outs[4].reshape(T, h_v),
      outs[5].reshape(C, 3),
      outs[6].reshape(snap_rows, C, 3),
    )

  outs = q_out.custom_kernel(
    k_out, v_out, gate_out, beta_out, conv_state.reshape(-1),
    qkv.reshape(-1), conv_w.reshape(-1), alpha_raw.reshape(-1), beta_raw.reshape(-1),
    dt_bias.reshape(-1), ssm_a.reshape(-1),
    fxn=prog,
  )
  return (
    outs[0].reshape(T, h_k, S),
    outs[1].reshape(T, h_k, S),
    outs[2].reshape(T, h_v, S),
    outs[3].reshape(T, h_v),
    outs[4].reshape(T, h_v),
    outs[5].reshape(C, 3),
    None,
  )


def gdn_pre_prefill(
  qkv: Tensor,
  conv_state_in: Tensor,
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
  """Parallel chunked prefill GDN pre-step.

  Returns (q_out, k_out, v_out, gate_out, beta_out, conv_state_out).
  """
  S = 128
  C = (2 * h_k + h_v) * S
  T = int(qkv.shape[0])
  dev, arch = qkv.device, get_device_arch(qkv.device)
  kname = f"gdn_pre_prefill_t{T}_hk{h_k}_hv{h_v}"
  src = gdn_pre_prefill_src(T, h_k=h_k, h_v=h_v, S=S, eps=eps, kernel_name=kname)

  q_out = Tensor.empty(T * h_k * S, dtype=dtypes.float32, device=dev)
  k_out = Tensor.empty(T * h_k * S, dtype=dtypes.float32, device=dev)
  v_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(T * h_v, dtype=dtypes.float32, device=dev)
  beta_out = Tensor.empty(T * h_v, dtype=dtypes.float32, device=dev)
  conv_state_out = Tensor.empty(C * 3, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * C * 14, mem=T * C * 20)
  prog = make_program_fxn(kname, src, T * (2 * h_k + h_v), 128, est, arch=arch)

  outs = q_out.custom_kernel(
    k_out, v_out, gate_out, beta_out, conv_state_out,
    conv_state_in.reshape(-1), qkv.reshape(-1), conv_w.reshape(-1),
    alpha_raw.reshape(-1), beta_raw.reshape(-1), dt_bias.reshape(-1), ssm_a.reshape(-1),
    fxn=prog,
  )
  return (
    outs[0].reshape(T, h_k, S),
    outs[1].reshape(T, h_k, S),
    outs[2].reshape(T, h_v, S),
    outs[3].reshape(T, h_v),
    outs[4].reshape(T, h_v),
    outs[5].reshape(C, 3),
  )


def gdn_step_snap(
  state: Tensor,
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
  emit_snap: bool = True,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
  """Register-resident multi-token GDN decode + optional in-kernel snapshot (T=1..16).

  Returns (y_out [T, h_v, 128], state_new [h_v, 128, 128], snap_state [max(1, T-1), h_v, 128, 128] or None).
  """
  S = 128
  T = int(v.shape[0])
  dev, arch = state.device, get_device_arch(state.device)
  tg_dt = dtypes.float32 if state_dtype == "fp32" else dtypes.float16
  kname = f"gdn_step_snap_t{T}_hk{h_k}_hv{h_v}_{state_dtype}" + ("_snap" if emit_snap else "")
  src = gdn_step_snap_src(T, h_k=h_k, h_v=h_v, S=S, eps=eps, state_dtype=state_dtype, emit_snap=emit_snap, kernel_name=kname)

  y_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  eb = 4 if state_dtype == "fp32" else 2
  est = Estimates(ops=T * h_v * S * S * 6, mem=h_v * S * S * eb * (2 + (max(0, T - 1) if emit_snap else 0)))
  prog = make_program_fxn(kname, src, h_v, 512, est, arch=arch)

  if emit_snap:
    snap_rows = max(1, T - 1)
    snap_state = Tensor.empty(snap_rows * h_v * S * S, dtype=tg_dt, device=dev)
    outs = y_out.custom_kernel(
      state.reshape(-1), snap_state,
      q.reshape(-1), k.reshape(-1), v.reshape(-1), gate.reshape(-1), beta.reshape(-1),
      z.reshape(-1), ssm_norm.reshape(-1),
      fxn=prog,
    )
    return outs[0].reshape(T, h_v, S), outs[1].reshape(h_v, S, S), outs[2].reshape(snap_rows, h_v, S, S)

  outs = y_out.custom_kernel(
    state.reshape(-1),
    q.reshape(-1), k.reshape(-1), v.reshape(-1), gate.reshape(-1), beta.reshape(-1),
    z.reshape(-1), ssm_norm.reshape(-1),
    fxn=prog,
  )
  return outs[0].reshape(T, h_v, S), outs[1].reshape(h_v, S, S), None


def gdn_rollback(
  state: Tensor,
  snap_state: Tensor,
  accept_idx: Tensor,
  *,
  h_v: int = 24,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
) -> Tensor:
  """Instant vectorized memcpy rollback of GDN state from snap_state[accept_idx]."""
  S = 128
  eb = 4 if state_dtype == "fp32" else 2
  total_bytes = h_v * S * S * eb
  n_vec16 = total_bytes // 16
  n_wg = (n_vec16 + 255) // 256
  dev, arch = state.device, get_device_arch(state.device)
  kname = f"gdn_rollback_hv{h_v}_{state_dtype}"
  src = gdn_rollback_src(h_v=h_v, S=S, state_dtype=state_dtype, kernel_name=kname)
  prog = make_program_fxn(kname, src, n_wg, 256, Estimates(ops=0, mem=2 * total_bytes), arch=arch)
  out = state.reshape(-1).bitcast(dtypes.uint8).custom_kernel(
    snap_state.reshape(-1).bitcast(dtypes.uint8), accept_idx.reshape(-1),
    fxn=prog,
  )[0]
  tg_dt = dtypes.float32 if state_dtype == "fp32" else dtypes.float16
  return out.bitcast(tg_dt).reshape(h_v, S, S)


def gdn_conv_rollback(
  conv_state: Tensor,
  snap_conv: Tensor,
  accept_idx: Tensor,
  *,
  h_k: int = 8,
  h_v: int = 24,
) -> Tensor:
  """Instant vectorized memcpy rollback of GDN conv_state [C, 3] from snap_conv[accept_idx]."""
  S = 128
  C = (2 * h_k + h_v) * S
  total_bytes = C * 3 * 4
  n_vec16 = total_bytes // 16
  n_wg = (n_vec16 + 255) // 256
  dev, arch = conv_state.device, get_device_arch(conv_state.device)
  kname = f"gdn_conv_rollback_hk{h_k}_hv{h_v}"
  src = gdn_conv_rollback_src(h_k=h_k, h_v=h_v, S=S, kernel_name=kname)
  prog = make_program_fxn(kname, src, n_wg, 256, Estimates(ops=0, mem=2 * total_bytes), arch=arch)
  out = conv_state.reshape(-1).bitcast(dtypes.uint8).custom_kernel(
    snap_conv.reshape(-1).bitcast(dtypes.uint8), accept_idx.reshape(-1),
    fxn=prog,
  )[0]
  return out.bitcast(dtypes.float32).reshape(C, 3)


def gdn_chunk64_wy_prefill(
  state: Tensor,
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
  use_bf16: bool = False,
) -> Tuple[Tensor, Tensor]:
  """Register-resident Chunk-64 WY prefill (WMMA f16/bf16) + fused out-norm * sigmoid(z).

  Returns (y_out [T, h_v, 128], state_new [h_v, 128, 128]).
  """
  S = 128
  T = int(v.shape[0])
  dev, arch = state.device, get_device_arch(state.device)
  tag = "bf16" if use_bf16 else "f16"
  kname_wy = f"gdn_chunk64_wy_prefill_t{T}_hk{h_k}_hv{h_v}_{state_dtype}_{tag}"
  src_wy = gdn_chunk64_wy_prefill_src(T, h_k=h_k, h_v=h_v, S=S, state_dtype=state_dtype, use_bf16=use_bf16, kernel_name=kname_wy)

  oc_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  eb = 4 if state_dtype == "fp32" else 2
  est_wy = Estimates(ops=T * h_v * S * (6 * S + 128), mem=2 * h_v * S * S * eb + T * (2 * h_k + 2 * h_v) * S * 4)
  outs_wy = oc_out.custom_kernel(
    state.reshape(-1), q.reshape(-1), k.reshape(-1), v.reshape(-1), gate.reshape(-1), beta.reshape(-1),
    fxn=make_program_fxn(kname_wy, src_wy, 4 * h_v, 128, est_wy, arch=arch),
  )
  oc_buf = outs_wy[0]
  state_new = outs_wy[1].reshape(h_v, S, S)

  kname_n = f"gdn_out_norm_prefill_t{T}_hv{h_v}"
  src_n = gdn_out_norm_prefill_src(T, h_v=h_v, S=S, eps=eps, kernel_name=kname_n)
  y_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  est_n = Estimates(ops=T * h_v * S * 8, mem=T * h_v * S * 12)
  y_out = y_out.custom_kernel(
    oc_buf, z.reshape(-1), ssm_norm.reshape(-1),
    fxn=make_program_fxn(kname_n, src_n, T * h_v, 128, est_n, arch=arch),
  )[0]
  return y_out.reshape(T, h_v, S), state_new


# ---------------------------------------------------------------------------
# CPU Mathematical Reference Implementations (for exact parity & rollback tests)
# ---------------------------------------------------------------------------

def gdn_pre_ref(
  qkv: np.ndarray,
  conv_state: np.ndarray,
  conv_w: np.ndarray,
  alpha_raw: np.ndarray,
  beta_raw: np.ndarray,
  dt_bias: np.ndarray,
  ssm_a: np.ndarray,
  *,
  h_k: int = 8,
  h_v: int = 24,
  eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Exact CPU reference for fused GDN conv1d + SiLU + float64 L2-norm + 1/sqrt(128) + gates + snapshots."""
  S = 128
  T, C = qkv.shape
  assert C == (2 * h_k + h_v) * S
  cs = conv_state.astype(np.float32).copy()
  snap_conv = np.zeros((max(1, T - 1), C, 3), dtype=np.float32)
  q_out = np.zeros((T, h_k, S), dtype=np.float32)
  k_out = np.zeros((T, h_k, S), dtype=np.float32)
  v_out = np.zeros((T, h_v, S), dtype=np.float32)
  gate_out = np.zeros((T, h_v), dtype=np.float32)
  beta_out = np.zeros((T, h_v), dtype=np.float32)
  inv_sqrt_s = np.float32(1.0 / math.sqrt(float(S)))

  for t in range(T):
    x = qkv[t].astype(np.float32)
    conv_val = (
      cs[:, 0] * conv_w[:, 0]
      + cs[:, 1] * conv_w[:, 1]
      + cs[:, 2] * conv_w[:, 2]
      + x * conv_w[:, 3]
    )
    cs[:, 0] = cs[:, 1]
    cs[:, 1] = cs[:, 2]
    cs[:, 2] = x
    if t + 1 < T:
      snap_conv[t] = cs
    y = (conv_val / (1.0 + np.exp(-conv_val.astype(np.float64)))).astype(np.float32)
    q_raw = y[: h_k * S].reshape(h_k, S)
    k_raw = y[h_k * S : 2 * h_k * S].reshape(h_k, S)
    v_raw = y[2 * h_k * S :].reshape(h_v, S)
    q_ss = np.sum(q_raw.astype(np.float64) ** 2, axis=-1, keepdims=True)
    k_ss = np.sum(k_raw.astype(np.float64) ** 2, axis=-1, keepdims=True)
    q_out[t] = (q_raw * (1.0 / np.sqrt(q_ss + eps)).astype(np.float32)) * inv_sqrt_s
    k_out[t] = k_raw * (1.0 / np.sqrt(k_ss + eps)).astype(np.float32)
    v_out[t] = v_raw

    ar = alpha_raw[t].astype(np.float64) + dt_bias.astype(np.float64)
    sp = np.where(ar > 20.0, ar, np.log1p(np.exp(np.minimum(ar, 20.0))))
    gate_out[t] = (sp * ssm_a.astype(np.float64)).astype(np.float32)
    beta_out[t] = (1.0 / (1.0 + np.exp(-beta_raw[t].astype(np.float64)))).astype(np.float32)

  return q_out, k_out, v_out, gate_out, beta_out, cs, snap_conv


def gdn_step_snap_ref(
  state: np.ndarray,
  q: np.ndarray,
  k: np.ndarray,
  v: np.ndarray,
  gate: np.ndarray,
  beta: np.ndarray,
  z: np.ndarray,
  ssm_norm: np.ndarray,
  *,
  h_k: int = 8,
  h_v: int = 24,
  eps: float = 1e-6,
  state_dtype: Literal["fp32", "fp16"] = "fp32",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Exact CPU reference for GDN multi-token recurrence + snapshots + RMSNorm * sigmoid(z)."""
  T, _, S = v.shape
  st = state.astype(np.float32).copy()
  snap_dt = np.float32 if state_dtype == "fp32" else np.float16
  snap = np.zeros((max(1, T - 1), h_v, S, S), dtype=snap_dt)
  y = np.zeros((T, h_v, S), dtype=np.float32)

  for t in range(T):
    for h in range(h_v):
      qh = h % h_k
      g = np.float32(math.exp(float(gate[t, h])))
      b = np.float32(beta[t, h])
      st[h] *= g
      sk = k[t, qh] @ st[h]
      delta = (v[t, h] - sk) * b
      st[h] += np.outer(k[t, qh], delta)
      if t + 1 < T:
        snap[t, h] = st[h].astype(snap_dt)
      o = q[t, qh] @ st[h]
      inv = float(1.0 / math.sqrt(float(np.mean(o.astype(np.float64) ** 2)) + eps))
      sig_z = (1.0 / (1.0 + np.exp(-z[t, h].astype(np.float64)))).astype(np.float32)
      y[t, h] = o * inv * ssm_norm * sig_z

  return y, st.astype(snap_dt), snap


def gdn_chunk64_wy_ref(
  state: np.ndarray,
  q: np.ndarray,
  k: np.ndarray,
  v: np.ndarray,
  gate: np.ndarray,
  beta: np.ndarray,
  z: np.ndarray,
  ssm_norm: np.ndarray,
  *,
  h_k: int = 8,
  h_v: int = 24,
  eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
  """Exact CPU reference for Chunk-64 WY prefill (algebraically identical to token recurrence)."""
  T, _, S = v.shape
  st = state.astype(np.float32).copy()
  oc = np.zeros((T, h_v, S), dtype=np.float32)
  for ch_start in range(0, T, 64):
    n = min(64, T - ch_start)
    for h in range(h_v):
      qh = h % h_k
      kc = k[ch_start : ch_start + n, qh]
      qc = q[ch_start : ch_start + n, qh]
      vc = v[ch_start : ch_start + n, h]
      gc = gate[ch_start : ch_start + n, h]
      bc = beta[ch_start : ch_start + n, h]
      gcum = np.cumsum(gc, dtype=np.float64).astype(np.float32)
      ect = np.exp(gcum)[:, None]
      kW = kc @ st[h]
      qW = qc @ st[h]
      rhs = bc[:, None] * (vc - ect * kW)
      diff = gcum[:, None] - gcum[None, :]
      tril_strict = np.tril(np.ones((n, n), dtype=np.float32), k=-1)
      tril_incl = np.tril(np.ones((n, n), dtype=np.float32), k=0)
      A = (bc[:, None] * np.exp(np.minimum(diff, 0.0)) * (kc @ kc.T)) * tril_strict
      delta = rhs.copy()
      for t in range(1, n):
        delta[t] -= A[t, :t] @ delta[:t]
      P = (np.exp(np.minimum(diff, 0.0)) * (qc @ kc.T)) * tril_incl
      oc[ch_start : ch_start + n, h] = ect * qW + P @ delta
      sigma = float(gcum[n - 1])
      st[h] = math.exp(sigma) * st[h] + kc.T @ (np.exp(sigma - gcum)[:, None] * delta)

  y = np.zeros_like(oc)
  for t in range(T):
    for h in range(h_v):
      o = oc[t, h]
      inv = float(1.0 / math.sqrt(float(np.mean(o.astype(np.float64) ** 2)) + eps))
      sig_z = (1.0 / (1.0 + np.exp(-z[t, h].astype(np.float64)))).astype(np.float32)
      y[t, h] = o * inv * ssm_norm * sig_z
  return y, st


def list_gdn_kernels_for_audit() -> List[Tuple[str, str]]:
  """Returns (kernel_name, HIP_source) pairs covering all GDN kernels for offline gfx1100 auditing."""
  return [
    ("gdn_pre_decode_t1_hk8_hv24",                 gdn_pre_decode_src(1, h_k=8, h_v=24, emit_snap=False)),
    ("gdn_pre_decode_t8_hk8_hv24_snap",            gdn_pre_decode_src(8, h_k=8, h_v=24, emit_snap=True)),
    ("gdn_pre_prefill_t256_hk8_hv24",              gdn_pre_prefill_src(256, h_k=8, h_v=24)),
    ("gdn_step_snap_t8_hk8_hv24_fp32_snap",        gdn_step_snap_src(8, h_k=8, h_v=24, state_dtype="fp32", emit_snap=True)),
    ("gdn_step_snap_t8_hk8_hv24_fp16_snap",        gdn_step_snap_src(8, h_k=8, h_v=24, state_dtype="fp16", emit_snap=True)),
    ("gdn_step_snap_t1_hk16_hv48_fp32",            gdn_step_snap_src(1, h_k=16, h_v=48, state_dtype="fp32", emit_snap=False)),
    ("gdn_rollback_hv24_fp32",                     gdn_rollback_src(h_v=24, state_dtype="fp32")),
    ("gdn_rollback_hv24_fp16",                     gdn_rollback_src(h_v=24, state_dtype="fp16")),
    ("gdn_conv_rollback_hk8_hv24",                 gdn_conv_rollback_src(h_k=8, h_v=24)),
    ("gdn_chunk64_wy_prefill_t256_hk8_hv24_fp32_f16",  gdn_chunk64_wy_prefill_src(256, h_k=8, h_v=24, state_dtype="fp32", use_bf16=False)),
    ("gdn_chunk64_wy_prefill_t256_hk8_hv24_fp16_bf16", gdn_chunk64_wy_prefill_src(256, h_k=8, h_v=24, state_dtype="fp16", use_bf16=True)),
    ("gdn_out_norm_prefill_t256_hv24",             gdn_out_norm_prefill_src(256, h_v=24)),
  ]

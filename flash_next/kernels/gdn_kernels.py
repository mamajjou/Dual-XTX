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

// Coalesced 32-bit global load helper for FP16 state (avoids flat_load_b32 provenance loss)
DEV u16 gdn_ld_u16_g(const u8* p) {
  const u32 mis = (u32)((u64)p & 3ull);
  const u32 w = ld_u32(p - mis);
  return (u16)(w >> (mis * 8u));
}

DEV float gdn_ld_f16(const f16* p) {
  return f16_to_f32(gdn_ld_u16_g((const u8*)p));
}

DEV double gdn_shfl_xor_f64(double v, u32 mask) {
  const u64 bits = __builtin_bit_cast(u64, v);
  const u32 lo = shfl_xor_u32((u32)(bits & 0xffffffffull), mask);
  const u32 hi = shfl_xor_u32((u32)(bits >> 32), mask);
  return __builtin_bit_cast(double, (u64)lo | ((u64)hi << 32));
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
  // Ping-ponged 4-wave reduction slots eliminate multi-barrier tree + cross-token races
  __attribute__((shared)) double smem[2][4];
  const u32 head_idx = wg_id();
  if (head_idx >= {N_HEADS_TOTAL}u) return;
  const u32 d = tid();
  const u32 wave = d >> 5;
  const u32 lane = d & 31u;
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
      // Exact float64 L2-Norm on Q and K ONLY (NOT V!); head_idx is WG-uniform
      const u32 pp = t & 1u;
      double sq = (double)y * (double)y;
      sq += gdn_shfl_xor_f64(sq, 16u);
      sq += gdn_shfl_xor_f64(sq, 8u);
      sq += gdn_shfl_xor_f64(sq, 4u);
      sq += gdn_shfl_xor_f64(sq, 2u);
      sq += gdn_shfl_xor_f64(sq, 1u);
      if (lane == 0u) smem[pp][wave] = sq;
      BAR();
      const double tot = smem[pp][0] + smem[pp][1] + smem[pp][2] + smem[pp][3];
      const float inv = (float)gdn_rsqrt_f64(tot + {eps!r});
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
  has_n_valid: bool = False,
) -> str:
  assert S == 128 and T >= 1 and h_v % h_k == 0
  C = (2 * h_k + h_v) * S
  N_HEADS_TOTAL = 2 * h_k + h_v
  INV_SQRT_S = 1.0 / math.sqrt(float(S))
  kname = kernel_name or (f"gdn_pre_prefill_t{T}_hk{h_k}_hv{h_v}" + ("_nv" if has_n_valid else ""))
  nv_arg = ",\n    const i32* __restrict__ n_valid_dev" if has_n_valid else ""
  nv_decl = "const u32 nv = (u32)n_valid_dev[0];" if has_n_valid else f"const u32 nv = {T}u;"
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
    const float* __restrict__ ssm_a{nv_arg}) {{
  __attribute__((shared)) double smem[2][4];
  const u32 idx = wg_id();
  const u32 t0 = (idx / {N_HEADS_TOTAL}u) * 32u;
  const u32 head_idx = idx % {N_HEADS_TOTAL}u;
  {nv_decl}
  if (t0 >= nv) return;
  const u32 d = tid();
  const u32 wave = d >> 5;
  const u32 lane = d & 31u;
  const u32 c = head_idx * {S}u + d;

  const u64 cs_base = (u64)c * 3ull;
  float x0 = (t0 >= 3u) ? qkv[(u64)(t0 - 3u) * {C}ull + c] : conv_state_in[cs_base + t0];
  float x1 = (t0 >= 2u) ? qkv[(u64)(t0 - 2u) * {C}ull + c] : conv_state_in[cs_base + t0 + 1u];
  float x2 = (t0 >= 1u) ? qkv[(u64)(t0 - 1u) * {C}ull + c] : conv_state_in[cs_base + t0 + 2u];

  const u64 cw_base = (u64)c * 4ull;
  const float w0 = conv_w[cw_base + 0u];
  const float w1 = conv_w[cw_base + 1u];
  const float w2 = conv_w[cw_base + 2u];
  const float w3 = conv_w[cw_base + 3u];

  const bool is_q = head_idx < {h_k}u;
  const bool is_qk = head_idx < {2 * h_k}u;
  const u32 vh = is_qk ? 0u : (head_idx - {2 * h_k}u);
  const float dt_h = (!is_qk && d == 0u) ? dt_bias[vh] : 0.0f;
  const float a_h  = (!is_qk && d == 0u) ? ssm_a[vh] : 0.0f;

  const u32 n = (nv - t0 < 32u) ? (nv - t0) : 32u;
  for (u32 dt = 0u; dt < n; ++dt) {{
    const u32 t = t0 + dt;
    const float x3 = qkv[(u64)t * {C}ull + c];
    const float conv_val = __builtin_fmaf(x0, w0, __builtin_fmaf(x1, w1, __builtin_fmaf(x2, w2, x3 * w3)));
    x0 = x1; x1 = x2; x2 = x3;

    if (t + 1u == nv) {{
      conv_state_out[cs_base + 0u] = x0;
      conv_state_out[cs_base + 1u] = x1;
      conv_state_out[cs_base + 2u] = x2;
    }}

    const float y = gdn_silu(conv_val);
    if (is_qk) {{
      const u32 pp = dt & 1u;
      double sq = (double)y * (double)y;
      sq += gdn_shfl_xor_f64(sq, 16u);
      sq += gdn_shfl_xor_f64(sq, 8u);
      sq += gdn_shfl_xor_f64(sq, 4u);
      sq += gdn_shfl_xor_f64(sq, 2u);
      sq += gdn_shfl_xor_f64(sq, 1u);
      if (lane == 0u) smem[pp][wave] = sq;
      BAR();
      const double tot = smem[pp][0] + smem[pp][1] + smem[pp][2] + smem[pp][3];
      const float inv = (float)gdn_rsqrt_f64(tot + {eps!r});
      if (is_q) {{
        q_out[(u64)t * {h_k * S}ull + head_idx * {S}u + d] = y * inv * {INV_SQRT_S!r}f;
      }} else {{
        k_out[(u64)t * {h_k * S}ull + (head_idx - {h_k}u) * {S}u + d] = y * inv;
      }}
    }} else {{
      v_out[(u64)t * {h_v * S}ull + vh * {S}u + d] = y;
      if (d == 0u) {{
        const float ar = alpha_raw[(u64)t * {h_v}ull + vh] + dt_h;
        const float br = beta_raw[(u64)t * {h_v}ull + vh];
        gate_out[(u64)t * {h_v}ull + vh] = gdn_softplus(ar) * a_h;
        beta_out[(u64)t * {h_v}ull + vh] = gdn_sigmoid(br);
      }}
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

  # Step a single pointer by 8*128 across 4 blocks with asm("+v") to prevent LICM/CSE
  # address hoisting from inflating VGPRs across the token loop.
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
  decay_kv_lines = "\n    ".join(
    f"s{r} *= g; kv = __builtin_fmaf(s{r}, sk[r0 + {r}u], kv);"
    for r in range(32)
  )
  upd_o_lines = "\n    ".join(
    f"s{r} = __builtin_fmaf(sk[r0 + {r}u], delta, s{r}); o_part = __builtin_fmaf(s{r}, sq[r0 + {r}u], o_part);"
    for r in range(32)
  )
  if emit_snap and T > 1:
    snap_body = _off_blocks(
      "snap_state", f"((u64)t * {h_v}ull + (u64)h) * {S * S}ull + (u64)r0 * 128u + col",
      lambda idx, elem: _st_s(elem, f"s{idx}"),
    )
    snap_block = f"""if (t + 1u < {T}u) {{
      {snap_body}
    }}"""
  else:
    snap_block = ""

  store_lines = _off_blocks(
    "state", "s_head + (u64)r0 * 128u + col",
    lambda idx, elem: _st_s(elem, f"s{idx}"),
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
  __attribute__((shared)) double smem_norm[4];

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
  c_ty = "float" if state_dtype == "fp32" else "f16"
  return _GDN_HEADER + rf"""
KERNEL({kname}, 256)(
    {c_ty}* __restrict__ state_p,
    const {c_ty}* __restrict__ snap_state_p,
    const i32* __restrict__ accept_idx) {{
  const u32 i = wg_id() * 256u + tid();
  if (i >= {n_vec16}u) return;
  const i32 idx = accept_idx[0];
  if (idx < 0) return;
  u8* state = (u8*)state_p;
  const u8* snap_state = (const u8*)snap_state_p;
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
    float* __restrict__ conv_state_p,
    const float* __restrict__ snap_conv_p,
    const i32* __restrict__ accept_idx) {{
  const u32 i = wg_id() * 256u + tid();
  if (i >= {n_vec16}u) return;
  const i32 idx = accept_idx[0];
  if (idx < 0) return;
  u8* conv_state = (u8*)conv_state_p;
  const u8* snap_conv = (const u8*)snap_conv_p;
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
  has_n_valid: bool = False,
) -> str:
  assert S == 128 and T >= 1 and h_v % h_k == 0 and state_dtype in ("fp32", "fp16")
  nchunks = (T + 63) // 64
  st_t = "float" if state_dtype == "fp32" else "f16"
  wt = "i16" if use_bf16 else "f16"
  wvec = "bf16x16" if use_bf16 else "f16x16"
  wmma_op = "wmma_bf16_f32" if use_bf16 else "wmma_f16_f32"
  to_w = "(i16)f32_to_bf16_bits" if use_bf16 else "f32_to_f16_clamped"
  from_w = "bf16_to_f32((u16)" if use_bf16 else "(float)("
  pack_w = "pack_bf16x2" if use_bf16 else "pack_f16x2"
  tag = "bf16" if use_bf16 else "f16"
  kname = kernel_name or (f"gdn_chunk64_wy_prefill_t{T}_hk{h_k}_hv{h_v}_{state_dtype}_{tag}" + ("_nv" if has_n_valid else ""))
  nv_arg = ",\n    const i32* __restrict__ n_valid_dev" if has_n_valid else ""
  nv_decl = "const u32 nv = (u32)n_valid_dev[0]; const u32 eff_nchunks = (nv + 63u) >> 6;" if has_n_valid else f"const u32 nv = {T}u; const u32 eff_nchunks = {nchunks}u;" 

  ld_st = lambda expr: f"({expr})" if state_dtype == "fp32" else f"gdn_ld_f16(&({expr}))"
  st_st = lambda lhs, rhs: f"{lhs} = ({rhs});" if state_dtype == "fp32" else f"{lhs} = f32_to_f16_clamped({rhs});"

  # 16-step 4x4 blocked WY solve with compile-time constant VGPRs (0 dynamic indexing / waterfalls).
  solve_lines = [
    "{",
    "float " + ", ".join(f"dr{k}" for k in range(16)) + ";",
    "const u32 g_idx = lane >> 3; const u32 col_c = wave * 8u + (lane & 7u);",
  ]
  for k in range(16):
    solve_lines.append(f"dr{k} = sm.run.u.s2.dlt[({k * 4}u + g_idx) * 32u + col_c];")
  for tg in range(16):
    t0_s = tg * 4
    solve_lines.append(f"if ({t0_s}u < n) {{")
    tw = tg >> 2
    tbase = (tw * (tw + 1)) // 2
    trl0 = (tg & 3) * 4
    if tg > 0:
      solve_lines.append("  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;")
      for k in range(tg):
        s_tile = k >> 2
        sc = (k & 3) * 4
        as_off = (tbase + s_tile) * 256
        solve_lines.append(f"  p0 = __builtin_fmaf(-{from_w}sm.run.u.s2.As[{as_off + (trl0+0)*16 + sc}u + g_idx]), dr{k}, p0);")
        solve_lines.append(f"  p1 = __builtin_fmaf(-{from_w}sm.run.u.s2.As[{as_off + (trl0+1)*16 + sc}u + g_idx]), dr{k}, p1);")
        solve_lines.append(f"  p2 = __builtin_fmaf(-{from_w}sm.run.u.s2.As[{as_off + (trl0+2)*16 + sc}u + g_idx]), dr{k}, p2);")
        solve_lines.append(f"  p3 = __builtin_fmaf(-{from_w}sm.run.u.s2.As[{as_off + (trl0+3)*16 + sc}u + g_idx]), dr{k}, p3);")
      for m in range(4):
        solve_lines.append(f"  p{m} += shfl_xor_c_f32<8u>(p{m}); p{m} += shfl_xor_c_f32<16u>(p{m});")
      solve_lines.append(f"  if (g_idx == 0u) dr{tg} += p0;")
      solve_lines.append(f"  else if (g_idx == 1u) dr{tg} += p1;")
      solve_lines.append(f"  else if (g_idx == 2u) dr{tg} += p2;")
      solve_lines.append(f"  else dr{tg} += p3;")
    sc = (tg & 3) * 4
    as_off = (tbase + (tg >> 2)) * 256
    solve_lines.append(f"  {{ const u32 l7 = lane & 7u;")
    solve_lines.append(f"    const float d0 = shfl_idx_f32(dr{tg}, l7);")
    solve_lines.append(f"    const float d1 = shfl_idx_f32(dr{tg}, l7 + 8u) - {from_w}sm.run.u.s2.As[{as_off + (trl0+1)*16 + sc}u]) * d0;")
    solve_lines.append(f"    if (g_idx == 1u) dr{tg} = d1;")
    solve_lines.append(f"    const float d2 = shfl_idx_f32(dr{tg}, l7 + 16u) - {from_w}sm.run.u.s2.As[{as_off + (trl0+2)*16 + sc}u]) * d0 - {from_w}sm.run.u.s2.As[{as_off + (trl0+2)*16 + sc + 1}u]) * d1;")
    solve_lines.append(f"    if (g_idx == 2u) dr{tg} = d2;")
    solve_lines.append(f"    const float d3 = shfl_idx_f32(dr{tg}, l7 + 24u) - {from_w}sm.run.u.s2.As[{as_off + (trl0+3)*16 + sc}u]) * d0 - {from_w}sm.run.u.s2.As[{as_off + (trl0+3)*16 + sc + 1}u]) * d1 - {from_w}sm.run.u.s2.As[{as_off + (trl0+3)*16 + sc + 2}u]) * d2;")
    solve_lines.append(f"    if (g_idx == 3u) dr{tg} = d3;")
    solve_lines.append("  }")
    solve_lines.append("}")
  for k in range(16):
    solve_lines.append(f"sm.run.u.s2.dlt[({k * 4}u + g_idx) * 32u + col_c] = dr{k};")
  solve_lines.append("}")
  solve_body = "\n".join(solve_lines)

  return _GDN_HEADER + rf"""
KERNEL_WPE({kname}, 128, 12, 16)(
    float* __restrict__ oc_out,
    {st_t}* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta{nv_arg}) {{
  // <= 30,208 B LDS (<= 32 KB -> 2 WGs/WGP, all 96 WGs resident simultaneously across 48 WGPs)
  __attribute__((shared, aligned(16))) union {{
    struct {{
      float gcum[64];
      float beta_s[64];
      union {{
        struct {{ {wt} Ks[64 * 128]; {wt} W16[32 * 128]; }} s1;
        struct {{ {wt} Ks[64 * 128]; float dlt[64 * 32]; {wt} As[10 * 256]; }} s2;
        struct {{ {wt} Ks[64 * 128]; {wt} dlt_p4[32 * 64]; {wt} dlt_p3[32 * 64]; {wt} P_scr[4 * 256]; }} s3;
        struct {{ {wt} Ks_R[64 * 64]; {wt} Ks_dead[64 * 64]; {wt} dlt_p4[32 * 64]; {wt} Ks_L[64 * 64]; }} s4;
      }} u;
    }} run;
    float st_lds[128 * 32];
  }} sm;

  const u32 idx  = wg_id();
  const u32 hh   = idx >> 2;
  const u32 sl   = idx & 3u;
  if (hh >= {h_v}u) return;
  const u32 j0   = sl * 32u;
  const u32 qh   = hh % {h_k}u;       // MODULO head pairing!
  const u64 s_head = (u64)hh * {S * S}ull;

  // Register-resident state slice W[128, 32] loaded coalesced via st_lds
  f32x8 w00, w01, w10, w11;
  {{
    const u32 tidx = tid();
    const u32 wave = __builtin_amdgcn_readfirstlane(tidx >> 5);
    const u32 lane = tidx & 31u;
    const u32 l16  = lane & 15u;
    const u32 half = lane >> 4;
    #pragma nounroll
    for (u32 e = tidx; e < 128u * 32u; e += 128u) {{
      sm.st_lds[e] = {ld_st("state[s_head + (u64)(e >> 5) * 128u + j0 + (e & 31u)]")};
    }}
    BAR();
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 r0 = wave * 32u + 2u * i + half;
      const u32 r1 = r0 + 16u;
      w00[i] = sm.st_lds[r0 * 32u + l16];
      w01[i] = sm.st_lds[r0 * 32u + l16 + 16u];
      w10[i] = sm.st_lds[r1 * 32u + l16];
      w11[i] = sm.st_lds[r1 * 32u + l16 + 16u];
    }}
    BAR();
  }}

  {nv_decl}
  #pragma nounroll
  for (u32 ch = 0u; ch < eff_nchunks; ++ch) {{
    const u32 t0 = ch * 64u;
    const u32 n  = (nv - t0) < 64u ? (nv - t0) : 64u;
    u32 tidx = tid();
    u32 lane = tidx & 31u;
    u32 wave = __builtin_amdgcn_readfirstlane(tidx >> 5);
    u32 l16  = lane & 15u;
    u32 half = lane >> 4;
    asm volatile("" : "+v"(tidx), "+v"(lane), "+s"(wave), "+v"(l16), "+v"(half));

    // Wave32 warp prefix sum for gcum + vectorized f32x4 Q load + W16 stage
    if (tidx < 64u) {{
      const u32 gt = (t0 + tidx < nv) ? (t0 + tidx) : (nv - 1u);
      float g = (tidx < n) ? gate[(u64)gt * {h_v}ull + hh] : 0.0f;
      sm.run.beta_s[tidx] = (tidx < n) ? beta[(u64)gt * {h_v}ull + hh] : 0.0f;
      #pragma unroll
      for (u32 d = 1u; d < 32u; d <<= 1u) {{
        const float prev = shfl_idx_f32(g, (lane >= d) ? (lane - d) : 0u);
        if (lane >= d) g += prev;
      }}
      sm.run.gcum[tidx] = g;
    }}
    #pragma unroll 4
    for (u32 e4 = tidx; e4 < 64u * 32u; e4 += 128u) {{
      const u32 tr = e4 >> 5;
      const u32 gt = (t0 + tr < nv) ? (t0 + tr) : (nv - 1u);
      const f32x4 qv = (tr < n) ? ld_f32x4(q + (u64)gt * {h_k * S}ull + (u64)qh * 128u + (e4 & 31u) * 4u) : (f32x4){{0, 0, 0, 0}};
      ((u32*)sm.run.u.s1.Ks)[e4 * 2u + 0u] = {pack_w}(qv[0], qv[1]);
      ((u32*)sm.run.u.s1.Ks)[e4 * 2u + 1u] = {pack_w}(qv[2], qv[3]);
    }}
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 r0 = wave * 32u + 2u * i + half;
      const u32 r1 = r0 + 16u;
      sm.run.u.s1.W16[(l16)       * 128u + r0] = {to_w}(w00[i]);
      sm.run.u.s1.W16[(l16 + 16u) * 128u + r0] = {to_w}(w01[i]);
      sm.run.u.s1.W16[(l16)       * 128u + r1] = {to_w}(w10[i]);
      sm.run.u.s1.W16[(l16 + 16u) * 128u + r1] = {to_w}(w11[i]);
    }}
    BAR();
    if (wave == 1u) sm.run.gcum[32u + lane] += sm.run.gcum[31u];
    BAR();

    // Phase 1b: Inter-chunk qW = exp(c_t) * (Q @ W_in) -> oc_out
    {{
      asm volatile("" : "+v"(tidx), "+v"(lane), "+s"(wave), "+v"(l16), "+v"(half));
      f32x8 qw0 = {{0,0,0,0,0,0,0,0}}, qw1 = {{0,0,0,0,0,0,0,0}};
      #pragma unroll 2
      for (u32 ks = 0u; ks < 8u; ++ks) {{
        {wvec} aq, b;
        __builtin_memcpy(&aq, &sm.run.u.s1.Ks[(wave * 16u + l16) * 128u + ks * 16u], 32);
        __builtin_memcpy(&b, &sm.run.u.s1.W16[l16 * 128u + ks * 16u], 32);
        qw0 = {wmma_op}(aq, b, qw0);
        __builtin_memcpy(&b, &sm.run.u.s1.W16[(l16 + 16u) * 128u + ks * 16u], 32);
        qw1 = {wmma_op}(aq, b, qw1);
      }}
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 tr = wave * 16u + 2u * i + half;
        if (tr < n) {{
          const float ect = gdn_expf(sm.run.gcum[tr]);
          const u64 out_row = (u64)(t0 + tr) * {h_v * S}ull + (u64)hh * 128u + j0;
          oc_out[out_row + l16]       = ect * qw0[i];
          oc_out[out_row + l16 + 16u] = ect * qw1[i];
        }}
      }}
    }}
    BAR();

    // Vectorized f32x4 K load -> compute kW = K @ W_in -> dlt
    #pragma unroll 4
    for (u32 e4 = tidx; e4 < 64u * 32u; e4 += 128u) {{
      const u32 tr = e4 >> 5;
      const u32 gt = (t0 + tr < nv) ? (t0 + tr) : (nv - 1u);
      const f32x4 kv = (tr < n) ? ld_f32x4(k + (u64)gt * {h_k * S}ull + (u64)qh * 128u + (e4 & 31u) * 4u) : (f32x4){{0, 0, 0, 0}};
      ((u32*)sm.run.u.s1.Ks)[e4 * 2u + 0u] = {pack_w}(kv[0], kv[1]);
      ((u32*)sm.run.u.s1.Ks)[e4 * 2u + 1u] = {pack_w}(kv[2], kv[3]);
    }}
    BAR();

    {{
      f32x8 kw0 = {{0,0,0,0,0,0,0,0}}, kw1 = {{0,0,0,0,0,0,0,0}};
      #pragma unroll 2
      for (u32 ks = 0u; ks < 8u; ++ks) {{
        {wvec} ak, b;
        __builtin_memcpy(&ak, &sm.run.u.s1.Ks[(wave * 16u + l16) * 128u + ks * 16u], 32);
        __builtin_memcpy(&b, &sm.run.u.s1.W16[l16 * 128u + ks * 16u], 32);
        kw0 = {wmma_op}(ak, b, kw0);
        __builtin_memcpy(&b, &sm.run.u.s1.W16[(l16 + 16u) * 128u + ks * 16u], 32);
        kw1 = {wmma_op}(ak, b, kw1);
      }}
      BAR();
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 tr = wave * 16u + 2u * i + half;
        const u32 gt = (t0 + tr < nv) ? (t0 + tr) : (nv - 1u);
        const float ect = (tr < n) ? gdn_expf(sm.run.gcum[tr]) : 0.0f;
        const float bt  = (tr < n) ? sm.run.beta_s[tr] : 0.0f;
        const u64 vo = (u64)gt * {h_v * S}ull + (u64)hh * 128u + j0 + l16;
        sm.run.u.s2.dlt[tr * 32u + l16]       = bt * (((tr < n) ? v[vo] : 0.0f) - ect * kw0[i]);
        sm.run.u.s2.dlt[tr * 32u + l16 + 16u] = bt * (((tr < n) ? v[vo + 16u] : 0.0f) - ect * kw1[i]);
      }}
    }}

    // Phase 2: Intra-chunk A + 4-wave blocked WY solve
    asm volatile("" : "+v"(tidx), "+v"(lane), "+s"(wave), "+v"(l16), "+v"(half));
    const u32 w_tbase = (wave * (wave + 1u)) >> 1u;
    #pragma nounroll
    for (u32 ct = 0u; ct <= wave; ++ct) {{
      f32x8 acc = {{0,0,0,0,0,0,0,0}};
      #pragma unroll 2
      for (u32 ks = 0u; ks < 8u; ++ks) {{
        {wvec} a, b;
        __builtin_memcpy(&a, &sm.run.u.s2.Ks[(wave * 16u + l16) * 128u + ks * 16u], 32);
        __builtin_memcpy(&b, &sm.run.u.s2.Ks[(ct   * 16u + l16) * 128u + ks * 16u], 32);
        acc = {wmma_op}(a, b, acc);
      }}
      {wt}* tile_p = &sm.run.u.s2.As[(w_tbase + ct) * 256u];
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 rl = 2u * i + half;
        const u32 tr = wave * 16u + rl;
        const u32 sc = ct * 16u + l16;
        float val = 0.0f;
        if (sc < tr && tr < n) {{
          val = sm.run.beta_s[tr] * gdn_expf(sm.run.gcum[tr] - sm.run.gcum[sc]) * acc[i];
        }}
        tile_p[rl * 16u + l16] = {to_w}(val);
      }}
    }}
    BAR();

    {solve_body}
    BAR();

    const float sigma = sm.run.gcum[n - 1u];
    const float sig_exp = gdn_expf(sigma);
    {{
      u32 p3[8], p4[8];
      #pragma unroll
      for (u32 p = 0u; p < 8u; ++p) {{
        const u32 e = tidx + p * 128u;
        const u32 c = e >> 5;
        const u32 sbase = (e & 31u) * 2u;
        const float v0 = (sbase + 0u < n) ? sm.run.u.s2.dlt[(sbase + 0u) * 32u + c] : 0.0f;
        const float v1 = (sbase + 1u < n) ? sm.run.u.s2.dlt[(sbase + 1u) * 32u + c] : 0.0f;
        p3[p] = {pack_w}(v0, v1);
        const float e0 = (sbase + 0u < n) ? (v0 * gdn_expf(sigma - sm.run.gcum[sbase + 0u])) : 0.0f;
        const float e1 = (sbase + 1u < n) ? (v1 * gdn_expf(sigma - sm.run.gcum[sbase + 1u])) : 0.0f;
        p4[p] = {pack_w}(e0, e1);
      }}
      BAR();
      #pragma unroll
      for (u32 p = 0u; p < 8u; ++p) {{
        ((u32*)sm.run.u.s3.dlt_p3)[tidx + p * 128u] = p3[p];
        ((u32*)sm.run.u.s3.dlt_p4)[tidx + p * 128u] = p4[p];
      }}
    }}
    BAR();

    // Phase 3: Wave-private P_scr[wave*256] requires 0 BAR() inside ct loop!
    asm volatile("" : "+v"(tidx), "+v"(lane), "+s"(wave), "+v"(l16), "+v"(half));
    {{
      f32x8 o0 = {{0,0,0,0,0,0,0,0}}, o1 = {{0,0,0,0,0,0,0,0}};
      const u32 tr_q = wave * 16u + l16;
      const u32 gt_q = (t0 + tr_q < nv) ? (t0 + tr_q) : (nv - 1u);
      const float* q_row = (tr_q < n) ? (q + (u64)gt_q * {h_k * S}ull + (u64)qh * 128u) : (const float*)0;

      #pragma nounroll
      for (u32 ct = 0u; ct <= wave; ++ct) {{
        f32x8 acc = {{0,0,0,0,0,0,0,0}};
        #pragma unroll 2
        for (u32 ks = 0u; ks < 8u; ++ks) {{
          {wvec} aq, bk;
          if (q_row) {{
            const float* qp = q_row + ks * 16u;
            const f32x4 q0 = ld_f32x4(qp + 0u), q1 = ld_f32x4(qp + 4u);
            const f32x4 q2 = ld_f32x4(qp + 8u), q3 = ld_f32x4(qp + 12u);
            u32* aq32 = (u32*)&aq;
            aq32[0] = {pack_w}(q0[0], q0[1]); aq32[1] = {pack_w}(q0[2], q0[3]);
            aq32[2] = {pack_w}(q1[0], q1[1]); aq32[3] = {pack_w}(q1[2], q1[3]);
            aq32[4] = {pack_w}(q2[0], q2[1]); aq32[5] = {pack_w}(q2[2], q2[3]);
            aq32[6] = {pack_w}(q3[0], q3[1]); aq32[7] = {pack_w}(q3[2], q3[3]);
          }} else {{
            u32* aq32 = (u32*)&aq;
            #pragma unroll
            for (int m = 0; m < 8; ++m) aq32[m] = 0u;
          }}
          __builtin_memcpy(&bk, &sm.run.u.s3.Ks[(ct * 16u + l16) * 128u + ks * 16u], 32);
          acc = {wmma_op}(aq, bk, acc);
        }}
        {wt}* my_p = &sm.run.u.s3.P_scr[wave * 256u];
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
          const u32 rl = 2u * i + half;
          const u32 tr = wave * 16u + rl;
          const u32 sc = ct * 16u + l16;
          float val = 0.0f;
          if (sc <= tr && tr < n) val = gdn_expf(sm.run.gcum[tr] - sm.run.gcum[sc]) * acc[i];
          my_p[rl * 16u + l16] = {to_w}(val);
        }}
        __builtin_amdgcn_wave_barrier();
        {wvec} ap, bd;
        __builtin_memcpy(&ap, &sm.run.u.s3.P_scr[wave * 256u + l16 * 16u], 32);
        __builtin_memcpy(&bd, &sm.run.u.s3.dlt_p3[l16 * 64u + ct * 16u], 32);
        o0 = {wmma_op}(ap, bd, o0);
        __builtin_memcpy(&bd, &sm.run.u.s3.dlt_p3[(l16 + 16u) * 64u + ct * 16u], 32);
        o1 = {wmma_op}(ap, bd, o1);
      }}
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 tr = wave * 16u + 2u * i + half;
        if (tr < n) {{
          const u64 out_row = (u64)(t0 + tr) * {h_v * S}ull + (u64)hh * 128u + j0;
          oc_out[out_row + l16]       += o0[i];
          oc_out[out_row + l16 + 16u] += o1[i];
        }}
      }}
    }}
    BAR();

    // Phase 4: Race-free Ks transpose via Ks_L + register tmp_r[32] -> single BAR before Ks_R write
    asm volatile("" : "+v"(tidx), "+v"(lane), "+s"(wave), "+v"(l16), "+v"(half));
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      w00[i] *= sig_exp; w01[i] *= sig_exp; w10[i] *= sig_exp; w11[i] *= sig_exp;
    }}
    #pragma nounroll
    for (u32 e = tidx; e < 64u * 64u; e += 128u) {{
      const u32 dd = e >> 6;
      const u32 s  = e & 63u;
      sm.run.u.s4.Ks_L[e] = sm.run.u.s3.Ks[s * 128u + dd];
    }}
    {{
      {wt} tmp_r[32];
      #pragma unroll
      for (u32 p = 0u; p < 32u; ++p) {{
        const u32 e = tidx + p * 128u;
        const u32 dd = e >> 6;
        const u32 s  = e & 63u;
        tmp_r[p] = sm.run.u.s3.Ks[s * 128u + 64u + dd];
      }}
      BAR();
      #pragma unroll
      for (u32 p = 0u; p < 32u; ++p) {{
        sm.run.u.s4.Ks_R[tidx + p * 128u] = tmp_r[p];
      }}
    }}
    BAR();
    {{
      {wt}* my_ks = (wave < 2u) ? &sm.run.u.s4.Ks_L[wave * 32u * 64u] : &sm.run.u.s4.Ks_R[(wave - 2u) * 32u * 64u];
      #pragma unroll 2
      for (u32 ks = 0u; ks < 4u; ++ks) {{
        {wvec} ak, bd;
        __builtin_memcpy(&bd, &sm.run.u.s4.dlt_p4[l16 * 64u + ks * 16u], 32);
        __builtin_memcpy(&ak, &my_ks[l16 * 64u + ks * 16u], 32);
        w00 = {wmma_op}(ak, bd, w00);
        __builtin_memcpy(&ak, &my_ks[(16u + l16) * 64u + ks * 16u], 32);
        w10 = {wmma_op}(ak, bd, w10);
        __builtin_memcpy(&bd, &sm.run.u.s4.dlt_p4[(l16 + 16u) * 64u + ks * 16u], 32);
        w11 = {wmma_op}(ak, bd, w11);
        __builtin_memcpy(&ak, &my_ks[l16 * 64u + ks * 16u], 32);
        w01 = {wmma_op}(ak, bd, w01);
      }}
    }}
    BAR();
  }}

  // Store final register-resident state slice ONCE (coalesced via st_lds)
  {{
    const u32 tidx = tid();
    const u32 wave = __builtin_amdgcn_readfirstlane(tidx >> 5);
    const u32 lane = tidx & 31u;
    const u32 l16  = lane & 15u;
    const u32 half = lane >> 4;
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 r0 = wave * 32u + 2u * i + half;
      const u32 r1 = r0 + 16u;
      sm.st_lds[r0 * 32u + l16]       = w00[i];
      sm.st_lds[r0 * 32u + l16 + 16u] = w01[i];
      sm.st_lds[r1 * 32u + l16]       = w10[i];
      sm.st_lds[r1 * 32u + l16 + 16u] = w11[i];
    }}
    BAR();
    #pragma nounroll
    for (u32 e = tidx; e < 128u * 32u; e += 128u) {{
      {st_st("state[s_head + (u64)(e >> 5) * 128u + j0 + (e & 31u)]", "sm.st_lds[e]")}
    }}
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
KERNEL({kname}, 256)(
    float* __restrict__ y_out,
    const float* __restrict__ oc,
    const float* __restrict__ z,
    const float* __restrict__ ssm_norm) {{
  const u32 idx = wg_id() * 8u + (tid() >> 5);
  if (idx >= {T * h_v}u) return;
  const u32 lane = lane_id();
  const u64 off = (u64)idx * 128ull + lane * 4u;
  const f32x4 o = ld_f32x4(oc + off);
  const f32x4 zv = ld_f32x4(z + off);
  const f32x4 sn = ld_f32x4(ssm_norm + lane * 4u);
  double sq = (double)o[0] * (double)o[0] + (double)o[1] * (double)o[1]
            + (double)o[2] * (double)o[2] + (double)o[3] * (double)o[3];
  sq += gdn_shfl_xor_f64(sq, 16u);
  sq += gdn_shfl_xor_f64(sq, 8u);
  sq += gdn_shfl_xor_f64(sq, 4u);
  sq += gdn_shfl_xor_f64(sq, 2u);
  sq += gdn_shfl_xor_f64(sq, 1u);
  const float inv = (float)gdn_rsqrt_f64(sq * (1.0 / 128.0) + {eps!r});
  f32x4 out;
  out[0] = o[0] * inv * sn[0] * gdn_sigmoid(zv[0]);
  out[1] = o[1] * inv * sn[1] * gdn_sigmoid(zv[1]);
  out[2] = o[2] * inv * sn[2] * gdn_sigmoid(zv[2]);
  out[3] = o[3] * inv * sn[3] * gdn_sigmoid(zv[3]);
  st_f32x4(y_out + off, out);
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
  n_valid_dev: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
  """Parallel chunked prefill GDN pre-step.

  Returns (q_out, k_out, v_out, gate_out, beta_out, conv_state_out).
  """
  S = 128
  C = (2 * h_k + h_v) * S
  T = int(qkv.shape[0])
  dev, arch = qkv.device, get_device_arch(qkv.device)
  has_nv = n_valid_dev is not None
  kname = f"gdn_pre_prefill_t{T}_hk{h_k}_hv{h_v}" + ("_nv" if has_nv else "")
  src = gdn_pre_prefill_src(T, h_k=h_k, h_v=h_v, S=S, eps=eps, kernel_name=kname, has_n_valid=has_nv)

  q_out = Tensor.empty(T * h_k * S, dtype=dtypes.float32, device=dev)
  k_out = Tensor.empty(T * h_k * S, dtype=dtypes.float32, device=dev)
  v_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(T * h_v, dtype=dtypes.float32, device=dev)
  beta_out = Tensor.empty(T * h_v, dtype=dtypes.float32, device=dev)
  conv_state_out = Tensor.empty(C * 3, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * C * 14, mem=T * C * 20)
  prog = make_program_fxn(kname, src, ((T + 31) // 32) * (2 * h_k + h_v), 128, est, arch=arch)

  extra = (n_valid_dev.reshape(-1),) if has_nv else ()
  outs = q_out.custom_kernel(
    k_out, v_out, gate_out, beta_out, conv_state_out,
    conv_state_in.reshape(-1), qkv.reshape(-1), conv_w.reshape(-1),
    alpha_raw.reshape(-1), beta_raw.reshape(-1), dt_bias.reshape(-1), ssm_a.reshape(-1),
    *extra,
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
  out = state.reshape(-1).custom_kernel(
    snap_state.reshape(-1), accept_idx.reshape(-1),
    fxn=prog,
  )[0]
  return out.reshape(h_v, S, S)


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
  out = conv_state.reshape(-1).custom_kernel(
    snap_conv.reshape(-1), accept_idx.reshape(-1),
    fxn=prog,
  )[0]
  return out.reshape(C, 3)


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
  n_valid_dev: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
  """Register-resident Chunk-64 WY prefill (WMMA f16/bf16) + fused out-norm * sigmoid(z).

  Returns (y_out [T, h_v, 128], state_new [h_v, 128, 128]).
  """
  S = 128
  T = int(v.shape[0])
  dev, arch = state.device, get_device_arch(state.device)
  tag = "bf16" if use_bf16 else "f16"
  has_nv = n_valid_dev is not None
  kname_wy = f"gdn_chunk64_wy_prefill_t{T}_hk{h_k}_hv{h_v}_{state_dtype}_{tag}" + ("_nv" if has_nv else "")
  src_wy = gdn_chunk64_wy_prefill_src(T, h_k=h_k, h_v=h_v, S=S, state_dtype=state_dtype, use_bf16=use_bf16, kernel_name=kname_wy, has_n_valid=has_nv)

  oc_out = Tensor.empty(T * h_v * S, dtype=dtypes.float32, device=dev)
  eb = 4 if state_dtype == "fp32" else 2
  est_wy = Estimates(ops=T * h_v * S * (6 * S + 128), mem=2 * h_v * S * S * eb + T * (2 * h_k + 2 * h_v) * S * 4)
  extra = (n_valid_dev.reshape(-1),) if has_nv else ()
  outs_wy = oc_out.custom_kernel(
    state.reshape(-1), q.reshape(-1), k.reshape(-1), v.reshape(-1), gate.reshape(-1), beta.reshape(-1),
    *extra,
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
    fxn=make_program_fxn(kname_n, src_n, (T * h_v + 7) // 8, 256, est_n, arch=arch),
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

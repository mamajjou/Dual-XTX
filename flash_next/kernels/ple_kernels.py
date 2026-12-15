"""RDNA3 (gfx1100) Custom HIP->LLVM-IR Kernel Suite for Qwen3.8-Flash-Next PLE (Layer 1).

Exact Qwen3.8-Flash-Next Layer-1 Per-Layer Embedding (PLE) geometry (verified against Strata ple.hpp / ple.cu):
  - n_embd = 2560, hc = 4, hc_dim = 10240
  - Raw USERPTR ring buffer row: 16 heads x 90 B IQ4_NL (5 blocks x 18 B = 160 elems/head -> 2560 floats)
  - IQ4_NL 16-entry LUT decoded via RDNA3 v_perm_b32 (0 LDS, 0 .rodata tables, 0 relocs!)
  - Grouped RMSNorm (4 streams x 2560) accumulating (double)(x * x), NO (1 + w) folding
  - Signed-sqrt sigmoid gate: s[c] = dot(key_norm[c], query_norm[c]) / sqrt(2560),
    gate[c] = sigmoid(sign(s[c]) * sqrt(max(|s[c]|, 1e-6)))
  - gated[c, d] = value[d] * gate[c]
  - normalized = grouped_norm(gated, ple_norm_conv)   <-- CONV INPUT IS `normalized`, NOT `gated`!
  - Dilated 4-tap causal conv1d (kernel=4, dilation=3, 9-row history `hist[ch * 9 + row]`, GGML-native kW[ch * 4 + k] FP16)
  - out = hidden + gated + silu(conv)
  - In-VGPR 9-row history advance + per-step snapshot (t < T-1) + instant vectorized rollback for speculative verify!

Kernels:
  1. ple_iq4nl_dequant_kernel             -- Standalone USERPTR IQ4_NL [T, 16, 90] -> emb [T, 2560] (for prefill GEMM)
  2. ple_iq4nl_dequant_and_proj_kernel    -- Fused USERPTR IQ4_NL -> LDS emb[2560] + BF16 ple_key & ple_value GEMV
  3. ple_iq4nl_dequant_and_forward_kernel -- Fused 5-stage PLE norm/gate/bcast/norm_conv (128 B LDS, 0 DRAM intermediates)
  4. ple_conv_snap_forward_kernel         -- VGPR-resident 9-row dilated conv1d + silu + add3 + snapshot (T=1..16)
  5. ple_conv_snap_rollback_kernel        -- Instant vectorized rollback of PLE 9-row conv history from snap_hist[idx]
  6. ple_conv_prefill_kernel              -- Parallel causal dilated conv1d + silu + add3 + race-free hist_out (prefill)
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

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
# PLE Geometry Constants (Layer 1)
# ---------------------------------------------------------------------------

PLE_N_EMBD = 2560
PLE_HC = 4
PLE_HC_DIM = PLE_HC * PLE_N_EMBD          # 10240
PLE_N_HEADS = 16
PLE_HEAD_DIM = 160                        # 16 * 160 = 2560
PLE_ROW_BYTES_IQ4NL = 90                  # 5 blocks * 18 B
PLE_TOKEN_BYTES_IQ4NL = PLE_N_HEADS * PLE_ROW_BYTES_IQ4NL  # 1440 B
PLE_CONV_KERNEL = 4
PLE_CONV_DILATION = 3
PLE_HIST_ROWS = 9                         # (4 - 1) * 3
PLE_RMS_EPS = 1e-6

IQ4_NL_LUT = np.asarray(
  [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
  dtype=np.int8,
)


# ---------------------------------------------------------------------------
# PLE Device Helpers (v_perm_b32 IQ4_NL LUT, 0 .rodata, 0 libcalls, 0 spills)
# ---------------------------------------------------------------------------

PLE_EXTRA_DEV = r"""
DEV float ple_expf(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
DEV float ple_sigmoid(float x) { return 1.0f / (1.0f + ple_expf(-x)); }
DEV float ple_silu(float x) { return x * ple_sigmoid(x); }
DEV float ple_sqrtf(float x) { return __builtin_amdgcn_sqrtf(x); }
DEV float ple_rsqrtf(float x) { return __builtin_amdgcn_rsqf(x); }

// 0-LDS, 0-.rodata IQ4_NL 16-entry signed int8 LUT via RDNA3 v_perm_b32:
//   [0..7]  = {-127, -104, -83, -65, -49, -35, -22, -10} = {0x81,0x98,0xad,0xbf, 0xcf,0xdd,0xea,0xf6}
//   [8..15] = {   1,   13,  25,  38,  53,  69,  89, 113} = {0x01,0x0d,0x19,0x26, 0x35,0x45,0x59,0x71}
DEV i32 iq4nl_lut_val(u32 nib) {
  const u32 sel = nib & 7u;
  const u32 lo  = v_perm_b32(0xf6eaddcfu, 0xbfad9881u, sel);
  const u32 hi  = v_perm_b32(0x71594535u, 0x26190d01u, sel);
  const u32 b   = (nib & 8u) ? (hi & 0xffu) : (lo & 0xffu);
  return (i32)(i8)(u8)b;
}

// Dequantize one element e in [0..2559] from raw 16x90 B IQ4_NL token payload
DEV float ple_iq4nl_elem(const u8* raw_tok, u32 e) {
  const u32 head = e / 160u;
  const u32 he   = e - head * 160u;
  const u32 blk  = he >> 5;
  const u32 j    = he & 31u;
  const u8* bp   = raw_tok + head * 90u + blk * 18u;
  const float d  = f16_to_f32(ld_u16(bp));
  const u32 qb   = ld_u8_safe(bp + 2u + (j & 15u));
  const u32 nib  = (j < 16u) ? (qb & 0xfu) : (qb >> 4);
  return d * (float)iq4nl_lut_val(nib);
}

// Exact float64 block-wide sum over 256 threads (8 waves), broadcast via shared double[8]
DEV double ple_block_sum_f64(double v, double* smem_d, u32 tidx) {
  BAR();
  const u32 lane = lane_id();
  const u32 wave = tidx >> 5;
  // Store 256 doubles or reduce per-wave via LDS? Use smem_d[256] for exact deterministic tree sum!
  smem_d[tidx] = v;
  BAR();
  if (tidx < 128u) smem_d[tidx] += smem_d[tidx + 128u]; BAR();
  if (tidx < 64u)  smem_d[tidx] += smem_d[tidx + 64u];  BAR();
  if (tidx < 32u)  smem_d[tidx] += smem_d[tidx + 32u];  BAR();
  if (tidx < 16u)  smem_d[tidx] += smem_d[tidx + 16u];  BAR();
  if (tidx < 8u)   smem_d[tidx] += smem_d[tidx + 8u];   BAR();
  if (tidx < 4u)   smem_d[tidx] += smem_d[tidx + 4u];   BAR();
  if (tidx < 2u)   smem_d[tidx] += smem_d[tidx + 2u];   BAR();
  if (tidx == 0u)  smem_d[0] += smem_d[1];
  BAR();
  (void)lane; (void)wave;
  return smem_d[0];
}
"""

_PLE_HEADER = RDNA3_PRELUDE + PLE_EXTRA_DEV


# ---------------------------------------------------------------------------
# 1. Standalone USERPTR IQ4_NL Dequant (for Prefill Batched GEMM)
# ---------------------------------------------------------------------------

def ple_iq4nl_dequant_src(
  T: int,
  kernel_name: Optional[str] = None,
) -> str:
  assert T >= 1
  total = T * PLE_N_EMBD
  kname = kernel_name or f"ple_iq4nl_dequant_t{T}"
  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ emb_out,
    const u8* __restrict__ raw_iq4nl) {{
  const u32 i = wg_id() * 256u + tid();
  if (i >= {total}u) return;
  const u32 t = i / {PLE_N_EMBD}u;
  const u32 e = i - t * {PLE_N_EMBD}u;
  emb_out[i] = ple_iq4nl_elem(raw_iq4nl + (u64)t * {PLE_TOKEN_BYTES_IQ4NL}ull, e);
}}
"""


# ---------------------------------------------------------------------------
# 2. Fused USERPTR IQ4_NL Dequant + BF16 ple_key & ple_value Projections (Decode)
#    Reads raw 16x90 B IQ4_NL from KFD USERPTR ring buffer into LDS emb_s[2560],
#    computes BOTH proj_key[10240] and proj_value[2560] in ONE kernel launch!
# ---------------------------------------------------------------------------

def ple_iq4nl_dequant_and_proj_src(
  T: int,
  kernel_name: Optional[str] = None,
) -> str:
  assert 1 <= T <= 32
  total_rows = PLE_HC_DIM + PLE_N_EMBD  # 10240 + 2560 = 12800 rows
  rows_per_wg = 8                       # 8 waves -> 1 wave per output row -> 1600 WGs/tok
  assert total_rows % rows_per_wg == 0
  wgs_per_tok = total_rows // rows_per_wg
  kname = kernel_name or f"ple_iq4nl_dequant_and_proj_t{T}"
  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ proj_key,
    float* __restrict__ proj_value,
    const u8* __restrict__ raw_iq4nl,
    const u16* __restrict__ w_key_bf16,
    const u16* __restrict__ w_val_bf16) {{
  // 10 KB LDS: dequantized BF16-rounded embedding shared across all 8 rows in this WG!
  __attribute__((shared)) float emb_s[{PLE_N_EMBD}];

  const u32 idx  = wg_id();
  const u32 t    = idx / {wgs_per_tok}u;
  const u32 wg_r = idx % {wgs_per_tok}u;
  if (t >= {T}u) return;
  const u32 tidx = tid();
  const u32 wave = tidx >> 5;
  const u32 lane = lane_id();

  // Stage & dequantize 16x90 B IQ4_NL directly from KFD USERPTR ring buffer into LDS
  const u8* raw_tok = raw_iq4nl + (u64)t * {PLE_TOKEN_BYTES_IQ4NL}ull;
  #pragma unroll
  for (u32 k = 0u; k < 10u; ++k) {{
    const u32 e = tidx + k * 256u;
    const float v = ple_iq4nl_elem(raw_tok, e);
    // Match Strata BF16 activation contract: round activation to BF16 before BF16 weight dot
    emb_s[e] = bf16_to_f32((u32)f32_to_bf16_bits(v));
  }}
  BAR();

  const u32 row = wg_r * 8u + wave;
  const bool is_val = row >= {PLE_HC_DIM}u;
  const u32 r = is_val ? (row - {PLE_HC_DIM}u) : row;
  const u16* wrow = (is_val ? w_val_bf16 : w_key_bf16) + (u64)r * {PLE_N_EMBD}ull;

  // Each lane walks 2560 / 32 = 80 elements (10 iterations of 8 BF16 = 16-byte aligned u32x4 loads!)
  float acc = 0.0f;
  #pragma nounroll
  for (u32 j = lane; j < {PLE_N_EMBD // 8}u; j += 32u) {{
    const u32x4 wv = ld_u32x4((const u8*)(wrow + j * 8u));
    const u32 base = j * 8u;
    acc = __builtin_fmaf(bf16_to_f32(wv.x & 0xffffu), emb_s[base + 0u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.x >> 16),     emb_s[base + 1u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.y & 0xffffu), emb_s[base + 2u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.y >> 16),     emb_s[base + 3u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.z & 0xffffu), emb_s[base + 4u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.z >> 16),     emb_s[base + 5u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.w & 0xffffu), emb_s[base + 6u], acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.w >> 16),     emb_s[base + 7u], acc);
  }}
  acc = wave_sum(acc);
  if (lane == 0u) {{
    if (is_val) proj_value[(u64)t * {PLE_N_EMBD}ull + r] = acc;
    else        proj_key[(u64)t * {PLE_HC_DIM}ull + r]   = acc;
  }}
}}
"""


# ---------------------------------------------------------------------------
# 3. Fused Layer-1 PLE Post-Projection Kernel (`ple_iq4nl_dequant_and_forward_kernel`)
#    Fuses ALL 5 stages per (token, stream c in 0..3) in 1 kernel with ~2 KB LDS:
#      1. key_norm   = grouped_norm(proj_key, w_norm_key)       [(double)(x*x)]
#      2. query_norm = grouped_norm(hidden,   w_norm_query)     [(double)(x*x)]
#      3. gate[c]    = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))   [s = dot(k,q)/sqrt(2560)]
#      4. gated      = proj_value * gate[c]
#      5. normalized = grouped_norm(gated,    w_norm_conv)      [(double)(x*x)]
# ---------------------------------------------------------------------------

def ple_iq4nl_dequant_and_forward_src(
  T: int,
  eps: float = PLE_RMS_EPS,
  kernel_name: Optional[str] = None,
) -> str:
  assert T >= 1
  inv_sqrt_n = 1.0 / math.sqrt(float(PLE_N_EMBD))
  kname = kernel_name or f"ple_iq4nl_dequant_and_forward_t{T}"
  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ gated_out,
    float* __restrict__ norm_out,
    const float* __restrict__ proj_key,
    const float* __restrict__ proj_value,
    const float* __restrict__ hidden,
    const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_query,
    const float* __restrict__ w_norm_conv) {{
  // Only 2 KB LDS for exact float64 tree reductions!
  __attribute__((shared)) double smem_d[256];

  const u32 idx  = wg_id();
  const u32 t    = idx >> 2;
  const u32 c    = idx & 3u;     // residual stream 0..3
  if (t >= {T}u) return;
  const u32 tidx = tid();

  const u64 stream_off = ((u64)t * {PLE_HC}ull + (u64)c) * {PLE_N_EMBD}ull;
  const u64 w_off      = (u64)c * {PLE_N_EMBD}ull;
  const u64 v_off      = (u64)t * {PLE_N_EMBD}ull;

  // Hold 10 elements per thread (256 * 10 = 2560) in VGPRs -> 20 VGPRs, 0 spills!
  float kv[10];
  float qv[10];
  double ss_k = 0.0;
  double ss_q = 0.0;
  #pragma unroll
  for (u32 i = 0u; i < 10u; ++i) {{
    const u32 d = tidx + i * 256u;
    const float k = proj_key[stream_off + d];
    const float q = hidden[stream_off + d];
    kv[i] = k;
    qv[i] = q;
    // Exact ggml/Strata ple.cu rounding: product rounded in f32 BEFORE widening to double
    ss_k += (double)(k * k);
    ss_q += (double)(q * q);
  }}
  const float mean_k = (float)(ple_block_sum_f64(ss_k, smem_d, tidx) / (double){PLE_N_EMBD});
  const float mean_q = (float)(ple_block_sum_f64(ss_q, smem_d, tidx) / (double){PLE_N_EMBD});
  const float scale_k = ple_rsqrtf(mean_k + {eps!r}f);
  const float scale_q = ple_rsqrtf(mean_q + {eps!r}f);

  // Normalize key & query in registers and compute dot(key_norm, query_norm) in double
  double dot = 0.0;
  #pragma unroll
  for (u32 i = 0u; i < 10u; ++i) {{
    const u32 d = tidx + i * 256u;
    const float kn = kv[i] * scale_k * w_norm_key[w_off + d];
    const float qn = qv[i] * scale_q * w_norm_query[w_off + d];
    dot += (double)(kn * qn);
  }}
  const float s = (float)ple_block_sum_f64(dot, smem_d, tidx) * {inv_sqrt_n!r}f;
  const float mag = ple_sqrtf(__builtin_fmaxf(__builtin_fabsf(s), 1e-6f));
  const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
  const float gate = ple_sigmoid(sgn * mag);

  // Broadcast gate onto value -> gated, and compute grouped_norm(gated, w_norm_conv) -> normalized!
  double ss_g = 0.0;
  #pragma unroll
  for (u32 i = 0u; i < 10u; ++i) {{
    const u32 d = tidx + i * 256u;
    const float g = proj_value[v_off + d] * gate;
    kv[i] = g;
    gated_out[stream_off + d] = g;
    ss_g += (double)(g * g);
  }}
  const float mean_g = (float)(ple_block_sum_f64(ss_g, smem_d, tidx) / (double){PLE_N_EMBD});
  const float scale_g = ple_rsqrtf(mean_g + {eps!r}f);

  #pragma unroll
  for (u32 i = 0u; i < 10u; ++i) {{
    const u32 d = tidx + i * 256u;
    norm_out[stream_off + d] = kv[i] * scale_g * w_norm_conv[w_off + d];
  }}
}}
"""


# ---------------------------------------------------------------------------
# 4. VGPR-Resident Dilated 4-Tap Conv1d + SiLU + Residual Add3 + Snapshot/Rollback
#    Dilation=3, 9-row history `hist[ch * 9 + row]` (oldest=0, newest=8),
#    GGML-native FP16 conv weights `kW[ch * 4 + k]`, taps at rows {0, 3, 6, current}
# ---------------------------------------------------------------------------

def ple_conv_snap_forward_src(
  T: int,
  emit_snap: bool = True,
  kernel_name: Optional[str] = None,
) -> str:
  assert 1 <= T <= 32
  kname = kernel_name or f"ple_conv_snap_forward_t{T}" + ("_snap" if emit_snap else "")
  snap_arg = "float* __restrict__ snap_hist, " if emit_snap else ""
  if emit_snap and T > 1:
    snap_write = f"""if (t + 1u < {T}u) {{
      const u64 sb = ((u64)t * {PLE_HC_DIM}ull + (u64)ch) * {PLE_HIST_ROWS}ull;
      snap_hist[sb + 0u] = h0; snap_hist[sb + 1u] = h1; snap_hist[sb + 2u] = h2;
      snap_hist[sb + 3u] = h3; snap_hist[sb + 4u] = h4; snap_hist[sb + 5u] = h5;
      snap_hist[sb + 6u] = h6; snap_hist[sb + 7u] = h7; snap_hist[sb + 8u] = h8;
    }}"""
  else:
    snap_write = ""

  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ out,
    float* __restrict__ hist,
    {snap_arg}const float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ normalized,
    const u16* __restrict__ conv1d_f16) {{
  const u32 ch = wg_id() * 256u + tid();
  if (ch >= {PLE_HC_DIM}u) return;

  // Hold all 9 history taps + 4 conv weights in VGPRs across all T speculative tokens!
  const u64 hb = (u64)ch * {PLE_HIST_ROWS}ull;
  float h0 = hist[hb + 0u], h1 = hist[hb + 1u], h2 = hist[hb + 2u];
  float h3 = hist[hb + 3u], h4 = hist[hb + 4u], h5 = hist[hb + 5u];
  float h6 = hist[hb + 6u], h7 = hist[hb + 7u], h8 = hist[hb + 8u];

  const u8* wp = (const u8*)(conv1d_f16 + (u64)ch * 4ull);
  const float w0 = f16_to_f32(ld_u16(wp + 0u));
  const float w1 = f16_to_f32(ld_u16(wp + 2u));
  const float w2 = f16_to_f32(ld_u16(wp + 4u));
  const float w3 = f16_to_f32(ld_u16(wp + 6u));

  #pragma nounroll
  for (u32 t = 0u; t < {T}u; ++t) {{
    const u64 off = (u64)t * {PLE_HC_DIM}ull + (u64)ch;
    const float cur_n = normalized[off];
    // Dilation 3, kernel 4, nhist 9 -> taps read rows 0, 3, 6, and current (row 9)
    const float conv_raw = __builtin_fmaf(w0, h0, __builtin_fmaf(w1, h3, __builtin_fmaf(w2, h6, w3 * cur_n)));
    out[off] = hidden[off] + gated[off] + ple_silu(conv_raw);

    // Advance 9-row FIFO history in registers
    h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = cur_n;
    {snap_write}
  }}

  hist[hb + 0u] = h0; hist[hb + 1u] = h1; hist[hb + 2u] = h2;
  hist[hb + 3u] = h3; hist[hb + 4u] = h4; hist[hb + 5u] = h5;
  hist[hb + 6u] = h6; hist[hb + 7u] = h7; hist[hb + 8u] = h8;
}}
"""


def ple_conv_snap_rollback_src(
  kernel_name: Optional[str] = None,
) -> str:
  total_bytes = PLE_HC_DIM * PLE_HIST_ROWS * 4  # 10240 * 9 * 4 = 368,640 B (divisible by 16!)
  assert total_bytes % 16 == 0
  n_vec16 = total_bytes // 16
  kname = kernel_name or "ple_conv_snap_rollback_kernel"
  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ hist_p,
    const float* __restrict__ snap_hist_p,
    const i32* __restrict__ accept_idx) {{
  const u32 i = wg_id() * 256u + tid();
  if (i >= {n_vec16}u) return;
  const i32 idx = accept_idx[0];
  if (idx < 0) return;
  u8* hist = (u8*)hist_p;
  const u8* snap_hist = (const u8*)snap_hist_p;
  const u64 src_off = (u64)idx * {total_bytes}ull + (u64)i * 16ull;
  u32x4 v;
  __builtin_memcpy(&v, snap_hist + src_off, 16);
  __builtin_memcpy(hist + (u64)i * 16ull, &v, 16);
}}
"""


def ple_conv_prefill_src(
  T: int,
  kernel_name: Optional[str] = None,
  has_n_valid: bool = False,
) -> str:
  assert T >= 1
  wgs_per_tok = PLE_HC_DIM // 256  # 40
  kname = kernel_name or (f"ple_conv_prefill_t{T}" + ("_nv" if has_n_valid else ""))
  nv_arg = ",\n    const i32* __restrict__ n_valid_dev" if has_n_valid else ""
  nv_decl = "const u32 nv = (u32)n_valid_dev[0];" if has_n_valid else f"const u32 nv = {T}u;"
  return _PLE_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ out,
    float* __restrict__ hist_out,
    const float* __restrict__ hist_in,
    const float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ normalized,
    const u16* __restrict__ conv1d_f16{nv_arg}) {{
  const u32 wgid = wg_id();
  const u32 t    = wgid / {wgs_per_tok}u;
  const u32 blk  = wgid % {wgs_per_tok}u;
  {nv_decl}
  if (t >= nv) return;
  const u32 ch   = blk * 256u + tid();
  const u64 hb   = (u64)ch * {PLE_HIST_ROWS}ull;

  // Tap positions in [hist_in (0..8) | normalized (9..9+T-1)]:
  //   k=0: t - 9  (or hist_in[t]     if t < 9)
  //   k=1: t - 6  (or hist_in[t + 3] if t < 6)
  //   k=2: t - 3  (or hist_in[t + 6] if t < 3)
  //   k=3: t
  const float x0 = (t >= 9u) ? normalized[(u64)(t - 9u) * {PLE_HC_DIM}ull + ch] : hist_in[hb + t];
  const float x1 = (t >= 6u) ? normalized[(u64)(t - 6u) * {PLE_HC_DIM}ull + ch] : hist_in[hb + t + 3u];
  const float x2 = (t >= 3u) ? normalized[(u64)(t - 3u) * {PLE_HC_DIM}ull + ch] : hist_in[hb + t + 6u];
  const float x3 = normalized[(u64)t * {PLE_HC_DIM}ull + ch];

  const u8* wp = (const u8*)(conv1d_f16 + (u64)ch * 4ull);
  const float w0 = f16_to_f32(ld_u16(wp + 0u));
  const float w1 = f16_to_f32(ld_u16(wp + 2u));
  const float w2 = f16_to_f32(ld_u16(wp + 4u));
  const float w3 = f16_to_f32(ld_u16(wp + 6u));
  const float conv_raw = __builtin_fmaf(w0, x0, __builtin_fmaf(w1, x1, __builtin_fmaf(w2, x2, w3 * x3)));

  const u64 off = (u64)t * {PLE_HC_DIM}ull + ch;
  out[off] = hidden[off] + gated[off] + ple_silu(conv_raw);

  // Final valid token emits updated 9-row history race-free
  if (t + 1u == nv) {{
    #pragma unroll
    for (u32 r = 0u; r < {PLE_HIST_ROWS}u; ++r) {{
      // History slot r holds position (nv - 9 + r) in the combined stream
      const i32 src_t = (i32)nv - {PLE_HIST_ROWS} + (i32)r;
      hist_out[hb + r] = (src_t >= 0) ? normalized[(u64)src_t * {PLE_HC_DIM}ull + ch]
                                      : hist_in[hb + (u32)(src_t + {PLE_HIST_ROWS})];
    }}
  }}
}}
"""


# ---------------------------------------------------------------------------
# TinyGrad Tensor.custom_kernel Wrappers
# ---------------------------------------------------------------------------

def ple_iq4nl_dequant(raw_iq4nl: Tensor) -> Tensor:
  """Dequantize raw KFD USERPTR IQ4_NL rows [T, 16, 90] (u8) -> [T, 2560] (f32)."""
  T = int(raw_iq4nl.shape[0])
  dev, arch = raw_iq4nl.device, get_device_arch(raw_iq4nl.device)
  kname = f"ple_iq4nl_dequant_t{T}"
  src = ple_iq4nl_dequant_src(T, kernel_name=kname)
  out = Tensor.empty(T * PLE_N_EMBD, dtype=dtypes.float32, device=dev)
  n_wg = (T * PLE_N_EMBD + 255) // 256
  return out.custom_kernel(
    raw_iq4nl.reshape(-1),
    fxn=make_program_fxn(kname, src, n_wg, 256, Estimates(ops=T * PLE_N_EMBD * 2, mem=T * (PLE_TOKEN_BYTES_IQ4NL + PLE_N_EMBD * 4)), arch=arch),
  )[0].reshape(T, PLE_N_EMBD)


def ple_iq4nl_dequant_and_proj(
  raw_iq4nl: Tensor,
  w_key_bf16: Tensor,
  w_val_bf16: Tensor,
) -> Tuple[Tensor, Tensor]:
  """Fused USERPTR IQ4_NL dequant + BF16 ple_key [10240, 2560] & ple_value [2560, 2560] projections (decode T=1..16)."""
  T = int(raw_iq4nl.shape[0])
  dev, arch = raw_iq4nl.device, get_device_arch(raw_iq4nl.device)
  kname = f"ple_iq4nl_dequant_and_proj_t{T}"
  src = ple_iq4nl_dequant_and_proj_src(T, kernel_name=kname)
  proj_key = Tensor.empty(T * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  proj_val = Tensor.empty(T * PLE_N_EMBD, dtype=dtypes.float32, device=dev)
  n_wg = T * ((PLE_HC_DIM + PLE_N_EMBD) // 8)
  est = Estimates(ops=T * (PLE_HC_DIM + PLE_N_EMBD) * PLE_N_EMBD * 2, mem=(PLE_HC_DIM + PLE_N_EMBD) * PLE_N_EMBD * 2)
  outs = proj_key.custom_kernel(
    proj_val, raw_iq4nl.reshape(-1), w_key_bf16.reshape(-1), w_val_bf16.reshape(-1),
    fxn=make_program_fxn(kname, src, n_wg, 256, est, arch=arch),
  )
  return outs[0].reshape(T, PLE_HC_DIM), outs[1].reshape(T, PLE_N_EMBD)


def ple_iq4nl_dequant_and_forward(
  hidden: Tensor,
  hist: Tensor,
  w_norm_key: Tensor,
  w_norm_query: Tensor,
  w_norm_conv: Tensor,
  conv1d_f16: Tensor,
  *,
  raw_iq4nl: Optional[Tensor] = None,
  w_key_bf16: Optional[Tensor] = None,
  w_val_bf16: Optional[Tensor] = None,
  proj_key: Optional[Tensor] = None,
  proj_value: Optional[Tensor] = None,
  eps: float = PLE_RMS_EPS,
  is_prefill: bool = False,
  emit_snap: bool = True,
  n_valid_dev: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
  """End-to-end Layer-1 PLE GPU forward supporting BOTH raw USERPTR IQ4_NL (decode) and pre-projected (prefill).

  Returns (out [T, 10240], hist_new [10240, 9], snap_hist [max(1, T-1), 10240, 9] or None).
  """
  if proj_key is None or proj_value is None:
    if raw_iq4nl is None or w_key_bf16 is None or w_val_bf16 is None:
      raise ValueError("Provide either (proj_key, proj_value) or (raw_iq4nl, w_key_bf16, w_val_bf16)")
    proj_key, proj_value = ple_iq4nl_dequant_and_proj(raw_iq4nl, w_key_bf16, w_val_bf16)

  T = int(hidden.shape[0])
  dev, arch = hidden.device, get_device_arch(hidden.device)
  kname_ng = f"ple_iq4nl_dequant_and_forward_t{T}"
  src_ng = ple_iq4nl_dequant_and_forward_src(T, eps=eps, kernel_name=kname_ng)
  gated = Tensor.empty(T * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  normalized = Tensor.empty(T * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  est_ng = Estimates(ops=T * PLE_HC_DIM * 14, mem=T * PLE_HC_DIM * 16)
  ng_outs = gated.custom_kernel(
    normalized,
    proj_key.reshape(-1), proj_value.reshape(-1), hidden.reshape(-1),
    w_norm_key.reshape(-1), w_norm_query.reshape(-1), w_norm_conv.reshape(-1),
    fxn=make_program_fxn(kname_ng, src_ng, T * PLE_HC, 256, est_ng, arch=arch),
  )

  out = Tensor.empty(T * PLE_HC_DIM, dtype=dtypes.float32, device=dev)
  if is_prefill:
    has_nv = n_valid_dev is not None
    kname_c = f"ple_conv_prefill_t{T}" + ("_nv" if has_nv else "")
    src_c = ple_conv_prefill_src(T, kernel_name=kname_c, has_n_valid=has_nv)
    hist_out = Tensor.empty(PLE_HC_DIM * PLE_HIST_ROWS, dtype=dtypes.float32, device=dev)
    est_c = Estimates(ops=T * PLE_HC_DIM * 12, mem=T * PLE_HC_DIM * 16 + PLE_HC_DIM * PLE_HIST_ROWS * 8)
    extra = (n_valid_dev.reshape(-1),) if has_nv else ()
    c_outs = out.custom_kernel(
      hist_out, hist.reshape(-1), hidden.reshape(-1), ng_outs[0], ng_outs[1], conv1d_f16.reshape(-1),
      *extra,
      fxn=make_program_fxn(kname_c, src_c, T * (PLE_HC_DIM // 256), 256, est_c, arch=arch),
    )
    return c_outs[0].reshape(T, PLE_HC_DIM), c_outs[1].reshape(PLE_HC_DIM, PLE_HIST_ROWS), None

  kname_c = f"ple_conv_snap_forward_t{T}" + ("_snap" if emit_snap else "")
  src_c = ple_conv_snap_forward_src(T, emit_snap=emit_snap, kernel_name=kname_c)
  est_c = Estimates(ops=T * PLE_HC_DIM * 12, mem=T * PLE_HC_DIM * 16 + PLE_HC_DIM * PLE_HIST_ROWS * 8)
  prog_c = make_program_fxn(kname_c, src_c, PLE_HC_DIM // 256, 256, est_c, arch=arch)
  if emit_snap:
    snap_rows = max(1, T - 1)
    snap_hist = Tensor.empty(snap_rows * PLE_HC_DIM * PLE_HIST_ROWS, dtype=dtypes.float32, device=dev)
    c_outs = out.custom_kernel(
      hist.reshape(-1), snap_hist, hidden.reshape(-1), ng_outs[0], ng_outs[1], conv1d_f16.reshape(-1),
      fxn=prog_c,
    )
    return (
      c_outs[0].reshape(T, PLE_HC_DIM),
      c_outs[1].reshape(PLE_HC_DIM, PLE_HIST_ROWS),
      c_outs[2].reshape(snap_rows, PLE_HC_DIM, PLE_HIST_ROWS),
    )
  c_outs = out.custom_kernel(
    hist.reshape(-1), hidden.reshape(-1), ng_outs[0], ng_outs[1], conv1d_f16.reshape(-1),
    fxn=prog_c,
  )
  return c_outs[0].reshape(T, PLE_HC_DIM), c_outs[1].reshape(PLE_HC_DIM, PLE_HIST_ROWS), None


def ple_conv_snap_rollback(hist: Tensor, snap_hist: Tensor, accept_idx: Tensor) -> Tensor:
  """Instant vectorized rollback of PLE 9-row conv history [10240, 9] from snap_hist[accept_idx]."""
  total_bytes = PLE_HC_DIM * PLE_HIST_ROWS * 4
  n_vec16 = total_bytes // 16
  n_wg = (n_vec16 + 255) // 256
  dev, arch = hist.device, get_device_arch(hist.device)
  kname = "ple_conv_snap_rollback_kernel"
  src = ple_conv_snap_rollback_src(kernel_name=kname)
  prog = make_program_fxn(kname, src, n_wg, 256, Estimates(ops=0, mem=2 * total_bytes), arch=arch)
  out = hist.reshape(-1).custom_kernel(
    snap_hist.reshape(-1), accept_idx.reshape(-1),
    fxn=prog,
  )[0]
  return out.reshape(PLE_HC_DIM, PLE_HIST_ROWS)


# ---------------------------------------------------------------------------
# CPU Mathematical Reference Functions (exact parity & conv rollback tests)
# ---------------------------------------------------------------------------

def ple_iq4nl_dequant_ref(raw_iq4nl: np.ndarray) -> np.ndarray:
  """Exact CPU reference for IQ4_NL dequantization of [T, 16, 90] (uint8) -> [T, 2560] (float32)."""
  raw = np.asarray(raw_iq4nl, dtype=np.uint8)
  T = raw.shape[0]
  assert raw.shape == (T, PLE_N_HEADS, PLE_ROW_BYTES_IQ4NL)
  blks = raw.reshape(T, PLE_N_HEADS, 5, 18)
  d = np.ascontiguousarray(blks[:, :, :, :2]).view(np.float16).reshape(T, PLE_N_HEADS, 5, 1).astype(np.float32)
  qs = blks[:, :, :, 2:]
  lo = IQ4_NL_LUT[qs & 0xF].astype(np.float32)
  hi = IQ4_NL_LUT[qs >> 4].astype(np.float32)
  vals = np.concatenate([lo, hi], axis=-1) * d
  return vals.reshape(T, PLE_N_EMBD)


def ple_forward_ref(
  proj_key: np.ndarray,
  proj_value: np.ndarray,
  hidden: np.ndarray,
  hist: np.ndarray,
  w_norm_key: np.ndarray,
  w_norm_query: np.ndarray,
  w_norm_conv: np.ndarray,
  conv1d_f16: np.ndarray,
  *,
  eps: float = PLE_RMS_EPS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Exact CPU reference matching Strata ple.cu + snapshot generation for speculative rollback.

  Args:
    proj_key:     [T, 10240] f32
    proj_value:   [T, 2560] f32
    hidden:       [T, 10240] f32
    hist:         [10240, 9] f32 (row-fastest, oldest=0, newest=8)
    w_norm_*:     [10240] f32
    conv1d_f16:   [10240, 4] f16 (GGML-native: k + 4*ch)

  Returns:
    (out [T, 10240], hist_new [10240, 9], snap_hist [max(1, T-1), 10240, 9], normalized [T, 10240])
  """
  T = hidden.shape[0]
  h_cur = np.asarray(hist, dtype=np.float32).copy()
  snap_hist = np.zeros((max(1, T - 1), PLE_HC_DIM, PLE_HIST_ROWS), dtype=np.float32)
  out = np.zeros((T, PLE_HC_DIM), dtype=np.float32)
  norm_all = np.zeros((T, PLE_HC_DIM), dtype=np.float32)
  kw = np.asarray(conv1d_f16, dtype=np.float16).astype(np.float32).reshape(PLE_HC_DIM, 4)
  inv_sqrt_n = 1.0 / math.sqrt(float(PLE_N_EMBD))

  def _gnorm(x_10240: np.ndarray, w_10240: np.ndarray) -> np.ndarray:
    x4 = x_10240.astype(np.float32).reshape(PLE_HC, PLE_N_EMBD)
    w4 = w_10240.astype(np.float32).reshape(PLE_HC, PLE_N_EMBD)
    sq_f32 = (x4 * x4).astype(np.float32)
    mean = np.sum(sq_f32.astype(np.float64), axis=-1, keepdims=True) / float(PLE_N_EMBD)
    scale = (1.0 / np.sqrt(mean.astype(np.float32) + np.float32(eps))).astype(np.float32)
    return (x4 * scale * w4).reshape(PLE_HC_DIM)

  for t in range(T):
    kn = _gnorm(proj_key[t], w_norm_key).reshape(PLE_HC, PLE_N_EMBD)
    qn = _gnorm(hidden[t], w_norm_query).reshape(PLE_HC, PLE_N_EMBD)
    prod_f32 = (kn * qn).astype(np.float32)
    s = np.sum(prod_f32.astype(np.float64), axis=-1).astype(np.float32) * np.float32(inv_sqrt_n)
    mag = np.sqrt(np.maximum(np.abs(s), np.float32(1e-6)))
    sgn = np.sign(s).astype(np.float32)
    gate = (1.0 / (1.0 + np.exp(-(sgn * mag).astype(np.float64)))).astype(np.float32)
    gated = (proj_value[t].astype(np.float32)[None, :] * gate[:, None]).reshape(PLE_HC_DIM)
    normalized = _gnorm(gated, w_norm_conv)
    norm_all[t] = normalized

    conv_raw = (
      kw[:, 0] * h_cur[:, 0]
      + kw[:, 1] * h_cur[:, 3]
      + kw[:, 2] * h_cur[:, 6]
      + kw[:, 3] * normalized
    )
    conv_act = (conv_raw / (1.0 + np.exp(-conv_raw.astype(np.float64)))).astype(np.float32)
    out[t] = hidden[t].astype(np.float32) + gated + conv_act

    h_cur[:, :-1] = h_cur[:, 1:]
    h_cur[:, -1] = normalized
    if t + 1 < T:
      snap_hist[t] = h_cur

  return out, h_cur, snap_hist, norm_all


def list_ple_kernels_for_audit() -> List[Tuple[str, str]]:
  """Returns (kernel_name, HIP_source) pairs covering all PLE kernels for offline gfx1100 auditing."""
  return [
    ("ple_iq4nl_dequant_t64",                   ple_iq4nl_dequant_src(64)),
    ("ple_iq4nl_dequant_and_proj_t1",           ple_iq4nl_dequant_and_proj_src(1)),
    ("ple_iq4nl_dequant_and_proj_t8",           ple_iq4nl_dequant_and_proj_src(8)),
    ("ple_iq4nl_dequant_and_forward_t1",        ple_iq4nl_dequant_and_forward_src(1)),
    ("ple_iq4nl_dequant_and_forward_t8",        ple_iq4nl_dequant_and_forward_src(8)),
    ("ple_conv_snap_forward_t1",                ple_conv_snap_forward_src(1, emit_snap=False)),
    ("ple_conv_snap_forward_t8_snap",           ple_conv_snap_forward_src(8, emit_snap=True)),
    ("ple_conv_snap_rollback_kernel",           ple_conv_snap_rollback_src()),
    ("ple_conv_prefill_t64",                    ple_conv_prefill_src(64)),
  ]

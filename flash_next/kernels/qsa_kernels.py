"""RDNA3 (gfx1100) Custom HIP->LLVM-IR Kernel Suite for Qwen3.8-Flash-Next QSA + Unified Paged KV.

Supports both 2-GPU TP sharding (n_head=12, n_head_kv=1, G=12) and single-GPU (n_head=24, n_head_kv=2, G=12),
head_dim=256, n_rot=64 (YaRN 4x, mscale=1.138629), indexer (idx_q_heads=4, idx_key_dim=128, idx_block=4, top_k=2048),
and the Unified 64-Token Paged KV Pool supporting BOTH:
  - k8v4  (408 B/cell = 26,112 B/page per KV head): INT8 K + FP16 scale/64 + FWHT-256 Q4_0 V
  - t3tcq (224 B/cell = 14,336 B/page per KV head): 3-bit Viterbi Trellis K + V (adapted from turboqwen T3-TCQ)

Kernels:
  1. qsa_prep_and_append_k8v4_kernel       -- Fused Q+Gate split + Q/K RMSNorm + YaRN partial RoPE + paged k8v4 append
  2. qsa_prep_and_append_t3tcq_kernel      -- Fused Q+Gate split + Q/K RMSNorm + YaRN partial RoPE + paged T3-TCQ append
  3. qsa_indexer_append_bf16_kernel        -- Indexer tail/dead + 4-cell mean/norm + first-cell RoPE -> BF16 pooled keys
  4. qsa_indexer_q_prep_bf16_kernel        -- Indexer Q float64 RMSNorm + YaRN partial RoPE -> BF16
  5. qsa_indexer_bf16_wmma_pass1_kernel    -- 1x BF16 WMMA (14.3 KB LDS = 3x occ) tiled block-score + online top-512 filter
  6. qsa_indexer_bf16_wmma_topk_pass2_kernel -- Exact Pass-2 merge to top-512 blocks -> sorted 2048 causal cell IDs
  7. qsa_paged_prefill_wmma_k8v4_kernel    -- 4-wave D-split FP16 WMMA paged sparse prefill (k8v4) + FWHT + sigmoid(gate)
  8. qsa_paged_prefill_wmma_t3tcq_kernel   -- 4-wave D-split FP16 WMMA paged sparse prefill (T3-TCQ) + unrot + sigmoid(gate)
  9. qsa_paged_decode_splitk_k8v4_kernel   -- Split-K paged sparse decode (k8v4, 12x KV head reuse)
 10. qsa_paged_decode_splitk_t3tcq_kernel  -- Split-K paged sparse decode (T3-TCQ, 12x KV head reuse)
 11. qsa_decode_splitk_merge_kernel        -- Log-sum-exp Split-K merge + inverse FWHT/sign + fused sigmoid(gate)
"""
from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Sequence, Tuple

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

# Import exact 512-entry TurboQuant T3-TCQ codebooks from turboqwen/tinygrad
from tinygrad.llm.tcq_codebooks import TCQ3_CB_K, TCQ3_CB_V


# ---------------------------------------------------------------------------
# Unified 64-Token Paged KV Geometry & Layout Constants
# ---------------------------------------------------------------------------

PAGE_TOKENS = 64
HEAD_DIM = 256
N_ROT = 64
IDX_Q_HEADS = 4
IDX_KEY_DIM = 128
IDX_BLOCK = 4
IDX_TOP_K_BLOCKS = 512
IDX_TOP_K_CELLS = 2048

# k8v4 planar-within-page layout (per KV head, 16-byte aligned planes):
#   offset 0:     k_q[64][256]  int8   = 16,384 B
#   offset 16384: k_s[64][4]    f16    =    512 B
#   offset 16896: v_q4[64][144] u8     =  9,216 B  (8 x 18B Q4_0 blocks, FWHT-256 rotated)
#   Total = 26,112 B/page = EXACTLY 408 B/cell!
K8V4_CELL_BYTES = 408
K8V4_PAGE_BYTES = PAGE_TOKENS * K8V4_CELL_BYTES  # 26112
K8V4_OFF_KQ = 0
K8V4_OFF_KS = 64 * 256                           # 16384
K8V4_OFF_VQ4 = K8V4_OFF_KS + 64 * 4 * 2          # 16896

# T3-TCQ planar-within-page layout (per KV head, 4/16-byte aligned planes):
#   offset 0:     k_tcq[64][104] u8    =  6,656 B  (2 x [49B packed 3-bit + 3B zero pad])
#   offset 6656:  v_tcq[64][104] u8    =  6,656 B  (2 x [49B packed 3-bit + 3B zero pad])
#   offset 13312: norms[64][4]   f32   =  1,024 B  (k0_norm, k1_norm, v0_norm, v1_norm)
#   Total = 14,336 B/page = EXACTLY 224 B/cell!
T3TCQ_CELL_BYTES = 224
T3TCQ_PAGE_BYTES = PAGE_TOKENS * T3TCQ_CELL_BYTES  # 14336
T3TCQ_OFF_K = 0
T3TCQ_OFF_V = 64 * 104                             # 6656
T3TCQ_OFF_S = 2 * 64 * 104                         # 13312
T3TCQ_GRP_STRIDE = 52                              # 49 B payload + 3 B zero pad

KV_SEED_ROT = 0x5A5A5A5A
TCQ_ALPHA_K_DEFAULT = 1.0
TCQ_ALPHA_V_DEFAULT = 1.04

_TCQ_CB_CACHE: Dict[str, Tuple[Tensor, Tensor]] = {}


def get_tcq_codebook_tensors(device: str) -> Tuple[Tensor, Tensor]:
  """Cached per-device T3-TCQ codebook tensors (512 f32 each) for zero-.rodata-reloc kernel launch."""
  if device not in _TCQ_CB_CACHE:
    cbk = Tensor(np.asarray(TCQ3_CB_K, dtype=np.float32), device=device).realize()
    cbv = Tensor(np.asarray(TCQ3_CB_V, dtype=np.float32), device=device).realize()
    _TCQ_CB_CACHE[device] = (cbk, cbv)
  return _TCQ_CB_CACHE[device]


# ---------------------------------------------------------------------------
# Shared QSA Device Helpers (0 libcalls, 0 spills, .rodata KD at offset 0)
# ---------------------------------------------------------------------------

QSA_EXTRA_DEV = r"""
DEV float qsa_expf(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
DEV float qsa_sigmoid(float x) { return 1.0f / (1.0f + qsa_expf(-x)); }
DEV float qsa_sqrtf(float x) { return __builtin_amdgcn_sqrtf(x); }
DEV float qsa_rsqrtf(float x) { return __builtin_amdgcn_rsqf(x); }
DEV double qsa_rsqrt_f64(double x) {
  double y = __builtin_amdgcn_rsq(x);
  y = y * (1.5 - 0.5 * x * y * y);
  y = y * (1.5 - 0.5 * x * y * y);
  return y;
}

// Deterministic pseudo-random sign hash (matches turboqwen/tinygrad T3-TCQ)
DEV bool kv_sgn(u32 i, u32 seed) { return (__builtin_popcount((i ^ seed) * 0x9E3779B1u) & 1u) != 0u; }

// Monotone IEEE-754 f32 -> u32 order key (+0.0 == -0.0, NaN -> 0 lowest), exact match to Strata qsa.cu
DEV u32 order_key_f32(float s) {
  const float v = s + 0.0f;
  if (!(v == v)) return 0u;
  const u32 b = __builtin_bit_cast(u32, v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// In-place normalized FWHT-256 over a single 256-float vector in LDS using WG threads (WG >= 128)
template <u32 WG_SZ>
DEV void fwht256_lds(float* v, u32 t) {
  #pragma nounroll
  for (u32 h = 1u; h < 256u; h <<= 1u) {
    BAR();
    for (u32 i = t; i < 128u; i += WG_SZ) {
      const u32 a = ((i & ~(h - 1u)) << 1u) | (i & (h - 1u));
      const u32 b = a + h;
      const float x = v[a], y = v[b];
      v[a] = x + y;
      v[b] = x - y;
    }
  }
  BAR();
  for (u32 i = t; i < 256u; i += WG_SZ) v[i] *= 0.0625f;
  BAR();
}

// T3-TCQ single-element 9-bit trellis state unpack from 52-byte aligned group slot (49B + 3B zero pad)
DEV u32 tcq_unpack_state(const u8* grp_ptr, u32 idx128) {
  const u32 bit_off  = 3u * idx128;
  const u32 byte_off = bit_off >> 3;
  const u32 aligned  = byte_off & ~3u;
  const u32 b_in_w   = ((byte_off & 3u) << 3) + (bit_off & 7u);
  const u32 w0 = ld_u32(grp_ptr + aligned);
  if (b_in_w <= 23u) return (w0 >> b_in_w) & 0x1ffu;
  const u32 w1 = ld_u32(grp_ptr + aligned + 4u);
  return ((w0 >> b_in_w) | (w1 << (32u - b_in_w))) & 0x1ffu;
}

// T3-TCQ 4-group parallel 128-step Viterbi encoder (256 threads: 64 threads = 2 waves per group k0,k1,v0,v1)
// Writes 49 packed bytes + 3 zero pad bytes into each 52-byte group slot, and 4 corrected FP32 norms.
DEV void tcq_encode_4groups_paged(
    const float* knew, const float* vnew,
    u8* kq_dst, u8* vq_dst, float* norms_dst,
    const float* cbk, const float* cbv,
    float alpha_k, float alpha_v,
    float* cost_all, float* cost_b_all, u8* bt_all, u8* out_all, float* red, u32 t) {
  const u32 grp = t >> 6;        // 0..3 (k0, k1, v0, v1)
  const u32 lt  = t & 63u;       // 0..63
  const u32 w   = t >> 5;        // 0..7
  const u32 lane = lane_id();
  const float* src  = (grp == 0u) ? knew : (grp == 1u) ? (knew + 128) : (grp == 2u) ? vnew : (vnew + 128);
  const float* cb   = (grp < 2u) ? cbk : cbv;
  const float alpha = (grp < 2u) ? alpha_k : alpha_v;
  u8* dst_qs        = (grp == 0u) ? kq_dst : (grp == 1u) ? (kq_dst + __T3TCQ_GRP_STRIDE__u)
                    : (grp == 2u) ? vq_dst : (vq_dst + __T3TCQ_GRP_STRIDE__u);
  float* cost   = cost_all   + grp * 512u;
  float* cost_b = cost_b_all + grp * 512u;
  u8* bt        = bt_all     + grp * 4096u;
  u8* outputs   = out_all    + grp * 128u;

  // 1. Group L2 norm
  const float x0 = src[lt], x1 = src[lt + 64u];
  const float ss = wave_sum(x0 * x0 + x1 * x1);
  if (lane == 0u) red[w] = ss;
  BAR();
  const float norm = qsa_sqrtf(red[grp * 2u] + red[grp * 2u + 1u]);
  const float inv_norm = (norm > 1e-10f) ? (1.0f / norm) : 0.0f;

  // 2. Initialize Viterbi path costs
  #pragma unroll
  for (u32 i = 0u; i < 8u; ++i) cost[lt + i * 64u] = 1e30f;
  if (lt == 0u) cost[0] = 0.0f;
  BAR();

  // 3. 128-step Viterbi across all 4 groups simultaneously
  #pragma nounroll
  for (u32 step = 0u; step < 128u; ++step) {
    float* cost_rd = (step & 1u) ? cost_b : cost;
    float* cost_wr = (step & 1u) ? cost   : cost_b;
    const float xt = src[step] * inv_norm;
    const u32 base_prev = lt << 3;
    float best = cost_rd[base_prev];
    u32 best_p = 0u;
    #pragma unroll
    for (u32 p = 1u; p < 8u; ++p) {
      const float c = cost_rd[base_prev | p];
      if (c < best) { best = c; best_p = p; }
    }
    const u32 bidx = (step >> 1) * 64u + lt;
    if ((step & 1u) == 0u) bt[bidx] = (u8)best_p;
    else bt[bidx] = (u8)(bt[bidx] | (best_p << 4));
    #pragma unroll
    for (u32 sym = 0u; sym < 8u; ++sym) {
      const u32 state = (sym << 6) | lt;
      const float diff = xt - cb[state];
      cost_wr[state] = best + diff * diff;
    }
    BAR();
  }

  // 4. Argmin over 512 terminal states (step=127 is odd -> final Viterbi costs live in `cost`, not `cost_b`!)
  float my_min_c = 1e30f;
  i32 my_best_s = 0;
  #pragma unroll
  for (u32 i = 0u; i < 8u; ++i) {
    const i32 s = (i32)(lt + i * 64u);
    const float c = cost[s];
    if (c < my_min_c) { my_min_c = c; my_best_s = s; }
  }
  #pragma unroll
  for (u32 off = 16u; off > 0u; off >>= 1u) {
    const float oc = shfl_xor_f32(my_min_c, off);
    const i32   os = shfl_xor_i32(my_best_s, off);
    if (oc < my_min_c) { my_min_c = oc; my_best_s = os; }
  }
  if (lane == 0u) {
    red[w] = my_min_c;
    ((i32*)cost_b)[w & 1u] = my_best_s;
  }
  BAR();

  // 5. Backtrack on lt == 0 for each of the 4 groups in parallel
  if (lt == 0u) {
    const float c0 = red[grp * 2u], c1 = red[grp * 2u + 1u];
    i32 state = (c0 <= c1) ? ((i32*)cost_b)[0] : ((i32*)cost_b)[1];
    #pragma nounroll
    for (i32 step = 127; step >= 0; --step) {
      outputs[step] = (u8)(state >> 6);
      const u8 packed_p = bt[(step >> 1) * 64 + (state & 0x3F)];
      const i32 p = (step & 1) ? (packed_p >> 4) : (packed_p & 0xF);
      state = ((state & 0x3F) << 3) | p;
    }
  }
  BAR();

  // 6. Reconstructed norm correction + 3-bit packing (49 payload bytes + 3 zero pad bytes)
  float ss_rec = 0.0f;
  #pragma unroll
  for (u32 h = 0u; h < 2u; ++h) {
    const u32 idx = lt + h * 64u;
    u32 state;
    if (idx == 0u)      state = (u32)outputs[0] << 6;
    else if (idx == 1u) state = ((u32)outputs[0] << 3) | ((u32)outputs[1] << 6);
    else                state = ((u32)outputs[idx - 2u] & 7u) | (((u32)outputs[idx - 1u] & 7u) << 3) | (((u32)outputs[idx] & 7u) << 6);
    const float r = cb[state];
    ss_rec += r * r;
  }
  const float wr = wave_sum(ss_rec);
  if (lane == 0u) red[w] = wr;
  BAR();
  const float recon_norm = qsa_sqrtf(red[grp * 2u] + red[grp * 2u + 1u]);
  const float corrected_norm = ((recon_norm > 1e-10f) ? (norm / recon_norm) : norm) * alpha;
  if (lt == 0u) norms_dst[grp] = corrected_norm;
  if (lt < 49u) {
    u32 packed = 0u;
    #pragma unroll
    for (u32 bit = 0u; bit < 8u; ++bit) {
      const u32 pos = lt * 8u + bit;
      u32 v = 0u;
      if (pos >= 6u) {
        const u32 sym_bit = pos - 6u;
        const u32 sym_idx = sym_bit / 3u;
        if (sym_idx < 128u) v = ((u32)outputs[sym_idx] >> (sym_bit % 3u)) & 1u;
      }
      packed |= (v << bit);
    }
    dst_qs[lt] = (u8)packed;
  } else if (lt < __T3TCQ_GRP_STRIDE__u) {
    dst_qs[lt] = (u8)0;
  }
  BAR();
}
""".replace("__T3TCQ_GRP_STRIDE__", str(T3TCQ_GRP_STRIDE))

_QSA_HEADER = RDNA3_PRELUDE + QSA_EXTRA_DEV


# ---------------------------------------------------------------------------
# 1. Fused Q+Gate Split + Per-Head RMSNorm + YaRN Partial RoPE + Paged KV Append
#    (k8v4 and T3-TCQ variants)
# ---------------------------------------------------------------------------

def qsa_prep_and_append_k8v4_src(
  T: int,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and T >= 1
  TOTAL_H = n_head + n_head_kv
  kname = kernel_name or f"qsa_prep_and_append_k8v4_t{T}_h{n_head}_kv{n_head_kv}"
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
  __attribute__((shared)) double smem_d[256];
  __attribute__((shared)) float  buf_s[256];
  __attribute__((shared)) float  grp_max[8];

  const u32 idx = wg_id();
  const u32 t   = idx / {TOTAL_H}u;
  const u32 hi  = idx % {TOTAL_H}u;
  if (t >= {T}u) return;
  const u32 d    = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  const i32 pos  = positions[t];
  const u64 rope_off = (u64)pos * 32ull;

  if (hi < {n_head}u) {{
    // Q head: split q_full[t, h, 0..1, 256] -> RMSNorm + YaRN NEOX partial RoPE on Q, copy gate
    const u64 qf_base = ((u64)t * {n_head}ull + (u64)hi) * 512ull;
    const u64 qo_base = ((u64)t * {n_head}ull + (u64)hi) * 256ull;
    const float qv = q_full[qf_base + d];
    gate_out[qo_base + d] = q_full[qf_base + 256u + d];

    smem_d[d] = (double)qv * (double)qv;
    BAR();
    if (d < 128u) smem_d[d] += smem_d[d + 128u]; BAR();
    if (d < 64u)  smem_d[d] += smem_d[d + 64u];  BAR();
    if (d < 32u)  smem_d[d] += smem_d[d + 32u];  BAR();
    if (d < 16u)  smem_d[d] += smem_d[d + 16u];  BAR();
    if (d < 8u)   smem_d[d] += smem_d[d + 8u];   BAR();
    if (d < 4u)   smem_d[d] += smem_d[d + 4u];   BAR();
    if (d < 2u)   smem_d[d] += smem_d[d + 2u];   BAR();
    if (d == 0u)  smem_d[0] = qsa_rsqrt_f64((smem_d[0] + smem_d[1]) * (1.0 / 256.0) + {eps!r});
    BAR();
    buf_s[d] = qv * (float)smem_d[0] * w_q_norm[d];
    BAR();
    float out_v = buf_s[d];
    if (d < 32u) {{
      const float a = buf_s[d], b = buf_s[d + 32u];
      const float c = cos_tab[rope_off + d], s = sin_tab[rope_off + d];
      out_v = a * c - b * s;
    }} else if (d < 64u) {{
      const u32 p = d - 32u;
      const float a = buf_s[p], b = buf_s[d];
      const float c = cos_tab[rope_off + p], s = sin_tab[rope_off + p];
      out_v = a * s + b * c;
    }}
    q_out[qo_base + d] = out_v;
    return;
  }}

  // KV head: K norm+RoPE -> INT8/64, V -> FWHT-256 -> Q4_0/32 -> unified 64-token paged pool
  const u32 kvh = hi - {n_head}u;
  const i32 seq_id = seq_ids[t];
  const i32 page_id = page_table[(u64)seq_id * {max_pages}ull + (u64)(pos >> 6)];
  if (page_id < 0) return;
  const u32 slot = (u32)(pos & 63);
  u8* page_ptr = kv_pool + ((u64)page_id * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;

  const u64 kv_in_off = ((u64)t * {n_head_kv}ull + (u64)kvh) * 256ull;
  const float kv = k_in[kv_in_off + d];
  smem_d[d] = (double)kv * (double)kv;
  BAR();
  if (d < 128u) smem_d[d] += smem_d[d + 128u]; BAR();
  if (d < 64u)  smem_d[d] += smem_d[d + 64u];  BAR();
  if (d < 32u)  smem_d[d] += smem_d[d + 32u];  BAR();
  if (d < 16u)  smem_d[d] += smem_d[d + 16u];  BAR();
  if (d < 8u)   smem_d[d] += smem_d[d + 8u];   BAR();
  if (d < 4u)   smem_d[d] += smem_d[d + 4u];   BAR();
  if (d < 2u)   smem_d[d] += smem_d[d + 2u];   BAR();
  if (d == 0u)  smem_d[0] = qsa_rsqrt_f64((smem_d[0] + smem_d[1]) * (1.0 / 256.0) + {eps!r});
  BAR();
  buf_s[d] = kv * (float)smem_d[0] * w_k_norm[d];
  BAR();

  float k_rot = buf_s[d];
  if (d < 32u) {{
    const float a = buf_s[d], b = buf_s[d + 32u];
    const float c = cos_tab[rope_off + d], s = sin_tab[rope_off + d];
    k_rot = a * c - b * s;
  }} else if (d < 64u) {{
    const u32 p = d - 32u;
    const float a = buf_s[p], b = buf_s[d];
    const float c = cos_tab[rope_off + p], s = sin_tab[rope_off + p];
    k_rot = a * s + b * c;
  }}

  // Quantize K to INT8 with per-64 FP16 scale (2 waves per 64-elem group)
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

  // V -> normalized FWHT-256 -> Q4_0 (8 blocks of 32: 18 B/block = 144 B/cell)
  BAR();
  buf_s[d] = v_in[kv_in_off + d];
  fwht256_lds<256u>(buf_s, d);
  const float vr = buf_s[d];
  // 1 wave = 1 Q4_0 block of 32 elements!
  const float vmax = wave_max(__builtin_fabsf(vr));
  // Q4_0 symmetric signed nibbles in [-8..+7] stored as unsigned (q + 8) in [0..15]
  const float vd_f = vmax / 7.0f;
  const f16 vd_f16 = f32_to_f16_clamped(vd_f);
  const float vscale = (float)vd_f16;
  i32 vq = 8;
  if (vscale > 0.0f) {{
    vq = (i32)fast_rintf(vr / vscale) + 8;
    if (vq < 0)  vq = 0;
    if (vq > 15) vq = 15;
  }}
  // Combine low nibble (lane 0..15) with high nibble (lane 16..31) via shfl_xor<16>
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


def qsa_prep_and_append_t3tcq_src(
  T: int,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
  alpha_k: float = TCQ_ALPHA_K_DEFAULT,
  alpha_v: float = TCQ_ALPHA_V_DEFAULT,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and T >= 1
  TOTAL_H = n_head + n_head_kv
  kname = kernel_name or f"qsa_prep_and_append_t3tcq_t{T}_h{n_head}_kv{n_head_kv}"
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
  // Total LDS ~ 38.6 KB <= 64 KB
  __attribute__((shared)) float cbk_s[512];
  __attribute__((shared)) float cbv_s[512];
  __attribute__((shared)) float cost_s[2048];
  __attribute__((shared)) float cost_b_s[2048];
  __attribute__((shared)) u8    bt_s[16384];
  __attribute__((shared)) u8    tcq_out_s[512];
  __attribute__((shared)) float k_s[256];
  __attribute__((shared)) float v_s[256];
  __attribute__((shared)) float red_s[8];

  // Alias double norm buffer inside cost_s (2048 f32 = 8 KB >= 256 f64 = 2 KB)
  double* smem_d = (double*)cost_s;

  const u32 idx = wg_id();
  const u32 t   = idx / {TOTAL_H}u;
  const u32 hi  = idx % {TOTAL_H}u;
  if (t >= {T}u) return;
  const u32 d   = tid();
  const i32 pos = positions[t];
  const u64 rope_off = (u64)pos * 32ull;

  if (hi < {n_head}u) {{
    const u64 qf_base = ((u64)t * {n_head}ull + (u64)hi) * 512ull;
    const u64 qo_base = ((u64)t * {n_head}ull + (u64)hi) * 256ull;
    const float qv = q_full[qf_base + d];
    gate_out[qo_base + d] = q_full[qf_base + 256u + d];

    smem_d[d] = (double)qv * (double)qv;
    BAR();
    if (d < 128u) smem_d[d] += smem_d[d + 128u]; BAR();
    if (d < 64u)  smem_d[d] += smem_d[d + 64u];  BAR();
    if (d < 32u)  smem_d[d] += smem_d[d + 32u];  BAR();
    if (d < 16u)  smem_d[d] += smem_d[d + 16u];  BAR();
    if (d < 8u)   smem_d[d] += smem_d[d + 8u];   BAR();
    if (d < 4u)   smem_d[d] += smem_d[d + 4u];   BAR();
    if (d < 2u)   smem_d[d] += smem_d[d + 2u];   BAR();
    if (d == 0u)  smem_d[0] = qsa_rsqrt_f64((smem_d[0] + smem_d[1]) * (1.0 / 256.0) + {eps!r});
    BAR();
    k_s[d] = qv * (float)smem_d[0] * w_q_norm[d];
    BAR();
    float out_v = k_s[d];
    if (d < 32u) {{
      const float a = k_s[d], b = k_s[d + 32u];
      const float c = cos_tab[rope_off + d], s = sin_tab[rope_off + d];
      out_v = a * c - b * s;
    }} else if (d < 64u) {{
      const u32 p = d - 32u;
      const float a = k_s[p], b = k_s[d];
      const float c = cos_tab[rope_off + p], s = sin_tab[rope_off + p];
      out_v = a * s + b * c;
    }}
    q_out[qo_base + d] = out_v;
    return;
  }}

  const u32 kvh = hi - {n_head}u;
  const i32 seq_id = seq_ids[t];
  const i32 page_id = page_table[(u64)seq_id * {max_pages}ull + (u64)(pos >> 6)];
  if (page_id < 0) return;
  const u32 slot = (u32)(pos & 63);
  u8* page_ptr = kv_pool + ((u64)page_id * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;

  // Stage T3-TCQ codebooks into LDS
  cbk_s[d] = cbk_g[d]; cbk_s[d + 256u] = cbk_g[d + 256u];
  cbv_s[d] = cbv_g[d]; cbv_s[d + 256u] = cbv_g[d + 256u];

  const u64 kv_in_off = ((u64)t * {n_head_kv}ull + (u64)kvh) * 256ull;
  const float kv = k_in[kv_in_off + d];
  smem_d[d] = (double)kv * (double)kv;
  BAR();
  if (d < 128u) smem_d[d] += smem_d[d + 128u]; BAR();
  if (d < 64u)  smem_d[d] += smem_d[d + 64u];  BAR();
  if (d < 32u)  smem_d[d] += smem_d[d + 32u];  BAR();
  if (d < 16u)  smem_d[d] += smem_d[d + 16u];  BAR();
  if (d < 8u)   smem_d[d] += smem_d[d + 8u];   BAR();
  if (d < 4u)   smem_d[d] += smem_d[d + 4u];   BAR();
  if (d < 2u)   smem_d[d] += smem_d[d + 2u];   BAR();
  if (d == 0u)  smem_d[0] = qsa_rsqrt_f64((smem_d[0] + smem_d[1]) * (1.0 / 256.0) + {eps!r});
  BAR();
  k_s[d] = kv * (float)smem_d[0] * w_k_norm[d];
  BAR();

  float k_rot = k_s[d];
  if (d < 32u) {{
    const float a = k_s[d], b = k_s[d + 32u];
    const float c = cos_tab[rope_off + d], s = sin_tab[rope_off + d];
    k_rot = a * c - b * s;
  }} else if (d < 64u) {{
    const u32 p = d - 32u;
    const float a = k_s[p], b = k_s[d];
    const float c = cos_tab[rope_off + p], s = sin_tab[rope_off + p];
    k_rot = a * s + b * c;
  }}
  BAR();

  // Apply T3-TCQ orthogonal rotation R = (FWHT-256 / 16) * diag(kv_sgn) to both K and V
  const bool neg = kv_sgn(d, {KV_SEED_ROT}u);
  k_s[d] = neg ? -k_rot : k_rot;
  v_s[d] = neg ? -v_in[kv_in_off + d] : v_in[kv_in_off + d];
  fwht256_lds<256u>(k_s, d);
  fwht256_lds<256u>(v_s, d);

  u8* kq_dst   = page_ptr + {T3TCQ_OFF_K}u + (u64)slot * 104u;
  u8* vq_dst   = page_ptr + {T3TCQ_OFF_V}u + (u64)slot * 104u;
  float* s_dst = (float*)(page_ptr + {T3TCQ_OFF_S}u) + (u64)slot * 4u;
  tcq_encode_4groups_paged(k_s, v_s, kq_dst, vq_dst, s_dst,
                           cbk_s, cbv_s, {alpha_k!r}f, {alpha_v!r}f,
                           cost_s, cost_b_s, bt_s, tcq_out_s, red_s, d);
}}
"""


# ---------------------------------------------------------------------------
# 2. Indexer Key Pooling (BF16) + Indexer Query Prep (BF16)
#    Exact Strata qsa.cu semantics: block mean in float64, RMSNorm in float64,
#    NEOX YaRN RoPE at block's FIRST cell, spare dead key for incomplete tail!
# ---------------------------------------------------------------------------

def qsa_indexer_append_bf16_src(
  T: int,
  eps: float = 1e-6,
  max_blocks: int = 0,
  kernel_name: Optional[str] = None,
) -> str:
  assert T >= 1
  kname = kernel_name or (f"qsa_indexer_append_bf16_t{T}" if max_blocks == 0 else f"qsa_indexer_append_bf16_t{T}_mb{max_blocks}")
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ idx_pooled_bf16,
    float* __restrict__ idx_tail,
    float* __restrict__ idx_dead,
    const float* __restrict__ idx_raw,
    const float* __restrict__ w_idx_k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions) {{
  __attribute__((shared)) double s_mean[128];
  __attribute__((shared)) double s_red[128];
  __attribute__((shared)) float  s_row[128];

  const u32 d = tid();
  #pragma nounroll
  for (u32 t = 0u; t < {T}u; ++t) {{
    const i32 pos = positions[t];
    const u32 slot = (u32)(pos & 3);
    const float rval = idx_raw[(u64)t * 128ull + d];

    if (slot < 3u) {{
      idx_tail[(u64)slot * 128u + d] = rval;
    }}

    if (pos == 0) {{
      s_red[d] = (double)rval * (double)rval;
      BAR();
      if (d < 64u) s_red[d] += s_red[d + 64u]; BAR();
      if (d < 32u) s_red[d] += s_red[d + 32u]; BAR();
      if (d < 16u) s_red[d] += s_red[d + 16u]; BAR();
      if (d < 8u)  s_red[d] += s_red[d + 8u];  BAR();
      if (d < 4u)  s_red[d] += s_red[d + 4u];  BAR();
      if (d < 2u)  s_red[d] += s_red[d + 2u];  BAR();
      if (d == 0u) s_red[0] = qsa_rsqrt_f64((s_red[0] + s_red[1]) * (1.0 / 128.0) + {eps!r});
      BAR();
      float y = (float)((double)rval * s_red[0] * (double)w_idx_k_norm[d]);
      // Spare dead key rotates at pos=0 (sin=0 -> cos_tab[0, d % 32] carries YaRN mscale!)
      if (d < 64u) y *= cos_tab[d & 31u];
      idx_dead[d] = y;
      idx_pooled_bf16[d] = f32_to_bf16_bits(y);
      BAR();
    }}

    if (slot == 3u) {{
      // Completed 4-cell block b = pos / 4
      const double m = ((double)idx_tail[0u * 128u + d]
                      + (double)idx_tail[1u * 128u + d]
                      + (double)idx_tail[2u * 128u + d]
                      + (double)rval) * 0.25;
      s_mean[d] = m;
      s_red[d]  = m * m;
      BAR();
      if (d < 64u) s_red[d] += s_red[d + 64u]; BAR();
      if (d < 32u) s_red[d] += s_red[d + 32u]; BAR();
      if (d < 16u) s_red[d] += s_red[d + 16u]; BAR();
      if (d < 8u)  s_red[d] += s_red[d + 8u];  BAR();
      if (d < 4u)  s_red[d] += s_red[d + 4u];  BAR();
      if (d < 2u)  s_red[d] += s_red[d + 2u];  BAR();
      if (d == 0u) s_red[0] = qsa_rsqrt_f64((s_red[0] + s_red[1]) * (1.0 / 128.0) + {eps!r});
      BAR();
      s_row[d] = (float)(s_mean[d] * s_red[0] * (double)w_idx_k_norm[d]);
      BAR();
      // Rotate at block's FIRST cell: first_pos = b * 4 = pos - 3
      const u32 b = (u32)(pos >> 2);
      const u64 toff = (u64)(b * 4u) * 32ull;
      float out_v = s_row[d];
      if (d < 32u) {{
        const float a = s_row[d], bv = s_row[d + 32u];
        out_v = a * cos_tab[toff + d] - bv * sin_tab[toff + d];
      }} else if (d < 64u) {{
        const u32 p = d - 32u;
        const float a = s_row[p], bv = s_row[d];
        out_v = a * sin_tab[toff + p] + bv * cos_tab[toff + p];
      }}
      if ({max_blocks}u == 0u || b < {max_blocks}u) {{
        idx_pooled_bf16[(u64)b * 128ull + d] = f32_to_bf16_bits(out_v);
      }}
      if ({max_blocks}u == 0u || (b + 1u) < {max_blocks}u) {{
        idx_pooled_bf16[(u64)(b + 1u) * 128ull + d] = f32_to_bf16_bits(idx_dead[d]);
      }}
      BAR();
    }}
  }}
}}
"""


def qsa_indexer_q_prep_bf16_src(
  T: int,
  eps: float = 1e-6,
  kernel_name: Optional[str] = None,
) -> str:
  assert T >= 1
  kname = kernel_name or f"qsa_indexer_q_prep_bf16_t{T}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ q_idx_bf16,
    const float* __restrict__ q_idx_in,
    const float* __restrict__ w_idx_q_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions) {{
  __attribute__((shared)) double smem_d[128];
  __attribute__((shared)) float  s_row[128];

  const u32 idx = wg_id();
  const u32 t   = idx >> 2;
  const u32 h   = idx & 3u;
  if (t >= {T}u) return;
  const u32 d = tid();
  const u64 off = ((u64)t * 4ull + (u64)h) * 128ull;
  const float x = q_idx_in[off + d];

  smem_d[d] = (double)x * (double)x;
  BAR();
  if (d < 64u) smem_d[d] += smem_d[d + 64u]; BAR();
  if (d < 32u) smem_d[d] += smem_d[d + 32u]; BAR();
  if (d < 16u) smem_d[d] += smem_d[d + 16u]; BAR();
  if (d < 8u)  smem_d[d] += smem_d[d + 8u];  BAR();
  if (d < 4u)  smem_d[d] += smem_d[d + 4u];  BAR();
  if (d < 2u)  smem_d[d] += smem_d[d + 2u];  BAR();
  if (d == 0u) smem_d[0] = qsa_rsqrt_f64((smem_d[0] + smem_d[1]) * (1.0 / 128.0) + {eps!r});
  BAR();
  s_row[d] = x * (float)smem_d[0] * w_idx_q_norm[d];
  BAR();

  const u64 toff = (u64)positions[t] * 32ull;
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


# ---------------------------------------------------------------------------
# 3. Fused 2-Pass BF16 QSA Indexer Block-Score + Online Top-512 Selection
#    Pass 1: 1x BF16 WMMA (v_wmma_f32_16x16x16_bf16), ~14.6 KB LDS = 3x occ!
#            Reads BF16 pooled keys, filters each block-stripe to exact top-512
#            (0 full score matrix written to DRAM!).
#    Pass 2: Exact binary-lifting merge across stripes -> top-512 blocks sorted
#            ascending -> expanded to <= 2048 causal cell IDs.
# ---------------------------------------------------------------------------

def qsa_indexer_bf16_wmma_pass1_src(
  nq: int,
  n_stripes: int,
  stripe_blocks: int = 4096,
  kernel_name: Optional[str] = None,
) -> str:
  assert nq >= 1 and n_stripes >= 1 and stripe_blocks >= 512 and stripe_blocks % 16 == 0
  q_tiles = (nq + 15) // 16
  kname = kernel_name or f"qsa_indexer_bf16_wmma_pass1_nq{nq}_s{n_stripes}_sb{stripe_blocks}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ cand_scores,
    i32* __restrict__ cand_blocks,
    const u16* __restrict__ idx_pooled_bf16,
    const u16* __restrict__ q_idx_bf16,
    const float* __restrict__ idx_dead,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  // ~14.6 KB LDS <= 17 KB -> 3x WG occupancy on RDNA3!
  __attribute__((shared)) i16   Qs[16 * 128];       // 4096 B (1 head at a time)
  __attribute__((shared)) i16   Ks[16 * 128];       // 4096 B (16 pooled blocks)
  __attribute__((shared)) float tile_sc[16 * 16];   // 1024 B (16 queries x 16 blocks)
  __attribute__((shared)) float merge_sc[528];      // 2112 B (512 running + <=16 incoming)
  __attribute__((shared)) i32   merge_id[528];      // 2112 B
  __attribute__((shared)) i32   red_gt[128];        //  512 B
  __attribute__((shared)) i32   red_eq[128];        //  512 B
  __attribute__((shared)) u32   min_key[16];        //   64 B
  __attribute__((shared)) i32   q_pos[16];          //   64 B
  __attribute__((shared)) float dead_score[16];     //   64 B
  __attribute__((shared)) i32   cand_cnt[16];       //   64 B

  const u32 wgid = wg_id();
  const u32 qt   = wgid / {n_stripes}u;
  const u32 st   = wgid % {n_stripes}u;
  if (qt >= {q_tiles}u) return;

  const u32 q0   = qt * 16u;
  const u32 nq_t = ({nq}u - q0) < 16u ? ({nq}u - q0) : 16u;
  const u32 tidx = tid();
  const u32 wave = tidx >> 5;
  const u32 lane = lane_id();
  const u32 l16  = lane & 15u;
  const u32 half = lane >> 4;

  const i32 total_blocks = total_blocks_dev[0];
  const i32 b_start = (i32)(st * {stripe_blocks}u);
  const i32 b_end_raw = b_start + {stripe_blocks};
  const i32 b_end = b_end_raw < total_blocks ? b_end_raw : total_blocks;

  if (tidx < 16u) {{
    q_pos[tidx] = (tidx < nq_t) ? query_positions[q0 + tidx] : -1;
    min_key[tidx] = 0u;
    cand_cnt[tidx] = 0;
    dead_score[tidx] = 0.0f;
  }}
  BAR();

  // Precompute spare-tail dead score per query in this tile: sum over h in 0..3 of ReLU(dot(q_idx[q,h], dead)) + 1e9f
  if (tidx < 16u && tidx < nq_t) {{
    const u32 qi = q0 + tidx;
    float ds = 0.0f;
    #pragma nounroll
    for (u32 h = 0u; h < 4u; ++h) {{
      float dot = 0.0f;
      const u16* qp = q_idx_bf16 + ((u64)qi * 4ull + (u64)h) * 128ull;
      #pragma nounroll
      for (u32 dd = 0u; dd < 128u; ++dd) {{
        dot = __builtin_fmaf(bf16_to_f32((u32)qp[dd]), idx_dead[dd], dot);
      }}
      ds += (dot > 0.0f) ? dot : 0.0f;
    }}
    dead_score[tidx] = ds + 1e9f;
  }}
  BAR();

  // Empty stripe guard: fill sentinel (-1e30f, -1)
  if (b_start >= b_end) {{
    #pragma nounroll
    for (u32 qr = 0u; qr < nq_t; ++qr) {{
      const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
      for (u32 i = tidx; i < 512u; i += 128u) {{
        cand_scores[out_base + i] = -1e30f;
        cand_blocks[out_base + i] = -1;
      }}
    }}
    return;
  }}

  // Stream this stripe in 16-block BF16 WMMA tiles (zero full score matrix in DRAM!)
  #pragma nounroll
  for (i32 b0 = b_start; b0 < b_end; b0 += 16) {{
    const u32 nb = (u32)((b_end - b0) < 16 ? (b_end - b0) : 16);
    // Load 16 BF16 pooled key blocks into Ks[16][128]
    #pragma nounroll
    for (u32 e = tidx; e < 16u * 128u; e += 128u) {{
      const u32 bi = e >> 7;
      const u32 dd = e & 127u;
      Ks[e] = (bi < nb) ? (i16)idx_pooled_bf16[(u64)(b0 + (i32)bi) * 128ull + dd] : (i16)0;
    }}
    tile_sc[tidx] = 0.0f;
    tile_sc[tidx + 128u] = 0.0f;
    BAR();

    // 4 indexer heads: load Qs[16][128] for head h, run 1x BF16 WMMA across 4 waves (2 K-steps/wave)
    #pragma nounroll
    for (u32 h = 0u; h < 4u; ++h) {{
      #pragma nounroll
      for (u32 e = tidx; e < 16u * 128u; e += 128u) {{
        const u32 qr = e >> 7;
        const u32 dd = e & 127u;
        Qs[e] = (qr < nq_t) ? (i16)q_idx_bf16[((u64)(q0 + qr) * 4ull + (u64)h) * 128ull + dd] : (i16)0;
      }}
      BAR();

      // Wave w computes K-slice [w*32 .. w*32+31] (2 WMMA 16x16x16 ops) -> reduce across 4 waves
      f32x8 part = {{0,0,0,0,0,0,0,0}};
      #pragma nounroll
      for (u32 ks = 0u; ks < 2u; ++ks) {{
        bf16x16 aq, bk;
        const u32 k_off = wave * 32u + ks * 16u;
        __builtin_memcpy(&aq, Qs + l16 * 128u + k_off, 32);
        __builtin_memcpy(&bk, Ks + l16 * 128u + k_off, 32);
        part = wmma_bf16_f32(aq, bk, part);
      }}
      // Store partial dot per wave into merge_sc[0..511] (temporarily idle during WMMA!) and reduce
      // Wait: 4 waves x 16x16 = 1024 floats -> store 2 waves at a time or use wave 0..3 -> 256 floats via atomic-free LDS:
      // Use Ks[0..511] (already done? No, Ks needed for next h!) -> compute all 8 K-steps on wave 0? Even better:
      // 4 waves each compute 1 head h = wave!! ZERO cross-wave reduction AND 4x parallelism!
      // Let's keep our clean accumulation via per-wave staging in merge_sc (4 * 128 = 512 floats for 2 half-tiles):
      // Even cleaner: merge_sc[0..511] holds wave 0..1 (256+256), merge_id[0..511] holds wave 2..3 (256+256)!
      float* w_dst = (wave < 2u) ? (merge_sc + wave * 256u) : (((float*)merge_id) + (wave - 2u) * 256u);
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 qr = 2u * i + half;
        w_dst[qr * 16u + l16] = part[i];
      }}
      BAR();
      // Sum 4 waves' partials, apply ReLU(dot_h), add to tile_sc[16][16]
      #pragma unroll
      for (u32 e = tidx; e < 256u; e += 128u) {{
        const float dot = merge_sc[e] + merge_sc[256u + e] + ((float*)merge_id)[e] + ((float*)merge_id)[256u + e];
        if (dot > 0.0f) tile_sc[e] += dot;
      }}
      BAR();
    }}

    // Apply exact per-query causal block mask & incomplete-tail bonus (+1e9f)
    #pragma unroll
    for (u32 e = tidx; e < 256u; e += 128u) {{
      const u32 qr = e >> 4;
      const u32 bi = e & 15u;
      if (qr < nq_t && bi < nb) {{
        const i32 b = b0 + (i32)bi;
        const i32 pq = q_pos[qr];
        const i32 tail_b = pq >> 2;
        const bool has_tail = ((pq + 1) & 3) != 0;
        if (b > tail_b) {{
          tile_sc[e] = -1e30f;
        }} else if (b == tail_b && has_tail) {{
          tile_sc[e] = dead_score[qr];
        }}
      }} else {{
        tile_sc[e] = -1e30f;
      }}
    }}
    BAR();

    // Online exact top-512 filter per query in tile (skips DRAM when max(tile) < min_key!)
    #pragma nounroll
    for (u32 qr = 0u; qr < nq_t; ++qr) {{
      const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
      const i32 cur_n = cand_cnt[qr];
      if (cur_n < 512) {{
        // Still filling initial 512 slots of this stripe
        const u32 take = (u32)((512 - cur_n) < (i32)nb ? (512 - cur_n) : (i32)nb);
        if (tidx < take) {{
          const float sc = tile_sc[qr * 16u + tidx];
          cand_scores[out_base + (u64)(cur_n + (i32)tidx)] = sc;
          cand_blocks[out_base + (u64)(cur_n + (i32)tidx)] = (sc > -1e29f) ? (b0 + (i32)tidx) : -1;
        }}
        BAR();
        const i32 new_n = cur_n + (i32)take;
        if (tidx == 0u) cand_cnt[qr] = new_n;
        BAR();
        if (new_n == 512) {{
          // Compute initial min_key across the 512 stored candidates
          u32 mk = 0xffffffffu;
          for (u32 i = tidx; i < 512u; i += 128u) {{
            const u32 k = order_key_f32(cand_scores[out_base + i]);
            if (k < mk) mk = k;
          }}
          red_gt[tidx] = (i32)mk;
          BAR();
          if (tidx < 64u) {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 64u]; red_gt[tidx] = (i32)(a < b ? a : b); }} BAR();
          if (tidx < 32u) {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 32u]; red_gt[tidx] = (i32)(a < b ? a : b); }} BAR();
          if (tidx < 16u) {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 16u]; red_gt[tidx] = (i32)(a < b ? a : b); }} BAR();
          if (tidx < 8u)  {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 8u];  red_gt[tidx] = (i32)(a < b ? a : b); }} BAR();
          if (tidx < 4u)  {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 4u];  red_gt[tidx] = (i32)(a < b ? a : b); }} BAR();
          if (tidx < 2u)  {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 2u];  red_gt[tidx] = (i32)(a < b ? a : b); }} BAR();
          if (tidx == 0u) {{
            u32 a = (u32)red_gt[0], b = (u32)red_gt[1];
            min_key[qr] = (a < b ? a : b);
          }}
          BAR();
        }}
      }} else {{
        // Fast threshold check: does ANY of the nb incoming blocks beat min_key[qr]?
        u32 tile_max = 0u;
        if (tidx < nb) tile_max = order_key_f32(tile_sc[qr * 16u + tidx]);
        red_gt[tidx] = (i32)tile_max;
        BAR();
        if (tidx < 8u) {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 8u]; red_gt[tidx] = (i32)(a > b ? a : b); }} BAR();
        if (tidx < 4u) {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 4u]; red_gt[tidx] = (i32)(a > b ? a : b); }} BAR();
        if (tidx < 2u) {{ u32 a = (u32)red_gt[tidx], b = (u32)red_gt[tidx + 2u]; red_gt[tidx] = (i32)(a > b ? a : b); }} BAR();
        const u32 mx = ((u32)red_gt[0] > (u32)red_gt[1]) ? (u32)red_gt[0] : (u32)red_gt[1];
        if (mx < min_key[qr]) {{
          // All 16 incoming blocks strictly below current 512th best -> 0 DRAM traffic!
          BAR();
          continue;
        }}
        // Merge 512 existing + nb incoming in LDS via exact 32-bit binary-lifting top-512
        const u32 m_tot = 512u + nb;
        for (u32 i = tidx; i < 512u; i += 128u) {{
          merge_sc[i] = cand_scores[out_base + i];
          merge_id[i] = cand_blocks[out_base + i];
        }}
        if (tidx < nb) {{
          const float sc = tile_sc[qr * 16u + tidx];
          merge_sc[512u + tidx] = sc;
          merge_id[512u + tidx] = (sc > -1e29f) ? (b0 + (i32)tidx) : -1;
        }}
        BAR();

        u32 thr = 0u;
        #pragma nounroll
        for (i32 bit = 31; bit >= 0; --bit) {{
          const u32 cand = thr | (1u << (u32)bit);
          i32 c = 0;
          for (u32 i = tidx; i < m_tot; i += 128u) {{
            if (order_key_f32(merge_sc[i]) >= cand) ++c;
          }}
          red_gt[tidx] = c;
          BAR();
          if (tidx < 64u) red_gt[tidx] += red_gt[tidx + 64u]; BAR();
          if (tidx < 32u) red_gt[tidx] += red_gt[tidx + 32u]; BAR();
          if (tidx < 16u) red_gt[tidx] += red_gt[tidx + 16u]; BAR();
          if (tidx < 8u)  red_gt[tidx] += red_gt[tidx + 8u];  BAR();
          if (tidx < 4u)  red_gt[tidx] += red_gt[tidx + 4u];  BAR();
          if (tidx < 2u)  red_gt[tidx] += red_gt[tidx + 2u];  BAR();
          const i32 tot = red_gt[0] + red_gt[1];
          BAR();
          if (tot >= 512) thr = cand;
        }}
        // Compact exact top-512 (tie-break by ascending block_id: since merge_id is already earlier-before-later,
        // items in 0..511 have smaller block_id than 512..m_tot-1 -> exact tie order!)
        i32 gt = 0, eq = 0;
        for (u32 i = tidx; i < m_tot; i += 128u) {{
          const u32 k = order_key_f32(merge_sc[i]);
          if (k > thr) ++gt;
          else if (k == thr) ++eq;
        }}
        red_gt[tidx] = gt;
        red_eq[tidx] = eq;
        BAR();
        if (tidx == 0u) {{
          i32 ag = 0, ae = 0;
          #pragma nounroll
          for (u32 i = 0u; i < 128u; ++i) {{
            const i32 g = red_gt[i], e = red_eq[i];
            red_gt[i] = ag;
            red_eq[i] = ae;
            ag += g;
            ae += e;
          }}
          min_key[qr] = thr;
          // Store total strictly-greater count in red_gt[127] + unused? Use q_pos? No, put in cand_cnt[qr] temporarily?
          // Wait: store total gt in merge_id[527]? No, m_tot can be 528! Just recompute or store in tile_sc[0] (dead after qr==nq_t-1? No, loop uses qr+1!)
          // Store ag in cand_cnt[qr] (will restore to 512 right after!)
          cand_cnt[qr] = ag;
        }}
        BAR();
        const i32 c_gt = cand_cnt[qr];
        i32 og = red_gt[tidx];
        i32 oe = red_eq[tidx];
        for (u32 i = tidx; i < m_tot; i += 128u) {{
          const u32 k = order_key_f32(merge_sc[i]);
          if (k > thr) {{
            cand_scores[out_base + (u64)og] = merge_sc[i];
            cand_blocks[out_base + (u64)og] = merge_id[i];
            ++og;
          }} else if (k == thr) {{
            const i32 dst = c_gt + oe;
            if (dst < 512) {{
              cand_scores[out_base + (u64)dst] = merge_sc[i];
              cand_blocks[out_base + (u64)dst] = merge_id[i];
            }}
            ++oe;
          }}
        }}
        BAR();
        if (tidx == 0u) cand_cnt[qr] = 512;
        BAR();
      }}
    }}
  }}

  // Pad remaining slots if stripe had fewer than 512 blocks
  #pragma nounroll
  for (u32 qr = 0u; qr < nq_t; ++qr) {{
    const i32 cur_n = cand_cnt[qr];
    if (cur_n < 512) {{
      const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
      for (u32 i = (u32)cur_n + tidx; i < 512u; i += 128u) {{
        cand_scores[out_base + i] = -1e30f;
        cand_blocks[out_base + i] = -1;
      }}
    }}
  }}
}}
"""


def qsa_indexer_bf16_wmma_topk_pass2_src(
  nq: int,
  n_stripes: int,
  kernel_name: Optional[str] = None,
) -> str:
  assert nq >= 1 and n_stripes >= 1
  n_cand = n_stripes * 512
  kname = kernel_name or f"qsa_indexer_bf16_wmma_topk_pass2_nq{nq}_s{n_stripes}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    i32* __restrict__ selected_ids,
    i32* __restrict__ selected_blocks,
    i32* __restrict__ selected_counts,
    const float* __restrict__ cand_scores,
    const i32* __restrict__ cand_blocks,
    const i32* __restrict__ query_positions) {{
  __attribute__((shared)) i32 s_gt[256];
  __attribute__((shared)) i32 s_eq[256];
  __attribute__((shared)) i32 win_blk[512];
  __attribute__((shared)) i32 s_cgt;
  __attribute__((shared)) i32 s_width;

  const u32 q = wg_id();
  if (q >= {nq}u) return;
  const u32 t = tid();
  const i32 pq = query_positions[q];
  const i32 n_causal_blocks = (pq >= 0) ? ((pq >> 2) + 1) : 0;
  const i32 width = (n_causal_blocks < 512) ? n_causal_blocks : 512;
  if (t == 0u) s_width = width;

  const u64 in_base = (u64)q * {n_cand}ull;
  const u64 blk_out = (u64)q * 512ull;
  const u64 id_out  = (u64)q * 2048ull;

  // Initialize winning block buffer to sentinel INT_MAX for bitonic sort
  win_blk[t]        = 0x7fffffff;
  win_blk[t + 256u] = 0x7fffffff;
  BAR();

  if (width > 0) {{
    // 32-bit binary lifting to find exact width-th largest score threshold
    u32 thr = 0u;
    #pragma nounroll
    for (i32 bit = 31; bit >= 0; --bit) {{
      const u32 cand = thr | (1u << (u32)bit);
      i32 c = 0;
      #pragma nounroll
      for (u32 i = t; i < {n_cand}u; i += 256u) {{
        if (cand_blocks[in_base + i] >= 0 && order_key_f32(cand_scores[in_base + i]) >= cand) ++c;
      }}
      s_gt[t] = c;
      BAR();
      if (t < 128u) s_gt[t] += s_gt[t + 128u]; BAR();
      if (t < 64u)  s_gt[t] += s_gt[t + 64u];  BAR();
      if (t < 32u)  s_gt[t] += s_gt[t + 32u];  BAR();
      if (t < 16u)  s_gt[t] += s_gt[t + 16u];  BAR();
      if (t < 8u)   s_gt[t] += s_gt[t + 8u];   BAR();
      if (t < 4u)   s_gt[t] += s_gt[t + 4u];   BAR();
      if (t < 2u)   s_gt[t] += s_gt[t + 2u];   BAR();
      const i32 tot = s_gt[0] + s_gt[1];
      BAR();
      if (tot >= width) thr = cand;
    }}

    // Count strictly greater and equal per thread (ascending stripe order = ascending block_id tie order!)
    i32 gt = 0, eq = 0;
    #pragma nounroll
    for (u32 i = t; i < {n_cand}u; i += 256u) {{
      if (cand_blocks[in_base + i] >= 0) {{
        const u32 k = order_key_f32(cand_scores[in_base + i]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
      }}
    }}
    s_gt[t] = gt;
    s_eq[t] = eq;
    BAR();
    if (t == 0u) {{
      i32 ag = 0, ae = 0;
      #pragma nounroll
      for (u32 i = 0u; i < 256u; ++i) {{
        const i32 g = s_gt[i], e = s_eq[i];
        s_gt[i] = ag;
        s_eq[i] = ae;
        ag += g;
        ae += e;
      }}
      s_cgt = ag;
    }}
    BAR();
    const i32 c_gt = s_cgt;
    i32 og = s_gt[t];
    i32 oe = s_eq[t];
    #pragma nounroll
    for (u32 i = t; i < {n_cand}u; i += 256u) {{
      const i32 blk = cand_blocks[in_base + i];
      if (blk >= 0) {{
        const u32 k = order_key_f32(cand_scores[in_base + i]);
        if (k > thr) {{
          win_blk[og++] = blk;
        }} else if (k == thr) {{
          const i32 dst = c_gt + oe;
          if (dst < width) win_blk[dst] = blk;
          ++oe;
        }}
      }}
    }}
    BAR();

    // Bitonic sort 512 block IDs ascending in LDS (exact deterministic ascending order!)
    #pragma nounroll
    for (u32 k = 2u; k <= 512u; k <<= 1u) {{
      #pragma nounroll
      for (u32 j = k >> 1; j > 0u; j >>= 1u) {{
        // 256 threads handle 512 elements (1 pair per thread!)
        const u32 lo_mask = j - 1u;
        const u32 idx0 = ((t & ~lo_mask) << 1u) | (t & lo_mask);
        const u32 idx1 = idx0 | j;
        const bool asc = ((idx0 & k) == 0u);
        const i32 a = win_blk[idx0], b = win_blk[idx1];
        if ((asc && a > b) || (!asc && a < b)) {{
          win_blk[idx0] = b;
          win_blk[idx1] = a;
        }}
        BAR();
      }}
    }}
  }}

  // Write selected_blocks[q, 0..511] and expand each block to <= 4 causal cells -> selected_ids[q, 0..2047]
  for (u32 bi = t; bi < 512u; bi += 256u) {{
    const i32 blk = ((i32)bi < width && win_blk[bi] != 0x7fffffff) ? win_blk[bi] : -1;
    selected_blocks[blk_out + bi] = blk;
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {{
      i32 cell = -1;
      if (blk >= 0) {{
        const i32 cand_cell = blk * 4 + (i32)c;
        if (cand_cell <= pq) cell = cand_cell;
      }}
      selected_ids[id_out + bi * 4u + c] = cell;
    }}
  }}
  if (t == 0u) {{
    // Total valid causal cells across selected blocks:
    // If tail block (pq >> 2) is selected and (pq + 1) % 4 != 0, it has ((pq + 1) & 3) cells; all others have 4.
    i32 cnt = 0;
    if (width > 0) {{
      const i32 last_blk = win_blk[width - 1];
      const i32 tail_blk = pq >> 2;
      const i32 rem = (pq + 1) & 3;
      if (last_blk == tail_blk && rem != 0) cnt = (width - 1) * 4 + rem;
      else cnt = width * 4;
    }}
    selected_counts[q] = cnt;
  }}
}}
"""


# ---------------------------------------------------------------------------
# 4. Paged Sparse Attention -- Prefill WMMA (k8v4 & T3-TCQ)
#    4-wave D-split FP16 WMMA (WG=128, ~21-25 KB LDS, 0 spills!)
#    Fused inverse FWHT-256 (and kv_sgn for T3-TCQ) + fused o *= sigmoid(gate)!
# ---------------------------------------------------------------------------

def qsa_paged_prefill_wmma_k8v4_src(
  nq: int,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  max_sel: int = 2048,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and nq >= 1
  kname = kernel_name or f"qsa_paged_prefill_wmma_k8v4_nq{nq}_h{n_head}_kv{n_head_kv}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ out,
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts) {{
  // ~21.5 KB LDS <= 64 KB! (out_f32 epilogue reuses Qs + KVs + s_part)
  __attribute__((shared)) u8 main_lds[20992];
  __attribute__((shared)) f16 Ps[16 * 16];          // 512 B
  __attribute__((shared)) float m_s[16];            //  64 B
  __attribute__((shared)) float l_s[16];            //  64 B
  __attribute__((shared)) float corr_s[16];         //  64 B
  __attribute__((shared)) i32   tile_cells[16];     //  64 B

  f16*   Qs     = (f16*)(main_lds);                 // [16][256] = 8192 B
  f16*   KVs    = (f16*)(main_lds + 8192);          // [16][256] or [256][16] = 8192 B
  float* s_part = (float*)(main_lds + 16384);       // [4][16][16] = 4096 B
  float* out_s  = (float*)(main_lds);               // [12][256] = 12288 B (used in epilogue only)

  const u32 wgid = wg_id();
  const u32 qi   = wgid / {n_head_kv}u;
  const u32 kvh  = wgid % {n_head_kv}u;
  if (qi >= {nq}u) return;

  const u32 tidx = tid();
  const u32 wave = tidx >> 5;       // 0..3 -> owns dims [wave*64 .. wave*64+63]
  const u32 lane = lane_id();
  const u32 l16  = lane & 15u;
  const u32 half = lane >> 4;
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

  // Stage 12 Q heads (padded to 16 rows) into Qs[16][256] in f16
  #pragma nounroll
  for (u32 e = tidx; e < 16u * 256u; e += 128u) {{
    const u32 hr = e >> 8;
    const u32 dd = e & 255u;
    if (hr < 12u) {{
      const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull + dd;
      Qs[e] = f32_to_f16_clamped(q_in[qoff]);
    }} else {{
      Qs[e] = (f16)0.0f;
    }}
  }}
  if (tidx < 16u) {{ m_s[tidx] = -1e30f; l_s[tidx] = 0.0f; }}
  BAR();

  // Register-resident output tiles for this wave's 64 dims: 4 x f32x8 = 32 VGPRs!
  f32x8 O0 = {{0,0,0,0,0,0,0,0}};
  f32x8 O1 = {{0,0,0,0,0,0,0,0}};
  f32x8 O2 = {{0,0,0,0,0,0,0,0}};
  f32x8 O3 = {{0,0,0,0,0,0,0,0}};

  const i32 n_tiles = (n_sel + 15) >> 4;
  #pragma nounroll
  for (i32 tile = 0; tile < n_tiles; ++tile) {{
    if (tidx < 16u) {{
      const i32 pos_i = tile * 16 + (i32)tidx;
      tile_cells[tidx] = (pos_i < n_sel) ? sel_q[pos_i] : -1;
    }}
    BAR();

    // 1. Dequantize 16 sparse K8 cells into KVs[16][256] (f16)
    #pragma nounroll
    for (u32 e = tidx; e < 16u * 256u; e += 128u) {{
      const u32 ci = e >> 8;
      const u32 dd = e & 255u;
      const i32 cell = tile_cells[ci];
      f16 kv = (f16)0.0f;
      if (cell >= 0) {{
        const i32 pg = pt_q[cell >> 6];
        if (pg >= 0) {{
          const u32 sl = (u32)(cell & 63);
          const u8* pg_ptr = kv_pool + ((u64)pg * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;
          const i8 q8 = ((const i8*)(pg_ptr + {K8V4_OFF_KQ}u))[(u64)sl * 256u + dd];
          const float sc = f16_to_f32(ld_u16(pg_ptr + {K8V4_OFF_KS}u + ((u64)sl * 4u + (dd >> 6)) * 2u));
          kv = f32_to_f16_clamped((float)q8 * sc);
        }}
      }}
      KVs[e] = kv;
    }}
    BAR();

    // 2. Q @ K^T across 4 waves (each wave accumulates 64 dims = 4 WMMA steps)
    f32x8 sc_part = {{0,0,0,0,0,0,0,0}};
    #pragma nounroll
    for (u32 ks = 0u; ks < 4u; ++ks) {{
      f16x16 aq, bk;
      const u32 k_off = wave * 64u + ks * 16u;
      __builtin_memcpy(&aq, Qs  + l16 * 256u + k_off, 32);
      __builtin_memcpy(&bk, KVs + l16 * 256u + k_off, 32);
      sc_part = wmma_f16_f32(aq, bk, sc_part);
    }}
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 hr = 2u * i + half;
      s_part[wave * 256u + hr * 16u + l16] = sc_part[i];
    }}
    BAR();

    // 3. Reduce 4 waves' score partials + online FlashAttention softmax (threads 0..191 -> 12 heads x 16 cells? Use 128 threads!)
    // Wave 0..3 handle 3 heads each? Even cleaner: tidx < 12 handles 1 head each (16 cells/thread -> 16 cycles)!
    if (tidx < 12u) {{
      const u32 hr = tidx;
      float row_max = -1e30f;
      float sc_r[16];
      #pragma unroll
      for (u32 ci = 0u; ci < 16u; ++ci) {{
        const u32 off = hr * 16u + ci;
        float s = (s_part[off] + s_part[256u + off] + s_part[512u + off] + s_part[768u + off]) * 0.0625f;
        if (tile_cells[ci] < 0) s = -1e30f;
        sc_r[ci] = s;
        if (s > row_max) row_max = s;
      }}
      const float mo = m_s[hr];
      const float mn = __builtin_fmaxf(mo, row_max);
      const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
      float psum = 0.0f;
      #pragma unroll
      for (u32 ci = 0u; ci < 16u; ++ci) {{
        const float p = (tile_cells[ci] >= 0) ? qsa_expf(sc_r[ci] - mn) : 0.0f;
        Ps[hr * 16u + ci] = f32_to_f16_clamped(p);
        psum += p;
      }}
      m_s[hr] = mn;
      l_s[hr] = l_s[hr] * corr + psum;
      corr_s[hr] = corr;
    }} else if (tidx < 16u) {{
      corr_s[tidx] = 0.0f;
      #pragma unroll
      for (u32 ci = 0u; ci < 16u; ++ci) Ps[tidx * 16u + ci] = (f16)0.0f;
    }}
    BAR();

    // Rescale register-resident O accumulators
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const float c = corr_s[2u * i + half];
      O0[i] *= c; O1[i] *= c; O2[i] *= c; O3[i] *= c;
    }}

    // 4. Dequantize 16 sparse V Q4_0 cells transposed into KVs[256][16] (f16)
    #pragma nounroll
    for (u32 e = tidx; e < 16u * 256u; e += 128u) {{
      const u32 ci = e >> 8;
      const u32 dd = e & 255u;
      const i32 cell = tile_cells[ci];
      f16 vv = (f16)0.0f;
      if (cell >= 0) {{
        const i32 pg = pt_q[cell >> 6];
        if (pg >= 0) {{
          const u32 sl = (u32)(cell & 63);
          const u8* pg_ptr = kv_pool + ((u64)pg * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;
          const u32 blk = dd >> 5;
          const u32 sub = dd & 31u;
          const u8* vblk = pg_ptr + {K8V4_OFF_VQ4}u + (u64)sl * 144u + (u64)blk * 18u;
          const float vd = f16_to_f32(ld_u16(vblk));
          const u32 qb = ld_u8_safe(vblk + 2u + (sub & 15u));
          const i32 q4 = (sub < 16u) ? ((i32)(qb & 0xfu) - 8) : ((i32)(qb >> 4) - 8);
          vv = f32_to_f16_clamped((float)q4 * vd);
        }}
      }}
      KVs[dd * 16u + ci] = vv;
    }}
    BAR();

    // 5. O += P @ V via 4 FP16 WMMA ops per wave (each wave owns 64 output dims!)
    f16x16 ap;
    __builtin_memcpy(&ap, Ps + l16 * 16u, 32);
    f16x16 bv;
    __builtin_memcpy(&bv, KVs + (wave * 64u + 0u  + l16) * 16u, 32); O0 = wmma_f16_f32(ap, bv, O0);
    __builtin_memcpy(&bv, KVs + (wave * 64u + 16u + l16) * 16u, 32); O1 = wmma_f16_f32(ap, bv, O1);
    __builtin_memcpy(&bv, KVs + (wave * 64u + 32u + l16) * 16u, 32); O2 = wmma_f16_f32(ap, bv, O2);
    __builtin_memcpy(&bv, KVs + (wave * 64u + 48u + l16) * 16u, 32); O3 = wmma_f16_f32(ap, bv, O3);
    BAR();
  }}

  // Epilogue: normalize O / l into out_s[12][256], apply inverse FWHT-256, and fuse * sigmoid(gate)!
  #pragma unroll
  for (u32 i = 0u; i < 8u; ++i) {{
    const u32 hr = 2u * i + half;
    if (hr < 12u) {{
      const float inv_l = (l_s[hr] > 0.0f) ? (1.0f / l_s[hr]) : 0.0f;
      out_s[hr * 256u + wave * 64u + 0u  + l16] = O0[i] * inv_l;
      out_s[hr * 256u + wave * 64u + 16u + l16] = O1[i] * inv_l;
      out_s[hr * 256u + wave * 64u + 32u + l16] = O2[i] * inv_l;
      out_s[hr * 256u + wave * 64u + 48u + l16] = O3[i] * inv_l;
    }}
  }}
  BAR();

  #pragma nounroll
  for (u32 hr = 0u; hr < 12u; ++hr) {{
    float* hrow = out_s + hr * 256u;
    fwht256_lds<128u>(hrow, tidx);
    const u64 o_base = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull;
    const float g0 = gate_in[o_base + tidx];
    const float g1 = gate_in[o_base + tidx + 128u];
    out[o_base + tidx]        = hrow[tidx]        * qsa_sigmoid(g0);
    out[o_base + tidx + 128u] = hrow[tidx + 128u] * qsa_sigmoid(g1);
  }}
}}
"""


def qsa_paged_prefill_wmma_t3tcq_src(
  nq: int,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  max_sel: int = 2048,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and nq >= 1
  kname = kernel_name or f"qsa_paged_prefill_wmma_t3tcq_nq{nq}_h{n_head}_kv{n_head_kv}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ out,
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts,
    const float* __restrict__ cbk_g,
    const float* __restrict__ cbv_g) {{
  // ~25.6 KB LDS <= 64 KB!
  __attribute__((shared)) float cbk_s[512];         // 2048 B
  __attribute__((shared)) float cbv_s[512];         // 2048 B
  __attribute__((shared)) u8 main_lds[20992];
  __attribute__((shared)) f16 Ps[16 * 16];          //  512 B
  __attribute__((shared)) float m_s[16];
  __attribute__((shared)) float l_s[16];
  __attribute__((shared)) float corr_s[16];
  __attribute__((shared)) i32   tile_cells[16];
  __attribute__((shared)) float q_rot_tmp[256];     // 1024 B

  f16*   Qs     = (f16*)(main_lds);                 // [16][256] = 8192 B
  f16*   KVs    = (f16*)(main_lds + 8192);          // [16][256] or [256][16] = 8192 B
  float* s_part = (float*)(main_lds + 16384);       // [4][16][16] = 4096 B
  float* out_s  = (float*)(main_lds);               // [12][256] = 12288 B

  const u32 wgid = wg_id();
  const u32 qi   = wgid / {n_head_kv}u;
  const u32 kvh  = wgid % {n_head_kv}u;
  if (qi >= {nq}u) return;

  const u32 tidx = tid();
  const u32 wave = tidx >> 5;
  const u32 lane = lane_id();
  const u32 l16  = lane & 15u;
  const u32 half = lane >> 4;
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

  // Stage T3-TCQ codebooks into LDS
  #pragma unroll
  for (u32 i = 0u; i < 4u; ++i) {{
    cbk_s[tidx + i * 128u] = cbk_g[tidx + i * 128u];
    cbv_s[tidx + i * 128u] = cbv_g[tidx + i * 128u];
  }}

  // Rotate each of the 12 Q heads into T3-TCQ space: R(q) = FWHT-256(sgn(q)) / 16 -> Qs[16][256] (f16)
  #pragma nounroll
  for (u32 hr = 0u; hr < 12u; ++hr) {{
    const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull;
    const float q0 = q_in[qoff + tidx];
    const float q1 = q_in[qoff + tidx + 128u];
    q_rot_tmp[tidx]        = kv_sgn(tidx,        {KV_SEED_ROT}u) ? -q0 : q0;
    q_rot_tmp[tidx + 128u] = kv_sgn(tidx + 128u, {KV_SEED_ROT}u) ? -q1 : q1;
    fwht256_lds<128u>(q_rot_tmp, tidx);
    Qs[hr * 256u + tidx]        = f32_to_f16_clamped(q_rot_tmp[tidx]);
    Qs[hr * 256u + tidx + 128u] = f32_to_f16_clamped(q_rot_tmp[tidx + 128u]);
  }}
  #pragma nounroll
  for (u32 e = tidx; e < 4u * 256u; e += 128u) Qs[12u * 256u + e] = (f16)0.0f;
  if (tidx < 16u) {{ m_s[tidx] = -1e30f; l_s[tidx] = 0.0f; }}
  BAR();

  f32x8 O0 = {{0,0,0,0,0,0,0,0}};
  f32x8 O1 = {{0,0,0,0,0,0,0,0}};
  f32x8 O2 = {{0,0,0,0,0,0,0,0}};
  f32x8 O3 = {{0,0,0,0,0,0,0,0}};

  const i32 n_tiles = (n_sel + 15) >> 4;
  #pragma nounroll
  for (i32 tile = 0; tile < n_tiles; ++tile) {{
    if (tidx < 16u) {{
      const i32 pos_i = tile * 16 + (i32)tidx;
      tile_cells[tidx] = (pos_i < n_sel) ? sel_q[pos_i] : -1;
    }}
    BAR();

    // 1. Dequantize 16 sparse T3-TCQ K cells into KVs[16][256] (f16)
    #pragma nounroll
    for (u32 e = tidx; e < 16u * 256u; e += 128u) {{
      const u32 ci = e >> 8;
      const u32 dd = e & 255u;
      const i32 cell = tile_cells[ci];
      f16 kv = (f16)0.0f;
      if (cell >= 0) {{
        const i32 pg = pt_q[cell >> 6];
        if (pg >= 0) {{
          const u32 sl = (u32)(cell & 63);
          const u8* pg_ptr = kv_pool + ((u64)pg * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;
          const u32 grp = dd >> 7;
          const u8* gptr = pg_ptr + {T3TCQ_OFF_K}u + (u64)sl * 104u + grp * {T3TCQ_GRP_STRIDE}u;
          const float knorm = ((const float*)(pg_ptr + {T3TCQ_OFF_S}u))[(u64)sl * 4u + grp];
          const u32 st = tcq_unpack_state(gptr, dd & 127u);
          kv = f32_to_f16_clamped(cbk_s[st] * knorm);
        }}
      }}
      KVs[e] = kv;
    }}
    BAR();

    // 2. Q @ K^T via 4-wave FP16 WMMA
    f32x8 sc_part = {{0,0,0,0,0,0,0,0}};
    #pragma nounroll
    for (u32 ks = 0u; ks < 4u; ++ks) {{
      f16x16 aq, bk;
      const u32 k_off = wave * 64u + ks * 16u;
      __builtin_memcpy(&aq, Qs  + l16 * 256u + k_off, 32);
      __builtin_memcpy(&bk, KVs + l16 * 256u + k_off, 32);
      sc_part = wmma_f16_f32(aq, bk, sc_part);
    }}
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 hr = 2u * i + half;
      s_part[wave * 256u + hr * 16u + l16] = sc_part[i];
    }}
    BAR();

    // 3. Online FlashAttention softmax
    if (tidx < 12u) {{
      const u32 hr = tidx;
      float row_max = -1e30f;
      float sc_r[16];
      #pragma unroll
      for (u32 ci = 0u; ci < 16u; ++ci) {{
        const u32 off = hr * 16u + ci;
        float s = (s_part[off] + s_part[256u + off] + s_part[512u + off] + s_part[768u + off]) * 0.0625f;
        if (tile_cells[ci] < 0) s = -1e30f;
        sc_r[ci] = s;
        if (s > row_max) row_max = s;
      }}
      const float mo = m_s[hr];
      const float mn = __builtin_fmaxf(mo, row_max);
      const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
      float psum = 0.0f;
      #pragma unroll
      for (u32 ci = 0u; ci < 16u; ++ci) {{
        const float p = (tile_cells[ci] >= 0) ? qsa_expf(sc_r[ci] - mn) : 0.0f;
        Ps[hr * 16u + ci] = f32_to_f16_clamped(p);
        psum += p;
      }}
      m_s[hr] = mn;
      l_s[hr] = l_s[hr] * corr + psum;
      corr_s[hr] = corr;
    }} else if (tidx < 16u) {{
      corr_s[tidx] = 0.0f;
      #pragma unroll
      for (u32 ci = 0u; ci < 16u; ++ci) Ps[tidx * 16u + ci] = (f16)0.0f;
    }}
    BAR();

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const float c = corr_s[2u * i + half];
      O0[i] *= c; O1[i] *= c; O2[i] *= c; O3[i] *= c;
    }}

    // 4. Dequantize 16 sparse T3-TCQ V cells transposed into KVs[256][16] (f16)
    #pragma nounroll
    for (u32 e = tidx; e < 16u * 256u; e += 128u) {{
      const u32 ci = e >> 8;
      const u32 dd = e & 255u;
      const i32 cell = tile_cells[ci];
      f16 vv = (f16)0.0f;
      if (cell >= 0) {{
        const i32 pg = pt_q[cell >> 6];
        if (pg >= 0) {{
          const u32 sl = (u32)(cell & 63);
          const u8* pg_ptr = kv_pool + ((u64)pg * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;
          const u32 grp = dd >> 7;
          const u8* gptr = pg_ptr + {T3TCQ_OFF_V}u + (u64)sl * 104u + grp * {T3TCQ_GRP_STRIDE}u;
          const float vnorm = ((const float*)(pg_ptr + {T3TCQ_OFF_S}u))[(u64)sl * 4u + 2u + grp];
          const u32 st = tcq_unpack_state(gptr, dd & 127u);
          vv = f32_to_f16_clamped(cbv_s[st] * vnorm);
        }}
      }}
      KVs[dd * 16u + ci] = vv;
    }}
    BAR();

    // 5. O += P @ V via 4 FP16 WMMA ops per wave
    f16x16 ap;
    __builtin_memcpy(&ap, Ps + l16 * 16u, 32);
    f16x16 bv;
    __builtin_memcpy(&bv, KVs + (wave * 64u + 0u  + l16) * 16u, 32); O0 = wmma_f16_f32(ap, bv, O0);
    __builtin_memcpy(&bv, KVs + (wave * 64u + 16u + l16) * 16u, 32); O1 = wmma_f16_f32(ap, bv, O1);
    __builtin_memcpy(&bv, KVs + (wave * 64u + 32u + l16) * 16u, 32); O2 = wmma_f16_f32(ap, bv, O2);
    __builtin_memcpy(&bv, KVs + (wave * 64u + 48u + l16) * 16u, 32); O3 = wmma_f16_f32(ap, bv, O3);
    BAR();
  }}

  // Epilogue: O / l -> inverse T3-TCQ rotation (FWHT-256 / 16 then kv_sgn) -> * sigmoid(gate)!
  #pragma unroll
  for (u32 i = 0u; i < 8u; ++i) {{
    const u32 hr = 2u * i + half;
    if (hr < 12u) {{
      const float inv_l = (l_s[hr] > 0.0f) ? (1.0f / l_s[hr]) : 0.0f;
      out_s[hr * 256u + wave * 64u + 0u  + l16] = O0[i] * inv_l;
      out_s[hr * 256u + wave * 64u + 16u + l16] = O1[i] * inv_l;
      out_s[hr * 256u + wave * 64u + 32u + l16] = O2[i] * inv_l;
      out_s[hr * 256u + wave * 64u + 48u + l16] = O3[i] * inv_l;
    }}
  }}
  BAR();

  #pragma nounroll
  for (u32 hr = 0u; hr < 12u; ++hr) {{
    float* hrow = out_s + hr * 256u;
    fwht256_lds<128u>(hrow, tidx);
    const u64 o_base = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull;
    const float v0 = kv_sgn(tidx,        {KV_SEED_ROT}u) ? -hrow[tidx]        : hrow[tidx];
    const float v1 = kv_sgn(tidx + 128u, {KV_SEED_ROT}u) ? -hrow[tidx + 128u] : hrow[tidx + 128u];
    out[o_base + tidx]        = v0 * qsa_sigmoid(gate_in[o_base + tidx]);
    out[o_base + tidx + 128u] = v1 * qsa_sigmoid(gate_in[o_base + tidx + 128u]);
  }}
}}
"""


# ---------------------------------------------------------------------------
# 5. Paged Sparse Attention -- Decode Split-K (k8v4 & T3-TCQ) + Fused Merge
#    Each K/V cell is loaded ONCE and reused across all 12 Q heads!
#    Merge applies log-sum-exp + inverse FWHT-256/(kv_sgn) + fused * sigmoid(gate)!
# ---------------------------------------------------------------------------

def qsa_paged_decode_splitk_k8v4_src(
  T: int = 1,
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: int = 16,
  max_pages: int = 8192,
  max_sel: int = 2048,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and T >= 1 and n_splits >= 1
  kname = kernel_name or f"qsa_paged_decode_splitk_k8v4_t{T}_h{n_head}_sp{n_splits}"
  acc_decl = "\n  ".join(f"float acc{h} = 0.0f;" for h in range(12))
  head_dot_body = "\n      ".join(
    f"{{ const float ws = wave_sum(Q_s[{h}u * 256u + d] * kv); if (lane == 0u) dot_w[{h}u * 8u + wave] = ws; }}"
    for h in range(12)
  )
  head_upd_body = "\n      ".join(
    f"""{{
        const float sc = (dot_w[{h}u*8u+0u] + dot_w[{h}u*8u+1u] + dot_w[{h}u*8u+2u] + dot_w[{h}u*8u+3u]
                        + dot_w[{h}u*8u+4u] + dot_w[{h}u*8u+5u] + dot_w[{h}u*8u+6u] + dot_w[{h}u*8u+7u]) * 0.0625f;
        const float mo = m_s[{h}u];
        const float mn = __builtin_fmaxf(mo, sc);
        const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
        const float p = qsa_expf(sc - mn);
        acc{h} = acc{h} * corr + p * vv;
        if (d == 0u) {{ m_s[{h}u] = mn; l_s[{h}u] = l_s[{h}u] * corr + p; }}
      }}"""
    for h in range(12)
  )
  head_store_body = "\n  ".join(
    f"part_o[(part_base + {h}ull) * 256ull + d] = acc{h};"
    for h in range(12)
  )
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts) {{
  __attribute__((shared)) float Q_s[12 * 256];     // 12288 B
  __attribute__((shared)) float dot_w[12 * 8];     //   384 B
  __attribute__((shared)) float m_s[12];
  __attribute__((shared)) float l_s[12];

  const u32 wgid = wg_id();
  const u32 sp   = wgid % {n_splits}u;
  const u32 tmp  = wgid / {n_splits}u;
  const u32 kvh  = tmp % {n_head_kv}u;
  const u32 qi   = tmp / {n_head_kv}u;
  if (qi >= {T}u) return;

  const u32 d    = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

  // Stage all 12 Q heads for this KV head into LDS
  #pragma unroll
  for (u32 hr = 0u; hr < 12u; ++hr) {{
    const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull + d;
    Q_s[hr * 256u + d] = q_in[qoff];
  }}
  if (d < 12u) {{ m_s[d] = -1e30f; l_s[d] = 0.0f; }}
  BAR();

  const i32 chunk = (n_sel + {n_splits - 1}) / {n_splits};
  const i32 lo = (i32)sp * chunk;
  const i32 hi_raw = lo + chunk;
  const i32 hi = hi_raw < n_sel ? hi_raw : n_sel;

  {acc_decl}

  #pragma nounroll
  for (i32 ci = lo; ci < hi; ++ci) {{
    const i32 cell = sel_q[ci];
    if (cell < 0) continue;
    const i32 pg = pt_q[cell >> 6];
    if (pg < 0) continue;
    const u32 sl = (u32)(cell & 63);
    const u8* pg_ptr = kv_pool + ((u64)pg * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;

    // Load K8 element d
    const i8 q8 = ((const i8*)(pg_ptr + {K8V4_OFF_KQ}u))[(u64)sl * 256u + d];
    const float ksc = f16_to_f32(ld_u16(pg_ptr + {K8V4_OFF_KS}u + ((u64)sl * 4u + (d >> 6)) * 2u));
    const float kv = (float)q8 * ksc;

    // Load V Q4_0 element d
    const u32 vblk_i = d >> 5;
    const u32 vsub   = d & 31u;
    const u8* vblk   = pg_ptr + {K8V4_OFF_VQ4}u + (u64)sl * 144u + (u64)vblk_i * 18u;
    const float vsc  = f16_to_f32(ld_u16(vblk));
    const u32 qb     = ld_u8_safe(vblk + 2u + (vsub & 15u));
    const i32 q4     = (vsub < 16u) ? ((i32)(qb & 0xfu) - 8) : ((i32)(qb >> 4) - 8);
    const float vv   = (float)q4 * vsc;

    // Reuse loaded K & V across all 12 Q heads
    if (lane == 0u) {{
      // Wave sums written by lane 0 of each wave
    }}
    {{
      {head_dot_body}
    }}
    BAR();
    {{
      {head_upd_body}
    }}
    BAR();
  }}

  const u64 part_base = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull;
  {head_store_body}
  if (d < 12u) {{
    part_m[part_base + d] = m_s[d];
    part_l[part_base + d] = l_s[d];
  }}
}}
"""


def qsa_paged_decode_splitk_t3tcq_src(
  T: int = 1,
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: int = 16,
  max_pages: int = 8192,
  max_sel: int = 2048,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and T >= 1 and n_splits >= 1
  kname = kernel_name or f"qsa_paged_decode_splitk_t3tcq_t{T}_h{n_head}_sp{n_splits}"
  acc_decl = "\n  ".join(f"float acc{h} = 0.0f;" for h in range(12))
  head_dot_body = "\n      ".join(
    f"{{ const float ws = wave_sum(Q_s[{h}u * 256u + d] * kv); if (lane == 0u) dot_w[{h}u * 8u + wave] = ws; }}"
    for h in range(12)
  )
  head_upd_body = "\n      ".join(
    f"""{{
        const float sc = (dot_w[{h}u*8u+0u] + dot_w[{h}u*8u+1u] + dot_w[{h}u*8u+2u] + dot_w[{h}u*8u+3u]
                        + dot_w[{h}u*8u+4u] + dot_w[{h}u*8u+5u] + dot_w[{h}u*8u+6u] + dot_w[{h}u*8u+7u]) * 0.0625f;
        const float mo = m_s[{h}u];
        const float mn = __builtin_fmaxf(mo, sc);
        const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
        const float p = qsa_expf(sc - mn);
        acc{h} = acc{h} * corr + p * vv;
        if (d == 0u) {{ m_s[{h}u] = mn; l_s[{h}u] = l_s[{h}u] * corr + p; }}
      }}"""
    for h in range(12)
  )
  head_store_body = "\n  ".join(
    f"part_o[(part_base + {h}ull) * 256ull + d] = acc{h};"
    for h in range(12)
  )
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts,
    const float* __restrict__ cbk_g,
    const float* __restrict__ cbv_g) {{
  __attribute__((shared)) float cbk_s[512];        //  2048 B
  __attribute__((shared)) float cbv_s[512];        //  2048 B
  __attribute__((shared)) float Q_s[12 * 256];     // 12288 B
  __attribute__((shared)) float dot_w[12 * 8];     //   384 B
  __attribute__((shared)) float m_s[12];
  __attribute__((shared)) float l_s[12];

  const u32 wgid = wg_id();
  const u32 sp   = wgid % {n_splits}u;
  const u32 tmp  = wgid / {n_splits}u;
  const u32 kvh  = tmp % {n_head_kv}u;
  const u32 qi   = tmp / {n_head_kv}u;
  if (qi >= {T}u) return;

  const u32 d    = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

  cbk_s[d] = cbk_g[d]; cbk_s[d + 256u] = cbk_g[d + 256u];
  cbv_s[d] = cbv_g[d]; cbv_s[d + 256u] = cbv_g[d + 256u];
  const bool neg = kv_sgn(d, {KV_SEED_ROT}u);

  // Rotate all 12 Q heads into T3-TCQ space in LDS
  #pragma nounroll
  for (u32 hr = 0u; hr < 12u; ++hr) {{
    const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull + d;
    const float qv = q_in[qoff];
    Q_s[hr * 256u + d] = neg ? -qv : qv;
    fwht256_lds<256u>(Q_s + hr * 256u, d);
  }}
  if (d < 12u) {{ m_s[d] = -1e30f; l_s[d] = 0.0f; }}
  BAR();

  const i32 chunk = (n_sel + {n_splits - 1}) / {n_splits};
  const i32 lo = (i32)sp * chunk;
  const i32 hi_raw = lo + chunk;
  const i32 hi = hi_raw < n_sel ? hi_raw : n_sel;
  const u32 grp = d >> 7;
  const u32 idx128 = d & 127u;

  {acc_decl}

  #pragma nounroll
  for (i32 ci = lo; ci < hi; ++ci) {{
    const i32 cell = sel_q[ci];
    if (cell < 0) continue;
    const i32 pg = pt_q[cell >> 6];
    if (pg < 0) continue;
    const u32 sl = (u32)(cell & 63);
    const u8* pg_ptr = kv_pool + ((u64)pg * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;

    const u8* kg_ptr = pg_ptr + {T3TCQ_OFF_K}u + (u64)sl * 104u + grp * {T3TCQ_GRP_STRIDE}u;
    const u8* vg_ptr = pg_ptr + {T3TCQ_OFF_V}u + (u64)sl * 104u + grp * {T3TCQ_GRP_STRIDE}u;
    const float* norms = (const float*)(pg_ptr + {T3TCQ_OFF_S}u) + (u64)sl * 4u;
    const float kv = cbk_s[tcq_unpack_state(kg_ptr, idx128)] * norms[grp];
    const float vv = cbv_s[tcq_unpack_state(vg_ptr, idx128)] * norms[2u + grp];

    {{
      {head_dot_body}
    }}
    BAR();
    {{
      {head_upd_body}
    }}
    BAR();
  }}

  const u64 part_base = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull;
  {head_store_body}
  if (d < 12u) {{
    part_m[part_base + d] = m_s[d];
    part_l[part_base + d] = l_s[d];
  }}
}}
"""


def qsa_decode_splitk_merge_src(
  T: int = 1,
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: int = 16,
  t3tcq_unrotate: bool = False,
  kernel_name: Optional[str] = None,
) -> str:
  assert n_head % n_head_kv == 0 and (n_head // n_head_kv) == 12 and T >= 1 and n_splits >= 1
  tag = "t3tcq" if t3tcq_unrotate else "k8v4"
  kname = kernel_name or f"qsa_decode_splitk_merge_t{T}_h{n_head}_sp{n_splits}_{tag}"
  sign_unrot = f"val = kv_sgn(d, {KV_SEED_ROT}u) ? -val : val;" if t3tcq_unrotate else ""
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate_in) {{
  __attribute__((shared)) float o_s[256];

  const u32 idx = wg_id();
  const u32 qi  = idx / {n_head}u;
  const u32 h   = idx % {n_head}u;
  if (qi >= {T}u) return;
  const u32 kvh = h / 12u;
  const u32 hr  = h % 12u;
  const u32 d   = tid();

  float gm = -1e30f;
  #pragma nounroll
  for (u32 sp = 0u; sp < {n_splits}u; ++sp) {{
    const u64 p_idx = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull + hr;
    const float m = part_m[p_idx];
    if (m > gm) gm = m;
  }}

  float acc = 0.0f;
  float gl  = 0.0f;
  #pragma nounroll
  for (u32 sp = 0u; sp < {n_splits}u; ++sp) {{
    const u64 p_idx = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull + hr;
    const float m = part_m[p_idx];
    const float l = part_l[p_idx];
    if (l > 0.0f) {{
      const float w = qsa_expf(m - gm);
      acc = __builtin_fmaf(w, part_o[p_idx * 256ull + d], acc);
      gl  = __builtin_fmaf(w, l, gl);
    }}
  }}
  o_s[d] = (gl > 0.0f) ? (acc / gl) : 0.0f;
  fwht256_lds<256u>(o_s, d);
  float val = o_s[d];
  {sign_unrot}
  const u64 out_off = ((u64)qi * {n_head}ull + (u64)h) * 256ull + d;
  out[out_off] = val * qsa_sigmoid(gate_in[out_off]);
}}
"""


# ---------------------------------------------------------------------------
# Prefill Query Block-Locality Grouping Helper (Infinity Cache Reuse)
# ---------------------------------------------------------------------------

def group_queries_by_block_locality(
  selected_blocks: np.ndarray,
  max_blocks: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
  """Reorder prefill queries to cluster overlapping sparse 64-token KV pages in the 96 MB Infinity Cache.

  Computes a compact cache-locality sort key per query from its selected 4-cell block IDs
  (mapped to 64-token page IDs `block // 16`): `(dominant_page_bucket, median_page, min_page, max_page)`.

  Args:
    selected_blocks: int32 array [nq, K] (padded with -1).
    max_blocks: optional upper bound on block index (unused except validation).

  Returns:
    (perm, inv_perm): int32 arrays of length `nq` where `reordered = arr[perm]` and `restored = reordered[inv_perm]`.
  """
  sb = np.asarray(selected_blocks, dtype=np.int32)
  nq = sb.shape[0]
  if nq <= 1:
    ident = np.arange(nq, dtype=np.int32)
    return ident, ident.copy()

  keys: List[Tuple[int, int, int, int, int]] = []
  for q in range(nq):
    valid = sb[q][sb[q] >= 0]
    if valid.size == 0:
      keys.append((0, 0, 0, 0, q))
      continue
    pages = valid >> 4  # 16 indexer blocks (4 cells each) = 1 64-token KV page
    p_min = int(pages[0])
    p_med = int(pages[pages.size // 2])
    p_q75 = int(pages[(3 * pages.size) // 4])
    p_max = int(pages[-1])
    # Coarse 16-page super-bucket on median + quartile preserves strong 2D page locality
    keys.append((p_med >> 4, p_q75 >> 4, p_min >> 4, p_max, q))

  keys.sort()
  perm = np.asarray([k[4] for k in keys], dtype=np.int32)
  inv_perm = np.empty(nq, dtype=np.int32)
  inv_perm[perm] = np.arange(nq, dtype=np.int32)
  return perm, inv_perm


# ---------------------------------------------------------------------------
# TinyGrad Tensor.custom_kernel Wrappers
# ---------------------------------------------------------------------------

def qsa_prep_and_append_k8v4(
  q_full: Tensor,
  k_in: Tensor,
  v_in: Tensor,
  kv_pool: Tensor,
  w_q_norm: Tensor,
  w_k_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  page_table: Tensor,
  seq_ids: Tensor,
  positions: Tensor,
  *,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Fused Q+gate split + Q/K RMSNorm + YaRN partial RoPE + paged k8v4 append.

  Returns (q_out [T, n_head, 256], gate_out [T, n_head, 256], kv_pool_updated).
  """
  T = int(q_full.shape[0])
  dev, arch = q_full.device, get_device_arch(q_full.device)
  kname = f"qsa_prep_and_append_k8v4_t{T}_h{n_head}_kv{n_head_kv}"
  src = qsa_prep_and_append_k8v4_src(T, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, eps=eps, kernel_name=kname)

  q_out = Tensor.empty(T * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(T * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * (n_head + n_head_kv) * HEAD_DIM * 16, mem=T * (n_head * 3 + n_head_kv * 2) * HEAD_DIM * 4)
  prog = make_program_fxn(kname, src, T * (n_head + n_head_kv), 256, est, arch=arch)
  outs = q_out.custom_kernel(
    gate_out, kv_pool.reshape(-1),
    q_full.reshape(-1), k_in.reshape(-1), v_in.reshape(-1),
    w_q_norm.reshape(-1), w_k_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1),
    page_table.reshape(-1), seq_ids.reshape(-1), positions.reshape(-1),
    fxn=prog,
  )
  return outs[0].reshape(T, n_head, HEAD_DIM), outs[1].reshape(T, n_head, HEAD_DIM), outs[2].reshape(kv_pool.shape)


def qsa_prep_and_append_t3tcq(
  q_full: Tensor,
  k_in: Tensor,
  v_in: Tensor,
  kv_pool: Tensor,
  w_q_norm: Tensor,
  w_k_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  page_table: Tensor,
  seq_ids: Tensor,
  positions: Tensor,
  *,
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  eps: float = 1e-6,
  alpha_k: float = TCQ_ALPHA_K_DEFAULT,
  alpha_v: float = TCQ_ALPHA_V_DEFAULT,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Fused Q+gate split + Q/K RMSNorm + YaRN partial RoPE + paged T3-TCQ append.

  Returns (q_out [T, n_head, 256], gate_out [T, n_head, 256], kv_pool_updated).
  """
  T = int(q_full.shape[0])
  dev, arch = q_full.device, get_device_arch(q_full.device)
  cbk, cbv = get_tcq_codebook_tensors(dev)
  kname = f"qsa_prep_and_append_t3tcq_t{T}_h{n_head}_kv{n_head_kv}"
  src = qsa_prep_and_append_t3tcq_src(
    T, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
    eps=eps, alpha_k=alpha_k, alpha_v=alpha_v, kernel_name=kname,
  )
  q_out = Tensor.empty(T * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  gate_out = Tensor.empty(T * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * (n_head * HEAD_DIM * 16 + n_head_kv * 262144), mem=T * (n_head * 3 + n_head_kv * 2) * HEAD_DIM * 4)
  prog = make_program_fxn(kname, src, T * (n_head + n_head_kv), 256, est, arch=arch)
  outs = q_out.custom_kernel(
    gate_out, kv_pool.reshape(-1),
    q_full.reshape(-1), k_in.reshape(-1), v_in.reshape(-1),
    w_q_norm.reshape(-1), w_k_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1),
    page_table.reshape(-1), seq_ids.reshape(-1), positions.reshape(-1),
    cbk.reshape(-1), cbv.reshape(-1),
    fxn=prog,
  )
  return outs[0].reshape(T, n_head, HEAD_DIM), outs[1].reshape(T, n_head, HEAD_DIM), outs[2].reshape(kv_pool.shape)


def qsa_indexer_append_bf16(
  idx_pooled_bf16: Tensor,
  idx_tail: Tensor,
  idx_dead: Tensor,
  idx_raw: Tensor,
  w_idx_k_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  positions: Tensor,
  *,
  eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Append T raw indexer keys into BF16 pooled indexer cache (4-cell pooling + first-cell RoPE)."""
  T = int(idx_raw.shape[0])
  max_blocks = int(idx_pooled_bf16.numel()) // IDX_KEY_DIM
  dev, arch = idx_raw.device, get_device_arch(idx_raw.device)
  kname = f"qsa_indexer_append_bf16_t{T}_mb{max_blocks}"
  src = qsa_indexer_append_bf16_src(T, eps=eps, max_blocks=max_blocks, kernel_name=kname)
  prog = make_program_fxn(kname, src, 1, 128, Estimates(ops=T * 2048, mem=T * 1024), arch=arch)
  outs = idx_pooled_bf16.reshape(-1).custom_kernel(
    idx_tail.reshape(-1), idx_dead.reshape(-1),
    idx_raw.reshape(-1), w_idx_k_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1), positions.reshape(-1),
    fxn=prog,
  )
  return outs[0].reshape(idx_pooled_bf16.shape), outs[1].reshape(3, IDX_KEY_DIM), outs[2].reshape(IDX_KEY_DIM)


def qsa_indexer_q_prep_bf16(
  q_idx_in: Tensor,
  w_idx_q_norm: Tensor,
  cos_tab: Tensor,
  sin_tab: Tensor,
  positions: Tensor,
  *,
  eps: float = 1e-6,
) -> Tensor:
  """Normalize + YaRN RoPE indexer queries -> BF16 [T, 4, 128] (uint16)."""
  T = int(q_idx_in.shape[0])
  dev, arch = q_idx_in.device, get_device_arch(q_idx_in.device)
  kname = f"qsa_indexer_q_prep_bf16_t{T}"
  src = qsa_indexer_q_prep_bf16_src(T, eps=eps, kernel_name=kname)
  out = Tensor.empty(T * IDX_Q_HEADS * IDX_KEY_DIM, dtype=dtypes.uint16, device=dev)
  prog = make_program_fxn(kname, src, T * IDX_Q_HEADS, 128, Estimates(ops=T * 4096, mem=T * 3072), arch=arch)
  return out.custom_kernel(
    q_idx_in.reshape(-1), w_idx_q_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1), positions.reshape(-1),
    fxn=prog,
  )[0].reshape(T, IDX_Q_HEADS, IDX_KEY_DIM)


def qsa_indexer_bf16_wmma_topk(
  idx_pooled_bf16: Tensor,
  q_idx_bf16: Tensor,
  idx_dead: Tensor,
  query_positions: Tensor,
  total_blocks_dev: Tensor,
  *,
  max_blocks: int = 8192,
  stripe_blocks: int = 4096,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Fused 2-pass BF16 WMMA QSA block scoring + exact online top-512 block selection.

  Returns (selected_ids [nq, 2048] i32, selected_blocks [nq, 512] i32, selected_counts [nq] i32).
  """
  nq = int(q_idx_bf16.shape[0])
  n_stripes = max(1, (max_blocks + stripe_blocks - 1) // stripe_blocks)
  q_tiles = (nq + 15) // 16
  dev, arch = q_idx_bf16.device, get_device_arch(q_idx_bf16.device)

  kname1 = f"qsa_indexer_bf16_wmma_pass1_nq{nq}_s{n_stripes}_sb{stripe_blocks}"
  src1 = qsa_indexer_bf16_wmma_pass1_src(nq, n_stripes, stripe_blocks=stripe_blocks, kernel_name=kname1)
  cand_scores = Tensor.empty(nq * n_stripes * 512, dtype=dtypes.float32, device=dev)
  cand_blocks = Tensor.empty(nq * n_stripes * 512, dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=nq * max_blocks * 4 * 256, mem=max_blocks * 256 + nq * n_stripes * 512 * 8)
  outs1 = cand_scores.custom_kernel(
    cand_blocks,
    idx_pooled_bf16.reshape(-1), q_idx_bf16.reshape(-1), idx_dead.reshape(-1),
    query_positions.reshape(-1), total_blocks_dev.reshape(-1),
    fxn=make_program_fxn(kname1, src1, q_tiles * n_stripes, 128, est1, arch=arch),
  )

  kname2 = f"qsa_indexer_bf16_wmma_topk_pass2_nq{nq}_s{n_stripes}"
  src2 = qsa_indexer_bf16_wmma_topk_pass2_src(nq, n_stripes, kernel_name=kname2)
  sel_ids = Tensor.empty(nq * IDX_TOP_K_CELLS, dtype=dtypes.int32, device=dev)
  sel_blks = Tensor.empty(nq * IDX_TOP_K_BLOCKS, dtype=dtypes.int32, device=dev)
  sel_cnt = Tensor.empty(nq, dtype=dtypes.int32, device=dev)
  est2 = Estimates(ops=nq * n_stripes * 512 * 32, mem=nq * (n_stripes * 512 * 8 + 2560 * 4))
  outs2 = sel_ids.custom_kernel(
    sel_blks, sel_cnt, outs1[0], outs1[1], query_positions.reshape(-1),
    fxn=make_program_fxn(kname2, src2, nq, 256, est2, arch=arch),
  )
  return outs2[0].reshape(nq, IDX_TOP_K_CELLS), outs2[1].reshape(nq, IDX_TOP_K_BLOCKS), outs2[2].reshape(nq)


def qsa_paged_prefill_wmma(
  q_in: Tensor,
  gate_in: Tensor,
  kv_pool: Tensor,
  page_table: Tensor,
  seq_ids: Tensor,
  selected_ids: Tensor,
  selected_counts: Tensor,
  *,
  codec: Literal["k8v4", "t3tcq"] = "k8v4",
  n_head: int = 12,
  n_head_kv: int = 1,
  max_pages: int = 8192,
  max_sel: int = 2048,
) -> Tensor:
  """Paged sparse WMMA prefill attention with fused inverse rotation + output gate `o *= sigmoid(gate)`."""
  nq = int(q_in.shape[0])
  dev, arch = q_in.device, get_device_arch(q_in.device)
  out = Tensor.empty(nq * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=nq * n_head * max_sel * HEAD_DIM * 4, mem=nq * n_head_kv * max_sel * (408 if codec == "k8v4" else 224))
  if codec == "k8v4":
    kname = f"qsa_paged_prefill_wmma_k8v4_nq{nq}_h{n_head}_kv{n_head_kv}"
    src = qsa_paged_prefill_wmma_k8v4_src(nq, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, max_sel=max_sel, kernel_name=kname)
    return out.custom_kernel(
      q_in.reshape(-1), gate_in.reshape(-1), kv_pool.reshape(-1),
      page_table.reshape(-1), seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      fxn=make_program_fxn(kname, src, nq * n_head_kv, 128, est, arch=arch),
    )[0].reshape(nq, n_head, HEAD_DIM)
  if codec == "t3tcq":
    cbk, cbv = get_tcq_codebook_tensors(dev)
    kname = f"qsa_paged_prefill_wmma_t3tcq_nq{nq}_h{n_head}_kv{n_head_kv}"
    src = qsa_paged_prefill_wmma_t3tcq_src(nq, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, max_sel=max_sel, kernel_name=kname)
    return out.custom_kernel(
      q_in.reshape(-1), gate_in.reshape(-1), kv_pool.reshape(-1),
      page_table.reshape(-1), seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      cbk.reshape(-1), cbv.reshape(-1),
      fxn=make_program_fxn(kname, src, nq * n_head_kv, 128, est, arch=arch),
    )[0].reshape(nq, n_head, HEAD_DIM)
  raise ValueError(f"Unsupported KV codec: {codec!r}")


def qsa_paged_decode_splitk(
  q_in: Tensor,
  gate_in: Tensor,
  kv_pool: Tensor,
  page_table: Tensor,
  seq_ids: Tensor,
  selected_ids: Tensor,
  selected_counts: Tensor,
  *,
  codec: Literal["k8v4", "t3tcq"] = "k8v4",
  n_head: int = 12,
  n_head_kv: int = 1,
  n_splits: int = 16,
  max_pages: int = 8192,
  max_sel: int = 2048,
) -> Tensor:
  """Split-K paged sparse decode attention + fused log-sum-exp merge + inverse rotation + `o *= sigmoid(gate)`."""
  T = int(q_in.shape[0])
  dev, arch = q_in.device, get_device_arch(q_in.device)
  part_o = Tensor.empty(T * n_head_kv * n_splits * 12 * HEAD_DIM, dtype=dtypes.float32, device=dev)
  part_m = Tensor.empty(T * n_head_kv * n_splits * 12, dtype=dtypes.float32, device=dev)
  part_l = Tensor.empty(T * n_head_kv * n_splits * 12, dtype=dtypes.float32, device=dev)
  est1 = Estimates(ops=T * n_head * max_sel * HEAD_DIM * 4, mem=T * n_head_kv * max_sel * (408 if codec == "k8v4" else 224))

  if codec == "k8v4":
    kname1 = f"qsa_paged_decode_splitk_k8v4_t{T}_h{n_head}_sp{n_splits}"
    src1 = qsa_paged_decode_splitk_k8v4_src(
      T, n_head=n_head, n_head_kv=n_head_kv, n_splits=n_splits,
      max_pages=max_pages, max_sel=max_sel, kernel_name=kname1,
    )
    p_outs = part_o.custom_kernel(
      part_m, part_l,
      q_in.reshape(-1), kv_pool.reshape(-1), page_table.reshape(-1),
      seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      fxn=make_program_fxn(kname1, src1, T * n_head_kv * n_splits, 256, est1, arch=arch),
    )
  elif codec == "t3tcq":
    cbk, cbv = get_tcq_codebook_tensors(dev)
    kname1 = f"qsa_paged_decode_splitk_t3tcq_t{T}_h{n_head}_sp{n_splits}"
    src1 = qsa_paged_decode_splitk_t3tcq_src(
      T, n_head=n_head, n_head_kv=n_head_kv, n_splits=n_splits,
      max_pages=max_pages, max_sel=max_sel, kernel_name=kname1,
    )
    p_outs = part_o.custom_kernel(
      part_m, part_l,
      q_in.reshape(-1), kv_pool.reshape(-1), page_table.reshape(-1),
      seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      cbk.reshape(-1), cbv.reshape(-1),
      fxn=make_program_fxn(kname1, src1, T * n_head_kv * n_splits, 256, est1, arch=arch),
    )
  else:
    raise ValueError(f"Unsupported KV codec: {codec!r}")

  tag = "t3tcq" if codec == "t3tcq" else "k8v4"
  kname2 = f"qsa_decode_splitk_merge_t{T}_h{n_head}_sp{n_splits}_{tag}"
  src2 = qsa_decode_splitk_merge_src(
    T, n_head=n_head, n_head_kv=n_head_kv, n_splits=n_splits,
    t3tcq_unrotate=(codec == "t3tcq"), kernel_name=kname2,
  )
  out = Tensor.empty(T * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  est2 = Estimates(ops=T * n_head * n_splits * HEAD_DIM * 4, mem=T * n_head * n_splits * HEAD_DIM * 4)
  return out.custom_kernel(
    p_outs[0], p_outs[1], p_outs[2], gate_in.reshape(-1),
    fxn=make_program_fxn(kname2, src2, T * n_head, 256, est2, arch=arch),
  )[0].reshape(T, n_head, HEAD_DIM)


# ---------------------------------------------------------------------------
# CPU Mathematical Reference Functions (YaRN RoPE, k8v4, T3-TCQ, 2-Pass Top-512)
# ---------------------------------------------------------------------------

def build_yarn_rope_table(
  max_pos: int,
  n_rot: int = 64,
  theta: float = 1e7,
  factor: float = 4.0,
  orig_ctx: int = 262144,
  mscale: float = 1.138629,
  beta_fast: float = 32.0,
  beta_slow: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
  """Exact Strata rope.cu float64 YaRN cos/sin table with mscale folded into cos_tab and sin_tab."""
  half = n_rot // 2
  fs = 1.0 / factor

  def _corr_dim(n_rots: float) -> float:
    return (n_rot * math.log(orig_ctx / (n_rots * 2.0 * math.pi))) / (2.0 * math.log(theta))

  low = max(math.floor(_corr_dim(beta_fast)), 0)
  high = min(math.ceil(_corr_dim(beta_slow)), n_rot - 1)
  if low == high:
    high += 0.001

  i = np.arange(half, dtype=np.float64)
  inv = theta ** (-2.0 * i / float(n_rot))
  ramp = 1.0 - np.clip((i - low) / (high - low), 0.0, 1.0)
  p = np.arange(max_pos, dtype=np.float64)[:, None]
  extrap = p * inv[None, :]
  interp = fs * extrap
  ang = interp * (1.0 - ramp[None, :]) + extrap * ramp[None, :]
  cos_tab = (np.cos(ang) * mscale).astype(np.float32)
  sin_tab = (np.sin(ang) * mscale).astype(np.float32)
  return cos_tab, sin_tab


def fwht256_np(x: np.ndarray) -> np.ndarray:
  """Normalized Walsh-Hadamard transform of length 256 along last axis (orthogonal: H^T = H, H^2 = I)."""
  y = np.asarray(x, dtype=np.float32).copy()
  orig_shape = y.shape
  y = y.reshape(-1, 256)
  h = 1
  while h < 256:
    y = y.reshape(-1, 256 // (2 * h), 2, h)
    a = y[:, :, 0, :].copy()
    b = y[:, :, 1, :].copy()
    y[:, :, 0, :] = a + b
    y[:, :, 1, :] = a - b
    y = y.reshape(-1, 256)
    h <<= 1
  return (y * np.float32(1.0 / 16.0)).reshape(orig_shape)


def kv_signs_np(dim: int = 256, seed: int = KV_SEED_ROT) -> np.ndarray:
  """Deterministic +/-1 sign vector matching device `kv_sgn(i, seed)`."""
  s = np.empty(dim, dtype=np.float32)
  for i in range(dim):
    v = ((i ^ seed) * 0x9E3779B1) & 0xFFFFFFFF
    s[i] = -1.0 if (bin(v).count("1") & 1) else 1.0
  return s


def k8v4_encode_ref(k: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Encode [..., 256] K -> (k_q int8, k_s fp16[4]) and V -> v_q4 uint8[144] (FWHT-256 + Q4_0)."""
  k = np.asarray(k, dtype=np.float32)
  v = np.asarray(v, dtype=np.float32)
  lead = k.shape[:-1]
  k2 = k.reshape(-1, 4, 64)
  amax = np.max(np.abs(k2), axis=-1)
  k_s = (amax / 127.0).astype(np.float16)
  ksf = k_s.astype(np.float32)[..., None]
  k_q = np.where(ksf > 0, np.clip(np.rint(k2 / np.where(ksf > 0, ksf, 1.0)), -127, 127), 0).astype(np.int8)

  vr = fwht256_np(v).reshape(-1, 8, 32)
  vmax = np.max(np.abs(vr), axis=-1)
  vd = (vmax / 7.0).astype(np.float16)
  vdf = vd.astype(np.float32)[..., None]
  vq = np.where(vdf > 0, np.clip(np.rint(vr / np.where(vdf > 0, vdf, 1.0)) + 8, 0, 15), 8).astype(np.uint8)
  n_rows = vr.shape[0]
  v_q4 = np.zeros((n_rows, 8, 18), dtype=np.uint8)
  v_q4[:, :, :2] = vd.view(np.uint8).reshape(n_rows, 8, 2)
  v_q4[:, :, 2:] = (vq[:, :, :16] & 0xF) | ((vq[:, :, 16:] & 0xF) << 4)
  return (
    k_q.reshape(*lead, 256),
    k_s.reshape(*lead, 4),
    v_q4.reshape(*lead, 144),
  )


def k8v4_decode_ref(k_q: np.ndarray, k_s: np.ndarray, v_q4: np.ndarray, unrotate_v: bool = True) -> Tuple[np.ndarray, np.ndarray]:
  """Decode k8v4 back to FP32 K and V (optionally applying inverse FWHT-256 on V)."""
  lead = k_q.shape[:-1]
  k_rec = (k_q.reshape(-1, 4, 64).astype(np.float32) * k_s.reshape(-1, 4, 1).astype(np.float32)).reshape(*lead, 256)
  vb = v_q4.reshape(-1, 8, 18)
  vd = np.ascontiguousarray(vb[:, :, :2]).view(np.float16).reshape(-1, 8, 1).astype(np.float32)
  qs = vb[:, :, 2:]
  lo = (qs & 0xF).astype(np.int32) - 8
  hi = (qs >> 4).astype(np.int32) - 8
  v_rot = (np.concatenate([lo, hi], axis=-1).astype(np.float32) * vd).reshape(*lead, 256)
  v_rec = fwht256_np(v_rot) if unrotate_v else v_rot
  return k_rec, v_rec


def _tcq_viterbi_128_np(vec128: np.ndarray, cb: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
  """Exact 128-step Viterbi T3-TCQ encoder matching device `tcq_encode_4groups_paged`."""
  norm = float(np.linalg.norm(vec128))
  if norm <= 1e-10:
    return np.zeros(52, dtype=np.uint8), 0.0
  x = vec128 / norm
  cost = np.full(512, 1e30, dtype=np.float32)
  cost[0] = 0.0
  bt = np.zeros((128, 64), dtype=np.uint8)
  cb_2d = cb.reshape(8, 64)  # state = (sym << 6) | lt
  for step in range(128):
    # prev states for next-6-bit prefix lt are [8*lt .. 8*lt + 7]
    prev = cost.reshape(64, 8)
    best_p = np.argmin(prev, axis=1)
    best_c = prev[np.arange(64), best_p]
    bt[step] = best_p.astype(np.uint8)
    diff = x[step] - cb_2d  # [8, 64]
    cost = (best_c[None, :] + diff * diff).reshape(512)

  state = int(np.argmin(cost))
  outputs = np.zeros(128, dtype=np.uint8)
  for step in range(127, -1, -1):
    outputs[step] = state >> 6
    p = int(bt[step, state & 0x3F])
    state = ((state & 0x3F) << 3) | p

  # Reconstruct norm correction
  rec = np.zeros(128, dtype=np.float32)
  for idx in range(128):
    if idx == 0:
      st = int(outputs[0]) << 6
    elif idx == 1:
      st = (int(outputs[0]) << 3) | (int(outputs[1]) << 6)
    else:
      st = int(outputs[idx - 2]) | (int(outputs[idx - 1]) << 3) | (int(outputs[idx]) << 6)
    rec[idx] = cb[st]
  rec_norm = float(np.linalg.norm(rec))
  corr_norm = (norm / rec_norm if rec_norm > 1e-10 else norm) * alpha

  packed = np.zeros(52, dtype=np.uint8)
  for byte_i in range(49):
    val = 0
    for bit in range(8):
      pos = byte_i * 8 + bit
      if pos >= 6:
        sb = pos - 6
        si = sb // 3
        if si < 128:
          val |= ((int(outputs[si]) >> (sb % 3)) & 1) << bit
    packed[byte_i] = val
  return packed, float(corr_norm)


def _tcq_unpack_128_np(packed52: np.ndarray, cb: np.ndarray, scale: float) -> np.ndarray:
  """Exact unpack matching device `tcq_unpack_state`."""
  out = np.zeros(128, dtype=np.float32)
  for idx in range(128):
    bit_off = 3 * idx
    byte_off = bit_off >> 3
    aligned = byte_off & ~3
    b_in_w = ((byte_off & 3) << 3) + (bit_off & 7)
    w0 = int.from_bytes(packed52[aligned : aligned + 4].tobytes(), "little")
    if b_in_w <= 23:
      st = (w0 >> b_in_w) & 0x1FF
    else:
      w1 = int.from_bytes(packed52[aligned + 4 : aligned + 8].tobytes(), "little")
      st = ((w0 >> b_in_w) | (w1 << (32 - b_in_w))) & 0x1FF
    out[idx] = cb[st] * scale
  return out


def t3tcq_encode_ref(
  k: np.ndarray,
  v: np.ndarray,
  alpha_k: float = TCQ_ALPHA_K_DEFAULT,
  alpha_v: float = TCQ_ALPHA_V_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Encode [N, 256] K and V into T3-TCQ (k_codes [N,104], v_codes [N,104], norms [N,4] = 224 B/cell)."""
  cbk = np.asarray(TCQ3_CB_K, dtype=np.float32)
  cbv = np.asarray(TCQ3_CB_V, dtype=np.float32)
  sgn = kv_signs_np(256, KV_SEED_ROT)
  kr = fwht256_np(np.asarray(k, dtype=np.float32) * sgn)
  vr = fwht256_np(np.asarray(v, dtype=np.float32) * sgn)
  n = kr.shape[0]
  kc = np.zeros((n, 104), dtype=np.uint8)
  vc = np.zeros((n, 104), dtype=np.uint8)
  norms = np.zeros((n, 4), dtype=np.float32)
  for i in range(n):
    kc[i, :52], norms[i, 0] = _tcq_viterbi_128_np(kr[i, :128], cbk, alpha_k)
    kc[i, 52:], norms[i, 1] = _tcq_viterbi_128_np(kr[i, 128:], cbk, alpha_k)
    vc[i, :52], norms[i, 2] = _tcq_viterbi_128_np(vr[i, :128], cbv, alpha_v)
    vc[i, 52:], norms[i, 3] = _tcq_viterbi_128_np(vr[i, 128:], cbv, alpha_v)
  return kc, vc, norms


def t3tcq_decode_ref(k_codes: np.ndarray, v_codes: np.ndarray, norms: np.ndarray, unrotate: bool = True) -> Tuple[np.ndarray, np.ndarray]:
  """Decode T3-TCQ back to FP32 K and V (optionally inverting R = FWHT-256 * diag(sgn))."""
  cbk = np.asarray(TCQ3_CB_K, dtype=np.float32)
  cbv = np.asarray(TCQ3_CB_V, dtype=np.float32)
  n = k_codes.shape[0]
  kr = np.zeros((n, 256), dtype=np.float32)
  vr = np.zeros((n, 256), dtype=np.float32)
  for i in range(n):
    kr[i, :128] = _tcq_unpack_128_np(k_codes[i, :52], cbk, float(norms[i, 0]))
    kr[i, 128:] = _tcq_unpack_128_np(k_codes[i, 52:], cbk, float(norms[i, 1]))
    vr[i, :128] = _tcq_unpack_128_np(v_codes[i, :52], cbv, float(norms[i, 2]))
    vr[i, 128:] = _tcq_unpack_128_np(v_codes[i, 52:], cbv, float(norms[i, 3]))
  if not unrotate:
    return kr, vr
  sgn = kv_signs_np(256, KV_SEED_ROT)
  return fwht256_np(kr) * sgn, fwht256_np(vr) * sgn


def f32_to_bf16_round_np(x: np.ndarray) -> np.ndarray:
  """Round-to-nearest-even float32 -> bf16 (returned as float32 with low 16 bits zeroed)."""
  u = np.asarray(x, dtype=np.float32).view(np.uint32).copy()
  nan_mask = (u & 0x7FFFFFFF) > 0x7F800000
  lsb = (u >> 16) & 1
  rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
  out_u = np.where(nan_mask, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded).astype(np.uint32)
  return out_u.view(np.float32)


def qsa_indexer_2pass_ref(
  pooled_bf16_f32: np.ndarray,
  q_idx_bf16_f32: np.ndarray,
  idx_dead: np.ndarray,
  query_positions: np.ndarray,
  *,
  stripe_blocks: int = 4096,
  top_k_blocks: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
  """Exact CPU simulation of our 2-pass striped top-512 block selection + ascending tie-breaking."""
  nq = q_idx_bf16_f32.shape[0]
  total_blocks = pooled_bf16_f32.shape[0]
  n_stripes = max(1, (total_blocks + stripe_blocks - 1) // stripe_blocks)
  sel_blocks = np.full((nq, top_k_blocks), -1, dtype=np.int32)
  sel_counts = np.zeros(nq, dtype=np.int32)

  for q in range(nq):
    pq = int(query_positions[q])
    tail_b = pq >> 2
    has_tail = ((pq + 1) & 3) != 0
    dead_sc = float(np.sum(np.maximum(q_idx_bf16_f32[q] @ idx_dead, 0.0))) + 1e9
    width = min(top_k_blocks, tail_b + 1)

    # Pass 1: per-stripe top-512 by (-score, block_id)
    stripe_cands: List[Tuple[float, int]] = []
    for st in range(n_stripes):
      b0 = st * stripe_blocks
      b1 = min(total_blocks, b0 + stripe_blocks)
      if b0 >= b1:
        continue
      k_sub = pooled_bf16_f32[b0:b1]  # [nb, 128]
      dots = np.einsum("hd,bd->hb", q_idx_bf16_f32[q], k_sub, optimize=True)
      sc = np.sum(np.maximum(dots, 0.0), axis=0).astype(np.float32)
      local: List[Tuple[float, int]] = []
      for bi in range(b1 - b0):
        b = b0 + bi
        if b > tail_b:
          continue
        s = dead_sc if (b == tail_b and has_tail) else float(sc[bi])
        local.append((-s, b))
      local.sort()
      stripe_cands.extend(local[:top_k_blocks])

    # Pass 2: global merge of stripe winners -> top `width` sorted ascending by block_id
    stripe_cands.sort()
    winners = sorted(b for _, b in stripe_cands[:width])
    sel_blocks[q, : len(winners)] = winners
    if winners and winners[-1] == tail_b and has_tail:
      sel_counts[q] = (len(winners) - 1) * 4 + ((pq + 1) & 3)
    else:
      sel_counts[q] = len(winners) * 4

  return sel_blocks, sel_counts


def list_qsa_kernels_for_audit() -> List[Tuple[str, str]]:
  """Returns (kernel_name, HIP_source) pairs covering all QSA kernels for offline gfx1100 auditing."""
  return [
    ("qsa_prep_and_append_k8v4_t1_h12_kv1",         qsa_prep_and_append_k8v4_src(1, n_head=12, n_head_kv=1)),
    ("qsa_prep_and_append_k8v4_t64_h24_kv2",        qsa_prep_and_append_k8v4_src(64, n_head=24, n_head_kv=2)),
    ("qsa_prep_and_append_t3tcq_t1_h12_kv1",        qsa_prep_and_append_t3tcq_src(1, n_head=12, n_head_kv=1)),
    ("qsa_indexer_append_bf16_t8",                  qsa_indexer_append_bf16_src(8)),
    ("qsa_indexer_q_prep_bf16_t64",                 qsa_indexer_q_prep_bf16_src(64)),
    ("qsa_indexer_bf16_wmma_pass1_nq64_s4_sb4096",  qsa_indexer_bf16_wmma_pass1_src(64, n_stripes=4, stripe_blocks=4096)),
    ("qsa_indexer_bf16_wmma_topk_pass2_nq64_s4",    qsa_indexer_bf16_wmma_topk_pass2_src(64, n_stripes=4)),
    ("qsa_paged_prefill_wmma_k8v4_nq64_h12_kv1",    qsa_paged_prefill_wmma_k8v4_src(64, n_head=12, n_head_kv=1)),
    ("qsa_paged_prefill_wmma_t3tcq_nq64_h12_kv1",   qsa_paged_prefill_wmma_t3tcq_src(64, n_head=12, n_head_kv=1)),
    ("qsa_paged_decode_splitk_k8v4_t1_h12_sp16",    qsa_paged_decode_splitk_k8v4_src(1, n_head=12, n_head_kv=1, n_splits=16)),
    ("qsa_paged_decode_splitk_t3tcq_t1_h12_sp16",   qsa_paged_decode_splitk_t3tcq_src(1, n_head=12, n_head_kv=1, n_splits=16)),
    ("qsa_decode_splitk_merge_t1_h12_sp16_k8v4",    qsa_decode_splitk_merge_src(1, n_head=12, n_head_kv=1, n_splits=16, t3tcq_unrotate=False)),
    ("qsa_decode_splitk_merge_t1_h12_sp16_t3tcq",   qsa_decode_splitk_merge_src(1, n_head=12, n_head_kv=1, n_splits=16, t3tcq_unrotate=True)),
  ]

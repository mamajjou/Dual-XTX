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

import os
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

template <u32 M>
DEV double shfl_xor_c_f64(double v) {
  const u64 b = __builtin_bit_cast(u64, v);
  const u32 lo = shfl_xor_c_u32<M>((u32)b);
  const u32 hi = shfl_xor_c_u32<M>((u32)(b >> 32));
  return __builtin_bit_cast(double, ((u64)hi << 32) | (u64)lo);
}

DEV double wave_sum_f64(double v) {
  v += shfl_xor_c_f64<16u>(v);
  v += shfl_xor_c_f64<8u>(v);
  v += shfl_xor_c_f64<4u>(v);
  v += shfl_xor_c_f64<2u>(v);
  v += shfl_xor_c_f64<1u>(v);
  return v;
}

DEV u32 wave_inc_scan_u32(u32 v, u32 lane) {
  #pragma unroll
  for (u32 off = 1u; off < 32u; off <<= 1u) {
    const u32 src = (lane >= off) ? (lane - off) : lane;
    const u32 n = shfl_idx_u32(v, src);
    if (lane >= off) v += n;
  }
  return v;
}

// 0-LDS Wave32 in-register normalized FWHT-256 for d = chunk*128 + lane*4 + c (c=0..3, chunk=0..1)
DEV void fwht256_wave32(float (&v)[8], u32 lane) {
  #pragma unroll
  for (u32 c = 0u; c < 8u; c += 2u) {
    const float a = v[c], b = v[c + 1u];
    v[c] = a + b; v[c + 1u] = a - b;
  }
  #pragma unroll
  for (u32 c = 0u; c < 8u; c += 4u) {
    const float a0 = v[c], b0 = v[c + 2u], a1 = v[c + 1u], b1 = v[c + 3u];
    v[c] = a0 + b0; v[c + 2u] = a0 - b0;
    v[c + 1u] = a1 + b1; v[c + 3u] = a1 - b1;
  }
  #pragma unroll
  for (u32 c = 0u; c < 8u; ++c) {
    float x = v[c];
    { const float a = shfl_xor_c_f32<1u>(x);  x = (lane & 1u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<2u>(x);  x = (lane & 2u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<4u>(x);  x = (lane & 4u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<8u>(x);  x = (lane & 8u)  ? (a - x) : (x + a); }
    { const float a = shfl_xor_c_f32<16u>(x); x = (lane & 16u) ? (a - x) : (x + a); }
    v[c] = x;
  }
  #pragma unroll
  for (u32 c = 0u; c < 4u; ++c) {
    const float a = v[c], b = v[c + 4u];
    v[c] = (a + b) * 0.0625f;
    v[c + 4u] = (a - b) * 0.0625f;
  }
}

// 1-barrier normalized FWHT-256 for 256-thread WG: 5 warp shuffles + 1 BAR + 8-pt register butterfly
DEV float fwht256_wg256_1bar(float x, float* s_buf, u32 d) {
  const u32 lane = d & 31u;
  const u32 wave = d >> 5;
  { const float a = shfl_xor_c_f32<1u>(x);  x = (lane & 1u)  ? (a - x) : (x + a); }
  { const float a = shfl_xor_c_f32<2u>(x);  x = (lane & 2u)  ? (a - x) : (x + a); }
  { const float a = shfl_xor_c_f32<4u>(x);  x = (lane & 4u)  ? (a - x) : (x + a); }
  { const float a = shfl_xor_c_f32<8u>(x);  x = (lane & 8u)  ? (a - x) : (x + a); }
  { const float a = shfl_xor_c_f32<16u>(x); x = (lane & 16u) ? (a - x) : (x + a); }
  s_buf[d] = x;
  BAR();
  float a0 = s_buf[lane + 0u],   a1 = s_buf[lane + 32u],  a2 = s_buf[lane + 64u],  a3 = s_buf[lane + 96u];
  float a4 = s_buf[lane + 128u], a5 = s_buf[lane + 160u], a6 = s_buf[lane + 192u], a7 = s_buf[lane + 224u];
  { float t; t=a0+a1; a1=a0-a1; a0=t; t=a2+a3; a3=a2-a3; a2=t; t=a4+a5; a5=a4-a5; a4=t; t=a6+a7; a7=a6-a7; a6=t; }
  { float t; t=a0+a2; a2=a0-a2; a0=t; t=a1+a3; a3=a1-a3; a1=t; t=a4+a6; a6=a4-a6; a4=t; t=a5+a7; a7=a5-a7; a5=t; }
  { float t; t=a0+a4; a4=a0-a4; a0=t; t=a1+a5; a5=a1-a5; a1=t; t=a2+a6; a6=a2-a6; a2=t; t=a3+a7; a7=a3-a7; a3=t; }
  const float out_v = (wave == 0u) ? a0 : (wave == 1u) ? a1 : (wave == 2u) ? a2 : (wave == 3u) ? a3
                    : (wave == 4u) ? a4 : (wave == 5u) ? a5 : (wave == 6u) ? a6 : a7;
  return out_v * 0.0625f;
}
""".replace("__T3TCQ_GRP_STRIDE__", str(T3TCQ_GRP_STRIDE))

_QSA_HEADER = RDNA3_PRELUDE + QSA_EXTRA_DEV

_QSA_IDX_HIST_DEV = r"""
// A monotone partition only. No score is rounded for final selection.
DEV u32 idx_coarse_bin(u32 k) {
  return k < 0xb8000000u ? 0u : (k >= 0xc8000000u ? 1023u : ((k - 0xb8000000u) >> 18));
}

// Wave32 ballot-coalesced LDS histogram increment (1 atomic per uniform wave, 0 partial-EXEC divergence)
DEV void idx_hist_add_w32(u32* s_hist, bool pred, u32 bin, u32 lane) {
  const u32 active_m = __builtin_amdgcn_ballot_w32(pred);
  if (active_m != 0u) {
    const u32 first_l = (u32)__builtin_ctz(active_m);
    const u32 b0 = read_lane_u32(bin, first_l);
    const u32 same_m = __builtin_amdgcn_ballot_w32(pred && (bin == b0));
    if (same_m == active_m) {
      if (lane == first_l) __atomic_fetch_add(&s_hist[b0], (u32)__builtin_popcount(active_m), __ATOMIC_RELAXED);
    } else if (pred) {
      __atomic_fetch_add(&s_hist[bin], 1u, __ATOMIC_RELAXED);
    }
  }
}

// 1024-bin descending scan across 256 threads (4 bins/thread), clearing s_hist in-place
DEV u32 idx_scan1024_desc(
    u32* s_hist, u32 t, u32 wave, u32 lane, u32* s_wsum, u32 need,
    u32& out_bin, u32& out_exc, u32& out_cnt) {
  const u32 b0 = 1023u - (t * 4u + 0u);
  const u32 b1 = 1023u - (t * 4u + 1u);
  const u32 b2 = 1023u - (t * 4u + 2u);
  const u32 b3 = 1023u - (t * 4u + 3u);
  const u32 c0 = s_hist[b0], c1 = s_hist[b1], c2 = s_hist[b2], c3 = s_hist[b3];
  s_hist[b0] = 0u; s_hist[b1] = 0u; s_hist[b2] = 0u; s_hist[b3] = 0u;
  const u32 c_sum = c0 + c1 + c2 + c3;
  const u32 wp = wave_inc_scan_u32(c_sum, lane);
  if (lane == 31u) s_wsum[wave] = wp;
  BAR();
  u32 prev = 0u;
  #pragma unroll
  for (u32 w = 0u; w < 8u; ++w) { if (w < wave) prev += s_wsum[w]; }
  const u32 base_exc = prev + wp - c_sum;
  u32 hit = 0u;
  if (base_exc < need && base_exc + c_sum >= need) {
    hit = 1u;
    if (base_exc + c0 >= need) { out_bin = b0; out_exc = base_exc; out_cnt = c0; }
    else if (base_exc + c0 + c1 >= need) { out_bin = b1; out_exc = base_exc + c0; out_cnt = c1; }
    else if (base_exc + c0 + c1 + c2 >= need) { out_bin = b2; out_exc = base_exc + c0 + c1; out_cnt = c2; }
    else { out_bin = b3; out_exc = base_exc + c0 + c1 + c2; out_cnt = c3; }
  }
  return hit;
}

// 1024-bin ascending scan across 256 threads (4 bins/thread), clearing s_hist in-place
DEV u32 idx_scan1024_asc(
    u32* s_hist, u32 t, u32 wave, u32 lane, u32* s_wsum, u32 need,
    u32& out_bin, u32& out_exc) {
  const u32 b0 = t * 4u + 0u;
  const u32 b1 = t * 4u + 1u;
  const u32 b2 = t * 4u + 2u;
  const u32 b3 = t * 4u + 3u;
  const u32 c0 = s_hist[b0], c1 = s_hist[b1], c2 = s_hist[b2], c3 = s_hist[b3];
  s_hist[b0] = 0u; s_hist[b1] = 0u; s_hist[b2] = 0u; s_hist[b3] = 0u;
  const u32 c_sum = c0 + c1 + c2 + c3;
  const u32 wp = wave_inc_scan_u32(c_sum, lane);
  if (lane == 31u) s_wsum[wave] = wp;
  BAR();
  u32 prev = 0u;
  #pragma unroll
  for (u32 w = 0u; w < 8u; ++w) { if (w < wave) prev += s_wsum[w]; }
  const u32 base_exc = prev + wp - c_sum;
  u32 hit = 0u;
  if (base_exc < need && base_exc + c_sum >= need) {
    hit = 1u;
    if (base_exc + c0 >= need) { out_bin = b0; out_exc = base_exc; }
    else if (base_exc + c0 + c1 >= need) { out_bin = b1; out_exc = base_exc + c0; }
    else if (base_exc + c0 + c1 + c2 >= need) { out_bin = b2; out_exc = base_exc + c0 + c1; }
    else { out_bin = b3; out_exc = base_exc + c0 + c1 + c2; }
  }
  return hit;
}
"""

_QSA_IDX_HEADER = _QSA_HEADER + _QSA_IDX_HIST_DEV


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
  if (pos < 0) return;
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
  if (pos < 0) return;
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
  emit_snap: bool = False,
  kernel_name: Optional[str] = None,
) -> str:
  assert T >= 1
  if kernel_name is None:
    suf = "_snap" if emit_snap else ""
    kname = f"qsa_indexer_append_bf16_t{T}{suf}" if max_blocks == 0 else f"qsa_indexer_append_bf16_t{T}_mb{max_blocks}{suf}"
  else:
    kname = kernel_name
  snap_arg = "\n    float* __restrict__ snap_tail," if emit_snap else ""
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ idx_pooled_bf16,
    float* __restrict__ idx_tail,
    float* __restrict__ idx_dead,{snap_arg}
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
    {"snap_tail[((u64)t * 3ull + 0ull) * 128ull + d] = idx_tail[0u * 128u + d]; snap_tail[((u64)t * 3ull + 1ull) * 128ull + d] = idx_tail[1u * 128u + d]; snap_tail[((u64)t * 3ull + 2ull) * 128ull + d] = idx_tail[2u * 128u + d]; BAR();" if emit_snap else ""}
  }}
}}
"""


def qsa_indexer_append_bf16_parallel_src(
  T: int,
  eps: float = 1e-6,
  max_blocks: int = 0,
  kernel_name: Optional[str] = None,
  has_n_valid: bool = False,
) -> str:
  """Block-parallel prefill BF16 indexer append (T >= 16, contiguous positions, emit_snap=False).

  Replaces the 1-WG serial T-loop (16.8ms on T=2048 -> ~0.3ms) with 1 WG per 4-cell block.
  WG 0 exclusively owns idx_tail, idx_dead, block 0, and spare block (b_last + 1) -> zero races, bit-exact.
  """
  assert T >= 16
  kname = kernel_name or ((f"qsa_indexer_append_bf16_par_t{T}" if max_blocks == 0 else f"qsa_indexer_append_bf16_par_t{T}_mb{max_blocks}") + ("_nv" if has_n_valid else ""))
  nv_arg = ",\n    const i32* __restrict__ n_valid_dev" if has_n_valid else ""
  nv_decl = "const u32 nv = (u32)n_valid_dev[0]; if (nv < 4u) return;" if has_n_valid else f"const u32 nv = {T}u;"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ idx_pooled_bf16,
    float* __restrict__ idx_tail,
    float* __restrict__ idx_dead,
    const float* __restrict__ idx_raw,
    const float* __restrict__ w_idx_k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions{nv_arg}) {{
  __attribute__((shared)) double s_mean[128];
  __attribute__((shared)) double s_red[128];
  __attribute__((shared)) float  s_row[128];

  const u32 k = wg_id();
  const u32 d = tid();
  {nv_decl}
  const i32 pos0 = positions[0];
  const u32 slot0 = (u32)(pos0 & 3);
  const u32 t_first = 3u - slot0;
  const u32 n_comp = 1u + (nv - 1u - t_first) / 4u;
  if (k >= n_comp) return;

  const u32 t_end = t_first + k * 4u;
  float v0, v1, v2;
  const float v3 = idx_raw[(u64)t_end * 128ull + d];
  if (k == 0u && slot0 > 0u) {{
    v0 = (slot0 > 0u) ? idx_tail[0u * 128u + d] : idx_raw[(u64)(t_end - 3u) * 128ull + d];
    v1 = (slot0 > 1u) ? idx_tail[1u * 128u + d] : idx_raw[(u64)(t_end - 2u) * 128ull + d];
    v2 = (slot0 > 2u) ? idx_tail[2u * 128u + d] : idx_raw[(u64)(t_end - 1u) * 128ull + d];
  }} else {{
    v0 = idx_raw[(u64)(t_end - 3u) * 128ull + d];
    v1 = idx_raw[(u64)(t_end - 2u) * 128ull + d];
    v2 = idx_raw[(u64)(t_end - 1u) * 128ull + d];
  }}

  const double m = ((double)v0 + (double)v1 + (double)v2 + (double)v3) * 0.25;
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

  const u32 b = (u32)((pos0 + (i32)t_end) >> 2);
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

  if (k == 0u) {{
    float dead_v;
    if (pos0 == 0) {{
      const float r0 = idx_raw[d];
      s_red[d] = (double)r0 * (double)r0;
      BAR();
      if (d < 64u) s_red[d] += s_red[d + 64u]; BAR();
      if (d < 32u) s_red[d] += s_red[d + 32u]; BAR();
      if (d < 16u) s_red[d] += s_red[d + 16u]; BAR();
      if (d < 8u)  s_red[d] += s_red[d + 8u];  BAR();
      if (d < 4u)  s_red[d] += s_red[d + 4u];  BAR();
      if (d < 2u)  s_red[d] += s_red[d + 2u];  BAR();
      if (d == 0u) s_red[0] = qsa_rsqrt_f64((s_red[0] + s_red[1]) * (1.0 / 128.0) + {eps!r});
      BAR();
      float y = (float)((double)r0 * s_red[0] * (double)w_idx_k_norm[d]);
      if (d < 64u) y *= cos_tab[d & 31u];
      idx_dead[d] = y;
      dead_v = y;
    }} else {{
      dead_v = idx_dead[d];
    }}
    const u32 b_last = (u32)((pos0 + (i32)(t_first + (n_comp - 1u) * 4u)) >> 2);
    if ({max_blocks}u == 0u || (b_last + 1u) < {max_blocks}u) {{
      idx_pooled_bf16[(u64)(b_last + 1u) * 128ull + d] = f32_to_bf16_bits(dead_v);
    }}
    const u32 last_slot = (u32)((pos0 + (i32)nv - 1) & 3);
    const u32 t_s0 = (nv - 1u) - ((last_slot - 0u) & 3u);
    const u32 t_s1 = (nv - 1u) - ((last_slot - 1u) & 3u);
    const u32 t_s2 = (nv - 1u) - ((last_slot - 2u) & 3u);
    idx_tail[0u * 128u + d] = idx_raw[(u64)t_s0 * 128ull + d];
    idx_tail[1u * 128u + d] = idx_raw[(u64)t_s1 * 128ull + d];
    idx_tail[2u * 128u + d] = idx_raw[(u64)t_s2 * 128ull + d];
  }}
}}
"""


def qsa_indexer_tail_rollback_src(
  max_blocks: int = 0,
  kernel_name: Optional[str] = None,
) -> str:
  kname = kernel_name or (f"qsa_indexer_tail_rollback_mb{max_blocks}" if max_blocks > 0 else "qsa_indexer_tail_rollback")
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    u16* __restrict__ idx_pooled_bf16,
    float* __restrict__ idx_tail,
    const float* __restrict__ idx_dead,
    const float* __restrict__ snap_tail,
    const i32* __restrict__ params) {{
  const u32 d = tid();
  const i32 acc = params[0];
  const i32 spare_blk = params[1];
  idx_tail[0u * 128u + d] = snap_tail[((u64)acc * 3ull + 0ull) * 128ull + d];
  idx_tail[1u * 128u + d] = snap_tail[((u64)acc * 3ull + 1ull) * 128ull + d];
  idx_tail[2u * 128u + d] = snap_tail[((u64)acc * 3ull + 2ull) * 128ull + d];
  if (spare_blk >= 0 && ({max_blocks}u == 0u || (u32)spare_blk < {max_blocks}u)) {{
    idx_pooled_bf16[(u64)(u32)spare_blk * 128ull + d] = f32_to_bf16_bits(idx_dead[d]);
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
  __attribute__((shared)) double smem_d[4];
  __attribute__((shared)) float  s_row[128];

  const u32 idx  = wg_id();
  const u32 t    = idx >> 2;
  const u32 h    = idx & 3u;
  if (t >= {T}u) return;
  const u32 d    = tid();
  const u32 wave = d >> 5;
  const u32 lane = lane_id();
  const u64 off  = ((u64)t * 4ull + (u64)h) * 128ull;
  const float x  = q_idx_in[off + d];

  const double ws = wave_sum_f64((double)x * (double)x);
  if (lane == 0u) smem_d[wave] = ws;
  BAR();
  const double inv_rms = qsa_rsqrt_f64((smem_d[0] + smem_d[1] + smem_d[2] + smem_d[3]) * (1.0 / 128.0) + {eps!r});
  s_row[d] = x * (float)inv_rms * w_idx_q_norm[d];
  BAR();

  const i32 pos = positions[t];
  if (pos < 0) return;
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


# ---------------------------------------------------------------------------
# 3. Fused BF16 QSA Indexer Block-Score + Exact Top-512 Selection
#    - Zero-compute bypass when total_blocks <= 512 (n_kv <= 2048) -> < 10 us
#    - Coalesced Wave32 0-LDS scorer for T=1 decode (nq == 1)
#    - Head-parallel BF16 WMMA (<= 17 KB LDS = 3x+ occ) for nq >= 2
#    - 8-bit LDS-atomic radix selection + exact ascending block_id tie-break
#      + register-swizzle 512-element bitonic sort
# ---------------------------------------------------------------------------

def _swizzle_bitonic_512_c(width_expr: str) -> str:
  return rf"""
  i32 a = win_blk[2u * t], b = win_blk[2u * t + 1u];
  #define CSWAP_REG(va, vb, asc_flag) do {{ const i32 _mn = (va < vb) ? va : vb, _mx = (va < vb) ? vb : va; if (asc_flag) {{ va = _mn; vb = _mx; }} else {{ va = _mx; vb = _mn; }} }} while (0)
  #define CSWAP_SWIZ(v, m_val, asc_flag) do {{ const i32 _ov = shfl_xor_c_i32<m_val>(v); const bool _wm = (asc_flag) ^ ((lane & m_val) != 0u); const i32 _mn = (v < _ov) ? v : _ov, _mx = (v < _ov) ? _ov : v; v = _wm ? _mn : _mx; }} while (0)
  {{ const bool asc = ((2u * t) & 2u) == 0u; CSWAP_REG(a, b, asc); }}
  {{ const bool asc = ((2u * t) & 4u) == 0u; CSWAP_SWIZ(a, 1u, asc); CSWAP_SWIZ(b, 1u, asc); CSWAP_REG(a, b, asc); }}
  {{ const bool asc = ((2u * t) & 8u) == 0u; CSWAP_SWIZ(a, 2u, asc); CSWAP_SWIZ(b, 2u, asc); CSWAP_SWIZ(a, 1u, asc); CSWAP_SWIZ(b, 1u, asc); CSWAP_REG(a, b, asc); }}
  {{ const bool asc = ((2u * t) & 16u) == 0u; CSWAP_SWIZ(a, 4u, asc); CSWAP_SWIZ(b, 4u, asc); CSWAP_SWIZ(a, 2u, asc); CSWAP_SWIZ(b, 2u, asc); CSWAP_SWIZ(a, 1u, asc); CSWAP_SWIZ(b, 1u, asc); CSWAP_REG(a, b, asc); }}
  {{ const bool asc = ((2u * t) & 32u) == 0u; CSWAP_SWIZ(a, 8u, asc); CSWAP_SWIZ(b, 8u, asc); CSWAP_SWIZ(a, 4u, asc); CSWAP_SWIZ(b, 4u, asc); CSWAP_SWIZ(a, 2u, asc); CSWAP_SWIZ(b, 2u, asc); CSWAP_SWIZ(a, 1u, asc); CSWAP_SWIZ(b, 1u, asc); CSWAP_REG(a, b, asc); }}
  {{ const bool asc = ((2u * t) & 64u) == 0u; CSWAP_SWIZ(a, 16u, asc); CSWAP_SWIZ(b, 16u, asc); CSWAP_SWIZ(a, 8u, asc); CSWAP_SWIZ(b, 8u, asc); CSWAP_SWIZ(a, 4u, asc); CSWAP_SWIZ(b, 4u, asc); CSWAP_SWIZ(a, 2u, asc); CSWAP_SWIZ(b, 2u, asc); CSWAP_SWIZ(a, 1u, asc); CSWAP_SWIZ(b, 1u, asc); CSWAP_REG(a, b, asc); }}
  #pragma nounroll
  for (u32 k = 128u; k <= 512u; k <<= 1u) {{
    win_blk[2u * t] = a; win_blk[2u * t + 1u] = b; BAR();
    for (u32 j = k >> 1; j >= 64u; j >>= 1u) {{
      const u32 lo_mask = j - 1u;
      const u32 idx0 = ((t & ~lo_mask) << 1u) | (t & lo_mask);
      const u32 idx1 = idx0 | j;
      const bool asc = ((idx0 & k) == 0u);
      const i32 va = win_blk[idx0], vb = win_blk[idx1];
      if ((asc && va > vb) || (!asc && va < vb)) {{ win_blk[idx0] = vb; win_blk[idx1] = va; }}
      BAR();
    }}
    a = win_blk[2u * t]; b = win_blk[2u * t + 1u];
    const bool asc = ((2u * t) & k) == 0u;
    CSWAP_SWIZ(a, 16u, asc); CSWAP_SWIZ(b, 16u, asc);
    CSWAP_SWIZ(a, 8u, asc);  CSWAP_SWIZ(b, 8u, asc);
    CSWAP_SWIZ(a, 4u, asc);  CSWAP_SWIZ(b, 4u, asc);
    CSWAP_SWIZ(a, 2u, asc);  CSWAP_SWIZ(b, 2u, asc);
    CSWAP_SWIZ(a, 1u, asc);  CSWAP_SWIZ(b, 1u, asc);
    CSWAP_REG(a, b, asc);
  }}
  #undef CSWAP_REG
  #undef CSWAP_SWIZ
  const i32 b0 = ((i32)(2u * t) < ({width_expr}) && a != 0x7fffffff) ? a : -1;
  const i32 b1 = ((i32)(2u * t + 1u) < ({width_expr}) && b != 0x7fffffff) ? b : -1;
  selected_blocks[blk_out + 2u * t]      = b0;
  selected_blocks[blk_out + 2u * t + 1u] = b1;
  #pragma unroll
  for (u32 c = 0u; c < 4u; ++c) {{
    selected_ids[id_out + (2u * t) * 4u + c]      = (b0 >= 0 && b0 * 4 + (i32)c <= pq) ? (b0 * 4 + (i32)c) : -1;
    selected_ids[id_out + (2u * t + 1u) * 4u + c] = (b1 >= 0 && b1 * 4 + (i32)c <= pq) ? (b1 * 4 + (i32)c) : -1;
  }}
  if (({width_expr}) > 0 && (i32)t == ((({width_expr}) - 1) >> 1)) {{
    const i32 last_blk = ((({width_expr}) - 1) & 1) ? b1 : b0;
    const i32 tail_blk = pq >> 2;
    const i32 rem = (pq + 1) & 3;
    selected_counts[q] = (last_blk == tail_blk && rem != 0) ? ((({width_expr}) - 1) * 4 + rem) : (({width_expr}) * 4);
  }} else if (({width_expr}) == 0 && t == 0u) {{
    selected_counts[q] = 0;
  }}
"""


def qsa_indexer_fast_bypass_src(
  nq: int,
  kernel_name: Optional[str] = None,
) -> str:
  assert nq >= 1
  kname = kernel_name or f"qsa_indexer_fast_bypass_nq{nq}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    i32* __restrict__ selected_ids,
    i32* __restrict__ selected_blocks,
    i32* __restrict__ selected_counts,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  const u32 q = wg_id();
  if (q >= {nq}u) return;
  const u32 t = tid();
  const i32 pq = query_positions[q];
  const i32 total_blocks = total_blocks_dev[0];
  const i32 n_causal = (pq >= 0) ? ((pq >> 2) + 1) : 0;
  const i32 n_valid = (n_causal < total_blocks) ? n_causal : total_blocks;
  const i32 width = (n_valid < 512) ? n_valid : 512;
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


def qsa_indexer_bf16_decode_pass1_src(
  max_blocks: int,
  stripe_blocks: int,
  kernel_name: Optional[str] = None,
) -> str:
  assert max_blocks >= 1 and stripe_blocks >= 4 and stripe_blocks % 4 == 0
  n_stripes_rt = max(1, (max_blocks + stripe_blocks - 1) // stripe_blocks)
  kname = kernel_name or f"qsa_indexer_bf16_decode_pass1_mb{max_blocks}_sb{stripe_blocks}"
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ scores_out,
    const u16* __restrict__ idx_pooled_bf16,
    const u16* __restrict__ q_idx_bf16,
    const float* __restrict__ idx_dead,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  const i32 total_blocks = total_blocks_dev[0];
  if (total_blocks <= 512) return;
  const i32 pq = query_positions[0];
  const i32 tail_b = (pq >= 0) ? (pq >> 2) : -1;
  const i32 n_valid = (tail_b + 1 < total_blocks) ? (tail_b + 1) : total_blocks;
  if (n_valid <= 0) return;

  // Dynamic runtime stripe partitioning keeps all WGs active even when total_blocks << max_blocks
  const i32 n_valid4 = (n_valid + 3) >> 2;
  const i32 c_per_wg = (n_valid4 + {n_stripes_rt} - 1) / {n_stripes_rt};
  const i32 b_start = (i32)wg_id() * c_per_wg * 4;
  const i32 b_end_raw = b_start + c_per_wg * 4;
  const i32 b_end = (b_end_raw < n_valid) ? b_end_raw : n_valid;
  if (b_start >= b_end) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id();
  const u32x2 qb0 = *(const u32x2*)(q_idx_bf16 + 0u * 128u + lane * 4u);
  const u32x2 qb1 = *(const u32x2*)(q_idx_bf16 + 1u * 128u + lane * 4u);
  const u32x2 qb2 = *(const u32x2*)(q_idx_bf16 + 2u * 128u + lane * 4u);
  const u32x2 qb3 = *(const u32x2*)(q_idx_bf16 + 3u * 128u + lane * 4u);
  const float q0a = bf16_to_f32(qb0.x), q0b = bf16_to_f32(qb0.x >> 16), q0c = bf16_to_f32(qb0.y), q0d = bf16_to_f32(qb0.y >> 16);
  const float q1a = bf16_to_f32(qb1.x), q1b = bf16_to_f32(qb1.x >> 16), q1c = bf16_to_f32(qb1.y), q1d = bf16_to_f32(qb1.y >> 16);
  const float q2a = bf16_to_f32(qb2.x), q2b = bf16_to_f32(qb2.x >> 16), q2c = bf16_to_f32(qb2.y), q2d = bf16_to_f32(qb2.y >> 16);
  const float q3a = bf16_to_f32(qb3.x), q3b = bf16_to_f32(qb3.x >> 16), q3c = bf16_to_f32(qb3.y), q3d = bf16_to_f32(qb3.y >> 16);

  const bool has_tail = (pq >= 0) && (((pq + 1) & 3) != 0);
  float ds = 0.0f;
  if (has_tail && tail_b >= b_start && tail_b < b_end) {{
    const f32x4 dv = ld_f32x4(idx_dead + lane * 4u);
    const float dd0 = wave_sum(q0a*dv.x + q0b*dv.y + q0c*dv.z + q0d*dv.w);
    const float dd1 = wave_sum(q1a*dv.x + q1b*dv.y + q1c*dv.z + q1d*dv.w);
    const float dd2 = wave_sum(q2a*dv.x + q2b*dv.y + q2c*dv.z + q2d*dv.w);
    const float dd3 = wave_sum(q3a*dv.x + q3b*dv.y + q3c*dv.z + q3d*dv.w);
    ds = ((dd0 > 0.0f) ? dd0 : 0.0f) + ((dd1 > 0.0f) ? dd1 : 0.0f)
       + ((dd2 > 0.0f) ? dd2 : 0.0f) + ((dd3 > 0.0f) ? dd3 : 0.0f) + 1e9f;
  }}

  #pragma nounroll
  for (i32 b = b_start + (i32)wave; b < b_end; b += 4) {{
    const u32x2 kv = *(const u32x2*)(idx_pooled_bf16 + (u64)b * 128ull + lane * 4u);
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
      scores_out[b] = sc;
    }}
  }}
}}
"""


def qsa_indexer_bf16_wmma_dense_pass1_src(
  nq: int,
  max_blocks: int,
  n_stripes: int,
  stripe_blocks: int,
  kernel_name: Optional[str] = None,
  *, tiled: bool = False,
) -> str:
  assert nq >= 1 and n_stripes >= 1 and stripe_blocks >= 16 and stripe_blocks % 16 == 0
  q_tiles = (nq + 15) // 16
  kname = kernel_name or f"qsa_indexer_bf16_wmma_dense_pass1_nq{nq}_mb{max_blocks}_s{n_stripes}_sb{stripe_blocks}"
  offset_arg = ", const i32* __restrict__ row_offset" if tiled else ""
  offset_setup = "q_idx_bf16 += row_offset[0] * 512; query_positions += row_offset[0];" if tiled else ""
  assert not tiled or nq >= 16
  if nq <= 8:
    # Multi-query T=2..8 (and nq=1) fast path:
    # - 2-head-packed 16x16 WMMA (rows 0..7 = head 2h, rows 8..15 = head 2h+1 -> 0 wasted rows)
    # - 32-block shared-K tile loaded ONCE per tile across all nq queries (Ks[32*136] -> 2-way bank conflicts)
    # - Dynamic active-block stripe partitioning over [0, min(total_blocks, max_tail_b + 1))
    return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ scores_out,
    const u16* __restrict__ idx_pooled_bf16,
    const u16* __restrict__ q_idx_bf16,
    const float* __restrict__ idx_dead,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  __attribute__((shared)) i16   Ks[32 * 136];       // 8704 B (+8 pad -> 2-way bank conflicts)
  __attribute__((shared)) float w_part[4 * 128];    // 2048 B (4 waves x 8 queries x 16 blocks)
  __attribute__((shared)) i32   q_pos[8];           //   32 B
  __attribute__((shared)) float dead_score[8];      //   32 B
  __attribute__((shared)) i32   s_active_blks;      //    4 B
  __attribute__((shared)) u32   s_any_tail;         //    4 B

  const i32 total_blocks = total_blocks_dev[0];
  if (total_blocks <= 512) return;
  const u32 wgid = wg_id();
  const u32 st = wgid % {n_stripes}u;
  if ((wgid / {n_stripes}u) >= 1u) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id(), l16 = lane & 15u, half = lane >> 4;
  if (tidx == 0u) s_any_tail = 0u;
  if (tidx < 8u) {{
    const i32 pq = (tidx < {nq}u) ? query_positions[tidx] : -1;
    q_pos[tidx] = pq;
    dead_score[tidx] = 0.0f;
  }}
  BAR();
  if (tidx == 0u) {{
    i32 max_tb = -1;
    bool any_tail = false;
    #pragma unroll
    for (u32 q = 0u; q < {nq}u; ++q) {{
      const i32 pq = q_pos[q];
      if (pq >= 0) {{
        const i32 tb = pq >> 2;
        if (tb > max_tb) max_tb = tb;
        if (((pq + 1) & 3) != 0 && tb < total_blocks) any_tail = true;
      }}
    }}
    const i32 act = (max_tb + 1 < total_blocks) ? (max_tb + 1) : total_blocks;
    s_active_blks = (act > 0) ? act : 0;
    s_any_tail = any_tail ? 1u : 0u;
  }}
  BAR();

  const i32 active_blocks = s_active_blks;
  if (active_blocks <= 0) return;
  const i32 total_t16 = (active_blocks + 15) >> 4;
  const i32 t16_per_st = (total_t16 + {n_stripes} - 1) / {n_stripes};
  const i32 b_start = (i32)st * t16_per_st * 16;
  const i32 b_end_raw = b_start + t16_per_st * 16;
  const i32 b_end = (b_end_raw < active_blocks) ? b_end_raw : active_blocks;
  if (b_start >= b_end) return;

  if (s_any_tail != 0u) {{
    bool need_dead = false;
    #pragma unroll
    for (u32 q = 0u; q < {nq}u; ++q) {{
      const i32 pq = q_pos[q];
      if (pq >= 0 && (((pq + 1) & 3) != 0) && (pq >> 2) >= b_start && (pq >> 2) < b_end) need_dead = true;
    }}
    if (need_dead) {{
      const f32x4 dv = ld_f32x4(idx_dead + lane * 4u);
      float* s_dead_h = w_part;
      #pragma nounroll
      for (u32 qr = 0u; qr < {nq}u; ++qr) {{
        const i32 pq = q_pos[qr];
        if (pq >= 0 && (((pq + 1) & 3) != 0) && (pq >> 2) >= b_start && (pq >> 2) < b_end) {{
          const u32x2 qv = *(const u32x2*)(q_idx_bf16 + ((u64)qr * 4ull + (u64)wave) * 128ull + lane * 4u);
          const float dot = wave_sum(
              bf16_to_f32(qv.x) * dv.x + bf16_to_f32(qv.x >> 16) * dv.y
            + bf16_to_f32(qv.y) * dv.z + bf16_to_f32(qv.y >> 16) * dv.w);
          if (lane == 0u) s_dead_h[wave * 8u + qr] = (dot > 0.0f) ? dot : 0.0f;
        }}
      }}
      BAR();
      if (tidx < {nq}u) {{
        dead_score[tidx] = s_dead_h[tidx] + s_dead_h[8u + tidx] + s_dead_h[16u + tidx] + s_dead_h[24u + tidx] + 1e9f;
      }}
      BAR();
    }}
  }}

  bf16x16 aq[8];
  const u32 head_idx = (wave & 1u) * 2u + (l16 >> 3);
  const u32 q_row    = l16 & 7u;
  if (q_row < {nq}u) {{
    const u16* qp = q_idx_bf16 + ((u64)q_row * 4ull + (u64)head_idx) * 128ull;
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) __builtin_memcpy(&aq[ks], qp + ks * 16u, 32);
  }} else {{
    const bf16x16 z = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) aq[ks] = z;
  }}

  const u32 k_half = wave >> 1;
  #pragma nounroll
  for (i32 b0 = b_start; b0 < b_end; b0 += 32) {{
    #pragma nounroll
    for (u32 k = 0u; k < 4u; ++k) {{
      const u32 e = tidx + k * 128u;
      const u32 bi = e >> 4, k8 = (e & 15u) * 8u;
      u32x4 v = {{0,0,0,0}};
      if (b0 + (i32)bi < b_end) __builtin_memcpy(&v, idx_pooled_bf16 + (u64)(b0 + (i32)bi) * 128ull + k8, 16);
      __builtin_memcpy(Ks + bi * 136u + k8, &v, 16);
    }}
    BAR();

    f32x8 acc = {{0,0,0,0,0,0,0,0}};
    const i16* k_base = Ks + (k_half * 16u + l16) * 136u;
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) {{
      bf16x16 bk;
      __builtin_memcpy(&bk, k_base + ks * 16u, 32);
      acc = wmma_bf16_f32(aq[ks], bk, acc);
    }}
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {{
      const u32 qr = 2u * i + half;
      if (qr < {nq}u) {{
        const float a0 = (acc[i] > 0.0f) ? acc[i] : 0.0f;
        const float a1 = (acc[i + 4u] > 0.0f) ? acc[i + 4u] : 0.0f;
        w_part[wave * 128u + qr * 16u + l16] = a0 + a1;
      }}
    }}
    BAR();

    #pragma unroll
    for (u32 k = 0u; k < 2u; ++k) {{
      const u32 qr = tidx >> 4;
      const u32 bi = k * 16u + (tidx & 15u);
      const i32 b = b0 + (i32)bi;
      if (qr < {nq}u && b < b_end) {{
        const i32 pq = q_pos[qr];
        const i32 tail_b = (pq >= 0) ? (pq >> 2) : -1;
        const u32 wp_off = k * 256u + tidx;
        float sc = w_part[wp_off] + w_part[128u + wp_off];
        if (b > tail_b) sc = -1e30f;
        else if (b == tail_b && pq >= 0 && (((pq + 1) & 3) != 0)) sc = dead_score[qr];
        scores_out[(u64)qr * {max_blocks}ull + (u64)b] = sc;
      }}
    }}
  }}
}}
"""

  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ scores_out,
    const u16* __restrict__ idx_pooled_bf16,
    const u16* __restrict__ q_idx_bf16,
    const float* __restrict__ idx_dead,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev{offset_arg}) {{
  {offset_setup}
  __attribute__((shared)) i16   Ks[16 * 136];       // 4352 B (+8 pad -> 2-way bank conflicts)
  __attribute__((shared)) float w_part[4 * 256];    // 4096 B
  __attribute__((shared)) i32   q_pos[16];          //   64 B
  __attribute__((shared)) float dead_score[16];     //   64 B
  __attribute__((shared)) i32   s_active_blks;      //    4 B
  __attribute__((shared)) u32   s_any_tail;         //    4 B

  const i32 total_blocks = total_blocks_dev[0];
  if (total_blocks <= 512) return;
  const u32 wgid = wg_id();
  const u32 qt   = wgid / {n_stripes}u;
  const u32 st   = wgid % {n_stripes}u;
  if (qt >= {q_tiles}u) return;

  const u32 q0   = qt * 16u;
  const u32 nq_t = ({nq}u - q0) < 16u ? ({nq}u - q0) : 16u;
  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id(), l16 = lane & 15u, half = lane >> 4;

  if (tidx == 0u) s_any_tail = 0u;
  if (tidx < 16u) {{
    const i32 pq = (tidx < nq_t) ? query_positions[q0 + tidx] : -1;
    q_pos[tidx] = pq;
    dead_score[tidx] = 0.0f;
  }}
  BAR();
  if (tidx == 0u) {{
    i32 max_tb = -1;
    bool any_t = false;
    #pragma unroll
    for (u32 q = 0u; q < 16u; ++q) {{
      const i32 pq = q_pos[q];
      if (pq >= 0) {{
        const i32 tb = pq >> 2;
        if (tb > max_tb) max_tb = tb;
        if (((pq + 1) & 3) != 0 && tb < total_blocks) any_t = true;
      }}
    }}
    const i32 act = (max_tb + 1 < total_blocks) ? (max_tb + 1) : total_blocks;
    s_active_blks = (act > 0) ? act : 0;
    s_any_tail = any_t ? 1u : 0u;
  }}
  BAR();

  const i32 active_blocks = s_active_blks;
  if (active_blocks <= 0) return;
  const i32 total_t16 = (active_blocks + 15) >> 4;
  const i32 t16_per_st = (total_t16 + {n_stripes} - 1) / {n_stripes};
  const i32 b_start = (i32)st * t16_per_st * 16;
  const i32 b_end_raw = b_start + t16_per_st * 16;
  const i32 b_end = (b_end_raw < active_blocks) ? b_end_raw : active_blocks;
  if (b_start >= b_end) return;

  if (s_any_tail != 0u) {{
    bool need_dead = false;
    #pragma unroll
    for (u32 q = 0u; q < 16u; ++q) {{
      const i32 pq = q_pos[q];
      if (pq >= 0 && (((pq + 1) & 3) != 0) && (pq >> 2) >= b_start && (pq >> 2) < b_end) need_dead = true;
    }}
    if (need_dead) {{
      const f32x4 dv = ld_f32x4(idx_dead + lane * 4u);
      float* s_dead_h = w_part;
      #pragma nounroll
      for (u32 qr = 0u; qr < nq_t; ++qr) {{
        const i32 pq = q_pos[qr];
        if (pq >= 0 && (((pq + 1) & 3) != 0) && (pq >> 2) >= b_start && (pq >> 2) < b_end) {{
          const u32x2 qv = *(const u32x2*)(q_idx_bf16 + ((u64)(q0 + qr) * 4ull + (u64)wave) * 128ull + lane * 4u);
          const float dot = wave_sum(
              bf16_to_f32(qv.x) * dv.x + bf16_to_f32(qv.x >> 16) * dv.y
            + bf16_to_f32(qv.y) * dv.z + bf16_to_f32(qv.y >> 16) * dv.w);
          if (lane == 0u) s_dead_h[wave * 16u + qr] = (dot > 0.0f) ? dot : 0.0f;
        }}
      }}
      BAR();
      if (tidx < nq_t) {{
        dead_score[tidx] = s_dead_h[tidx] + s_dead_h[16u + tidx] + s_dead_h[32u + tidx] + s_dead_h[48u + tidx] + 1e9f;
      }}
      BAR();
    }}
  }}

  bf16x16 aq[8];
  if (l16 < nq_t) {{
    const u16* qp = q_idx_bf16 + ((u64)(q0 + l16) * 4ull + (u64)wave) * 128ull;
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) __builtin_memcpy(&aq[ks], qp + ks * 16u, 32);
  }} else {{
    const bf16x16 z = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) aq[ks] = z;
  }}

  #pragma nounroll
  for (i32 b0 = b_start; b0 < b_end; b0 += 16) {{
    const u32 nb = (u32)((b_end - b0) < 16 ? (b_end - b0) : 16);
    #pragma nounroll
    for (u32 k = 0u; k < 2u; ++k) {{
      const u32 e = tidx + k * 128u;
      const u32 bi = e >> 4, k8 = (e & 15u) * 8u;
      u32x4 v = {{0,0,0,0}};
      if (bi < nb) __builtin_memcpy(&v, idx_pooled_bf16 + (u64)(b0 + (i32)bi) * 128ull + k8, 16);
      __builtin_memcpy(Ks + bi * 136u + k8, &v, 16);
    }}
    BAR();

    f32x8 acc = {{0,0,0,0,0,0,0,0}};
    #pragma unroll
    for (u32 ks = 0u; ks < 8u; ++ks) {{
      bf16x16 bk;
      __builtin_memcpy(&bk, Ks + l16 * 136u + ks * 16u, 32);
      acc = wmma_bf16_f32(aq[ks], bk, acc);
    }}
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 qr = 2u * i + half;
      const float v = acc[i];
      w_part[wave * 256u + qr * 16u + l16] = (v > 0.0f) ? v : 0.0f;
    }}
    BAR();

    #pragma unroll
    for (u32 k = 0u; k < 2u; ++k) {{
      const u32 e = tidx + k * 128u;
      const u32 qr = e >> 4, bi = e & 15u;
      if (qr < nq_t && bi < nb) {{
        const i32 b = b0 + (i32)bi;
        const i32 pq = q_pos[qr];
        const i32 tail_b = (pq >= 0) ? (pq >> 2) : -1;
        float sc = w_part[e] + w_part[256u + e] + w_part[512u + e] + w_part[768u + e];
        if (b > tail_b) sc = -1e30f;
        else if (b == tail_b && pq >= 0 && (((pq + 1) & 3) != 0)) sc = dead_score[qr];
        scores_out[(u64)(q0 + qr) * {max_blocks}ull + (u64)b] = sc;
      }}
    }}
  }}
}}
"""


def _indexer_pass2_body_c(
  *,
  is_cand: bool,
  n_total_expr: str,
  n_bound_expr: str,
  vec4_aligned: bool,
) -> str:
  """Shared Pass-2 top-512 C++ selection body (10-bit Pass 0 + wave-ballot coalescing + LDS boundary compaction)."""
  if is_cand:
    load_pass0 = rf"""
  for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
    const u32 i = base + t;
    const bool in_r = (i < {n_total_expr});
    const i32 blk = in_r ? cand_blocks[in_base + i] : -1;
    const bool p = (blk >= 0);
    const u32 bin = p ? (idx_coarse_bin(order_key_f32(cand_scores[in_base + i]))) : 0u;
    idx_hist_add_w32(s_hist, p, bin, lane);
  }}"""
    elem_decl = r"const i32 blk = in_r ? cand_blocks[in_base + i] : -1; const bool v_ok = (blk >= 0); const float sc_v = v_ok ? cand_scores[in_base + i] : -1e30f; const u32 k = v_ok ? order_key_f32(sc_v) : 0u; const u32 bid = v_ok ? (u32)blk : 0u;"
  else:
    if vec4_aligned:
      load_pass0 = rf"""
  const u32 n4 = ({n_total_expr}) >> 2;
  for (u32 base4 = 0u; base4 < n4; base4 += 256u) {{
    const u32 i4 = base4 + t;
    const bool in4 = (i4 < n4);
    u32 b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    if (in4) {{
      const f32x4 sv = ld_f32x4(sc_row + i4 * 4u);
      b0 = idx_coarse_bin(order_key_f32(sv.x)); b1 = idx_coarse_bin(order_key_f32(sv.y));
      b2 = idx_coarse_bin(order_key_f32(sv.z)); b3 = idx_coarse_bin(order_key_f32(sv.w));
    }}
    const u32 act = __builtin_amdgcn_ballot_w32(in4);
    if (act != 0u) {{
      const bool all4 = in4 && (b0 == b1) && (b0 == b2) && (b0 == b3);
      if (__builtin_amdgcn_ballot_w32(all4) == act) {{
        const u32 fl = (u32)__builtin_ctz(act);
        const u32 r0 = read_lane_u32(b0, fl);
        if (__builtin_amdgcn_ballot_w32(all4 && (b0 == r0)) == act) {{
          if (lane == fl) __atomic_fetch_add(&s_hist[r0], 4u * (u32)__builtin_popcount(act), __ATOMIC_RELAXED);
        }} else if (in4) {{
          __atomic_fetch_add(&s_hist[b0], 4u, __ATOMIC_RELAXED);
        }}
      }} else if (in4) {{
        __atomic_fetch_add(&s_hist[b0], 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&s_hist[b1], 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&s_hist[b2], 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&s_hist[b3], 1u, __ATOMIC_RELAXED);
      }}
    }}
  }}
  {{
    const u32 rem_i = (n4 << 2) + t;
    const bool has_rem = rem_i < ({n_total_expr});
    const u32 bin = has_rem ? (idx_coarse_bin(order_key_f32(sc_row[rem_i]))) : 0u;
    idx_hist_add_w32(s_hist, has_rem, bin, lane);
  }}"""
    else:
      load_pass0 = rf"""
  for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
    const u32 i = base + t;
    const bool in_r = (i < {n_total_expr});
    const u32 bin = in_r ? (idx_coarse_bin(order_key_f32(sc_row[i]))) : 0u;
    idx_hist_add_w32(s_hist, in_r, bin, lane);
  }}"""
    elem_decl = r"const bool v_ok = in_r; const float sc_v = v_ok ? sc_row[i] : -1e30f; const u32 k = v_ok ? order_key_f32(sc_v) : 0u; const u32 bid = i;"

  return rf"""
  #pragma unroll
  for (u32 j = 0u; j < 4u; ++j) s_hist[t + j * 256u] = 0u;
  win_blk[t] = 0x7fffffff;
  win_blk[t + 256u] = 0x7fffffff;
  BAR();

  {load_pass0}
  BAR();
  {{
    u32 ob = 0u, oe = 0u, oc = 0u;
    if (idx_scan1024_desc(s_hist, t, wave, lane, s_wsum, (u32)width, ob, oe, oc)) {{
      s_found_bin = ob; s_found_exc = oe; s_found_cnt = oc;
    }}
  }}
  BAR();

  // Use five mantissa bits for the common range. Edge bins can span
  // several exponents, so refine them against the entire 32-bit key.
  const bool edge_bin = s_found_bin == 0u || s_found_bin == 1023u;
  const u32 thr_hi = edge_bin ? 0u : (0xb8000000u + (s_found_bin << 18));
  const u32 coarse_mask = edge_bin ? 0u : 0xfffc0000u;
  const u32 cgt_hi = edge_bin ? 0u : s_found_exc;
  const u32 ceq_hi = s_found_cnt;

  if (!edge_bin && cgt_hi + ceq_hi == (u32)width) {{
    u32 cnt = 0u;
    for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
      const u32 i = base + t;
      const bool in_r = (i < {n_total_expr});
      {elem_decl}
      if (v_ok && ((k & coarse_mask) >= thr_hi)) ++cnt;
    }}
    const u32 wc = wave_inc_scan_u32(cnt, lane);
    if (lane == 31u) s_wsum[wave] = wc;
    BAR();
    u32 pc = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) pc += s_wsum[w]; }}
    u32 pos = pc + wc - cnt;
    for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
      const u32 i = base + t;
      const bool in_r = (i < {n_total_expr});
      {elem_decl}
      if (v_ok && ((k & coarse_mask) >= thr_hi)) win_blk[pos++] = (i32)bid;
    }}
  }} else if (!edge_bin && ceq_hi <= 1024u) {{
    u32 gt = 0u, eq = 0u;
    for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
      const u32 i = base + t;
      const bool in_r = (i < {n_total_expr});
      {elem_decl}
      if (v_ok) {{
        const u32 top = k & coarse_mask;
        if (top > thr_hi) ++gt;
        else if (top == thr_hi) ++eq;
      }}
    }}
    const u32 wgt = wave_inc_scan_u32(gt, lane), weq = wave_inc_scan_u32(eq, lane);
    if (lane == 31u) {{ s_wsum[wave] = wgt; s_wsum2[wave] = weq; }}
    BAR();
    u32 pgt = 0u, peq = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) {{ pgt += s_wsum[w]; peq += s_wsum2[w]; }} }}
    u32 p_gt = pgt + wgt - gt, p_eq = peq + weq - eq;
    for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
      const u32 i = base + t;
      const bool in_r = (i < {n_total_expr});
      {elem_decl}
      if (v_ok) {{
        const u32 top = k & coarse_mask;
        if (top > thr_hi) win_blk[p_gt++] = (i32)bid;
        else if (top == thr_hi) {{ bnd_key[p_eq] = k; bnd_id[p_eq] = (i32)bid; ++p_eq; }}
      }}
    }}
    BAR();

    u32 thr = thr_hi, mask = coarse_mask, need = (u32)width - cgt_hi;
    #pragma nounroll
    for (u32 pass = edge_bin ? 0u : 2u; pass < 4u; ++pass) {{
      const u32 sh = edge_bin ? (3u - pass) * 8u : (3u - pass) * 9u;
      const u32 m = edge_bin ? 0xffu : 0x1ffu;
      for (u32 j_base = 0u; j_base < ceq_hi; j_base += 256u) {{
        const u32 j = j_base + t;
        const bool in_j = (j < ceq_hi);
        const u32 k = in_j ? bnd_key[j] : 0u;
        const bool p = in_j && ((k & mask) == thr);
        idx_hist_add_w32(s_hist, p, p ? ((k >> sh) & m) : 0u, lane);
      }}
      BAR();
      u32 ob = 0u, oe = 0u, oc = 0u;
      if (idx_scan1024_desc(s_hist, t, wave, lane, s_wsum, need, ob, oe, oc)) {{
        s_found_bin = ob; s_found_exc = oe; s_found_cnt = oc;
      }}
      BAR();
      thr  |= (s_found_bin << sh);
      mask |= (m << sh);
      need -= s_found_exc;
    }}

    u32 lgt = 0u, leq = 0u;
    for (u32 j_base = 0u; j_base < ceq_hi; j_base += 256u) {{
      const u32 j = j_base + t;
      if (j < ceq_hi) {{
        const u32 k = bnd_key[j];
        if (k > thr) ++lgt;
        else if (k == thr) ++leq;
      }}
    }}
    const u32 wlgt = wave_inc_scan_u32(lgt, lane), wleq = wave_inc_scan_u32(leq, lane);
    if (lane == 31u) {{ s_wsum[wave] = wlgt; s_wsum2[wave] = wleq; }}
    BAR();
    u32 plgt = 0u, pleq = 0u, tot_lgt = 0u, tot_leq = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {{
      if (w < wave) {{ plgt += s_wsum[w]; pleq += s_wsum2[w]; }}
      tot_lgt += s_wsum[w]; tot_leq += s_wsum2[w];
    }}
    if (t == 0u) {{ s_cgt = tot_lgt; s_ceq = tot_leq; }}
    BAR();

    const u32 rem_need = (u32)width - cgt_hi;
    if (s_cgt + s_ceq <= rem_need) {{
      u32 pos = cgt_hi + (plgt + wlgt - lgt) + (pleq + wleq - leq);
      for (u32 j_base = 0u; j_base < ceq_hi; j_base += 256u) {{
        const u32 j = j_base + t;
        if (j < ceq_hi && bnd_key[j] >= thr) win_blk[pos++] = bnd_id[j];
      }}
    }} else {{
      u32 b_thr = 0u, b_mask = 0u, b_need = rem_need - s_cgt;
      #pragma nounroll
      for (u32 pass = 0u; pass < 3u; ++pass) {{
        if (pass == 0u && (u32)({n_bound_expr}) <= (1u << 20)) continue;
        const u32 sh = 20u - pass * 10u;
        for (u32 j_base = 0u; j_base < ceq_hi; j_base += 256u) {{
          const u32 j = j_base + t;
          const bool in_j = (j < ceq_hi);
          const u32 bid = in_j ? (u32)bnd_id[j] : 0u;
          const bool p = in_j && (bnd_key[j] == thr) && ((bid & b_mask) == b_thr);
          idx_hist_add_w32(s_hist, p, p ? ((bid >> sh) & 0x3ffu) : 0u, lane);
        }}
        BAR();
        u32 ob = 0u, oe = 0u;
        if (idx_scan1024_asc(s_hist, t, wave, lane, s_wsum, b_need, ob, oe)) {{
          s_found_bin = ob; s_found_exc = oe;
        }}
        BAR();
        b_thr  |= (s_found_bin << sh);
        b_mask |= (0x3ffu << sh);
        b_need -= s_found_exc;
      }}
      u32 keep = 0u;
      for (u32 j_base = 0u; j_base < ceq_hi; j_base += 256u) {{
        const u32 j = j_base + t;
        if (j < ceq_hi) {{
          const u32 k = bnd_key[j];
          if (k > thr || (k == thr && (u32)bnd_id[j] <= b_thr)) ++keep;
        }}
      }}
      const u32 wk = wave_inc_scan_u32(keep, lane);
      if (lane == 31u) s_wsum[wave] = wk;
      BAR();
      u32 pk = 0u;
      #pragma unroll
      for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) pk += s_wsum[w]; }}
      u32 pos = cgt_hi + pk + wk - keep;
      for (u32 j_base = 0u; j_base < ceq_hi; j_base += 256u) {{
        const u32 j = j_base + t;
        if (j < ceq_hi) {{
          const u32 k = bnd_key[j];
          if (k > thr || (k == thr && (u32)bnd_id[j] <= b_thr)) win_blk[pos++] = bnd_id[j];
        }}
      }}
    }}
  }} else {{
    u32 thr = thr_hi, mask = coarse_mask, need = (u32)width - cgt_hi;
    #pragma nounroll
    for (u32 pass = edge_bin ? 0u : 2u; pass < 4u; ++pass) {{
      const u32 sh = edge_bin ? (3u - pass) * 8u : (3u - pass) * 9u;
      const u32 m = edge_bin ? 0xffu : 0x1ffu;
      for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
        const u32 i = base + t;
        const bool in_r = (i < {n_total_expr});
        {elem_decl}
        const bool p = v_ok && ((k & mask) == thr);
        idx_hist_add_w32(s_hist, p, p ? ((k >> sh) & m) : 0u, lane);
      }}
      BAR();
      u32 ob = 0u, oe = 0u, oc = 0u;
      if (idx_scan1024_desc(s_hist, t, wave, lane, s_wsum, need, ob, oe, oc)) {{
        s_found_bin = ob; s_found_exc = oe; s_found_cnt = oc;
      }}
      BAR();
      thr  |= (s_found_bin << sh);
      mask |= (m << sh);
      need -= s_found_exc;
    }}

    u32 gt = 0u, eq = 0u;
    for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
      const u32 i = base + t;
      const bool in_r = (i < {n_total_expr});
      {elem_decl}
      if (v_ok) {{
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
      }}
    }}
    const u32 wgt = wave_inc_scan_u32(gt, lane), weq = wave_inc_scan_u32(eq, lane);
    if (lane == 31u) {{ s_wsum[wave] = wgt; s_wsum2[wave] = weq; }}
    BAR();
    u32 pgt = 0u, peq = 0u, tot_gt = 0u, tot_eq = 0u;
    #pragma unroll
    for (u32 w = 0u; w < 8u; ++w) {{
      if (w < wave) {{ pgt += s_wsum[w]; peq += s_wsum2[w]; }}
      tot_gt += s_wsum[w]; tot_eq += s_wsum2[w];
    }}
    if (t == 0u) {{ s_cgt = tot_gt; s_ceq = tot_eq; }}
    BAR();

    if (s_cgt + s_ceq <= (u32)width) {{
      u32 pos = (pgt + wgt - gt) + (peq + weq - eq);
      for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
        const u32 i = base + t;
        const bool in_r = (i < {n_total_expr});
        {elem_decl}
        if (v_ok && k >= thr) win_blk[pos++] = (i32)bid;
      }}
    }} else {{
      u32 b_thr = 0u, b_mask = 0u, b_need = (u32)width - s_cgt;
      #pragma nounroll
      for (u32 pass = 0u; pass < 3u; ++pass) {{
        if (pass == 0u && (u32)({n_bound_expr}) <= (1u << 20)) continue;
        const u32 sh = 20u - pass * 10u;
        for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
          const u32 i = base + t;
          const bool in_r = (i < {n_total_expr});
          {elem_decl}
          const bool p = v_ok && (k == thr) && ((bid & b_mask) == b_thr);
          idx_hist_add_w32(s_hist, p, p ? ((bid >> sh) & 0x3ffu) : 0u, lane);
        }}
        BAR();
        u32 ob = 0u, oe = 0u;
        if (idx_scan1024_asc(s_hist, t, wave, lane, s_wsum, b_need, ob, oe)) {{
          s_found_bin = ob; s_found_exc = oe;
        }}
        BAR();
        b_thr  |= (s_found_bin << sh);
        b_mask |= (0x3ffu << sh);
        b_need -= s_found_exc;
      }}
      u32 keep = 0u;
      for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
        const u32 i = base + t;
        const bool in_r = (i < {n_total_expr});
        {elem_decl}
        if (v_ok && (k > thr || (k == thr && bid <= b_thr))) ++keep;
      }}
      const u32 wk = wave_inc_scan_u32(keep, lane);
      if (lane == 31u) s_wsum[wave] = wk;
      BAR();
      u32 pk = 0u;
      #pragma unroll
      for (u32 w = 0u; w < 8u; ++w) {{ if (w < wave) pk += s_wsum[w]; }}
      u32 pos = pk + wk - keep;
      for (u32 base = 0u; base < {n_total_expr}; base += 256u) {{
        const u32 i = base + t;
        const bool in_r = (i < {n_total_expr});
        {elem_decl}
        if (v_ok && (k > thr || (k == thr && bid <= b_thr))) win_blk[pos++] = (i32)bid;
      }}
    }}
  }}
  BAR();
  {_swizzle_bitonic_512_c("width")}
"""


def qsa_indexer_bf16_dense_topk_pass2_src(
  nq: int,
  max_blocks: int,
  kernel_name: Optional[str] = None,
  *, tiled: bool = False,
) -> str:
  assert nq >= 1 and max_blocks >= 1
  kname = kernel_name or f"qsa_indexer_bf16_dense_topk_pass2_nq{nq}_mb{max_blocks}"
  offset_arg = ", const i32* __restrict__ row_offset" if tiled else ""
  offset_setup = """const u32 start = row_offset[0];
  selected_ids += start * 2048u;
  selected_blocks += start * 512u;
  selected_counts += start;
  query_positions += start;""" if tiled else ""
  body = _indexer_pass2_body_c(
    is_cand=False,
    n_total_expr="(u32)n_valid",
    n_bound_expr="n_valid",
    vec4_aligned=((max_blocks % 4) == 0),
  )
  return _QSA_IDX_HEADER + rf"""
KERNEL({kname}, 256)(
    i32* __restrict__ selected_ids,
    i32* __restrict__ selected_blocks,
    i32* __restrict__ selected_counts,
    const float* __restrict__ scores_in,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev{offset_arg}) {{
  {offset_setup}
  __attribute__((shared)) u32 s_hist[1024];
  __attribute__((shared)) u32 bnd_key[1024];
  __attribute__((shared)) i32 bnd_id[1024];
  __attribute__((shared)) i32 win_blk[512];
  __attribute__((shared)) u32 s_wsum[8];
  __attribute__((shared)) u32 s_wsum2[8];
  __attribute__((shared)) u32 s_found_bin;
  __attribute__((shared)) u32 s_found_exc;
  __attribute__((shared)) u32 s_found_cnt;
  __attribute__((shared)) u32 s_cgt;
  __attribute__((shared)) u32 s_ceq;

  const u32 q = wg_id();
  if (q >= {nq}u) return;
  const u32 t = tid(), wave = t >> 5, lane = lane_id();
  const i32 pq = query_positions[q];
  const i32 total_blocks = total_blocks_dev[0];
  const i32 n_causal = (pq >= 0) ? ((pq >> 2) + 1) : 0;
  const i32 n_valid = (n_causal < total_blocks) ? n_causal : total_blocks;
  const i32 width = (n_valid < 512) ? n_valid : 512;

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

  const float* sc_row = scores_in + (u64)q * {max_blocks}ull;
{body}
}}
"""


def qsa_indexer_bf16_wmma_pass1_src(
  nq: int,
  n_stripes: int,
  stripe_blocks: int = 4096,
  kernel_name: Optional[str] = None,
) -> str:
  assert nq >= 1 and n_stripes >= 1 and stripe_blocks >= 512 and stripe_blocks % 16 == 0
  q_tiles = (nq + 15) // 16
  kname = kernel_name or f"qsa_indexer_bf16_wmma_pass1_nq{nq}_s{n_stripes}_sb{stripe_blocks}"
  return _QSA_IDX_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ cand_scores,
    i32* __restrict__ cand_blocks,
    const u16* __restrict__ idx_pooled_bf16,
    const u16* __restrict__ q_idx_bf16,
    const float* __restrict__ idx_dead,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  // <= 14.1 KB LDS <= 17 KB -> 3x WG occupancy + VGPR <= 85 (vs 169 baseline)!
  __attribute__((shared)) i16   Ks[16 * 136];       // 4352 B (+8 pad -> 2-way bank conflicts)
  __attribute__((shared)) float w_part[4 * 256];    // 4096 B
  __attribute__((shared)) float merge_sc[544];      // 2176 B
  __attribute__((shared)) i32   merge_id[544];      // 2176 B
  __attribute__((shared)) u32   s_hist[256];        // 1024 B
  __attribute__((shared)) u32   s_wsum[4];          //   16 B
  __attribute__((shared)) u32   s_wsum2[4];         //   16 B
  __attribute__((shared)) u32   min_key[16];        //   64 B
  __attribute__((shared)) i32   q_pos[16];          //   64 B
  __attribute__((shared)) float dead_score[16];     //   64 B
  __attribute__((shared)) u32   s_found_bin;
  __attribute__((shared)) u32   s_found_exc;
  __attribute__((shared)) u32   s_cgt;
  __attribute__((shared)) u32   s_ceq;
  __attribute__((shared)) u32   s_any_tail;
  __attribute__((shared)) i32   s_active_blks;
  __attribute__((shared)) u32   s_tile_mx;

  const i32 total_blocks = total_blocks_dev[0];
  if (total_blocks <= 512) return;

  const u32 wgid = wg_id();
  const u32 qt   = wgid / {n_stripes}u;
  const u32 st   = wgid % {n_stripes}u;
  if (qt >= {q_tiles}u) return;

  const u32 q0   = qt * 16u;
  const u32 nq_t = ({nq}u - q0) < 16u ? ({nq}u - q0) : 16u;
  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id(), l16 = lane & 15u, half = lane >> 4;

  s_hist[tidx] = 0u;
  s_hist[tidx + 128u] = 0u;
  if (tidx < 16u) {{
    const i32 pq = (tidx < nq_t) ? query_positions[q0 + tidx] : -1;
    q_pos[tidx] = pq;
    min_key[tidx] = 0u;
    dead_score[tidx] = 0.0f;
  }}
  BAR();
  if (tidx == 0u) {{
    i32 max_tb = -1;
    #pragma unroll
    for (u32 q = 0u; q < 16u; ++q) {{
      const i32 pq = q_pos[q];
      if (pq >= 0 && (pq >> 2) > max_tb) max_tb = (pq >> 2);
    }}
    const i32 act = (max_tb + 1 < total_blocks) ? (max_tb + 1) : total_blocks;
    s_active_blks = (act > 0) ? act : 0;
  }}
  BAR();

  const i32 active_blocks = s_active_blks;
  const i32 total_t16 = (active_blocks + 15) >> 4;
  const i32 t16_per_st = (total_t16 + {n_stripes} - 1) / {n_stripes};
  const i32 b_start = (i32)st * t16_per_st * 16;
  const i32 b_end_raw = b_start + t16_per_st * 16;
  const i32 b_end = (b_end_raw < active_blocks) ? b_end_raw : active_blocks;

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

  if (tidx == 0u) {{
    u32 any_t = 0u;
    #pragma unroll
    for (u32 q = 0u; q < 16u; ++q) {{
      const i32 pq = q_pos[q];
      if (pq >= 0 && (((pq + 1) & 3) != 0) && (pq >> 2) >= b_start && (pq >> 2) < b_end) any_t = 1u;
    }}
    s_any_tail = any_t;
  }}
  BAR();

  if (s_any_tail != 0u) {{
    const f32x4 dv = ld_f32x4(idx_dead + lane * 4u);
    float* s_dead_h = w_part;
    #pragma nounroll
    for (u32 qr = 0u; qr < nq_t; ++qr) {{
      const i32 pq = q_pos[qr];
      if (pq >= 0 && (((pq + 1) & 3) != 0) && (pq >> 2) >= b_start && (pq >> 2) < b_end) {{
        const u32x2 qv = *(const u32x2*)(q_idx_bf16 + ((u64)(q0 + qr) * 4ull + (u64)wave) * 128ull + lane * 4u);
        const float dot = wave_sum(
            bf16_to_f32(qv.x) * dv.x + bf16_to_f32(qv.x >> 16) * dv.y
          + bf16_to_f32(qv.y) * dv.z + bf16_to_f32(qv.y >> 16) * dv.w);
        if (lane == 0u) s_dead_h[wave * 16u + qr] = (dot > 0.0f) ? dot : 0.0f;
      }}
    }}
    BAR();
    if (tidx < nq_t) {{
      dead_score[tidx] = s_dead_h[tidx] + s_dead_h[16u + tidx] + s_dead_h[32u + tidx] + s_dead_h[48u + tidx] + 1e9f;
    }}
    BAR();
  }}

  // Phase 1: first <= 512 blocks of stripe write straight to cand_scores/cand_blocks (0 per-query BARs!)
  const i32 p1_end = (b_start + 512 < b_end) ? (b_start + 512) : b_end;
  {{
    const u16* qp = q_idx_bf16 + ((u64)(q0 + l16) * 4ull + (u64)wave) * 128ull;
    #pragma nounroll
    for (i32 b0 = b_start; b0 < p1_end; b0 += 16) {{
      const u32 nb = (u32)((p1_end - b0) < 16 ? (p1_end - b0) : 16);
      #pragma nounroll
      for (u32 k = 0u; k < 2u; ++k) {{
        const u32 e = tidx + k * 128u;
        const u32 bi = e >> 4, k8 = (e & 15u) * 8u;
        u32x4 v = {{0,0,0,0}};
        if (bi < nb) __builtin_memcpy(&v, idx_pooled_bf16 + (u64)(b0 + (i32)bi) * 128ull + k8, 16);
        __builtin_memcpy(Ks + bi * 136u + k8, &v, 16);
      }}
      BAR();
      f32x8 acc = {{0,0,0,0,0,0,0,0}};
      #pragma nounroll
      for (u32 ks = 0u; ks < 8u; ++ks) {{
        bf16x16 aq = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}, bk;
        if (l16 < nq_t) __builtin_memcpy(&aq, qp + ks * 16u, 32);
        __builtin_memcpy(&bk, Ks + l16 * 136u + ks * 16u, 32);
        acc = wmma_bf16_f32(aq, bk, acc);
      }}
      #pragma unroll
      for (u32 i = 0u; i < 8u; ++i) {{
        const u32 qr = 2u * i + half;
        const float v = acc[i];
        w_part[wave * 256u + qr * 16u + l16] = (v > 0.0f) ? v : 0.0f;
      }}
      BAR();
      const u32 slot_off = (u32)(b0 - b_start);
      #pragma unroll
      for (u32 k = 0u; k < 2u; ++k) {{
        const u32 e = tidx + k * 128u;
        const u32 qr = e >> 4, bi = e & 15u;
        if (qr < nq_t && bi < nb) {{
          const i32 b = b0 + (i32)bi;
          const i32 pq = q_pos[qr];
          const i32 tail_b = (pq >= 0) ? (pq >> 2) : -1;
          float sc = w_part[e] + w_part[256u + e] + w_part[512u + e] + w_part[768u + e];
          i32 blk = b;
          if (b > tail_b) {{ sc = -1e30f; blk = -1; }}
          else if (b == tail_b && pq >= 0 && (((pq + 1) & 3) != 0)) sc = dead_score[qr];
          const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
          cand_scores[out_base + slot_off + bi] = sc;
          cand_blocks[out_base + slot_off + bi] = blk;
        }}
      }}
    }}
  }}

  const i32 p1_cnt = p1_end - b_start;
  if (p1_cnt < 512) {{
    #pragma nounroll
    for (u32 qr = 0u; qr < nq_t; ++qr) {{
      const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
      for (u32 i = (u32)p1_cnt + tidx; i < 512u; i += 128u) {{
        cand_scores[out_base + i] = -1e30f;
        cand_blocks[out_base + i] = -1;
      }}
    }}
    return;
  }}

  #pragma nounroll
  for (u32 qr = 0u; qr < nq_t; ++qr) {{
    const i32 pq = q_pos[qr], tail_b = (pq >= 0) ? (pq >> 2) : -1;
    if (tail_b < b_start + 512) {{
      if (tidx == 0u) min_key[qr] = 0xffffffffu;
    }} else {{
      const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
      u32 mk = 0xffffffffu;
      for (u32 i = tidx; i < 512u; i += 128u) {{
        const i32 b_i = cand_blocks[out_base + i];
        const u32 k = (b_i >= 0) ? order_key_f32(cand_scores[out_base + i]) : 0u;
        if (k < mk) mk = k;
      }}
      for (u32 off = 16u; off > 0u; off >>= 1u) {{
        const u32 o = shfl_xor_u32(mk, off);
        if (o < mk) mk = o;
      }}
      if (lane == 0u) s_wsum[wave] = mk;
      BAR();
      if (tidx == 0u) {{
        const u32 m0 = s_wsum[0] < s_wsum[1] ? s_wsum[0] : s_wsum[1];
        const u32 m1 = s_wsum[2] < s_wsum[3] ? s_wsum[2] : s_wsum[3];
        min_key[qr] = (m0 < m1) ? m0 : m1;
      }}
      BAR();
    }}
  }}
  if (p1_end >= b_end) return;

  // Phase 2: batch 32 blocks per radix merge round
  float* tmp_sc = (float*)merge_id;
  #pragma nounroll
  for (i32 b0 = p1_end; b0 < b_end; b0 += 32) {{
    const u32 n32 = (u32)((b_end - b0) < 32 ? (b_end - b0) : 32);
    {{
      const u16* qp = q_idx_bf16 + ((u64)(q0 + l16) * 4ull + (u64)wave) * 128ull;
      #pragma nounroll
      for (u32 sub = 0u; sub < 2u; ++sub) {{
        const i32 sb0 = b0 + (i32)(sub * 16u);
        if (sb0 >= b_end) break;
        const u32 nb = (u32)((b_end - sb0) < 16 ? (b_end - sb0) : 16);
        #pragma nounroll
        for (u32 k = 0u; k < 2u; ++k) {{
          const u32 e = tidx + k * 128u;
          const u32 bi = e >> 4, k8 = (e & 15u) * 8u;
          u32x4 v = {{0,0,0,0}};
          if (bi < nb) __builtin_memcpy(&v, idx_pooled_bf16 + (u64)(sb0 + (i32)bi) * 128ull + k8, 16);
          __builtin_memcpy(Ks + bi * 136u + k8, &v, 16);
        }}
        BAR();
        f32x8 acc = {{0,0,0,0,0,0,0,0}};
        #pragma nounroll
        for (u32 ks = 0u; ks < 8u; ++ks) {{
          bf16x16 aq = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}, bk;
          if (l16 < nq_t) __builtin_memcpy(&aq, qp + ks * 16u, 32);
          __builtin_memcpy(&bk, Ks + l16 * 136u + ks * 16u, 32);
          acc = wmma_bf16_f32(aq, bk, acc);
        }}
        #pragma unroll
        for (u32 i = 0u; i < 8u; ++i) {{
          const u32 qr = 2u * i + half;
          const float v = acc[i];
          w_part[wave * 256u + qr * 16u + l16] = (v > 0.0f) ? v : 0.0f;
        }}
        BAR();
        #pragma unroll
        for (u32 k = 0u; k < 2u; ++k) {{
          const u32 e = tidx + k * 128u;
          const u32 qr = e >> 4, bi = e & 15u;
          if (qr < nq_t) {{
            float sc = -1e30f;
            if (bi < nb) {{
              const i32 b = sb0 + (i32)bi;
              const i32 pq = q_pos[qr];
              const i32 tail_b = (pq >= 0) ? (pq >> 2) : -1;
              sc = w_part[e] + w_part[256u + e] + w_part[512u + e] + w_part[768u + e];
              if (b > tail_b) sc = -1e30f;
              else if (b == tail_b && pq >= 0 && (((pq + 1) & 3) != 0)) sc = dead_score[qr];
            }}
            tmp_sc[qr * 32u + sub * 16u + bi] = sc;
          }}
        }}
        BAR();
      }}
    }}
    float* ks_f = (float*)Ks;
    for (u32 i = tidx; i < 512u; i += 128u) ks_f[i] = tmp_sc[i];
    BAR();

    #pragma nounroll
    for (u32 qr = 0u; qr < nq_t; ++qr) {{
      if (min_key[qr] == 0xffffffffu) continue;
      if (tidx < 32u) {{
        const float sc = (tidx < n32) ? ks_f[qr * 32u + tidx] : -1e30f;
        u32 mx = (sc > -1e29f) ? order_key_f32(sc) : 0u;
        #pragma unroll
        for (u32 off = 16u; off > 0u; off >>= 1u) {{
          const u32 o = shfl_xor_u32(mx, off);
          if (o > mx) mx = o;
        }}
        if (tidx == 0u) s_tile_mx = mx;
      }}
      BAR();
      if (s_tile_mx <= min_key[qr]) continue;

      const u64 out_base = ((u64)(q0 + qr) * {n_stripes}ull + (u64)st) * 512ull;
      const u32 m_tot = 512u + n32;
      for (u32 i = tidx; i < 512u; i += 128u) {{
        merge_sc[i] = cand_scores[out_base + i];
        merge_id[i] = cand_blocks[out_base + i];
      }}
      if (tidx < n32) {{
        const float sc = ks_f[qr * 32u + tidx];
        const i32 blk = (sc > -1e29f) ? (b0 + (i32)tidx) : -1;
        merge_sc[512u + tidx] = (blk >= 0) ? sc : -1e30f;
        merge_id[512u + tidx] = blk;
      }}
      BAR();

      u32 thr = 0u, mask = 0u, need = 512u;
      #pragma nounroll
      for (u32 pass = 0u; pass < 4u; ++pass) {{
        const u32 shift = 24u - pass * 8u;
        for (u32 base = 0u; base < m_tot; base += 128u) {{
          const u32 i = base + tidx;
          const bool in_r = (i < m_tot);
          const u32 k = (in_r && merge_id[i] >= 0) ? order_key_f32(merge_sc[i]) : 0u;
          const bool p = in_r && ((k & mask) == thr);
          idx_hist_add_w32(s_hist, p, p ? ((k >> shift) & 0xffu) : 0u, lane);
        }}
        BAR();
        #pragma nounroll
        for (u32 sub = 0u; sub < 2u; ++sub) {{
          const u32 tid2 = sub * 128u + tidx;
          const u32 bin_id = 255u - tid2;
          const u32 c = s_hist[bin_id];
          s_hist[bin_id] = 0u;
          const u32 wp = wave_inc_scan_u32(c, lane);
          if (lane == 31u) s_wsum[wave] = wp;
          BAR();
          u32 prev = 0u;
          #pragma unroll
          for (u32 w = 0u; w < 4u; ++w) {{ if (w < wave) prev += s_wsum[w]; }}
          const u32 inc = prev + wp, exc = inc - c;
          if (sub == 0u) {{
            if (tidx < 4u) s_wsum2[tidx] = s_wsum[tidx];
            if (exc < need && inc >= need) {{ s_found_bin = bin_id; s_found_exc = exc; }}
          }} else {{
            const u32 b0_tot = s_wsum2[0] + s_wsum2[1] + s_wsum2[2] + s_wsum2[3];
            if ((b0_tot + exc) < need && (b0_tot + inc) >= need) {{ s_found_bin = bin_id; s_found_exc = b0_tot + exc; }}
          }}
          BAR();
        }}
        thr  |= (s_found_bin << shift);
        mask |= (0xffu << shift);
        need -= s_found_exc;
      }}

      u32 gt = 0u, eq = 0u;
      for (u32 base = 0u; base < m_tot; base += 128u) {{
        const u32 i = base + tidx;
        if (i < m_tot) {{
          const u32 k = (merge_id[i] >= 0) ? order_key_f32(merge_sc[i]) : 0u;
          if (k > thr) ++gt;
          else if (k == thr) ++eq;
        }}
      }}
      const u32 wgt = wave_inc_scan_u32(gt, lane);
      const u32 weq = wave_inc_scan_u32(eq, lane);
      if (lane == 31u) {{ s_wsum[wave] = wgt; s_wsum2[wave] = weq; }}
      BAR();
      u32 p_gt = 0u, p_eq = 0u, tot_gt = 0u, tot_eq = 0u;
      #pragma unroll
      for (u32 w = 0u; w < 4u; ++w) {{
        if (w < wave) {{ p_gt += s_wsum[w]; p_eq += s_wsum2[w]; }}
        tot_gt += s_wsum[w]; tot_eq += s_wsum2[w];
      }}
      if (tidx == 0u) {{ s_cgt = tot_gt; s_ceq = tot_eq; min_key[qr] = thr; }}
      BAR();

      if (s_cgt + s_ceq <= 512u) {{
        u32 pos = (p_gt + wgt - gt) + (p_eq + weq - eq);
        for (u32 base = 0u; base < m_tot; base += 128u) {{
          const u32 i = base + tidx;
          if (i < m_tot) {{
            const u32 k = (merge_id[i] >= 0) ? order_key_f32(merge_sc[i]) : 0u;
            if (k >= thr) {{
              cand_scores[out_base + (u64)pos] = merge_sc[i];
              cand_blocks[out_base + (u64)pos] = merge_id[i];
              ++pos;
            }}
          }}
        }}
      }} else {{
        u32 b_thr = 0u, b_mask = 0u, b_need = 512u - s_cgt;
        #pragma nounroll
        for (u32 pass = 0u; pass < 3u; ++pass) {{
          const u32 shift = 16u - pass * 8u;
          for (u32 base = 0u; base < m_tot; base += 128u) {{
            const u32 i = base + tidx;
            const bool in_r = (i < m_tot);
            const i32 blk = in_r ? merge_id[i] : -1;
            const bool p = (blk >= 0 && order_key_f32(merge_sc[i]) == thr && (((u32)blk & b_mask) == b_thr));
            idx_hist_add_w32(s_hist, p, p ? (((u32)blk >> shift) & 0xffu) : 0u, lane);
          }}
          BAR();
          #pragma nounroll
          for (u32 sub = 0u; sub < 2u; ++sub) {{
            const u32 bin_id = sub * 128u + tidx;
            const u32 c = s_hist[bin_id];
            s_hist[bin_id] = 0u;
            const u32 wp = wave_inc_scan_u32(c, lane);
            if (lane == 31u) s_wsum[wave] = wp;
            BAR();
            u32 prev = 0u;
            #pragma unroll
            for (u32 w = 0u; w < 4u; ++w) {{ if (w < wave) prev += s_wsum[w]; }}
            const u32 inc = prev + wp, exc = inc - c;
            if (sub == 0u) {{
              if (tidx < 4u) s_wsum2[tidx] = s_wsum[tidx];
              if (exc < b_need && inc >= b_need) {{ s_found_bin = bin_id; s_found_exc = exc; }}
            }} else {{
              const u32 b0_tot = s_wsum2[0] + s_wsum2[1] + s_wsum2[2] + s_wsum2[3];
              if ((b0_tot + exc) < b_need && (b0_tot + inc) >= b_need) {{ s_found_bin = bin_id; s_found_exc = b0_tot + exc; }}
            }}
            BAR();
          }}
          b_thr  |= (s_found_bin << shift);
          b_mask |= (0xffu << shift);
          b_need -= s_found_exc;
        }}
        const u32 thr_blk = b_thr;
        u32 keep = 0u;
        for (u32 base = 0u; base < m_tot; base += 128u) {{
          const u32 i = base + tidx;
          if (i < m_tot) {{
            const i32 blk = merge_id[i];
            if (blk >= 0) {{
              const u32 k = order_key_f32(merge_sc[i]);
              if (k > thr || (k == thr && (u32)blk <= thr_blk)) ++keep;
            }}
          }}
        }}
        const u32 wk = wave_inc_scan_u32(keep, lane);
        if (lane == 31u) s_wsum[wave] = wk;
        BAR();
        u32 pk = 0u;
        #pragma unroll
        for (u32 w = 0u; w < 4u; ++w) {{ if (w < wave) pk += s_wsum[w]; }}
        u32 pos = pk + wk - keep;
        for (u32 base = 0u; base < m_tot; base += 128u) {{
          const u32 i = base + tidx;
          if (i < m_tot) {{
            const i32 blk = merge_id[i];
            if (blk >= 0) {{
              const u32 k = order_key_f32(merge_sc[i]);
              if (k > thr || (k == thr && (u32)blk <= thr_blk)) {{
                cand_scores[out_base + (u64)pos] = merge_sc[i];
                cand_blocks[out_base + (u64)pos] = blk;
                ++pos;
              }}
            }}
          }}
        }}
      }}
      BAR();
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
  body = _indexer_pass2_body_c(
    is_cand=True,
    n_total_expr=f"{n_cand}u",
    n_bound_expr="total_blocks",
    vec4_aligned=False,
  )
  return _QSA_IDX_HEADER + rf"""
KERNEL({kname}, 256)(
    i32* __restrict__ selected_ids,
    i32* __restrict__ selected_blocks,
    i32* __restrict__ selected_counts,
    const float* __restrict__ cand_scores,
    const i32* __restrict__ cand_blocks,
    const i32* __restrict__ query_positions,
    const i32* __restrict__ total_blocks_dev) {{
  __attribute__((shared)) u32 s_hist[1024];
  __attribute__((shared)) u32 bnd_key[1024];
  __attribute__((shared)) i32 bnd_id[1024];
  __attribute__((shared)) i32 win_blk[512];
  __attribute__((shared)) u32 s_wsum[8];
  __attribute__((shared)) u32 s_wsum2[8];
  __attribute__((shared)) u32 s_found_bin;
  __attribute__((shared)) u32 s_found_exc;
  __attribute__((shared)) u32 s_found_cnt;
  __attribute__((shared)) u32 s_cgt;
  __attribute__((shared)) u32 s_ceq;

  const u32 q = wg_id();
  if (q >= {nq}u) return;
  const u32 t = tid(), wave = t >> 5, lane = lane_id();
  const i32 pq = query_positions[q];
  const i32 total_blocks = total_blocks_dev[0];
  const i32 n_causal = (pq >= 0) ? ((pq >> 2) + 1) : 0;
  const i32 n_causal_blocks = (n_causal < total_blocks) ? n_causal : total_blocks;
  const i32 width = (n_causal_blocks < 512) ? n_causal_blocks : 512;

  const u64 in_base = (u64)q * {n_cand}ull;
  const u64 blk_out = (u64)q * 512ull;
  const u64 id_out  = (u64)q * 2048ull;

  if (n_causal_blocks <= 512) {{
    const i32 b0 = ((i32)(2u * t) < n_causal_blocks) ? (i32)(2u * t) : -1;
    const i32 b1 = ((i32)(2u * t + 1u) < n_causal_blocks) ? (i32)(2u * t + 1u) : -1;
    selected_blocks[blk_out + 2u * t]      = b0;
    selected_blocks[blk_out + 2u * t + 1u] = b1;
    #pragma unroll
    for (u32 c = 0u; c < 4u; ++c) {{
      selected_ids[id_out + (2u * t) * 4u + c]      = (b0 >= 0 && b0 * 4 + (i32)c <= pq) ? (b0 * 4 + (i32)c) : -1;
      selected_ids[id_out + (2u * t + 1u) * 4u + c] = (b1 >= 0 && b1 * 4 + (i32)c <= pq) ? (b1 * 4 + (i32)c) : -1;
    }}
    if (t == 0u) {{
      i32 cnt = 0;
      if (n_causal_blocks > 0) {{
        const i32 tail_blk = pq >> 2;
        const i32 rem = (pq + 1) & 3;
        cnt = ((n_causal_blocks - 1) == tail_blk && rem != 0) ? ((n_causal_blocks - 1) * 4 + rem) : (n_causal_blocks * 4);
      }}
      selected_counts[q] = cnt;
    }}
    return;
  }}

{body}
}}
"""


# ---------------------------------------------------------------------------
# 4. Paged Sparse Attention -- Prefill WMMA (k8v4 & T3-TCQ)
#    32-cell tiles, cached tile page lookup, 0 flat_loads, Wave32-per-cell dequant,
#    parallel 4-wave softmax, 0-BAR Wave32 FWHT-256 + fused o *= sigmoid(gate)!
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
  // <= 18.1 KB LDS (Occ=7 waves/EU vs 5 baseline), +8 KVs_k pad, coalesced u32x2 K loads, paired u32 V stores
  __attribute__((shared)) u8    main_lds[16896];    // 16896 B (Qs_tmp / K[32][264] / s_part / V[2][256][16] / out_s)
  __attribute__((shared)) f16   Ps0[12 * 16];       //   384 B
  __attribute__((shared)) f16   Ps1[12 * 16];       //   384 B
  __attribute__((shared)) float m_s[12];            //    48 B
  __attribute__((shared)) float l_s[12];            //    48 B
  __attribute__((shared)) float corr_s[12];         //    48 B
  __attribute__((shared)) i32   tile_cells[32];     //   128 B
  __attribute__((shared)) i32   tile_pages[32];     //   128 B

  f16*   Qs_tmp = (f16*)(main_lds);                 // [12][256] = 6144 B (temp at init)
  f16*   KVs_k  = (f16*)(main_lds);                 // [32][264] = 16896 B
  f16*   KVs_v  = (f16*)(main_lds);                 // 2 * [256][16] = 16384 B
  float* s_part = (float*)(main_lds);               // [12][32][4] = 6144 B
  float* out_s  = (float*)(main_lds);               // [12][256] = 12288 B

  const u32 wgid = wg_id();
  const u32 qi   = wgid / {n_head_kv}u;
  const u32 kvh  = wgid % {n_head_kv}u;
  if (qi >= {nq}u) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id(), l16 = lane & 15u, half = lane >> 4;
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  if (n_sel <= 0) {{
    #pragma unroll
    for (u32 h = 0u; h < 12u; ++h) {{
      const u64 o_off = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + h)) * 256ull;
      out[o_off + tidx] = 0.0f;
      out[o_off + tidx + 128u] = 0.0f;
    }}
    return;
  }}
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

  #pragma nounroll
  for (u32 e = tidx; e < 12u * 256u; e += 128u) {{
    const u32 hr = e >> 8, dd = e & 255u;
    const u64 qoff = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull + dd;
    Qs_tmp[e] = f32_to_f16_clamped(q_in[qoff]);
  }}
  if (tidx < 12u) {{ m_s[tidx] = -1e30f; l_s[tidx] = 0.0f; }}
  BAR();

  f16x16 aq0, aq1, aq2, aq3;
  if (l16 < 12u) {{
    const f16* qp = Qs_tmp + l16 * 256u + wave * 64u;
    __builtin_memcpy(&aq0, qp + 0u,  32);
    __builtin_memcpy(&aq1, qp + 16u, 32);
    __builtin_memcpy(&aq2, qp + 32u, 32);
    __builtin_memcpy(&aq3, qp + 48u, 32);
  }} else {{
    const f16x16 z = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
    aq0 = z; aq1 = z; aq2 = z; aq3 = z;
  }}
  i32 next_c = -1, next_pg = -1;
  if (tidx < 32u && (i32)tidx < n_sel) {{
    next_c = sel_q[tidx];
    next_pg = (next_c >= 0) ? pt_q[next_c >> 6] : -1;
  }}
  BAR();

  f32x8 O0 = {{0,0,0,0,0,0,0,0}}, O1 = {{0,0,0,0,0,0,0,0}}, O2 = {{0,0,0,0,0,0,0,0}}, O3 = {{0,0,0,0,0,0,0,0}};
  const i32 n_tiles = (n_sel + 31) >> 5;
  #pragma nounroll
  for (i32 tile = 0; tile < n_tiles; ++tile) {{
    if (tidx < 32u) {{
      tile_cells[tidx] = next_c;
      tile_pages[tidx] = next_pg;
      const i32 pos_n = (tile + 1) * 32 + (i32)tidx;
      const i32 nc = (pos_n < n_sel) ? sel_q[pos_n] : -1;
      next_c = nc;
      next_pg = (nc >= 0) ? pt_q[nc >> 6] : -1;
    }}
    BAR();

    #pragma nounroll
    for (u32 ci = wave; ci < 32u; ci += 4u) {{
      const i32 cell = tile_cells[ci], pg = tile_pages[ci];
      u32x4 out_k = {{0,0,0,0}};
      if (cell >= 0 && pg >= 0) {{
        const u32 sl = (u32)(cell & 63);
        const u64 pg_base = ((u64)pg * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;
        const u32x2 kq_v = ld_u32x2(kv_pool + pg_base + {K8V4_OFF_KQ}u + (u64)sl * 256ull + lane * 8u);
        const u32* ks_p = (const u32*)(kv_pool + pg_base + {K8V4_OFF_KS}u + (u64)sl * 8ull);
        const u32 ks_w = (lane < 2u) ? ks_p[lane] : 0u;
        const u32 ks0 = read_lane_u32(ks_w, 0u);
        const u32 ks1 = read_lane_u32(ks_w, 1u);
        const u32 ks_pick = (lane >= 16u) ? ks1 : ks0;
        const float sc = f16_to_f32((lane & 8u) ? (ks_pick >> 16) : ks_pick);
        const f16x2 p0 = {{f32_to_f16_clamped((float)(i32)(i8)(kq_v.x & 0xffu) * sc), f32_to_f16_clamped((float)(i32)(i8)((kq_v.x >> 8) & 0xffu) * sc)}};
        const f16x2 p1 = {{f32_to_f16_clamped((float)(i32)(i8)((kq_v.x >> 16) & 0xffu) * sc), f32_to_f16_clamped((float)(i32)(i8)((kq_v.x >> 24) & 0xffu) * sc)}};
        const f16x2 p2 = {{f32_to_f16_clamped((float)(i32)(i8)(kq_v.y & 0xffu) * sc), f32_to_f16_clamped((float)(i32)(i8)((kq_v.y >> 8) & 0xffu) * sc)}};
        const f16x2 p3 = {{f32_to_f16_clamped((float)(i32)(i8)((kq_v.y >> 16) & 0xffu) * sc), f32_to_f16_clamped((float)(i32)(i8)((kq_v.y >> 24) & 0xffu) * sc)}};
        out_k.x = __builtin_bit_cast(u32, p0); out_k.y = __builtin_bit_cast(u32, p1);
        out_k.z = __builtin_bit_cast(u32, p2); out_k.w = __builtin_bit_cast(u32, p3);
      }}
      __builtin_memcpy(KVs_k + ci * 264u + lane * 8u, &out_k, 16);
    }}
    BAR();

    f32x8 sc0 = {{0,0,0,0,0,0,0,0}}, sc1 = {{0,0,0,0,0,0,0,0}};
    {{
      f16x16 bk0, bk1;
      const u32 kb = wave * 64u;
      __builtin_memcpy(&bk0, KVs_k + l16 * 264u + kb + 0u,  32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 264u + kb + 0u,  32); sc0 = wmma_f16_f32(aq0, bk0, sc0); sc1 = wmma_f16_f32(aq0, bk1, sc1);
      __builtin_memcpy(&bk0, KVs_k + l16 * 264u + kb + 16u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 264u + kb + 16u, 32); sc0 = wmma_f16_f32(aq1, bk0, sc0); sc1 = wmma_f16_f32(aq1, bk1, sc1);
      __builtin_memcpy(&bk0, KVs_k + l16 * 264u + kb + 32u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 264u + kb + 32u, 32); sc0 = wmma_f16_f32(aq2, bk0, sc0); sc1 = wmma_f16_f32(aq2, bk1, sc1);
      __builtin_memcpy(&bk0, KVs_k + l16 * 264u + kb + 48u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 264u + kb + 48u, 32); sc0 = wmma_f16_f32(aq3, bk0, sc0); sc1 = wmma_f16_f32(aq3, bk1, sc1);
    }}
    BAR();
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 hr = 2u * i + half;
      if (hr < 12u) {{
        s_part[(hr * 32u + l16) * 4u + wave]        = sc0[i];
        s_part[(hr * 32u + 16u + l16) * 4u + wave]  = sc1[i];
      }}
    }}
    BAR();

    #pragma nounroll
    for (u32 k = 0u; k < 3u; ++k) {{
      const u32 hr = wave * 3u + k;
      const f32x4 sp_v = ld_f32x4(s_part + (hr * 32u + lane) * 4u);
      const i32 cell = tile_cells[lane];
      const float s = (cell >= 0) ? ((sp_v.x + sp_v.y + sp_v.z + sp_v.w) * 0.0625f) : -1e30f;
      const float row_max = wave_max(s);
      const float mo = m_s[hr];
      const float mn = __builtin_fmaxf(mo, row_max);
      const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
      const float p = (cell >= 0) ? qsa_expf(s - mn) : 0.0f;
      const float psum = wave_sum(p);
      if (lane < 16u) Ps0[hr * 16u + lane] = f32_to_f16_clamped(p);
      else            Ps1[hr * 16u + (lane - 16u)] = f32_to_f16_clamped(p);
      if (lane == 0u) {{ m_s[hr] = mn; l_s[hr] = l_s[hr] * corr + psum; corr_s[hr] = corr; }}
    }}
    BAR();

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 hr = 2u * i + half;
      if (hr < 12u) {{
        const float c = corr_s[hr];
        O0[i] *= c; O1[i] *= c; O2[i] *= c; O3[i] *= c;
      }}
    }}

    #pragma nounroll
    for (u32 base = 0u; base < 32u; base += 8u) {{
      const u32 ci0 = base + wave * 2u;
      f16 va0=0, va1=0, va2=0, va3=0, va4=0, va5=0, va6=0, va7=0;
      f16 vb0=0, vb1=0, vb2=0, vb3=0, vb4=0, vb5=0, vb6=0, vb7=0;
      #pragma unroll
      for (u32 sub = 0u; sub < 2u; ++sub) {{
        const u32 ci = ci0 + sub;
        const i32 cell = tile_cells[ci], pg = tile_pages[ci];
        f16 w0=0, w1=0, w2=0, w3=0, w4=0, w5=0, w6=0, w7=0;
        if (cell >= 0 && pg >= 0) {{
          const u32 sl = (u32)(cell & 63);
          const u64 pg_base = ((u64)pg * {n_head_kv}ull + (u64)kvh) * {K8V4_PAGE_BYTES}ull;
          const u32* vq_p = (const u32*)(kv_pool + pg_base + {K8V4_OFF_VQ4}u + (u64)sl * 144ull);
          // Two 18-byte Q4 records per lane group, separated by 128 channels.
          // Payloads have only 2-byte alignment. memcpy avoids unaligned u32 aliasing.
          const u16* row = (const u16*)vq_p + (lane >> 3) * 9u;
          const float vsc0 = f16_to_f32(row[0]), vsc1 = f16_to_f32(row[36]);
          const u32 sh0 = ((lane >> 2) & 1u) * 4u;
          u32 vb_0, vb_1;
          __builtin_memcpy(&vb_0, row + 1u + 2u * (lane & 3u), 4);
          __builtin_memcpy(&vb_1, row + 37u + 2u * (lane & 3u), 4);
          w0 = f32_to_f16_clamped((float)((i32)((vb_0 >> sh0) & 0xfu) - 8) * vsc0);
          w1 = f32_to_f16_clamped((float)((i32)((vb_0 >> (8u + sh0)) & 0xfu) - 8) * vsc0);
          w2 = f32_to_f16_clamped((float)((i32)((vb_0 >> (16u + sh0)) & 0xfu) - 8) * vsc0);
          w3 = f32_to_f16_clamped((float)((i32)((vb_0 >> (24u + sh0)) & 0xfu) - 8) * vsc0);
          w4 = f32_to_f16_clamped((float)((i32)((vb_1 >> sh0) & 0xfu) - 8) * vsc1);
          w5 = f32_to_f16_clamped((float)((i32)((vb_1 >> (8u + sh0)) & 0xfu) - 8) * vsc1);
          w6 = f32_to_f16_clamped((float)((i32)((vb_1 >> (16u + sh0)) & 0xfu) - 8) * vsc1);
          w7 = f32_to_f16_clamped((float)((i32)((vb_1 >> (24u + sh0)) & 0xfu) - 8) * vsc1);
        }}
        if (sub == 0u) {{ va0=w0; va1=w1; va2=w2; va3=w3; va4=w4; va5=w5; va6=w6; va7=w7; }}
        else           {{ vb0=w0; vb1=w1; vb2=w2; vb3=w3; vb4=w4; vb5=w5; vb6=w6; vb7=w7; }}
      }}
      u32* dst32 = (u32*)(KVs_v + ((ci0 >> 4) * 4096u + (ci0 & 15u)));
      const f16x2 p0={{va0,vb0}}, p1={{va1,vb1}}, p2={{va2,vb2}}, p3={{va3,vb3}};
      const f16x2 p4={{va4,vb4}}, p5={{va5,vb5}}, p6={{va6,vb6}}, p7={{va7,vb7}};
      dst32[(lane * 4u + 0u) * 8u]        = __builtin_bit_cast(u32, p0);
      dst32[(lane * 4u + 1u) * 8u]        = __builtin_bit_cast(u32, p1);
      dst32[(lane * 4u + 2u) * 8u]        = __builtin_bit_cast(u32, p2);
      dst32[(lane * 4u + 3u) * 8u]        = __builtin_bit_cast(u32, p3);
      dst32[(128u + lane * 4u + 0u) * 8u] = __builtin_bit_cast(u32, p4);
      dst32[(128u + lane * 4u + 1u) * 8u] = __builtin_bit_cast(u32, p5);
      dst32[(128u + lane * 4u + 2u) * 8u] = __builtin_bit_cast(u32, p6);
      dst32[(128u + lane * 4u + 3u) * 8u] = __builtin_bit_cast(u32, p7);
    }}
    BAR();

    #pragma nounroll
    for (u32 h = 0u; h < 2u; ++h) {{
      f16x16 ap, bv;
      if (l16 < 12u) __builtin_memcpy(&ap, (h == 0u ? Ps0 : Ps1) + l16 * 16u, 32);
      else {{ const f16x16 z = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}; ap = z; }}
      const f16* vp = KVs_v + h * 4096u;
      __builtin_memcpy(&bv, vp + (wave * 64u + 0u  + l16) * 16u, 32); O0 = wmma_f16_f32(ap, bv, O0);
      __builtin_memcpy(&bv, vp + (wave * 64u + 16u + l16) * 16u, 32); O1 = wmma_f16_f32(ap, bv, O1);
      __builtin_memcpy(&bv, vp + (wave * 64u + 32u + l16) * 16u, 32); O2 = wmma_f16_f32(ap, bv, O2);
      __builtin_memcpy(&bv, vp + (wave * 64u + 48u + l16) * 16u, 32); O3 = wmma_f16_f32(ap, bv, O3);
    }}
  }}
  BAR();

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
  for (u32 k = 0u; k < 3u; ++k) {{
    const u32 hr = wave * 3u + k;
    const f32x4 v0 = ld_f32x4(out_s + hr * 256u + lane * 4u);
    const f32x4 v1 = ld_f32x4(out_s + hr * 256u + 128u + lane * 4u);
    float fv[8] = {{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w}};
    fwht256_wave32(fv, lane);
    const u64 ob = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull;
    const f32x4 g0 = ld_f32x4(gate_in + ob + lane * 4u);
    const f32x4 g1 = ld_f32x4(gate_in + ob + 128u + lane * 4u);
    const f32x4 o0 = {{fv[0]*qsa_sigmoid(g0.x), fv[1]*qsa_sigmoid(g0.y), fv[2]*qsa_sigmoid(g0.z), fv[3]*qsa_sigmoid(g0.w)}};
    const f32x4 o1 = {{fv[4]*qsa_sigmoid(g1.x), fv[5]*qsa_sigmoid(g1.y), fv[6]*qsa_sigmoid(g1.z), fv[7]*qsa_sigmoid(g1.w)}};
    st_f32x4(out + ob + lane * 4u, o0);
    st_f32x4(out + ob + 128u + lane * 4u, o1);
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
  // <= 21.7 KB LDS (Occ=6 waves/EU vs 4 baseline), chunk-XOR swizzled KVs_k, paired u32 KVs_v writes
  __attribute__((shared)) float cbk_s[512];         //  2048 B
  __attribute__((shared)) float cbv_s[512];         //  2048 B
  __attribute__((shared)) u8    main_lds[16384];    // 16384 B
  __attribute__((shared)) f16   Ps0[12 * 16];       //   384 B
  __attribute__((shared)) f16   Ps1[12 * 16];       //   384 B
  __attribute__((shared)) float m_s[12];
  __attribute__((shared)) float l_s[12];
  __attribute__((shared)) float corr_s[12];
  __attribute__((shared)) i32   tile_cells[32];
  __attribute__((shared)) i32   tile_pages[32];

  f16*   Qs_tmp = (f16*)(main_lds);
  f16*   KVs_k  = (f16*)(main_lds);
  f16*   KVs_v  = (f16*)(main_lds);
  float* s_part = (float*)(main_lds);
  float* out_s  = (float*)(main_lds);

  const u32 wgid = wg_id();
  const u32 qi   = wgid / {n_head_kv}u;
  const u32 kvh  = wgid % {n_head_kv}u;
  if (qi >= {nq}u) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id(), l16 = lane & 15u, half = lane >> 4;
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  if (n_sel <= 0) {{
    #pragma unroll
    for (u32 h = 0u; h < 12u; ++h) {{
      const u64 o_off = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + h)) * 256ull;
      out[o_off + tidx] = 0.0f;
      out[o_off + tidx + 128u] = 0.0f;
    }}
    return;
  }}
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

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
    const f16x2 h0a = {{f32_to_f16_clamped(fv[0]), f32_to_f16_clamped(fv[1])}};
    const f16x2 h0b = {{f32_to_f16_clamped(fv[2]), f32_to_f16_clamped(fv[3])}};
    const f16x2 h1a = {{f32_to_f16_clamped(fv[4]), f32_to_f16_clamped(fv[5])}};
    const f16x2 h1b = {{f32_to_f16_clamped(fv[6]), f32_to_f16_clamped(fv[7])}};
    u32x2 p0 = {{__builtin_bit_cast(u32, h0a), __builtin_bit_cast(u32, h0b)}};
    u32x2 p1 = {{__builtin_bit_cast(u32, h1a), __builtin_bit_cast(u32, h1b)}};
    __builtin_memcpy(Qs_tmp + hr * 256u + lane * 4u, &p0, 8);
    __builtin_memcpy(Qs_tmp + hr * 256u + 128u + lane * 4u, &p1, 8);
  }}
  if (tidx < 12u) {{ m_s[tidx] = -1e30f; l_s[tidx] = 0.0f; }}
  BAR();

  f16x16 aq0, aq1, aq2, aq3;
  if (l16 < 12u) {{
    const f16* qp = Qs_tmp + l16 * 256u + wave * 64u;
    __builtin_memcpy(&aq0, qp + 0u,  32);
    __builtin_memcpy(&aq1, qp + 16u, 32);
    __builtin_memcpy(&aq2, qp + 32u, 32);
    __builtin_memcpy(&aq3, qp + 48u, 32);
  }} else {{
    const f16x16 z = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}};
    aq0 = z; aq1 = z; aq2 = z; aq3 = z;
  }}
  i32 next_c = -1, next_pg = -1;
  if (tidx < 32u && (i32)tidx < n_sel) {{
    next_c = sel_q[tidx];
    next_pg = (next_c >= 0) ? pt_q[next_c >> 6] : -1;
  }}
  BAR();

  f32x8 O0 = {{0,0,0,0,0,0,0,0}}, O1 = {{0,0,0,0,0,0,0,0}}, O2 = {{0,0,0,0,0,0,0,0}}, O3 = {{0,0,0,0,0,0,0,0}};
  const u32 bit_off = 12u * lane, w_idx = bit_off >> 5, b_in_w = bit_off & 31u;
  const i32 n_tiles = (n_sel + 31) >> 5;
  #pragma nounroll
  for (i32 tile = 0; tile < n_tiles; ++tile) {{
    if (tidx < 32u) {{
      tile_cells[tidx] = next_c;
      tile_pages[tidx] = next_pg;
      const i32 pos_n = (tile + 1) * 32 + (i32)tidx;
      const i32 nc = (pos_n < n_sel) ? sel_q[pos_n] : -1;
      next_c = nc;
      next_pg = (nc >= 0) ? pt_q[nc >> 6] : -1;
    }}
    BAR();

    #pragma nounroll
    for (u32 ci = wave; ci < 32u; ci += 4u) {{
      const i32 cell = tile_cells[ci], pg = tile_pages[ci];
      u32x2 out0 = {{0,0}}, out1 = {{0,0}};
      if (cell >= 0 && pg >= 0) {{
        const u32 sl = (u32)(cell & 63);
        const u64 pg_base = ((u64)pg * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;
        const u32* kp = (const u32*)(kv_pool + pg_base + {T3TCQ_OFF_K}u + (u64)sl * 104ull);
        const float* np_p = (const float*)(kv_pool + pg_base + {T3TCQ_OFF_S}u + (u64)sl * 16ull);
        const u32 kw = (lane < 26u) ? kp[lane] : 0u;
        const float kn_v = (lane < 2u) ? np_p[lane] : 0.0f;
        const float kn0 = read_lane_f32(kn_v, 0u), kn1 = read_lane_f32(kn_v, 1u);
        const u32 kw0a = shfl_idx_u32(kw, w_idx), kw0b = shfl_idx_u32(kw, w_idx + 1u);
        const u32 kb0 = (b_in_w <= 14u) ? (kw0a >> b_in_w) : ((kw0a >> b_in_w) | (kw0b << (32u - b_in_w)));
        const u32 kw1a = shfl_idx_u32(kw, 13u + w_idx), kw1b = shfl_idx_u32(kw, 14u + w_idx);
        const u32 kb1 = (b_in_w <= 14u) ? (kw1a >> b_in_w) : ((kw1a >> b_in_w) | (kw1b << (32u - b_in_w)));
        const f16x2 p0a = {{f32_to_f16_clamped(cbk_s[kb0 & 0x1ffu] * kn0), f32_to_f16_clamped(cbk_s[(kb0 >> 3) & 0x1ffu] * kn0)}};
        const f16x2 p0b = {{f32_to_f16_clamped(cbk_s[(kb0 >> 6) & 0x1ffu] * kn0), f32_to_f16_clamped(cbk_s[(kb0 >> 9) & 0x1ffu] * kn0)}};
        const f16x2 p1a = {{f32_to_f16_clamped(cbk_s[kb1 & 0x1ffu] * kn1), f32_to_f16_clamped(cbk_s[(kb1 >> 3) & 0x1ffu] * kn1)}};
        const f16x2 p1b = {{f32_to_f16_clamped(cbk_s[(kb1 >> 6) & 0x1ffu] * kn1), f32_to_f16_clamped(cbk_s[(kb1 >> 9) & 0x1ffu] * kn1)}};
        out0.x = __builtin_bit_cast(u32, p0a); out0.y = __builtin_bit_cast(u32, p0b);
        out1.x = __builtin_bit_cast(u32, p1a); out1.y = __builtin_bit_cast(u32, p1b);
      }}
      const u32 sw0 = ((lane >> 2) ^ (ci & 7u)) * 16u + (lane & 3u) * 4u;
      const u32 sw1 = (((8u + (lane >> 2)) ^ (ci & 7u)) * 16u) + (lane & 3u) * 4u;
      __builtin_memcpy(KVs_k + ci * 256u + sw0, &out0, 8);
      __builtin_memcpy(KVs_k + ci * 256u + sw1, &out1, 8);
    }}
    BAR();

    f32x8 sc0 = {{0,0,0,0,0,0,0,0}}, sc1 = {{0,0,0,0,0,0,0,0}};
    {{
      f16x16 bk0, bk1;
      const u32 c0 = wave * 4u + 0u, c1 = wave * 4u + 1u, c2 = wave * 4u + 2u, c3 = wave * 4u + 3u;
      const u32 s = l16 & 7u;
      __builtin_memcpy(&bk0, KVs_k + l16 * 256u + (c0 ^ s) * 16u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 256u + (c0 ^ s) * 16u, 32); sc0 = wmma_f16_f32(aq0, bk0, sc0); sc1 = wmma_f16_f32(aq0, bk1, sc1);
      __builtin_memcpy(&bk0, KVs_k + l16 * 256u + (c1 ^ s) * 16u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 256u + (c1 ^ s) * 16u, 32); sc0 = wmma_f16_f32(aq1, bk0, sc0); sc1 = wmma_f16_f32(aq1, bk1, sc1);
      __builtin_memcpy(&bk0, KVs_k + l16 * 256u + (c2 ^ s) * 16u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 256u + (c2 ^ s) * 16u, 32); sc0 = wmma_f16_f32(aq2, bk0, sc0); sc1 = wmma_f16_f32(aq2, bk1, sc1);
      __builtin_memcpy(&bk0, KVs_k + l16 * 256u + (c3 ^ s) * 16u, 32); __builtin_memcpy(&bk1, KVs_k + (16u + l16) * 256u + (c3 ^ s) * 16u, 32); sc0 = wmma_f16_f32(aq3, bk0, sc0); sc1 = wmma_f16_f32(aq3, bk1, sc1);
    }}
    BAR();
    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 hr = 2u * i + half;
      if (hr < 12u) {{
        s_part[(hr * 32u + l16) * 4u + wave]       = sc0[i];
        s_part[(hr * 32u + 16u + l16) * 4u + wave] = sc1[i];
      }}
    }}
    BAR();

    #pragma nounroll
    for (u32 k = 0u; k < 3u; ++k) {{
      const u32 hr = wave * 3u + k;
      const f32x4 sp_v = ld_f32x4(s_part + (hr * 32u + lane) * 4u);
      const i32 cell = tile_cells[lane];
      const float s = (cell >= 0) ? ((sp_v.x + sp_v.y + sp_v.z + sp_v.w) * 0.0625f) : -1e30f;
      const float row_max = wave_max(s);
      const float mo = m_s[hr];
      const float mn = __builtin_fmaxf(mo, row_max);
      const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
      const float p = (cell >= 0) ? qsa_expf(s - mn) : 0.0f;
      const float psum = wave_sum(p);
      if (lane < 16u) Ps0[hr * 16u + lane] = f32_to_f16_clamped(p);
      else            Ps1[hr * 16u + (lane - 16u)] = f32_to_f16_clamped(p);
      if (lane == 0u) {{ m_s[hr] = mn; l_s[hr] = l_s[hr] * corr + psum; corr_s[hr] = corr; }}
    }}
    BAR();

    #pragma unroll
    for (u32 i = 0u; i < 8u; ++i) {{
      const u32 hr = 2u * i + half;
      if (hr < 12u) {{
        const float c = corr_s[hr];
        O0[i] *= c; O1[i] *= c; O2[i] *= c; O3[i] *= c;
      }}
    }}

    #pragma nounroll
    for (u32 base = 0u; base < 32u; base += 8u) {{
      const u32 ci0 = base + wave * 2u;
      f16 va0=0, va1=0, va2=0, va3=0, va4=0, va5=0, va6=0, va7=0;
      f16 vb0=0, vb1=0, vb2=0, vb3=0, vb4=0, vb5=0, vb6=0, vb7=0;
      #pragma unroll
      for (u32 sub = 0u; sub < 2u; ++sub) {{
        const u32 ci = ci0 + sub;
        const i32 cell = tile_cells[ci], pg = tile_pages[ci];
        f16 w0=0, w1=0, w2=0, w3=0, w4=0, w5=0, w6=0, w7=0;
        if (cell >= 0 && pg >= 0) {{
          const u32 sl = (u32)(cell & 63);
          const u64 pg_base = ((u64)pg * {n_head_kv}ull + (u64)kvh) * {T3TCQ_PAGE_BYTES}ull;
          const u32* vp = (const u32*)(kv_pool + pg_base + {T3TCQ_OFF_V}u + (u64)sl * 104ull);
          const float* np_p = (const float*)(kv_pool + pg_base + {T3TCQ_OFF_S}u + (u64)sl * 16ull + 8ull);
          const u32 vw = (lane < 26u) ? vp[lane] : 0u;
          const float vn_v = (lane < 2u) ? np_p[lane] : 0.0f;
          const float vn0 = read_lane_f32(vn_v, 0u), vn1 = read_lane_f32(vn_v, 1u);
          const u32 vw0a = shfl_idx_u32(vw, w_idx), vw0b = shfl_idx_u32(vw, w_idx + 1u);
          const u32 vb0_i = (b_in_w <= 14u) ? (vw0a >> b_in_w) : ((vw0a >> b_in_w) | (vw0b << (32u - b_in_w)));
          const u32 vw1a = shfl_idx_u32(vw, 13u + w_idx), vw1b = shfl_idx_u32(vw, 14u + w_idx);
          const u32 vb1_i = (b_in_w <= 14u) ? (vw1a >> b_in_w) : ((vw1a >> b_in_w) | (vw1b << (32u - b_in_w)));
          w0 = f32_to_f16_clamped(cbv_s[vb0_i & 0x1ffu] * vn0);
          w1 = f32_to_f16_clamped(cbv_s[(vb0_i >> 3) & 0x1ffu] * vn0);
          w2 = f32_to_f16_clamped(cbv_s[(vb0_i >> 6) & 0x1ffu] * vn0);
          w3 = f32_to_f16_clamped(cbv_s[(vb0_i >> 9) & 0x1ffu] * vn0);
          w4 = f32_to_f16_clamped(cbv_s[vb1_i & 0x1ffu] * vn1);
          w5 = f32_to_f16_clamped(cbv_s[(vb1_i >> 3) & 0x1ffu] * vn1);
          w6 = f32_to_f16_clamped(cbv_s[(vb1_i >> 6) & 0x1ffu] * vn1);
          w7 = f32_to_f16_clamped(cbv_s[(vb1_i >> 9) & 0x1ffu] * vn1);
        }}
        if (sub == 0u) {{ va0=w0; va1=w1; va2=w2; va3=w3; va4=w4; va5=w5; va6=w6; va7=w7; }}
        else           {{ vb0=w0; vb1=w1; vb2=w2; vb3=w3; vb4=w4; vb5=w5; vb6=w6; vb7=w7; }}
      }}
      u32* dst32 = (u32*)(KVs_v + ((ci0 >> 4) * 4096u + (ci0 & 15u)));
      const f16x2 p0={{va0,vb0}}, p1={{va1,vb1}}, p2={{va2,vb2}}, p3={{va3,vb3}};
      const f16x2 p4={{va4,vb4}}, p5={{va5,vb5}}, p6={{va6,vb6}}, p7={{va7,vb7}};
      dst32[(lane * 4u + 0u) * 8u]        = __builtin_bit_cast(u32, p0);
      dst32[(lane * 4u + 1u) * 8u]        = __builtin_bit_cast(u32, p1);
      dst32[(lane * 4u + 2u) * 8u]        = __builtin_bit_cast(u32, p2);
      dst32[(lane * 4u + 3u) * 8u]        = __builtin_bit_cast(u32, p3);
      dst32[(128u + lane * 4u + 0u) * 8u] = __builtin_bit_cast(u32, p4);
      dst32[(128u + lane * 4u + 1u) * 8u] = __builtin_bit_cast(u32, p5);
      dst32[(128u + lane * 4u + 2u) * 8u] = __builtin_bit_cast(u32, p6);
      dst32[(128u + lane * 4u + 3u) * 8u] = __builtin_bit_cast(u32, p7);
    }}
    BAR();

    #pragma nounroll
    for (u32 h = 0u; h < 2u; ++h) {{
      f16x16 ap, bv;
      if (l16 < 12u) __builtin_memcpy(&ap, (h == 0u ? Ps0 : Ps1) + l16 * 16u, 32);
      else {{ const f16x16 z = {{0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}}; ap = z; }}
      const f16* vp = KVs_v + h * 4096u;
      __builtin_memcpy(&bv, vp + (wave * 64u + 0u  + l16) * 16u, 32); O0 = wmma_f16_f32(ap, bv, O0);
      __builtin_memcpy(&bv, vp + (wave * 64u + 16u + l16) * 16u, 32); O1 = wmma_f16_f32(ap, bv, O1);
      __builtin_memcpy(&bv, vp + (wave * 64u + 32u + l16) * 16u, 32); O2 = wmma_f16_f32(ap, bv, O2);
      __builtin_memcpy(&bv, vp + (wave * 64u + 48u + l16) * 16u, 32); O3 = wmma_f16_f32(ap, bv, O3);
    }}
  }}
  BAR();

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
  for (u32 k = 0u; k < 3u; ++k) {{
    const u32 hr = wave * 3u + k;
    const f32x4 v0 = ld_f32x4(out_s + hr * 256u + lane * 4u);
    const f32x4 v1 = ld_f32x4(out_s + hr * 256u + 128u + lane * 4u);
    float fv[8] = {{v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w}};
    fwht256_wave32(fv, lane);
    const u64 ob = ((u64)qi * {n_head}ull + (u64)(kvh * 12u + hr)) * 256ull;
    const f32x4 g0 = ld_f32x4(gate_in + ob + lane * 4u);
    const f32x4 g1 = ld_f32x4(gate_in + ob + 128u + lane * 4u);
    const float u0 = neg0 ? -fv[0] : fv[0], u1 = neg1 ? -fv[1] : fv[1], u2 = neg2 ? -fv[2] : fv[2], u3 = neg3 ? -fv[3] : fv[3];
    const float u4 = neg4 ? -fv[4] : fv[4], u5 = neg5 ? -fv[5] : fv[5], u6 = neg6 ? -fv[6] : fv[6], u7 = neg7 ? -fv[7] : fv[7];
    const f32x4 o0 = {{u0*qsa_sigmoid(g0.x), u1*qsa_sigmoid(g0.y), u2*qsa_sigmoid(g0.z), u3*qsa_sigmoid(g0.w)}};
    const f32x4 o1 = {{u4*qsa_sigmoid(g1.x), u5*qsa_sigmoid(g1.y), u6*qsa_sigmoid(g1.z), u7*qsa_sigmoid(g1.w)}};
    st_f32x4(out + ob + lane * 4u, o0);
    st_f32x4(out + ob + 128u + lane * 4u, o1);
  }}
}}
"""


# ---------------------------------------------------------------------------
# 5. Paged Sparse Attention -- Decode Split-K (k8v4 & T3-TCQ) + Fused Merge
#    Wave32-per-subsplit (4 waves/WG = 4 subsplits, 0 BARs in cell loop, 0 flat_loads,
#    coalesced KV loads + 12x Q-head reuse!)
# ---------------------------------------------------------------------------

def _decode_splitk_head_snippets() -> Tuple[str, str, str, str]:
  acc_decl = "\n  ".join(
    f"f32x8 acc{h} = {{0,0,0,0,0,0,0,0}}; float m{h} = -1e30f, l{h} = 0.0f;"
    for h in range(12)
  )
  head_loop = "\n    ".join(
    f"""{{
      const f32x4 q0 = ld_f32x4(Q_s + {h}u * 256u + lane * 4u);
      const f32x4 q1 = ld_f32x4(Q_s + {h}u * 256u + 128u + lane * 4u);
      const float dot = q0.x*kf0 + q0.y*kf1 + q0.z*kf2 + q0.w*kf3 + q1.x*kf4 + q1.y*kf5 + q1.z*kf6 + q1.w*kf7;
      const float sc = wave_sum(dot) * 0.0625f;
      const float mo = m{h};
      const float mn = __builtin_fmaxf(mo, sc);
      const float corr = (mo > -1e29f) ? qsa_expf(mo - mn) : 0.0f;
      const float p = qsa_expf(sc - mn);
      m{h} = mn; l{h} = l{h} * corr + p;
      acc{h} = acc{h} * corr + vf * p;
    }}"""
    for h in range(12)
  )
  ml_store = "\n    ".join(
    f"mw[wave * 12u + {h}u] = m{h}; lw[wave * 12u + {h}u] = l{h};"
    for h in range(12)
  )
  epilogue_chunks = []
  for hb in range(0, 12, 3):
    blk = []
    for k in range(3):
      h = hb + k
      blk.append(
        f"""{{
      const float wv = ww[wave * 12u + {h}u];
      const f32x4 s0 = {{acc{h}[0]*wv, acc{h}[1]*wv, acc{h}[2]*wv, acc{h}[3]*wv}};
      const f32x4 s1 = {{acc{h}[4]*wv, acc{h}[5]*wv, acc{h}[6]*wv, acc{h}[7]*wv}};
      st_f32x4(Q_s + ({k}u * 4u + wave) * 256u + lane * 4u, s0);
      st_f32x4(Q_s + ({k}u * 4u + wave) * 256u + 128u + lane * 4u, s1);
    }}"""
      )
    blk.append("BAR();")
    for k in range(3):
      h = hb + k
      blk.append(
        f"""{{
      const u64 ob = (pb + {h}ull) * 256ull;
      part_o[ob + tidx]        = Q_s[{k}u*1024u + tidx]        + Q_s[{k}u*1024u + 256u + tidx] + Q_s[{k}u*1024u + 512u + tidx] + Q_s[{k}u*1024u + 768u + tidx];
      part_o[ob + 128u + tidx] = Q_s[{k}u*1024u + 128u + tidx] + Q_s[{k}u*1024u + 384u + tidx] + Q_s[{k}u*1024u + 640u + tidx] + Q_s[{k}u*1024u + 896u + tidx];
    }}"""
      )
    if hb + 3 < 12:
      blk.append("BAR();")
    epilogue_chunks.append("\n  ".join(blk))
  return acc_decl, head_loop, ml_store, "\n  ".join(epilogue_chunks)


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
  acc_decl, head_loop, ml_store, epilogue_body = _decode_splitk_head_snippets()
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q_in,
    const u8* __restrict__ kv_pool,
    const i32* __restrict__ page_table,
    const i32* __restrict__ seq_ids,
    const i32* __restrict__ selected_ids,
    const i32* __restrict__ selected_counts) {{
  __attribute__((shared)) float Q_s[12 * 256];
  __attribute__((shared)) float mw[4 * 12];
  __attribute__((shared)) float lw[4 * 12];
  __attribute__((shared)) float ww[4 * 12];

  const u32 wgid = wg_id();
  const u32 sp   = wgid % {n_splits}u;
  const u32 tmp  = wgid / {n_splits}u;
  const u32 kvh  = tmp % {n_head_kv}u;
  const u32 qi   = tmp / {n_head_kv}u;
  if (qi >= {T}u) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id();
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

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
  const u64 pb = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull;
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
  acc_decl, head_loop, ml_store, epilogue_body = _decode_splitk_head_snippets()
  return _QSA_HEADER + rf"""
KERNEL({kname}, 128)(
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
  __attribute__((shared)) float mw[4 * 12];
  __attribute__((shared)) float lw[4 * 12];
  __attribute__((shared)) float ww[4 * 12];

  const u32 wgid = wg_id();
  const u32 sp   = wgid % {n_splits}u;
  const u32 tmp  = wgid / {n_splits}u;
  const u32 kvh  = tmp % {n_head_kv}u;
  const u32 qi   = tmp / {n_head_kv}u;
  if (qi >= {T}u) return;

  const u32 tidx = tid(), wave = tidx >> 5, lane = lane_id();
  const i32 seq_id = seq_ids[qi];
  const i32 n_sel  = selected_counts[qi];
  const i32* sel_q = selected_ids + (u64)qi * {max_sel}ull;
  const i32* pt_q  = page_table + (u64)seq_id * {max_pages}ull;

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
  const u64 pb = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull;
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
  if n_splits <= 256:
    return _QSA_HEADER + rf"""
KERNEL({kname}, 256)(
    float* __restrict__ out,
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ gate_in) {{
  __attribute__((shared)) float o_s[5 * 256];
  __attribute__((shared)) float s_w[{n_splits}];
  __attribute__((shared)) float s_red[8];
  __attribute__((shared)) float s_red2[8];

  const u32 idx = wg_id();
  const u32 qi  = idx / {n_head}u;
  const u32 h   = idx % {n_head}u;
  if (qi >= {T}u) return;
  const u32 kvh = h / 12u;
  const u32 hr  = h % 12u;
  const u32 d   = tid();
  const u32 wave = d >> 5, lane = lane_id();
  const u64 p_base = ((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull * 12ull + hr;

  float my_m = -1e30f, my_l = 0.0f;
  if (d < {n_splits}u) {{
    my_m = part_m[p_base + (u64)d * 12ull];
    my_l = part_l[p_base + (u64)d * 12ull];
  }}
  const float wm = wave_max(my_m);
  if (lane == 0u) s_red[wave] = wm;
  BAR();
  const float gm = __builtin_fmaxf(
      __builtin_fmaxf(__builtin_fmaxf(s_red[0], s_red[1]), __builtin_fmaxf(s_red[2], s_red[3])),
      __builtin_fmaxf(__builtin_fmaxf(s_red[4], s_red[5]), __builtin_fmaxf(s_red[6], s_red[7])));
  const float my_w = (my_l > 0.0f) ? qsa_expf(my_m - gm) : 0.0f;
  if (d < {n_splits}u) s_w[d] = my_w;
  const float wl = wave_sum(my_w * my_l);
  if (lane == 0u) s_red2[wave] = wl;
  BAR();
  const float gl = s_red2[0] + s_red2[1] + s_red2[2] + s_red2[3] + s_red2[4] + s_red2[5] + s_red2[6] + s_red2[7];
  const float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

  const u32 grp = d >> 6, c64 = d & 63u;
  f32x4 acc4 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  #pragma nounroll
  for (u32 sp = grp; sp < {n_splits}u; sp += 4u) {{
    const float w = s_w[sp];
    if (w > 0.0f) {{
      const f32x4 pv = ld_f32x4(part_o + (p_base + (u64)sp * 12ull) * 256ull + c64 * 4u);
      acc4.x = __builtin_fmaf(w, pv.x, acc4.x);
      acc4.y = __builtin_fmaf(w, pv.y, acc4.y);
      acc4.z = __builtin_fmaf(w, pv.z, acc4.z);
      acc4.w = __builtin_fmaf(w, pv.w, acc4.w);
    }}
  }}
  st_f32x4(o_s + grp * 256u + c64 * 4u, acc4);
  BAR();
  const float acc_sum = (o_s[d] + o_s[256u + d] + o_s[512u + d] + o_s[768u + d]) * inv_gl;
  float val = fwht256_wg256_1bar(acc_sum, o_s + 1024u, d);
  {sign_unrot}
  const u64 out_off = ((u64)qi * {n_head}ull + (u64)h) * 256ull + d;
  out[out_off] = val * qsa_sigmoid(gate_in[out_off]);
}}
"""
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

  float acc = 0.0f, gl = 0.0f;
  #pragma nounroll
  for (u32 sp = 0u; sp < {n_splits}u; ++sp) {{
    const u64 p_idx = (((u64)qi * {n_head_kv}ull + (u64)kvh) * {n_splits}ull + (u64)sp) * 12ull + hr;
    const float m = part_m[p_idx], l = part_l[p_idx];
    if (l > 0.0f) {{
      const float w = qsa_expf(m - gm);
      acc = __builtin_fmaf(w, part_o[p_idx * 256ull + d], acc);
      gl  = __builtin_fmaf(w, l, gl);
    }}
  }}
  float val = fwht256_wg256_1bar((gl > 0.0f) ? (acc / gl) : 0.0f, o_s, d);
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



def qsa_indexer_qk_proj_bf16_src(T: int, *, K: int = 2560, Nk: int = 128, Nq: int = 512, name: str = "qsa_indexer_qk_proj_bf16") -> str:
  """Fused RDNA3 Wave32 BF16 GEMV for QSA indexer k_proj[128,2560] + q_proj[512,2560] (T=1..16).

  Eliminates TinyGrad naive BF16 reduction kernels (`r_8_2_16_4_4_640_4` = 3.82ms -> ~0.18ms on T=8).
  160 WGs x 128 threads (4 waves/WG, 1 wave/row), 128-bit coalesced u32x4 weight loads, LDS X tile.
  """
  assert 1 <= T <= 16 and K % 256 == 0 and Nk % 4 == 0 and Nq % 4 == 0
  NK_WGS = Nk // 4
  # Unroll token accumulation in registers
  acc_decl = "\n".join(f"  float a{t} = 0.0f;" for t in range(T))
  fma_lines = []
  for t in range(T):
    fma_lines.append(
      f"    {{ const f32x4 x0 = ld_f32x4(s_x + {t}u * 256u + lane * 8u);"
      f" const f32x4 x1 = ld_f32x4(s_x + {t}u * 256u + lane * 8u + 4u);"
      f" a{t} = __builtin_fmaf(w0, x0[0], a{t}); a{t} = __builtin_fmaf(w1, x0[1], a{t});"
      f" a{t} = __builtin_fmaf(w2, x0[2], a{t}); a{t} = __builtin_fmaf(w3, x0[3], a{t});"
      f" a{t} = __builtin_fmaf(w4, x1[0], a{t}); a{t} = __builtin_fmaf(w5, x1[1], a{t});"
      f" a{t} = __builtin_fmaf(w6, x1[2], a{t}); a{t} = __builtin_fmaf(w7, x1[3], a{t}); }}"
    )
  fma_block = "\n".join(fma_lines)
  red_lines = []
  for t in range(T):
    red_lines.append(
      f"  a{t} = wave_sum(a{t});"
      f" if (lane == 0u) {{ if (is_k) out_k[(u64){t}u * {Nk}ull + row] = a{t}; else out_q[(u64){t}u * {Nq}ull + row] = a{t}; }}"
    )
  red_block = "\n".join(red_lines)

  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ out_k,
    float* __restrict__ out_q,
    const float* __restrict__ x_f32,
    const u16* __restrict__ w_k,
    const u16* __restrict__ w_q) {{
  __attribute__((shared, aligned(16))) float s_x[{T} * 256];
  const u32 wgid = wg_id();
  const u32 tidx = tid();
  const u32 wave = tidx >> 5;
  const u32 lane = lane_id();
  const bool is_k = (wgid < {NK_WGS}u);
  const u32 row = is_k ? (wgid * 4u + wave) : ((wgid - {NK_WGS}u) * 4u + wave);
  const u16* w_row = (is_k ? w_k : w_q) + (u64)row * {K}ull;
{acc_decl}
  #pragma clang loop unroll(disable)
  for (u32 k0 = 0u; k0 < {K}u; k0 += 256u) {{
    for (u32 e = tidx; e < {T}u * 256u; e += 128u) {{
      const u32 tk = e >> 8;
      const u32 kk = e & 255u;
      s_x[e] = bf16_to_f32(f32_to_bf16_bits(x_f32[(u64)tk * {K}ull + (u64)(k0 + kk)]));
    }}
    BAR();
    const u32x4 wv = ld_u32x4((const u8*)(w_row + k0 + lane * 8u));
    const float w0 = bf16_to_f32(wv.x & 0xffffu), w1 = bf16_to_f32(wv.x >> 16);
    const float w2 = bf16_to_f32(wv.y & 0xffffu), w3 = bf16_to_f32(wv.y >> 16);
    const float w4 = bf16_to_f32(wv.z & 0xffffu), w5 = bf16_to_f32(wv.z >> 16);
    const float w6 = bf16_to_f32(wv.w & 0xffffu), w7 = bf16_to_f32(wv.w >> 16);
{fma_block}
    BAR();
  }}
{red_block}
}}
"""


def qsa_indexer_qk_proj_bf16(
  mixed_f32: Tensor,
  w_idx_k: Tensor,
  w_idx_q: Tensor,
  T: int,
) -> Tuple[Tensor, Tensor]:
  """Fused Wave32 BF16 GEMV computing (idx_raw[T, 128], q_idx_in[T, 512]) from mixed_f32[T, 2560]."""
  dev, arch = mixed_f32.device, get_device_arch(mixed_f32.device)
  Nk, K = int(w_idx_k.shape[0]), int(w_idx_k.shape[1])
  Nq = int(w_idx_q.shape[0])
  name = f"qsa_idx_qk_proj_bf16_t{T}"
  src = qsa_indexer_qk_proj_bf16_src(T, K=K, Nk=Nk, Nq=Nq, name=name)
  out_k = Tensor.empty(T * Nk, dtype=dtypes.float32, device=dev)
  out_q = Tensor.empty(T * Nq, dtype=dtypes.float32, device=dev)
  n_wgs = (Nk + Nq) // 4
  outs = out_k.custom_kernel(
    out_q,
    mixed_f32.reshape(-1),
    w_idx_k.bitcast(dtypes.uint16).reshape(-1),
    w_idx_q.bitcast(dtypes.uint16).reshape(-1),
    fxn=make_program_fxn(name, src, n_wgs, 128, Estimates(ops=2 * T * K * (Nk + Nq), mem=(Nk + Nq) * K * 2 + T * K * 4), arch),
  )
  return outs[0].reshape(T, Nk), outs[1].reshape(T, Nq)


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
  emit_snap: bool = False,
  n_valid_dev: Optional[Tensor] = None,
):
  """Append T raw indexer keys into BF16 pooled indexer cache (4-cell pooling + first-cell RoPE)."""
  T = int(idx_raw.shape[0])
  max_blocks = int(idx_pooled_bf16.numel()) // IDX_KEY_DIM
  dev, arch = idx_raw.device, get_device_arch(idx_raw.device)
  use_par = (not emit_snap and T >= 16)
  has_nv = use_par and (n_valid_dev is not None)
  if use_par:
    n_wgs = (T + 3) // 4
    kname = f"qsa_indexer_append_bf16_par_t{T}_mb{max_blocks}" + ("_nv" if has_nv else "")
    src = qsa_indexer_append_bf16_parallel_src(T, eps=eps, max_blocks=max_blocks, kernel_name=kname, has_n_valid=has_nv)
    prog = make_program_fxn(kname, src, n_wgs, 128, Estimates(ops=T * 2048, mem=T * 1024), arch=arch)
  else:
    suf = "_snap" if emit_snap else ""
    kname = f"qsa_indexer_append_bf16_t{T}_mb{max_blocks}{suf}"
    src = qsa_indexer_append_bf16_src(T, eps=eps, max_blocks=max_blocks, emit_snap=emit_snap, kernel_name=kname)
    prog = make_program_fxn(kname, src, 1, 128, Estimates(ops=T * 2048, mem=T * 1024), arch=arch)
  if emit_snap:
    snap_tail = Tensor.empty(T * 3 * IDX_KEY_DIM, dtype=dtypes.float32, device=dev)
    outs = idx_pooled_bf16.reshape(-1).custom_kernel(
      idx_tail.reshape(-1), idx_dead.reshape(-1), snap_tail,
      idx_raw.reshape(-1), w_idx_k_norm.reshape(-1),
      cos_tab.reshape(-1), sin_tab.reshape(-1), positions.reshape(-1),
      fxn=prog,
    )
    return (
      outs[0].reshape(idx_pooled_bf16.shape),
      outs[1].reshape(3, IDX_KEY_DIM),
      outs[2].reshape(IDX_KEY_DIM),
      outs[3].reshape(T, 3, IDX_KEY_DIM),
    )
  extra = (n_valid_dev.reshape(-1),) if has_nv else ()
  outs = idx_pooled_bf16.reshape(-1).custom_kernel(
    idx_tail.reshape(-1), idx_dead.reshape(-1),
    idx_raw.reshape(-1), w_idx_k_norm.reshape(-1),
    cos_tab.reshape(-1), sin_tab.reshape(-1), positions.reshape(-1),
    *extra,
    fxn=prog,
  )
  return outs[0].reshape(idx_pooled_bf16.shape), outs[1].reshape(3, IDX_KEY_DIM), outs[2].reshape(IDX_KEY_DIM)


def qsa_indexer_tail_rollback(
  idx_pooled_bf16: Tensor,
  idx_tail: Tensor,
  idx_dead: Tensor,
  snap_tail: Tensor,
  params: Tensor,
) -> Tuple[Tensor, Tensor]:
  """Speculative rollback of QSA indexer tail and spare dead block to accept_idx."""
  max_blocks = int(idx_pooled_bf16.numel()) // IDX_KEY_DIM
  dev, arch = idx_tail.device, get_device_arch(idx_tail.device)
  kname = f"qsa_indexer_tail_rollback_mb{max_blocks}"
  src = qsa_indexer_tail_rollback_src(max_blocks=max_blocks, kernel_name=kname)
  prog = make_program_fxn(kname, src, 1, 128, Estimates(ops=512, mem=4096), arch=arch)
  outs = idx_pooled_bf16.reshape(-1).custom_kernel(
    idx_tail.reshape(-1), idx_dead.reshape(-1), snap_tail.reshape(-1), params.reshape(-1),
    fxn=prog,
  )
  return outs[0].reshape(idx_pooled_bf16.shape), outs[1].reshape(3, IDX_KEY_DIM)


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
  dev, arch = q_idx_bf16.device, get_device_arch(q_idx_bf16.device)
  sel_ids = Tensor.empty(nq * IDX_TOP_K_CELLS, dtype=dtypes.int32, device=dev)
  sel_blks = Tensor.empty(nq * IDX_TOP_K_BLOCKS, dtype=dtypes.int32, device=dev)
  sel_cnt = Tensor.empty(nq, dtype=dtypes.int32, device=dev)

  if max_blocks <= IDX_TOP_K_BLOCKS:
    kname_bp = f"qsa_indexer_fast_bypass_nq{nq}"
    src_bp = qsa_indexer_fast_bypass_src(nq, kernel_name=kname_bp)
    est_bp = Estimates(ops=nq * 2048, mem=nq * 2560 * 4)
    outs = sel_ids.custom_kernel(
      sel_blks, sel_cnt, query_positions.reshape(-1), total_blocks_dev.reshape(-1),
      fxn=make_program_fxn(kname_bp, src_bp, nq, 256, est_bp, arch=arch),
    )
    return outs[0].reshape(nq, IDX_TOP_K_CELLS), outs[1].reshape(nq, IDX_TOP_K_BLOCKS), outs[2].reshape(nq)

  if nq * max_blocks <= 4_194_304:
    if nq == 1:
      target_stripe = max(8, ((max_blocks + 127) // 128 + 3) // 4 * 4)
      eff_stripe = target_stripe if stripe_blocks == 4096 else max(4, (min(stripe_blocks, target_stripe) // 4) * 4)
    elif nq <= 8:
      target_stripes = 256 if max_blocks >= 4096 else 128
      target_stripe = max(32, ((max_blocks + target_stripes - 1) // target_stripes + 31) // 32 * 32)
      eff_stripe = target_stripe if stripe_blocks == 4096 else max(16, (min(stripe_blocks, target_stripe) // 16) * 16)
    else:
      q_tiles = (nq + 15) // 16
      target_stripes = max(1, (192 + q_tiles - 1) // q_tiles)
      min_sb = 16 if nq <= 16 else 32
      target_stripe = max(min_sb, ((max_blocks + target_stripes - 1) // target_stripes + 15) // 16 * 16)
      eff_stripe = target_stripe if stripe_blocks == 4096 else max(16, (min(stripe_blocks, target_stripe) // 16) * 16)
    n_stripes = max(1, (max_blocks + eff_stripe - 1) // eff_stripe)
    scores = Tensor.empty(nq * max_blocks, dtype=dtypes.float32, device=dev)

    if nq == 1:
      kname1 = f"qsa_indexer_bf16_decode_pass1_mb{max_blocks}_sb{eff_stripe}"
      src1 = qsa_indexer_bf16_decode_pass1_src(max_blocks, eff_stripe, kernel_name=kname1)
      grid1 = n_stripes
    else:
      q_tiles = (nq + 15) // 16
      kname1 = f"qsa_indexer_bf16_wmma_dense_pass1_nq{nq}_mb{max_blocks}_s{n_stripes}_sb{eff_stripe}"
      src1 = qsa_indexer_bf16_wmma_dense_pass1_src(nq, max_blocks, n_stripes, eff_stripe, kernel_name=kname1)
      grid1 = q_tiles * n_stripes

    est1 = Estimates(ops=nq * max_blocks * 4 * 256, mem=max_blocks * 256 + nq * max_blocks * 4)
    outs1 = scores.custom_kernel(
      idx_pooled_bf16.reshape(-1), q_idx_bf16.reshape(-1), idx_dead.reshape(-1),
      query_positions.reshape(-1), total_blocks_dev.reshape(-1),
      fxn=make_program_fxn(kname1, src1, grid1, 128, est1, arch=arch),
    )

    kname2 = f"qsa_indexer_bf16_dense_topk_pass2_nq{nq}_mb{max_blocks}"
    src2 = qsa_indexer_bf16_dense_topk_pass2_src(nq, max_blocks, kernel_name=kname2)
    est2 = Estimates(ops=nq * max_blocks * 8, mem=nq * (max_blocks + 2560) * 4)
    outs2 = sel_ids.custom_kernel(
      sel_blks, sel_cnt, outs1[0], query_positions.reshape(-1), total_blocks_dev.reshape(-1),
      fxn=make_program_fxn(kname2, src2, nq, 256, est2, arch=arch),
    )
    return outs2[0].reshape(nq, IDX_TOP_K_CELLS), outs2[1].reshape(nq, IDX_TOP_K_BLOCKS), outs2[2].reshape(nq)

  # Tile the query axis, keeping the full causal score row until exact radix
  # selection. Avoid repeatedly merging each 32-key tile into 512 candidates.
  # Each pass returns AFTER nodes for all buffers. Thread the scratch buffer
  # through both calls so TinyJit cannot overlap a read with the next overwrite.
  if nq >= 16 and nq % 16 == 0 and stripe_blocks == 4096 and os.getenv("FLASH_NEXT_TILED_QSA", "1") == "1":
    pitch = (max_blocks + 3) & ~3
    rows = nq
    while rows * pitch > 16 * 1024**2 and rows % 32 == 0:
      rows //= 2
    if rows * pitch <= 16 * 1024**2:
      stripes = max(1, (512 + rows // 16 - 1) // (rows // 16))
      name = f"qsa_tile_score_q{rows}_mb{pitch}_s{stripes}"
      src = qsa_indexer_bf16_wmma_dense_pass1_src(rows, pitch, stripes, 16, name, tiled=True)
      score = make_program_fxn(name, src, (rows // 16) * stripes, 128,
                               Estimates(ops=rows*pitch*1024, mem=pitch*256 + rows*pitch*4), arch=arch)
      name = f"qsa_tile_select_q{rows}_mb{pitch}"
      src = qsa_indexer_bf16_dense_topk_pass2_src(rows, pitch, name, tiled=True)
      select = make_program_fxn(name, src, rows, 256, Estimates(ops=rows*pitch*8, mem=rows*(pitch+2560)*4), arch=arch)
      scratch = Tensor.empty(rows * pitch, dtype=dtypes.float32, device=dev)
      pos, total = query_positions.reshape(-1), total_blocks_dev.reshape(-1)
      for start in range(0, nq, rows):
        offset = Tensor.full((1,), start, dtype=dtypes.int32, device=dev).contiguous()
        scratch = scratch.custom_kernel(idx_pooled_bf16.reshape(-1), q_idx_bf16.reshape(-1), idx_dead.reshape(-1),
                                        pos, total, offset, fxn=score)[0]
        sel_ids, sel_blks, sel_cnt, scratch = sel_ids.custom_kernel(
          sel_blks, sel_cnt, scratch, pos, total, offset, fxn=select)[:4]
      return sel_ids.reshape(nq, IDX_TOP_K_CELLS), sel_blks.reshape(nq, IDX_TOP_K_BLOCKS), sel_cnt.reshape(nq)

  q_tiles = (nq + 15) // 16
  if stripe_blocks == 4096:
    # Cap cand_scores + cand_blocks pair to <= 64 MiB/card across ALL contexts (128K..1M) so
    # 256K..1M growth never triggers a 260-2056 MiB allocation failure in qsa_jit.
    # At nq=2048 (q_tiles=128), n_stripes=8 yields 1024 WGs (10.7 WGs/CU on 96-CU gfx1100)
    # and cuts Pass 2 merge work by 4x (33 -> 8 stripes).
    max_stripes = max(1, min(16, (8 * 1024 * 1024) // max(1, nq * 512)))
    eff_stripe = max(1024, ((max_blocks + max_stripes - 1) // max_stripes + 15) // 16 * 16)
  else:
    eff_stripe = max(512, (stripe_blocks // 16) * 16)
  n_stripes = max(1, (max_blocks + eff_stripe - 1) // eff_stripe)

  kname1 = f"qsa_indexer_bf16_wmma_pass1_nq{nq}_s{n_stripes}_sb{eff_stripe}"
  src1 = qsa_indexer_bf16_wmma_pass1_src(nq, n_stripes, stripe_blocks=eff_stripe, kernel_name=kname1)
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
  est2 = Estimates(ops=nq * n_stripes * 512 * 16, mem=nq * (n_stripes * 512 * 8 + 2560 * 4))
  outs2 = sel_ids.custom_kernel(
    sel_blks, sel_cnt, outs1[0], outs1[1], query_positions.reshape(-1), total_blocks_dev.reshape(-1),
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
  total_base = T * n_head_kv
  if total_base * n_splits < 96:
    eff_splits = max(n_splits, min(96, ((96 + total_base - 1) // total_base + 15) // 16 * 16))
  else:
    eff_splits = n_splits

  dev, arch = q_in.device, get_device_arch(q_in.device)
  part_o = Tensor.empty(T * n_head_kv * eff_splits * 12 * HEAD_DIM, dtype=dtypes.float32, device=dev)
  part_m = Tensor.empty(T * n_head_kv * eff_splits * 12, dtype=dtypes.float32, device=dev)
  part_l = Tensor.empty(T * n_head_kv * eff_splits * 12, dtype=dtypes.float32, device=dev)
  est1 = Estimates(ops=T * n_head * max_sel * HEAD_DIM * 4, mem=T * n_head_kv * max_sel * (408 if codec == "k8v4" else 224))

  if codec == "k8v4":
    kname1 = f"qsa_paged_decode_splitk_k8v4_t{T}_h{n_head}_sp{eff_splits}"
    src1 = qsa_paged_decode_splitk_k8v4_src(
      T, n_head=n_head, n_head_kv=n_head_kv, n_splits=eff_splits,
      max_pages=max_pages, max_sel=max_sel, kernel_name=kname1,
    )
    p_outs = part_o.custom_kernel(
      part_m, part_l,
      q_in.reshape(-1), kv_pool.reshape(-1), page_table.reshape(-1),
      seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      fxn=make_program_fxn(kname1, src1, T * n_head_kv * eff_splits, 128, est1, arch=arch),
    )
  elif codec == "t3tcq":
    cbk, cbv = get_tcq_codebook_tensors(dev)
    kname1 = f"qsa_paged_decode_splitk_t3tcq_t{T}_h{n_head}_sp{eff_splits}"
    src1 = qsa_paged_decode_splitk_t3tcq_src(
      T, n_head=n_head, n_head_kv=n_head_kv, n_splits=eff_splits,
      max_pages=max_pages, max_sel=max_sel, kernel_name=kname1,
    )
    p_outs = part_o.custom_kernel(
      part_m, part_l,
      q_in.reshape(-1), kv_pool.reshape(-1), page_table.reshape(-1),
      seq_ids.reshape(-1), selected_ids.reshape(-1), selected_counts.reshape(-1),
      cbk.reshape(-1), cbv.reshape(-1),
      fxn=make_program_fxn(kname1, src1, T * n_head_kv * eff_splits, 128, est1, arch=arch),
    )
  else:
    raise ValueError(f"Unsupported KV codec: {codec!r}")

  tag = "t3tcq" if codec == "t3tcq" else "k8v4"
  kname2 = f"qsa_decode_splitk_merge_t{T}_h{n_head}_sp{eff_splits}_{tag}"
  src2 = qsa_decode_splitk_merge_src(
    T, n_head=n_head, n_head_kv=n_head_kv, n_splits=eff_splits,
    t3tcq_unrotate=(codec == "t3tcq"), kernel_name=kname2,
  )
  out = Tensor.empty(T * n_head * HEAD_DIM, dtype=dtypes.float32, device=dev)
  est2 = Estimates(ops=T * n_head * eff_splits * HEAD_DIM * 4, mem=T * n_head * eff_splits * HEAD_DIM * 4)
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
    ("qsa_prep_and_append_k8v4_t1_h12_kv1",                     qsa_prep_and_append_k8v4_src(1, n_head=12, n_head_kv=1)),
    ("qsa_prep_and_append_k8v4_t64_h24_kv2",                    qsa_prep_and_append_k8v4_src(64, n_head=24, n_head_kv=2)),
    ("qsa_prep_and_append_t3tcq_t1_h12_kv1",                    qsa_prep_and_append_t3tcq_src(1, n_head=12, n_head_kv=1)),
    ("qsa_indexer_append_bf16_t8",                              qsa_indexer_append_bf16_src(8)),
    ("qsa_indexer_q_prep_bf16_t64",                             qsa_indexer_q_prep_bf16_src(64)),
    ("qsa_indexer_fast_bypass_nq1",                             qsa_indexer_fast_bypass_src(1)),
    ("qsa_indexer_bf16_decode_pass1_mb8192_sb64",               qsa_indexer_bf16_decode_pass1_src(8192, 64)),
    ("qsa_indexer_bf16_wmma_dense_pass1_nq8_mb8192_s256_sb32",  qsa_indexer_bf16_wmma_dense_pass1_src(8, 8192, 256, 32)),
    ("qsa_indexer_bf16_dense_topk_pass2_nq8_mb8192",            qsa_indexer_bf16_dense_topk_pass2_src(8, 8192)),
    ("qsa_indexer_bf16_wmma_dense_pass1_nq64_mb8192_s48_sb176", qsa_indexer_bf16_wmma_dense_pass1_src(64, 8192, 48, 176)),
    ("qsa_indexer_bf16_dense_topk_pass2_nq64_mb8192",           qsa_indexer_bf16_dense_topk_pass2_src(64, 8192)),
    ("qsa_indexer_bf16_wmma_pass1_nq64_s4_sb4096",              qsa_indexer_bf16_wmma_pass1_src(64, n_stripes=4, stripe_blocks=4096)),
    ("qsa_indexer_bf16_wmma_topk_pass2_nq64_s4",                qsa_indexer_bf16_wmma_topk_pass2_src(64, n_stripes=4)),
    ("qsa_paged_prefill_wmma_k8v4_nq64_h12_kv1",                qsa_paged_prefill_wmma_k8v4_src(64, n_head=12, n_head_kv=1)),
    ("qsa_paged_prefill_wmma_t3tcq_nq64_h12_kv1",               qsa_paged_prefill_wmma_t3tcq_src(64, n_head=12, n_head_kv=1)),
    ("qsa_indexer_bf16_wmma_pass1_nq1024_s16_sb1024",           qsa_indexer_bf16_wmma_pass1_src(1024, n_stripes=16, stripe_blocks=1024)),
    ("qsa_indexer_bf16_wmma_topk_pass2_nq1024_s16",             qsa_indexer_bf16_wmma_topk_pass2_src(1024, n_stripes=16)),
    ("qsa_paged_prefill_wmma_k8v4_nq1024_h12_kv1",              qsa_paged_prefill_wmma_k8v4_src(1024, n_head=12, n_head_kv=1)),
    ("qsa_paged_prefill_wmma_t3tcq_nq1024_h12_kv1",             qsa_paged_prefill_wmma_t3tcq_src(1024, n_head=12, n_head_kv=1)),
    ("qsa_paged_decode_splitk_k8v4_t1_h12_sp16",                qsa_paged_decode_splitk_k8v4_src(1, n_head=12, n_head_kv=1, n_splits=16)),
    ("qsa_paged_decode_splitk_k8v4_t1_h12_sp96",                qsa_paged_decode_splitk_k8v4_src(1, n_head=12, n_head_kv=1, n_splits=96)),
    ("qsa_paged_decode_splitk_t3tcq_t1_h12_sp16",               qsa_paged_decode_splitk_t3tcq_src(1, n_head=12, n_head_kv=1, n_splits=16)),
    ("qsa_paged_decode_splitk_t3tcq_t1_h12_sp96",               qsa_paged_decode_splitk_t3tcq_src(1, n_head=12, n_head_kv=1, n_splits=96)),
    ("qsa_decode_splitk_merge_t1_h12_sp16_k8v4",                qsa_decode_splitk_merge_src(1, n_head=12, n_head_kv=1, n_splits=16, t3tcq_unrotate=False)),
    ("qsa_decode_splitk_merge_t1_h12_sp96_k8v4",                qsa_decode_splitk_merge_src(1, n_head=12, n_head_kv=1, n_splits=96, t3tcq_unrotate=False)),
    ("qsa_decode_splitk_merge_t1_h12_sp16_t3tcq",               qsa_decode_splitk_merge_src(1, n_head=12, n_head_kv=1, n_splits=16, t3tcq_unrotate=True)),
    ("qsa_decode_splitk_merge_t1_h12_sp96_t3tcq",               qsa_decode_splitk_merge_src(1, n_head=12, n_head_kv=1, n_splits=96, t3tcq_unrotate=True)),
  ]

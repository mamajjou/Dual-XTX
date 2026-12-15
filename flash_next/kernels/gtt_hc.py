"""RDNA3 (gfx1100) lock-free coherent GTT AllReduce and Hyper-Connection (HC) kernels.

Key hardware properties enforced:
  - Lock-free coherent uncached GTT host-memory mailbox with ZERO 64-bit PCIe atomics
    (required for hippo Card 0 X570 PCIe x4 with NO_ATOMICS_64_BIT).
  - Double-buffered slots (set = tag & 1), non-atomic 32-bit monotonic flag write after
    sys_fence_release(), realtime_clock64() watchdog spin-poll, sys_fence_acquire(), and
    volatile (glc/dlc) uncached loads.
  - Deterministic card-order FP32 summation (rank 0 + rank 1) so AMD:0 and AMD:1 stay
    bit-identical after every AllReduce.
  - Exact Qwen3.8-Flash-Next HC math (hc=4, n_embd=2560, hc_lr=320, raw Q8_0 weights,
    /4.0 scaling on down and inject, BF16 or FP32 residual streams).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from tinygrad import Tensor, dtypes
from tinygrad.renderer import Estimates

from flash_next.kernels.compiler import (
  RDNA3_PRELUDE,
  get_device_arch,
  make_gtt_va_table,
  make_program_fxn,
)
from flash_next.kernels.q8_linear import (
  Q8_0_BLOCK_BYTES,
  Q8_1_BLOCK_BYTES,
  q8_wmma_prefill,
)


HC = 4
N_EMBD = 2560
HC_DIM = HC * N_EMBD  # 10240
HC_LR = 320
HC_ROWS = HC_LR + HC  # 324
HC_SL = 512
HC_NS = HC_DIM // HC_SL  # 20 slices of 512 (5 slices per stream)
HC_SPS = N_EMBD // HC_SL  # 5 slices per stream
HC_RPG = 96
HC_RG = (HC_ROWS + HC_RPG - 1) // HC_RPG  # 4 row groups
HC_BLOCKS = HC_NS * HC_RG  # 80 blocks (<= 96 CUs on RX 7900 XTX!)

# 1.2 seconds at 100 MHz RDNA3 realtime clock (MSG_RTN_GET_REALTIME), safely below Linux amdgpu.lockup_timeout=2000ms
GTT_WATCHDOG_TICKS = 160_000_000

# 36-byte aligned Q8 GTT packet per 32 floats: [f32 scale (4B), i8 qs[32] (32B)]
GTT_Q8_BLOCK_BYTES = 36


# Shared device helper snippet for coherent GTT signal/wait, grid sync, and Q8 packing
_GTT_DEVICE_HELPERS = rf"""
// Mailbox VA table layout (per-card independent uint64[8] buffer -> zero HCQ2 DepsTracker deadlock!):
//   mbox_vas[0]: my_data_va        (uncached GTT data slot this card writes)
//   mbox_vas[1]: peer_data_va      (uncached GTT data slot peer writes)
//   mbox_vas[2]: my_flag_va        (uncached GTT u32 flags this card writes)
//   mbox_vas[3]: peer_flag_va      (uncached GTT u32 flags peer writes)
//   mbox_vas[4]: err_va            (u32 error status bitmask: bit0=GTT timeout, bit1=NaN/ovf, bit2=bar timeout)
//   mbox_vas[5]: slot_stride_bytes (byte stride between double-buffer set 0 and set 1 in data slot)
//   mbox_vas[6]: flag_stride_u32   (u32 stride between double-buffer set 0 and set 1 in flag slot)
//   mbox_vas[7]: rank              (0 or 1, for deterministic rank0 + rank1 FP32 addition)

DEV void gtt_signal_block(u32* my_flag_base, u32 block_idx, u32 tag) {{
  BAR();
  if (tid() == 0u) {{
    sys_fence_release();
    st_u32_volatile(my_flag_base + block_idx, tag);
  }}
}}

DEV void gtt_wait_block(const u32* peer_flag_base, u32 block_idx, u32 tag, u32* err_ptr) {{
  if (tid() == 0u) {{
    const u64 t0 = realtime_clock64();
    while (ld_u32_volatile(peer_flag_base + block_idx) != tag) {{
      if (realtime_clock64() - t0 > {GTT_WATCHDOG_TICKS}ull) {{
        st_u32_volatile(err_ptr, ld_u32_volatile(err_ptr) | 1u);
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
    sys_fence_acquire();
  }}
  BAR();
}}

// Device-local GDDR6 grid barrier (atomic wrap modulo multiple of grid size g, zero host reset).
// ONLY touches device-local VRAM counter (32-bit CAS), NEVER PCIe GTT!
DEV void device_grid_sync(u32* bar_ptr, u32* err_ptr, u32 g) {{
  dev_fence_release();
  BAR();
  if (tid() == 0u) {{
    const u32 mod = (0xffffffffu / g) * g;
    u32 old = __atomic_load_n(bar_ptr, __ATOMIC_RELAXED);
    for (;;) {{
      const u32 nxt = (old + 1u >= mod) ? 0u : (old + 1u);
      if (__atomic_compare_exchange_n(bar_ptr, &old, nxt, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) break;
    }}
    const u32 base = old - (old % g);
    const u64 t0 = realtime_clock64();
    for (;;) {{
      const u32 cur = __atomic_load_n(bar_ptr, __ATOMIC_ACQUIRE);
      if (cur < base || cur >= base + g) break;
      if (realtime_clock64() - t0 > {GTT_WATCHDOG_TICKS}ull) {{
        st_u32_volatile(err_ptr, ld_u32_volatile(err_ptr) | 4u);
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
  }}
  BAR();
  dev_fence_acquire();
}}

// O(N) single-atomic_add device-local GDDR6 grid barrier using double-buffered counter slot.
// Zero CAS retry storm; caller clears (bslot ^ 1) after return while WGs are in-flight.
DEV void device_grid_sync_fast(u32* bar_slot_ptr, u32* err_ptr, u32 g) {{
  dev_fence_release();
  BAR();
  if (tid() == 0u) {{
    (void)__atomic_fetch_add(bar_slot_ptr, 1u, __ATOMIC_ACQ_REL);
    const u64 t0 = realtime_clock64();
    while (__atomic_load_n(bar_slot_ptr, __ATOMIC_ACQUIRE) < g) {{
      if (realtime_clock64() - t0 > {GTT_WATCHDOG_TICKS}ull) {{
        st_u32_volatile(err_ptr, ld_u32_volatile(err_ptr) | 4u);
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
  }}
  BAR();
  dev_fence_acquire();
}}

DEV float sub8_max(float v) {{
  v = __builtin_fmaxf(v, shfl_xor_c_f32<4u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<2u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<1u>(v));
  return v;
}}

DEV u32 pack_i8x4_scale(float f0, float f1, float f2, float f3, float d, float amax) {{
  if (amax == 0.0f) return 0u;
  const u32 b0 = (u32)(u8)(i8)(i32)fast_rintf(f0 / d);
  const u32 b1 = (u32)(u8)(i8)(i32)fast_rintf(f1 / d);
  const u32 b2 = (u32)(u8)(i8)(i32)fast_rintf(f2 / d);
  const u32 b3 = (u32)(u8)(i8)(i32)fast_rintf(f3 / d);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}}

// Coalesced 4-byte-aligned block_q8_1 store (8 x u32 stores instead of 32 x i8 byte stores).
DEV void q8_1_store_lane_u32(float xi, u8* blk_ptr, u32 lane) {{
  const float amax  = wave_max(__builtin_fabsf(xi));
  const float sum   = wave_sum(xi);
  const float d     = amax * (1.0f / 127.0f);
  const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
  const u32 qbyte   = (u32)(u8)((i8)(i32)fast_rintf(xi * inv_d));
  const u32 b1 = shfl_xor_c_u32<1u>(qbyte);
  const u32 b2 = shfl_xor_c_u32<2u>(qbyte);
  const u32 b3 = shfl_xor_c_u32<3u>(qbyte);
  u32* p32 = (u32*)blk_ptr;
  if (lane == 0u) p32[0] = pack_f16x2(d, sum);
  if ((lane & 3u) == 0u) {{
    p32[1u + (lane >> 2)] = qbyte | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }}
}}
"""


# -----------------------------------------------------------------------------
# 1. Lock-Free Coherent GTT AllReduce Kernels (128-bit u32x4 PCIe Burst, Decode BF16 & Prefill Q8)
# -----------------------------------------------------------------------------

def build_gtt_va_table(
  *,
  my_data_va: int,
  peer_data_va: int,
  my_flag_va: int,
  peer_flag_va: int,
  err_va: int,
  slot_stride_bytes: int,
  flag_stride_u32: int,
  rank: int,
  device: str,
) -> Tensor:
  """Build per-card uint64[8] GTT mailbox VA table (proven zero-deadlock on dual-GPU HCQ2 + @TinyJit)."""
  return make_gtt_va_table(
    [
      my_data_va,
      peer_data_va,
      my_flag_va,
      peer_flag_va,
      err_va,
      slot_stride_bytes,
      flag_stride_u32,
      rank,
    ],
    device=device,
  )


def gtt_allreduce_bf16_src(
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: Optional[int] = None,
  pre_written: bool = False,
  name: str = "gtt_allreduce_bf16",
) -> str:
  """128-bit u32x4 burst BF16 GTT AllReduce (8 BF16 elements = 16 bytes per flat_store_b128/flat_load_b128)."""
  assert N % 8 == 0 and 1 <= T <= 32
  NQ = N // 8  # 320 u32x4 quads per 2560-dim token (64-byte cacheline aligned!)
  TOTAL_QUADS = T * NQ
  N_BLK = n_blocks if n_blocks is not None else max(1, min(80, (TOTAL_QUADS + 255) // 256))
  SEG = (TOTAL_QUADS + N_BLK - 1) // N_BLK
  single_pass = (not pre_written) and (SEG <= 256)

  if single_pass:
    body = rf"""
  const u32 q = s0 + t_id;
  u32x4 own_q = (u32x4){{0u, 0u, 0u, 0u}};
  if (q < s1) {{
    const f32x4 lo = ld_f32x4(x_local + (u64)q * 8ull);
    const f32x4 hi = ld_f32x4(x_local + (u64)q * 8ull + 4ull);
    own_q = (u32x4){{
      pack_bf16x2(lo[0], lo[1]),
      pack_bf16x2(lo[2], lo[3]),
      pack_bf16x2(hi[0], hi[1]),
      pack_bf16x2(hi[2], hi[3]),
    }};
    st_u32x4_volatile(my_data + q, own_q);
  }}
  gtt_signal_block(my_flag, b, tag);
  gtt_wait_block(peer_flag, b, tag, err_ptr);
  if (q < s1) {{
    #pragma clang fp contract(off)
    const u32x4 peer_q = ld_u32x4_volatile(peer_data + q);
    const f32x4 o_lo = (f32x4){{
      bf16_to_f32(own_q.x), bf16_to_f32(own_q.x >> 16),
      bf16_to_f32(own_q.y), bf16_to_f32(own_q.y >> 16),
    }};
    const f32x4 o_hi = (f32x4){{
      bf16_to_f32(own_q.z), bf16_to_f32(own_q.z >> 16),
      bf16_to_f32(own_q.w), bf16_to_f32(own_q.w >> 16),
    }};
    const f32x4 p_lo = (f32x4){{
      bf16_to_f32(peer_q.x), bf16_to_f32(peer_q.x >> 16),
      bf16_to_f32(peer_q.y), bf16_to_f32(peer_q.y >> 16),
    }};
    const f32x4 p_hi = (f32x4){{
      bf16_to_f32(peer_q.z), bf16_to_f32(peer_q.z >> 16),
      bf16_to_f32(peer_q.w), bf16_to_f32(peer_q.w >> 16),
    }};
    st_f32x4(out + (u64)q * 8ull,        (rank == 0u) ? (o_lo + p_lo) : (p_lo + o_lo));
    st_f32x4(out + (u64)q * 8ull + 4ull, (rank == 0u) ? (o_hi + p_hi) : (p_hi + o_hi));
  }}"""
  else:
    body = rf"""
  {"" if pre_written else rf'''
  for (u32 q = s0 + t_id; q < s1; q += 256u) {{
    const f32x4 lo = ld_f32x4(x_local + (u64)q * 8ull);
    const f32x4 hi = ld_f32x4(x_local + (u64)q * 8ull + 4ull);
    const u32x4 pkt = (u32x4){{
      pack_bf16x2(lo[0], lo[1]),
      pack_bf16x2(lo[2], lo[3]),
      pack_bf16x2(hi[0], hi[1]),
      pack_bf16x2(hi[2], hi[3]),
    }};
    st_u32x4_volatile(my_data + q, pkt);
  }}
  gtt_signal_block(my_flag, b, tag);'''}

  gtt_wait_block(peer_flag, b, tag, err_ptr);

  for (u32 q = s0 + t_id; q < s1; q += 256u) {{
    #pragma clang fp contract(off)
    const f32x4 lo = ld_f32x4(x_local + (u64)q * 8ull);
    const f32x4 hi = ld_f32x4(x_local + (u64)q * 8ull + 4ull);
    const u32x4 own_q = (u32x4){{
      pack_bf16x2(lo[0], lo[1]),
      pack_bf16x2(lo[2], lo[3]),
      pack_bf16x2(hi[0], hi[1]),
      pack_bf16x2(hi[2], hi[3]),
    }};
    const u32x4 peer_q = ld_u32x4_volatile(peer_data + q);
    const f32x4 o_lo = (f32x4){{
      bf16_to_f32(own_q.x), bf16_to_f32(own_q.x >> 16),
      bf16_to_f32(own_q.y), bf16_to_f32(own_q.y >> 16),
    }};
    const f32x4 o_hi = (f32x4){{
      bf16_to_f32(own_q.z), bf16_to_f32(own_q.z >> 16),
      bf16_to_f32(own_q.w), bf16_to_f32(own_q.w >> 16),
    }};
    const f32x4 p_lo = (f32x4){{
      bf16_to_f32(peer_q.x), bf16_to_f32(peer_q.x >> 16),
      bf16_to_f32(peer_q.y), bf16_to_f32(peer_q.y >> 16),
    }};
    const f32x4 p_hi = (f32x4){{
      bf16_to_f32(peer_q.z), bf16_to_f32(peer_q.z >> 16),
      bf16_to_f32(peer_q.w), bf16_to_f32(peer_q.w >> 16),
    }};
    // Deterministic card order (rank 0 + rank 1) guarantees bit-identical FP32 outputs on both GPUs
    const f32x4 sum_lo = (rank == 0u) ? (o_lo + p_lo) : (p_lo + o_lo);
    const f32x4 sum_hi = (rank == 0u) ? (o_hi + p_hi) : (p_hi + o_hi);
    st_f32x4(out + (u64)q * 8ull, sum_lo);
    st_f32x4(out + (u64)q * 8ull + 4ull, sum_hi);
  }}"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf) {{
  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 rank = (u32)mbox_vas[7];

  u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
  u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
  const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
  u32* err_ptr = (u32*)mbox_vas[4];

  const u32 s0 = b * {SEG}u;
  const u32 s1 = (s0 + {SEG}u < {TOTAL_QUADS}u) ? (s0 + {SEG}u) : {TOTAL_QUADS}u;
{body}
}}
"""


def _q8_ar_wg_threads(N: int) -> int:
  ng_row = N // 128
  if ng_row % 20 == 0:
    return 160
  return 128


def gtt_allreduce_q8_pack_src(
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: int = 160,
  name: str = "gtt_allreduce_q8_pack",
) -> str:
  """Prefill Q8 quantized GTT AllReduce stage 1: zero-WC-flush 128-bit u32x4 coalesced bursts."""
  assert N % 128 == 0 and T >= 1 and n_blocks >= 1
  NG_ROW = N // 128
  TOTAL_GRPS = T * NG_ROW
  DATA_BYTES = T * N
  WG_THREADS = _q8_ar_wg_threads(N)
  WG_GRPS = WG_THREADS // 8  # 20 groups (= 2560 elems) for 160 threads, 16 for 128 threads
  QUAD_ALIGNED = (TOTAL_GRPS % 4) == 0

  if QUAD_ALIGNED:
    TOTAL_QUADS = TOTAL_GRPS // 4
    range_calc = rf"""
  const u32 q0 = (u32)(((u64)b * {TOTAL_QUADS}ull) / {n_blocks}ull);
  const u32 q1 = (b + 1u == {n_blocks}u) ? {TOTAL_QUADS}u : (u32)(((u64)(b + 1u) * {TOTAL_QUADS}ull) / {n_blocks}ull);
  const u32 g0 = q0 * 4u;
  const u32 g1 = q1 * 4u;"""
    scale_flush = rf"""
    BAR();
    const u32 n_sc = cg_end - cg;
    if (t_id * 4u + 3u < n_sc) {{
      st_u32x4_volatile((u32x4*)(my_s + cg + t_id * 4u),
        (u32x4){{s_sc[t_id * 4u], s_sc[t_id * 4u + 1u], s_sc[t_id * 4u + 2u], s_sc[t_id * 4u + 3u]}});
    }}
    BAR();"""
  else:
    range_calc = rf"""
  const u32 g0 = (u32)(((u64)b * {TOTAL_GRPS}ull) / {n_blocks}ull);
  const u32 g1 = (b + 1u == {n_blocks}u) ? {TOTAL_GRPS}u : (u32)(((u64)(b + 1u) * {TOTAL_GRPS}ull) / {n_blocks}ull);"""
    scale_flush = rf"""
    BAR();
    const u32 n_sc = cg_end - cg;
    for (u32 i = t_id; i < n_sc; i += {WG_THREADS}u) {{
      st_u32_volatile((u32*)(my_s + cg + i), s_sc[i]);
    }}
    BAR();"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, {WG_THREADS})(
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf) {{
  __attribute__((shared, aligned(16))) u32 s_sc[256];
  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 sw = t_id >> 3;
  const u32 j = t_id & 7u;

  u8* base_self = (u8*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  u32x4* my_q = (u32x4*)base_self;
  float* my_s = (float*)(base_self + {DATA_BYTES}ull);
  u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
{range_calc}

  for (u32 cg = g0; cg < g1; cg += 256u) {{
    const u32 cg_end = (cg + 256u < g1) ? (cg + 256u) : g1;
    for (u32 base_g = cg; base_g < cg_end; base_g += {WG_GRPS}u) {{
      const u32 grp = base_g + sw;
      if (grp < cg_end) {{
        #pragma clang fp contract(off)
        const u64 elem_off = (u64)grp * 128ull + (u64)j * 16ull;
        const f32x4 x0 = ld_f32x4(x_local + elem_off);
        const f32x4 x1 = ld_f32x4(x_local + elem_off + 4ull);
        const f32x4 x2 = ld_f32x4(x_local + elem_off + 8ull);
        const f32x4 x3 = ld_f32x4(x_local + elem_off + 12ull);
        float lmax = __builtin_fmaxf(__builtin_fabsf(x0[0]), __builtin_fabsf(x0[1]));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x0[2]), __builtin_fabsf(x0[3])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[0]), __builtin_fabsf(x1[1])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[2]), __builtin_fabsf(x1[3])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[0]), __builtin_fabsf(x2[1])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[2]), __builtin_fabsf(x2[3])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[0]), __builtin_fabsf(x3[1])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[2]), __builtin_fabsf(x3[3])));
        const float amax = sub8_max(lmax);
        const float d = amax / 127.0f;
        u32x4 qp;
        qp.x = pack_i8x4_scale(x0[0], x0[1], x0[2], x0[3], d, amax);
        qp.y = pack_i8x4_scale(x1[0], x1[1], x1[2], x1[3], d, amax);
        qp.z = pack_i8x4_scale(x2[0], x2[1], x2[2], x2[3], d, amax);
        qp.w = pack_i8x4_scale(x3[0], x3[1], x3[2], x3[3], d, amax);
        st_u32x4_volatile(my_q + (u64)grp * 8ull + j, qp);
        if (j == 0u) s_sc[grp - cg] = __builtin_bit_cast(u32, d);
      }}
    }}
{scale_flush}
  }}
  gtt_signal_block(my_flag, b, tag);
}}
"""


def gtt_allreduce_q8_unpack_add_src(
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: int = 160,
  name: str = "gtt_allreduce_q8_unpack_add",
) -> str:
  """Prefill Q8 quantized GTT AllReduce stage 2: uninterrupted 128-bit u32x4 peer burst reads."""
  assert N % 128 == 0 and T >= 1 and n_blocks >= 1
  NG_ROW = N // 128
  TOTAL_GRPS = T * NG_ROW
  DATA_BYTES = T * N
  WG_THREADS = _q8_ar_wg_threads(N)
  WG_GRPS = WG_THREADS // 8
  QUAD_ALIGNED = (TOTAL_GRPS % 4) == 0

  if QUAD_ALIGNED:
    TOTAL_QUADS = TOTAL_GRPS // 4
    range_calc = rf"""
  const u32 q0 = (u32)(((u64)b * {TOTAL_QUADS}ull) / {n_blocks}ull);
  const u32 q1 = (b + 1u == {n_blocks}u) ? {TOTAL_QUADS}u : (u32)(((u64)(b + 1u) * {TOTAL_QUADS}ull) / {n_blocks}ull);
  const u32 g0 = q0 * 4u;
  const u32 g1 = q1 * 4u;"""
    scale_prefetch = rf"""
    const u32 n_sc = cg_end - cg;
    if (t_id * 4u + 3u < n_sc) {{
      const u32x4 sv = ld_u32x4_volatile((const u32x4*)(peer_s + cg + t_id * 4u));
      s_sc[t_id * 4u] = sv.x; s_sc[t_id * 4u + 1u] = sv.y;
      s_sc[t_id * 4u + 2u] = sv.z; s_sc[t_id * 4u + 3u] = sv.w;
    }}
    BAR();"""
  else:
    range_calc = rf"""
  const u32 g0 = (u32)(((u64)b * {TOTAL_GRPS}ull) / {n_blocks}ull);
  const u32 g1 = (b + 1u == {n_blocks}u) ? {TOTAL_GRPS}u : (u32)(((u64)(b + 1u) * {TOTAL_GRPS}ull) / {n_blocks}ull);"""
    scale_prefetch = rf"""
    const u32 n_sc = cg_end - cg;
    for (u32 i = t_id; i < n_sc; i += {WG_THREADS}u) {{
      s_sc[i] = ld_u32_volatile((const u32*)(peer_s + cg + i));
    }}
    BAR();"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, {WG_THREADS})(
    float* __restrict__ out,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf) {{
  __attribute__((shared, aligned(16))) u32 s_sc[256];
  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 sw = t_id >> 3;
  const u32 j = t_id & 7u;
  const u32 rank = (u32)mbox_vas[7];

  const u8* base_peer = (const u8*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
  const u32x4* peer_q = (const u32x4*)base_peer;
  const float* peer_s = (const float*)(base_peer + {DATA_BYTES}ull);
  const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
  u32* err_ptr = (u32*)mbox_vas[4];

  gtt_wait_block(peer_flag, b, tag, err_ptr);
{range_calc}

  for (u32 cg = g0; cg < g1; cg += 256u) {{
    const u32 cg_end = (cg + 256u < g1) ? (cg + 256u) : g1;
{scale_prefetch}
    for (u32 base_g = cg; base_g < cg_end; base_g += {WG_GRPS}u) {{
      const u32 grp = base_g + sw;
      if (grp < cg_end) {{
        #pragma clang fp contract(off)
        const float dp = __builtin_bit_cast(float, s_sc[grp - cg]);
        const u64 elem_off = (u64)grp * 128ull + (u64)j * 16ull;
        const f32x4 x0 = ld_f32x4(x_local + elem_off);
        const f32x4 x1 = ld_f32x4(x_local + elem_off + 4ull);
        const f32x4 x2 = ld_f32x4(x_local + elem_off + 8ull);
        const f32x4 x3 = ld_f32x4(x_local + elem_off + 12ull);
        const u32x4 pr = ld_u32x4_volatile(peer_q + (u64)grp * 8ull + j);

        float lmax = __builtin_fmaxf(__builtin_fabsf(x0[0]), __builtin_fabsf(x0[1]));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x0[2]), __builtin_fabsf(x0[3])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[0]), __builtin_fabsf(x1[1])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[2]), __builtin_fabsf(x1[3])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[0]), __builtin_fabsf(x2[1])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[2]), __builtin_fabsf(x2[3])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[0]), __builtin_fabsf(x3[1])));
        lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[2]), __builtin_fabsf(x3[3])));
        const float amax = sub8_max(lmax);
        const float dl = amax / 127.0f;
        const bool nz = (amax != 0.0f);

        auto qdq = [&](float xv) -> float {{
          return nz ? ((float)(i8)(i32)fast_rintf(xv / dl) * dl) : 0.0f;
        }};
        auto add_q = [&](f32x4 xv, u32 pw) -> f32x4 {{
          const float o0 = qdq(xv[0]), o1 = qdq(xv[1]), o2 = qdq(xv[2]), o3 = qdq(xv[3]);
          const float p0 = (float)(i8)(pw & 0xffu) * dp;
          const float p1 = (float)(i8)((pw >> 8) & 0xffu) * dp;
          const float p2 = (float)(i8)((pw >> 16) & 0xffu) * dp;
          const float p3 = (float)(i8)(pw >> 24) * dp;
          return (rank == 0u)
            ? (f32x4){{o0 + p0, o1 + p1, o2 + p2, o3 + p3}}
            : (f32x4){{p0 + o0, p1 + o1, p2 + o2, p3 + o3}};
        }};

        st_f32x4(out + elem_off,        add_q(x0, pr.x));
        st_f32x4(out + elem_off + 4ull, add_q(x1, pr.y));
        st_f32x4(out + elem_off + 8ull, add_q(x2, pr.z));
        st_f32x4(out + elem_off + 12ull, add_q(x3, pr.w));
      }}
    }}
    if (cg + 256u < g1) BAR();
  }}
}}
"""


def gtt_allreduce_bf16(
  x_local: Tensor,
  mbox_vas: Tensor,
  tag_buf: Tensor,
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: Optional[int] = None,
  pre_written: bool = False,
) -> Tensor:
  """Lock-free coherent GTT BF16 AllReduce for decode (T=1..32, [T, N])."""
  dev, arch = x_local.device, get_device_arch(x_local.device)
  nq_total = T * (N // 8)
  nb = n_blocks if n_blocks is not None else max(1, min(80, (nq_total + 255) // 256))
  name = f"gtt_allreduce_bf16_t{T}_n{N}_c{call_id}_b{nb}" + ("_pre" if pre_written else "")
  src = gtt_allreduce_bf16_src(T, N, call_id=call_id, n_blocks=nb, pre_written=pre_written, name=name)
  out = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * N * 2, mem=T * N * 8)
  return out.custom_kernel(
    x_local.reshape(-1), mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, nb, 256, est, arch),
  )[0].reshape(T, N)


def gtt_allreduce_q8_pack(
  x_local: Tensor,
  mbox_vas: Tensor,
  tag_buf: Tensor,
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: int = 160,
) -> Tensor:
  """Prefill Q8 GTT AllReduce stage 1: quantize [T, N] to aligned Q8 packets & signal peer.

  Returns a dependency token Tensor chained on tag_buf for ordering inside @TinyJit / HCQ2.
  """
  dev, arch = x_local.device, get_device_arch(x_local.device)
  wg_threads = _q8_ar_wg_threads(N)
  name = f"gtt_allreduce_q8_pack_t{T}_n{N}_c{call_id}_b{n_blocks}"
  src = gtt_allreduce_q8_pack_src(T, N, call_id=call_id, n_blocks=n_blocks, name=name)
  est = Estimates(ops=T * N * 4, mem=T * N * 4 + T * (N // 32) * GTT_Q8_BLOCK_BYTES)
  # Custom kernel touches x_local, mbox_vas, tag_buf; return tag_buf token after execution
  return x_local.reshape(-1).custom_kernel(
    mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, n_blocks, wg_threads, est, arch),
  )[0]


def gtt_allreduce_q8_unpack_add(
  x_local: Tensor,
  mbox_vas: Tensor,
  tag_buf: Tensor,
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: int = 160,
) -> Tensor:
  """Prefill Q8 GTT AllReduce stage 2: wait on peer Q8 packets, unpack, deterministic sum."""
  dev, arch = x_local.device, get_device_arch(x_local.device)
  wg_threads = _q8_ar_wg_threads(N)
  name = f"gtt_allreduce_q8_unpack_t{T}_n{N}_c{call_id}_b{n_blocks}"
  src = gtt_allreduce_q8_unpack_add_src(T, N, call_id=call_id, n_blocks=n_blocks, name=name)
  out = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * N * 4, mem=T * N * 8 + T * (N // 32) * GTT_Q8_BLOCK_BYTES)
  return out.custom_kernel(
    x_local.reshape(-1), mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, n_blocks, wg_threads, est, arch),
  )[0].reshape(T, N)


def _q8_fd_blocks_stages(T: int, N: int = N_EMBD) -> Tuple[int, int]:
  """Pick (n_blocks, n_stages) for full-duplex pipelined Q8 GTT AllReduce (n_blocks*n_stages <= 1024)."""
  total_quads = (T * (N // 128)) // 4
  if total_quads < 64:
    return 16, 1
  nb = 32
  if T >= 2048 and total_quads >= nb * 32:
    ns = 32
  elif T >= 1024 and total_quads >= nb * 16:
    ns = 16
  elif T >= 512 and total_quads >= nb * 8:
    ns = 8
  elif T >= 256 and total_quads >= nb * 4:
    ns = 4
  elif T >= 128 and total_quads >= nb * 2:
    ns = 2
  else:
    ns = 1
  return nb, ns


def gtt_allreduce_q8_fd_src(
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: int = 32,
  n_stages: int = 16,
  fuse_hc_write: bool = False,
  r_bf16: bool = True,
  out_of_place: bool = False,
  name: str = "gtt_allreduce_q8_fd",
) -> str:
  """Single-kernel full-duplex pipelined Q8 GTT AllReduce (optionally fused with HC residual write).

  Even/odd WGs alternate TX(s) and RX(s-1) across n_stages sub-chunks so PCIe 4.0 x4 TX and RX
  run simultaneously (1.53x-1.66x faster than 2-kernel pack+unpack, bit-identical Q8 math).
  With fuse_hc_write=True, applies R_out = R_in + bo * 2*sigmoid(inj/4) inside the RX shadow,
  eliminating the 21 MB intermediate bo buffer and 96 hc_write_prefill launches per chunk.
  """
  assert N % 128 == 0 and T >= 1 and n_blocks >= 1 and n_stages >= 1
  assert n_blocks * n_stages <= 1024, f"flag overflow: {n_blocks}*{n_stages} > 1024"
  if fuse_hc_write:
    assert N == N_EMBD, "fused hc_write requires N == N_EMBD (2560)"
  NG_ROW = N // 128
  TOTAL_GRPS = T * NG_ROW
  assert TOTAL_GRPS % 4 == 0
  TOTAL_QUADS = TOTAL_GRPS // 4
  DATA_BYTES = T * N
  WG_THREADS = _q8_ar_wg_threads(N)
  WG_GRPS = WG_THREADS // 8
  R_TYPE = "u16" if r_bf16 else "float"
  R_IN = "R_in" if out_of_place else "R"
  R_OUT = "R_out" if out_of_place else "R"

  if fuse_hc_write:
    if out_of_place:
      sig_args = f"""    {R_TYPE}* __restrict__ R_out,
    const {R_TYPE}* __restrict__ R_in,
    const float* __restrict__ inj_prev,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf"""
    else:
      sig_args = f"""    {R_TYPE}* __restrict__ R,
    const float* __restrict__ inj_prev,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf"""
    if r_bf16:
      write_out_code = rf"""
          const f32x4 bo0 = add_q(x0, pr.x);
          const f32x4 bo1 = add_q(x1, pr.y);
          const f32x4 bo2 = add_q(x2, pr.z);
          const f32x4 bo3 = add_q(x3, pr.w);
          const u32 tk = grp / {NG_ROW}u;
          const u32 col = (grp - tk * {NG_ROW}u) * 128u + j * 16u;
          const float wg0 = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + 0ull] * 0.25f);
          const float wg1 = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + 1ull] * 0.25f);
          const float wg2 = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + 2ull] * 0.25f);
          const float wg3 = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + 3ull] * 0.25f);
          const u64 r_base = (u64)tk * {HC_DIM}ull + (u64)col;
          const u32x4 r0_0 = ld_u32x4((const u8*)({R_IN} + r_base)),                       r1_0 = ld_u32x4((const u8*)({R_IN} + r_base + 8ull));
          const u32x4 r0_1 = ld_u32x4((const u8*)({R_IN} + r_base + {N_EMBD}ull)),         r1_1 = ld_u32x4((const u8*)({R_IN} + r_base + {N_EMBD}ull + 8ull));
          const u32x4 r0_2 = ld_u32x4((const u8*)({R_IN} + r_base + {2 * N_EMBD}ull)),     r1_2 = ld_u32x4((const u8*)({R_IN} + r_base + {2 * N_EMBD}ull + 8ull));
          const u32x4 r0_3 = ld_u32x4((const u8*)({R_IN} + r_base + {3 * N_EMBD}ull)),     r1_3 = ld_u32x4((const u8*)({R_IN} + r_base + {3 * N_EMBD}ull + 8ull));
          auto wr_stream = [&](u64 s_off, u32x4 r0, u32x4 r1, float wg) {{
            #pragma clang fp contract(on)
            const f32x4 o0 = (f32x4){{bf16_to_f32(r0.x), bf16_to_f32(r0.x >> 16), bf16_to_f32(r0.y), bf16_to_f32(r0.y >> 16)}} + bo0 * wg;
            const f32x4 o1 = (f32x4){{bf16_to_f32(r0.z), bf16_to_f32(r0.z >> 16), bf16_to_f32(r0.w), bf16_to_f32(r0.w >> 16)}} + bo1 * wg;
            const f32x4 o2 = (f32x4){{bf16_to_f32(r1.x), bf16_to_f32(r1.x >> 16), bf16_to_f32(r1.y), bf16_to_f32(r1.y >> 16)}} + bo2 * wg;
            const f32x4 o3 = (f32x4){{bf16_to_f32(r1.z), bf16_to_f32(r1.z >> 16), bf16_to_f32(r1.w), bf16_to_f32(r1.w >> 16)}} + bo3 * wg;
            const u32x4 w0 = (u32x4){{pack_bf16x2(o0[0], o0[1]), pack_bf16x2(o0[2], o0[3]), pack_bf16x2(o1[0], o1[1]), pack_bf16x2(o1[2], o1[3])}};
            const u32x4 w1 = (u32x4){{pack_bf16x2(o2[0], o2[1]), pack_bf16x2(o2[2], o2[3]), pack_bf16x2(o3[0], o3[1]), pack_bf16x2(o3[2], o3[3])}};
            __builtin_memcpy((u8*)({R_OUT} + r_base + s_off), &w0, 16);
            __builtin_memcpy((u8*)({R_OUT} + r_base + s_off + 8ull), &w1, 16);
          }};
          wr_stream(0ull,               r0_0, r1_0, wg0);
          wr_stream({N_EMBD}ull,        r0_1, r1_1, wg1);
          wr_stream({2 * N_EMBD}ull,    r0_2, r1_2, wg2);
          wr_stream({3 * N_EMBD}ull,    r0_3, r1_3, wg3);"""
    else:
      write_out_code = rf"""
          const f32x4 bo0 = add_q(x0, pr.x);
          const f32x4 bo1 = add_q(x1, pr.y);
          const f32x4 bo2 = add_q(x2, pr.z);
          const f32x4 bo3 = add_q(x3, pr.w);
          const u32 tk = grp / {NG_ROW}u;
          const u32 col = (grp - tk * {NG_ROW}u) * 128u + j * 16u;
          for (u32 cc = 0u; cc < {HC}u; ++cc) {{
            const float wg = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + cc] * 0.25f);
            const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + (u64)col;
            st_f32x4({R_OUT} + r_off,         ld_f32x4({R_IN} + r_off)         + bo0 * wg);
            st_f32x4({R_OUT} + r_off + 4ull,  ld_f32x4({R_IN} + r_off + 4ull)  + bo1 * wg);
            st_f32x4({R_OUT} + r_off + 8ull,  ld_f32x4({R_IN} + r_off + 8ull)  + bo2 * wg);
            st_f32x4({R_OUT} + r_off + 12ull, ld_f32x4({R_IN} + r_off + 12ull) + bo3 * wg);
          }}"""
  else:
    sig_args = """    float* __restrict__ out,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf"""
    write_out_code = """
          st_f32x4(out + elem_off,        add_q(x0, pr.x));
          st_f32x4(out + elem_off + 4ull, add_q(x1, pr.y));
          st_f32x4(out + elem_off + 8ull, add_q(x2, pr.z));
          st_f32x4(out + elem_off + 12ull, add_q(x3, pr.w));"""

  if n_stages == 1:
    pipe_body = """
  do_tx_stage(0u);
  do_rx_stage(0u);"""
  else:
    pipe_body = rf"""
  do_tx_stage(0u);
  for (u32 st = 1u; st < {n_stages}u; ++st) {{
    if ((b & 1u) == 0u) {{ do_tx_stage(st); do_rx_stage(st - 1u); }}
    else                {{ do_rx_stage(st - 1u); do_tx_stage(st); }}
  }}
  do_rx_stage({n_stages - 1}u);"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, {WG_THREADS})(
{sig_args}) {{
  __attribute__((shared, aligned(16))) u32 s_sc[256];
  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 sw = t_id >> 3;
  const u32 j = t_id & 7u;
  const u32 rank = (u32)mbox_vas[7];

  u8* base_self = (u8*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  u32x4* my_q = (u32x4*)base_self;
  float* my_s = (float*)(base_self + {DATA_BYTES}ull);
  u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];

  const u8* base_peer = (const u8*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
  const u32x4* peer_q = (const u32x4*)base_peer;
  const float* peer_s = (const float*)(base_peer + {DATA_BYTES}ull);
  const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
  u32* err_ptr = (u32*)mbox_vas[4];

  const u32 q0 = (u32)(((u64)b * {TOTAL_QUADS}ull) / {n_blocks}ull);
  const u32 q1 = (b + 1u == {n_blocks}u) ? {TOTAL_QUADS}u : (u32)(((u64)(b + 1u) * {TOTAL_QUADS}ull) / {n_blocks}ull);
  const u32 g0 = q0 * 4u;
  const u32 g1 = q1 * 4u;

  auto do_tx_stage = [&](u32 st) {{
    const u32 sg0 = g0 + ((u32)(((u64)st * (g1 - g0)) / {n_stages}u) & ~3u);
    const u32 sg1 = (st + 1u == {n_stages}u) ? g1 : (g0 + ((u32)(((u64)(st + 1u) * (g1 - g0)) / {n_stages}u) & ~3u));
    for (u32 cg = sg0; cg < sg1; cg += 256u) {{
      const u32 cg_end = (cg + 256u < sg1) ? (cg + 256u) : sg1;
      for (u32 base_g = cg; base_g < cg_end; base_g += {WG_GRPS}u) {{
        const u32 grp = base_g + sw;
        if (grp < cg_end) {{
          #pragma clang fp contract(off)
          const u64 elem_off = (u64)grp * 128ull + (u64)j * 16ull;
          const f32x4 x0 = ld_f32x4(x_local + elem_off);
          const f32x4 x1 = ld_f32x4(x_local + elem_off + 4ull);
          const f32x4 x2 = ld_f32x4(x_local + elem_off + 8ull);
          const f32x4 x3 = ld_f32x4(x_local + elem_off + 12ull);
          float lmax = __builtin_fmaxf(__builtin_fabsf(x0[0]), __builtin_fabsf(x0[1]));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x0[2]), __builtin_fabsf(x0[3])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[0]), __builtin_fabsf(x1[1])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[2]), __builtin_fabsf(x1[3])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[0]), __builtin_fabsf(x2[1])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[2]), __builtin_fabsf(x2[3])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[0]), __builtin_fabsf(x3[1])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[2]), __builtin_fabsf(x3[3])));
          const float amax = sub8_max(lmax);
          const float d = amax / 127.0f;
          u32x4 qp;
          qp.x = pack_i8x4_scale(x0[0], x0[1], x0[2], x0[3], d, amax);
          qp.y = pack_i8x4_scale(x1[0], x1[1], x1[2], x1[3], d, amax);
          qp.z = pack_i8x4_scale(x2[0], x2[1], x2[2], x2[3], d, amax);
          qp.w = pack_i8x4_scale(x3[0], x3[1], x3[2], x3[3], d, amax);
          st_u32x4_volatile(my_q + (u64)grp * 8ull + j, qp);
          if (j == 0u) s_sc[grp - cg] = __builtin_bit_cast(u32, d);
        }}
      }}
      BAR();
      const u32 n_sc = cg_end - cg;
      if (t_id * 4u + 3u < n_sc) {{
        st_u32x4_volatile((u32x4*)(my_s + cg + t_id * 4u),
          (u32x4){{s_sc[t_id * 4u], s_sc[t_id * 4u + 1u], s_sc[t_id * 4u + 2u], s_sc[t_id * 4u + 3u]}});
      }}
      BAR();
    }}
    gtt_signal_block(my_flag, b * {n_stages}u + st, tag);
  }};

  auto do_rx_stage = [&](u32 st) {{
    const u32 sg0 = g0 + ((u32)(((u64)st * (g1 - g0)) / {n_stages}u) & ~3u);
    const u32 sg1 = (st + 1u == {n_stages}u) ? g1 : (g0 + ((u32)(((u64)(st + 1u) * (g1 - g0)) / {n_stages}u) & ~3u));
    gtt_wait_block(peer_flag, b * {n_stages}u + st, tag, err_ptr);
    for (u32 cg = sg0; cg < sg1; cg += 256u) {{
      const u32 cg_end = (cg + 256u < sg1) ? (cg + 256u) : sg1;
      const u32 n_sc = cg_end - cg;
      if (t_id * 4u + 3u < n_sc) {{
        const u32x4 sv = ld_u32x4_volatile((const u32x4*)(peer_s + cg + t_id * 4u));
        s_sc[t_id * 4u] = sv.x; s_sc[t_id * 4u + 1u] = sv.y;
        s_sc[t_id * 4u + 2u] = sv.z; s_sc[t_id * 4u + 3u] = sv.w;
      }}
      BAR();
      for (u32 base_g = cg; base_g < cg_end; base_g += {WG_GRPS}u) {{
        const u32 grp = base_g + sw;
        if (grp < cg_end) {{
          #pragma clang fp contract(off)
          const float dp = __builtin_bit_cast(float, s_sc[grp - cg]);
          const u64 elem_off = (u64)grp * 128ull + (u64)j * 16ull;
          const f32x4 x0 = ld_f32x4(x_local + elem_off);
          const f32x4 x1 = ld_f32x4(x_local + elem_off + 4ull);
          const f32x4 x2 = ld_f32x4(x_local + elem_off + 8ull);
          const f32x4 x3 = ld_f32x4(x_local + elem_off + 12ull);
          const u32x4 pr = ld_u32x4_volatile(peer_q + (u64)grp * 8ull + j);
          float lmax = __builtin_fmaxf(__builtin_fabsf(x0[0]), __builtin_fabsf(x0[1]));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x0[2]), __builtin_fabsf(x0[3])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[0]), __builtin_fabsf(x1[1])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x1[2]), __builtin_fabsf(x1[3])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[0]), __builtin_fabsf(x2[1])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x2[2]), __builtin_fabsf(x2[3])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[0]), __builtin_fabsf(x3[1])));
          lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(x3[2]), __builtin_fabsf(x3[3])));
          const float amax = sub8_max(lmax);
          const float dl = amax / 127.0f;
          const bool nz = (amax != 0.0f);
          auto qdq = [&](float xv) -> float {{ return nz ? ((float)(i8)(i32)fast_rintf(xv / dl) * dl) : 0.0f; }};
          auto add_q = [&](f32x4 xv, u32 pw) -> f32x4 {{
            const float o0 = qdq(xv[0]), o1 = qdq(xv[1]), o2 = qdq(xv[2]), o3 = qdq(xv[3]);
            const float p0 = (float)(i8)(pw & 0xffu) * dp;
            const float p1 = (float)(i8)((pw >> 8) & 0xffu) * dp;
            const float p2 = (float)(i8)((pw >> 16) & 0xffu) * dp;
            const float p3 = (float)(i8)(pw >> 24) * dp;
            return (rank == 0u) ? (f32x4){{o0+p0, o1+p1, o2+p2, o3+p3}} : (f32x4){{p0+o0, p1+o1, p2+o2, p3+o3}};
          }};{write_out_code}
        }}
      }}
      BAR();
    }}
  }};
{pipe_body}
}}
"""


def gtt_allreduce_q8_fd(
  x_local: Tensor,
  mbox_vas: Tensor,
  tag_buf: Tensor,
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
) -> Tensor:
  """Single-kernel full-duplex pipelined Q8 GTT AllReduce for prefill [T, N]."""
  dev, arch = x_local.device, get_device_arch(x_local.device)
  nb, ns = _q8_fd_blocks_stages(T, N)
  wg_threads = _q8_ar_wg_threads(N)
  name = f"gtt_allreduce_q8_fd_t{T}_n{N}_c{call_id}_b{nb}_s{ns}"
  src = gtt_allreduce_q8_fd_src(T, N, call_id=call_id, n_blocks=nb, n_stages=ns, name=name)
  out = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * N * 8, mem=T * N * 12 + T * (N // 32) * GTT_Q8_BLOCK_BYTES * 2)
  return out.custom_kernel(
    x_local.reshape(-1), mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, nb, wg_threads, est, arch),
  )[0].reshape(T, N)


def gtt_allreduce_q8_hc_write_fd(
  R: Tensor,
  x_local: Tensor,
  inj_prev: Tensor,
  mbox_vas: Tensor,
  tag_buf: Tensor,
  T: int,
  *,
  call_id: int = 0,
  r_bf16: bool = True,
  r_out: Optional[Tensor] = None,
) -> Tensor:
  """Fused full-duplex Q8 GTT AllReduce + HC residual write (in-place or out-of-place R_out)."""
  dev, arch = x_local.device, get_device_arch(x_local.device)
  nb, ns = _q8_fd_blocks_stages(T, N_EMBD)
  wg_threads = _q8_ar_wg_threads(N_EMBD)
  oop = r_out is not None
  name = f"gtt_ar_q8_hc_wr_fd_t{T}_c{call_id}_b{nb}_s{ns}" + ("_bf16" if r_bf16 else "_f32") + ("_oop" if oop else "")
  src = gtt_allreduce_q8_fd_src(
    T, N_EMBD, call_id=call_id, n_blocks=nb, n_stages=ns,
    fuse_hc_write=True, r_bf16=r_bf16, out_of_place=oop, name=name,
  )
  est = Estimates(ops=T * N_EMBD * 12, mem=T * HC_DIM * (4 if r_bf16 else 8) + T * N_EMBD * 8)
  if oop:
    return r_out.reshape(-1).custom_kernel(
      R.reshape(-1), inj_prev.reshape(-1), x_local.reshape(-1),
      mbox_vas.reshape(-1), tag_buf.reshape(-1),
      fxn=make_program_fxn(name, src, nb, wg_threads, est, arch),
    )[0].reshape(T, HC, N_EMBD)
  return R.reshape(-1).custom_kernel(
    inj_prev.reshape(-1), x_local.reshape(-1),
    mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, nb, wg_threads, est, arch),
  )[0].reshape(T, HC, N_EMBD)


# -----------------------------------------------------------------------------
# 2. High-Occupancy 2-Kernel HC Write + GTT AllReduce + HC Read + Q8_1 Quant (Decode)
# -----------------------------------------------------------------------------

def hc_decode_down_src(
  T: int,
  *,
  do_allreduce: bool = True,
  do_write: bool = True,
  has_inj: bool = True,
  r_bf16: bool = True,
  inj_bf16: bool = False,
  call_id: int = 0,
  eps: float = 1e-6,
  name: str = "hc_decode_down",
) -> str:
  """Kernel 1 of decode HC (80/84 WGs x 160 threads): GTT AR + R' write + RMS + Q8_1 + w_down/w_inj."""
  assert 1 <= T <= 16
  DOWN_ROW_BYTES = (HC_DIM // 32) * Q8_0_BLOCK_BYTES  # 320 * 34 = 10880
  INJ_ROW_BYTES = (HC_DIM * 2) if inj_bf16 else DOWN_ROW_BYTES
  N_WGs = (80 + HC) if has_inj else 80
  S_RED_ROWS = (4 * T) if T <= 4 else T

  # Compact scratch layout inside hc_decode_scratch_floats(T):
  #   xq:       T * 320 * 9 u32 words (11520 * T bytes)
  #   down_raw: T * 320 floats
  #   rs_g:     T * 4 floats
  #   bar:      4 u32 words (bar[0], bar[1], bar[2] slot selector, pad)
  OFF_XQ = 0
  OFF_DOWN = T * (HC_DIM // 32) * 9
  OFF_RS = OFF_DOWN + T * HC_LR
  OFF_BAR = OFF_RS + T * HC

  params = [
    f"{'u16' if r_bf16 else 'float'}* __restrict__ R",
    "float* __restrict__ scratch",
    "const float* __restrict__ w_norm",
    "const u8* __restrict__ w_down",
  ]
  if has_inj:
    params.append("float* __restrict__ inj_out")
    params.append("const u8* __restrict__ w_inj")
  if do_write:
    params.append("const float* __restrict__ bo_in")
    params.append("const float* __restrict__ inj_prev")
  if do_allreduce:
    params.append("const u64* __restrict__ mbox_vas")
    params.append("const u32* __restrict__ tag_buf")
  params.append("u32* __restrict__ err_dev")
  param_list = ",\n    ".join(params)

  if do_allreduce and do_write:
    ar_block = rf"""
      {{
        #pragma clang fp contract(off)
        const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
        const u32 set = tag & 1u;
        const u32 rank = (u32)mbox_vas[7];
        u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
        const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
        u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
        const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
        u32* gtt_err = (u32*)mbox_vas[4];

        const u64 q0_idx = (u64)tk * 320ull + (u64)t_id * 2ull;
        const u32x4 own_q0 = (u32x4){{
          pack_bf16x2(bo0[0], bo0[1]), pack_bf16x2(bo0[2], bo0[3]),
          pack_bf16x2(bo1[0], bo1[1]), pack_bf16x2(bo1[2], bo1[3]),
        }};
        const u32x4 own_q1 = (u32x4){{
          pack_bf16x2(bo2[0], bo2[1]), pack_bf16x2(bo2[2], bo2[3]),
          pack_bf16x2(bo3[0], bo3[1]), pack_bf16x2(bo3[2], bo3[3]),
        }};
        st_u32x4_volatile(my_data + q0_idx,      own_q0);
        st_u32x4_volatile(my_data + q0_idx + 1u, own_q1);
        gtt_signal_block(my_flag, b, tag);
        gtt_wait_block(peer_flag, b, tag, gtt_err);

        const u32x4 peer_q0 = ld_u32x4_volatile(peer_data + q0_idx);
        const u32x4 peer_q1 = ld_u32x4_volatile(peer_data + q0_idx + 1u);
        auto add_bf16_q = [&](u32 oq, u32 pq) -> f32x2 {{
          const float o_l = bf16_to_f32(oq), o_h = bf16_to_f32(oq >> 16);
          const float p_l = bf16_to_f32(pq), p_h = bf16_to_f32(pq >> 16);
          return (rank == 0u) ? (f32x2){{o_l + p_l, o_h + p_h}} : (f32x2){{p_l + o_l, p_h + o_h}};
        }};
        const f32x2 s0 = add_bf16_q(own_q0.x, peer_q0.x), s1 = add_bf16_q(own_q0.y, peer_q0.y);
        const f32x2 s2 = add_bf16_q(own_q0.z, peer_q0.z), s3 = add_bf16_q(own_q0.w, peer_q0.w);
        const f32x2 s4 = add_bf16_q(own_q1.x, peer_q1.x), s5 = add_bf16_q(own_q1.y, peer_q1.y);
        const f32x2 s6 = add_bf16_q(own_q1.z, peer_q1.z), s7 = add_bf16_q(own_q1.w, peer_q1.w);
        bo0 = (f32x4){{s0[0], s0[1], s1[0], s1[1]}};
        bo1 = (f32x4){{s2[0], s2[1], s3[0], s3[1]}};
        bo2 = (f32x4){{s4[0], s4[1], s5[0], s5[1]}};
        bo3 = (f32x4){{s6[0], s6[1], s7[0], s7[1]}};
      }}"""
  else:
    ar_block = ""

  if do_write:
    write_prep = rf"""
      const u64 bo_base = (u64)tk * {N_EMBD}ull + (u64)t_id * 16ull;
      f32x4 bo0 = ld_f32x4(bo_in + bo_base);
      f32x4 bo1 = ld_f32x4(bo_in + bo_base + 4ull);
      f32x4 bo2 = ld_f32x4(bo_in + bo_base + 8ull);
      f32x4 bo3 = ld_f32x4(bo_in + bo_base + 12ull);
      {ar_block}
      float gate[4];
      #pragma unroll
      for (u32 cc = 0u; cc < 4u; ++cc) {{
        gate[cc] = 2.0f * fast_sigmoid(inj_prev[(u64)tk * 4ull + cc] * 0.25f);
      }}"""
    if r_bf16:
      r_load_update = rf"""
        const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + (u64)t_id * 16ull;
        const u32x4 r0 = ld_u32x4((const u8*)(R + r_off));
        const u32x4 r1 = ld_u32x4((const u8*)(R + r_off + 8ull));
        const float g_cc = gate[cc];
        f32x4 rv0 = (f32x4){{bf16_to_f32(r0.x), bf16_to_f32(r0.x >> 16), bf16_to_f32(r0.y), bf16_to_f32(r0.y >> 16)}} + bo0 * g_cc;
        f32x4 rv1 = (f32x4){{bf16_to_f32(r0.z), bf16_to_f32(r0.z >> 16), bf16_to_f32(r0.w), bf16_to_f32(r0.w >> 16)}} + bo1 * g_cc;
        f32x4 rv2 = (f32x4){{bf16_to_f32(r1.x), bf16_to_f32(r1.x >> 16), bf16_to_f32(r1.y), bf16_to_f32(r1.y >> 16)}} + bo2 * g_cc;
        f32x4 rv3 = (f32x4){{bf16_to_f32(r1.z), bf16_to_f32(r1.z >> 16), bf16_to_f32(r1.w), bf16_to_f32(r1.w >> 16)}} + bo3 * g_cc;
        const u32x4 w0 = (u32x4){{pack_bf16x2(rv0[0], rv0[1]), pack_bf16x2(rv0[2], rv0[3]), pack_bf16x2(rv1[0], rv1[1]), pack_bf16x2(rv1[2], rv1[3])}};
        const u32x4 w1 = (u32x4){{pack_bf16x2(rv2[0], rv2[1]), pack_bf16x2(rv2[2], rv2[3]), pack_bf16x2(rv3[0], rv3[1]), pack_bf16x2(rv3[2], rv3[3])}};
        __builtin_memcpy((u8*)(R + r_off), &w0, 16);
        __builtin_memcpy((u8*)(R + r_off + 8ull), &w1, 16);
        rv0 = (f32x4){{bf16_to_f32(w0.x), bf16_to_f32(w0.x >> 16), bf16_to_f32(w0.y), bf16_to_f32(w0.y >> 16)}};
        rv1 = (f32x4){{bf16_to_f32(w0.z), bf16_to_f32(w0.z >> 16), bf16_to_f32(w0.w), bf16_to_f32(w0.w >> 16)}};
        rv2 = (f32x4){{bf16_to_f32(w1.x), bf16_to_f32(w1.x >> 16), bf16_to_f32(w1.y), bf16_to_f32(w1.y >> 16)}};
        rv3 = (f32x4){{bf16_to_f32(w1.z), bf16_to_f32(w1.z >> 16), bf16_to_f32(w1.w), bf16_to_f32(w1.w >> 16)}};"""
    else:
      r_load_update = rf"""
        const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + (u64)t_id * 16ull;
        const float g_cc = gate[cc];
        f32x4 rv0 = ld_f32x4(R + r_off)         + bo0 * g_cc;
        f32x4 rv1 = ld_f32x4(R + r_off + 4ull)  + bo1 * g_cc;
        f32x4 rv2 = ld_f32x4(R + r_off + 8ull)  + bo2 * g_cc;
        f32x4 rv3 = ld_f32x4(R + r_off + 12ull) + bo3 * g_cc;
        st_f32x4(R + r_off,         rv0);
        st_f32x4(R + r_off + 4ull,  rv1);
        st_f32x4(R + r_off + 8ull,  rv2);
        st_f32x4(R + r_off + 12ull, rv3);"""
  else:
    write_prep = ""
    if r_bf16:
      r_load_update = rf"""
        const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + (u64)t_id * 16ull;
        const u32x4 r0 = ld_u32x4((const u8*)(R + r_off));
        const u32x4 r1 = ld_u32x4((const u8*)(R + r_off + 8ull));
        f32x4 rv0 = (f32x4){{bf16_to_f32(r0.x), bf16_to_f32(r0.x >> 16), bf16_to_f32(r0.y), bf16_to_f32(r0.y >> 16)}};
        f32x4 rv1 = (f32x4){{bf16_to_f32(r0.z), bf16_to_f32(r0.z >> 16), bf16_to_f32(r0.w), bf16_to_f32(r0.w >> 16)}};
        f32x4 rv2 = (f32x4){{bf16_to_f32(r1.x), bf16_to_f32(r1.x >> 16), bf16_to_f32(r1.y), bf16_to_f32(r1.y >> 16)}};
        f32x4 rv3 = (f32x4){{bf16_to_f32(r1.z), bf16_to_f32(r1.z >> 16), bf16_to_f32(r1.w), bf16_to_f32(r1.w >> 16)}};"""
    else:
      r_load_update = rf"""
        const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + (u64)t_id * 16ull;
        f32x4 rv0 = ld_f32x4(R + r_off);
        f32x4 rv1 = ld_f32x4(R + r_off + 4ull);
        f32x4 rv2 = ld_f32x4(R + r_off + 8ull);
        f32x4 rv3 = ld_f32x4(R + r_off + 12ull);"""

  if has_inj and inj_bf16:
    inj_gemv = rf"""
    const u8* wrow = w_inj + (u64)(b - 80u) * {INJ_ROW_BYTES}ull;
    const u8* wp0 = wrow + (u64)t_id * 64ull;
    const u8* wp1 = wrow + (u64)(t_id + 160u) * 64ull;
    float acc[{T}];
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) acc[tk] = 0.0f;
    for (int half = 0; half < 2; ++half) {{
      const u32 blk = (half == 0) ? t_id : (t_id + 160u);
      const u8* wp = (half == 0) ? wp0 : wp1;
      u32x4 ww[4];
      #pragma unroll
      for (int q = 0; q < 4; ++q) ww[q] = ld_u32x4(wp + q * 16u);
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const u8* xp = xq + ((u64)tk * 320ull + blk) * 36ull;
        const float dx = f16_to_f32(ld_u16(xp));
        float p = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {{
          const u32 qa = ld_u32(xp + 4u + q * 8u);
          const u32 qb = ld_u32(xp + 8u + q * 8u);
          auto d2 = [&](u32 w_u32, u32 q_u32, int sft) -> float {{
            const float x_a = (float)(i8)((q_u32 >> sft) & 0xffu) * dx;
            const float x_b = (float)(i8)((q_u32 >> (sft + 8)) & 0xffu) * dx;
            return bf16_to_f32(w_u32) * x_a + bf16_to_f32(w_u32 >> 16) * x_b;
          }};
          p += d2(ww[q].x, qa, 0) + d2(ww[q].y, qa, 16) + d2(ww[q].z, qb, 0) + d2(ww[q].w, qb, 16);
        }}
        acc[tk] += p;
      }}
    }}
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const float ws = wave_sum(acc[tk]);
      if (lane == 0u) s_red[tk][wave] = ws;
    }}
    BAR();
    if (t_id < {T}u) {{
      const u32 tk = t_id;
      const float sum = s_red[tk][0] + s_red[tk][1] + s_red[tk][2] + s_red[tk][3] + s_red[tk][4];
      inj_out[(u64)tk * 4ull + (b - 80u)] = sum;
    }}"""
  else:
    inj_gemv = ""

  if T <= 4:
    down_gemv_body = rf"""
    const u64 row_base = (u64)b * 4ull;
    float acc[4][{T}];
    #pragma unroll
    for (int rw = 0; rw < 4; ++rw) {{
      #pragma unroll
      for (int tk = 0; tk < {T}; ++tk) acc[rw][tk] = 0.0f;
    }}
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const float dx0 = f16_to_f32(ld_u16(xp0));
      const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
      const u8* xp1 = xq + ((u64)tk * 320ull + t_id + 160u) * 36ull;
      const float dx1 = f16_to_f32(ld_u16(xp1));
      const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
      #pragma clang loop unroll(disable)
      for (u32 rw = 0u; rw < 4u; ++rw) {{
        const u8* wrow = w_down + (row_base + rw) * {DOWN_ROW_BYTES}ull;
        const u8* bp0 = wrow + (u64)t_id * 34ull;
        const u8* bp1 = wrow + (u64)(t_id + 160u) * 34ull;
        const float dw0 = f16_to_f32(ld_u16(bp0));
        const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
        const float dw1 = f16_to_f32(ld_u16(bp1));
        const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
        float p = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
        p += dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
        acc[rw][tk] = p;
      }}
    }}
    for (u32 rw = 0u; rw < 4u; ++rw) {{
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const float ws = wave_sum(acc[rw][tk]);
        if (lane == 0u) s_red[rw * {T}u + tk][wave] = ws;
      }}
    }}
    BAR();
    if (t_id < {4 * T}u) {{
      const u32 rw = t_id / {T}u;
      const u32 tk = t_id % {T}u;
      const float sum = s_red[t_id][0] + s_red[t_id][1] + s_red[t_id][2] + s_red[t_id][3] + s_red[t_id][4];
      down[(u64)tk * {HC_LR}ull + row_base + rw] = fast_silu(sum * 0.25f);
    }}"""
  else:
    down_gemv_body = rf"""
    const u64 row_base = (u64)b * 4ull;
    #pragma clang loop unroll(disable)
    for (u32 rw = 0u; rw < 4u; ++rw) {{
      const u8* wrow = w_down + (row_base + rw) * {DOWN_ROW_BYTES}ull;
      const u8* bp0 = wrow + (u64)t_id * 34ull;
      const u8* bp1 = wrow + (u64)(t_id + 160u) * 34ull;
      const float dw0 = f16_to_f32(ld_u16(bp0));
      const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
      const float dw1 = f16_to_f32(ld_u16(bp1));
      const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
      float acc[{T}];
      #pragma unroll
      for (int tk = 0; tk < {T}; ++tk) acc[tk] = 0.0f;
      #pragma clang loop unroll(disable)
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
        const float dx0 = f16_to_f32(ld_u16(xp0));
        const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
        float p = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
        const u8* xp1 = xq + ((u64)tk * 320ull + t_id + 160u) * 36ull;
        const float dx1 = f16_to_f32(ld_u16(xp1));
        const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
        p += dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
        acc[tk] = p;
      }}
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const float ws = wave_sum(acc[tk]);
        if (lane == 0u) s_red[tk][wave] = ws;
      }}
      BAR();
      if (t_id < {T}u) {{
        const u32 tk = t_id;
        const float sum = s_red[tk][0] + s_red[tk][1] + s_red[tk][2] + s_red[tk][3] + s_red[tk][4];
        down[(u64)tk * {HC_LR}ull + row_base + rw] = fast_silu(sum * 0.25f);
      }}
      BAR();
    }}"""

  inj_q8_body = rf"""
    const u8* wrow = w_inj + (u64)(b - 80u) * {DOWN_ROW_BYTES}ull;
    const u8* bp0 = wrow + (u64)t_id * 34ull;
    const u8* bp1 = wrow + (u64)(t_id + 160u) * 34ull;
    const float dw0 = f16_to_f32(ld_u16(bp0));
    const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
    const float dw1 = f16_to_f32(ld_u16(bp1));
    const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
    float acc[{T}];
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) acc[tk] = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const float dx0 = f16_to_f32(ld_u16(xp0));
      const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
      float p = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
      const u8* xp1 = xq + ((u64)tk * 320ull + t_id + 160u) * 36ull;
      const float dx1 = f16_to_f32(ld_u16(xp1));
      const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
      p += dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
      acc[tk] = p;
    }}
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const float ws = wave_sum(acc[tk]);
      if (lane == 0u) s_red[tk][wave] = ws;
    }}
    BAR();
    if (t_id < {T}u) {{
      const u32 tk = t_id;
      const float sum = s_red[tk][0] + s_red[tk][1] + s_red[tk][2] + s_red[tk][3] + s_red[tk][4];
      inj_out[(u64)tk * 4ull + (b - 80u)] = sum;
    }}""" if has_inj else ""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 160)(
    {param_list}) {{
  __attribute__((shared)) float s_red[{S_RED_ROWS}][5];

  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;

  u8* xq      = (u8*)(scratch + {OFF_XQ}u);
  float* down = scratch + {OFF_DOWN}u;
  float* rs_g = scratch + {OFF_RS}u;
  u32* bar_ptr = (u32*)(scratch + {OFF_BAR}u);
  const u32 bslot = __atomic_load_n(bar_ptr + 2u, __ATOMIC_ACQUIRE) & 1u;

  // ---------------- Phase 1: GTT AR + R' writeback + RMSNorm + Q8_1 quant (T WGs) ----------------
  if (b < {T}u) {{
    const u32 tk = b;
    {write_prep}
    #pragma clang loop unroll(disable)
    for (u32 cc = 0u; cc < 4u; ++cc) {{
      {r_load_update}
      float ss = 0.0f;
      #pragma unroll
      for (int k = 0; k < 4; ++k) ss += rv0[k]*rv0[k] + rv1[k]*rv1[k] + rv2[k]*rv2[k] + rv3[k]*rv3[k];
      const float ws = wave_sum(ss);
      if (lane == 0u) s_red[0][wave] = ws;
      BAR();
      const float tot = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + s_red[0][4];
      const float rs = fast_rsqrtf(tot * (1.0f / (float){N_EMBD}) + {eps}f);
      if (t_id == 0u) rs_g[(u64)tk * 4ull + cc] = rs;
      BAR();

      const u64 w_off = (u64)cc * {N_EMBD}ull + (u64)t_id * 16ull;
      rv0 = rv0 * rs * ld_f32x4(w_norm + w_off);
      rv1 = rv1 * rs * ld_f32x4(w_norm + w_off + 4ull);
      rv2 = rv2 * rs * ld_f32x4(w_norm + w_off + 8ull);
      rv3 = rv3 * rs * ld_f32x4(w_norm + w_off + 12ull);

      float lmax = __builtin_fmaxf(__builtin_fabsf(rv0[0]), __builtin_fabsf(rv0[1]));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv0[2]), __builtin_fabsf(rv0[3])));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv1[0]), __builtin_fabsf(rv1[1])));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv1[2]), __builtin_fabsf(rv1[3])));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv2[0]), __builtin_fabsf(rv2[1])));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv2[2]), __builtin_fabsf(rv2[3])));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv3[0]), __builtin_fabsf(rv3[1])));
      lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(rv3[2]), __builtin_fabsf(rv3[3])));
      const float amax = __builtin_fmaxf(lmax, shfl_xor_c_f32<1u>(lmax));
      float lsum = 0.0f;
      #pragma unroll
      for (int k = 0; k < 4; ++k) lsum += rv0[k] + rv1[k] + rv2[k] + rv3[k];
      const float sum = lsum + shfl_xor_c_f32<1u>(lsum);
      const float d = amax / 127.0f;

      const u32 q0 = pack_i8x4_scale(rv0[0], rv0[1], rv0[2], rv0[3], d, amax);
      const u32 q1 = pack_i8x4_scale(rv1[0], rv1[1], rv1[2], rv1[3], d, amax);
      const u32 q2 = pack_i8x4_scale(rv2[0], rv2[1], rv2[2], rv2[3], d, amax);
      const u32 q3 = pack_i8x4_scale(rv3[0], rv3[1], rv3[2], rv3[3], d, amax);

      const u32 blk = cc * 80u + (t_id >> 1);
      u32* xqp = (u32*)(xq + ((u64)tk * 320ull + blk) * 36ull);
      if ((t_id & 1u) == 0u) {{
        xqp[0] = pack_f16x2(d, sum);
        xqp[1] = q0; xqp[2] = q1; xqp[3] = q2; xqp[4] = q3;
      }} else {{
        xqp[5] = q0; xqp[6] = q1; xqp[7] = q2; xqp[8] = q3;
      }}
    }}
  }}

  device_grid_sync_fast(bar_ptr + bslot, err_dev, {N_WGs}u);
  if (b == 0u && t_id == 0u) {{
    __atomic_store_n(bar_ptr + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
    __atomic_store_n(bar_ptr + 2u, bslot ^ 1u, __ATOMIC_RELEASE);
  }}

  // ---------------- Phase 2: w_down (80 WGs x 4 rows) & w_inj (4 WGs x 1 row) ----------------------
  if ({1 if has_inj else 0} && b >= 80u) {{
    {inj_gemv if inj_bf16 else inj_q8_body}
  }} else {{
    {down_gemv_body}
  }}
}}
"""


def hc_decode_up_src(
  T: int,
  *,
  r_bf16: bool = True,
  emit_q8: bool = True,
  name: str = "hc_decode_up",
) -> str:
  """Kernel 2 of decode HC (80 WGs x 160 threads): lo_q8 quant + coalesced w_up + mean_c + Q8_1."""
  assert 1 <= T <= 16
  UP_ROW_BYTES = (HC_LR // 32) * Q8_0_BLOCK_BYTES  # 340 bytes
  R_TYPE = "u16" if r_bf16 else "float"
  T_CHUNK = min(T, 5)
  LOAD_R = (
    "bf16_to_f32(ld_u16((const u8*)(R + r_idx)))"
    if r_bf16
    else "R[r_idx]"
  )
  q8_param = ",\n    u8* __restrict__ q8_out" if emit_q8 else ""

  OFF_DOWN = T * (HC_DIM // 32) * 9
  OFF_RS = OFF_DOWN + T * HC_LR

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 160)(
    const {R_TYPE}* __restrict__ R,
    float* __restrict__ mixed{q8_param},
    const float* __restrict__ scratch,
    const float* __restrict__ w_norm,
    const u8* __restrict__ w_up) {{
  __attribute__((shared)) u32 s_w[2720];  // 32 * 340 B = 10880 B (exact 1 stream of 32 cols)
  __attribute__((shared)) u8  s_lo[{T * 360}];
  __attribute__((shared)) float s_up[{T_CHUNK}][5][32];
  __attribute__((shared)) float s_ms[{T}][32];
  __attribute__((shared)) float s_rs[{T * 4}];

  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 dc = b * 32u + lane;

  const float* down = scratch + {OFF_DOWN}u;
  const float* rs_g = scratch + {OFF_RS}u;

  for (u32 blk = wave; blk < {T * 10}u; blk += 5u) {{
    const float v = down[(u64)blk * 32ull + lane];
    q8_1_store_lane_u32(v, s_lo + blk * 36u, lane);
  }}
  if (t_id < {T * 4}u) s_rs[t_id] = rs_g[t_id];
  for (u32 tk = wave; tk < {T}u; tk += 5u) s_ms[tk][lane] = 0.0f;

  const u32* sw_row = s_w + lane * 85u;
  const bool even_w = ((wave & 1u) == 0u);
  const u32 blk0 = wave;
  const u32 blk1 = wave + 5u;
  const u32 off_e = (even_w ? (blk0 >> 1) : (blk1 >> 1)) * 17u;
  const u32 off_o = (even_w ? (blk1 >> 1) : (blk0 >> 1)) * 17u + 8u;

  #pragma clang loop unroll(disable)
  for (u32 cc = 0u; cc < 4u; ++cc) {{
    const u8* w_base = w_up + ((u64)cc * {N_EMBD}ull + b * 32u) * {UP_ROW_BYTES}ull;
    #pragma unroll
    for (u32 i = 0u; i < 4u; ++i) {{
      const u32 idx = i * 160u + t_id;
      const u32x4 v = ld_u32x4(w_base + (u64)idx * 16ull);
      __builtin_memcpy((u8*)s_w + idx * 16u, &v, 16);
    }}
    if (t_id < 40u) {{
      const u32 idx = 640u + t_id;
      const u32x4 v = ld_u32x4(w_base + (u64)idx * 16ull);
      __builtin_memcpy((u8*)s_w + idx * 16u, &v, 16);
    }}
    BAR();

    // Unpack even/odd Q8_0 blocks via 4B-aligned LDS loads (0 LDS bank conflicts since gcd(85,32)=1!)
    const u32 he = sw_row[off_e];
    const float dwe = f16_to_f32(he & 0xffffu);
    const u32 e1 = sw_row[off_e + 1u], e2 = sw_row[off_e + 2u], e3 = sw_row[off_e + 3u], e4 = sw_row[off_e + 4u];
    const u32 e5 = sw_row[off_e + 5u], e6 = sw_row[off_e + 6u], e7 = sw_row[off_e + 7u], e8 = sw_row[off_e + 8u];
    const u32x4 qAe = (u32x4){{(he >> 16) | (e1 << 16), (e1 >> 16) | (e2 << 16), (e2 >> 16) | (e3 << 16), (e3 >> 16) | (e4 << 16)}};
    const u32x4 qBe = (u32x4){{(e4 >> 16) | (e5 << 16), (e5 >> 16) | (e6 << 16), (e6 >> 16) | (e7 << 16), (e7 >> 16) | (e8 << 16)}};

    const float dwo = f16_to_f32(sw_row[off_o] >> 16);
    const u32x4 qAo = (u32x4){{sw_row[off_o + 1u], sw_row[off_o + 2u], sw_row[off_o + 3u], sw_row[off_o + 4u]}};
    const u32x4 qBo = (u32x4){{sw_row[off_o + 5u], sw_row[off_o + 6u], sw_row[off_o + 7u], sw_row[off_o + 8u]}};

    const float dw0 = even_w ? dwe : dwo;
    const u32x4 qA0 = even_w ? qAe : qAo;
    const u32x4 qB0 = even_w ? qBe : qBo;
    const float dw1 = even_w ? dwo : dwe;
    const u32x4 qA1 = even_w ? qAo : qAe;
    const u32x4 qB1 = even_w ? qBo : qBe;

    const float wn = w_norm[(u64)cc * {N_EMBD}ull + dc];

    #pragma clang loop unroll(disable)
    for (u32 t0 = 0u; t0 < {T}u; t0 += {T_CHUNK}u) {{
      #pragma clang loop unroll(disable)
      for (u32 k = 0u; k < {T_CHUNK}u; ++k) {{
        const u32 tk = t0 + k;
        if (tk < {T}u) {{
          const u32* xp0 = (const u32*)(s_lo + (tk * 10u + blk0) * 36u);
          const float dx0 = f16_to_f32(xp0[0] & 0xffffu);
          const u32x4 xA0 = (u32x4){{xp0[1], xp0[2], xp0[3], xp0[4]}};
          const u32x4 xB0 = (u32x4){{xp0[5], xp0[6], xp0[7], xp0[8]}};
          float p = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
          const u32* xp1 = (const u32*)(s_lo + (tk * 10u + blk1) * 36u);
          const float dx1 = f16_to_f32(xp1[0] & 0xffffu);
          const u32x4 xA1 = (u32x4){{xp1[1], xp1[2], xp1[3], xp1[4]}};
          const u32x4 xB1 = (u32x4){{xp1[5], xp1[6], xp1[7], xp1[8]}};
          p += dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
          s_up[k][wave][lane] = p;
        }}
      }}
      BAR();
      if (wave < {T_CHUNK}u) {{
        const u32 tk = t0 + wave;
        if (tk < {T}u) {{
          const float up_v = s_up[wave][0][lane] + s_up[wave][1][lane] + s_up[wave][2][lane]
                           + s_up[wave][3][lane] + s_up[wave][4][lane];
          const u64 r_idx = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + dc;
          const float rv = {LOAD_R};
          const float xn = rv * s_rs[tk * 4u + cc] * wn;
          s_ms[tk][lane] += xn * fast_sigmoid(up_v);
        }}
      }}
      if (t0 + {T_CHUNK}u < {T}u || cc < 3u) BAR();
    }}
  }}

  for (u32 tk = wave; tk < {T}u; tk += 5u) {{
    const float mv = s_ms[tk][lane] * 0.25f;
    mixed[(u64)tk * {N_EMBD}ull + dc] = mv;
    {"q8_1_store_lane_u32(mv, q8_out + ((u64)tk * " + str(HC_BLOCKS) + "ull + b) * 36ull, lane);" if emit_q8 else ""}
  }}
}}
"""


def hc_fused_decode_src(
  T: int,
  *,
  do_allreduce: bool = True,
  do_write: bool = True,
  has_inj: bool = True,
  r_bf16: bool = True,
  inj_bf16: bool = False,
  emit_q8: bool = True,
  call_id: int = 0,
  eps: float = 1e-6,
  name: str = "hc_fused_decode",
) -> str:
  """Single-launch 80-WG fused (GTT AllReduce + HC Write + HC Read + Q8_1 Quant) for T=1..16.

  Math verified against Strata gr.cu & hc.cuh:
    R'[t, c, d] = R[t, c, d] + bo_sum[t, d] * (2 * sigmoid(inj_prev[t, c] / 4))
    rs[t, c]    = rsqrt(mean_d(R'[t, c, d]^2) + eps)
    xn[t, c, d] = R'[t, c, d] * rs[t, c] * w_norm[c, d]
    lo[t, k]    = silu((xn[t] @ w_down[k]) / 4)        for k in [0, 320)
    inj[t, c]   = xn[t] @ w_inj[c]                     for c in [0, 4) (when has_inj)
    mixed[t, d] = mean_c(xn[t, c, d] * sigmoid(lo[t] @ w_up[c * 2560 + d]))
    q8_out      = block_q8_1(mixed)                    (when emit_q8)
  """
  assert 1 <= T <= 16
  DOWN_ROW_BYTES = (HC_DIM // 32) * Q8_0_BLOCK_BYTES   # 320 * 34 = 10880
  UP_ROW_BYTES = (HC_LR // 32) * Q8_0_BLOCK_BYTES      # 10 * 34 = 340
  INJ_ROW_BYTES = (HC_DIM * 2) if inj_bf16 else DOWN_ROW_BYTES
  N_ROWS = HC_ROWS if has_inj else HC_LR
  R_TYPE = "u16" if r_bf16 else "float"

  OFF_BO = 0
  OFF_PART = T * N_EMBD
  OFF_SSP = OFF_PART + HC_NS * T * HC_ROWS
  OFF_RS = OFF_SSP + T * HC_NS
  OFF_LOQ8 = OFF_RS + T * HC
  OFF_BAR = OFF_LOQ8 + T * (HC_LR // 32) * 9

  params = [
    f"{R_TYPE}* __restrict__ R",
    "float* __restrict__ mixed",
    "float* __restrict__ scratch",
    "const float* __restrict__ w_norm",
    "const u8* __restrict__ w_down",
    "const u8* __restrict__ w_up",
  ]
  if has_inj:
    params.append("float* __restrict__ inj_out")
    params.append("const u8* __restrict__ w_inj")
  if emit_q8:
    params.append("u8* __restrict__ q8_out")
  if do_write:
    params.append("const float* __restrict__ bo_in")
    params.append("const float* __restrict__ inj_prev")
  if do_allreduce:
    params.append("const u64* __restrict__ mbox_vas")
    params.append("const u32* __restrict__ tag_buf")
  params.append("u32* __restrict__ err_dev")
  param_list = ",\n    ".join(params)

  if r_bf16:
    load_r_fn = "DEV float hc_ld_r(const u16* R, u64 idx) { return bf16_to_f32(ld_u16((const u8*)(R + idx))); }"
    store_r_fn = "DEV void hc_st_r(u16* R, u64 idx, float v) { R[idx] = f32_to_bf16_bits(v); }"
    round_r_expr = "bf16_to_f32((u32)f32_to_bf16_bits(rv))"
  else:
    load_r_fn = "DEV float hc_ld_r(const float* R, u64 idx) { return R[idx]; }"
    store_r_fn = "DEV void hc_st_r(float* R, u64 idx, float v) { R[idx] = v; }"
    round_r_expr = "rv"

  if do_allreduce and do_write:
    stage0_code = rf"""
  {{
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    const u32 rank = (u32)mbox_vas[7];
    u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
    const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
    u32* gtt_err = (u32*)mbox_vas[4];
    float* bo_sum = scratch + {OFF_BO}u;

    for (u32 e = t_id; e < {T * 4}u; e += 256u) {{
      const u32 tk = e >> 2;
      const u32 quad = b * 4u + (e & 3u);
      const u64 q_idx = (u64)tk * {N_EMBD // 8}ull + quad;
      const f32x4 lo = ld_f32x4(bo_in + q_idx * 8ull);
      const f32x4 hi = ld_f32x4(bo_in + q_idx * 8ull + 4ull);
      const u32x4 pkt = (u32x4){{
        pack_bf16x2(lo[0], lo[1]), pack_bf16x2(lo[2], lo[3]),
        pack_bf16x2(hi[0], hi[1]), pack_bf16x2(hi[2], hi[3]),
      }};
      st_u32x4_volatile(my_data + q_idx, pkt);
    }}
    gtt_signal_block(my_flag, b, tag);
    gtt_wait_block(peer_flag, b, tag, gtt_err);
    for (u32 e = t_id; e < {T * 4}u; e += 256u) {{
      #pragma clang fp contract(off)
      const u32 tk = e >> 2;
      const u32 quad = b * 4u + (e & 3u);
      const u64 q_idx = (u64)tk * {N_EMBD // 8}ull + quad;
      const f32x4 lo = ld_f32x4(bo_in + q_idx * 8ull);
      const f32x4 hi = ld_f32x4(bo_in + q_idx * 8ull + 4ull);
      const u32x4 own_q = (u32x4){{
        pack_bf16x2(lo[0], lo[1]), pack_bf16x2(lo[2], lo[3]),
        pack_bf16x2(hi[0], hi[1]), pack_bf16x2(hi[2], hi[3]),
      }};
      const u32x4 peer_q = ld_u32x4_volatile(peer_data + q_idx);
      const f32x4 o_lo = (f32x4){{ bf16_to_f32(own_q.x), bf16_to_f32(own_q.x >> 16), bf16_to_f32(own_q.y), bf16_to_f32(own_q.y >> 16) }};
      const f32x4 o_hi = (f32x4){{ bf16_to_f32(own_q.z), bf16_to_f32(own_q.z >> 16), bf16_to_f32(own_q.w), bf16_to_f32(own_q.w >> 16) }};
      const f32x4 p_lo = (f32x4){{ bf16_to_f32(peer_q.x), bf16_to_f32(peer_q.x >> 16), bf16_to_f32(peer_q.y), bf16_to_f32(peer_q.y >> 16) }};
      const f32x4 p_hi = (f32x4){{ bf16_to_f32(peer_q.z), bf16_to_f32(peer_q.z >> 16), bf16_to_f32(peer_q.w), bf16_to_f32(peer_q.w >> 16) }};
      st_f32x4(bo_sum + q_idx * 8ull,        (rank == 0u) ? (o_lo + p_lo) : (p_lo + o_lo));
      st_f32x4(bo_sum + q_idx * 8ull + 4ull, (rank == 0u) ? (o_hi + p_hi) : (p_hi + o_hi));
    }}
  }}
  device_grid_sync(bar_ptr, err_dev, {HC_BLOCKS}u);
"""
    bo_ptr_expr = f"(scratch + {OFF_BO}u)"
  elif do_write:
    stage0_code = ""
    bo_ptr_expr = "bo_in"
  else:
    stage0_code = ""
    bo_ptr_expr = "(const float*)0"

  if do_write:
    rprime_expr = rf"""(
      [&](u32 tk, u32 cc, u32 col) -> float {{
        float rv = hc_ld_r(R, (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col);
        const float w_inj_gate = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + cc] * 0.25f);
        rv = rv + bo_eff[(u64)tk * {N_EMBD}ull + col] * w_inj_gate;
        return {round_r_expr};
      }})"""
  else:
    rprime_expr = rf"""(
      [&](u32 tk, u32 cc, u32 col) -> float {{
        return hc_ld_r(R, (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col);
      }})"""

  if has_inj and inj_bf16:
    inj_dot_branch = rf"""
          const u8* wrow = w_inj + (u64)(row - {HC_LR}u) * {INJ_ROW_BYTES}ull + (u64)col0 * 2ull;
          for (u32 tk = 0u; tk < {T}u; ++tk) {{
            float acc = 0.0f;
            #pragma clang loop unroll(disable)
            for (u32 q = 0u; q < 64u; q += 8u) {{
              const u32 c_off = j * 64u + q;
              const u32x4 ww = ld_u32x4(wrow + (u64)c_off * 2ull);
              const float xd_blk = s_xd[tk * 16u + (c_off >> 5)];
              const i8* xqp = s_xq + (tk * 512u + c_off);
              acc += bf16_to_f32(ww.x) * ((float)xqp[0] * xd_blk)
                   + bf16_to_f32(ww.x >> 16) * ((float)xqp[1] * xd_blk)
                   + bf16_to_f32(ww.y) * ((float)xqp[2] * xd_blk)
                   + bf16_to_f32(ww.y >> 16) * ((float)xqp[3] * xd_blk)
                   + bf16_to_f32(ww.z) * ((float)xqp[4] * xd_blk)
                   + bf16_to_f32(ww.z >> 16) * ((float)xqp[5] * xd_blk)
                   + bf16_to_f32(ww.w) * ((float)xqp[6] * xd_blk)
                   + bf16_to_f32(ww.w >> 16) * ((float)xqp[7] * xd_blk);
            }}
            acc = sub8_sum(acc);
            if (j == 0u) part[((u64)s * {T}ull + tk) * {HC_ROWS}ull + row] = acc;
          }}"""
  else:
    inj_dot_branch = rf"""
          const u8* wrow = (row < {HC_LR}u)
            ? (w_down + (u64)row * {DOWN_ROW_BYTES}ull + (u64)(s * 16u) * 34ull)
            : ({"w_inj + (u64)(row - " + str(HC_LR) + "u) * " + str(DOWN_ROW_BYTES) + "ull + (u64)(s * 16u) * 34ull" if has_inj else "w_down"});
          const u8* bp0 = wrow + (u64)j * 34ull;
          const u8* bp1 = wrow + (u64)(j + 8u) * 34ull;
          const float dw0 = f16_to_f32(ld_u16(bp0));
          const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
          const float dw1 = f16_to_f32(ld_u16(bp1));
          const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
          #pragma clang loop unroll(disable)
          for (u32 tk = 0u; tk < {T}u; ++tk) {{
            const u8* xp0 = (const u8*)(s_xq + tk * 512u + j * 32u);
            const u8* xp1 = (const u8*)(s_xq + tk * 512u + (j + 8u) * 32u);
            const u32x4 xA0 = ld_u32x4(xp0), xB0 = ld_u32x4(xp0 + 16u);
            const u32x4 xA1 = ld_u32x4(xp1), xB1 = ld_u32x4(xp1 + 16u);
            const float dx0 = s_xd[tk * 16u + j];
            const float dx1 = s_xd[tk * 16u + j + 8u];
            float acc = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0))
                      + dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
            acc = sub8_sum(acc);
            if (j == 0u) part[((u64)s * {T}ull + tk) * {HC_ROWS}ull + row] = acc;
          }}"""

  LDS_BYTES_S1 = T * 512 + T * 16 * 4 + 32
  LDS_BYTES_S3 = T * (HC_LR // 32) * 36 + T * HC * 4 + T * 32 * 4
  LDS_WORDS = (max(LDS_BYTES_S1, LDS_BYTES_S3) + 15) // 4

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
{load_r_fn}
{store_r_fn}

KERNEL({name}, 256)(
    {param_list}) {{
  __attribute__((shared)) u32 s_buf[{LDS_WORDS}];
  __attribute__((shared)) float s_red[8];

  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;

  float* part = scratch + {OFF_PART}u;
  float* ssp  = scratch + {OFF_SSP}u;
  float* rs_g = scratch + {OFF_RS}u;
  u8* lo_q8   = (u8*)(scratch + {OFF_LOQ8}u);
  u32* bar_ptr = (u32*)(scratch + {OFF_BAR}u);
  const float* bo_eff = {bo_ptr_expr};
  auto rprime = {rprime_expr};

  {stage0_code}

  {{
    i8* s_xq = (i8*)s_buf;
    float* s_xd = (float*)(s_xq + {T * 512}u);
    const u32 s = b / {HC_RG}u;
    const u32 grp = b % {HC_RG}u;
    const u32 col0 = s * {HC_SL}u;
    const u32 cc = s / {HC_SPS}u;
    const u32 i0 = (s % {HC_SPS}u) * {HC_SL}u;

    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      float sq_sum = 0.0f;
      #pragma unroll
      for (u32 pass = 0u; pass < 2u; ++pass) {{
        const u32 blk = pass * 8u + wave;
        const u32 off = blk * 32u + lane;
        const float rv = rprime(tk, cc, i0 + off);
        sq_sum += rv * rv;
        const float xv = rv * w_norm[col0 + off];
        const float amax = wave_max(__builtin_fabsf(xv));
        const float dx = amax / 127.0f;
        s_xq[tk * 512u + off] = (amax == 0.0f) ? (i8)0 : (i8)(i32)fast_rintf(xv / dx);
        if (lane == 0u) s_xd[tk * 16u + blk] = dx;
      }}
      if (grp == 0u) {{
        const float ws = wave_sum(sq_sum);
        if (lane == 0u) s_red[wave] = ws;
        BAR();
        if (t_id == 0u) {{
          float tot = 0.0f;
          for (u32 w = 0u; w < 8u; ++w) tot += s_red[w];
          ssp[(u64)tk * {HC_NS}ull + s] = tot;
        }}
        BAR();
      }}
    }}
    BAR();

    const u32 j = t_id & 7u;
    const u32 sw = t_id >> 3;
    for (u32 rp = 0u; rp < 3u; ++rp) {{
      const u32 row = grp * {HC_RPG}u + rp * 32u + sw;
      if (row < {N_ROWS}u) {{
        if ({1 if (has_inj and inj_bf16) else 0} && row >= {HC_LR}u) {{
          {inj_dot_branch if (has_inj and inj_bf16) else ""}
        }} else {{
          {inj_dot_branch if not (has_inj and inj_bf16) else rf'''
          const u8* wrow = w_down + (u64)row * {DOWN_ROW_BYTES}ull + (u64)(s * 16u) * 34ull;
          const u8* bp0 = wrow + (u64)j * 34ull;
          const u8* bp1 = wrow + (u64)(j + 8u) * 34ull;
          const float dw0 = f16_to_f32(ld_u16(bp0));
          const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
          const float dw1 = f16_to_f32(ld_u16(bp1));
          const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
          #pragma clang loop unroll(disable)
          for (u32 tk = 0u; tk < {T}u; ++tk) {{
            const u8* xp0 = (const u8*)(s_xq + tk * 512u + j * 32u);
            const u8* xp1 = (const u8*)(s_xq + tk * 512u + (j + 8u) * 32u);
            const u32x4 xA0 = ld_u32x4(xp0), xB0 = ld_u32x4(xp0 + 16u);
            const u32x4 xA1 = ld_u32x4(xp1), xB1 = ld_u32x4(xp1 + 16u);
            const float dx0 = s_xd[tk * 16u + j];
            const float dx1 = s_xd[tk * 16u + j + 8u];
            float acc = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0))
                      + dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
            acc = sub8_sum(acc);
            if (j == 0u) part[((u64)s * {T}ull + tk) * {HC_ROWS}ull + row] = acc;
          }}'''}
        }}
      }}
    }}
  }}
  device_grid_sync(bar_ptr, err_dev, {HC_BLOCKS}u);

  {{
    const u32 ITEMS_PER_TOK = {11 if has_inj else 10}u;
    const u32 TOTAL_ITEMS = {T}u * ITEMS_PER_TOK;
    if (b == 0u && t_id < {T * HC}u) {{
      const u32 tk = t_id / {HC}u;
      const u32 cc = t_id % {HC}u;
      float ss = 0.0f;
      #pragma unroll
      for (u32 ss_i = 0u; ss_i < {HC_SPS}u; ++ss_i) {{
        ss += ssp[(u64)tk * {HC_NS}ull + cc * {HC_SPS}u + ss_i];
      }}
      rs_g[(u64)tk * {HC}ull + cc] = fast_rsqrtf(ss * (1.0f / (float){N_EMBD}) + {eps}f);
    }}
    const u32 item_idx = b;
    for (u32 it = item_idx; it < TOTAL_ITEMS; it += {HC_BLOCKS}u) {{
      if (wave == 0u) {{
        const u32 tk = it / ITEMS_PER_TOK;
        const u32 blk = it % ITEMS_PER_TOK;
        float rs_loc[{HC}];
        #pragma unroll
        for (u32 cc = 0u; cc < {HC}u; ++cc) {{
          float ss = 0.0f;
          #pragma unroll
          for (u32 ss_i = 0u; ss_i < {HC_SPS}u; ++ss_i) {{
            ss += ssp[(u64)tk * {HC_NS}ull + cc * {HC_SPS}u + ss_i];
          }}
          rs_loc[cc] = fast_rsqrtf(ss * (1.0f / (float){N_EMBD}) + {eps}f);
        }}
        if (blk < 10u) {{
          const u32 r = blk * 32u + lane;
          float sum = 0.0f;
          #pragma unroll
          for (u32 cc = 0u; cc < {HC}u; ++cc) {{
            float p = 0.0f;
            #pragma unroll
            for (u32 ss_i = 0u; ss_i < {HC_SPS}u; ++ss_i) {{
              p += part[((u64)(cc * {HC_SPS}u + ss_i) * {T}ull + tk) * {HC_ROWS}ull + r];
            }}
            sum += rs_loc[cc] * p;
          }}
          const float lo_val = fast_silu(sum * 0.25f);
          q8_1_store_lane_u32(lo_val, lo_q8 + ((u64)tk * 10ull + blk) * 36ull, lane);
        }} {"else if (lane < 4u) { const u32 r = " + str(HC_LR) + "u + lane; float sum = 0.0f; for (u32 cc = 0u; cc < 4u; ++cc) { float p = 0.0f; for (u32 ss_i = 0u; ss_i < 5u; ++ss_i) p += part[((u64)(cc * 5u + ss_i) * " + str(T) + "ull + tk) * " + str(HC_ROWS) + "ull + r]; sum += rs_loc[cc] * p; } inj_out[(u64)tk * 4ull + lane] = sum; }" if has_inj else ""}
      }}
    }}
  }}
  device_grid_sync(bar_ptr, err_dev, {HC_BLOCKS}u);

  // Stream loop outside tk keeps Stage 3 VGPRs <= ~48 instead of hoisting 72 VGPRs!
  {{
    u8* s_lo = (u8*)s_buf;
    float* s_rs = (float*)(s_lo + {T * 360}u);
    float* s_ms = s_rs + {T * HC}u;

    for (u32 i = t_id * 4u; i < {T * 360}u; i += 256u * 4u) {{
      u32 w = ld_u32(lo_q8 + i);
      __builtin_memcpy(s_lo + i, &w, 4);
    }}
    for (u32 i = t_id; i < {T * HC}u; i += 256u) {{
      s_rs[i] = rs_g[i];
    }}
    for (u32 i = t_id; i < {T * 32}u; i += 256u) {{
      s_ms[i] = 0.0f;
    }}
    BAR();

    const u32 col = t_id >> 3;
    const u32 j   = t_id & 7u;
    const u32 dc  = b * 32u + col;

    #pragma clang loop unroll(disable)
    for (u32 cc = 0u; cc < {HC}u; ++cc) {{
      const float wn = w_norm[(u64)cc * {N_EMBD}ull + dc];
      const u8* wrow = w_up + ((u64)cc * {N_EMBD}ull + dc) * {UP_ROW_BYTES}ull;
      const u8* bp0 = wrow + (u64)j * 34ull;
      const float dw0 = f16_to_f32(ld_u16(bp0));
      const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
      float dw1 = 0.0f;
      u32x4 qA1 = (u32x4){{0u, 0u, 0u, 0u}}, qB1 = (u32x4){{0u, 0u, 0u, 0u}};
      if (j < 2u) {{
        const u8* bp1 = wrow + (u64)(j + 8u) * 34ull;
        dw1 = f16_to_f32(ld_u16(bp1));
        qA1 = ld_u32x4(bp1 + 2u);
        qB1 = ld_u32x4(bp1 + 18u);
      }}
      #pragma clang loop unroll(disable)
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const u8* xp0 = s_lo + (tk * 10u + j) * 36u;
        const float dx0 = f16_to_f32(ld_u16(xp0));
        const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
        float acc = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
        if (j < 2u) {{
          const u8* xp1 = s_lo + (tk * 10u + j + 8u) * 36u;
          const float dx1 = f16_to_f32(ld_u16(xp1));
          const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
          acc += dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
        }}
        acc = sub8_sum(acc);
        if (j == 0u) {{
          const float rv = rprime(tk, cc, dc);
          {"hc_st_r(R, (u64)tk * " + str(HC_DIM) + "ull + (u64)cc * " + str(N_EMBD) + "ull + dc, rv);" if do_write else ""}
          const float xn = rv * s_rs[tk * {HC}u + cc] * wn;
          s_ms[tk * 32u + col] += xn * fast_sigmoid(acc);
        }}
      }}
    }}
    BAR();
    for (u32 i = t_id; i < {T * 32}u; i += 256u) {{
      const u32 tk = i >> 5;
      const u32 c_i = i & 31u;
      const float mv = s_ms[i] * 0.25f;
      s_ms[i] = mv;
      mixed[(u64)tk * {N_EMBD}ull + b * 32u + c_i] = mv;
    }}
    {rf'''
    BAR();
    for (u32 tk = wave; tk < {T}u; tk += 8u) {{
      q8_1_store_lane_u32(s_ms[tk * 32u + lane], q8_out + ((u64)tk * {HC_BLOCKS}ull + b) * 36ull, lane);
    }}''' if emit_q8 else ""}
  }}
}}
"""


def hc_decode_scratch_floats(T: int) -> int:
  """Return required float32 scratch elements for hc_fused_decode_kernel at batch size T."""
  return max(
    T * ((HC_DIM // 32) * 9 + HC_LR + HC * 80) + 8 + T * 84 + 160,
    (HC_DIM // 32) * 9 + HC_LR + HC * 80 + 8 + N_EMBD + 64,
  )


# -----------------------------------------------------------------------------
# 3. Prefill HC Write & HC Read Kernels (T=64..4096, Fused WMMA + Vectorized)
# -----------------------------------------------------------------------------

def hc_write_prefill_src(T: int, *, r_bf16: bool = True, out_of_place: bool = False, name: str = "hc_write_prefill") -> str:
  """128-bit vectorized HC residual write for prefill (1 WG per token, 160 threads -> 1x bo read, 4-stream prefetch)."""
  R_TYPE = "u16" if r_bf16 else "float"
  R_IN = "R_in" if out_of_place else "R"
  R_OUT = "R_out" if out_of_place else "R"
  if r_bf16:
    stream_loop = rf"""
  const float wg0 = s_gate[0], wg1 = s_gate[1], wg2 = s_gate[2], wg3 = s_gate[3];
  const u64 r_base = (u64)tk * {HC_DIM}ull + (u64)t_id * 16ull;
  const u32x4 r0_0 = ld_u32x4((const u8*)({R_IN} + r_base)),                       r1_0 = ld_u32x4((const u8*)({R_IN} + r_base + 8ull));
  const u32x4 r0_1 = ld_u32x4((const u8*)({R_IN} + r_base + {N_EMBD}ull)),         r1_1 = ld_u32x4((const u8*)({R_IN} + r_base + {N_EMBD}ull + 8ull));
  const u32x4 r0_2 = ld_u32x4((const u8*)({R_IN} + r_base + {2 * N_EMBD}ull)),     r1_2 = ld_u32x4((const u8*)({R_IN} + r_base + {2 * N_EMBD}ull + 8ull));
  const u32x4 r0_3 = ld_u32x4((const u8*)({R_IN} + r_base + {3 * N_EMBD}ull)),     r1_3 = ld_u32x4((const u8*)({R_IN} + r_base + {3 * N_EMBD}ull + 8ull));
  auto wr_stream = [&](u64 s_off, u32x4 r0, u32x4 r1, float wg) {{
    const f32x4 o0 = (f32x4){{bf16_to_f32(r0.x), bf16_to_f32(r0.x >> 16), bf16_to_f32(r0.y), bf16_to_f32(r0.y >> 16)}} + bo0 * wg;
    const f32x4 o1 = (f32x4){{bf16_to_f32(r0.z), bf16_to_f32(r0.z >> 16), bf16_to_f32(r0.w), bf16_to_f32(r0.w >> 16)}} + bo1 * wg;
    const f32x4 o2 = (f32x4){{bf16_to_f32(r1.x), bf16_to_f32(r1.x >> 16), bf16_to_f32(r1.y), bf16_to_f32(r1.y >> 16)}} + bo2 * wg;
    const f32x4 o3 = (f32x4){{bf16_to_f32(r1.z), bf16_to_f32(r1.z >> 16), bf16_to_f32(r1.w), bf16_to_f32(r1.w >> 16)}} + bo3 * wg;
    const u32x4 w0 = (u32x4){{pack_bf16x2(o0[0], o0[1]), pack_bf16x2(o0[2], o0[3]), pack_bf16x2(o1[0], o1[1]), pack_bf16x2(o1[2], o1[3])}};
    const u32x4 w1 = (u32x4){{pack_bf16x2(o2[0], o2[1]), pack_bf16x2(o2[2], o2[3]), pack_bf16x2(o3[0], o3[1]), pack_bf16x2(o3[2], o3[3])}};
    __builtin_memcpy((u8*)({R_OUT} + r_base + s_off), &w0, 16);
    __builtin_memcpy((u8*)({R_OUT} + r_base + s_off + 8ull), &w1, 16);
  }};
  wr_stream(0ull,               r0_0, r1_0, wg0);
  wr_stream({N_EMBD}ull,        r0_1, r1_1, wg1);
  wr_stream({2 * N_EMBD}ull,    r0_2, r1_2, wg2);
  wr_stream({3 * N_EMBD}ull,    r0_3, r1_3, wg3);"""
  else:
    stream_loop = rf"""
  #pragma clang loop unroll(disable)
  for (u32 cc = 0u; cc < {HC}u; ++cc) {{
    const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + (u64)t_id * 16ull;
    const float wg = s_gate[cc];
    st_f32x4({R_OUT} + r_off,         ld_f32x4({R_IN} + r_off)         + bo0 * wg);
    st_f32x4({R_OUT} + r_off + 4ull,  ld_f32x4({R_IN} + r_off + 4ull)  + bo1 * wg);
    st_f32x4({R_OUT} + r_off + 8ull,  ld_f32x4({R_IN} + r_off + 8ull)  + bo2 * wg);
    st_f32x4({R_OUT} + r_off + 12ull, ld_f32x4({R_IN} + r_off + 12ull) + bo3 * wg);
  }}"""

  sig = (
    f"{R_TYPE}* __restrict__ R_out,\n    const {R_TYPE}* __restrict__ R_in,\n    const float* __restrict__ bo,\n    const float* __restrict__ inj_prev"
    if out_of_place else
    f"{R_TYPE}* __restrict__ R,\n    const float* __restrict__ bo,\n    const float* __restrict__ inj_prev"
  )
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 160)(
    {sig}) {{
  __attribute__((shared)) float s_gate[4];
  const u32 tk = wg_id();
  if (tk >= {T}u) return;
  const u32 t_id = tid();
  if (t_id < {HC}u) {{
    s_gate[t_id] = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + t_id] * 0.25f);
  }}
  BAR();

  const u64 bo_off = (u64)tk * {N_EMBD}ull + (u64)t_id * 16ull;
  const f32x4 bo0 = ld_f32x4(bo + bo_off);
  const f32x4 bo1 = ld_f32x4(bo + bo_off + 4ull);
  const f32x4 bo2 = ld_f32x4(bo + bo_off + 8ull);
  const f32x4 bo3 = ld_f32x4(bo + bo_off + 12ull);
{stream_loop}
}}
"""


def hc_prefill_norm_q8_src(
  T: int,
  *,
  r_bf16: bool = True,
  eps: float = 1e-6,
  xn_bf16: bool = False,
  name: str = "hc_prefill_norm_q8",
) -> str:
  """Single-read vectorized prefill HC Stage A: RMSNorm -> xn[T, 10240] (F32 or BF16) + Q8_1 xq[T, 320]."""
  R_TYPE = "u16" if r_bf16 else "float"
  XN_TYPE = "u16" if xn_bf16 else "float"
  if r_bf16:
    ld_r = rf"""
  const u32x4 r0 = ld_u32x4((const u8*)(R + base + (u64)t_id * 16ull));
  const u32x4 r1 = ld_u32x4((const u8*)(R + base + (u64)t_id * 16ull + 8ull));
  const f32x4 v0 = (f32x4){{bf16_to_f32(r0.x), bf16_to_f32(r0.x >> 16), bf16_to_f32(r0.y), bf16_to_f32(r0.y >> 16)}};
  const f32x4 v1 = (f32x4){{bf16_to_f32(r0.z), bf16_to_f32(r0.z >> 16), bf16_to_f32(r0.w), bf16_to_f32(r0.w >> 16)}};
  const f32x4 v2 = (f32x4){{bf16_to_f32(r1.x), bf16_to_f32(r1.x >> 16), bf16_to_f32(r1.y), bf16_to_f32(r1.y >> 16)}};
  const f32x4 v3 = (f32x4){{bf16_to_f32(r1.z), bf16_to_f32(r1.z >> 16), bf16_to_f32(r1.w), bf16_to_f32(r1.w >> 16)}};"""
  else:
    ld_r = rf"""
  const f32x4 v0 = ld_f32x4(R + base + (u64)t_id * 16ull);
  const f32x4 v1 = ld_f32x4(R + base + (u64)t_id * 16ull + 4ull);
  const f32x4 v2 = ld_f32x4(R + base + (u64)t_id * 16ull + 8ull);
  const f32x4 v3 = ld_f32x4(R + base + (u64)t_id * 16ull + 12ull);"""

  if xn_bf16:
    st_xn = rf"""
  const u32x4 xw0 = (u32x4){{pack_bf16x2(xv0[0], xv0[1]), pack_bf16x2(xv0[2], xv0[3]), pack_bf16x2(xv1[0], xv1[1]), pack_bf16x2(xv1[2], xv1[3])}};
  const u32x4 xw1 = (u32x4){{pack_bf16x2(xv2[0], xv2[1]), pack_bf16x2(xv2[2], xv2[3]), pack_bf16x2(xv3[0], xv3[1]), pack_bf16x2(xv3[2], xv3[3])}};
  __builtin_memcpy((u8*)(xn + base + (u64)t_id * 16ull), &xw0, 16);
  __builtin_memcpy((u8*)(xn + base + (u64)t_id * 16ull + 8ull), &xw1, 16);"""
  else:
    st_xn = rf"""
  st_f32x4(xn + base + (u64)t_id * 16ull,         xv0);
  st_f32x4(xn + base + (u64)t_id * 16ull + 4ull,  xv1);
  st_f32x4(xn + base + (u64)t_id * 16ull + 8ull,  xv2);
  st_f32x4(xn + base + (u64)t_id * 16ull + 12ull, xv3);"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 160)(
    {XN_TYPE}* __restrict__ xn,
    u8* __restrict__ xq,
    const {R_TYPE}* __restrict__ R,
    const float* __restrict__ w_norm) {{
  __attribute__((shared)) float s_red[5];
  const u32 tc = wg_id();
  const u32 tk = tc / {HC}u;
  const u32 cc = tc % {HC}u;
  if (tk >= {T}u) return;

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u64 base = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull;
  const u64 wbase = (u64)cc * {N_EMBD}ull;
{ld_r}

  float ss = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) ss += v0[k]*v0[k] + v1[k]*v1[k] + v2[k]*v2[k] + v3[k]*v3[k];
  const float ws = wave_sum(ss);
  if (lane == 0u) s_red[wave] = ws;
  BAR();
  const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4];
  const float rs = fast_rsqrtf(tot * (1.0f / (float){N_EMBD}) + {eps}f);

  const f32x4 xv0 = v0 * rs * ld_f32x4(w_norm + wbase + (u64)t_id * 16ull);
  const f32x4 xv1 = v1 * rs * ld_f32x4(w_norm + wbase + (u64)t_id * 16ull + 4ull);
  const f32x4 xv2 = v2 * rs * ld_f32x4(w_norm + wbase + (u64)t_id * 16ull + 8ull);
  const f32x4 xv3 = v3 * rs * ld_f32x4(w_norm + wbase + (u64)t_id * 16ull + 12ull);
{st_xn}

  float lmax = __builtin_fmaxf(__builtin_fabsf(xv0[0]), __builtin_fabsf(xv0[1]));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv0[2]), __builtin_fabsf(xv0[3])));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv1[0]), __builtin_fabsf(xv1[1])));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv1[2]), __builtin_fabsf(xv1[3])));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv2[0]), __builtin_fabsf(xv2[1])));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv2[2]), __builtin_fabsf(xv2[3])));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv3[0]), __builtin_fabsf(xv3[1])));
  lmax = __builtin_fmaxf(lmax, __builtin_fmaxf(__builtin_fabsf(xv3[2]), __builtin_fabsf(xv3[3])));
  const float amax = __builtin_fmaxf(lmax, shfl_xor_c_f32<1u>(lmax));
  float lsum = 0.0f;
  #pragma unroll
  for (int k = 0; k < 4; ++k) lsum += xv0[k] + xv1[k] + xv2[k] + xv3[k];
  const float sum = lsum + shfl_xor_c_f32<1u>(lsum);
  const float d = amax / 127.0f;

  const u32 q0 = pack_i8x4_scale(xv0[0], xv0[1], xv0[2], xv0[3], d, amax);
  const u32 q1 = pack_i8x4_scale(xv1[0], xv1[1], xv1[2], xv1[3], d, amax);
  const u32 q2 = pack_i8x4_scale(xv2[0], xv2[1], xv2[2], xv2[3], d, amax);
  const u32 q3 = pack_i8x4_scale(xv3[0], xv3[1], xv3[2], xv3[3], d, amax);

  const u32 blk = cc * {N_EMBD // 32}u + (t_id >> 1);
  u32* xqp = (u32*)(xq + ((u64)tk * {HC_DIM // 32}ull + blk) * 36ull);
  if ((t_id & 1u) == 0u) {{
    xqp[0] = pack_f16x2(d, sum);
    xqp[1] = q0; xqp[2] = q1; xqp[3] = q2; xqp[4] = q3;
  }} else {{
    xqp[5] = q0; xqp[6] = q1; xqp[7] = q2; xqp[8] = q3;
  }}
}}
"""


def hc_prefill_silu_q8_src(T: int, *, name: str = "hc_prefill_silu_q8") -> str:
  """Prefill HC Stage B post-op: silu(down_raw[T, 320] / 4.0f) -> Q8_1 lo_q8[T, 10]."""
  TOTAL_BLKS = T * (HC_LR // 32)
  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 256)(u8* __restrict__ lo_q8, const float* __restrict__ down_raw) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 blk = wg_id() * 8u + wave;
  if (blk >= {TOTAL_BLKS}u) return;
  const float v = fast_silu(down_raw[(u64)blk * 32ull + lane] * 0.25f);
  q8_1_store_lane_u32(v, lo_q8 + (u64)blk * 36ull, lane);
}}
"""


def hc_prefill_inj_q8_src(T: int, *, name: str = "hc_prefill_inj_q8") -> str:
  """Prefill HC inject projection: 1 wave per token reads xq ONCE across all 4 w_inj rows (4x less BW)."""
  NB = HC_DIM // 32  # 320
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ inj_out,
    const u8* __restrict__ w_inj,
    const u8* __restrict__ xq) {{
  // 1 WG (8 waves) processes 8 tokens; 1 wave reads xq[tk] ONCE for all 4 w_inj streams
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 tk = wg_id() * 8u + wave;
  if (tk >= {T}u) return;

  const u8* xrow = xq + (u64)tk * {X_ROW_BYTES}ull;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  #pragma clang loop unroll(disable)
  for (u32 b = lane; b < {NB}u; b += 32u) {{
    const u8* xp = xrow + (u64)b * 36ull;
    const float dx = f16_to_f32(ld_u16(xp));
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    auto dot_row = [&](u32 cc) -> float {{
      const u8* bp = w_inj + (u64)cc * {ROW_BYTES}ull + (u64)b * 34ull;
      const float dw = f16_to_f32(ld_u16(bp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      return dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
    }};
    acc0 += dot_row(0u);
    acc1 += dot_row(1u);
    acc2 += dot_row(2u);
    acc3 += dot_row(3u);
  }}
  acc0 = wave_sum(acc0);
  acc1 = wave_sum(acc1);
  acc2 = wave_sum(acc2);
  acc3 = wave_sum(acc3);
  if (lane == 0u) {{
    st_f32x4(inj_out + (u64)tk * {HC}ull, (f32x4){{acc0, acc1, acc2, acc3}});
  }}
}}
"""


def hc_prefill_gate_mean_q8_src(T: int, *, emit_q8: bool = True, name: str = "hc_prefill_gate_mean_q8") -> str:
  """Prefill HC Stage C post-op: mixed[t, d] = mean_c(xn[t, c, d] * sigmoid(up_raw[t, c, d])) + optional Q8_1."""
  NB = N_EMBD // 32  # 80
  TOTAL_BLKS = T * NB
  q8_param = ", u8* __restrict__ q8_out" if emit_q8 else ""
  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ mixed{q8_param},
    const float* __restrict__ xn,
    const float* __restrict__ up_raw) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 gblk = wg_id() * 8u + wave;
  if (gblk >= {TOTAL_BLKS}u) return;
  const u32 tk = gblk / {NB}u;
  const u32 b  = gblk % {NB}u;
  const u32 d  = b * 32u + lane;

  float acc = 0.0f;
  #pragma unroll
  for (u32 cc = 0u; cc < {HC}u; ++cc) {{
    const u64 idx = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + d;
    acc += xn[idx] * fast_sigmoid(up_raw[idx]);
  }}
  const float mv = acc * 0.25f;
  mixed[(u64)tk * {N_EMBD}ull + d] = mv;
  {"q8_1_store_lane_u32(mv, q8_out + (u64)gblk * 36ull, lane);" if emit_q8 else ""}
}}
"""


def hc_prefill_down_silu_q8_src(
  T: int,
  *,
  name: str = "hc_prefill_down_silu_q8",
) -> str:
  """Fused INT8 WMMA w_down[320, 10240] x xq[T, 10240] -> silu(/4) -> lo_q8[T, 10*36] (0 down_raw DRAM!)."""
  assert T >= 1
  BM, BT, NT, LDA = 32, 64, 256, 48
  NTT = (T + BT - 1) // BT
  DOWN_ROW_BYTES = (HC_DIM // 32) * Q8_0_BLOCK_BYTES  # 10880
  XQ_ROW_BYTES = (HC_DIM // 32) * Q8_1_BLOCK_BYTES    # 11520

  # 4 Q8_0 blocks per K-iteration (BK = 128): As = 4*32*48 = 6144 B, Bs = 4*64*48 = 12288 B, scales = 1536 B
  WMMA_LDS_BYTES = 4 * BM * LDA + 4 * BT * LDA + 4 * BM * 4 + 4 * BT * 4  # 19968 B
  EP_LDS_BYTES = BT * 36 * 4  # 9216 B
  UNION_WORDS = (max(WMMA_LDS_BYTES, EP_LDS_BYTES) + 15) // 4

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, {NT})(
    u8* __restrict__ lo_q8,
    const u8* __restrict__ w_down,
    const u8* __restrict__ xq) {{
  __attribute__((shared, aligned(16))) u32 s_union[{UNION_WORDS}];

  u8* As_base  = (u8*)s_union;
  u8* Bs_base  = As_base + {4 * BM * LDA}u;
  float* sws   = (float*)(Bs_base + {4 * BT * LDA}u);
  float* sxs   = sws + {4 * BM}u;

  const u32 t = tid();
  const u32 lane = lane_id();
  const u32 wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const u32 wr = wave >> 2;  // 0..1 (16 rows per wave)
  const u32 wt = wave & 3u;  // 0..3 (16 tokens per wave)
  const u32 l16 = lane & 15u;
  const u32 h = lane >> 4;
  const u32 m_blk = wg_id() / {NTT}u;  // 0..9 (each covers 32 M-rows = 1 Q8_1 block)
  const u32 row0 = m_blk * {BM}u;
  const u32 tok0 = (wg_id() % {NTT}u) * {BT}u;
  const u32 tok_loc = wt * 16u + l16;

  f32x4 acc0 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 acc1 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

  const u32 a_kb = t >> 6;
  const u32 a_tl = t & 63u;
  const u32 a_r  = a_tl >> 1;
  const u32 a_c  = a_tl & 1u;
  const u32 pr_a = (a_r & ~15u) | ((a_r & 1u) << 3) | ((a_r & 15u) >> 1);
  const u32 gr_a = row0 + a_r;

  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {HC_DIM // 32}u; k += 4u) {{
    {{
      const u8* bp = w_down + (u64)gr_a * {DOWN_ROW_BYTES}ull + (u64)(k + a_kb) * 34ull;
      const u32x4 wv = ld_u32x4(bp + 2u + a_c * 16u);
      __builtin_memcpy(As_base + (a_kb * {BM}u + a_r) * {LDA}u + a_c * 16u, &wv, 16);
      if (a_c == 0u) sws[a_kb * {BM}u + pr_a] = f16_to_f32(ld_u16(bp));
    }}
    #pragma unroll
    for (u32 j = 0u; j < 2u; ++j) {{
      const u32 tj = j * 256u + t;
      const u32 b_kb = tj >> 7;
      const u32 b_tl = tj & 127u;
      const u32 b_tk = b_tl >> 1;
      const u32 b_c  = b_tl & 1u;
      const u32 gt = (tok0 + b_tk < {T}u) ? (tok0 + b_tk) : ({T - 1}u);
      const u8* xp = xq + (u64)gt * {XQ_ROW_BYTES}ull + (u64)(k + b_kb) * 36ull;
      const u32x4 xv = ld_u32x4(xp + 4u + b_c * 16u);
      __builtin_memcpy(Bs_base + (b_kb * {BT}u + b_tk) * {LDA}u + b_c * 16u, &xv, 16);
      if (b_c == 0u) sxs[b_kb * {BT}u + b_tk] = f16_to_f32(ld_u16(xp));
    }}
    BAR();

    #pragma clang loop unroll(disable)
    for (u32 k_i = 0u; k_i < 4u; ++k_i) {{
      const u8* As = As_base + k_i * {BM * LDA}u;
      const u8* Bs = Bs_base + k_i * {BT * LDA}u;
      i32x4 a0, a1, b0, b1;
      __builtin_memcpy(&a0, As + (wr * 16u + l16) * {LDA}u, 16);
      __builtin_memcpy(&a1, As + (wr * 16u + l16) * {LDA}u + 16u, 16);
      __builtin_memcpy(&b0, Bs + (wt * 16u + l16) * {LDA}u, 16);
      __builtin_memcpy(&b1, Bs + (wt * 16u + l16) * {LDA}u + 16u, 16);
      f32x4 sw0, sw1;
      __builtin_memcpy(&sw0, &sws[k_i * {BM}u + wr * 16u + h * 8u], 16);
      __builtin_memcpy(&sw1, &sws[k_i * {BM}u + wr * 16u + h * 8u + 4u], 16);
      const float sx = sxs[k_i * {BT}u + tok_loc];
      i32x8 ci = (i32x8){{0, 0, 0, 0, 0, 0, 0, 0}};
      ci = wmma_i8_i32(a0, b0, ci);
      ci = wmma_i8_i32(a1, b1, ci);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {{
        acc0[i] += (float)ci[i]     * (sw0[i] * sx);
        acc1[i] += (float)ci[i + 4] * (sw1[i] * sx);
      }}
    }}
    BAR();
  }}

  float* s_ep = (float*)s_union;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {{
    s_ep[tok_loc * 36u + wr * 16u + 2u * (u32)i + h]        = acc0[i];
    s_ep[tok_loc * 36u + wr * 16u + 2u * ((u32)i + 4u) + h] = acc1[i];
  }}
  BAR();

  for (u32 tk = wave; tk < {BT}u; tk += 8u) {{
    const u32 gt = tok0 + tk;
    if (gt < {T}u) {{
      const float v = fast_silu(s_ep[tk * 36u + lane] * 0.25f);
      q8_1_store_lane_u32(v, lo_q8 + ((u64)gt * 10ull + m_blk) * 36ull, lane);
    }}
  }}
}}
"""


def hc_prefill_up_gate_mean_q8_src(
  T: int,
  *,
  emit_q8: bool = True,
  xn_bf16: bool = True,
  name: str = "hc_prefill_up_gate_mean_q8",
) -> str:
  """Fused INT8 WMMA w_up + mean_c(xn * sigmoid(up)) + optional Q8_1 (BM=64, BT=32 -> 3 WGs/CU!)."""
  assert T >= 1
  BM, BT, NT = 64, 32, 256
  NTT = (T + BT - 1) // BT
  UP_ROW_BYTES = (HC_LR // 32) * Q8_0_BLOCK_BYTES  # 340
  XN_TYPE = "u16" if xn_bf16 else "float"
  q8_param = ",\n    u8* __restrict__ q8_out" if emit_q8 else ""

  # Persistent across cc=0..3: Bs_all[32][336 B] + sxs_all[10][32] = 10752 + 1280 = 12032 B
  BS_BYTES = BT * 336   # 10752 (stride 336 = 21 * 16B -> gcd(21,8)=1 -> 0 bank conflicts!)
  SXS_BYTES = 10 * BT * 4  # 1280
  AS_STRIDE = 80        # 2 * 32 + 16 pad = 80 = 5 * 16B -> gcd(5,8)=1 -> 0 bank conflicts!
  AS_BYTES = BM * AS_STRIDE  # 5120
  SWS_BYTES = 2 * BM * 4     # 512

  if xn_bf16:
    xn_load_lds = rf"""
    {{
      const u32 tk_loc = t >> 3;
      const u32 q_loc = (t & 7u) * 8u;
      const u32 gt = (tok0 + tk_loc < {T}u) ? (tok0 + tk_loc) : ({T - 1}u);
      const u8* xp_n = (const u8*)(xn + (u64)gt * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + row0 + q_loc);
      const u32x4 n0 = ld_u32x4(xp_n);
      __builtin_memcpy(s_xn_bf + tk_loc * 66u + q_loc, &n0, 16);
    }}"""
    xn_elem = lambda r_expr: f"bf16_to_f32((u32)s_xn_bf[tok_loc * 66u + ({r_expr})])"
    XN_LDS_BYTES = BT * 66 * 2  # 4224 B -> total LDS 17664 B <= 21845 B (3 WGs/CU!)
  else:
    xn_load_lds = rf"""
    for (u32 it = 0u; it < 2u; ++it) {{
      const u32 idx = it * 256u + t;
      const u32 tk_loc = idx >> 4;
      const u32 q_loc = (idx & 15u) * 4u;
      const u32 gt = (tok0 + tk_loc < {T}u) ? (tok0 + tk_loc) : ({T - 1}u);
      const float* xp_n = xn + (u64)gt * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + row0 + q_loc;
      const f32x4 fv = ld_f32x4(xp_n);
      __builtin_memcpy(s_xn_f32 + tk_loc * 68u + q_loc, &fv, 16);
    }}"""
    xn_elem = lambda r_expr: f"s_xn_f32[tok_loc * 68u + ({r_expr})]"
    XN_LDS_BYTES = BT * 68 * 4  # 8704 B

  SCRATCH_AFTER_BS = max(AS_BYTES + SWS_BYTES, XN_LDS_BYTES)
  MS_LDS_BYTES = BT * 68 * 4  # 8704 B
  UNION_WORDS = (max(BS_BYTES + SXS_BYTES + SCRATCH_AFTER_BS, MS_LDS_BYTES) + 15) // 4

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, {NT})(
    float* __restrict__ mixed{q8_param},
    const {XN_TYPE}* __restrict__ xn,
    const u8* __restrict__ w_up,
    const u8* __restrict__ lo_q8) {{
  __attribute__((shared, aligned(16))) u32 s_union[{UNION_WORDS}];

  u8* Bs_all     = (u8*)s_union;
  float* sxs_all = (float*)(Bs_all + {BS_BYTES}u);
  u8* As_base    = (u8*)(sxs_all + {10 * BT}u);
  float* sws     = (float*)(As_base + {AS_BYTES}u);
  u16* s_xn_bf   = (u16*)As_base;
  float* s_xn_f32 = (float*)As_base;

  const u32 t = tid();
  const u32 lane = lane_id();
  const u32 wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const u32 wr = wave >> 1;
  const u32 wt = wave & 1u;
  const u32 l16 = lane & 15u;
  const u32 h = lane >> 4;
  const u32 row0 = (wg_id() / {NTT}u) * {BM}u;
  const u32 tok0 = (wg_id() % {NTT}u) * {BT}u;
  const u32 tok_loc = wt * 16u + l16;

  // Load ALL 10 K-blocks of lo_q8 ONCE for the entire kernel (32 tokens * 20 = 640 chunks)!
  #pragma clang loop unroll(disable)
  for (u32 idx = t; idx < 640u; idx += 256u) {{
    const u32 bk_i = idx >> 6;  // 0..9
    const u32 tl   = idx & 63u;
    const u32 tk_l = tl >> 1;
    const u32 c_l  = tl & 1u;
    const u32 gt = (tok0 + tk_l < {T}u) ? (tok0 + tk_l) : ({T - 1}u);
    const u8* xp = lo_q8 + (u64)gt * 360ull + (u64)bk_i * 36ull;
    const u32x4 xv = ld_u32x4(xp + 4u + c_l * 16u);
    __builtin_memcpy(Bs_all + tk_l * 336u + bk_i * 32u + c_l * 16u, &xv, 16);
    if (c_l == 0u) sxs_all[bk_i * {BT}u + tk_l] = f16_to_f32(ld_u16(xp));
  }}
  BAR();

  const u32 a_k2 = t >> 7;
  const u32 a_tl = t & 127u;
  const u32 a_r  = a_tl >> 1;
  const u32 a_c  = a_tl & 1u;
  const u32 pr_a = (a_r & ~15u) | ((a_r & 1u) << 3) | ((a_r & 15u) >> 1);
  const u32 gr_a = row0 + a_r;

  f32x4 m_acc0 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}}, m_acc1 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

  #pragma clang loop unroll(disable)
  for (u32 cc = 0u; cc < {HC}u; ++cc) {{
    f32x4 up_acc0 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}}, up_acc1 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

    #pragma clang loop unroll(disable)
    for (u32 b0 = 0u; b0 < 10u; b0 += 2u) {{
      {{
        const u8* bp = w_up + ((u64)cc * {N_EMBD}ull + gr_a) * {UP_ROW_BYTES}ull + (u64)(b0 + a_k2) * 34ull;
        const u32x4 wv = ld_u32x4(bp + 2u + a_c * 16u);
        __builtin_memcpy(As_base + a_r * {AS_STRIDE}u + a_k2 * 32u + a_c * 16u, &wv, 16);
        if (a_c == 0u) sws[a_k2 * {BM}u + pr_a] = f16_to_f32(ld_u16(bp));
      }}
      BAR();

      #pragma unroll
      for (u32 k_i = 0u; k_i < 2u; ++k_i) {{
        i32x4 b0v, b1v, a0v, a1v;
        __builtin_memcpy(&b0v, Bs_all + tok_loc * 336u + (b0 + k_i) * 32u, 16);
        __builtin_memcpy(&b1v, Bs_all + tok_loc * 336u + (b0 + k_i) * 32u + 16u, 16);
        const float sx = sxs_all[(b0 + k_i) * {BT}u + tok_loc];
        __builtin_memcpy(&a0v, As_base + (wr * 16u + l16) * {AS_STRIDE}u + k_i * 32u, 16);
        __builtin_memcpy(&a1v, As_base + (wr * 16u + l16) * {AS_STRIDE}u + k_i * 32u + 16u, 16);
        f32x4 sw0, sw1;
        __builtin_memcpy(&sw0, &sws[k_i * {BM}u + wr * 16u + h * 8u], 16);
        __builtin_memcpy(&sw1, &sws[k_i * {BM}u + wr * 16u + h * 8u + 4u], 16);
        i32x8 ci = (i32x8){{0, 0, 0, 0, 0, 0, 0, 0}};
        ci = wmma_i8_i32(a0v, b0v, ci);
        ci = wmma_i8_i32(a1v, b1v, ci);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
          up_acc0[i] += (float)ci[i]     * (sw0[i] * sx);
          up_acc1[i] += (float)ci[i + 4] * (sw1[i] * sx);
        }}
      }}
      BAR();
    }}

{xn_load_lds}
    BAR();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
      const u32 c0 = wr * 16u + 2u * (u32)i + h;
      const u32 c1 = wr * 16u + 2u * ((u32)i + 4u) + h;
      m_acc0[i] += ({xn_elem("c0")}) * fast_sigmoid(up_acc0[i]);
      m_acc1[i] += ({xn_elem("c1")}) * fast_sigmoid(up_acc1[i]);
    }}
    BAR();
  }}

  float* s_ms = (float*)s_union;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {{
    const u32 c0 = wr * 16u + 2u * (u32)i + h;
    const u32 c1 = wr * 16u + 2u * ((u32)i + 4u) + h;
    s_ms[tok_loc * 68u + c0] = m_acc0[i] * 0.25f;
    s_ms[tok_loc * 68u + c1] = m_acc1[i] * 0.25f;
  }}
  BAR();

  #pragma clang loop unroll(disable)
  for (u32 it = 0u; it < 8u; ++it) {{
    const u32 idx = it * 8u + wave;
    const u32 tl_out = idx >> 1;
    const u32 bk_out = idx & 1u;
    const u32 gt = tok0 + tl_out;
    if (gt < {T}u) {{
      const float mv = s_ms[tl_out * 68u + bk_out * 32u + lane];
      mixed[(u64)gt * {N_EMBD}ull + row0 + bk_out * 32u + lane] = mv;
      {"q8_1_store_lane_u32(mv, q8_out + ((u64)gt * " + str(N_EMBD // 32) + "ull + (row0 >> 5) + bk_out) * 36ull, lane);" if emit_q8 else ""}
    }}
  }}
}}
"""


# -----------------------------------------------------------------------------
# 4. TinyGrad Python Wrapper Functions (compatible with Tensor.custom_kernel & @TinyJit)
# -----------------------------------------------------------------------------

def _hc_fused_decode_t1_ov4_src(
  *,
  has_inj: bool = True,
  emit_q8: bool = True,
  call_id: int = 0,
  eps: float = 1e-6,
  name: str = "hc_fused_decode_fast",
) -> str:
  """T=1 ultra-low-latency 1-kernel decode: 4 dedicated GTT AR WGs + 4x w_up LDS preload (~24.9 us)."""
  OFF_XQ = 0
  OFF_DOWN = (HC_DIM // 32) * 9
  OFF_PSS = OFF_DOWN + HC_LR
  OFF_BAR = OFF_PSS + HC * 80
  OFF_BOSUM = OFF_BAR + 8

  params = [
    "u16* __restrict__ R",
    "float* __restrict__ mixed",
    "float* __restrict__ scratch",
    "const float* __restrict__ w_norm",
    "const u8* __restrict__ w_down",
    "const u8* __restrict__ w_up",
  ]
  if has_inj:
    params.append("float* __restrict__ inj_out")
    params.append("const u8* __restrict__ w_inj")
  if emit_q8:
    params.append("u8* __restrict__ q8_out")
  params.extend([
    "const float* __restrict__ bo_in",
    "const float* __restrict__ inj_prev",
    "const u64* __restrict__ mbox_vas",
    "const u32* __restrict__ tag_buf",
    "u32* __restrict__ err_dev",
  ])
  param_list = ",\n    ".join(params)

  ar_base = 84 if has_inj else 80
  n_bar1 = 84 if has_inj else 80
  pre_wup_str = "".join(rf"""
  {{
    const u8* w_base = w_up + ((u64){c_i}u * {N_EMBD}ull + b * 32u) * 340ull;
    const u32x4 uw0 = ld_u32x4(w_base + (u64)t_id * 16ull);
    const u32x4 uw1 = ld_u32x4(w_base + (u64)(320u + t_id) * 16ull);
    const u32x4 uw2 = (t_id < 40u) ? ld_u32x4(w_base + (u64)(640u + t_id) * 16ull) : (u32x4){{0u, 0u, 0u, 0u}};
    u8* dst = (u8*)s_union + {480 + c_i * 10880}u;
    __builtin_memcpy(dst + t_id * 16u, &uw0, 16);
    __builtin_memcpy(dst + (320u + t_id) * 16u, &uw1, 16);
    if (t_id < 40u) __builtin_memcpy(dst + (640u + t_id) * 16u, &uw2, 16);
  }}""" for c_i in range(4))

  inj_block = rf"""
  if (b >= 80u) {{
    const u8* bp = w_inj + (u64)(b - 80u) * 10880ull + (u64)t_id * 34ull;
    const float dw = f16_to_f32(ld_u16(bp)); const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
    device_grid_sync_fast(bar_ptr + bslot, err_dev, {n_bar1}u);
    if (wave < 4u) {{
      const float* p = pss + (u64)wave * 80ull;
      float v = wave_sum(p[lane] + p[lane + 32u] + ((lane < 16u) ? p[lane + 64u] : 0.0f));
      if (lane == 0u) s_rs[wave] = fast_rsqrtf(v * (1.0f / (float){N_EMBD}) + {eps}f);
    }}
    BAR();
    const u8* xp = xq + (u64)t_id * 36ull;
    const float dx = f16_to_f32(ld_u16(xp)) * s_rs[t_id / 80u];
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    const float ws = wave_sum(dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB)));
    float* s_red = (float*)s_union; if (lane == 0u) s_red[wave] = ws; BAR();
    if (t_id == 0u) inj_out[b - 80u] = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7]+s_red[8]+s_red[9];
    return;
  }}""" if has_inj else ""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
DEV void hc_q8_1_store_pad48(float xi, u32* p32, u32 lane) {{
  const float amax  = wave_max(__builtin_fabsf(xi));
  const float sum   = wave_sum(xi);
  const float d     = amax * (1.0f / 127.0f);
  const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
  const u32 qbyte   = (u32)(u8)((i8)(i32)fast_rintf(xi * inv_d));
  const u32 b1 = shfl_xor_c_u32<1u>(qbyte), b2 = shfl_xor_c_u32<2u>(qbyte), b3 = shfl_xor_c_u32<3u>(qbyte);
  if (lane == 0u) p32[0] = pack_f16x2(d, sum);
  if ((lane & 3u) == 0u) p32[4u + (lane >> 2)] = qbyte | (b1 << 8) | (b2 << 16) | (b3 << 24);
}}

KERNEL({name}, 320)(
    {param_list}) {{
  __attribute__((shared, aligned(16))) float s_rs[4];
  __attribute__((shared, aligned(16))) u32 s_union[12600];
  const u32 b = wg_id(), t_id = tid(), lane = lane_id(), wave = t_id >> 5;
  u8* xq = (u8*)(scratch + {OFF_XQ}u);
  float* down = scratch + {OFF_DOWN}u;
  float* pss = scratch + {OFF_PSS}u;
  u32* bar_ptr = (u32*)(scratch + {OFF_BAR}u);
  float* bo_sum = scratch + {OFF_BOSUM}u;
  const u32 bslot = __atomic_load_n(bar_ptr + 4u, __ATOMIC_ACQUIRE) & 1u;

  if (b >= {ar_base}u) {{
    #pragma clang fp contract(off)
    const u32 ab = b - {ar_base}u;
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u, rank = (u32)mbox_vas[7];
    u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
    const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
    u32* gtt_err = (u32*)mbox_vas[4];
    u32x4 own_q = (u32x4){{0u, 0u, 0u, 0u}};
    const u64 gtt_idx = (u64)ab * 80ull + t_id;
    if (t_id < 80u) {{
      const u64 bo_off = gtt_idx * 8ull;
      const f32x4 lo = ld_f32x4(bo_in + bo_off), hi = ld_f32x4(bo_in + bo_off + 4ull);
      own_q = (u32x4){{pack_bf16x2(lo[0], lo[1]), pack_bf16x2(lo[2], lo[3]), pack_bf16x2(hi[0], hi[1]), pack_bf16x2(hi[2], hi[3])}};
      st_u32x4_volatile(my_data + gtt_idx, own_q);
    }}
    gtt_signal_block(my_flag, ab, tag);
    gtt_wait_block(peer_flag, ab, tag, gtt_err);
    if (t_id < 80u) {{
      const u32x4 peer_q = ld_u32x4_volatile(peer_data + gtt_idx);
      auto add2 = [&](u32 oq, u32 pq) -> f32x2 {{
        const float ol = bf16_to_f32(oq), oh = bf16_to_f32(oq >> 16), pl = bf16_to_f32(pq), ph = bf16_to_f32(pq >> 16);
        return (rank == 0u) ? (f32x2){{ol + pl, oh + ph}} : (f32x2){{pl + ol, ph + oh}};
      }};
      const f32x2 s0 = add2(own_q.x, peer_q.x), s1 = add2(own_q.y, peer_q.y), s2 = add2(own_q.z, peer_q.z), s3 = add2(own_q.w, peer_q.w);
      st_f32x4(bo_sum + gtt_idx * 8ull, (f32x4){{s0[0], s0[1], s1[0], s1[1]}});
      st_f32x4(bo_sum + gtt_idx * 8ull + 4ull, (f32x4){{s2[0], s2[1], s3[0], s3[1]}});
    }}
    dev_fence_release(); BAR();
    if (t_id == 0u) (void)__atomic_fetch_add(bar_ptr + 5u + bslot, 1u, __ATOMIC_ACQ_REL);
    return;
  }}
{inj_block}

  const u64 row_base = (u64)b * 4ull;
  const u8* bp0 = w_down + row_base * 10880ull + (u64)t_id * 34ull;
  const u8* bp1 = bp0 + 10880ull, *bp2 = bp1 + 10880ull, *bp3 = bp2 + 10880ull;
  const float dw0 = f16_to_f32(ld_u16(bp0)); const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
  const float dw1 = f16_to_f32(ld_u16(bp1)); const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
  const float dw2 = f16_to_f32(ld_u16(bp2)); const u32x4 qA2 = ld_u32x4(bp2 + 2u), qB2 = ld_u32x4(bp2 + 18u);
  const float dw3 = f16_to_f32(ld_u16(bp3)); const u32x4 qA3 = ld_u32x4(bp3 + 2u), qB3 = ld_u32x4(bp3 + 18u);
{pre_wup_str}
  const u32 col = b * 32u + lane;
  float r0 = 0.0f, wn0 = 0.0f, g0 = 0.0f;
  if (wave < 4u) {{
    r0 = bf16_to_f32(ld_u16((const u8*)(R + (u64)wave * {N_EMBD}ull + col)));
    wn0 = w_norm[(u64)wave * {N_EMBD}ull + col];
    g0 = 2.0f * fast_sigmoid(inj_prev[wave] * 0.25f);
  }}
  if (t_id == 0u) {{
    const u64 t0 = realtime_clock64();
    while (__atomic_load_n(bar_ptr + 5u + bslot, __ATOMIC_ACQUIRE) < 4u) {{
      if (realtime_clock64() - t0 > 500000000ull) {{ st_u32_volatile(err_dev, ld_u32_volatile(err_dev) | 4u); break; }}
      __builtin_amdgcn_s_sleep(1);
    }}
  }}
  BAR(); dev_fence_acquire();

  if (wave < 4u) {{
    const u32 cc = wave;
    float rv = r0 + bo_sum[col] * g0;
    const u16 bf = f32_to_bf16_bits(rv);
    R[(u64)cc * {N_EMBD}ull + col] = bf;
    rv = bf16_to_f32(bf);
    r0 = rv * wn0;
    const float ws = wave_sum(rv * rv);
    if (lane == 0u) pss[(u64)cc * 80ull + b] = ws;
    q8_1_store_lane_u32(r0, xq + ((u64)cc * 80ull + b) * 36ull, lane);
    float* s_xn = (float*)(s_union + 12408);
    s_xn[cc * 32u + lane] = r0;
  }}

  device_grid_sync_fast(bar_ptr + bslot, err_dev, {n_bar1}u);
  if (b == 0u && t_id == 0u) {{
    __atomic_store_n(bar_ptr + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
    __atomic_store_n(bar_ptr + 5u + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
  }}
  if (wave < 4u) {{
    const float* p = pss + (u64)wave * 80ull;
    float v = wave_sum(p[lane] + p[lane + 32u] + ((lane < 16u) ? p[lane + 64u] : 0.0f));
    if (lane == 0u) s_rs[wave] = fast_rsqrtf(v * (1.0f / (float){N_EMBD}) + {eps}f);
  }}
  BAR();

  {{
    float* s_red = (float*)s_union;
    const u8* xp = xq + (u64)t_id * 36ull;
    const float dx = f16_to_f32(ld_u16(xp)) * s_rs[t_id / 80u];
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    const float ws0 = wave_sum(dw0 * dx * (float)(dot16_ss(qA0, xA) + dot16_ss(qB0, xB)));
    const float ws1 = wave_sum(dw1 * dx * (float)(dot16_ss(qA1, xA) + dot16_ss(qB1, xB)));
    const float ws2 = wave_sum(dw2 * dx * (float)(dot16_ss(qA2, xA) + dot16_ss(qB2, xB)));
    const float ws3 = wave_sum(dw3 * dx * (float)(dot16_ss(qA3, xA) + dot16_ss(qB3, xB)));
    if (lane == 0u) {{ s_red[0u*10u+wave]=ws0; s_red[1u*10u+wave]=ws1; s_red[2u*10u+wave]=ws2; s_red[3u*10u+wave]=ws3; }}
    BAR();
    if (t_id < 4u) {{
      const float* rp = s_red + t_id * 10u;
      down[(u64)b * 4ull + t_id] = fast_silu((rp[0]+rp[1]+rp[2]+rp[3]+rp[4]+rp[5]+rp[6]+rp[7]+rp[8]+rp[9]) * 0.25f);
    }}
  }}
  device_grid_sync_fast(bar_ptr + 2u + bslot, err_dev, 80u);
  if (b == 0u && t_id == 0u) {{
    __atomic_store_n(bar_ptr + 2u + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
    dev_fence_release();
    __atomic_store_n(bar_ptr + 4u, bslot ^ 1u, __ATOMIC_RELEASE);
  }}

  {{
    u8* s_lo = (u8*)s_union;
    u32* s_w_all = (u32*)(s_lo + 480u);
    float* s_up = (float*)((u8*)s_w_all + 43520u);
    float* s_ms = s_up + 1280u;
    float* s_xn = (float*)(s_union + 12408);
    hc_q8_1_store_pad48(down[(u64)wave * 32ull + lane], (u32*)(s_lo + wave * 48u), lane);
    BAR();
    const u32 off_blk = (wave >> 1) * 17u + ((wave & 1u) ? 8u : 0u);
    const bool even_b = ((wave & 1u) == 0u);
    const u8* xp = s_lo + wave * 48u;
    const float dx = f16_to_f32((u16)(*(const u32*)xp & 0xffffu));
    u32x4 xA, xB; __builtin_memcpy(&xA, xp + 16u, 16); __builtin_memcpy(&xB, xp + 32u, 16);
    #pragma unroll
    for (u32 cc = 0u; cc < 4u; ++cc) {{
      const u32* sw_row = s_w_all + cc * 2720u + lane * 85u;
      const u32 w0 = sw_row[off_blk], w1 = sw_row[off_blk+1u], w2 = sw_row[off_blk+2u], w3 = sw_row[off_blk+3u], w4 = sw_row[off_blk+4u];
      const u32 w5 = sw_row[off_blk+5u], w6 = sw_row[off_blk+6u], w7 = sw_row[off_blk+7u], w8 = sw_row[off_blk+8u];
      const float dw = f16_to_f32(even_b ? (w0 & 0xffffu) : (w0 >> 16));
      const u32x4 qA = even_b ? (u32x4){{(w0>>16)|(w1<<16), (w1>>16)|(w2<<16), (w2>>16)|(w3<<16), (w3>>16)|(w4<<16)}} : (u32x4){{w1, w2, w3, w4}};
      const u32x4 qB = even_b ? (u32x4){{(w4>>16)|(w5<<16), (w5>>16)|(w6<<16), (w6>>16)|(w7<<16), (w7>>16)|(w8<<16)}} : (u32x4){{w5, w6, w7, w8}};
      s_up[(cc * 10u + wave) * 32u + lane] = dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
    }}
    BAR();
    if (wave < 4u) {{
      const u32 cc = wave;
      const float* up_p = s_up + cc * 320u + lane;
      const float up_v = up_p[0]+up_p[32]+up_p[64]+up_p[96]+up_p[128]+up_p[160]+up_p[192]+up_p[224]+up_p[256]+up_p[288];
      s_ms[cc * 32u + lane] = s_xn[cc * 32u + lane] * s_rs[cc] * fast_sigmoid(up_v);
    }}
    BAR();
    if (wave == 0u) {{
      const float mv = (s_ms[0u*32u+lane] + s_ms[1u*32u+lane] + s_ms[2u*32u+lane] + s_ms[3u*32u+lane]) * 0.25f;
      mixed[col] = mv;
      {"q8_1_store_lane_u32(mv, q8_out + (u64)b * 36ull, lane);" if emit_q8 else ""}
    }}
  }}
}}
"""


def _hc_fused_decode_midar_bar3_src(
  T: int,
  *,
  has_inj: bool = True,
  emit_q8: bool = True,
  call_id: int = 0,
  eps: float = 1e-6,
  name: str = "hc_fused_decode_fast",
) -> str:
  """T=2..16 fast 1-kernel decode: mid-AR w_down+w_up preload + Barrier#3 80-WG lo_q8 + 2-BAR WMMA."""
  assert 2 <= T <= 16
  OFF_XQ = 0
  OFF_DOWN = T * 320 * 9
  OFF_PSS = OFF_DOWN + T * 320
  OFF_BAR = OFF_PSS + T * 4 * 80
  OFF_LOQ = OFF_BAR + 8
  OFF_LODX = OFF_LOQ + T * 84

  LO_Q_BYTES = (T * 336 + 15) & ~15
  DX_OFF_B = LO_Q_BYTES
  SW_OFF_B = DX_OFF_B + 640
  MS4_OFF_B = SW_OFF_B + 4 * 10880
  MS4_STRIDE = 36
  MS4_CC_F = T * MS4_STRIDE
  UNION_WORDS = (MS4_OFF_B + 4 * MS4_CC_F * 4 + 15) // 4
  TOTAL_COPY_Q = (LO_Q_BYTES + 640) // 16
  N_WGs = 84 if has_inj else 80
  BLKS_PER_WG = (T * 10 + 79) // 80

  params = [
    "u16* __restrict__ R",
    "float* __restrict__ mixed",
    "float* __restrict__ scratch",
    "const float* __restrict__ w_norm",
    "const u8* __restrict__ w_down",
    "const u8* __restrict__ w_up",
  ]
  if has_inj:
    params.append("float* __restrict__ inj_out")
    params.append("const u8* __restrict__ w_inj")
  if emit_q8:
    params.append("u8* __restrict__ q8_out")
  params.extend([
    "const float* __restrict__ bo_in",
    "const float* __restrict__ inj_prev",
    "const u64* __restrict__ mbox_vas",
    "const u32* __restrict__ tag_buf",
    "u32* __restrict__ err_dev",
  ])
  param_list = ",\n    ".join(params)

  inj_block = rf"""
    if (b >= 80u) {{
      const u8* bp = w_inj + (u64)(b - 80u) * 10880ull + (u64)t_id * 34ull;
      const float dw = f16_to_f32(ld_u16(bp)); const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      const u32 cc_b = t_id / 80u;
      #pragma clang loop unroll(disable)
      for (u32 tk = 0u; tk < {T}u; tk += 2u) {{
        const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
        const float dx0 = f16_to_f32(ld_u16(xp0)) * s_rs[tk][cc_b];
        const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
        const float ws0 = wave_sum(dw * dx0 * (float)(dot16_ss(qA, xA0) + dot16_ss(qB, xB0)));
        if (lane == 0u) s_red[tk * 10u + wave] = ws0;
        if (tk + 1u < {T}u) {{
          const u8* xp1 = xp0 + 320ull * 36ull;
          const float dx1 = f16_to_f32(ld_u16(xp1)) * s_rs[tk + 1u][cc_b];
          const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
          const float ws1 = wave_sum(dw * dx1 * (float)(dot16_ss(qA, xA1) + dot16_ss(qB, xB1)));
          if (lane == 0u) s_red[(tk + 1u) * 10u + wave] = ws1;
        }}
      }}
      BAR();
      if (t_id < {T}u) {{
        const float* rp = s_red + t_id * 10u;
        inj_out[(u64)t_id * 4ull + (b - 80u)] = rp[0]+rp[1]+rp[2]+rp[3]+rp[4]+rp[5]+rp[6]+rp[7]+rp[8]+rp[9];
      }}
      return;
    }}""" if has_inj else ""

  if T % 4 == 0:
    stage_b_loop = rf"""
    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < {T}u; tk += 4u) {{
      const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const u8* xp1 = xp0 + 320ull * 36ull, *xp2 = xp1 + 320ull * 36ull, *xp3 = xp2 + 320ull * 36ull;
      const float dx0 = f16_to_f32(ld_u16(xp0)) * s_rs[tk][cc_b];
      const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
      const float dx1 = f16_to_f32(ld_u16(xp1)) * s_rs[tk+1u][cc_b];
      const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
      const float dx2 = f16_to_f32(ld_u16(xp2)) * s_rs[tk+2u][cc_b];
      const u32x4 xA2 = ld_u32x4(xp2 + 4u), xB2 = ld_u32x4(xp2 + 20u);
      const float dx3 = f16_to_f32(ld_u16(xp3)) * s_rs[tk+3u][cc_b];
      const u32x4 xA3 = ld_u32x4(xp3 + 4u), xB3 = ld_u32x4(xp3 + 20u);
      const float d00 = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
      const float d10 = dw1 * dx0 * (float)(dot16_ss(qA1, xA0) + dot16_ss(qB1, xB0));
      const float d20 = dw2 * dx0 * (float)(dot16_ss(qA2, xA0) + dot16_ss(qB2, xB0));
      const float d30 = dw3 * dx0 * (float)(dot16_ss(qA3, xA0) + dot16_ss(qB3, xB0));
      const float d01 = dw0 * dx1 * (float)(dot16_ss(qA0, xA1) + dot16_ss(qB0, xB1));
      const float d11 = dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
      const float d21 = dw2 * dx1 * (float)(dot16_ss(qA2, xA1) + dot16_ss(qB2, xB1));
      const float d31 = dw3 * dx1 * (float)(dot16_ss(qA3, xA1) + dot16_ss(qB3, xB1));
      const float d02 = dw0 * dx2 * (float)(dot16_ss(qA0, xA2) + dot16_ss(qB0, xB2));
      const float d12 = dw1 * dx2 * (float)(dot16_ss(qA1, xA2) + dot16_ss(qB1, xB2));
      const float d22 = dw2 * dx2 * (float)(dot16_ss(qA2, xA2) + dot16_ss(qB2, xB2));
      const float d32 = dw3 * dx2 * (float)(dot16_ss(qA3, xA2) + dot16_ss(qB3, xB2));
      const float d03 = dw0 * dx3 * (float)(dot16_ss(qA0, xA3) + dot16_ss(qB0, xB3));
      const float d13 = dw1 * dx3 * (float)(dot16_ss(qA1, xA3) + dot16_ss(qB1, xB3));
      const float d23 = dw2 * dx3 * (float)(dot16_ss(qA2, xA3) + dot16_ss(qB2, xB3));
      const float d33 = dw3 * dx3 * (float)(dot16_ss(qA3, xA3) + dot16_ss(qB3, xB3));
      const float w00 = wave_sum(d00), w10 = wave_sum(d10), w20 = wave_sum(d20), w30 = wave_sum(d30);
      const float w01 = wave_sum(d01), w11 = wave_sum(d11), w21 = wave_sum(d21), w31 = wave_sum(d31);
      const float w02 = wave_sum(d02), w12 = wave_sum(d12), w22 = wave_sum(d22), w32 = wave_sum(d32);
      const float w03 = wave_sum(d03), w13 = wave_sum(d13), w23 = wave_sum(d23), w33 = wave_sum(d33);
      if (lane == 0u) {{
        s_red[(0u*{T}u+tk)*10u+wave]=w00; s_red[(1u*{T}u+tk)*10u+wave]=w10; s_red[(2u*{T}u+tk)*10u+wave]=w20; s_red[(3u*{T}u+tk)*10u+wave]=w30;
        s_red[(0u*{T}u+tk+1u)*10u+wave]=w01; s_red[(1u*{T}u+tk+1u)*10u+wave]=w11; s_red[(2u*{T}u+tk+1u)*10u+wave]=w21; s_red[(3u*{T}u+tk+1u)*10u+wave]=w31;
        s_red[(0u*{T}u+tk+2u)*10u+wave]=w02; s_red[(1u*{T}u+tk+2u)*10u+wave]=w12; s_red[(2u*{T}u+tk+2u)*10u+wave]=w22; s_red[(3u*{T}u+tk+2u)*10u+wave]=w32;
        s_red[(0u*{T}u+tk+3u)*10u+wave]=w03; s_red[(1u*{T}u+tk+3u)*10u+wave]=w13; s_red[(2u*{T}u+tk+3u)*10u+wave]=w23; s_red[(3u*{T}u+tk+3u)*10u+wave]=w33;
      }}
    }}"""
  else:
    stage_b_loop = rf"""
    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < {T}u; tk += 2u) {{
      const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const float dx0 = f16_to_f32(ld_u16(xp0)) * s_rs[tk][cc_b];
      const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
      const float w00 = wave_sum(dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0)));
      const float w10 = wave_sum(dw1 * dx0 * (float)(dot16_ss(qA1, xA0) + dot16_ss(qB1, xB0)));
      const float w20 = wave_sum(dw2 * dx0 * (float)(dot16_ss(qA2, xA0) + dot16_ss(qB2, xB0)));
      const float w30 = wave_sum(dw3 * dx0 * (float)(dot16_ss(qA3, xA0) + dot16_ss(qB3, xB0)));
      if (lane == 0u) {{ s_red[(0u*{T}u+tk)*10u+wave]=w00; s_red[(1u*{T}u+tk)*10u+wave]=w10; s_red[(2u*{T}u+tk)*10u+wave]=w20; s_red[(3u*{T}u+tk)*10u+wave]=w30; }}
      if (tk + 1u < {T}u) {{
        const u8* xp1 = xp0 + 320ull * 36ull;
        const float dx1 = f16_to_f32(ld_u16(xp1)) * s_rs[tk + 1u][cc_b];
        const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
        const float w01 = wave_sum(dw0 * dx1 * (float)(dot16_ss(qA0, xA1) + dot16_ss(qB0, xB1)));
        const float w11 = wave_sum(dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1)));
        const float w21 = wave_sum(dw2 * dx1 * (float)(dot16_ss(qA2, xA1) + dot16_ss(qB2, xB1)));
        const float w31 = wave_sum(dw3 * dx1 * (float)(dot16_ss(qA3, xA1) + dot16_ss(qB3, xB1)));
        if (lane == 0u) {{ s_red[(0u*{T}u+tk+1u)*10u+wave]=w01; s_red[(1u*{T}u+tk+1u)*10u+wave]=w11; s_red[(2u*{T}u+tk+1u)*10u+wave]=w21; s_red[(3u*{T}u+tk+1u)*10u+wave]=w31; }}
      }}
    }}"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
DEV float bperm_f32_hc(float v, u32 src_lane) {{
  union {{ float f; u32 u; }} cvt; cvt.f = v;
  cvt.u = (u32)__builtin_amdgcn_ds_bpermute((int)(src_lane << 2), (int)cvt.u);
  return cvt.f;
}}

KERNEL({name}, 320)(
    {param_list}) {{
  __attribute__((shared, aligned(16))) float s_rs[{T}][4];
  __attribute__((shared, aligned(16))) u32 s_union[{UNION_WORDS}];
  const u32 b = wg_id(), t_id = tid(), lane = lane_id(), wave = t_id >> 5;
  u8* xq = (u8*)(scratch + {OFF_XQ}u);
  float* down = scratch + {OFF_DOWN}u;
  float* pss = scratch + {OFF_PSS}u;
  u32* bar_ptr = (u32*)(scratch + {OFF_BAR}u);
  u8* lo_q_g = (u8*)(scratch + {OFF_LOQ}u);
  float* lo_dx_g = scratch + {OFF_LODX}u;
  const u32 bslot = __atomic_load_n(bar_ptr + 6u, __ATOMIC_ACQUIRE) & 1u;

  float dw0=0, dw1=0, dw2=0, dw3=0;
  u32x4 qA0={{0,0,0,0}}, qB0={{0,0,0,0}}, qA1={{0,0,0,0}}, qB1={{0,0,0,0}};
  u32x4 qA2={{0,0,0,0}}, qB2={{0,0,0,0}}, qA3={{0,0,0,0}}, qB3={{0,0,0,0}};
  const u64 row_base = (u64)b * 4ull;

  if (b < 80u) {{
    float* s_bo = (float*)s_union;
    {{
      #pragma clang fp contract(off)
      const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
      const u32 set = tag & 1u, rank = (u32)mbox_vas[7];
      u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
      const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
      u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
      const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
      u32* gtt_err = (u32*)mbox_vas[4];
      u32x4 own_q = (u32x4){{0u, 0u, 0u, 0u}};
      const u64 gtt_idx = (u64)b * {4 * T}ull + t_id;
      if (t_id < {4 * T}u) {{
        const u32 tk = t_id >> 2, qi = t_id & 3u;
        const u64 bo_off = (u64)tk * {N_EMBD}ull + (u64)b * 32ull + (u64)qi * 8ull;
        const f32x4 lo = ld_f32x4(bo_in + bo_off), hi = ld_f32x4(bo_in + bo_off + 4ull);
        own_q = (u32x4){{pack_bf16x2(lo[0], lo[1]), pack_bf16x2(lo[2], lo[3]), pack_bf16x2(hi[0], hi[1]), pack_bf16x2(hi[2], hi[3])}};
        st_u32x4_volatile(my_data + gtt_idx, own_q);
      }}
      gtt_signal_block(my_flag, b, tag);
      {{
        const u8* bp0 = w_down + row_base * 10880ull + (u64)t_id * 34ull;
        const u8* bp1 = bp0 + 10880ull, *bp2 = bp1 + 10880ull, *bp3 = bp2 + 10880ull;
        dw0 = f16_to_f32(ld_u16(bp0)); qA0 = ld_u32x4(bp0 + 2u); qB0 = ld_u32x4(bp0 + 18u);
        dw1 = f16_to_f32(ld_u16(bp1)); qA1 = ld_u32x4(bp1 + 2u); qB1 = ld_u32x4(bp1 + 18u);
        dw2 = f16_to_f32(ld_u16(bp2)); qA2 = ld_u32x4(bp2 + 2u); qB2 = ld_u32x4(bp2 + 18u);
        dw3 = f16_to_f32(ld_u16(bp3)); qA3 = ld_u32x4(bp3 + 2u); qB3 = ld_u32x4(bp3 + 18u);
      }}
      #pragma unroll
      for (u32 c_i = 0u; c_i < 4u; ++c_i) {{
        const u8* wb = w_up + ((u64)c_i * {N_EMBD}ull + b * 32u) * 340ull;
        const u32x4 v0 = ld_u32x4(wb + (u64)t_id * 16ull), v1 = ld_u32x4(wb + (u64)(320u + t_id) * 16ull);
        u8* dst = (u8*)s_union + {SW_OFF_B}u + c_i * 10880u;
        __builtin_memcpy(dst + t_id * 16u, &v0, 16);
        __builtin_memcpy(dst + (320u + t_id) * 16u, &v1, 16);
        if (t_id < 40u) {{ const u32x4 v2 = ld_u32x4(wb + (u64)(640u + t_id) * 16ull); __builtin_memcpy(dst + (640u + t_id) * 16u, &v2, 16); }}
      }}
      gtt_wait_block(peer_flag, b, tag, gtt_err);
      if (t_id < {4 * T}u) {{
        const u32x4 peer_q = ld_u32x4_volatile(peer_data + gtt_idx);
        const u32 tk = t_id >> 2, qi = t_id & 3u;
        auto add2 = [&](u32 oq, u32 pq) -> f32x2 {{
          const float ol = bf16_to_f32(oq), oh = bf16_to_f32(oq >> 16), pl = bf16_to_f32(pq), ph = bf16_to_f32(pq >> 16);
          return (rank == 0u) ? (f32x2){{ol + pl, oh + ph}} : (f32x2){{pl + ol, ph + oh}};
        }};
        const f32x2 s0 = add2(own_q.x, peer_q.x), s1 = add2(own_q.y, peer_q.y), s2 = add2(own_q.z, peer_q.z), s3 = add2(own_q.w, peer_q.w);
        float* sb = s_bo + tk * 32u + qi * 8u;
        sb[0]=s0[0]; sb[1]=s0[1]; sb[2]=s1[0]; sb[3]=s1[1]; sb[4]=s2[0]; sb[5]=s2[1]; sb[6]=s3[0]; sb[7]=s3[1];
      }}
      BAR();
    }}
    const u32 col = b * 32u + lane;
    #pragma clang loop unroll(disable)
    for (u32 b_idx = wave; b_idx < {T * 4}u; b_idx += 10u) {{
      const u32 tk = b_idx >> 2, cc = b_idx & 3u;
      const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col;
      float rv = bf16_to_f32(ld_u16((const u8*)(R + r_off)));
      const float gate = 2.0f * fast_sigmoid(inj_prev[(u64)tk * 4ull + cc] * 0.25f);
      rv += s_bo[tk * 32u + lane] * gate;
      const u16 bf = f32_to_bf16_bits(rv);
      R[r_off] = bf;
      rv = bf16_to_f32(bf);
      const float ws = wave_sum(rv * rv);
      if (lane == 0u) pss[(u64)b_idx * 80ull + b] = ws;
      const float wn = w_norm[(u64)cc * {N_EMBD}ull + col];
      q8_1_store_lane_u32(rv * wn, xq + ((u64)tk * 320ull + cc * 80ull + b) * 36ull, lane);
    }}
  }}

  device_grid_sync_fast(bar_ptr + bslot, err_dev, {N_WGs}u);
  if (b == 0u && t_id == 0u) __atomic_store_n(bar_ptr + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);

  for (u32 idx = wave; idx < {T * 4}u; idx += 10u) {{
    const u32 tk = idx >> 2, cc = idx & 3u;
    const float* p = pss + (u64)idx * 80ull;
    float v = wave_sum(p[lane] + p[lane + 32u] + ((lane < 16u) ? p[lane + 64u] : 0.0f));
    if (lane == 0u) s_rs[tk][cc] = fast_rsqrtf(v * (1.0f / (float){N_EMBD}) + {eps}f);
  }}
  BAR();

  {{
    float* s_red = (float*)s_union;
{inj_block}
    const u32 cc_b = t_id / 80u;
{stage_b_loop}
    BAR();
    if (t_id < {4 * T}u) {{
      const u32 rw = t_id / {T}u, tk = t_id % {T}u;
      const float* rp = s_red + t_id * 10u;
      down[(u64)tk * 320ull + row_base + rw] = fast_silu((rp[0]+rp[1]+rp[2]+rp[3]+rp[4]+rp[5]+rp[6]+rp[7]+rp[8]+rp[9]) * 0.25f);
    }}
  }}
  device_grid_sync_fast(bar_ptr + 2u + bslot, err_dev, 80u);
  if (b == 0u && t_id == 0u) __atomic_store_n(bar_ptr + 2u + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);

  {{
    u8* s_lo_q = (u8*)s_union;
    float* s_dx = (float*)((u8*)s_union + {DX_OFF_B}u);
    u32* s_w_all = (u32*)((u8*)s_union + {SW_OFF_B}u);
    float* s_ms4 = (float*)((u8*)s_union + {MS4_OFF_B}u);

    if (wave < {BLKS_PER_WG}u) {{
      const u32 blk_t = b * {BLKS_PER_WG}u + wave;
      if (blk_t < {T * 10}u) {{
        const u32 tk = blk_t / 10u, bk = blk_t % 10u;
        const float xi = down[(u64)blk_t * 32ull + lane];
        const float amax = wave_max(__builtin_fabsf(xi));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        const u32 qbyte = (u32)(u8)((i8)(i32)fast_rintf(xi * inv_d));
        const u32 b1 = shfl_xor_c_u32<1u>(qbyte), b2 = shfl_xor_c_u32<2u>(qbyte), b3 = shfl_xor_c_u32<3u>(qbyte);
        if (lane == 0u) lo_dx_g[bk * 16u + tk] = d;
        if ((lane & 3u) == 0u) *(u32*)(lo_q_g + tk * 336u + bk * 32u + lane) = qbyte | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }}
    }}
    if (b == 0u && t_id < 160u && ((t_id & 15u) >= {T}u)) lo_dx_g[t_id] = 0.0f;
    device_grid_sync_fast(bar_ptr + 4u + bslot, err_dev, 80u);
    if (b == 0u && t_id == 0u) {{
      __atomic_store_n(bar_ptr + 4u + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
      dev_fence_release();
      __atomic_store_n(bar_ptr + 6u, bslot ^ 1u, __ATOMIC_RELEASE);
    }}
    for (u32 qi = t_id; qi < {TOTAL_COPY_Q}u; qi += 320u) {{
      const u32x4 v = ld_u32x4(lo_q_g + (u64)qi * 16ull);
      __builtin_memcpy((u8*)s_union + qi * 16u, &v, 16);
    }}
    BAR();

    if (wave < 8u) {{
      const u32 cc = wave >> 1, wr = wave & 1u, l16 = lane & 15u, h = lane >> 4;
      const u32* sw_row = s_w_all + cc * 2720u + (wr * 16u + l16) * 85u;
      f32x4 up0 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}}, up1 = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};
      #pragma clang loop unroll(disable)
      for (u32 wk = 0u; wk < 5u; ++wk) {{
        const u32 off0 = wk * 17u, off1 = off0 + 8u;
        {{
          const u32 w0 = sw_row[off0], w1 = sw_row[off0+1u], w2 = sw_row[off0+2u], w3 = sw_row[off0+3u], w4 = sw_row[off0+4u];
          const u32 w5 = sw_row[off0+5u], w6 = sw_row[off0+6u], w7 = sw_row[off0+7u], w8 = sw_row[off0+8u];
          const float dw_l16 = f16_to_f32(w0 & 0xffffu);
          const i32x4 a0v = (i32x4){{(int)((w0>>16)|(w1<<16)), (int)((w1>>16)|(w2<<16)), (int)((w2>>16)|(w3<<16)), (int)((w3>>16)|(w4<<16))}};
          const i32x4 a1v = (i32x4){{(int)((w4>>16)|(w5<<16)), (int)((w5>>16)|(w6<<16)), (int)((w6>>16)|(w7<<16)), (int)((w7>>16)|(w8<<16))}};
          i32x4 b0v = (i32x4){{0,0,0,0}}, b1v = (i32x4){{0,0,0,0}};
          if (l16 < {T}u) {{
            __builtin_memcpy(&b0v, s_lo_q + l16 * 336u + (wk * 2u) * 32u, 16);
            __builtin_memcpy(&b1v, s_lo_q + l16 * 336u + (wk * 2u) * 32u + 16u, 16);
          }}
          const float dx = s_dx[(wk * 2u) * 16u + l16];
          i32x8 ci = wmma_i8_i32(a0v, b0v, (i32x8){{0,0,0,0,0,0,0,0}});
          ci = wmma_i8_i32(a1v, b1v, ci);
          #pragma unroll
          for (int i = 0; i < 4; ++i) {{
            up0[i] += (float)ci[i]     * (bperm_f32_hc(dw_l16, (u32)(2 * i) + h) * dx);
            up1[i] += (float)ci[i + 4] * (bperm_f32_hc(dw_l16, (u32)(2 * (i + 4)) + h) * dx);
          }}
        }}
        {{
          const u32 w0 = sw_row[off1], w1 = sw_row[off1+1u], w2 = sw_row[off1+2u], w3 = sw_row[off1+3u], w4 = sw_row[off1+4u];
          const u32 w5 = sw_row[off1+5u], w6 = sw_row[off1+6u], w7 = sw_row[off1+7u], w8 = sw_row[off1+8u];
          const float dw_l16 = f16_to_f32(w0 >> 16);
          const i32x4 a0v = (i32x4){{(int)w1, (int)w2, (int)w3, (int)w4}}, a1v = (i32x4){{(int)w5, (int)w6, (int)w7, (int)w8}};
          i32x4 b0v = (i32x4){{0,0,0,0}}, b1v = (i32x4){{0,0,0,0}};
          if (l16 < {T}u) {{
            __builtin_memcpy(&b0v, s_lo_q + l16 * 336u + (wk * 2u + 1u) * 32u, 16);
            __builtin_memcpy(&b1v, s_lo_q + l16 * 336u + (wk * 2u + 1u) * 32u + 16u, 16);
          }}
          const float dx = s_dx[(wk * 2u + 1u) * 16u + l16];
          i32x8 ci = wmma_i8_i32(a0v, b0v, (i32x8){{0,0,0,0,0,0,0,0}});
          ci = wmma_i8_i32(a1v, b1v, ci);
          #pragma unroll
          for (int i = 0; i < 4; ++i) {{
            up0[i] += (float)ci[i]     * (bperm_f32_hc(dw_l16, (u32)(2 * i) + h) * dx);
            up1[i] += (float)ci[i + 4] * (bperm_f32_hc(dw_l16, (u32)(2 * (i + 4)) + h) * dx);
          }}
        }}
      }}
      if (l16 < {T}u) {{
        float* dst = s_ms4 + cc * {MS4_CC_F}u + l16 * {MS4_STRIDE}u + wr * 16u;
        const float rsk = s_rs[l16][cc];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
          const u32 r0 = 2u * (u32)i + h, r1 = 2u * ((u32)i + 4u) + h;
          const u32 c0 = b * 32u + wr * 16u + r0, c1 = b * 32u + wr * 16u + r1;
          const float rv0 = bf16_to_f32(ld_u16((const u8*)(R + (u64)l16 * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + c0)));
          const float rv1 = bf16_to_f32(ld_u16((const u8*)(R + (u64)l16 * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + c1)));
          dst[r0] = rv0 * rsk * w_norm[(u64)cc * {N_EMBD}ull + c0] * fast_sigmoid(up0[i]);
          dst[r1] = rv1 * rsk * w_norm[(u64)cc * {N_EMBD}ull + c1] * fast_sigmoid(up1[i]);
        }}
      }}
    }}
    BAR();
    const u32 dc = b * 32u + lane;
    for (u32 tk = wave; tk < {T}u; tk += 10u) {{
      const float* sp = s_ms4 + tk * {MS4_STRIDE}u + lane;
      const float mv = (sp[0] + sp[{MS4_CC_F}] + sp[{2*MS4_CC_F}] + sp[{3*MS4_CC_F}]) * 0.25f;
      mixed[(u64)tk * {N_EMBD}ull + dc] = mv;
      {"q8_1_store_lane_u32(mv, q8_out + ((u64)tk * " + str(N_EMBD // 32) + "ull + b) * 36ull, lane);" if emit_q8 else ""}
    }}
  }}
}}
"""


def hc_fused_decode_fast_src(
  T: int,
  *,
  do_allreduce: bool = True,
  do_write: bool = True,
  has_inj: bool = True,
  r_bf16: bool = True,
  inj_bf16: bool = False,
  emit_q8: bool = True,
  call_id: int = 0,
  eps: float = 1e-6,
  name: str = "hc_fused_decode_fast",
) -> str:
  """1-kernel 80/84/88-WG x 320-thread HC Write + GTT AR + HC Read + Q8_1."""
  assert 1 <= T <= 16
  if do_allreduce and do_write and r_bf16 and not inj_bf16:
    if T == 1:
      return _hc_fused_decode_t1_ov4_src(has_inj=has_inj, emit_q8=emit_q8, call_id=call_id, eps=eps, name=name)
    return _hc_fused_decode_midar_bar3_src(T, has_inj=has_inj, emit_q8=emit_q8, call_id=call_id, eps=eps, name=name)
  DOWN_ROW_BYTES = (HC_DIM // 32) * Q8_0_BLOCK_BYTES  # 10880
  UP_ROW_BYTES = (HC_LR // 32) * Q8_0_BLOCK_BYTES      # 340
  INJ_ROW_BYTES = (HC_DIM * 2) if inj_bf16 else DOWN_ROW_BYTES
  N_WGs = (80 + HC) if has_inj else 80
  R_TYPE = "u16" if r_bf16 else "float"

  OFF_XQ = 0
  OFF_DOWN = T * (HC_DIM // 32) * 9
  OFF_PSS = OFF_DOWN + T * HC_LR
  OFF_BAR = OFF_PSS + T * HC * 80

  params = [
    f"{R_TYPE}* __restrict__ R",
    "float* __restrict__ mixed",
    "float* __restrict__ scratch",
    "const float* __restrict__ w_norm",
    "const u8* __restrict__ w_down",
    "const u8* __restrict__ w_up",
  ]
  if has_inj:
    params.append("float* __restrict__ inj_out")
    params.append("const u8* __restrict__ w_inj")
  if emit_q8:
    params.append("u8* __restrict__ q8_out")
  if do_write:
    params.append("const float* __restrict__ bo_in")
    params.append("const float* __restrict__ inj_prev")
  if do_allreduce:
    params.append("const u64* __restrict__ mbox_vas")
    params.append("const u32* __restrict__ tag_buf")
  params.append("u32* __restrict__ err_dev")
  param_list = ",\n    ".join(params)

  T_CHUNK = T if T <= 8 else 8
  RED_ROWS = (4 * T) if T <= 8 else (2 * T)
  N_AR = 16

  # Union LDS outside s_rs: max(Stage A+B, Stage C)
  LDS_AB_WORDS = max(T * 160, RED_ROWS * 10)
  LDS_LO_BYTES = T * 10 * 48
  LDS_W_BYTES = 32 * UP_ROW_BYTES  # 10880
  LDS_UP_BYTES = (4 * 10 * 32 * 4) if T == 1 else (T_CHUNK * 10 * 32 * 4)
  LDS_MS_BYTES = (4 * 32 * 4) if T == 1 else (T * 32 * 4)
  LDS_C_WORDS = (LDS_LO_BYTES + LDS_W_BYTES + LDS_UP_BYTES + LDS_MS_BYTES + 15) // 4
  UNION_WORDS = max(LDS_AB_WORDS, LDS_C_WORDS)

  if do_allreduce and do_write:
    bo_prep = rf"""
      {{
        #pragma clang fp contract(off)
        const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
        const u32 set = tag & 1u;
        const u32 rank = (u32)mbox_vas[7];
        u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
        const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
        u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
        const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
        u32* gtt_err = (u32*)mbox_vas[4];
        u32x4 own_q = (u32x4){{0u, 0u, 0u, 0u}};
        const u64 gtt_idx = (u64)b * {20 * T}ull + t_id;
        if (t_id < {20 * T}u) {{
          const u32 tk = t_id / 20u;
          const u32 qi = t_id % 20u;
          const u64 bo_off = (u64)tk * {N_EMBD}ull + (u64)b * 160ull + (u64)qi * 8ull;
          const f32x4 lo = ld_f32x4(bo_in + bo_off);
          const f32x4 hi = ld_f32x4(bo_in + bo_off + 4ull);
          own_q = (u32x4){{
            pack_bf16x2(lo[0], lo[1]), pack_bf16x2(lo[2], lo[3]),
            pack_bf16x2(hi[0], hi[1]), pack_bf16x2(hi[2], hi[3]),
          }};
          st_u32x4_volatile(my_data + gtt_idx, own_q);
        }}
        gtt_signal_block(my_flag, b, tag);
        gtt_wait_block(peer_flag, b, tag, gtt_err);
        if (t_id < {20 * T}u) {{
          const u32x4 peer_q = ld_u32x4_volatile(peer_data + gtt_idx);
          const u32 tk = t_id / 20u;
          const u32 qi = t_id % 20u;
          auto add2 = [&](u32 oq, u32 pq) -> f32x2 {{
            const float ol = bf16_to_f32(oq), oh = bf16_to_f32(oq >> 16);
            const float pl = bf16_to_f32(pq), ph = bf16_to_f32(pq >> 16);
            return (rank == 0u) ? (f32x2){{ol + pl, oh + ph}} : (f32x2){{pl + ol, ph + oh}};
          }};
          const f32x2 s0 = add2(own_q.x, peer_q.x), s1 = add2(own_q.y, peer_q.y);
          const f32x2 s2 = add2(own_q.z, peer_q.z), s3 = add2(own_q.w, peer_q.w);
          float* sb = s_bo + tk * 160u + qi * 8u;
          sb[0] = s0[0]; sb[1] = s0[1]; sb[2] = s1[0]; sb[3] = s1[1];
          sb[4] = s2[0]; sb[5] = s2[1]; sb[6] = s3[0]; sb[7] = s3[1];
        }}
        BAR();
      }}"""
  elif do_write:
    bo_prep = rf"""
      for (u32 i = t_id; i < {T * 40}u; i += 320u) {{
        const u32 tk = i / 40u;
        const u32 f4i = i % 40u;
        const f32x4 bv = ld_f32x4(bo_in + (u64)tk * {N_EMBD}ull + (u64)b * 160ull + (u64)f4i * 4ull);
        float* sb = s_bo + tk * 160u + f4i * 4u;
        sb[0] = bv[0]; sb[1] = bv[1]; sb[2] = bv[2]; sb[3] = bv[3];
      }}
      BAR();"""
  else:
    bo_prep = ""

  if r_bf16:
    stage_a_r = (
      rf"""
          const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col;
          float rv = bf16_to_f32(ld_u16((const u8*)(R + r_off)));
          const float gate = 2.0f * fast_sigmoid(inj_prev[(u64)tk * 4ull + cc] * 0.25f);
          rv += s_bo[tk * 160u + lb * 32u + lane] * gate;
          const u16 bf = f32_to_bf16_bits(rv);
          R[r_off] = bf;
          rv = bf16_to_f32(bf);"""
      if do_write else
      rf"""
          const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col;
          const float rv = bf16_to_f32(ld_u16((const u8*)(R + r_off)));"""
    )
    LOAD_R_C = "bf16_to_f32(ld_u16((const u8*)(R + r_idx)))"
  else:
    stage_a_r = (
      rf"""
          const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col;
          float rv = R[r_off] + s_bo[tk * 160u + lb * 32u + lane] * (2.0f * fast_sigmoid(inj_prev[(u64)tk * 4ull + cc] * 0.25f));
          R[r_off] = rv;"""
      if do_write else
      rf"""
          const u64 r_off = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + col;
          const float rv = R[r_off];"""
    )
    LOAD_R_C = "R[r_idx]"

  if has_inj and inj_bf16:
    inj_stage_b = rf"""
    const u8* wrow = w_inj + (u64)(b - 80u) * {INJ_ROW_BYTES}ull + (u64)t_id * 64ull;
    u32x4 ww[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) ww[q] = ld_u32x4(wrow + q * 16u);
    const u32 cc_b = t_id / 80u;
    float acc[{T}];
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) acc[tk] = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const u8* xp = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const float dx = f16_to_f32(ld_u16(xp)) * s_rs[tk][cc_b];
      float p = 0.0f;
      #pragma unroll
      for (int q = 0; q < 4; ++q) {{
        const u32 qa = ld_u32(xp + 4u + q * 8u);
        const u32 qb = ld_u32(xp + 8u + q * 8u);
        auto d2 = [&](u32 w_u32, u32 q_u32, int sft) -> float {{
          const float xa = (float)(i8)((q_u32 >> sft) & 0xffu) * dx;
          const float xb = (float)(i8)((q_u32 >> (sft + 8)) & 0xffu) * dx;
          return bf16_to_f32(w_u32) * xa + bf16_to_f32(w_u32 >> 16) * xb;
        }};
        p += d2(ww[q].x, qa, 0) + d2(ww[q].y, qa, 16) + d2(ww[q].z, qb, 0) + d2(ww[q].w, qb, 16);
      }}
      acc[tk] = p;
    }}
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const float ws = wave_sum(acc[tk]);
      if (lane == 0u) s_red[tk * 10u + wave] = ws;
    }}
    BAR();
    if (t_id < {T}u) {{
      const u32 tk = t_id;
      const float* rp = s_red + tk * 10u;
      inj_out[(u64)tk * 4ull + (b - 80u)] =
        rp[0] + rp[1] + rp[2] + rp[3] + rp[4] + rp[5] + rp[6] + rp[7] + rp[8] + rp[9];
    }}"""
  elif has_inj:
    inj_stage_b = rf"""
    const u8* bp = w_inj + (u64)(b - 80u) * {DOWN_ROW_BYTES}ull + (u64)t_id * 34ull;
    const float dw = f16_to_f32(ld_u16(bp));
    const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
    const u32 cc_b = t_id / 80u;
    float acc[{T}];
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) acc[tk] = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const u8* xp = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const float dx = f16_to_f32(ld_u16(xp)) * s_rs[tk][cc_b];
      const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
      acc[tk] = dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
    }}
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const float ws = wave_sum(acc[tk]);
      if (lane == 0u) s_red[tk * 10u + wave] = ws;
    }}
    BAR();
    if (t_id < {T}u) {{
      const u32 tk = t_id;
      const float* rp = s_red + tk * 10u;
      inj_out[(u64)tk * 4ull + (b - 80u)] =
        rp[0] + rp[1] + rp[2] + rp[3] + rp[4] + rp[5] + rp[6] + rp[7] + rp[8] + rp[9];
    }}"""
  else:
    inj_stage_b = ""

  if T == 1:
    down_stage_b = rf"""
    const u64 row_base = (u64)b * 4ull;
    const u32 cc_b = t_id / 80u;
    const u8* xp = xq + (u64)t_id * 36ull;
    const float dx = f16_to_f32(ld_u16(xp)) * s_rs[0][cc_b];
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    const u8* bp0 = w_down + row_base * {DOWN_ROW_BYTES}ull + (u64)t_id * 34ull;
    const u8* bp1 = bp0 + {DOWN_ROW_BYTES}ull;
    const u8* bp2 = bp1 + {DOWN_ROW_BYTES}ull;
    const u8* bp3 = bp2 + {DOWN_ROW_BYTES}ull;
    const float dw0 = f16_to_f32(ld_u16(bp0)); const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
    const float dw1 = f16_to_f32(ld_u16(bp1)); const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
    const float dw2 = f16_to_f32(ld_u16(bp2)); const u32x4 qA2 = ld_u32x4(bp2 + 2u), qB2 = ld_u32x4(bp2 + 18u);
    const float dw3 = f16_to_f32(ld_u16(bp3)); const u32x4 qA3 = ld_u32x4(bp3 + 2u), qB3 = ld_u32x4(bp3 + 18u);
    const float acc0 = dw0 * dx * (float)(dot16_ss(qA0, xA) + dot16_ss(qB0, xB));
    const float acc1 = dw1 * dx * (float)(dot16_ss(qA1, xA) + dot16_ss(qB1, xB));
    const float acc2 = dw2 * dx * (float)(dot16_ss(qA2, xA) + dot16_ss(qB2, xB));
    const float acc3 = dw3 * dx * (float)(dot16_ss(qA3, xA) + dot16_ss(qB3, xB));
    const float ws0 = wave_sum(acc0), ws1 = wave_sum(acc1), ws2 = wave_sum(acc2), ws3 = wave_sum(acc3);
    if (lane == 0u) {{
      s_red[0u * 10u + wave] = ws0;
      s_red[1u * 10u + wave] = ws1;
      s_red[2u * 10u + wave] = ws2;
      s_red[3u * 10u + wave] = ws3;
    }}
    BAR();
    if (t_id < 4u) {{
      const float* rp = s_red + t_id * 10u;
      const float sum = rp[0] + rp[1] + rp[2] + rp[3] + rp[4] + rp[5] + rp[6] + rp[7] + rp[8] + rp[9];
      down[row_base + t_id] = fast_silu(sum * 0.25f);
    }}"""
  elif T == 8:
    down_stage_b = rf"""
    const u64 row_base = (u64)b * 4ull;
    const u32 cc_b = t_id / 80u;
    const u8* bp0 = w_down + row_base * {DOWN_ROW_BYTES}ull + (u64)t_id * 34ull;
    const u8* bp1 = bp0 + {DOWN_ROW_BYTES}ull;
    const u8* bp2 = bp1 + {DOWN_ROW_BYTES}ull;
    const u8* bp3 = bp2 + {DOWN_ROW_BYTES}ull;
    const float dw0 = f16_to_f32(ld_u16(bp0)); const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
    const float dw1 = f16_to_f32(ld_u16(bp1)); const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
    const float dw2 = f16_to_f32(ld_u16(bp2)); const u32x4 qA2 = ld_u32x4(bp2 + 2u), qB2 = ld_u32x4(bp2 + 18u);
    const float dw3 = f16_to_f32(ld_u16(bp3)); const u32x4 qA3 = ld_u32x4(bp3 + 2u), qB3 = ld_u32x4(bp3 + 18u);
    float a0[8], a1[8], a2[8], a3[8];
    #pragma unroll
    for (int tk = 0; tk < 8; ++tk) {{ a0[tk] = 0.0f; a1[tk] = 0.0f; a2[tk] = 0.0f; a3[tk] = 0.0f; }}
    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < 8u; tk += 2u) {{
      const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
      const u8* xp1 = xp0 + 320ull * 36ull;
      const float dx0 = f16_to_f32(ld_u16(xp0)) * s_rs[tk][cc_b];
      const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
      const float dx1 = f16_to_f32(ld_u16(xp1)) * s_rs[tk + 1u][cc_b];
      const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
      a0[tk] = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
      a1[tk] = dw1 * dx0 * (float)(dot16_ss(qA1, xA0) + dot16_ss(qB1, xB0));
      a2[tk] = dw2 * dx0 * (float)(dot16_ss(qA2, xA0) + dot16_ss(qB2, xB0));
      a3[tk] = dw3 * dx0 * (float)(dot16_ss(qA3, xA0) + dot16_ss(qB3, xB0));
      a0[tk + 1u] = dw0 * dx1 * (float)(dot16_ss(qA0, xA1) + dot16_ss(qB0, xB1));
      a1[tk + 1u] = dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
      a2[tk + 1u] = dw2 * dx1 * (float)(dot16_ss(qA2, xA1) + dot16_ss(qB2, xB1));
      a3[tk + 1u] = dw3 * dx1 * (float)(dot16_ss(qA3, xA1) + dot16_ss(qB3, xB1));
    }}
    for (u32 tk = 0u; tk < 8u; ++tk) {{
      const float ws0 = wave_sum(a0[tk]), ws1 = wave_sum(a1[tk]);
      const float ws2 = wave_sum(a2[tk]), ws3 = wave_sum(a3[tk]);
      if (lane == 0u) {{
        s_red[(0u * 8u + tk) * 10u + wave] = ws0;
        s_red[(1u * 8u + tk) * 10u + wave] = ws1;
        s_red[(2u * 8u + tk) * 10u + wave] = ws2;
        s_red[(3u * 8u + tk) * 10u + wave] = ws3;
      }}
    }}
    BAR();
    if (t_id < 32u) {{
      const u32 rw = t_id >> 3;
      const u32 tk = t_id & 7u;
      const float* rp = s_red + t_id * 10u;
      const float sum = rp[0] + rp[1] + rp[2] + rp[3] + rp[4] + rp[5] + rp[6] + rp[7] + rp[8] + rp[9];
      down[(u64)tk * {HC_LR}ull + row_base + rw] = fast_silu(sum * 0.25f);
    }}"""
  else:
    down_stage_b = rf"""
    const u64 row_base = (u64)b * 4ull;
    const u32 cc_b = t_id / 80u;
    #pragma clang loop unroll(disable)
    for (u32 rb = 0u; rb < 4u; rb += 2u) {{
      float a0[{T}], a1[{T}];
      #pragma unroll
      for (int tk = 0; tk < {T}; ++tk) {{ a0[tk] = 0.0f; a1[tk] = 0.0f; }}
      const u8* bp0 = w_down + (row_base + rb) * {DOWN_ROW_BYTES}ull + (u64)t_id * 34ull;
      const u8* bp1 = bp0 + {DOWN_ROW_BYTES}ull;
      const float dw0 = f16_to_f32(ld_u16(bp0));
      const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
      const float dw1 = f16_to_f32(ld_u16(bp1));
      const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
      #pragma clang loop unroll(disable)
      for (u32 tk = 0u; tk < {T}u; tk += 2u) {{
        const u8* xp0 = xq + ((u64)tk * 320ull + t_id) * 36ull;
        const float dx0 = f16_to_f32(ld_u16(xp0)) * s_rs[tk][cc_b];
        const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
        a0[tk] = dw0 * dx0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0));
        a1[tk] = dw1 * dx0 * (float)(dot16_ss(qA1, xA0) + dot16_ss(qB1, xB0));
        if (tk + 1u < {T}u) {{
          const u8* xp1 = xp0 + 320ull * 36ull;
          const float dx1 = f16_to_f32(ld_u16(xp1)) * s_rs[tk + 1u][cc_b];
          const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
          a0[tk + 1u] = dw0 * dx1 * (float)(dot16_ss(qA0, xA1) + dot16_ss(qB0, xB1));
          a1[tk + 1u] = dw1 * dx1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
        }}
      }}
      for (u32 tk = 0u; tk < {T}u; ++tk) {{
        const float ws0 = wave_sum(a0[tk]);
        const float ws1 = wave_sum(a1[tk]);
        if (lane == 0u) {{
          s_red[tk * 10u + wave] = ws0;
          s_red[({T}u + tk) * 10u + wave] = ws1;
        }}
      }}
      BAR();
      if (t_id < {2 * T}u) {{
        const u32 rw = t_id / {T}u;
        const u32 tk = t_id % {T}u;
        const float* rp = s_red + t_id * 10u;
        const float sum = rp[0] + rp[1] + rp[2] + rp[3] + rp[4] + rp[5] + rp[6] + rp[7] + rp[8] + rp[9];
        down[(u64)tk * {HC_LR}ull + row_base + rb + rw] = fast_silu(sum * 0.25f);
      }}
      if (rb < 2u) BAR();
    }}"""

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
DEV void hc_q8_1_store_pad48(float xi, u32* p32, u32 lane) {{
  const float amax = wave_max(__builtin_fabsf(xi));
  const float sum  = wave_sum(xi);
  const float d    = amax / 127.0f;
  const u32 qbyte  = (u32)(u8)((amax == 0.0f) ? (i8)0 : (i8)(i32)fast_rintf(xi / d));
  const u32 b1 = shfl_xor_c_u32<1u>(qbyte);
  const u32 b2 = shfl_xor_c_u32<2u>(qbyte);
  const u32 b3 = shfl_xor_c_u32<3u>(qbyte);
  if (lane == 0u) p32[0] = pack_f16x2(d, sum);
  if ((lane & 3u) == 0u) {{
    p32[4u + (lane >> 2)] = qbyte | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }}
}}

KERNEL({name}, 320)(
    {param_list}) {{
  __attribute__((shared, aligned(16))) float s_rs[{T}][4];
  __attribute__((shared, aligned(16))) u32 s_union[{UNION_WORDS}];

  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;

  u8* xq      = (u8*)(scratch + {OFF_XQ}u);
  float* down = scratch + {OFF_DOWN}u;
  float* pss  = scratch + {OFF_PSS}u;
  u32* bar_ptr = (u32*)(scratch + {OFF_BAR}u);
  const u32 bslot = __atomic_load_n(bar_ptr + 4u, __ATOMIC_ACQUIRE) & 1u;

  // ---------------- Stage A (b < 16): GTT AR + R' + pss + Q8_1 xq ----------------
  if (b < {N_AR}u) {{
    float* s_bo = (float*)s_union;
    {bo_prep}
    #pragma clang loop unroll(disable)
    for (u32 b_idx = wave; b_idx < {T * 20}u; b_idx += 10u) {{
      const u32 tk  = b_idx / 20u;
      const u32 rem = b_idx % 20u;
      const u32 cc  = rem / 5u;
      const u32 lb  = rem % 5u;
      const u32 col = b * 160u + lb * 32u + lane;
      {stage_a_r}
      const float ws = wave_sum(rv * rv);
      if (lane == 0u) pss[(u64)(tk * 4u + cc) * 80ull + b * 5u + lb] = ws;
      const float wn = w_norm[(u64)cc * {N_EMBD}ull + col];
      q8_1_store_lane_u32(rv * wn, xq + ((u64)tk * 320ull + cc * 80ull + b * 5u + lb) * 36ull, lane);
    }}
  }}

  // Barrier #1 across all WGs (84 or 80)
  device_grid_sync_fast(bar_ptr + bslot, err_dev, {N_WGs}u);
  if (b == 0u && t_id == 0u) {{
    __atomic_store_n(bar_ptr + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
  }}

  // Deterministically compute rs[tk][cc] across 80 wave-partials (identical rank0==rank1 -> bit-exact!)
  for (u32 idx = wave; idx < {T * 4}u; idx += 10u) {{
    const float* p = pss + (u64)idx * 80ull;
    float v = p[lane] + p[lane + 32u] + ((lane < 16u) ? p[lane + 64u] : 0.0f);
    v = wave_sum(v);
    if (lane == 0u) s_rs[idx >> 2][idx & 3u] = fast_rsqrtf(v * (1.0f / (float){N_EMBD}) + {eps}f);
  }}
  BAR();

  // ---------------- Stage B: w_down (80 WGs x 4 rows) & w_inj (4 WGs x 1 row) ----------------
  {{
    float* s_red = (float*)s_union;
    if ({1 if has_inj else 0} && b >= 80u) {{
      {inj_stage_b}
      return;
    }}
    {down_stage_b}
  }}

  // Barrier #2 across 80 WGs (wait for down_raw)
  device_grid_sync_fast(bar_ptr + 2u + bslot, err_dev, 80u);
  if (b == 0u && t_id == 0u) {{
    __atomic_store_n(bar_ptr + 2u + (bslot ^ 1u), 0u, __ATOMIC_RELAXED);
    dev_fence_release();
    __atomic_store_n(bar_ptr + 4u, bslot ^ 1u, __ATOMIC_RELEASE);
  }}

  // ---------------- Stage C (80 WGs x 320 threads = 10 waves): w_up + R'-norm + Q8_1 ----------------
  {{
    u8* s_lo = (u8*)s_union;
    u32* s_w = (u32*)(s_lo + {LDS_LO_BYTES}u);
    float* s_up = (float*)((u8*)s_w + {LDS_W_BYTES}u);
    float* s_ms = s_up + {4 * 10 * 32 if T == 1 else T_CHUNK * 10 * 32}u;

    for (u32 blk_t = wave; blk_t < {T * 10}u; blk_t += 10u) {{
      const float v = down[(u64)blk_t * 32ull + lane];
      hc_q8_1_store_pad48(v, (u32*)(s_lo + blk_t * 48u), lane);
    }}
    for (u32 tk = wave; tk < {T}u; tk += 10u) {{
      s_ms[tk * 32u + lane] = 0.0f;
    }}
    BAR();

    const u32 dc = b * 32u + lane;
    const u32* sw_row = s_w + lane * 85u;
    const u32 off_blk = (wave >> 1) * 17u + ((wave & 1u) ? 8u : 0u);
    const bool even_b = ((wave & 1u) == 0u);

    const u8* w_base0 = w_up + (u64)(b * 32u) * {UP_ROW_BYTES}ull;
    u32x4 nv0 = ld_u32x4(w_base0 + (u64)t_id * 16ull);
    u32x4 nv1 = ld_u32x4(w_base0 + (u64)(320u + t_id) * 16ull);
    u32x4 nv2 = (t_id < 40u) ? ld_u32x4(w_base0 + (u64)(640u + t_id) * 16ull) : (u32x4){{0u, 0u, 0u, 0u}};
    BAR();

    {rf'''
    #pragma clang loop unroll(disable)
    for (u32 cc = 0u; cc < 4u; ++cc) {{
      __builtin_memcpy((u8*)s_w + t_id * 16u, &nv0, 16);
      __builtin_memcpy((u8*)s_w + (320u + t_id) * 16u, &nv1, 16);
      if (t_id < 40u) __builtin_memcpy((u8*)s_w + (640u + t_id) * 16u, &nv2, 16);
      BAR();
      if (cc < 3u) {{
        const u8* w_nxt = w_up + ((u64)(cc + 1u) * {N_EMBD}ull + b * 32u) * {UP_ROW_BYTES}ull;
        nv0 = ld_u32x4(w_nxt + (u64)t_id * 16ull);
        nv1 = ld_u32x4(w_nxt + (u64)(320u + t_id) * 16ull);
        if (t_id < 40u) nv2 = ld_u32x4(w_nxt + (u64)(640u + t_id) * 16ull);
      }}
      const u32 w0 = sw_row[off_blk];
      const u32 w1 = sw_row[off_blk + 1u], w2 = sw_row[off_blk + 2u], w3 = sw_row[off_blk + 3u], w4 = sw_row[off_blk + 4u];
      const u32 w5 = sw_row[off_blk + 5u], w6 = sw_row[off_blk + 6u], w7 = sw_row[off_blk + 7u], w8 = sw_row[off_blk + 8u];
      const float dw = f16_to_f32(even_b ? (w0 & 0xffffu) : (w0 >> 16));
      const u32x4 qA = even_b
        ? (u32x4){{(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16), (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)}}
        : (u32x4){{w1, w2, w3, w4}};
      const u32x4 qB = even_b
        ? (u32x4){{(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16), (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)}}
        : (u32x4){{w5, w6, w7, w8}};
      const u8* xp = s_lo + wave * 48u;
      const float dx = f16_to_f32((u16)(*(const u32*)xp & 0xffffu));
      u32x4 xA, xB;
      __builtin_memcpy(&xA, xp + 16u, 16);
      __builtin_memcpy(&xB, xp + 32u, 16);
      s_up[(cc * 10u + wave) * 32u + lane] = dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
      BAR();
    }}
    if (wave < 4u) {{
      const u32 cc = wave;
      const float* up_p = s_up + cc * 320u + lane;
      const float up_v = up_p[0] + up_p[32] + up_p[64] + up_p[96] + up_p[128]
                       + up_p[160] + up_p[192] + up_p[224] + up_p[256] + up_p[288];
      const u64 r_idx = (u64)cc * {N_EMBD}ull + dc;
      const float rv = {LOAD_R_C};
      const float wn = w_norm[(u64)cc * {N_EMBD}ull + dc];
      const float xn = rv * s_rs[0][cc] * wn;
      s_ms[cc * 32u + lane] = xn * fast_sigmoid(up_v);
    }}
    BAR();
    if (wave == 0u) {{
      const float mv = (s_ms[0u * 32u + lane] + s_ms[1u * 32u + lane] + s_ms[2u * 32u + lane] + s_ms[3u * 32u + lane]) * 0.25f;
      mixed[dc] = mv;
      {"q8_1_store_lane_u32(mv, q8_out + (u64)b * 36ull, lane);" if emit_q8 else ""}
    }}''' if T == 1 else rf'''
    #pragma clang loop unroll(disable)
    for (u32 cc = 0u; cc < 4u; ++cc) {{
      __builtin_memcpy((u8*)s_w + t_id * 16u, &nv0, 16);
      __builtin_memcpy((u8*)s_w + (320u + t_id) * 16u, &nv1, 16);
      if (t_id < 40u) __builtin_memcpy((u8*)s_w + (640u + t_id) * 16u, &nv2, 16);
      BAR();
      if (cc < 3u) {{
        const u8* w_nxt = w_up + ((u64)(cc + 1u) * {N_EMBD}ull + b * 32u) * {UP_ROW_BYTES}ull;
        nv0 = ld_u32x4(w_nxt + (u64)t_id * 16ull);
        nv1 = ld_u32x4(w_nxt + (u64)(320u + t_id) * 16ull);
        if (t_id < 40u) nv2 = ld_u32x4(w_nxt + (u64)(640u + t_id) * 16ull);
      }}
      const u32 w0 = sw_row[off_blk];
      const u32 w1 = sw_row[off_blk + 1u], w2 = sw_row[off_blk + 2u], w3 = sw_row[off_blk + 3u], w4 = sw_row[off_blk + 4u];
      const u32 w5 = sw_row[off_blk + 5u], w6 = sw_row[off_blk + 6u], w7 = sw_row[off_blk + 7u], w8 = sw_row[off_blk + 8u];
      const float dw = f16_to_f32(even_b ? (w0 & 0xffffu) : (w0 >> 16));
      const u32x4 qA = even_b
        ? (u32x4){{(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16), (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)}}
        : (u32x4){{w1, w2, w3, w4}};
      const u32x4 qB = even_b
        ? (u32x4){{(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16), (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)}}
        : (u32x4){{w5, w6, w7, w8}};
      const float wn = w_norm[(u64)cc * {N_EMBD}ull + dc];

      #pragma clang loop unroll(disable)
      for (u32 t0 = 0u; t0 < {T}u; t0 += {T_CHUNK}u) {{
        #pragma clang loop unroll(disable)
        for (u32 k = 0u; k < {T_CHUNK}u; k += 2u) {{
          const u32 tk0 = t0 + k;
          const u32 tk1 = tk0 + 1u;
          if (tk0 < {T}u) {{
            const u8* xp0 = s_lo + (tk0 * 10u + wave) * 48u;
            const float dx0 = f16_to_f32((u16)(*(const u32*)xp0 & 0xffffu));
            u32x4 xA0, xB0;
            __builtin_memcpy(&xA0, xp0 + 16u, 16);
            __builtin_memcpy(&xB0, xp0 + 32u, 16);
            float dx1 = 0.0f;
            u32x4 xA1 = (u32x4){{0u, 0u, 0u, 0u}}, xB1 = (u32x4){{0u, 0u, 0u, 0u}};
            if (tk1 < {T}u) {{
              const u8* xp1 = s_lo + (tk1 * 10u + wave) * 48u;
              dx1 = f16_to_f32((u16)(*(const u32*)xp1 & 0xffffu));
              __builtin_memcpy(&xA1, xp1 + 16u, 16);
              __builtin_memcpy(&xB1, xp1 + 32u, 16);
            }}
            s_up[(k * 10u + wave) * 32u + lane] = dw * dx0 * (float)(dot16_ss(qA, xA0) + dot16_ss(qB, xB0));
            if (tk1 < {T}u) {{
              s_up[((k + 1u) * 10u + wave) * 32u + lane] = dw * dx1 * (float)(dot16_ss(qA, xA1) + dot16_ss(qB, xB1));
            }}
          }}
        }}
        BAR();
        if (wave < {T_CHUNK}u) {{
          const u32 tk = t0 + wave;
          if (tk < {T}u) {{
            const float* up_p = s_up + wave * 320u + lane;
            const float up_v = up_p[0] + up_p[32] + up_p[64] + up_p[96] + up_p[128]
                             + up_p[160] + up_p[192] + up_p[224] + up_p[256] + up_p[288];
            const u64 r_idx = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull + dc;
            const float rv = {LOAD_R_C};
            const float xn = rv * s_rs[tk][cc] * wn;
            s_ms[tk * 32u + lane] += xn * fast_sigmoid(up_v);
          }}
        }}
        BAR();
      }}
    }}

    for (u32 tk = wave; tk < {T}u; tk += 10u) {{
      const float mv = s_ms[tk * 32u + lane] * 0.25f;
      mixed[(u64)tk * {N_EMBD}ull + dc] = mv;
      {"q8_1_store_lane_u32(mv, q8_out + ((u64)tk * " + str(HC_BLOCKS) + "ull + b) * 36ull, lane);" if emit_q8 else ""}
    }}'''}
  }}
}}
"""


def hc_fused_decode(
  R: Tensor,
  w_norm: Tensor,
  w_down: Tensor,
  w_up: Tensor,
  scratch: Tensor,
  err_dev: Tensor,
  T: int,
  *,
  w_inj: Optional[Tensor] = None,
  bo_in: Optional[Tensor] = None,
  inj_prev: Optional[Tensor] = None,
  mbox_vas: Optional[Tensor] = None,
  tag_buf: Optional[Tensor] = None,
  r_bf16: bool = True,
  inj_bf16: bool = False,
  emit_q8: bool = True,
  call_id: int = 0,
  eps: float = 1e-6,
) -> Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
  """High-occupancy 1-kernel fused (GTT AllReduce + HC Write + HC Read + Q8_1 Quant) for T=1..16.

  Returns: (R_out, mixed[T, 2560], inj_out[T, 4] or None, q8_out[T, 80*36] or None).
  """
  dev, arch = R.device, get_device_arch(R.device)
  has_inj = w_inj is not None
  do_write = bo_in is not None
  do_ar = do_write and (mbox_vas is not None)
  if do_write and inj_prev is None:
    raise ValueError("inj_prev is required when bo_in is provided")
  if do_ar and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")

  flags = (
    f"_t{T}"
    + ("_ar" if do_ar else "")
    + ("_wr" if do_write else "")
    + ("_inj" if has_inj else "_noinj")
    + ("_injbf16" if (has_inj and inj_bf16) else "")
    + ("_bf16" if r_bf16 else "_f32")
    + ("_q8" if emit_q8 else "")
    + (f"_c{call_id}" if do_ar else "")
  )
  name = f"hc_fused_decode_fast{flags}"
  src = hc_fused_decode_fast_src(
    T,
    do_allreduce=do_ar,
    do_write=do_write,
    has_inj=has_inj,
    r_bf16=r_bf16,
    inj_bf16=inj_bf16,
    emit_q8=emit_q8,
    call_id=call_id,
    eps=eps,
    name=name,
  )

  mixed = Tensor.empty(T * N_EMBD, dtype=dtypes.float32, device=dev)
  args: List[Tensor] = [mixed, scratch.reshape(-1), w_norm.reshape(-1), w_down.reshape(-1), w_up.reshape(-1)]
  inj_idx: Optional[int] = None
  if has_inj:
    inj_out = Tensor.empty(T * HC, dtype=dtypes.float32, device=dev)
    inj_idx = len(args) + 1
    args.append(inj_out)
    args.append(w_inj.reshape(-1))
  q8_idx: Optional[int] = None
  if emit_q8:
    q8_out = Tensor.empty(T * (N_EMBD // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    q8_idx = len(args) + 1
    args.append(q8_out)
  if do_write:
    args.append(bo_in.reshape(-1))
    args.append(inj_prev.reshape(-1))
  if do_ar:
    args.append(mbox_vas.reshape(-1))
    args.append(tag_buf.reshape(-1))
  args.append(err_dev.reshape(-1))

  if T == 1 and do_ar and do_write and r_bf16 and not inj_bf16:
    n_wgs = 88 if has_inj else 84
  else:
    n_wgs = (80 + HC) if has_inj else 80
  est = Estimates(
    ops=2 * T * HC_DIM * (HC_LR * 2 + (HC if has_inj else 0)) + T * HC_DIM * 8,
    mem=(HC_LR + HC_DIM + (HC if has_inj else 0)) * (HC_DIM // 32) * 34 + T * HC_DIM * (2 if r_bf16 else 4) * 3,
  )
  outs = R.reshape(-1).custom_kernel(*args, fxn=make_program_fxn(name, src, n_wgs, 320, est, arch))
  r_out = outs[0].reshape(T, HC, N_EMBD)
  mixed_out = outs[1].reshape(T, N_EMBD)
  inj_res = outs[inj_idx].reshape(T, HC) if inj_idx is not None else None
  q8_res = outs[q8_idx].reshape(T, (N_EMBD // 32) * Q8_1_BLOCK_BYTES) if q8_idx is not None else None
  return r_out, mixed_out, inj_res, q8_res


def hc_write_prefill(
  R: Tensor,
  bo: Tensor,
  inj_prev: Tensor,
  T: int,
  *,
  r_bf16: bool = True,
  r_out: Optional[Tensor] = None,
) -> Tensor:
  """Prefill HC residual stream update R_out[T, 4, 2560] = R[T, 4, 2560] + bo[T, 2560] * 2*sigmoid(inj_prev/4)."""
  dev, arch = R.device, get_device_arch(R.device)
  oop = r_out is not None
  name = f"hc_write_prefill_t{T}" + ("_bf16" if r_bf16 else "_f32") + ("_oop" if oop else "")
  src = hc_write_prefill_src(T, r_bf16=r_bf16, out_of_place=oop, name=name)
  est = Estimates(ops=T * HC_DIM * 4, mem=T * HC_DIM * (4 if r_bf16 else 8) + T * N_EMBD * 4)
  if oop:
    return r_out.reshape(-1).custom_kernel(
      R.reshape(-1), bo.reshape(-1), inj_prev.reshape(-1),
      fxn=make_program_fxn(name, src, T, 160, est, arch),
    )[0].reshape(T, HC, N_EMBD)
  return R.reshape(-1).custom_kernel(
    bo.reshape(-1), inj_prev.reshape(-1),
    fxn=make_program_fxn(name, src, T, 160, est, arch),
  )[0].reshape(T, HC, N_EMBD)


def hc_read_prefill(
  R: Tensor,
  w_norm: Tensor,
  w_down: Tensor,
  w_up: Tensor,
  T: int,
  *,
  w_inj: Optional[Tensor] = None,
  r_bf16: bool = True,
  emit_q8: bool = True,
  eps: float = 1e-6,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
  """Prefill HC Read (T=64..4096) using INT8 WMMA for w_down & fused w_up+gate+mean+Q8_1.

  Returns: (mixed[T, 2560], inj[T, 4] or None, q8_out[T, 80*36] or None).
  """
  dev, arch = R.device, get_device_arch(R.device)

  # Stage A: single-read RMSNorm -> BF16 xn[T, 10240] + Q8_1 xq[T, 320 * 36]
  name_a = f"hc_prefill_norm_q8_bf16out_t{T}" + ("_bf16" if r_bf16 else "_f32")
  src_a = hc_prefill_norm_q8_src(T, r_bf16=r_bf16, eps=eps, xn_bf16=True, name=name_a)
  xn = Tensor.empty(T * HC_DIM, dtype=dtypes.uint16, device=dev)
  xq = Tensor.empty(T * (HC_DIM // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  sa = xn.custom_kernel(
    xq, R.reshape(-1), w_norm.reshape(-1),
    fxn=make_program_fxn(name_a, src_a, T * HC, 160, Estimates(ops=T * HC_DIM * 6, mem=T * HC_DIM * 6), arch),
  )
  xn_t, xq_t = sa[0], sa[1]

  # Stage B: fused w_down INT8 WMMA + silu(/4) + Q8_1 quant (0 down_raw DRAM!)
  name_b = f"hc_prefill_down_silu_q8_t{T}"
  src_b = hc_prefill_down_silu_q8_src(T, name=name_b)
  lo_q8 = Tensor.empty(T * (HC_LR // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  n_wg_b = (HC_LR // 32) * ((T + 63) // 64)
  lo_q8 = lo_q8.custom_kernel(
    w_down.reshape(-1), xq_t,
    fxn=make_program_fxn(name_b, src_b, n_wg_b, 256, Estimates(ops=2 * T * HC_DIM * HC_LR, mem=T * HC_DIM * 2), arch),
  )[0]

  inj_out: Optional[Tensor] = None
  if w_inj is not None:
    name_inj = f"hc_prefill_inj_q8_t{T}"
    src_inj = hc_prefill_inj_q8_src(T, name=name_inj)
    inj_buf = Tensor.empty(T * HC, dtype=dtypes.float32, device=dev)
    inj_out = inj_buf.custom_kernel(
      w_inj.reshape(-1), xq_t,
      fxn=make_program_fxn(name_inj, src_inj, (T + 7) // 8, 256, Estimates(ops=2 * T * HC * HC_DIM, mem=T * HC_DIM * 2), arch),
    )[0].reshape(T, HC)

  # Stage C: fused w_up INT8 WMMA + mean_c(xn * sigmoid(up)) + optional Q8_1 quant (0 up_raw DRAM!)
  name_c = f"hc_prefill_up_gate_mean_t{T}" + ("_q8" if emit_q8 else "")
  src_c = hc_prefill_up_gate_mean_q8_src(T, emit_q8=emit_q8, xn_bf16=True, name=name_c)
  mixed = Tensor.empty(T * N_EMBD, dtype=dtypes.float32, device=dev)
  n_wg_c = (N_EMBD // 64) * ((T + 31) // 32)
  est_c = Estimates(ops=2 * T * HC_DIM * HC_LR + T * HC_DIM * 4, mem=T * HC_DIM * 4)
  if emit_q8:
    q8_out = Tensor.empty(T * (N_EMBD // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    sc = mixed.custom_kernel(
      q8_out, xn_t, w_up.reshape(-1), lo_q8,
      fxn=make_program_fxn(name_c, src_c, n_wg_c, 256, est_c, arch),
    )
    return sc[0].reshape(T, N_EMBD), inj_out, sc[1].reshape(T, (N_EMBD // 32) * Q8_1_BLOCK_BYTES)
  sc = mixed.custom_kernel(
    xn_t, w_up.reshape(-1), lo_q8,
    fxn=make_program_fxn(name_c, src_c, n_wg_c, 256, est_c, arch),
  )
  return sc[0].reshape(T, N_EMBD), inj_out, None


def output_hc_collapse(
  R: Tensor,
  head_norm: Tensor,
  head_down: Tensor,
  head_up: Tensor,
  T: int,
  *,
  scratch: Optional[Tensor] = None,
  err_dev: Optional[Tensor] = None,
  bo_in: Optional[Tensor] = None,
  inj_prev: Optional[Tensor] = None,
  mbox_vas: Optional[Tensor] = None,
  tag_buf: Optional[Tensor] = None,
  r_bf16: bool = True,
  emit_q8: bool = True,
  call_id: int = 95,
  eps: float = 1e-6,
  return_r: bool = False,
):
  """Final output HC collapse (has_inj=False) -> (mixed[T, 2560], q8_out) or (R_upd, mixed, q8_out) if return_r."""
  if T <= 16:
    if scratch is None or err_dev is None:
      raise ValueError("scratch and err_dev are required for decode output_hc_collapse (T <= 16)")
    R_upd, mixed, _, q8_out = hc_fused_decode(
      R, head_norm, head_down, head_up, scratch, err_dev, T,
      w_inj=None, bo_in=bo_in, inj_prev=inj_prev, mbox_vas=mbox_vas, tag_buf=tag_buf,
      r_bf16=r_bf16, emit_q8=emit_q8, call_id=call_id, eps=eps,
    )
    return (R_upd, mixed, q8_out) if return_r else (mixed, q8_out)
  R_upd = hc_write_prefill(R, bo_in, inj_prev, T, r_bf16=r_bf16) if (bo_in is not None and inj_prev is not None) else R
  mixed, _, q8_out = hc_read_prefill(
    R_upd, head_norm, head_down, head_up, T,
    w_inj=None, r_bf16=r_bf16, emit_q8=emit_q8, eps=eps,
  )
  return (R_upd, mixed, q8_out) if return_r else (mixed, q8_out)


def get_gtt_hc_verification_kernels() -> Dict[str, str]:
  """Return representative (kernel_name -> HIP source) pairs for offline gfx1100 verification."""
  return {
    "gtt_allreduce_bf16_t1": gtt_allreduce_bf16_src(1, N_EMBD, call_id=0, name="gtt_allreduce_bf16_t1"),
    "gtt_allreduce_bf16_t16": gtt_allreduce_bf16_src(16, N_EMBD, call_id=1, name="gtt_allreduce_bf16_t16"),
    "gtt_allreduce_q8_pack_t2048": gtt_allreduce_q8_pack_src(2048, N_EMBD, call_id=2, name="gtt_allreduce_q8_pack_t2048"),
    "gtt_allreduce_q8_unpack_t2048": gtt_allreduce_q8_unpack_add_src(2048, N_EMBD, call_id=2, name="gtt_allreduce_q8_unpack_t2048"),
    "hc_fused_decode_t1_ar_bf16": hc_fused_decode_src(1, do_allreduce=True, do_write=True, has_inj=True, r_bf16=True, emit_q8=True, name="hc_fused_decode_t1_ar_bf16"),
    "hc_fused_decode_t8_ar_bf16": hc_fused_decode_src(8, do_allreduce=True, do_write=True, has_inj=True, r_bf16=True, emit_q8=True, name="hc_fused_decode_t8_ar_bf16"),
    "hc_fused_decode_t16_f32": hc_fused_decode_src(16, do_allreduce=False, do_write=True, has_inj=True, r_bf16=False, emit_q8=True, name="hc_fused_decode_t16_f32"),
    "output_hc_collapse_t1_bf16": hc_fused_decode_src(1, do_allreduce=True, do_write=True, has_inj=False, r_bf16=True, emit_q8=True, name="output_hc_collapse_t1_bf16"),
    "hc_fused_decode_fast_t1_ar_bf16": hc_fused_decode_fast_src(1, do_allreduce=True, do_write=True, has_inj=True, r_bf16=True, emit_q8=True, name="hc_fused_decode_fast_t1_ar_bf16"),
    "hc_fused_decode_fast_t8_ar_bf16": hc_fused_decode_fast_src(8, do_allreduce=True, do_write=True, has_inj=True, r_bf16=True, emit_q8=True, name="hc_fused_decode_fast_t8_ar_bf16"),
    "hc_fused_decode_fast_t16_f32": hc_fused_decode_fast_src(16, do_allreduce=False, do_write=True, has_inj=True, r_bf16=False, emit_q8=True, name="hc_fused_decode_fast_t16_f32"),
    "hc_decode_down_t1_ar_bf16": hc_decode_down_src(1, do_allreduce=True, do_write=True, has_inj=True, r_bf16=True, name="hc_decode_down_t1_ar_bf16"),
    "hc_decode_down_t8_ar_bf16": hc_decode_down_src(8, do_allreduce=True, do_write=True, has_inj=True, r_bf16=True, name="hc_decode_down_t8_ar_bf16"),
    "hc_decode_down_t16_f32": hc_decode_down_src(16, do_allreduce=False, do_write=True, has_inj=True, r_bf16=False, name="hc_decode_down_t16_f32"),
    "hc_decode_up_t1_bf16_q8": hc_decode_up_src(1, r_bf16=True, emit_q8=True, name="hc_decode_up_t1_bf16_q8"),
    "hc_decode_up_t8_bf16_q8": hc_decode_up_src(8, r_bf16=True, emit_q8=True, name="hc_decode_up_t8_bf16_q8"),
    "hc_decode_up_t16_f32_q8": hc_decode_up_src(16, r_bf16=False, emit_q8=True, name="hc_decode_up_t16_f32_q8"),
    "hc_write_prefill_t2048_bf16": hc_write_prefill_src(2048, r_bf16=True, name="hc_write_prefill_t2048_bf16"),
    "hc_prefill_norm_q8_t2048_bf16": hc_prefill_norm_q8_src(2048, r_bf16=True, xn_bf16=True, name="hc_prefill_norm_q8_t2048_bf16"),
    "hc_prefill_silu_q8_t2048": hc_prefill_silu_q8_src(2048, name="hc_prefill_silu_q8_t2048"),
    "hc_prefill_down_silu_q8_t2048": hc_prefill_down_silu_q8_src(2048, name="hc_prefill_down_silu_q8_t2048"),
    "hc_prefill_inj_q8_t2048": hc_prefill_inj_q8_src(2048, name="hc_prefill_inj_q8_t2048"),
    "hc_prefill_gate_mean_t2048": hc_prefill_gate_mean_q8_src(2048, emit_q8=True, name="hc_prefill_gate_mean_t2048"),
    "hc_prefill_up_gate_mean_t2048": hc_prefill_up_gate_mean_q8_src(2048, emit_q8=True, xn_bf16=True, name="hc_prefill_up_gate_mean_t2048"),
  }

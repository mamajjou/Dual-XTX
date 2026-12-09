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

# 4.0 seconds at 100 MHz RDNA3 realtime clock (MSG_RTN_GET_REALTIME)
GTT_WATCHDOG_TICKS = 400_000_000

# 36-byte aligned Q8 GTT packet per 32 floats: [f32 scale (4B), i8 qs[32] (32B)]
GTT_Q8_BLOCK_BYTES = 36


# Shared device helper snippet for coherent GTT signal/wait and device-local grid barrier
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
    }}
    sys_fence_acquire();
  }}
  BAR();
}}

// Device-local GDDR6 grid barrier (atomic wrap modulo multiple of grid size g, zero host reset).
// ONLY touches device-local VRAM counter (32-bit CAS), NEVER PCIe GTT!
DEV void device_grid_sync(u32* bar_ptr, u32* err_ptr, u32 g) {{
  BAR();
  if (tid() == 0u) {{
    dev_fence_release();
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
    }}
    dev_fence_acquire();
  }}
  BAR();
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
  N_BLK = n_blocks if n_blocks is not None else max(4, min(80, (TOTAL_QUADS + 63) // 64))
  SEG = (TOTAL_QUADS + N_BLK - 1) // N_BLK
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
  }}
}}
"""


def gtt_allreduce_q8_pack_src(
  T: int,
  N: int = N_EMBD,
  *,
  call_id: int = 0,
  n_blocks: int = 160,
  name: str = "gtt_allreduce_q8_pack",
) -> str:
  """Prefill Q8 quantized GTT AllReduce stage 1: 128-bit u32x4 coalesced PCIe bursts (144 B / 128 elems)."""
  assert N % 128 == 0 and T >= 1 and n_blocks >= 1
  NG_ROW = N // 128  # 20 groups of 128 elements (4 blocks of 32) per 2560-dim row
  TOTAL_GRPS = T * NG_ROW
  SEG = (TOTAL_GRPS + n_blocks - 1) // n_blocks
  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 256)(
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf) {{
  // Each 128-element group = 4 blocks of 32 -> 9 x u32x4 (144 B = 36 B/32 elems, 100% 16B aligned!):
  //   pkt[0]    = 4 FP32 block scales (d0, d1, d2, d3)
  //   pkt[1..8] = 128 packed i8 quants (2 x u32x4 per 32-elem block)
  // 8 waves = 2 concurrent 128-elem groups staged in 288 B LDS -> 18 coalesced flat_store_b128 dlc bursts!
  __attribute__((shared)) u32 s_pkt[2][36];

  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 g_slot = wave >> 2;  // 0 or 1
  const u32 sub_w = wave & 3u;   // 0..3 within 128-elem group

  u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];

  const u32 g0 = b * {SEG}u;
  const u32 g1 = (g0 + {SEG}u < {TOTAL_GRPS}u) ? (g0 + {SEG}u) : {TOTAL_GRPS}u;

  for (u32 base_g = g0; base_g < g1; base_g += 2u) {{
    const u32 grp = base_g + g_slot;
    if (grp < g1) {{
      const u64 elem_off = (u64)grp * 128ull + sub_w * 32u + lane;
      const float xi = x_local[elem_off];
      const float amax = wave_max(__builtin_fabsf(xi));
      const float d = amax / 127.0f;
      const u32 qbyte = (u32)(u8)((amax == 0.0f) ? (i8)0 : (i8)(i32)fast_rintf(xi / d));
      const u32 b0 = qbyte;
      const u32 b1 = shfl_xor_c_u32<1u>(qbyte);
      const u32 b2 = shfl_xor_c_u32<2u>(qbyte);
      const u32 b3 = shfl_xor_c_u32<3u>(qbyte);
      if (lane == 0u) s_pkt[g_slot][sub_w] = __builtin_bit_cast(u32, d);
      if ((lane & 3u) == 0u) {{
        s_pkt[g_slot][4u + sub_w * 8u + (lane >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }}
    }}
    BAR();
    // 18 coalesced 128-bit volatile PCIe bursts (9 quads for group 0, 9 quads for group 1)
    if (t_id < 18u) {{
      const u32 gs = (t_id >= 9u) ? 1u : 0u;
      const u32 qi = (t_id >= 9u) ? (t_id - 9u) : t_id;
      const u32 grp_out = base_g + gs;
      if (grp_out < g1) {{
        u32x4 v;
        __builtin_memcpy(&v, &s_pkt[gs][qi * 4u], 16);
        st_u32x4_volatile(my_data + (u64)grp_out * 9ull + qi, v);
      }}
    }}
    BAR();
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
  """Prefill Q8 quantized GTT AllReduce stage 2: 128-bit u32x4 coalesced peer burst reads + deterministic sum."""
  assert N % 128 == 0 and T >= 1 and n_blocks >= 1
  NG_ROW = N // 128
  TOTAL_GRPS = T * NG_ROW
  SEG = (TOTAL_GRPS + n_blocks - 1) // n_blocks
  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf) {{
  __attribute__((shared)) u32 s_pkt[2][36];

  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 g_slot = wave >> 2;
  const u32 sub_w = wave & 3u;
  const u32 rank = (u32)mbox_vas[7];

  const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
  const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
  u32* err_ptr = (u32*)mbox_vas[4];

  gtt_wait_block(peer_flag, b, tag, err_ptr);

  const u32 g0 = b * {SEG}u;
  const u32 g1 = (g0 + {SEG}u < {TOTAL_GRPS}u) ? (g0 + {SEG}u) : {TOTAL_GRPS}u;

  for (u32 base_g = g0; base_g < g1; base_g += 2u) {{
    // 18 coalesced 128-bit uncached volatile reads from peer GTT into LDS
    if (t_id < 18u) {{
      const u32 gs = (t_id >= 9u) ? 1u : 0u;
      const u32 qi = (t_id >= 9u) ? (t_id - 9u) : t_id;
      const u32 grp_in = base_g + gs;
      if (grp_in < g1) {{
        const u32x4 v = ld_u32x4_volatile(peer_data + (u64)grp_in * 9ull + qi);
        __builtin_memcpy(&s_pkt[gs][qi * 4u], &v, 16);
      }}
    }}
    BAR();
    const u32 grp = base_g + g_slot;
    if (grp < g1) {{
      #pragma clang fp contract(off)
      const u64 elem_off = (u64)grp * 128ull + sub_w * 32u + lane;
      const float xi = x_local[elem_off];
      const float amax = wave_max(__builtin_fabsf(xi));
      const float dl = amax / 127.0f;
      const i8 ql = (amax == 0.0f) ? (i8)0 : (i8)(i32)fast_rintf(xi / dl);
      const float own_val = (float)ql * dl;

      const float dp = __builtin_bit_cast(float, s_pkt[g_slot][sub_w]);
      const u32 w_q = s_pkt[g_slot][4u + sub_w * 8u + (lane >> 2)];
      const i8 qp = (i8)((w_q >> ((lane & 3u) * 8u)) & 0xffu);
      const float peer_val = (float)qp * dp;

      out[elem_off] = (rank == 0u) ? (own_val + peer_val) : (peer_val + own_val);
    }}
    BAR();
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
  nb = n_blocks if n_blocks is not None else max(4, min(80, (nq_total + 63) // 64))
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
  name = f"gtt_allreduce_q8_pack_t{T}_n{N}_c{call_id}_b{n_blocks}"
  src = gtt_allreduce_q8_pack_src(T, N, call_id=call_id, n_blocks=n_blocks, name=name)
  est = Estimates(ops=T * N * 4, mem=T * N * 4 + T * (N // 32) * GTT_Q8_BLOCK_BYTES)
  # Custom kernel touches x_local, mbox_vas, tag_buf; return tag_buf token after execution
  return x_local.reshape(-1).custom_kernel(
    mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, n_blocks, 256, est, arch),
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
  name = f"gtt_allreduce_q8_unpack_t{T}_n{N}_c{call_id}_b{n_blocks}"
  src = gtt_allreduce_q8_unpack_add_src(T, N, call_id=call_id, n_blocks=n_blocks, name=name)
  out = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=T * N * 4, mem=T * N * 8 + T * (N // 32) * GTT_Q8_BLOCK_BYTES)
  return out.custom_kernel(
    x_local.reshape(-1), mbox_vas.reshape(-1), tag_buf.reshape(-1),
    fxn=make_program_fxn(name, src, n_blocks, 256, est, arch),
  )[0].reshape(T, N)


# -----------------------------------------------------------------------------
# 2. Fused Single-Launch HC Write + GTT AllReduce + HC Read + Q8_1 Quant (Decode)
# -----------------------------------------------------------------------------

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

  # Scratch float buffer layout (scratch_f32):
  #   bo_sum:   T * 2560 floats (only used if do_allreduce)
  #   part:     HC_NS * T * HC_ROWS floats (20 * T * 324)
  #   ssp:      T * HC_NS floats (T * 20)
  #   rs:       T * HC floats (T * 4)
  #   lo_q8:    T * (HC_LR / 32) * 9 u32 words (T * 10 * 36 bytes = T * 90 floats)
  #   bar:      1 u32 word (device-local grid barrier counter)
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

  # Stage 0: optional lock-free GTT BF16 AllReduce of bo_in[T, 2560] -> bo_sum[T, 2560] across 80 blocks!
  # Each of the 80 blocks owns 32 columns (16 BF16 pairs) for all T tokens!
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

    // 4 x u32x4 = 32 BF16 elements (64-byte cacheline) per WG per token via 128-bit PCIe bursts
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

  # R' computation helper expression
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

  # Inject dot path inside Stage 1
  if has_inj and inj_bf16:
    inj_dot_branch = rf"""
          const u8* wrow = w_inj + (u64)(row - {HC_LR}u) * {INJ_ROW_BYTES}ull + (u64)col0 * 2ull;
          u32x4 wu0 = ld_u32x4(wrow + (u64)(j * 64u) * 2ull);
          u32x4 wu1 = ld_u32x4(wrow + (u64)(j * 64u + 8u) * 2ull);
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
          }}
          (void)wu0; (void)wu1;"""
  else:
    # Q8_0 w_inj (default in Qwen3.8-Flash-Next Gyro-M-v2 GGUF!)
    inj_dot_branch = rf"""
          const u8* wrow = (row < {HC_LR}u)
            ? (w_down + (u64)row * {DOWN_ROW_BYTES}ull + (u64)(s * 16u) * 34ull)
            : ({"w_inj + (u64)(row - " + str(HC_LR) + "u) * " + str(DOWN_ROW_BYTES) + "ull + (u64)(s * 16u) * 34ull" if has_inj else "w_down"});
          // Each lane j in 0..7 owns 2 Q8_0 blocks (j and j + 8) out of the 16 blocks in this 512-elem slice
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

  # Shared memory union sizing: max of Stage 1 (T*512 + T*64 + 32) and Stage 3 (T*360 + T*16 + T*128)
  LDS_BYTES_S1 = T * 512 + T * 16 * 4 + 32
  LDS_BYTES_S3 = T * (HC_LR // 32) * 36 + T * HC * 4 + T * 32 * 4
  LDS_WORDS = (max(LDS_BYTES_S1, LDS_BYTES_S3) + 15) // 4

  return RDNA3_PRELUDE + _GTT_DEVICE_HELPERS + rf"""
{load_r_fn}
{store_r_fn}

KERNEL({name}, 256)(
    {param_list}) {{
  // Unified LDS scratch (reused across Stage 1 and Stage 3 -> <= 10 KB even at T=16!)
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

  // ---------------- Stage 0: Optional fused GTT AllReduce of bo_in[T, 2560] ----------------
  {stage0_code}

  // ---------------- Stage 1: Slice RMS sum-of-squares + Q8 quant + w_down/w_inj partials ---
  {{
    i8* s_xq = (i8*)s_buf;
    float* s_xd = (float*)(s_xq + {T * 512}u);
    const u32 s = b / {HC_RG}u;
    const u32 grp = b % {HC_RG}u;
    const u32 col0 = s * {HC_SL}u;
    const u32 cc = s / {HC_SPS}u;
    const u32 i0 = (s % {HC_SPS}u) * {HC_SL}u;

    // 512 elements per slice = 16 blocks of 32; 8 waves process 2 blocks each per token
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

    // 32 sub-warps of 8 lanes compute up to 96 rows in 3 passes (32 rows/pass)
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

  // ---------------- Stage 2: Reduce slices -> rs[t,c], silu(down/4) -> lo_q8, inj_out ------
  {{
    // Total reduce items: 10 lo blocks + (1 inj block if has_inj else 0) per token
    const u32 ITEMS_PER_TOK = {11 if has_inj else 10}u;
    const u32 TOTAL_ITEMS = {T}u * ITEMS_PER_TOK;
    // Block 0 wave 0 computes rs[t, c] for all (t, c)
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
    // Blocks 0..79 cooperatively reduce all (tk, item) using 1 wave per 32-row block
    const u32 item_idx = b;
    for (u32 it = item_idx; it < TOTAL_ITEMS; it += {HC_BLOCKS}u) {{
      if (wave == 0u) {{
        const u32 tk = it / ITEMS_PER_TOK;
        const u32 blk = it % ITEMS_PER_TOK;
        // Compute stream rs locally (5 floats/stream -> avoids extra barrier!)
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
          q8_1_store_lane(lo_val, lo_q8 + ((u64)tk * 10ull + blk) * 36ull, lane);
        }} {"else if (lane < 4u) { const u32 r = " + str(HC_LR) + "u + lane; float sum = 0.0f; for (u32 cc = 0u; cc < 4u; ++cc) { float p = 0.0f; for (u32 ss_i = 0u; ss_i < 5u; ++ss_i) p += part[((u64)(cc * 5u + ss_i) * " + str(T) + "ull + tk) * " + str(HC_ROWS) + "ull + r]; sum += rs_loc[cc] * p; } inj_out[(u64)tk * 4ull + lane] = sum; }" if has_inj else ""}
      }}
    }}
  }}
  device_grid_sync(bar_ptr, err_dev, {HC_BLOCKS}u);

  // ---------------- Stage 3: Up projection + R writeback + mean_c + optional Q8_1 quant ----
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
    BAR();

    // Block b in 0..79 owns 32 output columns d0 = b * 32 .. b * 32 + 31.
    // 256 threads = 32 sub-warps of 8 lanes: sub-warp sw owns column d = b * 32 + sw!
    const u32 col = t_id >> 3;  // 0..31
    const u32 j   = t_id & 7u;  // 0..7
    const u32 dc  = b * 32u + col;

    // 10 blocks of 32 in lo: lane j < 8 takes block j, lane j < 2 also takes block j + 8
    float wn[{HC}];
    #pragma unroll
    for (u32 cc = 0u; cc < {HC}u; ++cc) wn[cc] = w_norm[(u64)cc * {N_EMBD}ull + dc];

    // Load up weights once across all T tokens (4 streams x 10 blocks -> at most 2 blocks per lane per stream)
    float dw0[{HC}], dw1[{HC}];
    u32x4 qA0[{HC}], qB0[{HC}], qA1[{HC}], qB1[{HC}];
    #pragma unroll
    for (u32 cc = 0u; cc < {HC}u; ++cc) {{
      const u8* wrow = w_up + ((u64)cc * {N_EMBD}ull + dc) * {UP_ROW_BYTES}ull;
      const u8* bp0 = wrow + (u64)j * 34ull;
      dw0[cc] = f16_to_f32(ld_u16(bp0));
      qA0[cc] = ld_u32x4(bp0 + 2u);
      qB0[cc] = ld_u32x4(bp0 + 18u);
      if (j < 2u) {{
        const u8* bp1 = wrow + (u64)(j + 8u) * 34ull;
        dw1[cc] = f16_to_f32(ld_u16(bp1));
        qA1[cc] = ld_u32x4(bp1 + 2u);
        qB1[cc] = ld_u32x4(bp1 + 18u);
      }}
    }}

    #pragma clang loop unroll(disable)
    for (u32 tk = 0u; tk < {T}u; ++tk) {{
      const u8* xp0 = s_lo + (tk * 10u + j) * 36u;
      const float dx0 = f16_to_f32(ld_u16(xp0));
      const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
      float dx1 = 0.0f;
      u32x4 xA1 = (u32x4){{0u, 0u, 0u, 0u}}, xB1 = (u32x4){{0u, 0u, 0u, 0u}};
      if (j < 2u) {{
        const u8* xp1 = s_lo + (tk * 10u + j + 8u) * 36u;
        dx1 = f16_to_f32(ld_u16(xp1));
        xA1 = ld_u32x4(xp1 + 4u);
        xB1 = ld_u32x4(xp1 + 20u);
      }}
      float m_acc = 0.0f;
      #pragma unroll
      for (u32 cc = 0u; cc < {HC}u; ++cc) {{
        float acc = dw0[cc] * dx0 * (float)(dot16_ss(qA0[cc], xA0) + dot16_ss(qB0[cc], xB0));
        if (j < 2u) {{
          acc += dw1[cc] * dx1 * (float)(dot16_ss(qA1[cc], xA1) + dot16_ss(qB1[cc], xB1));
        }}
        acc = sub8_sum(acc);
        if (j == 0u) {{
          const float rv = rprime(tk, cc, dc);
          {"hc_st_r(R, (u64)tk * " + str(HC_DIM) + "ull + (u64)cc * " + str(N_EMBD) + "ull + dc, rv);" if do_write else ""}
          const float xn = rv * s_rs[tk * {HC}u + cc] * wn[cc];
          m_acc += xn * fast_sigmoid(acc);
        }}
      }}
      if (j == 0u) {{
        const float mv = m_acc * 0.25f;
        mixed[(u64)tk * {N_EMBD}ull + dc] = mv;
        s_ms[tk * 32u + col] = mv;
      }}
    }}
    {rf'''
    BAR();
    // 8 waves quantize T tokens' 32-element blocks into block_q8_1 directly
    for (u32 tk = wave; tk < {T}u; tk += 8u) {{
      q8_1_store_lane(s_ms[tk * 32u + lane], q8_out + ((u64)tk * {HC_BLOCKS}ull + b) * 36ull, lane);
    }}''' if emit_q8 else ""}
  }}
}}
"""


def hc_decode_scratch_floats(T: int) -> int:
  """Return required float32 scratch elements for hc_fused_decode_kernel at batch size T."""
  return (
    T * N_EMBD
    + HC_NS * T * HC_ROWS
    + T * HC_NS
    + T * HC
    + T * (HC_LR // 32) * 9
    + 4  # bar counter + padding
  )


# -----------------------------------------------------------------------------
# 3. Prefill HC Write & HC Read Kernels (T=64..4096, WMMA-accelerated)
# -----------------------------------------------------------------------------

def hc_write_prefill_src(T: int, *, r_bf16: bool = True, name: str = "hc_write_prefill") -> str:
  """Elementwise HC residual write for prefill (T=64..4096), supporting BF16 or FP32 R."""
  TOTAL = T * HC_DIM
  R_TYPE = "u16" if r_bf16 else "float"
  if r_bf16:
    body = rf"""
  const float rv = bf16_to_f32(ld_u16((const u8*)(R + idx)));
  const float out_v = rv + bo[(u64)tk * {N_EMBD}ull + d] * w_gate;
  R[idx] = f32_to_bf16_bits(out_v);"""
  else:
    body = rf"""
  R[idx] = R[idx] + bo[(u64)tk * {N_EMBD}ull + d] * w_gate;"""
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    {R_TYPE}* __restrict__ R,
    const float* __restrict__ bo,
    const float* __restrict__ inj_prev) {{
  const u64 idx = (u64)wg_id() * 256ull + tid();
  if (idx >= {TOTAL}ull) return;
  const u32 tk = (u32)(idx / {HC_DIM}ull);
  const u32 rem = (u32)(idx - (u64)tk * {HC_DIM}ull);
  const u32 cc = rem / {N_EMBD}u;
  const u32 d  = rem - cc * {N_EMBD}u;
  const float w_gate = 2.0f * fast_sigmoid(inj_prev[(u64)tk * {HC}ull + cc] * 0.25f);
{body}
}}
"""


def hc_prefill_norm_q8_src(T: int, *, r_bf16: bool = True, eps: float = 1e-6, name: str = "hc_prefill_norm_q8") -> str:
  """Prefill HC Stage A: per-token per-stream RMSNorm -> FP32 xn[T, 10240] + Q8_1 xq[T, 320]."""
  R_TYPE = "u16" if r_bf16 else "float"
  ld_expr = "bf16_to_f32(ld_u16((const u8*)(R + base + off)))" if r_bf16 else "R[base + off]"
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ xn,
    u8* __restrict__ xq,
    const {R_TYPE}* __restrict__ R,
    const float* __restrict__ w_norm) {{
  __attribute__((shared)) float s_red[8];
  const u32 tc = wg_id();
  const u32 tk = tc / {HC}u;
  const u32 cc = tc % {HC}u;
  if (tk >= {T}u) return;

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u64 base = (u64)tk * {HC_DIM}ull + (u64)cc * {N_EMBD}ull;
  const u64 wbase = (u64)cc * {N_EMBD}ull;

  // 2560 elements = 10 passes x 256 threads
  float ss = 0.0f;
  #pragma clang loop unroll(disable)
  for (u32 off = t_id; off < {N_EMBD}u; off += 256u) {{
    const float v = {ld_expr};
    ss += v * v;
  }}
  const float ws = wave_sum(ss);
  if (lane == 0u) s_red[wave] = ws;
  BAR();
  float tot = 0.0f;
  if (t_id == 0u) {{
    for (u32 w = 0u; w < 8u; ++w) tot += s_red[w];
    s_red[0] = fast_rsqrtf(tot * (1.0f / (float){N_EMBD}) + {eps}f);
  }}
  BAR();
  const float rs = s_red[0];

  // 80 Q8_1 blocks per stream -> 10 iterations of 8 waves
  #pragma clang loop unroll(disable)
  for (u32 blk = wave; blk < {N_EMBD // 32}u; blk += 8u) {{
    const u32 off = blk * 32u + lane;
    const float v = {ld_expr};
    const float xv = v * rs * w_norm[wbase + off];
    xn[base + off] = xv;
    q8_1_store_lane(xv, xq + ((u64)tk * {HC_DIM // 32}ull + (u64)cc * {N_EMBD // 32}ull + blk) * 36ull, lane);
  }}
}}
"""


def hc_prefill_silu_q8_src(T: int, *, name: str = "hc_prefill_silu_q8") -> str:
  """Prefill HC Stage B post-op: silu(down_raw[T, 320] / 4.0f) -> Q8_1 lo_q8[T, 10]."""
  TOTAL_BLKS = T * (HC_LR // 32)
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(u8* __restrict__ lo_q8, const float* __restrict__ down_raw) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 blk = wg_id() * 8u + wave;
  if (blk >= {TOTAL_BLKS}u) return;
  const float v = fast_silu(down_raw[(u64)blk * 32ull + lane] * 0.25f);
  q8_1_store_lane(v, lo_q8 + (u64)blk * 36ull, lane);
}}
"""


def hc_prefill_inj_q8_src(T: int, *, name: str = "hc_prefill_inj_q8") -> str:
  """Prefill HC inject projection: inj[T, 4] = xq[T, 320 blocks] @ w_inj[4, 320 Q8_0]."""
  NB = HC_DIM // 32  # 320
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ inj_out,
    const u8* __restrict__ w_inj,
    const u8* __restrict__ xq) {{
  // 1 WG (8 waves) processes 2 tokens x 4 streams = 8 output scalars
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 tk = wg_id() * 2u + (wave >> 2);
  const u32 cc = wave & 3u;
  if (tk >= {T}u) return;

  const u8* wrow = w_inj + (u64)cc * {ROW_BYTES}ull;
  const u8* xrow = xq + (u64)tk * {X_ROW_BYTES}ull;
  float acc = 0.0f;
  #pragma clang loop unroll(disable)
  for (u32 b = lane; b < {NB}u; b += 32u) {{
    const u8* bp = wrow + (u64)b * 34ull;
    const u8* xp = xrow + (u64)b * 36ull;
    const float dw = f16_to_f32(ld_u16(bp));
    const float dx = f16_to_f32(ld_u16(xp));
    const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    acc += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
  }}
  acc = wave_sum(acc);
  if (lane == 0u) inj_out[(u64)tk * {HC}ull + cc] = acc;
}}
"""


def hc_prefill_gate_mean_q8_src(T: int, *, emit_q8: bool = True, name: str = "hc_prefill_gate_mean_q8") -> str:
  """Prefill HC Stage C post-op: mixed[t, d] = mean_c(xn[t, c, d] * sigmoid(up_raw[t, c, d])) + optional Q8_1."""
  NB = N_EMBD // 32  # 80
  TOTAL_BLKS = T * NB
  q8_param = ", u8* __restrict__ q8_out" if emit_q8 else ""
  return RDNA3_PRELUDE + rf"""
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
  {"q8_1_store_lane(mv, q8_out + (u64)gblk * 36ull, lane);" if emit_q8 else ""}
}}
"""


# -----------------------------------------------------------------------------
# 4. TinyGrad Python Wrapper Functions (compatible with Tensor.custom_kernel & @TinyJit)
# -----------------------------------------------------------------------------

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
  """Single-launch fused (GTT AllReduce + HC Write + HC Read + Q8_1 Quant) for T=1..16.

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
    + ("_bf16" if r_bf16 else "_f32")
    + ("_q8" if emit_q8 else "")
    + (f"_c{call_id}" if do_ar else "")
  )
  name = f"hc_fused_decode{flags}"
  src = hc_fused_decode_src(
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
  q8_idx: Optional[int] = None
  if has_inj:
    inj_out = Tensor.empty(T * HC, dtype=dtypes.float32, device=dev)
    inj_idx = len(args) + 1
    args.append(inj_out)
    args.append(w_inj.reshape(-1))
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

  est = Estimates(
    ops=2 * T * (HC_DIM * HC_LR + HC_LR * HC_DIM) + T * HC_DIM * 8,
    mem=(HC_LR + HC_DIM) * 340 + T * HC_DIM * (2 if r_bf16 else 4) * 2,
  )
  outs = R.reshape(-1).custom_kernel(*args, fxn=make_program_fxn(name, src, HC_BLOCKS, 256, est, arch))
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
) -> Tensor:
  """Prefill HC residual stream update R[T, 4, 2560] += bo[T, 2560] * 2*sigmoid(inj_prev/4)."""
  dev, arch = R.device, get_device_arch(R.device)
  n_wg = (T * HC_DIM + 255) // 256
  name = f"hc_write_prefill_t{T}" + ("_bf16" if r_bf16 else "_f32")
  src = hc_write_prefill_src(T, r_bf16=r_bf16, name=name)
  est = Estimates(ops=T * HC_DIM * 4, mem=T * HC_DIM * (4 if r_bf16 else 8) + T * N_EMBD * 4)
  return R.reshape(-1).custom_kernel(
    bo.reshape(-1), inj_prev.reshape(-1),
    fxn=make_program_fxn(name, src, n_wg, 256, est, arch),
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
  """Prefill HC Read (T=64..4096) using INT8 WMMA for w_down & w_up.

  Returns: (mixed[T, 2560], inj[T, 4] or None, q8_out[T, 80*36] or None).
  """
  dev, arch = R.device, get_device_arch(R.device)

  # Stage A: per-stream RMSNorm -> xn[T, 10240] + xq[T, 320 * 36]
  name_a = f"hc_prefill_norm_q8_t{T}" + ("_bf16" if r_bf16 else "_f32")
  src_a = hc_prefill_norm_q8_src(T, r_bf16=r_bf16, eps=eps, name=name_a)
  xn = Tensor.empty(T * HC_DIM, dtype=dtypes.float32, device=dev)
  xq = Tensor.empty(T * (HC_DIM // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  sa = xn.custom_kernel(
    xq, R.reshape(-1), w_norm.reshape(-1),
    fxn=make_program_fxn(name_a, src_a, T * HC, 256, Estimates(ops=T * HC_DIM * 6, mem=T * HC_DIM * 8), arch),
  )
  xn_t, xq_t = sa[0], sa[1]

  # Stage B: down projection via direct raw-Q8_0 INT8 WMMA + silu(/4) + Q8_1 quant
  down_raw = q8_wmma_prefill(w_down, xq_t, HC_LR, HC_DIM, T)
  name_b = f"hc_prefill_silu_q8_t{T}"
  src_b = hc_prefill_silu_q8_src(T, name=name_b)
  lo_q8 = Tensor.empty(T * (HC_LR // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  lo_q8 = lo_q8.custom_kernel(
    down_raw.reshape(-1),
    fxn=make_program_fxn(name_b, src_b, (T * (HC_LR // 32) + 7) // 8, 256, Estimates(ops=T * HC_LR * 5, mem=T * HC_LR * 6), arch),
  )[0]

  inj_out: Optional[Tensor] = None
  if w_inj is not None:
    name_inj = f"hc_prefill_inj_q8_t{T}"
    src_inj = hc_prefill_inj_q8_src(T, name=name_inj)
    inj_buf = Tensor.empty(T * HC, dtype=dtypes.float32, device=dev)
    inj_out = inj_buf.custom_kernel(
      w_inj.reshape(-1), xq_t,
      fxn=make_program_fxn(name_inj, src_inj, (T + 1) // 2, 256, Estimates(ops=2 * T * HC * HC_DIM, mem=T * HC_DIM * 2), arch),
    )[0].reshape(T, HC)

  # Stage C: up projection via INT8 WMMA + fused mean_c(xn * sigmoid(up)) + optional Q8_1 quant
  up_raw = q8_wmma_prefill(w_up, lo_q8, HC_DIM, HC_LR, T)
  name_c = f"hc_prefill_gate_mean_t{T}" + ("_q8" if emit_q8 else "")
  src_c = hc_prefill_gate_mean_q8_src(T, emit_q8=emit_q8, name=name_c)
  mixed = Tensor.empty(T * N_EMBD, dtype=dtypes.float32, device=dev)
  n_wg_c = (T * (N_EMBD // 32) + 7) // 8
  if emit_q8:
    q8_out = Tensor.empty(T * (N_EMBD // 32) * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    sc = mixed.custom_kernel(
      q8_out, xn_t, up_raw.reshape(-1),
      fxn=make_program_fxn(name_c, src_c, n_wg_c, 256, Estimates(ops=T * HC_DIM * 4, mem=T * HC_DIM * 8), arch),
    )
    return sc[0].reshape(T, N_EMBD), inj_out, sc[1].reshape(T, (N_EMBD // 32) * Q8_1_BLOCK_BYTES)
  sc = mixed.custom_kernel(
    xn_t, up_raw.reshape(-1),
    fxn=make_program_fxn(name_c, src_c, n_wg_c, 256, Estimates(ops=T * HC_DIM * 4, mem=T * HC_DIM * 8), arch),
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
) -> Tuple[Tensor, Optional[Tensor]]:
  """Final output HC collapse (has_inj=False) -> (mixed[T, 2560], q8_out[T, 80*36] or None)."""
  if T <= 16:
    if scratch is None or err_dev is None:
      raise ValueError("scratch and err_dev are required for decode output_hc_collapse (T <= 16)")
    _, mixed, _, q8_out = hc_fused_decode(
      R, head_norm, head_down, head_up, scratch, err_dev, T,
      w_inj=None, bo_in=bo_in, inj_prev=inj_prev, mbox_vas=mbox_vas, tag_buf=tag_buf,
      r_bf16=r_bf16, emit_q8=emit_q8, call_id=call_id, eps=eps,
    )
    return mixed, q8_out
  R_upd = hc_write_prefill(R, bo_in, inj_prev, T, r_bf16=r_bf16) if (bo_in is not None and inj_prev is not None) else R
  mixed, _, q8_out = hc_read_prefill(
    R_upd, head_norm, head_down, head_up, T,
    w_inj=None, r_bf16=r_bf16, emit_q8=emit_q8, eps=eps,
  )
  return mixed, q8_out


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
    "hc_write_prefill_t2048_bf16": hc_write_prefill_src(2048, r_bf16=True, name="hc_write_prefill_t2048_bf16"),
    "hc_prefill_norm_q8_t2048_bf16": hc_prefill_norm_q8_src(2048, r_bf16=True, name="hc_prefill_norm_q8_t2048_bf16"),
    "hc_prefill_silu_q8_t2048": hc_prefill_silu_q8_src(2048, name="hc_prefill_silu_q8_t2048"),
    "hc_prefill_inj_q8_t2048": hc_prefill_inj_q8_src(2048, name="hc_prefill_inj_q8_t2048"),
    "hc_prefill_gate_mean_t2048": hc_prefill_gate_mean_q8_src(2048, emit_q8=True, name="hc_prefill_gate_mean_t2048"),
  }

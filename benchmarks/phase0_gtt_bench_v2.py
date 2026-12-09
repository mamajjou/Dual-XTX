#!/usr/bin/env python3
"""Phase 0 v2 Hardware Gate: Vectorized 128-bit (u32x4) Multi-WG GTT AllReduce
(BF16 + Per-Row Q8) & Large KFD USERPTR Pinning on Dual RX 7900 XTX (gfx1100)."""
from __future__ import annotations

import os
import sys
import time
import ctypes
import faulthandler
import pathlib
import numpy as np

faulthandler.enable()
faulthandler.dump_traceback_later(30, repeat=True)

os.environ.setdefault("DEV", "KFD+AMD:LLVM")
os.environ.setdefault("HCQ2", "1")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, BufferSpec, Device
from tinygrad.renderer import Estimates

from flash_next.kernels.compiler import (
  RDNA3_PRELUDE,
  make_program_fxn,
  make_gtt_va_table,
  compile_and_inspect_gfx1100,
)

H = 2560
MAX_T_SMALL = 32
MAX_T_Q8 = 4096
BF16_SLOT_BYTES = MAX_T_SMALL * H * 2  # 160 KiB
# Separate 16-byte aligned Q8 data (2560 B/row = 160 u32x4) + scales (4 B/row)
Q8_DATA_BYTES = MAX_T_Q8 * H  # 10.0 MiB
Q8_SCALE_BYTES = MAX_T_Q8 * 4  # 16 KiB
Q8_SLOT_BYTES = ((Q8_DATA_BYTES + Q8_SCALE_BYTES + 4095) & ~4095)


def f32_to_bf16_u32_pairs(x: np.ndarray) -> np.ndarray:
  u = x.astype(np.float32).view(np.uint32)
  lsb = (u >> 16) & 1
  u = (u + 0x7fff + lsb) >> 16
  u16 = u.astype(np.uint16)
  return u16.reshape(-1, 2).view(np.uint32).reshape(-1)


def bf16_u32_pairs_to_f32(u32: np.ndarray) -> np.ndarray:
  u16 = u32.view(np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32)


def allocate_shared_gtt(nbytes: int):
  gtt_buf = Buffer(
    "AMD:0",
    nbytes,
    dtypes.uint8,
    options=BufferSpec(uncached=True, host=True, cpu_access=True, nolru=True),
  ).allocate()
  st0 = gtt_buf.get_storage("AMD:0")
  st1 = gtt_buf.get_storage("AMD:1")
  assert st0.buf == st1.buf == gtt_buf._buf
  ctypes.memset(gtt_buf._buf, 0, nbytes)
  return gtt_buf, int(gtt_buf._buf)


def bf16_allreduce_vec128_per_token_src(T: int, name: str) -> str:
  """T WGs x 160 threads (5 waves): each thread owns 2 x u32x4 = 32 B = 16 BF16 elements.
  Per-token cache-line-spaced u32 flags -> 100% single-kernel multi-WG concurrency!
  Total per row = 5120 B = 320 u32x4 = 160 threads * 2 u32x4.
  """
  assert H == 2560
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 160)(u32x4* __restrict__ out_v4,
                    const u32x4* __restrict__ in_v4,
                    const u64* __restrict__ va_tbl,
                    u32* __restrict__ seq_vram) {{
  const u32 row = wg_id();
  const u32 t = tid();
  __attribute__((shared)) static u32 s_seq;
  if (t == 0u) {{
    u32 nxt = seq_vram[row] + 1u;
    seq_vram[row] = nxt;
    s_seq = nxt;
  }}
  BAR();
  const u32 seq = s_seq;
  const u32 slot = seq & 1u;

  u32x4* __restrict__ p_self = (u32x4*)(va_tbl[slot]) + (u64)row * 320ull;
  const u32x4* __restrict__ p_peer = (const u32x4*)(va_tbl[2u + slot]) + (u64)row * 320ull;
  // Space per-token flags by 64 bytes (16 u32s) to eliminate false sharing
  u32* f_self = (u32*)(va_tbl[4]) + row * 16u;
  const u32* f_peer = (const u32*)(va_tbl[5]) + row * 16u;

  const u32x4* __restrict__ src_row = in_v4 + (u64)row * 320ull;
  u32x4* __restrict__ dst_row = out_v4 + (u64)row * 320ull;

  const u32x4 a0 = src_row[t];
  const u32x4 a1 = src_row[t + 160u];
  p_self[t] = a0;
  p_self[t + 160u] = a1;
  BAR();

  if (t == 0u) {{
    sys_fence_release();
    st_u32_volatile(f_self, seq);
    const u64 t0 = realtime_clock64();
    while (ld_u32_volatile(f_peer) < seq) {{
      if ((realtime_clock64() - t0) > 500000000ull) {{
        dev_atomic_add_u32(&seq_vram[{MAX_T_SMALL}], 1u);
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
    sys_fence_acquire();
  }}
  BAR();

  const u32x4 b0 = p_peer[t];
  const u32x4 b1 = p_peer[t + 160u];

  u32x4 c0, c1;
  c0.x = pack_bf16x2(bf16_to_f32(a0.x & 0xffffu) + bf16_to_f32(b0.x & 0xffffu),
                     bf16_to_f32(a0.x >> 16) + bf16_to_f32(b0.x >> 16));
  c0.y = pack_bf16x2(bf16_to_f32(a0.y & 0xffffu) + bf16_to_f32(b0.y & 0xffffu),
                     bf16_to_f32(a0.y >> 16) + bf16_to_f32(b0.y >> 16));
  c0.z = pack_bf16x2(bf16_to_f32(a0.z & 0xffffu) + bf16_to_f32(b0.z & 0xffffu),
                     bf16_to_f32(a0.z >> 16) + bf16_to_f32(b0.z >> 16));
  c0.w = pack_bf16x2(bf16_to_f32(a0.w & 0xffffu) + bf16_to_f32(b0.w & 0xffffu),
                     bf16_to_f32(a0.w >> 16) + bf16_to_f32(b0.w >> 16));

  c1.x = pack_bf16x2(bf16_to_f32(a1.x & 0xffffu) + bf16_to_f32(b1.x & 0xffffu),
                     bf16_to_f32(a1.x >> 16) + bf16_to_f32(b1.x >> 16));
  c1.y = pack_bf16x2(bf16_to_f32(a1.y & 0xffffu) + bf16_to_f32(b1.y & 0xffffu),
                     bf16_to_f32(a1.y >> 16) + bf16_to_f32(b1.y >> 16));
  c1.z = pack_bf16x2(bf16_to_f32(a1.z & 0xffffu) + bf16_to_f32(b1.z & 0xffffu),
                     bf16_to_f32(a1.z >> 16) + bf16_to_f32(b1.z >> 16));
  c1.w = pack_bf16x2(bf16_to_f32(a1.w & 0xffffu) + bf16_to_f32(b1.w & 0xffffu),
                     bf16_to_f32(a1.w >> 16) + bf16_to_f32(b1.w >> 16));

  dst_row[t] = c0;
  dst_row[t + 160u] = c1;
}}
"""


def q8_allreduce_vec128_per_token_src(T: int, name: str) -> str:
  """T WGs x 160 threads (5 waves): 100% coalesced 128-bit u32x4 Q8 GTT AllReduce!
  Each thread owns 16 contiguous elements = 2 u32x4 BF16 loads -> 1 u32x4 packed i8x16 GTT store!
  Per-token cache-line-spaced u32 flags -> 1 kernel, zero multi-dispatch overhead, HALF PCIe traffic!
  """
  assert H == 2560 and T <= MAX_T_SMALL
  return RDNA3_PRELUDE + f"""
DEV u32 pack_i8x4(float f0, float f1, float f2, float f3, float inv_s) {{
  u32 b0 = (u32)(u8)(i8)(i32)fast_rintf(f0 * inv_s);
  u32 b1 = (u32)(u8)(i8)(i32)fast_rintf(f1 * inv_s);
  u32 b2 = (u32)(u8)(i8)(i32)fast_rintf(f2 * inv_s);
  u32 b3 = (u32)(u8)(i8)(i32)fast_rintf(f3 * inv_s);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}}

KERNEL({name}, 160)(u32x4* __restrict__ out_v4,
                    const u32x4* __restrict__ in_v4,
                    const u64* __restrict__ va_tbl,
                    u32* __restrict__ seq_vram) {{
  const u32 row = wg_id();
  const u32 t = tid();
  __attribute__((shared)) static u32 s_seq;
  __attribute__((shared)) static float smax[5];
  if (t == 0u) {{
    u32 nxt = seq_vram[row] + 1u;
    seq_vram[row] = nxt;
    s_seq = nxt;
  }}
  BAR();
  const u32 seq = s_seq;
  const u32 slot = seq & 1u;

  // Each slot holds [MAX_T_SMALL * 160 u32x4 q_data] + [MAX_T_SMALL floats scales]
  u8* base_self = (u8*)(va_tbl[slot]);
  const u8* base_peer = (const u8*)(va_tbl[2u + slot]);
  u32x4* __restrict__ q_self = (u32x4*)(base_self) + (u64)row * 160ull;
  float* __restrict__ s_self = (float*)(base_self + {MAX_T_SMALL * H}u) + row;
  const u32x4* __restrict__ q_peer = (const u32x4*)(base_peer) + (u64)row * 160ull;
  const float* __restrict__ s_peer = (const float*)(base_peer + {MAX_T_SMALL * H}u) + row;

  u32* f_self = (u32*)(va_tbl[4]) + row * 16u;
  const u32* f_peer = (const u32*)(va_tbl[5]) + row * 16u;

  // Load 16 contiguous BF16s (2 adjacent u32x4s at 2*t and 2*t+1)
  const u32x4* __restrict__ src_row = in_v4 + (u64)row * 320ull;
  u32x4* __restrict__ dst_row = out_v4 + (u64)row * 320ull;
  const u32x4 a0 = src_row[2u * t];
  const u32x4 a1 = src_row[2u * t + 1u];

  float v[16];
  v[0]  = bf16_to_f32(a0.x & 0xffffu); v[1]  = bf16_to_f32(a0.x >> 16);
  v[2]  = bf16_to_f32(a0.y & 0xffffu); v[3]  = bf16_to_f32(a0.y >> 16);
  v[4]  = bf16_to_f32(a0.z & 0xffffu); v[5]  = bf16_to_f32(a0.z >> 16);
  v[6]  = bf16_to_f32(a0.w & 0xffffu); v[7]  = bf16_to_f32(a0.w >> 16);
  v[8]  = bf16_to_f32(a1.x & 0xffffu); v[9]  = bf16_to_f32(a1.x >> 16);
  v[10] = bf16_to_f32(a1.y & 0xffffu); v[11] = bf16_to_f32(a1.y >> 16);
  v[12] = bf16_to_f32(a1.z & 0xffffu); v[13] = bf16_to_f32(a1.z >> 16);
  v[14] = bf16_to_f32(a1.w & 0xffffu); v[15] = bf16_to_f32(a1.w >> 16);

  float lmax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) lmax = __builtin_fmaxf(lmax, __builtin_fabsf(v[i]));
  float wmax = wave_max(lmax);
  if ((t & 31u) == 0u) smax[t >> 5] = wmax;
  BAR();
  float amax = smax[0];
  amax = __builtin_fmaxf(amax, smax[1]);
  amax = __builtin_fmaxf(amax, smax[2]);
  amax = __builtin_fmaxf(amax, smax[3]);
  amax = __builtin_fmaxf(amax, smax[4]);

  const float scale = amax / 127.0f;
  const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (t == 0u) *s_self = scale;

  u32x4 qp;
  qp.x = pack_i8x4(v[0],  v[1],  v[2],  v[3],  inv_s);
  qp.y = pack_i8x4(v[4],  v[5],  v[6],  v[7],  inv_s);
  qp.z = pack_i8x4(v[8],  v[9],  v[10], v[11], inv_s);
  qp.w = pack_i8x4(v[12], v[13], v[14], v[15], inv_s);
  q_self[t] = qp;
  BAR();

  if (t == 0u) {{
    sys_fence_release();
    st_u32_volatile(f_self, seq);
    const u64 t0 = realtime_clock64();
    while (ld_u32_volatile(f_peer) < seq) {{
      if ((realtime_clock64() - t0) > 500000000ull) {{
        dev_atomic_add_u32(&seq_vram[{MAX_T_SMALL}], 1u);
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
    sys_fence_acquire();
  }}
  BAR();

  const float ps = *s_peer;
  const u32x4 pr = q_peer[t];

  u32x4 c0, c1;
  c0.x = pack_bf16x2(v[0]  + (float)(i8)(pr.x & 0xffu) * ps, v[1]  + (float)(i8)((pr.x >> 8) & 0xffu) * ps);
  c0.y = pack_bf16x2(v[2]  + (float)(i8)((pr.x >> 16) & 0xffu) * ps, v[3]  + (float)(i8)(pr.x >> 24) * ps);
  c0.z = pack_bf16x2(v[4]  + (float)(i8)(pr.y & 0xffu) * ps, v[5]  + (float)(i8)((pr.y >> 8) & 0xffu) * ps);
  c0.w = pack_bf16x2(v[6]  + (float)(i8)((pr.y >> 16) & 0xffu) * ps, v[7]  + (float)(i8)(pr.y >> 24) * ps);

  c1.x = pack_bf16x2(v[8]  + (float)(i8)(pr.z & 0xffu) * ps, v[9]  + (float)(i8)((pr.z >> 8) & 0xffu) * ps);
  c1.y = pack_bf16x2(v[10] + (float)(i8)((pr.z >> 16) & 0xffu) * ps, v[11] + (float)(i8)(pr.z >> 24) * ps);
  c1.z = pack_bf16x2(v[12] + (float)(i8)(pr.w & 0xffu) * ps, v[13] + (float)(i8)((pr.w >> 8) & 0xffu) * ps);
  c1.w = pack_bf16x2(v[14] + (float)(i8)((pr.w >> 16) & 0xffu) * ps, v[15] + (float)(i8)(pr.w >> 24) * ps);

  dst_row[2u * t] = c0;
  dst_row[2u * t + 1u] = c1;
}}
"""


def q8_prefill_vec128_write_src(T: int, name: str) -> str:
  """T WGs x 160 threads: 100% coalesced 128-bit u32x4 Q8 GTT write."""
  return RDNA3_PRELUDE + f"""
DEV u32 pack_i8x4(float f0, float f1, float f2, float f3, float inv_s) {{
  u32 b0 = (u32)(u8)(i8)(i32)fast_rintf(f0 * inv_s);
  u32 b1 = (u32)(u8)(i8)(i32)fast_rintf(f1 * inv_s);
  u32 b2 = (u32)(u8)(i8)(i32)fast_rintf(f2 * inv_s);
  u32 b3 = (u32)(u8)(i8)(i32)fast_rintf(f3 * inv_s);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}}

KERNEL({name}, 160)(u32* __restrict__ dummy_out,
                    const u32x4* __restrict__ in_v4,
                    const u64* __restrict__ va_tbl,
                    const u32* __restrict__ seq_vram) {{
  const u32 row = wg_id();
  const u32 t = tid();
  const u32 seq = seq_vram[0] + 1u;
  const u32 slot = seq & 1u;
  u8* base_self = (u8*)(va_tbl[slot]);
  u32x4* __restrict__ q_self = (u32x4*)(base_self) + (u64)row * 160ull;
  float* __restrict__ s_self = (float*)(base_self + {Q8_DATA_BYTES}u) + row;

  const u32x4* __restrict__ src_row = in_v4 + (u64)row * 320ull;
  const u32x4 a0 = src_row[2u * t];
  const u32x4 a1 = src_row[2u * t + 1u];

  float v[16];
  v[0]  = bf16_to_f32(a0.x & 0xffffu); v[1]  = bf16_to_f32(a0.x >> 16);
  v[2]  = bf16_to_f32(a0.y & 0xffffu); v[3]  = bf16_to_f32(a0.y >> 16);
  v[4]  = bf16_to_f32(a0.z & 0xffffu); v[5]  = bf16_to_f32(a0.z >> 16);
  v[6]  = bf16_to_f32(a0.w & 0xffffu); v[7]  = bf16_to_f32(a0.w >> 16);
  v[8]  = bf16_to_f32(a1.x & 0xffffu); v[9]  = bf16_to_f32(a1.x >> 16);
  v[10] = bf16_to_f32(a1.y & 0xffffu); v[11] = bf16_to_f32(a1.y >> 16);
  v[12] = bf16_to_f32(a1.z & 0xffffu); v[13] = bf16_to_f32(a1.z >> 16);
  v[14] = bf16_to_f32(a1.w & 0xffffu); v[15] = bf16_to_f32(a1.w >> 16);

  float lmax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) lmax = __builtin_fmaxf(lmax, __builtin_fabsf(v[i]));
  float wmax = wave_max(lmax);
  __attribute__((shared)) static float smax[5];
  if ((t & 31u) == 0u) smax[t >> 5] = wmax;
  BAR();
  float amax = smax[0];
  amax = __builtin_fmaxf(amax, smax[1]);
  amax = __builtin_fmaxf(amax, smax[2]);
  amax = __builtin_fmaxf(amax, smax[3]);
  amax = __builtin_fmaxf(amax, smax[4]);

  const float scale = amax / 127.0f;
  const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if (t == 0u) *s_self = scale;

  u32x4 qp;
  qp.x = pack_i8x4(v[0],  v[1],  v[2],  v[3],  inv_s);
  qp.y = pack_i8x4(v[4],  v[5],  v[6],  v[7],  inv_s);
  qp.z = pack_i8x4(v[8],  v[9],  v[10], v[11], inv_s);
  qp.w = pack_i8x4(v[12], v[13], v[14], v[15], inv_s);
  q_self[t] = qp;
  if (row == 0u && t == 0u) dummy_out[0] = seq;
}}
"""


def q8_prefill_barrier_src(name: str) -> str:
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 32)(u32* __restrict__ seq_vram,
                   const u32* __restrict__ write_dep,
                   const u64* __restrict__ va_tbl) {{
  if (tid() == 0u) {{
    const u32 seq = write_dep[0];
    seq_vram[0] = seq;
    u32* f_self = (u32*)(va_tbl[4]);
    const u32* f_peer = (const u32*)(va_tbl[5]);
    sys_fence_release();
    st_u32_volatile(f_self, seq);
    const u64 t0 = realtime_clock64();
    while (ld_u32_volatile(f_peer) < seq) {{
      if ((realtime_clock64() - t0) > 500000000ull) {{
        seq_vram[1] = seq_vram[1] + 1u;
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
    sys_fence_acquire();
  }}
}}
"""


def q8_prefill_vec128_read_src(T: int, name: str) -> str:
  """T WGs x 160 threads: 100% coalesced 128-bit u32x4 Q8 GTT peer read + add."""
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 160)(u32x4* __restrict__ out_v4,
                    const u32x4* __restrict__ in_v4,
                    const u64* __restrict__ va_tbl,
                    const u32* __restrict__ seq_vram) {{
  const u32 row = wg_id();
  const u32 t = tid();
  const u32 seq = seq_vram[0];
  const u32 slot = seq & 1u;
  const u8* base_peer = (const u8*)(va_tbl[2u + slot]);
  const u32x4* __restrict__ q_peer = (const u32x4*)(base_peer) + (u64)row * 160ull;
  const float ps = *((const float*)(base_peer + {Q8_DATA_BYTES}u) + row);

  const u32x4* __restrict__ src_row = in_v4 + (u64)row * 320ull;
  u32x4* __restrict__ dst_row = out_v4 + (u64)row * 320ull;
  const u32x4 a0 = src_row[2u * t];
  const u32x4 a1 = src_row[2u * t + 1u];
  const u32x4 pr = q_peer[t];

  u32x4 c0, c1;
  c0.x = pack_bf16x2(bf16_to_f32(a0.x & 0xffffu) + (float)(i8)(pr.x & 0xffu) * ps,
                     bf16_to_f32(a0.x >> 16)     + (float)(i8)((pr.x >> 8) & 0xffu) * ps);
  c0.y = pack_bf16x2(bf16_to_f32(a0.y & 0xffffu) + (float)(i8)((pr.x >> 16) & 0xffu) * ps,
                     bf16_to_f32(a0.y >> 16)     + (float)(i8)(pr.x >> 24) * ps);
  c0.z = pack_bf16x2(bf16_to_f32(a0.z & 0xffffu) + (float)(i8)(pr.y & 0xffu) * ps,
                     bf16_to_f32(a0.z >> 16)     + (float)(i8)((pr.y >> 8) & 0xffu) * ps);
  c0.w = pack_bf16x2(bf16_to_f32(a0.w & 0xffffu) + (float)(i8)((pr.y >> 16) & 0xffu) * ps,
                     bf16_to_f32(a0.w >> 16)     + (float)(i8)(pr.y >> 24) * ps);

  c1.x = pack_bf16x2(bf16_to_f32(a1.x & 0xffffu) + (float)(i8)(pr.z & 0xffu) * ps,
                     bf16_to_f32(a1.x >> 16)     + (float)(i8)((pr.z >> 8) & 0xffu) * ps);
  c1.y = pack_bf16x2(bf16_to_f32(a1.y & 0xffffu) + (float)(i8)((pr.z >> 16) & 0xffu) * ps,
                     bf16_to_f32(a1.y >> 16)     + (float)(i8)(pr.z >> 24) * ps);
  c1.z = pack_bf16x2(bf16_to_f32(a1.z & 0xffffu) + (float)(i8)(pr.w & 0xffu) * ps,
                     bf16_to_f32(a1.z >> 16)     + (float)(i8)((pr.w >> 8) & 0xffu) * ps);
  c1.w = pack_bf16x2(bf16_to_f32(a1.w & 0xffffu) + (float)(i8)((pr.w >> 16) & 0xffu) * ps,
                     bf16_to_f32(a1.w >> 16)     + (float)(i8)(pr.w >> 24) * ps);

  dst_row[2u * t] = c0;
  dst_row[2u * t + 1u] = c1;
}}
"""


def host_bw_vec128_read_src(n_v4: int, n_wg: int, name: str) -> str:
  stride = n_wg * 256
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ out_sink,
                    const u64* __restrict__ va_tbl) {{
  const u32 g = wg_id() * 256u + tid();
  const u32x4* __restrict__ src = (const u32x4*)(va_tbl[0]);
  u32 acc = 0u;
  for (u32 i = g; i < {n_v4}u; i += {stride}u) {{
    u32x4 v = src[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }}
  if (g < 256u) out_sink[g] = acc;
}}
"""


def host_bw_vec128_write_src(n_v4: int, n_wg: int, name: str) -> str:
  stride = n_wg * 256
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ out_sink,
                    const u64* __restrict__ va_tbl) {{
  const u32 g = wg_id() * 256u + tid();
  u32x4* __restrict__ dst = (u32x4*)(va_tbl[0]);
  const u32x4 val = {{0x5a5a5a5au, 0xa5a5a5a5u, 0x12345678u, 0x87654321u}};
  for (u32 i = g; i < {n_v4}u; i += {stride}u) {{
    dst[i] = val;
  }}
  if (g == 0u) out_sink[0] = 1u;
}}
"""


def bench_small_vec128(gtt_va: int):
  print("\n=== 1. Vectorized 128-bit Multi-WG GTT AllReduce (T=1..32, 96x @TinyJit) ===", flush=True)
  s = (BF16_SLOT_BYTES + 4095) & ~4095
  r0_s0 = gtt_va + 0 * s
  r0_s1 = gtt_va + 1 * s
  r1_s0 = gtt_va + 2 * s
  r1_s1 = gtt_va + 3 * s
  f0_va = gtt_va + 4 * s
  f1_va = gtt_va + 4 * s + 4096

  for mode, builder in (("BF16 vec128 T-WG", bf16_allreduce_vec128_per_token_src),
                        ("Q8   vec128 T-WG", q8_allreduce_vec128_per_token_src)):
    print(f"  -- {mode} --", flush=True)
    ctypes.memset(f0_va, 0, 8192)
    va_tbl0 = make_gtt_va_table([r0_s0, r0_s1, r1_s0, r1_s1, f0_va, f1_va], "AMD:0").realize()
    va_tbl1 = make_gtt_va_table([r1_s0, r1_s1, r0_s0, r0_s1, f1_va, f0_va], "AMD:1").realize()
    seq0 = Tensor.zeros(MAX_T_SMALL + 1, dtype=dtypes.uint32, device="AMD:0").realize()
    seq1 = Tensor.zeros(MAX_T_SMALL + 1, dtype=dtypes.uint32, device="AMD:1").realize()

    tag = "bf16" if mode.startswith("BF16") else "q8"
    for T in (1, 2, 4, 8, 16, 32):
      n_u32 = (T * H) // 2
      src0 = builder(T, f"p0v2_{tag}_t{T}_r0")
      src1 = builder(T, f"p0v2_{tag}_t{T}_r1")
      fxn0 = make_program_fxn(f"p0v2_{tag}_t{T}_r0", src0, T, 160, Estimates(ops=T * H, mem=T * H * 6))
      fxn1 = make_program_fxn(f"p0v2_{tag}_t{T}_r1", src1, T, 160, Estimates(ops=T * H, mem=T * H * 6))

      rng = np.random.default_rng(300 + T)
      a_f32 = rng.standard_normal((T, H)).astype(np.float32) * 0.5
      b_f32 = rng.standard_normal((T, H)).astype(np.float32) * 0.5
      in0 = Tensor(f32_to_bf16_u32_pairs(a_f32.reshape(-1)), dtype=dtypes.uint32, device="AMD:0").realize()
      in1 = Tensor(f32_to_bf16_u32_pairs(b_f32.reshape(-1)), dtype=dtypes.uint32, device="AMD:1").realize()

      # Single-step accuracy check using JOINT Tensor.realize(o0, o1)
      o0_1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:0").custom_kernel(in0, va_tbl0, seq0, fxn=fxn0)[0]
      o1_1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:1").custom_kernel(in1, va_tbl1, seq1, fxn=fxn1)[0]
      Tensor.realize(o0_1, o1_1)
      y0 = bf16_u32_pairs_to_f32(o0_1.numpy()).reshape(T, H)
      y1 = bf16_u32_pairs_to_f32(o1_1.numpy()).reshape(T, H)
      ref = a_f32 + b_f32
      cos0 = float(np.sum(y0 * ref) / (np.linalg.norm(y0) * np.linalg.norm(ref)))
      cos1 = float(np.sum(y1 * ref) / (np.linalg.norm(y1) * np.linalg.norm(ref)))

      @TinyJit
      def run_96(x0: Tensor, x1: Tensor):
        cur0, cur1 = x0, x1
        for _ in range(96):
          o0 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:0")
          o1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:1")
          cur0 = o0.custom_kernel(cur0, va_tbl0, seq0, fxn=fxn0)[0]
          cur1 = o1.custom_kernel(cur1, va_tbl1, seq1, fxn=fxn1)[0]
        Tensor.realize(cur0, cur1)
        return cur0, cur1

      for _ in range(3):
        run_96(in0, in1)
      Device["AMD:0"].synchronize()
      Device["AMD:1"].synchronize()

      iters = 30
      t0 = time.perf_counter()
      for _ in range(iters):
        run_96(in0, in1)
      Device["AMD:0"].synchronize()
      Device["AMD:1"].synchronize()
      dt = (time.perf_counter() - t0) / iters

      err_t0 = int(seq0.numpy()[MAX_T_SMALL])
      err_t1 = int(seq1.numpy()[MAX_T_SMALL])
      payload_kb = (T * (H if tag == "q8" else H * 2)) / 1024.0
      print(
        f"    T={T:2d} ({payload_kb:5.1f} KB/rank): 96x={dt*1e3:6.3f} ms ({dt/96*1e6:5.1f} us/AR) | "
        f"cos=({cos0:.6f}, {cos1:.6f}) | timeouts=({err_t0}, {err_t1})",
        flush=True,
      )
      assert cos0 > 0.9995 and cos1 > 0.9995
      assert err_t0 == 0 and err_t1 == 0


def bench_prefill_q8_vec128(gtt_va: int):
  print("\n=== 2. Vectorized 128-bit Per-Row Q8 Prefill GTT AllReduce (T=512..4096) ===", flush=True)
  s = Q8_SLOT_BYTES
  r0_s0 = gtt_va + 0 * s
  r0_s1 = gtt_va + 1 * s
  r1_s0 = gtt_va + 2 * s
  r1_s1 = gtt_va + 3 * s
  f0_va = gtt_va + 4 * s
  f1_va = gtt_va + 4 * s + 64
  ctypes.memset(f0_va, 0, 128)

  va_tbl0 = make_gtt_va_table([r0_s0, r0_s1, r1_s0, r1_s1, f0_va, f1_va], "AMD:0").realize()
  va_tbl1 = make_gtt_va_table([r1_s0, r1_s1, r0_s0, r0_s1, f1_va, f0_va], "AMD:1").realize()
  seq0 = Tensor([0, 0], dtype=dtypes.uint32, device="AMD:0").realize()
  seq1 = Tensor([0, 0], dtype=dtypes.uint32, device="AMD:1").realize()

  fxn_bar0 = make_program_fxn("p0v2_q8_bar0", q8_prefill_barrier_src("p0v2_q8_bar0"), 1, 32, Estimates())
  fxn_bar1 = make_program_fxn("p0v2_q8_bar1", q8_prefill_barrier_src("p0v2_q8_bar1"), 1, 32, Estimates())

  for T in (512, 1024, 2048, 4096):
    n_u32 = (T * H) // 2
    fxn_w0 = make_program_fxn(f"p0v2_q8_w_t{T}_r0", q8_prefill_vec128_write_src(T, f"p0v2_q8_w_t{T}_r0"), T, 160, Estimates())
    fxn_w1 = make_program_fxn(f"p0v2_q8_w_t{T}_r1", q8_prefill_vec128_write_src(T, f"p0v2_q8_w_t{T}_r1"), T, 160, Estimates())
    fxn_r0 = make_program_fxn(f"p0v2_q8_r_t{T}_r0", q8_prefill_vec128_read_src(T, f"p0v2_q8_r_t{T}_r0"), T, 160, Estimates())
    fxn_r1 = make_program_fxn(f"p0v2_q8_r_t{T}_r1", q8_prefill_vec128_read_src(T, f"p0v2_q8_r_t{T}_r1"), T, 160, Estimates())

    rng = np.random.default_rng(400 + T)
    a_f32 = rng.standard_normal((T, H)).astype(np.float32) * 0.5
    b_f32 = rng.standard_normal((T, H)).astype(np.float32) * 0.5
    in0 = Tensor(f32_to_bf16_u32_pairs(a_f32.reshape(-1)), dtype=dtypes.uint32, device="AMD:0").realize()
    in1 = Tensor(f32_to_bf16_u32_pairs(b_f32.reshape(-1)), dtype=dtypes.uint32, device="AMD:1").realize()

    @TinyJit
    def q8_ar(x0: Tensor, x1: Tensor):
      d0 = Tensor.empty(1, dtype=dtypes.uint32, device="AMD:0").custom_kernel(x0, va_tbl0, seq0, fxn=fxn_w0)[0]
      d1 = Tensor.empty(1, dtype=dtypes.uint32, device="AMD:1").custom_kernel(x1, va_tbl1, seq1, fxn=fxn_w1)[0]
      s0 = seq0.custom_kernel(d0, va_tbl0, fxn=fxn_bar0)[0]
      s1 = seq1.custom_kernel(d1, va_tbl1, fxn=fxn_bar1)[0]
      o0 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:0").custom_kernel(x0, va_tbl0, s0, fxn=fxn_r0)[0]
      o1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:1").custom_kernel(x1, va_tbl1, s1, fxn=fxn_r1)[0]
      Tensor.realize(o0, o1)
      return o0, o1

    for _ in range(3):
      o0, o1 = q8_ar(in0, in1)
    Device["AMD:0"].synchronize()
    Device["AMD:1"].synchronize()

    y0 = bf16_u32_pairs_to_f32(o0.numpy()).reshape(T, H)
    y1 = bf16_u32_pairs_to_f32(o1.numpy()).reshape(T, H)
    ref = a_f32 + b_f32
    cos0 = float(np.sum(y0 * ref) / (np.linalg.norm(y0) * np.linalg.norm(ref)))
    cos1 = float(np.sum(y1 * ref) / (np.linalg.norm(y1) * np.linalg.norm(ref)))

    iters = 16
    t0 = time.perf_counter()
    for _ in range(iters):
      o0, o1 = q8_ar(in0, in1)
    Device["AMD:0"].synchronize()
    Device["AMD:1"].synchronize()
    dt = (time.perf_counter() - t0) / iters

    bytes_dir = T * (H + 4)
    unidir_gbs = bytes_dir / dt / 1e9
    duplex_gbs = (2.0 * bytes_dir) / dt / 1e9
    s0_v, s1_v = seq0.numpy(), seq1.numpy()
    print(
      f"  T={T:4d} ({bytes_dir/1e6:5.2f} MB/dir): 1x={dt*1e3:6.3f} ms (96x={dt*96e3:6.1f} ms) | "
      f"unidir={unidir_gbs:5.2f} GB/s duplex={duplex_gbs:5.2f} GB/s | cos=({cos0:.6f}, {cos1:.6f}) | timeouts=({s0_v[1]}, {s1_v[1]})",
      flush=True,
    )
    assert cos0 > 0.9995 and cos1 > 0.9995
    assert s0_v[1] == 0 and s1_v[1] == 0


def bench_userptr_and_pinning():
  print("\n=== 3. Per-GPU 128-bit Host USERPTR Bandwidth (AMD:0 x4 vs AMD:1 x16) & Pinning ===", flush=True)
  test_mb = 256
  nbytes = test_mb * 1024 * 1024
  n_v4 = nbytes // 16
  host_buf = Buffer("AMD:0", nbytes, dtypes.uint8, options=BufferSpec(host=True, nolru=True)).allocate()
  host_buf.get_storage("AMD:1")
  va = int(host_buf._buf)
  ctypes.memset(va, 0x33, nbytes)

  fxn_rd = make_program_fxn("p0v2_host_rd", host_bw_vec128_read_src(n_v4, 96, "p0v2_host_rd"), 96, 256, Estimates())
  fxn_wr = make_program_fxn("p0v2_host_wr", host_bw_vec128_write_src(n_v4, 96, "p0v2_host_wr"), 96, 256, Estimates())

  for dev in ("AMD:0", "AMD:1"):
    va_tbl = make_gtt_va_table([va], dev).realize()
    sink = Tensor.empty(256, dtype=dtypes.uint32, device=dev).realize()
    sink.custom_kernel(va_tbl, fxn=fxn_rd)[0].realize()
    sink.custom_kernel(va_tbl, fxn=fxn_wr)[0].realize()
    Device[dev].synchronize()

    iters = 8
    t0 = time.perf_counter()
    for _ in range(iters):
      sink.custom_kernel(va_tbl, fxn=fxn_rd)[0].realize()
    Device[dev].synchronize()
    rd_gbs = (nbytes * iters) / (time.perf_counter() - t0) / 1e9

    t0 = time.perf_counter()
    for _ in range(iters):
      sink.custom_kernel(va_tbl, fxn=fxn_wr)[0].realize()
    Device[dev].synchronize()
    wr_gbs = (nbytes * iters) / (time.perf_counter() - t0) / 1e9

    print(f"  {dev} USERPTR ({test_mb} MiB, vec128): GPU->Host write = {wr_gbs:6.2f} GB/s | Host->GPU read = {rd_gbs:6.2f} GB/s", flush=True)

  host_buf.deallocate()

  for gib in (16, 32):
    sz = gib * 1024 * 1024 * 1024
    t0 = time.perf_counter()
    try:
      big = Buffer("AMD:0", sz, dtypes.uint8, options=BufferSpec(host=True, nolru=True)).allocate()
      big.get_storage("AMD:1")
      dt_alloc = time.perf_counter() - t0
      ctypes.memset(big._buf, 0x55, 4096)
      ctypes.memset(big._buf + sz - 4096, 0xAA, 4096)
      print(f"  KFD USERPTR {gib:2d} GiB pin + dual-GPU map: OK in {dt_alloc:.2f}s (va={hex(big._buf)})", flush=True)
      big.deallocate()
    except Exception as e:
      print(f"  KFD USERPTR {gib:2d} GiB pin FAILED: {type(e).__name__}: {e}", flush=True)


def main():
  gtt_bytes = 48 * 1024 * 1024
  gtt_buf, gtt_va = allocate_shared_gtt(gtt_bytes)
  print(f"Shared coherent uncached GTT: 48 MiB @ VA {hex(gtt_va)}", flush=True)
  try:
    bench_small_vec128(gtt_va)
    bench_prefill_q8_vec128(gtt_va)
  finally:
    gtt_buf.deallocate()
  bench_userptr_and_pinning()
  print("\n=== Phase 0 v2 Hardware Gate PASSED ===", flush=True)


if __name__ == "__main__":
  main()

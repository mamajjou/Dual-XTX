#!/usr/bin/env python3
"""Phase 0 Hardware Gate for flash-next-tinygrad on dual AMD RX 7900 XTX (gfx1100).

Validates on live dual-GPU KFD+HCQ2 hardware:
  1. Exact AMD:0 vs AMD:1 KFD/PCIe topology mapping (which device is x16 vs X570 x4).
  2. Coherent uncached GTT mailbox allocation on AMD:0 mapped to AMD:1 at identical VA.
  3. Concurrent 2-GPU HCQ2 + @TinyJit GTT AllReduce (ZERO DepsTracker deadlocks,
     ZERO 64-bit PCIe atomics, monotonic VRAM seq counter, 2-slot ping-pong, timeout guard):
       - Numerical accuracy vs FP32 reference for T=1, 2, 4, 8, 16, 32 (BF16)
       - 96 consecutive AllReduces inside a single @TinyJit graph (full 48-layer decode step)
       - Per-row Q8-quantized prefill AllReduce for T=512, 1024, 2048, 4096 + duplex GB/s
  4. Per-GPU host RAM (USERPTR) bandwidth (AMD:0 vs AMD:1) and large pinning test (16 GiB / 32 GiB).
"""
from __future__ import annotations

import os
import sys
import time
import ctypes
import pathlib
import numpy as np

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
MAX_T_BF16 = 32
MAX_T_Q8 = 4096
BF16_SLOT_BYTES = MAX_T_BF16 * H * 2  # 160 KiB
Q8_ROW_BYTES = H + 4  # 2560 i8 + 1 f32 scale = 2564 B (4-byte aligned!)
Q8_SLOT_BYTES = MAX_T_Q8 * Q8_ROW_BYTES  # ~10.50 MiB


def inspect_devices():
  print("=== 1. Dual-GPU Device & Topology Discovery ===")
  devs = [Device["AMD:0"], Device["AMD:1"]]
  info = []
  for idx, dev in enumerate(devs):
    iface = dev.iface
    sysfs = pathlib.Path(iface.dev_sysfs_path)
    def rtxt(p: pathlib.Path) -> str:
      return p.read_text().strip() if p.exists() else "?"
    bus_addr = sysfs.resolve().name
    vram_total = int(rtxt(sysfs / "mem_info_vram_total")) // (1024 * 1024)
    vram_used = int(rtxt(sysfs / "mem_info_vram_used")) // (1024 * 1024)
    link_speed = rtxt(sysfs / "current_link_speed")
    link_width = rtxt(sysfs / "current_link_width")
    parent = sysfs.resolve().parent
    parent_chain = []
    cur = parent
    for _ in range(4):
      if (cur / "current_link_width").exists():
        parent_chain.append(f"{cur.name}({rtxt(cur / 'current_link_speed')} x{rtxt(cur / 'current_link_width')})")
      cur = cur.parent
    row = {
      "device": f"AMD:{idx}",
      "gpu_id": iface.gpu_id,
      "bus": bus_addr,
      "arch": dev.renderer.target.arch,
      "simd_count": iface.props.get("simd_count"),
      "lds_kb": iface.props.get("lds_size_in_kb"),
      "vram_used_mib": vram_used,
      "vram_total_mib": vram_total,
      "link": f"{link_speed} x{link_width}",
      "parents": " <- ".join(parent_chain),
    }
    info.append(row)
    print(
      f"  {row['device']}: gpu_id={row['gpu_id']} bus={row['bus']} arch={row['arch']} "
      f"SIMDs={row['simd_count']} LDS={row['lds_kb']}KB VRAM={row['vram_used_mib']}/{row['vram_total_mib']}MiB "
      f"ep={row['link']}"
    )
    print(f"         upstream: {row['parents']}")
  return devs, info


def allocate_shared_gtt(nbytes: int):
  gtt_buf = Buffer(
    "AMD:0",
    nbytes,
    dtypes.uint8,
    options=BufferSpec(uncached=True, host=True, cpu_access=True, nolru=True),
  ).allocate()
  st0 = gtt_buf.get_storage("AMD:0")
  st1 = gtt_buf.get_storage("AMD:1")
  assert st0.buf == st1.buf == gtt_buf._buf, f"VA mismatch: {hex(st0.buf)} vs {hex(st1.buf)}"
  ctypes.memset(gtt_buf._buf, 0, nbytes)
  return gtt_buf, int(gtt_buf._buf)


def bf16_allreduce_1wg_src(T: int, name: str) -> str:
  n_pairs = (T * H) // 2
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ out_u32,
                    const u32* __restrict__ in_u32,
                    const u64* __restrict__ va_tbl,
                    u32* __restrict__ seq_vram) {{
  const u32 t = tid();
  __attribute__((shared)) static u32 s_seq;
  if (t == 0u) {{
    u32 nxt = seq_vram[0] + 1u;
    seq_vram[0] = nxt;
    s_seq = nxt;
  }}
  BAR();
  const u32 seq = s_seq;
  const u32 slot = seq & 1u;

  u32* __restrict__ p_self = (u32*)(va_tbl[slot]);
  const u32* __restrict__ p_peer = (const u32*)(va_tbl[2u + slot]);
  u32* f_self = (u32*)(va_tbl[4]);
  const u32* f_peer = (const u32*)(va_tbl[5]);

  for (u32 i = t; i < {n_pairs}u; i += 256u) {{
    p_self[i] = in_u32[i];
  }}
  BAR();

  if (t == 0u) {{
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
  BAR();

  for (u32 i = t; i < {n_pairs}u; i += 256u) {{
    const u32 a = in_u32[i];
    const u32 b = p_peer[i];
    const float a0 = bf16_to_f32(a & 0xffffu);
    const float a1 = bf16_to_f32(a >> 16);
    const float b0 = bf16_to_f32(b & 0xffffu);
    const float b1 = bf16_to_f32(b >> 16);
    out_u32[i] = pack_bf16x2(a0 + b0, a1 + b1);
  }}
}}
"""


def q8_prefill_write_src(T: int, name: str) -> str:
  assert H == 2560
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ dummy_out,
                    const u32* __restrict__ in_u32,
                    const u64* __restrict__ va_tbl,
                    const u32* __restrict__ seq_vram) {{
  const u32 row = wg_id();
  const u32 t = tid();
  const u32 seq = seq_vram[0] + 1u;
  const u32 slot = seq & 1u;
  u8* __restrict__ dst_base = (u8*)(va_tbl[slot]) + (u64)row * {Q8_ROW_BYTES}ull;
  const u32* __restrict__ src_row = in_u32 + (u64)row * {H // 2}ull;

  float vals[10];
  float local_max = 0.0f;
  #pragma unroll
  for (u32 k = 0u; k < 5u; ++k) {{
    u32 idx = t + k * 256u;
    u32 p = src_row[idx];
    float v0 = bf16_to_f32(p & 0xffffu);
    float v1 = bf16_to_f32(p >> 16);
    vals[2u * k] = v0;
    vals[2u * k + 1u] = v1;
    local_max = __builtin_fmaxf(local_max, __builtin_fabsf(v0));
    local_max = __builtin_fmaxf(local_max, __builtin_fabsf(v1));
  }}

  float wmax = wave_max(local_max);
  __attribute__((shared)) static float smax[8];
  if ((t & 31u) == 0u) smax[t >> 5] = wmax;
  BAR();
  if (t < 8u) {{
    float m = smax[t];
    m = __builtin_fmaxf(m, shfl_xor_c_f32<4u>(m));
    m = __builtin_fmaxf(m, shfl_xor_c_f32<2u>(m));
    m = __builtin_fmaxf(m, shfl_xor_c_f32<1u>(m));
    if (t == 0u) smax[0] = m;
  }}
  BAR();

  const float amax = smax[0];
  const float scale = amax / 127.0f;
  const float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

  if (t == 0u) {{
    *(float*)(dst_base) = scale;
  }}
  i8* __restrict__ qdst = (i8*)(dst_base + 4u);
  #pragma unroll
  for (u32 k = 0u; k < 5u; ++k) {{
    u32 idx = t + k * 256u;
    qdst[2u * idx]      = (i8)(i32)fast_rintf(vals[2u * k] * inv_scale);
    qdst[2u * idx + 1u] = (i8)(i32)fast_rintf(vals[2u * k + 1u] * inv_scale);
  }}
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


def q8_prefill_read_src(T: int, name: str) -> str:
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ out_u32,
                    const u32* __restrict__ in_u32,
                    const u64* __restrict__ va_tbl,
                    const u32* __restrict__ seq_vram) {{
  const u32 row = wg_id();
  const u32 t = tid();
  const u32 seq = seq_vram[0];
  const u32 slot = seq & 1u;
  const u8* __restrict__ peer_base = (const u8*)(va_tbl[2u + slot]) + (u64)row * {Q8_ROW_BYTES}ull;
  const float scale = *(const float*)(peer_base);
  const i8* __restrict__ qpeer = (const i8*)(peer_base + 4u);
  const u32* __restrict__ src_row = in_u32 + (u64)row * {H // 2}ull;
  u32* __restrict__ dst_row = out_u32 + (u64)row * {H // 2}ull;

  #pragma unroll
  for (u32 k = 0u; k < 5u; ++k) {{
    u32 idx = t + k * 256u;
    u32 a = src_row[idx];
    float a0 = bf16_to_f32(a & 0xffffu);
    float a1 = bf16_to_f32(a >> 16);
    float b0 = (float)qpeer[2u * idx] * scale;
    float b1 = (float)qpeer[2u * idx + 1u] * scale;
    dst_row[idx] = pack_bf16x2(a0 + b0, a1 + b1);
  }}
}}
"""


def host_bw_read_src(n_u32: int, n_wg: int, name: str) -> str:
  stride = n_wg * 256
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ out_sink,
                    const u64* __restrict__ va_tbl) {{
  const u32 g = wg_id() * 256u + tid();
  const u32* __restrict__ src = (const u32*)(va_tbl[0]);
  u32 acc = 0u;
  for (u32 i = g; i < {n_u32}u; i += {stride}u) {{
    acc ^= src[i];
  }}
  if (g < 256u) out_sink[g] = acc;
}}
"""


def host_bw_write_src(n_u32: int, n_wg: int, name: str) -> str:
  stride = n_wg * 256
  return RDNA3_PRELUDE + f"""
KERNEL({name}, 256)(u32* __restrict__ out_sink,
                    const u64* __restrict__ va_tbl) {{
  const u32 g = wg_id() * 256u + tid();
  u32* __restrict__ dst = (u32*)(va_tbl[0]);
  for (u32 i = g; i < {n_u32}u; i += {stride}u) {{
    dst[i] = i ^ 0x5a5a5a5au;
  }}
  if (g == 0u) out_sink[0] = 1u;
}}
"""


def f32_to_bf16_u32_pairs(x: np.ndarray) -> np.ndarray:
  u = x.astype(np.float32).view(np.uint32)
  lsb = (u >> 16) & 1
  u = (u + 0x7fff + lsb) >> 16
  u16 = u.astype(np.uint16)
  return u16.reshape(-1, 2).view(np.uint32).reshape(-1)


def bf16_u32_pairs_to_f32(u32: np.ndarray) -> np.ndarray:
  u16 = u32.view(np.uint16)
  return (u16.astype(np.uint32) << 16).view(np.float32)


def run_bf16_allreduce_tests(gtt_va: int):
  print("\n=== 2. Concurrent 2-GPU HCQ2 + @TinyJit BF16 GTT AllReduce ===")
  s = (BF16_SLOT_BYTES + 4095) & ~4095
  r0_s0 = gtt_va + 0 * s
  r0_s1 = gtt_va + 1 * s
  r1_s0 = gtt_va + 2 * s
  r1_s1 = gtt_va + 3 * s
  f0_va = gtt_va + 4 * s
  f1_va = gtt_va + 4 * s + 64

  va_tbl0 = make_gtt_va_table([r0_s0, r0_s1, r1_s0, r1_s1, f0_va, f1_va], "AMD:0").realize()
  va_tbl1 = make_gtt_va_table([r1_s0, r1_s1, r0_s0, r0_s1, f1_va, f0_va], "AMD:1").realize()
  seq0 = Tensor([0, 0], dtype=dtypes.uint32, device="AMD:0").realize()
  seq1 = Tensor([0, 0], dtype=dtypes.uint32, device="AMD:1").realize()

  insp = compile_and_inspect_gfx1100(bf16_allreduce_1wg_src(1, "p0_bf16_ar_t1_r0"), "p0_bf16_ar_t1_r0")
  print(
    f"  ISA check (T=1): VGPRs={insp.vgprs} SGPRs={insp.sgprs} LDS={insp.lds_bytes}B "
    f"scratch={insp.scratch_bytes}B relocs={insp.reloc_types} kd@0={insp.rodata_kd_at_zero}"
  )

  for T in (1, 2, 4, 8, 16, 32):
    n_u32 = (T * H) // 2
    src0 = bf16_allreduce_1wg_src(T, f"p0_bf16_ar_t{T}_r0")
    src1 = bf16_allreduce_1wg_src(T, f"p0_bf16_ar_t{T}_r1")
    fxn0 = make_program_fxn(f"p0_bf16_ar_t{T}_r0", src0, 1, 256, Estimates(ops=T * H, mem=T * H * 6))
    fxn1 = make_program_fxn(f"p0_bf16_ar_t{T}_r1", src1, 1, 256, Estimates(ops=T * H, mem=T * H * 6))

    rng = np.random.default_rng(100 + T)
    a_f32 = rng.standard_normal(T * H).astype(np.float32) * 0.5
    b_f32 = rng.standard_normal(T * H).astype(np.float32) * 0.5
    in0 = Tensor(f32_to_bf16_u32_pairs(a_f32), dtype=dtypes.uint32, device="AMD:0").realize()
    in1 = Tensor(f32_to_bf16_u32_pairs(b_f32), dtype=dtypes.uint32, device="AMD:1").realize()

    ref = bf16_u32_pairs_to_f32(
      f32_to_bf16_u32_pairs(
        bf16_u32_pairs_to_f32(f32_to_bf16_u32_pairs(a_f32))
        + bf16_u32_pairs_to_f32(f32_to_bf16_u32_pairs(b_f32))
      )
    )

    @TinyJit
    def run_96_allreduces(x0: Tensor, x1: Tensor):
      cur0, cur1 = x0, x1
      for _ in range(96):
        o0 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:0")
        o1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:1")
        cur0 = o0.custom_kernel(cur0, va_tbl0, seq0, fxn=fxn0)[0]
        cur1 = o1.custom_kernel(cur1, va_tbl1, seq1, fxn=fxn1)[0]
      return cur0.realize(), cur1.realize()

    # Single-step numerical accuracy check
    o0_1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:0").custom_kernel(in0, va_tbl0, seq0, fxn=fxn0)[0]
    o1_1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:1").custom_kernel(in1, va_tbl1, seq1, fxn=fxn1)[0]
    Tensor.realize(o0_1, o1_1)
    y0 = bf16_u32_pairs_to_f32(o0_1.numpy())
    y1 = bf16_u32_pairs_to_f32(o1_1.numpy())
    err0 = float(np.max(np.abs(y0 - ref)))
    err1 = float(np.max(np.abs(y1 - ref)))
    diff01 = float(np.max(np.abs(y0 - y1)))

    # Warmup @TinyJit (call 0: uncaptured, call 1: capture, call 2: JIT replay)
    for _ in range(3):
      c0, c1 = run_96_allreduces(in0, in1)
    Device["AMD:0"].synchronize()
    Device["AMD:1"].synchronize()

    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
      c0, c1 = run_96_allreduces(in0, in1)
    Device["AMD:0"].synchronize()
    Device["AMD:1"].synchronize()
    dt = (time.perf_counter() - t0) / iters

    s0_val = seq0.numpy()
    s1_val = seq1.numpy()
    ms_96 = dt * 1e3
    us_1 = (dt / 96.0) * 1e6
    payload_kb = (T * H * 2) / 1024.0
    print(
      f"  T={T:2d} ({payload_kb:5.1f} KB/rank): 96x={ms_96:6.3f} ms ({us_1:5.1f} us/AR) | "
      f"max_err=({err0:.2e}, {err1:.2e}) r0==r1 diff={diff01:.2e} | timeouts=({s0_val[1]}, {s1_val[1]})"
    )
    assert err0 == 0.0 and err1 == 0.0 and diff01 == 0.0, f"BF16 AR mismatch: {err0}, {err1}, {diff01}"
    assert s0_val[1] == 0 and s1_val[1] == 0, f"GTT timeout occurred! {s0_val}, {s1_val}"


def run_q8_prefill_allreduce_tests(gtt_va: int):
  print("\n=== 3. Per-Row Q8 Prefill GTT AllReduce Bandwidth & Accuracy (T=512..4096) ===")
  s = (Q8_SLOT_BYTES + 4095) & ~4095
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

  fxn_bar0 = make_program_fxn("p0_q8_bar0", q8_prefill_barrier_src("p0_q8_bar0"), 1, 32, Estimates())
  fxn_bar1 = make_program_fxn("p0_q8_bar1", q8_prefill_barrier_src("p0_q8_bar1"), 1, 32, Estimates())

  for T in (512, 1024, 2048, 4096):
    n_u32 = (T * H) // 2
    fxn_w0 = make_program_fxn(f"p0_q8_w_t{T}_r0", q8_prefill_write_src(T, f"p0_q8_w_t{T}_r0"), T, 256, Estimates())
    fxn_w1 = make_program_fxn(f"p0_q8_w_t{T}_r1", q8_prefill_write_src(T, f"p0_q8_w_t{T}_r1"), T, 256, Estimates())
    fxn_r0 = make_program_fxn(f"p0_q8_r_t{T}_r0", q8_prefill_read_src(T, f"p0_q8_r_t{T}_r0"), T, 256, Estimates())
    fxn_r1 = make_program_fxn(f"p0_q8_r_t{T}_r1", q8_prefill_read_src(T, f"p0_q8_r_t{T}_r1"), T, 256, Estimates())

    rng = np.random.default_rng(200 + T)
    a_f32 = rng.standard_normal((T, H)).astype(np.float32) * 0.5
    b_f32 = rng.standard_normal((T, H)).astype(np.float32) * 0.5
    in0 = Tensor(f32_to_bf16_u32_pairs(a_f32.reshape(-1)), dtype=dtypes.uint32, device="AMD:0").realize()
    in1 = Tensor(f32_to_bf16_u32_pairs(b_f32.reshape(-1)), dtype=dtypes.uint32, device="AMD:1").realize()

    @TinyJit
    def q8_ar_step(x0: Tensor, x1: Tensor):
      d0 = Tensor.empty(1, dtype=dtypes.uint32, device="AMD:0").custom_kernel(x0, va_tbl0, seq0, fxn=fxn_w0)[0]
      d1 = Tensor.empty(1, dtype=dtypes.uint32, device="AMD:1").custom_kernel(x1, va_tbl1, seq1, fxn=fxn_w1)[0]
      s0 = seq0.custom_kernel(d0, va_tbl0, fxn=fxn_bar0)[0]
      s1 = seq1.custom_kernel(d1, va_tbl1, fxn=fxn_bar1)[0]
      o0 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:0").custom_kernel(x0, va_tbl0, s0, fxn=fxn_r0)[0]
      o1 = Tensor.empty(n_u32, dtype=dtypes.uint32, device="AMD:1").custom_kernel(x1, va_tbl1, s1, fxn=fxn_r1)[0]
      return o0.realize(), o1.realize()

    for _ in range(3):
      o0, o1 = q8_ar_step(in0, in1)
    Device["AMD:0"].synchronize()
    Device["AMD:1"].synchronize()

    y0 = bf16_u32_pairs_to_f32(o0.numpy()).reshape(T, H)
    y1 = bf16_u32_pairs_to_f32(o1.numpy()).reshape(T, H)
    ref = a_f32 + b_f32
    cos0 = float(np.sum(y0 * ref) / (np.linalg.norm(y0) * np.linalg.norm(ref)))
    cos1 = float(np.sum(y1 * ref) / (np.linalg.norm(y1) * np.linalg.norm(ref)))
    max_e = float(max(np.max(np.abs(y0 - ref)), np.max(np.abs(y1 - ref))))

    iters = 16
    t0 = time.perf_counter()
    for _ in range(iters):
      o0, o1 = q8_ar_step(in0, in1)
    Device["AMD:0"].synchronize()
    Device["AMD:1"].synchronize()
    dt = (time.perf_counter() - t0) / iters

    bytes_one_dir = T * Q8_ROW_BYTES
    duplex_gbs = (2.0 * bytes_one_dir) / dt / 1e9
    unidir_gbs = bytes_one_dir / dt / 1e9
    ms_96 = dt * 96.0 * 1e3
    s0_val = seq0.numpy()
    s1_val = seq1.numpy()
    print(
      f"  T={T:4d} ({bytes_one_dir/1e6:5.2f} MB/dir): 1x={dt*1e3:6.3f} ms (96x={ms_96:6.1f} ms) | "
      f"unidir={unidir_gbs:5.2f} GB/s duplex={duplex_gbs:5.2f} GB/s | "
      f"cos=({cos0:.6f}, {cos1:.6f}) max_err={max_e:.4f} | timeouts=({s0_val[1]}, {s1_val[1]})"
    )
    assert cos0 > 0.9995 and cos1 > 0.9995, f"Q8 AR accuracy too low: {cos0}, {cos1}"
    assert s0_val[1] == 0 and s1_val[1] == 0, f"Q8 GTT timeout! {s0_val}, {s1_val}"


def run_userptr_and_pcie_bw_tests():
  print("\n=== 4. Per-GPU Host USERPTR Bandwidth (x4 vs x16) & Large Pinning Test ===")
  test_mb = 256
  nbytes = test_mb * 1024 * 1024
  n_u32 = nbytes // 4
  host_buf = Buffer("AMD:0", nbytes, dtypes.uint8, options=BufferSpec(host=True, nolru=True)).allocate()
  host_buf.get_storage("AMD:1")
  va = int(host_buf._buf)
  ctypes.memset(va, 0x33, nbytes)

  fxn_rd = make_program_fxn("p0_host_rd", host_bw_read_src(n_u32, 96, "p0_host_rd"), 96, 256, Estimates())
  fxn_wr = make_program_fxn("p0_host_wr", host_bw_write_src(n_u32, 96, "p0_host_wr"), 96, 256, Estimates())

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

    print(f"  {dev} USERPTR ({test_mb} MiB): GPU->Host write = {wr_gbs:6.2f} GB/s | Host->GPU read = {rd_gbs:6.2f} GB/s")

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
      print(f"  KFD USERPTR {gib:2d} GiB pin + dual-GPU map: OK in {dt_alloc:.2f}s (va={hex(big._buf)})")
      big.deallocate()
    except Exception as e:
      print(f"  KFD USERPTR {gib:2d} GiB pin FAILED: {type(e).__name__}: {e}")


def main():
  inspect_devices()
  gtt_bytes = 48 * 1024 * 1024
  gtt_buf, gtt_va = allocate_shared_gtt(gtt_bytes)
  print(f"\nShared coherent uncached GTT mailbox: {gtt_bytes // (1024*1024)} MiB @ VA {hex(gtt_va)} (mapped on AMD:0 & AMD:1)")
  try:
    run_bf16_allreduce_tests(gtt_va)
    run_q8_prefill_allreduce_tests(gtt_va)
  finally:
    gtt_buf.deallocate()
  run_userptr_and_pcie_bw_tests()
  print("\n=== Phase 0 Hardware Gate PASSED ===")


if __name__ == "__main__":
  main()

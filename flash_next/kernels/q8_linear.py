"""RDNA3 (gfx1100) direct raw-Q8_0 linear, INT8 WMMA prefill, Q8_1 quant, and vocab-sharded LM head kernels.

All linear kernels consume raw GGUF Q8_0 weights (34 bytes per 32 weights: f16 d + i8 qs[32]) directly
with ZERO FP16 dequant buffer and ZERO duplicate packed weight copy, paired with GGUF block_q8_1
activations (36 bytes per 32 elements: f16 d, f16 s, i8 qs[32]).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.renderer import Estimates

from flash_next.kernels.compiler import (
  DEFAULT_ARCH,
  RDNA3_PRELUDE,
  get_device_arch,
  make_program_fxn,
)


Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34
Q8_1_BLOCK_ELEMS = 32
Q8_1_BLOCK_BYTES = 36


# Shared Q8 device helpers preserving global address-space provenance (0 flat_load)
_Q8_EXTRA_DEV = r"""
DEV u32 q8_ld_u16_g(const u8* p) {
  const u64 off = (u64)p & 3ull;
  const u32 v = ld_u32(p - off);
  return (v >> (off * 8u)) & 0xffffu;
}
DEV bool q8_cand_better(float va, i32 ia, float vb, i32 ib) {
  if (ia < 0) return false;
  if (ib < 0) return true;
  return (va > vb) || (va == vb && ia < ib);
}
// First-K=16 INT8 WMMA with inline zero accumulator (eliminates 8 persistent zero VGPRs on gfx1100)
DEV i32x8 wmma_i8_i32_zero(i32x4 a, i32x4 b) {
  i32x8 c;
  __asm__("v_wmma_i32_16x16x16_iu8 %0, %1, %2, 0 neg_lo:[1,1,0]"
    : "=v"(c) : "v"(a), "v"(b));
  return c;
}
"""

_Q8_HEADER = RDNA3_PRELUDE + _Q8_EXTRA_DEV


# -----------------------------------------------------------------------------
# 1. FP32 / BF16 -> GGUF block_q8_1 (36 bytes / 32 elements) quantization
# -----------------------------------------------------------------------------

def quantize_f32_to_q8_1_src(T: int, K: int, name: str = "quantize_f32_to_q8_1") -> str:
  assert K % 32 == 0 and T >= 1
  NB = K // 32
  TOTAL_BLKS = T * NB
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(u8* __restrict__ yq, const float* __restrict__ x) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 blk = wg_id() * 8u + wave;
  if (blk >= {TOTAL_BLKS}u) return;
  const float xi = x[(u64)blk * 32ull + lane];
  q8_1_store_lane(xi, yq + (u64)blk * 36ull, lane);
}}
"""


def quantize_bf16_to_q8_1_src(T: int, K: int, name: str = "quantize_bf16_to_q8_1") -> str:
  assert K % 32 == 0 and T >= 1
  NB = K // 32
  TOTAL_BLKS = T * NB
  return _Q8_HEADER + rf"""
KERNEL({name}, 256)(u8* __restrict__ yq, const u8* __restrict__ x_bf16) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 blk = wg_id() * 8u + wave;
  if (blk >= {TOTAL_BLKS}u) return;
  const float xi = bf16_to_f32(q8_ld_u16_g(x_bf16 + ((u64)blk * 32ull + lane) * 2ull));
  q8_1_store_lane(xi, yq + (u64)blk * 36ull, lane);
}}
"""


def quantize_f32_to_q8_1(x: Tensor, T: int, K: int) -> Tensor:
  """Quantize FP32 [T, K] -> raw GGUF block_q8_1 uint8 [T, (K // 32) * 36]."""
  assert K % 32 == 0
  dev, arch = x.device, get_device_arch(x.device)
  nb = K // 32
  n_wg = (T * nb + 7) // 8
  name = f"quantize_f32_to_q8_1_t{T}_k{K}"
  src = quantize_f32_to_q8_1_src(T, K, name=name)
  out = Tensor.empty(T * nb * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  est = Estimates(ops=T * K * 4, mem=T * K * 4 + T * nb * Q8_1_BLOCK_BYTES)
  res = out.custom_kernel(x.reshape(-1), fxn=make_program_fxn(name, src, n_wg, 256, est, arch))[0]
  return res.reshape(T, nb * Q8_1_BLOCK_BYTES)


def quantize_bf16_to_q8_1(x_bf16: Tensor, T: int, K: int) -> Tensor:
  """Quantize BF16 (u16/u8 bytes) [T, K] -> raw GGUF block_q8_1 uint8 [T, (K // 32) * 36]."""
  assert K % 32 == 0
  dev, arch = x_bf16.device, get_device_arch(x_bf16.device)
  nb = K // 32
  n_wg = (T * nb + 7) // 8
  name = f"quantize_bf16_to_q8_1_t{T}_k{K}"
  src = quantize_bf16_to_q8_1_src(T, K, name=name)
  out = Tensor.empty(T * nb * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
  est = Estimates(ops=T * K * 4, mem=T * K * 2 + T * nb * Q8_1_BLOCK_BYTES)
  res = out.custom_kernel(x_bf16.reshape(-1), fxn=make_program_fxn(name, src, n_wg, 256, est, arch))[0]
  return res.reshape(T, nb * Q8_1_BLOCK_BYTES)


# -----------------------------------------------------------------------------
# 2. Unified In-Place Raw Q8_0 Decode GEMV (T=1..16) with optional epilogue
# -----------------------------------------------------------------------------

def _gemv_rows_per_wave(N: int, T: int, write_gtt_mbox: bool) -> int:
  if write_gtt_mbox:
    return 2
  if T == 1 and N >= 256:
    return 2
  if T <= 16 and N >= 512:
    return 2
  return 1


def q8_gemv_t_src(
  N: int,
  K: int,
  T: int,
  *,
  has_bias: bool = False,
  has_residual: bool = False,
  write_gtt_mbox: bool = False,
  call_id: int = 0,
  name: str = "q8_gemv_t",
) -> str:
  assert K % 32 == 0 and 1 <= T <= 16 and N >= 1
  if write_gtt_mbox:
    assert N % 2 == 0, "GTT BF16 pair epilogue requires even N"
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  WG = 256
  NW = WG // 32
  R = _gemv_rows_per_wave(N, T, write_gtt_mbox)

  extra_params: List[str] = []
  if has_bias:
    extra_params.append("const float* __restrict__ bias")
  if has_residual:
    extra_params.append("const float* __restrict__ res")
  if write_gtt_mbox:
    extra_params.append("const u64* __restrict__ mbox_vas")
    extra_params.append("const u32* __restrict__ tag_buf")
  extra_sig = (", " + ", ".join(extra_params)) if extra_params else ""

  if T == 1:
    k_loop = rf"""
  float acc[{R}];
  #pragma unroll
  for (int r = 0; r < {R}; ++r) acc[r] = 0.0f;

  u32 b = lane;
  for (; b + 32u < {NB}u; b += 64u) {{
    const u8* xp0 = xq + (u64)b * 36ull;
    const u8* xp1 = xp0 + 32ull * 36ull;
    const float xs0 = f16_to_f32(ld_u32(xp0) & 0xffffu);
    const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
    const float xs1 = f16_to_f32(ld_u32(xp1) & 0xffffu);
    const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < {N}u) {{
        const u8* bp0 = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        const u8* bp1 = bp0 + 32ull * 34ull;
        const float d0 = f16_to_f32(q8_ld_u16_g(bp0));
        const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
        const float d1 = f16_to_f32(q8_ld_u16_g(bp1));
        const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
        acc[r] += d0 * xs0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0))
                + d1 * xs1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
      }}
    }}
  }}
  if (b < {NB}u) {{
    const u8* xp = xq + (u64)b * 36ull;
    const float xsv = f16_to_f32(ld_u32(xp) & 0xffffu);
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < {N}u) {{
        const u8* bp = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        const float d0 = f16_to_f32(q8_ld_u16_g(bp));
        const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
        acc[r] += d0 * xsv * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
      }}
    }}
  }}
  float out_v[{R}];
  #pragma unroll
  for (int r = 0; r < {R}; ++r) {{
    const u32 row = row0 + (u32)r;
    float s = wave_sum(acc[r]);
    if (row < {N}u) {{
      {"s += bias[row];" if has_bias else ""}
      {"s += res[row];" if has_residual else ""}
      if (lane == 0u) y[row] = s;
    }}
    out_v[r] = s;
  }}
  {rf'''
  if (lane == 0u && row0 < {N}u) {{
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    u32* my_data = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
    st_u32_volatile(my_data + (row0 >> 1), pack_bf16x2(out_v[0], out_v[1]));
  }}
  BAR();
  if (tid() == 0u) {{
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    sys_fence_release();
    st_u32_volatile(my_flag + wg_id(), tag);
  }}''' if write_gtt_mbox else ""}
"""
  else:
    # Single pass over W for ALL T=2..16! Stepped xcur + sched_barrier keeps VGPRs <= 73 with 0 spills.
    k_loop = rf"""
  {"const u32 tag = tag_buf[0] * 256u + " + str(call_id) + "u + 1u; const u32 set = tag & 1u; u32* my_data = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]);" if write_gtt_mbox else ""}
  float acc[{R}][{T}];
  #pragma unroll
  for (int r = 0; r < {R}; ++r)
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) acc[r][tk] = 0.0f;

  #pragma clang loop unroll(disable)
  for (u32 b = lane; b < {NB}u; b += 32u) {{
    float dr[{R}];
    u32x4 qAr[{R}], qBr[{R}];
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < {N}u) {{
        const u8* bp = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        dr[r] = f16_to_f32(q8_ld_u16_g(bp));
        qAr[r] = ld_u32x4(bp + 2u);
        qBr[r] = ld_u32x4(bp + 18u);
      }}
    }}
    const u8* xcur = xq + (u64)b * 36ull;
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) {{
      const float xsv = f16_to_f32(ld_u32(xcur) & 0xffffu);
      const u32x4 xA = ld_u32x4(xcur + 4u), xB = ld_u32x4(xcur + 20u);
      #pragma unroll
      for (int r = 0; r < {R}; ++r) {{
        if (row0 + (u32)r < {N}u)
          acc[r][tk] += dr[r] * xsv * (float)(dot16_ss(qAr[r], xA) + dot16_ss(qBr[r], xB));
      }}
      xcur += {X_ROW_BYTES}ull;
      __builtin_amdgcn_sched_barrier(0);
    }}
  }}

  #pragma unroll
  for (int tk = 0; tk < {T}; ++tk) {{
    float out_v[{R}];
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      float s = wave_sum(acc[r][tk]);
      if (row < {N}u) {{
        {"s += bias[row];" if has_bias else ""}
        {"s += res[(u64)tk * " + str(N) + "ull + row];" if has_residual else ""}
        if (lane == 0u) y[(u64)tk * {N}ull + row] = s;
      }}
      out_v[r] = s;
    }}
    {rf'''
    if (lane == 0u && row0 < {N}u) {{
      st_u32_volatile(my_data + (u64)tk * {N // 2}ull + (row0 >> 1), pack_bf16x2(out_v[0], out_v[1]));
    }}''' if write_gtt_mbox else ""}
  }}
  {rf'''
  BAR();
  if (tid() == 0u) {{
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    sys_fence_release();
    st_u32_volatile(my_flag + wg_id(), tag);
  }}''' if write_gtt_mbox else ""}
"""

  return _Q8_HEADER + rf"""
KERNEL({name}, {WG})(float* __restrict__ y, const u8* __restrict__ W, const u8* __restrict__ xq{extra_sig}) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 row0 = (wg_id() * {NW}u + wave) * {R}u;
  if (row0 >= {N}u) {{
    {rf'''
    BAR();
    if (tid() == 0u) {{
      const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
      const u32 set = tag & 1u;
      u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
      sys_fence_release();
      st_u32_volatile(my_flag + wg_id(), tag);
    }}''' if write_gtt_mbox else ""}
    return;
  }}
{k_loop}
}}
"""


def q8_gemv_t(
  w_q8: Tensor,
  xq_q8_1: Tensor,
  N: int,
  K: int,
  T: int,
  *,
  bias: Optional[Tensor] = None,
  residual: Optional[Tensor] = None,
  mbox_vas: Optional[Tensor] = None,
  tag_buf: Optional[Tensor] = None,
  call_id: int = 0,
) -> Tensor:
  """In-place raw Q8_0 decode GEMV for T=1..16 against block_q8_1 activations."""
  dev, arch = w_q8.device, get_device_arch(w_q8.device)
  write_mbox = mbox_vas is not None
  if write_mbox and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")
  R = _gemv_rows_per_wave(N, T, write_mbox)
  WG = 256
  NW = WG // 32
  n_wg = ((N + R - 1) // R + NW - 1) // NW
  suffix = (
    ("_b" if bias is not None else "")
    + ("_r" if residual is not None else "")
    + (f"_gtt{call_id}" if write_mbox else "")
  )
  name = f"q8_gemv_t_{N}_{K}_t{T}{suffix}"
  src = q8_gemv_t_src(
    N, K, T,
    has_bias=(bias is not None),
    has_residual=(residual is not None),
    write_gtt_mbox=write_mbox,
    call_id=call_id,
    name=name,
  )
  y = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
  args: List[Tensor] = [w_q8.reshape(-1), xq_q8_1.reshape(-1)]
  if bias is not None:
    args.append(bias.reshape(-1))
  if residual is not None:
    args.append(residual.reshape(-1))
  if write_mbox:
    args.append(mbox_vas.reshape(-1))
    args.append(tag_buf.reshape(-1))
  est = Estimates(ops=2 * T * N * K, mem=N * (K // 32) * 34 + T * (K // 32) * 36 + T * N * 4)
  return y.custom_kernel(*args, fxn=make_program_fxn(name, src, n_wg, WG, est, arch))[0].reshape(T, N)


# -----------------------------------------------------------------------------
# 3. Direct Raw Q8_0 INT8 WMMA Prefill GEMM (v_wmma_i32_16x16x16_iu8_w32)
# -----------------------------------------------------------------------------

def _wmma_tile_cfg(N: int, T: int) -> Tuple[int, int, int]:
  """Select (BM, BT, NT) maximizing 96-CU saturation, wave occupancy, and reuse on gfx1100."""
  def _nwg(bm: int, bt: int) -> int:
    return ((N + bm - 1) // bm) * ((T + bt - 1) // bt)

  if N >= 256 and T >= 512 and _nwg(128, 128) >= 384:
    return (128, 128, 256)
  if N >= 128 and T >= 256 and _nwg(64, 128) >= 192:
    return (64, 128, 256)
  if N >= 128 and T >= 128 and _nwg(64, 64) >= 192:
    return (64, 64, 128)
  if _nwg(64, 32) >= 96 or T < 512:
    return (64, 32, 128)
  return (64, 16, 128)


def _q8_wmma_prefill_multi_src(
  ns: Tuple[int, ...],
  K: int,
  T: int,
  *,
  has_bias: Optional[Tuple[bool, ...]] = None,
  has_residual: Optional[Tuple[bool, ...]] = None,
  name: str = "q8_wmma_prefill",
) -> str:
  """Shared gfx1100 Q8_0 INT8 WMMA prefill kernel generator for 1-, 2-, and 3-way fused projections."""
  k_cnt = len(ns)
  assert k_cnt in (1, 2, 3), f"Expected 1..3 projections, got {k_cnt}"
  assert K >= 32 and K % 32 == 0 and T >= 1 and all(n >= 1 for n in ns)
  hb = has_bias if has_bias is not None else (False,) * k_cnt
  hr = has_residual if has_residual is not None else (False,) * k_cnt
  assert len(hb) == k_cnt and len(hr) == k_cnt

  N_TOT = sum(ns)
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  BM, BT, NT = _wmma_tile_cfg(N_TOT, T)
  NW = NT // 32
  WM = 4 if (BM == 128 or (BT == 16 and NT == 128)) else 2
  WT = NW // WM
  RT = BM // (WM * 16)
  TT = BT // (WT * 16)
  NM = (N_TOT + BM - 1) // BM
  NTT = (T + BT - 1) // BT
  GRP_M = min(8, NM)

  need_n_chk = (N_TOT % BM) != 0
  need_t_chk = (T % BT) != 0
  vec4_ep = all((n % 4) == 0 for n in ns)

  # Double-buffered XOR-swizzled LDS staging with u16 scales & dummy slots (branchless K-loop)
  LDS_A = BM * 32 + 32
  LDS_B = BT * 32 + 32
  STAGE_BYTES = (LDS_A + LDS_B + (BM + BT + 4) * 2 + 15) & ~15
  EP_STRIDE = 20 if vec4_ep else 17
  EP_BYTES = NW * 16 * EP_STRIDE * 4
  TOTAL_LDS = max(2 * STAGE_BYTES, EP_BYTES)

  a_t_per_row = NT // BM
  a_sh = 1 if a_t_per_row == 2 else 2
  a_act_cond = "true" if a_t_per_row == 2 else "((t & 2u) == 0u)"

  b_t_per_row = NT // BT
  b_sh = 1 if b_t_per_row == 2 else (2 if b_t_per_row == 4 else 3)
  b_act_cond = "true" if b_t_per_row == 2 else ("((t & 2u) == 0u)" if b_t_per_row == 4 else "((t & 6u) == 0u)")

  params: List[str] = [f"float* __restrict__ y{i}" for i in range(k_cnt)]
  params += [f"const u8* __restrict__ W{i}" for i in range(k_cnt)]
  params.append("const u8* __restrict__ xq")
  for i in range(k_cnt):
    if hb[i]:
      params.append(f"const float* __restrict__ bias{i}")
  for i in range(k_cnt):
    if hr[i]:
      params.append(f"const float* __restrict__ res{i}")
  sig = ", ".join(params)

  if k_cnt == 1:
    w_sel = (
      f"const u32 gar = (row0 + ar < {ns[0]}u) ? (row0 + ar) : ({ns[0] - 1}u);\n"
      f"  const u8* a_base = W0 + (u64)gar * {ROW_BYTES}ull + 2u + ac * 16u;"
    )
  elif k_cnt == 2:
    w_sel = (
      f"const u32 r_raw = row0 + ar;\n"
      f"  const u8* w_ptr;\n"
      f"  u32 gar;\n"
      f"  if (r_raw < {ns[0]}u) {{\n"
      f"    w_ptr = W0; gar = r_raw;\n"
      f"  }} else {{\n"
      f"    w_ptr = W1; gar = (r_raw - {ns[0]}u < {ns[1]}u) ? (r_raw - {ns[0]}u) : ({ns[1] - 1}u);\n"
      f"  }}\n"
      f"  const u8* a_base = w_ptr + (u64)gar * {ROW_BYTES}ull + 2u + ac * 16u;"
    )
  else:
    w_sel = (
      f"const u32 r_raw = row0 + ar;\n"
      f"  const u8* w_ptr;\n"
      f"  u32 gar;\n"
      f"  if (r_raw < {ns[0]}u) {{\n"
      f"    w_ptr = W0; gar = r_raw;\n"
      f"  }} else if (r_raw < {ns[0] + ns[1]}u) {{\n"
      f"    w_ptr = W1; gar = r_raw - {ns[0]}u;\n"
      f"  }} else {{\n"
      f"    w_ptr = W2; gar = (r_raw - {ns[0] + ns[1]}u < {ns[2]}u) ? (r_raw - {ns[0] + ns[1]}u) : ({ns[2] - 1}u);\n"
      f"  }}\n"
      f"  const u8* a_base = w_ptr + (u64)gar * {ROW_BYTES}ull + 2u + ac * 16u;"
    )

  comp_block = rf"""
    i32x4 a0[{RT}], a1[{RT}];
    #pragma unroll
    for (int rt = 0; rt < {RT}; ++rt) {{
      const u32 r = wr * {RT * 16}u + (u32)rt * 16u + l16;
      const u32 c0 = (r >> 2) & 1u;
      __builtin_memcpy(&a0[rt], curA + r * 32u + c0 * 16u, 16);
      __builtin_memcpy(&a1[rt], curA + r * 32u + (1u ^ c0) * 16u, 16);
    }}
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int tt = 0; tt < {TT}; ++tt) {{
      const u32 tk = wt * {TT * 16}u + (u32)tt * 16u + l16;
      const u32 c0 = (tk >> 2) & 1u;
      i32x4 b0, b1;
      __builtin_memcpy(&b0, curB + tk * 32u + c0 * 16u, 16);
      __builtin_memcpy(&b1, curB + tk * 32u + (1u ^ c0) * 16u, 16);
      __builtin_amdgcn_sched_barrier(0);
      #pragma unroll
      for (int rt = 0; rt < {RT}; ++rt) {{
        i32x8 ci = wmma_i8_i32_zero(a0[rt], b0);
        ci = wmma_i8_i32(a1[rt], b1, ci);
        u32x2 sw0_h, sw1_h;
        __builtin_memcpy(&sw0_h, &cur_sws[wr * {RT * 16}u + (u32)rt * 16u + h * 8u], 8);
        __builtin_memcpy(&sw1_h, &cur_sws[wr * {RT * 16}u + (u32)rt * 16u + h * 8u + 4u], 8);
        const float sx = f16_to_f32((u32)cur_sxs[tk]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
          const u32 w0p = (i < 2) ? sw0_h.x : sw0_h.y;
          const u32 w1p = (i < 2) ? sw1_h.x : sw1_h.y;
          const float w0 = f16_to_f32((i & 1) ? (w0p >> 16) : w0p);
          const float w1 = f16_to_f32((i & 1) ? (w1p >> 16) : w1p);
          acc[rt][tt][0][i] += (float)ci[i]     * (w0 * sx);
          acc[rt][tt][1][i] += (float)ci[i + 4] * (w1 * sx);
        }}
        __asm__ volatile("" : "+v"(acc[rt][tt][0][0]), "+v"(acc[rt][tt][0][1]), "+v"(acc[rt][tt][0][2]), "+v"(acc[rt][tt][0][3]), "+v"(acc[rt][tt][1][0]), "+v"(acc[rt][tt][1][1]), "+v"(acc[rt][tt][1][2]), "+v"(acc[rt][tt][1][3]));
        __builtin_amdgcn_sched_barrier(0);
      }}
      __builtin_amdgcn_sched_barrier(0);
    }}"""

  k_loop = ""
  if NB > 1:
    k_loop = rf"""
  #pragma clang loop unroll(disable)
  for (u32 b = 0u; b < {NB - 1}u; ++b) {{
    u8* curA = (b & 1u) ? As1 : As0; u8* curB = (b & 1u) ? Bs1 : Bs0;
    u16* cur_sws = (b & 1u) ? sws1 : sws0; u16* cur_sxs = (b & 1u) ? sxs1 : sxs0;
    u8* nxtA = (b & 1u) ? As0 : As1; u8* nxtB = (b & 1u) ? Bs0 : Bs1;
    u16* nxt_sws = (b & 1u) ? sws0 : sws1; u16* nxt_sxs = (b & 1u) ? sxs0 : sxs1;

    const u64 woff = (u64)(b + 1u) * 34ull;
    const u32x4 pwv = ld_u32x4(a_base + woff);
    const u8* bp = (a_base - 2u) + woff;
    const u64 off = (u64)bp & 3ull;
    const u32 pws_raw = ld_u32(bp - off);
    const u64 xoff = (u64)(b + 1u) * 36ull;
    const u32x4 pxv = ld_u32x4(b_base + xoff);
    const u32 pxs_raw = ld_u32((b_base - 4u) + xoff);
    __builtin_amdgcn_sched_barrier(0);
    {comp_block}
    __builtin_amdgcn_sched_barrier(0);
    __builtin_memcpy(nxtA + a_wr_off, &pwv, 16);
    const u32 pws_sh = (u32)(((u64)((a_base - 2u) + woff) & 3ull) * 8ull);
    nxt_sws[apr] = (u16)((pws_raw >> pws_sh) & 0xffffu);
    __builtin_memcpy(nxtB + b_wr_off, &pxv, 16);
    nxt_sxs[bpr] = (u16)(pxs_raw & 0xffffu);
    BAR();
  }}"""

  any_bias = any(hb)
  all_bias = all(hb)
  any_res = any(hr)
  all_res = all(hr)

  def _ep_route(r_var: str) -> str:
    lines: List[str] = []
    if k_cnt == 1:
      lines.append(f"float* const yo = y0; const u32 loc_r = {r_var}; const u32 y_stride = {ns[0]}u;")
      if hb[0]:
        lines.append("const float* const bo = bias0;")
      if hr[0]:
        lines.append("const float* const ro = res0;")
    elif k_cnt == 2:
      lines.extend([
        f"const bool in0 = ({r_var} < {ns[0]}u);",
        "float* const yo = in0 ? y0 : y1;",
        f"const u32 loc_r = in0 ? {r_var} : ({r_var} - {ns[0]}u);",
        f"const u32 y_stride = in0 ? {ns[0]}u : {ns[1]}u;",
      ])
      if any_bias:
        b0 = "bias0" if hb[0] else "nullptr"
        b1 = "bias1" if hb[1] else "nullptr"
        lines.append(f"const float* const bo = in0 ? {b0} : {b1};")
      if any_res:
        r0 = "res0" if hr[0] else "nullptr"
        r1 = "res1" if hr[1] else "nullptr"
        lines.append(f"const float* const ro = in0 ? {r0} : {r1};")
    else:
      lines.extend([
        f"const bool in0 = ({r_var} < {ns[0]}u);",
        f"const bool in1 = (!in0 && {r_var} < {ns[0] + ns[1]}u);",
        "float* const yo = in0 ? y0 : (in1 ? y1 : y2);",
        f"const u32 loc_r = in0 ? {r_var} : (in1 ? ({r_var} - {ns[0]}u) : ({r_var} - {ns[0] + ns[1]}u));",
        f"const u32 y_stride = in0 ? {ns[0]}u : (in1 ? {ns[1]}u : {ns[2]}u);",
      ])
      if any_bias:
        b0 = "bias0" if hb[0] else "nullptr"
        b1 = "bias1" if hb[1] else "nullptr"
        b2 = "bias2" if hb[2] else "nullptr"
        lines.append(f"const float* const bo = in0 ? {b0} : (in1 ? {b1} : {b2});")
      if any_res:
        r0 = "res0" if hr[0] else "nullptr"
        r1 = "res1" if hr[1] else "nullptr"
        r2 = "res2" if hr[2] else "nullptr"
        lines.append(f"const float* const ro = in0 ? {r0} : (in1 ? {r1} : {r2});")
    return "\n      ".join(lines)

  if vec4_ep:
    if any_bias:
      if all_bias and not need_n_chk:
        b_load = "const f32x4 bv = ld_f32x4(bo + loc_r);"
      elif all_bias and need_n_chk:
        b_load = f"const f32x4 bv = (r_raw_ep < {N_TOT}u) ? ld_f32x4(bo + loc_r) : (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};"
      else:
        n_guard = f" && r_raw_ep < {N_TOT}u" if need_n_chk else ""
        b_load = f"const f32x4 bv = (bo != nullptr{n_guard}) ? ld_f32x4(bo + loc_r) : (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};"
      b_add = "v += bv;"
    else:
      b_load = ""
      b_add = ""

    if any_res:
      r_add = "v += ld_f32x4(ro + oi);" if all_res else "if (ro != nullptr) v += ld_f32x4(ro + oi);"
    else:
      r_add = ""

    cond_parts: List[str] = []
    if need_n_chk:
      cond_parts.append(f"r_raw_ep < {N_TOT}u")
    if need_t_chk:
      cond_parts.append(f"tok < {T}u")

    if cond_parts:
      store_body = f"if ({' && '.join(cond_parts)}) {{ {b_add} {r_add} st_f32x4(yo + oi, v); }}"
    else:
      store_body = f"{b_add} {r_add} st_f32x4(yo + oi, v);"

    r_clamp = f"(r_raw_ep < {N_TOT}u) ? r_raw_ep : 0u" if need_n_chk else "r_raw_ep"
    ep_store = rf"""
      const u32 r_raw_ep = row0 + wr * {RT * 16}u + (u32)rt * 16u + (lane & 3u) * 4u;
      const u32 r = {r_clamp};
      {_ep_route("r")}
      {b_load}
      const u32 tk_off = lane >> 2;
      for (u32 tb = 0u; tb < 16u; tb += 8u) {{
        const u32 tok = tbase + tb + tk_off;
        f32x4 v;
        __builtin_memcpy(&v, ep + (tb + tk_off) * 20u + (lane & 3u) * 4u, 16);
        const u64 oi = (u64)tok * (u64)y_stride + loc_r;
        {store_body}
      }}"""
  else:
    if any_bias:
      b_load = "const float bv = bo[loc_r];" if all_bias else "const float bv = (bo != nullptr) ? bo[loc_r] : 0.0f;"
      b_add = "v += bv;"
    else:
      b_load = ""
      b_add = ""
    if any_res:
      r_add = "v += ro[oi];" if all_res else "if (ro != nullptr) v += ro[oi];"
    else:
      r_add = ""

    ep_store = rf"""
      const u32 r = row0 + wr * {RT * 16}u + (u32)rt * 16u + lane;
      if (lane < 16u && r < {N_TOT}u) {{
        {_ep_route("r")}
        {b_load}
        for (u32 tk = 0u; tk < 16u; ++tk) {{
          const u32 tok = tbase + tk;
          if (tok < {T}u) {{
            const u64 oi = (u64)tok * (u64)y_stride + loc_r;
            float v = ep[tk * 17u + lane];
            {b_add}
            {r_add}
            yo[oi] = v;
          }}
        }}
      }}"""

  return _Q8_HEADER + rf"""
KERNEL({name}, {NT})({sig}) {{
  __attribute__((shared, aligned(16))) u8 smem[{TOTAL_LDS}];
  u8* As0 = smem; u8* Bs0 = As0 + {LDS_A}; u16* sws0 = (u16*)(Bs0 + {LDS_B}); u16* sxs0 = sws0 + {BM + 2};
  u8* As1 = smem + {STAGE_BYTES}; u8* Bs1 = As1 + {LDS_A}; u16* sws1 = (u16*)(Bs1 + {LDS_B}); u16* sxs1 = sws1 + {BM + 2};

  const u32 t = tid();
  const u32 wid = wg_id();
  const u32 grp_sz = {GRP_M}u * {NTT}u;
  const u32 grp_id = wid / grp_sz;
  const u32 first_m = grp_id * {GRP_M}u;
  const u32 gm = ({NM}u - first_m < {GRP_M}u) ? ({NM}u - first_m) : {GRP_M}u;
  const u32 in_grp = wid - grp_id * grp_sz;
  const u32 m_idx = first_m + (in_grp % gm);
  const u32 t_idx = in_grp / gm;
  const u32 row0 = m_idx * {BM}u;
  const u32 tok0 = t_idx * {BT}u;

  f32x4 acc[{RT}][{TT}][2];
  #pragma unroll
  for (int a = 0; a < {RT}; ++a)
    #pragma unroll
    for (int b = 0; b < {TT}; ++b)
      acc[a][b][0] = acc[a][b][1] = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

  const u32 ar_raw = t >> {a_sh}, ac = t & 1u;
  const bool a_act = {a_act_cond};
  const u32 ar = a_act ? ar_raw : 0u;
  const u32 a_wr_off = a_act ? (ar * 32u + (ac ^ ((ar >> 2) & 1u)) * 16u) : ({BM * 32}u);
  {w_sel}
  const u32 apr = (a_act && ac == 0u) ? ((ar & ~15u) | ((ar & 1u) << 3) | ((ar & 15u) >> 1)) : {BM}u;

  const u32 br_raw = t >> {b_sh}, bc = t & 1u;
  const bool b_act = {b_act_cond};
  const u32 br = b_act ? br_raw : 0u;
  const u32 b_wr_off = b_act ? (br * 32u + (bc ^ ((br >> 2) & 1u)) * 16u) : ({BT * 32}u);
  const u32 gbr = (tok0 + br < {T}u) ? (tok0 + br) : ({T - 1}u);
  const u8* b_base = xq + (u64)gbr * {X_ROW_BYTES}ull + 4u + bc * 16u;
  const u32 bpr = (b_act && bc == 0u) ? br : {BT}u;

  {{
    const u32x4 wv = ld_u32x4(a_base);
    __builtin_memcpy(As0 + a_wr_off, &wv, 16);
    sws0[apr] = (u16)q8_ld_u16_g(a_base - 2u);
    const u32x4 xv = ld_u32x4(b_base);
    __builtin_memcpy(Bs0 + b_wr_off, &xv, 16);
    sxs0[bpr] = (u16)(ld_u32(b_base - 4u) & 0xffffu);
  }}
  BAR();

  const u32 lane = lane_id();
  const u32 wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const u32 wr = wave / {WT}u, wt = wave % {WT}u;
  const u32 l16 = lane & 15u, h = lane >> 4;
{k_loop}
  {{
    const u32 b = {NB - 1}u;
    u8* curA = (b & 1u) ? As1 : As0; u8* curB = (b & 1u) ? Bs1 : Bs0;
    u16* cur_sws = (b & 1u) ? sws1 : sws0; u16* cur_sxs = (b & 1u) ? sxs1 : sxs0;
    {comp_block}
  }}

  float* ep = (float*)smem + wave * (16u * {EP_STRIDE}u);
  #pragma unroll
  for (int tt = 0; tt < {TT}; ++tt) {{
    const u32 tbase = tok0 + wt * {TT * 16}u + (u32)tt * 16u;
    #pragma unroll
    for (int rt = 0; rt < {RT}; ++rt) {{
      BAR();
      #pragma unroll
      for (int i = 0; i < 4; ++i) {{
        ep[l16 * {EP_STRIDE}u + 2u * (u32)i + h]        = acc[rt][tt][0][i];
        ep[l16 * {EP_STRIDE}u + 2u * ((u32)i + 4u) + h] = acc[rt][tt][1][i];
      }}
      BAR();
      {ep_store}
    }}
  }}
}}
"""



def q8_gemv_t_fused_src(
  Ns: Tuple[int, ...],
  K: int,
  T: int,
  *,
  name: str = "q8_gemv_t_fused",
) -> str:
  """Fused multi-output Q8_0 decode GEMV sharing xq_q8_1 across M=2..4 weight matrices (T=1..16).

  Eliminates 132 tiny kernel launches/step (36x GDN QKV/Z/alpha/beta + 12x QSA Q/K/V) and runs
  small projections (24-row alpha/beta, 256-row K/V) in parallel on idle CUs alongside big projections.
  0-ULP bit-identical to separate q8_gemv_t calls.
  """
  M = len(Ns)
  assert 2 <= M <= 4 and K % 32 == 0 and 1 <= T <= 16
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  WG = 256
  NW = WG // 32
  R = _gemv_rows_per_wave(max(Ns), T, False)
  wgs = [((Ni + R - 1) // R + NW - 1) // NW for Ni in Ns]

  # Build WG dispatch cascade (uniform scalar branches across entire WG)
  disp_lines = ["  u32 wg = wg_id();", "  float* y;", "  const u8* W;", "  u32 N_cur;"]
  acc_wg = 0
  for i, (Ni, wi) in enumerate(zip(Ns, wgs)):
    cond = "if" if i == 0 else "else if"
    if i < M - 1:
      disp_lines.append(f"  {cond} (wg < {acc_wg + wi}u) {{ wg -= {acc_wg}u; y = y{i}; W = W{i}; N_cur = {Ni}u; }}")
    else:
      disp_lines.append(f"  else {{ wg -= {acc_wg}u; y = y{i}; W = W{i}; N_cur = {Ni}u; }}")
    acc_wg += wi
  disp_code = "\n".join(disp_lines)

  out_params = ", ".join(f"float* __restrict__ y{i}" for i in range(M))
  w_params = ", ".join(f"const u8* __restrict__ W{i}" for i in range(M))

  if T == 1:
    k_loop = rf"""
  float acc[{R}];
  #pragma unroll
  for (int r = 0; r < {R}; ++r) acc[r] = 0.0f;

  u32 b = lane;
  for (; b + 32u < {NB}u; b += 64u) {{
    const u8* xp0 = xq + (u64)b * 36ull;
    const u8* xp1 = xp0 + 32ull * 36ull;
    const float xs0 = f16_to_f32(ld_u32(xp0) & 0xffffu);
    const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
    const float xs1 = f16_to_f32(ld_u32(xp1) & 0xffffu);
    const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < N_cur) {{
        const u8* bp0 = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        const u8* bp1 = bp0 + 32ull * 34ull;
        const float d0 = f16_to_f32(q8_ld_u16_g(bp0));
        const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
        const float d1 = f16_to_f32(q8_ld_u16_g(bp1));
        const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
        acc[r] += d0 * xs0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0))
                + d1 * xs1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
      }}
    }}
  }}
  if (b < {NB}u) {{
    const u8* xp = xq + (u64)b * 36ull;
    const float xsv = f16_to_f32(ld_u32(xp) & 0xffffu);
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < N_cur) {{
        const u8* bp = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        const float d0 = f16_to_f32(q8_ld_u16_g(bp));
        const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
        acc[r] += d0 * xsv * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
      }}
    }}
  }}
  #pragma unroll
  for (int r = 0; r < {R}; ++r) {{
    const u32 row = row0 + (u32)r;
    float s = wave_sum(acc[r]);
    if (row < N_cur && lane == 0u) y[row] = s;
  }}"""
  else:
    k_loop = rf"""
  float acc[{R}][{T}];
  #pragma unroll
  for (int r = 0; r < {R}; ++r)
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) acc[r][tk] = 0.0f;

  #pragma clang loop unroll(disable)
  for (u32 b = lane; b < {NB}u; b += 32u) {{
    float dr[{R}];
    u32x4 qAr[{R}], qBr[{R}];
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < N_cur) {{
        const u8* bp = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        dr[r] = f16_to_f32(q8_ld_u16_g(bp));
        qAr[r] = ld_u32x4(bp + 2u);
        qBr[r] = ld_u32x4(bp + 18u);
      }}
    }}
    const u8* xcur = xq + (u64)b * 36ull;
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) {{
      const float xsv = f16_to_f32(ld_u32(xcur) & 0xffffu);
      const u32x4 xA = ld_u32x4(xcur + 4u), xB = ld_u32x4(xcur + 20u);
      #pragma unroll
      for (int r = 0; r < {R}; ++r) {{
        if (row0 + (u32)r < N_cur)
          acc[r][tk] += dr[r] * xsv * (float)(dot16_ss(qAr[r], xA) + dot16_ss(qBr[r], xB));
      }}
      xcur += {X_ROW_BYTES}ull;
      __builtin_amdgcn_sched_barrier(0);
    }}
  }}

  #pragma unroll
  for (int tk = 0; tk < {T}; ++tk) {{
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      float s = wave_sum(acc[r][tk]);
      if (row < N_cur && lane == 0u) y[(u64)tk * (u64)N_cur + row] = s;
    }}
  }}"""

  return _Q8_HEADER + rf"""
KERNEL({name}, {WG})({out_params}, {w_params}, const u8* __restrict__ xq) {{
{disp_code}
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 row0 = (wg * {NW}u + wave) * {R}u;
  if (row0 >= N_cur) return;
{k_loop}
}}
"""


def q8_gemv_t_fused3(
  w0: Tensor, w1: Tensor, w2: Tensor,
  xq_q8_1: Tensor,
  N0: int, N1: int, N2: int,
  K: int, T: int,
) -> Tuple[Tensor, Tensor, Tensor]:
  """Fused 3-output Q8_0 decode GEMV sharing xq_q8_1 (T=1..16)."""
  dev, arch = w0.device, get_device_arch(w0.device)
  Ns = (N0, N1, N2)
  R = _gemv_rows_per_wave(max(Ns), T, False)
  NW = 8
  n_wg = sum(((Ni + R - 1) // R + NW - 1) // NW for Ni in Ns)
  name = f"q8_gemv_t_fused3_{N0}_{N1}_{N2}_{K}_t{T}"
  src = q8_gemv_t_fused_src(Ns, K, T, name=name)
  y0 = Tensor.empty(T * N0, dtype=dtypes.float32, device=dev)
  y1 = Tensor.empty(T * N1, dtype=dtypes.float32, device=dev)
  y2 = Tensor.empty(T * N2, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=2 * T * sum(Ns) * K, mem=sum(Ns) * (K // 32) * 34 + T * (K // 32) * 36)
  outs = y0.custom_kernel(
    y1, y2, w0.reshape(-1), w1.reshape(-1), w2.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name, src, n_wg, 256, est, arch),
  )
  return outs[0].reshape(T, N0), outs[1].reshape(T, N1), outs[2].reshape(T, N2)


def q8_gemv_t_fused4(
  w0: Tensor, w1: Tensor, w2: Tensor, w3: Tensor,
  xq_q8_1: Tensor,
  N0: int, N1: int, N2: int, N3: int,
  K: int, T: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
  """Fused 4-output Q8_0 decode GEMV sharing xq_q8_1 (T=1..16)."""
  dev, arch = w0.device, get_device_arch(w0.device)
  Ns = (N0, N1, N2, N3)
  R = _gemv_rows_per_wave(max(Ns), T, False)
  NW = 8
  n_wg = sum(((Ni + R - 1) // R + NW - 1) // NW for Ni in Ns)
  name = f"q8_gemv_t_fused4_{N0}_{N1}_{N2}_{N3}_{K}_t{T}"
  src = q8_gemv_t_fused_src(Ns, K, T, name=name)
  y0 = Tensor.empty(T * N0, dtype=dtypes.float32, device=dev)
  y1 = Tensor.empty(T * N1, dtype=dtypes.float32, device=dev)
  y2 = Tensor.empty(T * N2, dtype=dtypes.float32, device=dev)
  y3 = Tensor.empty(T * N3, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=2 * T * sum(Ns) * K, mem=sum(Ns) * (K // 32) * 34 + T * (K // 32) * 36)
  outs = y0.custom_kernel(
    y1, y2, y3, w0.reshape(-1), w1.reshape(-1), w2.reshape(-1), w3.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name, src, n_wg, 256, est, arch),
  )
  return outs[0].reshape(T, N0), outs[1].reshape(T, N1), outs[2].reshape(T, N2), outs[3].reshape(T, N3)

def q8_wmma_prefill_src(
  N: int,
  K: int,
  T: int,
  *,
  has_bias: bool = False,
  has_residual: bool = False,
  name: str = "q8_wmma_prefill",
) -> str:
  """Generate gfx1100 HIP source for single-projection raw Q8_0 INT8 WMMA prefill GEMM."""
  return _q8_wmma_prefill_multi_src(
    (N,), K, T,
    has_bias=(has_bias,),
    has_residual=(has_residual,),
    name=name,
  )


def q8_wmma_prefill_fused2_src(
  N0: int,
  N1: int,
  K: int,
  T: int,
  *,
  has_bias0: bool = False,
  has_bias1: bool = False,
  has_residual0: bool = False,
  has_residual1: bool = False,
  name: str = "q8_wmma_prefill_fused2",
) -> str:
  """Generate gfx1100 HIP source for 2-way fused Q8_0 INT8 WMMA prefill GEMM sharing xq_q8_1."""
  return _q8_wmma_prefill_multi_src(
    (N0, N1), K, T,
    has_bias=(has_bias0, has_bias1),
    has_residual=(has_residual0, has_residual1),
    name=name,
  )


def q8_wmma_prefill_fused3_src(
  N0: int,
  N1: int,
  N2: int,
  K: int,
  T: int,
  *,
  has_bias0: bool = False,
  has_bias1: bool = False,
  has_bias2: bool = False,
  has_residual0: bool = False,
  has_residual1: bool = False,
  has_residual2: bool = False,
  name: str = "q8_wmma_prefill_fused3",
) -> str:
  """Generate gfx1100 HIP source for 3-way fused Q8_0 INT8 WMMA prefill GEMM sharing xq_q8_1."""
  return _q8_wmma_prefill_multi_src(
    (N0, N1, N2), K, T,
    has_bias=(has_bias0, has_bias1, has_bias2),
    has_residual=(has_residual0, has_residual1, has_residual2),
    name=name,
  )


def _q8_wmma_prefill_dispatch(
  ws: Sequence[Tensor],
  xq_q8_1: Tensor,
  ns: Tuple[int, ...],
  K: int,
  T: int,
  biases: Tuple[Optional[Tensor], ...],
  residuals: Tuple[Optional[Tensor], ...],
  prefix: str,
) -> Tuple[Tensor, ...]:
  """Shared TinyGrad Ops.PROGRAM dispatch for 1-, 2-, and 3-way Q8_0 INT8 WMMA prefill GEMM."""
  k_cnt = len(ns)
  assert len(ws) == k_cnt and len(biases) == k_cnt and len(residuals) == k_cnt
  dev, arch = ws[0].device, get_device_arch(ws[0].device)
  n_tot = sum(ns)
  BM, BT, NT = _wmma_tile_cfg(n_tot, T)
  n_wg = ((n_tot + BM - 1) // BM) * ((T + BT - 1) // BT)

  b_mask = "".join(str(i) for i, b in enumerate(biases) if b is not None)
  r_mask = "".join(str(i) for i, r in enumerate(residuals) if r is not None)
  if k_cnt == 1:
    suffix = ("_b" if b_mask else "") + ("_r" if r_mask else "")
  else:
    suffix = (f"_b{b_mask}" if b_mask else "") + (f"_r{r_mask}" if r_mask else "")
  n_tag = "_".join(str(n) for n in ns)
  name = f"{prefix}_{n_tag}_{K}_t{T}{suffix}"
  src = _q8_wmma_prefill_multi_src(
    ns, K, T,
    has_bias=tuple(b is not None for b in biases),
    has_residual=tuple(r is not None for r in residuals),
    name=name,
  )

  ys = [Tensor.empty(T * n, dtype=dtypes.float32, device=dev) for n in ns]
  args: List[Tensor] = ys[1:] + [w.reshape(-1) for w in ws] + [xq_q8_1.reshape(-1)]
  for b in biases:
    if b is not None:
      args.append(b.reshape(-1))
  for r in residuals:
    if r is not None:
      args.append(r.reshape(-1))
  est = Estimates(ops=2 * T * n_tot * K, mem=n_tot * (K // 32) * 34 + T * (K // 32) * 36 + T * n_tot * 4)
  outs = ys[0].custom_kernel(*args, fxn=make_program_fxn(name, src, n_wg, NT, est, arch))
  return tuple(outs[i].reshape(T, ns[i]) for i in range(k_cnt))


def q8_wmma_prefill(
  w_q8: Tensor,
  xq_q8_1: Tensor,
  N: int,
  K: int,
  T: int,
  *,
  bias: Optional[Tensor] = None,
  residual: Optional[Tensor] = None,
) -> Tensor:
  """Direct raw Q8_0 INT8 WMMA prefill GEMM (software-pipelined, v_wmma_i32_16x16x16_iu8_w32)."""
  return _q8_wmma_prefill_dispatch(
    (w_q8,), xq_q8_1, (N,), K, T, (bias,), (residual,), "q8_wmma_prefill",
  )[0]


def q8_wmma_prefill_fused2(
  w0_q8: Tensor,
  w1_q8: Tensor,
  xq_q8_1: Tensor,
  N0: int,
  N1: int,
  K: int,
  T: int,
  *,
  bias0: Optional[Tensor] = None,
  bias1: Optional[Tensor] = None,
  residual0: Optional[Tensor] = None,
  residual1: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
  """2-way fused Q8_0 INT8 WMMA prefill GEMM sharing xq_q8_1 -> (y0[T, N0], y1[T, N1])."""
  outs = _q8_wmma_prefill_dispatch(
    (w0_q8, w1_q8), xq_q8_1, (N0, N1), K, T,
    (bias0, bias1), (residual0, residual1), "q8_wmma_prefill_fused2",
  )
  return outs[0], outs[1]


def q8_wmma_prefill_fused3(
  w0_q8: Tensor,
  w1_q8: Tensor,
  w2_q8: Tensor,
  xq_q8_1: Tensor,
  N0: int,
  N1: int,
  N2: int,
  K: int,
  T: int,
  *,
  bias0: Optional[Tensor] = None,
  bias1: Optional[Tensor] = None,
  bias2: Optional[Tensor] = None,
  residual0: Optional[Tensor] = None,
  residual1: Optional[Tensor] = None,
  residual2: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
  """3-way fused Q8_0 INT8 WMMA prefill GEMM sharing xq_q8_1 -> (y0[T, N0], y1[T, N1], y2[T, N2])."""
  outs = _q8_wmma_prefill_dispatch(
    (w0_q8, w1_q8, w2_q8), xq_q8_1, (N0, N1, N2), K, T,
    (bias0, bias1, bias2), (residual0, residual1, residual2), "q8_wmma_prefill_fused3",
  )
  return outs[0], outs[1], outs[2]


def q8_wmma_prefill_cpu_ref(
  w_q8: np.ndarray,
  xq_q8_1: np.ndarray,
  N: int,
  K: int,
  T: int,
  *,
  bias: Optional[np.ndarray] = None,
  residual: Optional[np.ndarray] = None,
) -> np.ndarray:
  """Exact CPU reference matching q8_wmma_prefill blockwise integer dot + fp16 scale accumulation."""
  assert K >= 32 and K % 32 == 0 and N >= 1 and T >= 1
  nb = K // 32
  wb = np.ascontiguousarray(w_q8, dtype=np.uint8).reshape(N, nb, Q8_0_BLOCK_BYTES)
  xb = np.ascontiguousarray(xq_q8_1, dtype=np.uint8).reshape(T, nb, Q8_1_BLOCK_BYTES)
  dw = np.ascontiguousarray(wb[:, :, :2]).view(np.float16).astype(np.float32).reshape(N, nb)
  qw = wb[:, :, 2:].view(np.int8).astype(np.int32)  # [N, nb, 32]
  dx = np.ascontiguousarray(xb[:, :, :2]).view(np.float16).astype(np.float32).reshape(T, nb)
  qx = xb[:, :, 4:36].view(np.int8).astype(np.int32)  # [T, nb, 32]
  # Exact per-block i32 dot product matching two v_wmma_i32_16x16x16_iu8 calls
  ci = np.einsum("tbk,nbk->btn", qx, qw, dtype=np.int32)
  acc = np.zeros((T, N), dtype=np.float32)
  for b in range(nb):
    acc += ci[b].astype(np.float32) * (dx[:, b : b + 1] * dw[None, :, b])
  if bias is not None:
    acc += np.asarray(bias, dtype=np.float32).reshape(1, N)
  if residual is not None:
    acc += np.asarray(residual, dtype=np.float32).reshape(T, N)
  return acc


def q8_wmma_prefill_fused2_cpu_ref(
  w0_q8: np.ndarray,
  w1_q8: np.ndarray,
  xq_q8_1: np.ndarray,
  N0: int,
  N1: int,
  K: int,
  T: int,
  *,
  bias0: Optional[np.ndarray] = None,
  bias1: Optional[np.ndarray] = None,
  residual0: Optional[np.ndarray] = None,
  residual1: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
  """Exact CPU reference matching q8_wmma_prefill_fused2."""
  return (
    q8_wmma_prefill_cpu_ref(w0_q8, xq_q8_1, N0, K, T, bias=bias0, residual=residual0),
    q8_wmma_prefill_cpu_ref(w1_q8, xq_q8_1, N1, K, T, bias=bias1, residual=residual1),
  )


def q8_wmma_prefill_fused3_cpu_ref(
  w0_q8: np.ndarray,
  w1_q8: np.ndarray,
  w2_q8: np.ndarray,
  xq_q8_1: np.ndarray,
  N0: int,
  N1: int,
  N2: int,
  K: int,
  T: int,
  *,
  bias0: Optional[np.ndarray] = None,
  bias1: Optional[np.ndarray] = None,
  bias2: Optional[np.ndarray] = None,
  residual0: Optional[np.ndarray] = None,
  residual1: Optional[np.ndarray] = None,
  residual2: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Exact CPU reference matching q8_wmma_prefill_fused3."""
  return (
    q8_wmma_prefill_cpu_ref(w0_q8, xq_q8_1, N0, K, T, bias=bias0, residual=residual0),
    q8_wmma_prefill_cpu_ref(w1_q8, xq_q8_1, N1, K, T, bias=bias1, residual=residual1),
    q8_wmma_prefill_cpu_ref(w2_q8, xq_q8_1, N2, K, T, bias=bias2, residual=residual2),
  )


def q8_linear(
  w_q8: Tensor,
  xq_q8_1: Tensor,
  N: int,
  K: int,
  T: int,
  *,
  bias: Optional[Tensor] = None,
  residual: Optional[Tensor] = None,
) -> Tensor:
  """Unified Q8_0 linear dispatch: decode GEMV for T<=16, INT8 WMMA GEMM for T>16."""
  if T <= 16:
    return q8_gemv_t(w_q8, xq_q8_1, N, K, T, bias=bias, residual=residual)
  return q8_wmma_prefill(w_q8, xq_q8_1, N, K, T, bias=bias, residual=residual)

# -----------------------------------------------------------------------------
# 4. Vocab-Sharded Streaming Q8_0 LM Head + Exact Local Top-64 / Argmax / DFlash2 Indexed
# -----------------------------------------------------------------------------

def lm_head_q8_topk_stage1_src(
  V_LOCAL: int,
  K: int,
  T: int,
  *,
  v0: int = 0,
  n_chunks: int = 64,
  topk: int = 64,
  name: str = "lm_head_q8_topk_stage1",
) -> str:
  assert K % 32 == 0 and V_LOCAL >= topk and n_chunks >= 1 and 1 <= topk <= 64
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  ROWS_PER_CHUNK = (V_LOCAL + n_chunks - 1) // n_chunks

  if T == 1:
    BATCH_ROWS = max(16, (256 - topk) & ~15)
    bitonic_steps: List[str] = []
    k = 2
    while k <= 256:
      j = k >> 1
      while j >= 1:
        if j >= 32:
          bitonic_steps.append(f"""
      sort_v[t_id] = mv; sort_i[t_id] = mi; BAR();
      {{
        const u32 p = t_id ^ {j}u;
        const float pv = sort_v[p]; const i32 pi = sort_i[p];
        const bool dir = ((t_id & {k}u) == 0u);
        const bool kb = (t_id < p) ? dir : !dir;
        if (q8_cand_better(pv, pi, mv, mi) == kb) {{ mv = pv; mi = pi; }}
      }}
      BAR();""")
        else:
          bitonic_steps.append(f"""
      {{
        const float pv = shfl_xor_c_f32<{j}u>(mv);
        const i32 pi = shfl_xor_c_i32<{j}u>(mi);
        const bool dir = ((t_id & {k}u) == 0u);
        const bool kb = (lane < (lane ^ {j}u)) ? dir : !dir;
        if (q8_cand_better(pv, pi, mv, mi) == kb) {{ mv = pv; mi = pi; }}
      }}""")
        j >>= 1
      k <<= 1
    bitonic_code = "\n".join(bitonic_steps)

    return _Q8_HEADER + rf"""
KERNEL({name}, 256)(
    float* __restrict__ cand_v,
    i32* __restrict__ cand_i,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) float s_dx[{NB}];
  __attribute__((shared, aligned(16))) u32 s_qx[{NB * 8}];
  __attribute__((shared)) float sort_v[256];
  __attribute__((shared)) i32 sort_i[256];
  __attribute__((shared)) u32 s_count;
  __attribute__((shared)) float s_thresh;
  __attribute__((shared)) i32 s_thresh_id;

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 chunk = wg_id();
  if (chunk >= {n_chunks}u) return;

  for (u32 b = t_id; b < {NB}u; b += 256u) {{
    const u8* xp = xq + (u64)b * 36ull;
    s_dx[b] = f16_to_f32(ld_u32(xp) & 0xffffu);
    const u32x4 x0 = ld_u32x4(xp + 4u), x1 = ld_u32x4(xp + 20u);
    __builtin_memcpy(&s_qx[b * 8u], &x0, 16);
    __builtin_memcpy(&s_qx[b * 8u + 4u], &x1, 16);
  }}
  sort_v[t_id] = -1e38f;
  sort_i[t_id] = -1;
  if (t_id == 0u) {{ s_count = 0u; s_thresh = -1e38f; s_thresh_id = -1; }}
  BAR();

  const u32 r_start = chunk * {ROWS_PER_CHUNK}u;
  const u32 r_end = (r_start + {ROWS_PER_CHUNK}u < {V_LOCAL}u) ? (r_start + {ROWS_PER_CHUNK}u) : {V_LOCAL}u;

  for (u32 b0 = r_start; b0 < r_end; b0 += {BATCH_ROWS}u) {{
    const u32 b_end = (b0 + {BATCH_ROWS}u < r_end) ? (b0 + {BATCH_ROWS}u) : r_end;
    const float th_v = s_thresh;
    const i32 th_i = s_thresh_id;

    for (u32 rbase = b0 + wave * 2u; rbase < b_end; rbase += 16u) {{
      const u32 r0 = rbase, r1 = rbase + 1u;
      const bool v0_ok = (r0 < b_end), v1_ok = (r1 < b_end);
      const u8* wp0 = W_lm + (u64)(v0_ok ? r0 : 0u) * {ROW_BYTES}ull;
      const u8* wp1 = W_lm + (u64)(v1_ok ? r1 : 0u) * {ROW_BYTES}ull;

      float acc0 = 0.0f, acc1 = 0.0f;
      u32 b = lane;
      #pragma clang loop unroll(disable)
      for (; b + 32u < {NB}u; b += 64u) {{
        const float dx0 = s_dx[b], dx1 = s_dx[b + 32u];
        u32x4 xA0, xB0, xA1, xB1;
        __builtin_memcpy(&xA0, &s_qx[b * 8u], 16);
        __builtin_memcpy(&xB0, &s_qx[b * 8u + 4u], 16);
        __builtin_memcpy(&xA1, &s_qx[(b + 32u) * 8u], 16);
        __builtin_memcpy(&xB1, &s_qx[(b + 32u) * 8u + 4u], 16);
        if (v0_ok) {{
          const u8* bp0 = wp0 + (u64)b * 34ull;
          const u8* bp1 = bp0 + 32ull * 34ull;
          acc0 += f16_to_f32(q8_ld_u16_g(bp0)) * dx0 * (float)(dot16_ss(ld_u32x4(bp0 + 2u), xA0) + dot16_ss(ld_u32x4(bp0 + 18u), xB0))
                + f16_to_f32(q8_ld_u16_g(bp1)) * dx1 * (float)(dot16_ss(ld_u32x4(bp1 + 2u), xA1) + dot16_ss(ld_u32x4(bp1 + 18u), xB1));
        }}
        if (v1_ok) {{
          const u8* bp0 = wp1 + (u64)b * 34ull;
          const u8* bp1 = bp0 + 32ull * 34ull;
          acc1 += f16_to_f32(q8_ld_u16_g(bp0)) * dx0 * (float)(dot16_ss(ld_u32x4(bp0 + 2u), xA0) + dot16_ss(ld_u32x4(bp0 + 18u), xB0))
                + f16_to_f32(q8_ld_u16_g(bp1)) * dx1 * (float)(dot16_ss(ld_u32x4(bp1 + 2u), xA1) + dot16_ss(ld_u32x4(bp1 + 18u), xB1));
        }}
      }}
      if (b < {NB}u) {{
        const float dx = s_dx[b];
        u32x4 xA, xB;
        __builtin_memcpy(&xA, &s_qx[b * 8u], 16);
        __builtin_memcpy(&xB, &s_qx[b * 8u + 4u], 16);
        if (v0_ok) {{
          const u8* bp = wp0 + (u64)b * 34ull;
          acc0 += f16_to_f32(q8_ld_u16_g(bp)) * dx * (float)(dot16_ss(ld_u32x4(bp + 2u), xA) + dot16_ss(ld_u32x4(bp + 18u), xB));
        }}
        if (v1_ok) {{
          const u8* bp = wp1 + (u64)b * 34ull;
          acc1 += f16_to_f32(q8_ld_u16_g(bp)) * dx * (float)(dot16_ss(ld_u32x4(bp + 2u), xA) + dot16_ss(ld_u32x4(bp + 18u), xB));
        }}
      }}
      acc0 = wave_sum(acc0);
      acc1 = wave_sum(acc1);
      if (lane == 0u) {{
        if (v0_ok) {{
          const i32 gi0 = (i32)({v0}u + r0);
          if (q8_cand_better(acc0, gi0, th_v, th_i)) {{
            const u32 pos = __atomic_fetch_add(&s_count, 1u, __ATOMIC_RELAXED);
            sort_v[{topk}u + pos] = acc0;
            sort_i[{topk}u + pos] = gi0;
          }}
        }}
        if (v1_ok) {{
          const i32 gi1 = (i32)({v0}u + r1);
          if (q8_cand_better(acc1, gi1, th_v, th_i)) {{
            const u32 pos = __atomic_fetch_add(&s_count, 1u, __ATOMIC_RELAXED);
            sort_v[{topk}u + pos] = acc1;
            sort_i[{topk}u + pos] = gi1;
          }}
        }}
      }}
    }}
    BAR();
    const u32 cnt = s_count;
    if (cnt > 0u) {{
      if (t_id >= {topk}u + cnt) {{ sort_v[t_id] = -1e38f; sort_i[t_id] = -1; }}
      BAR();
      float mv = sort_v[t_id];
      i32 mi = sort_i[t_id];
      {bitonic_code}
      sort_v[t_id] = mv;
      sort_i[t_id] = mi;
      BAR();
      if (t_id == 0u) {{ s_thresh = sort_v[{topk - 1}u]; s_thresh_id = sort_i[{topk - 1}u]; s_count = 0u; }}
      BAR();
    }}
  }}

  if (t_id < {topk}u) {{
    const u64 out_off = (u64)chunk * {topk}ull + t_id;
    cand_v[out_off] = sort_v[t_id];
    cand_i[out_off] = sort_i[t_id];
  }}
}}
"""

  # Multi-token T >= 2: read W_lm ONCE per T_CHUNK <= 8 tokens, 0-barrier 1-wave 128-elem bitonic merge
  T_CHUNK = min(T, 8)
  N_TC = (T + T_CHUNK - 1) // T_CHUNK
  wave_sort: List[str] = []
  k = 2
  while k <= 128:
    j = k >> 1
    while j >= 1:
      if j >= 32:
        s_shift = j >> 5
        for ja in range(4):
          jb = ja ^ s_shift
          if ja < jb:
            dir_expr = "true" if k == 128 else f"((({ja * 32}) & {k}u) == 0u)"
            wave_sort.append(f"""
        {{
          const bool kb = {dir_expr};
          if (q8_cand_better(wv[{jb}], wi[{jb}], wv[{ja}], wi[{ja}]) == kb) {{
            float tv = wv[{ja}]; i32 ti = wi[{ja}]; wv[{ja}] = wv[{jb}]; wi[{ja}] = wi[{jb}]; wv[{jb}] = tv; wi[{jb}] = ti;
          }}
        }}""")
      else:
        for jj in range(4):
          if k <= 16:
            dir_expr = f"((lane & {k}u) == 0u)"
          elif k == 32:
            dir_expr = "true" if (jj & 1) == 0 else "false"
          elif k == 64:
            dir_expr = "true" if (jj & 2) == 0 else "false"
          else:
            dir_expr = "true"
          wave_sort.append(f"""
        {{
          const float pv = shfl_xor_c_f32<{j}u>(wv[{jj}]);
          const i32 pi = shfl_xor_c_i32<{j}u>(wi[{jj}]);
          const bool kb = (lane < (lane ^ {j}u)) ? ({dir_expr}) : !({dir_expr});
          if (q8_cand_better(pv, pi, wv[{jj}], wi[{jj}]) == kb) {{ wv[{jj}] = pv; wi[{jj}] = pi; }}
        }}""")
      j >>= 1
    k <<= 1
  wave_sort_code = "\n".join(wave_sort)

  return _Q8_HEADER + rf"""
KERNEL({name}, 256)(
    float* __restrict__ cand_v,
    i32* __restrict__ cand_i,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) float top_v[{T_CHUNK}][{topk}];
  __attribute__((shared)) i32 top_i[{T_CHUNK}][{topk}];
  __attribute__((shared)) float buf_v[{T_CHUNK}][64];
  __attribute__((shared)) i32 buf_i[{T_CHUNK}][64];
  __attribute__((shared)) u32 s_count[{T_CHUNK}];
  __attribute__((shared)) float s_thresh[{T_CHUNK}];
  __attribute__((shared)) i32 s_thresh_id[{T_CHUNK}];

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 chunk = wg_id();
  if (chunk >= {n_chunks}u) return;

  const u32 r_start = chunk * {ROWS_PER_CHUNK}u;
  const u32 r_end = (r_start + {ROWS_PER_CHUNK}u < {V_LOCAL}u) ? (r_start + {ROWS_PER_CHUNK}u) : {V_LOCAL}u;

  for (u32 tc = 0u; tc < {N_TC}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    const u32 n_tok = ({T}u - t0 < {T_CHUNK}u) ? ({T}u - t0) : {T_CHUNK}u;
    if (wave < {T_CHUNK}u) {{
      if (lane < {topk}u) {{ top_v[wave][lane] = -1e38f; top_i[wave][lane] = -1; }}
      if (lane + 32u < {topk}u) {{ top_v[wave][lane + 32u] = -1e38f; top_i[wave][lane + 32u] = -1; }}
      if (lane == 0u) {{ s_count[wave] = 0u; s_thresh[wave] = -1e38f; s_thresh_id[wave] = -1; }}
    }}
    BAR();

    for (u32 b0 = r_start; b0 < r_end; b0 += 64u) {{
      const u32 b_end = (b0 + 64u < r_end) ? (b0 + 64u) : r_end;
      for (u32 rbase = b0 + wave * 2u; rbase < b_end; rbase += 16u) {{
        const u32 r0 = rbase, r1 = rbase + 1u;
        const bool v0_ok = (r0 < b_end), v1_ok = (r1 < b_end);
        float acc0[{T_CHUNK}], acc1[{T_CHUNK}];
        #pragma unroll
        for (int tk = 0; tk < {T_CHUNK}; ++tk) {{ acc0[tk] = 0.0f; acc1[tk] = 0.0f; }}

        #pragma clang loop unroll(disable)
        for (u32 b = lane; b < {NB}u; b += 32u) {{
          float d0 = 0.0f, d1 = 0.0f;
          u32x4 qA0 = {{0,0,0,0}}, qB0 = {{0,0,0,0}}, qA1 = {{0,0,0,0}}, qB1 = {{0,0,0,0}};
          if (v0_ok) {{
            const u8* bp = W_lm + (u64)r0 * {ROW_BYTES}ull + (u64)b * 34ull;
            d0 = f16_to_f32(q8_ld_u16_g(bp));
            qA0 = ld_u32x4(bp + 2u); qB0 = ld_u32x4(bp + 18u);
          }}
          if (v1_ok) {{
            const u8* bp = W_lm + (u64)r1 * {ROW_BYTES}ull + (u64)b * 34ull;
            d1 = f16_to_f32(q8_ld_u16_g(bp));
            qA1 = ld_u32x4(bp + 2u); qB1 = ld_u32x4(bp + 18u);
          }}
          const u8* xcur = xq + (u64)t0 * {X_ROW_BYTES}ull + (u64)b * 36ull;
          #pragma unroll
          for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
            if ((u32)tk < n_tok) {{
              const float dx = f16_to_f32(ld_u32(xcur) & 0xffffu);
              const u32x4 xA = ld_u32x4(xcur + 4u), xB = ld_u32x4(xcur + 20u);
              acc0[tk] += d0 * dx * (float)(dot16_ss(qA0, xA) + dot16_ss(qB0, xB));
              acc1[tk] += d1 * dx * (float)(dot16_ss(qA1, xA) + dot16_ss(qB1, xB));
              xcur += {X_ROW_BYTES}ull;
              __builtin_amdgcn_sched_barrier(0);
            }}
          }}
        }}
        #pragma unroll
        for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
          if ((u32)tk < n_tok) {{
            const float s0 = wave_sum(acc0[tk]);
            const float s1 = wave_sum(acc1[tk]);
            if (lane == 0u) {{
              const float tv = s_thresh[tk]; const i32 ti = s_thresh_id[tk];
              if (v0_ok) {{
                const i32 gi0 = (i32)({v0}u + r0);
                if (q8_cand_better(s0, gi0, tv, ti)) {{
                  const u32 pos = __atomic_fetch_add(&s_count[tk], 1u, __ATOMIC_RELAXED);
                  buf_v[tk][pos] = s0; buf_i[tk][pos] = gi0;
                }}
              }}
              if (v1_ok) {{
                const i32 gi1 = (i32)({v0}u + r1);
                if (q8_cand_better(s1, gi1, tv, ti)) {{
                  const u32 pos = __atomic_fetch_add(&s_count[tk], 1u, __ATOMIC_RELAXED);
                  buf_v[tk][pos] = s1; buf_i[tk][pos] = gi1;
                }}
              }}
            }}
          }}
        }}
      }}
      BAR();
      if (wave < n_tok) {{
        const u32 cnt = s_count[wave];
        if (cnt > 0u) {{
          float wv[4]; i32 wi[4];
          wv[0] = (lane < {topk}u) ? top_v[wave][lane] : -1e38f;
          wi[0] = (lane < {topk}u) ? top_i[wave][lane] : -1;
          wv[1] = (lane + 32u < {topk}u) ? top_v[wave][lane + 32u] : -1e38f;
          wi[1] = (lane + 32u < {topk}u) ? top_i[wave][lane + 32u] : -1;
          wv[2] = (lane < cnt) ? buf_v[wave][lane] : -1e38f;
          wi[2] = (lane < cnt) ? buf_i[wave][lane] : -1;
          wv[3] = (lane + 32u < cnt) ? buf_v[wave][lane + 32u] : -1e38f;
          wi[3] = (lane + 32u < cnt) ? buf_i[wave][lane + 32u] : -1;
          {wave_sort_code}
          if (lane < {topk}u) {{ top_v[wave][lane] = wv[0]; top_i[wave][lane] = wi[0]; }}
          if (lane + 32u < {topk}u) {{ top_v[wave][lane + 32u] = wv[1]; top_i[wave][lane + 32u] = wi[1]; }}
          if (lane == (({topk - 1}u) & 31u)) {{
            s_thresh[wave] = ({topk - 1}u < 32u) ? wv[0] : wv[1];
            s_thresh_id[wave] = ({topk - 1}u < 32u) ? wi[0] : wi[1];
            s_count[wave] = 0u;
          }}
        }}
      }}
      BAR();
    }}

    if (wave < n_tok) {{
      const u32 gt = t0 + wave;
      if (lane < {topk}u) {{
        const u64 out_off = ((u64)gt * {n_chunks}ull + (u64)chunk) * {topk}ull + lane;
        cand_v[out_off] = top_v[wave][lane];
        cand_i[out_off] = top_i[wave][lane];
      }}
      if (lane + 32u < {topk}u) {{
        const u64 out_off = ((u64)gt * {n_chunks}ull + (u64)chunk) * {topk}ull + lane + 32u;
        cand_v[out_off] = top_v[wave][lane + 32u];
        cand_i[out_off] = top_i[wave][lane + 32u];
      }}
    }}
    BAR();
  }}
}}
"""


def lm_head_topk_merge_src(
  T: int,
  *,
  n_chunks: int = 64,
  topk: int = 64,
  write_gtt_mbox: bool = False,
  call_id: int = 250,
  sorted_chunks: bool = False,
  name: str = "lm_head_topk_merge",
) -> str:
  TOTAL_CAND = n_chunks * topk
  extra_sig = ", const u64* __restrict__ mbox_vas, const u32* __restrict__ tag_buf" if write_gtt_mbox else ""
  mbox_store = rf'''
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    // 512-byte GTT exchange slot per token: [val0, id0, val1, id1, ..., val63, id63]
    u32* slot = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]) + (u64)tok * ({topk}ull * 2ull);
    st_u32_volatile(slot + t_id * 2u,      __builtin_bit_cast(u32, s_best_v[t_id]));
    st_u32_volatile(slot + t_id * 2u + 1u, (u32)s_best_i[t_id]);''' if write_gtt_mbox else ""
  mbox_flag = rf'''
  BAR();
  if (t_id == 0u) {{
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    sys_fence_release();
    st_u32_volatile(my_flag + tok, tag);
  }}''' if write_gtt_mbox else ""

  if sorted_chunks and topk > 1:
    C_PER_T = (n_chunks + 255) // 256
    return _Q8_HEADER + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out_v,
    i32* __restrict__ out_i,
    const float* __restrict__ cand_v,
    const i32* __restrict__ cand_i{extra_sig}) {{
  __attribute__((shared)) float s_v[8];
  __attribute__((shared)) i32 s_i[8];
  __attribute__((shared)) i32 s_c[8];
  __attribute__((shared)) float s_best_v[{topk}];
  __attribute__((shared)) i32 s_best_i[{topk}];
  __attribute__((shared)) i32 s_win_c;

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 tok = wg_id();
  if (tok >= {T}u) return;

  const u64 base = (u64)tok * {TOTAL_CAND}ull;
  u32 ptr[{C_PER_T}];
  float cv[{C_PER_T}];
  i32 ci[{C_PER_T}];
  #pragma unroll
  for (int m = 0; m < {C_PER_T}; ++m) {{
    const u32 c = t_id + (u32)m * 256u;
    if (c < {n_chunks}u) {{
      ptr[m] = 0u;
      cv[m] = cand_v[base + (u64)c * {topk}ull];
      ci[m] = cand_i[base + (u64)c * {topk}ull];
    }} else {{
      ptr[m] = {topk}u;
      cv[m] = -1e38f;
      ci[m] = -1;
    }}
  }}

  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {topk}u; ++k) {{
    float bv = cv[0];
    i32 bi = ci[0];
    i32 bc = (ci[0] >= 0) ? (i32)t_id : -1;
    #pragma unroll
    for (int m = 1; m < {C_PER_T}; ++m) {{
      const i32 mc = (i32)(t_id + (u32)m * 256u);
      if (q8_cand_better(cv[m], ci[m], bv, bi)) {{
        bv = cv[m]; bi = ci[m]; bc = mc;
      }}
    }}
    {{
      float ov; i32 oi, oc;
      ov = shfl_xor_c_f32<16u>(bv); oi = shfl_xor_c_i32<16u>(bi); oc = shfl_xor_c_i32<16u>(bc);
      if (q8_cand_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; bc = oc; }}
      ov = shfl_xor_c_f32<8u>(bv);  oi = shfl_xor_c_i32<8u>(bi);  oc = shfl_xor_c_i32<8u>(bc);
      if (q8_cand_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; bc = oc; }}
      ov = shfl_xor_c_f32<4u>(bv);  oi = shfl_xor_c_i32<4u>(bi);  oc = shfl_xor_c_i32<4u>(bc);
      if (q8_cand_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; bc = oc; }}
      ov = shfl_xor_c_f32<2u>(bv);  oi = shfl_xor_c_i32<2u>(bi);  oc = shfl_xor_c_i32<2u>(bc);
      if (q8_cand_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; bc = oc; }}
      ov = shfl_xor_c_f32<1u>(bv);  oi = shfl_xor_c_i32<1u>(bi);  oc = shfl_xor_c_i32<1u>(bc);
      if (q8_cand_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; bc = oc; }}
    }}
    if (lane == 0u) {{ s_v[wave] = bv; s_i[wave] = bi; s_c[wave] = bc; }}
    BAR();
    if (t_id == 0u) {{
      float gv = s_v[0]; i32 gi = s_i[0]; i32 gc = s_c[0];
      for (u32 w = 1u; w < 8u; ++w) {{
        if (q8_cand_better(s_v[w], s_i[w], gv, gi)) {{ gv = s_v[w]; gi = s_i[w]; gc = s_c[w]; }}
      }}
      s_best_v[k] = gv;
      s_best_i[k] = gi;
      s_win_c = gc;
    }}
    BAR();
    const i32 win = s_win_c;
    if (win >= 0) {{
      #pragma unroll
      for (int m = 0; m < {C_PER_T}; ++m) {{
        const u32 c = t_id + (u32)m * 256u;
        if ((i32)c == win) {{
          const u32 np = ptr[m] + 1u;
          ptr[m] = np;
          if (np < {topk}u) {{
            cv[m] = cand_v[base + (u64)c * {topk}ull + np];
            ci[m] = cand_i[base + (u64)c * {topk}ull + np];
          }} else {{
            cv[m] = -1e38f;
            ci[m] = -1;
          }}
        }}
      }}
    }}
  }}

  if (t_id < {topk}u) {{
    out_v[(u64)tok * {topk}ull + t_id] = s_best_v[t_id];
    out_i[(u64)tok * {topk}ull + t_id] = s_best_i[t_id];{mbox_store}
  }}{mbox_flag}
}}
"""

  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out_v,
    i32* __restrict__ out_i,
    const float* __restrict__ cand_v,
    const i32* __restrict__ cand_i{extra_sig}) {{
  __attribute__((shared)) float s_v[8];
  __attribute__((shared)) i32 s_i[8];
  __attribute__((shared)) i32 s_pos[8];
  __attribute__((shared)) float s_best_v[{topk}];
  __attribute__((shared)) i32 s_best_i[{topk}];
  __attribute__((shared)) u8 used[{TOTAL_CAND}];

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 tok = wg_id();
  if (tok >= {T}u) return;

  const u64 base = (u64)tok * {TOTAL_CAND}ull;
  for (u32 idx = t_id; idx < {TOTAL_CAND}u; idx += 256u) used[idx] = 0u;
  BAR();

  // Exact iterative top-K selection over {TOTAL_CAND} candidates -> sorted descending (512 B per token)
  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {topk}u; ++k) {{
    float bv = -1e38f;
    i32 bi = -1;
    i32 bp = -1;
    for (u32 idx = t_id; idx < {TOTAL_CAND}u; idx += 256u) {{
      if (used[idx] == 0u) {{
        const float v = cand_v[base + idx];
        const i32 gi = cand_i[base + idx];
        if (gi >= 0 && (v > bv || (v == bv && (bi < 0 || gi < bi)))) {{
          bv = v; bi = gi; bp = (i32)idx;
        }}
      }}
    }}
    {{
      float ov; i32 oi, op;
      ov = shfl_xor_c_f32<16u>(bv); oi = shfl_xor_c_i32<16u>(bi); op = shfl_xor_c_i32<16u>(bp);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {{ bv = ov; bi = oi; bp = op; }}
      ov = shfl_xor_c_f32<8u>(bv);  oi = shfl_xor_c_i32<8u>(bi);  op = shfl_xor_c_i32<8u>(bp);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {{ bv = ov; bi = oi; bp = op; }}
      ov = shfl_xor_c_f32<4u>(bv);  oi = shfl_xor_c_i32<4u>(bi);  op = shfl_xor_c_i32<4u>(bp);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {{ bv = ov; bi = oi; bp = op; }}
      ov = shfl_xor_c_f32<2u>(bv);  oi = shfl_xor_c_i32<2u>(bi);  op = shfl_xor_c_i32<2u>(bp);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {{ bv = ov; bi = oi; bp = op; }}
      ov = shfl_xor_c_f32<1u>(bv);  oi = shfl_xor_c_i32<1u>(bi);  op = shfl_xor_c_i32<1u>(bp);
      if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {{ bv = ov; bi = oi; bp = op; }}
    }}
    if (lane == 0u) {{ s_v[wave] = bv; s_i[wave] = bi; s_pos[wave] = bp; }}
    BAR();
    if (t_id == 0u) {{
      float gv = s_v[0]; i32 gi = s_i[0]; i32 gp = s_pos[0];
      for (u32 w = 1u; w < 8u; ++w) {{
        if (s_i[w] >= 0 && (s_v[w] > gv || (s_v[w] == gv && (gi < 0 || s_i[w] < gi)))) {{
          gv = s_v[w]; gi = s_i[w]; gp = s_pos[w];
        }}
      }}
      s_best_v[k] = gv;
      s_best_i[k] = gi;
      if (gp >= 0) used[gp] = 1u;
    }}
    BAR();
  }}

  if (t_id < {topk}u) {{
    out_v[(u64)tok * {topk}ull + t_id] = s_best_v[t_id];
    out_i[(u64)tok * {topk}ull + t_id] = s_best_i[t_id];{mbox_store}
  }}{mbox_flag}
}}
"""


def lm_head_q8_argmax_src(
  V_LOCAL: int,
  K: int,
  T: int,
  *,
  v0: int = 0,
  n_chunks: int = 128,
  name: str = "lm_head_q8_argmax",
) -> str:
  assert K % 32 == 0 and V_LOCAL >= 1 and n_chunks >= 1
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  ROWS_PER_CHUNK = (V_LOCAL + n_chunks - 1) // n_chunks

  if T == 1:
    return _Q8_HEADER + rf"""
KERNEL({name}, 256)(
    float* __restrict__ chunk_v,
    i32* __restrict__ chunk_i,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) float s_dx[{NB}];
  __attribute__((shared, aligned(16))) u32 s_qx[{NB * 8}];
  __attribute__((shared)) float w_v[8];
  __attribute__((shared)) i32 w_i[8];

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 chunk = wg_id();
  if (chunk >= {n_chunks}u) return;

  for (u32 b = t_id; b < {NB}u; b += 256u) {{
    const u8* xp = xq + (u64)b * 36ull;
    s_dx[b] = f16_to_f32(ld_u32(xp) & 0xffffu);
    const u32x4 x0 = ld_u32x4(xp + 4u), x1 = ld_u32x4(xp + 20u);
    __builtin_memcpy(&s_qx[b * 8u], &x0, 16);
    __builtin_memcpy(&s_qx[b * 8u + 4u], &x1, 16);
  }}
  BAR();

  const u32 r_start = chunk * {ROWS_PER_CHUNK}u;
  const u32 r_end = (r_start + {ROWS_PER_CHUNK}u < {V_LOCAL}u) ? (r_start + {ROWS_PER_CHUNK}u) : {V_LOCAL}u;
  float best_v = -1e38f;
  i32 best_i = -1;

  for (u32 rbase = r_start + wave * 2u; rbase < r_end; rbase += 16u) {{
    const u32 r0 = rbase, r1 = rbase + 1u;
    const bool v0_ok = (r0 < r_end), v1_ok = (r1 < r_end);
    const u8* wp0 = W_lm + (u64)(v0_ok ? r0 : 0u) * {ROW_BYTES}ull;
    const u8* wp1 = W_lm + (u64)(v1_ok ? r1 : 0u) * {ROW_BYTES}ull;
    float acc0 = 0.0f, acc1 = 0.0f;
    u32 b = lane;
    #pragma clang loop unroll(disable)
    for (; b + 32u < {NB}u; b += 64u) {{
      const float dx0 = s_dx[b], dx1 = s_dx[b + 32u];
      u32x4 xA0, xB0, xA1, xB1;
      __builtin_memcpy(&xA0, &s_qx[b * 8u], 16);
      __builtin_memcpy(&xB0, &s_qx[b * 8u + 4u], 16);
      __builtin_memcpy(&xA1, &s_qx[(b + 32u) * 8u], 16);
      __builtin_memcpy(&xB1, &s_qx[(b + 32u) * 8u + 4u], 16);
      if (v0_ok) {{
        const u8* bp0 = wp0 + (u64)b * 34ull;
        const u8* bp1 = bp0 + 32ull * 34ull;
        acc0 += f16_to_f32(q8_ld_u16_g(bp0)) * dx0 * (float)(dot16_ss(ld_u32x4(bp0 + 2u), xA0) + dot16_ss(ld_u32x4(bp0 + 18u), xB0))
              + f16_to_f32(q8_ld_u16_g(bp1)) * dx1 * (float)(dot16_ss(ld_u32x4(bp1 + 2u), xA1) + dot16_ss(ld_u32x4(bp1 + 18u), xB1));
      }}
      if (v1_ok) {{
        const u8* bp0 = wp1 + (u64)b * 34ull;
        const u8* bp1 = bp0 + 32ull * 34ull;
        acc1 += f16_to_f32(q8_ld_u16_g(bp0)) * dx0 * (float)(dot16_ss(ld_u32x4(bp0 + 2u), xA0) + dot16_ss(ld_u32x4(bp0 + 18u), xB0))
              + f16_to_f32(q8_ld_u16_g(bp1)) * dx1 * (float)(dot16_ss(ld_u32x4(bp1 + 2u), xA1) + dot16_ss(ld_u32x4(bp1 + 18u), xB1));
      }}
    }}
    if (b < {NB}u) {{
      const float dx = s_dx[b];
      u32x4 xA, xB;
      __builtin_memcpy(&xA, &s_qx[b * 8u], 16);
      __builtin_memcpy(&xB, &s_qx[b * 8u + 4u], 16);
      if (v0_ok) {{
        const u8* bp = wp0 + (u64)b * 34ull;
        acc0 += f16_to_f32(q8_ld_u16_g(bp)) * dx * (float)(dot16_ss(ld_u32x4(bp + 2u), xA) + dot16_ss(ld_u32x4(bp + 18u), xB));
      }}
      if (v1_ok) {{
        const u8* bp = wp1 + (u64)b * 34ull;
        acc1 += f16_to_f32(q8_ld_u16_g(bp)) * dx * (float)(dot16_ss(ld_u32x4(bp + 2u), xA) + dot16_ss(ld_u32x4(bp + 18u), xB));
      }}
    }}
    acc0 = wave_sum(acc0);
    acc1 = wave_sum(acc1);
    if (v0_ok) {{
      const i32 gi0 = (i32)({v0}u + r0);
      if (q8_cand_better(acc0, gi0, best_v, best_i)) {{ best_v = acc0; best_i = gi0; }}
    }}
    if (v1_ok) {{
      const i32 gi1 = (i32)({v0}u + r1);
      if (q8_cand_better(acc1, gi1, best_v, best_i)) {{ best_v = acc1; best_i = gi1; }}
    }}
  }}
  if (lane == 0u) {{ w_v[wave] = best_v; w_i[wave] = best_i; }}
  BAR();
  if (t_id == 0u) {{
    float gv = w_v[0]; i32 gi = w_i[0];
    for (u32 w = 1u; w < 8u; ++w) {{
      if (q8_cand_better(w_v[w], w_i[w], gv, gi)) {{ gv = w_v[w]; gi = w_i[w]; }}
    }}
    chunk_v[chunk] = gv;
    chunk_i[chunk] = gi;
  }}
}}
"""

  T_CHUNK = min(T, 8)
  N_TC = (T + T_CHUNK - 1) // T_CHUNK
  return _Q8_HEADER + rf"""
KERNEL({name}, 256)(
    float* __restrict__ chunk_v,
    i32* __restrict__ chunk_i,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) float w_v[{T_CHUNK}][8];
  __attribute__((shared)) i32 w_i[{T_CHUNK}][8];

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 chunk = wg_id();
  if (chunk >= {n_chunks}u) return;

  const u32 r_start = chunk * {ROWS_PER_CHUNK}u;
  const u32 r_end = (r_start + {ROWS_PER_CHUNK}u < {V_LOCAL}u) ? (r_start + {ROWS_PER_CHUNK}u) : {V_LOCAL}u;

  for (u32 tc = 0u; tc < {N_TC}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    const u32 n_tok = ({T}u - t0 < {T_CHUNK}u) ? ({T}u - t0) : {T_CHUNK}u;
    float best_v[{T_CHUNK}];
    i32 best_i[{T_CHUNK}];
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) {{ best_v[tk] = -1e38f; best_i[tk] = -1; }}

    for (u32 rbase = r_start + wave * 2u; rbase < r_end; rbase += 16u) {{
      const u32 r0 = rbase, r1 = rbase + 1u;
      const bool v0_ok = (r0 < r_end), v1_ok = (r1 < r_end);
      float acc0[{T_CHUNK}], acc1[{T_CHUNK}];
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{ acc0[tk] = 0.0f; acc1[tk] = 0.0f; }}

      #pragma clang loop unroll(disable)
      for (u32 b = lane; b < {NB}u; b += 32u) {{
        float d0 = 0.0f, d1 = 0.0f;
        u32x4 qA0 = {{0,0,0,0}}, qB0 = {{0,0,0,0}}, qA1 = {{0,0,0,0}}, qB1 = {{0,0,0,0}};
        if (v0_ok) {{
          const u8* bp = W_lm + (u64)r0 * {ROW_BYTES}ull + (u64)b * 34ull;
          d0 = f16_to_f32(q8_ld_u16_g(bp));
          qA0 = ld_u32x4(bp + 2u); qB0 = ld_u32x4(bp + 18u);
        }}
        if (v1_ok) {{
          const u8* bp = W_lm + (u64)r1 * {ROW_BYTES}ull + (u64)b * 34ull;
          d1 = f16_to_f32(q8_ld_u16_g(bp));
          qA1 = ld_u32x4(bp + 2u); qB1 = ld_u32x4(bp + 18u);
        }}
        const u8* xcur = xq + (u64)t0 * {X_ROW_BYTES}ull + (u64)b * 36ull;
        #pragma unroll
        for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
          if ((u32)tk < n_tok) {{
            const float dx = f16_to_f32(ld_u32(xcur) & 0xffffu);
            const u32x4 xA = ld_u32x4(xcur + 4u), xB = ld_u32x4(xcur + 20u);
            acc0[tk] += d0 * dx * (float)(dot16_ss(qA0, xA) + dot16_ss(qB0, xB));
            acc1[tk] += d1 * dx * (float)(dot16_ss(qA1, xA) + dot16_ss(qB1, xB));
            xcur += {X_ROW_BYTES}ull;
            __builtin_amdgcn_sched_barrier(0);
          }}
        }}
      }}
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        if ((u32)tk < n_tok) {{
          const float s0 = wave_sum(acc0[tk]);
          const float s1 = wave_sum(acc1[tk]);
          if (v0_ok) {{
            const i32 gi0 = (i32)({v0}u + r0);
            if (q8_cand_better(s0, gi0, best_v[tk], best_i[tk])) {{ best_v[tk] = s0; best_i[tk] = gi0; }}
          }}
          if (v1_ok) {{
            const i32 gi1 = (i32)({v0}u + r1);
            if (q8_cand_better(s1, gi1, best_v[tk], best_i[tk])) {{ best_v[tk] = s1; best_i[tk] = gi1; }}
          }}
        }}
      }}
    }}
    if (lane == 0u) {{
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{ w_v[tk][wave] = best_v[tk]; w_i[tk][wave] = best_i[tk]; }}
    }}
    BAR();
    if (wave < n_tok && lane == 0u) {{
      float gv = w_v[wave][0]; i32 gi = w_i[wave][0];
      for (u32 w = 1u; w < 8u; ++w) {{
        if (q8_cand_better(w_v[wave][w], w_i[wave][w], gv, gi)) {{ gv = w_v[wave][w]; gi = w_i[wave][w]; }}
      }}
      chunk_v[(u64)(t0 + wave) * {n_chunks}ull + chunk] = gv;
      chunk_i[(u64)(t0 + wave) * {n_chunks}ull + chunk] = gi;
    }}
    BAR();
  }}
}}
"""


def lm_head_q8_indexed_src(
  V_PRUNED: int,
  K: int,
  T: int,
  *,
  name: str = "lm_head_q8_indexed",
) -> str:
  """DFlash2 pruned-vocab indexed Q8_0 LM head: computes logits only for vocab_ids[0..V_PRUNED-1]."""
  assert K % 32 == 0 and V_PRUNED >= 1 and 1 <= T <= 16
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  return _Q8_HEADER + rf"""
KERNEL({name}, 256)(
    float* __restrict__ logits,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq,
    const i32* __restrict__ vocab_ids) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 pidx = wg_id() * 8u + wave;
  if (pidx >= {V_PRUNED}u) return;
  const i32 row_id = vocab_ids[pidx];
  if (row_id < 0) {{
    if (lane == 0u) {{
      for (u32 t = 0u; t < {T}u; ++t) logits[(u64)t * {V_PRUNED}ull + pidx] = -1e38f;
    }}
    return;
  }}
  const u8* row_ptr = W_lm + (u64)(u32)row_id * {ROW_BYTES}ull;

  float acc[{T}];
  #pragma unroll
  for (int tk = 0; tk < {T}; ++tk) acc[tk] = 0.0f;

  #pragma clang loop unroll(disable)
  for (u32 b = lane; b < {NB}u; b += 32u) {{
    const u8* bp = row_ptr + (u64)b * 34ull;
    const float dw = f16_to_f32(q8_ld_u16_g(bp));
    const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
    const u8* xcur = xq + (u64)b * 36ull;
    #pragma unroll
    for (int tk = 0; tk < {T}; ++tk) {{
      const float dx = f16_to_f32(ld_u32(xcur) & 0xffffu);
      const u32x4 xA = ld_u32x4(xcur + 4u), xB = ld_u32x4(xcur + 20u);
      acc[tk] += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
      xcur += {X_ROW_BYTES}ull;
      __builtin_amdgcn_sched_barrier(0);
    }}
  }}
  #pragma unroll
  for (int tk = 0; tk < {T}; ++tk) {{
    const float s = wave_sum(acc[tk]);
    if (lane == 0u) logits[(u64)tk * {V_PRUNED}ull + pidx] = s;
  }}
}}
"""


def _lm_head_eff_chunks(V_local: int, T: int, n_chunks: int, min_rows_per_chunk: int) -> int:
  max_chunks = max(1, V_local // max(min_rows_per_chunk, 1))
  if V_local >= 16384:
    if min_rows_per_chunk <= 1:
      target = 768 if T == 1 else 256
    else:
      target = 384 if T == 1 else 256
    return min(max_chunks, max(n_chunks, target))
  return min(max_chunks, n_chunks)


def lm_head_q8_topk(
  w_lm_q8: Tensor,
  xq_q8_1: Tensor,
  V_local: int,
  K: int,
  T: int,
  *,
  v0: int = 0,
  topk: int = 64,
  n_chunks: int = 64,
  mbox_vas: Optional[Tensor] = None,
  tag_buf: Optional[Tensor] = None,
  call_id: int = 250,
) -> Tuple[Tensor, Tensor]:
  """Vocab-sharded streaming Q8_0 LM head -> exact local top-K (val[T, K], global_id[T, K])."""
  dev, arch = w_lm_q8.device, get_device_arch(w_lm_q8.device)
  eff_chunks = _lm_head_eff_chunks(V_local, T, n_chunks, topk)
  name1 = f"lm_head_q8_topk_s1_v{V_local}_k{K}_t{T}_v0_{v0}_c{eff_chunks}_k{topk}"
  src1 = lm_head_q8_topk_stage1_src(V_local, K, T, v0=v0, n_chunks=eff_chunks, topk=topk, name=name1)
  cand_v = Tensor.empty(T * eff_chunks * topk, dtype=dtypes.float32, device=dev)
  cand_i = Tensor.empty(T * eff_chunks * topk, dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=2 * T * V_local * K, mem=V_local * (K // 32) * 34 + T * eff_chunks * topk * 8)
  s1 = cand_v.custom_kernel(
    cand_i, w_lm_q8.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name1, src1, eff_chunks, 256, est1, arch),
  )

  write_mbox = mbox_vas is not None
  if write_mbox and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")
  name2 = f"lm_head_topk_merge_t{T}_c{eff_chunks}_k{topk}_sc" + (f"_gtt{call_id}" if write_mbox else "")
  src2 = lm_head_topk_merge_src(
    T, n_chunks=eff_chunks, topk=topk, write_gtt_mbox=write_mbox, call_id=call_id, sorted_chunks=True, name=name2,
  )
  out_v = Tensor.empty(T * topk, dtype=dtypes.float32, device=dev)
  out_i = Tensor.empty(T * topk, dtype=dtypes.int32, device=dev)
  merge_args: List[Tensor] = [out_i, s1[0], s1[1]]
  if write_mbox:
    merge_args.append(mbox_vas.reshape(-1))
    merge_args.append(tag_buf.reshape(-1))
  est2 = Estimates(ops=T * eff_chunks * topk, mem=T * eff_chunks * topk * 8)
  s2 = out_v.custom_kernel(*merge_args, fxn=make_program_fxn(name2, src2, T, 256, est2, arch))
  return s2[0].reshape(T, topk), s2[1].reshape(T, topk)


def lm_head_q8_argmax(
  w_lm_q8: Tensor,
  xq_q8_1: Tensor,
  V_local: int,
  K: int,
  T: int,
  *,
  v0: int = 0,
  n_chunks: int = 128,
  mbox_vas: Optional[Tensor] = None,
  tag_buf: Optional[Tensor] = None,
  call_id: int = 251,
) -> Tuple[Tensor, Tensor]:
  """Vocab-sharded streaming Q8_0 LM head -> exact local greedy argmax (best_v[T], global_id[T])."""
  dev, arch = w_lm_q8.device, get_device_arch(w_lm_q8.device)
  eff_chunks = _lm_head_eff_chunks(V_local, T, n_chunks, 1)
  name1 = f"lm_head_q8_argmax_v{V_local}_k{K}_t{T}_v0_{v0}_c{eff_chunks}"
  src1 = lm_head_q8_argmax_src(V_local, K, T, v0=v0, n_chunks=eff_chunks, name=name1)
  cv = Tensor.empty(T * eff_chunks, dtype=dtypes.float32, device=dev)
  ci = Tensor.empty(T * eff_chunks, dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=2 * T * V_local * K, mem=V_local * (K // 32) * 34 + T * eff_chunks * 8)
  s1 = cv.custom_kernel(
    ci, w_lm_q8.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name1, src1, eff_chunks, 256, est1, arch),
  )
  write_mbox = mbox_vas is not None
  if write_mbox and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")
  name2 = f"lm_head_argmax_merge_t{T}_c{eff_chunks}" + (f"_gtt{call_id}" if write_mbox else "")
  src2 = lm_head_topk_merge_src(T, n_chunks=eff_chunks, topk=1, write_gtt_mbox=write_mbox, call_id=call_id, name=name2)
  bv = Tensor.empty(T, dtype=dtypes.float32, device=dev)
  bi = Tensor.empty(T, dtype=dtypes.int32, device=dev)
  merge_args: List[Tensor] = [bi, s1[0], s1[1]]
  if write_mbox:
    merge_args.append(mbox_vas.reshape(-1))
    merge_args.append(tag_buf.reshape(-1))
  s2 = bv.custom_kernel(*merge_args, fxn=make_program_fxn(name2, src2, T, 256, Estimates(ops=T * eff_chunks, mem=T * eff_chunks * 8), arch))
  return s2[0].reshape(T), s2[1].reshape(T)


def lm_head_q8_indexed(
  w_lm_q8: Tensor,
  xq_q8_1: Tensor,
  vocab_ids: Tensor,
  V_pruned: int,
  K: int,
  T: int,
) -> Tensor:
  """DFlash2 pruned-vocab Q8_0 LM head computing logits[T, V_pruned] for indexed vocab_ids."""
  dev, arch = w_lm_q8.device, get_device_arch(w_lm_q8.device)
  n_wg = (V_pruned + 7) // 8
  name = f"lm_head_q8_indexed_v{V_pruned}_k{K}_t{T}"
  src = lm_head_q8_indexed_src(V_pruned, K, T, name=name)
  logits = Tensor.empty(T * V_pruned, dtype=dtypes.float32, device=dev)
  est = Estimates(ops=2 * T * V_pruned * K, mem=V_pruned * (K // 32) * 34 + T * V_pruned * 4)
  return logits.custom_kernel(
    w_lm_q8.reshape(-1), xq_q8_1.reshape(-1), vocab_ids.reshape(-1),
    fxn=make_program_fxn(name, src, n_wg, 256, est, arch),
  )[0].reshape(T, V_pruned)


def get_q8_linear_verification_kernels() -> Dict[str, str]:
  """Return representative (kernel_name -> HIP source) pairs for offline gfx1100 verification."""
  return {
    "quantize_f32_to_q8_1_t16_k2560": quantize_f32_to_q8_1_src(16, 2560, name="quantize_f32_to_q8_1_t16_k2560"),
    "quantize_bf16_to_q8_1_t16_k2560": quantize_bf16_to_q8_1_src(16, 2560, name="quantize_bf16_to_q8_1_t16_k2560"),
    "q8_gemv_t_2560_2560_t1": q8_gemv_t_src(2560, 2560, 1, name="q8_gemv_t_2560_2560_t1"),
    "q8_gemv_t_2560_2560_t1_gtt": q8_gemv_t_src(2560, 2560, 1, write_gtt_mbox=True, call_id=1, name="q8_gemv_t_2560_2560_t1_gtt"),
    "q8_gemv_t_6144_2560_t8_br": q8_gemv_t_src(6144, 2560, 8, has_bias=True, has_residual=True, name="q8_gemv_t_6144_2560_t8_br"),
    "q8_gemv_t_2560_6144_t16_gtt": q8_gemv_t_src(2560, 6144, 16, write_gtt_mbox=True, call_id=2, name="q8_gemv_t_2560_6144_t16_gtt"),
    "q8_wmma_prefill_6144_2560_t2048": q8_wmma_prefill_src(6144, 2560, 2048, has_residual=True, name="q8_wmma_prefill_6144_2560_t2048"),
    "q8_wmma_prefill_fused2_320_320_2560_t2048": q8_wmma_prefill_fused2_src(320, 320, 2560, 2048, name="q8_wmma_prefill_fused2_320_320_2560_t2048"),
    "q8_wmma_prefill_fused3_6144_256_256_2560_t2048": q8_wmma_prefill_fused3_src(6144, 256, 256, 2560, 2048, name="q8_wmma_prefill_fused3_6144_256_256_2560_t2048"),
    "lm_head_q8_topk_s1_v124160_t1": lm_head_q8_topk_stage1_src(124160, 2560, 1, v0=0, n_chunks=384, topk=64, name="lm_head_q8_topk_s1_v124160_t1"),
    "lm_head_q8_topk_s1_v124160_t8": lm_head_q8_topk_stage1_src(124160, 2560, 8, v0=0, n_chunks=256, topk=64, name="lm_head_q8_topk_s1_v124160_t8"),
    "lm_head_topk_merge_t1_gtt": lm_head_topk_merge_src(1, n_chunks=384, topk=64, write_gtt_mbox=True, sorted_chunks=True, name="lm_head_topk_merge_t1_gtt"),
    "lm_head_q8_argmax_v124160_t8": lm_head_q8_argmax_src(124160, 2560, 8, v0=124160, n_chunks=256, name="lm_head_q8_argmax_v124160_t8"),
    "lm_head_q8_indexed_v32768_t8": lm_head_q8_indexed_src(32768, 2560, 8, name="lm_head_q8_indexed_v32768_t8"),
  }

"""RDNA3 (gfx1100) direct raw-Q8_0 linear, INT8 WMMA prefill, Q8_1 quant, and vocab-sharded LM head kernels.

All linear kernels consume raw GGUF Q8_0 weights (34 bytes per 32 weights: f16 d + i8 qs[32]) directly
with ZERO FP16 dequant buffer and ZERO duplicate packed weight copy, paired with GGUF block_q8_1
activations (36 bytes per 32 elements: f16 d, f16 s, i8 qs[32]).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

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
  if N >= 256 and T >= 512:
    return (128, 128, 256)
  if N >= 128 and T >= 128:
    return (128, 64, 256)
  return (64, 64, 128)


def q8_wmma_prefill_src(
  N: int,
  K: int,
  T: int,
  *,
  has_bias: bool = False,
  has_residual: bool = False,
  name: str = "q8_wmma_prefill",
) -> str:
  assert K % 32 == 0 and T >= 1 and N >= 1
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  BM, BT, NT = _wmma_tile_cfg(N, T)
  NW = NT // 32
  WM = 4 if BM == 128 else 2
  WT = NW // WM
  RT = BM // (WM * 16)
  TT = BT // (WT * 16)
  NTT = (T + BT - 1) // BT

  LDS_A = BM * 32
  LDS_B = BT * 32
  LDS_SWS = BM * 4
  LDS_SXS = BT * 4
  STAGE_BYTES = LDS_A + LDS_B + LDS_SWS + LDS_SXS
  EP_BYTES = NW * 16 * 17 * 4
  TOTAL_LDS = max(2 * STAGE_BYTES, EP_BYTES)

  extra_params: List[str] = []
  if has_bias:
    extra_params.append("const float* __restrict__ bias")
  if has_residual:
    extra_params.append("const float* __restrict__ res")
  extra_sig = (", " + ", ".join(extra_params)) if extra_params else ""

  a_decl = "const u32 ar = t >> 1; const u32 ac = t & 1u; const bool a_act = true;" if BM * 2 == NT else "const u32 ar = t >> 2; const u32 ac = t & 1u; const bool a_act = ((t & 2u) == 0u);"
  if BT * 2 == NT:
    b_decl = "const u32 br = t >> 1; const u32 bc = t & 1u; const bool b_act = true;"
  else:
    b_decl = "const u32 br = t >> 2; const u32 bc = t & 1u; const bool b_act = ((t & 2u) == 0u);"

  return _Q8_HEADER + rf"""
KERNEL({name}, {NT})(float* __restrict__ y, const u8* __restrict__ W, const u8* __restrict__ xq{extra_sig}) {{
  // Double-buffered XOR-swizzled LDS staging (<=18.4KB -> 3-4 WGs/WGP) + coalesced 64B-sector epilogue
  __attribute__((shared, aligned(16))) u8 smem[{TOTAL_LDS}];
  u8* As0 = smem; u8* Bs0 = As0 + {LDS_A}; float* sws0 = (float*)(Bs0 + {LDS_B}); float* sxs0 = sws0 + {BM};
  u8* As1 = smem + {STAGE_BYTES}; u8* Bs1 = As1 + {LDS_A}; float* sws1 = (float*)(Bs1 + {LDS_B}); float* sxs1 = sws1 + {BM};

  const u32 t = tid();
  const u32 row0 = (wg_id() / {NTT}u) * {BM}u;
  const u32 tok0 = (wg_id() % {NTT}u) * {BT}u;

  f32x4 acc[{RT}][{TT}][2];
  #pragma unroll
  for (int a = 0; a < {RT}; ++a)
    #pragma unroll
    for (int b = 0; b < {TT}; ++b)
      acc[a][b][0] = acc[a][b][1] = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

  {a_decl}
  const u32 ac_sw = ac ^ ((ar >> 2) & 1u);
  const u32 gar = (row0 + ar < {N}u) ? (row0 + ar) : ({N - 1}u);
  const u8* a_base = W + (u64)gar * {ROW_BYTES}ull;
  const u32 apr = (ar & ~15u) | ((ar & 1u) << 3) | ((ar & 15u) >> 1);

  {b_decl}
  const u32 bc_sw = bc ^ ((br >> 2) & 1u);
  const u32 gbr = (tok0 + br < {T}u) ? (tok0 + br) : ({T - 1}u);
  const u8* b_base = xq + (u64)gbr * {X_ROW_BYTES}ull;

  // Stage 0 prefetch into LDS buffer 0
  {{
    if (a_act) {{
      const u32x4 wv = ld_u32x4(a_base + 2u + ac * 16u);
      __builtin_memcpy(As0 + ar * 32u + ac_sw * 16u, &wv, 16);
      if (ac == 0u) sws0[apr] = f16_to_f32(q8_ld_u16_g(a_base));
    }}
    if (b_act) {{
      const u32x4 xv = ld_u32x4(b_base + 4u + bc * 16u);
      __builtin_memcpy(Bs0 + br * 32u + bc_sw * 16u, &xv, 16);
      if (bc == 0u) sxs0[br] = f16_to_f32(ld_u32(b_base) & 0xffffu);
    }}
  }}
  BAR();

  const u32 lane = lane_id();
  const u32 wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const u32 wr = wave / {WT}u;
  const u32 wt = wave % {WT}u;
  const u32 l16 = lane & 15u;
  const u32 h = lane >> 4;

  #pragma clang loop unroll(disable)
  for (u32 b = 0u; b < {NB}u; ++b) {{
    u8* curA = (b & 1u) ? As1 : As0; u8* curB = (b & 1u) ? Bs1 : Bs0;
    float* cur_sws = (b & 1u) ? sws1 : sws0; float* cur_sxs = (b & 1u) ? sxs1 : sxs0;
    u8* nxtA = (b & 1u) ? As0 : As1; u8* nxtB = (b & 1u) ? Bs0 : Bs1;
    float* nxt_sws = (b & 1u) ? sws0 : sws1; float* nxt_sxs = (b & 1u) ? sxs0 : sxs1;

    u32x4 pwv = {{0,0,0,0}}, pxv = {{0,0,0,0}};
    float pws = 0.0f, pxs = 0.0f;
    if (b + 1u < {NB}u) {{
      if (a_act) {{
        const u8* bp = a_base + (u64)(b + 1u) * 34ull;
        pwv = ld_u32x4(bp + 2u + ac * 16u);
        if (ac == 0u) pws = f16_to_f32(q8_ld_u16_g(bp));
      }}
      if (b_act) {{
        const u8* xp = b_base + (u64)(b + 1u) * 36ull;
        pxv = ld_u32x4(xp + 4u + bc * 16u);
        if (bc == 0u) pxs = f16_to_f32(ld_u32(xp) & 0xffffu);
      }}
    }}
    __builtin_amdgcn_sched_barrier(0);

    i32x4 a0[{RT}], a1[{RT}];
    f32x4 sw0_h[{RT}], sw1_h[{RT}];
    #pragma unroll
    for (int rt = 0; rt < {RT}; ++rt) {{
      const u32 r = wr * {RT * 16}u + (u32)rt * 16u + l16;
      const u32 c0 = (r >> 2) & 1u;
      __builtin_memcpy(&a0[rt], curA + r * 32u + c0 * 16u, 16);
      __builtin_memcpy(&a1[rt], curA + r * 32u + (1u ^ c0) * 16u, 16);
      __builtin_memcpy(&sw0_h[rt], &cur_sws[wr * {RT * 16}u + (u32)rt * 16u + h * 8u], 16);
      __builtin_memcpy(&sw1_h[rt], &cur_sws[wr * {RT * 16}u + (u32)rt * 16u + h * 8u + 4u], 16);
    }}

    #pragma unroll
    for (int tt = 0; tt < {TT}; ++tt) {{
      const u32 tk = wt * {TT * 16}u + (u32)tt * 16u + l16;
      const u32 c0 = (tk >> 2) & 1u;
      i32x4 b0, b1;
      __builtin_memcpy(&b0, curB + tk * 32u + c0 * 16u, 16);
      __builtin_memcpy(&b1, curB + tk * 32u + (1u ^ c0) * 16u, 16);
      const float sx = cur_sxs[tk];
      #pragma unroll
      for (int rt = 0; rt < {RT}; ++rt) {{
        i32x8 ci = (i32x8){{0, 0, 0, 0, 0, 0, 0, 0}};
        ci = wmma_i8_i32(a0[rt], b0, ci);
        ci = wmma_i8_i32(a1[rt], b1, ci);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
          acc[rt][tt][0][i] += (float)ci[i]     * (sw0_h[rt][i] * sx);
          acc[rt][tt][1][i] += (float)ci[i + 4] * (sw1_h[rt][i] * sx);
        }}
      }}
      __builtin_amdgcn_sched_barrier(0);
    }}

    if (b + 1u < {NB}u) {{
      if (a_act) {{
        __builtin_memcpy(nxtA + ar * 32u + ac_sw * 16u, &pwv, 16);
        if (ac == 0u) nxt_sws[apr] = pws;
      }}
      if (b_act) {{
        __builtin_memcpy(nxtB + br * 32u + bc_sw * 16u, &pxv, 16);
        if (bc == 0u) nxt_sxs[br] = pxs;
      }}
    }}
    BAR();
  }}

  // Coalesced 64B-sector epilogue per 16-row tile
  float* ep = (float*)smem + wave * (16u * 17u);
  #pragma unroll
  for (int tt = 0; tt < {TT}; ++tt) {{
    const u32 tbase = tok0 + wt * {TT * 16}u + (u32)tt * 16u;
    #pragma unroll
    for (int rt = 0; rt < {RT}; ++rt) {{
      BAR();
      #pragma unroll
      for (int i = 0; i < 4; ++i) {{
        ep[l16 * 17u + 2u * (u32)i + h]        = acc[rt][tt][0][i];
        ep[l16 * 17u + 2u * ((u32)i + 4u) + h] = acc[rt][tt][1][i];
      }}
      BAR();
      const u32 r = row0 + wr * {RT * 16}u + (u32)rt * 16u + lane;
      if (lane < 16u && r < {N}u) {{
        {"const float bv = bias[r];" if has_bias else ""}
        for (u32 tk = 0u; tk < 16u; ++tk) {{
          const u32 tok = tbase + tk;
          if (tok < {T}u) {{
            const u64 oi = (u64)tok * {N}ull + r;
            float v = ep[tk * 17u + lane];
            {"v += bv;" if has_bias else ""}
            {"v += res[oi];" if has_residual else ""}
            y[oi] = v;
          }}
        }}
      }}
    }}
  }}
}}
"""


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
  """Direct raw Q8_0 INT8 WMMA prefill GEMM (128x64 / 64x64 tiles, v_wmma_i32_16x16x16_iu8_w32)."""
  dev, arch = w_q8.device, get_device_arch(w_q8.device)
  BM, BT, NT = _wmma_tile_cfg(N, T)
  n_wg = ((N + BM - 1) // BM) * ((T + BT - 1) // BT)
  suffix = ("_b" if bias is not None else "") + ("_r" if residual is not None else "")
  name = f"q8_wmma_prefill_{N}_{K}_t{T}{suffix}"
  src = q8_wmma_prefill_src(
    N, K, T,
    has_bias=(bias is not None),
    has_residual=(residual is not None),
    name=name,
  )
  y = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
  args: List[Tensor] = [w_q8.reshape(-1), xq_q8_1.reshape(-1)]
  if bias is not None:
    args.append(bias.reshape(-1))
  if residual is not None:
    args.append(residual.reshape(-1))
  est = Estimates(ops=2 * T * N * K, mem=N * (K // 32) * 34 + T * (K // 32) * 36 + T * N * 4)
  return y.custom_kernel(*args, fxn=make_program_fxn(name, src, n_wg, NT, est, arch))[0].reshape(T, N)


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
    "lm_head_q8_topk_s1_v124160_t1": lm_head_q8_topk_stage1_src(124160, 2560, 1, v0=0, n_chunks=384, topk=64, name="lm_head_q8_topk_s1_v124160_t1"),
    "lm_head_q8_topk_s1_v124160_t8": lm_head_q8_topk_stage1_src(124160, 2560, 8, v0=0, n_chunks=256, topk=64, name="lm_head_q8_topk_s1_v124160_t8"),
    "lm_head_topk_merge_t1_gtt": lm_head_topk_merge_src(1, n_chunks=384, topk=64, write_gtt_mbox=True, sorted_chunks=True, name="lm_head_topk_merge_t1_gtt"),
    "lm_head_q8_argmax_v124160_t8": lm_head_q8_argmax_src(124160, 2560, 8, v0=124160, n_chunks=256, name="lm_head_q8_argmax_v124160_t8"),
    "lm_head_q8_indexed_v32768_t8": lm_head_q8_indexed_src(32768, 2560, 8, name="lm_head_q8_indexed_v32768_t8"),
  }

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
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(u8* __restrict__ yq, const u8* __restrict__ x_bf16) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 blk = wg_id() * 8u + wave;
  if (blk >= {TOTAL_BLKS}u) return;
  const float xi = bf16_to_f32(ld_u16(x_bf16 + ((u64)blk * 32ull + lane) * 2ull));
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
  # R=2 for BF16 pair packing when write_gtt_mbox=True, or T<=6 & N>=256
  if write_gtt_mbox:
    R = 2
  elif T == 1 and N >= 256:
    R = 2
  elif T <= 6 and N >= 512:
    R = 2
  else:
    R = 1
  # Process tokens in chunks of <= 8 so VGPR count stays <= 80 with ZERO register spills even at T=16!
  T_CHUNK = min(T, 8)
  N_CHUNKS = (T + T_CHUNK - 1) // T_CHUNK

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
    # High-MLP K-unroll by 2 (64 blocks/iter) saturating 960 GB/s GDDR6 at T=1
    k_loop = rf"""
  float acc[{R}];
  #pragma unroll
  for (int r = 0; r < {R}; ++r) acc[r] = 0.0f;

  u32 b = lane;
  for (; b + 32u < {NB}u; b += 64u) {{
    const u8* xp0 = xq + (u64)b * 36ull;
    const u8* xp1 = xp0 + 32ull * 36ull;
    const float xs0 = f16_to_f32(ld_u16(xp0));
    const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
    const float xs1 = f16_to_f32(ld_u16(xp1));
    const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < {N}u) {{
        const u8* bp0 = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        const u8* bp1 = bp0 + 32ull * 34ull;
        const float d0 = f16_to_f32(ld_u16(bp0));
        const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
        const float d1 = f16_to_f32(ld_u16(bp1));
        const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
        acc[r] += d0 * xs0 * (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0))
                + d1 * xs1 * (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1));
      }}
    }}
  }}
  if (b < {NB}u) {{
    const u8* xp = xq + (u64)b * 36ull;
    const float xsv = f16_to_f32(ld_u16(xp));
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; ++r) {{
      const u32 row = row0 + (u32)r;
      if (row < {N}u) {{
        const u8* bp = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
        const float d0 = f16_to_f32(ld_u16(bp));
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
    # T=2..16: chunked over <=8 tokens per pass so VGPR count stays low with ZERO scratch spills
    k_loop = rf"""
  {"const u32 tag = tag_buf[0] * 256u + " + str(call_id) + "u + 1u; const u32 set = tag & 1u; u32* my_data = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]);" if write_gtt_mbox else ""}
  for (u32 tc = 0u; tc < {N_CHUNKS}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    float acc[{R}][{T_CHUNK}];
    #pragma unroll
    for (int r = 0; r < {R}; ++r)
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) acc[r][tk] = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 b = lane; b < {NB}u; b += 32u) {{
      float dr[{R}];
      u32x4 qAr[{R}], qBr[{R}];
      #pragma unroll
      for (int r = 0; r < {R}; ++r) {{
        const u32 row = row0 + (u32)r;
        if (row < {N}u) {{
          const u8* bp = W + (u64)row * {ROW_BYTES}ull + (u64)b * 34ull;
          dr[r] = f16_to_f32(ld_u16(bp));
          qAr[r] = ld_u32x4(bp + 2u);
          qBr[r] = ld_u32x4(bp + 18u);
        }}
      }}
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 t = t0 + (u32)tk;
        if (t < {T}u) {{
          const u8* xp = xq + (u64)t * {X_ROW_BYTES}ull + (u64)b * 36ull;
          const float xsv = f16_to_f32(ld_u16(xp));
          const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
          #pragma unroll
          for (int r = 0; r < {R}; ++r) {{
            if (row0 + (u32)r < {N}u)
              acc[r][tk] += dr[r] * xsv * (float)(dot16_ss(qAr[r], xA) + dot16_ss(qBr[r], xB));
          }}
        }}
      }}
    }}

    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
      const u32 t = t0 + (u32)tk;
      if (t < {T}u) {{
        float out_v[{R}];
        #pragma unroll
        for (int r = 0; r < {R}; ++r) {{
          const u32 row = row0 + (u32)r;
          float s = wave_sum(acc[r][tk]);
          if (row < {N}u) {{
            {"s += bias[row];" if has_bias else ""}
            {"s += res[(u64)t * " + str(N) + "ull + row];" if has_residual else ""}
            if (lane == 0u) y[(u64)t * {N}ull + row] = s;
          }}
          out_v[r] = s;
        }}
        {rf'''
        if (lane == 0u && row0 < {N}u) {{
          st_u32_volatile(my_data + (u64)t * {N // 2}ull + (row0 >> 1), pack_bf16x2(out_v[0], out_v[1]));
        }}''' if write_gtt_mbox else ""}
      }}
    }}
  }}
  {rf'''
  BAR();
  if (tid() == 0u) {{
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    sys_fence_release();
    st_u32_volatile(my_flag + wg_id(), tag);
  }}''' if write_gtt_mbox else ""}
"""

  return RDNA3_PRELUDE + rf"""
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
  if write_mbox:
    R = 2
  elif T == 1 and N >= 256:
    R = 2
  elif T <= 6 and N >= 512:
    R = 2
  else:
    R = 1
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

def q8_wmma_prefill_src(
  N: int,
  K: int,
  T: int,
  *,
  has_bias: bool = False,
  has_residual: bool = False,
  name: str = "q8_wmma_prefill",
) -> str:
  assert K % 32 == 0 and N >= 1 and T >= 1
  NB = K // 32
  ROW_BYTES = NB * Q8_0_BLOCK_BYTES
  X_ROW_BYTES = NB * Q8_1_BLOCK_BYTES
  BM, BT, NT, LDA = 64, 64, 128, 48
  NTT = (T + BT - 1) // BT

  extra_params: List[str] = []
  if has_bias:
    extra_params.append("const float* __restrict__ bias")
  if has_residual:
    extra_params.append("const float* __restrict__ res")
  extra_sig = (", " + ", ".join(extra_params)) if extra_params else ""

  return RDNA3_PRELUDE + rf"""
KERNEL({name}, {NT})(float* __restrict__ y, const u8* __restrict__ W, const u8* __restrict__ xq{extra_sig}) {{
  __attribute__((shared)) u8 As[{BM} * {LDA}];
  __attribute__((shared)) u8 Bs[{BT} * {LDA}];
  __attribute__((shared)) float sws[{BM}];
  __attribute__((shared)) float sxs[{BT}];

  const u32 t = tid();
  const u32 lane = lane_id();
  const u32 wave = __builtin_amdgcn_readfirstlane(t >> 5);
  const u32 wr = wave >> 1;
  const u32 wt = wave & 1u;
  const u32 l16 = lane & 15u;
  const u32 h = lane >> 4;
  const u32 row0 = (wg_id() / {NTT}u) * {BM}u;
  const u32 tok0 = (wg_id() % {NTT}u) * {BT}u;

  f32x4 acc[2][2][2];
  #pragma unroll
  for (int a = 0; a < 2; ++a)
    #pragma unroll
    for (int b = 0; b < 2; ++b)
      acc[a][b][0] = acc[a][b][1] = (f32x4){{0.0f, 0.0f, 0.0f, 0.0f}};

  #pragma clang loop unroll(disable)
  for (u32 b = 0u; b < {NB}u; ++b) {{
    // Load 64 rows x 32 weights directly from raw GGUF Q8_0 into LDS (ZERO dequant / duplicate copy!)
    {{
      const u32 r = t >> 1;
      const u32 c = t & 1u;
      const u32 gr = (row0 + r < {N}u) ? (row0 + r) : ({N - 1}u);
      const u8* bp = W + (u64)gr * {ROW_BYTES}ull + (u64)b * 34ull;
      const u32x4 wv = ld_u32x4(bp + 2u + c * 16u);
      __builtin_memcpy(As + r * {LDA}u + c * 16u, &wv, 16);
      if (c == 0u) {{
        const u32 pr = (r & ~15u) | ((r & 1u) << 3) | ((r & 15u) >> 1);
        sws[pr] = f16_to_f32(ld_u16(bp));
      }}
    }}
    // Load 64 tokens x 32 activations directly from GGUF block_q8_1 into LDS
    {{
      const u32 r = t >> 1;
      const u32 c = t & 1u;
      const u32 gt = (tok0 + r < {T}u) ? (tok0 + r) : ({T - 1}u);
      const u8* xp = xq + (u64)gt * {X_ROW_BYTES}ull + (u64)b * 36ull;
      const u32x4 xv = ld_u32x4(xp + 4u + c * 16u);
      __builtin_memcpy(Bs + r * {LDA}u + c * 16u, &xv, 16);
      if (c == 0u) sxs[r] = f16_to_f32(ld_u16(xp));
    }}
    BAR();

    i32x4 a0[2], a1[2], b0[2], b1[2];
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt) {{
      __builtin_memcpy(&a0[rt], As + (wr * 32u + (u32)rt * 16u + l16) * {LDA}u, 16);
      __builtin_memcpy(&a1[rt], As + (wr * 32u + (u32)rt * 16u + l16) * {LDA}u + 16u, 16);
    }}
    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {{
      __builtin_memcpy(&b0[tt], Bs + (wt * 32u + (u32)tt * 16u + l16) * {LDA}u, 16);
      __builtin_memcpy(&b1[tt], Bs + (wt * 32u + (u32)tt * 16u + l16) * {LDA}u + 16u, 16);
    }}

    f32x4 swv[2][2];
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt) {{
      __builtin_memcpy(&swv[rt][0], &sws[wr * 32u + (u32)rt * 16u + h * 8u], 16);
      __builtin_memcpy(&swv[rt][1], &sws[wr * 32u + (u32)rt * 16u + h * 8u + 4u], 16);
    }}

    #pragma unroll
    for (int tt = 0; tt < 2; ++tt) {{
      const float sx = sxs[wt * 32u + (u32)tt * 16u + l16];
      #pragma unroll
      for (int rt = 0; rt < 2; ++rt) {{
        i32x8 ci = (i32x8){{0, 0, 0, 0, 0, 0, 0, 0}};
        ci = wmma_i8_i32(a0[rt], b0[tt], ci);
        ci = wmma_i8_i32(a1[rt], b1[tt], ci);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
          acc[rt][tt][0][i] += (float)ci[i]     * (swv[rt][0][i] * sx);
          acc[rt][tt][1][i] += (float)ci[i + 4] * (swv[rt][1][i] * sx);
        }}
      }}
    }}
    BAR();
  }}

  #pragma unroll
  for (int tt = 0; tt < 2; ++tt) {{
    const u32 tok = tok0 + wt * 32u + (u32)tt * 16u + l16;
    if (tok < {T}u) {{
      #pragma unroll
      for (int rt = 0; rt < 2; ++rt) {{
        #pragma unroll
        for (int i = 0; i < 4; ++i) {{
          const u32 r0 = row0 + wr * 32u + (u32)rt * 16u + 2u * (u32)i + h;
          const u32 r1 = row0 + wr * 32u + (u32)rt * 16u + 2u * ((u32)i + 4u) + h;
          if (r0 < {N}u) {{
            const u64 oi = (u64)tok * {N}ull + r0;
            float v = acc[rt][tt][0][i];
            {"v += bias[r0];" if has_bias else ""}
            {"v += res[oi];" if has_residual else ""}
            y[oi] = v;
          }}
          if (r1 < {N}u) {{
            const u64 oi = (u64)tok * {N}ull + r1;
            float v = acc[rt][tt][1][i];
            {"v += bias[r1];" if has_bias else ""}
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
  """Direct raw Q8_0 INT8 WMMA prefill GEMM (64x64 tiles, v_wmma_i32_16x16x16_iu8_w32)."""
  dev, arch = w_q8.device, get_device_arch(w_q8.device)
  n_wg = ((N + 63) // 64) * ((T + 63) // 64)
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
  return y.custom_kernel(*args, fxn=make_program_fxn(name, src, n_wg, 128, est, arch))[0].reshape(T, N)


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
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ cand_v,
    i32* __restrict__ cand_i,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) u8 s_xq[{X_ROW_BYTES}];
  __attribute__((shared)) float top_v[{topk}];
  __attribute__((shared)) i32 top_i[{topk}];
  __attribute__((shared)) float batch_v[8];
  __attribute__((shared)) i32 batch_i[8];
  __attribute__((shared)) float s_min_v;
  __attribute__((shared)) i32 s_min_pos;
  __attribute__((shared)) u32 s_any_hit;

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 tok = wg_id() / {n_chunks}u;
  const u32 chunk = wg_id() % {n_chunks}u;
  if (tok >= {T}u) return;

  // Stage xq[tok] into LDS once per WG (2880 B for K=2560)
  const u8* xsrc = xq + (u64)tok * {X_ROW_BYTES}ull;
  for (u32 i = t_id * 4u; i < {X_ROW_BYTES}u; i += 256u * 4u) {{
    u32 w = ld_u32(xsrc + i);
    __builtin_memcpy(s_xq + i, &w, 4);
  }}
  if (t_id < {topk}u) {{
    top_v[t_id] = -1e38f;
    top_i[t_id] = -1;
  }}
  if (t_id == 0u) {{
    s_min_v = -1e38f;
    s_min_pos = 0;
  }}
  BAR();

  const u32 r_start = chunk * {ROWS_PER_CHUNK}u;
  const u32 r_end = (r_start + {ROWS_PER_CHUNK}u < {V_LOCAL}u) ? (r_start + {ROWS_PER_CHUNK}u) : {V_LOCAL}u;

  for (u32 rbase = r_start; rbase < r_end; rbase += 8u) {{
    const u32 r = rbase + wave;
    float acc = 0.0f;
    if (r < r_end) {{
      const u8* row_ptr = W_lm + (u64)r * {ROW_BYTES}ull;
      #pragma clang loop unroll(disable)
      for (u32 b = lane; b < {NB}u; b += 32u) {{
        const u8* bp = row_ptr + (u64)b * 34ull;
        const u8* xp = s_xq + (u64)b * 36ull;
        const float dw = f16_to_f32(ld_u16(bp));
        const float dx = f16_to_f32(ld_u16(xp));
        const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
        const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
        acc += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
      }}
      acc = wave_sum(acc);
    }} else {{
      acc = -1e38f;
    }}
    if (lane == 0u) {{
      batch_v[wave] = acc;
      batch_i[wave] = (r < r_end) ? (i32)({v0}u + r) : -1;
    }}
    if (t_id == 0u) s_any_hit = 0u;
    BAR();
    if (t_id < 8u) {{
      if (batch_i[t_id] >= 0 && batch_v[t_id] > s_min_v) s_any_hit = 1u;
    }}
    BAR();
    if (s_any_hit != 0u && t_id == 0u) {{
      float cur_min = s_min_v;
      i32 cur_pos = s_min_pos;
      for (u32 w = 0u; w < 8u; ++w) {{
        const i32 gi = batch_i[w];
        const float gv = batch_v[w];
        if (gi >= 0 && (gv > cur_min || (gv == cur_min && (top_i[cur_pos] < 0 || gi < top_i[cur_pos])))) {{
          top_v[cur_pos] = gv;
          top_i[cur_pos] = gi;
          float mn = top_v[0];
          i32 mp = 0;
          for (i32 j = 1; j < {topk}; ++j) {{
            if (top_v[j] < mn || (top_v[j] == mn && top_i[j] > top_i[mp])) {{
              mn = top_v[j];
              mp = j;
            }}
          }}
          cur_min = mn;
          cur_pos = mp;
        }}
      }}
      s_min_v = cur_min;
      s_min_pos = cur_pos;
    }}
    BAR();
  }}

  if (t_id < {topk}u) {{
    const u64 out_off = ((u64)tok * {n_chunks}ull + (u64)chunk) * {topk}ull + t_id;
    cand_v[out_off] = top_v[t_id];
    cand_i[out_off] = top_i[t_id];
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
  name: str = "lm_head_topk_merge",
) -> str:
  TOTAL_CAND = n_chunks * topk
  extra_sig = ", const u64* __restrict__ mbox_vas, const u32* __restrict__ tag_buf" if write_gtt_mbox else ""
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
    // Wave32 reduction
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
    out_i[(u64)tok * {topk}ull + t_id] = s_best_i[t_id];
    {rf'''
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    // 512-byte GTT exchange slot per token: [val0, id0, val1, id1, ..., val63, id63]
    u32* slot = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]) + (u64)tok * ({topk}ull * 2ull);
    st_u32_volatile(slot + t_id * 2u,      __builtin_bit_cast(u32, s_best_v[t_id]));
    st_u32_volatile(slot + t_id * 2u + 1u, (u32)s_best_i[t_id]);''' if write_gtt_mbox else ""}
  }}
  {rf'''
  BAR();
  if (t_id == 0u) {{
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    sys_fence_release();
    st_u32_volatile(my_flag + tok, tag);
  }}''' if write_gtt_mbox else ""}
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
  return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ chunk_v,
    i32* __restrict__ chunk_i,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq) {{
  __attribute__((shared)) u8 s_xq[{X_ROW_BYTES}];
  __attribute__((shared)) float w_v[8];
  __attribute__((shared)) i32 w_i[8];

  const u32 t_id = tid();
  const u32 lane = lane_id();
  const u32 wave = t_id >> 5;
  const u32 tok = wg_id() / {n_chunks}u;
  const u32 chunk = wg_id() % {n_chunks}u;
  if (tok >= {T}u) return;

  const u8* xsrc = xq + (u64)tok * {X_ROW_BYTES}ull;
  for (u32 i = t_id * 4u; i < {X_ROW_BYTES}u; i += 256u * 4u) {{
    u32 w = ld_u32(xsrc + i);
    __builtin_memcpy(s_xq + i, &w, 4);
  }}
  BAR();

  const u32 r_start = chunk * {ROWS_PER_CHUNK}u;
  const u32 r_end = (r_start + {ROWS_PER_CHUNK}u < {V_LOCAL}u) ? (r_start + {ROWS_PER_CHUNK}u) : {V_LOCAL}u;
  float best_v = -1e38f;
  i32 best_i = -1;

  for (u32 r = r_start + wave; r < r_end; r += 8u) {{
    const u8* row_ptr = W_lm + (u64)r * {ROW_BYTES}ull;
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (u32 b = lane; b < {NB}u; b += 32u) {{
      const u8* bp = row_ptr + (u64)b * 34ull;
      const u8* xp = s_xq + (u64)b * 36ull;
      const float dw = f16_to_f32(ld_u16(bp));
      const float dx = f16_to_f32(ld_u16(xp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
      acc += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
    }}
    acc = wave_sum(acc);
    const i32 gi = (i32)({v0}u + r);
    if (acc > best_v || (acc == best_v && (best_i < 0 || gi < best_i))) {{
      best_v = acc;
      best_i = gi;
    }}
  }}
  if (lane == 0u) {{ w_v[wave] = best_v; w_i[wave] = best_i; }}
  BAR();
  if (t_id == 0u) {{
    float gv = w_v[0]; i32 gi = w_i[0];
    for (u32 w = 1u; w < 8u; ++w) {{
      if (w_i[w] >= 0 && (w_v[w] > gv || (w_v[w] == gv && (gi < 0 || w_i[w] < gi)))) {{
        gv = w_v[w]; gi = w_i[w];
      }}
    }}
    chunk_v[(u64)tok * {n_chunks}ull + chunk] = gv;
    chunk_i[(u64)tok * {n_chunks}ull + chunk] = gi;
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
  T_CHUNK = min(T, 8)
  N_CHUNKS = (T + T_CHUNK - 1) // T_CHUNK
  return RDNA3_PRELUDE + rf"""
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

  for (u32 tc = 0u; tc < {N_CHUNKS}u; ++tc) {{
    const u32 t0 = tc * {T_CHUNK}u;
    float acc[{T_CHUNK}];
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) acc[tk] = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 b = lane; b < {NB}u; b += 32u) {{
      const u8* bp = row_ptr + (u64)b * 34ull;
      const float dw = f16_to_f32(ld_u16(bp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      #pragma unroll
      for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
        const u32 t = t0 + (u32)tk;
        if (t < {T}u) {{
          const u8* xp = xq + (u64)t * {X_ROW_BYTES}ull + (u64)b * 36ull;
          const float dx = f16_to_f32(ld_u16(xp));
          const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
          acc[tk] += dw * dx * (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB));
        }}
      }}
    }}
    #pragma unroll
    for (int tk = 0; tk < {T_CHUNK}; ++tk) {{
      const u32 t = t0 + (u32)tk;
      if (t < {T}u) {{
        const float s = wave_sum(acc[tk]);
        if (lane == 0u) logits[(u64)t * {V_PRUNED}ull + pidx] = s;
      }}
    }}
  }}
}}
"""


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
  name1 = f"lm_head_q8_topk_s1_v{V_local}_k{K}_t{T}_v0_{v0}_c{n_chunks}_k{topk}"
  src1 = lm_head_q8_topk_stage1_src(V_local, K, T, v0=v0, n_chunks=n_chunks, topk=topk, name=name1)
  cand_v = Tensor.empty(T * n_chunks * topk, dtype=dtypes.float32, device=dev)
  cand_i = Tensor.empty(T * n_chunks * topk, dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=2 * T * V_local * K, mem=V_local * (K // 32) * 34 + T * n_chunks * topk * 8)
  s1 = cand_v.custom_kernel(
    cand_i, w_lm_q8.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name1, src1, T * n_chunks, 256, est1, arch),
  )

  write_mbox = mbox_vas is not None
  if write_mbox and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")
  name2 = f"lm_head_topk_merge_t{T}_c{n_chunks}_k{topk}" + (f"_gtt{call_id}" if write_mbox else "")
  src2 = lm_head_topk_merge_src(T, n_chunks=n_chunks, topk=topk, write_gtt_mbox=write_mbox, call_id=call_id, name=name2)
  out_v = Tensor.empty(T * topk, dtype=dtypes.float32, device=dev)
  out_i = Tensor.empty(T * topk, dtype=dtypes.int32, device=dev)
  merge_args: List[Tensor] = [out_i, s1[0], s1[1]]
  if write_mbox:
    merge_args.append(mbox_vas.reshape(-1))
    merge_args.append(tag_buf.reshape(-1))
  est2 = Estimates(ops=T * n_chunks * topk * topk, mem=T * n_chunks * topk * 8)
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
  name1 = f"lm_head_q8_argmax_v{V_local}_k{K}_t{T}_v0_{v0}_c{n_chunks}"
  src1 = lm_head_q8_argmax_src(V_local, K, T, v0=v0, n_chunks=n_chunks, name=name1)
  cv = Tensor.empty(T * n_chunks, dtype=dtypes.float32, device=dev)
  ci = Tensor.empty(T * n_chunks, dtype=dtypes.int32, device=dev)
  est1 = Estimates(ops=2 * T * V_local * K, mem=V_local * (K // 32) * 34 + T * n_chunks * 8)
  s1 = cv.custom_kernel(
    ci, w_lm_q8.reshape(-1), xq_q8_1.reshape(-1),
    fxn=make_program_fxn(name1, src1, T * n_chunks, 256, est1, arch),
  )
  write_mbox = mbox_vas is not None
  if write_mbox and tag_buf is None:
    raise ValueError("tag_buf is required when mbox_vas is provided")
  name2 = f"lm_head_argmax_merge_t{T}_c{n_chunks}" + (f"_gtt{call_id}" if write_mbox else "")
  src2 = lm_head_topk_merge_src(T, n_chunks=n_chunks, topk=1, write_gtt_mbox=write_mbox, call_id=call_id, name=name2)
  bv = Tensor.empty(T, dtype=dtypes.float32, device=dev)
  bi = Tensor.empty(T, dtype=dtypes.int32, device=dev)
  merge_args: List[Tensor] = [bi, s1[0], s1[1]]
  if write_mbox:
    merge_args.append(mbox_vas.reshape(-1))
    merge_args.append(tag_buf.reshape(-1))
  s2 = bv.custom_kernel(*merge_args, fxn=make_program_fxn(name2, src2, T, 256, Estimates(ops=T * n_chunks, mem=T * n_chunks * 8), arch))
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
    "lm_head_q8_topk_s1_v124160_t1": lm_head_q8_topk_stage1_src(124160, 2560, 1, v0=0, n_chunks=64, topk=64, name="lm_head_q8_topk_s1_v124160_t1"),
    "lm_head_topk_merge_t1_gtt": lm_head_topk_merge_src(1, n_chunks=64, topk=64, write_gtt_mbox=True, name="lm_head_topk_merge_t1_gtt"),
    "lm_head_q8_argmax_v124160_t8": lm_head_q8_argmax_src(124160, 2560, 8, v0=124160, n_chunks=128, name="lm_head_q8_argmax_v124160_t8"),
    "lm_head_q8_indexed_v32768_t8": lm_head_q8_indexed_src(32768, 2560, 8, name="lm_head_q8_indexed_v32768_t8"),
  }

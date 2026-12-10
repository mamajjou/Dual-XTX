"""GPU-Accelerated Sharded TP=2 / EP=2 Drafters (DFlash2 + MTP) on Dual RX 7900 XTX (`gfx1100`).

Shares the target engine's already-resident vocab-sharded `token_embd.weight` and
`output.weight` Q8_0 weights across `AMD:0` and `AMD:1` (ZERO extra embedding/LM-head VRAM!),
places DFlash2's 242.5 MiB candidate-selector codebooks in KFD host-pinned RAM (0 MiB VRAM),
and executes both DFlash2 and MTP using verified `gfx1100` Wave32 HIP kernels + lock-free GTT
AllReduce + `@TinyJit` multi-GPU graphs.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import UOp

from flash_next.config import DrafterConfig
from flash_next.drafters.base import BaseDrafter, DraftProposal, VerifyOutcome
from flash_next.drafters.dflash2 import (
    DFLASH2_RING_SLOTS,
    DF2PConfig,
    dflash2_bilinear_walk,
    dflash2_dyn_conv,
    dflash2_q4_gemv_t8,
    dflash2_ring_attn_t8,
    load_draft_vocab,
    parse_dflash2_pack,
    read_df2p_tensor,
    tile_q4_0_planar,
)
from flash_next.drafters.mtp import (
    MTPGeometry,
    MTPManifest,
    parse_mtp_dir,
    s2_expert_blob_bytes,
)
from flash_next.kernels.compiler import RDNA3_PRELUDE, get_device_arch, make_program_fxn
from flash_next.kernels.gtt_hc import gtt_allreduce_bf16
from flash_next.kernels.q8_linear import (
    lm_head_q8_indexed,
    q8_gemv_t,
    quantize_f32_to_q8_1,
)
from flash_next.kernels.tq2_moe import router_topk_group, shexp_decode


# ===========================================================================
# Shared Pure-HIP Helper Kernels (0 register spills, 0 external math relocs)
# ===========================================================================

_SINCOS_HELPER = r"""
DEV void fast_sincos_f32(double xd, float* s_out, float* c_out) {
  double k = __builtin_rint(xd * (2.0 / 3.14159265358979323846));
  i32 q = (i32)k;
  double r = xd - k * 1.57079632679489661923;
  double r2 = r * r;
  double s = r * (1.0 + r2 * (-1.66666666666666324348e-1
                + r2 * (8.33333333332248946124e-3
                + r2 * (-1.98412698298579493134e-4
                + r2 * 2.75573137070700676789e-6))));
  double c = 1.0 + r2 * (-0.5
                + r2 * (4.16666666666665047591e-2
                + r2 * (-1.38888888888741095749e-3
                + r2 * (2.48015872894767294178e-5
                - r2 * 2.75573143513906633035e-7))));
  i32 qm = q & 3;
  if (qm == 0)      { *s_out = (float)s;    *c_out = (float)c; }
  else if (qm == 1) { *s_out = (float)c;    *c_out = (float)(-s); }
  else if (qm == 2) { *s_out = (float)(-s); *c_out = (float)(-c); }
  else              { *s_out = (float)(-c); *c_out = (float)s; }
}
"""


def _embed_q8_lookup_src(T: int, n_embd: int, vocab_lo: int, v_local: int, name: str) -> str:
    nb = n_embd // 32
    row_bytes = nb * 34
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const u8* __restrict__ W_q8,
    const i32* __restrict__ toks) {{
  const u32 idx = wg_id() * 256u + tid();
  const u32 total = {T * n_embd}u;
  if (idx >= total) return;
  const u32 t = idx / {n_embd}u;
  const u32 d = idx % {n_embd}u;
  const i32 tid_v = toks[t];
  const i32 loc = tid_v - {vocab_lo};
  if (loc < 0 || loc >= {v_local}) {{
    out[idx] = 0.0f;
    return;
  }}
  const u32 blk = d >> 5;
  const u32 off = d & 31u;
  const u8* bp = W_q8 + (u64)(u32)loc * {row_bytes}ull + (u64)blk * 34ull;
  const float sc = f16_to_f32(ld_u16(bp));
  const i8 qv = (i8)ld_u8_safe(bp + 2u + off);
  out[idx] = sc * (float)qv;
}}
"""


def _rmsnorm_f32_src(rows: int, dim: int, eps: float, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w) {{
  const u32 r = wg_id();
  if (r >= {rows}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float s_w[8];

  const float* xr = x + (u64)r * {dim}ull;
  float* yr = out + (u64)r * {dim}ull;
  float ss = 0.0f;
  for (u32 d = th; d < {dim}u; d += 256u) {{
    const float v = xr[d];
    ss = __builtin_fmaf(v, v, ss);
  }}
  ss = wave_sum(ss);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float v = (lane < 8u) ? s_w[lane] : 0.0f;
    v = wave_sum(v);
    if (lane == 0u) s_w[0] = fast_rsqrtf(v * {(1.0 / dim):.12f}f + {eps:.9e}f);
  }}
  BAR();
  const float tot = s_w[0];
  for (u32 d = th; d < {dim}u; d += 256u) {{
    yr[d] = xr[d] * tot * w[d];
  }}
}}
"""


def _quant_act_planar_src(rows: int, K: int, name: str) -> str:
    assert K % 32 == 0
    nb = K // 32
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    i8* __restrict__ xq,
    float* __restrict__ xd,
    const float* __restrict__ x) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 gblk = wg_id() * 4u + wave;
  const u32 total_blks = {rows * nb}u;
  if (gblk >= total_blks) return;
  const u64 base = (u64)gblk * 32ull;
  const float v = x[base + lane];
  float amax = wave_max(__builtin_fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  float qf = fast_rintf(v * inv);
  if (qf > 127.0f) qf = 127.0f;
  if (qf < -127.0f) qf = -127.0f;
  xq[base + lane] = (i8)(i32)qf;
  if (lane == 0u) xd[gblk] = d;
}}
"""


def _swiglu_quant_planar_src(rows: int, K: int, name: str) -> str:
    assert K % 32 == 0
    nb = K // 32
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    i8* __restrict__ xq,
    float* __restrict__ xd,
    const float* __restrict__ gate,
    const float* __restrict__ up) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 gblk = wg_id() * 4u + wave;
  const u32 total_blks = {rows * nb}u;
  if (gblk >= total_blks) return;
  const u64 base = (u64)gblk * 32ull;
  const float v = fast_silu(gate[base + lane]) * up[base + lane];
  float amax = wave_max(__builtin_fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  float qf = fast_rintf(v * inv);
  if (qf > 127.0f) qf = 127.0f;
  if (qf < -127.0f) qf = -127.0f;
  xq[base + lane] = (i8)(i32)qf;
  if (lane == 0u) xd[gblk] = d;
}}
"""


def _dflash2_qk_norm_rope_src(rows: int, n_heads: int, head_dim: int, eps: float, name: str) -> str:
    assert head_dim == 128
    return RDNA3_PRELUDE + _SINCOS_HELPER + rf"""
KERNEL({name}, 128)(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const i32* __restrict__ pos,
    const float* __restrict__ inv_freq) {{
  const u32 gid = wg_id();
  if (gid >= {rows * n_heads}u) return;
  const u32 row = gid / {n_heads}u;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  __attribute__((shared)) float s_w[4];
  __attribute__((shared)) float s_xn[128];

  const u64 base = (u64)gid * 128ull;
  const float xv = x[base + d];
  float ss = wave_sum(xv * xv);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (d == 0u) {{
    float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_w[0] = fast_rsqrtf(tot * (1.0f / 128.0f) + {eps:.9e}f);
  }}
  BAR();
  s_xn[d] = xv * s_w[0] * w[d];
  BAR();

  const double p = (double)pos[row];
  if (d < 64u) {{
    float sv, cv;
    fast_sincos_f32(p * (double)inv_freq[d], &sv, &cv);
    const float x1 = s_xn[d];
    const float x2 = s_xn[d + 64u];
    out[base + d]       = x1 * cv - x2 * sv;
    out[base + d + 64u] = x2 * cv + x1 * sv;
  }}
}}
"""


def _dflash2_ring_kv_write_src(max_rows: int, n_kv_local: int, ring_slots: int, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
// params[0] = n_valid, params[1] = epoch
KERNEL({name}, 128)(
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    i64* __restrict__ tags,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const i32* __restrict__ positions,
    const i32* __restrict__ params) {{
  const i32 n_valid = params[0];
  const i32 epoch = params[1];
  const u32 row = wg_id();
  const u32 kvh = wg_id_y();
  const u32 d = tid();
  if ((i32)row >= n_valid || row >= {max_rows}u || kvh >= {n_kv_local}u) return;
  const i32 p = positions[row];
  const u32 slot = (u32)(p % {ring_slots});
  const u64 src = ((u64)row * {n_kv_local}ull + kvh) * 128ull + d;
  const u64 dst = ((u64)kvh * {ring_slots}ull + slot) * 128ull + d;
  k_ring[dst] = k_in[src];
  v_ring[dst] = v_in[src];
  if (kvh == 0u && d == 0u) {{
    tags[slot] = (((i64)epoch) << 32) | (i64)p;
  }}
}}
"""


def _dflash2_local_topk16_src(rows: int, v_local: int, top_k: int, name: str) -> str:
    assert top_k == 16
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out_vals,
    i32* __restrict__ out_ids,
    const float* __restrict__ logits,
    const i32* __restrict__ global_ids) {{
  const u32 r = wg_id();
  if (r >= {rows}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;

  __attribute__((shared)) float sw_v[8];
  __attribute__((shared)) i32   sw_i[8];
  __attribute__((shared)) i32   sw_g[8];
  __attribute__((shared)) i32   picked[16];

  const float* lrow = logits + (u64)r * {v_local}ull;

  for (u32 k = 0u; k < 16u; k++) {{
    float best_v = -3.4e38f;
    i32 best_i = -1;
    i32 best_g = 2147483647;
    for (u32 idx = th; idx < {v_local}u; idx += 256u) {{
      bool skip = false;
      for (u32 m = 0u; m < k; m++) {{
        if ((i32)idx == picked[m]) {{ skip = true; break; }}
      }}
      if (skip) continue;
      const float v = lrow[idx];
      const i32 g = global_ids[idx];
      if (v > best_v || (v == best_v && g < best_g)) {{
        best_v = v;
        best_i = (i32)idx;
        best_g = g;
      }}
    }}
    #pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1) {{
      float ov = shfl_xor_f32(best_v, off);
      i32   oi = shfl_xor_i32(best_i, off);
      i32   og = shfl_xor_i32(best_g, off);
      if (ov > best_v || (ov == best_v && og < best_g)) {{
        best_v = ov; best_i = oi; best_g = og;
      }}
    }}
    if (lane == 0u) {{
      sw_v[wave] = best_v;
      sw_i[wave] = best_i;
      sw_g[wave] = best_g;
    }}
    BAR();
    if (th == 0u) {{
      float gv = sw_v[0];
      i32 gi = sw_i[0];
      i32 gg = sw_g[0];
      for (u32 w = 1u; w < 8u; w++) {{
        if (sw_v[w] > gv || (sw_v[w] == gv && sw_g[w] < gg)) {{
          gv = sw_v[w]; gi = sw_i[w]; gg = sw_g[w];
        }}
      }}
      picked[k] = gi;
      out_vals[(u64)r * 16ull + k] = gv;
      out_ids[(u64)r * 16ull + k] = gg;
    }}
    BAR();
  }}
}}
"""


def _call_rmsnorm(x: Tensor, w: Tensor, rows: int, dim: int, eps: float) -> Tensor:
    dev, arch = x.device, get_device_arch(x.device)
    kname = f"df_rmsnorm_r{rows}_d{dim}"
    out = Tensor.empty(rows * dim, dtype=dtypes.float32, device=dev)
    est = Estimates(ops=rows * dim * 3, mem=rows * dim * 8)
    return out.custom_kernel(
        x.reshape(-1), w.reshape(-1),
        fxn=make_program_fxn(kname, _rmsnorm_f32_src(rows, dim, eps, kname), rows, 256, est, arch=arch),
    )[0].reshape(rows, dim)


def _call_quant_planar(x: Tensor, rows: int, K: int) -> Tuple[Tensor, Tensor]:
    dev, arch = x.device, get_device_arch(x.device)
    nb = K // 32
    kname = f"df_quant_planar_r{rows}_k{K}"
    xq = Tensor.empty(rows * K, dtype=dtypes.int8, device=dev)
    xd = Tensor.empty(rows * nb, dtype=dtypes.float32, device=dev)
    n_wg = (rows * nb + 3) // 4
    est = Estimates(ops=rows * K * 3, mem=rows * K * 5)
    outs = xq.custom_kernel(
        xd, x.reshape(-1),
        fxn=make_program_fxn(kname, _quant_act_planar_src(rows, K, kname), n_wg, 128, est, arch=arch),
    )
    return outs[0].reshape(rows, K), outs[1].reshape(rows, nb)


def _call_swiglu_quant_planar(gate: Tensor, up: Tensor, rows: int, K: int) -> Tuple[Tensor, Tensor]:
    dev, arch = gate.device, get_device_arch(gate.device)
    nb = K // 32
    kname = f"df_swiglu_q_r{rows}_k{K}"
    xq = Tensor.empty(rows * K, dtype=dtypes.int8, device=dev)
    xd = Tensor.empty(rows * nb, dtype=dtypes.float32, device=dev)
    n_wg = (rows * nb + 3) // 4
    est = Estimates(ops=rows * K * 5, mem=rows * K * 9)
    outs = xq.custom_kernel(
        xd, gate.reshape(-1), up.reshape(-1),
        fxn=make_program_fxn(kname, _swiglu_quant_planar_src(rows, K, kname), n_wg, 128, est, arch=arch),
    )
    return outs[0].reshape(rows, K), outs[1].reshape(rows, nb)


def _call_qk_norm_rope(x: Tensor, w: Tensor, pos: Tensor, inv_freq: Tensor, rows: int, n_heads: int, eps: float) -> Tensor:
    dev, arch = x.device, get_device_arch(x.device)
    kname = f"df_qk_nr_r{rows}_h{n_heads}"
    out = Tensor.empty(rows * n_heads * 128, dtype=dtypes.float32, device=dev)
    est = Estimates(ops=rows * n_heads * 1024, mem=rows * n_heads * 1024)
    return out.custom_kernel(
        x.reshape(-1), w.reshape(-1), pos.reshape(-1), inv_freq.reshape(-1),
        fxn=make_program_fxn(kname, _dflash2_qk_norm_rope_src(rows, n_heads, 128, eps, kname), rows * n_heads, 128, est, arch=arch),
    )[0].reshape(rows, n_heads, 128)


def _call_ring_kv_write(
    k_ring: Tensor, v_ring: Tensor, tags: Tensor,
    k_in: Tensor, v_in: Tensor, positions: Tensor, params: Tensor,
    max_rows: int, n_kv_local: int, ring_slots: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    dev, arch = k_in.device, get_device_arch(k_in.device)
    kname = f"df_ring_kvw_r{max_rows}_kv{n_kv_local}_s{ring_slots}"
    est = Estimates(ops=max_rows * n_kv_local * 128, mem=max_rows * n_kv_local * 1024)
    outs = k_ring.reshape(-1).custom_kernel(
        v_ring.reshape(-1), tags.reshape(-1),
        k_in.reshape(-1), v_in.reshape(-1), positions.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, _dflash2_ring_kv_write_src(max_rows, n_kv_local, ring_slots, kname), (max_rows, n_kv_local), 128, est, arch=arch),
    )
    return outs[0].reshape(k_ring.shape), outs[1].reshape(v_ring.shape), outs[2].reshape(tags.shape)


def _call_local_topk16(logits: Tensor, global_ids: Tensor, rows: int, v_local: int) -> Tuple[Tensor, Tensor]:
    dev, arch = logits.device, get_device_arch(logits.device)
    kname = f"df_topk16_r{rows}_v{v_local}"
    out_v = Tensor.empty(rows * 16, dtype=dtypes.float32, device=dev)
    out_i = Tensor.empty(rows * 16, dtype=dtypes.int32, device=dev)
    est = Estimates(ops=rows * v_local * 16, mem=rows * v_local * 4)
    outs = out_v.custom_kernel(
        out_i, logits.reshape(-1), global_ids.reshape(-1),
        fxn=make_program_fxn(kname, _dflash2_local_topk16_src(rows, v_local, 16, kname), rows, 256, est, arch=arch),
    )
    return outs[0].reshape(rows, 16), outs[1].reshape(rows, 16)


def _upload_u8(dev: str, arr: np.ndarray) -> Tensor:
    a = np.array(arr, dtype=np.uint8, copy=True, order='C')
    buf = Buffer(dev, a.size, dtypes.uint8).allocate()
    src = Buffer("PYTHON", a.size, dtypes.uint8, opaque=memoryview(a).cast("B"))
    buf.copy_from(src)
    return Tensor(UOp.from_buffer(buf).reshape(a.shape))


def _upload_u16(dev: str, arr: np.ndarray) -> Tensor:
    a = np.array(arr, copy=True, order='C').view(np.uint16)
    buf = Buffer(dev, a.size, dtypes.uint16).allocate()
    src = Buffer("PYTHON", a.size, dtypes.uint16, opaque=memoryview(a).cast("B"))
    buf.copy_from(src)
    return Tensor(UOp.from_buffer(buf).reshape(a.shape))


def _upload_f32(dev: str, arr: np.ndarray) -> Tensor:
    a = np.array(arr, dtype=np.float32, copy=True, order='C')
    return Tensor(a, dtype=dtypes.float32, device=dev).realize()


def _upload_i32(dev: str, arr: np.ndarray) -> Tensor:
    a = np.array(arr, dtype=np.int32, copy=True, order='C')
    return Tensor(a, dtype=dtypes.int32, device=dev).realize()


def _upload_host_pinned_u16(dev: str, arr: np.ndarray) -> Tuple[Tensor, Buffer, bool]:
    """Place large BF16 codebook in KFD host-pinned memory (0 MiB VRAM!) with VRAM fallback."""
    a = np.array(arr, copy=True, order='C').view(np.uint16)
    try:
        buf = Buffer(dev, a.size, dtypes.uint16, options=BufferSpec(host=True, nolru=True)).allocate()
        src = Buffer("PYTHON", a.size, dtypes.uint16, opaque=memoryview(a).cast("B"))
        buf.copy_from(src)
        return Tensor(UOp.from_buffer(buf).reshape(a.shape)), buf, True
    except Exception:
        buf = Buffer(dev, a.size, dtypes.uint16).allocate()
        src = Buffer("PYTHON", a.size, dtypes.uint16, opaque=memoryview(a).cast("B"))
        buf.copy_from(src)
        return Tensor(UOp.from_buffer(buf).reshape(a.shape)), buf, False


# ===========================================================================


_HP_CTYPES = {
    np.dtype(np.int32): ctypes.c_int32,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.uint8): ctypes.c_uint8,
    np.dtype(np.uint16): ctypes.c_uint16,
    np.dtype(np.float32): ctypes.c_float,
}


class _HostPinnedArray:
    """Zero-copy KFD host-pinned GPU buffer with direct NumPy CPU view."""

    def __init__(self, device: str, shape: Tuple[int, ...], tg_dtype: Any, np_dtype: Any) -> None:
        self.device = device
        self.shape = tuple(int(s) for s in shape)
        self.np_dtype = np.dtype(np_dtype)
        self.numel = int(math.prod(self.shape))
        self.buf = Buffer(device, self.numel, tg_dtype, options=BufferSpec(host=True, nolru=True)).allocate()
        self.tensor = Tensor(UOp.from_buffer(self.buf).reshape(self.shape))
        c_t = _HP_CTYPES[self.np_dtype]
        self.view = np.ctypeslib.as_array((c_t * self.numel).from_address(self.buf.host.addr)).reshape(self.shape)

    def write(self, arr: np.ndarray) -> None:
        np.copyto(self.view, np.asarray(arr, dtype=self.np_dtype).reshape(self.shape))

    def read_copy(self) -> np.ndarray:
        return self.view.copy()

    def deallocate(self) -> None:
        if self.buf is not None:
            try:
                self.buf.deallocate()
            except Exception:
                pass
            self.buf = None


# 1. GPUShardedDFlash2Drafter (TP=2 on AMD:0 & AMD:1, ~0.17 GiB VRAM/card)
# ===========================================================================

@dataclass
class _GPUDFlash2SeqSlot:
    slot_idx: int
    k_rings: List[List[Tensor]]   # [rank][layer] -> [kv_local, ring_slots, 128] f32
    v_rings: List[List[Tensor]]   # [rank][layer] -> [kv_local, ring_slots, 128] f32
    tags: List[Tensor]            # [rank] -> [ring_slots] i64
    epoch: int = 1
    next_ctx_pos: int = 0


class GPUShardedDFlash2Drafter(BaseDrafter):
    """Live GPU-accelerated Sharded TP=2 DFlash2 drafter sharing target embed/LM-head VRAM."""

    name: str = "dflash2"

    def __init__(
        self,
        cfg: DrafterConfig,
        engine: Any,
        *,
        use_jit: bool = True,
    ) -> None:
        self.cfg = cfg
        self.engine = engine
        self.devices: Tuple[str, ...] = tuple(engine.devices)
        self.tp_size = len(self.devices)
        self.gtt_cluster = engine.gtt_cluster
        self.use_jit = bool(use_jit)

        pack_path = cfg.dflash2_pack_path
        vocab_path = cfg.dflash2_vocab_path
        if not pack_path or not os.path.isfile(pack_path):
            raise FileNotFoundError(f"DFlash2 pack not found: {pack_path!r}")
        self.header = parse_dflash2_pack(pack_path)
        self.df_cfg: DF2PConfig = self.header.cfg
        self.ring_slots = DFLASH2_RING_SLOTS
        self.max_draft_tokens = min(int(cfg.max_draft_tokens), self.df_cfg.n_drafts)
        self.n_kv_local = self.df_cfg.kv_heads // self.tp_size
        self.n_heads_local = self.df_cfg.heads // self.tp_size
        self.inter_local = self.df_cfg.inter // self.tp_size
        self.fc_in_local = (len(self.df_cfg.taps) * self.df_cfg.hidden) // self.tp_size

        # Build draft vocab split across target vocab shards (0 extra LM head VRAM!)
        if vocab_path and os.path.isfile(vocab_path):
            dv = load_draft_vocab(vocab_path)
        else:
            dv = np.arange(self.df_cfg.vocab, dtype=np.int32)
        self.local_row_ids: List[Tensor] = []
        self.global_vocab_ids: List[Tensor] = []
        self.v_local_counts: List[int] = []
        for r, dev in enumerate(self.devices):
            spec = engine.specs[r]
            mask = (dv >= spec.vocab_lo) & (dv < spec.vocab_hi)
            gids = np.ascontiguousarray(dv[mask], dtype=np.int32)
            lids = np.ascontiguousarray(gids - spec.vocab_lo, dtype=np.int32)
            self.local_row_ids.append(_upload_i32(dev, lids))
            self.global_vocab_ids.append(_upload_i32(dev, gids))
            self.v_local_counts.append(int(gids.size))

        # Precompute NeoX RoPE inv_freq [64] f32 on each device
        half = self.df_cfg.head_dim // 2
        inv_f = (1.0 / (self.df_cfg.rope_theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / self.df_cfg.head_dim))).astype(np.float32)
        self._inv_freq: List[Tensor] = [_upload_f32(dev, inv_f) for dev in self.devices]

        # Static constant parameter tensors per rank
        self._const_params: List[Dict[str, Tensor]] = []
        for r, dev in enumerate(self.devices):
            H = self.df_cfg.hidden
            self._const_params.append({
                "zero_h8": Tensor.zeros(8 * H, dtype=dtypes.float32, device=dev).realize(),
                "conv_prep": _upload_i32(dev, np.array([4 * self.df_cfg.conv_groups, 0, 0], dtype=np.int32)),
                "conv_fin": _upload_i32(dev, np.array([4 * self.df_cfg.conv_groups, 1, 2 * self.df_cfg.conv_groups], dtype=np.int32)),
                "d_conv640_t8": _upload_i32(dev, np.array([4 * self.df_cfg.conv_groups, 8], dtype=np.int32)),
                "d_q_t8": _upload_i32(dev, np.array([self.n_heads_local * 128, 8], dtype=np.int32)),
                "d_kv_t8": _upload_i32(dev, np.array([self.n_kv_local * 128, 8], dtype=np.int32)),
                "d_o_t8": _upload_i32(dev, np.array([H, 8], dtype=np.int32)),
                "d_mlp_t8": _upload_i32(dev, np.array([self.inter_local, 8], dtype=np.int32)),
                "d_fc_t8": _upload_i32(dev, np.array([H, 8], dtype=np.int32)),
                "d_sel_t7": _upload_i32(dev, np.array([self.df_cfg.rank, 7], dtype=np.int32)),
            })

        self._vram_weight_bytes_per_card = 0
        self._codebooks_host_pinned = False
        self._pinned_bufs: List[Buffer] = []
        self._weights: List[Dict[str, Any]] = [{} for _ in range(self.tp_size)]
        self._load_weights(pack_path)

        # Sequence ring slot pool (recycled so @TinyJit stays warm across prompts!)
        self._seq_slots: Dict[int, _GPUDFlash2SeqSlot] = {}
        self._free_slots: List[_GPUDFlash2SeqSlot] = []
        self._next_slot_idx: int = 0
        self._jit_propose: Dict[int, Any] = {}
        self._jit_ctx8: Dict[int, Any] = {}
        self._jit_bilinear: Dict[int, Any] = {}
        self._ctx_io: Dict[int, Dict[str, Any]] = {}
        self._prop_io: Dict[int, Dict[str, Any]] = {}
        self._bilin_io: Dict[int, Dict[str, Any]] = {}

        # Telemetry
        self._calls: int = 0
        self._tokens_proposed: int = 0
        self._tokens_accepted: int = 0
        self._propose_ms: float = 0.0
        self._ctx_ms: float = 0.0

    def _upload_q4_planar(self, dev: str, raw_bytes: np.ndarray, rows: int, cols: int) -> Tuple[Tensor, Tensor, int]:
        qs, wd = tile_q4_0_planar(raw_bytes, rows, cols)
        t_qs = _upload_u8(dev, qs)
        t_wd = _upload_u16(dev, wd)
        return t_qs, t_wd, int(qs.nbytes + wd.nbytes)

    def _load_weights(self, pack_path: str) -> None:
        hdr = self.header
        cfg = self.df_cfg
        H = cfg.hidden
        tp = self.tp_size
        per_card_bytes = [0] * tp

        def _read_q4_rows(name: str) -> np.ndarray:
            info = hdr.tensors[name]
            raw = read_df2p_tensor(hdr, name, dequantize=False)
            row_b = (info.cols // 32) * 18
            return raw.reshape(info.rows, row_b)

        def _read_f32(name: str) -> np.ndarray:
            return read_df2p_tensor(hdr, name, dequantize=True).astype(np.float32)

        # 1. fc.weight [2560, 12800] col-sharded -> [2560, 6400]/rank
        fc_raw = _read_q4_rows("fc.weight")
        fc_blk_bytes = (self.fc_in_local // 32) * 18
        for r, dev in enumerate(self.devices):
            sl = np.ascontiguousarray(fc_raw[:, r * fc_blk_bytes : (r + 1) * fc_blk_bytes])
            qs, wd, nb = self._upload_q4_planar(dev, sl, H, self.fc_in_local)
            self._weights[r]["fc"] = (qs, wd)
            per_card_bytes[r] += nb

        hnorm = _read_f32("hidden_norm.weight").reshape(H)
        fnorm = _read_f32("norm.weight").reshape(H)
        for r, dev in enumerate(self.devices):
            self._weights[r]["hidden_norm"] = _upload_f32(dev, hnorm)
            self._weights[r]["norm"] = _upload_f32(dev, fnorm)
            self._weights[r]["layers"] = []
            per_card_bytes[r] += 2 * H * 4

        # 2. 5 Transformer + DynConv layers
        for l in range(cfg.layers):
            lp = f"layers.{l}"
            q_raw = _read_q4_rows(f"{lp}.self_attn.q_proj.weight")
            k_raw = _read_q4_rows(f"{lp}.self_attn.k_proj.weight")
            v_raw = _read_q4_rows(f"{lp}.self_attn.v_proj.weight")
            o_raw = _read_q4_rows(f"{lp}.self_attn.o_proj.weight")
            g_raw = _read_q4_rows(f"{lp}.mlp.gate_proj.weight")
            u_raw = _read_q4_rows(f"{lp}.mlp.up_proj.weight")
            d_raw = _read_q4_rows(f"{lp}.mlp.down_proj.weight")
            ac_raw = _read_q4_rows(f"{lp}.attention_conv.kernel_projection.weight")
            mc_raw = _read_q4_rows(f"{lp}.mlp_conv.kernel_projection.weight")

            in_ln = _read_f32(f"{lp}.input_layernorm.weight").reshape(H)
            pa_ln = _read_f32(f"{lp}.post_attention_layernorm.weight").reshape(H)
            qn = _read_f32(f"{lp}.self_attn.q_norm.weight").reshape(cfg.head_dim)
            kn = _read_f32(f"{lp}.self_attn.k_norm.weight").reshape(cfg.head_dim)
            ab = _read_f32(f"{lp}.attention_conv.base_kernel").reshape(4, H)
            mb = _read_f32(f"{lp}.mlp_conv.base_kernel").reshape(4, H)

            q_rows = self.n_heads_local * cfg.head_dim
            kv_rows = self.n_kv_local * cfg.head_dim
            o_blk = (q_rows // 32) * 18
            d_blk = (self.inter_local // 32) * 18
            conv_rows = 4 * cfg.conv_groups

            for r, dev in enumerate(self.devices):
                lw: Dict[str, Any] = {}
                lw["q_proj"] = self._upload_q4_planar(dev, q_raw[r * q_rows : (r + 1) * q_rows], q_rows, H)[:2]
                lw["k_proj"] = self._upload_q4_planar(dev, k_raw[r * kv_rows : (r + 1) * kv_rows], kv_rows, H)[:2]
                lw["v_proj"] = self._upload_q4_planar(dev, v_raw[r * kv_rows : (r + 1) * kv_rows], kv_rows, H)[:2]
                lw["o_proj"] = self._upload_q4_planar(dev, np.ascontiguousarray(o_raw[:, r * o_blk : (r + 1) * o_blk]), H, q_rows)[:2]
                lw["gate_proj"] = self._upload_q4_planar(dev, g_raw[r * self.inter_local : (r + 1) * self.inter_local], self.inter_local, H)[:2]
                lw["up_proj"] = self._upload_q4_planar(dev, u_raw[r * self.inter_local : (r + 1) * self.inter_local], self.inter_local, H)[:2]
                lw["down_proj"] = self._upload_q4_planar(dev, np.ascontiguousarray(d_raw[:, r * d_blk : (r + 1) * d_blk]), H, self.inter_local)[:2]
                lw["attn_conv_proj"] = self._upload_q4_planar(dev, ac_raw, conv_rows, H)[:2]
                lw["mlp_conv_proj"] = self._upload_q4_planar(dev, mc_raw, conv_rows, H)[:2]

                lw["in_ln"] = _upload_f32(dev, in_ln)
                lw["pa_ln"] = _upload_f32(dev, pa_ln)
                lw["q_norm"] = _upload_f32(dev, qn)
                lw["k_norm"] = _upload_f32(dev, kn)
                lw["attn_base_prep"] = _upload_f32(dev, ab[:2])
                lw["attn_base_fin"] = _upload_f32(dev, ab[2:4])
                lw["mlp_base_prep"] = _upload_f32(dev, mb[:2])
                lw["mlp_base_fin"] = _upload_f32(dev, mb[2:4])
                self._weights[r]["layers"].append(lw)
                per_card_bytes[r] += (
                    (q_rows + 2 * kv_rows + 2 * self.inter_local + 2 * conv_rows) * (H // 2 + (H // 32) * 2)
                    + H * (q_rows // 2 + (q_rows // 32) * 2)
                    + H * (self.inter_local // 2 + (self.inter_local // 32) * 2)
                    + (2 * H + 2 * cfg.head_dim + 8 * H) * 4
                )

        # 3. Candidate selector (rank 0 only; codebooks in KFD host-pinned RAM = 0 MiB VRAM!)
        sel_raw = _read_q4_rows("candidate_selector.hidden_projection.weight")
        s_qs, s_wd, s_nb = self._upload_q4_planar(self.devices[0], sel_raw, cfg.rank, H)
        self._weights[0]["sel_proj"] = (s_qs, s_wd)
        per_card_bytes[0] += s_nb

        pred_raw = read_df2p_tensor(hdr, "candidate_selector.predecessor_codebook", dequantize=False).view(np.uint16).reshape(cfg.vocab, cfg.rank)
        succ_raw = read_df2p_tensor(hdr, "candidate_selector.successor_codebook", dequantize=False).view(np.uint16).reshape(cfg.vocab, cfg.rank)
        self._pred_cb, pbuf, p_pin = _upload_host_pinned_u16(self.devices[0], pred_raw)
        self._succ_cb, sbuf, s_pin = _upload_host_pinned_u16(self.devices[0], succ_raw)
        self._pinned_bufs.extend([pbuf, sbuf])
        self._codebooks_host_pinned = bool(p_pin and s_pin)
        if not p_pin:
            per_card_bytes[0] += int(pred_raw.nbytes)
        if not s_pin:
            per_card_bytes[0] += int(succ_raw.nbytes)

        for dev in self.devices:
            Device[dev].synchronize()
        self._vram_weight_bytes_per_card = max(per_card_bytes)

    def _get_or_create_slot(self, seq_id: int) -> _GPUDFlash2SeqSlot:
        if seq_id in self._seq_slots:
            return self._seq_slots[seq_id]
        if self._free_slots:
            slot = self._free_slots.pop()
            slot.epoch += 1
            slot.next_ctx_pos = 0
            self._seq_slots[seq_id] = slot
            return slot
        k_rings: List[List[Tensor]] = []
        v_rings: List[List[Tensor]] = []
        tags: List[Tensor] = []
        for r, dev in enumerate(self.devices):
            kr_r = [Tensor.zeros(self.n_kv_local, self.ring_slots, self.df_cfg.head_dim, dtype=dtypes.float32, device=dev).realize() for _ in range(self.df_cfg.layers)]
            vr_r = [Tensor.zeros(self.n_kv_local, self.ring_slots, self.df_cfg.head_dim, dtype=dtypes.float32, device=dev).realize() for _ in range(self.df_cfg.layers)]
            k_rings.append(kr_r)
            v_rings.append(vr_r)
            tags.append(Tensor.full((self.ring_slots,), -1, dtype=dtypes.int64, device=dev).realize())
        slot = _GPUDFlash2SeqSlot(
            slot_idx=self._next_slot_idx,
            k_rings=k_rings,
            v_rings=v_rings,
            tags=tags,
            epoch=1,
            next_ctx_pos=0,
        )
        self._next_slot_idx += 1
        self._seq_slots[seq_id] = slot
        return slot

    @property
    def tap_layers(self) -> Tuple[int, ...]:
        return self.df_cfg.taps

    def vram_bytes_per_card(self) -> int:
        kv_per_slot = self.df_cfg.layers * 2 * self.n_kv_local * self.ring_slots * self.df_cfg.head_dim * 4
        n_slots = max(1, len(self._seq_slots) + len(self._free_slots))
        return self._vram_weight_bytes_per_card + n_slots * kv_per_slot

    def reset_sequence(self, seq_id: int) -> None:
        slot = self._seq_slots.pop(seq_id, None)
        if slot is not None:
            slot.epoch += 1
            slot.next_ctx_pos = 0
            self._free_slots.append(slot)

    def _update_context_chunk8(self, slot: _GPUDFlash2SeqSlot, taps_f32: np.ndarray, start_pos: int) -> None:
        """Update committed ring KV for 1..8 tap rows using ONE warm @TinyJit graph."""
        n_valid = int(taps_f32.shape[0])
        assert 1 <= n_valid <= 8
        H = self.df_cfg.hidden
        flat = taps_f32.reshape(n_valid, -1)  # [n_valid, 12800]
        if n_valid < 8:
            pad = np.zeros((8, flat.shape[1]), dtype=np.float32)
            pad[:n_valid] = flat
            flat = pad
        pos_np = np.arange(start_pos, start_pos + 8, dtype=np.int32)
        prm_np = np.array([n_valid, slot.epoch], dtype=np.int32)

        def _body_tensors(t_in: List[Tensor], p_in: List[Tensor], pr_in: List[Tensor]) -> Tensor:
            outs_k: List[List[Tensor]] = [[], []]
            outs_v: List[List[Tensor]] = [[], []]
            fcy_list: List[Tensor] = []
            outs_tag: List[Tensor] = []
            tags_next: List[Tensor] = []
            for r in range(self.tp_size):
                w = self._weights[r]
                cp = self._const_params[r]
                tag_buf = self.gtt_cluster.bump_tag_uop(r)
                mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)
                xq, xd = _call_quant_planar(t_in[r], 8, self.fc_in_local)
                fcy_part = dflash2_q4_gemv_t8(w["fc"][0], w["fc"][1], xq, xd, cp["d_fc_t8"], n_out=H, n_in=self.fc_in_local, ncols=8)
                fcy = gtt_allreduce_bf16(fcy_part, mbox_dr, tag_buf, 8, H, call_id=100) if self.tp_size == 2 else fcy_part
                fcy_list.append(fcy)
                hctx = _call_rmsnorm(fcy, w["hidden_norm"], 8, H, self.df_cfg.eps)
                hq, hd = _call_quant_planar(hctx, 8, H)
                tag_cur = slot.tags[r]
                for l in range(self.df_cfg.layers):
                    lw = w["layers"][l]
                    k = dflash2_q4_gemv_t8(lw["k_proj"][0], lw["k_proj"][1], hq, hd, cp["d_kv_t8"], n_out=self.n_kv_local * 128, n_in=H, ncols=8)
                    v = dflash2_q4_gemv_t8(lw["v_proj"][0], lw["v_proj"][1], hq, hd, cp["d_kv_t8"], n_out=self.n_kv_local * 128, n_in=H, ncols=8)
                    k = _call_qk_norm_rope(k, lw["k_norm"], p_in[r], self._inv_freq[r], 8, self.n_kv_local, self.df_cfg.eps)
                    kr, vr, tag_cur = _call_ring_kv_write(
                        slot.k_rings[r][l], slot.v_rings[r][l], tag_cur,
                        k, v.reshape(8, self.n_kv_local, 128), p_in[r], pr_in[r],
                        8, self.n_kv_local, self.ring_slots,
                    )
                    outs_k[r].append(kr)
                    outs_v[r].append(vr)
                outs_tag.append(tag_cur)
                tags_next.append(tag_buf)
            flat_r: List[Tensor] = list(fcy_list)
            for l in range(self.df_cfg.layers):
                for r in range(self.tp_size):
                    flat_r.extend([outs_k[r][l], outs_v[r][l]])
            for r in range(self.tp_size):
                flat_r.extend([outs_tag[r], tags_next[r]])
            Tensor.realize(*flat_r)
            return outs_tag[0]

        if self.use_jit:
            if slot.slot_idx not in self._jit_ctx8:
                hp_t = [_HostPinnedArray(dev, (8, self.fc_in_local), dtypes.float32, np.float32) for dev in self.devices]
                hp_p = [_HostPinnedArray(dev, (8,), dtypes.int32, np.int32) for dev in self.devices]
                hp_pr = [_HostPinnedArray(dev, (2,), dtypes.int32, np.int32) for dev in self.devices]
                self._ctx_io[slot.slot_idx] = {"t": hp_t, "p": hp_p, "pr": hp_pr, "_all": hp_t + hp_p + hp_pr}
                @TinyJit
                def _ctx_jit():
                    return _body_tensors([x.tensor for x in hp_t], [x.tensor for x in hp_p], [x.tensor for x in hp_pr])
                self._jit_ctx8[slot.slot_idx] = _ctx_jit
            cio = self._ctx_io[slot.slot_idx]
            for r in range(self.tp_size):
                cio["t"][r].write(flat[:, r * self.fc_in_local : (r + 1) * self.fc_in_local])
                cio["p"][r].write(pos_np)
                cio["pr"][r].write(prm_np)
            self._jit_ctx8[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
        else:
            taps_devs = [Tensor(np.ascontiguousarray(flat[:, r * self.fc_in_local : (r + 1) * self.fc_in_local], dtype=np.float32), dtype=dtypes.float32, device=dev) for r, dev in enumerate(self.devices)]
            pos_devs = [Tensor(pos_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            prm_devs = [Tensor(prm_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(taps_devs + pos_devs + prm_devs))
            _body_tensors(taps_devs, pos_devs, prm_devs)

    def _update_context_gpu(self, slot: _GPUDFlash2SeqSlot, taps: np.ndarray, start_pos: int) -> None:
        t0 = time.perf_counter()
        arr = np.asarray(taps, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        n = int(arr.shape[0])
        if n <= 0:
            return
        if n > self.df_cfg.window:
            skip = n - self.df_cfg.window
            arr = arr[skip:]
            start_pos += skip
            n = self.df_cfg.window

        for c0 in range(0, n, 8):
            c1 = min(n, c0 + 8)
            self._update_context_chunk8(slot, arr[c0:c1], start_pos + c0)
        self._ctx_ms += (time.perf_counter() - t0) * 1000.0

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        slot = self._get_or_create_slot(seq_id)
        if tap_hiddens is not None and len(tap_hiddens) > 0:
            self._update_context_gpu(slot, tap_hiddens, start_pos)
            slot.next_ctx_pos = int(start_pos) + int(len(tap_hiddens))
        else:
            slot.next_ctx_pos = int(start_pos) + len(tokens)

    def propose(
        self,
        seq_id: int,
        anchor_token: int,
        pos: int,
        context_tokens: Sequence[int],
        *,
        last_hidden: Optional[np.ndarray] = None,
        tap_hidden: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        t0 = time.perf_counter()
        slot = self._get_or_create_slot(seq_id)
        # Exact Strata contract: anchor_token's model pos is next_ctx_pos (= P), not scheduler's st.total_len (= P + 1)
        anchor_pos = slot.next_ctx_pos if (slot.next_ctx_pos > 0 or pos <= 1) else max(0, int(pos) - 1)
        H = self.df_cfg.hidden
        B = self.df_cfg.block
        nd = self.df_cfg.n_drafts

        blk_toks_np = np.full((B,), self.df_cfg.mask_token, dtype=np.int32)
        blk_toks_np[0] = int(anchor_token)
        blk_pos_np = np.arange(anchor_pos, anchor_pos + B, dtype=np.int32)
        attn_prm_np = np.array([anchor_pos, slot.epoch], dtype=np.int32)

        def _propose_body_tensors(tks: List[Tensor], pss: List[Tensor], aps: List[Tensor], out_tv: Optional[List[_HostPinnedArray]] = None, out_ti: Optional[List[_HostPinnedArray]] = None):
            top_vs: List[Tensor] = []
            top_is: List[Tensor] = []
            hp_r0: Optional[Tensor] = None
            tags_next: List[Tensor] = []

            layer_o: List[List[Tensor]] = [[], []]
            layer_h: List[List[Tensor]] = [[], []]
            emb_h: List[Tensor] = []
            h_cur: List[Tensor] = []
            tag_bufs: List[Tensor] = []
            for r in range(self.tp_size):
                dev = self.devices[r]
                arch = get_device_arch(dev)
                spec = self.engine.specs[r]
                v_loc_emb = spec.vocab_hi - spec.vocab_lo
                tag_buf = self.gtt_cluster.bump_tag_uop(r)
                tag_bufs.append(tag_buf)
                mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)

                emb_kn = f"df_emb_q8_r{r}_t{B}"
                emb_local = Tensor.empty(B * H, dtype=dtypes.float32, device=dev).custom_kernel(
                    self.engine._w_raw(r, "token_embd.weight").reshape(-1),
                    tks[r].reshape(-1),
                    fxn=make_program_fxn(
                        emb_kn,
                        _embed_q8_lookup_src(B, H, spec.vocab_lo, v_loc_emb, emb_kn),
                        B * ((H + 255) // 256),
                        256,
                        Estimates(ops=B * H * 2, mem=B * (H // 32) * 34),
                        arch,
                    ),
                )[0].reshape(B, H)
                h = gtt_allreduce_bf16(emb_local, mbox_dr, tag_buf, B, H, call_id=101) if self.tp_size == 2 else emb_local
                emb_h.append(h)
                h_cur.append(h)

            for l in range(self.df_cfg.layers):
                for r in range(self.tp_size):
                    w = self._weights[r]
                    lw = w["layers"][l]
                    cp = self._const_params[r]
                    mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)
                    h = h_cur[r]

                    xn = _call_rmsnorm(h, lw["in_ln"], B, H, self.df_cfg.eps)
                    xq, xd = _call_quant_planar(xn, B, H)
                    dyn_a = dflash2_q4_gemv_t8(lw["attn_conv_proj"][0], lw["attn_conv_proj"][1], xq, xd, cp["d_conv640_t8"], n_out=4 * self.df_cfg.conv_groups, n_in=H, ncols=B)
                    xc = dflash2_dyn_conv(xn, dyn_a, lw["attn_base_prep"], cp["zero_h8"], cp["conv_prep"], hidden=H, group=self.df_cfg.conv_group, rows=B)
                    xcq, xcd = _call_quant_planar(xc, B, H)
                    q = dflash2_q4_gemv_t8(lw["q_proj"][0], lw["q_proj"][1], xcq, xcd, cp["d_q_t8"], n_out=self.n_heads_local * 128, n_in=H, ncols=B)
                    k = dflash2_q4_gemv_t8(lw["k_proj"][0], lw["k_proj"][1], xcq, xcd, cp["d_kv_t8"], n_out=self.n_kv_local * 128, n_in=H, ncols=B)
                    v = dflash2_q4_gemv_t8(lw["v_proj"][0], lw["v_proj"][1], xcq, xcd, cp["d_kv_t8"], n_out=self.n_kv_local * 128, n_in=H, ncols=B)
                    q = _call_qk_norm_rope(q, lw["q_norm"], pss[r], self._inv_freq[r], B, self.n_heads_local, self.df_cfg.eps)
                    k = _call_qk_norm_rope(k, lw["k_norm"], pss[r], self._inv_freq[r], B, self.n_kv_local, self.df_cfg.eps)
                    ao = dflash2_ring_attn_t8(
                        q, slot.k_rings[r][l], slot.v_rings[r][l],
                        k, v.reshape(B, self.n_kv_local, 128), slot.tags[r], aps[r],
                        n_kv_local=self.n_kv_local, gqa=self.df_cfg.gqa_group, head_dim=128,
                        ring_slots=self.ring_slots, window=self.df_cfg.window, block_rows=B,
                    )
                    aq, ad = _call_quant_planar(ao.reshape(B, self.n_heads_local * 128), B, self.n_heads_local * 128)
                    o_part = dflash2_q4_gemv_t8(lw["o_proj"][0], lw["o_proj"][1], aq, ad, cp["d_o_t8"], n_out=H, n_in=self.n_heads_local * 128, ncols=B)
                    o_full = gtt_allreduce_bf16(o_part, mbox_dr, tag_bufs[r], B, H, call_id=102 + 2 * l) if self.tp_size == 2 else o_part
                    layer_o[r].append(o_full)
                    h = dflash2_dyn_conv(o_full, dyn_a, lw["attn_base_fin"], h, cp["conv_fin"], hidden=H, group=self.df_cfg.conv_group, rows=B)

                    xn = _call_rmsnorm(h, lw["pa_ln"], B, H, self.df_cfg.eps)
                    xq, xd = _call_quant_planar(xn, B, H)
                    dyn_m = dflash2_q4_gemv_t8(lw["mlp_conv_proj"][0], lw["mlp_conv_proj"][1], xq, xd, cp["d_conv640_t8"], n_out=4 * self.df_cfg.conv_groups, n_in=H, ncols=B)
                    xc = dflash2_dyn_conv(xn, dyn_m, lw["mlp_base_prep"], cp["zero_h8"], cp["conv_prep"], hidden=H, group=self.df_cfg.conv_group, rows=B)
                    xcq, xcd = _call_quant_planar(xc, B, H)
                    g = dflash2_q4_gemv_t8(lw["gate_proj"][0], lw["gate_proj"][1], xcq, xcd, cp["d_mlp_t8"], n_out=self.inter_local, n_in=H, ncols=B)
                    u = dflash2_q4_gemv_t8(lw["up_proj"][0], lw["up_proj"][1], xcq, xcd, cp["d_mlp_t8"], n_out=self.inter_local, n_in=H, ncols=B)
                    gq, gd = _call_swiglu_quant_planar(g, u, B, self.inter_local)
                    m_part = dflash2_q4_gemv_t8(lw["down_proj"][0], lw["down_proj"][1], gq, gd, cp["d_o_t8"], n_out=H, n_in=self.inter_local, ncols=B)
                    m_full = gtt_allreduce_bf16(m_part, mbox_dr, tag_bufs[r], B, H, call_id=103 + 2 * l) if self.tp_size == 2 else m_part
                    h = dflash2_dyn_conv(m_full, dyn_m, lw["mlp_base_fin"], h, cp["conv_fin"], hidden=H, group=self.df_cfg.conv_group, rows=B)
                    h_cur[r] = h
                    layer_h[r].append(h)

            for r in range(self.tp_size):
                w = self._weights[r]
                cp = self._const_params[r]
                fn = _call_rmsnorm(h_cur[r], w["norm"], B, H, self.df_cfg.eps)
                fn_d = fn[1 : 1 + nd].contiguous()
                fn_q8 = quantize_f32_to_q8_1(fn_d, nd, H)
                logits_loc = lm_head_q8_indexed(
                    self.engine._w_raw(r, "output.weight"),
                    fn_q8,
                    self.local_row_ids[r],
                    self.v_local_counts[r],
                    H,
                    nd,
                )
                tv, ti = _call_local_topk16(logits_loc, self.global_vocab_ids[r], nd, self.v_local_counts[r])
                top_vs.append(tv)
                top_is.append(ti)
                if r == 0:
                    fq, fd = _call_quant_planar(fn_d, nd, H)
                    hp_r0 = dflash2_q4_gemv_t8(w["sel_proj"][0], w["sel_proj"][1], fq, fd, cp["d_sel_t7"], n_out=self.df_cfg.rank, n_in=H, ncols=nd)
                tags_next.append(tag_bufs[r])

            flat_out: List[Tensor] = list(emb_h)
            for l in range(self.df_cfg.layers):
                for r in range(self.tp_size):
                    flat_out.append(layer_o[r][l])
                for r in range(self.tp_size):
                    flat_out.append(layer_h[r][l])
            for r in range(self.tp_size):
                flat_out.extend([top_vs[r], top_is[r], tags_next[r]])
                if out_tv is not None and out_ti is not None:
                    flat_out.append(out_tv[r].tensor.assign(top_vs[r].reshape(out_tv[r].shape)))
                    flat_out.append(out_ti[r].tensor.assign(top_is[r].reshape(out_ti[r].shape)))
            assert hp_r0 is not None
            flat_out.append(hp_r0)
            Tensor.realize(*flat_out)
            return top_vs, top_is, hp_r0

        if self.use_jit:
            if slot.slot_idx not in self._jit_propose:
                hp_tk = [_HostPinnedArray(dev, (B,), dtypes.int32, np.int32) for dev in self.devices]
                hp_ps = [_HostPinnedArray(dev, (B,), dtypes.int32, np.int32) for dev in self.devices]
                hp_ap = [_HostPinnedArray(dev, (2,), dtypes.int32, np.int32) for dev in self.devices]
                hp_tv = [_HostPinnedArray(dev, (nd, 16), dtypes.float32, np.float32) for dev in self.devices]
                hp_ti = [_HostPinnedArray(dev, (nd, 16), dtypes.int32, np.int32) for dev in self.devices]
                self._prop_io[slot.slot_idx] = {"tk": hp_tk, "ps": hp_ps, "ap": hp_ap, "tv": hp_tv, "ti": hp_ti, "_all": hp_tk + hp_ps + hp_ap + hp_tv + hp_ti}
                @TinyJit
                def _prop_jit():
                    return _propose_body_tensors([x.tensor for x in hp_tk], [x.tensor for x in hp_ps], [x.tensor for x in hp_ap], hp_tv, hp_ti)
                self._jit_propose[slot.slot_idx] = _prop_jit
            pio = self._prop_io[slot.slot_idx]
            for r in range(self.tp_size):
                pio["tk"][r].write(blk_toks_np)
                pio["ps"][r].write(blk_pos_np)
                pio["ap"][r].write(attn_prm_np)
            _, _, hp_r0 = self._jit_propose[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
            v0 = pio["tv"][0].view
            i0 = pio["ti"][0].view
            if self.tp_size == 2:
                v1 = pio["tv"][1].view
                i1 = pio["ti"][1].view
        else:
            tok_devs = [Tensor(blk_toks_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            pos_devs = [Tensor(blk_pos_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            ap_devs = [Tensor(attn_prm_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(tok_devs + pos_devs + ap_devs))
            top_vs, top_is, hp_r0 = _propose_body_tensors(tok_devs, pos_devs, ap_devs)
            v0 = top_vs[0].numpy()
            i0 = top_is[0].numpy()
            if self.tp_size == 2:
                v1 = top_vs[1].numpy()
                i1 = top_is[1].numpy()

        err_mask = self.gtt_cluster.read_watchdog_error()
        if err_mask != 0:
            raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedDFlash2Drafter.propose")

        if self.tp_size == 2:
            mv = np.concatenate([v0, v1], axis=1)
            mi = np.concatenate([i0, i1], axis=1)
            unary = np.empty((nd, 16), dtype=np.float32)
            toptok = np.empty((nd, 16), dtype=np.int32)
            for row in range(nd):
                order = np.lexsort((mi[row], -mv[row]))[:16]
                unary[row] = mv[row, order]
                toptok[row] = mi[row, order]
        else:
            unary, toptok = v0.copy(), i0.copy()

        dev0 = self.devices[0]
        anchor_np = np.array([int(anchor_token)], dtype=np.int32)
        if self.use_jit:
            if slot.slot_idx not in self._jit_bilinear:
                hp_u = _HostPinnedArray(dev0, (nd, 16), dtypes.float32, np.float32)
                hp_tt = _HostPinnedArray(dev0, (nd, 16), dtypes.int32, np.int32)
                hp_a = _HostPinnedArray(dev0, (1,), dtypes.int32, np.int32)
                hp_ot = _HostPinnedArray(dev0, (nd,), dtypes.int32, np.int32)
                hp_op = _HostPinnedArray(dev0, (nd,), dtypes.float32, np.float32)
                self._bilin_io[slot.slot_idx] = {"u": hp_u, "tt": hp_tt, "a": hp_a, "ot": hp_ot, "op": hp_op, "_all": [hp_u, hp_tt, hp_a, hp_ot, hp_op]}
                hp_ref = hp_r0
                @TinyJit
                def _bilin_jit():
                    ot, op = dflash2_bilinear_walk(
                        hp_ref, hp_u.tensor, hp_tt.tensor, self._pred_cb, self._succ_cb, hp_a.tensor,
                        n_drafts=nd, top_k=16, rank=self.df_cfg.rank,
                    )
                    ot_a = hp_ot.tensor.assign(ot.reshape(hp_ot.shape))
                    op_a = hp_op.tensor.assign(op.reshape(hp_op.shape))
                    Tensor.realize(ot, op, ot_a, op_a)
                    return ot_a
                self._jit_bilinear[slot.slot_idx] = _bilin_jit
            bio = self._bilin_io[slot.slot_idx]
            bio["u"].write(unary)
            bio["tt"].write(toptok)
            bio["a"].write(anchor_np)
            self._jit_bilinear[slot.slot_idx]()
            Device[dev0].synchronize()
            draft_toks = [int(t) for t in bio["ot"].view[: self.max_draft_tokens]]
            draft_probs = [float(p) for p in bio["op"].view[: self.max_draft_tokens]]
        else:
            unary_t = Tensor(np.ascontiguousarray(unary, dtype=np.float32), dtype=dtypes.float32, device=dev0)
            toptok_t = Tensor(np.ascontiguousarray(toptok, dtype=np.int32), dtype=dtypes.int32, device=dev0)
            anchor_t = Tensor(anchor_np, dtype=dtypes.int32, device=dev0)
            Tensor.realize(unary_t, toptok_t, anchor_t)
            out_tok_t, out_prob_t = dflash2_bilinear_walk(
                hp_r0, unary_t, toptok_t, self._pred_cb, self._succ_cb, anchor_t,
                n_drafts=nd, top_k=16, rank=self.df_cfg.rank,
            )
            Tensor.realize(out_tok_t, out_prob_t)
            draft_toks = [int(t) for t in out_tok_t.numpy()[: self.max_draft_tokens]]
            draft_probs = [float(p) for p in out_prob_t.numpy()[: self.max_draft_tokens]]

        self._calls += 1
        self._tokens_proposed += len(draft_toks)
        self._propose_ms += (time.perf_counter() - t0) * 1000.0
        return DraftProposal(tokens=draft_toks, confidences=draft_probs, source="dflash2")

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        self._tokens_accepted += int(outcome.n_drafts_accepted)
        slot = self._get_or_create_slot(seq_id)
        if outcome.tap_hiddens is not None and len(outcome.tap_hiddens) > 0:
            self._update_context_gpu(slot, outcome.tap_hiddens, slot.next_ctx_pos)
            slot.next_ctx_pos += int(len(outcome.tap_hiddens))

    def stats(self) -> Dict[str, Any]:
        return {
            "kind": "dflash2_gpu",
            "calls": self._calls,
            "tokens_proposed": self._tokens_proposed,
            "tokens_accepted": self._tokens_accepted,
            "acceptance_rate": (self._tokens_accepted / self._tokens_proposed) if self._tokens_proposed > 0 else 0.0,
            "propose_ms": self._propose_ms,
            "avg_propose_ms": (self._propose_ms / self._calls) if self._calls > 0 else 0.0,
            "ctx_ms": self._ctx_ms,
            "vram_bytes_per_card": self.vram_bytes_per_card(),
            "codebooks_host_pinned": self._codebooks_host_pinned,
        }

    def close(self) -> None:
        self._jit_propose.clear()
        self._jit_ctx8.clear()
        self._jit_bilinear.clear()
        for io_m in (self._ctx_io, self._prop_io, self._bilin_io):
            for entry in io_m.values():
                for obj in entry.get("_all", []):
                    obj.deallocate()
            io_m.clear()
        for b in self._pinned_bufs:
            try:
                b.deallocate()
            except Exception:
                pass
        self._pinned_bufs.clear()


# ===========================================================================
# 2. GPUShardedMTPDrafter (TP=2 / EP=2 on AMD:0 & AMD:1, ~0.41 GiB VRAM/card)
# ===========================================================================

def _mtp_add_broadcast_src(T: int, n_embd: int, hc: int, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ R_out,
    const float* __restrict__ h2,
    const float* __restrict__ e2) {{
  const u32 idx = wg_id() * 256u + tid();
  const u32 total = {T * hc * n_embd}u;
  if (idx >= total) return;
  const u32 d = idx % {n_embd}u;
  const u32 t = idx / {hc * n_embd}u;
  R_out[idx] = h2[idx] + e2[(u64)t * {n_embd}ull + d];
}}
"""


def _mtp_hc_bf16_norm_src(T: int, n_embd: int, hc: int, eps: float, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ xn,
    const float* __restrict__ R,
    const float* __restrict__ w_norm) {{
  const u32 row = wg_id();
  if (row >= {T * hc}u) return;
  const u32 c = row % {hc}u;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw[8];
  const float* rr = R + (u64)row * {n_embd}ull;
  const float* wr = w_norm + (u64)c * {n_embd}ull;
  float* xr = xn + (u64)row * {n_embd}ull;
  float ss = 0.0f;
  for (u32 d = th; d < {n_embd}u; d += 256u) {{
    const float v = rr[d];
    ss = __builtin_fmaf(v, v, ss);
  }}
  ss = wave_sum(ss);
  if (lane == 0u) sw[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float v = (lane < 8u) ? sw[lane] : 0.0f;
    v = wave_sum(v);
    if (lane == 0u) sw[0] = fast_rsqrtf(v * {(1.0 / n_embd):.12f}f + {eps:.9e}f);
  }}
  BAR();
  const float inv = sw[0];
  for (u32 d = th; d < {n_embd}u; d += 256u) {{
    xr[d] = rr[d] * inv * wr[d];
  }}
}}
"""


def _mtp_hc_bf16_down_src(T: int, n_embd: int, hc: int, hc_lr: int, has_inj: bool, name: str) -> str:
    hc_dim = hc * n_embd
    inv_hc = 1.0 / float(hc)
    n_out_rows = hc_lr + (hc if has_inj else 0)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ lo,
    float* __restrict__ inj,
    const float* __restrict__ xn,
    const u16* __restrict__ w_down,
    const u16* __restrict__ w_inj) {{
  const u32 out_r = wg_id();
  const u32 t = wg_id_y();
  if (out_r >= {n_out_rows}u || t >= {T}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw[8];

  const float* xrow = xn + (u64)t * {hc_dim}ull;
  const bool is_inj = ({1 if has_inj else 0} != 0) && (out_r >= {hc_lr}u);
  const u16* wrow = is_inj
      ? (w_inj + (u64)(out_r - {hc_lr}u) * {hc_dim}ull)
      : (w_down + (u64)out_r * {hc_dim}ull);

  float acc = 0.0f;
  for (u32 i = th * 2u; i < {hc_dim}u; i += 512u) {{
    const u32 w2 = ld_u32((const u8*)(wrow + i));
    acc = __builtin_fmaf(bf16_to_f32(w2 & 0xffffu), xrow[i], acc);
    acc = __builtin_fmaf(bf16_to_f32(w2 >> 16),     xrow[i + 1u], acc);
  }}
  acc = wave_sum(acc);
  if (lane == 0u) sw[wave] = acc;
  BAR();
  if (th == 0u) {{
    float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
    if (is_inj) {{
      inj[(u64)t * {hc}ull + (out_r - {hc_lr}u)] = tot;
    }} else {{
      lo[(u64)t * {hc_lr}ull + out_r] = fast_silu(tot * {inv_hc:.9f}f);
    }}
  }}
}}
"""


def _mtp_hc_bf16_up_mix_src(T: int, n_embd: int, hc: int, hc_lr: int, name: str) -> str:
    inv_hc = 1.0 / float(hc)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ mixed,
    const float* __restrict__ xn,
    const float* __restrict__ lo,
    const u16* __restrict__ w_up) {{
  const u32 d = wg_id() * 256u + tid();
  const u32 t = wg_id_y();
  if (d >= {n_embd}u || t >= {T}u) return;
  const float* lrow = lo + (u64)t * {hc_lr}ull;
  float sum = 0.0f;
  #pragma unroll
  for (u32 c = 0u; c < {hc}u; c++) {{
    const u32 row = c * {n_embd}u + d;
    const u16* wrow = w_up + (u64)row * {hc_lr}ull;
    float acc = 0.0f;
    for (u32 k = 0u; k < {hc_lr}u; k += 2u) {{
      const u32 w2 = ld_u32((const u8*)(wrow + k));
      acc = __builtin_fmaf(bf16_to_f32(w2 & 0xffffu), lrow[k], acc);
      acc = __builtin_fmaf(bf16_to_f32(w2 >> 16),     lrow[k + 1u], acc);
    }}
    const float g = fast_sigmoid(acc);
    sum = __builtin_fmaf(xn[(u64)t * {hc * n_embd}ull + row], g, sum);
  }}
  mixed[(u64)t * {n_embd}ull + d] = sum * {inv_hc:.9f}f;
}}
"""


def _mtp_hc_write_src(T: int, n_embd: int, hc: int, name: str) -> str:
    inv_hc = 1.0 / float(hc)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ R_out,
    const float* __restrict__ R_in,
    const float* __restrict__ bo,
    const float* __restrict__ inj) {{
  const u32 idx = wg_id() * 256u + tid();
  const u32 total = {T * hc * n_embd}u;
  if (idx >= total) return;
  const u32 d = idx % {n_embd}u;
  const u32 tmp = idx / {n_embd}u;
  const u32 c = tmp % {hc}u;
  const u32 t = tmp / {hc}u;
  const float w = 2.0f * fast_sigmoid(inj[(u64)t * {hc}ull + c] * {inv_hc:.9f}f);
  R_out[idx] = __builtin_fmaf(w, bo[(u64)t * {n_embd}ull + d], R_in[idx]);
}}
"""


def _mtp_qsa_k_norm_rope_write_src(T: int, ring_slots: int, eps: float, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    u16* __restrict__ k_ring,
    u16* __restrict__ v_ring,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions,
    const i32* __restrict__ n_valid_buf) {{
  const u32 t = wg_id();
  if (t >= {T}u || (i32)t >= n_valid_buf[0]) return;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  __attribute__((shared)) float sw[8];
  __attribute__((shared)) float sk[256];

  const float kv = k_in[(u64)t * 256ull + d];
  float ss = wave_sum(kv * kv);
  if (lane == 0u) sw[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float v = (lane < 8u) ? sw[lane] : 0.0f;
    v = wave_sum(v);
    if (lane == 0u) sw[0] = fast_rsqrtf(v * (1.0f / 256.0f) + {eps:.9e}f);
  }}
  BAR();
  sk[d] = kv * sw[0] * k_norm[d];
  BAR();

  const i32 p = positions[t];
  const u32 slot = (u32)(p % {ring_slots});
  float k_rot = sk[d];
  if (d < 32u) {{
    const u64 toff = (u64)p * 32ull + d;
    k_rot = sk[d] * cos_tab[toff] - sk[d + 32u] * sin_tab[toff];
  }} else if (d < 64u) {{
    const u32 j = d - 32u;
    const u64 toff = (u64)p * 32ull + j;
    k_rot = sk[d] * cos_tab[toff] + sk[j] * sin_tab[toff];
  }}
  k_ring[(u64)slot * 256ull + d] = f32_to_f16_bits(k_rot);
  v_ring[(u64)slot * 256ull + d] = f32_to_f16_bits(v_in[(u64)t * 256ull + d]);
}}
"""


def _mtp_qsa_q_split_norm_rope_src(n_head_local: int, eps: float, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ pos_buf) {{
  const u32 h = wg_id();
  if (h >= {n_head_local}u) return;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  __attribute__((shared)) float sw[8];
  __attribute__((shared)) float sq[256];

  const float qv = q_full[(u64)h * 512ull + d];
  const float gv = q_full[(u64)h * 512ull + 256ull + d];
  gate_out[(u64)h * 256ull + d] = gv;

  float ss = wave_sum(qv * qv);
  if (lane == 0u) sw[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float v = (lane < 8u) ? sw[lane] : 0.0f;
    v = wave_sum(v);
    if (lane == 0u) sw[0] = fast_rsqrtf(v * (1.0f / 256.0f) + {eps:.9e}f);
  }}
  BAR();
  sq[d] = qv * sw[0] * q_norm[d];
  BAR();

  const i32 p = pos_buf[0];
  float q_rot = sq[d];
  if (d < 32u) {{
    const u64 toff = (u64)p * 32ull + d;
    q_rot = sq[d] * cos_tab[toff] - sq[d + 32u] * sin_tab[toff];
  }} else if (d < 64u) {{
    const u32 j = d - 32u;
    const u64 toff = (u64)p * 32ull + j;
    q_rot = sq[d] * cos_tab[toff] + sq[j] * sin_tab[toff];
  }}
  q_out[(u64)h * 256ull + d] = q_rot;
}}
"""


def _mtp_s2_q2_gu_ep2_src(n_embd: int, n_ff: int, topk: int, expert_lo: int, expert_hi: int, name: str) -> str:
    blob_bytes = s2_expert_blob_bytes(n_embd, n_ff)
    row_gu_c = n_embd // 4
    sc_gu = n_embd // 64
    o_gu_s = 2 * n_ff * row_gu_c + n_embd * (n_ff // 4)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ inter,
    const u8* __restrict__ experts,
    const i8* __restrict__ xq,
    const float* __restrict__ xd,
    const i32* __restrict__ topk_ids) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 r = wg_id() * 4u + wave;
  const u32 slot = wg_id_y();
  if (r >= {n_ff}u || slot >= {topk}u) return;
  const i32 eid = topk_ids[slot];
  if (eid < {expert_lo} || eid >= {expert_hi}) {{
    if (lane == 0u) inter[(u64)slot * {n_ff}ull + r] = 0.0f;
    return;
  }}
  const u8* ebase = experts + (u64)(u32)(eid - {expert_lo}) * {blob_bytes}ull;
  const u8* gc_row = ebase + (u64)(2u * r)      * {row_gu_c}ull;
  const u8* uc_row = ebase + (u64)(2u * r + 1u) * {row_gu_c}ull;
  const u16* gs_row = (const u16*)(ebase + {o_gu_s}ull) + (u64)(2u * r)      * {sc_gu}ull;
  const u16* us_row = (const u16*)(ebase + {o_gu_s}ull) + (u64)(2u * r + 1u) * {sc_gu}ull;

  float acc_g = 0.0f, acc_u = 0.0f;
  for (u32 b = lane; b < {sc_gu}u; b += 32u) {{
    const float dw_g = f16_to_f32(ld_u16((const u8*)(gs_row + b)));
    const float dw_u = f16_to_f32(ld_u16((const u8*)(us_row + b)));
    const u32x4 gr = ld_u32x4(gc_row + (u64)b * 16ull);
    const u32x4 ur = ld_u32x4(uc_row + (u64)b * 16ull);
    const u32 gw[4] = {{ gr.x, gr.y, gr.z, gr.w }};
    const u32 uw[4] = {{ ur.x, ur.y, ur.z, ur.w }};

    #pragma unroll
    for (u32 half = 0u; half < 2u; half++) {{
      const u32 ab = b * 2u + half;
      const float dx = xd[ab];
      const u8* xp = (const u8*)(xq + (u64)ab * 32ull);
      const u32x4 x0 = ld_u32x4(xp);
      const u32x4 x1 = ld_u32x4(xp + 16u);
      i32 xsum = dot4_ss(0x01010101u, x0.x, 0);
      xsum = dot4_ss(0x01010101u, x0.y, xsum);
      xsum = dot4_ss(0x01010101u, x0.z, xsum);
      xsum = dot4_ss(0x01010101u, x0.w, xsum);
      xsum = dot4_ss(0x01010101u, x1.x, xsum);
      xsum = dot4_ss(0x01010101u, x1.y, xsum);
      xsum = dot4_ss(0x01010101u, x1.z, xsum);
      xsum = dot4_ss(0x01010101u, x1.w, xsum);

      const u32 xw[8] = {{ x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w }};
      i32 ig = 0, iu = 0;
      #pragma unroll
      for (u32 j = 0u; j < 2u; j++) {{
        const u32 wg_v = gw[half * 2u + j];
        const u32 wu_v = uw[half * 2u + j];
        #pragma unroll
        for (u32 bb = 0u; bb < 4u; bb++) {{
          const u32 bg = (wg_v >> (bb * 8u)) & 0xffu;
          const u32 bu = (wu_v >> (bb * 8u)) & 0xffu;
          const u32 pg = (bg & 3u) | (((bg >> 2) & 3u) << 8) | (((bg >> 4) & 3u) << 16) | (((bg >> 6) & 3u) << 24);
          const u32 pu = (bu & 3u) | (((bu >> 2) & 3u) << 8) | (((bu >> 4) & 3u) << 16) | (((bu >> 6) & 3u) << 24);
          ig = dot4_us(pg, xw[j * 4u + bb], ig);
          iu = dot4_us(pu, xw[j * 4u + bb], iu);
        }}
      }}
      acc_g = __builtin_fmaf(dw_g * dx, (float)(ig - xsum), acc_g);
      acc_u = __builtin_fmaf(dw_u * dx, (float)(iu - xsum), acc_u);
    }}
  }}
  const float sg = wave_sum(acc_g);
  const float su = wave_sum(acc_u);
  if (lane == 0u) inter[(u64)slot * {n_ff}ull + r] = fast_silu(sg) * su;
}}
"""


def _mtp_s2_q2_down_ep2_src(n_embd: int, n_ff: int, topk: int, expert_lo: int, expert_hi: int, name: str) -> str:
    blob_bytes = s2_expert_blob_bytes(n_embd, n_ff)
    o_d_c = 2 * n_ff * (n_embd // 4)
    row_d_c = n_ff // 4
    sc_d = n_ff // 64
    o_d_s = o_d_c + n_embd * row_d_c + 2 * n_ff * (n_embd // 64) * 2
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ y_out,
    const u8* __restrict__ experts,
    const i8* __restrict__ iq,
    const float* __restrict__ id,
    const i32* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_out,
    const float* __restrict__ sh_logit) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 row = wg_id() * 4u + wave;
  if (row >= {n_embd}u) return;

  float total = 0.0f;
  for (u32 slot = 0u; slot < {topk}u; slot++) {{
    const i32 eid = topk_ids[slot];
    if (eid < {expert_lo} || eid >= {expert_hi}) continue;
    const float w_e = topk_w[slot];
    const u8* ebase = experts + (u64)(u32)(eid - {expert_lo}) * {blob_bytes}ull;
    const u8* dc_row = ebase + {o_d_c}ull + (u64)row * {row_d_c}ull;
    const u16* ds_row = (const u16*)(ebase + {o_d_s}ull) + (u64)row * {sc_d}ull;

    float acc = 0.0f;
    if (lane < {sc_d}u) {{
      const u32 b = lane;
      const float dw = f16_to_f32(ld_u16((const u8*)(ds_row + b)));
      const u32x4 dr = ld_u32x4(dc_row + (u64)b * 16ull);
      const u32 words[4] = {{ dr.x, dr.y, dr.z, dr.w }};
      #pragma unroll
      for (u32 half = 0u; half < 2u; half++) {{
        const u32 ab = b * 2u + half;
        const float dx = id[(u64)slot * {n_ff // 32}ull + ab];
        const u8* xp = (const u8*)(iq + (u64)slot * {n_ff}ull + (u64)ab * 32ull);
        const u32x4 x0 = ld_u32x4(xp);
        const u32x4 x1 = ld_u32x4(xp + 16u);
        i32 xsum = dot4_ss(0x01010101u, x0.x, 0);
        xsum = dot4_ss(0x01010101u, x0.y, xsum);
        xsum = dot4_ss(0x01010101u, x0.z, xsum);
        xsum = dot4_ss(0x01010101u, x0.w, xsum);
        xsum = dot4_ss(0x01010101u, x1.x, xsum);
        xsum = dot4_ss(0x01010101u, x1.y, xsum);
        xsum = dot4_ss(0x01010101u, x1.z, xsum);
        xsum = dot4_ss(0x01010101u, x1.w, xsum);

        const u32 xw[8] = {{ x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w }};
        i32 isum = 0;
        #pragma unroll
        for (u32 j = 0u; j < 2u; j++) {{
          const u32 wv = words[half * 2u + j];
          #pragma unroll
          for (u32 bb = 0u; bb < 4u; bb++) {{
            const u32 bv = (wv >> (bb * 8u)) & 0xffu;
            const u32 packed = (bv & 3u) | (((bv >> 2) & 3u) << 8) | (((bv >> 4) & 3u) << 16) | (((bv >> 6) & 3u) << 24);
            isum = dot4_us(packed, xw[j * 4u + bb], isum);
          }}
        }}
        acc = __builtin_fmaf(dw * dx, (float)(isum - xsum), acc);
      }}
    }}
    total = __builtin_fmaf(w_e, wave_sum(acc), total);
  }}
  if (lane == 0u) {{
    y_out[row] = total + fast_sigmoid(sh_logit[0]) * shexp_out[row];
  }}
}}
"""


def _mtp_vocab_argmax_lse_src(v_local: int, name: str) -> str:
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ stats_f32,
    i32* __restrict__ best_id_out,
    const float* __restrict__ logits,
    const i32* __restrict__ global_ids) {{
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw_v[8];
  __attribute__((shared)) i32   sw_g[8];
  __attribute__((shared)) float s_max;

  float mv = -3.4e38f;
  i32 mg = 2147483647;
  for (u32 i = th; i < {v_local}u; i += 256u) {{
    const float v = logits[i];
    const i32 g = global_ids[i];
    if (v > mv || (v == mv && g < mg)) {{ mv = v; mg = g; }}
  }}
  #pragma unroll
  for (u32 off = 16u; off > 0u; off >>= 1) {{
    float ov = shfl_xor_f32(mv, off);
    i32   og = shfl_xor_i32(mg, off);
    if (ov > mv || (ov == mv && og < mg)) {{ mv = ov; mg = og; }}
  }}
  if (lane == 0u) {{ sw_v[wave] = mv; sw_g[wave] = mg; }}
  BAR();
  if (th == 0u) {{
    float gv = sw_v[0]; i32 gg = sw_g[0];
    for (u32 w = 1u; w < 8u; w++) {{
      if (sw_v[w] > gv || (sw_v[w] == gv && sw_g[w] < gg)) {{ gv = sw_v[w]; gg = sw_g[w]; }}
    }}
    s_max = gv;
    stats_f32[0] = gv;
    best_id_out[0] = gg;
  }}
  BAR();
  const float maxv = s_max;
  float se = 0.0f;
  for (u32 i = th; i < {v_local}u; i += 256u) {{
    se += fast_expf(logits[i] - maxv);
  }}
  se = wave_sum(se);
  if (lane == 0u) sw_v[wave] = se;
  BAR();
  if (th == 0u) {{
    stats_f32[1] = sw_v[0] + sw_v[1] + sw_v[2] + sw_v[3] + sw_v[4] + sw_v[5] + sw_v[6] + sw_v[7];
  }}
}}
"""


@dataclass
class _GPUMTPSeqSlot:
    slot_idx: int
    k_rings: List[Tensor]
    v_rings: List[Tensor]
    pending_R_bf16: Optional[np.ndarray] = None
    pending_cell: int = -1
    pending_written: bool = False


class GPUShardedMTPDrafter(BaseDrafter):
    """Live GPU-accelerated Sharded TP=2 / EP=2 MTP drafter (~0.41 GiB VRAM/card)."""

    name: str = "mtp"

    def __init__(
        self,
        cfg: DrafterConfig,
        engine: Any,
        *,
        use_jit: bool = True,
    ) -> None:
        self.cfg = cfg
        self.engine = engine
        self.devices: Tuple[str, ...] = tuple(engine.devices)
        self.tp_size = len(self.devices)
        self.gtt_cluster = engine.gtt_cluster
        self.use_jit = bool(use_jit)
        self.geom = MTPGeometry(mtp_window=int(cfg.mtp_window))
        self.ring_slots = self.geom.mtp_window + 64
        self.max_draft_tokens = max(1, int(cfg.max_draft_tokens))
        self.spec_min_p = float(cfg.spec_min_p)
        self.n_head_local = self.geom.n_head // self.tp_size
        self.n_ff_sh_local = self.geom.n_ff // self.tp_size

        rt_dir = cfg.mtp_dir
        if not rt_dir or not os.path.isdir(rt_dir):
            raise FileNotFoundError(f"MTP rt_dir not found: {rt_dir!r}")
        self.manifest: MTPManifest = parse_mtp_dir(rt_dir, engine.model_cfg)

        if self.manifest.draft_vocab_path and os.path.isfile(self.manifest.draft_vocab_path):
            dv = load_draft_vocab(self.manifest.draft_vocab_path)
        else:
            dv = np.arange(self.geom.n_vocab, dtype=np.int32)
        self.local_row_ids: List[Tensor] = []
        self.global_vocab_ids: List[Tensor] = []
        self.v_local_counts: List[int] = []
        for r, dev in enumerate(self.devices):
            spec = engine.specs[r]
            mask = (dv >= spec.vocab_lo) & (dv < spec.vocab_hi)
            gids = np.ascontiguousarray(dv[mask], dtype=np.int32)
            lids = np.ascontiguousarray(gids - spec.vocab_lo, dtype=np.int32)
            self.local_row_ids.append(_upload_i32(dev, lids))
            self.global_vocab_ids.append(_upload_i32(dev, gids))
            self.v_local_counts.append(int(gids.size))

        self._vram_weight_bytes_per_card = 0
        self._weights: List[Dict[str, Tensor]] = [{} for _ in range(self.tp_size)]
        self._load_weights(rt_dir)

        self._seq_slots: Dict[int, _GPUMTPSeqSlot] = {}
        self._free_slots: List[_GPUMTPSeqSlot] = []
        self._next_slot_idx = 0
        self._jit_step: Dict[int, Any] = {}
        self._jit_kv8: Dict[int, Any] = {}
        self._step_io: Dict[int, Dict[str, Any]] = {}
        self._kv_io: Dict[int, Dict[str, Any]] = {}

        # Telemetry
        self._calls: int = 0
        self._tokens_proposed: int = 0
        self._tokens_accepted: int = 0
        self._propose_ms: float = 0.0
        self._kv_ms: float = 0.0

    def _load_weights(self, rt_dir: str) -> None:
        root = Path(rt_dir)
        dense_raw = (root / "dense.bin").read_bytes()
        m = self.manifest
        g = self.geom
        H = g.n_embd
        per_card = [0] * self.tp_size

        def _slice_dense(name: str) -> bytes:
            ti = m.dense_tensors[name]
            return dense_raw[ti.offset : ti.offset + ti.nbytes]

        def _f32_arr(name: str) -> np.ndarray:
            return np.frombuffer(_slice_dense(name), dtype="<f4").copy()

        def _bf16_u16(name: str) -> np.ndarray:
            return np.frombuffer(_slice_dense(name), dtype="<u2").copy()

        def _bf16_to_f32(name: str) -> np.ndarray:
            u16 = _bf16_u16(name)
            return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

        def _q8_rows(name: str) -> np.ndarray:
            ti = m.dense_tensors[name]
            rb = (ti.cols // 32) * 34
            return np.frombuffer(_slice_dense(name), dtype=np.uint8).reshape(ti.rows, rb)

        fc_e = _q8_rows("fc_embedding.weight")
        fc_h = _q8_rows("fc_hidden.weight")
        k_proj = _q8_rows("self_attn.k_proj.weight")
        v_proj = _q8_rows("self_attn.v_proj.weight")
        q_proj = _q8_rows("self_attn.q_proj.weight")
        o_proj = _q8_rows("self_attn.o_proj.weight")
        sh_g = _q8_rows("mlp.shared_expert.gate_proj.weight")
        sh_u = _q8_rows("mlp.shared_expert.up_proj.weight")
        sh_d = _q8_rows("mlp.shared_expert.down_proj.weight")

        router_f32 = _bf16_to_f32("mlp.gate.weight").reshape(g.n_expert, H)
        sh_gate_f32 = _bf16_to_f32("mlp.shared_expert_gate.weight").reshape(H)

        o_blk = (self.n_head_local * g.head_dim // 32) * 34
        shd_blk = (self.n_ff_sh_local // 32) * 34
        q_rows_l = self.n_head_local * 2 * g.head_dim

        for r, dev in enumerate(self.devices):
            w = self._weights[r]
            for name, arr in [
                ("pre_fc_norm_emb", _f32_arr("pre_fc_norm_embedding.weight")),
                ("pre_fc_norm_hid", _f32_arr("pre_fc_norm_hidden.weight")),
                ("attn_hc_norm", _f32_arr("attn_hyper_connection.hc_norm.weight")),
                ("mlp_hc_norm", _f32_arr("mlp_hyper_connection.hc_norm.weight")),
                ("head_hc_norm", _f32_arr("hyper_connection_mixer.hc_norm.weight")),
                ("q_norm", _f32_arr("self_attn.q_norm.weight")),
                ("k_norm", _f32_arr("self_attn.k_norm.weight")),
                ("router_gate", router_f32),
                ("shexp_gate", sh_gate_f32),
            ]:
                w[name] = _upload_f32(dev, arr)
                per_card[r] += int(arr.nbytes)

            for name, key in [
                ("attn_hc_down", "attn_hyper_connection.input_mix_weight_down.weight"),
                ("attn_hc_up", "attn_hyper_connection.input_mix_weight_up.weight"),
                ("attn_hc_inj", "attn_hyper_connection.block_inject_weight.weight"),
                ("mlp_hc_down", "mlp_hyper_connection.input_mix_weight_down.weight"),
                ("mlp_hc_up", "mlp_hyper_connection.input_mix_weight_up.weight"),
                ("mlp_hc_inj", "mlp_hyper_connection.block_inject_weight.weight"),
                ("head_hc_down", "hyper_connection_mixer.input_mix_weight_down.weight"),
                ("head_hc_up", "hyper_connection_mixer.input_mix_weight_up.weight"),
            ]:
                u16 = _bf16_u16(key)
                w[name] = _upload_u16(dev, u16)
                per_card[r] += int(u16.nbytes)

            for name, raw_sl in [
                ("fc_emb", fc_e),
                ("fc_hid", fc_h),
                ("k_proj", k_proj[r * g.head_dim : (r + 1) * g.head_dim]),
                ("v_proj", v_proj[r * g.head_dim : (r + 1) * g.head_dim]),
                ("q_proj", q_proj[r * q_rows_l : (r + 1) * q_rows_l]),
                ("o_proj", np.ascontiguousarray(o_proj[:, r * o_blk : (r + 1) * o_blk])),
                ("sh_gate", sh_g[r * self.n_ff_sh_local : (r + 1) * self.n_ff_sh_local]),
                ("sh_up", sh_u[r * self.n_ff_sh_local : (r + 1) * self.n_ff_sh_local]),
                ("sh_down", np.ascontiguousarray(sh_d[:, r * shd_blk : (r + 1) * shd_blk])),
            ]:
                w[name] = _upload_u8(dev, raw_sl)
                per_card[r] += int(raw_sl.nbytes)

        exp_path = root / "experts.bin"
        n_per_rank = g.n_expert // self.tp_size
        chunk_bytes = n_per_rank * m.expert_blob_bytes
        with open(exp_path, "rb") as f:
            for r, dev in enumerate(self.devices):
                f.seek(r * chunk_bytes)
                raw_e = np.frombuffer(f.read(chunk_bytes), dtype=np.uint8)
                self._weights[r]["experts"] = _upload_u8(dev, raw_e)
                per_card[r] += int(raw_e.nbytes)

        for dev in self.devices:
            Device[dev].synchronize()
        self._vram_weight_bytes_per_card = max(per_card)

    def _get_or_create_slot(self, seq_id: int) -> _GPUMTPSeqSlot:
        if seq_id in self._seq_slots:
            return self._seq_slots[seq_id]
        if self._free_slots:
            slot = self._free_slots.pop()
            slot.pending_R_bf16 = None
            slot.pending_cell = -1
            slot.pending_written = False
            self._seq_slots[seq_id] = slot
            return slot
        k_rings = [Tensor.zeros(self.ring_slots, self.geom.head_dim, dtype=dtypes.uint16, device=dev).realize() for dev in self.devices]
        v_rings = [Tensor.zeros(self.ring_slots, self.geom.head_dim, dtype=dtypes.uint16, device=dev).realize() for dev in self.devices]
        slot = _GPUMTPSeqSlot(slot_idx=self._next_slot_idx, k_rings=k_rings, v_rings=v_rings)
        self._next_slot_idx += 1
        self._seq_slots[seq_id] = slot
        return slot

    def vram_bytes_per_card(self) -> int:
        kv_per_slot = 2 * self.ring_slots * self.geom.head_dim * 2
        n_slots = max(1, len(self._seq_slots) + len(self._free_slots))
        return self._vram_weight_bytes_per_card + n_slots * kv_per_slot

    def reset_sequence(self, seq_id: int) -> None:
        slot = self._seq_slots.pop(seq_id, None)
        if slot is not None:
            slot.pending_R_bf16 = None
            slot.pending_cell = -1
            slot.pending_written = False
            self._free_slots.append(slot)

    def _hc_bf16_read(self, R: Tensor, w_norm: Tensor, w_down: Tensor, w_up: Tensor, w_inj: Optional[Tensor], T: int) -> Tuple[Tensor, Optional[Tensor]]:
        dev, arch = R.device, get_device_arch(R.device)
        g = self.geom
        H, hc, hc_lr = g.n_embd, g.hc, g.hc_lr
        has_inj = w_inj is not None

        kn_n = f"mtp_hc_n_t{T}"
        xn = Tensor.empty(T * hc * H, dtype=dtypes.float32, device=dev).custom_kernel(
            R.reshape(-1), w_norm.reshape(-1),
            fxn=make_program_fxn(kn_n, _mtp_hc_bf16_norm_src(T, H, hc, g.eps, kn_n), T * hc, 256, Estimates(ops=T * hc * H * 3, mem=T * hc * H * 8), arch),
        )[0].reshape(T, hc * H)

        kn_d = f"mtp_hc_d_t{T}_i{int(has_inj)}"
        lo = Tensor.empty(T * hc_lr, dtype=dtypes.float32, device=dev)
        inj = Tensor.empty(T * hc, dtype=dtypes.float32, device=dev)
        w_inj_arg = w_inj if w_inj is not None else w_down
        n_out_r = hc_lr + (hc if has_inj else 0)
        outs = lo.custom_kernel(
            inj, xn.reshape(-1), w_down.reshape(-1), w_inj_arg.reshape(-1),
            fxn=make_program_fxn(kn_d, _mtp_hc_bf16_down_src(T, H, hc, hc_lr, has_inj, kn_d), (n_out_r, T), 256, Estimates(ops=T * n_out_r * hc * H * 2, mem=n_out_r * hc * H * 2), arch),
        )
        lo_t = outs[0].reshape(T, hc_lr)
        inj_t = outs[1].reshape(T, hc) if has_inj else None

        kn_u = f"mtp_hc_u_t{T}"
        mixed = Tensor.empty(T * H, dtype=dtypes.float32, device=dev).custom_kernel(
            xn.reshape(-1), lo_t.reshape(-1), w_up.reshape(-1),
            fxn=make_program_fxn(kn_u, _mtp_hc_bf16_up_mix_src(T, H, hc, hc_lr, kn_u), ((H + 255) // 256, T), 256, Estimates(ops=T * hc * H * hc_lr * 2, mem=hc * H * hc_lr * 2), arch),
        )[0].reshape(T, H)
        return mixed, inj_t

    def _hc_write(self, R: Tensor, bo: Tensor, inj: Tensor, T: int) -> Tensor:
        dev, arch = R.device, get_device_arch(R.device)
        g = self.geom
        kn = f"mtp_hc_w_t{T}"
        out = Tensor.empty(T * g.hc * g.n_embd, dtype=dtypes.float32, device=dev)
        return out.custom_kernel(
            R.reshape(-1), bo.reshape(-1), inj.reshape(-1),
            fxn=make_program_fxn(kn, _mtp_hc_write_src(T, g.n_embd, g.hc, kn), (T * g.hc * g.n_embd + 255) // 256, 256, Estimates(ops=T * g.hc * g.n_embd * 3, mem=T * g.hc * g.n_embd * 8), arch),
        )[0].reshape(T, g.hc, g.n_embd)

    def _front_on_rank(
        self, r: int, slot: _GPUMTPSeqSlot, R_in: Tensor, toks: Tensor, pos: Tensor, n_valid_t: Tensor, tag_buf: Tensor, T: int
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = self.devices[r]
        arch = get_device_arch(dev)
        g = self.geom
        H, hc = g.n_embd, g.hc
        w = self._weights[r]
        spec = self.engine.specs[r]
        v_loc_emb = spec.vocab_hi - spec.vocab_lo
        mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)

        emb_kn = f"mtp_emb_q8_r{r}_t{T}"
        emb_loc = Tensor.empty(T * H, dtype=dtypes.float32, device=dev).custom_kernel(
            self.engine._w_raw(r, "token_embd.weight").reshape(-1),
            toks.reshape(-1),
            fxn=make_program_fxn(emb_kn, _embed_q8_lookup_src(T, H, spec.vocab_lo, v_loc_emb, emb_kn), T * ((H + 255) // 256), 256, Estimates(ops=T * H * 2, mem=T * (H // 32) * 34), arch),
        )[0].reshape(T, H)
        emb = gtt_allreduce_bf16(emb_loc, mbox_dr, tag_buf, T, H, call_id=120) if self.tp_size == 2 else emb_loc

        en = _call_rmsnorm(emb, w["pre_fc_norm_emb"], T, H, g.eps)
        en_q8 = quantize_f32_to_q8_1(en, T, H)
        e2 = q8_gemv_t(w["fc_emb"], en_q8, H, H, T)

        hn = _call_rmsnorm(R_in.reshape(T, hc * H), w["pre_fc_norm_hid"], T, hc * H, g.eps).reshape(T * hc, H)
        if T * hc <= 16:
            hn_q8 = quantize_f32_to_q8_1(hn, T * hc, H)
            h2 = q8_gemv_t(w["fc_hid"], hn_q8, H, H, T * hc).reshape(T, hc, H)
        else:
            parts = []
            for s0 in range(0, T * hc, 16):
                nc = min(16, T * hc - s0)
                sub_q8 = quantize_f32_to_q8_1(hn[s0 : s0 + nc].contiguous(), nc, H)
                parts.append(q8_gemv_t(w["fc_hid"], sub_q8, H, H, nc))
            h2 = Tensor.cat(*parts, dim=0).contiguous().reshape(T, hc, H)

        ab_kn = f"mtp_add_bc_t{T}"
        R = Tensor.empty(T * hc * H, dtype=dtypes.float32, device=dev).custom_kernel(
            h2.reshape(-1), e2.reshape(-1),
            fxn=make_program_fxn(ab_kn, _mtp_add_broadcast_src(T, H, hc, ab_kn), (T * hc * H + 255) // 256, 256, Estimates(ops=T * hc * H, mem=T * hc * H * 8), arch),
        )[0].reshape(T, hc, H)

        mixed_attn, inj_attn = self._hc_bf16_read(R, w["attn_hc_norm"], w["attn_hc_down"], w["attn_hc_up"], w["attn_hc_inj"], T)
        assert inj_attn is not None
        xq_attn = quantize_f32_to_q8_1(mixed_attn, T, H)
        k_raw = q8_gemv_t(w["k_proj"], xq_attn, g.head_dim, H, T)
        v_raw = q8_gemv_t(w["v_proj"], xq_attn, g.head_dim, H, T)

        kn_kw = f"mtp_kvw_t{T}_rs{self.ring_slots}"
        kv_outs = slot.k_rings[r].reshape(-1).custom_kernel(
            slot.v_rings[r].reshape(-1),
            k_raw.reshape(-1), v_raw.reshape(-1), w["k_norm"].reshape(-1),
            self.engine._cos_tab_dev[r].reshape(-1), self.engine._sin_tab_dev[r].reshape(-1),
            pos.reshape(-1), n_valid_t.reshape(-1),
            fxn=make_program_fxn(kn_kw, _mtp_qsa_k_norm_rope_write_src(T, self.ring_slots, g.eps, kn_kw), T, 256, Estimates(ops=T * 2048, mem=T * 2048), arch),
        )
        kr_upd = kv_outs[0].reshape(self.ring_slots, g.head_dim)
        vr_upd = kv_outs[1].reshape(self.ring_slots, g.head_dim)
        return R, xq_attn, inj_attn, kr_upd, vr_upd, tag_buf, emb

    def _kv_only_chunk8(self, slot: _GPUMTPSeqSlot, R_bf16: np.ndarray, toks: np.ndarray, positions: np.ndarray) -> None:
        n_valid = int(len(toks))
        assert 1 <= n_valid <= 8
        g = self.geom
        R_f32 = (R_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n_valid, g.hc, g.n_embd)
        if n_valid < 8:
            Rp = np.zeros((8, g.hc, g.n_embd), dtype=np.float32); Rp[:n_valid] = R_f32
            tp = np.zeros((8,), dtype=np.int32); tp[:n_valid] = toks
            pp = np.zeros((8,), dtype=np.int32); pp[:n_valid] = positions
        else:
            Rp, tp, pp = R_f32, np.asarray(toks, dtype=np.int32), np.asarray(positions, dtype=np.int32)
        nv_np = np.array([n_valid], dtype=np.int32)

        def _body_tensors(Rs: List[Tensor], ts: List[Tensor], ps: List[Tensor], ns: List[Tensor]) -> Tensor:
            embs: List[Tensor] = []
            tail: List[Tensor] = []
            k_res = []
            for r in range(self.tp_size):
                tb = self.gtt_cluster.bump_tag_uop(r)
                _, _, _, kr, vr, tb, emb_r = self._front_on_rank(r, slot, Rs[r], ts[r], ps[r], ns[r], tb, 8)
                embs.append(emb_r)
                tail.extend([kr, vr, tb])
                k_res.append(kr)
            Tensor.realize(*(embs + tail))
            return k_res[0]

        if self.use_jit:
            if slot.slot_idx not in self._jit_kv8:
                hp_R = [_HostPinnedArray(dev, (8, g.hc, g.n_embd), dtypes.float32, np.float32) for dev in self.devices]
                hp_t = [_HostPinnedArray(dev, (8,), dtypes.int32, np.int32) for dev in self.devices]
                hp_p = [_HostPinnedArray(dev, (8,), dtypes.int32, np.int32) for dev in self.devices]
                hp_n = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                self._kv_io[slot.slot_idx] = {"R": hp_R, "t": hp_t, "p": hp_p, "n": hp_n, "_all": hp_R + hp_t + hp_p + hp_n}
                @TinyJit
                def _kv_jit():
                    return _body_tensors([x.tensor for x in hp_R], [x.tensor for x in hp_t], [x.tensor for x in hp_p], [x.tensor for x in hp_n])
                self._jit_kv8[slot.slot_idx] = _kv_jit
            kio = self._kv_io[slot.slot_idx]
            for r in range(self.tp_size):
                kio["R"][r].write(Rp)
                kio["t"][r].write(tp)
                kio["p"][r].write(pp)
                kio["n"][r].write(nv_np)
            self._jit_kv8[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
        else:
            R_devs = [Tensor(Rp, dtype=dtypes.float32, device=dev) for dev in self.devices]
            t_devs = [Tensor(tp, dtype=dtypes.int32, device=dev) for dev in self.devices]
            p_devs = [Tensor(pp, dtype=dtypes.int32, device=dev) for dev in self.devices]
            n_devs = [Tensor(nv_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(R_devs + t_devs + p_devs + n_devs))
            _body_tensors(R_devs, t_devs, p_devs, n_devs)

    def _kv_only_batch(self, slot: _GPUMTPSeqSlot, R_bf16: np.ndarray, toks: Sequence[int], start_pos: int) -> None:
        t0 = time.perf_counter()
        n = len(toks)
        if n <= 0:
            return
        if n > self.geom.mtp_window:
            skip = n - self.geom.mtp_window
            R_bf16 = R_bf16[skip:]
            toks = toks[skip:]
            start_pos += skip
            n = self.geom.mtp_window
        toks_np = np.asarray(toks, dtype=np.int32)
        pos_np = np.arange(start_pos, start_pos + n, dtype=np.int32)
        for c0 in range(0, n, 8):
            c1 = min(n, c0 + 8)
            self._kv_only_chunk8(slot, R_bf16[c0:c1], toks_np[c0:c1], pos_np[c0:c1])
        self._kv_ms += (time.perf_counter() - t0) * 1000.0

    def _full_step_t1(self, slot: _GPUMTPSeqSlot, R_f32: np.ndarray, tok_id: int, cell_pos: int) -> Tuple[np.ndarray, int, float]:
        from flash_next.drafters.mtp import mtp_window_qsa_attn

        g = self.geom
        H, hc = g.n_embd, g.hc
        R_in_np = np.ascontiguousarray(R_f32, dtype=np.float32).reshape(1, hc, H)
        tok_np = np.array([int(tok_id)], dtype=np.int32)
        pos_np = np.array([int(cell_pos)], dtype=np.int32)
        nv_np = np.array([1], dtype=np.int32)

        def _step_body_tensors(Rs: List[Tensor], ts: List[Tensor], ps: List[Tensor], ns: List[Tensor], out_st: Optional[List[_HostPinnedArray]] = None, out_bi: Optional[List[_HostPinnedArray]] = None, out_rn: Optional[_HostPinnedArray] = None):
            R_next_ranks: List[Tensor] = []
            stats_ranks: List[Tensor] = []
            best_ranks: List[Tensor] = []
            tags_next: List[Tensor] = []
            emb_list: List[Tensor] = []
            kr_list: List[Tensor] = []
            vr_list: List[Tensor] = []
            bo_list: List[Tensor] = []
            ymoe_list: List[Tensor] = []

            for r in range(self.tp_size):
                dev = self.devices[r]
                arch = get_device_arch(dev)
                w = self._weights[r]
                mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)
                tb = self.gtt_cluster.bump_tag_uop(r)

                R, xq_attn, inj_attn, kr_upd, vr_upd, tb, emb_r = self._front_on_rank(r, slot, Rs[r], ts[r], ps[r], ns[r], tb, 1)
                emb_list.append(emb_r)
                kr_list.append(kr_upd)
                vr_list.append(vr_upd)

                q_full = q8_gemv_t(w["q_proj"], xq_attn, self.n_head_local * 2 * g.head_dim, H, 1)
                kn_q = f"mtp_qsplit_h{self.n_head_local}"
                q_rot = Tensor.empty(self.n_head_local * g.head_dim, dtype=dtypes.float32, device=dev)
                q_gate = Tensor.empty(self.n_head_local * g.head_dim, dtype=dtypes.float32, device=dev)
                q_outs = q_rot.custom_kernel(
                    q_gate, q_full.reshape(-1), w["q_norm"].reshape(-1),
                    self.engine._cos_tab_dev[r].reshape(-1), self.engine._sin_tab_dev[r].reshape(-1), ps[r].reshape(-1),
                    fxn=make_program_fxn(kn_q, _mtp_qsa_q_split_norm_rope_src(self.n_head_local, g.eps, kn_q), self.n_head_local, 256, Estimates(ops=self.n_head_local * 2048, mem=self.n_head_local * 4096), arch),
                )
                attn_out = mtp_window_qsa_attn(
                    q_outs[0].reshape(self.n_head_local, g.head_dim),
                    q_outs[1].reshape(self.n_head_local, g.head_dim),
                    kr_upd, vr_upd, ps[r],
                    n_head_local=self.n_head_local, head_dim=g.head_dim, mtp_window=g.mtp_window,
                )
                ao_q8 = quantize_f32_to_q8_1(attn_out.reshape(1, self.n_head_local * g.head_dim), 1, self.n_head_local * g.head_dim)
                bo_part = q8_gemv_t(w["o_proj"], ao_q8, H, self.n_head_local * g.head_dim, 1)
                bo = gtt_allreduce_bf16(bo_part, mbox_dr, tb, 1, H, call_id=121) if self.tp_size == 2 else bo_part
                bo_list.append(bo)

                R = self._hc_write(R, bo, inj_attn, 1)
                mixed_mlp, inj_mlp = self._hc_bf16_read(R, w["mlp_hc_norm"], w["mlp_hc_down"], w["mlp_hc_up"], w["mlp_hc_inj"], 1)
                assert inj_mlp is not None

                e_lo = r * (g.n_expert // self.tp_size)
                e_hi = e_lo + (g.n_expert // self.tp_size)
                route = router_topk_group(
                    mixed_mlp, w["router_gate"], 1,
                    e_start=e_lo, n_local_experts=(g.n_expert // self.tp_size),
                    w_sh_gate=w["shexp_gate"],
                )
                sh_q8_in = quantize_f32_to_q8_1(mixed_mlp, 1, H)
                sh_out = shexp_decode(
                    sh_q8_in, w["sh_gate"], w["sh_up"], w["sh_down"], 1,
                    n_ff_local=self.n_ff_sh_local, sh_logit=None,
                )
                sh_logit = route["sh_logit"]
                mxq, mxd = _call_quant_planar(mixed_mlp, 1, H)

                kn_gu = f"mtp_s2_gu_r{r}"
                inter = Tensor.empty(g.n_expert_used * g.n_ff, dtype=dtypes.float32, device=dev).custom_kernel(
                    w["experts"].reshape(-1), mxq.reshape(-1), mxd.reshape(-1), route["top_idx"].reshape(-1),
                    fxn=make_program_fxn(kn_gu, _mtp_s2_q2_gu_ep2_src(H, g.n_ff, g.n_expert_used, e_lo, e_hi, kn_gu), ((g.n_ff + 3) // 4, g.n_expert_used), 128, Estimates(ops=5 * 2 * g.n_ff * H * 2, mem=5 * 820000), arch),
                )[0].reshape(g.n_expert_used, g.n_ff)
                iq, id_s = _call_quant_planar(inter, g.n_expert_used, g.n_ff)

                kn_dn = f"mtp_s2_dn_r{r}"
                moe_part = Tensor.empty(H, dtype=dtypes.float32, device=dev).custom_kernel(
                    w["experts"].reshape(-1), iq.reshape(-1), id_s.reshape(-1),
                    route["top_idx"].reshape(-1), route["top_w"].reshape(-1),
                    sh_out.reshape(-1), sh_logit.reshape(-1),
                    fxn=make_program_fxn(kn_dn, _mtp_s2_q2_down_ep2_src(H, g.n_ff, g.n_expert_used, e_lo, e_hi, kn_dn), (H + 3) // 4, 128, Estimates(ops=5 * H * g.n_ff * 2, mem=5 * 450000), arch),
                )[0].reshape(1, H)
                y_moe = gtt_allreduce_bf16(moe_part, mbox_dr, tb, 1, H, call_id=122) if self.tp_size == 2 else moe_part
                ymoe_list.append(y_moe)

                R_out = self._hc_write(R, y_moe, inj_mlp, 1)
                sample_h, _ = self._hc_bf16_read(R_out, w["head_hc_norm"], w["head_hc_down"], w["head_hc_up"], None, 1)
                sh_q8 = quantize_f32_to_q8_1(sample_h, 1, H)
                logits_loc = lm_head_q8_indexed(
                    self.engine._w_raw(r, "output.weight"),
                    sh_q8,
                    self.local_row_ids[r],
                    self.v_local_counts[r],
                    H,
                    1,
                )
                kn_al = f"mtp_argmax_lse_v{self.v_local_counts[r]}"
                st_f32 = Tensor.empty(2, dtype=dtypes.float32, device=dev)
                bid_i32 = Tensor.empty(1, dtype=dtypes.int32, device=dev)
                al_outs = st_f32.custom_kernel(
                    bid_i32, logits_loc.reshape(-1), self.global_vocab_ids[r].reshape(-1),
                    fxn=make_program_fxn(kn_al, _mtp_vocab_argmax_lse_src(self.v_local_counts[r], kn_al), 1, 256, Estimates(ops=self.v_local_counts[r] * 4, mem=self.v_local_counts[r] * 4), arch),
                )
                R_next_ranks.append(R_out)
                stats_ranks.append(al_outs[0])
                best_ranks.append(al_outs[1])
                tags_next.append(tb)

            flat: List[Tensor] = list(emb_list)
            for r in range(self.tp_size):
                flat.extend([kr_list[r], vr_list[r], bo_list[r]])
            for r in range(self.tp_size):
                flat.append(ymoe_list[r])
            for r in range(self.tp_size):
                flat.extend([R_next_ranks[r], stats_ranks[r], best_ranks[r], tags_next[r]])
                if out_st is not None and out_bi is not None:
                    flat.append(out_st[r].tensor.assign(stats_ranks[r].reshape(out_st[r].shape)))
                    flat.append(out_bi[r].tensor.assign(best_ranks[r].reshape(out_bi[r].shape)))
            if out_rn is not None:
                flat.append(out_rn.tensor.assign(R_next_ranks[0].reshape(out_rn.shape)))
            Tensor.realize(*flat)
            return R_next_ranks[0], stats_ranks, best_ranks

        if self.use_jit:
            if slot.slot_idx not in self._jit_step:
                hp_R = [_HostPinnedArray(dev, (1, hc, H), dtypes.float32, np.float32) for dev in self.devices]
                hp_t = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_p = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_n = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_st = [_HostPinnedArray(dev, (2,), dtypes.float32, np.float32) for dev in self.devices]
                hp_bi = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_rn = _HostPinnedArray(self.devices[0], (hc, H), dtypes.float32, np.float32)
                self._step_io[slot.slot_idx] = {"R": hp_R, "t": hp_t, "p": hp_p, "n": hp_n, "st": hp_st, "bi": hp_bi, "rn": hp_rn, "_all": hp_R + hp_t + hp_p + hp_n + hp_st + hp_bi + [hp_rn]}
                @TinyJit
                def _st_jit():
                    return _step_body_tensors([x.tensor for x in hp_R], [x.tensor for x in hp_t], [x.tensor for x in hp_p], [x.tensor for x in hp_n], hp_st, hp_bi, hp_rn)
                self._jit_step[slot.slot_idx] = _st_jit
            sio = self._step_io[slot.slot_idx]
            for r in range(self.tp_size):
                sio["R"][r].write(R_in_np)
                sio["t"][r].write(tok_np)
                sio["p"][r].write(pos_np)
                sio["n"][r].write(nv_np)
            self._jit_step[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedMTPDrafter._full_step_t1")
            s0 = sio["st"][0].view
            b0 = int(sio["bi"][0].view[0])
            m0, se0 = float(s0[0]), float(s0[1])
            if self.tp_size == 2:
                s1 = sio["st"][1].view
                b1 = int(sio["bi"][1].view[0])
                m1, se1 = float(s1[0]), float(s1[1])
                if m1 > m0 or (m1 == m0 and b1 < b0):
                    best_tok, best_v = b1, m1
                else:
                    best_tok, best_v = b0, m0
                mg = max(m0, m1)
                denom = se0 * math.exp(m0 - mg) + se1 * math.exp(m1 - mg)
                top1_prob = math.exp(best_v - mg) / max(denom, 1e-30)
            else:
                best_tok, best_v = b0, m0
                top1_prob = 1.0 / max(se0, 1e-30)
            return sio["rn"].read_copy(), best_tok, float(top1_prob)
        else:
            R_devs = [Tensor(R_in_np, dtype=dtypes.float32, device=dev) for dev in self.devices]
            t_devs = [Tensor(tok_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            p_devs = [Tensor(pos_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            n_devs = [Tensor(nv_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(R_devs + t_devs + p_devs + n_devs))
            R_next0, stats_ranks, best_ranks = _step_body_tensors(R_devs, t_devs, p_devs, n_devs)
            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedMTPDrafter._full_step_t1")
            s0 = stats_ranks[0].numpy()
            b0 = int(best_ranks[0].numpy()[0])
            m0, se0 = float(s0[0]), float(s0[1])
            if self.tp_size == 2:
                s1 = stats_ranks[1].numpy()
                b1 = int(best_ranks[1].numpy()[0])
                m1, se1 = float(s1[0]), float(s1[1])
                if m1 > m0 or (m1 == m0 and b1 < b0):
                    best_tok, best_v = b1, m1
                else:
                    best_tok, best_v = b0, m0
                mg = max(m0, m1)
                denom = se0 * math.exp(m0 - mg) + se1 * math.exp(m1 - mg)
                top1_prob = math.exp(best_v - mg) / max(denom, 1e-30)
            else:
                best_tok, best_v = b0, m0
                top1_prob = 1.0 / max(se0, 1e-30)
            return R_next0.numpy().reshape(hc, H), best_tok, float(top1_prob)

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        slot = self._get_or_create_slot(seq_id)
        R_bf16 = getattr(self.engine, "_last_R_final_bf16_by_seq", {}).get(seq_id, getattr(self.engine, "_last_R_final_bf16", None))
        if R_bf16 is None or len(tokens) == 0:
            return
        R_arr = np.asarray(R_bf16, dtype=np.uint16).reshape(len(tokens), self.geom.hc, self.geom.n_embd)
        if slot.pending_R_bf16 is not None and slot.pending_cell == start_pos - 1:
            self._kv_only_batch(slot, slot.pending_R_bf16[None, :, :], [int(tokens[0])], start_pos - 1)
        if len(tokens) > 1:
            self._kv_only_batch(slot, R_arr[:-1], [int(t) for t in tokens[1:]], start_pos)
        slot.pending_R_bf16 = R_arr[-1].copy()
        slot.pending_cell = int(start_pos) + len(tokens) - 1
        slot.pending_written = False

    def propose(
        self,
        seq_id: int,
        anchor_token: int,
        pos: int,
        context_tokens: Sequence[int],
        *,
        last_hidden: Optional[np.ndarray] = None,
        tap_hidden: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        t0 = time.perf_counter()
        slot = self._get_or_create_slot(seq_id)
        if slot.pending_R_bf16 is None or slot.pending_cell < 0:
            return DraftProposal(tokens=[], confidences=[], source="mtp")

        R_cur = (slot.pending_R_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        tok_cur = int(anchor_token)
        cell_cur = int(slot.pending_cell)

        drafts: List[int] = []
        probs: List[float] = []
        for j in range(self.max_draft_tokens):
            R_next, best_tok, prob = self._full_step_t1(slot, R_cur, tok_cur, cell_cur)
            if j == 0:
                slot.pending_written = True
            drafts.append(best_tok)
            probs.append(prob)
            if j + 1 < self.max_draft_tokens and prob < self.spec_min_p:
                break
            R_cur = R_next
            tok_cur = best_tok
            cell_cur += 1

        self._calls += 1
        self._tokens_proposed += len(drafts)
        self._propose_ms += (time.perf_counter() - t0) * 1000.0
        return DraftProposal(tokens=drafts, confidences=probs, source="mtp")

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        self._tokens_accepted += int(outcome.n_drafts_accepted)
        slot = self._get_or_create_slot(seq_id)
        R_bf16 = getattr(self.engine, "_last_R_final_bf16_by_seq", {}).get(seq_id, getattr(self.engine, "_last_R_final_bf16", None))
        if R_bf16 is None:
            return
        n_rows = 1 + int(outcome.n_drafts_proposed)
        R_arr = np.asarray(R_bf16, dtype=np.uint16).reshape(n_rows, self.geom.hc, self.geom.n_embd)
        n_acc = int(outcome.n_drafts_accepted)
        base_cell = slot.pending_cell + 1
        # If HybridDrafter skipped propose() on this step, backfill pending_cell with (pending_R, anchor_token)
        if not slot.pending_written and slot.pending_R_bf16 is not None and slot.pending_cell >= 0:
            eng_slot = self.engine._seq_slots.get(seq_id)
            if eng_slot is not None and base_cell < len(eng_slot.token_history):
                anchor_tok = int(eng_slot.token_history[base_cell])
                self._kv_only_batch(slot, slot.pending_R_bf16[None, :, :], [anchor_tok], slot.pending_cell)
        if n_acc > 0:
            self._kv_only_batch(slot, R_arr[:n_acc], [int(t) for t in outcome.accepted_tokens[:n_acc]], base_cell)
        slot.pending_R_bf16 = R_arr[n_acc].copy()
        slot.pending_cell = base_cell + n_acc
        slot.pending_written = False

    def stats(self) -> Dict[str, Any]:
        return {
            "kind": "mtp_gpu",
            "calls": self._calls,
            "tokens_proposed": self._tokens_proposed,
            "tokens_accepted": self._tokens_accepted,
            "acceptance_rate": (self._tokens_accepted / self._tokens_proposed) if self._tokens_proposed > 0 else 0.0,
            "propose_ms": self._propose_ms,
            "avg_propose_ms": (self._propose_ms / self._calls) if self._calls > 0 else 0.0,
            "kv_ms": self._kv_ms,
            "vram_bytes_per_card": self.vram_bytes_per_card(),
        }

    def close(self) -> None:
        self._jit_step.clear()
        self._jit_kv8.clear()
        for io_m in (self._step_io, self._kv_io):
            for entry in io_m.values():
                for obj in entry.get("_all", []):
                    obj.deallocate()
            io_m.clear()

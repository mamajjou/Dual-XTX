"""GPU-Accelerated Sharded TP=2 / EP=2 Drafters (DFlash2 + MTP) on Dual RX 7900 XTX (`gfx1100`).

Shares the target engine's already-resident vocab-sharded `token_embd.weight` and
`output.weight` Q8_0 weights across `AMD:0` and `AMD:1` (ZERO extra embedding/LM-head VRAM!),
places DFlash2's 242.5 MiB candidate-selector codebooks in KFD host-pinned RAM (0 MiB VRAM),
and executes both DFlash2 and MTP using fused single-graph `@TinyJit` pipelines,
cross-rank lock-free GTT mailbox merges, and zero-spill Wave32 HIP kernels.
"""

from __future__ import annotations

import ctypes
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
    mtp_window_qsa_attn,
    parse_mtp_dir,
    s2_expert_blob_bytes,
)
from flash_next.kernels.compiler import (
    DEFAULT_ARCH,
    KernelInspection,
    RDNA3_PRELUDE,
    compile_and_inspect_gfx1100,
    get_device_arch,
    make_program_fxn,
)
from flash_next.kernels.gtt_hc import GTT_WATCHDOG_TICKS, gtt_allreduce_bf16


# ===========================================================================
# Shared Pure-HIP Helpers & Fused Kernels (0 register spills, FLAT=0)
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

_GLOBAL_HELPERS = r"""
DEV u32 gd_ld_u16_g(const u8* p) {
  const u64 off = (u64)p & 3ull;
  const u32 v = ld_u32(p - off);
  return (v >> (off * 8u)) & 0xffffu;
}
DEV i8 gd_quant_elem(float v, float inv_amax) {
  float qf = fast_rintf(v * inv_amax);
  if (qf > 127.0f) qf = 127.0f;
  if (qf < -127.0f) qf = -127.0f;
  return (i8)(i32)qf;
}
"""

_GTT_DEVICE_INLINE = rf"""
DEV void gd_gtt_signal_block(u32* my_flag_base, u32 block_idx, u32 tag) {{
  BAR();
  if (tid() == 0u) {{
    sys_fence_release();
    st_u32_volatile(my_flag_base + block_idx, tag);
  }}
}}
DEV void gd_gtt_wait_block(const u32* peer_flag_base, u32 block_idx, u32 tag, u32* err_ptr) {{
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
"""


def _act_parts(has_active: bool) -> Tuple[str, str]:
    if has_active:
        return ",\n    const i32* __restrict__ active_buf", "  if (active_buf[0] == 0) return;\n"
    return "", ""


def _embed_q8_lookup_src(
    T: int, n_embd: int, vocab_lo: int, v_local: int, name: str, *, has_active: bool = False
) -> str:
    nb = n_embd // 32
    row_bytes = nb * 34
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const u8* __restrict__ W_q8,
    const i32* __restrict__ toks{act_sig}) {{
{act_chk}  const u32 idx = wg_id() * 256u + tid();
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
  const float sc = f16_to_f32(gd_ld_u16_g(bp));
  const i8 qv = (i8)ld_u8_safe(bp + 2u + off);
  out[idx] = sc * (float)qv;
}}
"""


def _rmsnorm_quant_src(
    rows: int,
    dim: int,
    eps: float,
    name: str,
    *,
    offset_row: int = 0,
    in_u16: bool = False,
    out_f32: bool = True,
    out_planar: bool = True,
    out_q8_1: bool = False,
    has_active: bool = False,
) -> str:
    """Fused RMSNorm -> optional F32 + planar int8 + Q8_1 quant in ONE Wave32 kernel."""
    assert dim % 32 == 0 and (out_f32 or out_planar or out_q8_1)
    n_blks = dim // 32
    k_it = (n_blks + 7) // 8
    in_type = "u16" if in_u16 else "float"
    act_sig, act_chk = _act_parts(has_active)

    out_params = []
    if out_f32:
        out_params.append("float* __restrict__ out_f32")
    if out_planar:
        out_params.append("i8* __restrict__ out_pq")
        out_params.append("float* __restrict__ out_pd")
    if out_q8_1:
        out_params.append("u8* __restrict__ out_q8")
    out_sig = ",\n    ".join(out_params)

    def _emit_stores(var: str, blk_expr: str) -> str:
        lines: List[str] = []
        if out_f32:
            lines.append(f"out_f32[(u64)r * {dim}ull + (u64)({blk_expr}) * 32ull + lane] = {var};")
        if out_planar:
            lines.append(f"""{{
      const float amax = wave_max(__builtin_fabsf({var}));
      const float d = amax * (1.0f / 127.0f);
      const float inv_a = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      out_pq[(u64)r * {dim}ull + (u64)({blk_expr}) * 32ull + lane] = gd_quant_elem({var}, inv_a);
      if (lane == 0u) out_pd[(u64)r * {n_blks}ull + ({blk_expr})] = d;
    }}""")
        if out_q8_1:
            lines.append(f"q8_1_store_lane({var}, out_q8 + ((u64)r * {n_blks}ull + ({blk_expr})) * 36ull, lane);")
        return "\n    ".join(lines)

    if dim <= 4096:
        load_expr = (
            f"bf16_to_f32(gd_ld_u16_g((const u8*)(xr + (u64)blk * 32ull + lane)))"
            if in_u16 else
            f"xr[(u64)blk * 32ull + lane]"
        )
        body = rf"""
  float xv[{k_it}];
  float ss = 0.0f;
  #pragma unroll
  for (u32 k = 0u; k < {k_it}u; k++) {{
    const u32 blk = wave + k * 8u;
    float v = 0.0f;
    if (blk < {n_blks}u) {{
      v = {load_expr};
      ss = __builtin_fmaf(v, v, ss);
    }}
    xv[k] = v;
  }}
  ss = wave_sum(ss);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float t = (lane < 8u) ? s_w[lane] : 0.0f;
    t = wave_sum(t);
    if (lane == 0u) s_w[0] = fast_rsqrtf(t * {(1.0 / dim):.12f}f + {eps:.9e}f);
  }}
  BAR();
  const float inv = s_w[0];
  #pragma unroll
  for (u32 k = 0u; k < {k_it}u; k++) {{
    const u32 blk = wave + k * 8u;
    if (blk < {n_blks}u) {{
      const float nv = xv[k] * inv * wr[(u64)blk * 32ull + lane];
      {_emit_stores("nv", "blk")}
    }}
  }}"""
    else:
        load_expr = (
            f"bf16_to_f32(gd_ld_u16_g((const u8*)(xr + (u64)blk * 32ull + lane)))"
            if in_u16 else
            f"xr[(u64)blk * 32ull + lane]"
        )
        body = rf"""
  float ss = 0.0f;
  for (u32 blk = wave; blk < {n_blks}u; blk += 8u) {{
    const float v = {load_expr};
    ss = __builtin_fmaf(v, v, ss);
  }}
  ss = wave_sum(ss);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float t = (lane < 8u) ? s_w[lane] : 0.0f;
    t = wave_sum(t);
    if (lane == 0u) s_w[0] = fast_rsqrtf(t * {(1.0 / dim):.12f}f + {eps:.9e}f);
  }}
  BAR();
  const float inv = s_w[0];
  for (u32 blk = wave; blk < {n_blks}u; blk += 8u) {{
    const float nv = ({load_expr}) * inv * wr[(u64)blk * 32ull + lane];
    {_emit_stores("nv", "blk")}
  }}"""

    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    {out_sig},
    const {in_type}* __restrict__ x,
    const float* __restrict__ w{act_sig}) {{
{act_chk}  const u32 r = wg_id();
  if (r >= {rows}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float s_w[8];
  const {in_type}* xr = x + (u64)(r + {offset_row}u) * {dim}ull;
  const float* wr = w;
{body}
}}
"""


def _quant_act_planar_src(rows: int, K: int, name: str, *, has_active: bool = False) -> str:
    assert K % 32 == 0
    nb = K // 32
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 128)(
    i8* __restrict__ xq,
    float* __restrict__ xd,
    const float* __restrict__ x{act_sig}) {{
{act_chk}  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 gblk = wg_id() * 4u + wave;
  if (gblk >= {rows * nb}u) return;
  const u64 base = (u64)gblk * 32ull;
  const float v = x[base + lane];
  const float amax = wave_max(__builtin_fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  xq[base + lane] = gd_quant_elem(v, inv);
  if (lane == 0u) xd[gblk] = d;
}}
"""


def _swiglu_quant_split_src(rows: int, inter_local: int, name: str) -> str:
    """Read fused stacked gu [rows, 2 * inter_local] and emit planar SwiGLU int8 (gq, gd)."""
    assert inter_local % 32 == 0
    nb = inter_local // 32
    stride = 2 * inter_local
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 128)(
    i8* __restrict__ xq,
    float* __restrict__ xd,
    const float* __restrict__ gu) {{
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 gblk = wg_id() * 4u + wave;
  if (gblk >= {rows * nb}u) return;
  const u32 row = gblk / {nb}u;
  const u32 blk = gblk - row * {nb}u;
  const u64 goff = (u64)row * {stride}ull + (u64)blk * 32ull + lane;
  const float v = fast_silu(gu[goff]) * gu[goff + {inter_local}ull];
  const float amax = wave_max(__builtin_fabsf(v));
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  xq[(u64)gblk * 32ull + lane] = gd_quant_elem(v, inv);
  if (lane == 0u) xd[gblk] = d;
}}
"""


# ===========================================================================
# DFlash2 Fused GPU Kernels
# ===========================================================================

def _df_dyn_conv_prep_quant_src(hidden: int, group: int, rows: int, name: str) -> str:
    """Fused DFlash2 prepare dyn_conv + planar int8 quant (0 intermediate buffer)."""
    assert hidden % 128 == 0 and 32 % group == 0
    nb = hidden // 32
    groups = hidden // group
    dyn_stride = 4 * groups
    bpg_wg = nb // 4
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 128)(
    i8* __restrict__ xq,
    float* __restrict__ xd,
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base) {{
  const u32 wg = wg_id();
  const u32 b = wg / {bpg_wg}u;
  if (b >= {rows}u) return;
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 blk = (wg - b * {bpg_wg}u) * 4u + wave;
  const u32 c = blk * 32u + lane;
  const u32 g = c / {group}u;
  const u64 dbase = (u64)b * {dyn_stride}ull;
  const u64 idx = (u64)b * {hidden}ull + c;

  const float k0 = base[c] + dyn[dbase + g];
  float acc = k0 * x[idx];
  if (b > 0u) {{
    const float k1 = base[{hidden}u + c] + dyn[dbase + {groups}u + g];
    acc = __builtin_fmaf(k1, x[(u64)(b - 1u) * {hidden}ull + c], acc);
  }}
  const float amax = wave_max(__builtin_fabsf(acc));
  const float d = amax * (1.0f / 127.0f);
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const u32 gblk = b * {nb}u + blk;
  xq[(u64)gblk * 32ull + lane] = gd_quant_elem(acc, inv);
  if (lane == 0u) xd[gblk] = d;
}}
"""


def _df_dyn_conv_fin_rmsnorm_quant_src(
    hidden: int,
    group: int,
    total_rows: int,
    eps: float,
    name: str,
    *,
    offset_row: int = 0,
    out_rows: Optional[int] = None,
    want_h: bool = True,
    want_xn: bool = True,
    want_planar: bool = True,
    want_q8_1: bool = False,
) -> str:
    """Fused dyn_conv(finish + residual) -> RMSNorm -> optional (h, xn, planar int8, Q8_1)."""
    assert hidden % 256 == 0 and hidden <= 4096
    n_out_r = total_rows if out_rows is None else out_rows
    groups = hidden // group
    dyn_stride = 4 * groups
    n_blks = hidden // 32
    k_it = n_blks // 8

    outs: List[str] = []
    if want_h:
        outs.append("float* __restrict__ h_out")
    if want_xn:
        outs.append("float* __restrict__ xn_out")
    if want_planar:
        outs.append("i8* __restrict__ xq_out")
        outs.append("float* __restrict__ xd_out")
    if want_q8_1:
        outs.append("u8* __restrict__ xq8_out")
    out_sig = ",\n    ".join(outs)

    h_store = "if (b < {total_rows}u) h_out[idx] = hv[k];".format(total_rows=total_rows) if want_h else ""
    xn_store = "xn_out[(u64)out_r * {hidden}ull + c] = nv;".format(hidden=hidden) if want_xn else ""
    pq_store = rf"""{{
      const float amax = wave_max(__builtin_fabsf(nv));
      const float d = amax * (1.0f / 127.0f);
      const float inv_a = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      xq_out[(u64)out_r * {hidden}ull + c] = gd_quant_elem(nv, inv_a);
      if (lane == 0u) xd_out[(u64)out_r * {n_blks}ull + blk] = d;
    }}""" if want_planar else ""
    q8_store = f"q8_1_store_lane(nv, xq8_out + ((u64)out_r * {n_blks}ull + blk) * 36ull, lane);" if want_q8_1 else ""

    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    {out_sig},
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    const float* __restrict__ resid,
    const float* __restrict__ w_ln) {{
  const u32 out_r = wg_id();
  if (out_r >= {n_out_r}u) return;
  const u32 b = out_r + {offset_row}u;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float s_w[8];

  const u64 dbase = (u64)b * {dyn_stride}ull + {2 * groups}ull;
  float hv[{k_it}];
  float ss = 0.0f;
  #pragma unroll
  for (u32 k = 0u; k < {k_it}u; k++) {{
    const u32 blk = wave + k * 8u;
    const u32 c = blk * 32u + lane;
    const u32 g = c / {group}u;
    const u64 idx = (u64)b * {hidden}ull + c;
    const float k0 = base[c] + dyn[dbase + g];
    float acc = k0 * x[idx];
    if (b > 0u) {{
      const float k1 = base[{hidden}u + c] + dyn[dbase + {groups}u + g];
      acc = __builtin_fmaf(k1, x[(u64)(b - 1u) * {hidden}ull + c], acc);
    }}
    hv[k] = resid[idx] + acc;
    {h_store}
    ss = __builtin_fmaf(hv[k], hv[k], ss);
  }}
  ss = wave_sum(ss);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (wave == 0u) {{
    float t = (lane < 8u) ? s_w[lane] : 0.0f;
    t = wave_sum(t);
    if (lane == 0u) s_w[0] = fast_rsqrtf(t * {(1.0 / hidden):.12f}f + {eps:.9e}f);
  }}
  BAR();
  const float inv = s_w[0];
  #pragma unroll
  for (u32 k = 0u; k < {k_it}u; k++) {{
    const u32 blk = wave + k * 8u;
    const u32 c = blk * 32u + lane;
    const float nv = hv[k] * inv * w_ln[c];
    {xn_store}
    {pq_store}
    {q8_store}
  }}
}}
"""


def _df_qkv_split_norm_rope_src(
    rows: int, n_heads: int, n_kv: int, head_dim: int, eps: float, name: str
) -> str:
    """Split stacked QKV [rows, (n_heads + 2*n_kv)*128] -> Q_rot, K_rot, V_out in ONE launch."""
    assert head_dim == 128
    tot_h = n_heads + 2 * n_kv
    return RDNA3_PRELUDE + _SINCOS_HELPER + rf"""
KERNEL({name}, 128)(
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    const float* __restrict__ qkv,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const i32* __restrict__ pos,
    const float* __restrict__ inv_freq) {{
  const u32 gid = wg_id();
  if (gid >= {rows * tot_h}u) return;
  const u32 row = gid / {tot_h}u;
  const u32 h = gid - row * {tot_h}u;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  const u64 in_base = (u64)gid * 128ull;

  if (h >= {n_heads + n_kv}u) {{
    const u32 hv = h - {n_heads + n_kv}u;
    v_out[((u64)row * {n_kv}ull + hv) * 128ull + d] = qkv[in_base + d];
    return;
  }}

  __attribute__((shared)) float s_w[4];
  __attribute__((shared)) float s_xn[128];

  const bool is_q = (h < {n_heads}u);
  const float xv = qkv[in_base + d];
  float ss = wave_sum(xv * xv);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (d == 0u) {{
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_w[0] = fast_rsqrtf(tot * (1.0f / 128.0f) + {eps:.9e}f);
  }}
  BAR();
  s_xn[d] = xv * s_w[0] * (is_q ? w_q[d] : w_k[d]);
  BAR();

  const double p = (double)pos[row];
  if (d < 64u) {{
    float sv, cv;
    fast_sincos_f32(p * (double)inv_freq[d], &sv, &cv);
    const float x1 = s_xn[d];
    const float x2 = s_xn[d + 64u];
    float* dst = is_q
        ? (q_out + ((u64)row * {n_heads}ull + h) * 128ull)
        : (k_out + ((u64)row * {n_kv}ull + (h - {n_heads}u)) * 128ull);
    dst[d]       = x1 * cv - x2 * sv;
    dst[d + 64u] = x2 * cv + x1 * sv;
  }}
}}
"""


def _df_ctx_kv_write_fused_src(max_rows: int, n_kv_local: int, ring_slots: int, eps: float, name: str) -> str:
    """Fused K RMSNorm + NeoX RoPE + V copy + ring KV write from stacked kv [max_rows, 2*n_kv_local*128]."""
    return RDNA3_PRELUDE + _SINCOS_HELPER + rf"""
KERNEL({name}, 128)(
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    i64* __restrict__ tags,
    const float* __restrict__ kv,
    const float* __restrict__ w_k,
    const i32* __restrict__ positions,
    const float* __restrict__ inv_freq,
    const i32* __restrict__ params) {{
  const i32 n_valid = params[0];
  const i32 epoch = params[1];
  const u32 row = wg_id();
  const u32 kvh = wg_id_y();
  if ((i32)row >= n_valid || row >= {max_rows}u || kvh >= {n_kv_local}u) return;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  __attribute__((shared)) float s_w[4];
  __attribute__((shared)) float s_k[128];

  const u64 k_src = ((u64)row * {2 * n_kv_local}ull + kvh) * 128ull + d;
  const u64 v_src = k_src + {n_kv_local * 128}ull;
  const i32 p = positions[row];
  const u32 slot = (u32)(p % {ring_slots});
  const u64 dst = ((u64)kvh * {ring_slots}ull + slot) * 128ull + d;

  v_ring[dst] = kv[v_src];

  const float xv = kv[k_src];
  float ss = wave_sum(xv * xv);
  if (lane == 0u) s_w[wave] = ss;
  BAR();
  if (d == 0u) {{
    const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_w[0] = fast_rsqrtf(tot * (1.0f / 128.0f) + {eps:.9e}f);
  }}
  BAR();
  s_k[d] = xv * s_w[0] * w_k[d];
  BAR();

  if (d < 64u) {{
    float sv, cv;
    fast_sincos_f32((double)p * (double)inv_freq[d], &sv, &cv);
    const float x1 = s_k[d];
    const float x2 = s_k[d + 64u];
    const u64 k_dst_base = ((u64)kvh * {ring_slots}ull + slot) * 128ull;
    k_ring[k_dst_base + d]       = x1 * cv - x2 * sv;
    k_ring[k_dst_base + d + 64u] = x2 * cv + x1 * sv;
  }}
  if (kvh == 0u && d == 0u) {{
    tags[slot] = (((i64)epoch) << 32) | (i64)p;
  }}
}}
"""


def _df_lm_head_q8_indexed_fast_src(v_local: int, K: int, T: int, name: str) -> str:
    """High-BW indexed Q8_0 LM head with LDS-staged Q8_1 activations & sub16 coalescing."""
    assert K % 32 == 0 and v_local >= 1 and 1 <= T <= 16
    nb = K // 32
    row_bytes = nb * 34
    x_row_bytes = nb * 36
    sub = 16 if (nb % 16 == 0 and nb >= 16) else 32
    sub_sum = "sub16_sum" if sub == 16 else "wave_sum"
    rows_per_pass = 256 // sub
    passes = 8
    use_lds = (T * nb * 36) <= 49152

    if use_lds:
        lds_decl = f"""
  __attribute__((shared)) float s_dx[{T * nb}];
  __attribute__((shared)) u32   s_xq[{T * nb * 8}];
  for (u32 idx = th; idx < {T * nb}u; idx += 256u) {{
    s_dx[idx] = f16_to_f32(ld_u32(xq + (u64)idx * 36ull) & 0xffffu);
  }}
  for (u32 w = th; w < {T * nb * 8}u; w += 256u) {{
    const u32 blk = w >> 3;
    const u32 j = w & 7u;
    s_xq[w] = ld_u32(xq + (u64)blk * 36ull + 4ull + (u64)j * 4ull);
  }}
  BAR();"""
        x_load = rf"""
      const u32 xb = tk * {nb}u + b;
      const float dx = s_dx[xb];
      const u32 xo = xb * 8u;
      const u32x4 xA = {{s_xq[xo + 0u], s_xq[xo + 1u], s_xq[xo + 2u], s_xq[xo + 3u]}};
      const u32x4 xB = {{s_xq[xo + 4u], s_xq[xo + 5u], s_xq[xo + 6u], s_xq[xo + 7u]}};"""
    else:
        lds_decl = ""
        x_load = rf"""
      const u8* xp = xq + ((u64)tk * {nb}ull + b) * 36ull;
      const float dx = f16_to_f32(ld_u32(xp) & 0xffffu);
      const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);"""

    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ logits,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq,
    const i32* __restrict__ vocab_ids) {{
  const u32 th = tid();
  const u32 sub_gid = th / {sub}u;
  const u32 sub_lane = th & {sub - 1}u;
  {lds_decl}

  const u32 base_pidx = wg_id() * {rows_per_pass * passes}u;
  #pragma clang loop unroll(disable)
  for (u32 pass = 0u; pass < {passes}u; pass++) {{
    const u32 pidx = base_pidx + pass * {rows_per_pass}u + sub_gid;
    const bool in_bounds = (pidx < {v_local}u);
    const i32 row_id = in_bounds ? vocab_ids[pidx] : -1;
    const bool valid = (row_id >= 0);
    float acc[{T}];
    #pragma unroll
    for (int tk = 0; tk < {T}; tk++) acc[tk] = 0.0f;
    if (valid) {{
      const u8* row_ptr = W_lm + (u64)(u32)row_id * {row_bytes}ull;
      #pragma clang loop unroll(disable)
      for (u32 b = sub_lane; b < {nb}u; b += {sub}u) {{
        const u8* bp = row_ptr + (u64)b * 34ull;
        const float dw = f16_to_f32(gd_ld_u16_g(bp));
        const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
        #pragma unroll
        for (u32 tk = 0u; tk < {T}u; tk++) {{
          {x_load}
          acc[tk] = __builtin_fmaf(dw * dx, (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB)), acc[tk]);
        }}
      }}
    }}
    #pragma unroll
    for (int tk = 0; tk < {T}; tk++) {{
      const float s = {sub_sum}(acc[tk]);
      if (in_bounds && sub_lane == 0u) logits[(u64)tk * {v_local}ull + pidx] = valid ? s : -1e38f;
    }}
  }}
}}
"""


def _df_topk16_stage1_src(rows: int, v_local: int, n_chunks: int, name: str) -> str:
    """Register-resident split-chunk exact top-16 over [rows, v_local] logits -> [rows, n_chunks, 16]."""
    chunk_sz = max(1, (v_local + n_chunks - 1) // n_chunks)
    elems_per_th = max(1, (chunk_sz + 255) // 256)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ cand_v,
    i32* __restrict__ cand_g,
    const float* __restrict__ logits,
    const i32* __restrict__ global_ids) {{
  const u32 ch = wg_id();
  const u32 r = wg_id_y();
  if (ch >= {n_chunks}u || r >= {rows}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw_v[8];
  __attribute__((shared)) i32   sw_g[8];
  __attribute__((shared)) u32   sw_who[8];
  __attribute__((shared)) u32   s_win_th;

  const u32 c0 = ch * {chunk_sz}u;
  u32 c1 = c0 + {chunk_sz}u;
  if (c1 > {v_local}u) c1 = {v_local}u;
  const float* lrow = logits + (u64)r * {v_local}ull;

  float lv[{elems_per_th}];
  i32   lg[{elems_per_th}];
  #pragma unroll
  for (u32 m = 0u; m < {elems_per_th}u; m++) {{
    const u32 idx = c0 + th + m * 256u;
    if (idx < c1) {{
      lv[m] = lrow[idx];
      lg[m] = global_ids[idx];
    }} else {{
      lv[m] = -3.4e38f;
      lg[m] = -1;
    }}
  }}

  const u64 out_base = ((u64)r * {n_chunks}ull + ch) * 16ull;
  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < 16u; k++) {{
    float bv = -3.4e38f;
    i32 bg = -1;
    u32 b_m = 0u;
    #pragma unroll
    for (u32 m = 0u; m < {elems_per_th}u; m++) {{
      if (lg[m] >= 0 && (lv[m] > bv || (lv[m] == bv && (bg < 0 || lg[m] < bg)))) {{
        bv = lv[m]; bg = lg[m]; b_m = m;
      }}
    }}
    u32 b_th = th;
    {{
      float ov; i32 og; u32 oth;
      ov = shfl_xor_c_f32<16u>(bv); og = shfl_xor_c_i32<16u>(bg); oth = shfl_xor_c_u32<16u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<8u>(bv);  og = shfl_xor_c_i32<8u>(bg);  oth = shfl_xor_c_u32<8u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<4u>(bv);  og = shfl_xor_c_i32<4u>(bg);  oth = shfl_xor_c_u32<4u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<2u>(bv);  og = shfl_xor_c_i32<2u>(bg);  oth = shfl_xor_c_u32<2u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<1u>(bv);  og = shfl_xor_c_i32<1u>(bg);  oth = shfl_xor_c_u32<1u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
    }}
    if (lane == 0u) {{ sw_v[wave] = bv; sw_g[wave] = bg; sw_who[wave] = b_th; }}
    BAR();
    if (th == 0u) {{
      float gv = sw_v[0]; i32 gg = sw_g[0]; u32 gwho = sw_who[0];
      for (u32 w = 1u; w < 8u; w++) {{
        if (sw_g[w] >= 0 && (sw_v[w] > gv || (sw_v[w] == gv && (gg < 0 || sw_g[w] < gg)))) {{
          gv = sw_v[w]; gg = sw_g[w]; gwho = sw_who[w];
        }}
      }}
      s_win_th = gwho;
      cand_v[out_base + k] = gv;
      cand_g[out_base + k] = gg;
    }}
    BAR();
    if (th == s_win_th && s_win_th < 256u) {{
      lg[b_m] = -1;
      lv[b_m] = -3.4e38f;
    }}
  }}
}}
"""


def _df_topk16_gtt_merge_src(rows: int, n_chunks: int, call_id: int, tp_size: int, name: str) -> str:
    """Reduce chunk candidates -> exact rank top-16 -> symmetric GTT merge across TP=2 ranks."""
    tot = n_chunks * 16
    elems_per_th = max(1, (tot + 255) // 256)
    gtt_sig = (
        ",\n    const u64* __restrict__ mbox_vas,\n    const u32* __restrict__ tag_buf"
        if tp_size == 2 else ""
    )
    if tp_size == 2:
        final_block = rf"""
  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  u32* my_data = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  const u32* peer_data = (const u32*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
  u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
  const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
  u32* err_ptr = (u32*)mbox_vas[4];
  const u32 rank = (u32)mbox_vas[7];

  if (th < 16u) {{
    st_u32_volatile(my_data + (u64)r * 32ull + th * 2u,      __builtin_bit_cast(u32, s_my_v[th]));
    st_u32_volatile(my_data + (u64)r * 32ull + th * 2u + 1u, (u32)s_my_g[th]);
  }}
  gd_gtt_signal_block(my_flag, r, tag);
  gd_gtt_wait_block(peer_flag, r, tag, err_ptr);

  if (rank == 0u && wave == 0u) {{
    float mv;
    i32 mg;
    if (lane < 16u) {{
      mv = s_my_v[lane];
      mg = s_my_g[lane];
    }} else {{
      const u32 j = lane - 16u;
      mv = __builtin_bit_cast(float, ld_u32_volatile(peer_data + (u64)r * 32ull + j * 2u));
      mg = (i32)ld_u32_volatile(peer_data + (u64)r * 32ull + j * 2u + 1u);
    }}
    #pragma clang loop unroll(disable)
    for (u32 k = 0u; k < 16u; k++) {{
      float bv = mv; i32 bg = mg; u32 bl = lane;
      {{
        float ov; i32 og; u32 ol;
        ov = shfl_xor_c_f32<16u>(bv); og = shfl_xor_c_i32<16u>(bg); ol = shfl_xor_c_u32<16u>(bl);
        if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && ol != bl && og < bg))) {{ bv = ov; bg = og; bl = ol; }}
        ov = shfl_xor_c_f32<8u>(bv);  og = shfl_xor_c_i32<8u>(bg);  ol = shfl_xor_c_u32<8u>(bl);
        if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && ol != bl && og < bg))) {{ bv = ov; bg = og; bl = ol; }}
        ov = shfl_xor_c_f32<4u>(bv);  og = shfl_xor_c_i32<4u>(bg);  ol = shfl_xor_c_u32<4u>(bl);
        if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && ol != bl && og < bg))) {{ bv = ov; bg = og; bl = ol; }}
        ov = shfl_xor_c_f32<2u>(bv);  og = shfl_xor_c_i32<2u>(bg);  ol = shfl_xor_c_u32<2u>(bl);
        if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && ol != bl && og < bg))) {{ bv = ov; bg = og; bl = ol; }}
        ov = shfl_xor_c_f32<1u>(bv);  og = shfl_xor_c_i32<1u>(bg);  ol = shfl_xor_c_u32<1u>(bl);
        if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && ol != bl && og < bg))) {{ bv = ov; bg = og; bl = ol; }}
      }}
      if (lane == 0u) {{
        out_v[(u64)r * 16ull + k] = bv;
        out_i[(u64)r * 16ull + k] = bg;
      }}
      if (lane == bl) {{
        mv = -3.4e38f;
        mg = -1;
      }}
    }}
  }}"""
    else:
        final_block = r"""
  if (th < 16u) {
    out_v[(u64)r * 16ull + th] = s_my_v[th];
    out_i[(u64)r * 16ull + th] = s_my_g[th];
  }"""

    return RDNA3_PRELUDE + _GTT_DEVICE_INLINE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out_v,
    i32* __restrict__ out_i,
    const float* __restrict__ cand_v,
    const i32* __restrict__ cand_g{gtt_sig}) {{
  const u32 r = wg_id();
  if (r >= {rows}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw_v[8];
  __attribute__((shared)) i32   sw_g[8];
  __attribute__((shared)) u32   sw_who[8];
  __attribute__((shared)) float s_my_v[16];
  __attribute__((shared)) i32   s_my_g[16];
  __attribute__((shared)) u32   s_win_th;

  const u64 base = (u64)r * {tot}ull;
  float lv[{elems_per_th}];
  i32   lg[{elems_per_th}];
  #pragma unroll
  for (u32 m = 0u; m < {elems_per_th}u; m++) {{
    const u32 idx = th + m * 256u;
    if (idx < {tot}u) {{
      lv[m] = cand_v[base + idx];
      lg[m] = cand_g[base + idx];
    }} else {{
      lv[m] = -3.4e38f;
      lg[m] = -1;
    }}
  }}

  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < 16u; k++) {{
    float bv = -3.4e38f; i32 bg = -1; u32 b_m = 0u;
    #pragma unroll
    for (u32 m = 0u; m < {elems_per_th}u; m++) {{
      if (lg[m] >= 0 && (lv[m] > bv || (lv[m] == bv && (bg < 0 || lg[m] < bg)))) {{
        bv = lv[m]; bg = lg[m]; b_m = m;
      }}
    }}
    u32 b_th = th;
    {{
      float ov; i32 og; u32 oth;
      ov = shfl_xor_c_f32<16u>(bv); og = shfl_xor_c_i32<16u>(bg); oth = shfl_xor_c_u32<16u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<8u>(bv);  og = shfl_xor_c_i32<8u>(bg);  oth = shfl_xor_c_u32<8u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<4u>(bv);  og = shfl_xor_c_i32<4u>(bg);  oth = shfl_xor_c_u32<4u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<2u>(bv);  og = shfl_xor_c_i32<2u>(bg);  oth = shfl_xor_c_u32<2u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
      ov = shfl_xor_c_f32<1u>(bv);  og = shfl_xor_c_i32<1u>(bg);  oth = shfl_xor_c_u32<1u>(b_th);
      if (og >= 0 && (ov > bv || (ov == bv && (bg < 0 || og < bg)))) {{ bv = ov; bg = og; b_th = oth; }}
    }}
    if (lane == 0u) {{ sw_v[wave] = bv; sw_g[wave] = bg; sw_who[wave] = b_th; }}
    BAR();
    if (th == 0u) {{
      float gv = sw_v[0]; i32 gg = sw_g[0]; u32 gwho = sw_who[0];
      for (u32 w = 1u; w < 8u; w++) {{
        if (sw_g[w] >= 0 && (sw_v[w] > gv || (sw_v[w] == gv && (gg < 0 || sw_g[w] < gg)))) {{
          gv = sw_v[w]; gg = sw_g[w]; gwho = sw_who[w];
        }}
      }}
      s_win_th = gwho;
      s_my_v[k] = gv;
      s_my_g[k] = gg;
    }}
    BAR();
    if (th == s_win_th && s_win_th < 256u) {{
      lg[b_m] = -1;
      lv[b_m] = -3.4e38f;
    }}
  }}
  BAR();
{final_block}
}}
"""


# ===========================================================================
# DFlash2 Kernel Launch Wrappers
# ===========================================================================

def _call_rmsnorm_quant(
    x: Tensor, w: Tensor, rows: int, dim: int, eps: float,
    *, offset_row: int = 0, in_u16: bool = False,
    out_f32: bool = True, out_planar: bool = True, out_q8_1: bool = False,
    active: Optional[Tensor] = None,
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    dev, arch = x.device, get_device_arch(x.device)
    has_act = active is not None
    nb = dim // 32
    kname = f"gd_rnq_r{rows}_d{dim}_o{offset_row}_u{int(in_u16)}_f{int(out_f32)}_p{int(out_planar)}_q{int(out_q8_1)}_a{int(has_act)}"
    src = _rmsnorm_quant_src(
        rows, dim, eps, kname,
        offset_row=offset_row, in_u16=in_u16, out_f32=out_f32, out_planar=out_planar, out_q8_1=out_q8_1, has_active=has_act,
    )
    out_bufs: List[Tensor] = []
    if out_f32:
        out_bufs.append(Tensor.empty(rows * dim, dtype=dtypes.float32, device=dev))
    if out_planar:
        out_bufs.append(Tensor.empty(rows * dim, dtype=dtypes.int8, device=dev))
        out_bufs.append(Tensor.empty(rows * nb, dtype=dtypes.float32, device=dev))
    if out_q8_1:
        out_bufs.append(Tensor.empty(rows * nb * 36, dtype=dtypes.uint8, device=dev))
    in_bufs = [x.reshape(-1), w.reshape(-1)] + ([active.reshape(-1)] if active is not None else [])
    est = Estimates(ops=rows * dim * 5, mem=rows * dim * 10)
    res = out_bufs[0].custom_kernel(*(out_bufs[1:] + in_bufs), fxn=make_program_fxn(kname, src, rows, 256, est, arch=arch))
    idx = 0
    f_t = res[idx].reshape(rows, dim) if out_f32 else None; idx += int(out_f32)
    pq_t = res[idx].reshape(rows, dim) if out_planar else None
    pd_t = res[idx + 1].reshape(rows, nb) if out_planar else None
    idx += 2 * int(out_planar)
    q8_t = res[idx].reshape(rows, nb * 36) if out_q8_1 else None
    return f_t, pq_t, pd_t, q8_t


def _call_quant_planar(x: Tensor, rows: int, K: int, *, active: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    dev, arch = x.device, get_device_arch(x.device)
    nb = K // 32
    has_act = active is not None
    kname = f"gd_qp_r{rows}_k{K}_a{int(has_act)}"
    xq = Tensor.empty(rows * K, dtype=dtypes.int8, device=dev)
    xd = Tensor.empty(rows * nb, dtype=dtypes.float32, device=dev)
    args = [xd, x.reshape(-1)] + ([active.reshape(-1)] if active is not None else [])
    outs = xq.custom_kernel(
        *args,
        fxn=make_program_fxn(kname, _quant_act_planar_src(rows, K, kname, has_active=has_act), (rows * nb + 3) // 4, 128, Estimates(ops=rows * K * 3, mem=rows * K * 5), arch=arch),
    )
    return outs[0].reshape(rows, K), outs[1].reshape(rows, nb)


def _call_swiglu_quant_split(gu: Tensor, rows: int, inter_local: int) -> Tuple[Tensor, Tensor]:
    dev, arch = gu.device, get_device_arch(gu.device)
    nb = inter_local // 32
    kname = f"df_swiglu_qs_r{rows}_i{inter_local}"
    xq = Tensor.empty(rows * inter_local, dtype=dtypes.int8, device=dev)
    xd = Tensor.empty(rows * nb, dtype=dtypes.float32, device=dev)
    outs = xq.custom_kernel(
        xd, gu.reshape(-1),
        fxn=make_program_fxn(kname, _swiglu_quant_split_src(rows, inter_local, kname), (rows * nb + 3) // 4, 128, Estimates(ops=rows * inter_local * 5, mem=rows * inter_local * 9), arch=arch),
    )
    return outs[0].reshape(rows, inter_local), outs[1].reshape(rows, nb)


def _call_df_dyn_conv_prep_quant(x: Tensor, dyn: Tensor, base: Tensor, rows: int, hidden: int, group: int) -> Tuple[Tensor, Tensor]:
    dev, arch = x.device, get_device_arch(x.device)
    nb = hidden // 32
    kname = f"df_dcpq_r{rows}_h{hidden}_g{group}"
    xq = Tensor.empty(rows * hidden, dtype=dtypes.int8, device=dev)
    xd = Tensor.empty(rows * nb, dtype=dtypes.float32, device=dev)
    outs = xq.custom_kernel(
        xd, x.reshape(-1), dyn.reshape(-1), base.reshape(-1),
        fxn=make_program_fxn(kname, _df_dyn_conv_prep_quant_src(hidden, group, rows, kname), rows * (nb // 4), 128, Estimates(ops=rows * hidden * 8, mem=rows * hidden * 8), arch=arch),
    )
    return outs[0].reshape(rows, hidden), outs[1].reshape(rows, nb)


def _call_df_dyn_conv_fin_rmsnorm_quant(
    x: Tensor, dyn: Tensor, base: Tensor, resid: Tensor, w_ln: Tensor,
    total_rows: int, hidden: int, group: int, eps: float,
    *, offset_row: int = 0, out_rows: Optional[int] = None,
    want_h: bool = True, want_xn: bool = True, want_planar: bool = True, want_q8_1: bool = False,
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    dev, arch = x.device, get_device_arch(x.device)
    n_out_r = total_rows if out_rows is None else out_rows
    nb = hidden // 32
    kname = f"df_dcfrq_r{total_rows}_o{offset_row}_n{n_out_r}_h{hidden}_wh{int(want_h)}_wx{int(want_xn)}_wp{int(want_planar)}_wq{int(want_q8_1)}"
    src = _df_dyn_conv_fin_rmsnorm_quant_src(
        hidden, group, total_rows, eps, kname,
        offset_row=offset_row, out_rows=n_out_r,
        want_h=want_h, want_xn=want_xn, want_planar=want_planar, want_q8_1=want_q8_1,
    )
    ob: List[Tensor] = []
    if want_h:
        ob.append(Tensor.empty(total_rows * hidden, dtype=dtypes.float32, device=dev))
    if want_xn:
        ob.append(Tensor.empty(n_out_r * hidden, dtype=dtypes.float32, device=dev))
    if want_planar:
        ob.append(Tensor.empty(n_out_r * hidden, dtype=dtypes.int8, device=dev))
        ob.append(Tensor.empty(n_out_r * nb, dtype=dtypes.float32, device=dev))
    if want_q8_1:
        ob.append(Tensor.empty(n_out_r * nb * 36, dtype=dtypes.uint8, device=dev))
    in_b = [x.reshape(-1), dyn.reshape(-1), base.reshape(-1), resid.reshape(-1), w_ln.reshape(-1)]
    res = ob[0].custom_kernel(*(ob[1:] + in_b), fxn=make_program_fxn(kname, src, n_out_r, 256, Estimates(ops=n_out_r * hidden * 10, mem=n_out_r * hidden * 16), arch=arch))
    idx = 0
    h_t = res[idx].reshape(total_rows, hidden) if want_h else None; idx += int(want_h)
    xn_t = res[idx].reshape(n_out_r, hidden) if want_xn else None; idx += int(want_xn)
    pq_t = res[idx].reshape(n_out_r, hidden) if want_planar else None
    pd_t = res[idx + 1].reshape(n_out_r, nb) if want_planar else None
    idx += 2 * int(want_planar)
    q8_t = res[idx].reshape(n_out_r, nb * 36) if want_q8_1 else None
    return h_t, xn_t, pq_t, pd_t, q8_t


def _call_df_qkv_split_norm_rope(
    qkv: Tensor, w_q: Tensor, w_k: Tensor, pos: Tensor, inv_freq: Tensor,
    rows: int, n_heads: int, n_kv: int, eps: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    dev, arch = qkv.device, get_device_arch(qkv.device)
    kname = f"df_qkv_snr_r{rows}_h{n_heads}_kv{n_kv}"
    src = _df_qkv_split_norm_rope_src(rows, n_heads, n_kv, 128, eps, kname)
    q_o = Tensor.empty(rows * n_heads * 128, dtype=dtypes.float32, device=dev)
    k_o = Tensor.empty(rows * n_kv * 128, dtype=dtypes.float32, device=dev)
    v_o = Tensor.empty(rows * n_kv * 128, dtype=dtypes.float32, device=dev)
    outs = q_o.custom_kernel(
        k_o, v_o, qkv.reshape(-1), w_q.reshape(-1), w_k.reshape(-1), pos.reshape(-1), inv_freq.reshape(-1),
        fxn=make_program_fxn(kname, src, rows * (n_heads + 2 * n_kv), 128, Estimates(ops=rows * (n_heads + 2 * n_kv) * 1024, mem=rows * (n_heads + 2 * n_kv) * 1024), arch=arch),
    )
    return outs[0].reshape(rows, n_heads, 128), outs[1].reshape(rows, n_kv, 128), outs[2].reshape(rows, n_kv, 128)


def _call_df_ctx_kv_write_fused(
    k_ring: Tensor, v_ring: Tensor, tags: Tensor,
    kv: Tensor, w_k: Tensor, positions: Tensor, inv_freq: Tensor, params: Tensor,
    max_rows: int, n_kv_local: int, ring_slots: int, eps: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    dev, arch = kv.device, get_device_arch(kv.device)
    kname = f"df_ctx_kvw_r{max_rows}_kv{n_kv_local}_s{ring_slots}"
    src = _df_ctx_kv_write_fused_src(max_rows, n_kv_local, ring_slots, eps, kname)
    outs = k_ring.reshape(-1).custom_kernel(
        v_ring.reshape(-1), tags.reshape(-1),
        kv.reshape(-1), w_k.reshape(-1), positions.reshape(-1), inv_freq.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, (max_rows, n_kv_local), 128, Estimates(ops=max_rows * n_kv_local * 1024, mem=max_rows * n_kv_local * 1024), arch=arch),
    )
    return outs[0].reshape(k_ring.shape), outs[1].reshape(v_ring.shape), outs[2].reshape(tags.shape)


def _call_df_lm_head_and_topk16(
    w_lm: Tensor, xq_q8: Tensor, global_ids_map: Tensor, global_vocab_ids: Tensor,
    rows: int, v_local: int, K: int,
) -> Tuple[Tensor, Tensor, int]:
    dev, arch = xq_q8.device, get_device_arch(xq_q8.device)
    nb = K // 32
    sub = 16 if (nb % 16 == 0 and nb >= 16) else 32
    rpw = (256 // sub) * 8
    n_wg_lm = (v_local + rpw - 1) // rpw
    kn_lm = f"df_lm_idx_r{rows}_v{v_local}_k{K}"
    logits = Tensor.empty(rows * v_local, dtype=dtypes.float32, device=dev).custom_kernel(
        w_lm.reshape(-1), xq_q8.reshape(-1), global_ids_map.reshape(-1),
        fxn=make_program_fxn(kn_lm, _df_lm_head_q8_indexed_fast_src(v_local, K, rows, kn_lm), n_wg_lm, 256, Estimates(ops=2 * rows * v_local * K, mem=v_local * nb * 34), arch=arch),
    )[0]
    n_chunks = 64 if v_local >= 1024 else 1
    kn_s1 = f"df_tk16_s1_r{rows}_v{v_local}_c{n_chunks}"
    cv = Tensor.empty(rows * n_chunks * 16, dtype=dtypes.float32, device=dev)
    cg = Tensor.empty(rows * n_chunks * 16, dtype=dtypes.int32, device=dev)
    s1 = cv.custom_kernel(
        cg, logits.reshape(-1), global_vocab_ids.reshape(-1),
        fxn=make_program_fxn(kn_s1, _df_topk16_stage1_src(rows, v_local, n_chunks, kn_s1), (n_chunks, rows), 256, Estimates(ops=rows * v_local * 16, mem=rows * v_local * 4), arch=arch),
    )
    return s1[0], s1[1], n_chunks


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


# ===========================================================================
# 1. GPUShardedDFlash2Drafter (TP=2 on AMD:0 & AMD:1, ~0.17 GiB VRAM/card)
# ===========================================================================

@dataclass
class _GPUDFlash2SeqSlot:
    slot_idx: int
    k_rings: List[List[Tensor]]
    v_rings: List[List[Tensor]]
    tags: List[Tensor]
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

        half = self.df_cfg.head_dim // 2
        inv_f = (1.0 / (self.df_cfg.rope_theta ** (np.arange(0, half, dtype=np.float64) * 2.0 / self.df_cfg.head_dim))).astype(np.float32)
        self._inv_freq: List[Tensor] = [_upload_f32(dev, inv_f) for dev in self.devices]

        q_rows = self.n_heads_local * self.df_cfg.head_dim
        kv_rows = self.n_kv_local * self.df_cfg.head_dim
        self._const_params: List[Dict[str, Tensor]] = []
        for r, dev in enumerate(self.devices):
            H = self.df_cfg.hidden
            self._const_params.append({
                "d_conv640_t8": _upload_i32(dev, np.array([4 * self.df_cfg.conv_groups, 8], dtype=np.int32)),
                "d_qkv_t8": _upload_i32(dev, np.array([q_rows + 2 * kv_rows, 8], dtype=np.int32)),
                "d_kv_ctx_t8": _upload_i32(dev, np.array([2 * kv_rows, 8], dtype=np.int32)),
                "d_o_t8": _upload_i32(dev, np.array([H, 8], dtype=np.int32)),
                "d_gu_t8": _upload_i32(dev, np.array([2 * self.inter_local, 8], dtype=np.int32)),
                "d_fc_t8": _upload_i32(dev, np.array([H, 8], dtype=np.int32)),
                "d_sel_t7": _upload_i32(dev, np.array([self.df_cfg.rank, self.df_cfg.n_drafts], dtype=np.int32)),
            })

        self._vram_weight_bytes_per_card = 0
        self._codebooks_host_pinned = False
        self._pinned_bufs: List[Buffer] = []
        self._weights: List[Dict[str, Any]] = [{} for _ in range(self.tp_size)]
        self._load_weights(pack_path)

        self._seq_slots: Dict[int, _GPUDFlash2SeqSlot] = {}
        self._free_slots: List[_GPUDFlash2SeqSlot] = []
        self._next_slot_idx: int = 0
        self._jit_propose: Dict[int, Any] = {}
        self._jit_ctx8: Dict[int, Any] = {}
        self._prop_io: Dict[int, Dict[str, Any]] = {}
        self._ctx_io: Dict[int, Dict[str, Any]] = {}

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

    def _upload_q4_stacked(self, dev: str, matrices: Sequence[Tuple[np.ndarray, int, int]]) -> Tuple[Tensor, Tensor, int]:
        qs_parts: List[np.ndarray] = []
        wd_parts: List[np.ndarray] = []
        nbytes = 0
        for raw, rows, cols in matrices:
            qs, wd = tile_q4_0_planar(raw, rows, cols)
            qs_parts.append(qs)
            wd_parts.append(wd)
            nbytes += int(qs.nbytes + wd.nbytes)
        cat_qs = np.ascontiguousarray(np.concatenate(qs_parts, axis=0))
        cat_wd = np.ascontiguousarray(np.concatenate(wd_parts, axis=0))
        return _upload_u8(dev, cat_qs), _upload_u16(dev, cat_wd), nbytes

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

        q_rows = self.n_heads_local * cfg.head_dim
        kv_rows = self.n_kv_local * cfg.head_dim
        o_blk = (q_rows // 32) * 18
        d_blk = (self.inter_local // 32) * 18
        conv_rows = 4 * cfg.conv_groups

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

            for r, dev in enumerate(self.devices):
                lw: Dict[str, Any] = {}
                # Fuse Q+K+V and Gate+Up into stacked Q4 matrices with 0 extra VRAM
                lw["qkv_proj"] = self._upload_q4_stacked(
                    dev,
                    [
                        (q_raw[r * q_rows : (r + 1) * q_rows], q_rows, H),
                        (k_raw[r * kv_rows : (r + 1) * kv_rows], kv_rows, H),
                        (v_raw[r * kv_rows : (r + 1) * kv_rows], kv_rows, H),
                    ],
                )[:2]
                lw["o_proj"] = self._upload_q4_planar(dev, np.ascontiguousarray(o_raw[:, r * o_blk : (r + 1) * o_blk]), H, q_rows)[:2]
                lw["gu_proj"] = self._upload_q4_stacked(
                    dev,
                    [
                        (g_raw[r * self.inter_local : (r + 1) * self.inter_local], self.inter_local, H),
                        (u_raw[r * self.inter_local : (r + 1) * self.inter_local], self.inter_local, H),
                    ],
                )[:2]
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
        """Update committed ring KV for 1..8 tap rows using ONE streamlined @TinyJit graph."""
        n_valid = int(taps_f32.shape[0])
        assert 1 <= n_valid <= 8
        H = self.df_cfg.hidden
        q_rows = self.n_heads_local * self.df_cfg.head_dim
        kv_rows = self.n_kv_local * self.df_cfg.head_dim
        flat = taps_f32.reshape(n_valid, -1)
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
                _, hq, hd, _ = _call_rmsnorm_quant(fcy, w["hidden_norm"], 8, H, self.df_cfg.eps, out_f32=False, out_planar=True)
                assert hq is not None and hd is not None
                tag_cur = slot.tags[r]
                for l in range(self.df_cfg.layers):
                    lw = w["layers"][l]
                    kv = dflash2_q4_gemv_t8(
                        lw["qkv_proj"][0], lw["qkv_proj"][1], hq, hd, cp["d_kv_ctx_t8"],
                        n_out=2 * kv_rows, n_in=H, ncols=8, row_offset=q_rows,
                    )
                    kr, vr, tag_cur = _call_df_ctx_kv_write_fused(
                        slot.k_rings[r][l], slot.v_rings[r][l], tag_cur,
                        kv, lw["k_norm"], p_in[r], self._inv_freq[r], pr_in[r],
                        8, self.n_kv_local, self.ring_slots, self.df_cfg.eps,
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
                for x in hp_t:
                    x.view.fill(0.0)
                self._ctx_io[slot.slot_idx] = {"t": hp_t, "p": hp_p, "pr": hp_pr, "_all": hp_t + hp_p + hp_pr}
                @TinyJit
                def _ctx_jit():
                    return _body_tensors([x.tensor for x in hp_t], [x.tensor for x in hp_p], [x.tensor for x in hp_pr])
                self._jit_ctx8[slot.slot_idx] = _ctx_jit
            cio = self._ctx_io[slot.slot_idx]
            for r in range(self.tp_size):
                np.copyto(cio["t"][r].view[:n_valid], flat[:, r * self.fc_in_local : (r + 1) * self.fc_in_local])
                cio["p"][r].write(pos_np)
                cio["pr"][r].write(prm_np)
            self._jit_ctx8[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
        else:
            pad = np.zeros((8, flat.shape[1]), dtype=np.float32)
            pad[:n_valid] = flat
            t_devs = [Tensor(np.ascontiguousarray(pad[:, r * self.fc_in_local : (r + 1) * self.fc_in_local]), dtype=dtypes.float32, device=dev) for r, dev in enumerate(self.devices)]
            p_devs = [Tensor(pos_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            pr_devs = [Tensor(prm_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(t_devs + p_devs + pr_devs))
            _body_tensors(t_devs, p_devs, pr_devs)

    def _update_context_gpu(self, slot: _GPUDFlash2SeqSlot, taps: np.ndarray, start_pos: int) -> None:
        t0 = time.perf_counter()
        arr = np.asarray(taps, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, None, :]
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
        anchor_pos = slot.next_ctx_pos if (slot.next_ctx_pos > 0 or pos <= 1) else max(0, int(pos) - 1)
        H = self.df_cfg.hidden
        B = self.df_cfg.block
        nd = self.df_cfg.n_drafts
        dev0 = self.devices[0]
        q_rows = self.n_heads_local * 128
        kv_rows = self.n_kv_local * 128

        blk_toks_np = np.full((B,), self.df_cfg.mask_token, dtype=np.int32)
        blk_toks_np[0] = int(anchor_token)
        blk_pos_np = np.arange(anchor_pos, anchor_pos + B, dtype=np.int32)
        attn_prm_np = np.array([anchor_pos, slot.epoch], dtype=np.int32)

        def _propose_body_tensors(
            tks: List[Tensor],
            pss: List[Tensor],
            aps: List[Tensor],
            out_ot: Optional[_HostPinnedArray] = None,
            out_op: Optional[_HostPinnedArray] = None,
        ):
            layer_o: List[List[Tensor]] = [[], []]
            layer_q8: List[List[Tensor]] = [[], []]
            emb_h: List[Tensor] = []
            h_cur: List[Tensor] = []
            xn_cur: List[Tensor] = []
            xq_cur: List[Tensor] = []
            xd_cur: List[Tensor] = []
            tag_bufs: List[Tensor] = []
            mbox_drs: List[Tensor] = []

            for r in range(self.tp_size):
                dev = self.devices[r]
                arch = get_device_arch(dev)
                spec = self.engine.specs[r]
                v_loc_emb = spec.vocab_hi - spec.vocab_lo
                tag_buf = self.gtt_cluster.bump_tag_uop(r)
                tag_bufs.append(tag_buf)
                mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)
                mbox_drs.append(mbox_dr)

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

                xn0, xq0, xd0, _ = _call_rmsnorm_quant(
                    h, self._weights[r]["layers"][0]["in_ln"], B, H, self.df_cfg.eps, out_f32=True, out_planar=True
                )
                assert xn0 is not None and xq0 is not None and xd0 is not None
                xn_cur.append(xn0)
                xq_cur.append(xq0)
                xd_cur.append(xd0)

            fn_q8_ranks: List[Tensor] = []
            fq_r0: Optional[Tensor] = None
            fd_r0: Optional[Tensor] = None

            for l in range(self.df_cfg.layers):
                is_last = (l == self.df_cfg.layers - 1)
                for r in range(self.tp_size):
                    w = self._weights[r]
                    lw = w["layers"][l]
                    cp = self._const_params[r]
                    mbox_dr = mbox_drs[r]
                    h = h_cur[r]
                    xn = xn_cur[r]
                    xq, xd = xq_cur[r], xd_cur[r]

                    dyn_a = dflash2_q4_gemv_t8(
                        lw["attn_conv_proj"][0], lw["attn_conv_proj"][1], xq, xd, cp["d_conv640_t8"],
                        n_out=4 * self.df_cfg.conv_groups, n_in=H, ncols=B,
                    )
                    xcq, xcd = _call_df_dyn_conv_prep_quant(xn, dyn_a, lw["attn_base_prep"], B, H, self.df_cfg.conv_group)
                    qkv = dflash2_q4_gemv_t8(
                        lw["qkv_proj"][0], lw["qkv_proj"][1], xcq, xcd, cp["d_qkv_t8"],
                        n_out=q_rows + 2 * kv_rows, n_in=H, ncols=B,
                    )
                    q_r, k_r, v_r = _call_df_qkv_split_norm_rope(
                        qkv, lw["q_norm"], lw["k_norm"], pss[r], self._inv_freq[r],
                        B, self.n_heads_local, self.n_kv_local, self.df_cfg.eps,
                    )
                    _, aq, ad = dflash2_ring_attn_t8(
                        q_r, slot.k_rings[r][l], slot.v_rings[r][l],
                        k_r, v_r, slot.tags[r], aps[r],
                        n_kv_local=self.n_kv_local, gqa=self.df_cfg.gqa_group, head_dim=128,
                        ring_slots=self.ring_slots, window=self.df_cfg.window, block_rows=B,
                        return_q8_planar=True,
                    )
                    o_part = dflash2_q4_gemv_t8(lw["o_proj"][0], lw["o_proj"][1], aq, ad, cp["d_o_t8"], n_out=H, n_in=q_rows, ncols=B)
                    o_full = gtt_allreduce_bf16(o_part, mbox_dr, tag_bufs[r], B, H, call_id=102 + 2 * l) if self.tp_size == 2 else o_part
                    layer_o[r].append(o_full)

                    h, xn_m, xmq, xmd, _ = _call_df_dyn_conv_fin_rmsnorm_quant(
                        o_full, dyn_a, lw["attn_base_fin"], h, lw["pa_ln"], B, H, self.df_cfg.conv_group, self.df_cfg.eps,
                        want_h=True, want_xn=True, want_planar=True,
                    )
                    assert h is not None and xn_m is not None and xmq is not None and xmd is not None

                    dyn_m = dflash2_q4_gemv_t8(
                        lw["mlp_conv_proj"][0], lw["mlp_conv_proj"][1], xmq, xmd, cp["d_conv640_t8"],
                        n_out=4 * self.df_cfg.conv_groups, n_in=H, ncols=B,
                    )
                    xmc_q, xmc_d = _call_df_dyn_conv_prep_quant(xn_m, dyn_m, lw["mlp_base_prep"], B, H, self.df_cfg.conv_group)
                    gu = dflash2_q4_gemv_t8(
                        lw["gu_proj"][0], lw["gu_proj"][1], xmc_q, xmc_d, cp["d_gu_t8"],
                        n_out=2 * self.inter_local, n_in=H, ncols=B,
                    )
                    gq, gd = _call_swiglu_quant_split(gu, B, self.inter_local)
                    m_part = dflash2_q4_gemv_t8(
                        lw["down_proj"][0], lw["down_proj"][1], gq, gd, cp["d_o_t8"],
                        n_out=H, n_in=self.inter_local, ncols=B,
                    )
                    m_full = gtt_allreduce_bf16(m_part, mbox_dr, tag_bufs[r], B, H, call_id=103 + 2 * l) if self.tp_size == 2 else m_part
                    layer_q8[r].append(m_full)

                    if not is_last:
                        h_nxt, xn_nxt, xq_nxt, xd_nxt, _ = _call_df_dyn_conv_fin_rmsnorm_quant(
                            m_full, dyn_m, lw["mlp_base_fin"], h, w["layers"][l + 1]["in_ln"], B, H, self.df_cfg.conv_group, self.df_cfg.eps,
                            want_h=True, want_xn=True, want_planar=True,
                        )
                        assert h_nxt is not None and xn_nxt is not None and xq_nxt is not None and xd_nxt is not None
                        h_cur[r] = h_nxt
                        xn_cur[r] = xn_nxt
                        xq_cur[r] = xq_nxt
                        xd_cur[r] = xd_nxt
                    else:
                        _, _, pq_f, pd_f, q8_f = _call_df_dyn_conv_fin_rmsnorm_quant(
                            m_full, dyn_m, lw["mlp_base_fin"], h, w["norm"], B, H, self.df_cfg.conv_group, self.df_cfg.eps,
                            offset_row=1, out_rows=nd,
                            want_h=False, want_xn=False, want_planar=(r == 0), want_q8_1=True,
                        )
                        assert q8_f is not None
                        fn_q8_ranks.append(q8_f)
                        if r == 0:
                            assert pq_f is not None and pd_f is not None
                            fq_r0, fd_r0 = pq_f, pd_f

            # LM head + split-chunk Top-16 on each rank -> GTT Top-16 merge -> bilinear walk (all on GPU!)
            cands_v: List[Tensor] = []
            cands_g: List[Tensor] = []
            n_chunks_list: List[int] = []
            for r in range(self.tp_size):
                cv, cg, n_ch = _call_df_lm_head_and_topk16(
                    self.engine._w_raw(r, "output.weight"),
                    fn_q8_ranks[r],
                    self.local_row_ids[r],
                    self.global_vocab_ids[r],
                    nd,
                    self.v_local_counts[r],
                    H,
                )
                cands_v.append(cv)
                cands_g.append(cg)
                n_chunks_list.append(n_ch)

            assert fq_r0 is not None and fd_r0 is not None
            hp_r0 = dflash2_q4_gemv_t8(
                self._weights[0]["sel_proj"][0], self._weights[0]["sel_proj"][1],
                fq_r0, fd_r0, self._const_params[0]["d_sel_t7"],
                n_out=self.df_cfg.rank, n_in=H, ncols=nd,
            )

            assert all(c == n_chunks_list[0] for c in n_chunks_list), f"Mismatched n_chunks: {n_chunks_list}"
            n_ch = n_chunks_list[0]
            merge_kn = f"df_tk16_merge_r{nd}_c{n_ch}_tp{self.tp_size}"
            merge_src = _df_topk16_gtt_merge_src(nd, n_ch, call_id=112, tp_size=self.tp_size, name=merge_kn)
            merged_v_ranks: List[Tensor] = []
            merged_i_ranks: List[Tensor] = []
            for r in range(self.tp_size):
                dev = self.devices[r]
                arch = get_device_arch(dev)
                ov = Tensor.empty(nd * 16, dtype=dtypes.float32, device=dev)
                oi = Tensor.empty(nd * 16, dtype=dtypes.int32, device=dev)
                in_m = [cands_v[r].reshape(-1), cands_g[r].reshape(-1)]
                if self.tp_size == 2:
                    in_m.extend([mbox_drs[r].reshape(-1), tag_bufs[r].reshape(-1)])
                m_outs = ov.custom_kernel(
                    oi, *in_m,
                    fxn=make_program_fxn(merge_kn, merge_src, nd, 256, Estimates(ops=nd * n_ch * 64, mem=nd * n_ch * 128), arch=arch),
                )
                merged_v_ranks.append(m_outs[0].reshape(nd, 16))
                merged_i_ranks.append(m_outs[1].reshape(nd, 16))

            ot_t, op_t = dflash2_bilinear_walk(
                hp_r0, merged_v_ranks[0], merged_i_ranks[0], self._pred_cb, self._succ_cb, tks[0],
                n_drafts=nd, top_k=16, rank=self.df_cfg.rank,
            )

            flat_out: List[Tensor] = list(emb_h)
            for l in range(self.df_cfg.layers):
                for r in range(self.tp_size):
                    flat_out.append(layer_o[r][l])
                for r in range(self.tp_size):
                    flat_out.append(layer_q8[r][l])
            for r in range(self.tp_size):
                flat_out.extend([merged_v_ranks[r], merged_i_ranks[r], tag_bufs[r]])
            flat_out.extend([ot_t, op_t])
            if out_ot is not None and out_op is not None:
                flat_out.append(out_ot.tensor.assign(ot_t.reshape(out_ot.shape)))
                flat_out.append(out_op.tensor.assign(op_t.reshape(out_op.shape)))
            Tensor.realize(*flat_out)
            return ot_t, op_t

        if self.use_jit:
            if slot.slot_idx not in self._jit_propose:
                hp_tk = [_HostPinnedArray(dev, (B,), dtypes.int32, np.int32) for dev in self.devices]
                hp_ps = [_HostPinnedArray(dev, (B,), dtypes.int32, np.int32) for dev in self.devices]
                hp_ap = [_HostPinnedArray(dev, (2,), dtypes.int32, np.int32) for dev in self.devices]
                hp_ot = _HostPinnedArray(dev0, (nd,), dtypes.int32, np.int32)
                hp_op = _HostPinnedArray(dev0, (nd,), dtypes.float32, np.float32)
                self._prop_io[slot.slot_idx] = {"tk": hp_tk, "ps": hp_ps, "ap": hp_ap, "ot": hp_ot, "op": hp_op, "_all": hp_tk + hp_ps + hp_ap + [hp_ot, hp_op]}
                @TinyJit
                def _prop_jit():
                    return _propose_body_tensors([x.tensor for x in hp_tk], [x.tensor for x in hp_ps], [x.tensor for x in hp_ap], hp_ot, hp_op)
                self._jit_propose[slot.slot_idx] = _prop_jit
            pio = self._prop_io[slot.slot_idx]
            for r in range(self.tp_size):
                pio["tk"][r].write(blk_toks_np)
                pio["ps"][r].write(blk_pos_np)
                pio["ap"][r].write(attn_prm_np)
            self._jit_propose[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                rec = self.gtt_cluster.recover_after_error()
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedDFlash2Drafter.propose (recovered={rec})")
            draft_toks = [int(t) for t in pio["ot"].view[: self.max_draft_tokens]]
            draft_probs = [float(p) for p in pio["op"].view[: self.max_draft_tokens]]
        else:
            tok_devs = [Tensor(blk_toks_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            pos_devs = [Tensor(blk_pos_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            ap_devs = [Tensor(attn_prm_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(tok_devs + pos_devs + ap_devs))
            ot_t, op_t = _propose_body_tensors(tok_devs, pos_devs, ap_devs)
            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                rec = self.gtt_cluster.recover_after_error()
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedDFlash2Drafter.propose (recovered={rec})")
            draft_toks = [int(t) for t in ot_t.numpy()[: self.max_draft_tokens]]
            draft_probs = [float(p) for p in op_t.numpy()[: self.max_draft_tokens]]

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
        for io_m in (self._ctx_io, self._prop_io):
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
# MTP Fused, Coalesced & Active-Gated GPU Kernels
# ===========================================================================

def _mtp_add_or_write_hc_norm_src(
    T: int, n_embd: int, hc: int, eps: float, name: str, *, is_add_bc: bool = False, has_active: bool = False
) -> str:
    """Fused (R = h2 + e2 OR hc_write(R, bo, inj)) -> per-stream RMSNorm -> (R_out, xn)."""
    assert n_embd % 256 == 0
    inv_hc = 1.0 / float(hc)
    act_sig, act_chk = _act_parts(has_active)
    if is_add_bc:
        in_sig = "const float* __restrict__ h2,\n    const float* __restrict__ e2"
        val_expr = "h2[idx] + e2[(u64)t * {n_embd}ull + d]".format(n_embd=n_embd)
        inj_load = ""
    else:
        in_sig = "const float* __restrict__ R_in,\n    const float* __restrict__ bo,\n    const float* __restrict__ inj"
        inj_load = f"const float w_inj = 2.0f * fast_sigmoid(inj[(u64)t * {hc}ull + c] * {inv_hc:.9f}f);"
        val_expr = "__builtin_fmaf(w_inj, bo[(u64)t * {n_embd}ull + d], R_in[idx])".format(n_embd=n_embd)

    k_it = n_embd // 256
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ R_out,
    float* __restrict__ xn,
    {in_sig},
    const float* __restrict__ w_norm{act_sig}) {{
{act_chk}  const u32 row = wg_id();
  if (row >= {T * hc}u) return;
  const u32 t = row / {hc}u;
  const u32 c = row - t * {hc}u;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw[8];

  {inj_load}
  float rv[{k_it}];
  float ss = 0.0f;
  #pragma unroll
  for (u32 k = 0u; k < {k_it}u; k++) {{
    const u32 d = th + k * 256u;
    const u64 idx = (u64)row * {n_embd}ull + d;
    const float v = {val_expr};
    rv[k] = v;
    R_out[idx] = v;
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
  const float* wr = w_norm + (u64)c * {n_embd}ull;
  #pragma unroll
  for (u32 k = 0u; k < {k_it}u; k++) {{
    const u32 d = th + k * 256u;
    xn[(u64)row * {n_embd}ull + d] = rv[k] * inv * wr[d];
  }}
}}
"""


def _mtp_hc_bf16_down_fast_src(
    T: int, n_embd: int, hc: int, hc_lr: int, has_inj: bool, name: str, *, has_active: bool = False
) -> str:
    """Coalesced ld_f32x4 + ld_u32x4 HC BF16 down + inject projection."""
    hc_dim = hc * n_embd
    assert hc_dim % 8 == 0
    inv_hc = 1.0 / float(hc)
    n_out_rows = hc_lr + (hc if has_inj else 0)
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ lo,
    float* __restrict__ inj,
    const float* __restrict__ xn,
    const u16* __restrict__ w_down,
    const u16* __restrict__ w_inj{act_sig}) {{
{act_chk}  const u32 out_r = wg_id();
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
  for (u32 i = th * 8u; i < {hc_dim}u; i += 2048u) {{
    const u32x4 wv = ld_u32x4((const u8*)(wrow + i));
    const f32x4 x0 = ld_f32x4(xrow + i);
    const f32x4 x1 = ld_f32x4(xrow + i + 4u);
    acc = __builtin_fmaf(bf16_to_f32(wv.x & 0xffffu), x0.x, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.x >> 16),     x0.y, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.y & 0xffffu), x0.z, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.y >> 16),     x0.w, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.z & 0xffffu), x1.x, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.z >> 16),     x1.y, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.w & 0xffffu), x1.z, acc);
    acc = __builtin_fmaf(bf16_to_f32(wv.w >> 16),     x1.w, acc);
  }}
  acc = wave_sum(acc);
  if (lane == 0u) sw[wave] = acc;
  BAR();
  if (th == 0u) {{
    const float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
    if (is_inj) {{
      inj[(u64)t * {hc}ull + (out_r - {hc_lr}u)] = tot;
    }} else {{
      lo[(u64)t * {hc_lr}ull + out_r] = fast_silu(tot * {inv_hc:.9f}f);
    }}
  }}
}}
"""


def _mtp_hc_bf16_up_mix_fast_src(
    T: int, n_embd: int, hc: int, hc_lr: int, name: str, *,
    want_f32: bool = True, want_q8_1: bool = False, want_planar: bool = False, has_active: bool = False,
) -> str:
    """80*T-WG coalesced k-reduction HC up_mix -> fused (f32 + Q8_1 + planar int8) outputs."""
    assert n_embd % 32 == 0 and hc_lr % 8 == 0
    nb = n_embd // 32
    k_quads = hc_lr // 8
    inv_hc = 1.0 / float(hc)
    act_sig, act_chk = _act_parts(has_active)

    outs: List[str] = []
    if want_f32:
        outs.append("float* __restrict__ mixed")
    if want_q8_1:
        outs.append("u8* __restrict__ out_q8")
    if want_planar:
        outs.append("i8* __restrict__ out_pq")
        outs.append("float* __restrict__ out_pd")
    out_sig = ",\n    ".join(outs)

    f32_wr = "mixed[(u64)t * {n_embd}ull + d_base + lane] = mv;".format(n_embd=n_embd) if want_f32 else ""
    q8_wr = f"q8_1_store_lane(mv, out_q8 + ((u64)t * {nb}ull + blk) * 36ull, lane);" if want_q8_1 else ""
    pq_wr = rf"""{{
      const float amax = wave_max(__builtin_fabsf(mv));
      const float pd = amax * (1.0f / 127.0f);
      const float inv_a = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      out_pq[((u64)t * {nb}ull + blk) * 32ull + lane] = gd_quant_elem(mv, inv_a);
      if (lane == 0u) out_pd[(u64)t * {nb}ull + blk] = pd;
    }}""" if want_planar else ""

    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    {out_sig},
    const float* __restrict__ xn,
    const float* __restrict__ lo,
    const u16* __restrict__ w_up{act_sig}) {{
{act_chk}  const u32 blk = wg_id();
  const u32 t = wg_id_y();
  if (blk >= {nb}u || t >= {T}u) return;
  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  const u32 sub_gid = lane >> 3;
  const u32 sub_lane = lane & 7u;
  __attribute__((shared)) float s_lo[{hc_lr}];
  __attribute__((shared)) float s_mix[32];

  const float* lrow = lo + (u64)t * {hc_lr}ull;
  for (u32 k = th; k < {hc_lr}u; k += 256u) s_lo[k] = lrow[k];
  BAR();

  const u32 d_base = blk * 32u;
  const u32 ch_loc = wave * 4u + sub_gid;
  const u32 d = d_base + ch_loc;
  float sum = 0.0f;
  #pragma unroll
  for (u32 c = 0u; c < {hc}u; c++) {{
    const u32 row = c * {n_embd}u + d;
    const u16* wrow = w_up + (u64)row * {hc_lr}ull;
    float acc = 0.0f;
    for (u32 q = sub_lane; q < {k_quads}u; q += 8u) {{
      const u32 k0 = q * 8u;
      const u32x4 wv = ld_u32x4((const u8*)(wrow + k0));
      acc = __builtin_fmaf(bf16_to_f32(wv.x & 0xffffu), s_lo[k0 + 0u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.x >> 16),     s_lo[k0 + 1u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.y & 0xffffu), s_lo[k0 + 2u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.y >> 16),     s_lo[k0 + 3u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.z & 0xffffu), s_lo[k0 + 4u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.z >> 16),     s_lo[k0 + 5u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.w & 0xffffu), s_lo[k0 + 6u], acc);
      acc = __builtin_fmaf(bf16_to_f32(wv.w >> 16),     s_lo[k0 + 7u], acc);
    }}
    acc = sub8_sum(acc);
    if (sub_lane == 0u) {{
      sum = __builtin_fmaf(xn[(u64)t * {hc * n_embd}ull + row], fast_sigmoid(acc), sum);
    }}
  }}
  if (sub_lane == 0u) s_mix[ch_loc] = sum * {inv_hc:.9f}f;
  BAR();
  if (wave == 0u) {{
    const float mv = s_mix[lane];
    {f32_wr}
    {q8_wr}
    {pq_wr}
  }}
}}
"""


def _mtp_q8_gemv_cfg(N: int, T: int) -> Tuple[int, int]:
    t_chunk = 1 if T == 1 else (4 if T > 8 else T)
    R = 2 if (N >= 512 and N % 2 == 0 and t_chunk <= 4) else 1
    return t_chunk, R


def _mtp_q8_gemv_gated_src(N: int, K: int, T: int, name: str, *, has_active: bool = True, row_offset: int = 0) -> str:
    """High-BW active-gated Q8_0 x Q8_1 GEMV supporting arbitrary T (e.g. T=1, 4, 16, 32)."""
    assert K % 32 == 0 and T >= 1
    nb = K // 32
    row_bytes = nb * 34
    x_row_bytes = nb * 36
    t_chunk, R = _mtp_q8_gemv_cfg(N, T)
    n_tchunks = (T + t_chunk - 1) // t_chunk
    act_sig, act_chk = _act_parts(has_active)
    off_bytes = row_offset * row_bytes
    if T == 1:
        k_body = rf"""
  float acc[{R}];
  #pragma unroll
  for (int r = 0; r < {R}; r++) acc[r] = 0.0f;
  u32 b = lane;
  for (; b + 32u < {nb}u; b += 64u) {{
    const u8* xp0 = xq + (u64)b * 36ull;
    const u8* xp1 = xp0 + 32ull * 36ull;
    const float xs0 = f16_to_f32(ld_u32(xp0) & 0xffffu);
    const u32x4 xA0 = ld_u32x4(xp0 + 4u), xB0 = ld_u32x4(xp0 + 20u);
    const float xs1 = f16_to_f32(ld_u32(xp1) & 0xffffu);
    const u32x4 xA1 = ld_u32x4(xp1 + 4u), xB1 = ld_u32x4(xp1 + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; r++) {{
      const u32 row = row0 + (u32)r;
      const u32 r_safe = (row < {N}u) ? row : row0;
      const u8* bp0 = Wbase + (u64)r_safe * {row_bytes}ull + (u64)b * 34ull;
      const u8* bp1 = bp0 + 32ull * 34ull;
      const float d0 = f16_to_f32(gd_ld_u16_g(bp0));
      const u32x4 qA0 = ld_u32x4(bp0 + 2u), qB0 = ld_u32x4(bp0 + 18u);
      const float d1 = f16_to_f32(gd_ld_u16_g(bp1));
      const u32x4 qA1 = ld_u32x4(bp1 + 2u), qB1 = ld_u32x4(bp1 + 18u);
      acc[r] = __builtin_fmaf(d0 * xs0, (float)(dot16_ss(qA0, xA0) + dot16_ss(qB0, xB0)), acc[r]);
      acc[r] = __builtin_fmaf(d1 * xs1, (float)(dot16_ss(qA1, xA1) + dot16_ss(qB1, xB1)), acc[r]);
    }}
  }}
  if (b < {nb}u) {{
    const u8* xp = xq + (u64)b * 36ull;
    const float xsv = f16_to_f32(ld_u32(xp) & 0xffffu);
    const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
    #pragma unroll
    for (int r = 0; r < {R}; r++) {{
      const u32 row = row0 + (u32)r;
      const u32 r_safe = (row < {N}u) ? row : row0;
      const u8* bp = Wbase + (u64)r_safe * {row_bytes}ull + (u64)b * 34ull;
      const float d0 = f16_to_f32(gd_ld_u16_g(bp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      acc[r] = __builtin_fmaf(d0 * xsv, (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB)), acc[r]);
    }}
  }}
  #pragma unroll
  for (int r = 0; r < {R}; r++) {{
    const u32 row = row0 + (u32)r;
    const float s = wave_sum(acc[r]);
    if (lane == 0u && row < {N}u) y[row] = s;
  }}"""
    else:
        k_body = rf"""
  #pragma clang loop unroll(disable)
  for (u32 tc = 0u; tc < {n_tchunks}u; tc++) {{
    const u32 t0 = tc * {t_chunk}u;
    float acc[{R}][{t_chunk}];
    #pragma unroll
    for (int r = 0; r < {R}; r++)
      #pragma unroll
      for (int tk = 0; tk < {t_chunk}; tk++) acc[r][tk] = 0.0f;

    #pragma clang loop unroll(disable)
    for (u32 b = lane; b < {nb}u; b += 32u) {{
      float dr[{R}];
      u32x4 qAr[{R}], qBr[{R}];
      #pragma unroll
      for (int r = 0; r < {R}; r++) {{
        const u32 row = row0 + (u32)r;
        const u32 r_safe = (row < {N}u) ? row : row0;
        const u8* bp = Wbase + (u64)r_safe * {row_bytes}ull + (u64)b * 34ull;
        dr[r] = f16_to_f32(gd_ld_u16_g(bp));
        qAr[r] = ld_u32x4(bp + 2u);
        qBr[r] = ld_u32x4(bp + 18u);
      }}
      #pragma unroll
      for (int tk = 0; tk < {t_chunk}; tk++) {{
        const u32 t = t0 + (u32)tk;
        if (t < {T}u) {{
          const u8* xp = xq + (u64)t * {x_row_bytes}ull + (u64)b * 36ull;
          const float dx = f16_to_f32(ld_u32(xp) & 0xffffu);
          const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
          #pragma unroll
          for (int r = 0; r < {R}; r++) {{
            acc[r][tk] = __builtin_fmaf(dr[r] * dx, (float)(dot16_ss(qAr[r], xA) + dot16_ss(qBr[r], xB)), acc[r][tk]);
          }}
        }}
      }}
    }}
    #pragma unroll
    for (int r = 0; r < {R}; r++) {{
      const u32 row = row0 + (u32)r;
      if (row < {N}u) {{
        #pragma unroll
        for (int tk = 0; tk < {t_chunk}; tk++) {{
          const u32 t = t0 + (u32)tk;
          if (t < {T}u) {{
            const float s = wave_sum(acc[r][tk]);
            if (lane == 0u) y[(u64)t * {N}ull + row] = s;
          }}
        }}
      }}
    }}
  }}"""

    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ y,
    const u8* __restrict__ W,
    const u8* __restrict__ xq{act_sig}) {{
{act_chk}  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 row0 = (wg_id() * 8u + wave) * {R}u;
  if (row0 >= {N}u) return;
  const u8* Wbase = W + {off_bytes}ull;
{k_body}
}}
"""


def _mtp_gtt_allreduce_bf16_gated_src(T: int, N: int, call_id: int, name: str, *, has_active: bool = True) -> str:
    """Bit-exact lock-free GTT BF16 AllReduce matching `gtt_allreduce_bf16`, gated on uniform `active_buf`."""
    assert (T * N) % 8 == 0
    total_quads = (T * N) // 8
    n_blocks = max(1, min(16, (total_quads + 255) // 256)) if total_quads >= 128 else 1
    seg = (total_quads + n_blocks - 1) // n_blocks
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GTT_DEVICE_INLINE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const float* __restrict__ x_local,
    const u64* __restrict__ mbox_vas,
    const u32* __restrict__ tag_buf{act_sig}) {{
{act_chk}  const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
  const u32 set = tag & 1u;
  const u32 b = wg_id();
  const u32 t_id = tid();
  const u32 rank = (u32)mbox_vas[7];

  u32x4* my_data = (u32x4*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
  const u32x4* peer_data = (const u32x4*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
  u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
  const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
  u32* err_ptr = (u32*)mbox_vas[4];

  const u32 s0 = b * {seg}u;
  const u32 s1 = (s0 + {seg}u < {total_quads}u) ? (s0 + {seg}u) : {total_quads}u;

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
  gd_gtt_signal_block(my_flag, b, tag);
  gd_gtt_wait_block(peer_flag, b, tag, err_ptr);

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
    const f32x4 o_lo = (f32x4){{ bf16_to_f32(own_q.x), bf16_to_f32(own_q.x >> 16), bf16_to_f32(own_q.y), bf16_to_f32(own_q.y >> 16) }};
    const f32x4 o_hi = (f32x4){{ bf16_to_f32(own_q.z), bf16_to_f32(own_q.z >> 16), bf16_to_f32(own_q.w), bf16_to_f32(own_q.w >> 16) }};
    const f32x4 p_lo = (f32x4){{ bf16_to_f32(peer_q.x), bf16_to_f32(peer_q.x >> 16), bf16_to_f32(peer_q.y), bf16_to_f32(peer_q.y >> 16) }};
    const f32x4 p_hi = (f32x4){{ bf16_to_f32(peer_q.z), bf16_to_f32(peer_q.z >> 16), bf16_to_f32(peer_q.w), bf16_to_f32(peer_q.w >> 16) }};
    st_f32x4(out + (u64)q * 8ull,        (rank == 0u) ? (o_lo + p_lo) : (p_lo + o_lo));
    st_f32x4(out + (u64)q * 8ull + 4ull, (rank == 0u) ? (o_hi + p_hi) : (p_hi + o_hi));
  }}
}}
"""


def _mtp_qsa_kv_norm_rope_write_src(
    T: int, ring_slots: int, eps: float, name: str, *, has_active: bool = False
) -> str:
    """Reads stacked kv [T, 512] -> K norm+RoPE + V copy into ring KV (active-gated)."""
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    u16* __restrict__ k_ring,
    u16* __restrict__ v_ring,
    const float* __restrict__ kv_in,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ positions,
    const i32* __restrict__ n_valid_buf{act_sig}) {{
{act_chk}  const u32 t = wg_id();
  if (t >= {T}u || (i32)t >= n_valid_buf[0]) return;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  __attribute__((shared)) float sw[8];
  __attribute__((shared)) float sk[256];

  const float kv = kv_in[(u64)t * 512ull + d];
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
  v_ring[(u64)slot * 256ull + d] = f32_to_f16_bits(kv_in[(u64)t * 512ull + 256ull + d]);
}}
"""


def _mtp_qsa_q_split_norm_rope_src(n_head_local: int, eps: float, name: str, *, has_active: bool = False) -> str:
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    const i32* __restrict__ pos_buf{act_sig}) {{
{act_chk}  const u32 h = wg_id();
  if (h >= {n_head_local}u) return;
  const u32 d = tid();
  const u32 lane = lane_id();
  const u32 wave = d >> 5;
  __attribute__((shared)) float sw[8];
  __attribute__((shared)) float sq[256];

  const float qv = q_full[(u64)h * 512ull + d];
  gate_out[(u64)h * 256ull + d] = q_full[(u64)h * 512ull + 256ull + d];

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


def _mtp_router_logits_sh_src(n_expert: int, n_embd: int, name: str, *, has_active: bool = True) -> str:
    """T=1 gated F32 router logits + shared_expert_gate dot (256+1 WGs -> 2 rows/WG of 128)."""
    assert n_embd % 4 == 0
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 128)(
    float* __restrict__ logits,
    float* __restrict__ sh_logit,
    const float* __restrict__ x,
    const float* __restrict__ W_router,
    const float* __restrict__ w_sh{act_sig}) {{
{act_chk}  const u32 row = wg_id();
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  __attribute__((shared)) float sw[4];
  const bool is_sh = (row == {n_expert}u);
  if (row > {n_expert}u) return;

  const float* wr = is_sh ? w_sh : (W_router + (u64)row * {n_embd}ull);
  float acc = 0.0f;
  for (u32 k = tid() * 4u; k < {n_embd}u; k += 512u) {{
    const f32x4 xv = ld_f32x4(x + k);
    const f32x4 wv = ld_f32x4(wr + k);
    acc = __builtin_fmaf(xv.x, wv.x, acc);
    acc = __builtin_fmaf(xv.y, wv.y, acc);
    acc = __builtin_fmaf(xv.z, wv.z, acc);
    acc = __builtin_fmaf(xv.w, wv.w, acc);
  }}
  acc = wave_sum(acc);
  if (lane == 0u) sw[wave] = acc;
  BAR();
  if (tid() == 0u) {{
    const float s = sw[0] + sw[1] + sw[2] + sw[3];
    if (is_sh) sh_logit[0] = s;
    else logits[row] = s;
  }}
}}
"""


def _mtp_router_topk10_src(n_expert: int, topk: int, name: str, *, has_active: bool = True) -> str:
    """Exact softmax + Top-K router reduction matching `router_topk_group_decode_fused` for T=1."""
    assert n_expert % 32 == 0 and topk <= 32
    items_per_lane = n_expert // 32
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 32)(
    i32* __restrict__ top_idx,
    float* __restrict__ top_w,
    const float* __restrict__ logits{act_sig}) {{
{act_chk}  const u32 lane = lane_id();
  float vals[{items_per_lane}];
  float mx = -1e38f;
  #pragma unroll
  for (u32 i = 0u; i < {items_per_lane}u; i++) {{
    vals[i] = logits[lane + i * 32u];
    mx = __builtin_fmaxf(mx, vals[i]);
  }}
  mx = wave_max(mx);
  float sum = 0.0f;
  #pragma unroll
  for (u32 i = 0u; i < {items_per_lane}u; i++) {{
    vals[i] = fast_expf(vals[i] - mx);
    sum += vals[i];
  }}
  const float inv_z = 1.0f / wave_sum(sum);
  #pragma unroll
  for (u32 i = 0u; i < {items_per_lane}u; i++) {{
    vals[i] *= inv_z;
    if (!(vals[i] == vals[i])) vals[i] = -1e38f;
  }}

  float sel_w = 0.0f;
  i32 sel_id = 0;
  #pragma clang loop unroll(disable)
  for (u32 k = 0u; k < {topk}u; k++) {{
    float bv = vals[0];
    i32 bi = (i32)lane;
    #pragma unroll
    for (u32 i = 1u; i < {items_per_lane}u; i++) {{
      if (vals[i] > bv) {{ bv = vals[i]; bi = (i32)(lane + i * 32u); }}
    }}
    {{
      float ov; i32 oi;
      ov = shfl_xor_c_f32<16u>(bv); oi = shfl_xor_c_i32<16u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<8u>(bv);  oi = shfl_xor_c_i32<8u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<4u>(bv);  oi = shfl_xor_c_i32<4u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<2u>(bv);  oi = shfl_xor_c_i32<2u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
      ov = shfl_xor_c_f32<1u>(bv);  oi = shfl_xor_c_i32<1u>(bi);
      if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}
    }}
    if ((u32)(bi & 31) == lane) vals[bi >> 5] = -1e38f;
    if (lane == k) {{ sel_w = bv; sel_id = bi; }}
  }}
  const float sel_sum = wave_sum(sel_w);
  const float inv_sel = (sel_sum > 0.0f) ? (1.0f / sel_sum) : 0.0f;
  if (lane < {topk}u) {{
    top_idx[lane] = sel_id;
    top_w[lane] = sel_w * inv_sel;
  }}
}}
"""


def _mtp_shexp_gu_f32_src(n_embd: int, n_ff_local: int, name: str, *, has_active: bool = True) -> str:
    """T=1 active-gated Q8_0 Shared Expert Gate+Up -> SwiGLU -> f32[n_ff_local]."""
    assert n_embd % 32 == 0
    nb = n_embd // 32
    row_bytes = nb * 34
    sub = 16 if (nb % 16 == 0 and nb >= 16) else 32
    sub_sum = "sub16_sum" if sub == 16 else "wave_sum"
    rows_per_wg = 256 // sub
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ h_out,
    const u8* __restrict__ W_gate,
    const u8* __restrict__ W_up,
    const u8* __restrict__ xq{act_sig}) {{
{act_chk}  const u32 th = tid();
  const u32 row = wg_id() * {rows_per_wg}u + (th / {sub}u);
  const bool valid = (row < {n_ff_local}u);
  const u32 sl = th & {sub - 1}u;
  float ag = 0.0f, au = 0.0f;
  if (valid) {{
    const u8* wg = W_gate + (u64)row * {row_bytes}ull;
    const u8* wu = W_up + (u64)row * {row_bytes}ull;
    for (u32 b = sl; b < {nb}u; b += {sub}u) {{
      const u8* bpg = wg + (u64)b * 34ull;
      const u8* bpu = wu + (u64)b * 34ull;
      const float dg = f16_to_f32(gd_ld_u16_g(bpg));
      const float du = f16_to_f32(gd_ld_u16_g(bpu));
      const u32x4 qgA = ld_u32x4(bpg + 2u), qgB = ld_u32x4(bpg + 18u);
      const u32x4 quA = ld_u32x4(bpu + 2u), quB = ld_u32x4(bpu + 18u);
      const u8* xp = xq + (u64)b * 36ull;
      const float dx = f16_to_f32(ld_u32(xp) & 0xffffu);
      const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);
      ag = __builtin_fmaf(dg * dx, (float)(dot16_ss(qgA, xA) + dot16_ss(qgB, xB)), ag);
      au = __builtin_fmaf(du * dx, (float)(dot16_ss(quA, xA) + dot16_ss(quB, xB)), au);
    }}
  }}
  const float gv = {sub_sum}(ag);
  const float uv = {sub_sum}(au);
  if (valid && sl == 0u) h_out[row] = fast_silu(gv) * uv;
}}
"""


def _mtp_shexp_down_f32_src(n_embd: int, n_ff_local: int, name: str, *, has_active: bool = True) -> str:
    """T=1 active-gated Q8_0 Shared Expert Down with LDS activation staging -> f32[n_embd]."""
    assert n_ff_local % 32 == 0
    nb = n_ff_local // 32
    row_bytes = nb * 34
    sub = 8 if nb <= 20 else 16
    sub_sum = "sub8_sum" if sub == 8 else "sub16_sum"
    rows_per_wg = 256 // sub
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ out,
    const u8* __restrict__ W_down,
    const float* __restrict__ h_in{act_sig}) {{
{act_chk}  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = lane_id();
  __attribute__((shared)) float sh[{n_ff_local}];
  __attribute__((shared)) u32 sh_q[{nb * 9}];

  for (u32 i = th; i < {n_ff_local}u; i += 256u) sh[i] = h_in[i];
  BAR();
  for (u32 b = wave; b < {nb}u; b += 8u) {{
    q8_1_store_lane(sh[b * 32u + lane], ((u8*)sh_q) + b * 36u, lane);
  }}
  BAR();

  const u32 row = wg_id() * {rows_per_wg}u + (th / {sub}u);
  const bool valid = (row < {n_embd}u);
  const u32 sl = th & {sub - 1}u;
  float acc = 0.0f;
  if (valid) {{
    const u8* wr = W_down + (u64)row * {row_bytes}ull;
    for (u32 b = sl; b < {nb}u; b += {sub}u) {{
      const u8* bp = wr + (u64)b * 34ull;
      const float dw = f16_to_f32(gd_ld_u16_g(bp));
      const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
      const u32 bo = b * 9u;
      const float dx = f16_to_f32(sh_q[bo] & 0xffffu);
      const u32x4 xA = {{ sh_q[bo + 1u], sh_q[bo + 2u], sh_q[bo + 3u], sh_q[bo + 4u] }};
      const u32x4 xB = {{ sh_q[bo + 5u], sh_q[bo + 6u], sh_q[bo + 7u], sh_q[bo + 8u] }};
      acc = __builtin_fmaf(dw * dx, (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB)), acc);
    }}
  }}
  const float s = {sub_sum}(acc);
  if (valid && sl == 0u) out[row] = s;
}}
"""


_S2_SWAR_DEV = r"""
DEV i32 gd_s2_dot16(u32 w, u32x4 x, i32 c) {
  const u32 s0 = w & 0x03030303u;
  const u32 s1 = (w >> 2) & 0x03030303u;
  const u32 s2 = (w >> 4) & 0x03030303u;
  const u32 s3 = (w >> 6) & 0x03030303u;
  const u32 p01_0 = v_perm_b32(s1, s0, 0x05010400u);
  const u32 p23_0 = v_perm_b32(s3, s2, 0x05010400u);
  const u32 p01_1 = v_perm_b32(s1, s0, 0x07030602u);
  const u32 p23_1 = v_perm_b32(s3, s2, 0x07030602u);
  c = dot4_us(v_perm_b32(p23_0, p01_0, 0x05040100u), x.x, c);
  c = dot4_us(v_perm_b32(p23_0, p01_0, 0x07060302u), x.y, c);
  c = dot4_us(v_perm_b32(p23_1, p01_1, 0x05040100u), x.z, c);
  return dot4_us(v_perm_b32(p23_1, p01_1, 0x07060302u), x.w, c);
}
"""


def _mtp_s2_q2_gu_ep2_fast_src(
    n_embd: int, n_ff: int, topk: int, expert_lo: int, expert_hi: int, name: str, *, has_active: bool = True
) -> str:
    """Fast sub8 SWAR v_perm_b32 EP=2 S2 Q2_0 Gate+Up -> SwiGLU (active-gated, 0 spills)."""
    blob_bytes = s2_expert_blob_bytes(n_embd, n_ff)
    row_gu_c = n_embd // 4
    sc_gu = n_embd // 64
    o_gu_s = 2 * n_ff * row_gu_c + n_embd * (n_ff // 4)
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + _S2_SWAR_DEV + rf"""
KERNEL({name}, 128)(
    float* __restrict__ inter,
    const u8* __restrict__ experts,
    const i8* __restrict__ xq,
    const float* __restrict__ xd,
    const i32* __restrict__ topk_ids{act_sig}) {{
{act_chk}  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 sub_gid = lane >> 3;
  const u32 sl = lane & 7u;
  const u32 r = (wg_id() * 4u + wave) * 4u + sub_gid;
  const u32 slot = wg_id_y();
  if (r >= {n_ff}u || slot >= {topk}u) return;
  const i32 eid = topk_ids[slot];
  if (eid < {expert_lo} || eid >= {expert_hi}) {{
    if (sl == 0u) inter[(u64)slot * {n_ff}ull + r] = 0.0f;
    return;
  }}
  const u8* ebase = experts + (u64)(u32)(eid - {expert_lo}) * {blob_bytes}ull;
  const u8* gc_row = ebase + (u64)(2u * r)      * {row_gu_c}ull;
  const u8* uc_row = ebase + (u64)(2u * r + 1u) * {row_gu_c}ull;
  const u16* gs_row = (const u16*)(ebase + {o_gu_s}ull) + (u64)(2u * r)      * {sc_gu}ull;
  const u16* us_row = (const u16*)(ebase + {o_gu_s}ull) + (u64)(2u * r + 1u) * {sc_gu}ull;

  float acc_g = 0.0f, acc_u = 0.0f;
  #pragma clang loop unroll(disable)
  for (u32 b = sl; b < {sc_gu}u; b += 8u) {{
    const float dw_g = f16_to_f32(gd_ld_u16_g((const u8*)(gs_row + b)));
    const float dw_u = f16_to_f32(gd_ld_u16_g((const u8*)(us_row + b)));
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
      const i32 xs0 = dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, x0);
      const i32 xs1 = dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, x1);
      const i32 xsum = xs0 + xs1;
      const i32 ig = gd_s2_dot16(gw[half * 2u + 1u], x1, gd_s2_dot16(gw[half * 2u], x0, 0));
      const i32 iu = gd_s2_dot16(uw[half * 2u + 1u], x1, gd_s2_dot16(uw[half * 2u], x0, 0));
      acc_g = __builtin_fmaf(dw_g * dx, (float)(ig - xsum), acc_g);
      acc_u = __builtin_fmaf(dw_u * dx, (float)(iu - xsum), acc_u);
    }}
  }}
  const float sg = sub8_sum(acc_g);
  const float su = sub8_sum(acc_u);
  if (sl == 0u) inter[(u64)slot * {n_ff}ull + r] = fast_silu(sg) * su;
}}
"""


def _mtp_s2_q2_down_ep2_fast_src(
    n_embd: int, n_ff: int, topk: int, expert_lo: int, expert_hi: int, name: str, *, has_active: bool = True
) -> str:
    """Fast sub8 SWAR v_perm_b32 EP=2 S2 Q2_0 Down + shared expert combine (active-gated)."""
    blob_bytes = s2_expert_blob_bytes(n_embd, n_ff)
    o_d_c = 2 * n_ff * (n_embd // 4)
    row_d_c = n_ff // 4
    sc_d = n_ff // 64
    o_d_s = o_d_c + n_embd * row_d_c + 2 * n_ff * (n_embd // 64) * 2
    act_sig, act_chk = _act_parts(has_active)
    return RDNA3_PRELUDE + _GLOBAL_HELPERS + _S2_SWAR_DEV + rf"""
KERNEL({name}, 128)(
    float* __restrict__ y_out,
    const u8* __restrict__ experts,
    const i8* __restrict__ iq,
    const float* __restrict__ id,
    const i32* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_out,
    const float* __restrict__ sh_logit{act_sig}) {{
{act_chk}  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 sub_gid = lane >> 3;
  const u32 sl = lane & 7u;
  const u32 row = (wg_id() * 4u + wave) * 4u + sub_gid;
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
    for (u32 b = sl; b < {sc_d}u; b += 8u) {{
      const float dw = f16_to_f32(gd_ld_u16_g((const u8*)(ds_row + b)));
      const u32x4 dr = ld_u32x4(dc_row + (u64)b * 16ull);
      const u32 words[4] = {{ dr.x, dr.y, dr.z, dr.w }};
      #pragma unroll
      for (u32 half = 0u; half < 2u; half++) {{
        const u32 ab = b * 2u + half;
        const float dx = id[(u64)slot * {n_ff // 32}ull + ab];
        const u8* xp = (const u8*)(iq + (u64)slot * {n_ff}ull + (u64)ab * 32ull);
        const u32x4 x0 = ld_u32x4(xp);
        const u32x4 x1 = ld_u32x4(xp + 16u);
        const i32 xs0 = dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, x0);
        const i32 xs1 = dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, x1);
        const i32 xsum = xs0 + xs1;
        const i32 isum = gd_s2_dot16(words[half * 2u + 1u], x1, gd_s2_dot16(words[half * 2u], x0, 0));
        acc = __builtin_fmaf(dw * dx, (float)(isum - xsum), acc);
      }}
    }}
    total = __builtin_fmaf(w_e, sub8_sum(acc), total);
  }}
  if (sl == 0u) {{
    y_out[row] = total + fast_sigmoid(sh_logit[0]) * shexp_out[row];
  }}
}}
"""


def _mtp_lmhead_argmax_lse_stage1_src(v_local: int, K: int, name: str, *, has_active: bool = True) -> str:
    """Fused Q8_0 indexed LM head + per-chunk exact (max, sum_exp, best_gid) (0 logits DRAM buffer!)."""
    assert K % 32 == 0 and v_local >= 1
    nb = K // 32
    row_bytes = nb * 34
    sub = 16 if (nb % 16 == 0 and nb >= 16) else 32
    sub_sum = "sub16_sum" if sub == 16 else "wave_sum"
    rows_per_pass = 256 // sub
    passes = 128 // rows_per_pass
    use_lds = (nb * 36) <= 49152
    act_sig, act_chk = _act_parts(has_active)

    if use_lds:
        lds_act = f"""
  __attribute__((shared)) float s_dx[{nb}];
  __attribute__((shared)) u32   s_xq[{nb * 8}];
  for (u32 idx = th; idx < {nb}u; idx += 256u) {{
    s_dx[idx] = f16_to_f32(ld_u32(xq + (u64)idx * 36ull) & 0xffffu);
  }}
  for (u32 w = th; w < {nb * 8}u; w += 256u) {{
    const u32 blk = w >> 3;
    const u32 j = w & 7u;
    s_xq[w] = ld_u32(xq + (u64)blk * 36ull + 4ull + (u64)j * 4ull);
  }}"""
        x_load = rf"""
      const float dx = s_dx[b];
      const u32 xo = b * 8u;
      const u32x4 xA = {{s_xq[xo + 0u], s_xq[xo + 1u], s_xq[xo + 2u], s_xq[xo + 3u]}};
      const u32x4 xB = {{s_xq[xo + 4u], s_xq[xo + 5u], s_xq[xo + 6u], s_xq[xo + 7u]}};"""
    else:
        lds_act = ""
        x_load = rf"""
      const u8* xp = xq + (u64)b * 36ull;
      const float dx = f16_to_f32(ld_u32(xp) & 0xffffu);
      const u32x4 xA = ld_u32x4(xp + 4u), xB = ld_u32x4(xp + 20u);"""

    return RDNA3_PRELUDE + _GLOBAL_HELPERS + rf"""
KERNEL({name}, 256)(
    float* __restrict__ chunk_max,
    float* __restrict__ chunk_se,
    i32* __restrict__ chunk_gid,
    const u8* __restrict__ W_lm,
    const u8* __restrict__ xq,
    const i32* __restrict__ vocab_ids,
    const i32* __restrict__ global_ids{act_sig}) {{
{act_chk}  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  const u32 sub_gid = th / {sub}u;
  const u32 sub_lane = th & {sub - 1}u;
  {lds_act}
  __attribute__((shared)) float s_lv[128];
  __attribute__((shared)) i32   s_lg[128];
  __attribute__((shared)) float sw_v[8];
  __attribute__((shared)) i32   sw_g[8];
  __attribute__((shared)) float s_wg_max;
  if ({1 if use_lds else 0}) BAR();

  const u32 base = wg_id() * 128u;
  #pragma clang loop unroll(disable)
  for (u32 pass = 0u; pass < {passes}u; pass++) {{
    const u32 loc = pass * {rows_per_pass}u + sub_gid;
    const u32 pidx = base + loc;
    const bool in_bounds = (pidx < {v_local}u);
    const i32 row_id = in_bounds ? vocab_ids[pidx] : -1;
    const i32 gid = in_bounds ? global_ids[pidx] : -1;
    const bool valid = (row_id >= 0 && gid >= 0);
    float acc = 0.0f;
    if (valid) {{
      const u8* row_ptr = W_lm + (u64)(u32)row_id * {row_bytes}ull;
      #pragma clang loop unroll(disable)
      for (u32 b = sub_lane; b < {nb}u; b += {sub}u) {{
        const u8* bp = row_ptr + (u64)b * 34ull;
        const float dw = f16_to_f32(gd_ld_u16_g(bp));
        const u32x4 qA = ld_u32x4(bp + 2u), qB = ld_u32x4(bp + 18u);
        {x_load}
        acc = __builtin_fmaf(dw * dx, (float)(dot16_ss(qA, xA) + dot16_ss(qB, xB)), acc);
      }}
    }}
    const float s = {sub_sum}(acc);
    if (sub_lane == 0u) {{ s_lv[loc] = valid ? s : -3.4e38f; s_lg[loc] = valid ? gid : -1; }}
  }}
  BAR();

  float bv = (th < 128u) ? s_lv[th] : -3.4e38f;
  i32 bg = (th < 128u) ? s_lg[th] : -1;
  {{
    float ov; i32 og;
    ov = shfl_xor_c_f32<16u>(bv); og = shfl_xor_c_i32<16u>(bg);
    if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && og < bg))) {{ bv = ov; bg = og; }}
    ov = shfl_xor_c_f32<8u>(bv);  og = shfl_xor_c_i32<8u>(bg);
    if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && og < bg))) {{ bv = ov; bg = og; }}
    ov = shfl_xor_c_f32<4u>(bv);  og = shfl_xor_c_i32<4u>(bg);
    if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && og < bg))) {{ bv = ov; bg = og; }}
    ov = shfl_xor_c_f32<2u>(bv);  og = shfl_xor_c_i32<2u>(bg);
    if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && og < bg))) {{ bv = ov; bg = og; }}
    ov = shfl_xor_c_f32<1u>(bv);  og = shfl_xor_c_i32<1u>(bg);
    if (og >= 0 && (bg < 0 || ov > bv || (ov == bv && og < bg))) {{ bv = ov; bg = og; }}
  }}
  if (lane == 0u) {{ sw_v[wave] = bv; sw_g[wave] = bg; }}
  BAR();
  if (th == 0u) {{
    float gv = sw_v[0]; i32 gg = sw_g[0];
    for (u32 w = 1u; w < 8u; w++) {{
      if (sw_g[w] >= 0 && (gg < 0 || sw_v[w] > gv || (sw_v[w] == gv && sw_g[w] < gg))) {{
        gv = sw_v[w]; gg = sw_g[w];
      }}
    }}
    s_wg_max = gv;
    chunk_gid[wg_id()] = gg;
    chunk_max[wg_id()] = gv;
  }}
  BAR();
  const float m = s_wg_max;
  const float ev = (th < 128u && s_lg[th] >= 0) ? fast_expf(s_lv[th] - m) : 0.0f;
  const float se = wave_sum(ev);
  if (lane == 0u) sw_v[wave] = se;
  BAR();
  if (th == 0u) {{
    chunk_se[wg_id()] = sw_v[0] + sw_v[1] + sw_v[2] + sw_v[3] + sw_v[4] + sw_v[5] + sw_v[6] + sw_v[7];
  }}
}}
"""


def _mtp_lmhead_argmax_lse_gtt_merge_src(
    n_chunks: int, tp_size: int, min_p: float, is_last_step: bool, call_id: int, name: str, *, has_active_in: bool = False
) -> str:
    """1-WG chunk reduction + deterministic TP=2 GTT merge -> next-step (tok, pos, act_next)."""
    act_sig = ",\n    const i32* __restrict__ active_in" if has_active_in else ""
    act_chk = rf"""  if (active_in[0] == 0) {{
    if (tid() == 0u) {{
      out_tok[0] = 0;
      out_prob[0] = 0.0f;
      pos_next[0] = pos_cur[0];
      active_next[0] = 0;
    }}
    return;
  }}
""" if has_active_in else ""
    gtt_sig = (
        ",\n    const u64* __restrict__ mbox_vas,\n    const u32* __restrict__ tag_buf"
        if tp_size == 2 else ""
    )
    if tp_size == 2:
        cross_rank = rf"""
  if (th == 0u) {{
    const u32 tag = tag_buf[0] * 256u + {call_id}u + 1u;
    const u32 set = tag & 1u;
    u32* my_data = (u32*)(mbox_vas[0] + (u64)set * mbox_vas[5]);
    const u32* peer_data = (const u32*)(mbox_vas[1] + (u64)set * mbox_vas[5]);
    u32* my_flag = (u32*)mbox_vas[2] + (u64)set * mbox_vas[6];
    const u32* peer_flag = (const u32*)mbox_vas[3] + (u64)set * mbox_vas[6];
    u32* err_ptr = (u32*)mbox_vas[4];
    const u32 rank = (u32)mbox_vas[7];

    const float m_self = s_max;
    const float se_self = s_se;
    const i32 b_self = s_gid;
    st_u32_volatile(my_data + 0u, __builtin_bit_cast(u32, m_self));
    st_u32_volatile(my_data + 1u, __builtin_bit_cast(u32, se_self));
    st_u32_volatile(my_data + 2u, (u32)b_self);
    sys_fence_release();
    st_u32_volatile(my_flag, tag);
    const u64 t0 = realtime_clock64();
    while (ld_u32_volatile(peer_flag) != tag) {{
      if (realtime_clock64() - t0 > {GTT_WATCHDOG_TICKS}ull) {{
        st_u32_volatile(err_ptr, ld_u32_volatile(err_ptr) | 1u);
        break;
      }}
      __builtin_amdgcn_s_sleep(1);
    }}
    sys_fence_acquire();
    const float m_peer = __builtin_bit_cast(float, ld_u32_volatile(peer_data + 0u));
    const float se_peer = __builtin_bit_cast(float, ld_u32_volatile(peer_data + 1u));
    const i32 b_peer = (i32)ld_u32_volatile(peer_data + 2u);

    const float m0 = (rank == 0u) ? m_self : m_peer;
    const float se0 = (rank == 0u) ? se_self : se_peer;
    const i32 b0 = (rank == 0u) ? b_self : b_peer;
    const float m1 = (rank == 0u) ? m_peer : m_self;
    const float se1 = (rank == 0u) ? se_peer : se_self;
    const i32 b1 = (rank == 0u) ? b_peer : b_self;

    i32 best_tok = b0;
    float best_v = m0;
    if (b1 >= 0 && (b0 < 0 || m1 > m0 || (m1 == m0 && b1 < b0))) {{
      best_tok = b1;
      best_v = m1;
    }}
    const float mg = (m0 > m1) ? m0 : m1;
    const float denom = se0 * fast_expf(m0 - mg) + se1 * fast_expf(m1 - mg);
    const float top1_prob = fast_expf(best_v - mg) / ((denom > 1e-30f) ? denom : 1e-30f);
    out_tok[0] = best_tok;
    out_prob[0] = top1_prob;
    pos_next[0] = pos_cur[0] + 1;
    active_next[0] = ({1 if not is_last_step else 0} != 0 && top1_prob >= {min_p:.9e}f) ? 1 : 0;
  }}"""
    else:
        cross_rank = rf"""
  if (th == 0u) {{
    const float denom = (s_se > 1e-30f) ? s_se : 1e-30f;
    const float top1_prob = 1.0f / denom;
    out_tok[0] = s_gid;
    out_prob[0] = top1_prob;
    pos_next[0] = pos_cur[0] + 1;
    active_next[0] = ({1 if not is_last_step else 0} != 0 && top1_prob >= {min_p:.9e}f) ? 1 : 0;
  }}"""

    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(
    i32* __restrict__ out_tok,
    float* __restrict__ out_prob,
    i32* __restrict__ pos_next,
    i32* __restrict__ active_next,
    const float* __restrict__ chunk_max,
    const float* __restrict__ chunk_se,
    const i32* __restrict__ chunk_gid,
    const i32* __restrict__ pos_cur{gtt_sig}{act_sig}) {{
{act_chk}  const u32 th = tid();
  const u32 lane = lane_id();
  const u32 wave = th >> 5;
  __attribute__((shared)) float sw_v[8];
  __attribute__((shared)) i32   sw_g[8];
  __attribute__((shared)) float s_max;
  __attribute__((shared)) float s_se;
  __attribute__((shared)) i32   s_gid;

  float mv = -3.4e38f;
  i32 mg = -1;
  for (u32 c = th; c < {n_chunks}u; c += 256u) {{
    const i32 g = chunk_gid[c];
    const float v = chunk_max[c];
    if (g >= 0 && (mg < 0 || v > mv || (v == mv && g < mg))) {{ mv = v; mg = g; }}
  }}
  {{
    float ov; i32 og;
    ov = shfl_xor_c_f32<16u>(mv); og = shfl_xor_c_i32<16u>(mg);
    if (og >= 0 && (mg < 0 || ov > mv || (ov == mv && og < mg))) {{ mv = ov; mg = og; }}
    ov = shfl_xor_c_f32<8u>(mv);  og = shfl_xor_c_i32<8u>(mg);
    if (og >= 0 && (mg < 0 || ov > mv || (ov == mv && og < mg))) {{ mv = ov; mg = og; }}
    ov = shfl_xor_c_f32<4u>(mv);  og = shfl_xor_c_i32<4u>(mg);
    if (og >= 0 && (mg < 0 || ov > mv || (ov == mv && og < mg))) {{ mv = ov; mg = og; }}
    ov = shfl_xor_c_f32<2u>(mv);  og = shfl_xor_c_i32<2u>(mg);
    if (og >= 0 && (mg < 0 || ov > mv || (ov == mv && og < mg))) {{ mv = ov; mg = og; }}
    ov = shfl_xor_c_f32<1u>(mv);  og = shfl_xor_c_i32<1u>(mg);
    if (og >= 0 && (mg < 0 || ov > mv || (ov == mv && og < mg))) {{ mv = ov; mg = og; }}
  }}
  if (lane == 0u) {{ sw_v[wave] = mv; sw_g[wave] = mg; }}
  BAR();
  if (th == 0u) {{
    float gv = sw_v[0]; i32 gg = sw_g[0];
    for (u32 w = 1u; w < 8u; w++) {{
      if (sw_g[w] >= 0 && (gg < 0 || sw_v[w] > gv || (sw_v[w] == gv && sw_g[w] < gg))) {{
        gv = sw_v[w]; gg = sw_g[w];
      }}
    }}
    s_max = gv;
    s_gid = gg;
  }}
  BAR();
  const float maxv = s_max;
  float se = 0.0f;
  for (u32 c = th; c < {n_chunks}u; c += 256u) {{
    if (chunk_gid[c] >= 0) {{
      se += chunk_se[c] * fast_expf(chunk_max[c] - maxv);
    }}
  }}
  se = wave_sum(se);
  if (lane == 0u) sw_v[wave] = se;
  BAR();
  if (th == 0u) {{
    s_se = sw_v[0] + sw_v[1] + sw_v[2] + sw_v[3] + sw_v[4] + sw_v[5] + sw_v[6] + sw_v[7];
  }}
  BAR();
{cross_rank}
}}
"""


def _mtp_pack_rollout_outputs_src(n_steps: int, name: str) -> str:
    """Pack K single-token results (ot_j, op_j, act_j) -> contiguous [K] + out_cnt[1]."""
    step_params = ",\n    ".join(
        f"const i32* __restrict__ ot{j}, const float* __restrict__ op{j}"
        + (f", const i32* __restrict__ act{j}" if j < n_steps - 1 else "")
        for j in range(n_steps)
    )
    copy_lines = []
    cnt_expr_parts = ["1"]
    for j in range(n_steps):
        copy_lines.append(f"  out_tok[{j}] = ot{j}[0];")
        copy_lines.append(f"  out_prob[{j}] = op{j}[0];")
        if j < n_steps - 1:
            cnt_expr_parts.append(f"(act{j}[0] != 0 ? 1 : 0)")
    cnt_expr = " + ".join(cnt_expr_parts)
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 32)(
    i32* __restrict__ out_tok,
    float* __restrict__ out_prob,
    i32* __restrict__ out_cnt,
    {step_params}) {{
  if (tid() != 0u) return;
{chr(10).join(copy_lines)}
  out_cnt[0] = {cnt_expr};
}}
"""


# ===========================================================================
# 2. GPUShardedMTPDrafter (TP=2 / EP=2 on AMD:0 & AMD:1, ~0.41 GiB VRAM/card)
# ===========================================================================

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
        self._jit_propose: Dict[int, Any] = {}
        self._jit_kv: Dict[Tuple[int, int], Any] = {}
        self._prop_io: Dict[int, Dict[str, Any]] = {}
        self._kv_io: Dict[Tuple[int, int], Dict[str, Any]] = {}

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

            kv_stacked = np.ascontiguousarray(
                np.concatenate(
                    [k_proj[r * g.head_dim : (r + 1) * g.head_dim], v_proj[r * g.head_dim : (r + 1) * g.head_dim]],
                    axis=0,
                )
            )
            for name, raw_sl in [
                ("fc_emb", fc_e),
                ("fc_hid", fc_h),
                ("kv_proj", kv_stacked),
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

    def _call_q8_gemv_gated(
        self, w: Tensor, xq: Tensor, N: int, K: int, T: int, *, active: Optional[Tensor] = None
    ) -> Tensor:
        dev, arch = xq.device, get_device_arch(xq.device)
        has_act = active is not None
        kn = f"mtp_q8g_n{N}_k{K}_t{T}_a{int(has_act)}"
        src = _mtp_q8_gemv_gated_src(N, K, T, kn, has_active=has_act)
        _, R = _mtp_q8_gemv_cfg(N, T)
        n_wg = (N + 8 * R - 1) // (8 * R)
        y = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
        args = [w.reshape(-1), xq.reshape(-1)] + ([active.reshape(-1)] if active is not None else [])
        return y.custom_kernel(*args, fxn=make_program_fxn(kn, src, n_wg, 256, Estimates(ops=2 * T * N * K, mem=N * (K // 32) * 34), arch=arch))[0].reshape(T, N)

    def _call_gtt_ar_gated(
        self, x_loc: Tensor, mbox_vas: Tensor, tag_buf: Tensor, T: int, N: int, call_id: int, *, active: Optional[Tensor] = None
    ) -> Tensor:
        if active is None:
            return gtt_allreduce_bf16(x_loc, mbox_vas, tag_buf, T, N, call_id=call_id)
        dev, arch = x_loc.device, get_device_arch(x_loc.device)
        total_quads = (T * N) // 8
        n_blocks = max(1, min(16, (total_quads + 255) // 256)) if total_quads >= 128 else 1
        kn = f"mtp_ar_bf16_t{T}_n{N}_c{call_id}_a1"
        src = _mtp_gtt_allreduce_bf16_gated_src(T, N, call_id, kn, has_active=True)
        out = Tensor.empty(T * N, dtype=dtypes.float32, device=dev)
        return out.custom_kernel(
            x_loc.reshape(-1), mbox_vas.reshape(-1), tag_buf.reshape(-1), active.reshape(-1),
            fxn=make_program_fxn(kn, src, n_blocks, 256, Estimates(ops=T * N * 2, mem=T * N * 4), arch=arch),
        )[0].reshape(T, N)

    def _hc_down_up_fast(
        self,
        xn: Tensor,
        w_down: Tensor,
        w_up: Tensor,
        w_inj: Optional[Tensor],
        T: int,
        *,
        want_f32: bool = True,
        want_q8_1: bool = False,
        want_planar: bool = False,
        active: Optional[Tensor] = None,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        dev, arch = xn.device, get_device_arch(xn.device)
        g = self.geom
        H, hc, hc_lr = g.n_embd, g.hc, g.hc_lr
        has_inj = w_inj is not None
        has_act = active is not None
        act_tail = [active.reshape(-1)] if active is not None else []

        kn_d = f"mtp_hcd_f_t{T}_i{int(has_inj)}_a{int(has_act)}"
        lo = Tensor.empty(T * hc_lr, dtype=dtypes.float32, device=dev)
        inj = Tensor.empty(T * hc, dtype=dtypes.float32, device=dev)
        w_inj_arg = w_inj if w_inj is not None else w_down
        n_out_r = hc_lr + (hc if has_inj else 0)
        d_outs = lo.custom_kernel(
            inj, xn.reshape(-1), w_down.reshape(-1), w_inj_arg.reshape(-1), *act_tail,
            fxn=make_program_fxn(kn_d, _mtp_hc_bf16_down_fast_src(T, H, hc, hc_lr, has_inj, kn_d, has_active=has_act), (n_out_r, T), 256, Estimates(ops=T * n_out_r * hc * H * 2, mem=n_out_r * hc * H * 2), arch=arch),
        )
        lo_t = d_outs[0].reshape(T, hc_lr)
        inj_t = d_outs[1].reshape(T, hc) if has_inj else None

        nb = H // 32
        kn_u = f"mtp_hcu_f_t{T}_f{int(want_f32)}_q{int(want_q8_1)}_p{int(want_planar)}_a{int(has_act)}"
        src_u = _mtp_hc_bf16_up_mix_fast_src(
            T, H, hc, hc_lr, kn_u, want_f32=want_f32, want_q8_1=want_q8_1, want_planar=want_planar, has_active=has_act,
        )
        ob: List[Tensor] = []
        if want_f32:
            ob.append(Tensor.empty(T * H, dtype=dtypes.float32, device=dev))
        if want_q8_1:
            ob.append(Tensor.empty(T * nb * 36, dtype=dtypes.uint8, device=dev))
        if want_planar:
            ob.append(Tensor.empty(T * H, dtype=dtypes.int8, device=dev))
            ob.append(Tensor.empty(T * nb, dtype=dtypes.float32, device=dev))
        u_res = ob[0].custom_kernel(
            *(ob[1:] + [xn.reshape(-1), lo_t.reshape(-1), w_up.reshape(-1)] + act_tail),
            fxn=make_program_fxn(kn_u, src_u, (nb, T), 256, Estimates(ops=T * hc * H * hc_lr * 2, mem=hc * H * hc_lr * 2), arch=arch),
        )
        idx = 0
        f_t = u_res[idx].reshape(T, H) if want_f32 else None; idx += int(want_f32)
        q8_t = u_res[idx].reshape(T, nb * 36) if want_q8_1 else None; idx += int(want_q8_1)
        pq_t = u_res[idx].reshape(T, H) if want_planar else None
        pd_t = u_res[idx + 1].reshape(T, nb) if want_planar else None
        return f_t, q8_t, pq_t, pd_t, inj_t

    def _add_or_write_hc_norm(
        self, a: Tensor, b: Tensor, inj: Optional[Tensor], w_norm: Tensor, T: int, *, is_add_bc: bool, active: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor]:
        dev, arch = a.device, get_device_arch(a.device)
        g = self.geom
        H, hc = g.n_embd, g.hc
        has_act = active is not None
        kn = f"mtp_{'ab' if is_add_bc else 'hw'}n_t{T}_a{int(has_act)}"
        src = _mtp_add_or_write_hc_norm_src(T, H, hc, g.eps, kn, is_add_bc=is_add_bc, has_active=has_act)
        r_out = Tensor.empty(T * hc * H, dtype=dtypes.float32, device=dev)
        xn_out = Tensor.empty(T * hc * H, dtype=dtypes.float32, device=dev)
        in_args = [a.reshape(-1), b.reshape(-1)] + ([] if is_add_bc else [inj.reshape(-1)]) + [w_norm.reshape(-1)] + ([active.reshape(-1)] if active is not None else [])
        outs = r_out.custom_kernel(
            xn_out, *in_args,
            fxn=make_program_fxn(kn, src, T * hc, 256, Estimates(ops=T * hc * H * 5, mem=T * hc * H * 10), arch=arch),
        )
        return outs[0].reshape(T, hc, H), outs[1].reshape(T, hc * H)

    def _front_on_rank(
        self,
        r: int,
        slot: _GPUMTPSeqSlot,
        R_in: Tensor,
        toks: Tensor,
        pos: Tensor,
        n_valid_t: Tensor,
        tag_buf: Tensor,
        T: int,
        k_ring_cur: Optional[Tensor] = None,
        v_ring_cur: Optional[Tensor] = None,
        *,
        in_u16: bool = False,
        emb_call_id: int = 120,
        active: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = self.devices[r]
        arch = get_device_arch(dev)
        g = self.geom
        H, hc = g.n_embd, g.hc
        w = self._weights[r]
        spec = self.engine.specs[r]
        v_loc_emb = spec.vocab_hi - spec.vocab_lo
        mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)
        has_act = active is not None
        act_tail = [active.reshape(-1)] if active is not None else []
        kr_in = slot.k_rings[r] if k_ring_cur is None else k_ring_cur
        vr_in = slot.v_rings[r] if v_ring_cur is None else v_ring_cur

        emb_kn = f"mtp_emb_q8_r{r}_t{T}_a{int(has_act)}"
        emb_loc = Tensor.empty(T * H, dtype=dtypes.float32, device=dev).custom_kernel(
            self.engine._w_raw(r, "token_embd.weight").reshape(-1),
            toks.reshape(-1),
            *act_tail,
            fxn=make_program_fxn(emb_kn, _embed_q8_lookup_src(T, H, spec.vocab_lo, v_loc_emb, emb_kn, has_active=has_act), T * ((H + 255) // 256), 256, Estimates(ops=T * H * 2, mem=T * (H // 32) * 34), arch=arch),
        )[0].reshape(T, H)
        emb = self._call_gtt_ar_gated(emb_loc, mbox_dr, tag_buf, T, H, emb_call_id, active=active) if self.tp_size == 2 else emb_loc

        _, _, _, en_q8 = _call_rmsnorm_quant(emb, w["pre_fc_norm_emb"], T, H, g.eps, out_f32=False, out_planar=False, out_q8_1=True, active=active)
        assert en_q8 is not None
        e2 = self._call_q8_gemv_gated(w["fc_emb"], en_q8, H, H, T, active=active)

        _, _, _, hn_q8 = _call_rmsnorm_quant(R_in.reshape(T, hc * H), w["pre_fc_norm_hid"], T, hc * H, g.eps, in_u16=in_u16, out_f32=False, out_planar=False, out_q8_1=True, active=active)
        assert hn_q8 is not None
        h2 = self._call_q8_gemv_gated(w["fc_hid"], hn_q8.reshape(T * hc, (H // 32) * 36), H, H, T * hc, active=active).reshape(T, hc, H)

        R, xn_attn = self._add_or_write_hc_norm(h2, e2, None, w["attn_hc_norm"], T, is_add_bc=True, active=active)
        _, xq_attn, _, _, inj_attn = self._hc_down_up_fast(
            xn_attn, w["attn_hc_down"], w["attn_hc_up"], w["attn_hc_inj"], T,
            want_f32=False, want_q8_1=True, want_planar=False, active=active,
        )
        assert xq_attn is not None and inj_attn is not None

        kv_raw = self._call_q8_gemv_gated(w["kv_proj"], xq_attn, 2 * g.head_dim, H, T, active=active)
        kn_kw = f"mtp_kvw_f_t{T}_rs{self.ring_slots}_a{int(has_act)}"
        kv_outs = kr_in.reshape(-1).custom_kernel(
            vr_in.reshape(-1),
            kv_raw.reshape(-1), w["k_norm"].reshape(-1),
            self.engine._cos_tab_dev[r].reshape(-1), self.engine._sin_tab_dev[r].reshape(-1),
            pos.reshape(-1), n_valid_t.reshape(-1),
            *act_tail,
            fxn=make_program_fxn(kn_kw, _mtp_qsa_kv_norm_rope_write_src(T, self.ring_slots, g.eps, kn_kw, has_active=has_act), T, 256, Estimates(ops=T * 2048, mem=T * 2048), arch=arch),
        )
        kr_upd = kv_outs[0].reshape(self.ring_slots, g.head_dim)
        vr_upd = kv_outs[1].reshape(self.ring_slots, g.head_dim)
        return R, xq_attn, inj_attn, kr_upd, vr_upd, emb

    def _kv_only_chunk(
        self, slot: _GPUMTPSeqSlot, R_bf16: np.ndarray, toks: np.ndarray, positions: np.ndarray
    ) -> None:
        n_valid = int(len(toks))
        assert 1 <= n_valid <= 8
        T_blk = 4 if n_valid <= 4 else 8
        g = self.geom
        key = (slot.slot_idx, T_blk)

        def _body_tensors(Rs: List[Tensor], ts: List[Tensor], ps: List[Tensor], ns: List[Tensor]) -> Tensor:
            embs: List[Tensor] = []
            tail: List[Tensor] = []
            k_res = []
            for r in range(self.tp_size):
                tb = self.gtt_cluster.bump_tag_uop(r)
                _, _, _, kr, vr, emb_r = self._front_on_rank(
                    r, slot, Rs[r], ts[r], ps[r], ns[r], tb, T_blk, in_u16=True, emb_call_id=120,
                )
                embs.append(emb_r)
                tail.extend([kr, vr, tb])
                k_res.append(kr)
            Tensor.realize(*(embs + tail))
            return k_res[0]

        if self.use_jit:
            if key not in self._jit_kv:
                hp_R = [_HostPinnedArray(dev, (T_blk, g.hc, g.n_embd), dtypes.uint16, np.uint16) for dev in self.devices]
                hp_t = [_HostPinnedArray(dev, (T_blk,), dtypes.int32, np.int32) for dev in self.devices]
                hp_p = [_HostPinnedArray(dev, (T_blk,), dtypes.int32, np.int32) for dev in self.devices]
                hp_n = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                for x in hp_R:
                    x.view.fill(0)
                self._kv_io[key] = {"R": hp_R, "t": hp_t, "p": hp_p, "n": hp_n, "_all": hp_R + hp_t + hp_p + hp_n}
                @TinyJit
                def _kv_jit():
                    return _body_tensors([x.tensor for x in hp_R], [x.tensor for x in hp_t], [x.tensor for x in hp_p], [x.tensor for x in hp_n])
                self._jit_kv[key] = _kv_jit
            kio = self._kv_io[key]
            nv_np = np.array([n_valid], dtype=np.int32)
            R_u16 = np.asarray(R_bf16, dtype=np.uint16).reshape(n_valid, g.hc, g.n_embd)
            for r in range(self.tp_size):
                np.copyto(kio["R"][r].view[:n_valid], R_u16)
                kio["t"][r].view[:n_valid] = toks
                kio["p"][r].view[:n_valid] = positions
                if n_valid < T_blk:
                    kio["t"][r].view[n_valid:] = 0
                    kio["p"][r].view[n_valid:] = 0
                kio["n"][r].write(nv_np)
            self._jit_kv[key]()
            for dev in self.devices:
                Device[dev].synchronize()
        else:
            R_u16 = np.asarray(R_bf16, dtype=np.uint16).reshape(n_valid, g.hc, g.n_embd)
            Rp = np.zeros((T_blk, g.hc, g.n_embd), dtype=np.uint16); Rp[:n_valid] = R_u16
            tp = np.zeros((T_blk,), dtype=np.int32); tp[:n_valid] = toks
            pp = np.zeros((T_blk,), dtype=np.int32); pp[:n_valid] = positions
            nv_np = np.array([n_valid], dtype=np.int32)
            R_devs = [Tensor(Rp, dtype=dtypes.uint16, device=dev) for dev in self.devices]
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
            self._kv_only_chunk(slot, R_bf16[c0:c1], toks_np[c0:c1], pos_np[c0:c1])
        self._kv_ms += (time.perf_counter() - t0) * 1000.0

    def _run_rollout_graph(
        self, slot: _GPUMTPSeqSlot, R_bf16: np.ndarray, anchor_token: int, start_cell: int
    ) -> Tuple[List[int], List[float]]:
        """Unroll all K speculative MTP steps in ONE 0-arg @TinyJit graph + GTT early stop."""
        g = self.geom
        H, hc = g.n_embd, g.hc
        K = self.max_draft_tokens
        dev0 = self.devices[0]
        R_in_u16 = np.ascontiguousarray(R_bf16, dtype=np.uint16).reshape(1, hc, H)
        tok_np = np.array([int(anchor_token)], dtype=np.int32)
        pos_np = np.array([int(start_cell)], dtype=np.int32)
        nv_np = np.array([1], dtype=np.int32)

        def _rollout_body(
            R0_devs: List[Tensor], t0_devs: List[Tensor], p0_devs: List[Tensor], nv_devs: List[Tensor],
            out_ot: Optional[_HostPinnedArray] = None,
            out_op: Optional[_HostPinnedArray] = None,
            out_cnt: Optional[_HostPinnedArray] = None,
        ):
            R_curs = list(R0_devs)
            tok_curs = list(t0_devs)
            pos_curs = list(p0_devs)
            act_curs: List[Optional[Tensor]] = [None] * self.tp_size
            kr_curs = list(slot.k_rings)
            vr_curs = list(slot.v_rings)
            tag_bufs = [self.gtt_cluster.bump_tag_uop(r) for r in range(self.tp_size)]

            step_toks_r0: List[Tensor] = []
            step_probs_r0: List[Tensor] = []
            step_acts_r0: List[Tensor] = []
            flat_out: List[Tensor] = []

            for j in range(K):
                # Allocate distinct GTT call_ids [130 .. 255]; bump tags cleanly if K > 30
                cid_base = 130 + 4 * (j % 30)
                if j > 0 and (j % 30) == 0:
                    tag_bufs = [self.gtt_cluster.bump_tag_uop(r) for r in range(self.tp_size)]

                emb_list: List[Tensor] = []
                bo_list: List[Tensor] = []
                ymoe_list: List[Tensor] = []
                R_next_list: List[Tensor] = []
                tok_next_list: List[Tensor] = []
                pos_next_list: List[Tensor] = []
                act_next_list: List[Tensor] = []
                step_t_ranks: List[Tensor] = []
                step_p_ranks: List[Tensor] = []

                for r in range(self.tp_size):
                    dev = self.devices[r]
                    arch = get_device_arch(dev)
                    w = self._weights[r]
                    mbox_dr = self.gtt_cluster.va_table("drafter_bf16", r)
                    act_r = act_curs[r]
                    has_act = act_r is not None
                    act_tail = [act_r.reshape(-1)] if act_r is not None else []
                    tb = tag_bufs[r]

                    R, xq_attn, inj_attn, kr_upd, vr_upd, emb_r = self._front_on_rank(
                        r, slot, R_curs[r], tok_curs[r], pos_curs[r], nv_devs[r], tb, 1,
                        k_ring_cur=kr_curs[r], v_ring_cur=vr_curs[r],
                        in_u16=(j == 0), emb_call_id=cid_base, active=act_r,
                    )
                    kr_curs[r] = kr_upd
                    vr_curs[r] = vr_upd
                    emb_list.append(emb_r)

                    q_full = self._call_q8_gemv_gated(w["q_proj"], xq_attn, self.n_head_local * 2 * g.head_dim, H, 1, active=act_r)
                    kn_q = f"mtp_qsplit_h{self.n_head_local}_a{int(has_act)}"
                    q_rot = Tensor.empty(self.n_head_local * g.head_dim, dtype=dtypes.float32, device=dev)
                    q_gate = Tensor.empty(self.n_head_local * g.head_dim, dtype=dtypes.float32, device=dev)
                    q_outs = q_rot.custom_kernel(
                        q_gate, q_full.reshape(-1), w["q_norm"].reshape(-1),
                        self.engine._cos_tab_dev[r].reshape(-1), self.engine._sin_tab_dev[r].reshape(-1), pos_curs[r].reshape(-1),
                        *act_tail,
                        fxn=make_program_fxn(kn_q, _mtp_qsa_q_split_norm_rope_src(self.n_head_local, g.eps, kn_q, has_active=has_act), self.n_head_local, 256, Estimates(ops=self.n_head_local * 2048, mem=self.n_head_local * 4096), arch=arch),
                    )
                    _, attn_q8 = mtp_window_qsa_attn(
                        q_outs[0].reshape(self.n_head_local, g.head_dim),
                        q_outs[1].reshape(self.n_head_local, g.head_dim),
                        kr_upd, vr_upd, pos_curs[r],
                        n_head_local=self.n_head_local, head_dim=g.head_dim, mtp_window=g.mtp_window,
                        active=act_r, return_q8_1=True,
                    )
                    bo_part = self._call_q8_gemv_gated(w["o_proj"], attn_q8, H, self.n_head_local * g.head_dim, 1, active=act_r)
                    bo = self._call_gtt_ar_gated(bo_part, mbox_dr, tb, 1, H, cid_base + 1, active=act_r) if self.tp_size == 2 else bo_part
                    bo_list.append(bo)

                    R, xn_mlp = self._add_or_write_hc_norm(R, bo, inj_attn, w["mlp_hc_norm"], 1, is_add_bc=False, active=act_r)
                    mixed_mlp, sh_q8_in, mxq, mxd, inj_mlp = self._hc_down_up_fast(
                        xn_mlp, w["mlp_hc_down"], w["mlp_hc_up"], w["mlp_hc_inj"], 1,
                        want_f32=True, want_q8_1=True, want_planar=True, active=act_r,
                    )
                    assert mixed_mlp is not None and sh_q8_in is not None and mxq is not None and mxd is not None and inj_mlp is not None

                    e_lo = r * (g.n_expert // self.tp_size)
                    e_hi = e_lo + (g.n_expert // self.tp_size)
                    kn_rl = f"mtp_rl_e{g.n_expert}_k{H}_a{int(has_act)}"
                    r_logs = Tensor.empty(g.n_expert, dtype=dtypes.float32, device=dev)
                    r_shl = Tensor.empty(1, dtype=dtypes.float32, device=dev)
                    rl_outs = r_logs.custom_kernel(
                        r_shl, mixed_mlp.reshape(-1), w["router_gate"].reshape(-1), w["shexp_gate"].reshape(-1), *act_tail,
                        fxn=make_program_fxn(kn_rl, _mtp_router_logits_sh_src(g.n_expert, H, kn_rl, has_active=has_act), g.n_expert + 1, 128, Estimates(ops=2 * (g.n_expert + 1) * H, mem=(g.n_expert + 1) * H * 4), arch=arch),
                    )
                    kn_rt = f"mtp_rtk_e{g.n_expert}_k{g.n_expert_used}_a{int(has_act)}"
                    t_idx = Tensor.empty(g.n_expert_used, dtype=dtypes.int32, device=dev)
                    t_w = Tensor.empty(g.n_expert_used, dtype=dtypes.float32, device=dev)
                    rt_outs = t_idx.custom_kernel(
                        t_w, rl_outs[0].reshape(-1), *act_tail,
                        fxn=make_program_fxn(kn_rt, _mtp_router_topk10_src(g.n_expert, g.n_expert_used, kn_rt, has_active=has_act), 1, 32, Estimates(ops=g.n_expert * 16, mem=g.n_expert * 4), arch=arch),
                    )

                    kn_shg = f"mtp_shg_f{self.n_ff_sh_local}_k{H}_a{int(has_act)}"
                    _rpw_shg = 16 if ((H // 32) % 16 == 0 and (H // 32) >= 16) else 8
                    sh_h = Tensor.empty(self.n_ff_sh_local, dtype=dtypes.float32, device=dev).custom_kernel(
                        w["sh_gate"].reshape(-1), w["sh_up"].reshape(-1), sh_q8_in.reshape(-1), *act_tail,
                        fxn=make_program_fxn(kn_shg, _mtp_shexp_gu_f32_src(H, self.n_ff_sh_local, kn_shg, has_active=has_act), (self.n_ff_sh_local + _rpw_shg - 1) // _rpw_shg, 256, Estimates(ops=4 * self.n_ff_sh_local * H, mem=2 * self.n_ff_sh_local * (H // 32) * 34), arch=arch),
                    )[0]
                    kn_shd = f"mtp_shd_f{self.n_ff_sh_local}_k{H}_a{int(has_act)}"
                    _rpw_shd = 32 if (self.n_ff_sh_local // 32) <= 20 else 16
                    sh_out = Tensor.empty(H, dtype=dtypes.float32, device=dev).custom_kernel(
                        w["sh_down"].reshape(-1), sh_h.reshape(-1), *act_tail,
                        fxn=make_program_fxn(kn_shd, _mtp_shexp_down_f32_src(H, self.n_ff_sh_local, kn_shd, has_active=has_act), (H + _rpw_shd - 1) // _rpw_shd, 256, Estimates(ops=2 * H * self.n_ff_sh_local, mem=H * (self.n_ff_sh_local // 32) * 34), arch=arch),
                    )[0]

                    kn_gu = f"mtp_s2f_gu_r{r}_a{int(has_act)}"
                    inter = Tensor.empty(g.n_expert_used * g.n_ff, dtype=dtypes.float32, device=dev).custom_kernel(
                        w["experts"].reshape(-1), mxq.reshape(-1), mxd.reshape(-1), rt_outs[0].reshape(-1), *act_tail,
                        fxn=make_program_fxn(kn_gu, _mtp_s2_q2_gu_ep2_fast_src(H, g.n_ff, g.n_expert_used, e_lo, e_hi, kn_gu, has_active=has_act), ((g.n_ff + 15) // 16, g.n_expert_used), 128, Estimates(ops=5 * 2 * g.n_ff * H * 2, mem=5 * 820000), arch=arch),
                    )[0].reshape(g.n_expert_used, g.n_ff)
                    iq, id_s = _call_quant_planar(inter, g.n_expert_used, g.n_ff, active=act_r)

                    kn_dn = f"mtp_s2f_dn_r{r}_a{int(has_act)}"
                    moe_part = Tensor.empty(H, dtype=dtypes.float32, device=dev).custom_kernel(
                        w["experts"].reshape(-1), iq.reshape(-1), id_s.reshape(-1),
                        rt_outs[0].reshape(-1), rt_outs[1].reshape(-1),
                        sh_out.reshape(-1), rl_outs[1].reshape(-1), *act_tail,
                        fxn=make_program_fxn(kn_dn, _mtp_s2_q2_down_ep2_fast_src(H, g.n_ff, g.n_expert_used, e_lo, e_hi, kn_dn, has_active=has_act), (H + 15) // 16, 128, Estimates(ops=5 * H * g.n_ff * 2, mem=5 * 450000), arch=arch),
                    )[0].reshape(1, H)
                    y_moe = self._call_gtt_ar_gated(moe_part, mbox_dr, tb, 1, H, cid_base + 2, active=act_r) if self.tp_size == 2 else moe_part
                    ymoe_list.append(y_moe)

                    R_out, xn_head = self._add_or_write_hc_norm(R, y_moe, inj_mlp, w["head_hc_norm"], 1, is_add_bc=False, active=act_r)
                    _, sh_q8, _, _, _ = self._hc_down_up_fast(
                        xn_head, w["head_hc_down"], w["head_hc_up"], None, 1,
                        want_f32=False, want_q8_1=True, want_planar=False, active=act_r,
                    )
                    assert sh_q8 is not None

                    v_loc = self.v_local_counts[r]
                    n_ch = (v_loc + 127) // 128
                    kn_l1 = f"mtp_lm_s1_v{v_loc}_k{H}_a{int(has_act)}"
                    cm = Tensor.empty(n_ch, dtype=dtypes.float32, device=dev)
                    cse = Tensor.empty(n_ch, dtype=dtypes.float32, device=dev)
                    cgid = Tensor.empty(n_ch, dtype=dtypes.int32, device=dev)
                    l1_outs = cm.custom_kernel(
                        cse, cgid,
                        self.engine._w_raw(r, "output.weight").reshape(-1),
                        sh_q8.reshape(-1),
                        self.local_row_ids[r].reshape(-1),
                        self.global_vocab_ids[r].reshape(-1),
                        *act_tail,
                        fxn=make_program_fxn(kn_l1, _mtp_lmhead_argmax_lse_stage1_src(v_loc, H, kn_l1, has_active=has_act), n_ch, 256, Estimates(ops=2 * v_loc * H, mem=v_loc * (H // 32) * 34), arch=arch),
                    )

                    is_last = (j == K - 1)
                    kn_l2 = f"mtp_lm_gtt_c{n_ch}_tp{self.tp_size}_s{j}_a{int(has_act)}"
                    ot_s = Tensor.empty(1, dtype=dtypes.int32, device=dev)
                    op_s = Tensor.empty(1, dtype=dtypes.float32, device=dev)
                    pn_s = Tensor.empty(1, dtype=dtypes.int32, device=dev)
                    an_s = Tensor.empty(1, dtype=dtypes.int32, device=dev)
                    l2_in = [l1_outs[0].reshape(-1), l1_outs[1].reshape(-1), l1_outs[2].reshape(-1), pos_curs[r].reshape(-1)]
                    if self.tp_size == 2:
                        l2_in.extend([mbox_dr.reshape(-1), tb.reshape(-1)])
                    l2_in.extend(act_tail)
                    l2_outs = ot_s.custom_kernel(
                        op_s, pn_s, an_s, *l2_in,
                        fxn=make_program_fxn(kn_l2, _mtp_lmhead_argmax_lse_gtt_merge_src(n_ch, self.tp_size, self.spec_min_p, is_last, cid_base + 3, kn_l2, has_active_in=has_act), 1, 256, Estimates(ops=n_ch * 16, mem=n_ch * 16), arch=arch),
                    )
                    R_next_list.append(R_out)
                    tok_next_list.append(l2_outs[0])
                    step_t_ranks.append(l2_outs[0])
                    step_p_ranks.append(l2_outs[1])
                    pos_next_list.append(l2_outs[2])
                    act_next_list.append(l2_outs[3])

                # Interleave ALL step j GTT checkpoints across rank 0 and rank 1
                flat_out.extend(emb_list)
                flat_out.extend([kr_curs[r] for r in range(self.tp_size)])
                flat_out.extend([vr_curs[r] for r in range(self.tp_size)])
                flat_out.extend(bo_list)
                flat_out.extend(ymoe_list)
                for r in range(self.tp_size):
                    flat_out.extend([step_t_ranks[r], step_p_ranks[r], pos_next_list[r], act_next_list[r], R_next_list[r]])

                step_toks_r0.append(step_t_ranks[0])
                step_probs_r0.append(step_p_ranks[0])
                if j < K - 1:
                    step_acts_r0.append(act_next_list[0])
                R_curs = R_next_list
                tok_curs = tok_next_list
                pos_curs = pos_next_list
                act_curs = list(act_next_list)

            for r in range(self.tp_size):
                flat_out.append(tag_bufs[r])

            arch0 = get_device_arch(dev0)
            pk_kn = f"mtp_pack_k{K}"
            pk_ot = Tensor.empty(K, dtype=dtypes.int32, device=dev0)
            pk_op = Tensor.empty(K, dtype=dtypes.float32, device=dev0)
            pk_cnt = Tensor.empty(1, dtype=dtypes.int32, device=dev0)
            pk_inputs: List[Tensor] = []
            for j in range(K):
                pk_inputs.extend([step_toks_r0[j].reshape(-1), step_probs_r0[j].reshape(-1)])
                if j < K - 1:
                    pk_inputs.append(step_acts_r0[j].reshape(-1))
            pk_outs = pk_ot.custom_kernel(
                pk_op, pk_cnt, *pk_inputs,
                fxn=make_program_fxn(pk_kn, _mtp_pack_rollout_outputs_src(K, pk_kn), 1, 32, Estimates(ops=K * 4, mem=K * 16), arch=arch0),
            )
            flat_out.extend([pk_outs[0], pk_outs[1], pk_outs[2]])
            if out_ot is not None and out_op is not None and out_cnt is not None:
                flat_out.append(out_ot.tensor.assign(pk_outs[0].reshape(out_ot.shape)))
                flat_out.append(out_op.tensor.assign(pk_outs[1].reshape(out_op.shape)))
                flat_out.append(out_cnt.tensor.assign(pk_outs[2].reshape(out_cnt.shape)))
            Tensor.realize(*flat_out)
            return pk_outs[0], pk_outs[1], pk_outs[2]

        if self.use_jit:
            if slot.slot_idx not in self._jit_propose:
                hp_R = [_HostPinnedArray(dev, (1, hc, H), dtypes.uint16, np.uint16) for dev in self.devices]
                hp_t = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_p = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_n = [_HostPinnedArray(dev, (1,), dtypes.int32, np.int32) for dev in self.devices]
                hp_ot = _HostPinnedArray(dev0, (K,), dtypes.int32, np.int32)
                hp_op = _HostPinnedArray(dev0, (K,), dtypes.float32, np.float32)
                hp_cnt = _HostPinnedArray(dev0, (1,), dtypes.int32, np.int32)
                self._prop_io[slot.slot_idx] = {
                    "R": hp_R, "t": hp_t, "p": hp_p, "n": hp_n,
                    "ot": hp_ot, "op": hp_op, "cnt": hp_cnt,
                    "_all": hp_R + hp_t + hp_p + hp_n + [hp_ot, hp_op, hp_cnt],
                }
                @TinyJit
                def _prop_jit():
                    return _rollout_body(
                        [x.tensor for x in hp_R], [x.tensor for x in hp_t],
                        [x.tensor for x in hp_p], [x.tensor for x in hp_n],
                        hp_ot, hp_op, hp_cnt,
                    )
                self._jit_propose[slot.slot_idx] = _prop_jit
            pio = self._prop_io[slot.slot_idx]
            for r in range(self.tp_size):
                pio["R"][r].write(R_in_u16)
                pio["t"][r].write(tok_np)
                pio["p"][r].write(pos_np)
                pio["n"][r].write(nv_np)
            self._jit_propose[slot.slot_idx]()
            for dev in self.devices:
                Device[dev].synchronize()
            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                rec = self.gtt_cluster.recover_after_error()
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedMTPDrafter.propose (recovered={rec})")
            cnt = max(1, min(K, int(pio["cnt"].view[0])))
            drafts = [int(t) for t in pio["ot"].view[:cnt]]
            probs = [float(p) for p in pio["op"].view[:cnt]]
            return drafts, probs
        else:
            R_devs = [Tensor(R_in_u16, dtype=dtypes.uint16, device=dev) for dev in self.devices]
            t_devs = [Tensor(tok_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            p_devs = [Tensor(pos_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            n_devs = [Tensor(nv_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(R_devs + t_devs + p_devs + n_devs))
            ot_t, op_t, cnt_t = _rollout_body(R_devs, t_devs, p_devs, n_devs)
            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                rec = self.gtt_cluster.recover_after_error()
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} inside GPUShardedMTPDrafter.propose (recovered={rec})")
            cnt = max(1, min(K, int(cnt_t.numpy()[0])))
            drafts = [int(t) for t in ot_t.numpy()[:cnt]]
            probs = [float(p) for p in op_t.numpy()[:cnt]]
            return drafts, probs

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

        drafts, probs = self._run_rollout_graph(slot, slot.pending_R_bf16, int(anchor_token), int(slot.pending_cell))
        slot.pending_written = True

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

        # Streamline commit: combine backfill + accepted tokens into ONE _kv_only_batch when needed!
        need_backfill = False
        anchor_tok = 0
        if not slot.pending_written and slot.pending_R_bf16 is not None and slot.pending_cell >= 0:
            eng_slot = self.engine._seq_slots.get(seq_id)
            if eng_slot is not None and base_cell < len(eng_slot.token_history):
                anchor_tok = int(eng_slot.token_history[base_cell])
                need_backfill = True

        if need_backfill and n_acc > 0:
            R_combo = np.concatenate([slot.pending_R_bf16[None, :, :], R_arr[:n_acc]], axis=0)
            toks_combo = [anchor_tok] + [int(t) for t in outcome.accepted_tokens[:n_acc]]
            self._kv_only_batch(slot, R_combo, toks_combo, slot.pending_cell)
        elif need_backfill:
            self._kv_only_batch(slot, slot.pending_R_bf16[None, :, :], [anchor_tok], slot.pending_cell)
        elif n_acc > 0:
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
        self._jit_propose.clear()
        self._jit_kv.clear()
        for io_m in (self._prop_io, self._kv_io):
            for entry in io_m.values():
                for obj in entry.get("_all", []):
                    obj.deallocate()
            io_m.clear()


def compile_all_gpu_drafter_kernels(
    *,
    arch: str = DEFAULT_ARCH,
    clang_path: Optional[str] = None,
    verify_tinygrad_llvm: bool = True,
) -> Dict[str, KernelInspection]:
    """Offline-compile & audit every gfx1100 kernel generator in gpu_drafters.py (0 GPU access)."""
    sources = {
        "gd_emb_q8": _embed_q8_lookup_src(8, 2560, 0, 124160, "gd_emb_q8", has_active=True),
        "gd_rnq_2560": _rmsnorm_quant_src(8, 2560, 1e-6, "gd_rnq_2560", out_f32=True, out_planar=True),
        "gd_rnq_10240_u16": _rmsnorm_quant_src(4, 10240, 1e-6, "gd_rnq_10240_u16", in_u16=True, out_f32=False, out_planar=False, out_q8_1=True, has_active=True),
        "gd_qp": _quant_act_planar_src(10, 640, "gd_qp", has_active=True),
        "df_swiglu_qs": _swiglu_quant_split_src(8, 3840, "df_swiglu_qs"),
        "df_dcpq": _df_dyn_conv_prep_quant_src(2560, 16, 8, "df_dcpq"),
        "df_dcfrq_mid": _df_dyn_conv_fin_rmsnorm_quant_src(2560, 16, 8, 1e-6, "df_dcfrq_mid"),
        "df_dcfrq_last": _df_dyn_conv_fin_rmsnorm_quant_src(2560, 16, 8, 1e-6, "df_dcfrq_last", offset_row=1, out_rows=7, want_h=False, want_xn=False, want_planar=True, want_q8_1=True),
        "df_qkv_snr": _df_qkv_split_norm_rope_src(8, 16, 4, 128, 1e-6, "df_qkv_snr"),
        "df_ctx_kvw": _df_ctx_kv_write_fused_src(8, 4, DFLASH2_RING_SLOTS, 1e-6, "df_ctx_kvw"),
        "df_lm_idx": _df_lm_head_q8_indexed_fast_src(68514, 2560, 7, "df_lm_idx"),
        "df_tk16_s1": _df_topk16_stage1_src(7, 68514, 64, "df_tk16_s1"),
        "df_tk16_merge": _df_topk16_gtt_merge_src(7, 64, 112, 2, "df_tk16_merge"),
        "mtp_abn": _mtp_add_or_write_hc_norm_src(1, 2560, 4, 1e-6, "mtp_abn", is_add_bc=True, has_active=True),
        "mtp_hwn": _mtp_add_or_write_hc_norm_src(1, 2560, 4, 1e-6, "mtp_hwn", is_add_bc=False, has_active=True),
        "mtp_hcd_f": _mtp_hc_bf16_down_fast_src(1, 2560, 4, 320, True, "mtp_hcd_f", has_active=True),
        "mtp_hcu_all": _mtp_hc_bf16_up_mix_fast_src(1, 2560, 4, 320, "mtp_hcu_all", want_f32=True, want_q8_1=True, want_planar=True, has_active=True),
        "mtp_q8g_t1": _mtp_q8_gemv_gated_src(6144, 2560, 1, "mtp_q8g_t1", has_active=True),
        "mtp_q8g_t32": _mtp_q8_gemv_gated_src(2560, 2560, 32, "mtp_q8g_t32", has_active=False),
        "mtp_ar_g": _mtp_gtt_allreduce_bf16_gated_src(1, 2560, 130, "mtp_ar_g", has_active=True),
        "mtp_kvw": _mtp_qsa_kv_norm_rope_write_src(1, 8256, 1e-6, "mtp_kvw", has_active=True),
        "mtp_qsplit": _mtp_qsa_q_split_norm_rope_src(12, 1e-6, "mtp_qsplit", has_active=True),
        "mtp_rl": _mtp_router_logits_sh_src(512, 2560, "mtp_rl", has_active=True),
        "mtp_rtk": _mtp_router_topk10_src(512, 10, "mtp_rtk", has_active=True),
        "mtp_shg": _mtp_shexp_gu_f32_src(2560, 320, "mtp_shg", has_active=True),
        "mtp_shd": _mtp_shexp_down_f32_src(2560, 320, "mtp_shd", has_active=True),
        "mtp_s2_gu": _mtp_s2_q2_gu_ep2_fast_src(2560, 640, 10, 0, 256, "mtp_s2_gu", has_active=True),
        "mtp_s2_dn": _mtp_s2_q2_down_ep2_fast_src(2560, 640, 10, 0, 256, "mtp_s2_dn", has_active=True),
        "mtp_lm_s1": _mtp_lmhead_argmax_lse_stage1_src(68514, 2560, "mtp_lm_s1", has_active=True),
        "mtp_lm_gtt": _mtp_lmhead_argmax_lse_gtt_merge_src(536, 2, 0.65, False, 133, "mtp_lm_gtt", has_active_in=True),
        "mtp_pack": _mtp_pack_rollout_outputs_src(7, "mtp_pack"),
    }
    res: Dict[str, KernelInspection] = {}
    for name, src in sources.items():
        ins = compile_and_inspect_gfx1100(src, name, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm)
        if (
            ins.scratch_bytes != 0
            or ins.uses_flat_scratch
            or ins.lds_bytes > 65536
            or not ins.rodata_kd_at_zero
            or (verify_tinygrad_llvm and not ins.tinygrad_llvm_ok)
        ):
            raise RuntimeError(f"Offline ISA audit failed for {name}: {ins}")
        res[name] = ins
    return res


__all__ = [
    "GPUShardedDFlash2Drafter",
    "GPUShardedMTPDrafter",
    "compile_all_gpu_drafter_kernels",
]

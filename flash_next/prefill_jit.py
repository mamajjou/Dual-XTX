"""Zero-schedule reusable-layer @TinyJit prefill executor for FlashNextEngine.

Eliminates per-chunk TinyGrad create_schedule + hcq_link overhead across all 48 layers by
capturing ONE reusable GDN+MoE @TinyJit (reused across all 36 GDN layers) and ONE reusable
QSA+MoE @TinyJit (reused across all 12 QSA layers), plus lightweight prologue, Layer-1 PLE,
optional DFlash2 tap, and epilogue @TinyJit graphs.

Layer weights and per-sequence KV / GDN / indexer buffers are passed as flat realized
Ops.BUFFER Tensor arguments (using sub-buffer offset views with ensure_allocated() -> 0 extra
weight VRAM) so TinyGrad HCQ2 patches only kernarg VAs between layers with ~0 ms schedule cost.
"""
from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, Device
from tinygrad.uop.ops import Ops, UOp

from flash_next.config import ModelConfig
from flash_next.engine import (
    FlashNextEngine,
    GFX_N_EMBD,
    SequenceSlotState,
    _HostPinnedArray,
    _df2_tap_mean_src,
    _gtt_tag_bump_src,
    _hc_init_r_src,
    _q8_0_emb_lookup_src,
    merge_topk_two_ranks,
    sample_from_topk,
)
from flash_next.kernels.compiler import Estimates, get_device_arch, make_program_fxn
from flash_next.kernels.gdn_kernels import gdn_chunk64_wy_prefill, gdn_pre_prefill
from flash_next.kernels.gtt_hc import (
    gtt_allreduce_q8_fd,
    gtt_allreduce_q8_hc_write_fd,
    gtt_allreduce_q8_pack,
    gtt_allreduce_q8_unpack_add,
    hc_read_prefill,
    hc_write_prefill,
    output_hc_collapse,
)
from flash_next.kernels.ple_kernels import ple_iq4nl_dequant, ple_iq4nl_dequant_and_forward
from flash_next.kernels.q8_linear import (
    lm_head_q8_argmax,
    lm_head_q8_topk,
    q8_wmma_prefill,
    q8_wmma_prefill_fused2,
    q8_wmma_prefill_fused3,
    quantize_f32_to_q8_1,
)
from flash_next.kernels.qsa_kernels import (
    IDX_BLOCK,
    qsa_indexer_append_bf16,
    qsa_indexer_bf16_wmma_topk,
    qsa_indexer_q_prep_bf16,
    qsa_paged_prefill_wmma,
    qsa_prep_and_append_k8v4,
    qsa_prep_and_append_t3tcq,
)
from flash_next.kernels.tq2_moe import router_topk_group, tq2_moe_prefill
from flash_next.loaders.gguf import ROLE_DOWN, ROLE_GATE
from flash_next.scheduler import PrefillResult, SamplingParams, StepControl


def _as_flat_realized(t: Tensor) -> Tuple[Tensor, Tuple[int, ...]]:
    """Return (1D Ops.BUFFER realized Tensor, original shape) with zero VRAM allocation.

    DeviceWeightShard and KV layer views wrap Buffer(..., base=arena, offset=rel_off)
    without calling ensure_allocated(). Calling ensure_allocated() on that sub-buffer
    sets storage = base + offset (0 bytes allocated) so TinyGrad @TinyJit sees a live
    realized Ops.BUFFER leaf and rebinds kernarg VAs across layers cleanly.
    """
    shape = tuple(int(s) for s in t.shape)
    base = t.uop.base
    if base.op is not Ops.BUFFER:
        t.realize()
        base = t.uop.base
    buf = base.buffer
    if not buf.is_allocated():
        buf.ensure_allocated()
    flat = t if (t.uop is base and len(shape) == 1) else Tensor(base)
    return flat, shape


def _index_prefix(t: Tensor, blocks: int) -> Tensor:
    """Expose the same realized prefix shape for short prompts on different slots."""
    flat, shape = _as_flat_realized(t)
    if blocks == shape[0]:
        return flat
    assert 0 < blocks < shape[0] and len(shape) == 2
    buf = flat.uop.buffer
    return Tensor(UOp.from_buffer(buf.view(blocks * shape[1], buf.dtype, 0).allocate()))


def _bump_tag_inplace(tb_flat: Tensor) -> Tensor:
    """JIT-safe monotonic increment of per-rank uint32[1] GTT tag counter."""
    dev = tb_flat.device
    if dev.startswith("AMD"):
        arch = get_device_arch(dev)
        src = _gtt_tag_bump_src("gtt_tag_bump")
        return tb_flat.custom_kernel(
            fxn=make_program_fxn("gtt_tag_bump", src, 1, 32, Estimates(ops=1, mem=8), arch),
        )[0]
    return tb_flat.assign(tb_flat + 1)


@dataclass
class _LayerWeightPack:
    """Pre-resolved flat Ops.BUFFER weights & shapes for one layer across all TP ranks."""

    layer_idx: int
    is_qsa: bool
    ordinal: int
    use_gu_had: bool
    use_d_had: bool
    flat_weights_per_rank: Tuple[Tuple[Tensor, ...], ...]
    shapes_per_rank: Tuple[Tuple[Tuple[int, ...], ...], ...]


# Empirically measured gfx1100 dual-7900XTX prefill bucket latencies (ms) for DP planner.
_BUCKET_COST_MS: Dict[int, float] = {
    1: 9.6,
    8: 20.8,
    32: 50.0,
    64: 66.0,
    128: 88.0,
    256: 126.0,
    512: 220.0,
    1024: 340.0,
    2048: 615.0,
}


def plan_prefill_buckets(
    total_tokens: int,
    canonical_buckets: Sequence[int],
    *,
    allow_decode_t8: bool = True,
    allow_padded_canonical: bool = True,
    can_pad8_tail: bool = False,
) -> List[Tuple[int, int]]:
    """Return optimal [(valid_len, exec_bucket), ...] schedule minimizing total GPU prefill latency."""
    T = int(total_tokens)
    if T <= 0:
        return []
    cb = tuple(sorted(set(int(b) for b in canonical_buckets), reverse=True))
    max_b = cb[0] if cb else 2048
    prefix: List[Tuple[int, int]] = []
    rem = T
    while rem > max_b * 2:
        prefix.append((max_b, max_b))
        rem -= max_b

    INF = 1e18
    dp_cost = [INF] * (rem + 1)
    dp_prev: List[Optional[Tuple[int, int, int]]] = [None] * (rem + 1)
    dp_cost[0] = 0.0

    exact_actions: List[Tuple[int, int, float]] = [(1, 1, _BUCKET_COST_MS[1])]
    if allow_decode_t8:
        exact_actions.append((8, 8, _BUCKET_COST_MS[8]))
    for b in cb:
        exact_actions.append((b, b, _BUCKET_COST_MS.get(b, float(b) * 0.35)))

    for n in range(1, rem + 1):
        best_c = INF
        best_step: Optional[Tuple[int, int, int]] = None
        for v, b, c in exact_actions:
            if v <= n:
                cand = dp_cost[n - v] + c
                if cand < best_c:
                    best_c = cand
                    best_step = (n - v, v, b)
        if allow_decode_t8 and can_pad8_tail and n == rem:
            for v in range(3, min(8, n + 1)):
                cand = dp_cost[n - v] + _BUCKET_COST_MS[8] + 0.5
                if cand < best_c:
                    best_c = cand
                    best_step = (n - v, v, 8)
        if allow_padded_canonical:
            for b in cb:
                if b < 17:
                    continue
                b_cost = _BUCKET_COST_MS.get(b, float(b) * 0.35)
                if 17 <= n < b:
                    if b_cost < best_c:
                        best_c = b_cost
                        best_step = (0, n, b)
                elif n >= b and n == rem:
                    lo_prev = max(0, n - (b - 1))
                    hi_prev = n - 17
                    for prev in range(lo_prev, hi_prev + 1):
                        cand = dp_cost[prev] + b_cost
                        if cand < best_c:
                            best_c = cand
                            best_step = (prev, n - prev, b)
        dp_cost[n] = best_c
        dp_prev[n] = best_step

    tail_plan: List[Tuple[int, int]] = []
    cur = rem
    while cur > 0:
        step = dp_prev[cur]
        assert step is not None
        prev, v, b = step
        tail_plan.append((v, b))
        cur = prev
    tail_plan.sort(key=lambda x: (0 if x[0] == x[1] else 1, -x[0]))
    return prefix + tail_plan


def _gather_hc_row(r_work: Tensor, n_valid_dev: Tensor, T: int, hc: int, n_embd: int, r_bf16: bool) -> Tensor:
    """Extract single row `r_work[n_valid - 1]` as contiguous (1, hc, n_embd) on GPU (0 host sync)."""
    row_elems = hc * n_embd
    dev = r_work.device
    arch = get_device_arch(dev)
    if r_bf16:
        assert row_elems % 2 == 0
        n_u32 = row_elems // 2
        kname = f"gather_hc_row_bf16_t{T}_e{row_elems}"
        out = Tensor.empty(row_elems, dtype=dtypes.uint16, device=dev)
        ksrc = f"""typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void {kname}(u32* __restrict__ dst, const u32* __restrict__ src, const i32* __restrict__ n_valid_dev) {{
  const u32 i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
  if (i >= {n_u32}u) return;
  i32 nv = n_valid_dev[0];
  if (nv < 1) nv = 1;
  if (nv > {T}) nv = {T};
  dst[i] = src[(u64)(nv - 1) * {n_u32}ull + (u64)i];
}}
"""
        prog = make_program_fxn(kname, ksrc, (n_u32 + 255) // 256, 256, Estimates(ops=n_u32, mem=row_elems * 4), arch=arch)
        return out.custom_kernel(r_work.reshape(-1), n_valid_dev.reshape(-1), fxn=prog)[0].reshape(1, hc, n_embd)
    else:
        n_u32 = row_elems
        kname = f"gather_hc_row_f32_t{T}_e{row_elems}"
        out = Tensor.empty(row_elems, dtype=dtypes.float32, device=dev)
        ksrc = f"""typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void {kname}(u32* __restrict__ dst, const u32* __restrict__ src, const i32* __restrict__ n_valid_dev) {{
  const u32 i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
  if (i >= {n_u32}u) return;
  i32 nv = n_valid_dev[0];
  if (nv < 1) nv = 1;
  if (nv > {T}) nv = {T};
  dst[i] = src[(u64)(nv - 1) * {n_u32}ull + (u64)i];
}}
"""
        prog = make_program_fxn(kname, ksrc, (n_u32 + 255) // 256, 256, Estimates(ops=n_u32, mem=row_elems * 8), arch=arch)
        return out.custom_kernel(r_work.reshape(-1), n_valid_dev.reshape(-1), fxn=prog)[0].reshape(1, hc, n_embd)


class _PinOrDeviceBuffer:
    """Host-pinned buffer on AMD (zero-copy CPU<->GPU), plain device Tensor fallback on CPU."""

    def __init__(self, device: str, shape: Tuple[int, ...], tg_dtype: Any, np_dtype: Any, use_pinned: bool) -> None:
        self.shape = tuple(int(s) for s in shape)
        self.np_dtype = np.dtype(np_dtype)
        self.numel = int(math.prod(self.shape))
        self._hp: Optional[_HostPinnedArray] = None
        if use_pinned and device.startswith("AMD"):
            self._hp = _HostPinnedArray(device, self.shape, tg_dtype, np_dtype)
            self.flat, _ = _as_flat_realized(self._hp.tensor)
        else:
            t = Tensor.zeros(self.numel, dtype=tg_dtype, device=device).realize()
            self.flat, _ = _as_flat_realized(t)

    def write(self, arr: np.ndarray) -> None:
        src = np.asarray(arr, dtype=self.np_dtype).reshape(self.shape)
        if self._hp is not None:
            self._hp.write(src)
        else:
            self.flat.assign(Tensor(src.reshape(-1), dtype=self.flat.dtype, device=self.flat.device)).realize()

    def read_copy(self) -> np.ndarray:
        if self._hp is not None:
            return self._hp.read_copy()
        return self.flat.numpy().reshape(self.shape).copy()

    def deallocate(self) -> None:
        if self._hp is not None:
            self._hp.deallocate()
            self._hp = None


class PrefillJitExecutor:
    """Reusable-layer @TinyJit prefill executor eliminating 48-layer schedule overhead."""

    def __init__(self, engine: FlashNextEngine, *, use_pinned_io: bool = True, max_chunk_t: int = 2048) -> None:
        self.engine = engine
        self.use_pinned_io = bool(use_pinned_io)
        self.max_chunk_t = int(max_chunk_t)
        self._gfx1100_ready = (
            engine.mode == "gfx1100"
            and engine.device_shards is not None
            and engine.kv_backing is not None
            and engine.gtt_cluster is not None
        )

        self._layer_packs: List[_LayerWeightPack] = []
        self._emb_weights: List[Tuple[Tensor, Tuple[int, ...]]] = []
        self._ple_weights: List[Dict[str, Tuple[Tensor, Tuple[int, ...]]]] = []
        self._out_weights: List[Dict[str, Tuple[Tensor, Tuple[int, ...]]]] = []
        self._kv_layers: List[List[Tensor]] = []

        # Cached reusable @TinyJit runners & pre-allocated reusable buffers
        self._prologue_jits: Dict[Any, Any] = {}
        self._ple_jits: Dict[Any, Any] = {}
        self._gdn_jits: Dict[Any, Any] = {}
        self._qsa_jits: Dict[Any, Any] = {}
        self._tap_jits: Dict[Any, Any] = {}
        self._epilogue_jits: Dict[Any, Any] = {}

        self._r_work: Dict[Tuple[int, bool], Tuple[List[Tensor], List[Tensor]]] = {}
        self._io_cache: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        self._tap_bufs: Dict[Tuple[int, int], List[Tensor]] = {}
        self._ensured_slots: set[int] = set()

        self._prefill_jit_calls = 0
        self._prefill_jit_ms = 0.0

        if self._gfx1100_ready:
            self._index_static_weights()

    def _index_static_weights(self) -> None:
        eng = self.engine
        c = eng.model_cfg
        tp = eng.tp_size

        # Ensure constant aux buffers are realized flat/allocated once
        for container in (
            eng._cos_tab_dev,
            eng._sin_tab_dev,
            eng._had_signs_embd_dev,
            eng._had_signs_ff_dev,
            eng._ple_conv_f16_dev,
        ):
            items = container.values() if isinstance(container, dict) else container
            for t in items:
                if t is not None:
                    t.uop.base.buffer.ensure_allocated()
        for r in range(tp):
            eng.gtt_cluster.tag_buf(r).uop.base.buffer.ensure_allocated()
            eng.gtt_cluster.err_dev(r).uop.base.buffer.ensure_allocated()
            if tp == 2:
                eng.gtt_cluster.va_table("prefill_q8_0", r).uop.base.buffer.ensure_allocated()
                eng.gtt_cluster.va_table("prefill_q8_1", r).uop.base.buffer.ensure_allocated()
                eng.gtt_cluster.va_table("lm_head", r).uop.base.buffer.ensure_allocated()

        # Embedding, PLE (layer 1), output collapse + LM head
        ple_p = f"blk.{c.ple_layer}"
        for r in range(tp):
            self._emb_weights.append(_as_flat_realized(eng._w_raw(r, "token_embd.weight")))
            self._ple_weights.append({
                "ple_key": _as_flat_realized(eng._w_raw(r, f"{ple_p}.ple_key.weight")),
                "ple_value": _as_flat_realized(eng._w_raw(r, f"{ple_p}.ple_value.weight")),
                "ple_norm_key": _as_flat_realized(eng._w_tensor(r, f"{ple_p}.ple_norm_key.weight")),
                "ple_norm_query": _as_flat_realized(eng._w_tensor(r, f"{ple_p}.ple_norm_query.weight")),
                "ple_norm_conv": _as_flat_realized(eng._w_tensor(r, f"{ple_p}.ple_norm_conv.weight")),
            })
            self._out_weights.append({
                "hc_norm": _as_flat_realized(eng._w_tensor(r, "output_hc_norm.weight")),
                "hc_down": _as_flat_realized(eng._w_raw(r, "output_hc_down.weight")),
                "hc_up": _as_flat_realized(eng._w_raw(r, "output_hc_up.weight")),
                "output": _as_flat_realized(eng._w_raw(r, "output.weight")),
            })
            kv_r: List[Tensor] = []
            for q_ord in range(c.n_qsa_layers):
                kvt, _ = _as_flat_realized(eng.kv_backing.kv_layer_tensor(r, q_ord))
                kv_r.append(kvt)
            self._kv_layers.append(kv_r)

        # Layer weights (0..n_layers-1)
        for l in range(c.n_layers):
            p = f"blk.{l}"
            is_q = c.is_qsa(l)
            ord_idx = c.qsa_ordinal(l) if is_q else c.gdn_ordinal(l)
            use_gu = eng.hadamard is None or eng.hadamard.uses_hadamard(l, ROLE_GATE)
            use_d = eng.hadamard is None or eng.hadamard.uses_hadamard(l, ROLE_DOWN)
            w_ranks: List[Tuple[Tensor, ...]] = []
            s_ranks: List[Tuple[Tuple[int, ...], ...]] = []
            for r in range(tp):
                items: List[Tuple[Tensor, Tuple[int, ...]]] = [
                    _as_flat_realized(eng._w_tensor(r, f"{p}.hc_attn_norm.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.hc_attn_down.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.hc_attn_up.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.hc_attn_inject.weight")),
                ]
                if is_q:
                    items.extend([
                        _as_flat_realized(eng._w_raw(r, f"{p}.attn_q.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.attn_k.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.attn_v.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.attn_output.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.attn_q_norm.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.attn_k_norm.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.indexer.k_proj.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.indexer.q_proj.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.indexer.k_norm.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.indexer.q_norm.weight")),
                    ])
                else:
                    items.extend([
                        _as_flat_realized(eng._w_raw(r, f"{p}.attn_qkv.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.attn_gate.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.ssm_alpha.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.ssm_beta.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.ssm_conv1d.weight")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.ssm_dt.bias")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.ssm_a")),
                        _as_flat_realized(eng._w_tensor(r, f"{p}.ssm_norm.weight")),
                        _as_flat_realized(eng._w_raw(r, f"{p}.ssm_out.weight")),
                    ])
                items.extend([
                    _as_flat_realized(eng._w_tensor(r, f"{p}.hc_ffn_norm.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.hc_ffn_down.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.hc_ffn_up.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.hc_ffn_inject.weight")),
                    _as_flat_realized(eng._w_tensor(r, f"{p}.ffn_gate_inp.weight")),
                    _as_flat_realized(eng._w_tensor(r, f"{p}.ffn_gate_inp_shexp.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.ffn_gate_shexp.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.ffn_up_shexp.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.ffn_down_shexp.weight")),
                    _as_flat_realized(eng._w_raw(r, f"{p}.experts_tq2_t")),
                ])
                w_ranks.append(tuple(t for t, _ in items))
                s_ranks.append(tuple(s for _, s in items))
            self._layer_packs.append(_LayerWeightPack(
                layer_idx=l, is_qsa=is_q, ordinal=ord_idx,
                use_gu_had=use_gu, use_d_had=use_d,
                flat_weights_per_rank=tuple(w_ranks),
                shapes_per_rank=tuple(s_ranks),
            ))

    def _ensure_slot_allocated(self, slot: SequenceSlotState) -> None:
        if slot.slot_idx in self._ensured_slots:
            return
        for r in range(self.engine.tp_size):
            for t in (
                slot.gdn_states[r]
                + slot.gdn_conv_states[r]
                + [slot.ple_hist[r], slot.page_table_dev[r]]
                + slot.idx_pooled_bf16[r]
                + slot.idx_tail[r]
                + slot.idx_dead[r]
            ):
                t.uop.base.buffer.ensure_allocated()
        self._ensured_slots.add(slot.slot_idx)

    def _get_r_work(self, T: int, r_bf16: bool) -> Tuple[List[Tensor], List[Tensor]]:
        key = (T, r_bf16)
        if key not in self._r_work:
            c = self.engine.model_cfg
            r_dt = dtypes.uint16 if r_bf16 else dtypes.float32
            n_elems = T * c.hc * c.n_embd
            if T < self.max_chunk_t:
                base0, base1 = self._get_r_work(self.max_chunk_t, r_bf16)
                buf0 = [
                    Tensor(UOp.from_buffer(Buffer(d, n_elems, r_dt, base=b.uop.buffer, offset=0)))
                    for d, b in zip(self.engine.devices, base0)
                ]
                buf1 = [
                    Tensor(UOp.from_buffer(Buffer(d, n_elems, r_dt, base=b.uop.buffer, offset=0)))
                    for d, b in zip(self.engine.devices, base1)
                ]
            else:
                buf0 = [
                    Tensor.zeros(n_elems, dtype=r_dt, device=d).realize()
                    for d in self.engine.devices
                ]
                buf1 = [
                    Tensor.zeros(n_elems, dtype=r_dt, device=d).realize()
                    for d in self.engine.devices
                ]
            self._r_work[key] = (buf0, buf1)
        return self._r_work[key]

    def _get_io_buffers(
        self, T: int, greedy_lm: bool, need_taps: bool, cap_r_fin: bool, *, last_hidden_only: bool = False
    ) -> Dict[str, Any]:
        c = self.engine.model_cfg
        r_bf16 = self.engine.cfg.hw.use_bf16_residual
        lh_rows = 1 if (last_hidden_only and not cap_r_fin) else T
        key = (T, int(greedy_lm), int(need_taps), int(cap_r_fin), lh_rows)
        if key not in self._io_cache:
            k_lm = 1 if greedy_lm else 64
            tp = self.engine.tp_size
            devs = self.engine.devices
            pin = self.use_pinned_io
            toks = [_PinOrDeviceBuffer(devs[r], (T,), dtypes.int32, np.int32, pin) for r in range(tp)]
            pos = [_PinOrDeviceBuffer(devs[r], (T,), dtypes.int32, np.int32, pin) for r in range(tp)]
            seq = [_PinOrDeviceBuffer(devs[r], (T,), dtypes.int32, np.int32, pin) for r in range(tp)]
            for s in seq:
                s.write(np.zeros((T,), dtype=np.int32))
            ple = [_PinOrDeviceBuffer(devs[r], (T, c.ple_n_heads, c.ple_row_bytes_iq4nl), dtypes.uint8, np.uint8, pin) for r in range(tp)]
            total_blks = [_PinOrDeviceBuffer(devs[r], (1,), dtypes.int32, np.int32, pin) for r in range(tp)]
            n_valid_b = [_PinOrDeviceBuffer(devs[r], (1,), dtypes.int32, np.int32, pin) for r in range(tp)]
            lm_v = [_PinOrDeviceBuffer(devs[r], (1 if T > 1 else T, k_lm), dtypes.float32, np.float32, pin) for r in range(tp)]
            lm_i = [_PinOrDeviceBuffer(devs[r], (1 if T > 1 else T, k_lm), dtypes.int32, np.int32, pin) for r in range(tp)]
            lh = _PinOrDeviceBuffer(devs[0], (lh_rows, c.n_embd), dtypes.float32, np.float32, pin)
            r_np_dt = np.uint16 if r_bf16 else np.float32
            r_tg_dt = dtypes.uint16 if r_bf16 else dtypes.float32
            rfin = _PinOrDeviceBuffer(devs[0], (T, c.hc, c.n_embd), r_tg_dt, r_np_dt, pin) if cap_r_fin else None
            self._io_cache[key] = {
                "toks": toks, "pos": pos, "seq": seq, "ple": ple, "total_blks": total_blks, "n_valid": n_valid_b,
                "lm_v": lm_v, "lm_i": lm_i, "lh": lh, "rfin": rfin,
            }
        return self._io_cache[key]

    def _get_tap_bufs(self, T: int, n_taps: int) -> List[Tensor]:
        key = (T, n_taps)
        if key not in self._tap_bufs:
            dev0 = self.engine.devices[0]
            c = self.engine.model_cfg
            n_elems = T * c.n_embd
            if T < self.max_chunk_t:
                base_taps = self._get_tap_bufs(self.max_chunk_t, n_taps)
                self._tap_bufs[key] = [
                    Tensor(UOp.from_buffer(Buffer(dev0, n_elems, dtypes.float32, base=b.uop.buffer, offset=0)))
                    for b in base_taps
                ]
            else:
                self._tap_bufs[key] = [
                    Tensor.zeros(n_elems, dtype=dtypes.float32, device=dev0).realize()
                    for _ in range(n_taps)
                ]
        return self._tap_bufs[key]

    def _get_prologue_jit(self, T: int, has_mm: bool) -> Any:
        key = (T, int(has_mm))
        if key in self._prologue_jits:
            return self._prologue_jits[key]

        eng = self.engine
        c = eng.model_cfg
        tp = eng.tp_size
        use_ar = tp == 2
        r_bf16 = eng.cfg.hw.use_bf16_residual
        devs = eng.devices
        arches = [get_device_arch(d) for d in devs]
        v_locals = [eng.specs[r].vocab_hi - eng.specs[r].vocab_lo for r in range(tp)]
        v_los = [eng.specs[r].vocab_lo for r in range(tp)]

        def _body(*args: Tensor) -> None:
            # args: per rank (r_work, emb_w, toks[, mbox_pf, tag_buf][, mm_emb])
            stride = (5 if use_ar else 3) + (1 if has_mm else 0)
            per_rank_outs: List[List[Tensor]] = []
            for r in range(tp):
                off = r * stride
                r_work, emb_w, toks = args[off : off + 3]
                idx = off + 3
                if use_ar:
                    mbox_pf, tag_b = args[idx], args[idx + 1]
                    idx += 2
                else:
                    mbox_pf, tag_b = None, None
                mm_e = args[idx] if has_mm else None

                tb = _bump_tag_inplace(tag_b) if (use_ar and tag_b is not None) else None
                emb_local = Tensor.empty(T * c.n_embd, dtype=dtypes.float32, device=devs[r])
                emb_kname = f"q8_0_emb_lookup_t{T}_v0_{v_los[r]}"
                emb_local = emb_local.custom_kernel(
                    emb_w, toks,
                    fxn=make_program_fxn(
                        emb_kname,
                        _q8_0_emb_lookup_src(T, c.n_embd, v_los[r], v_locals[r], name=emb_kname),
                        T * ((c.n_embd + 255) // 256), 256,
                        Estimates(ops=T * c.n_embd * 2, mem=T * (c.n_embd // 32) * 34),
                        arches[r],
                    ),
                )[0].reshape(T, c.n_embd)
                if use_ar and mbox_pf is not None and tb is not None:
                    # Use call_id=1 -> set=0 so Layer 0's AR#1 (call_id=0 -> set=1) strictly alternates!
                    if T >= 32:
                        emb = gtt_allreduce_q8_fd(emb_local, mbox_pf, tb, T, c.n_embd, call_id=1)
                    else:
                        pk = gtt_allreduce_q8_pack(emb_local, mbox_pf, tb, T, c.n_embd, call_id=1)
                        emb = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tb, T, c.n_embd, call_id=1)
                else:
                    emb = emb_local
                if mm_e is not None:
                    emb = emb + mm_e.reshape(T, c.n_embd)

                hc_init_name = f"hc_init_r_t{T}_{'bf16' if r_bf16 else 'f32'}"
                r_upd = r_work.custom_kernel(
                    emb.reshape(-1),
                    fxn=make_program_fxn(
                        hc_init_name,
                        _hc_init_r_src(T, r_bf16=r_bf16, name=hc_init_name),
                        (T * c.n_embd + 255) // 256, 256,
                        Estimates(ops=T * c.hc_dim, mem=T * c.hc_dim * (2 if r_bf16 else 4)),
                        arches[r],
                    ),
                )[0]
                r_outs = [r_upd]
                if tb is not None:
                    r_outs.append(tb)
                per_rank_outs.append(r_outs)
            outs = [t for group in zip(*per_rank_outs) for t in group] if len(per_rank_outs) > 1 else per_rank_outs[0]
            Tensor.realize(*outs)

        self._prologue_jits[key] = TinyJit(_body)
        return self._prologue_jits[key]

    def _get_ple_jit(self, T: int) -> Any:
        if T in self._ple_jits:
            return self._ple_jits[T]

        eng = self.engine
        c = eng.model_cfg
        tp = eng.tp_size
        r_bf16 = eng.cfg.hw.use_bf16_residual
        s_pk = self._ple_weights[0]["ple_key"][1]
        s_pv = self._ple_weights[0]["ple_value"][1]
        s_nk = self._ple_weights[0]["ple_norm_key"][1]
        s_nq = self._ple_weights[0]["ple_norm_query"][1]
        s_nc = self._ple_weights[0]["ple_norm_conv"][1]

        def _body(*args: Tensor) -> None:
            # args: per rank (r_work, ple_raw, ple_hist, n_valid_d, w_pk, w_pv, w_nk, w_nq, w_nc)
            outs: List[Tensor] = []
            for r in range(tp):
                off = r * 9
                r_work, ple_raw, ple_hist, n_valid_d, w_pk, w_pv, w_nk, w_nq, w_nc = args[off : off + 9]
                r_mat = r_work.reshape(T, c.hc, c.n_embd)
                r_f32 = r_mat.bitcast(dtypes.bfloat16).cast(dtypes.float32).contiguous() if r_bf16 else r_mat
                ple_emb_f32 = ple_iq4nl_dequant(ple_raw.reshape(T, c.ple_n_heads, c.ple_row_bytes_iq4nl))
                ple_q8 = quantize_f32_to_q8_1(ple_emb_f32, T, c.n_embd)
                proj_k, proj_v = q8_wmma_prefill_fused2(
                    w_pk.reshape(s_pk), w_pv.reshape(s_pv), ple_q8, c.hc_dim, c.n_embd, c.n_embd, T
                )
                r_ple, hist_new, _ = ple_iq4nl_dequant_and_forward(
                    r_f32.reshape(T, c.hc_dim),
                    ple_hist.reshape(c.hc_dim, c.ple_hist_rows),
                    w_nk.reshape(s_nk),
                    w_nq.reshape(s_nq),
                    w_nc.reshape(s_nc),
                    eng._ple_conv_f16_dev[r],
                    proj_key=proj_k,
                    proj_value=proj_v,
                    eps=c.rms_eps,
                    is_prefill=True,
                    emit_snap=False,
                    n_valid_dev=n_valid_d,
                )
                hist_upd = ple_hist.assign(hist_new.reshape(-1))
                r_src = (
                    r_ple.cast(dtypes.bfloat16).bitcast(dtypes.uint16).reshape(-1)
                    if r_bf16
                    else r_ple.reshape(-1)
                )
                r_upd = r_work.assign(r_src)
                outs.append(hist_upd)
                outs.append(r_upd)
            Tensor.realize(*outs)

        self._ple_jits[T] = TinyJit(_body)
        return self._ple_jits[T]

    @staticmethod
    def _proj_shexp_gu(
        w_sh_g: Tensor, w_sh_u: Tensor, xq_ffn: Tensor, n_ff_sh_l: int, k: int, T: int
    ) -> Tuple[Tensor, Tensor]:
        return q8_wmma_prefill_fused2(w_sh_g, w_sh_u, xq_ffn, n_ff_sh_l, n_ff_sh_l, k, T)

    @staticmethod
    def _proj_qsa_qkv(
        w_q: Tensor, w_k: Tensor, w_v: Tensor, xq_attn: Tensor, n_q: int, n_kv: int, k: int, T: int
    ) -> Tuple[Tensor, Tensor, Tensor]:
        return q8_wmma_prefill_fused3(w_q, w_k, w_v, xq_attn, n_q, n_kv, n_kv, k, T)

    @staticmethod
    def _proj_gdn_inputs(
        w_qkv: Tensor,
        w_z: Tensor,
        w_alpha: Tensor,
        w_beta: Tensor,
        xq_attn: Tensor,
        c_local: int,
        v_local_dim: int,
        h_v_l: int,
        k: int,
        T: int,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        qkv, z_raw = q8_wmma_prefill_fused2(w_qkv, w_z, xq_attn, c_local, v_local_dim, k, T)
        alpha_raw, beta_raw = q8_wmma_prefill_fused2(w_alpha, w_beta, xq_attn, h_v_l, h_v_l, k, T)
        return qkv, z_raw, alpha_raw, beta_raw

    def _run_hc_ffn_moe_tail(
        self,
        r: int,
        T: int,
        r_mid: Tensor,
        inj_attn: Tensor,
        w_ffn_norm: Tensor,
        w_ffn_dn: Tensor,
        w_ffn_up: Tensor,
        w_ffn_inj: Tensor,
        w_gate_inp: Tensor,
        w_gate_sh: Tensor,
        w_sh_g: Tensor,
        w_sh_u: Tensor,
        w_sh_d: Tensor,
        w_exps: Tensor,
        mbox_pf: Optional[Tensor],
        tb: Optional[Tensor],
        *,
        use_gu_had: bool,
        use_d_had: bool,
    ) -> Tensor:
        eng = self.engine
        c = eng.model_cfg
        spec = eng.specs[r]
        n_ff_sh_l = spec.shexp_hi - spec.shexp_lo
        r_bf16 = eng.cfg.hw.use_bf16_residual
        use_ar = eng.tp_size == 2

        mixed_ffn, inj_ffn, xq_ffn = hc_read_prefill(
            r_mid, w_ffn_norm, w_ffn_dn, w_ffn_up, T,
            w_inj=w_ffn_inj, r_bf16=r_bf16, emit_q8=True, eps=c.rms_eps,
        )
        route = router_topk_group(
            mixed_ffn, w_gate_inp, T,
            e_start=spec.expert_lo,
            n_local_experts=spec.expert_hi - spec.expert_lo,
            w_sh_gate=w_gate_sh,
            top_k=int(self.engine.cfg.moe_top_k),
            k_train=int(c.n_expert_used),
            norm_calibration=str(self.engine.cfg.moe_topk_norm_calibration),
        )
        sh_g, sh_u = self._proj_shexp_gu(w_sh_g, w_sh_u, xq_ffn, n_ff_sh_l, c.n_embd, T)
        sh_h = (sh_g.silu() * sh_u).contiguous()
        sh_hq = quantize_f32_to_q8_1(sh_h, T, n_ff_sh_l)
        shexp_local = q8_wmma_prefill(w_sh_d, sh_hq, c.n_embd, n_ff_sh_l, T)

        gu_signs = eng._had_signs_embd_dev[r] if (use_gu_had and r < len(eng._had_signs_embd_dev)) else None
        d_signs = eng._had_signs_ff_dev[r] if (use_d_had and r < len(eng._had_signs_ff_dev)) else None
        moe_local = tq2_moe_prefill(
            mixed_ffn, w_exps, route, T,
            gu_signs=gu_signs, d_signs=d_signs,
            shexp_out=shexp_local, sh_logit=route["sh_logit"],
        )
        if use_ar and mbox_pf is not None and tb is not None:
            if T >= 32:
                return gtt_allreduce_q8_hc_write_fd(
                    r_mid, moe_local, inj_ffn, mbox_pf, tb, T, call_id=1, r_bf16=r_bf16,
                )
            pk = gtt_allreduce_q8_pack(moe_local, mbox_pf, tb, T, c.n_embd, call_id=1)
            moe_sum = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tb, T, c.n_embd, call_id=1)
        else:
            moe_sum = moe_local
        return hc_write_prefill(r_mid, moe_sum, inj_ffn, T, r_bf16=r_bf16)

    def _sync_and_free_cache(self) -> None:
        for d in self.engine.devices:
            Device[d].synchronize()
        gc.collect()
        for d in self.engine.devices:
            alloc = getattr(Device[d], "allocator", None)
            if alloc is not None and hasattr(alloc, "free_cache"):
                alloc.free_cache()

    def _get_gdn_jit(
        self, T: int, use_gu_had: bool, use_d_had: bool, sample_pack: _LayerWeightPack, *, parity: int = 0
    ) -> Any:
        p_idx = int(parity) & 1
        key = (T, int(use_gu_had), int(use_d_had), p_idx)
        if key in self._gdn_jits:
            return self._gdn_jits[key]
        self._sync_and_free_cache()

        eng = self.engine
        c = eng.model_cfg
        tp = eng.tp_size
        use_ar = tp == 2
        r_bf16 = eng.cfg.hw.use_bf16_residual
        shapes_r = sample_pack.shapes_per_rank

        def _body(*args: Tensor) -> None:
            # Per rank: 7 (if tp==2) or 5 (if tp==1) dynamic (r_in, r_out, ..., n_valid_d) + 23 weights
            dyn_n = 7 if use_ar else 5
            stride = dyn_n + 23
            per_rank_outs: List[List[Tensor]] = []
            for r in range(tp):
                spec = eng.specs[r]
                h_k_l = len(spec.gdn_k_heads)
                h_v_l = len(spec.gdn_v_heads)
                c_local = (2 * h_k_l + h_v_l) * c.ssm_state_size
                v_local_dim = h_v_l * c.ssm_state_size

                off = r * stride
                if use_ar:
                    r_in, r_out, mbox_pf, tag_b, gdn_st, gdn_cv, n_valid_d = args[off : off + 7]
                    tb = _bump_tag_inplace(tag_b)
                else:
                    r_in, r_out, gdn_st, gdn_cv, n_valid_d = args[off : off + 5]
                    mbox_pf, tb = None, None
                ws = args[off + dyn_n : off + stride]
                sh = shapes_r[r]

                r_in_mat = r_in.reshape(T, c.hc, c.n_embd)
                mixed_attn, inj_attn, xq_attn = hc_read_prefill(
                    r_in_mat, ws[0].reshape(sh[0]), ws[1], ws[2], T,
                    w_inj=ws[3], r_bf16=r_bf16, emit_q8=True, eps=c.rms_eps,
                )
                qkv, z_raw, alpha_raw, beta_raw = self._proj_gdn_inputs(
                    ws[4], ws[5], ws[6], ws[7], xq_attn,
                    c_local, v_local_dim, h_v_l, c.n_embd, T,
                )

                q_g, k_g, v_g, gate_g, beta_g, conv_tmp = gdn_pre_prefill(
                    qkv, gdn_cv.reshape(c_local, c.ssm_d_conv - 1), ws[8].reshape(sh[8]),
                    alpha_raw, beta_raw, ws[9].reshape(sh[9]), ws[10].reshape(sh[10]),
                    h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps, n_valid_dev=n_valid_d,
                )
                y_gdn, st_new = gdn_chunk64_wy_prefill(
                    gdn_st.reshape(h_v_l, c.ssm_state_size, c.ssm_state_size),
                    q_g, k_g, v_g, gate_g, beta_g,
                    z_raw.reshape(T, h_v_l, c.ssm_state_size),
                    ws[11].reshape(sh[11]),
                    h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps, state_dtype=eng.cfg.kv.gdn_state_dtype,
                    n_valid_dev=n_valid_d,
                )
                conv_upd = gdn_cv.assign(conv_tmp.reshape(-1))
                y_q8 = quantize_f32_to_q8_1(y_gdn.reshape(T, v_local_dim), T, v_local_dim)
                mixer_local = q8_wmma_prefill(ws[12], y_q8, c.n_embd, v_local_dim, T)

                if use_ar and mbox_pf is not None and tb is not None:
                    if T >= 32:
                        r_mid = gtt_allreduce_q8_hc_write_fd(
                            r_in.reshape(T, c.hc, c.n_embd), mixer_local, inj_attn, mbox_pf, tb, T,
                            call_id=0, r_bf16=r_bf16, r_out=r_out,
                        )
                    else:
                        pk = gtt_allreduce_q8_pack(mixer_local, mbox_pf, tb, T, c.n_embd, call_id=0)
                        mixer_sum = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tb, T, c.n_embd, call_id=0)
                        r_mid = hc_write_prefill(r_in.reshape(T, c.hc, c.n_embd), mixer_sum, inj_attn, T, r_bf16=r_bf16, r_out=r_out)
                else:
                    r_mid = hc_write_prefill(r_in.reshape(T, c.hc, c.n_embd), mixer_local, inj_attn, T, r_bf16=r_bf16, r_out=r_out)

                r_end = self._run_hc_ffn_moe_tail(
                    r, T, r_mid, inj_attn,
                    ws[13].reshape(sh[13]), ws[14], ws[15], ws[16],
                    ws[17].reshape(sh[17]), ws[18].reshape(sh[18]),
                    ws[19], ws[20], ws[21], ws[22],
                    mbox_pf, tb, use_gu_had=use_gu_had, use_d_had=use_d_had,
                )
                r_outs = [r_end, st_new, conv_upd]
                if tb is not None:
                    r_outs.append(tb)
                per_rank_outs.append(r_outs)
            outs = [t for group in zip(*per_rank_outs) for t in group] if len(per_rank_outs) > 1 else per_rank_outs[0]
            Tensor.realize(*outs)

        self._gdn_jits[key] = TinyJit(_body)
        return self._gdn_jits[key]

    def _get_qsa_jit(
        self,
        T: int,
        eff_max_blocks: int,
        max_pages: int,
        slot_max_idx_blocks: int,
        use_gu_had: bool,
        use_d_had: bool,
        sample_pack: _LayerWeightPack,
        *,
        parity: int = 0,
    ) -> Any:
        codec = self.engine.cfg.kv.codec
        p_idx = int(parity) & 1
        key = (T, codec, eff_max_blocks, max_pages, slot_max_idx_blocks, int(use_gu_had), int(use_d_had), p_idx)
        if key in self._qsa_jits:
            return self._qsa_jits[key]
        # Evict stale eff_max_blocks bucket for same (T, codec, hadamard) across parities so long
        # sessions never accumulate multiple ~400-800 MiB QSA prefill JIT graphs in VRAM.
        stale_keys = [
            k for k in list(self._qsa_jits.keys())
            if k[0] == T and k[1] == codec and k[5] == int(use_gu_had) and k[6] == int(use_d_had) and k[2:5] != key[2:5]
        ]
        for d in self.engine.devices:
            Device[d].synchronize()
        if stale_keys:
            for sk in stale_keys:
                self._qsa_jits.pop(sk, None)
        # If capturing a large T>=1024 QSA JIT and smaller cold buckets (e.g. T=64) accumulated,
        # evict T=64 JITs proactively so VRAM stays safely below the 24 GiB cap.

        self._sync_and_free_cache()

        eng = self.engine
        c = eng.model_cfg
        tp = eng.tp_size
        use_ar = tp == 2
        r_bf16 = eng.cfg.hw.use_bf16_residual
        shapes_r = sample_pack.shapes_per_rank

        def _body(*args: Tensor) -> None:
            # Per rank: 13 (if tp==2) or 11 (if tp==1) dynamic (r_in, r_out, ..., n_valid_d) + 24 weights
            dyn_n = 13 if use_ar else 11
            stride = dyn_n + 24
            per_rank_outs: List[List[Tensor]] = []
            for r in range(tp):
                spec = eng.specs[r]
                q_heads_l = len(spec.qsa_q_heads)
                kv_heads_l = len(spec.qsa_kv_heads)

                off = r * stride
                if use_ar:
                    (
                        r_in, r_out, mbox_pf, tag_b, pos_d, seq_d, tb_d, pt_d,
                        kv_l, idx_p, idx_t, idx_d, n_valid_d,
                    ) = args[off : off + 13]
                    tb = _bump_tag_inplace(tag_b)
                else:
                    (
                        r_in, r_out, pos_d, seq_d, tb_d, pt_d,
                        kv_l, idx_p, idx_t, idx_d, n_valid_d,
                    ) = args[off : off + 11]
                    mbox_pf, tb = None, None
                ws = args[off + dyn_n : off + stride]
                sh = shapes_r[r]

                r_in_mat = r_in.reshape(T, c.hc, c.n_embd)
                mixed_attn, inj_attn, xq_attn = hc_read_prefill(
                    r_in_mat, ws[0].reshape(sh[0]), ws[1], ws[2], T,
                    w_inj=ws[3], r_bf16=r_bf16, emit_q8=True, eps=c.rms_eps,
                )
                q_full, k_in, v_in = self._proj_qsa_qkv(
                    ws[4], ws[5], ws[6], xq_attn,
                    q_heads_l * 2 * c.head_dim, kv_heads_l * c.head_dim, c.n_embd, T,
                )

                mixed_bf16 = mixed_attn.cast(dtypes.bfloat16)
                idx_raw = (mixed_bf16 @ ws[10].reshape(sh[10]).T).cast(dtypes.float32).contiguous()
                q_idx_in = (mixed_bf16 @ ws[11].reshape(sh[11]).T).cast(dtypes.float32).contiguous()

                if codec == "t3tcq":
                    q_rot, gate_t, kv_upd = qsa_prep_and_append_t3tcq(
                        q_full, k_in, v_in, kv_l,
                        ws[8].reshape(sh[8]), ws[9].reshape(sh[9]),
                        eng._cos_tab_dev[r], eng._sin_tab_dev[r],
                        pt_d, seq_d, pos_d,
                        n_head=q_heads_l, n_head_kv=kv_heads_l, max_pages=max_pages, eps=c.rms_eps,
                    )
                else:
                    q_rot, gate_t, kv_upd = qsa_prep_and_append_k8v4(
                        q_full, k_in, v_in, kv_l,
                        ws[8].reshape(sh[8]), ws[9].reshape(sh[9]),
                        eng._cos_tab_dev[r], eng._sin_tab_dev[r],
                        pt_d, seq_d, pos_d,
                        n_head=q_heads_l, n_head_kv=kv_heads_l, max_pages=max_pages, eps=c.rms_eps,
                    )

                idx_p_new, idx_t_new, idx_d_new = qsa_indexer_append_bf16(
                    idx_p.reshape(slot_max_idx_blocks, c.idx_key_dim),
                    idx_t.reshape(3, c.idx_key_dim),
                    idx_d.reshape(c.idx_key_dim),
                    idx_raw,
                    ws[12].reshape(sh[12]),
                    eng._cos_tab_dev[r], eng._sin_tab_dev[r], pos_d,
                    eps=c.rms_eps, emit_snap=False, n_valid_dev=n_valid_d,
                )
                q_idx_bf16 = qsa_indexer_q_prep_bf16(
                    q_idx_in, ws[13].reshape(sh[13]),
                    eng._cos_tab_dev[r], eng._sin_tab_dev[r], pos_d,
                    eps=c.rms_eps,
                )
                sel_ids, _, sel_cnt = qsa_indexer_bf16_wmma_topk(
                    idx_p_new, q_idx_bf16, idx_d_new, pos_d, tb_d,
                    max_blocks=eff_max_blocks,
                )
                attn_ctx = qsa_paged_prefill_wmma(
                    q_rot, gate_t, kv_upd, pt_d, seq_d, sel_ids, sel_cnt,
                    codec=codec, n_head=q_heads_l, n_head_kv=kv_heads_l,
                    max_pages=max_pages, max_sel=c.idx_top_k,
                )
                ctx_q8 = quantize_f32_to_q8_1(attn_ctx.reshape(T, q_heads_l * c.head_dim), T, q_heads_l * c.head_dim)
                mixer_local = q8_wmma_prefill(ws[7], ctx_q8, c.n_embd, q_heads_l * c.head_dim, T)

                if use_ar and mbox_pf is not None and tb is not None:
                    if T >= 32:
                        r_mid = gtt_allreduce_q8_hc_write_fd(
                            r_in.reshape(T, c.hc, c.n_embd), mixer_local, inj_attn, mbox_pf, tb, T,
                            call_id=0, r_bf16=r_bf16, r_out=r_out,
                        )
                    else:
                        pk = gtt_allreduce_q8_pack(mixer_local, mbox_pf, tb, T, c.n_embd, call_id=0)
                        mixer_sum = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tb, T, c.n_embd, call_id=0)
                        r_mid = hc_write_prefill(r_in.reshape(T, c.hc, c.n_embd), mixer_sum, inj_attn, T, r_bf16=r_bf16, r_out=r_out)
                else:
                    r_mid = hc_write_prefill(r_in.reshape(T, c.hc, c.n_embd), mixer_local, inj_attn, T, r_bf16=r_bf16, r_out=r_out)

                r_end = self._run_hc_ffn_moe_tail(
                    r, T, r_mid, inj_attn,
                    ws[14].reshape(sh[14]), ws[15], ws[16], ws[17],
                    ws[18].reshape(sh[18]), ws[19].reshape(sh[19]),
                    ws[20], ws[21], ws[22], ws[23],
                    mbox_pf, tb, use_gu_had=use_gu_had, use_d_had=use_d_had,
                )
                r_outs = [r_end, kv_upd, idx_p_new, idx_t_new, idx_d_new]
                if tb is not None:
                    r_outs.append(tb)
                per_rank_outs.append(r_outs)
            outs = [t for group in zip(*per_rank_outs) for t in group] if len(per_rank_outs) > 1 else per_rank_outs[0]
            Tensor.realize(*outs)

        self._qsa_jits[key] = TinyJit(_body)
        return self._qsa_jits[key]

    def _get_tap_jit(self, T: int) -> Any:
        if T in self._tap_jits:
            return self._tap_jits[T]

        eng = self.engine
        c = eng.model_cfg
        dev0 = eng.devices[0]
        arch0 = get_device_arch(dev0)
        r_bf16 = eng.cfg.hw.use_bf16_residual
        tkname = f"df2_tap_mean_t{T}_{'bf16' if r_bf16 else 'f32'}"
        src = _df2_tap_mean_src(T, r_bf16=r_bf16, name=tkname)
        prog = make_program_fxn(
            tkname, src, (T * c.n_embd + 255) // 256, 256,
            Estimates(ops=T * c.hc_dim, mem=T * c.hc_dim * (2 if r_bf16 else 4)),
            arch0,
        )

        def _body(r_work0: Tensor, out_flat: Tensor) -> None:
            res = out_flat.custom_kernel(r_work0, fxn=prog)[0]
            Tensor.realize(res)

        self._tap_jits[T] = TinyJit(_body)
        return self._tap_jits[T]

    def _get_epilogue_jit(self, T: int, greedy_lm: bool, cap_r_fin: bool, *, last_hidden_only: bool = False) -> Any:
        use_1tok = bool(last_hidden_only and not cap_r_fin and T > 1)
        key = (T, int(greedy_lm), int(cap_r_fin), int(use_1tok))
        if key in self._epilogue_jits:
            return self._epilogue_jits[key]

        eng = self.engine
        c = eng.model_cfg
        tp = eng.tp_size
        use_ar = tp == 2
        r_bf16 = eng.cfg.hw.use_bf16_residual
        T_lm = 1 if T > 1 else T

        def _body(*args: Tensor) -> None:
            # args: per rank (r_work, n_valid_d[, mbox_lm, tag_b], hc_norm, hc_down, hc_up, out_w, lm_v_out, lm_i_out)
            # plus lh_out (and rfin_out if cap_r_fin) at tail
            stride = 10 if use_ar else 8
            outs: List[Tensor] = []
            for r in range(tp):
                off = r * stride
                r_work, n_valid_d = args[off], args[off + 1]
                idx = off + 2
                if use_ar:
                    mbox_lm, tag_b = args[idx], args[idx + 1]
                    tb = _bump_tag_inplace(tag_b)
                    idx += 2
                else:
                    mbox_lm, tb = None, None
                w_hn, w_hd, w_hu, w_out, lm_v_out, lm_i_out = args[idx : idx + 6]
                sh_hn = self._out_weights[r]["hc_norm"][1]
                v_local = eng.specs[r].vocab_hi - eng.specs[r].vocab_lo
                v0 = eng.specs[r].vocab_lo

                if use_1tok:
                    r_last = _gather_hc_row(r_work, n_valid_d, T, c.hc, c.n_embd, r_bf16)
                    r_fin, final_mixed, lm_q8 = output_hc_collapse(
                        r_last,
                        w_hn.reshape(sh_hn), w_hd, w_hu, 1,
                        scratch=eng._get_hc_scratch(r, 1, do_ar=False),
                        err_dev=eng.gtt_cluster.err_dev(r),
                        bo_in=None, inj_prev=None, mbox_vas=None, tag_buf=None,
                        r_bf16=r_bf16, emit_q8=True, eps=c.rms_eps, return_r=True,
                    )
                else:
                    r_fin, final_mixed, final_q8 = output_hc_collapse(
                        r_work.reshape(T, c.hc, c.n_embd),
                        w_hn.reshape(sh_hn), w_hd, w_hu, T,
                        scratch=None, err_dev=eng.gtt_cluster.err_dev(r),
                        bo_in=None, inj_prev=None, mbox_vas=None, tag_buf=None,
                        r_bf16=r_bf16, emit_q8=True, eps=c.rms_eps, return_r=True,
                    )
                    lm_q8 = final_q8[T - 1 : T].contiguous() if T > 1 else final_q8
                if greedy_lm:
                    lm_v, lm_i = lm_head_q8_argmax(
                        w_out, lm_q8, v_local, c.n_embd, T_lm,
                        v0=v0, mbox_vas=mbox_lm, tag_buf=tb, call_id=251,
                    )
                else:
                    lm_v, lm_i = lm_head_q8_topk(
                        w_out, lm_q8, v_local, c.n_embd, T_lm,
                        v0=v0, topk=64, mbox_vas=mbox_lm, tag_buf=tb, call_id=250,
                    )
                outs.append(lm_v_out.assign(lm_v.reshape(-1)))
                outs.append(lm_i_out.assign(lm_i.reshape(-1)))
                if r == 0:
                    lh_out = args[tp * stride]
                    outs.append(lh_out.assign(final_mixed.reshape(-1)))
                    if cap_r_fin:
                        rfin_out = args[tp * stride + 1]
                        outs.append(rfin_out.assign(r_fin.reshape(-1)))
                if tb is not None:
                    outs.append(tb)
            Tensor.realize(*outs)

        self._epilogue_jits[key] = TinyJit(_body)
        return self._epilogue_jits[key]

    def evict_prefill_jits(self, *, keep_t: Optional[int] = None) -> None:
        """Evict cached prefill @TinyJit graphs (optionally keeping one T) and release VRAM."""
        self._sync_and_free_cache()
        for d_map in (self._prologue_jits, self._ple_jits, self._gdn_jits, self._qsa_jits, self._tap_jits, self._epilogue_jits):
            for k in list(d_map.keys()):
                kt = k[0] if isinstance(k, tuple) else k
                if keep_t is None or kt != keep_t:
                    d_map.pop(k, None)
        self._sync_and_free_cache()

    def run_prefill_forward(
        self,
        slot: SequenceSlotState,
        tokens: Sequence[int],
        start_pos: int,
        *,
        greedy_lm: bool = True,
        microbatch_idx: int = 0,
        multimodal_embeds: Optional[np.ndarray] = None,
        want_taps: bool = True,
        want_logits: bool = True,
        last_hidden_only: bool = False,
        _exec_bucket_t: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Execute full 48-layer prefill chunk using cached layer-reusable @TinyJit graphs."""
        eng = self.engine
        c = eng.model_cfg
        n_valid = len(tokens)
        if not self._gfx1100_ready:
            return eng._run_gfx1100_forward(
                slot, list(tokens), start_pos, is_prefill=True, emit_snap=False,
                greedy_lm=greedy_lm, microbatch_idx=microbatch_idx, multimodal_embeds=multimodal_embeds,
            )

        canonical_prefill_buckets = (
            (1024, 512, 256, 128, 64, 32)
            if self.max_chunk_t <= 1024
            else (2048, 512, 256, 128, 64, 32)
        )
        T = int(_exec_bucket_t) if _exec_bucket_t is not None else n_valid
        if T not in canonical_prefill_buckets:
            if n_valid < canonical_prefill_buckets[-1] and multimodal_embeds is not None:
                return eng._run_gfx1100_forward(
                    slot, list(tokens), start_pos, is_prefill=True, emit_snap=False,
                    greedy_lm=greedy_lm, microbatch_idx=microbatch_idx, multimodal_embeds=multimodal_embeds,
                )

            cap_r_fin_now = bool(getattr(eng, "_capture_R_final", False))
            pt_np = getattr(slot, "_last_pt_np", None)
            pg_toks = eng.cfg.kv.page_tokens
            end_pg = (start_pos + n_valid + 6) // pg_toks
            can_pad8 = (
                multimodal_embeds is None
                and pt_np is not None
                and end_pg < len(pt_np)
                and int(pt_np[end_pg]) >= 0
            )
            allow_pad_canon = (
                multimodal_embeds is None
                and not cap_r_fin_now
                and last_hidden_only
            )
            if multimodal_embeds is not None:
                plan: List[Tuple[int, int]] = []
                rem = n_valid
                for b in canonical_prefill_buckets:
                    while rem >= b:
                        plan.append((b, b))
                        rem -= b
                if rem > 0:
                    plan.append((rem, rem))
            else:
                plan = plan_prefill_buckets(
                    n_valid,
                    canonical_prefill_buckets,
                    allow_decode_t8=True,
                    allow_padded_canonical=allow_pad_canon,
                    can_pad8_tail=can_pad8,
                )

            use_spec_snap = bool(
                eng.drafter is not None and getattr(eng.drafter, "name", "") not in ("none", "suffix")
            )
            n_prev = c.ple_ngram_size - 1
            off = 0
            lh_parts: List[np.ndarray] = []
            tap_parts: List[np.ndarray] = []
            rfin_parts: List[np.ndarray] = []
            last_v: Optional[np.ndarray] = None
            last_i: Optional[np.ndarray] = None
            n_subs = len(plan)
            for mb_idx, (sub_t, exec_b) in enumerate(plan):
                is_last_sub = (mb_idx == n_subs - 1)
                sub_toks = tokens[off : off + sub_t]
                sub_mm = multimodal_embeds[off : off + sub_t] if multimodal_embeds is not None else None
                sub_want_taps = bool(want_taps) and ((n_valid - off) <= 1024 or is_last_sub)
                if exec_b in canonical_prefill_buckets:
                    sv, si, slh, staps = self.run_prefill_forward(
                        slot,
                        sub_toks,
                        start_pos + off,
                        greedy_lm=greedy_lm,
                        microbatch_idx=(microbatch_idx + mb_idx) & 1,
                        multimodal_embeds=sub_mm,
                        want_taps=sub_want_taps,
                        want_logits=(bool(want_logits) and is_last_sub),
                        last_hidden_only=last_hidden_only,
                        _exec_bucket_t=exec_b,
                    )
                elif sub_t in (8, 1) and sub_mm is None:
                    # Reuse the exact cached T=8 / T=1 decode @TinyJit graphs (~20.8ms / ~9.6ms)!
                    sv, si, slh, staps = eng._run_gfx1100_forward(
                        slot,
                        list(sub_toks),
                        start_pos + off,
                        is_prefill=False,
                        emit_snap=(use_spec_snap if sub_t == 8 else False),
                        greedy_lm=greedy_lm,
                    )
                elif 3 <= sub_t <= 7 and sub_mm is None:
                    # Padded T=8 decode JIT + instant GPU-side rollback to accept_idx = sub_t - 1!
                    ple_before = list(slot.ple_prev_tokens)
                    pad_toks = [int(t) for t in sub_toks] + [int(sub_toks[-1])] * (8 - sub_t)
                    sv_p, si_p, slh_p, staps_p = eng._run_gfx1100_forward(
                        slot,
                        pad_toks,
                        start_pos + off,
                        is_prefill=False,
                        emit_snap=True,
                        greedy_lm=greedy_lm,
                    )
                    eng._rollback_gfx1100_slot(slot, accept_idx=sub_t - 1, fwd_pos=start_pos + off)
                    slot.ple_prev_tokens = (ple_before + [int(t) for t in sub_toks])[-n_prev:]
                    sv = sv_p[sub_t - 1 : sub_t]
                    si = si_p[sub_t - 1 : sub_t]
                    slh = slh_p[:sub_t] if slh_p is not None else slh_p
                    staps = staps_p[:sub_t] if staps_p is not None else None
                else:
                    sv, si, slh, staps = eng._run_gfx1100_forward(
                        slot,
                        list(sub_toks),
                        start_pos + off,
                        is_prefill=True,
                        emit_snap=False,
                        greedy_lm=(greedy_lm if is_last_sub else True),
                        microbatch_idx=(microbatch_idx + mb_idx) & 1,
                        multimodal_embeds=sub_mm,
                    )
                last_v, last_i = sv, si
                if slh is not None and len(slh) > 0:
                    lh_parts.append(slh)
                if staps is not None and len(staps) > 0:
                    tap_parts.append(staps)
                if eng._last_R_final_bf16 is not None and len(eng._last_R_final_bf16) > 0:
                    rfin_parts.append(eng._last_R_final_bf16)
                off += sub_t

            lh_cat = np.concatenate(lh_parts, axis=0) if lh_parts else np.zeros((0, c.n_embd), dtype=np.float32)
            taps_cat = np.concatenate(tap_parts, axis=0)[-512:] if tap_parts else None
            if len(rfin_parts) == len(plan):
                eng._last_R_final_bf16 = np.concatenate(rfin_parts, axis=0)
            elif rfin_parts:
                eng._last_R_final_bf16 = rfin_parts[-1]
            assert last_v is not None and last_i is not None
            return last_v, last_i, lh_cat, taps_cat

        t0 = time.perf_counter()
        self._ensure_slot_allocated(slot)
        tp = eng.tp_size
        use_ar = tp == 2
        r_bf16 = eng.cfg.hw.use_bf16_residual
        ple_prev_before = list(slot.ple_prev_tokens)
        n_prev = c.ple_ngram_size - 1

        if n_valid < T:
            pad_tok = int(tokens[-1]) if n_valid > 0 else 0
            toks_np = np.full((T,), pad_tok, dtype=np.int32)
            toks_np[:n_valid] = np.asarray(tokens, dtype=np.int32)
            pos_np = np.full((T,), -1, dtype=np.int32)
            pos_np[:n_valid] = np.arange(start_pos, start_pos + n_valid, dtype=np.int32)
        else:
            toks_np = np.asarray(tokens, dtype=np.int32)
            pos_np = np.arange(start_pos, start_pos + T, dtype=np.int32)
        cur_blocks = (start_pos + n_valid + IDX_BLOCK - 1) // IDX_BLOCK
        # Small buckets alternate between the primary 256K slot and 128K
        # batch slots. A common prefix view avoids evicting and recapturing
        # all twelve QSA calls at every transition. Leave room for the append
        # kernel to write its next-block sentinel.
        eff_max_blocks = slot.max_idx_blocks
        if T <= 128 and cur_blocks + 2 <= 32770:
            eff_max_blocks = min(eff_max_blocks, 32770)
        total_blks_np = np.asarray([cur_blocks], dtype=np.int32)
        n_valid_np = np.asarray([n_valid], dtype=np.int32)

        if eng.ple_prefetcher is not None:
            ple_fut = eng.ple_prefetcher.submit_tokens(
                list(tokens), prev_tokens=ple_prev_before, dequant=False, prefetch_madv=True,
            )
            ple_valid_np = np.asarray(ple_fut.result(), dtype=np.uint8)
            if n_valid < T:
                ple_raw_np = np.zeros((T, c.ple_n_heads, c.ple_row_bytes_iq4nl), dtype=np.uint8)
                ple_raw_np[:n_valid] = ple_valid_np
            else:
                ple_raw_np = ple_valid_np
        else:
            ple_raw_np = np.zeros((T, c.ple_n_heads, c.ple_row_bytes_iq4nl), dtype=np.uint8)

        cap_r_fin = bool(getattr(eng, "_capture_R_final", False))
        need_taps = (
            bool(want_taps)
            and bool(eng._effective_tap_layers)
            and (eng.drafter is not None)
            and (getattr(eng.drafter, "name", "") not in ("none", "suffix"))
            and (not cap_r_fin)
        )

        io = self._get_io_buffers(T, greedy_lm, need_taps, cap_r_fin, last_hidden_only=last_hidden_only)
        for r in range(tp):
            io["toks"][r].write(toks_np)
            io["pos"][r].write(pos_np)
            io["ple"][r].write(ple_raw_np)
            io["total_blks"][r].write(total_blks_np)
            io["n_valid"][r].write(n_valid_np)

        mm_flats: Optional[List[Tensor]] = None
        if multimodal_embeds is not None:
            mm_f32 = multimodal_embeds.astype(np.float32).reshape(-1)
            mm_flats = [_as_flat_realized(Tensor(mm_f32, dtype=dtypes.float32, device=d).realize())[0] for d in eng.devices]

        r_work_pair = self._get_r_work(T, r_bf16)
        mbox_pf_pair = (
            (
                [_as_flat_realized(eng.gtt_cluster.va_table("prefill_q8_0", r))[0] for r in range(tp)],
                [_as_flat_realized(eng.gtt_cluster.va_table("prefill_q8_1", r))[0] for r in range(tp)],
            )
            if use_ar
            else ([], [])
        )
        mbox_lms = [_as_flat_realized(eng.gtt_cluster.va_table("lm_head", r))[0] for r in range(tp)] if use_ar else []
        tag_bs = [_as_flat_realized(eng.gtt_cluster.tag_buf(r))[0] for r in range(tp)] if use_ar else []

        try:
            # 1. Prologue writes r_work_pair[0]
            ran_capture_or_eager = False
            pro_jit = self._get_prologue_jit(T, mm_flats is not None)
            if pro_jit.cnt < 2:
                ran_capture_or_eager = True
            pro_mbox = mbox_pf_pair[microbatch_idx & 1]
            pro_args: List[Tensor] = []
            for r in range(tp):
                pro_args.extend([r_work_pair[0][r], self._emb_weights[r][0], io["toks"][r].flat])
                if use_ar:
                    pro_args.extend([pro_mbox[r], tag_bs[r]])
                if mm_flats is not None:
                    pro_args.append(mm_flats[r])
            pro_jit(*pro_args)

            tap_slots_map = eng._tap_slots_by_layer if need_taps else {}
            tap_bufs = self._get_tap_bufs(T, len(eng._effective_tap_layers)) if need_taps else []
            taps_captured_slots: Dict[int, Tensor] = {}

            # 2. All 48 layers using ping-pong double-buffered GDN JITs (go & 1) and QSA JITs (qo & 1)
            #    with disjoint parity-indexed r_work[l & 1] -> r_work[(l + 1) & 1] activation buffers
            #    and alternating GTT prefill_q8_0 / prefill_q8_1 mailboxes to avoid serial hcq_fence drains.
            for l, pack in enumerate(self._layer_packs):
                r_in = r_work_pair[l & 1]
                r_out = r_work_pair[(l + 1) & 1]
                mbox_pfs = mbox_pf_pair[(microbatch_idx + l) & 1] if use_ar else []

                if l == c.ple_layer:
                    ple_jit = self._get_ple_jit(T)
                    if ple_jit.cnt < 2:
                        ran_capture_or_eager = True
                    ple_args: List[Tensor] = []
                    for r in range(tp):
                        pw = self._ple_weights[r]
                        ple_args.extend([
                            r_in[r], io["ple"][r].flat, _as_flat_realized(slot.ple_hist[r])[0], io["n_valid"][r].flat,
                            pw["ple_key"][0], pw["ple_value"][0],
                            pw["ple_norm_key"][0], pw["ple_norm_query"][0], pw["ple_norm_conv"][0],
                        ])
                    ple_jit(*ple_args)

                if (l - 1) in tap_slots_map:
                    tap_jit = self._get_tap_jit(T)
                    if tap_jit.cnt < 2:
                        ran_capture_or_eager = True
                    first_slot = tap_slots_map[l - 1][0]
                    tap_jit(r_in[0], tap_bufs[first_slot])
                    for s_idx in tap_slots_map[l - 1]:
                        taps_captured_slots[s_idx] = tap_bufs[first_slot]

                if pack.is_qsa:
                    qo = pack.ordinal
                    # All 12 QSA layers sit on odd layer indices (3,7,...,47) separated by 3 GDN layers (~35ms),
                    # so they share the same r_in/r_out parity and never overlap on the GPU queue; single parity=0
                    # saves ~360 MiB/card VRAM at T=2048 (~180 MiB/card at T=1024) with zero serialization cost.
                    qsa_jit = self._get_qsa_jit(
                        T, eff_max_blocks, slot.max_pages, eff_max_blocks,
                        pack.use_gu_had, pack.use_d_had, pack, parity=0,
                    )
                    if qsa_jit.cnt < 2:
                        ran_capture_or_eager = True
                    q_args: List[Tensor] = []
                    for r in range(tp):
                        q_args.extend([r_in[r], r_out[r]])
                        if use_ar:
                            q_args.extend([mbox_pfs[r], tag_bs[r]])
                        q_args.extend([
                            io["pos"][r].flat, io["seq"][r].flat, io["total_blks"][r].flat,
                            _as_flat_realized(slot.page_table_dev[r])[0],
                            self._kv_layers[r][qo],
                            _index_prefix(slot.idx_pooled_bf16[r][qo], eff_max_blocks),
                            _as_flat_realized(slot.idx_tail[r][qo])[0],
                            _as_flat_realized(slot.idx_dead[r][qo])[0],
                            io["n_valid"][r].flat,
                        ])
                        q_args.extend(pack.flat_weights_per_rank[r])
                    qsa_jit(*q_args)
                else:
                    go = pack.ordinal
                    gdn_jit = self._get_gdn_jit(T, pack.use_gu_had, pack.use_d_had, pack, parity=(go & 1))
                    if gdn_jit.cnt < 2:
                        ran_capture_or_eager = True
                    g_args: List[Tensor] = []
                    for r in range(tp):
                        gdn_st_flat = _as_flat_realized(slot.gdn_states[r][go])[0]
                        gdn_cv_flat = _as_flat_realized(slot.gdn_conv_states[r][go])[0]
                        g_args.extend([r_in[r], r_out[r]])
                        if use_ar:
                            g_args.extend([mbox_pfs[r], tag_bs[r]])
                        g_args.extend([gdn_st_flat, gdn_cv_flat, io["n_valid"][r].flat])
                        g_args.extend(pack.flat_weights_per_rank[r])
                    gdn_jit(*g_args)

            n_layers_done = len(self._layer_packs)
            r_final = r_work_pair[n_layers_done & 1]
            if (n_layers_done - 1) in tap_slots_map:
                tap_jit = self._get_tap_jit(T)
                if tap_jit.cnt < 2:
                    ran_capture_or_eager = True
                first_slot = tap_slots_map[n_layers_done - 1][0]
                tap_jit(r_final[0], tap_bufs[first_slot])
                for s_idx in tap_slots_map[n_layers_done - 1]:
                    taps_captured_slots[s_idx] = tap_bufs[first_slot]

            # 3. Epilogue (skip completely on non-final prefill chunks when logits/r_fin are unused -> saves 338MB/card LM head!)
            run_epi = bool(want_logits) or bool(cap_r_fin)
            if run_epi:
                epi_jit = self._get_epilogue_jit(T, greedy_lm, cap_r_fin, last_hidden_only=last_hidden_only)
                if epi_jit.cnt < 2:
                    ran_capture_or_eager = True
                epi_args: List[Tensor] = []
                for r in range(tp):
                    ow = self._out_weights[r]
                    epi_args.extend([r_final[r], io["n_valid"][r].flat])
                    if use_ar:
                        epi_args.extend([mbox_lms[r], tag_bs[r]])
                    epi_args.extend([
                        ow["hc_norm"][0], ow["hc_down"][0], ow["hc_up"][0], ow["output"][0],
                        io["lm_v"][r].flat, io["lm_i"][r].flat,
                    ])
                epi_args.append(io["lh"].flat)
                if cap_r_fin and io["rfin"] is not None:
                    epi_args.append(io["rfin"].flat)
                epi_jit(*epi_args)

            for d in eng.devices:
                Device[d].synchronize()
            if ran_capture_or_eager:
                for d in eng.devices:
                    alloc = getattr(Device[d], "allocator", None)
                    if alloc is not None and hasattr(alloc, "free_cache"):
                        alloc.free_cache()

        except MemoryError:
            if eng.gtt_cluster is not None:
                eng.gtt_cluster.recover_after_error()
            # Release non-essential prefill JIT caches so subsequent requests recover immediately
            self.evict_prefill_jits(keep_t=None)
            raise
        except Exception:
            if eng.gtt_cluster is not None:
                try:
                    eng.gtt_cluster.recover_after_error()
                except Exception:
                    pass
            raise

        err_mask = eng.gtt_cluster.read_watchdog_error()
        if err_mask != 0:
            eng._watchdog_errors += 1
            rec = eng.gtt_cluster.recover_after_error()
            raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} after prefill_jit (T={T}, recovered={rec})")

        slot.ple_prev_tokens = (ple_prev_before + [int(t) for t in tokens])[-n_prev:]
        slot._last_snap_jit_key = None
        eng._jit_hits += 1

        if run_epi:
            v0_np = io["lm_v"][0].read_copy()
            i0_np = io["lm_i"][0].read_copy()
            if tp == 2:
                v1_np = io["lm_v"][1].read_copy()
                i1_np = io["lm_i"][1].read_copy()
                top_v, top_i = merge_topk_two_ranks(v0_np, i0_np, v1_np, i1_np, k=(1 if greedy_lm else 64))
            else:
                top_v, top_i = v0_np, i0_np
            last_hidden = io["lh"].read_copy()
        else:
            top_v = np.empty((0, 1), dtype=np.float32)
            top_i = np.empty((0, 1), dtype=np.int32)
            last_hidden = np.empty((0, c.n_embd), dtype=np.float32)
        taps: Optional[np.ndarray] = None
        if need_taps and taps_captured_slots:
            from flash_next.engine import _tg_buf_copyout
            tap_win = int(getattr(getattr(eng.drafter, "df_cfg", None), "window", 512) or 512)
            tap_off = max(0, n_valid - tap_win) if n_valid > tap_win else 0
            tap_rows = n_valid - tap_off
            t_list = [
                (
                    _tg_buf_copyout(taps_captured_slots[i], (tap_rows, c.n_embd), offset_elems=tap_off * c.n_embd)
                    if taps_captured_slots[i].uop.buffer.is_allocated()
                    else taps_captured_slots[i].numpy().reshape(T, c.n_embd)[tap_off : n_valid]
                )
                for i in range(len(eng._effective_tap_layers)) if i in taps_captured_slots
            ]
            if t_list:
                taps = np.stack(t_list, axis=1)

        eng._last_R_final_bf16 = io["rfin"].read_copy() if (cap_r_fin and io["rfin"] is not None) else None
        eng._last_gpu_taps = None
        self._prefill_jit_calls += 1
        self._prefill_jit_ms += (time.perf_counter() - t0) * 1000.0
        return top_v, top_i, last_hidden, taps

    def prefill_chunk(
        self,
        seq_ids: List[int],
        token_chunks: List[List[int]],
        start_positions: List[int],
        step_ctrl: StepControl,
        bucket_tokens: int,
        is_final_chunk: List[bool],
        sampling_params: Dict[int, SamplingParams],
        multimodal_embeds: Optional[Dict[int, Any]] = None,
    ) -> Dict[int, PrefillResult]:
        """Drop-in replacement for FlashNextEngine.prefill_chunk."""
        eng = self.engine
        if not self._gfx1100_ready or any(len(ch) < 64 for ch in token_chunks):
            return eng.prefill_chunk(
                seq_ids, token_chunks, start_positions, step_ctrl,
                bucket_tokens, is_final_chunk, sampling_params, multimodal_embeds=multimodal_embeds,
            )

        t0 = time.perf_counter()
        results: Dict[int, PrefillResult] = {}
        is_mtp_drafter = eng._is_mtp_drafter_obj(eng.drafter)

        for idx, (sid, chunk, pos, is_final) in enumerate(zip(seq_ids, token_chunks, start_positions, is_final_chunk)):
            if eng._batched_decode is not None:
                eng._batched_decode._synced_epoch.pop(int(sid), None)
            slot = eng._get_or_create_slot(sid)
            eng._ensure_slot_idx_capacity(slot, int(pos) + len(chunk) + 16)
            if step_ctrl.kv_page_tables is not None and idx < len(step_ctrl.kv_page_tables):
                slot.sync_page_table(step_ctrl.kv_page_tables[idx])

            mm_arr = None
            if multimodal_embeds is not None and sid in multimodal_embeds:
                cand = multimodal_embeds[sid]
                if isinstance(cand, np.ndarray) and cand.shape == (len(chunk), eng.model_cfg.n_embd):
                    mm_arr = cand

            sp = sampling_params.get(sid, SamplingParams(temperature=0.0))
            greedy = float(sp.temperature) <= 0.0
            first_tok: Optional[int] = None

            top_v, top_i, last_h_seq, taps = self.run_prefill_forward(
                slot, chunk, pos, greedy_lm=greedy, multimodal_embeds=mm_arr, want_taps=is_final, want_logits=is_final,
            )
            if eng._last_R_final_bf16 is not None:
                eng._last_R_final_bf16_by_seq[sid] = eng._last_R_final_bf16
            last_hidden = last_h_seq[-1].astype(np.float32) if len(last_h_seq) > 0 else None
            if is_final and len(top_v) > 0:
                first_tok = sample_from_topk(top_v[-1], top_i[-1], sp, seen_tokens=None, rng=slot.rng)

            slot.model_pos = pos + len(chunk)
            if len(slot.token_history) != pos:
                slot.token_history = slot.token_history[:pos] + [0] * max(0, pos - len(slot.token_history))
            slot.token_history.extend(int(t) for t in chunk)
            if first_tok is not None:
                slot.generated_history.append(int(first_tok))

            prefill_taps = last_h_seq.astype(np.float32) if is_mtp_drafter else taps
            results[sid] = PrefillResult(
                seq_id=sid,
                n_tokens_processed=len(chunk),
                first_token=first_tok,
                last_hidden=last_hidden,
                tap_hiddens=prefill_taps,
            )
            eng._prefill_tokens += len(chunk)

        eng._prefill_calls += 1
        eng._prefill_ms += (time.perf_counter() - t0) * 1000.0
        return results

    def stats(self) -> Dict[str, Any]:
        return {
            "gfx1100_ready": self._gfx1100_ready,
            "n_layers_indexed": len(self._layer_packs),
            "n_prologue_jits": len(self._prologue_jits),
            "n_ple_jits": len(self._ple_jits),
            "n_gdn_jits": len(self._gdn_jits),
            "n_qsa_jits": len(self._qsa_jits),
            "n_tap_jits": len(self._tap_jits),
            "n_epilogue_jits": len(self._epilogue_jits),
            "ping_pong_enabled": True,
            "fused_q8_projections": True,
            "prefill_jit_calls": self._prefill_jit_calls,
            "prefill_jit_ms": self._prefill_jit_ms,
        }

    def close(self) -> None:
        for d in self.engine.devices:
            try:
                Device[d].synchronize()
            except Exception:
                pass
        for io in self._io_cache.values():
            for key in ("toks", "pos", "seq", "ple", "total_blks", "n_valid", "lm_v", "lm_i"):
                for item in io[key]:
                    item.deallocate()
            io["lh"].deallocate()
            if io["rfin"] is not None:
                io["rfin"].deallocate()
        self._io_cache.clear()
        self._r_work.clear()
        self._tap_bufs.clear()
        self._prologue_jits.clear()
        self._ple_jits.clear()
        self._gdn_jits.clear()
        self._qsa_jits.clear()
        self._tap_jits.clear()
        self._epilogue_jits.clear()
        self._ensured_slots.clear()
        gc.collect()
        for d in self.engine.devices:
            try:
                alloc = getattr(Device[d], "allocator", None)
                if alloc is not None and hasattr(alloc, "free_cache"):
                    alloc.free_cache()
            except Exception:
                pass

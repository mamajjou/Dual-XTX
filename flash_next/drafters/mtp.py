"""Sharded TP=2 / EP=2 Multi-Token Prediction (MTP) drafter for Qwen3.8-Flash-Next.

Implements:
  1. Complete `mtp/rt` runtime loader (`parse_mtp_dir`) for `{dense.txt, dense.bin, experts.bin,
     draft_vocab.bin}` (Q8_0 / BF16 / F32 dense + 512 S2 Q2_0 routed experts + 106,299 pruned vocab).
  2. Exact S2 Q2_0 expert packer & dequantizer (`dequant_s2_q2_0_expert`, `pack_s2_q2_0_expert`)
     matching Strata `engine/src/kernels/cpu/expert.cpp` and `tools/mtp_rt.py`.
  3. 2-GPU TP=2 / EP=2 sharding planner (`MTPShardedWeights`) sharing the target model's
     vocab-sharded LM head (0 extra head VRAM!).
  4. Exact single-layer MTP forward engine (`MTPEngine`) supporting BOTH TP=1 unsharded and
     TP=2 sharded execution:
       pre_fc_norm_embedding + pre_fc_norm_hidden -> fc_embedding + fc_hidden ->
       attn HC -> QSA dense attention (--mtp-window 8192 ring KV + output sigmoid gate) ->
       mlp HC -> MoE (top-10 routed + scalar-gated shared expert) -> final HC mixer ->
       pruned draft head + autoregressive 1..K rollout with `--spec-min-p` early stopping.
  5. Custom RDNA3 `gfx1100` bare-metal AMDGPU kernels (`mtp_hc_mix_read`, `mtp_s2_q2_moe_gemv`,
     `mtp_window_qsa_attn`) compiled & verified offline via `flash_next.kernels.compiler`.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flash_next.config import DrafterConfig, ModelConfig
from flash_next.drafters.base import AdaptiveSpecController, BaseDrafter
from flash_next.drafters.dflash2 import (
    bf16_to_f32,
    dequant_q8_0,
    f32_to_bf16,
    load_draft_vocab,
)
from flash_next.interfaces import DraftProposal, VerifyOutcome
from flash_next.kernels.compiler import (
    DEFAULT_ARCH,
    RDNA3_PRELUDE,
    KernelInspection,
    compile_and_inspect_gfx1100,
    get_device_arch,
    make_program_fxn,
)


# ---------------------------------------------------------------------------
# S2 Q2_0 Expert Binary Layout (verified against Strata cpu/expert.hpp & mtp_rt.py)
# ---------------------------------------------------------------------------

S2_QK = 64  # 64 weights per fp16 scale -> 18 B/block (2 B f16 scale + 16 B 2-bit codes)


def s2_expert_blob_bytes(n_embd: int = 2560, n_ff: int = 640) -> int:
    """Exact byte size of one S2 Q2_0 expert blob: 3 * (n_embd * n_ff * 18 // 64)."""
    if n_embd % S2_QK != 0 or n_ff % S2_QK != 0:
        raise ValueError(f"S2 Q2_0 requires n_embd={n_embd}, n_ff={n_ff} divisible by {S2_QK}")
    return 3 * (n_embd * n_ff * 18 // S2_QK)


def pack_s2_q2_0_expert(
    gate: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
) -> bytes:
    """Pack float32 (gate [FF, H], up [FF, H], down [H, FF]) into Strata S2 Q2_0 blob."""
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    d = np.asarray(down, dtype=np.float32)
    ff, h = g.shape
    if u.shape != (ff, h) or d.shape != (h, ff):
        raise ValueError(f"Mismatched expert shapes: gate={g.shape}, up={u.shape}, down={d.shape}")

    def _quant_blocks(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rows, cols = mat.shape
        nb = cols // S2_QK
        blk = mat.reshape(rows, nb, S2_QK)
        # Ternary-offset 2-bit values in {-1, 0, +1, +2}: scale = max(|min|, max/2)
        s_neg = np.maximum(0.0, -blk.min(axis=-1))
        s_pos = np.maximum(0.0, blk.max(axis=-1)) / 2.0
        scale = np.maximum(s_neg, s_pos).astype(np.float32)
        inv = np.where(scale > 0.0, 1.0 / np.where(scale > 0.0, scale, 1.0), 0.0)
        q = np.clip(np.rint(blk * inv[..., None]) + 1.0, 0, 3).astype(np.uint8)
        # Pack 4 2-bit codes per byte (LSB first)
        q4 = q.reshape(rows, nb, 16, 4)
        codes = (
            q4[..., 0]
            | (q4[..., 1] << np.uint8(2))
            | (q4[..., 2] << np.uint8(4))
            | (q4[..., 3] << np.uint8(6))
        ).astype(np.uint8)
        scales_f16 = scale.astype("<f2").view(np.uint8).reshape(rows, nb, 2)
        return codes, scales_f16

    gc, gs = _quant_blocks(g)
    uc, us = _quant_blocks(u)
    dc, ds = _quant_blocks(d)

    # Interleave gate/up rows: even rows = gate, odd rows = up
    gu_codes = np.empty((2 * ff, h // S2_QK, 16), dtype=np.uint8)
    gu_codes[0::2] = gc
    gu_codes[1::2] = uc
    gu_scales = np.empty((2 * ff, h // S2_QK, 2), dtype=np.uint8)
    gu_scales[0::2] = gs
    gu_scales[1::2] = us

    blob = b"".join([gu_codes.tobytes(), dc.tobytes(), gu_scales.tobytes(), ds.tobytes()])
    assert len(blob) == s2_expert_blob_bytes(h, ff)
    return blob


def dequant_s2_q2_0_expert(
    blob: bytes | np.ndarray,
    n_embd: int = 2560,
    n_ff: int = 640,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dequantize one Strata S2 Q2_0 expert blob to float32 (gate, up, down)."""
    expected = s2_expert_blob_bytes(n_embd, n_ff)
    buf = (
        np.frombuffer(blob, dtype=np.uint8)
        if isinstance(blob, (bytes, bytearray, memoryview))
        else np.asarray(blob, dtype=np.uint8).ravel()
    )
    if buf.size != expected:
        raise ValueError(f"S2 Q2_0 blob size {buf.size} != expected {expected}")

    row_gu = n_embd // 4
    row_d = n_ff // 4
    sc_gu = n_embd // S2_QK
    sc_d = n_ff // S2_QK

    o_gu_c = 0
    o_d_c = 2 * n_ff * row_gu
    o_gu_s = o_d_c + n_embd * row_d
    o_d_s = o_gu_s + 2 * n_ff * sc_gu * 2

    def _unpack(codes_raw: np.ndarray, scales_raw: np.ndarray, rows: int, nb: int) -> np.ndarray:
        c = codes_raw.reshape(rows, nb, 16)
        v0 = (c & np.uint8(3)).astype(np.int8) - 1
        v1 = ((c >> np.uint8(2)) & np.uint8(3)).astype(np.int8) - 1
        v2 = ((c >> np.uint8(4)) & np.uint8(3)).astype(np.int8) - 1
        v3 = ((c >> np.uint8(6)) & np.uint8(3)).astype(np.int8) - 1
        q = np.stack([v0, v1, v2, v3], axis=-1).reshape(rows, nb, S2_QK).astype(np.float32)
        s = scales_raw.copy().view("<f2").astype(np.float32).reshape(rows, nb, 1)
        return (q * s).reshape(rows, nb * S2_QK)

    gu = _unpack(buf[o_gu_c:o_d_c], buf[o_gu_s:o_d_s], 2 * n_ff, sc_gu)
    dn = _unpack(buf[o_d_c:o_gu_s], buf[o_d_s:], n_embd, sc_d)
    gate = np.ascontiguousarray(gu[0::2])
    up = np.ascontiguousarray(gu[1::2])
    return gate, up, dn


# ---------------------------------------------------------------------------
# MTP `rt/` Manifest Parser (`dense.txt`, `dense.bin`, `experts.bin`, `draft_vocab.bin`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MTPTensorInfo:
    name: str
    dtype: str      # "q8_0", "bf16", "f32"
    rows: int
    cols: int
    offset: int
    nbytes: int


@dataclass(frozen=True)
class MTPManifest:
    rt_dir: str
    dense_tensors: Dict[str, MTPTensorInfo]
    dense_order: Tuple[str, ...]
    dense_bin_bytes: int
    experts_bin_bytes: int
    expert_format: str      # "s2_q2_0" or "native"
    n_expert: int
    expert_blob_bytes: int
    draft_vocab_size: int
    draft_vocab_path: Optional[str] = None

    @property
    def n_dense_tensors(self) -> int:
        return len(self.dense_tensors)


REQUIRED_MTP_DENSE_TENSORS = (
    "fc_embedding.weight",
    "fc_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "attn_hyper_connection.hc_norm.weight",
    "attn_hyper_connection.input_mix_weight_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight",
    "attn_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight",
    "mlp_hyper_connection.block_inject_weight.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "mlp.gate.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.shared_expert_gate.weight",
)


def parse_mtp_dir(rt_dir: str, model_cfg: Optional[ModelConfig] = None) -> MTPManifest:
    """Parse Strata `mtp/rt/{dense.txt, dense.bin, experts.bin, draft_vocab.bin}`."""
    mc = model_cfg or ModelConfig()
    root = Path(rt_dir)
    dense_txt = root / "dense.txt"
    dense_bin = root / "dense.bin"
    experts_bin = root / "experts.bin"
    experts_txt = root / "experts.txt"
    vocab_bin = root / "draft_vocab.bin"

    if not dense_txt.is_file():
        raise FileNotFoundError(f"MTP dense.txt not found at {dense_txt}")
    dense_bin_bytes = dense_bin.stat().st_size if dense_bin.is_file() else 0

    tensors: Dict[str, MTPTensorInfo] = {}
    order: List[str] = []
    for raw_line in dense_txt.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f"Malformed dense.txt line: {raw_line!r}")
        name, dtype = parts[0], parts[1]
        rows, cols, off, nbytes = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
        if dtype not in ("q8_0", "bf16", "f32"):
            raise ValueError(f"Unsupported MTP dense dtype {dtype!r} for {name}")
        if dense_bin_bytes > 0 and off + nbytes > dense_bin_bytes:
            raise ValueError(f"MTP tensor {name} exceeds dense.bin size ({off + nbytes} > {dense_bin_bytes})")
        tensors[name] = MTPTensorInfo(name, dtype, rows, cols, off, nbytes)
        order.append(name)

    for req in REQUIRED_MTP_DENSE_TENSORS:
        if req not in tensors:
            raise ValueError(f"MTP dense.txt missing required tensor {req!r}")

    experts_bin_bytes = experts_bin.stat().st_size if experts_bin.is_file() else 0
    expert_format = "s2_q2_0"
    n_expert = mc.n_expert
    blob_bytes = s2_expert_blob_bytes(mc.n_embd, mc.n_ff)
    if experts_txt.is_file():
        meta: Dict[str, str] = {}
        for line in experts_txt.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            kv = s.split()
            if len(kv) >= 2:
                meta[kv[0]] = kv[1]
        if meta.get("format") == "native":
            expert_format = "native"
        if "n_expert" in meta:
            n_expert = int(meta["n_expert"])
        if "blob_bytes" in meta:
            blob_bytes = int(meta["blob_bytes"])

    if experts_bin_bytes > 0 and experts_bin_bytes != n_expert * blob_bytes:
        raise ValueError(
            f"MTP experts.bin size {experts_bin_bytes} != {n_expert} * {blob_bytes} ({n_expert * blob_bytes})"
        )

    draft_vocab_size = mc.n_vocab
    dv_path: Optional[str] = None
    if vocab_bin.is_file():
        sz = vocab_bin.stat().st_size
        if sz % 4 != 0 or sz == 0:
            raise ValueError(f"Invalid draft_vocab.bin size {sz} at {vocab_bin}")
        draft_vocab_size = sz // 4
        dv_path = str(vocab_bin)

    return MTPManifest(
        rt_dir=str(root),
        dense_tensors=tensors,
        dense_order=tuple(order),
        dense_bin_bytes=dense_bin_bytes,
        experts_bin_bytes=experts_bin_bytes,
        expert_format=expert_format,
        n_expert=n_expert,
        expert_blob_bytes=blob_bytes,
        draft_vocab_size=draft_vocab_size,
        draft_vocab_path=dv_path,
    )


def read_mtp_dense_tensor(
    manifest: MTPManifest,
    name: str,
    *,
    dequantize: bool = True,
) -> np.ndarray:
    """Read a dense tensor from `mtp/rt/dense.bin`."""
    t = manifest.dense_tensors[name]
    path = Path(manifest.rt_dir) / "dense.bin"
    with path.open("rb") as fh:
        fh.seek(t.offset)
        raw = fh.read(t.nbytes)
    if len(raw) != t.nbytes:
        raise IOError(f"Short read for MTP tensor {name}")
    if not dequantize:
        return np.frombuffer(raw, dtype=np.uint8).copy()
    if t.dtype == "f32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
        return arr.reshape(t.cols) if t.rows == 1 else arr.reshape(t.rows, t.cols)
    if t.dtype == "bf16":
        return bf16_to_f32(raw, (t.rows, t.cols))
    if t.dtype == "q8_0":
        return dequant_q8_0(raw, t.rows, t.cols)
    raise ValueError(f"Unsupported MTP dtype {t.dtype}")


# ---------------------------------------------------------------------------
# TP=2 / EP=2 Sharding Planner (`MTPShardedWeights`)
# ---------------------------------------------------------------------------

@dataclass
class MTPShardedWeights:
    """2-GPU TP=2 / EP=2 sharding plan & VRAM budget accounting for MTP."""

    tp_size: int
    mtp_window: int
    share_target_lm_head: bool
    draft_vocab_size: int
    dense_vram_per_card: int
    experts_vram_per_card: int
    kv_ring_vram_per_card: int
    scratch_vram_per_card: int
    head_vram_per_card: int

    @property
    def vram_bytes_per_card(self) -> int:
        return (
            self.dense_vram_per_card
            + self.experts_vram_per_card
            + self.kv_ring_vram_per_card
            + self.scratch_vram_per_card
            + self.head_vram_per_card
        )

    @property
    def vram_gib_per_card(self) -> float:
        return self.vram_bytes_per_card / float(1 << 30)

    def vram_breakdown(self) -> Dict[str, Any]:
        return {
            "tp_size": self.tp_size,
            "mtp_window": self.mtp_window,
            "share_target_lm_head": self.share_target_lm_head,
            "draft_vocab_rows_per_card": (self.draft_vocab_size + self.tp_size - 1) // self.tp_size,
            "dense_vram_bytes": self.dense_vram_per_card,
            "experts_vram_bytes": self.experts_vram_per_card,
            "kv_ring_vram_bytes": self.kv_ring_vram_per_card,
            "scratch_vram_bytes": self.scratch_vram_per_card,
            "head_vram_bytes": self.head_vram_per_card,
            "total_vram_bytes_per_card": self.vram_bytes_per_card,
            "total_vram_gib_per_card": self.vram_gib_per_card,
        }

    @classmethod
    def from_manifest(
        cls,
        manifest: MTPManifest,
        *,
        model_cfg: Optional[ModelConfig] = None,
        tp_size: int = 2,
        mtp_window: int = 8192,
        share_target_lm_head: bool = True,
        kv_elem_bytes: int = 2,  # fp16 / int8 ring KV
        head_row_bytes: int = 2100,
    ) -> "MTPShardedWeights":
        mc = model_cfg or ModelConfig()
        # Dense sharding: q_proj, k_proj, v_proj, o_proj, shared_expert.{gate,up,down}, fc_{embedding,hidden}
        sharded_names = {
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.shared_expert.gate_proj.weight",
            "mlp.shared_expert.up_proj.weight",
            "mlp.shared_expert.down_proj.weight",
            "fc_embedding.weight",
            "fc_hidden.weight",
        }
        dense_vram = 0
        for t in manifest.dense_tensors.values():
            if tp_size > 1 and t.name in sharded_names:
                dense_vram += t.nbytes // tp_size
            else:
                dense_vram += t.nbytes

        # 512 routed experts EP-sharded across cards (256/card)
        experts_vram = manifest.experts_bin_bytes // tp_size

        # QSA ring KV cache: (window + 64) * (n_head_kv // tp) * head_dim * 2 (K,V)
        ring_slots = mtp_window + 64
        kv_heads_local = max(1, mc.n_head_kv // tp_size)
        kv_ring_vram = 2 * ring_slots * kv_heads_local * mc.head_dim * kv_elem_bytes

        # Scratch: activations + local draft head logits
        local_dv = (manifest.draft_vocab_size + tp_size - 1) // tp_size
        scratch_vram = local_dv * 4 + 8 * 1024 * 1024

        head_vram = 0 if share_target_lm_head else local_dv * head_row_bytes

        return cls(
            tp_size=tp_size,
            mtp_window=mtp_window,
            share_target_lm_head=share_target_lm_head,
            draft_vocab_size=manifest.draft_vocab_size,
            dense_vram_per_card=dense_vram,
            experts_vram_per_card=experts_vram,
            kv_ring_vram_per_card=kv_ring_vram,
            scratch_vram_per_card=scratch_vram,
            head_vram_per_card=head_vram,
        )


# ---------------------------------------------------------------------------
# Exact MTP Single-Layer Reference Engine (TP=1 & TP=2 Equivalent)
# ---------------------------------------------------------------------------

def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    ms = np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32)
    return (xf / np.sqrt(ms + np.float32(eps)) * w.astype(np.float32)).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (1.0 / (1.0 + np.exp(-np.clip(xf, -80.0, 80.0)))).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (xf * _sigmoid(xf)).astype(np.float32)


def _partial_rope_neox(
    x: np.ndarray,
    pos: int,
    n_rot: int,
    theta: float,
) -> np.ndarray:
    """Partial NeoX RoPE on first `n_rot` channels of [H, HD], matching Qwen3.8 QSA."""
    out = x.astype(np.float32).copy()
    if n_rot <= 0:
        return out
    half = n_rot // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = np.power(np.float64(theta), -(2.0 * idx) / np.float64(n_rot))
    ang = np.float64(pos) * inv_freq
    c = np.cos(ang).astype(np.float32)[None, :]
    s = np.sin(ang).astype(np.float32)[None, :]
    x1 = out[:, :half]
    x2 = out[:, half:n_rot]
    out[:, :half] = x1 * c - x2 * s
    out[:, half:n_rot] = x2 * c + x1 * s
    return out


@dataclass
class HCWeights:
    hc_norm: np.ndarray       # [hc * n_embd]
    w_down: np.ndarray        # [hc_lr, hc * n_embd]
    w_up: np.ndarray          # [hc * n_embd, hc_lr]
    w_inject: Optional[np.ndarray] = None  # [hc, hc * n_embd] or None for final mixer


def _gr_read(R: np.ndarray, hc_w: HCWeights, eps: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact Hyper-Connection read matching Strata gr.cu (`gr_read`).

    Args:
        R: [hc, n_embd] float32 residual stack.
    Returns:
        (mixed [n_embd], inject [hc] or None).
    """
    hc, n_embd = R.shape
    w_norm = hc_w.hc_norm.reshape(hc, n_embd)
    xn = _rms_norm(R, w_norm, eps)  # per-stream RMSNorm [hc, n_embd]
    xn_flat = xn.reshape(hc * n_embd)
    lo = _silu(((xn_flat @ hc_w.w_down.T) / np.float32(hc)).astype(np.float32))
    gate = _sigmoid((lo @ hc_w.w_up.T).astype(np.float32)).reshape(hc, n_embd)
    mixed = np.mean(xn * gate, axis=0, dtype=np.float32)
    inject = (xn_flat @ hc_w.w_inject.T).astype(np.float32) if hc_w.w_inject is not None else None
    return mixed, inject


def _gr_write(R: np.ndarray, block_out: np.ndarray, inject: np.ndarray) -> np.ndarray:
    """Exact Hyper-Connection write matching Strata gr.cu (`gr_write_kernel`)."""
    hc = R.shape[0]
    w = (2.0 * _sigmoid(inject / np.float32(hc))).astype(np.float32)  # [hc]
    return (R + w[:, None] * block_out[None, :]).astype(np.float32)


@dataclass(frozen=True)
class MTPGeometry:
    n_embd: int = 2560
    hc: int = 4
    hc_lr: int = 320
    n_head: int = 24
    n_head_kv: int = 2
    head_dim: int = 256
    n_rot: int = 64
    rope_theta: float = 1e7
    n_expert: int = 512
    n_expert_used: int = 10
    n_ff: int = 640
    vocab: int = 248320
    eps: float = 1e-6
    mtp_window: int = 8192


@dataclass
class MTPModelWeights:
    """In-memory float32 weights for one MTP layer (scaled synthetic or loaded from mtp/rt)."""

    geom: MTPGeometry
    pre_fc_norm_embedding: np.ndarray  # [n_embd]
    pre_fc_norm_hidden: np.ndarray     # [hc * n_embd]
    fc_embedding: np.ndarray           # [n_embd, n_embd]
    fc_hidden: np.ndarray              # [n_embd, n_embd]
    attn_hc: HCWeights
    mlp_hc: HCWeights
    final_hc: HCWeights
    q_proj: np.ndarray                 # [n_head * 2 * head_dim, n_embd]
    k_proj: np.ndarray                 # [n_head_kv * head_dim, n_embd]
    v_proj: np.ndarray                 # [n_head_kv * head_dim, n_embd]
    o_proj: np.ndarray                 # [n_embd, n_head * head_dim]
    q_norm: np.ndarray                 # [head_dim]
    k_norm: np.ndarray                 # [head_dim]
    router_gate: np.ndarray            # [n_expert, n_embd]
    experts_gate: np.ndarray           # [n_expert, n_ff, n_embd]
    experts_up: np.ndarray             # [n_expert, n_ff, n_embd]
    experts_down: np.ndarray           # [n_expert, n_embd, n_ff]
    shared_gate: np.ndarray            # [n_ff, n_embd]
    shared_up: np.ndarray              # [n_ff, n_embd]
    shared_down: np.ndarray            # [n_embd, n_ff]
    shared_expert_gate: np.ndarray     # [n_embd]
    embed_table: np.ndarray            # [vocab, n_embd]
    lm_head: np.ndarray                # [n_dvocab, n_embd]
    draft_vocab: Optional[np.ndarray] = None  # [n_dvocab] int32

    @classmethod
    def make_synthetic(
        cls,
        *,
        n_embd: int = 64,
        hc: int = 4,
        hc_lr: int = 16,
        n_head: int = 8,
        n_head_kv: int = 2,
        head_dim: int = 16,
        n_rot: int = 8,
        n_expert: int = 16,
        n_expert_used: int = 4,
        n_ff: int = 64,
        vocab: int = 128,
        draft_vocab_size: int = 96,
        mtp_window: int = 64,
        head_scale: float = 1.0,
        seed: int = 123,
    ) -> "MTPModelWeights":
        rng = np.random.default_rng(seed)
        geom = MTPGeometry(
            n_embd=n_embd,
            hc=hc,
            hc_lr=hc_lr,
            n_head=n_head,
            n_head_kv=n_head_kv,
            head_dim=head_dim,
            n_rot=n_rot,
            rope_theta=1e7,
            n_expert=n_expert,
            n_expert_used=n_expert_used,
            n_ff=n_ff,
            vocab=vocab,
            eps=1e-6,
            mtp_window=mtp_window,
        )
        hc_dim = hc * n_embd
        s_e = 1.0 / math.sqrt(n_embd)
        s_h = 1.0 / math.sqrt(hc_dim)
        s_lr = 1.0 / math.sqrt(hc_lr)

        def _m(shape: Tuple[int, ...], s: float) -> np.ndarray:
            return (rng.standard_normal(shape) * s).astype(np.float32)

        def _hc(with_inject: bool) -> HCWeights:
            return HCWeights(
                hc_norm=(1.0 + 0.1 * rng.standard_normal(hc_dim)).astype(np.float32),
                w_down=_m((hc_lr, hc_dim), s_h),
                w_up=_m((hc_dim, hc_lr), s_lr),
                w_inject=_m((hc, hc_dim), s_h) if with_inject else None,
            )

        dv = np.sort(rng.choice(vocab, size=draft_vocab_size, replace=False).astype(np.int32))
        full_head = _m((vocab, n_embd), s_e * head_scale)
        return cls(
            geom=geom,
            pre_fc_norm_embedding=(1.0 + 0.1 * rng.standard_normal(n_embd)).astype(np.float32),
            pre_fc_norm_hidden=(1.0 + 0.1 * rng.standard_normal(hc_dim)).astype(np.float32),
            fc_embedding=_m((n_embd, n_embd), s_e),
            fc_hidden=_m((n_embd, n_embd), s_e),
            attn_hc=_hc(True),
            mlp_hc=_hc(True),
            final_hc=_hc(False),
            q_proj=_m((n_head * 2 * head_dim, n_embd), s_e),
            k_proj=_m((n_head_kv * head_dim, n_embd), s_e),
            v_proj=_m((n_head_kv * head_dim, n_embd), s_e),
            o_proj=_m((n_embd, n_head * head_dim), 1.0 / math.sqrt(n_head * head_dim)),
            q_norm=(1.0 + 0.1 * rng.standard_normal(head_dim)).astype(np.float32),
            k_norm=(1.0 + 0.1 * rng.standard_normal(head_dim)).astype(np.float32),
            router_gate=_m((n_expert, n_embd), s_e),
            experts_gate=_m((n_expert, n_ff, n_embd), s_e),
            experts_up=_m((n_expert, n_ff, n_embd), s_e),
            experts_down=_m((n_expert, n_embd, n_ff), 1.0 / math.sqrt(n_ff)),
            shared_gate=_m((n_ff, n_embd), s_e),
            shared_up=_m((n_ff, n_embd), s_e),
            shared_down=_m((n_embd, n_ff), 1.0 / math.sqrt(n_ff)),
            shared_expert_gate=_m((n_embd,), s_e),
            embed_table=_m((vocab, n_embd), 0.2),
            lm_head=full_head[dv].copy(),
            draft_vocab=dv,
        )


@dataclass
class _MTPKVState:
    k_ring: np.ndarray     # [kv_heads_local, ring_slots, head_dim]
    v_ring: np.ndarray     # [kv_heads_local, ring_slots, head_dim]
    slot_pos: np.ndarray   # [ring_slots] int64 (-1 = empty)


class _MTPShard:
    """One GPU shard of the MTP layer (TP=2 QSA/shared/head + EP=2 routed experts)."""

    def __init__(self, weights: MTPModelWeights, rank: int, tp_size: int) -> None:
        self.geom = weights.geom
        self.rank = rank
        self.tp_size = tp_size
        g = self.geom

        assert g.n_head % tp_size == 0
        assert g.n_head_kv % tp_size == 0
        assert g.n_expert % tp_size == 0
        assert g.n_ff % tp_size == 0
        assert g.n_embd % tp_size == 0

        self.n_head_local = g.n_head // tp_size
        self.n_kv_local = g.n_head_kv // tp_size
        self.n_ff_local = g.n_ff // tp_size
        self.ring_slots = g.mtp_window + 64

        # Row-parallel fc_embedding / fc_hidden along input n_embd
        e_lo = rank * (g.n_embd // tp_size)
        e_hi = (rank + 1) * (g.n_embd // tp_size)
        self.embd_slice = (e_lo, e_hi)
        self.fc_embedding = weights.fc_embedding[:, e_lo:e_hi].copy()
        self.fc_hidden = weights.fc_hidden[:, e_lo:e_hi].copy()

        # Replicated norms & HC weights
        self.pre_fc_norm_embedding = weights.pre_fc_norm_embedding.copy()
        self.pre_fc_norm_hidden = weights.pre_fc_norm_hidden.copy()
        self.attn_hc = weights.attn_hc
        self.mlp_hc = weights.mlp_hc
        self.final_hc = weights.final_hc
        self.q_norm = weights.q_norm.copy()
        self.k_norm = weights.k_norm.copy()
        self.router_gate = weights.router_gate.copy()
        self.shared_expert_gate = weights.shared_expert_gate.copy()
        self.embed_table = weights.embed_table

        # Sharded QSA projections (Q holds [Q, gate] interleaved per head: 2*head_dim per head)
        q_lo = rank * self.n_head_local * 2 * g.head_dim
        q_hi = (rank + 1) * self.n_head_local * 2 * g.head_dim
        o_lo = rank * self.n_head_local * g.head_dim
        o_hi = (rank + 1) * self.n_head_local * g.head_dim
        kv_lo = rank * self.n_kv_local * g.head_dim
        kv_hi = (rank + 1) * self.n_kv_local * g.head_dim
        self.q_proj = weights.q_proj[q_lo:q_hi, :].copy()
        self.k_proj = weights.k_proj[kv_lo:kv_hi, :].copy()
        self.v_proj = weights.v_proj[kv_lo:kv_hi, :].copy()
        self.o_proj = weights.o_proj[:, o_lo:o_hi].copy()

        # EP=2 routed experts slice
        ex_per = g.n_expert // tp_size
        self.expert_lo = rank * ex_per
        self.expert_hi = (rank + 1) * ex_per
        self.experts_gate = weights.experts_gate[self.expert_lo:self.expert_hi].copy()
        self.experts_up = weights.experts_up[self.expert_lo:self.expert_hi].copy()
        self.experts_down = weights.experts_down[self.expert_lo:self.expert_hi].copy()

        # TP=2 shared expert slice
        ff_lo = rank * self.n_ff_local
        ff_hi = (rank + 1) * self.n_ff_local
        self.shared_gate = weights.shared_gate[ff_lo:ff_hi, :].copy()
        self.shared_up = weights.shared_up[ff_lo:ff_hi, :].copy()
        self.shared_down = weights.shared_down[:, ff_lo:ff_hi].copy()

        # Vocab-sharded draft head (sharing target's sharded LM head)
        n_dv = weights.lm_head.shape[0]
        full_dv = (
            weights.draft_vocab
            if weights.draft_vocab is not None
            else np.arange(n_dv, dtype=np.int32)
        )
        v_splits = np.array_split(np.arange(n_dv), tp_size)
        local_idx = v_splits[rank]
        self.lm_head_local = weights.lm_head[local_idx].copy()
        self.draft_vocab_local = full_dv[local_idx].copy()

        self._kv: Dict[int, _MTPKVState] = {}

    def _kv_state(self, seq_id: int) -> _MTPKVState:
        st = self._kv.get(seq_id)
        if st is None:
            st = _MTPKVState(
                k_ring=np.zeros((self.n_kv_local, self.ring_slots, self.geom.head_dim), dtype=np.float32),
                v_ring=np.zeros((self.n_kv_local, self.ring_slots, self.geom.head_dim), dtype=np.float32),
                slot_pos=np.full((self.ring_slots,), -1, dtype=np.int64),
            )
            self._kv[seq_id] = st
        return st

    def reset_sequence(self, seq_id: int) -> None:
        st = self._kv.get(seq_id)
        if st is not None:
            st.slot_pos.fill(-1)

    def fc_embedding_partial(self, en: np.ndarray) -> np.ndarray:
        lo, hi = self.embd_slice
        return (en[lo:hi] @ self.fc_embedding.T).astype(np.float32)

    def fc_hidden_partial(self, hn: np.ndarray) -> np.ndarray:
        lo, hi = self.embd_slice
        # hn: [hc, n_embd] -> [hc, n_embd] partial
        return (hn[:, lo:hi] @ self.fc_hidden.T).astype(np.float32)

    def qsa_append_and_attend_partial(
        self,
        seq_id: int,
        mixed: np.ndarray,
        pos: int,
        kv_only: bool = False,
    ) -> Optional[np.ndarray]:
        g = self.geom
        hd = g.head_dim
        st = self._kv_state(seq_id)

        k_cur = (mixed @ self.k_proj.T).reshape(self.n_kv_local, hd)
        v_cur = (mixed @ self.v_proj.T).reshape(self.n_kv_local, hd)
        k_cur = _partial_rope_neox(_rms_norm(k_cur, self.k_norm, g.eps), pos, g.n_rot, g.rope_theta)

        slot = pos % self.ring_slots
        st.k_ring[:, slot, :] = k_cur
        st.v_ring[:, slot, :] = v_cur
        st.slot_pos[slot] = pos

        if kv_only:
            return None

        qfull = (mixed @ self.q_proj.T).reshape(self.n_head_local, 2, hd)
        q_cur = _partial_rope_neox(_rms_norm(qfull[:, 0, :], self.q_norm, g.eps), pos, g.n_rot, g.rope_theta)
        q_gate = qfull[:, 1, :]  # [n_head_local, hd]

        # Windowed dense causal attention over valid positions in [max(0, pos - window + 1), pos]
        lo = max(0, pos - g.mtp_window + 1)
        cand_pos = np.arange(lo, pos + 1, dtype=np.int64)
        cand_slots = cand_pos % self.ring_slots
        valid = st.slot_pos[cand_slots] == cand_pos
        valid_slots = cand_slots[valid]

        gqa = self.n_head_local // self.n_kv_local
        scale = np.float32(1.0 / math.sqrt(hd))
        attn_out = np.zeros((self.n_head_local, hd), dtype=np.float32)
        if valid_slots.size > 0:
            for kvh in range(self.n_kv_local):
                kk = st.k_ring[kvh, valid_slots, :]  # [L, hd]
                vv = st.v_ring[kvh, valid_slots, :]
                for gi in range(gqa):
                    qh = kvh * gqa + gi
                    scores = (q_cur[qh] @ kk.T) * scale
                    m = np.max(scores)
                    ex = np.exp(scores - m)
                    probs = ex / np.sum(ex)
                    attn_out[qh] = (probs @ vv).astype(np.float32)

        gated = (attn_out * _sigmoid(q_gate)).reshape(self.n_head_local * hd)
        return (gated @ self.o_proj.T).astype(np.float32)

    def moe_partial(
        self,
        mixed: np.ndarray,
        expert_ids: np.ndarray,
        expert_weights: np.ndarray,
    ) -> np.ndarray:
        """Compute local EP routed experts + local TP shared expert contribution."""
        acc = np.zeros((self.geom.n_embd,), dtype=np.float32)
        # Routed experts owned by this shard
        for idx_i, eid in enumerate(expert_ids):
            e = int(eid)
            if self.expert_lo <= e < self.expert_hi:
                loc = e - self.expert_lo
                h_act = _silu(mixed @ self.experts_gate[loc].T) * (mixed @ self.experts_up[loc].T)
                out_e = (h_act @ self.experts_down[loc].T).astype(np.float32)
                acc += np.float32(expert_weights[idx_i]) * out_e
        # Shared expert TP partial (scaled by scalar sigmoid gate)
        sh_act = _silu(mixed @ self.shared_gate.T) * (mixed @ self.shared_up.T)
        sh_out = (sh_act @ self.shared_down.T).astype(np.float32)
        sh_g = float(_sigmoid(np.dot(mixed, self.shared_expert_gate)))
        acc += np.float32(sh_g) * sh_out
        return acc

    def head_local_stats(self, sample_h: np.ndarray) -> Tuple[int, float, float, np.ndarray]:
        """Compute local draft logits -> (argmax_token_id, max_logit, logsumexp, logits)."""
        logits = (sample_h @ self.lm_head_local.T).astype(np.float32)
        best_i = int(np.argmax(logits))
        max_v = float(logits[best_i])
        lse = max_v + math.log(float(np.sum(np.exp(logits.astype(np.float64) - max_v))))
        tok_id = int(self.draft_vocab_local[best_i])
        return tok_id, max_v, lse, logits


class MTPEngine:
    """Reference MTP execution engine supporting TP=1 unsharded and TP=2/EP=2 sharded runs."""

    def __init__(
        self,
        weights: MTPModelWeights,
        *,
        tp_size: int = 2,
        hnorm_per_stream: bool = False,
    ) -> None:
        self.geom = weights.geom
        self.tp_size = tp_size
        self.hnorm_per_stream = hnorm_per_stream
        self.shards = [_MTPShard(weights, rank=r, tp_size=tp_size) for r in range(tp_size)]

    def reset_sequence(self, seq_id: int) -> None:
        for sh in self.shards:
            sh.reset_sequence(seq_id)

    def _expand_hidden(self, hidden: np.ndarray) -> np.ndarray:
        """Accept either [hc, n_embd], [hc * n_embd], or [n_embd] (broadcast to hc streams)."""
        h = np.asarray(hidden, dtype=np.float32)
        hc, n_embd = self.geom.hc, self.geom.n_embd
        if h.shape == (hc, n_embd):
            return h.copy()
        if h.shape == (hc * n_embd,):
            return h.reshape(hc, n_embd).copy()
        if h.shape == (n_embd,):
            return np.broadcast_to(h[None, :], (hc, n_embd)).copy()
        raise ValueError(f"Unsupported hidden shape {h.shape} for hc={hc}, n_embd={n_embd}")

    def _route_top_k(self, mixed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact MoE router matching Strata router_top10.cu (softmax over all -> top-k -> clamp renorm)."""
        g = self.geom
        logits = (mixed @ self.shards[0].router_gate.T).astype(np.float64)
        logits -= np.max(logits)
        ex = np.exp(logits)
        probs = ex / np.sum(ex)
        # Stable descending argsort with lowest-index tie break
        order = np.lexsort((np.arange(g.n_expert), -probs))
        ids = order[: g.n_expert_used].astype(np.int32)
        w = probs[ids]
        denom = max(float(np.sum(w)), 2.0 ** -14)
        return ids, (w / denom).astype(np.float32)

    def forward_step(
        self,
        seq_id: int,
        R_in: np.ndarray,
        token_id: int,
        pos: int,
        *,
        kv_only: bool = False,
    ) -> Tuple[np.ndarray, int, float, Optional[np.ndarray]]:
        """Run one MTP layer step on (R_in, token_id, pos).

        Returns:
            (R_out [hc, n_embd], next_token_id, top1_prob, sample_h [n_embd] or None)
        """
        g = self.geom
        sh0 = self.shards[0]
        R0 = self._expand_hidden(R_in)

        # 1. Input fusion: pre_fc_norm_embedding + pre_fc_norm_hidden -> fc_embedding + fc_hidden
        emb = sh0.embed_table[int(token_id)].astype(np.float32)
        en = _rms_norm(emb, sh0.pre_fc_norm_embedding, g.eps)
        e2 = sum((sh.fc_embedding_partial(en) for sh in self.shards))

        if self.hnorm_per_stream:
            hn = _rms_norm(R0, sh0.pre_fc_norm_hidden.reshape(g.hc, g.n_embd), g.eps)
        else:
            hn = _rms_norm(R0.reshape(g.hc * g.n_embd), sh0.pre_fc_norm_hidden, g.eps).reshape(
                g.hc, g.n_embd
            )
        h2 = sum((sh.fc_hidden_partial(hn) for sh in self.shards))
        R = (h2 + e2[None, :]).astype(np.float32)

        # 2. Attention HC read
        mixed_attn, inj_attn = _gr_read(R, sh0.attn_hc, g.eps)

        # 3. Sharded QSA windowed attention + AllReduce(sum)
        partials = [
            sh.qsa_append_and_attend_partial(seq_id, mixed_attn, pos, kv_only=kv_only)
            for sh in self.shards
        ]
        if kv_only:
            return R, -1, 0.0, None
        bo = sum(partials)  # type: ignore[arg-type]

        # 4. Attention HC write
        assert inj_attn is not None
        R = _gr_write(R, bo, inj_attn)

        # 5. MLP HC read
        mixed_mlp, inj_mlp = _gr_read(R, sh0.mlp_hc, g.eps)

        # 6. Sharded MoE (EP=2 routed experts + TP=2 shared expert) + AllReduce(sum)
        e_ids, e_w = self._route_top_k(mixed_mlp)
        y_moe = sum((sh.moe_partial(mixed_mlp, e_ids, e_w) for sh in self.shards))

        # 7. MLP HC write
        assert inj_mlp is not None
        R = _gr_write(R, y_moe, inj_mlp)

        # 8. Final HC mixer
        sample_h, _ = _gr_read(R, sh0.final_hc, g.eps)

        # 9. Vocab-sharded draft head exact global argmax + exact top-1 softmax probability
        local_stats = [sh.head_local_stats(sample_h) for sh in self.shards]
        # Exact global log-sum-exp across shards
        max_lse = max(s[2] for s in local_stats)
        global_lse = max_lse + math.log(sum(math.exp(s[2] - max_lse) for s in local_stats))
        # Deterministic tie-break: higher logit, then lower token id
        best_tok, best_val = local_stats[0][0], local_stats[0][1]
        for tok_r, val_r, _, _ in local_stats[1:]:
            if val_r > best_val or (val_r == best_val and tok_r < best_tok):
                best_tok, best_val = tok_r, val_r
        top1_prob = float(math.exp(best_val - global_lse))
        return R, best_tok, top1_prob, sample_h

    def rollout(
        self,
        seq_id: int,
        R_in: np.ndarray,
        anchor_token: int,
        pos: int,
        *,
        max_steps: int = 7,
        spec_min_p: float = 0.65,
    ) -> Tuple[List[int], List[float], np.ndarray]:
        """Autoregressive 1..max_steps MTP rollout with exact `--spec-min-p` early stopping.

        Matches Strata `mtp.cpp:2006-2028`:
          Step 0 always produces draft 0 and prob 0.
          Before step j >= 1, continues iff prob_{j-1} >= spec_min_p.
        """
        steps = max(1, int(max_steps))
        drafts: List[int] = []
        probs: List[float] = []
        r_cur = self._expand_hidden(R_in)
        tok_cur = int(anchor_token)
        last_sample_h = np.zeros((self.geom.n_embd,), dtype=np.float32)

        for j in range(steps):
            r_next, tok_next, p_next, sample_h = self.forward_step(
                seq_id, r_cur, tok_cur, pos + j, kv_only=False
            )
            drafts.append(int(tok_next))
            probs.append(float(p_next))
            if sample_h is not None:
                last_sample_h = sample_h
            r_cur = r_next
            tok_cur = int(tok_next)
            if p_next < spec_min_p:
                break

        return drafts, probs, last_sample_h


# ---------------------------------------------------------------------------
# MTPDrafter (DrafterProtocol implementation)
# ---------------------------------------------------------------------------

class MTPDrafter(BaseDrafter):
    """Sharded TP=2 / EP=2 MTP drafter implementing DrafterProtocol."""

    name: str = "mtp"

    def __init__(
        self,
        cfg: Optional[DrafterConfig] = None,
        *,
        mtp_dir: Optional[str] = None,
        model_cfg: Optional[ModelConfig] = None,
        weights: Optional[MTPModelWeights] = None,
        sharded: Optional[bool] = None,
        tp_size: Optional[int] = None,
        share_target_lm_head: bool = True,
        hnorm_per_stream: bool = False,
        controller: Optional[AdaptiveSpecController] = None,
    ) -> None:
        self.cfg = cfg or DrafterConfig(kind="mtp")
        self.model_cfg = model_cfg or ModelConfig()
        self.mtp_dir = mtp_dir or self.cfg.mtp_dir
        self.sharded = self.cfg.sharded if sharded is None else bool(sharded)
        self.tp_size = (2 if self.sharded else 1) if tp_size is None else int(tp_size)
        self.share_target_lm_head = share_target_lm_head
        self.hnorm_per_stream = hnorm_per_stream

        self.manifest: Optional[MTPManifest] = None
        self.sharding_plan: Optional[MTPShardedWeights] = None
        self.draft_vocab: Optional[np.ndarray] = None
        self.engine: Optional[MTPEngine] = None

        if weights is not None:
            self.engine = MTPEngine(
                weights, tp_size=self.tp_size, hnorm_per_stream=hnorm_per_stream
            )
            self.draft_vocab = weights.draft_vocab
            self._vram_override = self._estimate_synthetic_vram(weights)
        else:
            self._vram_override = None
            if self.mtp_dir and os.path.isdir(self.mtp_dir) and os.path.isfile(os.path.join(self.mtp_dir, "dense.txt")):
                self.manifest = parse_mtp_dir(self.mtp_dir, self.model_cfg)
                if self.manifest.draft_vocab_path:
                    self.draft_vocab = load_draft_vocab(self.manifest.draft_vocab_path)
                self.sharding_plan = MTPShardedWeights.from_manifest(
                    self.manifest,
                    model_cfg=self.model_cfg,
                    tp_size=self.tp_size,
                    mtp_window=self.cfg.mtp_window,
                    share_target_lm_head=share_target_lm_head,
                )

        max_k = max(1, int(self.cfg.max_draft_tokens))
        self.controller = controller or AdaptiveSpecController(
            min_k=1,
            max_k=max_k,
            init_k=max_k,
            init_min_p=self.cfg.spec_min_p,
            parallel_draft=False,
        )
        self._last_proposal: Dict[int, DraftProposal] = {}
        self._last_hidden_by_seq: Dict[int, np.ndarray] = {}

    def _estimate_synthetic_vram(self, w: MTPModelWeights) -> int:
        dense = (
            w.q_proj.nbytes + w.k_proj.nbytes + w.v_proj.nbytes + w.o_proj.nbytes
            + w.shared_gate.nbytes + w.shared_up.nbytes + w.shared_down.nbytes
            + w.fc_embedding.nbytes + w.fc_hidden.nbytes
        ) // self.tp_size
        experts = (w.experts_gate.nbytes + w.experts_up.nbytes + w.experts_down.nbytes) // self.tp_size
        return int(dense + experts)

    def vram_bytes_per_card(self) -> int:
        if self.sharding_plan is not None:
            return self.sharding_plan.vram_bytes_per_card
        if self._vram_override is not None:
            return self._vram_override
        return 0

    def reset_sequence(self, seq_id: int) -> None:
        if self.engine is not None:
            self.engine.reset_sequence(seq_id)
        self._last_proposal.pop(seq_id, None)
        self._last_hidden_by_seq.pop(seq_id, None)

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        # MTP prefill warms its QSA ring KV cache for cells [start_pos .. start_pos + n - 1]
        if self.engine is None or tap_hiddens is None:
            return
        hs = np.asarray(tap_hiddens, dtype=np.float32)
        n = min(len(tokens), hs.shape[0])
        for i in range(n):
            self.engine.forward_step(seq_id, hs[i], int(tokens[i]), start_pos + i, kv_only=True)
        if n > 0:
            self._last_hidden_by_seq[seq_id] = hs[n - 1]

    def propose(
        self,
        seq_id: int,
        anchor_token: int,
        pos: int,
        context_tokens: Sequence[int],
        last_hidden: Optional[np.ndarray] = None,
        tap_hidden: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        t0 = time.perf_counter()
        if self.engine is None:
            raise RuntimeError(
                "MTPDrafter has parsed manifest metadata only; bind weights/engine before calling propose()."
            )
        h_in = last_hidden if last_hidden is not None else self._last_hidden_by_seq.get(seq_id)
        if h_in is None:
            h_in = np.zeros((self.engine.geom.hc, self.engine.geom.n_embd), dtype=np.float32)

        max_steps = min(self.cfg.max_draft_tokens, self.controller.effective_spec_k)
        # Respect explicit config spec_min_p when caller configured it (or adaptive threshold)
        min_p = float(self.cfg.spec_min_p)
        toks, probs, _ = self.engine.rollout(
            seq_id,
            h_in,
            anchor_token=anchor_token,
            pos=pos,
            max_steps=max_steps,
            spec_min_p=min_p,
        )
        draft_ms = (time.perf_counter() - t0) * 1e3
        prop = DraftProposal(
            tokens=toks,
            confidences=probs,
            source="mtp",
            draft_ms=draft_ms,
        )
        self._last_proposal[seq_id] = prop
        return prop

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        if outcome.last_hidden is not None:
            self._last_hidden_by_seq[seq_id] = np.asarray(outcome.last_hidden, dtype=np.float32)
        prop = self._last_proposal.pop(seq_id, None)
        if prop is not None:
            self.controller.observe(prop, outcome)

    def stats(self) -> Dict[str, Any]:
        out = self.controller.metrics(vram_bytes_per_card=self.vram_bytes_per_card())
        out.update(
            {
                "name": self.name,
                "sharded": self.sharded,
                "tp_size": self.tp_size,
                "mtp_window": self.cfg.mtp_window,
                "spec_min_p": self.cfg.spec_min_p,
            }
        )
        if self.sharding_plan is not None:
            out["vram_breakdown"] = self.sharding_plan.vram_breakdown()
        return out


# ---------------------------------------------------------------------------
# Custom gfx1100 AMDGPU Bare-Metal Kernels for MTP (Offline Compiled)
# ---------------------------------------------------------------------------

def mtp_hc_mix_read_src(
    n_embd: int = 2560,
    hc: int = 4,
    hc_lr: int = 320,
    kernel_name: str = "mtp_hc_mix_read",
) -> str:
    """RDNA3 gfx1100 fused Hyper-Connection BF16 low-rank bottleneck down/inject.

    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = do_inject`.
    """
    hc_dim = hc * n_embd
    return RDNA3_PRELUDE + rf"""
// Phase 1: BF16 low-rank down projection lo[k] = silu((xn . w_down[k]) / hc).
// Grid: {hc_lr + hc} workgroups of 256 threads (first {hc_lr} compute lo, last {hc} compute inject).
KERNEL({kernel_name}, 256)(
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    const float* __restrict__ xn,
    const u16* __restrict__ w_down,
    const u16* __restrict__ w_inject,
    const i32* __restrict__ params
) {{
  const i32 do_inject = params[0];
  const u32 k = wg_id();
  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;
  __attribute__((shared)) float part[8];

  if (k < {hc_lr}u) {{
    const u16* row = w_down + (u64)k * {hc_dim}u;
    float acc = 0.0f;
    for (u32 i = th; i < {hc_dim}u; i += 256u) {{
      acc = __builtin_fmaf(xn[i], bf16_to_f32(ld_u16((const u8*)(row + i))), acc);
    }}
    acc = wave_sum(acc);
    if (lane == 0u) part[wave] = acc;
    BAR();
    if (th == 0u) {{
      float tot = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
      lo_out[k] = fast_silu(tot * {1.0 / hc:.9f}f);
    }}
  }} else if (do_inject && k < {hc_lr + hc}u) {{
    const u32 c = k - {hc_lr}u;
    const u16* row = w_inject + (u64)c * {hc_dim}u;
    float acc = 0.0f;
    for (u32 i = th; i < {hc_dim}u; i += 256u) {{
      acc = __builtin_fmaf(xn[i], bf16_to_f32(ld_u16((const u8*)(row + i))), acc);
    }}
    acc = wave_sum(acc);
    if (lane == 0u) part[wave] = acc;
    BAR();
    if (th == 0u) {{
      inj_out[c] = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
    }}
  }}
}}
"""


def mtp_s2_q2_moe_gemv_src(
    n_in: int = 2560,
    n_out: int = 1280,
    kernel_name: str = "mtp_s2_q2_moe_gemv",
) -> str:
    """RDNA3 gfx1100 S2 Q2_0 2-bit expert GEMV using v_dot4_i32_iu8 (sudot4).

    Unpacks 64-weight Q2_0 blocks (16 B of 2-bit codes + fp16 scale) and computes
    sum((c - 1) * dw * xq * dx) = dw * dx * (dot4_us(c, xq) - sum(xq)) in Wave32!
    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = rows`.
    """
    assert n_in % 64 == 0
    n_blk64 = n_in // 64
    row_code_bytes = n_in // 4
    return RDNA3_PRELUDE + rf"""
// One Wave32 per output row, 4 waves (128 threads) per workgroup.
KERNEL({kernel_name}, 128)(
    float* __restrict__ y,
    const u8* __restrict__ codes,
    const u16* __restrict__ scales,
    const i8* __restrict__ xq,
    const float* __restrict__ xd,
    const i32* __restrict__ params
) {{
  const i32 rows = params[0];
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 row = wg_id() * 4u + wave;
  if ((i32)row >= rows) return;

  const u8* crow = codes + (u64)row * {row_code_bytes}u;
  const u16* srow = scales + (u64)row * {n_blk64}u;
  float acc = 0.0f;

  // Each lane handles strided 64-weight blocks (16 code bytes = 4 dwords, spanning 2 x 32-elem act blocks)
  for (u32 b = lane; b < {n_blk64}u; b += 32u) {{
    const float dw = f16_to_f32(ld_u16((const u8*)(srow + b)));
    const u32x4 raw = ld_u32x4(crow + (u64)b * 16u);
    const u32 words[4] = {{ raw.x, raw.y, raw.z, raw.w }};

    // Two 32-element activation sub-blocks per 64-weight Q2_0 block
    #pragma unroll
    for (u32 half = 0u; half < 2u; half++) {{
      const u32 act_blk = b * 2u + half;
      const float dx = xd[act_blk];
      const u8* xp = (const u8*)(xq + (u64)act_blk * 32u);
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

      // Unpack 8 bytes -> 32 2-bit codes in 8 packed u8x4 words for dot4_us
      const u32 w0 = words[half * 2u];
      const u32 w1 = words[half * 2u + 1u];
      const u32 xw[8] = {{ x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w }};
      i32 isum = 0;
      #pragma unroll
      for (u32 bi = 0u; bi < 4u; bi++) {{
        const u32 byte0 = (w0 >> (bi * 8u)) & 0xffu;
        const u32 byte1 = (w1 >> (bi * 8u)) & 0xffu;
        const u32 c0 = (byte0 & 3u) | (((byte0 >> 2) & 3u) << 8) | (((byte0 >> 4) & 3u) << 16) | (((byte0 >> 6) & 3u) << 24);
        const u32 c1 = (byte1 & 3u) | (((byte1 >> 2) & 3u) << 8) | (((byte1 >> 4) & 3u) << 16) | (((byte1 >> 6) & 3u) << 24);
        isum = dot4_us(c0, xw[bi], isum);
        isum = dot4_us(c1, xw[4u + bi], isum);
      }}
      acc = __builtin_fmaf(dw * dx, (float)(isum - xsum), acc);
    }}
  }}

  const float sum = wave_sum(acc);
  if (lane == 0u) y[row] = sum;
}}
"""


def mtp_window_qsa_attn_src(
    n_head_local: int = 12,
    head_dim: int = 256,
    mtp_window: int = 8192,
    kernel_name: str = "mtp_window_qsa_attn",
) -> str:
    """RDNA3 gfx1100 Wave32 online-softmax QSA attention over `--mtp-window 8192` ring KV + output sigmoid gate.

    One workgroup of 128 threads (4 Wave32s) per 4 query heads (3 workgroups for 12 local heads):
      - Each lane owns 8 dims (256 / 32 = 8) of Q, O, and Q_gate in VGPRs.
      - Streams ring K/V through 2 KB of LDS using d16-safe aligned u32 loads -> 0 register spills!
      - Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = cur_pos`.
    """
    assert head_dim == 256
    ring_slots = mtp_window + 64
    scale = 1.0 / math.sqrt(head_dim)
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 128)(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ q_gate,
    const u16* __restrict__ k_ring,
    const u16* __restrict__ v_ring,
    const i32* __restrict__ params
) {{
  const i32 cur_pos = params[0];
  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;
  const u32 qh = wg_id() * 4u + wave;

  __attribute__((shared)) float s_k[256];
  __attribute__((shared)) float s_v[256];

  float qv[8], ov[8];
  #pragma unroll
  for (u32 e = 0u; e < 8u; e++) {{
    qv[e] = (qh < {n_head_local}u) ? (q[(u64)qh * 256u + lane * 8u + e] * {scale:.9f}f) : 0.0f;
    ov[e] = 0.0f;
  }}

  float m_cur = -3.0e38f;
  float l_cur = 0.0f;
  i32 lo = cur_pos - ({mtp_window} - 1);
  if (lo < 0) lo = 0;

  for (i32 kp = lo; kp <= cur_pos; kp++) {{
    const u32 slot = (u32)(kp % {ring_slots});
    const u64 base = (u64)slot * 256u;
    // 128 threads load 256 fp16 elements (2 per thread = 1 aligned u32) into LDS (gfx1100 d16-safe)
    const u32 kp2 = ld_u32((const u8*)(k_ring + base + th * 2u));
    const u32 vp2 = ld_u32((const u8*)(v_ring + base + th * 2u));
    s_k[th * 2u + 0u] = f16_to_f32(kp2 & 0xffffu);
    s_k[th * 2u + 1u] = f16_to_f32(kp2 >> 16);
    s_v[th * 2u + 0u] = f16_to_f32(vp2 & 0xffffu);
    s_v[th * 2u + 1u] = f16_to_f32(vp2 >> 16);
    BAR();

    if (qh < {n_head_local}u) {{
      float dot = 0.0f;
      #pragma unroll
      for (u32 e = 0u; e < 8u; e++) dot = __builtin_fmaf(qv[e], s_k[lane * 8u + e], dot);
      const float score = wave_sum(dot);
      const float m_new = __builtin_fmaxf(m_cur, score);
      const float alpha = (m_cur <= -2.0e38f) ? 0.0f : fast_expf(m_cur - m_new);
      const float p = fast_expf(score - m_new);
      l_cur = l_cur * alpha + p;
      m_cur = m_new;
      #pragma unroll
      for (u32 e = 0u; e < 8u; e++) ov[e] = __builtin_fmaf(p, s_v[lane * 8u + e], ov[e] * alpha);
    }}
    BAR();
  }}

  if (qh < {n_head_local}u) {{
    const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    #pragma unroll
    for (u32 e = 0u; e < 8u; e++) {{
      const u64 idx = (u64)qh * 256u + lane * 8u + e;
      const float g = fast_sigmoid(q_gate[idx]);
      out[idx] = (ov[e] * inv_l) * g;
    }}
  }}
}}
"""


def mtp_hc_mix_read(
    xn: Any,
    w_down: Any,
    w_inject: Any,
    params: Any,
    *,
    n_embd: int = 2560,
    hc: int = 4,
    hc_lr: int = 320,
) -> Tuple[Any, Any]:
    """Launch RDNA3 `mtp_hc_mix_read` via TinyGrad `Tensor.custom_kernel` -> (lo_out [hc_lr], inj_out [hc])."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = xn.device, get_device_arch(xn.device)
    kname = f"mtp_hc_mix_read_e{n_embd}_hc{hc}_lr{hc_lr}"
    src = mtp_hc_mix_read_src(n_embd=n_embd, hc=hc, hc_lr=hc_lr, kernel_name=kname)
    lo_out = Tensor.empty(hc_lr, dtype=dtypes.float32, device=dev)
    inj_out = Tensor.empty(hc, dtype=dtypes.float32, device=dev)
    est = Estimates(ops=(hc_lr + hc) * hc * n_embd * 2, mem=(hc_lr + hc) * hc * n_embd * 2)
    outs = lo_out.custom_kernel(
        inj_out, xn.reshape(-1), w_down.reshape(-1), w_inject.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, hc_lr + hc, 256, est, arch=arch),
    )
    return outs[0], outs[1]


def mtp_s2_q2_moe_gemv(
    codes: Any,
    scales: Any,
    xq: Any,
    xd: Any,
    params: Any,
    *,
    n_in: int = 2560,
    n_out: int = 1280,
) -> Any:
    """Launch RDNA3 `mtp_s2_q2_moe_gemv` via TinyGrad `Tensor.custom_kernel` -> [n_out] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = codes.device, get_device_arch(codes.device)
    kname = f"mtp_s2_q2_moe_gemv_k{n_in}"
    src = mtp_s2_q2_moe_gemv_src(n_in=n_in, n_out=n_out, kernel_name=kname)
    y = Tensor.empty(n_out, dtype=dtypes.float32, device=dev)
    n_wg = (n_out + 3) // 4
    est = Estimates(ops=n_out * n_in * 2, mem=n_out * (n_in // 4 + (n_in // 64) * 2))
    return y.custom_kernel(
        codes.reshape(-1), scales.reshape(-1), xq.reshape(-1), xd.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, 128, est, arch=arch),
    )[0]


def mtp_window_qsa_attn(
    q: Any,
    q_gate: Any,
    k_ring: Any,
    v_ring: Any,
    params: Any,
    *,
    n_head_local: int = 12,
    head_dim: int = 256,
    mtp_window: int = 8192,
) -> Any:
    """Launch RDNA3 `mtp_window_qsa_attn` via TinyGrad `Tensor.custom_kernel` -> [n_head_local, head_dim] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = q.device, get_device_arch(q.device)
    kname = f"mtp_window_qsa_attn_h{n_head_local}_w{mtp_window}"
    src = mtp_window_qsa_attn_src(
        n_head_local=n_head_local, head_dim=head_dim, mtp_window=mtp_window, kernel_name=kname,
    )
    out = Tensor.empty(n_head_local * head_dim, dtype=dtypes.float32, device=dev)
    n_wg = (n_head_local + 3) // 4
    est = Estimates(ops=n_head_local * mtp_window * head_dim * 4, mem=mtp_window * head_dim * 4)
    return out.custom_kernel(
        q.reshape(-1), q_gate.reshape(-1), k_ring.reshape(-1), v_ring.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, 128, est, arch=arch),
    )[0].reshape(n_head_local, head_dim)


def compile_all_mtp_kernels(
    *,
    arch: str = DEFAULT_ARCH,
    clang_path: Optional[str] = None,
    verify_tinygrad_llvm: bool = True,
) -> Dict[str, KernelInspection]:
    """Offline-compile all 3 custom MTP gfx1100 kernels and return ISA/ELF inspections."""
    sources = {
        "mtp_hc_mix_read": mtp_hc_mix_read_src(),
        "mtp_s2_q2_moe_gemv": mtp_s2_q2_moe_gemv_src(),
        "mtp_window_qsa_attn": mtp_window_qsa_attn_src(),
    }
    return {
        name: compile_and_inspect_gfx1100(
            src, name, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm
        )
        for name, src in sources.items()
    }


__all__ = [
    "S2_QK",
    "s2_expert_blob_bytes",
    "pack_s2_q2_0_expert",
    "dequant_s2_q2_0_expert",
    "MTPTensorInfo",
    "MTPManifest",
    "REQUIRED_MTP_DENSE_TENSORS",
    "parse_mtp_dir",
    "read_mtp_dense_tensor",
    "MTPShardedWeights",
    "HCWeights",
    "MTPGeometry",
    "MTPModelWeights",
    "MTPEngine",
    "MTPDrafter",
    "mtp_hc_mix_read_src",
    "mtp_s2_q2_moe_gemv_src",
    "mtp_window_qsa_attn_src",
    "compile_all_mtp_kernels",
]

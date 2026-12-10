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

    Vectorized `ld_f32x4` + `ld_u32x2` (4 BF16s) with 2-row reuse of `xn` when `(hc * n_embd) % 4 == 0`.
    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = do_inject`.
    """
    hc_dim = hc * n_embd
    if hc_dim % 4 == 0:
        n_lo_wg = (hc_lr + 1) // 2
        n_inj_wg = (hc + 1) // 2
        return RDNA3_PRELUDE + rf"""
// Phase 1: BF16 low-rank down projection lo[k] = silu((xn . w_down[k]) / hc), 2 rows/WG.
// Grid: {n_lo_wg + n_inj_wg} workgroups of 256 threads.
KERNEL({kernel_name}, 256)(
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    const float* __restrict__ xn,
    const u16* __restrict__ w_down,
    const u16* __restrict__ w_inject,
    const i32* __restrict__ params
) {{
  const i32 do_inject = params[0];
  const u32 wg = wg_id();
  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;
  __attribute__((shared)) float part[16];

  if (wg < {n_lo_wg}u) {{
    const u32 k0 = wg * 2u;
    const u32 k1 = k0 + 1u;
    const bool act1 = (k1 < {hc_lr}u);
    const u16* r0 = w_down + (u64)k0 * {hc_dim}u;
    const u16* r1 = w_down + (u64)(act1 ? k1 : k0) * {hc_dim}u;
    float a0 = 0.0f, a1 = 0.0f;
    for (u32 i = th * 4u; i < {hc_dim}u; i += 1024u) {{
      const f32x4 xv = ld_f32x4(xn + i);
      const u32x2 w0 = ld_u32x2((const u8*)(r0 + i));
      const u32x2 w1 = ld_u32x2((const u8*)(r1 + i));
      a0 = __builtin_fmaf(xv.x, bf16_to_f32(w0.x & 0xffffu), a0);
      a0 = __builtin_fmaf(xv.y, bf16_to_f32(w0.x >> 16), a0);
      a0 = __builtin_fmaf(xv.z, bf16_to_f32(w0.y & 0xffffu), a0);
      a0 = __builtin_fmaf(xv.w, bf16_to_f32(w0.y >> 16), a0);
      a1 = __builtin_fmaf(xv.x, bf16_to_f32(w1.x & 0xffffu), a1);
      a1 = __builtin_fmaf(xv.y, bf16_to_f32(w1.x >> 16), a1);
      a1 = __builtin_fmaf(xv.z, bf16_to_f32(w1.y & 0xffffu), a1);
      a1 = __builtin_fmaf(xv.w, bf16_to_f32(w1.y >> 16), a1);
    }}
    a0 = wave_sum(a0);
    a1 = wave_sum(a1);
    if (lane == 0u) {{
      part[wave] = a0;
      part[8u + wave] = a1;
    }}
    BAR();
    if (th == 0u) {{
      const float t0 = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
      lo_out[k0] = fast_silu(t0 * {1.0 / hc:.9f}f);
      if (act1) {{
        const float t1 = part[8] + part[9] + part[10] + part[11] + part[12] + part[13] + part[14] + part[15];
        lo_out[k1] = fast_silu(t1 * {1.0 / hc:.9f}f);
      }}
    }}
  }} else if (do_inject && wg < {n_lo_wg + n_inj_wg}u) {{
    const u32 c0 = (wg - {n_lo_wg}u) * 2u;
    const u32 c1 = c0 + 1u;
    const bool act1 = (c1 < {hc}u);
    const u16* r0 = w_inject + (u64)c0 * {hc_dim}u;
    const u16* r1 = w_inject + (u64)(act1 ? c1 : c0) * {hc_dim}u;
    float a0 = 0.0f, a1 = 0.0f;
    for (u32 i = th * 4u; i < {hc_dim}u; i += 1024u) {{
      const f32x4 xv = ld_f32x4(xn + i);
      const u32x2 w0 = ld_u32x2((const u8*)(r0 + i));
      const u32x2 w1 = ld_u32x2((const u8*)(r1 + i));
      a0 = __builtin_fmaf(xv.x, bf16_to_f32(w0.x & 0xffffu), a0);
      a0 = __builtin_fmaf(xv.y, bf16_to_f32(w0.x >> 16), a0);
      a0 = __builtin_fmaf(xv.z, bf16_to_f32(w0.y & 0xffffu), a0);
      a0 = __builtin_fmaf(xv.w, bf16_to_f32(w0.y >> 16), a0);
      a1 = __builtin_fmaf(xv.x, bf16_to_f32(w1.x & 0xffffu), a1);
      a1 = __builtin_fmaf(xv.y, bf16_to_f32(w1.x >> 16), a1);
      a1 = __builtin_fmaf(xv.z, bf16_to_f32(w1.y & 0xffffu), a1);
      a1 = __builtin_fmaf(xv.w, bf16_to_f32(w1.y >> 16), a1);
    }}
    a0 = wave_sum(a0);
    a1 = wave_sum(a1);
    if (lane == 0u) {{
      part[wave] = a0;
      part[8u + wave] = a1;
    }}
    BAR();
    if (th == 0u) {{
      inj_out[c0] = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
      if (act1) {{
        inj_out[c1] = part[8] + part[9] + part[10] + part[11] + part[12] + part[13] + part[14] + part[15];
      }}
    }}
  }}
}}
"""
    return RDNA3_PRELUDE + rf"""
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
    *,
    rows_per_sub: Optional[int] = None,
    sub_lanes: Optional[int] = None,
    wg_size: Optional[int] = None,
) -> str:
    """RDNA3 gfx1100 S2 Q2_0 2-bit expert GEMV using SWAR unpack + v_perm_b32 + v_dot4_i32_iu8 (sudot4).

    Clamped row pointers (zero inner-loop divergence), Wave32/sub8 tiling with 2-row reuse,
    and d16-safe global_load_b32 scale loads. Pointer-only ABI: `params[0] = rows`.
    """
    assert n_in % 64 == 0
    n_blk64 = n_in // 64
    row_code_bytes = n_in // 4
    if sub_lanes is None:
        sub_lanes = 32 if (n_in % 512 == 0) else 8
    if rows_per_sub is None:
        rows_per_sub = 2 if n_out >= 1024 else 1
    if wg_size is None:
        wg_size = 64 if (sub_lanes == 8 and rows_per_sub == 2 and n_out <= 2560) else 128
    assert sub_lanes in (8, 16, 32) and wg_size in (32, 64, 128, 256)
    R = int(rows_per_sub)
    groups_per_wave = 32 // sub_lanes
    waves_per_wg = wg_size // 32
    rows_per_wave = groups_per_wave * R
    sub_sum = {32: "wave_sum", 16: "sub16_sum", 8: "sub8_sum"}[sub_lanes]
    even_blk = (n_blk64 % 2) == 0

    def _load_dw(r: int, blk_expr: str) -> str:
        if even_blk:
            return (
                f"u32 dwp{r}; __builtin_memcpy(&dwp{r}, (const u8*)(srow{r} + (({blk_expr}) & ~1u)), 4); "
                f"const float dw{r} = f16_to_f32((({blk_expr}) & 1u) ? (dwp{r} >> 16) : (dwp{r} & 0xffffu));"
            )
        return f"const float dw{r} = f16_to_f32(ld_u16((const u8*)(srow{r} + ({blk_expr}))));"

    x_trans = (
        "const u32 t0 = v_perm_b32(xv.y, xv.x, 0x06020400u);\n"
        "const u32 t1 = v_perm_b32(xv.y, xv.x, 0x07030501u);\n"
        "const u32 t2 = v_perm_b32(xv.w, xv.z, 0x06020400u);\n"
        "const u32 t3 = v_perm_b32(xv.w, xv.z, 0x07030501u);\n"
        "const u32 y0 = v_perm_b32(t2, t0, 0x05040100u);\n"
        "const u32 y2 = v_perm_b32(t2, t0, 0x07060302u);\n"
        "const u32 y1 = v_perm_b32(t3, t1, 0x05040100u);\n"
        "const u32 y3 = v_perm_b32(t3, t1, 0x07060302u);"
    )

    row_ptrs = "\n".join(
        f"const u32 r{r} = ((i32)(row0 + {r}u) < rows) ? (row0 + {r}u) : row0;\n"
        f"const u8* crow{r} = codes + (u64)r{r} * {row_code_bytes}u;\n"
        f"const u16* srow{r} = scales + (u64)r{r} * {n_blk64}u;\n"
        f"float acc{r} = 0.0f;"
        for r in range(R)
    )
    red = "\n".join(
        f"{{ const float s = {sub_sum}(acc{r}); if (sub_lane == 0u && (i32)(row0 + {r}u) < rows) y[row0 + {r}u] = s; }}"
        for r in range(R)
    )

    if n_in % 512 == 0 and sub_lanes >= 16:
        n_half = n_in // 32
        w_loads = "\n".join(
            f"const u32x2 w{r} = ld_u32x2(crow{r} + (u64)hb * 8u);\n{_load_dw(r, 'hb >> 1')}"
            for r in range(R)
        )
        row_dots_x0 = "\n".join(
            f"{{\n"
            f"  i32 isum = dot4_us(w{r}.x & 0x03030303u, y0, 0);\n"
            f"  isum = dot4_us((w{r}.x >> 2) & 0x03030303u, y1, isum);\n"
            f"  isum = dot4_us((w{r}.x >> 4) & 0x03030303u, y2, isum);\n"
            f"  isum = dot4_us((w{r}.x >> 6) & 0x03030303u, y3, isum);\n"
            f"  isum{r} = isum;\n"
            f"}}"
            for r in range(R)
        )
        row_dots_x1 = "\n".join(
            f"{{\n"
            f"  i32 isum = dot4_us(w{r}.y & 0x03030303u, y0, isum{r});\n"
            f"  isum = dot4_us((w{r}.y >> 2) & 0x03030303u, y1, isum);\n"
            f"  isum = dot4_us((w{r}.y >> 4) & 0x03030303u, y2, isum);\n"
            f"  isum = dot4_us((w{r}.y >> 6) & 0x03030303u, y3, isum);\n"
            f"  acc{r} = __builtin_fmaf(dw{r} * dx, (float)(isum - xsum), acc{r});\n"
            f"}}"
            for r in range(R)
        )
        isum_decls = " ".join(f"i32 isum{r} = 0;" for r in range(R))
        loop = rf"""
  for (u32 hb = sub_lane; hb < {n_half}u; hb += {sub_lanes}u) {{
    {w_loads}
    const float dx = xd[hb];
    const u8* xp = (const u8*)(xq + (u64)hb * 32u);
    const u32x4 x0 = ld_u32x4(xp);
    const u32x4 x1 = ld_u32x4(xp + 16u);
    const i32 xsum = dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, x0)
                   + dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, x1);
    {isum_decls}
    {{ const u32x4 xv = x0; {x_trans} {row_dots_x0} }}
    {{ const u32x4 xv = x1; {x_trans} {row_dots_x1} }}
  }}
"""
    else:
        n_qtr = n_in // 16
        w_loads = "\n".join(
            f"const u32 w{r} = ld_u32(crow{r} + (u64)qb * 4u);\n{_load_dw(r, 'qb >> 2')}"
            for r in range(R)
        )
        row_dots = "\n".join(
            f"{{\n"
            f"  i32 isum = dot4_us(w{r} & 0x03030303u, y0, 0);\n"
            f"  isum = dot4_us((w{r} >> 2) & 0x03030303u, y1, isum);\n"
            f"  isum = dot4_us((w{r} >> 4) & 0x03030303u, y2, isum);\n"
            f"  isum = dot4_us((w{r} >> 6) & 0x03030303u, y3, isum);\n"
            f"  acc{r} = __builtin_fmaf(dw{r} * dx, (float)(isum - xsum), acc{r});\n"
            f"}}"
            for r in range(R)
        )
        loop = rf"""
  for (u32 qb = sub_lane; qb < {n_qtr}u; qb += {sub_lanes}u) {{
    {w_loads}
    const float dx = xd[qb >> 1];
    const u32x4 xv = ld_u32x4((const u8*)(xq + (u64)qb * 16u));
    const i32 xsum = dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, xv);
    {x_trans}
    {row_dots}
  }}
"""

    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, {wg_size})(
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
  const u32 sub_gid = lane / {sub_lanes}u;
  const u32 sub_lane = lane & {sub_lanes - 1}u;
  const u32 row0 = (wg_id() * {waves_per_wg}u + wave) * {rows_per_wave}u + sub_gid * {R}u;
  if ((i32)row0 >= rows) return;

  {row_ptrs}
  {loop}
  {red}
}}
"""


def mtp_window_qsa_attn_src(
    n_head_local: int = 12,
    head_dim: int = 256,
    mtp_window: int = 8192,
    kernel_name: str = "mtp_window_qsa_attn",
    *,
    n_splits: int = 48,
    has_active_flag: bool = False,
) -> str:
    """RDNA3 gfx1100 Split-K online-softmax QSA attention over `--mtp-window 8192` ring KV.

    48 workgroups of 384 threads (12 Wave32s = 12 local query heads):
      - Cooperatively stages 12 FP16 K/V vectors (12 KB LDS) using coalesced `ld_u32x4` (d16-safe).
      - Tile-level online softmax across 12 keys per barrier (fewer barriers + rescaling muls).
      - Outputs `(part_o, part_m, part_l)` (0.59 MB L2-resident!) merged + sigmoid-gated by
        `mtp_window_qsa_attn_merge_src`.
    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = cur_pos`.
    """
    assert head_dim == 256 and n_splits >= 1
    ring_slots = mtp_window + 64
    scale = 1.0 / math.sqrt(head_dim)
    act_sig = ",\n    const i32* __restrict__ active_buf" if has_active_flag else ""
    act_chk = "  if (active_buf[0] == 0) return;\n" if has_active_flag else ""
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 384)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const u16* __restrict__ k_ring,
    const u16* __restrict__ v_ring,
    const i32* __restrict__ params{act_sig}
) {{
{act_chk}  const i32 cur_pos = params[0];
  const u32 sp = wg_id();
  const u32 hg = wg_id_y();
  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;
  const u32 h = hg * 12u + wave;

  i32 lo = cur_pos - ({mtp_window} - 1);
  if (lo < 0) lo = 0;
  i32 nkeys = cur_pos - lo + 1;
  if (nkeys < 0) nkeys = 0;

  const i32 chunk = (nkeys + {n_splits - 1}) / {n_splits};
  const i32 s_lo = (i32)sp * chunk;
  i32 s_hi = s_lo + chunk;
  if (s_hi > nkeys) s_hi = nkeys;

  if (s_lo >= s_hi) {{
    if (h < {n_head_local}u && lane == 0u) {{
      const u64 ml_idx = (u64)h * {n_splits}u + sp;
      part_m[ml_idx] = -3.0e38f;
      part_l[ml_idx] = 0.0f;
    }}
    return;
  }}

  __attribute__((shared)) u32x4 s_k[12 * 32];
  __attribute__((shared)) u32x4 s_v[12 * 32];

  float qv[8], ov[8];
  #pragma unroll
  for (u32 e = 0u; e < 8u; e++) {{
    qv[e] = (h < {n_head_local}u) ? (q[(u64)h * 256u + lane * 8u + e] * {scale:.9f}f) : 0.0f;
    ov[e] = 0.0f;
  }}

  float m_cur = -3.0e38f;
  float l_cur = 0.0f;
  u32 slot0 = (u32)((lo + s_lo) % {ring_slots});

  for (i32 base_ki = s_lo; base_ki < s_hi; base_ki += 12) {{
    const i32 rem = s_hi - base_ki;
    const u32 n_valid = (rem >= 12) ? 12u : (u32)rem;
    if (wave < n_valid) {{
      u32 slot = slot0 + wave;
      if (slot >= {ring_slots}u) slot -= {ring_slots}u;
      const u64 base = (u64)slot * 256u + lane * 8u;
      s_k[wave * 32u + lane] = ld_u32x4((const u8*)(k_ring + base));
      s_v[wave * 32u + lane] = ld_u32x4((const u8*)(v_ring + base));
    }}
    slot0 += 12u;
    if (slot0 >= {ring_slots}u) slot0 -= {ring_slots}u;
    BAR();

    if (h < {n_head_local}u) {{
      float sc[12];
      float m_tile = -3.0e38f;
      #pragma unroll
      for (u32 k = 0u; k < 12u; k++) {{
        if (k < n_valid) {{
          const u32x4 kv = s_k[k * 32u + lane];
          float dot = qv[0] * f16_to_f32(kv.x & 0xffffu);
          dot = __builtin_fmaf(qv[1], f16_to_f32(kv.x >> 16), dot);
          dot = __builtin_fmaf(qv[2], f16_to_f32(kv.y & 0xffffu), dot);
          dot = __builtin_fmaf(qv[3], f16_to_f32(kv.y >> 16), dot);
          dot = __builtin_fmaf(qv[4], f16_to_f32(kv.z & 0xffffu), dot);
          dot = __builtin_fmaf(qv[5], f16_to_f32(kv.z >> 16), dot);
          dot = __builtin_fmaf(qv[6], f16_to_f32(kv.w & 0xffffu), dot);
          dot = __builtin_fmaf(qv[7], f16_to_f32(kv.w >> 16), dot);
          const float s = wave_sum(dot);
          sc[k] = s;
          m_tile = __builtin_fmaxf(m_tile, s);
        }}
      }}
      const float m_new = __builtin_fmaxf(m_cur, m_tile);
      const float alpha = (m_cur <= -2.0e38f) ? 0.0f : fast_expf(m_cur - m_new);
      #pragma unroll
      for (u32 e = 0u; e < 8u; e++) ov[e] *= alpha;
      float l_tile = 0.0f;
      #pragma unroll
      for (u32 k = 0u; k < 12u; k++) {{
        if (k < n_valid) {{
          const float p = fast_expf(sc[k] - m_new);
          l_tile += p;
          const u32x4 vv = s_v[k * 32u + lane];
          ov[0] = __builtin_fmaf(p, f16_to_f32(vv.x & 0xffffu), ov[0]);
          ov[1] = __builtin_fmaf(p, f16_to_f32(vv.x >> 16), ov[1]);
          ov[2] = __builtin_fmaf(p, f16_to_f32(vv.y & 0xffffu), ov[2]);
          ov[3] = __builtin_fmaf(p, f16_to_f32(vv.y >> 16), ov[3]);
          ov[4] = __builtin_fmaf(p, f16_to_f32(vv.z & 0xffffu), ov[4]);
          ov[5] = __builtin_fmaf(p, f16_to_f32(vv.z >> 16), ov[5]);
          ov[6] = __builtin_fmaf(p, f16_to_f32(vv.w & 0xffffu), ov[6]);
          ov[7] = __builtin_fmaf(p, f16_to_f32(vv.w >> 16), ov[7]);
        }}
      }}
      l_cur = __builtin_fmaf(l_cur, alpha, l_tile);
      m_cur = m_new;
    }}
    BAR();
  }}

  if (h < {n_head_local}u) {{
    const u64 ml_idx = (u64)h * {n_splits}u + sp;
    if (lane == 0u) {{
      part_m[ml_idx] = m_cur;
      part_l[ml_idx] = l_cur;
    }}
    if (l_cur > 0.0f) {{
      float* op = part_o + ml_idx * 256u + lane * 8u;
      const f32x4 o_lo = {{ov[0], ov[1], ov[2], ov[3]}};
      const f32x4 o_hi = {{ov[4], ov[5], ov[6], ov[7]}};
      st_f32x4(op, o_lo);
      st_f32x4(op + 4u, o_hi);
    }}
  }}
}}
"""


def mtp_window_qsa_attn_merge_src(
    n_head_local: int = 12,
    head_dim: int = 256,
    n_splits: int = 48,
    kernel_name: str = "mtp_window_qsa_attn_merge",
    *,
    has_active_flag: bool = False,
    quant_q8_1: bool = False,
) -> str:
    """RDNA3 gfx1100 0-LDS Split-K merge + fused sigmoid gate for `mtp_window_qsa_attn` (96 WGs)."""
    assert head_dim == 256 and n_splits >= 1
    n_chunks = (n_splits + 31) // 32
    load_m_l = "\n".join(
        f"const u32 sp{c} = {c * 32}u + lane;\n"
        f"const float ms{c} = (sp{c} < {n_splits}u) ? part_m[(u64)h * {n_splits}u + sp{c}] : -3.0e38f;\n"
        f"const float ls{c} = (sp{c} < {n_splits}u) ? part_l[(u64)h * {n_splits}u + sp{c}] : 0.0f;"
        for c in range(n_chunks)
    )
    m_max = "ms0"
    for c in range(1, n_chunks):
        m_max = f"__builtin_fmaxf({m_max}, ms{c})"
    w_calc = "\n".join(
        f"const float w{c} = (ls{c} > 0.0f) ? fast_expf(ms{c} - gm) : 0.0f;"
        for c in range(n_chunks)
    )
    gl_sum = " + ".join(f"w{c} * ls{c}" for c in range(n_chunks))
    acc_loops = "\n".join(
        f"#pragma clang loop unroll(disable)\n"
        f"for (u32 k = 0u; k < {min(32, n_splits - c * 32)}u; k++) {{\n"
        f"  const float wk = read_lane_f32(w{c}, k);\n"
        f"  if (wk > 0.0f) {{\n"
        f"    acc = __builtin_fmaf(wk, part_o[((u64)h * {n_splits}u + {c * 32}u + k) * 256u + d], acc);\n"
        f"  }}\n"
        f"}}"
        for c in range(n_chunks)
    )
    q8_param = ",\n    u8* __restrict__ out_q8" if quant_q8_1 else ""
    act_sig = ",\n    const i32* __restrict__ active_buf" if has_active_flag else ""
    act_chk = "  if (active_buf[0] == 0) return;\n" if has_active_flag else ""
    q8_store = f"  q8_1_store_lane(res, out_q8 + ((u64)h * {head_dim // 32}ull + wg_id_y()) * 36ull, lane);\n" if quant_q8_1 else ""
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 32)(
    float* __restrict__ out{q8_param},
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ q_gate{act_sig}
) {{
{act_chk}  const u32 h = wg_id();
  const u32 d = wg_id_y() * 32u + lane_id();
  if (h >= {n_head_local}u || d >= 256u) return;
  const u32 lane = lane_id();
  {load_m_l}
  const float gm = wave_max({m_max});
  {w_calc}
  const float gl = wave_sum({gl_sum});
  float acc = 0.0f;
  {acc_loops}
  const float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  const u64 out_idx = (u64)h * 256u + d;
  const float res = (acc * inv_gl) * fast_sigmoid(q_gate[out_idx]);
  out[out_idx] = res;
{q8_store}}}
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
    n_wg = ((hc_lr + 1) // 2 + (hc + 1) // 2) if ((hc * n_embd) % 4 == 0) else (hc_lr + hc)
    est = Estimates(ops=(hc_lr + hc) * hc * n_embd * 2, mem=(hc_lr + hc) * hc * n_embd * 2)
    outs = lo_out.custom_kernel(
        inj_out, xn.reshape(-1), w_down.reshape(-1), w_inject.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, 256, est, arch=arch),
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
    sub_lanes = 32 if (n_in % 512 == 0) else 8
    rows_per_sub = 2 if n_out >= 1024 else 1
    wg_size = 64 if (sub_lanes == 8 and rows_per_sub == 2 and n_out <= 2560) else 128
    rows_per_wg = (wg_size // 32) * (32 // sub_lanes) * rows_per_sub
    kname = f"mtp_s2_q2_moe_gemv_k{n_in}_r{rows_per_sub}_s{sub_lanes}_w{wg_size}"
    src = mtp_s2_q2_moe_gemv_src(
        n_in=n_in, n_out=n_out, kernel_name=kname,
        rows_per_sub=rows_per_sub, sub_lanes=sub_lanes, wg_size=wg_size,
    )
    y = Tensor.empty(n_out, dtype=dtypes.float32, device=dev)
    n_wg = (n_out + rows_per_wg - 1) // rows_per_wg
    est = Estimates(ops=n_out * n_in * 2, mem=n_out * (n_in // 4 + (n_in // 64) * 2))
    return y.custom_kernel(
        codes.reshape(-1), scales.reshape(-1), xq.reshape(-1), xd.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, wg_size, est, arch=arch),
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
    active: Optional[Any] = None,
    return_q8_1: bool = False,
) -> Any:
    """Launch RDNA3 Split-K `mtp_window_qsa_attn` + merge -> [n_head_local, head_dim] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = q.device, get_device_arch(q.device)
    n_splits = 48 if mtp_window >= 256 else max(8, mtp_window)
    head_groups = (n_head_local + 11) // 12
    has_act = active is not None
    act_suf = "_act" if has_act else ""

    kname1 = f"mtp_window_qsa_attn_h{n_head_local}_w{mtp_window}_sp{n_splits}{act_suf}"
    src1 = mtp_window_qsa_attn_src(
        n_head_local=n_head_local, head_dim=head_dim, mtp_window=mtp_window,
        kernel_name=kname1, n_splits=n_splits, has_active_flag=has_act,
    )
    part_o = Tensor.empty(n_head_local * n_splits * head_dim, dtype=dtypes.float32, device=dev)
    part_m = Tensor.empty(n_head_local * n_splits, dtype=dtypes.float32, device=dev)
    part_l = Tensor.empty(n_head_local * n_splits, dtype=dtypes.float32, device=dev)
    est1 = Estimates(ops=n_head_local * mtp_window * head_dim * 4, mem=mtp_window * head_dim * 4)
    k1_inputs = [q.reshape(-1), k_ring.reshape(-1), v_ring.reshape(-1), params.reshape(-1)]
    if active is not None:
        k1_inputs.append(active.reshape(-1))
    p_outs = part_o.custom_kernel(
        part_m, part_l, *k1_inputs,
        fxn=make_program_fxn(kname1, src1, (n_splits, head_groups), 384, est1, arch=arch),
    )

    q8_suf = "_q8" if return_q8_1 else ""
    kname2 = f"mtp_window_qsa_attn_merge_h{n_head_local}_sp{n_splits}{act_suf}{q8_suf}"
    src2 = mtp_window_qsa_attn_merge_src(
        n_head_local=n_head_local, head_dim=head_dim, n_splits=n_splits, kernel_name=kname2,
        has_active_flag=has_act, quant_q8_1=return_q8_1,
    )
    out = Tensor.empty(n_head_local * head_dim, dtype=dtypes.float32, device=dev)
    est2 = Estimates(ops=n_head_local * n_splits * head_dim * 2, mem=n_head_local * n_splits * head_dim * 4)
    act_tail = [active.reshape(-1)] if active is not None else []
    if return_q8_1:
        out_q8 = Tensor.empty(1 * (n_head_local * (head_dim // 32)) * 36, dtype=dtypes.uint8, device=dev)
        m_outs = out.custom_kernel(
            out_q8, p_outs[0], p_outs[1], p_outs[2], q_gate.reshape(-1), *act_tail,
            fxn=make_program_fxn(kname2, src2, (n_head_local, head_dim // 32), 32, est2, arch=arch),
        )
        return m_outs[0].reshape(n_head_local, head_dim), m_outs[1].reshape(1, (n_head_local * (head_dim // 32)) * 36)
    return out.custom_kernel(
        p_outs[0], p_outs[1], p_outs[2], q_gate.reshape(-1), *act_tail,
        fxn=make_program_fxn(kname2, src2, (n_head_local, head_dim // 32), 32, est2, arch=arch),
    )[0].reshape(n_head_local, head_dim)


def compile_all_mtp_kernels(
    *,
    arch: str = DEFAULT_ARCH,
    clang_path: Optional[str] = None,
    verify_tinygrad_llvm: bool = True,
) -> Dict[str, KernelInspection]:
    """Offline-compile all 3 custom MTP gfx1100 kernels (plus Split-K merge & down proj) and return ISA/ELF inspections."""
    sources = {
        "mtp_hc_mix_read": mtp_hc_mix_read_src(),
        "mtp_s2_q2_moe_gemv": mtp_s2_q2_moe_gemv_src(),
        "mtp_window_qsa_attn": mtp_window_qsa_attn_src(),
    }
    res = {
        name: compile_and_inspect_gfx1100(
            src, name, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm
        )
        for name, src in sources.items()
    }
    extra_checks = {
        "mtp_window_qsa_attn_merge": mtp_window_qsa_attn_merge_src(),
        "mtp_window_qsa_attn_act": mtp_window_qsa_attn_src(kernel_name="mtp_window_qsa_attn_act", has_active_flag=True),
        "mtp_window_qsa_attn_merge_act_q8": mtp_window_qsa_attn_merge_src(
            kernel_name="mtp_window_qsa_attn_merge_act_q8", has_active_flag=True, quant_q8_1=True
        ),
        "mtp_s2_q2_moe_gemv_down640": mtp_s2_q2_moe_gemv_src(n_in=640, n_out=2560, kernel_name="mtp_s2_q2_moe_gemv_down640"),
    }
    for ename, esrc in extra_checks.items():
        eins = compile_and_inspect_gfx1100(
            esrc, ename, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm
        )
        if eins.scratch_bytes != 0 or eins.uses_flat_scratch or not eins.rodata_kd_at_zero or (verify_tinygrad_llvm and not eins.tinygrad_llvm_ok):
            raise RuntimeError(f"Offline audit failed for {ename}: {eins}")
    return res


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
    "mtp_window_qsa_attn_merge_src",
    "compile_all_mtp_kernels",
]

"""Sharded TP=2 DFlash2 block-diffusion speculative drafter for Qwen3.8-Flash-Next.

Implements:
  1. Complete DF2P v1 binary pack parser (`parse_dflash2_pack`) and writer (`write_dflash2_pack`),
     matching Strata `tools/dflash2_pack.py` and `engine/src/core/dflash2.cpp`.
  2. Exact GGML Q4_0 / Q8_0 / BF16 quantization, dequantization, and planar tiling helpers.
  3. 2-GPU TP=2 sharding planner (`DFlash2ShardedWeights`):
       - Shards all 5 transformer layers 50/50 across Card 0 & Card 1:
         q_proj (2048/card), k_proj & v_proj (512/card), o_proj (row-parallel),
         mlp gate/up (3840/card), mlp down (row-parallel), fc (12800 -> 2560 sharded on K).
       - Shards committed 2064-slot KV rings (4 KV heads/card, zero rollback on rejection).
       - Candidate selector codebooks (254 MB BF16 total) placed in pinned host RAM (0 B VRAM)
         or rank-sharded VRAM (127 MB/card).
       - Shares target model's already-sharded LM head (53,150 draft vocab rows/card = 0 B extra).
       - Total VRAM <= ~0.31 GiB/card (sharded VRAM codebooks) or ~0.18 GiB/card (pinned host).
  4. Exact CPU/NumPy reference engine supporting BOTH TP=1 unsharded and TP=2 sharded execution
     with verified numerical equivalence (< 1e-5) and identical bilinear selector walk.
  5. Custom RDNA3 `gfx1100` bare-metal AMDGPU kernels (`dflash2_q4_gemv_t8`, `dflash2_dyn_conv`,
     `dflash2_ring_attn_t8`, `dflash2_bilinear_walk`) compiled & audited offline via ROCm clang.
"""
from __future__ import annotations

import math
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from flash_next.config import DEFAULT_HIPPO_PATHS, DrafterConfig
from flash_next.drafters.base import (
    AdaptiveSpecController,
    BaseDrafter,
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


DF2P_MAGIC = b"DF2P"
DF2P_VERSION = 1
DFLASH2_RING_SLOTS = 2064  # 2048 window + 16 slack slots (matches Strata kRing)


# ---------------------------------------------------------------------------
# Exact GGML Q4_0 / Q8_0 / BF16 codecs (bit-exact with dflash2_pack.py / dflash2.cu)
# ---------------------------------------------------------------------------

def bf16_to_f32(raw: bytes | np.ndarray, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Losslessly widen raw BF16 bytes / uint16 array to float32."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        u16 = np.frombuffer(raw, dtype="<u2")
    else:
        u16 = np.asarray(raw, dtype=np.uint16)
    f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return f32.reshape(shape) if shape is not None else f32


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Convert float32 array to uint16 BF16 (round-to-nearest-even)."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    u32 = a.view(np.uint32)
    # Round-to-nearest-even bias (preserve NaNs via simple rounding when finite)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return u16


def quant_q4_0(w: np.ndarray) -> bytes:
    """GGML quantize_row_q4_0_ref: 32 values -> 18 B (fp16 d, 16 nibble bytes).

    Value i in [0..15] lives in the low nibble of byte i; value i + 16 in the high nibble.
    """
    a = np.asarray(w, dtype=np.float32)
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"Q4_0 requires cols divisible by 32, got shape {a.shape}")
    blocks = a.reshape(-1, 32)
    idx = np.abs(blocks).argmax(axis=1)
    amax_signed = blocks[np.arange(blocks.shape[0]), idx]
    d = (amax_signed / -8.0).astype(np.float32)
    inv_d = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.trunc(blocks * inv_d[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << np.uint8(4))
    out = np.empty((blocks.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequant_q4_0(raw: bytes | np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Dequantize GGML Q4_0 blocks (18 B / 32 elems) to float32 [rows, cols]."""
    if cols % 32 != 0:
        raise ValueError(f"Q4_0 cols must be multiple of 32, got {cols}")
    n_blocks = rows * (cols // 32)
    expected = n_blocks * 18
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8).ravel()
    if buf.size != expected:
        raise ValueError(f"Q4_0 buffer size {buf.size} != expected {expected} for ({rows}, {cols})")
    blk = buf.reshape(n_blocks, 18)
    d = blk[:, :2].copy().view("<f2").astype(np.float32).reshape(n_blocks, 1)
    qs = blk[:, 2:]  # [n_blocks, 16]
    lo = (qs & np.uint8(0x0F)).astype(np.int16) - 8
    hi = (qs >> np.uint8(4)).astype(np.int16) - 8
    vals = np.empty((n_blocks, 32), dtype=np.float32)
    vals[:, :16] = lo * d
    vals[:, 16:] = hi * d
    return vals.reshape(rows, cols)


def quant_q8_0(w: np.ndarray) -> bytes:
    """GGML quantize_row_q8_0_ref: 32 values -> 34 B (fp16 d, 32 int8)."""
    a = np.asarray(w, dtype=np.float32)
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"Q8_0 requires cols divisible by 32, got shape {a.shape}")
    blocks = a.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    d = (amax / 127.0).astype(np.float32)
    inv_d = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0).astype(np.float32)
    v = blocks * inv_d[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).clip(-127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def dequant_q8_0(raw: bytes | np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Dequantize GGML Q8_0 blocks (34 B / 32 elems) to float32 [rows, cols]."""
    if cols % 32 != 0:
        raise ValueError(f"Q8_0 cols must be multiple of 32, got {cols}")
    n_blocks = rows * (cols // 32)
    expected = n_blocks * 34
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8).ravel()
    if buf.size != expected:
        raise ValueError(f"Q8_0 buffer size {buf.size} != expected {expected} for ({rows}, {cols})")
    blk = buf.reshape(n_blocks, 34)
    d = blk[:, :2].copy().view("<f2").astype(np.float32).reshape(n_blocks, 1)
    qs = blk[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(rows, cols)


def tile_q4_0_planar(raw: bytes | np.ndarray, rows: int, cols: int) -> Tuple[np.ndarray, np.ndarray]:
    """Convert GGML Q4_0 row blocks into planar (qs_nibbles, d_fp16) layout for gfx1100 GEMV.

    Produces:
      qs: [rows, cols // 2] uint8 packed nibble plane (low nibble = elem 0..15, high = elem 16..31)
      d:  [rows, cols // 32] float16 per-block scale plane
    """
    if cols % 32 != 0:
        raise ValueError(f"Q4_0 requires cols % 32 == 0, got {cols}")
    nb = cols // 32
    buf = np.frombuffer(raw, dtype=np.uint8) if isinstance(raw, (bytes, bytearray, memoryview)) else np.asarray(raw, dtype=np.uint8).ravel()
    blk = buf.reshape(rows, nb, 18)
    d = blk[:, :, :2].copy().view("<f2").reshape(rows, nb)
    qs = blk[:, :, 2:].copy().reshape(rows, cols // 2)
    return qs, d


def quant_act_q8_planar(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-32-element symmetric int8 activation quantization matching dflash2.cu quant_block."""
    a = np.asarray(x, dtype=np.float32)
    if a.shape[-1] % 32 != 0:
        raise ValueError(f"Activation width must be multiple of 32, got {a.shape}")
    orig_prefix = a.shape[:-1]
    k = a.shape[-1]
    blk = a.reshape(-1, k // 32, 32)
    amax = np.abs(blk).max(axis=-1)
    d = (amax / 127.0).astype(np.float32)
    inv = np.where(amax > 0.0, 127.0 / np.where(amax > 0.0, amax, 1.0), 0.0).astype(np.float32)
    q = np.rint(blk * inv[..., None]).clip(-127, 127).astype(np.int8)
    return q.reshape(*orig_prefix, k), d.reshape(*orig_prefix, k // 32)


def load_draft_vocab(path: str) -> np.ndarray:
    """Load little-endian int32 draft vocabulary token IDs from `draft_vocab.bin`."""
    raw = Path(path).read_bytes()
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise ValueError(f"Invalid draft_vocab.bin size {len(raw)} at {path}")
    return np.frombuffer(raw, dtype="<i4").copy()


# ---------------------------------------------------------------------------
# Complete DF2P Binary Pack Parser & Writer
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DF2PTensorInfo:
    name: str
    dtype: str      # "q4_0", "q8_0", "f32", "bf16"
    rows: int
    cols: int
    offset: int     # byte offset relative to data_offset
    nbytes: int


@dataclass(frozen=True)
class DF2PConfig:
    hidden: int = 2560
    layers: int = 5
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    inter: int = 7680
    window: int = 2048
    rope_theta: float = 10000.0
    eps: float = 1e-6
    block: int = 8
    conv_group: int = 16
    conv_kernel: int = 2
    mask_token: int = 248077
    rank: int = 256
    top_k: int = 16
    taps: Tuple[int, ...] = (5, 15, 25, 35, 45)
    vocab: int = 248320
    source: str = ""

    @property
    def n_drafts(self) -> int:
        return self.block - 1

    @property
    def conv_groups(self) -> int:
        return self.hidden // self.conv_group

    @property
    def gqa_group(self) -> int:
        return self.heads // self.kv_heads


@dataclass(frozen=True)
class DF2PPackHeader:
    path: str
    version: int
    index_len: int
    data_offset: int
    file_size: int
    cfg: DF2PConfig
    tensors: Dict[str, DF2PTensorInfo]
    tensor_order: Tuple[str, ...]

    @property
    def n_tensors(self) -> int:
        return len(self.tensors)

    @property
    def payload_bytes(self) -> int:
        if not self.tensors:
            return 0
        return max(t.offset + t.nbytes for t in self.tensors.values())


def parse_dflash2_pack(path: str) -> DF2PPackHeader:
    """Parse a DF2P v1 binary pack header, cfg metadata, and tensor table."""
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as fh:
        magic = fh.read(4)
        if magic != DF2P_MAGIC:
            raise ValueError(f"{path} is not a DF2P pack (magic={magic!r})")
        ver, idx_len = struct.unpack("<II", fh.read(8))
        if ver != DF2P_VERSION:
            raise ValueError(f"Unsupported DF2P version {ver} in {path}")
        if 12 + idx_len > file_size:
            raise ValueError(f"DF2P index_len {idx_len} exceeds file size {file_size}")
        index_text = fh.read(idx_len).decode("utf-8")

    data_offset = 12 + idx_len
    cfg_raw: Dict[str, str] = {}
    tensors: Dict[str, DF2PTensorInfo] = {}
    order: List[str] = []

    for raw_line in index_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if tag == "end":
            break
        if tag == "cfg":
            if len(parts) < 3:
                raise ValueError(f"Malformed DF2P cfg line: {raw_line!r}")
            cfg_raw[parts[1]] = " ".join(parts[2:])
        elif tag == "t":
            if len(parts) != 7:
                raise ValueError(f"Malformed DF2P tensor line: {raw_line!r}")
            name, dtype = parts[1], parts[2]
            rows, cols, off, nbytes = int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6])
            if dtype not in ("q4_0", "q8_0", "f32", "bf16"):
                raise ValueError(f"Unsupported DF2P tensor dtype {dtype!r} for {name}")
            if data_offset + off + nbytes > file_size:
                raise ValueError(
                    f"DF2P tensor {name} extends past EOF: {data_offset + off + nbytes} > {file_size}"
                )
            info = DF2PTensorInfo(
                name=name, dtype=dtype, rows=rows, cols=cols, offset=off, nbytes=nbytes
            )
            tensors[name] = info
            order.append(name)

    taps_str = cfg_raw.get("taps", "5,15,25,35,45")
    taps = tuple(int(x) for x in taps_str.split(",") if x.strip() != "")
    cfg = DF2PConfig(
        hidden=int(cfg_raw.get("hidden", 2560)),
        layers=int(cfg_raw.get("layers", 5)),
        heads=int(cfg_raw.get("heads", 32)),
        kv_heads=int(cfg_raw.get("kv_heads", 8)),
        head_dim=int(cfg_raw.get("head_dim", 128)),
        inter=int(cfg_raw.get("inter", 7680)),
        window=int(cfg_raw.get("window", 2048)),
        rope_theta=float(cfg_raw.get("rope_theta", 10000.0)),
        eps=float(cfg_raw.get("eps", 1e-6)),
        block=int(cfg_raw.get("block", 8)),
        conv_group=int(cfg_raw.get("conv_group", 16)),
        conv_kernel=int(cfg_raw.get("conv_kernel", 2)),
        mask_token=int(cfg_raw.get("mask_token", 248077)),
        rank=int(cfg_raw.get("rank", 256)),
        top_k=int(cfg_raw.get("top_k", 16)),
        taps=taps,
        vocab=int(cfg_raw.get("vocab", 248320)),
        source=cfg_raw.get("source", ""),
    )
    return DF2PPackHeader(
        path=str(p),
        version=ver,
        index_len=idx_len,
        data_offset=data_offset,
        file_size=file_size,
        cfg=cfg,
        tensors=tensors,
        tensor_order=tuple(order),
    )


def read_df2p_tensor(
    header: DF2PPackHeader,
    name: str,
    *,
    dequantize: bool = True,
) -> np.ndarray:
    """Read a single tensor from a DF2P pack file (raw bytes or dequantized float32)."""
    if name not in header.tensors:
        raise KeyError(f"Tensor {name!r} missing from DF2P pack {header.path}")
    t = header.tensors[name]
    with open(header.path, "rb") as fh:
        fh.seek(header.data_offset + t.offset)
        raw = fh.read(t.nbytes)
    if len(raw) != t.nbytes:
        raise IOError(f"Short read for {name}: got {len(raw)} bytes, expected {t.nbytes}")
    if not dequantize:
        return np.frombuffer(raw, dtype=np.uint8).copy()
    if t.dtype == "f32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
        return arr.reshape(t.rows) if t.cols == 1 else arr.reshape(t.rows, t.cols)
    if t.dtype == "bf16":
        return bf16_to_f32(raw, (t.rows, t.cols))
    if t.dtype == "q4_0":
        return dequant_q4_0(raw, t.rows, t.cols)
    if t.dtype == "q8_0":
        return dequant_q8_0(raw, t.rows, t.cols)
    raise ValueError(f"Unknown dtype {t.dtype}")


def write_dflash2_pack(
    path: str,
    cfg: DF2PConfig,
    tensors: Sequence[Tuple[str, str, np.ndarray]],
) -> int:
    """Write a compliant DF2P v1 pack file (256-byte tensor alignment, 4096-aligned data start)."""
    cfg_lines = [
        f"cfg hidden {cfg.hidden}",
        f"cfg layers {cfg.layers}",
        f"cfg heads {cfg.heads}",
        f"cfg kv_heads {cfg.kv_heads}",
        f"cfg head_dim {cfg.head_dim}",
        f"cfg inter {cfg.inter}",
        f"cfg window {cfg.window}",
        f"cfg rope_theta {int(cfg.rope_theta) if cfg.rope_theta == int(cfg.rope_theta) else cfg.rope_theta}",
        f"cfg eps {cfg.eps}",
        f"cfg block {cfg.block}",
        f"cfg conv_group {cfg.conv_group}",
        f"cfg conv_kernel {cfg.conv_kernel}",
        f"cfg mask_token {cfg.mask_token}",
        f"cfg rank {cfg.rank}",
        f"cfg top_k {cfg.top_k}",
        f"cfg taps {','.join(str(x) for x in cfg.taps)}",
        f"cfg vocab {cfg.vocab}",
    ]
    if cfg.source:
        cfg_lines.append(f"cfg source {cfg.source}")

    entries: List[Tuple[str, str, int, int, int, int, bytes]] = []
    off = 0
    for name, dtype, arr in tensors:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            rows, cols = a.shape[0], 1
        elif a.ndim == 2:
            rows, cols = a.shape
        else:
            rows, cols = int(np.prod(a.shape[:-1])), a.shape[-1]
            a = a.reshape(rows, cols)
        if dtype == "f32":
            blob = np.ascontiguousarray(a, dtype="<f4").tobytes()
        elif dtype == "bf16":
            blob = np.ascontiguousarray(f32_to_bf16(a), dtype="<u2").tobytes()
        elif dtype == "q4_0":
            blob = quant_q4_0(a)
        elif dtype == "q8_0":
            blob = quant_q8_0(a)
        else:
            raise ValueError(f"Unsupported DF2P write dtype {dtype!r}")
        off = (off + 255) & ~255
        entries.append((name, dtype, rows, cols, off, len(blob), blob))
        off += len(blob)

    lines = list(cfg_lines)
    for name, dtype, rows, cols, t_off, nbytes, _ in entries:
        lines.append(f"t {name} {dtype} {rows} {cols} {t_off} {nbytes}")
    lines.append("end")
    idx_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    pad = (-(len(idx_bytes) + 12)) % 4096
    idx_bytes += b" " * pad

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(DF2P_MAGIC + struct.pack("<II", DF2P_VERSION, len(idx_bytes)) + idx_bytes)
        base = fh.tell()
        for _, _, _, _, t_off, _, blob in entries:
            fh.seek(base + t_off)
            fh.write(blob)
        fh.seek(base + off)
        fh.truncate(base + off)
    return base + off


# ---------------------------------------------------------------------------
# 2-GPU TP=2 Sharding Planner (`DFlash2ShardedWeights`)
# ---------------------------------------------------------------------------

ShardStrategy = Literal["col", "row", "rank", "replicated", "pinned_host"]


@dataclass(frozen=True)
class TensorShardSpec:
    name: str
    dtype: str
    full_shape: Tuple[int, int]
    local_shape: Tuple[int, int]
    strategy: ShardStrategy
    full_bytes: int
    vram_bytes_per_card: int
    pinned_host_bytes: int = 0


def _classify_dflash2_tensor(
    t: DF2PTensorInfo,
    tp_size: int,
    selector_placement: Literal["sharded_vram", "pinned_host"],
) -> TensorShardSpec:
    """Assign exact TP sharding strategy and per-card byte budget for a DF2P tensor."""
    name = t.name
    r, c = t.rows, t.cols
    if tp_size <= 1:
        if name.endswith("_codebook") and selector_placement == "pinned_host":
            return TensorShardSpec(name, t.dtype, (r, c), (r, c), "pinned_host", t.nbytes, 0, t.nbytes)
        return TensorShardSpec(name, t.dtype, (r, c), (r, c), "replicated", t.nbytes, t.nbytes, 0)

    # Candidate selector codebooks: pinned host RAM (0 VRAM) or rank-sharded VRAM (50% per card)
    if name.endswith("_codebook"):
        if selector_placement == "pinned_host":
            return TensorShardSpec(name, t.dtype, (r, c), (r, c), "pinned_host", t.nbytes, 0, t.nbytes)
        assert c % tp_size == 0, f"{name} cols {c} not divisible by tp={tp_size}"
        return TensorShardSpec(
            name, t.dtype, (r, c), (r, c // tp_size), "rank", t.nbytes, t.nbytes // tp_size, 0
        )

    # Context fusion projection fc.weight [2560, 12800] -> sharded along K (input) + AllReduce
    if name == "fc.weight":
        assert c % tp_size == 0, f"fc.weight cols {c} not divisible by tp={tp_size}"
        return TensorShardSpec(
            name, t.dtype, (r, c), (r, c // tp_size), "row", t.nbytes, t.nbytes // tp_size, 0
        )

    # Column-parallel (output-sharded) layer projections: q_proj, k_proj, v_proj, gate_proj, up_proj
    if any(
        name.endswith(sfx)
        for sfx in (
            ".self_attn.q_proj.weight",
            ".self_attn.k_proj.weight",
            ".self_attn.v_proj.weight",
            ".mlp.gate_proj.weight",
            ".mlp.up_proj.weight",
        )
    ):
        assert r % tp_size == 0, f"{name} rows {r} not divisible by tp={tp_size}"
        return TensorShardSpec(
            name, t.dtype, (r, c), (r // tp_size, c), "col", t.nbytes, t.nbytes // tp_size, 0
        )

    # Row-parallel (input-sharded + AllReduce) layer projections: o_proj, down_proj
    if any(name.endswith(sfx) for sfx in (".self_attn.o_proj.weight", ".mlp.down_proj.weight")):
        assert c % tp_size == 0, f"{name} cols {c} not divisible by tp={tp_size}"
        return TensorShardSpec(
            name, t.dtype, (r, c), (r, c // tp_size), "row", t.nbytes, t.nbytes // tp_size, 0
        )

    # Tiny norms, conv base_kernels, conv kernel_projections, selector hidden_projection: replicated
    return TensorShardSpec(name, t.dtype, (r, c), (r, c), "replicated", t.nbytes, t.nbytes, 0)


@dataclass
class DFlash2ShardedWeights:
    """2-GPU TP=2 (or TP=1) sharding plan & VRAM budget accounting for DFlash2."""

    cfg: DF2PConfig
    tp_size: int
    selector_placement: Literal["sharded_vram", "pinned_host"]
    ring_dtype: Literal["fp16", "fp32"]
    ring_slots: int
    share_target_lm_head: bool
    draft_vocab_size: int
    specs: Dict[str, TensorShardSpec]
    transformer_vram_per_card: int
    selector_vram_per_card: int
    selector_pinned_host_bytes: int
    ring_vram_per_card: int
    scratch_vram_per_card: int
    head_vram_per_card: int

    @property
    def vram_bytes_per_card(self) -> int:
        return (
            self.transformer_vram_per_card
            + self.selector_vram_per_card
            + self.ring_vram_per_card
            + self.scratch_vram_per_card
            + self.head_vram_per_card
        )

    @property
    def vram_gib_per_card(self) -> float:
        return self.vram_bytes_per_card / float(1 << 30)

    def vram_breakdown(self) -> Dict[str, Any]:
        return {
            "tp_size": self.tp_size,
            "selector_placement": self.selector_placement,
            "ring_dtype": self.ring_dtype,
            "share_target_lm_head": self.share_target_lm_head,
            "draft_vocab_rows_per_card": (self.draft_vocab_size + self.tp_size - 1) // self.tp_size,
            "transformer_vram_bytes": self.transformer_vram_per_card,
            "selector_vram_bytes": self.selector_vram_per_card,
            "selector_pinned_host_bytes": self.selector_pinned_host_bytes,
            "ring_vram_bytes": self.ring_vram_per_card,
            "scratch_vram_bytes": self.scratch_vram_per_card,
            "head_vram_bytes": self.head_vram_per_card,
            "total_vram_bytes_per_card": self.vram_bytes_per_card,
            "total_vram_gib_per_card": self.vram_gib_per_card,
        }

    @classmethod
    def from_header(
        cls,
        header: DF2PPackHeader,
        *,
        tp_size: int = 2,
        selector_placement: Literal["sharded_vram", "pinned_host"] = "sharded_vram",
        ring_dtype: Literal["fp16", "fp32"] = "fp32",
        ring_slots: int = DFLASH2_RING_SLOTS,
        share_target_lm_head: bool = True,
        draft_vocab_size: int = 106299,
        head_row_bytes: int = 2100,
    ) -> "DFlash2ShardedWeights":
        cfg = header.cfg
        if tp_size > 1:
            if cfg.heads % tp_size != 0 or cfg.kv_heads % tp_size != 0 or cfg.inter % tp_size != 0:
                raise ValueError(
                    f"DFlash2 geometry (heads={cfg.heads}, kv={cfg.kv_heads}, inter={cfg.inter}) "
                    f"not divisible by tp_size={tp_size}"
                )

        specs: Dict[str, TensorShardSpec] = {}
        transformer_vram = 0
        selector_vram = 0
        selector_host = 0

        for name in header.tensor_order:
            t = header.tensors[name]
            sp = _classify_dflash2_tensor(t, tp_size, selector_placement)
            specs[name] = sp
            if name.endswith("_codebook"):
                selector_vram += sp.vram_bytes_per_card
                selector_host += sp.pinned_host_bytes
            else:
                transformer_vram += sp.vram_bytes_per_card

        elem_bytes = 2 if ring_dtype == "fp16" else 4
        kv_heads_local = cfg.kv_heads // tp_size
        # K + V rings across all layers + int64 ring tags
        ring_vram = (
            cfg.layers * 2 * ring_slots * kv_heads_local * cfg.head_dim * elem_bytes
            + ring_slots * 8
        )

        # Workspace: activations for T=8, local logits for (draft_vocab / tp) * 7, top-k scratch
        local_dvocab = (draft_vocab_size + tp_size - 1) // tp_size
        act_bytes = cfg.block * (
            cfg.hidden * 8 + (cfg.heads // tp_size) * cfg.head_dim * 3 + (cfg.inter // tp_size) * 2
        ) * 4
        logits_bytes = cfg.n_drafts * local_dvocab * 4
        topk_scratch = cfg.n_drafts * 64 * cfg.top_k * 8 + 256 * 1024
        scratch_vram = act_bytes + logits_bytes + topk_scratch

        # Shared target LM head -> 0 extra VRAM!
        head_vram = 0 if share_target_lm_head else local_dvocab * head_row_bytes

        return cls(
            cfg=cfg,
            tp_size=tp_size,
            selector_placement=selector_placement,
            ring_dtype=ring_dtype,
            ring_slots=ring_slots,
            share_target_lm_head=share_target_lm_head,
            draft_vocab_size=draft_vocab_size,
            specs=specs,
            transformer_vram_per_card=transformer_vram,
            selector_vram_per_card=selector_vram,
            selector_pinned_host_bytes=selector_host,
            ring_vram_per_card=ring_vram,
            scratch_vram_per_card=scratch_vram,
            head_vram_per_card=head_vram,
        )


# ---------------------------------------------------------------------------
# Exact Reference DFlash2 Weights & Forward Engine (TP=1 & TP=2 Equivalent)
# ---------------------------------------------------------------------------

def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    ms = np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32)
    inv = 1.0 / np.sqrt(ms + np.float32(eps))
    return (xf * inv * weight.astype(np.float32)).astype(np.float32)


def _rope_neox(x: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    """Full-head NeoX RoPE matching dflash2.cu rope_table_kernel + norm_rope_kernel."""
    # x: [T, H, HD], positions: [T]
    hd = x.shape[-1]
    half = hd // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = np.power(np.float64(theta), -(2.0 * idx) / np.float64(hd))
    ang = positions.astype(np.float64)[:, None] * inv_freq[None, :]  # [T, half]
    two_pi = 2.0 * math.pi
    ang = ang - two_pi * np.rint(ang / two_pi)
    c = np.cos(ang).astype(np.float32)[:, None, :]
    s = np.sin(ang).astype(np.float32)[:, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(np.float32)


def _dyn_conv_2tap(
    x: np.ndarray,
    dyn_side: np.ndarray,
    base_side: np.ndarray,
    group_size: int,
    resid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact grouped dynamic 2-tap conv matching dflash2.cu conv_kernel / dflash.py GroupedConv.

    Args:
        x: [B, H]
        dyn_side: [B, 2 * G] (tap 0: [:, :G], tap 1: [:, G:2G])
        base_side: [2, H]
        group_size: channels per group (16)
        resid: optional [B, H] residual to add
    """
    b, h = x.shape
    g = h // group_size
    dyn = dyn_side.reshape(b, 2, g, 1)
    base = base_side.reshape(1, 2, g, group_size)
    coeff = base + dyn  # [B, 2, G, group_size]
    xs = x.reshape(b, g, group_size)
    prev = np.zeros_like(xs)
    if b > 1:
        prev[1:] = xs[:-1]
    out = (coeff[:, 0] * xs + coeff[:, 1] * prev).reshape(b, h).astype(np.float32)
    if resid is not None:
        out = (resid + out).astype(np.float32)
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    xf = np.asarray(x, dtype=np.float32)
    return (xf / (1.0 + np.exp(-np.clip(xf, -80.0, 80.0)))).astype(np.float32)


def _topk_rows_deterministic(
    logits: np.ndarray,
    k: int,
    token_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row top-k matching dflash2.cu tie-breaking (higher logit, then lower index)."""
    rows, n = logits.shape
    kk = min(k, n)
    out_vals = np.empty((rows, kk), dtype=np.float32)
    out_ids = np.empty((rows, kk), dtype=np.int32)
    idx_base = np.arange(n, dtype=np.int32)
    for r in range(rows):
        row = logits[r]
        if kk < n // 4:
            cand = np.argpartition(-row, kk - 1)[:kk]
            # Refine exact ties at boundary
            kth = float(np.min(row[cand]))
            tied = np.flatnonzero(row >= kth)
            order = np.lexsort((tied, -row[tied]))
            best = tied[order[:kk]]
        else:
            order = np.lexsort((idx_base, -row))
            best = order[:kk]
        out_vals[r] = row[best]
        out_ids[r] = token_ids[best] if token_ids is not None else best.astype(np.int32)
    return out_vals, out_ids


@dataclass
class DFlash2LayerWeights:
    q_proj: np.ndarray              # [heads*hd, hidden]
    k_proj: np.ndarray              # [kv_heads*hd, hidden]
    v_proj: np.ndarray              # [kv_heads*hd, hidden]
    o_proj: np.ndarray              # [hidden, heads*hd]
    gate_proj: np.ndarray           # [inter, hidden]
    up_proj: np.ndarray             # [inter, hidden]
    down_proj: np.ndarray           # [hidden, inter]
    attn_conv_proj: np.ndarray      # [2*2*groups, hidden]
    mlp_conv_proj: np.ndarray       # [2*2*groups, hidden]
    input_layernorm: np.ndarray     # [hidden]
    post_attn_layernorm: np.ndarray # [hidden]
    q_norm: np.ndarray              # [hd]
    k_norm: np.ndarray              # [hd]
    attn_conv_base: np.ndarray      # [4, hidden]
    mlp_conv_base: np.ndarray       # [4, hidden]


@dataclass
class DFlash2ModelWeights:
    """In-memory float32 weights for a DFlash2 model (real or scaled synthetic)."""

    cfg: DF2PConfig
    fc: np.ndarray                  # [hidden, n_taps * hidden]
    hidden_norm: np.ndarray         # [hidden]
    norm: np.ndarray                # [hidden]
    layers: List[DFlash2LayerWeights]
    sel_proj: np.ndarray            # [rank, hidden]
    pred_codebook: np.ndarray       # [vocab, rank]
    succ_codebook: np.ndarray       # [vocab, rank]
    embed_table: np.ndarray         # [vocab, hidden] (shared from target)
    lm_head: np.ndarray             # [n_dvocab, hidden] (shared from target)
    draft_vocab: Optional[np.ndarray] = None  # [n_dvocab] int32 token ids (None => 0..vocab-1)

    @classmethod
    def make_synthetic(
        cls,
        *,
        hidden: int = 128,
        layers: int = 2,
        heads: int = 8,
        kv_heads: int = 2,
        head_dim: int = 16,
        inter: int = 256,
        vocab: int = 256,
        draft_vocab_size: int = 128,
        rank: int = 32,
        top_k: int = 16,
        conv_group: int = 16,
        window: int = 64,
        block: int = 8,
        taps: Tuple[int, ...] = (5, 15, 25, 35, 45),
        mask_token: int = 250,
        seed: int = 42,
    ) -> "DFlash2ModelWeights":
        """Create a scaled synthetic DFlash2 model with realistic weight statistics."""
        rng = np.random.default_rng(seed)
        cfg = DF2PConfig(
            hidden=hidden,
            layers=layers,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            inter=inter,
            window=window,
            rope_theta=10000.0,
            eps=1e-6,
            block=block,
            conv_group=conv_group,
            conv_kernel=2,
            mask_token=mask_token,
            rank=rank,
            top_k=top_k,
            taps=taps,
            vocab=vocab,
            source="synthetic",
        )
        scale = 1.0 / math.sqrt(hidden)
        n_groups = hidden // conv_group
        dyn_dim = 2 * cfg.conv_kernel * n_groups

        def _mat(r: int, c: int, s: float = scale) -> np.ndarray:
            return (rng.standard_normal((r, c)) * s).astype(np.float32)

        layer_list: List[DFlash2LayerWeights] = []
        for _ in range(layers):
            layer_list.append(
                DFlash2LayerWeights(
                    q_proj=_mat(heads * head_dim, hidden),
                    k_proj=_mat(kv_heads * head_dim, hidden),
                    v_proj=_mat(kv_heads * head_dim, hidden),
                    o_proj=_mat(hidden, heads * head_dim, 1.0 / math.sqrt(heads * head_dim)),
                    gate_proj=_mat(inter, hidden),
                    up_proj=_mat(inter, hidden),
                    down_proj=_mat(hidden, inter, 1.0 / math.sqrt(inter)),
                    attn_conv_proj=_mat(dyn_dim, hidden, scale * 0.5),
                    mlp_conv_proj=_mat(dyn_dim, hidden, scale * 0.5),
                    input_layernorm=(1.0 + 0.1 * rng.standard_normal(hidden)).astype(np.float32),
                    post_attn_layernorm=(1.0 + 0.1 * rng.standard_normal(hidden)).astype(np.float32),
                    q_norm=(1.0 + 0.1 * rng.standard_normal(head_dim)).astype(np.float32),
                    k_norm=(1.0 + 0.1 * rng.standard_normal(head_dim)).astype(np.float32),
                    attn_conv_base=np.stack(
                        [
                            np.ones(hidden, dtype=np.float32),
                            (0.05 * rng.standard_normal(hidden)).astype(np.float32),
                            np.ones(hidden, dtype=np.float32),
                            (0.05 * rng.standard_normal(hidden)).astype(np.float32),
                        ],
                        axis=0,
                    ),
                    mlp_conv_base=np.stack(
                        [
                            np.ones(hidden, dtype=np.float32),
                            (0.05 * rng.standard_normal(hidden)).astype(np.float32),
                            np.ones(hidden, dtype=np.float32),
                            (0.05 * rng.standard_normal(hidden)).astype(np.float32),
                        ],
                        axis=0,
                    ),
                )
            )

        draft_vocab = np.sort(rng.choice(vocab, size=draft_vocab_size, replace=False).astype(np.int32))
        full_head = _mat(vocab, hidden)
        return cls(
            cfg=cfg,
            fc=_mat(hidden, len(taps) * hidden, 1.0 / math.sqrt(len(taps) * hidden)),
            hidden_norm=(1.0 + 0.1 * rng.standard_normal(hidden)).astype(np.float32),
            norm=(1.0 + 0.1 * rng.standard_normal(hidden)).astype(np.float32),
            layers=layer_list,
            sel_proj=_mat(rank, hidden),
            pred_codebook=_mat(vocab, rank, 1.0 / math.sqrt(rank)),
            succ_codebook=_mat(vocab, rank, 1.0 / math.sqrt(rank)),
            embed_table=_mat(vocab, hidden, 0.2),
            lm_head=full_head[draft_vocab].copy(),
            draft_vocab=draft_vocab,
        )


@dataclass
class _DFlash2RingState:
    """Per-sequence committed KV ring for one TP shard (zero rollback on rejection)."""
    k_ring: np.ndarray     # [layers, kv_heads_local, ring_slots, head_dim] float32
    v_ring: np.ndarray     # [layers, kv_heads_local, ring_slots, head_dim] float32
    tags: np.ndarray       # [ring_slots] int64: (epoch << 32) | pos, -1 = invalid
    epoch: int = 1


class _DFlash2Shard:
    """One GPU shard (rank 0 or rank 1 in TP=2, or full model in TP=1)."""

    def __init__(
        self,
        weights: DFlash2ModelWeights,
        rank: int,
        tp_size: int,
        ring_slots: int,
        selector_placement: Literal["sharded_vram", "pinned_host"] = "sharded_vram",
    ) -> None:
        self.cfg = weights.cfg
        self.rank = rank
        self.tp_size = tp_size
        self.ring_slots = ring_slots
        self.selector_placement = selector_placement

        cfg = self.cfg
        assert cfg.heads % tp_size == 0
        assert cfg.kv_heads % tp_size == 0
        assert cfg.inter % tp_size == 0
        assert cfg.rank % tp_size == 0

        self.heads_local = cfg.heads // tp_size
        self.kv_heads_local = cfg.kv_heads // tp_size
        self.inter_local = cfg.inter // tp_size
        self.rank_local = cfg.rank // tp_size

        # Shard fc along input K dimension
        fc_k = weights.fc.shape[1]
        assert fc_k % tp_size == 0
        fc_k_lo = rank * (fc_k // tp_size)
        fc_k_hi = (rank + 1) * (fc_k // tp_size)
        self.fc_k_slice = (fc_k_lo, fc_k_hi)
        self.fc = weights.fc[:, fc_k_lo:fc_k_hi].copy()

        self.hidden_norm = weights.hidden_norm.copy()
        self.norm = weights.norm.copy()
        self.sel_proj = weights.sel_proj.copy()
        self.embed_table = weights.embed_table

        # Shard per-layer matrices 50/50
        q_dim = self.heads_local * cfg.head_dim
        kv_dim = self.kv_heads_local * cfg.head_dim
        q_lo, q_hi = rank * q_dim, (rank + 1) * q_dim
        kv_lo, kv_hi = rank * kv_dim, (rank + 1) * kv_dim
        i_lo, i_hi = rank * self.inter_local, (rank + 1) * self.inter_local

        self.layers: List[DFlash2LayerWeights] = []
        for lw in weights.layers:
            self.layers.append(
                DFlash2LayerWeights(
                    q_proj=lw.q_proj[q_lo:q_hi, :].copy(),
                    k_proj=lw.k_proj[kv_lo:kv_hi, :].copy(),
                    v_proj=lw.v_proj[kv_lo:kv_hi, :].copy(),
                    o_proj=lw.o_proj[:, q_lo:q_hi].copy(),
                    gate_proj=lw.gate_proj[i_lo:i_hi, :].copy(),
                    up_proj=lw.up_proj[i_lo:i_hi, :].copy(),
                    down_proj=lw.down_proj[:, i_lo:i_hi].copy(),
                    attn_conv_proj=lw.attn_conv_proj.copy(),
                    mlp_conv_proj=lw.mlp_conv_proj.copy(),
                    input_layernorm=lw.input_layernorm.copy(),
                    post_attn_layernorm=lw.post_attn_layernorm.copy(),
                    q_norm=lw.q_norm.copy(),
                    k_norm=lw.k_norm.copy(),
                    attn_conv_base=lw.attn_conv_base.copy(),
                    mlp_conv_base=lw.mlp_conv_base.copy(),
                )
            )

        # Shard draft head along vocabulary axis (reusing target's vocab-sharded LM head!)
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

        # Selector codebooks: either rank-sharded VRAM or pinned host reference
        if selector_placement == "sharded_vram":
            r_lo, r_hi = rank * self.rank_local, (rank + 1) * self.rank_local
            self.rank_slice = (r_lo, r_hi)
            self.pred_cb_local = weights.pred_codebook[:, r_lo:r_hi].copy()
            self.succ_cb_local = weights.succ_codebook[:, r_lo:r_hi].copy()
        else:
            self.rank_slice = (0, cfg.rank)
            self.pred_cb_local = weights.pred_codebook
            self.succ_cb_local = weights.succ_codebook

        self._rings: Dict[int, _DFlash2RingState] = {}

    def _ring(self, seq_id: int) -> _DFlash2RingState:
        st = self._rings.get(seq_id)
        if st is None:
            st = _DFlash2RingState(
                k_ring=np.zeros(
                    (self.cfg.layers, self.kv_heads_local, self.ring_slots, self.cfg.head_dim),
                    dtype=np.float32,
                ),
                v_ring=np.zeros(
                    (self.cfg.layers, self.kv_heads_local, self.ring_slots, self.cfg.head_dim),
                    dtype=np.float32,
                ),
                tags=np.full((self.ring_slots,), -1, dtype=np.int64),
                epoch=1,
            )
            self._rings[seq_id] = st
        return st

    def reset_sequence(self, seq_id: int) -> None:
        st = self._rings.get(seq_id)
        if st is not None:
            st.epoch += 1
            st.tags.fill(-1)

    def fc_partial(self, taps_flat: np.ndarray) -> np.ndarray:
        lo, hi = self.fc_k_slice
        return (taps_flat[:, lo:hi] @ self.fc.T).astype(np.float32)

    def write_context_kv(self, seq_id: int, hctx: np.ndarray, positions: np.ndarray) -> None:
        st = self._ring(seq_id)
        cfg = self.cfg
        n = hctx.shape[0]
        slots = (positions % self.ring_slots).astype(np.int64)
        ep_tag = (np.int64(st.epoch) << np.int64(32)) | positions.astype(np.int64)
        for l, lw in enumerate(self.layers):
            kc = (hctx @ lw.k_proj.T).reshape(n, self.kv_heads_local, cfg.head_dim)
            kc = _rope_neox(_rms_norm(kc, lw.k_norm, cfg.eps), positions, cfg.rope_theta)
            vc = (hctx @ lw.v_proj.T).reshape(n, self.kv_heads_local, cfg.head_dim)
            for i in range(n):
                s = int(slots[i])
                st.k_ring[l, :, s, :] = kc[i]
                st.v_ring[l, :, s, :] = vc[i]
        st.tags[slots] = ep_tag

    def layer_attn_partial(
        self,
        seq_id: int,
        layer_idx: int,
        xc: np.ndarray,
        block_pos: np.ndarray,
        anchor_pos: int,
    ) -> np.ndarray:
        """Run local Q/K/V, QK-norm + RoPE, local ring+block GQA attention, and local o_proj."""
        cfg = self.cfg
        lw = self.layers[layer_idx]
        st = self._ring(seq_id)
        b = xc.shape[0]
        hd = cfg.head_dim
        gqa = cfg.gqa_group

        q = (xc @ lw.q_proj.T).reshape(b, self.heads_local, hd)
        k = (xc @ lw.k_proj.T).reshape(b, self.kv_heads_local, hd)
        v = (xc @ lw.v_proj.T).reshape(b, self.kv_heads_local, hd)
        q = _rope_neox(_rms_norm(q, lw.q_norm, cfg.eps), block_pos, cfg.rope_theta)
        k = _rope_neox(_rms_norm(k, lw.k_norm, cfg.eps), block_pos, cfg.rope_theta)

        lo = max(0, anchor_pos - (cfg.window - 1))
        nctx = max(0, anchor_pos - lo)
        ep_hi = np.int64(st.epoch) << np.int64(32)
        scale = np.float32(1.0 / math.sqrt(hd))

        ao = np.empty((b, self.heads_local, hd), dtype=np.float32)

        if nctx > 0:
            ctx_pos = np.arange(lo, anchor_pos, dtype=np.int64)
            ctx_slots = ctx_pos % self.ring_slots
            slot_valid = st.tags[ctx_slots] == (ep_hi | ctx_pos)  # [nctx]
            # Per query row visibility: (anchor_pos + row) - ctx_pos < window
            win_valid = (block_pos.astype(np.int64)[:, None] - ctx_pos[None, :]) < cfg.window
            ctx_mask = win_valid & slot_valid[None, :]  # [B, nctx]
            k_ctx = st.k_ring[layer_idx, :, ctx_slots, :].transpose(1, 0, 2)  # [kv_local, nctx, hd]
            v_ctx = st.v_ring[layer_idx, :, ctx_slots, :].transpose(1, 0, 2)  # [kv_local, nctx, hd]
        else:
            ctx_mask = np.zeros((b, 0), dtype=bool)
            k_ctx = np.zeros((self.kv_heads_local, 0, hd), dtype=np.float32)
            v_ctx = np.zeros((self.kv_heads_local, 0, hd), dtype=np.float32)

        # Concatenate ring keys + non-causal block keys [kv_local, nctx + B, hd]
        k_blk = k.transpose(1, 0, 2)  # [kv_local, B, hd]
        v_blk = v.transpose(1, 0, 2)
        k_all = np.concatenate([k_ctx, k_blk], axis=1)
        v_all = np.concatenate([v_ctx, v_blk], axis=1)
        full_mask = np.concatenate([ctx_mask, np.ones((b, b), dtype=bool)], axis=1)  # [B, nctx+B]

        for kvh in range(self.kv_heads_local):
            kk = k_all[kvh]  # [nkeys, hd]
            vv = v_all[kvh]  # [nkeys, hd]
            for g in range(gqa):
                qh = kvh * gqa + g
                scores = (q[:, qh, :] @ kk.T) * scale  # [B, nkeys]
                scores = np.where(full_mask, scores, np.float32(-1e30))
                m = np.max(scores, axis=-1, keepdims=True)
                ex = np.where(full_mask, np.exp(scores - m), np.float32(0.0))
                denom = np.sum(ex, axis=-1, keepdims=True)
                probs = ex / np.maximum(denom, np.float32(1e-30))
                ao[:, qh, :] = (probs @ vv).astype(np.float32)

        ao_flat = ao.reshape(b, self.heads_local * hd)
        return (ao_flat @ lw.o_proj.T).astype(np.float32)

    def layer_mlp_partial(self, layer_idx: int, xc: np.ndarray) -> np.ndarray:
        lw = self.layers[layer_idx]
        gate = xc @ lw.gate_proj.T
        up = xc @ lw.up_proj.T
        hidden_act = _silu(gate) * up
        return (hidden_act @ lw.down_proj.T).astype(np.float32)

    def head_local_topk(self, fn_draft: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        logits = (fn_draft @ self.lm_head_local.T).astype(np.float32)
        return _topk_rows_deterministic(logits, self.cfg.top_k, self.draft_vocab_local)

    def selector_partial_scores(
        self, prev_tok: int, cand_toks: np.ndarray, hp_row: np.ndarray
    ) -> np.ndarray:
        lo, hi = self.rank_slice
        vp = self.pred_cb_local[prev_tok] * hp_row[lo:hi]
        succ = self.succ_cb_local[cand_toks]  # [top_k, rank_local]
        return (succ @ vp).astype(np.float32)


class DFlash2Engine:
    """Reference DFlash2 execution engine supporting TP=1 and TP=2 exact sharded execution."""

    def __init__(
        self,
        weights: DFlash2ModelWeights,
        *,
        tp_size: int = 2,
        ring_slots: int = DFLASH2_RING_SLOTS,
        selector_placement: Literal["sharded_vram", "pinned_host"] = "sharded_vram",
    ) -> None:
        self.cfg = weights.cfg
        self.tp_size = tp_size
        self.ring_slots = ring_slots
        self.selector_placement = selector_placement
        self.shards = [
            _DFlash2Shard(
                weights,
                rank=r,
                tp_size=tp_size,
                ring_slots=ring_slots,
                selector_placement=selector_placement,
            )
            for r in range(tp_size)
        ]

    def reset_sequence(self, seq_id: int) -> None:
        for sh in self.shards:
            sh.reset_sequence(seq_id)

    def update_context(
        self,
        seq_id: int,
        tap_hiddens: np.ndarray,
        start_pos: int,
    ) -> np.ndarray:
        """Project 5-layer target taps [n_acc, n_taps, hidden] -> K/V into committed ring."""
        taps = np.asarray(tap_hiddens, dtype=np.float32)
        if taps.ndim == 2:
            taps = taps[None, :, :]
        n_acc = taps.shape[0]
        if n_acc == 0:
            return np.zeros((0, self.cfg.hidden), dtype=np.float32)
        taps_flat = taps.reshape(n_acc, -1)
        # Sharded fc.weight + AllReduce(sum)
        fcy = sum((sh.fc_partial(taps_flat) for sh in self.shards))
        hctx = _rms_norm(fcy, self.shards[0].hidden_norm, self.cfg.eps)
        positions = np.arange(start_pos, start_pos + n_acc, dtype=np.int32)
        for sh in self.shards:
            sh.write_context_kv(seq_id, hctx, positions)
        return hctx

    def forward_block(
        self,
        seq_id: int,
        anchor_token: int,
        anchor_pos: int,
        *,
        n_drafts: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run T=block DFlash2 forward pass + distributed top-16 + bilinear walk.

        Returns:
            (draft_tokens [n_drafts], confidences [n_drafts], fn_hidden [B, hidden], topk_ids [n_drafts, top_k])
        """
        cfg = self.cfg
        b = cfg.block
        nd = cfg.n_drafts if n_drafts is None else max(1, min(cfg.n_drafts, int(n_drafts)))

        block_tokens = np.full((b,), cfg.mask_token, dtype=np.int32)
        block_tokens[0] = int(anchor_token)
        block_pos = np.arange(anchor_pos, anchor_pos + b, dtype=np.int32)

        sh0 = self.shards[0]
        h = sh0.embed_table[block_tokens].astype(np.float32).copy()  # [B, H]
        half_dyn = 2 * cfg.conv_groups

        for l in range(cfg.layers):
            lw0 = sh0.layers[l]
            # Attention block: RMSNorm -> dyn conv prepare -> sharded QKVO + AllReduce -> dyn conv finish + resid
            xn = _rms_norm(h, lw0.input_layernorm, cfg.eps)
            dyn_a = (xn @ lw0.attn_conv_proj.T).astype(np.float32)
            xc = _dyn_conv_2tap(xn, dyn_a[:, :half_dyn], lw0.attn_conv_base[:2], cfg.conv_group)
            o_full = sum(
                (sh.layer_attn_partial(seq_id, l, xc, block_pos, anchor_pos) for sh in self.shards)
            )
            h = _dyn_conv_2tap(
                o_full, dyn_a[:, half_dyn:], lw0.attn_conv_base[2:4], cfg.conv_group, resid=h
            )

            # MLP block: RMSNorm -> dyn conv prepare -> sharded SwiGLU + AllReduce -> dyn conv finish + resid
            xn = _rms_norm(h, lw0.post_attn_layernorm, cfg.eps)
            dyn_m = (xn @ lw0.mlp_conv_proj.T).astype(np.float32)
            xc = _dyn_conv_2tap(xn, dyn_m[:, :half_dyn], lw0.mlp_conv_base[:2], cfg.conv_group)
            mlp_full = sum((sh.layer_mlp_partial(l, xc) for sh in self.shards))
            h = _dyn_conv_2tap(
                mlp_full, dyn_m[:, half_dyn:], lw0.mlp_conv_base[2:4], cfg.conv_group, resid=h
            )

        fn = _rms_norm(h, sh0.norm, cfg.eps)  # [B, H]
        fn_draft = fn[1 : 1 + nd]  # rows 1..nd

        # Distributed top-16 across vocab-sharded target LM head
        local_pairs = [sh.head_local_topk(fn_draft) for sh in self.shards]
        if self.tp_size == 1:
            unary, toptok = local_pairs[0]
        else:
            merged_vals = np.concatenate([p[0] for p in local_pairs], axis=1)  # [nd, tp * top_k]
            merged_ids = np.concatenate([p[1] for p in local_pairs], axis=1)
            unary = np.empty((nd, cfg.top_k), dtype=np.float32)
            toptok = np.empty((nd, cfg.top_k), dtype=np.int32)
            for r in range(nd):
                order = np.lexsort((merged_ids[r], -merged_vals[r]))[: cfg.top_k]
                unary[r] = merged_vals[r, order]
                toptok[r] = merged_ids[r, order]

        # Candidate selector hidden projection + rank-256 bilinear walk left-to-right
        hp = (fn_draft @ sh0.sel_proj.T).astype(np.float32)  # [nd, rank]
        out_tok = np.empty((nd,), dtype=np.int32)
        out_prob = np.empty((nd,), dtype=np.float32)
        prev = int(anchor_token)

        for i in range(nd):
            cands = toptok[i]
            if self.selector_placement == "sharded_vram":
                bi = sum((sh.selector_partial_scores(prev, cands, hp[i]) for sh in self.shards))
            else:
                # Pinned host RAM gather (only 1 pred row + 16 succ rows!)
                bi = sh0.selector_partial_scores(prev, cands, hp[i])
            sc = unary[i] + bi
            best_j = int(np.argmax(sc))
            bv = float(sc[best_j])
            z = float(np.sum(np.exp(sc - bv)))
            out_tok[i] = int(cands[best_j])
            out_prob[i] = np.float32(1.0 / z)
            prev = int(out_tok[i])

        return out_tok, out_prob, fn, toptok


# ---------------------------------------------------------------------------
# DFlash2Drafter (DrafterProtocol implementation)
# ---------------------------------------------------------------------------

class DFlash2Drafter(BaseDrafter):
    """Sharded TP=2 (or TP=1) DFlash2 block drafter implementing DrafterProtocol."""

    name: str = "dflash2"

    def __init__(
        self,
        cfg: Optional[DrafterConfig] = None,
        *,
        pack_path: Optional[str] = None,
        vocab_path: Optional[str] = None,
        weights: Optional[DFlash2ModelWeights] = None,
        sharded: Optional[bool] = None,
        tp_size: Optional[int] = None,
        selector_placement: Literal["sharded_vram", "pinned_host"] = "sharded_vram",
        ring_dtype: Literal["fp16", "fp32"] = "fp32",
        share_target_lm_head: bool = True,
        controller: Optional[AdaptiveSpecController] = None,
    ) -> None:
        self.cfg = cfg or DrafterConfig(kind="dflash2")
        self.pack_path = pack_path or self.cfg.dflash2_pack_path
        self.vocab_path = vocab_path or self.cfg.dflash2_vocab_path
        self.sharded = self.cfg.sharded if sharded is None else bool(sharded)
        self.tp_size = (2 if self.sharded else 1) if tp_size is None else int(tp_size)
        self.selector_placement = selector_placement
        self.ring_dtype = ring_dtype
        self.share_target_lm_head = share_target_lm_head

        self.header: Optional[DF2PPackHeader] = None
        self.draft_vocab: Optional[np.ndarray] = None
        self.sharding_plan: Optional[DFlash2ShardedWeights] = None
        self.engine: Optional[DFlash2Engine] = None

        if weights is not None:
            self.engine = DFlash2Engine(
                weights,
                tp_size=self.tp_size,
                ring_slots=max(DFLASH2_RING_SLOTS, weights.cfg.window + 16),
                selector_placement=selector_placement,
            )
            self._df2_cfg = weights.cfg
            self.draft_vocab = weights.draft_vocab
            self._vram_override = self._estimate_synthetic_vram(weights)
        else:
            self._vram_override = None
            if self.pack_path and os.path.isfile(self.pack_path):
                self.header = parse_dflash2_pack(self.pack_path)
                self._df2_cfg = self.header.cfg
                if self.vocab_path and os.path.isfile(self.vocab_path):
                    self.draft_vocab = load_draft_vocab(self.vocab_path)
                dv_size = int(self.draft_vocab.size) if self.draft_vocab is not None else self._df2_cfg.vocab
                self.sharding_plan = DFlash2ShardedWeights.from_header(
                    self.header,
                    tp_size=self.tp_size,
                    selector_placement=selector_placement,
                    ring_dtype=ring_dtype,
                    share_target_lm_head=share_target_lm_head,
                    draft_vocab_size=dv_size,
                )
            else:
                self._df2_cfg = DF2PConfig()

        max_k = min(self.cfg.max_draft_tokens, self._df2_cfg.n_drafts)
        self.controller = controller or AdaptiveSpecController(
            min_k=1, max_k=max_k, init_k=max_k, parallel_draft=True
        )
        self._last_proposal: Dict[int, DraftProposal] = {}
        self._seq_next_ctx_pos: Dict[int, int] = {}

    def _estimate_synthetic_vram(self, w: DFlash2ModelWeights) -> int:
        total = w.fc.nbytes // self.tp_size + w.hidden_norm.nbytes + w.norm.nbytes + w.sel_proj.nbytes
        for lw in w.layers:
            total += (
                lw.q_proj.nbytes + lw.k_proj.nbytes + lw.v_proj.nbytes + lw.o_proj.nbytes
                + lw.gate_proj.nbytes + lw.up_proj.nbytes + lw.down_proj.nbytes
            ) // self.tp_size
            total += lw.attn_conv_proj.nbytes + lw.mlp_conv_proj.nbytes
        if self.selector_placement == "sharded_vram":
            total += (w.pred_codebook.nbytes + w.succ_codebook.nbytes) // self.tp_size
        return int(total)

    @property
    def tap_layers(self) -> Tuple[int, ...]:
        return self._df2_cfg.taps

    @property
    def mask_token(self) -> int:
        return self._df2_cfg.mask_token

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
        self._seq_next_ctx_pos[seq_id] = 0

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        if self.engine is None or tap_hiddens is None:
            self._seq_next_ctx_pos[seq_id] = start_pos + len(tokens)
            return
        self.engine.update_context(seq_id, tap_hiddens, start_pos)
        self._seq_next_ctx_pos[seq_id] = start_pos + int(np.asarray(tap_hiddens).shape[0])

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
                "DFlash2Drafter has parsed pack metadata only; bind weights/engine before calling propose()."
            )
        if tap_hidden is not None:
            th = np.asarray(tap_hidden, dtype=np.float32)
            n_new = 1 if th.ndim == 2 else th.shape[0]
            ctx_pos = max(0, pos - n_new)
            self.engine.update_context(seq_id, th, ctx_pos)
            self._seq_next_ctx_pos[seq_id] = ctx_pos + n_new

        nd = min(self.cfg.max_draft_tokens, self.controller.effective_spec_k, self._df2_cfg.n_drafts)
        toks, probs, _, cands = self.engine.forward_block(
            seq_id, anchor_token=anchor_token, anchor_pos=pos, n_drafts=nd
        )
        draft_ms = (time.perf_counter() - t0) * 1e3
        prop = DraftProposal(
            tokens=[int(x) for x in toks.tolist()],
            confidences=[float(x) for x in probs.tolist()],
            source="dflash2",
            draft_ms=draft_ms,
            candidate_ids=cands,
        )
        self._last_proposal[seq_id] = prop
        return prop

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        # Commit ONLY accepted rows' taps into the ring (rejected drafts never enter the ring!)
        if self.engine is not None and outcome.tap_hiddens is not None:
            self.engine.update_context(seq_id, outcome.tap_hiddens, start_pos)
            self._seq_next_ctx_pos[seq_id] = start_pos + int(np.asarray(outcome.tap_hiddens).shape[0])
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
                "selector_placement": self.selector_placement,
                "taps": self.tap_layers,
                "mask_token": self.mask_token,
            }
        )
        if self.sharding_plan is not None:
            out["vram_breakdown"] = self.sharding_plan.vram_breakdown()
        return out


# ---------------------------------------------------------------------------
# Custom gfx1100 AMDGPU Bare-Metal Kernels (Offline Compiled via ROCm clang)
# ---------------------------------------------------------------------------

def dflash2_q4_gemv_t8_src(
    n_in: int = 2560,
    max_cols: int = 8,
    kernel_name: str = "dflash2_q4_gemv_t8",
    *,
    loop_cols: Optional[int] = None,
    rows_per_sub: int = 2,
    sub_lanes: int = 32,
    wg_size: int = 128,
    row_offset: int = 0,
) -> str:
    """RDNA3 gfx1100 Q4_0 T<=8 GEMV/GEMM kernel using Wave32 v_dot4_i32_iu8 (sudot4).

    Clamped row pointers (zero inner-loop divergence), unbranched fast path for exact `ncols`,
    multi-row activation/xsum reuse, and d16-safe global_load_b32 weight scales.
    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `dims[0] = n_out`, `dims[1] = ncols`.
    """
    assert n_in % 32 == 0 and 1 <= max_cols <= 8
    assert sub_lanes in (8, 16, 32) and wg_size in (32, 64, 128, 256)
    cols_lim = max_cols if loop_cols is None else max(1, min(max_cols, int(loop_cols)))
    nb = n_in // 32
    groups_per_wave = 32 // sub_lanes
    waves_per_wg = wg_size // 32
    rows_per_wave = groups_per_wave * rows_per_sub
    sub_sum = {32: "wave_sum", 16: "sub16_sum", 8: "sub8_sum"}[sub_lanes]
    even_nb = (nb % 2) == 0

    def _load_dw(r: int) -> str:
        if even_nb:
            return (
                f"u32 dwp{r}; __builtin_memcpy(&dwp{r}, (const u8*)(wrow_d{r} + (blk & ~1u)), 4); "
                f"const float dw{r} = f16_to_f32((blk & 1u) ? (dwp{r} >> 16) : (dwp{r} & 0xffffu));"
            )
        return f"const float dw{r} = f16_to_f32(ld_u16((const u8*)(wrow_d{r} + blk)));"

    def _col_dot_fast(c: int) -> str:
        lines = [
            "{",
            f"const u8* xp = (const u8*)(xq + (u64){c}u * {n_in}u + (u64)blk * 32u);",
            "const u32x4 xlo = ld_u32x4(xp);",
            "const u32x4 xhi = ld_u32x4(xp + 16u);",
            f"const float dx = xd[(u64){c}u * {nb}u + blk];",
            "const i32 xs = 8 * (dot16_ss((u32x4){0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}, xlo)"
            " + dot16_ss((u32x4){0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}, xhi));",
        ]
        for r in range(rows_per_sub):
            lines.append(
                f"{{\n"
                f"  i32 isum = dot4_us(wq{r}.x & 0x0F0F0F0Fu, xlo.x, 0);\n"
                f"  isum = dot4_us(wq{r}.y & 0x0F0F0F0Fu, xlo.y, isum);\n"
                f"  isum = dot4_us(wq{r}.z & 0x0F0F0F0Fu, xlo.z, isum);\n"
                f"  isum = dot4_us(wq{r}.w & 0x0F0F0F0Fu, xlo.w, isum);\n"
                f"  isum = dot4_us((wq{r}.x >> 4) & 0x0F0F0F0Fu, xhi.x, isum);\n"
                f"  isum = dot4_us((wq{r}.y >> 4) & 0x0F0F0F0Fu, xhi.y, isum);\n"
                f"  isum = dot4_us((wq{r}.z >> 4) & 0x0F0F0F0Fu, xhi.z, isum);\n"
                f"  isum = dot4_us((wq{r}.w >> 4) & 0x0F0F0F0Fu, xhi.w, isum);\n"
                f"  acc{r}_{c} = __builtin_fmaf(dw{r} * dx, (float)(isum - xs), acc{r}_{c});\n"
                f"}}"
            )
        lines.append("}")
        return "\n".join(lines)

    q_row_off_u = f" + {row_offset * (n_in // 2)}ull" if row_offset else ""
    d_row_off_u = f" + {row_offset * nb}ull" if row_offset else ""
    w_ptrs = "\n".join(
        f"const u32 r{r} = ((i32)(row0 + {r}u) < n_out) ? (row0 + {r}u) : row0;\n"
        f"const u8* wrow_q{r} = w_qs{q_row_off_u} + (u64)r{r} * {n_in // 2}u;\n"
        f"const u16* wrow_d{r} = w_d{d_row_off_u} + (u64)r{r} * {nb}u;"
        for r in range(rows_per_sub)
    )
    acc_decls = "\n".join(
        f"float acc{r}_{c} = 0.0f;" for r in range(rows_per_sub) for c in range(cols_lim)
    )
    w_loads = "\n".join(
        f"const u32x4 wq{r} = ld_u32x4(wrow_q{r} + (u64)blk * 16u);\n{_load_dw(r)}"
        for r in range(rows_per_sub)
    )
    col_body_fast = "\n".join(_col_dot_fast(c) for c in range(cols_lim))
    red_fast = "\n".join(
        f"{{ const float s = {sub_sum}(acc{r}_{c}); if (sub_lane == 0u && (i32)(row0 + {r}u) < n_out) y[(u64){c}u * (u64)n_out + row0 + {r}u] = s; }}"
        for c in range(cols_lim) for r in range(rows_per_sub)
    )

    fb_acc_decls = "\n".join(f"float gacc{r} = 0.0f;" for r in range(rows_per_sub))
    fb_dots = "\n".join(
        f"{{\n"
        f"  i32 isum = dot4_us(wq{r}.x & 0x0F0F0F0Fu, xlo.x, 0);\n"
        f"  isum = dot4_us(wq{r}.y & 0x0F0F0F0Fu, xlo.y, isum);\n"
        f"  isum = dot4_us(wq{r}.z & 0x0F0F0F0Fu, xlo.z, isum);\n"
        f"  isum = dot4_us(wq{r}.w & 0x0F0F0F0Fu, xlo.w, isum);\n"
        f"  isum = dot4_us((wq{r}.x >> 4) & 0x0F0F0F0Fu, xhi.x, isum);\n"
        f"  isum = dot4_us((wq{r}.y >> 4) & 0x0F0F0F0Fu, xhi.y, isum);\n"
        f"  isum = dot4_us((wq{r}.z >> 4) & 0x0F0F0F0Fu, xhi.z, isum);\n"
        f"  isum = dot4_us((wq{r}.w >> 4) & 0x0F0F0F0Fu, xhi.w, isum);\n"
        f"  gacc{r} = __builtin_fmaf(dw{r} * dx, (float)(isum - xs), gacc{r});\n"
        f"}}"
        for r in range(rows_per_sub)
    )
    fb_red = "\n".join(
        f"{{ const float s = {sub_sum}(gacc{r}); if (sub_lane == 0u && (i32)(row0 + {r}u) < n_out) y[(u64)c * (u64)n_out + row0 + {r}u] = s; }}"
        for r in range(rows_per_sub)
    )

    return RDNA3_PRELUDE + rf"""
// Planar Q4_0 weights: qs[n_out, {n_in // 2}] u8 (16 B/block), wd[n_out, {nb}] f16 scales.
// Planar int8 activations: xq[ncols, {n_in}] i8, xd[ncols, {nb}] f32 scales.
KERNEL({kernel_name}, {wg_size})(
    float* __restrict__ y,
    const u8* __restrict__ w_qs,
    const u16* __restrict__ w_d,
    const i8* __restrict__ xq,
    const float* __restrict__ xd,
    const i32* __restrict__ dims
) {{
  const i32 n_out = dims[0];
  const i32 ncols = dims[1];
  const u32 lane = lane_id();
  const u32 wave = tid() >> 5;
  const u32 sub_gid = lane / {sub_lanes}u;
  const u32 sub_lane = lane & {sub_lanes - 1}u;
  const u32 row0 = (wg_id() * {waves_per_wg}u + wave) * {rows_per_wave}u + sub_gid * {rows_per_sub}u;
  if ((i32)row0 >= n_out) return;

  {w_ptrs}

  if (ncols == {cols_lim}) {{
    {acc_decls}
    #pragma nounroll
    for (u32 blk = sub_lane; blk < {nb}u; blk += {sub_lanes}u) {{
      {w_loads}
      {col_body_fast}
    }}
    {red_fast}
    return;
  }}

  for (i32 c = 0; c < ncols && c < {max_cols}; c++) {{
    {fb_acc_decls}
    #pragma nounroll
    for (u32 blk = sub_lane; blk < {nb}u; blk += {sub_lanes}u) {{
      {w_loads}
      const u8* xp = (const u8*)(xq + (u64)c * {n_in}u + (u64)blk * 32u);
      const u32x4 xlo = ld_u32x4(xp);
      const u32x4 xhi = ld_u32x4(xp + 16u);
      const float dx = xd[(u64)c * {nb}u + blk];
      const i32 xs = 8 * (dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, xlo)
                        + dot16_ss((u32x4){{0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u}}, xhi));
      {fb_dots}
    }}
    {fb_red}
  }}
}}
"""


def dflash2_dyn_conv_src(
    hidden: int = 2560,
    group: int = 16,
    rows: int = 8,
    kernel_name: str = "dflash2_dyn_conv",
) -> str:
    """RDNA3 gfx1100 grouped dynamic 2-tap conv over T=8 block rows (prepare or finish+resid).

    Pointer-only ABI for TinyGrad Tensor.custom_kernel:
      `params[0] = dyn_stride`, `params[1] = add_resid`, `params[2] = dyn_col_offset`.
    """
    groups = hidden // group
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 128)(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    const float* __restrict__ resid,
    const i32* __restrict__ params
) {{
  const i32 dyn_stride = params[0];
  const i32 add_resid = params[1];
  const i32 dyn_col_off = params[2];
  const u32 idx = wg_id() * 128u + tid();
  if (idx >= {rows * hidden}u) return;
  const u32 b = idx / {hidden}u;
  const u32 c = idx % {hidden}u;
  const u32 g = c / {group}u;

  const u64 dbase = (u64)b * (u64)dyn_stride + (u64)dyn_col_off;
  const float k0 = base[c] + dyn[dbase + g];
  float acc = k0 * x[idx];
  if (b > 0u) {{
    const float k1 = base[{hidden}u + c] + dyn[dbase + {groups}u + g];
    acc = __builtin_fmaf(k1, x[(u64)(b - 1u) * {hidden}u + c], acc);
  }}
  out[idx] = add_resid ? (resid[idx] + acc) : acc;
}}
"""


def dflash2_ring_attn_t8_src(
    n_kv_local: int = 4,
    gqa: int = 4,
    head_dim: int = 128,
    ring_slots: int = DFLASH2_RING_SLOTS,
    window: int = 2048,
    block_rows: int = 8,
    kernel_name: str = "dflash2_ring_attn_t8",
    *,
    n_splits: int = 32,
) -> str:
    """RDNA3 gfx1100 Split-K online-softmax GQA attention over tagged 2064-slot ring + 8 block keys.

    Each WG of 256 threads (8 Wave32s = 8 query rows) processes one `(kvh, split_id)` slice:
      - Cooperatively loads an 8-key K/V tile into 8.2 KB LDS using coalesced `f32x4` loads.
      - Reuses each ring KV load across all 8 block rows x 4 GQA heads (= 32 Q vectors!).
      - Computes tile-level online softmax (`sub8_sum` across 8 dim-groups of 4x f32x4) and writes
        partial `(part_o, part_m, part_l)` for `dflash2_ring_attn_t8_merge_src`.
    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = anchor_pos`, `params[1] = epoch`.
    """
    assert head_dim == 128 and gqa == 4 and n_splits >= 1
    n_heads_local = n_kv_local * gqa
    scale = 1.0 / math.sqrt(head_dim)
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 256)(
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const float* __restrict__ q,
    const float* __restrict__ k_ring,
    const float* __restrict__ v_ring,
    const float* __restrict__ k_blk,
    const float* __restrict__ v_blk,
    const i64* __restrict__ tags,
    const i32* __restrict__ params
) {{
  const i32 anchor_pos = params[0];
  const i32 epoch = params[1];
  const u32 kvh = wg_id();
  const u32 sp = wg_id_y() % {n_splits}u;
  const u32 rg = wg_id_y() / {n_splits}u;
  if (kvh >= {n_kv_local}u) return;

  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;
  const u32 row = rg * 8u + wave;
  const u32 g = lane >> 3;
  const u32 d_grp = lane & 7u;
  const u32 qh = kvh * {gqa}u + g;

  i32 lo = anchor_pos - ({window} - 1);
  if (lo < 0) lo = 0;
  i32 nctx = anchor_pos - lo;
  if (nctx < 0) nctx = 0;
  const i32 nkeys = nctx + {block_rows};
  const i32 chunk = (nkeys + {n_splits - 1}) / {n_splits};
  const i32 s_lo = (i32)sp * chunk;
  i32 s_hi = s_lo + chunk;
  if (s_hi > nkeys) s_hi = nkeys;

  if (s_lo >= s_hi) {{
    if (row < {block_rows}u && lane < {gqa}u) {{
      const u64 ml_idx = ((u64)row * {n_heads_local}u + (kvh * {gqa}u + lane)) * {n_splits}u + sp;
      part_m[ml_idx] = -3.0e38f;
      part_l[ml_idx] = 0.0f;
    }}
    return;
  }}

  __attribute__((shared)) f32x4 s_k[8 * 32];
  __attribute__((shared)) f32x4 s_v[8 * 32];
  __attribute__((shared)) i32 s_kp[8];

  f32x4 q0 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 q1 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 q2 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 q3 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  if (row < {block_rows}u) {{
    const float* qp = q + ((u64)row * {n_heads_local}u + qh) * 128u + d_grp * 4u;
    q0 = ld_f32x4(qp + 0u) * {scale:.9f}f;
    q1 = ld_f32x4(qp + 32u) * {scale:.9f}f;
    q2 = ld_f32x4(qp + 64u) * {scale:.9f}f;
    q3 = ld_f32x4(qp + 96u) * {scale:.9f}f;
  }}

  f32x4 o0 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 o1 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 o2 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  f32x4 o3 = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float m_cur = -3.0e38f;
  float l_cur = 0.0f;
  const i32 q_pos = anchor_pos + (i32)row;
  const i64 ep_hi = ((i64)epoch) << 32;

  const i32 c_hi = (s_hi < nctx) ? s_hi : nctx;
  if (s_lo < c_hi) {{
    u32 slot0 = (u32)((lo + s_lo) % {ring_slots});
    for (i32 base_ki = s_lo; base_ki < c_hi; base_ki += 8) {{
      const i32 ki = base_ki + (i32)wave;
      i32 kp_val = -1;
      if (ki < c_hi) {{
        const i32 kp = lo + ki;
        u32 slot = slot0 + wave;
        if (slot >= {ring_slots}u) slot -= {ring_slots}u;
        i32 is_ok = 0;
        if (lane == 0u) is_ok = (tags[slot] == (ep_hi | (i64)kp)) ? 1 : 0;
        is_ok = read_lane_i32(is_ok, 0u);
        if (is_ok) {{
          const u64 kbase = ((u64)kvh * {ring_slots}u + slot) * 128u + lane * 4u;
          s_k[wave * 32u + lane] = ld_f32x4(k_ring + kbase);
          s_v[wave * 32u + lane] = ld_f32x4(v_ring + kbase);
          kp_val = kp;
        }}
      }}
      if (lane == 0u) s_kp[wave] = kp_val;
      slot0 += 8u;
      if (slot0 >= {ring_slots}u) slot0 -= {ring_slots}u;
      BAR();

      if (row < {block_rows}u) {{
        float sc[8];
        u32 vmask = 0u;
        float m_tile = -3.0e38f;
        #pragma unroll
        for (u32 k = 0u; k < 8u; k++) {{
          const i32 kp_k = s_kp[k];
          if (kp_k >= 0 && (q_pos - kp_k) < {window}) {{
            const u32 sb = k * 32u + d_grp;
            const f32x4 k0 = s_k[sb + 0u];
            const f32x4 k1 = s_k[sb + 8u];
            const f32x4 k2 = s_k[sb + 16u];
            const f32x4 k3 = s_k[sb + 24u];
            float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w;
            dot = __builtin_fmaf(q1.x, k1.x, __builtin_fmaf(q1.y, k1.y, __builtin_fmaf(q1.z, k1.z, __builtin_fmaf(q1.w, k1.w, dot))));
            dot = __builtin_fmaf(q2.x, k2.x, __builtin_fmaf(q2.y, k2.y, __builtin_fmaf(q2.z, k2.z, __builtin_fmaf(q2.w, k2.w, dot))));
            dot = __builtin_fmaf(q3.x, k3.x, __builtin_fmaf(q3.y, k3.y, __builtin_fmaf(q3.z, k3.z, __builtin_fmaf(q3.w, k3.w, dot))));
            const float s_val = sub8_sum(dot);
            sc[k] = s_val;
            m_tile = __builtin_fmaxf(m_tile, s_val);
            vmask |= (1u << k);
          }}
        }}
        if (vmask != 0u) {{
          const float m_new = __builtin_fmaxf(m_cur, m_tile);
          const float alpha = (m_cur <= -2.0e38f) ? 0.0f : fast_expf(m_cur - m_new);
          o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
          float l_tile = 0.0f;
          #pragma unroll
          for (u32 k = 0u; k < 8u; k++) {{
            if (vmask & (1u << k)) {{
              const float p = fast_expf(sc[k] - m_new);
              l_tile += p;
              const u32 sb = k * 32u + d_grp;
              const f32x4 v0 = s_v[sb + 0u];
              const f32x4 v1 = s_v[sb + 8u];
              const f32x4 v2 = s_v[sb + 16u];
              const f32x4 v3 = s_v[sb + 24u];
              o0.x = __builtin_fmaf(p, v0.x, o0.x); o0.y = __builtin_fmaf(p, v0.y, o0.y); o0.z = __builtin_fmaf(p, v0.z, o0.z); o0.w = __builtin_fmaf(p, v0.w, o0.w);
              o1.x = __builtin_fmaf(p, v1.x, o1.x); o1.y = __builtin_fmaf(p, v1.y, o1.y); o1.z = __builtin_fmaf(p, v1.z, o1.z); o1.w = __builtin_fmaf(p, v1.w, o1.w);
              o2.x = __builtin_fmaf(p, v2.x, o2.x); o2.y = __builtin_fmaf(p, v2.y, o2.y); o2.z = __builtin_fmaf(p, v2.z, o2.z); o2.w = __builtin_fmaf(p, v2.w, o2.w);
              o3.x = __builtin_fmaf(p, v3.x, o3.x); o3.y = __builtin_fmaf(p, v3.y, o3.y); o3.z = __builtin_fmaf(p, v3.z, o3.z); o3.w = __builtin_fmaf(p, v3.w, o3.w);
            }}
          }}
          l_cur = __builtin_fmaf(l_cur, alpha, l_tile);
          m_cur = m_new;
        }}
      }}
      BAR();
    }}
  }}

  const i32 b_lo = (s_lo > nctx) ? s_lo : nctx;
  if (b_lo < s_hi) {{
    for (i32 base_ki = b_lo; base_ki < s_hi; base_ki += 8) {{
      const i32 ki = base_ki + (i32)wave;
      i32 kp_val = -1;
      if (ki < s_hi) {{
        const u32 bi = (u32)(ki - nctx);
        const u64 kbase = ((u64)bi * {n_kv_local}u + kvh) * 128u + lane * 4u;
        s_k[wave * 32u + lane] = ld_f32x4(k_blk + kbase);
        s_v[wave * 32u + lane] = ld_f32x4(v_blk + kbase);
        kp_val = 1;
      }}
      if (lane == 0u) s_kp[wave] = kp_val;
      BAR();

      if (row < {block_rows}u) {{
        float sc[8];
        u32 vmask = 0u;
        float m_tile = -3.0e38f;
        #pragma unroll
        for (u32 k = 0u; k < 8u; k++) {{
          if (s_kp[k] >= 0) {{
            const u32 sb = k * 32u + d_grp;
            const f32x4 k0 = s_k[sb + 0u];
            const f32x4 k1 = s_k[sb + 8u];
            const f32x4 k2 = s_k[sb + 16u];
            const f32x4 k3 = s_k[sb + 24u];
            float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k0.z + q0.w * k0.w;
            dot = __builtin_fmaf(q1.x, k1.x, __builtin_fmaf(q1.y, k1.y, __builtin_fmaf(q1.z, k1.z, __builtin_fmaf(q1.w, k1.w, dot))));
            dot = __builtin_fmaf(q2.x, k2.x, __builtin_fmaf(q2.y, k2.y, __builtin_fmaf(q2.z, k2.z, __builtin_fmaf(q2.w, k2.w, dot))));
            dot = __builtin_fmaf(q3.x, k3.x, __builtin_fmaf(q3.y, k3.y, __builtin_fmaf(q3.z, k3.z, __builtin_fmaf(q3.w, k3.w, dot))));
            const float s_val = sub8_sum(dot);
            sc[k] = s_val;
            m_tile = __builtin_fmaxf(m_tile, s_val);
            vmask |= (1u << k);
          }}
        }}
        if (vmask != 0u) {{
          const float m_new = __builtin_fmaxf(m_cur, m_tile);
          const float alpha = (m_cur <= -2.0e38f) ? 0.0f : fast_expf(m_cur - m_new);
          o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
          float l_tile = 0.0f;
          #pragma unroll
          for (u32 k = 0u; k < 8u; k++) {{
            if (vmask & (1u << k)) {{
              const float p = fast_expf(sc[k] - m_new);
              l_tile += p;
              const u32 sb = k * 32u + d_grp;
              const f32x4 v0 = s_v[sb + 0u];
              const f32x4 v1 = s_v[sb + 8u];
              const f32x4 v2 = s_v[sb + 16u];
              const f32x4 v3 = s_v[sb + 24u];
              o0.x = __builtin_fmaf(p, v0.x, o0.x); o0.y = __builtin_fmaf(p, v0.y, o0.y); o0.z = __builtin_fmaf(p, v0.z, o0.z); o0.w = __builtin_fmaf(p, v0.w, o0.w);
              o1.x = __builtin_fmaf(p, v1.x, o1.x); o1.y = __builtin_fmaf(p, v1.y, o1.y); o1.z = __builtin_fmaf(p, v1.z, o1.z); o1.w = __builtin_fmaf(p, v1.w, o1.w);
              o2.x = __builtin_fmaf(p, v2.x, o2.x); o2.y = __builtin_fmaf(p, v2.y, o2.y); o2.z = __builtin_fmaf(p, v2.z, o2.z); o2.w = __builtin_fmaf(p, v2.w, o2.w);
              o3.x = __builtin_fmaf(p, v3.x, o3.x); o3.y = __builtin_fmaf(p, v3.y, o3.y); o3.z = __builtin_fmaf(p, v3.z, o3.z); o3.w = __builtin_fmaf(p, v3.w, o3.w);
            }}
          }}
          l_cur = __builtin_fmaf(l_cur, alpha, l_tile);
          m_cur = m_new;
        }}
      }}
      BAR();
    }}
  }}

  if (row < {block_rows}u) {{
    const u64 ml_idx = ((u64)row * {n_heads_local}u + qh) * {n_splits}u + sp;
    if (d_grp == 0u) {{
      part_m[ml_idx] = m_cur;
      part_l[ml_idx] = l_cur;
    }}
    if (l_cur > 0.0f) {{
      float* op = part_o + ml_idx * 128u + d_grp * 4u;
      st_f32x4(op + 0u, o0);
      st_f32x4(op + 32u, o1);
      st_f32x4(op + 64u, o2);
      st_f32x4(op + 96u, o3);
    }}
  }}
}}
"""


def dflash2_ring_attn_t8_merge_src(
    n_kv_local: int = 4,
    gqa: int = 4,
    head_dim: int = 128,
    block_rows: int = 8,
    n_splits: int = 32,
    kernel_name: str = "dflash2_ring_attn_t8_merge",
    *,
    quant_planar: bool = False,
) -> str:
    """RDNA3 gfx1100 0-LDS log-sum-exp Split-K merge kernel for `dflash2_ring_attn_t8`."""
    assert head_dim == 128 and n_splits >= 1
    n_heads_local = n_kv_local * gqa
    n_chunks = (n_splits + 31) // 32
    load_m_l = "\n".join(
        f"const u32 sp{c} = {c * 32}u + lane;\n"
        f"const float ms{c} = (sp{c} < {n_splits}u) ? part_m[head_idx * {n_splits}u + sp{c}] : -3.0e38f;\n"
        f"const float ls{c} = (sp{c} < {n_splits}u) ? part_l[head_idx * {n_splits}u + sp{c}] : 0.0f;"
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
        f"    const f32x4 po = ld_f32x4(part_o + (head_idx * {n_splits}u + {c * 32}u + k) * 128u + lane * 4u);\n"
        f"    acc.x = __builtin_fmaf(wk, po.x, acc.x);\n"
        f"    acc.y = __builtin_fmaf(wk, po.y, acc.y);\n"
        f"    acc.z = __builtin_fmaf(wk, po.z, acc.z);\n"
        f"    acc.w = __builtin_fmaf(wk, po.w, acc.w);\n"
        f"  }}\n"
        f"}}"
        for c in range(n_chunks)
    )
    q_params = ",\n    i8* __restrict__ aq,\n    float* __restrict__ ad" if quant_planar else ""
    q_lds = "  __attribute__((shared)) float sh[128];\n" if quant_planar else ""
    q_epilogue = """
  sh[lane * 4u + 0u] = acc.x;
  sh[lane * 4u + 1u] = acc.y;
  sh[lane * 4u + 2u] = acc.z;
  sh[lane * 4u + 3u] = acc.w;
  BAR();
  #pragma unroll
  for (u32 b = 0u; b < 4u; b++) {
    const float xv = sh[b * 32u + lane];
    const float amax = wave_max(__builtin_fabsf(xv));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float qf = fast_rintf(xv * inv);
    if (qf > 127.0f) qf = 127.0f;
    if (qf < -127.0f) qf = -127.0f;
    const u32 gblk = (u32)head_idx * 4u + b;
    aq[(u64)gblk * 32ull + lane] = (i8)(i32)qf;
    if (lane == 0u) ad[gblk] = d;
  }""" if quant_planar else ""
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 32)(
    float* __restrict__ out{q_params},
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l
) {{
{q_lds}  const u64 head_idx = (u64)wg_id();
  if (head_idx >= {block_rows * n_heads_local}ull) return;
  const u32 lane = lane_id();
  {load_m_l}
  const float gm = wave_max({m_max});
  {w_calc}
  const float gl = wave_sum({gl_sum});
  f32x4 acc = {{0.0f, 0.0f, 0.0f, 0.0f}};
  {acc_loops}
  const float inv_gl = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  acc *= inv_gl;
  st_f32x4(out + head_idx * 128ull + lane * 4u, acc);{q_epilogue}
}}
"""


def dflash2_bilinear_walk_src(
    n_drafts: int = 7,
    top_k: int = 16,
    rank: int = 256,
    kernel_name: str = "dflash2_bilinear_walk",
) -> str:
    """RDNA3 gfx1100 rank-256 left-to-right bilinear candidate selector walk (BF16 codebooks)."""
    assert rank == 256 and top_k == 16
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 256)(
    i32* __restrict__ out_tok,
    float* __restrict__ out_prob,
    const float* __restrict__ hp,
    const float* __restrict__ unary,
    const i32* __restrict__ toptok,
    const u16* __restrict__ pred_cb,
    const u16* __restrict__ succ_cb,
    const i32* __restrict__ anchor_tok
) {{
  __attribute__((shared)) float vp[256];
  __attribute__((shared)) float sc[16];
  __attribute__((shared)) i32 s_prev;

  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;

  if (th == 0u) s_prev = anchor_tok[0];
  BAR();

  for (u32 step = 0u; step < {n_drafts}u; step++) {{
    const i32 prev = s_prev;
    const u32 pv_pair = ld_u32((const u8*)(pred_cb + (u64)prev * 256u + (th & ~1u)));
    const float pred_v = bf16_to_f32((th & 1u) ? (pv_pair >> 16) : (pv_pair & 0xffffu));
    vp[th] = pred_v * hp[(u64)step * 256u + th];
    BAR();

    #pragma unroll
    for (u32 sub = 0u; sub < 2u; sub++) {{
      const u32 j = wave * 2u + sub;
      const i32 cand = toptok[step * 16u + j];
      const u32x4 sv = ld_u32x4((const u8*)(succ_cb + (u64)cand * 256u + lane * 8u));
      const u32 p0 = lane * 8u;
      float acc = __builtin_fmaf(bf16_to_f32(sv.x & 0xffffu), vp[p0 + 0u], 0.0f);
      acc = __builtin_fmaf(bf16_to_f32(sv.x >> 16), vp[p0 + 1u], acc);
      acc = __builtin_fmaf(bf16_to_f32(sv.y & 0xffffu), vp[p0 + 2u], acc);
      acc = __builtin_fmaf(bf16_to_f32(sv.y >> 16), vp[p0 + 3u], acc);
      acc = __builtin_fmaf(bf16_to_f32(sv.z & 0xffffu), vp[p0 + 4u], acc);
      acc = __builtin_fmaf(bf16_to_f32(sv.z >> 16), vp[p0 + 5u], acc);
      acc = __builtin_fmaf(bf16_to_f32(sv.w & 0xffffu), vp[p0 + 6u], acc);
      acc = __builtin_fmaf(bf16_to_f32(sv.w >> 16), vp[p0 + 7u], acc);
      acc = wave_sum(acc);
      if (lane == 0u) sc[j] = unary[step * 16u + j] + acc;
    }}
    BAR();

    if (th == 0u) {{
      u32 best_j = 0u;
      float bv = sc[0];
      #pragma unroll
      for (u32 j = 1u; j < 16u; j++) {{
        if (sc[j] > bv) {{ bv = sc[j]; best_j = j; }}
      }}
      float z = 0.0f;
      #pragma unroll
      for (u32 j = 0u; j < 16u; j++) z += fast_expf(sc[j] - bv);
      const i32 picked = toptok[step * 16u + best_j];
      out_tok[step] = picked;
      out_prob[step] = 1.0f / z;
      s_prev = picked;
    }}
    BAR();
  }}
}}
"""


def dflash2_q4_gemv_t8(
    w_qs: Any,
    w_d: Any,
    xq: Any,
    xd: Any,
    dims: Any,
    *,
    n_out: int,
    n_in: int = 2560,
    ncols: int = 8,
    max_cols: int = 8,
    row_offset: int = 0,
) -> Any:
    """Launch RDNA3 `dflash2_q4_gemv_t8` via TinyGrad `Tensor.custom_kernel` -> [ncols, n_out] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = w_qs.device, get_device_arch(w_qs.device)
    nb = n_in // 32
    if n_out >= 3072 and nb >= 16:
        rows_per_sub, sub_lanes, wg_size = 2, 16, 64
    elif n_out >= 1024:
        rows_per_sub, sub_lanes, wg_size = 2, 32, 128
    elif n_out >= 512:
        rows_per_sub, sub_lanes, wg_size = 1, 32, 128
    else:
        rows_per_sub, sub_lanes, wg_size = 1, (16 if nb >= 16 else 32), 64
    loop_cols = max(1, min(int(max_cols), int(ncols)))
    rows_per_wg = (wg_size // 32) * (32 // sub_lanes) * rows_per_sub
    ro_suf = f"_ro{row_offset}" if row_offset else ""
    kname = f"dflash2_q4_gemv_t8_k{n_in}_mc{max_cols}_c{loop_cols}_r{rows_per_sub}_s{sub_lanes}_w{wg_size}{ro_suf}"
    src = dflash2_q4_gemv_t8_src(
        n_in=n_in, max_cols=max_cols, kernel_name=kname,
        loop_cols=loop_cols, rows_per_sub=rows_per_sub, sub_lanes=sub_lanes, wg_size=wg_size,
        row_offset=row_offset,
    )
    y = Tensor.empty(ncols * n_out, dtype=dtypes.float32, device=dev)
    n_wg = (n_out + rows_per_wg - 1) // rows_per_wg
    est = Estimates(ops=ncols * n_out * n_in * 2, mem=n_out * (n_in // 2 + (n_in // 32) * 2))
    out = y.custom_kernel(
        w_qs.reshape(-1), w_d.reshape(-1), xq.reshape(-1), xd.reshape(-1), dims.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, wg_size, est, arch=arch),
    )[0]
    return out.reshape(ncols, n_out)


def dflash2_dyn_conv(
    x: Any,
    dyn: Any,
    base: Any,
    resid: Any,
    params: Any,
    *,
    hidden: int = 2560,
    group: int = 16,
    rows: int = 8,
) -> Any:
    """Launch RDNA3 `dflash2_dyn_conv` via TinyGrad `Tensor.custom_kernel` -> [rows, hidden] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = x.device, get_device_arch(x.device)
    kname = f"dflash2_dyn_conv_h{hidden}_g{group}_r{rows}"
    src = dflash2_dyn_conv_src(hidden=hidden, group=group, rows=rows, kernel_name=kname)
    out = Tensor.empty(rows * hidden, dtype=dtypes.float32, device=dev)
    n_wg = (rows * hidden + 127) // 128
    est = Estimates(ops=rows * hidden * 6, mem=rows * hidden * 12)
    return out.custom_kernel(
        x.reshape(-1), dyn.reshape(-1), base.reshape(-1), resid.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, 128, est, arch=arch),
    )[0].reshape(rows, hidden)


def dflash2_ring_attn_t8(
    q: Any,
    k_ring: Any,
    v_ring: Any,
    k_blk: Any,
    v_blk: Any,
    tags: Any,
    params: Any,
    *,
    n_kv_local: int = 4,
    gqa: int = 4,
    head_dim: int = 128,
    ring_slots: int = DFLASH2_RING_SLOTS,
    window: int = 2048,
    block_rows: int = 8,
    return_q8_planar: bool = False,
) -> Any:
    """Launch RDNA3 Split-K `dflash2_ring_attn_t8` + merge -> [block_rows, n_heads_local, head_dim] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = q.device, get_device_arch(q.device)
    n_heads_local = n_kv_local * gqa
    n_splits = max(8, min(32, (128 + n_kv_local - 1) // n_kv_local))
    row_groups = (block_rows + 7) // 8

    kname1 = f"dflash2_ring_attn_t8_kv{n_kv_local}_g{gqa}_w{window}_r{block_rows}_sp{n_splits}"
    src1 = dflash2_ring_attn_t8_src(
        n_kv_local=n_kv_local, gqa=gqa, head_dim=head_dim,
        ring_slots=ring_slots, window=window, block_rows=block_rows,
        kernel_name=kname1, n_splits=n_splits,
    )
    part_o = Tensor.empty(block_rows * n_heads_local * n_splits * head_dim, dtype=dtypes.float32, device=dev)
    part_m = Tensor.empty(block_rows * n_heads_local * n_splits, dtype=dtypes.float32, device=dev)
    part_l = Tensor.empty(block_rows * n_heads_local * n_splits, dtype=dtypes.float32, device=dev)
    est1 = Estimates(ops=block_rows * n_heads_local * window * head_dim * 4, mem=n_kv_local * window * head_dim * 8)
    p_outs = part_o.custom_kernel(
        part_m, part_l,
        q.reshape(-1), k_ring.reshape(-1), v_ring.reshape(-1),
        k_blk.reshape(-1), v_blk.reshape(-1), tags.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname1, src1, (n_kv_local, n_splits * row_groups), 256, est1, arch=arch),
    )

    q_suf = "_q8p" if return_q8_planar else ""
    kname2 = f"dflash2_ring_attn_t8_merge_kv{n_kv_local}_g{gqa}_r{block_rows}_sp{n_splits}{q_suf}"
    src2 = dflash2_ring_attn_t8_merge_src(
        n_kv_local=n_kv_local, gqa=gqa, head_dim=head_dim,
        block_rows=block_rows, n_splits=n_splits, kernel_name=kname2, quant_planar=return_q8_planar,
    )
    out = Tensor.empty(block_rows * n_heads_local * head_dim, dtype=dtypes.float32, device=dev)
    est2 = Estimates(ops=block_rows * n_heads_local * n_splits * head_dim * 2, mem=block_rows * n_heads_local * n_splits * head_dim * 4)
    if return_q8_planar:
        dim_l = n_heads_local * head_dim
        nb_l = dim_l // 32
        aq = Tensor.empty(block_rows * dim_l, dtype=dtypes.int8, device=dev)
        ad = Tensor.empty(block_rows * nb_l, dtype=dtypes.float32, device=dev)
        m_outs = out.custom_kernel(
            aq, ad, p_outs[0], p_outs[1], p_outs[2],
            fxn=make_program_fxn(kname2, src2, block_rows * n_heads_local, 32, est2, arch=arch),
        )
        return m_outs[0].reshape(block_rows, n_heads_local, head_dim), m_outs[1].reshape(block_rows, dim_l), m_outs[2].reshape(block_rows, nb_l)
    return out.custom_kernel(
        p_outs[0], p_outs[1], p_outs[2],
        fxn=make_program_fxn(kname2, src2, block_rows * n_heads_local, 32, est2, arch=arch),
    )[0].reshape(block_rows, n_heads_local, head_dim)


def dflash2_bilinear_walk(
    hp: Any,
    unary: Any,
    toptok: Any,
    pred_cb: Any,
    succ_cb: Any,
    anchor_tok: Any,
    *,
    n_drafts: int = 7,
    top_k: int = 16,
    rank: int = 256,
) -> Tuple[Any, Any]:
    """Launch RDNA3 `dflash2_bilinear_walk` via TinyGrad `Tensor.custom_kernel` -> (out_tok [n_drafts], out_prob [n_drafts])."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = hp.device, get_device_arch(hp.device)
    kname = f"dflash2_bilinear_walk_d{n_drafts}_k{top_k}_r{rank}"
    src = dflash2_bilinear_walk_src(n_drafts=n_drafts, top_k=top_k, rank=rank, kernel_name=kname)
    out_tok = Tensor.empty(n_drafts, dtype=dtypes.int32, device=dev)
    out_prob = Tensor.empty(n_drafts, dtype=dtypes.float32, device=dev)
    est = Estimates(ops=n_drafts * top_k * rank * 2, mem=n_drafts * (1 + top_k) * rank * 2)
    outs = out_tok.custom_kernel(
        out_prob, hp.reshape(-1), unary.reshape(-1), toptok.reshape(-1),
        pred_cb.reshape(-1), succ_cb.reshape(-1), anchor_tok.reshape(-1),
        fxn=make_program_fxn(kname, src, 1, 256, est, arch=arch),
    )
    return outs[0], outs[1]


def compile_all_dflash2_kernels(
    *,
    arch: str = DEFAULT_ARCH,
    clang_path: Optional[str] = None,
    verify_tinygrad_llvm: bool = True,
) -> Dict[str, KernelInspection]:
    """Offline-compile all 4 custom DFlash2 gfx1100 kernels (plus Split-K merge) and return ISA/ELF inspections."""
    sources = {
        "dflash2_q4_gemv_t8": dflash2_q4_gemv_t8_src(),
        "dflash2_dyn_conv": dflash2_dyn_conv_src(),
        "dflash2_ring_attn_t8": dflash2_ring_attn_t8_src(),
        "dflash2_bilinear_walk": dflash2_bilinear_walk_src(),
    }
    res = {
        name: compile_and_inspect_gfx1100(
            src, name, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm
        )
        for name, src in sources.items()
    }
    extra_checks = {
        "dflash2_ring_attn_t8_merge": dflash2_ring_attn_t8_merge_src(),
        "dflash2_ring_attn_t8_merge_q8p": dflash2_ring_attn_t8_merge_src(kernel_name="dflash2_ring_attn_t8_merge_q8p", quant_planar=True),
        "dflash2_q4_gemv_t8_sl16": dflash2_q4_gemv_t8_src(rows_per_sub=2, sub_lanes=16, wg_size=64, loop_cols=8, kernel_name="dflash2_q4_gemv_t8_sl16"),
        "dflash2_q4_gemv_t8_r1": dflash2_q4_gemv_t8_src(rows_per_sub=1, sub_lanes=32, wg_size=128, loop_cols=8, kernel_name="dflash2_q4_gemv_t8_r1"),
        "dflash2_q4_gemv_t8_ro2048": dflash2_q4_gemv_t8_src(rows_per_sub=2, sub_lanes=32, wg_size=128, loop_cols=8, row_offset=2048, kernel_name="dflash2_q4_gemv_t8_ro2048"),
    }
    for ename, esrc in extra_checks.items():
        eins = compile_and_inspect_gfx1100(
            esrc, ename, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm
        )
        if eins.scratch_bytes != 0 or eins.uses_flat_scratch or not eins.rodata_kd_at_zero or (verify_tinygrad_llvm and not eins.tinygrad_llvm_ok):
            raise RuntimeError(f"Offline audit failed for {ename}: {eins}")
    return res


__all__ = [
    "DF2P_MAGIC",
    "DF2P_VERSION",
    "DFLASH2_RING_SLOTS",
    "bf16_to_f32",
    "f32_to_bf16",
    "quant_q4_0",
    "dequant_q4_0",
    "quant_q8_0",
    "dequant_q8_0",
    "tile_q4_0_planar",
    "quant_act_q8_planar",
    "load_draft_vocab",
    "DF2PTensorInfo",
    "DF2PConfig",
    "DF2PPackHeader",
    "parse_dflash2_pack",
    "read_df2p_tensor",
    "write_dflash2_pack",
    "TensorShardSpec",
    "DFlash2ShardedWeights",
    "DFlash2LayerWeights",
    "DFlash2ModelWeights",
    "DFlash2Engine",
    "DFlash2Drafter",
    "dflash2_q4_gemv_t8_src",
    "dflash2_dyn_conv_src",
    "dflash2_ring_attn_t8_src",
    "dflash2_ring_attn_t8_merge_src",
    "dflash2_bilinear_walk_src",
    "compile_all_dflash2_kernels",
]

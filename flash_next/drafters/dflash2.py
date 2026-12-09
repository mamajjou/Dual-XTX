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
) -> str:
    """RDNA3 gfx1100 Q4_0 T<=8 GEMV/GEMM kernel using Wave32 v_dot4_i32_iu8 (sudot4).

    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `dims[0] = n_out`, `dims[1] = ncols`.
    """
    assert n_in % 32 == 0 and max_cols <= 8
    nb = n_in // 32
    return RDNA3_PRELUDE + rf"""
// Planar Q4_0 weights: qs[n_out, {n_in // 2}] u8 (16 B/block: low nibbles = 0..15, high = 16..31),
//                      wd[n_out, {nb}] f16 scales.
// Planar int8 activations: xq[ncols, {n_in}] i8, xd[ncols, {nb}] f32 scales.
// One Wave32 per output row, 4 waves (128 threads) per workgroup.
KERNEL({kernel_name}, 128)(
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
  const u32 row = wg_id() * 4u + wave;
  if ((i32)row >= n_out) return;

  const u8* wrow_q = w_qs + (u64)row * {n_in // 2}u;
  const u16* wrow_d = w_d + (u64)row * {nb}u;

  float acc[{max_cols}];
  #pragma unroll
  for (int c = 0; c < {max_cols}; c++) acc[c] = 0.0f;

  for (u32 blk = lane; blk < {nb}u; blk += 32u) {{
    const float dw = f16_to_f32(ld_u16((const u8*)(wrow_d + blk)));
    const u32x4 qraw = ld_u32x4(wrow_q + (u64)blk * 16u);
    const u32 lo0 = qraw.x & 0x0F0F0F0Fu, hi0 = (qraw.x >> 4) & 0x0F0F0F0Fu;
    const u32 lo1 = qraw.y & 0x0F0F0F0Fu, hi1 = (qraw.y >> 4) & 0x0F0F0F0Fu;
    const u32 lo2 = qraw.z & 0x0F0F0F0Fu, hi2 = (qraw.z >> 4) & 0x0F0F0F0Fu;
    const u32 lo3 = qraw.w & 0x0F0F0F0Fu, hi3 = (qraw.w >> 4) & 0x0F0F0F0Fu;

    for (i32 c = 0; c < ncols && c < {max_cols}; c++) {{
      const u8* xp = (const u8*)(xq + (u64)c * {n_in}u + (u64)blk * 32u);
      const u32x4 xlo = ld_u32x4(xp);
      const u32x4 xhi = ld_u32x4(xp + 16u);
      const float dx = xd[(u64)c * {nb}u + blk];

      i32 xsum = dot4_ss(0x01010101u, xlo.x, 0);
      xsum = dot4_ss(0x01010101u, xlo.y, xsum);
      xsum = dot4_ss(0x01010101u, xlo.z, xsum);
      xsum = dot4_ss(0x01010101u, xlo.w, xsum);
      xsum = dot4_ss(0x01010101u, xhi.x, xsum);
      xsum = dot4_ss(0x01010101u, xhi.y, xsum);
      xsum = dot4_ss(0x01010101u, xhi.z, xsum);
      xsum = dot4_ss(0x01010101u, xhi.w, xsum);

      i32 isum = dot4_us(lo0, xlo.x, 0);
      isum = dot4_us(lo1, xlo.y, isum);
      isum = dot4_us(lo2, xlo.z, isum);
      isum = dot4_us(lo3, xlo.w, isum);
      isum = dot4_us(hi0, xhi.x, isum);
      isum = dot4_us(hi1, xhi.y, isum);
      isum = dot4_us(hi2, xhi.z, isum);
      isum = dot4_us(hi3, xhi.w, isum);

      acc[c] = __builtin_fmaf(dw * dx, (float)(isum - 8 * xsum), acc[c]);
    }}
  }}

  for (i32 c = 0; c < ncols && c < {max_cols}; c++) {{
    const float sum = wave_sum(acc[c]);
    if (lane == 0u) y[(u64)c * (u64)n_out + row] = sum;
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
KERNEL({kernel_name}, 256)(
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
  const u32 idx = wg_id() * 256u + tid();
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
) -> str:
    """RDNA3 gfx1100 online-softmax GQA attention over tagged 2064-slot ring + 8 block keys.

    Pointer-only ABI for TinyGrad Tensor.custom_kernel: `params[0] = anchor_pos`, `params[1] = epoch`.
    """
    assert head_dim == 128 and gqa == 4
    n_heads_local = n_kv_local * gqa
    scale = 1.0 / math.sqrt(head_dim)
    return RDNA3_PRELUDE + rf"""
KERNEL({kernel_name}, 128)(
    float* __restrict__ out,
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
  const u32 row = wg_id_y();
  if (kvh >= {n_kv_local}u || row >= {block_rows}u) return;

  const u32 th = tid();
  const u32 wave = th >> 5;
  const u32 lane = th & 31u;

  __attribute__((shared)) float s_k[128];
  __attribute__((shared)) float s_v[128];

  const u32 qh = kvh * {gqa}u + wave;
  const float* qp = q + ((u64)row * {n_heads_local}u + qh) * 128u + lane * 4u;
  const float q0 = qp[0] * {scale:.9f}f;
  const float q1 = qp[1] * {scale:.9f}f;
  const float q2 = qp[2] * {scale:.9f}f;
  const float q3 = qp[3] * {scale:.9f}f;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  float m_cur = -3.0e38f;
  float l_cur = 0.0f;

  const i32 q_pos = anchor_pos + (i32)row;
  i32 lo = anchor_pos - ({window} - 1);
  if (lo < 0) lo = 0;
  const i32 nctx = anchor_pos - lo;
  const i32 nkeys = nctx + {block_rows};
  const i64 ep_hi = ((i64)epoch) << 32;

  for (i32 ki = 0; ki < nkeys; ki++) {{
    i32 valid = 1;
    if (ki < nctx) {{
      const i32 kp = lo + ki;
      const u32 slot = (u32)(kp % {ring_slots});
      const i64 expected = ep_hi | (i64)kp;
      valid = ((q_pos - kp) < {window}) && (tags[slot] == expected);
      if (valid) {{
        const u64 base = ((u64)kvh * {ring_slots}u + slot) * 128u;
        s_k[th] = k_ring[base + th];
        s_v[th] = v_ring[base + th];
      }}
    }} else {{
      const u32 bi = (u32)(ki - nctx);
      const u64 base = ((u64)bi * {n_kv_local}u + kvh) * 128u;
      s_k[th] = k_blk[base + th];
      s_v[th] = v_blk[base + th];
    }}
    BAR();

    if (valid) {{
      const u32 d0 = lane * 4u;
      float dot = q0 * s_k[d0] + q1 * s_k[d0 + 1u] + q2 * s_k[d0 + 2u] + q3 * s_k[d0 + 3u];
      const float score = wave_sum(dot);
      const float m_new = __builtin_fmaxf(m_cur, score);
      const float alpha = (m_cur <= -2.0e38f) ? 0.0f : fast_expf(m_cur - m_new);
      const float p = fast_expf(score - m_new);
      l_cur = l_cur * alpha + p;
      m_cur = m_new;
      o0 = __builtin_fmaf(p, s_v[d0], o0 * alpha);
      o1 = __builtin_fmaf(p, s_v[d0 + 1u], o1 * alpha);
      o2 = __builtin_fmaf(p, s_v[d0 + 2u], o2 * alpha);
      o3 = __builtin_fmaf(p, s_v[d0 + 3u], o3 * alpha);
    }}
    BAR();
  }}

  const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
  float* op = out + ((u64)row * {n_heads_local}u + qh) * 128u + lane * 4u;
  op[0] = o0 * inv_l;
  op[1] = o1 * inv_l;
  op[2] = o2 * inv_l;
  op[3] = o3 * inv_l;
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
    const float pred_v = bf16_to_f32(ld_u16((const u8*)(pred_cb + (u64)prev * 256u + th)));
    vp[th] = pred_v * hp[(u64)step * 256u + th];
    BAR();

    #pragma unroll
    for (u32 sub = 0u; sub < 2u; sub++) {{
      const u32 j = wave * 2u + sub;
      const i32 cand = toptok[step * 16u + j];
      const u16* srow = succ_cb + (u64)cand * 256u + lane * 8u;
      float acc = 0.0f;
      #pragma unroll
      for (u32 e = 0u; e < 8u; e++) {{
        acc = __builtin_fmaf(bf16_to_f32(ld_u16((const u8*)(srow + e))), vp[lane * 8u + e], acc);
      }}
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
) -> Any:
    """Launch RDNA3 `dflash2_q4_gemv_t8` via TinyGrad `Tensor.custom_kernel` -> [ncols, n_out] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = w_qs.device, get_device_arch(w_qs.device)
    kname = f"dflash2_q4_gemv_t8_k{n_in}_mc{max_cols}"
    src = dflash2_q4_gemv_t8_src(n_in=n_in, max_cols=max_cols, kernel_name=kname)
    y = Tensor.empty(ncols * n_out, dtype=dtypes.float32, device=dev)
    n_wg = (n_out + 3) // 4
    est = Estimates(ops=ncols * n_out * n_in * 2, mem=n_out * (n_in // 2 + (n_in // 32) * 2))
    out = y.custom_kernel(
        w_qs.reshape(-1), w_d.reshape(-1), xq.reshape(-1), xd.reshape(-1), dims.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, 128, est, arch=arch),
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
    n_wg = (rows * hidden + 255) // 256
    est = Estimates(ops=rows * hidden * 6, mem=rows * hidden * 12)
    return out.custom_kernel(
        x.reshape(-1), dyn.reshape(-1), base.reshape(-1), resid.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, n_wg, 256, est, arch=arch),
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
) -> Any:
    """Launch RDNA3 `dflash2_ring_attn_t8` via TinyGrad `Tensor.custom_kernel` -> [block_rows, n_heads_local, head_dim] f32."""
    from tinygrad import Tensor, dtypes
    from tinygrad.renderer import Estimates
    dev, arch = q.device, get_device_arch(q.device)
    n_heads_local = n_kv_local * gqa
    kname = f"dflash2_ring_attn_t8_kv{n_kv_local}_g{gqa}_w{window}_r{block_rows}"
    src = dflash2_ring_attn_t8_src(
        n_kv_local=n_kv_local, gqa=gqa, head_dim=head_dim,
        ring_slots=ring_slots, window=window, block_rows=block_rows, kernel_name=kname,
    )
    out = Tensor.empty(block_rows * n_heads_local * head_dim, dtype=dtypes.float32, device=dev)
    est = Estimates(ops=block_rows * n_heads_local * window * head_dim * 4, mem=n_kv_local * window * head_dim * 8)
    return out.custom_kernel(
        q.reshape(-1), k_ring.reshape(-1), v_ring.reshape(-1),
        k_blk.reshape(-1), v_blk.reshape(-1), tags.reshape(-1), params.reshape(-1),
        fxn=make_program_fxn(kname, src, (n_kv_local, block_rows), 128, est, arch=arch),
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
    """Offline-compile all 4 custom DFlash2 gfx1100 kernels and return ISA/ELF inspections."""
    sources = {
        "dflash2_q4_gemv_t8": dflash2_q4_gemv_t8_src(),
        "dflash2_dyn_conv": dflash2_dyn_conv_src(),
        "dflash2_ring_attn_t8": dflash2_ring_attn_t8_src(),
        "dflash2_bilinear_walk": dflash2_bilinear_walk_src(),
    }
    return {
        name: compile_and_inspect_gfx1100(
            src, name, arch=arch, clang=clang_path, verify_tinygrad_llvm=verify_tinygrad_llvm
        )
        for name, src in sources.items()
    }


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
    "dflash2_bilinear_walk_src",
    "compile_all_dflash2_kernels",
]

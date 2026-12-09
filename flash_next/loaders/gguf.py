"""GGUF v2/v3 parser, Gyro-M v2 pack parsers, exact TP+EP sharding plans, and double-buffered DMA uploader.

Supports:
- Complete GGUF v2/v3 header & metadata parsing (all standard + Strata/APR GGML block types 0..42, 143..149).
- `native_experts.txt` (v5) and `hadamard.txt` (v1) parsers.
- Exact TP=1 and TP=2/EP=2 sharding plans (`ShardingSpec.for_rank`) for Qwen3.8-Flash-Next Gyro-M v2:
  * GDN modulo-paired head sharding (K[0..7] + V[h%16<8] on rank 0; K[8..15] + V[h%16>=8] on rank 1)
  * QSA head sharding with per-head interleaved [Q_h, gate_h] layout verified against Strata layer.cpp:1267
  * EP=2 routed experts from `experts.bin` (0..255 on rank 0, 256..511 on rank 1)
  * Shared expert (`n_ff=320`/card), HC (`hc_lr=160`/card), vocab-sharded LM head (124,160 rows/card),
    BF16 router (F32 -> BF16 conversion on load)
- Unified in-place Q8_0 GPU packing helper ([quants_i8 | scales_f16] preserving exact byte size & 32B alignment).
- Double-buffered multi-threaded `mmap -> pinned-host -> SDMA` GPU uploader + CPU slice loader.
- Exact per-card VRAM and host RAM byte accounting estimator.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import pathlib
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import prod
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from flash_next.config import EngineConfig, KVPoolConfig, ModelConfig, ShardingSpec

# ---------------------------------------------------------------------------
# GGML Quantization Types & Block Geometry (verified vs Strata gguf_reader.hpp)
# ---------------------------------------------------------------------------
GGML_F32     = 0
GGML_F16     = 1
GGML_Q4_0    = 2
GGML_Q4_1    = 3
GGML_Q5_0    = 6
GGML_Q5_1    = 7
GGML_Q8_0    = 8
GGML_Q8_1    = 9
GGML_Q2_K    = 10
GGML_Q3_K    = 11
GGML_Q4_K    = 12
GGML_Q5_K    = 13
GGML_Q6_K    = 14
GGML_Q8_K    = 15
GGML_IQ2_XXS = 16
GGML_IQ2_XS  = 17
GGML_IQ3_XXS = 18
GGML_IQ1_S   = 19
GGML_IQ4_NL  = 20
GGML_IQ3_S   = 21
GGML_IQ2_S   = 22
GGML_IQ4_XS  = 23
GGML_I8      = 24
GGML_I16     = 25
GGML_I32     = 26
GGML_I64     = 27
GGML_F64     = 28
GGML_IQ1_M   = 29
GGML_BF16    = 30
GGML_TQ1_0   = 34
GGML_TQ2_0   = 35
GGML_MXFP4   = 39
GGML_NVFP4   = 40
GGML_Q1_0    = 41
GGML_Q2_0    = 42
GGML_PTQ1_0  = 143
GGML_TQ2_T   = 144
GGML_TQK6    = 145
GGML_TQK7    = 146
GGML_TQP5    = 147
GGML_TQP6    = 148
GGML_TQP7    = 149

# (elements_per_block, bytes_per_block)
GGML_BLOCK_INFO: Dict[int, Tuple[int, int]] = {
    GGML_F32:     (1, 4),
    GGML_F16:     (1, 2),
    GGML_Q4_0:    (32, 18),
    GGML_Q4_1:    (32, 20),
    GGML_Q5_0:    (32, 22),
    GGML_Q5_1:    (32, 24),
    GGML_Q8_0:    (32, 34),
    GGML_Q8_1:    (32, 36),
    GGML_Q2_K:    (256, 84),
    GGML_Q3_K:    (256, 110),
    GGML_Q4_K:    (256, 144),
    GGML_Q5_K:    (256, 176),
    GGML_Q6_K:    (256, 210),
    GGML_Q8_K:    (256, 292),
    GGML_IQ2_XXS: (256, 66),
    GGML_IQ2_XS:  (256, 74),
    GGML_IQ3_XXS: (256, 98),
    GGML_IQ1_S:   (256, 50),
    GGML_IQ4_NL:  (32, 18),
    GGML_IQ3_S:   (256, 110),
    GGML_IQ2_S:   (256, 82),
    GGML_IQ4_XS:  (256, 136),
    GGML_I8:      (1, 1),
    GGML_I16:     (1, 2),
    GGML_I32:     (1, 4),
    GGML_I64:     (1, 8),
    GGML_F64:     (1, 8),
    GGML_IQ1_M:   (256, 56),
    GGML_BF16:    (1, 2),
    GGML_TQ1_0:   (256, 54),
    GGML_TQ2_0:   (256, 66),
    GGML_MXFP4:   (32, 17),
    GGML_NVFP4:   (64, 36),
    GGML_Q1_0:    (128, 18),
    GGML_Q2_0:    (64, 18),
    GGML_PTQ1_0:  (128, 28),
    GGML_TQ2_T:   (128, 34),
    GGML_TQK6:    (128, 26),
    GGML_TQK7:    (128, 30),
    GGML_TQP5:    (128, 42),
    GGML_TQP6:    (128, 50),
    GGML_TQP7:    (128, 58),
}

GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
    41: "Q1_0", 42: "Q2_0", 143: "PTQ1_0", 144: "TQ2_T", 145: "TQK6",
    146: "TQK7", 147: "TQP5", 148: "TQP6", 149: "TQP7",
}

ROLE_GATE = 1
ROLE_UP = 2
ROLE_DOWN = 4


# ---------------------------------------------------------------------------
# GGUF v2/v3 Header Parser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorInfo:
    """Metadata for a single tensor in a GGUF file."""
    name: str
    shape: Tuple[int, ...]      # row-major shape: tuple(reversed(gguf_dims))
    gguf_dims: Tuple[int, ...]  # column-major ne0, ne1, ... as stored in GGUF
    ggml_type: int
    offset: int                 # absolute byte offset from file start
    nbytes: int                 # total payload bytes (-1 if unknown ggml_type)

    @property
    def type_name(self) -> str:
        return GGML_TYPE_NAMES.get(self.ggml_type, f"UNKNOWN({self.ggml_type})")

    @property
    def row_bytes(self) -> int:
        if len(self.shape) == 0:
            return self.nbytes
        blk, bsz = GGML_BLOCK_INFO[self.ggml_type]
        cols = self.shape[-1]
        if cols % blk != 0:
            raise ValueError(f"{self.name}: last dim {cols} not divisible by block {blk}")
        return (cols // blk) * bsz


@dataclass
class GGUFHeader:
    """Parsed GGUF header (KV metadata + tensor directory)."""
    path: pathlib.Path
    version: int
    alignment: int
    data_start: int
    kv: Dict[str, Any]
    tensors: Dict[str, TensorInfo]


_SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("B", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_str(f) -> None:
    n = struct.unpack("<Q", f.read(8))[0]
    f.seek(n, os.SEEK_CUR)


def _read_kv_val(f, typ: int, skip_large_arrays: bool = False, large_threshold: int = 4096) -> Any:
    if typ == 8:
        return _read_str(f)
    if typ in _SCALAR_FMT:
        fmt, sz = _SCALAR_FMT[typ]
        v = struct.unpack(f"<{fmt}", f.read(sz))[0]
        return bool(v) if typ == 7 else v
    if typ == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in _SCALAR_FMT:
            fmt, sz = _SCALAR_FMT[et]
            if skip_large_arrays and cnt > large_threshold:
                f.seek(cnt * sz, os.SEEK_CUR)
                return {"_skipped_array": True, "elem_type": et, "length": cnt}
            raw = f.read(cnt * sz)
            vals = list(struct.unpack(f"<{cnt}{fmt}", raw))
            return [bool(v) for v in vals] if et == 7 else vals
        if et == 8:
            if skip_large_arrays and cnt > large_threshold:
                for _ in range(cnt):
                    _skip_str(f)
                return {"_skipped_array": True, "elem_type": et, "length": cnt}
            return [_read_str(f) for _ in range(cnt)]
        return [_read_kv_val(f, et, skip_large_arrays, large_threshold) for _ in range(cnt)]
    raise ValueError(f"Unsupported GGUF KV value type: {typ}")


def parse_gguf_header(
    path: Union[str, pathlib.Path],
    skip_large_arrays: bool = False,
) -> GGUFHeader:
    """Parse a GGUF v2/v3 file header without loading any tensor payloads."""
    p = pathlib.Path(path)
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{p}: bad GGUF magic {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"{p}: unsupported GGUF version {ver}")

        kv: Dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = _read_kv_val(f, t, skip_large_arrays=skip_large_arrays)

        raw_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            raw_infos.append((name, dims, ttype, rel_off))

        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align

    tensors: Dict[str, TensorInfo] = {}
    for name, dims, ttype, rel_off in raw_infos:
        shape = tuple(reversed(dims))
        numel = prod(shape) if shape else 1
        if ttype in GGML_BLOCK_INFO:
            blk, bsz = GGML_BLOCK_INFO[ttype]
            if numel % blk != 0:
                raise ValueError(f"{p}: tensor {name} numel={numel} not divisible by block={blk}")
            nbytes = (numel // blk) * bsz
        else:
            nbytes = -1
        tensors[name] = TensorInfo(
            name=name,
            shape=shape,
            gguf_dims=dims,
            ggml_type=ttype,
            offset=data_start + rel_off,
            nbytes=nbytes,
        )

    return GGUFHeader(
        path=p,
        version=ver,
        alignment=align,
        data_start=data_start,
        kv=kv,
        tensors=tensors,
    )


# ---------------------------------------------------------------------------
# `native_experts.txt` & `hadamard.txt` Parsers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExpertLayerSpec:
    """One layer's layout in `experts.bin` and original GGUF offsets from `native_experts.txt`."""
    layer: int
    gu_type: int
    d_type: int
    experts_bin_offset: int
    blob_bytes: int
    gate_gguf_offset: int
    up_gguf_offset: int
    down_gguf_offset: int
    shard: Optional[str] = None

    @property
    def part_bytes(self) -> int:
        assert self.blob_bytes % 3 == 0
        return self.blob_bytes // 3

    def expert_offset(self, expert_id: int) -> int:
        """Byte offset of expert `expert_id` inside `experts.bin` (layout: [gate | up | down])."""
        return self.experts_bin_offset + expert_id * self.blob_bytes


@dataclass(frozen=True)
class NativeExpertsIndex:
    """Parsed `native_experts.txt` index."""
    version: int
    n_expert: int
    total_bytes: int
    layers: Dict[int, ExpertLayerSpec]


def parse_native_experts(path: Union[str, pathlib.Path]) -> NativeExpertsIndex:
    """Parse Strata `native_experts.txt` (v5 format)."""
    p = pathlib.Path(path)
    version = 0
    n_expert = 512
    total_bytes = 0
    layers: Dict[int, ExpertLayerSpec] = {}

    with open(p, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                m_ver = re.search(r"native experts v(\d+)", line)
                if m_ver:
                    version = int(m_ver.group(1))
                m_ne = re.search(r"n_expert\s+(\d+)", line)
                if m_ne:
                    n_expert = int(m_ne.group(1))
                m_tot = re.search(r"total\s+(\d+)", line)
                if m_tot:
                    total_bytes = int(m_tot.group(1))
                continue

            parts = line.split()
            if len(parts) < 8:
                raise ValueError(f"{p}: malformed native_experts line: {line!r}")
            layer = int(parts[0])
            spec = ExpertLayerSpec(
                layer=layer,
                gu_type=int(parts[1]),
                d_type=int(parts[2]),
                experts_bin_offset=int(parts[3]),
                blob_bytes=int(parts[4]),
                gate_gguf_offset=int(parts[5]),
                up_gguf_offset=int(parts[6]),
                down_gguf_offset=int(parts[7]),
                shard=parts[8] if len(parts) > 8 else None,
            )
            if layer in layers:
                raise ValueError(f"{p}: duplicate layer {layer}")
            layers[layer] = spec

    if not layers:
        raise ValueError(f"{p}: no expert layer entries found")
    return NativeExpertsIndex(
        version=version,
        n_expert=n_expert,
        total_bytes=total_bytes,
        layers=layers,
    )


@dataclass
class HadamardSpec:
    """Parsed `hadamard.txt` spec matching Strata `src/kernels/cpu/hadamard.cpp`."""
    version: int
    block: int
    signs: Dict[int, np.ndarray]          # width -> float32 array of +1.0 / -1.0
    layer_roles: np.ndarray               # [n_layers] uint8 bitmask (bit0=gate, bit1=up, bit2=down)

    @property
    def signs_640(self) -> np.ndarray:
        return self.signs[640]

    @property
    def signs_2560(self) -> np.ndarray:
        return self.signs[2560]

    def uses_hadamard(self, layer: int, role: int) -> bool:
        """Check if `layer` has Hadamard folding for `role` (ROLE_GATE, ROLE_UP, or ROLE_DOWN)."""
        if layer < 0 or layer >= len(self.layer_roles):
            return False
        return bool(int(self.layer_roles[layer]) & role)


def parse_hadamard(path: Union[str, pathlib.Path], n_layers: int = 48) -> HadamardSpec:
    """Parse Strata `hadamard.txt` (v1 format) verbatim per `hadamard.cpp`."""
    p = pathlib.Path(path)
    version = 0
    block = 0
    signs: Dict[int, np.ndarray] = {}
    roles = np.zeros(n_layers, dtype=np.uint8)
    seen = np.zeros(n_layers, dtype=bool)

    with open(p, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                prefix = "# strata hadamard v"
                if line.startswith(prefix):
                    m = re.match(r"(\d+)", line[len(prefix):])
                    if not m or int(m.group(1)) != 1:
                        raise ValueError(f"{p}: unsupported hadamard.txt version: {line!r}")
                    version = int(m.group(1))
                continue

            parts = line.split()
            key = parts[0]
            if key == "block":
                if len(parts) != 2 or block != 0:
                    raise ValueError(f"{p}: bad or repeated block line: {line!r}")
                b = int(parts[1])
                if b < 2 or b > 4096 or (b & (b - 1)) != 0:
                    raise ValueError(f"{p}: block size must be power of two in [2, 4096], got {b}")
                block = b
            elif key == "signs":
                if len(parts) < 3:
                    raise ValueError(f"{p}: malformed signs line")
                w = int(parts[1])
                if w <= 0 or w in signs:
                    raise ValueError(f"{p}: bad or repeated signs width {w}")
                vals = [int(x) for x in parts[2:]]
                if len(vals) != w:
                    raise ValueError(f"{p}: signs width {w} != count {len(vals)}")
                if any(v not in (-1, 1) for v in vals):
                    raise ValueError(f"{p}: sign values must be +1 or -1")
                signs[w] = np.asarray(vals, dtype=np.float32)
            elif key == "layer":
                if len(parts) != 5:
                    raise ValueError(f"{p}: bad layer line: {line!r}")
                l, g, u, d = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                if l < 0 or l >= n_layers or ((g | u | d) & ~1) or seen[l]:
                    raise ValueError(f"{p}: bad or repeated layer line: {line!r}")
                if g != u:
                    raise ValueError(f"{p}: layer {l} folds only one of gate/up")
                seen[l] = True
                roles[l] = np.uint8(g | (u << 1) | (d << 2))
            else:
                raise ValueError(f"{p}: unknown line: {line!r}")

    if version != 1 or block == 0:
        raise ValueError(f"{p}: missing version header or block line")
    for w in signs:
        if w % block != 0:
            raise ValueError(f"{p}: sign width {w} not divisible by block {block}")
    return HadamardSpec(version=version, block=block, signs=signs, layer_roles=roles)


# ---------------------------------------------------------------------------
# Exact BF16 & Q8_0 Packing Utilities
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even F32 -> BF16 (stored as uint16), matching Strata `bf16_from_f32`."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = ((u32 >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    rounded = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def bf16_u16_to_f32(x: np.ndarray) -> np.ndarray:
    """BF16 uint16 -> F32."""
    u32 = x.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


@dataclass
class PackedQ8_0:
    """Unified GPU Q8_0 layout preserving exact byte count:
    `[quants_i8 (N * K bytes, 32B-aligned) | scales_f16 (N * (K/32) * 2 bytes)]`.

    Splitting scales out of the 34-byte interleaved blocks eliminates unaligned loads
    for RDNA3 `v_dot4_i32_i8` / `uint4` vectorized loads while keeping a single
    contiguous GPU buffer of identical size (`nbytes == raw.nbytes`).
    """
    data: np.ndarray            # 1D uint8 buffer of total length nbytes
    shape: Tuple[int, ...]      # logical weight shape (..., K)
    quants_bytes: int           # prod(shape)
    scales_offset: int          # == quants_bytes
    scales_bytes: int           # (prod(shape) // 32) * 2

    @property
    def quants(self) -> np.ndarray:
        return self.data[:self.quants_bytes].view(np.int8).reshape(self.shape)

    @property
    def scales(self) -> np.ndarray:
        s_shape = self.shape[:-1] + (self.shape[-1] // 32,)
        return self.data[self.scales_offset:self.scales_offset + self.scales_bytes].view(np.float16).reshape(s_shape)


def pack_q8_0_gpu_layout(raw_q8_0: np.ndarray, shape: Tuple[int, ...]) -> PackedQ8_0:
    """Repack raw GGUF Q8_0 bytes ([fp16 d (2B) | int8 qs (32B)] per 32 elems)
    into unified coalesced GPU layout `[quants_i8 | scales_f16]`.
    """
    numel = prod(shape)
    if numel % 32 != 0:
        raise ValueError(f"Q8_0 shape {shape} numel={numel} not divisible by 32")
    n_blocks = numel // 32
    expected_bytes = n_blocks * 34
    raw = np.ascontiguousarray(raw_q8_0, dtype=np.uint8).reshape(-1)
    if raw.size != expected_bytes:
        raise ValueError(f"Q8_0 raw size {raw.size} != expected {expected_bytes} for shape {shape}")
    blocks = raw.reshape(n_blocks, 34)
    out = np.empty(expected_bytes, dtype=np.uint8)
    quants_bytes = n_blocks * 32
    out[:quants_bytes] = blocks[:, 2:].reshape(-1)
    out[quants_bytes:] = blocks[:, :2].reshape(-1)
    return PackedQ8_0(
        data=out,
        shape=shape,
        quants_bytes=quants_bytes,
        scales_offset=quants_bytes,
        scales_bytes=n_blocks * 2,
    )


def pack_q8_0_inplace(buf: np.ndarray, shape: Tuple[int, ...]) -> PackedQ8_0:
    """In-place version of `pack_q8_0_gpu_layout`: repacks a writable 1D uint8 buffer in-place
    (staging only the 2/34 = 5.9% scales temporarily so peak extra RAM is tiny).
    """
    numel = prod(shape)
    if numel % 32 != 0:
        raise ValueError(f"Q8_0 shape {shape} numel={numel} not divisible by 32")
    n_blocks = numel // 32
    expected_bytes = n_blocks * 34
    if buf.dtype != np.uint8 or buf.ndim != 1 or buf.size != expected_bytes:
        raise ValueError(f"Expected writable 1D uint8 buffer of size {expected_bytes}")
    blocks = buf.reshape(n_blocks, 34)
    scales_copy = blocks[:, :2].copy().reshape(-1)
    # Compact 32-byte quants forward in-place: block i writes to [32*i : 32*(i+1)],
    # which is always <= source offset 34*i + 2, so forward block iteration never clobbers unread bytes.
    chunk_blocks = 65536
    for b0 in range(0, n_blocks, chunk_blocks):
        b1 = min(n_blocks, b0 + chunk_blocks)
        q_chunk = blocks[b0:b1, 2:].copy().reshape(-1)
        buf[b0 * 32:b1 * 32] = q_chunk
    quants_bytes = n_blocks * 32
    buf[quants_bytes:] = scales_copy
    return PackedQ8_0(
        data=buf,
        shape=shape,
        quants_bytes=quants_bytes,
        scales_offset=quants_bytes,
        scales_bytes=n_blocks * 2,
    )


def unpack_q8_0_gpu_layout(packed: PackedQ8_0) -> np.ndarray:
    """Inverse of `pack_q8_0_gpu_layout`: restores standard GGUF interleaved Q8_0 bytes."""
    n_blocks = packed.quants_bytes // 32
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = packed.data[packed.scales_offset:].reshape(n_blocks, 2)
    out[:, 2:] = packed.data[:packed.quants_bytes].reshape(n_blocks, 32)
    return out.reshape(-1)


def dequant_q8_0_bytes(raw_u8: np.ndarray, shape: Tuple[int, ...]) -> np.ndarray:
    """Dequantize standard GGUF Q8_0 raw bytes to float32."""
    numel = prod(shape)
    n_blocks = numel // 32
    blocks = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(n_blocks, 34)
    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)  # (n_blocks, 1)
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)                          # (n_blocks, 32)
    return (qs * d).reshape(shape)


# ---------------------------------------------------------------------------
# Sharding Plan Construction (Exact TP+EP Layout for Qwen3.8-Flash-Next)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorShardPlan:
    """Exact loading & slicing instructions for one tensor on a given `(rank, tp_size)`."""
    name: str
    source: str                              # "native_gguf" or "experts_bin"
    full_shape: Tuple[int, ...]
    shard_shape: Tuple[int, ...]
    src_ggml_type: int
    dst_ggml_type: int                       # e.g. GGML_BF16 when converting F32 router -> BF16
    file_offset: int                         # base offset in source file
    slice_kind: str                          # "full", "row_range", "row_ranges", "col_range", "col_ranges", "experts_bin"
    ranges: Tuple[Tuple[int, int], ...] = () # (lo, hi) index intervals along sliced axis (rows, cols, or experts)
    nbytes: int = 0                          # final bytes on device for this rank
    convert_f32_to_bf16: bool = False
    note: str = ""


def _merge_contiguous_ranges(indices: Sequence[int], stride: int = 1) -> Tuple[Tuple[int, int], ...]:
    """Turn sorted index list (each scaled by `stride`) into minimal contiguous `(lo, hi)` intervals."""
    if not indices:
        return ()
    out: List[Tuple[int, int]] = []
    lo = indices[0] * stride
    hi = lo + stride
    for idx in indices[1:]:
        nlo = idx * stride
        nhi = nlo + stride
        if nlo == hi:
            hi = nhi
        else:
            out.append((lo, hi))
            lo, hi = nlo, nhi
    out.append((lo, hi))
    return tuple(out)


def _gdn_qkv_row_ranges(cfg: ModelConfig, spec: ShardingSpec) -> Tuple[Tuple[int, int], ...]:
    """Row intervals in `attn_qkv.weight` (10240, 2560) and `ssm_conv1d.weight` (10240, 4) for `spec`.

    Layout along dim 0:
      [0, H_k*S)             = Q (16 heads * 128)
      [H_k*S, 2*H_k*S)       = K (16 heads * 128)
      [2*H_k*S, 2*H_k*S+H_v*S) = V (48 heads * 128)
    Modulo pairing: rank 0 owns K[0..7] and V[h%16 < 8]; rank 1 owns K[8..15] and V[h%16 >= 8].
    """
    S = cfg.ssm_state_size
    H_k = cfg.ssm_k_heads
    q_ranges = _merge_contiguous_ranges(spec.gdn_k_heads, S)
    k_ranges = tuple((H_k * S + lo, H_k * S + hi) for lo, hi in q_ranges)
    v_base = 2 * H_k * S
    v_ranges = tuple((v_base + lo, v_base + hi) for lo, hi in _merge_contiguous_ranges(spec.gdn_v_heads, S))
    return q_ranges + k_ranges + v_ranges


def _bytes_for_shape(shape: Tuple[int, ...], ggml_type: int) -> int:
    blk, bsz = GGML_BLOCK_INFO[ggml_type]
    numel = prod(shape)
    if numel % blk != 0:
        raise ValueError(f"shape {shape} numel={numel} not divisible by block {blk} for type {ggml_type}")
    return (numel // blk) * bsz


def build_tensor_shard_plan(
    cfg: ModelConfig,
    spec: ShardingSpec,
    gguf_header: GGUFHeader,
    experts_index: Optional[NativeExpertsIndex] = None,
    shard_token_embd: bool = True,
    router_bf16: bool = True,
    shard_router: bool = False,
) -> Dict[str, TensorShardPlan]:
    """Build exact per-tensor sharding & upload plans for every weight in Gyro-M v2."""
    plans: Dict[str, TensorShardPlan] = {}
    tp = spec.tp_size
    S = cfg.ssm_state_size
    HD = cfg.head_dim

    def add_full(info: TensorInfo, convert_bf16: bool = False, note: str = "") -> None:
        dst_type = GGML_BF16 if (convert_bf16 and info.ggml_type == GGML_F32) else info.ggml_type
        plans[info.name] = TensorShardPlan(
            name=info.name,
            source="native_gguf",
            full_shape=info.shape,
            shard_shape=info.shape,
            src_ggml_type=info.ggml_type,
            dst_ggml_type=dst_type,
            file_offset=info.offset,
            slice_kind="full",
            ranges=(),
            nbytes=_bytes_for_shape(info.shape, dst_type),
            convert_f32_to_bf16=(dst_type == GGML_BF16 and info.ggml_type == GGML_F32),
            note=note,
        )

    def add_row_ranges(
        info: TensorInfo,
        ranges: Tuple[Tuple[int, int], ...],
        convert_bf16: bool = False,
        note: str = "",
    ) -> None:
        dst_type = GGML_BF16 if (convert_bf16 and info.ggml_type == GGML_F32) else info.ggml_type
        n_rows = sum(hi - lo for lo, hi in ranges)
        shard_shape = (n_rows,) + info.shape[1:]
        kind = "row_range" if len(ranges) == 1 else "row_ranges"
        plans[info.name] = TensorShardPlan(
            name=info.name,
            source="native_gguf",
            full_shape=info.shape,
            shard_shape=shard_shape,
            src_ggml_type=info.ggml_type,
            dst_ggml_type=dst_type,
            file_offset=info.offset,
            slice_kind=kind,
            ranges=ranges,
            nbytes=_bytes_for_shape(shard_shape, dst_type),
            convert_f32_to_bf16=(dst_type == GGML_BF16 and info.ggml_type == GGML_F32),
            note=note,
        )

    def add_col_ranges(
        info: TensorInfo,
        ranges: Tuple[Tuple[int, int], ...],
        note: str = "",
    ) -> None:
        assert len(info.shape) == 2, f"col slice expects 2D tensor, got {info.name} {info.shape}"
        blk, _ = GGML_BLOCK_INFO[info.ggml_type]
        for lo, hi in ranges:
            if lo % blk != 0 or hi % blk != 0:
                raise ValueError(
                    f"{info.name}: col range ({lo}, {hi}) not aligned to GGML block size {blk}"
                )
        n_cols = sum(hi - lo for lo, hi in ranges)
        shard_shape = (info.shape[0], n_cols)
        kind = "col_range" if len(ranges) == 1 else "col_ranges"
        plans[info.name] = TensorShardPlan(
            name=info.name,
            source="native_gguf",
            full_shape=info.shape,
            shard_shape=shard_shape,
            src_ggml_type=info.ggml_type,
            dst_ggml_type=info.ggml_type,
            file_offset=info.offset,
            slice_kind=kind,
            ranges=ranges,
            nbytes=_bytes_for_shape(shard_shape, info.ggml_type),
            convert_f32_to_bf16=False,
            note=note,
        )

    gdn_qkv_ranges = _gdn_qkv_row_ranges(cfg, spec)
    gdn_v_elem_ranges = _merge_contiguous_ranges(spec.gdn_v_heads, S)
    gdn_v_head_ranges = _merge_contiguous_ranges(spec.gdn_v_heads, 1)
    qsa_q_lo = spec.qsa_q_heads[0] * 2 * HD
    qsa_q_hi = (spec.qsa_q_heads[-1] + 1) * 2 * HD
    qsa_o_lo = spec.qsa_q_heads[0] * HD
    qsa_o_hi = (spec.qsa_q_heads[-1] + 1) * HD
    qsa_kv_lo = spec.qsa_kv_heads[0] * HD
    qsa_kv_hi = (spec.qsa_kv_heads[-1] + 1) * HD

    for name, info in gguf_header.tensors.items():
        # Routed experts in GGUF are loaded from contiguous `experts.bin` when experts_index is provided
        if name.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")):
            if experts_index is not None:
                continue
            # Fallback if no experts.bin: shard along expert axis (dim 0 in row-major (512, ...))
            if tp == 1:
                add_full(info, note="routed expert tensor (gguf)")
            else:
                add_row_ranges(info, ((spec.expert_lo, spec.expert_hi),), note="EP=2 routed expert tensor (gguf)")
            continue

        if tp == 1:
            is_router = name.endswith("ffn_gate_inp.weight")
            add_full(info, convert_bf16=(router_bf16 and is_router))
            continue

        # --- Global tensors ---
        if name == "output.weight":
            add_row_ranges(info, ((spec.vocab_lo, spec.vocab_hi),), note="vocab-sharded LM head")
        elif name == "token_embd.weight":
            if shard_token_embd:
                add_row_ranges(info, ((spec.vocab_lo, spec.vocab_hi),), note="vocab-sharded token_embd")
            else:
                add_full(info, note="replicated token_embd")
        elif name == "output_hc_down.weight":
            add_row_ranges(info, ((spec.hc_lr_lo, spec.hc_lr_hi),), note="HC low-rank row shard")
        elif name == "output_hc_up.weight":
            add_col_ranges(info, ((spec.hc_lr_lo, spec.hc_lr_hi),), note="HC low-rank col shard")
        elif name == "output_hc_norm.weight":
            add_full(info, note="replicated output_hc_norm")

        # --- Per-layer tensors ---
        elif name.startswith("blk."):
            parts = name.split(".", 2)
            suffix = parts[2]

            # HC
            if suffix in ("hc_attn_down.weight", "hc_ffn_down.weight"):
                add_row_ranges(info, ((spec.hc_lr_lo, spec.hc_lr_hi),), note="HC low-rank row shard")
            elif suffix in ("hc_attn_up.weight", "hc_ffn_up.weight"):
                add_col_ranges(info, ((spec.hc_lr_lo, spec.hc_lr_hi),), note="HC low-rank col shard")
            elif suffix in ("hc_attn_norm.weight", "hc_ffn_norm.weight",
                            "hc_attn_inject.weight", "hc_ffn_inject.weight"):
                add_full(info, note="replicated HC norm/inject")

            # GDN modulo-paired sharding
            elif suffix == "attn_qkv.weight":
                add_row_ranges(info, gdn_qkv_ranges, note="GDN modulo-paired Q/K/V rows")
            elif suffix == "ssm_conv1d.weight":
                add_row_ranges(info, gdn_qkv_ranges, note="GDN modulo-paired conv1d channels")
            elif suffix == "attn_gate.weight":
                add_row_ranges(info, gdn_v_elem_ranges, note="GDN modulo-paired V-head output gate")
            elif suffix in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
                add_row_ranges(info, gdn_v_head_ranges, note="GDN modulo-paired V-head scalars")
            elif suffix == "ssm_norm.weight":
                add_full(info, note="replicated GDN per-dim norm")
            elif suffix == "ssm_out.weight":
                add_col_ranges(info, gdn_v_elem_ranges, note="GDN modulo-paired V-head output cols")

            # QSA head sharding
            # Verified against Strata layer.cpp:1267 and qsa.cu:526:
            # attn_q projects [n_head, 2, head_dim] (per-head interleaved [Q_h, gate_h]).
            # Rank 0 owns heads [0..11] -> contiguous rows [0..6144); rank 1 owns [12..23] -> [6144..12288).
            elif suffix == "attn_q.weight":
                add_row_ranges(info, ((qsa_q_lo, qsa_q_hi),), note="QSA per-head interleaved [Q_h, gate_h]")
            elif suffix in ("attn_k.weight", "attn_v.weight"):
                add_row_ranges(info, ((qsa_kv_lo, qsa_kv_hi),), note="QSA KV head shard")
            elif suffix == "attn_output.weight":
                add_col_ranges(info, ((qsa_o_lo, qsa_o_hi),), note="QSA Q-head output col shard")
            elif suffix in ("attn_q_norm.weight", "attn_k_norm.weight",
                            "indexer.k_proj.weight", "indexer.q_proj.weight",
                            "indexer.k_norm.weight", "indexer.q_norm.weight"):
                add_full(info, note="replicated QSA norm/indexer")

            # Shared expert
            elif suffix in ("ffn_gate_shexp.weight", "ffn_up_shexp.weight"):
                add_row_ranges(info, ((spec.shexp_lo, spec.shexp_hi),), note="shared expert FFN row shard")
            elif suffix == "ffn_down_shexp.weight":
                add_col_ranges(info, ((spec.shexp_lo, spec.shexp_hi),), note="shared expert FFN col shard")
            elif suffix == "ffn_gate_inp_shexp.weight":
                add_full(info, note="replicated shared expert scalar gate")

            # MoE Router
            elif suffix == "ffn_gate_inp.weight":
                if shard_router:
                    add_row_ranges(
                        info,
                        ((spec.expert_lo, spec.expert_hi),),
                        convert_bf16=router_bf16,
                        note="sharded MoE router (BF16)",
                    )
                else:
                    add_full(info, convert_bf16=router_bf16, note="replicated MoE router (BF16)")

            # PLE (Layer 1 only — small, replicated)
            elif suffix.startswith("ple_"):
                add_full(info, note="replicated PLE layer-1 weight")

            else:
                add_full(info, note="replicated auxiliary tensor")
        else:
            add_full(info, note="replicated auxiliary tensor")

    # Add EP routed expert slabs from `experts.bin`
    if experts_index is not None:
        n_local_e = spec.expert_hi - spec.expert_lo
        for l in sorted(experts_index.layers):
            espec = experts_index.layers[l]
            plan_name = f"blk.{l}.experts_tq2_t"
            plans[plan_name] = TensorShardPlan(
                name=plan_name,
                source="experts_bin",
                full_shape=(experts_index.n_expert, espec.blob_bytes),
                shard_shape=(n_local_e, espec.blob_bytes),
                src_ggml_type=espec.gu_type,
                dst_ggml_type=espec.gu_type,
                file_offset=espec.expert_offset(spec.expert_lo),
                slice_kind="experts_bin",
                ranges=((spec.expert_lo, spec.expert_hi),),
                nbytes=n_local_e * espec.blob_bytes,
                convert_f32_to_bf16=False,
                note=f"EP={tp} experts [{spec.expert_lo}:{spec.expert_hi}) [gate|up|down] TQ2_T",
            )

    return plans


# ---------------------------------------------------------------------------
# Exact VRAM & Host RAM Estimator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemoryEstimate:
    """Exact per-card VRAM and host RAM byte accounting for Gyro-M v2."""
    tp_size: int
    vram_experts_bytes: int
    vram_gdn_dense_bytes: int
    vram_qsa_dense_bytes: int
    vram_hc_bytes: int
    vram_shexp_bytes: int
    vram_router_bytes: int
    vram_ple_dense_bytes: int
    vram_lm_head_bytes: int
    vram_token_embd_bytes: int
    vram_kv_pool_bytes: int
    ram_ple_table_bytes: int
    ram_kv_pool_bytes: int
    ram_checkpoint_bytes: int

    @property
    def vram_weights_bytes(self) -> int:
        return (
            self.vram_experts_bytes
            + self.vram_gdn_dense_bytes
            + self.vram_qsa_dense_bytes
            + self.vram_hc_bytes
            + self.vram_shexp_bytes
            + self.vram_router_bytes
            + self.vram_ple_dense_bytes
            + self.vram_lm_head_bytes
            + self.vram_token_embd_bytes
        )

    @property
    def vram_total_bytes(self) -> int:
        return self.vram_weights_bytes + self.vram_kv_pool_bytes

    @property
    def ram_total_bytes(self) -> int:
        return self.ram_ple_table_bytes + self.ram_kv_pool_bytes + self.ram_checkpoint_bytes

    def summary_dict(self) -> Dict[str, float]:
        gib = float(1024 ** 3)
        return {
            "vram_experts_gib": self.vram_experts_bytes / gib,
            "vram_dense_gib": (self.vram_weights_bytes - self.vram_experts_bytes) / gib,
            "vram_weights_gib": self.vram_weights_bytes / gib,
            "vram_kv_pool_gib": self.vram_kv_pool_bytes / gib,
            "vram_total_gib": self.vram_total_bytes / gib,
            "ram_ple_table_gib": self.ram_ple_table_bytes / gib,
            "ram_kv_pool_gib": self.ram_kv_pool_bytes / gib,
            "ram_checkpoint_gib": self.ram_checkpoint_bytes / gib,
            "ram_total_gib": self.ram_total_bytes / gib,
        }


def estimate_memory_bytes(
    cfg: ModelConfig,
    tp_size: int = 2,
    kv_cfg: Optional[KVPoolConfig] = None,
    shard_token_embd: bool = True,
    router_bf16: bool = True,
    shard_router: bool = False,
) -> MemoryEstimate:
    """Exact per-card VRAM and host RAM byte accounting for Qwen3.8-Flash-Next Gyro-M v2."""
    spec = ShardingSpec.for_rank(cfg, rank=0, tp_size=tp_size)
    q8 = lambda n: (n // 32) * 34
    f32 = lambda n: n * 4
    bf16 = lambda n: n * 2

    # 1. Routed experts (TQ2_T)
    n_local_e = spec.expert_hi - spec.expert_lo
    vram_experts = cfg.n_layers * n_local_e * cfg.expert_blob_bytes

    # 2. GDN dense (36 layers)
    n_k_loc = len(spec.gdn_k_heads)
    n_v_loc = len(spec.gdn_v_heads)
    qkv_rows = (2 * n_k_loc + n_v_loc) * cfg.ssm_state_size
    v_dim_loc = n_v_loc * cfg.ssm_state_size
    gdn_per_layer = (
        q8(qkv_rows * cfg.n_embd)               # attn_qkv
        + q8(v_dim_loc * cfg.n_embd)            # attn_gate
        + q8(cfg.n_embd * v_dim_loc)            # ssm_out
        + q8(n_v_loc * cfg.n_embd) * 2          # ssm_alpha, ssm_beta
        + f32(qkv_rows * cfg.ssm_d_conv)        # ssm_conv1d
        + f32(n_v_loc) * 2                      # ssm_a, ssm_dt.bias
        + f32(cfg.ssm_state_size)               # ssm_norm (replicated)
    )
    vram_gdn = cfg.n_gdn_layers * gdn_per_layer

    # 3. QSA dense (12 layers)
    n_q_loc = len(spec.qsa_q_heads)
    n_kv_loc = len(spec.qsa_kv_heads)
    qsa_per_layer = (
        q8(n_q_loc * 2 * cfg.head_dim * cfg.n_embd)  # attn_q ([Q, gate])
        + q8(n_kv_loc * cfg.head_dim * cfg.n_embd) * 2  # attn_k, attn_v
        + q8(cfg.n_embd * n_q_loc * cfg.head_dim)    # attn_output
        + f32(cfg.head_dim) * 2                      # attn_q_norm, attn_k_norm
        + bf16(cfg.idx_key_dim * cfg.n_embd)         # indexer.k_proj
        + bf16(cfg.idx_q_heads * cfg.idx_key_dim * cfg.n_embd)  # indexer.q_proj
        + f32(cfg.idx_key_dim) * 2                   # indexer.k_norm, q_norm
    )
    vram_qsa = cfg.n_qsa_layers * qsa_per_layer

    # 4. HC (2 per layer + output_hc)
    hc_lr_loc = spec.hc_lr_hi - spec.hc_lr_lo
    hc_block = (
        q8(hc_lr_loc * cfg.hc_dim)              # down
        + q8(cfg.hc_dim * hc_lr_loc)            # up
        + q8(cfg.hc * cfg.hc_dim)               # inject
        + f32(cfg.hc_dim)                       # norm
    )
    output_hc = q8(hc_lr_loc * cfg.hc_dim) + q8(cfg.hc_dim * hc_lr_loc) + f32(cfg.hc_dim)
    vram_hc = cfg.n_layers * 2 * hc_block + output_hc

    # 5. Shared expert (48 layers)
    sh_loc = spec.shexp_hi - spec.shexp_lo
    shexp_per_layer = q8(sh_loc * cfg.n_embd) * 3 + f32(cfg.n_embd)
    vram_shexp = cfg.n_layers * shexp_per_layer

    # 6. MoE router (48 layers)
    router_rows = n_local_e if shard_router else cfg.n_expert
    router_elem_fn = bf16 if router_bf16 else f32
    vram_router = cfg.n_layers * router_elem_fn(router_rows * cfg.n_embd)

    # 7. PLE dense weights (Layer 1 only, replicated)
    vram_ple_dense = (
        q8(cfg.hc_dim * cfg.n_embd)             # ple_key
        + q8(cfg.n_embd * cfg.n_embd)           # ple_value
        + f32(cfg.hc_dim * cfg.ple_conv_kernel) # ple_conv1d
        + f32(cfg.hc_dim) * 3                   # ple_norm_{key,query,conv}
    )

    # 8. LM Head & Token Embedding
    v_loc = spec.vocab_hi - spec.vocab_lo
    vram_lm_head = q8(v_loc * cfg.n_embd)
    emb_rows = v_loc if shard_token_embd else cfg.n_vocab
    vram_token_embd = q8(emb_rows * cfg.n_embd)

    # 9. KV + RAM
    kv = kv_cfg or KVPoolConfig()
    vram_kv = int(kv.vram_kv_gib_per_card * (1024 ** 3))
    ram_ple = cfg.ple_table_rows * cfg.ple_row_bytes_iq4nl
    ram_kv = int(kv.ram_kv_gib * (1024 ** 3))
    ram_ckpt = int(kv.checkpoint_ram_gib * (1024 ** 3))

    return MemoryEstimate(
        tp_size=tp_size,
        vram_experts_bytes=vram_experts,
        vram_gdn_dense_bytes=vram_gdn,
        vram_qsa_dense_bytes=vram_qsa,
        vram_hc_bytes=vram_hc,
        vram_shexp_bytes=vram_shexp,
        vram_router_bytes=vram_router,
        vram_ple_dense_bytes=vram_ple_dense,
        vram_lm_head_bytes=vram_lm_head,
        vram_token_embd_bytes=vram_token_embd,
        vram_kv_pool_bytes=vram_kv,
        ram_ple_table_bytes=ram_ple,
        ram_kv_pool_bytes=ram_kv,
        ram_checkpoint_bytes=ram_ckpt,
    )


# ---------------------------------------------------------------------------
# Low-level Slice Extraction Helpers (CPU mmap/pread)
# ---------------------------------------------------------------------------
def _extract_plan_bytes_from_mm(mm: mmap.mmap, plan: TensorShardPlan) -> np.ndarray:
    """Extract the exact byte payload for `plan` from a memory-mapped file as 1D uint8 array."""
    blk, bsz = GGML_BLOCK_INFO[plan.src_ggml_type]

    if plan.slice_kind in ("full", "experts_bin"):
        src_nbytes = _bytes_for_shape(plan.shard_shape, plan.src_ggml_type)
        raw = np.frombuffer(mm, dtype=np.uint8, count=src_nbytes, offset=plan.file_offset).copy()
    elif plan.slice_kind in ("row_range", "row_ranges"):
        row_elems = prod(plan.full_shape[1:]) if len(plan.full_shape) > 1 else 1
        assert row_elems % blk == 0
        row_bytes = (row_elems // blk) * bsz
        parts = [
            np.frombuffer(
                mm, dtype=np.uint8, count=(hi - lo) * row_bytes, offset=plan.file_offset + lo * row_bytes
            )
            for lo, hi in plan.ranges
        ]
        raw = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0].copy()
    elif plan.slice_kind in ("col_range", "col_ranges"):
        n_rows, full_cols = plan.full_shape
        full_row_bytes = (full_cols // blk) * bsz
        src_2d = np.frombuffer(
            mm, dtype=np.uint8, count=n_rows * full_row_bytes, offset=plan.file_offset
        ).reshape(n_rows, full_row_bytes)
        parts = [
            src_2d[:, (lo // blk) * bsz:(hi // blk) * bsz]
            for lo, hi in plan.ranges
        ]
        raw = np.ascontiguousarray(np.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]).reshape(-1)
    else:
        raise ValueError(f"Unknown slice_kind: {plan.slice_kind}")

    if plan.convert_f32_to_bf16:
        f32 = raw.view(np.float32)
        bf16 = f32_to_bf16_u16(f32)
        return bf16.view(np.uint8).copy()
    return raw


# ---------------------------------------------------------------------------
# Multi-threaded Double-Buffered Pinned-Host DMA Uploader
# ---------------------------------------------------------------------------
class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p), ("obj", ctypes.py_object), ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t), ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p), ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)), ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def _parallel_memmove(
    ex: ThreadPoolExecutor,
    dst_addr: int,
    src_addr: int,
    nbytes: int,
    n_threads: int,
) -> None:
    if nbytes <= 4 * 1024 * 1024 or n_threads <= 1:
        ctypes.memmove(dst_addr, src_addr, nbytes)
        return
    slice_sz = (nbytes + n_threads - 1) // n_threads
    futs = []
    for k in range(0, nbytes, slice_sz):
        m = min(slice_sz, nbytes - k)
        futs.append(ex.submit(ctypes.memmove, dst_addr + k, src_addr + k, m))
    for fu in futs:
        fu.result()


@dataclass
class RawDeviceTensor:
    """Zero-copy view into a contiguous device Buffer (TinyGrad Tensor of uint8)."""
    buf: Any                     # tinygrad.Tensor (uint8)
    shape: Tuple[int, ...]
    ggml_type: int
    nbytes: int
    packed_q8_0: bool = False

    @property
    def device(self) -> str:
        return self.buf.device


class DeviceWeightShard:
    """Uploaded per-rank weight store with zero-copy sub-buffer views."""

    def __init__(
        self,
        rank: int,
        tp_size: int,
        device: str,
        plans: Dict[str, TensorShardPlan],
        base_buffers: List[Any],
        views: Dict[str, Tuple[Any, int, TensorShardPlan, bool]],
        total_vram_bytes: int,
    ):
        self.rank = rank
        self.tp_size = tp_size
        self.device = device
        self.plans = plans
        self._base_buffers = base_buffers
        self._keepalive: List[Any] = []
        self._views = views
        self._raw_cache: Dict[str, RawDeviceTensor] = {}
        self._tensor_cache: Dict[str, Any] = {}
        self.total_vram_bytes = total_vram_bytes

    def has(self, name: str) -> bool:
        return name in self._views

    def raw(self, name: str) -> RawDeviceTensor:
        if name in self._raw_cache:
            return self._raw_cache[name]
        from tinygrad import Tensor, dtypes
        from tinygrad.device import Buffer
        from tinygrad.uop.ops import UOp

        base_buf, rel_off, plan, is_packed = self._views[name]
        sub = Buffer(self.device, plan.nbytes, dtypes.uint8, base=base_buf, offset=rel_off)
        t = Tensor(UOp.from_buffer(sub))
        rt = RawDeviceTensor(
            buf=t,
            shape=plan.shard_shape,
            ggml_type=plan.dst_ggml_type,
            nbytes=plan.nbytes,
            packed_q8_0=is_packed,
        )
        self._raw_cache[name] = rt
        return rt

    def tensor(self, name: str) -> Any:
        """Return a typed TinyGrad Tensor view for unquantized (F32 / F16 / BF16) weights."""
        if name in self._tensor_cache:
            return self._tensor_cache[name]
        from tinygrad import Tensor, dtypes
        from tinygrad.device import Buffer
        from tinygrad.uop.ops import UOp

        base_buf, rel_off, plan, _ = self._views[name]
        dt_map = {
            GGML_F32: dtypes.float32,
            GGML_F16: dtypes.float16,
            GGML_BF16: dtypes.bfloat16,
        }
        if plan.dst_ggml_type not in dt_map:
            raise ValueError(
                f"Tensor {name} is quantized ({GGML_TYPE_NAMES.get(plan.dst_ggml_type)}); use .raw()"
            )
        dt = dt_map[plan.dst_ggml_type]
        numel = prod(plan.shard_shape)
        sub = Buffer(self.device, numel, dt, base=base_buf, offset=rel_off)
        t = Tensor(UOp.from_buffer(sub)).reshape(plan.shard_shape)
        self._tensor_cache[name] = t
        return t

    def free(self) -> None:
        self._raw_cache.clear()
        self._tensor_cache.clear()
        self._views.clear()
        for b in self._base_buffers:
            try:
                b.deallocate()
            except Exception:
                pass
        self._base_buffers.clear()
        self._keepalive.clear()
        self.total_vram_bytes = 0


# ---------------------------------------------------------------------------
# ShardedModelLoader
# ---------------------------------------------------------------------------
class ShardedModelLoader:
    """High-level read-only loader & sharded uploader for Gyro-M v2 (native GGUF + experts.bin + hadamard.txt)."""

    def __init__(
        self,
        native_gguf: Union[str, pathlib.Path],
        experts_bin: Optional[Union[str, pathlib.Path]] = None,
        native_experts_txt: Optional[Union[str, pathlib.Path]] = None,
        hadamard_txt: Optional[Union[str, pathlib.Path]] = None,
        model_cfg: Optional[ModelConfig] = None,
        skip_large_kv_arrays: bool = True,
    ):
        self.native_gguf = pathlib.Path(native_gguf)
        self.experts_bin = pathlib.Path(experts_bin) if experts_bin else None
        self.native_experts_txt = pathlib.Path(native_experts_txt) if native_experts_txt else None
        self.hadamard_txt = pathlib.Path(hadamard_txt) if hadamard_txt else None
        self.cfg = model_cfg or ModelConfig()

        self.header = parse_gguf_header(self.native_gguf, skip_large_arrays=skip_large_kv_arrays)
        self.experts_index: Optional[NativeExpertsIndex] = (
            parse_native_experts(self.native_experts_txt)
            if self.native_experts_txt is not None
            else None
        )
        self.hadamard: Optional[HadamardSpec] = (
            parse_hadamard(self.hadamard_txt, n_layers=self.cfg.n_layers)
            if self.hadamard_txt is not None
            else None
        )

    @classmethod
    def from_engine_config(cls, engine_cfg: EngineConfig, skip_large_kv_arrays: bool = True) -> "ShardedModelLoader":
        return cls(
            native_gguf=engine_cfg.native_gguf,
            experts_bin=engine_cfg.experts_bin,
            native_experts_txt=engine_cfg.native_experts_txt,
            hadamard_txt=engine_cfg.hadamard_txt,
            model_cfg=engine_cfg.model,
            skip_large_kv_arrays=skip_large_kv_arrays,
        )

    def build_shard_plan(
        self,
        rank: int,
        tp_size: int = 2,
        shard_token_embd: bool = True,
        router_bf16: bool = True,
        shard_router: bool = False,
        tensor_filter: Optional[Callable[[str], bool]] = None,
    ) -> Dict[str, TensorShardPlan]:
        spec = ShardingSpec.for_rank(self.cfg, rank=rank, tp_size=tp_size)
        plans = build_tensor_shard_plan(
            cfg=self.cfg,
            spec=spec,
            gguf_header=self.header,
            experts_index=self.experts_index,
            shard_token_embd=shard_token_embd,
            router_bf16=router_bf16,
            shard_router=shard_router,
        )
        if tensor_filter is not None:
            plans = {k: v for k, v in plans.items() if tensor_filter(k)}
        return plans

    def estimate_memory(
        self,
        tp_size: int = 2,
        kv_cfg: Optional[KVPoolConfig] = None,
        shard_token_embd: bool = True,
        router_bf16: bool = True,
        shard_router: bool = False,
    ) -> MemoryEstimate:
        return estimate_memory_bytes(
            cfg=self.cfg,
            tp_size=tp_size,
            kv_cfg=kv_cfg,
            shard_token_embd=shard_token_embd,
            router_bf16=router_bf16,
            shard_router=shard_router,
        )

    def load_cpu_slice(
        self,
        name: str,
        rank: int = 0,
        tp_size: int = 2,
        dequant: bool = False,
        pack_q8_0: bool = False,
        shard_token_embd: bool = True,
        router_bf16: bool = True,
        shard_router: bool = False,
    ) -> Union[np.ndarray, PackedQ8_0]:
        """Read and slice one tensor on CPU (read-only mmap; never touches GPUs)."""
        plans = self.build_shard_plan(
            rank=rank,
            tp_size=tp_size,
            shard_token_embd=shard_token_embd,
            router_bf16=router_bf16,
            shard_router=shard_router,
            tensor_filter=lambda k: k == name,
        )
        if name not in plans:
            raise KeyError(f"Tensor {name!r} not found in shard plan")
        plan = plans[name]
        src_path = self.experts_bin if plan.source == "experts_bin" else self.native_gguf
        if src_path is None:
            raise ValueError(f"Source file for {name!r} ({plan.source}) is not configured")

        with open(src_path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                raw = _extract_plan_bytes_from_mm(mm, plan)
            finally:
                mm.close()

        if dequant:
            if plan.dst_ggml_type == GGML_F32:
                return raw.view(np.float32).reshape(plan.shard_shape).copy()
            if plan.dst_ggml_type == GGML_F16:
                return raw.view(np.float16).astype(np.float32).reshape(plan.shard_shape)
            if plan.dst_ggml_type == GGML_BF16:
                return bf16_u16_to_f32(raw.view(np.uint16)).reshape(plan.shard_shape)
            if plan.dst_ggml_type == GGML_Q8_0:
                return dequant_q8_0_bytes(raw, plan.shard_shape)
            raise ValueError(
                f"dequant=True not supported for type {GGML_TYPE_NAMES.get(plan.dst_ggml_type)} in load_cpu_slice"
            )

        if pack_q8_0 and plan.dst_ggml_type == GGML_Q8_0:
            return pack_q8_0_inplace(raw, plan.shard_shape)

        if plan.dst_ggml_type == GGML_F32:
            return raw.view(np.float32).reshape(plan.shard_shape)
        if plan.dst_ggml_type == GGML_F16:
            return raw.view(np.float16).reshape(plan.shard_shape)
        if plan.dst_ggml_type == GGML_BF16:
            return raw.view(np.uint16).reshape(plan.shard_shape)
        return raw

    def load_expert_slice_cpu(
        self,
        layer: int,
        expert_lo: int,
        expert_hi: int,
    ) -> np.ndarray:
        """Read `[expert_hi - expert_lo, blob_bytes]` raw TQ2_T expert slabs from `experts.bin` on CPU."""
        if self.experts_bin is None or self.experts_index is None:
            raise ValueError("experts_bin and native_experts_txt are required")
        espec = self.experts_index.layers[layer]
        if not (0 <= expert_lo <= expert_hi <= self.experts_index.n_expert):
            raise ValueError(f"Invalid expert range [{expert_lo}, {expert_hi})")
        count = expert_hi - expert_lo
        nbytes = count * espec.blob_bytes
        off = espec.expert_offset(expert_lo)
        with open(self.experts_bin, "rb") as f:
            f.seek(off)
            buf = f.read(nbytes)
        if len(buf) != nbytes:
            raise IOError(f"Short read from {self.experts_bin}: got {len(buf)}, expected {nbytes}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(count, espec.blob_bytes).copy()

    def upload_shard_to_device(
        self,
        rank: int,
        dev: str,
        tp_size: int = 2,
        chunk_upload_mb: int = 256,
        n_copy_threads: int = 4,
        pack_q8_0: bool = False,
        shard_token_embd: bool = True,
        router_bf16: bool = True,
        shard_router: bool = False,
        tensor_filter: Optional[Callable[[str], bool]] = None,
    ) -> DeviceWeightShard:
        """Upload one rank's sharded weights into contiguous device buffers.

        For AMD devices (`"AMD:0"`, `"AMD:1"`):
          Uses double-buffered multi-threaded `mmap -> pinned-host -> SDMA` transfers
          (overlapping CPU memcpy / slicing / packing into stage[1-i] with GPU SDMA from stage[i]).
        For CPU (`"CPU"`):
          Uses host `Buffer("CPU", ...)` allocations (100% GPU-free, safe for unit testing).
        """
        from tinygrad import Device, Tensor, dtypes
        from tinygrad.device import Buffer, BufferSpec

        device = Device.canonicalize(dev)
        plans = self.build_shard_plan(
            rank=rank,
            tp_size=tp_size,
            shard_token_embd=shard_token_embd,
            router_bf16=router_bf16,
            shard_router=shard_router,
            tensor_filter=tensor_filter,
        )

        # Group plans by source file, aligning each tensor on a 64-byte boundary inside its arena
        ALIGN = 64
        by_source: Dict[str, List[TensorShardPlan]] = {"native_gguf": [], "experts_bin": []}
        for plan in sorted(plans.values(), key=lambda p: (p.source, p.file_offset)):
            by_source[plan.source].append(plan)

        use_pinned_dma = "AMD" in device
        chunk_bytes = chunk_upload_mb * 1024 * 1024
        base_buffers: List[Buffer] = []
        keepalive: List[Any] = []
        views: Dict[str, Tuple[Buffer, int, TensorShardPlan, bool]] = {}
        total_vram_bytes = 0

        for src_key, src_plans in by_source.items():
            if not src_plans:
                continue
            src_path = self.experts_bin if src_key == "experts_bin" else self.native_gguf
            if src_path is None:
                raise ValueError(f"Missing file path for source {src_key}")

            # Pack all tensors for this source into one arena with 64-byte alignment
            arena_entries: List[Tuple[int, TensorShardPlan, bool]] = []
            cursor = 0
            for plan in src_plans:
                is_packed = bool(pack_q8_0 and plan.dst_ggml_type == GGML_Q8_0)
                arena_entries.append((cursor, plan, is_packed))
                cursor = ((cursor + plan.nbytes + ALIGN - 1) // ALIGN) * ALIGN
            arena_bytes = max(cursor, ALIGN)

            with open(src_path, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    if hasattr(mmap, "MADV_SEQUENTIAL"):
                        try:
                            mm.madvise(mmap.MADV_SEQUENTIAL)
                        except OSError:
                            pass

                    if use_pinned_dma:
                        base_buf = Buffer(device, arena_bytes, dtypes.uint8).allocate()
                        self._upload_arena_pinned_dma(
                            mm, device, base_buf, arena_entries, arena_bytes, chunk_bytes, n_copy_threads
                        )
                        keep_obj = None
                    else:
                        # CPU / generic path: materialize directly into TinyGrad Buffer without touching any GPU
                        host_arr = np.zeros(arena_bytes, dtype=np.uint8)
                        for rel_off, plan, is_packed in arena_entries:
                            raw = _extract_plan_bytes_from_mm(mm, plan)
                            if is_packed:
                                pack_q8_0_inplace(raw, plan.shard_shape)
                            host_arr[rel_off:rel_off + plan.nbytes] = raw
                        base_t = Tensor(host_arr, device=device).contiguous().realize()
                        base_buf = base_t.uop.buffer
                        keep_obj = base_t
                finally:
                    mm.close()

            base_buffers.append(base_buf)
            if keep_obj is not None:
                keepalive.append(keep_obj)
            total_vram_bytes += arena_bytes

            for rel_off, plan, is_packed in arena_entries:
                views[plan.name] = (base_buf, rel_off, plan, is_packed)

        shard = DeviceWeightShard(
            rank=rank,
            tp_size=tp_size,
            device=device,
            plans=plans,
            base_buffers=base_buffers,
            views=views,
            total_vram_bytes=total_vram_bytes,
        )
        shard._keepalive.extend(keepalive)
        return shard

    def _upload_arena_pinned_dma(
        self,
        mm: mmap.mmap,
        device: str,
        base_buf: Any,
        arena_entries: List[Tuple[int, TensorShardPlan, bool]],
        arena_bytes: int,
        chunk_bytes: int,
        n_copy_threads: int,
    ) -> None:
        """Double-buffered multi-threaded mmap -> pinned-host -> SDMA upload into `base_buf`."""
        from tinygrad import Device, dtypes
        from tinygrad.device import Buffer, BufferSpec

        # Build chunk groups so each tensor stays intact inside a staging chunk when <= chunk_bytes;
        # oversized slabs (e.g. 334 MB expert slabs) stream directly via parallel memmove in chunks.
        max_stage = min(chunk_bytes, arena_bytes)
        stages = [
            Buffer(device, max_stage, dtypes.uint8, options=BufferSpec(host=True, nolru=True)).allocate()
            for _ in range(2)
        ]
        stage_addrs = [s.host.addr for s in stages]
        pb = _PyBuffer()
        pb_acquired = False
        try:
            ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mm), ctypes.byref(pb), 0)
            pb_acquired = True
            src_base = pb.buf

            def fill_stage(stage_idx: int, chunk_off: int, chunk_len: int,
                           items: List[Tuple[int, TensorShardPlan, bool]], ex: ThreadPoolExecutor) -> None:
                dst_base = stage_addrs[stage_idx]
                for rel_off, plan, is_packed in items:
                    # Direct fast path for contiguous unchanged slabs (e.g. experts_bin, full/row_range non-packed)
                    can_direct = (
                        not plan.convert_f32_to_bf16
                        and not is_packed
                        and plan.slice_kind in ("full", "experts_bin", "row_range")
                    )
                    if can_direct:
                        if plan.slice_kind == "row_range":
                            blk, bsz = GGML_BLOCK_INFO[plan.src_ggml_type]
                            row_elems = prod(plan.full_shape[1:]) if len(plan.full_shape) > 1 else 1
                            row_bytes = (row_elems // blk) * bsz
                            src_start = plan.file_offset + plan.ranges[0][0] * row_bytes
                        else:
                            src_start = plan.file_offset
                        ov_lo = max(chunk_off, rel_off)
                        ov_hi = min(chunk_off + chunk_len, rel_off + plan.nbytes)
                        if ov_hi > ov_lo:
                            _parallel_memmove(
                                ex,
                                dst_base + (ov_lo - chunk_off),
                                src_base + src_start + (ov_lo - rel_off),
                                ov_hi - ov_lo,
                                n_copy_threads,
                            )
                    else:
                        raw = _extract_plan_bytes_from_mm(mm, plan)
                        if is_packed:
                            pack_q8_0_inplace(raw, plan.shard_shape)
                        ov_lo = max(chunk_off, rel_off)
                        ov_hi = min(chunk_off + chunk_len, rel_off + plan.nbytes)
                        if ov_hi > ov_lo:
                            sub = raw[ov_lo - rel_off:ov_hi - rel_off]
                            ctypes.memmove(dst_base + (ov_lo - chunk_off), sub.ctypes.data, sub.nbytes)

            # Partition [0, arena_bytes) into fixed chunks of <= max_stage and match overlapping entries
            schedule: List[Tuple[int, int, List[Tuple[int, TensorShardPlan, bool]]]] = []
            idx_e = 0
            n_e = len(arena_entries)
            off = 0
            while off < arena_bytes:
                n = min(max_stage, arena_bytes - off)
                end = off + n
                while idx_e < n_e and arena_entries[idx_e][0] + arena_entries[idx_e][1].nbytes <= off:
                    idx_e += 1
                overlap_items: List[Tuple[int, TensorShardPlan, bool]] = []
                j = idx_e
                while j < n_e and arena_entries[j][0] < end:
                    overlap_items.append(arena_entries[j])
                    j += 1
                schedule.append((off, n, overlap_items))
                off = end

            with ThreadPoolExecutor(max_workers=n_copy_threads + 1) as ex:
                if not schedule:
                    return
                fill_stage(0, schedule[0][0], schedule[0][1], schedule[0][2], ex)
                for ci, (c_off, c_n, _) in enumerate(schedule):
                    cur_idx = ci & 1
                    nxt_fut = None
                    if ci + 1 < len(schedule):
                        n_off, n_n, n_items = schedule[ci + 1]
                        nxt_idx = (ci + 1) & 1
                        nxt_fut = ex.submit(fill_stage, nxt_idx, n_off, n_n, n_items, ex)
                    sub_vram = Buffer(device, c_n, dtypes.uint8, base=base_buf, offset=c_off).allocate()
                    sub_stage = (
                        stages[cur_idx]
                        if c_n == max_stage
                        else Buffer(device, c_n, dtypes.uint8, base=stages[cur_idx], offset=0).allocate()
                    )
                    sub_vram.copy_from(sub_stage)
                    Device[device].synchronize()
                    if nxt_fut is not None:
                        nxt_fut.result()
        finally:
            if pb_acquired:
                ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pb))
            for s in stages:
                s.deallocate()

"""Exact CPU/NumPy mathematical reference oracle for every Qwen3.8-Flash-Next (Gyro-M v2) operator.

Double-checked verbatim against `Strata-v0.2.23-kopt`:
- `cuda/tq_lut_i8.cuh` + `third_party/ggml/ggml-common-tq.h` + `cuda/iq_kernels.cu` (TQ2_T)
- `kernels/cpu/hadamard.cpp` (normalized Sylvester FWHT-128 with explicit signs)
- `cuda/gr.cu` + `core/session.cpp` (HC init broadcast, read, write, fused write-read, output_hc)
- `cuda/gdn.cu` + `cuda/elementwise.cu` + `core/layer.cpp` (modulo head pairing, decay-before-update,
  float64 L2-norm, 1/sqrt(S), sigmoid output gate, plus chunked UT/WY prefill)
- `cuda/qsa.cu` + `cuda/qsa_select.cu` + `cuda/rope.cu` + `include/strata/kernels/rope_scaling.hpp`
  (YaRN partial NEOX RoPE, per-head interleaved [Q, gate], float64 indexer pooling, +1e9 tail bias,
  k8v4 quantized KV, sparse attention)
- `cuda/ple.cu` + `kernels/ngram.cpp` (`normalized`-is-conv-input, signed-sqrt sigmoid gate, dilated 4-tap conv1d)
- `cuda/router_top10.cu` + `cuda/shared_expert.cu` (float64 softmax/top-k/clamp renorm, Hadamard MoE, scalar-gated shared expert)
- Full scaled-down `ReferenceFlashNextModel` (TP=1) and `ReferenceTP2Model` (TP=2) proving exact sharding equivalence.
"""
from __future__ import annotations

import base64
import copy
import math
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from flash_next.config import ModelConfig, ShardingSpec
from flash_next.loaders.gguf import (
    bf16_u16_to_f32,
    dequant_q8_0_bytes,
    f32_to_bf16_u16,
)
from flash_next.loaders.ple import (
    IQ4_NL_LUT,
    PLE_EOS_TOKEN_ID,
    TOKEN_NULL,
    PleConsts,
    dequant_iq4nl_rows,
    ngram_hash_rows,
)

# ---------------------------------------------------------------------------
# Exact Trellis Codebooks (copied verbatim from Strata tq_lut_i8.cuh & ggml-common-tq.h)
# ---------------------------------------------------------------------------
TQ_STATE_BITS = 15
TQ_STATE_MASK = (1 << TQ_STATE_BITS) - 1  # 0x7FFF
TQ_HASH_MULT = 0x9E3779B1
TQ_LUT_I8_SCALE = np.float32(3.984375 / 127.0)

_TQ_LUT_I8_ZLIB_B64 = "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"
_TQ_LUT_F16_ZLIB_B64 = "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"

# Decoded at module import (2048 u16 for i8 codebook; 4096 u16 for fp16 codebook)
TQ_LUT_I8: np.ndarray = np.frombuffer(
    zlib.decompress(base64.b64decode(_TQ_LUT_I8_ZLIB_B64)), dtype=np.uint16
).copy()
TQ_LUT_F16: np.ndarray = np.frombuffer(
    zlib.decompress(base64.b64decode(_TQ_LUT_F16_ZLIB_B64)), dtype=np.uint16
).copy()

# Pre-unpacked lookup tables for fast vectorized decoding:
# TQ_LUT_I8_PAIRS[idx] = (int8(lo), int8(hi))
_TQ_LUT_I8_PAIRS: np.ndarray = TQ_LUT_I8.view(np.int8).reshape(2048, 2)
# TQ_LUT_F16_PAIRS[idx] = (float32(lo), float32(hi))
_TQ_LUT_F16_PAIRS: np.ndarray = TQ_LUT_F16.view(np.float16).astype(np.float32).reshape(2048, 2)


# ---------------------------------------------------------------------------
# Scalar / Bit Helpers
# ---------------------------------------------------------------------------
def f32_to_f16_bits(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even F32 -> F16 bits as uint16 (matches `qsa_oracle_vectors.inc`)."""
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def f16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    """F16 uint16 bit patterns -> F32."""
    return np.ascontiguousarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def silu_f32(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (x32 / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


def silu_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    x32 = np.asarray(x, dtype=np.float32)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-x32))).astype(np.float32)


def sigmoid_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def softplus_f32(x: np.ndarray) -> np.ndarray:
    """Exact `ggml_compute_softplus_f32`: `x if x > 20 else log1p(exp(x))`."""
    x32 = np.asarray(x, dtype=np.float32)
    safe = np.minimum(x32, np.float32(20.0))
    return np.where(x32 > np.float32(20.0), x32, np.log1p(np.exp(safe))).astype(np.float32)


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-row RMSNorm matching ggml/Strata: accumulate `float64(float32(x*x))`, then `x * rsqrt(mean + eps) * w`."""
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(weight, dtype=np.float32)
    sq = (x32 * x32).astype(np.float64)
    mean = np.sum(sq, axis=-1, keepdims=True) / float(x32.shape[-1])
    scale = (1.0 / np.sqrt(mean + float(eps))).astype(np.float32)
    return (x32 * scale * w32).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Exact Quantization & Trellis (TQ2_T) + Normalized FWHT-128
# ---------------------------------------------------------------------------
def tq2_t_dequant(
    raw_bytes: np.ndarray,
    mode: Literal["i8", "f16"] = "i8",
) -> np.ndarray:
    """Exact `TQ2_T` (GGML type 144) decoder.

    Block layout (`block_tq2_t`, 34 bytes -> 128 weights):
    - `d`: fp16 scale (bytes 0..1)
    - `qs`: 32 trellis bytes (bytes 2..33), 1 byte per 4 weights (`t = 0..31`)
    - State: `s_t = (qs[(t + 31) & 31] << 8) | qs[t]` (circular wrap!)
    - Hash: `x = ((s_t & 0x7FFF) * 0x9E3779B1) & 0xFFFFFFFF`
    - Pair A: `lut[x >> 21]`, Pair B: `lut[(x >> 10) & 2047]`
    - `mode="i8"` uses Strata's `TQ_LUT_I8` * `TQ_LUT_I8_SCALE` * `d` (decode kernel contract).
    - `mode="f16"` uses ggml's `TQ_LUT_F16` * `d` (exact float dequantizer contract).
    """
    raw = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
    lead_shape = raw.shape[:-1]
    row_bytes = raw.shape[-1]
    if row_bytes % 34 != 0:
        raise ValueError(f"TQ2_T byte dim {row_bytes} not divisible by 34")
    n_blocks_per_row = row_bytes // 34
    blocks = raw.reshape(-1, 34)
    n_blocks = blocks.shape[0]

    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)  # (N, 1)
    qs = blocks[:, 2:].astype(np.uint32)                                         # (N, 32)
    prev_qs = np.roll(qs, shift=1, axis=1)                                       # qs[(t + 31) % 32]
    states = (prev_qs << np.uint32(8)) | qs                                      # (N, 32)
    x = ((states & np.uint32(TQ_STATE_MASK)) * np.uint32(TQ_HASH_MULT)) & np.uint32(0xFFFFFFFF)
    idx_a = x >> np.uint32(21)                                                   # (N, 32)
    idx_b = (x >> np.uint32(10)) & np.uint32(2047)                               # (N, 32)

    out = np.empty((n_blocks, 32, 4), dtype=np.float32)
    if mode == "i8":
        scale = d * TQ_LUT_I8_SCALE                                              # (N, 1)
        out[:, :, 0:2] = _TQ_LUT_I8_PAIRS[idx_a].astype(np.float32)
        out[:, :, 2:4] = _TQ_LUT_I8_PAIRS[idx_b].astype(np.float32)
        out *= scale[:, :, None]
    elif mode == "f16":
        out[:, :, 0:2] = _TQ_LUT_F16_PAIRS[idx_a]
        out[:, :, 2:4] = _TQ_LUT_F16_PAIRS[idx_b]
        out *= d[:, :, None]
    else:
        raise ValueError(f"Unsupported TQ2_T decode mode: {mode!r}")

    return out.reshape(lead_shape + (n_blocks_per_row * 128,))


def quantize_q8_0(x: np.ndarray) -> np.ndarray:
    """Quantize float32 array `(..., K)` (K % 32 == 0) to standard GGUF `Q8_0` bytes `(..., K//32 * 34)`."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    K = arr.shape[-1]
    if K % 32 != 0:
        raise ValueError(f"Q8_0 last dim {K} not divisible by 32")
    lead = arr.shape[:-1]
    n_blocks = K // 32
    blk = arr.reshape(-1, 32)
    amax = np.max(np.abs(blk), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    qs = np.clip(np.rint(blk * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blk.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.reshape(lead + (n_blocks * 34,))


def dequant_q8_0(raw_bytes: np.ndarray, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Dequantize standard GGUF `Q8_0` bytes -> float32."""
    raw = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
    if shape is None:
        if raw.shape[-1] % 34 != 0:
            raise ValueError(f"Q8_0 byte dim {raw.shape[-1]} not divisible by 34")
        shape = raw.shape[:-1] + ((raw.shape[-1] // 34) * 32,)
    return dequant_q8_0_bytes(raw, shape)


def quantize_q8_1(x: np.ndarray) -> np.ndarray:
    """Quantize float32 array `(..., K)` (K % 32 == 0) to GGUF `Q8_1` bytes (36 B/block: `[fp16 d, fp16 s, int8[32] qs]`)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    K = arr.shape[-1]
    if K % 32 != 0:
        raise ValueError(f"Q8_1 last dim {K} not divisible by 32")
    lead = arr.shape[:-1]
    n_blocks = K // 32
    blk = arr.reshape(-1, 32)
    amax = np.max(np.abs(blk), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    qs = np.clip(np.rint(blk * inv_d[:, None]), -127, 127).astype(np.int8)
    s = (d_f32 * np.sum(qs.astype(np.int32), axis=1).astype(np.float32)).astype(np.float16)
    out = np.empty((blk.shape[0], 36), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:4] = s.view(np.uint8).reshape(-1, 2)
    out[:, 4:36] = qs.view(np.uint8)
    return out.reshape(lead + (n_blocks * 36,))


def dequant_q8_1(raw_bytes: np.ndarray, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Dequantize GGUF `Q8_1` bytes -> float32."""
    raw = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
    if shape is None:
        if raw.shape[-1] % 36 != 0:
            raise ValueError(f"Q8_1 byte dim {raw.shape[-1]} not divisible by 36")
        shape = raw.shape[:-1] + ((raw.shape[-1] // 36) * 32,)
    blocks = raw.reshape(-1, 36)
    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)
    qs = blocks[:, 4:36].view(np.int8).astype(np.float32)
    return (qs * d).reshape(shape)


def vec_dot_tq2_t_q8_1(w_tq2_t_row: np.ndarray, x_q8_1: np.ndarray) -> float:
    """Exact integer `dp4a` dot product matching `iq_kernels.cu::tq_load` + `tq_apply`."""
    w_blocks = np.ascontiguousarray(w_tq2_t_row, dtype=np.uint8).reshape(-1, 34)
    x_blocks = np.ascontiguousarray(x_q8_1, dtype=np.uint8).reshape(-1, 36)
    n_tq = w_blocks.shape[0]
    assert x_blocks.shape[0] == n_tq * 4, "Each 128-elem TQ2_T block aligns with 4 32-elem Q8_1 blocks"

    d_w = np.ascontiguousarray(w_blocks[:, :2]).view(np.float16).astype(np.float32).reshape(n_tq)
    qs_w = w_blocks[:, 2:].astype(np.uint32)
    prev_qs = np.roll(qs_w, shift=1, axis=1)
    states = (prev_qs << np.uint32(8)) | qs_w
    h = ((states & np.uint32(TQ_STATE_MASK)) * np.uint32(TQ_HASH_MULT)) & np.uint32(0xFFFFFFFF)
    idx_a = h >> np.uint32(21)
    idx_b = (h >> np.uint32(10)) & np.uint32(2047)
    w_i8 = np.empty((n_tq, 32, 4), dtype=np.int32)
    w_i8[:, :, 0:2] = _TQ_LUT_I8_PAIRS[idx_a]
    w_i8[:, :, 2:4] = _TQ_LUT_I8_PAIRS[idx_b]
    w_i8 = w_i8.reshape(n_tq, 4, 32)

    d_x = np.ascontiguousarray(x_blocks[:, :2]).view(np.float16).astype(np.float32).reshape(n_tq, 4)
    q_x = x_blocks[:, 4:36].view(np.int8).astype(np.int32).reshape(n_tq, 4, 32)

    sumi = np.sum(w_i8 * q_x, axis=2).astype(np.float32)  # (n_tq, 4)
    return float(np.sum(d_w[:, None] * (d_x * TQ_LUT_I8_SCALE) * sumi))


def dequant_iq4_nl(raw_bytes: np.ndarray) -> np.ndarray:
    """Exact ggml split-halves `IQ4_NL` dequantization."""
    return dequant_iq4nl_rows(raw_bytes)


def quantize_q4_0(x: np.ndarray) -> np.ndarray:
    """Quantize float32 `(..., K)` (K % 32 == 0) to GGUF `Q4_0` (18 B/block, split-halves, deterministic tie-break)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    K = arr.shape[-1]
    if K % 32 != 0:
        raise ValueError(f"Q4_0 last dim {K} not divisible by 32")
    lead = arr.shape[:-1]
    n_blocks = K // 32
    blk = arr.reshape(-1, 32)
    abs_blk = np.abs(blk)
    amax = np.max(abs_blk, axis=1, keepdims=True)
    # Tie-break matching Strata kv_q4.cu: among elements achieving amax, choose the largest signed value
    tied = np.where(abs_blk == amax, blk, np.float32(-np.inf))
    mval = np.max(tied, axis=1)
    d_f32 = mval / np.float32(-8.0)
    d_f16 = d_f32.astype(np.float16)
    id_f32 = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    q = np.clip(np.trunc(blk * id_f32[:, None] + np.float32(8.5)), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << np.uint8(4))
    out = np.empty((blk.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.reshape(lead + (n_blocks * 18,))


def dequant_q4_0(raw_bytes: np.ndarray, shape: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Dequantize GGUF `Q4_0` bytes (split-halves) -> float32."""
    raw = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
    if shape is None:
        if raw.shape[-1] % 18 != 0:
            raise ValueError(f"Q4_0 byte dim {raw.shape[-1]} not divisible by 18")
        shape = raw.shape[:-1] + ((raw.shape[-1] // 18) * 32,)
    blocks = raw.reshape(-1, 18)
    d = np.ascontiguousarray(blocks[:, :2]).view(np.float16).astype(np.float32)  # (N, 1)
    qs = blocks[:, 2:]                                                           # (N, 16)
    lo = (qs & np.uint8(0x0F)).astype(np.int32) - 8
    hi = (qs >> np.uint8(4)).astype(np.int32) - 8
    out = np.empty((blocks.shape[0], 32), dtype=np.float32)
    out[:, :16] = d * lo.astype(np.float32)
    out[:, 16:] = d * hi.astype(np.float32)
    return out.reshape(shape)


def fwht(x: np.ndarray, block: int = 128) -> np.ndarray:
    """Normalized Sylvester-order Fast Walsh-Hadamard Transform along last axis in blocks of `block`.

    Matches `Strata-v0.2.23-kopt/engine/src/kernels/cpu/hadamard.cpp` verbatim:
    entry (r, c) is `(-1)^popcount(r & c) / sqrt(block)`. Orthonormal and self-inverse (`H^T = H, H^2 = I`).
    """
    if block < 2 or (block & (block - 1)) != 0:
        raise ValueError(f"FWHT block size must be a power of 2 >= 2, got {block}")
    arr = np.asarray(x, dtype=np.float32)
    n = arr.shape[-1]
    if n % block != 0:
        raise ValueError(f"FWHT last dim {n} not divisible by block {block}")
    v = arr.reshape(-1, block).copy()
    length = 1
    while length < block:
        v = v.reshape(-1, block // (2 * length), 2, length)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        v = v.reshape(-1, block)
        length <<= 1
    v *= np.float32(1.0 / math.sqrt(float(block)))
    return v.reshape(arr.shape)


def hadamard_rotate(
    x: np.ndarray,
    block: int = 128,
    signs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply explicit sign vector + normalized Sylvester FWHT-`block` along last axis (`hadamard.cpp`).

    Orthogonality identity: if `W_folded = hadamard_rotate(W, block, signs)`,
    then `hadamard_rotate(x, block, signs) @ W_folded.T == x @ W.T`.
    """
    y = np.asarray(x, dtype=np.float32)
    if signs is not None:
        y = y * np.asarray(signs, dtype=np.float32)
    return fwht(y, block=block)


# ---------------------------------------------------------------------------
# 2. Hyper-Connections (HC=4, low_rank=320) — Strata `cuda/gr.cu`
# ---------------------------------------------------------------------------
def hc_init(emb: np.ndarray, hc: int = 4) -> np.ndarray:
    """Initialize HC residual streams by broadcasting token embedding to all `hc` streams (`session.cpp:158`)."""
    e = np.asarray(emb, dtype=np.float32)
    return np.repeat(e[..., None, :], hc, axis=-2).copy()


def hc_read(
    R: np.ndarray,
    w_norm: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    w_inject: Optional[np.ndarray] = None,
    eps: float = 1e-6,
    bf16_act: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact `gr_read` (`cuda/gr.cu`):
    - `R`: `(..., hc, n_embd)`
    - `w_norm`: `(hc * n_embd,)` or `(hc, n_embd)`
    - `w_down`: `(hc_lr, hc * n_embd)`
    - `w_up`: `(hc * n_embd, hc_lr)`
    - `w_inject`: `(hc, hc * n_embd)` or None (for `output_hc`)
    Returns `(mixed [..., n_embd], inject [..., hc] or None)`.
    """
    R32 = np.asarray(R, dtype=np.float32)
    hc, n_embd = R32.shape[-2], R32.shape[-1]
    hc_dim = hc * n_embd
    lead = R32.shape[:-2]

    wn = np.asarray(w_norm, dtype=np.float32).reshape(hc, n_embd)
    xn = rms_norm(R32, wn, eps=eps)                          # (..., hc, n_embd)
    xn_flat = xn.reshape(lead + (hc_dim,))
    xq = bf16_u16_to_f32(f32_to_bf16_u16(xn_flat)) if bf16_act else xn_flat

    # Down projection + /hc + SiLU
    lo = silu_f32((xq @ np.asarray(w_down, dtype=np.float32).T) / np.float32(hc))
    lq = bf16_u16_to_f32(f32_to_bf16_u16(lo)) if bf16_act else lo

    # Up projection + sigmoid gate + mean over hc streams
    gate = sigmoid_f32(lq @ np.asarray(w_up, dtype=np.float32).T)
    gated = (xn_flat * gate).reshape(lead + (hc, n_embd))
    mixed = (np.sum(gated, axis=-2) / np.float32(hc)).astype(np.float32)

    inject = None
    if w_inject is not None:
        inject = (xq @ np.asarray(w_inject, dtype=np.float32).T).astype(np.float32)
    return mixed, inject


def hc_write(R: np.ndarray, block_out: np.ndarray, inject: np.ndarray) -> np.ndarray:
    """Exact `gr_write` (`cuda/gr.cu`): `R_out[c] = R[c] + block_out * (2 * sigmoid(inject[c] / hc))`."""
    R32 = np.asarray(R, dtype=np.float32)
    bo = np.asarray(block_out, dtype=np.float32)
    inj = np.asarray(inject, dtype=np.float32)
    hc = R32.shape[-2]
    w = np.float32(2.0) * sigmoid_f32(inj / np.float32(hc))  # (..., hc)
    return (R32 + bo[..., None, :] * w[..., :, None]).astype(np.float32)


def hc_fused_write_read(
    R: np.ndarray,
    block_out: np.ndarray,
    prev_inject: np.ndarray,
    w_norm: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    w_inject: Optional[np.ndarray] = None,
    eps: float = 1e-6,
    bf16_act: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Fused residual write of previous block followed by HC read of next block."""
    R_mid = hc_write(R, block_out, prev_inject)
    mixed, next_inject = hc_read(R_mid, w_norm, w_down, w_up, w_inject, eps=eps, bf16_act=bf16_act)
    return R_mid, mixed, next_inject


def output_hc(
    R: np.ndarray,
    w_norm: np.ndarray,
    w_down: np.ndarray,
    w_up: np.ndarray,
    eps: float = 1e-6,
    bf16_act: bool = False,
) -> np.ndarray:
    """Final HC collapse before `lm_head` (`layer.cpp::lm_head_mix`)."""
    mixed, _ = hc_read(R, w_norm, w_down, w_up, w_inject=None, eps=eps, bf16_act=bf16_act)
    return mixed


# ---------------------------------------------------------------------------
# 3. GDN (Gated DeltaNet) — Strata `cuda/gdn.cu` + Chunked UT/WY Prefill
# ---------------------------------------------------------------------------
def gdn_conv_step(
    conv_state: np.ndarray,
    x: np.ndarray,
    kW: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-step causal depthwise conv1d (`gdn_conv_kernel`).

    - `conv_state`: `(C, d_conv - 1)` where column 0 is OLDEST, column `d_conv - 2` is most recent.
    - `x`: `(C,)` current step.
    - `kW`: `(C, d_conv)` where `kW[:, 0]` weights oldest state, `kW[:, d_conv - 1]` weights `x`.
    Returns `(out (C,), new_conv_state (C, d_conv - 1))`.
    """
    cs = np.asarray(conv_state, dtype=np.float32)
    x32 = np.asarray(x, dtype=np.float32)
    w = np.asarray(kW, dtype=np.float32)
    d_conv = w.shape[1]
    acc = np.sum(cs * w[:, :d_conv - 1], axis=1) + x32 * w[:, d_conv - 1]
    new_cs = np.empty_like(cs)
    if d_conv > 2:
        new_cs[:, :-1] = cs[:, 1:]
    new_cs[:, -1] = x32
    return acc.astype(np.float32), new_cs


def gdn_conv_seq(
    conv_state: np.ndarray,
    x_seq: np.ndarray,
    kW: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sequence causal depthwise conv1d over `[T, C]` matching repeated `gdn_conv_step`."""
    cs = np.asarray(conv_state, dtype=np.float32)
    xs = np.asarray(x_seq, dtype=np.float32)
    w = np.asarray(kW, dtype=np.float32)
    T, C = xs.shape
    d_conv = w.shape[1]
    # Build padded [d_conv - 1 + T, C]
    padded = np.concatenate([cs.T, xs], axis=0)  # (d_conv - 1 + T, C)
    out = np.zeros((T, C), dtype=np.float32)
    for tap in range(d_conv):
        out += padded[tap:tap + T] * w[:, tap][None, :]
    new_cs = padded[T:T + d_conv - 1].T.copy()
    return out, new_cs


def gdn_l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact `gdn_l2_kernel`: `x / sqrt(sum(x^2) + eps)` accumulated in float64 (NO `/cols`!)."""
    x32 = np.asarray(x, dtype=np.float32)
    x64 = x32.astype(np.float64)
    ssum = np.sum(x64 * x64, axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(ssum + float(eps))).astype(np.float32)
    return (x32 * inv).astype(np.float32)


def gdn_gate(alpha: np.ndarray, dt_bias: np.ndarray, ssm_a: np.ndarray) -> np.ndarray:
    """Exact `gdn_gate_kernel` (`elementwise.cu:46`): `softplus(alpha + dt_bias) * ssm_a`."""
    return (softplus_f32(np.asarray(alpha, dtype=np.float32) + np.asarray(dt_bias, dtype=np.float32))
            * np.asarray(ssm_a, dtype=np.float32)).astype(np.float32)


def gdn_step(
    state: np.ndarray,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    gate: np.ndarray,
    beta: np.ndarray,
    h_k: Optional[int] = None,
    h_v: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-step GDN recurrence (`gdn_step_kernel` verbatim):
    - **Modulo head pairing**: `src = h % h_k` for `h in 0..h_v-1`.
    - **DECAY BEFORE UPDATE**:
        `S_h = S_h * exp(gate[h])`
        `sk  = k[src] @ S_h`
        `d   = (v[h] - sk) * beta[h]`
        `S_h = S_h + outer(k[src], d)`
        `o[h] = q[src] @ S_h`
    Shapes:
      `state`: `(h_v, S, S)` float32 (axis 1 = K/Q dim, axis 2 = V dim)
      `q`, `k`: `(h_k, S)` float32 (caller applies L2-norm + `1/sqrt(S)` on `q` before calling)
      `v`: `(h_v, S)` float32
      `gate`, `beta`: `(h_v,)` float32 (`beta` already sigmoid-gated!)
    Returns `(o (h_v, S), new_state (h_v, S, S))`.
    """
    S_st = np.array(state, dtype=np.float32, copy=True)
    q32 = np.asarray(q, dtype=np.float32)
    k32 = np.asarray(k, dtype=np.float32)
    v32 = np.asarray(v, dtype=np.float32)
    g32 = np.asarray(gate, dtype=np.float32)
    b32 = np.asarray(beta, dtype=np.float32)

    hk = h_k if h_k is not None else q32.shape[0]
    hv = h_v if h_v is not None else v32.shape[0]
    S = q32.shape[1]
    o = np.empty((hv, S), dtype=np.float32)

    for h in range(hv):
        src = h % hk  # MODULO head pairing!
        dec = np.float32(math.exp(float(g32[h])))
        # 1. Decay BEFORE update
        S_st[h] *= dec
        # 2. Contract against k, compute delta
        sk = k32[src] @ S_st[h]
        delta = (v32[h] - sk) * b32[h]
        # 3. Rank-1 update
        S_st[h] += np.outer(k32[src], delta)
        # 4. Readout against q using updated state
        o[h] = q32[src] @ S_st[h]

    return o, S_st


def gdn_chunk_wy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    gate: np.ndarray,
    beta: np.ndarray,
    init_state: np.ndarray,
    h_k: Optional[int] = None,
    h_v: Optional[int] = None,
    chunk_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Chunked UT/WY parallel prefill for GDN — mathematically equivalent to repeated `gdn_step`.

    Shapes:
      `q`, `k`: `(T, h_k, S)` float32
      `v`: `(T, h_v, S)` float32
      `gate`, `beta`: `(T, h_v)` float32
      `init_state`: `(h_v, S, S)` float32
    Returns `(o (T, h_v, S), final_state (h_v, S, S))`.
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    g64 = np.asarray(gate, dtype=np.float64)
    b64 = np.asarray(beta, dtype=np.float64)
    S_st = np.array(init_state, dtype=np.float64, copy=True)

    T = q64.shape[0]
    hk = h_k if h_k is not None else q64.shape[1]
    hv = h_v if h_v is not None else v64.shape[1]
    S = q64.shape[2]
    out = np.empty((T, hv, S), dtype=np.float32)

    for t0 in range(0, T, chunk_size):
        t1 = min(T, t0 + chunk_size)
        L = t1 - t0
        tril_strict = np.tril(np.ones((L, L), dtype=bool), k=-1)
        tril_incl = np.tril(np.ones((L, L), dtype=bool), k=0)

        for h in range(hv):
            src = h % hk
            Q = q64[t0:t1, src, :]          # (L, S)
            K = k64[t0:t1, src, :]          # (L, S)
            V = v64[t0:t1, h, :]            # (L, S)
            g = g64[t0:t1, h]               # (L,)
            b = b64[t0:t1, h]               # (L,)

            G = np.cumsum(g)                # (L,)
            G_diff = np.where(tril_incl, G[:, None] - G[None, :], 0.0)
            exp_G_diff = np.exp(G_diff)
            exp_G = np.exp(G)               # (L,)

            # Strictly lower-triangular A_{t,s} = b_t * exp(G_t - G_s) * (k_t . k_s) for s < t
            KK = K @ K.T                    # (L, L)
            A = np.where(tril_strict, (b[:, None] * exp_G_diff) * KK, 0.0)
            I_plus_A = np.eye(L, dtype=np.float64) + A

            # Solve (I + A) W = diag(b * exp(G)) K and (I + A) U = diag(b) V
            # Forward substitution is exact since I + A is unit lower-triangular
            rhs_W = (b * exp_G)[:, None] * K
            rhs_U = b[:, None] * V
            W = np.linalg.solve(I_plus_A, rhs_W)  # (L, S)
            U = np.linalg.solve(I_plus_A, rhs_U)  # (L, S)

            # D = U - W @ S_0
            D = U - W @ S_st[h]                   # (L, S)

            # Outputs: O = (exp(G) * Q) @ S_0 + M @ D, where M_{t,s} = exp(G_t - G_s) * (q_t . k_s) (s <= t)
            M = np.where(tril_incl, exp_G_diff * (Q @ K.T), 0.0)
            O = (exp_G[:, None] * Q) @ S_st[h] + M @ D
            out[t0:t1, h, :] = O.astype(np.float32)

            # Final state: S_L = exp(G[-1]) * S_0 + sum_s exp(G[-1] - G_s) k_s d_s^T
            dec_tail = np.exp(G[-1] - G)          # (L,)
            S_st[h] = math.exp(G[-1]) * S_st[h] + (dec_tail[:, None] * K).T @ D

    return out, S_st.astype(np.float32)


def gdn_out_norm(o: np.ndarray, z: np.ndarray, ssm_norm: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Exact `gdn_out_norm_kernel`: `rms_norm(o, ssm_norm, eps) * sigmoid(z)` (SIGMOID, not SiLU!)."""
    o32 = np.asarray(o, dtype=np.float32)
    z32 = np.asarray(z, dtype=np.float32)
    w32 = np.asarray(ssm_norm, dtype=np.float32)
    o64 = o32.astype(np.float64)
    inv = (1.0 / np.sqrt(np.mean(o64 * o64, axis=-1, keepdims=True) + float(eps))).astype(np.float32)
    return (o32 * inv * w32 * sigmoid_f32(z32)).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. QSA (Sparse Attention, YaRN Partial NEOX RoPE, Indexer, k8v4 KV)
# ---------------------------------------------------------------------------
def _rope_yarn_corr_dim(n_rot: int, orig_ctx: float, beta: float, base: float) -> float:
    return float(n_rot) * math.log(float(orig_ctx) / (float(beta) * 2.0 * math.pi)) / (2.0 * math.log(float(base)))


def _rope_yarn_ramp(low: float, high: float, pair: int) -> float:
    denom = (high - low) if (high - low) > 0.001 else 0.001
    y = (float(pair) - low) / denom
    clamped = 0.0 if y < 0.0 else (1.0 if y > 1.0 else y)
    return 1.0 - clamped


def build_rope_yarn_table(
    n_rot: int,
    max_pos: int,
    theta: float = 1e7,
    scaling_type: Literal["none", "linear", "yarn"] = "none",
    factor: float = 1.0,
    orig_ctx: float = 262144.0,
    ext_factor: float = 1.0,
    attn_factor: float = 1.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build float32 `(max_pos, n_rot // 2)` cos/sin tables matching Strata `rope.cu` & `rope_scaling.hpp` verbatim.

    Under YaRN (`scaling_type="yarn"`, `factor=4.0`, `ext_factor=1.0`, `attn_factor=1.0`):
      `mscale = 1.0 + 0.1 * ln(4.0) = 1.138629436111989` (matches `ModelConfig.rope_yarn_mscale = 1.138629`).
    """
    half = n_rot // 2
    cos_tab = np.empty((max_pos, half), dtype=np.float32)
    sin_tab = np.empty((max_pos, half), dtype=np.float32)

    if scaling_type == "none":
        for p in range(max_pos):
            for i in range(half):
                inv = math.pow(float(theta), -2.0 * float(i) / float(n_rot))
                ang = float(p) * inv
                cos_tab[p, i] = np.float32(math.cos(ang))
                sin_tab[p, i] = np.float32(math.sin(ang))
        return cos_tab, sin_tab

    fs = 1.0 / float(factor)
    correct = (scaling_type == "yarn") and (ext_factor != 0.0)
    ms = float(attn_factor) * (1.0 + 0.1 * math.log(1.0 / fs)) if correct else float(attn_factor)
    start = math.floor(_rope_yarn_corr_dim(n_rot, orig_ctx, beta_fast, theta))
    end = math.ceil(_rope_yarn_corr_dim(n_rot, orig_ctx, beta_slow, theta))
    cd0 = max(0.0, float(start))
    cd1 = min(float(n_rot - 1), float(end))

    for p in range(max_pos):
        for i in range(half):
            inv = math.pow(float(theta), -2.0 * float(i) / float(n_rot))
            extrap = float(p) * inv
            interp = fs * extrap
            if correct:
                ramp = _rope_yarn_ramp(cd0, cd1, i) * float(ext_factor)
                ang = interp * (1.0 - ramp) + extrap * ramp
            else:
                ang = interp
            cos_tab[p, i] = np.float32(math.cos(ang) * ms)
            sin_tab[p, i] = np.float32(math.sin(ang) * ms)
    return cos_tab, sin_tab


def qsa_rope_yarn(
    x: np.ndarray,
    pos: Union[int, np.ndarray],
    cos_tab: np.ndarray,
    sin_tab: np.ndarray,
    n_rot: int = 64,
) -> np.ndarray:
    """Partial NEOX RoPE (`rope.cu` verbatim): rotates `(i, i + n_rot//2)` on first `n_rot` dims; tail untouched."""
    x32 = np.asarray(x, dtype=np.float32)
    out = x32.copy()
    half = n_rot // 2
    if isinstance(pos, (int, np.integer)):
        c = cos_tab[int(pos)]  # (half,)
        s = sin_tab[int(pos)]
    else:
        pos_arr = np.asarray(pos, dtype=np.int64)
        c = cos_tab[pos_arr]
        s = sin_tab[pos_arr]
        while c.ndim < x32.ndim:
            c = c[..., None, :]
            s = s[..., None, :]
    a = x32[..., :half]
    b = x32[..., half:n_rot]
    out[..., :half] = a * c - b * s
    out[..., half:n_rot] = a * s + b * c
    return out


def qsa_split_q_gate(q_full: np.ndarray, n_head: int, head_dim: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split fused `attn_q` projection `[..., n_head * 2 * head_dim]` -> `(q, gate)` of shape `[..., n_head, head_dim]`.

    Contract verified against `Strata-v0.2.23-kopt/engine/src/core/layer.cpp:1267` and `cuda/qsa.cu:526`:
    `q_full` is PER-HEAD INTERLEAVED as `[..., n_head, 2, head_dim]` where slice 0 is Q and slice 1 is gate.
    """
    lead = q_full.shape[:-1]
    reshaped = np.asarray(q_full, dtype=np.float32).reshape(lead + (n_head, 2, head_dim))
    return reshaped[..., 0, :].copy(), reshaped[..., 1, :].copy()


@dataclass
class QsaIndexerState:
    """Per-layer QSA indexer cache (raw tail, spare/dead key, pooled rotated block keys)."""
    idx_dim: int
    idx_block: int
    max_blocks: int
    tail: np.ndarray = field(init=False)       # (idx_block - 1, idx_dim) float32
    dead: np.ndarray = field(init=False)       # (idx_dim,) float32
    pooled: np.ndarray = field(init=False)     # (max_blocks, idx_dim) float32
    n_kv: int = 0

    def __post_init__(self) -> None:
        self.tail = np.zeros((self.idx_block - 1, self.idx_dim), dtype=np.float32)
        self.dead = np.zeros((self.idx_dim,), dtype=np.float32)
        self.pooled = np.zeros((self.max_blocks, self.idx_dim), dtype=np.float32)


def qsa_indexer_pool(
    state: QsaIndexerState,
    raw_k: np.ndarray,
    pos: int,
    w_k_norm: np.ndarray,
    cos_tab: np.ndarray,
    sin_tab: np.ndarray,
    n_rot: int = 64,
    eps: float = 1e-6,
    pos_base: int = 0,
) -> None:
    """Exact `indexer_key_append_kernel` (`cuda/qsa.cu` verbatim, float64 pooling + exact spare key).

    - `pos == 0`: `dead = rms_norm_f64(raw_k) * w_k_norm`, rotated at position 0 (first `n_rot` dims *= `cos_tab[0]`).
    - `slot = pos % r`: if `slot < r - 1`, store `raw_k` into `state.tail[slot]`.
    - When `slot == r - 1`: compute float64 mean of `[tail[0..r-2], raw_k]`, float64 RMSNorm * `w_k_norm`,
      write to `pooled[b]` (`b = pos // r`), move `dead` to `pooled[b + 1]`, and apply partial NEOX RoPE
      at block's FIRST cell position `pos_base + b * r`.
    """
    r = state.idx_block
    idx_dim = state.idx_dim
    raw = np.asarray(raw_k, dtype=np.float32).reshape(idx_dim)
    wn = np.asarray(w_k_norm, dtype=np.float64).reshape(idx_dim)
    half = n_rot // 2
    slot = pos % r

    if slot < r - 1:
        state.tail[slot] = raw

    if pos == 0:
        p = raw.astype(np.float64)
        ss = 0.0
        for i in range(idx_dim):
            ss += float(p[i]) * float(p[i])
        inv = 1.0 / math.sqrt(ss / float(idx_dim) + float(eps))
        y = (p * inv * wn).astype(np.float32)
        # Position 0 rotation: sin(0) == 0, cos_tab[0] carries YaRN mscale if scaled
        y[:half] *= cos_tab[0]
        y[half:n_rot] *= cos_tab[0]
        state.dead[:] = y
        state.pooled[0] = y

    state.n_kv = max(state.n_kv, pos + 1)
    if slot != r - 1:
        return

    # Mean of r raw keys in float64, cell order
    m = np.zeros(idx_dim, dtype=np.float64)
    for j in range(r - 1):
        m += state.tail[j].astype(np.float64)
    m += raw.astype(np.float64)
    m /= float(r)

    ss = 0.0
    for i in range(idx_dim):
        ss += float(m[i]) * float(m[i])
    inv = 1.0 / math.sqrt(ss / float(idx_dim) + float(eps))
    row = (m * inv * wn).astype(np.float32)

    b = pos // r
    row = qsa_rope_yarn(row, pos_base + b * r, cos_tab, sin_tab, n_rot=n_rot)
    state.pooled[b] = row
    if b + 1 < state.max_blocks:
        state.pooled[b + 1] = state.dead


def qsa_selection_width(n_kv: int, idx_top_k: int = 2048, idx_block: int = 4) -> int:
    """Exact `qsa_selection_width` (`qsa.hpp:137`): `min(n_kv, idx_top_k + idx_block - 1)`."""
    return min(int(n_kv), int(idx_top_k) + int(idx_block) - 1)


def qsa_block_scores(
    pooled: np.ndarray,
    dead: np.ndarray,
    q_idx: np.ndarray,
    n_kv: int,
    idx_block: int = 4,
    bias: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact QSA indexer block scoring (`qsa.cu::qsa_index_kernel` / `qsa_select.cu::block_scores_kernel`).

    - Completed blocks `b in 0..n_bid-1` use `pooled[b]`; incomplete tail `b == n_bid` uses `dead`.
    - `score[b] = sum_{h} relu(dot(key, q_idx[h]))` (no softmax, no `1/sqrt(d)`).
    - If `b == n_bid` and `n_kv % idx_block != 0`, adds `+1e9` so tail cells are always selected.
    Returns `(block_scores [n_bid + 1], cell_scores [n_kv])` float32.
    """
    n_bid = n_kv // idx_block
    q64 = np.asarray(q_idx, dtype=np.float64)  # (idx_q_heads, idx_dim)
    n_blocks = n_bid + 1
    block_scores = np.zeros(n_blocks, dtype=np.float32)
    cell_scores = np.empty(n_kv, dtype=np.float32)

    for b in range(n_blocks):
        key = dead if b == n_bid else pooled[b]
        dots = q64 @ np.asarray(key, dtype=np.float64)
        sc = float(np.sum(np.maximum(dots, 0.0)))
        if bias is not None and b < len(bias):
            sc += float(bias[b])
        sc32 = np.float32(sc)
        if b == n_bid and (n_kv % idx_block) != 0:
            sc32 = np.float32(float(sc32) + 1e9)
        block_scores[b] = sc32
        lo = b * idx_block
        hi = n_kv if b == n_bid else min(lo + idx_block, n_kv)
        if lo < hi:
            cell_scores[lo:hi] = sc32

    return block_scores, cell_scores


def _order_key_f32(scores: np.ndarray) -> np.ndarray:
    """Exact `qsa.cu::order_key`: total unsigned order over float32 (-0.0 == +0.0, NaN -> 0)."""
    v = np.asarray(scores, dtype=np.float32) + np.float32(0.0)
    is_nan = np.isnan(v)
    bits = v.view(np.uint32)
    neg = (bits & np.uint32(0x80000000)) != 0
    key = np.where(neg, ~bits, bits | np.uint32(0x80000000))
    return np.where(is_nan, np.uint32(0), key)


def qsa_topk(
    cell_scores: np.ndarray,
    n_kv: int,
    idx_top_k: int = 2048,
    idx_block: int = 4,
) -> np.ndarray:
    """Exact `topk_512` (`qsa.cu`) / `block_topk` (`qsa_select.cu`):
    selects `width = min(n_kv, idx_top_k + idx_block - 1)` cells by `(score desc, index asc)`
    and returns selected cell IDs in **ascending index order** (int32).
    """
    width = qsa_selection_width(n_kv, idx_top_k=idx_top_k, idx_block=idx_block)
    if width <= 0:
        return np.empty((0,), dtype=np.int32)
    if n_kv <= width:
        return np.arange(n_kv, dtype=np.int32)
    keys = _order_key_f32(cell_scores[:n_kv])
    indices = np.arange(n_kv, dtype=np.int64)
    # Sort by (-key, +index): since key is uint32, invert (~key) for ascending sort == descending key
    inv_keys = (~keys).astype(np.uint64)
    order = np.lexsort((indices, inv_keys))[:width]
    return np.sort(order.astype(np.int32))


def kv_quantize_k8v4(
    k: np.ndarray,
    v: np.ndarray,
    fwht_rot: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize K (int8 group-64 per `kv_q8.cu`) and V (`Q4_0` group-32 per `kv_q4.cu`).

    Args:
      k, v: `(..., head_dim)` float32 (head_dim divisible by 64).
      fwht_rot: if True, applies orthonormal FWHT along `head_dim` before quantization.
    Returns:
      `(k_q int8 [..., head_dim], k_scale fp16 [..., head_dim//64], v_q4 uint8 [..., head_dim//32 * 18])`.
    """
    k32 = np.asarray(k, dtype=np.float32)
    v32 = np.asarray(v, dtype=np.float32)
    hd = k32.shape[-1]
    if fwht_rot:
        k32 = fwht(k32, block=hd)
        v32 = fwht(v32, block=hd)

    # K: symmetric int8 group-64, quantizing against stored fp16 scale (`kv_q8.cu:55-58`)
    lead = k32.shape[:-1]
    k_grp = k32.reshape(lead + (hd // 64, 64))
    amax = np.max(np.abs(k_grp), axis=-1)
    k_scale = (amax / np.float32(127.0)).astype(np.float16)
    sf = k_scale.astype(np.float32)
    inv_sf = np.where(sf > 0.0, np.float32(1.0) / sf, np.float32(0.0))
    k_q = np.clip(np.rint(k_grp * inv_sf[..., None]), -127, 127).astype(np.int8).reshape(k32.shape)

    # V: Q4_0 group-32 (`kv_q4.cu`)
    v_q4 = quantize_q4_0(v32)
    return k_q, k_scale, v_q4


def kv_dequantize_k8v4(
    k_q: np.ndarray,
    k_scale: np.ndarray,
    v_q4: np.ndarray,
    head_dim: int,
    fwht_rot: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dequantize `k8v4` KV back to float32."""
    lead = k_q.shape[:-1]
    k_grp = k_q.reshape(lead + (head_dim // 64, 64)).astype(np.float32)
    k_out = (k_grp * k_scale.astype(np.float32)[..., None]).reshape(lead + (head_dim,))
    v_out = dequant_q4_0(v_q4, shape=lead + (head_dim,))
    if fwht_rot:
        k_out = fwht(k_out, block=head_dim)
        v_out = fwht(v_out, block=head_dim)
    return k_out, v_out


def qsa_sparse_attn(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    selected_ids: np.ndarray,
    n_head: Optional[int] = None,
    n_head_kv: Optional[int] = None,
    gate: Optional[np.ndarray] = None,
    codec: Literal["fp32", "fp16", "k8v4"] = "fp32",
    kv_fwht_rot: bool = False,
) -> np.ndarray:
    """Exact QSA sparse attention (`qsa_attend_kernel` + optional `qsa_gate_apply_kernel`).

    Shapes:
      `q`: `(n_head, head_dim)` float32 (already normed & RoPE'd)
      `k_cache`, `v_cache`: `(n_kv, n_head_kv, head_dim)` float32 (or `k8v4` dequantized inside if `codec=="k8v4"`)
      `selected_ids`: `(n_ids,)` int32
      `gate`: optional `(n_head, head_dim)` float32 (second half of per-head `[Q_h, gate_h]`)
    Returns `(n_head, head_dim)` float32.
    """
    q32 = np.asarray(q, dtype=np.float32)
    nh = n_head if n_head is not None else q32.shape[0]
    hd = q32.shape[1]
    nkv_h = n_head_kv if n_head_kv is not None else k_cache.shape[1]
    assert nh % nkv_h == 0
    group_size = nh // nkv_h

    ids = np.asarray(selected_ids, dtype=np.int64).reshape(-1)
    if ids.size == 0:
        return np.zeros((nh, hd), dtype=np.float32)

    ks = np.asarray(k_cache[ids], dtype=np.float32)  # (n_ids, n_head_kv, hd)
    vs = np.asarray(v_cache[ids], dtype=np.float32)
    if codec == "fp16":
        ks = ks.astype(np.float16).astype(np.float32)
        vs = vs.astype(np.float16).astype(np.float32)
    elif codec == "k8v4":
        kq, ksc, vq4 = kv_quantize_k8v4(ks, vs, fwht_rot=kv_fwht_rot)
        ks, vs = kv_dequantize_k8v4(kq, ksc, vq4, head_dim=hd, fwht_rot=kv_fwht_rot)

    scale = np.float32(1.0 / math.sqrt(float(hd)))
    out = np.empty((nh, hd), dtype=np.float32)
    for h in range(nh):
        kv_h = h // group_size  # ops.cpp L8729: iv2 = iq2 / rv2
        scores = (ks[:, kv_h, :] @ q32[h]) * scale
        mx = np.max(scores)
        ex = np.exp(scores - mx)
        w = ex / np.sum(ex)
        out[h] = w @ vs[:, kv_h, :]

    if gate is not None:
        g64 = np.asarray(gate, dtype=np.float64).reshape(nh, hd)
        sig = 1.0 / (1.0 + np.exp(-g64))
        out = (out.astype(np.float64) * sig).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 5. PLE (Per-Layer Embedding Layer 1) — Strata `cuda/ple.cu`
# ---------------------------------------------------------------------------
def ple_layer_forward(
    emb: np.ndarray,
    hidden: np.ndarray,
    hist: np.ndarray,
    w_key: np.ndarray,
    w_value: np.ndarray,
    w_norm_key: np.ndarray,
    w_norm_query: np.ndarray,
    w_norm_conv: np.ndarray,
    w_conv1d: np.ndarray,
    eps: float = 1e-6,
    dilation: int = 3,
    return_intermediates: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]]:
    """Exact Layer-1 PLE block (`Strata-v0.2.23-kopt/engine/src/kernels/cuda/ple.cu` verbatim).

    Key verified contracts:
    - `normalized = grouped_rms_norm(gated, w_norm_conv)` IS the conv input AND what advances `hist`!
    - Gate: `s[c] = dot(key[c], query[c]) / sqrt(n_embd)`, `gate[c] = sigmoid(sgn(s[c]) * sqrt(max(|s[c]|, 1e-6)))`.
    - Dilated 4-tap depthwise causal conv1d (`kern=4, dil=3, nhist=9`): taps read rows `0, 3, 6` of `hist`
      and row `9 = normalized`, followed by SiLU.
    - `result = hidden + gated + conv`.

    Shapes:
      `emb`: `(n_embd,)` float32 (concatenated 16 x 160 PLE lookup)
      `hidden`: `(hc, n_embd)` float32 (residual streams `R` entering Layer 1)
      `hist`: `(hc * n_embd, nhist)` float32 (row-fastest per channel, `hist[:, 0]` oldest, `hist[:, -1]` newest)
      `w_key`: `(hc * n_embd, n_embd)`, `w_value`: `(n_embd, n_embd)`
      `w_norm_*`: `(hc * n_embd,)` or `(hc, n_embd)`
      `w_conv1d`: `(hc * n_embd, kern)` (GGML `[kern, hc_dim]` -> row-major `(hc_dim, kern)`)
    """
    e32 = np.asarray(emb, dtype=np.float32).reshape(-1)
    h32 = np.asarray(hidden, dtype=np.float32)
    hc, n_embd = h32.shape
    hc_dim = hc * n_embd
    hist32 = np.asarray(hist, dtype=np.float32).reshape(hc_dim, -1)
    nhist = hist32.shape[1]
    kW = np.asarray(w_conv1d, dtype=np.float32).reshape(hc_dim, -1)
    kern = kW.shape[1]
    assert nhist == (kern - 1) * dilation, f"Expected nhist={(kern - 1) * dilation}, got {nhist}"

    # 1. key & query grouped RMSNorm
    key_raw = (e32 @ np.asarray(w_key, dtype=np.float32).T).reshape(hc, n_embd)
    key = rms_norm(key_raw, np.asarray(w_norm_key, dtype=np.float32).reshape(hc, n_embd), eps=eps)
    query = rms_norm(h32, np.asarray(w_norm_query, dtype=np.float32).reshape(hc, n_embd), eps=eps)

    # 2. value projection
    value = (e32 @ np.asarray(w_value, dtype=np.float32).T).astype(np.float32)

    # 3. signed-sqrt sigmoid gate per stream
    inv_sqrt_n = np.float32(1.0 / math.sqrt(float(n_embd)))
    gate = np.empty((hc,), dtype=np.float32)
    for c in range(hc):
        dot = float(np.sum((key[c] * query[c]).astype(np.float64)))
        s = np.float32(dot) * inv_sqrt_n
        mag = math.sqrt(max(abs(float(s)), 1e-6))
        sgn = 1.0 if s > 0.0 else (-1.0 if s < 0.0 else 0.0)
        gate[c] = np.float32(1.0 / (1.0 + math.exp(-(sgn * mag))))

    # 4. broadcast gated = value * gate[c]
    gated = (value[None, :] * gate[:, None]).astype(np.float32)  # (hc, n_embd)

    # 5. normalized = grouped_rms_norm(gated, w_norm_conv) -> conv input!
    normalized = rms_norm(gated, np.asarray(w_norm_conv, dtype=np.float32).reshape(hc, n_embd), eps=eps)
    norm_flat = normalized.reshape(hc_dim)

    # 6. dilated causal 4-tap depthwise conv1d + SiLU
    conv_acc = np.zeros(hc_dim, dtype=np.float32)
    for k in range(kern):
        row = nhist - (kern - 1 - k) * dilation
        v_tap = norm_flat if row == nhist else hist32[:, row]
        conv_acc += kW[:, k] * v_tap
    conv = silu_f32(conv_acc).reshape(hc, n_embd)

    # 7. residual add: hidden + gated + conv
    result = (h32 + gated + conv).astype(np.float32)

    # 8. advance history with `normalized`
    new_hist = np.empty_like(hist32)
    if nhist > 1:
        new_hist[:, :-1] = hist32[:, 1:]
    new_hist[:, -1] = norm_flat

    if return_intermediates:
        return result, new_hist, {
            "key": key,
            "query": query,
            "value": value,
            "gate": gate,
            "gated": gated,
            "normalized": normalized,
            "conv": conv,
        }
    return result, new_hist


# ---------------------------------------------------------------------------
# 6. MoE (Router Top-K + Hadamard TQ2_T / F32 Experts + Shared Expert)
# ---------------------------------------------------------------------------
def moe_router(
    x: np.ndarray,
    w_router: np.ndarray,
    top_k: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact `router_top10.cu`:
    - `logits = x @ w_router.T`
    - `p = softmax(logits)` in float64 over ALL experts
    - stable descending top-k (ties break by ascending index)
    - `w = p[ids] / max(sum(p[ids]), 2^-14)`
    Returns `(ids int32 [..., top_k], weights float32 [..., top_k])`.
    """
    x32 = np.asarray(x, dtype=np.float32)
    w32 = np.asarray(w_router, dtype=np.float32)
    logits = (x32 @ w32.T).astype(np.float64)
    lead = logits.shape[:-1]
    n_expert = logits.shape[-1]
    flat = logits.reshape(-1, n_expert)
    n_tok = flat.shape[0]
    ids_out = np.empty((n_tok, top_k), dtype=np.int32)
    w_out = np.empty((n_tok, top_k), dtype=np.float32)
    clamp_min = 2.0 ** -14

    idx_arr = np.arange(n_expert, dtype=np.int64)
    for t in range(n_tok):
        row = flat[t]
        mx = float(np.max(row))
        ex = np.exp(row - mx)
        p = ex / float(np.sum(ex))
        order = np.lexsort((idx_arr, -p))[:top_k]
        w_sel = p[order]
        s = max(float(np.sum(w_sel)), clamp_min)
        ids_out[t] = order.astype(np.int32)
        w_out[t] = (w_sel / s).astype(np.float32)

    return ids_out.reshape(lead + (top_k,)), w_out.reshape(lead + (top_k,))


def shared_expert_forward(
    x: np.ndarray,
    w_gate_shexp: np.ndarray,
    w_up_shexp: np.ndarray,
    w_down_shexp: np.ndarray,
    w_gate_inp_shexp: np.ndarray,
) -> np.ndarray:
    """Exact `shared_expert.cu`:
    `h = silu(x @ gate.T) * (x @ up.T); y = (h @ down.T) * sigmoid(x @ gate_inp_shexp)` (SiLU on GATE!).
    """
    x32 = np.asarray(x, dtype=np.float32)
    g = x32 @ np.asarray(w_gate_shexp, dtype=np.float32).T
    u = x32 @ np.asarray(w_up_shexp, dtype=np.float32).T
    h = silu_f64(g) * u
    y = h @ np.asarray(w_down_shexp, dtype=np.float32).T
    scalar_gate = sigmoid_f64(x32 @ np.asarray(w_gate_inp_shexp, dtype=np.float32))
    return (y * scalar_gate[..., None]).astype(np.float32)


def moe_forward(
    x: np.ndarray,
    w_router: np.ndarray,
    expert_gate: np.ndarray,
    expert_up: np.ndarray,
    expert_down: np.ndarray,
    w_gate_shexp: np.ndarray,
    w_up_shexp: np.ndarray,
    w_down_shexp: np.ndarray,
    w_gate_inp_shexp: np.ndarray,
    top_k: int = 10,
    hadamard_block: int = 0,
    signs_embd: Optional[np.ndarray] = None,
    signs_ff: Optional[np.ndarray] = None,
    tq2_t_mode: Optional[Literal["i8", "f16"]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact MoE layer: router top-k + routed experts (F32 or TQ2_T, optional Hadamard folding) + shared expert.

    If `tq2_t_mode` is set (`"i8"` or `"f16"`), `expert_gate`/`expert_up`/`expert_down` are raw uint8
    `TQ2_T` byte arrays of shapes `[n_expert, n_ff, (n_embd//128)*34]` and `[n_expert, n_embd, (n_ff//128)*34]`.
    Otherwise they are float32 arrays `[n_expert, n_ff, n_embd]` and `[n_expert, n_embd, n_ff]`.
    Returns `(out, ids, weights)`.
    """
    x32 = np.asarray(x, dtype=np.float32)
    is_1d = x32.ndim == 1
    x2d = x32[None, :] if is_1d else x32.reshape(-1, x32.shape[-1])
    T, D = x2d.shape

    ids, weights = moe_router(x2d, w_router, top_k=top_k)
    x_in = hadamard_rotate(x2d, block=hadamard_block, signs=signs_embd) if hadamard_block > 0 else x2d

    routed = np.zeros((T, D), dtype=np.float32)
    for t in range(T):
        xt = x_in[t]
        acc = np.zeros(D, dtype=np.float64)
        for k_i in range(top_k):
            e = int(ids[t, k_i])
            w_e = float(weights[t, k_i])
            if tq2_t_mode is not None:
                wg = tq2_t_dequant(expert_gate[e], mode=tq2_t_mode)
                wu = tq2_t_dequant(expert_up[e], mode=tq2_t_mode)
                wd = tq2_t_dequant(expert_down[e], mode=tq2_t_mode)
            else:
                wg = expert_gate[e]
                wu = expert_up[e]
                wd = expert_down[e]
            h = silu_f64(xt @ wg.T) * (xt @ wu.T)
            if hadamard_block > 0:
                h = hadamard_rotate(h, block=hadamard_block, signs=signs_ff)
            ye = h @ wd.T
            acc += w_e * ye.astype(np.float64)
        routed[t] = acc.astype(np.float32)

    sh = shared_expert_forward(x2d, w_gate_shexp, w_up_shexp, w_down_shexp, w_gate_inp_shexp)
    out = (routed + sh).astype(np.float32)
    if is_1d:
        return out[0], ids[0], weights[0]
    return out.reshape(x32.shape), ids.reshape(x32.shape[:-1] + (top_k,)), weights.reshape(x32.shape[:-1] + (top_k,))


# ---------------------------------------------------------------------------
# 7. Full Scaled-Architecture Reference Model (TP=1 and TP=2 Equivalence Proof)
# ---------------------------------------------------------------------------
def scaled_test_config() -> ModelConfig:
    """Scaled-down Qwen3.8-Flash-Next config preserving ALL architectural contracts & ratios:
    - 8 layers, qsa_interval=4 (QSA on layers 3, 7; GDN on layers 0, 1, 2, 4, 5, 6)
    - PLE on layer 1 (16 heads x 16 dim = 256 == n_embd, conv_kernel=4, dilation=3, hist=9)
    - HC=4 streams, hc_lr=64 (TP=2: 32/card)
    - GDN: S=32, h_k=4, h_v=12 (exact 3:1 modulo pairing -> TP=2: K[0..1]+V[0,1,4,5,8,9] vs K[2..3]+V[2,3,6,7,10,11])
    - QSA: n_head=8, n_head_kv=2, head_dim=64, n_rot=16, idx_q_heads=4, idx_key_dim=32, idx_block=4, idx_top_k=8
    - MoE: n_expert=16, n_expert_used=4, n_ff=128, n_ff_shexp=128, had_block=128 (real 128-elem FWHT!)
    - Vocab: 256 (TP=2: 128/card)
    """
    return ModelConfig(
        n_embd=256,
        n_layers=8,
        qsa_interval=4,
        n_vocab=256,
        rms_eps=1e-6,
        ssm_state_size=32,
        ssm_k_heads=4,
        ssm_v_heads=12,
        ssm_d_conv=4,
        ssm_conv_channels=2 * 4 * 32 + 12 * 32,  # 640
        ssm_value_dim=12 * 32,                   # 384
        n_head=8,
        n_head_kv=2,
        head_dim=64,
        n_rot=16,
        rope_theta=1e7,
        train_context=262144,
        rope_yarn_factor=4.0,
        rope_yarn_mscale=1.138629,
        idx_q_heads=4,
        idx_key_dim=32,
        idx_block=4,
        idx_top_k=8,
        hc=4,
        hc_lr=64,
        n_expert=16,
        n_expert_used=4,
        n_ff=128,
        n_ff_shexp=128,
        had_block=128,
        ple_layer=1,
        ple_ngram_size=3,
        ple_heads_per_ngram=8,
        ple_n_heads=16,
        ple_head_dim=16,
        ple_conv_kernel=4,
        ple_conv_dilation=3,
        ple_hist_rows=9,
        ple_eos_token_id=255,
        ple_table_rows=1024,
        ple_row_bytes_iq4nl=90,
    )


@dataclass
class ReferenceModelState:
    """Mutable per-sequence state (GDN states, QSA KV + indexer caches, PLE conv history + token window)."""
    gdn_states: Dict[int, np.ndarray]        # layer -> (h_v_local, S, S)
    gdn_conv_states: Dict[int, np.ndarray]   # layer -> (C_local, d_conv - 1)
    qsa_k_cache: Dict[int, np.ndarray]       # layer -> (max_seq, n_head_kv_local, head_dim)
    qsa_v_cache: Dict[int, np.ndarray]       # layer -> (max_seq, n_head_kv_local, head_dim)
    qsa_indexer: Dict[int, QsaIndexerState]  # layer -> QsaIndexerState
    ple_hist: np.ndarray                     # (hc_dim, ple_hist_rows)
    ple_prev_tokens: List[int]               # last (ngram_size - 1) tokens, oldest first
    pos: int = 0


def _rand_weight(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


class ReferenceFlashNextModel:
    """Full-architecture configurable TP=1 reference model supporting both chunked prefill and token decode."""

    def __init__(
        self,
        cfg: Optional[ModelConfig] = None,
        seed: int = 42,
        max_seq: int = 128,
        use_hadamard: bool = True,
        rope_scaling: Literal["none", "yarn"] = "yarn",
    ):
        self.cfg = cfg or scaled_test_config()
        self.max_seq = max_seq
        self.use_hadamard = use_hadamard
        self.rope_scaling = rope_scaling
        rng = np.random.default_rng(seed)

        c = self.cfg
        self.cos_tab, self.sin_tab = build_rope_yarn_table(
            n_rot=c.n_rot,
            max_pos=max_seq,
            theta=c.rope_theta,
            scaling_type=rope_scaling,
            factor=c.rope_yarn_factor if rope_scaling == "yarn" else 1.0,
            orig_ctx=float(c.train_context),
        )

        # Hadamard signs (real block=128)
        self.had_block = c.had_block if use_hadamard else 0
        self.signs_embd = rng.choice([-1.0, 1.0], size=c.n_embd).astype(np.float32) if use_hadamard else None
        self.signs_ff = rng.choice([-1.0, 1.0], size=c.n_ff).astype(np.float32) if use_hadamard else None

        # Scaled PLE hash constants fitting ple_table_rows
        per_head = c.ple_table_rows // c.ple_n_heads
        self.ple_consts = PleConsts(
            vocab=tuple(per_head for _ in range(c.ple_n_heads)),
            offset=tuple(h * per_head for h in range(c.ple_n_heads)),
            eos_token_id=c.ple_eos_token_id,
            ngram_size=c.ple_ngram_size,
            heads_per_ngram=c.ple_heads_per_ngram,
        )
        self.ple_table = _rand_weight(rng, (c.ple_table_rows, c.ple_head_dim), 0.1)

        # Global weights
        self.token_embd = _rand_weight(rng, (c.n_vocab, c.n_embd), 0.2)
        self.lm_head = _rand_weight(rng, (c.n_vocab, c.n_embd), 0.05)
        self.output_hc = {
            "norm": np.ones(c.hc_dim, dtype=np.float32) + _rand_weight(rng, (c.hc_dim,), 0.02),
            "down": _rand_weight(rng, (c.hc_lr, c.hc_dim), 0.04),
            "up": _rand_weight(rng, (c.hc_dim, c.hc_lr), 0.04),
        }

        # Layer weights
        self.layers: List[Dict[str, Any]] = []
        for l in range(c.n_layers):
            lw: Dict[str, Any] = {
                "hc_attn_norm": np.ones(c.hc_dim, dtype=np.float32) + _rand_weight(rng, (c.hc_dim,), 0.02),
                "hc_attn_down": _rand_weight(rng, (c.hc_lr, c.hc_dim), 0.04),
                "hc_attn_up": _rand_weight(rng, (c.hc_dim, c.hc_lr), 0.04),
                "hc_attn_inject": _rand_weight(rng, (c.hc, c.hc_dim), 0.04),
                "hc_ffn_norm": np.ones(c.hc_dim, dtype=np.float32) + _rand_weight(rng, (c.hc_dim,), 0.02),
                "hc_ffn_down": _rand_weight(rng, (c.hc_lr, c.hc_dim), 0.04),
                "hc_ffn_up": _rand_weight(rng, (c.hc_dim, c.hc_lr), 0.04),
                "hc_ffn_inject": _rand_weight(rng, (c.hc, c.hc_dim), 0.04),
            }
            if l == c.ple_layer:
                lw["ple_key"] = _rand_weight(rng, (c.hc_dim, c.n_embd), 0.05)
                lw["ple_value"] = _rand_weight(rng, (c.n_embd, c.n_embd), 0.05)
                lw["ple_norm_key"] = np.ones(c.hc_dim, dtype=np.float32)
                lw["ple_norm_query"] = np.ones(c.hc_dim, dtype=np.float32)
                lw["ple_norm_conv"] = np.ones(c.hc_dim, dtype=np.float32)
                lw["ple_conv1d"] = _rand_weight(rng, (c.hc_dim, c.ple_conv_kernel), 0.1)

            if c.is_qsa(l):
                lw["attn_q"] = _rand_weight(rng, (c.n_head * 2 * c.head_dim, c.n_embd), 0.05)
                lw["attn_k"] = _rand_weight(rng, (c.n_head_kv * c.head_dim, c.n_embd), 0.05)
                lw["attn_v"] = _rand_weight(rng, (c.n_head_kv * c.head_dim, c.n_embd), 0.05)
                lw["attn_output"] = _rand_weight(rng, (c.n_embd, c.n_head * c.head_dim), 0.05)
                lw["attn_q_norm"] = np.ones(c.head_dim, dtype=np.float32) + _rand_weight(rng, (c.head_dim,), 0.02)
                lw["attn_k_norm"] = np.ones(c.head_dim, dtype=np.float32) + _rand_weight(rng, (c.head_dim,), 0.02)
                lw["idx_k_proj"] = _rand_weight(rng, (c.idx_key_dim, c.n_embd), 0.05)
                lw["idx_q_proj"] = _rand_weight(rng, (c.idx_q_heads * c.idx_key_dim, c.n_embd), 0.05)
                lw["idx_k_norm"] = np.ones(c.idx_key_dim, dtype=np.float32)
                lw["idx_q_norm"] = np.ones(c.idx_key_dim, dtype=np.float32)
            else:
                lw["attn_qkv"] = _rand_weight(rng, (c.ssm_conv_channels, c.n_embd), 0.05)
                lw["attn_gate"] = _rand_weight(rng, (c.ssm_value_dim, c.n_embd), 0.05)
                lw["ssm_conv1d"] = _rand_weight(rng, (c.ssm_conv_channels, c.ssm_d_conv), 0.15)
                lw["ssm_alpha"] = _rand_weight(rng, (c.ssm_v_heads, c.n_embd), 0.05)
                lw["ssm_beta"] = _rand_weight(rng, (c.ssm_v_heads, c.n_embd), 0.05)
                lw["ssm_dt_bias"] = _rand_weight(rng, (c.ssm_v_heads,), 0.2)
                # Negative ssm_a ensures decay exp(softplus(...) * ssm_a) in (0, 1]
                lw["ssm_a"] = -np.abs(_rand_weight(rng, (c.ssm_v_heads,), 0.3) + np.float32(0.2))
                lw["ssm_norm"] = np.ones(c.ssm_state_size, dtype=np.float32) + _rand_weight(rng, (c.ssm_state_size,), 0.02)
                lw["ssm_out"] = _rand_weight(rng, (c.n_embd, c.ssm_value_dim), 0.05)

            # MoE (store Hadamard-folded weights if use_hadamard=True)
            lw["router"] = _rand_weight(rng, (c.n_expert, c.n_embd), 0.08)
            eg = _rand_weight(rng, (c.n_expert, c.n_ff, c.n_embd), 0.05)
            eu = _rand_weight(rng, (c.n_expert, c.n_ff, c.n_embd), 0.05)
            ed = _rand_weight(rng, (c.n_expert, c.n_embd, c.n_ff), 0.05)
            if use_hadamard:
                eg = hadamard_rotate(eg, block=c.had_block, signs=self.signs_embd)
                eu = hadamard_rotate(eu, block=c.had_block, signs=self.signs_embd)
                ed = hadamard_rotate(ed, block=c.had_block, signs=self.signs_ff)
            lw["exp_gate"] = eg
            lw["exp_up"] = eu
            lw["exp_down"] = ed
            lw["sh_gate"] = _rand_weight(rng, (c.n_ff_shexp, c.n_embd), 0.05)
            lw["sh_up"] = _rand_weight(rng, (c.n_ff_shexp, c.n_embd), 0.05)
            lw["sh_down"] = _rand_weight(rng, (c.n_embd, c.n_ff_shexp), 0.05)
            lw["sh_gate_inp"] = _rand_weight(rng, (c.n_embd,), 0.05)
            self.layers.append(lw)

    def init_state(self) -> ReferenceModelState:
        c = self.cfg
        gdn_s, gdn_c, qk, qv, qi = {}, {}, {}, {}, {}
        max_blocks = (self.max_seq // c.idx_block) + 2
        for l in range(c.n_layers):
            if c.is_qsa(l):
                qk[l] = np.zeros((self.max_seq, c.n_head_kv, c.head_dim), dtype=np.float32)
                qv[l] = np.zeros((self.max_seq, c.n_head_kv, c.head_dim), dtype=np.float32)
                qi[l] = QsaIndexerState(c.idx_key_dim, c.idx_block, max_blocks)
            else:
                gdn_s[l] = np.zeros((c.ssm_v_heads, c.ssm_state_size, c.ssm_state_size), dtype=np.float32)
                gdn_c[l] = np.zeros((c.ssm_conv_channels, c.ssm_d_conv - 1), dtype=np.float32)
        return ReferenceModelState(
            gdn_states=gdn_s,
            gdn_conv_states=gdn_c,
            qsa_k_cache=qk,
            qsa_v_cache=qv,
            qsa_indexer=qi,
            ple_hist=np.zeros((c.hc_dim, c.ple_hist_rows), dtype=np.float32),
            ple_prev_tokens=[TOKEN_NULL] * (c.ple_ngram_size - 1),
            pos=0,
        )

    def _ple_lookup(self, tokens: Sequence[int], prev_tokens: Sequence[int]) -> np.ndarray:
        rows = ngram_hash_rows(tokens, pos=None, prev_tokens=prev_tokens, consts=self.ple_consts)
        return self.ple_table[rows].reshape(len(tokens), self.cfg.n_embd)

    def forward_sequence(
        self,
        tokens: Sequence[int],
        state: ReferenceModelState,
        use_chunk_wy: bool = True,
        chunk_size: int = 16,
    ) -> np.ndarray:
        """Forward `[T]` tokens (prefill or single-token decode) updating `state`, returning logits `[T, n_vocab]`."""
        c = self.cfg
        toks = [int(t) for t in tokens]
        T = len(toks)
        pos0 = state.pos

        # Embed & HC broadcast: R shape (T, hc, n_embd)
        emb = self.token_embd[toks]  # (T, n_embd)
        R = hc_init(emb, hc=c.hc)    # (T, hc, n_embd)

        # PLE embedding lookup for this sequence
        ple_embs = self._ple_lookup(toks, state.ple_prev_tokens)  # (T, n_embd)
        # Update token window
        full_win = list(state.ple_prev_tokens) + toks
        state.ple_prev_tokens = full_win[-(c.ple_ngram_size - 1):]

        for l in range(c.n_layers):
            lw = self.layers[l]

            # Layer 1 PLE BEFORE Layer 1's hc_attn_read
            if l == c.ple_layer:
                for t in range(T):
                    R[t], state.ple_hist = ple_layer_forward(
                        ple_embs[t], R[t], state.ple_hist,
                        lw["ple_key"], lw["ple_value"],
                        lw["ple_norm_key"], lw["ple_norm_query"], lw["ple_norm_conv"],
                        lw["ple_conv1d"], eps=c.rms_eps, dilation=c.ple_conv_dilation,
                    )

            # 1. HC Attn Read
            mixed, inject_attn = hc_read(
                R, lw["hc_attn_norm"], lw["hc_attn_down"], lw["hc_attn_up"], lw["hc_attn_inject"], eps=c.rms_eps
            )  # (T, n_embd), (T, hc)

            # 2. Mixer (QSA or GDN)
            if c.is_qsa(l):
                q_full = mixed @ lw["attn_q"].T
                q_all, gate_all = qsa_split_q_gate(q_full, c.n_head, c.head_dim)
                k_all = (mixed @ lw["attn_k"].T).reshape(T, c.n_head_kv, c.head_dim)
                v_all = (mixed @ lw["attn_v"].T).reshape(T, c.n_head_kv, c.head_dim)
                idx_raw_all = mixed @ lw["idx_k_proj"].T                                # (T, idx_key_dim)
                q_idx_all = (mixed @ lw["idx_q_proj"].T).reshape(T, c.idx_q_heads, c.idx_key_dim)

                attn_out_seq = np.empty((T, c.n_embd), dtype=np.float32)
                for t in range(T):
                    p = pos0 + t
                    qt = qsa_rope_yarn(rms_norm(q_all[t], lw["attn_q_norm"], c.rms_eps), p, self.cos_tab, self.sin_tab, c.n_rot)
                    kt = qsa_rope_yarn(rms_norm(k_all[t], lw["attn_k_norm"], c.rms_eps), p, self.cos_tab, self.sin_tab, c.n_rot)
                    q_idx_t = qsa_rope_yarn(rms_norm(q_idx_all[t], lw["idx_q_norm"], c.rms_eps), p, self.cos_tab, self.sin_tab, c.n_rot)

                    state.qsa_k_cache[l][p] = kt
                    state.qsa_v_cache[l][p] = v_all[t]
                    qsa_indexer_pool(
                        state.qsa_indexer[l], idx_raw_all[t], p,
                        lw["idx_k_norm"], self.cos_tab, self.sin_tab, n_rot=c.n_rot, eps=c.rms_eps
                    )
                    n_kv = p + 1
                    _, cell_scores = qsa_block_scores(
                        state.qsa_indexer[l].pooled, state.qsa_indexer[l].dead, q_idx_t, n_kv, idx_block=c.idx_block
                    )
                    sel_ids = qsa_topk(cell_scores, n_kv, idx_top_k=c.idx_top_k, idx_block=c.idx_block)
                    attn_t = qsa_sparse_attn(
                        qt, state.qsa_k_cache[l][:n_kv], state.qsa_v_cache[l][:n_kv],
                        sel_ids, n_head=c.n_head, n_head_kv=c.n_head_kv, gate=gate_all[t]
                    )
                    attn_out_seq[t] = attn_t.reshape(-1) @ lw["attn_output"].T
                mixer_out = attn_out_seq
            else:
                # GDN
                qkv = mixed @ lw["attn_qkv"].T                                          # (T, C)
                conv_out, state.gdn_conv_states[l] = gdn_conv_seq(state.gdn_conv_states[l], qkv, lw["ssm_conv1d"])
                h_act = silu_f32(conv_out)
                S = c.ssm_state_size
                qk_dim = c.ssm_k_heads * S
                q_seq = gdn_l2_norm(h_act[:, :qk_dim].reshape(T, c.ssm_k_heads, S), c.rms_eps) * np.float32(1.0 / math.sqrt(float(S)))
                k_seq = gdn_l2_norm(h_act[:, qk_dim:2 * qk_dim].reshape(T, c.ssm_k_heads, S), c.rms_eps)
                v_seq = h_act[:, 2 * qk_dim:].reshape(T, c.ssm_v_heads, S)
                alpha_seq = mixed @ lw["ssm_alpha"].T
                beta_seq = sigmoid_f32(mixed @ lw["ssm_beta"].T)
                gate_seq = gdn_gate(alpha_seq, lw["ssm_dt_bias"], lw["ssm_a"])

                if use_chunk_wy and T > 1:
                    o_seq, state.gdn_states[l] = gdn_chunk_wy(
                        q_seq, k_seq, v_seq, gate_seq, beta_seq, state.gdn_states[l],
                        h_k=c.ssm_k_heads, h_v=c.ssm_v_heads, chunk_size=chunk_size
                    )
                else:
                    o_seq = np.empty((T, c.ssm_v_heads, S), dtype=np.float32)
                    for t in range(T):
                        o_seq[t], state.gdn_states[l] = gdn_step(
                            state.gdn_states[l], q_seq[t], k_seq[t], v_seq[t],
                            gate_seq[t], beta_seq[t], h_k=c.ssm_k_heads, h_v=c.ssm_v_heads
                        )

                z_seq = (mixed @ lw["attn_gate"].T).reshape(T, c.ssm_v_heads, S)
                y_seq = gdn_out_norm(o_seq, z_seq, lw["ssm_norm"], eps=c.rms_eps)
                mixer_out = y_seq.reshape(T, c.ssm_value_dim) @ lw["ssm_out"].T

            # 3. Fused HC Write (Attn) + HC Read (FFN)
            R, mixed_ffn, inject_ffn = hc_fused_write_read(
                R, mixer_out, inject_attn,
                lw["hc_ffn_norm"], lw["hc_ffn_down"], lw["hc_ffn_up"], lw["hc_ffn_inject"], eps=c.rms_eps
            )

            # 4. MoE
            moe_out, _, _ = moe_forward(
                mixed_ffn, lw["router"],
                lw["exp_gate"], lw["exp_up"], lw["exp_down"],
                lw["sh_gate"], lw["sh_up"], lw["sh_down"], lw["sh_gate_inp"],
                top_k=c.n_expert_used,
                hadamard_block=self.had_block, signs_embd=self.signs_embd, signs_ff=self.signs_ff,
            )

            # 5. HC Write (FFN)
            R = hc_write(R, moe_out, inject_ffn)

        state.pos += T
        final_hidden = output_hc(R, self.output_hc["norm"], self.output_hc["down"], self.output_hc["up"], eps=c.rms_eps)
        return (final_hidden @ self.lm_head.T).astype(np.float32)

    def decode_step(self, token: int, state: ReferenceModelState) -> np.ndarray:
        """Single-token decode returning logits `[n_vocab]`."""
        return self.forward_sequence([token], state, use_chunk_wy=False)[0]


class ReferenceTP2Model:
    """Exact 2-rank TP+EP sharded execution model built strictly by slicing `ReferenceFlashNextModel`
    using `ShardingSpec.for_rank(cfg, rank, tp_size=2)`.

    Executes rank 0 and rank 1 with ONLY the exact cross-GPU collectives:
    - Vocab-sharded `token_embd` lookup (AllReduce SUM)
    - HC low-rank `up` partial sum (AllReduce SUM)
    - GDN modulo-paired `ssm_out` partial sum (AllReduce SUM) — ZERO comms inside GDN conv/step/norm!
    - QSA head-sharded `attn_output` partial sum (AllReduce SUM) — ZERO comms inside QSA KV/indexer/attn!
    - EP=2 MoE routed + sharded shared expert partial sum (AllReduce SUM) — ZERO comms inside MoE!
    - Vocab-sharded `lm_head` (AllGather logits across ranks)
    """

    def __init__(self, full: ReferenceFlashNextModel):
        self.cfg = full.cfg
        self.max_seq = full.max_seq
        self.cos_tab = full.cos_tab
        self.sin_tab = full.sin_tab
        self.had_block = full.had_block
        self.signs_embd = full.signs_embd
        self.signs_ff = full.signs_ff
        self.ple_consts = full.ple_consts
        self.ple_table = full.ple_table

        c = self.cfg
        self.specs = [ShardingSpec.for_rank(c, r, tp_size=2) for r in range(2)]
        self.shards: List[Dict[str, Any]] = []

        for r in range(2):
            sp = self.specs[r]
            S = c.ssm_state_size
            HD = c.head_dim
            H_k = c.ssm_k_heads

            # GDN modulo row/col index vectors
            q_idx = [k * S + d for k in sp.gdn_k_heads for d in range(S)]
            k_idx = [H_k * S + k * S + d for k in sp.gdn_k_heads for d in range(S)]
            v_idx = [2 * H_k * S + v * S + d for v in sp.gdn_v_heads for d in range(S)]
            qkv_rows = np.array(q_idx + k_idx + v_idx, dtype=np.int64)
            v_elem_idx = np.array([v * S + d for v in sp.gdn_v_heads for d in range(S)], dtype=np.int64)
            v_head_idx = np.array(sp.gdn_v_heads, dtype=np.int64)

            qsa_q_lo = sp.qsa_q_heads[0] * 2 * HD
            qsa_q_hi = (sp.qsa_q_heads[-1] + 1) * 2 * HD
            qsa_o_lo = sp.qsa_q_heads[0] * HD
            qsa_o_hi = (sp.qsa_q_heads[-1] + 1) * HD
            qsa_kv_lo = sp.qsa_kv_heads[0] * HD
            qsa_kv_hi = (sp.qsa_kv_heads[-1] + 1) * HD

            shard_layers: List[Dict[str, Any]] = []
            for l in range(c.n_layers):
                lw = full.layers[l]
                sl: Dict[str, Any] = {
                    "hc_attn_norm": lw["hc_attn_norm"].copy(),
                    "hc_attn_down": lw["hc_attn_down"][sp.hc_lr_lo:sp.hc_lr_hi, :].copy(),
                    "hc_attn_up": lw["hc_attn_up"][:, sp.hc_lr_lo:sp.hc_lr_hi].copy(),
                    "hc_attn_inject": lw["hc_attn_inject"].copy(),
                    "hc_ffn_norm": lw["hc_ffn_norm"].copy(),
                    "hc_ffn_down": lw["hc_ffn_down"][sp.hc_lr_lo:sp.hc_lr_hi, :].copy(),
                    "hc_ffn_up": lw["hc_ffn_up"][:, sp.hc_lr_lo:sp.hc_lr_hi].copy(),
                    "hc_ffn_inject": lw["hc_ffn_inject"].copy(),
                }
                if l == c.ple_layer:
                    for k_name in ("ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"):
                        sl[k_name] = lw[k_name].copy()

                if c.is_qsa(l):
                    sl["attn_q"] = lw["attn_q"][qsa_q_lo:qsa_q_hi, :].copy()
                    sl["attn_k"] = lw["attn_k"][qsa_kv_lo:qsa_kv_hi, :].copy()
                    sl["attn_v"] = lw["attn_v"][qsa_kv_lo:qsa_kv_hi, :].copy()
                    sl["attn_output"] = lw["attn_output"][:, qsa_o_lo:qsa_o_hi].copy()
                    for k_name in ("attn_q_norm", "attn_k_norm", "idx_k_proj", "idx_q_proj", "idx_k_norm", "idx_q_norm"):
                        sl[k_name] = lw[k_name].copy()
                else:
                    sl["attn_qkv"] = lw["attn_qkv"][qkv_rows, :].copy()
                    sl["ssm_conv1d"] = lw["ssm_conv1d"][qkv_rows, :].copy()
                    sl["attn_gate"] = lw["attn_gate"][v_elem_idx, :].copy()
                    sl["ssm_alpha"] = lw["ssm_alpha"][v_head_idx, :].copy()
                    sl["ssm_beta"] = lw["ssm_beta"][v_head_idx, :].copy()
                    sl["ssm_dt_bias"] = lw["ssm_dt_bias"][v_head_idx].copy()
                    sl["ssm_a"] = lw["ssm_a"][v_head_idx].copy()
                    sl["ssm_norm"] = lw["ssm_norm"].copy()
                    sl["ssm_out"] = lw["ssm_out"][:, v_elem_idx].copy()

                # EP=2 MoE + sharded shared expert
                sl["router"] = lw["router"].copy()
                sl["exp_gate"] = lw["exp_gate"][sp.expert_lo:sp.expert_hi].copy()
                sl["exp_up"] = lw["exp_up"][sp.expert_lo:sp.expert_hi].copy()
                sl["exp_down"] = lw["exp_down"][sp.expert_lo:sp.expert_hi].copy()
                sl["sh_gate"] = lw["sh_gate"][sp.shexp_lo:sp.shexp_hi, :].copy()
                sl["sh_up"] = lw["sh_up"][sp.shexp_lo:sp.shexp_hi, :].copy()
                sl["sh_down"] = lw["sh_down"][:, sp.shexp_lo:sp.shexp_hi].copy()
                sl["sh_gate_inp"] = lw["sh_gate_inp"].copy()
                shard_layers.append(sl)

            self.shards.append({
                "token_embd": full.token_embd[sp.vocab_lo:sp.vocab_hi, :].copy(),
                "lm_head": full.lm_head[sp.vocab_lo:sp.vocab_hi, :].copy(),
                "output_hc": {
                    "norm": full.output_hc["norm"].copy(),
                    "down": full.output_hc["down"][sp.hc_lr_lo:sp.hc_lr_hi, :].copy(),
                    "up": full.output_hc["up"][:, sp.hc_lr_lo:sp.hc_lr_hi].copy(),
                },
                "layers": shard_layers,
            })

    def init_states(self) -> List[ReferenceModelState]:
        c = self.cfg
        states = []
        max_blocks = (self.max_seq // c.idx_block) + 2
        for r in range(2):
            sp = self.specs[r]
            hk_loc = len(sp.gdn_k_heads)
            hv_loc = len(sp.gdn_v_heads)
            c_loc = (2 * hk_loc + hv_loc) * c.ssm_state_size
            nkv_loc = len(sp.qsa_kv_heads)
            gdn_s, gdn_c, qk, qv, qi = {}, {}, {}, {}, {}
            for l in range(c.n_layers):
                if c.is_qsa(l):
                    qk[l] = np.zeros((self.max_seq, nkv_loc, c.head_dim), dtype=np.float32)
                    qv[l] = np.zeros((self.max_seq, nkv_loc, c.head_dim), dtype=np.float32)
                    qi[l] = QsaIndexerState(c.idx_key_dim, c.idx_block, max_blocks)
                else:
                    gdn_s[l] = np.zeros((hv_loc, c.ssm_state_size, c.ssm_state_size), dtype=np.float32)
                    gdn_c[l] = np.zeros((c_loc, c.ssm_d_conv - 1), dtype=np.float32)
            states.append(ReferenceModelState(
                gdn_states=gdn_s,
                gdn_conv_states=gdn_c,
                qsa_k_cache=qk,
                qsa_v_cache=qv,
                qsa_indexer=qi,
                ple_hist=np.zeros((c.hc_dim, c.ple_hist_rows), dtype=np.float32),
                ple_prev_tokens=[TOKEN_NULL] * (c.ple_ngram_size - 1),
                pos=0,
            ))
        return states

    def _hc_read_tp2(
        self,
        R_ranks: List[np.ndarray],
        w_norms: List[np.ndarray],
        w_downs: List[np.ndarray],
        w_ups: List[np.ndarray],
        w_injects: Optional[List[np.ndarray]],
    ) -> Tuple[List[np.ndarray], Optional[List[np.ndarray]]]:
        """Exact TP=2 HC read: each rank computes `lo_r = silu((xn @ w_down_r.T) / hc)` and `up_partial_r = lo_r @ w_up_r.T`,
        then AllReduce SUM `up = up_partial_0 + up_partial_1` before `sigmoid(up)`.
        """
        c = self.cfg
        xns = []
        up_partials = []
        injects = [] if w_injects is not None else None
        for r in range(2):
            R32 = R_ranks[r]
            lead = R32.shape[:-2]
            wn = w_norms[r].reshape(c.hc, c.n_embd)
            xn = rms_norm(R32, wn, eps=c.rms_eps)
            xn_flat = xn.reshape(lead + (c.hc_dim,))
            lo_r = silu_f32((xn_flat @ w_downs[r].T) / np.float32(c.hc))
            up_partials.append(lo_r @ w_ups[r].T)
            xns.append((xn_flat, lead))
            if injects is not None and w_injects is not None:
                injects.append((xn_flat @ w_injects[r].T).astype(np.float32))

        # AllReduce SUM of pre-sigmoid gate logits
        up_sum = (up_partials[0] + up_partials[1]).astype(np.float32)
        gate = sigmoid_f32(up_sum)
        mixeds = []
        for r in range(2):
            xn_flat, lead = xns[r]
            gated = (xn_flat * gate).reshape(lead + (c.hc, c.n_embd))
            mixeds.append((np.sum(gated, axis=-2) / np.float32(c.hc)).astype(np.float32))
        return mixeds, injects

    def forward_sequence(
        self,
        tokens: Sequence[int],
        states: List[ReferenceModelState],
        use_chunk_wy: bool = True,
        chunk_size: int = 16,
    ) -> np.ndarray:
        """Exact TP=2 forward pass over `[T]` tokens across both ranks, returning gathered logits `[T, n_vocab]`."""
        c = self.cfg
        toks = np.asarray(tokens, dtype=np.int64)
        T = int(toks.size)
        pos0 = states[0].pos

        # 1. Vocab-sharded token_embd lookup + AllReduce SUM
        emb_partials = []
        for r in range(2):
            sp = self.specs[r]
            mask = (toks >= sp.vocab_lo) & (toks < sp.vocab_hi)
            part = np.zeros((T, c.n_embd), dtype=np.float32)
            if np.any(mask):
                part[mask] = self.shards[r]["token_embd"][toks[mask] - sp.vocab_lo]
            emb_partials.append(part)
        emb = emb_partials[0] + emb_partials[1]
        R_ranks = [hc_init(emb, hc=c.hc) for _ in range(2)]

        # PLE embeddings (CPU lookup, identical broadcast to both ranks)
        ple_rows = ngram_hash_rows(toks.tolist(), pos=None, prev_tokens=states[0].ple_prev_tokens, consts=self.ple_consts)
        ple_embs = self.ple_table[ple_rows].reshape(T, c.n_embd)
        for r in range(2):
            full_win = list(states[r].ple_prev_tokens) + toks.tolist()
            states[r].ple_prev_tokens = full_win[-(c.ple_ngram_size - 1):]

        for l in range(c.n_layers):
            lws = [self.shards[r]["layers"][l] for r in range(2)]

            # PLE Layer 1 (replicated, zero comms)
            if l == c.ple_layer:
                for r in range(2):
                    for t in range(T):
                        R_ranks[r][t], states[r].ple_hist = ple_layer_forward(
                            ple_embs[t], R_ranks[r][t], states[r].ple_hist,
                            lws[r]["ple_key"], lws[r]["ple_value"],
                            lws[r]["ple_norm_key"], lws[r]["ple_norm_query"], lws[r]["ple_norm_conv"],
                            lws[r]["ple_conv1d"], eps=c.rms_eps, dilation=c.ple_conv_dilation,
                        )

            # HC Attn Read (TP=2)
            mixeds, inj_attns = self._hc_read_tp2(
                R_ranks,
                [lws[r]["hc_attn_norm"] for r in range(2)],
                [lws[r]["hc_attn_down"] for r in range(2)],
                [lws[r]["hc_attn_up"] for r in range(2)],
                [lws[r]["hc_attn_inject"] for r in range(2)],
            )

            # Mixer (zero cross-GPU comms inside GDN/QSA; 1 AllReduce SUM at output!)
            mixer_partials = []
            for r in range(2):
                sp = self.specs[r]
                lw = lws[r]
                st = states[r]
                mx = mixeds[r]

                if c.is_qsa(l):
                    nh_loc = len(sp.qsa_q_heads)
                    nkv_loc = len(sp.qsa_kv_heads)
                    q_full = mx @ lw["attn_q"].T
                    q_all, gate_all = qsa_split_q_gate(q_full, nh_loc, c.head_dim)
                    k_all = (mx @ lw["attn_k"].T).reshape(T, nkv_loc, c.head_dim)
                    v_all = (mx @ lw["attn_v"].T).reshape(T, nkv_loc, c.head_dim)
                    idx_raw_all = mx @ lw["idx_k_proj"].T
                    q_idx_all = (mx @ lw["idx_q_proj"].T).reshape(T, c.idx_q_heads, c.idx_key_dim)

                    part = np.empty((T, c.n_embd), dtype=np.float32)
                    for t in range(T):
                        p = pos0 + t
                        qt = qsa_rope_yarn(rms_norm(q_all[t], lw["attn_q_norm"], c.rms_eps), p, self.cos_tab, self.sin_tab, c.n_rot)
                        kt = qsa_rope_yarn(rms_norm(k_all[t], lw["attn_k_norm"], c.rms_eps), p, self.cos_tab, self.sin_tab, c.n_rot)
                        q_idx_t = qsa_rope_yarn(rms_norm(q_idx_all[t], lw["idx_q_norm"], c.rms_eps), p, self.cos_tab, self.sin_tab, c.n_rot)

                        st.qsa_k_cache[l][p] = kt
                        st.qsa_v_cache[l][p] = v_all[t]
                        qsa_indexer_pool(
                            st.qsa_indexer[l], idx_raw_all[t], p,
                            lw["idx_k_norm"], self.cos_tab, self.sin_tab, n_rot=c.n_rot, eps=c.rms_eps
                        )
                        n_kv = p + 1
                        _, cell_scores = qsa_block_scores(
                            st.qsa_indexer[l].pooled, st.qsa_indexer[l].dead, q_idx_t, n_kv, idx_block=c.idx_block
                        )
                        sel_ids = qsa_topk(cell_scores, n_kv, idx_top_k=c.idx_top_k, idx_block=c.idx_block)
                        attn_t = qsa_sparse_attn(
                            qt, st.qsa_k_cache[l][:n_kv], st.qsa_v_cache[l][:n_kv],
                            sel_ids, n_head=nh_loc, n_head_kv=nkv_loc, gate=gate_all[t]
                        )
                        part[t] = attn_t.reshape(-1) @ lw["attn_output"].T
                    mixer_partials.append(part)
                else:
                    # Modulo-paired GDN: local pairing is STILL h_loc % hk_loc!
                    hk_loc = len(sp.gdn_k_heads)
                    hv_loc = len(sp.gdn_v_heads)
                    S = c.ssm_state_size
                    qk_loc = hk_loc * S

                    qkv = mx @ lw["attn_qkv"].T
                    conv_out, st.gdn_conv_states[l] = gdn_conv_seq(st.gdn_conv_states[l], qkv, lw["ssm_conv1d"])
                    h_act = silu_f32(conv_out)
                    q_seq = gdn_l2_norm(h_act[:, :qk_loc].reshape(T, hk_loc, S), c.rms_eps) * np.float32(1.0 / math.sqrt(float(S)))
                    k_seq = gdn_l2_norm(h_act[:, qk_loc:2 * qk_loc].reshape(T, hk_loc, S), c.rms_eps)
                    v_seq = h_act[:, 2 * qk_loc:].reshape(T, hv_loc, S)
                    alpha_seq = mx @ lw["ssm_alpha"].T
                    beta_seq = sigmoid_f32(mx @ lw["ssm_beta"].T)
                    gate_seq = gdn_gate(alpha_seq, lw["ssm_dt_bias"], lw["ssm_a"])

                    if use_chunk_wy and T > 1:
                        o_seq, st.gdn_states[l] = gdn_chunk_wy(
                            q_seq, k_seq, v_seq, gate_seq, beta_seq, st.gdn_states[l],
                            h_k=hk_loc, h_v=hv_loc, chunk_size=chunk_size
                        )
                    else:
                        o_seq = np.empty((T, hv_loc, S), dtype=np.float32)
                        for t in range(T):
                            o_seq[t], st.gdn_states[l] = gdn_step(
                                st.gdn_states[l], q_seq[t], k_seq[t], v_seq[t],
                                gate_seq[t], beta_seq[t], h_k=hk_loc, h_v=hv_loc
                            )
                    z_seq = (mx @ lw["attn_gate"].T).reshape(T, hv_loc, S)
                    y_seq = gdn_out_norm(o_seq, z_seq, lw["ssm_norm"], eps=c.rms_eps)
                    mixer_partials.append(y_seq.reshape(T, hv_loc * S) @ lw["ssm_out"].T)

            # AllReduce SUM of mixer output
            mixer_out = (mixer_partials[0] + mixer_partials[1]).astype(np.float32)
            for r in range(2):
                R_ranks[r] = hc_write(R_ranks[r], mixer_out, inj_attns[r])

            # HC FFN Read (TP=2)
            mixed_ffns, inj_ffns = self._hc_read_tp2(
                R_ranks,
                [lws[r]["hc_ffn_norm"] for r in range(2)],
                [lws[r]["hc_ffn_down"] for r in range(2)],
                [lws[r]["hc_ffn_up"] for r in range(2)],
                [lws[r]["hc_ffn_inject"] for r in range(2)],
            )

            # EP=2 MoE + sharded Shared Expert (zero comms inside; 1 AllReduce SUM at output!)
            moe_partials = []
            for r in range(2):
                sp = self.specs[r]
                lw = lws[r]
                mx = mixed_ffns[r]
                ids, weights = moe_router(mx, lw["router"], top_k=c.n_expert_used)
                x_in = hadamard_rotate(mx, block=self.had_block, signs=self.signs_embd) if self.had_block > 0 else mx

                routed_r = np.zeros((T, c.n_embd), dtype=np.float32)
                for t in range(T):
                    acc = np.zeros(c.n_embd, dtype=np.float64)
                    for k_i in range(c.n_expert_used):
                        e = int(ids[t, k_i])
                        if sp.expert_lo <= e < sp.expert_hi:
                            eloc = e - sp.expert_lo
                            h = silu_f64(x_in[t] @ lw["exp_gate"][eloc].T) * (x_in[t] @ lw["exp_up"][eloc].T)
                            if self.had_block > 0:
                                h = hadamard_rotate(h, block=self.had_block, signs=self.signs_ff)
                            ye = h @ lw["exp_down"][eloc].T
                            acc += float(weights[t, k_i]) * ye.astype(np.float64)
                    routed_r[t] = acc.astype(np.float32)

                sh_r = shared_expert_forward(mx, lw["sh_gate"], lw["sh_up"], lw["sh_down"], lw["sh_gate_inp"])
                moe_partials.append((routed_r + sh_r).astype(np.float32))

            # AllReduce SUM of MoE output
            moe_out = (moe_partials[0] + moe_partials[1]).astype(np.float32)
            for r in range(2):
                R_ranks[r] = hc_write(R_ranks[r], moe_out, inj_ffns[r])

        for r in range(2):
            states[r].pos += T

        # Output HC (TP=2) + Vocab-sharded LM Head (AllGather logits)
        final_hiddens, _ = self._hc_read_tp2(
            R_ranks,
            [self.shards[r]["output_hc"]["norm"] for r in range(2)],
            [self.shards[r]["output_hc"]["down"] for r in range(2)],
            [self.shards[r]["output_hc"]["up"] for r in range(2)],
            None,
        )
        logits_shards = [
            (final_hiddens[r] @ self.shards[r]["lm_head"].T).astype(np.float32)
            for r in range(2)
        ]
        return np.concatenate(logits_shards, axis=-1)

    def decode_step(self, token: int, states: List[ReferenceModelState]) -> np.ndarray:
        return self.forward_sequence([token], states, use_chunk_wy=False)[0]

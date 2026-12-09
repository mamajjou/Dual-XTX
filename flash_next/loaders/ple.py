"""Per-Layer Embedding (PLE) 64-bit XOR n-gram hash, IQ4_NL mmap table, and async prefetcher.

Exact mathematical contract verified verbatim against:
- `Strata-v0.2.23-kopt/engine/src/kernels/ngram.cpp`
- `Strata-v0.2.23-kopt/engine/src/kernels/ple_oracle_vectors.inc`
"""
from __future__ import annotations

import ctypes
import mmap
import os
import pathlib
import queue
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from flash_next.loaders.gguf import GGML_IQ4_NL, parse_gguf_header

# ---------------------------------------------------------------------------
# Exact PLE Constants (Strata ngram.cpp verbatim)
# ---------------------------------------------------------------------------
PLE_NGRAM_SIZE = 3
PLE_HEADS_PER_NGRAM = 8
PLE_N_HEADS = 16
PLE_HEAD_DIM = 160
PLE_ROW_BYTES_IQ4NL = 90   # 5 blocks * 18 bytes
PLE_EOS_TOKEN_ID = 248044
TOKEN_NULL = -1
PLE_TABLE_TENSOR_NAME = "per_layer_token_embd.weight"

PLE_DEFAULT_MULT: Tuple[int, ...] = (
    23703573157769,
    20109073645365,
    8052911324071,
)
PLE_DEFAULT_VOCAB: Tuple[int, ...] = (
    20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
    20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
)
PLE_DEFAULT_OFFSET: Tuple[int, ...] = (
    0,         20000003,  40000026,  60000059,  80000106,  100000165, 120000228, 140000297,
    160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275,
)

# Exact ggml IQ4_NL codebook (`kIq4Nl` in ngram.cpp)
IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.int8,
)
_IQ4_NL_LUT_F32 = IQ4_NL_LUT.astype(np.float32)

_MASK64 = (1 << 64) - 1


@dataclass(frozen=True)
class PleConsts:
    """PLE n-gram hashing constants."""
    mult: Tuple[int, ...] = PLE_DEFAULT_MULT
    vocab: Tuple[int, ...] = PLE_DEFAULT_VOCAB
    offset: Tuple[int, ...] = PLE_DEFAULT_OFFSET
    eos_token_id: int = PLE_EOS_TOKEN_ID
    ngram_size: int = PLE_NGRAM_SIZE
    heads_per_ngram: int = PLE_HEADS_PER_NGRAM

    @property
    def n_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @classmethod
    def default(cls) -> "PleConsts":
        return cls()

    @classmethod
    def from_gguf_kv(cls, kv: dict, table_rows: int = 0) -> "PleConsts":
        mult = tuple(int(x) for x in kv.get("qwen4exp.ple.layer_multipliers", PLE_DEFAULT_MULT))
        vocab = tuple(int(x) for x in kv.get("qwen4exp.ple.head_vocab_sizes", PLE_DEFAULT_VOCAB))
        offset = tuple(int(x) for x in kv.get("qwen4exp.ple.head_offsets", PLE_DEFAULT_OFFSET))
        eos = int(kv.get("qwen4exp.ple.eos_token_id", PLE_EOS_TOKEN_ID))
        ng = int(kv.get("qwen4exp.ple.ngram_size", PLE_NGRAM_SIZE))
        hpn = int(kv.get("qwen4exp.ple.heads_per_ngram", PLE_HEADS_PER_NGRAM))
        n_heads = (ng - 1) * hpn
        if len(mult) != ng or len(vocab) != n_heads or len(offset) != n_heads:
            raise ValueError(
                f"PLE metadata mismatch: mult={len(mult)} vocab={len(vocab)} offset={len(offset)} "
                f"(expected {ng}, {n_heads}, {n_heads})"
            )
        for h in range(n_heads):
            if vocab[h] <= 0:
                raise ValueError(f"PLE head {h} has zero modulus")
            if table_rows and (offset[h] > table_rows or vocab[h] > table_rows - offset[h]):
                raise ValueError(
                    f"PLE head {h} (offset={offset[h]}, vocab={vocab[h]}) exceeds table_rows={table_rows}"
                )
        return cls(mult=mult, vocab=vocab, offset=offset, eos_token_id=eos, ngram_size=ng, heads_per_ngram=hpn)


# ---------------------------------------------------------------------------
# Exact 64-bit XOR N-gram Hash (`ngram.cpp` verbatim)
# ---------------------------------------------------------------------------
def ngram_mixed(ctx: Sequence[int], mult: Sequence[int], n: int) -> int:
    """Exact uint64 wrap-around multiply-XOR matching `ngram.cpp::ngram_mixed`."""
    mixed = ((int(ctx[0]) & _MASK64) * int(mult[0])) & _MASK64
    for j in range(1, n):
        mixed ^= ((int(ctx[j]) & _MASK64) * int(mult[j])) & _MASK64
    return mixed


def ngram_hash_rows_with_prev(
    tokens: Sequence[int],
    prev: Sequence[Sequence[int]],
    consts: Optional[PleConsts] = None,
) -> np.ndarray:
    """Compute PLE row indices given explicit per-token predecessor windows `prev`.

    Matches `strata::kernels::ngram_rows` verbatim:
    - `tokens`: length `n_tokens` of int32 token IDs.
    - `prev`: shape `[n_tokens, ngram_size - 1]` (or flat length `n_tokens * (ngram_size - 1)`),
      stored **OLDEST FIRST**: for `ngram_size=3`, `prev[i] = [token at i-2, token at i-1]`.
      `s = 1` reads `prev[i][n_prev - 1]` (newest predecessor, i.e. 1 step back);
      `s = 2` reads `prev[i][n_prev - 2]` (2 steps back).
    - Forward EOS cut: evaluated BEFORE storing `ctx[s]`; if `t < 0` or `t == eos_token_id`,
      `cut` latches True and `ctx[s]` (and all further `s' > s`) becomes `eos_token_id`.
      Note: `tokens[i]` itself (`ctx[0]`) NEVER triggers a cut on itself.
    - Returns uint32 array of shape `[n_tokens, n_heads]` (`[n_tokens, 16]`).
    """
    c = consts or PleConsts.default()
    ng = c.ngram_size
    n_prev = ng - 1
    hpn = c.heads_per_ngram
    n_heads = c.n_heads
    eos = c.eos_token_id
    mult = c.mult
    vocab = c.vocab
    offset = c.offset

    tok_arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
    n_tok = int(tok_arr.size)
    prev_arr = np.asarray(prev, dtype=np.int64).reshape(n_tok, n_prev)
    out = np.empty((n_tok, n_heads), dtype=np.uint32)

    for i in range(n_tok):
        ctx = [0] * ng
        ctx[0] = int(tok_arr[i])
        cut = False
        for s in range(1, ng):
            t = TOKEN_NULL if cut else int(prev_arr[i, n_prev - s])
            cut = cut or (t < 0) or (t == eos)
            ctx[s] = eos if cut else t

        for n in range(2, ng + 1):
            mixed = ngram_mixed(ctx, mult, n)
            base = (n - 2) * hpn
            for g in range(hpn):
                h = base + g
                out[i, h] = (mixed % vocab[h]) + offset[h]

    return out


def ngram_hash_rows(
    tokens: Sequence[int],
    pos: Optional[int] = None,
    prev_tokens: Optional[Sequence[int]] = None,
    consts: Optional[PleConsts] = None,
) -> np.ndarray:
    """Compute PLE row indices for a single position `pos` or an entire token sequence.

    Args:
      tokens: Sequence of token IDs (e.g. full prompt or current chunk).
      pos: If given (int), returns shape `(16,)` uint32 for `tokens[pos]` using `tokens[pos-2]`, `tokens[pos-1]`
        (padded with `TOKEN_NULL=-1` before index 0, or reading from `prev_tokens` if provided).
        If `pos is None`, hashes every index `0..len(tokens)-1` and returns shape `(len(tokens), 16)` uint32.
      prev_tokens: Optional oldest-first predecessor tokens immediately preceding `tokens[0]`
        (e.g. the last 2 tokens from the previous chunk/step).
      consts: Optional `PleConsts` (defaults to Qwen3.8-Flash-Next artifact constants).
    """
    c = consts or PleConsts.default()
    n_prev = c.ngram_size - 1
    tok_list = [int(t) for t in tokens]
    prefix = [TOKEN_NULL] * n_prev
    if prev_tokens is not None:
        pt = [int(t) for t in prev_tokens]
        if len(pt) >= n_prev:
            prefix = pt[-n_prev:]
        else:
            prefix = [TOKEN_NULL] * (n_prev - len(pt)) + pt

    if pos is not None:
        p = int(pos)
        if p < 0 or p >= len(tok_list):
            raise IndexError(f"pos={p} out of range for tokens of length {len(tok_list)}")
        window = []
        for back in range(n_prev, 0, -1):  # oldest first
            idx = p - back
            if idx >= 0:
                window.append(tok_list[idx])
            else:
                window.append(prefix[n_prev + idx])
        return ngram_hash_rows_with_prev([tok_list[p]], [window], consts=c)[0]

    n_tok = len(tok_list)
    if n_tok == 0:
        return np.empty((0, c.n_heads), dtype=np.uint32)
    full = prefix + tok_list
    prev = [full[i:i + n_prev] for i in range(n_tok)]
    return ngram_hash_rows_with_prev(tok_list, prev, consts=c)


# ---------------------------------------------------------------------------
# Exact Split-Halves IQ4_NL Dequantization (`ngram.cpp::iq4nl_dequant_row`)
# ---------------------------------------------------------------------------
def dequant_iq4nl_rows(raw_bytes: np.ndarray) -> np.ndarray:
    """Dequantize raw `IQ4_NL` byte blocks to float32.

    Exact split-halves layout (`ngram.cpp` verbatim):
    - Each 18-byte block holds `[fp16 d (2B) | uint8 qs[16] (16B)]` for 32 elements.
    - Element `j` (`0..15`) = `d * IQ4_NL_LUT[qs[j] & 0x0F]`.
    - Element `j + 16` (`16..31`) = `d * IQ4_NL_LUT[qs[j] >> 4]`.

    Args:
      raw_bytes: uint8 array of shape `(..., n_blocks * 18)` (for PLE rows: `(..., 90)`).
    Returns:
      float32 array of shape `(..., n_blocks * 32)` (for PLE rows: `(..., 160)`).
    """
    arr = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
    row_bytes = arr.shape[-1]
    if row_bytes % 18 != 0:
        raise ValueError(f"IQ4_NL last dim {row_bytes} not divisible by 18 bytes/block")
    n_blocks = row_bytes // 18
    lead_shape = arr.shape[:-1]
    blocks = arr.reshape(-1, n_blocks, 18)

    # fp16 scale -> float32 (exact IEEE conversion)
    d = np.ascontiguousarray(blocks[:, :, :2]).view(np.float16).astype(np.float32)  # (N, B, 1)
    qs = blocks[:, :, 2:]                                                           # (N, B, 16)
    lo = _IQ4_NL_LUT_F32[qs & np.uint8(0x0F)]                                       # (N, B, 16)
    hi = _IQ4_NL_LUT_F32[qs >> np.uint8(4)]                                         # (N, B, 16)
    out = np.empty((blocks.shape[0], n_blocks, 32), dtype=np.float32)
    out[:, :, :16] = d * lo
    out[:, :, 16:] = d * hi
    return out.reshape(lead_shape + (n_blocks * 32,))


# ---------------------------------------------------------------------------
# Linux MADV_WILLNEED Prefetch Helper
# ---------------------------------------------------------------------------
class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p), ("obj", ctypes.py_object), ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t), ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p), ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)), ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_LIBC_MADVISE = None
_MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", 3)
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096

if sys.platform.startswith("linux"):
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _libc.madvise.restype = ctypes.c_int
        _LIBC_MADVISE = _libc.madvise
    except OSError:
        _LIBC_MADVISE = None


# ---------------------------------------------------------------------------
# PleMmapTable: Direct mmap of `per_layer_token_embd.weight` from `ple_gguf`
# ---------------------------------------------------------------------------
class PleMmapTable:
    """Memory-mapped reader for `per_layer_token_embd.weight` (`320,001,536 x 90 B` `IQ4_NL`).

    Reads directly from `ple_gguf` (read-only mmap with `MADV_RANDOM`), supporting:
    - Multi-threaded batch gather (`gather_raw_iq4nl`, `gather_f32`)
    - Optional per-row `MADV_WILLNEED` page prefetching
    - Direct end-to-end `lookup_tokens_f32` (hash -> gather 16x160 -> concat to 2560)
    """

    def __init__(
        self,
        ple_gguf_path: Union[str, pathlib.Path],
        tensor_name: str = PLE_TABLE_TENSOR_NAME,
    ):
        self.path = pathlib.Path(ple_gguf_path)
        self.tensor_name = tensor_name
        header = parse_gguf_header(self.path, skip_large_arrays=True)
        if tensor_name not in header.tensors:
            raise KeyError(f"{self.path}: tensor {tensor_name!r} not found")
        info = header.tensors[tensor_name]
        if info.ggml_type != GGML_IQ4_NL:
            raise ValueError(
                f"{self.path}: expected IQ4_NL (20) for {tensor_name}, got {info.type_name} ({info.ggml_type})"
            )
        if len(info.shape) != 2:
            raise ValueError(f"{self.path}: expected 2D PLE table, got shape {info.shape}")

        self.n_rows, self.head_dim = info.shape
        self.row_bytes = info.row_bytes
        self.data_offset = info.offset
        self.data_nbytes = info.nbytes
        self.consts = PleConsts.from_gguf_kv(header.kv, table_rows=self.n_rows)

        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(mmap, "MADV_RANDOM"):
            try:
                self._mm.madvise(mmap.MADV_RANDOM)
            except OSError:
                pass

        # Raw zero-copy numpy view of the table: shape (n_rows, row_bytes)
        self._table_u8 = np.frombuffer(
            self._mm, dtype=np.uint8, count=self.data_nbytes, offset=self.data_offset
        ).reshape(self.n_rows, self.row_bytes)

        # Acquire raw base pointer for optional MADV_WILLNEED
        self._pb = _PyBuffer()
        self._pb_acquired = False
        self._mm_base_addr = 0
        try:
            ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(self._mm), ctypes.byref(self._pb), 0)
            self._pb_acquired = True
            self._mm_base_addr = int(self._pb.buf)
        except Exception:
            self._pb_acquired = False

        self._executor: Optional[ThreadPoolExecutor] = None
        self._closed = False

    def __enter__(self) -> "PleMmapTable":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._table_u8 = None
        if self._pb_acquired:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(self._pb))
            self._pb_acquired = False
        try:
            self._mm.close()
        finally:
            self._fp.close()

    def _get_executor(self, n_threads: int) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=max(1, n_threads), thread_name_prefix="ple-gather")
        return self._executor

    def prefetch_rows(self, row_ids: Union[Sequence[int], np.ndarray]) -> None:
        """Issue non-blocking `MADV_WILLNEED` hints for the OS pages backing `row_ids`."""
        if _LIBC_MADVISE is None or self._mm_base_addr == 0:
            return
        flat = np.asarray(row_ids, dtype=np.uint64).reshape(-1)
        if flat.size == 0:
            return
        base = self._mm_base_addr + self.data_offset
        rb = self.row_bytes
        ps = _PAGE_SIZE
        mask = ~(ps - 1)
        seen_pages = set()
        for r in flat.tolist():
            addr = base + r * rb
            p0 = addr & mask
            p1 = (addr + rb - 1) & mask
            if p0 not in seen_pages:
                seen_pages.add(p0)
                _LIBC_MADVISE(ctypes.c_void_p(p0), ps if p0 == p1 else 2 * ps, _MADV_WILLNEED)
            elif p1 != p0 and p1 not in seen_pages:
                seen_pages.add(p1)
                _LIBC_MADVISE(ctypes.c_void_p(p1), ps, _MADV_WILLNEED)

    def gather_raw_iq4nl(
        self,
        row_ids: Union[Sequence[int], np.ndarray],
        n_threads: int = 4,
        prefetch: bool = False,
    ) -> np.ndarray:
        """Gather raw 90-byte `IQ4_NL` rows for arbitrary-shaped `row_ids` -> `(*row_ids.shape, 90)` uint8."""
        if self._closed:
            raise RuntimeError("PleMmapTable is closed")
        ids = np.asarray(row_ids, dtype=np.int64)
        orig_shape = ids.shape
        flat = ids.reshape(-1)
        n = int(flat.size)
        if n == 0:
            return np.empty(orig_shape + (self.row_bytes,), dtype=np.uint8)
        if int(flat.min()) < 0 or int(flat.max()) >= self.n_rows:
            raise IndexError(f"PLE row_id out of bounds [0, {self.n_rows})")

        if prefetch:
            self.prefetch_rows(flat)

        out = np.empty((n, self.row_bytes), dtype=np.uint8)
        table = self._table_u8

        if n_threads <= 1 or n < 32:
            np.take(table, flat, axis=0, out=out)
        else:
            ex = self._get_executor(n_threads)
            chunk = (n + n_threads - 1) // n_threads
            futs = []
            for start in range(0, n, chunk):
                end = min(n, start + chunk)
                futs.append(ex.submit(np.take, table, flat[start:end], 0, out[start:end]))
            for fu in futs:
                fu.result()

        return out.reshape(orig_shape + (self.row_bytes,))

    def gather_f32(
        self,
        row_ids: Union[Sequence[int], np.ndarray],
        n_threads: int = 4,
        prefetch: bool = False,
    ) -> np.ndarray:
        """Gather and dequantize `IQ4_NL` rows -> `(*row_ids.shape, 160)` float32."""
        raw = self.gather_raw_iq4nl(row_ids, n_threads=n_threads, prefetch=prefetch)
        return dequant_iq4nl_rows(raw)

    def lookup_tokens_f32(
        self,
        tokens: Sequence[int],
        pos: Optional[int] = None,
        prev_tokens: Optional[Sequence[int]] = None,
        n_threads: int = 4,
        prefetch: bool = False,
    ) -> np.ndarray:
        """End-to-end hash + gather + concat of 16x160 -> 2560 float32 PLE embedding(s)."""
        rows = ngram_hash_rows(tokens, pos=pos, prev_tokens=prev_tokens, consts=self.consts)
        emb_heads = self.gather_f32(rows, n_threads=n_threads, prefetch=prefetch)
        if pos is not None:
            return emb_heads.reshape(self.consts.n_heads * self.head_dim)
        return emb_heads.reshape(len(tokens), self.consts.n_heads * self.head_dim)


# ---------------------------------------------------------------------------
# AsyncPlePrefetcher: Overlap Layer-1 PLE Gathers Behind Layer-0 GPU Execution
# ---------------------------------------------------------------------------
class AsyncPlePrefetcher:
    """Asynchronous background prefetch queue overlapping CPU PLE table gathers with Layer-0 GPU work."""

    def __init__(self, table: PleMmapTable, n_threads: int = 4, max_pending: int = 16):
        self.table = table
        self.n_threads = n_threads
        self._queue: queue.Queue = queue.Queue(maxsize=max_pending)
        self._stop = object()
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="ple-prefetcher", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._stop:
                self._queue.task_done()
                return
            fn, fut = item
            if not fut.set_running_or_notify_cancel():
                self._queue.task_done()
                continue
            try:
                res = fn()
            except BaseException as exc:
                fut.set_exception(exc)
            else:
                fut.set_result(res)
            finally:
                self._queue.task_done()

    def submit_rows(
        self,
        row_ids: Union[Sequence[int], np.ndarray],
        dequant: bool = True,
        prefetch_madv: bool = True,
    ) -> Future:
        """Enqueue a background PLE gather for explicit row IDs."""
        if self._closed:
            raise RuntimeError("AsyncPlePrefetcher is closed")
        fut: Future = Future()
        ids_copy = np.array(row_ids, dtype=np.int64, copy=True)

        def _work() -> np.ndarray:
            if dequant:
                return self.table.gather_f32(ids_copy, n_threads=self.n_threads, prefetch=prefetch_madv)
            return self.table.gather_raw_iq4nl(ids_copy, n_threads=self.n_threads, prefetch=prefetch_madv)

        self._queue.put((_work, fut))
        return fut

    def submit_tokens(
        self,
        tokens: Sequence[int],
        pos: Optional[int] = None,
        prev_tokens: Optional[Sequence[int]] = None,
        dequant: bool = True,
        prefetch_madv: bool = True,
    ) -> Future:
        """Enqueue a background PLE hash + gather for tokens (ready by Layer 1 entry)."""
        if self._closed:
            raise RuntimeError("AsyncPlePrefetcher is closed")
        fut: Future = Future()
        toks = list(tokens)
        prev = list(prev_tokens) if prev_tokens is not None else None

        def _work() -> np.ndarray:
            rows = ngram_hash_rows(toks, pos=pos, prev_tokens=prev, consts=self.table.consts)
            if dequant:
                emb = self.table.gather_f32(rows, n_threads=self.n_threads, prefetch=prefetch_madv)
                if pos is not None:
                    return emb.reshape(self.table.consts.n_heads * self.table.head_dim)
                return emb.reshape(len(toks), self.table.consts.n_heads * self.table.head_dim)
            return self.table.gather_raw_iq4nl(rows, n_threads=self.n_threads, prefetch=prefetch_madv)

        self._queue.put((_work, fut))
        return fut

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._queue.put(self._stop)
        self._worker.join(timeout=5.0)

    def __enter__(self) -> "AsyncPlePrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

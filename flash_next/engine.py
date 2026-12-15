"""Pure TinyGrad 2-GPU TP+EP Inference Engine for Qwen3.8-Flash-Next on RDNA3 (gfx1100).

Implements:
  - GTTMailboxCluster: single coherent uncached GTT buffer on AMD:0 mapped onto AMD:1
    with identical virtual address, partitioned into 4096-byte-aligned ping-pong slots
    for decode BF16 AllReduce, 2-microbatch prefill Q8 AllReduce, vocab-sharded LM head
    top-64 / argmax GTT exchange, drafter AllReduce, and watchdog error monitoring.
    Falls back cleanly to page-aligned host mmap backing in DEV=CPU / TP=1 mode.
  - AMDTwoTierKVBacking(TierBacking): concrete 2-tier KV + BF16 Indexer storage backing
    for PagedKVPool (Tier 1 GDDR6 VRAM + Tier 2 pinned host RAM), exposing layer-major
    per-rank TinyGrad Tensor views directly to qsa_kernels.py, plus CoW page copy,
    zeroing, and elastic VRAM resize hooks for ElasticVisionManager.
  - SequenceSlotState: per-sequence per-rank recurrent state (36 GDN states + conv1d
    states + K_max speculative snapshots, Layer-1 PLE 9-row dilated conv1d history +
    snapshot, 12 QSA indexer tails/dead/pooled keys + page tables, token history for
    exact PLE n-gram hashing across chunk & turn boundaries) and sharding-invariant
    RecurrentCheckpoint snapshot/restore for RadixPrefixCache.
  - FlashNextEngine(BackendRunner): full 48-layer hybrid TP=2 / EP=2 inference engine
    with three load modes (from_config, from_reference_model, from_mock), @TinyJit
    bucketed execution, 2-microbatch T=4096 prefill overlap, Strata-exact DFlash2 tap
    extraction (mean across HC=4 residual streams of completed layer output R' at
    layers (5, 15, 25, 35, 45)), pluggable speculative decoding across all 6 drafter
    modes (none, dflash2, mtp, suffix, hybrid_dflash2, hybrid_mtp), runtime drafter
    switching, and offline DEV=CPU gfx1100 Ops.PROGRAM UOp graph construction.
"""
from __future__ import annotations

import ctypes
import hashlib
import gc
import math
import mmap
import os
import struct
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

# Ensure tinygrad is importable even under /usr/bin/python3 on hippo
try:
    import tinygrad  # noqa: F401
except ImportError:
    _TG_FALLBACK = "/home/mamajjou/turboqwen/tinygrad"
    if os.path.isdir(_TG_FALLBACK) and _TG_FALLBACK not in sys.path:
        sys.path.insert(0, _TG_FALLBACK)

from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.renderer import Estimates
from tinygrad.uop.ops import UOp

from flash_next.config import (
    DEFAULT_HIPPO_PATHS,
    DrafterConfig,
    EngineConfig,
    HardwareConfig,
    KVPoolConfig,
    ModelConfig,
    ShardingSpec,
)
from flash_next.drafters import (
    BaseDrafter,
    DF2PConfig,
    DFlash2Drafter,
    DFlash2LayerWeights,
    DFlash2ModelWeights,
    GPUShardedDFlash2Drafter,
    GPUShardedMTPDrafter,
    HCWeights,
    HybridDrafter,
    MTPDrafter,
    MTPGeometry,
    MTPModelWeights,
    NoOpDrafter,
    SuffixDrafter,
    build_drafter,
    compute_target_probs,
    load_draft_vocab,
    parse_dflash2_pack,
    parse_mtp_dir,
    sample_from_probs,
    verify_speculative_step,
)
from flash_next.drafters.base import apply_sampling_penalties
from flash_next.drafters.dflash2 import read_df2p_tensor
from flash_next.drafters.mtp import read_mtp_dense_tensor
from flash_next.interfaces import (
    DraftProposal,
    DrafterProtocol,
    SamplingParams,
    StepControl,
    VerifyOutcome,
)
from flash_next.kernels.compiler import (
    RDNA3_PRELUDE,
    get_device_arch,
    make_program_fxn,
)
from flash_next.kernels.gdn_kernels import (
    gdn_chunk64_wy_prefill,
    gdn_conv_rollback,
    gdn_pre_decode,
    gdn_pre_prefill,
    gdn_rollback,
    gdn_step_snap,
)
from flash_next.kernels.gtt_hc import (
    GTT_Q8_BLOCK_BYTES,
    HC_DIM,
    HC_LR,
    N_EMBD as GFX_N_EMBD,
    build_gtt_va_table,
    gtt_allreduce_bf16,
    gtt_allreduce_q8_pack,
    gtt_allreduce_q8_unpack_add,
    hc_decode_scratch_floats,
    hc_fused_decode,
    hc_read_prefill,
    hc_write_prefill,
    output_hc_collapse,
)
from flash_next.kernels.ple_kernels import (
    PLE_HIST_ROWS,
    PLE_TOKEN_BYTES_IQ4NL,
    ple_conv_snap_rollback,
    ple_iq4nl_dequant,
    ple_iq4nl_dequant_and_forward,
)
from flash_next.kernels.q8_linear import (
    Q8_0_BLOCK_BYTES,
    Q8_1_BLOCK_BYTES,
    lm_head_q8_argmax,
    lm_head_q8_indexed,
    lm_head_q8_topk,
    q8_gemv_t,
    q8_gemv_t_fused3,
    q8_gemv_t_fused4,
    q8_linear,
    q8_wmma_prefill,
    quantize_f32_to_q8_1,
)
from flash_next.kernels.qsa_kernels import (
    HEAD_DIM as GFX_HEAD_DIM,
    IDX_BLOCK,
    IDX_KEY_DIM,
    IDX_Q_HEADS,
    K8V4_PAGE_BYTES,
    PAGE_TOKENS,
    T3TCQ_PAGE_BYTES,
    build_yarn_rope_table,
    group_queries_by_block_locality,
    qsa_indexer_qk_proj_bf16,
    qsa_indexer_append_bf16,
    qsa_indexer_tail_rollback,
    qsa_indexer_bf16_wmma_topk,
    qsa_indexer_q_prep_bf16,
    qsa_paged_decode_splitk,
    qsa_paged_prefill_wmma,
    qsa_prep_and_append_k8v4,
    qsa_prep_and_append_t3tcq,
)
from flash_next.kernels.tq2_moe import (
    EXPERT_BLOB_BYTES,
    N_EXPERT as GFX_N_EXPERT,
    N_EXPERT_LOCAL as GFX_N_EXPERT_LOCAL,
    N_FF as GFX_N_FF,
    router_topk_group,
    shexp_decode,
    tq2_moe_decode,
    tq2_moe_prefill,
)
from flash_next.kv.paged_pool import (
    KVCodecSpec,
    PagedKVPool,
    TierBacking,
    TierName,
)
from flash_next.kv.radix_cache import (
    BoundaryKind,
    CheckpointPool,
    RadixPrefixCache,
    RecurrentCheckpoint,
)
from flash_next.loaders.gguf import (
    DeviceWeightShard,
    HadamardSpec,
    ROLE_DOWN,
    ROLE_GATE,
    ShardedModelLoader,
    bf16_u16_to_f32,
    dequant_q8_0_bytes,
    f32_to_bf16_u16,
    parse_hadamard,
)
from flash_next.loaders.ple import (
    AsyncPlePrefetcher,
    PleConsts,
    PleMmapTable,
    TOKEN_NULL,
    ngram_hash_rows,
)
from flash_next.loaders.tokenizer import QwenTokenizer
from flash_next.reference import (
    QsaIndexerState,
    ReferenceFlashNextModel,
    ReferenceModelState,
    TQ_HASH_MULT,
    TQ_STATE_MASK,
    _TQ_LUT_F16_PAIRS,
    build_rope_yarn_table,
    dequant_q8_0,
    gdn_chunk_wy,
    gdn_conv_seq,
    gdn_gate,
    gdn_l2_norm,
    gdn_out_norm,
    gdn_step,
    hadamard_rotate,
    hc_init,
    hc_read,
    hc_write,
    moe_router,
    output_hc,
    ple_layer_forward,
    qsa_block_scores,
    qsa_indexer_pool,
    qsa_rope_yarn,
    qsa_sparse_attn,
    qsa_split_q_gate,
    qsa_topk,
    quantize_q8_0,
    rms_norm,
    scaled_test_config,
    sigmoid_f32,
    silu_f32,
    tq2_t_dequant,
)
from flash_next.scheduler import (
    BackendRunner,
    ContinuousBatchScheduler,
    PrefillResult,
)
from flash_next.server import (
    ServingEngine,
    SimpleTextTokenizer,
)
from flash_next.vision import ElasticVisionManager


# ---------------------------------------------------------------------------
# Constants & Strata DFlash2 Tap Contract
# ---------------------------------------------------------------------------
PAGE_ALIGN = 4096

# Verified verbatim against Strata-v0.2.23-kopt:
#   engine/src/kernels/cuda/dflash2.cu:1640-1661 (tap_rows_kernel & tap_gr_kernel)
#   engine/src/core/verify.cpp:2976-2988
#   engine/src/prefill/prefill.cpp:7770,9235
# Tap formula: mean across the hc=4 residual streams of the layer's completed output R'
# (i.e. AFTER that layer's FFN HC write is applied, BEFORE the next layer's attention write):
#   tap[t, slot, d] = (1 / hc) * sum_{c=0}^{hc-1} R'_l[t, c, d]
DEFAULT_DFLASH2_TAP_LAYERS: Tuple[int, ...] = (5, 15, 25, 35, 45)

# Default Qwen3.8-Flash-Next EOS token IDs (<|endoftext|>=248044, <|im_end|>=248046)
DEFAULT_EOS_IDS: Tuple[int, ...] = (248044, 248046)

# Checkpoint metadata serialization magic stored inside RecurrentCheckpoint.dflash2_ring
_CKPT_META_MAGIC = b"FNMETA01"


def _align4k(n: int) -> int:
    return ((int(n) + PAGE_ALIGN - 1) // PAGE_ALIGN) * PAGE_ALIGN


def _is_amd_device(dev: str) -> bool:
    u = str(dev).upper()
    return u.startswith("AMD") or u.startswith("KFD")



_HP_CTYPES = {
    np.dtype(np.int32): ctypes.c_int32,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.uint8): ctypes.c_uint8,
    np.dtype(np.uint16): ctypes.c_uint16,
    np.dtype(np.float32): ctypes.c_float,
}


class _HostPinnedArray:
    """Zero-copy KFD host-pinned GPU buffer with direct NumPy CPU view (eliminates Tensor.realize I/O!)."""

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

def _is_hc_lr_tensor(name: str) -> bool:
    """True for HC low-rank down/up tensors that gtt_hc.py expects replicated at HC_LR=320."""
    return name in ("output_hc_down.weight", "output_hc_up.weight") or name.endswith(
        (
            "hc_attn_down.weight",
            "hc_attn_up.weight",
            "hc_ffn_down.weight",
            "hc_ffn_up.weight",
        )
    )


def _is_gfx1100_native_geometry(cfg: ModelConfig) -> bool:
    """True iff cfg matches the exact hardcoded RDNA3 gfx1100 kernel dimensions."""
    return (
        cfg.n_embd == GFX_N_EMBD
        and cfg.hc == 4
        and cfg.hc_lr == HC_LR
        and cfg.ssm_state_size == 128
        and cfg.head_dim == GFX_HEAD_DIM
        and cfg.n_rot == 64
        and cfg.idx_q_heads == IDX_Q_HEADS
        and cfg.idx_key_dim == IDX_KEY_DIM
        and cfg.idx_block == IDX_BLOCK
        and cfg.n_expert == GFX_N_EXPERT
        and cfg.n_ff == GFX_N_FF
        and cfg.n_ff_shexp == GFX_N_FF
    )


def _gtt_tag_bump_src(name: str = "gtt_tag_bump") -> str:
    """Single-thread in-place monotonic increment of per-rank uint32[1] GTT tag counter."""
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 32)(u32* __restrict__ tag_buf) {{
  if (tid() == 0u) {{
    tag_buf[0] = tag_buf[0] + 1u;
  }}
}}
"""


def _hc_init_r_src(T: int, *, r_bf16: bool = True, name: str = "hc_init_r") -> str:
    """Broadcast token embeddings emb[T, 2560] -> R[T, 4, 2560] (BF16 or F32)."""
    r_ty = "u16" if r_bf16 else "float"
    st = "R[dst] = f32_to_bf16_bits(v);" if r_bf16 else "R[dst] = v;"
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)({r_ty}* __restrict__ R, const float* __restrict__ emb) {{
  const u32 idx = wg_id() * 256u + tid();
  if (idx >= {T * GFX_N_EMBD}u) return;
  const u32 t = idx / {GFX_N_EMBD}u;
  const u32 d = idx - t * {GFX_N_EMBD}u;
  const float v = emb[idx];
  #pragma unroll
  for (u32 c = 0u; c < 4u; ++c) {{
    const u64 dst = ((u64)t * 4ull + (u64)c) * {GFX_N_EMBD}ull + (u64)d;
    {st}
  }}
}}
"""


def _df2_tap_mean_src(T: int, *, r_bf16: bool = True, name: str = "df2_tap_mean") -> str:
    """Strata-exact DFlash2 tap extraction: mean across hc=4 streams of completed R[T, 4, 2560]."""
    r_ty = "u16" if r_bf16 else "float"
    ld = "bf16_to_f32((u32)R[idx])" if r_bf16 else "R[idx]"
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(float* __restrict__ out, const {r_ty}* __restrict__ R) {{
  const u32 idx_td = wg_id() * 256u + tid();
  if (idx_td >= {T * GFX_N_EMBD}u) return;
  const u32 t = idx_td / {GFX_N_EMBD}u;
  const u32 d = idx_td - t * {GFX_N_EMBD}u;
  float s = 0.0f;
  #pragma unroll
  for (u32 c = 0u; c < 4u; ++c) {{
    const u64 idx = ((u64)t * 4ull + (u64)c) * {GFX_N_EMBD}ull + (u64)d;
    s += {ld};
  }}
  out[idx_td] = s * 0.25f;
}}
"""


def _q8_0_emb_lookup_src(
    T: int,
    N: int,
    v0: int,
    v_local: int,
    name: str = "q8_0_emb_lookup",
) -> str:
    """Dequantize local vocab shard Q8_0 token_embd rows for T tokens -> F32[T, N] (0 if out of shard)."""
    assert N % 32 == 0
    nb = N // 32
    row_bytes = nb * Q8_0_BLOCK_BYTES
    return RDNA3_PRELUDE + rf"""
KERNEL({name}, 256)(float* __restrict__ out, const u8* __restrict__ emb_q8, const i32* __restrict__ toks) {{
  const u32 t = wg_id() / {(N + 255) // 256}u;
  const u32 d = (wg_id() % {(N + 255) // 256}u) * 256u + tid();
  if (t >= {T}u || d >= {N}u) return;
  const i32 tid_tok = toks[t];
  const i32 local_row = tid_tok - {v0};
  float val = 0.0f;
  if (local_row >= 0 && local_row < {v_local}) {{
    const u32 blk = d >> 5;
    const u32 sub = d & 31u;
    const u8* bp = emb_q8 + (u64)local_row * {row_bytes}ull + (u64)blk * 34ull;
    const float sc = f16_to_f32(ld_u16(bp));
    const i8 q = (i8)bp[2u + sub];
    val = sc * (float)q;
  }}
  out[(u64)t * {N}ull + (u64)d] = val;
}}
"""


# ---------------------------------------------------------------------------
# 1. GTTMailboxCluster: Coherent Uncached Dual-GPU GTT Mailbox + CPU Fallback
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GTTRegionSpec:
    """Byte offsets & strides for one double-buffered bidirectional GTT mailbox region."""
    name: str
    r0_data_off: int
    r1_data_off: int
    data_slot_stride: int
    r0_flag_off: int
    r1_flag_off: int
    flag_stride_u32: int
    region_start: int
    region_end: int

    @property
    def total_bytes(self) -> int:
        return self.region_end - self.region_start


class GTTMailboxCluster:
    """Single coherent uncached GTT buffer partitioned into 4096B-aligned ping-pong slots.

    Live dual-GPU AMD mode (HCQ2=1):
      - Allocates ONE uncached host Buffer on AMD:0 (`uncached=True, host=True,
        cpu_access=True, nolru=True`) and maps it onto AMD:1 via `get_storage("AMD:1")`.
      - Asserts identical GPU virtual address on both cards.
      - Exposes independent per-card `uint64[8]` VA tables (`build_gtt_va_table`) and
        independent per-card `uint32[1]` `tag_buf` / `err_dev` VRAM counters so HCQ2
        DepsTracker NEVER sees a shared Buffer across AMD:0 and AMD:1!

    CPU / TP=1 mode (DEV=CPU):
      - Allocates one 4096-byte page-aligned anonymous `mmap` buffer and exposes its
        exact host virtual addresses with identical layout, alignment, and VA tables.
    """

    REGION_NAMES: Tuple[str, ...] = (
        "decode_bf16",
        "prefill_q8_0",
        "prefill_q8_1",
        "lm_head",
        "drafter_bf16",
    )

    def __init__(
        self,
        devices: Sequence[str] = ("AMD:0", "AMD:1"),
        *,
        n_embd: int = GFX_N_EMBD,
        max_decode_t: int = 32,
        max_prefill_t: int = 4096,
        max_draft_t: int = 16,
        lm_topk: int = 64,
        flag_stride_u32: int = 1024,  # 1024 * 4 B = 4096 B (1 full page per flag bank)
    ) -> None:
        if len(devices) < 1 or len(devices) > 2:
            raise ValueError(f"GTTMailboxCluster supports 1 or 2 devices, got {devices!r}")
        if n_embd % 32 != 0:
            raise ValueError(f"n_embd={n_embd} must be divisible by 32")

        self.devices: Tuple[str, ...] = tuple(str(d) for d in devices)
        self.tp_size: int = len(self.devices)
        self.n_embd: int = int(n_embd)
        self.max_decode_t: int = int(max_decode_t)
        self.max_prefill_t: int = int(max_prefill_t)
        self.max_draft_t: int = int(max_draft_t)
        self.lm_topk: int = int(lm_topk)
        self.flag_stride_u32: int = max(1024, ((int(flag_stride_u32) + 1023) // 1024) * 1024)
        self.is_amd_dual: bool = (self.tp_size == 2) and all(_is_amd_device(d) for d in self.devices)
        self._closed: bool = False

        # Partition contiguous 4096B-aligned regions with zero overlap
        self.regions: Dict[str, GTTRegionSpec] = {}
        cursor = 0

        def _alloc_region(name: str, data_bytes_per_slot: int) -> int:
            nonlocal cursor
            start = _align4k(cursor)
            stride = _align4k(max(PAGE_ALIGN, data_bytes_per_slot))
            flag_bytes = _align4k(self.flag_stride_u32 * 4)
            r0_data = start
            r1_data = r0_data + 2 * stride
            r0_flag = r1_data + 2 * stride
            r1_flag = r0_flag + 2 * flag_bytes
            end = r1_flag + 2 * flag_bytes
            self.regions[name] = GTTRegionSpec(
                name=name,
                r0_data_off=r0_data,
                r1_data_off=r1_data,
                data_slot_stride=stride,
                r0_flag_off=r0_flag,
                r1_flag_off=r1_flag,
                flag_stride_u32=self.flag_stride_u32,
                region_start=start,
                region_end=end,
            )
            cursor = end
            return end

        # 1. Decode / verify BF16 AllReduce (T <= 32, 2 B/elem)
        _alloc_region("decode_bf16", self.max_decode_t * self.n_embd * 2)

        # 2. Prefill Q8 AllReduce: 2 independent microbatch sets x 2 ping-pong slots
        # Matches gtt_hc.py exact packet size: 36 B per 32 floats (= 144 B per 128 elems)
        q8_row_bytes = (self.n_embd // 32) * GTT_Q8_BLOCK_BYTES
        _alloc_region("prefill_q8_0", self.max_prefill_t * q8_row_bytes)
        _alloc_region("prefill_q8_1", self.max_prefill_t * q8_row_bytes)

        # 3. LM Head top-K / argmax GTT exchange (topk * 8 B/token: [f32 val, i32 global_id])
        _alloc_region("lm_head", self.max_decode_t * self.lm_topk * 8)

        # 4. Drafter (DFlash2 / MTP) BF16 AllReduce (T <= 16)
        _alloc_region("drafter_bf16", self.max_draft_t * self.n_embd * 2)

        # 5. Dedicated 4096-byte watchdog error status page
        self.err_off: int = _align4k(cursor)
        self.total_bytes: int = self.err_off + PAGE_ALIGN

        # Allocate physical backing (coherent uncached GTT on dual AMD, mmap on CPU)
        self._gtt_buf: Optional[Buffer] = None
        self._cpu_mmap: Optional[mmap.mmap] = None
        self._cpu_cview: Optional[Any] = None
        self.base_va: int = 0

        if self.is_amd_dual:
            gtt_buf = Buffer(
                self.devices[0],
                self.total_bytes,
                dtypes.uint8,
                options=BufferSpec(uncached=True, host=True, cpu_access=True, nolru=True),
            ).allocate()
            st0 = gtt_buf.get_storage(self.devices[0])
            st1 = gtt_buf.get_storage(self.devices[1])
            if int(st0.buf) != int(st1.buf) or int(st0.buf) != int(gtt_buf._buf):
                gtt_buf.deallocate()
                raise RuntimeError(
                    f"GTT VA mismatch across ranks: AMD:0={hex(int(st0.buf))} "
                    f"AMD:1={hex(int(st1.buf))} base={hex(int(gtt_buf._buf))}"
                )
            self._gtt_buf = gtt_buf
            self.base_va = int(gtt_buf._buf)
            ctypes.memset(self.base_va, 0, self.total_bytes)
        else:
            mm = mmap.mmap(-1, self.total_bytes)
            cview = (ctypes.c_uint8 * self.total_bytes).from_buffer(mm)
            self._cpu_mmap = mm
            self._cpu_cview = cview
            self.base_va = int(ctypes.addressof(cview))

        self.err_va: int = self.base_va + self.err_off

        # Per-rank cached descriptor VA tables, monotonic tag counters, and device-local error words
        self._va_tables: Dict[Tuple[str, int], Tensor] = {}
        self._tag_bufs: List[Tensor] = []
        self._err_devs: List[Tensor] = []
        self._host_tag_epoch: int = 0
        for r, dev in enumerate(self.devices):
            t_buf = Tensor([0], dtype=dtypes.uint32, device=dev)
            e_buf = Tensor([0], dtype=dtypes.uint32, device=dev)
            if _is_amd_device(dev):
                Tensor.realize(t_buf, e_buf)
            else:
                t_buf.realize()
                e_buf.realize()
            self._tag_bufs.append(t_buf)
            self._err_devs.append(e_buf)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("GTTMailboxCluster has been closed")

    def va_table_values(self, region_name: str, rank: int) -> Tuple[int, ...]:
        """Return the 8-element u64 VA descriptor tuple for `(region_name, rank)`."""
        self._check_open()
        if region_name not in self.regions:
            raise KeyError(f"Unknown GTT region {region_name!r}; expected one of {tuple(self.regions)}")
        if not (0 <= rank < self.tp_size):
            raise ValueError(f"rank={rank} out of range for tp_size={self.tp_size}")
        reg = self.regions[region_name]
        if rank == 0:
            my_data = self.base_va + reg.r0_data_off
            peer_data = self.base_va + (reg.r1_data_off if self.tp_size == 2 else reg.r0_data_off)
            my_flag = self.base_va + reg.r0_flag_off
            peer_flag = self.base_va + (reg.r1_flag_off if self.tp_size == 2 else reg.r0_flag_off)
        else:
            my_data = self.base_va + reg.r1_data_off
            peer_data = self.base_va + reg.r0_data_off
            my_flag = self.base_va + reg.r1_flag_off
            peer_flag = self.base_va + reg.r0_flag_off
        return (
            my_data,
            peer_data,
            my_flag,
            peer_flag,
            self.err_va,
            reg.data_slot_stride,
            reg.flag_stride_u32,
            rank,
        )

    def va_table(self, region_name: str, rank: int) -> Tensor:
        """Return cached per-card uint64[8] VA descriptor Tensor via build_gtt_va_table()."""
        self._check_open()
        key = (region_name, rank)
        if key not in self._va_tables:
            my_d, peer_d, my_f, peer_f, err_v, d_stride, f_stride, rk = self.va_table_values(region_name, rank)
            tbl = build_gtt_va_table(
                my_data_va=my_d,
                peer_data_va=peer_d,
                my_flag_va=my_f,
                peer_flag_va=peer_f,
                err_va=err_v,
                slot_stride_bytes=d_stride,
                flag_stride_u32=f_stride,
                rank=rk,
                device=self.devices[rank],
            )
            tbl.realize()
            self._va_tables[key] = tbl
        return self._va_tables[key]

    def tag_buf(self, rank: int) -> Tensor:
        self._check_open()
        return self._tag_bufs[rank]

    def err_dev(self, rank: int) -> Tensor:
        self._check_open()
        return self._err_devs[rank]

    def bump_tag_uop(self, rank: int) -> Tensor:
        """Return an in-place Ops.PROGRAM increment of `tag_buf[rank]` (JIT-safe on AMD)."""
        self._check_open()
        dev = self.devices[rank]
        arch = get_device_arch(dev)
        tb = self._tag_bufs[rank]
        if _is_amd_device(dev):
            src = _gtt_tag_bump_src("gtt_tag_bump")
            return tb.custom_kernel(fxn=make_program_fxn("gtt_tag_bump", src, 1, 32, Estimates(ops=1, mem=8), arch))[0]
        return tb.assign(tb + 1)

    def bump_tags(self) -> int:
        """Increment all ranks' monotonic tag counters and return the new epoch."""
        self._check_open()
        self._host_tag_epoch += 1
        if self.is_amd_dual:
            ops = [self.bump_tag_uop(r) for r in range(self.tp_size)]
            Tensor.realize(*ops)
        else:
            for r in range(self.tp_size):
                self._tag_bufs[r].assign(
                    Tensor([self._host_tag_epoch], dtype=dtypes.uint32, device=self.devices[r])
                ).realize()
        return self._host_tag_epoch

    def read_watchdog_error(self) -> int:
        """Read coherent 32-bit GTT watchdog error mask (0 == healthy)."""
        self._check_open()
        return int(ctypes.c_uint32.from_address(self.err_va).value)

    def clear_watchdog_error(self) -> None:
        self._check_open()
        ctypes.c_uint32.from_address(self.err_va).value = 0

    def recover_after_error(self) -> Dict[str, Any]:
        """Synchronize all ranks, resync monotonic tag_bufs, zero flag banks, and clear latched watchdog error."""
        self._check_open()
        for dev in self.devices:
            try:
                Device[dev].synchronize()
            except Exception:
                pass
        err_before = self.read_watchdog_error()
        old_tags: List[int] = []
        for r in range(self.tp_size):
            try:
                old_tags.append(int(_tg_buf_copyout(self._tag_bufs[r], (1,))[0]))
            except Exception:
                old_tags.append(self._host_tag_epoch)
        new_epoch = max([self._host_tag_epoch] + old_tags) + 16
        self._host_tag_epoch = new_epoch
        # Zero all flag banks in coherent GTT so no stale flag from an aborted step can match new_epoch
        for reg in self.regions.values():
            flag_bytes = reg.flag_stride_u32 * 4 * 2
            for f_off in (reg.r0_flag_off, reg.r1_flag_off):
                ctypes.memset(self.base_va + f_off, 0, flag_bytes)
        epoch_arr = np.asarray([new_epoch], dtype=np.uint32)
        for r in range(self.tp_size):
            _tg_buf_copyin(self._tag_bufs[r], epoch_arr)
        self.clear_watchdog_error()
        for dev in self.devices:
            try:
                Device[dev].synchronize()
            except Exception:
                pass
        return {"err_before": err_before, "old_tags": old_tags, "new_epoch": new_epoch}

    def read_lm_head_gtt_slot(self, rank: int, T: int, topk: int, tag: int) -> Tuple[np.ndarray, np.ndarray]:
        """Read rank's coherent host GTT LM-head top-K exchange slot `[T, topk]`."""
        self._check_open()
        reg = self.regions["lm_head"]
        slot_set = int(tag) & 1
        off = (reg.r0_data_off if rank == 0 else reg.r1_data_off) + slot_set * reg.data_slot_stride
        va = self.base_va + off
        n_u32 = T * topk * 2
        raw = np.ctypeslib.as_array((ctypes.c_uint32 * n_u32).from_address(va)).copy()
        pairs = raw.reshape(T, topk, 2)
        vals = pairs[:, :, 0].view(np.float32)
        ids = pairs[:, :, 1].view(np.int32)
        return vals, ids

    def layout_summary(self) -> Dict[str, Any]:
        """Return full alignment and byte-budget audit of all GTT mailbox regions."""
        out_regions: Dict[str, Dict[str, int]] = {}
        for name, reg in self.regions.items():
            out_regions[name] = {
                "region_start": reg.region_start,
                "region_end": reg.region_end,
                "total_bytes": reg.total_bytes,
                "r0_data_off": reg.r0_data_off,
                "r1_data_off": reg.r1_data_off,
                "data_slot_stride": reg.data_slot_stride,
                "r0_flag_off": reg.r0_flag_off,
                "r1_flag_off": reg.r1_flag_off,
                "flag_stride_u32": reg.flag_stride_u32,
            }
        return {
            "devices": list(self.devices),
            "is_amd_dual": self.is_amd_dual,
            "base_va": self.base_va,
            "base_aligned_4k": (self.base_va % PAGE_ALIGN) == 0,
            "err_off": self.err_off,
            "err_va": self.err_va,
            "total_bytes": self.total_bytes,
            "total_mib": self.total_bytes / (1024.0 * 1024.0),
            "regions": out_regions,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._va_tables.clear()
        self._tag_bufs.clear()
        self._err_devs.clear()
        if self._gtt_buf is not None:
            try:
                self._gtt_buf.deallocate()
            except Exception:
                pass
            self._gtt_buf = None
        if self._cpu_cview is not None:
            self._cpu_cview = None
        if self._cpu_mmap is not None:
            try:
                self._cpu_mmap.close()
            except Exception:
                pass
            self._cpu_mmap = None

    def __enter__(self) -> "GTTMailboxCluster":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 2. AMDTwoTierKVBacking: Tier-1 VRAM + Tier-2 Pinned Host RAM Backing
# ---------------------------------------------------------------------------
class AMDTwoTierKVBacking(TierBacking):
    """Concrete 2-tier KV + QSA Indexer backing for PagedKVPool.

    Storage layout (layer-major per rank so qsa_kernels.py indexes directly via page_table!):
      - Tier 1 KV VRAM per rank:
            [n_qsa_layers, vram_slots, layer_page_bytes] uint8
        where `layer_page_bytes = page_tokens * kv_heads_per_card * bytes_per_tok_layer_head`
        (= 26,112 B for k8v4 TP=2; 14,336 B for t3tcq TP=2).
      - Tier 1 Indexer VRAM per rank:
            [n_qsa_layers, idx_vram_slots, idx_layer_page_bytes] uint8
        where `idx_layer_page_bytes = indexer_blocks_per_page * idx_key_dim * idx_elem_bytes`
        (= 4,096 B for BF16, 16 blocks x 128 x 2 B).
      - Tier 2 Pinned Host RAM:
        Chunked pinned slabs (lazy on demand by default so startup does not eagerly lock
        37 GiB before long context spills to Tier 2), supporting fast host<->device copies.
    """

    def __init__(
        self,
        spec: KVCodecSpec,
        vram_slots: int,
        ram_slots: int,
        idx_vram_slots: int,
        idx_ram_slots: int,
        *,
        devices: Sequence[str] = ("AMD:0", "AMD:1"),
        idx_key_dim: int = IDX_KEY_DIM,
        lazy_ram: bool = True,
        ram_chunk_pages: int = 64,
    ) -> None:
        if len(devices) != spec.tp_size:
            raise ValueError(f"Expected {spec.tp_size} devices for tp_size={spec.tp_size}, got {devices!r}")
        self.spec = spec
        self.devices: Tuple[str, ...] = tuple(str(d) for d in devices)
        self.tp_size: int = spec.tp_size
        self.n_qsa_layers: int = spec.n_qsa_layers
        self.idx_key_dim: int = int(idx_key_dim)
        self.vram_slots: int = int(vram_slots)
        self.active_vram_slots: int = int(vram_slots)
        self.ram_slots: int = int(ram_slots)
        self.idx_vram_slots: int = int(idx_vram_slots)
        self.idx_ram_slots: int = int(idx_ram_slots)
        self.lazy_ram: bool = bool(lazy_ram)
        self.ram_chunk_pages: int = max(1, int(ram_chunk_pages))
        self.is_amd: bool = all(_is_amd_device(d) for d in self.devices)
        self._closed: bool = False

        self.layer_page_bytes: int = (
            spec.page_tokens * spec.kv_heads_per_card * spec.bytes_per_token_per_layer_per_head
        )
        assert self.layer_page_bytes * self.n_qsa_layers == spec.bytes_per_page_per_card
        self.idx_elem_bytes: int = 2 if spec.indexer_dtype == "bf16" else 4
        # Per-rank full replicated indexer pooled keys per QSA layer per page
        self.idx_layer_page_bytes: int = spec.indexer_blocks_per_page * self.idx_key_dim * self.idx_elem_bytes
        self.idx_page_bytes_per_card: int = self.n_qsa_layers * self.idx_layer_page_bytes
        self.kv_page_bytes_per_card: int = spec.bytes_per_page_per_card

        # Tier 1 VRAM buffers
        self._vram_kv_bufs: List[Any] = []
        self._vram_idx_bufs: List[Any] = []
        self._kv_layer_views: Dict[Tuple[int, int], Tensor] = {}
        self._idx_layer_views: Dict[Tuple[int, int], Tensor] = {}

        if self.is_amd:
            kv_total = self.n_qsa_layers * self.vram_slots * self.layer_page_bytes
            for dev in self.devices:
                kv_b = Buffer(dev, kv_total, dtypes.uint8).allocate()
                self._vram_kv_bufs.append(kv_b)
        else:
            for _ in self.devices:
                self._vram_kv_bufs.append(
                    np.zeros((self.n_qsa_layers, self.vram_slots, self.layer_page_bytes), dtype=np.uint8)
                )
                self._vram_idx_bufs.append(
                    np.zeros((self.n_qsa_layers, self.idx_vram_slots, self.idx_layer_page_bytes), dtype=np.uint8)
                )

        # Tier 2 Host RAM slabs: chunk_id -> [tp_size, n_qsa_layers, chunk_pages, layer_page_bytes]
        self._ram_kv_chunks: Dict[int, np.ndarray] = {}
        self._ram_kv_host_bufs: Dict[int, List[Buffer]] = {}
        self._ram_idx_chunks: Dict[int, np.ndarray] = {}
        if not self.lazy_ram and self.ram_slots > 0:
            n_chunks = math.ceil(self.ram_slots / self.ram_chunk_pages)
            for cid in range(n_chunks):
                self._ensure_ram_kv_chunk(cid)
            n_idx_chunks = math.ceil(max(1, self.idx_ram_slots) / self.ram_chunk_pages)
            for cid in range(n_idx_chunks):
                self._ensure_ram_idx_chunk(cid)

        # Counters for telemetry & verification
        self.vram_to_ram_copies: int = 0
        self.ram_to_vram_copies: int = 0
        self.cow_copies: int = 0
        self.ram_to_ram_copies: int = 0
        self.idx_vram_to_ram_copies: int = 0
        self.idx_ram_to_vram_copies: int = 0
        self.idx_cow_copies: int = 0
        self.zero_ops: int = 0
        self.resize_ops: int = 0

    @classmethod
    def from_pool_config(
        cls,
        model_cfg: ModelConfig,
        kv_cfg: KVPoolConfig,
        *,
        devices: Sequence[str] = ("AMD:0", "AMD:1"),
        tp_size: Optional[int] = None,
        vram_pages_override: Optional[int] = None,
        ram_pages_override: Optional[int] = None,
        indexer_vram_pages_override: Optional[int] = None,
        lazy_ram: bool = True,
    ) -> "AMDTwoTierKVBacking":
        tp = len(devices) if tp_size is None else int(tp_size)
        spec = KVCodecSpec.from_configs(model_cfg, kv_cfg, tp_size=tp)
        if vram_pages_override is not None:
            vram_slots = int(vram_pages_override)
        else:
            vram_bytes = int(kv_cfg.vram_kv_gib_per_card * (1024**3))
            vram_slots = max(1, vram_bytes // spec.bytes_per_page_per_card)
        if ram_pages_override is not None:
            ram_slots = int(ram_pages_override)
        else:
            ram_bytes = int(kv_cfg.ram_kv_gib * (1024**3))
            ram_slots = max(0, ram_bytes // spec.bytes_per_page_global)
        if indexer_vram_pages_override is not None:
            idx_vram_slots = int(indexer_vram_pages_override)
        else:
            max_ctx_pages = max(1, math.ceil(kv_cfg.max_context / kv_cfg.page_tokens))
            idx_vram_slots = max(vram_slots, min(max_ctx_pages, vram_slots + ram_slots))
        idx_ram_slots = max(1, ram_slots)
        return cls(
            spec,
            vram_slots=vram_slots,
            ram_slots=ram_slots,
            idx_vram_slots=idx_vram_slots,
            idx_ram_slots=idx_ram_slots,
            devices=devices,
            idx_key_dim=model_cfg.idx_key_dim,
            lazy_ram=lazy_ram,
        )

    def _ensure_ram_kv_chunk(self, chunk_id: int) -> np.ndarray:
        arr = self._ram_kv_chunks.get(chunk_id)
        if arr is not None:
            return arr
        pages_in_chunk = min(self.ram_chunk_pages, max(1, self.ram_slots - chunk_id * self.ram_chunk_pages))
        if self.is_amd:
            # Allocate pinned host buffers (host=True, nolru=True) for fast SDMA staging
            slab_bytes = self.n_qsa_layers * pages_in_chunk * self.layer_page_bytes
            host_bufs: List[Buffer] = []
            for dev in self.devices:
                hb = Buffer(
                    dev,
                    slab_bytes,
                    dtypes.uint8,
                    options=BufferSpec(host=True, cpu_access=True, nolru=True),
                ).allocate()
                host_bufs.append(hb)
            self._ram_kv_host_bufs[chunk_id] = host_bufs
            arr = np.zeros((self.tp_size, self.n_qsa_layers, pages_in_chunk, self.layer_page_bytes), dtype=np.uint8)
        else:
            arr = np.zeros((self.tp_size, self.n_qsa_layers, pages_in_chunk, self.layer_page_bytes), dtype=np.uint8)
        self._ram_kv_chunks[chunk_id] = arr
        return arr

    def _ensure_ram_idx_chunk(self, chunk_id: int) -> np.ndarray:
        arr = self._ram_idx_chunks.get(chunk_id)
        if arr is not None:
            return arr
        pages_in_chunk = min(self.ram_chunk_pages, max(1, self.idx_ram_slots - chunk_id * self.ram_chunk_pages))
        arr = np.zeros((self.tp_size, self.n_qsa_layers, pages_in_chunk, self.idx_layer_page_bytes), dtype=np.uint8)
        self._ram_idx_chunks[chunk_id] = arr
        return arr

    def _ram_loc(self, ram_slot: int) -> Tuple[int, int]:
        return ram_slot // self.ram_chunk_pages, ram_slot % self.ram_chunk_pages

    def _vram_kv_slice_offset(self, qsa_ord: int, vram_slot: int) -> int:
        return (qsa_ord * self.vram_slots + vram_slot) * self.layer_page_bytes

    def _vram_idx_slice_offset(self, qsa_ord: int, idx_slot: int) -> int:
        return (qsa_ord * self.idx_vram_slots + idx_slot) * self.idx_layer_page_bytes

    def _ensure_kv_stage_gpu(self, rank: int) -> Tuple[Any, Any, Any, Any]:
        if not hasattr(self, "_kv_stage_cache"):
            self._kv_stage_cache: Dict[int, Tuple[Any, Any, Any, Any]] = {}
        if rank not in self._kv_stage_cache:
            from flash_next.kernels.compiler import get_device_arch, make_program_fxn
            from tinygrad.renderer import Estimates
            dev = self.devices[rank]
            arch = get_device_arch(dev)
            n_q = self.n_qsa_layers
            lpb = self.layer_page_bytes
            assert lpb % 4 == 0
            lpb_u32 = lpb // 4
            layer_stride_u32 = (self.vram_slots * lpb) // 4
            total_u32 = n_q * lpb_u32
            stage_buf = Buffer(dev, n_q * lpb, dtypes.uint8).allocate()
            stage_t = Tensor(UOp.from_buffer(stage_buf))
            base_t = Tensor(UOp.from_buffer(self._vram_kv_bufs[rank]))
            slot_hp = _HostPinnedArray(dev, (1,), dtypes.int32, np.int32)
            kn_g = f"kv_page_gather_q{n_q}_l{lpb_u32}_s{layer_stride_u32}"
            src_g = f"""typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void {kn_g}(u32* __restrict__ dst, const u32* __restrict__ src, const i32* __restrict__ slot_dev) {{
  const u32 i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
  if (i >= {total_u32}u) return;
  const u32 q = i / {lpb_u32}u;
  const u32 off = i % {lpb_u32}u;
  const u64 s = (u64)(u32)slot_dev[0];
  dst[i] = src[(u64)q * {layer_stride_u32}ull + s * {lpb_u32}ull + (u64)off];
}}
"""
            kn_s = f"kv_page_scatter_q{n_q}_l{lpb_u32}_s{layer_stride_u32}"
            src_s = f"""typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void {kn_s}(u32* __restrict__ dst, const u32* __restrict__ src, const i32* __restrict__ slot_dev) {{
  const u32 i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
  if (i >= {total_u32}u) return;
  const u32 q = i / {lpb_u32}u;
  const u32 off = i % {lpb_u32}u;
  const u64 s = (u64)(u32)slot_dev[0];
  dst[(u64)q * {layer_stride_u32}ull + s * {lpb_u32}ull + (u64)off] = src[i];
}}
"""
            n_wg = (total_u32 + 255) // 256
            pg = make_program_fxn(kn_g, src_g, n_wg, 256, Estimates(ops=total_u32, mem=n_q * lpb * 2), arch=arch)
            ps = make_program_fxn(kn_s, src_s, n_wg, 256, Estimates(ops=total_u32, mem=n_q * lpb * 2), arch=arch)
            @TinyJit
            def _gather_jit():
                stage_t.custom_kernel(base_t, slot_hp.tensor, fxn=pg)[0].realize()
            @TinyJit
            def _scatter_jit():
                base_t.custom_kernel(stage_t, slot_hp.tensor, fxn=ps)[0].realize()
            self._kv_stage_cache[rank] = (stage_buf, slot_hp, _gather_jit, _scatter_jit)
        return self._kv_stage_cache[rank]

    def _read_vram_kv_slot_np(self, rank: int, vram_slot: int) -> np.ndarray:
        if not self.is_amd:
            return self._vram_kv_bufs[rank][:, vram_slot, :].copy()
        stage_buf, slot_hp, gather_jit, _ = self._ensure_kv_stage_gpu(rank)
        slot_hp.view[0] = int(vram_slot)
        gather_jit()
        return stage_buf.numpy().reshape(self.n_qsa_layers, self.layer_page_bytes).copy()

    def _write_vram_kv_slot_np(self, rank: int, vram_slot: int, data_lq: np.ndarray) -> None:
        arr = np.ascontiguousarray(data_lq, dtype=np.uint8).reshape(self.n_qsa_layers, self.layer_page_bytes)
        if not self.is_amd:
            self._vram_kv_bufs[rank][:, vram_slot, :] = arr
            return
        stage_buf, slot_hp, _, scatter_jit = self._ensure_kv_stage_gpu(rank)
        src_b = Buffer("PYTHON", self.n_qsa_layers * self.layer_page_bytes, dtypes.uint8, opaque=memoryview(arr).cast("B"))
        stage_buf.copy_from(src_b)
        slot_hp.view[0] = int(vram_slot)
        scatter_jit()

    def _ensure_vram_idx_bufs(self) -> None:
        if self.is_amd and not self._vram_idx_bufs:
            idx_total = self.n_qsa_layers * self.idx_vram_slots * self.idx_layer_page_bytes
            for dev in self.devices:
                self._vram_idx_bufs.append(Buffer(dev, idx_total, dtypes.uint8).allocate())

    def _read_vram_idx_slot_np(self, rank: int, idx_slot: int) -> np.ndarray:
        if not self.is_amd:
            return self._vram_idx_bufs[rank][:, idx_slot, :].copy()
        self._ensure_vram_idx_bufs()
        out = np.empty((self.n_qsa_layers, self.idx_layer_page_bytes), dtype=np.uint8)
        base_buf = self._vram_idx_bufs[rank]
        for q in range(self.n_qsa_layers):
            sub = base_buf.view(self.idx_layer_page_bytes, dtypes.uint8, self._vram_idx_slice_offset(q, idx_slot)).allocate()
            out[q] = sub.numpy()
        return out

    def _write_vram_idx_slot_np(self, rank: int, idx_slot: int, data_lq: np.ndarray) -> None:
        arr = np.ascontiguousarray(data_lq, dtype=np.uint8).reshape(self.n_qsa_layers, self.idx_layer_page_bytes)
        if not self.is_amd:
            self._vram_idx_bufs[rank][:, idx_slot, :] = arr
            return
        self._ensure_vram_idx_bufs()
        base_buf = self._vram_idx_bufs[rank]
        for q in range(self.n_qsa_layers):
            sub = base_buf.view(self.idx_layer_page_bytes, dtypes.uint8, self._vram_idx_slice_offset(q, idx_slot)).allocate()
            src_b = Buffer("PYTHON", self.idx_layer_page_bytes, dtypes.uint8, opaque=memoryview(arr[q]).cast("B"))
            sub.copy_from(src_b)

    # ---- Layer-major TinyGrad Tensor views for qsa_kernels.py ----
    def kv_layer_tensor(self, rank: int, qsa_ord: int) -> Tensor:
        """Zero-copy per-rank per-QSA-layer flat uint8 Tensor of Tier-1 KV pages."""
        if not (0 <= rank < self.tp_size) or not (0 <= qsa_ord < self.n_qsa_layers):
            raise IndexError(f"Invalid (rank={rank}, qsa_ord={qsa_ord})")
        key = (rank, qsa_ord)
        if key in self._kv_layer_views:
            return self._kv_layer_views[key]
        layer_bytes = self.vram_slots * self.layer_page_bytes
        if self.is_amd:
            sub = Buffer(
                self.devices[rank],
                layer_bytes,
                dtypes.uint8,
                base=self._vram_kv_bufs[rank],
                offset=qsa_ord * layer_bytes,
            )
            t = Tensor(UOp.from_buffer(sub))
            self._kv_layer_views[key] = t
            return t
        # CPU mode: expose a real CPU TinyGrad Tensor matching the layer's exact byte size
        t = Tensor(self._vram_kv_bufs[rank][qsa_ord].reshape(-1), dtype=dtypes.uint8, device=self.devices[rank])
        self._kv_layer_views[key] = t
        return t

    def idx_layer_tensor(self, rank: int, qsa_ord: int) -> Tensor:
        """Zero-copy per-rank per-QSA-layer BF16 (u16) or F32 Tensor of Indexer pooled keys."""
        if not (0 <= rank < self.tp_size) or not (0 <= qsa_ord < self.n_qsa_layers):
            raise IndexError(f"Invalid (rank={rank}, qsa_ord={qsa_ord})")
        key = (rank, qsa_ord)
        if key in self._idx_layer_views:
            return self._idx_layer_views[key]
        dt = dtypes.uint16 if self.spec.indexer_dtype == "bf16" else dtypes.float32
        layer_bytes = self.idx_vram_slots * self.idx_layer_page_bytes
        n_blocks = self.idx_vram_slots * self.spec.indexer_blocks_per_page
        if self.is_amd:
            sub = Buffer(
                self.devices[rank],
                layer_bytes // self.idx_elem_bytes,
                dt,
                base=self._vram_idx_bufs[rank],
                offset=qsa_ord * layer_bytes,
            )
            t = Tensor(UOp.from_buffer(sub)).reshape(n_blocks, self.idx_key_dim)
            self._idx_layer_views[key] = t
            return t
        np_dt = np.uint16 if self.spec.indexer_dtype == "bf16" else np.float32
        view = self._vram_idx_bufs[rank][qsa_ord].view(np_dt).reshape(n_blocks, self.idx_key_dim)
        t = Tensor(view, dtype=dt, device=self.devices[rank])
        self._idx_layer_views[key] = t
        return t

    # ---- TierBacking Protocol Methods ----
    def copy_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None:
        cid, loc = self._ram_loc(ram_slot)
        chunk = self._ensure_ram_kv_chunk(cid)
        for r in range(self.tp_size):
            chunk[r, :, loc, :] = self._read_vram_kv_slot_np(r, vram_slot)
        self.vram_to_ram_copies += 1

    def copy_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None:
        cid, loc = self._ram_loc(ram_slot)
        chunk = self._ensure_ram_kv_chunk(cid)
        for r in range(self.tp_size):
            self._write_vram_kv_slot_np(r, vram_slot, chunk[r, :, loc, :])
        self.ram_to_vram_copies += 1

    def copy_vram_to_vram(self, src_slot: int, dst_slot: int) -> None:
        for r in range(self.tp_size):
            if not self.is_amd:
                self._vram_kv_bufs[r][:, dst_slot, :] = self._vram_kv_bufs[r][:, src_slot, :]
            else:
                base_buf = self._vram_kv_bufs[r]
                Device[self.devices[r]].synchronize()
                for q in range(self.n_qsa_layers):
                    s_sub = base_buf.view(self.layer_page_bytes, dtypes.uint8, self._vram_kv_slice_offset(q, src_slot)).allocate()
                    d_sub = base_buf.view(self.layer_page_bytes, dtypes.uint8, self._vram_kv_slice_offset(q, dst_slot)).allocate()
                    d_sub.copy_from(s_sub)
                Device[self.devices[r]].synchronize()
        self.cow_copies += 1

    def copy_ram_to_ram(self, src_slot: int, dst_slot: int) -> None:
        sc, sl = self._ram_loc(src_slot)
        dc, dl = self._ram_loc(dst_slot)
        src_chunk = self._ensure_ram_kv_chunk(sc)
        dst_chunk = self._ensure_ram_kv_chunk(dc)
        dst_chunk[:, :, dl, :] = src_chunk[:, :, sl, :]
        self.ram_to_ram_copies += 1

    def copy_idx_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None:
        if self.is_amd and not self._vram_idx_bufs:
            # gfx1100 stores per-sequence BF16 pooled indexer keys in SequenceSlotState.idx_pooled_bf16;
            # never trigger an unbudgeted 768 MiB/card dead _vram_idx_bufs allocation on CoW/demotion!
            self.idx_vram_to_ram_copies += 1
            return
        cid, loc = self._ram_loc(ram_slot)
        chunk = self._ensure_ram_idx_chunk(cid)
        for r in range(self.tp_size):
            chunk[r, :, loc, :] = self._read_vram_idx_slot_np(r, vram_slot)
        self.idx_vram_to_ram_copies += 1

    def copy_idx_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None:
        if self.is_amd and not self._vram_idx_bufs:
            self.idx_ram_to_vram_copies += 1
            return
        cid, loc = self._ram_loc(ram_slot)
        chunk = self._ensure_ram_idx_chunk(cid)
        for r in range(self.tp_size):
            self._write_vram_idx_slot_np(r, vram_slot, chunk[r, :, loc, :])
        self.idx_ram_to_vram_copies += 1

    def copy_idx_vram_to_vram(self, src_slot: int, dst_slot: int) -> None:
        if self.is_amd and not self._vram_idx_bufs:
            self.idx_cow_copies += 1
            return
        for r in range(self.tp_size):
            if not self.is_amd:
                self._vram_idx_bufs[r][:, dst_slot, :] = self._vram_idx_bufs[r][:, src_slot, :]
            else:
                self._ensure_vram_idx_bufs()
                base_buf = self._vram_idx_bufs[r]
                for q in range(self.n_qsa_layers):
                    s_sub = base_buf.view(self.idx_layer_page_bytes, dtypes.uint8, self._vram_idx_slice_offset(q, src_slot)).allocate()
                    d_sub = base_buf.view(self.idx_layer_page_bytes, dtypes.uint8, self._vram_idx_slice_offset(q, dst_slot)).allocate()
                    d_sub.copy_from(s_sub)
        self.idx_cow_copies += 1

    def write_kv(self, tier: TierName, slot: int, data: np.ndarray) -> None:
        flat = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
        expected_global = self.tp_size * self.kv_page_bytes_per_card
        if flat.size == expected_global:
            per_rank = flat.reshape(self.tp_size, self.n_qsa_layers, self.layer_page_bytes)
        elif flat.size == self.kv_page_bytes_per_card:
            single = flat.reshape(self.n_qsa_layers, self.layer_page_bytes)
            per_rank = np.broadcast_to(single[None, :, :], (self.tp_size, self.n_qsa_layers, self.layer_page_bytes))
        else:
            raise ValueError(
                f"write_kv payload size {flat.size} must be {expected_global} (global) or "
                f"{self.kv_page_bytes_per_card} (per-card)"
            )
        if tier == "vram":
            for r in range(self.tp_size):
                self._write_vram_kv_slot_np(r, slot, per_rank[r])
        else:
            cid, loc = self._ram_loc(slot)
            chunk = self._ensure_ram_kv_chunk(cid)
            chunk[:, :, loc, :] = per_rank

    def read_kv(self, tier: TierName, slot: int) -> np.ndarray:
        if tier == "vram":
            parts = [self._read_vram_kv_slot_np(r, slot) for r in range(self.tp_size)]
            return np.stack(parts, axis=0).reshape(-1)
        cid, loc = self._ram_loc(slot)
        chunk = self._ensure_ram_kv_chunk(cid)
        return chunk[:, :, loc, :].copy().reshape(-1)

    def write_indexer(self, tier: TierName, slot: int, data: np.ndarray) -> None:
        flat = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
        expected_card = self.idx_page_bytes_per_card
        expected_global = self.tp_size * expected_card
        if flat.size == expected_global:
            per_rank = flat.reshape(self.tp_size, self.n_qsa_layers, self.idx_layer_page_bytes)
        elif flat.size == expected_card:
            single = flat.reshape(self.n_qsa_layers, self.idx_layer_page_bytes)
            per_rank = np.broadcast_to(single[None, :, :], (self.tp_size, self.n_qsa_layers, self.idx_layer_page_bytes))
        elif flat.size == self.spec.indexer_bytes_per_page_global:
            # Compat with KVCodecSpec.indexer_bytes_per_page_global (same as expected_card for replicated idx)
            single = flat.reshape(self.n_qsa_layers, self.idx_layer_page_bytes)
            per_rank = np.broadcast_to(single[None, :, :], (self.tp_size, self.n_qsa_layers, self.idx_layer_page_bytes))
        else:
            raise ValueError(
                f"write_indexer payload size {flat.size} incompatible with page bytes {expected_card}"
            )
        if tier == "vram":
            for r in range(self.tp_size):
                self._write_vram_idx_slot_np(r, slot, per_rank[r])
        else:
            cid, loc = self._ram_loc(slot)
            chunk = self._ensure_ram_idx_chunk(cid)
            chunk[:, :, loc, :] = per_rank

    def read_indexer(self, tier: TierName, slot: int) -> np.ndarray:
        if tier == "vram":
            return self._read_vram_idx_slot_np(0, slot).reshape(-1)
        cid, loc = self._ram_loc(slot)
        chunk = self._ensure_ram_idx_chunk(cid)
        return chunk[0, :, loc, :].copy().reshape(-1)

    def zero_vram_page(self, vram_slot: int, *, zero_indexer: bool = True) -> None:
        """Zero all QSA layers of a Tier-1 VRAM KV page (and optionally its indexer slot)."""
        zeros_kv = np.zeros((self.n_qsa_layers, self.layer_page_bytes), dtype=np.uint8)
        for r in range(self.tp_size):
            self._write_vram_kv_slot_np(r, vram_slot, zeros_kv)
        if zero_indexer and vram_slot < self.idx_vram_slots:
            zeros_idx = np.zeros((self.n_qsa_layers, self.idx_layer_page_bytes), dtype=np.uint8)
            for r in range(self.tp_size):
                self._write_vram_idx_slot_np(r, vram_slot, zeros_idx)
        self.zero_ops += 1

    def resize_vram(self, new_vram_slots: int) -> int:
        """Adjust active Tier-1 VRAM slot ceiling for Elastic Vision shrink/restore.

        When shrinking below physical capacity, records the reduced active watermark
        (reclaimed pages are demoted by PagedKVPool.shrink_vram_by_bytes). When restoring,
        zeros newly re-admitted slots and returns the active VRAM byte budget per card.
        """
        new_cap = max(0, min(int(new_vram_slots), self.vram_slots))
        prev = self.active_vram_slots
        if new_cap > prev:
            for s in range(prev, new_cap):
                self.zero_vram_page(s, zero_indexer=False)
        self.active_vram_slots = new_cap
        self.resize_ops += 1
        return self.active_vram_slots * self.kv_page_bytes_per_card

    @property
    def vram_kv_bytes_per_card(self) -> int:
        return self.active_vram_slots * self.kv_page_bytes_per_card

    @property
    def vram_idx_bytes_per_card(self) -> int:
        return self.idx_vram_slots * self.idx_page_bytes_per_card

    def stats(self) -> Dict[str, Any]:
        return {
            "is_amd": self.is_amd,
            "tp_size": self.tp_size,
            "codec": self.spec.codec,
            "vram_slots": self.vram_slots,
            "active_vram_slots": self.active_vram_slots,
            "ram_slots": self.ram_slots,
            "idx_vram_slots": self.idx_vram_slots,
            "vram_kv_bytes_per_card": self.vram_kv_bytes_per_card,
            "vram_idx_bytes_per_card": self.vram_idx_bytes_per_card,
            "ram_chunks_allocated": len(self._ram_kv_chunks),
            "vram_to_ram_copies": self.vram_to_ram_copies,
            "ram_to_vram_copies": self.ram_to_vram_copies,
            "cow_copies": self.cow_copies,
            "zero_ops": self.zero_ops,
            "resize_ops": self.resize_ops,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._kv_layer_views.clear()
        self._idx_layer_views.clear()
        if self.is_amd:
            for b in self._vram_kv_bufs:
                try:
                    b.deallocate()
                except Exception:
                    pass
            for b in self._vram_idx_bufs:
                try:
                    b.deallocate()
                except Exception:
                    pass
            for bufs in self._ram_kv_host_bufs.values():
                for b in bufs:
                    try:
                        b.deallocate()
                    except Exception:
                        pass
        self._vram_kv_bufs.clear()
        self._vram_idx_bufs.clear()
        self._ram_kv_host_bufs.clear()
        self._ram_kv_chunks.clear()
        self._ram_idx_chunks.clear()


# ---------------------------------------------------------------------------
# 3. SequenceSlotState: Per-Sequence Recurrent, Snapshot & Paged-Attn State
# ---------------------------------------------------------------------------
def _encode_ckpt_meta(
    ple_prev_tokens: Sequence[int],
    idx_tails: Optional[np.ndarray],
    idx_deads: Optional[np.ndarray],
    qsa_kv_pack: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """Pack extra recurrent boundary metadata into a flat uint8 array for RecurrentCheckpoint."""
    prev_arr = np.asarray([int(t) for t in ple_prev_tokens], dtype=np.int32)
    t_arr = np.zeros((0,), dtype=np.float32) if idx_tails is None else np.ascontiguousarray(idx_tails, dtype=np.float32)
    d_arr = np.zeros((0,), dtype=np.float32) if idx_deads is None else np.ascontiguousarray(idx_deads, dtype=np.float32)
    # Tag 1 is the original float32 reference format. Keep device BF16
    # bit patterns as uint16 (tag 2), avoiding a full prefix expansion.
    has_qsa = 0 if qsa_kv_pack is None else (2 if qsa_kv_pack[2].dtype == np.uint16 else 1)
    chunks: List[bytes] = [
        _CKPT_META_MAGIC,
        struct.pack(
            "<iiiiii",
            len(prev_arr),
            t_arr.ndim,
            d_arr.ndim,
            has_qsa,
            t_arr.nbytes,
            d_arr.nbytes,
        ),
        struct.pack(f"<{t_arr.ndim}i", *t_arr.shape) if t_arr.ndim else b"",
        struct.pack(f"<{d_arr.ndim}i", *d_arr.shape) if d_arr.ndim else b"",
        prev_arr.tobytes(),
        t_arr.tobytes(),
        d_arr.tobytes(),
    ]
    if qsa_kv_pack is not None:
        k_arr, v_arr, p_arr = (
            np.ascontiguousarray(qsa_kv_pack[0], dtype=np.float32),
            np.ascontiguousarray(qsa_kv_pack[1], dtype=np.float32),
            np.ascontiguousarray(qsa_kv_pack[2], dtype=np.uint16 if has_qsa == 2 else np.float32),
        )
        chunks.append(struct.pack("<iii", k_arr.ndim, v_arr.ndim, p_arr.ndim))
        chunks.append(struct.pack(f"<{k_arr.ndim}i", *k_arr.shape))
        chunks.append(struct.pack(f"<{v_arr.ndim}i", *v_arr.shape))
        chunks.append(struct.pack(f"<{p_arr.ndim}i", *p_arr.shape))
        chunks.append(struct.pack("<QQQ", k_arr.nbytes, v_arr.nbytes, p_arr.nbytes))
        chunks.append(k_arr.tobytes())
        chunks.append(v_arr.tobytes())
        header = b"".join(chunks)
        packed = np.empty(len(header) + p_arr.nbytes, dtype=np.uint8)
        packed[:len(header)] = np.frombuffer(header, dtype=np.uint8)
        packed[len(header):] = p_arr.view(np.uint8).reshape(-1)
        return packed
    return np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()


def _decode_ckpt_meta(arr: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
    if arr is None:
        return None
    raw = memoryview(np.ascontiguousarray(arr, dtype=np.uint8).reshape(-1))
    if len(raw) < len(_CKPT_META_MAGIC) + 24 or raw[: len(_CKPT_META_MAGIC)] != _CKPT_META_MAGIC:
        return None
    off = len(_CKPT_META_MAGIC)
    n_prev, t_ndim, d_ndim, has_qsa, t_nb, d_nb = struct.unpack_from("<iiiiii", raw, off)
    off += 24
    t_shape = struct.unpack_from(f"<{t_ndim}i", raw, off) if t_ndim else ()
    off += 4 * t_ndim
    d_shape = struct.unpack_from(f"<{d_ndim}i", raw, off) if d_ndim else ()
    off += 4 * d_ndim
    prev_toks = np.frombuffer(raw, dtype=np.int32, count=n_prev, offset=off).tolist()
    off += 4 * n_prev
    idx_tails = (
        np.frombuffer(raw, dtype=np.float32, count=t_nb // 4, offset=off).reshape(t_shape).copy()
        if t_nb > 0
        else None
    )
    off += t_nb
    idx_deads = (
        np.frombuffer(raw, dtype=np.float32, count=d_nb // 4, offset=off).reshape(d_shape).copy()
        if d_nb > 0
        else None
    )
    off += d_nb
    out: Dict[str, Any] = {
        "ple_prev_tokens": prev_toks,
        "idx_tails": idx_tails,
        "idx_deads": idx_deads,
        "qsa_kv_pack": None,
    }
    if has_qsa:
        k_nd, v_nd, p_nd = struct.unpack_from("<iii", raw, off)
        off += 12
        k_sh = struct.unpack_from(f"<{k_nd}i", raw, off)
        off += 4 * k_nd
        v_sh = struct.unpack_from(f"<{v_nd}i", raw, off)
        off += 4 * v_nd
        p_sh = struct.unpack_from(f"<{p_nd}i", raw, off)
        off += 4 * p_nd
        k_nb, v_nb, p_nb = struct.unpack_from("<QQQ", raw, off)
        off += 24
        k_arr = np.frombuffer(raw, dtype=np.float32, count=k_nb // 4, offset=off).reshape(k_sh).copy()
        off += k_nb
        v_arr = np.frombuffer(raw, dtype=np.float32, count=v_nb // 4, offset=off).reshape(v_sh).copy()
        off += v_nb
        p_dtype = np.dtype(np.uint16 if has_qsa == 2 else np.float32)
        p_arr = np.frombuffer(raw, dtype=p_dtype, count=p_nb // p_dtype.itemsize, offset=off).reshape(p_sh).copy()
        out["qsa_kv_pack"] = (k_arr, v_arr, p_arr)
    return out



def _tg_buf_copyin(tensor: Any, arr: np.ndarray, *, offset_elems: int = 0) -> None:
    """Copy host numpy array directly into a realized TinyGrad Tensor buffer (0 temp VRAM, 0 LLVM compile)."""
    from tinygrad.device import Buffer as _TGBuffer
    arr_c = np.ascontiguousarray(arr)
    buf = tensor.uop.buffer
    ne = int(arr_c.size)
    off_b = int(offset_elems) * int(buf.dtype.itemsize)
    dst = buf if (off_b == 0 and ne == buf.size) else buf.view(ne, buf.dtype, off_b).allocate()
    src_b = _TGBuffer("PYTHON", ne, buf.dtype, opaque=memoryview(arr_c).cast("B"))
    dst.copy_from(src_b)


def _tg_buf_copyout(tensor: Any, shape: Tuple[int, ...], *, offset_elems: int = 0) -> np.ndarray:
    """Copy a slice of a realized TinyGrad Tensor buffer directly to host numpy (0 LLVM compile)."""
    buf = tensor.uop.buffer
    ne = int(np.prod(shape))
    off_b = int(offset_elems) * int(buf.dtype.itemsize)
    v = buf if (off_b == 0 and ne == buf.size) else buf.view(ne, buf.dtype, off_b).allocate()
    return v.numpy().reshape(shape).copy()


_KFD_ACQUIRE_VM_GUARD_INSTALLED = False


def install_amd_kfd_acquire_vm_guard(delay_s: float = 0.15) -> None:
    """Guard against upstream Linux amdgpu_vm_make_compute() race on KFD init.

    Opening /dev/dri/renderD* queues an async SDMA root page-directory clear; calling
    AMDKFD_IOC_ACQUIRE_VM immediately can race so the SDMA clear wipes the KFD CWSR trap
    handler PTE at AMDGPU_VA_RESERVED_TRAP_START (0x0000ffffffbf0000), later causing
    SQC (inst) 0x008012B1 page faults and MODE1 GPU resets on first wave preemption.
    """
    global _KFD_ACQUIRE_VM_GUARD_INSTALLED
    if _KFD_ACQUIRE_VM_GUARD_INSTALLED:
        return
    try:
        from tinygrad.runtime import ops_amd as _ops_amd
        _kfd_mod = getattr(_ops_amd, "kfd", None)
        if _kfd_mod is not None and not getattr(_kfd_mod, "_fn_acquire_vm_guarded", False):
            _orig_acq = _kfd_mod.AMDKFD_IOC_ACQUIRE_VM
            def _guarded_acquire_vm(*a, **kw):
                time.sleep(delay_s)
                return _orig_acq(*a, **kw)
            _kfd_mod.AMDKFD_IOC_ACQUIRE_VM = _guarded_acquire_vm
            _kfd_mod._fn_acquire_vm_guarded = True
    except Exception:
        pass
    _KFD_ACQUIRE_VM_GUARD_INSTALLED = True


def _gfx_fill_u32_inplace(tensor: Any, val_u32: int = 0) -> Any:
    """Fill a realized TinyGrad Tensor buffer in-place on GPU at HBM bandwidth (0 PCIe DMA)."""
    from flash_next.kernels.compiler import get_device_arch, make_program_fxn
    from tinygrad.renderer import Estimates
    flat = tensor.reshape(-1)
    nbytes = int(flat.numel()) * int(flat.dtype.itemsize)
    assert nbytes % 4 == 0, f"buffer nbytes {nbytes} not 4-byte aligned"
    n_u32 = nbytes // 4
    dev = flat.device
    if dev == "CPU":
        # CPU fixtures build the same slab views without an AMD compiler.
        np.frombuffer(flat.uop.buffer.as_memoryview(allow_zero_copy=True), dtype=np.uint32).fill(val_u32)
        return tensor
    arch = get_device_arch(dev)
    kname = f"gfx_fill_u32_n{n_u32}_v{val_u32 & 0xffffffff:x}"
    ksrc = f"""typedef unsigned int u32;
extern "C" __attribute__((global)) __attribute__((amdgpu_flat_work_group_size(256, 256)))
void {kname}(u32* __restrict__ dst) {{
  const u32 i = __builtin_amdgcn_workgroup_id_x() * 256u + __builtin_amdgcn_workitem_id_x();
  if (i < {n_u32}u) dst[i] = {val_u32 & 0xffffffff}u;
}}
"""
    n_wg = (n_u32 + 255) // 256
    prog = make_program_fxn(kname, ksrc, n_wg, 256, Estimates(ops=n_u32, mem=nbytes), arch=arch)
    return flat.custom_kernel(fxn=prog)[0]


class SequenceSlotState:
    """All per-sequence recurrent, paged-attention, and speculative-snapshot buffers.

    Supports both:
      - `mode="gfx1100"`: device-resident TinyGrad Tensors on AMD:0 & AMD:1 for zero-copy
        custom kernel execution and instant GPU-side speculative rollback.
      - `mode="generic"`: per-rank sharded NumPy/TinyGrad arrays for scaled reference
        parity and 100% CPU-only execution.
    """

    def __init__(
        self,
        seq_id: int,
        slot_idx: int,
        model_cfg: ModelConfig,
        kv_cfg: KVPoolConfig,
        *,
        devices: Sequence[str],
        mode: Literal["gfx1100", "generic"] = "generic",
        max_spec_k: int = 16,
        max_seq_generic: int = 4096,
        seed: Optional[int] = None,
        init_idx_cap: int = 32770,
    ) -> None:
        self.seq_id: int = int(seq_id)
        self.slot_idx: int = int(slot_idx)
        self.cfg: ModelConfig = model_cfg
        self.kv_cfg: KVPoolConfig = kv_cfg
        self.devices: Tuple[str, ...] = tuple(str(d) for d in devices)
        self.tp_size: int = len(self.devices)
        self.mode: Literal["gfx1100", "generic"] = mode
        self.max_spec_k: int = int(max_spec_k)
        self.gdn_dtype: Literal["fp32", "fp16"] = kv_cfg.gdn_state_dtype
        self.specs: List[ShardingSpec] = [ShardingSpec.for_rank(model_cfg, r, self.tp_size) for r in range(self.tp_size)]

        # Authoritative model-forward position cursor & token histories
        self.model_pos: int = 0
        self.token_history: List[int] = []
        self.generated_history: List[int] = []
        self.ple_prev_tokens: List[int] = [TOKEN_NULL] * (model_cfg.ple_ngram_size - 1)
        self.rng: np.random.Generator = np.random.default_rng(seed if seed is not None else (seq_id * 1000003 + 7))

        # Geometry per rank
        self.n_gdn: int = model_cfg.n_gdn_layers
        self.n_qsa: int = model_cfg.n_qsa_layers
        self.S: int = model_cfg.ssm_state_size
        self.h_k_local: int = len(self.specs[0].gdn_k_heads)
        self.h_v_local: int = len(self.specs[0].gdn_v_heads)
        self.c_local: int = (2 * self.h_k_local + self.h_v_local) * self.S
        self.max_pages: int = max(1, math.ceil(kv_cfg.max_context / kv_cfg.page_tokens))
        raw_idx_blocks = max(1, math.ceil(kv_cfg.max_context / model_cfg.idx_block) + 2)
        self._raw_idx_blocks: int = raw_idx_blocks
        # Dynamic bucketed indexer growth: start lean at 32K (8194 blocks = 24 MiB/card) and grow on demand
        # through (8194 -> 32770 -> 131074 -> 262146) up to 1M context via ensure_idx_capacity().
        self.max_idx_blocks: int = min(raw_idx_blocks, int(init_idx_cap)) if mode == "gfx1100" else raw_idx_blocks

        # Device / host containers
        self.gdn_states: List[List[Any]] = []
        self.gdn_conv_states: List[List[Any]] = []
        self.gdn_snap_states: List[List[Optional[Any]]] = []
        self.gdn_snap_convs: List[List[Optional[Any]]] = []
        self.ple_hist: List[Any] = []
        self.ple_snap_hist: List[Optional[Any]] = []

        # QSA Indexer & KV state
        self.idx_pooled_bf16: List[List[Any]] = []
        self.idx_tail: List[List[Any]] = []
        self.idx_dead: List[List[Any]] = []
        self.idx_snap_tail: List[List[Optional[np.ndarray]]] = []
        self.idx_snap_dead: List[List[Optional[np.ndarray]]] = []
        self.page_table_dev: List[Any] = []
        self._last_pt_np: Optional[np.ndarray] = None
        self._snap_gfx_ple_prev: List[List[int]] = []
        self._last_snap_jit_key: Optional[Any] = None

        # Generic/reference per-rank QSA KV + QsaIndexerState
        self.max_seq_generic: int = int(max_seq_generic)
        self.qsa_k_cache: List[List[np.ndarray]] = []
        self.qsa_v_cache: List[List[np.ndarray]] = []
        self.qsa_indexer: List[List[QsaIndexerState]] = []
        self._snap_generic_gdn: List[List[Optional[np.ndarray]]] = []
        self._snap_generic_conv: List[List[Optional[np.ndarray]]] = []
        self._snap_generic_ple: List[Optional[np.ndarray]] = []
        self._snap_generic_ple_prev: List[List[int]] = []
        self._snap_generic_idx: List[List[List[Tuple[np.ndarray, np.ndarray, int]]]] = []

        if self.mode == "gfx1100":
            self._init_gfx1100_buffers()
        else:
            self._init_generic_buffers()

    def _init_gfx1100_buffers(self) -> None:
        tg_s_dt = dtypes.float32 if self.gdn_dtype == "fp32" else dtypes.float16
        s_item = 4 if self.gdn_dtype == "fp32" else 2
        d_conv_m1 = self.cfg.ssm_d_conv - 1
        gdn_one_b = self.h_v_local * self.S * self.S * s_item
        conv_one_b = self.c_local * d_conv_m1 * 4
        ple_b = self.cfg.hc_dim * self.cfg.ple_hist_rows * 4
        tail_one_b = 3 * self.cfg.idx_key_dim * 4
        dead_one_b = self.cfg.idx_key_dim * 4

        def _a256(n: int) -> int:
            return ((n + 255) // 256) * 256

        off_gdn = 0
        off_conv = _a256(off_gdn + self.n_gdn * gdn_one_b)
        off_ple = _a256(off_conv + self.n_gdn * conv_one_b)
        off_tail = _a256(off_ple + ple_b)
        off_dead = _a256(off_tail + self.n_qsa * tail_one_b)
        slab_bytes = _a256(off_dead + self.n_qsa * dead_one_b)
        self._slab_layout = {
            "off_gdn": off_gdn, "gdn_one_b": gdn_one_b,
            "off_conv": off_conv, "conv_one_b": conv_one_b,
            "off_ple": off_ple, "ple_b": ple_b,
            "off_tail": off_tail, "tail_one_b": tail_one_b,
            "off_dead": off_dead, "dead_one_b": dead_one_b,
            "slab_bytes": slab_bytes,
        }
        self._recurrent_slabs: List[Any] = []
        self._recurrent_slab_tensors: List[Tensor] = []

        for r, dev in enumerate(self.devices):
            slab = Buffer(dev, slab_bytes, dtypes.uint8).allocate()
            slab_t = Tensor(UOp.from_buffer(slab))
            _gfx_fill_u32_inplace(slab_t, 0).realize()
            self._recurrent_slabs.append(slab)
            self._recurrent_slab_tensors.append(slab_t)

            r_gdn = [
                Tensor(UOp.from_buffer(
                    Buffer(dev, self.h_v_local * self.S * self.S, tg_s_dt, base=slab, offset=off_gdn + g * gdn_one_b)
                )).reshape(self.h_v_local, self.S, self.S)
                for g in range(self.n_gdn)
            ]
            r_conv = [
                Tensor(UOp.from_buffer(
                    Buffer(dev, self.c_local * d_conv_m1, dtypes.float32, base=slab, offset=off_conv + g * conv_one_b)
                )).reshape(self.c_local, d_conv_m1)
                for g in range(self.n_gdn)
            ]
            self.gdn_states.append(r_gdn)
            self.gdn_conv_states.append(r_conv)
            self.gdn_snap_states.append([None] * self.n_gdn)
            self.gdn_snap_convs.append([None] * self.n_gdn)
            self.ple_hist.append(
                Tensor(UOp.from_buffer(
                    Buffer(dev, self.cfg.hc_dim * self.cfg.ple_hist_rows, dtypes.float32, base=slab, offset=off_ple)
                )).reshape(self.cfg.hc_dim, self.cfg.ple_hist_rows)
            )
            self.ple_snap_hist.append(None)

            r_idx_p = [
                Tensor.zeros(self.max_idx_blocks, self.cfg.idx_key_dim, dtype=dtypes.uint16, device=dev).realize()
                for _ in range(self.n_qsa)
            ]
            r_idx_t = [
                Tensor(UOp.from_buffer(
                    Buffer(dev, 3 * self.cfg.idx_key_dim, dtypes.float32, base=slab, offset=off_tail + q * tail_one_b)
                )).reshape(3, self.cfg.idx_key_dim)
                for q in range(self.n_qsa)
            ]
            r_idx_d = [
                Tensor(UOp.from_buffer(
                    Buffer(dev, self.cfg.idx_key_dim, dtypes.float32, base=slab, offset=off_dead + q * dead_one_b)
                )).reshape(self.cfg.idx_key_dim)
                for q in range(self.n_qsa)
            ]
            self.idx_pooled_bf16.append(r_idx_p)
            self.idx_tail.append(r_idx_t)
            self.idx_dead.append(r_idx_d)
            self.idx_snap_tail.append([None] * self.n_qsa)
            self.idx_snap_dead.append([None] * self.n_qsa)
            self.page_table_dev.append(Tensor.full((self.max_pages,), -1, dtype=dtypes.int32, device=dev).realize())

    def _init_generic_buffers(self) -> None:
        np_s_dt = np.float32 if self.gdn_dtype == "fp32" else np.float16
        max_blocks = (self.max_seq_generic // self.cfg.idx_block) + 4
        for r in range(self.tp_size):
            spec = self.specs[r]
            n_kv_local = len(spec.qsa_kv_heads)
            self.gdn_states.append(
                [np.zeros((self.h_v_local, self.S, self.S), dtype=np_s_dt) for _ in range(self.n_gdn)]
            )
            self.gdn_conv_states.append(
                [np.zeros((self.c_local, self.cfg.ssm_d_conv - 1), dtype=np.float32) for _ in range(self.n_gdn)]
            )
            self.ple_hist.append(np.zeros((self.cfg.hc_dim, self.cfg.ple_hist_rows), dtype=np.float32))
            self.qsa_k_cache.append(
                [np.zeros((self.max_seq_generic, n_kv_local, self.cfg.head_dim), dtype=np.float32) for _ in range(self.n_qsa)]
            )
            self.qsa_v_cache.append(
                [np.zeros((self.max_seq_generic, n_kv_local, self.cfg.head_dim), dtype=np.float32) for _ in range(self.n_qsa)]
            )
            self.qsa_indexer.append(
                [QsaIndexerState(self.cfg.idx_key_dim, self.cfg.idx_block, max_blocks) for _ in range(self.n_qsa)]
            )
            self._snap_generic_gdn.append([None] * self.n_gdn)
            self._snap_generic_conv.append([None] * self.n_gdn)
            self._snap_generic_ple.append(None)
            self._snap_generic_idx.append([[] for _ in range(self.n_qsa)])

    def ensure_generic_capacity(self, needed_tokens: int) -> None:
        if self.mode != "generic" or needed_tokens <= self.max_seq_generic:
            return
        new_cap = max(needed_tokens + 256, self.max_seq_generic * 2)
        new_blocks = (new_cap // self.cfg.idx_block) + 4
        for r in range(self.tp_size):
            for q in range(self.n_qsa):
                old_k = self.qsa_k_cache[r][q]
                old_v = self.qsa_v_cache[r][q]
                nk = np.zeros((new_cap,) + old_k.shape[1:], dtype=np.float32)
                nv = np.zeros((new_cap,) + old_v.shape[1:], dtype=np.float32)
                nk[: old_k.shape[0]] = old_k
                nv[: old_v.shape[0]] = old_v
                self.qsa_k_cache[r][q] = nk
                self.qsa_v_cache[r][q] = nv
                idx_st = self.qsa_indexer[r][q]
                if idx_st.pooled.shape[0] < new_blocks:
                    npool = np.zeros((new_blocks, self.cfg.idx_key_dim), dtype=np.float32)
                    npool[: idx_st.pooled.shape[0]] = idx_st.pooled
                    idx_st.pooled = npool
        self.max_seq_generic = new_cap

    def needed_idx_bucket(self, target_pos: int) -> int:
        if self.mode != "gfx1100":
            return self.max_idx_blocks
        needed = min(self._raw_idx_blocks, max(1, (int(target_pos) // self.cfg.idx_block) + 4))
        if needed <= self.max_idx_blocks:
            return self.max_idx_blocks
        buckets = (8194, 32770, 65538, 131074, 262146)
        for b in buckets:
            if b >= needed:
                return min(b, self._raw_idx_blocks)
        return self._raw_idx_blocks

    def ensure_idx_capacity(self, target_pos: int) -> bool:
        """Dynamically grow `idx_pooled_bf16` with ZERO double-buffering VRAM peak.

        Buckets: 32K (24M) -> 128K (96M) -> 256K (192M) -> 512K (384M) -> 1M (768M).
        Copies only the active prefix to host RAM, releases old GPU tensors and allocator cache
        BEFORE allocating the larger tensors, then copies the prefix back via direct Buffer DMA.
        """
        if self.mode != "gfx1100":
            self.ensure_generic_capacity(int(target_pos) + 64)
            return False
        new_cap = self.needed_idx_bucket(target_pos)
        if new_cap <= self.max_idx_blocks:
            return False
        old_blocks = self.max_idx_blocks
        n_copy = min(old_blocks, max(0, (int(self.model_pos) // self.cfg.idx_block) + 4))
        for dev in self.devices:
            Device[dev].synchronize()
        # 1. Stage only valid prefix to host RAM (idx_pooled is replicated across ranks, so rank 0 suffices)
        staged: Optional[List[np.ndarray]] = None
        if n_copy > 0 and self.idx_pooled_bf16 and self.idx_pooled_bf16[0]:
            staged = [
                _tg_buf_copyout(self.idx_pooled_bf16[0][q], (n_copy, self.cfg.idx_key_dim))
                for q in range(self.n_qsa)
            ]
        # 2. Release ALL old GPU idx_pooled tensors & reclaim VRAM cache BEFORE allocating larger bucket!
        for r in range(len(self.devices)):
            self.idx_pooled_bf16[r] = []
        gc.collect()
        for dev in self.devices:
            alloc = getattr(Device[dev], "allocator", None)
            if alloc is not None and hasattr(alloc, "free_cache"):
                alloc.free_cache()
        # 3. Allocate new bucket tensors and restore valid prefix with direct Buffer DMA
        for r, dev in enumerate(self.devices):
            r_new: List[Tensor] = []
            for q in range(self.n_qsa):
                new_t = Tensor.zeros(new_cap, self.cfg.idx_key_dim, dtype=dtypes.uint16, device=dev).realize()
                if staged is not None and n_copy > 0:
                    _tg_buf_copyin(new_t, staged[q])
                r_new.append(new_t)
            self.idx_pooled_bf16[r] = r_new
        for dev in self.devices:
            Device[dev].synchronize()
        self.max_idx_blocks = new_cap
        return True

    def sync_page_table(self, vram_page_table: np.ndarray) -> None:
        """Update per-rank device page table in-place from PagedKVPool.get_vram_page_table()."""
        if self.mode != "gfx1100":
            return
        pt = np.full((self.max_pages,), -1, dtype=np.int32)
        n = min(len(vram_page_table), self.max_pages)
        if n > 0:
            pt[:n] = np.asarray(vram_page_table[:n], dtype=np.int32)
        if self._last_pt_np is not None and np.array_equal(self._last_pt_np, pt):
            return
        self._last_pt_np = pt.copy()
        for r, dev in enumerate(self.devices):
            _tg_buf_copyin(self.page_table_dev[r], pt)
        for dev in self.devices:
            Device[dev].synchronize()

    def reset_for_seq(self, seq_id: int, seed: Optional[int] = None) -> None:
        """Reset recurrent, indexer, and page-table buffers IN-PLACE to recycle this slot for a new sequence."""
        self.seq_id = int(seq_id)
        self.model_pos = 0
        self.token_history.clear()
        self.generated_history.clear()
        self.ple_prev_tokens = [TOKEN_NULL] * (self.cfg.ple_ngram_size - 1)
        self.rng = np.random.default_rng(seed if seed is not None else (self.seq_id * 1000003 + 7))
        self._last_pt_np = None
        self._snap_gfx_ple_prev = []
        self._last_snap_jit_key = None
        if self.mode == "gfx1100":
            for r in range(len(self.devices)):
                for g in range(self.n_gdn):
                    self.gdn_snap_states[r][g] = None
                    self.gdn_snap_convs[r][g] = None
                self.ple_snap_hist[r] = None
                for q in range(self.n_qsa):
                    self.idx_snap_tail[r][q] = None
                    self.idx_snap_dead[r][q] = None
            rj = getattr(self, "_reset_jit", None)
            if rj is None:
                def _gpu_reset_body() -> None:
                    ops: List[Tensor] = []
                    for r in range(len(self.devices)):
                        ops.append(_gfx_fill_u32_inplace(self._recurrent_slab_tensors[r], 0))
                        ops.append(_gfx_fill_u32_inplace(self.page_table_dev[r], 0xFFFFFFFF))
                    Tensor.realize(*ops)
                rj = TinyJit(_gpu_reset_body)
                self._reset_jit = rj
            rj()
        else:
            for r in range(self.tp_size):
                for g in range(self.n_gdn):
                    self.gdn_states[r][g].fill(0)
                    self.gdn_conv_states[r][g].fill(0)
                self.ple_hist[r].fill(0)
                for q in range(self.n_qsa):
                    self.qsa_k_cache[r][q].fill(0)
                    self.qsa_v_cache[r][q].fill(0)
                    self.qsa_indexer[r][q].reset()

    def _assemble_full_gdn_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Interleave per-rank GDN states and conv states into sharding-invariant host arrays."""
        np_dt = np.float32 if self.gdn_dtype == "fp32" else np.float16
        d_conv_m1 = self.cfg.ssm_d_conv - 1
        n_heads_c = 2 * self.cfg.ssm_k_heads + self.cfg.ssm_v_heads
        full_s = np.zeros((self.n_gdn, self.cfg.ssm_v_heads, self.S, self.S), dtype=np_dt)
        full_c_heads = np.zeros((self.n_gdn, n_heads_c, self.S, d_conv_m1), dtype=np.float32)
        for r in range(self.tp_size):
            spec = self.specs[r]
            hk_l = len(spec.gdn_k_heads)
            hv_l = len(spec.gdn_v_heads)
            vh_idx = np.asarray(spec.gdn_v_heads, dtype=np.intp)
            kh_idx = np.asarray(spec.gdn_k_heads, dtype=np.intp)
            for g in range(self.n_gdn):
                sr = _tg_buf_copyout(self.gdn_states[r][g], (hv_l, self.S, self.S)) if self.mode == "gfx1100" else self.gdn_states[r][g]
                cr = _tg_buf_copyout(self.gdn_conv_states[r][g], (self.c_local, d_conv_m1)) if self.mode == "gfx1100" else self.gdn_conv_states[r][g]
                full_s[g, vh_idx] = sr
                cr_h = cr.reshape(2 * hk_l + hv_l, self.S, d_conv_m1)
                full_c_heads[g, kh_idx] = cr_h[:hk_l]
                full_c_heads[g, self.cfg.ssm_k_heads + kh_idx] = cr_h[hk_l : 2 * hk_l]
                full_c_heads[g, 2 * self.cfg.ssm_k_heads + vh_idx] = cr_h[2 * hk_l :]
        return full_s, full_c_heads.reshape(self.n_gdn, self.cfg.ssm_conv_channels, d_conv_m1)

    def _scatter_full_gdn_state(
        self,
        full_s: np.ndarray,
        full_c: np.ndarray,
        *,
        ops_out: Optional[List[Tensor]] = None,
        keepalive_out: Optional[List[Any]] = None,
    ) -> None:
        """Scatter sharding-invariant host GDN + conv arrays back across ranks in one batched realize."""
        tg_dt = dtypes.float32 if self.gdn_dtype == "fp32" else dtypes.float16
        np_dt = np.float32 if self.gdn_dtype == "fp32" else np.float16
        d_conv_m1 = self.cfg.ssm_d_conv - 1
        n_heads_c = 2 * self.cfg.ssm_k_heads + self.cfg.ssm_v_heads
        full_s_arr = np.asarray(full_s, dtype=np_dt)
        full_c_heads = np.asarray(full_c, dtype=np.float32).reshape(self.n_gdn, n_heads_c, self.S, d_conv_m1)
        ops: List[Tensor] = [] if ops_out is None else ops_out
        keep: List[Any] = [] if keepalive_out is None else keepalive_out

        for r, dev in enumerate(self.devices):
            spec = self.specs[r]
            vh_idx = np.asarray(spec.gdn_v_heads, dtype=np.intp)
            kh_idx = np.asarray(spec.gdn_k_heads, dtype=np.intp)
            sr_all = np.ascontiguousarray(full_s_arr[:, vh_idx], dtype=np_dt)
            q_all = full_c_heads[:, kh_idx]
            k_all = full_c_heads[:, self.cfg.ssm_k_heads + kh_idx]
            v_all = full_c_heads[:, 2 * self.cfg.ssm_k_heads + vh_idx]
            cr_all = np.ascontiguousarray(
                np.concatenate([q_all, k_all, v_all], axis=1).reshape(self.n_gdn, self.c_local, d_conv_m1),
                dtype=np.float32,
            )
            if self.mode == "gfx1100":
                for g in range(self.n_gdn):
                    _tg_buf_copyin(self.gdn_states[r][g], sr_all[g])
                    _tg_buf_copyin(self.gdn_conv_states[r][g], cr_all[g])
            else:
                for g in range(self.n_gdn):
                    self.gdn_states[r][g] = sr_all[g].copy()
                    self.gdn_conv_states[r][g] = cr_all[g].copy()

        if ops_out is None and ops:
            Tensor.realize(*ops)
            for dev in self.devices:
                Device[dev].synchronize()
            keep.clear()

    def snapshot_to_checkpoint(
        self,
        pos: int,
        boundary_kind: BoundaryKind,
    ) -> RecurrentCheckpoint:
        """Copy all recurrent state (GDN, conv1d, PLE history, indexer tail/dead) to host."""
        if self.mode == "gfx1100" and hasattr(self, "_recurrent_slabs"):
            for dev in self.devices:
                Device[dev].synchronize()
            lay = self._slab_layout
            np_dt = np.float32 if self.gdn_dtype == "fp32" else np.float16
            d_conv_m1 = self.cfg.ssm_d_conv - 1
            n_heads_c = 2 * self.cfg.ssm_k_heads + self.cfg.ssm_v_heads
            full_s = np.zeros((self.n_gdn, self.cfg.ssm_v_heads, self.S, self.S), dtype=np_dt)
            full_c_heads = np.zeros((self.n_gdn, n_heads_c, self.S, d_conv_m1), dtype=np.float32)
            slabs_np = [self._recurrent_slabs[r].numpy() for r in range(self.tp_size)]
            for r in range(self.tp_size):
                spec = self.specs[r]
                hk_l = len(spec.gdn_k_heads)
                hv_l = len(spec.gdn_v_heads)
                vh_idx = np.asarray(spec.gdn_v_heads, dtype=np.intp)
                kh_idx = np.asarray(spec.gdn_k_heads, dtype=np.intp)
                raw_r = slabs_np[r]
                sr_all = raw_r[lay["off_gdn"] : lay["off_gdn"] + self.n_gdn * lay["gdn_one_b"]].view(np_dt).reshape(self.n_gdn, hv_l, self.S, self.S)
                cr_all = raw_r[lay["off_conv"] : lay["off_conv"] + self.n_gdn * lay["conv_one_b"]].view(np.float32).reshape(self.n_gdn, 2 * hk_l + hv_l, self.S, d_conv_m1)
                full_s[:, vh_idx] = sr_all
                full_c_heads[:, kh_idx] = cr_all[:, :hk_l]
                full_c_heads[:, self.cfg.ssm_k_heads + kh_idx] = cr_all[:, hk_l : 2 * hk_l]
                full_c_heads[:, 2 * self.cfg.ssm_k_heads + vh_idx] = cr_all[:, 2 * hk_l :]
            full_c = full_c_heads.reshape(self.n_gdn, self.cfg.ssm_conv_channels, d_conv_m1)
            raw0 = slabs_np[0]
            ple_h = raw0[lay["off_ple"] : lay["off_ple"] + lay["ple_b"]].view(np.float32).reshape(self.cfg.hc_dim, self.cfg.ple_hist_rows).copy()
            tails = raw0[lay["off_tail"] : lay["off_tail"] + self.n_qsa * lay["tail_one_b"]].view(np.float32).reshape(self.n_qsa, 3, self.cfg.idx_key_dim).copy()
            deads = raw0[lay["off_dead"] : lay["off_dead"] + self.n_qsa * lay["dead_one_b"]].view(np.float32).reshape(self.n_qsa, self.cfg.idx_key_dim).copy()
            n_blk = min(self.max_idx_blocks, (pos // self.cfg.idx_block) + 2)
            p_full = np.stack([_tg_buf_copyout(self.idx_pooled_bf16[0][q], (n_blk, self.cfg.idx_key_dim)) for q in range(self.n_qsa)], axis=0)
            empty_kv = np.empty((0,), dtype=np.float32)
            qsa_pack = (empty_kv, empty_kv, p_full)
        elif self.mode == "gfx1100":
            for dev in self.devices:
                Device[dev].synchronize()
            full_s, full_c = self._assemble_full_gdn_state()
            ple_h = _tg_buf_copyout(self.ple_hist[0], (self.cfg.hc_dim, self.cfg.ple_hist_rows))
            tails = np.stack([_tg_buf_copyout(self.idx_tail[0][q], (3, self.cfg.idx_key_dim)) for q in range(self.n_qsa)], axis=0)
            deads = np.stack([_tg_buf_copyout(self.idx_dead[0][q], (self.cfg.idx_key_dim,)) for q in range(self.n_qsa)], axis=0)
            n_blk = min(self.max_idx_blocks, (pos // self.cfg.idx_block) + 2)
            p_full = np.stack([_tg_buf_copyout(self.idx_pooled_bf16[0][q], (n_blk, self.cfg.idx_key_dim)) for q in range(self.n_qsa)], axis=0)
            empty_kv = np.empty((0,), dtype=np.float32)
            qsa_pack = (empty_kv, empty_kv, p_full)
        else:
            full_s, full_c = self._assemble_full_gdn_state()
            ple_h = self.ple_hist[0].copy()
            tails = np.stack([self.qsa_indexer[0][q].tail.copy() for q in range(self.n_qsa)], axis=0)
            deads = np.stack([self.qsa_indexer[0][q].dead.copy() for q in range(self.n_qsa)], axis=0)
            # In generic/reference mode, also save QSA K/V/pooled prefix so Radix restore is 100% bit-exact
            k_full = np.concatenate(
                [np.stack([self.qsa_k_cache[r][q][:pos].copy() for q in range(self.n_qsa)], axis=0) for r in range(self.tp_size)],
                axis=2,
            )
            v_full = np.concatenate(
                [np.stack([self.qsa_v_cache[r][q][:pos].copy() for q in range(self.n_qsa)], axis=0) for r in range(self.tp_size)],
                axis=2,
            )
            n_blk = (pos // self.cfg.idx_block) + 2
            p_full = np.stack([self.qsa_indexer[0][q].pooled[:n_blk].copy() for q in range(self.n_qsa)], axis=0)
            qsa_pack = (k_full, v_full, p_full)

        meta_bytes = _encode_ckpt_meta(self.ple_prev_tokens, tails, deads, qsa_pack)
        tag = hashlib.sha256(
            np.asarray(self.token_history[:pos], dtype=np.int32).tobytes()
        ).hexdigest()[:16]
        return RecurrentCheckpoint.create(
            pos=pos,
            model_cfg=self.cfg,
            dtype=self.gdn_dtype,
            boundary_kind=boundary_kind,
            gdn_state=full_s,
            gdn_conv=full_c,
            ple_hist=ple_h,
            dflash2_ring=meta_bytes,
            state_tag=tag,
        )

    def restore_from_checkpoint(self, ckpt: RecurrentCheckpoint) -> None:
        """Restore recurrent state from a host RecurrentCheckpoint onto all ranks in a single batched transfer."""
        self.ensure_idx_capacity(int(ckpt.pos) + 64)
        if self.mode == "gfx1100" and hasattr(self, "_recurrent_slabs"):
            lay = self._slab_layout
            np_dt = np.float32 if self.gdn_dtype == "fp32" else np.float16
            d_conv_m1 = self.cfg.ssm_d_conv - 1
            n_heads_c = 2 * self.cfg.ssm_k_heads + self.cfg.ssm_v_heads
            full_s_arr = np.asarray(ckpt.gdn_state, dtype=np_dt) if ckpt.gdn_state is not None else None
            full_c_heads = np.asarray(ckpt.gdn_conv, dtype=np.float32).reshape(self.n_gdn, n_heads_c, self.S, d_conv_m1) if ckpt.gdn_conv is not None else None
            ple_arr = np.ascontiguousarray(ckpt.ple_hist, dtype=np.float32) if ckpt.ple_hist is not None else None
            meta = _decode_ckpt_meta(ckpt.dflash2_ring)
            tails_arr = np.ascontiguousarray(meta["idx_tails"], dtype=np.float32) if (meta is not None and meta.get("idx_tails") is not None) else None
            deads_arr = np.ascontiguousarray(meta["idx_deads"], dtype=np.float32) if (meta is not None and meta.get("idx_deads") is not None) else None
            for r in range(self.tp_size):
                slab_np = np.zeros((lay["slab_bytes"],), dtype=np.uint8)
                spec = self.specs[r]
                vh_idx = np.asarray(spec.gdn_v_heads, dtype=np.intp)
                kh_idx = np.asarray(spec.gdn_k_heads, dtype=np.intp)
                if full_s_arr is not None:
                    sr_all = np.ascontiguousarray(full_s_arr[:, vh_idx], dtype=np_dt)
                    slab_np[lay["off_gdn"] : lay["off_gdn"] + sr_all.nbytes] = sr_all.view(np.uint8).reshape(-1)
                if full_c_heads is not None:
                    q_all = full_c_heads[:, kh_idx]
                    k_all = full_c_heads[:, self.cfg.ssm_k_heads + kh_idx]
                    v_all = full_c_heads[:, 2 * self.cfg.ssm_k_heads + vh_idx]
                    cr_all = np.ascontiguousarray(np.concatenate([q_all, k_all, v_all], axis=1).reshape(self.n_gdn, self.c_local, d_conv_m1), dtype=np.float32)
                    slab_np[lay["off_conv"] : lay["off_conv"] + cr_all.nbytes] = cr_all.view(np.uint8).reshape(-1)
                if ple_arr is not None:
                    slab_np[lay["off_ple"] : lay["off_ple"] + ple_arr.nbytes] = ple_arr.view(np.uint8).reshape(-1)
                if tails_arr is not None:
                    slab_np[lay["off_tail"] : lay["off_tail"] + tails_arr.nbytes] = tails_arr.view(np.uint8).reshape(-1)
                if deads_arr is not None:
                    slab_np[lay["off_dead"] : lay["off_dead"] + deads_arr.nbytes] = deads_arr.view(np.uint8).reshape(-1)
                src_b = Buffer("PYTHON", lay["slab_bytes"], dtypes.uint8, opaque=memoryview(slab_np).cast("B"))
                self._recurrent_slabs[r].copy_from(src_b)
            if meta is not None:
                self.ple_prev_tokens = list(meta.get("ple_prev_tokens") or [])
                qsa_pack = meta.get("qsa_kv_pack")
                if qsa_pack is not None:
                    _, _, p_full = qsa_pack
                    if p_full.size > 0:
                        p_u16 = np.ascontiguousarray(p_full, dtype=np.uint16)
                        for r in range(self.tp_size):
                            for q in range(self.n_qsa):
                                _tg_buf_copyin(self.idx_pooled_bf16[r][q], p_u16[q])
            for dev in self.devices:
                Device[dev].synchronize()
            self.model_pos = int(ckpt.pos)
            self._last_snap_jit_key = None
            return
        ops_r: List[Tensor] = []
        keep_r: List[Any] = []
        if ckpt.gdn_state is not None and ckpt.gdn_conv is not None:
            self._scatter_full_gdn_state(
                ckpt.gdn_state,
                ckpt.gdn_conv,
                ops_out=(ops_r if self.mode == "gfx1100" else None),
                keepalive_out=(keep_r if self.mode == "gfx1100" else None),
            )
        if ckpt.ple_hist is not None:
            ple_arr = np.ascontiguousarray(ckpt.ple_hist, dtype=np.float32)
            if self.mode == "gfx1100":
                keep_r.append(ple_arr)
            for r, dev in enumerate(self.devices):
                if self.mode == "gfx1100":
                    _tg_buf_copyin(self.ple_hist[r], ple_arr)
                else:
                    self.ple_hist[r] = ple_arr.copy()

        meta = _decode_ckpt_meta(ckpt.dflash2_ring)
        if meta is not None:
            self.ple_prev_tokens = list(meta["ple_prev_tokens"])
            tails = meta["idx_tails"]
            deads = meta["idx_deads"]
            qsa_pack = meta["qsa_kv_pack"]
            if self.mode == "gfx1100":
                tails_arr = np.ascontiguousarray(tails, dtype=np.float32) if tails is not None else None
                deads_arr = np.ascontiguousarray(deads, dtype=np.float32) if deads is not None else None
                p_u16: Optional[np.ndarray] = None
                n_blk = 0
                if qsa_pack is not None:
                    _, _, p_full = qsa_pack
                    n_blk = min(self.max_idx_blocks, int(p_full.shape[1]))
                    if n_blk > 0:
                        p_u16 = np.ascontiguousarray(p_full[:, :n_blk], dtype=np.uint16)
                for arr in (tails_arr, deads_arr, p_u16):
                    if arr is not None:
                        keep_r.append(arr)
                for r, dev in enumerate(self.devices):
                    for q in range(self.n_qsa):
                        if tails_arr is not None:
                            _tg_buf_copyin(self.idx_tail[r][q], tails_arr[q])
                        if deads_arr is not None:
                            _tg_buf_copyin(self.idx_dead[r][q], deads_arr[q])
                        if p_u16 is not None and n_blk > 0:
                            _tg_buf_copyin(self.idx_pooled_bf16[r][q], p_u16[q])
            else:
                self.ensure_generic_capacity(ckpt.pos + 64)
                qsa_pack = meta["qsa_kv_pack"]
                for r in range(self.tp_size):
                    spec = self.specs[r]
                    kv_lo, kv_hi = spec.qsa_kv_heads[0], spec.qsa_kv_heads[-1] + 1
                    for q in range(self.n_qsa):
                        idx_st = self.qsa_indexer[r][q]
                        if tails is not None:
                            idx_st.tail[...] = tails[q]
                        if deads is not None:
                            idx_st.dead[...] = deads[q]
                        idx_st.n_kv = ckpt.pos
                        if qsa_pack is not None:
                            k_full, v_full, p_full = qsa_pack
                            self.qsa_k_cache[r][q][: ckpt.pos] = k_full[q, :, kv_lo:kv_hi, :]
                            self.qsa_v_cache[r][q][: ckpt.pos] = v_full[q, :, kv_lo:kv_hi, :]
                            idx_st.pooled[: p_full.shape[1]] = p_full[q]
        if self.mode == "gfx1100":
            if ops_r:
                Tensor.realize(*ops_r)
            for dev in self.devices:
                Device[dev].synchronize()
            keep_r.clear()
        self.model_pos = int(ckpt.pos)
        self.token_history = self.token_history[: self.model_pos]
        if len(self.token_history) < self.model_pos:
            self.token_history.extend([0] * (self.model_pos - len(self.token_history)))
        self.generated_history = []


# ---------------------------------------------------------------------------
# 4. Quantization, Top-K Merge & Pack Loading Helpers
# ---------------------------------------------------------------------------
def quantize_tq2_t(w_f32: np.ndarray) -> np.ndarray:
    """Fast greedy trellis encoder converting float32 `(..., K)` (K % 128 == 0) to 34B/128-elem TQ2_T.

    Produces valid GGML type-144 `block_tq2_t` bytes compatible with `tq2_t_dequant`
    and `tq2_moe.py` kernels (d=fp16 scale, 32 trellis bytes with circular wrap).
    """
    arr = np.ascontiguousarray(w_f32, dtype=np.float32)
    K = arr.shape[-1]
    if K % 128 != 0:
        raise ValueError(f"TQ2_T last dim {K} must be divisible by 128")
    lead = arr.shape[:-1]
    n_blk_row = K // 128
    blks = arr.reshape(-1, 128)
    n_blks = blks.shape[0]

    # Normalize each 128-elem block so unit-variance entries match LUT std (~1.0)
    rms = np.sqrt(np.mean(blks * blks, axis=1, keepdims=True) + np.float32(1e-12))
    d_f16 = rms.astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    normed = np.where(d_f32 > 0.0, blks / np.where(d_f32 > 0.0, d_f32, 1.0), np.float32(0.0))

    # Precompute 256 x 256 -> 4-float table indexed by (prev_byte, cur_byte)
    all_prev = np.arange(256, dtype=np.uint32)[:, None]
    all_cur = np.arange(256, dtype=np.uint32)[None, :]
    states = (all_prev << np.uint32(8)) | all_cur
    xh = ((states & np.uint32(TQ_STATE_MASK)) * np.uint32(TQ_HASH_MULT)) & np.uint32(0xFFFFFFFF)
    ia = xh >> np.uint32(21)
    ib = (xh >> np.uint32(10)) & np.uint32(2047)
    cand4 = np.empty((256, 256, 4), dtype=np.float32)
    cand4[:, :, 0:2] = _TQ_LUT_F16_PAIRS[ia]
    cand4[:, :, 2:4] = _TQ_LUT_F16_PAIRS[ib]

    qs = np.zeros((n_blks, 32), dtype=np.uint8)
    prev = np.zeros((n_blks,), dtype=np.int32)
    target = normed.reshape(n_blks, 32, 4)
    for t in range(32):
        # c: [n_blks, 256, 4]
        c = cand4[prev]
        diff = c - target[:, t, :][:, None, :]
        err = np.sum(diff * diff, axis=2)
        best = np.argmin(err, axis=1).astype(np.uint8)
        qs[:, t] = best
        prev = best.astype(np.int32)

    out = np.empty((n_blks, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs
    return out.reshape(lead + (n_blk_row * 34,))


def pack_expert_blob_tq2_t(gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Pack one expert's (gate[n_ff, n_embd], up[n_ff, n_embd], down[n_embd, n_ff]) into TQ2_T blob."""
    g_q = quantize_tq2_t(gate).reshape(-1)
    u_q = quantize_tq2_t(up).reshape(-1)
    d_q = quantize_tq2_t(down).reshape(-1)
    return np.concatenate([g_q, u_q, d_q], axis=0)


def merge_topk_two_ranks(
    v0: np.ndarray,
    i0: np.ndarray,
    v1: np.ndarray,
    i1: np.ndarray,
    k: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically merge two ranks' local top-K (higher value wins; lower token id breaks ties)."""
    v0 = np.atleast_2d(np.asarray(v0, dtype=np.float32))
    i0 = np.atleast_2d(np.asarray(i0, dtype=np.int32))
    v1 = np.atleast_2d(np.asarray(v1, dtype=np.float32))
    i1 = np.atleast_2d(np.asarray(i1, dtype=np.int32))
    T = v0.shape[0]
    comb_v = np.concatenate([v0, v1], axis=1)
    comb_i = np.concatenate([i0, i1], axis=1)
    kk = min(int(k), comb_v.shape[1])
    out_v = np.empty((T, kk), dtype=np.float32)
    out_i = np.empty((T, kk), dtype=np.int32)
    for t in range(T):
        # Deterministic lexical sort: descending value, ascending token id
        order = np.lexsort((comb_i[t], -comb_v[t]))[:kk]
        out_v[t] = comb_v[t, order]
        out_i[t] = comb_i[t, order]
    return out_v, out_i


def sample_from_topk(
    top_vals: np.ndarray,
    top_ids: np.ndarray,
    params: SamplingParams,
    seen_tokens: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Exact sampling from merged global top-K logits (top-64 supports greedy + top_k<=64/top_p/min_p)."""
    vals = np.asarray(top_vals, dtype=np.float32).copy()
    ids = np.asarray(top_ids, dtype=np.int32)
    if seen_tokens and (params.repetition_penalty != 1.0 or params.presence_penalty != 0.0):
        seen_set = set(int(t) for t in seen_tokens)
        for idx, tid in enumerate(ids):
            if int(tid) in seen_set:
                if params.repetition_penalty != 1.0:
                    vals[idx] = vals[idx] / params.repetition_penalty if vals[idx] > 0 else vals[idx] * params.repetition_penalty
                if params.presence_penalty != 0.0:
                    vals[idx] -= params.presence_penalty
    if float(params.temperature) <= 0.0:
        best = int(np.lexsort((ids, -vals))[0])
        return int(ids[best])
    probs = compute_target_probs(vals, params, seen_tokens=None)
    pick = sample_from_probs(probs, rng)
    return int(ids[pick])


def verify_speculative_step_topk(
    top_vals: np.ndarray,
    top_ids: np.ndarray,
    draft_tokens: Sequence[int],
    params: SamplingParams,
    *,
    generated_tokens: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
    tap_hiddens: Optional[np.ndarray] = None,
    last_hidden: Optional[np.ndarray] = None,
) -> VerifyOutcome:
    """Lossless speculative verification directly on merged global top-64 `(val, id)` rows [K+1, 64]."""
    k = len(draft_tokens)
    if rng is None:
        rng = np.random.default_rng(params.seed)
    seen: Optional[List[int]] = (
        list(generated_tokens)
        if generated_tokens is not None and (params.repetition_penalty != 1.0 or params.presence_penalty != 0.0)
        else None
    )
    greedy = float(params.temperature) <= 0.0
    accepted: List[int] = []
    n_accepted = 0
    rejected = False

    for i in range(k):
        d = int(draft_tokens[i])
        vals_i = top_vals[i].astype(np.float32, copy=True)
        ids_i = top_ids[i].astype(np.int32, copy=False)
        if seen:
            seen_set = set(seen)
            for j, tid in enumerate(ids_i):
                if int(tid) in seen_set:
                    if params.repetition_penalty != 1.0:
                        vals_i[j] = vals_i[j] / params.repetition_penalty if vals_i[j] > 0 else vals_i[j] * params.repetition_penalty
                    if params.presence_penalty != 0.0:
                        vals_i[j] -= params.presence_penalty
        if greedy:
            t_i = int(ids_i[int(np.lexsort((ids_i, -vals_i))[0])])
            if t_i == d:
                accepted.append(d)
                n_accepted += 1
                if seen is not None:
                    seen.append(d)
            else:
                accepted.append(t_i)
                rejected = True
                break
        else:
            probs_i = compute_target_probs(vals_i, params, seen_tokens=None)
            matches = np.where(ids_i == d)[0]
            pd = float(probs_i[matches[0]]) if len(matches) > 0 else 0.0
            if pd > 0.0 and float(rng.random()) < pd:
                accepted.append(d)
                n_accepted += 1
                if seen is not None:
                    seen.append(d)
            else:
                resid = probs_i.copy()
                if len(matches) > 0:
                    resid[matches[0]] = 0.0
                rsum = float(np.sum(resid))
                if rsum <= 1e-15:
                    accepted.append(d)
                    n_accepted += 1
                    if seen is not None:
                        seen.append(d)
                    continue
                resid /= rsum
                corr = int(ids_i[sample_from_probs(resid, rng)])
                accepted.append(corr)
                rejected = True
                break

    if not rejected:
        bonus = sample_from_topk(top_vals[k], top_ids[k], params, seen_tokens=seen, rng=rng)
        accepted.append(bonus)

    out_taps: Optional[np.ndarray] = None
    if tap_hiddens is not None:
        th = np.asarray(tap_hiddens)
        out_taps = th[: n_accepted + 1] if th.ndim >= 2 and th.shape[0] >= n_accepted + 1 else th
    out_last: Optional[np.ndarray] = None
    if last_hidden is not None:
        lh = np.asarray(last_hidden)
        out_last = lh[n_accepted] if lh.ndim >= 2 and lh.shape[0] >= k + 1 else lh

    return VerifyOutcome(
        accepted_tokens=accepted,
        n_drafts_proposed=k,
        n_drafts_accepted=n_accepted,
        tap_hiddens=out_taps,
        last_hidden=out_last,
    )


def load_dflash2_weights_from_pack(
    pack_path: str,
    vocab_path: Optional[str],
    embed_table: np.ndarray,
    lm_head: np.ndarray,
) -> DFlash2ModelWeights:
    """Load real DFlash2ModelWeights from a `DF2P` pack + shared target embed/LM head."""
    hdr = parse_dflash2_pack(pack_path)
    cfg = hdr.cfg
    draft_vocab = load_draft_vocab(vocab_path) if (vocab_path and os.path.isfile(vocab_path)) else None

    def _get(*candidates: str) -> np.ndarray:
        for c in candidates:
            if c in hdr.tensors:
                return read_df2p_tensor(hdr, c, dequantize=True).astype(np.float32)
        raise KeyError(f"None of {candidates} found in DFlash2 pack {pack_path}")

    layers: List[DFlash2LayerWeights] = []
    for i in range(cfg.layers):
        p = f"layers.{i}"
        layers.append(
            DFlash2LayerWeights(
                q_proj=_get(f"{p}.self_attn.q_proj.weight", f"{p}.q_proj"),
                k_proj=_get(f"{p}.self_attn.k_proj.weight", f"{p}.k_proj"),
                v_proj=_get(f"{p}.self_attn.v_proj.weight", f"{p}.v_proj"),
                o_proj=_get(f"{p}.self_attn.o_proj.weight", f"{p}.o_proj"),
                gate_proj=_get(f"{p}.mlp.gate_proj.weight", f"{p}.gate_proj"),
                up_proj=_get(f"{p}.mlp.up_proj.weight", f"{p}.up_proj"),
                down_proj=_get(f"{p}.mlp.down_proj.weight", f"{p}.down_proj"),
                attn_conv_proj=_get(f"{p}.self_attn.conv_proj.weight", f"{p}.attn_conv_proj"),
                mlp_conv_proj=_get(f"{p}.mlp.conv_proj.weight", f"{p}.mlp_conv_proj"),
                input_layernorm=_get(f"{p}.input_layernorm.weight", f"{p}.input_layernorm"),
                post_attn_layernorm=_get(f"{p}.post_attention_layernorm.weight", f"{p}.post_attn_layernorm"),
                q_norm=_get(f"{p}.self_attn.q_norm.weight", f"{p}.q_norm"),
                k_norm=_get(f"{p}.self_attn.k_norm.weight", f"{p}.k_norm"),
                attn_conv_base=_get(f"{p}.self_attn.conv_base", f"{p}.attn_conv_base"),
                mlp_conv_base=_get(f"{p}.mlp.conv_base", f"{p}.mlp_conv_base"),
            )
        )

    lm_head_pruned = lm_head[draft_vocab] if (draft_vocab is not None and lm_head.shape[0] > len(draft_vocab)) else lm_head
    return DFlash2ModelWeights(
        cfg=cfg,
        fc=_get("fc.weight", "fc"),
        hidden_norm=_get("hidden_norm.weight", "hidden_norm"),
        norm=_get("norm.weight", "norm"),
        layers=layers,
        sel_proj=_get("selector.proj.weight", "sel_proj"),
        pred_codebook=_get("selector.pred_codebook", "pred_codebook"),
        succ_codebook=_get("selector.succ_codebook", "succ_codebook"),
        embed_table=embed_table,
        lm_head=lm_head_pruned,
        draft_vocab=draft_vocab,
    )


# ---------------------------------------------------------------------------
# 5. Sharded Weight Container for Generic / Reference TP=2 Parity Execution
# ---------------------------------------------------------------------------
@dataclass
class _GenericRankShard:
    """One rank's sharded TP=2 / EP=2 weights (FP32 or dequantized Q8_0/TQ2_T)."""
    rank: int
    tp_size: int
    device: str
    spec: ShardingSpec
    token_embd: np.ndarray            # [V_local, n_embd]
    output: np.ndarray                # [V_local, n_embd]
    output_hc_norm: np.ndarray        # [hc_dim]
    output_hc_down: np.ndarray        # [hc_lr, hc_dim] (replicated full hc_lr)
    output_hc_up: np.ndarray          # [hc_dim, hc_lr] (replicated full hc_lr)
    layers: List[Dict[str, np.ndarray]]
    signs_embd: Optional[np.ndarray] = None
    signs_ff: Optional[np.ndarray] = None
    use_hadamard: bool = True
    quantized_q8_bytes: int = 0
    quantized_tq2_bytes: int = 0


def _quant_roundtrip_q8(w: np.ndarray) -> Tuple[np.ndarray, int]:
    """Quantize float32 matrix -> Q8_0 bytes -> float32 (exact Q8_0 weight semantics)."""
    if w.shape[-1] % 32 != 0:
        return w.astype(np.float32), w.nbytes
    raw = quantize_q8_0(w)
    return dequant_q8_0(raw, w.shape), int(raw.nbytes)


def _quant_roundtrip_expert(
    w: np.ndarray,
    mode: Literal["fp32", "q8_0", "tq2_t"],
) -> Tuple[np.ndarray, int]:
    if mode == "fp32":
        return w.astype(np.float32), w.nbytes
    if mode == "q8_0":
        return _quant_roundtrip_q8(w)
    if mode == "tq2_t" and w.shape[-1] % 128 == 0:
        raw = quantize_tq2_t(w)
        return tq2_t_dequant(raw, mode="f16"), int(raw.nbytes)
    return _quant_roundtrip_q8(w)


def _build_generic_shards_from_reference(
    ref_model: ReferenceFlashNextModel,
    *,
    devices: Sequence[str],
    tp_size: int = 2,
    quantize_weights: bool = True,
    expert_quant: Literal["fp32", "q8_0", "tq2_t"] = "q8_0",
) -> List[_GenericRankShard]:
    """Shard a ReferenceFlashNextModel into authentic TP=2/EP=2 shards (optionally Q8_0/TQ2_T quantized)."""
    c = ref_model.cfg
    S = c.ssm_state_size
    HD = c.head_dim
    qk_full = c.ssm_k_heads * S

    def _lin(w: np.ndarray) -> Tuple[np.ndarray, int]:
        if not quantize_weights:
            return w.astype(np.float32).copy(), w.nbytes
        return _quant_roundtrip_q8(w)

    shards: List[_GenericRankShard] = []
    for r in range(tp_size):
        spec = ShardingSpec.for_rank(c, r, tp_size)
        q8_bytes = 0
        tq2_bytes = 0

        emb_slice, b = _lin(ref_model.token_embd[spec.vocab_lo : spec.vocab_hi])
        q8_bytes += b
        out_slice, b = _lin(ref_model.lm_head[spec.vocab_lo : spec.vocab_hi])
        q8_bytes += b
        ohc_d, b = _lin(ref_model.output_hc["down"])
        q8_bytes += b
        ohc_u, b = _lin(ref_model.output_hc["up"])
        q8_bytes += b

        # GDN modulo-paired indices
        q_idx = [kh * S + i for kh in spec.gdn_k_heads for i in range(S)]
        k_idx = [qk_full + kh * S + i for kh in spec.gdn_k_heads for i in range(S)]
        v_idx = [2 * qk_full + vh * S + i for vh in spec.gdn_v_heads for i in range(S)]
        qkv_idx = np.asarray(q_idx + k_idx + v_idx, dtype=np.int64)
        v_elem_idx = np.asarray([vh * S + i for vh in spec.gdn_v_heads for i in range(S)], dtype=np.int64)
        v_head_idx = np.asarray(list(spec.gdn_v_heads), dtype=np.int64)

        q_lo = spec.qsa_q_heads[0] * 2 * HD
        q_hi = (spec.qsa_q_heads[-1] + 1) * 2 * HD
        o_lo = spec.qsa_q_heads[0] * HD
        o_hi = (spec.qsa_q_heads[-1] + 1) * HD
        kv_lo = spec.qsa_kv_heads[0] * HD
        kv_hi = (spec.qsa_kv_heads[-1] + 1) * HD

        layers_r: List[Dict[str, np.ndarray]] = []
        for l in range(c.n_layers):
            src = ref_model.layers[l]
            dst: Dict[str, np.ndarray] = {}

            # Replicated HC weights (matches gtt_hc.py HC_LR full-width contract)
            for name in ("hc_attn_norm", "hc_ffn_norm"):
                dst[name] = src[name].astype(np.float32).copy()
            for name in ("hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject"):
                dst[name], b = _lin(src[name])
                q8_bytes += b

            # Layer-1 PLE (replicated)
            if l == c.ple_layer:
                dst["ple_key"], b = _lin(src["ple_key"])
                q8_bytes += b
                dst["ple_value"], b = _lin(src["ple_value"])
                q8_bytes += b
                for name in ("ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"):
                    dst[name] = src[name].astype(np.float32).copy()

            if c.is_qsa(l):
                dst["attn_q"], b = _lin(src["attn_q"][q_lo:q_hi])
                q8_bytes += b
                dst["attn_k"], b = _lin(src["attn_k"][kv_lo:kv_hi])
                q8_bytes += b
                dst["attn_v"], b = _lin(src["attn_v"][kv_lo:kv_hi])
                q8_bytes += b
                dst["attn_output"], b = _lin(src["attn_output"][:, o_lo:o_hi])
                q8_bytes += b
                dst["attn_q_norm"] = src["attn_q_norm"].astype(np.float32).copy()
                dst["attn_k_norm"] = src["attn_k_norm"].astype(np.float32).copy()
                dst["idx_k_proj"] = bf16_u16_to_f32(f32_to_bf16_u16(src["idx_k_proj"])) if quantize_weights else src["idx_k_proj"].astype(np.float32).copy()
                dst["idx_q_proj"] = bf16_u16_to_f32(f32_to_bf16_u16(src["idx_q_proj"])) if quantize_weights else src["idx_q_proj"].astype(np.float32).copy()
                dst["idx_k_norm"] = src["idx_k_norm"].astype(np.float32).copy()
                dst["idx_q_norm"] = src["idx_q_norm"].astype(np.float32).copy()
            else:
                dst["attn_qkv"], b = _lin(src["attn_qkv"][qkv_idx])
                q8_bytes += b
                dst["attn_gate"], b = _lin(src["attn_gate"][v_elem_idx])
                q8_bytes += b
                dst["ssm_conv1d"] = src["ssm_conv1d"][qkv_idx].astype(np.float32).copy()
                dst["ssm_alpha"], b = _lin(src["ssm_alpha"][v_head_idx])
                q8_bytes += b
                dst["ssm_beta"], b = _lin(src["ssm_beta"][v_head_idx])
                q8_bytes += b
                dst["ssm_dt_bias"] = src["ssm_dt_bias"][v_head_idx].astype(np.float32).copy()
                dst["ssm_a"] = src["ssm_a"][v_head_idx].astype(np.float32).copy()
                dst["ssm_norm"] = src["ssm_norm"].astype(np.float32).copy()
                dst["ssm_out"], b = _lin(src["ssm_out"][:, v_elem_idx])
                q8_bytes += b

            # MoE: replicated F32 router + EP=2 routed experts + TP=2 shared expert
            dst["router"] = src["router"].astype(np.float32).copy()
            dst["sh_gate_inp"] = src["sh_gate_inp"].astype(np.float32).copy()
            eq_mode: Literal["fp32", "q8_0", "tq2_t"] = expert_quant if quantize_weights else "fp32"
            dst["exp_gate"], b = _quant_roundtrip_expert(src["exp_gate"][spec.expert_lo : spec.expert_hi], eq_mode)
            tq2_bytes += b
            dst["exp_up"], b = _quant_roundtrip_expert(src["exp_up"][spec.expert_lo : spec.expert_hi], eq_mode)
            tq2_bytes += b
            dst["exp_down"], b = _quant_roundtrip_expert(src["exp_down"][spec.expert_lo : spec.expert_hi], eq_mode)
            tq2_bytes += b
            dst["sh_gate"], b = _lin(src["sh_gate"][spec.shexp_lo : spec.shexp_hi])
            q8_bytes += b
            dst["sh_up"], b = _lin(src["sh_up"][spec.shexp_lo : spec.shexp_hi])
            q8_bytes += b
            dst["sh_down"], b = _lin(src["sh_down"][:, spec.shexp_lo : spec.shexp_hi])
            q8_bytes += b
            layers_r.append(dst)

        shards.append(
            _GenericRankShard(
                rank=r,
                tp_size=tp_size,
                device=str(devices[r]),
                spec=spec,
                token_embd=emb_slice,
                output=out_slice,
                output_hc_norm=ref_model.output_hc["norm"].astype(np.float32).copy(),
                output_hc_down=ohc_d,
                output_hc_up=ohc_u,
                layers=layers_r,
                signs_embd=None if ref_model.signs_embd is None else ref_model.signs_embd.copy(),
                signs_ff=None if ref_model.signs_ff is None else ref_model.signs_ff.copy(),
                use_hadamard=ref_model.use_hadamard,
                quantized_q8_bytes=q8_bytes,
                quantized_tq2_bytes=tq2_bytes,
            )
        )
    return shards


# ---------------------------------------------------------------------------
# 6. FlashNextEngine(BackendRunner)
# ---------------------------------------------------------------------------
class FlashNextEngine(BackendRunner):
    """Complete 2-GPU TP+EP Pure TinyGrad Inference Engine for Qwen3.8-Flash-Next."""

    def __init__(
        self,
        cfg: EngineConfig,
        *,
        mode: Literal["gfx1100", "reference", "mock"] = "mock",
        devices: Optional[Sequence[str]] = None,
        tp_size: Optional[int] = None,
        use_jit: bool = True,
        kv_backing: Optional[AMDTwoTierKVBacking] = None,
        kv_pool: Optional[PagedKVPool] = None,
        radix_cache: Optional[RadixPrefixCache] = None,
        gtt_cluster: Optional[GTTMailboxCluster] = None,
        drafter: Optional[BaseDrafter] = None,
        tokenizer: Optional[Any] = None,
        vision: Optional[ElasticVisionManager] = None,
        device_shards: Optional[List[DeviceWeightShard]] = None,
        hc_shards: Optional[List[DeviceWeightShard]] = None,
        generic_shards: Optional[List[_GenericRankShard]] = None,
        hadamard: Optional[HadamardSpec] = None,
        ple_table: Optional[PleMmapTable] = None,
        ple_prefetcher: Optional[AsyncPlePrefetcher] = None,
        ple_ref_table: Optional[np.ndarray] = None,
        ple_consts: Optional[PleConsts] = None,
        ref_model: Optional[ReferenceFlashNextModel] = None,
        cos_tab_np: Optional[np.ndarray] = None,
        sin_tab_np: Optional[np.ndarray] = None,
        tap_layers: Optional[Tuple[int, ...]] = None,
    ) -> None:
        self.cfg: EngineConfig = cfg
        self.model_cfg: ModelConfig = cfg.model
        self.mode: Literal["gfx1100", "reference", "mock"] = mode
        self.devices: Tuple[str, ...] = tuple(devices if devices is not None else cfg.hw.devices)
        self.tp_size: int = len(self.devices) if tp_size is None else int(tp_size)
        self.use_jit: bool = bool(use_jit) and (mode == "gfx1100")
        self.specs: List[ShardingSpec] = [
            ShardingSpec.for_rank(self.model_cfg, r, self.tp_size) for r in range(self.tp_size)
        ]

        # Resolve tap layers matching Strata's DFlash2 tap contract
        if tap_layers is not None:
            self.tap_layers: Tuple[int, ...] = tuple(int(l) for l in tap_layers)
        elif drafter is not None and hasattr(drafter, "tap_layers"):
            self.tap_layers = tuple(int(l) for l in getattr(drafter, "tap_layers"))
        elif isinstance(drafter, HybridDrafter) and hasattr(drafter.neural, "tap_layers"):
            self.tap_layers = tuple(int(l) for l in getattr(drafter.neural, "tap_layers"))
        else:
            self.tap_layers = DEFAULT_DFLASH2_TAP_LAYERS

        # Map logical tap indices safely when running scaled models with <48 layers
        self._effective_tap_layers: Tuple[int, ...] = tuple(
            min(l, max(0, self.model_cfg.n_layers - 2)) for l in self.tap_layers
        )
        self._tap_slots_by_layer: Dict[int, List[int]] = {}
        for slot_i, eff_l in enumerate(self._effective_tap_layers):
            self._tap_slots_by_layer.setdefault(eff_l, []).append(slot_i)

        # Core subsystems
        if self.mode == "gfx1100":
            install_amd_kfd_acquire_vm_guard()
        self.gtt_cluster: GTTMailboxCluster = gtt_cluster or GTTMailboxCluster(
            self.devices,
            n_embd=self.model_cfg.n_embd,
            max_decode_t=max(32, max(cfg.decode_buckets) if cfg.decode_buckets else 32),
            max_prefill_t=min(cfg.prefill_chunk, 4096) if mode != "gfx1100" else 4096,
        )
        self.kv_backing: AMDTwoTierKVBacking = kv_backing or AMDTwoTierKVBacking.from_pool_config(
            self.model_cfg,
            cfg.kv,
            devices=self.devices,
            tp_size=self.tp_size,
            vram_pages_override=64 if mode != "gfx1100" else None,
            ram_pages_override=128 if mode != "gfx1100" else None,
            lazy_ram=True,
        )
        self.kv_pool: PagedKVPool = kv_pool or PagedKVPool(
            self.model_cfg,
            cfg.kv,
            tp_size=self.tp_size,
            vram_pages_override=self.kv_backing.vram_slots,
            ram_pages_override=self.kv_backing.ram_slots,
            indexer_vram_pages_override=self.kv_backing.idx_vram_slots,
            backing=self.kv_backing,
        )
        self.radix_cache: RadixPrefixCache = radix_cache or RadixPrefixCache(
            self.kv_pool,
            kv_cfg=cfg.kv,
            model_cfg=self.model_cfg,
        )
        self.drafter: BaseDrafter = drafter if drafter is not None else NoOpDrafter()
        self.tokenizer: Optional[Any] = tokenizer
        self.vision: Optional[ElasticVisionManager] = vision

        # Weights & auxiliary tables
        self.device_shards: Optional[List[DeviceWeightShard]] = device_shards
        self.hc_shards: Optional[List[DeviceWeightShard]] = hc_shards
        self.generic_shards: Optional[List[_GenericRankShard]] = generic_shards
        self.hadamard: Optional[HadamardSpec] = hadamard
        self.ple_table: Optional[PleMmapTable] = ple_table
        self.ple_prefetcher: Optional[AsyncPlePrefetcher] = ple_prefetcher
        self.ple_ref_table: Optional[np.ndarray] = ple_ref_table
        self.ple_consts: PleConsts = ple_consts or (
            ple_table.consts if ple_table is not None else PleConsts.default()
        )
        self._ref_model: Optional[ReferenceFlashNextModel] = ref_model

        # Precompute YaRN RoPE tables
        if cos_tab_np is not None and sin_tab_np is not None:
            self._cos_tab_np = cos_tab_np
            self._sin_tab_np = sin_tab_np
        else:
            rope_len = cfg.kv.max_context if mode == "gfx1100" else max(4096, cfg.kv.page_tokens * 64)
            if _is_gfx1100_native_geometry(self.model_cfg):
                self._cos_tab_np, self._sin_tab_np = build_yarn_rope_table(
                    rope_len,
                    n_rot=self.model_cfg.n_rot,
                    theta=self.model_cfg.rope_theta,
                    factor=self.model_cfg.rope_yarn_factor,
                    orig_ctx=self.model_cfg.train_context,
                    mscale=self.model_cfg.rope_yarn_mscale,
                )
            else:
                self._cos_tab_np, self._sin_tab_np = build_rope_yarn_table(
                    self.model_cfg.n_rot,
                    rope_len,
                    theta=self.model_cfg.rope_theta,
                    scaling_type="yarn",
                    factor=self.model_cfg.rope_yarn_factor,
                    orig_ctx=float(self.model_cfg.train_context),
                )

        # Device-side cached tables for gfx1100 mode (cos/sin, Hadamard signs, PLE BF16/FP16, HC scratch)
        self._cos_tab_dev: List[Tensor] = []
        self._sin_tab_dev: List[Tensor] = []
        self._had_signs_embd_dev: List[Optional[Tensor]] = [None] * self.tp_size
        self._had_signs_ff_dev: List[Optional[Tensor]] = [None] * self.tp_size
        self._ple_key_bf16_dev: List[Optional[Tensor]] = [None] * self.tp_size
        self._ple_val_bf16_dev: List[Optional[Tensor]] = [None] * self.tp_size
        self._ple_conv_f16_dev: List[Optional[Tensor]] = [None] * self.tp_size
        self._hc_scratch_dev: Dict[Tuple[int, int], Tensor] = {}

        if self.mode == "gfx1100":
            self._prepare_gfx1100_device_aux()

        # Sequence slots & JIT runner caches
        self._lock = threading.RLock()
        self._seq_slots: Dict[int, SequenceSlotState] = {}
        self._free_slots: List[SequenceSlotState] = []
        self._next_slot_idx: int = 0
        # Hippo's serving configuration has room to warm slot 0 for 256K.
        # Avoid invalidating all decode and QSA captures during the 157K prompt.
        self._highwater_idx_blocks: int = 65538 if self.cfg.kv.vram_kv_gib_per_card <= 1.25 else 32770
        self._jit_decode_runners: Dict[Any, Any] = {}
        self._jit_prefill_runners: Dict[Any, Any] = {}
        self._jit_rollback_runners: Dict[Any, Any] = {}
        self._jit_decode_io: Dict[Any, Dict[str, Any]] = {}
        self._jit_rollback_io: Dict[Any, Dict[str, Any]] = {}
        self._last_gpu_taps: Optional[Tensor] = None
        self._last_R_final_bf16: Optional[np.ndarray] = None
        self._last_R_final_bf16_by_seq: Dict[int, np.ndarray] = {}
        self._capture_R_final: bool = self._is_mtp_drafter_obj(self.drafter)
        self._prefill_jit: Optional[Any] = None
        self._batched_decode: Optional[Any] = None

        # Telemetry counters
        self._prefill_calls: int = 0
        self._prefill_tokens: int = 0
        self._prefill_ms: float = 0.0
        self._decode_calls: int = 0
        self._decode_tokens_emitted: int = 0
        self._decode_drafts_proposed: int = 0
        self._decode_drafts_accepted: int = 0
        self._decode_rollbacks: int = 0
        self._decode_ms: float = 0.0
        self._jit_hits: int = 0
        self._eager_fallbacks: int = 0
        self._watchdog_errors: int = 0
        self._closed: bool = False

    def _prepare_gfx1100_device_aux(self) -> None:
        """Upload RoPE tables, Hadamard signs, and Layer-1 PLE FP16/BF16 casts onto each GPU."""
        for r, dev in enumerate(self.devices):
            self._cos_tab_dev.append(Tensor(self._cos_tab_np, dtype=dtypes.float32, device=dev).realize())
            self._sin_tab_dev.append(Tensor(self._sin_tab_np, dtype=dtypes.float32, device=dev).realize())
            if self.hadamard is not None:
                self._had_signs_embd_dev[r] = Tensor(
                    self.hadamard.signs_2560.astype(np.float32), dtype=dtypes.float32, device=dev
                ).realize()
                self._had_signs_ff_dev[r] = Tensor(
                    self.hadamard.signs_640.astype(np.float32), dtype=dtypes.float32, device=dev
                ).realize()

            if self.device_shards is not None:
                sh = self.device_shards[r]
                if sh.has("blk.1.ple_conv1d.weight"):
                    conv_f32 = sh.tensor("blk.1.ple_conv1d.weight")
                    self._ple_conv_f16_dev[r] = conv_f32.cast(dtypes.float16).realize()
                if sh.has("blk.1.ple_key.weight"):
                    raw_k = sh.raw("blk.1.ple_key.weight")
                    k_f32 = dequant_q8_0_bytes(raw_k.buf.numpy(), raw_k.shape)
                    self._ple_key_bf16_dev[r] = Tensor(f32_to_bf16_u16(k_f32), dtype=dtypes.uint16, device=dev).realize()
                if sh.has("blk.1.ple_value.weight"):
                    raw_v = sh.raw("blk.1.ple_value.weight")
                    v_f32 = dequant_q8_0_bytes(raw_v.buf.numpy(), raw_v.shape)
                    self._ple_val_bf16_dev[r] = Tensor(f32_to_bf16_u16(v_f32), dtype=dtypes.uint16, device=dev).realize()

    def _get_hc_scratch(self, rank: int, T: int, *, do_ar: bool = True) -> Tensor:
        key = (rank, T, int(do_ar))
        if key not in self._hc_scratch_dev:
            n_floats = hc_decode_scratch_floats(T)
            self._hc_scratch_dev[key] = Tensor.zeros(n_floats, dtype=dtypes.float32, device=self.devices[rank]).realize()
        return self._hc_scratch_dev[key]

    # ------------------------------------------------------------------
    # Factory Constructors (3 Load Modes)
    # ------------------------------------------------------------------
    @classmethod
    def from_config(
        cls,
        cfg: Optional[EngineConfig] = None,
        *,
        use_jit: bool = True,
        load_drafter_weights: bool = True,
        load_tokenizer: bool = True,
        enable_vision: Optional[bool] = None,
        vram_pages_override: Optional[int] = None,
        ram_pages_override: Optional[int] = None,
    ) -> "FlashNextEngine":
        """Load real Qwen3.8-Flash-Next Gyro-M v2 weights across AMD:0 & AMD:1."""
        cfg = cfg or EngineConfig()
        devices = tuple(cfg.hw.devices)
        tp_size = len(devices)
        # Pre-initialize all GPU devices before allocating/mapping host-pinned DMA staging buffers
        # so KFD registers every gpu_id before AMD:0 allocates and frees host-pinned arenas.
        install_amd_kfd_acquire_vm_guard()
        for dev in devices:
            _ = Device[dev]

        loader = ShardedModelLoader.from_engine_config(cfg)
        from concurrent.futures import ThreadPoolExecutor as _TPE

        def _upload_one_rank(rank_dev: Tuple[int, str]) -> Tuple[DeviceWeightShard, DeviceWeightShard]:
            rank, dev = rank_dev
            sh = loader.upload_shard_to_device(
                rank,
                dev,
                tp_size=tp_size,
                pack_q8_0=False,
                shard_token_embd=True,
                router_bf16=False,
                shard_router=False,
                tensor_filter=lambda n: not _is_hc_lr_tensor(n),
            )
            hc_sh = loader.upload_shard_to_device(
                0,
                dev,
                tp_size=1,
                pack_q8_0=False,
                shard_token_embd=False,
                router_bf16=False,
                tensor_filter=_is_hc_lr_tensor,
            )
            return sh, hc_sh

        # Keep shard upload on main thread (TinyGrad Device/KFD allocator is main-thread-affine).
        uploaded = [_upload_one_rank((r, d)) for r, d in enumerate(devices)]
        device_shards = [u[0] for u in uploaded]
        hc_shards = [u[1] for u in uploaded]

        hadamard = loader.hadamard
        if hadamard is None and cfg.hadamard_txt and os.path.isfile(cfg.hadamard_txt):
            hadamard = parse_hadamard(cfg.hadamard_txt, n_layers=cfg.model.n_layers)

        ple_table: Optional[PleMmapTable] = None
        ple_prefetcher: Optional[AsyncPlePrefetcher] = None
        if cfg.ple_gguf and os.path.isfile(cfg.ple_gguf):
            ple_table = PleMmapTable(cfg.ple_gguf)
            ple_prefetcher = AsyncPlePrefetcher(ple_table, n_threads=4)

        tokenizer: Optional[Any] = None
        if load_tokenizer and cfg.tokenizer_dir and os.path.isdir(cfg.tokenizer_dir):
            tokenizer = QwenTokenizer(cfg.tokenizer_dir)

        gtt = GTTMailboxCluster(
            devices,
            n_embd=cfg.model.n_embd,
            max_decode_t=max(32, max(cfg.decode_buckets)),
            max_prefill_t=max(4096, cfg.prefill_chunk),
        )
        backing = AMDTwoTierKVBacking.from_pool_config(
            cfg.model,
            cfg.kv,
            devices=devices,
            tp_size=tp_size,
            vram_pages_override=vram_pages_override,
            ram_pages_override=ram_pages_override,
            lazy_ram=True,
        )
        kv_pool = PagedKVPool(
            cfg.model,
            cfg.kv,
            tp_size=tp_size,
            vram_pages_override=backing.vram_slots,
            ram_pages_override=backing.ram_slots,
            indexer_vram_pages_override=backing.idx_vram_slots,
            backing=backing,
        )
        radix = RadixPrefixCache(kv_pool, kv_cfg=cfg.kv, model_cfg=cfg.model)

        vis_on = cfg.vision_enabled if enable_vision is None else bool(enable_vision)
        vision: Optional[ElasticVisionManager] = None
        if vis_on and cfg.mmproj_gguf and os.path.isfile(cfg.mmproj_gguf):
            # AMDTwoTierKVBacking uses fixed GPU allocations; keep Vision off AMD:0 by default
            # (CPU or FLASH_NEXT_VISION_DEVICE) with vram_budget_bytes=0 so Vision never starves
            # AMD:0 of VRAM or falsely demotes 90% of VRAM KV pages without freeing physical memory.
            vis_dev = os.environ.get("FLASH_NEXT_VISION_DEVICE", "CPU")
            vis_budget = 0 if vis_dev.upper().startswith("CPU") else 0
            vision = ElasticVisionManager(
                kv_pool=kv_pool,
                mmproj_path=cfg.mmproj_gguf,
                idle_timeout_s=cfg.vision_elastic_idle_s,
                vram_budget_bytes=vis_budget,
                device=vis_dev,
            )

        eng = cls(
            cfg,
            mode="gfx1100",
            devices=devices,
            tp_size=tp_size,
            use_jit=use_jit,
            kv_backing=backing,
            kv_pool=kv_pool,
            radix_cache=radix,
            gtt_cluster=gtt,
            drafter=NoOpDrafter(),
            tokenizer=tokenizer,
            vision=vision,
            device_shards=device_shards,
            hc_shards=hc_shards,
            hadamard=hadamard,
            ple_table=ple_table,
            ple_prefetcher=ple_prefetcher,
        )
        eng.drafter = eng._build_gpu_drafter(cfg.drafter, load_weights=load_drafter_weights)
        eng._capture_R_final = eng._is_mtp_drafter_obj(eng.drafter)
        return eng

    @staticmethod
    def _is_mtp_drafter_obj(dr: Optional[BaseDrafter]) -> bool:
        if dr is None:
            return False
        if isinstance(dr, (MTPDrafter, GPUShardedMTPDrafter)):
            return True
        if isinstance(dr, HybridDrafter) and isinstance(dr.neural, (MTPDrafter, GPUShardedMTPDrafter)):
            return True
        return False

    def _close_drafter_if_needed(self, dr: Optional[BaseDrafter], keep_neural: Optional[BaseDrafter] = None) -> None:
        if dr is None:
            return
        neural = dr.neural if isinstance(dr, HybridDrafter) else dr
        if neural is keep_neural:
            return
        if hasattr(neural, "close"):
            try:
                neural.close()
            except Exception:
                pass

    def _clear_decode_jit_caches(self) -> None:
        self._jit_decode_runners.clear()
        self._jit_rollback_runners.clear()
        for io_map in (self._jit_decode_io, self._jit_rollback_io):
            for entry in io_map.values():
                for obj in entry.get("_all", []):
                    obj.deallocate()
            io_map.clear()

    def _build_gpu_drafter(self, dcfg: DrafterConfig, *, load_weights: bool = True) -> BaseDrafter:
        kind = dcfg.kind
        if self.mode == "gfx1100" and self.use_jit and 8 in self.cfg.decode_buckets:
            dcfg.max_draft_tokens = min(int(dcfg.max_draft_tokens), 7)
            dcfg.suffix_max_draft = min(int(dcfg.suffix_max_draft), 7)
        cur_neural = self.drafter.neural if isinstance(self.drafter, HybridDrafter) else self.drafter
        if kind in ("none", "suffix"):
            self._close_drafter_if_needed(self.drafter)
            return build_drafter(dcfg, model_cfg=self.model_cfg)
        if not load_weights or self.mode != "gfx1100":
            return build_drafter(dcfg, model_cfg=self.model_cfg)

        if kind in ("dflash2", "hybrid_dflash2"):
            pack = dcfg.dflash2_pack_path
            if pack and os.path.isfile(pack):
                if isinstance(cur_neural, GPUShardedDFlash2Drafter):
                    neural = cur_neural
                    neural.max_draft_tokens = min(int(dcfg.max_draft_tokens), neural.df_cfg.n_drafts)
                else:
                    for d in self.devices:
                        try:
                            Device[d].synchronize()
                        except Exception:
                            pass
                    self._close_drafter_if_needed(self.drafter)
                    gc.collect()
                    for d in self.devices:
                        try:
                            Device[d].allocator.free_cache()
                        except Exception:
                            pass
                    neural = GPUShardedDFlash2Drafter(dcfg, self, use_jit=self.use_jit)
                if kind == "dflash2":
                    return neural
                return HybridDrafter(neural, SuffixDrafter(dcfg), cfg=dcfg, name="hybrid_dflash2")
            return build_drafter(dcfg, model_cfg=self.model_cfg)

        if kind in ("mtp", "hybrid_mtp"):
            rt_dir = dcfg.mtp_dir
            if rt_dir and os.path.isdir(rt_dir):
                if isinstance(cur_neural, GPUShardedMTPDrafter):
                    neural = cur_neural
                    neural.max_draft_tokens = max(1, int(dcfg.max_draft_tokens))
                    neural.spec_min_p = float(dcfg.spec_min_p)
                else:
                    for d in self.devices:
                        try:
                            Device[d].synchronize()
                        except Exception:
                            pass
                    self._close_drafter_if_needed(self.drafter)
                    gc.collect()
                    for d in self.devices:
                        try:
                            Device[d].allocator.free_cache()
                        except Exception:
                            pass
                    neural = GPUShardedMTPDrafter(dcfg, self, use_jit=self.use_jit)
                if kind == "mtp":
                    return neural
                return HybridDrafter(neural, SuffixDrafter(dcfg), cfg=dcfg, name="hybrid_mtp")
            return build_drafter(dcfg, model_cfg=self.model_cfg)

        return build_drafter(dcfg, model_cfg=self.model_cfg)

    @staticmethod
    def _build_drafter_for_real_weights(
        cfg: EngineConfig,
        loader: ShardedModelLoader,
        *,
        load_weights: bool = True,
    ) -> BaseDrafter:
        kind = cfg.drafter.kind
        if kind in ("none", "suffix"):
            return build_drafter(cfg.drafter, model_cfg=cfg.model)
        dflash_w: Optional[DFlash2ModelWeights] = None
        if load_weights and kind in ("dflash2", "hybrid_dflash2"):
            pack = cfg.drafter.dflash2_pack_path
            vocab = cfg.drafter.dflash2_vocab_path
            if pack and os.path.isfile(pack):
                try:
                    emb = loader.load_cpu_slice("token_embd.weight", rank=0, tp_size=1, dequant=True, shard_token_embd=False)
                    head = loader.load_cpu_slice("output.weight", rank=0, tp_size=1, dequant=True)
                    dflash_w = load_dflash2_weights_from_pack(pack, vocab, np.asarray(emb, dtype=np.float32), np.asarray(head, dtype=np.float32))
                except Exception:
                    dflash_w = None
        return build_drafter(cfg.drafter, model_cfg=cfg.model, dflash2_weights=dflash_w)

    @classmethod
    def from_reference_model(
        cls,
        ref_model: ReferenceFlashNextModel,
        *,
        devices: Optional[Sequence[str]] = None,
        tp_size: int = 2,
        kv_codec: Literal["k8v4", "t3tcq"] = "k8v4",
        drafter_kind: Literal["none", "dflash2", "mtp", "suffix", "hybrid_dflash2", "hybrid_mtp"] = "none",
        quantize_weights: bool = True,
        expert_quant: Literal["fp32", "q8_0", "tq2_t"] = "q8_0",
        use_jit: bool = False,
        drafter: Optional[BaseDrafter] = None,
        vram_pages: int = 64,
        ram_pages: int = 128,
        seed: int = 42,
    ) -> "FlashNextEngine":
        """Build a TP=2 / EP=2 engine directly from a ReferenceFlashNextModel for fast parity testing."""
        dev_list = tuple(devices) if devices is not None else tuple(["CPU"] * tp_size)
        if len(dev_list) != tp_size:
            raise ValueError(f"devices={dev_list!r} length must equal tp_size={tp_size}")

        mcfg = ref_model.cfg
        kv_cfg = KVPoolConfig(
            codec=kv_codec,
            page_tokens=64,
            max_context=max(2048, ref_model.max_seq),
            vram_kv_gib_per_card=0.05,
            ram_kv_gib=0.1,
        )
        dcfg = DrafterConfig(kind=drafter_kind, sharded=(tp_size == 2), max_draft_tokens=4)
        ecfg = EngineConfig(
            model=mcfg,
            hw=HardwareConfig(devices=dev_list),
            kv=kv_cfg,
            drafter=dcfg,
            prefill_chunk=256,
            vision_enabled=False,
        )

        shards = _build_generic_shards_from_reference(
            ref_model,
            devices=dev_list,
            tp_size=tp_size,
            quantize_weights=quantize_weights,
            expert_quant=expert_quant,
        )

        gtt = GTTMailboxCluster(
            dev_list,
            n_embd=mcfg.n_embd,
            max_decode_t=32,
            max_prefill_t=256,
            max_draft_t=16,
            lm_topk=min(64, mcfg.n_vocab),
        )
        backing = AMDTwoTierKVBacking.from_pool_config(
            mcfg,
            kv_cfg,
            devices=dev_list,
            tp_size=tp_size,
            vram_pages_override=vram_pages,
            ram_pages_override=ram_pages,
            lazy_ram=True,
        )
        kv_pool = PagedKVPool(
            mcfg,
            kv_cfg,
            tp_size=tp_size,
            vram_pages_override=vram_pages,
            ram_pages_override=ram_pages,
            indexer_vram_pages_override=backing.idx_vram_slots,
            backing=backing,
        )
        radix = RadixPrefixCache(kv_pool, kv_cfg=kv_cfg, model_cfg=mcfg)

        if drafter is None:
            drafter = cls._build_synthetic_drafter(dcfg, mcfg, seed=seed)

        return cls(
            ecfg,
            mode="reference",
            devices=dev_list,
            tp_size=tp_size,
            use_jit=use_jit,
            kv_backing=backing,
            kv_pool=kv_pool,
            radix_cache=radix,
            gtt_cluster=gtt,
            drafter=drafter,
            generic_shards=shards,
            ple_ref_table=ref_model.ple_table,
            ple_consts=ref_model.ple_consts,
            ref_model=ref_model,
            cos_tab_np=ref_model.cos_tab,
            sin_tab_np=ref_model.sin_tab,
        )

    @classmethod
    def from_mock(
        cls,
        cfg: Optional[EngineConfig] = None,
        *,
        drafter_kind: Optional[Literal["none", "dflash2", "mtp", "suffix", "hybrid_dflash2", "hybrid_mtp"]] = None,
        model_cfg: Optional[ModelConfig] = None,
        tp_size: int = 2,
        kv_codec: Optional[Literal["k8v4", "t3tcq"]] = None,
        seed: int = 42,
        vram_pages: int = 64,
        ram_pages: int = 128,
        tokenizer: Optional[Any] = None,
    ) -> "FlashNextEngine":
        """Create a fast 100% CPU-only engine backed by a scaled TP=2 ReferenceFlashNextModel."""
        mcfg = model_cfg or scaled_test_config()
        d_kind = drafter_kind or (cfg.drafter.kind if cfg is not None else "hybrid_dflash2")
        codec = kv_codec or (cfg.kv.codec if cfg is not None else "k8v4")
        ref = ReferenceFlashNextModel(mcfg, seed=seed, max_seq=512, use_hadamard=True)
        eng = cls.from_reference_model(
            ref,
            devices=("CPU",) * tp_size,
            tp_size=tp_size,
            kv_codec=codec,
            drafter_kind=d_kind,
            quantize_weights=False,
            use_jit=False,
            vram_pages=vram_pages,
            ram_pages=ram_pages,
            seed=seed,
        )
        eng.mode = "mock"
        eng.tokenizer = tokenizer if tokenizer is not None else SimpleTextTokenizer()
        return eng

    @staticmethod
    def _build_synthetic_drafter(
        dcfg: DrafterConfig,
        mcfg: ModelConfig,
        *,
        seed: int = 42,
    ) -> BaseDrafter:
        kind = dcfg.kind
        if kind in ("none", "suffix"):
            return build_drafter(dcfg, model_cfg=mcfg)
        df2_w: Optional[DFlash2ModelWeights] = None
        mtp_w: Optional[MTPModelWeights] = None
        if kind in ("dflash2", "hybrid_dflash2"):
            n_h = 8 if mcfg.n_embd >= 128 else 4
            kv_h = 2
            hd = max(16, mcfg.n_embd // n_h)
            df2_w = DFlash2ModelWeights.make_synthetic(
                hidden=mcfg.n_embd,
                layers=2,
                heads=n_h,
                kv_heads=kv_h,
                head_dim=hd,
                inter=mcfg.n_embd * 2,
                vocab=mcfg.n_vocab,
                draft_vocab_size=min(mcfg.n_vocab, max(32, mcfg.n_vocab // 2)),
                rank=32,
                top_k=min(16, mcfg.n_vocab),
                conv_group=16,
                window=64,
                block=min(8, dcfg.max_draft_tokens + 1),
                taps=DEFAULT_DFLASH2_TAP_LAYERS,
                mask_token=mcfg.n_vocab - 1,
                seed=seed,
            )
        if kind in ("mtp", "hybrid_mtp"):
            mtp_w = MTPModelWeights.make_synthetic(
                n_embd=mcfg.n_embd,
                hc=mcfg.hc,
                hc_lr=mcfg.hc_lr,
                n_head=mcfg.n_head,
                n_head_kv=mcfg.n_head_kv,
                head_dim=mcfg.head_dim,
                n_rot=mcfg.n_rot,
                n_expert=mcfg.n_expert,
                n_expert_used=mcfg.n_expert_used,
                n_ff=mcfg.n_ff,
                vocab=mcfg.n_vocab,
                draft_vocab_size=min(mcfg.n_vocab, max(32, mcfg.n_vocab // 2)),
                mtp_window=64,
                seed=seed + 1,
            )
        return build_drafter(dcfg, model_cfg=mcfg, dflash2_weights=df2_w, mtp_weights=mtp_w)

    # ------------------------------------------------------------------
    # Sequence Slot Lifecycle
    # ------------------------------------------------------------------
    def _get_or_create_slot(self, seq_id: int) -> SequenceSlotState:
        with self._lock:
            slot = self._seq_slots.get(seq_id)
            if slot is None:
                if self._free_slots:
                    # Prefer lowest slot_idx so single-sequence requests reuse warm slot_idx=0 @TinyJit!
                    self._free_slots.sort(key=lambda s: s.slot_idx)
                    slot = self._free_slots.pop(0)
                    try:
                        slot.reset_for_seq(seq_id)
                    except Exception:
                        self._free_slots.append(slot)
                        raise
                else:
                    used_idxs = {sl.slot_idx for sl in self._seq_slots.values()} | {sl.slot_idx for sl in self._free_slots}
                    s_idx = 0
                    while s_idx in used_idxs:
                        s_idx += 1
                    self._next_slot_idx = max(self._next_slot_idx, s_idx + 1)
                    slot = SequenceSlotState(
                        seq_id=seq_id,
                        slot_idx=s_idx,
                        model_cfg=self.model_cfg,
                        kv_cfg=self.cfg.kv,
                        devices=self.devices,
                        mode="gfx1100" if self.mode == "gfx1100" else "generic",
                        max_spec_k=max(16, self.cfg.drafter.max_draft_tokens + 1),
                        init_idx_cap=self._highwater_idx_blocks if s_idx == 0 else min(self._highwater_idx_blocks, 32770),
                    )
                self._seq_slots[seq_id] = slot
            return slot

    def _get_or_create_prefill_jit(self) -> Optional[Any]:
        if self.mode != "gfx1100" or not self.use_jit:
            return None
        if self._prefill_jit is None:
            from flash_next.prefill_jit import PrefillJitExecutor
            self._prefill_jit = PrefillJitExecutor(self, max_chunk_t=int(os.environ.get("FLASH_NEXT_PREFILL_MAX_CHUNK_T", "1024")))
        return self._prefill_jit

    def supports_batched_decode_for(self, batch_size: int) -> bool:
        """Return True when a decode batch of size `batch_size` routes to BatchedDecodeExecutor."""
        if self.mode != "gfx1100" or not self.use_jit or int(batch_size) < 2:
            return False
        if os.environ.get("FLASH_NEXT_ENABLE_BATCHED_DECODE", "0") != "1":
            return False
        bd = self._get_or_create_batched_decode()
        return bd is not None and int(batch_size) <= bd.max_slots

    def _get_or_create_batched_decode(self) -> Optional[Any]:
        if self.mode != "gfx1100" or not self.use_jit:
            return None
        if self._batched_decode is None:
            from flash_next.batched_decode import BatchedDecodeExecutor
            cfg_b = max(2, min(8, int(getattr(self.cfg, "max_batch_size", 4))))
            buckets = tuple(b for b in (2, 4, 8) if b <= max(4, cfg_b)) or (2, 4)
            self._batched_decode = BatchedDecodeExecutor(
                self,
                max_slots=max(cfg_b, max(buckets)),
                batch_buckets=buckets,
                max_idx_blocks_cap=int(os.environ.get("FLASH_NEXT_BATCHED_IDX_BLOCKS", "8192")),
            )
        return self._batched_decode

    def _close_accelerated_executors(self) -> None:
        if self._prefill_jit is not None:
            try:
                self._prefill_jit.close()
            except Exception:
                pass
            self._prefill_jit = None
        if self._batched_decode is not None:
            try:
                self._batched_decode.close()
            except Exception:
                pass
            self._batched_decode = None

    def release_sequence(self, seq_id: int) -> None:
        with self._lock:
            slot = self._seq_slots.pop(seq_id, None)
            if slot is not None and self.mode == "gfx1100":
                if len(self._free_slots) < max(4, int(self.cfg.kv.max_active_seqs)):
                    self._free_slots.append(slot)
                    # Keep lowest slot_idx at top of stack so solo requests always reuse slot 0's cached decode JITs
                    self._free_slots.sort(key=lambda s: s.slot_idx, reverse=True)
                else:
                    for d in self.devices:
                        try:
                            Device[d].synchronize()
                        except Exception:
                            pass
        if self._batched_decode is not None:
            self._batched_decode.release_arena_slot(seq_id)
        self._last_R_final_bf16_by_seq.pop(seq_id, None)
        if self.drafter is not None:
            self.drafter.reset_sequence(seq_id)

    def snapshot_recurrent(
        self,
        seq_id: int,
        pos: int,
        boundary_kind: BoundaryKind,
    ) -> RecurrentCheckpoint:
        with self._lock:
            if self._batched_decode is not None:
                self._batched_decode.sync_to_engine_slot(seq_id)
            slot = self._get_or_create_slot(seq_id)
            return slot.snapshot_to_checkpoint(pos, boundary_kind)

    def _ensure_slot_idx_capacity(self, slot: SequenceSlotState, target_pos: int) -> bool:
        """Grow slot idx_pooled_bf16 if needed, pre-evicting stale decode/QSA JITs & idle slots BEFORE allocating."""
        if self.mode == "gfx1100" and slot.needed_idx_bucket(target_pos) > slot.max_idx_blocks:
            # Synchronize BOTH GPUs BEFORE clearing any JIT caches or slots so no in-flight kernels lose buffers!
            for dev in self.devices:
                Device[dev].synchronize()
            self._clear_decode_jit_caches()
            if self._prefill_jit is not None and hasattr(self._prefill_jit, "_qsa_jits"):
                self._prefill_jit._qsa_jits.clear()
            if self._free_slots:
                self._free_slots.clear()
            for dev in self.devices:
                Device[dev].synchronize()
            gc.collect()
            for dev in self.devices:
                alloc = getattr(Device[dev], "allocator", None)
                if alloc is not None and hasattr(alloc, "free_cache"):
                    alloc.free_cache()
        grew = slot.ensure_idx_capacity(target_pos)
        if grew and self.mode == "gfx1100":
            if slot.max_idx_blocks > self._highwater_idx_blocks:
                self._highwater_idx_blocks = slot.max_idx_blocks
        return grew

    def restore_recurrent(self, seq_id: int, checkpoint: RecurrentCheckpoint) -> None:
        with self._lock:
            if self._batched_decode is not None:
                self._batched_decode._synced_epoch.pop(int(seq_id), None)
            slot = self._get_or_create_slot(seq_id)
            self._ensure_slot_idx_capacity(slot, int(checkpoint.pos) + 64)
            slot.restore_from_checkpoint(checkpoint)

    # ------------------------------------------------------------------
    # Runtime Drafter Switching & Telemetry
    # ------------------------------------------------------------------
    def set_drafter(
        self,
        drafter_or_kind: Union[BaseDrafter, Literal["none", "dflash2", "mtp", "suffix", "hybrid_dflash2", "hybrid_mtp"]],
        *,
        max_draft_tokens: Optional[int] = None,
        spec_min_p: Optional[float] = None,
        scheduler: Optional[ContinuousBatchScheduler] = None,
    ) -> BaseDrafter:
        """Hot-swap the active speculative drafter at runtime for A/B benchmarking."""
        with self._lock:
            if isinstance(drafter_or_kind, str):
                new_cfg = DrafterConfig(
                    kind=drafter_or_kind,  # type: ignore[arg-type]
                    sharded=(self.tp_size == 2),
                    max_draft_tokens=max_draft_tokens if max_draft_tokens is not None else self.cfg.drafter.max_draft_tokens,
                    spec_min_p=spec_min_p if spec_min_p is not None else self.cfg.drafter.spec_min_p,
                    mtp_window=self.cfg.drafter.mtp_window,
                    dflash2_pack_path=self.cfg.drafter.dflash2_pack_path,
                    dflash2_vocab_path=self.cfg.drafter.dflash2_vocab_path,
                    mtp_dir=self.cfg.drafter.mtp_dir,
                    suffix_min_match=self.cfg.drafter.suffix_min_match,
                    suffix_max_draft=self.cfg.drafter.suffix_max_draft,
                )
                self.cfg.drafter = new_cfg
                if self.mode == "gfx1100":
                    self._close_accelerated_executors()
                    self._clear_decode_jit_caches()
                    self._clear_hcq2_eager_caches()
                    self._last_R_final_bf16_by_seq.clear()
                    new_drafter = self._build_gpu_drafter(new_cfg, load_weights=True)
                else:
                    new_drafter = self._build_synthetic_drafter(new_cfg, self.model_cfg)
            else:
                new_drafter = drafter_or_kind

            self.drafter = new_drafter
            self._capture_R_final = self._is_mtp_drafter_obj(new_drafter)
            if scheduler is not None:
                scheduler.drafter = new_drafter
            return self.drafter

    def telemetry(self) -> Dict[str, Any]:
        """Return comprehensive engine, KV pool, GTT mailbox, and drafter A/B telemetry."""
        with self._lock:
            acc_rate = (
                float(self._decode_drafts_accepted) / float(self._decode_drafts_proposed)
                if self._decode_drafts_proposed > 0
                else 0.0
            )
            decode_tps = (
                (float(self._decode_tokens_emitted) / (self._decode_ms / 1000.0))
                if self._decode_ms > 0.0
                else 0.0
            )
            prefill_tps = (
                (float(self._prefill_tokens) / (self._prefill_ms / 1000.0))
                if self._prefill_ms > 0.0
                else 0.0
            )
            return {
                "mode": self.mode,
                "devices": list(self.devices),
                "tp_size": self.tp_size,
                "use_jit": self.use_jit,
                "active_sequences": len(self._seq_slots),
                "tap_layers": list(self.tap_layers),
                "prefill": {
                    "calls": self._prefill_calls,
                    "tokens": self._prefill_tokens,
                    "total_ms": self._prefill_ms,
                    "tok_per_s": prefill_tps,
                },
                "decode": {
                    "calls": self._decode_calls,
                    "tokens_emitted": self._decode_tokens_emitted,
                    "drafts_proposed": self._decode_drafts_proposed,
                    "drafts_accepted": self._decode_drafts_accepted,
                    "draft_acceptance_rate": acc_rate,
                    "rollbacks": self._decode_rollbacks,
                    "total_ms": self._decode_ms,
                    "tok_per_s": decode_tps,
                    "jit_hits": self._jit_hits,
                    "eager_fallbacks": self._eager_fallbacks,
                },
                "gtt": {
                    "total_bytes": self.gtt_cluster.total_bytes,
                    "watchdog_errors": self._watchdog_errors,
                },
                "kv_backing": self.kv_backing.stats(),
                "kv_pool": self.kv_pool.telemetry(),
                "radix_cache": self.radix_cache.stats(),
                "drafter": self.drafter.stats() if self.drafter is not None else {"name": "none"},
                "vision": self.vision.stats() if self.vision is not None else None,
                "prefill_jit": self._prefill_jit.stats() if self._prefill_jit is not None else None,
                "batched_decode": self._batched_decode.stats() if self._batched_decode is not None else None,
            }

    def create_scheduler(self) -> ContinuousBatchScheduler:
        return ContinuousBatchScheduler(
            runner=self,
            kv_pool=self.kv_pool,
            radix_cache=self.radix_cache,
            engine_cfg=self.cfg,
            drafter=self.drafter,
        )

    def create_serving_engine(self, model_id: str = "qwen3.8-flash-next") -> ServingEngine:
        sched = self.create_scheduler()
        return ServingEngine(
            scheduler=sched,
            tokenizer=self.tokenizer,
            vision=self.vision,
            model_id=model_id,
            engine_cfg=self.cfg,
        )

    # ------------------------------------------------------------------
    # Full 48-Layer RDNA3 gfx1100 Dual-GPU Forward Pass
    # ------------------------------------------------------------------
    def _w_raw(self, rank: int, name: str) -> Tensor:
        assert self.device_shards is not None
        if _is_hc_lr_tensor(name) and self.hc_shards is not None and self.hc_shards[rank].has(name):
            return self.hc_shards[rank].raw(name).buf
        return self.device_shards[rank].raw(name).buf

    def _w_tensor(self, rank: int, name: str) -> Tensor:
        assert self.device_shards is not None
        return self.device_shards[rank].tensor(name)

    def _build_gfx1100_forward_rank(
        self,
        rank: int,
        slot: SequenceSlotState,
        toks_dev: Tensor,
        pos_dev: Tensor,
        seq_ids_dev: Tensor,
        ple_raw_dev: Tensor,
        total_blocks_dev: Tensor,
        T: int,
        *,
        is_prefill: bool,
        emit_snap: bool,
        greedy_lm: bool,
        microbatch_idx: int = 0,
        idx_max_blocks: int = 4096,
        multimodal_emb_dev: Optional[Tensor] = None,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        carry_in: Optional[Dict[str, Any]] = None,
        slot_bufs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Construct the complete 48-layer hybrid TinyGrad UOp graph for ONE rank.

        CRITICAL HCQ2 rule:
          - Never touches any shared Buffer across AMD:0 and AMD:1!
          - All cross-GPU communication flows exclusively through this rank's
            independent `mbox_vas` (u64[8]) and `tag_buf` (u32[1]) tensors.
          - Caller realizes BOTH ranks together in ONE joint `Tensor.realize(...)`!
        """
        c = self.model_cfg
        dev = self.devices[rank]
        arch = get_device_arch(dev)
        spec = self.specs[rank]
        use_ar = self.tp_size == 2
        r_bf16 = self.cfg.hw.use_bf16_residual
        codec = self.cfg.kv.codec

        mbox_dec = self.gtt_cluster.va_table("decode_bf16", rank) if use_ar else None
        mbox_pf = self.gtt_cluster.va_table(f"prefill_q8_{microbatch_idx & 1}", rank) if use_ar else None
        mbox_lm = self.gtt_cluster.va_table("lm_head", rank) if use_ar else None
        tag_buf = self.gtt_cluster.bump_tag_uop(rank) if use_ar else self.gtt_cluster.tag_buf(rank)
        err_dev = self.gtt_cluster.err_dev(rank)
        scratch_ar = self._get_hc_scratch(rank, T, do_ar=True) if T <= 16 else None
        scratch_noar = self._get_hc_scratch(rank, T, do_ar=False) if T <= 16 else None

        l_end = c.n_layers if layer_end is None else int(layer_end)
        v_local = spec.vocab_hi - spec.vocab_lo
        if carry_in is not None:
            R = carry_in["R"]
            pending_bo: Optional[Tensor] = carry_in["pending_bo"]
            pending_inj: Optional[Tensor] = carry_in["pending_inj"]
            pending_call_id: int = int(carry_in["pending_call_id"])
        else:
            # 0. Token embedding lookup from vocab-sharded Q8_0 token_embd (+ AllReduce if sharded)
            emb_local = Tensor.empty(T * c.n_embd, dtype=dtypes.float32, device=dev)
            emb_kname = f"q8_0_emb_lookup_t{T}_v0_{spec.vocab_lo}"
            emb_local = emb_local.custom_kernel(
                self._w_raw(rank, "token_embd.weight").reshape(-1),
                toks_dev.reshape(-1),
                fxn=make_program_fxn(
                    emb_kname,
                    _q8_0_emb_lookup_src(T, c.n_embd, spec.vocab_lo, v_local, name=emb_kname),
                    T * ((c.n_embd + 255) // 256),
                    256,
                    Estimates(ops=T * c.n_embd * 2, mem=T * (c.n_embd // 32) * 34),
                    arch,
                ),
            )[0].reshape(T, c.n_embd)
            if use_ar:
                if not is_prefill and T <= 32:
                    emb = gtt_allreduce_bf16(emb_local, mbox_dec, tag_buf, T, c.n_embd, call_id=240)
                else:
                    packed_e = gtt_allreduce_q8_pack(emb_local, mbox_pf, tag_buf, T, c.n_embd, call_id=240)
                    emb = gtt_allreduce_q8_unpack_add(packed_e, mbox_pf, tag_buf, T, c.n_embd, call_id=240)
            else:
                emb = emb_local
            if multimodal_emb_dev is not None:
                emb = emb + multimodal_emb_dev

            # Broadcast emb[T, 2560] -> R[T, 4, 2560]
            r_dt = dtypes.uint16 if r_bf16 else dtypes.float32
            R = Tensor.empty(T * c.hc * c.n_embd, dtype=r_dt, device=dev)
            hc_init_name = f"hc_init_r_t{T}_{'bf16' if r_bf16 else 'f32'}"
            R = R.custom_kernel(
                emb.reshape(-1),
                fxn=make_program_fxn(
                    hc_init_name,
                    _hc_init_r_src(T, r_bf16=r_bf16, name=hc_init_name),
                    (T * c.n_embd + 255) // 256,
                    256,
                    Estimates(ops=T * c.hc_dim, mem=T * c.hc_dim * (2 if r_bf16 else 4)),
                    arch,
                ),
            )[0].reshape(T, c.hc, c.n_embd)

            # Running pending FFN write carried from layer l-1 into layer l's fused HC decode read
            pending_bo: Optional[Tensor] = None
            pending_inj: Optional[Tensor] = None
            pending_call_id: int = 0

        s_ple_hist = slot_bufs["ple_hist"] if slot_bufs is not None else slot.ple_hist[rank]
        s_page_table = slot_bufs["page_table_dev"] if slot_bufs is not None else slot.page_table_dev[rank]
        s_idx_pooled = slot_bufs["idx_pooled"] if slot_bufs is not None else slot.idx_pooled_bf16[rank]
        s_idx_tail = slot_bufs["idx_tail"] if slot_bufs is not None else slot.idx_tail[rank]
        s_idx_dead = slot_bufs["idx_dead"] if slot_bufs is not None else slot.idx_dead[rank]
        s_gdn_states = slot_bufs["gdn_states"] if slot_bufs is not None else slot.gdn_states[rank]
        s_gdn_convs = slot_bufs["gdn_conv_states"] if slot_bufs is not None else slot.gdn_conv_states[rank]

        new_gdn_states: List[Tensor] = []
        new_gdn_convs: List[Tensor] = []
        snap_gdn_states: List[Optional[Tensor]] = []
        snap_gdn_convs: List[Optional[Tensor]] = []
        new_ple_hist: Tensor = s_ple_hist
        snap_ple_hist: Optional[Tensor] = None
        new_idx_pooled: List[Tensor] = []
        new_idx_tails: List[Tensor] = []
        new_idx_deads: List[Tensor] = []
        snap_idx_tails: List[Optional[Tensor]] = []
        new_kv_pools: List[Tensor] = []
        taps_captured: Dict[int, Tensor] = {}

        h_k_l = len(spec.gdn_k_heads)
        h_v_l = len(spec.gdn_v_heads)
        c_local = (2 * h_k_l + h_v_l) * c.ssm_state_size
        v_local_dim = h_v_l * c.ssm_state_size
        q_heads_l = len(spec.qsa_q_heads)
        kv_heads_l = len(spec.qsa_kv_heads)
        n_ff_sh_l = spec.shexp_hi - spec.shexp_lo

        is_grouped = (layer_start > 0 or l_end < c.n_layers)
        for l in range(layer_start, l_end):
            p = f"blk.{l}"

            # --- Layer 1 PLE runs BEFORE Layer 1's hc_attn_read (after Layer 0 FFN write!) ---
            if l == c.ple_layer:
                if pending_bo is not None and pending_inj is not None:
                    if use_ar:
                        if not is_prefill and T <= 32:
                            bo_sum = gtt_allreduce_bf16(pending_bo, mbox_dec, tag_buf, T, c.n_embd, call_id=pending_call_id)
                        else:
                            pk = gtt_allreduce_q8_pack(pending_bo, mbox_pf, tag_buf, T, c.n_embd, call_id=pending_call_id)
                            bo_sum = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tag_buf, T, c.n_embd, call_id=pending_call_id)
                    else:
                        bo_sum = pending_bo
                    R = hc_write_prefill(R, bo_sum, pending_inj, T, r_bf16=r_bf16)
                    pending_bo = None
                    pending_inj = None

                R_f32 = R.bitcast(dtypes.bfloat16).cast(dtypes.float32).contiguous() if r_bf16 else R
                if is_prefill:
                    ple_emb_f32 = ple_iq4nl_dequant(ple_raw_dev)
                    ple_q8 = quantize_f32_to_q8_1(ple_emb_f32, T, c.n_embd)
                    proj_k = q8_wmma_prefill(self._w_raw(rank, f"{p}.ple_key.weight"), ple_q8, c.hc_dim, c.n_embd, T)
                    proj_v = q8_wmma_prefill(self._w_raw(rank, f"{p}.ple_value.weight"), ple_q8, c.n_embd, c.n_embd, T)
                    R_ple, new_ple_hist, snap_ple_hist = ple_iq4nl_dequant_and_forward(
                        R_f32.reshape(T, c.hc_dim),
                        s_ple_hist,
                        self._w_tensor(rank, f"{p}.ple_norm_key.weight"),
                        self._w_tensor(rank, f"{p}.ple_norm_query.weight"),
                        self._w_tensor(rank, f"{p}.ple_norm_conv.weight"),
                        self._ple_conv_f16_dev[rank],
                        proj_key=proj_k,
                        proj_value=proj_v,
                        eps=c.rms_eps,
                        is_prefill=True,
                        emit_snap=False,
                    )
                    new_ple_hist = s_ple_hist.assign(new_ple_hist)
                else:
                    R_ple, new_ple_hist, snap_ple_hist = ple_iq4nl_dequant_and_forward(
                        R_f32.reshape(T, c.hc_dim),
                        s_ple_hist,
                        self._w_tensor(rank, f"{p}.ple_norm_key.weight"),
                        self._w_tensor(rank, f"{p}.ple_norm_query.weight"),
                        self._w_tensor(rank, f"{p}.ple_norm_conv.weight"),
                        self._ple_conv_f16_dev[rank],
                        raw_iq4nl=ple_raw_dev,
                        w_key_bf16=self._ple_key_bf16_dev[rank],
                        w_val_bf16=self._ple_val_bf16_dev[rank],
                        eps=c.rms_eps,
                        is_prefill=False,
                        emit_snap=emit_snap,
                    )
                R = R_ple.cast(dtypes.bfloat16).bitcast(dtypes.uint16).reshape(T, c.hc, c.n_embd).contiguous() if r_bf16 else R_ple.reshape(T, c.hc, c.n_embd).contiguous()

            # --- 1. Attention HC Read (fusing previous layer's FFN GTT AllReduce + HC Write!) ---
            if not is_prefill and T <= 16:
                R, mixed_attn, inj_attn, xq_attn = hc_fused_decode(
                    R,
                    self._w_tensor(rank, f"{p}.hc_attn_norm.weight"),
                    self._w_raw(rank, f"{p}.hc_attn_down.weight"),
                    self._w_raw(rank, f"{p}.hc_attn_up.weight"),
                    scratch_ar if (use_ar and pending_bo is not None) else scratch_noar,
                    err_dev,
                    T,
                    w_inj=self._w_raw(rank, f"{p}.hc_attn_inject.weight"),
                    bo_in=pending_bo,
                    inj_prev=pending_inj,
                    mbox_vas=mbox_dec if (use_ar and pending_bo is not None) else None,
                    tag_buf=tag_buf if (use_ar and pending_bo is not None) else None,
                    r_bf16=r_bf16,
                    emit_q8=True,
                    call_id=pending_call_id,
                    eps=c.rms_eps,
                )
            else:
                if pending_bo is not None and pending_inj is not None:
                    if use_ar:
                        if not is_prefill and T <= 32:
                            bo_sum = gtt_allreduce_bf16(pending_bo, mbox_dec, tag_buf, T, c.n_embd, call_id=pending_call_id)
                        else:
                            pk = gtt_allreduce_q8_pack(pending_bo, mbox_pf, tag_buf, T, c.n_embd, call_id=pending_call_id)
                            bo_sum = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tag_buf, T, c.n_embd, call_id=pending_call_id)
                    else:
                        bo_sum = pending_bo
                    R = hc_write_prefill(R, bo_sum, pending_inj, T, r_bf16=r_bf16)
                mixed_attn, inj_attn, xq_attn = hc_read_prefill(
                    R,
                    self._w_tensor(rank, f"{p}.hc_attn_norm.weight"),
                    self._w_raw(rank, f"{p}.hc_attn_down.weight"),
                    self._w_raw(rank, f"{p}.hc_attn_up.weight"),
                    T,
                    w_inj=self._w_raw(rank, f"{p}.hc_attn_inject.weight"),
                    r_bf16=r_bf16,
                    emit_q8=True,
                    eps=c.rms_eps,
                )

            # Capture DFlash2 tap for layer (l - 1): R now equals R'_{l-1} BEFORE layer l writes!
            if (l - 1) in self._tap_slots_by_layer and rank == 0:
                tap_out = Tensor.empty(T * c.n_embd, dtype=dtypes.float32, device=dev)
                tkname = f"df2_tap_mean_t{T}_{'bf16' if r_bf16 else 'f32'}"
                tap_t = tap_out.custom_kernel(
                    R.reshape(-1),
                    fxn=make_program_fxn(
                        tkname,
                        _df2_tap_mean_src(T, r_bf16=r_bf16, name=tkname),
                        (T * c.n_embd + 255) // 256,
                        256,
                        Estimates(ops=T * c.hc_dim, mem=T * c.hc_dim * (2 if r_bf16 else 4)),
                        arch,
                    ),
                )[0].reshape(T, c.n_embd)
                for s_idx in self._tap_slots_by_layer[l - 1]:
                    taps_captured[s_idx] = tap_t

            # --- 2. Mixer (GDN or QSA) ---
            lin_fn = q8_wmma_prefill if T > 16 else q8_gemv_t
            if c.is_qsa(l):
                q_ord = c.qsa_ordinal(l)
                if T <= 16:
                    q_full, k_in, v_in = q8_gemv_t_fused3(
                        self._w_raw(rank, f"{p}.attn_q.weight"),
                        self._w_raw(rank, f"{p}.attn_k.weight"),
                        self._w_raw(rank, f"{p}.attn_v.weight"),
                        xq_attn, q_heads_l * 2 * c.head_dim, kv_heads_l * c.head_dim, kv_heads_l * c.head_dim,
                        c.n_embd, T,
                    )
                else:
                    q_full = lin_fn(self._w_raw(rank, f"{p}.attn_q.weight"), xq_attn, q_heads_l * 2 * c.head_dim, c.n_embd, T)
                    k_in = lin_fn(self._w_raw(rank, f"{p}.attn_k.weight"), xq_attn, kv_heads_l * c.head_dim, c.n_embd, T)
                    v_in = lin_fn(self._w_raw(rank, f"{p}.attn_v.weight"), xq_attn, kv_heads_l * c.head_dim, c.n_embd, T)

                # BF16 QSA indexer projections
                w_idx_k = self._w_tensor(rank, f"{p}.indexer.k_proj.weight")
                w_idx_q = self._w_tensor(rank, f"{p}.indexer.q_proj.weight")
                if T <= 16:
                    idx_raw, q_idx_in = qsa_indexer_qk_proj_bf16(mixed_attn, w_idx_k, w_idx_q, T)
                else:
                    mixed_bf16 = mixed_attn.cast(dtypes.bfloat16)
                    idx_raw = (mixed_bf16 @ w_idx_k.T).cast(dtypes.float32).contiguous()
                    q_idx_in = (mixed_bf16 @ w_idx_q.T).cast(dtypes.float32).contiguous()

                kv_layer = self.kv_backing.kv_layer_tensor(rank, q_ord)
                if codec == "t3tcq":
                    q_rot, gate_t, kv_upd = qsa_prep_and_append_t3tcq(
                        q_full, k_in, v_in, kv_layer,
                        self._w_tensor(rank, f"{p}.attn_q_norm.weight"),
                        self._w_tensor(rank, f"{p}.attn_k_norm.weight"),
                        self._cos_tab_dev[rank], self._sin_tab_dev[rank],
                        s_page_table, seq_ids_dev, pos_dev,
                        n_head=q_heads_l, n_head_kv=kv_heads_l, max_pages=slot.max_pages, eps=c.rms_eps,
                    )
                else:
                    q_rot, gate_t, kv_upd = qsa_prep_and_append_k8v4(
                        q_full, k_in, v_in, kv_layer,
                        self._w_tensor(rank, f"{p}.attn_q_norm.weight"),
                        self._w_tensor(rank, f"{p}.attn_k_norm.weight"),
                        self._cos_tab_dev[rank], self._sin_tab_dev[rank],
                        s_page_table, seq_ids_dev, pos_dev,
                        n_head=q_heads_l, n_head_kv=kv_heads_l, max_pages=slot.max_pages, eps=c.rms_eps,
                    )
                new_kv_pools.append(kv_upd)

                if emit_snap and T > 1:
                    idx_p_new, idx_t_new, idx_d_new, idx_t_snap = qsa_indexer_append_bf16(
                        s_idx_pooled[q_ord],
                        s_idx_tail[q_ord],
                        s_idx_dead[q_ord],
                        idx_raw,
                        self._w_tensor(rank, f"{p}.indexer.k_norm.weight"),
                        self._cos_tab_dev[rank], self._sin_tab_dev[rank], pos_dev,
                        eps=c.rms_eps,
                        emit_snap=True,
                    )
                    snap_idx_tails.append(idx_t_snap)
                else:
                    idx_p_new, idx_t_new, idx_d_new = qsa_indexer_append_bf16(
                        s_idx_pooled[q_ord],
                        s_idx_tail[q_ord],
                        s_idx_dead[q_ord],
                        idx_raw,
                        self._w_tensor(rank, f"{p}.indexer.k_norm.weight"),
                        self._cos_tab_dev[rank], self._sin_tab_dev[rank], pos_dev,
                        eps=c.rms_eps,
                        emit_snap=False,
                    )
                    snap_idx_tails.append(None)
                new_idx_pooled.append(idx_p_new)
                new_idx_tails.append(idx_t_new)
                new_idx_deads.append(idx_d_new)

                q_idx_bf16 = qsa_indexer_q_prep_bf16(
                    q_idx_in,
                    self._w_tensor(rank, f"{p}.indexer.q_norm.weight"),
                    self._cos_tab_dev[rank], self._sin_tab_dev[rank], pos_dev,
                    eps=c.rms_eps,
                )
                sel_ids, _, sel_cnt = qsa_indexer_bf16_wmma_topk(
                    idx_p_new, q_idx_bf16, idx_d_new, pos_dev, total_blocks_dev,
                    max_blocks=min(slot.max_idx_blocks, idx_max_blocks),
                )
                if is_prefill:
                    attn_ctx = qsa_paged_prefill_wmma(
                        q_rot, gate_t, kv_upd, s_page_table, seq_ids_dev,
                        sel_ids, sel_cnt, codec=codec, n_head=q_heads_l, n_head_kv=kv_heads_l,
                        max_pages=slot.max_pages, max_sel=c.idx_top_k,
                    )
                else:
                    attn_ctx = qsa_paged_decode_splitk(
                        q_rot, gate_t, kv_upd, s_page_table, seq_ids_dev,
                        sel_ids, sel_cnt, codec=codec, n_head=q_heads_l, n_head_kv=kv_heads_l,
                        max_pages=slot.max_pages, max_sel=c.idx_top_k,
                    )
                ctx_q8 = quantize_f32_to_q8_1(attn_ctx.reshape(T, q_heads_l * c.head_dim), T, q_heads_l * c.head_dim)
                mixer_local = lin_fn(self._w_raw(rank, f"{p}.attn_output.weight"), ctx_q8, c.n_embd, q_heads_l * c.head_dim, T)
            else:
                g_ord = c.gdn_ordinal(l)
                if T <= 16:
                    qkv, z_raw, alpha_raw, beta_raw = q8_gemv_t_fused4(
                        self._w_raw(rank, f"{p}.attn_qkv.weight"),
                        self._w_raw(rank, f"{p}.attn_gate.weight"),
                        self._w_raw(rank, f"{p}.ssm_alpha.weight"),
                        self._w_raw(rank, f"{p}.ssm_beta.weight"),
                        xq_attn, c_local, v_local_dim, h_v_l, h_v_l, c.n_embd, T,
                    )
                else:
                    qkv = lin_fn(self._w_raw(rank, f"{p}.attn_qkv.weight"), xq_attn, c_local, c.n_embd, T)
                    z_raw = lin_fn(self._w_raw(rank, f"{p}.attn_gate.weight"), xq_attn, v_local_dim, c.n_embd, T)
                    alpha_raw = lin_fn(self._w_raw(rank, f"{p}.ssm_alpha.weight"), xq_attn, h_v_l, c.n_embd, T)
                    beta_raw = lin_fn(self._w_raw(rank, f"{p}.ssm_beta.weight"), xq_attn, h_v_l, c.n_embd, T)

                if is_prefill:
                    q_g, k_g, v_g, gate_g, beta_g, conv_new = gdn_pre_prefill(
                        qkv, s_gdn_convs[g_ord],
                        self._w_tensor(rank, f"{p}.ssm_conv1d.weight"),
                        alpha_raw, beta_raw,
                        self._w_tensor(rank, f"{p}.ssm_dt.bias"),
                        self._w_tensor(rank, f"{p}.ssm_a"),
                        h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps,
                    )
                    y_gdn, st_new = gdn_chunk64_wy_prefill(
                        s_gdn_states[g_ord], q_g, k_g, v_g, gate_g, beta_g,
                        z_raw.reshape(T, h_v_l, c.ssm_state_size),
                        self._w_tensor(rank, f"{p}.ssm_norm.weight"),
                        h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps, state_dtype=self.cfg.kv.gdn_state_dtype,
                    )
                    conv_new = s_gdn_convs[g_ord].assign(conv_new)
                    snap_conv_l, snap_st_l = None, None
                else:
                    q_g, k_g, v_g, gate_g, beta_g, conv_new, snap_conv_l = gdn_pre_decode(
                        qkv, s_gdn_convs[g_ord],
                        self._w_tensor(rank, f"{p}.ssm_conv1d.weight"),
                        alpha_raw, beta_raw,
                        self._w_tensor(rank, f"{p}.ssm_dt.bias"),
                        self._w_tensor(rank, f"{p}.ssm_a"),
                        h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps, emit_snap=emit_snap,
                    )
                    y_gdn, st_new, snap_st_l = gdn_step_snap(
                        s_gdn_states[g_ord], q_g, k_g, v_g, gate_g, beta_g,
                        z_raw.reshape(T, h_v_l, c.ssm_state_size),
                        self._w_tensor(rank, f"{p}.ssm_norm.weight"),
                        h_k=h_k_l, h_v=h_v_l, eps=c.rms_eps,
                        state_dtype=self.cfg.kv.gdn_state_dtype, emit_snap=emit_snap,
                    )
                new_gdn_states.append(st_new)
                new_gdn_convs.append(conv_new)
                snap_gdn_states.append(snap_st_l)
                snap_gdn_convs.append(snap_conv_l)

                y_q8 = quantize_f32_to_q8_1(y_gdn.reshape(T, v_local_dim), T, v_local_dim)
                mixer_local = lin_fn(self._w_raw(rank, f"{p}.ssm_out.weight"), y_q8, c.n_embd, v_local_dim, T)

            # --- 3. FFN HC Read (fusing Attention GTT AllReduce + HC Write!) ---
            attn_call_id = (2 * (l - layer_start) + 1) if is_grouped else (2 * l)
            if not is_prefill and T <= 16:
                R, mixed_ffn, inj_ffn, xq_ffn = hc_fused_decode(
                    R,
                    self._w_tensor(rank, f"{p}.hc_ffn_norm.weight"),
                    self._w_raw(rank, f"{p}.hc_ffn_down.weight"),
                    self._w_raw(rank, f"{p}.hc_ffn_up.weight"),
                    scratch_ar if use_ar else scratch_noar,
                    err_dev,
                    T,
                    w_inj=self._w_raw(rank, f"{p}.hc_ffn_inject.weight"),
                    bo_in=mixer_local,
                    inj_prev=inj_attn,
                    mbox_vas=mbox_dec if use_ar else None,
                    tag_buf=tag_buf if use_ar else None,
                    r_bf16=r_bf16,
                    emit_q8=True,
                    call_id=attn_call_id,
                    eps=c.rms_eps,
                )
            else:
                if use_ar:
                    if not is_prefill and T <= 32:
                        mixer_sum = gtt_allreduce_bf16(mixer_local, mbox_dec, tag_buf, T, c.n_embd, call_id=attn_call_id)
                    else:
                        pk = gtt_allreduce_q8_pack(mixer_local, mbox_pf, tag_buf, T, c.n_embd, call_id=attn_call_id)
                        mixer_sum = gtt_allreduce_q8_unpack_add(pk, mbox_pf, tag_buf, T, c.n_embd, call_id=attn_call_id)
                else:
                    mixer_sum = mixer_local
                R = hc_write_prefill(R, mixer_sum, inj_attn, T, r_bf16=r_bf16)
                mixed_ffn, inj_ffn, xq_ffn = hc_read_prefill(
                    R,
                    self._w_tensor(rank, f"{p}.hc_ffn_norm.weight"),
                    self._w_raw(rank, f"{p}.hc_ffn_down.weight"),
                    self._w_raw(rank, f"{p}.hc_ffn_up.weight"),
                    T,
                    w_inj=self._w_raw(rank, f"{p}.hc_ffn_inject.weight"),
                    r_bf16=r_bf16,
                    emit_q8=True,
                    eps=c.rms_eps,
                )

            # --- 4. MoE (EP=2 TQ2_T Routed Experts + TP=2 Shared Expert) ---
            route = router_topk_group(
                mixed_ffn,
                self._w_tensor(rank, f"{p}.ffn_gate_inp.weight"),
                T,
                e_start=spec.expert_lo,
                n_local_experts=spec.expert_hi - spec.expert_lo,
                w_sh_gate=self._w_tensor(rank, f"{p}.ffn_gate_inp_shexp.weight"),
                top_k=int(self.cfg.moe_top_k),
                k_train=int(c.n_expert_used),
                norm_calibration=str(self.cfg.moe_topk_norm_calibration),
            )
            sh_logit = route["sh_logit"]
            if T > 16:
                sh_g = q8_wmma_prefill(self._w_raw(rank, f"{p}.ffn_gate_shexp.weight"), xq_ffn, n_ff_sh_l, c.n_embd, T)
                sh_u = q8_wmma_prefill(self._w_raw(rank, f"{p}.ffn_up_shexp.weight"), xq_ffn, n_ff_sh_l, c.n_embd, T)
                sh_h = (sh_g.silu() * sh_u).contiguous()
                sh_hq = quantize_f32_to_q8_1(sh_h, T, n_ff_sh_l)
                shexp_local = q8_wmma_prefill(self._w_raw(rank, f"{p}.ffn_down_shexp.weight"), sh_hq, c.n_embd, n_ff_sh_l, T)
            else:
                shexp_local = shexp_decode(
                    xq_ffn,
                    self._w_raw(rank, f"{p}.ffn_gate_shexp.weight"),
                    self._w_raw(rank, f"{p}.ffn_up_shexp.weight"),
                    self._w_raw(rank, f"{p}.ffn_down_shexp.weight"),
                    T,
                    n_ff_local=n_ff_sh_l,
                    sh_logit=None,
                )

            gu_signs = self._had_signs_embd_dev[rank] if (self.hadamard is None or self.hadamard.uses_hadamard(l, ROLE_GATE)) else None
            d_signs = self._had_signs_ff_dev[rank] if (self.hadamard is None or self.hadamard.uses_hadamard(l, ROLE_DOWN)) else None
            w_exps = self._w_raw(rank, f"{p}.experts_tq2_t")
            if T > 16:
                moe_local = tq2_moe_prefill(
                    mixed_ffn, w_exps, route, T,
                    gu_signs=gu_signs, d_signs=d_signs,
                    shexp_out=shexp_local, sh_logit=sh_logit,
                )
            else:
                moe_local = tq2_moe_decode(
                    mixed_ffn, w_exps, route, T,
                    gu_signs=gu_signs, d_signs=d_signs,
                    shexp_out=shexp_local, sh_logit=sh_logit,
                )

            pending_bo = moe_local
            pending_inj = inj_ffn
            pending_call_id = (2 * (l - layer_start) + 2) if is_grouped else (2 * l + 1)

        if l_end < c.n_layers:
            return {
                "R": R,
                "pending_bo": pending_bo,
                "pending_inj": pending_inj,
                "pending_call_id": 0,
                "taps_captured": taps_captured,
                "gdn_states": new_gdn_states,
                "gdn_convs": new_gdn_convs,
                "snap_gdn_states": snap_gdn_states,
                "snap_gdn_convs": snap_gdn_convs,
                "ple_hist": new_ple_hist,
                "snap_ple_hist": snap_ple_hist,
                "idx_pooled": new_idx_pooled,
                "idx_tails": new_idx_tails,
                "idx_deads": new_idx_deads,
                "snap_idx_tails": snap_idx_tails,
                "kv_pools": new_kv_pools,
                "tag_next": tag_buf,
            }

        # --- 5. Final Output HC Collapse (fusing Layer 47 FFN GTT AllReduce + HC Write!) ---
        final_bo = pending_bo
        if use_ar and (is_prefill or T > 16) and final_bo is not None:
            if not is_prefill and T <= 32:
                final_bo = gtt_allreduce_bf16(final_bo, mbox_dec, tag_buf, T, c.n_embd, call_id=pending_call_id)
            else:
                pk_f = gtt_allreduce_q8_pack(final_bo, mbox_pf, tag_buf, T, c.n_embd, call_id=pending_call_id)
                final_bo = gtt_allreduce_q8_unpack_add(pk_f, mbox_pf, tag_buf, T, c.n_embd, call_id=pending_call_id)
        R_final, final_mixed, final_q8 = output_hc_collapse(
            R,
            self._w_tensor(rank, "output_hc_norm.weight"),
            self._w_raw(rank, "output_hc_down.weight"),
            self._w_raw(rank, "output_hc_up.weight"),
            T,
            scratch=(scratch_ar if (use_ar and not is_prefill and T <= 16) else scratch_noar),
            err_dev=err_dev,
            bo_in=final_bo,
            inj_prev=pending_inj,
            mbox_vas=mbox_dec if (use_ar and not is_prefill and T <= 16) else None,
            tag_buf=tag_buf if (use_ar and not is_prefill and T <= 16) else None,
            r_bf16=r_bf16,
            emit_q8=True,
            call_id=pending_call_id,
            eps=c.rms_eps,
            return_r=True,
        )

        # --- 6. Vocab-Sharded Streaming Q8_0 LM Head ---
        if is_prefill and T > 1:
            lm_q8 = final_q8[T - 1 : T].contiguous()
            T_lm = 1
        else:
            lm_q8 = final_q8
            T_lm = T
        if greedy_lm:
            lm_v, lm_i = lm_head_q8_argmax(
                self._w_raw(rank, "output.weight"),
                lm_q8,
                v_local,
                c.n_embd,
                T_lm,
                v0=spec.vocab_lo,
                mbox_vas=mbox_lm,
                tag_buf=tag_buf if use_ar else None,
                call_id=251,
            )
            lm_v = lm_v.reshape(T_lm, 1)
            lm_i = lm_i.reshape(T_lm, 1)
        else:
            lm_v, lm_i = lm_head_q8_topk(
                self._w_raw(rank, "output.weight"),
                lm_q8,
                v_local,
                c.n_embd,
                T_lm,
                v0=spec.vocab_lo,
                topk=64,
                mbox_vas=mbox_lm,
                tag_buf=tag_buf if use_ar else None,
                call_id=250,
            )

        tag_next = tag_buf
        ordered_taps: Optional[Tensor] = None
        if rank == 0 and taps_captured:
            tap_list = [taps_captured[i] for i in range(len(self._effective_tap_layers)) if i in taps_captured]
            if tap_list:
                ordered_taps = Tensor.stack(*tap_list, dim=1)  # [T, n_taps, n_embd]

        return {
            "lm_v": lm_v,
            "lm_i": lm_i,
            "last_hidden": final_mixed,
            "R_final": R_final if rank == 0 else None,
            "taps": ordered_taps,
            "taps_captured": taps_captured,
            "gdn_states": new_gdn_states,
            "gdn_convs": new_gdn_convs,
            "snap_gdn_states": snap_gdn_states,
            "snap_gdn_convs": snap_gdn_convs,
            "ple_hist": new_ple_hist,
            "snap_ple_hist": snap_ple_hist,
            "idx_pooled": new_idx_pooled,
            "idx_tails": new_idx_tails,
            "idx_deads": new_idx_deads,
            "snap_idx_tails": snap_idx_tails,
            "kv_pools": new_kv_pools,
            "tag_next": tag_next,
        }

    def _run_gfx1100_forward(
        self,
        slot: SequenceSlotState,
        tokens: List[int],
        start_pos: int,
        *,
        is_prefill: bool,
        emit_snap: bool,
        greedy_lm: bool,
        microbatch_idx: int = 0,
        multimodal_embeds: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Execute full 48-layer dual-GPU step with ONE joint Tensor.realize() across AMD:0 & AMD:1."""
        T = len(tokens)
        # 2-microbatch prefill overlap hook for T == 4096 (2 x 2048 alternating prefill_q8_0 / prefill_q8_1)
        if is_prefill and self.cfg.hw.prefill_microbatches == 2 and T == 4096:
            half = 2048
            mm0 = multimodal_embeds[:half] if multimodal_embeds is not None else None
            mm1 = multimodal_embeds[half:] if multimodal_embeds is not None else None
            _, _, _, taps0 = self._run_gfx1100_forward(
                slot, tokens[:half], start_pos,
                is_prefill=True, emit_snap=False, greedy_lm=greedy_lm,
                microbatch_idx=0, multimodal_embeds=mm0,
            )
            v1, i1, lh1, taps1 = self._run_gfx1100_forward(
                slot, tokens[half:], start_pos + half,
                is_prefill=True, emit_snap=False, greedy_lm=greedy_lm,
                microbatch_idx=1, multimodal_embeds=mm1,
            )
            taps = np.concatenate([taps0, taps1], axis=0) if (taps0 is not None and taps1 is not None) else taps1
            return v1, i1, lh1, taps

        # Snapshot PLE prev_tokens window for speculative rollback before advancing
        ple_prev_before = list(slot.ple_prev_tokens)
        n_prev = self.model_cfg.ple_ngram_size - 1
        if emit_snap:
            slot._snap_gfx_ple_prev = [
                (ple_prev_before + [int(t) for t in tokens[: i + 1]])[-n_prev:] for i in range(T)
            ]

        toks_np = np.asarray(tokens, dtype=np.int32)
        pos_np = np.arange(start_pos, start_pos + T, dtype=np.int32)
        seq_np = np.zeros((T,), dtype=np.int32)
        cur_blocks = (start_pos + T + IDX_BLOCK - 1) // IDX_BLOCK
        needed_blocks = max(8192, ((cur_blocks + 4095) // 4096) * 4096)
        idx_max_blocks = slot.max_idx_blocks
        total_blks_np = np.asarray([cur_blocks], dtype=np.int32)

        # For small decode T<=16, gather PLE IQ4_NL directly in-thread (~15 us) to avoid thread/queue wakeup overhead
        if self.ple_prefetcher is not None:
            if not is_prefill and T <= 16:
                ple_rows = ngram_hash_rows(tokens, pos=None, prev_tokens=ple_prev_before, consts=self.ple_prefetcher.table.consts)
                ple_raw_np = np.asarray(self.ple_prefetcher.table.gather_raw_iq4nl(ple_rows, n_threads=1, prefetch=False), dtype=np.uint8)
            else:
                ple_fut = self.ple_prefetcher.submit_tokens(
                    tokens, prev_tokens=ple_prev_before, dequant=False, prefetch_madv=True
                )
                ple_raw_np = np.asarray(ple_fut.result(), dtype=np.uint8)
        else:
            ple_raw_np = np.zeros((T, self.model_cfg.ple_n_heads, self.model_cfg.ple_row_bytes_iq4nl), dtype=np.uint8)

        # Layer-grouped prefill for T >= 512: executes 48 layers in 12 groups of 4 layers
        # (3 GDN + 1 QSA + 4 MoE per group), keeping peak activation VRAM ~0.7 GiB even at T=2048
        # while keeping compiled ELFs 100% hot in hcq_compile_cache and recycling GPU buffers via allocator.cache!
        if is_prefill and T >= 128:
            self._jit_hits += 1
            toks_devs = [Tensor(toks_np, dtype=dtypes.int32, device=d) for d in self.devices]
            pos_devs = [Tensor(pos_np, dtype=dtypes.int32, device=d) for d in self.devices]
            seq_devs = [Tensor(seq_np, dtype=dtypes.int32, device=d) for d in self.devices]
            ple_devs = [Tensor(ple_raw_np, dtype=dtypes.uint8, device=d) for d in self.devices]
            tb_devs = [Tensor(total_blks_np, dtype=dtypes.int32, device=d) for d in self.devices]
            mm_devs = [
                Tensor(multimodal_embeds.astype(np.float32), dtype=dtypes.float32, device=d)
                if multimodal_embeds is not None
                else None
                for d in self.devices
            ]
            init_real = toks_devs + pos_devs + seq_devs + ple_devs + tb_devs + [m for m in mm_devs if m is not None]
            Tensor.realize(*init_real)

            c_m = self.model_cfg
            group_size = 2
            carry: List[Optional[Dict[str, Any]]] = [None] * self.tp_size
            taps_host: Dict[int, np.ndarray] = {}
            need_taps_pf = bool(self._effective_tap_layers) and (self.drafter is not None) and (getattr(self.drafter, "name", "") not in ("none", "suffix")) and (not bool(getattr(self, "_capture_R_final", False)))
            cap_r_fin_pf = bool(getattr(self, "_capture_R_final", False))
            res_final: Optional[List[Dict[str, Any]]] = None

            try:
                from tinygrad.runtime.support import hcq2 as _hcq2
            except Exception:
                _hcq2 = None

            for l0 in range(0, c_m.n_layers, group_size):
                l1 = min(c_m.n_layers, l0 + group_size)
                grp_ranks: List[Dict[str, Any]] = []
                for r in range(self.tp_size):
                    grp_ranks.append(self._build_gfx1100_forward_rank(
                        r, slot, toks_devs[r], pos_devs[r], seq_devs[r], ple_devs[r], tb_devs[r], T,
                        is_prefill=True, emit_snap=False, greedy_lm=greedy_lm,
                        microbatch_idx=microbatch_idx, idx_max_blocks=idx_max_blocks,
                        multimodal_emb_dev=mm_devs[r],
                        layer_start=l0, layer_end=l1, carry_in=carry[r],
                    ))
                fl_g: List[Tensor] = []
                g_idx = [0] * self.tp_size
                q_idx = [0] * self.tp_size
                for l in range(l0, l1):
                    if l == c_m.ple_layer:
                        for r in range(self.tp_size):
                            fl_g.append(grp_ranks[r]["ple_hist"])
                    if c_m.is_qsa(l):
                        for r in range(self.tp_size):
                            qi = q_idx[r]
                            q_idx[r] += 1
                            fl_g.extend([
                                grp_ranks[r]["idx_pooled"][qi],
                                grp_ranks[r]["idx_tails"][qi],
                                grp_ranks[r]["idx_deads"][qi],
                                grp_ranks[r]["kv_pools"][qi],
                            ])
                    else:
                        for r in range(self.tp_size):
                            gi = g_idx[r]
                            g_idx[r] += 1
                            fl_g.append(grp_ranks[r]["gdn_states"][gi])
                            fl_g.append(grp_ranks[r]["gdn_convs"][gi])
                if l1 < c_m.n_layers:
                    for r in range(self.tp_size):
                        fl_g.append(grp_ranks[r]["R"])
                        if grp_ranks[r]["pending_bo"] is not None:
                            fl_g.append(grp_ranks[r]["pending_bo"])
                        if grp_ranks[r]["pending_inj"] is not None:
                            fl_g.append(grp_ranks[r]["pending_inj"])
                        fl_g.append(grp_ranks[r]["tag_next"])
                    if need_taps_pf and grp_ranks[0]["taps_captured"]:
                        for tv_t in grp_ranks[0]["taps_captured"].values():
                            fl_g.append(tv_t)
                    Tensor.realize(*fl_g)
                    if need_taps_pf and grp_ranks[0]["taps_captured"]:
                        for s_i, tv_t in grp_ranks[0]["taps_captured"].items():
                            taps_host[s_i] = tv_t.numpy()
                    carry = [
                        {
                            "R": grp_ranks[r]["R"],
                            "pending_bo": grp_ranks[r]["pending_bo"],
                            "pending_inj": grp_ranks[r]["pending_inj"],
                            "pending_call_id": grp_ranks[r]["pending_call_id"],
                        }
                        for r in range(self.tp_size)
                    ]
                    del grp_ranks, fl_g
                else:
                    for r in range(self.tp_size):
                        fl_g.extend([
                            grp_ranks[r]["lm_v"],
                            grp_ranks[r]["lm_i"],
                            grp_ranks[r]["last_hidden"],
                            grp_ranks[r]["tag_next"],
                        ])
                        if cap_r_fin_pf and grp_ranks[r]["R_final"] is not None:
                            fl_g.append(grp_ranks[r]["R_final"])
                    if need_taps_pf and grp_ranks[0]["taps_captured"]:
                        for tv_t in grp_ranks[0]["taps_captured"].values():
                            fl_g.append(tv_t)
                    Tensor.realize(*fl_g)
                    if need_taps_pf and grp_ranks[0]["taps_captured"]:
                        for s_i, tv_t in grp_ranks[0]["taps_captured"].items():
                            taps_host[s_i] = tv_t.numpy()
                    res_final = grp_ranks
                    del fl_g

            err_mask = self.gtt_cluster.read_watchdog_error()
            if err_mask != 0:
                self._watchdog_errors += 1
                rec = self.gtt_cluster.recover_after_error()
                raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} after grouped prefill (T={T}, recovered={rec})")
            slot.ple_prev_tokens = (ple_prev_before + [int(t) for t in tokens])[-n_prev:]
            slot._last_snap_jit_key = None
            assert res_final is not None
            v0_np = res_final[0]["lm_v"].numpy()
            i0_np = res_final[0]["lm_i"].numpy()
            if self.tp_size == 2:
                v1_np = res_final[1]["lm_v"].numpy()
                i1_np = res_final[1]["lm_i"].numpy()
                top_v, top_i = merge_topk_two_ranks(v0_np, i0_np, v1_np, i1_np, k=(1 if greedy_lm else 64))
            else:
                top_v, top_i = v0_np, i0_np
            last_hidden = res_final[0]["last_hidden"].numpy()
            taps = None
            if need_taps_pf and taps_host:
                t_list = [taps_host[i] for i in range(len(self._effective_tap_layers)) if i in taps_host]
                if t_list:
                    taps = np.stack(t_list, axis=1)
            r_fin = res_final[0]["R_final"]
            self._last_R_final_bf16 = r_fin.numpy() if (r_fin is not None and cap_r_fin_pf) else None
            self._last_gpu_taps = None
            del res_final, carry, r_fin, toks_devs, pos_devs, seq_devs, ple_devs, tb_devs, mm_devs
            return top_v, top_i, last_hidden, taps

        # Decide @TinyJit bucket vs eager
        buckets = self.cfg.prefill_buckets if is_prefill else self.cfg.decode_buckets
        use_jit_here = self.use_jit and (T in buckets) and (multimodal_embeds is None) and (not is_prefill or T >= 256)
        if use_jit_here:
            self._jit_hits += 1
        else:
            self._eager_fallbacks += 1

        use_pinned_decode_io = use_jit_here and (not is_prefill)
        cap_r_fin = bool(getattr(self, "_capture_R_final", False))
        need_taps_hp = bool(self._effective_tap_layers) and (self.drafter is not None) and (getattr(self.drafter, "name", "") not in ("none", "suffix")) and (not cap_r_fin)

        def _pack_slot_args(sl: SequenceSlotState) -> List[Tensor]:
            args_out: List[Tensor] = []
            for r_i in range(self.tp_size):
                items = (
                    [sl.ple_hist[r_i], sl.page_table_dev[r_i]]
                    + list(sl.idx_pooled_bf16[r_i])
                    + list(sl.idx_tail[r_i])
                    + list(sl.idx_dead[r_i])
                    + list(sl.gdn_states[r_i])
                    + list(sl.gdn_conv_states[r_i])
                )
                for t_it in items:
                    t_it.uop.base.buffer.ensure_allocated()
                args_out.extend(items)
            return args_out

        def _unpack_slot_args(s_args: Tuple[Tensor, ...]) -> List[Dict[str, Any]]:
            nq = self.model_cfg.n_qsa_layers
            ng = self.model_cfg.n_gdn_layers
            per_r = 2 + 3 * nq + 2 * ng
            out_bufs: List[Dict[str, Any]] = []
            for r_i in range(self.tp_size):
                off = r_i * per_r
                ple_h = s_args[off]
                pt_d = s_args[off + 1]
                cur = off + 2
                idx_p = list(s_args[cur : cur + nq]); cur += nq
                idx_t = list(s_args[cur : cur + nq]); cur += nq
                idx_d = list(s_args[cur : cur + nq]); cur += nq
                gdn_s = list(s_args[cur : cur + ng]); cur += ng
                gdn_c = list(s_args[cur : cur + ng])
                out_bufs.append({
                    "ple_hist": ple_h, "page_table_dev": pt_d,
                    "idx_pooled": idx_p, "idx_tail": idx_t, "idx_dead": idx_d,
                    "gdn_states": gdn_s, "gdn_conv_states": gdn_c,
                })
            return out_bufs

        def _graph_body(
            t0: Tensor, p0: Tensor, s0: Tensor, pl0: Tensor, tb0: Tensor,
            t1: Optional[Tensor], p1: Optional[Tensor], s1: Optional[Tensor], pl1: Optional[Tensor], tb1: Optional[Tensor],
            mm_devs_in: List[Optional[Tensor]],
            slot_bufs_per_rank: Optional[List[Dict[str, Any]]] = None,
        ) -> Tuple[List[Dict[str, Any]], List[Tensor]]:
            res_ranks: List[Dict[str, Any]] = []
            for r in range(self.tp_size):
                td = t0 if r == 0 else t1
                pd = p0 if r == 0 else p1
                sd = s0 if r == 0 else s1
                pld = pl0 if r == 0 else pl1
                tbd = tb0 if r == 0 else tb1
                assert td is not None and pd is not None and sd is not None and pld is not None and tbd is not None
                out_r = self._build_gfx1100_forward_rank(
                    r, slot, td, pd, sd, pld, tbd, T,
                    is_prefill=is_prefill, emit_snap=emit_snap, greedy_lm=greedy_lm,
                    microbatch_idx=microbatch_idx,
                    idx_max_blocks=idx_max_blocks,
                    multimodal_emb_dev=mm_devs_in[r],
                    slot_bufs=(slot_bufs_per_rank[r] if slot_bufs_per_rank is not None else None),
                )
                res_ranks.append(out_r)

            # Interleave to_realize LAYER-BY-LAYER across ranks 0 & 1 so TinyGrad schedules
            # AMD:0 and AMD:1 in tight lockstep during eager/JIT-capture (prevents GTT watchdog!).
            to_realize: List[Tensor] = []
            c_m = self.model_cfg
            for l in range(c_m.n_layers):
                if l == c_m.ple_layer:
                    for r in range(self.tp_size):
                        to_realize.append(res_ranks[r]["ple_hist"])
                        if res_ranks[r]["snap_ple_hist"] is not None:
                            to_realize.append(res_ranks[r]["snap_ple_hist"])
                if c_m.is_qsa(l):
                    qo = c_m.qsa_ordinal(l)
                    for r in range(self.tp_size):
                        to_realize.extend([
                            res_ranks[r]["idx_pooled"][qo],
                            res_ranks[r]["idx_tails"][qo],
                            res_ranks[r]["idx_deads"][qo],
                            res_ranks[r]["kv_pools"][qo],
                        ])
                        if res_ranks[r]["snap_idx_tails"][qo] is not None:
                            to_realize.append(res_ranks[r]["snap_idx_tails"][qo])
                else:
                    go = c_m.gdn_ordinal(l)
                    for r in range(self.tp_size):
                        to_realize.append(res_ranks[r]["gdn_states"][go])
                        to_realize.append(res_ranks[r]["gdn_convs"][go])
                        if res_ranks[r]["snap_gdn_states"][go] is not None:
                            to_realize.append(res_ranks[r]["snap_gdn_states"][go])
                        if res_ranks[r]["snap_gdn_convs"][go] is not None:
                            to_realize.append(res_ranks[r]["snap_gdn_convs"][go])
            for r in range(self.tp_size):
                to_realize.extend([
                    res_ranks[r]["lm_v"],
                    res_ranks[r]["lm_i"],
                    res_ranks[r]["last_hidden"],
                    res_ranks[r]["tag_next"],
                ])
                if res_ranks[r]["taps"] is not None:
                    to_realize.append(res_ranks[r]["taps"])
                if res_ranks[r]["R_final"] is not None:
                    to_realize.append(res_ranks[r]["R_final"])
            return res_ranks, to_realize

        # CRITICAL HCQ2 rule: realize BOTH ranks together in a SINGLE Tensor.realize(...)!
        flat = None
        io_entry: Optional[Dict[str, Any]] = None
        jit_key: Optional[Any] = None
        if use_pinned_decode_io:
            jit_cache = self._jit_decode_runners
            # Zero-arg fast path for slot 0 (~0.05ms dispatch vs ~25ms for 220 dynamic args);
            # slot-independent dynamic-arg JIT shared by all concurrent slots > 0!
            use_zero_arg = (slot.slot_idx == 0)
            slot_mode = 0 if use_zero_arg else 1
            jit_key = (T, int(emit_snap), int(greedy_lm), microbatch_idx & 1, idx_max_blocks, int(need_taps_hp), int(cap_r_fin), slot_mode)
            if jit_key not in jit_cache:
                # Synchronize BOTH GPUs before evicting any JIT buffers or calling free_cache()
                for d in self.devices:
                    Device[d].synchronize()
                stale_dk = [
                    k for k in list(jit_cache.keys())
                    if k[0] == T and k[1] == int(emit_snap) and k[2] == int(greedy_lm)
                    and k[3] == (microbatch_idx & 1) and k[7] == slot_mode and k != jit_key
                ]
                for sk in stale_dk:
                    jit_cache.pop(sk, None)
                    self._jit_rollback_runners.pop(sk, None)
                    old_rb_io = self._jit_rollback_io.pop(sk, None)
                    if old_rb_io is not None:
                        for arr in old_rb_io.get("_all", ()):
                            try:
                                arr.deallocate()
                            except Exception:
                                pass
                    old_io = self._jit_decode_io.pop(sk, None)
                    if old_io is not None:
                        for arr in old_io.get("_all", ()):
                            try:
                                arr.deallocate()
                            except Exception:
                                pass
                if stale_dk:
                    self._clear_hcq2_eager_caches()
                gc.collect()
                for d in self.devices:
                    alloc = getattr(Device[d], "allocator", None)
                    if alloc is not None and hasattr(alloc, "free_cache"):
                        alloc.free_cache()
                k_lm = 1 if greedy_lm else 64
                hp_all: List[_HostPinnedArray] = []
                def _mk(dev: str, shape: Tuple[int, ...], tdt: Any, ndt: Any) -> _HostPinnedArray:
                    arr = _HostPinnedArray(dev, shape, tdt, ndt)
                    hp_all.append(arr)
                    return arr
                hp_toks = [_mk(d, (T,), dtypes.int32, np.int32) for d in self.devices]
                hp_pos = [_mk(d, (T,), dtypes.int32, np.int32) for d in self.devices]
                hp_seq = [_mk(d, (T,), dtypes.int32, np.int32) for d in self.devices]
                for s_hp in hp_seq:
                    s_hp.view.fill(0)
                hp_ple = [_mk(d, (T, self.model_cfg.ple_n_heads, self.model_cfg.ple_row_bytes_iq4nl), dtypes.uint8, np.uint8) for d in self.devices]
                hp_tb = [_mk(d, (1,), dtypes.int32, np.int32) for d in self.devices]
                hp_lm_v = [_mk(d, (T, k_lm), dtypes.float32, np.float32) for d in self.devices]
                hp_lm_i = [_mk(d, (T, k_lm), dtypes.int32, np.int32) for d in self.devices]
                hp_lh = _mk(self.devices[0], (T, self.model_cfg.n_embd), dtypes.float32, np.float32)
                hp_taps = _mk(self.devices[0], (T, len(self._effective_tap_layers), self.model_cfg.n_embd), dtypes.float32, np.float32) if need_taps_hp else None
                hp_rfin = _mk(self.devices[0], (T, self.model_cfg.hc, self.model_cfg.n_embd), dtypes.uint16, np.uint16) if cap_r_fin else None
                io_entry = {
                    "toks": hp_toks, "pos": hp_pos, "seq": hp_seq, "ple": hp_ple, "tb": hp_tb,
                    "lm_v": hp_lm_v, "lm_i": hp_lm_i, "lh": hp_lh, "taps": hp_taps, "rfin": hp_rfin,
                    "_all": hp_all,
                }
                self._jit_decode_io[jit_key] = io_entry
                mm_none: List[Optional[Tensor]] = [None] * self.tp_size

                if use_zero_arg:
                    @TinyJit
                    def _jitted_hp0():
                        rr, fl = _graph_body(
                            hp_toks[0].tensor, hp_pos[0].tensor, hp_seq[0].tensor, hp_ple[0].tensor, hp_tb[0].tensor,
                            hp_toks[1].tensor if self.tp_size == 2 else None,
                            hp_pos[1].tensor if self.tp_size == 2 else None,
                            hp_seq[1].tensor if self.tp_size == 2 else None,
                            hp_ple[1].tensor if self.tp_size == 2 else None,
                            hp_tb[1].tensor if self.tp_size == 2 else None,
                            mm_none,
                        )
                        for r_i in range(self.tp_size):
                            fl.append(hp_lm_v[r_i].tensor.assign(rr[r_i]["lm_v"].reshape(hp_lm_v[r_i].shape)))
                            fl.append(hp_lm_i[r_i].tensor.assign(rr[r_i]["lm_i"].reshape(hp_lm_i[r_i].shape)))
                        fl.append(hp_lh.tensor.assign(rr[0]["last_hidden"].reshape(hp_lh.shape)))
                        if hp_taps is not None and rr[0]["taps"] is not None:
                            fl.append(hp_taps.tensor.assign(rr[0]["taps"].reshape(hp_taps.shape)))
                        if hp_rfin is not None and rr[0]["R_final"] is not None:
                            fl.append(hp_rfin.tensor.assign(rr[0]["R_final"].reshape(hp_rfin.shape)))
                        Tensor.realize(*fl)
                        return rr
                    jit_cache[jit_key] = _jitted_hp0
                else:
                    @TinyJit
                    def _jitted_hp(*s_args: Tensor):
                        s_bufs = _unpack_slot_args(s_args)
                        rr, fl = _graph_body(
                            hp_toks[0].tensor, hp_pos[0].tensor, hp_seq[0].tensor, hp_ple[0].tensor, hp_tb[0].tensor,
                            hp_toks[1].tensor if self.tp_size == 2 else None,
                            hp_pos[1].tensor if self.tp_size == 2 else None,
                            hp_seq[1].tensor if self.tp_size == 2 else None,
                            hp_ple[1].tensor if self.tp_size == 2 else None,
                            hp_tb[1].tensor if self.tp_size == 2 else None,
                            mm_none,
                            slot_bufs_per_rank=s_bufs,
                        )
                        for r_i in range(self.tp_size):
                            fl.append(hp_lm_v[r_i].tensor.assign(rr[r_i]["lm_v"].reshape(hp_lm_v[r_i].shape)))
                            fl.append(hp_lm_i[r_i].tensor.assign(rr[r_i]["lm_i"].reshape(hp_lm_i[r_i].shape)))
                        fl.append(hp_lh.tensor.assign(rr[0]["last_hidden"].reshape(hp_lh.shape)))
                        if hp_taps is not None and rr[0]["taps"] is not None:
                            fl.append(hp_taps.tensor.assign(rr[0]["taps"].reshape(hp_taps.shape)))
                        if hp_rfin is not None and rr[0]["R_final"] is not None:
                            fl.append(hp_rfin.tensor.assign(rr[0]["R_final"].reshape(hp_rfin.shape)))
                        Tensor.realize(*fl)
                        return rr
                    jit_cache[jit_key] = _jitted_hp
            else:
                io_entry = self._jit_decode_io[jit_key]

            # Zero-copy CPU -> host-pinned RAM write (~0.01 ms vs 11.6 ms Tensor.realize!)
            for r_i in range(self.tp_size):
                io_entry["toks"][r_i].write(toks_np)
                io_entry["pos"][r_i].write(pos_np)
                io_entry["ple"][r_i].write(ple_raw_np)
                io_entry["tb"][r_i].write(total_blks_np)
            if use_zero_arg:
                res_ranks = jit_cache[jit_key]()
            else:
                slot_args = _pack_slot_args(slot)
                res_ranks = jit_cache[jit_key](*slot_args)
            for d in self.devices:
                Device[d].synchronize()
        else:
            toks_devs = [Tensor(toks_np, dtype=dtypes.int32, device=d) for d in self.devices]
            pos_devs = [Tensor(pos_np, dtype=dtypes.int32, device=d) for d in self.devices]
            seq_devs = [Tensor(seq_np, dtype=dtypes.int32, device=d) for d in self.devices]
            ple_devs = [Tensor(ple_raw_np, dtype=dtypes.uint8, device=d) for d in self.devices]
            tb_devs = [Tensor(total_blks_np, dtype=dtypes.int32, device=d) for d in self.devices]
            Tensor.realize(*(toks_devs + pos_devs + seq_devs + ple_devs + tb_devs))
            mm_devs = [
                Tensor(multimodal_embeds.astype(np.float32), dtype=dtypes.float32, device=d)
                if multimodal_embeds is not None
                else None
                for d in self.devices
            ]
            if use_jit_here:
                jit_cache = self._jit_prefill_runners
                jit_key = (T, int(emit_snap), int(greedy_lm), slot.slot_idx, microbatch_idx & 1, idx_max_blocks)
                if jit_key not in jit_cache:
                    if len(jit_cache) >= 1:
                        jit_cache.clear()
                        self._clear_hcq2_eager_caches()
                    @TinyJit
                    def _jitted(a0, b0, c0, d0, e0, a1, b1, c1, d1, e1):
                        rr, fl = _graph_body(a0, b0, c0, d0, e0, a1, b1, c1, d1, e1, mm_devs)
                        Tensor.realize(*fl)
                        return rr
                    jit_cache[jit_key] = _jitted
                res_ranks = jit_cache[jit_key](
                    toks_devs[0], pos_devs[0], seq_devs[0], ple_devs[0], tb_devs[0],
                    toks_devs[1] if self.tp_size == 2 else toks_devs[0],
                    pos_devs[1] if self.tp_size == 2 else pos_devs[0],
                    seq_devs[1] if self.tp_size == 2 else seq_devs[0],
                    ple_devs[1] if self.tp_size == 2 else ple_devs[0],
                    tb_devs[1] if self.tp_size == 2 else tb_devs[0],
                )
            else:
                res_ranks, flat = _graph_body(
                    toks_devs[0], pos_devs[0], seq_devs[0], ple_devs[0], tb_devs[0],
                    toks_devs[1] if self.tp_size == 2 else None,
                    pos_devs[1] if self.tp_size == 2 else None,
                    seq_devs[1] if self.tp_size == 2 else None,
                    ple_devs[1] if self.tp_size == 2 else None,
                    tb_devs[1] if self.tp_size == 2 else None,
                    mm_devs,
                )
                Tensor.realize(*flat)

        # Verify zero GTT watchdog errors
        err_mask = self.gtt_cluster.read_watchdog_error()
        if err_mask != 0:
            self._watchdog_errors += 1
            rec = self.gtt_cluster.recover_after_error()
            raise RuntimeError(f"GTT watchdog error bitmask={err_mask:#x} after step (T={T}, prefill={is_prefill}, recovered={rec})")

        # Advance PLE n-gram token history window (critical across prefill->decode & microbatches!)
        slot.ple_prev_tokens = (ple_prev_before + [int(t) for t in tokens])[-n_prev:]

        # Persist speculative snapshots (state buffers themselves are updated in-place for @TinyJit safety)
        slot._last_snap_jit_key = (jit_key if (use_jit_here and emit_snap) else None)
        for r in range(self.tp_size):
            rr = res_ranks[r]
            slot.gdn_snap_states[r] = rr["snap_gdn_states"]
            slot.gdn_snap_convs[r] = rr["snap_gdn_convs"]
            slot.ple_snap_hist[r] = rr["snap_ple_hist"]
            slot.idx_snap_tail[r] = rr["snap_idx_tails"]

        # Merge vocab-sharded top-K / argmax across ranks
        if io_entry is not None:
            v0_np = io_entry["lm_v"][0].read_copy()
            i0_np = io_entry["lm_i"][0].read_copy()
            if self.tp_size == 2:
                v1_np = io_entry["lm_v"][1].read_copy()
                i1_np = io_entry["lm_i"][1].read_copy()
                top_v, top_i = merge_topk_two_ranks(v0_np, i0_np, v1_np, i1_np, k=(1 if greedy_lm else 64))
            else:
                top_v, top_i = v0_np, i0_np
            last_hidden = io_entry["lh"].read_copy()
            taps = io_entry["taps"].read_copy() if io_entry["taps"] is not None else None
            self._last_gpu_taps = res_ranks[0]["taps"]
            self._last_R_final_bf16 = io_entry["rfin"].read_copy() if io_entry["rfin"] is not None else None
        else:
            v0_np = res_ranks[0]["lm_v"].numpy()
            i0_np = res_ranks[0]["lm_i"].numpy()
            if self.tp_size == 2:
                v1_np = res_ranks[1]["lm_v"].numpy()
                i1_np = res_ranks[1]["lm_i"].numpy()
                top_v, top_i = merge_topk_two_ranks(v0_np, i0_np, v1_np, i1_np, k=(1 if greedy_lm else 64))
            else:
                top_v, top_i = v0_np, i0_np
            last_hidden = res_ranks[0]["last_hidden"].numpy()
            taps = res_ranks[0]["taps"].numpy() if res_ranks[0]["taps"] is not None else None
            self._last_gpu_taps = res_ranks[0]["taps"] if use_jit_here else None
            r_fin = res_ranks[0]["R_final"]
            self._last_R_final_bf16 = r_fin.numpy() if (r_fin is not None and cap_r_fin) else None
            if not use_jit_here:
                del res_ranks, flat, rr, r_fin
                self._clear_hcq2_eager_caches()
        return top_v, top_i, last_hidden, taps

    def _clear_hcq2_eager_caches(self) -> None:
        """Evict TinyGrad HCQ2 eager compile/link buffer caches so one-off prefill T never pins VRAM."""
        try:
            from tinygrad.runtime.support import hcq2
            hcq2.hcq_compile_cache.clear()
            hcq2.link_linear_cache.clear()
        except Exception:
            pass
        gc.collect()
        for d in self.devices:
            try:
                Device[d].synchronize()
                Device[d].allocator.free_cache()
            except Exception:
                pass

    def _rollback_gfx1100_slot(self, slot: SequenceSlotState, accept_idx: int, fwd_pos: int = -1) -> None:
        """Instant GPU-side speculative rollback of GDN, conv1d, PLE, and QSA indexer tail states to `accept_idx`."""
        spare_blk = ((fwd_pos + int(accept_idx) + 1) // self.model_cfg.idx_block) if fwd_pos >= 0 else -1
        acc_np = np.array([int(accept_idx)], dtype=np.int32)
        prm_np = np.array([int(accept_idx), int(spare_blk)], dtype=np.int32)

        def _pack_rb_args(sl: SequenceSlotState) -> List[Tensor]:
            args_out: List[Tensor] = []
            for r_i in range(self.tp_size):
                items = (
                    [sl.ple_hist[r_i]]
                    + list(sl.idx_pooled_bf16[r_i])
                    + list(sl.idx_tail[r_i])
                    + list(sl.idx_dead[r_i])
                    + list(sl.gdn_states[r_i])
                    + list(sl.gdn_conv_states[r_i])
                )
                for t_it in items:
                    t_it.uop.base.buffer.ensure_allocated()
                args_out.extend(items)
            return args_out

        def _unpack_rb_args(s_args: Tuple[Tensor, ...]) -> List[Dict[str, Any]]:
            nq = slot.n_qsa
            ng = slot.n_gdn
            per_r = 1 + 3 * nq + 2 * ng
            out_bufs: List[Dict[str, Any]] = []
            for r_i in range(self.tp_size):
                off = r_i * per_r
                ple_h = s_args[off]
                cur = off + 1
                idx_p = list(s_args[cur : cur + nq]); cur += nq
                idx_t = list(s_args[cur : cur + nq]); cur += nq
                idx_d = list(s_args[cur : cur + nq]); cur += nq
                gdn_s = list(s_args[cur : cur + ng]); cur += ng
                gdn_c = list(s_args[cur : cur + ng])
                out_bufs.append({
                    "ple_hist": ple_h, "idx_pooled": idx_p, "idx_tail": idx_t, "idx_dead": idx_d,
                    "gdn_states": gdn_s, "gdn_conv_states": gdn_c,
                })
            return out_bufs

        def _rb_body_tensors(accs: List[Tensor], prms: List[Tensor], rb_bufs: Optional[List[Dict[str, Any]]] = None) -> Tensor:
            to_realize: List[Tensor] = []
            for r in range(self.tp_size):
                acc_t = accs[r]
                idx_params_t = prms[r]
                g_st = rb_bufs[r]["gdn_states"] if rb_bufs is not None else slot.gdn_states[r]
                g_cv = rb_bufs[r]["gdn_conv_states"] if rb_bufs is not None else slot.gdn_conv_states[r]
                p_hi = rb_bufs[r]["ple_hist"] if rb_bufs is not None else slot.ple_hist[r]
                i_po = rb_bufs[r]["idx_pooled"] if rb_bufs is not None else slot.idx_pooled_bf16[r]
                i_ta = rb_bufs[r]["idx_tail"] if rb_bufs is not None else slot.idx_tail[r]
                i_de = rb_bufs[r]["idx_dead"] if rb_bufs is not None else slot.idx_dead[r]
                for g in range(slot.n_gdn):
                    if slot.gdn_snap_states[r][g] is not None:
                        to_realize.append(gdn_rollback(
                            g_st[g],
                            slot.gdn_snap_states[r][g],
                            acc_t,
                            h_v=slot.h_v_local,
                            state_dtype=self.cfg.kv.gdn_state_dtype,
                        ))
                    if slot.gdn_snap_convs[r][g] is not None:
                        to_realize.append(gdn_conv_rollback(
                            g_cv[g],
                            slot.gdn_snap_convs[r][g],
                            acc_t,
                            h_k=slot.h_k_local,
                            h_v=slot.h_v_local,
                        ))
                if slot.ple_snap_hist[r] is not None:
                    to_realize.append(ple_conv_snap_rollback(p_hi, slot.ple_snap_hist[r], acc_t))
                for q in range(slot.n_qsa):
                    if slot.idx_snap_tail[r][q] is not None:
                        p_new, t_new = qsa_indexer_tail_rollback(
                            i_po[q],
                            i_ta[q],
                            i_de[q],
                            slot.idx_snap_tail[r][q],
                            idx_params_t,
                        )
                        to_realize.extend([p_new, t_new])
            if to_realize:
                Tensor.realize(*to_realize)
            return to_realize[0] if to_realize else accs[0]

        if self.use_jit and slot._last_snap_jit_key is not None:
            use_zero_arg_rb = (slot.slot_idx == 0)
            rb_key = slot._last_snap_jit_key
            if rb_key not in self._jit_rollback_runners:
                hp_acc = [_HostPinnedArray(d, (1,), dtypes.int32, np.int32) for d in self.devices]
                hp_prm = [_HostPinnedArray(d, (2,), dtypes.int32, np.int32) for d in self.devices]
                self._jit_rollback_io[rb_key] = {"acc": hp_acc, "prm": hp_prm, "_all": hp_acc + hp_prm}
                if use_zero_arg_rb:
                    @TinyJit
                    def _rb_jit0():
                        return _rb_body_tensors([a.tensor for a in hp_acc], [p.tensor for p in hp_prm])
                    self._jit_rollback_runners[rb_key] = _rb_jit0
                else:
                    @TinyJit
                    def _rb_jit(*s_args: Tensor):
                        return _rb_body_tensors([a.tensor for a in hp_acc], [p.tensor for p in hp_prm], _unpack_rb_args(s_args))
                    self._jit_rollback_runners[rb_key] = _rb_jit
            rb_io = self._jit_rollback_io[rb_key]
            for r in range(self.tp_size):
                rb_io["acc"][r].write(acc_np)
                rb_io["prm"][r].write(prm_np)
            if use_zero_arg_rb:
                self._jit_rollback_runners[rb_key]()
            else:
                self._jit_rollback_runners[rb_key](*_pack_rb_args(slot))
        else:
            acc_devs = [Tensor(acc_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            prm_devs = [Tensor(prm_np, dtype=dtypes.int32, device=dev) for dev in self.devices]
            Tensor.realize(*(acc_devs + prm_devs))
            _rb_body_tensors(acc_devs, prm_devs)

        if 0 <= accept_idx < len(slot._snap_gfx_ple_prev):
            slot.ple_prev_tokens = list(slot._snap_gfx_ple_prev[accept_idx])
        self._decode_rollbacks += 1

    # ------------------------------------------------------------------
    # Generic TP=2 / EP=2 Forward Pass (Scaled Reference Parity & CPU Mock)
    # ------------------------------------------------------------------
    def _ple_lookup_generic(self, tokens: Sequence[int], prev_tokens: Sequence[int]) -> np.ndarray:
        rows = ngram_hash_rows(tokens, pos=None, prev_tokens=prev_tokens, consts=self.ple_consts)
        if self.ple_ref_table is not None:
            return self.ple_ref_table[rows].reshape(len(tokens), self.model_cfg.n_embd).astype(np.float32)
        return np.zeros((len(tokens), self.model_cfg.n_embd), dtype=np.float32)

    def _forward_tp2_generic(
        self,
        slot: SequenceSlotState,
        tokens: Sequence[int],
        start_pos: int,
        *,
        is_prefill: bool,
        emit_snap: bool,
        multimodal_embeds: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Authentic TP=2 / EP=2 forward pass matching ReferenceFlashNextModel & Strata contracts.

        Returns:
            logits: [T, n_vocab] float32
            last_hidden: [T, n_embd] float32 (output_hc collapsed hidden state)
            tap_hiddens: [T, len(tap_layers), n_embd] float32 (Strata exact mean_c(R'_l))
        """
        assert self.generic_shards is not None
        c = self.model_cfg
        toks = [int(t) for t in tokens]
        T = len(toks)
        slot.ensure_generic_capacity(start_pos + T + 4)

        # 0. Vocab-sharded embedding lookup + AllReduce across ranks
        emb_parts: List[np.ndarray] = []
        for sh in self.generic_shards:
            lo, hi = sh.spec.vocab_lo, sh.spec.vocab_hi
            part = np.zeros((T, c.n_embd), dtype=np.float32)
            for i, tid in enumerate(toks):
                if lo <= tid < hi:
                    part[i] = sh.token_embd[tid - lo]
            emb_parts.append(part)
        emb = sum(emb_parts)
        if multimodal_embeds is not None:
            mm = np.asarray(multimodal_embeds, dtype=np.float32)
            if mm.shape == emb.shape:
                emb = emb + mm
        R = hc_init(emb, hc=c.hc)  # [T, hc, n_embd]

        # PLE embedding lookup using exact slot.ple_prev_tokens window
        ple_embs = self._ple_lookup_generic(toks, slot.ple_prev_tokens)

        # Prepare speculative snapshots (0..T-2) when emit_snap=True and T > 1
        save_snaps = emit_snap and (T > 1)
        snap_rows = max(1, T - 1)
        if save_snaps:
            slot._snap_generic_ple_prev = []
            prev_win = list(slot.ple_prev_tokens)
            for t in range(T - 1):
                prev_win = (prev_win + [toks[t]])[-(c.ple_ngram_size - 1) :]
                slot._snap_generic_ple_prev.append(list(prev_win))
            for r in range(self.tp_size):
                slot._snap_generic_ple[r] = np.empty((snap_rows, c.hc_dim, c.ple_hist_rows), dtype=np.float32)
                for g in range(slot.n_gdn):
                    slot._snap_generic_gdn[r][g] = np.empty((snap_rows, slot.h_v_local, slot.S, slot.S), dtype=slot.gdn_states[r][g].dtype)
                    slot._snap_generic_conv[r][g] = np.empty((snap_rows, slot.c_local, c.ssm_d_conv - 1), dtype=np.float32)
                for q in range(slot.n_qsa):
                    slot._snap_generic_idx[r][q] = []

        taps_out = np.zeros((T, len(self._effective_tap_layers), c.n_embd), dtype=np.float32)
        S = c.ssm_state_size

        for l in range(c.n_layers):
            lw0 = self.generic_shards[0].layers[l]

            # Layer 1 PLE runs BEFORE Layer 1's hc_attn_read
            if l == c.ple_layer:
                for t in range(T):
                    R[t], h_new = ple_layer_forward(
                        ple_embs[t], R[t], slot.ple_hist[0],
                        lw0["ple_key"], lw0["ple_value"],
                        lw0["ple_norm_key"], lw0["ple_norm_query"], lw0["ple_norm_conv"],
                        lw0["ple_conv1d"], eps=c.rms_eps, dilation=c.ple_conv_dilation,
                    )
                    for r in range(self.tp_size):
                        slot.ple_hist[r] = h_new.copy()
                        if save_snaps and t < T - 1:
                            slot._snap_generic_ple[r][t] = h_new

            # 1. HC Attn Read (replicated full HC_LR matching gtt_hc.py)
            mixed, inject_attn = hc_read(
                R, lw0["hc_attn_norm"], lw0["hc_attn_down"], lw0["hc_attn_up"], lw0["hc_attn_inject"], eps=c.rms_eps
            )

            # 2. Sharded Mixer (QSA or GDN) + deterministic rank-order AllReduce
            mixer_parts: List[np.ndarray] = []
            for r, sh in enumerate(self.generic_shards):
                lw = sh.layers[l]
                spec = sh.spec
                if c.is_qsa(l):
                    q_ord = c.qsa_ordinal(l)
                    nh_l = len(spec.qsa_q_heads)
                    nkv_l = len(spec.qsa_kv_heads)
                    q_full = mixed @ lw["attn_q"].T
                    q_all, gate_all = qsa_split_q_gate(q_full, nh_l, c.head_dim)
                    k_all = (mixed @ lw["attn_k"].T).reshape(T, nkv_l, c.head_dim)
                    v_all = (mixed @ lw["attn_v"].T).reshape(T, nkv_l, c.head_dim)
                    idx_raw_all = mixed @ lw["idx_k_proj"].T
                    q_idx_all = (mixed @ lw["idx_q_proj"].T).reshape(T, c.idx_q_heads, c.idx_key_dim)

                    idx_st = slot.qsa_indexer[r][q_ord]
                    attn_part = np.empty((T, c.n_embd), dtype=np.float32)
                    for t in range(T):
                        p_pos = start_pos + t
                        qt = qsa_rope_yarn(rms_norm(q_all[t], lw["attn_q_norm"], c.rms_eps), p_pos, self._cos_tab_np, self._sin_tab_np, c.n_rot)
                        kt = qsa_rope_yarn(rms_norm(k_all[t], lw["attn_k_norm"], c.rms_eps), p_pos, self._cos_tab_np, self._sin_tab_np, c.n_rot)
                        q_idx_t = qsa_rope_yarn(rms_norm(q_idx_all[t], lw["idx_q_norm"], c.rms_eps), p_pos, self._cos_tab_np, self._sin_tab_np, c.n_rot)

                        slot.qsa_k_cache[r][q_ord][p_pos] = kt
                        slot.qsa_v_cache[r][q_ord][p_pos] = v_all[t]
                        qsa_indexer_pool(
                            idx_st, idx_raw_all[t], p_pos,
                            lw["idx_k_norm"], self._cos_tab_np, self._sin_tab_np, n_rot=c.n_rot, eps=c.rms_eps
                        )
                        if save_snaps and t < T - 1:
                            b_lo = start_pos // c.idx_block
                            b_hi = (start_pos + T) // c.idx_block + 2
                            slot._snap_generic_idx[r][q_ord].append(
                                (idx_st.tail.copy(), idx_st.dead.copy(), idx_st.n_kv, b_lo, idx_st.pooled[b_lo:b_hi].copy())
                            )

                        n_kv = p_pos + 1
                        _, cell_scores = qsa_block_scores(idx_st.pooled, idx_st.dead, q_idx_t, n_kv, idx_block=c.idx_block)
                        sel_ids = qsa_topk(cell_scores, n_kv, idx_top_k=c.idx_top_k, idx_block=c.idx_block)
                        attn_t = qsa_sparse_attn(
                            qt, slot.qsa_k_cache[r][q_ord][:n_kv], slot.qsa_v_cache[r][q_ord][:n_kv],
                            sel_ids, n_head=nh_l, n_head_kv=nkv_l, gate=gate_all[t],
                        )
                        attn_part[t] = attn_t.reshape(-1) @ lw["attn_output"].T
                    mixer_parts.append(attn_part)
                else:
                    g_ord = c.gdn_ordinal(l)
                    hk_l = len(spec.gdn_k_heads)
                    hv_l = len(spec.gdn_v_heads)
                    qk_l = hk_l * S
                    qkv = mixed @ lw["attn_qkv"].T
                    alpha_seq = mixed @ lw["ssm_alpha"].T
                    beta_seq = sigmoid_f32(mixed @ lw["ssm_beta"].T)
                    gate_seq = gdn_gate(alpha_seq, lw["ssm_dt_bias"], lw["ssm_a"])
                    z_seq = (mixed @ lw["attn_gate"].T).reshape(T, hv_l, S)

                    if is_prefill and T > 1 and not save_snaps:
                        conv_out, slot.gdn_conv_states[r][g_ord] = gdn_conv_seq(slot.gdn_conv_states[r][g_ord], qkv, lw["ssm_conv1d"])
                        h_act = silu_f32(conv_out)
                        q_seq = gdn_l2_norm(h_act[:, :qk_l].reshape(T, hk_l, S), c.rms_eps) * np.float32(1.0 / math.sqrt(float(S)))
                        k_seq = gdn_l2_norm(h_act[:, qk_l : 2 * qk_l].reshape(T, hk_l, S), c.rms_eps)
                        v_seq = h_act[:, 2 * qk_l :].reshape(T, hv_l, S)
                        o_seq, st_new = gdn_chunk_wy(
                            q_seq, k_seq, v_seq, gate_seq, beta_seq,
                            slot.gdn_states[r][g_ord].astype(np.float32),
                            h_k=hk_l, h_v=hv_l, chunk_size=min(64, max(16, T)),
                        )
                        slot.gdn_states[r][g_ord] = st_new.astype(slot.gdn_states[r][g_ord].dtype)
                    else:
                        o_seq = np.empty((T, hv_l, S), dtype=np.float32)
                        st_cur = slot.gdn_states[r][g_ord].astype(np.float32)
                        conv_cur = slot.gdn_conv_states[r][g_ord]
                        for t in range(T):
                            c_out_t, conv_cur = gdn_conv_seq(conv_cur, qkv[t : t + 1], lw["ssm_conv1d"])
                            h_t = silu_f32(c_out_t[0])
                            q_t = gdn_l2_norm(h_t[:qk_l].reshape(hk_l, S), c.rms_eps) * np.float32(1.0 / math.sqrt(float(S)))
                            k_t = gdn_l2_norm(h_t[qk_l : 2 * qk_l].reshape(hk_l, S), c.rms_eps)
                            v_t = h_t[2 * qk_l :].reshape(hv_l, S)
                            o_seq[t], st_cur = gdn_step(st_cur, q_t, k_t, v_t, gate_seq[t], beta_seq[t], h_k=hk_l, h_v=hv_l)
                            if save_snaps and t < T - 1:
                                slot._snap_generic_gdn[r][g_ord][t] = st_cur.astype(slot.gdn_states[r][g_ord].dtype)
                                slot._snap_generic_conv[r][g_ord][t] = conv_cur
                        slot.gdn_states[r][g_ord] = st_cur.astype(slot.gdn_states[r][g_ord].dtype)
                        slot.gdn_conv_states[r][g_ord] = conv_cur

                    y_seq = gdn_out_norm(o_seq, z_seq, lw["ssm_norm"], eps=c.rms_eps)
                    mixer_parts.append(y_seq.reshape(T, hv_l * S) @ lw["ssm_out"].T)

            mixer_out = mixer_parts[0] + mixer_parts[1] if self.tp_size == 2 else mixer_parts[0]

            # 3. HC Write (Attn) + HC Read (FFN)
            R = hc_write(R, mixer_out, inject_attn)
            mixed_ffn, inject_ffn = hc_read(
                R, lw0["hc_ffn_norm"], lw0["hc_ffn_down"], lw0["hc_ffn_up"], lw0["hc_ffn_inject"], eps=c.rms_eps
            )

            # 4. EP=2 MoE + TP=2 Shared Expert + deterministic rank-order AllReduce
            top_ids, top_w = moe_router(mixed_ffn, lw0["router"], top_k=c.n_expert_used)
            sh_gate_scalar = sigmoid_f32(mixed_ffn @ lw0["sh_gate_inp"])[:, None]
            moe_parts: List[np.ndarray] = []
            for r, sh in enumerate(self.generic_shards):
                lw = sh.layers[l]
                spec = sh.spec
                x_rot = hadamard_rotate(mixed_ffn, block=c.had_block, signs=sh.signs_embd) if sh.use_hadamard else mixed_ffn
                routed_r = np.zeros((T, c.n_embd), dtype=np.float32)
                for t in range(T):
                    for k_i in range(c.n_expert_used):
                        eid = int(top_ids[t, k_i])
                        if spec.expert_lo <= eid < spec.expert_hi:
                            le = eid - spec.expert_lo
                            w_e = top_w[t, k_i]
                            h_e = silu_f32(x_rot[t] @ lw["exp_gate"][le].T) * (x_rot[t] @ lw["exp_up"][le].T)
                            if sh.use_hadamard:
                                h_e = hadamard_rotate(h_e, block=c.had_block, signs=sh.signs_ff)
                            routed_r[t] += w_e * (h_e @ lw["exp_down"][le].T)
                sh_h = silu_f32(mixed_ffn @ lw["sh_gate"].T) * (mixed_ffn @ lw["sh_up"].T)
                sh_out = sh_gate_scalar * (sh_h @ lw["sh_down"].T)
                moe_parts.append(routed_r + sh_out)

            moe_out = moe_parts[0] + moe_parts[1] if self.tp_size == 2 else moe_parts[0]

            # 5. HC Write (FFN) -> R now equals completed layer l output R'_l!
            R = hc_write(R, moe_out, inject_ffn)

            # Exact Strata DFlash2 tap contract: mean across hc streams of R'_l!
            if l in self._tap_slots_by_layer:
                tap_l = np.mean(R, axis=1, dtype=np.float32)  # [T, n_embd]
                for s_idx in self._tap_slots_by_layer[l]:
                    taps_out[:, s_idx, :] = tap_l

        # 6. Final Output HC Collapse + Vocab-Sharded LM Head
        sh0 = self.generic_shards[0]
        h_final = output_hc(R, sh0.output_hc_norm, sh0.output_hc_down, sh0.output_hc_up, eps=c.rms_eps)
        logit_parts = [h_final @ sh.output.T for sh in self.generic_shards]
        logits = np.concatenate(logit_parts, axis=1) if self.tp_size == 2 else logit_parts[0]

        # Advance PLE prev token window
        full_win = list(slot.ple_prev_tokens) + toks
        slot.ple_prev_tokens = full_win[-(c.ple_ngram_size - 1) :]
        return logits, h_final, taps_out

    def _rollback_generic_slot(self, slot: SequenceSlotState, accept_idx: int) -> None:
        """Exact rollback of GDN, conv1d, PLE history, PLE token window, and QSA indexer to `accept_idx`."""
        for r in range(self.tp_size):
            if slot._snap_generic_ple[r] is not None:
                slot.ple_hist[r] = slot._snap_generic_ple[r][accept_idx].copy()
            for g in range(slot.n_gdn):
                if slot._snap_generic_gdn[r][g] is not None:
                    slot.gdn_states[r][g] = slot._snap_generic_gdn[r][g][accept_idx].copy()
                if slot._snap_generic_conv[r][g] is not None:
                    slot.gdn_conv_states[r][g] = slot._snap_generic_conv[r][g][accept_idx].copy()
            for q in range(slot.n_qsa):
                snaps_q = slot._snap_generic_idx[r][q]
                if accept_idx < len(snaps_q):
                    tail_s, dead_s, n_kv_s, b_lo, pooled_s = snaps_q[accept_idx]
                    idx_st = slot.qsa_indexer[r][q]
                    idx_st.tail[...] = tail_s
                    idx_st.dead[...] = dead_s
                    idx_st.n_kv = n_kv_s
                    idx_st.pooled[b_lo : b_lo + pooled_s.shape[0]] = pooled_s
        if accept_idx < len(slot._snap_generic_ple_prev):
            slot.ple_prev_tokens = list(slot._snap_generic_ple_prev[accept_idx])
        self._decode_rollbacks += 1

    # ------------------------------------------------------------------
    # BackendRunner Protocol: prefill_chunk & decode_step
    # ------------------------------------------------------------------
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
        t0 = time.perf_counter()
        results: Dict[int, PrefillResult] = {}

        for idx, (sid, chunk, pos, is_final) in enumerate(zip(seq_ids, token_chunks, start_positions, is_final_chunk)):
            slot = self._get_or_create_slot(sid)
            self._ensure_slot_idx_capacity(slot, int(pos) + len(chunk) + 16)
            if step_ctrl.kv_page_tables is not None and idx < len(step_ctrl.kv_page_tables):
                slot.sync_page_table(step_ctrl.kv_page_tables[idx])

            mm_arr = None
            if multimodal_embeds is not None and sid in multimodal_embeds:
                cand = multimodal_embeds[sid]
                if isinstance(cand, np.ndarray) and cand.shape == (len(chunk), self.model_cfg.n_embd):
                    mm_arr = cand

            sp = sampling_params.get(sid, SamplingParams(temperature=0.0))
            greedy = float(sp.temperature) <= 0.0
            first_tok: Optional[int] = None

            if self._batched_decode is not None:
                self._batched_decode._synced_epoch.pop(int(sid), None)

            if self.mode == "gfx1100":
                pf_exec = self._get_or_create_prefill_jit() if (self.use_jit and len(chunk) >= 1) else None
                if pf_exec is not None and pf_exec._gfx1100_ready:
                    top_v, top_i, last_h_seq, taps = pf_exec.run_prefill_forward(
                        slot, chunk, pos, greedy_lm=False, multimodal_embeds=mm_arr,
                        want_taps=is_final, want_logits=is_final,
                        last_hidden_only=(not bool(getattr(self, "_capture_R_final", False))),
                    )
                else:
                    top_v, top_i, last_h_seq, taps = self._run_gfx1100_forward(
                        slot, chunk, pos, is_prefill=True, emit_snap=False, greedy_lm=greedy, multimodal_embeds=mm_arr
                    )
                if self._last_R_final_bf16 is not None:
                    self._last_R_final_bf16_by_seq[sid] = self._last_R_final_bf16
                last_hidden = last_h_seq[-1].astype(np.float32) if len(last_h_seq) > 0 else None
                if is_final and len(top_v) > 0:
                    first_tok = sample_from_topk(top_v[-1], top_i[-1], sp, seen_tokens=None, rng=slot.rng)
            else:
                logits, last_h_seq, taps = self._forward_tp2_generic(
                    slot, chunk, pos, is_prefill=True, emit_snap=False, multimodal_embeds=mm_arr
                )
                last_hidden = last_h_seq[-1].astype(np.float32) if len(last_h_seq) > 0 else None
                if is_final and len(logits) > 0:
                    if greedy:
                        first_tok = int(np.argmax(logits[-1]))
                    else:
                        probs = compute_target_probs(logits[-1], sp)
                        first_tok = sample_from_probs(probs, slot.rng)

            # Advance authoritative model cursor & history
            slot.model_pos = pos + len(chunk)
            if len(slot.token_history) != pos:
                slot.token_history = slot.token_history[:pos] + [0] * max(0, pos - len(slot.token_history))
            slot.token_history.extend(int(t) for t in chunk)
            if first_tok is not None:
                slot.generated_history.append(int(first_tok))

            # MTPDrafter.on_prefill_taps expects per-token final hidden [chunk_len, n_embd],
            # whereas DFlash2Drafter.on_prefill_taps expects 5-layer taps [chunk_len, 5, n_embd].
            is_mtp_drafter = self._is_mtp_drafter_obj(self.drafter)
            prefill_taps = last_h_seq.astype(np.float32) if is_mtp_drafter else taps

            results[sid] = PrefillResult(
                seq_id=sid,
                n_tokens_processed=len(chunk),
                first_token=first_tok,
                last_hidden=last_hidden,
                tap_hiddens=prefill_taps,
            )
            self._prefill_tokens += len(chunk)

        self._prefill_calls += 1
        self._prefill_ms += (time.perf_counter() - t0) * 1000.0
        return results

    def decode_step(
        self,
        seq_ids: List[int],
        input_tokens: List[List[int]],
        positions: List[int],
        step_ctrl: StepControl,
        bucket_size: int,
        sampling_params: Dict[int, SamplingParams],
    ) -> Dict[int, VerifyOutcome]:
        """Execute batched / speculative decode step across active sequences with exact rollback."""
        t0 = time.perf_counter()
        outcomes: Dict[int, VerifyOutcome] = {}

        if (
            self.supports_batched_decode_for(len(seq_ids))
            and all(len(ts) == 1 for ts in input_tokens)
        ):
            bd = self._get_or_create_batched_decode()
            # The batch arena only holds a bounded prefix. Never truncate a
            # longer sequence's index or write beyond its per-slot allocation.
            if bd is not None and len(seq_ids) <= bd.max_slots and bd.fits_positions(positions):
                for sid in seq_ids:
                    self._last_R_final_bf16_by_seq.pop(int(sid), None)
                self._last_R_final_bf16 = None
                return bd.decode_batch(
                    seq_ids,
                    [int(ts[0]) for ts in input_tokens],
                    positions=None,
                    kv_page_tables=step_ctrl.kv_page_tables,
                    sampling_params=sampling_params,
                )

        if self._batched_decode is not None:
            for sid in seq_ids:
                self._batched_decode.sync_to_engine_slot(int(sid))

        for idx, (sid, step_toks, sched_pos) in enumerate(zip(seq_ids, input_tokens, positions)):
            slot = self._get_or_create_slot(sid)
            self._ensure_slot_idx_capacity(slot, int(sched_pos) + len(step_toks) + 16)
            if step_ctrl.kv_page_tables is not None and idx < len(step_ctrl.kv_page_tables):
                slot.sync_page_table(step_ctrl.kv_page_tables[idx])

            sp = sampling_params.get(sid, SamplingParams(temperature=0.0))
            greedy = float(sp.temperature) <= 0.0
            draft_toks = [int(d) for d in step_toks[1:]]
            draft_k = len(draft_toks)
            emit_snap = draft_k > 0
            # Authoritative forward position: anchor is forwarded at slot.model_pos
            # (matches ContinuousBatchScheduler where sched_pos == total_len == model_pos + 1)
            fwd_pos = slot.model_pos

            if self.mode == "gfx1100":
                raw_toks = [int(t) for t in step_toks]
                T_raw = len(raw_toks)
                fwd_toks = raw_toks
                padded = False
                if self.use_jit and T_raw > 1:
                    # Consolidate all speculative steps T=2..8 into ONE warm T=8 @TinyJit bucket
                    # (and T=9..16 into T=16) so hybrid/mtp/suffix never pay 10s mid-gen cold captures.
                    t_pad = 8 if (T_raw <= 8 and 8 in self.cfg.decode_buckets) else None
                    if t_pad is None and T_raw not in self.cfg.decode_buckets:
                        cands = [b for b in self.cfg.decode_buckets if b >= T_raw]
                        t_pad = cands[0] if cands else None
                    if t_pad is not None and t_pad > T_raw:
                        pg_sz = self.cfg.kv.page_tokens
                        need_pg = (fwd_pos + t_pad - 1) // pg_sz
                        has_pg = (
                            (need_pg <= (fwd_pos + T_raw - 1) // pg_sz)
                            or (slot._last_pt_np is not None and need_pg < len(slot._last_pt_np) and int(slot._last_pt_np[need_pg]) >= 0)
                        )
                        if has_pg:
                            fwd_toks = raw_toks + [raw_toks[-1]] * (t_pad - T_raw)
                            padded = True
                run_snap = emit_snap or padded
                top_v, top_i, h_seq, taps = self._run_gfx1100_forward(
                    slot, fwd_toks, fwd_pos,
                    is_prefill=False, emit_snap=run_snap, greedy_lm=(False if self.use_jit else greedy),
                )
                if padded:
                    top_v = top_v[:T_raw]
                    top_i = top_i[:T_raw]
                    h_seq = h_seq[:T_raw]
                    if taps is not None:
                        taps = taps[:T_raw]
                    if self._last_R_final_bf16 is not None:
                        self._last_R_final_bf16 = self._last_R_final_bf16[:T_raw]
                if self._last_R_final_bf16 is not None:
                    self._last_R_final_bf16_by_seq[sid] = self._last_R_final_bf16
                outcome = verify_speculative_step_topk(
                    top_v, top_i, draft_toks, sp,
                    generated_tokens=slot.generated_history,
                    rng=slot.rng,
                    tap_hiddens=taps,
                    last_hidden=h_seq,
                )
                if run_snap and (outcome.n_drafts_accepted < draft_k or padded):
                    self._rollback_gfx1100_slot(slot, outcome.n_drafts_accepted, fwd_pos=fwd_pos)
            else:
                logits, h_seq, taps = self._forward_tp2_generic(
                    slot, [int(t) for t in step_toks], fwd_pos,
                    is_prefill=False, emit_snap=emit_snap,
                )
                outcome = verify_speculative_step(
                    logits, draft_toks, sp,
                    generated_tokens=slot.generated_history,
                    rng=slot.rng,
                    tap_hiddens=taps,
                    last_hidden=h_seq,
                )
                if emit_snap and outcome.n_drafts_accepted < draft_k:
                    self._rollback_generic_slot(slot, outcome.n_drafts_accepted)

            # Commit exact forwarded tokens [anchor, accepted_draft_0, ..., accepted_draft_{n-1}]
            n_forwarded_committed = 1 + outcome.n_drafts_accepted
            slot.model_pos = fwd_pos + n_forwarded_committed
            slot.token_history.extend(int(t) for t in step_toks[:n_forwarded_committed])
            slot.generated_history.extend(int(t) for t in outcome.accepted_tokens)

            outcomes[sid] = outcome
            self._decode_tokens_emitted += len(outcome.accepted_tokens)
            self._decode_drafts_proposed += outcome.n_drafts_proposed
            self._decode_drafts_accepted += outcome.n_drafts_accepted

        self._decode_calls += 1
        self._decode_ms += (time.perf_counter() - t0) * 1000.0
        return outcomes

    # ------------------------------------------------------------------
    # Direct Logits Helper (for Reference-vs-Engine Parity Tests)
    # ------------------------------------------------------------------
    def forward_tokens_logits(
        self,
        seq_id: int,
        tokens: Sequence[int],
        *,
        is_prefill: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run forward pass on `tokens` and return `(logits [T, V], last_hidden [T, D], taps [T, 5, D])`."""
        if self.mode == "gfx1100":
            raise RuntimeError("forward_tokens_logits() is for small-vocab reference/mock parity; use prefill_chunk/decode_step on 248K vocab.")
        slot = self._get_or_create_slot(seq_id)
        pos = slot.model_pos
        logits, h_seq, taps = self._forward_tp2_generic(slot, tokens, pos, is_prefill=is_prefill, emit_snap=False)
        slot.model_pos = pos + len(tokens)
        slot.token_history.extend(int(t) for t in tokens)
        return logits, h_seq, taps

    # ------------------------------------------------------------------
    # Offline DEV=CPU gfx1100 Full-Layer Ops.PROGRAM UOp Graph Builder
    # ------------------------------------------------------------------
    @staticmethod
    def build_gfx1100_step_uop_graph(
        *,
        T: int = 1,
        codec: Literal["k8v4", "t3tcq"] = "k8v4",
        device: str = "CPU",
        emit_snap: bool = True,
    ) -> Dict[str, Tensor]:
        """Build complete gfx1100 TinyGrad Ops.PROGRAM UOp graphs on DEV=CPU (zero GPU touch!).

        Constructs realistic un-realized TinyGrad UOp graphs for every architectural stage:
          1. Layer-0 GDN (hc_fused_decode -> q8_gemv_t -> gdn_pre_decode -> gdn_step_snap -> ssm_out)
          2. Layer-1 PLE (ple_iq4nl_dequant_and_forward + ple_conv_snap_rollback)
          3. Layer-3 QSA (qsa_prep_and_append_{k8v4|t3tcq} -> indexer append/q_prep/wmma_topk -> paged_decode_splitk)
          4. MoE (router_topk_group -> shexp_decode -> tq2_moe_decode)
          5. Output HC + Vocab-sharded LM head (output_hc_collapse -> lm_head_q8_topk & lm_head_q8_argmax)
          6. GTT Q8 prefill pack/unpack + GDN/conv speculative rollback kernels
        """
        mcfg = ModelConfig()
        spec = ShardingSpec.for_rank(mcfg, 0, tp_size=2)
        h_k_l = len(spec.gdn_k_heads)      # 8
        h_v_l = len(spec.gdn_v_heads)      # 24
        c_local = (2 * h_k_l + h_v_l) * 128  # 5120
        v_dim_l = h_v_l * 128              # 3072
        nh_l = len(spec.qsa_q_heads)       # 12
        nkv_l = len(spec.qsa_kv_heads)     # 1
        n_ff_sh_l = spec.shexp_hi - spec.shexp_lo  # 320
        v_local = spec.vocab_hi - spec.vocab_lo    # 124160
        max_pages = 16

        with GTTMailboxCluster((device, device), n_embd=GFX_N_EMBD, max_prefill_t=64) as mbox:
            mbox_dec = mbox.va_table("decode_bf16", 0)
            mbox_pf = mbox.va_table("prefill_q8_0", 0)
            mbox_lm = mbox.va_table("lm_head", 0)
            tag_buf = mbox.tag_buf(0)
            err_dev = mbox.err_dev(0)

            R = Tensor.empty(T, 4, GFX_N_EMBD, dtype=dtypes.uint16, device=device)
            scratch = Tensor.empty(hc_decode_scratch_floats(T), dtype=dtypes.float32, device=device)
            w_hc_norm = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
            w_hc_down = Tensor.empty(HC_LR * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            w_hc_up = Tensor.empty(HC_DIM * (HC_LR // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            w_hc_inj = Tensor.empty(4 * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)

            # 1. Layer-0 GDN step
            R1, mixed_gdn, inj_gdn, xq_gdn = hc_fused_decode(
                R, w_hc_norm, w_hc_down, w_hc_up, scratch, err_dev, T,
                w_inj=w_hc_inj, r_bf16=True, emit_q8=True,
            )
            w_qkv = Tensor.empty(c_local * (GFX_N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            w_z = Tensor.empty(v_dim_l * (GFX_N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            w_ab = Tensor.empty(h_v_l * (GFX_N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            w_ssm_out = Tensor.empty(GFX_N_EMBD * (v_dim_l // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            qkv = q8_gemv_t(w_qkv, xq_gdn, c_local, GFX_N_EMBD, T)
            z_g = q8_gemv_t(w_z, xq_gdn, v_dim_l, GFX_N_EMBD, T)
            a_g = q8_gemv_t(w_ab, xq_gdn, h_v_l, GFX_N_EMBD, T)
            b_g = q8_gemv_t(w_ab, xq_gdn, h_v_l, GFX_N_EMBD, T)

            conv_st = Tensor.empty(c_local, 3, dtype=dtypes.float32, device=device)
            conv_w = Tensor.empty(c_local, 4, dtype=dtypes.float32, device=device)
            dt_b = Tensor.empty(h_v_l, dtype=dtypes.float32, device=device)
            ssm_a = Tensor.empty(h_v_l, dtype=dtypes.float32, device=device)
            gdn_st = Tensor.empty(h_v_l, 128, 128, dtype=dtypes.float32, device=device)
            ssm_n = Tensor.empty(128, dtype=dtypes.float32, device=device)

            q_g, k_g, v_g, gate_g, beta_g, conv_new, snap_conv = gdn_pre_decode(
                qkv, conv_st, conv_w, a_g, b_g, dt_b, ssm_a, h_k=h_k_l, h_v=h_v_l, emit_snap=emit_snap
            )
            y_gdn, st_new, snap_st = gdn_step_snap(
                gdn_st, q_g, k_g, v_g, gate_g, beta_g, z_g.reshape(T, h_v_l, 128), ssm_n,
                h_k=h_k_l, h_v=h_v_l, emit_snap=emit_snap,
            )
            gdn_out = q8_gemv_t(w_ssm_out, quantize_f32_to_q8_1(y_gdn.reshape(T, v_dim_l), T, v_dim_l), GFX_N_EMBD, v_dim_l, T)

            # 2. Layer-1 PLE step + rollback
            ple_raw = Tensor.empty(T, 16, 90, dtype=dtypes.uint8, device=device)
            ple_hist = Tensor.empty(HC_DIM, PLE_HIST_ROWS, dtype=dtypes.float32, device=device)
            ple_wk = Tensor.empty(HC_DIM, GFX_N_EMBD, dtype=dtypes.uint16, device=device)
            ple_wv = Tensor.empty(GFX_N_EMBD, GFX_N_EMBD, dtype=dtypes.uint16, device=device)
            ple_nk = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
            ple_nq = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
            ple_nc = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=device)
            ple_cw = Tensor.empty(HC_DIM, 4, dtype=dtypes.float16, device=device)
            ple_out, ple_h_new, ple_snap = ple_iq4nl_dequant_and_forward(
                Tensor.empty(T, HC_DIM, dtype=dtypes.float32, device=device),
                ple_hist, ple_nk, ple_nq, ple_nc, ple_cw,
                raw_iq4nl=ple_raw, w_key_bf16=ple_wk, w_val_bf16=ple_wv,
                is_prefill=False, emit_snap=emit_snap,
            )

            # 3. Layer-3 QSA step (k8v4 or t3tcq)
            q_full = Tensor.empty(T, nh_l * 2 * GFX_HEAD_DIM, dtype=dtypes.float32, device=device)
            k_in = Tensor.empty(T, nkv_l * GFX_HEAD_DIM, dtype=dtypes.float32, device=device)
            v_in = Tensor.empty(T, nkv_l * GFX_HEAD_DIM, dtype=dtypes.float32, device=device)
            page_bytes = T3TCQ_PAGE_BYTES if codec == "t3tcq" else K8V4_PAGE_BYTES
            kv_pool_t = Tensor.empty(max_pages * nkv_l * page_bytes, dtype=dtypes.uint8, device=device)
            w_qn = Tensor.empty(GFX_HEAD_DIM, dtype=dtypes.float32, device=device)
            w_kn = Tensor.empty(GFX_HEAD_DIM, dtype=dtypes.float32, device=device)
            cos_t = Tensor.empty(128, 32, dtype=dtypes.float32, device=device)
            sin_t = Tensor.empty(128, 32, dtype=dtypes.float32, device=device)
            pt_t = Tensor.empty(max_pages, dtype=dtypes.int32, device=device)
            sids_t = Tensor.empty(T, dtype=dtypes.int32, device=device)
            pos_t = Tensor.empty(T, dtype=dtypes.int32, device=device)
            if codec == "t3tcq":
                q_r, gate_r, kv_u = qsa_prep_and_append_t3tcq(
                    q_full, k_in, v_in, kv_pool_t, w_qn, w_kn, cos_t, sin_t, pt_t, sids_t, pos_t,
                    n_head=nh_l, n_head_kv=nkv_l, max_pages=max_pages,
                )
            else:
                q_r, gate_r, kv_u = qsa_prep_and_append_k8v4(
                    q_full, k_in, v_in, kv_pool_t, w_qn, w_kn, cos_t, sin_t, pt_t, sids_t, pos_t,
                    n_head=nh_l, n_head_kv=nkv_l, max_pages=max_pages,
                )
            idx_p, idx_t, idx_d = qsa_indexer_append_bf16(
                Tensor.empty(256, IDX_KEY_DIM, dtype=dtypes.uint16, device=device),
                Tensor.empty(3, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
                Tensor.empty(IDX_KEY_DIM, dtype=dtypes.float32, device=device),
                Tensor.empty(T, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
                Tensor.empty(IDX_KEY_DIM, dtype=dtypes.float32, device=device),
                cos_t, sin_t, pos_t,
            )
            q_idx_bf16 = qsa_indexer_q_prep_bf16(
                Tensor.empty(T, IDX_Q_HEADS, IDX_KEY_DIM, dtype=dtypes.float32, device=device),
                Tensor.empty(IDX_KEY_DIM, dtype=dtypes.float32, device=device),
                cos_t, sin_t, pos_t,
            )
            sel_ids, _, sel_cnt = qsa_indexer_bf16_wmma_topk(
                idx_p, q_idx_bf16, idx_d, pos_t, Tensor.empty(1, dtype=dtypes.int32, device=device),
                max_blocks=256,
            )
            qsa_out = qsa_paged_decode_splitk(
                q_r, gate_r, kv_u, pt_t, sids_t, sel_ids, sel_cnt,
                codec=codec, n_head=nh_l, n_head_kv=nkv_l, max_pages=max_pages,
            )
            qsa_prefill_out = qsa_paged_prefill_wmma(
                q_r, gate_r, kv_u, pt_t, sids_t, sel_ids, sel_cnt,
                codec=codec, n_head=nh_l, n_head_kv=nkv_l, max_pages=max_pages,
            )

            # 4. Fused Attention AllReduce + HC FFN Read -> MoE
            R2, mixed_ffn, inj_ffn, xq_ffn = hc_fused_decode(
                R1, w_hc_norm, w_hc_down, w_hc_up, scratch, err_dev, T,
                w_inj=w_hc_inj, bo_in=gdn_out, inj_prev=inj_gdn,
                mbox_vas=mbox_dec, tag_buf=tag_buf, r_bf16=True, emit_q8=True, call_id=0,
            )
            route = router_topk_group(
                mixed_ffn,
                Tensor.empty(GFX_N_EXPERT, GFX_N_EMBD, dtype=dtypes.float32, device=device),
                T,
                e_start=0,
                n_local_experts=GFX_N_EXPERT_LOCAL,
                w_sh_gate=Tensor.empty(GFX_N_EMBD, dtype=dtypes.float32, device=device),
            )
            sh_out = shexp_decode(
                xq_ffn,
                Tensor.empty(n_ff_sh_l * (GFX_N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device),
                Tensor.empty(n_ff_sh_l * (GFX_N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device),
                Tensor.empty(GFX_N_EMBD * (n_ff_sh_l // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device),
                T,
                n_ff_local=n_ff_sh_l,
            )
            moe_out = tq2_moe_decode(
                mixed_ffn,
                Tensor.empty(GFX_N_EXPERT_LOCAL * EXPERT_BLOB_BYTES, dtype=dtypes.uint8, device=device),
                route,
                T,
                gu_signs=Tensor.empty(GFX_N_EMBD, dtype=dtypes.float32, device=device),
                d_signs=Tensor.empty(GFX_N_FF, dtype=dtypes.float32, device=device),
                shexp_out=sh_out,
                sh_logit=route["sh_logit"],
            )

            # 5. Output HC Collapse + Vocab-sharded LM head (top-64 & argmax)
            final_h, final_q8 = output_hc_collapse(
                R2, w_hc_norm, w_hc_down, w_hc_up, T,
                scratch=scratch, err_dev=err_dev, bo_in=moe_out, inj_prev=inj_ffn,
                mbox_vas=mbox_dec, tag_buf=tag_buf, r_bf16=True, emit_q8=True, call_id=95,
            )
            w_lm = Tensor.empty(v_local * (GFX_N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=device)
            lm_v, lm_i = lm_head_q8_topk(
                w_lm, final_q8, v_local, GFX_N_EMBD, T, v0=0, topk=64, mbox_vas=mbox_lm, tag_buf=tag_buf, call_id=250
            )
            arg_v, arg_i = lm_head_q8_argmax(
                w_lm, final_q8, v_local, GFX_N_EMBD, T, v0=0, mbox_vas=mbox_lm, tag_buf=tag_buf, call_id=251
            )

            # 6. Prefill Q8 GTT pack/unpack + Speculative rollback UOps
            pf_x = Tensor.empty(64, GFX_N_EMBD, dtype=dtypes.float32, device=device)
            pf_pk = gtt_allreduce_q8_pack(pf_x, mbox_pf, tag_buf, 64, GFX_N_EMBD, call_id=10)
            pf_un = gtt_allreduce_q8_unpack_add(pf_pk, mbox_pf, tag_buf, 64, GFX_N_EMBD, call_id=10)

            acc_t = Tensor.empty(1, dtype=dtypes.int32, device=device)
            rb_gdn = gdn_rollback(st_new, snap_st, acc_t, h_v=h_v_l) if snap_st is not None else st_new
            rb_conv = gdn_conv_rollback(conv_new, snap_conv, acc_t, h_k=h_k_l, h_v=h_v_l) if snap_conv is not None else conv_new
            rb_ple = ple_conv_snap_rollback(ple_h_new, ple_snap, acc_t) if ple_snap is not None else ple_h_new

            return {
                "gdn_out": gdn_out,
                "ple_out": ple_out,
                "qsa_out": qsa_out,
                "qsa_prefill_out": qsa_prefill_out,
                "moe_out": moe_out,
                "final_hidden": final_h,
                "lm_topk_val": lm_v,
                "lm_topk_id": lm_i,
                "lm_argmax_val": arg_v,
                "lm_argmax_id": arg_i,
                "prefill_q8_ar": pf_un,
                "gdn_rollback": rb_gdn,
                "gdn_conv_rollback": rb_conv,
                "ple_rollback": rb_ple,
            }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close_accelerated_executors()
        self._clear_decode_jit_caches()
        self._jit_prefill_runners.clear()
        self._last_R_final_bf16_by_seq.clear()
        self._close_drafter_if_needed(self.drafter)
        self._seq_slots.clear()
        self._free_slots.clear()
        if self.ple_prefetcher is not None:
            self.ple_prefetcher.close()
        if self.ple_table is not None:
            self.ple_table.close()
        if self.device_shards is not None:
            for sh in self.device_shards:
                sh.free()
        if self.hc_shards is not None:
            for sh in self.hc_shards:
                sh.free()
        self.kv_backing.close()
        self.gtt_cluster.close()
        self._clear_hcq2_eager_caches()
        gc.collect()
        for dev in self.devices:
            try:
                alloc = getattr(Device[dev], "allocator", None)
                if alloc is not None and hasattr(alloc, "free_cache"):
                    alloc.free_cache()
            except Exception:
                pass

    def __enter__(self) -> "FlashNextEngine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DEFAULT_DFLASH2_TAP_LAYERS",
    "GTTRegionSpec",
    "GTTMailboxCluster",
    "AMDTwoTierKVBacking",
    "SequenceSlotState",
    "FlashNextEngine",
    "quantize_tq2_t",
    "pack_expert_blob_tq2_t",
    "merge_topk_two_ranks",
    "sample_from_topk",
    "verify_speculative_step_topk",
    "load_dflash2_weights_from_pack",
]

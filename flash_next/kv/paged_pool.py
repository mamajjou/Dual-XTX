"""Unified 2-Tier Paged KV Pool (Tier 1 VRAM Hot Pool + Tier 2 Pinned Host RAM Pool).

Designed for Qwen3.8-Flash-Next (12 QSA layers, 2 global KV heads, head_dim=256):
  - Uniform page_tokens = 64 across all active channels/agents (zero fixed per-channel carving).
  - Dual KV codec support:
      * k8v4:  4,896 B/tok/card = 313,344 B/page/card (TP=2, 1 KV head/card)
               Tier 1 (~2.90 GiB/card): ~9,937 pages  (~636K tokens hot in VRAM)
               Tier 2 (~37.0 GiB RAM):  ~63,394 pages (~4.05M tokens in pinned RAM)
      * t3tcq: 2,688 B/tok/card = 172,032 B/page/card (TP=2, 1 KV head/card)
               Tier 1 (~2.90 GiB/card): ~18,100 pages (~1.16M tokens hot in VRAM)
               Tier 2 (~37.0 GiB RAM):  ~115,468 pages (~7.39M tokens in pinned RAM)
  - Manages BF16/FP32 QSA Indexer pooled keys (192 MiB/card per 524K tokens in BF16),
    staying resident in VRAM for active/warm sequences and paging to RAM for parked ones.
  - Sparse-aware promotion: resumes 300K-512K conversations by promoting ONLY the pages
    touched by the top-2048 QSA Indexer selected cells.
  - Elastic VRAM shrink/restore: yields ~0.9 GiB from cold VRAM KV pages to Elastic Vision
    and reclaims those slots cleanly when Vision unloads on idle.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
from typing import Any, Callable, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Set, Tuple
import numpy as np

from flash_next.config import KVPoolConfig, ModelConfig


TierName = Literal["vram", "ram"]
CodecName = Literal["k8v4", "t3tcq"]


class OutOfKVMemoryError(RuntimeError):
    """Raised when neither Tier 1 VRAM nor Tier 2 RAM can satisfy a KV allocation."""


@dataclass(frozen=True)
class KVCodecSpec:
    """Exact byte geometry for a KV codec + QSA indexer layout."""
    codec: CodecName
    page_tokens: int
    n_qsa_layers: int
    kv_heads_per_card: int
    tp_size: int
    bytes_per_token_per_layer_per_head: int
    bytes_per_token_per_card: int
    bytes_per_page_per_card: int
    bytes_per_page_global: int
    indexer_dtype: Literal["bf16", "fp32"]
    indexer_blocks_per_page: int
    indexer_bytes_per_page_per_card: int
    indexer_bytes_per_page_global: int

    @classmethod
    def from_configs(
        cls,
        model: ModelConfig,
        kv: KVPoolConfig,
        tp_size: int = 2,
    ) -> "KVCodecSpec":
        if tp_size < 1 or model.n_head_kv % tp_size != 0:
            raise ValueError(f"tp_size={tp_size} must divide n_head_kv={model.n_head_kv}")
        kv_heads_per_card = model.n_head_kv // tp_size
        if kv.codec == "k8v4":
            # Per QSA layer per KV head (head_dim=256): K in Q8_0 (256+16=272 B) + V in Q4_0 (128+8=136 B) = 408 B
            # 12 layers * 1 head * 408 B = 4,896 B/tok/card -> 313,344 B/page/card (64 tok/page)
            b_per_tok_layer_head = 408
        elif kv.codec == "t3tcq":
            # 3-bit / ternary trellis-coded quantized KV: 224 B/tok/layer/head
            # 12 layers * 1 head * 224 B = 2,688 B/tok/card -> 172,032 B/page/card (64 tok/page)
            b_per_tok_layer_head = 224
        else:
            raise ValueError(f"Unsupported KV codec: {kv.codec!r}")

        b_tok_card = b_per_tok_layer_head * model.n_qsa_layers * kv_heads_per_card
        b_page_card = b_tok_card * kv.page_tokens
        b_page_global = b_page_card * tp_size

        idx_blocks_per_page = kv.page_tokens // model.idx_block
        idx_elem_bytes = 2 if kv.indexer_dtype == "bf16" else 4
        # 12 QSA layers * 16 pooled blocks/page * 128 dim * 2 B = 49,152 B/page global = 24,576 B/page/card (TP=2)
        # => 8,192 pages (524,288 tokens) * 24,576 B = 192 MiB/card in BF16
        idx_b_page_global = model.n_qsa_layers * idx_blocks_per_page * model.idx_key_dim * idx_elem_bytes
        idx_b_page_card = idx_b_page_global // tp_size

        return cls(
            codec=kv.codec,
            page_tokens=kv.page_tokens,
            n_qsa_layers=model.n_qsa_layers,
            kv_heads_per_card=kv_heads_per_card,
            tp_size=tp_size,
            bytes_per_token_per_layer_per_head=b_per_tok_layer_head,
            bytes_per_token_per_card=b_tok_card,
            bytes_per_page_per_card=b_page_card,
            bytes_per_page_global=b_page_global,
            indexer_dtype=kv.indexer_dtype,
            indexer_blocks_per_page=idx_blocks_per_page,
            indexer_bytes_per_page_per_card=idx_b_page_card,
            indexer_bytes_per_page_global=idx_b_page_global,
        )


@dataclass
class PageEntry:
    """Metadata for one physical 64-token KV page (plus its QSA Indexer pooled keys)."""
    page_id: int
    tier: TierName
    slot: int
    refcount: int = 1
    pin_count: int = 0
    n_tokens: int = 0
    last_touch: int = 0
    hit_count: int = 1
    indexer_tier: TierName = "vram"
    indexer_slot: int = -1
    content_hash: Optional[int] = None


class TierBacking:
    """Pluggable storage backend for Tier 1 VRAM & Tier 2 RAM page payloads.

    In CPU/unit tests with allocate_backing=True, NumpyTierBacking stores real byte arrays
    to verify bit-exact demotion, promotion, and CoW copies.
    In large-scale (2M-7M token) CPU simulations, VirtualTierBacking avoids allocating 40+ GiB.
    In Wave 2 AMD execution, a KFD USERPTR + VRAM buffer implementation replaces this cleanly.
    """
    def copy_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None: ...
    def copy_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None: ...
    def copy_vram_to_vram(self, src_slot: int, dst_slot: int) -> None: ...
    def copy_ram_to_ram(self, src_slot: int, dst_slot: int) -> None: ...
    def copy_idx_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None: ...
    def copy_idx_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None: ...
    def copy_idx_vram_to_vram(self, src_slot: int, dst_slot: int) -> None: ...
    def write_kv(self, tier: TierName, slot: int, data: np.ndarray) -> None: ...
    def read_kv(self, tier: TierName, slot: int) -> Optional[np.ndarray]: ...
    def write_indexer(self, tier: TierName, slot: int, data: np.ndarray) -> None: ...
    def read_indexer(self, tier: TierName, slot: int) -> Optional[np.ndarray]: ...


class VirtualTierBacking(TierBacking):
    """Zero-allocation metadata-only backing for multi-million-token simulations."""
    def copy_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None:
        pass

    def copy_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None:
        pass

    def copy_vram_to_vram(self, src_slot: int, dst_slot: int) -> None:
        pass

    def copy_ram_to_ram(self, src_slot: int, dst_slot: int) -> None:
        pass

    def copy_idx_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None:
        pass

    def copy_idx_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None:
        pass

    def copy_idx_vram_to_vram(self, src_slot: int, dst_slot: int) -> None:
        pass

    def write_kv(self, tier: TierName, slot: int, data: np.ndarray) -> None:
        pass

    def read_kv(self, tier: TierName, slot: int) -> Optional[np.ndarray]:
        return None

    def write_indexer(self, tier: TierName, slot: int, data: np.ndarray) -> None:
        pass

    def read_indexer(self, tier: TierName, slot: int) -> Optional[np.ndarray]:
        return None


class NumpyTierBacking(TierBacking):
    """Real CPU NumPy contiguous backing (emulates Tier 1 VRAM and KFD USERPTR Tier 2 RAM)."""

    def __init__(
        self,
        vram_slots: int,
        ram_slots: int,
        kv_page_bytes: int,
        idx_vram_slots: int,
        idx_ram_slots: int,
        idx_page_bytes: int,
    ) -> None:
        self.vram_kv = np.zeros((vram_slots, kv_page_bytes), dtype=np.uint8)
        self.ram_kv = np.zeros((ram_slots, kv_page_bytes), dtype=np.uint8)
        self.vram_idx = np.zeros((idx_vram_slots, idx_page_bytes), dtype=np.uint8)
        self.ram_idx = np.zeros((idx_ram_slots, idx_page_bytes), dtype=np.uint8)

    def copy_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None:
        self.ram_kv[ram_slot] = self.vram_kv[vram_slot]

    def copy_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None:
        self.vram_kv[vram_slot] = self.ram_kv[ram_slot]

    def copy_vram_to_vram(self, src_slot: int, dst_slot: int) -> None:
        self.vram_kv[dst_slot] = self.vram_kv[src_slot]

    def copy_ram_to_ram(self, src_slot: int, dst_slot: int) -> None:
        self.ram_kv[dst_slot] = self.ram_kv[src_slot]

    def copy_idx_vram_to_ram(self, vram_slot: int, ram_slot: int) -> None:
        self.ram_idx[ram_slot] = self.vram_idx[vram_slot]

    def copy_idx_ram_to_vram(self, ram_slot: int, vram_slot: int) -> None:
        self.vram_idx[vram_slot] = self.ram_idx[ram_slot]

    def copy_idx_vram_to_vram(self, src_slot: int, dst_slot: int) -> None:
        self.vram_idx[dst_slot] = self.vram_idx[src_slot]

    def write_kv(self, tier: TierName, slot: int, data: np.ndarray) -> None:
        buf = self.vram_kv if tier == "vram" else self.ram_kv
        raw = np.ascontiguousarray(data).view(np.uint8).ravel()
        buf[slot, : raw.size] = raw

    def read_kv(self, tier: TierName, slot: int) -> np.ndarray:
        buf = self.vram_kv if tier == "vram" else self.ram_kv
        return buf[slot].copy()

    def write_indexer(self, tier: TierName, slot: int, data: np.ndarray) -> None:
        buf = self.vram_idx if tier == "vram" else self.ram_idx
        raw = np.ascontiguousarray(data).view(np.uint8).ravel()
        buf[slot, : raw.size] = raw

    def read_indexer(self, tier: TierName, slot: int) -> np.ndarray:
        buf = self.vram_idx if tier == "vram" else self.ram_idx
        return buf[slot].copy()


class PagedKVPool:
    """Unified 2-Tier Paged KV Pool with CoW refcounting, sparse promotion, and elastic VRAM."""

    def __init__(
        self,
        model_cfg: Optional[ModelConfig] = None,
        kv_cfg: Optional[KVPoolConfig] = None,
        tp_size: int = 2,
        *,
        vram_pages_override: Optional[int] = None,
        ram_pages_override: Optional[int] = None,
        indexer_vram_pages_override: Optional[int] = None,
        allocate_backing: bool = False,
        backing: Optional[TierBacking] = None,
        eviction_scan_window: int = 32,
        lfu_weight: float = 0.25,
    ) -> None:
        self.model_cfg = model_cfg or ModelConfig()
        self.kv_cfg = kv_cfg or KVPoolConfig()
        self.tp_size = tp_size
        self.spec = KVCodecSpec.from_configs(self.model_cfg, self.kv_cfg, tp_size=tp_size)
        self._eviction_scan_window = max(1, eviction_scan_window)
        self._lfu_weight = lfu_weight
        self._lock = threading.RLock()

        # Compute exact Tier 1 VRAM & Tier 2 RAM page capacities
        if vram_pages_override is not None:
            self._vram_total_cap = int(vram_pages_override)
        else:
            vram_bytes_card = int(self.kv_cfg.vram_kv_gib_per_card * (1024 ** 3))
            self._vram_total_cap = vram_bytes_card // self.spec.bytes_per_page_per_card

        if ram_pages_override is not None:
            self._ram_total_cap = int(ram_pages_override)
        else:
            ram_bytes_global = int(self.kv_cfg.ram_kv_gib * (1024 ** 3))
            self._ram_total_cap = ram_bytes_global // self.spec.bytes_per_page_global

        # Indexer VRAM pool: enough to hold active/warm sequences in VRAM (default >= max(vram_cap, 2*524K))
        if indexer_vram_pages_override is not None:
            self._idx_vram_cap = int(indexer_vram_pages_override)
        else:
            self._idx_vram_cap = max(self._vram_total_cap, (self.kv_cfg.max_context // self.spec.page_tokens) * 2)
        self._idx_ram_cap = max(self._ram_total_cap, self._idx_vram_cap)

        # Free slot stacks (LIFO for cache locality)
        self._vram_free: List[int] = list(range(self._vram_total_cap - 1, -1, -1))
        self._ram_free: List[int] = list(range(self._ram_total_cap - 1, -1, -1))
        self._vram_reserved_slots: List[int] = []  # Lent to Elastic Vision

        self._idx_vram_free: List[int] = list(range(self._idx_vram_cap - 1, -1, -1))
        self._idx_ram_free: List[int] = list(range(self._idx_ram_cap - 1, -1, -1))

        # Page directory & fast O(1) VRAM unpinned LRU index
        self._next_page_id: int = 1
        self._clock: int = 0
        self._pages: Dict[int, PageEntry] = {}
        self._vram_unpinned: "OrderedDict[int, None]" = OrderedDict()
        self._vram_pinned: Set[int] = set()
        self._ram_pages: "OrderedDict[int, None]" = OrderedDict()
        self._idx_vram_pages: "OrderedDict[int, None]" = OrderedDict()

        # Sequence tables: seq_id -> list of logical page_ids, token count
        self._seq_tables: Dict[int, List[int]] = {}
        self._seq_lens: Dict[int, int] = {}
        self._active_seqs: Set[int] = set()

        # Optional RAM evictor hooks (e.g., RadixPrefixCache pruning unreferenced cached leaves)
        self._ram_evictors: List[Callable[[int], int]] = []

        # Storage backing
        if backing is not None:
            self.backing: TierBacking = backing
        elif allocate_backing:
            self.backing = NumpyTierBacking(
                vram_slots=self._vram_total_cap,
                ram_slots=self._ram_total_cap,
                kv_page_bytes=self.spec.bytes_per_page_global,
                idx_vram_slots=self._idx_vram_cap,
                idx_ram_slots=self._idx_ram_cap,
                idx_page_bytes=self.spec.indexer_bytes_per_page_global,
            )
        else:
            self.backing = VirtualTierBacking()

        # Telemetry counters
        self._vram_hits: int = 0
        self._ram_hits: int = 0
        self._promotions: int = 0
        self._demotions: int = 0
        self._idx_promotions: int = 0
        self._idx_demotions: int = 0
        self._cow_splits: int = 0
        self._evictions: int = 0

    @property
    def page_tokens(self) -> int:
        return self.spec.page_tokens

    @property
    def vram_pages_cap(self) -> int:
        return self._vram_total_cap - len(self._vram_reserved_slots)

    @property
    def vram_total_cap(self) -> int:
        return self._vram_total_cap

    @property
    def ram_pages_cap(self) -> int:
        return self._ram_total_cap

    def register_ram_evictor(self, evictor: Callable[[int], int]) -> None:
        """Register callback(n_pages_needed) -> n_pages_freed invoked when Tier 2 RAM is full."""
        with self._lock:
            self._ram_evictors.append(evictor)

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    # ------------------------------------------------------------------
    # Internal slot management & hybrid LRU/LFU victim selection
    # ------------------------------------------------------------------
    def _ensure_ram_slot(self) -> int:
        if not self._ram_free:
            for evictor in self._ram_evictors:
                freed = evictor(64)
                if freed > 0 and self._ram_free:
                    break
        if not self._ram_free:
            raise OutOfKVMemoryError(
                f"Tier 2 RAM KV pool exhausted ({self._ram_total_cap} pages, "
                f"{self._ram_total_cap * self.page_tokens:,} tokens)"
            )
        return self._ram_free.pop()

    def _ensure_idx_vram_slot(self) -> Tuple[TierName, int]:
        if self._idx_vram_free:
            return "vram", self._idx_vram_free.pop()
        # Try demoting an unpinned cold indexer page to RAM
        for pid in list(self._idx_vram_pages.keys())[: self._eviction_scan_window]:
            entry = self._pages.get(pid)
            if entry is not None and entry.pin_count == 0 and entry.indexer_tier == "vram":
                if self._demote_indexer_unlocked(entry):
                    return "vram", self._idx_vram_free.pop()
        # Fallback: allocate directly in RAM
        if not self._idx_ram_free:
            raise OutOfKVMemoryError("Indexer RAM pool exhausted")
        return "ram", self._idx_ram_free.pop()

    def _demote_indexer_unlocked(self, entry: PageEntry) -> bool:
        if entry.indexer_tier != "vram" or entry.indexer_slot < 0:
            return False
        if not self._idx_ram_free:
            return False
        ram_slot = self._idx_ram_free.pop()
        vram_slot = entry.indexer_slot
        self.backing.copy_idx_vram_to_ram(vram_slot, ram_slot)
        self._idx_vram_pages.pop(entry.page_id, None)
        self._idx_vram_free.append(vram_slot)
        entry.indexer_tier = "ram"
        entry.indexer_slot = ram_slot
        self._idx_demotions += 1
        return True

    def _promote_indexer_unlocked(self, entry: PageEntry) -> bool:
        if entry.indexer_tier == "vram":
            self._idx_vram_pages.move_to_end(entry.page_id)
            return True
        if entry.indexer_slot < 0:
            return False
        if not self._idx_vram_free:
            # Make room by demoting oldest unpinned indexer entry
            evicted = False
            for pid in list(self._idx_vram_pages.keys())[: self._eviction_scan_window]:
                cand = self._pages.get(pid)
                if cand is not None and cand.pin_count == 0 and cand.page_id != entry.page_id:
                    if self._demote_indexer_unlocked(cand):
                        evicted = True
                        break
            if not evicted:
                return False
        vram_slot = self._idx_vram_free.pop()
        ram_slot = entry.indexer_slot
        self.backing.copy_idx_ram_to_vram(ram_slot, vram_slot)
        self._idx_ram_free.append(ram_slot)
        entry.indexer_tier = "vram"
        entry.indexer_slot = vram_slot
        self._idx_vram_pages[entry.page_id] = None
        self._idx_promotions += 1
        return True

    def _select_vram_victim_unlocked(self, exclude: Optional[Set[int]] = None) -> Optional[PageEntry]:
        """Select a cold unpinned VRAM page using O(1) windowed hybrid LRU/LFU scoring.

        Shared prefix pages (refcount > 1) and high-hit pages receive a heat bonus so hot
        shared system/repo prefixes stay resident in VRAM while cold private pages demote first.
        """
        if not self._vram_unpinned:
            return None
        best_entry: Optional[PageEntry] = None
        best_score: Optional[Tuple[int, float, int]] = None
        scanned = 0
        for pid in self._vram_unpinned:
            if exclude and pid in exclude:
                continue
            entry = self._pages[pid]
            if entry.pin_count > 0:
                continue
            # Lower score = better eviction victim:
            # 1) prefer unshared pages over heavily shared prefixes (unless all are shared)
            # 2) hybrid recency + log-frequency score
            shared_tier = 1 if entry.refcount > 1 else 0
            heat = entry.last_touch + self._lfu_weight * math.log1p(entry.hit_count) * 100.0
            score = (shared_tier, heat, entry.page_id)
            if best_score is None or score < best_score:
                best_score = score
                best_entry = entry
            scanned += 1
            if scanned >= self._eviction_scan_window:
                break
        return best_entry

    def _demote_page_unlocked(self, entry: PageEntry) -> bool:
        if entry.tier != "vram" or entry.pin_count > 0:
            return False
        ram_slot = self._ensure_ram_slot()
        vram_slot = entry.slot
        self.backing.copy_vram_to_ram(vram_slot, ram_slot)
        self._vram_unpinned.pop(entry.page_id, None)
        self._vram_free.append(vram_slot)
        entry.tier = "ram"
        entry.slot = ram_slot
        self._ram_pages[entry.page_id] = None
        self._demotions += 1
        return True

    def _ensure_vram_slot_unlocked(self, exclude: Optional[Set[int]] = None) -> int:
        if self._vram_free:
            return self._vram_free.pop()
        victim = self._select_vram_victim_unlocked(exclude=exclude)
        if victim is None:
            raise OutOfKVMemoryError(
                f"Tier 1 VRAM KV pool has no unpinned pages to demote "
                f"(pinned={len(self._vram_pinned)}, cap={self.vram_pages_cap})"
            )
        ok = self._demote_page_unlocked(victim)
        if not ok or not self._vram_free:
            raise OutOfKVMemoryError("Failed to demote cold VRAM page to Tier 2 RAM")
        return self._vram_free.pop()

    def _alloc_page_unlocked(self, n_tokens: int = 0, pin: bool = False) -> PageEntry:
        vram_slot = self._ensure_vram_slot_unlocked()
        idx_tier, idx_slot = self._ensure_idx_vram_slot()
        pid = self._next_page_id
        self._next_page_id += 1
        now = self._tick()
        entry = PageEntry(
            page_id=pid,
            tier="vram",
            slot=vram_slot,
            refcount=1,
            pin_count=1 if pin else 0,
            n_tokens=n_tokens,
            last_touch=now,
            hit_count=1,
            indexer_tier=idx_tier,
            indexer_slot=idx_slot,
        )
        self._pages[pid] = entry
        if pin:
            self._vram_pinned.add(pid)
        else:
            self._vram_unpinned[pid] = None
        if idx_tier == "vram":
            self._idx_vram_pages[pid] = None
        return entry

    def _free_page_unlocked(self, entry: PageEntry) -> None:
        pid = entry.page_id
        if entry.tier == "vram":
            self._vram_unpinned.pop(pid, None)
            self._vram_pinned.discard(pid)
            self._vram_free.append(entry.slot)
        else:
            self._ram_pages.pop(pid, None)
            self._ram_free.append(entry.slot)

        if entry.indexer_slot >= 0:
            if entry.indexer_tier == "vram":
                self._idx_vram_pages.pop(pid, None)
                self._idx_vram_free.append(entry.indexer_slot)
            else:
                self._idx_ram_free.append(entry.indexer_slot)
        del self._pages[pid]

    def _promote_page_unlocked(self, entry: PageEntry, pin: bool = False, promote_indexer: bool = True) -> bool:
        now = self._tick()
        entry.last_touch = now
        entry.hit_count += 1
        if promote_indexer and entry.indexer_tier == "ram":
            self._promote_indexer_unlocked(entry)

        if entry.tier == "vram":
            self._vram_hits += 1
            if pin:
                if entry.pin_count == 0:
                    self._vram_unpinned.pop(entry.page_id, None)
                    self._vram_pinned.add(entry.page_id)
                entry.pin_count += 1
            elif entry.pin_count == 0:
                self._vram_unpinned.move_to_end(entry.page_id)
            return False  # Already hot in VRAM

        # Page is in Tier 2 RAM -> promote into Tier 1 VRAM
        self._ram_hits += 1
        vram_slot = self._ensure_vram_slot_unlocked(exclude={entry.page_id})
        ram_slot = entry.slot
        self.backing.copy_ram_to_vram(ram_slot, vram_slot)
        self._ram_pages.pop(entry.page_id, None)
        self._ram_free.append(ram_slot)
        entry.tier = "vram"
        entry.slot = vram_slot
        if pin:
            entry.pin_count += 1
            self._vram_pinned.add(entry.page_id)
        else:
            self._vram_unpinned[entry.page_id] = None
        self._promotions += 1
        return True

    # ------------------------------------------------------------------
    # Public Page Refcounting & Pinning API (used by RadixPrefixCache & Scheduler)
    # ------------------------------------------------------------------
    def retain_pages(self, page_ids: Sequence[int]) -> None:
        """Increment reference counts on shared CoW pages."""
        with self._lock:
            now = self._tick()
            for pid in page_ids:
                entry = self._pages[pid]
                entry.refcount += 1
                entry.last_touch = now
                if entry.tier == "vram" and entry.pin_count == 0:
                    self._vram_unpinned.move_to_end(pid)

    def release_pages(self, page_ids: Sequence[int]) -> int:
        """Decrement reference counts; frees any page whose refcount drops to 0. Returns pages freed."""
        freed = 0
        with self._lock:
            for pid in page_ids:
                entry = self._pages.get(pid)
                if entry is None:
                    continue
                entry.refcount -= 1
                if entry.refcount <= 0:
                    if entry.pin_count > 0:
                        entry.pin_count = 0
                    self._free_page_unlocked(entry)
                    freed += 1
        return freed

    def pin_pages(self, page_ids: Sequence[int], promote_if_ram: bool = True) -> int:
        """Pin pages in Tier 1 VRAM for an active kernel step. Returns count promoted from RAM."""
        promoted = 0
        with self._lock:
            for pid in page_ids:
                entry = self._pages[pid]
                if entry.tier == "ram":
                    if not promote_if_ram:
                        raise RuntimeError(f"Cannot pin RAM page {pid} without promote_if_ram=True")
                    if self._promote_page_unlocked(entry, pin=True):
                        promoted += 1
                else:
                    if entry.pin_count == 0:
                        self._vram_unpinned.pop(pid, None)
                        self._vram_pinned.add(pid)
                    entry.pin_count += 1
                    entry.last_touch = self._tick()
                    entry.hit_count += 1
                    self._vram_hits += 1
        return promoted

    def unpin_pages(self, page_ids: Sequence[int]) -> None:
        with self._lock:
            for pid in page_ids:
                entry = self._pages.get(pid)
                if entry is None or entry.pin_count <= 0:
                    continue
                entry.pin_count -= 1
                if entry.pin_count == 0 and entry.tier == "vram":
                    self._vram_pinned.discard(pid)
                    self._vram_unpinned[pid] = None

    @contextmanager
    def pin_active(self, page_ids: Sequence[int]) -> Iterator[int]:
        """Context manager that pins pages in VRAM during a forward step and unpins afterward."""
        unique_ids = list(dict.fromkeys(page_ids))
        promoted = self.pin_pages(unique_ids, promote_if_ram=True)
        try:
            yield promoted
        finally:
            self.unpin_pages(unique_ids)

    def touch_pages(self, page_ids: Sequence[int]) -> None:
        with self._lock:
            now = self._tick()
            for pid in page_ids:
                entry = self._pages.get(pid)
                if entry is None:
                    continue
                entry.last_touch = now
                entry.hit_count += 1
                if entry.tier == "vram":
                    self._vram_hits += 1
                    if entry.pin_count == 0:
                        self._vram_unpinned.move_to_end(pid)
                else:
                    self._ram_hits += 1

    def get_page(self, page_id: int) -> Optional[PageEntry]:
        with self._lock:
            return self._pages.get(page_id)

    def demote_page(self, page_id: int, demote_indexer: bool = False) -> bool:
        with self._lock:
            entry = self._pages.get(page_id)
            if entry is None:
                return False
            moved = self._demote_page_unlocked(entry)
            if demote_indexer and entry.pin_count == 0:
                self._demote_indexer_unlocked(entry)
            return moved

    def promote_page(self, page_id: int, pin: bool = False, promote_indexer: bool = True) -> bool:
        with self._lock:
            entry = self._pages.get(page_id)
            if entry is None:
                return False
            return self._promote_page_unlocked(entry, pin=pin, promote_indexer=promote_indexer)

    # ------------------------------------------------------------------
    # Sequence Lifecycle, CoW Splitting, Sparse Promotion & Parking
    # ------------------------------------------------------------------
    def create_sequence(
        self,
        seq_id: int,
        shared_pages: Optional[Sequence[int]] = None,
        n_tokens: int = 0,
    ) -> List[int]:
        """Register a sequence, optionally attaching CoW shared prefix pages."""
        with self._lock:
            if seq_id in self._seq_tables:
                raise ValueError(f"Sequence {seq_id} already exists in PagedKVPool")
            pages = list(shared_pages) if shared_pages else []
            if pages:
                self.retain_pages(pages)
                # Ensure BF16 indexer keys for warm resumed sequence are resident in VRAM
                for pid in pages:
                    entry = self._pages[pid]
                    if entry.indexer_tier == "ram":
                        self._promote_indexer_unlocked(entry)
            self._seq_tables[seq_id] = pages
            self._seq_lens[seq_id] = int(n_tokens)
            self._active_seqs.add(seq_id)
            return list(pages)

    def fork_sequence(
        self,
        src_seq_id: int,
        dst_seq_id: int,
        up_to_tokens: Optional[int] = None,
    ) -> List[int]:
        """O(P) zero-copy Copy-on-Write fork of an existing sequence."""
        with self._lock:
            if src_seq_id not in self._seq_tables:
                raise KeyError(f"Source sequence {src_seq_id} not found")
            src_len = self._seq_lens[src_seq_id]
            n_tok = src_len if up_to_tokens is None else min(src_len, int(up_to_tokens))
            n_pages = (n_tok + self.page_tokens - 1) // self.page_tokens
            shared = self._seq_tables[src_seq_id][:n_pages]
            return self.create_sequence(dst_seq_id, shared_pages=shared, n_tokens=n_tok)

    def ensure_capacity_for_tokens(
        self,
        seq_id: int,
        target_tokens: int,
        pin_new: bool = False,
    ) -> List[int]:
        """Ensure seq_id owns writable pages covering target_tokens (handling CoW tail splits)."""
        with self._lock:
            if seq_id not in self._seq_tables:
                self.create_sequence(seq_id)
            if target_tokens > self.kv_cfg.max_context:
                raise ValueError(
                    f"target_tokens={target_tokens} exceeds max_context={self.kv_cfg.max_context}"
                )
            pages = self._seq_tables[seq_id]
            cur_len = self._seq_lens[seq_id]
            if target_tokens <= cur_len:
                return list(pages)

            # If appending into a partially-filled tail page that is shared (refcount > 1),
            # perform a Copy-on-Write split so we never mutate shared sibling prefixes!
            if cur_len > 0 and (cur_len % self.page_tokens) != 0 and pages:
                tail_pid = pages[-1]
                tail_entry = self._pages[tail_pid]
                if tail_entry.refcount > 1:
                    new_entry = self._alloc_page_unlocked(
                        n_tokens=cur_len % self.page_tokens,
                        pin=pin_new,
                    )
                    if tail_entry.tier == "vram":
                        self.backing.copy_vram_to_vram(tail_entry.slot, new_entry.slot)
                    else:
                        self.backing.copy_ram_to_vram(tail_entry.slot, new_entry.slot)
                    if tail_entry.indexer_slot >= 0 and new_entry.indexer_slot >= 0:
                        if tail_entry.indexer_tier == "vram" and new_entry.indexer_tier == "vram":
                            self.backing.copy_idx_vram_to_vram(tail_entry.indexer_slot, new_entry.indexer_slot)
                        elif tail_entry.indexer_tier == "ram" and new_entry.indexer_tier == "vram":
                            self.backing.copy_idx_ram_to_vram(tail_entry.indexer_slot, new_entry.indexer_slot)
                    tail_entry.refcount -= 1
                    pages[-1] = new_entry.page_id
                    self._cow_splits += 1
                elif tail_entry.tier == "ram":
                    # Writing new tokens into private tail page requires it in VRAM
                    self._promote_page_unlocked(tail_entry, pin=pin_new)

            needed_pages = (target_tokens + self.page_tokens - 1) // self.page_tokens
            while len(pages) < needed_pages:
                entry = self._alloc_page_unlocked(n_tokens=0, pin=pin_new)
                pages.append(entry.page_id)

            # Update filled token counts for modified/full pages
            full_pages = target_tokens // self.page_tokens
            rem = target_tokens % self.page_tokens
            start_page = cur_len // self.page_tokens
            for idx in range(start_page, len(pages)):
                e = self._pages[pages[idx]]
                if idx < full_pages:
                    e.n_tokens = self.page_tokens
                elif idx == full_pages and rem > 0:
                    e.n_tokens = rem

            self._seq_lens[seq_id] = target_tokens
            self._active_seqs.add(seq_id)
            return list(pages)

    def promote_sparse_cells(
        self,
        seq_id: int,
        selected_cells: Sequence[int] | np.ndarray,
        pin: bool = False,
    ) -> Dict[str, int]:
        """Sparse-aware on-demand promotion: promotes ONLY pages touched by selected QSA cells.

        For a resumed 300K-512K conversation, QSA Indexer selects top-2048 cells (512 blocks of 4).
        Instead of bulk-uploading all 4,800-8,000 pages from RAM to VRAM, this promotes only the
        unique pages covered by selected_cells, keeping the remaining cold pages in Tier 2 RAM.
        """
        with self._lock:
            if seq_id not in self._seq_tables:
                raise KeyError(f"Sequence {seq_id} not found")
            pages = self._seq_tables[seq_id]
            n_pages = len(pages)
            if isinstance(selected_cells, np.ndarray):
                cells_arr = selected_cells.ravel()
                logical_pages = np.unique(cells_arr // self.page_tokens).tolist()
            else:
                seen: Set[int] = set()
                logical_pages = []
                for c in selected_cells:
                    lp = int(c) // self.page_tokens
                    if lp not in seen:
                        seen.add(lp)
                        logical_pages.append(lp)

            promoted_ids: List[int] = []
            already_vram = 0
            promoted_count = 0
            for lp in logical_pages:
                if lp < 0 or lp >= n_pages:
                    continue
                pid = pages[lp]
                entry = self._pages[pid]
                was_ram = entry.tier == "ram"
                self._promote_page_unlocked(entry, pin=pin, promote_indexer=True)
                promoted_ids.append(pid)
                if was_ram:
                    promoted_count += 1
                else:
                    already_vram += 1

            return {
                "unique_pages_requested": len(promoted_ids),
                "pages_promoted_from_ram": promoted_count,
                "pages_already_in_vram": already_vram,
                "pages_kept_in_ram": sum(1 for pid in pages if self._pages[pid].tier == "ram"),
                "total_seq_pages": n_pages,
            }

    def prefetch_prefix_pages(self, page_ids: Sequence[int], max_promote: int = 128) -> int:
        """Promote up to `max_promote` tail pages of a cached prefix from RAM -> VRAM.

        Best-effort: stops early if VRAM has no free or evictable unpinned slots so active
        pinned sequences are never starved or OOMed.
        """
        if not page_ids or max_promote <= 0:
            return 0
        tail = list(page_ids)[-max_promote:]
        promoted = 0
        with self._lock:
            for pid in tail:
                entry = self._pages.get(int(pid))
                if entry is None:
                    continue
                if entry.tier == "vram":
                    entry.last_touch = self._tick()
                    entry.hit_count += 1
                    continue
                if not self._vram_free and not self._vram_unpinned:
                    break
                try:
                    if self._promote_page_unlocked(entry, pin=False, promote_indexer=True):
                        promoted += 1
                except OutOfKVMemoryError:
                    break
        return promoted

    def park_sequence(self, seq_id: int, demote_indexer: bool = True) -> Dict[str, int]:
        """Park a cold/idle conversation by demoting its unpinned VRAM KV & indexer pages to RAM."""
        with self._lock:
            if seq_id not in self._seq_tables:
                return {"kv_demoted": 0, "idx_demoted": 0}
            self._active_seqs.discard(seq_id)
            kv_demoted = 0
            idx_demoted = 0
            for pid in self._seq_tables[seq_id]:
                entry = self._pages.get(pid)
                if entry is None or entry.pin_count > 0:
                    continue
                # Only demote if not actively shared by another active sequence, or if forced
                if entry.tier == "vram":
                    if self._demote_page_unlocked(entry):
                        kv_demoted += 1
                if demote_indexer and entry.indexer_tier == "vram":
                    if self._demote_indexer_unlocked(entry):
                        idx_demoted += 1
            return {"kv_demoted": kv_demoted, "idx_demoted": idx_demoted}

    def free_sequence(self, seq_id: int) -> int:
        """Release all KV page references held by seq_id. Returns physical pages freed."""
        with self._lock:
            pages = self._seq_tables.pop(seq_id, None)
            self._seq_lens.pop(seq_id, None)
            self._active_seqs.discard(seq_id)
            if not pages:
                return 0
            return self.release_pages(pages)

    def get_sequence_pages(self, seq_id: int) -> List[int]:
        with self._lock:
            return list(self._seq_tables.get(seq_id, ()))

    def get_sequence_len(self, seq_id: int) -> int:
        with self._lock:
            return self._seq_lens.get(seq_id, 0)

    def get_vram_page_table(self, seq_id: int) -> np.ndarray:
        """Return int32 array of physical VRAM slot indices per logical page (-1 if currently in RAM)."""
        with self._lock:
            pages = self._seq_tables.get(seq_id, ())
            out = np.full(len(pages), -1, dtype=np.int32)
            for i, pid in enumerate(pages):
                e = self._pages[pid]
                if e.tier == "vram":
                    out[i] = e.slot
            return out

    def get_batch_page_tables(
        self,
        seq_ids: Sequence[int],
        pad_rows: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build [B_pad, max_pages] int32 VRAM slot table and [B_pad] int32 kv_lens for StepControl."""
        with self._lock:
            n_rows = max(len(seq_ids), pad_rows or len(seq_ids))
            max_pages = max((len(self._seq_tables.get(s, ())) for s in seq_ids), default=1)
            max_pages = max(max_pages, 1)
            tables = np.full((n_rows, max_pages), -1, dtype=np.int32)
            lens = np.zeros(n_rows, dtype=np.int32)
            for row, sid in enumerate(seq_ids):
                pages = self._seq_tables.get(sid, ())
                lens[row] = self._seq_lens.get(sid, 0)
                for col, pid in enumerate(pages):
                    e = self._pages[pid]
                    if e.tier == "vram":
                        tables[row, col] = e.slot
            return tables, lens

    def write_page_data(self, page_id: int, kv_bytes: np.ndarray, idx_bytes: Optional[np.ndarray] = None) -> None:
        """Write real byte payloads into backing storage (CPU/test verification helper)."""
        with self._lock:
            entry = self._pages[page_id]
            self.backing.write_kv(entry.tier, entry.slot, kv_bytes)
            if idx_bytes is not None and entry.indexer_slot >= 0:
                self.backing.write_indexer(entry.indexer_tier, entry.indexer_slot, idx_bytes)

    def read_page_data(self, page_id: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Read real byte payloads from backing storage (CPU/test verification helper)."""
        with self._lock:
            entry = self._pages[page_id]
            kv = self.backing.read_kv(entry.tier, entry.slot)
            idx = self.backing.read_indexer(entry.indexer_tier, entry.indexer_slot) if entry.indexer_slot >= 0 else None
            return kv, idx

    # ------------------------------------------------------------------
    # Elastic VRAM Shrink / Restore (for Elastic Vision Encoder)
    # ------------------------------------------------------------------
    def shrink_vram_by_bytes(self, n_bytes_per_card: int) -> int:
        """Reclaim up to n_bytes_per_card of Tier 1 VRAM by demoting cold KV pages to Tier 2 RAM.

        Returns actual bytes per card reserved (multiple of bytes_per_page_per_card).
        """
        with self._lock:
            if n_bytes_per_card <= 0:
                return 0
            pages_needed = math.ceil(n_bytes_per_card / self.spec.bytes_per_page_per_card)
            acquired: List[int] = []
            while len(acquired) < pages_needed:
                if self._vram_free:
                    acquired.append(self._vram_free.pop())
                    continue
                victim = self._select_vram_victim_unlocked()
                if victim is None:
                    break
                if not self._demote_page_unlocked(victim):
                    break
                acquired.append(self._vram_free.pop())
            self._vram_reserved_slots.extend(acquired)
            return len(acquired) * self.spec.bytes_per_page_per_card

    def restore_vram(self, n_bytes_per_card: Optional[int] = None) -> int:
        """Return previously lent elastic VRAM slots back to the Tier 1 KV pool.

        If n_bytes_per_card is None, restores ALL reserved slots. Returns bytes per card restored.
        """
        with self._lock:
            if not self._vram_reserved_slots:
                return 0
            if n_bytes_per_card is None:
                count = len(self._vram_reserved_slots)
            else:
                count = min(
                    len(self._vram_reserved_slots),
                    math.ceil(n_bytes_per_card / self.spec.bytes_per_page_per_card),
                )
            for _ in range(count):
                self._vram_free.append(self._vram_reserved_slots.pop())
            return count * self.spec.bytes_per_page_per_card

    # ------------------------------------------------------------------
    # Telemetry & Invariant Verification
    # ------------------------------------------------------------------
    def telemetry(self) -> Dict[str, Any]:
        with self._lock:
            vram_used = len(self._vram_unpinned) + len(self._vram_pinned)
            ram_used = len(self._ram_pages)
            vram_cap = self.vram_pages_cap
            ram_cap = self._ram_total_cap
            total_phys_pages = vram_used + ram_used
            total_logical_pages = sum(len(p) for p in self._seq_tables.values())
            total_logical_tokens = sum(self._seq_lens.values())
            # Also count refcounts across all pages for dedup ratio (includes radix-held pages)
            total_refs = sum(e.refcount for e in self._pages.values())
            dedup_ratio = (
                (total_logical_pages / total_phys_pages)
                if total_phys_pages > 0 and total_logical_pages > 0
                else (total_refs / total_phys_pages if total_phys_pages > 0 else 1.0)
            )
            accesses = self._vram_hits + self._ram_hits
            vram_hit_rate = (self._vram_hits / accesses) if accesses > 0 else 1.0
            idx_vram_pages = len(self._idx_vram_pages)
            idx_ram_pages = sum(1 for e in self._pages.values() if e.indexer_tier == "ram")
            return {
                "codec": self.spec.codec,
                "tp_size": self.tp_size,
                "page_tokens": self.page_tokens,
                "bytes_per_token_per_card": self.spec.bytes_per_token_per_card,
                "bytes_per_page_per_card": self.spec.bytes_per_page_per_card,
                "vram_pages_used": vram_used,
                "vram_pages_cap": vram_cap,
                "vram_pages_reserved": len(self._vram_reserved_slots),
                "vram_tokens_used": vram_used * self.page_tokens,
                "vram_tokens_cap": vram_cap * self.page_tokens,
                "vram_reserved_bytes_per_card": len(self._vram_reserved_slots) * self.spec.bytes_per_page_per_card,
                "ram_pages_used": ram_used,
                "ram_pages_cap": ram_cap,
                "ram_tokens_used": ram_used * self.page_tokens,
                "ram_tokens_cap": ram_cap * self.page_tokens,
                "indexer_vram_pages": idx_vram_pages,
                "indexer_ram_pages": idx_ram_pages,
                "indexer_vram_bytes_per_card": idx_vram_pages * self.spec.indexer_bytes_per_page_per_card,
                "total_logical_tokens": total_logical_tokens,
                "total_physical_tokens": total_phys_pages * self.page_tokens,
                "prefix_dedup_ratio": round(dedup_ratio, 4),
                "vram_hits": self._vram_hits,
                "ram_hits": self._ram_hits,
                "vram_hit_rate": round(vram_hit_rate, 4),
                "promotions": self._promotions,
                "demotions": self._demotions,
                "indexer_promotions": self._idx_promotions,
                "indexer_demotions": self._idx_demotions,
                "cow_splits": self._cow_splits,
                "evictions": self._evictions,
                "active_seqs": len(self._active_seqs),
                "total_seqs": len(self._seq_tables),
            }

    def verify_invariants(self) -> None:
        """Assert zero slot leaks, valid refcounts, and tier disjointness."""
        with self._lock:
            vram_used = len(self._vram_unpinned) + len(self._vram_pinned)
            ram_used = len(self._ram_pages)
            assert len(self._vram_free) + vram_used + len(self._vram_reserved_slots) == self._vram_total_cap, (
                f"VRAM slot leak: free={len(self._vram_free)} used={vram_used} "
                f"reserved={len(self._vram_reserved_slots)} != cap={self._vram_total_cap}"
            )
            assert len(self._ram_free) + ram_used == self._ram_total_cap, (
                f"RAM slot leak: free={len(self._ram_free)} used={ram_used} != cap={self._ram_total_cap}"
            )
            assert vram_used + ram_used == len(self._pages), "Page directory mismatch"
            assert self._vram_pinned.isdisjoint(self._vram_unpinned.keys()), "Pinned/unpinned overlap"

            vram_slots_seen: Set[int] = set(self._vram_free) | set(self._vram_reserved_slots)
            ram_slots_seen: Set[int] = set(self._ram_free)
            for pid, e in self._pages.items():
                assert e.refcount >= 1, f"Page {pid} has invalid refcount={e.refcount}"
                assert e.pin_count >= 0, f"Page {pid} has negative pin_count={e.pin_count}"
                if e.tier == "vram":
                    assert e.slot not in vram_slots_seen, f"Duplicate VRAM slot {e.slot}"
                    vram_slots_seen.add(e.slot)
                    if e.pin_count > 0:
                        assert pid in self._vram_pinned
                    else:
                        assert pid in self._vram_unpinned
                else:
                    assert e.pin_count == 0, f"RAM page {pid} must not be pinned"
                    assert e.slot not in ram_slots_seen, f"Duplicate RAM slot {e.slot}"
                    ram_slots_seen.add(e.slot)

            # Every sequence page must exist and refcount >= number of sequence references
            seq_ref_counts: Dict[int, int] = {}
            for sid, plist in self._seq_tables.items():
                for pid in plist:
                    assert pid in self._pages, f"Seq {sid} references freed page {pid}"
                    seq_ref_counts[pid] = seq_ref_counts.get(pid, 0) + 1
            for pid, cnt in seq_ref_counts.items():
                assert self._pages[pid].refcount >= cnt, (
                    f"Page {pid} refcount {self._pages[pid].refcount} < sequence refs {cnt}"
                )

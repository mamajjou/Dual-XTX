"""Radix Prefix Cache with Hybrid GDN + PLE + DFlash2 Recurrent State Checkpointing.

Crucial Hybrid-Architecture Invariant for Qwen3.8-Flash-Next:
  - 12 QSA layers store paged KV blocks in PagedKVPool.
  - 36 GDN layers hold recurrent state (36 x 48 x 128 x 128) + conv (36 x 10240 x 3).
  - Layer 1 PLE holds dilated conv history (9 x 10240).
  - Optional DFlash2 drafter holds ring-buffer tap history.

  Because GDN and PLE states cannot be rolled backward from position N to M < N,
  `match_prefix(tokens)` ALWAYS returns the longest matched prefix that possesses a
  LIVE, VALID `RecurrentCheckpoint` in `CheckpointPool`, plus the exact suffix tokens
  remaining to prefill. Prefix reuse NEVER leaves GDN/PLE state out of sync with QSA KV.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import threading
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from flash_next.config import KVPoolConfig, ModelConfig
from flash_next.kv.paged_pool import PagedKVPool


BoundaryKind = Literal["turn", "tool_result", "stride", "system", "manual"]
StateDtype = Literal["fp32", "fp16"]


def estimate_checkpoint_bytes(
    model_cfg: ModelConfig,
    dtype: StateDtype = "fp32",
    dflash2_ring_bytes: int = 0,
) -> int:
    """Exact byte footprint of one GDN (36x48x128x128) + conv + PLE (9x10240) + DFlash2 checkpoint."""
    elem_bytes = 4 if dtype == "fp32" else 2
    gdn_state = model_cfg.n_gdn_layers * model_cfg.ssm_v_heads * model_cfg.ssm_state_size * model_cfg.ssm_state_size
    gdn_conv = model_cfg.n_gdn_layers * model_cfg.ssm_conv_channels * max(1, model_cfg.ssm_d_conv - 1)
    ple_hist = model_cfg.ple_hist_rows * model_cfg.ssm_conv_channels
    return (gdn_state + gdn_conv + ple_hist) * elem_bytes + int(dflash2_ring_bytes)


@dataclass
class RecurrentCheckpoint:
    """Snapshot of hybrid recurrent states (GDN + conv + PLE + optional DFlash2 ring) at exact `pos`."""
    pos: int
    dtype: StateDtype = "fp32"
    boundary_kind: BoundaryKind = "turn"
    nbytes: int = 0
    gdn_state: Optional[np.ndarray] = None      # [36, 48, 128, 128] (or scaled in CPU tests)
    gdn_conv: Optional[np.ndarray] = None       # [36, 10240, 3]
    ple_hist: Optional[np.ndarray] = None       # [9, 10240]
    dflash2_ring: Optional[np.ndarray] = None   # optional drafter ring snapshot
    state_tag: Optional[str] = None             # lightweight verification token for simulation/mock runs
    checkpoint_id: int = 0
    last_touch: int = 0
    hit_count: int = 0
    pin_count: int = 0

    @classmethod
    def create(
        cls,
        pos: int,
        model_cfg: Optional[ModelConfig] = None,
        dtype: StateDtype = "fp32",
        boundary_kind: BoundaryKind = "turn",
        *,
        gdn_state: Optional[np.ndarray] = None,
        gdn_conv: Optional[np.ndarray] = None,
        ple_hist: Optional[np.ndarray] = None,
        dflash2_ring: Optional[np.ndarray] = None,
        nbytes_override: Optional[int] = None,
        state_tag: Optional[str] = None,
    ) -> "RecurrentCheckpoint":
        if nbytes_override is not None:
            nbytes = int(nbytes_override)
        elif any(arr is not None for arr in (gdn_state, gdn_conv, ple_hist, dflash2_ring)):
            real_bytes = sum(
                arr.nbytes for arr in (gdn_state, gdn_conv, ple_hist, dflash2_ring) if arr is not None
            )
            nbytes = real_bytes
        else:
            cfg = model_cfg or ModelConfig()
            nbytes = estimate_checkpoint_bytes(cfg, dtype=dtype)
        return cls(
            pos=int(pos),
            dtype=dtype,
            boundary_kind=boundary_kind,
            nbytes=nbytes,
            gdn_state=gdn_state,
            gdn_conv=gdn_conv,
            ple_hist=ple_hist,
            dflash2_ring=dflash2_ring,
            state_tag=state_tag,
        )

    def clone_arrays(self) -> "RecurrentCheckpoint":
        return RecurrentCheckpoint(
            pos=self.pos,
            dtype=self.dtype,
            boundary_kind=self.boundary_kind,
            nbytes=self.nbytes,
            gdn_state=None if self.gdn_state is None else self.gdn_state.copy(),
            gdn_conv=None if self.gdn_conv is None else self.gdn_conv.copy(),
            ple_hist=None if self.ple_hist is None else self.ple_hist.copy(),
            dflash2_ring=None if self.dflash2_ring is None else self.dflash2_ring.copy(),
            state_tag=self.state_tag,
            checkpoint_id=self.checkpoint_id,
            last_touch=self.last_touch,
            hit_count=self.hit_count,
            pin_count=0,
        )


class CheckpointPool:
    """Bounded host RAM pool for GDN+PLE+DFlash2 checkpoints with LRU eviction."""

    def __init__(
        self,
        max_bytes: Optional[int] = None,
        kv_cfg: Optional[KVPoolConfig] = None,
    ) -> None:
        cfg = kv_cfg or KVPoolConfig()
        self.max_bytes = int(max_bytes if max_bytes is not None else cfg.checkpoint_ram_gib * (1024 ** 3))
        self._lock = threading.RLock()
        self._next_id = 1
        self._clock = 0
        self._used_bytes = 0
        self._entries: "OrderedDict[int, RecurrentCheckpoint]" = OrderedDict()
        self._on_evict_hooks: List[Callable[[int], None]] = []
        self._hits = 0
        self._evictions = 0

    def register_evict_hook(self, hook: Callable[[int], None]) -> None:
        with self._lock:
            self._on_evict_hooks.append(hook)

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def put(self, checkpoint: RecurrentCheckpoint) -> int:
        """Store a checkpoint, evicting LRU unpinned checkpoints if needed to respect max_bytes."""
        with self._lock:
            if checkpoint.nbytes > self.max_bytes:
                raise MemoryError(
                    f"Single checkpoint ({checkpoint.nbytes:,} B) exceeds CheckpointPool budget ({self.max_bytes:,} B)"
                )
            evicted_ids: List[int] = []
            while self._used_bytes + checkpoint.nbytes > self.max_bytes:
                victim_id = self._find_lru_unpinned_unlocked()
                if victim_id is None:
                    raise MemoryError(
                        f"CheckpointPool exhausted ({self._used_bytes:,}/{self.max_bytes:,} B) with all entries pinned"
                    )
                victim = self._entries.pop(victim_id)
                self._used_bytes -= victim.nbytes
                self._evictions += 1
                evicted_ids.append(victim_id)

            cid = self._next_id
            self._next_id += 1
            checkpoint.checkpoint_id = cid
            checkpoint.last_touch = self._tick()
            self._entries[cid] = checkpoint
            self._used_bytes += checkpoint.nbytes

        for eid in evicted_ids:
            for hook in self._on_evict_hooks:
                hook(eid)
        return cid

    def _find_lru_unpinned_unlocked(self) -> Optional[int]:
        for cid, ckpt in self._entries.items():
            if ckpt.pin_count == 0:
                return cid
        return None

    def get(self, checkpoint_id: int, touch: bool = True) -> Optional[RecurrentCheckpoint]:
        with self._lock:
            ckpt = self._entries.get(checkpoint_id)
            if ckpt is None:
                return None
            if touch:
                ckpt.last_touch = self._tick()
                ckpt.hit_count += 1
                self._hits += 1
                self._entries.move_to_end(checkpoint_id)
            return ckpt

    def remove(self, checkpoint_id: int) -> bool:
        with self._lock:
            ckpt = self._entries.pop(checkpoint_id, None)
            if ckpt is None:
                return False
            self._used_bytes -= ckpt.nbytes
            return True

    def pin(self, checkpoint_id: int) -> bool:
        with self._lock:
            ckpt = self._entries.get(checkpoint_id)
            if ckpt is None:
                return False
            ckpt.pin_count += 1
            return True

    def unpin(self, checkpoint_id: int) -> None:
        with self._lock:
            ckpt = self._entries.get(checkpoint_id)
            if ckpt is not None and ckpt.pin_count > 0:
                ckpt.pin_count -= 1

    def clear(self) -> None:
        with self._lock:
            ids = list(self._entries.keys())
            self._entries.clear()
            self._used_bytes = 0
        for cid in ids:
            for hook in self._on_evict_hooks:
                hook(cid)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "count": len(self._entries),
                "used_bytes": self._used_bytes,
                "max_bytes": self.max_bytes,
                "utilization": round(self._used_bytes / self.max_bytes, 4) if self.max_bytes > 0 else 0.0,
                "hits": self._hits,
                "evictions": self._evictions,
            }


@dataclass
class _RadixNode:
    """Internal node in the page-aligned + exact-tail Radix tree.

    Invariant: Every non-root node's `tokens` slice lies strictly within ONE logical KV page
    (`depth_start // page_tokens == (depth_end - 1) // page_tokens`) and owns exactly ONE
    reference to `page_id` in `PagedKVPool`.
    """
    node_id: int
    parent: Optional["_RadixNode"]
    depth_start: int
    tokens: Tuple[int, ...]
    page_id: int                             # 0 for root; valid PagedKVPool page_id for all non-root nodes
    children: Dict[int, "_RadixNode"] = field(default_factory=dict)  # keyed by first token of child edge
    checkpoint_id: Optional[int] = None
    last_touch: int = 0
    hit_count: int = 0

    @property
    def depth_end(self) -> int:
        return self.depth_start + len(self.tokens)

    @property
    def logical_page_idx(self) -> int:
        return self.depth_start // 64 if self.depth_start >= 0 else -1

    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass
class PrefixMatchResult:
    """Result of RadixPrefixCache.match_prefix(tokens)."""
    matched_tokens: int                      # Longest prefix with a LIVE GDN+PLE checkpoint!
    longest_kv_matched_tokens: int           # Longest KV-only match (always >= matched_tokens)
    page_ids: List[int]                      # Ordered PagedKVPool page IDs covering [0, matched_tokens)
    checkpoint: Optional[RecurrentCheckpoint]
    suffix_tokens: List[int]                 # Exact tokens remaining to prefill: tokens[matched_tokens:]
    node_id: Optional[int] = None


class RadixPrefixCache:
    """Radix Prefix Tree integrated with PagedKVPool CoW refcounting and GDN+PLE Checkpoints."""

    def __init__(
        self,
        kv_pool: PagedKVPool,
        checkpoint_pool: Optional[CheckpointPool] = None,
        kv_cfg: Optional[KVPoolConfig] = None,
        model_cfg: Optional[ModelConfig] = None,
        *,
        register_ram_evictor: bool = True,
    ) -> None:
        self.kv_pool = kv_pool
        self.kv_cfg = kv_cfg or kv_pool.kv_cfg
        self.model_cfg = model_cfg or kv_pool.model_cfg
        self.page_tokens = kv_pool.page_tokens
        self.checkpoint_pool = checkpoint_pool or CheckpointPool(kv_cfg=self.kv_cfg)
        self._lock = threading.RLock()

        self._next_node_id = 1
        self._clock = 0
        self._root = _RadixNode(node_id=0, parent=None, depth_start=0, tokens=(), page_id=0)
        self._nodes_by_id: Dict[int, _RadixNode] = {0: self._root}
        self._ckpt_to_node: Dict[int, int] = {}
        self._leaves: "OrderedDict[int, _RadixNode]" = OrderedDict()

        # Telemetry
        self._lookups = 0
        self._hits = 0
        self._matched_tokens_total = 0
        self._requested_tokens_total = 0
        self._evicted_nodes = 0

        self.checkpoint_pool.register_evict_hook(self._on_checkpoint_evicted)
        if register_ram_evictor:
            self.kv_pool.register_ram_evictor(self.evict_lru_pages)

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _on_checkpoint_evicted(self, checkpoint_id: int) -> None:
        with self._lock:
            nid = self._ckpt_to_node.pop(checkpoint_id, None)
            if nid is not None:
                node = self._nodes_by_id.get(nid)
                if node is not None and node.checkpoint_id == checkpoint_id:
                    node.checkpoint_id = None

    def should_checkpoint(
        self,
        pos: int,
        prev_checkpoint_pos: int,
        *,
        is_turn_boundary: bool = False,
        is_tool_result: bool = False,
    ) -> Optional[BoundaryKind]:
        """Policy deciding whether to snapshot GDN+PLE recurrent state at `pos`."""
        if pos <= 0 or pos <= prev_checkpoint_pos:
            return None
        min_ckpt = int(getattr(self.kv_cfg, "min_checkpoint_tokens", 0) or 0)
        if min_ckpt > 0 and pos < min_ckpt and not is_tool_result:
            return None
        if is_tool_result:
            return "tool_result"
        if is_turn_boundary:
            return "turn"
        if (pos - prev_checkpoint_pos) >= self.kv_cfg.checkpoint_stride_tokens:
            return "stride"
        return None

    # ------------------------------------------------------------------
    # Internal node split / attach / remove helpers
    # ------------------------------------------------------------------
    def _split_edge_unlocked(self, node: _RadixNode, split_len: int) -> _RadixNode:
        """Split `node` after `split_len` tokens (`0 < split_len < len(node.tokens)`).

        Both upper (`mid`) and lower (`node`) retain 1 reference to `node.page_id` so CoW
        refcounting remains exact (causal attention ensures prefix [0..split_len) is valid).
        """
        parent = node.parent
        assert parent is not None
        first_tok = node.tokens[0]
        prefix_toks = node.tokens[:split_len]
        suffix_toks = node.tokens[split_len:]

        # Retain one additional ref in PagedKVPool for the newly created mid node
        self.kv_pool.retain_pages([node.page_id])

        mid_id = self._next_node_id
        self._next_node_id += 1
        mid = _RadixNode(
            node_id=mid_id,
            parent=parent,
            depth_start=node.depth_start,
            tokens=prefix_toks,
            page_id=node.page_id,
            last_touch=node.last_touch,
            hit_count=node.hit_count,
        )
        parent.children[first_tok] = mid

        node.parent = mid
        node.depth_start = mid.depth_end
        node.tokens = suffix_toks
        mid.children[suffix_toks[0]] = node

        self._nodes_by_id[mid_id] = mid
        # mid has a child so it is NOT a leaf; node keeps its leaf status if it was a leaf
        return mid

    def _add_child_unlocked(
        self,
        parent: _RadixNode,
        depth_start: int,
        chunk: Tuple[int, ...],
        page_id: int,
    ) -> _RadixNode:
        self.kv_pool.retain_pages([page_id])
        nid = self._next_node_id
        self._next_node_id += 1
        now = self._tick()
        child = _RadixNode(
            node_id=nid,
            parent=parent,
            depth_start=depth_start,
            tokens=chunk,
            page_id=page_id,
            last_touch=now,
            hit_count=1,
        )
        was_leaf = parent.is_leaf() and parent.node_id != 0
        parent.children[chunk[0]] = child
        if was_leaf:
            self._leaves.pop(parent.node_id, None)
        self._nodes_by_id[nid] = child
        self._leaves[nid] = child
        return child

    def _split_into_page_bounded_chunks(self, tokens: Sequence[int]) -> List[Tuple[int, int, Tuple[int, ...]]]:
        """Partition tokens into (depth_start, logical_page_idx, chunk_tuple) strictly inside 64-tok pages."""
        P = self.page_tokens
        out: List[Tuple[int, int, Tuple[int, ...]]] = []
        n = len(tokens)
        pos = 0
        while pos < n:
            end = min(n, ((pos // P) + 1) * P)
            out.append((pos, pos // P, tuple(tokens[pos:end])))
            pos = end
        return out

    # ------------------------------------------------------------------
    # Public Insert & Match API
    # ------------------------------------------------------------------
    def insert_prefix(
        self,
        tokens: Sequence[int],
        page_ids: Sequence[int],
        checkpoint: Optional[RecurrentCheckpoint] = None,
    ) -> int:
        """Insert a token prefix + its KV pages into the Radix tree, optionally attaching a checkpoint.

        `page_ids` must have length >= ceil(len(tokens) / page_tokens).
        If `checkpoint` is provided, its `pos` must equal `len(tokens)` (or defaults to `len(tokens)`).
        Returns the terminal node_id.
        """
        n = len(tokens)
        if n == 0:
            return 0
        expected_pages = (n + self.page_tokens - 1) // self.page_tokens
        if len(page_ids) < expected_pages:
            raise ValueError(f"Expected >= {expected_pages} page_ids for {n} tokens, got {len(page_ids)}")
        if checkpoint is not None and checkpoint.pos != n:
            raise ValueError(f"Checkpoint pos={checkpoint.pos} does not match inserted prefix len={n}")

        chunks = self._split_into_page_bounded_chunks(tokens)

        with self._lock:
            now = self._tick()
            cur = self._root
            for chunk_start, lp_idx, chunk_toks in chunks:
                pid = int(page_ids[lp_idx])
                offset = 0
                c_len = len(chunk_toks)
                while offset < c_len:
                    rem = chunk_toks[offset:]
                    child = cur.children.get(rem[0])
                    if child is None:
                        cur = self._add_child_unlocked(cur, chunk_start + offset, rem, pid)
                        offset = c_len
                        break
                    # Compute common prefix length between child.tokens and rem
                    et = child.tokens
                    max_cmp = min(len(et), len(rem))
                    if et[:max_cmp] == rem[:max_cmp]:
                        lcp = max_cmp
                    else:
                        lcp = 0
                        while lcp < max_cmp and et[lcp] == rem[lcp]:
                            lcp += 1
                    if lcp < len(et):
                        child = self._split_edge_unlocked(child, lcp)
                    child.last_touch = now
                    child.hit_count += 1
                    if child.node_id in self._leaves:
                        self._leaves.move_to_end(child.node_id)
                    cur = child
                    offset += lcp

            if checkpoint is not None:
                # Replace any previous checkpoint on this node cleanly
                if cur.checkpoint_id is not None:
                    old_cid = cur.checkpoint_id
                    self._ckpt_to_node.pop(old_cid, None)
                    self.checkpoint_pool.remove(old_cid)
                cid = self.checkpoint_pool.put(checkpoint)
                cur.checkpoint_id = cid
                self._ckpt_to_node[cid] = cur.node_id
            return cur.node_id

    def match_prefix(self, tokens: Sequence[int]) -> PrefixMatchResult:
        """Find the longest matched prefix WITH A LIVE GDN+PLE CHECKPOINT.

        Never returns uncheckpointed KV beyond the deepest live RecurrentCheckpoint.
        """
        n = len(tokens)
        with self._lock:
            self._lookups += 1
            self._requested_tokens_total += n
            if n == 0:
                return PrefixMatchResult(
                    matched_tokens=0,
                    longest_kv_matched_tokens=0,
                    page_ids=[],
                    checkpoint=None,
                    suffix_tokens=[],
                    node_id=0,
                )

            now = self._tick()
            P = self.page_tokens
            cur = self._root
            pos = 0
            logical_to_phys: Dict[int, int] = {}
            visited_nodes: List[_RadixNode] = []

            best_node: Optional[_RadixNode] = None
            best_ckpt: Optional[RecurrentCheckpoint] = None
            best_pages_snapshot: Dict[int, int] = {}

            while pos < n:
                child = cur.children.get(tokens[pos])
                if child is None:
                    break
                et = child.tokens
                e_len = len(et)
                rem_len = n - pos
                max_cmp = min(e_len, rem_len)
                # Fast tuple slice check for full edge match (hot path for 64-token pages!)
                tok_slice = tuple(tokens[pos : pos + max_cmp])
                if tok_slice == et[:max_cmp]:
                    lcp = max_cmp
                else:
                    lcp = 0
                    while lcp < max_cmp and et[lcp] == tok_slice[lcp]:
                        lcp += 1

                if lcp == 0:
                    break

                pos += lcp
                lp_idx = child.depth_start // P
                logical_to_phys[lp_idx] = child.page_id
                child.last_touch = now
                child.hit_count += 1
                visited_nodes.append(child)

                if lcp < e_len:
                    # Stopped mid-edge: cannot have a checkpoint here; terminate walk
                    break

                # Exact node endpoint reached! Check if this node holds a LIVE checkpoint.
                if child.checkpoint_id is not None:
                    ckpt = self.checkpoint_pool.get(child.checkpoint_id, touch=True)
                    if ckpt is not None:
                        best_node = child
                        best_ckpt = ckpt
                        best_pages_snapshot = dict(logical_to_phys)
                    else:
                        child.checkpoint_id = None
                cur = child

            # Refresh leaf LRU order for matched path
            for nd in visited_nodes:
                if nd.node_id in self._leaves:
                    self._leaves.move_to_end(nd.node_id)

            kv_matched = pos
            if best_node is None or best_ckpt is None:
                return PrefixMatchResult(
                    matched_tokens=0,
                    longest_kv_matched_tokens=kv_matched,
                    page_ids=[],
                    checkpoint=None,
                    suffix_tokens=list(tokens),
                    node_id=0,
                )

            matched_len = best_node.depth_end
            n_pages = (matched_len + P - 1) // P
            ordered_pages = [best_pages_snapshot[i] for i in range(n_pages)]
            self.kv_pool.touch_pages(ordered_pages)

            self._hits += 1
            self._matched_tokens_total += matched_len
            return PrefixMatchResult(
                matched_tokens=matched_len,
                longest_kv_matched_tokens=kv_matched,
                page_ids=ordered_pages,
                checkpoint=best_ckpt,
                suffix_tokens=list(tokens[matched_len:]),
                node_id=best_node.node_id,
            )

    # ------------------------------------------------------------------
    # Eviction & Cleanup
    # ------------------------------------------------------------------
    def _remove_leaf_unlocked(self, leaf: _RadixNode) -> int:
        """Delete one leaf node, freeing its checkpoint and releasing its PagedKVPool ref."""
        assert leaf.node_id != 0 and leaf.is_leaf()
        parent = leaf.parent
        assert parent is not None
        first_tok = leaf.tokens[0]
        parent.children.pop(first_tok, None)
        self._leaves.pop(leaf.node_id, None)
        self._nodes_by_id.pop(leaf.node_id, None)
        if leaf.checkpoint_id is not None:
            cid = leaf.checkpoint_id
            self._ckpt_to_node.pop(cid, None)
            self.checkpoint_pool.remove(cid)
            leaf.checkpoint_id = None
        freed_pages = self.kv_pool.release_pages([leaf.page_id])
        self._evicted_nodes += 1
        if parent.node_id != 0 and parent.is_leaf():
            self._leaves[parent.node_id] = parent
        return freed_pages

    def evict_lru_pages(self, n_pages_needed: int) -> int:
        """Evict LRU unpinned leaves from the Radix tree until >= n_pages_needed physical pages are freed."""
        freed_total = 0
        with self._lock:
            while freed_total < n_pages_needed and self._leaves:
                victim: Optional[_RadixNode] = None
                for nid, leaf in self._leaves.items():
                    entry = self.kv_pool.get_page(leaf.page_id)
                    # Do not evict leaf whose page is currently pinned in an active GPU step
                    if entry is not None and entry.pin_count > 0:
                        continue
                    victim = leaf
                    break
                if victim is None:
                    break
                freed_total += self._remove_leaf_unlocked(victim)
        return freed_total

    def prune_dead_branches(self) -> int:
        """Remove leaf branches that carry no live checkpoint (unreachable for hybrid GDN+PLE reuse)."""
        pruned = 0
        with self._lock:
            changed = True
            while changed:
                changed = False
                for nid, leaf in list(self._leaves.items()):
                    if leaf.checkpoint_id is None:
                        entry = self.kv_pool.get_page(leaf.page_id)
                        if entry is not None and entry.pin_count > 0:
                            continue
                        self._remove_leaf_unlocked(leaf)
                        pruned += 1
                        changed = True
        return pruned

    def clear(self) -> int:
        """Release all cached prefixes and checkpoints cleanly."""
        freed = 0
        with self._lock:
            while self._leaves:
                _, leaf = next(iter(self._leaves.items()))
                freed += self._remove_leaf_unlocked(leaf)
        self.checkpoint_pool.clear()
        return freed

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            hit_rate = (self._hits / self._lookups) if self._lookups > 0 else 0.0
            token_reuse_rate = (
                (self._matched_tokens_total / self._requested_tokens_total)
                if self._requested_tokens_total > 0
                else 0.0
            )
            ckpt_stats = self.checkpoint_pool.stats()
            return {
                "lookups": self._lookups,
                "hits": self._hits,
                "prefix_hit_rate": round(hit_rate, 4),
                "matched_tokens_total": self._matched_tokens_total,
                "requested_tokens_total": self._requested_tokens_total,
                "token_reuse_rate": round(token_reuse_rate, 4),
                "nodes": len(self._nodes_by_id) - 1,  # exclude root
                "leaves": len(self._leaves),
                "evicted_nodes": self._evicted_nodes,
                "checkpoints_live": ckpt_stats["count"],
                "checkpoint_ram_used_bytes": ckpt_stats["used_bytes"],
                "checkpoint_ram_max_bytes": ckpt_stats["max_bytes"],
                "checkpoint_evictions": ckpt_stats["evictions"],
            }

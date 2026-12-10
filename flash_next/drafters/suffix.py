"""O(1) amortized Prompt-Lookup / Suffix-Table Drafter and Hybrid Neural+Suffix Drafter.

Ideal for coding agents editing files, diffs, repeated identifiers, JSON schemas, and tool calls:
  - `SuffixDrafter`: trigram rolling-hash suffix matcher (inspired by Strata `suffix_drafter.cpp`)
    over the full prompt + generated history, returning exact match length, continuation tokens,
    and calibrated confidence scores in O(1) amortized time with 0 B VRAM.
  - `HybridDrafter`: wraps any neural drafter (`DFlash2Drafter` or `MTPDrafter`) + `SuffixDrafter`
    + `AdaptiveSpecController`, dynamically selecting suffix drafts when expected acceptance beats
    the neural drafter OR fusing suffix + neural continuations, with full per-source telemetry.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from flash_next.config import DrafterConfig
from flash_next.drafters.base import AdaptiveSpecController, BaseDrafter
from flash_next.interfaces import DraftProposal, VerifyOutcome


# ---------------------------------------------------------------------------
# SuffixMatch & Per-Sequence O(1) Amortized Trigram Index
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SuffixMatch:
    tokens: List[int]
    match_len: int
    match_pos: int            # historical end index of the matched suffix (-1 if none)
    confidences: List[float]
    confidence_score: float   # scalar summary confidence in [0, 1]


def _suffix_base_confidence(match_len: int) -> float:
    """Calibrated per-token continuation confidence from suffix match length (Strata priors)."""
    if match_len < 3:
        return 0.0
    if match_len == 3:
        return 0.72
    if match_len <= 5:
        return 0.85
    if match_len <= 11:
        return 0.92
    return 0.97


class _SeqSuffixIndex:
    """O(1) amortized trigram index over one sequence's token history."""

    __slots__ = ("hist", "index", "ways", "min_match", "max_match")

    def __init__(self, *, ways: int = 16, min_match: int = 3, max_match: int = 64) -> None:
        self.hist: List[int] = []
        self.index: Dict[Tuple[int, int, int], Deque[int]] = {}
        self.ways = max(1, int(ways))
        self.min_match = max(3, int(min_match))
        self.max_match = max(self.min_match, int(max_match))

    def reset(self) -> None:
        self.hist.clear()
        self.index.clear()

    def append(self, tokens: Sequence[int]) -> None:
        hist = self.hist
        idx = self.index
        ways = self.ways
        for tok in tokens:
            t = int(tok)
            hist.append(t)
            end = len(hist) - 1
            if end >= 2:
                key = (hist[end - 2], hist[end - 1], t)
                bucket = idx.get(key)
                if bucket is None:
                    bucket = deque(maxlen=ways)
                    idx[key] = bucket
                bucket.appendleft(end)  # newest occurrence first

    def sync_with_context(self, context_tokens: Sequence[int]) -> None:
        """Incrementally append unseen suffix of context_tokens (O(delta) amortized)."""
        n_ctx = len(context_tokens)
        n_cur = len(self.hist)
        if n_ctx == 0:
            return
        if n_ctx > n_cur:
            # Fast-path check: verify prefix continuity at boundary
            if n_cur == 0 or (
                self.hist[-1] == int(context_tokens[n_cur - 1])
                and self.hist[0] == int(context_tokens[0])
            ):
                self.append(context_tokens[n_cur:])
                return
        elif n_ctx == n_cur and self.hist[-1] == int(context_tokens[-1]) and self.hist[0] == int(context_tokens[0]):
            return
        # Prefix diverged (e.g. sequence reused without reset): rebuild cleanly
        self.reset()
        self.append(context_tokens)

    def match(self, max_k: int, extra_tokens: Optional[Sequence[int]] = None) -> SuffixMatch:
        """Find longest matching historical suffix (ties broken by most recent occurrence)."""
        if max_k <= 0:
            return SuffixMatch([], 0, -1, [], 0.0)
        n_orig = len(self.hist)
        extra_len = len(extra_tokens) if extra_tokens else 0
        if extra_len > 0:
            # Append extra_tokens temporarily WITHOUT indexing them (matches Strata propose_after)
            self.hist.extend(int(t) for t in extra_tokens)  # type: ignore[union-attr]
        try:
            hist = self.hist
            n = len(hist)
            if n < self.min_match + 1:
                return SuffixMatch([], 0, -1, [], 0.0)
            cur = n - 1
            key = (hist[cur - 2], hist[cur - 1], hist[cur])
            bucket = self.index.get(key)
            if not bucket:
                return SuffixMatch([], 0, -1, [], 0.0)

            best_end = -1
            best_len = 0
            max_m = self.max_match
            for p in bucket:
                if p >= cur:
                    continue
                # Backward exact extension from (p, cur); trigrams already matched at offsets 0,1,2
                m = 3
                limit = min(max_m, p + 1, cur + 1)
                while m < limit and hist[p - m] == hist[cur - m]:
                    m += 1
                if m > best_len:
                    best_len = m
                    best_end = p
                    if best_len == max_m:
                        break

            if best_len < self.min_match or best_end < 0:
                return SuffixMatch([], 0, -1, [], 0.0)

            # Continuation runs up to cur (periodic repetitions are valid!)
            avail = cur - best_end
            k = min(max_k, avail)
            if k <= 0:
                return SuffixMatch([], 0, -1, [], 0.0)
            out_toks = hist[best_end + 1 : best_end + 1 + k]
            base_c = _suffix_base_confidence(best_len)
            confs = [float(base_c * (0.97 ** j)) for j in range(k)]
            return SuffixMatch(
                tokens=out_toks,
                match_len=best_len,
                match_pos=best_end,
                confidences=confs,
                confidence_score=base_c,
            )
        finally:
            if extra_len > 0:
                del self.hist[n_orig:]


# ---------------------------------------------------------------------------
# SuffixDrafter (DrafterProtocol)
# ---------------------------------------------------------------------------

class SuffixDrafter(BaseDrafter):
    """Zero-VRAM O(1) amortized prompt-lookup / suffix-table drafter."""

    name: str = "suffix"

    def __init__(
        self,
        cfg: Optional[DrafterConfig] = None,
        *,
        min_match: Optional[int] = None,
        max_match: int = 64,
        max_draft: Optional[int] = None,
        ways: int = 16,
        controller: Optional[AdaptiveSpecController] = None,
    ) -> None:
        self.cfg = cfg or DrafterConfig(kind="suffix")
        self.min_match = max(3, int(self.cfg.suffix_min_match if min_match is None else min_match))
        self.max_match = max(self.min_match, int(max_match))
        self.max_draft = max(1, int(self.cfg.suffix_max_draft if max_draft is None else max_draft))
        self.ways = max(1, int(ways))

        self._seqs: Dict[int, _SeqSuffixIndex] = {}
        self._last_match: Dict[int, SuffixMatch] = {}
        self._last_proposal: Dict[int, DraftProposal] = {}
        self.controller = controller or AdaptiveSpecController(
            min_k=1, max_k=self.max_draft, init_k=self.max_draft, parallel_draft=True, draft_step_ms=0.02
        )
        self.total_hits: int = 0
        self.total_misses: int = 0
        self.total_match_len: int = 0

    def _get_seq(self, seq_id: int) -> _SeqSuffixIndex:
        idx = self._seqs.get(seq_id)
        if idx is None:
            idx = _SeqSuffixIndex(
                ways=self.ways, min_match=self.min_match, max_match=self.max_match
            )
            self._seqs[seq_id] = idx
        return idx

    def vram_bytes_per_card(self) -> int:
        return 0

    def reset_sequence(self, seq_id: int) -> None:
        idx = self._seqs.get(seq_id)
        if idx is not None:
            idx.reset()
        self._last_match.pop(seq_id, None)
        self._last_proposal.pop(seq_id, None)

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        idx = self._get_seq(seq_id)
        if start_pos == 0:
            idx.reset()
        idx.append(tokens)

    def match(
        self,
        seq_id: int,
        context_tokens: Optional[Sequence[int]] = None,
        *,
        anchor_token: Optional[int] = None,
        max_k: Optional[int] = None,
        extra_tokens: Optional[Sequence[int]] = None,
    ) -> SuffixMatch:
        """Query the suffix index without creating a full DraftProposal."""
        idx = self._get_seq(seq_id)
        if context_tokens is not None and len(context_tokens) > 0:
            idx.sync_with_context(context_tokens)
        elif anchor_token is not None:
            if not idx.hist or idx.hist[-1] != int(anchor_token):
                idx.append([int(anchor_token)])
        k = self.max_draft if max_k is None else max(0, int(max_k))
        m = idx.match(k, extra_tokens=extra_tokens)
        self._last_match[seq_id] = m
        return m

    def propose_after(
        self,
        seq_id: int,
        extra_tokens: Sequence[int],
        *,
        max_k: Optional[int] = None,
    ) -> SuffixMatch:
        """Query suffix continuation AFTER hypothetical `extra_tokens` (e.g., neural draft chain)."""
        idx = self._get_seq(seq_id)
        k = self.max_draft if max_k is None else max(0, int(max_k))
        return idx.match(k, extra_tokens=extra_tokens)

    def last_match(self, seq_id: int) -> Optional[SuffixMatch]:
        return self._last_match.get(seq_id)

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
        m = self.match(
            seq_id,
            context_tokens=context_tokens,
            anchor_token=anchor_token,
            max_k=self.max_draft,
        )
        draft_ms = (time.perf_counter() - t0) * 1e3
        if m.tokens:
            self.total_hits += 1
            self.total_match_len += m.match_len
        else:
            self.total_misses += 1
        prop = DraftProposal(
            tokens=list(m.tokens),
            confidences=list(m.confidences),
            source="suffix",
            draft_ms=draft_ms,
        )
        self._last_proposal[seq_id] = prop
        return prop

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        idx = self._get_seq(seq_id)
        if outcome.accepted_tokens:
            idx.append(outcome.accepted_tokens)
        prop = self._last_proposal.pop(seq_id, None)
        if prop is not None:
            self.controller.observe(prop, outcome)

    def stats(self) -> Dict[str, Any]:
        out = self.controller.metrics(vram_bytes_per_card=0)
        queries = self.total_hits + self.total_misses
        out.update(
            {
                "name": self.name,
                "min_match": self.min_match,
                "max_draft": self.max_draft,
                "hit_rate": (self.total_hits / float(queries)) if queries > 0 else 0.0,
                "avg_match_len": (self.total_match_len / float(self.total_hits)) if self.total_hits > 0 else 0.0,
                "total_hits": self.total_hits,
                "total_misses": self.total_misses,
            }
        )
        return out


# ---------------------------------------------------------------------------
# HybridDrafter (Neural + Suffix Dynamic Switch / Fusion)
# ---------------------------------------------------------------------------

class HybridDrafter(BaseDrafter):
    """Hybrid drafter combining any neural drafter (`DFlash2Drafter` / `MTPDrafter`) + `SuffixDrafter`.

    Dynamically chooses suffix proposals when suffix match length/expected acceptance beats
    the neural drafter's expected acceptance (skipping neural GPU forward completely!), or
    fuses suffix prefix / suffix continuation with the neural drafter, while keeping full
    per-source win-rate and acceptance telemetry.
    """

    def __init__(
        self,
        neural: BaseDrafter,
        suffix: Optional[SuffixDrafter] = None,
        *,
        cfg: Optional[DrafterConfig] = None,
        name: Optional[str] = None,
        switch_margin: float = 1.0,
        suffix_override_match: int = 6,
        min_suffix_pure_len: int = 4,
        enable_fusion: bool = True,
        controller: Optional[AdaptiveSpecController] = None,
    ) -> None:
        self.neural = neural
        self.cfg = cfg or DrafterConfig(kind=f"hybrid_{neural.name}" if neural.name in ("dflash2", "mtp") else "hybrid_dflash2")  # type: ignore[arg-type]
        self.suffix = suffix or SuffixDrafter(self.cfg)
        self.name = name or f"hybrid_{neural.name}"
        self.switch_margin = float(switch_margin)
        self.suffix_override_match = max(self.suffix.min_match, int(suffix_override_match))
        self.min_suffix_pure_len = max(1, int(min_suffix_pure_len))
        self.enable_fusion = bool(enable_fusion)

        max_k = max(self.cfg.max_draft_tokens, self.suffix.max_draft)
        self.controller = controller or AdaptiveSpecController(
            min_k=1,
            max_k=max_k,
            init_k=self.cfg.max_draft_tokens,
            init_min_p=self.cfg.spec_min_p,
            parallel_draft=(neural.name == "dflash2"),
        )
        self._last_proposal: Dict[int, DraftProposal] = {}
        self._last_source_kind: Dict[int, str] = {}

        # Per-source telemetry counters
        self.suffix_proposals: int = 0
        self.neural_proposals: int = 0
        self.fused_proposals: int = 0
        self.suffix_accepted_tokens: int = 0
        self.neural_accepted_tokens: int = 0

    def vram_bytes_per_card(self) -> int:
        return self.neural.vram_bytes_per_card()

    def reset_sequence(self, seq_id: int) -> None:
        self.neural.reset_sequence(seq_id)
        self.suffix.reset_sequence(seq_id)
        self._last_proposal.pop(seq_id, None)
        self._last_source_kind.pop(seq_id, None)

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        self.suffix.on_prefill_taps(seq_id, tokens, tap_hiddens, start_pos)
        self.neural.on_prefill_taps(seq_id, tokens, tap_hiddens, start_pos)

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
        max_draft = max(1, int(self.cfg.max_draft_tokens))
        suffix_cap = max(max_draft, int(self.suffix.max_draft))

        # 1. Fast O(1) suffix lookup first (microseconds, 0 GPU cost)
        sm = self.suffix.match(
            seq_id,
            context_tokens=context_tokens,
            anchor_token=anchor_token,
            max_k=suffix_cap,
        )
        suffix_expected = float(sum(sm.confidences))
        neural_expected = self.controller.expected_neural_accepts(max_draft)

        # Case A: Strong suffix match beats neural drafter -> pure suffix win (skip neural GPU pass!)
        strong_suffix = bool(sm.tokens) and (
            sm.match_len >= self.suffix_override_match
            or (
                len(sm.tokens) >= min(self.min_suffix_pure_len, max_draft)
                and suffix_expected >= self.switch_margin * neural_expected
            )
        )
        if strong_suffix and (len(sm.tokens) >= min(self.min_suffix_pure_len, max_draft) or not self.enable_fusion):
            draft_ms = (time.perf_counter() - t0) * 1e3
            self.suffix_proposals += 1
            prop = DraftProposal(
                tokens=list(sm.tokens),
                confidences=list(sm.confidences),
                source="suffix",
                draft_ms=draft_ms,
            )
            self._last_proposal[seq_id] = prop
            self._last_source_kind[seq_id] = "suffix"
            return prop

        # Case A2: Break-even adaptive bypass — if neural EWMA acceptance drops below T=8 vs T=1 break-even (~22%)
        # and no suffix match exists, skip neural drafting (falling back to ~95-98 tok/s raw T=1) except on periodic probes.
        self._bypass_steps = getattr(self, "_bypass_steps", 0)
        if (
            self.controller.total_rounds >= 16
            and self.controller._ema_step_accept < 0.22
            and not sm.tokens
        ):
            self._bypass_steps += 1
            if (self._bypass_steps % max(16, self.controller.probe_interval)) != 0:
                draft_ms = (time.perf_counter() - t0) * 1e3
                prop = DraftProposal(tokens=[], confidences=[], source="bypass_t1", draft_ms=draft_ms)
                self._last_proposal[seq_id] = prop
                self._last_source_kind[seq_id] = "bypass"
                return prop

        # Case B: Run neural drafter
        n_prop = self.neural.propose(
            seq_id,
            anchor_token=anchor_token,
            pos=pos,
            context_tokens=context_tokens,
            last_hidden=last_hidden,
            tap_hidden=tap_hidden,
        )

        # Check fusion opportunities when enabled
        if self.enable_fusion:
            # B1: Short high-confidence suffix prefix + neural continuation
            if sm.tokens and sm.match_len >= self.suffix.min_match:
                p_len = len(sm.tokens)
                neural_prefix_exp = sum(n_prop.confidences[:p_len]) if n_prop.confidences else 0.0
                if suffix_expected > neural_prefix_exp and p_len < max_draft and len(n_prop.tokens) > p_len:
                    fused_toks = list(sm.tokens) + list(n_prop.tokens[p_len:max_draft])
                    fused_confs = list(sm.confidences) + list(n_prop.confidences[p_len:max_draft])
                    draft_ms = (time.perf_counter() - t0) * 1e3
                    self.fused_proposals += 1
                    prop = DraftProposal(
                        tokens=fused_toks,
                        confidences=fused_confs,
                        source=f"suffix+{self.neural.name}",
                        draft_ms=draft_ms,
                        candidate_ids=n_prop.candidate_ids,
                    )
                    self._last_proposal[seq_id] = prop
                    self._last_source_kind[seq_id] = "fused"
                    return prop

            # B2: Neural stopped early (e.g. MTP --spec-min-p) -> chain suffix continuation after neural tokens!
            if 0 < len(n_prop.tokens) < suffix_cap:
                rem = suffix_cap - len(n_prop.tokens)
                chain = self.suffix.propose_after(seq_id, n_prop.tokens, max_k=rem)
                if chain.tokens and chain.match_len >= self.suffix.min_match:
                    fused_toks = list(n_prop.tokens) + list(chain.tokens)
                    fused_confs = list(n_prop.confidences) + list(chain.confidences)
                    draft_ms = (time.perf_counter() - t0) * 1e3
                    self.fused_proposals += 1
                    prop = DraftProposal(
                        tokens=fused_toks,
                        confidences=fused_confs,
                        source=f"{self.neural.name}+suffix",
                        draft_ms=draft_ms,
                        candidate_ids=n_prop.candidate_ids,
                    )
                    self._last_proposal[seq_id] = prop
                    self._last_source_kind[seq_id] = "fused"
                    return prop

        # If neural returned empty drafts (or weak) and suffix had ANY valid match, prefer suffix!
        if sm.tokens and (not n_prop.tokens or suffix_expected > sum(n_prop.confidences)):
            draft_ms = (time.perf_counter() - t0) * 1e3
            self.suffix_proposals += 1
            prop = DraftProposal(
                tokens=list(sm.tokens),
                confidences=list(sm.confidences),
                source="suffix",
                draft_ms=draft_ms,
            )
            self._last_proposal[seq_id] = prop
            self._last_source_kind[seq_id] = "suffix"
            return prop

        # Pure neural proposal
        draft_ms = (time.perf_counter() - t0) * 1e3
        self.neural_proposals += 1
        prop = DraftProposal(
            tokens=list(n_prop.tokens),
            confidences=list(n_prop.confidences),
            source=n_prop.source,
            draft_ms=draft_ms,
            candidate_ids=n_prop.candidate_ids,
        )
        self._last_proposal[seq_id] = prop
        self._last_source_kind[seq_id] = "neural"
        return prop

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        # Keep BOTH suffix history and neural ring/KV cache strictly in sync!
        self.suffix.commit(seq_id, outcome, start_pos)
        self.neural.commit(seq_id, outcome, start_pos)

        prop = self._last_proposal.pop(seq_id, None)
        kind = self._last_source_kind.pop(seq_id, "neural")
        if prop is not None:
            self.controller.observe(prop, outcome)
            if kind == "suffix":
                self.suffix_accepted_tokens += outcome.n_drafts_accepted
            elif kind == "neural":
                self.neural_accepted_tokens += outcome.n_drafts_accepted
            else:
                # Attribute fused accepted prefix accurately
                if prop.source.startswith("suffix+"):
                    sm = self.suffix.last_match(seq_id)
                    s_len = len(sm.tokens) if sm is not None else 0
                    s_acc = min(outcome.n_drafts_accepted, s_len)
                    self.suffix_accepted_tokens += s_acc
                    self.neural_accepted_tokens += max(0, outcome.n_drafts_accepted - s_acc)
                else:
                    self.neural_accepted_tokens += outcome.n_drafts_accepted

    def stats(self) -> Dict[str, Any]:
        out = self.controller.metrics(vram_bytes_per_card=self.vram_bytes_per_card())
        total_props = self.suffix_proposals + self.neural_proposals + self.fused_proposals
        out.update(
            {
                "name": self.name,
                "neural_backend": self.neural.name,
                "suffix_proposals": self.suffix_proposals,
                "neural_proposals": self.neural_proposals,
                "fused_proposals": self.fused_proposals,
                "suffix_accepted_tokens": self.suffix_accepted_tokens,
                "neural_accepted_tokens": self.neural_accepted_tokens,
                "suffix_win_rate": (
                    (self.suffix_proposals + self.fused_proposals) / float(total_props)
                    if total_props > 0
                    else 0.0
                ),
                "neural_stats": self.neural.stats(),
                "suffix_stats": self.suffix.stats(),
            }
        )
        return out


__all__ = [
    "SuffixMatch",
    "SuffixDrafter",
    "HybridDrafter",
]

"""Base drafter abstractions, exact lossless speculative verification, and adaptive controller.

Reuses `flash_next.kernels.compiler` for offline RDNA3 (gfx1100) kernel compilation and
ISA/ELF inspection (100% CPU-only, zero GPU access).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from flash_next.interfaces import (
    DraftProposal,
    DrafterProtocol,
    SamplingParams,
    VerifyOutcome,
)
from flash_next.kernels.compiler import (
    DEFAULT_ARCH,
    MAX_LDS_BYTES,
    RDNA3_PRELUDE,
    SUPPORTED_AMD_RELOCS,
    KernelInspection,
    compile_and_inspect_gfx1100,
    hip_to_llvm_ir,
    make_program_fxn,
)


# ---------------------------------------------------------------------------
# BaseDrafter & NoOpDrafter
# ---------------------------------------------------------------------------

class BaseDrafter(DrafterProtocol):
    """Abstract base implementing DrafterProtocol with shared lifecycle helpers."""

    name: str = "base"

    def vram_bytes_per_card(self) -> int:
        return 0

    def reset_sequence(self, seq_id: int) -> None:
        pass

    def on_prefill_taps(
        self,
        seq_id: int,
        tokens: Sequence[int],
        tap_hiddens: Optional[np.ndarray],
        start_pos: int,
    ) -> None:
        pass

    def propose(
        self,
        seq_id: int,
        anchor_token: int,
        pos: int,
        context_tokens: Sequence[int],
        last_hidden: Optional[np.ndarray] = None,
        tap_hidden: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        raise NotImplementedError

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        pass

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "vram_bytes_per_card": self.vram_bytes_per_card(),
        }


class NoOpDrafter(BaseDrafter):
    """Disabled drafter (`kind='none'`) that always proposes zero drafts."""

    name: str = "none"

    def __init__(self) -> None:
        self._rounds = 0

    def propose(
        self,
        seq_id: int,
        anchor_token: int,
        pos: int,
        context_tokens: Sequence[int],
        last_hidden: Optional[np.ndarray] = None,
        tap_hidden: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        self._rounds += 1
        return DraftProposal(tokens=[], confidences=[], source="none", draft_ms=0.0)

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "rounds": self._rounds,
            "vram_bytes_per_card": 0,
        }


# ---------------------------------------------------------------------------
# Exact Lossless Speculative Verification (Greedy + Stochastic Rejection)
# ---------------------------------------------------------------------------

def apply_sampling_penalties(
    logits: np.ndarray,
    params: SamplingParams,
    seen_tokens: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Apply repetition_penalty and presence_penalty to a 1D logit vector (float64 copy)."""
    adj = np.asarray(logits, dtype=np.float64).copy()
    if seen_tokens is None or len(seen_tokens) == 0:
        return adj
    rep = float(params.repetition_penalty)
    pres = float(params.presence_penalty)
    if rep == 1.0 and pres == 0.0:
        return adj
    vocab = adj.shape[0]
    uniq = np.unique(np.asarray(seen_tokens, dtype=np.int64))
    uniq = uniq[(uniq >= 0) & (uniq < vocab)]
    if uniq.size == 0:
        return adj
    if rep != 1.0:
        vals = adj[uniq]
        adj[uniq] = np.where(vals > 0.0, vals / rep, vals * rep)
    if pres != 0.0:
        adj[uniq] -= pres
    return adj


def compute_target_probs(
    logits: np.ndarray,
    params: SamplingParams,
    seen_tokens: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Compute exact post-sampler target probability distribution p over the vocabulary.

    Exact sampler chain:
      penalties -> greedy (temp <= 0) OR (temperature -> softmax -> top_k -> min_p -> top_p -> renorm).
    """
    adj = apply_sampling_penalties(logits, params, seen_tokens)
    vocab = adj.shape[0]
    if params.temperature <= 0.0:
        out = np.zeros(vocab, dtype=np.float64)
        out[int(np.argmax(adj))] = 1.0
        return out

    scaled = adj / float(params.temperature)
    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    s = float(np.sum(probs))
    if not (s > 0.0) or not math.isfinite(s):
        out = np.zeros(vocab, dtype=np.float64)
        out[int(np.argmax(adj))] = 1.0
        return out
    probs /= s

    # top_k filter (keep top_k tokens; stable lowest-index tie break)
    top_k = int(params.top_k)
    if 0 < top_k < vocab:
        if top_k < vocab // 4:
            cand = np.argpartition(-probs, top_k - 1)[:top_k]
            kth_val = float(np.min(probs[cand]))
            tied = np.flatnonzero(probs >= kth_val)
            if tied.size > top_k:
                order = np.lexsort((tied, -probs[tied]))
                keep = tied[order[:top_k]]
            else:
                keep = cand
        else:
            order = np.lexsort((np.arange(vocab), -probs))
            keep = order[:top_k]
        mask = np.zeros(vocab, dtype=bool)
        mask[keep] = True
        probs = np.where(mask, probs, 0.0)

    # min_p filter: keep p >= min_p * max(p)
    min_p = float(params.min_p)
    if min_p > 0.0:
        max_p = float(np.max(probs))
        thresh = min_p * max_p
        kept = probs >= thresh
        if np.any(kept):
            probs = np.where(kept, probs, 0.0)

    # top_p (nucleus) filter: minimal prefix with cumsum >= top_p (always keeping top-1)
    top_p = float(params.top_p)
    if 0.0 < top_p < 1.0:
        nz = np.flatnonzero(probs > 0.0)
        if nz.size > 1:
            order = np.lexsort((nz, -probs[nz]))
            sorted_idx = nz[order]
            sorted_p = probs[sorted_idx]
            total_nz = float(np.sum(sorted_p))
            sorted_p_norm = sorted_p / total_nz
            cdf = np.cumsum(sorted_p_norm)
            cutoff = int(np.searchsorted(cdf, top_p, side="left")) + 1
            cutoff = max(1, min(cutoff, sorted_idx.size))
            keep_idx = sorted_idx[:cutoff]
            new_probs = np.zeros(vocab, dtype=np.float64)
            new_probs[keep_idx] = probs[keep_idx]
            probs = new_probs

    total = float(np.sum(probs))
    if not (total > 0.0) or not math.isfinite(total):
        out = np.zeros(vocab, dtype=np.float64)
        out[int(np.argmax(adj))] = 1.0
        return out
    probs /= total
    return probs


def sample_from_probs(
    probs: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Inverse-CDF sample from a normalized 1D probability distribution."""
    p = np.asarray(probs, dtype=np.float64)
    total = float(np.sum(p))
    if not (total > 0.0):
        return int(np.argmax(p))
    if abs(total - 1.0) > 1e-12:
        p = p / total
    if rng is None:
        rng = np.random.default_rng()
    u = float(rng.random())
    nz = np.flatnonzero(p > 0.0)
    if nz.size == 0:
        return 0
    if nz.size == 1:
        return int(nz[0])
    cdf = np.cumsum(p[nz])
    pos = int(np.searchsorted(cdf, u, side="right"))
    if pos >= nz.size:
        pos = nz.size - 1
    return int(nz[pos])


def _extract_q_vector(
    q_entry: Optional[Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]],
    vocab: int,
) -> Optional[np.ndarray]:
    """Convert dense [V] or sparse (ids, probs) draft distribution into dense float64 [V]."""
    if q_entry is None:
        return None
    if isinstance(q_entry, tuple) and len(q_entry) == 2:
        ids, probs = q_entry
        q = np.zeros(vocab, dtype=np.float64)
        ids_arr = np.asarray(ids, dtype=np.int64)
        probs_arr = np.asarray(probs, dtype=np.float64)
        valid = (ids_arr >= 0) & (ids_arr < vocab) & (probs_arr > 0.0)
        if not np.any(valid):
            return None
        np.add.at(q, ids_arr[valid], probs_arr[valid])
        s = float(np.sum(q))
        if s > 0.0:
            q /= s
            return q
        return None
    q = np.asarray(q_entry, dtype=np.float64)
    if q.shape != (vocab,):
        raise ValueError(f"draft_probs entry shape {q.shape} != ({vocab},)")
    s = float(np.sum(q))
    if not (s > 0.0):
        return None
    if abs(s - 1.0) > 1e-12:
        q = q / s
    return q


def verify_speculative_step(
    target_logits: np.ndarray,
    draft_tokens: Sequence[int],
    params: SamplingParams,
    *,
    draft_probs: Optional[
        Sequence[Optional[Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]]]
    ] = None,
    generated_tokens: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
    tap_hiddens: Optional[np.ndarray] = None,
    last_hidden: Optional[np.ndarray] = None,
) -> VerifyOutcome:
    """Exact lossless speculative verification for greedy AND stochastic sampling.

    Args:
        target_logits: float array of shape [K + 1, V] where K = len(draft_tokens).
            Row i (0 <= i < K) verifies draft_tokens[i]; row K produces the bonus
            token if all K drafts are accepted.
        draft_tokens: K proposed draft token IDs.
        params: Target SamplingParams (temperature, top_p, top_k, min_p, penalties, seed).
        draft_probs: Optional sequence of length K giving each draft position's
            proposal distribution q_i (dense [V] or sparse (ids, probs)). If None or
            draft_probs[i] is None, row i uses the exact point-mass rule q_i = delta(d_i):
            accept with probability p_i(d_i), else resample from p_i without d_i.
        generated_tokens: Optional history tokens for repetition/presence penalties.
        rng: Optional numpy Generator (if omitted and params.seed is set, uses seed).
        tap_hiddens: Optional target layer taps of shape [K + 1, n_taps, n_embd];
            sliced to the committed rows [:n_accepted + 1].
        last_hidden: Optional final target hidden state of shape [K + 1, n_embd] (or
            [K + 1, hc, n_embd], or single row [n_embd]); sliced to index n_accepted.

    Returns:
        VerifyOutcome with exact accepted_tokens (length n_accepted + 1),
        n_drafts_proposed == K, n_drafts_accepted in 0..K, and sliced hidden metadata.
    """
    logits = np.asarray(target_logits)
    if logits.ndim != 2:
        raise ValueError(f"target_logits must be 2D [K+1, V], got shape {logits.shape}")
    k = len(draft_tokens)
    if logits.shape[0] < k + 1:
        raise ValueError(
            f"target_logits has {logits.shape[0]} rows, need at least K+1={k + 1}"
        )
    vocab = logits.shape[1]
    if draft_probs is not None and len(draft_probs) != k:
        raise ValueError(f"draft_probs length {len(draft_probs)} != K={k}")

    if rng is None:
        rng = np.random.default_rng(params.seed)

    use_penalties = (
        generated_tokens is not None
        and (params.repetition_penalty != 1.0 or params.presence_penalty != 0.0)
    )
    seen_list: Optional[List[int]] = list(generated_tokens) if use_penalties else None

    accepted: List[int] = []
    n_accepted = 0
    greedy = float(params.temperature) <= 0.0

    rejected = False
    for i in range(k):
        d = int(draft_tokens[i])
        if greedy:
            adj = apply_sampling_penalties(logits[i], params, seen_list)
            t_i = int(np.argmax(adj))
            if t_i == d:
                accepted.append(d)
                n_accepted += 1
                if seen_list is not None:
                    seen_list.append(d)
            else:
                accepted.append(t_i)
                rejected = True
                break
        else:
            p_i = compute_target_probs(logits[i], params, seen_list)
            pd = float(p_i[d]) if (0 <= d < vocab) else 0.0
            q_i = _extract_q_vector(draft_probs[i], vocab) if draft_probs is not None else None
            qd = float(q_i[d]) if (q_i is not None and 0 <= d < vocab) else -1.0
            point_mass = not (qd > 0.0)

            u_accept = float(rng.random())
            if point_mass:
                accept = (pd > 0.0) and (u_accept < pd)
            else:
                accept = (pd > 0.0) and (u_accept * qd < pd)

            if accept:
                accepted.append(d)
                n_accepted += 1
                if seen_list is not None:
                    seen_list.append(d)
            else:
                if point_mass:
                    resid = p_i.copy()
                    if 0 <= d < vocab:
                        resid[d] = 0.0
                else:
                    resid = np.maximum(0.0, p_i - q_i)
                resid_sum = float(np.sum(resid))
                if resid_sum <= 1e-15:
                    accepted.append(d)
                    n_accepted += 1
                    if seen_list is not None:
                        seen_list.append(d)
                    continue
                resid /= resid_sum
                corr = sample_from_probs(resid, rng)
                accepted.append(corr)
                rejected = True
                break

    if not rejected:
        if greedy:
            adj_k = apply_sampling_penalties(logits[k], params, seen_list)
            bonus = int(np.argmax(adj_k))
        else:
            p_k = compute_target_probs(logits[k], params, seen_list)
            bonus = sample_from_probs(p_k, rng)
        accepted.append(bonus)

    out_taps: Optional[np.ndarray] = None
    if tap_hiddens is not None:
        th = np.asarray(tap_hiddens)
        if th.ndim >= 2 and th.shape[0] >= n_accepted + 1:
            out_taps = th[: n_accepted + 1]
        else:
            out_taps = th

    out_last_hidden: Optional[np.ndarray] = None
    if last_hidden is not None:
        lh = np.asarray(last_hidden)
        if lh.ndim >= 2 and lh.shape[0] >= k + 1:
            out_last_hidden = lh[n_accepted]
        else:
            out_last_hidden = lh

    return VerifyOutcome(
        accepted_tokens=accepted,
        n_drafts_proposed=k,
        n_drafts_accepted=n_accepted,
        tap_hiddens=out_taps,
        last_hidden=out_last_hidden,
    )


# ---------------------------------------------------------------------------
# Adaptive Speculation Controller & A/B Telemetry
# ---------------------------------------------------------------------------

@dataclass
class _SourceCounters:
    rounds: int = 0
    drafts_proposed: int = 0
    drafts_accepted: int = 0
    tokens_emitted: int = 0
    draft_ms_total: float = 0.0


class AdaptiveSpecController:
    """Adaptive speculative decoding controller & A/B benchmarking telemetry tracker.

    Tracks rolling acceptance rate, per-step draft cost vs verify width cost,
    and dynamically tunes `effective_spec_k` (1..max_k) and `effective_spec_min_p`.
    """

    def __init__(
        self,
        *,
        min_k: int = 1,
        max_k: int = 7,
        init_k: Optional[int] = None,
        init_min_p: float = 0.65,
        min_p_floor: float = 0.35,
        min_p_ceil: float = 0.90,
        ema_alpha: float = 0.15,
        verify_base_ms: float = 10.0,
        verify_slope_per_draft: float = 0.06,
        draft_step_ms: float = 0.6,
        parallel_draft: bool = True,
        probe_interval: int = 24,
    ) -> None:
        self.min_k = max(1, int(min_k))
        self.max_k = max(self.min_k, int(max_k))
        self.effective_spec_k = (
            self.max_k if init_k is None else max(self.min_k, min(self.max_k, int(init_k)))
        )
        self.effective_spec_min_p = float(init_min_p)
        self.min_p_floor = float(min_p_floor)
        self.min_p_ceil = float(min_p_ceil)
        self.ema_alpha = float(ema_alpha)
        self.verify_base_ms = float(verify_base_ms)
        self.verify_slope_per_draft = float(verify_slope_per_draft)
        self.draft_step_ms = float(draft_step_ms)
        self.parallel_draft = bool(parallel_draft)
        self.probe_interval = max(4, int(probe_interval))

        self._ema_token_accept: float = 0.72
        self._ema_step_accept: float = 0.72
        self._ema_draft_ms: float = draft_step_ms
        self._ema_verify_ms: float = verify_base_ms
        self._cost_by_k: Dict[int, float] = {}

        self.total_rounds: int = 0
        self.total_drafts_proposed: int = 0
        self.total_drafts_accepted: int = 0
        self.total_tokens_emitted: int = 0
        self.total_draft_ms: float = 0.0
        self.total_verify_ms: float = 0.0
        self._per_source: Dict[str, _SourceCounters] = {}

    def reset(self) -> None:
        self._ema_token_accept = 0.72
        self._ema_step_accept = 0.72
        self._ema_draft_ms = self.draft_step_ms
        self._ema_verify_ms = self.verify_base_ms
        self._cost_by_k.clear()
        self.total_rounds = 0
        self.total_drafts_proposed = 0
        self.total_drafts_accepted = 0
        self.total_tokens_emitted = 0
        self.total_draft_ms = 0.0
        self.total_verify_ms = 0.0
        self._per_source.clear()
        self.effective_spec_k = self.max_k

    def expected_tokens_for_k(self, k: int, alpha: Optional[float] = None) -> float:
        """Expected tokens emitted per verify step at draft width k: 1 + sum_{j=1..k} alpha^j."""
        a = self._ema_token_accept if alpha is None else float(alpha)
        a = max(0.0, min(0.999, a))
        e = 1.0
        p = 1.0
        for _ in range(k):
            p *= a
            e += p
        return e

    def expected_neural_accepts(self, k: int) -> float:
        """Expected accepted drafts (excluding bonus token) for neural drafter at width k."""
        return self.expected_tokens_for_k(k) - 1.0

    def estimate_step_cost_ms(self, k: int) -> float:
        """Estimated total step latency (verify + draft) in ms at width k."""
        if k in self._cost_by_k:
            return self._cost_by_k[k]
        verify_ms = self._ema_verify_ms * (1.0 + self.verify_slope_per_draft * k)
        if self.parallel_draft:
            draft_ms = self._ema_draft_ms
        else:
            draft_ms = self._ema_draft_ms * max(1, k)
        return max(1e-3, verify_ms + draft_ms)

    def choose_k(self) -> int:
        """Select optimal draft width k in [min_k, max_k] maximizing expected tok/ms."""
        if self.total_rounds > 0 and (self.total_rounds % self.probe_interval) == 0:
            if self.effective_spec_k < self.max_k:
                return min(self.max_k, self.effective_spec_k + 1)

        best_k = self.min_k
        best_tps = -1.0
        for k in range(self.min_k, self.max_k + 1):
            tps = self.expected_tokens_for_k(k) / self.estimate_step_cost_ms(k)
            if tps > best_tps:
                best_tps = tps
                best_k = k
        self.effective_spec_k = best_k
        return best_k

    def choose_min_p(self) -> float:
        """Return dynamically tuned spec_min_p threshold."""
        return self.effective_spec_min_p

    def observe(
        self,
        proposal: DraftProposal,
        outcome: VerifyOutcome,
        *,
        verify_ms: float = 0.0,
    ) -> None:
        """Update rolling acceptance estimates, cost model, and effective spec_k/spec_min_p."""
        k = int(outcome.n_drafts_proposed)
        acc = int(outcome.n_drafts_accepted)
        emitted = len(outcome.accepted_tokens)
        d_ms = max(0.0, float(proposal.draft_ms))
        v_ms = max(0.0, float(verify_ms))

        self.total_rounds += 1
        self.total_drafts_proposed += k
        self.total_drafts_accepted += acc
        self.total_tokens_emitted += emitted
        self.total_draft_ms += d_ms
        self.total_verify_ms += v_ms

        src = proposal.source or "unknown"
        sc = self._per_source.get(src)
        if sc is None:
            sc = _SourceCounters()
            self._per_source[src] = sc
        sc.rounds += 1
        sc.drafts_proposed += k
        sc.drafts_accepted += acc
        sc.tokens_emitted += emitted
        sc.draft_ms_total += d_ms

        if k > 0:
            step_rate = acc / float(k)
            trials = min(acc + 1, k)
            tok_rate = acc / float(trials)
            w = self.ema_alpha
            self._ema_step_accept = (1.0 - w) * self._ema_step_accept + w * step_rate
            self._ema_token_accept = (1.0 - w) * self._ema_token_accept + w * tok_rate

        if d_ms > 0.0:
            per_step_d = d_ms if self.parallel_draft else d_ms / max(1, k)
            self._ema_draft_ms = (1.0 - self.ema_alpha) * self._ema_draft_ms + self.ema_alpha * per_step_d
        if v_ms > 0.0:
            base_est = v_ms / (1.0 + self.verify_slope_per_draft * max(0, k))
            self._ema_verify_ms = (1.0 - self.ema_alpha) * self._ema_verify_ms + self.ema_alpha * base_est
            tot_ms = v_ms + d_ms
            if k in self._cost_by_k:
                self._cost_by_k[k] = (1.0 - self.ema_alpha) * self._cost_by_k[k] + self.ema_alpha * tot_ms
            else:
                self._cost_by_k[k] = tot_ms

        self.effective_spec_k = self.choose_k()
        target_min_p = self.min_p_ceil - (self.min_p_ceil - self.min_p_floor) * self._ema_token_accept
        self.effective_spec_min_p = float(
            max(self.min_p_floor, min(self.min_p_ceil, target_min_p))
        )

    def metrics(self, vram_bytes_per_card: int = 0) -> Dict[str, Any]:
        """Return A/B benchmarking metrics dictionary."""
        r = self.total_rounds
        tok_per_step = (self.total_tokens_emitted / float(r)) if r > 0 else 1.0
        accept_rate = (
            self.total_drafts_accepted / float(self.total_drafts_proposed)
            if self.total_drafts_proposed > 0
            else 0.0
        )
        avg_draft_len = (self.total_drafts_proposed / float(r)) if r > 0 else 0.0
        draft_ms = (self.total_draft_ms / float(r)) if r > 0 else 0.0

        suffix_rounds = 0
        for k_src, sc in self._per_source.items():
            if k_src == "suffix" or k_src.startswith("suffix+") or k_src.endswith("+suffix"):
                suffix_rounds += sc.rounds
        suffix_win_rate = (suffix_rounds / float(r)) if r > 0 else 0.0

        per_source = {
            name: {
                "rounds": sc.rounds,
                "drafts_proposed": sc.drafts_proposed,
                "drafts_accepted": sc.drafts_accepted,
                "accept_rate": (
                    sc.drafts_accepted / float(sc.drafts_proposed)
                    if sc.drafts_proposed > 0
                    else 0.0
                ),
                "tok_per_step": (sc.tokens_emitted / float(sc.rounds)) if sc.rounds > 0 else 0.0,
                "avg_draft_ms": (sc.draft_ms_total / float(sc.rounds)) if sc.rounds > 0 else 0.0,
            }
            for name, sc in self._per_source.items()
        }

        return {
            "tok_per_step": tok_per_step,
            "accept_rate": accept_rate,
            "ema_accept_rate": self._ema_token_accept,
            "avg_draft_len": avg_draft_len,
            "draft_ms": draft_ms,
            "suffix_win_rate": suffix_win_rate,
            "vram_bytes_per_card": int(vram_bytes_per_card),
            "effective_spec_k": int(self.effective_spec_k),
            "effective_spec_min_p": float(self.effective_spec_min_p),
            "total_rounds": r,
            "total_drafts_proposed": self.total_drafts_proposed,
            "total_drafts_accepted": self.total_drafts_accepted,
            "total_tokens_emitted": self.total_tokens_emitted,
            "per_source": per_source,
        }


__all__ = [
    "DEFAULT_ARCH",
    "MAX_LDS_BYTES",
    "RDNA3_PRELUDE",
    "SUPPORTED_AMD_RELOCS",
    "KernelInspection",
    "compile_and_inspect_gfx1100",
    "hip_to_llvm_ir",
    "make_program_fxn",
    "BaseDrafter",
    "NoOpDrafter",
    "apply_sampling_penalties",
    "compute_target_probs",
    "sample_from_probs",
    "verify_speculative_step",
    "AdaptiveSpecController",
]

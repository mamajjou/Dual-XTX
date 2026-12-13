"""Continuous Batching & Chunked Prefill Scheduler with Fair Channel Admission & Drafter Hooks.

Features:
  - Arbitrary concurrent coding agents / channels (no fixed 4-slot cap).
  - Fair round-robin admission across channels (`channel_id`) so one noisy agent cannot starve others.
  - Dynamic JIT bucket packing into `decode_buckets` (1,2,4,6,8,12,16,32) and
    `prefill_buckets` (64,256,1024,2048,4096).
  - Short-turn prefill interleaving: chunked prefill of 150K+ cold prompts never starves
    active interactive decode or short incoming turns (SRPT with aging).
  - End-to-end integration with `PagedKVPool`, `RadixPrefixCache` (GDN+PLE checkpoint
    restore/save at turn boundaries & periodic strides), and `DrafterProtocol`.
  - Clean `BackendRunner` protocol decoupling scheduling from hardware execution (works with
    both Wave 2 2-GPU TinyGrad runner and CPU/MockBackendRunner).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import queue
import threading
import gc
import sys
import time
import traceback
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple
import numpy as np

from flash_next.config import EngineConfig, ModelConfig
from flash_next.interfaces import (
    DraftProposal,
    DrafterProtocol,
    SamplingParams,
    StepControl,
    VerifyOutcome,
)
from flash_next.kv.paged_pool import PagedKVPool
from flash_next.kv.radix_cache import BoundaryKind, RadixPrefixCache, RecurrentCheckpoint


DEFAULT_EOS_TOKEN_IDS: Tuple[int, ...] = (248044, 248046)


@dataclass
class PrefillResult:
    """Output of a single prefill chunk for one sequence."""
    seq_id: int
    n_tokens_processed: int
    first_token: Optional[int] = None           # sampled first output token when chunk completes the prompt
    last_hidden: Optional[np.ndarray] = None    # [n_embd] for MTP drafter
    tap_hiddens: Optional[np.ndarray] = None    # [chunk_len, 5, n_embd] for DFlash2 drafter
    selected_cells: Optional[np.ndarray] = None # optional QSA indexer top-K cells for sparse promotion


class BackendRunner(Protocol):
    """Execution backend interface implemented by Wave 2 2-GPU TinyGrad Engine & CPU mock runners."""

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
    ) -> Dict[int, PrefillResult]: ...

    def decode_step(
        self,
        seq_ids: List[int],
        input_tokens: List[List[int]],
        positions: List[int],
        step_ctrl: StepControl,
        bucket_size: int,
        sampling_params: Dict[int, SamplingParams],
    ) -> Dict[int, VerifyOutcome]: ...

    def snapshot_recurrent(
        self,
        seq_id: int,
        pos: int,
        boundary_kind: BoundaryKind,
    ) -> RecurrentCheckpoint: ...

    def restore_recurrent(
        self,
        seq_id: int,
        checkpoint: RecurrentCheckpoint,
    ) -> None: ...

    def release_sequence(self, seq_id: int) -> None: ...


@dataclass
class TokenEvent:
    """Incremental event streamed from scheduler to HTTP/SSE layer or caller callbacks."""
    kind: str  # "token" | "done" | "error"
    token_id: Optional[int] = None
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    drafts_proposed: int = 0
    drafts_accepted: int = 0
    error: Optional[str] = None


@dataclass
class SequenceState:
    """Full scheduler state for one active or queued generation request."""
    req_id: str
    seq_id: int
    channel_id: str
    prompt_tokens: List[int]
    sampling: SamplingParams
    eos_token_ids: Set[int] = field(default_factory=lambda: set(DEFAULT_EOS_TOKEN_IDS))
    multimodal_embeds: Optional[Any] = None
    mrope_positions: Optional[np.ndarray] = None
    is_tool_result: bool = False
    on_token: Optional[Callable[[int], None]] = None
    on_done: Optional[Callable[[TokenEvent], None]] = None
    event_queue: "queue.Queue[TokenEvent]" = field(default_factory=queue.Queue)

    # Runtime progress
    status: str = "queued"  # queued | prefill | decode | done | cancelled | error
    cached_tokens: int = 0
    prefill_cursor: int = 0
    last_checkpoint_pos: int = 0
    generated_tokens: List[int] = field(default_factory=list)
    pending_anchor_token: Optional[int] = None
    last_hidden: Optional[np.ndarray] = None
    last_tap_hidden: Optional[np.ndarray] = None

    # Timing & speculative telemetry
    submitted_at: float = field(default_factory=time.perf_counter)
    admitted_at: Optional[float] = None
    prefill_done_at: Optional[float] = None
    finished_at: Optional[float] = None
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    drafts_proposed: int = 0
    drafts_accepted: int = 0
    prefill_wait_ticks: int = 0
    finish_reason: Optional[str] = None
    error: Optional[str] = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_tokens)

    @property
    def remaining_prefill(self) -> int:
        return max(0, len(self.prompt_tokens) - self.prefill_cursor)

    @property
    def total_len(self) -> int:
        return len(self.prompt_tokens) + len(self.generated_tokens)

    @property
    def context_tokens(self) -> List[int]:
        if not self.generated_tokens:
            return self.prompt_tokens
        return self.prompt_tokens + self.generated_tokens


@dataclass
class StepReport:
    """Diagnostic summary returned by each ContinuousBatchScheduler.step()."""
    did_decode: bool = False
    did_prefill: bool = False
    decode_seq_ids: List[int] = field(default_factory=list)
    decode_bucket: int = 0
    decode_tokens_emitted: int = 0
    prefill_seq_id: Optional[int] = None
    prefill_tokens: int = 0
    prefill_bucket: int = 0
    drafts_proposed: int = 0
    drafts_accepted: int = 0
    admitted_req_ids: List[str] = field(default_factory=list)
    completed_req_ids: List[str] = field(default_factory=list)
    step_ms: float = 0.0


class RequestHandle:
    """Caller-facing handle returned by ContinuousBatchScheduler.submit()."""

    def __init__(self, state: SequenceState, scheduler: "ContinuousBatchScheduler") -> None:
        self._state = state
        self._scheduler = scheduler

    @property
    def req_id(self) -> str:
        return self._state.req_id

    @property
    def seq_id(self) -> int:
        return self._state.seq_id

    @property
    def state(self) -> SequenceState:
        return self._state

    def cancel(self) -> bool:
        return self._scheduler.cancel(self._state.req_id)

    def stream_events(self, timeout: Optional[float] = None) -> Iterable[TokenEvent]:
        """Yield TokenEvent objects until 'done' or 'error'."""
        while True:
            ev = self._state.event_queue.get(timeout=timeout)
            yield ev
            if ev.kind in ("done", "error"):
                break

    def wait(self, timeout: Optional[float] = None) -> TokenEvent:
        """Block until completion and return the final TokenEvent."""
        last_ev: Optional[TokenEvent] = None
        for ev in self.stream_events(timeout=timeout):
            last_ev = ev
        assert last_ev is not None
        return last_ev


class ContinuousBatchScheduler:
    """Continuous batching & chunked prefill scheduler with fair multi-channel admission."""

    def __init__(
        self,
        runner: BackendRunner,
        kv_pool: PagedKVPool,
        radix_cache: RadixPrefixCache,
        engine_cfg: Optional[EngineConfig] = None,
        drafter: Optional[DrafterProtocol] = None,
        *,
        max_active_seqs: Optional[int] = None,
        prefill_chunk: Optional[int] = None,
        prefill_aging_weight: int = 512,
    ) -> None:
        self.runner = runner
        self.kv_pool = kv_pool
        self.radix_cache = radix_cache
        self.cfg = engine_cfg or EngineConfig()
        self.drafter = drafter
        self.max_active_seqs = int(
            max_active_seqs if max_active_seqs is not None else max(self.cfg.kv.max_active_seqs, 1)
        )
        self.prefill_chunk = int(prefill_chunk if prefill_chunk is not None else self.cfg.prefill_chunk)
        self.decode_buckets: Tuple[int, ...] = tuple(sorted(self.cfg.decode_buckets))
        self.prefill_buckets: Tuple[int, ...] = tuple(sorted(self.cfg.prefill_buckets))
        self._prefill_aging_weight = max(1, prefill_aging_weight)

        self._lock = threading.RLock()
        self._ingress_lock = threading.Lock()
        self._wake_event = threading.Event()
        self._pending_submits: Deque[SequenceState] = deque()
        self._pending_cancels: Set[str] = set()
        self._wakeup = threading.Condition(self._lock)
        self._stats_snapshot: Optional[Dict[str, Any]] = None
        self._next_seq_id = 1
        self._next_req_num = 1

        # Fair per-channel waiting queues (round-robin order of channel_ids with pending work)
        self._channel_queues: Dict[str, Deque[SequenceState]] = {}
        self._channel_rr: Deque[str] = deque()

        # Active requests
        self._all_reqs: Dict[str, SequenceState] = {}
        self._active_prefill: Dict[int, SequenceState] = {}
        self._active_decode: Dict[int, SequenceState] = {}
        self._parked_seqs: Dict[int, Tuple[SequenceState, Any]] = {}
        self._park_count = 0
        self._unpark_count = 0

        # Background serving loop state
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._prefetch_q: Deque[Tuple[List[int], int]] = deque(maxlen=8)
        self._prefetch_ev = threading.Event()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._async_prefetches = 0
        self._step_started_at: Optional[float] = None

        # Aggregate telemetry
        self._steps = 0
        self._completed = 0
        self._cancelled = 0
        self._total_prefill_tokens = 0
        self._total_prefill_ms = 0.0
        self._total_decode_tokens = 0
        self._total_decode_ms = 0.0
        self._total_drafts_proposed = 0
        self._total_drafts_accepted = 0
        self._decode_bucket_hist: Dict[int, int] = {}
        self._prefill_bucket_hist: Dict[int, int] = {}

    # ------------------------------------------------------------------
    # JIT Bucket Packing
    # ------------------------------------------------------------------
    def select_decode_bucket(self, n_rows: int) -> int:
        if n_rows <= 0:
            return 0
        for b in self.decode_buckets:
            if b >= n_rows:
                return b
        return n_rows

    def select_prefill_bucket(self, n_tokens: int) -> int:
        if n_tokens <= 0:
            return 0
        for b in self.prefill_buckets:
            if b >= n_tokens:
                return b
        return n_tokens

    # ------------------------------------------------------------------
    # Submission & Cancellation
    # ------------------------------------------------------------------
    def submit(
        self,
        prompt_tokens: Sequence[int],
        sampling: Optional[SamplingParams] = None,
        *,
        req_id: Optional[str] = None,
        channel_id: str = "default",
        eos_token_ids: Optional[Iterable[int]] = None,
        multimodal_embeds: Optional[Any] = None,
        mrope_positions: Optional[np.ndarray] = None,
        is_tool_result: bool = False,
        on_token: Optional[Callable[[int], None]] = None,
        on_done: Optional[Callable[[TokenEvent], None]] = None,
    ) -> RequestHandle:
        """Enqueue a generation request without blocking behind an in-flight GPU step."""
        with self._ingress_lock:
            rid = req_id or f"req-{self._next_req_num}"
            self._next_req_num += 1
            sid = self._next_seq_id
            self._next_seq_id += 1
            state = SequenceState(
                req_id=rid,
                seq_id=sid,
                channel_id=channel_id or "default",
                prompt_tokens=list(prompt_tokens),
                sampling=sampling or SamplingParams(),
                eos_token_ids=set(eos_token_ids) if eos_token_ids is not None else set(DEFAULT_EOS_TOKEN_IDS),
                multimodal_embeds=multimodal_embeds,
                mrope_positions=mrope_positions,
                is_tool_result=is_tool_result,
                on_token=on_token,
                on_done=on_done,
            )
            self._all_reqs[rid] = state
            self._pending_submits.append(state)
            if len(state.prompt_tokens) > 64 and self._prefetch_thread is not None and self._prefetch_thread.is_alive():
                try:
                    m = self.radix_cache.match_prefix(state.prompt_tokens[:-1])
                    if m.matched_tokens > 0 and m.page_ids:
                        self._schedule_async_prefetch(m.page_ids, max_promote=128)
                except Exception:
                    pass
            self._wake_event.set()
        if self._lock.acquire(blocking=False):
            try:
                self._drain_ingress_unlocked()
                self._wakeup.notify_all()
            finally:
                self._lock.release()
        return RequestHandle(state, self)

    def _cancel_state_unlocked(self, req_id: str) -> bool:
        state = self._all_reqs.get(req_id)
        if state is None or state.status in ("done", "cancelled", "error"):
            return False

        prev_status = state.status
        state.status = "cancelled"
        state.finish_reason = "cancel"
        state.finished_at = time.perf_counter()

        if prev_status == "queued":
            q = self._channel_queues.get(state.channel_id)
            if q is not None:
                try:
                    q.remove(state)
                except ValueError:
                    pass
        else:
            self._active_prefill.pop(state.seq_id, None)
            self._active_decode.pop(state.seq_id, None)
            self._parked_seqs.pop(state.seq_id, None)
            self._release_seq_resources_unlocked(state.seq_id)

        self._cancelled += 1
        self._emit_done_event(state)
        self._wakeup.notify_all()
        return True

    def _drain_ingress_unlocked(self) -> None:
        with self._ingress_lock:
            submits = list(self._pending_submits)
            self._pending_submits.clear()
            cancels = list(self._pending_cancels)
            self._pending_cancels.clear()
            self._wake_event.clear()
        for state in submits:
            if state.status in ("done", "cancelled", "error"):
                continue
            ch = state.channel_id
            if ch not in self._channel_queues:
                self._channel_queues[ch] = deque()
                self._channel_rr.append(ch)
            elif not self._channel_queues[ch]:
                self._channel_rr.append(ch)
            self._channel_queues[ch].append(state)
        for rid in cancels:
            self._cancel_state_unlocked(rid)

    def cancel(self, req_id: str) -> bool:
        """Cancel a queued or active request without blocking behind an in-flight GPU step."""
        with self._ingress_lock:
            state = self._all_reqs.get(req_id)
            if state is None or state.status in ("done", "cancelled", "error"):
                return False
            self._pending_cancels.add(req_id)
            self._wake_event.set()
        if self._lock.acquire(blocking=False):
            try:
                self._drain_ingress_unlocked()
            finally:
                self._lock.release()
        return True

    def _release_seq_resources_unlocked(self, seq_id: int) -> None:
        self.kv_pool.free_sequence(seq_id)
        self.runner.release_sequence(seq_id)
        if self.drafter is not None:
            self.drafter.reset_sequence(seq_id)

    def _emit_token_event(self, state: SequenceState, token_id: int) -> None:
        ev = TokenEvent(
            kind="token",
            token_id=token_id,
            prompt_tokens=state.prompt_len,
            cached_tokens=state.cached_tokens,
            completion_tokens=len(state.generated_tokens),
        )
        state.event_queue.put(ev)
        if state.on_token is not None:
            state.on_token(token_id)

    def _emit_done_event(self, state: SequenceState) -> None:
        ev = TokenEvent(
            kind="error" if state.status == "error" else "done",
            finish_reason=state.finish_reason or ("error" if state.status == "error" else "stop"),
            prompt_tokens=state.prompt_len,
            cached_tokens=state.cached_tokens,
            completion_tokens=len(state.generated_tokens),
            prompt_ms=state.prompt_ms,
            decode_ms=state.decode_ms,
            drafts_proposed=state.drafts_proposed,
            drafts_accepted=state.drafts_accepted,
            error=state.error,
        )
        state.event_queue.put(ev)
        if state.on_done is not None:
            state.on_done(ev)

    # ------------------------------------------------------------------
    # Fair Multi-Channel Admission + Prefix Cache Attachment
    # ------------------------------------------------------------------
    def _park_victim_unlocked(self, exclude_seq_id: Optional[int] = None) -> bool:
        """Park one active sequence GDN+PLE state & KV pages to DDR4 to relieve VRAM pressure."""
        victim: Optional[SequenceState] = None
        pf_cands = [st for sid, st in self._active_prefill.items() if sid != exclude_seq_id]
        if pf_cands:
            victim = max(pf_cands, key=lambda s: (s.remaining_prefill, s.seq_id))
        else:
            dec_cands = [st for sid, st in self._active_decode.items() if sid != exclude_seq_id]
            if dec_cands:
                victim = max(dec_cands, key=lambda s: s.seq_id)
        if victim is None:
            return False
        pos = victim.prefill_cursor if victim.remaining_prefill > 0 else victim.total_len
        ckpt = self.runner.snapshot_recurrent(victim.seq_id, pos, "turn")
        self.kv_pool.park_sequence(victim.seq_id, demote_indexer=True)
        self.runner.release_sequence(victim.seq_id)
        self._active_prefill.pop(victim.seq_id, None)
        self._active_decode.pop(victim.seq_id, None)
        victim.status = "parked"
        self._parked_seqs[victim.seq_id] = (victim, ckpt)
        self._park_count += 1
        return True

    def _unpark_waiting_unlocked(self) -> List[str]:
        """Unpark parked sequences from DDR4 back into VRAM when active slots are available."""
        unparked: List[str] = []
        while (len(self._active_prefill) + len(self._active_decode)) < self.max_active_seqs and self._parked_seqs:
            sid, (state, ckpt) = next(iter(self._parked_seqs.items()))
            if state.status == "cancelled":
                self._parked_seqs.pop(sid, None)
                continue
            try:
                self.runner.restore_recurrent(state.seq_id, ckpt)
                seq_pages = self.kv_pool.get_sequence_pages(state.seq_id)
                if seq_pages:
                    self.kv_pool.prefetch_prefix_pages(seq_pages, max_promote=128)
            except MemoryError:
                break
            self._parked_seqs.pop(sid, None)
            if state.remaining_prefill > 0:
                state.status = "prefill"
                self._active_prefill[state.seq_id] = state
            else:
                state.status = "decode"
                self._active_decode[state.seq_id] = state
            self._unpark_count += 1
            unparked.append(state.req_id)
        return unparked

    def _admit_waiting_unlocked(self) -> List[str]:
        admitted: List[str] = []
        while (len(self._active_prefill) + len(self._active_decode)) < self.max_active_seqs and self._channel_rr:
            ch = self._channel_rr.popleft()
            q = self._channel_queues.get(ch)
            if not q:
                self._channel_queues.pop(ch, None)
                continue
            state = q.popleft()
            if q:
                # Rotate channel to back of round-robin ring for strict inter-channel fairness
                self._channel_rr.append(ch)
            else:
                self._channel_queues.pop(ch, None)

            if state.status == "cancelled":
                continue

            self._admit_sequence_unlocked(state)
            admitted.append(state.req_id)
        return admitted

    def _admit_sequence_unlocked(self, state: SequenceState) -> None:
        state.admitted_at = time.perf_counter()
        # Leave at least 1 suffix token so prefill_chunk always evaluates final prompt token at pos=N-1
        # (prevents duplicating prompt_tokens[-1] at pos=N and guarantees drafter on_prefill_taps).
        match_query = state.prompt_tokens[:-1] if len(state.prompt_tokens) > 1 else []
        match = self.radix_cache.match_prefix(match_query)

        # Ensure at least 1 suffix token remains when prompt is non-empty so runner produces initial logits
        # unless checkpoint matches exact prompt (handled gracefully by feeding last token if possible,
        # or if exact match on single-token/checkpoint boundary, jumping to decode with anchor token).
        try:
            if match.matched_tokens > 0 and match.checkpoint is not None:
                self.kv_pool.create_sequence(
                    state.seq_id,
                    shared_pages=match.page_ids,
                    n_tokens=match.matched_tokens,
                )
                self.kv_pool.prefetch_prefix_pages(match.page_ids, max_promote=128)
                try:
                    self.runner.restore_recurrent(state.seq_id, match.checkpoint)
                except MemoryError:
                    if self._park_victim_unlocked(exclude_seq_id=state.seq_id):
                        gc.collect()
                        self.runner.restore_recurrent(state.seq_id, match.checkpoint)
                    else:
                        raise
                state.cached_tokens = match.matched_tokens
                state.prefill_cursor = match.matched_tokens
                state.last_checkpoint_pos = match.matched_tokens
            else:
                self.kv_pool.create_sequence(state.seq_id, shared_pages=None, n_tokens=0)
                state.cached_tokens = 0
                state.prefill_cursor = 0
                state.last_checkpoint_pos = 0
        except Exception as exc:
            state.status = "error"
            state.finish_reason = "error"
            state.error = f"{type(exc).__name__}: {exc}"
            state.finished_at = time.perf_counter()
            try:
                self._release_seq_resources_unlocked(state.seq_id)
            except Exception:
                pass
            self._emit_done_event(state)
            raise

        if self.drafter is not None:
            self.drafter.reset_sequence(state.seq_id)

        if state.remaining_prefill > 0:
            state.status = "prefill"
            self._active_prefill[state.seq_id] = state
        else:
            # 100% exact prompt cache hit (0 suffix tokens): move straight to decode using last prompt token
            state.status = "decode"
            state.prefill_done_at = time.perf_counter()
            state.pending_anchor_token = state.prompt_tokens[-1] if state.prompt_tokens else 0
            self._active_decode[state.seq_id] = state

    # ------------------------------------------------------------------
    # Step Execution (Interleaved Decode + Short-Turn-First Chunked Prefill)
    # ------------------------------------------------------------------
    def _pick_next_prefill_unlocked(self) -> Optional[SequenceState]:
        """Short-turn-first with aging: prevents 150K cold prompts from starving short turns."""
        if not self._active_prefill:
            return None
        best: Optional[SequenceState] = None
        best_score: Optional[Tuple[int, float, int]] = None
        for st in self._active_prefill.values():
            effective_rem = max(0, st.remaining_prefill - st.prefill_wait_ticks * self._prefill_aging_weight)
            score = (effective_rem, st.submitted_at, st.seq_id)
            if best_score is None or score < best_score:
                best_score = score
                best = st
        return best

    def _run_prefill_chunk_unlocked(self, state: SequenceState, report: StepReport) -> None:
        chunk_len = min(self.prefill_chunk, state.remaining_prefill)
        if chunk_len <= 0:
            return
        start_pos = state.prefill_cursor
        end_pos = start_pos + chunk_len
        token_chunk = state.prompt_tokens[start_pos:end_pos]
        bucket_tokens = self.select_prefill_bucket(chunk_len)
        is_final = end_pos >= state.prompt_len

        # Age other waiting prefill sequences so huge prompts still make guaranteed progress
        for other_sid, other in self._active_prefill.items():
            if other_sid != state.seq_id:
                other.prefill_wait_ticks += 1
        state.prefill_wait_ticks = 0

        # Allocate KV capacity & pin active chunk pages in VRAM during kernel execution
        pages = self.kv_pool.ensure_capacity_for_tokens(state.seq_id, end_pos, pin_new=False)
        first_chunk_page = start_pos // self.kv_pool.page_tokens
        active_chunk_pages = pages[first_chunk_page:]

        t0 = time.perf_counter()
        with self.kv_pool.pin_active(active_chunk_pages):
            tables, kv_lens = self.kv_pool.get_batch_page_tables([state.seq_id])
            ctrl = StepControl(
                seq_ids=[state.seq_id],
                positions=[start_pos],
                n_valid=1,
                is_prefill=True,
                kv_page_tables=tables,
                kv_lens=kv_lens,
            )
            mm = {state.seq_id: state.multimodal_embeds} if state.multimodal_embeds is not None else None
            results = self.runner.prefill_chunk(
                seq_ids=[state.seq_id],
                token_chunks=[token_chunk],
                start_positions=[start_pos],
                step_ctrl=ctrl,
                bucket_tokens=bucket_tokens,
                is_final_chunk=[is_final],
                sampling_params={state.seq_id: state.sampling},
                multimodal_embeds=mm,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        res = results[state.seq_id]
        state.prefill_cursor = end_pos
        state.prompt_ms += dt_ms
        self._total_prefill_tokens += chunk_len
        self._total_prefill_ms += dt_ms
        self._prefill_bucket_hist[bucket_tokens] = self._prefill_bucket_hist.get(bucket_tokens, 0) + 1

        if res.selected_cells is not None and len(res.selected_cells) > 0:
            self.kv_pool.promote_sparse_cells(state.seq_id, res.selected_cells, pin=False)

        if self.drafter is not None:
            tap_start = (end_pos - len(res.tap_hiddens)) if (res.tap_hiddens is not None and len(res.tap_hiddens) > 0) else start_pos
            self.drafter.on_prefill_taps(state.seq_id, token_chunk, res.tap_hiddens, tap_start)
        if res.last_hidden is not None:
            state.last_hidden = res.last_hidden
        if res.tap_hiddens is not None and len(res.tap_hiddens) > 0:
            state.last_tap_hidden = res.tap_hiddens[-1]

        report.did_prefill = True
        report.prefill_seq_id = state.seq_id
        report.prefill_tokens = chunk_len
        report.prefill_bucket = bucket_tokens

        # On final chunk, emit first_token BEFORE taking the checkpoint snapshot so TTFT is not delayed!
        first_tok_done = False
        if is_final:
            state.prefill_done_at = time.perf_counter()
            self._active_prefill.pop(state.seq_id, None)
            if res.first_token is not None:
                first_tok_done = self._append_generated_token_unlocked(state, res.first_token)
                report.decode_tokens_emitted += 1
                if not first_tok_done:
                    state.pending_anchor_token = res.first_token

        # Snapshot GDN+PLE recurrent checkpoint at periodic strides OR end of prompt (turn boundary)
        boundary = self.radix_cache.should_checkpoint(
            end_pos,
            state.last_checkpoint_pos,
            is_turn_boundary=is_final,
            is_tool_result=is_final and state.is_tool_result,
        )
        if boundary is not None:
            ckpt = self.runner.snapshot_recurrent(state.seq_id, end_pos, boundary)
            seq_pages = self.kv_pool.get_sequence_pages(state.seq_id)
            self.radix_cache.insert_prefix(state.prompt_tokens[:end_pos], seq_pages, checkpoint=ckpt)
            state.last_checkpoint_pos = end_pos

        if is_final:
            if first_tok_done:
                self._finish_sequence_unlocked(state, report)
                return
            else:
                state.pending_anchor_token = state.prompt_tokens[-1] if state.prompt_tokens else 0
            state.status = "decode"
            self._active_decode[state.seq_id] = state

    def _run_decode_batch_unlocked(self, report: StepReport) -> None:
        if not self._active_decode:
            return
        # Pack up to max(decode_buckets) or max_active_seqs active decode sequences
        batch_states = list(self._active_decode.values())
        max_b = max(self.decode_buckets[-1], self.max_active_seqs)
        if len(batch_states) > max_b:
            batch_states = batch_states[:max_b]

        supports_bd = getattr(self.runner, "supports_batched_decode_for", None)
        use_batched_no_draft = (
            len(batch_states) >= 2
            and callable(supports_bd)
            and bool(supports_bd(len(batch_states)))
        )

        seq_ids: List[int] = []
        input_tokens_batch: List[List[int]] = []
        positions: List[int] = []
        proposals: Dict[int, DraftProposal] = {}
        sampling_map: Dict[int, SamplingParams] = {}
        pages_to_pin: List[int] = []

        for st in batch_states:
            anchor = st.pending_anchor_token
            if anchor is None:
                anchor = st.generated_tokens[-1] if st.generated_tokens else (st.prompt_tokens[-1] if st.prompt_tokens else 0)
            pos = st.total_len
            draft_toks: List[int] = []
            if (
                not use_batched_no_draft
                and self.drafter is not None
                and (len(st.generated_tokens) + 1) < st.sampling.max_tokens
            ):
                prop = self.drafter.propose(
                    st.seq_id,
                    anchor,
                    pos,
                    st.context_tokens,
                    last_hidden=st.last_hidden,
                    tap_hidden=st.last_tap_hidden,
                )
                remaining_budget = max(0, st.sampling.max_tokens - len(st.generated_tokens) - 1)
                if prop.tokens:
                    draft_toks = list(prop.tokens[:remaining_budget])
                proposals[st.seq_id] = prop
                st.drafts_proposed += len(draft_toks)
                report.drafts_proposed += len(draft_toks)
                self._total_drafts_proposed += len(draft_toks)

            step_toks = [anchor] + draft_toks
            # Ensure KV pages exist for anchor + proposed draft tokens (including T<=8 / T<=16 JIT pad bucket)
            t_need = len(step_toks)
            if t_need > 1:
                t_need = 8 if t_need <= 8 else (16 if t_need <= 16 else t_need)
            pages = self.kv_pool.ensure_capacity_for_tokens(st.seq_id, pos + t_need)
            if pages:
                pages_to_pin.append(pages[-1])
                if len(pages) >= 2:
                    pages_to_pin.append(pages[-2])

            seq_ids.append(st.seq_id)
            input_tokens_batch.append(step_toks)
            positions.append(pos)
            sampling_map[st.seq_id] = st.sampling

        bucket_size = self.select_decode_bucket(len(seq_ids))
        t0 = time.perf_counter()
        with self.kv_pool.pin_active(pages_to_pin):
            tables, kv_lens = self.kv_pool.get_batch_page_tables(seq_ids, pad_rows=bucket_size)
            ctrl = StepControl(
                seq_ids=seq_ids,
                positions=positions,
                n_valid=len(seq_ids),
                is_prefill=False,
                kv_page_tables=tables,
                kv_lens=kv_lens,
            )
            outcomes = self.runner.decode_step(
                seq_ids=seq_ids,
                input_tokens=input_tokens_batch,
                positions=positions,
                step_ctrl=ctrl,
                bucket_size=bucket_size,
                sampling_params=sampling_map,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        report.did_decode = True
        report.decode_seq_ids = list(seq_ids)
        report.decode_bucket = bucket_size
        self._decode_bucket_hist[bucket_size] = self._decode_bucket_hist.get(bucket_size, 0) + 1

        for st, start_pos in zip(batch_states, positions):
            outcome = outcomes[st.seq_id]
            st.decode_ms += dt_ms
            st.drafts_accepted += outcome.n_drafts_accepted
            report.drafts_accepted += outcome.n_drafts_accepted
            self._total_drafts_accepted += outcome.n_drafts_accepted
            if outcome.last_hidden is not None:
                st.last_hidden = outcome.last_hidden
            if outcome.tap_hiddens is not None and len(outcome.tap_hiddens) > 0:
                st.last_tap_hidden = outcome.tap_hiddens[-1]

            if self.drafter is not None:
                if use_batched_no_draft:
                    runner_slots = getattr(self.runner, "_seq_slots", None)
                    if isinstance(runner_slots, dict) and st.seq_id in runner_slots:
                        new_ctx_pos = int(runner_slots[st.seq_id].model_pos)
                    else:
                        new_ctx_pos = max(0, int(start_pos) + len(outcome.accepted_tokens) - 1)
                    self._sync_drafter_after_batched_step(
                        self.drafter, st.seq_id, outcome, start_pos, new_ctx_pos
                    )
                else:
                    self.drafter.commit(st.seq_id, outcome, start_pos)

            finished = False
            for tok in outcome.accepted_tokens:
                report.decode_tokens_emitted += 1
                self._total_decode_tokens += 1
                done = self._append_generated_token_unlocked(st, int(tok))
                st.pending_anchor_token = int(tok)
                if done:
                    finished = True
                    break

            if finished:
                self._finish_sequence_unlocked(st, report)
            else:
                # Re-sync KV length to exact committed token count (trimmed if drafts rejected)
                self.kv_pool.ensure_capacity_for_tokens(st.seq_id, st.total_len)

        self._total_decode_ms += dt_ms

    @staticmethod
    def _sync_drafter_after_batched_step(
        drafter: DrafterProtocol,
        seq_id: int,
        outcome: VerifyOutcome,
        start_pos: int,
        new_ctx_pos: int,
    ) -> None:
        """Keep suffix and neural drafter state consistent across B>=2 batched steps."""
        if getattr(drafter, "name", "") == "none":
            return
        if hasattr(drafter, "suffix"):
            drafter.suffix.commit(seq_id, outcome, start_pos)
            last_prop = getattr(drafter, "_last_proposal", None)
            if isinstance(last_prop, dict):
                last_prop.pop(seq_id, None)
            last_src = getattr(drafter, "_last_source_kind", None)
            if isinstance(last_src, dict):
                last_src.pop(seq_id, None)
        elif getattr(drafter, "name", "") == "suffix" or hasattr(drafter, "_seqs"):
            drafter.commit(seq_id, outcome, start_pos)

        neural = getattr(drafter, "neural", drafter)
        if hasattr(neural, "_seq_slots") and hasattr(neural, "_update_context_gpu"):
            dslot = neural._seq_slots.get(seq_id)
            if dslot is not None:
                dslot.next_ctx_pos = int(new_ctx_pos)
        if hasattr(neural, "_seq_next_ctx_pos") and isinstance(neural._seq_next_ctx_pos, dict):
            neural._seq_next_ctx_pos[seq_id] = int(new_ctx_pos)
            last_prop_n = getattr(neural, "_last_proposal", None)
            if isinstance(last_prop_n, dict):
                last_prop_n.pop(seq_id, None)
        if hasattr(neural, "_seq_slots") and hasattr(neural, "_kv_only_batch"):
            mslot = neural._seq_slots.get(seq_id)
            if mslot is not None:
                mslot.pending_R_bf16 = None
                mslot.pending_cell = int(new_ctx_pos) - 1
                mslot.pending_written = True
        if hasattr(neural, "_last_hidden_by_seq") and isinstance(neural._last_hidden_by_seq, dict):
            last_prop_m = getattr(neural, "_last_proposal", None)
            if isinstance(last_prop_m, dict):
                last_prop_m.pop(seq_id, None)
            if outcome.last_hidden is not None:
                neural._last_hidden_by_seq[seq_id] = outcome.last_hidden

    def _append_generated_token_unlocked(self, state: SequenceState, token_id: int) -> bool:
        """Append one accepted token, emit stream event, and return True if sequence reached stop."""
        if token_id in state.eos_token_ids:
            state.finish_reason = "stop"
            return True
        state.generated_tokens.append(token_id)
        self._emit_token_event(state, token_id)
        if len(state.generated_tokens) >= state.sampling.max_tokens:
            state.finish_reason = "length"
            return True
        return False

    def _finish_sequence_unlocked(self, state: SequenceState, report: StepReport) -> None:
        state.status = "done"
        state.finished_at = time.perf_counter()
        self._active_decode.pop(state.seq_id, None)
        self._active_prefill.pop(state.seq_id, None)

        # Save final turn-boundary GDN+PLE checkpoint into RadixPrefixCache for multi-turn reuse
        full_tokens = state.context_tokens
        if len(full_tokens) > state.last_checkpoint_pos:
            seq_pages = self.kv_pool.ensure_capacity_for_tokens(state.seq_id, len(full_tokens))
            ckpt = self.runner.snapshot_recurrent(state.seq_id, len(full_tokens), "turn")
            self.radix_cache.insert_prefix(full_tokens, seq_pages, checkpoint=ckpt)
            state.last_checkpoint_pos = len(full_tokens)

        self._release_seq_resources_unlocked(state.seq_id)
        self._completed += 1
        report.completed_req_ids.append(state.req_id)
        self._emit_done_event(state)

    def step(self) -> StepReport:
        """Advance scheduler by one continuous-batching step (admit + decode + interleaved prefill)."""
        t0 = time.perf_counter()
        self._step_started_at = t0
        report = StepReport()
        try:
            return self._step_inner(t0, report)
        finally:
            self._step_started_at = None

    def _step_inner(self, t0: float, report: StepReport) -> StepReport:
        with self._lock:
            self._drain_ingress_unlocked()
            unparked = self._unpark_waiting_unlocked()
            report.admitted_req_ids = unparked + self._admit_waiting_unlocked()

            # Interleave active decode FIRST so interactive streams never starve during long prefill
            if self._active_decode:
                self._run_decode_batch_unlocked(report)

            # Re-admit if decode completions freed active slots
            if (len(self._active_prefill) + len(self._active_decode)) < self.max_active_seqs and self._channel_rr:
                report.admitted_req_ids.extend(self._admit_waiting_unlocked())

            # Run ONE bounded chunk of the highest-priority (short-turn-first + aged) prefill
            next_pf = self._pick_next_prefill_unlocked()
            if next_pf is not None:
                self._run_prefill_chunk_unlocked(next_pf, report)

            self._steps += 1
            report.step_ms = (time.perf_counter() - t0) * 1000.0
            self._stats_snapshot = self._build_stats_unlocked()
            if not (self._active_decode or self._active_prefill or self._channel_rr or self._parked_seqs):
                self._wakeup.notify_all()
        return report

    def has_pending_work(self) -> bool:
        with self._ingress_lock:
            if self._pending_submits or self._pending_cancels:
                return True
        with self._lock:
            return bool(self._active_decode or self._active_prefill or self._channel_rr or self._parked_seqs)

    def run_until_idle(self, max_steps: int = 100_000) -> List[StepReport]:
        """Drive scheduler synchronously until all queued & active work completes."""
        reports: List[StepReport] = []
        for _ in range(max_steps):
            if not self.has_pending_work():
                break
            reports.append(self.step())
        return reports

    # ------------------------------------------------------------------
    # Background Worker Loop (for HTTP/SSE Server)
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._loop,
                name="flash-next-scheduler",
                daemon=True,
            )
            self._worker_thread.start()
            if self._prefetch_thread is None or not self._prefetch_thread.is_alive():
                self._prefetch_thread = threading.Thread(
                    target=self._prefetch_loop,
                    name="flash-next-prefetch",
                    daemon=True,
                )
                self._prefetch_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._prefetch_ev.set()
        if self._lock.acquire(timeout=0.5):
            try:
                self._wakeup.notify_all()
            finally:
                self._lock.release()
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    def _fail_active_sequences_on_error(self, exc: Exception) -> None:
        err_msg = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self._drain_ingress_unlocked()
            failed_states = list(self._active_prefill.values()) + list(self._active_decode.values())
            for st in failed_states:
                st.status = "error"
                st.finish_reason = "error"
                st.error = err_msg
                st.finished_at = time.perf_counter()
                self._active_prefill.pop(st.seq_id, None)
                self._active_decode.pop(st.seq_id, None)
                try:
                    self._release_seq_resources_unlocked(st.seq_id)
                except Exception:
                    pass
                self._emit_done_event(st)
            self._stats_snapshot = self._build_stats_unlocked()
            self._wakeup.notify_all()
        # Synchronize all GPUs before reclaiming cached GPU slabs so subsequent requests recover cleanly
        try:
            devs = getattr(self.runner, "devices", None)
            if devs:
                from tinygrad import Device
                for d in devs:
                    try:
                        Device[d].synchronize()
                    except Exception:
                        pass
            gc.collect()
            if devs:
                from tinygrad import Device
                for d in devs:
                    alloc = getattr(Device[d], "allocator", None)
                    if alloc is not None and hasattr(alloc, "free_cache"):
                        alloc.free_cache()
        except Exception:
            pass

    def _schedule_async_prefetch(self, page_ids: Sequence[int], max_promote: int = 128) -> None:
        """Queue non-blocking background DDR4->VRAM prefix prefetch (SGLang HiCache pattern)."""
        if not page_ids or self._prefetch_thread is None or not self._prefetch_thread.is_alive():
            return
        self._prefetch_q.append((list(page_ids[-max_promote:]), int(max_promote)))
        self._prefetch_ev.set()

    def _prefetch_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._prefetch_q:
                self._prefetch_ev.wait(timeout=0.1)
                self._prefetch_ev.clear()
                continue
            try:
                pids, max_p = self._prefetch_q.popleft()
            except IndexError:
                continue
            try:
                promoted = self.kv_pool.prefetch_prefix_pages(pids, max_promote=max_p)
                if promoted > 0:
                    self._async_prefetches += promoted
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            if not self.has_pending_work():
                self._wake_event.wait(timeout=0.05)
                if self._stop_event.is_set():
                    break
                if not self.has_pending_work():
                    continue
            try:
                self.step()
            except Exception as exc:
                print(f"[flash-next-scheduler] ERROR in step(): {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                self._fail_active_sequences_on_error(exc)
                msg = str(exc)
                if any(k in msg for k in ("MMU fault", "HW fault", "device hang", "AMD hang", "memory_lost", "failed with 1")):
                    import os as _os
                    print(f"[flash-next-fatal] Unrecoverable GPU fault ({msg}); exiting for clean auto-restart.", file=sys.stderr, flush=True)
                    _os._exit(2)

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------
    def _build_stats_unlocked(self) -> Dict[str, Any]:
        queued_total = sum(len(q) for q in self._channel_queues.values())
        active_channels = {
            *(st.channel_id for st in self._active_decode.values()),
            *(st.channel_id for st in self._active_prefill.values()),
            *self._channel_queues.keys(),
        }
        accept_rate = (
            self._total_drafts_accepted / self._total_drafts_proposed
            if self._total_drafts_proposed > 0
            else 0.0
        )
        prefill_tps = (
            self._total_prefill_tokens / (self._total_prefill_ms / 1000.0)
            if self._total_prefill_ms > 0
            else 0.0
        )
        decode_tps = (
            self._total_decode_tokens / (self._total_decode_ms / 1000.0)
            if self._total_decode_ms > 0
            else 0.0
        )
        return {
            "steps": self._steps,
            "worker_alive": bool(self._worker_thread is None or self._worker_thread.is_alive()),
            "active_decode_seqs": len(self._active_decode),
            "active_prefill_seqs": len(self._active_prefill),
            "queued_seqs": queued_total,
            "active_channels": len(active_channels),
                "completed_requests": self._completed,
                "cancelled_requests": self._cancelled,
            "total_prefill_tokens": self._total_prefill_tokens,
            "total_decode_tokens": self._total_decode_tokens,
                "prompt_tokens_per_second": round(prefill_tps, 1),
                "decode_tokens_per_second": round(decode_tps, 1),
                "drafts_proposed": self._total_drafts_proposed,
                "drafts_accepted": self._total_drafts_accepted,
            "drafter_acceptance_rate": round(accept_rate, 4),
            "decode_bucket_hist": dict(self._decode_bucket_hist),
            "prefill_bucket_hist": dict(self._prefill_bucket_hist),
        }

    def stats(self) -> Dict[str, Any]:
        if self._lock.acquire(blocking=False):
            try:
                snap = self._build_stats_unlocked()
                self._stats_snapshot = snap
                return dict(snap)
            finally:
                self._lock.release()
        snap = self._stats_snapshot
        if snap is not None:
            out = dict(snap)
            out["worker_alive"] = bool(self._worker_thread is None or self._worker_thread.is_alive())
            return out
        return {
            "steps": self._steps,
            "worker_alive": bool(self._worker_thread is None or self._worker_thread.is_alive()),
            "active_decode_seqs": 0,
            "active_prefill_seqs": 0,
            "queued_seqs": 0,
            "active_channels": 0,
            "completed_reqs": self._completed,
            "cancelled_reqs": self._cancelled,
            "total_prefill_tokens": self._total_prefill_tokens,
            "total_decode_tokens": self._total_decode_tokens,
            "total_drafts_proposed": self._total_drafts_proposed,
            "total_drafts_accepted": self._total_drafts_accepted,
            "drafter_acceptance_rate": 0.0,
            "prompt_tokens_per_second": 0.0,
            "decode_tokens_per_second": 0.0,
            "decode_bucket_hist": {},
            "prefill_bucket_hist": {},
        }


# ----------------------------------------------------------------------
# CPU Reference / Mock BackendRunner & Mock Drafter (for Wave 1 tests & dry-runs)
# ----------------------------------------------------------------------
class MockBackendRunner:
    """Deterministic CPU-only BackendRunner for testing scheduling, Radix checkpoints & HTTP/SSE."""

    def __init__(
        self,
        model_cfg: Optional[ModelConfig] = None,
        *,
        eos_token_id: int = 248046,
        response_fn: Optional[Callable[[int, List[int]], List[int]]] = None,
        checkpoint_nbytes: int = 1024,
        step_delay_s: float = 0.0,
    ) -> None:
        self.model_cfg = model_cfg or ModelConfig()
        self.eos_token_id = eos_token_id
        self.response_fn = response_fn
        self.checkpoint_nbytes = checkpoint_nbytes
        self.step_delay_s = step_delay_s

        self._seq_history: Dict[int, List[int]] = {}
        self._seq_script: Dict[int, Deque[int]] = {}
        self._seq_pos: Dict[int, int] = {}
        self.prefill_calls: List[Dict[str, Any]] = []
        self.decode_calls: List[Dict[str, Any]] = []
        self.restored_checkpoints: List[Tuple[int, int, Optional[str]]] = []

    def _compute_state_tag(self, tokens: Sequence[int]) -> str:
        # Lightweight deterministic rolling hash representing exact GDN+PLE recurrent state
        h = 1469598103934665603
        for t in tokens:
            h ^= (int(t) + 0x9E3779B9)
            h = (h * 1099511628211) & ((1 << 64) - 1)
        return f"gdn:{len(tokens)}:{h:016x}"

    def _init_script(self, seq_id: int) -> None:
        if seq_id in self._seq_script:
            return
        hist = self._seq_history.get(seq_id, [])
        if self.response_fn is not None:
            toks = list(self.response_fn(seq_id, hist))
        else:
            # Deterministic synthetic tokens ending with EOS
            base = (sum(hist[-16:]) % 500) + 100
            toks = [base + i for i in range(6)] + [self.eos_token_id]
        self._seq_script[seq_id] = deque(toks)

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
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        self.prefill_calls.append(
            {
                "seq_ids": list(seq_ids),
                "chunk_lens": [len(c) for c in token_chunks],
                "start_positions": list(start_positions),
                "bucket_tokens": bucket_tokens,
                "n_valid": step_ctrl.n_valid,
            }
        )
        out: Dict[int, PrefillResult] = {}
        for sid, chunk, pos, final in zip(seq_ids, token_chunks, start_positions, is_final_chunk):
            hist = self._seq_history.setdefault(sid, [])
            if len(hist) != pos:
                # Truncate or pad only if mock restored a checkpoint without full token list
                hist[:] = hist[:pos] + [0] * max(0, pos - len(hist))
            hist.extend(chunk)
            self._seq_pos[sid] = pos + len(chunk)
            first_tok: Optional[int] = None
            if final:
                self._init_script(sid)
                if self._seq_script[sid]:
                    first_tok = self._seq_script[sid].popleft()
                    if first_tok != self.eos_token_id:
                        hist.append(first_tok)
                        self._seq_pos[sid] += 1
            out[sid] = PrefillResult(
                seq_id=sid,
                n_tokens_processed=len(chunk),
                first_token=first_tok,
                last_hidden=np.full(16, float(len(hist)), dtype=np.float32),
                tap_hiddens=np.zeros((len(chunk), 5, 16), dtype=np.float32),
            )
        return out

    def decode_step(
        self,
        seq_ids: List[int],
        input_tokens: List[List[int]],
        positions: List[int],
        step_ctrl: StepControl,
        bucket_size: int,
        sampling_params: Dict[int, SamplingParams],
    ) -> Dict[int, VerifyOutcome]:
        if self.step_delay_s > 0:
            time.sleep(self.step_delay_s)
        self.decode_calls.append(
            {
                "seq_ids": list(seq_ids),
                "input_lens": [len(t) for t in input_tokens],
                "bucket_size": bucket_size,
                "n_valid": step_ctrl.n_valid,
            }
        )
        out: Dict[int, VerifyOutcome] = {}
        for sid, step_toks in zip(seq_ids, input_tokens):
            self._init_script(sid)
            script = self._seq_script[sid]
            hist = self._seq_history.setdefault(sid, [])
            drafts = step_toks[1:]
            accepted: List[int] = []
            n_acc = 0
            # Verify each proposed draft token against target script
            for d in drafts:
                target = script[0] if script else self.eos_token_id
                if d == target:
                    if script:
                        script.popleft()
                    accepted.append(d)
                    n_acc += 1
                    if d == self.eos_token_id:
                        break
                    hist.append(d)
                else:
                    # Mismatch: emit correction token from target and stop
                    if script:
                        script.popleft()
                    accepted.append(target)
                    if target != self.eos_token_id:
                        hist.append(target)
                    break
            else:
                # All drafts accepted (or no drafts proposed): emit 1 bonus/normal target token
                bonus = script.popleft() if script else self.eos_token_id
                accepted.append(bonus)
                if bonus != self.eos_token_id:
                    hist.append(bonus)

            self._seq_pos[sid] = len(hist)
            out[sid] = VerifyOutcome(
                accepted_tokens=accepted,
                n_drafts_proposed=len(drafts),
                n_drafts_accepted=n_acc,
                last_hidden=np.full(16, float(len(hist)), dtype=np.float32),
            )
        return out

    def snapshot_recurrent(
        self,
        seq_id: int,
        pos: int,
        boundary_kind: BoundaryKind,
    ) -> RecurrentCheckpoint:
        hist = self._seq_history.get(seq_id, [])[:pos]
        tag = self._compute_state_tag(hist)
        # Store compact verification array carrying exact token prefix checksum
        state_vec = np.array([pos, len(hist)], dtype=np.int64)
        return RecurrentCheckpoint.create(
            pos=pos,
            model_cfg=self.model_cfg,
            dtype="fp32",
            boundary_kind=boundary_kind,
            gdn_state=state_vec,
            nbytes_override=self.checkpoint_nbytes,
            state_tag=tag,
        )

    def restore_recurrent(self, seq_id: int, checkpoint: RecurrentCheckpoint) -> None:
        self._seq_pos[seq_id] = checkpoint.pos
        # Preserve pos placeholder history so mock tracks length accurately
        self._seq_history[seq_id] = [0] * checkpoint.pos
        self._seq_script.pop(seq_id, None)
        self.restored_checkpoints.append((seq_id, checkpoint.pos, checkpoint.state_tag))

    def release_sequence(self, seq_id: int) -> None:
        self._seq_history.pop(seq_id, None)
        self._seq_script.pop(seq_id, None)
        self._seq_pos.pop(seq_id, None)


class MockSuffixDrafter:
    """Lightweight CPU DrafterProtocol implementation for testing speculative verify hooks."""

    def __init__(self, propose_fn: Optional[Callable[[int, int, Sequence[int]], List[int]]] = None, max_draft: int = 3) -> None:
        self.name = "mock_suffix"
        self._propose_fn = propose_fn
        self._max_draft = max_draft
        self.proposed = 0
        self.accepted = 0
        self.prefill_taps_seen = 0
        self.commits_seen = 0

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
        self.prefill_taps_seen += len(tokens)

    def propose(
        self,
        seq_id: int,
        anchor_token: int,
        pos: int,
        context_tokens: Sequence[int],
        last_hidden: Optional[np.ndarray] = None,
        tap_hidden: Optional[np.ndarray] = None,
    ) -> DraftProposal:
        if self._propose_fn is not None:
            toks = list(self._propose_fn(seq_id, anchor_token, context_tokens))[: self._max_draft]
        else:
            toks = [anchor_token + i + 1 for i in range(self._max_draft)]
        self.proposed += len(toks)
        return DraftProposal(
            tokens=toks,
            confidences=[0.9] * len(toks),
            source=self.name,
            draft_ms=0.05,
        )

    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None:
        self.commits_seen += 1
        self.accepted += outcome.n_drafts_accepted

    def stats(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "proposed": self.proposed,
            "accepted": self.accepted,
            "acceptance_rate": round(self.accepted / self.proposed, 4) if self.proposed else 0.0,
            "prefill_taps_seen": self.prefill_taps_seen,
            "commits_seen": self.commits_seen,
        }

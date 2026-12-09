"""Shared interfaces and data structures across loaders, kernels, KV pool, drafters, and scheduler."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple
import numpy as np


@dataclass
class DraftProposal:
    """Draft tokens proposed by any Drafter backend."""
    tokens: List[int]
    confidences: List[float]
    source: str                              # "dflash2", "mtp", "suffix", "none"
    draft_ms: float = 0.0
    candidate_ids: Optional[np.ndarray] = None  # optional top-K metadata


@dataclass
class VerifyOutcome:
    """Result of target-model verification over [anchor] + draft_tokens."""
    accepted_tokens: List[int]               # includes 0..K accepted drafts + 1 bonus/correction token
    n_drafts_proposed: int
    n_drafts_accepted: int
    tap_hiddens: Optional[np.ndarray] = None # [n_accepted, 5, n_embd] taps at layers (5,15,25,35,45) for DFlash2
    last_hidden: Optional[np.ndarray] = None # [n_embd] final hidden state for MTP


@dataclass
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    max_tokens: int = 4096
    stop: Tuple[str, ...] = ()
    seed: Optional[int] = None


@dataclass
class StepControl:
    """Per-row execution metadata passed to JIT-captured decode/verify/prefill kernels."""
    seq_ids: List[int]
    positions: List[int]
    n_valid: int
    is_prefill: bool
    kv_page_tables: Optional[np.ndarray] = None  # [batch_rows, max_pages] int32
    kv_lens: Optional[np.ndarray] = None         # [batch_rows] int32


class DrafterProtocol(Protocol):
    name: str
    def vram_bytes_per_card(self) -> int: ...
    def reset_sequence(self, seq_id: int) -> None: ...
    def on_prefill_taps(self, seq_id: int, tokens: Sequence[int], tap_hiddens: Optional[np.ndarray], start_pos: int) -> None: ...
    def propose(self, seq_id: int, anchor_token: int, pos: int, context_tokens: Sequence[int],
                last_hidden: Optional[np.ndarray] = None, tap_hidden: Optional[np.ndarray] = None) -> DraftProposal: ...
    def commit(self, seq_id: int, outcome: VerifyOutcome, start_pos: int) -> None: ...
    def stats(self) -> Dict[str, Any]: ...

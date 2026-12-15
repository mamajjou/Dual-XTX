"""100% CPU-only (DEV=CPU) test suite for FlashNextEngine, GTTMailboxCluster,
AMDTwoTierKVBacking, SequenceSlotState, CLI, and gfx1100 Ops.PROGRAM UOp graphs.

NEVER touches /dev/kfd, /dev/dri, or any GPU device.
Runnable via BOTH:
  ~/turboqwen/tinygrad/.venv/bin/python -m unittest -v tests/test_engine_cpu.py
  /usr/bin/python3 -m pytest -v tests/test_engine_cpu.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import Dict, List

# CRITICAL: Enforce CPU-only mode BEFORE importing tinygrad
os.environ["DEV"] = "CPU"

# Ensure repo & tinygrad are on sys.path for /usr/bin/python3 -m pytest
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
try:
    import tinygrad  # noqa: F401
except ImportError:
    _TG_DIR = "/home/mamajjou/turboqwen/tinygrad"
    if os.path.isdir(_TG_DIR) and _TG_DIR not in sys.path:
        sys.path.insert(0, _TG_DIR)

import numpy as np
from tinygrad import Tensor
from tinygrad.uop.ops import Ops

from flash_next import cli as flash_cli
from flash_next.config import EngineConfig, KVPoolConfig, ModelConfig
from flash_next.drafters import verify_speculative_step
from flash_next.engine import (
    AMDTwoTierKVBacking,
    DEFAULT_DFLASH2_TAP_LAYERS,
    FlashNextEngine,
    GTTMailboxCluster,
    PAGE_ALIGN,
    _df2_tap_mean_src,
    _gtt_tag_bump_src,
    _hc_init_r_src,
    _q8_0_emb_lookup_src,
    merge_topk_two_ranks,
    quantize_tq2_t,
    verify_speculative_step_topk,
)
from flash_next.kernels.compiler import MAX_LDS_BYTES, SUPPORTED_AMD_RELOCS, compile_and_inspect_gfx1100
from flash_next.interfaces import SamplingParams, StepControl
from flash_next.kv.paged_pool import PagedKVPool
from flash_next.reference import ReferenceFlashNextModel, hc_init, hc_read, hc_write, ple_layer_forward, scaled_test_config, tq2_t_dequant
from flash_next.vision import ElasticVisionManager


def _contains_program_uop(t: Tensor) -> bool:
    for u in t.uop.toposort():
        if u.op is Ops.PROGRAM:
            return True
        if u.op is Ops.CALL and len(u.src) > 0 and u.src[0].op is Ops.PROGRAM:
            return True
    return False


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom <= 1e-18:
        return 1.0
    return float(np.dot(af, bf) / denom)


# ---------------------------------------------------------------------------
# 1. GTTMailboxCluster Alignment, Non-Overlap & VA Descriptor Tests
# ---------------------------------------------------------------------------
class TestGTTMailboxClusterCPU(unittest.TestCase):
    def test_full_4k_alignment_zero_overlap_and_exact_budgets(self) -> None:
        with GTTMailboxCluster(
            ("CPU", "CPU"),
            n_embd=2560,
            max_decode_t=32,
            max_prefill_t=4096,
            max_draft_t=16,
            lm_topk=64,
        ) as mbox:
            self.assertFalse(mbox.is_amd_dual)
            self.assertEqual(mbox.base_va % PAGE_ALIGN, 0, "Base GTT VA must be 4096B aligned")
            self.assertEqual(mbox.err_va % PAGE_ALIGN, 0, "Watchdog err_va must be 4096B aligned")
            self.assertEqual(mbox.total_bytes % PAGE_ALIGN, 0)

            summary = mbox.layout_summary()
            self.assertTrue(summary["base_aligned_4k"])

            # Verify exact per-slot byte budgets
            dec = mbox.regions["decode_bf16"]
            self.assertEqual(dec.data_slot_stride, 32 * 2560 * 2)  # 163,840 B (40 pages)

            pf0 = mbox.regions["prefill_q8_0"]
            pf1 = mbox.regions["prefill_q8_1"]
            # 2560 / 128 = 20 groups * 144 B/group = 2880 B/tok -> 4096 * 2880 = 11,796,480 B
            self.assertEqual(pf0.data_slot_stride, 4096 * 2880)
            self.assertEqual(pf1.data_slot_stride, 4096 * 2880)

            lm = mbox.regions["lm_head"]
            self.assertEqual(lm.data_slot_stride, 32 * 64 * 8)  # 16,384 B (4 pages)

            dr = mbox.regions["drafter_bf16"]
            self.assertEqual(dr.data_slot_stride, 16 * 2560 * 2)  # 81,920 B (20 pages)

            # Verify every single sub-slot is 4096B aligned and pairwise disjoint
            intervals: List[tuple[int, int, str]] = []
            for name, reg in mbox.regions.items():
                for field_name, off in (
                    ("region_start", reg.region_start),
                    ("r0_data", reg.r0_data_off),
                    ("r1_data", reg.r1_data_off),
                    ("r0_flag", reg.r0_flag_off),
                    ("r1_flag", reg.r1_flag_off),
                ):
                    self.assertEqual(off % PAGE_ALIGN, 0, f"{name}.{field_name} not 4096B aligned")
                self.assertEqual(reg.data_slot_stride % PAGE_ALIGN, 0)
                self.assertEqual((reg.flag_stride_u32 * 4) % PAGE_ALIGN, 0)
                f_bytes = reg.flag_stride_u32 * 4
                intervals.extend(
                    [
                        (reg.r0_data_off, reg.r0_data_off + 2 * reg.data_slot_stride, f"{name}.r0_data"),
                        (reg.r1_data_off, reg.r1_data_off + 2 * reg.data_slot_stride, f"{name}.r1_data"),
                        (reg.r0_flag_off, reg.r0_flag_off + 2 * f_bytes, f"{name}.r0_flag"),
                        (reg.r1_flag_off, reg.r1_flag_off + 2 * f_bytes, f"{name}.r1_flag"),
                    ]
                )
            intervals.append((mbox.err_off, mbox.err_off + PAGE_ALIGN, "err_page"))
            intervals.sort(key=lambda x: x[0])
            for (s0, e0, n0), (s1, e1, n1) in zip(intervals, intervals[1:]):
                self.assertLessEqual(e0, s1, f"Overlap between {n0} [{s0},{e0}) and {n1} [{s1},{e1})")

            # Verify rank-0 / rank-1 VA table symmetry
            for rname in GTTMailboxCluster.REGION_NAMES:
                v0 = mbox.va_table_values(rname, 0)
                v1 = mbox.va_table_values(rname, 1)
                self.assertEqual(v0[0], v1[1], f"{rname}: r0.my_data must equal r1.peer_data")
                self.assertEqual(v0[1], v1[0], f"{rname}: r0.peer_data must equal r1.my_data")
                self.assertEqual(v0[2], v1[3], f"{rname}: r0.my_flag must equal r1.peer_flag")
                self.assertEqual(v0[3], v1[2], f"{rname}: r0.peer_flag must equal r1.my_flag")
                self.assertEqual(v0[4], v1[4], f"{rname}: err_va must match")
                self.assertEqual(v0[7], 0)
                self.assertEqual(v1[7], 1)

                t0 = mbox.va_table(rname, 0)
                t1 = mbox.va_table(rname, 1)
                self.assertEqual(t0.shape, (8,))
                self.assertEqual(t1.shape, (8,))
                self.assertEqual(t0.numpy().tolist(), list(v0))
                self.assertEqual(t1.numpy().tolist(), list(v1))

            # Watchdog & monotonic tag bump
            self.assertEqual(mbox.read_watchdog_error(), 0)
            self.assertEqual(mbox.bump_tags(), 1)
            self.assertEqual(int(mbox.tag_buf(0).numpy()[0]), 1)
            self.assertEqual(int(mbox.tag_buf(1).numpy()[0]), 1)
            self.assertEqual(mbox.bump_tags(), 2)
            self.assertEqual(int(mbox.tag_buf(0).numpy()[0]), 2)

        with self.assertRaises(RuntimeError):
            mbox.read_watchdog_error()


# ---------------------------------------------------------------------------
# 2. AMDTwoTierKVBacking CPU Tests (k8v4, t3tcq, Demote/Promote, CoW, Elastic)
# ---------------------------------------------------------------------------
class TestAMDTwoTierKVBackingCPU(unittest.TestCase):
    def _run_codec_roundtrip(self, codec: str) -> None:
        mcfg = scaled_test_config()
        kv_cfg = KVPoolConfig(codec=codec, page_tokens=64, max_context=1024)  # type: ignore[arg-type]
        backing = AMDTwoTierKVBacking.from_pool_config(
            mcfg,
            kv_cfg,
            devices=("CPU", "CPU"),
            tp_size=2,
            vram_pages_override=8,
            ram_pages_override=16,
            lazy_ram=True,
        )
        pool = PagedKVPool(
            mcfg,
            kv_cfg,
            tp_size=2,
            vram_pages_override=8,
            ram_pages_override=16,
            indexer_vram_pages_override=backing.idx_vram_slots,
            backing=backing,
        )
        rng = np.random.default_rng(7)
        try:
            # Verify layer-major Tensor views match exact byte geometry
            for r in range(2):
                for q in range(mcfg.n_qsa_layers):
                    kv_t = backing.kv_layer_tensor(r, q)
                    self.assertEqual(kv_t.numel(), backing.vram_slots * backing.layer_page_bytes)
                    idx_t = backing.idx_layer_tensor(r, q)
                    self.assertEqual(idx_t.shape[1], mcfg.idx_key_dim)

            # Allocate a sequence with 2 pages, write unique bytes, demote -> promote, verify bit-exact
            pool.create_sequence(1)
            pages = pool.ensure_capacity_for_tokens(1, 128)
            self.assertEqual(len(pages), 2)
            payload0 = rng.integers(0, 255, size=backing.tp_size * backing.kv_page_bytes_per_card, dtype=np.uint8)
            idx0 = rng.integers(0, 255, size=backing.idx_page_bytes_per_card, dtype=np.uint8)
            pool.write_page_data(pages[0], payload0, idx0)

            got_kv, got_idx = pool.read_page_data(pages[0])
            np.testing.assert_array_equal(got_kv, payload0)
            np.testing.assert_array_equal(got_idx, idx0)

            # Demote page 0 to Tier-2 RAM and verify bit-exact read + re-promotion
            self.assertTrue(pool.demote_page(pages[0], demote_indexer=True))
            self.assertEqual(pool.get_page(pages[0]).tier, "ram")
            got_kv_ram, got_idx_ram = pool.read_page_data(pages[0])
            np.testing.assert_array_equal(got_kv_ram, payload0)
            np.testing.assert_array_equal(got_idx_ram, idx0)

            self.assertTrue(pool.promote_page(pages[0], promote_indexer=True))
            self.assertEqual(pool.get_page(pages[0]).tier, "vram")
            got_kv_back, got_idx_back = pool.read_page_data(pages[0])
            np.testing.assert_array_equal(got_kv_back, payload0)
            np.testing.assert_array_equal(got_idx_back, idx0)
            self.assertGreaterEqual(backing.vram_to_ram_copies, 1)
            self.assertGreaterEqual(backing.ram_to_vram_copies, 1)

            # CoW copy via sequence fork + append on shared partial page
            pool.create_sequence(2)
            p2 = pool.ensure_capacity_for_tokens(2, 65)  # 2nd page is partial (1 token)
            payload_p = rng.integers(0, 255, size=backing.tp_size * backing.kv_page_bytes_per_card, dtype=np.uint8)
            pool.write_page_data(p2[1], payload_p)
            pool.fork_sequence(2, 3)
            p3 = pool.ensure_capacity_for_tokens(3, 66)  # triggers CoW copy on partial page!
            self.assertNotEqual(p3[1], p2[1])
            self.assertGreaterEqual(backing.cow_copies, 1)
            cow_kv, _ = pool.read_page_data(p3[1])
            np.testing.assert_array_equal(cow_kv, payload_p)

            # Zero VRAM page
            slot_z = pool.get_page(p3[1]).slot
            backing.zero_vram_page(slot_z)
            self.assertTrue(np.all(backing.read_kv("vram", slot_z) == 0))

            # Elastic Vision shrink & restore
            orig_bytes = backing.vram_kv_bytes_per_card
            shrunk_bytes = pool.shrink_vram_by_bytes(2 * backing.kv_page_bytes_per_card)
            self.assertGreater(shrunk_bytes, 0)
            new_active = backing.resize_vram(backing.vram_slots - 2)
            self.assertLess(new_active, orig_bytes)
            restored = pool.restore_vram()
            self.assertEqual(restored, shrunk_bytes)
            restored_backing = backing.resize_vram(backing.vram_slots)
            self.assertEqual(restored_backing, orig_bytes)
            pool.verify_invariants()
        finally:
            backing.close()

    def test_k8v4_backing_lifecycle(self) -> None:
        self._run_codec_roundtrip("k8v4")

    def test_t3tcq_backing_lifecycle(self) -> None:
        self._run_codec_roundtrip("t3tcq")


# ---------------------------------------------------------------------------
# 3. Reference Parity, Strata Tap Contract, Spec Rollback & Checkpoint Tests
# ---------------------------------------------------------------------------
class TestReferenceParityAndRollbackCPU(unittest.TestCase):
    def test_tq2_t_quantize_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        w = (rng.standard_normal((16, 256)) * 0.08).astype(np.float32)
        q = quantize_tq2_t(w)
        self.assertEqual(q.shape, (16, 2 * 34))
        dq = tq2_t_dequant(q, mode="f16")
        self.assertEqual(dq.shape, w.shape)
        self.assertGreater(_cosine(w, dq), 0.90)

    def test_fp32_and_quantized_tp2_reference_parity_and_strata_taps(self) -> None:
        mcfg = scaled_test_config()
        ref = ReferenceFlashNextModel(mcfg, seed=17, max_seq=128, use_hadamard=True)
        tokens = [3, 19, 42, 7, 101, 55, 12, 88, 200, 14]

        # Run reference TP=1 oracle
        ref_st = ref.init_state()
        ref_logits = ref.forward_sequence(tokens, ref_st, use_chunk_wy=True, chunk_size=16)

        # 1. Exact FP32 TP=2 engine parity
        with FlashNextEngine.from_reference_model(
            ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False
        ) as eng_fp32:
            eng_logits, eng_h, eng_taps = eng_fp32.forward_tokens_logits(0, tokens, is_prefill=True)
            max_abs = float(np.max(np.abs(eng_logits - ref_logits)))
            self.assertLess(max_abs, 1e-4, f"FP32 TP=2 parity drift too large: {max_abs}")
            self.assertGreater(_cosine(eng_logits, ref_logits), 0.999999)
            # Tap shape: [T, 5, n_embd] (non-zero finite values matching Strata mean_c(R'_l))
            self.assertEqual(eng_taps.shape, (len(tokens), len(DEFAULT_DFLASH2_TAP_LAYERS), mcfg.n_embd))
            self.assertTrue(np.all(np.isfinite(eng_taps)))
            self.assertGreater(float(np.linalg.norm(eng_taps)), 0.0)
            self.assertEqual(eng_h.shape, (len(tokens), mcfg.n_embd))

        # 2. Quantized Q8_0 TP=2 engine parity
        with FlashNextEngine.from_reference_model(
            ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=True, expert_quant="q8_0"
        ) as eng_q8:
            q8_logits, _, _ = eng_q8.forward_tokens_logits(0, tokens, is_prefill=True)
            self.assertGreater(_cosine(q8_logits, ref_logits), 0.99)
            self.assertGreater(eng_q8.generic_shards[0].quantized_q8_bytes, 0)

    def test_speculative_rollback_exact_equivalence(self) -> None:
        """Speculative verification with 0/partial/full acceptance must match sequential decode bit-for-bit."""
        mcfg = scaled_test_config()
        ref = ReferenceFlashNextModel(mcfg, seed=29, max_seq=128, use_hadamard=True)
        prompt = [5, 12, 33, 44, 61, 80]
        sp = SamplingParams(temperature=0.0, max_tokens=16)

        # Ground truth: un-speculated sequential decode via FlashNextEngine
        with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng_seq:
            ctrl = StepControl(seq_ids=[1], positions=[0], n_valid=1, is_prefill=True)
            pf = eng_seq.prefill_chunk([1], [prompt], [0], ctrl, 64, [True], {1: sp})[1]
            seq_tokens = [pf.first_token]
            anchor = pf.first_token
            for step in range(6):
                d_ctrl = StepControl(seq_ids=[1], positions=[len(prompt) + len(seq_tokens)], n_valid=1, is_prefill=False)
                out = eng_seq.decode_step([1], [[anchor]], [len(prompt) + len(seq_tokens)], d_ctrl, 1, {1: sp})[1]
                seq_tokens.extend(out.accepted_tokens)
                anchor = out.accepted_tokens[-1]

        # Speculative run exercising reject-all (accept=0), partial accept (accept=1), and accept-all!
        with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng_spec:
            ctrl = StepControl(seq_ids=[1], positions=[0], n_valid=1, is_prefill=True)
            pf = eng_spec.prefill_chunk([1], [prompt], [0], ctrl, 64, [True], {1: sp})[1]
            self.assertEqual(pf.first_token, seq_tokens[0])
            spec_tokens = [pf.first_token]

            # Step A: deliberately wrong drafts -> accept=0, MUST rollback GDN/conv/PLE/QSA!
            wrong_drafts = [(seq_tokens[1] + 1) % mcfg.n_vocab, (seq_tokens[2] + 2) % mcfg.n_vocab]
            d_ctrl = StepControl(seq_ids=[1], positions=[len(prompt) + len(spec_tokens)], n_valid=1, is_prefill=False)
            o1 = eng_spec.decode_step([1], [[spec_tokens[-1]] + wrong_drafts], [len(prompt) + len(spec_tokens)], d_ctrl, 1, {1: sp})[1]
            self.assertEqual(o1.n_drafts_accepted, 0)
            self.assertEqual(o1.accepted_tokens, [seq_tokens[1]])
            self.assertEqual(eng_spec._decode_rollbacks, 1)
            spec_tokens.extend(o1.accepted_tokens)

            # Step B: 1 correct draft + 1 wrong draft -> accept=1, MUST rollback index 2!
            partial_drafts = [seq_tokens[2], (seq_tokens[3] + 3) % mcfg.n_vocab]
            d_ctrl = StepControl(seq_ids=[1], positions=[len(prompt) + len(spec_tokens)], n_valid=1, is_prefill=False)
            o2 = eng_spec.decode_step([1], [[spec_tokens[-1]] + partial_drafts], [len(prompt) + len(spec_tokens)], d_ctrl, 1, {1: sp})[1]
            self.assertEqual(o2.n_drafts_accepted, 1)
            self.assertEqual(o2.accepted_tokens, [seq_tokens[2], seq_tokens[3]])
            self.assertEqual(eng_spec._decode_rollbacks, 2)
            spec_tokens.extend(o2.accepted_tokens)

            # Step C: all 2 drafts correct -> accept=2 + bonus, ZERO rollback!
            good_drafts = [seq_tokens[4], seq_tokens[5]]
            d_ctrl = StepControl(seq_ids=[1], positions=[len(prompt) + len(spec_tokens)], n_valid=1, is_prefill=False)
            o3 = eng_spec.decode_step([1], [[spec_tokens[-1]] + good_drafts], [len(prompt) + len(spec_tokens)], d_ctrl, 1, {1: sp})[1]
            self.assertEqual(o3.n_drafts_accepted, 2)
            self.assertEqual(o3.accepted_tokens, [seq_tokens[4], seq_tokens[5], seq_tokens[6]])
            self.assertEqual(eng_spec._decode_rollbacks, 2)
            spec_tokens.extend(o3.accepted_tokens)

            self.assertEqual(spec_tokens, seq_tokens)

    def test_recurrent_checkpoint_snapshot_and_restore_parity(self) -> None:
        mcfg = scaled_test_config()
        ref = ReferenceFlashNextModel(mcfg, seed=31, max_seq=128, use_hadamard=True)
        tokens = list(range(1, 25))  # 24 tokens

        with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng:
            # Uninterrupted 24-token forward on seq 1
            full_logits, _, _ = eng.forward_tokens_logits(1, tokens, is_prefill=True)

            # Split forward on seq 2 -> snapshot at pos=16 -> restore into seq 3 -> finish 16..24
            eng.forward_tokens_logits(2, tokens[:16], is_prefill=True)
            ckpt = eng.snapshot_recurrent(2, 16, "stride")
            ckpt_cloned = ckpt.clone_arrays()  # ensures Radix CheckpointPool cloning preserves metadata!

            eng.restore_recurrent(3, ckpt_cloned)
            tail_logits, _, _ = eng.forward_tokens_logits(3, tokens[16:], is_prefill=True)
            max_abs = float(np.max(np.abs(tail_logits - full_logits[16:])))
            self.assertLess(max_abs, 1e-4, f"Checkpoint restore parity drift: {max_abs}")

    def test_merge_topk_two_ranks_and_verify_topk(self) -> None:
        rng = np.random.default_rng(99)
        logits = rng.standard_normal((4, 256)).astype(np.float32)
        v0 = np.empty((4, 64), dtype=np.float32)
        i0 = np.empty((4, 64), dtype=np.int32)
        v1 = np.empty((4, 64), dtype=np.float32)
        i1 = np.empty((4, 64), dtype=np.int32)
        for t in range(4):
            o0 = np.argsort(-logits[t, :128])[:64]
            o1 = np.argsort(-logits[t, 128:])[:64]
            v0[t], i0[t] = logits[t, o0], o0.astype(np.int32)
            v1[t], i1[t] = logits[t, 128 + o1], (128 + o1).astype(np.int32)

        mv, mi = merge_topk_two_ranks(v0, i0, v1, i1, k=64)
        for t in range(4):
            ref_top = np.argsort(-logits[t])[:64]
            np.testing.assert_array_equal(mi[t], ref_top)

        drafts = [int(mi[0, 0]), int(mi[1, 1]), int(mi[2, 0])]
        sp = SamplingParams(temperature=0.0)
        out_full = verify_speculative_step(logits, drafts, sp)
        out_topk = verify_speculative_step_topk(mv, mi, drafts, sp)
        self.assertEqual(out_topk.accepted_tokens, out_full.accepted_tokens)
        self.assertEqual(out_topk.n_drafts_accepted, out_full.n_drafts_accepted)


# ---------------------------------------------------------------------------
# 4. End-to-End Scheduler + ServingEngine Across ALL 6 Drafter Modes
# ---------------------------------------------------------------------------
class TestEngineSchedulerServingAllDraftersCPU(unittest.TestCase):
    def test_all_6_drafter_modes_lossless_and_radix_multiturn(self) -> None:
        modes = ("none", "dflash2", "mtp", "suffix", "hybrid_dflash2", "hybrid_mtp")
        prompt = [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40]
        sp = SamplingParams(temperature=0.0, max_tokens=10)
        baseline_tokens: List[int] = []

        for kind in modes:
            with FlashNextEngine.from_mock(drafter_kind=kind, seed=42) as eng:  # type: ignore[arg-type]
                sched = eng.create_scheduler()
                h1 = sched.submit(prompt, sp, eos_token_ids=())
                sched.run_until_idle(max_steps=100)
                gen1 = list(h1.state.generated_tokens)
                self.assertEqual(len(gen1), 10, f"drafter={kind} generated {len(gen1)} tokens")
                if not baseline_tokens:
                    baseline_tokens = gen1
                else:
                    self.assertEqual(
                        gen1,
                        baseline_tokens,
                        f"Lossless speculative invariant violated for drafter={kind}: {gen1} != {baseline_tokens}",
                    )

                # Turn 2 sharing full prefix of Turn 1 -> verifies Radix prefix cache hit + streaming
                turn2_prompt = prompt + [50, 60]
                serving = eng.create_serving_engine(model_id="test-flash-next")
                serving.scheduler.start()
                try:
                    events = list(serving.run_generation(turn2_prompt, SamplingParams(temperature=0.0, max_tokens=5)))
                finally:
                    serving.scheduler.stop()
                tok_events = [e for e in events if e.kind == "token"]
                done_events = [e for e in events if e.kind == "done"]
                self.assertGreaterEqual(len(tok_events), 1)
                self.assertEqual(len(done_events), 1)
                self.assertGreater(done_events[0].cached_tokens, 0, f"Expected Radix cache hit for drafter={kind}")

                tel = eng.telemetry()
                self.assertIn("drafter", tel)
                self.assertIn("kv_pool", tel)
                self.assertIn("radix_cache", tel)

    def test_runtime_set_drafter_hot_swap(self) -> None:
        with FlashNextEngine.from_mock(drafter_kind="none", seed=7) as eng:
            self.assertEqual(eng.drafter.name, "none")
            for kind in ("suffix", "dflash2", "mtp", "hybrid_dflash2", "hybrid_mtp", "none"):
                d = eng.set_drafter(kind)  # type: ignore[arg-type]
                self.assertEqual(d.name, kind)
                self.assertEqual(eng.telemetry()["drafter"]["name"], kind)


# ---------------------------------------------------------------------------
# 5. CLI Parsing & Execution Tests (info, serve, bench, verify)
# ---------------------------------------------------------------------------
class TestCLICPU(unittest.TestCase):
    def test_cli_arg_parsing_all_subcommands(self) -> None:
        parser = flash_cli.build_parser()

        a_serve = parser.parse_args(
            [
                "serve", "--host", "0.0.0.0", "--port", "7200",
                "--drafter", "hybrid_mtp", "--kv-codec", "t3tcq",
                "--vram-kv-gib", "3.1", "--ram-kv-gib", "32.0",
                "--spec-k", "6", "--spec-min-p", "0.7", "--no-jit", "--mock",
            ]
        )
        self.assertEqual(a_serve.command, "serve")
        self.assertEqual(a_serve.port, 7200)
        self.assertEqual(a_serve.drafter, "hybrid_mtp")
        self.assertEqual(a_serve.kv_codec, "t3tcq")
        self.assertTrue(a_serve.no_jit)
        self.assertTrue(a_serve.mock)

        a_bench = parser.parse_args(["bench", "--drafter-ab", "--kv-codec", "k8v4", "--mock"])
        self.assertEqual(a_bench.command, "bench")
        self.assertTrue(a_bench.drafter_ab)

        a_ver = parser.parse_args(["verify", "--drafter", "suffix", "--mock"])
        self.assertEqual(a_ver.command, "verify")
        self.assertEqual(a_ver.drafter, "suffix")

        a_info = parser.parse_args(["info", "--kv-codec", "t3tcq", "--json"])
        self.assertEqual(a_info.command, "info")
        self.assertTrue(a_info.json)

    def test_cli_info_human_and_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = flash_cli.main(["info", "--kv-codec", "k8v4"])
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        self.assertIn("Qwen3.8-Flash-Next", text)
        self.assertIn("0000:25:00.0", text)
        self.assertIn("0000:2f:00.0", text)
        self.assertIn("k8v4", text)
        self.assertIn("t3tcq", text)
        self.assertIn("hybrid_dflash2", text)

        buf_j = io.StringIO()
        with contextlib.redirect_stdout(buf_j):
            rc_j = flash_cli.main(["info", "--json"])
        self.assertEqual(rc_j, 0)
        data = json.loads(buf_j.getvalue())
        self.assertEqual(data["model"]["dflash2_tap_layers"], list(DEFAULT_DFLASH2_TAP_LAYERS))
        self.assertGreater(data["kv_capacity"]["k8v4"]["vram_tokens"], 500_000)
        self.assertGreater(data["kv_capacity"]["t3tcq"]["vram_tokens"], 1_000_000)
        for k in ("none", "suffix", "dflash2", "mtp", "hybrid_dflash2", "hybrid_mtp"):
            self.assertIn(k, data["drafter_budgets"])

    def test_cli_serve_print_router_toml(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = flash_cli.main(["serve", "--print-router-toml", "--drafter", "hybrid_dflash2", "--kv-codec", "k8v4"])
        self.assertEqual(rc, 0)
        parsed = tomllib.loads(buf.getvalue())
        self.assertIn("models", parsed)

    def test_cli_bench_drafter_ab_and_verify_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jout = os.path.join(td, "ab.json")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = flash_cli.main(
                    [
                        "bench", "--drafter-ab", "--ab-drafters", "none,suffix,hybrid_dflash2",
                        "--max-tokens", "6", "--mock", "--json-out", jout,
                    ]
                )
            self.assertEqual(rc, 0)
            md = buf.getvalue()
            self.assertIn("| Drafter |", md)
            self.assertIn("Strata P5", md)
            self.assertIn("`hybrid_dflash2`", md)
            self.assertTrue(os.path.isfile(jout))

        buf_v = io.StringIO()
        with contextlib.redirect_stdout(buf_v):
            rc_v = flash_cli.main(["verify", "--mock", "--max-tokens", "4"])
        self.assertEqual(rc_v, 0)
        self.assertIn("DRY-RUN OK", buf_v.getvalue())

    def test_cli_bench_all_modes_mock(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = flash_cli.main(["bench", "--mode", "all", "--drafter", "suffix", "--max-tokens", "4", "--mock"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        for tag in ("[solo]", "[batch4]", "[prefill6k]", "[prefill157k]"):
            self.assertIn(tag, out)


# ---------------------------------------------------------------------------
# 6. Full gfx1100 Ops.PROGRAM UOp Graph Verification on DEV=CPU
# ---------------------------------------------------------------------------
class TestGfx1100UOpGraphsCPU(unittest.TestCase):
    def test_full_layer_step_ops_program_uop_graphs_k8v4_and_t3tcq(self) -> None:
        for codec, T in (("k8v4", 1), ("t3tcq", 4)):
            with self.subTest(codec=codec, T=T):
                graphs = FlashNextEngine.build_gfx1100_step_uop_graph(
                    T=T, codec=codec, device="CPU", emit_snap=True  # type: ignore[arg-type]
                )
                expected_keys = (
                    "gdn_out",
                    "ple_out",
                    "qsa_out",
                    "qsa_prefill_out",
                    "moe_out",
                    "final_hidden",
                    "lm_topk_val",
                    "lm_topk_id",
                    "lm_argmax_val",
                    "lm_argmax_id",
                    "prefill_q8_ar",
                    "gdn_rollback",
                    "gdn_conv_rollback",
                    "ple_rollback",
                )
                for key in expected_keys:
                    self.assertIn(key, graphs)
                    self.assertTrue(
                        _contains_program_uop(graphs[key]),
                        f"Expected Ops.PROGRAM UOp in graphs[{key!r}] (codec={codec}, T={T})",
                    )

    def test_engine_helper_hip_kernels_compile_gfx1100_zero_spills(self) -> None:
        """Offline gfx1100 LLVM-IR + ELF + TinyGrad AMDLLVMCompiler audit of engine helper kernels."""
        kernels = {
            "gtt_tag_bump": _gtt_tag_bump_src("gtt_tag_bump"),
            "hc_init_r_t1_bf16": _hc_init_r_src(1, r_bf16=True, name="hc_init_r_t1_bf16"),
            "hc_init_r_t16_f32": _hc_init_r_src(16, r_bf16=False, name="hc_init_r_t16_f32"),
            "df2_tap_mean_t1_bf16": _df2_tap_mean_src(1, r_bf16=True, name="df2_tap_mean_t1_bf16"),
            "df2_tap_mean_t8_f32": _df2_tap_mean_src(8, r_bf16=False, name="df2_tap_mean_t8_f32"),
            "q8_0_emb_lookup_t1": _q8_0_emb_lookup_src(1, 2560, 0, 124160, name="q8_0_emb_lookup_t1"),
            "q8_0_emb_lookup_t16": _q8_0_emb_lookup_src(16, 2560, 124160, 124160, name="q8_0_emb_lookup_t16"),
        }
        for kname, src in kernels.items():
            with self.subTest(kernel=kname):
                info = compile_and_inspect_gfx1100(src, kname, arch="gfx1100", verify_tinygrad_llvm=True)
                self.assertEqual(info.scratch_bytes, 0, f"{kname} spilled {info.scratch_bytes} bytes")
                self.assertLessEqual(info.lds_bytes, MAX_LDS_BYTES)
                self.assertTrue(set(info.reloc_types) <= SUPPORTED_AMD_RELOCS)
                self.assertTrue(info.rodata_kd_at_zero)
                self.assertTrue(info.tinygrad_llvm_ok)


class TestCompactIndexerCheckpoint(unittest.TestCase):
    def test_pooled_keys_preserve_bits_and_original_float_format(self):
        from flash_next.engine import _decode_ckpt_meta, _encode_ckpt_meta
        empty = np.empty(0, dtype=np.float32)
        bits = np.arange(65536, dtype=np.uint16).reshape(2, 256, 128)
        sizes = []
        for pooled in (bits, bits.astype(np.float32)):
            buf = _encode_ckpt_meta([7, 9], None, None, (empty, empty, pooled))
            restored = _decode_ckpt_meta(buf)
            self.assertEqual(restored["ple_prev_tokens"], [7, 9])
            actual = restored["qsa_kv_pack"][2]
            self.assertEqual(actual.dtype, pooled.dtype)
            np.testing.assert_array_equal(actual, pooled)
            sizes.append(buf.nbytes)
        self.assertEqual(sizes[1] - sizes[0], bits.nbytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)

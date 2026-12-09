"""100% CPU-only unit tests for the Pluggable Speculative Decoding & Drafter Framework.

Runnable with either:
  DEV=CPU PYTHONPATH=~/flash-next-tinygrad:~/turboqwen/tinygrad ~/turboqwen/tinygrad/.venv/bin/python -m unittest -v tests/test_drafters.py
  DEV=CPU PYTHONPATH=~/flash-next-tinygrad:~/turboqwen/tinygrad /usr/bin/python3 -m pytest -v tests/test_drafters.py
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from typing import List

import numpy as np

from flash_next.config import DEFAULT_HIPPO_PATHS, DrafterConfig, ModelConfig
from flash_next.drafters import (
    AdaptiveSpecController,
    DF2PConfig,
    DFlash2Drafter,
    DFlash2Engine,
    DFlash2ModelWeights,
    DFlash2ShardedWeights,
    HybridDrafter,
    MTPDrafter,
    MTPEngine,
    MTPModelWeights,
    MTPShardedWeights,
    NoOpDrafter,
    SuffixDrafter,
    build_drafter,
    compile_all_dflash2_kernels,
    compile_all_mtp_kernels,
    compute_target_probs,
    dequant_q4_0,
    dequant_q8_0,
    dequant_s2_q2_0_expert,
    load_draft_vocab,
    pack_s2_q2_0_expert,
    parse_dflash2_pack,
    parse_mtp_dir,
    quant_q4_0,
    quant_q8_0,
    verify_speculative_step,
    write_dflash2_pack,
)
from flash_next.drafters.dflash2 import read_df2p_tensor
from flash_next.drafters.mtp import read_mtp_dense_tensor, s2_expert_blob_bytes
from flash_next.interfaces import DraftProposal, SamplingParams, VerifyOutcome
from flash_next.kernels.compiler import MAX_LDS_BYTES, SUPPORTED_AMD_RELOCS


REAL_DF2_PACK = DEFAULT_HIPPO_PATHS["dflash2_pack"]
REAL_DF2_VOCAB = DEFAULT_HIPPO_PATHS["dflash2_vocab"]
REAL_MTP_DIR = DEFAULT_HIPPO_PATHS["mtp_dir"]


class TestRealPackAndManifestParsing(unittest.TestCase):
    """Test parsing of real DFlash2 DF2P pack (499 MB), draft_vocab.bin, and MTP mtp/rt."""

    def test_real_dflash2_pack_header_and_vram_budget(self) -> None:
        self.assertTrue(os.path.isfile(REAL_DF2_PACK), f"Missing real DF2P pack at {REAL_DF2_PACK}")
        self.assertTrue(os.path.isfile(REAL_DF2_VOCAB), f"Missing real draft_vocab.bin at {REAL_DF2_VOCAB}")

        hdr = parse_dflash2_pack(REAL_DF2_PACK)
        cfg = hdr.cfg
        self.assertEqual(hdr.version, 1)
        self.assertEqual(hdr.data_offset % 4096, 0)
        self.assertEqual(hdr.n_tensors, 81)  # 3 top-level + 5 * 15 layer + 3 selector
        self.assertEqual(cfg.hidden, 2560)
        self.assertEqual(cfg.layers, 5)
        self.assertEqual(cfg.heads, 32)
        self.assertEqual(cfg.kv_heads, 8)
        self.assertEqual(cfg.head_dim, 128)
        self.assertEqual(cfg.inter, 7680)
        self.assertEqual(cfg.window, 2048)
        self.assertEqual(cfg.conv_group, 16)
        self.assertEqual(cfg.conv_kernel, 2)
        self.assertEqual(cfg.block, 8)
        self.assertEqual(cfg.mask_token, 248077)
        self.assertEqual(cfg.rank, 256)
        self.assertEqual(cfg.top_k, 16)
        self.assertEqual(cfg.taps, (5, 15, 25, 35, 45))
        self.assertEqual(cfg.vocab, 248320)

        # Spot-check key tensor shapes and dtypes
        self.assertEqual(hdr.tensors["fc.weight"].dtype, "q4_0")
        self.assertEqual((hdr.tensors["fc.weight"].rows, hdr.tensors["fc.weight"].cols), (2560, 12800))
        self.assertEqual(hdr.tensors["layers.0.self_attn.q_proj.weight"].rows, 4096)
        self.assertEqual(hdr.tensors["layers.0.self_attn.k_proj.weight"].rows, 1024)
        self.assertEqual(hdr.tensors["layers.4.mlp.gate_proj.weight"].rows, 7680)
        self.assertEqual(hdr.tensors["candidate_selector.predecessor_codebook"].dtype, "bf16")
        self.assertEqual(
            (
                hdr.tensors["candidate_selector.predecessor_codebook"].rows,
                hdr.tensors["candidate_selector.predecessor_codebook"].cols,
            ),
            (248320, 256),
        )

        # Spot-read and dequantize real tensors from the 499 MB pack
        h_norm = read_df2p_tensor(hdr, "hidden_norm.weight")
        self.assertEqual(h_norm.shape, (2560,))
        self.assertTrue(np.all(np.isfinite(h_norm)))
        self.assertGreater(float(np.linalg.norm(h_norm)), 1.0)

        q0_norm = read_df2p_tensor(hdr, "layers.0.self_attn.q_norm.weight")
        self.assertEqual(q0_norm.shape, (128,))
        self.assertTrue(np.all(np.isfinite(q0_norm)))

        sel_h = read_df2p_tensor(hdr, "candidate_selector.hidden_projection.weight")
        self.assertEqual(sel_h.shape, (256, 2560))
        self.assertTrue(np.all(np.isfinite(sel_h)))
        self.assertGreater(float(np.std(sel_h)), 1e-4)

        # Parse real draft_vocab.bin
        dvocab = load_draft_vocab(REAL_DF2_VOCAB)
        self.assertEqual(dvocab.shape, (106299,))
        self.assertEqual(int(dvocab.min()), 0)
        self.assertLess(int(dvocab.max()), cfg.vocab)

        # Check TP=2 VRAM budgets (both sharded_vram and pinned_host MUST be <= 0.40 GiB/card!)
        plan_vram = DFlash2ShardedWeights.from_header(
            hdr,
            tp_size=2,
            selector_placement="sharded_vram",
            ring_dtype="fp32",
            share_target_lm_head=True,
            draft_vocab_size=int(dvocab.size),
        )
        self.assertEqual(plan_vram.head_vram_per_card, 0)
        self.assertLessEqual(
            plan_vram.vram_gib_per_card,
            0.40,
            f"TP=2 sharded_vram exceeded 0.40 GiB/card: {plan_vram.vram_gib_per_card:.4f} GiB",
        )
        self.assertEqual(plan_vram.specs["layers.0.self_attn.q_proj.weight"].local_shape, (2048, 2560))
        self.assertEqual(plan_vram.specs["layers.0.self_attn.k_proj.weight"].local_shape, (512, 2560))
        self.assertEqual(plan_vram.specs["layers.0.mlp.gate_proj.weight"].local_shape, (3840, 2560))
        self.assertEqual(plan_vram.specs["fc.weight"].local_shape, (2560, 6400))

        plan_host = DFlash2ShardedWeights.from_header(
            hdr,
            tp_size=2,
            selector_placement="pinned_host",
            ring_dtype="fp32",
            share_target_lm_head=True,
            draft_vocab_size=int(dvocab.size),
        )
        self.assertEqual(plan_host.selector_vram_per_card, 0)
        self.assertEqual(plan_host.selector_pinned_host_bytes, 2 * 127139840)
        self.assertLessEqual(plan_host.vram_gib_per_card, 0.25)

    def test_real_mtp_manifest_and_sharding_budget(self) -> None:
        self.assertTrue(os.path.isdir(REAL_MTP_DIR), f"Missing real MTP dir at {REAL_MTP_DIR}")
        manifest = parse_mtp_dir(REAL_MTP_DIR, ModelConfig())
        self.assertEqual(manifest.n_dense_tensors, 29)
        self.assertEqual(manifest.dense_bin_bytes, 116099072)
        self.assertEqual(manifest.expert_format, "s2_q2_0")
        self.assertEqual(manifest.n_expert, 512)
        self.assertEqual(manifest.expert_blob_bytes, s2_expert_blob_bytes(2560, 640))
        self.assertEqual(manifest.experts_bin_bytes, 512 * 1382400)
        self.assertEqual(manifest.draft_vocab_size, 106299)

        # Spot-read real dense tensors (F32, BF16, Q8_0) + real Expert 0 (S2 Q2_0)
        p_emb = read_mtp_dense_tensor(manifest, "pre_fc_norm_embedding.weight")
        self.assertEqual(p_emb.shape, (2560,))
        self.assertTrue(np.all(np.isfinite(p_emb)))

        r_gate = read_mtp_dense_tensor(manifest, "mlp.gate.weight")
        self.assertEqual(r_gate.shape, (512, 2560))
        self.assertTrue(np.all(np.isfinite(r_gate)))

        fc_e = read_mtp_dense_tensor(manifest, "fc_embedding.weight")
        self.assertEqual(fc_e.shape, (2560, 2560))
        self.assertTrue(np.all(np.isfinite(fc_e)))

        with open(Path(REAL_MTP_DIR) / "experts.bin", "rb") as fh:
            e0_blob = fh.read(manifest.expert_blob_bytes)
        g0, u0, d0 = dequant_s2_q2_0_expert(e0_blob, 2560, 640)
        self.assertEqual(g0.shape, (640, 2560))
        self.assertEqual(u0.shape, (640, 2560))
        self.assertEqual(d0.shape, (2560, 640))
        self.assertTrue(np.all(np.isfinite(g0)) and np.all(np.isfinite(d0)))
        self.assertGreater(float(np.std(g0)), 1e-4)

        # TP=2 / EP=2 sharding cuts MTP VRAM nearly in half vs TP=1
        plan_tp1 = MTPShardedWeights.from_manifest(manifest, tp_size=1, mtp_window=8192, share_target_lm_head=True)
        plan_tp2 = MTPShardedWeights.from_manifest(manifest, tp_size=2, mtp_window=8192, share_target_lm_head=True)
        self.assertEqual(plan_tp2.head_vram_per_card, 0)
        self.assertLess(plan_tp2.vram_bytes_per_card, int(0.60 * plan_tp1.vram_bytes_per_card))
        self.assertLess(plan_tp2.vram_gib_per_card, 0.50)

    def test_quant_and_df2p_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        w = (rng.standard_normal((16, 128)) * 0.5).astype(np.float32)

        w_q4 = dequant_q4_0(quant_q4_0(w), 16, 128)
        self.assertLess(float(np.mean(np.abs(w - w_q4))), 0.08)

        w_q8 = dequant_q8_0(quant_q8_0(w), 16, 128)
        self.assertLess(float(np.max(np.abs(w - w_q8))), 0.02)

        # S2 Q2_0 round-trip on exact {-1, 0, +1, +2} ternary-scaled weights
        g_e = (rng.integers(-1, 3, size=(64, 128)).astype(np.float32)) * 0.25
        u_e = (rng.integers(-1, 3, size=(64, 128)).astype(np.float32)) * 0.5
        d_e = (rng.integers(-1, 3, size=(128, 64)).astype(np.float32)) * 0.125
        g_r, u_r, d_r = dequant_s2_q2_0_expert(pack_s2_q2_0_expert(g_e, u_e, d_e), n_embd=128, n_ff=64)
        np.testing.assert_allclose(g_r, g_e, atol=1e-4)
        np.testing.assert_allclose(u_r, u_e, atol=1e-4)
        np.testing.assert_allclose(d_r, d_e, atol=1e-4)

        # DF2P write + parse round-trip
        with tempfile.TemporaryDirectory() as td:
            pack_file = str(Path(td) / "mini.pack")
            cfg = DF2PConfig(hidden=64, layers=1, heads=4, kv_heads=2, head_dim=16, inter=128, rank=32, vocab=64)
            write_dflash2_pack(
                pack_file,
                cfg,
                [
                    ("fc.weight", "q4_0", rng.standard_normal((64, 320)).astype(np.float32)),
                    ("hidden_norm.weight", "f32", np.ones(64, dtype=np.float32)),
                    ("candidate_selector.predecessor_codebook", "bf16", rng.standard_normal((64, 32)).astype(np.float32)),
                ],
            )
            hdr = parse_dflash2_pack(pack_file)
            self.assertEqual(hdr.n_tensors, 3)
            self.assertEqual(hdr.cfg.hidden, 64)
            self.assertEqual(hdr.cfg.taps, (5, 15, 25, 35, 45))
            np.testing.assert_allclose(read_df2p_tensor(hdr, "hidden_norm.weight"), np.ones(64, dtype=np.float32))


class TestDFlash2ShardedEquivalence(unittest.TestCase):
    """Exact TP=2 Sharded DFlash2 == TP=1 Unsharded DFlash2 equivalence."""

    def test_tp2_vs_tp1_dflash2_exact_equivalence(self) -> None:
        weights = DFlash2ModelWeights.make_synthetic(
            hidden=128,
            layers=3,
            heads=8,
            kv_heads=2,
            head_dim=16,
            inter=256,
            vocab=256,
            draft_vocab_size=128,
            rank=32,
            top_k=16,
            conv_group=16,
            window=32,
            block=8,
            seed=2026,
        )
        rng = np.random.default_rng(99)

        for placement in ("sharded_vram", "pinned_host"):
            eng1 = DFlash2Engine(weights, tp_size=1, ring_slots=48, selector_placement=placement)  # type: ignore[arg-type]
            eng2 = DFlash2Engine(weights, tp_size=2, ring_slots=48, selector_placement=placement)  # type: ignore[arg-type]

            # Prefill 20 positions (tests ring fill)
            prefill_taps = rng.standard_normal((20, 5, 128)).astype(np.float32) * 0.5
            hctx1 = eng1.update_context(seq_id=1, tap_hiddens=prefill_taps, start_pos=0)
            hctx2 = eng2.update_context(seq_id=1, tap_hiddens=prefill_taps, start_pos=0)
            self.assertLess(float(np.max(np.abs(hctx1 - hctx2))), 1e-5)

            # Multi-round decode + commit crossing ring wrap-around (ring_slots=48, window=32)
            pos = 20
            for rnd in range(8):
                anchor = int((rnd * 17 + 5) % 200)
                toks1, probs1, fn1, cands1 = eng1.forward_block(1, anchor_token=anchor, anchor_pos=pos)
                toks2, probs2, fn2, cands2 = eng2.forward_block(1, anchor_token=anchor, anchor_pos=pos)

                max_fn_err = float(np.max(np.abs(fn1 - fn2)))
                max_p_err = float(np.max(np.abs(probs1 - probs2)))
                self.assertLess(max_fn_err, 1e-5, f"round {rnd} ({placement}) fn err={max_fn_err}")
                self.assertLess(max_p_err, 1e-5, f"round {rnd} ({placement}) prob err={max_p_err}")
                np.testing.assert_array_equal(cands1, cands2)
                np.testing.assert_array_equal(toks1, toks2)

                # Commit 5 new taps (simulating 4 accepted drafts + 1 anchor/bonus)
                new_taps = rng.standard_normal((5, 5, 128)).astype(np.float32) * 0.5
                eng1.update_context(1, new_taps, start_pos=pos)
                eng2.update_context(1, new_taps, start_pos=pos)
                pos += 5

    def test_dflash2_zero_rollback_on_rejection(self) -> None:
        weights = DFlash2ModelWeights.make_synthetic(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, inter=128, seed=11)
        drafter = DFlash2Drafter(DrafterConfig(kind="dflash2", sharded=True), weights=weights)
        rng = np.random.default_rng(12)
        taps = rng.standard_normal((6, 5, 64)).astype(np.float32)
        drafter.on_prefill_taps(0, [1, 2, 3, 4, 5, 6], taps, start_pos=0)

        # Snapshot committed ring tags before propose
        assert drafter.engine is not None
        tags_before = [sh._ring(0).tags.copy() for sh in drafter.engine.shards]
        prop = drafter.propose(0, anchor_token=10, pos=6, context_tokens=[1, 2, 3, 4, 5, 6])
        self.assertEqual(len(prop.tokens), 7)
        tags_after = [sh._ring(0).tags.copy() for sh in drafter.engine.shards]
        for tb, ta in zip(tags_before, tags_after):
            np.testing.assert_array_equal(tb, ta)


class TestMTPShardedEquivalenceAndEarlyStop(unittest.TestCase):
    """Exact TP=2 vs TP=1 MTP equivalence + `--spec-min-p` early stopping."""

    def test_tp2_vs_tp1_mtp_exact_equivalence(self) -> None:
        weights = MTPModelWeights.make_synthetic(
            n_embd=64,
            hc=4,
            hc_lr=16,
            n_head=8,
            n_head_kv=2,
            head_dim=16,
            n_rot=8,
            n_expert=16,
            n_expert_used=4,
            n_ff=64,
            vocab=128,
            draft_vocab_size=96,
            mtp_window=24,
            seed=77,
        )
        eng1 = MTPEngine(weights, tp_size=1)
        eng2 = MTPEngine(weights, tp_size=2)

        rng = np.random.default_rng(78)
        # Warm KV cache for 28 cells (crosses mtp_window=24!)
        for p in range(28):
            r_in = rng.standard_normal((4, 64)).astype(np.float32) * 0.5
            tok = int(rng.integers(0, 128))
            eng1.forward_step(1, r_in, tok, p, kv_only=True)
            eng2.forward_step(1, r_in, tok, p, kv_only=True)

        # 7-step autoregressive rollout with spec_min_p=0.0 (full 7 steps)
        r_start = rng.standard_normal((4, 64)).astype(np.float32) * 0.5
        d1, p1, h1 = eng1.rollout(1, r_start, anchor_token=19, pos=28, max_steps=7, spec_min_p=0.0)
        d2, p2, h2 = eng2.rollout(1, r_start, anchor_token=19, pos=28, max_steps=7, spec_min_p=0.0)

        self.assertEqual(len(d1), 7)
        self.assertEqual(d1, d2)
        self.assertLess(float(np.max(np.abs(np.array(p1) - np.array(p2)))), 1e-5)
        self.assertLess(float(np.max(np.abs(h1 - h2))), 1e-5)

    def test_mtp_spec_min_p_early_stopping(self) -> None:
        # Moderate head_scale produces realistic probabilities strictly in (0.01, 0.5)
        weights = MTPModelWeights.make_synthetic(
            n_embd=64, hc=4, hc_lr=16, n_head=8, n_head_kv=2, head_dim=16,
            n_expert=8, n_expert_used=2, n_ff=64, vocab=128, draft_vocab_size=96,
            head_scale=0.5, seed=314,
        )
        r0 = np.random.default_rng(315).standard_normal((4, 64)).astype(np.float32)

        # Run full rollout (min_p=0.0) to inspect step probabilities
        d_full = MTPDrafter(DrafterConfig(kind="mtp", sharded=True, max_draft_tokens=7, spec_min_p=0.0), weights=weights)
        prop_full = d_full.propose(0, anchor_token=3, pos=0, context_tokens=[3], last_hidden=r0)
        self.assertEqual(len(prop_full.tokens), 7)
        p0 = prop_full.confidences[0]
        self.assertLess(p0, 0.95)

        # Set spec_min_p strictly above p0 -> must stop immediately after step 0 (1 draft)
        d_early = MTPDrafter(
            DrafterConfig(kind="mtp", sharded=True, max_draft_tokens=7, spec_min_p=min(0.99, p0 + 0.05)),
            weights=weights,
        )
        prop_early = d_early.propose(0, anchor_token=3, pos=0, context_tokens=[3], last_hidden=r0)
        self.assertEqual(len(prop_early.tokens), 1)
        self.assertEqual(prop_early.tokens[0], prop_full.tokens[0])

        # Set spec_min_p below step 0 but above a later step -> stops at the exact first drop
        min_idx = int(np.argmin(prop_full.confidences[:-1]))
        if prop_full.confidences[min_idx] < prop_full.confidences[0]:
            thresh = 0.5 * (prop_full.confidences[min_idx] + prop_full.confidences[0])
            expected_len = next((i + 1 for i, p in enumerate(prop_full.confidences) if p < thresh), 7)
            d_mid = MTPDrafter(
                DrafterConfig(kind="mtp", sharded=True, max_draft_tokens=7, spec_min_p=thresh),
                weights=weights,
            )
            prop_mid = d_mid.propose(0, anchor_token=3, pos=0, context_tokens=[3], last_hidden=r0)
            self.assertEqual(len(prop_mid.tokens), expected_len)
            self.assertEqual(prop_mid.tokens, prop_full.tokens[:expected_len])


class TestLosslessVerificationAndController(unittest.TestCase):
    """Exact greedy verification, Monte Carlo stochastic invariance, and AdaptiveSpecController."""

    def test_greedy_exactness(self) -> None:
        rng = np.random.default_rng(1)
        logits = rng.standard_normal((5, 32)).astype(np.float32)
        greedy_truth = [int(np.argmax(logits[i])) for i in range(5)]
        params = SamplingParams(temperature=0.0)

        # All 4 drafts accepted -> emits all 4 + bonus token (total 5)
        taps = rng.standard_normal((5, 5, 16)).astype(np.float32)
        out_all = verify_speculative_step(logits, greedy_truth[:4], params, tap_hiddens=taps)
        self.assertEqual(out_all.n_drafts_proposed, 4)
        self.assertEqual(out_all.n_drafts_accepted, 4)
        self.assertEqual(out_all.accepted_tokens, greedy_truth)
        assert out_all.tap_hiddens is not None
        self.assertEqual(out_all.tap_hiddens.shape, (5, 5, 16))

        # Reject at position 2 -> emits truth[0], truth[1], correction=truth[2] (total 3)
        bad_drafts = list(greedy_truth[:4])
        bad_drafts[2] = (bad_drafts[2] + 1) % 32
        out_part = verify_speculative_step(logits, bad_drafts, params, tap_hiddens=taps)
        self.assertEqual(out_part.n_drafts_accepted, 2)
        self.assertEqual(out_part.accepted_tokens, greedy_truth[:3])
        assert out_part.tap_hiddens is not None
        self.assertEqual(out_part.tap_hiddens.shape, (3, 5, 16))

        # Reject at position 0 -> emits correction=truth[0] (total 1)
        bad0 = [(greedy_truth[0] + 1) % 32, greedy_truth[1]]
        out_zero = verify_speculative_step(logits[:3], bad0, params)
        self.assertEqual(out_zero.n_drafts_accepted, 0)
        self.assertEqual(out_zero.accepted_tokens, [greedy_truth[0]])

    def test_stochastic_rejection_sampling_lossless_invariance(self) -> None:
        """Monte Carlo check that verified token distribution == exact target distribution p."""
        vocab = 10
        target_logits = np.array(
            [
                [2.2, 1.8, 1.3, 0.7, 0.2, -0.3, -0.9, -1.5, -2.0, -2.5],
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            ],
            dtype=np.float64,
        )
        params = SamplingParams(temperature=0.85, top_p=0.92, top_k=7, min_p=0.03)
        p_true = compute_target_probs(target_logits[0], params)
        self.assertAlmostEqual(float(np.sum(p_true)), 1.0, places=12)

        # Case 1: Full misaligned draft distribution q (e.g. sampled MTP)
        q_raw = np.array([0.05, 0.35, 0.25, 0.15, 0.08, 0.04, 0.03, 0.02, 0.02, 0.01], dtype=np.float64)
        q_raw /= q_raw.sum()
        rng = np.random.default_rng(20261209)
        n_trials = 35000
        counts_q = np.zeros(vocab, dtype=np.int64)
        q_draws = rng.choice(vocab, size=n_trials, p=q_raw)
        for i in range(n_trials):
            out = verify_speculative_step(
                target_logits, [int(q_draws[i])], params, draft_probs=[q_raw], rng=rng
            )
            counts_q[out.accepted_tokens[0]] += 1
        emp_q = counts_q / float(n_trials)
        max_err_q = float(np.max(np.abs(emp_q - p_true)))
        self.assertLess(max_err_q, 0.012, f"Distribution bias with full q: max_err={max_err_q:.4f}")

        # Case 2: Point-mass drafts (draft_probs=None, e.g. DFlash2/Suffix greedy drafts)
        counts_pm = np.zeros(vocab, dtype=np.int64)
        fixed_draft = 2  # deliberately NOT argmax!
        for _ in range(n_trials):
            out = verify_speculative_step(
                target_logits, [fixed_draft], params, draft_probs=None, rng=rng
            )
            counts_pm[out.accepted_tokens[0]] += 1
        emp_pm = counts_pm / float(n_trials)
        max_err_pm = float(np.max(np.abs(emp_pm - p_true)))
        self.assertLess(max_err_pm, 0.012, f"Distribution bias with point-mass draft: max_err={max_err_pm:.4f}")
        # Tokens filtered out by top_k/top_p/min_p MUST have 0 empirical count!
        zero_mask = p_true == 0.0
        self.assertTrue(np.all(counts_q[zero_mask] == 0))
        self.assertTrue(np.all(counts_pm[zero_mask] == 0))

    def test_adaptive_controller_tuning_and_metrics(self) -> None:
        ctrl = AdaptiveSpecController(min_k=1, max_k=7, init_k=7, parallel_draft=False, draft_step_ms=1.5)
        # Feed 25 low-acceptance rounds -> should shrink effective_spec_k & raise effective_spec_min_p
        for _ in range(25):
            prop = DraftProposal(tokens=[1, 2, 3, 4], confidences=[0.5] * 4, source="mtp", draft_ms=6.0)
            out = VerifyOutcome(accepted_tokens=[9], n_drafts_proposed=4, n_drafts_accepted=0)
            ctrl.observe(prop, out, verify_ms=12.0)
        low_k = ctrl.effective_spec_k
        low_min_p = ctrl.effective_spec_min_p
        self.assertLessEqual(low_k, 3)
        self.assertGreater(low_min_p, 0.78)

        # Feed 35 high-acceptance rounds -> should grow effective_spec_k & lower effective_spec_min_p
        for _ in range(35):
            prop = DraftProposal(tokens=[1, 2, 3, 4, 5, 6, 7], confidences=[0.95] * 7, source="suffix", draft_ms=0.05)
            out = VerifyOutcome(accepted_tokens=[1, 2, 3, 4, 5, 6, 7, 8], n_drafts_proposed=7, n_drafts_accepted=7)
            ctrl.observe(prop, out, verify_ms=11.0)
        self.assertGreater(ctrl.effective_spec_k, low_k)
        self.assertLess(ctrl.effective_spec_min_p, low_min_p)

        m = ctrl.metrics(vram_bytes_per_card=310 * 1024 * 1024)
        for key in (
            "tok_per_step",
            "accept_rate",
            "avg_draft_len",
            "draft_ms",
            "suffix_win_rate",
            "vram_bytes_per_card",
            "effective_spec_k",
            "effective_spec_min_p",
        ):
            self.assertIn(key, m)
        self.assertGreater(m["suffix_win_rate"], 0.5)
        self.assertEqual(m["vram_bytes_per_card"], 310 * 1024 * 1024)


class TestSuffixHybridAndFactory(unittest.TestCase):
    """Suffix drafter on realistic code/diff/JSON prompts, HybridDrafter switching, and factory."""

    @staticmethod
    def _tokenize(text: str) -> List[int]:
        """Deterministic word/symbol tokenizer for realistic code/diff/JSON tests."""
        import re

        vocab: dict[str, int] = {}
        ids: List[int] = []
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\s]", text):
            if tok not in vocab:
                vocab[tok] = len(vocab) + 10
            ids.append(vocab[tok])
        return ids

    def test_suffix_drafter_code_edit_diff_and_json(self) -> None:
        code_edit = """
def compute_attention_scores(query_tensor, key_tensor, scale_factor):
    logits = matmul(query_tensor, transpose(key_tensor)) * scale_factor
    return softmax(logits, axis=-1)

--- a/attn.py
+++ b/attn.py
@@ -1,3 +1,4 @@
 def compute_attention_scores(query_tensor, key_tensor, scale_factor):
     logits = matmul(query_tensor, transpose(key_tensor)) * scale_factor
"""
        toks = self._tokenize(code_edit)
        # Split right after "def compute_attention_scores(query_tensor,"
        # Find second occurrence of the function signature prefix
        sig_start = toks.index(toks[0])
        second = next(i for i in range(sig_start + 5, len(toks) - 10) if toks[i : i + 5] == toks[sig_start : sig_start + 5])
        prompt = toks[: second + 5]
        expected_cont = toks[second + 5 : second + 13]

        sd = SuffixDrafter(DrafterConfig(kind="suffix", suffix_min_match=3, suffix_max_draft=8))
        self.assertEqual(sd.vram_bytes_per_card(), 0)
        sd.on_prefill_taps(0, prompt, None, start_pos=0)
        prop = sd.propose(0, anchor_token=prompt[-1], pos=len(prompt), context_tokens=prompt)
        self.assertEqual(prop.source, "suffix")
        self.assertEqual(prop.tokens, expected_cont)
        m = sd.last_match(0)
        assert m is not None
        self.assertGreaterEqual(m.match_len, 5)
        self.assertGreater(m.confidence_score, 0.80)

        # JSON tool schema repetition
        json_stream = (
            '{"tool": "read_file", "args": {"path": "/src/model.py", "start": 1, "end": 100}}\n'
            '{"tool": "read_file", "args": {"path": "/src/model.py", "start":'
        )
        jtoks = self._tokenize(json_stream)
        sd.reset_sequence(1)
        sd.on_prefill_taps(1, jtoks, None, start_pos=0)
        jprop = sd.propose(1, anchor_token=jtoks[-1], pos=len(jtoks), context_tokens=jtoks)
        self.assertGreaterEqual(len(jprop.tokens), 4)
        self.assertGreater(jprop.confidences[0], 0.90)

    def test_hybrid_drafter_dynamic_switching_and_telemetry(self) -> None:
        df2_w = DFlash2ModelWeights.make_synthetic(
            hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, inter=128, vocab=256, draft_vocab_size=128, seed=55
        )
        cfg = DrafterConfig(kind="hybrid_dflash2", sharded=True, max_draft_tokens=7, suffix_min_match=3, suffix_max_draft=8)
        hybrid = build_drafter(cfg, dflash2_weights=df2_w)
        self.assertIsInstance(hybrid, HybridDrafter)
        self.assertGreater(hybrid.vram_bytes_per_card(), 0)

        rng = np.random.default_rng(56)
        # 1. Novel context (no trigram repeat) -> neural DFlash2 wins
        novel = list(range(10, 30))
        hybrid.on_prefill_taps(0, novel, rng.standard_normal((20, 5, 64)).astype(np.float32), start_pos=0)
        p_neural = hybrid.propose(0, anchor_token=novel[-1], pos=len(novel), context_tokens=novel)
        self.assertEqual(p_neural.source, "dflash2")
        self.assertEqual(len(p_neural.tokens), 7)
        hybrid.commit(
            0,
            VerifyOutcome(
                accepted_tokens=p_neural.tokens[:2] + [99],
                n_drafts_proposed=len(p_neural.tokens),
                n_drafts_accepted=2,
                tap_hiddens=rng.standard_normal((3, 5, 64)).astype(np.float32),
            ),
            start_pos=len(novel),
        )

        # 2. Repeated code/edit suffix (>= 6 token exact match) -> Suffix wins directly!
        repeated_ctx = novel + p_neural.tokens[:2] + [99] + list(range(10, 17))
        p_suffix = hybrid.propose(0, anchor_token=16, pos=len(repeated_ctx), context_tokens=repeated_ctx)
        self.assertEqual(p_suffix.source, "suffix")
        self.assertEqual(p_suffix.tokens[:8], list(range(17, 25)))
        hybrid.commit(
            0,
            VerifyOutcome(
                accepted_tokens=p_suffix.tokens + [25],
                n_drafts_proposed=len(p_suffix.tokens),
                n_drafts_accepted=len(p_suffix.tokens),
                tap_hiddens=rng.standard_normal((len(p_suffix.tokens) + 1, 5, 64)).astype(np.float32),
            ),
            start_pos=len(repeated_ctx),
        )

        st = hybrid.stats()
        self.assertEqual(st["name"], "hybrid_dflash2")
        self.assertEqual(st["neural_proposals"], 1)
        self.assertEqual(st["suffix_proposals"], 1)
        self.assertAlmostEqual(st["suffix_win_rate"], 0.5)
        self.assertGreater(st["tok_per_step"], 3.0)

    def test_factory_all_kinds(self) -> None:
        self.assertIsInstance(build_drafter(DrafterConfig(kind="none")), NoOpDrafter)
        self.assertIsInstance(build_drafter(DrafterConfig(kind="suffix")), SuffixDrafter)
        self.assertIsInstance(build_drafter(DrafterConfig(kind="dflash2")), DFlash2Drafter)
        self.assertIsInstance(build_drafter(DrafterConfig(kind="mtp")), MTPDrafter)
        hd = build_drafter(DrafterConfig(kind="hybrid_dflash2"))
        hm = build_drafter(DrafterConfig(kind="hybrid_mtp"))
        self.assertIsInstance(hd, HybridDrafter)
        self.assertIsInstance(hm, HybridDrafter)
        self.assertEqual(hd.name, "hybrid_dflash2")
        self.assertEqual(hm.name, "hybrid_mtp")
        # Real-pack VRAM budgets visible straight from factory
        self.assertLessEqual(hd.vram_bytes_per_card() / float(1 << 30), 0.40)


class TestOfflineGfx1100KernelCompilation(unittest.TestCase):
    """Offline gfx1100 LLVM IR + AMDGPU ISA + ELF + TinyGrad AMDLLVMCompiler audit (100% CPU-only)."""

    def test_compile_all_dflash2_and_mtp_gfx1100_kernels(self) -> None:
        df2_stats = compile_all_dflash2_kernels(arch="gfx1100", verify_tinygrad_llvm=True)
        mtp_stats = compile_all_mtp_kernels(arch="gfx1100", verify_tinygrad_llvm=True)

        self.assertEqual(
            set(df2_stats.keys()),
            {"dflash2_q4_gemv_t8", "dflash2_dyn_conv", "dflash2_ring_attn_t8", "dflash2_bilinear_walk"},
        )
        self.assertEqual(
            set(mtp_stats.keys()),
            {"mtp_hc_mix_read", "mtp_s2_q2_moe_gemv", "mtp_window_qsa_attn"},
        )

        all_stats = {**df2_stats, **mtp_stats}
        for name, ins in all_stats.items():
            self.assertEqual(ins.arch, "gfx1100")
            self.assertEqual(ins.scratch_bytes, 0, f"{name} spilled registers! scratch={ins.scratch_bytes} B")
            self.assertFalse(ins.uses_flat_scratch, f"{name} uses flat scratch!")
            self.assertLessEqual(ins.lds_bytes, MAX_LDS_BYTES, f"{name} LDS {ins.lds_bytes} > 64 KB")
            self.assertGreater(ins.elf_bytes, 0, f"{name} produced empty ELF")
            self.assertTrue(ins.rodata_kd_at_zero, f"{name} .kd descriptor not at .rodata offset 0")
            self.assertTrue(
                set(ins.reloc_types).issubset(SUPPORTED_AMD_RELOCS),
                f"{name} unsupported AMD relocs: {ins.reloc_types}",
            )
            self.assertTrue(ins.tinygrad_llvm_ok, f"{name} failed TinyGrad AMDLLVMCompiler pipeline")


if __name__ == "__main__":
    unittest.main(verbosity=2)

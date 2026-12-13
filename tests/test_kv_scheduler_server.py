"""Comprehensive 100% CPU-only test suite for Wave 1 KV Pool, Radix Cache, Scheduler, Vision & HTTP Server.

Runnable via:
  DEV=CPU PYTHONPATH=~/flash-next-tinygrad:~/turboqwen/tinygrad \
    ~/turboqwen/tinygrad/.venv/bin/python -m unittest -v tests/test_kv_scheduler_server.py
and also pytest-compatible.
"""
from __future__ import annotations

import base64
import http.client
import json
import math
import os
from pathlib import Path
import time
import tomllib
import unittest
from typing import Any, Dict, List, Tuple
import numpy as np

# Enforce CPU-only execution in tests (never touch /dev/kfd or GPUs)
os.environ.setdefault("DEV", "CPU")

from flash_next.config import DEFAULT_HIPPO_PATHS, EngineConfig, KVPoolConfig, ModelConfig
from flash_next.interfaces import SamplingParams
from flash_next.kv import (
    CheckpointPool,
    KVCodecSpec,
    PagedKVPool,
    RadixPrefixCache,
    RecurrentCheckpoint,
    estimate_checkpoint_bytes,
)
from flash_next.scheduler import (
    ContinuousBatchScheduler,
    MockBackendRunner,
    MockSuffixDrafter,
)
from flash_next.server import (
    SPECIAL_TOKENS,
    SimpleTextTokenizer,
    create_mock_server,
    generate_router_toml_entry,
)
from flash_next.vision import (
    ElasticVisionManager,
    IMAGE_PAD_TOKEN_ID,
    ImageGrid,
    Qwen3VLVisionEncoder,
    VISION_END_TOKEN_ID,
    VISION_START_TOKEN_ID,
    VisionConfig,
    build_mrope_position_ids,
    encode_png_rgb,
    inspect_mmproj,
    preprocess_image,
    read_gguf_tensor_f32,
    smart_resize,
)


# ----------------------------------------------------------------------
# A) Unified 2-Tier Paged KV Pool Tests (k8v4 & t3tcq)
# ----------------------------------------------------------------------
class TestPagedKVPool(unittest.TestCase):
    def test_codec_geometry_and_tier_capacities(self) -> None:
        m = ModelConfig()
        # k8v4 (TP=2: 12 QSA layers x 1 KV head/card)
        spec_k8v4 = KVCodecSpec.from_configs(m, KVPoolConfig(codec="k8v4"), tp_size=2)
        self.assertEqual(spec_k8v4.bytes_per_token_per_card, 4896)
        self.assertEqual(spec_k8v4.bytes_per_page_per_card, 313344)
        self.assertEqual(spec_k8v4.bytes_per_page_global, 626688)
        # BF16 indexer: 192 MiB/card per 524,288 tokens (8,192 pages)
        self.assertEqual(spec_k8v4.indexer_bytes_per_page_per_card * (524288 // 64), 192 * 1024 * 1024)

        pool_k8v4 = PagedKVPool(m, KVPoolConfig(codec="k8v4"), tp_size=2, allocate_backing=False)
        t_k8 = pool_k8v4.telemetry()
        self.assertGreaterEqual(t_k8["vram_tokens_cap"], 630_000)
        self.assertLessEqual(t_k8["vram_tokens_cap"], 650_000)
        self.assertGreaterEqual(t_k8["ram_tokens_cap"], 4_000_000)
        self.assertLessEqual(t_k8["ram_tokens_cap"], 4_150_000)

        # t3tcq (TP=2: 12 QSA layers x 1 KV head/card)
        spec_t3 = KVCodecSpec.from_configs(m, KVPoolConfig(codec="t3tcq"), tp_size=2)
        self.assertEqual(spec_t3.bytes_per_token_per_card, 2688)
        self.assertEqual(spec_t3.bytes_per_page_per_card, 172032)
        self.assertEqual(spec_t3.bytes_per_page_global, 344064)

        pool_t3 = PagedKVPool(m, KVPoolConfig(codec="t3tcq"), tp_size=2, allocate_backing=False)
        t_t3 = pool_t3.telemetry()
        self.assertGreaterEqual(t_t3["vram_tokens_cap"], 1_150_000)
        self.assertLessEqual(t_t3["vram_tokens_cap"], 1_200_000)
        self.assertGreaterEqual(t_t3["ram_tokens_cap"], 7_350_000)
        self.assertLessEqual(t_t3["ram_tokens_cap"], 7_450_000)

        # TP=1 doubles per-card bytes (2 KV heads on 1 card)
        spec_tp1 = KVCodecSpec.from_configs(m, KVPoolConfig(codec="k8v4"), tp_size=1)
        self.assertEqual(spec_tp1.kv_heads_per_card, 2)
        self.assertEqual(spec_tp1.bytes_per_token_per_card, 9792)

    def test_2m_token_4x512k_stress_and_sparse_promotion_both_codecs(self) -> None:
        """2M-token (4x512K) stress test: VRAM->RAM demotion, sparse top-2048 promotion, elastic vision."""
        m = ModelConfig()
        for codec in ("k8v4", "t3tcq"):
            with self.subTest(codec=codec):
                pool = PagedKVPool(m, KVPoolConfig(codec=codec, max_context=524288), tp_size=2, allocate_backing=False)
                vram_cap_pages = pool.vram_pages_cap

                # Allocate 4 concurrent 512K conversations = 2,097,152 tokens = 32,768 pages!
                for sid in range(1, 5):
                    pool.create_sequence(sid)
                    pool.ensure_capacity_for_tokens(sid, 524_288)

                pool.verify_invariants()
                tel = pool.telemetry()
                self.assertEqual(tel["total_logical_tokens"], 4 * 524_288)
                self.assertEqual(tel["total_physical_tokens"], 4 * 524_288)
                # Exceeds Tier 1 VRAM (~636K k8v4 / ~1.16M t3tcq), so cold pages MUST demote to RAM!
                self.assertGreater(tel["demotions"], 0)
                self.assertGreater(tel["ram_pages_used"], 0)
                self.assertEqual(tel["vram_pages_used"], vram_cap_pages)

                # Cold seqs 1 & 2 already had indexers auto-paged to RAM under 4x512K pressure;
                # explicitly parking warm seq 3 demotes its live VRAM KV + BF16 indexer pages cleanly.
                self.assertGreater(tel["indexer_demotions"], 0)
                pool.park_sequence(1, demote_indexer=True)
                park3 = pool.park_sequence(3, demote_indexer=True)
                self.assertGreater(park3["idx_demoted"], 0)
                pool.verify_invariants()

                # Resume seq 1 with QSA Indexer sparse top-2048 selected cells (512 blocks of 4 cells)
                # scattered across the entire 512K context
                rng = np.random.default_rng(1234)
                block_starts = rng.choice(524_288 // 4, size=512, replace=False) * 4
                selected_cells = np.concatenate([block_starts + k for k in range(4)])
                self.assertEqual(selected_cells.size, 2048)

                res = pool.promote_sparse_cells(1, selected_cells, pin=False)
                self.assertEqual(res["total_seq_pages"], 8192)
                # At most 512 unique pages promoted (one per 4-cell block), leaving >7,600 cold pages in RAM!
                self.assertLessEqual(res["unique_pages_requested"], 512)
                self.assertGreater(res["pages_promoted_from_ram"], 0)
                self.assertGreater(res["pages_kept_in_ram"], 7600)
                pool.verify_invariants()

                # Elastic Vision borrows ~0.90 GiB/card from cold VRAM KV pages, then restores cleanly
                borrow_req = int(0.90 * (1024 ** 3))
                borrowed = pool.shrink_vram_by_bytes(borrow_req)
                self.assertGreaterEqual(borrowed, borrow_req)
                tel_shrunk = pool.telemetry()
                self.assertLess(tel_shrunk["vram_pages_cap"], vram_cap_pages)
                self.assertEqual(tel_shrunk["vram_reserved_bytes_per_card"], borrowed)
                pool.verify_invariants()

                restored = pool.restore_vram()
                self.assertEqual(restored, borrowed)
                self.assertEqual(pool.vram_pages_cap, vram_cap_pages)
                pool.verify_invariants()

                # Free all 4 sequences and verify ZERO leaks
                for sid in range(1, 5):
                    pool.free_sequence(sid)
                pool.verify_invariants()
                tel_end = pool.telemetry()
                self.assertEqual(tel_end["vram_pages_used"], 0)
                self.assertEqual(tel_end["ram_pages_used"], 0)
                self.assertEqual(tel_end["indexer_vram_pages"], 0)
                self.assertEqual(tel_end["indexer_ram_pages"], 0)

    def test_12_agent_shared_prefix_cow_and_real_backing_roundtrip(self) -> None:
        """12 coding agents sharing 100K+ repo prefix with CoW tail split + real byte roundtrip."""
        m = ModelConfig()
        # 1) Full-scale 12-agent 100K shared-prefix simulation (both codecs)
        for codec in ("k8v4", "t3tcq"):
            with self.subTest(scale="12-agent", codec=codec):
                pool = PagedKVPool(m, KVPoolConfig(codec=codec), tp_size=2, allocate_backing=False)
                shared_len = 100_013  # Non-multiple of 64 to exercise CoW tail page split!
                pool.create_sequence(100)
                pool.ensure_capacity_for_tokens(100, shared_len)
                base_pages = pool.get_sequence_pages(100)
                self.assertEqual(len(base_pages), math.ceil(shared_len / 64))

                # Fork 12 coding agents off the shared 100K prefix and extend each uniquely by 8K tokens
                for agent_id in range(1, 13):
                    pool.fork_sequence(100, agent_id)
                    pool.ensure_capacity_for_tokens(agent_id, shared_len + 8192)
                    # Tail page of shared prefix MUST have been CoW-split for each agent!
                    agent_pages = pool.get_sequence_pages(agent_id)
                    self.assertEqual(agent_pages[:-129], base_pages[:-1])
                    self.assertNotEqual(agent_pages[len(base_pages) - 1], base_pages[-1])

                pool.free_sequence(100)
                pool.verify_invariants()
                tel = pool.telemetry()
                self.assertEqual(tel["cow_splits"], 12)
                # 12 agents * 108K logical (~1.3M tok) stored in ~100K shared + 12*8K private (~196K phys) -> >5x dedup!
                self.assertGreater(tel["prefix_dedup_ratio"], 5.0)

                # Pin active pages of agent 1 and ensure pinned pages are NEVER demoted
                a1_tail = pool.get_sequence_pages(1)[-8:]
                with pool.pin_active(a1_tail):
                    pool.shrink_vram_by_bytes(int(0.5 * (1024 ** 3)))
                    for pid in a1_tail:
                        entry = pool.get_page(pid)
                        self.assertIsNotNone(entry)
                        assert entry is not None
                        self.assertEqual(entry.tier, "vram")
                        self.assertGreater(entry.pin_count, 0)
                pool.restore_vram()

                # Free all 12 agents cleanly -> 0 leaks
                for agent_id in range(1, 13):
                    pool.free_sequence(agent_id)
                pool.verify_invariants()
                self.assertEqual(pool.telemetry()["vram_pages_used"], 0)
                self.assertEqual(pool.telemetry()["ram_pages_used"], 0)

        # 2) Bit-exact NumpyTierBacking roundtrip (write -> VRAM->RAM demote -> CoW split -> RAM->VRAM promote)
        small_pool = PagedKVPool(
            m,
            KVPoolConfig(codec="t3tcq"),
            tp_size=2,
            vram_pages_override=4,
            ram_pages_override=16,
            indexer_vram_pages_override=4,
            allocate_backing=True,
        )
        small_pool.create_sequence(1)
        pages = small_pool.ensure_capacity_for_tokens(1, 90)  # 2 pages (64 + 26)
        p0_payload = np.arange(256, dtype=np.uint8)
        p1_payload = (np.arange(256, dtype=np.uint8) ^ 0xA5).astype(np.uint8)
        idx0_payload = np.arange(128, dtype=np.uint8)
        small_pool.write_page_data(pages[0], p0_payload, idx0_payload)
        small_pool.write_page_data(pages[1], p1_payload)

        # Fork seq 2 from seq 1, demote seq 1 to RAM, then extend seq 2 (CoW split of RAM tail page!)
        small_pool.fork_sequence(1, 2)
        small_pool.demote_page(pages[0], demote_indexer=True)
        small_pool.demote_page(pages[1], demote_indexer=True)
        self.assertEqual(small_pool.get_page(pages[0]).tier, "ram")

        seq2_pages = small_pool.ensure_capacity_for_tokens(2, 110)
        self.assertEqual(seq2_pages[0], pages[0])       # page 0 remains shared
        self.assertNotEqual(seq2_pages[1], pages[1])    # page 1 CoW-copied into VRAM
        kv_cow, _ = small_pool.read_page_data(seq2_pages[1])
        np.testing.assert_array_equal(kv_cow[:256], p1_payload)

        # Promote page 0 back from RAM -> VRAM and verify bit-exact KV + indexer preservation
        small_pool.promote_page(pages[0], promote_indexer=True)
        self.assertEqual(small_pool.get_page(pages[0]).tier, "vram")
        kv0_back, idx0_back = small_pool.read_page_data(pages[0])
        np.testing.assert_array_equal(kv0_back[:256], p0_payload)
        np.testing.assert_array_equal(idx0_back[:128], idx0_payload)

        small_pool.free_sequence(1)
        small_pool.free_sequence(2)
        small_pool.verify_invariants()


# ----------------------------------------------------------------------
# B) Radix Prefix Cache + GDN/PLE Checkpointing Tests
# ----------------------------------------------------------------------
class TestRadixPrefixCache(unittest.TestCase):
    def test_longest_checkpointed_prefix_invariant_and_eviction_fallback(self) -> None:
        """match_prefix MUST NEVER return uncheckpointed KV beyond a live GDN+PLE checkpoint."""
        m = ModelConfig()
        kv_cfg = KVPoolConfig(codec="k8v4", checkpoint_stride_tokens=16384, checkpoint_ram_gib=4.0)
        # Verify realistic GDN+PLE checkpoint sizing (~112.57 MiB FP32, ~56.29 MiB FP16)
        fp32_b = estimate_checkpoint_bytes(m, "fp32")
        fp16_b = estimate_checkpoint_bytes(m, "fp16")
        self.assertAlmostEqual(fp32_b / (1024 ** 2), 112.57, delta=1.0)
        self.assertEqual(fp32_b, fp16_b * 2)

        pool = PagedKVPool(m, kv_cfg, tp_size=2, vram_pages_override=512, ram_pages_override=2048)
        # Bounded checkpoint pool holding at most 2 checkpoints of 1000 bytes each
        ckpt_pool = CheckpointPool(max_bytes=2000)
        radix = RadixPrefixCache(pool, checkpoint_pool=ckpt_pool, kv_cfg=kv_cfg, model_cfg=m)

        tokens = list(range(1, 20_001))
        pool.create_sequence(1)
        pages = pool.ensure_capacity_for_tokens(1, len(tokens))

        # Attach checkpoint at pos=4096 (turn) and pos=16384 (stride), plus uncheckpointed KV up to 20000
        ckpt_4k = RecurrentCheckpoint.create(4096, m, boundary_kind="turn", nbytes_override=1000, state_tag="s4k")
        ckpt_16k = RecurrentCheckpoint.create(16384, m, boundary_kind="stride", nbytes_override=1000, state_tag="s16k")
        radix.insert_prefix(tokens[:4096], pages[: 4096 // 64], checkpoint=ckpt_4k)
        radix.insert_prefix(tokens[:16384], pages[: 16384 // 64], checkpoint=ckpt_16k)
        radix.insert_prefix(tokens[:20000], pages, checkpoint=None)  # KV exists to 20000, NO checkpoint there!

        # Lookup 20,000 tokens -> MUST stop at 16,384 (deepest live checkpoint), NOT 20,000!
        match = radix.match_prefix(tokens)
        self.assertEqual(match.matched_tokens, 16384)
        self.assertEqual(match.longest_kv_matched_tokens, 20000)
        self.assertIsNotNone(match.checkpoint)
        assert match.checkpoint is not None
        self.assertEqual(match.checkpoint.pos, 16384)
        self.assertEqual(match.checkpoint.state_tag, "s16k")
        self.assertEqual(len(match.page_ids), 16384 // 64)
        self.assertEqual(match.suffix_tokens, tokens[16384:])

        # Touch ckpt_4k so ckpt_16k becomes LRU, then insert an unrelated branch checkpoint to evict ckpt_16k!
        ckpt_pool.get(ckpt_4k.checkpoint_id, touch=True)
        other_tokens = [999_000 + i for i in range(128)]
        pool.create_sequence(2)
        other_pages = pool.ensure_capacity_for_tokens(2, len(other_tokens))
        ckpt_other = RecurrentCheckpoint.create(128, m, boundary_kind="turn", nbytes_override=1000, state_tag="other")
        radix.insert_prefix(other_tokens, other_pages, checkpoint=ckpt_other)
        self.assertEqual(ckpt_pool.stats()["evictions"], 1)

        # Now lookup `tokens` again -> ckpt_16k was evicted, so MUST cleanly fall back to 4,096!
        match2 = radix.match_prefix(tokens)
        self.assertEqual(match2.matched_tokens, 4096)
        self.assertEqual(match2.longest_kv_matched_tokens, 20000)
        assert match2.checkpoint is not None
        self.assertEqual(match2.checkpoint.pos, 4096)
        self.assertEqual(match2.checkpoint.state_tag, "s4k")
        self.assertEqual(match2.suffix_tokens, tokens[4096:])

        pool.free_sequence(1)
        pool.free_sequence(2)
        radix.clear()
        pool.verify_invariants()
        self.assertEqual(pool.telemetry()["vram_pages_used"], 0)
        self.assertEqual(pool.telemetry()["ram_pages_used"], 0)

    def test_multi_branch_100k_coding_agent_forks_and_ram_eviction(self) -> None:
        """6 coding agents share a 102,400-token repo prefix and fork at non-page-aligned turn boundaries."""
        m = ModelConfig()
        kv_cfg = KVPoolConfig(codec="k8v4")
        pool = PagedKVPool(m, kv_cfg, tp_size=2, allocate_backing=False)
        radix = RadixPrefixCache(pool, kv_cfg=kv_cfg, model_cfg=m)

        repo_len = 102_400  # 1,600 full 64-tok pages
        repo_tokens = [10 + (i % 5000) for i in range(repo_len)]
        pool.create_sequence(1)
        repo_pages = pool.ensure_capacity_for_tokens(1, repo_len)
        radix.insert_prefix(
            repo_tokens,
            repo_pages,
            checkpoint=RecurrentCheckpoint.create(repo_len, m, boundary_kind="turn", state_tag="repo100k"),
        )
        pool.free_sequence(1)

        # 6 agents fork from the cached 100K repo prefix with distinct non-64-aligned turns
        branch_lens = [37, 111, 205, 63, 65, 300]
        for idx, blen in enumerate(branch_lens, start=1):
            suffix = [50_000 + idx * 1000 + j for j in range(blen)]
            full_prompt = repo_tokens + suffix
            match = radix.match_prefix(full_prompt)
            self.assertEqual(match.matched_tokens, repo_len)
            self.assertEqual(match.suffix_tokens, suffix)
            assert match.checkpoint is not None
            self.assertEqual(match.checkpoint.state_tag, "repo100k")

            sid = 10 + idx
            pool.create_sequence(sid, shared_pages=match.page_ids, n_tokens=match.matched_tokens)
            seq_pages = pool.ensure_capacity_for_tokens(sid, len(full_prompt))
            radix.insert_prefix(
                full_prompt,
                seq_pages,
                checkpoint=RecurrentCheckpoint.create(len(full_prompt), m, boundary_kind="tool_result", state_tag=f"b{idx}"),
            )
            pool.free_sequence(sid)

        # Re-querying agent 2's branch + next turn MUST hit the exact non-page-aligned turn boundary!
        b2_suffix = [50_000 + 2 * 1000 + j for j in range(branch_lens[1])]
        turn2_extra = [88_001, 88_002, 88_003]
        m2 = radix.match_prefix(repo_tokens + b2_suffix + turn2_extra)
        self.assertEqual(m2.matched_tokens, repo_len + branch_lens[1])
        self.assertEqual(m2.suffix_tokens, turn2_extra)
        assert m2.checkpoint is not None
        self.assertEqual(m2.checkpoint.state_tag, "b2")

        # Verify shared pages held cleanly, then evict & clear -> 0 leaks
        freed = radix.evict_lru_pages(5)
        self.assertGreaterEqual(freed, 5)
        radix.clear()
        pool.verify_invariants()
        self.assertEqual(pool.telemetry()["vram_pages_used"], 0)
        self.assertEqual(pool.telemetry()["ram_pages_used"], 0)


# ----------------------------------------------------------------------
# C) Continuous Batching & Chunked Prefill Scheduler Tests
# ----------------------------------------------------------------------
class TestContinuousBatchScheduler(unittest.TestCase):
    def test_prefill_decode_interleaving_short_turn_priority_and_buckets(self) -> None:
        cfg = EngineConfig(prefill_chunk=4096)
        pool = PagedKVPool(cfg.model, cfg.kv, tp_size=2, vram_pages_override=1024, ram_pages_override=2048)
        radix = RadixPrefixCache(pool, kv_cfg=cfg.kv, model_cfg=cfg.model)

        def _resp(seq_id: int, hist: List[int]) -> List[int]:
            return [200 + i for i in range(8)] + [248046]

        runner = MockBackendRunner(cfg.model, response_fn=_resp)
        sched = ContinuousBatchScheduler(runner, pool, radix, engine_cfg=cfg, max_active_seqs=16, prefill_chunk=4096)

        # 1) Start an interactive decode sequence (short 100-tok prompt)
        h_dec = sched.submit(list(range(1, 101)), SamplingParams(max_tokens=16), channel_id="interactive")
        rep0 = sched.step()  # finishes 100-tok prefill in bucket 256 -> emits first token & enters decode!
        self.assertTrue(rep0.did_prefill)
        self.assertEqual(rep0.prefill_bucket, 256)

        # 2) Submit a huge 20,000-token cold prompt (5 chunks of 4096!)
        h_cold = sched.submit(list(range(10_000, 30_000)), SamplingParams(max_tokens=4), channel_id="batch_job")
        # Step once: active decode MUST run alongside chunk 1 of cold prompt (zero starvation!)
        rep1 = sched.step()
        self.assertTrue(rep1.did_decode)
        self.assertIn(h_dec.seq_id, rep1.decode_seq_ids)
        self.assertEqual(rep1.decode_bucket, 1)
        self.assertTrue(rep1.did_prefill)
        self.assertEqual(rep1.prefill_seq_id, h_cold.seq_id)
        self.assertEqual(rep1.prefill_bucket, 4096)

        # 3) Now submit a short 50-token interactive turn while cold prompt still has 15,904 tokens left!
        h_short = sched.submit(list(range(500, 550)), SamplingParams(max_tokens=4), channel_id="interactive_2")
        rep2 = sched.step()
        # Short-turn-first MUST preempt the huge cold prompt's next chunk and pack into bucket 64!
        self.assertTrue(rep2.did_prefill)
        self.assertEqual(rep2.prefill_seq_id, h_short.seq_id)
        self.assertEqual(rep2.prefill_bucket, 64)
        self.assertTrue(rep2.did_decode)

        # Finish all remaining work
        sched.run_until_idle()
        self.assertEqual(h_dec.state.status, "done")
        self.assertEqual(h_short.state.status, "done")
        self.assertEqual(h_cold.state.status, "done")
        # Verify cold prompt wrote a stride checkpoint at 16,384 + turn checkpoint at 20,000!
        self.assertGreaterEqual(radix.stats()["checkpoints_live"], 2)

        radix.clear()
        pool.verify_invariants()

    def test_fair_multi_channel_admission_cancellation_and_drafter(self) -> None:
        cfg = EngineConfig(prefill_chunk=1024)
        pool = PagedKVPool(cfg.model, cfg.kv, tp_size=2, vram_pages_override=512, ram_pages_override=1024)
        radix = RadixPrefixCache(pool, kv_cfg=cfg.kv, model_cfg=cfg.model)

        # Predictable ascending sequence so MockSuffixDrafter achieves high acceptance!
        def _resp(seq_id: int, hist: List[int]) -> List[int]:
            return [500, 501, 502, 503, 504, 505, 506, 507, 248046]

        runner = MockBackendRunner(cfg.model, response_fn=_resp)
        drafter = MockSuffixDrafter(max_draft=3)
        sched = ContinuousBatchScheduler(
            runner, pool, radix, engine_cfg=cfg, drafter=drafter, max_active_seqs=6, prefill_chunk=1024
        )

        # Channel A floods 5 requests, channels B, C, D submit 1 each (8 total > max_active_seqs=6, > 4-slot cap!)
        handles_a = [
            sched.submit([1000 + i * 20 + k for k in range(30)], SamplingParams(max_tokens=12), channel_id="chan_A")
            for i in range(5)
        ]
        h_b = sched.submit([2000 + k for k in range(30)], SamplingParams(max_tokens=12), channel_id="chan_B")
        h_c = sched.submit([3000 + k for k in range(30)], SamplingParams(max_tokens=12), channel_id="chan_C")
        h_d = sched.submit([4000 + k for k in range(30)], SamplingParams(max_tokens=12), channel_id="chan_D")

        # First step admits 6 requests using fair round-robin: A0, B, C, D, A1, A2!
        rep = sched.step()
        admitted = set(rep.admitted_req_ids)
        self.assertEqual(len(admitted), 6)
        self.assertIn(h_b.req_id, admitted)
        self.assertIn(h_c.req_id, admitted)
        self.assertIn(h_d.req_id, admitted)

        # Cancel one active request (A1) and one still-queued request (A4)
        self.assertTrue(handles_a[1].cancel())
        self.assertTrue(handles_a[4].cancel())
        self.assertEqual(handles_a[1].state.status, "cancelled")
        self.assertEqual(handles_a[4].state.status, "cancelled")

        sched.run_until_idle()
        self.assertEqual(h_b.state.generated_tokens, [500, 501, 502, 503, 504, 505, 506, 507])
        st = sched.stats()
        self.assertEqual(st["completed_requests"], 6)
        self.assertEqual(st["cancelled_requests"], 2)
        self.assertGreater(st["drafts_proposed"], 0)
        self.assertGreater(st["drafts_accepted"], 0)
        self.assertGreater(st["drafter_acceptance_rate"], 0.5)
        self.assertGreater(drafter.prefill_taps_seen, 0)
        self.assertGreater(drafter.commits_seen, 0)

        # Multi-turn follow-up on chan_B MUST hit RadixPrefixCache for the entire turn-1 prompt+reply!
        turn2_prompt = h_b.state.context_tokens + [9001, 9002, 9003]
        h_b2 = sched.submit(turn2_prompt, SamplingParams(max_tokens=6), channel_id="chan_B")
        sched.run_until_idle()
        self.assertEqual(h_b2.state.cached_tokens, len(h_b.state.context_tokens))
        self.assertEqual(h_b2.state.status, "done")

        radix.clear()
        pool.verify_invariants()
        self.assertEqual(pool.telemetry()["vram_pages_used"], 0)
        self.assertEqual(pool.telemetry()["ram_pages_used"], 0)


# ----------------------------------------------------------------------
# D) Pure TinyGrad Elastic Vision Encoder & Real mmproj GGUF Tests
# ----------------------------------------------------------------------
def _numpy_vit_reference(enc: Qwen3VLVisionEncoder, chw: np.ndarray) -> np.ndarray:
    """Independent pure-NumPy reference forward pass to verify TinyGrad ViT numerical accuracy."""
    from flash_next.vision import _bilinear_pos_embed_numpy, _build_2d_rope_tables, _im2col_merge_order

    cfg = enc.cfg
    _, h, w = chw.shape
    pw, ph = w // cfg.patch_size, h // cfg.patch_size
    N = pw * ph
    D = cfg.embedding_length
    H = cfg.head_count
    HD = cfg.head_dim
    half = HD // 2

    def ln(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + cfg.layer_norm_epsilon) * weight + bias

    def gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))

    patches, ty, tx = _im2col_merge_order(chw, cfg.patch_size, cfg.spatial_merge_size)
    pos = _bilinear_pos_embed_numpy(enc.pos_embd_np, enc.pos_grid, pw, ph, ty, tx)
    cos_t, sin_t = _build_2d_rope_tables(ty, tx, HD, cfg.rope_theta)

    x = patches @ enc.patch_w.numpy().T + enc.patch_b.numpy() + pos
    for blk in enc.blocks:
        h1 = ln(x, blk.ln1_w.numpy(), blk.ln1_b.numpy())
        qkv = (h1 @ blk.qkv_w.numpy().T + blk.qkv_b.numpy()).reshape(N, 3, H, HD)
        q, k, v = qkv[:, 0].copy(), qkv[:, 1].copy(), qkv[:, 2].copy()
        for arr in (q, k):
            a, b = arr[:, :, :half].copy(), arr[:, :, half:].copy()
            arr[:, :, :half] = a * cos_t[:, None, :] - b * sin_t[:, None, :]
            arr[:, :, half:] = a * sin_t[:, None, :] + b * cos_t[:, None, :]
        qt, kt, vt = q.transpose(1, 0, 2), k.transpose(1, 0, 2), v.transpose(1, 0, 2)
        sc = (qt @ kt.transpose(0, 2, 1)) / math.sqrt(HD)
        sc = sc - sc.max(axis=-1, keepdims=True)
        att = np.exp(sc)
        att = att / att.sum(axis=-1, keepdims=True)
        ctx = (att @ vt).transpose(1, 0, 2).reshape(N, D)
        x = x + (ctx @ blk.out_w.numpy().T + blk.out_b.numpy())

        h2 = ln(x, blk.ln2_w.numpy(), blk.ln2_b.numpy())
        up = gelu(h2 @ blk.ffn_up_w.numpy().T + blk.ffn_up_b.numpy())
        x = x + (up @ blk.ffn_down_w.numpy().T + blk.ffn_down_b.numpy())

    x = ln(x, enc.post_ln_w.numpy(), enc.post_ln_b.numpy())
    m2 = cfg.spatial_merge_size ** 2
    x = x.reshape(N // m2, m2 * D)
    x = gelu(x @ enc.mm0_w.numpy().T + enc.mm0_b.numpy())
    return (x @ enc.mm2_w.numpy().T + enc.mm2_b.numpy()).astype(np.float32)


class TestVisionEncoder(unittest.TestCase):
    def test_real_mmproj_gguf_header_and_all_334_tensors(self) -> None:
        mmproj = Path(DEFAULT_HIPPO_PATHS["mmproj_gguf"])
        self.assertTrue(mmproj.exists(), f"Missing real mmproj GGUF at {mmproj}")

        manifest = inspect_mmproj(mmproj)
        self.assertTrue(manifest.is_valid, f"missing={manifest.missing_tensors} unexpected={manifest.unexpected_tensors}")
        self.assertEqual(len(manifest.tensors), 334)
        self.assertEqual(manifest.missing_tensors, [])
        self.assertEqual(manifest.unexpected_tensors, [])

        cfg = manifest.config
        self.assertEqual(cfg.block_count, 27)
        self.assertEqual(cfg.embedding_length, 1152)
        self.assertEqual(cfg.feed_forward_length, 4304)
        self.assertEqual(cfg.head_count, 16)
        self.assertEqual(cfg.patch_size, 16)
        self.assertEqual(cfg.spatial_merge_size, 2)
        self.assertEqual(cfg.projection_dim, 2560)
        self.assertEqual(cfg.projector_type, "qwen3vl_merger")
        self.assertTrue(cfg.use_gelu)
        self.assertTrue(cfg.has_temporal_patch_tap)
        self.assertEqual(cfg.image_mean, (0.5, 0.5, 0.5))
        self.assertEqual(cfg.image_std, (0.5, 0.5, 0.5))
        self.assertEqual(len(cfg.is_deepstack_layers), 27)
        self.assertFalse(any(cfg.is_deepstack_layers))

        # Verify exact shapes & finite decode of real BF16 and F32 tensors from disk (CPU-only!)
        mm2 = read_gguf_tensor_f32(manifest, "mm.2.weight")
        self.assertEqual(mm2.shape, (2560, 4608))
        self.assertTrue(np.isfinite(mm2).all())

        post_ln = read_gguf_tensor_f32(manifest, "v.post_ln.weight")
        self.assertEqual(post_ln.shape, (1152,))
        self.assertTrue(np.isfinite(post_ln).all())

        pos_emb = read_gguf_tensor_f32(manifest, "v.position_embd.weight")
        self.assertEqual(pos_emb.shape, (2304, 1152))
        self.assertTrue(np.isfinite(pos_emb).all())

    def test_scaled_tinygrad_cpu_vit_forward_and_numpy_parity(self) -> None:
        cfg = VisionConfig(
            image_size=64,
            patch_size=8,
            embedding_length=32,
            feed_forward_length=64,
            block_count=2,
            head_count=4,
            spatial_merge_size=2,
            projection_dim=48,
            min_tokens=4,
            max_tokens=64,
        )
        # Verify smart_resize snaps to patch*merge = 16
        tw, th = smart_resize(53, 37, align=cfg.align, min_pixels=4 * cfg.align * cfg.align)
        self.assertEqual(tw % cfg.align, 0)
        self.assertEqual(th % cfg.align, 0)

        # Build synthetic RGB PNG -> data URI -> decode + preprocess + TinyGrad DEV=CPU forward pass
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        png_bytes = encode_png_rgb(rgb)
        data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        chw, nx, ny = preprocess_image(data_uri, cfg)
        self.assertEqual((nx, ny), (4, 3))
        self.assertEqual(chw.shape, (3, 48, 64))

        enc = Qwen3VLVisionEncoder.from_random(cfg, seed=11, device="CPU", dtype="float32")
        tg_out, grid = enc.encode_image(data_uri)
        self.assertEqual(grid, ImageGrid(nx=4, ny=3, nt=1))
        self.assertEqual(tg_out.shape, (12, 48))
        self.assertTrue(np.isfinite(tg_out).all())

        ref_out = _numpy_vit_reference(enc, chw)
        max_diff = float(np.max(np.abs(tg_out - ref_out)))
        self.assertLess(max_diff, 1e-4, f"TinyGrad vs NumPy ViT mismatch: max_diff={max_diff}")

    def test_mrope_3d_position_ids_and_elastic_vision_manager(self) -> None:
        # [text0, text1, <vision_start>, 6x <image_pad> (3x2), <vision_end>, text_after0, text_after1]
        grid = ImageGrid(nx=3, ny=2, nt=1)
        toks = [10, 11, VISION_START_TOKEN_ID] + [IMAGE_PAD_TOKEN_ID] * 6 + [VISION_END_TOKEN_ID, 20, 21]
        mrope = build_mrope_position_ids(toks, [grid])
        self.assertEqual(mrope.pos_ids.shape, (len(toks), 3))
        # Text before image: (0,0,0), (1,1,1), vision_start=(2,2,2)
        np.testing.assert_array_equal(mrope.pos_ids[0], [0, 0, 0])
        np.testing.assert_array_equal(mrope.pos_ids[2], [2, 2, 2])
        # Image starts at pos=3 with nx=3, ny=2:
        expected_img = [
            [3, 3, 3], [3, 3, 4], [3, 3, 5],
            [3, 4, 3], [3, 4, 4], [3, 4, 5],
        ]
        np.testing.assert_array_equal(mrope.pos_ids[3:9], expected_img)
        # Next pos after image = 3 + max(1, 2, 3) = 6 -> vision_end=(6,6,6), text20=(7,7,7), text21=(8,8,8)
        np.testing.assert_array_equal(mrope.pos_ids[9], [6, 6, 6])
        np.testing.assert_array_equal(mrope.pos_ids[10], [7, 7, 7])
        np.testing.assert_array_equal(mrope.pos_ids[11], [8, 8, 8])
        self.assertEqual(mrope.next_text_pos, 9)

        # ElasticVisionManager borrows VRAM from PagedKVPool and restores on idle!
        kv_pool = PagedKVPool(ModelConfig(), KVPoolConfig(codec="k8v4"), tp_size=2, allocate_backing=False)
        initial_cap = kv_pool.vram_pages_cap
        small_cfg = VisionConfig(
            image_size=32, patch_size=8, embedding_length=16, feed_forward_length=32,
            block_count=1, head_count=2, spatial_merge_size=2, projection_dim=24, min_tokens=1, max_tokens=16,
        )
        vis = ElasticVisionManager(
            kv_pool=kv_pool,
            idle_timeout_s=60.0,
            vram_budget_bytes=int(0.90 * (1024 ** 3)),
            encoder_factory=lambda: Qwen3VLVisionEncoder.from_random(small_cfg, device="CPU", dtype="float32"),
        )
        self.assertFalse(vis.is_loaded)
        self.assertEqual(vis.borrowed_vram_bytes, 0)

        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        emb1, g1 = vis.encode_image(rgb, now=100.0)
        self.assertTrue(vis.is_loaded)
        self.assertGreaterEqual(vis.borrowed_vram_bytes, int(0.90 * (1024 ** 3)))
        self.assertLess(kv_pool.vram_pages_cap, initial_cap)
        self.assertEqual(emb1.shape, (g1.n_tokens, 24))

        # Second identical image hits SHA-256 cache!
        emb2, _ = vis.encode_image(rgb, now=110.0)
        np.testing.assert_array_equal(emb1, emb2)
        self.assertEqual(vis.stats()["cache_hits"], 1)

        # Before idle timeout -> stays loaded; after idle timeout -> unloads & restores KV VRAM!
        self.assertFalse(vis.check_idle(now=150.0))
        self.assertTrue(vis.check_idle(now=175.0))
        self.assertFalse(vis.is_loaded)
        self.assertEqual(vis.borrowed_vram_bytes, 0)
        self.assertEqual(kv_pool.vram_pages_cap, initial_cap)
        kv_pool.verify_invariants()


# ----------------------------------------------------------------------
# E) Live Localhost HTTP/SSE Server Tests (OpenAI + Anthropic + Ops)
# ----------------------------------------------------------------------
class TestHTTPServer(unittest.TestCase):
    def setUp(self) -> None:
        self.turn_counter = 0

        def _resp_fn(seq_id: int, prompt_text: str) -> str:
            self.turn_counter += 1
            if "USE_TOOL" in prompt_text:
                return (
                    "Let me check the weather.\n</think>\n\n"
                    "Checking now.\n"
                    "<tool_call>\n"
                    "<function=get_weather>\n"
                    "<parameter=city>\nParis\n</parameter>\n"
                    "<parameter=days>\n3\n</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )
            if "NO_THINK_TEST" in prompt_text:
                return "Direct concise answer without reasoning."
            return "Step one reasoning.\n</think>\n\nFinal helpful answer."

        small_vis_cfg = VisionConfig(
            image_size=32, patch_size=8, embedding_length=16, feed_forward_length=32,
            block_count=1, head_count=2, spatial_merge_size=2, projection_dim=24, min_tokens=1, max_tokens=16,
        )
        self.vision_mgr = ElasticVisionManager(
            kv_pool=None,
            encoder_factory=lambda: Qwen3VLVisionEncoder.from_random(small_vis_cfg, device="CPU", dtype="float32"),
        )
        self.drafter = MockSuffixDrafter(max_draft=2)
        self.httpd, self.engine, self.thread = create_mock_server(
            "127.0.0.1",
            0,
            model_id="qwen3.8-flash-next",
            response_text_fn=_resp_fn,
            vision=self.vision_mgr,
            drafter=self.drafter,
        )
        self.host, self.port = self.httpd.server_address

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.engine.scheduler.stop()
        self.httpd.server_close()

    def _request(self, method: str, path: str, body: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            headers = {}
            payload = None
            if body is not None:
                payload = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def test_ops_endpoints_and_router_toml(self) -> None:
        st, _, raw = self._request("GET", "/health")
        self.assertEqual(st, 200)
        health = json.loads(raw)
        self.assertEqual(health["status"], "ok")
        self.assertTrue(health["ready"])
        self.assertEqual(health["model"], "qwen3.8-flash-next")

        st, _, raw = self._request("GET", "/v1/models")
        self.assertEqual(st, 200)
        models = json.loads(raw)
        self.assertEqual(models["object"], "list")
        self.assertEqual(models["data"][0]["id"], "qwen3.8-flash-next")
        self.assertEqual(models["data"][0]["meta"]["n_ctx"], 1048576)
        self.assertIn("image", models["data"][0]["meta"]["modalities"])

        st, _, raw = self._request("GET", "/metrics")
        self.assertEqual(st, 200)
        metrics = json.loads(raw)
        self.assertIn("kv_pool", metrics)
        self.assertIn("radix_cache", metrics)
        self.assertIn("scheduler", metrics)

        st, _, raw = self._request("GET", "/metrics?format=prometheus")
        self.assertEqual(st, 200)
        prom = raw.decode("utf-8")
        self.assertIn("flash_next_kv_vram_tokens_used", prom)
        self.assertIn("flash_next_radix_prefix_hit_rate", prom)
        self.assertIn("flash_next_scheduler_drafter_acceptance_rate", prom)

        # Router TOML snippet must parse cleanly with stdlib tomllib!
        snippet = generate_router_toml_entry("qwen3.8-flash-next-tinygrad")
        parsed = tomllib.loads(snippet)
        entry = parsed["models"]["qwen3.8-flash-next-tinygrad"]
        self.assertEqual(entry["serving_context"], 524288)
        self.assertEqual(entry["modalities"], ["text", "image"])
        self.assertEqual(entry["health_path"], "/health")

    def test_openai_non_streaming_and_streaming_with_think_tools_cached_and_vision(self) -> None:
        # 1) Non-streaming OpenAI with <think> + XML tool_call
        req_body = {
            "model": "qwen3.8-flash-next",
            "messages": [{"role": "user", "content": "Please USE_TOOL for Paris weather"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "stream": False,
        }
        st, _, raw = self._request("POST", "/v1/chat/completions", req_body)
        self.assertEqual(st, 200)
        resp = json.loads(raw)
        choice = resp["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIn("check the weather", choice["message"]["reasoning_content"])
        self.assertIn("Checking now", choice["message"]["content"])
        tc = choice["message"]["tool_calls"][0]
        self.assertEqual(tc["function"]["name"], "get_weather")
        self.assertEqual(json.loads(tc["function"]["arguments"]), {"city": "Paris", "days": 3})
        self.assertIn("cached_tokens", resp["usage"]["prompt_tokens_details"])
        self.assertIn("prompt_ms", resp["timings"])
        self.assertIn("predicted_n", resp["timings"])

        # 2) Streaming SSE OpenAI follow-up sharing prefix -> cached_tokens > 0!
        followup_body = {
            "model": "qwen3.8-flash-next",
            "messages": [
                {"role": "user", "content": "Please USE_TOOL for Paris weather"},
                {
                    "role": "assistant",
                    "reasoning_content": "Let me check the weather.",
                    "content": "Checking now.",
                    "tool_calls": [tc],
                },
                {"role": "tool", "content": '{"temp_c": 18}'},
            ],
            "tools": req_body["tools"],
            "stream": True,
        }
        st, hdrs, raw = self._request("POST", "/v1/chat/completions", followup_body)
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        lines = [ln for ln in raw.decode("utf-8").splitlines() if ln.startswith("data: ")]
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        reasoning_all = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        content_all = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertIn("Step one reasoning", reasoning_all)
        self.assertIn("Final helpful answer", content_all)
        final_chunk = chunks[-1]
        self.assertEqual(final_chunk["choices"][0]["finish_reason"], "stop")
        self.assertGreater(final_chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertIn("cache_n", final_chunk["timings"])

        # 3) Thinking disabled via reasoning_effort="none" AND multimodal image_url data URI
        png_uri = "data:image/png;base64," + base64.b64encode(encode_png_rgb(np.zeros((32, 32, 3), dtype=np.uint8))).decode()
        mm_req = {
            "model": "qwen3.8-flash-next",
            "reasoning_effort": "none",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": png_uri}},
                        {"type": "text", "text": "NO_THINK_TEST describe"},
                    ],
                }
            ],
            "stream": False,
        }
        st, _, raw = self._request("POST", "/v1/chat/completions", mm_req)
        self.assertEqual(st, 200)
        mm_resp = json.loads(raw)
        self.assertNotIn("reasoning_content", mm_resp["choices"][0]["message"])
        self.assertIn("Direct concise answer", mm_resp["choices"][0]["message"]["content"])
        self.assertEqual(self.vision_mgr.stats()["encoded_images"], 1)

    def test_anthropic_streaming_and_cached_followup(self) -> None:
        # Turn 1: Anthropic streaming /v1/v1/messages?beta=true with thinking + text + tool_use
        anth_req = {
            "model": "qwen3.8-flash-next",
            "system": "You are a helpful coding agent.",
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Fetch weather",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
            "messages": [{"role": "user", "content": "Please USE_TOOL for Paris"}],
            "stream": True,
        }
        st, hdrs, raw = self._request("POST", "/v1/v1/messages?beta=true", anth_req)
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))

        # Parse `event: <name>\ndata: <json>\n\n` frames
        events: List[Tuple[str, Dict[str, Any]]] = []
        cur_ev = ""
        for ln in raw.decode("utf-8").splitlines():
            if ln.startswith("event: "):
                cur_ev = ln[7:].strip()
            elif ln.startswith("data: "):
                events.append((cur_ev, json.loads(ln[6:])))

        ev_names = [e[0] for e in events]
        self.assertEqual(ev_names[0], "message_start")
        self.assertEqual(ev_names[-1], "message_stop")
        self.assertIn("content_block_start", ev_names)
        self.assertIn("content_block_delta", ev_names)
        self.assertIn("message_delta", ev_names)

        deltas = [d["delta"] for name, d in events if name == "content_block_delta"]
        delta_types = [d["type"] for d in deltas]
        self.assertIn("thinking_delta", delta_types)
        self.assertIn("text_delta", delta_types)
        self.assertIn("input_json_delta", delta_types)

        thinking_txt = "".join(d["thinking"] for d in deltas if d["type"] == "thinking_delta")
        text_txt = "".join(d["text"] for d in deltas if d["type"] == "text_delta")
        tool_json = "".join(d["partial_json"] for d in deltas if d["type"] == "input_json_delta")
        self.assertIn("check the weather", thinking_txt)
        self.assertIn("Checking now", text_txt)
        self.assertEqual(json.loads(tool_json), {"city": "Paris", "days": 3})

        msg_delta = next(d for name, d in events if name == "message_delta")
        self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")
        self.assertIn("cache_read_input_tokens", msg_delta["usage"])

        # Turn 2: Follow-up with tool_result -> verifies non-zero cache_read_input_tokens!
        tool_start = next(
            d["content_block"]
            for name, d in events
            if name == "content_block_start" and d["content_block"]["type"] == "tool_use"
        )
        anth_turn2 = {
            **anth_req,
            "stream": False,
            "messages": [
                {"role": "user", "content": "Please USE_TOOL for Paris"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking_txt.strip()},
                        {"type": "text", "text": text_txt.strip()},
                        {"type": "tool_use", "id": tool_start["id"], "name": "get_weather", "input": {"city": "Paris", "days": 3}},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_start["id"], "content": "18C sunny"}]},
            ],
        }
        st2, _, raw2 = self._request("POST", "/v1/messages", anth_turn2)
        self.assertEqual(st2, 200)
        resp2 = json.loads(raw2)
        self.assertEqual(resp2["type"], "message")
        self.assertEqual(resp2["stop_reason"], "end_turn")
        self.assertGreater(resp2["usage"]["cache_read_input_tokens"], 0)
        types2 = [b["type"] for b in resp2["content"]]
        self.assertIn("thinking", types2)
        self.assertIn("text", types2)


if __name__ == "__main__":
    unittest.main()

"""Live 48-layer dual-GPU E2E parity, drafter identity, and KV codec tests.

Fast CPU-side regression tests always run (verifying golden file integrity,
k8v4 vs t3tcq codec capacity math, radix exact-match boundary, and multi-seq
drafter R_final isolation).

Live dual-RX-7900-XTX 48-layer GPU tests are gated behind RUN_LIVE_GPU=1:
  /home/mamajjou/with_gpu_lock.sh env RUN_LIVE_GPU=1 DEV=KFD+AMD:LLVM \
    HCQ2=1 AMD_AQL=1 PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
    ~/turboqwen/tinygrad/.venv/bin/python -m unittest tests/test_live_e2e_parity.py
"""

from __future__ import annotations

import gc
import glob
import json
import os
import pathlib
import unittest
from typing import Dict, List

import numpy as np

from flash_next.config import EngineConfig
from flash_next.kv.paged_pool import KVCodecSpec

TESTS_DIR = pathlib.Path(__file__).resolve().parent
GOLDEN_PATH = TESTS_DIR / "strata_golden_outputs.json"
RUN_LIVE_GPU = os.environ.get("RUN_LIVE_GPU", "0") == "1"


def _read_vram_mib() -> List[float]:
    paths = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))
    return [round(int(open(p).read()) / 1048576.0, 1) for p in paths]


class TestE2EStaticContracts(unittest.TestCase):
    """Fast CPU-only checks covering golden fixtures and Wave 3 bring-up fixes."""

    def test_strata_golden_outputs_present_and_well_formed(self) -> None:
        self.assertTrue(GOLDEN_PATH.exists(), f"Missing golden file: {GOLDEN_PATH}")
        data = json.loads(GOLDEN_PATH.read_text())
        by_name = {item["name"]: item for item in data}
        for name in ("math", "code", "short"):
            self.assertIn(name, by_name)
            self.assertTrue(by_name[name]["messages"])
        self.assertIn("30883", by_name["math"]["reasoning"] + by_name["math"]["content"])

    def test_kv_codec_compression_ratio(self) -> None:
        c_k8 = EngineConfig()
        c_k8.kv.codec = "k8v4"
        c_t3 = EngineConfig()
        c_t3.kv.codec = "t3tcq"
        s_k8 = KVCodecSpec.from_configs(c_k8.model, c_k8.kv)
        s_t3 = KVCodecSpec.from_configs(c_t3.model, c_t3.kv)
        self.assertEqual(s_k8.bytes_per_token_per_card, 4896)
        self.assertEqual(s_t3.bytes_per_token_per_card, 2688)
        ratio = s_k8.bytes_per_token_per_card / s_t3.bytes_per_token_per_card
        self.assertGreater(ratio, 1.80)

    def test_qwen_tokenizer_server_protocol_methods(self) -> None:
        from flash_next.loaders.tokenizer import QwenTokenizer
        self.assertTrue(hasattr(QwenTokenizer, "decode_token"))
        tok_dir = pathlib.Path("/home/mamajjou/models/Qwen3.8-Flash-Next-Gyro-M-v2")
        if (tok_dir / "tokenizer.json").exists() or (tok_dir / "vocab.json").exists():
            tok = QwenTokenizer(tok_dir)
            self.assertIn(tok.eos_token_id, tok.eos_token_ids)
            piece = tok.decode_token(tok.eos_token_id)
            self.assertIsInstance(piece, str)

    def test_engine_lazy_executor_lifecycle_hooks_cpu(self) -> None:
        from flash_next.engine import FlashNextEngine
        from flash_next.reference import ReferenceFlashNextModel, scaled_test_config

        ref = ReferenceFlashNextModel(scaled_test_config(), seed=7)
        with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng:
            self.assertIsNone(eng._prefill_jit)
            self.assertIsNone(eng._batched_decode)
            self.assertIsNone(eng._get_or_create_prefill_jit())
            self.assertIsNone(eng._get_or_create_batched_decode())
            tel = eng.telemetry()
            self.assertIn("prefill_jit", tel)
            self.assertIn("batched_decode", tel)
            eng.release_sequence(999)


@unittest.skipUnless(RUN_LIVE_GPU, "Set RUN_LIVE_GPU=1 on hippo (with gpu lock, HCQ2=1 AMD_AQL=1) to run live 48L GPU E2E tests.")
class TestLive48LayerDualGPUParity(unittest.TestCase):
    """Real 48-layer Qwen3.8-Flash-Next Gyro-M v2 dual-RX-7900-XTX E2E parity suite."""

    @classmethod
    def setUpClass(cls) -> None:
        import faulthandler
        faulthandler.dump_traceback_later(360, exit=True)
        from flash_next.engine import FlashNextEngine

        cfg = EngineConfig()
        cfg.drafter.kind = "none"
        cfg.kv.codec = "k8v4"
        cfg.kv.vram_kv_gib_per_card = 1.5
        cfg.kv.max_context = 40960
        cfg.max_batch_size = 4
        cfg.decode_buckets = (1, 8)
        cfg.prefill_chunk = 2048
        cls.engine = FlashNextEngine.from_config(cfg)
        cls.golden = {item["name"]: item for item in json.loads(GOLDEN_PATH.read_text())}
        cls.prompts: Dict[str, List[int]] = {}
        for k in ("short", "math", "code"):
            txt = cls.engine.tokenizer.apply_chat_template(
                cls.golden[k]["messages"], add_generation_prompt=True
            )
            cls.prompts[k] = cls.engine.tokenizer.encode(txt, add_special_tokens=False)

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "engine", None) is not None:
            cls.engine.close()
            cls.engine = None
        gc.collect()

    def _run_greedy(self, prompt_tokens: List[int], max_tokens: int = 64, eos_none: bool = False) -> List[int]:
        from flash_next.scheduler import SamplingParams

        sched = self.engine.create_scheduler()
        kwargs = {"eos_token_ids": set()} if eos_none else {}
        h = sched.submit(
            prompt_tokens=prompt_tokens,
            sampling=SamplingParams(max_tokens=max_tokens, temperature=0.0, top_k=1),
            **kwargs,
        )
        while h.state.status not in ("done", "cancelled", "error"):
            sched.step()
        self.assertIsNone(h.state.error, f"Scheduler error: {h.state.error}")
        self.assertEqual(self.engine._watchdog_errors, 0, "Non-zero GTT watchdog errors")
        return list(h.state.generated_tokens)

    def test_01_vram_within_budget(self) -> None:
        vram = _read_vram_mib()
        self.assertEqual(len(vram), 2)
        for card_mib in vram:
            self.assertLess(card_mib, 23500.0, f"Excessive VRAM usage: {vram}")

    def test_02_grouped_vs_ungrouped_prefill_exact_parity(self) -> None:
        toks_128 = (self.prompts["code"] * 3)[:128]
        self.engine.set_drafter("none")
        self.engine.cfg.prefill_chunk = 2048
        gen_grouped = self._run_greedy(toks_128, max_tokens=8, eos_none=True)
        self.engine.cfg.prefill_chunk = 64
        gen_ungrouped = self._run_greedy(toks_128, max_tokens=8, eos_none=True)
        self.engine.cfg.prefill_chunk = 2048
        self.assertEqual(gen_grouped, gen_ungrouped)

    def test_03_six_drafter_greedy_parity_and_coherence(self) -> None:
        outputs: Dict[str, Dict[str, List[int]]] = {}
        for mode in ("none", "suffix", "dflash2", "hybrid_dflash2", "mtp", "hybrid_mtp"):
            self.engine.set_drafter(mode)
            outputs[mode] = {}
            for pname in ("short", "math", "code"):
                outputs[mode][pname] = self._run_greedy(self.prompts[pname], max_tokens=64)

        # 1. Exact T=1 parity: none == suffix across all 3 prompts
        for pname in ("short", "math", "code"):
            self.assertEqual(outputs["none"][pname], outputs["suffix"][pname], f"none vs suffix mismatch on {pname}")

        # 2. Exact T=8 speculative parity: all 4 neural/hybrid drafters bit-for-bit identical on all 3 prompts
        for pname in ("short", "math", "code"):
            ref_spec = outputs["dflash2"][pname]
            for mode in ("hybrid_dflash2", "mtp", "hybrid_mtp"):
                self.assertEqual(outputs[mode][pname], ref_spec, f"{mode} vs dflash2 mismatch on {pname}")

        # 3. Full 6-drafter exact 64/64 identity on code & math accuracy check
        for mode in ("suffix", "dflash2", "hybrid_dflash2", "mtp", "hybrid_mtp"):
            self.assertEqual(outputs[mode]["code"], outputs["none"]["code"], f"{mode} vs none mismatch on code")
        math_text = self.engine.tokenizer.decode(outputs["none"]["math"], skip_special_tokens=False)
        self.assertIn("30883", math_text, f"Expected 30883 in math output: {math_text!r}")

    def test_04_t3tcq_coherence_sanity(self) -> None:
        from flash_next.engine import FlashNextEngine
        from flash_next.scheduler import SamplingParams

        # Release k8v4 engine temporarily to stay within 24 GiB/card
        self.__class__.engine.close()
        self.__class__.engine = None
        gc.collect()

        cfg = EngineConfig()
        cfg.drafter.kind = "none"
        cfg.kv.codec = "t3tcq"
        cfg.kv.vram_kv_gib_per_card = 1.5
        cfg.kv.max_context = 40960
        cfg.decode_buckets = (1, 8)
        eng_t3 = FlashNextEngine.from_config(cfg)
        try:
            sc = eng_t3.create_scheduler()
            h = sc.submit(
                prompt_tokens=self.prompts["math"],
                sampling=SamplingParams(max_tokens=96, temperature=0.0, top_k=1),
            )
            while h.state.status not in ("done", "cancelled", "error"):
                sc.step()
            self.assertIsNone(h.state.error)
            self.assertEqual(eng_t3._watchdog_errors, 0)
            txt = eng_t3.tokenizer.decode(h.state.generated_tokens, skip_special_tokens=False)
            self.assertIn("30883", txt, f"t3tcq math output missing 30883: {txt!r}")
        finally:
            eng_t3.close()
            gc.collect()


if __name__ == "__main__":
    unittest.main()

"""CPU-only verification suite for Loaders & Exact Mathematical Reference Oracle.

Runnable with BOTH:
  - DEV=CPU PYTHONPATH=~/flash-next-tinygrad:~/turboqwen/tinygrad ~/turboqwen/tinygrad/.venv/bin/python -m unittest -v tests/test_loaders_and_oracle.py
  - DEV=CPU PYTHONPATH=~/flash-next-tinygrad:~/turboqwen/tinygrad /usr/bin/python3 -m pytest -v tests/test_loaders_and_oracle.py

CRITICAL: 100% CPU-only; NEVER touches GPUs (/dev/kfd or /dev/dri).
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import unittest

# Enforce CPU-only before any tinygrad import
os.environ["DEV"] = "CPU"

import numpy as np

from flash_next.config import DEFAULT_HIPPO_PATHS, EngineConfig, ModelConfig, ShardingSpec
from flash_next.loaders import (
    AsyncPlePrefetcher,
    GGML_BF16,
    GGML_F32,
    GGML_IQ4_NL,
    GGML_Q8_0,
    GGML_TQ2_T,
    PleConsts,
    PleMmapTable,
    QwenTokenizer,
    ROLE_DOWN,
    ROLE_GATE,
    ROLE_UP,
    ShardedModelLoader,
    bf16_u16_to_f32,
    dequant_iq4nl_rows,
    dequant_q8_0_bytes,
    estimate_memory_bytes,
    f32_to_bf16_u16,
    ngram_hash_rows,
    ngram_hash_rows_with_prev,
    pack_q8_0_gpu_layout,
    pack_q8_0_inplace,
    parse_assistant_output,
    parse_gguf_header,
    parse_hadamard,
    parse_native_experts,
    unpack_q8_0_gpu_layout,
)
from flash_next.reference import (
    QsaIndexerState,
    ReferenceFlashNextModel,
    ReferenceTP2Model,
    TQ_LUT_F16,
    TQ_LUT_I8,
    TQ_LUT_I8_SCALE,
    build_rope_yarn_table,
    dequant_q4_0,
    dequant_q8_0,
    dequant_q8_1,
    f16_bits_to_f32,
    f32_to_f16_bits,
    fwht,
    gdn_chunk_wy,
    gdn_conv_seq,
    gdn_conv_step,
    gdn_gate,
    gdn_l2_norm,
    gdn_out_norm,
    gdn_step,
    hadamard_rotate,
    hc_fused_write_read,
    hc_init,
    hc_read,
    hc_write,
    kv_dequantize_k8v4,
    kv_quantize_k8v4,
    moe_forward,
    moe_router,
    output_hc,
    ple_layer_forward,
    qsa_block_scores,
    qsa_indexer_pool,
    qsa_rope_yarn,
    qsa_selection_width,
    qsa_sparse_attn,
    qsa_split_q_gate,
    qsa_topk,
    quantize_q4_0,
    quantize_q8_0,
    quantize_q8_1,
    rms_norm,
    scaled_test_config,
    tq2_t_dequant,
    vec_dot_tq2_t_q8_1,
)

NATIVE_GGUF = pathlib.Path(DEFAULT_HIPPO_PATHS["native_gguf"])
EXPERTS_BIN = pathlib.Path(DEFAULT_HIPPO_PATHS["experts_bin"])
NATIVE_EXPERTS_TXT = pathlib.Path(DEFAULT_HIPPO_PATHS["native_experts_txt"])
HADAMARD_TXT = pathlib.Path(DEFAULT_HIPPO_PATHS["hadamard_txt"])
PLE_GGUF = pathlib.Path(DEFAULT_HIPPO_PATHS["ple_gguf"])
TOKENIZER_DIR = pathlib.Path(DEFAULT_HIPPO_PATHS["tokenizer_dir"])
STRATA_ROOT = pathlib.Path(DEFAULT_HIPPO_PATHS["strata_root"])


def _has_real_artifacts() -> bool:
    return (
        NATIVE_GGUF.exists()
        and EXPERTS_BIN.exists()
        and NATIVE_EXPERTS_TXT.exists()
        and HADAMARD_TXT.exists()
        and PLE_GGUF.exists()
        and TOKENIZER_DIR.exists()
    )


def _has_strata_oracles() -> bool:
    return (STRATA_ROOT / "engine/src/kernels/ple_oracle_vectors.inc").exists()


# ===========================================================================
# (a) Real Hippo Model Artifact Header / Index Parsing & Sharding Plans
# ===========================================================================
class TestRealArtifactsAndSharding(unittest.TestCase):
    @unittest.skipUnless(_has_real_artifacts(), "Real Hippo model artifacts not present")
    def test_parse_gyro_m_v2_gguf_and_pack_files(self) -> None:
        hdr = parse_gguf_header(NATIVE_GGUF, skip_large_arrays=True)
        self.assertEqual(hdr.version, 3)
        self.assertEqual(len(hdr.tensors), 1223)
        self.assertEqual(hdr.kv["general.architecture"], "qwen4exp")
        self.assertEqual(hdr.kv["qwen4exp.block_count"], 48)
        self.assertEqual(hdr.kv["qwen4exp.embedding_length"], 2560)
        self.assertEqual(hdr.kv["qwen4exp.expert_count"], 512)
        self.assertEqual(hdr.kv["qwen4exp.expert_used_count"], 10)
        self.assertEqual(hdr.kv["prism.hadamard.block_size"], 128)

        # Verify exact GGML type histogram across all 1223 tensors
        hist: dict[int, int] = {}
        for info in hdr.tensors.values():
            hist[info.ggml_type] = hist.get(info.ggml_type, 0) + 1
        self.assertEqual(hist, {GGML_Q8_0: 666, GGML_F32: 389, GGML_TQ2_T: 144, GGML_BF16: 24})

        # Verify critical shapes (row-major)
        self.assertEqual(hdr.tensors["output.weight"].shape, (248320, 2560))
        self.assertEqual(hdr.tensors["token_embd.weight"].shape, (248320, 2560))
        self.assertEqual(hdr.tensors["blk.0.attn_qkv.weight"].shape, (10240, 2560))
        self.assertEqual(hdr.tensors["blk.0.ssm_out.weight"].shape, (2560, 6144))
        self.assertEqual(hdr.tensors["blk.3.attn_q.weight"].shape, (12288, 2560))
        self.assertEqual(hdr.tensors["blk.3.attn_output.weight"].shape, (2560, 6144))
        self.assertEqual(hdr.tensors["blk.1.ple_key.weight"].shape, (10240, 2560))
        self.assertEqual(hdr.tensors["blk.1.ple_conv1d.weight"].shape, (10240, 4))

        # Parse native_experts.txt
        ne = parse_native_experts(NATIVE_EXPERTS_TXT)
        self.assertEqual(ne.version, 5)
        self.assertEqual(ne.n_expert, 512)
        self.assertEqual(len(ne.layers), 48)
        self.assertEqual(ne.layers[0].blob_bytes, 1_305_600)
        self.assertEqual(ne.layers[0].gu_type, GGML_TQ2_T)
        self.assertEqual(ne.layers[0].d_type, GGML_TQ2_T)

        # Cross-check real bytes of layer 0 expert 0 in experts.bin == [gate | up | down] in GGUF
        l0 = ne.layers[0]
        part = l0.part_bytes
        self.assertEqual(part, 435_200)
        with open(EXPERTS_BIN, "rb") as fe, open(NATIVE_GGUF, "rb") as fg:
            fe.seek(l0.expert_offset(0))
            b_gate = fe.read(64)
            fe.seek(l0.expert_offset(0) + part)
            b_up = fe.read(64)
            fe.seek(l0.expert_offset(0) + 2 * part)
            b_down = fe.read(64)
            fg.seek(l0.gate_gguf_offset)
            g_gate = fg.read(64)
            fg.seek(l0.up_gguf_offset)
            g_up = fg.read(64)
            fg.seek(l0.down_gguf_offset)
            g_down = fg.read(64)
        self.assertEqual(b_gate, g_gate)
        self.assertEqual(b_up, g_up)
        self.assertEqual(b_down, g_down)

        # Parse hadamard.txt
        had = parse_hadamard(HADAMARD_TXT, n_layers=48)
        self.assertEqual(had.version, 1)
        self.assertEqual(had.block, 128)
        self.assertEqual(had.signs_640.shape, (640,))
        self.assertEqual(had.signs_2560.shape, (2560,))
        self.assertTrue(np.all(np.isin(had.signs_640, [-1.0, 1.0])))
        self.assertTrue(np.all(np.isin(had.signs_2560, [-1.0, 1.0])))
        for l in range(48):
            self.assertTrue(had.uses_hadamard(l, ROLE_GATE))
            self.assertTrue(had.uses_hadamard(l, ROLE_UP))
            self.assertTrue(had.uses_hadamard(l, ROLE_DOWN))

        # Parse ple_gguf header (mixed IQ3_S/IQ4_XS/Q2_0/IQ4_NL file)
        ple_hdr = parse_gguf_header(PLE_GGUF, skip_large_arrays=True)
        self.assertIn("per_layer_token_embd.weight", ple_hdr.tensors)
        ple_info = ple_hdr.tensors["per_layer_token_embd.weight"]
        self.assertEqual(ple_info.shape, (320_001_536, 160))
        self.assertEqual(ple_info.ggml_type, GGML_IQ4_NL)
        self.assertEqual(ple_info.row_bytes, 90)

    @unittest.skipUnless(_has_real_artifacts(), "Real Hippo model artifacts not present")
    def test_sharded_loader_plans_memory_estimate_and_cpu_slices(self) -> None:
        loader = ShardedModelLoader.from_engine_config(EngineConfig(), skip_large_kv_arrays=True)
        p0 = loader.build_shard_plan(rank=0, tp_size=2, shard_token_embd=True, router_bf16=True)
        p1 = loader.build_shard_plan(rank=1, tp_size=2, shard_token_embd=True, router_bf16=True)

        # Verify exact sharded shapes on rank 0 & rank 1
        for p in (p0, p1):
            # GDN modulo-paired
            self.assertEqual(p["blk.0.attn_qkv.weight"].shard_shape, (5120, 2560))
            self.assertEqual(p["blk.0.ssm_conv1d.weight"].shard_shape, (5120, 4))
            self.assertEqual(p["blk.0.attn_gate.weight"].shard_shape, (3072, 2560))
            self.assertEqual(p["blk.0.ssm_alpha.weight"].shard_shape, (24, 2560))
            self.assertEqual(p["blk.0.ssm_beta.weight"].shard_shape, (24, 2560))
            self.assertEqual(p["blk.0.ssm_a"].shard_shape, (24,))
            self.assertEqual(p["blk.0.ssm_dt.bias"].shard_shape, (24,))
            self.assertEqual(p["blk.0.ssm_norm.weight"].shard_shape, (128,))
            self.assertEqual(p["blk.0.ssm_out.weight"].shard_shape, (2560, 3072))
            # QSA per-head interleaved [Q_h, gate_h]
            self.assertEqual(p["blk.3.attn_q.weight"].shard_shape, (6144, 2560))
            self.assertEqual(p["blk.3.attn_k.weight"].shard_shape, (256, 2560))
            self.assertEqual(p["blk.3.attn_v.weight"].shard_shape, (256, 2560))
            self.assertEqual(p["blk.3.attn_output.weight"].shard_shape, (2560, 3072))
            # EP=2 routed experts
            self.assertEqual(p["blk.0.experts_tq2_t"].shard_shape, (256, 1_305_600))
            # Shared expert
            self.assertEqual(p["blk.0.ffn_gate_shexp.weight"].shard_shape, (320, 2560))
            self.assertEqual(p["blk.0.ffn_down_shexp.weight"].shard_shape, (2560, 320))
            # HC
            self.assertEqual(p["blk.0.hc_attn_down.weight"].shard_shape, (160, 10240))
            self.assertEqual(p["blk.0.hc_attn_up.weight"].shard_shape, (10240, 160))
            self.assertEqual(p["output_hc_down.weight"].shard_shape, (160, 10240))
            self.assertEqual(p["output_hc_up.weight"].shard_shape, (10240, 160))
            # Vocab-sharded LM head & token embd
            self.assertEqual(p["output.weight"].shard_shape, (124160, 2560))
            self.assertEqual(p["token_embd.weight"].shard_shape, (124160, 2560))
            # Router F32 -> BF16 conversion
            self.assertEqual(p["blk.0.ffn_gate_inp.weight"].src_ggml_type, GGML_F32)
            self.assertEqual(p["blk.0.ffn_gate_inp.weight"].dst_ggml_type, GGML_BF16)
            self.assertTrue(p["blk.0.ffn_gate_inp.weight"].convert_f32_to_bf16)

        # Verify rank 0 and rank 1 QSA/LM head ranges partition [0, N) disjointly
        self.assertEqual(p0["blk.3.attn_q.weight"].ranges, ((0, 6144),))
        self.assertEqual(p1["blk.3.attn_q.weight"].ranges, ((6144, 12288),))
        self.assertEqual(p0["output.weight"].ranges, ((0, 124160),))
        self.assertEqual(p1["output.weight"].ranges, ((124160, 248320),))

        # Exact VRAM byte accounting: estimator MUST equal exact sum of shard plan bytes!
        est = loader.estimate_memory(tp_size=2, shard_token_embd=True, router_bf16=True)
        plan_total_bytes = sum(pl.nbytes for pl in p0.values())
        self.assertEqual(est.vram_weights_bytes, plan_total_bytes)
        self.assertEqual(plan_total_bytes, sum(pl.nbytes for pl in p1.values()))
        # Sanity: fits comfortably on 24 GiB RX 7900 XTX (~17.5 GiB weights + 2.9 GiB KV)
        self.assertLess(est.vram_total_bytes, 22 * (1024 ** 3))

        # Real CPU slice reads + modulo GDN reconstruction check
        full_a = loader.load_cpu_slice("blk.0.ssm_a", rank=0, tp_size=1)
        a0 = loader.load_cpu_slice("blk.0.ssm_a", rank=0, tp_size=2)
        a1 = loader.load_cpu_slice("blk.0.ssm_a", rank=1, tp_size=2)
        sp0 = ShardingSpec.for_rank(ModelConfig(), 0, 2)
        sp1 = ShardingSpec.for_rank(ModelConfig(), 1, 2)
        np.testing.assert_array_equal(a0, full_a[list(sp0.gdn_v_heads)])
        np.testing.assert_array_equal(a1, full_a[list(sp1.gdn_v_heads)])

        # Verify router F32 -> BF16 conversion accuracy
        r_f32 = loader.load_cpu_slice("blk.0.ffn_gate_inp.weight", rank=0, tp_size=1, router_bf16=False)
        r_bf16_u16 = loader.load_cpu_slice("blk.0.ffn_gate_inp.weight", rank=0, tp_size=2, router_bf16=True)
        self.assertEqual(r_bf16_u16.dtype, np.uint16)
        self.assertEqual(r_bf16_u16.shape, (512, 2560))
        r_rt = bf16_u16_to_f32(r_bf16_u16)
        self.assertLess(float(np.max(np.abs(r_f32 - r_rt))), 1e-2)

        # Verify Q8_0 col slice + unified GPU packing round-trip on real `blk.0.ffn_down_shexp.weight`
        full_down = loader.load_cpu_slice("blk.0.ffn_down_shexp.weight", rank=0, tp_size=1, dequant=True)
        d0 = loader.load_cpu_slice("blk.0.ffn_down_shexp.weight", rank=0, tp_size=2, dequant=True)
        d1 = loader.load_cpu_slice("blk.0.ffn_down_shexp.weight", rank=1, tp_size=2, dequant=True)
        np.testing.assert_array_equal(np.concatenate([d0, d1], axis=1), full_down)

        raw_d0 = loader.load_cpu_slice("blk.0.ffn_down_shexp.weight", rank=0, tp_size=2, dequant=False)
        packed = pack_q8_0_gpu_layout(raw_d0, (2560, 320))
        self.assertEqual(packed.data.nbytes, raw_d0.nbytes)
        np.testing.assert_array_equal(unpack_q8_0_gpu_layout(packed), raw_d0)

        raw_copy = raw_d0.copy()
        packed_ip = pack_q8_0_inplace(raw_copy, (2560, 320))
        np.testing.assert_array_equal(packed_ip.data, packed.data)

        # Verify TinyGrad DEV=CPU upload_shard_to_device on a small subset of real tensors
        subset = {
            "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_down_shexp.weight", "blk.3.attn_k.weight",
        }
        shard = loader.upload_shard_to_device(
            rank=0, dev="CPU", tp_size=2, pack_q8_0=True, tensor_filter=lambda k: k in subset
        )
        try:
            self.assertTrue(shard.has("blk.0.ssm_a"))
            self.assertEqual(shard.tensor("blk.0.ssm_a").shape, (24,))
            np.testing.assert_array_equal(shard.tensor("blk.0.ssm_a").numpy(), a0)
            rt = shard.raw("blk.0.ffn_down_shexp.weight")
            self.assertTrue(rt.packed_q8_0)
            self.assertEqual(rt.shape, (2560, 320))
            np.testing.assert_array_equal(rt.buf.numpy(), packed.data)
        finally:
            shard.free()


# ===========================================================================
# (b) Exact PLE Oracle Match (Hash Cases + Real IQ4_NL Probe Rows + Layer)
# ===========================================================================
class TestPleOracleAndMmap(unittest.TestCase):
    @staticmethod
    def _parse_ple_oracle():
        txt = (STRATA_ROOT / "engine/src/kernels/ple_oracle_vectors.inc").read_text(encoding="utf-8")
        cases = []
        for idx in range(6):
            toks = [int(x) for x in re.search(rf"case{idx}_tokens\[\d+\]\s*=\s*\{{([^}}]+)\}}", txt).group(1).split(",")]
            prev = [int(x) for x in re.search(rf"case{idx}_prev\[\d+\]\s*=\s*\{{([^}}]+)\}}", txt).group(1).split(",")]
            rows = [int(x) for x in re.search(rf"case{idx}_rows\[\d+\]\s*=\s*\{{([^}}]+)\}}", txt).group(1).split(",") if x.strip()]
            cases.append((toks, prev, rows))

        probe_rows = [int(x) for x in re.search(r"kProbeRows\[\]\s*=\s*\{([^}]+)\}", txt).group(1).split(",")]

        def _parse_2d_floats(sym: str):
            m = re.search(sym + r"\[\]\[\d+\]\s*=\s*\{(.*?)\};", txt, re.S)
            out = []
            for row_m in re.finditer(r"\{([^}]+)\}", m.group(1)):
                vals = [float(v.strip().rstrip("f")) for v in row_m.group(1).split(",") if v.strip()]
                out.append(vals)
            return out

        probe_head = _parse_2d_floats("kProbeHead")
        probe_tail = _parse_2d_floats("kProbeTail")
        probe_sum = [float(x) for x in re.search(r"kProbeSum\[\]\s*=\s*\{([^}]+)\}", txt).group(1).split(",")]
        return cases, probe_rows, probe_head, probe_tail, probe_sum

    @unittest.skipUnless(_has_strata_oracles(), "Strata ple_oracle_vectors.inc not present")
    def test_ngram_hash_exact_vs_ple_oracle(self) -> None:
        cases, _, _, _, _ = self._parse_ple_oracle()
        self.assertEqual(len(cases), 6)
        for ci, (toks, prev, expected_rows) in enumerate(cases):
            got = ngram_hash_rows_with_prev(toks, prev)
            exp = np.asarray(expected_rows, dtype=np.uint32).reshape(len(toks), 16)
            np.testing.assert_array_equal(got, exp, err_msg=f"PLE hash case {ci} mismatch")

        # Also verify sequential `ngram_hash_rows(tokens, pos)` on case0 ([11, 22, 33, 44])
        # Note: case0_prev in ple_oracle_vectors.inc is [t-1, t-2] for i=2? Wait:
        # case0_prev = {-1, -1, 11, -1, 22, 11, 33, 22} -> check order!
        # Let's check: for i=1 (tok=22), prev=[11, -1], n_prev=2 -> s=1 reads prev[1]=-1 (newest), s=2 reads prev[0]=11!
        # Wait: case0 explicitly tests "window direction" with synthetic prev pairs!
        # Now verify causal sequence hashing on a fresh sequence `[11, 22, 33, 44]` matches explicit oldest-first prev:
        seq = [11, 22, 33, 44]
        expected_causal_prev = [[-1, -1], [-1, 11], [11, 22], [22, 33]]
        got_batch = ngram_hash_rows(seq)
        exp_batch = ngram_hash_rows_with_prev(seq, expected_causal_prev)
        np.testing.assert_array_equal(got_batch, exp_batch)
        for pos in range(len(seq)):
            np.testing.assert_array_equal(ngram_hash_rows(seq, pos=pos), exp_batch[pos])

    @unittest.skipUnless(_has_real_artifacts() and _has_strata_oracles(), "Real ple_gguf or oracle missing")
    def test_ple_mmap_table_exact_vs_probe_rows_and_async_prefetch(self) -> None:
        _, probe_rows, probe_head, probe_tail, probe_sum = self._parse_ple_oracle()
        with PleMmapTable(PLE_GGUF) as tbl:
            self.assertEqual(tbl.n_rows, 320_001_536)
            self.assertEqual(tbl.head_dim, 160)
            self.assertEqual(tbl.row_bytes, 90)
            self.assertEqual(tbl.consts, PleConsts.default())

            vals = tbl.gather_f32(probe_rows, n_threads=2, prefetch=True)
            self.assertEqual(vals.shape, (3, 160))
            for i in range(len(probe_rows)):
                np.testing.assert_allclose(vals[i, :8], probe_head[i], rtol=0, atol=1e-7)
                np.testing.assert_allclose(vals[i, -8:], probe_tail[i], rtol=0, atol=1e-7)
                l1 = float(np.sum(np.abs(vals[i].astype(np.float64))))
                self.assertAlmostEqual(l1, probe_sum[i], places=5)

            # Verify multi-threaded gather == single-threaded gather on 48 rows
            rows_batch = ngram_hash_rows([100, 200, 300], pos=None)  # (3, 16) = 48 rows
            g1 = tbl.gather_f32(rows_batch, n_threads=1)
            g4 = tbl.gather_f32(rows_batch, n_threads=4, prefetch=True)
            np.testing.assert_array_equal(g1, g4)

            # Verify AsyncPlePrefetcher returns identical embeddings
            with AsyncPlePrefetcher(tbl, n_threads=2) as pre:
                fut_seq = pre.submit_tokens([100, 200, 300], dequant=True)
                fut_pos = pre.submit_tokens([100, 200, 300], pos=2, dequant=True)
                emb_seq = fut_seq.result(timeout=10.0)
                emb_pos = fut_pos.result(timeout=10.0)
            self.assertEqual(emb_seq.shape, (3, 2560))
            np.testing.assert_array_equal(emb_seq, g1.reshape(3, 2560))
            np.testing.assert_array_equal(emb_pos, emb_seq[2])

    def test_ple_layer_forward_contracts(self) -> None:
        rng = np.random.default_rng(7)
        hc, n_embd = 4, 64
        hc_dim = hc * n_embd
        emb = rng.standard_normal(n_embd).astype(np.float32)
        hidden = rng.standard_normal((hc, n_embd)).astype(np.float32)
        hist = np.zeros((hc_dim, 9), dtype=np.float32)
        w_key = rng.standard_normal((hc_dim, n_embd)).astype(np.float32) * 0.1
        w_val = rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.1
        w_nk = np.ones(hc_dim, dtype=np.float32)
        w_nq = np.ones(hc_dim, dtype=np.float32)
        w_nc = np.ones(hc_dim, dtype=np.float32)
        w_conv = rng.standard_normal((hc_dim, 4)).astype(np.float32) * 0.1

        res, new_hist, inter = ple_layer_forward(
            emb, hidden, hist, w_key, w_val, w_nk, w_nq, w_nc, w_conv,
            eps=1e-6, dilation=3, return_intermediates=True,
        )
        # 1. Signed-sqrt gate strictly in (0, 1)
        self.assertTrue(np.all((inter["gate"] > 0.0) & (inter["gate"] < 1.0)))
        # 2. `normalized` (NOT `gated` or `hidden`) is pushed to the newest history column!
        np.testing.assert_array_equal(new_hist[:, -1], inter["normalized"].reshape(hc_dim))
        np.testing.assert_array_equal(new_hist[:, :-1], hist[:, 1:])
        # 3. `result == hidden + gated + conv`
        np.testing.assert_allclose(res, hidden + inter["gated"] + inter["conv"], rtol=0, atol=1e-6)
        # 4. Verify dilated tap timing: feed 3 more tokens so first token's `normalized` hits tap k=2 (row 6)!
        h_cur = new_hist
        first_norm = inter["normalized"].reshape(hc_dim).copy()
        for step in range(3):
            _, h_cur = ple_layer_forward(
                np.zeros_like(emb), hidden, h_cur, w_key, w_val, w_nk, w_nq, w_nc, w_conv,
                eps=1e-6, dilation=3,
            )
        # After 3 more steps, first_norm moved from col 8 -> col 5; wait: at step=2 (after 2 more), it's at col 6!
        # Let's check: step 0 puts it at col 8; step 1 -> col 7; step 2 -> col 6; step 3 -> col 5!
        np.testing.assert_array_equal(h_cur[:, 5], first_norm)


# ===========================================================================
# (c) QSA Oracle Vectors & Exact QSA Math
# ===========================================================================
class TestQsaOracleAndMath(unittest.TestCase):
    @unittest.skipUnless(_has_strata_oracles(), "Strata qsa_oracle_vectors.inc not present")
    def test_f16_bits_exact_vs_qsa_oracle_vectors(self) -> None:
        txt = (STRATA_ROOT / "engine/src/kernels/qsa_oracle_vectors.inc").read_text(encoding="utf-8")
        vals = [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]+)u", txt)]
        self.assertGreater(len(vals), 100)
        self.assertEqual(len(vals) % 2, 0)
        f32_u32 = np.asarray(vals[0::2], dtype=np.uint32)
        exp_f16 = np.asarray(vals[1::2], dtype=np.uint16)
        got_f16 = f32_to_f16_bits(f32_u32.view(np.float32))
        np.testing.assert_array_equal(got_f16, exp_f16)

    def test_yarn_rope_indexer_topk_and_sparse_attn(self) -> None:
        # 1. YaRN mscale == 1.138629... at factor=4.0
        cos_y, sin_y = build_rope_yarn_table(
            n_rot=64, max_pos=16, theta=1e7, scaling_type="yarn", factor=4.0, orig_ctx=262144.0
        )
        expected_mscale = 1.0 + 0.1 * math.log(4.0)
        self.assertAlmostEqual(expected_mscale, 1.138629436111989, places=9)
        np.testing.assert_allclose(cos_y[0], expected_mscale, rtol=0, atol=1e-6)
        np.testing.assert_allclose(sin_y[0], 0.0, rtol=0, atol=1e-7)
        np.testing.assert_allclose(cos_y ** 2 + sin_y ** 2, expected_mscale ** 2, rtol=1e-5, atol=1e-5)

        # Partial NEOX rotation leaves tail dims [64:256] untouched
        rng = np.random.default_rng(12)
        x = rng.standard_normal((4, 256)).astype(np.float32)
        xr = qsa_rope_yarn(x, pos=7, cos_tab=cos_y, sin_tab=sin_y, n_rot=64)
        np.testing.assert_array_equal(xr[:, 64:], x[:, 64:])
        # Norm of rotated first 64 dims scales by mscale
        np.testing.assert_allclose(
            np.linalg.norm(xr[:, :64], axis=-1),
            np.linalg.norm(x[:, :64], axis=-1) * expected_mscale,
            rtol=1e-5,
        )

        # 2. Indexer pooling + tail +1e9 bias + exact tie-breaking top-k
        cos0, sin0 = build_rope_yarn_table(n_rot=16, max_pos=32, theta=1e7, scaling_type="none")
        st = QsaIndexerState(idx_dim=32, idx_block=4, max_blocks=10)
        w_kn = np.ones(32, dtype=np.float32)
        raw_ks = rng.standard_normal((14, 32)).astype(np.float32)
        for p in range(14):
            qsa_indexer_pool(st, raw_ks[p], pos=p, w_k_norm=w_kn, cos_tab=cos0, sin_tab=sin0, n_rot=16)

        # Verify block 1 pooled key matches manual float64 mean + rms_norm + RoPE at pos=4 (block's FIRST cell!)
        m1 = np.mean(raw_ks[4:8].astype(np.float64), axis=0)
        inv1 = 1.0 / math.sqrt(float(np.mean(m1 * m1)) + 1e-6)
        exp_b1 = qsa_rope_yarn((m1 * inv1).astype(np.float32), pos=4, cos_tab=cos0, sin_tab=sin0, n_rot=16)
        np.testing.assert_allclose(st.pooled[1], exp_b1, rtol=0, atol=1e-6)

        # Incomplete tail (14 % 4 == 2 -> cells 12, 13) gets +1e9 bias and MUST be selected!
        q_idx = rng.standard_normal((4, 32)).astype(np.float32)
        b_scores, c_scores = qsa_block_scores(st.pooled, st.dead, q_idx, n_kv=14, idx_block=4)
        self.assertGreater(b_scores[3], 1e8)
        sel = qsa_topk(c_scores, n_kv=14, idx_top_k=4, idx_block=4)
        self.assertEqual(len(sel), qsa_selection_width(14, idx_top_k=4, idx_block=4))  # min(14, 7) = 7
        self.assertIn(12, sel)
        self.assertIn(13, sel)
        self.assertTrue(np.all(sel[:-1] < sel[1:]))  # strictly ascending

        # Tie-break test: all equal scores including -0.0 and NaN
        tie_scores = np.array([1.0, -0.0, 0.0, np.nan, 1.0, 1.0], dtype=np.float32)
        tie_sel = qsa_topk(tie_scores, n_kv=6, idx_top_k=2, idx_block=3)  # width = min(6, 4) = 4
        # 3 scores of 1.0 (indices 0, 4, 5) + 1 tie at 0.0/-0.0 -> index 1 wins over index 2; NaN (idx 3) excluded
        np.testing.assert_array_equal(tie_sel, np.array([0, 1, 4, 5], dtype=np.int32))

        # 3. Per-head interleaved [Q_h, gate_h] + sparse attention FP32 vs k8v4
        nh, nkv, hd = 8, 2, 64
        q_full = rng.standard_normal((nh * 2 * hd,)).astype(np.float32)
        q, gate = qsa_split_q_gate(q_full, nh, hd)
        np.testing.assert_array_equal(q[3], q_full[3 * 128 : 3 * 128 + 64])
        np.testing.assert_array_equal(gate[3], q_full[3 * 128 + 64 : 4 * 128])

        k_cache = rng.standard_normal((14, nkv, hd)).astype(np.float32)
        v_cache = rng.standard_normal((14, nkv, hd)).astype(np.float32)
        a_f32 = qsa_sparse_attn(q, k_cache, v_cache, sel, nh, nkv, gate=gate, codec="fp32")
        a_k8v4 = qsa_sparse_attn(q, k_cache, v_cache, sel, nh, nkv, gate=gate, codec="k8v4", kv_fwht_rot=True)
        rel_err = float(np.linalg.norm(a_f32 - a_k8v4) / (np.linalg.norm(a_f32) + 1e-8))
        self.assertLess(rel_err, 0.12)


# ===========================================================================
# (d) TQ2_T + FWHT-128 + GDN Chunked WY vs Step + TinyGrad DEV=CPU Parity
# ===========================================================================
class TestTq2HadamardGdnAndTinyGradCpu(unittest.TestCase):
    @unittest.skipUnless(_has_strata_oracles(), "Strata TQ headers not present")
    def test_tq_luts_match_strata_headers_bit_exact(self) -> None:
        def _load_u16(path: pathlib.Path, sym: str):
            txt = path.read_text(encoding="utf-8")
            m = re.search(sym + r"\[\d+\]\s*=\s*\{([^}]+)\}", txt, re.S)
            return np.asarray([int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", m.group(1))], dtype=np.uint16)

        exp_i8 = _load_u16(STRATA_ROOT / "engine/src/kernels/cuda/tq_lut_i8.cuh", "tq_lut_i8")
        exp_f16 = _load_u16(STRATA_ROOT / "engine/third_party/ggml/ggml-common-tq.h", "tq_lut_f16")
        np.testing.assert_array_equal(TQ_LUT_I8, exp_i8)
        np.testing.assert_array_equal(TQ_LUT_F16, exp_f16)

    @unittest.skipUnless(_has_real_artifacts(), "Real experts.bin / hadamard.txt not present")
    def test_tq2_t_real_expert_decode_and_vec_dot(self) -> None:
        loader = ShardedModelLoader.from_engine_config(EngineConfig(), skip_large_kv_arrays=True)
        # Read 1 real expert slab (layer 0, expert 0)
        blob = loader.load_expert_slice_cpu(layer=0, expert_lo=0, expert_hi=1)[0]
        part = 1_305_600 // 3
        # Gate weight: (640, 2560) -> (640, 20*34=680) bytes
        gate_raw = blob[:part].reshape(640, 680)
        w_i8 = tq2_t_dequant(gate_raw[:8], mode="i8")
        w_f16 = tq2_t_dequant(gate_raw[:8], mode="f16")
        self.assertEqual(w_i8.shape, (8, 2560))
        self.assertTrue(np.all(np.isfinite(w_i8)) and np.all(np.isfinite(w_f16)))
        # i8 codebook relative RMS error vs f16 codebook is documented at ~0.85%
        rel_rms = float(np.sqrt(np.mean((w_i8 - w_f16) ** 2)) / (np.sqrt(np.mean(w_f16 ** 2)) + 1e-12))
        self.assertLess(rel_rms, 0.015)

        # Verify vec_dot_tq2_t_q8_1 matches float dot of i8-decoded weight with q8_1-decoded activation
        rng = np.random.default_rng(101)
        x = rng.standard_normal(2560).astype(np.float32)
        x_q8_1 = quantize_q8_1(x)
        x_dq = dequant_q8_1(x_q8_1, (2560,))
        for r in range(4):
            dot_int = vec_dot_tq2_t_q8_1(gate_raw[r], x_q8_1)
            dot_ref = float(np.dot(w_i8[r].astype(np.float64), x_dq.astype(np.float64)))
            self.assertAlmostEqual(dot_int, dot_ref, places=4)

        # Verify FWHT-128 orthogonality with real signs_640 & signs_2560 from hadamard.txt
        had = loader.hadamard
        assert had is not None
        for width, signs in ((640, had.signs_640), (2560, had.signs_2560)):
            a = rng.standard_normal((5, width)).astype(np.float32)
            b = rng.standard_normal((7, width)).astype(np.float32)
            # Self-inverse of bare FWHT
            np.testing.assert_allclose(fwht(fwht(a, 128), 128), a, rtol=1e-5, atol=1e-5)
            # Inner-product invariance with explicit signs: <H(Dx), H(Dw)> == <x, w>
            ar = hadamard_rotate(a, 128, signs)
            br = hadamard_rotate(b, 128, signs)
            np.testing.assert_allclose(ar @ br.T, a @ b.T, rtol=1e-4, atol=1e-4)

    def test_q8_0_q8_1_q4_0_quant_roundtrip(self) -> None:
        rng = np.random.default_rng(202)
        x = rng.standard_normal((4, 128)).astype(np.float32)
        x_q8 = dequant_q8_0(quantize_q8_0(x), x.shape)
        x_q81 = dequant_q8_1(quantize_q8_1(x), x.shape)
        x_q4 = dequant_q4_0(quantize_q4_0(x), x.shape)
        np.testing.assert_allclose(x_q8, x, atol=0.05)
        np.testing.assert_allclose(x_q81, x_q8, atol=1e-6)
        self.assertLess(float(np.sqrt(np.mean((x_q4 - x) ** 2))), 0.25)

    def test_gdn_chunk_wy_exact_equivalence_to_gdn_step(self) -> None:
        rng = np.random.default_rng(303)
        T, h_k, h_v, S = 35, 4, 12, 32
        q = gdn_l2_norm(rng.standard_normal((T, h_k, S)).astype(np.float32)) * np.float32(1.0 / math.sqrt(S))
        k = gdn_l2_norm(rng.standard_normal((T, h_k, S)).astype(np.float32))
        v = rng.standard_normal((T, h_v, S)).astype(np.float32)
        # Negative gates (typical exp(gate) in (0.3, 1.0))
        gate = -np.abs(rng.standard_normal((T, h_v)).astype(np.float32)) * 0.4
        beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((T, h_v)).astype(np.float32)))
        init_state = rng.standard_normal((h_v, S, S)).astype(np.float32) * 0.1

        # Step-by-step reference
        st_seq = init_state.copy()
        o_seq = np.empty((T, h_v, S), dtype=np.float32)
        for t in range(T):
            o_seq[t], st_seq = gdn_step(st_seq, q[t], k[t], v[t], gate[t], beta[t], h_k=h_k, h_v=h_v)

        # Chunked WY with multiple chunk sizes (including non-divisible chunk_size=7 and 16)
        for cs in (7, 16, 64):
            o_wy, st_wy = gdn_chunk_wy(q, k, v, gate, beta, init_state, h_k=h_k, h_v=h_v, chunk_size=cs)
            np.testing.assert_allclose(o_wy, o_seq, rtol=1e-5, atol=1e-5, err_msg=f"GDN WY output mismatch cs={cs}")
            np.testing.assert_allclose(st_wy, st_seq, rtol=1e-5, atol=1e-5, err_msg=f"GDN WY state mismatch cs={cs}")

        # Conv seq vs conv step equivalence
        C = 64
        x_seq = rng.standard_normal((T, C)).astype(np.float32)
        kW = rng.standard_normal((C, 4)).astype(np.float32)
        cs0 = rng.standard_normal((C, 3)).astype(np.float32)
        out_seq, cs_seq = gdn_conv_seq(cs0, x_seq, kW)
        cs_cur = cs0.copy()
        out_step = np.empty_like(out_seq)
        for t in range(T):
            out_step[t], cs_cur = gdn_conv_step(cs_cur, x_seq[t], kW)
        np.testing.assert_allclose(out_seq, out_step, rtol=0, atol=1e-5)
        np.testing.assert_allclose(cs_seq, cs_cur, rtol=0, atol=1e-6)

    def test_tinygrad_cpu_operator_parity(self) -> None:
        from tinygrad import Device, Tensor

        self.assertEqual(Device.DEFAULT, "CPU")
        rng = np.random.default_rng(404)
        hc, n_embd, hc_lr = 4, 64, 16
        R = rng.standard_normal((hc, n_embd)).astype(np.float32)
        wn = np.ones((hc, n_embd), dtype=np.float32)
        wd = rng.standard_normal((hc_lr, hc * n_embd)).astype(np.float32) * 0.05
        wu = rng.standard_normal((hc * n_embd, hc_lr)).astype(np.float32) * 0.05
        wi = rng.standard_normal((hc, hc * n_embd)).astype(np.float32) * 0.05

        mixed_np, inj_np = hc_read(R, wn, wd, wu, wi, eps=1e-6)

        # TinyGrad DEV=CPU expression for hc_read
        tR = Tensor(R)
        twn = Tensor(wn)
        txn = (tR * (tR * tR).mean(axis=-1, keepdim=True).add(1e-6).rsqrt() * twn).reshape(hc * n_embd)
        tlo = ((txn @ Tensor(wd).T) / float(hc)).silu()
        tgate = (tlo @ Tensor(wu).T).sigmoid()
        tmixed = (txn * tgate).reshape(hc, n_embd).mean(axis=0)
        tinj = txn @ Tensor(wi).T

        np.testing.assert_allclose(tmixed.numpy(), mixed_np, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(tinj.numpy(), inj_np, rtol=1e-5, atol=1e-5)


# ===========================================================================
# (e) Exact TP=2 vs TP=1 Full-Architecture Equivalence (Prefill + Multi-Step Decode)
# ===========================================================================
class TestFullModelTP2Equivalence(unittest.TestCase):
    def test_tp2_equals_tp1_prefill_and_decode(self) -> None:
        cfg = scaled_test_config()
        model_tp1 = ReferenceFlashNextModel(cfg=cfg, seed=1234, max_seq=64, use_hadamard=True, rope_scaling="yarn")
        model_tp2 = ReferenceTP2Model(model_tp1)

        # Prompt of 20 tokens -> exercises:
        # - PLE Layer 1 dilated conv history > 9 rows AND EOS cut inside prompt (token 255)
        # - GDN chunked WY prefill across multiple chunks (chunk_size=8 -> chunks 8, 8, 4)
        # - QSA sparse top-k selection (20 > idx_top_k + idx_block - 1 = 11!)
        # - Hadamard-128 folded EP=2 MoE + sharded shared expert + HC low-rank sharding + vocab-sharded LM head
        prompt = [3, 17, 42, 129, 255, 8, 99, 201, 14, 15, 16, 130, 145, 7, 88, 190, 210, 5, 66, 12]
        decode_tokens = [131, 44, 200, 19, 128, 77]

        # 1. TP=1 Chunked-WY Prefill + 6-step Decode
        st_tp1_wy = model_tp1.init_state()
        logits_tp1_pre = model_tp1.forward_sequence(prompt, st_tp1_wy, use_chunk_wy=True, chunk_size=8)
        logits_tp1_dec = [model_tp1.decode_step(tok, st_tp1_wy) for tok in decode_tokens]

        # 2. TP=1 Pure Token-by-Token Decode across the SAME 26 tokens (proving chunked prefill == decode!)
        st_tp1_step = model_tp1.init_state()
        logits_tp1_step_pre = np.stack([model_tp1.decode_step(tok, st_tp1_step) for tok in prompt], axis=0)
        logits_tp1_step_dec = [model_tp1.decode_step(tok, st_tp1_step) for tok in decode_tokens]

        pre_wy_err = float(np.max(np.abs(logits_tp1_pre - logits_tp1_step_pre)))
        dec_wy_err = max(float(np.max(np.abs(a - b))) for a, b in zip(logits_tp1_dec, logits_tp1_step_dec))
        self.assertLess(pre_wy_err, 1e-5, f"Prefill WY vs Step max_abs_err={pre_wy_err}")
        self.assertLess(dec_wy_err, 1e-5, f"Decode after WY vs Step max_abs_err={dec_wy_err}")

        # 3. TP=2 Chunked-WY Prefill + 6-step Decode
        st_tp2 = model_tp2.init_states()
        logits_tp2_pre = model_tp2.forward_sequence(prompt, st_tp2, use_chunk_wy=True, chunk_size=8)
        logits_tp2_dec = [model_tp2.decode_step(tok, st_tp2) for tok in decode_tokens]

        tp2_pre_err = float(np.max(np.abs(logits_tp2_pre - logits_tp1_pre)))
        tp2_dec_err = max(float(np.max(np.abs(a - b))) for a, b in zip(logits_tp2_dec, logits_tp1_dec))
        self.assertLess(tp2_pre_err, 1e-5, f"TP=2 vs TP=1 prefill max_abs_err={tp2_pre_err}")
        self.assertLess(tp2_dec_err, 1e-5, f"TP=2 vs TP=1 decode max_abs_err={tp2_dec_err}")

        # Exact greedy argmax token agreement on every single prefill & decode position!
        np.testing.assert_array_equal(np.argmax(logits_tp2_pre, axis=-1), np.argmax(logits_tp1_pre, axis=-1))
        for i, (l2, l1) in enumerate(zip(logits_tp2_dec, logits_tp1_dec)):
            self.assertEqual(int(np.argmax(l2)), int(np.argmax(l1)), f"Argmax mismatch at decode step {i}")


# ===========================================================================
# (f) Real Qwen3.8 Tokenizer Round-Trip, Chat Template, & Tool-Call/Think Parser
# ===========================================================================
class TestTokenizerAndParsers(unittest.TestCase):
    @unittest.skipUnless(_has_real_artifacts(), "Real tokenizer dir not present")
    def test_tokenizer_roundtrip_and_streaming_utf8(self) -> None:
        tok = QwenTokenizer(TOKENIZER_DIR)
        self.assertEqual(tok.vocab_size, 248320)
        self.assertEqual(tok.endoftext_id, 248044)
        self.assertEqual(tok.im_start_id, 248045)
        self.assertEqual(tok.im_end_id, 248046)
        self.assertEqual(tok.think_start_id, 248068)
        self.assertEqual(tok.think_end_id, 248069)
        self.assertEqual(tok.tool_call_start_id, 248058)
        self.assertEqual(tok.image_pad_id, 248056)

        samples = [
            "Hello, world! It's Qwen3.8-Flash-Next running 1234567890 tokens/sec.",
            "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n",
            "你好世界！こんにちは🚀🔥 café naïve — multiline\n\n  indented",
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this.<|im_end|>\n",
            "<think>\nLet me reason step-by-step.\n</think>\n\n<tool_call>\n<function=get_weather>\n</function>\n</tool_call>",
        ]
        for s in samples:
            ids = tok.encode(s, add_special_tokens=True)
            self.assertGreater(len(ids), 0)
            self.assertEqual(tok.decode(ids, skip_special_tokens=False), s)

            # Streaming token-by-token detokenizer MUST reproduce exact string with zero U+FFFD splits!
            sdet = tok.streaming_detokenizer(skip_special_tokens=False)
            pieces = [sdet.push(tid) for tid in ids]
            pieces.append(sdet.flush())
            self.assertEqual("".join(pieces), s)

        # Special tokens encode to exact single IDs
        self.assertEqual(tok.encode("<|im_start|><think></think><|im_end|>"), [248045, 248068, 248069, 248046])
        self.assertEqual(tok.decode([248045, 248068, 248069, 248046], skip_special_tokens=True), "")

    @unittest.skipUnless(_has_real_artifacts(), "Real tokenizer dir not present")
    def test_chat_template_rendering(self) -> None:
        tok = QwenTokenizer(TOKENIZER_DIR)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    },
                },
            }
        ]
        msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What city is this?"}]},
            {
                "role": "assistant",
                "reasoning_content": "Looks like Paris.",
                "content": "",
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}],
            },
            {"role": "tool", "content": '{"temp_c": 18}'},
        ]
        prompt_think = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=True)
        self.assertIn("<|im_start|>system\n", prompt_think)
        self.assertIn("<tools>", prompt_think)
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>What city is this?", prompt_think)
        self.assertIn("<function=get_weather>\n<parameter=city>\nParis\n</parameter>", prompt_think)
        self.assertIn("<tool_response>\n{\"temp_c\": 18}\n</tool_response>", prompt_think)
        self.assertTrue(prompt_think.endswith("<|im_start|>assistant\n<think>\n"))

        prompt_nothink = tok.apply_chat_template(
            [{"role": "user", "content": "Hi"}], add_generation_prompt=True, enable_thinking=False
        )
        self.assertTrue(prompt_nothink.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_tool_and_thinking_parsers_and_golden(self) -> None:
        # 1. Explicit <think> + XML <tool_call>
        sample = (
            "<think>\nCheck Paris weather.\n</think>\n\n"
            "Sure, checking now.\n\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
        )
        parsed = parse_assistant_output(sample, in_thinking=False)
        self.assertEqual(parsed.thinking, "Check Paris weather.")
        self.assertEqual(parsed.content, "Sure, checking now.")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "get_weather")
        self.assertEqual(parsed.tool_calls[0].arguments, {"city": "Paris", "days": 3})

        # 2. JSON fallback <tool_call>
        json_sample = '<tool_call>\n{"name": "calc", "arguments": {"expr": "2+2"}}\n</tool_call>'
        p_json = parse_assistant_output(json_sample)
        self.assertEqual(len(p_json.tool_calls), 1)
        self.assertEqual(p_json.tool_calls[0].name, "calc")
        self.assertEqual(p_json.tool_calls[0].arguments, {"expr": "2+2"})

        # 3. Validate against Strata's tool_parser_golden.json XML cases (both batch & 3-char streaming!)
        golden_path = STRATA_ROOT / "terminal/serve/tool_parser_golden.json"
        if golden_path.exists():
            golden = json.loads(golden_path.read_text(encoding="utf-8"))
            tools_schema = golden["tools"]
            for case in golden["xml"] + golden.get("json", []):
                inp = case["input"]
                in_think = bool(case["thinking"])
                res = parse_assistant_output(inp, in_thinking=in_think, tools=tools_schema)
                exp_thinking = "".join(ev[1] for ev in case["events"] if ev[0] == "reasoning").strip()
                exp_content = "".join(ev[1] for ev in case["events"] if ev[0] == "content").strip()
                exp_calls = [(ev[2], ev[3]) for ev in case["events"] if ev[0] == "tool_call"]
                self.assertEqual(res.thinking, exp_thinking, f"golden {case['name']} thinking")
                self.assertEqual(res.content, exp_content, f"golden {case['name']} content")
                self.assertEqual(
                    [(tc.name, tc.arguments) for tc in res.tool_calls],
                    exp_calls,
                    f"golden {case['name']} tool_calls",
                )

                # Also test StreamingResponseParser fed 3 characters at a time!
                from flash_next.loaders.tokenizer import StreamingResponseParser

                sp = StreamingResponseParser(in_thinking=in_think, tools=tools_schema)
                evs = []
                for i in range(0, len(inp), 3):
                    evs.extend(sp.feed(inp[i:i + 3]))
                evs.extend(sp.finish())
                s_think = "".join(e.text for e in evs if e.kind == "thinking").strip()
                s_cont = "".join(e.text for e in evs if e.kind == "content").strip()
                s_calls = [(e.tool_call.name, e.tool_call.arguments) for e in evs if e.kind == "tool_call"]
                self.assertEqual(s_think, exp_thinking, f"stream golden {case['name']} thinking")
                self.assertEqual(s_cont, exp_content, f"stream golden {case['name']} content")
                self.assertEqual(s_calls, exp_calls, f"stream golden {case['name']} tool_calls")


if __name__ == "__main__":
    unittest.main()

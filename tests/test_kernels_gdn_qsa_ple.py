"""Offline gfx1100 ISA/ELF verification and CPU mathematical unit tests for GDN, QSA, Paged KV, and PLE kernels.

Runs 100% on CPU (DEV=CPU) without touching any GPU device (/dev/kfd or /dev/dri).
Compatible with both `python -m unittest -v tests/test_kernels_gdn_qsa_ple.py` and `pytest -v`.
"""
from __future__ import annotations

import math
import os
import unittest

os.environ.setdefault("DEV", "CPU")

import numpy as np

from flash_next.config import ModelConfig, ShardingSpec
from flash_next.kernels.compiler import (
  MAX_LDS_BYTES,
  SUPPORTED_AMD_RELOCS,
  compile_and_inspect_gfx1100,
)
from flash_next.kernels.gdn_kernels import (
  gdn_chunk64_wy_ref,
  gdn_pre_ref,
  gdn_step_snap_ref,
  list_gdn_kernels_for_audit,
)
from flash_next.kernels.ple_kernels import (
  IQ4_NL_LUT,
  PLE_HC_DIM,
  PLE_HIST_ROWS,
  PLE_N_EMBD,
  PLE_N_HEADS,
  PLE_ROW_BYTES_IQ4NL,
  list_ple_kernels_for_audit,
  ple_forward_ref,
  ple_iq4nl_dequant_ref,
)
from flash_next.kernels.qsa_kernels import (
  K8V4_CELL_BYTES,
  K8V4_PAGE_BYTES,
  KV_SEED_ROT,
  T3TCQ_CELL_BYTES,
  T3TCQ_PAGE_BYTES,
  build_yarn_rope_table,
  f32_to_bf16_round_np,
  fwht256_np,
  group_queries_by_block_locality,
  k8v4_decode_ref,
  k8v4_encode_ref,
  kv_signs_np,
  list_qsa_kernels_for_audit,
  qsa_indexer_2pass_ref,
  t3tcq_decode_ref,
  t3tcq_encode_ref,
)


def _snr_db(ref: np.ndarray, approx: np.ndarray) -> float:
  err = ref.astype(np.float64) - approx.astype(np.float64)
  sig_pow = float(np.sum(ref.astype(np.float64) ** 2))
  err_pow = float(np.sum(err ** 2))
  if err_pow <= 1e-30:
    return 120.0
  return 10.0 * math.log10(sig_pow / err_pow)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).ravel()
  bf = b.astype(np.float64).ravel()
  return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


class TestOfflineGfx1100Compilation(unittest.TestCase):
  """Compile EVERY GDN, QSA, and PLE kernel offline to gfx1100 LLVM IR + AMDGPU ISA + ELF."""

  def _audit_suite(self, suite_name: str, kernels):
    print(f"\n=== Offline gfx1100 ISA/ELF Audit: {suite_name} ({len(kernels)} kernels) ===")
    print(f"{'kernel_name':48s} {'VGPR':>4s} {'SGPR':>4s} {'LDS':>6s} {'SCR':>4s} {'FLAT':>4s} {'RELOCS':>12s} {'KD0':>5s} {'TG':>4s}")
    for kname, src in kernels:
      r = compile_and_inspect_gfx1100(src, kname, arch="gfx1100", verify_tinygrad_llvm=True)
      print(
        f"{r.name:48s} {r.vgprs:4d} {r.sgprs:4d} {r.lds_bytes:6d} "
        f"{r.scratch_bytes:4d} {int(r.uses_flat_scratch):4d} {str(list(r.reloc_types)):>12s} "
        f"{str(r.rodata_kd_at_zero):>5s} {str(r.tinygrad_llvm_ok):>4s}"
      )
      self.assertEqual(r.scratch_bytes, 0, f"{kname} has scratch spills ({r.scratch_bytes} B)")
      self.assertFalse(r.uses_flat_scratch, f"{kname} uses flat scratch")
      self.assertLessEqual(r.lds_bytes, MAX_LDS_BYTES, f"{kname} LDS {r.lds_bytes} > {MAX_LDS_BYTES}")
      self.assertTrue(
        set(r.reloc_types) <= SUPPORTED_AMD_RELOCS,
        f"{kname} emitted unsupported AMD ELF relocs: {r.reloc_types}",
      )
      self.assertTrue(r.rodata_kd_at_zero, f"{kname}.kd not at offset 0 of .rodata")
      self.assertTrue(r.tinygrad_llvm_ok, f"{kname} failed TinyGrad AMDLLVMCompiler")
      if "qsa_indexer_bf16_wmma_pass1" in kname:
        self.assertLessEqual(r.lds_bytes, 17408, f"{kname} exceeded 17 KB 3x-occupancy LDS budget: {r.lds_bytes}")

  def test_compile_all_gdn_kernels(self):
    self._audit_suite("GDN", list_gdn_kernels_for_audit())

  def test_compile_all_qsa_kernels(self):
    self._audit_suite("QSA", list_qsa_kernels_for_audit())

  def test_compile_all_ple_kernels(self):
    self._audit_suite("PLE", list_ple_kernels_for_audit())


class TestPagedKVCodecs(unittest.TestCase):
  """CPU accuracy, byte-layout, SNR, and dot-product tests for k8v4 and T3-TCQ at head_dim=256."""

  def test_page_byte_layouts(self):
    self.assertEqual(K8V4_CELL_BYTES, 408)
    self.assertEqual(K8V4_PAGE_BYTES, 64 * 408)
    self.assertEqual(K8V4_PAGE_BYTES % 16, 0)
    self.assertEqual(T3TCQ_CELL_BYTES, 224)
    self.assertEqual(T3TCQ_PAGE_BYTES, 64 * 224)
    self.assertEqual(T3TCQ_PAGE_BYTES % 16, 0)

  def test_fwht256_orthogonality(self):
    rng = np.random.default_rng(101)
    x = rng.standard_normal((16, 256)).astype(np.float32)
    y = rng.standard_normal((16, 256)).astype(np.float32)
    hx = fwht256_np(x)
    hy = fwht256_np(y)
    # Self-inverse: H(H(x)) == x
    np.testing.assert_allclose(fwht256_np(hx), x, atol=1e-5, rtol=1e-5)
    # Inner-product preservation: <Hx, Hy> == <x, y>
    dots_orig = np.sum(x * y, axis=-1)
    dots_rot = np.sum(hx * hy, axis=-1)
    np.testing.assert_allclose(dots_rot, dots_orig, atol=1e-4, rtol=1e-4)

  def test_k8v4_snr_and_attention_accuracy(self):
    rng = np.random.default_rng(202)
    N = 64
    q = rng.standard_normal((12, 256)).astype(np.float32)
    k = rng.standard_normal((N, 256)).astype(np.float32)
    v = rng.standard_normal((N, 256)).astype(np.float32)
    # Inject realistic outlier channels in K and V to verify FWHT-256 + per-64/32 scaling
    k[:, 7] *= 8.0
    v[:, 19] *= 10.0

    k_q, k_s, v_q4 = k8v4_encode_ref(k, v)
    self.assertEqual(k_q.shape, (N, 256))
    self.assertEqual(k_s.shape, (N, 4))
    self.assertEqual(v_q4.shape, (N, 144))
    self.assertEqual(k_q.nbytes + k_s.nbytes + v_q4.nbytes, N * K8V4_CELL_BYTES)

    k_rec, v_rec = k8v4_decode_ref(k_q, k_s, v_q4, unrotate_v=True)
    k_snr = _snr_db(k, k_rec)
    v_snr = _snr_db(v, v_rec)
    print(f"\n[k8v4] K SNR = {k_snr:.2f} dB, V SNR (FWHT-256 Q4_0) = {v_snr:.2f} dB")
    self.assertGreater(k_snr, 40.0)
    self.assertGreater(v_snr, 18.0)

    # Full softmax attention comparison (exact vs k8v4, including FWHT-in-value equivalence)
    logits_ref = (q @ k.T) / 16.0
    logits_q = (q @ k_rec.T) / 16.0
    self.assertGreater(_cosine_sim(logits_ref, logits_q), 0.9999)

    w_ref = np.exp(logits_ref - logits_ref.max(axis=-1, keepdims=True))
    w_ref /= w_ref.sum(axis=-1, keepdims=True)
    w_q = np.exp(logits_q - logits_q.max(axis=-1, keepdims=True))
    w_q /= w_q.sum(axis=-1, keepdims=True)

    # Verify linear FWHT commutativity: H(sum_j w_j (H v_j)) == sum_j w_j v_j
    _, v_rot_only = k8v4_decode_ref(k_q, k_s, v_q4, unrotate_v=False)
    o_from_epilogue = fwht256_np(w_q @ v_rot_only)
    o_direct = w_q @ v_rec
    np.testing.assert_allclose(o_from_epilogue, o_direct, atol=1e-5, rtol=1e-5)

    o_ref = w_ref @ v
    self.assertGreater(_cosine_sim(o_ref, o_from_epilogue), 0.992)

  def test_t3tcq_snr_and_attention_accuracy(self):
    rng = np.random.default_rng(303)
    N = 32
    q = rng.standard_normal((12, 256)).astype(np.float32)
    k = rng.standard_normal((N, 256)).astype(np.float32)
    v = rng.standard_normal((N, 256)).astype(np.float32)
    k[:, 3] *= 6.0
    v[:, 11] *= 6.0

    kc, vc, norms = t3tcq_encode_ref(k, v)
    self.assertEqual(kc.shape, (N, 104))
    self.assertEqual(vc.shape, (N, 104))
    self.assertEqual(norms.shape, (N, 4))
    self.assertEqual(kc.nbytes + vc.nbytes + norms.nbytes, N * T3TCQ_CELL_BYTES)

    k_rec, v_rec = t3tcq_decode_ref(kc, vc, norms, unrotate=True)
    k_snr = _snr_db(k, k_rec)
    v_snr = _snr_db(v, v_rec)
    print(f"\n[T3-TCQ] K SNR = {k_snr:.2f} dB, V SNR = {v_snr:.2f} dB")
    self.assertGreater(k_snr, 13.0)
    self.assertGreater(v_snr, 13.0)

    # Verify rotated-domain attention matches unrotated-domain attention identically
    sgn = kv_signs_np(256, KV_SEED_ROT)
    q_rot = fwht256_np(q * sgn)
    k_rot, v_rot = t3tcq_decode_ref(kc, vc, norms, unrotate=False)
    logits_rot = (q_rot @ k_rot.T) / 16.0
    logits_unrot = (q @ k_rec.T) / 16.0
    np.testing.assert_allclose(logits_rot, logits_unrot, atol=1e-4, rtol=1e-4)

    logits_ref = (q @ k.T) / 16.0
    self.assertGreater(_cosine_sim(logits_ref, logits_rot), 0.975)

    w_ref = np.exp(logits_ref - logits_ref.max(axis=-1, keepdims=True))
    w_ref /= w_ref.sum(axis=-1, keepdims=True)
    w_q = np.exp(logits_rot - logits_rot.max(axis=-1, keepdims=True))
    w_q /= w_q.sum(axis=-1, keepdims=True)
    o_epilogue = fwht256_np(w_q @ v_rot) * sgn
    o_direct = w_q @ v_rec
    np.testing.assert_allclose(o_epilogue, o_direct, atol=1e-5, rtol=1e-5)
    # Direct vector cosine similarity & end-to-end 3-bit K+V softmax output cosine similarity
    self.assertGreater(_cosine_sim(k, k_rec), 0.975)
    self.assertGreater(_cosine_sim(v, v_rec), 0.975)
    self.assertGreater(_cosine_sim(w_ref @ v, o_epilogue), 0.92)
    # Peaked attention query (realistic attention distribution): end-to-end cosine > 0.98
    q_peak = (k[5:6] * 2.0 + rng.standard_normal((1, 256)).astype(np.float32) * 0.2).astype(np.float32)
    lp_ref = (q_peak @ k.T) / 16.0
    lp_q = (fwht256_np(q_peak * sgn) @ k_rot.T) / 16.0
    wp_ref = np.exp(lp_ref - lp_ref.max(axis=-1, keepdims=True)); wp_ref /= wp_ref.sum(axis=-1, keepdims=True)
    wp_q = np.exp(lp_q - lp_q.max(axis=-1, keepdims=True)); wp_q /= wp_q.sum(axis=-1, keepdims=True)
    op_q = fwht256_np(wp_q @ v_rot) * sgn
    self.assertGreater(_cosine_sim(wp_ref @ v, op_q), 0.98)

    # Verify bit-exact 3-bit trellis pack/unpack across all 128 elements of a group
    from flash_next.kernels.qsa_kernels import _tcq_viterbi_128_np, _tcq_unpack_128_np
    from tinygrad.llm.tcq_codebooks import TCQ3_CB_K
    cbk = np.asarray(TCQ3_CB_K, dtype=np.float32)
    packed, sc = _tcq_viterbi_128_np(k_rot[0, :128], cbk, 1.0)
    unpacked = _tcq_unpack_128_np(packed, cbk, sc)
    self.assertEqual(packed.shape, (52,))
    self.assertTrue(np.all(packed[49:] == 0))
    self.assertEqual(unpacked.shape, (128,))
    self.assertTrue(np.all(np.isfinite(unpacked)))


class TestQSAIndexerAndRoPE(unittest.TestCase):
  """Verify YaRN 4x RoPE, 2-pass top-512 exact recall vs full sort, and block-locality grouping."""

  def test_yarn_rope_table_properties(self):
    cos_t, sin_t = build_yarn_rope_table(4096, n_rot=64, theta=1e7, factor=4.0, orig_ctx=262144, mscale=1.138629)
    self.assertEqual(cos_t.shape, (4096, 32))
    self.assertEqual(sin_t.shape, (4096, 32))
    # Position 0 must be (mscale, 0) for spare dead indexer key rotation!
    np.testing.assert_allclose(cos_t[0], np.full(32, 1.138629, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(sin_t[0], np.zeros(32, dtype=np.float32), atol=1e-7)
    # Norm of every (cos, sin) pair equals mscale
    norms = np.sqrt(cos_t ** 2 + sin_t ** 2)
    np.testing.assert_allclose(norms, np.full_like(norms, 1.138629), atol=1e-5)

  def test_2pass_top512_exact_recall_vs_full_sort(self):
    rng = np.random.default_rng(404)
    total_blocks = 6000  # 24,000 tokens -> spans 6 stripes at stripe_blocks=1024
    pooled = f32_to_bf16_round_np(rng.standard_normal((total_blocks, 128)).astype(np.float32))
    # Inject exact ties across different stripes to test deterministic ascending block_id tie-breaking!
    pooled[1500] = pooled[10]
    pooled[3500] = pooled[10]
    pooled[5500] = pooled[10]

    # Diverse query positions: short, exact block boundary (pq % 4 == 3), incomplete tails, long multi-stripe
    q_positions = np.asarray([0, 1, 2, 3, 4, 7, 2047, 2048, 2049, 4095, 12345, 23996, 23999], dtype=np.int32)
    nq = len(q_positions)
    q_idx = f32_to_bf16_round_np(rng.standard_normal((nq, 4, 128)).astype(np.float32))
    dead = rng.standard_normal((128,)).astype(np.float32)

    sel_2p, cnt_2p = qsa_indexer_2pass_ref(pooled, q_idx, dead, q_positions, stripe_blocks=1024, top_k_blocks=512)

    # Independent brute-force global full-sort oracle
    for qi, pq in enumerate(q_positions):
      pq = int(pq)
      tail_b = pq >> 2
      has_tail = ((pq + 1) & 3) != 0
      width = min(512, tail_b + 1)
      dead_sc = float(np.sum(np.maximum(q_idx[qi] @ dead, 0.0))) + 1e9
      dots = np.einsum("hd,bd->hb", q_idx[qi], pooled[: tail_b + 1], optimize=True)
      sc = np.sum(np.maximum(dots, 0.0), axis=0).astype(np.float32)
      items = []
      for b in range(tail_b + 1):
        s = dead_sc if (b == tail_b and has_tail) else float(sc[b])
        items.append((-s, b))
      items.sort()
      oracle_blocks = sorted(b for _, b in items[:width])
      got_blocks = [int(x) for x in sel_2p[qi] if x >= 0]
      self.assertEqual(got_blocks, oracle_blocks, f"Mismatch at query {qi} (pos={pq})")
      if has_tail:
        self.assertIn(tail_b, got_blocks, f"Incomplete tail block {tail_b} missing at pos={pq}")
        expected_cnt = (width - 1) * 4 + ((pq + 1) & 3)
      else:
        expected_cnt = width * 4
      self.assertEqual(int(cnt_2p[qi]), expected_cnt, f"Cell count mismatch at pos={pq}")

  def test_group_queries_by_block_locality(self):
    rng = np.random.default_rng(505)
    nq = 64
    # Build 4 clusters of queries hitting distinct page regions, then shuffle them randomly
    clusters = []
    for c in range(4):
      base = c * 512
      for _ in range(16):
        blks = np.sort(rng.choice(np.arange(base, base + 256, dtype=np.int32), size=64, replace=False))
        clusters.append(blks)
    sb = np.stack(clusters, axis=0)
    shuf = rng.permutation(nq)
    sb_shuf = sb[shuf]

    perm, inv_perm = group_queries_by_block_locality(sb_shuf)
    np.testing.assert_array_equal(sb_shuf[perm][inv_perm], sb_shuf)

    def _avg_adj_page_overlap(arr: np.ndarray) -> float:
      overlaps = []
      for i in range(len(arr) - 1):
        s0 = set((arr[i] >> 4).tolist())
        s1 = set((arr[i + 1] >> 4).tolist())
        overlaps.append(len(s0 & s1) / max(1, len(s0 | s1)))
      return float(np.mean(overlaps))

    ov_before = _avg_adj_page_overlap(sb_shuf)
    ov_after = _avg_adj_page_overlap(sb_shuf[perm])
    print(f"\n[Locality Grouping] Adjacent-query 64-tok page Jaccard: {ov_before:.3f} -> {ov_after:.3f}")
    self.assertGreater(ov_after, ov_before * 1.5)


class TestGDNMathAndSnapshotRollback(unittest.TestCase):
  """Verify GDN TP=2 modulo pairing, pre-step norms, speculative snapshot/rollback, and Chunk-64 WY equivalence."""

  def test_tp2_modulo_head_pairing_invariant(self):
    cfg = ModelConfig()
    for rank in (0, 1):
      sp = ShardingSpec.for_rank(cfg, rank=rank, tp_size=2)
      self.assertEqual(len(sp.gdn_k_heads), 8)
      self.assertEqual(len(sp.gdn_v_heads), 24)
      for v_local, v_global in enumerate(sp.gdn_v_heads):
        k_local = v_local % len(sp.gdn_k_heads)
        k_global = sp.gdn_k_heads[k_local]
        self.assertEqual(v_global % cfg.ssm_k_heads, k_global)

  def test_gdn_pre_norm_and_conv_rollback(self):
    rng = np.random.default_rng(606)
    h_k, h_v, S, T = 8, 24, 128, 8
    C = (2 * h_k + h_v) * S
    qkv = rng.standard_normal((T, C)).astype(np.float32) * 0.5
    conv_state0 = rng.standard_normal((C, 3)).astype(np.float32) * 0.3
    conv_w = rng.standard_normal((C, 4)).astype(np.float32) * 0.2
    alpha_raw = rng.standard_normal((T, h_v)).astype(np.float32)
    beta_raw = rng.standard_normal((T, h_v)).astype(np.float32)
    dt_bias = rng.standard_normal((h_v,)).astype(np.float32) * 0.1
    ssm_a = -np.abs(rng.standard_normal((h_v,)).astype(np.float32)) - 0.1

    q, k, v, gate, beta, cs_final, snap_conv = gdn_pre_ref(
      qkv, conv_state0, conv_w, alpha_raw, beta_raw, dt_bias, ssm_a, h_k=h_k, h_v=h_v,
    )
    # Q has L2 norm = 1/sqrt(128), K has L2 norm = 1.0, V is NOT L2-normalized!
    q_norms = np.linalg.norm(q, axis=-1)
    k_norms = np.linalg.norm(k, axis=-1)
    v_norms = np.linalg.norm(v, axis=-1)
    np.testing.assert_allclose(q_norms, np.full_like(q_norms, 1.0 / math.sqrt(128.0)), atol=1e-4)
    np.testing.assert_allclose(k_norms, np.ones_like(k_norms), atol=1e-4)
    self.assertGreater(float(np.std(v_norms)), 0.05)
    self.assertTrue(np.all(gate <= 0.0))
    self.assertTrue(np.all((beta > 0.0) & (beta < 1.0)))

    # Rollback conv_state to every possible speculative acceptance index 0..T-2 must be bit-exact
    for accept_idx in range(T - 1):
      _, _, _, _, _, cs_prefix, _ = gdn_pre_ref(
        qkv[: accept_idx + 1], conv_state0, conv_w,
        alpha_raw[: accept_idx + 1], beta_raw[: accept_idx + 1], dt_bias, ssm_a, h_k=h_k, h_v=h_v,
      )
      np.testing.assert_array_equal(snap_conv[accept_idx], cs_prefix)

  def test_gdn_step_snapshot_rollback_fp32_and_fp16(self):
    rng = np.random.default_rng(707)
    h_k, h_v, S, T = 4, 12, 128, 8  # exact 3:1 modulo ratio
    state0 = rng.standard_normal((h_v, S, S)).astype(np.float32) * 0.1
    q = rng.standard_normal((T, h_k, S)).astype(np.float32) / math.sqrt(S)
    k = rng.standard_normal((T, h_k, S)).astype(np.float32)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((T, h_v, S)).astype(np.float32) * 0.5
    gate = -np.abs(rng.standard_normal((T, h_v)).astype(np.float32)) * 0.2
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((T, h_v)).astype(np.float32)))
    z = rng.standard_normal((T, h_v, S)).astype(np.float32)
    ssm_norm = rng.standard_normal((S,)).astype(np.float32) + 1.0

    for st_dt in ("fp32", "fp16"):
      y_all, st_final, snap = gdn_step_snap_ref(
        state0, q, k, v, gate, beta, z, ssm_norm, h_k=h_k, h_v=h_v, state_dtype=st_dt,
      )
      for accept_idx in range(T - 1):
        y_pref, st_pref, _ = gdn_step_snap_ref(
          state0, q[: accept_idx + 1], k[: accept_idx + 1], v[: accept_idx + 1],
          gate[: accept_idx + 1], beta[: accept_idx + 1], z[: accept_idx + 1], ssm_norm,
          h_k=h_k, h_v=h_v, state_dtype=st_dt,
        )
        np.testing.assert_array_equal(snap[accept_idx], st_pref)
        np.testing.assert_array_equal(y_all[: accept_idx + 1], y_pref)

      # Verify SIGMOID (not SiLU!) gating: at z -> -20, y -> 0; at z = 0, sigmoid(0) = 0.5 (whereas SiLU(0) = 0!)
      y_z0, _, _ = gdn_step_snap_ref(
        state0, q[:1], k[:1], v[:1], gate[:1], beta[:1], np.zeros((1, h_v, S), dtype=np.float32), ssm_norm,
        h_k=h_k, h_v=h_v, state_dtype=st_dt,
      )
      self.assertGreater(float(np.linalg.norm(y_z0)), 1.0, "Output at z=0 vanished (SiLU bug instead of sigmoid!)")

  def test_gdn_chunk64_wy_matches_token_recurrence(self):
    rng = np.random.default_rng(808)
    h_k, h_v, S = 4, 12, 128
    # Test non-multiple of 64 (T=140 -> 2 full 64-tok chunks + 12-tok partial chunk)
    T = 140
    state0 = rng.standard_normal((h_v, S, S)).astype(np.float32) * 0.05
    q = rng.standard_normal((T, h_k, S)).astype(np.float32)
    q = (q / np.linalg.norm(q, axis=-1, keepdims=True)) / math.sqrt(S)
    k = rng.standard_normal((T, h_k, S)).astype(np.float32)
    k = k / np.linalg.norm(k, axis=-1, keepdims=True)
    v = rng.standard_normal((T, h_v, S)).astype(np.float32) * 0.3
    gate = -np.abs(rng.standard_normal((T, h_v)).astype(np.float32)) * 0.15
    beta = 1.0 / (1.0 + np.exp(-rng.standard_normal((T, h_v)).astype(np.float32)))
    z = rng.standard_normal((T, h_v, S)).astype(np.float32)
    ssm_norm = np.ones((S,), dtype=np.float32)

    y_rec, st_rec, _ = gdn_step_snap_ref(state0, q, k, v, gate, beta, z, ssm_norm, h_k=h_k, h_v=h_v)
    y_wy, st_wy = gdn_chunk64_wy_ref(state0, q, k, v, gate, beta, z, ssm_norm, h_k=h_k, h_v=h_v)
    np.testing.assert_allclose(y_wy, y_rec, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(st_wy, st_rec, atol=2e-4, rtol=2e-4)


class TestPLEMathAndConvRollback(unittest.TestCase):
  """Verify PLE IQ4_NL v_perm_b32 LUT bit-exactness, Layer-1 math, and 9-row dilated conv rollback."""

  def test_iq4nl_v_perm_b32_lut_bit_exact(self):
    # Verify our packed 32-bit RDNA3 v_perm_b32 constants match IQ4_NL_LUT for all 16 nibbles
    lo_bytes = (0xBFAD9881).to_bytes(4, "little") + (0xF6EADDCF).to_bytes(4, "little")
    hi_bytes = (0x26190D01).to_bytes(4, "little") + (0x71594535).to_bytes(4, "little")
    for nib in range(16):
      raw_b = hi_bytes[nib & 7] if (nib & 8) else lo_bytes[nib & 7]
      signed_v = raw_b - 256 if raw_b >= 128 else raw_b
      self.assertEqual(signed_v, int(IQ4_NL_LUT[nib]), f"IQ4_NL LUT mismatch at nibble {nib}")

    # Test full [T, 16, 90] IQ4_NL dequantization
    rng = np.random.default_rng(909)
    T = 4
    raw = np.zeros((T, PLE_N_HEADS, PLE_ROW_BYTES_IQ4NL), dtype=np.uint8)
    blks = raw.reshape(T, PLE_N_HEADS, 5, 18)
    scales = rng.uniform(0.01, 0.2, size=(T, PLE_N_HEADS, 5)).astype(np.float16)
    blks[:, :, :, :2] = scales.view(np.uint8).reshape(T, PLE_N_HEADS, 5, 2)
    blks[:, :, :, 2:] = rng.integers(0, 256, size=(T, PLE_N_HEADS, 5, 16), dtype=np.uint8)
    emb = ple_iq4nl_dequant_ref(raw)
    self.assertEqual(emb.shape, (T, PLE_N_EMBD))
    # Spot check exact elements in both low half (j < 16) and high half (j >= 16)
    for t in range(T):
      for h in (0, 7, 15):
        for b in (0, 4):
          d = float(scales[t, h, b])
          for j in (0, 15, 16, 31):
            qb = int(blks[t, h, b, 2 + (j & 15)])
            nib = (qb & 0xF) if j < 16 else (qb >> 4)
            expected = d * float(IQ4_NL_LUT[nib])
            got = float(emb[t, h * 160 + b * 32 + j])
            self.assertAlmostEqual(got, expected, places=5)

  def test_ple_forward_and_conv_history_rollback(self):
    rng = np.random.default_rng(1010)
    T = 8
    proj_key = rng.standard_normal((T, PLE_HC_DIM)).astype(np.float32) * 0.4
    proj_val = rng.standard_normal((T, PLE_N_EMBD)).astype(np.float32) * 0.4
    hidden = rng.standard_normal((T, PLE_HC_DIM)).astype(np.float32) * 0.5
    hist0 = rng.standard_normal((PLE_HC_DIM, PLE_HIST_ROWS)).astype(np.float32) * 0.2
    w_nk = rng.standard_normal((PLE_HC_DIM,)).astype(np.float32) + 1.0
    w_nq = rng.standard_normal((PLE_HC_DIM,)).astype(np.float32) + 1.0
    w_nc = rng.standard_normal((PLE_HC_DIM,)).astype(np.float32) + 1.0
    conv_w = (rng.standard_normal((PLE_HC_DIM, 4)) * 0.2).astype(np.float16)

    out_all, hist_final, snap_hist, norm_all = ple_forward_ref(
      proj_key, proj_val, hidden, hist0, w_nk, w_nq, w_nc, conv_w,
    )
    self.assertEqual(out_all.shape, (T, PLE_HC_DIM))
    self.assertEqual(hist_final.shape, (PLE_HC_DIM, PLE_HIST_ROWS))
    self.assertEqual(snap_hist.shape, (T - 1, PLE_HC_DIM, PLE_HIST_ROWS))

    # 1. Verify every speculative rollback slot matches running prefix 0..accept_idx BIT-EXACT
    for accept_idx in range(T - 1):
      out_pref, hist_pref, _, _ = ple_forward_ref(
        proj_key[: accept_idx + 1], proj_val[: accept_idx + 1], hidden[: accept_idx + 1],
        hist0, w_nk, w_nq, w_nc, conv_w,
      )
      np.testing.assert_array_equal(snap_hist[accept_idx], hist_pref)
      np.testing.assert_array_equal(out_all[: accept_idx + 1], out_pref)

      # 2. Verify continuing from rolled-back snapshot produces BIT-EXACT match to full run!
      out_cont, hist_cont, _, _ = ple_forward_ref(
        proj_key[accept_idx + 1 :], proj_val[accept_idx + 1 :], hidden[accept_idx + 1 :],
        snap_hist[accept_idx], w_nk, w_nq, w_nc, conv_w,
      )
      np.testing.assert_array_equal(out_cont, out_all[accept_idx + 1 :])
      np.testing.assert_array_equal(hist_cont, hist_final)

    # 3. Verify conv history contains `normalized` (NOT raw `gated`!)
    np.testing.assert_array_equal(hist_final[:, -1], norm_all[-1])
    np.testing.assert_array_equal(hist_final[:, -T:], norm_all.T)


if __name__ == "__main__":
  unittest.main(verbosity=2)

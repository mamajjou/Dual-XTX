from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from typing import Iterable, Tuple

if os.environ.get("DEV") not in (None, "CPU"):
  raise RuntimeError(f"tests/test_q8_prefill_opt.py is CPU/offline-only; got DEV={os.environ.get('DEV')!r}")
os.environ["DEV"] = "CPU"

import numpy as np
from tinygrad import Device, Tensor, dtypes
from tinygrad.uop.ops import Ops

from flash_next.kernels.compiler import (
  MAX_LDS_BYTES,
  SUPPORTED_AMD_RELOCS,
  compile_and_inspect_gfx1100,
  resolve_clang,
)
from flash_next.kernels.q8_linear import (
  Q8_0_BLOCK_BYTES,
  Q8_0_BLOCK_ELEMS,
  Q8_1_BLOCK_BYTES,
  Q8_1_BLOCK_ELEMS,
  _wmma_tile_cfg,
  get_q8_linear_verification_kernels,
  q8_wmma_prefill,
  q8_wmma_prefill_cpu_ref,
  q8_wmma_prefill_fused2,
  q8_wmma_prefill_fused2_cpu_ref,
  q8_wmma_prefill_fused2_src,
  q8_wmma_prefill_fused3,
  q8_wmma_prefill_fused3_cpu_ref,
  q8_wmma_prefill_fused3_src,
  q8_wmma_prefill_src,
)
from flash_next.reference import (
  dequant_q8_0,
  dequant_q8_1,
  quantize_q8_0,
  quantize_q8_1,
)


def _clang_occupancy_and_isa(src: str) -> Tuple[int, str]:
  clang = resolve_clang()
  with tempfile.NamedTemporaryFile("w", suffix=".hip") as f:
    f.write(src)
    f.flush()
    proc = subprocess.run(
      [
        clang,
        "-x",
        "hip",
        "--offload-arch=gfx1100",
        "--cuda-device-only",
        "-O3",
        "-ffast-math",
        "-S",
        f.name,
        "-o",
        "-",
      ],
      capture_output=True,
      text=True,
      check=True,
    )
  asm = proc.stdout
  m = re.search(r";\s*Occupancy:\s*(\d+)", asm)
  occ = int(m.group(1)) if m else 0
  return occ, asm


def _program_uops(t: Tensor) -> tuple:
  return tuple(u for u in t.uop.toposort() if u.op is Ops.PROGRAM)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).ravel()
  bf = b.astype(np.float64).ravel()
  denom = np.linalg.norm(af) * np.linalg.norm(bf)
  if denom == 0.0:
    return 1.0 if np.allclose(af, bf) else 0.0
  return float(np.dot(af, bf) / denom)


class TestQ8PrefillOpt(unittest.TestCase):
  def setUp(self) -> None:
    self.assertEqual(Device.DEFAULT, "CPU")

  def test_tile_cfg_occupancy_awareness(self) -> None:
    # Large matrix prefill shapes use the throughput-optimal (128, 128, 256) tile
    for N, T in [(4096, 2048), (6144, 2048), (8192, 2048), (10240, 2048), (8192, 1024)]:
      bm, bn, tx = _wmma_tile_cfg(N, T)
      self.assertEqual((bm, bn, tx), (128, 128, 256), msg=f"unexpected cfg for ({N},{T})")

    # Medium / smaller N or T=128 steps down to preserve 96-CU occupancy on gfx1100
    cases = [
      (2048, 2048, 96),
      (2048, 1024, 96),
      (2048, 128, 96),
      (320, 2048, 96),
      (320, 1024, 96),
      (320, 128, 20),
      (256, 2048, 96),
      (24, 2048, 32),
      (24, 1024, 16),
    ]
    for N, T, min_wgs in cases:
      bm, bn, tx = _wmma_tile_cfg(N, T)
      self.assertEqual(bm % 16, 0)
      self.assertEqual(bn % 16, 0)
      self.assertIn(tx, (128, 256))
      wgs = ((N + bn - 1) // bn) * ((T + bm - 1) // bm)
      self.assertGreaterEqual(
        wgs,
        min_wgs,
        msg=f"low WG count {wgs} for N={N}, T={T}, cfg={(bm, bn, tx)}",
      )

  def test_offline_elf_inspection_all_target_shapes(self) -> None:
    rows = []

    def inspect_case(kind: str, tile: Tuple[int, int, int], name: str, src: str) -> Tuple[object, int, str]:
      info = compile_and_inspect_gfx1100(src, name, arch="gfx1100", verify_tinygrad_llvm=True)
      occ, asm = _clang_occupancy_and_isa(src)
      self.assertEqual(info.scratch_bytes, 0, msg=f"{name} spilled {info.scratch_bytes} bytes")
      self.assertFalse(info.uses_flat_scratch, msg=f"{name} uses flat scratch")
      self.assertLessEqual(info.lds_bytes, MAX_LDS_BYTES, msg=f"{name} LDS {info.lds_bytes} > {MAX_LDS_BYTES}")
      self.assertTrue(
        set(info.reloc_types).issubset(SUPPORTED_AMD_RELOCS),
        msg=f"{name} bad relocs {info.reloc_types}",
      )
      self.assertTrue(info.rodata_kd_at_zero, msg=f"{name} rodata KD not at 0")
      self.assertTrue(info.tinygrad_llvm_ok, msg=f"{name} TinyGrad LLVM check failed")
      self.assertGreater(info.elf_bytes, 0)
      self.assertGreaterEqual(occ, 8, msg=f"{name} occupancy {occ} < 8")
      self.assertGreater(asm.count("v_wmma_i32_16x16x16_iu8"), 0, msg=f"{name} missing WMMA instructions")
      self.assertEqual(asm.count("scratch_"), 0, msg=f"{name} emitted scratch_ instructions")
      rows.append((kind, name, f"{tile[0]}x{tile[1]}/{tile[2]}", info.vgprs, info.sgprs, occ, info.lds_bytes, info.scratch_bytes, list(info.reloc_types)))
      return info, occ, asm

    # 1. Core prefill sweep: T in {128, 1024, 2048}, K=2048, N in {2048, 4096, 6144, 8192, 10240}
    for T in (128, 1024, 2048):
      for N in (2048, 4096, 6144, 8192, 10240):
        name = f"q8_wmma_prefill_{N}_2048_t{T}"
        inspect_case("single", _wmma_tile_cfg(N, T), name, q8_wmma_prefill_src(N, 2048, T, name=name))

    # 2. Qwen3.8-Flash-Next production shapes & bias/residual variants
    single_qwen_cases = [
      (6144, 2560, 128, False, False),
      (6144, 2560, 1024, False, False),
      (6144, 2560, 2048, False, False),
      (5120, 2560, 2048, False, False),
      (3072, 2560, 2048, False, False),
      (2560, 3072, 2048, False, True),
      (320, 2560, 1024, False, False),
      (320, 2560, 2048, False, False),
      (2560, 320, 2048, False, True),
      (256, 2560, 2048, False, False),
      (24, 2560, 1024, False, False),
      (24, 2560, 2048, False, False),
      (10240, 2560, 2048, False, False),
      (2560, 3072, 2048, True, True),
      (17, 32, 17, True, True),
    ]
    for N, K, T, hb, hr in single_qwen_cases:
      name = f"q8_wmma_prefill_{N}_{K}_t{T}{'_b' if hb else ''}{'_r' if hr else ''}"
      inspect_case(
        "single",
        _wmma_tile_cfg(N, T),
        name,
        q8_wmma_prefill_src(N, K, T, has_bias=hb, has_residual=hr, name=name),
      )

    # 3. Fused 2-way projections
    fused2_cases = [
      (320, 320, 2560, 128, False, False, False, False),
      (320, 320, 2560, 1024, False, False, False, False),
      (320, 320, 2560, 2048, False, False, False, False),
      (320, 320, 2560, 2048, True, True, True, True),
      (5120, 3072, 2560, 128, False, False, False, False),
      (5120, 3072, 2560, 1024, False, False, False, False),
      (5120, 3072, 2560, 2048, False, False, False, False),
      (2048, 2048, 2048, 128, False, False, False, False),
      (2048, 2048, 2048, 1024, False, False, False, False),
      (2048, 2048, 2048, 2048, False, False, False, False),
      (10240, 2560, 2560, 2048, True, False, False, True),
      (24, 24, 2560, 1024, False, False, False, False),
      (17, 19, 32, 17, True, False, False, True),
    ]
    for N0, N1, K, T, b0, b1, r0, r1 in fused2_cases:
      name = f"q8_wmma_prefill_fused2_{N0}_{N1}_{K}_t{T}{'_asym' if (b0 or b1 or r0 or r1) else ''}"
      inspect_case(
        "fused2",
        _wmma_tile_cfg(max(N0, N1), T),
        name,
        q8_wmma_prefill_fused2_src(
          N0,
          N1,
          K,
          T,
          has_bias0=b0,
          has_bias1=b1,
          has_residual0=r0,
          has_residual1=r1,
          name=name,
        ),
      )

    # 4. Fused 3-way projections
    fused3_cases = [
      (6144, 256, 256, 2560, 128, False, False, False, False, False, False),
      (6144, 256, 256, 2560, 1024, False, False, False, False, False, False),
      (6144, 256, 256, 2560, 2048, False, False, False, False, False, False),
      (6144, 256, 256, 2560, 2048, True, True, True, True, True, True),
      (2048, 2048, 2048, 2048, 128, False, False, False, False, False, False),
      (2048, 2048, 2048, 2048, 1024, False, False, False, False, False, False),
      (2048, 2048, 2048, 2048, 2048, False, False, False, False, False, False),
      (5120, 3072, 24, 2560, 2048, False, False, False, False, False, False),
      (2048, 2048, 2048, 2048, 1024, True, False, True, False, True, False),
      (17, 19, 23, 32, 17, True, False, False, False, False, True),
    ]
    for N0, N1, N2, K, T, b0, b1, b2, r0, r1, r2 in fused3_cases:
      name = f"q8_wmma_prefill_fused3_{N0}_{N1}_{N2}_{K}_t{T}{'_br' if (b0 or b1 or b2 or r0 or r1 or r2) else ''}"
      inspect_case(
        "fused3",
        _wmma_tile_cfg(max(N0, N1, N2), T),
        name,
        q8_wmma_prefill_fused3_src(
          N0,
          N1,
          N2,
          K,
          T,
          has_bias0=b0,
          has_bias1=b1,
          has_bias2=b2,
          has_residual0=r0,
          has_residual1=r1,
          has_residual2=r2,
          name=name,
        ),
      )

    print("\n=== Q8 WMMA Prefill Offline ELF Report (gfx1100) ===")
    print(f"{'Kind':<7} {'Kernel':<54} {'Tile':<11} {'VGPR':>4} {'SGPR':>4} {'Occ':>3} {'LDS':>6} {'Spill':>5} {'Relocs'}")
    for kind, name, tile_s, vgpr, sgpr, occ, lds, spill, relocs in rows:
      print(f"{kind:<7} {name:<54} {tile_s:<11} {vgpr:>4} {sgpr:>4} {occ:>3} {lds:>6} {spill:>5} {relocs}")

  def test_isa_vector_epilogue_and_pipelining(self) -> None:
    aligned_cases = [
      ("single_6144", 6144, 2048, q8_wmma_prefill_src(6144, 2560, 2048, name="single_6144")),
      ("single_2048_t128", 2048, 128, q8_wmma_prefill_src(2048, 2048, 128, name="single_2048_t128")),
      ("fused2_320", 640, 2048, q8_wmma_prefill_fused2_src(320, 320, 2560, 2048, name="fused2_320")),
      ("fused3_qkv", 6656, 2048, q8_wmma_prefill_fused3_src(6144, 256, 256, 2560, 2048, name="fused3_qkv")),
    ]
    for label, n_tot, t_len, src in aligned_cases:
      bm, bt, nt = _wmma_tile_cfg(n_tot, t_len)
      nw = nt // 32
      wm = 4 if (bm == 128 or (bt == 16 and nt == 128)) else 2
      wt = nw // wm
      rt = bm // (wm * 16)
      tt = bt // (wt * 16)
      expected_b128 = rt * tt * 2
      occ, asm = _clang_occupancy_and_isa(src)
      self.assertGreaterEqual(occ, 10, msg=f"{label} occupancy {occ} < 10")
      self.assertEqual(asm.count("global_store_b128"), expected_b128, msg=f"{label} global_store_b128 count mismatch")
      self.assertEqual(asm.count("global_store_b32"), 0, msg=f"{label} unexpectedly emitted scalar global_store_b32")

    # Unaligned N=17 must never emit out-of-bounds global_store_b128
    _, odd_asm = _clang_occupancy_and_isa(q8_wmma_prefill_src(17, 32, 17, name="odd_17"))
    self.assertEqual(odd_asm.count("global_store_b128"), 0)
    self.assertGreater(odd_asm.count("global_store_b32"), 0)

    # Software-pipelined K-loop check on single_6144:
    # Two sets of 16 v_wmma instructions should appear (main loop + peeled tail)
    _, asm6144 = _clang_occupancy_and_isa(q8_wmma_prefill_src(6144, 2560, 2048, name="single_6144"))
    self.assertEqual(asm6144.count("v_wmma_i32_16x16x16_iu8"), 32)
    # Check that inside the loop body before the first v_wmma of a K-step there is no vmcnt(0)
    lines = asm6144.splitlines()
    wmma_indices = [i for i, l in enumerate(lines) if "v_wmma_i32_16x16x16_iu8" in l]
    self.assertEqual(len(wmma_indices), 32)
    # Inspect window right before first WMMA in loop (index 0): must sync LDS, not wait for global vmcnt(0) right before WMMA
    pre_wmma_window = "\n".join(lines[max(0, wmma_indices[0] - 8):wmma_indices[0]])
    self.assertNotIn("vmcnt(0)", pre_wmma_window)

  def test_tinygrad_wrappers_uop_and_contracts_cpu(self) -> None:
    T, K = 64, 128
    kb = K // Q8_1_BLOCK_ELEMS
    xq_dummy = Tensor.zeros(T * kb * Q8_1_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")

    # Single projection
    N = 48
    w = Tensor.zeros(N * kb * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
    bias = Tensor.zeros(N, dtype=dtypes.float32, device="CPU")
    res = Tensor.zeros(T, N, dtype=dtypes.float32, device="CPU")
    y = q8_wmma_prefill(w, xq_dummy, N, K, T)
    self.assertEqual(y.shape, (T, N))
    self.assertEqual(y.dtype, dtypes.float32)
    self.assertGreater(len(_program_uops(y)), 0)
    y_br = q8_wmma_prefill(w, xq_dummy, N, K, T, bias=bias, residual=res)
    self.assertEqual(y_br.shape, (T, N))
    self.assertGreater(len(_program_uops(y_br)), 0)

    # Fused 2-way (including asymmetric bias0 + residual1)
    N0, N1 = 32, 64
    w0 = Tensor.zeros(N0 * kb * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
    w1 = Tensor.zeros(N1 * kb * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
    b0 = Tensor.zeros(N0, dtype=dtypes.float32, device="CPU")
    r1 = Tensor.zeros(T, N1, dtype=dtypes.float32, device="CPU")
    outs2 = q8_wmma_prefill_fused2(w0, w1, xq_dummy, N0, N1, K, T, bias0=b0, residual1=r1)
    self.assertIsInstance(outs2, tuple)
    self.assertEqual(len(outs2), 2)
    y0, y1 = outs2
    self.assertEqual(y0.shape, (T, N0))
    self.assertEqual(y1.shape, (T, N1))
    self.assertEqual(y0.dtype, dtypes.float32)
    self.assertEqual(y1.dtype, dtypes.float32)
    p0, p1 = _program_uops(y0), _program_uops(y1)
    self.assertGreater(len(p0), 0)
    self.assertEqual(p0, p1, msg="fused2 outputs must originate from the same PROGRAM UOp")

    # Fused 3-way (including asymmetric bias0, bias2, residual1)
    N2 = 16
    w2 = Tensor.zeros(N2 * kb * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
    b2 = Tensor.zeros(N2, dtype=dtypes.float32, device="CPU")
    outs3 = q8_wmma_prefill_fused3(w0, w1, w2, xq_dummy, N0, N1, N2, K, T, bias0=b0, bias2=b2, residual1=r1)
    self.assertIsInstance(outs3, tuple)
    self.assertEqual(len(outs3), 3)
    z0, z1, z2 = outs3
    self.assertEqual((z0.shape, z1.shape, z2.shape), ((T, N0), (T, N1), (T, N2)))
    self.assertTrue(all(z.dtype == dtypes.float32 for z in outs3))
    pz0, pz1, pz2 = _program_uops(z0), _program_uops(z1), _program_uops(z2)
    self.assertGreater(len(pz0), 0)
    self.assertEqual(pz0, pz1, msg="fused3 outputs must share the same PROGRAM UOp")
    self.assertEqual(pz0, pz2, msg="fused3 outputs must share the same PROGRAM UOp")

    # Contract validation guards
    with self.assertRaises(AssertionError):
      q8_wmma_prefill(w, xq_dummy, N, K + 1, T)
    with self.assertRaises(AssertionError):
      q8_wmma_prefill(w, xq_dummy, N, K, 0)
    with self.assertRaises(AssertionError):
      q8_wmma_prefill(w, xq_dummy, 0, K, T)

  def test_cpu_reference_parity_and_fused_equivalence(self) -> None:
    rng = np.random.default_rng(42)

    def run_dequant_ref(w_q8: np.ndarray, x_q8_1: np.ndarray, N: int, K: int, T: int, bias=None, residual=None) -> np.ndarray:
      w_f = dequant_q8_0(w_q8, (N, K)).astype(np.float32)
      x_f = dequant_q8_1(x_q8_1, (T, K)).astype(np.float32)
      out = x_f @ w_f.T
      if bias is not None:
        out = out + bias.astype(np.float32)[None, :]
      if residual is not None:
        out = out + residual.astype(np.float32)
      return out

    # Test both aligned and odd unaligned shapes
    for T, K, N0, N1, N2 in [(64, 128, 32, 48, 16), (17, 64, 17, 19, 25)]:
      x_f = rng.standard_normal((T, K), dtype=np.float32) * 0.5
      x_q8_1 = quantize_q8_1(x_f).reshape(-1)
      w0_f = rng.standard_normal((N0, K), dtype=np.float32) * 0.25
      w1_f = rng.standard_normal((N1, K), dtype=np.float32) * 0.25
      w2_f = rng.standard_normal((N2, K), dtype=np.float32) * 0.25
      w0_q8 = quantize_q8_0(w0_f).reshape(-1)
      w1_q8 = quantize_q8_0(w1_f).reshape(-1)
      w2_q8 = quantize_q8_0(w2_f).reshape(-1)

      b0 = rng.standard_normal((N0,), dtype=np.float32) * 0.1
      b2 = rng.standard_normal((N2,), dtype=np.float32) * 0.1
      r1 = rng.standard_normal((T, N1), dtype=np.float32) * 0.3

      # Single ref vs dequant matmul (plain & bias+res)
      y_single = q8_wmma_prefill_cpu_ref(w0_q8, x_q8_1, N0, K, T, bias=b0, residual=None)
      y_deq = run_dequant_ref(w0_q8, x_q8_1, N0, K, T, bias=b0, residual=None)
      self.assertGreater(_cosine_similarity(y_single, y_deq), 0.999999)
      self.assertLess(float(np.max(np.abs(y_single - y_deq))), 1e-4)

      # Fused2 ref matches independent singles identically and matches dequant ref
      f2_0, f2_1 = q8_wmma_prefill_fused2_cpu_ref(w0_q8, w1_q8, x_q8_1, N0, N1, K, T, bias0=b0, residual1=r1)
      s_0 = q8_wmma_prefill_cpu_ref(w0_q8, x_q8_1, N0, K, T, bias=b0)
      s_1 = q8_wmma_prefill_cpu_ref(w1_q8, x_q8_1, N1, K, T, residual=r1)
      np.testing.assert_array_equal(f2_0, s_0)
      np.testing.assert_array_equal(f2_1, s_1)
      self.assertLess(float(np.max(np.abs(f2_1 - run_dequant_ref(w1_q8, x_q8_1, N1, K, T, residual=r1)))), 1e-4)

      # Fused3 ref matches independent singles identically and matches dequant ref
      f3_0, f3_1, f3_2 = q8_wmma_prefill_fused3_cpu_ref(
        w0_q8, w1_q8, w2_q8, x_q8_1, N0, N1, N2, K, T, bias0=b0, bias2=b2, residual1=r1
      )
      s_2 = q8_wmma_prefill_cpu_ref(w2_q8, x_q8_1, N2, K, T, bias=b2)
      np.testing.assert_array_equal(f3_0, s_0)
      np.testing.assert_array_equal(f3_1, s_1)
      np.testing.assert_array_equal(f3_2, s_2)
      self.assertLess(float(np.max(np.abs(f3_2 - run_dequant_ref(w2_q8, x_q8_1, N2, K, T, bias=b2)))), 1e-4)

  def test_verification_kernels_registry_includes_new_prefill_kernels(self) -> None:
    kernels = get_q8_linear_verification_kernels()
    expected = (
      "q8_wmma_prefill_6144_2560_t2048",
      "q8_wmma_prefill_fused2_320_320_2560_t2048",
      "q8_wmma_prefill_fused3_6144_256_256_2560_t2048",
    )
    for kname in expected:
      self.assertIn(kname, kernels)
      info = compile_and_inspect_gfx1100(kernels[kname], kname, arch="gfx1100", verify_tinygrad_llvm=True)
      self.assertEqual(info.scratch_bytes, 0)
      self.assertLessEqual(info.lds_bytes, MAX_LDS_BYTES)
      self.assertTrue(set(info.reloc_types).issubset(SUPPORTED_AMD_RELOCS))
      self.assertTrue(info.tinygrad_llvm_ok)


if __name__ == "__main__":
  unittest.main()

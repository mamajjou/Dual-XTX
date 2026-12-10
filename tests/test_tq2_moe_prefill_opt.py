"""Offline gfx1100 ELF/ISA & CPU-only parity tests for TQ2_0 MoE prefill optimizations."""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import unittest

os.environ.setdefault("DEV", "CPU")

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops

from flash_next.kernels.compiler import (
  MAX_LDS_BYTES,
  SUPPORTED_AMD_RELOCS,
  compile_and_inspect_gfx1100,
  hip_to_llvm_ir,
  resolve_clang,
)
from flash_next.kernels import tq2_moe as m


def _compile_gfx1100_isa(src: str) -> str:
  clang = resolve_clang()
  ir = hip_to_llvm_ir(src, clang=clang)
  with tempfile.NamedTemporaryFile("w", suffix=".ll", encoding="utf-8") as f:
    f.write(ir)
    f.flush()
    proc = subprocess.run(
      [clang, "-x", "ir", f.name, "-O3", "--target=amdgcn-amd-amdhsa", "-mcpu=gfx1100", "-S", "-o", "-"],
      capture_output=True,
      text=True,
      check=True,
    )
    return proc.stdout


def _np_f32_to_bf16_u16_rne(arr: np.ndarray) -> np.ndarray:
  u = arr.astype(np.float32, copy=False).view(np.uint32)
  nan_mask = (u & 0x7F800000) == 0x7F800000
  man_mask = (u & 0x007FFFFF) != 0
  rb = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
  rounded = ((u + rb) >> np.uint32(16)).astype(np.uint16)
  nan_val = ((u >> np.uint32(16)) | np.where(man_mask, np.uint32(0x0040), np.uint32(0))).astype(np.uint16)
  return np.where(nan_mask, nan_val, rounded)


def _np_bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _nh_put_32_from_128_py(w_a: int, prev_byte: int, d_f16: np.float16, lut_f16: np.ndarray) -> np.ndarray:
  """Exact Python simulation of DEV void nh_put_32_from_128 returning 8 uint32 (16 f16 values)."""
  out = np.zeros(8, dtype=np.uint32)
  prev = prev_byte & 0xFF
  d_u16 = int(np.asarray(d_f16, dtype=np.float16).view(np.uint16))
  d2 = np.array([d_f16, d_f16], dtype=np.float16)
  for j in range(4):
    b = (w_a >> (8 * j)) & 0xFF
    idx15 = (b | (prev << 8)) & 0x7FFF
    h = (idx15 * 0x9E3779B1) & 0xFFFFFFFF
    lo_idx = (h >> 19) & 0x7FF
    hi_idx = (h >> 8) & 0x7FF
    v0 = (lut_f16[lo_idx] * d2).view(np.uint32)[0]
    v1 = (lut_f16[hi_idx] * d2).view(np.uint32)[0]
    out[2 * j] = np.uint32(v0)
    out[2 * j + 1] = np.uint32(v1)
    prev = b
  _ = d_u16
  return out


class TestTQ2MoePrefillOfflineELFAndISA(unittest.TestCase):
  def test_all_modified_and_variant_kernels_elf_inspection(self):
    cases = [
      ("tq2_moe_wmma_prefill_gu", m.tq2_moe_wmma_prefill_gu_src()),
      ("tq2_moe_wmma_prefill_down", m.tq2_moe_wmma_prefill_down_src(dm_bf16=True)),
      ("tq2_moe_wmma_prefill_down", m.tq2_moe_wmma_prefill_down_src(dm_bf16=False)),
    ]
    for T in (64, 128, 256, 512, 1024, 2048):
      for add_sh in (False, True):
        for dm_bf16 in (False, True):
          cases.append((
            "moe_prefill_combine",
            m.moe_prefill_combine_src(T, add_shexp=add_sh, dm_bf16=dm_bf16, name="moe_prefill_combine"),
          ))
    for n_hist in (4, 8, 16, 32):
      for e_start in (0, 256):
        cases.append((
          "moe_prefill_hist",
          m.moe_prefill_hist_src(max(128, n_hist * 64), e_start=e_start, n_hist=n_hist, name="moe_prefill_hist"),
        ))
        cases.append((
          "moe_prefill_scatter",
          m.moe_prefill_scatter_src(max(128, n_hist * 64), e_start=e_start, n_hist=n_hist, name="moe_prefill_scatter"),
        ))
      cases.append((
        "moe_prefill_scan_sort_tiles",
        m.moe_prefill_scan_sort_tiles_src(n_hist=n_hist, name="moe_prefill_scan_sort_tiles"),
      ))
    for has_signs in (False, True):
      cases.append(("hadamard128_f32_to_f16", m.hadamard128_f32_to_f16_src(2048, has_signs=has_signs, name="hadamard128_f32_to_f16")))
      cases.append(("hadamard128_f16_inplace", m.hadamard128_f16_inplace_src(20480, has_signs=has_signs, name="hadamard128_f16_inplace")))

    for kname, src in cases:
      with self.subTest(kernel=kname):
        ins = compile_and_inspect_gfx1100(src, kname, verify_tinygrad_llvm=True)
        self.assertEqual(ins.scratch_bytes, 0, f"{kname} spilled {ins.scratch_bytes} bytes")
        self.assertFalse(ins.uses_flat_scratch, f"{kname} unexpectedly used flat scratch")
        self.assertLessEqual(ins.lds_bytes, MAX_LDS_BYTES)
        self.assertTrue(set(ins.reloc_types) <= SUPPORTED_AMD_RELOCS, f"{kname} bad relocs {ins.reloc_types}")
        self.assertTrue(ins.rodata_kd_at_zero, f"{kname} missing .kd at .rodata offset 0")
        self.assertTrue(ins.tinygrad_llvm_ok, f"{kname} failed TinyGrad AMDLLVMCompiler check")
        if kname in ("tq2_moe_wmma_prefill_gu", "tq2_moe_wmma_prefill_down"):
          self.assertLessEqual(ins.lds_bytes, 16384)
          self.assertLessEqual(ins.vgprs, 96)
        elif kname == "moe_prefill_combine":
          self.assertEqual(ins.lds_bytes, 88)

  def test_isa_occupancy_l0_inv_and_fast_silu(self):
    gu_isa = _compile_gfx1100_isa(m.tq2_moe_wmma_prefill_gu_src())
    dn_bf16_isa = _compile_gfx1100_isa(m.tq2_moe_wmma_prefill_down_src(dm_bf16=True))
    dn_f32_isa = _compile_gfx1100_isa(m.tq2_moe_wmma_prefill_down_src(dm_bf16=False))
    cb64_isa = _compile_gfx1100_isa(m.moe_prefill_combine_src(64, add_shexp=True, dm_bf16=True))
    cb2048_isa = _compile_gfx1100_isa(m.moe_prefill_combine_src(2048, add_shexp=True, dm_bf16=True))

    for label, isa in (("gu", gu_isa), ("down_bf16", dn_bf16_isa), ("down_f32", dn_f32_isa)):
      occ = re.findall(r"Occupancy:\s*(\d+)", isa)
      self.assertEqual(occ, ["16"], f"{label} expected 16 waves/SIMD occupancy, got {occ}")
      self.assertLessEqual(isa.count("buffer_gl0_inv"), 1, f"{label} still invalidating L0 in K-loop")
      self.assertIn("v_permlanex16_b32", isa)
      self.assertIn("v_swap_b32", isa)

    # Fast hardware SiLU in GU epilogue eliminates IEEE float division sequences
    for div_op in ("v_div_scale_f32", "v_div_fmas_f32", "v_div_fixup_f32"):
      self.assertEqual(gu_isa.count(div_op), 0, f"GU unexpectedly emitted {div_op}")
    self.assertGreaterEqual(gu_isa.count("v_exp_f32"), 32)
    self.assertGreaterEqual(gu_isa.count("v_rcp_f32"), 32)

    for cb_label, cb_isa in (("combine_64", cb64_isa), ("combine_2048", cb2048_isa)):
      self.assertEqual(cb_isa.count("buffer_gl0_inv"), 0, f"{cb_label} unexpectedly emitted buffer_gl0_inv")


class TestTQ2MoePrefillGraphAndCompat(unittest.TestCase):
  def _collect_progs(self, t: Tensor) -> dict[str, tuple[list[tuple[str, int]], str]]:
    progs: dict[str, tuple[list[tuple[str, int]], str]] = {}
    for u in t.uop.toposort():
      if u.op is Ops.PROGRAM:
        kname = u.src[0].arg.name
        specs = [(s.arg, int(s.src[0].arg)) for s in u.src[0].toposort() if s.op is Ops.SPECIAL]
        srcs = [s.arg for s in u.toposort() if s.op is Ops.SOURCE]
        progs[kname] = (specs, srcs[0] if srcs else "")
    return progs

  def test_router_topk_group_and_prefill_uop_graphs_cpu(self):
    expected_hist = {128: 4, 256: 4, 512: 8, 1024: 16, 2048: 32}
    for T in (64, 128, 256, 512, 1024, 2048):
      with self.subTest(T=T):
        x = Tensor.empty(T, m.N_EMBD, dtype=dtypes.float32)
        w_router = Tensor.empty(m.N_EXPERT, m.N_EMBD, dtype=dtypes.float32)
        w_sh_gate = Tensor.empty(m.N_EMBD, dtype=dtypes.float32)
        w_exps = Tensor.empty(m.EXPERT_BLOB_BYTES, dtype=dtypes.uint8)
        gu_signs = Tensor.empty(m.N_EMBD, dtype=dtypes.float32)
        d_signs = Tensor.empty(m.N_FF, dtype=dtypes.float32)
        shexp_out = Tensor.empty(T, m.N_EMBD, dtype=dtypes.float32)

        route = m.router_topk_group(x, w_router, T, e_start=0, w_sh_gate=w_sh_gate)
        out = m.tq2_moe_prefill(
          x, w_exps, route, T,
          gu_signs=gu_signs, d_signs=d_signs, shexp_out=shexp_out, sh_logit=route["sh_logit"],
        )
        self.assertEqual(out.shape, (T, m.N_EMBD))
        self.assertEqual(out.dtype, dtypes.float32)

        progs = self._collect_progs(out)
        self.assertIn("tq2_moe_wmma_prefill_gu", progs)
        self.assertIn("tq2_moe_wmma_prefill_down", progs)
        cb_name = f"moe_prefill_combine_t{T}_sh"
        self.assertIn(cb_name, progs)

        gu_specs, _ = progs["tq2_moe_wmma_prefill_gu"]
        dn_specs, dn_ir = progs["tq2_moe_wmma_prefill_down"]
        self.assertEqual(gu_specs, [("gidx0", 384), ("lidx0", 256)])
        self.assertEqual(dn_specs, [("gidx0", 384), ("lidx0", 256)])
        self.assertIn("define protected amdgpu_kernel void @tq2_moe_wmma_prefill_down(ptr addrspace(1)", dn_ir)

        cb_specs, _ = progs[cb_name]
        exp_cb_gx = 5 if T < 128 else 1
        self.assertEqual(cb_specs, [("gidx0", exp_cb_gx), ("gidx1", T), ("lidx0", 128)])

        h2_name = f"hadamard128_f16_inplace_e{T * m.TOP_K}_s"
        h2_specs, _ = progs[h2_name]
        exp_h2_gx = min(768, (T * m.TOP_K * (m.N_FF >> 7) + 7) // 8)
        self.assertEqual(h2_specs, [("gidx0", exp_h2_gx), ("lidx0", 256)])

        if T >= 128:
          hist_specs, _ = progs[f"moe_prefill_hist_t{T}_e0"]
          scat_specs, _ = progs[f"moe_prefill_scatter_t{T}_e0"]
          self.assertEqual(hist_specs, [("gidx0", expected_hist[T]), ("lidx0", 256)])
          self.assertEqual(scat_specs, [("gidx0", expected_hist[T]), ("lidx0", 256)])
        else:
          self.assertIn(f"moe_prefill_group_t{T}_e0", progs)

  def test_signature_backward_compatibility(self):
    T = 256
    x = Tensor.empty(T, m.N_EMBD, dtype=dtypes.float32)
    w_router = Tensor.empty(m.N_EXPERT, m.N_EMBD, dtype=dtypes.float32)
    w_exps = Tensor.empty(m.EXPERT_BLOB_BYTES, dtype=dtypes.uint8)
    route = m.router_topk_group(x, w_router, T, e_start=256)

    out_f32 = m.tq2_moe_prefill(x, w_exps, route, T, persistent_wgs=128, dm_bf16=False)
    self.assertEqual(out_f32.shape, (T, m.N_EMBD))
    progs = self._collect_progs(out_f32)
    self.assertIn("tq2_moe_wmma_prefill_down_f32", progs)
    self.assertIn(f"moe_prefill_combine_t{T}_f32", progs)
    self.assertEqual(progs["tq2_moe_wmma_prefill_gu"][0], [("gidx0", 128), ("lidx0", 256)])
    self.assertEqual(progs["tq2_moe_wmma_prefill_down_f32"][0], [("gidx0", 128), ("lidx0", 256)])

    vk = m.get_tq2_moe_verification_kernels()
    for required in (
      "tq2_moe_wmma_prefill_gu",
      "tq2_moe_wmma_prefill_down",
      "tq2_moe_wmma_prefill_down_f32",
      "moe_prefill_combine_t64_sh",
      "moe_prefill_combine_t2048_sh",
      "moe_prefill_hist_t2048",
      "moe_prefill_scan_e0",
      "moe_prefill_scatter_t2048",
    ):
      self.assertIn(required, vk)


class TestTQ2MoePrefillAlgorithmAndMathParity(unittest.TestCase):
  def test_bt_xor_swizzle_bijection_and_quad_bank_disjointness(self):
    # Writer: 256 threads write 64 rows x 32 f16s (= 4 chunks of 8 f16s per row).
    written = np.full((64, 32), -1, dtype=np.int32)
    for t_id in range(256):
      br = t_id >> 2
      bc_phys = t_id & 3
      bc_sw = bc_phys ^ (((br >> 1) & 1) << 1)
      # Each thread writes logical [br, 8*bc_phys .. 8*bc_phys+7] to bt[br, 8*bc_sw .. 8*bc_sw+7]
      slot_start = bc_sw * 8
      self.assertTrue(np.all(written[br, slot_start:slot_start + 8] == -1))
      written[br, slot_start:slot_start + 8] = bc_phys * 8 + np.arange(8, dtype=np.int32)
    self.assertTrue(np.all(written >= 0))

    # Reader: l16 in 0..15, j in 0..3 reads row (16*j + l16), qhalf in (0, 1) -> ^16 f16 offset
    for j in range(4):
      for qhalf in (0, 1):
        banks_quad = [[] for _ in range(4)]
        for l16 in range(16):
          row = 16 * j + l16
          bt_rd_f16 = ((l16 << 5) | ((l16 & 2) << 3)) ^ (16 if qhalf else 0)
          bt_rd_f16_full = j * 512 + bt_rd_f16
          phys_row = bt_rd_f16_full // 32
          phys_col = bt_rd_f16_full % 32
          self.assertEqual(phys_row, row)
          got = written[phys_row, phys_col:phys_col + 16]
          expected = qhalf * 16 + np.arange(16, dtype=np.int32)
          np.testing.assert_array_equal(got, expected)

          # Check LDS bank (4-byte word address % 32) across lanes in each quad (l16 & 3):
          # every 4 consecutive l16s span 4 disjoint 4-bank slices (16 consecutive banks per 16B read).
          word_base = (bt_rd_f16_full >> 1)
          lane_banks = [(word_base + b) % 32 for b in range(8)]
          banks_quad[l16 // 4].extend(lane_banks)
        for q, bset in enumerate(banks_quad):
          self.assertEqual(len(set(bset)), 32, f"Unexpected LDS bank overlap at j={j}, qhalf={qhalf}, quad={q}: {bset}")

  def test_halfwave_coop_trellis_decode_equivalence(self):
    lut_f16 = (np.asarray(m.TQ_LUT_I8, dtype=np.float32) * float(m.TQ_LUT_I8_SCALE)).astype(np.float16)
    rng = np.random.default_rng(42)

    for nb in (5, 20):
      # 16 weight rows (l16 = 0..15), nb blocks of 34 bytes (2B d + 32B qs)
      raw = rng.integers(0, 256, size=(16, nb * 34), dtype=np.uint8)
      # Keep scales finite in non-subnormal/reasonable FP16 range
      for l16 in range(16):
        for kbx in range(nb):
          d_val = np.float16(rng.uniform(-0.5, 0.5))
          raw[l16, kbx * 34:kbx * 34 + 2] = np.frombuffer(d_val.tobytes(), dtype=np.uint8)

      def u32_at(l16: int, byte_off: int) -> int:
        return int.from_bytes(raw[l16, byte_off:byte_off + 4].tobytes(), "little")

      def u16_f16_at(l16: int, byte_off: int) -> np.float16:
        return np.frombuffer(raw[l16, byte_off:byte_off + 2].tobytes(), dtype=np.float16)[0]

      for kbx in range(nb):
        base = kbx * 34
        # Reference baseline: for each q32 in 0..3, decode (A0, A1)
        ref_a0 = np.zeros((4, 16, 8), dtype=np.uint32)
        ref_a1 = np.zeros((4, 16, 8), dtype=np.uint32)
        for l16 in range(16):
          w_cur_a = [u32_at(l16, base + 2 + 4 * c) for c in range(4)]
          w_cur_b = [u32_at(l16, base + 18 + 4 * c) for c in range(4)]
          d_h = u16_f16_at(l16, base)
          for q32 in range(4):
            w0 = [w_cur_a[0], w_cur_a[2], w_cur_b[0], w_cur_b[2]][q32]
            w1 = [w_cur_a[1], w_cur_a[3], w_cur_b[1], w_cur_b[3]][q32]
            p0 = [(w_cur_b[3] >> 24), (w_cur_a[1] >> 24), (w_cur_a[3] >> 24), (w_cur_b[1] >> 24)][q32]
            p1 = (w0 >> 24) & 0xFF
            ref_a0[q32, l16] = _nh_put_32_from_128_py(w0, p0, d_h, lut_f16)
            ref_a1[q32, l16] = _nh_put_32_from_128_py(w1, p1, d_h, lut_f16)

        # Half-wave cooperative algorithm (exact match to _tq2_moe_wmma_prefill_src)
        w_cur = np.zeros((2, 16, 4), dtype=np.uint32)
        d_raw_lane = np.zeros((2, 16), dtype=np.uint32)
        for l16 in range(16):
          for c in range(4):
            w_cur[0, l16, c] = u32_at(l16, base + 2 + 4 * c)
            w_cur[1, l16, c] = u32_at(l16, base + 18 + 4 * c)
          d_raw_lane[0, l16] = u32_at(l16, base)
          d_raw_lane[1, l16] = 0

        d_raw = np.array([d_raw_lane[0], d_raw_lane[0]], dtype=np.uint32)  # hi=1 permlanex16(d_val)
        prev_end = np.array([(w_cur[1, :, 3] >> 24), (w_cur[0, :, 3] >> 24)], dtype=np.uint32)

        q32_idx = 0
        for h in range(2):
          # Pass 1: A0/A1 for q32 = 2*h
          hw = np.zeros((2, 16, 8), dtype=np.uint32)
          for hi in (0, 1):
            for l16 in range(16):
              d_h = np.uint16(int(d_raw[hi, l16]) & 0xFFFF).view(np.float16)
              wb_o = int(w_cur[1 - hi, l16, 1])
              pb_o = int(w_cur[1 - hi, l16, 0] >> 24)
              w_me = int(w_cur[hi, l16, 0]) if hi == 0 else wb_o
              p_me = int(prev_end[hi, l16]) if hi == 0 else pb_o
              hw[hi, l16] = _nh_put_32_from_128_py(w_me, p_me, d_h, lut_f16)
          other = np.stack([hw[1], hw[0]], axis=0)
          # if (hi) swap(hw, other)
          a0_hi0, a1_hi0 = hw[0], other[0]
          a0_hi1, a1_hi1 = other[1], hw[1]
          np.testing.assert_array_equal(a0_hi0, ref_a0[q32_idx])
          np.testing.assert_array_equal(a1_hi0, ref_a1[q32_idx])
          np.testing.assert_array_equal(a0_hi1, ref_a0[q32_idx])
          np.testing.assert_array_equal(a1_hi1, ref_a1[q32_idx])
          q32_idx += 1

          # Pass 2: A0/A1 for q32 = 2*h + 1
          hw = np.zeros((2, 16, 8), dtype=np.uint32)
          next_prev_end = np.zeros((2, 16), dtype=np.uint32)
          for hi in (0, 1):
            for l16 in range(16):
              d_h = np.uint16(int(d_raw[hi, l16]) & 0xFFFF).view(np.float16)
              wb_o = int(w_cur[1 - hi, l16, 3])
              pb_o = int(w_cur[1 - hi, l16, 2] >> 24)
              w_me = int(w_cur[hi, l16, 2]) if hi == 0 else wb_o
              p_me = int(w_cur[hi, l16, 1] >> 24) if hi == 0 else pb_o
              hw[hi, l16] = _nh_put_32_from_128_py(w_me, p_me, d_h, lut_f16)
              next_prev_end[hi, l16] = int(w_cur[hi, l16, 3] >> 24)
          prev_end = next_prev_end
          if h == 0:
            w_cur = np.stack([w_cur[1].copy(), w_cur[0].copy()], axis=0)
          other = np.stack([hw[1], hw[0]], axis=0)
          a0_hi0, a1_hi0 = hw[0], other[0]
          a0_hi1, a1_hi1 = other[1], hw[1]
          np.testing.assert_array_equal(a0_hi0, ref_a0[q32_idx])
          np.testing.assert_array_equal(a1_hi0, ref_a1[q32_idx])
          np.testing.assert_array_equal(a0_hi1, ref_a0[q32_idx])
          np.testing.assert_array_equal(a1_hi1, ref_a1[q32_idx])
          q32_idx += 1

  def test_two_pass_scan_sort_tiles_parity(self):
    rng = np.random.default_rng(7)
    for T, n_hist in ((128, 4), (1024, 16), (2048, 32)):
      # Zipf-skewed routing over 512 global experts (local e_start=0..255)
      probs = 1.0 / (np.arange(1, 513, dtype=np.float64) ** 1.15)
      probs /= probs.sum()
      top_idx = np.empty((T, m.TOP_K), dtype=np.int32)
      for t in range(T):
        top_idx[t] = rng.choice(512, size=m.TOP_K, replace=False, p=probs)
      flat = top_idx.reshape(-1)
      chunk = (T * m.TOP_K + n_hist - 1) // n_hist
      block_cnt = np.zeros((n_hist, 256), dtype=np.uint32)
      for b in range(n_hist):
        s0, s1 = b * chunk, min((b + 1) * chunk, T * m.TOP_K)
        sub = flat[s0:s1]
        for v in sub[(sub >= 0) & (sub < 256)]:
          block_cnt[b, v] += 1

      # 3-pass reference
      block_off_ref = np.zeros_like(block_cnt)
      run = np.zeros(256, dtype=np.uint32)
      for b in range(n_hist):
        block_off_ref[b] = run
        run += block_cnt[b]
      c_e_ref = run.copy()
      e_off_ref = np.concatenate([np.zeros(1, dtype=np.uint32), np.cumsum(c_e_ref[:-1], dtype=np.uint32)])
      block_off_ref = block_off_ref + e_off_ref[None, :]

      # 2-pass optimized scan
      run2 = np.zeros(256, dtype=np.uint32)
      for b in range(n_hist):
        run2 += block_cnt[b]
      e_off_opt = np.concatenate([np.zeros(1, dtype=np.uint32), np.cumsum(run2[:-1], dtype=np.uint32)])
      block_off_opt = np.zeros_like(block_cnt)
      cur_off = e_off_opt.copy()
      for b in range(n_hist):
        block_off_opt[b] = cur_off
        cur_off += block_cnt[b]

      np.testing.assert_array_equal(c_e_ref, run2)
      np.testing.assert_array_equal(e_off_ref, e_off_opt)
      np.testing.assert_array_equal(block_off_ref, block_off_opt)

  def test_silu_fast_hw_and_bf16_combine_parity(self):
    # Hardware-accurate SiLU check: exp2(k * x) with k = -log2(e) and 23-bit IEEE rcp approx
    xs = np.concatenate([
      np.array([-100.0, -88.5, -87.9, -10.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 10.0, 87.9, 88.5, 100.0], dtype=np.float32),
      np.random.default_rng(11).normal(0.0, 4.0, size=4096).astype(np.float32),
    ])
    log2e = np.float32(-1.4426950408889634)
    exp_neg = np.exp2(np.clip(log2e * xs, -126.0, 126.0), dtype=np.float32)
    denom = np.float32(1.0) + exp_neg
    fast = np.where(xs > 88.0, xs, np.where(xs < -88.0, np.float32(0.0), xs * (np.float32(1.0) / denom)))
    ref = xs.astype(np.float64) / (1.0 + np.exp(-np.clip(xs.astype(np.float64), -100.0, 100.0)))
    cos = float(np.dot(fast, ref) / (np.linalg.norm(fast) * np.linalg.norm(ref)))
    self.assertGreater(cos, 0.999999)

    # bf16 intermediate dm MoE combine accuracy at T=64 and T=2048
    rng = np.random.default_rng(123)
    for T in (64, 2048):
      n_ent = T * 5
      dm_f32 = rng.normal(0.0, 0.7, size=(n_ent, m.N_EMBD)).astype(np.float32)
      dm_bf16_u16 = _np_f32_to_bf16_u16_rne(dm_f32)
      dm_bf16_f32 = _np_bf16_u16_to_f32(dm_bf16_u16)

      tok_ent_idx = np.where(rng.random((T, m.TOP_K)) < 0.5, rng.integers(0, n_ent, size=(T, m.TOP_K)), -1)
      raw_w = rng.uniform(0.01, 0.25, size=(T, m.TOP_K)).astype(np.float32)
      top_w = raw_w / raw_w.sum(axis=1, keepdims=True)
      shexp_out = rng.normal(0.0, 0.5, size=(T, m.N_EMBD)).astype(np.float32)
      sh_logit = rng.normal(0.0, 1.5, size=(T,)).astype(np.float32)
      shg = (1.0 / (1.0 + np.exp(-sh_logit))).astype(np.float32)[:, None]

      out_ref = np.zeros((T, m.N_EMBD), dtype=np.float32)
      out_bf16 = np.zeros((T, m.N_EMBD), dtype=np.float32)
      for k in range(m.TOP_K):
        idx = tok_ent_idx[:, k]
        valid = idx >= 0
        wk = np.where(valid, top_w[:, k], 0.0)[:, None].astype(np.float32)
        safe_idx = np.maximum(idx, 0)
        out_ref += wk * dm_f32[safe_idx]
        out_bf16 += wk * dm_bf16_f32[safe_idx]
      out_ref += shg * shexp_out
      out_bf16 += shg * shexp_out

      dot = float(np.sum(out_ref.astype(np.float64) * out_bf16.astype(np.float64)))
      norm_r = math.sqrt(float(np.sum(out_ref.astype(np.float64) ** 2)))
      norm_b = math.sqrt(float(np.sum(out_bf16.astype(np.float64) ** 2)))
      cos_cb = dot / (norm_r * norm_b)
      rel_l2 = math.sqrt(float(np.sum((out_ref.astype(np.float64) - out_bf16.astype(np.float64)) ** 2))) / norm_r
      self.assertGreater(cos_cb, 0.9999)
      self.assertLess(rel_l2, 5e-3)


if __name__ == "__main__":
  unittest.main(verbosity=2)

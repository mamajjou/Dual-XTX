"""Offline CPU-only gfx1100 ISA/ELF and TinyGrad Ops.PROGRAM verification for Core & MoE kernels.

Runs 100% offline on CPU without touching /dev/kfd, /dev/dri, or any GPU device.
Compatible with both `python -m unittest -v tests/test_kernels_moe_hc.py` and `pytest`.
"""
from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import Dict, List

# Enforce CPU-only mode before importing TinyGrad tensors
os.environ.setdefault("DEV", "CPU")

from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops, UOp

from flash_next.kernels import (
  EXPERT_BLOB_BYTES,
  HC,
  HC_DIM,
  HC_LR,
  MAX_LDS_BYTES,
  N_EMBD,
  N_EXPERT,
  N_EXPERT_LOCAL,
  N_FF,
  Q8_0_BLOCK_BYTES,
  Q8_1_BLOCK_BYTES,
  SUPPORTED_AMD_RELOCS,
  TOP_K,
  TQ_LUT_I8,
  TQ_LUT_I8_SCALE,
  build_gtt_va_table,
  compile_and_inspect_gfx1100,
  get_gtt_hc_verification_kernels,
  get_q8_linear_verification_kernels,
  get_tq2_moe_verification_kernels,
  gtt_allreduce_bf16,
  gtt_allreduce_q8_pack,
  gtt_allreduce_q8_unpack_add,
  hadamard128_q8_1,
  hc_decode_scratch_floats,
  hc_fused_decode,
  hc_read_prefill,
  hc_write_prefill,
  hip_to_llvm_ir,
  lm_head_q8_argmax,
  lm_head_q8_indexed,
  lm_head_q8_topk,
  make_gtt_alias_uop,
  output_hc_collapse,
  q8_gemv_t,
  q8_wmma_prefill,
  quantize_bf16_to_q8_1,
  quantize_f32_to_q8_1,
  resolve_clang,
  router_topk_group,
  shexp_decode,
  tq2_moe_decode,
  tq2_moe_prefill,
)


def _contains_program_uop(t: Tensor) -> bool:
  """Walk UOp graph to confirm Tensor wraps a valid TinyGrad Ops.PROGRAM call."""
  for u in t.uop.toposort():
    if u.op is Ops.PROGRAM:
      return True
    if u.op is Ops.CALL and len(u.src) > 0 and u.src[0].op is Ops.PROGRAM:
      return True
  return False


class TestCoreAndMoEKernelsOffline(unittest.TestCase):
  """Offline gfx1100 compiler, ISA/ELF, GTT burst, LUT parity, and TinyGrad UOp tests."""

  def test_tq_lut_i8_verbatim_match(self) -> None:
    self.assertEqual(len(TQ_LUT_I8), 2048)
    self.assertAlmostEqual(TQ_LUT_I8_SCALE, 3.984375 / 127.0, places=12)
    ref_path = pathlib.Path("/home/mamajjou/Strata-v0.2.23-kopt/engine/src/kernels/cuda/tq_lut_i8.cuh")
    if ref_path.exists():
      ref_vals = tuple(int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]{4}", ref_path.read_text()))
      self.assertEqual(TQ_LUT_I8, ref_vals, "TQ_LUT_I8 must match Strata tq_lut_i8.cuh verbatim")

  def test_all_kernels_compile_and_inspect_gfx1100(self) -> None:
    suites: List[tuple[str, Dict[str, str]]] = [
      ("gtt_hc", get_gtt_hc_verification_kernels()),
      ("q8_linear", get_q8_linear_verification_kernels()),
      ("tq2_moe", get_tq2_moe_verification_kernels()),
    ]
    rows: List[str] = []
    header = (
      f"{'Module':10s} | {'Kernel':36s} | {'VGPR':>4s} | {'SGPR':>4s} | "
      f"{'LDS':>6s} | {'Spill':>5s} | {'Relocs':>12s} | {'KD@0':>4s} | {'TG':>2s}"
    )
    rows.append("\n" + header)
    rows.append("-" * len(header))

    total = 0
    for mod_name, kernels in suites:
      for kname, src in kernels.items():
        # 1. Verify stripped LLVM IR generation
        ir = hip_to_llvm_ir(src, arch="gfx1100")
        self.assertIn(f"define protected amdgpu_kernel void @{kname}", ir)
        self.assertNotIn("@__hip_cuid_", ir)
        self.assertNotIn("@llvm.compiler.used", ir)

        # 2. Verify AMDGPU ISA + ELF + TinyGrad AMDLLVMCompiler pipeline
        info = compile_and_inspect_gfx1100(src, kname, arch="gfx1100", verify_tinygrad_llvm=True)
        tg = "OK" if info.tinygrad_llvm_ok else "NO"
        rows.append(
          f"{mod_name:10s} | {info.name:36s} | {info.vgprs:4d} | {info.sgprs:4d} | "
          f"{info.lds_bytes:6d} | {info.scratch_bytes:5d} | {str(list(info.reloc_types)):>12s} | "
          f"{str(info.rodata_kd_at_zero):>4s} | {tg:>2s}"
        )
        self.assertEqual(info.scratch_bytes, 0, f"Kernel {kname} spilled {info.scratch_bytes} bytes to scratch!")
        self.assertLessEqual(info.lds_bytes, MAX_LDS_BYTES, f"Kernel {kname} LDS {info.lds_bytes} > {MAX_LDS_BYTES}")
        self.assertTrue(
          set(info.reloc_types) <= SUPPORTED_AMD_RELOCS,
          f"Kernel {kname} emitted unsupported ELF relocs {info.reloc_types} (allowed: {SUPPORTED_AMD_RELOCS})",
        )
        self.assertTrue(info.rodata_kd_at_zero, f"Kernel {kname}.kd is not at offset 0 of .rodata!")
        self.assertTrue(info.tinygrad_llvm_ok, f"Kernel {kname} failed TinyGrad AMDLLVMCompiler!")
        total += 1

    print("\n".join(rows))
    print(f"\nVerified {total} gfx1100 kernels: 0 compile errors, 0 scratch spills, LDS <= 65536, relocs <= {{5,10,11}}.")
    self.assertGreaterEqual(total, 35)

  def test_gtt_kernels_emit_128bit_bursts_and_no_64bit_atomics(self) -> None:
    clang = resolve_clang()
    gtt_ks = get_gtt_hc_verification_kernels()
    moe_ks = get_tq2_moe_verification_kernels()
    targets = {
      "gtt_allreduce_bf16_t16": (gtt_ks["gtt_allreduce_bf16_t16"], True, True),
      "gtt_allreduce_q8_pack_t2048": (gtt_ks["gtt_allreduce_q8_pack_t2048"], True, False),
      "gtt_allreduce_q8_unpack_t2048": (gtt_ks["gtt_allreduce_q8_unpack_t2048"], False, True),
      "hc_fused_decode_t1_ar_bf16": (gtt_ks["hc_fused_decode_t1_ar_bf16"], True, True),
      "tq2_moe_down_combine_t1_sh_gtt": (moe_ks["tq2_moe_down_combine_t1_sh_gtt"], True, False),
    }
    with tempfile.TemporaryDirectory(prefix="flash_next_gtt_isa_") as td:
      td_p = pathlib.Path(td)
      for kname, (src, expect_st128, expect_ld128) in targets.items():
        hp = td_p / f"{kname}.hip"
        sp = td_p / f"{kname}.s"
        hp.write_text(src, encoding="utf-8")
        r = subprocess.run(
          [clang, "-x", "hip", "--offload-device-only", "--offload-arch=gfx1100", "-nogpulib", "-nogpuinc", "-O3", "-S", "-o", str(sp), str(hp)],
          capture_output=True, text=True, check=True,
        )
        asm = sp.read_text(encoding="utf-8")
        # Verify ZERO 64-bit PCIe atomics (critical for X570 x4 NO_ATOMICS_64_BIT!)
        self.assertIsNone(re.search(r"(flat|global)_atomic_\w+_b64", asm), f"Forbidden 64-bit atomic in {kname}!")
        if expect_st128:
          self.assertRegex(asm, r"(flat|global)_store_b128 .*dlc", f"Missing 128-bit dlc store in {kname}")
        if expect_ld128:
          self.assertRegex(asm, r"(flat|global)_load_b128 .*glc dlc", f"Missing 128-bit glc dlc load in {kname}")

  def test_tinygrad_uop_program_graph_construction_cpu(self) -> None:
    """Verify every Python wrapper builds valid Ops.PROGRAM UOp graphs on DEV=CPU without touching GPUs."""
    dev = "CPU"
    mbox_vas = build_gtt_va_table(
      my_data_va=0x100000, peer_data_va=0x200000,
      my_flag_va=0x300000, peer_flag_va=0x400000,
      err_va=0x500000, slot_stride_bytes=1 << 20, flag_stride_u32=256,
      rank=0, device=dev,
    )
    self.assertEqual(mbox_vas.shape, (8,))
    self.assertEqual(mbox_vas.dtype, dtypes.uint64)

    alias_buf = make_gtt_alias_uop(0x100000, 4096, dev, dtypes.uint8)
    self.assertEqual(alias_buf.options.external_ptr, 0x100000)

    tag_buf = Tensor.empty(1, dtype=dtypes.uint32, device=dev)
    err_dev = Tensor.empty(1, dtype=dtypes.uint32, device=dev)

    # --- GTT AllReduce wrappers ---
    x_dec = Tensor.empty(4, N_EMBD, dtype=dtypes.float32, device=dev)
    ar_bf16 = gtt_allreduce_bf16(x_dec, mbox_vas, tag_buf, T=4, N=N_EMBD, call_id=0)
    self.assertEqual(ar_bf16.shape, (4, N_EMBD))
    self.assertTrue(_contains_program_uop(ar_bf16))

    x_pf = Tensor.empty(64, N_EMBD, dtype=dtypes.float32, device=dev)
    tok_pack = gtt_allreduce_q8_pack(x_pf, mbox_vas, tag_buf, T=64, N=N_EMBD, call_id=1, n_blocks=32)
    self.assertTrue(_contains_program_uop(tok_pack))
    ar_q8 = gtt_allreduce_q8_unpack_add(x_pf, mbox_vas, tag_buf, T=64, N=N_EMBD, call_id=1, n_blocks=32)
    self.assertEqual(ar_q8.shape, (64, N_EMBD))
    self.assertTrue(_contains_program_uop(ar_q8))

    # --- HC wrappers (Decode fused + Output collapse + Prefill write/read) ---
    R_dec = Tensor.empty(4, HC, N_EMBD, dtype=dtypes.uint16, device=dev)
    w_norm = Tensor.empty(HC_DIM, dtype=dtypes.float32, device=dev)
    w_down = Tensor.empty(HC_LR * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    w_up = Tensor.empty(HC_DIM * (HC_LR // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    w_inj = Tensor.empty(HC * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    inj_prev = Tensor.empty(4, HC, dtype=dtypes.float32, device=dev)
    hc_scr = Tensor.empty(hc_decode_scratch_floats(4), dtype=dtypes.float32, device=dev)

    r_out, mixed, inj_out, q8_out = hc_fused_decode(
      R_dec, w_norm, w_down, w_up, hc_scr, err_dev, T=4,
      w_inj=w_inj, bo_in=x_dec, inj_prev=inj_prev, mbox_vas=mbox_vas, tag_buf=tag_buf,
      r_bf16=True, emit_q8=True, call_id=3,
    )
    self.assertEqual(r_out.shape, (4, HC, N_EMBD))
    self.assertEqual(mixed.shape, (4, N_EMBD))
    self.assertEqual(inj_out.shape, (4, HC))
    self.assertEqual(q8_out.shape, (4, (N_EMBD // 32) * Q8_1_BLOCK_BYTES))
    self.assertTrue(_contains_program_uop(mixed))

    out_mix, out_q8 = output_hc_collapse(
      R_dec, w_norm, w_down, w_up, T=4,
      scratch=hc_scr, err_dev=err_dev, bo_in=x_dec, inj_prev=inj_prev,
      mbox_vas=mbox_vas, tag_buf=tag_buf, r_bf16=True, emit_q8=True,
    )
    self.assertEqual(out_mix.shape, (4, N_EMBD))
    self.assertEqual(out_q8.shape, (4, (N_EMBD // 32) * Q8_1_BLOCK_BYTES))
    self.assertTrue(_contains_program_uop(out_mix))

    R_pf = Tensor.empty(64, HC, N_EMBD, dtype=dtypes.uint16, device=dev)
    inj_pf = Tensor.empty(64, HC, dtype=dtypes.float32, device=dev)
    R_pf_w = hc_write_prefill(R_pf, x_pf, inj_pf, T=64, r_bf16=True)
    self.assertEqual(R_pf_w.shape, (64, HC, N_EMBD))
    self.assertTrue(_contains_program_uop(R_pf_w))

    pf_mix, pf_inj, pf_q8 = hc_read_prefill(R_pf_w, w_norm, w_down, w_up, T=64, w_inj=w_inj, r_bf16=True, emit_q8=True)
    self.assertEqual(pf_mix.shape, (64, N_EMBD))
    self.assertEqual(pf_inj.shape, (64, HC))
    self.assertEqual(pf_q8.shape, (64, (N_EMBD // 32) * Q8_1_BLOCK_BYTES))
    self.assertTrue(_contains_program_uop(pf_mix))

    # --- Q8 linear & LM head wrappers ---
    q8_f32 = quantize_f32_to_q8_1(x_dec, T=4, K=N_EMBD)
    self.assertEqual(q8_f32.shape, (4, (N_EMBD // 32) * Q8_1_BLOCK_BYTES))
    self.assertTrue(_contains_program_uop(q8_f32))

    x_bf16 = Tensor.empty(4, N_EMBD, dtype=dtypes.uint16, device=dev)
    q8_bf16 = quantize_bf16_to_q8_1(x_bf16, T=4, K=N_EMBD)
    self.assertEqual(q8_bf16.shape, (4, (N_EMBD // 32) * Q8_1_BLOCK_BYTES))
    self.assertTrue(_contains_program_uop(q8_bf16))

    w_lin = Tensor.empty(512 * (N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    y_gemv = q8_gemv_t(w_lin, q8_f32, N=512, K=N_EMBD, T=4, mbox_vas=mbox_vas, tag_buf=tag_buf, call_id=5)
    self.assertEqual(y_gemv.shape, (4, 512))
    self.assertTrue(_contains_program_uop(y_gemv))

    q8_pf = quantize_f32_to_q8_1(x_pf, T=64, K=N_EMBD)
    y_wmma = q8_wmma_prefill(w_lin, q8_pf, N=512, K=N_EMBD, T=64)
    self.assertEqual(y_wmma.shape, (64, 512))
    self.assertTrue(_contains_program_uop(y_wmma))

    w_lm = Tensor.empty(1024 * (N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    tv, ti = lm_head_q8_topk(w_lm, q8_f32, V_local=1024, K=N_EMBD, T=4, v0=0, topk=64, n_chunks=16, mbox_vas=mbox_vas, tag_buf=tag_buf)
    self.assertEqual(tv.shape, (4, 64))
    self.assertEqual(ti.shape, (4, 64))
    self.assertTrue(_contains_program_uop(tv))

    av, ai = lm_head_q8_argmax(w_lm, q8_f32, V_local=1024, K=N_EMBD, T=4, v0=124160, n_chunks=16)
    self.assertEqual(av.shape, (4,))
    self.assertEqual(ai.shape, (4,))
    self.assertTrue(_contains_program_uop(av))

    vids = Tensor.empty(256, dtype=dtypes.int32, device=dev)
    idx_log = lm_head_q8_indexed(w_lm, q8_f32, vids, V_pruned=256, K=N_EMBD, T=4)
    self.assertEqual(idx_log.shape, (4, 256))
    self.assertTrue(_contains_program_uop(idx_log))

    # --- TQ2_T MoE + Router + Shared Expert wrappers (Decode & Prefill) ---
    w_router = Tensor.empty(N_EXPERT, N_EMBD, dtype=dtypes.float32, device=dev)
    w_sh_gate = Tensor.empty(N_EMBD, dtype=dtypes.float32, device=dev)
    route_dec = router_topk_group(x_dec, w_router, T=4, e_start=0, w_sh_gate=w_sh_gate)
    self.assertEqual(route_dec["top_idx"].shape, (4, TOP_K))
    self.assertEqual(route_dec["sh_logit"].shape, (4,))
    self.assertTrue(_contains_program_uop(route_dec["n_groups"]))

    gu_signs = Tensor.empty(N_EMBD, dtype=dtypes.float32, device=dev)
    d_signs = Tensor.empty(N_FF, dtype=dtypes.float32, device=dev)
    xq_had = hadamard128_q8_1(x_dec, T=4, width=N_EMBD, signs=gu_signs)
    self.assertEqual(xq_had.shape, (4, (N_EMBD // 32) * Q8_1_BLOCK_BYTES))
    self.assertTrue(_contains_program_uop(xq_had))

    w_sh_gu = Tensor.empty(320 * (N_EMBD // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    w_sh_dn = Tensor.empty(N_EMBD * (320 // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device=dev)
    sh_out = shexp_decode(q8_f32, w_sh_gu, w_sh_gu, w_sh_dn, T=4, n_ff_local=320, sh_logit=route_dec["sh_logit"])
    self.assertEqual(sh_out.shape, (4, N_EMBD))
    self.assertTrue(_contains_program_uop(sh_out))

    # Tiny symbolic expert buffer (CPU-only graph test never executes memory loads)
    w_exp_sym = Tensor.empty(EXPERT_BLOB_BYTES, dtype=dtypes.uint8, device=dev)
    moe_dec = tq2_moe_decode(
      x_dec, w_exp_sym, route_dec, T=4,
      gu_signs=gu_signs, d_signs=d_signs, shexp_out=sh_out, sh_logit=route_dec["sh_logit"],
      mbox_vas=mbox_vas, tag_buf=tag_buf, call_id=7,
    )
    self.assertEqual(moe_dec.shape, (4, N_EMBD))
    self.assertTrue(_contains_program_uop(moe_dec))

    route_pf = router_topk_group(x_pf, w_router, T=64, e_start=256, w_sh_gate=w_sh_gate)
    self.assertEqual(route_pf["tok_ent_idx"].shape, (64, TOP_K))
    self.assertTrue(_contains_program_uop(route_pf["tiles"]))

    moe_pf = tq2_moe_prefill(
      x_pf, w_exp_sym, route_pf, T=64,
      gu_signs=gu_signs, d_signs=d_signs, shexp_out=x_pf, sh_logit=route_pf["sh_logit"],
      persistent_wgs=192,
    )
    self.assertEqual(moe_pf.shape, (64, N_EMBD))
    self.assertTrue(_contains_program_uop(moe_pf))


if __name__ == "__main__":
  unittest.main(verbosity=2)

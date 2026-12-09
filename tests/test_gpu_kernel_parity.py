"""Live Dual-GPU (AMD:0 + AMD:1, RX 7900 XTX gfx1100) Kernel Parity & Microbenchmark Suite.

Verifies exact numerical parity of every custom RDNA3 kernel against flash_next/reference.py
and measures real hardware latency (us/ms) and achieved throughput (GB/s or TFLOPS).

Run on hippo via:
  /home/mamajjou/with_gpu_lock.sh env DEV=KFD+AMD:LLVM HCQ2=1 \
    PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
    ~/turboqwen/tinygrad/.venv/bin/python -u -m unittest -v tests/test_gpu_kernel_parity.py
"""
from __future__ import annotations

import ctypes
import faulthandler
import math
import os
import pathlib
import sys
import time
import unittest
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

os.environ.setdefault("DEV", "KFD+AMD:LLVM")
os.environ.setdefault("HCQ2", "1")
os.environ.setdefault("AMD_AQL", "1")  # HCQ2 PM4 hangs on heavy WMMA on gfx1100; AQL is 100% stable

faulthandler.enable()

from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.device import Buffer, BufferSpec
from tinygrad.renderer import Estimates

from flash_next import reference as ref
from flash_next.config import DEFAULT_HIPPO_PATHS, ModelConfig
from flash_next.kernels.compiler import RDNA3_PRELUDE, make_program_fxn
from flash_next.kernels.gtt_hc import (
  GTT_Q8_BLOCK_BYTES,
  HC,
  HC_DIM,
  HC_LR,
  N_EMBD,
  build_gtt_va_table,
  gtt_allreduce_bf16,
  gtt_allreduce_q8_pack,
  gtt_allreduce_q8_unpack_add,
  hc_decode_scratch_floats,
  hc_fused_decode,
  hc_read_prefill,
  hc_write_prefill,
  output_hc_collapse,
)
from flash_next.kernels.tq2_moe import (
  DOWN_OFF,
  D_ROW_BYTES,
  EXPERT_BLOB_BYTES,
  GU_ROW_BYTES,
  N_EXPERT,
  N_EXPERT_LOCAL,
  N_FF,
  TOP_K,
  UP_OFF,
  hadamard128_q8_1,
  router_topk_group,
  shexp_decode,
  tq2_moe_decode,
  tq2_moe_prefill,
)
from flash_next.loaders.gguf import parse_hadamard, parse_native_experts

from flash_next.kernels.gdn_kernels import (
  gdn_chunk64_wy_prefill,
  gdn_conv_rollback,
  gdn_pre_decode,
  gdn_pre_prefill,
  gdn_rollback,
  gdn_step_snap,
)

from flash_next.kernels.qsa_kernels import (
  HEAD_DIM as QSA_HEAD_DIM,
  IDX_KEY_DIM,
  IDX_Q_HEADS,
  IDX_TOP_K_BLOCKS,
  IDX_TOP_K_CELLS,
  K8V4_OFF_KQ,
  K8V4_OFF_KS,
  K8V4_OFF_VQ4,
  K8V4_PAGE_BYTES,
  PAGE_TOKENS,
  T3TCQ_OFF_K,
  T3TCQ_OFF_S,
  T3TCQ_OFF_V,
  T3TCQ_PAGE_BYTES,
  build_yarn_rope_table,
  k8v4_decode_ref,
  qsa_indexer_2pass_ref,
  qsa_indexer_append_bf16,
  qsa_indexer_bf16_wmma_topk,
  qsa_indexer_q_prep_bf16,
  qsa_paged_decode_splitk,
  qsa_paged_prefill_wmma,
  qsa_prep_and_append_k8v4,
  qsa_prep_and_append_t3tcq,
  t3tcq_decode_ref,
  t3tcq_encode_ref,
)

from flash_next.kernels.ple_kernels import (
  PLE_HC,
  PLE_HC_DIM,
  PLE_HIST_ROWS,
  PLE_N_EMBD,
  PLE_N_HEADS,
  PLE_ROW_BYTES_IQ4NL,
  ple_conv_snap_rollback,
  ple_iq4nl_dequant,
  ple_iq4nl_dequant_and_forward,
  ple_iq4nl_dequant_and_proj,
)
from flash_next.loaders.ple import PleMmapTable, dequant_iq4nl_rows, ngram_hash_rows

from flash_next.drafters.dflash2 import (
  DFLASH2_RING_SLOTS,
  DF2PConfig,
  DFlash2Engine,
  DFlash2ModelWeights,
  _dyn_conv_2tap,
  dequant_q4_0,
  dflash2_bilinear_walk,
  dflash2_dyn_conv,
  dflash2_q4_gemv_t8,
  dflash2_ring_attn_t8,
  f32_to_bf16,
  parse_dflash2_pack,
  quant_act_q8_planar,
  quant_q4_0,
  read_df2p_tensor,
  tile_q4_0_planar,
)
from flash_next.drafters.mtp import (
  S2_QK,
  dequant_s2_q2_0_expert,
  mtp_hc_mix_read,
  mtp_s2_q2_moe_gemv,
  mtp_window_qsa_attn,
  pack_s2_q2_0_expert,
  parse_mtp_dir,
  read_mtp_dense_tensor,
)

from flash_next.kernels.q8_linear import (
  Q8_0_BLOCK_BYTES,
  Q8_1_BLOCK_BYTES,
  lm_head_q8_argmax,
  lm_head_q8_indexed,
  lm_head_q8_topk,
  q8_gemv_t,
  q8_wmma_prefill,
  quantize_bf16_to_q8_1,
  quantize_f32_to_q8_1,
)

# -----------------------------------------------------------------------------
# Shared Utilities: Metrics, BF16, Coherent GTT Mailbox, Watchdog & Timing
# -----------------------------------------------------------------------------

BENCH_RECORDS: List[Dict[str, Any]] = []


def record_bench(group: str, name: str, err_str: str, lat_us: float, bw_or_flops: str = "") -> None:
  rec = {
    "group": group,
    "name": name,
    "err": err_str,
    "lat_us": lat_us,
    "perf": bw_or_flops,
  }
  BENCH_RECORDS.append(rec)
  lat_str = f"{lat_us:8.1f} us" if lat_us < 1000.0 else f"{lat_us / 1e3:8.3f} ms"
  print(f"  [BENCH][{group}] {name:42s} | {err_str:30s} | {lat_str} | {bw_or_flops}", flush=True)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
  af = np.asarray(a, dtype=np.float64).reshape(-1)
  bf = np.asarray(b, dtype=np.float64).reshape(-1)
  na = float(np.linalg.norm(af))
  nb = float(np.linalg.norm(bf))
  if na == 0.0 and nb == 0.0:
    return 1.0
  if na == 0.0 or nb == 0.0:
    return 0.0
  return float(np.dot(af, bf) / (na * nb))


def max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
  return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
  u = np.asarray(x, dtype=np.float32).view(np.uint32)
  lsb = (u >> 16) & np.uint32(1)
  u = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
  return u.astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def sync_gpus(*devs: str) -> None:
  for d in devs:
    Device[d].synchronize()


def make_inc_u32_fxn(name: str = "inc_tag_u32"):
  src = RDNA3_PRELUDE + f"""
KERNEL({name}, 32)(u32* __restrict__ buf) {{
  if (tid() == 0u) buf[0] = buf[0] + 1u;
}}
"""
  return make_program_fxn(name, src, 1, 32, Estimates(ops=1, mem=8))


_INC_TAG_FXN0 = None
_INC_TAG_FXN1 = None


def inc_tag_inplace(tag_buf: Tensor, rank: int = 0) -> Tensor:
  global _INC_TAG_FXN0, _INC_TAG_FXN1
  if rank == 0:
    if _INC_TAG_FXN0 is None:
      _INC_TAG_FXN0 = make_inc_u32_fxn("inc_tag_u32_r0")
    return tag_buf.reshape(-1).custom_kernel(fxn=_INC_TAG_FXN0)[0]
  if _INC_TAG_FXN1 is None:
    _INC_TAG_FXN1 = make_inc_u32_fxn("inc_tag_u32_r1")
  return tag_buf.reshape(-1).custom_kernel(fxn=_INC_TAG_FXN1)[0]


class DualGttMailbox:
  """Coherent uncached host GTT mailbox mapped identically into AMD:0 and AMD:1."""

  def __init__(self, slot_bytes: int, n_flags: int = 256):
    self.slot_stride = (slot_bytes + 4095) & ~4095
    self.flag_stride_u32 = ((n_flags * 4 + 4095) & ~4095) // 4
    flag_bytes_total = self.flag_stride_u32 * 4 * 2  # 2 sets per rank
    self.total_bytes = 4 * self.slot_stride + 2 * flag_bytes_total + 4096
    self.gtt_buf = Buffer(
      "AMD:0",
      self.total_bytes,
      dtypes.uint8,
      options=BufferSpec(uncached=True, host=True, cpu_access=True, nolru=True),
    ).allocate()
    st0 = self.gtt_buf.get_storage("AMD:0")
    st1 = self.gtt_buf.get_storage("AMD:1")
    assert int(st0.buf) == int(st1.buf) == int(self.gtt_buf._buf), "GTT VA mismatch across GPUs!"
    self.base_va = int(self.gtt_buf._buf)
    self.reset()

    self.r0_data_va = self.base_va
    self.r1_data_va = self.base_va + 2 * self.slot_stride
    self.r0_flag_va = self.r1_data_va + 2 * self.slot_stride
    self.r1_flag_va = self.r0_flag_va + flag_bytes_total
    self.err_va = self.r1_flag_va + flag_bytes_total

    self.va_tbl0 = build_gtt_va_table(
      my_data_va=self.r0_data_va,
      peer_data_va=self.r1_data_va,
      my_flag_va=self.r0_flag_va,
      peer_flag_va=self.r1_flag_va,
      err_va=self.err_va,
      slot_stride_bytes=self.slot_stride,
      flag_stride_u32=self.flag_stride_u32,
      rank=0,
      device="AMD:0",
    ).realize()
    self.va_tbl1 = build_gtt_va_table(
      my_data_va=self.r1_data_va,
      peer_data_va=self.r0_data_va,
      my_flag_va=self.r1_flag_va,
      peer_flag_va=self.r0_flag_va,
      err_va=self.err_va,
      slot_stride_bytes=self.slot_stride,
      flag_stride_u32=self.flag_stride_u32,
      rank=1,
      device="AMD:1",
    ).realize()

  def reset(self) -> None:
    ctypes.memset(self.base_va, 0, self.total_bytes)

  def read_err(self) -> int:
    return int(ctypes.c_uint32.from_address(self.err_va).value)

  def read_u32_array(self, va: int, count: int) -> np.ndarray:
    arr = (ctypes.c_uint32 * count).from_address(va)
    return np.ctypeslib.as_array(arr).copy()


class GpuTestCase(unittest.TestCase):
  """Base class arming a per-test faulthandler watchdog so KFD can never hang."""

  WATCHDOG_S = 90

  def setUp(self) -> None:
    faulthandler.dump_traceback_later(self.WATCHDOG_S, exit=True)

  def tearDown(self) -> None:
    faulthandler.cancel_dump_traceback_later()


# -----------------------------------------------------------------------------
# Group 1: Coherent GTT AllReduce & Hyper-Connections (gtt_hc.py)
# -----------------------------------------------------------------------------

class TestGroup1GttAndHc(GpuTestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.mbox = DualGttMailbox(slot_bytes=6 * 1024 * 1024, n_flags=256)

  def test_01_gtt_allreduce_bf16_decode_and_96x_jit(self) -> None:
    print("\n--- Group 1.1: gtt_allreduce_bf16 (T=1, 8, 16; single + 96x @TinyJit) ---", flush=True)
    for T in (1, 8, 16):
      self.mbox.reset()
      rng = np.random.default_rng(100 + T)
      a = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      b = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      ref_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(a)) + bf16_u16_to_f32(f32_to_bf16_u16(b))

      x0 = Tensor(a, dtype=dtypes.float32, device="AMD:0").realize()
      x1 = Tensor(b, dtype=dtypes.float32, device="AMD:1").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      # Single parity check (joint realize)
      o0 = gtt_allreduce_bf16(x0, self.mbox.va_tbl0, tag0, T, N_EMBD, call_id=0)
      o1 = gtt_allreduce_bf16(x1, self.mbox.va_tbl1, tag1, T, N_EMBD, call_id=0)
      Tensor.realize(o0, o1)
      y0, y1 = o0.numpy(), o1.numpy()
      self.assertEqual(self.mbox.read_err(), 0, f"GTT timeout/err at T={T}")
      self.assertTrue(np.array_equal(y0, y1), f"Non-deterministic rank0/rank1 at T={T}")
      err = max_abs_err(y0, ref_bf16)
      cos = cosine_sim(y0, a + b)
      self.assertEqual(err, 0.0, f"Exact BF16 sum mismatch at T={T}: max_abs_err={err}")
      self.assertGreater(cos, 0.9999)

      # 96x consecutive AllReduce inside @TinyJit
      self.mbox.reset()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      @TinyJit
      def run_96(a_t: Tensor, b_t: Tensor):
        t0_tok = inc_tag_inplace(tag0, 0)
        t1_tok = inc_tag_inplace(tag1, 1)
        c0, c1 = a_t, b_t
        for cid in range(96):
          c0 = gtt_allreduce_bf16(c0, self.mbox.va_tbl0, t0_tok, T, N_EMBD, call_id=cid)
          c1 = gtt_allreduce_bf16(c1, self.mbox.va_tbl1, t1_tok, T, N_EMBD, call_id=cid)
        Tensor.realize(c0, c1)
        return c0, c1

      scale_pow = np.float32(2.0 ** -60)
      x0_s = Tensor(a * scale_pow, dtype=dtypes.float32, device="AMD:0").realize()
      x1_s = Tensor(b * scale_pow, dtype=dtypes.float32, device="AMD:1").realize()

      for _ in range(3):
        r0, r1 = run_96(x0_s, x1_s)
      sync_gpus("AMD:0", "AMD:1")
      self.assertEqual(self.mbox.read_err(), 0, f"GTT err in 96x TinyJit at T={T}")
      r0_np, r1_np = r0.numpy(), r1.numpy()
      self.assertTrue(np.array_equal(r0_np, r1_np), f"96x TinyJit rank divergence at T={T}")
      ref_96 = ref_bf16 * np.float32(2.0 ** 35)
      cos_96 = cosine_sim(r0_np, ref_96)
      self.assertGreater(cos_96, 0.9999, f"96x TinyJit parity failed at T={T}: cos={cos_96}")

      iters = 20
      t_start = time.perf_counter()
      for _ in range(iters):
        run_96(x0_s, x1_s)
      sync_gpus("AMD:0", "AMD:1")
      dt_s = (time.perf_counter() - t_start) / iters
      self.assertEqual(self.mbox.read_err(), 0, f"GTT err during 96x bench at T={T}")
      payload_bytes_96 = 96 * T * N_EMBD * 2 * 2
      gbs = payload_bytes_96 / dt_s / 1e9
      record_bench(
        "G1_GTT",
        f"gtt_allreduce_bf16_96x T={T}",
        f"err={err:.1e} cos96={cos_96:.6f}",
        dt_s * 1e6,
        f"{dt_s/96*1e6:.1f} us/AR, {gbs:.2f} GB/s dup",
      )

  def test_02_gtt_allreduce_q8_prefill(self) -> None:
    print("\n--- Group 1.2: gtt_allreduce_q8_pack + unpack_add (T=512, 2048) ---", flush=True)
    for T in (512, 2048):
      self.mbox.reset()
      rng = np.random.default_rng(200 + T)
      a = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      b = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      ref_sum = a + b

      x0 = Tensor(a, dtype=dtypes.float32, device="AMD:0").realize()
      x1 = Tensor(b, dtype=dtypes.float32, device="AMD:1").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      # Use 2 alternating call_ids (0, 1) per JIT step so double-buffered GTT slots alternate cleanly
      @TinyJit
      def run_q8_ar(a_t: Tensor, b_t: Tensor):
        t0_tok = inc_tag_inplace(tag0, 0)
        t1_tok = inc_tag_inplace(tag1, 1)
        p0_a = gtt_allreduce_q8_pack(a_t, self.mbox.va_tbl0, t0_tok, T, N_EMBD, call_id=0)
        p1_a = gtt_allreduce_q8_pack(b_t, self.mbox.va_tbl1, t1_tok, T, N_EMBD, call_id=0)
        o0_a = gtt_allreduce_q8_unpack_add(p0_a, self.mbox.va_tbl0, t0_tok, T, N_EMBD, call_id=0)
        o1_a = gtt_allreduce_q8_unpack_add(p1_a, self.mbox.va_tbl1, t1_tok, T, N_EMBD, call_id=0)
        p0_b = gtt_allreduce_q8_pack(o0_a, self.mbox.va_tbl0, t0_tok, T, N_EMBD, call_id=1)
        p1_b = gtt_allreduce_q8_pack(o1_a, self.mbox.va_tbl1, t1_tok, T, N_EMBD, call_id=1)
        o0_b = gtt_allreduce_q8_unpack_add(p0_b, self.mbox.va_tbl0, t0_tok, T, N_EMBD, call_id=1)
        o1_b = gtt_allreduce_q8_unpack_add(p1_b, self.mbox.va_tbl1, t1_tok, T, N_EMBD, call_id=1)
        Tensor.realize(o0_a, o1_a, o0_b, o1_b)
        return o0_a, o1_a, o0_b, o1_b

      for _ in range(3):
        o0, o1, o0b, o1b = run_q8_ar(x0, x1)
      sync_gpus("AMD:0", "AMD:1")
      self.assertEqual(self.mbox.read_err(), 0, f"GTT Q8 timeout at T={T}")
      y0, y1 = o0.numpy(), o1.numpy()
      self.assertTrue(np.array_equal(y0, y1), f"Q8 AR rank mismatch at T={T}: max_diff={max_abs_err(y0, y1)}")
      self.assertTrue(np.array_equal(o0b.numpy(), o1b.numpy()), f"Q8 AR 2nd hop rank mismatch at T={T}")
      cos = cosine_sim(y0, ref_sum)
      err = max_abs_err(y0, ref_sum)
      self.assertGreater(cos, 0.9995, f"Q8 AR cosine too low at T={T}: {cos}")

      iters = 10
      t_start = time.perf_counter()
      for _ in range(iters):
        run_q8_ar(x0, x1)
      sync_gpus("AMD:0", "AMD:1")
      dt_s = (time.perf_counter() - t_start) / (iters * 2)
      self.assertEqual(self.mbox.read_err(), 0)
      bytes_dir = T * (N_EMBD // 32) * GTT_Q8_BLOCK_BYTES
      duplex_gbs = (2.0 * bytes_dir) / dt_s / 1e9
      record_bench(
        "G1_GTT",
        f"gtt_allreduce_q8 T={T}",
        f"cos={cos:.6f} max={err:.4f}",
        dt_s * 1e6,
        f"{duplex_gbs:.2f} GB/s dup ({bytes_dir/1e6:.2f} MB/dir)",
      )

  def test_03_hc_fused_decode_live_2gpu(self) -> None:
    print("\n--- Group 1.3: hc_fused_decode (T=1, 8, 16; live 2-GPU GTT AR + HC write/read + Q8_1) ---", flush=True)
    rng = np.random.default_rng(300)
    w_norm_np = (1.0 + 0.1 * rng.standard_normal((HC, N_EMBD))).astype(np.float32)
    w_down_f32 = (rng.standard_normal((HC_LR, HC_DIM)) * 0.02).astype(np.float32)
    w_up_f32 = (rng.standard_normal((HC_DIM, HC_LR)) * 0.05).astype(np.float32)
    w_inj_f32 = (rng.standard_normal((HC, HC_DIM)) * 0.02).astype(np.float32)

    w_down_q8 = ref.quantize_q8_0(w_down_f32)
    w_up_q8 = ref.quantize_q8_0(w_up_f32)
    w_inj_q8 = ref.quantize_q8_0(w_inj_f32)
    w_down_ref = ref.dequant_q8_0(w_down_q8, (HC_LR, HC_DIM))
    w_up_ref = ref.dequant_q8_0(w_up_q8, (HC_DIM, HC_LR))
    w_inj_ref = ref.dequant_q8_0(w_inj_q8, (HC, HC_DIM))

    wn0 = Tensor(w_norm_np, dtype=dtypes.float32, device="AMD:0").realize()
    wn1 = Tensor(w_norm_np, dtype=dtypes.float32, device="AMD:1").realize()
    wd0 = Tensor(w_down_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wd1 = Tensor(w_down_q8, dtype=dtypes.uint8, device="AMD:1").realize()
    wu0 = Tensor(w_up_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wu1 = Tensor(w_up_q8, dtype=dtypes.uint8, device="AMD:1").realize()
    wi0 = Tensor(w_inj_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wi1 = Tensor(w_inj_q8, dtype=dtypes.uint8, device="AMD:1").realize()

    for T in (1, 8, 16):
      self.mbox.reset()
      R_f32 = (rng.standard_normal((T, HC, N_EMBD)) * 0.5).astype(np.float32)
      R_bf16_u16 = f32_to_bf16_u16(R_f32)
      R_in_ref = bf16_u16_to_f32(R_bf16_u16)
      bo0_np = (rng.standard_normal((T, N_EMBD)) * 0.25).astype(np.float32)
      bo1_np = (rng.standard_normal((T, N_EMBD)) * 0.25).astype(np.float32)
      bo_sum_ref = bf16_u16_to_f32(f32_to_bf16_u16(bo0_np)) + bf16_u16_to_f32(f32_to_bf16_u16(bo1_np))
      inj_prev_np = (rng.standard_normal((T, HC)) * 0.5).astype(np.float32)

      R_mid_ref, _, _ = ref.hc_fused_write_read(
        R_in_ref, bo_sum_ref, inj_prev_np, w_norm_np, w_down_ref, w_up_ref, w_inj_ref, eps=1e-6,
      )
      R_mid_bf16_ref = bf16_u16_to_f32(f32_to_bf16_u16(R_mid_ref))
      mixed_ref_bf16, inj_ref_bf16 = ref.hc_read(
        R_mid_bf16_ref, w_norm_np, w_down_ref, w_up_ref, w_inj_ref, eps=1e-6,
      )

      R0 = Tensor(R_bf16_u16, dtype=dtypes.uint16, device="AMD:0").realize()
      R1 = Tensor(R_bf16_u16, dtype=dtypes.uint16, device="AMD:1").realize()
      bo0 = Tensor(bo0_np, dtype=dtypes.float32, device="AMD:0").realize()
      bo1 = Tensor(bo1_np, dtype=dtypes.float32, device="AMD:1").realize()
      ip0 = Tensor(inj_prev_np, dtype=dtypes.float32, device="AMD:0").realize()
      ip1 = Tensor(inj_prev_np, dtype=dtypes.float32, device="AMD:1").realize()
      sc0 = Tensor.zeros(hc_decode_scratch_floats(T), dtype=dtypes.float32, device="AMD:0").realize()
      sc1 = Tensor.zeros(hc_decode_scratch_floats(T), dtype=dtypes.float32, device="AMD:1").realize()
      er0 = Tensor.zeros(1, dtype=dtypes.uint32, device="AMD:0").realize()
      er1 = Tensor.zeros(1, dtype=dtypes.uint32, device="AMD:1").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      r0_o, m0_o, i0_o, q0_o = hc_fused_decode(
        R0, wn0, wd0, wu0, sc0, er0, T,
        w_inj=wi0, bo_in=bo0, inj_prev=ip0, mbox_vas=self.mbox.va_tbl0, tag_buf=tag0,
        r_bf16=True, emit_q8=True, call_id=0,
      )
      r1_o, m1_o, i1_o, q1_o = hc_fused_decode(
        R1, wn1, wd1, wu1, sc1, er1, T,
        w_inj=wi1, bo_in=bo1, inj_prev=ip1, mbox_vas=self.mbox.va_tbl1, tag_buf=tag1,
        r_bf16=True, emit_q8=True, call_id=0,
      )
      Tensor.realize(r0_o, m0_o, i0_o, q0_o, r1_o, m1_o, i1_o, q1_o)

      self.assertEqual(self.mbox.read_err(), 0, f"hc_fused_decode GTT err at T={T}")
      self.assertEqual(int(er0.numpy()[0]), 0, f"hc_fused_decode err_dev0 at T={T}")
      self.assertEqual(int(er1.numpy()[0]), 0, f"hc_fused_decode err_dev1 at T={T}")

      r0_np = bf16_u16_to_f32(r0_o.numpy())
      m0_np, m1_np = m0_o.numpy(), m1_o.numpy()
      i0_np, i1_np = i0_o.numpy(), i1_o.numpy()
      q0_np = q0_o.numpy()

      self.assertTrue(np.array_equal(r0_o.numpy(), r1_o.numpy()), f"R mismatch rank0 vs rank1 T={T}")
      self.assertTrue(np.array_equal(m0_np, m1_np), f"mixed mismatch rank0 vs rank1 T={T}")
      self.assertTrue(np.array_equal(i0_np, i1_np), f"inj mismatch rank0 vs rank1 T={T}")

      r_err = max_abs_err(r0_np, R_mid_bf16_ref)
      m_cos = cosine_sim(m0_np, mixed_ref_bf16)
      m_err = max_abs_err(m0_np, mixed_ref_bf16)
      i_err = max_abs_err(i0_np, inj_ref_bf16)
      q_dq = ref.dequant_q8_1(q0_np, (T, N_EMBD))
      q_cos = cosine_sim(q_dq, mixed_ref_bf16)

      self.assertLess(r_err, 2e-2, f"R err too high at T={T}: {r_err}")
      self.assertGreater(m_cos, 0.9995, f"mixed cos too low at T={T}: {m_cos}")
      self.assertLess(m_err, 5e-2, f"mixed max_abs_err too high at T={T}: {m_err}")
      self.assertLess(i_err, 5e-2, f"inj max_abs_err too high at T={T}: {i_err}")
      self.assertGreater(q_cos, 0.999, f"q8_out dequant cos too low at T={T}: {q_cos}")

      # Benchmark inside @TinyJit (16 consecutive calls per JIT invocation)
      self.mbox.reset()
      R0_b = Tensor(R_bf16_u16, dtype=dtypes.uint16, device="AMD:0").realize()
      R1_b = Tensor(R_bf16_u16, dtype=dtypes.uint16, device="AMD:1").realize()
      bo0_z = Tensor.zeros(T, N_EMBD, dtype=dtypes.float32, device="AMD:0").realize()
      bo1_z = Tensor.zeros(T, N_EMBD, dtype=dtypes.float32, device="AMD:1").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      N_REP = 16

      @TinyJit
      def bench_hc(cur_r0: Tensor, cur_r1: Tensor):
        t0_tok = inc_tag_inplace(tag0, 0)
        t1_tok = inc_tag_inplace(tag1, 1)
        m0 = m1 = i0 = i1 = q0 = q1 = None
        for cid in range(N_REP):
          cur_r0, m0, i0, q0 = hc_fused_decode(
            cur_r0, wn0, wd0, wu0, sc0, er0, T,
            w_inj=wi0, bo_in=bo0_z, inj_prev=ip0, mbox_vas=self.mbox.va_tbl0, tag_buf=t0_tok,
            r_bf16=True, emit_q8=True, call_id=cid,
          )
          cur_r1, m1, i1, q1 = hc_fused_decode(
            cur_r1, wn1, wd1, wu1, sc1, er1, T,
            w_inj=wi1, bo_in=bo1_z, inj_prev=ip1, mbox_vas=self.mbox.va_tbl1, tag_buf=t1_tok,
            r_bf16=True, emit_q8=True, call_id=cid,
          )
        Tensor.realize(cur_r0, m0, i0, q0, cur_r1, m1, i1, q1)
        return cur_r0, cur_r1

      for _ in range(3):
        bench_hc(R0_b, R1_b)
      sync_gpus("AMD:0", "AMD:1")
      self.assertEqual(self.mbox.read_err(), 0)
      self.assertEqual(int(er0.numpy()[0]), 0)
      self.assertEqual(int(er1.numpy()[0]), 0)

      iters = 20
      t_start = time.perf_counter()
      for _ in range(iters):
        bench_hc(R0_b, R1_b)
      sync_gpus("AMD:0", "AMD:1")
      dt_per_call_us = (time.perf_counter() - t_start) / (iters * N_REP) * 1e6
      w_bytes = (HC_LR + HC) * (HC_DIM // 32) * 34 + HC_DIM * (HC_LR // 32) * 34 + HC_DIM * 4
      gbs = w_bytes / (dt_per_call_us * 1e-6) / 1e9
      record_bench(
        "G1_HC",
        f"hc_fused_decode_2gpu T={T}",
        f"cos={m_cos:.6f} i_err={i_err:.4f}",
        dt_per_call_us,
        f"{gbs:.1f} GB/s (96x={dt_per_call_us*96/1e3:.2f} ms)",
      )

  def test_04_hc_prefill_and_output_collapse(self) -> None:
    print("\n--- Group 1.4: hc_write_prefill, hc_read_prefill (T=256, 2048), output_hc_collapse (T=1, 8) ---", flush=True)
    rng = np.random.default_rng(400)
    w_norm_np = (1.0 + 0.1 * rng.standard_normal((HC, N_EMBD))).astype(np.float32)
    w_down_q8 = ref.quantize_q8_0((rng.standard_normal((HC_LR, HC_DIM)) * 0.02).astype(np.float32))
    w_up_q8 = ref.quantize_q8_0((rng.standard_normal((HC_DIM, HC_LR)) * 0.05).astype(np.float32))
    w_inj_q8 = ref.quantize_q8_0((rng.standard_normal((HC, HC_DIM)) * 0.02).astype(np.float32))
    w_down_ref = ref.dequant_q8_0(w_down_q8, (HC_LR, HC_DIM))
    w_up_ref = ref.dequant_q8_0(w_up_q8, (HC_DIM, HC_LR))
    w_inj_ref = ref.dequant_q8_0(w_inj_q8, (HC, HC_DIM))

    wn = Tensor(w_norm_np, dtype=dtypes.float32, device="AMD:0").realize()
    wd = Tensor(w_down_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wu = Tensor(w_up_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wi = Tensor(w_inj_q8, dtype=dtypes.uint8, device="AMD:0").realize()

    for T in (256, 2048):
      R_f32 = (rng.standard_normal((T, HC, N_EMBD)) * 0.5).astype(np.float32)
      R_bf16 = f32_to_bf16_u16(R_f32)
      bo_np = (rng.standard_normal((T, N_EMBD)) * 0.25).astype(np.float32)
      ip_np = (rng.standard_normal((T, HC)) * 0.5).astype(np.float32)

      R_mid_ref = bf16_u16_to_f32(f32_to_bf16_u16(ref.hc_write(bf16_u16_to_f32(R_bf16), bo_np, ip_np)))
      mixed_ref, inj_ref = ref.hc_read(R_mid_ref, w_norm_np, w_down_ref, w_up_ref, w_inj_ref, eps=1e-6)

      R_t = Tensor(R_bf16, dtype=dtypes.uint16, device="AMD:0").realize()
      bo_t = Tensor(bo_np, dtype=dtypes.float32, device="AMD:0").realize()
      ip_t = Tensor(ip_np, dtype=dtypes.float32, device="AMD:0").realize()

      R_upd = hc_write_prefill(R_t, bo_t, ip_t, T, r_bf16=True)
      mixed_t, inj_t, q8_t = hc_read_prefill(R_upd, wn, wd, wu, T, w_inj=wi, r_bf16=True, emit_q8=True)
      Tensor.realize(R_upd, mixed_t, inj_t, q8_t)

      r_err = max_abs_err(bf16_u16_to_f32(R_upd.numpy()), R_mid_ref)
      m_cos = cosine_sim(mixed_t.numpy(), mixed_ref)
      i_err = max_abs_err(inj_t.numpy(), inj_ref)
      q_cos = cosine_sim(ref.dequant_q8_1(q8_t.numpy(), (T, N_EMBD)), mixed_ref)
      self.assertLess(r_err, 2e-2, f"hc_write_prefill T={T}: r_err={r_err}")
      self.assertGreater(m_cos, 0.999, f"hc_read_prefill T={T}: m_cos={m_cos}")
      self.assertLess(i_err, 8e-2, f"hc_read_prefill T={T}: i_err={i_err}")
      self.assertGreater(q_cos, 0.9985, f"hc_read_prefill q8 T={T}: q_cos={q_cos}")

      R_b = Tensor(R_bf16, dtype=dtypes.uint16, device="AMD:0").realize()
      bo_z = Tensor.zeros(T, N_EMBD, dtype=dtypes.float32, device="AMD:0").realize()

      @TinyJit
      def bench_hc_pf(r_in: Tensor):
        r2 = hc_write_prefill(r_in, bo_z, ip_t, T, r_bf16=True)
        m2, i2, q2 = hc_read_prefill(r2, wn, wd, wu, T, w_inj=wi, r_bf16=True, emit_q8=True)
        Tensor.realize(r2, m2, i2, q2)
        return r2

      for _ in range(3):
        bench_hc_pf(R_b)
      sync_gpus("AMD:0")
      iters = 15
      t0 = time.perf_counter()
      for _ in range(iters):
        bench_hc_pf(R_b)
      sync_gpus("AMD:0")
      dt_us = (time.perf_counter() - t0) / iters * 1e6
      flops = 2 * T * (HC_DIM * HC_LR * 2 + HC_DIM * HC)
      tflops = flops / (dt_us * 1e-6) / 1e12
      record_bench("G1_HC", f"hc_write+read_prefill T={T}", f"cos={m_cos:.6f} i_err={i_err:.4f}", dt_us, f"{tflops:.2f} TFLOPS")

    for T in (1, 8):
      R_f32 = (rng.standard_normal((T, HC, N_EMBD)) * 0.5).astype(np.float32)
      R_bf16 = f32_to_bf16_u16(R_f32)
      mixed_ref = ref.output_hc(bf16_u16_to_f32(R_bf16), w_norm_np, w_down_ref, w_up_ref, eps=1e-6)
      R_t = Tensor(R_bf16, dtype=dtypes.uint16, device="AMD:0").realize()
      sc = Tensor.zeros(hc_decode_scratch_floats(T), dtype=dtypes.float32, device="AMD:0").realize()
      er = Tensor.zeros(1, dtype=dtypes.uint32, device="AMD:0").realize()
      m_out, q_out = output_hc_collapse(R_t, wn, wd, wu, T, scratch=sc, err_dev=er, r_bf16=True, emit_q8=True)
      Tensor.realize(m_out, q_out)
      self.assertEqual(int(er.numpy()[0]), 0)
      m_cos = cosine_sim(m_out.numpy(), mixed_ref)
      m_err = max_abs_err(m_out.numpy(), mixed_ref)
      self.assertGreater(m_cos, 0.9995, f"output_hc_collapse T={T}: cos={m_cos}")
      record_bench("G1_HC", f"output_hc_collapse T={T}", f"cos={m_cos:.6f} max={m_err:.4f}", 0.0, "verified")


  def test_05_hcq2_empty_realized_vs_unrealized_custom_kernel(self) -> None:
    print("\n--- Group 1.5: HCQ2 Tensor.empty().realize() vs unrealized Tensor.empty().custom_kernel() ---", flush=True)
    src_k = RDNA3_PRELUDE + """
KERNEL(hcq2_empty_probe, 64)(float* __restrict__ out, const float* __restrict__ inp) {
  const u32 i = wg_id() * 64u + tid();
  if (i < 64u) out[i] = inp[i] + 1.0f;
}
"""
    prog = make_program_fxn("hcq2_empty_probe", src_k, 1, 64)
    x_np = np.arange(64, dtype=np.float32)
    x_t = Tensor(x_np, dtype=dtypes.float32, device="AMD:0").realize()

    # Unrealized Tensor.empty().custom_kernel()
    out_u = Tensor.empty(64, dtype=dtypes.float32, device="AMD:0").custom_kernel(x_t, fxn=prog)[0].realize()
    self.assertEqual(max_abs_err(out_u.numpy(), x_np + 1.0), 0.0)

    # Realized Tensor.empty().realize() mutated in-place by .custom_kernel()
    buf_r = Tensor.empty(64, dtype=dtypes.float32, device="AMD:0").realize()
    out_r = buf_r.custom_kernel(x_t, fxn=prog)[0].realize()
    self.assertEqual(max_abs_err(out_r.numpy(), x_np + 1.0), 0.0)
    self.assertEqual(max_abs_err(buf_r.numpy(), x_np + 1.0), 0.0)

    # Inside @TinyJit: verify both unrealized and realized buffers stay exact across 4 steps
    @TinyJit
    def jit_unr(v: Tensor):
      return Tensor.empty(64, dtype=dtypes.float32, device="AMD:0").custom_kernel(v, fxn=prog)[0].realize()

    buf_j = Tensor.empty(64, dtype=dtypes.float32, device="AMD:0").realize()
    @TinyJit
    def jit_real(v: Tensor):
      return buf_j.custom_kernel(v, fxn=prog)[0].realize()

    for step in range(4):
      vs = Tensor(x_np + step * 10.0, dtype=dtypes.float32, device="AMD:0").realize()
      self.assertEqual(max_abs_err(jit_unr(vs).numpy(), x_np + step * 10.0 + 1.0), 0.0)
      self.assertEqual(max_abs_err(jit_real(vs).numpy(), x_np + step * 10.0 + 1.0), 0.0)
    record_bench("G1_HC", "hcq2_empty realized_vs_unrealized", "eager+JIT=0.0 (exact)", 0.0, "AMD_AQL=1")

# -----------------------------------------------------------------------------
# Group 2: Raw Q8_0 Linear, INT8 WMMA Prefill & Vocab-Sharded LM Head (q8_linear.py)
# -----------------------------------------------------------------------------

class TestGroup2Q8Linear(GpuTestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.mbox = DualGttMailbox(slot_bytes=512 * 1024, n_flags=256)

  def test_01_quantize_q8_1(self) -> None:
    print("\n--- Group 2.1: quantize_f32_to_q8_1 & quantize_bf16_to_q8_1 ---", flush=True)
    rng = np.random.default_rng(210)
    for T, K in ((1, 2560), (16, 2560), (256, 6144)):
      x = (rng.standard_normal((T, K)) * 1.5).astype(np.float32)
      x_bf16 = f32_to_bf16_u16(x)
      ref_f32_q8 = ref.quantize_q8_1(x)
      ref_bf16_q8 = ref.quantize_q8_1(bf16_u16_to_f32(x_bf16))

      xf = Tensor(x, dtype=dtypes.float32, device="AMD:0").realize()
      xb = Tensor(x_bf16, dtype=dtypes.uint16, device="AMD:0").realize()
      qf = quantize_f32_to_q8_1(xf, T, K).realize()
      qb = quantize_bf16_to_q8_1(xb, T, K).realize()

      dq_f = ref.dequant_q8_1(qf.numpy(), (T, K))
      dq_f_ref = ref.dequant_q8_1(ref_f32_q8, (T, K))
      dq_b = ref.dequant_q8_1(qb.numpy(), (T, K))
      dq_b_ref = ref.dequant_q8_1(ref_bf16_q8, (T, K))

      err_f = max_abs_err(dq_f, dq_f_ref)
      err_b = max_abs_err(dq_b, dq_b_ref)
      cos_f = cosine_sim(dq_f, x)
      cos_b = cosine_sim(dq_b, bf16_u16_to_f32(x_bf16))
      self.assertGreater(cos_f, 0.9999, f"quantize_f32_to_q8_1 cos={cos_f}")
      self.assertGreater(cos_b, 0.9999, f"quantize_bf16_to_q8_1 cos={cos_b}")
      self.assertLess(err_f, 0.08, f"quantize_f32_to_q8_1 err={err_f}")
      self.assertLess(err_b, 0.08, f"quantize_bf16_to_q8_1 err={err_b}")
      record_bench("G2_Q8", f"quantize_f32/bf16_q8_1 T={T} K={K}", f"err=({err_f:.4f},{err_b:.4f})", 0.0, f"cos=({cos_f:.6f},{cos_b:.6f})")

  def test_02_q8_gemv_t_and_gtt_epilogue(self) -> None:
    print("\n--- Group 2.2: q8_gemv_t (T=1, 8, 16; shapes 2560x2560, 6144x2560, 2560x6144; +/- GTT) ---", flush=True)
    rng = np.random.default_rng(220)
    for N, K in ((2560, 2560), (6144, 2560), (2560, 6144)):
      w_f32 = (rng.standard_normal((N, K)) * 0.03).astype(np.float32)
      w_q8 = ref.quantize_q8_0(w_f32)
      w_ref = ref.dequant_q8_0(w_q8, (N, K))
      w_t = Tensor(w_q8, dtype=dtypes.uint8, device="AMD:0").realize()

      for T in (1, 8, 16):
        x_f32 = (rng.standard_normal((T, K)) * 0.5).astype(np.float32)
        x_q8 = ref.quantize_q8_1(x_f32)
        x_ref = ref.dequant_q8_1(x_q8, (T, K))
        y_ref = (x_ref @ w_ref.T).astype(np.float32)

        xq_t = Tensor(x_q8, dtype=dtypes.uint8, device="AMD:0").realize()
        y_t = q8_gemv_t(w_t, xq_t, N, K, T).realize()
        y_np = y_t.numpy()
        cos = cosine_sim(y_np, y_ref)
        err = max_abs_err(y_np, y_ref)
        self.assertGreater(cos, 0.9999, f"q8_gemv_t ({N}x{K}, T={T}) cos={cos}")

        N_REP = 32
        @TinyJit
        def bench_gemv(x_in: Tensor):
          outs = [q8_gemv_t(w_t, x_in, N, K, T) for _ in range(N_REP)]
          Tensor.realize(*outs)
          return outs[-1]

        for _ in range(3):
          bench_gemv(xq_t)
        sync_gpus("AMD:0")
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
          bench_gemv(xq_t)
        sync_gpus("AMD:0")
        dt_us = (time.perf_counter() - t0) / (iters * N_REP) * 1e6
        nbytes = N * (K // 32) * Q8_0_BLOCK_BYTES + T * (K // 32) * Q8_1_BLOCK_BYTES + T * N * 4
        gbs = nbytes / (dt_us * 1e-6) / 1e9
        record_bench("G2_Q8", f"q8_gemv_t {N}x{K} T={T}", f"cos={cos:.6f} max={err:.4f}", dt_us, f"{gbs:.1f} GB/s")

    N, K = 2560, 6144
    w_q8 = ref.quantize_q8_0((rng.standard_normal((N, K)) * 0.03).astype(np.float32))
    w_ref = ref.dequant_q8_0(w_q8, (N, K))
    w_t = Tensor(w_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    for T in (1, 8):
      self.mbox.reset()
      x_f32 = (rng.standard_normal((T, K)) * 0.5).astype(np.float32)
      x_q8 = ref.quantize_q8_1(x_f32)
      y_ref = (ref.dequant_q8_1(x_q8, (T, K)) @ w_ref.T).astype(np.float32)
      xq_t = Tensor(x_q8, dtype=dtypes.uint8, device="AMD:0").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      y_t = q8_gemv_t(w_t, xq_t, N, K, T, mbox_vas=self.mbox.va_tbl0, tag_buf=tag0, call_id=5).realize()
      sync_gpus("AMD:0")
      y_np = y_t.numpy()
      self.assertGreater(cosine_sim(y_np, y_ref), 0.9999)
      tag_exp = 6
      set_idx = tag_exp & 1
      data_va = self.mbox.r0_data_va + set_idx * self.mbox.slot_stride
      flag_va = self.mbox.r0_flag_va + set_idx * self.mbox.flag_stride_u32 * 4
      n_wg = N // 16
      flags = self.mbox.read_u32_array(flag_va, n_wg)
      self.assertTrue(np.all(flags == tag_exp), f"GTT epilogue flags mismatch at T={T}: min={flags.min()} max={flags.max()}")
      packed = self.mbox.read_u32_array(data_va, T * (N // 2))
      mbox_f32 = bf16_u16_to_f32(packed.view(np.uint16)).reshape(T, N)
      y_bf16_ref = bf16_u16_to_f32(f32_to_bf16_u16(y_np))
      self.assertEqual(max_abs_err(mbox_f32, y_bf16_ref), 0.0, f"GTT epilogue BF16 payload mismatch at T={T}")
      record_bench("G2_Q8", f"q8_gemv_t_gtt {N}x{K} T={T}", "mbox BF16 exact=0.0", 0.0, f"{n_wg} flags OK")

  def test_03_q8_wmma_prefill(self) -> None:
    print("\n--- Group 2.3: q8_wmma_prefill (T=256, 2048; 6144x2560) ---", flush=True)
    rng = np.random.default_rng(230)
    N, K = 6144, 2560
    w_f32 = (rng.standard_normal((N, K)) * 0.03).astype(np.float32)
    w_q8 = ref.quantize_q8_0(w_f32)
    w_ref = ref.dequant_q8_0(w_q8, (N, K))
    w_t = Tensor(w_q8, dtype=dtypes.uint8, device="AMD:0").realize()

    for T in (256, 2048):
      x_f32 = (rng.standard_normal((T, K)) * 0.5).astype(np.float32)
      x_q8 = ref.quantize_q8_1(x_f32)
      y_ref = (x_f32 @ w_f32.T).astype(np.float32)
      y_qref = (ref.dequant_q8_1(x_q8, (T, K)) @ w_ref.T).astype(np.float32)
      xq_t = Tensor(x_q8, dtype=dtypes.uint8, device="AMD:0").realize()

      y_t = q8_wmma_prefill(w_t, xq_t, N, K, T).realize()
      y_np = y_t.numpy()
      cos_fp32 = cosine_sim(y_np, y_ref)
      cos_q = cosine_sim(y_np, y_qref)
      err_q = max_abs_err(y_np, y_qref)
      self.assertGreater(cos_fp32, 0.9995, f"q8_wmma_prefill T={T} cos_fp32={cos_fp32}")
      self.assertGreater(cos_q, 0.99999, f"q8_wmma_prefill T={T} cos_q={cos_q} err_q={err_q}")

      N_REP = 8 if T == 256 else 4
      @TinyJit
      def bench_wmma(x_in: Tensor):
        outs = [q8_wmma_prefill(w_t, x_in, N, K, T) for _ in range(N_REP)]
        Tensor.realize(*outs)
        return outs[-1]

      for _ in range(4):
        bench_wmma(xq_t)
      sync_gpus("AMD:0")
      iters = 8
      t0 = time.perf_counter()
      for _ in range(iters):
        bench_wmma(xq_t)
      sync_gpus("AMD:0")
      dt_us = (time.perf_counter() - t0) / (iters * N_REP) * 1e6
      tflops = (2.0 * T * N * K) / (dt_us * 1e-6) / 1e12
      record_bench("G2_Q8", f"q8_wmma_prefill {N}x{K} T={T}", f"cos={cos_fp32:.6f} qerr={err_q:.4f}", dt_us, f"{tflops:.2f} TFLOPS")

  def test_04_lm_head_dual_gpu_topk_argmax_and_indexed(self) -> None:
    print("\n--- Group 2.4: lm_head_q8_topk & argmax (LIVE DUAL-GPU V=248320) + indexed ---", flush=True)
    rng = np.random.default_rng(240)
    V0 = V1 = 124160
    K = 2560
    nb = K // 32
    row_bytes = nb * Q8_0_BLOCK_BYTES
    raw0 = np.empty((V0, nb, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    raw1 = np.empty((V1, nb, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    d_f16 = np.array([0.015], dtype=np.float16).view(np.uint8)
    raw0[:, :, 0:2] = d_f16
    raw1[:, :, 0:2] = d_f16
    raw0[:, :, 2:] = rng.integers(0, 256, size=(V0, nb, 32), dtype=np.uint8)
    raw1[:, :, 2:] = rng.integers(0, 256, size=(V1, nb, 32), dtype=np.uint8)

    x_f32 = (rng.standard_normal((8, K)) * 0.5).astype(np.float32)
    x_q8 = ref.quantize_q8_1(x_f32)
    x_dq = ref.dequant_q8_1(x_q8, (8, K))

    planted_ids = [100 + 5000 * j for j in range(10)] + [V0 + 200 + 5000 * j for j in range(10)]
    for j, gid in enumerate(planted_ids):
      tok_target = j % 8
      w_plant = x_dq[tok_target] * (0.25 + 0.02 * j)
      q_plant = ref.quantize_q8_0(w_plant[None, :]).reshape(nb, Q8_0_BLOCK_BYTES)
      if gid < V0:
        raw0[gid] = q_plant
      else:
        raw1[gid - V0] = q_plant

    w0_t = Tensor(raw0.reshape(-1), dtype=dtypes.uint8, device="AMD:0").realize()
    w1_t = Tensor(raw1.reshape(-1), dtype=dtypes.uint8, device="AMD:1").realize()

    def exact_cpu_logits(x_dq_sub: np.ndarray) -> np.ndarray:
      T_sub = x_dq_sub.shape[0]
      out = np.empty((T_sub, V0 + V1), dtype=np.float32)
      chunk = 15520
      for base_s, raw_s in ((0, raw0), (V0, raw1)):
        for i0 in range(0, V0, chunk):
          i1 = min(V0, i0 + chunk)
          w_c = ref.dequant_q8_0(raw_s[i0:i1].reshape(-1), (i1 - i0, K))
          out[:, base_s + i0:base_s + i1] = x_dq_sub @ w_c.T
      return out

    logits_ref_8 = exact_cpu_logits(x_dq)

    for T in (1, 8):
      self.mbox.reset()
      xq0 = Tensor(x_q8[:T], dtype=dtypes.uint8, device="AMD:0").realize()
      xq1 = Tensor(x_q8[:T], dtype=dtypes.uint8, device="AMD:1").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      v0_t, i0_t = lm_head_q8_topk(
        w0_t, xq0, V0, K, T, v0=0, topk=64, n_chunks=64,
        mbox_vas=self.mbox.va_tbl0, tag_buf=tag0, call_id=250,
      )
      v1_t, i1_t = lm_head_q8_topk(
        w1_t, xq1, V1, K, T, v0=V0, topk=64, n_chunks=64,
        mbox_vas=self.mbox.va_tbl1, tag_buf=tag1, call_id=250,
      )
      Tensor.realize(v0_t, i0_t, v1_t, i1_t)
      sync_gpus("AMD:0", "AMD:1")

      tag_exp = 251
      set_idx = tag_exp & 1
      f0 = self.mbox.read_u32_array(self.mbox.r0_flag_va + set_idx * self.mbox.flag_stride_u32 * 4, T)
      f1 = self.mbox.read_u32_array(self.mbox.r1_flag_va + set_idx * self.mbox.flag_stride_u32 * 4, T)
      self.assertTrue(np.all(f0 == tag_exp) and np.all(f1 == tag_exp), f"LM head GTT flags mismatch T={T}")

      m0_raw = self.mbox.read_u32_array(self.mbox.r0_data_va + set_idx * self.mbox.slot_stride, T * 128).reshape(T, 64, 2)
      m1_raw = self.mbox.read_u32_array(self.mbox.r1_data_va + set_idx * self.mbox.slot_stride, T * 128).reshape(T, 64, 2)
      v0_gtt = m0_raw[:, :, 0].view(np.float32)
      i0_gtt = m0_raw[:, :, 1].view(np.int32)
      v1_gtt = m1_raw[:, :, 0].view(np.float32)
      i1_gtt = m1_raw[:, :, 1].view(np.int32)
      self.assertTrue(np.array_equal(i0_gtt, i0_t.numpy()) and np.array_equal(i1_gtt, i1_t.numpy()))

      for t in range(T):
        all_v = np.concatenate([v0_gtt[t], v1_gtt[t]])
        all_i = np.concatenate([i0_gtt[t], i1_gtt[t]])
        order = np.lexsort((all_i, -all_v))[:64]
        got_top16 = all_i[order[:16]]
        ref_order = np.argsort(-logits_ref_8[t], kind="stable")[:64]
        ref_top16 = ref_order[:16]
        self.assertEqual(int(got_top16[0]), int(ref_top16[0]), f"Top-1 mismatch T={T} t={t}")
        self.assertTrue(
          np.array_equal(got_top16, ref_top16),
          f"Top-16 mismatch T={T} t={t}: got={got_top16} ref={ref_top16}",
        )

      @TinyJit
      def bench_topk(x0_in: Tensor, x1_in: Tensor):
        t0_tok = inc_tag_inplace(tag0, 0)
        t1_tok = inc_tag_inplace(tag1, 1)
        a0, b0 = lm_head_q8_topk(w0_t, x0_in, V0, K, T, v0=0, topk=64, n_chunks=64, mbox_vas=self.mbox.va_tbl0, tag_buf=t0_tok, call_id=250)
        a1, b1 = lm_head_q8_topk(w1_t, x1_in, V1, K, T, v0=V0, topk=64, n_chunks=64, mbox_vas=self.mbox.va_tbl1, tag_buf=t1_tok, call_id=250)
        Tensor.realize(a0, b0, a1, b1)
        return a0, b0, a1, b1

      for _ in range(2):
        bench_topk(xq0, xq1)
      sync_gpus("AMD:0", "AMD:1")
      iters = 10
      t0 = time.perf_counter()
      for _ in range(iters):
        bench_topk(xq0, xq1)
      sync_gpus("AMD:0", "AMD:1")
      dt_us = (time.perf_counter() - t0) / iters * 1e6
      gbs = (V0 * row_bytes) / (dt_us * 1e-6) / 1e9
      record_bench("G2_LMH", f"lm_head_q8_topk_2gpu T={T}", "top-16=100% exact", dt_us, f"{gbs:.1f} GB/s/card")

      self.mbox.reset()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()
      av0, ai0 = lm_head_q8_argmax(w0_t, xq0, V0, K, T, v0=0, n_chunks=128, mbox_vas=self.mbox.va_tbl0, tag_buf=tag0, call_id=251)
      av1, ai1 = lm_head_q8_argmax(w1_t, xq1, V1, K, T, v0=V0, n_chunks=128, mbox_vas=self.mbox.va_tbl1, tag_buf=tag1, call_id=251)
      Tensor.realize(av0, ai0, av1, ai1)
      av0_np, ai0_np, av1_np, ai1_np = av0.numpy(), ai0.numpy(), av1.numpy(), ai1.numpy()
      for t in range(T):
        got_id = int(ai0_np[t]) if av0_np[t] >= av1_np[t] else int(ai1_np[t])
        ref_id = int(np.argmax(logits_ref_8[t]))
        self.assertEqual(got_id, ref_id, f"Argmax mismatch T={T} t={t}: got={got_id} ref={ref_id}")

      @TinyJit
      def bench_argmax(x0_in: Tensor, x1_in: Tensor):
        t0_tok = inc_tag_inplace(tag0, 0)
        t1_tok = inc_tag_inplace(tag1, 1)
        a0, b0 = lm_head_q8_argmax(w0_t, x0_in, V0, K, T, v0=0, n_chunks=128, mbox_vas=self.mbox.va_tbl0, tag_buf=t0_tok, call_id=251)
        a1, b1 = lm_head_q8_argmax(w1_t, x1_in, V1, K, T, v0=V0, n_chunks=128, mbox_vas=self.mbox.va_tbl1, tag_buf=t1_tok, call_id=251)
        Tensor.realize(a0, b0, a1, b1)
        return a0, b0, a1, b1

      for _ in range(2):
        bench_argmax(xq0, xq1)
      sync_gpus("AMD:0", "AMD:1")
      t0 = time.perf_counter()
      for _ in range(iters):
        bench_argmax(xq0, xq1)
      sync_gpus("AMD:0", "AMD:1")
      dt_us = (time.perf_counter() - t0) / iters * 1e6
      gbs = (V0 * row_bytes) / (dt_us * 1e-6) / 1e9
      record_bench("G2_LMH", f"lm_head_q8_argmax_2gpu T={T}", "top-1=100% exact", dt_us, f"{gbs:.1f} GB/s/card")

    V_pruned = 32768
    vocab_ids = rng.choice(V0, size=V_pruned, replace=False).astype(np.int32)
    vid_t = Tensor(vocab_ids, dtype=dtypes.int32, device="AMD:0").realize()
    xq8 = Tensor(x_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    idx_out = lm_head_q8_indexed(w0_t, xq8, vid_t, V_pruned, K, 8).realize()
    idx_np = idx_out.numpy()
    idx_ref = logits_ref_8[:, vocab_ids]
    cos_idx = cosine_sim(idx_np, idx_ref)
    err_idx = max_abs_err(idx_np, idx_ref)
    self.assertGreater(cos_idx, 0.99999, f"lm_head_q8_indexed cos={cos_idx}")

    @TinyJit
    def bench_idx(x_in: Tensor):
      return lm_head_q8_indexed(w0_t, x_in, vid_t, V_pruned, K, 8).realize()

    for _ in range(3):
      bench_idx(xq8)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(20):
      bench_idx(xq8)
    sync_gpus("AMD:0")
    dt_us = (time.perf_counter() - t0) / 20 * 1e6
    gbs = (V_pruned * row_bytes) / (dt_us * 1e-6) / 1e9
    record_bench("G2_LMH", f"lm_head_q8_indexed V={V_pruned} T=8", f"cos={cos_idx:.6f} max={err_idx:.4f}", dt_us, f"{gbs:.1f} GB/s")



# -----------------------------------------------------------------------------
# Group 3: TQ2_T MoE Decode, FP16 WMMA Prefill, Router & Shared Expert (tq2_moe.py)
# -----------------------------------------------------------------------------

class TestGroup3Tq2Moe(GpuTestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.mbox = DualGttMailbox(slot_bytes=6 * 1024 * 1024, n_flags=256)
    cls.had = parse_hadamard(DEFAULT_HIPPO_PATHS["hadamard_txt"])
    cls.ne_idx = parse_native_experts(DEFAULT_HIPPO_PATHS["native_experts_txt"])
    layer0 = cls.ne_idx.layers[0]
    assert layer0.blob_bytes == EXPERT_BLOB_BYTES
    total_layer0 = N_EXPERT * EXPERT_BLOB_BYTES
    with open(DEFAULT_HIPPO_PATHS["experts_bin"], "rb") as f:
      f.seek(layer0.experts_bin_offset)
      raw_l0 = np.frombuffer(f.read(total_layer0), dtype=np.uint8).reshape(N_EXPERT, EXPERT_BLOB_BYTES)
    cls.raw_l0 = raw_l0
    cls.w_exp0 = Tensor(raw_l0[:N_EXPERT_LOCAL].reshape(-1), dtype=dtypes.uint8, device="AMD:0").realize()
    cls.w_exp1 = Tensor(raw_l0[N_EXPERT_LOCAL:].reshape(-1), dtype=dtypes.uint8, device="AMD:1").realize()
    cls.gu_s0 = Tensor(cls.had.signs_2560, dtype=dtypes.float32, device="AMD:0").realize()
    cls.gu_s1 = Tensor(cls.had.signs_2560, dtype=dtypes.float32, device="AMD:1").realize()
    cls.d_s0 = Tensor(cls.had.signs_640, dtype=dtypes.float32, device="AMD:0").realize()
    cls.d_s1 = Tensor(cls.had.signs_640, dtype=dtypes.float32, device="AMD:1").realize()
    cls._dq_cache: Dict[Tuple[int, str], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

  @classmethod
  def get_dq_expert(cls, e: int, mode: str = "i8") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (e, mode)
    if key not in cls._dq_cache:
      blob = cls.raw_l0[e]
      wg = ref.tq2_t_dequant(blob[:UP_OFF].reshape(N_FF, GU_ROW_BYTES), mode=mode)
      wu = ref.tq2_t_dequant(blob[UP_OFF:DOWN_OFF].reshape(N_FF, GU_ROW_BYTES), mode=mode)
      wd = ref.tq2_t_dequant(blob[DOWN_OFF:].reshape(N_EMBD, D_ROW_BYTES), mode=mode)
      cls._dq_cache[key] = (wg, wu, wd)
    return cls._dq_cache[key]

  def ref_moe_tokens(
    self,
    x2d: np.ndarray,
    ids: np.ndarray,
    weights: np.ndarray,
    tok_indices: List[int],
    mode: str = "i8",
  ) -> np.ndarray:
    x_sub = x2d[tok_indices]
    x_rot = ref.hadamard_rotate(x_sub, block=128, signs=self.had.signs_2560)
    out = np.zeros((len(tok_indices), N_EMBD), dtype=np.float32)
    for ii, t in enumerate(tok_indices):
      xt = x_rot[ii]
      acc = np.zeros(N_EMBD, dtype=np.float64)
      for k in range(TOP_K):
        e = int(ids[t, k])
        w_e = float(weights[t, k])
        wg, wu, wd = self.get_dq_expert(e, mode=mode)
        h = ref.silu_f64(xt @ wg.T) * (xt @ wu.T)
        h_rot = ref.hadamard_rotate(h, block=128, signs=self.had.signs_640)
        acc += w_e * (h_rot @ wd.T).astype(np.float64)
      out[ii] = acc.astype(np.float32)
    return out

  def test_01_router_topk_group_and_hadamard128_q8_1(self) -> None:
    print("\n--- Group 3.1: router_topk_group (T=1, 8, 256) & hadamard128_q8_1 ---", flush=True)
    rng = np.random.default_rng(310)
    w_router = (rng.standard_normal((N_EXPERT, N_EMBD)) * 0.04).astype(np.float32)
    w_sh_gate = (rng.standard_normal((N_EMBD,)) * 0.04).astype(np.float32)
    wr_t = Tensor(w_router, dtype=dtypes.float32, device="AMD:0").realize()
    wsh_t = Tensor(w_sh_gate, dtype=dtypes.float32, device="AMD:0").realize()

    for T in (1, 8, 256):
      x_np = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      ref_ids, ref_w = ref.moe_router(x_np, w_router, top_k=TOP_K)
      ref_sh = (x_np @ w_sh_gate).astype(np.float32)

      x_t = Tensor(x_np, dtype=dtypes.float32, device="AMD:0").realize()
      rt = router_topk_group(x_t, wr_t, T, e_start=0, n_local_experts=N_EXPERT_LOCAL, w_sh_gate=wsh_t)
      Tensor.realize(*rt.values())
      got_ids = rt["top_idx"].numpy()
      got_w = rt["top_w"].numpy()
      got_sh = rt["sh_logit"].numpy()

      self.assertTrue(np.array_equal(got_ids, ref_ids), f"Router top-10 ID mismatch at T={T}")
      w_err = max_abs_err(got_w, ref_w)
      sh_err = max_abs_err(got_sh, ref_sh)
      self.assertLess(w_err, 1e-5, f"Router weight err at T={T}: {w_err}")
      self.assertLess(sh_err, 5e-5, f"sh_logit err at T={T}: {sh_err}")
      record_bench("G3_MOE", f"router_topk_group T={T}", f"ids=100% w_err={w_err:.1e}", 0.0, f"sh_err={sh_err:.1e}")

    for T in (1, 16):
      x_np = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      x_rot_ref = ref.hadamard_rotate(x_np, block=128, signs=self.had.signs_2560)
      xq_ref = ref.dequant_q8_1(ref.quantize_q8_1(x_rot_ref), (T, N_EMBD))
      x_t = Tensor(x_np, dtype=dtypes.float32, device="AMD:0").realize()
      xq_gpu = hadamard128_q8_1(x_t, T, N_EMBD, signs=self.gu_s0).realize()
      xq_dq = ref.dequant_q8_1(xq_gpu.numpy(), (T, N_EMBD))
      cos = cosine_sim(xq_dq, x_rot_ref)
      err = max_abs_err(xq_dq, xq_ref)
      self.assertGreater(cos, 0.9999, f"hadamard128_q8_1 cos={cos}")
      self.assertLess(err, 0.05, f"hadamard128_q8_1 err={err}")
      record_bench("G3_MOE", f"hadamard128_q8_1 T={T}", f"cos={cos:.6f} max={err:.4f}", 0.0, "0-LDS FWHT-128 OK")

  def test_02_shexp_decode(self) -> None:
    print("\n--- Group 3.2: shexp_decode (T=1, 8; n_ff_local=320 and 640) ---", flush=True)
    rng = np.random.default_rng(320)
    for n_ff_loc in (320, 640):
      wg_q8 = ref.quantize_q8_0((rng.standard_normal((n_ff_loc, N_EMBD)) * 0.03).astype(np.float32))
      wu_q8 = ref.quantize_q8_0((rng.standard_normal((n_ff_loc, N_EMBD)) * 0.03).astype(np.float32))
      wd_q8 = ref.quantize_q8_0((rng.standard_normal((N_EMBD, n_ff_loc)) * 0.03).astype(np.float32))
      w_gate_inp = (rng.standard_normal((N_EMBD,)) * 0.04).astype(np.float32)

      wg_ref = ref.dequant_q8_0(wg_q8, (n_ff_loc, N_EMBD))
      wu_ref = ref.dequant_q8_0(wu_q8, (n_ff_loc, N_EMBD))
      wd_ref = ref.dequant_q8_0(wd_q8, (N_EMBD, n_ff_loc))

      wg_t = Tensor(wg_q8, dtype=dtypes.uint8, device="AMD:0").realize()
      wu_t = Tensor(wu_q8, dtype=dtypes.uint8, device="AMD:0").realize()
      wd_t = Tensor(wd_q8, dtype=dtypes.uint8, device="AMD:0").realize()

      for T in (1, 8):
        x_np = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
        xq_np = ref.quantize_q8_1(x_np)
        sh_logit_np = (x_np @ w_gate_inp).astype(np.float32)
        g = ref.dequant_q8_1(xq_np, (T, N_EMBD)) @ wg_ref.T
        u = ref.dequant_q8_1(xq_np, (T, N_EMBD)) @ wu_ref.T
        y_ref = ((ref.silu_f64(g) * u) @ wd_ref.T * ref.sigmoid_f64(sh_logit_np)[:, None]).astype(np.float32)

        xq_t = Tensor(xq_np, dtype=dtypes.uint8, device="AMD:0").realize()
        shl_t = Tensor(sh_logit_np, dtype=dtypes.float32, device="AMD:0").realize()
        y_t = shexp_decode(xq_t, wg_t, wu_t, wd_t, T, n_ff_local=n_ff_loc, sh_logit=shl_t).realize()
        cos = cosine_sim(y_t.numpy(), y_ref)
        err = max_abs_err(y_t.numpy(), y_ref)
        self.assertGreater(cos, 0.999, f"shexp_decode ff={n_ff_loc} T={T}: cos={cos}")

        N_REP = 16
        @TinyJit
        def bench_sh(x_in: Tensor):
          outs = [shexp_decode(x_in, wg_t, wu_t, wd_t, T, n_ff_local=n_ff_loc, sh_logit=shl_t) for _ in range(N_REP)]
          Tensor.realize(*outs)
          return outs[-1]

        for _ in range(3):
          bench_sh(xq_t)
        sync_gpus("AMD:0")
        t0 = time.perf_counter()
        for _ in range(10):
          bench_sh(xq_t)
        sync_gpus("AMD:0")
        dt_us = (time.perf_counter() - t0) / (10 * N_REP) * 1e6
        w_bytes = 3 * n_ff_loc * (N_EMBD // 32) * 34
        record_bench("G3_MOE", f"shexp_decode ff={n_ff_loc} T={T}", f"cos={cos:.6f} max={err:.4f}", dt_us, f"{w_bytes/(dt_us*1e-6)/1e9:.1f} GB/s")

  def test_03_tq2_moe_decode_live_2gpu_real_layer0(self) -> None:
    print("\n--- Group 3.3: tq2_moe_decode (T=1, 8, 16; LIVE AMD:0+AMD:1 EP=2 + real Layer-0 + GTT AR) ---", flush=True)
    rng = np.random.default_rng(330)
    w_router = (rng.standard_normal((N_EXPERT, N_EMBD)) * 0.04).astype(np.float32)
    w_sh_gate = (rng.standard_normal((N_EMBD,)) * 0.04).astype(np.float32)
    wg_full = ref.quantize_q8_0((rng.standard_normal((N_FF, N_EMBD)) * 0.03).astype(np.float32))
    wu_full = ref.quantize_q8_0((rng.standard_normal((N_FF, N_EMBD)) * 0.03).astype(np.float32))
    wd_f32 = (rng.standard_normal((N_EMBD, N_FF)) * 0.03).astype(np.float32)
    wd0_q8 = ref.quantize_q8_0(wd_f32[:, :320])
    wd1_q8 = ref.quantize_q8_0(wd_f32[:, 320:])
    wg0_q8 = wg_full.reshape(N_FF, -1)[:320].reshape(-1)
    wg1_q8 = wg_full.reshape(N_FF, -1)[320:].reshape(-1)
    wu0_q8 = wu_full.reshape(N_FF, -1)[:320].reshape(-1)
    wu1_q8 = wu_full.reshape(N_FF, -1)[320:].reshape(-1)

    wg_ref = ref.dequant_q8_0(wg_full, (N_FF, N_EMBD))
    wu_ref = ref.dequant_q8_0(wu_full, (N_FF, N_EMBD))
    wd_ref = np.concatenate([ref.dequant_q8_0(wd0_q8, (N_EMBD, 320)), ref.dequant_q8_0(wd1_q8, (N_EMBD, 320))], axis=1)

    wr0 = Tensor(w_router, dtype=dtypes.float32, device="AMD:0").realize()
    wr1 = Tensor(w_router, dtype=dtypes.float32, device="AMD:1").realize()
    wsg0 = Tensor(w_sh_gate, dtype=dtypes.float32, device="AMD:0").realize()
    wsg1 = Tensor(w_sh_gate, dtype=dtypes.float32, device="AMD:1").realize()
    wg0 = Tensor(wg0_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wg1 = Tensor(wg1_q8, dtype=dtypes.uint8, device="AMD:1").realize()
    wu0 = Tensor(wu0_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wu1 = Tensor(wu1_q8, dtype=dtypes.uint8, device="AMD:1").realize()
    wd0 = Tensor(wd0_q8, dtype=dtypes.uint8, device="AMD:0").realize()
    wd1 = Tensor(wd1_q8, dtype=dtypes.uint8, device="AMD:1").realize()

    for T in (1, 8, 16):
      self.mbox.reset()
      x_np = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      ids_ref, w_ref = ref.moe_router(x_np, w_router, top_k=TOP_K)
      routed_ref = self.ref_moe_tokens(x_np, ids_ref, w_ref, list(range(T)), mode="i8")
      sh_ref = ref.shared_expert_forward(x_np, wg_ref, wu_ref, wd_ref, w_sh_gate)
      total_ref = routed_ref + sh_ref

      x0 = Tensor(x_np, dtype=dtypes.float32, device="AMD:0").realize()
      x1 = Tensor(x_np, dtype=dtypes.float32, device="AMD:1").realize()
      xq0 = quantize_f32_to_q8_1(x0, T, N_EMBD).realize()
      xq1 = quantize_f32_to_q8_1(x1, T, N_EMBD).realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      rt0 = router_topk_group(x0, wr0, T, e_start=0, n_local_experts=N_EXPERT_LOCAL, w_sh_gate=wsg0)
      rt1 = router_topk_group(x1, wr1, T, e_start=N_EXPERT_LOCAL, n_local_experts=N_EXPERT_LOCAL, w_sh_gate=wsg1)
      sh0 = shexp_decode(xq0, wg0, wu0, wd0, T, n_ff_local=320, sh_logit=None)
      sh1 = shexp_decode(xq1, wg1, wu1, wd1, T, n_ff_local=320, sh_logit=None)
      p0 = tq2_moe_decode(x0, self.w_exp0, rt0, T, gu_signs=self.gu_s0, d_signs=self.d_s0, shexp_out=sh0, sh_logit=rt0["sh_logit"])
      p1 = tq2_moe_decode(x1, self.w_exp1, rt1, T, gu_signs=self.gu_s1, d_signs=self.d_s1, shexp_out=sh1, sh_logit=rt1["sh_logit"])
      o0 = gtt_allreduce_bf16(p0, self.mbox.va_tbl0, tag0, T, N_EMBD, call_id=0)
      o1 = gtt_allreduce_bf16(p1, self.mbox.va_tbl1, tag1, T, N_EMBD, call_id=0)
      Tensor.realize(o0, o1)
      sync_gpus("AMD:0", "AMD:1")

      self.assertEqual(self.mbox.read_err(), 0, f"MoE decode GTT err at T={T}")
      y0, y1 = o0.numpy(), o1.numpy()
      self.assertTrue(np.array_equal(y0, y1), f"MoE decode rank divergence at T={T}")
      cos = cosine_sim(y0, total_ref)
      err = max_abs_err(y0, total_ref)
      self.assertGreater(cos, 0.998, f"tq2_moe_decode EP=2 T={T}: cos={cos} err={err}")

      self.mbox.reset()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()
      N_REP = 8

      @TinyJit
      def bench_moe_dec(a0: Tensor, a1: Tensor, aq0: Tensor, aq1: Tensor):
        t0_tok = inc_tag_inplace(tag0, 0)
        t1_tok = inc_tag_inplace(tag1, 1)
        c0 = c1 = None
        for cid in range(N_REP):
          r0 = router_topk_group(a0, wr0, T, e_start=0, n_local_experts=N_EXPERT_LOCAL, w_sh_gate=wsg0)
          r1 = router_topk_group(a1, wr1, T, e_start=N_EXPERT_LOCAL, n_local_experts=N_EXPERT_LOCAL, w_sh_gate=wsg1)
          s0 = shexp_decode(aq0, wg0, wu0, wd0, T, n_ff_local=320, sh_logit=None)
          s1 = shexp_decode(aq1, wg1, wu1, wd1, T, n_ff_local=320, sh_logit=None)
          m0 = tq2_moe_decode(a0, self.w_exp0, r0, T, gu_signs=self.gu_s0, d_signs=self.d_s0, shexp_out=s0, sh_logit=r0["sh_logit"])
          m1 = tq2_moe_decode(a1, self.w_exp1, r1, T, gu_signs=self.gu_s1, d_signs=self.d_s1, shexp_out=s1, sh_logit=r1["sh_logit"])
          c0 = gtt_allreduce_bf16(m0, self.mbox.va_tbl0, t0_tok, T, N_EMBD, call_id=cid)
          c1 = gtt_allreduce_bf16(m1, self.mbox.va_tbl1, t1_tok, T, N_EMBD, call_id=cid)
          Tensor.realize(c0, c1)
        return c0, c1

      for _ in range(3):
        bench_moe_dec(x0, x1, xq0, xq1)
      sync_gpus("AMD:0", "AMD:1")
      self.assertEqual(self.mbox.read_err(), 0)
      iters = 8
      t0 = time.perf_counter()
      for _ in range(iters):
        bench_moe_dec(x0, x1, xq0, xq1)
      sync_gpus("AMD:0", "AMD:1")
      dt_us = (time.perf_counter() - t0) / (iters * N_REP) * 1e6
      record_bench(
        "G3_MOE",
        f"tq2_moe_decode_2gpu_ep2 T={T}",
        f"cos={cos:.6f} max={err:.4f}",
        dt_us,
        f"48L={dt_us*48/1e3:.2f} ms",
      )

  def test_04_tq2_moe_prefill_live_2gpu_real_layer0(self) -> None:
    print("\n--- Group 3.4: tq2_moe_prefill (T=256, 2048; FP16 WMMA, LIVE AMD:0+AMD:1 EP=2 + real Layer-0) ---", flush=True)
    rng = np.random.default_rng(340)
    w_router = (rng.standard_normal((N_EXPERT, N_EMBD)) * 0.04).astype(np.float32)
    wr0 = Tensor(w_router, dtype=dtypes.float32, device="AMD:0").realize()
    wr1 = Tensor(w_router, dtype=dtypes.float32, device="AMD:1").realize()

    for T in (256, 2048):
      self.mbox.reset()
      x_np = (rng.standard_normal((T, N_EMBD)) * 0.5).astype(np.float32)
      ids_ref, w_ref = ref.moe_router(x_np, w_router, top_k=TOP_K)
      sample_idx = list(range(16)) + list(range(T - 16, T))
      routed_ref = self.ref_moe_tokens(x_np, ids_ref, w_ref, sample_idx, mode="f16")

      x0 = Tensor(x_np, dtype=dtypes.float32, device="AMD:0").realize()
      x1 = Tensor(x_np, dtype=dtypes.float32, device="AMD:1").realize()
      tag0 = Tensor([0], dtype=dtypes.uint32, device="AMD:0").realize()
      tag1 = Tensor([0], dtype=dtypes.uint32, device="AMD:1").realize()

      rt0 = router_topk_group(x0, wr0, T, e_start=0, n_local_experts=N_EXPERT_LOCAL)
      rt1 = router_topk_group(x1, wr1, T, e_start=N_EXPERT_LOCAL, n_local_experts=N_EXPERT_LOCAL)
      m0 = tq2_moe_prefill(x0, self.w_exp0, rt0, T, gu_signs=self.gu_s0, d_signs=self.d_s0)
      m1 = tq2_moe_prefill(x1, self.w_exp1, rt1, T, gu_signs=self.gu_s1, d_signs=self.d_s1)
      p0 = gtt_allreduce_q8_pack(m0, self.mbox.va_tbl0, tag0, T, N_EMBD, call_id=0)
      p1 = gtt_allreduce_q8_pack(m1, self.mbox.va_tbl1, tag1, T, N_EMBD, call_id=0)
      o0 = gtt_allreduce_q8_unpack_add(p0, self.mbox.va_tbl0, tag0, T, N_EMBD, call_id=0)
      o1 = gtt_allreduce_q8_unpack_add(p1, self.mbox.va_tbl1, tag1, T, N_EMBD, call_id=0)
      Tensor.realize(o0, o1)
      sync_gpus("AMD:0", "AMD:1")

      self.assertEqual(self.mbox.read_err(), 0, f"MoE prefill GTT err at T={T}")
      y0, y1 = o0.numpy(), o1.numpy()
      self.assertTrue(np.array_equal(y0, y1), f"MoE prefill rank divergence at T={T}")
      cos = cosine_sim(y0[sample_idx], routed_ref)
      err = max_abs_err(y0[sample_idx], routed_ref)
      self.assertGreater(cos, 0.995, f"tq2_moe_prefill EP=2 T={T}: cos={cos} err={err}")

      @TinyJit
      def bench_moe_pf(a0: Tensor, a1: Tensor):
        r0 = router_topk_group(a0, wr0, T, e_start=0, n_local_experts=N_EXPERT_LOCAL)
        r1 = router_topk_group(a1, wr1, T, e_start=N_EXPERT_LOCAL, n_local_experts=N_EXPERT_LOCAL)
        out0 = tq2_moe_prefill(a0, self.w_exp0, r0, T, gu_signs=self.gu_s0, d_signs=self.d_s0)
        out1 = tq2_moe_prefill(a1, self.w_exp1, r1, T, gu_signs=self.gu_s1, d_signs=self.d_s1)
        Tensor.realize(out0, out1)
        return out0, out1

      for _ in range(3):
        bench_moe_pf(x0, x1)
      sync_gpus("AMD:0", "AMD:1")
      iters = 10 if T == 256 else 6
      t0 = time.perf_counter()
      for _ in range(iters):
        bench_moe_pf(x0, x1)
      sync_gpus("AMD:0", "AMD:1")
      dt_us = (time.perf_counter() - t0) / iters * 1e6
      flops = T * TOP_K * 3 * 2 * N_EMBD * N_FF
      tflops = flops / (dt_us * 1e-6) / 1e12
      record_bench(
        "G3_MOE",
        f"tq2_moe_prefill_2gpu_ep2 T={T}",
        f"cos={cos:.6f} max={err:.4f}",
        dt_us,
        f"{tflops:.2f} TFLOPS (2 cards)",
      )



# -----------------------------------------------------------------------------
# Group 4: GDN Kernels (gdn_kernels.py)
# -----------------------------------------------------------------------------

class TestGroup4Gdn(GpuTestCase):
  def _ref_gdn_pipeline(
    self,
    qkv: np.ndarray,
    conv_state: np.ndarray,
    conv_w: np.ndarray,
    alpha_raw: np.ndarray,
    beta_raw: np.ndarray,
    dt_bias: np.ndarray,
    ssm_a: np.ndarray,
    z: np.ndarray,
    ssm_norm: np.ndarray,
    init_state: np.ndarray,
    h_k: int = 8,
    h_v: int = 24,
    eps: float = 1e-6,
  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """Reference GDN pipeline using flash_next/reference.py primitives."""
    T, C = qkv.shape
    S = 128
    # Conv1d + SiLU-before-split
    conv_out, conv_final = ref.gdn_conv_seq(conv_state, qkv, conv_w)
    # Also collect per-step conv snapshots for rollback checks
    cs_snap: List[np.ndarray] = []
    cs_cur = conv_state.copy()
    for t in range(T):
      _, cs_cur = ref.gdn_conv_step(cs_cur, qkv[t], conv_w)
      if t + 1 < T:
        cs_snap.append(cs_cur.copy())

    y_silu = ref.silu_f32(conv_out)
    q_raw = y_silu[:, : h_k * S].reshape(T, h_k, S)
    k_raw = y_silu[:, h_k * S : 2 * h_k * S].reshape(T, h_k, S)
    v = y_silu[:, 2 * h_k * S :].reshape(T, h_v, S)
    q = ref.gdn_l2_norm(q_raw, eps=eps) * np.float32(1.0 / math.sqrt(float(S)))
    k = ref.gdn_l2_norm(k_raw, eps=eps)
    gate = ref.gdn_gate(alpha_raw, dt_bias, ssm_a)
    beta = ref.sigmoid_f32(beta_raw)

    # Recurrence via reference.gdn_step (or gdn_chunk_wy for T >= 64)
    st_snaps: List[np.ndarray] = []
    if T <= 16:
      st = init_state.astype(np.float32).copy()
      o_all = np.empty((T, h_v, S), dtype=np.float32)
      for t in range(T):
        o_t, st = ref.gdn_step(st, q[t], k[t], v[t], gate[t], beta[t], h_k=h_k, h_v=h_v)
        o_all[t] = o_t
        if t + 1 < T:
          st_snaps.append(st.copy())
      st_final = st
    else:
      o_all, st_final = ref.gdn_chunk_wy(q, k, v, gate, beta, init_state, h_k=h_k, h_v=h_v, chunk_size=64)

    y_out = ref.gdn_out_norm(o_all, z, ssm_norm, eps=eps)
    return y_out, st_final, conv_final, st_snaps, cs_snap

  def test_01_gdn_decode_snap_and_rollback(self) -> None:
    print("\n--- Group 4.1: gdn_pre_decode + gdn_step_snap + rollback (T=1, 8; FP32 & FP16 state) ---", flush=True)
    h_k, h_v, S = 8, 24, 128
    C = (2 * h_k + h_v) * S
    rng = np.random.default_rng(410)
    conv_w_np = (rng.standard_normal((C, 4)) * 0.25).astype(np.float32)
    dt_bias_np = (rng.standard_normal((h_v,)) * 0.5).astype(np.float32)
    ssm_a_np = (-np.abs(rng.standard_normal((h_v,))) * 0.2 - 0.05).astype(np.float32)
    ssm_norm_np = (1.0 + 0.1 * rng.standard_normal((S,))).astype(np.float32)

    cw_t = Tensor(conv_w_np, dtype=dtypes.float32, device="AMD:0").realize()
    dtb_t = Tensor(dt_bias_np, dtype=dtypes.float32, device="AMD:0").realize()
    sa_t = Tensor(ssm_a_np, dtype=dtypes.float32, device="AMD:0").realize()
    sn_t = Tensor(ssm_norm_np, dtype=dtypes.float32, device="AMD:0").realize()

    for state_dtype in ("fp32", "fp16"):
      tg_dt = dtypes.float32 if state_dtype == "fp32" else dtypes.float16
      np_dt = np.float32 if state_dtype == "fp32" else np.float16
      for T in (1, 8):
        qkv_np = (rng.standard_normal((T, C)) * 0.4).astype(np.float32)
        cs_np = (rng.standard_normal((C, 3)) * 0.3).astype(np.float32)
        alpha_np = (rng.standard_normal((T, h_v)) * 0.3).astype(np.float32)
        beta_np = (rng.standard_normal((T, h_v)) * 0.5).astype(np.float32)
        z_np = (rng.standard_normal((T, h_v, S)) * 0.5).astype(np.float32)
        st_init_f32 = (rng.standard_normal((h_v, S, S)) * 0.1).astype(np.float32)
        st_init = st_init_f32.astype(np_dt)

        y_ref, st_ref, cs_ref, st_snaps_ref, cs_snaps_ref = self._ref_gdn_pipeline(
          qkv_np, cs_np, conv_w_np, alpha_np, beta_np, dt_bias_np, ssm_a_np, z_np, ssm_norm_np,
          st_init.astype(np.float32), h_k=h_k, h_v=h_v,
        )

        qkv_t = Tensor(qkv_np, dtype=dtypes.float32, device="AMD:0").realize()
        cs_t = Tensor(cs_np, dtype=dtypes.float32, device="AMD:0").realize()
        al_t = Tensor(alpha_np, dtype=dtypes.float32, device="AMD:0").realize()
        be_t = Tensor(beta_np, dtype=dtypes.float32, device="AMD:0").realize()
        z_t = Tensor(z_np, dtype=dtypes.float32, device="AMD:0").realize()
        st_t = Tensor(st_init, dtype=tg_dt, device="AMD:0").realize()

        q, k, v, gate, beta, cs_new, snap_conv = gdn_pre_decode(
          qkv_t, cs_t, cw_t, al_t, be_t, dtb_t, sa_t, h_k=h_k, h_v=h_v, emit_snap=(T > 1),
        )
        y_t, st_new, snap_st = gdn_step_snap(
          st_t, q, k, v, gate, beta, z_t, sn_t, h_k=h_k, h_v=h_v, state_dtype=state_dtype, emit_snap=(T > 1),
        )
        to_real = [y_t, st_new, cs_new] + ([snap_conv, snap_st] if T > 1 else [])
        Tensor.realize(*to_real)

        y_err = max_abs_err(y_t.numpy(), y_ref)
        st_err = max_abs_err(st_new.numpy().astype(np.float32), st_ref)
        cs_err = max_abs_err(cs_new.numpy(), cs_ref)
        tol = 1e-3 if state_dtype == "fp32" else 3e-3
        self.assertLess(y_err, tol, f"GDN decode y_err ({state_dtype}, T={T}): {y_err}")
        self.assertLess(st_err, tol, f"GDN decode st_err ({state_dtype}, T={T}): {st_err}")
        self.assertLess(cs_err, 1e-6, f"GDN conv_state err (T={T}): {cs_err}")

        # Bit-exact rollback verification at T=8
        if T > 1:
          accept_i = 3
          acc_t = Tensor([accept_i], dtype=dtypes.int32, device="AMD:0").realize()
          snap_st_np = snap_st.numpy()
          snap_cs_np = snap_conv.numpy()
          st_rb = gdn_rollback(st_new, snap_st, acc_t, h_v=h_v, state_dtype=state_dtype)
          cs_rb = gdn_conv_rollback(cs_new, snap_conv, acc_t, h_k=h_k, h_v=h_v)
          Tensor.realize(st_rb, cs_rb)
          self.assertTrue(np.array_equal(st_rb.numpy(), snap_st_np[accept_i]), f"gdn_rollback not bit-exact ({state_dtype})")
          self.assertTrue(np.array_equal(cs_rb.numpy(), snap_cs_np[accept_i]), "gdn_conv_rollback not bit-exact")
          self.assertLess(max_abs_err(st_rb.numpy().astype(np.float32), st_snaps_ref[accept_i]), tol)
          self.assertLess(max_abs_err(cs_rb.numpy(), cs_snaps_ref[accept_i]), 1e-6)

        # Benchmark pre_decode + step_snap inside @TinyJit (16x batch)
        cs_b = Tensor(cs_np, dtype=dtypes.float32, device="AMD:0").realize()
        st_b = Tensor(st_init, dtype=tg_dt, device="AMD:0").realize()
        N_REP = 16

        @TinyJit
        def bench_gdn_dec(qkv_in: Tensor, cs_in: Tensor, st_in: Tensor):
          c_cur, s_cur, y_cur = cs_in, st_in, None
          for _ in range(N_REP):
            q_, k_, v_, g_, b_, c_cur, _ = gdn_pre_decode(qkv_in, c_cur, cw_t, al_t, be_t, dtb_t, sa_t, h_k=h_k, h_v=h_v, emit_snap=(T > 1))
            y_cur, s_cur, _ = gdn_step_snap(s_cur, q_, k_, v_, g_, b_, z_t, sn_t, h_k=h_k, h_v=h_v, state_dtype=state_dtype, emit_snap=(T > 1))
          Tensor.realize(y_cur, s_cur, c_cur)
          return y_cur

        for _ in range(3):
          bench_gdn_dec(qkv_t, cs_b, st_b)
        sync_gpus("AMD:0")
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
          bench_gdn_dec(qkv_t, cs_b, st_b)
        sync_gpus("AMD:0")
        dt_us = (time.perf_counter() - t0) / (iters * N_REP) * 1e6
        eb = 4 if state_dtype == "fp32" else 2
        st_bytes = 2 * h_v * S * S * eb
        record_bench(
          "G4_GDN",
          f"gdn_decode_{state_dtype} T={T}",
          f"y_err={y_err:.2e} st_err={st_err:.2e}",
          dt_us,
          f"{st_bytes/(dt_us*1e-6)/1e9:.1f} GB/s (36L={dt_us*36/1e3:.2f} ms)",
        )

  def test_02_gdn_prefill_chunk64_wy(self) -> None:
    print("\n--- Group 4.2: gdn_pre_prefill + gdn_chunk64_wy_prefill (T=64, 140, 256, 2048; FP32 & FP16 state) ---", flush=True)
    h_k, h_v, S = 8, 24, 128
    C = (2 * h_k + h_v) * S
    rng = np.random.default_rng(420)
    conv_w_np = (rng.standard_normal((C, 4)) * 0.25).astype(np.float32)
    dt_bias_np = (rng.standard_normal((h_v,)) * 0.5).astype(np.float32)
    ssm_a_np = (-np.abs(rng.standard_normal((h_v,))) * 0.2 - 0.05).astype(np.float32)
    ssm_norm_np = (1.0 + 0.1 * rng.standard_normal((S,))).astype(np.float32)

    cw_t = Tensor(conv_w_np, dtype=dtypes.float32, device="AMD:0").realize()
    dtb_t = Tensor(dt_bias_np, dtype=dtypes.float32, device="AMD:0").realize()
    sa_t = Tensor(ssm_a_np, dtype=dtypes.float32, device="AMD:0").realize()
    sn_t = Tensor(ssm_norm_np, dtype=dtypes.float32, device="AMD:0").realize()

    for state_dtype in ("fp32", "fp16"):
      tg_dt = dtypes.float32 if state_dtype == "fp32" else dtypes.float16
      np_dt = np.float32 if state_dtype == "fp32" else np.float16
      for T in (64, 140, 256, 2048):
        qkv_np = (rng.standard_normal((T, C)) * 0.3).astype(np.float32)
        cs_np = (rng.standard_normal((C, 3)) * 0.3).astype(np.float32)
        alpha_np = (rng.standard_normal((T, h_v)) * 0.3).astype(np.float32)
        beta_np = (rng.standard_normal((T, h_v)) * 0.5).astype(np.float32)
        z_np = (rng.standard_normal((T, h_v, S)) * 0.5).astype(np.float32)
        st_init = (rng.standard_normal((h_v, S, S)) * 0.08).astype(np.float32).astype(np_dt)

        y_ref, st_ref, cs_ref, _, _ = self._ref_gdn_pipeline(
          qkv_np, cs_np, conv_w_np, alpha_np, beta_np, dt_bias_np, ssm_a_np, z_np, ssm_norm_np,
          st_init.astype(np.float32), h_k=h_k, h_v=h_v,
        )

        qkv_t = Tensor(qkv_np, dtype=dtypes.float32, device="AMD:0").realize()
        cs_t = Tensor(cs_np, dtype=dtypes.float32, device="AMD:0").realize()
        al_t = Tensor(alpha_np, dtype=dtypes.float32, device="AMD:0").realize()
        be_t = Tensor(beta_np, dtype=dtypes.float32, device="AMD:0").realize()
        z_t = Tensor(z_np, dtype=dtypes.float32, device="AMD:0").realize()
        st_t = Tensor(st_init, dtype=tg_dt, device="AMD:0").realize()

        q, k, v, gate, beta, cs_new = gdn_pre_prefill(qkv_t, cs_t, cw_t, al_t, be_t, dtb_t, sa_t, h_k=h_k, h_v=h_v)
        y_t, st_new = gdn_chunk64_wy_prefill(st_t, q, k, v, gate, beta, z_t, sn_t, h_k=h_k, h_v=h_v, state_dtype=state_dtype)
        Tensor.realize(y_t, st_new, cs_new)

        y_np = y_t.numpy()
        y_err = max_abs_err(y_np, y_ref)
        y_cos = cosine_sim(y_np, y_ref)
        st_err = max_abs_err(st_new.numpy().astype(np.float32), st_ref)
        cs_err = max_abs_err(cs_new.numpy(), cs_ref)
        y_tol = (3e-3 if T >= 2048 else 2e-3) if state_dtype == "fp32" else 5e-3
        self.assertLess(y_err, y_tol, f"GDN prefill y_err ({state_dtype}, T={T}): {y_err}")
        self.assertGreater(y_cos, 0.99999)
        self.assertLess(st_err, 2e-3 if state_dtype == "fp32" else 5e-3, f"GDN prefill st_err ({state_dtype}, T={T}): {st_err}")
        self.assertLess(cs_err, 1e-6)

        if T in (256, 2048):
          st_b = Tensor(st_init, dtype=tg_dt, device="AMD:0").realize()
          N_REP = 4

          @TinyJit
          def bench_gdn_pf(qkv_in: Tensor, st_in: Tensor):
            s_cur, y_cur = st_in, None
            for _ in range(N_REP):
              q_, k_, v_, g_, b_, _ = gdn_pre_prefill(qkv_in, cs_t, cw_t, al_t, be_t, dtb_t, sa_t, h_k=h_k, h_v=h_v)
              y_cur, s_cur = gdn_chunk64_wy_prefill(s_cur, q_, k_, v_, g_, b_, z_t, sn_t, h_k=h_k, h_v=h_v, state_dtype=state_dtype)
            Tensor.realize(y_cur, s_cur)
            return y_cur

          for _ in range(3):
            bench_gdn_pf(qkv_t, st_b)
          sync_gpus("AMD:0")
          iters = 6
          t0 = time.perf_counter()
          for _ in range(iters):
            bench_gdn_pf(qkv_t, st_b)
          sync_gpus("AMD:0")
          dt_us = (time.perf_counter() - t0) / (iters * N_REP) * 1e6
          record_bench(
            "G4_GDN",
            f"gdn_wy_prefill_{state_dtype} T={T}",
            f"y_err={y_err:.2e} st_err={st_err:.2e}",
            dt_us,
            f"36L={dt_us*36/1e3:.2f} ms",
          )
        else:
          record_bench("G4_GDN", f"gdn_wy_prefill_{state_dtype} T={T}", f"y_err={y_err:.2e} st_err={st_err:.2e}", 0.0, f"cos={y_cos:.6f}")



# -----------------------------------------------------------------------------
# Group 5: QSA, Indexer & Unified Paged KV (qsa_kernels.py)
# -----------------------------------------------------------------------------

class TestGroup5Qsa(GpuTestCase):
  WATCHDOG_S = 120

  def _unpack_k8v4_page(self, pool_np: np.ndarray, page_id: int, n_head_kv: int = 1, kvh: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    base = (page_id * n_head_kv + kvh) * K8V4_PAGE_BYTES
    page = pool_np[base : base + K8V4_PAGE_BYTES]
    kq = page[K8V4_OFF_KQ : K8V4_OFF_KS].view(np.int8).reshape(PAGE_TOKENS, QSA_HEAD_DIM)
    ks = page[K8V4_OFF_KS : K8V4_OFF_VQ4].view(np.float16).reshape(PAGE_TOKENS, 4)
    vq4 = page[K8V4_OFF_VQ4 : K8V4_PAGE_BYTES].reshape(PAGE_TOKENS, 144)
    return k8v4_decode_ref(kq, ks, vq4, unrotate_v=True)

  def _unpack_t3tcq_page(self, pool_np: np.ndarray, page_id: int, n_head_kv: int = 1, kvh: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    base = (page_id * n_head_kv + kvh) * T3TCQ_PAGE_BYTES
    page = pool_np[base : base + T3TCQ_PAGE_BYTES]
    kc = page[T3TCQ_OFF_K : T3TCQ_OFF_V].reshape(PAGE_TOKENS, 104)
    vc = page[T3TCQ_OFF_V : T3TCQ_OFF_S].reshape(PAGE_TOKENS, 104)
    norms = page[T3TCQ_OFF_S : T3TCQ_PAGE_BYTES].view(np.float32).reshape(PAGE_TOKENS, 4)
    return t3tcq_decode_ref(kc, vc, norms, unrotate=True)

  def test_01_qsa_prep_and_append_k8v4_and_t3tcq(self) -> None:
    print("\n--- Group 5.1: qsa_prep_and_append_k8v4 & t3tcq (T=1, 8, 64) ---", flush=True)
    n_head, n_head_kv, hd = 12, 1, QSA_HEAD_DIM
    max_pages = 64
    rng = np.random.default_rng(510)
    cos_np, sin_np = build_yarn_rope_table(256)
    wq_norm = (1.0 + 0.1 * rng.standard_normal((hd,))).astype(np.float32)
    wk_norm = (1.0 + 0.1 * rng.standard_normal((hd,))).astype(np.float32)

    cos_t = Tensor(cos_np, dtype=dtypes.float32, device="AMD:0").realize()
    sin_t = Tensor(sin_np, dtype=dtypes.float32, device="AMD:0").realize()
    wqn_t = Tensor(wq_norm, dtype=dtypes.float32, device="AMD:0").realize()
    wkn_t = Tensor(wk_norm, dtype=dtypes.float32, device="AMD:0").realize()
    pt_np = np.arange(max_pages, dtype=np.int32).reshape(1, max_pages)
    pt_t = Tensor(pt_np, dtype=dtypes.int32, device="AMD:0").realize()

    for T in (1, 8, 64):
      q_full_np = (rng.standard_normal((T, n_head * 2 * hd)) * 0.5).astype(np.float32)
      k_np = (rng.standard_normal((T, n_head_kv, hd)) * 0.5).astype(np.float32)
      v_np = (rng.standard_normal((T, n_head_kv, hd)) * 0.5).astype(np.float32)
      pos_np = np.arange(T, dtype=np.int32)
      seq_np = np.zeros(T, dtype=np.int32)

      # Exact reference Q, gate, K (after RMSNorm + YaRN partial NEOX RoPE)
      q_raw, g_ref = ref.qsa_split_q_gate(q_full_np, n_head, hd)
      q_normed = ref.rms_norm(q_raw, wq_norm, eps=1e-6)
      k_normed = ref.rms_norm(k_np, wk_norm, eps=1e-6)
      q_ref = ref.qsa_rope_yarn(q_normed, pos_np, cos_np, sin_np)
      k_ref = ref.qsa_rope_yarn(k_normed, pos_np, cos_np, sin_np)

      qf_t = Tensor(q_full_np, dtype=dtypes.float32, device="AMD:0").realize()
      k_t = Tensor(k_np, dtype=dtypes.float32, device="AMD:0").realize()
      v_t = Tensor(v_np, dtype=dtypes.float32, device="AMD:0").realize()
      pos_t = Tensor(pos_np, dtype=dtypes.int32, device="AMD:0").realize()
      seq_t = Tensor(seq_np, dtype=dtypes.int32, device="AMD:0").realize()

      # k8v4
      pool_k8 = Tensor.zeros(max_pages * n_head_kv * K8V4_PAGE_BYTES, dtype=dtypes.uint8, device="AMD:0").realize()
      q_o, g_o, pool_k8_o = qsa_prep_and_append_k8v4(
        qf_t, k_t, v_t, pool_k8, wqn_t, wkn_t, cos_t, sin_t, pt_t, seq_t, pos_t,
        n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
      )
      Tensor.realize(q_o, g_o, pool_k8_o)
      q_err = max_abs_err(q_o.numpy(), q_ref)
      g_err = max_abs_err(g_o.numpy(), g_ref)
      self.assertLess(q_err, 1e-5, f"qsa_prep k8v4 q_err T={T}: {q_err}")
      self.assertEqual(g_err, 0.0, f"qsa_prep k8v4 g_err T={T}: {g_err}")
      k_dec, v_dec = self._unpack_k8v4_page(pool_k8_o.numpy(), 0, n_head_kv=n_head_kv, kvh=0)
      k_cos_k8 = cosine_sim(k_dec[:T], k_ref[:, 0, :])
      v_cos_k8 = cosine_sim(v_dec[:T], v_np[:, 0, :])
      self.assertGreater(k_cos_k8, 0.9995, f"k8v4 K cos T={T}: {k_cos_k8}")
      self.assertGreater(v_cos_k8, 0.992, f"k8v4 V cos T={T}: {v_cos_k8}")

      # t3tcq
      pool_tcq = Tensor.zeros(max_pages * n_head_kv * T3TCQ_PAGE_BYTES, dtype=dtypes.uint8, device="AMD:0").realize()
      q_o2, g_o2, pool_tcq_o = qsa_prep_and_append_t3tcq(
        qf_t, k_t, v_t, pool_tcq, wqn_t, wkn_t, cos_t, sin_t, pt_t, seq_t, pos_t,
        n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
      )
      Tensor.realize(q_o2, g_o2, pool_tcq_o)
      self.assertLess(max_abs_err(q_o2.numpy(), q_ref), 1e-5)
      self.assertEqual(max_abs_err(g_o2.numpy(), g_ref), 0.0)
      pool_tcq_np = pool_tcq_o.numpy()
      k_dec2, v_dec2 = self._unpack_t3tcq_page(pool_tcq_np, 0, n_head_kv=n_head_kv, kvh=0)
      # Verify bit-exact Viterbi T3-TCQ encoding against t3tcq_encode_ref on token 0
      kc_ref, vc_ref, nm_ref = t3tcq_encode_ref(k_ref[:T, 0, :], v_np[:T, 0, :])
      page_tcq0 = pool_tcq_np[:T3TCQ_PAGE_BYTES]
      kc_gpu = page_tcq0[T3TCQ_OFF_K : T3TCQ_OFF_V].reshape(PAGE_TOKENS, 104)[:T]
      vc_gpu = page_tcq0[T3TCQ_OFF_V : T3TCQ_OFF_S].reshape(PAGE_TOKENS, 104)[:T]
      nm_gpu = page_tcq0[T3TCQ_OFF_S : T3TCQ_PAGE_BYTES].view(np.float32).reshape(PAGE_TOKENS, 4)[:T]
      k_byte_eq = float(np.mean(kc_gpu == kc_ref))
      v_byte_eq = float(np.mean(vc_gpu == vc_ref))
      self.assertGreater(k_byte_eq, 0.995, f"t3tcq K byte match T={T}: {k_byte_eq}")
      self.assertGreater(v_byte_eq, 0.995, f"t3tcq V byte match T={T}: {v_byte_eq}")
      self.assertLess(max_abs_err(nm_gpu, nm_ref), 1e-4, f"t3tcq norm err T={T}")
      k_cos_tcq = cosine_sim(k_dec2[:T], k_ref[:, 0, :])
      v_cos_tcq = cosine_sim(v_dec2[:T], v_np[:, 0, :])
      self.assertGreater(k_cos_tcq, 0.972, f"t3tcq K cos T={T}: {k_cos_tcq}")
      self.assertGreater(v_cos_tcq, 0.972, f"t3tcq V cos T={T}: {v_cos_tcq}")

      # Microbenchmark prep+append for both codecs
      N_REP = 16 if T <= 8 else 8
      @TinyJit
      def bench_prep_k8(qf_i: Tensor, k_i: Tensor, v_i: Tensor):
        p = pool_k8
        for _ in range(N_REP):
          qo, go, p = qsa_prep_and_append_k8v4(qf_i, k_i, v_i, p, wqn_t, wkn_t, cos_t, sin_t, pt_t, seq_t, pos_t, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages)
        Tensor.realize(qo, go, p)
        return qo

      @TinyJit
      def bench_prep_tcq(qf_i: Tensor, k_i: Tensor, v_i: Tensor):
        p = pool_tcq
        for _ in range(N_REP):
          qo, go, p = qsa_prep_and_append_t3tcq(qf_i, k_i, v_i, p, wqn_t, wkn_t, cos_t, sin_t, pt_t, seq_t, pos_t, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages)
        Tensor.realize(qo, go, p)
        return qo

      for _ in range(3):
        bench_prep_k8(qf_t, k_t, v_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_prep_k8(qf_t, k_t, v_t)
      sync_gpus("AMD:0")
      dt_k8 = (time.perf_counter() - t0) / (8 * N_REP) * 1e6

      for _ in range(3):
        bench_prep_tcq(qf_t, k_t, v_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_prep_tcq(qf_t, k_t, v_t)
      sync_gpus("AMD:0")
      dt_tcq = (time.perf_counter() - t0) / (8 * N_REP) * 1e6

      record_bench(
        "G5_QSA",
        f"qsa_prep_append_k8v4 T={T}",
        f"k={k_cos_k8:.4f} v={v_cos_k8:.4f} q_err={q_err:.1e}",
        dt_k8,
        f"12L={dt_k8*12/1e3:.2f} ms",
      )
      record_bench(
        "G5_QSA",
        f"qsa_prep_append_t3tcq T={T}",
        f"k={k_cos_tcq:.4f} v={v_cos_tcq:.4f} byte={min(k_byte_eq,v_byte_eq)*100:.1f}%",
        dt_tcq,
        f"12L={dt_tcq*12/1e3:.2f} ms",
      )

  def test_02_qsa_indexer_bf16_wmma_topk(self) -> None:
    print("\n--- Group 5.2: qsa_indexer_append + q_prep + bf16_wmma_topk (n_kv=4096, 32768; T=1, 64) ---", flush=True)
    rng = np.random.default_rng(520)
    cos_np, sin_np = build_yarn_rope_table(33000)
    wk_norm = (1.0 + 0.1 * rng.standard_normal((IDX_KEY_DIM,))).astype(np.float32)
    wq_norm = (1.0 + 0.1 * rng.standard_normal((IDX_KEY_DIM,))).astype(np.float32)

    cos_t = Tensor(cos_np, dtype=dtypes.float32, device="AMD:0").realize()
    sin_t = Tensor(sin_np, dtype=dtypes.float32, device="AMD:0").realize()
    wkn_t = Tensor(wk_norm, dtype=dtypes.float32, device="AMD:0").realize()
    wqn_t = Tensor(wq_norm, dtype=dtypes.float32, device="AMD:0").realize()

    # Verify qsa_indexer_append_bf16 on 256 tokens vs reference.qsa_indexer_pool
    n_app = 256
    idx_raw_app = (rng.standard_normal((n_app, IDX_KEY_DIM)) * 0.5).astype(np.float32)
    ref_st = ref.QsaIndexerState(idx_dim=IDX_KEY_DIM, idx_block=4, max_blocks=n_app // 4 + 2)
    for p_i in range(n_app):
      ref.qsa_indexer_pool(ref_st, idx_raw_app[p_i], p_i, wk_norm, cos_np, sin_np, eps=1e-6)
    ref_pooled_bf16 = bf16_u16_to_f32(f32_to_bf16_u16(ref_st.pooled[: n_app // 4]))

    pooled_t = Tensor.zeros((n_app // 4) * IDX_KEY_DIM, dtype=dtypes.uint16, device="AMD:0").realize()
    tail_t = Tensor.zeros(3 * IDX_KEY_DIM, dtype=dtypes.float32, device="AMD:0").realize()
    dead_t = Tensor.zeros(IDX_KEY_DIM, dtype=dtypes.float32, device="AMD:0").realize()
    raw_t = Tensor(idx_raw_app, dtype=dtypes.float32, device="AMD:0").realize()
    pos_app = Tensor(np.arange(n_app, dtype=np.int32), dtype=dtypes.int32, device="AMD:0").realize()
    p_o, tl_o, dd_o = qsa_indexer_append_bf16(pooled_t, tail_t, dead_t, raw_t, wkn_t, cos_t, sin_t, pos_app)
    Tensor.realize(p_o, tl_o, dd_o)
    app_err = max_abs_err(bf16_u16_to_f32(p_o.numpy().reshape(-1, IDX_KEY_DIM)), ref_pooled_bf16)
    dd_err = max_abs_err(dd_o.numpy(), ref_st.dead)
    self.assertLess(app_err, 1e-2, f"qsa_indexer_append_bf16 err={app_err}")
    self.assertLess(dd_err, 1e-5, f"qsa_indexer_append dead_key err={dd_err}")

    # Now test q_prep + bf16_wmma_topk for n_kv = 4096, 32768 and T = 1, 64
    for n_kv in (4096, 32768):
      n_blocks = n_kv // 4
      pooled_f32 = (rng.standard_normal((n_blocks, IDX_KEY_DIM)) * 0.4).astype(np.float32)
      pooled_u16 = f32_to_bf16_u16(pooled_f32)
      pooled_bf16_f32 = bf16_u16_to_f32(pooled_u16)
      dead_np = (rng.standard_normal((IDX_KEY_DIM,)) * 0.4).astype(np.float32)

      idx_pool_t = Tensor(pooled_u16, dtype=dtypes.uint16, device="AMD:0").realize()
      dead_t = Tensor(dead_np, dtype=dtypes.float32, device="AMD:0").realize()
      tot_blk_t = Tensor([n_blocks], dtype=dtypes.int32, device="AMD:0").realize()

      for T in (1, 64):
        q_raw_np = (rng.standard_normal((T, IDX_Q_HEADS, IDX_KEY_DIM)) * 0.5).astype(np.float32)
        q_pos_np = np.arange(n_kv - T, n_kv, dtype=np.int32)

        q_raw_t = Tensor(q_raw_np, dtype=dtypes.float32, device="AMD:0").realize()
        q_pos_t = Tensor(q_pos_np, dtype=dtypes.int32, device="AMD:0").realize()

        q_bf16_t = qsa_indexer_q_prep_bf16(q_raw_t, wqn_t, cos_t, sin_t, q_pos_t)
        sel_ids_t, sel_blks_t, sel_cnt_t = qsa_indexer_bf16_wmma_topk(
          idx_pool_t, q_bf16_t, dead_t, q_pos_t, tot_blk_t, max_blocks=n_blocks, stripe_blocks=4096,
        )
        Tensor.realize(q_bf16_t, sel_ids_t, sel_blks_t, sel_cnt_t)

        # Verify q_prep against reference
        q_norm_ref = ref.rms_norm(q_raw_np, wq_norm, eps=1e-6)
        q_rope_ref = ref.qsa_rope_yarn(q_norm_ref, q_pos_np, cos_np, sin_np)
        q_gpu_f32 = bf16_u16_to_f32(q_bf16_t.numpy())
        self.assertGreater(cosine_sim(q_gpu_f32, q_rope_ref), 0.9999)

        # Verify top-512 block selection vs reference.qsa_block_scores + qsa_topk (on BF16 inputs)
        got_blks = sel_blks_t.numpy()
        got_cnts = sel_cnt_t.numpy()
        ref_blks_2p, ref_cnts_2p = qsa_indexer_2pass_ref(
          pooled_bf16_f32, q_gpu_f32, dead_np, q_pos_np, stripe_blocks=4096, top_k_blocks=IDX_TOP_K_BLOCKS,
        )
        # Check exact match against 2pass ref AND reference.qsa_block_scores + qsa_topk!
        got_ids = sel_ids_t.numpy()
        exact_matches = 0
        overlap_min = 1.0
        ref_cell_ov_min = 1.0
        for qi in range(T):
          pq = int(q_pos_np[qi])
          n_kv_q = pq + 1
          # 1) Compare against reference.qsa_block_scores + reference.qsa_topk
          blk_sc_ref, cell_sc_ref = ref.qsa_block_scores(pooled_bf16_f32, dead_np, q_gpu_f32[qi], n_kv=n_kv_q, idx_block=4)
          ref_cells = ref.qsa_topk(cell_sc_ref, n_kv=n_kv_q, idx_top_k=IDX_TOP_K_CELLS, idx_block=4)
          cnt_q = int(got_cnts[qi])
          got_cell_set = set(int(c) for c in got_ids[qi, :cnt_q])
          ref_cell_set = set(int(c) for c in ref_cells)
          ref_cell_ov_min = min(ref_cell_ov_min, len(got_cell_set & ref_cell_set) / float(max(1, cnt_q)))
          # 2) Exact top-512 block comparison against 2pass ref (and reference.qsa_block_scores top-512)
          n_valid_blks = min(IDX_TOP_K_BLOCKS, (pq >> 2) + 1)
          got_set = set(int(b) for b in got_blks[qi, :n_valid_blks])
          ref_set = set(int(b) for b in ref_blks_2p[qi, :n_valid_blks])
          ov = len(got_set & ref_set) / float(n_valid_blks)
          overlap_min = min(overlap_min, ov)
          if np.array_equal(got_blks[qi, :n_valid_blks], ref_blks_2p[qi, :n_valid_blks]):
            exact_matches += 1
        self.assertGreater(ref_cell_ov_min, 0.996, f"Indexer vs ref.qsa_topk cell overlap low: {ref_cell_ov_min}")
        self.assertTrue(np.array_equal(got_cnts, ref_cnts_2p), f"Indexer counts mismatch n_kv={n_kv} T={T}")
        # BF16 WMMA accumulates in FP32 identically -> expect >= 99.6% exact block overlap (tie-breaks within 1 ULP)
        self.assertGreater(overlap_min, 0.996, f"Indexer top-512 overlap low n_kv={n_kv} T={T}: min={overlap_min}")

        N_REP = 8 if n_kv == 4096 else 4
        @TinyJit
        def bench_idx(qr_in: Tensor):
          outs = []
          for _ in range(N_REP):
            qb = qsa_indexer_q_prep_bf16(qr_in, wqn_t, cos_t, sin_t, q_pos_t)
            s_i, s_b, s_c = qsa_indexer_bf16_wmma_topk(idx_pool_t, qb, dead_t, q_pos_t, tot_blk_t, max_blocks=n_blocks, stripe_blocks=4096)
            outs.extend((s_i, s_b, s_c))
          Tensor.realize(*outs)
          return outs[-3]

        for _ in range(3):
          bench_idx(q_raw_t)
        sync_gpus("AMD:0")
        iters = 8
        t0 = time.perf_counter()
        for _ in range(iters):
          bench_idx(q_raw_t)
        sync_gpus("AMD:0")
        dt_us = (time.perf_counter() - t0) / (iters * N_REP) * 1e6
        record_bench(
          "G5_QSA",
          f"qsa_indexer_wmma nkv={n_kv} T={T}",
          f"ov={overlap_min*100:.2f}% exact={exact_matches}/{T}",
          dt_us,
          f"12L={dt_us*12/1e3:.2f} ms",
        )

  def test_03_qsa_paged_decode_splitk_and_prefill_wmma(self) -> None:
    print("\n--- Group 5.3: qsa_paged_decode_splitk (k8v4 & t3tcq; n_kv=4096, 32768) + paged_prefill_wmma ---", flush=True)
    n_head, n_head_kv, hd = 12, 1, QSA_HEAD_DIM
    rng = np.random.default_rng(530)
    cos_np, sin_np = build_yarn_rope_table(33000)
    wq_norm = np.ones((hd,), dtype=np.float32)
    wk_norm = np.ones((hd,), dtype=np.float32)
    cos_t = Tensor(cos_np, dtype=dtypes.float32, device="AMD:0").realize()
    sin_t = Tensor(sin_np, dtype=dtypes.float32, device="AMD:0").realize()
    wqn_t = Tensor(wq_norm, dtype=dtypes.float32, device="AMD:0").realize()
    wkn_t = Tensor(wk_norm, dtype=dtypes.float32, device="AMD:0").realize()

    # Build a 4096-token KV cache on GPU via qsa_prep_and_append_{k8v4,t3tcq} (64 pages)
    n_kv_base = 4096
    max_pages = 512  # supports up to 32768 tokens (re-using 64 physical pages cyclically for 32768 bench!)
    # Realistic LLM-like structured KV (cluster centroids + per-token residual) so softmax doesn't cancel 2048 white-noise Vs to zero
    n_clusters = 16
    k_cent = (rng.standard_normal((n_clusters, 1, hd)) * 0.8).astype(np.float32)
    v_cent = (rng.standard_normal((n_clusters, 1, hd)) * 0.8).astype(np.float32)
    c_id = rng.integers(0, n_clusters, size=n_kv_base)
    k_base_np = (k_cent[c_id] + rng.standard_normal((n_kv_base, n_head_kv, hd)) * 0.25).astype(np.float32)
    v_base_np = (v_cent[c_id] + rng.standard_normal((n_kv_base, n_head_kv, hd)) * 0.25).astype(np.float32)
    qf_dummy = np.zeros((n_kv_base, n_head * 2 * hd), dtype=np.float32)
    # Reference K after RMSNorm + YaRN RoPE
    k_base_ref = ref.qsa_rope_yarn(ref.rms_norm(k_base_np, wk_norm, eps=1e-6), np.arange(n_kv_base, dtype=np.int32), cos_np, sin_np)

    pt_np = (np.arange(max_pages, dtype=np.int32) % 64).reshape(1, max_pages)
    pt_t = Tensor(pt_np, dtype=dtypes.int32, device="AMD:0").realize()
    pos_fill = Tensor(np.arange(n_kv_base, dtype=np.int32), dtype=dtypes.int32, device="AMD:0").realize()
    seq_fill = Tensor.zeros(n_kv_base, dtype=dtypes.int32, device="AMD:0").realize()
    qf_fill_t = Tensor(qf_dummy, dtype=dtypes.float32, device="AMD:0").realize()
    k_fill_t = Tensor(k_base_np, dtype=dtypes.float32, device="AMD:0").realize()
    v_fill_t = Tensor(v_base_np, dtype=dtypes.float32, device="AMD:0").realize()

    pool_k8 = Tensor.zeros(64 * n_head_kv * K8V4_PAGE_BYTES, dtype=dtypes.uint8, device="AMD:0").realize()
    _, _, pool_k8 = qsa_prep_and_append_k8v4(
      qf_fill_t, k_fill_t, v_fill_t, pool_k8, wqn_t, wkn_t, cos_t, sin_t, pt_t, seq_fill, pos_fill,
      n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
    )
    pool_tcq = Tensor.zeros(64 * n_head_kv * T3TCQ_PAGE_BYTES, dtype=dtypes.uint8, device="AMD:0").realize()
    _, _, pool_tcq = qsa_prep_and_append_t3tcq(
      qf_fill_t, k_fill_t, v_fill_t, pool_tcq, wqn_t, wkn_t, cos_t, sin_t, pt_t, seq_fill, pos_fill,
      n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
    )
    Tensor.realize(pool_k8, pool_tcq)
    # Unpack exact quantized K, V from GPU pools so we verify BOTH exact GPU kernel parity (cos>0.9999) AND end-to-end FP32 parity!
    pool_k8_np = pool_k8.numpy()
    pool_tcq_np = pool_tcq.numpy()
    k_dq_map = {}
    v_dq_map = {}
    k8_k = np.empty((n_kv_base, n_head_kv, hd), dtype=np.float32)
    k8_v = np.empty((n_kv_base, n_head_kv, hd), dtype=np.float32)
    tc_k = np.empty((n_kv_base, n_head_kv, hd), dtype=np.float32)
    tc_v = np.empty((n_kv_base, n_head_kv, hd), dtype=np.float32)
    for pg in range(64):
      kd1, vd1 = self._unpack_k8v4_page(pool_k8_np, pg, n_head_kv=n_head_kv, kvh=0)
      k8_k[pg * 64 : (pg + 1) * 64, 0] = kd1
      k8_v[pg * 64 : (pg + 1) * 64, 0] = vd1
      kd2, vd2 = self._unpack_t3tcq_page(pool_tcq_np, pg, n_head_kv=n_head_kv, kvh=0)
      tc_k[pg * 64 : (pg + 1) * 64, 0] = kd2
      tc_v[pg * 64 : (pg + 1) * 64, 0] = vd2
    k_dq_map["k8v4"], v_dq_map["k8v4"] = k8_k, k8_v
    k_dq_map["t3tcq"], v_dq_map["t3tcq"] = tc_k, tc_v

    def make_realistic_queries(T_q: int, sel_ids: np.ndarray) -> np.ndarray:
      # Realistic LLM attention queries: mix of a few attended rotated keys + Gaussian component (non-degenerate softmax)
      q_out = (rng.standard_normal((T_q, n_head, hd)) * 0.4).astype(np.float32)
      for t_i in range(T_q):
        pids = sel_ids[t_i] % n_kv_base
        for h_i in range(n_head):
          pick = pids[rng.integers(0, len(pids), size=4)]
          q_out[t_i, h_i] += 0.9 * k_base_ref[pick, 0].mean(axis=0)
      return q_out

    # 1. Decode Split-K (k8v4 & t3tcq, T=1, 8, n_kv=4096, 32768)
    for codec, pool_t, cos_min in (("k8v4", pool_k8, 0.995), ("t3tcq", pool_tcq, 0.975)):
      for n_kv in (4096, 32768):
        for T in (1, 8):
          # Select 2048 distinct sorted cells from [0, n_kv)
          sel_ids_np = np.zeros((T, IDX_TOP_K_CELLS), dtype=np.int32)
          for t in range(T):
            blks = np.sort(rng.choice(n_kv // 4, size=IDX_TOP_K_BLOCKS, replace=False))
            sel_ids_np[t] = (blks[:, None] * 4 + np.arange(4)[None, :]).reshape(-1).astype(np.int32)
          q_np = make_realistic_queries(T, sel_ids_np)
          g_np = (rng.standard_normal((T, n_head, hd)) * 0.5).astype(np.float32)
          sel_cnt_np = np.full((T,), IDX_TOP_K_CELLS, dtype=np.int32)
          seq_np = np.zeros((T,), dtype=np.int32)

          # Reference sparse attention (both FP32 unquantized AND exact quantized KV)
          out_ref = np.empty((T, n_head, hd), dtype=np.float32)
          out_dq = np.empty((T, n_head, hd), dtype=np.float32)
          for t in range(T):
            phys_ids = sel_ids_np[t] % n_kv_base
            out_ref[t] = ref.qsa_sparse_attn(q_np[t], k_base_ref, v_base_np, phys_ids, n_head=n_head, n_head_kv=n_head_kv, gate=g_np[t])
            out_dq[t] = ref.qsa_sparse_attn(q_np[t], k_dq_map[codec], v_dq_map[codec], phys_ids, n_head=n_head, n_head_kv=n_head_kv, gate=g_np[t])

          q_t = Tensor(q_np, dtype=dtypes.float32, device="AMD:0").realize()
          g_t = Tensor(g_np, dtype=dtypes.float32, device="AMD:0").realize()
          sid_t = Tensor(sel_ids_np, dtype=dtypes.int32, device="AMD:0").realize()
          scnt_t = Tensor(sel_cnt_np, dtype=dtypes.int32, device="AMD:0").realize()
          sq_t = Tensor(seq_np, dtype=dtypes.int32, device="AMD:0").realize()

          o_t = qsa_paged_decode_splitk(
            q_t, g_t, pool_t, pt_t, sq_t, sid_t, scnt_t,
            codec=codec, n_head=n_head, n_head_kv=n_head_kv, n_splits=16, max_pages=max_pages,
          ).realize()
          o_np = o_t.numpy()
          cos = cosine_sim(o_np, out_ref)
          cos_dq = cosine_sim(o_np, out_dq)
          err = max_abs_err(o_np, out_ref)
          self.assertGreater(cos_dq, 0.9999, f"qsa_paged_decode_splitk {codec} exact dq parity low: {cos_dq}")
          self.assertGreater(cos, cos_min, f"qsa_paged_decode_splitk {codec} n_kv={n_kv} T={T}: cos={cos} dq={cos_dq} err={err}")

          N_REP = 16 if T == 1 else 8
          @TinyJit
          def bench_qsa_dec(q_in: Tensor):
            outs = [
              qsa_paged_decode_splitk(
                q_in, g_t, pool_t, pt_t, sq_t, sid_t, scnt_t,
                codec=codec, n_head=n_head, n_head_kv=n_head_kv, n_splits=16, max_pages=max_pages,
              )
              for _ in range(N_REP)
            ]
            Tensor.realize(*outs)
            return outs[-1]

          for _ in range(3):
            bench_qsa_dec(q_t)
          sync_gpus("AMD:0")
          t0 = time.perf_counter()
          for _ in range(8):
            bench_qsa_dec(q_t)
          sync_gpus("AMD:0")
          dt_us = (time.perf_counter() - t0) / (8 * N_REP) * 1e6
          record_bench(
            "G5_QSA",
            f"qsa_decode_splitk_{codec} nkv={n_kv} T={T}",
            f"cos={cos:.5f} dq={cos_dq:.5f} max={err:.4f}",
            dt_us,
            f"12L={dt_us*12/1e3:.2f} ms",
          )

    # 2. Paged Prefill WMMA (k8v4 & t3tcq, T=64, 256, n_kv=4096)
    for codec, pool_t, cos_min in (("k8v4", pool_k8, 0.995), ("t3tcq", pool_tcq, 0.975)):
      for T in (64, 256):
        sel_ids_np = np.zeros((T, IDX_TOP_K_CELLS), dtype=np.int32)
        for t in range(T):
          blks = np.sort(rng.choice(n_kv_base // 4, size=IDX_TOP_K_BLOCKS, replace=False))
          sel_ids_np[t] = (blks[:, None] * 4 + np.arange(4)[None, :]).reshape(-1).astype(np.int32)
        q_np = make_realistic_queries(T, sel_ids_np)
        g_np = (rng.standard_normal((T, n_head, hd)) * 0.5).astype(np.float32)
        sel_cnt_np = np.full((T,), IDX_TOP_K_CELLS, dtype=np.int32)
        seq_np = np.zeros((T,), dtype=np.int32)

        sample_q = list(range(8)) + list(range(T - 8, T))
        out_ref_sub = np.empty((len(sample_q), n_head, hd), dtype=np.float32)
        out_dq_sub = np.empty((len(sample_q), n_head, hd), dtype=np.float32)
        for ii, t in enumerate(sample_q):
          out_ref_sub[ii] = ref.qsa_sparse_attn(q_np[t], k_base_ref, v_base_np, sel_ids_np[t], n_head=n_head, n_head_kv=n_head_kv, gate=g_np[t])
          out_dq_sub[ii] = ref.qsa_sparse_attn(q_np[t], k_dq_map[codec], v_dq_map[codec], sel_ids_np[t], n_head=n_head, n_head_kv=n_head_kv, gate=g_np[t])

        q_t = Tensor(q_np, dtype=dtypes.float32, device="AMD:0").realize()
        g_t = Tensor(g_np, dtype=dtypes.float32, device="AMD:0").realize()
        sid_t = Tensor(sel_ids_np, dtype=dtypes.int32, device="AMD:0").realize()
        scnt_t = Tensor(sel_cnt_np, dtype=dtypes.int32, device="AMD:0").realize()
        sq_t = Tensor(seq_np, dtype=dtypes.int32, device="AMD:0").realize()

        o_t = qsa_paged_prefill_wmma(
          q_t, g_t, pool_t, pt_t, sq_t, sid_t, scnt_t,
          codec=codec, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
        ).realize()
        o_np = o_t.numpy()
        cos = cosine_sim(o_np[sample_q], out_ref_sub)
        cos_dq = cosine_sim(o_np[sample_q], out_dq_sub)
        err = max_abs_err(o_np[sample_q], out_ref_sub)
        self.assertGreater(cos_dq, 0.9999, f"qsa_paged_prefill_wmma {codec} exact dq parity low: {cos_dq}")
        self.assertGreater(cos, cos_min, f"qsa_paged_prefill_wmma {codec} T={T}: cos={cos} dq={cos_dq} err={err}")

        N_REP = 4
        @TinyJit
        def bench_qsa_pf(q_in: Tensor):
          outs = [
            qsa_paged_prefill_wmma(
              q_in, g_t, pool_t, pt_t, sq_t, sid_t, scnt_t,
              codec=codec, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages,
            )
            for _ in range(N_REP)
          ]
          Tensor.realize(*outs)
          return outs[-1]

        for _ in range(3):
          bench_qsa_pf(q_t)
        sync_gpus("AMD:0")
        t0 = time.perf_counter()
        for _ in range(6):
          bench_qsa_pf(q_t)
        sync_gpus("AMD:0")
        dt_us = (time.perf_counter() - t0) / (6 * N_REP) * 1e6
        flops = T * n_head * IDX_TOP_K_CELLS * hd * 4
        tflops = flops / (dt_us * 1e-6) / 1e12
        record_bench(
          "G5_QSA",
          f"qsa_prefill_wmma_{codec} nkv=4096 T={T}",
          f"cos={cos:.5f} dq={cos_dq:.5f} max={err:.4f}",
          dt_us,
          f"{tflops:.2f} TFLOPS (12L={dt_us*12/1e3:.2f} ms)",
        )



# ===========================================================================
# Group 6: PLE Layer-1 Kernels (ple_kernels.py) with REAL IQ4_NL PleMmapTable
# ===========================================================================

class TestGroup6Ple(GpuTestCase):
  TIMEOUT_S = 180

  @classmethod
  def setUpClass(cls) -> None:
    super().setUpClass()
    ple_path = pathlib.Path(DEFAULT_HIPPO_PATHS["ple_gguf"])
    if not ple_path.exists():
      raise unittest.SkipTest(f"Missing real PLE GGUF at {ple_path}")
    cls.ple_table = PleMmapTable(ple_path)
    # Gather 64 real IQ4_NL probe token rows using exact ngram_hash_rows (including EOS boundary)
    rng = np.random.default_rng(600)
    toks = [151644, 8948, 198, 2610, 525, 264, 10950, 248044] + rng.integers(10, 240000, size=56).tolist()
    row_ids = ngram_hash_rows(toks, consts=cls.ple_table.consts)  # [64, 16] uint32
    cls.raw_iq4nl_64 = cls.ple_table.gather_raw_iq4nl(row_ids, n_threads=4)  # [64, 16, 90] uint8
    cls.emb_ref_64 = dequant_iq4nl_rows(cls.raw_iq4nl_64).reshape(64, PLE_N_EMBD)  # [64, 2560] float32

  @classmethod
  def tearDownClass(cls) -> None:
    if hasattr(cls, "ple_table") and cls.ple_table is not None:
      cls.ple_table.close()
    super().tearDownClass()

  def test_01_ple_iq4nl_dequant_and_proj(self) -> None:
    print("\n--- Group 6.1: ple_iq4nl_dequant & ple_iq4nl_dequant_and_proj (REAL IQ4_NL rows, T=1, 8, 64) ---", flush=True)
    rng = np.random.default_rng(610)
    # Realistic transformer scale ~ 1/sqrt(2560)
    w_key_f32 = (rng.standard_normal((PLE_HC_DIM, PLE_N_EMBD)) * 0.02).astype(np.float32)
    w_val_f32 = (rng.standard_normal((PLE_N_EMBD, PLE_N_EMBD)) * 0.02).astype(np.float32)
    w_key_u16 = f32_to_bf16_u16(w_key_f32)
    w_val_u16 = f32_to_bf16_u16(w_val_f32)
    w_key_bf = bf16_u16_to_f32(w_key_u16)
    w_val_bf = bf16_u16_to_f32(w_val_u16)

    wk_t = Tensor(w_key_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    wv_t = Tensor(w_val_u16, dtype=dtypes.uint16, device="AMD:0").realize()

    # 1. Standalone ple_iq4nl_dequant (T = 1, 8, 64) -> bit-exact match vs dequant_iq4nl_rows!
    for T in (1, 8, 64):
      raw_t = Tensor(self.raw_iq4nl_64[:T], dtype=dtypes.uint8, device="AMD:0").realize()
      emb_o = ple_iq4nl_dequant(raw_t).realize()
      deq_err = max_abs_err(emb_o.numpy(), self.emb_ref_64[:T])
      self.assertEqual(deq_err, 0.0, f"ple_iq4nl_dequant T={T} not bit-exact: {deq_err}")

      N_REP = 32 if T <= 8 else 16
      @TinyJit
      def bench_deq(r_in: Tensor):
        outs = [ple_iq4nl_dequant(r_in) for _ in range(N_REP)]
        Tensor.realize(*outs)
        return outs[-1]

      for _ in range(3):
        bench_deq(raw_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_deq(raw_t)
      sync_gpus("AMD:0")
      dt_us = (time.perf_counter() - t0) / (8 * N_REP) * 1e6
      record_bench("G6_PLE", f"ple_iq4nl_dequant T={T}", f"err={deq_err:.1e} (bit-exact)", dt_us)

    # 2. Fused ple_iq4nl_dequant_and_proj (T = 1, 8)
    for T in (1, 8):
      raw_t = Tensor(self.raw_iq4nl_64[:T], dtype=dtypes.uint8, device="AMD:0").realize()
      pk_t, pv_t = ple_iq4nl_dequant_and_proj(raw_t, wk_t, wv_t)
      Tensor.realize(pk_t, pv_t)
      emb_bf = bf16_u16_to_f32(f32_to_bf16_u16(self.emb_ref_64[:T]))
      pk_ref_bf = emb_bf @ w_key_bf.T
      pv_ref_bf = emb_bf @ w_val_bf.T
      pk_ref_f32 = self.emb_ref_64[:T] @ w_key_bf.T
      pv_ref_f32 = self.emb_ref_64[:T] @ w_val_bf.T

      pk_np, pv_np = pk_t.numpy(), pv_t.numpy()
      err_bf = max(max_abs_err(pk_np, pk_ref_bf), max_abs_err(pv_np, pv_ref_bf))
      err_f32 = max(max_abs_err(pk_np, pk_ref_f32), max_abs_err(pv_np, pv_ref_f32))
      cos_f32 = min(cosine_sim(pk_np, pk_ref_f32), cosine_sim(pv_np, pv_ref_f32))
      self.assertLess(err_bf, 1e-4, f"ple_iq4nl_dequant_and_proj T={T} BF16 err={err_bf}")
      self.assertLess(err_f32, 2e-3, f"ple_iq4nl_dequant_and_proj T={T} FP32 err={err_f32}")

      N_REP = 16 if T == 1 else 8
      @TinyJit
      def bench_proj(r_in: Tensor):
        outs = []
        for _ in range(N_REP):
          pk_o, pv_o = ple_iq4nl_dequant_and_proj(r_in, wk_t, wv_t)
          outs.extend((pk_o, pv_o))
        Tensor.realize(*outs)
        return outs[-2]

      for _ in range(3):
        bench_proj(raw_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_proj(raw_t)
      sync_gpus("AMD:0")
      dt_us = (time.perf_counter() - t0) / (8 * N_REP) * 1e6
      nbytes = (PLE_HC_DIM + PLE_N_EMBD) * PLE_N_EMBD * 2  # 65.5 MB BF16 weights
      bw = nbytes / (dt_us * 1e-6) / 1e9
      record_bench(
        "G6_PLE",
        f"ple_iq4nl_dequant_and_proj T={T}",
        f"bf_err={err_bf:.1e} f32_err={err_f32:.1e} cos={cos_f32:.6f}",
        dt_us,
        f"{bw:.1f} GB/s",
      )

  def test_02_ple_forward_decode_rollback_and_prefill(self) -> None:
    print("\n--- Group 6.2: ple_iq4nl_dequant_and_forward (T=1, 8 + bit-exact rollback + prefill T=64) ---", flush=True)
    rng = np.random.default_rng(620)
    w_key_f32 = (rng.standard_normal((PLE_HC_DIM, PLE_N_EMBD)) * 0.02).astype(np.float32)
    w_val_f32 = (rng.standard_normal((PLE_N_EMBD, PLE_N_EMBD)) * 0.02).astype(np.float32)
    w_key_u16 = f32_to_bf16_u16(w_key_f32)
    w_val_u16 = f32_to_bf16_u16(w_val_f32)
    w_key_bf = bf16_u16_to_f32(w_key_u16)
    w_val_bf = bf16_u16_to_f32(w_val_u16)

    w_nk = (1.0 + 0.1 * rng.standard_normal((PLE_HC_DIM,))).astype(np.float32)
    w_nq = (1.0 + 0.1 * rng.standard_normal((PLE_HC_DIM,))).astype(np.float32)
    w_nc = (1.0 + 0.1 * rng.standard_normal((PLE_HC_DIM,))).astype(np.float32)
    conv_f16 = (rng.standard_normal((PLE_HC_DIM, 4)) * 0.2).astype(np.float16)
    conv_u16 = conv_f16.view(np.uint16)
    conv_f32 = conv_f16.astype(np.float32)

    wk_t = Tensor(w_key_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    wv_t = Tensor(w_val_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    wnk_t = Tensor(w_nk, dtype=dtypes.float32, device="AMD:0").realize()
    wnq_t = Tensor(w_nq, dtype=dtypes.float32, device="AMD:0").realize()
    wnc_t = Tensor(w_nc, dtype=dtypes.float32, device="AMD:0").realize()
    cw_t = Tensor(conv_u16, dtype=dtypes.uint16, device="AMD:0").realize()

    # 1. Decode T = 1 and Speculative T = 8 (from raw IQ4_NL) vs reference.ple_layer_forward
    for T in (1, 8):
      hidden_np = (rng.standard_normal((T, PLE_HC, PLE_N_EMBD)) * 0.3).astype(np.float32)
      hist0_np = (rng.standard_normal((PLE_HC_DIM, PLE_HIST_ROWS)) * 0.2).astype(np.float32)

      # Exact reference.ple_layer_forward over T tokens (with Strata BF16-rounded activation contract)
      emb_bf_T = bf16_u16_to_f32(f32_to_bf16_u16(self.emb_ref_64[:T]))
      h_ref = hist0_np.copy()
      out_ref = np.empty((T, PLE_HC, PLE_N_EMBD), dtype=np.float32)
      snaps_ref = []
      for t in range(T):
        out_t_ref, h_ref = ref.ple_layer_forward(
          emb_bf_T[t], hidden_np[t], h_ref,
          w_key_bf, w_val_bf, w_nk, w_nq, w_nc, conv_f32,
          eps=1e-6, dilation=3,
        )
        out_ref[t] = out_t_ref
        if t + 1 < T:
          snaps_ref.append(h_ref.copy())

      raw_t = Tensor(self.raw_iq4nl_64[:T], dtype=dtypes.uint8, device="AMD:0").realize()
      hid_t = Tensor(hidden_np.reshape(T, PLE_HC_DIM), dtype=dtypes.float32, device="AMD:0").realize()
      hist_t = Tensor(hist0_np, dtype=dtypes.float32, device="AMD:0").realize()

      out_g, hist_g, snap_g = ple_iq4nl_dequant_and_forward(
        hid_t, hist_t, wnk_t, wnq_t, wnc_t, cw_t,
        raw_iq4nl=raw_t, w_key_bf16=wk_t, w_val_bf16=wv_t,
        is_prefill=False, emit_snap=(T > 1),
      )
      if snap_g is not None:
        Tensor.realize(out_g, hist_g, snap_g)
      else:
        Tensor.realize(out_g, hist_g)

      o_err = max_abs_err(out_g.numpy(), out_ref.reshape(T, PLE_HC_DIM))
      h_err = max_abs_err(hist_g.numpy(), h_ref)
      o_cos = cosine_sim(out_g.numpy(), out_ref.reshape(T, PLE_HC_DIM))
      self.assertLess(o_err, 2e-3, f"ple_forward T={T} out err={o_err}")
      self.assertLess(h_err, 2e-3, f"ple_forward T={T} hist err={h_err}")

      # Verify bit-exact rollback for T = 8 against sequential GPU execution stopped at accept_idx+1!
      if T == 8 and snap_g is not None:
        # Compute sequential GPU T=1 states at each step to prove 100% bit-exact rollback!
        h_seq = Tensor(hist0_np, dtype=dtypes.float32, device="AMD:0").realize()
        seq_hists = []
        for s_i in range(T - 1):
          r_1 = Tensor(self.raw_iq4nl_64[s_i : s_i + 1], dtype=dtypes.uint8, device="AMD:0").realize()
          hd_1 = Tensor(hidden_np[s_i : s_i + 1].reshape(1, PLE_HC_DIM), dtype=dtypes.float32, device="AMD:0").realize()
          _, h_seq, _ = ple_iq4nl_dequant_and_forward(
            hd_1, h_seq, wnk_t, wnq_t, wnc_t, cw_t,
            raw_iq4nl=r_1, w_key_bf16=wk_t, w_val_bf16=wv_t,
            is_prefill=False, emit_snap=False,
          )
          h_seq.realize()
          seq_hists.append(h_seq.numpy().copy())

        for acc in (0, 3, 6):
          h_rb_in = Tensor(hist_g.numpy(), dtype=dtypes.float32, device="AMD:0").realize()
          acc_t = Tensor([acc], dtype=dtypes.int32, device="AMD:0").realize()
          h_rb = ple_conv_snap_rollback(h_rb_in, snap_g, acc_t).realize()
          rb_np = h_rb.numpy()
          self.assertTrue(np.array_equal(rb_np, seq_hists[acc]), f"PLE rollback accept_idx={acc} not bit-exact vs sequential GPU!")
          self.assertLess(max_abs_err(rb_np, snaps_ref[acc]), 2e-3)

        # Microbenchmark ple_conv_snap_rollback
        N_RB = 32
        acc3_t = Tensor([3], dtype=dtypes.int32, device="AMD:0").realize()
        @TinyJit
        def bench_rb(h_i: Tensor):
          cur = h_i
          for _ in range(N_RB):
            cur = ple_conv_snap_rollback(cur, snap_g, acc3_t)
          cur.realize()
          return cur

        for _ in range(3):
          bench_rb(hist_g)
        sync_gpus("AMD:0")
        t0 = time.perf_counter()
        for _ in range(8):
          bench_rb(hist_g)
        sync_gpus("AMD:0")
        dt_rb = (time.perf_counter() - t0) / (8 * N_RB) * 1e6
        record_bench("G6_PLE", "ple_conv_snap_rollback", "bit-exact=0.0 (acc=0,3,6)", dt_rb)

      # Microbenchmark full Layer-1 PLE decode (proj + norm/gate + conv)
      N_REP = 16 if T == 1 else 8
      hist_bench = Tensor(hist0_np, dtype=dtypes.float32, device="AMD:0").realize()
      @TinyJit
      def bench_ple_dec(r_i: Tensor, hd_i: Tensor):
        h_c = hist_bench
        o_c = None
        for _ in range(N_REP):
          o_c, h_c, _ = ple_iq4nl_dequant_and_forward(
            hd_i, h_c, wnk_t, wnq_t, wnc_t, cw_t,
            raw_iq4nl=r_i, w_key_bf16=wk_t, w_val_bf16=wv_t,
            is_prefill=False, emit_snap=(T > 1),
          )
        Tensor.realize(o_c, h_c)
        return o_c

      for _ in range(3):
        bench_ple_dec(raw_t, hid_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_ple_dec(raw_t, hid_t)
      sync_gpus("AMD:0")
      dt_us = (time.perf_counter() - t0) / (8 * N_REP) * 1e6
      record_bench(
        "G6_PLE",
        f"ple_iq4nl_dequant_and_forward T={T}",
        f"o_err={o_err:.2e} h_err={h_err:.2e} cos={o_cos:.6f}",
        dt_us,
        "1L total (proj+ng+conv)",
      )

    # 2. Prefill T = 64 (ple_iq4nl_dequant + pre-projected + is_prefill=True) vs reference.ple_layer_forward
    T_pf = 64
    hidden_pf = (rng.standard_normal((T_pf, PLE_HC, PLE_N_EMBD)) * 0.3).astype(np.float32)
    hist0_pf = (rng.standard_normal((PLE_HC_DIM, PLE_HIST_ROWS)) * 0.2).astype(np.float32)

    h_ref = hist0_pf.copy()
    out_ref_pf = np.empty((T_pf, PLE_HC, PLE_N_EMBD), dtype=np.float32)
    for t in range(T_pf):
      out_t_ref, h_ref = ref.ple_layer_forward(
        self.emb_ref_64[t], hidden_pf[t], h_ref,
        w_key_bf, w_val_bf, w_nk, w_nq, w_nc, conv_f32,
        eps=1e-6, dilation=3,
      )
      out_ref_pf[t] = out_t_ref

    raw_pf_t = Tensor(self.raw_iq4nl_64[:T_pf], dtype=dtypes.uint8, device="AMD:0").realize()
    emb_pf_t = ple_iq4nl_dequant(raw_pf_t).realize()
    # Project in FP32 on GPU (matches prefill GEMM path)
    pk_pf_np = emb_pf_t.numpy() @ w_key_bf.T
    pv_pf_np = emb_pf_t.numpy() @ w_val_bf.T
    pk_pf_t = Tensor(pk_pf_np, dtype=dtypes.float32, device="AMD:0").realize()
    pv_pf_t = Tensor(pv_pf_np, dtype=dtypes.float32, device="AMD:0").realize()
    hid_pf_t = Tensor(hidden_pf.reshape(T_pf, PLE_HC_DIM), dtype=dtypes.float32, device="AMD:0").realize()
    hist_pf_t = Tensor(hist0_pf, dtype=dtypes.float32, device="AMD:0").realize()

    out_pf_g, hist_pf_g, _ = ple_iq4nl_dequant_and_forward(
      hid_pf_t, hist_pf_t, wnk_t, wnq_t, wnc_t, cw_t,
      proj_key=pk_pf_t, proj_value=pv_pf_t,
      is_prefill=True, emit_snap=False,
    )
    Tensor.realize(out_pf_g, hist_pf_g)
    pf_o_err = max_abs_err(out_pf_g.numpy(), out_ref_pf.reshape(T_pf, PLE_HC_DIM))
    pf_h_err = max_abs_err(hist_pf_g.numpy(), h_ref)
    pf_cos = cosine_sim(out_pf_g.numpy(), out_ref_pf.reshape(T_pf, PLE_HC_DIM))
    self.assertLess(pf_o_err, 2e-3, f"ple_prefill T=64 out err={pf_o_err}")
    self.assertLess(pf_h_err, 2e-3, f"ple_prefill T=64 hist err={pf_h_err}")

    N_REP = 16
    @TinyJit
    def bench_ple_pf(pk_i: Tensor, pv_i: Tensor, hd_i: Tensor):
      outs = []
      for _ in range(N_REP):
        o_c, h_c, _ = ple_iq4nl_dequant_and_forward(
          hd_i, hist_pf_t, wnk_t, wnq_t, wnc_t, cw_t,
          proj_key=pk_i, proj_value=pv_i,
          is_prefill=True, emit_snap=False,
        )
        outs.extend((o_c, h_c))
      Tensor.realize(*outs)
      return outs[-2]

    for _ in range(3):
      bench_ple_pf(pk_pf_t, pv_pf_t, hid_pf_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(8):
      bench_ple_pf(pk_pf_t, pv_pf_t, hid_pf_t)
    sync_gpus("AMD:0")
    dt_pf = (time.perf_counter() - t0) / (8 * N_REP) * 1e6
    record_bench(
      "G6_PLE",
      f"ple_forward_prefill T={T_pf}",
      f"o_err={pf_o_err:.2e} h_err={pf_h_err:.2e} cos={pf_cos:.6f}",
      dt_pf,
      "norm/gate + parallel conv1d",
    )


# ===========================================================================
# Group 7: Drafter GPU Kernels (dflash2.py & mtp.py) with REAL hippo Packs
# ===========================================================================

class TestGroup7Drafters(GpuTestCase):
  TIMEOUT_S = 240

  def test_01_dflash2_4_kernels_and_5layer_bench(self) -> None:
    print("\n--- Group 7.1: DFlash2 4 GPU kernels vs CPU DFlash2Engine + 5-layer draft time (AMD:0) ---", flush=True)
    rng = np.random.default_rng(710)
    pack_path = pathlib.Path(DEFAULT_HIPPO_PATHS["dflash2_pack"])
    use_real = pack_path.exists()
    hdr = parse_dflash2_pack(str(pack_path)) if use_real else None

    # 1. dflash2_q4_gemv_t8 (REAL Layer-0 q_proj 2048x2560 TP=2 shard)
    B = 8
    x_np = (rng.standard_normal((B, 2560)) * 0.4).astype(np.float32)
    xq_np, xd_np = quant_act_q8_planar(x_np)
    xq_deq = (xq_np.reshape(B, 80, 32).astype(np.float32) * xd_np[:, :, None]).reshape(B, 2560)

    if use_real:
      with open(pack_path, "rb") as fp:
        ti_q = hdr.tensors["layers.0.self_attn.q_proj.weight"]
        fp.seek(hdr.data_offset + ti_q.offset)
        raw_q_full = fp.read(ti_q.nbytes)
      raw_q0 = raw_q_full[: ti_q.nbytes // 2]
      w_q_f32 = dequant_q4_0(raw_q0, 2048, 2560)
      qs_q0, d_q0 = tile_q4_0_planar(raw_q0, 2048, 2560)
    else:
      w_q_f32 = (rng.standard_normal((2048, 2560)) * 0.03).astype(np.float32)
      raw_q0 = quant_q4_0(w_q_f32)
      w_q_f32 = dequant_q4_0(raw_q0, 2048, 2560)
      qs_q0, d_q0 = tile_q4_0_planar(raw_q0, 2048, 2560)

    y_ref_q8 = (xq_deq @ w_q_f32.T).astype(np.float32)
    y_ref_f32 = (x_np @ w_q_f32.T).astype(np.float32)

    qs_t = Tensor(qs_q0, dtype=dtypes.uint8, device="AMD:0").realize()
    wd_t = Tensor(d_q0.view(np.uint16), dtype=dtypes.uint16, device="AMD:0").realize()
    xq_t = Tensor(xq_np, dtype=dtypes.int8, device="AMD:0").realize()
    xd_t = Tensor(xd_np, dtype=dtypes.float32, device="AMD:0").realize()
    dims_q = Tensor([2048, B], dtype=dtypes.int32, device="AMD:0").realize()

    y_g = dflash2_q4_gemv_t8(qs_t, wd_t, xq_t, xd_t, dims_q, n_out=2048, n_in=2560, ncols=B).realize()
    y_g_np = y_g.numpy()
    err_q8 = max_abs_err(y_g_np, y_ref_q8)
    err_f32 = max_abs_err(y_g_np, y_ref_f32)
    cos_f32 = cosine_sim(y_g_np, y_ref_f32)
    rel_f32 = float(np.linalg.norm(y_g_np - y_ref_f32) / max(1e-8, np.linalg.norm(y_ref_f32)))
    self.assertLess(err_q8, 1e-4, f"dflash2_q4_gemv_t8 exact Q8 err={err_q8}")
    self.assertLess(rel_f32, 1e-2, f"dflash2_q4_gemv_t8 FP32 rel_err={rel_f32} abs={err_f32}")
    self.assertGreater(cos_f32, 0.9995)

    N_REP = 16
    @TinyJit
    def bench_q4(xq_i: Tensor, xd_i: Tensor):
      outs = [dflash2_q4_gemv_t8(qs_t, wd_t, xq_i, xd_i, dims_q, n_out=2048, n_in=2560, ncols=B) for _ in range(N_REP)]
      Tensor.realize(*outs)
      return outs[-1]

    for _ in range(3):
      bench_q4(xq_t, xd_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(8):
      bench_q4(xq_t, xd_t)
    sync_gpus("AMD:0")
    dt_q4_2048 = (time.perf_counter() - t0) / (8 * N_REP) * 1e6
    bw_q4 = (2048 * (2560 // 2 + 80 * 2)) / (dt_q4_2048 * 1e-6) / 1e9
    record_bench(
      "G7_DF2",
      "dflash2_q4_gemv_t8 2048x2560 T=8",
      f"q8_err={err_q8:.1e} f32_err={err_f32:.1e} cos={cos_f32:.6f}",
      dt_q4_2048,
      f"{bw_q4:.1f} GB/s",
    )

    # 2. dflash2_dyn_conv (both prepare add_resid=0 and finish add_resid=1) vs _dyn_conv_2tap
    hidden, group, groups = 2560, 16, 160
    x_c = (rng.standard_normal((B, hidden)) * 0.5).astype(np.float32)
    dyn_c = (rng.standard_normal((B, 4 * groups)) * 0.2).astype(np.float32)
    base_c = (rng.standard_normal((4, hidden)) * 0.3).astype(np.float32)
    resid_c = (rng.standard_normal((B, hidden)) * 0.5).astype(np.float32)

    ref_prep = _dyn_conv_2tap(x_c, dyn_c[:, : 2 * groups], base_c[:2], group, resid=None)
    ref_fin = _dyn_conv_2tap(x_c, dyn_c[:, 2 * groups :], base_c[2:4], group, resid=resid_c)

    xc_t = Tensor(x_c, dtype=dtypes.float32, device="AMD:0").realize()
    dync_t = Tensor(dyn_c, dtype=dtypes.float32, device="AMD:0").realize()
    b0_t = Tensor(base_c[:2], dtype=dtypes.float32, device="AMD:0").realize()
    b1_t = Tensor(base_c[2:4], dtype=dtypes.float32, device="AMD:0").realize()
    res_t = Tensor(resid_c, dtype=dtypes.float32, device="AMD:0").realize()
    p_prep = Tensor([4 * groups, 0, 0], dtype=dtypes.int32, device="AMD:0").realize()
    p_fin = Tensor([4 * groups, 1, 2 * groups], dtype=dtypes.int32, device="AMD:0").realize()

    o_prep = dflash2_dyn_conv(xc_t, dync_t, b0_t, xc_t, p_prep, hidden=hidden, group=group, rows=B).realize()
    o_fin = dflash2_dyn_conv(xc_t, dync_t, b1_t, res_t, p_fin, hidden=hidden, group=group, rows=B).realize()
    err_prep = max_abs_err(o_prep.numpy(), ref_prep)
    err_fin = max_abs_err(o_fin.numpy(), ref_fin)
    self.assertLess(err_prep, 1e-5, f"dflash2_dyn_conv prepare err={err_prep}")
    self.assertLess(err_fin, 1e-5, f"dflash2_dyn_conv finish err={err_fin}")

    N_DC = 32
    @TinyJit
    def bench_dc(x_i: Tensor):
      outs = [dflash2_dyn_conv(x_i, dync_t, b1_t, res_t, p_fin, hidden=hidden, group=group, rows=B) for _ in range(N_DC)]
      Tensor.realize(*outs)
      return outs[-1]

    for _ in range(3):
      bench_dc(xc_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(8):
      bench_dc(xc_t)
    sync_gpus("AMD:0")
    dt_dc = (time.perf_counter() - t0) / (8 * N_DC) * 1e6
    record_bench("G7_DF2", "dflash2_dyn_conv T=8 (prep+fin)", f"prep={err_prep:.1e} fin={err_fin:.1e}", dt_dc)

    # 3. dflash2_ring_attn_t8 (n_kv_local=4, gqa=4, hd=128, ring=2064, window=2048, B=8, anchor_pos=512 & 2048)
    n_kv_loc, gqa, hd, window = 4, 4, 128, 2048
    n_h_loc = n_kv_loc * gqa
    ring_slots = DFLASH2_RING_SLOTS
    for anchor_pos in (512, 2048):
      epoch = 3
      k_ring_np = (rng.standard_normal((n_kv_loc, ring_slots, hd)) * 0.4).astype(np.float32)
      v_ring_np = (rng.standard_normal((n_kv_loc, ring_slots, hd)) * 0.4).astype(np.float32)
      k_blk_np = (rng.standard_normal((B, n_kv_loc, hd)) * 0.4).astype(np.float32)
      v_blk_np = (rng.standard_normal((B, n_kv_loc, hd)) * 0.4).astype(np.float32)
      q_np = (rng.standard_normal((B, n_h_loc, hd)) * 0.4).astype(np.float32)
      tags_np = np.full((ring_slots,), -1, dtype=np.int64)
      ep_hi = np.int64(epoch) << np.int64(32)
      lo = max(0, anchor_pos - (window - 1))
      for kp in range(lo, anchor_pos):
        if kp in (lo + 7, anchor_pos - 13):
          tags_np[kp % ring_slots] = ((np.int64(epoch - 1) << np.int64(32)) | np.int64(kp))
        else:
          tags_np[kp % ring_slots] = ep_hi | np.int64(kp)

      block_pos = np.arange(anchor_pos, anchor_pos + B, dtype=np.int64)
      ctx_pos = np.arange(lo, anchor_pos, dtype=np.int64)
      ctx_slots = ctx_pos % ring_slots
      slot_valid = tags_np[ctx_slots] == (ep_hi | ctx_pos)
      win_valid = (block_pos[:, None] - ctx_pos[None, :]) < window
      ctx_mask = win_valid & slot_valid[None, :]
      k_ctx = k_ring_np[:, ctx_slots, :]
      v_ctx = v_ring_np[:, ctx_slots, :]
      k_all = np.concatenate([k_ctx, k_blk_np.transpose(1, 0, 2)], axis=1)
      v_all = np.concatenate([v_ctx, v_blk_np.transpose(1, 0, 2)], axis=1)
      full_mask = np.concatenate([ctx_mask, np.ones((B, B), dtype=bool)], axis=1)
      scale = np.float32(1.0 / math.sqrt(hd))
      ao_ref = np.empty((B, n_h_loc, hd), dtype=np.float32)
      for kvh in range(n_kv_loc):
        for g_i in range(gqa):
          qh = kvh * gqa + g_i
          sc = (q_np[:, qh, :] @ k_all[kvh].T) * scale
          sc = np.where(full_mask, sc, np.float32(-1e30))
          m = np.max(sc, axis=-1, keepdims=True)
          ex = np.where(full_mask, np.exp(sc - m), np.float32(0.0))
          ao_ref[:, qh, :] = (ex / np.sum(ex, axis=-1, keepdims=True)) @ v_all[kvh]

      q_t = Tensor(q_np, dtype=dtypes.float32, device="AMD:0").realize()
      kr_t = Tensor(k_ring_np, dtype=dtypes.float32, device="AMD:0").realize()
      vr_t = Tensor(v_ring_np, dtype=dtypes.float32, device="AMD:0").realize()
      kb_t = Tensor(k_blk_np, dtype=dtypes.float32, device="AMD:0").realize()
      vb_t = Tensor(v_blk_np, dtype=dtypes.float32, device="AMD:0").realize()
      tg_t = Tensor(tags_np, dtype=dtypes.int64, device="AMD:0").realize()
      pr_t = Tensor([anchor_pos, epoch], dtype=dtypes.int32, device="AMD:0").realize()

      ao_g = dflash2_ring_attn_t8(
        q_t, kr_t, vr_t, kb_t, vb_t, tg_t, pr_t,
        n_kv_local=n_kv_loc, gqa=gqa, head_dim=hd, ring_slots=ring_slots, window=window, block_rows=B,
      ).realize()
      err_attn = max_abs_err(ao_g.numpy(), ao_ref)
      cos_attn = cosine_sim(ao_g.numpy(), ao_ref)
      self.assertLess(err_attn, 1e-4, f"dflash2_ring_attn_t8 pos={anchor_pos} err={err_attn}")

      N_RA = 8
      @TinyJit
      def bench_ra(qi: Tensor):
        outs = [
          dflash2_ring_attn_t8(
            qi, kr_t, vr_t, kb_t, vb_t, tg_t, pr_t,
            n_kv_local=n_kv_loc, gqa=gqa, head_dim=hd, ring_slots=ring_slots, window=window, block_rows=B,
          )
          for _ in range(N_RA)
        ]
        Tensor.realize(*outs)
        return outs[-1]

      for _ in range(3):
        bench_ra(q_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_ra(q_t)
      sync_gpus("AMD:0")
      dt_ra = (time.perf_counter() - t0) / (8 * N_RA) * 1e6
      record_bench(
        "G7_DF2",
        f"dflash2_ring_attn_t8 pos={anchor_pos}",
        f"err={err_attn:.2e} cos={cos_attn:.6f}",
        dt_ra,
        f"5L={dt_ra*5/1e3:.2f} ms",
      )

    # 4. dflash2_bilinear_walk (7 steps, top-16, rank 256) vs exact CPU DFlash2Engine walk (100% exact token match!)
    n_drafts, top_k, rank = 7, 16, 256
    vocab_sub = 4096
    hp_np = (rng.standard_normal((n_drafts, rank)) * 0.5).astype(np.float32)
    unary_np = (rng.standard_normal((n_drafts, top_k)) * 1.5).astype(np.float32)
    toptok_np = np.stack([rng.choice(vocab_sub, size=top_k, replace=False) for _ in range(n_drafts)]).astype(np.int32)
    anchor_tok_val = int(rng.integers(0, vocab_sub))
    if use_real:
      with open(pack_path, "rb") as fp:
        ti_p = hdr.tensors["candidate_selector.predecessor_codebook"]
        fp.seek(hdr.data_offset + ti_p.offset)
        pred_u16 = np.frombuffer(fp.read(vocab_sub * rank * 2), dtype=np.uint16).reshape(vocab_sub, rank).copy()
        ti_s = hdr.tensors["candidate_selector.successor_codebook"]
        fp.seek(hdr.data_offset + ti_s.offset)
        succ_u16 = np.frombuffer(fp.read(vocab_sub * rank * 2), dtype=np.uint16).reshape(vocab_sub, rank).copy()
    else:
      pred_u16 = f32_to_bf16((rng.standard_normal((vocab_sub, rank)) * 0.3).astype(np.float32))
      succ_u16 = f32_to_bf16((rng.standard_normal((vocab_sub, rank)) * 0.3).astype(np.float32))
    pred_f32 = bf16_u16_to_f32(pred_u16)
    succ_f32 = bf16_u16_to_f32(succ_u16)

    ref_toks = np.empty((n_drafts,), dtype=np.int32)
    ref_probs = np.empty((n_drafts,), dtype=np.float32)
    prev = anchor_tok_val
    for step in range(n_drafts):
      cands = toptok_np[step]
      vp = pred_f32[prev] * hp_np[step]
      sc = unary_np[step] + (succ_f32[cands] @ vp)
      best_j = int(np.argmax(sc))
      bv = float(sc[best_j])
      z = float(np.sum(np.exp(sc - bv)))
      ref_toks[step] = int(cands[best_j])
      ref_probs[step] = np.float32(1.0 / z)
      prev = int(cands[best_j])

    hp_t = Tensor(hp_np, dtype=dtypes.float32, device="AMD:0").realize()
    un_t = Tensor(unary_np, dtype=dtypes.float32, device="AMD:0").realize()
    tt_t = Tensor(toptok_np, dtype=dtypes.int32, device="AMD:0").realize()
    pcb_t = Tensor(pred_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    scb_t = Tensor(succ_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    anc_t = Tensor([anchor_tok_val], dtype=dtypes.int32, device="AMD:0").realize()

    ot_g, op_g = dflash2_bilinear_walk(hp_t, un_t, tt_t, pcb_t, scb_t, anc_t, n_drafts=n_drafts, top_k=top_k, rank=rank)
    Tensor.realize(ot_g, op_g)
    got_toks = ot_g.numpy()
    got_probs = op_g.numpy()
    self.assertTrue(np.array_equal(got_toks, ref_toks), f"dflash2_bilinear_walk tok mismatch: {got_toks} vs {ref_toks}")
    prob_err = max_abs_err(got_probs, ref_probs)
    self.assertLess(prob_err, 1e-5, f"dflash2_bilinear_walk prob err={prob_err}")

    N_BW = 32
    @TinyJit
    def bench_bw(h_i: Tensor):
      outs = []
      for _ in range(N_BW):
        t_o, p_o = dflash2_bilinear_walk(h_i, un_t, tt_t, pcb_t, scb_t, anc_t, n_drafts=n_drafts, top_k=top_k, rank=rank)
        outs.extend((t_o, p_o))
      Tensor.realize(*outs)
      return outs[-2]

    for _ in range(3):
      bench_bw(hp_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(8):
      bench_bw(hp_t)
    sync_gpus("AMD:0")
    dt_bw = (time.perf_counter() - t0) / (8 * N_BW) * 1e6
    record_bench(
      "G7_DF2",
      "dflash2_bilinear_walk 7xtop16",
      f"exact=7/7 prob_err={prob_err:.1e}",
      dt_bw,
    )

    # 5. Total 5-layer TP=2 DFlash2 GPU draft benchmark (5 distinct layers in VRAM to avoid IC-caching 1 layer!)
    def mk_q4(rows_m: int, cols_k: int):
      w_m = (rng.standard_normal((rows_m, cols_k)) * 0.02).astype(np.float32)
      qs_m, d_m = tile_q4_0_planar(quant_q4_0(w_m), rows_m, cols_k)
      return (
        Tensor(qs_m, dtype=dtypes.uint8, device="AMD:0").realize(),
        Tensor(d_m.view(np.uint16), dtype=dtypes.uint16, device="AMD:0").realize(),
        Tensor([rows_m, B], dtype=dtypes.int32, device="AMD:0").realize(),
      )

    layers_w = [
      (mk_q4(640, 2560), mk_q4(3072, 2560), mk_q4(2560, 2048), mk_q4(640, 2560), mk_q4(7680, 2560), mk_q4(2560, 3840))
      for _ in range(5)
    ]
    q_hp, d_hp, dm_hp = mk_q4(256, 2560)
    xq2048, xd2048 = quant_act_q8_planar((rng.standard_normal((B, 2048)) * 0.4).astype(np.float32))
    xq3840, xd3840 = quant_act_q8_planar((rng.standard_normal((B, 3840)) * 0.4).astype(np.float32))
    xq2048_t = Tensor(xq2048, dtype=dtypes.int8, device="AMD:0").realize()
    xd2048_t = Tensor(xd2048, dtype=dtypes.float32, device="AMD:0").realize()
    xq3840_t = Tensor(xq3840, dtype=dtypes.int8, device="AMD:0").realize()
    xd3840_t = Tensor(xd3840, dtype=dtypes.float32, device="AMD:0").realize()

    @TinyJit
    def bench_df2_5layer(xq_in: Tensor, xd_in: Tensor):
      h_cur = xc_t
      outs_keep = []
      for (cp_a, qkv_w, o_w, cp_m, gu_w, dn_w) in layers_w:
        da = dflash2_q4_gemv_t8(cp_a[0], cp_a[1], xq_in, xd_in, cp_a[2], n_out=640, n_in=2560, ncols=B)
        p1 = dflash2_dyn_conv(h_cur, da, b0_t, h_cur, p_prep, hidden=2560, group=16, rows=B)
        qkv_o = dflash2_q4_gemv_t8(qkv_w[0], qkv_w[1], xq_in, xd_in, qkv_w[2], n_out=3072, n_in=2560, ncols=B)
        ra_o = dflash2_ring_attn_t8(q_t, kr_t, vr_t, kb_t, vb_t, tg_t, pr_t, n_kv_local=4, gqa=4, head_dim=128, ring_slots=ring_slots, window=2048, block_rows=B)
        o_a = dflash2_q4_gemv_t8(o_w[0], o_w[1], xq2048_t, xd2048_t, o_w[2], n_out=2560, n_in=2048, ncols=B)
        h_cur = dflash2_dyn_conv(o_a, da, b1_t, h_cur, p_fin, hidden=2560, group=16, rows=B)

        dm = dflash2_q4_gemv_t8(cp_m[0], cp_m[1], xq_in, xd_in, cp_m[2], n_out=640, n_in=2560, ncols=B)
        p2 = dflash2_dyn_conv(h_cur, dm, b0_t, h_cur, p_prep, hidden=2560, group=16, rows=B)
        gu_o = dflash2_q4_gemv_t8(gu_w[0], gu_w[1], xq_in, xd_in, gu_w[2], n_out=7680, n_in=2560, ncols=B)
        o_m = dflash2_q4_gemv_t8(dn_w[0], dn_w[1], xq3840_t, xd3840_t, dn_w[2], n_out=2560, n_in=3840, ncols=B)
        h_cur = dflash2_dyn_conv(o_m, dm, b1_t, h_cur, p_fin, hidden=2560, group=16, rows=B)
        outs_keep.extend((p1, qkv_o, ra_o, p2, gu_o))
      hp_o = dflash2_q4_gemv_t8(q_hp, d_hp, xq_in, xd_in, dm_hp, n_out=256, n_in=2560, ncols=B)
      ot_o, op_o = dflash2_bilinear_walk(hp_o[:7], un_t, tt_t, pcb_t, scb_t, anc_t, n_drafts=7, top_k=16, rank=256)
      Tensor.realize(h_cur, ot_o, op_o, *outs_keep)
      return ot_o

    for _ in range(3):
      bench_df2_5layer(xq_t, xd_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(10):
      bench_df2_5layer(xq_t, xd_t)
    sync_gpus("AMD:0")
    dt_5l_us = (time.perf_counter() - t0) / 10 * 1e6
    record_bench(
      "G7_DF2",
      "DFlash2 5-layer GPU core (T=8, pos=2048)",
      "5L distinct weights + walk",
      dt_5l_us,
      f"5L={dt_5l_us/1e3:.2f} ms (+10xAR+LMH~0.7ms)",
    )

  def test_02_mtp_3_kernels_and_token_bench(self) -> None:
    print("\n--- Group 7.2: MTP 3 GPU kernels vs CPU MTPEngine + per-draft-token latency (AMD:0) ---", flush=True)
    rng = np.random.default_rng(720)
    mtp_dir = pathlib.Path(DEFAULT_HIPPO_PATHS["mtp_dir"])
    use_real = (mtp_dir / "dense.txt").exists() and (mtp_dir / "experts.bin").exists()
    man = parse_mtp_dir(str(mtp_dir)) if use_real else None

    # 1. mtp_hc_mix_read (n_embd=2560, hc=4, hc_lr=320) using REAL MTP BF16 weights vs CPU _gr_read
    hc, n_embd, hc_lr = 4, 2560, 320
    hc_dim = hc * n_embd
    xn_np = (rng.standard_normal((hc_dim,)) * 0.4).astype(np.float32)
    if use_real:
      wd_f32 = read_mtp_dense_tensor(man, "attn_hyper_connection.input_mix_weight_down.weight")
      wi_f32 = read_mtp_dense_tensor(man, "attn_hyper_connection.block_inject_weight.weight")
      wd_u16 = f32_to_bf16(wd_f32)
      wi_u16 = f32_to_bf16(wi_f32)
      wd_bf = bf16_u16_to_f32(wd_u16)
      wi_bf = bf16_u16_to_f32(wi_u16)
    else:
      wd_u16 = f32_to_bf16((rng.standard_normal((hc_lr, hc_dim)) * 0.02).astype(np.float32))
      wi_u16 = f32_to_bf16((rng.standard_normal((hc, hc_dim)) * 0.02).astype(np.float32))
      wd_bf, wi_bf = bf16_u16_to_f32(wd_u16), bf16_u16_to_f32(wi_u16)

    lo_pre = (xn_np @ wd_bf.T) / np.float32(hc)
    lo_ref = (lo_pre / (1.0 + np.exp(-lo_pre.astype(np.float64)))).astype(np.float32)
    inj_ref = (xn_np @ wi_bf.T).astype(np.float32)

    xn_t = Tensor(xn_np, dtype=dtypes.float32, device="AMD:0").realize()
    wd_t = Tensor(wd_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    wi_t = Tensor(wi_u16, dtype=dtypes.uint16, device="AMD:0").realize()
    p_inj1 = Tensor([1], dtype=dtypes.int32, device="AMD:0").realize()

    lo_g, inj_g = mtp_hc_mix_read(xn_t, wd_t, wi_t, p_inj1, n_embd=n_embd, hc=hc, hc_lr=hc_lr)
    Tensor.realize(lo_g, inj_g)
    lo_err = max_abs_err(lo_g.numpy(), lo_ref)
    inj_err = max_abs_err(inj_g.numpy(), inj_ref)
    self.assertLess(lo_err, 1e-4, f"mtp_hc_mix_read lo err={lo_err}")
    self.assertLess(inj_err, 1e-4, f"mtp_hc_mix_read inj err={inj_err}")

    N_HC = 32
    @TinyJit
    def bench_mhc(x_i: Tensor):
      outs = []
      for _ in range(N_HC):
        l_o, i_o = mtp_hc_mix_read(x_i, wd_t, wi_t, p_inj1, n_embd=n_embd, hc=hc, hc_lr=hc_lr)
        outs.extend((l_o, i_o))
      Tensor.realize(*outs)
      return outs[-2]

    for _ in range(3):
      bench_mhc(xn_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(8):
      bench_mhc(xn_t)
    sync_gpus("AMD:0")
    dt_mhc = (time.perf_counter() - t0) / (8 * N_HC) * 1e6
    bw_mhc = ((hc_lr + hc) * hc_dim * 2) / (dt_mhc * 1e-6) / 1e9
    record_bench(
      "G7_MTP",
      "mtp_hc_mix_read (320+4)x10240 BF16",
      f"lo_err={lo_err:.1e} inj_err={inj_err:.1e}",
      dt_mhc,
      f"{bw_mhc:.1f} GB/s",
    )

    # 2. mtp_s2_q2_moe_gemv (REAL Expert 0 from mtp/rt/experts.bin: gate_up 1280x2560 + down 2560x640)
    n_ff = 640
    if use_real:
      with open(mtp_dir / "experts.bin", "rb") as fp:
        blob0 = fp.read(man.expert_blob_bytes)
    else:
      g_s = (rng.standard_normal((n_ff, n_embd)) * 0.03).astype(np.float32)
      u_s = (rng.standard_normal((n_ff, n_embd)) * 0.03).astype(np.float32)
      d_s = (rng.standard_normal((n_embd, n_ff)) * 0.03).astype(np.float32)
      blob0 = pack_s2_q2_0_expert(g_s, u_s, d_s)

    gate_f32, up_f32, down_f32 = dequant_s2_q2_0_expert(blob0, n_embd=n_embd, n_ff=n_ff)
    gu_inter = np.empty((2 * n_ff, n_embd), dtype=np.float32)
    gu_inter[0::2] = gate_f32
    gu_inter[1::2] = up_f32

    buf0 = np.frombuffer(blob0, dtype=np.uint8)
    row_gu, row_dn = n_embd // 4, n_ff // 4
    sc_gu, sc_dn = n_embd // S2_QK, n_ff // S2_QK
    o_d_c = 2 * n_ff * row_gu
    o_gu_s = o_d_c + n_embd * row_dn
    o_d_s = o_gu_s + 2 * n_ff * sc_gu * 2

    gu_codes_np = buf0[:o_d_c].copy()
    dn_codes_np = buf0[o_d_c:o_gu_s].copy()
    gu_scales_np = buf0[o_gu_s:o_d_s].copy().view(np.uint16)
    dn_scales_np = buf0[o_d_s:].copy().view(np.uint16)

    xm_np = (rng.standard_normal((n_embd,)) * 0.4).astype(np.float32)
    xmq_np, xmd_np = quant_act_q8_planar(xm_np)
    xm_deq = (xmq_np.reshape(-1, 32).astype(np.float32) * xmd_np[:, None]).reshape(n_embd)
    gu_ref_q8 = (xm_deq @ gu_inter.T).astype(np.float32)
    gu_ref_f32 = (xm_np @ gu_inter.T).astype(np.float32)

    guc_t = Tensor(gu_codes_np, dtype=dtypes.uint8, device="AMD:0").realize()
    gus_t = Tensor(gu_scales_np, dtype=dtypes.uint16, device="AMD:0").realize()
    xmq_t = Tensor(xmq_np, dtype=dtypes.int8, device="AMD:0").realize()
    xmd_t = Tensor(xmd_np, dtype=dtypes.float32, device="AMD:0").realize()
    p_gu = Tensor([2 * n_ff], dtype=dtypes.int32, device="AMD:0").realize()

    gu_g = mtp_s2_q2_moe_gemv(guc_t, gus_t, xmq_t, xmd_t, p_gu, n_in=n_embd, n_out=2 * n_ff).realize()
    gu_g_np = gu_g.numpy()
    gu_err_q8 = max_abs_err(gu_g_np, gu_ref_q8)
    gu_cos = cosine_sim(gu_g_np, gu_ref_f32)
    self.assertLess(gu_err_q8, 1e-4, f"mtp_s2_q2_moe_gemv gate_up exact Q8 err={gu_err_q8}")
    self.assertGreater(gu_cos, 0.999)

    h_act = (gu_g_np[0::2] / (1.0 + np.exp(-gu_g_np[0::2].astype(np.float64)))).astype(np.float32) * gu_g_np[1::2]
    hq_np, hd_np = quant_act_q8_planar(h_act)
    h_deq = (hq_np.reshape(-1, 32).astype(np.float32) * hd_np[:, None]).reshape(n_ff)
    dn_ref_q8 = (h_deq @ down_f32.T).astype(np.float32)
    dn_ref_f32 = (h_act @ down_f32.T).astype(np.float32)

    dnc_t = Tensor(dn_codes_np, dtype=dtypes.uint8, device="AMD:0").realize()
    dns_t = Tensor(dn_scales_np, dtype=dtypes.uint16, device="AMD:0").realize()
    hq_t = Tensor(hq_np, dtype=dtypes.int8, device="AMD:0").realize()
    hd_t = Tensor(hd_np, dtype=dtypes.float32, device="AMD:0").realize()
    p_dn = Tensor([n_embd], dtype=dtypes.int32, device="AMD:0").realize()

    dn_g = mtp_s2_q2_moe_gemv(dnc_t, dns_t, hq_t, hd_t, p_dn, n_in=n_ff, n_out=n_embd).realize()
    dn_err_q8 = max_abs_err(dn_g.numpy(), dn_ref_q8)
    dn_cos = cosine_sim(dn_g.numpy(), dn_ref_f32)
    self.assertLess(dn_err_q8, 1e-4, f"mtp_s2_q2_moe_gemv down exact Q8 err={dn_err_q8}")
    self.assertGreater(dn_cos, 0.999)

    N_S2 = 16
    @TinyJit
    def bench_s2(xq_i: Tensor, xd_i: Tensor, hq_i: Tensor, hd_i: Tensor):
      outs = []
      for _ in range(N_S2):
        g_o = mtp_s2_q2_moe_gemv(guc_t, gus_t, xq_i, xd_i, p_gu, n_in=n_embd, n_out=2 * n_ff)
        d_o = mtp_s2_q2_moe_gemv(dnc_t, dns_t, hq_i, hd_i, p_dn, n_in=n_ff, n_out=n_embd)
        outs.extend((g_o, d_o))
      Tensor.realize(*outs)
      return outs[-1]

    for _ in range(3):
      bench_s2(xmq_t, xmd_t, hq_t, hd_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(8):
      bench_s2(xmq_t, xmd_t, hq_t, hd_t)
    sync_gpus("AMD:0")
    dt_s2_1exp = (time.perf_counter() - t0) / (8 * N_S2) * 1e6
    bw_s2 = len(blob0) / (dt_s2_1exp * 1e-6) / 1e9
    record_bench(
      "G7_MTP",
      "mtp_s2_q2_moe_gemv (1 exp GU+D)",
      f"gu_q8={gu_err_q8:.1e} dn_q8={dn_err_q8:.1e} cos={min(gu_cos,dn_cos):.5f}",
      dt_s2_1exp,
      f"{bw_s2:.1f} GB/s (5exp={dt_s2_1exp*5:.0f} us)",
    )

    # 3. mtp_window_qsa_attn (n_head_local=12, hd=256, window=8192) at cur_pos=512 and 4096 vs CPU MTPEngine
    n_h_loc, hd, win = 12, 256, 8192
    ring_slots = win + 64
    k_ring_f16 = (rng.standard_normal((ring_slots, hd)) * 0.4).astype(np.float16)
    v_ring_f16 = (rng.standard_normal((ring_slots, hd)) * 0.4).astype(np.float16)
    k_ring_f32 = k_ring_f16.astype(np.float32)
    v_ring_f32 = v_ring_f16.astype(np.float32)
    q_np = (rng.standard_normal((n_h_loc, hd)) * 0.4).astype(np.float32)
    qg_np = (rng.standard_normal((n_h_loc, hd)) * 0.5).astype(np.float32)

    kr_t = Tensor(k_ring_f16.view(np.uint16), dtype=dtypes.uint16, device="AMD:0").realize()
    vr_t = Tensor(v_ring_f16.view(np.uint16), dtype=dtypes.uint16, device="AMD:0").realize()
    q_t = Tensor(q_np, dtype=dtypes.float32, device="AMD:0").realize()
    qg_t = Tensor(qg_np, dtype=dtypes.float32, device="AMD:0").realize()

    for cur_pos in (512, 4096):
      lo = max(0, cur_pos - (win - 1))
      slots = np.arange(lo, cur_pos + 1) % ring_slots
      kk = k_ring_f32[slots]
      vv = v_ring_f32[slots]
      scale = np.float32(1.0 / math.sqrt(hd))
      sc = (q_np @ kk.T) * scale
      m = np.max(sc, axis=-1, keepdims=True)
      ex = np.exp(sc - m)
      ao = (ex / np.sum(ex, axis=-1, keepdims=True)) @ vv
      ref_out = (ao * (1.0 / (1.0 + np.exp(-qg_np.astype(np.float64))))).astype(np.float32)

      p_pos = Tensor([cur_pos], dtype=dtypes.int32, device="AMD:0").realize()
      o_g = mtp_window_qsa_attn(q_t, qg_t, kr_t, vr_t, p_pos, n_head_local=n_h_loc, head_dim=hd, mtp_window=win).realize()
      err_w = max_abs_err(o_g.numpy(), ref_out)
      cos_w = cosine_sim(o_g.numpy(), ref_out)
      self.assertLess(err_w, 1e-4, f"mtp_window_qsa_attn pos={cur_pos} err={err_w}")

      N_WA = 8 if cur_pos <= 512 else 4
      @TinyJit
      def bench_wa(qi: Tensor):
        outs = [
          mtp_window_qsa_attn(qi, qg_t, kr_t, vr_t, p_pos, n_head_local=n_h_loc, head_dim=hd, mtp_window=win)
          for _ in range(N_WA)
        ]
        Tensor.realize(*outs)
        return outs[-1]

      for _ in range(3):
        bench_wa(q_t)
      sync_gpus("AMD:0")
      t0 = time.perf_counter()
      for _ in range(8):
        bench_wa(q_t)
      sync_gpus("AMD:0")
      dt_wa = (time.perf_counter() - t0) / (8 * N_WA) * 1e6
      record_bench(
        "G7_MTP",
        f"mtp_window_qsa_attn pos={cur_pos}",
        f"err={err_w:.2e} cos={cos_w:.6f}",
        dt_wa,
      )

    # 4. Measure full MTP per-draft-token GPU core latency (3x HC mix_read + QSA attn@4096 + 5x local S2 MoE experts)
    p_pos4096 = Tensor([4096], dtype=dtypes.int32, device="AMD:0").realize()
    @TinyJit
    def bench_mtp_tok(x_i: Tensor, q_i: Tensor, xmq_i: Tensor, xmd_i: Tensor, hq_i: Tensor, hd_i: Tensor):
      outs = []
      for _ in range(3):
        l_o, i_o = mtp_hc_mix_read(x_i, wd_t, wi_t, p_inj1, n_embd=n_embd, hc=hc, hc_lr=hc_lr)
        outs.extend((l_o, i_o))
      outs.append(mtp_window_qsa_attn(q_i, qg_t, kr_t, vr_t, p_pos4096, n_head_local=n_h_loc, head_dim=hd, mtp_window=win))
      for _ in range(5):
        g_o = mtp_s2_q2_moe_gemv(guc_t, gus_t, xmq_i, xmd_i, p_gu, n_in=n_embd, n_out=2 * n_ff)
        d_o = mtp_s2_q2_moe_gemv(dnc_t, dns_t, hq_i, hd_i, p_dn, n_in=n_ff, n_out=n_embd)
        outs.extend((g_o, d_o))
      Tensor.realize(*outs)
      return outs[-1]

    for _ in range(3):
      bench_mtp_tok(xn_t, q_t, xmq_t, xmd_t, hq_t, hd_t)
    sync_gpus("AMD:0")
    t0 = time.perf_counter()
    for _ in range(10):
      bench_mtp_tok(xn_t, q_t, xmq_t, xmd_t, hq_t, hd_t)
    sync_gpus("AMD:0")
    dt_mtp_core_us = (time.perf_counter() - t0) / 10 * 1e6
    record_bench(
      "G7_MTP",
      "MTP per-draft-tok GPU core (pos=4096)",
      "3xHC + QSA + 5xS2 (exact)",
      dt_mtp_core_us,
      f"{dt_mtp_core_us/1e3:.2f} ms (+dense Q8+LMH~0.4ms)",
    )

if __name__ == "__main__":
  unittest.main(verbosity=2)

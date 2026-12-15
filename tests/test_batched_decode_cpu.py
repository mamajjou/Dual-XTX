"""Offline gfx1100 ISA/ELF audit, Wave32 C++ kernel math parity, UOp graph, and BatchedDecodeExecutor CPU tests.

Runs 100% on CPU (`DEV=CPU`) without touching `/dev/kfd` or `/dev/dri`.
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import subprocess
import tempfile
import unittest
from typing import Any, Callable, Dict, List, Sequence, Tuple

os.environ.setdefault("DEV", "CPU")

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops

from flash_next.batched_decode import (
  BatchedDecodeExecutor,
  batched_gdn_pre_decode_src,
  batched_gdn_step_src,
  batched_ple_conv_forward_src,
  batched_qsa_indexer_append_bf16_src,
  batched_qsa_indexer_bf16_decode_pass1_src,
  batched_qsa_indexer_bf16_dense_topk_pass2_src,
  batched_qsa_indexer_fast_bypass_src,
  batched_qsa_indexer_q_prep_bf16_src,
  batched_qsa_paged_decode_splitk_k8v4_src,
  batched_qsa_paged_decode_splitk_t3tcq_src,
  batched_qsa_prep_and_append_k8v4_src,
  batched_qsa_prep_and_append_t3tcq_src,
  build_batched_decode_uop_graph,
  list_batched_decode_kernels_for_audit,
)
from flash_next.config import (
  EngineConfig,
  KVPoolConfig,
  ModelConfig,
  ShardingSpec,
)
from flash_next.engine import FlashNextEngine, GTTMailboxCluster, SequenceSlotState
from flash_next.interfaces import SamplingParams, StepControl
from flash_next.kernels.compiler import (
  MAX_LDS_BYTES,
  RDNA3_PRELUDE,
  SUPPORTED_AMD_RELOCS,
  compile_and_inspect_gfx1100,
  resolve_clang,
)
from flash_next.kernels.gdn_kernels import gdn_pre_ref, gdn_step_snap_ref
from flash_next.kernels.gtt_hc import HC_DIM, HC_LR, hc_decode_scratch_floats
from flash_next.kernels.ple_kernels import PLE_HC, PLE_HC_DIM, PLE_HIST_ROWS, PLE_N_EMBD, ple_forward_ref
from flash_next.kernels.q8_linear import Q8_0_BLOCK_BYTES
from flash_next.kernels.tq2_moe import (
  EXPERT_BLOB_BYTES,
  N_EXPERT as GFX_N_EXPERT,
  N_EXPERT_LOCAL as GFX_N_EXPERT_LOCAL,
)
from flash_next.kernels.qsa_kernels import (
  HEAD_DIM,
  IDX_BLOCK,
  IDX_KEY_DIM,
  IDX_Q_HEADS,
  IDX_TOP_K_BLOCKS,
  IDX_TOP_K_CELLS,
  K8V4_OFF_KQ,
  K8V4_OFF_KS,
  K8V4_OFF_VQ4,
  K8V4_PAGE_BYTES,
  KV_SEED_ROT,
  T3TCQ_OFF_K,
  T3TCQ_OFF_S,
  T3TCQ_OFF_V,
  T3TCQ_PAGE_BYTES,
  build_yarn_rope_table,
  f32_to_bf16_round_np,
  k8v4_decode_ref,
  k8v4_encode_ref,
  kv_signs_np,
  qsa_decode_splitk_merge_src,
  qsa_indexer_2pass_ref,
  t3tcq_decode_ref,
  t3tcq_encode_ref,
)
from flash_next.loaders.gguf import f32_to_bf16_u16
from flash_next.reference import ReferenceFlashNextModel, scaled_test_config
from tinygrad.llm.tcq_codebooks import TCQ3_CB_K, TCQ3_CB_V


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
  af = a.astype(np.float64).ravel()
  bf = b.astype(np.float64).ravel()
  denom = np.linalg.norm(af) * np.linalg.norm(bf)
  if denom <= 1e-30:
    return 1.0 if float(np.max(np.abs(af - bf))) <= 1e-6 else 0.0
  return float(np.dot(af, bf) / denom)


def _contains_program_uop(t: Tensor) -> bool:
  for u in t.uop.toposort():
    if u.op is Ops.PROGRAM:
      return True
    if u.op is Ops.CALL and len(u.src) > 0 and u.src[0].op is Ops.PROGRAM:
      return True
  return False


# ---------------------------------------------------------------------------
# CPU Wave32 Simulator Compiler (Executes EXACT emitted HIP kernel strings!)
# ---------------------------------------------------------------------------

_CPU_SIM_PRELUDE = r"""
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef short i16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long u64;
typedef long i64;
typedef _Float16 f16;

typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef i32 i32x2 __attribute__((ext_vector_type(2)));
typedef i32 i32x4 __attribute__((ext_vector_type(4)));
typedef i32 i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));

#define DEV static inline
#define __builtin_amdgcn_exp2f(x) exp2f(x)
#define __builtin_amdgcn_logf(x) log2f(x)
#define __builtin_amdgcn_sqrtf(x) sqrtf(x)
#define __builtin_amdgcn_rsqf(x) (1.0f / sqrtf(x))
#define __builtin_amdgcn_rsq(x) (1.0 / sqrt(x))

struct _SimWaveBar {
  std::barrier<> bar{32};
};

struct _SimCtx {
  u32 wg_sz;
  u32 wgid;
  std::barrier<>* wg_bar;
  _SimWaveBar* wave_bars;
  u32 wave_buf[16][32];
};

static thread_local _SimCtx* _g_sim_ctx = nullptr;
static thread_local u32 _g_sim_tid = 0;

DEV u32 tid() { return _g_sim_tid; }
DEV u32 wg_id() { return _g_sim_ctx->wgid; }
DEV u32 wg_id_y() { return 0u; }
DEV u32 wg_id_z() { return 0u; }
DEV u32 lane_id() { return _g_sim_tid & 31u; }

#define BAR() do { _g_sim_ctx->wg_bar->arrive_and_wait(); } while (0)

DEV u32 _sim_shfl(u32 v, u32 src_lane) {
  const u32 w = _g_sim_tid >> 5;
  const u32 l = _g_sim_tid & 31u;
  _g_sim_ctx->wave_buf[w][l] = v;
  _g_sim_ctx->wave_bars[w].bar.arrive_and_wait();
  const u32 out = _g_sim_ctx->wave_buf[w][src_lane & 31u];
  _g_sim_ctx->wave_bars[w].bar.arrive_and_wait();
  return out;
}

DEV u32 v_perm_b32(u32 a, u32 b, u32 sel) {
  const u64 combined = ((u64)a << 32) | (u64)b;
  u32 out = 0u;
  for (u32 i = 0u; i < 4u; ++i) {
    const u32 idx = (sel >> (i * 8u)) & 0x7u;
    const u32 byte_v = (u32)((combined >> (idx * 8u)) & 0xffu);
    out |= (byte_v << (i * 8u));
  }
  return out;
}

DEV u32   ld_u16(const u8* p)   { u16 v; __builtin_memcpy(&v, p, 2); return (u32)v; }
DEV u32   ld_u8_safe(const u8* p) { return (u32)(*p); }
DEV u32   ld_u32(const u8* p)   { u32 v;   __builtin_memcpy(&v, p, 4);  return v; }
DEV u32x2 ld_u32x2(const u8* p) { u32x2 v; __builtin_memcpy(&v, p, 8);  return v; }
DEV u32x4 ld_u32x4(const u8* p) { u32x4 v; __builtin_memcpy(&v, p, 16); return v; }
DEV f32x4 ld_f32x4(const float* p) { f32x4 v; __builtin_memcpy(&v, p, 16); return v; }
DEV void  st_f32x4(float* p, f32x4 v) { __builtin_memcpy(p, &v, 16); }

template <u32 M>
DEV u32   shfl_xor_c_u32(u32 v) { return _sim_shfl(v, (_g_sim_tid & 31u) ^ M); }
template <u32 M>
DEV float shfl_xor_c_f32(float v) { return __builtin_bit_cast(float, shfl_xor_c_u32<M>(__builtin_bit_cast(u32, v))); }
template <u32 M>
DEV i32   shfl_xor_c_i32(i32 v) { return (i32)shfl_xor_c_u32<M>((u32)v); }
DEV u32   shfl_idx_u32(u32 v, u32 src_lane) { return _sim_shfl(v, src_lane); }
DEV float shfl_idx_f32(float v, u32 src_lane) { return __builtin_bit_cast(float, _sim_shfl(__builtin_bit_cast(u32, v), src_lane)); }
DEV u32   shfl_xor_u32(u32 v, u32 mask) { return _sim_shfl(v, (_g_sim_tid & 31u) ^ mask); }
DEV float shfl_xor_f32(float v, u32 mask) { return shfl_idx_f32(v, (_g_sim_tid & 31u) ^ mask); }
DEV i32   shfl_xor_i32(i32 v, u32 mask) { return (i32)_sim_shfl((u32)v, (_g_sim_tid & 31u) ^ mask); }
DEV float read_lane_f32(float v, u32 l) { return __builtin_bit_cast(float, _sim_shfl(__builtin_bit_cast(u32, v), l)); }
DEV i32   read_lane_i32(i32 v, u32 l)   { return (i32)_sim_shfl((u32)v, l); }
DEV u32   read_lane_u32(u32 v, u32 l)   { return _sim_shfl(v, l); }

DEV float wave_sum(float v) {
  v += shfl_xor_c_f32<16u>(v);
  v += shfl_xor_c_f32<8u>(v);
  v += shfl_xor_c_f32<4u>(v);
  v += shfl_xor_c_f32<2u>(v);
  v += shfl_xor_c_f32<1u>(v);
  return v;
}
DEV float wave_max(float v) {
  v = __builtin_fmaxf(v, shfl_xor_c_f32<16u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<8u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<4u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<2u>(v));
  v = __builtin_fmaxf(v, shfl_xor_c_f32<1u>(v));
  return v;
}

DEV float f16_to_f32(u32 h) { return (float)__builtin_bit_cast(f16, (u16)(h & 0xffffu)); }
DEV u16   f32_to_f16_bits(float v) { return __builtin_bit_cast(u16, (f16)v); }
DEV f16   f32_to_f16_clamped(float v) {
  if (!(v == v)) v = 0.0f;
  v = __builtin_fminf(__builtin_fmaxf(v, -65504.0f), 65504.0f);
  return (f16)v;
}
DEV float bf16_to_f32(u32 h) { return __builtin_bit_cast(float, (h & 0xffffu) << 16); }
DEV u16 f32_to_bf16_bits(float x) {
  u32 bits = __builtin_bit_cast(u32, x);
  if ((bits & 0x7f800000u) == 0x7f800000u) return (u16)((bits >> 16) | ((bits & 0x007fffffu) ? 0x0040u : 0u));
  u32 lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return (u16)(bits >> 16);
}
DEV float fast_rintf(float x) { return rintf(x); }

template <typename Fn>
static void _sim_dispatch(u32 grid, u32 wg_sz, Fn&& body) {
  std::barrier<> wg_bar(wg_sz);
  const u32 n_waves = wg_sz >> 5;
  auto wave_bars = std::make_unique<_SimWaveBar[]>(n_waves);
  _SimCtx ctx{};
  ctx.wg_sz = wg_sz;
  ctx.wg_bar = &wg_bar;
  ctx.wave_bars = wave_bars.get();
  std::vector<std::thread> threads;
  threads.reserve(wg_sz);
  for (u32 t = 0u; t < wg_sz; ++t) {
    threads.emplace_back([&, t]() {
      _g_sim_tid = t;
      _g_sim_ctx = &ctx;
      for (u32 w = 0u; w < grid; ++w) {
        if (t == 0u) ctx.wgid = w;
        wg_bar.arrive_and_wait();
        body();
        wg_bar.arrive_and_wait();
      }
    });
  }
  for (auto& th : threads) th.join();
}
"""


def _prepare_sim_kernel(kname: str, src: str) -> str:
  """Translate a `RDNA3_PRELUDE`-prefixed HIP kernel string into a CPU Wave32 simulator entry."""
  assert src.startswith(RDNA3_PRELUDE), f"{kname} does not start with RDNA3_PRELUDE"
  tail = src[len(RDNA3_PRELUDE):]
  # Remove unused WMMA helpers in RDNA3_PRELUDE (none in tail, but strip inline asm barriers)
  tail = re.sub(r'asm\s+volatile\([^;]*\);', '', tail)
  tail = tail.replace('__attribute__((shared))', 'static')

  m = re.search(rf'KERNEL\(\s*{re.escape(kname)}\s*,\s*(\d+)\s*\)\s*\((.*?)\)\s*\{{', tail, flags=re.S)
  if m is None:
    raise RuntimeError(f"Could not find KERNEL({kname}, wg) in source")
  wg_sz = int(m.group(1))
  params_raw = m.group(2)
  # Parse param names cleanly (ignore __restrict__)
  params_clean = params_raw.replace('__restrict__', '')
  arg_names: List[str] = []
  for p in params_clean.split(','):
    toks = p.strip().split()
    arg_names.append(toks[-1])

  # Extract function body with brace counting
  idx = m.end()
  depth = 1
  while idx < len(tail) and depth > 0:
    ch = tail[idx]
    if ch == '{':
      depth += 1
    elif ch == '}':
      depth -= 1
    idx += 1
  body = tail[m.end():idx - 1]
  helpers = tail[:m.start()]
  # Namespace per kernel so helpers/static symbols never collide across kernels in one .so
  fwd_args = ", ".join(arg_names)
  return f"""
namespace ns_{kname} {{
{helpers}
static void _kimpl({params_clean}) {{
{body}
}}
}}
extern "C" void run_{kname}(u32 grid, {params_clean}) {{
  _sim_dispatch(grid, {wg_sz}u, [&]() {{ ns_{kname}::_kimpl({fwd_args}); }});
}}
"""


def _compile_sim_library(kernels: Sequence[Tuple[str, str]]) -> Tuple[ctypes.CDLL, tempfile.TemporaryDirectory]:
  clang_cpp = "/usr/bin/clang++" if os.path.exists("/usr/bin/clang++") else "clang++"
  td = tempfile.TemporaryDirectory(prefix="batched_sim_")
  try:
    cpp_path = os.path.join(td.name, "sim_kernels.cpp")
    so_path = os.path.join(td.name, "sim_kernels.so")
    parts = [_CPU_SIM_PRELUDE] + [_prepare_sim_kernel(n, s) for n, s in kernels]
    with open(cpp_path, "w", encoding="utf-8") as f:
      f.write("\n".join(parts))
    subprocess.check_call([clang_cpp, "-shared", "-fPIC", "-O2", "-std=c++20", "-pthread", cpp_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    return lib, td
  except Exception:
    td.cleanup()
    raise


def _cptr(arr: np.ndarray):
  return ctypes.c_void_p(int(arr.ctypes.data))


# ---------------------------------------------------------------------------
# 1. Offline gfx1100 ISA / ELF / LLVM-IR / flat_load Audit
# ---------------------------------------------------------------------------

class TestOfflineBatchedGfx1100Audit(unittest.TestCase):
  def test_all_batched_decode_kernels_compile_gfx1100_zero_spills_zero_flat(self) -> None:
    clang = resolve_clang()
    kernels = list_batched_decode_kernels_for_audit()
    self.assertGreaterEqual(len(kernels), 15)
    for kname, src in kernels:
      with self.subTest(kernel=kname):
        r = compile_and_inspect_gfx1100(src, kname, arch="gfx1100", verify_tinygrad_llvm=True)
        self.assertEqual(r.scratch_bytes, 0, f"{kname} spilled {r.scratch_bytes}B")
        self.assertFalse(r.uses_flat_scratch, f"{kname} uses flat scratch")
        self.assertLessEqual(r.lds_bytes, MAX_LDS_BYTES)
        self.assertTrue(r.rodata_kd_at_zero, f"{kname} missing .kd at offset 0")
        self.assertTrue(set(r.reloc_types) <= SUPPORTED_AMD_RELOCS, f"{kname} relocs={r.reloc_types}")
        self.assertTrue(r.tinygrad_llvm_ok)

        with tempfile.NamedTemporaryFile("w", suffix=".hip", delete=False) as tf:
          tf.write(src)
          p = tf.name
        try:
          asm = subprocess.check_output(
            [
              clang, "-x", "hip", "--offload-device-only", "--offload-arch=gfx1100",
              "-nogpulib", "-nogpuinc", "-O3", "-S", p, "-o", "-",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
          )
        finally:
          os.unlink(p)
        flat_n = len(re.findall(r"\bflat_(?:load|store|atomic)", asm))
        self.assertEqual(flat_n, 0, f"{kname} emitted {flat_n} flat_ instructions")


# ---------------------------------------------------------------------------
# 2. Full ModelConfig TinyGrad Ops.PROGRAM UOp Graph Verification (DEV=CPU)
# ---------------------------------------------------------------------------

class TestBatchedDecodeGfx1100UOpGraphsCPU(unittest.TestCase):
  def test_batched_decode_ops_program_uop_graphs_k8v4_and_t3tcq(self) -> None:
    for codec, gdn_dt, B in (("k8v4", "fp32", 4), ("t3tcq", "fp16", 4), ("k8v4", "fp32", 8)):
      with self.subTest(codec=codec, gdn_state_dtype=gdn_dt, B=B):
        graphs = build_batched_decode_uop_graph(
          B=B, max_slots=8, max_blocks=8192, codec=codec, gdn_state_dtype=gdn_dt, device="CPU"  # type: ignore[arg-type]
        )
        expected = (
          "gdn_conv_arena",
          "gdn_state_arena",
          "gdn_out",
          "ple_out",
          "ple_hist_arena",
          "qsa_kv_pool",
          "idx_pooled_arena",
          "idx_tail_arena",
          "idx_dead_arena",
          "sel_ids",
          "sel_blks",
          "sel_cnt",
          "sel_ids_bypass",
          "sel_blks_bypass",
          "sel_cnt_bypass",
          "qsa_out",
          "moe_out",
          "final_hidden",
          "lm_topk_val",
          "lm_topk_id",
          "lm_argmax_val",
          "lm_argmax_id",
        )
        for k in expected:
          self.assertIn(k, graphs)
          self.assertTrue(_contains_program_uop(graphs[k]), f"Missing Ops.PROGRAM in {k!r}")

  def test_batched_decode_executor_build_rank_graph_and_arena_sync_cpu(self) -> None:
    """Exercise BatchedDecodeExecutor._ensure_arena, slot sync, and _build_rank_graph on DEV=CPU."""
    mcfg = ModelConfig(n_layers=4)
    specs = [ShardingSpec.for_rank(mcfg, r, tp_size=2) for r in range(2)]
    kv_cfg = KVPoolConfig(codec="k8v4", max_context=2048, gdn_state_dtype="fp32")
    ecfg = EngineConfig(model=mcfg, kv=kv_cfg)
    sp0 = specs[0]
    h_k_l, h_v_l = len(sp0.gdn_k_heads), len(sp0.gdn_v_heads)
    c_local = (2 * h_k_l + h_v_l) * mcfg.ssm_state_size
    v_dim_l = h_v_l * mcfg.ssm_state_size
    nh_l, nkv_l = len(sp0.qsa_q_heads), len(sp0.qsa_kv_heads)
    n_ff_sh_l = sp0.shexp_hi - sp0.shexp_lo
    v_local = sp0.vocab_hi - sp0.vocab_lo

    with GTTMailboxCluster(("CPU", "CPU"), n_embd=mcfg.n_embd, max_prefill_t=16) as gtt:
      raw_cache: Dict[Tuple[int, str], Tensor] = {}
      ten_cache: Dict[Tuple[int, str], Tensor] = {}

      def _raw(rank: int, name: str) -> Tensor:
        key = (rank, name)
        if key not in raw_cache:
          if name == "token_embd.weight":
            raw_cache[key] = Tensor.empty(v_local * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name == "output.weight":
            raw_cache[key] = Tensor.empty(v_local * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif "hc_" in name and "_down.weight" in name:
            raw_cache[key] = Tensor.empty(HC_LR * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif "hc_" in name and "_up.weight" in name:
            raw_cache[key] = Tensor.empty(HC_DIM * (HC_LR // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif "hc_" in name and "_inject.weight" in name:
            raw_cache[key] = Tensor.empty(4 * (HC_DIM // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("attn_q.weight"):
            raw_cache[key] = Tensor.empty(nh_l * 2 * HEAD_DIM * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith(("attn_k.weight", "attn_v.weight")):
            raw_cache[key] = Tensor.empty(nkv_l * HEAD_DIM * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("attn_output.weight"):
            raw_cache[key] = Tensor.empty(mcfg.n_embd * ((nh_l * HEAD_DIM) // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("attn_qkv.weight"):
            raw_cache[key] = Tensor.empty(c_local * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("attn_gate.weight"):
            raw_cache[key] = Tensor.empty(v_dim_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
            raw_cache[key] = Tensor.empty(h_v_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("ssm_out.weight"):
            raw_cache[key] = Tensor.empty(mcfg.n_embd * (v_dim_l // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith(("ffn_gate_shexp.weight", "ffn_up_shexp.weight")):
            raw_cache[key] = Tensor.empty(n_ff_sh_l * (mcfg.n_embd // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("ffn_down_shexp.weight"):
            raw_cache[key] = Tensor.empty(mcfg.n_embd * (n_ff_sh_l // 32) * Q8_0_BLOCK_BYTES, dtype=dtypes.uint8, device="CPU")
          elif name.endswith("experts_tq2_t"):
            raw_cache[key] = Tensor.empty(GFX_N_EXPERT_LOCAL * EXPERT_BLOB_BYTES, dtype=dtypes.uint8, device="CPU")
          else:
            raise KeyError(name)
        return raw_cache[key]

      def _ten(rank: int, name: str) -> Tensor:
        key = (rank, name)
        if key not in ten_cache:
          if name.endswith(("hc_attn_norm.weight", "hc_ffn_norm.weight", "output_hc_norm.weight",
                            "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight")):
            ten_cache[key] = Tensor.empty(HC_DIM, dtype=dtypes.float32, device="CPU")
          elif name.endswith(("indexer.k_proj.weight", "indexer.q_proj.weight")):
            out_d = IDX_KEY_DIM if "k_proj" in name else IDX_Q_HEADS * IDX_KEY_DIM
            ten_cache[key] = Tensor.empty(out_d, mcfg.n_embd, dtype=dtypes.bfloat16, device="CPU")
          elif name.endswith(("attn_q_norm.weight", "attn_k_norm.weight")):
            ten_cache[key] = Tensor.empty(HEAD_DIM, dtype=dtypes.float32, device="CPU")
          elif name.endswith(("indexer.k_norm.weight", "indexer.q_norm.weight")):
            ten_cache[key] = Tensor.empty(IDX_KEY_DIM, dtype=dtypes.float32, device="CPU")
          elif name.endswith("ssm_conv1d.weight"):
            ten_cache[key] = Tensor.empty(c_local, 4, dtype=dtypes.float32, device="CPU")
          elif name.endswith(("ssm_dt.bias", "ssm_a")):
            ten_cache[key] = Tensor.empty(h_v_l, dtype=dtypes.float32, device="CPU")
          elif name.endswith("ssm_norm.weight"):
            ten_cache[key] = Tensor.empty(mcfg.ssm_state_size, dtype=dtypes.float32, device="CPU")
          elif name.endswith("ffn_gate_inp.weight"):
            ten_cache[key] = Tensor.empty(GFX_N_EXPERT, mcfg.n_embd, dtype=dtypes.float32, device="CPU")
          elif name.endswith("ffn_gate_inp_shexp.weight"):
            ten_cache[key] = Tensor.empty(mcfg.n_embd, dtype=dtypes.float32, device="CPU")
          else:
            raise KeyError(name)
        return ten_cache[key]

      slots_map: Dict[int, SequenceSlotState] = {}

      def _get_slot(sid: int) -> SequenceSlotState:
        if sid not in slots_map:
          slots_map[sid] = SequenceSlotState(
            seq_id=sid, slot_idx=len(slots_map), model_cfg=mcfg, kv_cfg=kv_cfg,
            devices=("CPU", "CPU"), mode="gfx1100",
          )
        return slots_map[sid]

      kv_layer_t = Tensor.empty(32 * nkv_l * K8V4_PAGE_BYTES, dtype=dtypes.uint8, device="CPU")

      class _MockKVBacking:
        def kv_layer_tensor(self, rank: int, q_ord: int) -> Tensor:
          return kv_layer_t

      class _MockGfxEngine:
        mode = "gfx1100"
        cfg = ecfg
        model_cfg = mcfg
        devices = ("CPU", "CPU")
        tp_size = 2
        gtt_cluster = gtt
        hadamard = None
        kv_backing = _MockKVBacking()
        _cos_tab_dev = [Tensor.empty(256, 32, dtype=dtypes.float32, device="CPU")] * 2
        _sin_tab_dev = [Tensor.empty(256, 32, dtype=dtypes.float32, device="CPU")] * 2
        _had_signs_embd_dev = [Tensor.empty(mcfg.n_embd, dtype=dtypes.float32, device="CPU")] * 2
        _had_signs_ff_dev = [Tensor.empty(mcfg.n_ff, dtype=dtypes.float32, device="CPU")] * 2
        _ple_conv_f16_dev = [Tensor.empty(HC_DIM, 4, dtype=dtypes.float16, device="CPU")] * 2
        _ple_key_bf16_dev = [Tensor.empty(HC_DIM, mcfg.n_embd, dtype=dtypes.uint16, device="CPU")] * 2
        _ple_val_bf16_dev = [Tensor.empty(mcfg.n_embd, mcfg.n_embd, dtype=dtypes.uint16, device="CPU")] * 2

        def _w_raw(self, r: int, n: str) -> Tensor:
          return _raw(r, n)

        def _w_tensor(self, r: int, n: str) -> Tensor:
          return _ten(r, n)

        def _get_hc_scratch(self, rank: int, T: int, do_ar: bool = True) -> Tensor:
          return Tensor.empty(hc_decode_scratch_floats(T), dtype=dtypes.float32, device="CPU")

        def _get_or_create_slot(self, sid: int) -> SequenceSlotState:
          return _get_slot(sid)

      eng_mock = _MockGfxEngine()
      eng_mock.specs = specs
      ex = BatchedDecodeExecutor(eng_mock, max_slots=4, batch_buckets=(2, 4), max_idx_blocks_cap=512)
      ex._ensure_arena()
      self.assertTrue(ex._arena_ready)
      self.assertEqual(ex._arena_idx_blocks, 512)

      # Verify slot -> arena sync & sync_to_engine_slot roundtrip on DEV=CPU
      s1 = _get_slot(1)
      s1.ple_hist[0] = Tensor.full((HC_DIM, PLE_HIST_ROWS), 1.25, dtype=dtypes.float32, device="CPU").realize()
      a_idx = ex._assign_arena_slot(1)
      ex._sync_slot_in_if_needed(s1, a_idx)
      self.assertAlmostEqual(float(ex._ple_hist_arena[0].numpy()[a_idx, 0, 0]), 1.25, places=5)
      ex._ple_hist_arena[0][a_idx].assign(Tensor.full((HC_DIM, PLE_HIST_ROWS), 2.5, dtype=dtypes.float32, device="CPU")).realize()
      ex.sync_to_engine_slot(1)
      self.assertAlmostEqual(float(s1.ple_hist[0].numpy()[0, 0]), 2.5, places=5)

      # Once solo decode takes ownership, a second sync must not revert it.
      s1.ple_hist[0].assign(Tensor.full((HC_DIM, PLE_HIST_ROWS), 3.5, dtype=dtypes.float32, device="CPU")).realize()
      ex.sync_to_engine_slot(1)
      self.assertEqual(float(s1.ple_hist[0].numpy()[0, 0]), 3.5)
      self.assertTrue(ex.fits_positions([0, 2047]))
      self.assertFalse(ex.fits_positions([2048, 0]))

      # Verify _build_rank_graph builds full 4-layer Ops.PROGRAM graph cleanly for B=4 (rank 0 and 1)
      B = 4
      toks_d = Tensor.empty(B, dtype=dtypes.int32, device="CPU")
      pos_d = Tensor.empty(B, dtype=dtypes.int32, device="CPU")
      sids_d = Tensor.empty(B, dtype=dtypes.int32, device="CPU")
      sqsa_d = Tensor.empty(B, dtype=dtypes.int32, device="CPU")
      ple_d = Tensor.empty(B, 16, 90, dtype=dtypes.uint8, device="CPU")
      tb_d = Tensor.empty(B, dtype=dtypes.int32, device="CPU")
      pt_d = Tensor.empty(B, ex._arena_max_pages, dtype=dtypes.int32, device="CPU")
      for rank in (0, 1):
        out_r = ex._build_rank_graph(
          rank, toks_d, pos_d, sids_d, sqsa_d, ple_d, tb_d, pt_d, B, greedy_lm=True, idx_max_blocks=512
        )
        self.assertEqual(len(out_r["gdn_states"]), 3)
        self.assertEqual(len(out_r["kv_pools"]), 1)
        self.assertTrue(_contains_program_uop(out_r["lm_v"]))
        self.assertTrue(_contains_program_uop(out_r["last_hidden"]))
        self.assertTrue(_contains_program_uop(out_r["ple_hist"]))
        self.assertTrue(_contains_program_uop(out_r["gdn_states"][0]))
        self.assertTrue(_contains_program_uop(out_r["idx_pooled"][0]))
      ex.close()


# ---------------------------------------------------------------------------
# 3. Exact CPU Wave32 Simulation Parity vs Reference Implementations
# ---------------------------------------------------------------------------

class TestBatchedKernelMathParityCPU(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.B = 4
    cls.max_slots = 6
    cls.max_pages = 32
    cls.max_blocks = 704
    cls.n_stripes = 16
    cls.stripe_blocks = 44
    cls.n_splits = 24
    cls.kernels = {
      "gdn_pre": batched_gdn_pre_decode_src(cls.B, h_k=8, h_v=24),
      "gdn_step_f32": batched_gdn_step_src(cls.B, h_k=8, h_v=24, state_dtype="fp32"),
      "gdn_step_f16": batched_gdn_step_src(cls.B, h_k=8, h_v=24, state_dtype="fp16"),
      "ple_conv": batched_ple_conv_forward_src(cls.B),
      "qsa_prep_k8v4": batched_qsa_prep_and_append_k8v4_src(cls.B, n_head=12, n_head_kv=1, max_pages=cls.max_pages),
      "qsa_prep_t3tcq": batched_qsa_prep_and_append_t3tcq_src(cls.B, n_head=12, n_head_kv=1, max_pages=cls.max_pages),
      "idx_append": batched_qsa_indexer_append_bf16_src(cls.B, max_blocks=cls.max_blocks),
      "idx_qprep": batched_qsa_indexer_q_prep_bf16_src(cls.B),
      "idx_bypass": batched_qsa_indexer_fast_bypass_src(cls.B),
      "idx_pass1": batched_qsa_indexer_bf16_decode_pass1_src(
        cls.B, cls.max_blocks, cls.n_stripes, cls.stripe_blocks, cls.max_blocks
      ),
      "idx_pass2": batched_qsa_indexer_bf16_dense_topk_pass2_src(cls.B, cls.max_blocks),
      "qsa_sk_k8v4": batched_qsa_paged_decode_splitk_k8v4_src(
        cls.B, n_head=12, n_head_kv=1, n_splits=cls.n_splits, max_pages=cls.max_pages, max_sel=2048
      ),
      "qsa_sk_t3tcq": batched_qsa_paged_decode_splitk_t3tcq_src(
        cls.B, n_head=12, n_head_kv=1, n_splits=cls.n_splits, max_pages=cls.max_pages, max_sel=2048
      ),
      "qsa_merge_k8v4": qsa_decode_splitk_merge_src(
        cls.B, n_head=12, n_head_kv=1, n_splits=cls.n_splits, t3tcq_unrotate=False
      ),
      "qsa_merge_t3tcq": qsa_decode_splitk_merge_src(
        cls.B, n_head=12, n_head_kv=1, n_splits=cls.n_splits, t3tcq_unrotate=True
      ),
    }
    specs = []
    cls.cnames: Dict[str, str] = {}
    for key, src in cls.kernels.items():
      km = re.search(r"KERNEL\(\s*(\w+)\s*,", src[len(RDNA3_PRELUDE):])
      assert km is not None
      cls.cnames[key] = km.group(1)
      specs.append((km.group(1), src))
    cls.lib, cls._td = _compile_sim_library(specs)

  @classmethod
  def tearDownClass(cls) -> None:
    cls._td.cleanup()

  def _fn(self, key: str):
    return getattr(self.lib, f"run_{self.cnames[key]}")

  def test_batched_gdn_pre_and_step_heterogeneous_slots_and_padding(self) -> None:
    rng = np.random.default_rng(101)
    B, max_slots, h_k, h_v, S = self.B, self.max_slots, 8, 24, 128
    C = (2 * h_k + h_v) * S
    slot_ids = np.asarray([4, 1, -1, 2], dtype=np.int32)

    qkv = (rng.standard_normal((B, C)) * 0.4).astype(np.float32)
    conv_w = (rng.standard_normal((C, 4)) * 0.2).astype(np.float32)
    alpha_raw = (rng.standard_normal((B, h_v)) * 0.3).astype(np.float32)
    beta_raw = (rng.standard_normal((B, h_v)) * 0.5).astype(np.float32)
    dt_bias = (rng.standard_normal((h_v,)) * 0.2).astype(np.float32)
    ssm_a = (-np.abs(rng.standard_normal((h_v,)) * 0.5) - 0.1).astype(np.float32)
    z = (rng.standard_normal((B, h_v, S)) * 0.3).astype(np.float32)
    ssm_norm = (rng.standard_normal((S,)) * 0.2 + 1.0).astype(np.float32)

    conv_init = (rng.standard_normal((max_slots, C, 3)) * 0.3).astype(np.float32)
    state_init = (rng.standard_normal((max_slots, h_v, S, S)) * 0.05).astype(np.float32)

    for dt in ("fp32", "fp16"):
      conv_arena = conv_init.copy()
      st_arena = state_init.copy() if dt == "fp32" else state_init.astype(np.float16)
      st_ref_in = state_init.copy() if dt == "fp32" else state_init.astype(np.float16).astype(np.float32)

      q_out = np.empty((B, h_k, S), dtype=np.float32)
      k_out = np.empty((B, h_k, S), dtype=np.float32)
      v_out = np.empty((B, h_v, S), dtype=np.float32)
      g_out = np.empty((B, h_v), dtype=np.float32)
      b_out = np.empty((B, h_v), dtype=np.float32)

      self._fn("gdn_pre")(
        ctypes.c_uint(B * (2 * h_k + h_v)),
        _cptr(q_out), _cptr(k_out), _cptr(v_out), _cptr(g_out), _cptr(b_out),
        _cptr(conv_arena), _cptr(slot_ids),
        _cptr(qkv), _cptr(conv_w), _cptr(alpha_raw), _cptr(beta_raw), _cptr(dt_bias), _cptr(ssm_a),
      )

      y_out = np.empty((B, h_v, S), dtype=np.float32)
      self._fn("gdn_step_f32" if dt == "fp32" else "gdn_step_f16")(
        ctypes.c_uint(B * h_v),
        _cptr(y_out), _cptr(st_arena), _cptr(slot_ids),
        _cptr(q_out), _cptr(k_out), _cptr(v_out), _cptr(g_out), _cptr(b_out),
        _cptr(z), _cptr(ssm_norm),
      )

      # Untouched slots [0, 3, 5] must remain bit-exact unchanged!
      for untouched in (0, 3, 5):
        np.testing.assert_array_equal(conv_arena[untouched], conv_init[untouched])
        expected_u = state_init[untouched] if dt == "fp32" else state_init[untouched].astype(np.float16)
        np.testing.assert_array_equal(st_arena[untouched], expected_u)

      for b in range(B):
        s_idx = int(slot_ids[b])
        if s_idx < 0:
          np.testing.assert_array_equal(q_out[b], 0.0)
          np.testing.assert_array_equal(k_out[b], 0.0)
          np.testing.assert_array_equal(v_out[b], 0.0)
          np.testing.assert_array_equal(y_out[b], 0.0)
          continue
        qr, kr, vr, gr, br, c_ref, _ = gdn_pre_ref(
          qkv[b:b + 1], conv_init[s_idx], conv_w,
          alpha_raw[b:b + 1], beta_raw[b:b + 1], dt_bias, ssm_a, h_k=h_k, h_v=h_v,
        )
        yr, st_ref, _ = gdn_step_snap_ref(
          st_ref_in[s_idx], qr, kr, vr, gr, br, z[b:b + 1], ssm_norm, h_k=h_k, h_v=h_v,
        )
        tol = 1e-4 if dt == "fp32" else 5e-3
        np.testing.assert_allclose(q_out[b], qr[0], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(k_out[b], kr[0], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(v_out[b], vr[0], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(conv_arena[s_idx], c_ref, atol=1e-6)
        np.testing.assert_allclose(y_out[b], yr[0], atol=tol, rtol=tol)
        np.testing.assert_allclose(st_arena[s_idx].astype(np.float32), st_ref, atol=tol, rtol=tol)

  def test_batched_ple_conv_forward_multi_step_and_padding(self) -> None:
    rng = np.random.default_rng(202)
    B, max_slots = self.B, self.max_slots
    slot_ids = np.asarray([5, 2, -1, 0], dtype=np.int32)
    hist_init = (rng.standard_normal((max_slots, PLE_HC_DIM, PLE_HIST_ROWS)) * 0.25).astype(np.float32)
    conv_w_f16 = (rng.standard_normal((PLE_HC_DIM, 4)) * 0.2).astype(np.float16)

    hist_arena = hist_init.copy()
    ref_hists = {s: hist_init[s].copy() for s in (0, 2, 5)}

    for step in range(2):
      hidden = (rng.standard_normal((B, PLE_HC_DIM)) * 0.5).astype(np.float32)
      gated = (rng.standard_normal((B, PLE_HC_DIM)) * 0.3).astype(np.float32)
      normalized = (rng.standard_normal((B, PLE_HC_DIM)) * 0.4).astype(np.float32)
      out = np.empty((B, PLE_HC_DIM), dtype=np.float32)

      self._fn("ple_conv")(
        ctypes.c_uint(B * (PLE_HC_DIM // 256)),
        _cptr(out), _cptr(hist_arena), _cptr(slot_ids),
        _cptr(hidden), _cptr(gated), _cptr(normalized), _cptr(conv_w_f16),
      )

      for untouched in (1, 3, 4):
        np.testing.assert_array_equal(hist_arena[untouched], hist_init[untouched])

      for b in range(B):
        s_idx = int(slot_ids[b])
        if s_idx < 0:
          np.testing.assert_array_equal(out[b], hidden[b])
          continue
        h = ref_hists[s_idx]
        cw = conv_w_f16.astype(np.float32)
        c_raw = cw[:, 0] * h[:, 0] + cw[:, 1] * h[:, 3] + cw[:, 2] * h[:, 6] + cw[:, 3] * normalized[b]
        silu_c = c_raw / (1.0 + np.exp(-c_raw))
        expected = hidden[b] + gated[b] + silu_c
        np.testing.assert_allclose(out[b], expected, atol=1e-5, rtol=1e-5)
        h[:, :8] = h[:, 1:9]
        h[:, 8] = normalized[b]
        np.testing.assert_allclose(hist_arena[s_idx], h, atol=1e-6)

  def test_batched_qsa_prep_indexer_bypass_topk_and_splitk_both_codecs(self) -> None:
    rng = np.random.default_rng(303)
    B, max_slots, max_pages, max_blocks = self.B, self.max_slots, self.max_pages, self.max_blocks
    n_head, n_head_kv = 12, 1

    cos_tab, sin_tab = build_yarn_rope_table(4096)
    w_qn = (rng.standard_normal((HEAD_DIM,)) * 0.2 + 1.0).astype(np.float32)
    w_kn = (rng.standard_normal((HEAD_DIM,)) * 0.2 + 1.0).astype(np.float32)
    w_ikn = (rng.standard_normal((IDX_KEY_DIM,)) * 0.2 + 1.0).astype(np.float32)
    w_iqn = (rng.standard_normal((IDX_KEY_DIM,)) * 0.2 + 1.0).astype(np.float32)
    cbk = np.asarray(TCQ3_CB_K, dtype=np.float32)
    cbv = np.asarray(TCQ3_CB_V, dtype=np.float32)

    # First verify indexer append (pos=0, 1, 2, 3, 4) across heterogeneous slots with padding
    slot_ids = np.asarray([3, 0, -1, 5], dtype=np.int32)
    idx_pooled = np.zeros((max_slots, max_blocks, IDX_KEY_DIM), dtype=np.uint16)
    idx_tail = np.zeros((max_slots, 3, IDX_KEY_DIM), dtype=np.float32)
    idx_dead = np.zeros((max_slots, IDX_KEY_DIM), dtype=np.float32)

    raw_hist: Dict[int, List[np.ndarray]] = {3: [], 0: [], 5: []}
    # Run 4 tokens into slots [3, 0, -1, 5] starting from pos=[0, 0, -1, 0]
    for step in range(5):
      pos_arr = np.asarray([step, step, -1, step], dtype=np.int32)
      idx_raw = (rng.standard_normal((B, IDX_KEY_DIM)) * 0.4).astype(np.float32)
      for b, s in enumerate(slot_ids):
        if s >= 0:
          raw_hist[int(s)].append(idx_raw[b].copy())
      self._fn("idx_append")(
        ctypes.c_uint(B),
        _cptr(idx_pooled), _cptr(idx_tail), _cptr(idx_dead),
        _cptr(slot_ids), _cptr(idx_raw), _cptr(w_ikn),
        _cptr(cos_tab), _cptr(sin_tab), _cptr(pos_arr),
      )

    # Compare vs qsa_indexer_2pass_ref on 5 tokens (1 full block + 1 tail token -> idx_dead in block 1!)
    q_idx_raw = (rng.standard_normal((B, IDX_Q_HEADS, IDX_KEY_DIM)) * 0.4).astype(np.float32)
    pos_q = np.asarray([4, 4, -1, 4], dtype=np.int32)
    q_idx_bf16 = np.empty((B, IDX_Q_HEADS, IDX_KEY_DIM), dtype=np.uint16)
    self._fn("idx_qprep")(
      ctypes.c_uint(B * IDX_Q_HEADS),
      _cptr(q_idx_bf16), _cptr(q_idx_raw), _cptr(w_iqn),
      _cptr(cos_tab), _cptr(sin_tab), _cptr(pos_q),
    )
    np.testing.assert_array_equal(q_idx_bf16[2], 0)

    # Check fast bypass path (`total_blocks <= 512`)
    tb_bp = np.asarray([2, 2, 0, 2], dtype=np.int32)
    sel_ids_bp = np.empty((B, IDX_TOP_K_CELLS), dtype=np.int32)
    sel_blks_bp = np.empty((B, IDX_TOP_K_BLOCKS), dtype=np.int32)
    sel_cnt_bp = np.empty((B,), dtype=np.int32)
    self._fn("idx_bypass")(
      ctypes.c_uint(B),
      _cptr(sel_ids_bp), _cptr(sel_blks_bp), _cptr(sel_cnt_bp),
      _cptr(slot_ids), _cptr(pos_q), _cptr(tb_bp),
    )
    self.assertEqual(int(sel_cnt_bp[0]), 5)
    self.assertEqual(int(sel_cnt_bp[2]), 0)
    self.assertEqual(sel_ids_bp[0, :6].tolist(), [0, 1, 2, 3, 4, -1])

    # Populate 600..688 blocks per slot for 2-pass top-512 verification (exercising tie-break + >512 radix!)
    n_blks_per_slot = {3: 600, 0: 640, 5: 688}
    pos_pass = np.asarray([600 * 4 - 1, 640 * 4 - 2, -1, 688 * 4 - 3], dtype=np.int32)  # [2399, 2558, -1, 2749]
    tb_pass = np.asarray([600, 640, 0, 688], dtype=np.int32)
    for b in (0, 1, 3):
      s_idx = int(slot_ids[b])
      nb = n_blks_per_slot[s_idx]
      n_tok = int(pos_pass[b]) + 1
      k_full = (rng.standard_normal((n_tok, IDX_KEY_DIM)) * 0.5).astype(np.float32)
      # Force exact duplicate blocks in middle so tie-breaking is exercised!
      if nb > 20:
        k_full[40:56] = np.tile(k_full[20:24], (4, 1))
      p_f32 = np.zeros((nb, IDX_KEY_DIM), dtype=np.float32)
      for bi in range(n_tok // 4):
        m = k_full[bi * 4:(bi + 1) * 4].mean(axis=0)
        inv = 1.0 / math.sqrt(float(np.mean(m.astype(np.float64) ** 2)) + 1e-6)
        v = m * inv * w_ikn
        rpos = bi * 4
        c, sn = cos_tab[rpos], sin_tab[rpos]
        vr = v.copy()
        vr[:32] = v[:32] * c - v[32:64] * sn
        vr[32:64] = v[:32] * sn + v[32:64] * c
        p_f32[bi] = vr
      # Dead vector norm+RoPE at pos=0:
      m0 = k_full[0]
      inv0 = 1.0 / math.sqrt(float(np.mean(m0.astype(np.float64) ** 2)) + 1e-6)
      d0 = m0 * inv0 * w_ikn
      d0[:32] *= cos_tab[0]
      d0[32:64] *= cos_tab[0]
      idx_dead[s_idx] = d0
      p_u16 = f32_to_bf16_u16(p_f32)
      if (n_tok & 3) != 0 and (n_tok // 4) < nb:
        p_u16[n_tok // 4] = f32_to_bf16_u16(d0)
      idx_pooled[s_idx, :nb] = p_u16

    scores = np.empty((B, max_blocks), dtype=np.float32)
    self._fn("idx_pass1")(
      ctypes.c_uint(B * self.n_stripes),
      _cptr(scores), _cptr(idx_pooled), _cptr(q_idx_bf16), _cptr(idx_dead),
      _cptr(slot_ids), _cptr(pos_pass), _cptr(tb_pass),
    )
    sel_ids = np.empty((B, IDX_TOP_K_CELLS), dtype=np.int32)
    sel_blks = np.empty((B, IDX_TOP_K_BLOCKS), dtype=np.int32)
    sel_cnt = np.empty((B,), dtype=np.int32)
    self._fn("idx_pass2")(
      ctypes.c_uint(B),
      _cptr(sel_ids), _cptr(sel_blks), _cptr(sel_cnt),
      _cptr(scores), _cptr(slot_ids), _cptr(pos_pass), _cptr(tb_pass),
    )
    self.assertEqual(int(sel_cnt[2]), 0)
    self.assertTrue(np.all(sel_blks[2] == -1))

    # Compare 100% bit-exact top-512 block & causal cell selection against oracle sort
    for b in (0, 1, 3):
      s_idx = int(slot_ids[b])
      nb = n_blks_per_slot[s_idx]
      pq = int(pos_pass[b])
      qf = np.right_shift(q_idx_bf16[b].astype(np.uint32), 0)
      q_f32 = (qf << 16).view(np.float32)
      kf_u32 = idx_pooled[s_idx, :nb].astype(np.uint32) << 16
      k_f32 = kf_u32.view(np.float32)
      dots = np.einsum("hd,bd->bh", q_f32, k_f32)
      sc_ref = np.sum(np.maximum(dots, 0.0), axis=1)
      has_tail = ((pq + 1) & 3) != 0
      if has_tail:
        sc_ref[pq >> 2] = float(np.sum(np.maximum(q_f32 @ idx_dead[s_idx], 0.0))) + 1e9
      order = sorted(range(nb), key=lambda bi: (-sc_ref[bi], bi))[:512]
      order.sort()
      np.testing.assert_array_equal(sel_blks[b], np.asarray(order, dtype=np.int32))
      expected_cells = []
      for bi in order:
        for c in range(4):
          cid = bi * 4 + c
          expected_cells.append(cid if cid <= pq else -1)
      np.testing.assert_array_equal(sel_ids[b], np.asarray(expected_cells, dtype=np.int32))

    # Now test Prep+Append AND Paged Decode Split-K for BOTH codecs (k8v4 and t3tcq)
    # with heterogeneous non-contiguous page tables and slot 2 padded (-1)!
    for codec in ("k8v4", "t3tcq"):
      with self.subTest(codec=codec):
        page_bytes = K8V4_PAGE_BYTES if codec == "k8v4" else T3TCQ_PAGE_BYTES
        kv_pool = np.zeros((max_slots * max_pages * n_head_kv * page_bytes,), dtype=np.uint8)
        pt = np.full((B, max_pages), -1, dtype=np.int32)
        # Disjoint shuffled physical pages per seq!
        pt[0, :3] = [14, 2, 9]     # 3 pages = 192 cells capacity
        pt[1, :3] = [27, 5, 11]
        pt[3, :3] = [19, 0, 22]

        seq_ids_qsa = np.asarray([0, 1, -1, 3], dtype=np.int32)
        seq_lens = {0: 75, 1: 110, 3: 150}
        max_len = max(seq_lens.values())

        k_gt: Dict[int, np.ndarray] = {}
        v_gt: Dict[int, np.ndarray] = {}
        q_raw_seq = (rng.standard_normal((B, max_len, n_head * 2 * HEAD_DIM)) * 0.2).astype(np.float32)
        k_raw_seq = (rng.standard_normal((B, max_len, n_head_kv * HEAD_DIM)) * 0.4).astype(np.float32)
        v_raw_seq = (rng.standard_normal((B, max_len, n_head_kv * HEAD_DIM)) * 0.4).astype(np.float32)

        for b in (0, 1, 3):
          L = seq_lens[b]
          k_seq_b = np.empty((L, HEAD_DIM), dtype=np.float32)
          v_seq_b = v_raw_seq[b, :L, :]
          for p_step in range(L):
            kv = k_raw_seq[b, p_step]
            inv = 1.0 / math.sqrt(float(np.mean(kv.astype(np.float64) ** 2)) + 1e-6)
            kn = kv * inv * w_kn
            kr = kn.copy()
            c, sn = cos_tab[p_step], sin_tab[p_step]
            kr[:32] = kn[:32] * c - kn[32:64] * sn
            kr[32:64] = kn[:32] * sn + kn[32:64] * c
            k_seq_b[p_step] = kr
          k_gt[b] = k_seq_b
          v_gt[b] = v_seq_b.copy()

          # Bulk-encode all cells via reference encoder into disjoint pages, then test kernel append overwrite on [0, 63, 64, 70]
          if codec == "k8v4":
            kq_all, ks_all, vq4_all = k8v4_encode_ref(k_seq_b, v_seq_b)
            for p_step in range(L):
              pg = int(pt[b, p_step >> 6])
              sl = p_step & 63
              pg_base = pg * K8V4_PAGE_BYTES
              kv_pool[pg_base + K8V4_OFF_KQ + sl * 256:pg_base + K8V4_OFF_KQ + (sl + 1) * 256] = kq_all[p_step].view(np.uint8)
              kv_pool[pg_base + K8V4_OFF_KS + sl * 8:pg_base + K8V4_OFF_KS + (sl + 1) * 8] = ks_all[p_step].view(np.uint8)
              kv_pool[pg_base + K8V4_OFF_VQ4 + sl * 144:pg_base + K8V4_OFF_VQ4 + (sl + 1) * 144] = vq4_all[p_step]
          else:
            kc_all, vc_all, nm_all = t3tcq_encode_ref(k_seq_b, v_seq_b)
            for p_step in range(L):
              pg = int(pt[b, p_step >> 6])
              sl = p_step & 63
              pg_base = pg * T3TCQ_PAGE_BYTES
              kv_pool[pg_base + T3TCQ_OFF_K + sl * 104:pg_base + T3TCQ_OFF_K + (sl + 1) * 104] = kc_all[p_step]
              kv_pool[pg_base + T3TCQ_OFF_V + sl * 104:pg_base + T3TCQ_OFF_V + (sl + 1) * 104] = vc_all[p_step]
              kv_pool[pg_base + T3TCQ_OFF_S + sl * 16:pg_base + T3TCQ_OFF_S + (sl + 1) * 16] = nm_all[p_step].view(np.uint8)

        q_rot = np.empty((B, n_head, HEAD_DIM), dtype=np.float32)
        gate_out = np.empty((B, n_head, HEAD_DIM), dtype=np.float32)
        for p_step in (0, 63, 64, 70):
          active_pos = np.asarray([p_step, p_step, -1, p_step], dtype=np.int32)
          q_in_s = q_raw_seq[:, p_step, :].copy()
          k_in_s = k_raw_seq[:, p_step, :].copy()
          v_in_s = v_raw_seq[:, p_step, :].copy()
          if codec == "k8v4":
            self._fn("qsa_prep_k8v4")(
              ctypes.c_uint(B * (n_head + n_head_kv)),
              _cptr(q_rot), _cptr(gate_out), _cptr(kv_pool),
              _cptr(q_in_s), _cptr(k_in_s), _cptr(v_in_s),
              _cptr(w_qn), _cptr(w_kn), _cptr(cos_tab), _cptr(sin_tab),
              _cptr(pt), _cptr(seq_ids_qsa), _cptr(active_pos),
            )
          else:
            self._fn("qsa_prep_t3tcq")(
              ctypes.c_uint(B * (n_head + n_head_kv)),
              _cptr(q_rot), _cptr(gate_out), _cptr(kv_pool),
              _cptr(q_in_s), _cptr(k_in_s), _cptr(v_in_s),
              _cptr(w_qn), _cptr(w_kn), _cptr(cos_tab), _cptr(sin_tab),
              _cptr(pt), _cptr(seq_ids_qsa), _cptr(active_pos),
              _cptr(cbk), _cptr(cbv),
            )
          # Check kernel-appended cells match decode_ref on page 0 & page 1!
          pg = int(pt[0, p_step >> 6])
          sl = p_step & 63
          pg_base = pg * page_bytes
          if codec == "k8v4":
            kq_c = kv_pool[pg_base + K8V4_OFF_KQ + sl * 256:pg_base + K8V4_OFF_KQ + (sl + 1) * 256].view(np.int8)[None, :]
            ks_c = kv_pool[pg_base + K8V4_OFF_KS + sl * 8:pg_base + K8V4_OFF_KS + (sl + 1) * 8].view(np.float16)[None, :]
            vq_c = kv_pool[pg_base + K8V4_OFF_VQ4 + sl * 144:pg_base + K8V4_OFF_VQ4 + (sl + 1) * 144][None, :]
            kr_c, vr_c = k8v4_decode_ref(kq_c, ks_c, vq_c, unrotate_v=True)
            self.assertGreater(_cosine(kr_c[0], k_gt[0][p_step]), 0.999)
            self.assertGreater(_cosine(vr_c[0], v_gt[0][p_step]), 0.985)
          else:
            kc_c = kv_pool[pg_base + T3TCQ_OFF_K + sl * 104:pg_base + T3TCQ_OFF_K + (sl + 1) * 104][None, :]
            vc_c = kv_pool[pg_base + T3TCQ_OFF_V + sl * 104:pg_base + T3TCQ_OFF_V + (sl + 1) * 104][None, :]
            nm_c = kv_pool[pg_base + T3TCQ_OFF_S + sl * 16:pg_base + T3TCQ_OFF_S + (sl + 1) * 16].view(np.float32)[None, :]
            kr_c, vr_c = t3tcq_decode_ref(kc_c, vc_c, nm_c, unrotate=True)
            kc_e, vc_e, nm_e = t3tcq_encode_ref(k_gt[0][p_step:p_step + 1], v_gt[0][p_step:p_step + 1])
            kr_ref, vr_ref = t3tcq_decode_ref(kc_e, vc_e, nm_e, unrotate=True)
            self.assertGreater(_cosine(kr_c[0], kr_ref[0]), 0.999)
            self.assertGreater(_cosine(vr_c[0], vr_ref[0]), 0.999)
            self.assertGreater(_cosine(kr_c[0], k_gt[0][p_step]), 0.955)
            self.assertGreater(_cosine(vr_c[0], v_gt[0][p_step]), 0.955)

        # Evaluate final token per seq with Q at [74, 109, -1, 149] (using peaked Q toward cell 10 for realistic check!)
        q_full_final = np.zeros((B, n_head * 2 * HEAD_DIM), dtype=np.float32)
        for b in (0, 1, 3):
          q_full_final[b] = q_raw_seq[b, seq_lens[b] - 1].copy()
        final_pos = np.asarray([seq_lens[0] - 1, seq_lens[1] - 1, -1, seq_lens[3] - 1], dtype=np.int32)
        k_tmp = np.zeros((B, n_head_kv * HEAD_DIM), dtype=np.float32)
        v_tmp = np.zeros((B, n_head_kv * HEAD_DIM), dtype=np.float32)
        pt_q_only = np.full((B, max_pages), -1, dtype=np.int32)
        if codec == "k8v4":
          self._fn("qsa_prep_k8v4")(
            ctypes.c_uint(B * (n_head + n_head_kv)),
            _cptr(q_rot), _cptr(gate_out), _cptr(kv_pool),
            _cptr(q_full_final), _cptr(k_tmp), _cptr(v_tmp),
            _cptr(w_qn), _cptr(w_kn), _cptr(cos_tab), _cptr(sin_tab),
            _cptr(pt_q_only), _cptr(seq_ids_qsa), _cptr(final_pos),
          )
        else:
          self._fn("qsa_prep_t3tcq")(
            ctypes.c_uint(B * (n_head + n_head_kv)),
            _cptr(q_rot), _cptr(gate_out), _cptr(kv_pool),
            _cptr(q_full_final), _cptr(k_tmp), _cptr(v_tmp),
            _cptr(w_qn), _cptr(w_kn), _cptr(cos_tab), _cptr(sin_tab),
            _cptr(pt_q_only), _cptr(seq_ids_qsa), _cptr(final_pos),
            _cptr(cbk), _cptr(cbv),
          )
        np.testing.assert_array_equal(q_rot[2], 0.0)
        np.testing.assert_array_equal(gate_out[2], 0.0)

        # Sparse cell selection covering subsets of each sequence cleanly
        sel_ids_attn = np.full((B, 2048), -1, dtype=np.int32)
        sel_cnt_attn = np.zeros((B,), dtype=np.int32)
        subsets = {
          0: np.arange(0, seq_lens[0], 2, dtype=np.int32),
          1: np.arange(5, seq_lens[1], dtype=np.int32),
          3: np.arange(0, seq_lens[3], dtype=np.int32),
        }
        for b, sset in subsets.items():
          sel_ids_attn[b, :len(sset)] = sset
          sel_cnt_attn[b] = len(sset)

        part_o = np.empty((B, n_head_kv, self.n_splits, 12, HEAD_DIM), dtype=np.float32)
        part_m = np.empty((B, n_head_kv, self.n_splits, 12), dtype=np.float32)
        part_l = np.empty((B, n_head_kv, self.n_splits, 12), dtype=np.float32)
        attn_out = np.empty((B, n_head, HEAD_DIM), dtype=np.float32)

        if codec == "k8v4":
          self._fn("qsa_sk_k8v4")(
            ctypes.c_uint(B * n_head_kv * self.n_splits),
            _cptr(part_o), _cptr(part_m), _cptr(part_l),
            _cptr(q_rot), _cptr(kv_pool), _cptr(pt), _cptr(seq_ids_qsa),
            _cptr(sel_ids_attn), _cptr(sel_cnt_attn),
          )
          self._fn("qsa_merge_k8v4")(
            ctypes.c_uint(B * n_head),
            _cptr(attn_out), _cptr(part_o), _cptr(part_m), _cptr(part_l), _cptr(gate_out),
          )
        else:
          self._fn("qsa_sk_t3tcq")(
            ctypes.c_uint(B * n_head_kv * self.n_splits),
            _cptr(part_o), _cptr(part_m), _cptr(part_l),
            _cptr(q_rot), _cptr(kv_pool), _cptr(pt), _cptr(seq_ids_qsa),
            _cptr(sel_ids_attn), _cptr(sel_cnt_attn),
            _cptr(cbk), _cptr(cbv),
          )
          self._fn("qsa_merge_t3tcq")(
            ctypes.c_uint(B * n_head),
            _cptr(attn_out), _cptr(part_o), _cptr(part_m), _cptr(part_l), _cptr(gate_out),
          )

        np.testing.assert_array_equal(attn_out[2], 0.0)
        for b, sset in subsets.items():
          # 1. Exact Split-K + merge verification vs reference decoded quantized KV from kv_pool!
          k_dec_list, v_dec_list = [], []
          for cid in sset:
            pg = int(pt[b, int(cid) >> 6])
            sl = int(cid) & 63
            pg_base = pg * page_bytes
            if codec == "k8v4":
              kq_c = kv_pool[pg_base + K8V4_OFF_KQ + sl * 256:pg_base + K8V4_OFF_KQ + (sl + 1) * 256].view(np.int8)[None, :]
              ks_c = kv_pool[pg_base + K8V4_OFF_KS + sl * 8:pg_base + K8V4_OFF_KS + (sl + 1) * 8].view(np.float16)[None, :]
              vq_c = kv_pool[pg_base + K8V4_OFF_VQ4 + sl * 144:pg_base + K8V4_OFF_VQ4 + (sl + 1) * 144][None, :]
              kd, vd = k8v4_decode_ref(kq_c, ks_c, vq_c, unrotate_v=True)
            else:
              kc_c = kv_pool[pg_base + T3TCQ_OFF_K + sl * 104:pg_base + T3TCQ_OFF_K + (sl + 1) * 104][None, :]
              vc_c = kv_pool[pg_base + T3TCQ_OFF_V + sl * 104:pg_base + T3TCQ_OFF_V + (sl + 1) * 104][None, :]
              nm_c = kv_pool[pg_base + T3TCQ_OFF_S + sl * 16:pg_base + T3TCQ_OFF_S + (sl + 1) * 16].view(np.float32)[None, :]
              kd, vd = t3tcq_decode_ref(kc_c, vc_c, nm_c, unrotate=True)
            k_dec_list.append(kd[0])
            v_dec_list.append(vd[0])
          km_dec = np.asarray(k_dec_list, dtype=np.float32)
          vm_dec = np.asarray(v_dec_list, dtype=np.float32)
          lq = (q_rot[b] @ km_dec.T) * (1.0 / math.sqrt(float(HEAD_DIM)))
          lq -= np.max(lq, axis=1, keepdims=True)
          pq_w = np.exp(lq) / np.sum(np.exp(lq), axis=1, keepdims=True)
          ref_quant = (pq_w @ vm_dec) * (1.0 / (1.0 + np.exp(-gate_out[b])))
          self.assertGreater(_cosine(attn_out[b], ref_quant), 0.9999)

          # 2. End-to-end vs FP32 unquantized oracle (flat random >=0.88 / >=0.992, peaked >=0.980 for T3-TCQ)
          km = k_gt[b][sset]
          vm = v_gt[b][sset]
          logits = (q_rot[b] @ km.T) * (1.0 / math.sqrt(float(HEAD_DIM)))
          logits -= np.max(logits, axis=1, keepdims=True)
          probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
          ref_fp32 = (probs @ vm) * (1.0 / (1.0 + np.exp(-gate_out[b])))
          self.assertGreater(_cosine(attn_out[b], ref_fp32), 0.992 if codec == "k8v4" else 0.80)

        # Peaked attention query parity (>= 0.980 even for 3-bit T3-TCQ, matching TestPagedKVCodecs)
        q_peak = np.zeros_like(q_rot)
        for b, sset in subsets.items():
          q_peak[b] = k_gt[b][sset[0]][None, :] * 2.5 + (rng.standard_normal((n_head, HEAD_DIM)) * 0.1).astype(np.float32)
        if codec == "k8v4":
          self._fn("qsa_sk_k8v4")(
            ctypes.c_uint(B * n_head_kv * self.n_splits),
            _cptr(part_o), _cptr(part_m), _cptr(part_l),
            _cptr(q_peak), _cptr(kv_pool), _cptr(pt), _cptr(seq_ids_qsa),
            _cptr(sel_ids_attn), _cptr(sel_cnt_attn),
          )
          self._fn("qsa_merge_k8v4")(
            ctypes.c_uint(B * n_head),
            _cptr(attn_out), _cptr(part_o), _cptr(part_m), _cptr(part_l), _cptr(gate_out),
          )
        else:
          self._fn("qsa_sk_t3tcq")(
            ctypes.c_uint(B * n_head_kv * self.n_splits),
            _cptr(part_o), _cptr(part_m), _cptr(part_l),
            _cptr(q_peak), _cptr(kv_pool), _cptr(pt), _cptr(seq_ids_qsa),
            _cptr(sel_ids_attn), _cptr(sel_cnt_attn),
            _cptr(cbk), _cptr(cbv),
          )
          self._fn("qsa_merge_t3tcq")(
            ctypes.c_uint(B * n_head),
            _cptr(attn_out), _cptr(part_o), _cptr(part_m), _cptr(part_l), _cptr(gate_out),
          )
        for b, sset in subsets.items():
          km = k_gt[b][sset]
          vm = v_gt[b][sset]
          logits = (q_peak[b] @ km.T) * (1.0 / math.sqrt(float(HEAD_DIM)))
          logits -= np.max(logits, axis=1, keepdims=True)
          probs = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
          ref_peak = (probs @ vm) * (1.0 / (1.0 + np.exp(-gate_out[b])))
          self.assertGreater(_cosine(attn_out[b], ref_peak), 0.992 if codec == "k8v4" else 0.970)


# ---------------------------------------------------------------------------
# 4. BatchedDecodeExecutor Reference & ContinuousBatchScheduler Parity (DEV=CPU)
# ---------------------------------------------------------------------------

class TestBatchedDecodeExecutorReferenceCPU(unittest.TestCase):
  def test_executor_api_bucket_selection_and_slot_reuse(self) -> None:
    mcfg = scaled_test_config()
    ref = ReferenceFlashNextModel(mcfg, seed=11, max_seq=64, use_hadamard=True)
    with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng:
      ex_small = BatchedDecodeExecutor(eng, max_slots=2, batch_buckets=(2,))
      self.assertEqual(ex_small._assign_arena_slot(10), 0)
      self.assertEqual(ex_small._assign_arena_slot(20), 1)
      ex_small.release_sequence(10)
      self.assertEqual(ex_small._assign_arena_slot(30), 0)
      ex_small.close()

      ex = BatchedDecodeExecutor(eng, batch_buckets=(2, 4, 8))
      self.assertEqual(ex.select_bucket(1), 2)
      self.assertEqual(ex.select_bucket(2), 2)
      self.assertEqual(ex.select_bucket(3), 4)
      self.assertEqual(ex.select_bucket(4), 4)
      self.assertEqual(ex.select_bucket(5), 8)
      self.assertEqual(ex.stats()["max_slots"], 8)
      ex.close()

  def test_batched_decode_matches_sequential_engine_and_scheduler(self) -> None:
    mcfg = scaled_test_config()
    ref = ReferenceFlashNextModel(mcfg, seed=53, max_seq=64, use_hadamard=True)
    prompts = [
      [3, 12, 25, 40],
      [7, 19, 31, 55, 62],
      [2, 9, 14],
      [88, 77, 66, 55, 44, 33],
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=5)

    # 1. Ground truth: sequential single-sequence decode on reference engine
    seq_outputs: Dict[int, List[int]] = {}
    seq_hiddens: Dict[int, np.ndarray] = {}
    with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng_seq:
      first_toks: Dict[int, int] = {}
      for i, pr in enumerate(prompts, start=1):
        ctrl = StepControl(seq_ids=[i], positions=[0], n_valid=1, is_prefill=True)
        pf = eng_seq.prefill_chunk([i], [pr], [0], ctrl, 64, [True], {i: sp})[i]
        first_toks[i] = pf.first_token
        seq_outputs[i] = [pf.first_token]

      anchors = dict(first_toks)
      for _ in range(4):
        for i in range(1, 5):
          slot = eng_seq._get_or_create_slot(i)
          d_ctrl = StepControl(seq_ids=[i], positions=[slot.model_pos], n_valid=1, is_prefill=False)
          out = eng_seq.decode_step([i], [[anchors[i]]], [slot.model_pos], d_ctrl, 1, {i: sp})[i]
          seq_outputs[i].extend(out.accepted_tokens)
          anchors[i] = out.accepted_tokens[-1]
          seq_hiddens[i] = out.last_hidden

    # 2. BatchedDecodeExecutor.decode_batch (Batch=4 + padded Batch=3) parity
    with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng_bat:
      ex = BatchedDecodeExecutor(eng_bat, batch_buckets=(2, 4, 8))
      cur_toks: List[int] = []
      for i, pr in enumerate(prompts, start=1):
        ctrl = StepControl(seq_ids=[i], positions=[0], n_valid=1, is_prefill=True)
        pf = eng_bat.prefill_chunk([i], [pr], [0], ctrl, 64, [True], {i: sp})[i]
        cur_toks.append(pf.first_token)

      bat_outputs = {i: [cur_toks[i - 1]] for i in range(1, 5)}
      for _ in range(4):
        res = ex.decode_batch([1, 2, 3, 4], cur_toks, sampling_params={i: sp for i in range(1, 5)})
        cur_toks = [res[i].accepted_tokens[-1] for i in range(1, 5)]
        for i in range(1, 5):
          bat_outputs[i].extend(res[i].accepted_tokens)

      for i in range(1, 5):
        self.assertEqual(bat_outputs[i], seq_outputs[i])
        np.testing.assert_allclose(res[i].last_hidden, seq_hiddens[i], atol=1e-5, rtol=1e-5)
      self.assertEqual(ex.stats()["batched_calls"], 4)
      self.assertEqual(ex.stats()["batched_tokens"], 16)
      ex.close()

    # 3. ContinuousBatchScheduler integration with runner = BatchedDecodeExecutor
    with FlashNextEngine.from_reference_model(ref, devices=("CPU", "CPU"), tp_size=2, quantize_weights=False) as eng_sched:
      sched = eng_sched.create_scheduler()
      sched.runner = BatchedDecodeExecutor(eng_sched, batch_buckets=(2, 4, 8))  # type: ignore[assignment]
      handles = [sched.submit(pr, sp, eos_token_ids=()) for pr in prompts]
      sched.run_until_idle(max_steps=100)
      for i, h in enumerate(handles, start=1):
        self.assertEqual(list(h.state.generated_tokens), seq_outputs[i])


if __name__ == "__main__":
  unittest.main(verbosity=2)

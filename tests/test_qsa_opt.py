"""Offline gfx1100 ISA/ELF audit, TinyGrad UOp dispatch, and Wave32+WMMA CPU parity tests for QSA optimizations.

Runs 100% on CPU (`DEV=CPU`) with zero GPU touches.
"""
from __future__ import annotations

import ctypes
import inspect
import math
import os
import re
import subprocess
import tempfile
import unittest
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("DEV", "CPU")

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import Ops

from flash_next import reference as ref
from flash_next.kernels.compiler import (
  MAX_LDS_BYTES,
  RDNA3_PRELUDE,
  SUPPORTED_AMD_RELOCS,
  compile_and_inspect_gfx1100,
  resolve_clang,
)
from flash_next.kernels.qsa_kernels import (
  HEAD_DIM,
  IDX_KEY_DIM,
  IDX_Q_HEADS,
  IDX_TOP_K_BLOCKS,
  IDX_TOP_K_CELLS,
  K8V4_OFF_KQ,
  K8V4_OFF_KS,
  K8V4_OFF_VQ4,
  K8V4_PAGE_BYTES,
  T3TCQ_OFF_K,
  T3TCQ_OFF_S,
  T3TCQ_OFF_V,
  T3TCQ_PAGE_BYTES,
  f32_to_bf16_round_np,
  k8v4_decode_ref,
  k8v4_encode_ref,
  list_qsa_kernels_for_audit,
  qsa_indexer_2pass_ref,
  qsa_indexer_bf16_decode_pass1_src,
  qsa_indexer_bf16_dense_topk_pass2_src,
  qsa_indexer_bf16_wmma_dense_pass1_src,
  qsa_indexer_bf16_wmma_pass1_src,
  qsa_indexer_bf16_wmma_topk,
  qsa_indexer_bf16_wmma_topk_pass2_src,
  qsa_indexer_fast_bypass_src,
  qsa_paged_prefill_wmma,
  qsa_paged_prefill_wmma_k8v4_src,
  qsa_paged_prefill_wmma_t3tcq_src,
  t3tcq_decode_ref,
  t3tcq_encode_ref,
)
from flash_next.loaders.gguf import f32_to_bf16_u16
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
# Self-Contained C++20 Wave32 + WMMA Simulator (Executes EXACT HIP sources!)
# ---------------------------------------------------------------------------

_SIM_CPU_PRELUDE = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
#define __builtin_amdgcn_rsqf(x) (1.0f / sqrtf(x))
#define __builtin_amdgcn_rsq(x) (1.0 / sqrt(x))
#define __builtin_amdgcn_sqrtf(x) sqrtf(x)
#define __builtin_fmaxf(a, b) fmaxf(a, b)
#define __builtin_amdgcn_ballot_w32(p) _sim_ballot((bool)(p))

struct _WaveShmem {
  std::barrier<>* bar;
  u32 vals[32];
  u16 mat_a[16][16];
  u16 mat_b[16][16];
};

struct _WgRuntime {
  std::barrier<>* wg_bar;
  u32 wg_x;
  u32 wg_y;
  u32 wg_z;
  _WaveShmem waves[8];
};

struct _SimThreadState {
  _WgRuntime* wg;
  u32 tidx;
};

static thread_local _SimThreadState _tl_sim = {nullptr, 0u};

DEV u32 tid() { return _tl_sim.tidx; }
DEV u32 lane_id() { return _tl_sim.tidx & 31u; }
DEV u32 wg_id() { return _tl_sim.wg->wg_x; }
DEV u32 wg_id_y() { return _tl_sim.wg->wg_y; }
DEV u32 wg_id_z() { return _tl_sim.wg->wg_z; }

#define BAR() do { _tl_sim.wg->wg_bar->arrive_and_wait(); } while (0)

DEV u32 ld_u16(const u8* p) { u16 v; std::memcpy(&v, p, 2); return (u32)v; }
DEV u32 ld_u32(const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; }
DEV u32x2 ld_u32x2(const u8* p) { u32x2 v; std::memcpy(&v, p, 8); return v; }
DEV u32x4 ld_u32x4(const u8* p) { u32x4 v; std::memcpy(&v, p, 16); return v; }
DEV f32x4 ld_f32x4(const float* p) { f32x4 v; std::memcpy(&v, p, 16); return v; }
DEV void st_f32x4(float* p, f32x4 v) { std::memcpy(p, &v, 16); }

DEV u32 _sim_ballot(bool pred) {
  const u32 w = _tl_sim.tidx >> 5;
  const u32 l = _tl_sim.tidx & 31u;
  _WaveShmem& ws = _tl_sim.wg->waves[w];
  ws.vals[l] = pred ? 1u : 0u;
  ws.bar->arrive_and_wait();
  u32 mask = 0u;
  for (u32 i = 0u; i < 32u; ++i) mask |= (ws.vals[i] << i);
  ws.bar->arrive_and_wait();
  return mask;
}

DEV u32 shfl_idx_u32(u32 v, u32 src_lane) {
  const u32 w = _tl_sim.tidx >> 5;
  const u32 l = _tl_sim.tidx & 31u;
  _WaveShmem& ws = _tl_sim.wg->waves[w];
  ws.vals[l] = v;
  ws.bar->arrive_and_wait();
  u32 res = ws.vals[src_lane & 31u];
  ws.bar->arrive_and_wait();
  return res;
}

DEV float shfl_idx_f32(float v, u32 src_lane) {
  u32 r = shfl_idx_u32(__builtin_bit_cast(u32, v), src_lane);
  return __builtin_bit_cast(float, r);
}

template<u32 M>
DEV u32 shfl_xor_c_u32(u32 v) { return shfl_idx_u32(v, lane_id() ^ M); }
template<u32 M>
DEV float shfl_xor_c_f32(float v) { return shfl_idx_f32(v, lane_id() ^ M); }
template<u32 M>
DEV i32 shfl_xor_c_i32(i32 v) { return (i32)shfl_idx_u32((u32)v, lane_id() ^ M); }

DEV u32 shfl_xor_u32(u32 v, u32 mask) { return shfl_idx_u32(v, lane_id() ^ mask); }
DEV float shfl_xor_f32(float v, u32 mask) { return shfl_idx_f32(v, lane_id() ^ mask); }
DEV i32 shfl_xor_i32(i32 v, u32 mask) { return (i32)shfl_idx_u32((u32)v, lane_id() ^ mask); }
DEV u32 _assert_uniform_lane(u32 l) {
  const u32 l0 = shfl_idx_u32(l, 0u);
  if (l != l0) {
    std::fprintf(stderr, "Non-uniform read_lane index on Wave32: lane=%u l=%u l0=%u\n", lane_id(), l, l0);
    std::abort();
  }
  return l0;
}
DEV float read_lane_f32(float v, u32 l) { return shfl_idx_f32(v, _assert_uniform_lane(l)); }
DEV i32 read_lane_i32(i32 v, u32 l) { return (i32)shfl_idx_u32((u32)v, _assert_uniform_lane(l)); }
DEV u32 read_lane_u32(u32 v, u32 l) { return shfl_idx_u32(v, _assert_uniform_lane(l)); }

DEV float sub8_sum(float v) {
  v += shfl_xor_c_f32<1u>(v);
  v += shfl_xor_c_f32<2u>(v);
  v += shfl_xor_c_f32<4u>(v);
  return v;
}
DEV float sub16_sum(float v) {
  v = sub8_sum(v);
  v += shfl_xor_c_f32<8u>(v);
  return v;
}
DEV float wave_sum(float v) {
  v = sub16_sum(v);
  v += shfl_xor_c_f32<16u>(v);
  return v;
}
DEV float wave_max(float v) {
  v = fmaxf(v, shfl_xor_c_f32<1u>(v));
  v = fmaxf(v, shfl_xor_c_f32<2u>(v));
  v = fmaxf(v, shfl_xor_c_f32<4u>(v));
  v = fmaxf(v, shfl_xor_c_f32<8u>(v));
  v = fmaxf(v, shfl_xor_c_f32<16u>(v));
  return v;
}

DEV float f16_to_f32(u32 h) { return (float)__builtin_bit_cast(f16, (u16)(h & 0xffffu)); }
DEV u16 f32_to_f16_bits(float v) { return __builtin_bit_cast(u16, (f16)v); }
DEV f16 f32_to_f16_clamped(float v) {
  float c = (v > 65504.0f) ? 65504.0f : ((v < -65504.0f) ? -65504.0f : v);
  return (f16)c;
}
DEV u32 pack_f16x2(float a, float b) {
  f16x2 v = {(f16)a, (f16)b};
  return __builtin_bit_cast(u32, v);
}
DEV float bf16_to_f32(u32 h) { return __builtin_bit_cast(float, (h & 0xffffu) << 16); }
DEV u16 f32_to_bf16_bits(float x) {
  u32 bits = __builtin_bit_cast(u32, x);
  u32 rounding_bias = ((bits >> 16) & 1u) + 0x7fffu;
  return (u16)((bits + rounding_bias) >> 16);
}
DEV u32 pack_bf16x2(float a, float b) {
  return (u32)f32_to_bf16_bits(a) | ((u32)f32_to_bf16_bits(b) << 16);
}

DEV float fast_expf(float x) { return expf(x); }
DEV float fast_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
DEV float fast_silu(float x) { return x * fast_sigmoid(x); }
DEV float fast_rsqrtf(float x) { return 1.0f / sqrtf(x); }
DEV float fast_rintf(float x) { return rintf(x); }
DEV bool is_finite_f32(float x) { return (__builtin_bit_cast(u32, x) & 0x7f800000u) != 0x7f800000u; }

DEV f32x8 wmma_f16_f32(f16x16 a, f16x16 b, f32x8 c) {
  const u32 w = _tl_sim.tidx >> 5;
  const u32 l = _tl_sim.tidx & 31u;
  const u32 l16 = l & 15u;
  const u32 half = l >> 4;
  u16 buf_a[16], buf_b[16];
  std::memcpy(buf_a, &a, 32);
  std::memcpy(buf_b, &b, 32);
  _WaveShmem& ws = _tl_sim.wg->waves[w];
  if (half == 0u) {
    for (int k = 0; k < 16; ++k) {
      ws.mat_a[l16][k] = buf_a[k];
      ws.mat_b[l16][k] = buf_b[k];
    }
  }
  ws.bar->arrive_and_wait();
  // Verify lanes 16..31 replicate A/B fragments on Wave32 WMMA as required by gfx1100
  if (half == 1u) {
    for (int k = 0; k < 16; ++k) {
      if (ws.mat_a[l16][k] != buf_a[k] || ws.mat_b[l16][k] != buf_b[k]) {
        std::fprintf(stderr, "Wave32 WMMA f16 lane half mismatch at lane=%u k=%d\n", l, k);
        std::abort();
      }
    }
  }
  f32x8 d;
  for (int i = 0; i < 8; ++i) {
    u32 row = (u32)i * 2u + half;
    float acc = c[i];
    for (int k = 0; k < 16; ++k) {
      f16 ha, hb;
      std::memcpy(&ha, &ws.mat_a[row][k], 2);
      std::memcpy(&hb, &ws.mat_b[l16][k], 2);
      acc += (float)ha * (float)hb;
    }
    d[i] = acc;
  }
  ws.bar->arrive_and_wait();
  return d;
}

DEV f32x8 wmma_bf16_f32(bf16x16 a, bf16x16 b, f32x8 c) {
  const u32 w = _tl_sim.tidx >> 5;
  const u32 l = _tl_sim.tidx & 31u;
  const u32 l16 = l & 15u;
  const u32 half = l >> 4;
  u16 buf_a[16], buf_b[16];
  std::memcpy(buf_a, &a, 32);
  std::memcpy(buf_b, &b, 32);
  _WaveShmem& ws = _tl_sim.wg->waves[w];
  if (half == 0u) {
    for (int k = 0; k < 16; ++k) {
      ws.mat_a[l16][k] = buf_a[k];
      ws.mat_b[l16][k] = buf_b[k];
    }
  }
  ws.bar->arrive_and_wait();
  if (half == 1u) {
    for (int k = 0; k < 16; ++k) {
      if (ws.mat_a[l16][k] != buf_a[k] || ws.mat_b[l16][k] != buf_b[k]) {
        std::fprintf(stderr, "Wave32 WMMA bf16 lane half mismatch at lane=%u k=%d\n", l, k);
        std::abort();
      }
    }
  }
  f32x8 d;
  for (int i = 0; i < 8; ++i) {
    u32 row = (u32)i * 2u + half;
    float acc = c[i];
    for (int k = 0; k < 16; ++k) {
      float fa = bf16_to_f32((u32)ws.mat_a[row][k]);
      float fb = bf16_to_f32((u32)ws.mat_b[l16][k]);
      acc += fa * fb;
    }
    d[i] = acc;
  }
  ws.bar->arrive_and_wait();
  return d;
}

template<typename Fn>
static void _sim_run_grid(u32 gx, u32 gy, u32 block_size, Fn&& fn) {
  const u32 nw = block_size >> 5;
  std::barrier<> wg_bar(block_size);
  std::vector<std::unique_ptr<std::barrier<>>> wbars;
  for (u32 w = 0; w < nw; ++w) wbars.push_back(std::make_unique<std::barrier<>>(32));
  _WgRuntime rt{};
  rt.wg_bar = &wg_bar;
  for (u32 w = 0; w < nw; ++w) rt.waves[w].bar = wbars[w].get();

  std::barrier<> step_bar(block_size + 1);
  bool done = false;
  std::vector<std::thread> threads;
  threads.reserve(block_size);
  for (u32 t = 0; t < block_size; ++t) {
    threads.emplace_back([&, t]() {
      _tl_sim.wg = &rt;
      _tl_sim.tidx = t;
      while (true) {
        step_bar.arrive_and_wait();
        if (done) break;
        fn();
        step_bar.arrive_and_wait();
      }
    });
  }
  for (u32 wy = 0; wy < gy; ++wy) {
    for (u32 wx = 0; wx < gx; ++wx) {
      rt.wg_x = wx;
      rt.wg_y = wy;
      rt.wg_z = 0u;
      step_bar.arrive_and_wait();
      step_bar.arrive_and_wait();
    }
  }
  done = true;
  step_bar.arrive_and_wait();
  for (auto& th : threads) th.join();
}

#define KERNEL(name, bsize) static void _kernel_##name
"""


_SIM_CACHE: Dict[str, Tuple[tempfile.TemporaryDirectory, ctypes.CDLL]] = {}


def _compile_qsa_sim(hip_src: str, kernel_name: str) -> ctypes.CDLL:
  """Compile an exact emitted QSA HIP kernel string into a CPU Wave32 simulator DLL."""
  if kernel_name in _SIM_CACHE:
    return _SIM_CACHE[kernel_name][1]

  if not hip_src.startswith(RDNA3_PRELUDE):
    raise ValueError(f"Kernel {kernel_name} does not start with RDNA3_PRELUDE")
  body = hip_src[len(RDNA3_PRELUDE):]
  body = body.replace("__attribute__((shared))", "alignas(16) static")

  pat = re.compile(rf"KERNEL\(\s*{re.escape(kernel_name)}\s*,\s*(\d+)\s*\)\s*\(([^)]*)\)", re.S)
  m = pat.search(body)
  if not m:
    raise ValueError(f"Could not find KERNEL({kernel_name}, ...) in source")
  bsize = int(m.group(1))
  params_str = m.group(2)
  p_names: List[str] = []
  for part in params_str.split(","):
    toks = part.strip().split()
    p_names.append(toks[-1].lstrip("*&"))

  launcher = f"""
extern "C" void sim_launch(u32 gx, u32 gy, {params_str}) {{
  _sim_run_grid(gx, gy, {bsize}u, [&]() {{
    _kernel_{kernel_name}({", ".join(p_names)});
  }});
}}
"""
  cpp_src = _SIM_CPU_PRELUDE + "\n" + body + "\n" + launcher
  td = tempfile.TemporaryDirectory(prefix=f"qsa_sim_{kernel_name}_")
  cpp_path = os.path.join(td.name, "sim.cpp")
  so_path = os.path.join(td.name, "sim.so")
  with open(cpp_path, "w", encoding="utf-8") as f:
    f.write(cpp_src)

  clang_bin = resolve_clang(None)
  cxx = clang_bin + "++" if not clang_bin.endswith("++") and os.path.exists(clang_bin + "++") else clang_bin
  r = subprocess.run(
    [cxx, "-x", "c++", "-shared", "-fPIC", "-O2", "-std=c++20", "-pthread", cpp_path, "-o", so_path],
    capture_output=True, text=True,
  )
  if r.returncode != 0:
    raise RuntimeError(f"Sim compile failed for {kernel_name}:\n{r.stderr}")
  lib = ctypes.CDLL(so_path)
  _SIM_CACHE[kernel_name] = (td, lib)
  return lib


def _ptr(arr: np.ndarray) -> ctypes.c_void_p:
  return ctypes.c_void_p(int(arr.ctypes.data))


def _bf16_u16_and_f32(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
  raw = (rng.standard_normal(shape) * scale).astype(np.float32)
  u16 = f32_to_bf16_u16(raw)
  f32 = f32_to_bf16_round_np(raw)
  return u16, f32


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (u16.astype(np.uint32) << 16).view(np.float32)


def _pack_k8v4_pool(k: np.ndarray, v: np.ndarray, n_pages: int, n_head_kv: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Encode `(n_cells, n_head_kv, 256)` into `kv_pool` + decoded float32 K, V."""
  n_cells = k.shape[0]
  assert n_pages * 64 >= n_cells
  pool = np.zeros((n_pages, n_head_kv, K8V4_PAGE_BYTES), dtype=np.uint8)
  k_dec = np.zeros_like(k, dtype=np.float32)
  v_dec = np.zeros_like(v, dtype=np.float32)
  for kvh in range(n_head_kv):
    kq, ks, vq4 = k8v4_encode_ref(k[:, kvh, :], v[:, kvh, :])
    kd, vd = k8v4_decode_ref(kq, ks, vq4, unrotate_v=True)
    k_dec[:, kvh, :] = kd
    v_dec[:, kvh, :] = vd
    for cid in range(n_cells):
      pg = cid >> 6
      c = cid & 63
      pool[pg, kvh, K8V4_OFF_KQ + c * 256 : K8V4_OFF_KQ + (c + 1) * 256] = kq[cid].view(np.uint8)
      pool[pg, kvh, K8V4_OFF_KS + c * 8 : K8V4_OFF_KS + (c + 1) * 8] = ks[cid].view(np.uint8)
      pool[pg, kvh, K8V4_OFF_VQ4 + c * 144 : K8V4_OFF_VQ4 + (c + 1) * 144] = vq4[cid]
  return pool, k_dec, v_dec


def _pack_t3tcq_pool(k: np.ndarray, v: np.ndarray, n_pages: int, n_head_kv: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
  n_cells = k.shape[0]
  assert n_pages * 64 >= n_cells
  pool = np.zeros((n_pages, n_head_kv, T3TCQ_PAGE_BYTES), dtype=np.uint8)
  k_dec = np.zeros_like(k, dtype=np.float32)
  v_dec = np.zeros_like(v, dtype=np.float32)
  for kvh in range(n_head_kv):
    kc, vc, norms = t3tcq_encode_ref(k[:, kvh, :], v[:, kvh, :])
    kd, vd = t3tcq_decode_ref(kc, vc, norms, unrotate=True)
    k_dec[:, kvh, :] = kd
    v_dec[:, kvh, :] = vd
    for cid in range(n_cells):
      pg = cid >> 6
      c = cid & 63
      pool[pg, kvh, T3TCQ_OFF_K + c * 104 : T3TCQ_OFF_K + (c + 1) * 104] = kc[cid]
      pool[pg, kvh, T3TCQ_OFF_V + c * 104 : T3TCQ_OFF_V + (c + 1) * 104] = vc[cid]
      pool[pg, kvh, T3TCQ_OFF_S + c * 16 : T3TCQ_OFF_S + (c + 1) * 16] = norms[cid].view(np.uint8)
  return pool, k_dec, v_dec


# ---------------------------------------------------------------------------
# Part A: Offline gfx1100 ISA/ELF Audit & Occupancy Checks
# ---------------------------------------------------------------------------

class TestQSAOptOfflineELF(unittest.TestCase):
  def _check_kernel(self, src: str, kname: str, *, max_lds: int = MAX_LDS_BYTES) -> Any:
    ins = compile_and_inspect_gfx1100(src, kname)
    self.assertEqual(ins.scratch_bytes, 0, f"{kname} spilled scratch={ins.scratch_bytes}")
    self.assertFalse(ins.uses_flat_scratch, f"{kname} uses flat scratch")
    self.assertLessEqual(ins.lds_bytes, max_lds, f"{kname} LDS={ins.lds_bytes} > {max_lds}")
    self.assertTrue(set(ins.reloc_types) <= SUPPORTED_AMD_RELOCS, f"{kname} relocs={ins.reloc_types}")
    self.assertTrue(ins.rodata_kd_at_zero, f"{kname} kd not at 0")
    self.assertTrue(ins.tinygrad_llvm_ok, f"{kname} failed TinyGrad AMDLLVMCompiler")
    return ins

  def _clang_occupancy_and_warnings(self, src: str) -> Tuple[int, int, str]:
    clang_bin = resolve_clang(None)
    p = subprocess.run(
      [clang_bin, "-x", "hip", "--offload-device-only", "--offload-arch=gfx1100",
       "-nogpulib", "-nogpuinc", "-O3", "-S", "-o", "-", "-"],
      input=src, text=True, capture_output=True,
    )
    self.assertEqual(p.returncode, 0, p.stderr)
    occ = int(re.search(r";\s*Occupancy:\s*(\d+)", p.stdout).group(1))
    nv = int(re.search(r";\s*NumVgprs:\s*(\d+)", p.stdout).group(1))
    return occ, nv, p.stderr.strip()

  def test_audit_registry_all_clean(self):
    for kname, src in list_qsa_kernels_for_audit():
      with self.subTest(kernel=kname):
        max_lds = 17408 if "wmma_pass1" in kname else MAX_LDS_BYTES
        self._check_kernel(src, kname, max_lds=max_lds)

  def test_indexer_matrix_elf_and_occupancy(self):
    cases: List[Tuple[str, str, int, int]] = [
      ("bp_nq1", qsa_indexer_fast_bypass_src(1, "bp_nq1"), MAX_LDS_BYTES, 12),
      ("bp_nq8", qsa_indexer_fast_bypass_src(8, "bp_nq8"), MAX_LDS_BYTES, 12),
      ("dec1_8k", qsa_indexer_bf16_decode_pass1_src(8192, 64, "dec1_8k"), MAX_LDS_BYTES, 12),
      ("dec1_32k", qsa_indexer_bf16_decode_pass1_src(32768, 256, "dec1_32k"), MAX_LDS_BYTES, 12),
      ("wdense1_nq2", qsa_indexer_bf16_wmma_dense_pass1_src(2, 256, 8, 32, "wdense1_nq2"), MAX_LDS_BYTES, 8),
      ("wdense1_nq7", qsa_indexer_bf16_wmma_dense_pass1_src(7, 512, 16, 32, "wdense1_nq7"), MAX_LDS_BYTES, 8),
      ("wdense1_nq8_8k", qsa_indexer_bf16_wmma_dense_pass1_src(8, 8192, 256, 32, "wdense1_nq8_8k"), MAX_LDS_BYTES, 10),
      ("wdense1_nq8_32k", qsa_indexer_bf16_wmma_dense_pass1_src(8, 32768, 256, 128, "wdense1_nq8_32k"), MAX_LDS_BYTES, 10),
      ("wdense1_nq16_8k", qsa_indexer_bf16_wmma_dense_pass1_src(16, 8192, 192, 48, "wdense1_nq16_8k"), MAX_LDS_BYTES, 10),
      ("wdense1_nq1024", qsa_indexer_bf16_wmma_dense_pass1_src(1024, 2048, 2, 1024, "wdense1_nq1024"), MAX_LDS_BYTES, 10),
      ("wdense1_nq2048", qsa_indexer_bf16_wmma_dense_pass1_src(2048, 2048, 2, 1024, "wdense1_nq2048"), MAX_LDS_BYTES, 10),
      ("dtopk2_nq1_8k", qsa_indexer_bf16_dense_topk_pass2_src(1, 8192, "dtopk2_nq1_8k"), MAX_LDS_BYTES, 12),
      ("dtopk2_nq8_8k", qsa_indexer_bf16_dense_topk_pass2_src(8, 8192, "dtopk2_nq8_8k"), MAX_LDS_BYTES, 12),
      ("dtopk2_nq8_32k", qsa_indexer_bf16_dense_topk_pass2_src(8, 32768, "dtopk2_nq8_32k"), MAX_LDS_BYTES, 12),
      ("dtopk2_nq2048", qsa_indexer_bf16_dense_topk_pass2_src(2048, 2048, "dtopk2_nq2048"), MAX_LDS_BYTES, 12),
      ("wpass1_nq32", qsa_indexer_bf16_wmma_pass1_src(32, 4, 4096, "wpass1_nq32"), 17408, 8),
      ("wpass1_nq64", qsa_indexer_bf16_wmma_pass1_src(64, 16, 1024, "wpass1_nq64"), 17408, 8),
      ("wpass1_nq1024_s16", qsa_indexer_bf16_wmma_pass1_src(1024, 16, 1024, "wpass1_nq1024_s16"), 17408, 8),
      ("wpass1_nq2048_s16", qsa_indexer_bf16_wmma_pass1_src(2048, 16, 2048, "wpass1_nq2048_s16"), 17408, 8),
      ("wtopk2_nq64", qsa_indexer_bf16_wmma_topk_pass2_src(64, 16, "wtopk2_nq64"), MAX_LDS_BYTES, 12),
      ("wtopk2_nq1024", qsa_indexer_bf16_wmma_topk_pass2_src(1024, 16, "wtopk2_nq1024"), MAX_LDS_BYTES, 12),
      ("wtopk2_nq2048", qsa_indexer_bf16_wmma_topk_pass2_src(2048, 16, "wtopk2_nq2048"), MAX_LDS_BYTES, 12),
    ]
    for kname, src, max_lds, min_occ in cases:
      with self.subTest(kernel=kname):
        ins = self._check_kernel(src, kname, max_lds=max_lds)
        occ, nv, warn = self._clang_occupancy_and_warnings(src)
        self.assertEqual(warn, "", f"{kname} compiler warnings: {warn}")
        self.assertGreaterEqual(occ, min_occ, f"{kname} Occ={occ} < {min_occ} (vgprs={nv}, lds={ins.lds_bytes})")
        if "wpass1_" in kname:
          self.assertLessEqual(ins.vgprs, 96, f"{kname} vgprs={ins.vgprs} too high")

  def test_prefill_matrix_elf_and_occupancy(self):
    cases: List[Tuple[str, str, int, int]] = [
      ("pf_k8_64_h12", qsa_paged_prefill_wmma_k8v4_src(64, 12, 1, kernel_name="pf_k8_64_h12"), 19000, 7),
      ("pf_k8_1024_h12", qsa_paged_prefill_wmma_k8v4_src(1024, 12, 1, kernel_name="pf_k8_1024_h12"), 19000, 7),
      ("pf_k8_2048_h12", qsa_paged_prefill_wmma_k8v4_src(2048, 12, 1, kernel_name="pf_k8_2048_h12"), 19000, 7),
      ("pf_k8_1024_h24_kv2", qsa_paged_prefill_wmma_k8v4_src(1024, 24, 2, kernel_name="pf_k8_1024_h24_kv2"), 19000, 7),
      ("pf_t3_64_h12", qsa_paged_prefill_wmma_t3tcq_src(64, 12, 1, kernel_name="pf_t3_64_h12"), 22000, 6),
      ("pf_t3_1024_h12", qsa_paged_prefill_wmma_t3tcq_src(1024, 12, 1, kernel_name="pf_t3_1024_h12"), 22000, 6),
      ("pf_t3_2048_h12", qsa_paged_prefill_wmma_t3tcq_src(2048, 12, 1, kernel_name="pf_t3_2048_h12"), 22000, 6),
      ("pf_t3_1024_h24_kv2", qsa_paged_prefill_wmma_t3tcq_src(1024, 24, 2, kernel_name="pf_t3_1024_h24_kv2"), 22000, 6),
    ]
    for kname, src, max_lds, min_occ in cases:
      with self.subTest(kernel=kname):
        ins = self._check_kernel(src, kname, max_lds=max_lds)
        occ, nv, warn = self._clang_occupancy_and_warnings(src)
        self.assertEqual(warn, "", f"{kname} compiler warnings: {warn}")
        self.assertGreaterEqual(occ, min_occ, f"{kname} Occ={occ} < {min_occ} (vgprs={nv}, lds={ins.lds_bytes})")


# ---------------------------------------------------------------------------
# Part B: Backward-Compatible Public API & DEV=CPU TinyGrad UOp Graph Checks
# ---------------------------------------------------------------------------

class TestQSAOptTinyGradAPI(unittest.TestCase):
  def test_public_signatures_preserved(self):
    sig_idx = inspect.signature(qsa_indexer_bf16_wmma_topk)
    self.assertEqual(
      list(sig_idx.parameters.keys()),
      ["idx_pooled_bf16", "q_idx_bf16", "idx_dead", "query_positions", "total_blocks_dev", "max_blocks", "stripe_blocks"],
    )
    self.assertEqual(sig_idx.parameters["max_blocks"].default, 8192)
    self.assertEqual(sig_idx.parameters["stripe_blocks"].default, 4096)

    sig_pf = inspect.signature(qsa_paged_prefill_wmma)
    self.assertEqual(
      list(sig_pf.parameters.keys()),
      ["q_in", "gate_in", "kv_pool", "page_table", "seq_ids", "selected_ids", "selected_counts",
       "codec", "n_head", "n_head_kv", "max_pages", "max_sel"],
    )
    self.assertEqual(sig_pf.parameters["codec"].default, "k8v4")

  def test_tinygrad_uop_dispatch_shapes(self):
    for nq, mb in [(1, 256), (1, 8192), (7, 8192), (8, 8192), (8, 32768), (64, 8192), (1024, 16384)]:
      pooled = Tensor.empty(mb, IDX_KEY_DIM, dtype=dtypes.uint16)
      q = Tensor.empty(nq, IDX_Q_HEADS, IDX_KEY_DIM, dtype=dtypes.uint16)
      dead = Tensor.empty(IDX_Q_HEADS, dtype=dtypes.float32)
      qpos = Tensor.empty(nq, dtype=dtypes.int32)
      tbd = Tensor.empty(1, dtype=dtypes.int32)
      sids, sblk, scnt = qsa_indexer_bf16_wmma_topk(pooled, q, dead, qpos, tbd, max_blocks=mb, stripe_blocks=4096)
      self.assertEqual(tuple(sids.shape), (nq, IDX_TOP_K_CELLS))
      self.assertEqual(tuple(sblk.shape), (nq, IDX_TOP_K_BLOCKS))
      self.assertEqual(tuple(scnt.shape), (nq,))
      self.assertTrue(_contains_program_uop(sids))

    for codec in ("k8v4", "t3tcq"):
      pbytes = K8V4_PAGE_BYTES if codec == "k8v4" else T3TCQ_PAGE_BYTES
      out = qsa_paged_prefill_wmma(
        Tensor.empty(64, 12, HEAD_DIM, dtype=dtypes.float32),
        Tensor.empty(64, 12, HEAD_DIM, dtype=dtypes.float32),
        Tensor.empty(64, 1, pbytes, dtype=dtypes.uint8),
        Tensor.empty(4, 128, dtype=dtypes.int32),
        Tensor.empty(64, dtype=dtypes.int32),
        Tensor.empty(64, 2048, dtype=dtypes.int32),
        Tensor.empty(64, dtype=dtypes.int32),
        codec=codec, n_head=12, n_head_kv=1, max_pages=128, max_sel=2048,
      )
      self.assertEqual(tuple(out.shape), (64, 12, HEAD_DIM))
      self.assertEqual(out.dtype, dtypes.float32)
      self.assertTrue(_contains_program_uop(out))


# ---------------------------------------------------------------------------
# Part C: Wave32 + WMMA CPU Simulator Parity vs Reference Implementations
# ---------------------------------------------------------------------------

class TestQSAOptWave32Parity(unittest.TestCase):
  def _check_topk_vs_ref(
    self,
    sel_ids: np.ndarray,
    sel_blks: np.ndarray,
    sel_cnt: np.ndarray,
    pooled_f32: np.ndarray,
    q_f32: np.ndarray,
    idx_dead: np.ndarray,
    qpos: np.ndarray,
    total_blocks: int,
    *,
    min_overlap: float = 0.996,
    ref_stripe_blocks: int = 4096,
  ):
    nq = qpos.shape[0]
    ref_blks, ref_cnt = qsa_indexer_2pass_ref(
      pooled_f32[:total_blocks], q_f32, idx_dead, qpos, stripe_blocks=ref_stripe_blocks
    )
    np.testing.assert_array_equal(sel_cnt, ref_cnt)
    for q in range(nq):
      pq = int(qpos[q])
      n_causal = max(0, (pq >> 2) + 1) if pq >= 0 else 0
      n_valid = min(total_blocks, n_causal)
      width = min(IDX_TOP_K_BLOCKS, n_valid)
      got_b = sel_blks[q, :width]
      exp_b = ref_blks[q, :width]
      if width > 0:
        self.assertTrue(np.all(np.diff(got_b) > 0), f"q={q}: selected_blocks not strictly sorted: {got_b[:16]}")
        self.assertGreaterEqual(int(got_b[0]), 0)
        self.assertLess(int(got_b[-1]), n_valid)
      # Unused tail entries must be -1
      self.assertTrue(np.all(sel_blks[q, width:] == -1), f"q={q}: trailing blocks not -1")
      # Verify selected_ids matches selected_blocks expanded to cells within pq
      got_ids = sel_ids[q, :int(sel_cnt[q])]
      exp_ids_list: List[int] = []
      for b in got_b:
        base = int(b) * 4
        for j in range(4):
          if base + j <= pq:
            exp_ids_list.append(base + j)
      np.testing.assert_array_equal(got_ids, np.asarray(exp_ids_list, dtype=np.int32))
      self.assertTrue(np.all(sel_ids[q, int(sel_cnt[q]):] == -1))

      overlap = 1.0 if width == 0 else (len(set(got_b.tolist()) & set(exp_b.tolist())) / width)
      self.assertGreaterEqual(overlap, min_overlap, f"q={q}: overlap={overlap:.4f} < {min_overlap}")

  def test_fast_bypass_parity(self):
    for nq, qpos_vals, total_blocks in [
      (1, [200], 256),
      (8, [-1, 0, 3, 4, 7, 199, 1023, 2500], 512),
    ]:
      with self.subTest(nq=nq, total_blocks=total_blocks):
        kname = f"sim_bp_{nq}_{total_blocks}"
        lib = _compile_qsa_sim(qsa_indexer_fast_bypass_src(nq, kname), kname)
        sel_ids = np.full((nq, IDX_TOP_K_CELLS), -99, dtype=np.int32)
        sel_blks = np.full((nq, IDX_TOP_K_BLOCKS), -99, dtype=np.int32)
        sel_cnt = np.full((nq,), -99, dtype=np.int32)
        qpos = np.asarray(qpos_vals, dtype=np.int32)
        tbd = np.asarray([total_blocks], dtype=np.int32)
        lib.sim_launch(nq, 1, _ptr(sel_ids), _ptr(sel_blks), _ptr(sel_cnt), _ptr(qpos), _ptr(tbd))
        # Dummy scores for reference (since width == n_valid <= 512, all valid blocks selected)
        pooled_f32 = np.zeros((total_blocks, IDX_KEY_DIM), dtype=np.float32)
        q_f32 = np.zeros((nq, IDX_Q_HEADS, IDX_KEY_DIM), dtype=np.float32)
        dead = np.zeros((IDX_KEY_DIM,), dtype=np.float32)
        self._check_topk_vs_ref(sel_ids, sel_blks, sel_cnt, pooled_f32, q_f32, dead, qpos, total_blocks, min_overlap=1.0)

  def test_decode_t1_dynamic_stripe_parity(self):
    rng = np.random.default_rng(101)
    max_blocks, stripe_blocks, n_stripes = 4096, 32, 128
    for pq in [2800, 2801, 2802, 2803]:
      total_blocks = 1200  # strictly < max_blocks to stress dynamic active_blocks striping
      with self.subTest(pq=pq):
        pooled_u16, pooled_f32 = _bf16_u16_and_f32(rng, (max_blocks, IDX_KEY_DIM), 0.3)
        q_u16, q_f32 = _bf16_u16_and_f32(rng, (1, IDX_Q_HEADS, IDX_KEY_DIM), 0.5)
        dead = rng.normal(0.0, 0.25, size=(IDX_KEY_DIM,)).astype(np.float32)
        qpos = np.asarray([pq], dtype=np.int32)
        tbd = np.asarray([total_blocks], dtype=np.int32)

        scores = np.full((1, max_blocks), -999.0, dtype=np.float32)
        sel_ids = np.full((1, IDX_TOP_K_CELLS), -99, dtype=np.int32)
        sel_blks = np.full((1, IDX_TOP_K_BLOCKS), -99, dtype=np.int32)
        sel_cnt = np.full((1,), -99, dtype=np.int32)

        lib1 = _compile_qsa_sim(qsa_indexer_bf16_decode_pass1_src(max_blocks, stripe_blocks, "sim_dec1"), "sim_dec1")
        lib2 = _compile_qsa_sim(qsa_indexer_bf16_dense_topk_pass2_src(1, max_blocks, "sim_dtopk_1"), "sim_dtopk_1")
        lib1.sim_launch(n_stripes, 1, _ptr(scores), _ptr(pooled_u16), _ptr(q_u16), _ptr(dead), _ptr(qpos), _ptr(tbd))
        lib2.sim_launch(1, 1, _ptr(sel_ids), _ptr(sel_blks), _ptr(sel_cnt), _ptr(scores), _ptr(qpos), _ptr(tbd))
        self._check_topk_vs_ref(sel_ids, sel_blks, sel_cnt, pooled_f32, q_f32, dead, qpos, total_blocks)

  def _run_wmma_dense(
    self,
    nq: int,
    max_blocks: int,
    n_stripes: int,
    stripe_blocks: int,
    pooled_u16: np.ndarray,
    q_u16: np.ndarray,
    dead: np.ndarray,
    qpos: np.ndarray,
    total_blocks: int,
  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q_tiles = (nq + 15) // 16
    scores = np.full((nq, max_blocks), -999.0, dtype=np.float32)
    sel_ids = np.full((nq, IDX_TOP_K_CELLS), -99, dtype=np.int32)
    sel_blks = np.full((nq, IDX_TOP_K_BLOCKS), -99, dtype=np.int32)
    sel_cnt = np.full((nq,), -99, dtype=np.int32)
    tbd = np.asarray([total_blocks], dtype=np.int32)

    k1 = f"sim_wdense_{nq}_{max_blocks}_{n_stripes}_{stripe_blocks}"
    k2 = f"sim_dtopk_{nq}_{max_blocks}"
    lib1 = _compile_qsa_sim(qsa_indexer_bf16_wmma_dense_pass1_src(nq, max_blocks, n_stripes, stripe_blocks, k1), k1)
    lib2 = _compile_qsa_sim(qsa_indexer_bf16_dense_topk_pass2_src(nq, max_blocks, k2), k2)
    lib1.sim_launch(q_tiles * n_stripes, 1, _ptr(scores), _ptr(pooled_u16), _ptr(q_u16), _ptr(dead), _ptr(qpos), _ptr(tbd))
    lib2.sim_launch(nq, 1, _ptr(sel_ids), _ptr(sel_blks), _ptr(sel_cnt), _ptr(scores), _ptr(qpos), _ptr(tbd))
    return scores, sel_ids, sel_blks, sel_cnt

  def test_decode_t8_shared_k_wmma_and_unaligned_nq_parity(self):
    rng = np.random.default_rng(202)
    # 1) T=8 speculative decode crossing multiple 4-token blocks & dynamic total_blocks < max_blocks
    max_blocks, n_stripes, stripe_blocks = 2048, 43, 48
    total_blocks = 1400
    pooled_u16, pooled_f32 = _bf16_u16_and_f32(rng, (max_blocks, IDX_KEY_DIM), 0.3)
    q_u16, q_f32 = _bf16_u16_and_f32(rng, (8, IDX_Q_HEADS, IDX_KEY_DIM), 0.5)
    dead = rng.normal(0.0, 0.2, size=(IDX_KEY_DIM,)).astype(np.float32)
    qpos = np.asarray([5100 + t for t in range(8)], dtype=np.int32)
    _, sel_ids, sel_blks, sel_cnt = self._run_wmma_dense(
      8, max_blocks, n_stripes, stripe_blocks, pooled_u16, q_u16, dead, qpos, total_blocks
    )
    self._check_topk_vs_ref(sel_ids, sel_blks, sel_cnt, pooled_f32, q_f32, dead, qpos, total_blocks)

    # 2) T=8 mixed short + long queries (some n_valid <= 512 early-exit alongside > 512) + qpos=-1
    qpos_mix = np.asarray([-1, 0, 100, 2047, 2048, 3000, 5500, 99999], dtype=np.int32)
    _, sel_ids, sel_blks, sel_cnt = self._run_wmma_dense(
      8, max_blocks, n_stripes, stripe_blocks, pooled_u16, q_u16, dead, qpos_mix, total_blocks
    )
    self._check_topk_vs_ref(sel_ids, sel_blks, sel_cnt, pooled_f32, q_f32, dead, qpos_mix, total_blocks)

    # 3) Unaligned nq=2, 7 (must guard unused query slots in 2-head WMMA tile) and nq=16 (full 16x16 A-tile)
    for nq in (2, 7, 16):
      with self.subTest(nq=nq):
        q_sub_u16, q_sub_f32 = _bf16_u16_and_f32(rng, (nq, IDX_Q_HEADS, IDX_KEY_DIM), 0.4)
        qpos_sub = np.asarray([2500 + t for t in range(nq)], dtype=np.int32)
        _, sel_ids, sel_blks, sel_cnt = self._run_wmma_dense(
          nq, max_blocks, n_stripes, stripe_blocks, pooled_u16, q_sub_u16, dead, qpos_sub, total_blocks
        )
        self._check_topk_vs_ref(sel_ids, sel_blks, sel_cnt, pooled_f32, q_sub_f32, dead, qpos_sub, total_blocks)

  def test_topk_pass2_massive_zero_ties_and_boundary_compaction(self):
    # Force >1024 exact zero ties + exact score ties across threshold to exercise bnd_key/bnd_id overflow fallback!
    nq, max_blocks = 8, 2048
    total_blocks = 1800
    rng = np.random.default_rng(303)
    scores = np.zeros((nq, max_blocks), dtype=np.float32)
    qpos = np.asarray([total_blocks * 4 - 1] * nq, dtype=np.int32)
    tbd = np.asarray([total_blocks], dtype=np.int32)
    # q=0: 200 distinct positives + 1600 exact 0.0f ties (>1024 ties on boundary!)
    scores[0, rng.choice(total_blocks, 200, replace=False)] = rng.uniform(1.0, 5.0, size=200).astype(np.float32)
    # q=1: 300 strict positives (>1.0) + 1500 exact 1.0f ties (>1024 ties at cutoff 1.0f!)
    pos_idx = rng.choice(total_blocks, 300, replace=False)
    scores[1, :total_blocks] = 1.0
    scores[1, pos_idx] = 2.5
    # q=2: negative scores + ties at exact bitwise identical floats across boundary
    scores[2, :total_blocks] = np.where((np.arange(total_blocks) % 3) == 0, 3.0, -0.5).astype(np.float32)
    # Thresholds in each saturated bin must still compare the entire key.
    scores[3, :total_blocks] = rng.uniform(1e-12, 1e-10, size=total_blocks)
    scores[4, :total_blocks] = rng.uniform(1e7, 1e9, size=total_blocks)
    # Adjacent floats in the same bin exercise both 9-bit refinement passes.
    scores[5, :total_blocks] = 1.0 + rng.permutation(total_blocks) * 2.0**-23
    for q in range(6, nq):
      mask = rng.random(total_blocks) < 0.3
      scores[q, :total_blocks] = np.where(mask, rng.uniform(0.01, 2.0, size=total_blocks), 0.0).astype(np.float32)

    sel_ids = np.full((nq, IDX_TOP_K_CELLS), -99, dtype=np.int32)
    sel_blks = np.full((nq, IDX_TOP_K_BLOCKS), -99, dtype=np.int32)
    sel_cnt = np.full((nq,), -99, dtype=np.int32)
    k2 = f"sim_dtopk_tie_{nq}_{max_blocks}"
    lib2 = _compile_qsa_sim(qsa_indexer_bf16_dense_topk_pass2_src(nq, max_blocks, k2), k2)
    lib2.sim_launch(nq, 1, _ptr(sel_ids), _ptr(sel_blks), _ptr(sel_cnt), _ptr(scores), _ptr(qpos), _ptr(tbd))

    for q in range(nq):
      # Exact oracle with ascending block_id tie breaking
      sc = scores[q, :total_blocks]
      order = np.lexsort((np.arange(total_blocks, dtype=np.int64), -sc))
      exp_b = np.sort(order[:IDX_TOP_K_BLOCKS]).astype(np.int32)
      np.testing.assert_array_equal(sel_blks[q], exp_b)

  def test_wmma_pass1_and_pass2_striped_prefill_parity(self):
    rng = np.random.default_rng(404)
    nq, n_stripes, stripe_blocks = 32, 4, 1024
    total_blocks = 2345  # spans 3 stripes dynamically; 4th stripe is completely skipped/out-of-range
    q_tiles = (nq + 15) // 16
    pooled_u16, pooled_f32 = _bf16_u16_and_f32(rng, (total_blocks, IDX_KEY_DIM), 0.35)
    q_u16, q_f32 = _bf16_u16_and_f32(rng, (nq, IDX_Q_HEADS, IDX_KEY_DIM), 0.45)
    dead = rng.normal(0.0, 0.25, size=(IDX_KEY_DIM,)).astype(np.float32)
    # Mix causal positions: first 4 < 2048 blocks, middle crossing block boundaries, end near total_blocks
    qpos = np.asarray(
      [100, 1024, 2047, 2048] + [2400 + i * 233 for i in range(nq - 4)],
      dtype=np.int32,
    )
    tbd = np.asarray([total_blocks], dtype=np.int32)

    cand_scores = np.full((nq, n_stripes, IDX_TOP_K_BLOCKS), -1.0e38, dtype=np.float32)
    cand_blocks = np.full((nq, n_stripes, IDX_TOP_K_BLOCKS), -1, dtype=np.int32)
    sel_ids = np.full((nq, IDX_TOP_K_CELLS), -99, dtype=np.int32)
    sel_blks = np.full((nq, IDX_TOP_K_BLOCKS), -99, dtype=np.int32)
    sel_cnt = np.full((nq,), -99, dtype=np.int32)

    k1 = f"sim_wpass1_{nq}_{n_stripes}_{stripe_blocks}"
    k2 = f"sim_wtopk2_{nq}_{n_stripes}"
    lib1 = _compile_qsa_sim(qsa_indexer_bf16_wmma_pass1_src(nq, n_stripes, stripe_blocks, k1), k1)
    lib2 = _compile_qsa_sim(qsa_indexer_bf16_wmma_topk_pass2_src(nq, n_stripes, k2), k2)
    lib1.sim_launch(
      q_tiles * n_stripes, 1,
      _ptr(cand_scores), _ptr(cand_blocks), _ptr(pooled_u16), _ptr(q_u16), _ptr(dead), _ptr(qpos), _ptr(tbd),
    )
    lib2.sim_launch(
      nq, 1,
      _ptr(sel_ids), _ptr(sel_blks), _ptr(sel_cnt), _ptr(cand_scores), _ptr(cand_blocks), _ptr(qpos), _ptr(tbd),
    )
    self._check_topk_vs_ref(
      sel_ids, sel_blks, sel_cnt, pooled_f32, q_f32, dead, qpos, total_blocks, ref_stripe_blocks=stripe_blocks
    )

  def test_prefill_wmma_k8v4_and_t3tcq_parity(self):
    rng = np.random.default_rng(505)
    nq, n_head, n_head_kv, max_pages, max_sel = 6, 12, 1, 16, 256
    n_seqs = 3
    n_pages_per_seq = 4
    n_cells_per_seq = n_pages_per_seq * 64
    total_cells = n_seqs * n_cells_per_seq

    k_raw = rng.normal(0.0, 0.7, size=(total_cells, n_head_kv, HEAD_DIM)).astype(np.float32)
    v_raw = rng.normal(0.0, 0.7, size=(total_cells, n_head_kv, HEAD_DIM)).astype(np.float32)
    q_in = rng.normal(0.0, 0.5, size=(nq, n_head, HEAD_DIM)).astype(np.float32)
    gate_in = rng.normal(0.0, 1.0, size=(nq, n_head, HEAD_DIM)).astype(np.float32)

    # Disjoint per-seq physical page tables to catch seq_ids / page_table indexing errors
    perm_pages = rng.permutation(n_seqs * n_pages_per_seq).astype(np.int32)
    page_table = np.full((n_seqs, max_pages), -1, dtype=np.int32)
    for s in range(n_seqs):
      page_table[s, :n_pages_per_seq] = perm_pages[s * n_pages_per_seq : (s + 1) * n_pages_per_seq]

    seq_ids = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
    sel_counts = np.asarray([0, 17, 32, 33, 65, 100], dtype=np.int32)
    sel_ids = np.full((nq, max_sel), -1, dtype=np.int32)
    for qi in range(nq):
      c = int(sel_counts[qi])
      if c > 0:
        sel_ids[qi, :c] = np.sort(rng.choice(n_cells_per_seq, c, replace=False)).astype(np.int32)

    # Reorder raw K/V by physical page so physical cid -> page_table[s, pg] maps back cleanly
    phys_k = np.zeros_like(k_raw)
    phys_v = np.zeros_like(v_raw)
    for s in range(n_seqs):
      for lpg in range(n_pages_per_seq):
        ppg = int(page_table[s, lpg])
        src_slice = slice(s * n_cells_per_seq + lpg * 64, s * n_cells_per_seq + (lpg + 1) * 64)
        dst_slice = slice(ppg * 64, (ppg + 1) * 64)
        phys_k[dst_slice] = k_raw[src_slice]
        phys_v[dst_slice] = v_raw[src_slice]

    # 1) k8v4
    pool_k8, k_dec_k8, v_dec_k8 = _pack_k8v4_pool(phys_k, phys_v, n_seqs * n_pages_per_seq, n_head_kv)
    out_k8 = np.full((nq, n_head, HEAD_DIM), -999.0, dtype=np.float32)
    kname_k8 = f"sim_pf_k8_{nq}"
    lib_k8 = _compile_qsa_sim(
      qsa_paged_prefill_wmma_k8v4_src(nq, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, max_sel=max_sel, kernel_name=kname_k8),
      kname_k8,
    )
    lib_k8.sim_launch(
      nq * n_head_kv, 1,
      _ptr(out_k8), _ptr(q_in), _ptr(gate_in), _ptr(pool_k8), _ptr(page_table), _ptr(seq_ids), _ptr(sel_ids), _ptr(sel_counts),
    )
    for qi in range(nq):
      s = int(seq_ids[qi])
      c = int(sel_counts[qi])
      ids_phys = np.asarray([int(page_table[s, cid >> 6]) * 64 + (cid & 63) for cid in sel_ids[qi, :c]], dtype=np.int32)
      exp = ref.qsa_sparse_attn(q_in[qi], k_dec_k8, v_dec_k8, ids_phys, n_head=n_head, n_head_kv=n_head_kv, gate=gate_in[qi], codec="fp32")
      cos = _cosine(out_k8[qi], exp)
      self.assertGreater(cos, 0.9999, f"k8v4 qi={qi} (n_sel={c}) cos={cos:.6f}")

    # 2) t3tcq
    pool_t3, k_dec_t3, v_dec_t3 = _pack_t3tcq_pool(phys_k, phys_v, n_seqs * n_pages_per_seq, n_head_kv)
    cbk = np.asarray(TCQ3_CB_K, dtype=np.float32).reshape(-1)
    cbv = np.asarray(TCQ3_CB_V, dtype=np.float32).reshape(-1)
    out_t3 = np.full((nq, n_head, HEAD_DIM), -999.0, dtype=np.float32)
    kname_t3 = f"sim_pf_t3_{nq}"
    lib_t3 = _compile_qsa_sim(
      qsa_paged_prefill_wmma_t3tcq_src(nq, n_head=n_head, n_head_kv=n_head_kv, max_pages=max_pages, max_sel=max_sel, kernel_name=kname_t3),
      kname_t3,
    )
    lib_t3.sim_launch(
      nq * n_head_kv, 1,
      _ptr(out_t3), _ptr(q_in), _ptr(gate_in), _ptr(pool_t3), _ptr(page_table), _ptr(seq_ids), _ptr(sel_ids), _ptr(sel_counts),
      _ptr(cbk), _ptr(cbv),
    )
    for qi in range(nq):
      s = int(seq_ids[qi])
      c = int(sel_counts[qi])
      ids_phys = np.asarray([int(page_table[s, cid >> 6]) * 64 + (cid & 63) for cid in sel_ids[qi, :c]], dtype=np.int32)
      exp = ref.qsa_sparse_attn(q_in[qi], k_dec_t3, v_dec_t3, ids_phys, n_head=n_head, n_head_kv=n_head_kv, gate=gate_in[qi], codec="fp32")
      cos = _cosine(out_t3[qi], exp)
      self.assertGreater(cos, 0.9999, f"t3tcq qi={qi} (n_sel={c}) cos={cos:.6f}")

    # 3) Multi-KV-head GQA (n_head=24, n_head_kv=2) check for both codecs
    nq_g, nh_g, nkv_g = 3, 24, 2
    k_g = rng.normal(0.0, 0.6, size=(64, nkv_g, HEAD_DIM)).astype(np.float32)
    v_g = rng.normal(0.0, 0.6, size=(64, nkv_g, HEAD_DIM)).astype(np.float32)
    q_g = rng.normal(0.0, 0.5, size=(nq_g, nh_g, HEAD_DIM)).astype(np.float32)
    g_g = rng.normal(0.0, 1.0, size=(nq_g, nh_g, HEAD_DIM)).astype(np.float32)
    pt_g = np.zeros((1, max_pages), dtype=np.int32)
    sids_g = np.zeros((nq_g,), dtype=np.int32)
    scnt_g = np.asarray([19, 32, 41], dtype=np.int32)
    sel_g = np.full((nq_g, max_sel), -1, dtype=np.int32)
    for qi in range(nq_g):
      sel_g[qi, : int(scnt_g[qi])] = np.arange(int(scnt_g[qi]), dtype=np.int32)

    for codec_name, pack_fn, src_fn, extra in [
      ("k8v4", _pack_k8v4_pool, qsa_paged_prefill_wmma_k8v4_src, ()),
      ("t3tcq", _pack_t3tcq_pool, qsa_paged_prefill_wmma_t3tcq_src, (_ptr(cbk), _ptr(cbv))),
    ]:
      pool_g, kd_g, vd_g = pack_fn(k_g, v_g, 1, nkv_g)
      out_g = np.full((nq_g, nh_g, HEAD_DIM), -999.0, dtype=np.float32)
      kn = f"sim_pf_{codec_name}_h24_kv2"
      lib_g = _compile_qsa_sim(
        src_fn(nq_g, n_head=nh_g, n_head_kv=nkv_g, max_pages=max_pages, max_sel=max_sel, kernel_name=kn), kn
      )
      lib_g.sim_launch(
        nq_g * nkv_g, 1,
        _ptr(out_g), _ptr(q_g), _ptr(g_g), _ptr(pool_g), _ptr(pt_g), _ptr(sids_g), _ptr(sel_g), _ptr(scnt_g), *extra,
      )
      for qi in range(nq_g):
        ids_g = sel_g[qi, : int(scnt_g[qi])]
        exp_g = ref.qsa_sparse_attn(q_g[qi], kd_g, vd_g, ids_g, n_head=nh_g, n_head_kv=nkv_g, gate=g_g[qi], codec="fp32")
        cos_g = _cosine(out_g[qi], exp_g)
        self.assertGreater(cos_g, 0.9999, f"{codec_name} h24/kv2 qi={qi} cos={cos_g:.6f}")


if __name__ == "__main__":
  unittest.main()

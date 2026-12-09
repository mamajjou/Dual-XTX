"""RDNA3 (gfx1100) custom kernel suite for Qwen3.8-Flash-Next on dual RX 7900 XTX."""
from __future__ import annotations

from flash_next.kernels.compiler import (
  DEFAULT_ARCH,
  IR_CACHE_DIR,
  MAX_LDS_BYTES,
  RDNA3_PRELUDE,
  SUPPORTED_AMD_RELOCS,
  KernelInspection,
  compile_and_inspect_gfx1100,
  get_device_arch,
  hip_to_llvm_ir,
  make_gtt_alias_uop,
  make_gtt_va_table,
  make_program_fxn,
  resolve_clang,
  strip_hip_ir_globals,
)
from flash_next.kernels.gtt_hc import (
  GTT_Q8_BLOCK_BYTES,
  GTT_WATCHDOG_TICKS,
  HC,
  HC_BLOCKS,
  HC_DIM,
  HC_LR,
  build_gtt_va_table,
  get_gtt_hc_verification_kernels,
  gtt_allreduce_bf16,
  gtt_allreduce_q8_pack,
  gtt_allreduce_q8_unpack_add,
  hc_decode_scratch_floats,
  hc_fused_decode,
  hc_read_prefill,
  hc_write_prefill,
  output_hc_collapse,
)
from flash_next.kernels.q8_linear import (
  Q8_0_BLOCK_BYTES,
  Q8_0_BLOCK_ELEMS,
  Q8_1_BLOCK_BYTES,
  Q8_1_BLOCK_ELEMS,
  get_q8_linear_verification_kernels,
  lm_head_q8_argmax,
  lm_head_q8_indexed,
  lm_head_q8_topk,
  q8_gemv_t,
  q8_linear,
  q8_wmma_prefill,
  quantize_bf16_to_q8_1,
  quantize_f32_to_q8_1,
)
from flash_next.kernels.tq2_moe import (
  DOWN_OFF,
  EXPERT_BLOB_BYTES,
  GU_ROW_BYTES,
  D_ROW_BYTES,
  HAD_BLOCK,
  N_EMBD,
  N_EXPERT,
  N_EXPERT_LOCAL,
  N_FF,
  TOP_K,
  TQ2_BLOCK_BYTES,
  TQ2_BLOCK_ELEMS,
  TQ_LUT_I8,
  TQ_LUT_I8_SCALE,
  UP_OFF,
  get_tq2_moe_verification_kernels,
  hadamard128_q8_1,
  router_topk_group,
  shexp_decode,
  tq2_moe_decode,
  tq2_moe_prefill,
)

# Guarded imports of sibling kernel modules (GDN / QSA / PLE) so Core+MoE tests run independently
try:
  from flash_next.kernels import gdn_kernels  # type: ignore
except Exception:
  gdn_kernels = None  # type: ignore

try:
  from flash_next.kernels import qsa_kernels  # type: ignore
except Exception:
  qsa_kernels = None  # type: ignore

try:
  from flash_next.kernels import ple_kernels  # type: ignore
except Exception:
  ple_kernels = None  # type: ignore


__all__ = [
  # compiler
  "DEFAULT_ARCH",
  "IR_CACHE_DIR",
  "MAX_LDS_BYTES",
  "RDNA3_PRELUDE",
  "SUPPORTED_AMD_RELOCS",
  "KernelInspection",
  "compile_and_inspect_gfx1100",
  "get_device_arch",
  "hip_to_llvm_ir",
  "make_gtt_alias_uop",
  "make_gtt_va_table",
  "make_program_fxn",
  "resolve_clang",
  "strip_hip_ir_globals",
  # gtt_hc
  "GTT_Q8_BLOCK_BYTES",
  "GTT_WATCHDOG_TICKS",
  "HC",
  "HC_BLOCKS",
  "HC_DIM",
  "HC_LR",
  "build_gtt_va_table",
  "get_gtt_hc_verification_kernels",
  "gtt_allreduce_bf16",
  "gtt_allreduce_q8_pack",
  "gtt_allreduce_q8_unpack_add",
  "hc_decode_scratch_floats",
  "hc_fused_decode",
  "hc_read_prefill",
  "hc_write_prefill",
  "output_hc_collapse",
  # q8_linear
  "Q8_0_BLOCK_BYTES",
  "Q8_0_BLOCK_ELEMS",
  "Q8_1_BLOCK_BYTES",
  "Q8_1_BLOCK_ELEMS",
  "get_q8_linear_verification_kernels",
  "lm_head_q8_argmax",
  "lm_head_q8_indexed",
  "lm_head_q8_topk",
  "q8_gemv_t",
  "q8_linear",
  "q8_wmma_prefill",
  "quantize_bf16_to_q8_1",
  "quantize_f32_to_q8_1",
  # tq2_moe
  "DOWN_OFF",
  "D_ROW_BYTES",
  "EXPERT_BLOB_BYTES",
  "GU_ROW_BYTES",
  "HAD_BLOCK",
  "N_EMBD",
  "N_EXPERT",
  "N_EXPERT_LOCAL",
  "N_FF",
  "TOP_K",
  "TQ2_BLOCK_BYTES",
  "TQ2_BLOCK_ELEMS",
  "TQ_LUT_I8",
  "TQ_LUT_I8_SCALE",
  "UP_OFF",
  "get_tq2_moe_verification_kernels",
  "hadamard128_q8_1",
  "router_topk_group",
  "shexp_decode",
  "tq2_moe_decode",
  "tq2_moe_prefill",
  # optional sibling modules
  "gdn_kernels",
  "qsa_kernels",
  "ple_kernels",
]

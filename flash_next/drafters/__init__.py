"""Pluggable Speculative Decoding & Drafter Framework for flash-next-tinygrad.

Factory `build_drafter(cfg: DrafterConfig, ...)` constructs any configured backend:
  - `"dflash2"`:        Sharded TP=2 DFlash2 block-diffusion drafter (~0.30 GiB/card)
  - `"mtp"`:            Sharded TP=2/EP=2 Multi-Token Prediction drafter
  - `"suffix"`:         Zero-VRAM O(1) amortized prompt-lookup / suffix-table drafter
  - `"hybrid_dflash2"`: Dynamic Suffix + Sharded DFlash2 hybrid drafter (recommended default)
  - `"hybrid_mtp"`:     Dynamic Suffix + Sharded MTP hybrid drafter
  - `"none"`:           Disabled no-op drafter
"""
from __future__ import annotations

from typing import Any, Optional

from flash_next.config import DrafterConfig, ModelConfig
from flash_next.drafters.base import (
    AdaptiveSpecController,
    BaseDrafter,
    NoOpDrafter,
    apply_sampling_penalties,
    compute_target_probs,
    sample_from_probs,
    verify_speculative_step,
)
from flash_next.drafters.dflash2 import (
    DF2PConfig,
    DF2PPackHeader,
    DF2PTensorInfo,
    DFlash2Drafter,
    DFlash2Engine,
    DFlash2LayerWeights,
    DFlash2ModelWeights,
    DFlash2ShardedWeights,
    compile_all_dflash2_kernels,
    dequant_q4_0,
    dequant_q8_0,
    load_draft_vocab,
    parse_dflash2_pack,
    quant_q4_0,
    quant_q8_0,
    write_dflash2_pack,
)
from flash_next.drafters.mtp import (
    HCWeights,
    MTPDrafter,
    MTPEngine,
    MTPGeometry,
    MTPManifest,
    MTPModelWeights,
    MTPShardedWeights,
    MTPTensorInfo,
    compile_all_mtp_kernels,
    dequant_s2_q2_0_expert,
    pack_s2_q2_0_expert,
    parse_mtp_dir,
)
from flash_next.drafters.suffix import HybridDrafter, SuffixDrafter, SuffixMatch
from flash_next.drafters.gpu_drafters import GPUShardedDFlash2Drafter, GPUShardedMTPDrafter


def build_drafter(
    cfg: DrafterConfig,
    *,
    model_cfg: Optional[ModelConfig] = None,
    dflash2_weights: Optional[DFlash2ModelWeights] = None,
    mtp_weights: Optional[MTPModelWeights] = None,
    **kwargs: Any,
) -> BaseDrafter:
    """Factory building any configured drafter backend from `DrafterConfig`."""
    kind = cfg.kind
    if kind == "none":
        return NoOpDrafter()
    if kind == "suffix":
        return SuffixDrafter(cfg, **kwargs)
    if kind == "dflash2":
        return DFlash2Drafter(cfg, weights=dflash2_weights, **kwargs)
    if kind == "mtp":
        return MTPDrafter(cfg, model_cfg=model_cfg, weights=mtp_weights, **kwargs)
    if kind == "hybrid_dflash2":
        neural_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("pack_path", "vocab_path", "sharded", "tp_size", "selector_placement", "ring_dtype", "share_target_lm_head")
        }
        hybrid_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("switch_margin", "suffix_override_match", "min_suffix_pure_len", "enable_fusion", "controller")
        }
        neural = DFlash2Drafter(cfg, weights=dflash2_weights, **neural_kwargs)
        suffix = SuffixDrafter(cfg)
        return HybridDrafter(neural, suffix, cfg=cfg, name="hybrid_dflash2", **hybrid_kwargs)
    if kind == "hybrid_mtp":
        neural_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("mtp_dir", "sharded", "tp_size", "share_target_lm_head", "hnorm_per_stream")
        }
        hybrid_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("switch_margin", "suffix_override_match", "min_suffix_pure_len", "enable_fusion", "controller")
        }
        neural = MTPDrafter(cfg, model_cfg=model_cfg, weights=mtp_weights, **neural_kwargs)
        suffix = SuffixDrafter(cfg)
        return HybridDrafter(neural, suffix, cfg=cfg, name="hybrid_mtp", **hybrid_kwargs)
    raise ValueError(
        f"Unknown DrafterConfig.kind={kind!r}; expected one of "
        f"'dflash2', 'mtp', 'suffix', 'hybrid_dflash2', 'hybrid_mtp', 'none'"
    )


__all__ = [
    "build_drafter",
    # base & verification
    "BaseDrafter",
    "NoOpDrafter",
    "AdaptiveSpecController",
    "apply_sampling_penalties",
    "compute_target_probs",
    "sample_from_probs",
    "verify_speculative_step",
    # dflash2
    "DF2PConfig",
    "DF2PTensorInfo",
    "DF2PPackHeader",
    "DFlash2ShardedWeights",
    "DFlash2LayerWeights",
    "DFlash2ModelWeights",
    "DFlash2Engine",
    "DFlash2Drafter",
    "parse_dflash2_pack",
    "write_dflash2_pack",
    "load_draft_vocab",
    "quant_q4_0",
    "dequant_q4_0",
    "quant_q8_0",
    "dequant_q8_0",
    "compile_all_dflash2_kernels",
    # mtp
    "MTPTensorInfo",
    "MTPManifest",
    "MTPShardedWeights",
    "HCWeights",
    "MTPGeometry",
    "MTPModelWeights",
    "MTPEngine",
    "MTPDrafter",
    "parse_mtp_dir",
    "pack_s2_q2_0_expert",
    "dequant_s2_q2_0_expert",
    "compile_all_mtp_kernels",
    # suffix & hybrid
    "SuffixMatch",
    "SuffixDrafter",
    "HybridDrafter",
    "GPUShardedDFlash2Drafter",
    "GPUShardedMTPDrafter",
]

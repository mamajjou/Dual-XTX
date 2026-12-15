"""Single-source-of-truth geometry, hardware, sharding, KV pool, and drafter configs."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Tuple


DEFAULT_HIPPO_PATHS = {
    "native_gguf": "/srv/storage/Strata-Gyro/gyro-m-v2/Qwen3.8-Flash-Next-Gyro-M-abliterated-TQ2_0-noPLE.gguf",
    "pack_dir": "/srv/storage/Strata-Gyro/packs/gyro-m-v2",
    "experts_bin": "/srv/storage/Strata-Gyro/packs/gyro-m-v2/experts.bin",
    "native_experts_txt": "/srv/storage/Strata-Gyro/packs/gyro-m-v2/native_experts.txt",
    "hadamard_txt": "/srv/storage/Strata-Gyro/packs/gyro-m-v2/hadamard.txt",
    "tokenizer_dir": "/srv/storage/Strata-Gyro/packs/gyro-m-v2/tokenizer",
    "ple_gguf": "/home/mamajjou/strata-dl/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF/swift-IQ3_S/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
    "dflash2_pack": "/home/mamajjou/Strata-data/bench-mtp-20261208/dflash2/qwen3.8-flash-next-dflash2.q4_0.pack",
    "dflash2_vocab": "/home/mamajjou/Strata-data/bench-mtp-20261208/dflash2/draft_vocab.bin",
    "mtp_dir": "/home/mamajjou/Strata-data/mtp/rt",
    "mmproj_gguf": "/home/mamajjou/strata-dl/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF/swift-IQ3_S/mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf",
    "strata_root": "/home/mamajjou/Strata-v0.2.23-kopt",
}


@dataclass(frozen=True)
class ModelConfig:
    """Exact Qwen3.8-Flash-Next (qwen4exp) geometry verified against Strata core/geometry.hpp."""
    n_embd: int = 2560
    n_layers: int = 48
    qsa_interval: int = 4          # QSA on layers 3, 7, ..., 47 (12 layers); GDN on remaining 36
    n_vocab: int = 248320
    rms_eps: float = 1e-6

    # GDN (36 layers) — NOTE: modulo head pairing k_head = v_head % ssm_k_heads!
    ssm_state_size: int = 128
    ssm_k_heads: int = 16
    ssm_v_heads: int = 48
    ssm_d_conv: int = 4
    ssm_conv_channels: int = 10240  # 2 * 16 * 128 + 48 * 128
    ssm_value_dim: int = 6144       # 48 * 128

    # QSA (12 layers) — attn_q projects fused [Q, gate] = 2 * 24 * 256 = 12288
    n_head: int = 24
    n_head_kv: int = 2
    head_dim: int = 256
    n_rot: int = 64
    rope_theta: float = 1e7
    train_context: int = 262144
    rope_yarn_factor: float = 4.0
    rope_yarn_mscale: float = 1.138629
    idx_q_heads: int = 4
    idx_key_dim: int = 128
    idx_block: int = 4
    idx_top_k: int = 2048           # 512 blocks of 4 cells

    # Hyper-Connections (4 residual streams on every layer)
    hc: int = 4
    hc_lr: int = 320

    # MoE (every layer) + Hadamard-128 folded TQ2_T
    n_expert: int = 512
    n_expert_used: int = 10
    n_ff: int = 640
    n_ff_shexp: int = 640
    had_block: int = 128
    tq2_block_elems: int = 128
    tq2_block_bytes: int = 34
    expert_blob_bytes: int = 1305600  # 3 * (2560 * 640 / 128) * 34

    # PLE (Layer 1 only)
    ple_layer: int = 1
    ple_ngram_size: int = 3
    ple_heads_per_ngram: int = 8
    ple_n_heads: int = 16
    ple_head_dim: int = 160
    ple_conv_kernel: int = 4
    ple_conv_dilation: int = 3
    ple_hist_rows: int = 9           # (4 - 1) * 3
    ple_eos_token_id: int = 248044
    ple_table_rows: int = 320001536
    ple_row_bytes_iq4nl: int = 90    # 5 blocks * 18 B

    @property
    def hc_dim(self) -> int:
        return self.hc * self.n_embd

    @property
    def n_qsa_layers(self) -> int:
        return self.n_layers // self.qsa_interval

    @property
    def n_gdn_layers(self) -> int:
        return self.n_layers - self.n_qsa_layers

    def is_qsa(self, layer: int) -> bool:
        return (layer % self.qsa_interval) == (self.qsa_interval - 1)

    def qsa_ordinal(self, layer: int) -> int:
        assert self.is_qsa(layer)
        return layer // self.qsa_interval

    def gdn_ordinal(self, layer: int) -> int:
        assert not self.is_qsa(layer)
        return layer - (layer // self.qsa_interval)


@dataclass(frozen=True)
class ShardingSpec:
    """Exact 2-GPU TP+EP sharding layout (zero cross-GPU comms inside GDN/QSA/MoE)."""
    tp_size: int = 2
    rank: int = 0
    # GDN modulo-paired heads: rank 0 gets K[0..7] and V where (h % 16) < 8; rank 1 gets K[8..15] and V where (h % 16) >= 8
    gdn_k_heads: Tuple[int, ...] = ()
    gdn_v_heads: Tuple[int, ...] = ()
    # QSA heads: rank 0 gets Q[0..11], KV[0]; rank 1 gets Q[12..23], KV[1]
    qsa_q_heads: Tuple[int, ...] = ()
    qsa_kv_heads: Tuple[int, ...] = ()
    # EP routed experts: rank 0 gets [0, 256), rank 1 gets [256, 512)
    expert_lo: int = 0
    expert_hi: int = 256
    # Shared expert FFN slice: [0, 320) vs [320, 640)
    shexp_lo: int = 0
    shexp_hi: int = 320
    # HC low-rank slice: [0, 160) vs [160, 320)
    hc_lr_lo: int = 0
    hc_lr_hi: int = 160
    # LM Head vocab slice: [0, 124160) vs [124160, 248320)
    vocab_lo: int = 0
    vocab_hi: int = 124160

    @staticmethod
    def for_rank(cfg: ModelConfig, rank: int, tp_size: int = 2) -> "ShardingSpec":
        assert tp_size in (1, 2) and 0 <= rank < tp_size
        if tp_size == 1:
            return ShardingSpec(
                tp_size=1, rank=0,
                gdn_k_heads=tuple(range(cfg.ssm_k_heads)),
                gdn_v_heads=tuple(range(cfg.ssm_v_heads)),
                qsa_q_heads=tuple(range(cfg.n_head)),
                qsa_kv_heads=tuple(range(cfg.n_head_kv)),
                expert_lo=0, expert_hi=cfg.n_expert,
                shexp_lo=0, shexp_hi=cfg.n_ff_shexp,
                hc_lr_lo=0, hc_lr_hi=cfg.hc_lr,
                vocab_lo=0, vocab_hi=cfg.n_vocab,
            )
        half_k = cfg.ssm_k_heads // 2
        k_heads = tuple(range(rank * half_k, (rank + 1) * half_k))
        k_set = set(k_heads)
        v_heads = tuple(h for h in range(cfg.ssm_v_heads) if (h % cfg.ssm_k_heads) in k_set)
        half_q = cfg.n_head // 2
        half_kv = cfg.n_head_kv // 2
        half_e = cfg.n_expert // 2
        half_sh = cfg.n_ff_shexp // 2
        half_hc = cfg.hc_lr // 2
        half_v = cfg.n_vocab // 2
        return ShardingSpec(
            tp_size=2, rank=rank,
            gdn_k_heads=k_heads,
            gdn_v_heads=v_heads,
            qsa_q_heads=tuple(range(rank * half_q, (rank + 1) * half_q)),
            qsa_kv_heads=tuple(range(rank * half_kv, (rank + 1) * half_kv)),
            expert_lo=rank * half_e, expert_hi=(rank + 1) * half_e,
            shexp_lo=rank * half_sh, shexp_hi=(rank + 1) * half_sh,
            hc_lr_lo=rank * half_hc, hc_lr_hi=(rank + 1) * half_hc,
            vocab_lo=rank * half_v, vocab_hi=(rank + 1) * half_v,
        )


@dataclass
class HardwareConfig:
    arch: str = "gfx1100"
    devices: Tuple[str, ...] = ("AMD:0", "AMD:1")   # AMD:0 = Card 1 (x16), AMD:1 = Card 0 (X570 x4)
    clang_path: str = "/opt/rocm/llvm/bin/clang"
    no_atomics_64bit_peer: bool = True              # KFD flags=13 on X570 x4 link
    use_bf16_residual: bool = True                  # Halves HC prefill traffic
    use_q8_prefill_allreduce: bool = True           # Halves PCIe x4 prefill AllReduce volume
    prefill_microbatches: int = 2                   # 2x2048 compute/SDMA overlap for 4096-tok chunk


@dataclass
class KVPoolConfig:
    codec: Literal["k8v4", "t3tcq"] = "k8v4"
    page_tokens: int = 64
    max_context: int = 1048576
    vram_kv_gib_per_card: float = 2.90              # ~635K tok (k8v4) / ~1.16M tok (t3tcq) hot in VRAM
    ram_kv_gib: float = 37.0                        # ~4.05M tok (k8v4) / ~7.39M tok (t3tcq) in pinned RAM
    indexer_dtype: Literal["bf16", "fp32"] = "bf16"
    gdn_state_dtype: Literal["fp32", "fp16"] = "fp32"
    max_active_seqs: int = 4
    checkpoint_stride_tokens: int = 4096
    min_checkpoint_tokens: int = 0
    checkpoint_ram_gib: float = 16.0                 # ~38 FP32 or ~76 FP16 GDN+PLE checkpoints


@dataclass
class DrafterConfig:
    kind: Literal["dflash2", "mtp", "suffix", "hybrid_dflash2", "hybrid_mtp", "none"] = "hybrid_dflash2"
    sharded: bool = True
    max_draft_tokens: int = 7                       # DFlash2 produces 7 in 1 pass; MTP 1..7
    spec_min_p: float = 0.65
    mtp_window: int = 8192
    dflash2_pack_path: str = DEFAULT_HIPPO_PATHS["dflash2_pack"]
    dflash2_vocab_path: str = DEFAULT_HIPPO_PATHS["dflash2_vocab"]
    mtp_dir: str = DEFAULT_HIPPO_PATHS["mtp_dir"]
    suffix_min_match: int = 3
    suffix_max_draft: int = 8


@dataclass
class EngineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    hw: HardwareConfig = field(default_factory=HardwareConfig)
    kv: KVPoolConfig = field(default_factory=KVPoolConfig)
    drafter: DrafterConfig = field(default_factory=DrafterConfig)
    native_gguf: str = DEFAULT_HIPPO_PATHS["native_gguf"]
    experts_bin: str = DEFAULT_HIPPO_PATHS["experts_bin"]
    native_experts_txt: str = DEFAULT_HIPPO_PATHS["native_experts_txt"]
    hadamard_txt: str = DEFAULT_HIPPO_PATHS["hadamard_txt"]
    ple_gguf: str = DEFAULT_HIPPO_PATHS["ple_gguf"]
    tokenizer_dir: str = DEFAULT_HIPPO_PATHS["tokenizer_dir"]
    mmproj_gguf: str = DEFAULT_HIPPO_PATHS["mmproj_gguf"]
    vision_enabled: bool = True
    vision_elastic_idle_s: float = 120.0
    prefill_chunk: int = 4096
    decode_buckets: Tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 32)
    prefill_buckets: Tuple[int, ...] = (64, 256, 1024, 2048, 4096)
    host: str = "127.0.0.1"
    port: int = 7101
    moe_top_k: int = 10
    moe_topk_norm_calibration: str = "none"  # "none" | "token_alpha" (arXiv:2612.13386 Eq. 4)

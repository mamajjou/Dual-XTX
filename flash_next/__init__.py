"""Pure TinyGrad 2-GPU TP+EP inference engine for Qwen3.8-Flash-Next on RDNA3 (gfx1100)."""
from flash_next.config import (
    ModelConfig,
    HardwareConfig,
    KVPoolConfig,
    DrafterConfig,
    EngineConfig,
    ShardingSpec,
    DEFAULT_HIPPO_PATHS,
)

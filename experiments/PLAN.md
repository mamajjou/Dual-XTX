# Dual-XTX Hill-Climb Experiment Log

## Target & Constraints
- **Use case:** Coding work in DeepSeek Harness (`dsh`) on `hippo` (`http://hippo:8000/v1`, `qwen3.8-flash-next`).
- **Hardware:** Dual RX 7900 XTX (`23.98 GiB/card`), 78 GiB DDR4.
- **Hard constraints:** Peak VRAM < 23.2 GiB/card (zero OOM), 1M (`1,048,576`) context stable, lossless/verified quality.
- **Primary metrics:**
  1. Standardized `dsh` coding task wall-clock time (multi-turn + parallel subagents)
  2. Prefill tok/s (4K / 32K / 64K cold) & cached-turn TTFT
  3. c1 & c2/c4 decode tok/s

## Live Production Telemetry Baseline (`5fc37f0`, `k=14 + token_alpha + gdn=fp16`, `--vram-kv-gib 1.80`)
- Live `/metrics` (62 real user requests):
  - `prompt_tokens_per_second`: **1,489.9 tok/s** (31% of 4,803 tok/s ceiling!)
  - `decode_tokens_per_second`: **82.2 tok/s** (`decode_bucket_hist = {1: 2528, 2: 1044, 4: 332}` → 35.2% B≥2!)
  - `prefix_hit_rate`: **95.93%** (`token_reuse_rate`: **91.51%**)
  - `checkpoint_evictions`: **104** (4.0 GiB cap full with 26 live checkpoints!)
  - `vram_used`: **23.42 / 23.36 GiB** under 2× 85K–97K concurrent agents (tight!)

## Queued Levers (Ordered by Expected Payoff)
1. **L1 — Skip wasted epilogue + 248K LM head on non-final prefill chunks (`prefill_jit.py`)** + fix missing `_ensure_slot_idx_capacity` in `PrefillJitExecutor.prefill_chunk`.
2. **L2 — Raise `checkpoint_ram_gib` (`4.0 → 16.0 GiB`) & lower `checkpoint_stride_tokens` (`16384 → 4096`)** to eliminate 104 live checkpoint evictions and cut `<think>` turn-boundary fallback recompute by 4×.
3. **L3 — Configurable `max_chunk_t=2048` (`--prefill-chunk 2048` + `--vram-kv-gib 1.40`)** to double MoE expert batching density & Q8 WMMA M-dim.
4. **L4 — Detailed per-stage GPU profiler (`experiments/profile_engine.py`)** breaking down every ms of `T=1024/2048` prefill & `T=1/T=8` decode.
5. **L5 — Kernel-level optimization on #1 profiled bottleneck** (e.g., Q4/BF16 GTT prefill AllReduce, MoE prefill WMMA/dequant, QSA indexer, or lean FP16 `B=2` `BatchedDecodeExecutor` for the 35% B≥2 steps!).
6. **L6 — Standardized `dsh` coding task wall-time benchmark (before vs after) & full qualification gates.**

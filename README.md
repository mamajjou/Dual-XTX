# flash-next-tinygrad

**Pure TinyGrad dual-GPU (2× AMD RX 7900 XTX / `gfx1100`) inference engine for Qwen3.8-Flash-Next Gyro-M v2 (`TQ2_0` MoE + `Q8_0` dense + `IQ4_NL` PLE).**

Built from scratch on TinyGrad `HCQ2` + AQL (`AMD_AQL=1`) with **81 custom RDNA3 (`gfx1100`) HIP C++ kernels** (0 register spills, 0 64-bit PCIe atomics, 0 PyTorch/ROCm/llama.cpp runtime dependencies), lock-free coherent GTT mailboxes, zero-schedule layer-reusable `@TinyJit` prefill, fused multi-sequence batched decode, single-graph GPU speculative drafters, a unified 2-tier VRAM + pinned-RAM paged KV cache (`k8v4` & `t3tcq`), Radix GDN/PLE recurrent checkpointing, Elastic Vision, and a drop-in OpenAI + Anthropic HTTP/SSE server.

---

## Verified Live Benchmarks (Dual AMD RX 7900 XTX 24 GiB vs `Strata-v0.2.23-kopt` P5)

All numbers below were measured live on **real 48-layer Qwen3.8-Flash-Next Gyro-M v2** across `AMD:0` (PCIe 4.0 x4, `NO_ATOMICS_64_BIT`) + `AMD:1` (PCIe 4.0 x16) with `DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1`, `watchdog_errors = 0`, `0 MiB` VRAM leak, and **64/64 exact greedy identity** across all speculative drafters (`dflash2 == hybrid_dflash2 == mtp == hybrid_mtp`).

### 1. Solo Decode & Speculative Drafter Sweep (`k8v4`, `max_tokens=128`)

| Mode / Drafter | Math (`347*89`) | Coding (Python) | Short | Drafter VRAM / Card | Notes |
|---|---:|---:|---:|---:|---|
| **`Strata-v0.2.23-kopt` P5 (ref)** | `152.0 tok/s` | `104.0 tok/s` | — | — | `~61 tok/s` raw (no spec) |
| **`none` (raw 48L)** | **`92.7–98.6 tok/s`** | **`92.7–98.6 tok/s`** | `74.8 tok/s` | `0 MiB` | **+52–62% vs Strata raw** (`9.60 ms` pure GPU `T=1`) |
| `suffix` (host trie) | `75.9 tok/s` | `88.7 tok/s` | `69.7 tok/s` | `0 MiB` | Exact `64/64` vs `none` on all 3 prompts |
| **`dflash2`** (GPU TP=2 Q4_0) | **`237.3 tok/s` (+56.1%)** | **`152.4 tok/s` (+46.5%)** | `174.7 tok/s` | `~173 MiB` (`297 MiB` hdr) | Shared target `output.weight` (`0` extra LM VRAM); `dr=1.60 ms` |
| **`hybrid_dflash2`** (default) | **`224.2 tok/s` (+47.5%)** | **`155.3 tok/s` (+49.3%)** | **`181.0 tok/s`** | `~173 MiB` | Suffix fast-path + fused single-graph DFlash2 (`dr=1.51 ms`) |
| **`mtp`** (GPU TP=2/EP=2) | **`195.4 tok/s` (+28.6%)** | `102.2–151.1 tok/s` | `180.8 tok/s` | `~429 MiB` | Shared target `output.weight`; `65–70%` acceptance |
| **`hybrid_mtp`** | `166.2–195+ tok/s` | **`151.1 tok/s` (+45.3%)** | `175.4 tok/s` | `~429 MiB` | Suffix + fused GPU MTP (`dr=2.59 ms`) |

### 2. Compressed `t3tcq` 3-Bit Ternary Trellis KV Codec (`1.821×` KV Compression, `45.1%` VRAM Saved)

| Workload (`t3tcq`, `1.5 GiB` KV/card) | Throughput | Notes |
|---|---:|---|
| Solo `none` (`math` / `code`) | `67.4 / 70.6 tok/s` | Exact `347*89 = 30883`; `599K` hot KV tok in `1.5 GiB/card` |
| Solo `hybrid_dflash2` (`math` / `code`) | `102.0 / 75.4 tok/s` | `64/64` parity `hybrid_dflash2 == hybrid_mtp` |
| Solo `hybrid_mtp` (`math` / `code`) | `114.8 / 81.8 tok/s` | `53.1%` / `47.5%` acceptance |
| **`Batch=4` Decode (`t3tcq`)** | **`251.6 tok/s`** (`62.9`/stream) | **+22.7% vs Strata P5 `205 tok/s`** at nearly half the KV memory |
| **Prefill `6K` / `32K` (`t3tcq`)** | **`2,436.6 / 2,164.6 tok/s`** | `TTFT = 2.47s` (`6K`) |

### 3. Prefill & Multi-Sequence Batched Decode (`k8v4`)

| Workload | `flash-next-tinygrad` | `Strata-v0.2.23-kopt` P5 | Delta / Notes |
|---|---:|---:|---|
| **Prefill `6K` (`k8v4`, `chunk=2048`)** | **`2,486.1 tok/s`** (`chunk 0: 2,754 tok/s`) | `2,611 tok/s` | `TTFT = 2.47s`, `21.33–21.60 GiB/card`, `cos=1.000000`, `64/64` exact |
| **Prefill `32K` (`k8v4`, `chunk=2048`)** | **`2,238.7 tok/s`** | — | `TTFT = 14.6s`, `0` watchdog errors |
| **`Batch=2` Decode (`k8v4`)** | **`176.1 tok/s`** (`88.1`/stream) | — | True stacked multi-seq `BatchedDecodeExecutor` |
| **`Batch=4` Decode (`k8v4`)** | **`274.9 tok/s`** (`68.7`/stream, `14.55 ms/st`) | `205.0 tok/s` | **+34.1% vs Strata P5** (`14.36 ms/st` = `278.5 tok/s` wired median) |

### 4. Memory Budget & Unified 2-Tier Paged KV Capacity (`64`-Token Pages)

| Resource | `k8v4` (`4,896 B/tok/card`) | `t3tcq` (`2,688 B/tok/card`, `1.821×`) |
|---|---:|---:|
| 48L Model Weights (incl. replicated `HC_LR=320`) | `17.96 GiB / card` | `17.96 GiB / card` |
| Tier-1 Hot VRAM KV (`2.0 GiB / card`, recommended) | `438,592 tok` (`6,853` pages) | `798,912 tok` (`12,483` pages) |
| Tier-1 Hot VRAM KV (`2.9 GiB / card`, max solo) | `635,904 tok` (`9,936` pages) | `1,158,464 tok` (`18,101` pages) |
| Tier-2 Pinned Host RAM KV (`37.0 GiB` shared) | `4,057,216 tok` (`63,394` pages) | `7,389,952 tok` (`115,468` pages) |
| **Total 2-Tier KV Pool Capacity (`2.0 GiB` VRAM + `37 GiB` RAM)** | **`4,495,808 tok`** | **`8,188,864 tok`** |
| Coherent GTT Mailbox Cluster (`T<=4096`) | `91.08 MiB` host | `91.08 MiB` host |
| Radix GDN+PLE Recurrent Checkpoint | `112.6 MiB` (FP32) / `56.3 MiB` (FP16) | `112.6 MiB` (FP32) / `56.3 MiB` (FP16) |

---

## Long-context tuning on hippo

The P5 comparison uses the original deterministic code prompt, served through the chat API with 32 greedy output tokens. Use a fresh cache, wait for the background B=4 temperature=0.0 warmup to finish, and check that the server reports 156,919 prompt tokens and zero reuse. The synthetic token IDs in `cli bench --mode prefill157k` exercise a different workload.

```bash
python3 experiments/bench_p5.py --port 7101
```

With the server unloaded, run these from the repository root on hippo. The first test compares the striped and tiled indexers, including the sorted block IDs, expanded cell IDs and counts. The second reports steady decode steps after eight untimed steps and writes the generated token IDs. The last collects hardware timestamps at four positions in a real causal sequence. Profiling adds synchronization overhead.

```bash
export PYTHONPATH="$PWD:$HOME/turboqwen/tinygrad"
export DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 FLASH_NEXT_PREFILL_MAX_CHUNK_T=2048
py="$HOME/turboqwen/tinygrad/.venv/bin/python"
~/with_gpu_lock.sh "$py" experiments/bench_qsa_tiles.py
~/with_gpu_lock.sh "$py" experiments/bench_decode_replay.py
~/with_gpu_lock.sh "$py" experiments/profile_kernels.py
```

Long prefill reuses a bounded score buffer across query tiles. Each query keeps its full causal key range. A coarse histogram narrows selection before exact refinement and ascending block-ID tie breaking. Set `FLASH_NEXT_TILED_QSA=0` before launch to revert to striped selection for comparison. Both paths use the same refined radix selector. The GDN state precision, expert count and KV format are independent of this switch.

### 2026-12-15 measurements

The running server at `02b1611` and an isolated restart of the optimized engine used the same checkpoint, 14 routed experts with token-alpha calibration, FP16 GDN, k8v4, hybrid DFlash2, 1.25 GiB of VRAM KV per card and 2,048-token execution chunks. Both read 156,919 uncached tokens. The P5 reference comes from `~/Strata-data/bench-p5/a2_p5_decode_switches.strata.log`. See [timings and token hashes](experiments/hippo_p5_results.json).

| Measurement | Original | Optimized | Strata P5 |
|---|---:|---:|---:|
| Server-reported prompt throughput (tok/s) | 2,119.1 | 2,818.9 | 5,508.3 |
| Server-reported prompt time (s) | 74.05 | 55.67 | 28.49 |
| HTTP wall time including 32 output tokens (s) | 93.70 | 67.87 | — |
| Speculative generation on this prompt (tok/s) | 89.4 | 64.3 | 106.1 |

The short generated text matched. The speculative run accepted 14 of 72 proposals versus 15 of 40 previously. The original process had a different warmup and request history, so a single 32-token sample cannot isolate a change in draft performance. The scheduler's prompt timer excludes recurrent checkpoint processing between chunks. HTTP wall time includes this work.

In separate steady-step tests with the drafter off, the original measured 89.6 tok/s solo and 254.9 tok/s aggregate at B=4. The optimized engine measured 102.0 and 268.6. A control using the original code with only the stale arena copy-back guard measured 101.9 and 268.7. Treat steady decode as comparable. In the transition test, the original code changed the last 11 tokens of the surviving stream by restoring old state repeatedly. With the guard, every output ID matched the optimized engine across the 96-token solo run and the 336-token mixed run.

A repeat on the restored service measured 2,806.2 prompt tok/s (55.92 s), 67.53 s HTTP wall time and 88.0 speculative tok/s. All three tinygrad runs produced the same 32-token opening. This checks only the beginning of the response.

Run `python3 experiments/bench_p5.py --decode` to alternate one and four concurrent greedy requests twice, with 128 output tokens per request. Before adding greedy idle warmup, the first four-request batch after a reload measured 26.8 aggregate completion tok/s including compilation and the next measured 183.1. With greedy warmup they measured 186.3 and 194.9. This shifts compilation to idle time after readiness. Requests arriving before warmup completes may still encounter compilation.

## Quick Start

> **CRITICAL GPU Environment Flags (`gfx1100`):** Always launch live GPU runs with `DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1`. On dual RX 7900 XTX (`gfx1100`), `AMD_AQL=1` is mandatory to eliminate PM4 WMMA ring hangs.

### 1. Start the OpenAI + Anthropic HTTP/SSE Server

```bash
DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 PYTHONUNBUFFERED=1 \
PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m flash_next.cli serve \
  --host 127.0.0.1 --port 7101 \
  --model-id qwen3.8-flash-next-tinygrad \
  --drafter hybrid_dflash2 \
  --kv-codec k8v4 \
  --vram-kv-gib 2.0 \
  --ram-kv-gib 37.0
```

Endpoints exposed:
- `POST /v1/chat/completions` (OpenAI streaming SSE + non-streaming, `reasoning_content`, tool calling, `stream_options.include_usage`, multimodal `image_url`)
- `POST /v1/messages` (Anthropic Messages API streaming SSE + non-streaming, thinking blocks & tool use)
- `GET /v1/models`, `GET /health`, `GET /metrics`

### 2. CLI Commands (`info`, `verify`, `bench`, `serve`)

```bash
# Inspect exact shard plan, VRAM/RAM budgets, drafter budgets, and KV capacity (CPU-only, 0 GPU touch)
DEV=CPU PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -m flash_next.cli info --vram-kv-gib 2.0

# Print drop-in local-api-router models.toml snippet
DEV=CPU PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -m flash_next.cli serve --print-router-toml

# Verify greedy parity against tests/strata_golden_outputs.json
DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 \
PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m flash_next.cli verify \
  --drafter hybrid_dflash2 --kv-codec k8v4 --vram-kv-gib 2.0

# Run solo / batch4 / prefill6k / prefill157k benchmarks or full drafter A/B sweep
DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 \
PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m flash_next.cli bench \
  --mode all --drafter hybrid_dflash2 --kv-codec k8v4 --vram-kv-gib 2.0

# Drafter A/B sweep across all drafters
DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 \
PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m flash_next.cli bench \
  --drafter-ab --ab-drafters none,suffix,dflash2,hybrid_dflash2,mtp,hybrid_mtp \
  --kv-codec k8v4 --vram-kv-gib 2.0
```

Supported flags across `serve` / `bench` / `verify`:
- `--drafter {none,suffix,dflash2,hybrid_dflash2,mtp,hybrid_mtp}` (default: `hybrid_dflash2`)
- `--kv-codec {k8v4,t3tcq}` (default: `k8v4`)
- `--vram-kv-gib FLOAT` (default: `2.90`; `2.0` recommended when combining large prefill + multi-seq batching + MTP/DFlash2)
- `--ram-kv-gib FLOAT` (default: `37.0`)
- `--spec-k INT` (default: `7`), `--spec-min-p FLOAT` (default: `0.65`)
- `--no-jit`, `--mock` (CPU-only scaled mock engine for zero-GPU testing)

---

## Architecture Highlights

- **TP=2 + EP=2 Dual-GPU Sharding (`flash_next/engine.py`, `flash_next/loaders/gguf.py`)**:
  - 48 layers (36 GDN + 12 QSA), `d=2560`, `V=248,320`, 512 routed experts (`top_k=10`, EP=2: 256 local experts/card in `TQ2_T`), shared expert (`n_ff_local=320`), 4-stream Hyper-Connections (`HC_LR=320` replicated), Layer-1 PLE (`IQ4_NL` mmap prefetcher + GPU dequant/conv), vocab-sharded `Q8_0` embeddings & LM head.
- **Lock-Free Coherent Uncached GTT Mailboxes (`flash_next/kernels/gtt_hc.py`)**:
  - Works over asymmetric X570 PCIe 4.0 x4 (`NO_ATOMICS_64_BIT`) + PCIe 4.0 x16 without 64-bit PCIe atomics; monotonic `u32` tag sequence barrier + hardware watchdog; BF16 decode AllReduce fused directly into `hc_fused_decode` (`25.1 us` T=1, `49.4 us` T=8) and Q8_0 pack/unpack AllReduce for prefill (`6.34 GB/s` duplex).
- **Zero-Copy Host-Pinned `@TinyJit` I/O (`flash_next/engine.py`, `flash_next/drafters/gpu_drafters.py`)**:
  - Replaces per-step `Tensor(np)` / `.numpy()` staging (`14.8 ms/step` in HCQ2) with `BufferSpec(host=True, nolru=True)` `ctypes` views and 0-arg `@TinyJit` graphs (`0.08 ms` round-trip, `180×` speedup) + `1.43 ms` synced (`0.1 ms` async) 48-layer in-place rollback (`same_buf=True`).
- **Zero-Schedule Layer-Reusable `@TinyJit` Prefill (`flash_next/prefill_jit.py`)**:
  - Automatically wired into `FlashNextEngine.prefill_chunk()` (`T >= 64`). Binds realized sub-buffer arena views as runtime `Ops.BUFFER` params so **1 GDN+MoE `@TinyJit` (36×)** and **1 QSA+MoE `@TinyJit` (12×)** execute all 48 layers with zero per-chunk graph lowering (`334 -> 2,486 tok/s`, **7.44×**).
- **Stacked Multi-Sequence Batched Decode (`flash_next/batched_decode.py`)**:
  - Automatically wired into `FlashNextEngine.decode_step()` for concurrent `T=1` batches (`B=2..8`), fusing GDN, PLE, QSA indexer, and split-K paged attention into a single `T=B` 48L `@TinyJit` pass (`14.4 ms/step` -> **`274.9 tok/s` `k8v4` / `251.6 tok/s` `t3tcq`**) with seamless state sync on `B>1 <-> B=1` transitions and `0` slot leak.
- **Fused Single-Graph GPU Drafters (`flash_next/drafters/{dflash2,mtp,gpu_drafters,suffix}.py`)**:
  - Sharded TP=2 DFlash2 (`5` layers Q4_0, `1.15 ms` core / `1.51 ms` E2E propose) and TP=2/EP=2 MTP (`0.204 ms` core) sharing the target model's resident `Q8_0` `output.weight` via `lm_head_q8_indexed` (`0 MiB` extra LM-head VRAM), plus zero-VRAM host suffix matching (`hybrid_dflash2`, `hybrid_mtp`).
- **Unified 2-Tier Paged KV + Radix Recurrent Cache (`flash_next/kv/`, `flash_next/scheduler.py`)**:
  - 64-token paged KV pool spanning Tier-1 VRAM and Tier-2 pinned RAM with sparse cell promotion, BF16 block indexer, and Radix prefix caching with GDN+PLE recurrent state checkpoints.

---

## Drop-In `~/local-api-router/models.toml` Entry

```toml
[models."qwen3.8-flash-next-tinygrad"]
command = ["/home/mamajjou/turboqwen/tinygrad/.venv/bin/python", "-u", "-m", "flash_next.cli", "serve"]
description = "Huihui Qwen3.8-Flash-Next-abliterated-v2 Gyro-M v2 TQ2_0 (Pure TinyGrad dual gfx1100 TP+EP, Unified 2-Tier k8v4 Paged KV + Radix GDN/PLE Checkpoints, hybrid_dflash2 drafter, Elastic Vision)"
context_window = 262144
serving_context = 524288
train_context = 262144
modalities = ["text", "image"]
append_llama_args = false
health_path = "/health"
thinking_off = "reasoning_effort"
startup_timeout = 600
stop_timeout = 60
args = [
  "--model-id", "qwen3.8-flash-next-tinygrad",
  "--kv-codec", "k8v4",
  "--drafter", "hybrid_dflash2",
  "--vram-kv-gib", "2.0",
  "--host", "{host}",
  "--port", "{port}",
]

[models."qwen3.8-flash-next-tinygrad".env]
PYTHONPATH = "/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad"
PYTHONUNBUFFERED = "1"
DEV = "KFD+AMD:LLVM"
HCQ2 = "1"
AMD_AQL = "1"
```

---

## Testing

```bash
# Run all 96 CPU unit, kernel-compile-audit, reference-parity, scheduler, server, prefill-JIT, and batched-decode tests (zero GPU touch)
DEV=CPU PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m unittest \
  tests/test_loaders_and_oracle.py \
  tests/test_kernels_moe_hc.py \
  tests/test_kernels_gdn_qsa_ple.py \
  tests/test_drafters.py \
  tests/test_kv_scheduler_server.py \
  tests/test_engine_cpu.py \
  tests/test_prefill_jit_cpu.py \
  tests/test_batched_decode_cpu.py \
  tests/test_live_e2e_parity.py

# Run 22 live dual-GPU kernel parity tests
/home/mamajjou/with_gpu_lock.sh env DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 \
PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m unittest tests/test_gpu_kernel_parity.py

# Run live 48-layer dual-GPU E2E parity suite (all 6 drafters + grouped prefill + t3tcq)
/home/mamajjou/with_gpu_lock.sh env RUN_LIVE_GPU=1 DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1 \
PYTHONPATH=/home/mamajjou/flash-next-tinygrad:/home/mamajjou/turboqwen/tinygrad \
~/turboqwen/tinygrad/.venv/bin/python -u -m unittest tests/test_live_e2e_parity.py
```

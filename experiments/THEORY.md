# Dual-XTX Roofline & Theoretical Ceilings (`hippo`)

## 1. Hardware Inventory (Measured on `hippo`)
- **CPU / Host RAM:** AMD Ryzen 9 5950X (16C/32T), **78 GiB DDR4** (~59 GiB available during serving).
- **GPUs:** 2× AMD Radeon RX 7900 XTX (`gfx1100`, 96 CUs / 192 SIMD32, 23.98 GiB GDDR6 each, `DEV=KFD+AMD:LLVM HCQ2=1 AMD_AQL=1`).
  - `AMD:0` (`0000:25:00.0`): X570 chipset PCIe 4.0 x4 uplink (**6.58 GB/s** measured GTT bandwidth, `NO_ATOMICS_64_BIT`), SCLK ~2350 MHz, MCLK 1249 MHz (20 Gbps GDDR6), Power Cap 315W (max 350W).
  - `AMD:1` (`0000:2f:00.0`): CPU-direct PCIe 4.0 x16 (~25 GB/s), SCLK ~2210–2526 MHz, MCLK 1249 MHz, Power Cap 339W (max 350W).
- **GDDR6 Bandwidth (per card):** 960 GB/s theoretical (`384-bit × 20 Gbps`), **~800 GB/s practical** (~1,600 GB/s aggregate TP=2).
- **FP16 WMMA Compute (per card):** ~113 TFLOPS theoretical (`96 CUs × 2 WMMA × 256 FLOPs/clk × 2.3 GHz`), **~55 TFLOPS practical** (~110 TFLOPS aggregate TP=2).

## 2. Model Geometry (Qwen3.8-Flash-Next Gyro-M v2, TP=2 + EP=2)
- 48 layers: **36 GDN** (O(1) state) + **12 QSA** (`n_head_kv=2` → 1 KV head/card, `head_dim=256`, `top_k=2048`), `d=2560`, `V=248,320`, `HC=4 (lr=320)`, `PLE=L1` (IQ4_NL mmap), MoE `512` experts (`256`/card, `1.3056 MB`/expert TQ2_T).
- Per-card weights: **17.958 GiB/card** (`dense.bin` 1.4 GiB total + `experts.bin` 30 GiB total + replicated HC).
- Per-card KV (`k8v4`): **4,896 B/tok/card** (`1.50 GiB/card = 328,960 hot tok`; `1.80 GiB/card = 394,752 hot tok`; `36 GiB DDR4 = ~3.95M tok`).

## 3. Decode Roofline (`T=1` raw, @ 65K Context)
Per-card bytes read per token (`k=14, gdn=fp16`):
- Dense weights (GDN 36L `1.108 GB` + QSA 12L `0.337 GB` + ShExp `0.125 GB` + LM head `0.338 GB` + HC/router `~0.275 GB`): **~2.18 GB**
- Active MoE (`k=14` → 7 experts/card × 48L × 1.3056 MB): **439 MB** (`k=10`: 313 MB)
- GDN state R+W (`36L × 24 × 128 × 128`): **56.6 MB (FP16)** vs 113.2 MB (FP32)
- QSA KV (`12L × top_k=2048 × 408 B`): **10.0 MB**
- QSA Indexer scan (`@65K`): **50.3 MB** (`@512K`: 403 MB, `@1M`: 805 MB)
- **Total bytes/card (`k=14, fp16, @65K`):** **2.739 GB/card**
  - **Theoretical 960 GB/s ceiling:** `2.85 ms/tok` (**351 tok/s** raw, 0 spec)
  - **Practical 800 GB/s ceiling:** `3.42 ms/tok` (**292 tok/s** raw, 0 spec)
  - **Interconnect latency floor:** `96 × GTT AllReduce` (~30–40 µs/hop) ≈ **~3.0–3.8 ms** → **practical raw T=1 floor ~6.5–7.2 ms (~140–155 tok/s raw)**
  - **With `hybrid_dflash2` (accept ~42–55%, ~3.9–4.8 tok/verify):** practical solo ceiling **~200–250 tok/s**; current live production average is **82.2 tok/s** (dragged down by 35% B≥2 serial decode!) and solo short-prompt is **109–148 tok/s**.

## 4. Prefill Roofline (`k=14`, per chunk of `T` tokens, per card)
- Active FLOPs/tok/card (`k=14`): `~6.22 GFLOP/tok/card` (`k=10`: `~5.27 GFLOP/tok/card`)
- All 256 local experts hit (`p_hit = 1.000` for `T >= 1024`): weight streaming = `16.74 GB/card` = **20.9 ms** @ 800 GB/s
- Compute @ 55 TFLOPS practical/card:
  - `T=1024`: **115.8 ms** (`8,844 tok/s` compute-only)
  - `T=2048`: **231.6 ms**
- GTT AllReduce (`96 × T × 2560 B` Q8 × 2 directions over Card 0 `6.58 GB/s` PCIe 4.0 x4):
  - `T=1024`: **76.5 ms**
  - `T=2048`: **153.0 ms**
- **Practical Prefill Ceiling (`BW + Comp + GTT_AR`):**
  - `k=14, T=1024`: `213.2 ms` → **4,803 tok/s** (`k=10`: **5,234 tok/s**)
  - `k=14, T=2048`: `405.5 ms` → **5,051 tok/s** (`k=10`: **5,530 tok/s**)
- **Current Live Measured Prefill (`/metrics`):** **1,489.9 tok/s** (31% of practical ceiling!) → **~3× headroom available!**

# Dual-XTX Hill-Climb Experiment Log

## Target & Constraints
- **Use case:** Coding work in DeepSeek Harness (`dsh`) on `hippo` (`http://hippo:8000/v1`, `qwen3.8-flash-next`).
- **Hardware:** Dual RX 7900 XTX (`23.98 GiB/card`, `AMD:0` PCIe 4.0 x4 `6.58 GB/s`, `AMD:1` PCIe 4.0 x16), Ryzen 9 5950X, 78 GiB DDR4.
- **Hard constraints:** Peak VRAM < 23.4 GiB/card (zero OOM), 1M (`1,048,576`) context stable, verified greedy parity (`cli.py verify`).

## Verified Wins Landed (`master`)
| Commit | Lever | Key Measured Effect |
|---|---|---|
| `116da6d` | Direct zero-compile `_tg_buf_copyin/out` for slot sync/checkpoint/reset; disable `BatchedDecodeExecutor` by default | Eliminated ~2.5s cached-turn LLVM recompile stall; reclaimed ~1.8 GiB/card VRAM |
| `7130cd1` | Atomic admission cleanup, emit `first_token` before checkpoint, vectorized GDN state assembly | Removed checkpoint copy from TTFT; zero slot leaks |
| `d519669` / `a0d30ec` | Always-on 1M serving context, dynamic bucketed `idx_pooled_bf16`, GDN parking, uniform `_highwater_idx_blocks` | 1M context enabled without OOM or duplicate `B>=2` JIT graphs |
| `1fb7241` / `4844f78` | `--gdn-dtype fp16` + `--moe-top-k 14 --moe-topk-norm-calibration token_alpha` | `+16.3%` decode tok/s, `-50%` GDN VRAM/checkpoints, `6/6` reasoning suite (`-25%` CoT tokens vs `k=10`) |
| `3c48c56` | Zero-peak `ensure_idx_capacity`, skip non-final prefill LM-head epilogue (`want_logits=is_final`), `16 GiB / 4K` checkpoints, `FLASH_NEXT_PREFILL_MAX_CHUNK_T` | Eliminated 104 checkpoint evictions; cut non-final prefill overhead; safe `128K->256K->1M` growth |
| `eb67b64` | Remove cross-thread GPU prefetch race; 128K initial slot idx cap + `T=128/256` & `slot=1` startup warmup | Eliminated mid-request 25s JIT recompile & `MMU fault`; `c2` `24.5 -> 112.7 tok/s`, `4K` `651 -> 1,774 tok/s` |
| `585111d` | Fused Wave32 BF16 `qsa_indexer_qk_proj_bf16` kernel | `T=8` spec verify `37.87 -> 34.55 ms` (`-3.32 ms`, `4.07 -> 0.54 ms` for QSA indexer proj, `7.5x`) |
| `dd17ea9` | Copy-free out-of-place `hc_write_prefill` | Eliminated `48x` `r_out.assign(r_in)` copies (`4.03 GB/chunk`) |
| `c9917ef` | Full-duplex even/odd pipelined `gtt_allreduce_q8_hc_write_fd` (`b=32, s=32`) + block-parallel `qsa_indexer_append_bf16` | `T=2048` prefill `808.6 -> 738.4 ms` (`-70.2 ms`), `16K` prefill `2,583 tok/s`, `qsa_indexer_append` `16.8 -> <0.3 ms` |
| `1d7c73b` | Single-parity (`parity=0`) `_qsa_jits` in `PrefillJitExecutor` | Reclaimed `~360 MiB/card` VRAM at `T=2048` with zero perf penalty |
| `4724314` / `58b69a9` | Fix `pending_anchor_token` overwrite after checkpoint + fix off-by-one `anchor_pos` (`st.total_len - 1`) for DFlash2 | Restored true `<think>` reasoning + exact Strata parity; `+7.5%` DFlash2 acceptance, `+25%` `c2` decode |
| `343610e` | Fused multi-output decode Q8 GEMV (`q8_gemv_t_fused3` + `q8_gemv_t_fused4`) + zero-compile batched idx sync | `-132` kernel launches/step; `T=1` `29.02 -> 26.33 ms`, `T=8` `34.55 -> 32.06 ms` (`-5.81 ms` total vs baseline) |

## Standardized Benchmark Results (`dsh` Coding Suite + Microbench + Qualification)
- **Standardized `dsh` 3-task coding suite (`bench_dsh_coding.py`):**
  - Baseline (`3c48c56`, `chunk=1024`): **`294.01 s`** (`T1=34.87s`, `T2=25.78s`, `T3=233.36s`, crashed mid-T3)
  - Final (`58b69a9`, `chunk=2048`): **`190.72 s`** (`T1=21.17s`, `T2=40.50s` w/ full `<think>`, `T3=129.05s`, `3/3 PASS`, zero crashes — **`1.54x` faster / `-103.3 s`**)
- **Microbench (`bench_micro.py`):**
  - Cold Prefill: `4K` `650.9 -> 2,388 tok/s` (`3.67x`), `16K` `2,093.8 -> 2,547 tok/s` (`1.22x`), `32K` `1,076.8 -> 2,408 tok/s` (`2.24x`)
  - Decode (true `<think>` + `k=14` + `fp16` GDN): `c1` peak `168.6 tok/s` (median `108.6` w/ full `<think>`, `146.4` non-think), `c2` `24.5 -> 95.6 tok/s` (`3.9x`)
- **Qualification Gates:**
  - CPU Unit Tests: `27/27 PASS` (`test_batched_decode_cpu`, `test_prefill_jit_cpu`, `test_kv_scheduler_server`, `test_drafters`)
  - Strata Golden Greedy Parity (`cli.py verify`, `k=10`, `hybrid_dflash2`): `3/3 PASS` (`math`, `code` @ `117.5 tok/s` vs Strata `84.5`, `short` @ `137.0 tok/s`)
  - 137.5K Long-Context Needle Recall (`128K->256K` dynamic bucket growth): `PASS` (`COBALT-FALCON-914` recalled, `1,814 tok/s` prefill, `68.3 tok/s` decode, `23.13/23.01 GiB` VRAM, zero OOM)

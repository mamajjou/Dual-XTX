#!/usr/bin/env python3
"""Hardware-timestamp per-kernel profiler for Dual-XTX (T=2048 prefill + T=1/T=8 decode)."""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

os.environ["DEV"] = "KFD+AMD:LLVM"
os.environ["HCQ2"] = "1"
os.environ["AMD_AQL"] = "1"
os.environ["DEBUG"] = "2"

sys.path.insert(0, "/home/mamajjou/flash-next-tinygrad")
sys.path.insert(0, "/home/mamajjou/turboqwen/tinygrad")

from tinygrad import Device
import tinygrad.engine.realize as tg_realize

# Hook track_stats to capture exact hardware GPU ets without printing 5000 lines!
_recording = False
_stats_by_dev = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))  # dev -> name -> [cnt, sec]
_orig_track = tg_realize.track_stats

def _hook_track(ctx, call, st, ets):
    if not _recording:
        return
    kernels = tg_realize.get_call_kernels(call)
    for i, (device, kcall, stats) in enumerate(kernels):
        et = ets[i] if i < len(ets) else None
        if et is None:
            continue
        nm = stats[0] if stats is not None else tg_realize.get_call_name(kcall, [], ctx.var_vals)
        # Strip ANSI escape codes if any
        import re
        nm = re.sub(r"\x1b\[[0-9;]*m", "", str(nm)).strip()
        # Normalize layer/bucket suffixes lightly so we see exact kernel families
        _stats_by_dev[device][nm][0] += 1
        _stats_by_dev[device][nm][1] += float(et)

tg_realize.track_stats = _hook_track

from flash_next.config import DrafterConfig, EngineConfig, HardwareConfig, KVPoolConfig, ModelConfig
from flash_next.engine import FlashNextEngine


def dump_profile(label: str, wall_ms: float) -> None:
    for dev in ("AMD:0", "AMD:1"):
        dmap = _stats_by_dev.get(dev, {})
        tot_ms = sum(v[1] for v in dmap.values()) * 1000.0
        n_k = sum(v[0] for v in dmap.values())
        print(f"\n=== {label} [{dev}] wall={wall_ms:.2f}ms | gpu_kernel_sum={tot_ms:.2f}ms ({n_k} kernels) ===", flush=True)
        for nm, (cnt, sec) in sorted(dmap.items(), key=lambda kv: -kv[1][1])[:22]:
            ms = sec * 1000.0
            pct = (100.0 * ms / tot_ms) if tot_ms > 0 else 0.0
            print(f"  {ms:7.2f} ms ({pct:5.1f}%) | {cnt:4d}x ({ms*1000/max(1,cnt):6.1f} us) | {nm}", flush=True)


def main() -> None:
    global _recording
    T_chunk = int(os.environ.get("FLASH_NEXT_PREFILL_MAX_CHUNK_T", "2048"))
    cfg = EngineConfig(
        model=ModelConfig(),
        hw=HardwareConfig(),
        kv=KVPoolConfig(codec="k8v4", vram_kv_gib_per_card=1.25, ram_kv_gib=8.0, gdn_state_dtype="fp16"),
        drafter=DrafterConfig(kind="hybrid_dflash2", sharded=True),
        moe_top_k=14,
        moe_topk_norm_calibration="token_alpha",
    )
    eng = FlashNextEngine.from_config(cfg, use_jit=True)
    pf = eng._get_or_create_prefill_jit()
    sid = 1
    slot = eng._get_or_create_slot(sid)
    eng.kv_pool.create_sequence(sid, n_tokens=0)
    eng.kv_pool.ensure_capacity_for_tokens(sid, 4 * T_chunk + 64)
    tables, _ = eng.kv_pool.get_batch_page_tables([sid])
    slot.sync_page_table(tables[0])
    toks = [151644, 872, 198] + [14999] * (T_chunk - 3)

    # Warmup 2 passes (capture JITs)
    for mb in range(2):
        pf.run_prefill_forward(slot, toks, mb * T_chunk, greedy_lm=False, microbatch_idx=mb, want_taps=False, want_logits=False)
    for d in eng.devices:
        Device[d].synchronize()

    # Profile T=2048 prefill (no epilogue)
    _stats_by_dev.clear()
    _recording = True
    t0 = time.perf_counter()
    pf.run_prefill_forward(slot, toks, 2 * T_chunk, greedy_lm=False, microbatch_idx=0, want_taps=False, want_logits=False)
    for d in eng.devices:
        Device[d].synchronize()
    wall_pf = (time.perf_counter() - t0) * 1000.0
    _recording = False
    dump_profile(f"PREFILL T={T_chunk} (no_epi, k=14, fp16)", wall_pf)

    # Warm & profile T=1 decode
    for i in range(3):
        eng._run_gfx1100_forward(slot, [14999], 3 * T_chunk + i, is_prefill=False, emit_snap=False, greedy_lm=False)
    for d in eng.devices:
        Device[d].synchronize()
    _stats_by_dev.clear()
    _recording = True
    t0 = time.perf_counter()
    eng._run_gfx1100_forward(slot, [14999], 3 * T_chunk + 3, is_prefill=False, emit_snap=False, greedy_lm=False)
    for d in eng.devices:
        Device[d].synchronize()
    wall_d1 = (time.perf_counter() - t0) * 1000.0
    _recording = False
    dump_profile("DECODE T=1 (k=14, fp16)", wall_d1)

    # Warm & profile T=8 spec verify
    for i in range(3):
        eng._run_gfx1100_forward(slot, [14999]*8, 3 * T_chunk + 4 + i*8, is_prefill=False, emit_snap=True, greedy_lm=False)
    for d in eng.devices:
        Device[d].synchronize()
    _stats_by_dev.clear()
    _recording = True
    t0 = time.perf_counter()
    eng._run_gfx1100_forward(slot, [14999]*8, 3 * T_chunk + 28, is_prefill=False, emit_snap=True, greedy_lm=False)
    for d in eng.devices:
        Device[d].synchronize()
    wall_d8 = (time.perf_counter() - t0) * 1000.0
    _recording = False
    dump_profile("DECODE T=8 spec verify (k=14, fp16)", wall_d8)

    eng.close()

if __name__ == "__main__":
    main()

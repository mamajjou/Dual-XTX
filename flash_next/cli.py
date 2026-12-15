"""Command-line interface for flash-next-tinygrad (`python -m flash_next.cli <cmd>`).

Subcommands:
  - serve:  Launch OpenAI + Anthropic HTTP/SSE server backed by FlashNextEngine +
            ContinuousBatchScheduler and print the local-api-router models.toml snippet.
  - bench:  Run solo decode, batch=4 decode, prefill (6K/157K), and --drafter-ab
            sweeps comparing against Strata P5 baselines in a Markdown table.
  - verify: Check greedy token/text parity against tests/strata_golden_outputs.json.
  - info:   Print exact VRAM/RAM shard plan, topology, GTT mailbox budget, drafter
            VRAM budgets, and KV capacity without loading weights or touching GPUs.
"""
from __future__ import annotations

import argparse
import faulthandler
import inspect
import json
import math
import os
import pathlib
import signal
import threading
import sys
import time
if os.environ.get("DEV", "").upper() != "CPU":
    os.environ.setdefault("HCQ2", "1")
    os.environ.setdefault("AMD_AQL", "1")
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flash_next.config import (
    DEFAULT_HIPPO_PATHS,
    DrafterConfig,
    EngineConfig,
    HardwareConfig,
    KVPoolConfig,
    ModelConfig,
    ShardingSpec,
)
from flash_next.drafters.dflash2 import DFlash2ShardedWeights, parse_dflash2_pack
from flash_next.drafters.mtp import MTPShardedWeights, parse_mtp_dir
from flash_next.engine import DEFAULT_DFLASH2_TAP_LAYERS, FlashNextEngine, GTTMailboxCluster
from flash_next.interfaces import SamplingParams
from flash_next.kv.paged_pool import KVCodecSpec
from flash_next.kv.radix_cache import estimate_checkpoint_bytes
from flash_next.loaders.gguf import estimate_memory_bytes
from flash_next.server import (
    FlashNextHTTPServer,
    ServingEngine,
    generate_router_toml_entry,
    render_qwen38_prompt,
)

DRAFTER_CHOICES: Tuple[str, ...] = (
    "none",
    "dflash2",
    "mtp",
    "suffix",
    "hybrid_dflash2",
    "hybrid_mtp",
)

KV_CODEC_CHOICES: Tuple[str, ...] = ("k8v4", "t3tcq")

# Verified Strata P5 reference baselines on hippo (dual RX 7900 XTX, Gyro-M v2 TQ2_0)
STRATA_P5_BASELINES: Dict[str, Dict[str, Any]] = {
    "solo_math": {"tok_s": 130.3, "prompt_tok_s": 138.9, "draft_acc": 64 / 89, "note": "Strata P5 golden (math)"},
    "solo_code": {"tok_s": 84.5, "prompt_tok_s": 340.9, "draft_acc": 49 / 99, "note": "Strata P5 golden (code)"},
    "solo_short": {"tok_s": 144.4, "prompt_tok_s": 334.2, "draft_acc": 66 / 76, "note": "Strata P5 golden (short)"},
    "solo_avg": {"tok_s": 119.7, "prompt_tok_s": 271.3, "draft_acc": 0.68, "note": "Strata P5 golden mean"},
    "batch4": {"tok_s": 210.0, "note": "Strata P5 batch=4 target"},
    "prefill_6k": {"prompt_tok_s": 2610.8, "note": "Strata P5 5959-token prefill reference"},
    "prefill_157k": {"prompt_tok_s": 5508.3, "note": "Strata P5 156919-token prefill reference"},
}

STANDARD_AB_PROMPTS: List[Dict[str, str]] = [
    {
        "category": "coding",
        "name": "linked_list_merge",
        "prompt": (
            "Write a clean Python implementation of an iterative k-way merge for sorted linked lists "
            "using heapq, including type hints, complexity analysis, and edge-case tests."
        ),
    },
    {
        "category": "reasoning",
        "name": "arithmetic_steps",
        "prompt": (
            "Compute 347 * 89 and 1289 * 73 step by step, verify each result using two independent "
            "decompositions, and report the sum of both products."
        ),
    },
    {
        "category": "long_context",
        "name": "repeated_spec_recall",
        "prompt": (
            "Protocol specification v2.4:\n"
            + "\n".join(
                f"Section {i}: node_id=hippo-{i:02d}, pci_bus=0000:{20 + i:02x}:00.0, codec=k8v4, status=READY."
                for i in range(1, 25)
            )
            + "\nRepeat Section 12 and Section 19 verbatim, then list all node_ids from Section 10 to Section 15."
        ),
    },
]


def _default_golden_path() -> str:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    return str(repo_root / "tests" / "strata_golden_outputs.json")


def _build_engine_config(args: argparse.Namespace) -> EngineConfig:
    model_cfg = ModelConfig()
    hw_cfg = HardwareConfig()
    kv_cfg = KVPoolConfig(
        codec=getattr(args, "kv_codec", "k8v4"),
        vram_kv_gib_per_card=float(getattr(args, "vram_kv_gib", 2.90)),
        ram_kv_gib=float(getattr(args, "ram_kv_gib", 37.0)),
        gdn_state_dtype=getattr(args, "gdn_dtype", "fp32"),
    )
    drafter_cfg = DrafterConfig(
        kind=getattr(args, "drafter", "hybrid_dflash2"),
        max_draft_tokens=int(getattr(args, "spec_k", 7)),
        spec_min_p=float(getattr(args, "spec_min_p", 0.65)),
    )
    return EngineConfig(
        model=model_cfg,
        hw=hw_cfg,
        kv=kv_cfg,
        drafter=drafter_cfg,
        moe_top_k=int(getattr(args, "moe_top_k", 10)),
        moe_topk_norm_calibration=str(getattr(args, "moe_topk_norm_calibration", "none")),
        host=getattr(args, "host", "127.0.0.1"),
        port=int(getattr(args, "port", 7101)),
    )


def _estimate_drafter_vram_budgets(model_cfg: ModelConfig, tp_size: int = 2) -> Dict[str, Dict[str, Any]]:
    """Compute exact per-card VRAM budgets for all 6 drafter modes without loading weights."""
    out: Dict[str, Dict[str, Any]] = {}

    # 1. none & suffix (zero VRAM)
    out["none"] = {"vram_mib_per_card": 0.0, "source": "analytical"}
    out["suffix"] = {"vram_mib_per_card": 0.0, "source": "analytical (host hash table only)"}

    # 2. dflash2 (parse real pack header if present on hippo, else exact analytical estimate)
    df2_pack = DEFAULT_HIPPO_PATHS["dflash2_pack"]
    df2_bytes = int(0.30 * (1024**3)) if tp_size == 2 else int(0.58 * (1024**3))
    df2_src = "analytical"
    if os.path.isfile(df2_pack):
        try:
            hdr = parse_dflash2_pack(df2_pack)
            plan = DFlash2ShardedWeights.from_header(hdr, tp_size=tp_size, share_target_lm_head=True)
            df2_bytes = plan.vram_bytes_per_card
            df2_src = f"pack header ({os.path.basename(df2_pack)})"
        except Exception:
            pass
    out["dflash2"] = {"vram_mib_per_card": round(df2_bytes / (1024**2), 2), "source": df2_src}
    out["hybrid_dflash2"] = {
        "vram_mib_per_card": round(df2_bytes / (1024**2), 2),
        "source": f"suffix + {df2_src}",
    }

    # 3. mtp (parse real manifest if present on hippo, else exact analytical estimate)
    mtp_dir = DEFAULT_HIPPO_PATHS["mtp_dir"]
    mtp_bytes = int(0.42 * (1024**3)) if tp_size == 2 else int(0.84 * (1024**3))
    mtp_src = "analytical"
    if os.path.isdir(mtp_dir) and os.path.isfile(os.path.join(mtp_dir, "dense.txt")):
        try:
            man = parse_mtp_dir(mtp_dir, model_cfg)
            plan = MTPShardedWeights.from_manifest(man, model_cfg=model_cfg, tp_size=tp_size, share_target_lm_head=True)
            mtp_bytes = plan.vram_bytes_per_card
            mtp_src = f"manifest ({mtp_dir})"
        except Exception:
            pass
    out["mtp"] = {"vram_mib_per_card": round(mtp_bytes / (1024**2), 2), "source": mtp_src}
    out["hybrid_mtp"] = {
        "vram_mib_per_card": round(mtp_bytes / (1024**2), 2),
        "source": f"suffix + {mtp_src}",
    }
    return out


def collect_info_report(
    *,
    kv_codec: str = "k8v4",
    vram_kv_gib: float = 2.90,
    ram_kv_gib: float = 37.0,
    drafter: str = "hybrid_dflash2",
    tp_size: int = 2,
) -> Dict[str, Any]:
    """Compute complete hardware, sharding, VRAM/RAM, GTT, KV, and drafter budget report (zero GPU touch)."""
    mcfg = ModelConfig()
    kv_cfg = KVPoolConfig(
        codec=kv_codec,  # type: ignore[arg-type]
        vram_kv_gib_per_card=vram_kv_gib,
        ram_kv_gib=ram_kv_gib,
    )
    mem = estimate_memory_bytes(mcfg, tp_size=tp_size, kv_cfg=kv_cfg, shard_token_embd=True, router_bf16=False)
    specs = [ShardingSpec.for_rank(mcfg, r, tp_size) for r in range(tp_size)]

    # Compute exact KV capacities for BOTH codecs
    kv_caps: Dict[str, Dict[str, Any]] = {}
    for codec_name in KV_CODEC_CHOICES:
        c_kv = KVPoolConfig(
            codec=codec_name,  # type: ignore[arg-type]
            vram_kv_gib_per_card=vram_kv_gib,
            ram_kv_gib=ram_kv_gib,
        )
        cspec = KVCodecSpec.from_configs(mcfg, c_kv, tp_size=tp_size)
        vram_pages = int((vram_kv_gib * (1024**3)) // cspec.bytes_per_page_per_card)
        ram_pages = int((ram_kv_gib * (1024**3)) // cspec.bytes_per_page_global)
        kv_caps[codec_name] = {
            "bytes_per_token_per_card": cspec.bytes_per_token_per_card,
            "bytes_per_page_per_card": cspec.bytes_per_page_per_card,
            "vram_pages": vram_pages,
            "vram_tokens": vram_pages * cspec.page_tokens,
            "ram_pages": ram_pages,
            "ram_tokens": ram_pages * cspec.page_tokens,
            "total_tokens": (vram_pages + ram_pages) * cspec.page_tokens,
            "indexer_bf16_512k_mib_per_card": round(
                (math.ceil(524288 / cspec.page_tokens) * cspec.indexer_bytes_per_page_per_card) / (1024**2),
                2,
            ),
        }

    # Exact GTT mailbox budget (computed without allocating GPU memory)
    with GTTMailboxCluster(("CPU",) * tp_size, n_embd=mcfg.n_embd, max_decode_t=32, max_prefill_t=4096) as mbox:
        gtt_layout = mbox.layout_summary()

    # Replicated HC_LR=320 delta over sharded estimate (~337 MiB/card)
    hc_lr_extra_bytes = (mcfg.n_layers * 2 + 1) * (mcfg.hc_lr // 2) * (mcfg.hc_dim // 32) * 34 * 2 if tp_size == 2 else 0
    ckpt_fp32_mib = estimate_checkpoint_bytes(mcfg, dtype="fp32") / (1024**2)
    ckpt_fp16_mib = estimate_checkpoint_bytes(mcfg, dtype="fp16") / (1024**2)

    drafter_budgets = _estimate_drafter_vram_budgets(mcfg, tp_size=tp_size)
    sel_drafter_mib = drafter_budgets.get(drafter, {}).get("vram_mib_per_card", 0.0)

    return {
        "model": {
            "name": "Qwen3.8-Flash-Next Gyro-M v2 (TQ2_0 + Q8_0)",
            "n_layers": mcfg.n_layers,
            "n_gdn_layers": mcfg.n_gdn_layers,
            "n_qsa_layers": mcfg.n_qsa_layers,
            "n_embd": mcfg.n_embd,
            "n_vocab": mcfg.n_vocab,
            "n_expert": mcfg.n_expert,
            "n_expert_used": mcfg.n_expert_used,
            "hc_streams": mcfg.hc,
            "hc_lr": mcfg.hc_lr,
            "ple_layer": mcfg.ple_layer,
            "dflash2_tap_layers": list(DEFAULT_DFLASH2_TAP_LAYERS),
            "dflash2_tap_formula": "mean_c(R'_l[t, c, :]) across hc=4 streams after layer l FFN write",
        },
        "topology": {
            "tp_size": tp_size,
            "arch": "gfx1100 (Dual RX 7900 XTX 24 GiB)",
            "cards": [
                {"device": "AMD:0", "pci": "0000:25:00.0", "gpu_id": 39610, "link": "X570 PCIe 4.0 x4 (6.58 GB/s, NO_ATOMICS_64_BIT)"},
                {"device": "AMD:1", "pci": "0000:2f:00.0", "gpu_id": 33480, "link": "CPU-direct PCIe 4.0 x16"},
            ],
            "comm_backend": "Lock-free coherent uncached GTT mailbox (0 64-bit atomics, single joint Tensor.realize)",
        },
        "sharding": [
            {
                "rank": s.rank,
                "gdn_k_heads": f"{s.gdn_k_heads[0]}..{s.gdn_k_heads[-1]} ({len(s.gdn_k_heads)})",
                "gdn_v_heads_count": len(s.gdn_v_heads),
                "qsa_q_heads": f"{s.qsa_q_heads[0]}..{s.qsa_q_heads[-1]} ({len(s.qsa_q_heads)})",
                "qsa_kv_heads": list(s.qsa_kv_heads),
                "routed_experts": f"[{s.expert_lo}, {s.expert_hi})",
                "shexp_ff": f"[{s.shexp_lo}, {s.shexp_hi})",
                "vocab_shard": f"[{s.vocab_lo}, {s.vocab_hi})",
            }
            for s in specs
        ],
        "memory_gib": {
            "weights_per_card": round((mem.vram_weights_bytes + hc_lr_extra_bytes) / (1024**3), 3),
            "kv_tier1_per_card": round(vram_kv_gib, 3),
            "drafter_per_card": round(sel_drafter_mib / 1024.0, 3),
            "vram_total_est_per_card": round(
                (mem.vram_total_bytes + hc_lr_extra_bytes + sel_drafter_mib * (1024**2)) / (1024**3),
                3,
            ),
            "ram_kv_tier2": round(ram_kv_gib, 2),
            "gtt_mailbox_mib": round(gtt_layout["total_mib"], 2),
            "checkpoint_fp32_mib": round(ckpt_fp32_mib, 2),
            "checkpoint_fp16_mib": round(ckpt_fp16_mib, 2),
        },
        "kv_capacity": kv_caps,
        "drafter_budgets": drafter_budgets,
        "gtt_regions_mib": {
            name: round(r["total_bytes"] / (1024**2), 3) for name, r in gtt_layout["regions"].items()
        },
    }


def format_info_report(report: Dict[str, Any]) -> str:
    m = report["model"]
    t = report["topology"]
    mem = report["memory_gib"]
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append(f"flash-next-tinygrad | {m['name']}")
    lines.append("=" * 78)
    lines.append(
        f"Architecture : {m['n_layers']}L ({m['n_gdn_layers']} GDN + {m['n_qsa_layers']} QSA), "
        f"d={m['n_embd']}, V={m['n_vocab']}, MoE={m['n_expert']}x{m['n_expert_used']}, "
        f"HC={m['hc_streams']} (lr={m['hc_lr']}), PLE=L{m['ple_layer']}"
    )
    lines.append(f"DFlash2 Taps : layers {m['dflash2_tap_layers']} -> {m['dflash2_tap_formula']}")
    lines.append(f"Topology     : TP={t['tp_size']} | {t['arch']}")
    for card in t["cards"]:
        lines.append(f"  - {card['device']} ({card['pci']}, gpu_id={card['gpu_id']}): {card['link']}")
    lines.append(f"Interconnect : {t['comm_backend']}")
    lines.append("")
    lines.append("Per-Rank Shard Plan:")
    for s in report["sharding"]:
        lines.append(
            f"  Rank {s['rank']}: GDN K={s['gdn_k_heads']} V={s['gdn_v_heads_count']} | "
            f"QSA Q={s['qsa_q_heads']} KV={s['qsa_kv_heads']} | "
            f"EP={s['routed_experts']} | ShExp={s['shexp_ff']} | Vocab={s['vocab_shard']}"
        )
    lines.append("")
    lines.append("VRAM & Host RAM Budget (per card / host):")
    lines.append(f"  Weights (incl. replicated HC_LR=320) : {mem['weights_per_card']:6.3f} GiB / card")
    lines.append(f"  Tier-1 KV Pool (VRAM)                : {mem['kv_tier1_per_card']:6.3f} GiB / card")
    lines.append(f"  Selected Drafter VRAM                : {mem['drafter_per_card']:6.3f} GiB / card")
    lines.append(f"  Estimated Total VRAM / Card          : {mem['vram_total_est_per_card']:6.3f} GiB / 24.000 GiB")
    lines.append(f"  Tier-2 KV Pool (Pinned Host RAM)     : {mem['ram_kv_tier2']:6.2f} GiB")
    lines.append(f"  Coherent GTT Mailbox Cluster (4K)    : {mem['gtt_mailbox_mib']:6.2f} MiB")
    lines.append(
        f"  Radix Recurrent Checkpoint Size      : {mem['checkpoint_fp32_mib']:.1f} MiB (FP32) / "
        f"{mem['checkpoint_fp16_mib']:.1f} MiB (FP16)"
    )
    lines.append("")
    lines.append("Unified Paged KV Capacity (64-token pages):")
    for cname, cap in report["kv_capacity"].items():
        lines.append(
            f"  {cname:6s}: {cap['bytes_per_token_per_card']:4d} B/tok/card | "
            f"Tier-1 VRAM = {cap['vram_tokens']:>9,d} tok ({cap['vram_pages']:,d} pages) | "
            f"Tier-2 RAM = {cap['ram_tokens']:>9,d} tok ({cap['ram_pages']:,d} pages) | "
            f"Total = {cap['total_tokens']:>9,d} tok"
        )
    lines.append("")
    lines.append("Pluggable Drafter VRAM Budgets:")
    for dname, db in report["drafter_budgets"].items():
        lines.append(f"  {dname:16s}: {db['vram_mib_per_card']:7.2f} MiB / card  [{db['source']}]")
    lines.append("=" * 78)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand Implementations
# ---------------------------------------------------------------------------
def _make_engine(args: argparse.Namespace) -> FlashNextEngine:
    cfg = _build_engine_config(args)
    if getattr(args, "mock", False):
        return FlashNextEngine.from_mock(
            cfg,
            drafter_kind=cfg.drafter.kind,
            kv_codec=cfg.kv.codec,
            tp_size=2,
        )
    return FlashNextEngine.from_config(cfg, use_jit=not getattr(args, "no_jit", False))


def cmd_info(args: argparse.Namespace) -> int:
    report = collect_info_report(
        kv_codec=args.kv_codec,
        vram_kv_gib=args.vram_kv_gib,
        ram_kv_gib=args.ram_kv_gib,
        drafter=args.drafter,
        tp_size=args.tp_size,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_info_report(report))
    return 0


def should_trigger_gpu_watchdog(
    elapsed_s: float,
    gpu_busy_percents: Sequence[int],
    idle_streak: int,
    *,
    wedge_timeout_s: float = 35.0,
    min_streak: int = 2,
) -> Tuple[bool, int]:
    """Return (should_exit, new_idle_streak) when a step is wedged >35s and any GPU is at 0%."""
    if elapsed_s <= wedge_timeout_s or not gpu_busy_percents:
        return False, 0
    if min(int(b) for b in gpu_busy_percents) == 0:
        new_streak = int(idle_streak) + 1
        return new_streak >= int(min_streak), new_streak
    return False, 0


def warmup_serve_engine(engine: FlashNextEngine, serving: ServingEngine) -> List[Tuple[int, int]]:
    """Warm decode + drafter + prefill JIT graphs (including want_taps=False) without Radix collisions."""
    from flash_next.scheduler import SamplingParams as _WarmSP

    pf_exec = engine._get_or_create_prefill_jit() if hasattr(engine, "_get_or_create_prefill_jit") else None
    active_chunk_t = int(getattr(pf_exec, "max_chunk_t", 1024)) if pf_exec is not None else 1024
    small_chunk_t = 128 if active_chunk_t <= 1024 else 256
    # Use 2x chunk lengths so TinyJit captures (cnt==2) AND both want_taps=False (chunk 0)
    # and want_taps=True (chunk 1) paths are warmed for active prefill buckets.
    # Fast critical-path warmup before ready: (T=1, 8 + active_chunk_t only);
    # B=2, 4 batched decode warm asynchronously in background while idle!
    # Warm T=1/8 decode (+ padded T=8 rollback via len=13 -> 8 + 5pad!), plus all canonical
    # short & long prefill buckets (32, 64, 128, 256, 512, 1024, 2048) so ZERO requests suffer
    # cold JIT captures at runtime.
    warm_prefill_ts = list(dict.fromkeys([32, 64, 128, 256, 512, active_chunk_t]))
    # Run each exact power-of-2 bucket twice (distinct tokens) so TinyJit captures (cnt==2) every bucket!
    warmup_plan: List[Tuple[int, int]] = [(13, 6)] + [(wt, 1) for wt in warm_prefill_ts for _ in range(2)]
    print(
        f"[flash-next] warming gfx1100 JIT graphs (T=1,8,{small_chunk_t},{active_chunk_t} want_taps=False/True + drafter)...",
        flush=True,
    )
    for stage_idx, (_wlen, _wout) in enumerate(warmup_plan):
        fill_tok = 14990 + stage_idx
        serving.scheduler.submit(
            [151644, 872, 198] + [fill_tok] * max(1, _wlen - 3),
            _WarmSP(temperature=0.6, top_p=0.95, top_k=20, max_tokens=_wout),
        )
        serving.scheduler.run_until_idle()
        if hasattr(serving.scheduler.radix_cache, "clear"):
            serving.scheduler.radix_cache.clear()

    # For active_chunk_t > 1024 (e.g. 2048), also warm an explicit want_taps=False chunk with
    # greedy_lm=False so Turn 1 multi-chunk prefill never triggers a cold epilogue/IO capture.
    if (
        active_chunk_t > 1024
        and pf_exec is not None
        and getattr(pf_exec, "_gfx1100_ready", False)
        and hasattr(serving.scheduler, "kv_pool")
    ):
        warm_sid = 999_001
        slot = engine._get_or_create_slot(warm_sid)
        try:
            pages = serving.scheduler.kv_pool.ensure_capacity_for_tokens(warm_sid, active_chunk_t, pin_new=False)
            with serving.scheduler.kv_pool.pin_active(pages):
                tables, _ = serving.scheduler.kv_pool.get_batch_page_tables([warm_sid])
                slot.sync_page_table(tables[0])
                warm_toks = [151644, 872, 198] + [14999] * max(1, active_chunk_t - 3)
                pf_exec.run_prefill_forward(slot, warm_toks, 0, greedy_lm=False, want_taps=False, last_hidden_only=True)
        finally:
            serving.scheduler.kv_pool.free_sequence(warm_sid)
            engine.release_sequence(warm_sid)

    # Warm slot_idx=1 parameterized decode + rollback JITs (B=2) so concurrent dsh title-gen & subagents
    # never suffer a 17s cold JIT capture on the first B>=2 step!
    serving.scheduler.submit(
        [151644, 872, 198, 14981, 198, 151645, 198, 151644, 77091],
        _WarmSP(temperature=0.6, top_p=0.95, top_k=20, max_tokens=6),
    )
    serving.scheduler.submit(
        [151644, 872, 198, 14982, 198, 151645, 198, 151644, 77091],
        _WarmSP(temperature=0.6, top_p=0.95, top_k=20, max_tokens=6),
    )
    serving.scheduler.run_until_idle()
    if hasattr(serving.scheduler.radix_cache, "clear"):
        serving.scheduler.radix_cache.clear()
    # Warm per-slot GPU reset @TinyJit (cnt==2) on all warmed slots so every cold request hits 0.1ms reset!
    for _sl in list(getattr(engine, "_free_slots", [])):
        if getattr(_sl, "mode", None) == "gfx1100":
            for _ in range(2):
                _sl.reset_for_seq(_sl.seq_id)
    return warmup_plan



def start_background_idle_warmup(engine: FlashNextEngine, serving: ServingEngine, stop_requested: threading.Event) -> None:
    """Warm batched decode graphs while the server is idle."""
    supports_batched = getattr(engine, "supports_batched_decode_for", None)
    if not (callable(supports_batched) and getattr(engine, "mode", None) == "gfx1100" and getattr(engine, "use_jit", False)):
        return
    max_active = int(getattr(serving.scheduler, "max_active_seqs", 4))
    warm_batches = [b for b in (2, 4) if b <= max_active and supports_batched(b)]
    if not warm_batches:
        return

    def _bg_worker() -> None:
        from flash_next.scheduler import SamplingParams as _WarmSP
        # Wait 10s of post-ready idle before warming B=2/4 so the first user request is never blocked!
        if stop_requested.wait(10.0):
            return
        # The LM head specializes on greedy vs sampled decoding. Warm both
        # variants after readiness, checking for new work between captures.
        for b_warm, temperature in [(b, temp) for temp in (0.6, 0.0) for b in warm_batches]:
            while not stop_requested.is_set():
                st = serving.scheduler.stats()
                if not any(st[key] for key in ("active_prefill_seqs", "active_decode_seqs", "queued_seqs")):
                    break
                time.sleep(2.0)
            if stop_requested.is_set():
                return
            try:
                engine._jit_compiling_depth = int(getattr(engine, "_jit_compiling_depth", 0)) + 1
                handles = []
                for s_i in range(b_warm):
                    base_tok = 14950 + b_warm * 10 + s_i
                    handles.append(
                        serving.scheduler.submit(
                            [151644, 872, 198, base_tok, 198, 151645, 198, 151644, 77091],
                            _WarmSP(temperature=temperature, top_p=0.95, top_k=20, max_tokens=b_warm + 4),
                            eos_token_ids=(),
                        )
                    )
                for h in handles:
                    while h.state.status not in ("done", "cancelled", "error") and not stop_requested.is_set():
                        time.sleep(0.05)
                if stop_requested.is_set():
                    return
                if any(h.state.status != "done" for h in handles):
                    raise RuntimeError("batch did not complete")
                # These tiny prompts are below the checkpoint threshold.
                # Clearing the cache here would also discard real user prefixes.
                print(f"[flash-next] background idle warmup complete for B={b_warm} temperature={temperature}", flush=True)
            except Exception as exc:
                print(f"[flash-next] background warmup B={b_warm} skipped: {exc}", flush=True)
            finally:
                engine._jit_compiling_depth = max(0, int(getattr(engine, "_jit_compiling_depth", 1)) - 1)

    threading.Thread(target=_bg_worker, name="flash-next-bg-warmup", daemon=True).start()

def cmd_serve(args: argparse.Namespace) -> int:
    toml_snippet = generate_router_toml_entry(
        model_id=args.model_id,
        kv_codec=args.kv_codec,
        drafter=args.drafter,
    )
    if args.print_router_toml:
        print(toml_snippet)
        return 0

    engine = _make_engine(args)
    if engine.mode == "gfx1100" and getattr(engine.cfg.kv, "min_checkpoint_tokens", 0) == 0:
        engine.cfg.kv.min_checkpoint_tokens = int(os.environ.get("FLASH_NEXT_MIN_CHECKPOINT_TOKENS", "512"))
    serving = engine.create_serving_engine(model_id=args.model_id)
    if engine.mode == "gfx1100" and engine.use_jit and not getattr(args, "no_warmup", False):
        t_w0 = time.perf_counter()
        warmup_serve_engine(engine, serving)
        vram_msg = ""
        try:
            from tinygrad.helpers import GlobalCounters
            devs = [f"{d}={GlobalCounters.mem_used_per_device.get(d, 0) / (1024**3):.2f}GiB" for d in engine.devices]
            vram_msg = " (" + ", ".join(devs) + ")"
        except Exception:
            pass
        print(f"[flash-next] JIT warmup complete in {time.perf_counter() - t_w0:.1f}s{vram_msg}", flush=True)
    stop_requested = threading.Event()
    serving.scheduler.start()
    if engine.mode == "gfx1100":
        def _gpu_hang_watchdog() -> None:
            idle_streak = 0
            while not stop_requested.is_set():
                time.sleep(5.0)
                st_t = getattr(serving.scheduler, "_step_started_at", None)
                elapsed_s = (time.perf_counter() - st_t) if st_t is not None else 0.0
                if st_t is None or elapsed_s <= 35.0 or int(getattr(engine, "_jit_compiling_depth", 0)) > 0:
                    idle_streak = 0
                    continue
                try:
                    busy = []
                    for c_i in range(engine.tp_size):
                        with open(f"/sys/class/drm/card{c_i}/device/gpu_busy_percent") as f:
                            busy.append(int(f.read().strip()))
                except Exception:
                    continue
                trigger, idle_streak = should_trigger_gpu_watchdog(elapsed_s, busy, idle_streak)
                if trigger:
                    print(
                        f"[flash-next-watchdog] FATAL: scheduler step wedged for {elapsed_s:.1f}s "
                        f"with GPU busy={busy}% (min={min(busy)}%, likely amdgpu reset / KFD MMU / hcq_fence hang); "
                        f"exiting for clean restart.",
                        file=sys.stderr, flush=True,
                    )
                    os._exit(2)
        threading.Thread(target=_gpu_hang_watchdog, name="flash-next-gpu-watchdog", daemon=True).start()
    httpd = FlashNextHTTPServer((args.host, args.port), serving, verbose=args.verbose)
    bound_host, bound_port = httpd.server_address

    print(f"# Drop-in ~/local-api-router/models.toml entry:\n{toml_snippet}", flush=True)
    print(
        f"ready: http://{bound_host}:{bound_port}/v1 "
        f"(mode={engine.mode}, codec={engine.cfg.kv.codec}, drafter={engine.drafter.name}, "
        f"jit={engine.use_jit})",
        flush=True,
    )
    if engine.mode == "gfx1100" and engine.use_jit and not getattr(args, "no_warmup", False):
        start_background_idle_warmup(engine, serving, stop_requested)

    def _fast_unload_exit(signum: int) -> None:
        try:
            httpd.server_close()
        except Exception:
            pass
        try:
            stop_ev = getattr(serving.scheduler, "_stop_event", None)
            if stop_ev is not None:
                stop_ev.set()
        except Exception:
            pass
        try:
            import multiprocessing as _mp
            for _child in _mp.active_children():
                try:
                    _child.terminate()
                except Exception:
                    pass
            time.sleep(0.15)
            for _child in _mp.active_children():
                try:
                    _child.kill()
                except Exception:
                    pass
        except Exception:
            pass
        print(f"[flash-next] fast unload complete (signal {signum}); exiting.", flush=True)
        os._exit(0)

    def _on_signal(signum: int, _frame: Any) -> None:
        if not stop_requested.is_set():
            stop_requested.set()
            print(f"[flash-next] signal {signum} received; fast-unloading...", flush=True)
            threading.Thread(target=_fast_unload_exit, args=(signum,), name="flash-next-fast-unload", daemon=True).start()

    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:
        pass
    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        if not stop_requested.is_set():
            httpd.shutdown()
        serving.scheduler.stop()
        httpd.server_close()
        engine.close()
    return 0


def _run_single_prompt(
    engine: FlashNextEngine,
    prompt_tokens: List[int],
    *,
    max_tokens: int,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    sched = engine.create_scheduler()
    t0 = time.perf_counter()
    handle = sched.submit(
        prompt_tokens,
        SamplingParams(temperature=temperature, max_tokens=max_tokens),
        eos_token_ids=(),  # measure full max_tokens budget in benchmarks
    )
    sched.run_until_idle(max_steps=max(200, max_tokens * 4 + 32))
    wall_s = time.perf_counter() - t0
    st = handle.state
    n_gen = len(st.generated_tokens)
    decode_s = max(1e-6, st.decode_ms / 1000.0)
    prompt_s = max(1e-6, st.prompt_ms / 1000.0)
    return {
        "prompt_tokens": len(prompt_tokens),
        "generated_tokens": n_gen,
        "generated_ids": list(st.generated_tokens),
        "prompt_ms": st.prompt_ms,
        "decode_ms": st.decode_ms,
        "wall_s": wall_s,
        "prompt_tok_s": len(prompt_tokens) / prompt_s,
        "decode_tok_s": n_gen / decode_s if n_gen > 0 else 0.0,
        "drafts_proposed": st.drafts_proposed,
        "drafts_accepted": st.drafts_accepted,
        "accept_rate": (st.drafts_accepted / st.drafts_proposed) if st.drafts_proposed > 0 else 0.0,
        "tok_per_step": (
            n_gen / max(1, sched._total_decode_tokens - st.drafts_accepted)
            if n_gen > 0
            else 0.0
        ),
    }


def _encode_prompt(engine: FlashNextEngine, text: str) -> List[int]:
    if engine.tokenizer is not None:
        toks = engine.tokenizer.encode(text)
        # Clamp to vocab size in scaled mock models
        v = engine.model_cfg.n_vocab
        return [int(t) % v for t in toks]
    v = engine.model_cfg.n_vocab
    return [((ord(ch) * 31 + i) % (v - 4)) + 1 for i, ch in enumerate(text[:128])]


def format_drafter_ab_markdown(rows: List[Dict[str, Any]]) -> str:
    """Format --drafter-ab sweep results as a Markdown comparison table vs Strata P5."""
    base_tps = STRATA_P5_BASELINES["solo_avg"]["tok_s"]
    lines = [
        "| Drafter | VRAM/card (MiB) | Avg Decode (tok/s) | Avg Prompt (tok/s) | Drafts Acc/Prop | Accept Rate | vs Strata P5 (119.7 tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ratio = r["avg_decode_tok_s"] / base_tps if base_tps > 0 else 0.0
        lines.append(
            f"| `{r['drafter']}` | {r['vram_mib_per_card']:.1f} | "
            f"{r['avg_decode_tok_s']:.1f} | {r['avg_prompt_tok_s']:.1f} | "
            f"{r['drafts_accepted']}/{r['drafts_proposed']} | "
            f"{r['accept_rate'] * 100.0:.1f}% | {ratio:.2f}x |"
        )
    return "\n".join(lines)


def cmd_bench(args: argparse.Namespace) -> int:
    engine = _make_engine(args)
    results: Dict[str, Any] = {
        "mode": engine.mode,
        "kv_codec": engine.cfg.kv.codec,
        "use_jit": engine.use_jit,
        "strata_p5_baselines": STRATA_P5_BASELINES,
    }
    try:
        if args.drafter_ab:
            sweep = [d.strip() for d in args.ab_drafters.split(",") if d.strip()]
            ab_rows: List[Dict[str, Any]] = []
            max_tok = min(args.max_tokens, 16) if args.mock else args.max_tokens
            for d_kind in sweep:
                engine.set_drafter(d_kind)  # type: ignore[arg-type]
                prompt_runs: List[Dict[str, Any]] = []
                for item in STANDARD_AB_PROMPTS:
                    ptoks = _encode_prompt(engine, item["prompt"])
                    if args.mock:
                        ptoks = ptoks[:32]
                    run = _run_single_prompt(engine, ptoks, max_tokens=max_tok, temperature=0.0)
                    run["prompt_name"] = item["name"]
                    run["category"] = item["category"]
                    prompt_runs.append(run)
                tot_prop = sum(r["drafts_proposed"] for r in prompt_runs)
                tot_acc = sum(r["drafts_accepted"] for r in prompt_runs)
                avg_dec = sum(r["decode_tok_s"] for r in prompt_runs) / max(1, len(prompt_runs))
                avg_pf = sum(r["prompt_tok_s"] for r in prompt_runs) / max(1, len(prompt_runs))
                ab_rows.append(
                    {
                        "drafter": d_kind,
                        "vram_mib_per_card": engine.drafter.vram_bytes_per_card() / (1024**2),
                        "avg_decode_tok_s": avg_dec,
                        "avg_prompt_tok_s": avg_pf,
                        "drafts_proposed": tot_prop,
                        "drafts_accepted": tot_acc,
                        "accept_rate": (tot_acc / tot_prop) if tot_prop > 0 else 0.0,
                        "prompts": prompt_runs,
                    }
                )
            md = format_drafter_ab_markdown(ab_rows)
            results["drafter_ab"] = ab_rows
            results["markdown"] = md
            print(md)
        else:
            modes = ["solo", "batch4", "prefill6k", "prefill157k"] if args.mode == "all" else [args.mode]
            max_tok = min(args.max_tokens, 16) if args.mock else args.max_tokens
            for m in modes:
                if m == "solo":
                    ptoks = _encode_prompt(engine, STANDARD_AB_PROMPTS[0]["prompt"])
                    if args.mock:
                        ptoks = ptoks[:24]
                    r = _run_single_prompt(engine, ptoks, max_tokens=max_tok, temperature=0.0)
                    results["solo"] = r
                    print(
                        f"[solo] drafter={engine.drafter.name} decode={r['decode_tok_s']:.1f} tok/s "
                        f"(Strata P5 avg={STRATA_P5_BASELINES['solo_avg']['tok_s']:.1f}) | "
                        f"prompt={r['prompt_tok_s']:.1f} tok/s | acc={r['drafts_accepted']}/{r['drafts_proposed']}"
                    )
                elif m == "batch4":
                    sched = engine.create_scheduler()
                    t0 = time.perf_counter()
                    handles = []
                    for i in range(4):
                        p_item = STANDARD_AB_PROMPTS[i % len(STANDARD_AB_PROMPTS)]
                        ptoks = _encode_prompt(engine, p_item["prompt"])
                        if args.mock:
                            ptoks = ptoks[:20]
                        handles.append(
                            sched.submit(ptoks, SamplingParams(temperature=0.0, max_tokens=max_tok), eos_token_ids=())
                        )
                    sched.run_until_idle(max_steps=max(400, max_tok * 8 + 64))
                    wall_s = time.perf_counter() - t0
                    tot_gen = sum(len(h.state.generated_tokens) for h in handles)
                    b_tps = tot_gen / max(1e-6, wall_s)
                    results["batch4"] = {"total_generated": tot_gen, "wall_s": wall_s, "agg_decode_tok_s": b_tps}
                    print(
                        f"[batch4] drafter={engine.drafter.name} agg={b_tps:.1f} tok/s "
                        f"({tot_gen} tok in {wall_s:.3f}s; Strata P5 ref={STRATA_P5_BASELINES['batch4']['tok_s']:.1f})"
                    )
                elif m in ("prefill6k", "prefill157k"):
                    target_len = 6144 if m == "prefill6k" else 157000
                    if args.mock:
                        target_len = 64 if m == "prefill6k" else 128
                    v = engine.model_cfg.n_vocab
                    ptoks = [((i * 17 + 5) % (v - 4)) + 1 for i in range(target_len)]
                    r = _run_single_prompt(engine, ptoks, max_tokens=1, temperature=0.0)
                    results[m] = r
                    ref_key = "prefill_6k" if m == "prefill6k" else "prefill_157k"
                    print(
                        f"[{m}] len={target_len} prompt={r['prompt_tok_s']:.1f} tok/s "
                        f"({r['prompt_ms']:.1f} ms; synthetic IDs, Strata P5 code prompt ref={STRATA_P5_BASELINES[ref_key]['prompt_tok_s']:.1f})"
                    )

        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    finally:
        engine.close()
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    golden_path = args.golden or _default_golden_path()
    with open(golden_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    engine = _make_engine(args)
    all_ok = True
    try:
        print(f"Verifying greedy parity against {golden_path} (mode={engine.mode}, drafter={engine.drafter.name})")
        for case in cases:
            name = case["name"]
            messages = case["messages"]
            prompt_str, _ = render_qwen38_prompt(messages, enable_thinking=True, reasoning_effort="xhigh")
            ptoks = _encode_prompt(engine, prompt_str)
            if args.mock:
                ptoks = ptoks[:24]
            max_tok = min(args.max_tokens, 8) if args.mock else int(args.max_tokens)
            run = _run_single_prompt(engine, ptoks, max_tokens=max_tok, temperature=0.0)
            decoded = engine.tokenizer.decode(run["generated_ids"]) if engine.tokenizer is not None else ""
            expected_prefix = (case.get("reasoning", "") or "") + (case.get("content", "") or "")
            if args.mock:
                matched = len(run["generated_ids"]) == max_tok
                status = "DRY-RUN OK" if matched else "DRY-RUN FAIL"
            else:
                norm_dec = decoded.replace("<think>", "").replace("</think>", "").strip()
                norm_exp = expected_prefix.strip()[: min(64, len(expected_prefix.strip()))]
                matched = bool(norm_exp) and norm_dec.startswith(norm_exp[:32])
                status = "PASS" if matched else "MISMATCH"
            if not matched:
                all_ok = False
            print(
                f"  [{status:10s}] {name:8s} | gen={len(run['generated_ids']):3d} tok | "
                f"decode={run['decode_tok_s']:6.1f} tok/s (Strata={case['timings']['predicted_per_second']:5.1f})"
            )
    finally:
        engine.close()
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# Argument Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m flash_next.cli",
        description="flash-next-tinygrad: Pure TinyGrad 2-GPU TP+EP Qwen3.8-Flash-Next CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- serve ---
    p_serve = sub.add_parser("serve", help="Start OpenAI + Anthropic HTTP/SSE inference server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=7101)
    p_serve.add_argument("--model-id", default="qwen3.8-flash-next-tinygrad")
    p_serve.add_argument("--moe-top-k", type=int, default=10, help="Active routed MoE experts per token (1..32, default 10).")
    p_serve.add_argument("--gdn-dtype", choices=("fp32", "fp16"), default="fp32", help="GDN recurrent state dtype (default: fp32).")
    p_serve.add_argument("--moe-topk-norm-calibration", choices=["none", "token_alpha"], default="none", help="Test-time MoE TopK norm calibration (arXiv:2612.13386 Eq. 4).")
    p_serve.add_argument("--drafter", default="hybrid_dflash2", choices=DRAFTER_CHOICES)
    p_serve.add_argument("--kv-codec", default="k8v4", choices=KV_CODEC_CHOICES)
    p_serve.add_argument("--vram-kv-gib", type=float, default=2.90)
    p_serve.add_argument("--ram-kv-gib", type=float, default=37.0)
    p_serve.add_argument("--spec-k", type=int, default=7)
    p_serve.add_argument("--spec-min-p", type=float, default=0.65)
    p_serve.add_argument("--no-jit", action="store_true")
    p_serve.add_argument("--no-warmup", action="store_true", help="Skip startup JIT warmup on gfx1100")
    p_serve.add_argument("--mock", action="store_true", help="Run CPU-only scaled mock engine (zero GPU touch)")
    p_serve.add_argument("--print-router-toml", action="store_true")
    p_serve.add_argument("--verbose", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    # --- bench ---
    p_bench = sub.add_parser("bench", help="Benchmark decode, batch=4, prefill, and drafter A/B sweeps")
    p_bench.add_argument("--mode", default="solo", choices=("solo", "batch4", "prefill6k", "prefill157k", "all"))
    p_bench.add_argument("--drafter", default="hybrid_dflash2", choices=DRAFTER_CHOICES)
    p_bench.add_argument("--drafter-ab", action="store_true", help="Sweep drafters and output Markdown vs Strata P5")
    p_bench.add_argument("--ab-drafters", default="none,dflash2,mtp,suffix,hybrid_dflash2")
    p_bench.add_argument("--kv-codec", default="k8v4", choices=KV_CODEC_CHOICES)
    p_bench.add_argument("--vram-kv-gib", type=float, default=2.90)
    p_bench.add_argument("--ram-kv-gib", type=float, default=37.0)
    p_bench.add_argument("--spec-k", type=int, default=7)
    p_bench.add_argument("--spec-min-p", type=float, default=0.65)
    p_bench.add_argument("--max-tokens", type=int, default=96)
    p_bench.add_argument("--no-jit", action="store_true")
    p_bench.add_argument("--mock", action="store_true")
    p_bench.add_argument("--json-out", default=None)
    p_bench.set_defaults(func=cmd_bench)

    # --- verify ---
    p_ver = sub.add_parser("verify", help="Check greedy parity against tests/strata_golden_outputs.json")
    p_ver.add_argument("--golden", default=None)
    p_ver.add_argument("--drafter", default="none", choices=DRAFTER_CHOICES)
    p_ver.add_argument("--kv-codec", default="k8v4", choices=KV_CODEC_CHOICES)
    p_ver.add_argument("--vram-kv-gib", type=float, default=2.90)
    p_ver.add_argument("--ram-kv-gib", type=float, default=37.0)
    p_ver.add_argument("--spec-k", type=int, default=7)
    p_ver.add_argument("--spec-min-p", type=float, default=0.65)
    p_ver.add_argument("--max-tokens", type=int, default=96)
    p_ver.add_argument("--no-jit", action="store_true")
    p_ver.add_argument("--mock", action="store_true")
    p_ver.set_defaults(func=cmd_verify)

    # --- info ---
    p_info = sub.add_parser("info", help="Print VRAM/RAM shard plan, topology, drafter budgets, and KV capacity")
    p_info.add_argument("--kv-codec", default="k8v4", choices=KV_CODEC_CHOICES)
    p_info.add_argument("--vram-kv-gib", type=float, default=2.90)
    p_info.add_argument("--ram-kv-gib", type=float, default=37.0)
    p_info.add_argument("--drafter", default="hybrid_dflash2", choices=DRAFTER_CHOICES)
    p_info.add_argument("--tp-size", type=int, default=2, choices=(1, 2))
    p_info.add_argument("--json", action="store_true")
    p_info.set_defaults(func=cmd_info)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

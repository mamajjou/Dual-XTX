#!/usr/bin/env python3
"""Standardized noise-controlled microbenchmark for Dual-XTX (hippo:8000).

Measures:
  - c1 decode tok/s (median of 6 coding/math prompts, temp=0.0)
  - c2 concurrent aggregate decode tok/s (2 simultaneous streams)
  - Cold unique prefill tok/s at 4K, 16K, 32K (prompt_tokens / TTFT)
  - Cached-turn TTFT (32K prefix + ~40 new tokens)
  - Peak per-card VRAM (sysfs) and /metrics snapshot
"""
from __future__ import annotations

import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

URL = "http://127.0.0.1:8000/v1/chat/completions"
METRICS_URL = "http://127.0.0.1:7101/metrics"


def read_vram_gib() -> dict:
    out = {}
    for c in (0, 1):
        p = Path(f"/sys/class/drm/card{c}/device/mem_info_vram_used")
        if p.exists():
            out[f"card{c}"] = round(int(p.read_text().strip()) / (1024**3), 2)
    return out


def fetch_metrics() -> dict:
    try:
        with urllib.request.urlopen(METRICS_URL, timeout=5) as r:
            return json.loads(r.read().decode())
    except Exception:
        return {}


def stream_chat(messages, *, max_tokens: int = 256, temp: float = 0.0, timeout: int = 300) -> dict:
    payload = {
        "model": "qwen3.8-flash-next",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft_ms = None
    usage = None
    out_text = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    if c:
                        out_text.append(c)
    tot_ms = (time.perf_counter() - t0) * 1000.0
    if ttft_ms is None:
        ttft_ms = tot_ms
    u = usage or {}
    pt = int(u.get("prompt_tokens", 0))
    ct = int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ot = int(u.get("completion_tokens", 0))
    dec_s = max(0.001, (tot_ms - ttft_ms) / 1000.0)
    pf_tps = (pt - ct) / max(0.001, ttft_ms / 1000.0) if (pt - ct) > 0 else 0.0
    dec_tps = ot / dec_s if ot > 1 else 0.0
    return {
        "prompt": pt,
        "cached": ct,
        "out": ot,
        "ttft_ms": round(ttft_ms, 1),
        "tot_ms": round(tot_ms, 1),
        "pf_tps": round(pf_tps, 1),
        "dec_tps": round(dec_tps, 1),
        "text": "".join(out_text).strip(),
    }


def make_unique_code_prompt(approx_tokens: int, salt: str) -> str:
    # Each block is ~25 tokens; unique salt prevents Radix cache hits for cold prefill testing
    n_blocks = max(1, approx_tokens // 25)
    lines = [f"# Unique benchmark file salt={salt}"]
    for i in range(n_blocks):
        lines.append(f"def fn_{salt}_{i}(a, b): return ((a * {i + 7}) ^ (b + {i * 3})) & 0xFFFF")
    lines.append(f"What mask is used in fn_{salt}_0? Reply in 5 words.")
    return "\n".join(lines)


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    salt = uuid.uuid4().hex[:6]

    # Wait briefly if server has active traffic? No, caller ensures clean slot.
    # 1. Warmup smoke
    r_smoke = stream_chat([{"role": "user", "content": "Reply with just: OK"}], max_tokens=8)

    # 2. c1 decode (6 prompts -> median tok/s)
    decode_prompts = [
        "Write a concise Python implementation of binary search with type hints and 3 test cases.",
        "Write a concise Python LRU cache using OrderedDict with get/put and complexity notes.",
        "Explain how RDNA3 Wave32 differs from CDNA Wave64 for matrix multiply kernels in 120 words.",
        "Write a Python function to merge overlapping intervals and explain edge cases briefly.",
        "Implement a thread-safe token bucket rate limiter in Python with unit tests.",
        "Write a Python topological sort using Kahn algorithm with cycle detection.",
    ]
    c1_tps_list = []
    c1_outs = []
    for p in decode_prompts:
        r = stream_chat([{"role": "user", "content": f"[{salt}] {p}"}], max_tokens=256, temp=0.0)
        c1_tps_list.append(r["dec_tps"])
        c1_outs.append(r["out"])

    # 3. c2 concurrent decode (2 streams)
    t_c2 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(stream_chat, [{"role": "user", "content": f"[{salt}-c2-{i}] Write a Python quicksort with docstrings and 5 test cases."}], max_tokens=256, temp=0.0)
            for i in range(2)
        ]
        c2_res = [f.result() for f in futs]
    c2_wall = time.perf_counter() - t_c2
    c2_agg_tps = round(sum(r["out"] for r in c2_res) / max(0.001, c2_wall), 1)

    # 4. Cold unique prefill at 4K, 16K, 32K
    pf_results = {}
    last_32k_msgs = None
    last_32k_reply = None
    for target_k in (4, 16, 32):
        txt = make_unique_code_prompt(target_k * 1024, f"{salt}k{target_k}")
        msgs = [{"role": "user", "content": txt}]
        r = stream_chat(msgs, max_tokens=16, temp=0.0)
        pf_results[f"{target_k}K"] = {
            "prompt": r["prompt"],
            "cached": r["cached"],
            "ttft_ms": r["ttft_ms"],
            "pf_tps": r["pf_tps"],
        }
        if target_k == 32:
            last_32k_msgs = msgs
            last_32k_reply = r["text"]

    # 5. Cached turn-2 TTFT on the 32K prompt (exact prefix + ~30 new tokens)
    r_cached = stream_chat(
        [
            last_32k_msgs[0],
            {"role": "assistant", "content": last_32k_reply or "0xFFFF"},
            {"role": "user", "content": "What operator combines the two terms? Reply in 3 words."},
        ],
        max_tokens=16,
        temp=0.0,
    )

    vram = read_vram_gib()
    summary = {
        "label": label,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "c1_decode_median_tps": round(statistics.median(c1_tps_list), 1),
        "c1_decode_all_tps": c1_tps_list,
        "c2_agg_tps": c2_agg_tps,
        "c2_wall_s": round(c2_wall, 2),
        "prefill": pf_results,
        "cached_32k": {
            "prompt": r_cached["prompt"],
            "cached": r_cached["cached"],
            "delta": r_cached["prompt"] - r_cached["cached"],
            "ttft_ms": r_cached["ttft_ms"],
        },
        "vram_gib": vram,
    }
    print(json.dumps(summary, indent=2), flush=True)
    with open("/home/mamajjou/flash-next-tinygrad/experiments/ledger.jsonl", "a") as lf:
        lf.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()

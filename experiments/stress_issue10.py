#!/usr/bin/env python3
"""Issue #10 reproduction, concurrency 1..16 sweep, and adversarial edge-case stress suite."""
from __future__ import annotations

import concurrent.futures
import glob
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

BASE = "http://127.0.0.1:8000"
METRICS_URL = "http://127.0.0.1:7101/metrics"
MODEL = "qwen3.8-flash-next"


def vram_gib() -> Dict[str, float]:
    return {
        p.split("/")[4]: round(int(open(p).read()) / 1024**3, 2)
        for p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))
    }


def get_metrics() -> Dict[str, Any]:
    with urllib.request.urlopen(METRICS_URL, timeout=10) as r:
        return json.loads(r.read())


def stream_chat(
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout: int = 300,
    cancel_after_chunks: Optional[int] = None,
) -> Dict[str, Any]:
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or ""
                    if c or r:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        content_parts.append(c)
                        reasoning_parts.append(r)
                        chunks += 1
                        if cancel_after_chunks is not None and chunks >= cancel_after_chunks:
                            return {"cancelled": True, "chunks": chunks, "dt_s": round(time.perf_counter() - t0, 3)}
        t1 = time.perf_counter()
        ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
        dec_s = max(1e-6, (t1 - first_tok_t)) if first_tok_t is not None else 1e-6
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
        return {
            "ok": True,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "completion_tokens": ct,
            "ttft_s": round(ttft_s, 3),
            "wall_s": round(t1 - t0, 3),
            "eff_pf_tps": round(pt / max(ttft_s, 1e-6), 1),
            "dec_tps": round(max(0, ct - 1) / dec_s, 1) if ct > 1 else 0.0,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": round(time.perf_counter() - t0, 3)}


def make_text(target_chars: int, tag: str) -> str:
    para = (
        f"[{tag}] Modern distributed storage systems balance durability, tail latency, and compaction "
        f"throughput using log-structured merge trees, bloom filters, tiered block caches, and quorum replication. "
    )
    reps = max(1, (target_chars // len(para)) + 1)
    return (para * reps)[:target_chars]


def suite_a_short_prefill() -> List[Dict[str, Any]]:
    print("\n=== SUITE A: Short-Prompt Cold Prefill Panel (Issue #10 Table 3) ===", flush=True)
    specs = [
        ("short_95t", 220),
        ("short_110t", 300),
        ("short_199t", 750),
        ("med_458t", 2100),
        ("med_564t", 2650),
        ("med_723t", 3500),
        ("long_1408t", 7000),
        ("long_2048t", 10400),
    ]
    rows = []
    for name, n_chars in specs:
        txt = make_text(n_chars, f"SA_{name}_{time.time_ns()}")
        res = stream_chat(
            [{"role": "user", "content": f"Summarize in one sentence:\n\n{txt}"}],
            max_tokens=256,
            temperature=0.0,
        )
        row = {
            "name": name,
            "ok": res.get("ok"),
            "pt": res.get("prompt_tokens"),
            "cached": res.get("cached_tokens"),
            "ct": res.get("completion_tokens"),
            "ttft_ms": round(res.get("ttft_s", 0) * 1000, 1),
            "eff_pf_tps": res.get("eff_pf_tps"),
            "dec_tps": res.get("dec_tps"),
            "finish": res.get("finish_reason"),
            "err": res.get("error"),
        }
        rows.append(row)
        print(
            f"  {name:11s}: ok={row['ok']} pt={row['pt']} cached={row['cached']} "
            f"ttft={row['ttft_ms']:6.1f}ms ({row['eff_pf_tps']:6.1f} pf t/s) | "
            f"ct={row['ct']} ({row['dec_tps']:5.1f} dec t/s) finish={row['finish']} err={row['err']}",
            flush=True,
        )
    print("  VRAM after Suite A:", vram_gib(), flush=True)
    return rows


def suite_b_long_and_post256k() -> List[Dict[str, Any]]:
    print("\n=== SUITE B: Long Prompts (Issue #10 Bug #1) + Post-256K Growth Repro ===", flush=True)
    specs = [
        ("speech_10747c", 10747, "COBALT-10K"),
        ("essay_52960c", 52960, "COBALT-52K"),
        ("essay_74478c", 74478, "COBALT-74K"),
        ("essay_147172c", 147172, "COBALT-147K"),
        ("mega_145Kt_256Kgrow", 720000, "REACTOR-256K-OK"),
        ("post256k_2500t", 11500, "POST256K-SMALL"),
        ("post256k_30Kt", 145000, "POST256K-LARGE"),
    ]
    rows = []
    for name, n_chars, needle in specs:
        half = n_chars // 2
        doc = (
            make_text(half, f"SB1_{name}_{time.time_ns()}")
            + f"\nIMPORTANT CODEWORD: {needle}\n"
            + make_text(half, f"SB2_{name}_{time.time_ns()}")
        )
        res = stream_chat(
            [{"role": "user", "content": f"Read the text and reply with ONLY the IMPORTANT CODEWORD.\n\n{doc}\n\nCodeword:"}],
            max_tokens=128,
            temperature=0.0,
            timeout=360,
        )
        found = needle in ((res.get("content") or "") + (res.get("reasoning") or ""))
        row = {
            "name": name,
            "ok": res.get("ok"),
            "pt": res.get("prompt_tokens"),
            "ttft_s": res.get("ttft_s"),
            "eff_pf_tps": res.get("eff_pf_tps"),
            "dec_tps": res.get("dec_tps"),
            "needle_found": found,
            "vram": vram_gib(),
            "err": res.get("error"),
        }
        rows.append(row)
        print(
            f"  {name:20s}: ok={row['ok']} pt={row['pt']} ttft={row['ttft_s']}s "
            f"({row['eff_pf_tps']} t/s) needle={found} vram={row['vram']} err={row['err']}",
            flush=True,
        )
    return rows


def suite_d_adversarial() -> Dict[str, Any]:
    print("\n=== SUITE D: Adversarial Edge-Case Torture Suite ===", flush=True)
    out: Dict[str, Any] = {}

    # D1: Page-boundary & unaligned-tail gauntlet
    print("  [D1] Page-boundary & unaligned-tail gauntlet (21 exact lengths)...", flush=True)
    d1_fails = []
    for words in [1, 2, 3, 5, 7, 8, 12, 16, 20, 28, 32, 36, 48, 55, 58, 60, 62, 64, 120, 250, 505]:
        body = " ".join(f"w{i}" for i in range(words))
        res = stream_chat(
            [{"role": "user", "content": f"Count words loosely and reply OK: {body}"}],
            max_tokens=32,
            temperature=0.0,
        )
        if not res.get("ok"):
            d1_fails.append((words, res.get("error")))
    out["d1_boundary_fails"] = d1_fails
    print(f"  [D1] done: fails={len(d1_fails)} {d1_fails}", flush=True)

    # D2: Mid-stream client disconnects/cancellations (4 concurrent killed mid-decode)
    print("  [D2] Mid-stream client disconnects (4 concurrent)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                stream_chat,
                [{"role": "user", "content": f"Write a long essay about sorting algorithms variant {i}."}],
                max_tokens=512,
                temperature=0.0,
                cancel_after_chunks=5,
            )
            for i in range(4)
        ]
        d2_res = [f.result() for f in futs]
    d2_probe = stream_chat(
        [{"role": "user", "content": "What is 17 * 19? Reply with just the number."}],
        max_tokens=128,
        temperature=0.0,
    )
    out["d2_cancel_probe_ok"] = bool(
        d2_probe.get("ok") and "323" in (d2_probe.get("content", "") + d2_probe.get("reasoning", ""))
    )
    print(f"  [D2] done: cancelled={len(d2_res)}, post-cancel probe ok={out['d2_cancel_probe_ok']} content={d2_probe.get('content', '')!r}", flush=True)

    # D3: Mixed long (25Kt) + 4 concurrent short requests racing simultaneously!
    print("  [D3] Mixed storm (1x 25Kt long + 4x short concurrent)...", flush=True)
    long_doc = make_text(115000, f"D3LONG_{time.time_ns()}") + "\nSECRET_TAG: ALPHA-772\n"
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        f_long = ex.submit(
            stream_chat,
            [{"role": "user", "content": f"Reply with ONLY the SECRET_TAG.\n\n{long_doc}"}],
            max_tokens=128,
            temperature=0.0,
        )
        time.sleep(0.3)
        f_shorts = [
            ex.submit(
                stream_chat,
                [{"role": "user", "content": f"Write a 5-line Python function to compute factorial variant {i}."}],
                max_tokens=256,
                temperature=0.0,
            )
            for i in range(4)
        ]
        r_long = f_long.result()
        r_shorts = [f.result() for f in f_shorts]
    out["d3_long_ok"] = bool(
        r_long.get("ok") and "ALPHA-772" in (r_long.get("content", "") + r_long.get("reasoning", ""))
    )
    out["d3_shorts_ok"] = sum(1 for r in r_shorts if r.get("ok"))
    print(f"  [D3] done: long_ok={out['d3_long_ok']} (pt={r_long.get('prompt_tokens')}, ttft={r_long.get('ttft_s')}s), shorts_ok={out['d3_shorts_ok']}/4", flush=True)

    # D4: Invalid image URI -> verify ElasticVisionManager does NOT leak VRAM or cripple KV pool!
    print("  [D4] Malformed image request -> verify ElasticVision rollback & zero VRAM leak...", flush=True)
    v_before = vram_gib()
    bad_img = stream_chat(
        [{"role": "user", "content": [{"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,NOTVALIDBASE64!!!"}}]}],
        max_tokens=32,
        temperature=0.0,
    )
    m_after = get_metrics()
    v_after = vram_gib()
    out["d4_vision_loaded"] = m_after["vision"]["loaded"]
    out["d4_vision_borrowed"] = m_after["vision"]["borrowed_vram_bytes"]
    out["d4_vram_before"] = v_before
    out["d4_vram_after"] = v_after
    print(f"  [D4] done: bad_img_ok={bad_img.get('ok')} vision.loaded={out['d4_vision_loaded']} borrowed={out['d4_vision_borrowed']} vram={v_before}->{v_after}", flush=True)
    return out


def suite_c_concurrency_sweep(levels: List[int]) -> List[Dict[str, Any]]:
    print(f"\n=== SUITE C: Issue #10 16-Request Pygame Coding Panel (Concurrency {levels}) ===", flush=True)
    variants = [
        "classic grid Snake with growing tail and apple spawning",
        "two-player local Snake with WASD and Arrow controls",
        "Snake with wrap-around screen edges and speed ramp",
        "Snake with static wall obstacles generated per level",
        "Snake with bonus golden fruit giving temporary double points",
        "Snake with poison berries that shrink the tail by one",
        "Snake with pause menu, restart key, and high score tracking",
        "Snake with rainbow gradient body segments and grid toggle",
        "Snake with teleporting portal pairs on opposite sides",
        "Snake with shrinking arena border every 5 apples eaten",
        "Snake with dash boost on Spacebar consuming 1 segment",
        "Snake with moving food that shifts one tile every 4 moves",
        "Snake with timed frenzy mode spawning 3 apples at once",
        "Snake with obstacle bombs that flash before detonating",
        "Snake with AI autopilot toggle using greedy Manhattan moves",
        "Snake with lives counter (3 lives) and brief invincibility",
    ]
    summary = []
    for conc in levels:
        t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            futs = []
            for idx, var in enumerate(variants):
                prompt = (
                    f"[Run c={conc} #{idx+1}] Write a complete, self-contained, concise Python Pygame script "
                    f"implementing {var}. Put the complete script inside one ```python code fence. Keep reasoning very brief."
                )
                futs.append(
                    ex.submit(
                        stream_chat,
                        [{"role": "user", "content": prompt}],
                        max_tokens=3072,
                        temperature=0.0,
                        timeout=420,
                    )
                )
            for f in futs:
                results.append(f.result())
        wall = time.perf_counter() - t0
        ok_n = sum(1 for r in results if r.get("ok"))
        stop_n = sum(1 for r in results if r.get("finish_reason") == "stop")
        code_n = sum(1 for r in results if "```python" in (r.get("content") or "") and "pygame" in (r.get("content") or "").lower())
        tot_ct = sum(int(r.get("completion_tokens", 0)) for r in results if r.get("ok"))
        ttfts = sorted(r.get("ttft_s", 0.0) for r in results if r.get("ok"))
        p50_ttft = ttfts[len(ttfts) // 2] if ttfts else 0.0
        p95_ttft = ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else 0.0
        errs = [r.get("error") for r in results if not r.get("ok")]
        row = {
            "concurrency": conc,
            "ok": f"{ok_n}/16",
            "finish_stop": f"{stop_n}/16",
            "valid_pygame_code": f"{code_n}/16",
            "total_comp_tokens": tot_ct,
            "wall_s": round(wall, 2),
            "agg_tok_s": round(tot_ct / max(wall, 1e-6), 1),
            "ttft_p50_s": round(p50_ttft, 3),
            "ttft_p95_s": round(p95_ttft, 3),
            "vram": vram_gib(),
            "errors": errs[:3],
        }
        summary.append(row)
        print(
            f"  c={conc:2d}: ok={row['ok']} stop={row['finish_stop']} code={row['valid_pygame_code']} "
            f"toks={tot_ct:5d} wall={row['wall_s']:6.2f}s agg={row['agg_tok_s']:5.1f} tok/s "
            f"ttft_p50={row['ttft_p50_s']:.2f}s p95={row['ttft_p95_s']:.2f}s vram={row['vram']} errs={row['errors']}",
            flush=True,
        )
    return summary


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "abd"
    report: Dict[str, Any] = {"mode": mode, "start_vram": vram_gib()}
    if "a" in mode:
        report["suite_a"] = suite_a_short_prefill()
    if "b" in mode:
        report["suite_b"] = suite_b_long_and_post256k()
    if "d" in mode:
        report["suite_d"] = suite_d_adversarial()
    if "c" in mode:
        lvls = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 4, 8, 16]
        report["suite_c"] = suite_c_concurrency_sweep(lvls)
    report["end_vram"] = vram_gib()
    report["end_metrics"] = get_metrics()
    out_path = f"/home/mamajjou/flash-next-tinygrad/experiments/stress_report_{mode}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full report to {out_path}", flush=True)

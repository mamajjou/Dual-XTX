"""Reproduce the original Strata P5 long-context HTTP workload on hippo."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.request


def make_prompt(n_blocks, seed=0):
    lines = []
    for i in range(n_blocks):
        lines.append(
            f"// Module {seed}_{i}: async scheduler pipeline stage {(i*7)%19} with ring buffer depth {16 + (i%5)*8}.\n"
            f"def compute_stage_{seed}_{i}(rows, weights, scale={0.125 + (i%9)*0.03125:.5f}):\n"
            f"    acc = sum((r * w) * scale for r, w in zip(rows, weights))\n"
            f"    return acc / max(1, len(rows)) + {(i*13)%97}\n"
        )
    return "".join(lines)


def chat(port, prompt, limit):
    body = {"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": limit, "temperature": 0.0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def bench_decode(port):
    def generate(i):
        prompt = f"Test {i}. Write a Python implementation of binary search with detailed comments."
        return chat(port, prompt, 128)["usage"]["completion_tokens"]

    for count in (1, 4, 1, 4):
        start = time.monotonic()
        with ThreadPoolExecutor(count) as pool:
            tokens = sum(pool.map(generate, range(count)))
        print("batch", count, tokens / (time.monotonic() - start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7101)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--decode", action="store_true", help="measure aggregate HTTP completion tokens per wall second")
    mode.add_argument("--large", action="store_true", help="298314 instead of 156919 tokens")
    args = parser.parse_args()
    if args.decode:
        bench_decode(args.port)
        raise SystemExit(0)
    blocks, seed, stage, expected = (3400, 3, 1999, 298314) if args.large else (1800, 2, 777, 156919)
    prompt = make_prompt(blocks, seed) + (
        f"\nWhat is the exact scale parameter of compute_stage_{seed}_{stage}? Answer with only the number."
    )
    start = time.monotonic()
    result = chat(args.port, prompt, 32)
    timings = result["timings"]
    print(json.dumps(dict(wall_s=time.monotonic()-start, timings=timings, message=result["choices"][0]["message"])))
    if timings["cache_n"] or timings["prompt_n"] != expected:
        raise SystemExit("Invalid comparison. Use a fresh server and the hippo chat template.")

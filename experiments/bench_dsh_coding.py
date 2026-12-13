#!/usr/bin/env python3
"""Standardized DeepSeek Harness (`dsh headless`) coding wall-time benchmark.

Runs 3 realistic coding tasks against http://hippo:8000/v1 using the real `dsh`
harness (system prompt, tools, multi-turn editing, and parallel subagents) in a
fresh temporary workspace, then independently runs unittest to verify correctness.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PATCH_PATH = "/Users/mamajjou/.dsh/profiles/web/cordis.patch.yml"


def setup_workspace(root: Path) -> None:
    # Task 1: Buggy token bucket rate limiter (refill math + burst cap + monotonic clock)
    (root / "rate_limiter.py").write_text(
        '''"""Token bucket rate limiter."""
import time


class TokenBucket:
    def __init__(self, rate: float, capacity: float, clock=time.monotonic):
        self.rate = rate
        self.capacity = capacity
        self.clock = clock
        self.tokens = capacity
        self.last = clock()

    def allow(self, cost: float = 1.0) -> bool:
        now = self.clock()
        elapsed = now - self.last
        # BUG 1: forgets to cap tokens at capacity
        # BUG 2: updates self.last even if elapsed < 0, and deducts even when tokens < cost
        self.tokens = self.tokens + elapsed * self.rate
        self.last = now
        if self.tokens > cost:  # BUG 3: should be >=
            self.tokens -= cost
            return True
        return False
'''
    )
    (root / "test_rate_limiter.py").write_text(
        '''import unittest
from rate_limiter import TokenBucket


class FakeClock:
    def __init__(self):
        self.t = 100.0
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt


class TestTokenBucket(unittest.TestCase):
    def test_exact_boundary_and_cap(self):
        clk = FakeClock()
        tb = TokenBucket(rate=2.0, capacity=5.0, clock=clk)
        clk.advance(10.0)
        self.assertTrue(tb.allow(5.0))
        self.assertFalse(tb.allow(0.1))

    def test_refill_and_zero_cost(self):
        clk = FakeClock()
        tb = TokenBucket(rate=4.0, capacity=4.0, clock=clk)
        self.assertTrue(tb.allow(4.0))
        clk.advance(0.5)
        self.assertTrue(tb.allow(2.0))
        self.assertFalse(tb.allow(0.1))
        self.assertTrue(tb.allow(0.0))

    def test_negative_clock_jump_safe(self):
        clk = FakeClock()
        tb = TokenBucket(rate=2.0, capacity=4.0, clock=clk)
        self.assertTrue(tb.allow(2.0))
        clk.advance(-5.0)
        self.assertTrue(tb.allow(2.0))


if __name__ == "__main__":
    unittest.main()
'''
    )

    # Task 2: Hybrid LRU+LFU page cache with refcount pinning (needs implementation)
    (root / "page_cache.py").write_text(
        '''"""Hybrid LRU/LFU page cache with pinning (stub to implement)."""
from typing import Optional


class PageCache:
    """Fixed-capacity page cache.
    Requirements:
      - put(page_id, data): inserts or updates page; if full, evicts unpinned victim
        with lowest (refcount > 1, hit_count, last_access_tick). Raises MemoryError if all pinned.
      - get(page_id): returns data or None; increments hit_count and updates last_access_tick.
      - pin(page_id) / unpin(page_id): pin count prevents eviction while > 0.
      - retain(page_id) / release(page_id): refcount tracks shared prefix owners (starts at 1 on put).
    """
    def __init__(self, capacity: int):
        self.capacity = capacity

    def put(self, page_id: int, data: bytes) -> None:
        raise NotImplementedError

    def get(self, page_id: int) -> Optional[bytes]:
        raise NotImplementedError

    def pin(self, page_id: int) -> None:
        raise NotImplementedError

    def unpin(self, page_id: int) -> None:
        raise NotImplementedError

    def retain(self, page_id: int) -> None:
        raise NotImplementedError

    def release(self, page_id: int) -> None:
        raise NotImplementedError
'''
    )
    (root / "test_page_cache.py").write_text(
        '''import unittest
from page_cache import PageCache


class TestPageCache(unittest.TestCase):
    def test_pinned_never_evicted(self):
        c = PageCache(2)
        c.put(1, b"a")
        c.pin(1)
        c.put(2, b"b")
        c.put(3, b"c")
        self.assertEqual(c.get(1), b"a")
        self.assertIsNone(c.get(2))
        self.assertEqual(c.get(3), b"c")

    def test_shared_and_hot_preferred(self):
        c = PageCache(2)
        c.put(1, b"sys")
        c.retain(1)  # refcount=2 (shared prefix)
        c.put(2, b"priv")
        c.get(2)
        c.put(3, b"new")
        self.assertEqual(c.get(1), b"sys")
        self.assertIsNone(c.get(2))

    def test_all_pinned_raises(self):
        c = PageCache(1)
        c.put(1, b"x")
        c.pin(1)
        with self.assertRaises(MemoryError):
            c.put(2, b"y")
        c.unpin(1)
        c.put(2, b"y")
        self.assertEqual(c.get(2), b"y")


if __name__ == "__main__":
    unittest.main()
'''
    )

    # Task 3: Two small modules for parallel subagent test-writing
    (root / "ring_buf.py").write_text(
        '''class RingBuffer:
    def __init__(self, cap: int):
        if cap <= 0:
            raise ValueError("cap must be > 0")
        self._buf = [None] * cap
        self._cap = cap
        self._head = 0
        self._size = 0

    def push(self, item) -> None:
        idx = (self._head + self._size) % self._cap
        if self._size == self._cap:
            self._buf[self._head] = item
            self._head = (self._head + 1) % self._cap
        else:
            self._buf[idx] = item
            self._size += 1

    def pop(self):
        if self._size == 0:
            raise IndexError("empty")
        item = self._buf[self._head]
        self._buf[self._head] = None
        self._head = (self._head + 1) % self._cap
        self._size -= 1
        return item

    def __len__(self) -> int:
        return self._size
'''
    )
    (root / "prefix_trie.py").write_text(
        '''class PrefixTrie:
    def __init__(self):
        self._root = {}

    def insert(self, tokens, value) -> None:
        node = self._root
        for t in tokens:
            node = node.setdefault(t, {})
        node["_val"] = value

    def longest_match(self, tokens):
        node = self._root
        best = (0, None)
        for i, t in enumerate(tokens, 1):
            if t not in node:
                break
            node = node[t]
            if "_val" in node:
                best = (i, node["_val"])
        return best
'''
    )


def run_dsh_task(cwd: Path, prompt: str, timeout: int = 300) -> tuple[float, int, str]:
    env = os.environ.copy()
    env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + env.get("PATH", "")
    env["HIPPO_API_KEY"] = "local"
    cmd = ["npx", "-y", "@deepseek-ai/dsh", "headless", "--patch", PATCH_PATH, prompt]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout)
    dt = time.perf_counter() - t0
    return dt, proc.returncode, (proc.stdout + "\n" + proc.stderr)[-800:]


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "dsh_baseline"
    tmp = Path(tempfile.mkdtemp(prefix="dsh_bench_"))
    try:
        setup_workspace(tmp)
        tasks = [
            (
                "T1_bugfix_rate_limiter",
                "Inspect rate_limiter.py and test_rate_limiter.py, fix all bugs in rate_limiter.py, and run `python3 -m unittest test_rate_limiter.py` to confirm all tests pass. Be concise.",
                ["python3", "-m", "unittest", "test_rate_limiter.py"],
            ),
            (
                "T2_implement_page_cache",
                "Read page_cache.py and test_page_cache.py, implement PageCache in page_cache.py to satisfy all requirements, and run `python3 -m unittest test_page_cache.py` to verify all tests pass. Be concise.",
                ["python3", "-m", "unittest", "test_page_cache.py"],
            ),
            (
                "T3_parallel_subagents_tests",
                "Spawn 2 parallel subagents: Subagent A writes comprehensive unittest tests in test_ring_buf.py for ring_buf.py; Subagent B writes comprehensive unittest tests in test_prefix_trie.py for prefix_trie.py. Wait for both, then run `python3 -m unittest test_ring_buf.py test_prefix_trie.py` and report pass/fail concisely.",
                ["python3", "-m", "unittest", "test_ring_buf.py", "test_prefix_trie.py"],
            ),
        ]
        results = []
        tot_wall = 0.0
        for name, prompt, verify_cmd in tasks:
            dt, rc, tail = run_dsh_task(tmp, prompt)
            v = subprocess.run(verify_cmd, cwd=str(tmp), capture_output=True, text=True)
            ok = (v.returncode == 0)
            tot_wall += dt
            row = {"task": name, "wall_s": round(dt, 2), "dsh_rc": rc, "tests_pass": ok}
            results.append(row)
            print(f"[{label}] {name}: wall={dt:.2f}s tests_pass={ok}", flush=True)
        out = {"label": label, "total_wall_s": round(tot_wall, 2), "passed": sum(1 for r in results if r["tests_pass"]), "total": len(results), "tasks": results}
        print(json.dumps(out, indent=2), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

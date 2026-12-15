"""Measure steady singleton and fused B=4 greedy steps, plus a batch-to-solo transition."""
import hashlib
import json
import os
import statistics
import time

import numpy as np

from flash_next.config import EngineConfig
from flash_next.engine import FlashNextEngine
from flash_next.scheduler import SamplingParams


def main():
    os.environ["FLASH_NEXT_ENABLE_BATCHED_DECODE"] = "1"
    cfg = EngineConfig(moe_top_k=14, moe_topk_norm_calibration="token_alpha")
    cfg.kv.vram_kv_gib_per_card = 1.25
    cfg.kv.ram_kv_gib = 8.0
    cfg.kv.gdn_state_dtype = "fp16"
    cfg.kv.min_checkpoint_tokens = 512
    cfg.drafter.kind = "none"
    engine = FlashNextEngine.from_config(cfg, use_jit=True)
    try:
        for batch in (1, 4):
            scheduler = engine.create_scheduler()
            handles = []
            for i in range(batch):
                messages = [{"role": "user", "content": f"Exercise {i}. Explain binary search with Python code and examples."}]
                tokens = engine.tokenizer.encode(engine.tokenizer.apply_chat_template(messages, add_generation_prompt=True))
                handles.append(scheduler.submit(tokens, SamplingParams(max_tokens=96 if i == 0 else 80, temperature=0.0),
                                                eos_token_ids=()))
            times = []
            while scheduler.has_pending_work():
                start = time.perf_counter()
                step = scheduler.step()
                elapsed = time.perf_counter() - start
                if not step.did_prefill and len(step.decode_seq_ids) == batch and not step.completed_req_ids:
                    times.append(elapsed)
            outputs = [h.state.generated_tokens for h in handles]
            assert all(h.state.status == "done" for h in handles) and engine._watchdog_errors == 0
            assert len(times) > 32
            steady = times[8:]
            print(json.dumps(dict(batch=batch, steps=len(steady), median_ms=statistics.median(steady)*1000,
                                  tokens_per_second=batch*len(steady)/sum(steady),
                                  hashes=[hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest() for ids in outputs],
                                  ids=outputs)), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()

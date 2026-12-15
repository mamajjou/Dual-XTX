"""Compare exact QSA selection, including JIT replay, for hippo prefill shapes."""
import os
import time

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes
from flash_next.kernels.qsa_kernels import qsa_indexer_bf16_wmma_topk


def compare(rows, capacity, end, ties=False):
    rng = np.random.default_rng(42)
    dev = "AMD:0"
    def bf(shape):
        arr = rng.standard_normal(shape, dtype=np.float32)
        if ties:
            arr.fill(0)
        return Tensor(arr, device=dev).cast(dtypes.bfloat16).realize()

    args = (bf((capacity, 128)), bf((rows, 4, 128)),
            Tensor(rng.standard_normal(128, dtype=np.float32), device=dev).realize(),
            Tensor(np.arange(end - rows, end, dtype=np.int32), device=dev).realize(),
            Tensor([(end + 3) // 4], device=dev, dtype=dtypes.int32).realize())
    for enabled in ("0", "1"):
        os.environ["FLASH_NEXT_TILED_QSA"] = enabled
        @TinyJit
        def select(*inputs):
            out = qsa_indexer_bf16_wmma_topk(*inputs, max_blocks=capacity)
            out[0].realize(*out[1:])
            return out
        timings = []
        for iteration in range(6):
            start = time.perf_counter()
            out = select(*args)
            Device[dev].synchronize()
            timings.append(1000 * (time.perf_counter() - start))
            if iteration in (0, 5):
                actual = [t.numpy().copy() for t in out]
                if enabled == "0" and iteration == 0:
                    expected = actual
                for a, b in zip(actual, expected):
                    np.testing.assert_array_equal(a, b)
        print(rows, capacity, end, ties, "tiled", enabled, "ms", round(np.median(timings[2:]), 3), flush=True)


if __name__ == "__main__":
    for end in (4096, 32768, 128000, 156919):
        compare(2048, 32770 if end <= 131072 else 65538, end)
    compare(512, 65538, 16383, True)

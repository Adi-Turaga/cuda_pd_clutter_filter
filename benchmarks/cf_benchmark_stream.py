from time import perf_counter

import numpy as np

from benchmarks.benchmark_power_doppler import make_matrix, run_numpy
from clutter_filter_stream import StreamingClutterFilter

PIXELS, FRAMES, TISSUE, NOISE = 498 * 389, 200, 6, 10
SLOTS = 3
ENSEMBLES = 60  # keep this a multiple of SLOTS


def run(ctx, count, in_flight, expected):
    outputs = []
    start = perf_counter()
    for _ in range(in_flight):
        ctx.submit()
    for i in range(count):
        outputs.append(ctx.collect())
        if i + in_flight < count:
            ctx.submit()
    elapsed = perf_counter() - start
    # Checked after timing.
    for i, pd in enumerate(outputs):
        assert np.allclose(pd, expected[i % SLOTS], rtol=1e-3, atol=1e-3), f"mismatch at {i}"
    return 1000 * elapsed / count


ctx = StreamingClutterFilter(PIXELS, FRAMES, TISSUE, NOISE, SLOTS)
try:
    expected = []
    # Fill each pinned slot once, as if acquisition wrote there directly.
    for slot in range(SLOTS):
        A = make_matrix(PIXELS, FRAMES, 42, slot + 1)
        expected.append(run_numpy(A, TISSUE, NOISE)[0])
        np.copyto(ctx.next_buffer(), A)
        ctx.submit()
        ctx.collect()

    run(ctx, 2 * SLOTS, SLOTS, expected)  # warm-up
    serial = run(ctx, ENSEMBLES, 1, expected)
    piped = run(ctx, ENSEMBLES, SLOTS, expected)
    print(f"One in flight:  {serial:.3f} ms per ensemble")
    print(f"{SLOTS} in flight:    {piped:.3f} ms per ensemble")
    print(f"Throughput gain: {serial / piped:.2f}x")
finally:
    ctx.destroy()
import argparse
from functools import partial
from time import perf_counter

import numpy as np


def make_matrix(pixels, frames, seed, index):
    """Regenerate the same column-major complex64 matrix for each backend."""
    rng = np.random.default_rng([seed, index])
    A = np.empty((pixels, frames), dtype=np.complex64, order="F")
    # Fill interleaved real and imaginary components without another full array.
    rng.standard_normal(dtype=np.float32, out=A.ravel(order="F").view(np.float32))
    return A


def run_numpy(A, tissue_modes, noise_modes):
    start = perf_counter()
    gram = A.conj().T @ A
    gram_done = perf_counter()

    _, vectors = np.linalg.eigh(gram, UPLO="L")
    eig_done = perf_counter()

    V_kept = vectors[:, noise_modes:A.shape[1] - tissue_modes]
    D = A @ V_kept
    pd = np.einsum("ij,ij->i", D.real, D.real)
    pd += np.einsum("ij,ij->i", D.imag, D.imag)
    end = perf_counter()

    return pd, (gram_done - start, eig_done - gram_done, end - eig_done, end - start)


def run_cuda(ctx, A, tissue_modes, noise_modes):
    start = perf_counter()
    ctx.init(A)
    upload_done = perf_counter()

    ctx.process()
    process_done = perf_counter()

    pd = ctx.filter(tissue_modes=tissue_modes, noise_modes=noise_modes)
    end = perf_counter()

    return pd, (upload_done - start, process_done - upload_done,
                end - process_done, end - start)


def run_cuda_pinned(pinned, copy_times, ctx, A, tissue_modes, noise_modes):
    # Staging is kept out of the stage times (as if acquisition wrote into pinned
    # memory directly), but recorded so that its cost stays visible.
    start = perf_counter()
    np.copyto(pinned, A)
    copy_times.append(perf_counter() - start)
    return run_cuda(ctx, pinned, tissue_modes, noise_modes)


def run_cupy(cp, A, tissue_modes, noise_modes):
    from cupyx import errstate

    stream = cp.cuda.get_current_stream()
    start = perf_counter()
    A_device = cp.asarray(A, order="F")
    stream.synchronize()
    upload_done = perf_counter()

    gram = A_device.conj().T @ A_device
    with errstate(linalg="raise"):
        _, vectors = cp.linalg.eigh(gram, UPLO="L")
    stream.synchronize()
    process_done = perf_counter()

    V_kept = vectors[:, noise_modes:A.shape[1] - tissue_modes]
    D = A_device @ V_kept
    power = cp.einsum("ij,ij->i", D.real, D.real)
    power += cp.einsum("ij,ij->i", D.imag, D.imag)
    pd = cp.asnumpy(power)
    stream.synchronize()
    end = perf_counter()

    return pd, (upload_done - start, process_done - upload_done,
                end - process_done, end - start)


def print_times(label, times):
    print(f"{label:>14} " + " ".join(f"{1000 * seconds:>12.3f}" for seconds in times),
          flush=True)


def compare(cpu, gpu, rtol, atol):
    # Accumulate the error norms in double; the outputs being compared are float32.
    cpu = cpu.astype(np.float64)
    gpu = gpu.astype(np.float64)
    error = gpu - cpu
    cpu_norm = np.linalg.norm(cpu)
    relative_l2 = np.linalg.norm(error) / cpu_norm if cpu_norm else np.linalg.norm(error)
    max_abs = np.max(np.abs(error))
    return max_abs, relative_l2, np.allclose(gpu, cpu, rtol=rtol, atol=atol)


def benchmark_gpu(label, run, make_input, modes, cpu_outputs, cpu_times, rtol, atol):
    times_by_matrix = []
    all_match = True

    print(f"\n{label}", flush=True)
    run(make_input(0), *modes)
    print(f"{'Matrix':>14} {'Init+H2D':>12} {'Gram+Eigh':>12} "
          f"{'Filter+D2H':>12} {'Total':>12}")
    for index, (cpu, cpu_time) in enumerate(zip(cpu_outputs, cpu_times), start=1):
        gpu, times = run(make_input(index), *modes)
        times_by_matrix.append(times)
        print_times(index, times)

        max_abs, relative_l2, matches = compare(cpu, gpu, rtol, atol)
        all_match &= matches
        print(f"        Speedup {cpu_time[-1] / times[-1]:.2f}× | "
              f"max abs error {max_abs:.3e} | relative L2 error {relative_l2:.3e} | "
              f"{'PASS' if matches else 'FAIL'}")
        sample = ", ".join(f"{c:.10g} / {g:.10g}" for c, g in zip(cpu[:3], gpu[:3]))
        print(f"        First pixels (NumPy / {label})  {sample}", flush=True)

    return np.median(times_by_matrix, axis=0), all_match


def benchmark_stream(ctx, make_input, cpu_outputs, slots, count, rtol, atol):
    expected = cpu_outputs[:slots]
    # Populate each pinned slot once, as if acquisition wrote there directly.
    for slot in range(slots):
        np.copyto(ctx.next_buffer(), make_input(slot + 1))
        ctx.submit()
        ctx.collect()

    def run(in_flight, count):
        outputs = []
        start = perf_counter()
        for _ in range(in_flight):
            ctx.submit()
        for i in range(count):
            outputs.append(ctx.collect())
            if i + in_flight < count:
                ctx.submit()
        elapsed = perf_counter() - start
        all_match = True
        max_abs_error = 0.0
        max_l2_error = 0.0
        for i, pd in enumerate(outputs):
            max_abs, relative_l2, matches = compare(expected[i % slots], pd, rtol, atol)
            all_match &= matches
            max_abs_error = max(max_abs_error, max_abs)
            max_l2_error = max(max_l2_error, relative_l2)
        return elapsed / count, all_match, max_abs_error, max_l2_error

    run(slots, 2 * slots)
    serial, serial_match, serial_abs, serial_l2 = run(1, count)
    piped, piped_match, piped_abs, piped_l2 = run(slots, count)

    print(f"\nCUDA Streams ({slots} slots, {count} ensembles)")
    print(f"One in flight:  {1000 * serial:.3f} ms per ensemble")
    print(f"{slots} in flight:    {1000 * piped:.3f} ms per ensemble")
    print(f"Throughput gain: {serial / piped:.2f}×")
    print(f"Max abs error: {piped_abs:.3e}")
    print(f"Max relative L2 error: {piped_l2:.3e}")
    print(f"Numerical comparison: {'PASS' if serial_match and piped_match else 'FAIL'}")
    return serial, piped, serial_match and piped_match


def main():
    parser = argparse.ArgumentParser(description="Benchmark single-precision NumPy, CuPy, and CUDA C++ power Doppler.")
    parser.add_argument("--pixels", type=int, default=498 * 389)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--matrices", type=int, default=20)
    parser.add_argument("--tissue-modes", type=int, default=6)
    parser.add_argument("--noise-modes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()

    if min(args.pixels, args.frames, args.matrices) <= 0:
        parser.error("pixels, frames, and matrices must be positive")
    if min(args.tissue_modes, args.noise_modes, args.seed) < 0:
        parser.error("mode counts and seed must be nonnegative")
    kept = args.frames - args.tissue_modes - args.noise_modes
    if kept <= 0:
        parser.error("at least one mode must be kept for the benchmark")
    if not all(np.isfinite(v) and v >= 0 for v in (args.rtol, args.atol)):
        parser.error("rtol and atol must be finite and nonnegative")

    try:
        import cupy as cp
        from clutter_filter_fp32 import ClutterFilterContext as ContextFP32
        from clutter_filter_fp32_pmem import ClutterFilterContext as ContextPmem
        from clutter_filter_fp32_pmem import pinned_array
        from clutter_filter_stream import StreamingClutterFilter
    except ImportError as exc:
        parser.error(f"CuPy and the built clutter_filter extensions are required: {exc}")

    modes = (args.tissue_modes, args.noise_modes)
    make_input = partial(make_matrix, args.pixels, args.frames, args.seed)
    print(f"{args.matrices} matrices, each {args.pixels:,} × {args.frames}, "
          f"complex64, {kept} modes kept")
    print("Times in ms. One same-size warm-up per backend. Input generation is untimed.",
          flush=True)

    cpu_times = []
    cpu_outputs = []
    print("\nNumPy", flush=True)
    run_numpy(make_input(0), *modes)
    print(f"{'Matrix':>14} {'Gram':>12} {'Eigh':>12} {'Project+PD':>12} {'Total':>12}")
    for index in range(1, args.matrices + 1):
        pd, times = run_numpy(make_input(index), *modes)
        cpu_outputs.append(pd)
        cpu_times.append(times)
        print_times(index, times)

    try:
        cupy_median, cupy_match = benchmark_gpu(
            "CuPy", partial(run_cupy, cp), make_input, modes, cpu_outputs, cpu_times,
            args.rtol, args.atol
        )
    finally:
        # Release cached CuPy device buffers before the C++ backends allocate.
        cp.get_default_memory_pool().free_all_blocks()

    # Pinning is expensive: allocate one input buffer and reuse it for every matrix.
    pinned = pinned_array(args.pixels, args.frames)
    copy_times = []

    cuda_results = []
    for label, context_type, run in (
        ("CUDA C++", ContextFP32, run_cuda),
        ("CUDA pmem", ContextPmem, partial(run_cuda_pinned, pinned, copy_times)),
    ):
        # One context at a time, so each backend has the GPU memory to itself.
        ctx = context_type()
        try:
            cuda_results.append(benchmark_gpu(
                label, partial(run, ctx), make_input, modes,
                cpu_outputs, cpu_times, args.rtol, args.atol
            ))
        finally:
            ctx.destroy()
    (cuda_median, cuda_match), (pmem_median, pmem_match) = cuda_results

    del run, pinned
    slots = min(3, args.matrices)
    ensembles = 60
    ctx_stream = StreamingClutterFilter(
        args.pixels, args.frames, args.tissue_modes, args.noise_modes, slots
    )
    try:
        stream_serial, stream_piped, stream_match = benchmark_stream(
            ctx_stream, make_input, cpu_outputs, slots, ensembles, args.rtol, args.atol
        )
    finally:
        ctx_stream.destroy()

    cpu_median = np.median(cpu_times, axis=0)
    print("\nMedian stage times follow the column order above.")
    print_times("NumPy", cpu_median)
    print_times("CuPy", cupy_median)
    print_times("CUDA C++", cuda_median)
    print_times("CUDA pmem", pmem_median)
    # The first entry belongs to the warm-up.
    copy_median = np.median(copy_times[1:])
    print(f"Host copy into pinned buffer, not included above: {1000 * copy_median:.3f} ms")
    print(f"CUDA pmem total including that copy: "
          f"{1000 * (pmem_median[-1] + copy_median):.3f} ms (sum of medians)")
    print("End-to-end speedup (ratio of medians; pmem excludes the host copy)")
    for label, baseline, candidate in (
        ("CuPy vs NumPy", cpu_median, cupy_median),
        ("CUDA C++ vs NumPy", cpu_median, cuda_median),
        ("CUDA C++ vs CuPy", cupy_median, cuda_median),
        ("CUDA pmem vs NumPy", cpu_median, pmem_median),
        ("CUDA pmem vs CuPy", cupy_median, pmem_median),
        ("CUDA pmem vs CUDA C++", cuda_median, pmem_median),
    ):
        print(f"  {label:<24} {baseline[-1] / candidate[-1]:.2f}×")
    print("\nCUDA streaming throughput (cross-backend ratios compare median latency to mean time per ensemble)")
    print(f"  {'One in flight':<24} {1000 * stream_serial:.3f} ms/ensemble")
    print(f"  {'Multiple in flight':<24} {1000 * stream_piped:.3f} ms/ensemble")
    print(f"  {'Ensembles per second':<24} {1 / stream_piped:.2f}")
    print(f"  {'Streams vs NumPy':<24} {cpu_median[-1] / stream_piped:.2f}×")
    print(f"  {'Streams vs CuPy':<24} {cupy_median[-1] / stream_piped:.2f}×")
    print(f"  {'Streams vs CUDA C++':<24} {cuda_median[-1] / stream_piped:.2f}×")
    print(f"  {'Streams vs CUDA pmem':<24} {pmem_median[-1] / stream_piped:.2f}×")
    print(f"  {'Pipelined vs Serial':<24} {stream_serial / stream_piped:.2f}×")
    print(f"Numerical comparison vs NumPy FP32 (rtol={args.rtol:g}, atol={args.atol:g})")
    for label, match in (("CuPy", cupy_match), ("CUDA C++", cuda_match),
                         ("CUDA pmem", pmem_match), ("CUDA streams", stream_match)):
        print(f"  {label:<10} {'PASS' if match else 'FAIL'}")
    return 0 if cupy_match and cuda_match and pmem_match and stream_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
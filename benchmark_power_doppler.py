import argparse
from functools import partial
from time import perf_counter

import numpy as np


def make_matrix(pixels, frames, seed, index, out=None):
    """Generate the same column-major complex64 matrix for each backend."""
    rng = np.random.default_rng([seed, index])
    A = np.empty((pixels, frames), dtype=np.complex64, order="F") if out is None else out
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
    return pd, (upload_done - start, process_done - upload_done, end - process_done, end - start)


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

    return pd, (upload_done - start, process_done - upload_done, end - process_done, end - start)


def print_times(label, times):
    print(f"{label:>14} " + " ".join(f"{1000 * seconds:>12.3f}" for seconds in times), flush=True)


def compare(cpu, gpu, rtol, atol):
    # Accumulate error norms in double precision.
    cpu = cpu.astype(np.float64)
    gpu = gpu.astype(np.float64)
    error = gpu - cpu
    cpu_norm = np.linalg.norm(cpu)
    relative_l2 = np.linalg.norm(error) / cpu_norm if cpu_norm else np.linalg.norm(error)
    return np.max(np.abs(error)), relative_l2, np.allclose(gpu, cpu, rtol=rtol, atol=atol)


def benchmark_gpu(label, run, make_input, modes, cpu_outputs, cpu_times, rtol, atol):
    times_by_matrix = []
    all_match = True

    print(f"\n{label}", flush=True)
    run(make_input(0), *modes)  # Warm-up: initialize resources before timing.
    print(f"{'Matrix':>14} {'Init+H2D':>12} {'Gram+Eigh':>12} {'Filter+D2H':>12} {'Total':>12}")

    for index, (cpu, cpu_time) in enumerate(zip(cpu_outputs, cpu_times), start=1):
        gpu, times = run(make_input(index), *modes)
        times_by_matrix.append(times)
        print_times(index, times)

        max_abs, relative_l2, matches = compare(cpu, gpu, rtol, atol)
        all_match &= matches
        print(
            f"        Speedup {cpu_time[-1] / times[-1]:.2f}× | "
            f"max abs error {max_abs:.3e} | "
            f"relative L2 error {relative_l2:.3e} | "
            f"{'PASS' if matches else 'FAIL'}"
        )
        sample = ", ".join(f"{c:.10g} / {g:.10g}" for c, g in zip(cpu[:3], gpu[:3]))
        print(f"        First pixels (NumPy / {label})  {sample}", flush=True)

    return np.median(times_by_matrix, axis=0), all_match


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark single-precision NumPy, CuPy, and CUDA C++ power Doppler."
    )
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
        parser.error("at least one mode must be kept")
    if not all(np.isfinite(v) and v >= 0 for v in (args.rtol, args.atol)):
        parser.error("rtol and atol must be finite and nonnegative")

    try:
        import cupy as cp
        from clutter_filter_fp32 import ClutterFilterContext as ContextFP32
        from clutter_filter_fp32_pmem import ClutterFilterContext as ContextPmem, pinned_array
    except ImportError as exc:
        parser.error(f"CuPy and both built FP32 extensions are required: {exc}")

    modes = (args.tissue_modes, args.noise_modes)
    make_input = partial(make_matrix, args.pixels, args.frames, args.seed)

    print(f"{args.matrices} matrices, each {args.pixels:,} × {args.frames}, complex64, {kept} modes kept")
    print(
        "Times in ms. One same-size warm-up per backend. "
        "Input allocation and generation are untimed. "
        "CUDA pmem generates inputs directly into reusable pinned memory without a staging copy.",
        flush=True,
    )

    # NumPy
    cpu_times, cpu_outputs = [], []
    print("\nNumPy", flush=True)
    run_numpy(make_input(0), *modes)
    print(f"{'Matrix':>14} {'Gram':>12} {'Eigh':>12} {'Project+PD':>12} {'Total':>12}")
    for index in range(1, args.matrices + 1):
        pd, times = run_numpy(make_input(index), *modes)
        cpu_outputs.append(pd)
        cpu_times.append(times)
        print_times(index, times)

    # CuPy
    try:
        cupy_median, cupy_match = benchmark_gpu(
            "CuPy", partial(run_cupy, cp), make_input, modes,
            cpu_outputs, cpu_times, args.rtol, args.atol,
        )
    finally:
        cp.get_default_memory_pool().free_all_blocks()

    # CUDA C++: pageable memory
    ctx = ContextFP32()
    try:
        cuda_median, cuda_match = benchmark_gpu(
            "CUDA C++", partial(run_cuda, ctx), make_input, modes,
            cpu_outputs, cpu_times, args.rtol, args.atol,
        )
    finally:
        ctx.destroy()

    # CUDA C++: explicitly allocated pinned memory
    A_pinned = pinned_array(args.pixels, args.frames)
    make_pinned_input = partial(make_matrix, args.pixels, args.frames, args.seed, out=A_pinned)
    print(f"\nPinned input allocation: {A_pinned.nbytes / 1e6:.2f} MB")

    ctx = ContextPmem()
    try:
        pmem_median, pmem_match = benchmark_gpu(
            "CUDA pmem", partial(run_cuda, ctx), make_pinned_input, modes,
            cpu_outputs, cpu_times, args.rtol, args.atol,
        )
    finally:
        ctx.destroy()
        del make_pinned_input, A_pinned

    # Performance summary
    cpu_median = np.median(cpu_times, axis=0)
    print("\nMedian stage times follow the column order above.")
    for label, median in (("NumPy", cpu_median), ("CuPy", cupy_median), ("CUDA C++", cuda_median), ("CUDA pmem", pmem_median)):
        print_times(label, median)

    print("\nEnd-to-end speedup (ratio of medians)")
    for label, baseline, candidate in (
        ("CuPy vs NumPy", cpu_median, cupy_median),
        ("CUDA C++ vs NumPy", cpu_median, cuda_median),
        ("CUDA C++ vs CuPy", cupy_median, cuda_median),
        ("CUDA pmem vs NumPy", cpu_median, pmem_median),
        ("CUDA pmem vs CuPy", cupy_median, pmem_median),
        ("CUDA pmem vs CUDA C++", cuda_median, pmem_median),
    ):
        print(f"  {label:<24} {baseline[-1] / candidate[-1]:.2f}×")

    # Effective H2D bandwidth
    input_bytes = args.pixels * args.frames * np.dtype(np.complex64).itemsize
    print("\nEffective H2D bandwidth (including init overhead)")
    for label, median in (("CuPy", cupy_median), ("CUDA C++", cuda_median), ("CUDA pmem", pmem_median)):
        print(f"  {label:<14} {input_bytes / median[0] / 1e9:.2f} GB/s")

    # Numerical validation
    print(f"\nNumerical comparison vs NumPy FP32 (rtol={args.rtol:g}, atol={args.atol:g})")
    for label, match in (("CuPy", cupy_match), ("CUDA C++", cuda_match), ("CUDA pmem", pmem_match)):
        print(f"  {label:<10} {'PASS' if match else 'FAIL'}")

    return 0 if cupy_match and cuda_match and pmem_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
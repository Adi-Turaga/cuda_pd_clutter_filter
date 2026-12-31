import argparse
from functools import partial
from time import perf_counter

import numpy as np


def make_matrix(pixels, frames, seed, index):
    """Regenerate the same column-major complex128 matrix for each backend."""
    rng = np.random.default_rng([seed, index])
    A = np.empty((pixels, frames), dtype=np.complex128, order="F")
    # Fill interleaved real and imaginary components without another full array.
    rng.standard_normal(out=A.ravel(order="F").view(np.float64))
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


def run_cuda(ctx, dtype, A, tissue_modes, noise_modes):
    start = perf_counter()
    # No copy for complex128. For complex64, the host cast is timed with Init+H2D.
    A_input = np.asarray(A, dtype=dtype, order="F")
    ctx.init(A_input)
    upload_done = perf_counter()

    ctx.process()
    process_done = perf_counter()

    pd = ctx.filter(tissue_modes=tissue_modes, noise_modes=noise_modes)
    end = perf_counter()

    return pd, (upload_done - start, process_done - upload_done,
                end - process_done, end - start)


def run_cupy(cp, dtype, A, tissue_modes, noise_modes):
    from cupyx import errstate

    stream = cp.cuda.get_current_stream()
    start = perf_counter()
    # No copy for complex128. For complex64, the host cast is timed with Init+H2D.
    A_input = np.asarray(A, dtype=dtype, order="F")
    A_device = cp.asarray(A_input, order="F")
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


def main():
    parser = argparse.ArgumentParser(description="Benchmark NumPy, CuPy, and CUDA C++ power Doppler.")
    parser.add_argument("--pixels", type=int, default=498 * 389)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--matrices", type=int, default=20)
    parser.add_argument("--tissue-modes", type=int, default=6)
    parser.add_argument("--noise-modes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-8)
    parser.add_argument("--rtol-fp32", type=float, default=1e-3)
    parser.add_argument("--atol-fp32", type=float, default=1e-3)
    args = parser.parse_args()

    if min(args.pixels, args.frames, args.matrices) <= 0:
        parser.error("pixels, frames, and matrices must be positive")
    if min(args.tissue_modes, args.noise_modes, args.seed) < 0:
        parser.error("mode counts and seed must be nonnegative")
    kept = args.frames - args.tissue_modes - args.noise_modes
    if kept <= 0:
        parser.error("at least one mode must be kept for the benchmark")
    tolerances = (args.rtol, args.atol, args.rtol_fp32, args.atol_fp32)
    if not all(np.isfinite(v) and v >= 0 for v in tolerances):
        parser.error("tolerances must be finite and nonnegative")

    try:
        import cupy as cp
        from clutter_filter import ClutterFilterContext as ContextFP64
        from clutter_filter_fp32 import ClutterFilterContext as ContextFP32
    except ImportError as exc:
        parser.error(f"CuPy and both built clutter_filter extensions are required: {exc}")

    modes = (args.tissue_modes, args.noise_modes)
    make_input = partial(make_matrix, args.pixels, args.frames, args.seed)
    print(f"{args.matrices} matrices, each {args.pixels:,} × {args.frames}, "
          f"complex128 source (FP32 filter casts to complex64), {kept} modes kept")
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

    cupy_backends = (
        ("CuPy FP64", np.complex128, args.rtol, args.atol),
        ("CuPy FP32", np.complex64, args.rtol_fp32, args.atol_fp32),
    )
    cupy_results = []
    for label, dtype, rtol, atol in cupy_backends:
        try:
            cupy_results.append(benchmark_gpu(
                label, partial(run_cupy, cp, dtype), make_input, modes,
                cpu_outputs, cpu_times, rtol, atol
            ))
        finally:
            # Release cached CuPy device buffers before the next backend allocates.
            cp.get_default_memory_pool().free_all_blocks()
    (cupy64, cupy_match64), (cupy32, cupy_match32) = cupy_results

    backends = (
        ("CUDA FP64", ContextFP64, np.complex128, args.rtol, args.atol),
        ("CUDA FP32", ContextFP32, np.complex64, args.rtol_fp32, args.atol_fp32),
    )
    cuda_results = []
    for label, context_type, dtype, rtol, atol in backends:
        # One context at a time, so each backend has the GPU memory to itself.
        ctx = context_type()
        try:
            cuda_results.append(benchmark_gpu(
                label, partial(run_cuda, ctx, dtype), make_input, modes,
                cpu_outputs, cpu_times, rtol, atol
            ))
        finally:
            ctx.destroy()
    (median64, match64), (median32, match32) = cuda_results

    cpu_median = np.median(cpu_times, axis=0)
    print("\nMedian stage times follow the column order above.")
    print_times("NumPy", cpu_median)
    print_times("CuPy FP64", cupy64)
    print_times("CuPy FP32", cupy32)
    print_times("CUDA C++ FP64", median64)
    print_times("CUDA C++ FP32", median32)
    print("End-to-end speedup (ratio of medians)")
    for label, baseline, candidate in (
        ("CuPy FP64 vs NumPy", cpu_median, cupy64),
        ("CuPy FP32 vs NumPy", cpu_median, cupy32),
        ("CuPy FP32 vs CuPy FP64", cupy64, cupy32),
        ("CUDA C++ FP64 vs NumPy", cpu_median, median64),
        ("CUDA C++ FP64 vs CuPy FP64", cupy64, median64),
        ("CUDA C++ FP32 vs NumPy", cpu_median, median32),
        ("CUDA C++ FP32 vs CuPy FP32", cupy32, median32),
        ("CUDA C++ FP32 vs CUDA C++ FP64", median64, median32),
    ):
        print(f"  {label:<32} {baseline[-1] / candidate[-1]:.2f}×")
    print("Numerical comparison vs NumPy FP64")
    results = (
        ("CuPy FP64", cupy_match64, args.rtol, args.atol),
        ("CuPy FP32", cupy_match32, args.rtol_fp32, args.atol_fp32),
        ("CUDA C++ FP64", match64, args.rtol, args.atol),
        ("CUDA C++ FP32", match32, args.rtol_fp32, args.atol_fp32),
    )
    for label, match, rtol, atol in results:
        print(f"  {label:<14} {'PASS' if match else 'FAIL'} (rtol={rtol:g}, atol={atol:g})")
    return 0 if all(match for _, match, _, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
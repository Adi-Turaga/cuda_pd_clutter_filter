import argparse
from time import perf_counter

import numpy as np

from clutter_filter import ClutterFilterContext


def make_matrix(pixels, frames, seed, index):
    """Regenerate the same column-major complex128 matrix in either pass."""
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


def run_gpu(ctx, A, tissue_modes, noise_modes):
    start = perf_counter()
    ctx.init(A)
    upload_done = perf_counter()

    ctx.process()
    process_done = perf_counter()

    pd = ctx.filter(tissue_modes=tissue_modes, noise_modes=noise_modes)
    end = perf_counter()

    return pd, (upload_done - start, process_done - upload_done,
                end - process_done, end - start)


def print_times(label, times):
    print(f"{label:>7} " + " ".join(f"{1000 * seconds:>12.3f}" for seconds in times),
          flush=True)


def compare(cpu, gpu, rtol, atol):
    error = gpu - cpu
    cpu_norm = np.linalg.norm(cpu)
    relative_l2 = np.linalg.norm(error) / cpu_norm if cpu_norm else np.linalg.norm(error)
    max_abs = np.max(np.abs(error))
    return max_abs, relative_l2, np.allclose(gpu, cpu, rtol=rtol, atol=atol)


def main():
    parser = argparse.ArgumentParser(description="Benchmark NumPy and CUDA power Doppler.")
    parser.add_argument("--pixels", type=int, default=498 * 389)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--matrices", type=int, default=10)
    parser.add_argument("--tissue-modes", type=int, default=6)
    parser.add_argument("--noise-modes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-8)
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

    modes = (args.tissue_modes, args.noise_modes)
    print(f"{args.matrices} matrices, each {args.pixels:,} × {args.frames}, "
          f"complex128, {kept} modes kept")
    print("Times in ms. One same-size warm-up per backend. Input generation is untimed.",
          flush=True)

    cpu_times = []
    cpu_outputs = []
    print("\nNumPy", flush=True)
    run_numpy(make_matrix(args.pixels, args.frames, args.seed, 0), *modes)
    print(f"{'Matrix':>7} {'Gram':>12} {'Eigh':>12} {'Project+PD':>12} {'Total':>12}")
    for index in range(1, args.matrices + 1):
        A = make_matrix(args.pixels, args.frames, args.seed, index)
        pd, times = run_numpy(A, *modes)
        del A
        cpu_outputs.append(pd)
        cpu_times.append(times)
        print_times(index, times)

    gpu_times = []
    all_match = True
    print("\nCUDA", flush=True)
    ctx = ClutterFilterContext()
    try:
        run_gpu(ctx, make_matrix(args.pixels, args.frames, args.seed, 0), *modes)
        print(f"{'Matrix':>7} {'Init+H2D':>12} {'Gram+Eigh':>12} "
              f"{'Filter+D2H':>12} {'Total':>12}")
        for index, (cpu, cpu_time) in enumerate(zip(cpu_outputs, cpu_times), start=1):
            A = make_matrix(args.pixels, args.frames, args.seed, index)
            gpu, times = run_gpu(ctx, A, *modes)
            del A
            gpu_times.append(times)
            print_times(index, times)

            max_abs, relative_l2, matches = compare(cpu, gpu, args.rtol, args.atol)
            all_match &= matches
            print(f"        Speedup {cpu_time[-1] / times[-1]:.2f}× | "
                  f"max abs error {max_abs:.3e} | relative L2 error {relative_l2:.3e} | "
                  f"{'PASS' if matches else 'FAIL'}")
            sample = ", ".join(f"{c:.10g} / {g:.10g}" for c, g in zip(cpu[:3], gpu[:3]))
            print(f"        First pixels (NumPy / CUDA)  {sample}", flush=True)
    finally:
        ctx.destroy()

    cpu_median = np.median(cpu_times, axis=0)
    gpu_median = np.median(gpu_times, axis=0)
    print("\nMedian stage times follow the column order above.")
    print_times("NumPy", cpu_median)
    print_times("CUDA", gpu_median)
    print(f"End-to-end speedup (ratio of medians)  {cpu_median[-1] / gpu_median[-1]:.2f}×")
    print(f"Numerical comparison (rtol={args.rtol:g}, atol={args.atol:g})  "
          f"{'PASS' if all_match else 'FAIL'}")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())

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
    error = gpu - cpu
    cpu_norm = np.linalg.norm(cpu)
    relative_l2 = np.linalg.norm(error) / cpu_norm if cpu_norm else np.linalg.norm(error)
    max_abs = np.max(np.abs(error))
    return max_abs, relative_l2, np.allclose(gpu, cpu, rtol=rtol, atol=atol)


def report_comparison(label, cpu, gpu, args, speedup=None):
    max_abs, relative_l2, matches = compare(cpu, gpu, args.rtol, args.atol)
    speedup_text = f"Speedup {speedup:.2f}× | " if speedup is not None else ""
    print(f"        {speedup_text}max abs error {max_abs:.3e} | "
          f"relative L2 error {relative_l2:.3e} | {'PASS' if matches else 'FAIL'}")
    sample = ", ".join(f"{c:.10g} / {g:.10g}" for c, g in zip(cpu[:3], gpu[:3]))
    print(f"        First pixels (NumPy / {label})  {sample}", flush=True)
    return matches


def benchmark_gpu(label, run, make_input, modes, cpu_outputs, cpu_times, args):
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
        all_match &= report_comparison(label, cpu, gpu, args, cpu_time[-1] / times[-1])

    return np.asarray(times_by_matrix), all_match


def run_pipeline(ctx, make_input, modes, args):
    # Generate outside the timer so RNG work cannot hide a GPU scheduling gap.
    inputs = [make_input(index) for index in range(1, args.matrices + 1)]
    ctx.prepare_pipeline(args.pixels, args.frames, *modes, overlap=True)
    warmup = make_input(0)
    for slot in range(2):
        ctx.stage_input(slot, warmup)
        ctx.submit(slot)
    for slot in range(2):
        ctx.collect(slot)
    del warmup

    results = []
    stage_times = [0.0, 0.0]
    submit_times = [0.0, 0.0]
    started_at = [0.0, 0.0]

    batch_start = perf_counter()
    for index, A in enumerate(inputs):
        slot = index % 2
        started_at[slot] = perf_counter()
        ctx.stage_input(slot, A)
        staged_at = perf_counter()
        ctx.submit(slot)
        submitted_at = perf_counter()
        stage_times[slot] = staged_at - started_at[slot]
        submit_times[slot] = submitted_at - staged_at
        if index > 0:
            # Queue this upload before waiting for the preceding result.
            previous_slot = 1 - slot
            results.append(collect_pipeline_result(
                ctx, previous_slot, stage_times, submit_times, started_at
            ))

    results.append(collect_pipeline_result(
        ctx, (len(inputs) - 1) % 2, stage_times, submit_times, started_at
    ))
    return results, perf_counter() - batch_start


def collect_pipeline_result(ctx, slot, stage_times, submit_times, started_at):
    wait_start = perf_counter()
    pd = ctx.collect(slot)
    end = perf_counter()
    return pd, (stage_times[slot], submit_times[slot], end - wait_start,
                end - started_at[slot])


def print_pipeline_header(label):
    print(f"{label:>14} {'Stage input':>12} {'Submit':>12} "
          f"{'Collect':>12} {'Latency':>12}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark NumPy, CuPy, serial CUDA, and two-stream CUDA power Doppler.")
    parser.add_argument("--pixels", type=int, default=498 * 389)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--matrices", type=int, default=5)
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

    try:
        import cupy as cp
        from clutter_filter import ClutterFilterContext as SerialContext
        from clutter_filter_pipeline import ClutterFilterContext as PipelineContext
    except ImportError as exc:
        parser.error(f"CuPy and both built CUDA extensions are required: {exc}")

    modes = (args.tissue_modes, args.noise_modes)
    make_input = partial(make_matrix, args.pixels, args.frames, args.seed)
    print(f"{args.matrices} matrices, each {args.pixels:,} × {args.frames}, "
          f"complex128, {kept} modes kept")
    print("Times in ms. Input generation is untimed. One warm-up per serial backend "
          "and one per pipeline slot.",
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
        cupy_times, cupy_match = benchmark_gpu(
            "CuPy", partial(run_cupy, cp), make_input, modes, cpu_outputs, cpu_times, args
        )
    finally:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    serial = SerialContext()
    try:
        serial_times, serial_match = benchmark_gpu(
            "CUDA serial", partial(run_cuda, serial), make_input, modes,
            cpu_outputs, cpu_times, args
        )
    finally:
        serial.destroy()

    print("\nCUDA pipeline", flush=True)
    pipeline = PipelineContext()
    try:
        pipeline_results, pipeline_wall = run_pipeline(pipeline, make_input, modes, args)
    finally:
        pipeline.destroy()

    print_pipeline_header("Matrix")
    pipeline_match = True
    pipeline_times = []
    for index, (cpu, (gpu, times)) in enumerate(zip(cpu_outputs, pipeline_results), start=1):
        pipeline_times.append(times)
        print_times(index, times)
        pipeline_match &= report_comparison("CUDA pipeline", cpu, gpu, args)

    serial_backends = [
        ("NumPy", np.asarray(cpu_times)),
        ("CuPy", cupy_times),
        ("CUDA serial", serial_times),
    ]

    print("\nMedian stage times follow the column order above.")
    for label, times in serial_backends:
        print_times(label, np.median(times, axis=0))
    print_pipeline_header("Pipeline")
    print_times("CUDA pipeline", np.median(pipeline_times, axis=0))
    print("Pipeline columns are host timings. Latency includes queue time.")

    print("\nThroughput (input generation and warm-up excluded)")
    print(f"{'Backend':>14} {'Batch ms':>12} {'ms/image':>12} {'images/s':>12} "
          f"{'vs NumPy':>12}")
    batch_times = [(label, float(times[:, -1].sum())) for label, times in serial_backends]
    batch_times.append(("CUDA pipeline", pipeline_wall))
    cpu_batch = batch_times[0][1]
    for label, seconds in batch_times:
        print(f"{label:>14} {1000 * seconds:12.3f} {1000 * seconds / args.matrices:12.3f} "
              f"{args.matrices / seconds:12.3f} {cpu_batch / seconds:11.2f}×")
    print("Serial batch times sum per-matrix totals. Pipeline batch time is wall time, including staging.")
    print(f"Pipeline throughput vs CUDA serial  {batch_times[2][1] / pipeline_wall:.2f}×")

    print(f"\nNumerical comparison vs NumPy (rtol={args.rtol:g}, atol={args.atol:g})")
    for label, matches in [("CuPy", cupy_match), ("CUDA serial", serial_match),
                           ("CUDA pipeline", pipeline_match)]:
        print(f"  {label:<14} {'PASS' if matches else 'FAIL'}")
    return 0 if cupy_match and serial_match and pipeline_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
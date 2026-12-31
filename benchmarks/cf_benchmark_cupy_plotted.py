
import argparse
import csv
from functools import partial
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Input Matrix Generation
# ============================================================

def make_matrix(pixels, frames, seed, index):
    """Regenerate the same column-major complex128 matrix."""
    rng = np.random.default_rng([seed, index])

    A = np.empty(
        (pixels, frames),
        dtype=np.complex128,
        order="F"
    )

    rng.standard_normal(
        out=A.ravel(order="F").view(np.float64)
    )

    return A


# ============================================================
# NumPy Backend
# ============================================================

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

    return pd, (
        gram_done - start,
        eig_done - gram_done,
        end - eig_done,
        end - start
    )


# ============================================================
# CUDA C++ Backend
# ============================================================

def run_cuda(ctx, A, tissue_modes, noise_modes):
    start = perf_counter()

    ctx.init(A)
    upload_done = perf_counter()

    ctx.process()
    process_done = perf_counter()

    pd = ctx.filter(
        tissue_modes=tissue_modes,
        noise_modes=noise_modes
    )

    end = perf_counter()

    return pd, (
        upload_done - start,
        process_done - upload_done,
        end - process_done,
        end - start
    )


# ============================================================
# CuPy Backend
# ============================================================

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

    return pd, (
        upload_done - start,
        process_done - upload_done,
        end - process_done,
        end - start
    )


# ============================================================
# Numerical Validation
# ============================================================

def compare(cpu, gpu, rtol, atol):
    error = gpu - cpu

    cpu_norm = np.linalg.norm(cpu)
    error_norm = np.linalg.norm(error)

    relative_l2 = (
        error_norm / cpu_norm
        if cpu_norm
        else error_norm
    )

    max_abs = np.max(np.abs(error))

    matches = np.allclose(
        gpu,
        cpu,
        rtol=rtol,
        atol=atol
    )

    return max_abs, relative_l2, matches


# ============================================================
# CLI Formatting
# ============================================================

def print_times(label, times):
    print(
        f"{label:>8} " +
        " ".join(
            f"{1000 * seconds:>12.3f}"
            for seconds in times
        ),
        flush=True
    )


def print_statistics(label, times, baseline):
    total = np.asarray(times)[:, -1] * 1000

    median = np.median(total)
    mean = np.mean(total)
    std = np.std(total)
    p95 = np.percentile(total, 95)

    cv = 100 * std / mean
    speedup = baseline / median
    reduction = 100 * (1 - median / baseline)
    throughput = 1000 / median

    print(f"\n{label}")
    print("-" * 45)
    print(f"  Median latency:       {median:.3f} ms")
    print(f"  Mean latency:         {mean:.3f} ms")
    print(f"  Standard deviation:   {std:.3f} ms")
    print(f"  Minimum latency:      {np.min(total):.3f} ms")
    print(f"  Maximum latency:      {np.max(total):.3f} ms")
    print(f"  P95 latency:          {p95:.3f} ms")
    print(f"  Coeff. of variation:  {cv:.2f}%")
    print(f"  Speedup:              {speedup:.2f}x")
    print(f"  Latency reduction:    {reduction:.2f}%")
    print(f"  Throughput estimate:  {throughput:.2f} ensembles/s")


def print_accuracy(label, errors):
    errors = np.asarray(errors)

    print(f"\n{label} Numerical Accuracy")
    print("-" * 45)
    print(f"  Median absolute error: {np.median(errors[:, 0]):.3e}")
    print(f"  Worst absolute error:  {np.max(errors[:, 0]):.3e}")
    print(f"  Median relative L2:    {np.median(errors[:, 1]):.3e}")
    print(f"  Worst relative L2:     {np.max(errors[:, 1]):.3e}")
    print(f"  Passed:                {int(np.sum(errors[:, 2]))}/{len(errors)}")


# ============================================================
# GPU Benchmark
# ============================================================

def benchmark_gpu(
    label,
    run,
    make_input,
    modes,
    cpu_outputs,
    cpu_times,
    args
):
    times_by_matrix = []
    errors_by_matrix = []
    all_match = True

    print(f"\n{label}", flush=True)

    # Warm-up
    run(make_input(0), *modes)

    print(
        f"{'Matrix':>8} "
        f"{'Init+H2D':>12} "
        f"{'Gram+Eigh':>12} "
        f"{'Filter+D2H':>12} "
        f"{'Total':>12}"
    )

    for index, (cpu, cpu_time) in enumerate(
        zip(cpu_outputs, cpu_times),
        start=1
    ):
        gpu, times = run(
            make_input(index),
            *modes
        )

        times_by_matrix.append(times)

        print_times(index, times)

        max_abs, relative_l2, matches = compare(
            cpu,
            gpu,
            args.rtol,
            args.atol
        )

        errors_by_matrix.append(
            (max_abs, relative_l2, matches)
        )

        all_match &= matches

        speedup = cpu_time[-1] / times[-1]

        print(
            f"        Speedup {speedup:.2f}x | "
            f"max abs error {max_abs:.3e} | "
            f"relative L2 error {relative_l2:.3e} | "
            f"{'PASS' if matches else 'FAIL'}"
        )

        sample = ", ".join(
            f"{c:.10g} / {g:.10g}"
            for c, g in zip(cpu[:3], gpu[:3])
        )

        print(
            f"        First pixels (NumPy / {label}) {sample}",
            flush=True
        )

    return (
        np.median(times_by_matrix, axis=0),
        all_match,
        np.asarray(times_by_matrix),
        np.asarray(errors_by_matrix)
    )


# ============================================================
# CSV Export
# ============================================================

def export_results(
    cpu_times,
    cupy_times,
    cuda_times,
    cupy_errors,
    cuda_errors,
    output_dir
):
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "NumPy": np.asarray(cpu_times),
        "CuPy": np.asarray(cupy_times),
        "CUDA C++": np.asarray(cuda_times)
    }

    errors = {
        "NumPy": None,
        "CuPy": np.asarray(cupy_errors),
        "CUDA C++": np.asarray(cuda_errors)
    }

    cpu_total = datasets["NumPy"][:, -1]

    # --------------------------------------------------------
    # Per-matrix measurements
    # --------------------------------------------------------

    raw_path = output_dir / "benchmark_raw.csv"

    with raw_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "backend",
            "matrix_index",
            "init_h2d_ms",
            "gram_eigh_ms",
            "filter_d2h_ms",
            "total_ms",
            "speedup_vs_numpy",
            "max_absolute_error",
            "relative_l2_error",
            "validation_pass"
        ])

        for label, data in datasets.items():
            for i, row in enumerate(data):

                if label == "NumPy":
                    upload = 0
                    process = row[0] + row[1]
                    filtering = row[2]

                    max_abs = ""
                    relative_l2 = ""
                    passed = ""

                else:
                    upload = row[0]
                    process = row[1]
                    filtering = row[2]

                    max_abs = errors[label][i, 0]
                    relative_l2 = errors[label][i, 1]
                    passed = bool(errors[label][i, 2])

                writer.writerow([
                    label,
                    i + 1,
                    upload * 1000,
                    process * 1000,
                    filtering * 1000,
                    row[-1] * 1000,
                    cpu_total[i] / row[-1],
                    max_abs,
                    relative_l2,
                    passed
                ])

    # --------------------------------------------------------
    # Aggregate statistics
    # --------------------------------------------------------

    summary_path = output_dir / "benchmark_summary.csv"

    baseline = np.median(cpu_total) * 1000

    with summary_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "backend",
            "median_ms",
            "mean_ms",
            "std_ms",
            "min_ms",
            "max_ms",
            "p95_ms",
            "coefficient_of_variation_percent",
            "speedup_vs_numpy",
            "latency_reduction_percent",
            "estimated_ensembles_per_second"
        ])

        for label, data in datasets.items():
            total = data[:, -1] * 1000

            median = np.median(total)
            mean = np.mean(total)
            std = np.std(total)

            writer.writerow([
                label,
                median,
                mean,
                std,
                np.min(total),
                np.max(total),
                np.percentile(total, 95),
                100 * std / mean,
                baseline / median,
                100 * (1 - median / baseline),
                1000 / median
            ])

    print(f"\nRaw results saved to: {raw_path.resolve()}")
    print(f"Summary saved to:     {summary_path.resolve()}")


# ============================================================
# Matplotlib Visualization
# ============================================================

def visualize_benchmark(
    cpu_times,
    cupy_times,
    cuda_times,
    cupy_errors,
    cuda_errors,
    args
):
    plt.style.use(
        "dark_background" if args.dark else "default"
    )

    labels = ["NumPy", "CuPy", "CUDA C++"]

    colors = [
        "#94A3B8",
        "#3B82F6",
        "#22C55E"
    ]

    # Convert seconds to milliseconds.
    cpu = np.asarray(cpu_times) * 1000
    cupy = np.asarray(cupy_times) * 1000
    cuda = np.asarray(cuda_times) * 1000

    datasets = [cpu, cupy, cuda]

    medians = np.array([
        np.median(data[:, -1])
        for data in datasets
    ])

    speedups = medians[0] / medians

    reductions = 100 * (
        1 - medians / medians[0]
    )

    throughput = 1000 / medians

    indices = np.arange(1, len(cpu) + 1)

    cuda_vs_cupy = medians[1] / medians[2]

    kept_modes = (
        args.frames
        - args.tissue_modes
        - args.noise_modes
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(19, 11),
        constrained_layout=True
    )

    fig.suptitle(
        "SVD Clutter Filtering | Performance Benchmark\n"
        f"{args.pixels:,} pixels x {args.frames} frames | "
        f"{args.matrices} matrices | "
        f"{kept_modes} modes retained | Complex128\n"
        f"CUDA C++ vs NumPy: {speedups[2]:.2f}x  |  "
        f"CUDA C++ vs CuPy: {cuda_vs_cupy:.2f}x",
        fontsize=16,
        fontweight="bold"
    )

    # --------------------------------------------------------
    # Plot 1: Median End-to-End Execution Time
    # --------------------------------------------------------

    ax = axes[0, 0]

    bars = ax.bar(
        labels,
        medians,
        color=colors,
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.2f} ms" for v in medians],
        padding=5,
        fontsize=10
    )

    ax.set_title(
        "Median End-to-End Latency",
        fontweight="bold"
    )

    ax.set_ylabel("Execution Time (ms)")
    ax.set_ylim(0, max(medians) * 1.25)

    # --------------------------------------------------------
    # Plot 2: Speedup and Latency Reduction
    # --------------------------------------------------------

    ax = axes[0, 1]

    bars = ax.bar(
        labels,
        speedups,
        color=colors,
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[
            f"{s:.2f}x\n({r:.1f}% reduction)"
            for s, r in zip(speedups, reductions)
        ],
        padding=5,
        fontsize=9
    )

    ax.axhline(
        1,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label="NumPy baseline"
    )

    ax.set_title(
        "Relative Speedup",
        fontweight="bold"
    )

    ax.set_ylabel("Speedup (x)")
    ax.set_ylim(0, max(speedups) * 1.35)
    ax.legend(fontsize=9)

    # --------------------------------------------------------
    # Plot 3: Pipeline Stage Breakdown
    # --------------------------------------------------------

    ax = axes[0, 2]

    # NumPy:
    # Gram, Eigh, Project+PD, Total
    #
    # GPU:
    # Init+H2D, Gram+Eigh, Filter+D2H, Total

    stages = [
        np.column_stack([
            np.zeros(len(cpu)),
            cpu[:, 0] + cpu[:, 1],
            cpu[:, 2]
        ]),
        cupy[:, :3],
        cuda[:, :3]
    ]

    # Select the actual iteration nearest median latency.
    # This avoids summing independently calculated medians.

    stage_times = np.array([
        stage[
            np.argmin(
                np.abs(data[:, -1] - median)
            )
        ]
        for stage, data, median in zip(
            stages,
            datasets,
            medians
        )
    ])

    stage_labels = [
        "Init + H2D",
        "Gram + Eigh",
        "Filter / D2H"
    ]

    stage_colors = [
        "#F59E0B",
        "#3B82F6",
        "#14B8A6"
    ]

    bottom = np.zeros(len(labels))

    for i, stage_label in enumerate(stage_labels):
        values = stage_times[:, i]

        bars = ax.bar(
            labels,
            values,
            bottom=bottom,
            label=stage_label,
            color=stage_colors[i],
            width=0.6
        )

        for j, bar in enumerate(bars):
            total = np.sum(stage_times[j])

            # Avoid labels inside very small segments.
            if total > 0 and values[j] / total > 0.08:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom[j] + values[j] / 2,
                    f"{values[j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white"
                )

        bottom += values

    ax.set_title(
        "Pipeline Stage Breakdown",
        fontweight="bold"
    )

    ax.set_ylabel("Execution Time (ms)")
    ax.legend(fontsize=8)

    # --------------------------------------------------------
    # Plot 4: Execution Time Across Matrices
    # --------------------------------------------------------

    ax = axes[1, 0]

    for label, color, data in zip(
        labels,
        colors,
        datasets
    ):
        ax.plot(
            indices,
            data[:, -1],
            marker="o",
            markersize=4,
            linewidth=1.5,
            color=color,
            label=label
        )

        ax.axhline(
            np.median(data[:, -1]),
            color=color,
            linestyle="--",
            linewidth=1,
            alpha=0.5
        )

    ax.set_title(
        "Latency Across Matrices",
        fontweight="bold"
    )

    ax.set_xlabel("Matrix Index")
    ax.set_ylabel("Execution Time (ms)")
    ax.legend(fontsize=9)

    # --------------------------------------------------------
    # Plot 5: Numerical Accuracy
    # --------------------------------------------------------

    ax = axes[1, 1]

    cupy_errors = np.asarray(cupy_errors)
    cuda_errors = np.asarray(cuda_errors)

    # Zero error cannot be displayed on a logarithmic axis.
    # Mask exact zeros rather than introducing artificial error.

    cupy_relative = np.where(
        cupy_errors[:, 1] > 0,
        cupy_errors[:, 1],
        np.nan
    )

    cuda_relative = np.where(
        cuda_errors[:, 1] > 0,
        cuda_errors[:, 1],
        np.nan
    )

    ax.semilogy(
        indices,
        cupy_relative,
        marker="o",
        markersize=4,
        linewidth=1.5,
        color=colors[1],
        label="CuPy relative L2"
    )

    ax.semilogy(
        indices,
        cuda_relative,
        marker="o",
        markersize=4,
        linewidth=1.5,
        color=colors[2],
        label="CUDA C++ relative L2"
    )

    ax.set_title(
        "Numerical Accuracy vs NumPy",
        fontweight="bold"
    )

    ax.set_xlabel("Matrix Index")
    ax.set_ylabel("Relative L2 Error")
    ax.legend(fontsize=9)

    cupy_zero = np.count_nonzero(cupy_errors[:, 1] == 0)
    cuda_zero = np.count_nonzero(cuda_errors[:, 1] == 0)

    accuracy_text = (
        f"CuPy max abs: {np.max(cupy_errors[:, 0]):.2e}\n"
        f"CUDA max abs: {np.max(cuda_errors[:, 0]):.2e}\n"
        f"CuPy: {int(np.sum(cupy_errors[:, 2]))}/{len(cpu)} passed\n"
        f"CUDA: {int(np.sum(cuda_errors[:, 2]))}/{len(cpu)} passed"
    )

    if cupy_zero or cuda_zero:
        accuracy_text += (
            f"\nZero L2 (not plotted): "
            f"{cupy_zero} / {cuda_zero}"
        )

    ax.text(
        0.03,
        0.03,
        accuracy_text,
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment="bottom",
        bbox={
            "boxstyle": "round",
            "facecolor": ax.get_facecolor(),
            "alpha": 0.85
        }
    )

    # --------------------------------------------------------
    # Plot 6: Processing Throughput
    # --------------------------------------------------------

    ax = axes[1, 2]

    bars = ax.bar(
        labels,
        throughput,
        color=colors,
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[f"{v:.2f}" for v in throughput],
        padding=5,
        fontsize=10
    )

    ax.set_title(
        "Estimated Processing Throughput",
        fontweight="bold"
    )

    ax.set_ylabel("Ensembles / Second")
    ax.set_ylim(0, max(throughput) * 1.25)

    # --------------------------------------------------------
    # Common Dashboard Styling
    # --------------------------------------------------------

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.2
        )

        ax.set_axisbelow(True)
        ax.title.set_fontsize(12)

    # --------------------------------------------------------
    # Export Dashboard
    # --------------------------------------------------------

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / "benchmark_dashboard.png"
    svg_path = output_dir / "benchmark_dashboard.svg"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        svg_path,
        bbox_inches="tight"
    )

    print(f"\nDashboard PNG: {png_path.resolve()}")
    print(f"Dashboard SVG: {svg_path.resolve()}")

    # ========================================================
    # Additional Figure: Latency Distribution
    # ========================================================

    fig_dist, ax = plt.subplots(
        figsize=(10, 6),
        constrained_layout=True
    )

    boxplot = ax.boxplot(
        [data[:, -1] for data in datasets],
        patch_artist=True,
        widths=0.5,
        showmeans=True,
        medianprops={
            "color": "black",
            "linewidth": 2
        }
    )

    for patch, color in zip(
        boxplot["boxes"],
        colors
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.set_xticks(
        np.arange(1, len(labels) + 1),
        labels
    )

    for i, (label, color, data) in enumerate(
        zip(labels, colors, datasets),
        start=1
    ):
        p95 = np.percentile(data[:, -1], 95)

        ax.scatter(
            i,
            p95,
            marker="D",
            color=color,
            edgecolor="black",
            s=60,
            zorder=5,
            label="P95 latency" if i == 1 else None
        )

        ax.annotate(
            f"P95: {p95:.2f} ms",
            (i, p95),
            xytext=(15, 5),
            textcoords="offset points",
            fontsize=9
        )

    ax.set_title(
        "End-to-End Latency Distribution",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_ylabel("Execution Time (ms)")
    ax.grid(axis="y", linestyle="--", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()

    dist_path = output_dir / "latency_distribution.png"

    fig_dist.savefig(
        dist_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(f"Latency distribution: {dist_path.resolve()}")

    if not args.no_show:
        plt.show()

    plt.close("all")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark NumPy, CuPy, and CUDA C++ "
            "SVD clutter filtering."
        )
    )

    # Matrix configuration
    parser.add_argument(
        "--pixels",
        type=int,
        default=498 * 389
    )

    parser.add_argument(
        "--frames",
        type=int,
        default=200
    )

    parser.add_argument(
        "--matrices",
        type=int,
        default=20
    )

    # SVD filtering configuration
    parser.add_argument(
        "--tissue-modes",
        type=int,
        default=6
    )

    parser.add_argument(
        "--noise-modes",
        type=int,
        default=10
    )

    # Numerical configuration
    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-8
    )

    parser.add_argument(
        "--atol",
        type=float,
        default=1e-8
    )

    # Visualization configuration
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark_results",
        help="Directory for benchmark figures and CSV files."
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save plots without opening GUI windows."
    )

    parser.add_argument(
        "--dark",
        action="store_true",
        help="Use dark-mode Matplotlib styling."
    )

    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    # --------------------------------------------------------
    # Validate Arguments
    # --------------------------------------------------------

    if min(
        args.pixels,
        args.frames,
        args.matrices
    ) <= 0:
        parser.error(
            "pixels, frames, and matrices must be positive"
        )

    if min(
        args.tissue_modes,
        args.noise_modes,
        args.seed
    ) < 0:
        parser.error(
            "mode counts and seed must be nonnegative"
        )

    kept = (
        args.frames
        - args.tissue_modes
        - args.noise_modes
    )

    if kept <= 0:
        parser.error(
            "at least one mode must be kept"
        )

    if not all(
        np.isfinite(v) and v >= 0
        for v in (args.rtol, args.atol)
    ):
        parser.error(
            "rtol and atol must be finite and nonnegative"
        )

    # --------------------------------------------------------
    # Import GPU Backends
    # --------------------------------------------------------

    try:
        import cupy as cp
        from clutter_filter import ClutterFilterContext

    except ImportError as exc:
        parser.error(
            "CuPy and the built clutter_filter "
            f"extension are required: {exc}"
        )

    modes = (
        args.tissue_modes,
        args.noise_modes
    )

    make_input = partial(
        make_matrix,
        args.pixels,
        args.frames,
        args.seed
    )

    # --------------------------------------------------------
    # Benchmark Configuration
    # --------------------------------------------------------

    matrix_size_mb = (
        args.pixels
        * args.frames
        * np.dtype(np.complex128).itemsize
        / 1024**2
    )

    print("\n" + "=" * 65)
    print("SVD CLUTTER FILTERING BENCHMARK")
    print("=" * 65)

    print(f"Pixels:             {args.pixels:,}")
    print(f"Frames:             {args.frames}")
    print(f"Matrices:           {args.matrices}")
    print(f"Data type:          complex128")
    print(f"Matrix size:        {matrix_size_mb:.2f} MiB")
    print(f"Tissue modes:       {args.tissue_modes}")
    print(f"Noise modes:        {args.noise_modes}")
    print(f"Retained modes:     {kept}")

    print(
        "\nTimes in ms. One same-size warm-up per backend."
        "\nInput generation is untimed.",
        flush=True
    )

    # --------------------------------------------------------
    # NumPy Benchmark
    # --------------------------------------------------------

    cpu_times = []
    cpu_outputs = []

    print("\nNumPy", flush=True)

    # Warm-up
    run_numpy(make_input(0), *modes)

    print(
        f"{'Matrix':>8} "
        f"{'Gram':>12} "
        f"{'Eigh':>12} "
        f"{'Project+PD':>12} "
        f"{'Total':>12}"
    )

    for index in range(1, args.matrices + 1):
        pd, times = run_numpy(
            make_input(index),
            *modes
        )

        cpu_outputs.append(pd)
        cpu_times.append(times)

        print_times(index, times)

    # --------------------------------------------------------
    # CuPy Benchmark
    # --------------------------------------------------------

    try:
        (
            cupy_median,
            cupy_match,
            cupy_times,
            cupy_errors
        ) = benchmark_gpu(
            "CuPy",
            partial(run_cupy, cp),
            make_input,
            modes,
            cpu_outputs,
            cpu_times,
            args
        )

    finally:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()

    # --------------------------------------------------------
    # CUDA C++ Benchmark
    # --------------------------------------------------------

    ctx = ClutterFilterContext()

    try:
        (
            cuda_median,
            cuda_match,
            cuda_times,
            cuda_errors
        ) = benchmark_gpu(
            "CUDA C++",
            partial(run_cuda, ctx),
            make_input,
            modes,
            cpu_outputs,
            cpu_times,
            args
        )

    finally:
        ctx.destroy()

    # --------------------------------------------------------
    # Median Results
    # --------------------------------------------------------

    cpu_median = np.median(cpu_times, axis=0)

    print("\n" + "=" * 65)
    print("MEDIAN PERFORMANCE RESULTS")
    print("=" * 65)

    print(
        f"{'Backend':>10} "
        f"{'Init+H2D':>12} "
        f"{'Gram+Eigh':>12} "
        f"{'Filter+D2H':>12} "
        f"{'Total':>12}"
    )

    # Normalize CPU stage layout to match GPU layout.
    cpu_array = np.asarray(cpu_times)

    cpu_normalized = (
        0,
        np.median(cpu_array[:, 0] + cpu_array[:, 1]),
        cpu_median[2],
        cpu_median[3]
    )

    print_times("NumPy", cpu_normalized)
    print_times("CuPy", cupy_median)
    print_times("CUDA C++", cuda_median)

    # --------------------------------------------------------
    # Speedup Summary
    # --------------------------------------------------------

    cupy_speedup = (
        cpu_median[-1] / cupy_median[-1]
    )

    cuda_speedup = (
        cpu_median[-1] / cuda_median[-1]
    )

    cuda_vs_cupy = (
        cupy_median[-1] / cuda_median[-1]
    )

    cuda_reduction = 100 * (
        1 - cuda_median[-1] / cupy_median[-1]
    )

    print("\nEnd-to-end speedup (ratio of medians)")
    print(f"  CuPy vs NumPy:       {cupy_speedup:.2f}x")
    print(f"  CUDA C++ vs NumPy:   {cuda_speedup:.2f}x")
    print(f"  CUDA C++ vs CuPy:    {cuda_vs_cupy:.2f}x")
    print(f"  CUDA vs CuPy latency reduction: {cuda_reduction:.2f}%")

    # --------------------------------------------------------
    # Detailed Performance Statistics
    # --------------------------------------------------------

    baseline = cpu_median[-1] * 1000

    print("\n" + "=" * 65)
    print("DETAILED PERFORMANCE STATISTICS")
    print("=" * 65)

    print_statistics(
        "NumPy",
        cpu_times,
        baseline
    )

    print_statistics(
        "CuPy",
        cupy_times,
        baseline
    )

    print_statistics(
        "CUDA C++",
        cuda_times,
        baseline
    )

    # --------------------------------------------------------
    # Numerical Accuracy Summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("NUMERICAL VALIDATION")
    print("=" * 65)

    print(
        f"Tolerance: rtol={args.rtol:g}, "
        f"atol={args.atol:g}"
    )

    print(
        f"  CuPy:       "
        f"{'PASS' if cupy_match else 'FAIL'}"
    )

    print(
        f"  CUDA C++:   "
        f"{'PASS' if cuda_match else 'FAIL'}"
    )

    print_accuracy(
        "CuPy",
        cupy_errors
    )

    print_accuracy(
        "CUDA C++",
        cuda_errors
    )

    # --------------------------------------------------------
    # Export Benchmark Results
    # --------------------------------------------------------

    output_dir = Path(args.output_dir)

    export_results(
        cpu_times,
        cupy_times,
        cuda_times,
        cupy_errors,
        cuda_errors,
        output_dir
    )

    # --------------------------------------------------------
    # Generate Visualizations
    # --------------------------------------------------------

    visualize_benchmark(
        cpu_times,
        cupy_times,
        cuda_times,
        cupy_errors,
        cuda_errors,
        args
    )

    return 0 if cupy_match and cuda_match else 1


if __name__ == "__main__":
    raise SystemExit(main())

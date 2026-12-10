"""Generate static figures from the aggregated real-MEG benchmark."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "results"
FIGURES = REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "figures"


def run() -> None:
    """Create runtime, speedup, and breakdown figures."""
    with (RESULTS / "real_benchmark_summary.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    FIGURES.mkdir(parents=True, exist_ok=True)
    targets = sorted({int(row["n_targets"]) for row in rows})
    algorithms = ["original_eelbrain_l2", "independent_gram_l2", "shared_gram_l2", "optimized_gram_l2"]
    labels = ["Original L2", "Independent Gram", "Shared Gram", "Optimized Gram"]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]

    x = np.arange(len(targets))
    width = 0.2
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for index, (algorithm, label, color) in enumerate(zip(algorithms, labels, colors)):
        values = [float(next(row for row in rows if int(row["n_targets"]) == target and row["algorithm"] == algorithm)["total_time_seconds"]) for target in targets]
        axis.bar(x + (index - 1.5) * width, values, width, label=label, color=color)
    axis.set_xticks(x, targets)
    axis.set_xlabel("Neural targets")
    axis.set_ylabel("Solver-path runtime (s)")
    axis.set_yscale("log")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "runtime_comparison.png", dpi=180)
    plt.close(fig)

    shared_rows = [next(row for row in rows if int(row["n_targets"]) == target and row["algorithm"] == "shared_gram_l2") for target in targets]
    optimized_rows = [next(row for row in rows if int(row["n_targets"]) == target and row["algorithm"] == "optimized_gram_l2") for target in targets]
    fig, axis = plt.subplots(figsize=(7, 4.2))
    axis.plot(targets, [float(row["solver_speedup_vs_original"]) for row in shared_rows], "o-", label="V2 solver path")
    axis.plot(targets, [float(row["end_to_end_speedup_vs_original"]) for row in shared_rows], "s--", label="V2 end-to-end")
    axis.plot(targets, [float(row["solver_speedup_vs_original"]) for row in optimized_rows], "o-", label="V3 solver path")
    axis.plot(targets, [float(row["end_to_end_speedup_vs_original"]) for row in optimized_rows], "s--", label="V3 end-to-end")
    axis.axhline(1.0, color="black", linewidth=1, alpha=0.6)
    axis.set_xlabel("Neural targets")
    axis.set_ylabel("Speedup vs Original L2")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "speedup_vs_vertices.png", dpi=180)
    plt.close(fig)

    shared = optimized_rows[-1]
    parts = [
        float(shared["design_time_seconds"]),
        float(shared["gram_time_seconds"]),
        float(shared["cross_product_time_seconds"]),
        float(shared["solver_time_seconds"]),
    ]
    fig, axis = plt.subplots(figsize=(7, 4.2))
    axis.bar(["Design", "Gram", "XᵀY", "Iterations"], parts, color=["#72b7b2", "#e45756", "#b279a2", "#54a24b"])
    axis.set_ylabel("Runtime (s)")
    axis.set_title(f"Optimized Gram breakdown ({targets[-1]} targets)")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "runtime_breakdown.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run()

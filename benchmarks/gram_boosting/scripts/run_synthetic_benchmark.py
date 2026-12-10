"""Run reproducible direct, independent-Gram, and shared-Gram timings."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.gram_boosting.implementations import (  # noqa: E402
    DenseBoostingProblem,
    fit_gram_boosting,
    fit_reference_boosting,
    fit_shared_gram_boosting,
    fit_shared_optimized_gram_boosting,
    warm_up_numba,
)
from benchmarks.gram_boosting.implementations.gram_boosting import precompute_gram_statistics  # noqa: E402

RESULT_DIRECTORY = REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "results"
BENCHMARK_COLUMNS = [
    "run_id", "experiment_id", "dataset", "participant", "story", "algorithm", "loss",
    "n_time_points", "n_predictor_channels", "n_lags", "n_coefficients", "n_targets",
    "n_partitions", "n_solver_runs", "mean_iterations", "median_iterations", "cpu_workers",
    "blas_threads", "dtype", "cache_mode", "repetition", "gram_time_seconds",
    "cross_product_time_seconds", "solver_time_seconds", "total_time_seconds", "peak_ram_mb", "status",
]


def _peak_ram_mb() -> float | str:
    try:
        import psutil
    except ImportError:
        return ""
    memory = psutil.Process().memory_info()
    peak = getattr(memory, "peak_wset", memory.rss)
    return peak / (1024 * 1024)


def _case(seed: int, n_times: int, n_coefficients: int, n_targets: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_times, n_coefficients))
    weights = np.zeros((n_coefficients, n_targets))
    n_nonzero = min(8, n_coefficients)
    for target in range(n_targets):
        indexes = rng.choice(n_coefficients, n_nonzero, replace=False)
        weights[indexes, target] = rng.uniform(-0.2, 0.2, n_nonzero)
    y = x @ weights + 0.03 * rng.standard_normal((n_times, n_targets))
    return x, y


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run() -> None:
    """Run selected small cases and save machine-readable results."""
    RESULT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cases = [
        (100, 3, 1),
        (1_000, 50, 1),
        (1_000, 50, 10),
        (1_000, 450, 1),
        (1_000, 500, 1),
    ]
    repetitions = 3
    delta = 0.025
    benchmark_rows = []
    equivalence_rows = []

    # Warm up NumPy dispatch and both state machines outside measured runs.
    warm_x, warm_y = _case(1, 40, 5, 1)
    warm_problem = DenseBoostingProblem.standard(warm_x, warm_y[:, 0])
    fit_reference_boosting(warm_problem, delta=delta, mindelta=delta)
    fit_gram_boosting(warm_problem, delta=delta, mindelta=delta)
    numba_warmup_seconds = warm_up_numba()

    for case_index, (n_times, n_coefficients, n_targets) in enumerate(cases):
        x, y = _case(20261210 + case_index, n_times, n_coefficients, n_targets)
        experiment_id = f"synthetic_t{n_times}_p{n_coefficients}_c{n_targets}"
        for repetition in range(1, repetitions + 1):
            reference_results = []
            t0 = perf_counter()
            for target in range(n_targets):
                problem = DenseBoostingProblem.standard(x, y[:, target])
                reference_results.append(fit_reference_boosting(problem, delta=delta, mindelta=delta))
            reference_total = perf_counter() - t0
            peak_ram = _peak_ram_mb()
            iterations = np.array([result.n_iterations for result in reference_results])
            benchmark_rows.append({
                "run_id": f"{experiment_id}_reference_r{repetition}",
                "experiment_id": experiment_id,
                "dataset": "synthetic",
                "participant": "",
                "story": "",
                "algorithm": "reference_residual_l2",
                "loss": "l2",
                "n_time_points": n_times,
                "n_predictor_channels": n_coefficients,
                "n_lags": 1,
                "n_coefficients": n_coefficients,
                "n_targets": n_targets,
                "n_partitions": 1,
                "n_solver_runs": n_targets,
                "mean_iterations": float(iterations.mean()),
                "median_iterations": float(np.median(iterations)),
                "cpu_workers": 1,
                "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unknown"),
                "dtype": "float64",
                "cache_mode": "cold",
                "repetition": repetition,
                "gram_time_seconds": 0.0,
                "cross_product_time_seconds": 0.0,
                "solver_time_seconds": reference_total,
                "total_time_seconds": reference_total,
                "peak_ram_mb": peak_ram,
                "status": "ok",
            })

            # Independent Gram: deliberately recompute design statistics per target.
            independent_results = []
            gram_time = 0.0
            cross_time = 0.0
            solver_time = 0.0
            independent_total_start = perf_counter()
            for target in range(n_targets):
                problem = DenseBoostingProblem.standard(x, y[:, target])
                statistics = precompute_gram_statistics(problem)
                gram_time += statistics.precomputation_seconds
                cross_time += statistics.cross_product_seconds
                solver_start = perf_counter()
                independent_results.append(fit_gram_boosting(problem, delta=delta, mindelta=delta, statistics=statistics))
                solver_time += perf_counter() - solver_start
            independent_total = perf_counter() - independent_total_start
            iterations = np.array([result.n_iterations for result in independent_results])
            benchmark_rows.append({
                **benchmark_rows[-1],
                "run_id": f"{experiment_id}_independent_gram_r{repetition}",
                "algorithm": "independent_gram_l2",
                "mean_iterations": float(iterations.mean()),
                "median_iterations": float(np.median(iterations)),
                "gram_time_seconds": gram_time,
                "cross_product_time_seconds": cross_time,
                "solver_time_seconds": solver_time,
                "total_time_seconds": independent_total,
                "peak_ram_mb": _peak_ram_mb(),
            })

            optimized_start = perf_counter()
            optimized = fit_shared_optimized_gram_boosting(x, y, delta=delta, mindelta=delta)
            optimized_total = perf_counter() - optimized_start
            optimized_solver = max(0.0, optimized_total - optimized.gram_seconds - optimized.cross_product_seconds)
            iterations = np.array([result.n_iterations for result in optimized.results])
            benchmark_rows.append({
                **benchmark_rows[-1],
                "run_id": f"{experiment_id}_optimized_gram_r{repetition}",
                "algorithm": "optimized_gram_l2",
                "mean_iterations": float(iterations.mean()),
                "median_iterations": float(np.median(iterations)),
                "gram_time_seconds": optimized.gram_seconds,
                "cross_product_time_seconds": optimized.cross_product_seconds,
                "solver_time_seconds": optimized_solver,
                "total_time_seconds": optimized_total,
                "peak_ram_mb": _peak_ram_mb(),
            })

            shared_start = perf_counter()
            shared = fit_shared_gram_boosting(x, y, delta=delta, mindelta=delta)
            shared_total = perf_counter() - shared_start
            shared_solver = max(0.0, shared_total - shared.gram_seconds - shared.cross_product_seconds)
            iterations = np.array([result.n_iterations for result in shared.results])
            benchmark_rows.append({
                **benchmark_rows[-1],
                "run_id": f"{experiment_id}_shared_gram_r{repetition}",
                "algorithm": "shared_gram_l2",
                "mean_iterations": float(iterations.mean()),
                "median_iterations": float(np.median(iterations)),
                "gram_time_seconds": shared.gram_seconds,
                "cross_product_time_seconds": shared.cross_product_seconds,
                "solver_time_seconds": shared_solver,
                "total_time_seconds": shared_total,
                "peak_ram_mb": _peak_ram_mb(),
            })

            reference_weights = np.column_stack([result.weights for result in reference_results])
            independent_weights = np.column_stack([result.weights for result in independent_results])
            shared_weights = shared.weights
            optimized_weights = optimized.weights
            equivalence_rows.append({
                "experiment_id": experiment_id,
                "repetition": repetition,
                "max_abs_weight_difference_independent": float(np.max(np.abs(reference_weights - independent_weights))),
                "max_abs_weight_difference_shared": float(np.max(np.abs(reference_weights - shared_weights))),
                "relative_weight_error_independent": float(np.linalg.norm(reference_weights - independent_weights) / max(np.linalg.norm(reference_weights), np.finfo(float).tiny)),
                "relative_weight_error_shared": float(np.linalg.norm(reference_weights - shared_weights) / max(np.linalg.norm(reference_weights), np.finfo(float).tiny)),
                "max_abs_weight_difference_optimized": float(np.max(np.abs(reference_weights - optimized_weights))),
                "relative_weight_error_optimized": float(np.linalg.norm(reference_weights - optimized_weights) / max(np.linalg.norm(reference_weights), np.finfo(float).tiny)),
                "path_agreement_independent": all(
                    [step.selected_coordinate for step in reference.trace] == [step.selected_coordinate for step in actual.trace]
                    for reference, actual in zip(reference_results, independent_results)
                ),
                "path_agreement_shared": all(
                    [step.selected_coordinate for step in reference.trace] == [step.selected_coordinate for step in actual.trace]
                    for reference, actual in zip(reference_results, shared.results)
                ),
                "path_agreement_optimized": all(
                    [step.selected_coordinate for step in reference.trace] == [step.selected_coordinate for step in actual.trace]
                    for reference, actual in zip(reference_results, optimized.results)
                ),
            })
            print(f"{experiment_id} repetition {repetition}: reference={reference_total:.6f}s independent={independent_total:.6f}s shared={shared_total:.6f}s optimized={optimized_total:.6f}s", flush=True)

    _write_csv(RESULT_DIRECTORY / "benchmark_summary.csv", BENCHMARK_COLUMNS, benchmark_rows)
    _write_csv(RESULT_DIRECTORY / "equivalence_summary.csv", list(equivalence_rows[0]), equivalence_rows)
    metadata = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "cases": [{"n_time_points": t, "n_coefficients": p, "n_targets": c} for t, p, c in cases],
        "repetitions": repetitions,
        "delta": delta,
        "random_seed_base": 20261210,
        "numba_warmup_seconds_excluded": numba_warmup_seconds,
    }
    (RESULT_DIRECTORY / "synthetic_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()

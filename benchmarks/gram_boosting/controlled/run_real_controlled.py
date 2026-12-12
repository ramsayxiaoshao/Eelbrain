"""Run the five controlled solvers on real M4/audio time series."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np

# Cache the compiled installed package before exposing the unbuilt checkout.
import eelbrain as installed_eelbrain

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.gram_boosting.controlled.design import lag_design
from benchmarks.gram_boosting.controlled.numba_kernels import warm_up_numba
from benchmarks.gram_boosting.controlled.run_controlled import (
    REPOSITORY_ROOT,
    _claude_cython,
    _original_eelbrain,
    _sha256,
    _weight_comparison,
)
from benchmarks.gram_boosting.controlled.solvers import (
    SolverRun,
    codex_full_loop_dense,
    codex_implicit_design,
    codex_v3_dense,
)
from benchmarks.gram_boosting.implementations import warm_up_numba as warm_up_v3


def _test_metrics(
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None,
        i_test: int,
        n_lags: int,
) -> dict:
    if weights is None:
        return {}
    design = lag_design(x, i_test, x.shape[1], n_lags, 0)
    prediction = design @ weights.T
    observed = y[:, i_test:].T
    residual = observed - prediction
    correlations = [np.corrcoef(observed[:, target], prediction[:, target])[0, 1] for target in range(y.shape[0])]
    return {
        "test_prediction_rmse": float(np.sqrt(np.mean(residual * residual))),
        "test_l2_error": float(np.sum(residual * residual)),
        "heldout_pearson_r": float(np.mean(correlations)),
        "nonzero_coefficient_count": int(np.count_nonzero(weights)),
    }


def run(
        data_path: Path,
        threads: int,
        repetitions: int,
        output_directory: Path,
) -> list[dict]:
    """Run all five solvers with the real-signal controlled contract."""
    if threads not in {1, 32}:
        raise ValueError("controlled benchmark threads must be 1 or 32")
    output_directory.mkdir(parents=True, exist_ok=True)
    with np.load(data_path) as data:
        x = np.ascontiguousarray(data["x"], dtype=np.float64)
        y = np.ascontiguousarray(data["y"], dtype=np.float64)
        i_validate = int(data["i_val"])
        i_test = int(data["i_test"])
        n_lags = int(data["n_lags"])
        delta = float(data["delta"])
        source_metadata = json.loads(data["metadata_json"].item())
    if x.shape != (2, 11_230) or y.shape != (1, 11_230):
        raise AssertionError("input is not the story-1 M4 current-word/audio workload")
    if n_lags != 25 or (i_validate, i_test) != (7_861, 9_545):
        raise AssertionError("real workload lag or split contract changed")

    warmup = {"v3_seconds": warm_up_v3(), "full_and_implicit_seconds": warm_up_numba()}
    solvers = (
        _original_eelbrain,
        _claude_cython,
        codex_v3_dense,
        codex_full_loop_dense,
        codex_implicit_design,
    )
    all_runs: dict[str, list[SolverRun]] = {solver.__name__: [] for solver in solvers}
    for repetition in range(1, repetitions + 1):
        for solver in solvers:
            result = solver(x, y, i_validate, i_test, n_lags, delta, threads)
            all_runs[solver.__name__].append(result)
            print(f"{repetition=} {result.algorithm}: {result.status} {result.total_seconds:.6f}s", flush=True)

    original_runs = all_runs["_original_eelbrain"]
    original = original_runs[-1]
    if original.weights is None:
        raise RuntimeError("original Eelbrain baseline failed")
    original_median = float(np.median([run.total_seconds for run in original_runs]))
    rows = []
    weights_to_save = {"original_eelbrain_cython": original.weights}
    for runs in all_runs.values():
        last = runs[-1]
        total_times = np.asarray([run.total_seconds for run in runs])
        setup_times = np.asarray([run.setup_seconds for run in runs])
        loop_times = np.asarray([run.loop_seconds for run in runs])
        row = {
            "dataset_sha256": _sha256(data_path),
            "workload": "real_m4_current_word_audio_envelope",
            "n_times": x.shape[1],
            "n_predictors": x.shape[0],
            "n_lags": n_lags,
            "n_coefficients": x.shape[0] * n_lags,
            "n_targets": y.shape[0],
            "threads_requested": threads,
            "algorithm": last.algorithm,
            "precision": "float64",
            "selective_stopping": 0,
            "delta": delta,
            "repetitions": repetitions,
            "setup_median_seconds": float(np.median(setup_times)),
            "loop_median_seconds": float(np.median(loop_times)),
            "total_median_seconds": float(np.median(total_times)),
            "total_min_seconds": float(total_times.min()),
            "total_max_seconds": float(total_times.max()),
            "speedup_vs_original": original_median / float(np.median(total_times)) if last.status == "ok" else None,
            "mean_applied_steps": float(last.steps.mean()) if last.steps is not None else None,
            "status": last.status,
            "detail": last.detail,
            **_weight_comparison(original.weights, last.weights),
            **_test_metrics(x, y, last.weights, i_test, n_lags),
        }
        rows.append(row)
        if last.weights is not None:
            weights_to_save[last.algorithm] = last.weights

    stem = f"real_m4_current_word_audio_threads{threads}"
    csv_path = output_directory / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source_data": str(data_path),
        "source_data_sha256": _sha256(data_path),
        "source_metadata": source_metadata,
        "boundary_contract": {
            "train_score": [0, i_validate],
            "validation_score": [i_validate, i_test],
            "test_score": [i_test, x.shape[1]],
            "train_design_start": 0,
            "validation_design_start": 0,
        },
        "warmup_excluded": warmup,
        "eelbrain_version": installed_eelbrain.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "threads": threads,
    }
    (output_directory / f"{stem}.json").write_text(json.dumps({"metadata": metadata, "rows": rows}, indent=2), encoding="utf-8")
    np.savez_compressed(output_directory / f"{stem}_weights.npz", **weights_to_save)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 32), required=True)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output-directory", type=Path, default=REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "controlled" / "results")
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.data, arguments.threads, arguments.repetitions, arguments.output_directory), indent=2))


if __name__ == "__main__":
    main()

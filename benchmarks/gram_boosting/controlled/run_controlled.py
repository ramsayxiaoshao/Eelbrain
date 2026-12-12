"""Run the controlled Original/Claude/Codex Gram comparison."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
SPEECH_MODELS_ROOT = Path("C:/linux_project/speech-models")

# Import the installed Eelbrain before exposing the local unbuilt checkout.
sys.path.insert(0, str(SPEECH_MODELS_ROOT))
import eelbrain
from eelbrain._trf import _boosting_opt as eelbrain_opt

sys.path.insert(0, str(REPOSITORY_ROOT))
from benchmarks.gram_boosting.controlled.numba_kernels import warm_up_numba
from benchmarks.gram_boosting.controlled.solvers import (
    SolverRun,
    codex_full_loop_dense,
    codex_implicit_design,
    codex_v3_dense,
)
from benchmarks.gram_boosting.implementations import warm_up_numba as warm_up_v3


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _original_eelbrain(
        x: np.ndarray,
        y: np.ndarray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        delta: float,
        threads: int,
) -> SolverRun:
    train = np.array([[[0, i_validate]]], dtype=np.int64)
    validate = np.array([[[i_validate, i_test]]], dtype=np.int64)
    train_and_validate = np.array([[[0, i_test]]], dtype=np.int64)
    start = perf_counter()
    kernels, failed = eelbrain_opt.boosting_runs(
        y,
        x,
        np.zeros(x.shape[0]),
        train,
        validate,
        train_and_validate,
        np.zeros(x.shape[0], dtype=np.int64),
        np.full(x.shape[0], n_lags, dtype=np.int64),
        delta,
        delta,
        2,
        0,
        threads,
    )
    elapsed = perf_counter() - start
    detail = f"failed_runs={int(failed.sum())}"
    return SolverRun("original_eelbrain_cython", np.ascontiguousarray(kernels[0].reshape(len(y), -1)), None, 0.0, elapsed, elapsed, "ok", detail)


def _claude_cython(
        x: np.ndarray,
        y: np.ndarray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        delta: float,
        threads: int,
) -> SolverRun:
    try:
        import claude_gram_opt
    except ImportError as error:
        return SolverRun("claude_cython_gram", None, None, 0.0, 0.0, 0.0, "unavailable", str(error))
    total_start = perf_counter()
    setup_start = perf_counter()
    train_gram, train_cross, train_squares = claude_gram_opt.gram_setup_boundary(y, x, 0, i_validate, 0, n_lags, threads)
    validate_gram, validate_cross, validate_squares = claude_gram_opt.gram_setup_boundary(y, x, i_validate, i_test, 0, n_lags, threads)
    setup_seconds = perf_counter() - setup_start
    loop_start = perf_counter()
    weights, steps = claude_gram_opt.gram_boosting_runs(
        train_cross,
        validate_cross,
        train_gram,
        validate_gram,
        train_squares,
        validate_squares,
        delta,
        threads,
    )
    loop_seconds = perf_counter() - loop_start
    return SolverRun("claude_cython_gram", weights, steps, setup_seconds, loop_seconds, perf_counter() - total_start, "ok")


def _weight_comparison(reference: np.ndarray, actual: np.ndarray | None) -> dict:
    if actual is None:
        return {}
    difference = actual - reference
    identical = np.all(np.isclose(actual, reference, atol=1e-10, rtol=0.0), axis=1)
    return {
        "max_abs_weight_difference": float(np.max(np.abs(difference))),
        "relative_weight_error": float(np.linalg.norm(difference) / max(np.linalg.norm(reference), np.finfo(float).tiny)),
        "identical_target_count": int(identical.sum()),
    }


def run(data_path: Path, threads: int, repetitions: int, output_directory: Path) -> list[dict]:
    """Run all five solvers with fixed data and timing boundaries."""
    if threads not in {1, 32}:
        raise ValueError("controlled benchmark threads must be 1 or 32")
    output_directory.mkdir(parents=True, exist_ok=True)
    data = np.load(data_path)
    x = np.ascontiguousarray(data["x"], dtype=np.float64)
    y = np.ascontiguousarray(data["y"], dtype=np.float64)
    i_validate = int(data["i_val"])
    i_test = int(data["i_test"])
    n_lags = int(data["n_lags"])
    delta = float(data["delta"])
    if x.shape != (2, 60_000) or n_lags != 50 or (i_validate, i_test) != (42_000, 51_000):
        raise AssertionError("input is not the controlled Claude workload")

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

    original = all_runs["_original_eelbrain"][-1]
    if original.weights is None:
        raise RuntimeError("original Eelbrain baseline failed")
    rows = []
    weights_to_save = {"original_eelbrain_cython": original.weights}
    for runs in all_runs.values():
        last = runs[-1]
        total_times = np.array([run.total_seconds for run in runs], dtype=np.float64)
        setup_times = np.array([run.setup_seconds for run in runs], dtype=np.float64)
        loop_times = np.array([run.loop_seconds for run in runs], dtype=np.float64)
        comparison = _weight_comparison(original.weights, last.weights)
        row = {
            "dataset_sha256": _sha256(data_path),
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
            "speedup_vs_original": float(np.median([run.total_seconds for run in all_runs["_original_eelbrain"]]) / np.median(total_times)) if last.status == "ok" else None,
            "mean_applied_steps": float(last.steps.mean()) if last.steps is not None else None,
            "status": last.status,
            "detail": last.detail,
            **comparison,
        }
        rows.append(row)
        if last.weights is not None:
            weights_to_save[last.algorithm] = last.weights

    csv_path = output_directory / f"controlled_targets{len(y)}_threads{threads}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "source_data": str(data_path),
        "source_data_sha256": _sha256(data_path),
        "claude_source_commit": "345f4f8f70fb2dc696d9f2b9bbb04fe7178d32dd",
        "boundary_contract": {
            "train_score": [0, i_validate],
            "validation_score": [i_validate, i_test],
            "train_design_start": 0,
            "validation_design_start": 0,
        },
        "warmup_excluded": warmup,
        "eelbrain_version": eelbrain.__version__,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "threads": threads,
    }
    (output_directory / f"controlled_targets{len(y)}_threads{threads}.json").write_text(json.dumps({"metadata": metadata, "rows": rows}, indent=2), encoding="utf-8")
    np.savez_compressed(output_directory / f"controlled_targets{len(y)}_threads{threads}_weights.npz", **weights_to_save)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--threads", type=int, choices=(1, 32), required=True)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output-directory", type=Path, default=REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "controlled" / "results")
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.data, arguments.threads, arguments.repetitions, arguments.output_directory), indent=2))


if __name__ == "__main__":
    main()

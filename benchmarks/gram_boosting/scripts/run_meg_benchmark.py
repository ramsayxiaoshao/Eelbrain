"""Run a bounded story-1/sub-01 L2 benchmark on exact Pipeline inputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter, strftime, time

import numpy as np

DATASET_ROOT = Path("D:/dataset/ds007870")
SPEECH_MODELS_ROOT = Path("C:/linux_project/speech-models")
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
MODEL_TEMPLATE = "gammatone-8 + gammatone-on-8 + word + phoneme + lstm-m4-s000-c6a9d15b08449-{layer}-magnitude + lstm-m4-s000-c6a9d15b08449-{layer}-change"

sys.path.insert(0, str(SPEECH_MODELS_ROOT))

from eelbrain._trf._boosting_opt import boosting_fit
from pipeline import Appleseed

import eelbrain
from eelbrain._trf._boosting import Boosting as EelbrainBoosting
from eelbrain._trf._boosting import SplitResult, package_splits
from eelbrain._trf.shared import DeconvolutionData, lag_window, split_data

sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.gram_boosting.implementations import (
    NUMBA_AVAILABLE,
    fit_gram_boosting,
    fit_shared_partitioned_gram_boosting,
    fit_shared_partitioned_optimized_gram_boosting,
    warm_up_numba,
)
from benchmarks.gram_boosting.implementations.eelbrain_design import (
    lag_design,
    partitioned_problem,
    rows_for_segments,
)
from benchmarks.gram_boosting.implementations.gram_boosting import (
    precompute_gram_statistics,
)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _peak_ram_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    memory = psutil.Process().memory_info()
    return getattr(memory, "peak_wset", memory.rss) / (1024 * 1024)


def _applied_cython_path(steps: list, n_lags: int) -> list[tuple[int, float]]:
    return [
        (step.i_stim * n_lags + step.i_time, float(step.delta))
        for step in steps
        if step.i_stim >= 0 and step.delta
    ]


def _retained_cython_path(
        steps: list,
        n_lags: int,
        final_weights: np.ndarray,
) -> list[tuple[int, float]]:
    """Trim low-level Cython history to the model returned after rollback."""
    path = _applied_cython_path(steps, n_lags)
    final_weights = np.asarray(final_weights).ravel()
    weights = np.zeros_like(final_weights)
    retained_length = 0 if not np.any(final_weights) else None
    for index, (coordinate, update) in enumerate(path, 1):
        weights[coordinate] += update
        if np.allclose(weights, final_weights, rtol=0.0, atol=1e-12):
            retained_length = index
    if retained_length is None:
        raise RuntimeError("Cython history does not reconstruct the returned kernel")
    return path[:retained_length]


def _gram_path(result) -> list[tuple[int, float]]:
    return [(int(coordinate), float(update)) for coordinate, update in result.retained_path]


def _make_evaluator(
        data,
        splits,
        hs: np.ndarray,
        failed: np.ndarray,
        solver_seconds: float,
) -> EelbrainBoosting:
    fit = EelbrainBoosting(data, splits)
    fit.tstart = 0.0
    fit.tstart_h = 0.0
    fit.tstop = 0.5
    fit.selective_stopping = 1
    fit.error = "l2"
    fit.delta = 0.005
    fit.mindelta = None
    fit._i_start = 0
    fit.hs = hs
    fit.n_workers = 1
    fit.t_fit_done = time()
    fit.t_fit_start = fit.t_fit_done - solver_seconds
    fit.split_results = [
        SplitResult(index, split, top_split, failed[index].copy())
        for index, (top_split, split) in enumerate(splits.leaves)
    ]
    return fit


def _evaluate_fit_with_flat_prediction(fit: EelbrainBoosting) -> object:
    """Evaluate while retaining flat predictions for ragged story data."""
    try:
        return fit.evaluate_fit(debug=True)
    except NotImplementedError as error:
        if "package_y_like() for ragged data" not in str(error):
            raise
        return fit.evaluate_fit()


def _to_array(value) -> np.ndarray:
    return np.asarray(getattr(value, "x", value), dtype=np.float64)


def run(
        n_targets: int,
        output_directory: Path,
        epoch: str = "seg1",
        m4_layer: str = "phone",
) -> dict:
    """Run V0 through V3 for a fixed prefix of source vertices."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("V3 benchmark requires Numba; refusing to time the fallback")
    if n_targets not in {1, 8, 32, 128, 512}:
        raise ValueError("n_targets must be one of 1, 8, 32, 128, 512")
    if epoch not in {"seg1", "story"}:
        raise ValueError("epoch must be 'seg1' or 'story'")
    if m4_layer not in {"phone", "current-word", "next-word"}:
        raise ValueError("m4_layer must be 'phone', 'current-word', or 'next-word'")
    model = MODEL_TEMPLATE.format(layer=m4_layer)
    output_directory.mkdir(parents=True, exist_ok=False)
    load_start = perf_counter()
    experiment = Appleseed(DATASET_ROOT, subject="01")
    job = experiment.load_trf_job(
        model,
        0.0,
        0.5,
        estimator="boosting",
        samplingrate=50,
        filter_x="continuous",
        subject="01",
        epoch=epoch,
        raw="ica-20",
        src="ico-4",
        inv="fixed-6-MNE-0",
        parc="ftp",
    )
    data_loading_seconds = perf_counter() - load_start
    response0 = job.y[0] if isinstance(job.y, list) else job.y
    if n_targets > len(response0.source):
        raise ValueError(f"requested {n_targets} targets, only {len(response0.source)} available")
    if isinstance(job.y, list):
        y = [segment.sub(source=slice(0, n_targets)) for segment in job.y]
    else:
        y = job.y.sub(source=slice(0, n_targets))

    preparation_start = perf_counter()
    data = DeconvolutionData(job.xs, y)
    data.flatten()
    flatten_seconds = perf_counter() - preparation_start
    basis_start = perf_counter()
    data.apply_basis(0.05, "hamming")
    basis_seconds = perf_counter() - basis_start
    normalization_start = perf_counter()
    data.normalize("l2")
    normalization_seconds = perf_counter() - normalization_start
    splits = split_data(data.segments, tstep=data.time.tstep, partitions=4, split="time", scheme="k-fold", validate=None, test=1, min_section=None)

    n_xs = [block.n_rows for block in data.x.blocks]
    _, _, starts_by_predictor, stops_by_predictor = lag_window(0.0, 0.5, data.time.tstep, len(n_xs))
    i_start_by_x = np.repeat(starts_by_predictor, n_xs).astype(np.int64)
    i_stop_by_x = np.repeat(stops_by_predictor, n_xs).astype(np.int64)
    n_lags = int(i_stop_by_x[0] - i_start_by_x[0])
    n_coefficients = int(np.sum(i_stop_by_x - i_start_by_x))
    if n_coefficients != 500:
        raise AssertionError(f"expected 500 coefficients, found {n_coefficients}")
    train = package_splits([split.train for _, split in splits.leaves])
    validate = package_splits([split.reserved for _, split in splits.leaves])
    train_and_validate = package_splits([split.train_and_reserved for _, split in splits.leaves])
    numba_warmup_seconds = warm_up_numba()

    # V0: exact unmodified Cython solver, one scalar target and leaf split at a time.
    original_start = perf_counter()
    original_hs = np.empty((len(splits.leaves), n_targets, len(data.x.flat), n_lags), dtype=np.float64)
    original_steps: list[list[list]] = []
    original_failed = np.zeros((len(splits.leaves), n_targets), dtype=bool)
    for split_index in range(len(splits.leaves)):
        target_steps = []
        for target in range(n_targets):
            h, steps = boosting_fit(
                data.y.flat[target], data.x.flat, data.x.pads,
                train[split_index], validate[split_index], train_and_validate[split_index],
                i_start_by_x, i_stop_by_x, 0.005, 0.005, 2, 1,
            )
            original_hs[split_index, target] = h
            target_steps.append(steps)
            initial_validation_error = steps[0].e_test
            original_failed[split_index, target] = not any(
                step.i_step >= 0 and step.e_test < initial_validation_error
                for step in steps[1:]
            )
        original_steps.append(target_steps)
        print(f"V0 original split {split_index + 1}/{len(splits.leaves)} complete", flush=True)
    original_solver_seconds = perf_counter() - original_start

    # V1: each target independently builds dense designs and Gram statistics.
    independent_start = perf_counter()
    independent_hs = np.empty_like(original_hs)
    independent_results = []
    independent_gram_seconds = 0.0
    independent_cross_seconds = 0.0
    independent_solver_seconds = 0.0
    independent_design_seconds = 0.0
    for split_index, (_, split) in enumerate(splits.leaves):
        split_results = []
        for target in range(n_targets):
            design_start = perf_counter()
            problem = partitioned_problem(
                data.x.flat, data.y.flat[target], data.x.pads,
                split.train, split.reserved, split.train_and_reserved,
                i_start_by_x, i_stop_by_x,
            )
            independent_design_seconds += perf_counter() - design_start
            statistics = precompute_gram_statistics(problem)
            independent_gram_seconds += statistics.precomputation_seconds
            independent_cross_seconds += statistics.cross_product_seconds
            solver_start = perf_counter()
            result = fit_gram_boosting(problem, delta=0.005, mindelta=0.005, selective_stopping=1, statistics=statistics)
            independent_solver_seconds += perf_counter() - solver_start
            independent_hs[split_index, target] = result.weights.reshape((len(data.x.flat), n_lags))
            split_results.append(result)
        independent_results.append(split_results)
        print(f"V1 independent Gram split {split_index + 1}/{len(splits.leaves)} complete", flush=True)
    independent_total_seconds = perf_counter() - independent_start

    # V2: build each split design once and share all design-only statistics.
    shared_start = perf_counter()
    shared_hs = np.empty_like(original_hs)
    shared_results = []
    shared_gram_seconds = 0.0
    shared_cross_seconds = 0.0
    shared_solver_seconds = 0.0
    shared_design_seconds = 0.0
    for split_index, (_, split) in enumerate(splits.leaves):
        design_start = perf_counter()
        candidate_train, train_rows, groups = lag_design(data.x.flat, data.x.pads, split.train, i_start_by_x, i_stop_by_x)
        update_union, union_rows, _ = lag_design(data.x.flat, data.x.pads, split.train_and_reserved, i_start_by_x, i_stop_by_x)
        union_lookup = {int(row): index for index, row in enumerate(union_rows)}
        update_train = update_union[[union_lookup[int(row)] for row in train_rows]]
        validate_rows = rows_for_segments(split.reserved)
        update_validate = update_union[[union_lookup[int(row)] for row in validate_rows]]
        shared_design_seconds += perf_counter() - design_start
        solver_start = perf_counter()
        shared = fit_shared_partitioned_gram_boosting(
            candidate_train,
            update_train,
            data.y.flat[:, train_rows].T,
            update_validate,
            data.y.flat[:, validate_rows].T,
            groups,
            delta=0.005,
            mindelta=0.005,
            selective_stopping=1,
        )
        elapsed = perf_counter() - solver_start
        shared_gram_seconds += shared.gram_seconds
        shared_cross_seconds += shared.cross_product_seconds
        shared_solver_seconds += elapsed - shared.gram_seconds - shared.cross_product_seconds
        for target, result in enumerate(shared.results):
            shared_hs[split_index, target] = result.weights.reshape((len(data.x.flat), n_lags))
        shared_results.append(list(shared.results))
        print(f"V2 shared Gram split {split_index + 1}/{len(splits.leaves)} complete", flush=True)
    shared_total_seconds = perf_counter() - shared_start

    # V3: row-contiguous Gram updates and allocation-free Numba candidate scans.
    optimized_start = perf_counter()
    optimized_hs = np.empty_like(original_hs)
    optimized_results = []
    optimized_gram_seconds = 0.0
    optimized_cross_seconds = 0.0
    optimized_solver_seconds = 0.0
    optimized_design_seconds = 0.0
    for split_index, (_, split) in enumerate(splits.leaves):
        design_start = perf_counter()
        candidate_train, train_rows, groups = lag_design(data.x.flat, data.x.pads, split.train, i_start_by_x, i_stop_by_x)
        update_union, union_rows, _ = lag_design(data.x.flat, data.x.pads, split.train_and_reserved, i_start_by_x, i_stop_by_x)
        union_lookup = {int(row): index for index, row in enumerate(union_rows)}
        update_train = update_union[[union_lookup[int(row)] for row in train_rows]]
        validate_rows = rows_for_segments(split.reserved)
        update_validate = update_union[[union_lookup[int(row)] for row in validate_rows]]
        optimized_design_seconds += perf_counter() - design_start
        solver_start = perf_counter()
        optimized = fit_shared_partitioned_optimized_gram_boosting(
            candidate_train,
            update_train,
            data.y.flat[:, train_rows].T,
            update_validate,
            data.y.flat[:, validate_rows].T,
            groups,
            delta=0.005,
            mindelta=0.005,
            selective_stopping=1,
        )
        elapsed = perf_counter() - solver_start
        optimized_gram_seconds += optimized.gram_seconds
        optimized_cross_seconds += optimized.cross_product_seconds
        optimized_solver_seconds += elapsed - optimized.gram_seconds - optimized.cross_product_seconds
        for target, result in enumerate(optimized.results):
            optimized_hs[split_index, target] = result.weights.reshape((len(data.x.flat), n_lags))
        optimized_results.append(list(optimized.results))
        print(f"V3 optimized Gram split {split_index + 1}/{len(splits.leaves)} complete", flush=True)
    optimized_total_seconds = perf_counter() - optimized_start

    path_agreement_independent = True
    path_agreement_shared = True
    path_agreement_optimized = True
    failure_agreement_independent = True
    failure_agreement_shared = True
    failure_agreement_optimized = True
    path_mismatches = []
    iteration_rows = []
    vertex_rows = []
    for split_index in range(len(splits.leaves)):
        top_split, split = splits.leaves[split_index]
        for target in range(n_targets):
            original_path = _retained_cython_path(
                original_steps[split_index][target],
                n_lags,
                original_hs[split_index, target],
            )
            independent_path = _gram_path(independent_results[split_index][target])
            shared_path = _gram_path(shared_results[split_index][target])
            optimized_path = _gram_path(optimized_results[split_index][target])
            independent_failed = independent_results[split_index][target].failed
            shared_failed = shared_results[split_index][target].failed
            optimized_failed = optimized_results[split_index][target].failed
            failure_agreement_independent &= bool(original_failed[split_index, target]) == independent_failed
            failure_agreement_shared &= bool(original_failed[split_index, target]) == shared_failed
            failure_agreement_optimized &= bool(original_failed[split_index, target]) == optimized_failed
            if not original_failed[split_index, target]:
                path_agreement_independent &= original_path == independent_path
                path_agreement_shared &= original_path == shared_path
                path_agreement_optimized &= original_path == optimized_path
            if not original_failed[split_index, target] and (original_path != independent_path or original_path != shared_path or original_path != optimized_path):
                path_mismatches.append({
                    "split_index": split_index,
                    "target_index": target,
                    "original_path": original_path,
                    "independent_path": independent_path,
                    "shared_path": shared_path,
                    "optimized_path": optimized_path,
                })
            vertex_rows.append({
                "level": "fold",
                "target_index": target,
                "test_partition": top_split.i_reserved,
                "validation_partition": split.i_reserved,
                "algorithm": "original_l2",
                "iterations": len(original_path),
                "nonzero_coefficients": int(np.count_nonzero(original_hs[split_index, target])),
                "max_abs_weight_difference": 0.0,
                "status": "failed_validation" if original_failed[split_index, target] else "ok",
            })
            for algorithm, result, weights in (
                ("independent_gram_l2", independent_results[split_index][target], independent_hs[split_index, target]),
                ("shared_gram_l2", shared_results[split_index][target], shared_hs[split_index, target]),
                ("optimized_gram_l2", optimized_results[split_index][target], optimized_hs[split_index, target]),
            ):
                vertex_rows.append({
                    "level": "fold",
                    "target_index": target,
                    "test_partition": top_split.i_reserved,
                    "validation_partition": split.i_reserved,
                    "algorithm": algorithm,
                    "iterations": len(result.retained_path),
                    "nonzero_coefficients": int(np.count_nonzero(weights)),
                    "max_abs_weight_difference": float(np.max(np.abs(weights - original_hs[split_index, target]))),
                    "status": "failed_validation" if result.failed else "ok",
                })
            if target == 0 and split_index == 0:
                for algorithm, steps in (
                    ("original_l2", original_steps[0][0]),
                    ("independent_gram_l2", independent_results[0][0].trace),
                    ("shared_gram_l2", shared_results[0][0].trace),
                    ("optimized_gram_l2", optimized_results[0][0].trace),
                ):
                    for iteration, step in enumerate(steps):
                        if algorithm == "original_l2":
                            coordinate = None if step.i_stim < 0 else step.i_stim * n_lags + step.i_time
                            direction = int(np.sign(step.delta))
                            training_error = step.e_train
                            validation_error = step.e_test
                            stopping_reason = ""
                            delta_value = abs(step.delta)
                        else:
                            coordinate = step.selected_coordinate
                            direction = step.selected_direction
                            training_error = step.training_error
                            validation_error = step.validation_error
                            stopping_reason = step.stopping_reason or ""
                            delta_value = step.delta
                        iteration_rows.append({
                            "algorithm": algorithm,
                            "iteration": iteration,
                            "delta": delta_value,
                            "selected_coordinate": coordinate,
                            "selected_direction": direction,
                            "training_error": training_error,
                            "validation_error": validation_error,
                            "stopping_reason": stopping_reason,
                        })

    independent_failed = np.array([[result.failed for result in split] for split in independent_results])
    shared_failed = np.array([[result.failed for result in split] for split in shared_results])
    optimized_failed = np.array([[result.failed for result in split] for split in optimized_results])
    successful = ~original_failed
    original_successful = original_hs[successful]
    independent_successful = independent_hs[successful]
    shared_successful = shared_hs[successful]
    optimized_successful = optimized_hs[successful]
    max_independent_difference = float(np.max(np.abs(independent_successful - original_successful)))
    max_shared_difference = float(np.max(np.abs(shared_successful - original_successful)))
    max_optimized_difference = float(np.max(np.abs(optimized_successful - original_successful)))
    relative_independent_error = float(np.linalg.norm(independent_successful - original_successful) / max(np.linalg.norm(original_successful), np.finfo(float).tiny))
    relative_shared_error = float(np.linalg.norm(shared_successful - original_successful) / max(np.linalg.norm(original_successful), np.finfo(float).tiny))
    relative_optimized_error = float(np.linalg.norm(optimized_successful - original_successful) / max(np.linalg.norm(original_successful), np.finfo(float).tiny))

    original_fit = _make_evaluator(data, splits, original_hs, original_failed, original_solver_seconds)
    independent_fit = _make_evaluator(data, splits, independent_hs, independent_failed, independent_total_seconds)
    shared_fit = _make_evaluator(data, splits, shared_hs, shared_failed, shared_total_seconds)
    optimized_fit = _make_evaluator(data, splits, optimized_hs, optimized_failed, optimized_total_seconds)
    original_result = _evaluate_fit_with_flat_prediction(original_fit)
    independent_result = _evaluate_fit_with_flat_prediction(independent_fit)
    shared_result = _evaluate_fit_with_flat_prediction(shared_fit)
    optimized_result = _evaluate_fit_with_flat_prediction(optimized_fit)
    prediction_rmse_independent = float(np.sqrt(np.mean(np.square(independent_fit.y_pred - original_fit.y_pred))))
    prediction_rmse_shared = float(np.sqrt(np.mean(np.square(shared_fit.y_pred - original_fit.y_pred))))
    prediction_rmse_optimized = float(np.sqrt(np.mean(np.square(optimized_fit.y_pred - original_fit.y_pred))))

    retained_original_lengths = [
        [
            len(_retained_cython_path(steps, n_lags, original_hs[split_index, target]))
            for target, steps in enumerate(split)
        ]
        for split_index, split in enumerate(original_steps)
    ]
    mean_original_iterations = float(np.mean(retained_original_lengths))
    mean_independent_iterations = float(np.mean([[len(result.retained_path) for result in split] for split in independent_results]))
    mean_shared_iterations = float(np.mean([[len(result.retained_path) for result in split] for split in shared_results]))
    mean_optimized_iterations = float(np.mean([[len(result.retained_path) for result in split] for split in optimized_results]))
    common = {
        "experiment_id": f"real_sub01_{'allstories' if epoch == 'story' else 'story1'}_m4_{m4_layer.replace('-', '_')}_targets{n_targets}",
        "dataset": "ds007870",
        "participant": "sub-01",
        "story": "all" if epoch == "story" else "1",
        "loss": "l2",
        "n_time_points": data.n_times_flat,
        "n_predictor_channels": len(data.x.flat),
        "n_lags": n_lags,
        "n_coefficients": n_coefficients,
        "n_targets": n_targets,
        "n_partitions": 4,
        "n_solver_runs": len(splits.leaves) * n_targets,
        "cpu_workers": 1,
        "blas_threads": os.environ.get("MKL_NUM_THREADS", os.environ.get("OPENBLAS_NUM_THREADS", "unknown")),
        "dtype": "float64",
        "cache_mode": "warm_preprocessing",
        "repetition": 1,
        "data_loading_time_seconds": data_loading_seconds,
        "predictor_preparation_time_seconds": flatten_seconds,
        "basis_preparation_time_seconds": basis_seconds,
        "normalization_time_seconds": normalization_seconds,
        "peak_ram_mb": _peak_ram_mb(),
        "status": "ok",
    }
    benchmark_rows = [
        common | {
            "algorithm": "original_eelbrain_l2",
            "mean_iterations": mean_original_iterations,
            "design_time_seconds": 0.0,
            "gram_time_seconds": 0.0,
            "cross_product_time_seconds": 0.0,
            "solver_time_seconds": original_solver_seconds,
            "total_time_seconds": original_solver_seconds,
        },
        common | {
            "algorithm": "independent_gram_l2",
            "mean_iterations": mean_independent_iterations,
            "design_time_seconds": independent_design_seconds,
            "gram_time_seconds": independent_gram_seconds,
            "cross_product_time_seconds": independent_cross_seconds,
            "solver_time_seconds": independent_solver_seconds,
            "total_time_seconds": independent_total_seconds,
        },
        common | {
            "algorithm": "shared_gram_l2",
            "mean_iterations": mean_shared_iterations,
            "design_time_seconds": shared_design_seconds,
            "gram_time_seconds": shared_gram_seconds,
            "cross_product_time_seconds": shared_cross_seconds,
            "solver_time_seconds": shared_solver_seconds,
            "total_time_seconds": shared_total_seconds,
        },
        common | {
            "algorithm": "optimized_gram_l2",
            "mean_iterations": mean_optimized_iterations,
            "design_time_seconds": optimized_design_seconds,
            "gram_time_seconds": optimized_gram_seconds,
            "cross_product_time_seconds": optimized_cross_seconds,
            "solver_time_seconds": optimized_solver_seconds,
            "total_time_seconds": optimized_total_seconds,
        },
    ]
    equivalence = {
        "max_abs_weight_difference_independent": max_independent_difference,
        "max_abs_weight_difference_shared": max_shared_difference,
        "relative_weight_error_independent": relative_independent_error,
        "relative_weight_error_shared": relative_shared_error,
        "max_abs_weight_difference_optimized": max_optimized_difference,
        "relative_weight_error_optimized": relative_optimized_error,
        "prediction_rmse_independent": prediction_rmse_independent,
        "prediction_rmse_shared": prediction_rmse_shared,
        "prediction_rmse_optimized": prediction_rmse_optimized,
        "path_agreement_independent": path_agreement_independent,
        "path_agreement_shared": path_agreement_shared,
        "path_agreement_optimized": path_agreement_optimized,
        "failure_agreement_independent": failure_agreement_independent,
        "failure_agreement_shared": failure_agreement_shared,
        "failure_agreement_optimized": failure_agreement_optimized,
        "n_failed_original_runs": int(original_failed.sum()),
        "n_failed_independent_runs": int(independent_failed.sum()),
        "n_failed_shared_runs": int(shared_failed.sum()),
        "n_failed_optimized_runs": int(optimized_failed.sum()),
        "held_out_r_max_abs_difference_independent": float(np.max(np.abs(_to_array(independent_result.r) - _to_array(original_result.r)))),
        "held_out_r_max_abs_difference_shared": float(np.max(np.abs(_to_array(shared_result.r) - _to_array(original_result.r)))),
        "held_out_r_max_abs_difference_optimized": float(np.max(np.abs(_to_array(optimized_result.r) - _to_array(original_result.r)))),
        "l2_proportion_explained_max_abs_difference_independent": float(np.max(np.abs(_to_array(independent_result.proportion_explained) - _to_array(original_result.proportion_explained)))),
        "l2_proportion_explained_max_abs_difference_shared": float(np.max(np.abs(_to_array(shared_result.proportion_explained) - _to_array(original_result.proportion_explained)))),
        "l2_proportion_explained_max_abs_difference_optimized": float(np.max(np.abs(_to_array(optimized_result.proportion_explained) - _to_array(original_result.proportion_explained)))),
    }
    metadata = {
        "eelbrain_version": eelbrain.__version__,
        "eelbrain_git_commit": "fe0d3a432e6505199d38a52ec3c74e2d400002fe",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "numba_version": version("numba"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "numba_warmup_seconds_excluded": numba_warmup_seconds,
        "dataset_root": str(DATASET_ROOT),
        "predictor_root": str(DATASET_ROOT / "derivatives" / "predictors"),
        "model": model,
        "epoch": epoch,
        "m4_layer": m4_layer,
        "target_selection": f"first {n_targets} source indices",
        "response_shape": [list(segment.shape) for segment in y] if isinstance(y, list) else list(y.shape),
        "settings": {"sampling_rate_hz": 50, "tstart_seconds": 0.0, "tstop_seconds": 0.5, "basis_seconds": 0.05, "basis_window": "hamming", "partitions": 4, "selective_stopping": 1, "error": "l2", "delta": 0.005, "mindelta": 0.005},
        "equivalence": equivalence,
        "path_mismatches": path_mismatches[:10],
    }
    _write_csv(output_directory / "benchmark_summary.csv", benchmark_rows)
    _write_csv(output_directory / "vertex_results.csv", vertex_rows)
    _write_csv(output_directory / "iteration_trace.csv", iteration_rows)
    (output_directory / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if path_mismatches:
        print(json.dumps({"first_path_mismatch": path_mismatches[0]}, indent=2), flush=True)
    if (
            max_independent_difference > 1e-10
            or max_shared_difference > 1e-10
            or max_optimized_difference > 1e-10
            or not path_agreement_independent
            or not path_agreement_shared
            or not path_agreement_optimized
            or not failure_agreement_independent
            or not failure_agreement_shared
            or not failure_agreement_optimized
    ):
        raise RuntimeError(f"numerical equivalence failed: {equivalence}")
    return {"output_directory": str(output_directory), "benchmark": benchmark_rows, "equivalence": equivalence}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=int, default=1)
    parser.add_argument("--epoch", choices=("seg1", "story"), default="seg1")
    parser.add_argument("--m4-layer", choices=("phone", "current-word", "next-word"), default="phone")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if arguments.output is None:
        stamp = strftime("%Y%m%d-%H%M%S")
        story = "allstories" if arguments.epoch == "story" else "story1"
        layer = arguments.m4_layer.replace("-", "_")
        output = REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "results" / f"real_sub01_{story}_m4_{layer}_targets{arguments.targets}_{stamp}"
    else:
        output = arguments.output
    print(json.dumps(run(arguments.targets, output, arguments.epoch, arguments.m4_layer), indent=2))


if __name__ == "__main__":
    main()

"""Adapters exposing all controlled benchmark solvers through one contract."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from benchmarks.gram_boosting.implementations.optimized_gram_boosting import (
    OptimizedGramStatistics,
    fit_optimized_gram_boosting,
)

from .design import FloatArray, dense_statistics
from .numba_kernels import full_loop_fit, implicit_statistics

IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SolverRun:
    """One controlled solver result and non-overlapping timings."""

    algorithm: str
    weights: FloatArray | None
    steps: IntArray | None
    setup_seconds: float
    loop_seconds: float
    total_seconds: float
    status: str
    detail: str = ""


def codex_v3_dense(
        x: FloatArray,
        y: FloatArray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        delta: float,
        threads: int,
) -> SolverRun:
    """Original Codex V3: dense setup plus Python per-target state machine."""
    total_start = perf_counter()
    statistics = dense_statistics(x, y, i_validate, i_test, n_lags, threads)
    setup_seconds = statistics.design_seconds + statistics.gram_seconds + statistics.cross_seconds
    loop_start = perf_counter()
    groups = np.repeat(np.arange(x.shape[0], dtype=np.int64), n_lags)
    results = []
    for target in range(y.shape[0]):
        target_statistics = OptimizedGramStatistics(
            statistics.train_gram_rows.diagonal().copy(),
            statistics.train_gram_rows,
            statistics.train_gram_rows,
            statistics.train_cross_rows[target],
            statistics.train_cross_rows[target],
            float(statistics.train_sum_squares[target]),
            statistics.validate_gram_rows,
            statistics.validate_cross_rows[target],
            float(statistics.validate_sum_squares[target]),
        )
        results.append(fit_optimized_gram_boosting(
            target_statistics,
            groups,
            delta=delta,
            mindelta=delta,
            selective_stopping=0,
        ))
    loop_seconds = perf_counter() - loop_start
    weights = np.ascontiguousarray(np.vstack([result.weights for result in results]))
    steps = np.asarray([result.n_iterations for result in results], dtype=np.int64)
    return SolverRun("codex_v3_numba", weights, steps, setup_seconds, loop_seconds, perf_counter() - total_start, "ok")


def codex_full_loop_dense(
        x: FloatArray,
        y: FloatArray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        delta: float,
        threads: int,
) -> SolverRun:
    """Dense BLAS setup plus full-loop Numba target parallelism."""
    total_start = perf_counter()
    statistics = dense_statistics(x, y, i_validate, i_test, n_lags, threads)
    setup_seconds = statistics.design_seconds + statistics.gram_seconds + statistics.cross_seconds
    loop_start = perf_counter()
    weights, steps, _ = full_loop_fit(statistics, delta, threads)
    loop_seconds = perf_counter() - loop_start
    return SolverRun("codex_full_loop_numba", weights, steps, setup_seconds, loop_seconds, perf_counter() - total_start, "ok")


def codex_implicit_design(
        x: FloatArray,
        y: FloatArray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        delta: float,
        threads: int,
) -> SolverRun:
    """Implicit Numba statistics plus full-loop Numba boosting."""
    total_start = perf_counter()
    statistics = implicit_statistics(x, y, i_validate, i_test, n_lags, threads)
    setup_seconds = statistics.gram_seconds
    loop_start = perf_counter()
    weights, steps, _ = full_loop_fit(statistics, delta, threads)
    loop_seconds = perf_counter() - loop_start
    return SolverRun("codex_implicit_design_numba", weights, steps, setup_seconds, loop_seconds, perf_counter() - total_start, "ok")

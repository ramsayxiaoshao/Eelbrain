"""Boundary-explicit lagged designs and dense Gram statistics."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ControlledStatistics:
    """Common FP64 statistics for all controlled Gram solvers."""

    train_gram_rows: FloatArray
    train_cross_rows: FloatArray
    train_sum_squares: FloatArray
    validate_gram_rows: FloatArray
    validate_cross_rows: FloatArray
    validate_sum_squares: FloatArray
    design_seconds: float
    gram_seconds: float
    cross_seconds: float


def lag_design(
        x: FloatArray,
        score_start: int,
        score_stop: int,
        n_lags: int,
        design_start: int,
) -> FloatArray:
    """Build a lag design while separating scored rows from restart boundary.

    ``design_start`` is the start of the merged convolution segment. For the
    controlled validation interval this is 0, not ``score_start=i_val``.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    n_predictors, n_times = x.shape
    if not 0 <= design_start <= score_start <= score_stop <= n_times:
        raise ValueError("invalid design/score interval")
    design = np.zeros((score_stop - score_start, n_predictors * n_lags), dtype=np.float64)
    for predictor in range(n_predictors):
        for lag in range(n_lags):
            first_time = max(score_start, design_start + lag)
            if first_time < score_stop:
                coordinate = predictor * n_lags + lag
                design[first_time - score_start:, coordinate] = x[predictor, first_time - lag:score_stop - lag]
    return design


def dense_statistics(
        x: FloatArray,
        y: FloatArray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        threads: int,
) -> ControlledStatistics:
    """Build boundary-correct dense designs and row-contiguous statistics."""
    design_start = perf_counter()
    train_design = lag_design(x, 0, i_validate, n_lags, 0)
    validate_design = lag_design(x, i_validate, i_test, n_lags, 0)
    design_seconds = perf_counter() - design_start
    with threadpool_limits(limits=threads):
        gram_start = perf_counter()
        train_gram_rows = np.ascontiguousarray((train_design.T @ train_design).T)
        validate_gram_rows = np.ascontiguousarray((validate_design.T @ validate_design).T)
        gram_seconds = perf_counter() - gram_start
        cross_start = perf_counter()
        train_cross_rows = np.ascontiguousarray(y[:, :i_validate] @ train_design)
        validate_cross_rows = np.ascontiguousarray(y[:, i_validate:i_test] @ validate_design)
        train_sum_squares = np.ascontiguousarray(np.einsum("ij,ij->i", y[:, :i_validate], y[:, :i_validate]))
        validate_sum_squares = np.ascontiguousarray(np.einsum("ij,ij->i", y[:, i_validate:i_test], y[:, i_validate:i_test]))
        cross_seconds = perf_counter() - cross_start
    return ControlledStatistics(
        train_gram_rows,
        train_cross_rows,
        train_sum_squares,
        validate_gram_rows,
        validate_cross_rows,
        validate_sum_squares,
        design_seconds,
        gram_seconds,
        cross_seconds,
    )

"""Full-loop and implicit-design Numba kernels for the controlled benchmark."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

from .design import ControlledStatistics, FloatArray


@njit(cache=True, parallel=True)
def _full_loop(
        train_cross: FloatArray,
        validate_cross: FloatArray,
        train_gram: FloatArray,
        validate_gram: FloatArray,
        train_error0: FloatArray,
        validate_error0: FloatArray,
        delta: float,
        max_steps: int,
):
    """Compile the complete selective_stopping=0 state machine."""
    n_targets, n_coefficients = train_cross.shape
    weights = np.zeros((n_targets, n_coefficients), dtype=np.float64)
    current_weights = np.zeros((n_targets, n_coefficients), dtype=np.float64)
    candidate_q = train_cross.copy()
    validation_q = validate_cross.copy()
    n_steps = np.zeros(n_targets, dtype=np.int64)
    failed = np.ones(n_targets, dtype=np.bool_)
    for target in prange(n_targets):
        training_error = train_error0[target]
        validation_error = validate_error0[target]
        best_validation_error = np.inf
        previous_validation_error = np.inf
        previous_validation_error_2 = np.inf
        previous_coordinate = -1
        previous_update = 0.0
        for step in range(max_steps):
            if validation_error < best_validation_error:
                best_validation_error = validation_error
                for coordinate in range(n_coefficients):
                    weights[target, coordinate] = current_weights[target, coordinate]
                if step > 0:
                    failed[target] = False
            elif validation_error > previous_validation_error and step >= 2:
                if step > 10 and validation_error > previous_validation_error_2:
                    break
            previous_validation_error_2 = previous_validation_error
            previous_validation_error = validation_error

            best_error = np.inf
            best_coordinate = -1
            best_update = 0.0
            for coordinate in range(n_coefficients):
                quadratic = delta * delta * train_gram[coordinate, coordinate]
                linear = 2.0 * delta * candidate_q[target, coordinate]
                error_add = training_error - linear + quadratic
                error_sub = training_error + linear + quadratic
                if error_add > error_sub:
                    candidate_error = error_sub
                    update = -delta
                else:
                    candidate_error = error_add
                    update = delta
                if candidate_error < best_error:
                    best_error = candidate_error
                    best_coordinate = coordinate
                    best_update = update
            if best_error > training_error:
                break
            if best_coordinate == previous_coordinate and best_update == -previous_update:
                break

            validation_error += (
                -2.0 * best_update * validation_q[target, best_coordinate]
                + best_update * best_update * validate_gram[best_coordinate, best_coordinate]
            )
            for coordinate in range(n_coefficients):
                candidate_q[target, coordinate] -= best_update * train_gram[best_coordinate, coordinate]
                validation_q[target, coordinate] -= best_update * validate_gram[best_coordinate, coordinate]
            current_weights[target, best_coordinate] += best_update
            training_error = best_error
            previous_coordinate = best_coordinate
            previous_update = best_update
            n_steps[target] += 1
        else:
            n_steps[target] = -max_steps
    return weights, n_steps, failed


@njit(cache=True, parallel=True)
def _implicit_interval_statistics(
        x: FloatArray,
        y: FloatArray,
        score_start: int,
        score_stop: int,
        design_start: int,
        n_lags: int,
):
    """Compute X'X, YX and Y'Y without materializing lagged X."""
    n_predictors = x.shape[0]
    n_targets = y.shape[0]
    n_coefficients = n_predictors * n_lags
    gram = np.zeros((n_coefficients, n_coefficients), dtype=np.float64)
    cross = np.zeros((n_targets, n_coefficients), dtype=np.float64)
    sum_squares = np.zeros(n_targets, dtype=np.float64)
    for first in prange(n_coefficients):
        first_predictor = first // n_lags
        first_lag = first % n_lags
        for second in range(first, n_coefficients):
            second_predictor = second // n_lags
            second_lag = second % n_lags
            start = score_start
            start = max(start, design_start + first_lag)
            start = max(start, design_start + second_lag)
            value = 0.0
            for sample in range(start, score_stop):
                value += x[first_predictor, sample - first_lag] * x[second_predictor, sample - second_lag]
            gram[first, second] = value
            gram[second, first] = value
    for target in prange(n_targets):
        value = 0.0
        for sample in range(score_start, score_stop):
            value += y[target, sample] * y[target, sample]
        sum_squares[target] = value
        for coordinate in range(n_coefficients):
            predictor = coordinate // n_lags
            lag = coordinate % n_lags
            start = score_start
            start = max(start, design_start + lag)
            value = 0.0
            for sample in range(start, score_stop):
                value += y[target, sample] * x[predictor, sample - lag]
            cross[target, coordinate] = value
    return gram, cross, sum_squares


def full_loop_fit(
        statistics: ControlledStatistics,
        delta: float,
        threads: int,
        max_steps: int = 100_000,
):
    """Set Numba threads and execute the compiled complete state machine."""
    set_num_threads(threads)
    return _full_loop(
        statistics.train_cross_rows,
        statistics.validate_cross_rows,
        statistics.train_gram_rows,
        statistics.validate_gram_rows,
        statistics.train_sum_squares,
        statistics.validate_sum_squares,
        delta,
        max_steps,
    )


def implicit_statistics(
        x: FloatArray,
        y: FloatArray,
        i_validate: int,
        i_test: int,
        n_lags: int,
        threads: int,
) -> ControlledStatistics:
    """Compute boundary-correct train/validation statistics without dense X."""
    set_num_threads(threads)
    train_start = perf_counter()
    train_gram, train_cross, train_squares = _implicit_interval_statistics(x, y, 0, i_validate, 0, n_lags)
    train_seconds = perf_counter() - train_start
    validate_start = perf_counter()
    validate_gram, validate_cross, validate_squares = _implicit_interval_statistics(x, y, i_validate, i_test, 0, n_lags)
    validate_seconds = perf_counter() - validate_start
    return ControlledStatistics(
        np.ascontiguousarray(train_gram),
        np.ascontiguousarray(train_cross),
        np.ascontiguousarray(train_squares),
        np.ascontiguousarray(validate_gram),
        np.ascontiguousarray(validate_cross),
        np.ascontiguousarray(validate_squares),
        0.0,
        train_seconds + validate_seconds,
        0.0,
    )


def warm_up_numba() -> float:
    """Compile both kernels outside measured intervals."""
    previous_threads = get_num_threads()
    set_num_threads(1)
    x = np.ascontiguousarray(np.arange(24, dtype=np.float64).reshape(2, 12))
    y = np.ascontiguousarray(np.arange(36, dtype=np.float64).reshape(3, 12))
    start = perf_counter()
    gram, cross, squares = _implicit_interval_statistics(x, y, 0, 8, 0, 3)
    _full_loop(cross, cross, gram, gram, squares, squares, 0.005, 10)
    set_num_threads(previous_threads)
    return perf_counter() - start

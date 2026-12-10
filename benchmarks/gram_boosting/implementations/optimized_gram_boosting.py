"""Numba-accelerated, contiguous-memory Gram L2 boosting backend."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from .common import BoostingResult, FloatArray, IntArray, run_boosting
from .shared_gram_boosting import SharedGramResult

try:
    from numba import njit
except ImportError:  # pragma: no cover - exercised by the NumPy-only test env
    njit = None


BoolArray = NDArray[np.bool_]
NUMBA_AVAILABLE = njit is not None


def _compile(function):
    if njit is None:
        return function
    return njit(cache=True)(function)


@_compile
def _select_candidate_kernel(
        candidate_q: FloatArray,
        candidate_diagonal: FloatArray,
        training_error: float,
        delta: float,
        active: BoolArray,
) -> tuple[int, int, float]:
    """Select one update without allocating candidate-error arrays."""
    best_error = np.inf
    best_coordinate = -1
    best_direction = 0
    for coordinate in range(candidate_q.shape[0]):
        if not active[coordinate]:
            continue
        quadratic = delta * delta * candidate_diagonal[coordinate]
        linear = 2.0 * delta * candidate_q[coordinate]
        error_add = training_error - linear + quadratic
        error_sub = training_error + linear + quadratic
        if error_add > error_sub:
            error = error_sub
            direction = -1
        else:
            error = error_add
            direction = 1
        if error < best_error:
            best_error = error
            best_coordinate = coordinate
            best_direction = direction
    return best_coordinate, best_direction, best_error


@_compile
def _apply_update_kernel(
        weights: FloatArray,
        candidate_q: FloatArray,
        update_q: FloatArray,
        validation_q: FloatArray,
        candidate_update_rows: FloatArray,
        update_gram_rows: FloatArray,
        validation_gram_rows: FloatArray,
        training_error: float,
        validation_error: float,
        coordinate: int,
        update: float,
        has_validation: bool,
) -> tuple[float, float]:
    """Update all state in place using contiguous selected-coordinate rows."""
    training_error += (
        -2.0 * update * update_q[coordinate]
        + update * update * update_gram_rows[coordinate, coordinate]
    )
    for index in range(candidate_q.shape[0]):
        candidate_q[index] -= update * candidate_update_rows[coordinate, index]
        update_q[index] -= update * update_gram_rows[coordinate, index]
    if has_validation:
        validation_error += (
            -2.0 * update * validation_q[coordinate]
            + update * update * validation_gram_rows[coordinate, coordinate]
        )
        for index in range(validation_q.shape[0]):
            validation_q[index] -= update * validation_gram_rows[coordinate, index]
    weights[coordinate] += update
    return training_error, validation_error


@dataclass(frozen=True)
class OptimizedGramStatistics:
    """Row-oriented statistics used by the optimized scalar backend."""

    candidate_diagonal: FloatArray
    candidate_update_rows: FloatArray
    update_gram_rows: FloatArray
    candidate_response: FloatArray
    update_response: FloatArray
    response_sum_squares: float
    validation_gram_rows: FloatArray
    validation_response: FloatArray
    validation_sum_squares: float

    def __post_init__(self) -> None:
        arrays = (
            self.candidate_diagonal,
            self.candidate_update_rows,
            self.update_gram_rows,
            self.candidate_response,
            self.update_response,
            self.validation_gram_rows,
            self.validation_response,
        )
        if not all(array.dtype == np.float64 and array.flags.c_contiguous for array in arrays):
            raise ValueError("optimized statistics must be C-contiguous float64 arrays")


@dataclass(frozen=True)
class OptimizedSharedGramResult(SharedGramResult):
    """Shared V3 results with layout and engine metadata."""

    layout_seconds: float = 0.0
    engine: str = "numba" if NUMBA_AVAILABLE else "python-fallback"


class _OptimizedGramBackend:
    """Allocation-free candidate selection and in-place q updates."""

    def __init__(self, statistics: OptimizedGramStatistics):
        self.statistics = statistics
        self.weights = np.zeros(len(statistics.candidate_diagonal), dtype=np.float64)
        self._candidate_q = statistics.candidate_response.copy()
        self._update_q = statistics.update_response.copy()
        self._validation_q = statistics.validation_response.copy()
        self._training_error = statistics.response_sum_squares
        self._validation_error = statistics.validation_sum_squares
        self._has_validation = bool(np.isfinite(self._validation_error))

    @property
    def training_error(self) -> float:
        return self._training_error

    @property
    def validation_error(self) -> float:
        return self._validation_error

    def candidate_errors(self, delta: float) -> tuple[FloatArray, FloatArray]:
        """Materialize scores only for audit traces that explicitly request them."""
        quadratic = delta * delta * self.statistics.candidate_diagonal
        linear = 2.0 * delta * self._candidate_q
        return self._training_error - linear + quadratic, self._training_error + linear + quadratic

    def select_candidate(self, delta: float, active: BoolArray) -> tuple[int, int, float]:
        return _select_candidate_kernel(
            self._candidate_q,
            self.statistics.candidate_diagonal,
            self._training_error,
            delta,
            np.ascontiguousarray(active),
        )

    def apply(self, coordinate: int, update: float) -> None:
        self._training_error, self._validation_error = _apply_update_kernel(
            self.weights,
            self._candidate_q,
            self._update_q,
            self._validation_q,
            self.statistics.candidate_update_rows,
            self.statistics.update_gram_rows,
            self.statistics.validation_gram_rows,
            self._training_error,
            self._validation_error,
            coordinate,
            update,
            self._has_validation,
        )


def warm_up_numba() -> float:
    """Compile V3 kernels once; return warm-up time excluded from benchmarks."""
    start = perf_counter()
    vector = np.ones(2, dtype=np.float64)
    matrix = np.eye(2, dtype=np.float64)
    active = np.ones(2, dtype=bool)
    _select_candidate_kernel(vector, vector, 2.0, 0.1, active)
    _apply_update_kernel(
        vector.copy(), vector.copy(), vector.copy(), vector.copy(),
        matrix, matrix, matrix, 2.0, 2.0, 0, 0.1, True,
    )
    return perf_counter() - start


def fit_optimized_gram_boosting(
        statistics: OptimizedGramStatistics,
        coefficient_groups: IntArray,
        *,
        delta: float = 0.005,
        mindelta: float | None = None,
        selective_stopping: int = 0,
        max_iterations: int = 999_999,
        store_candidate_scores: bool = False,
) -> BoostingResult:
    """Fit one scalar target with the V3 backend."""
    backend = _OptimizedGramBackend(statistics)
    return run_boosting(
        backend,
        np.ascontiguousarray(coefficient_groups, dtype=np.int64),
        delta=delta,
        mindelta=mindelta,
        selective_stopping=selective_stopping,
        max_iterations=max_iterations,
        backend_name="numba-contiguous-gram-l2" if NUMBA_AVAILABLE else "contiguous-gram-l2",
        store_candidate_scores=store_candidate_scores,
    )


def fit_shared_partitioned_optimized_gram_boosting(
        candidate_train: FloatArray,
        update_train: FloatArray,
        y_train: FloatArray,
        update_validate: FloatArray,
        y_validate: FloatArray,
        coefficient_groups: IntArray,
        *,
        delta: float = 0.005,
        mindelta: float | None = None,
        selective_stopping: int = 0,
        max_iterations: int = 999_999,
        store_candidate_scores: bool = False,
) -> OptimizedSharedGramResult:
    """Fit targets with shared statistics and row-contiguous update matrices."""
    candidate_train = np.ascontiguousarray(candidate_train, dtype=np.float64)
    update_train = np.ascontiguousarray(update_train, dtype=np.float64)
    update_validate = np.ascontiguousarray(update_validate, dtype=np.float64)
    y_train = np.ascontiguousarray(y_train, dtype=np.float64)
    y_validate = np.ascontiguousarray(y_validate, dtype=np.float64)
    coefficient_groups = np.ascontiguousarray(coefficient_groups, dtype=np.int64)
    if y_train.ndim == 1:
        y_train = y_train[:, np.newaxis]
    if y_validate.ndim == 1:
        y_validate = y_validate[:, np.newaxis]
    if candidate_train.shape != update_train.shape:
        raise ValueError("candidate_train and update_train must have the same shape")
    if y_train.shape[0] != len(candidate_train):
        raise ValueError("y_train does not match the training design")
    if update_validate.shape[1] != candidate_train.shape[1]:
        raise ValueError("training and validation designs need the same coefficients")
    if y_validate.shape != (len(update_validate), y_train.shape[1]):
        raise ValueError("y_validate does not match validation design and targets")

    gram_start = perf_counter()
    candidate_diagonal = np.ascontiguousarray(np.einsum("ij,ij->j", candidate_train, candidate_train))
    candidate_update_rows = np.ascontiguousarray((candidate_train.T @ update_train).T)
    update_gram_rows = np.ascontiguousarray((update_train.T @ update_train).T)
    if len(update_validate):
        validation_gram_rows = np.ascontiguousarray((update_validate.T @ update_validate).T)
    else:
        validation_gram_rows = np.empty((0, 0), dtype=np.float64)
    gram_stop = perf_counter()

    cross_start = perf_counter()
    candidate_response_rows = np.ascontiguousarray((candidate_train.T @ y_train).T)
    update_response_rows = np.ascontiguousarray((update_train.T @ y_train).T)
    response_sum_squares = np.ascontiguousarray(np.einsum("ij,ij->j", y_train, y_train))
    if len(update_validate):
        validation_response_rows = np.ascontiguousarray((update_validate.T @ y_validate).T)
        validation_sum_squares = np.ascontiguousarray(np.einsum("ij,ij->j", y_validate, y_validate))
    else:
        validation_response_rows = np.empty((y_train.shape[1], 0), dtype=np.float64)
        validation_sum_squares = np.full(y_train.shape[1], np.nan)
    cross_stop = perf_counter()

    results = []
    for target in range(y_train.shape[1]):
        statistics = OptimizedGramStatistics(
            candidate_diagonal,
            candidate_update_rows,
            update_gram_rows,
            candidate_response_rows[target],
            update_response_rows[target],
            float(response_sum_squares[target]),
            validation_gram_rows,
            validation_response_rows[target],
            float(validation_sum_squares[target]),
        )
        results.append(fit_optimized_gram_boosting(
            statistics,
            coefficient_groups,
            delta=delta,
            mindelta=mindelta,
            selective_stopping=selective_stopping,
            max_iterations=max_iterations,
            store_candidate_scores=store_candidate_scores,
        ))
    return OptimizedSharedGramResult(
        tuple(results),
        gram_stop - gram_start,
        cross_stop - cross_start,
        0.0,
    )


def fit_shared_optimized_gram_boosting(
        x_train: FloatArray,
        y_train: FloatArray,
        x_validate: FloatArray | None = None,
        y_validate: FloatArray | None = None,
        coefficient_groups: IntArray | None = None,
        **kwargs,
) -> OptimizedSharedGramResult:
    """Convenience wrapper for a standard candidate/update design."""
    y_train = np.asarray(y_train, dtype=np.float64)
    if y_train.ndim == 1:
        y_train = y_train[:, np.newaxis]
    if x_validate is None:
        x_validate = np.empty((0, np.asarray(x_train).shape[1]), dtype=np.float64)
        y_validate = np.empty((0, y_train.shape[1]), dtype=np.float64)
    elif y_validate is None:
        raise ValueError("y_validate is required with x_validate")
    if coefficient_groups is None:
        coefficient_groups = np.arange(np.asarray(x_train).shape[1], dtype=np.int64)
    return fit_shared_partitioned_optimized_gram_boosting(
        x_train,
        x_train,
        y_train,
        x_validate,
        y_validate,
        coefficient_groups,
        **kwargs,
    )

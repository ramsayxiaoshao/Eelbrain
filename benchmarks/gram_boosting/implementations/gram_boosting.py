"""Incremental FP64 Gram/cross-product L2 boosting."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .common import BoostingResult, DenseBoostingProblem, FloatArray, run_boosting


@dataclass(frozen=True)
class GramStatistics:
    """Precomputed statistics for one design and one scalar response."""

    candidate_diagonal: FloatArray
    candidate_update_cross: FloatArray
    update_gram: FloatArray
    candidate_response: FloatArray
    update_response: FloatArray
    response_sum_squares: float
    validate_gram: FloatArray
    validate_response: FloatArray
    validate_sum_squares: float
    precomputation_seconds: float
    cross_product_seconds: float


def precompute_gram_statistics(problem: DenseBoostingProblem) -> GramStatistics:
    """Precompute matrices needed for exact incremental candidate scores."""
    t0 = perf_counter()
    candidate_diagonal = np.einsum("ij,ij->j", problem.candidate_train, problem.candidate_train)
    candidate_update_cross = problem.candidate_train.T @ problem.update_train
    update_gram = problem.update_train.T @ problem.update_train
    if len(problem.update_validate):
        validate_gram = problem.update_validate.T @ problem.update_validate
    else:
        n_coefficients = problem.candidate_train.shape[1]
        validate_gram = np.empty((n_coefficients, n_coefficients), dtype=np.float64)
    t1 = perf_counter()
    candidate_response = problem.candidate_train.T @ problem.y_train
    update_response = problem.update_train.T @ problem.y_train
    response_sum_squares = float(problem.y_train @ problem.y_train)
    if len(problem.update_validate):
        validate_response = problem.update_validate.T @ problem.y_validate
        validate_sum_squares = float(problem.y_validate @ problem.y_validate)
    else:
        validate_response = np.empty(problem.candidate_train.shape[1], dtype=np.float64)
        validate_sum_squares = np.nan
    t2 = perf_counter()
    return GramStatistics(
        candidate_diagonal,
        candidate_update_cross,
        update_gram,
        candidate_response,
        update_response,
        response_sum_squares,
        validate_gram,
        validate_response,
        validate_sum_squares,
        t1 - t0,
        t2 - t1,
    )


class _GramBackend:
    """Evaluate candidates and update errors without traversing time."""

    def __init__(self, statistics: GramStatistics):
        self.statistics = statistics
        self.weights = np.zeros(len(statistics.candidate_diagonal), dtype=np.float64)
        self._candidate_q = statistics.candidate_response.copy()
        self._update_q = statistics.update_response.copy()
        self._training_error = statistics.response_sum_squares
        self._validation_q = statistics.validate_response.copy()
        self._validation_error = statistics.validate_sum_squares

    @property
    def training_error(self) -> float:
        return self._training_error

    @property
    def validation_error(self) -> float:
        return self._validation_error

    def candidate_errors(self, delta: float) -> tuple[FloatArray, FloatArray]:
        quadratic = delta * delta * self.statistics.candidate_diagonal
        linear = 2.0 * delta * self._candidate_q
        return self._training_error - linear + quadratic, self._training_error + linear + quadratic

    def apply(self, coordinate: int, update: float) -> None:
        training_change = -2.0 * update * self._update_q[coordinate] + update * update * self.statistics.update_gram[coordinate, coordinate]
        self._training_error += training_change
        self._candidate_q -= update * self.statistics.candidate_update_cross[:, coordinate]
        self._update_q -= update * self.statistics.update_gram[:, coordinate]
        if np.isfinite(self._validation_error):
            validation_change = -2.0 * update * self._validation_q[coordinate] + update * update * self.statistics.validate_gram[coordinate, coordinate]
            self._validation_error += validation_change
            self._validation_q -= update * self.statistics.validate_gram[:, coordinate]
        self.weights[coordinate] += update


def fit_gram_boosting(
        problem: DenseBoostingProblem,
        *,
        delta: float = 0.005,
        mindelta: float | None = None,
        selective_stopping: int = 0,
        max_iterations: int = 999_999,
        store_candidate_scores: bool = False,
        statistics: GramStatistics | None = None,
) -> BoostingResult:
    """Fit one scalar target with incremental Gram/cross-product statistics."""
    if statistics is None:
        statistics = precompute_gram_statistics(problem)
    backend = _GramBackend(statistics)
    return run_boosting(
        backend,
        problem.coefficient_groups,
        delta=delta,
        mindelta=mindelta,
        selective_stopping=selective_stopping,
        max_iterations=max_iterations,
        backend_name="gram-incremental-l2",
        store_candidate_scores=store_candidate_scores,
    )

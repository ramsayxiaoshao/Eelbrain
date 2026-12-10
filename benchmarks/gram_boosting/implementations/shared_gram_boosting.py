"""Cross-target sharing for Gram-matrix L2 boosting."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .common import BoostingResult, DenseBoostingProblem, FloatArray, IntArray
from .gram_boosting import GramStatistics, fit_gram_boosting


@dataclass(frozen=True)
class SharedGramResult:
    """Results and timing from a shared-design multi-target fit."""

    results: tuple[BoostingResult, ...]
    gram_seconds: float
    cross_product_seconds: float

    @property
    def weights(self) -> FloatArray:
        """Coefficient-by-target weight matrix."""
        return np.column_stack([result.weights for result in self.results])


def fit_shared_gram_boosting(
        x_train: FloatArray,
        y_train: FloatArray,
        x_validate: FloatArray | None = None,
        y_validate: FloatArray | None = None,
        coefficient_groups: IntArray | None = None,
        *,
        delta: float = 0.005,
        mindelta: float | None = None,
        selective_stopping: int = 0,
        max_iterations: int = 999_999,
        store_candidate_scores: bool = False,
) -> SharedGramResult:
    """Fit independent scalar targets while sharing design-only Gram matrices."""
    x_train = np.asarray(x_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    if y_train.ndim == 1:
        y_train = y_train[:, np.newaxis]
    if y_train.ndim != 2 or len(y_train) != len(x_train):
        raise ValueError("y_train must have shape (n_train, n_targets)")
    if x_validate is None:
        x_validate = np.empty((0, x_train.shape[1]), dtype=np.float64)
        y_validate = np.empty((0, y_train.shape[1]), dtype=np.float64)
    else:
        x_validate = np.asarray(x_validate, dtype=np.float64)
        if y_validate is None:
            raise ValueError("y_validate is required with x_validate")
        y_validate = np.asarray(y_validate, dtype=np.float64)
        if y_validate.ndim == 1:
            y_validate = y_validate[:, np.newaxis]
        if y_validate.shape != (len(x_validate), y_train.shape[1]):
            raise ValueError("validation targets do not match the design and target count")
    if coefficient_groups is None:
        coefficient_groups = np.arange(x_train.shape[1], dtype=np.int64)

    t0 = perf_counter()
    diagonal = np.einsum("ij,ij->j", x_train, x_train)
    gram = x_train.T @ x_train
    if len(x_validate):
        validate_gram = x_validate.T @ x_validate
    else:
        validate_gram = np.empty_like(gram)
    t1 = perf_counter()
    train_cross = x_train.T @ y_train
    train_sum_squares = np.einsum("ij,ij->j", y_train, y_train)
    if len(x_validate):
        validate_cross = x_validate.T @ y_validate
        validate_sum_squares = np.einsum("ij,ij->j", y_validate, y_validate)
    else:
        validate_cross = np.empty((x_train.shape[1], y_train.shape[1]), dtype=np.float64)
        validate_sum_squares = np.full(y_train.shape[1], np.nan)
    t2 = perf_counter()

    results = []
    for target in range(y_train.shape[1]):
        problem = DenseBoostingProblem.standard(
            x_train,
            y_train[:, target],
            x_validate,
            y_validate[:, target],
            coefficient_groups,
        )
        statistics = GramStatistics(
            diagonal,
            gram,
            gram,
            train_cross[:, target],
            train_cross[:, target],
            float(train_sum_squares[target]),
            validate_gram,
            validate_cross[:, target],
            float(validate_sum_squares[target]),
            t1 - t0,
            t2 - t1,
        )
        results.append(fit_gram_boosting(
            problem,
            delta=delta,
            mindelta=mindelta,
            selective_stopping=selective_stopping,
            max_iterations=max_iterations,
            store_candidate_scores=store_candidate_scores,
            statistics=statistics,
        ))
    return SharedGramResult(tuple(results), t1 - t0, t2 - t1)


def fit_shared_partitioned_gram_boosting(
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
) -> SharedGramResult:
    """Share Eelbrain boundary-aware design statistics across scalar targets."""
    candidate_train = np.asarray(candidate_train, dtype=np.float64)
    update_train = np.asarray(update_train, dtype=np.float64)
    update_validate = np.asarray(update_validate, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    y_validate = np.asarray(y_validate, dtype=np.float64)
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

    t0 = perf_counter()
    candidate_diagonal = np.einsum("ij,ij->j", candidate_train, candidate_train)
    candidate_update_cross = candidate_train.T @ update_train
    update_gram = update_train.T @ update_train
    validate_gram = update_validate.T @ update_validate
    t1 = perf_counter()
    candidate_response = candidate_train.T @ y_train
    update_response = update_train.T @ y_train
    response_sum_squares = np.einsum("ij,ij->j", y_train, y_train)
    validate_response = update_validate.T @ y_validate
    validate_sum_squares = np.einsum("ij,ij->j", y_validate, y_validate)
    t2 = perf_counter()

    results = []
    for target in range(y_train.shape[1]):
        problem = DenseBoostingProblem(
            candidate_train,
            update_train,
            y_train[:, target],
            update_validate,
            y_validate[:, target],
            coefficient_groups,
        )
        statistics = GramStatistics(
            candidate_diagonal,
            candidate_update_cross,
            update_gram,
            candidate_response[:, target],
            update_response[:, target],
            float(response_sum_squares[target]),
            validate_gram,
            validate_response[:, target],
            float(validate_sum_squares[target]),
            t1 - t0,
            t2 - t1,
        )
        results.append(fit_gram_boosting(
            problem,
            delta=delta,
            mindelta=mindelta,
            selective_stopping=selective_stopping,
            max_iterations=max_iterations,
            store_candidate_scores=store_candidate_scores,
            statistics=statistics,
        ))
    return SharedGramResult(tuple(results), t1 - t0, t2 - t1)

"""Direct residual-based FP64 reference implementation."""

from __future__ import annotations

import numpy as np

from .common import BoostingResult, DenseBoostingProblem, FloatArray, run_boosting


class _ReferenceBackend:
    """Evaluate every candidate directly against the residual time series."""

    def __init__(self, problem: DenseBoostingProblem):
        self.problem = problem
        self.weights = np.zeros(problem.candidate_train.shape[1], dtype=np.float64)
        self._training_residual = problem.y_train.copy()
        self._validation_residual = problem.y_validate.copy()

    @property
    def training_error(self) -> float:
        return float(self._training_residual @ self._training_residual)

    @property
    def validation_error(self) -> float:
        if not len(self._validation_residual):
            return np.nan
        return float(self._validation_residual @ self._validation_residual)

    def candidate_errors(self, delta: float) -> tuple[FloatArray, FloatArray]:
        candidate_change = delta * self.problem.candidate_train
        residual = self._training_residual[:, np.newaxis]
        errors_add = np.square(residual - candidate_change).sum(axis=0)
        errors_sub = np.square(residual + candidate_change).sum(axis=0)
        return errors_add, errors_sub

    def apply(self, coordinate: int, update: float) -> None:
        self.weights[coordinate] += update
        self._training_residual -= update * self.problem.update_train[:, coordinate]
        if len(self._validation_residual):
            self._validation_residual -= update * self.problem.update_validate[:, coordinate]


def fit_reference_boosting(
        problem: DenseBoostingProblem,
        *,
        delta: float = 0.005,
        mindelta: float | None = None,
        selective_stopping: int = 0,
        max_iterations: int = 999_999,
        store_candidate_scores: bool = False,
) -> BoostingResult:
    """Fit one scalar target by direct residual-based L2 candidate evaluation."""
    backend = _ReferenceBackend(problem)
    return run_boosting(
        backend,
        problem.coefficient_groups,
        delta=delta,
        mindelta=mindelta,
        selective_stopping=selective_stopping,
        max_iterations=max_iterations,
        backend_name="reference-residual-l2",
        store_candidate_scores=store_candidate_scores,
    )

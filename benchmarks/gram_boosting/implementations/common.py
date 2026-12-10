"""Common state machine for direct and Gram-matrix L2 boosting.

The state machine mirrors the ordering and strict comparisons in Eelbrain's
``_boosting_opt.pyx``. Numerical backends only provide candidate scores and
incremental state updates, which keeps stopping behavior identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class DenseBoostingProblem:
    """Dense matrices describing one scalar Eelbrain-style boosting run.

    Parameters
    ----------
    candidate_train
        Matrix used to evaluate candidate updates on the training samples,
        shape ``(n_train, n_coefficients)``.
    update_train
        Matrix describing how an accepted coefficient update changes the
        training residual. This normally equals ``candidate_train``. It can
        differ at Eelbrain partition boundaries because candidate evaluation
        uses training segments while residual updates use the combined
        training-and-validation segments.
    y_train
        Training response, shape ``(n_train,)``.
    update_validate
        Matrix used to update validation residuals, shape
        ``(n_validate, n_coefficients)``. Use an empty matrix for no validation.
    y_validate
        Validation response, shape ``(n_validate,)``.
    coefficient_groups
        Predictor index for each coefficient. Selective stopping disables all
        lags belonging to the predictor that overfit.
    """

    candidate_train: FloatArray
    update_train: FloatArray
    y_train: FloatArray
    update_validate: FloatArray
    y_validate: FloatArray
    coefficient_groups: IntArray

    def __post_init__(self) -> None:
        arrays = {
            "candidate_train": self.candidate_train,
            "update_train": self.update_train,
            "y_train": self.y_train,
            "update_validate": self.update_validate,
            "y_validate": self.y_validate,
            "coefficient_groups": self.coefficient_groups,
        }
        for name, value in arrays.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} must be a numpy array")
        if self.candidate_train.ndim != 2 or self.update_train.ndim != 2:
            raise ValueError("training design matrices must be two-dimensional")
        if self.update_validate.ndim != 2:
            raise ValueError("validation design matrix must be two-dimensional")
        n_train, n_coefficients = self.candidate_train.shape
        if self.update_train.shape != (n_train, n_coefficients):
            raise ValueError("candidate_train and update_train must have the same shape")
        if self.y_train.shape != (n_train,):
            raise ValueError("y_train does not match the training matrices")
        if self.update_validate.shape[1] != n_coefficients:
            raise ValueError("validation and training matrices need the same coefficients")
        if self.y_validate.shape != (len(self.update_validate),):
            raise ValueError("y_validate does not match update_validate")
        if self.coefficient_groups.shape != (n_coefficients,):
            raise ValueError("coefficient_groups needs one entry per coefficient")
        if n_coefficients == 0:
            raise ValueError("at least one coefficient is required")
        for name in ("candidate_train", "update_train", "y_train", "update_validate", "y_validate"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} contains non-finite values")

    @classmethod
    def standard(
            cls,
            x_train: FloatArray,
            y_train: FloatArray,
            x_validate: FloatArray | None = None,
            y_validate: FloatArray | None = None,
            coefficient_groups: IntArray | None = None,
    ) -> DenseBoostingProblem:
        """Construct a problem with the same candidate and update design."""
        x_train = np.asarray(x_train, dtype=np.float64)
        y_train = np.asarray(y_train, dtype=np.float64)
        if x_validate is None:
            x_validate = np.empty((0, x_train.shape[1]), dtype=np.float64)
            y_validate = np.empty(0, dtype=np.float64)
        else:
            x_validate = np.asarray(x_validate, dtype=np.float64)
            if y_validate is None:
                raise ValueError("y_validate is required with x_validate")
            y_validate = np.asarray(y_validate, dtype=np.float64)
        if coefficient_groups is None:
            coefficient_groups = np.arange(x_train.shape[1], dtype=np.int64)
        else:
            coefficient_groups = np.asarray(coefficient_groups, dtype=np.int64)
        return cls(x_train, x_train, y_train, x_validate, y_validate, coefficient_groups)


@dataclass(frozen=True)
class BoostingStep:
    """Auditable record of one candidate selection or stopping event."""

    iteration: int
    delta: float
    selected_coordinate: int | None
    selected_direction: int
    candidate_error: float
    training_error: float
    validation_error: float
    nonzero_weights: int
    stopping_reason: str | None = None
    candidate_errors_add: FloatArray | None = field(default=None, repr=False)
    candidate_errors_sub: FloatArray | None = field(default=None, repr=False)


@dataclass(frozen=True)
class BoostingResult:
    """Result of one scalar L2 boosting run."""

    weights: FloatArray
    trace: tuple[BoostingStep, ...]
    best_validation_error: float
    n_iterations: int
    stopping_reason: str
    backend: str
    retained_path: tuple[tuple[int, float], ...] = ()
    failed: bool = False


class Backend(Protocol):
    """Numerical operations required by :func:`run_boosting`."""

    weights: FloatArray

    @property
    def training_error(self) -> float: ...

    @property
    def validation_error(self) -> float: ...

    def candidate_errors(self, delta: float) -> tuple[FloatArray, FloatArray]: ...

    def apply(self, coordinate: int, update: float) -> None: ...


@dataclass
class _HistoryEntry:
    coordinate: int | None
    update: float
    stored_training_error: float
    validation_error: float = np.nan


def _select_candidate(
        errors_add: FloatArray,
        errors_sub: FloatArray,
        active: NDArray[np.bool_],
) -> tuple[int, int, float]:
    """Select exactly like Cython: positive on sign ties, first coordinate on ties."""
    best_error = np.inf
    best_coordinate = -1
    best_direction = 0
    for coordinate in range(len(errors_add)):
        if not active[coordinate]:
            continue
        if errors_add[coordinate] > errors_sub[coordinate]:
            error = errors_sub[coordinate]
            direction = -1
        else:
            error = errors_add[coordinate]
            direction = 1
        if error < best_error:
            best_error = float(error)
            best_coordinate = coordinate
            best_direction = direction
    if best_coordinate < 0:
        raise RuntimeError("no active boosting coefficient")
    return best_coordinate, best_direction, best_error


def run_boosting(
        backend: Backend,
        coefficient_groups: IntArray,
        *,
        delta: float,
        mindelta: float | None,
        selective_stopping: int,
        max_iterations: int,
        backend_name: str,
        store_candidate_scores: bool,
) -> BoostingResult:
    """Run the Eelbrain-compatible stagewise boosting state machine."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    if mindelta is None:
        mindelta = delta
    elif not 0 < mindelta <= delta:
        raise ValueError("mindelta must be positive and no larger than delta")
    if selective_stopping < 0:
        raise ValueError("selective_stopping must be non-negative")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    groups = np.asarray(coefficient_groups, dtype=np.int64)
    active_groups = np.ones(int(groups.max()) + 1, dtype=bool)
    active = active_groups[groups]
    initial_training_error = backend.training_error
    history = [_HistoryEntry(None, 0.0, initial_training_error)]
    trace: list[BoostingStep] = []
    select_candidate = getattr(backend, "select_candidate", None)
    has_validation = np.isfinite(backend.validation_error)
    best_validation_error = np.inf
    best_weights = backend.weights.copy()
    best_step_is_fitted = False
    applied_iterations = 0
    stopping_reason = "maximum_iterations"

    for iteration in range(max_iterations):
        validation_error = backend.validation_error
        history[-1].validation_error = validation_error
        if has_validation:
            if validation_error < best_validation_error:
                best_validation_error = validation_error
                best_weights = backend.weights.copy()
                best_step_is_fitted = len(history) > 1
            elif len(history) >= 2 and validation_error > history[-2].validation_error and iteration >= 2:
                if selective_stopping:
                    current = history[-1]
                    if current.coordinate is None:
                        raise RuntimeError("validation increased after a zero update")
                    current_group = groups[current.coordinate]
                    undo = 1
                    if selective_stopping > 1:
                        n_bad = 1
                        history_index = len(history) - 2
                        while True:
                            undo += 1
                            if history_index < 1:
                                undo = 0
                                break
                            previous = history[history_index]
                            if previous.coordinate is not None and groups[previous.coordinate] == current_group:
                                if previous.validation_error > history[history_index - 1].validation_error:
                                    n_bad += 1
                                    if n_bad == selective_stopping:
                                        break
                                else:
                                    undo = 0
                                    break
                            history_index -= 1
                            if history_index < 0 or history[history_index].validation_error > validation_error:
                                undo = 0
                                break
                    if undo:
                        active_groups[current_group] = False
                        active = active_groups[groups]
                        for _ in range(undo):
                            entry = history.pop()
                            if entry.coordinate is not None and entry.update:
                                backend.apply(entry.coordinate, -entry.update)
                        if not active.any():
                            stopping_reason = "all_predictors_stopped"
                            break
                elif iteration > 10 and len(history) >= 3 and validation_error > history[-3].validation_error:
                    stopping_reason = "validation_early_stopping"
                    break

        if select_candidate is not None and not store_candidate_scores:
            coordinate, direction, candidate_error = select_candidate(delta, active)
            errors_add = errors_sub = None
        else:
            errors_add, errors_sub = backend.candidate_errors(delta)
            coordinate, direction, candidate_error = _select_candidate(errors_add, errors_sub, active)
        previous_training_error = history[-1].stored_training_error
        if candidate_error > previous_training_error:
            delta *= 0.5
            if delta >= mindelta:
                history.append(_HistoryEntry(None, 0.0, previous_training_error))
                trace.append(BoostingStep(
                    iteration,
                    delta,
                    None,
                    0,
                    candidate_error,
                    backend.training_error,
                    backend.validation_error,
                    int(np.count_nonzero(backend.weights)),
                    "delta_halved",
                    errors_add.copy() if errors_add is not None and store_candidate_scores else None,
                    errors_sub.copy() if errors_sub is not None and store_candidate_scores else None,
                ))
                continue
            stopping_reason = "mindelta_reached"
            trace.append(BoostingStep(
                iteration,
                delta,
                coordinate,
                direction,
                candidate_error,
                backend.training_error,
                backend.validation_error,
                int(np.count_nonzero(backend.weights)),
                stopping_reason,
                errors_add.copy() if errors_add is not None and store_candidate_scores else None,
                errors_sub.copy() if errors_sub is not None and store_candidate_scores else None,
            ))
            break

        update = direction * delta
        if len(history) >= 2:
            previous = history[-1]
            if update == -previous.update and coordinate == previous.coordinate:
                stopping_reason = "moving_in_circles"
                trace.append(BoostingStep(
                    iteration,
                    delta,
                    coordinate,
                    direction,
                    candidate_error,
                    backend.training_error,
                    backend.validation_error,
                    int(np.count_nonzero(backend.weights)),
                    stopping_reason,
                    errors_add.copy() if errors_add is not None and store_candidate_scores else None,
                    errors_sub.copy() if errors_sub is not None and store_candidate_scores else None,
                ))
                break

        backend.apply(coordinate, update)
        applied_iterations += 1
        history.append(_HistoryEntry(coordinate, update, candidate_error))
        trace.append(BoostingStep(
            iteration,
            delta,
            coordinate,
            direction,
            candidate_error,
            backend.training_error,
            backend.validation_error,
            int(np.count_nonzero(backend.weights)),
            None,
            errors_add.copy() if errors_add is not None and store_candidate_scores else None,
            errors_sub.copy() if errors_sub is not None and store_candidate_scores else None,
        ))
    else:
        raise RuntimeError("Boosting: maximum number of iterations exceeded")

    if has_validation:
        weights = best_weights
    else:
        weights = backend.weights.copy()
        best_validation_error = np.nan
    retained_path = tuple(
        (entry.coordinate, entry.update)
        for entry in history
        if entry.coordinate is not None and entry.update
    )
    failed = has_validation and not best_step_is_fitted
    return BoostingResult(weights, tuple(trace), best_validation_error, applied_iterations, stopping_reason, backend_name, retained_path, failed)

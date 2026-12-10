"""Validation, selective stopping, and Eelbrain boundary tests."""

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.gram_boosting.implementations import DenseBoostingProblem, fit_gram_boosting, fit_reference_boosting
from benchmarks.gram_boosting.implementations.eelbrain_design import partitioned_problem


def _compare(reference, gram) -> None:
    assert reference.stopping_reason == gram.stopping_reason
    assert reference.n_iterations == gram.n_iterations
    assert len(reference.trace) == len(gram.trace)
    assert_allclose(reference.weights, gram.weights, atol=1e-12, rtol=0)
    assert_allclose(reference.best_validation_error, gram.best_validation_error, atol=1e-10, rtol=1e-8)
    for a, b in zip(reference.trace, gram.trace):
        assert a.selected_coordinate == b.selected_coordinate
        assert a.selected_direction == b.selected_direction
        assert a.stopping_reason == b.stopping_reason
        assert_allclose(a.candidate_error, b.candidate_error, atol=1e-10, rtol=1e-8)


def test_validation_early_stopping() -> None:
    rng = np.random.default_rng(21)
    x = rng.standard_normal((500, 9))
    true_weights = np.array([0.25, -0.2, 0.1, 0, 0, 0, 0, 0, 0])
    y = x @ true_weights + 0.2 * rng.standard_normal(len(x))
    problem = DenseBoostingProblem.standard(x[:350], y[:350], x[350:], y[350:])
    kwargs = {"delta": 0.025, "mindelta": 0.025}
    _compare(fit_reference_boosting(problem, **kwargs), fit_gram_boosting(problem, **kwargs))


def test_selective_stopping_by_predictor_group() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((450, 12))
    groups = np.repeat(np.arange(3, dtype=np.int64), 4)
    y_train = x[:300, 0] * 0.3 + x[:300, 5] * -0.2 + 0.1 * rng.standard_normal(300)
    y_validate = x[300:, 0] * 0.3 + 0.1 * rng.standard_normal(150)
    problem = DenseBoostingProblem.standard(x[:300], y_train, x[300:], y_validate, groups)
    kwargs = {"delta": 0.025, "mindelta": 0.025, "selective_stopping": 1}
    _compare(fit_reference_boosting(problem, **kwargs), fit_gram_boosting(problem, **kwargs))


def test_partition_boundary_cross_product() -> None:
    x = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.float64)
    y = np.array([0.2, -0.1, 0.4, 0.3, -0.5, 0.8, 0.1, -0.2], dtype=np.float64)
    train = np.array([[0, 3], [5, 8]], dtype=np.int64)
    validate = np.array([[3, 5]], dtype=np.int64)
    train_and_validate = np.array([[0, 8]], dtype=np.int64)
    problem = partitioned_problem(
        x,
        y,
        np.zeros(1),
        train,
        validate,
        train_and_validate,
        np.array([0], dtype=np.int64),
        np.array([3], dtype=np.int64),
    )
    assert not np.array_equal(problem.candidate_train, problem.update_train)
    kwargs = {"delta": 0.01, "mindelta": 0.01, "store_candidate_scores": True}
    _compare(fit_reference_boosting(problem, **kwargs), fit_gram_boosting(problem, **kwargs))

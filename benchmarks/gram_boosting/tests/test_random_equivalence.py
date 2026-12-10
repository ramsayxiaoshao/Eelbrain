"""Random and degenerate-predictor numerical equivalence tests."""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks.gram_boosting.implementations import DenseBoostingProblem, fit_gram_boosting, fit_reference_boosting


def _assert_paths_equal(reference, gram) -> None:
    assert reference.stopping_reason == gram.stopping_reason
    assert reference.n_iterations == gram.n_iterations
    assert len(reference.trace) == len(gram.trace)
    for reference_step, gram_step in zip(reference.trace, gram.trace):
        assert reference_step.selected_coordinate == gram_step.selected_coordinate
        assert reference_step.selected_direction == gram_step.selected_direction
        assert reference_step.stopping_reason == gram_step.stopping_reason
        assert_allclose(reference_step.candidate_error, gram_step.candidate_error, atol=1e-10, rtol=1e-8)
        assert_allclose(reference_step.training_error, gram_step.training_error, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("kind", ["independent", "correlated", "identical", "zero"])
def test_random_predictor_conditions(kind: str) -> None:
    rng = np.random.default_rng(20261210)
    x = rng.standard_normal((300, 12))
    if kind == "correlated":
        x[:, 1:] = x[:, :1] + 1e-3 * x[:, 1:]
    elif kind == "identical":
        x[:, 1] = x[:, 0]
    elif kind == "zero":
        x[:, -1] = 0.0
    weights = np.zeros(12)
    weights[[1, 5, 9]] = [-0.35, 0.2, 0.45]
    y = x @ weights + 0.03 * rng.standard_normal(len(x))
    problem = DenseBoostingProblem.standard(x, y)

    kwargs = {"delta": 0.05, "mindelta": 0.0125, "store_candidate_scores": True}
    if kind == "zero":
        # Eelbrain's public path rejects flat predictor rows in check_data(). If
        # the low-level solver is nevertheless given one, strict `>` delta
        # halving accepts the unchanged zero-column candidate indefinitely.
        # Preserve and document that behavior rather than inventing a stop rule.
        with pytest.raises(RuntimeError, match="maximum number of iterations"):
            fit_reference_boosting(problem, max_iterations=25, **kwargs)
        with pytest.raises(RuntimeError, match="maximum number of iterations"):
            fit_gram_boosting(problem, max_iterations=25, **kwargs)
        return
    reference = fit_reference_boosting(problem, **kwargs)
    gram = fit_gram_boosting(problem, **kwargs)

    _assert_paths_equal(reference, gram)
    assert_allclose(reference.weights, gram.weights, atol=1e-12, rtol=0)
    for reference_step, gram_step in zip(reference.trace, gram.trace):
        assert_allclose(reference_step.candidate_errors_add, gram_step.candidate_errors_add, atol=1e-10, rtol=1e-8)
        assert_allclose(reference_step.candidate_errors_sub, gram_step.candidate_errors_sub, atol=1e-10, rtol=1e-8)


def test_dense_ground_truth_with_artifact() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1_000, 20))
    weights = rng.uniform(-0.15, 0.15, 20)
    y = x @ weights + 0.1 * rng.standard_normal(len(x))
    y[517] += 8.0
    problem = DenseBoostingProblem.standard(x, y)
    reference = fit_reference_boosting(problem, delta=0.025, mindelta=0.025)
    gram = fit_gram_boosting(problem, delta=0.025, mindelta=0.025)
    _assert_paths_equal(reference, gram)
    assert_allclose(reference.weights, gram.weights, atol=1e-12, rtol=0)

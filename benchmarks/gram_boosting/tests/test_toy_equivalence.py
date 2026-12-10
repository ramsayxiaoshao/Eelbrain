"""Hand-checkable candidate-level equivalence test."""

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.gram_boosting.implementations import (
    DenseBoostingProblem,
    fit_gram_boosting,
    fit_reference_boosting,
)


def test_toy_candidate_scores_and_path() -> None:
    x = np.array([
        [1, 0, 0],
        [2, 1, 0],
        [0, 2, 1],
        [1, 0, 2],
        [2, 1, 0],
    ], dtype=np.float64)
    y = np.array([-1, 0, 4, -1, 0], dtype=np.float64)
    problem = DenseBoostingProblem.standard(x, y)

    reference = fit_reference_boosting(problem, delta=1.0, store_candidate_scores=True)
    gram = fit_gram_boosting(problem, delta=1.0, store_candidate_scores=True)

    expected_weights = np.array([-1.0, 2.0, 0.0])
    expected_path = [(1, 1), (0, -1), (1, 1)]
    expected_losses = [8.0, 6.0, 0.0]
    expected_add = [
        np.array([32.0, 8.0, 19.0]),
        np.array([30.0, 10.0, 13.0]),
        np.array([8.0, 0.0, 7.0]),
    ]
    expected_sub = [
        np.array([24.0, 40.0, 27.0]),
        np.array([6.0, 18.0, 13.0]),
        np.array([24.0, 24.0, 15.0]),
    ]

    assert_allclose(reference.weights, expected_weights, atol=0, rtol=0)
    assert_allclose(gram.weights, expected_weights, atol=0, rtol=0)
    for index, (coordinate, direction) in enumerate(expected_path):
        ref_step = reference.trace[index]
        gram_step = gram.trace[index]
        assert (ref_step.selected_coordinate, ref_step.selected_direction) == (coordinate, direction)
        assert (gram_step.selected_coordinate, gram_step.selected_direction) == (coordinate, direction)
        assert ref_step.candidate_error == expected_losses[index]
        assert gram_step.candidate_error == expected_losses[index]
        assert_allclose(ref_step.candidate_errors_add, expected_add[index], atol=0, rtol=0)
        assert_allclose(ref_step.candidate_errors_sub, expected_sub[index], atol=0, rtol=0)
        assert_allclose(gram_step.candidate_errors_add, expected_add[index], atol=1e-12, rtol=0)
        assert_allclose(gram_step.candidate_errors_sub, expected_sub[index], atol=1e-12, rtol=0)

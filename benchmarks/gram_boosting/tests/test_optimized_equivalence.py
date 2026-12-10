"""V3 contiguous/in-place backend equivalence tests."""

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.gram_boosting.implementations import (
    fit_shared_gram_boosting,
    fit_shared_optimized_gram_boosting,
)


def test_optimized_shared_matches_v2_with_selective_stopping() -> None:
    rng = np.random.default_rng(20261210)
    x = rng.standard_normal((500, 24))
    groups = np.repeat(np.arange(6, dtype=np.int64), 4)
    weights = np.zeros((24, 5))
    weights[[1, 7, 13, 20]] = rng.uniform(-0.25, 0.25, (4, 5))
    y = x @ weights + 0.08 * rng.standard_normal((500, 5))
    kwargs = {
        "coefficient_groups": groups,
        "delta": 0.025,
        "mindelta": 0.025,
        "selective_stopping": 1,
    }
    v2 = fit_shared_gram_boosting(x[:350], y[:350], x[350:], y[350:], **kwargs)
    v3 = fit_shared_optimized_gram_boosting(x[:350], y[:350], x[350:], y[350:], **kwargs)

    assert_allclose(v3.weights, v2.weights, atol=1e-12, rtol=0)
    for expected, actual in zip(v2.results, v3.results):
        assert expected.stopping_reason == actual.stopping_reason
        assert expected.failed == actual.failed
        assert expected.retained_path == actual.retained_path
        assert [step.selected_coordinate for step in expected.trace] == [step.selected_coordinate for step in actual.trace]
        assert [step.selected_direction for step in expected.trace] == [step.selected_direction for step in actual.trace]


def test_optimized_audit_scores_match_v2() -> None:
    rng = np.random.default_rng(17)
    x = rng.standard_normal((120, 8))
    y = x @ rng.uniform(-0.2, 0.2, (8, 2))
    kwargs = {"delta": 0.05, "mindelta": 0.05, "store_candidate_scores": True}
    v2 = fit_shared_gram_boosting(x[:80], y[:80], x[80:], y[80:], **kwargs)
    v3 = fit_shared_optimized_gram_boosting(x[:80], y[:80], x[80:], y[80:], **kwargs)

    for expected, actual in zip(v2.results, v3.results):
        assert expected.retained_path == actual.retained_path
        for expected_step, actual_step in zip(expected.trace, actual.trace):
            assert_allclose(actual_step.candidate_errors_add, expected_step.candidate_errors_add, atol=1e-10, rtol=1e-8)
            assert_allclose(actual_step.candidate_errors_sub, expected_step.candidate_errors_sub, atol=1e-10, rtol=1e-8)

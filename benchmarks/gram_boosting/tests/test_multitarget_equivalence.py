"""Independent versus shared-Gram multi-target equivalence."""

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.gram_boosting.implementations import DenseBoostingProblem, fit_gram_boosting, fit_shared_gram_boosting


def test_shared_gram_matches_independent_targets() -> None:
    rng = np.random.default_rng(99)
    x = rng.standard_normal((400, 18))
    weights = rng.uniform(-0.2, 0.2, (18, 7))
    y = x @ weights + 0.05 * rng.standard_normal((400, 7))
    x_train, x_validate = x[:300], x[300:]
    y_train, y_validate = y[:300], y[300:]
    kwargs = {"delta": 0.025, "mindelta": 0.025}

    independent = []
    for target in range(y.shape[1]):
        problem = DenseBoostingProblem.standard(x_train, y_train[:, target], x_validate, y_validate[:, target])
        independent.append(fit_gram_boosting(problem, **kwargs))
    shared = fit_shared_gram_boosting(x_train, y_train, x_validate, y_validate, **kwargs)

    assert_allclose(shared.weights, np.column_stack([result.weights for result in independent]), atol=1e-12, rtol=0)
    for expected, actual in zip(independent, shared.results):
        assert expected.stopping_reason == actual.stopping_reason
        assert expected.n_iterations == actual.n_iterations
        assert [step.selected_coordinate for step in expected.trace] == [step.selected_coordinate for step in actual.trace]

"""Full-loop and implicit-design controlled equivalence."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

pytest.importorskip("numba")

from benchmarks.gram_boosting.controlled.design import dense_statistics
from benchmarks.gram_boosting.controlled.numba_kernels import (
    full_loop_fit,
    implicit_statistics,
)


def test_implicit_statistics_and_full_loop_match_dense() -> None:
    rng = np.random.default_rng(4)
    x = np.ascontiguousarray(rng.standard_normal((2, 120)))
    y = np.ascontiguousarray(rng.standard_normal((5, 120)))
    dense = dense_statistics(x, y, 80, 100, 5, 1)
    implicit = implicit_statistics(x, y, 80, 100, 5, 1)

    assert_allclose(implicit.train_gram_rows, dense.train_gram_rows, atol=1e-10, rtol=1e-12)
    assert_allclose(implicit.validate_gram_rows, dense.validate_gram_rows, atol=1e-10, rtol=1e-12)
    assert_allclose(implicit.train_cross_rows, dense.train_cross_rows, atol=1e-10, rtol=1e-12)
    assert_allclose(implicit.validate_cross_rows, dense.validate_cross_rows, atol=1e-10, rtol=1e-12)
    dense_weights, dense_steps, _ = full_loop_fit(dense, 0.05, 1)
    implicit_weights, implicit_steps, _ = full_loop_fit(implicit, 0.05, 1)
    assert_allclose(implicit_weights, dense_weights, atol=1e-12, rtol=0)
    assert np.array_equal(implicit_steps, dense_steps)

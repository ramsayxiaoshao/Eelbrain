"""Controlled benchmark boundary contract tests."""

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.gram_boosting.controlled.design import lag_design


def test_validation_uses_merged_train_validation_boundary() -> None:
    x = np.arange(12, dtype=np.float64)[None, :]
    corrected = lag_design(x, 6, 10, 3, 0)
    legacy_claude = lag_design(x, 6, 10, 3, 6)

    assert_allclose(corrected[0], [6, 5, 4])
    assert_allclose(legacy_claude[0], [6, 0, 0])
    assert not np.array_equal(corrected, legacy_claude)

"""Compare the benchmark backends with Eelbrain's unmodified Cython solver.

Run this file directly so that the repository root does not shadow the installed
Eelbrain package before its compiled extension is imported.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose

import eelbrain
from eelbrain._trf._boosting_opt import boosting_fit

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from benchmarks.gram_boosting.implementations import fit_gram_boosting, fit_reference_boosting  # noqa: E402
from benchmarks.gram_boosting.implementations.eelbrain_design import partitioned_problem  # noqa: E402


def _applied_cython_path(steps: list) -> list[tuple[int, int, float]]:
    return [(step.i_stim, step.i_time, step.delta) for step in steps if step.i_stim >= 0 and step.delta]


def run_check() -> dict:
    """Run one boundary-sensitive fit and return its equivalence summary."""
    rng = np.random.default_rng(20261210)
    x = np.ascontiguousarray(rng.standard_normal((3, 120)), dtype=np.float64)
    true_h = np.array([[0.15, -0.10, 0.0], [0.0, 0.05, 0.10], [-0.05, 0.0, 0.0]])
    y = np.zeros(120, dtype=np.float64)
    for predictor in range(len(x)):
        for lag in range(true_h.shape[1]):
            if lag:
                y[lag:] += true_h[predictor, lag] * x[predictor, :-lag]
            else:
                y += true_h[predictor, lag] * x[predictor]
    y += 0.02 * rng.standard_normal(len(y))

    train = np.array([[0, 40], [60, 95]], dtype=np.int64)
    validate = np.array([[40, 60], [95, 120]], dtype=np.int64)
    train_and_validate = np.array([[0, 120]], dtype=np.int64)
    pads = np.zeros(3, dtype=np.float64)
    starts = np.zeros(3, dtype=np.int64)
    stops = np.full(3, 3, dtype=np.int64)
    delta = 0.025

    cython_h, cython_steps = boosting_fit(
        y,
        x,
        pads,
        train,
        validate,
        train_and_validate,
        starts,
        stops,
        delta,
        delta,
        2,
        0,
    )
    problem = partitioned_problem(x, y, pads, train, validate, train_and_validate, starts, stops)
    reference = fit_reference_boosting(problem, delta=delta, mindelta=delta, store_candidate_scores=True)
    gram = fit_gram_boosting(problem, delta=delta, mindelta=delta, store_candidate_scores=True)

    assert_allclose(reference.weights, cython_h.ravel(), atol=1e-12, rtol=0)
    assert_allclose(gram.weights, cython_h.ravel(), atol=1e-12, rtol=0)
    assert_allclose(gram.weights, reference.weights, atol=1e-12, rtol=0)

    cython_path = _applied_cython_path(cython_steps)
    reference_path = [
        (step.selected_coordinate // 3, step.selected_coordinate % 3, step.delta * step.selected_direction)
        for step in reference.trace
        if step.selected_coordinate is not None and step.stopping_reason is None
    ]
    gram_path = [
        (step.selected_coordinate // 3, step.selected_coordinate % 3, step.delta * step.selected_direction)
        for step in gram.trace
        if step.selected_coordinate is not None and step.stopping_reason is None
    ]
    if reference_path != cython_path:
        raise AssertionError(f"reference path differs from Cython:\n{reference_path=}\n{cython_path=}")
    if gram_path != cython_path:
        raise AssertionError(f"Gram path differs from Cython:\n{gram_path=}\n{cython_path=}")

    return {
        "eelbrain_version": eelbrain.__version__,
        "n_coefficients": int(cython_h.size),
        "n_applied_iterations": len(cython_path),
        "max_abs_weight_difference_reference": float(np.max(np.abs(reference.weights - cython_h.ravel()))),
        "max_abs_weight_difference_gram": float(np.max(np.abs(gram.weights - cython_h.ravel()))),
        "coordinate_path_agreement": True,
        "partition_boundary_designs_differ": bool(not np.array_equal(problem.candidate_train, problem.update_train)),
    }


if __name__ == "__main__":
    print(json.dumps(run_check(), indent=2))

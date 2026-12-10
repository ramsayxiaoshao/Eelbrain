"""Build dense lag designs with Eelbrain's segment-boundary semantics."""

from __future__ import annotations

import numpy as np

from .common import DenseBoostingProblem, FloatArray, IntArray


def rows_for_segments(segments: IntArray) -> IntArray:
    """Expand ``[start, stop]`` segments into their ordered row indices."""
    if segments.ndim != 2 or segments.shape[1] != 2:
        raise ValueError("segments must have shape (n_segments, 2)")
    return np.concatenate([np.arange(start, stop, dtype=np.int64) for start, stop in segments])


def lag_design(
        x: FloatArray,
        x_pads: FloatArray,
        segments: IntArray,
        i_start_by_x: IntArray,
        i_stop_by_x: IntArray,
) -> tuple[FloatArray, IntArray, IntArray]:
    """Construct the candidate matrix used by Eelbrain's Cython loops.

    Coefficients are ordered predictor-major and then lag-major, matching
    ``generate_options()`` in ``_boosting_opt.pyx``.
    """
    x = np.asarray(x, dtype=np.float64)
    x_pads = np.asarray(x_pads, dtype=np.float64)
    segments = np.asarray(segments, dtype=np.int64)
    i_start_by_x = np.asarray(i_start_by_x, dtype=np.int64)
    i_stop_by_x = np.asarray(i_stop_by_x, dtype=np.int64)
    if x.ndim != 2:
        raise ValueError("x must have shape (n_predictors, n_times)")
    n_predictors, n_times = x.shape
    if x_pads.shape != (n_predictors,):
        raise ValueError("x_pads needs one entry per predictor")
    if i_start_by_x.shape != (n_predictors,) or i_stop_by_x.shape != (n_predictors,):
        raise ValueError("lag bounds need one entry per predictor")
    rows = rows_for_segments(segments)
    columns = []
    groups = []
    for predictor in range(n_predictors):
        for shift in range(i_start_by_x[predictor], i_stop_by_x[predictor]):
            column_parts = []
            for start, stop in segments:
                destination = np.arange(start, stop, dtype=np.int64)
                source = destination - shift
                valid = (source >= start) & (source < stop) & (source >= 0) & (source < n_times)
                values = np.full(len(destination), x_pads[predictor], dtype=np.float64)
                values[valid] = x[predictor, source[valid]]
                column_parts.append(values)
            columns.append(np.concatenate(column_parts))
            groups.append(predictor)
    return np.column_stack(columns), rows, np.asarray(groups, dtype=np.int64)


def partitioned_problem(
        x: FloatArray,
        y: FloatArray,
        x_pads: FloatArray,
        train_segments: IntArray,
        validate_segments: IntArray,
        train_and_validate_segments: IntArray,
        i_start_by_x: IntArray,
        i_stop_by_x: IntArray,
) -> DenseBoostingProblem:
    """Create an exact dense problem for one Eelbrain Cython boosting run."""
    candidate_train, train_rows, groups = lag_design(x, x_pads, train_segments, i_start_by_x, i_stop_by_x)
    update_union, union_rows, update_groups = lag_design(x, x_pads, train_and_validate_segments, i_start_by_x, i_stop_by_x)
    if not np.array_equal(groups, update_groups):
        raise AssertionError("candidate and update coefficient orders differ")
    union_row_lookup = {int(row): i for i, row in enumerate(union_rows)}
    update_train = update_union[[union_row_lookup[int(row)] for row in train_rows]]
    validate_rows = rows_for_segments(validate_segments)
    update_validate = update_union[[union_row_lookup[int(row)] for row in validate_rows]]
    y = np.asarray(y, dtype=np.float64)
    return DenseBoostingProblem(
        candidate_train,
        update_train,
        y[train_rows],
        update_validate,
        y[validate_rows],
        groups,
    )

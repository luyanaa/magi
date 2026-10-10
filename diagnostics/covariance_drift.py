"""Pure covariance diagnostics for finite projected sequences.

The lag-covariance helper deliberately uses one mean for the complete input
segment.  Trial intervals only determine which pairs contribute to a lag;
they do not change the centering mean.  The decomposition helper is the
Frobenius-space identity used for covariance drift and has no interpretation
for likelihood or energy-score quantities.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np


_FLOAT_EPS = np.finfo(float).eps


def _finite_array(value: Any, name: str) -> np.ndarray:
    """Convert ``value`` to float and reject non-finite entries."""
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _parse_intervals(
    trial_intervals: Sequence[Sequence[int]], frames: int
) -> list[tuple[int, int]]:
    """Validate sorted, non-overlapping half-open intervals.

    Gaps are allowed: frames outside an interval contribute to the
    segment-wide mean but never form a lag pair.  This keeps the helper usable
    for a segment with excluded/padded frames while making cross-trial pairs
    impossible by construction.
    """
    try:
        raw_intervals = list(trial_intervals)
    except TypeError as error:
        raise ValueError("trial_intervals must be an iterable of (lo, hi) pairs") from error
    if not raw_intervals:
        raise ValueError("trial_intervals must contain at least one interval")

    parsed: list[tuple[int, int]] = []
    previous_hi = 0
    for raw_interval in raw_intervals:
        bounds = np.asarray(raw_interval)
        if bounds.shape != (2,):
            raise ValueError("trial_intervals must contain (lo, hi) pairs")
        try:
            lo_float, hi_float = float(bounds[0]), float(bounds[1])
            lo, hi = int(lo_float), int(hi_float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("trial interval bounds must be finite integers") from error
        if (
            not np.isfinite(lo_float)
            or not np.isfinite(hi_float)
            or lo_float != lo
            or hi_float != hi
            or lo < 0
            or hi <= lo
            or hi > frames
        ):
            raise ValueError("trial intervals must be valid half-open frame ranges")
        if parsed and lo < previous_hi:
            raise ValueError("trial intervals must be sorted and non-overlapping")
        parsed.append((lo, hi))
        previous_hi = hi
    return parsed


def _parse_lags(lags: Iterable[int] | int) -> list[int]:
    lag_array = np.asarray(lags)
    if np.isscalar(lags) or (
            isinstance(lags, np.ndarray) and lag_array.ndim == 0):
        raw_lags = [lag_array.item() if lag_array.ndim == 0 else lags]
    else:
        try:
            raw_lags = list(lags)
        except TypeError as error:
            raise ValueError("lags must be an integer or iterable of integers") from error
    if not raw_lags:
        raise ValueError("lags must contain at least one lag")

    parsed: list[int] = []
    for raw_lag in raw_lags:
        if isinstance(raw_lag, (bool, np.bool_)):
            raise ValueError("lags must be non-negative integers")
        try:
            lag_float = float(raw_lag)
            lag = int(lag_float)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("lags must be non-negative integers") from error
        if (
            not np.isfinite(lag_float)
            or lag_float != lag
            or lag < 0
        ):
            raise ValueError("lags must be non-negative integers")
        parsed.append(lag)
    return parsed






def right_edge_trial_intervals(
    raw_trial_intervals: Sequence[Sequence[int]],
    embed_width: int,
    occurrence_count: int,
) -> list[tuple[int, int]]:
    """Assign projected rows to raw intervals by each TDE window's right edge.

    The projected occurrence may use earlier frames from a preceding interval;
    its timestamp remains the window's right edge. Returned intervals contain
    only occurrence rows whose right-edge timestamps lie in one raw interval.
    """
    width = int(embed_width)
    count = int(occurrence_count)
    if width < 1 or width != embed_width:
        raise ValueError("embed_width must be a positive integer")
    if count < 1 or count != occurrence_count:
        raise ValueError("occurrence_count must be a positive integer")
    intervals = _parse_intervals(raw_trial_intervals, count + width - 1)
    mapped = []
    for lo, hi in intervals:
        occurrence_lo = max(lo - width + 1, 0)
        occurrence_hi = min(hi - width + 1, count)
        if occurrence_hi > occurrence_lo:
            mapped.append((occurrence_lo, occurrence_hi))
    return mapped


def empirical_lag_covariances(
    series: np.ndarray,
    trial_intervals: Sequence[Sequence[int]],
    lags: Iterable[int] | int,
) -> dict[int, np.ndarray]:
    """Estimate within-trial lag covariances with segment-wide centering.

    For each requested non-negative lag ``k``, this computes

    ``R(k) = mean_t[(Z[t+k] - mu) (Z[t] - mu)^T]``

    where ``mu`` is the mean over *all* rows of ``series``.  The mean is
    computed once, while ``t`` ranges only over pairs contained in one of the
    supplied half-open trial intervals.  Thus the returned matrix has rows
    indexed by the future coordinate ``Z[t+k]`` and columns indexed by the
    present coordinate ``Z[t]``.  The denominator is the number of valid
    within-trial pairs (a population covariance convention).

    Every requested lag is represented in the returned dictionary.  If a lag
    has no valid within-trial pairs, the function raises ``ValueError`` rather
    than silently omitting that lag.
    """
    observations = _finite_array(series, "series")
    if observations.ndim != 2:
        raise ValueError(
            f"series must have shape (frames, dimensions); got {observations.shape}"
        )
    frames, dimensions = observations.shape
    if frames < 1 or dimensions < 1:
        raise ValueError("series must have at least one frame and one dimension")

    intervals = _parse_intervals(trial_intervals, frames)
    requested_lags = _parse_lags(lags)
    mean = observations.mean(axis=0)
    centered = observations - mean

    result: dict[int, np.ndarray] = {}
    unavailable: list[int] = []
    for lag in requested_lags:
        pair_count = sum(max(hi - lo - lag, 0) for lo, hi in intervals)
        if pair_count == 0:
            unavailable.append(lag)
            continue

        covariance = np.zeros((dimensions, dimensions), dtype=float)
        for lo, hi in intervals:
            count = hi - lo - lag
            if count <= 0:
                continue
            future = centered[lo + lag : hi]
            present = centered[lo : hi - lag if lag else hi]
            covariance += future.T @ present
        result[lag] = covariance / float(pair_count)

    if unavailable:
        missing = ", ".join(str(lag) for lag in unavailable)
        raise ValueError(
            f"requested lag(s) have no valid within-trial pairs: {missing}"
        )
    return result


def decompose_covariance_drift(
    r_gen: np.ndarray,
    r_train: np.ndarray,
    r_test: np.ndarray,
) -> dict[str, Any]:
    """Decompose generated-to-test covariance drift in Frobenius space.

    ``U = r_gen - r_train`` and ``V = r_train - r_test`` (the ``U_k`` and
    ``V_k`` terms when the inputs are covariances at lag ``k``) satisfy:

    ``||r_gen-r_test||_F^2 = ||U||_F^2 + ||V||_F^2 + 2 <U,V>_F``.

    The inputs are not symmetrized or regularized: this helper reports the
    matrices supplied by its caller.  The invariant is checked using a
    floating-point tolerance and an exception is raised if it is violated.
    """
    generated = _finite_array(r_gen, "r_gen")
    train = _finite_array(r_train, "r_train")
    test = _finite_array(r_test, "r_test")
    if generated.ndim != 2 or train.ndim != 2 or test.ndim != 2:
        raise ValueError("covariance inputs must be two-dimensional matrices")
    if generated.shape != train.shape or generated.shape != test.shape:
        raise ValueError("covariance inputs must have identical shapes")
    if generated.shape[0] != generated.shape[1]:
        raise ValueError("covariance inputs must be square matrices")

    u = generated - train
    v = train - test
    total = u + v
    u_norm_squared = float(np.sum(u * u))
    v_norm_squared = float(np.sum(v * v))
    cross_term = float(2.0 * np.sum(u * v))
    total_norm_squared = float(np.sum(total * total))
    sum_of_parts = u_norm_squared + v_norm_squared + cross_term
    reconstruction_error = float(abs(sum_of_parts - total_norm_squared))
    reconstruction_relative_error = reconstruction_error / max(
        total_norm_squared, 1e-300)

    tolerance = 128.0 * _FLOAT_EPS * max(
        1.0, abs(sum_of_parts), abs(total_norm_squared)
    )
    if reconstruction_error > tolerance:
        raise RuntimeError(
            "covariance drift Frobenius identity failed: "
            f"error={reconstruction_error:.3e}, tolerance={tolerance:.3e}"
        )

    if cross_term > 0.0:
        cross_sign = "reinforcing"
    elif cross_term < 0.0:
        cross_sign = "cancelling"
    else:
        cross_sign = "zero"

    return {
        "U": u,
        "V": v,
        "U_norm_squared": u_norm_squared,
        "V_norm_squared": v_norm_squared,
        "cross_term": cross_term,
        "total_norm_squared": total_norm_squared,
        "reconstruction_error": reconstruction_error,
        "reconstruction_relative_error": reconstruction_relative_error,
        "cross_sign": cross_sign,
    }

"""Independent exact block measurements and weighted-OLS reference primitives.

This module has no producer dependencies. Block inputs are in-memory, one-dimensional
NumPy float32 traces indexed by integer frame; weighted fitting accepts already-built
source and query design matrices and never reads or derives them from files.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import math
import operator
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]


class BlockStatus(str, Enum):
    """Support status for a three-cycle block measurement."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"


class BlockReason(str, Enum):
    """Reasons a three-cycle block cannot produce a normalized state."""

    INCOMPLETE_BLOCK_SUPPORT = "incomplete_block_support"
    NONFINITE_BLOCK_FRAME = "nonfinite_block_frame"
    ZERO_SCALE = "zero_scale"
    NONFINITE_STATE_CONVERSION = "nonfinite_state_conversion"



@dataclass(frozen=True)
class BlockMeasurement:
    """Exact block quantities plus the protocol-prescribed float64 psi value.

    For unsupported inputs, quantities that can be computed before the support
    failure are retained; ``signature`` and ``psi`` are present only when the
    exact local scale is positive.
    """

    status: BlockStatus
    reason: BlockReason | None
    cycle_means: tuple[Fraction, Fraction, Fraction] | None
    cycle_centers: tuple[Fraction, Fraction, Fraction] | None
    U_tilde: Fraction | None
    s2: Fraction | None
    sign: int | None
    signature: tuple[int, Fraction] | None
    psi: np.float64 | None

    @property
    def supported(self) -> bool:
        """Whether this block has a defined normalized state."""

        return self.status is BlockStatus.SUPPORTED


class WeightedOLSStatus(str, Enum):
    """Outcome of the independent full-column-rank weighted OLS fit."""

    FULL_RANK = "full_rank"
    SOURCE_ZERO_NORM = "source_zero_norm"
    UNDEFINED = "undefined"


class WeightedOLSReason(str, Enum):
    """Reasons weighted OLS predictions and leverage are undefined."""

    SOURCE_ZERO_NORM = "source_zero_norm"
    RANK_DEFICIENT = "rank_deficient"


@dataclass(frozen=True)
class WeightedOLSResult:
    """Weighted OLS diagnostics and, only for a full-rank fit, its outputs.

    ``coefficients`` are in the original (unscaled) source-column units.
    ``leverage`` is the unweighted design leverage of each query row,
    ``q (X' W X)^-1 q'``; query rows do not affect any source fit quantity.
    """

    status: WeightedOLSStatus
    reason: WeightedOLSReason | None
    column_scales: Float64Array
    rank: int
    nominal_df: int
    tau: float
    singular_values: Float64Array
    coefficients: Float64Array | None
    predictions: Float64Array | None
    leverage: Float64Array | None


def _unsupported_block(
    reason: BlockReason,
    *,
    cycle_means: tuple[Fraction, Fraction, Fraction] | None = None,
    cycle_centers: tuple[Fraction, Fraction, Fraction] | None = None,
    normalized_contrast: Fraction | None = None,
    scale_squared: Fraction | None = None,
    sign: int | None = None,
) -> BlockMeasurement:
    return BlockMeasurement(
        status=BlockStatus.UNSUPPORTED,
        reason=reason,
        cycle_means=cycle_means,
        cycle_centers=cycle_centers,
        U_tilde=normalized_contrast,
        s2=scale_squared,
        sign=sign,
        signature=None,
        psi=None,
    )


def _frame_bounds(cycle_bounds: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Validate three integer half-open intervals without coercing floats."""

    try:
        if len(cycle_bounds) != 3:
            raise ValueError("exactly three cycle bounds are required")
    except TypeError as exc:
        raise ValueError("cycle_bounds must contain exactly three intervals") from exc

    result: list[tuple[int, int]] = []
    for interval in cycle_bounds:
        if len(interval) != 2:
            raise ValueError("each cycle bound must be a (start, stop) pair")
        pair: list[int] = []
        for bound in interval:
            if isinstance(bound, (bool, np.bool_)):
                raise ValueError("frame bounds must be integers, not booleans")
            try:
                pair.append(operator.index(bound))
            except TypeError as exc:
                raise ValueError("frame bounds must be integers") from exc
        start, stop = pair
        if stop <= start:
            raise ValueError("each cycle must have positive frame support")
        result.append((start, stop))
    return tuple(result)


def _exact_linear_residual_rms_squared(
    values: tuple[Fraction, ...], first_frame: int
) -> Fraction:
    """Fit intercept and slope by exact normal equations, then return RSS/n."""

    n = len(values)
    frame_indices = range(first_frame, first_frame + n)
    sum_t = Fraction(sum(frame_indices))
    sum_t_squared = Fraction(sum(t * t for t in frame_indices))
    sum_y = sum(values, Fraction())
    sum_ty = sum((Fraction(t) * value for t, value in zip(frame_indices, values)), Fraction())
    determinant = n * sum_t_squared - sum_t * sum_t
    if determinant == 0:
        raise ValueError("linear OLS requires at least two distinct frame indices")

    slope = (n * sum_ty - sum_t * sum_y) / determinant
    intercept = (sum_y - slope * sum_t) / n
    residual_sum_squared = sum(
        (value - intercept - slope * t) ** 2
        for t, value in zip(frame_indices, values)
    )
    return residual_sum_squared / n


def measure_three_cycle_block(
    trace: Float32Array,
    cycle_bounds: Sequence[tuple[int, int]],
) -> BlockMeasurement:
    """Measure a supported 3-cycle block using exact stored-float32 rationals.

    ``trace`` must be a one-dimensional NumPy array with dtype exactly float32;
    its array positions are the actual integer frame indices. ``cycle_bounds``
    are three consecutive, half-open ``(start, stop)`` frame intervals. Bounds
    outside the trace, gaps/overlaps, or nonfinite selected values produce an
    explicit unsupported result. Cycle means, centers, normalized contrast,
    and block residual RMS-squared are exact ``Fraction`` values. The returned
    psi is computed only as ``float64(float(U) / sqrt(float(s_squared)))``.
    """

    if not isinstance(trace, np.ndarray) or trace.dtype != np.dtype(np.float32) or trace.ndim != 1:
        raise TypeError("trace must be a one-dimensional NumPy float32 array")
    bounds = _frame_bounds(cycle_bounds)
    if any(bounds[i][1] != bounds[i + 1][0] for i in range(2)):
        return _unsupported_block(BlockReason.INCOMPLETE_BLOCK_SUPPORT)
    first_frame, stop_frame = bounds[0][0], bounds[-1][1]
    if first_frame < 0 or stop_frame > trace.size:
        return _unsupported_block(BlockReason.INCOMPLETE_BLOCK_SUPPORT)

    block_values = trace[first_frame:stop_frame]
    if not bool(np.isfinite(block_values).all()):
        return _unsupported_block(BlockReason.NONFINITE_BLOCK_FRAME)
    exact_values = tuple(Fraction.from_float(float(value)) for value in block_values)

    cycle_means = tuple(
        sum(
            exact_values[start - first_frame : stop - first_frame],
            Fraction(),
        )
        / (stop - start)
        for start, stop in bounds
    )
    cycle_centers = tuple(Fraction(start + stop - 1, 2) for start, stop in bounds)
    contrast_coefficients = (
        cycle_centers[2] - cycle_centers[1],
        cycle_centers[0] - cycle_centers[2],
        cycle_centers[1] - cycle_centers[0],
    )
    coefficient_norm = sum(map(abs, contrast_coefficients), Fraction())
    normalized_contrast = sum(
        coefficient * mean
        for coefficient, mean in zip(contrast_coefficients, cycle_means)
    ) / coefficient_norm

    scale_squared = _exact_linear_residual_rms_squared(exact_values, first_frame)
    sign = (normalized_contrast > 0) - (normalized_contrast < 0)
    if scale_squared == 0:
        return _unsupported_block(
            BlockReason.ZERO_SCALE,
            cycle_means=cycle_means,
            cycle_centers=cycle_centers,
            normalized_contrast=normalized_contrast,
            scale_squared=scale_squared,
            sign=sign,
        )

    psi_value = float(normalized_contrast) / math.sqrt(float(scale_squared))
    if not math.isfinite(psi_value):
        return _unsupported_block(
            BlockReason.NONFINITE_STATE_CONVERSION,
            cycle_means=cycle_means,
            cycle_centers=cycle_centers,
            normalized_contrast=normalized_contrast,
            scale_squared=scale_squared,
            sign=sign,
        )
    signature = (sign, normalized_contrast**2 / scale_squared)
    return BlockMeasurement(
        status=BlockStatus.SUPPORTED,
        reason=None,
        cycle_means=cycle_means,
        cycle_centers=cycle_centers,
        U_tilde=normalized_contrast,
        s2=scale_squared,
        sign=sign,
        signature=signature,
        psi=np.float64(psi_value),
    )


def _float64_matrix(value: ArrayLike, name: str) -> Float64Array:
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be representable as float64") from exc
    if result.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    return result


def _float64_vector(value: ArrayLike, name: str) -> Float64Array:
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be representable as float64") from exc
    if result.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite values")
    return result


def fit_weighted_ols(
    source_X: ArrayLike,
    source_y: ArrayLike,
    source_weights: ArrayLike,
    query_X: ArrayLike,
) -> WeightedOLSResult:
    """Fit source-only scaled weighted OLS with rank diagnostics for all designs.

    Inputs are already-built matrices/vectors and are converted to float64.
    Weights must be finite and nonnegative; zero weights are allowed. Source
    scales are ``sqrt(sum(w * X**2))``; zero-norm columns are represented by
    zero columns in the weighted design so rank diagnostics remain available.
    There is no centering or intercept. Numerical rank counts singular values
    strictly greater than ``eps64 * max(n, p) * sigma_max``; only a full-rank
    positive-scale model is solved with QR, with no fallback solution.
    ``nominal_df`` is ``n - rank``.
    """

    X = _float64_matrix(source_X, "source_X")
    y = _float64_vector(source_y, "source_y")
    weights = _float64_vector(source_weights, "source_weights")
    queries = _float64_matrix(query_X, "query_X")
    n, p = X.shape
    if n == 0 or p == 0:
        raise ValueError("source_X must have at least one row and one column")
    if y.shape != (n,):
        raise ValueError("source_y length must match source_X rows")
    if weights.shape != (n,):
        raise ValueError("source_weights length must match source_X rows")
    if queries.shape[1] != p:
        raise ValueError("query_X columns must match source_X columns")
    if bool((weights < 0).any()):
        raise ValueError("source_weights must be nonnegative")

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        squared_scales = np.sum(weights[:, None] * np.square(X), axis=0, dtype=np.float64)
        column_scales = np.sqrt(squared_scales)
    if not bool(np.isfinite(column_scales).all()):
        raise ValueError("source weighted column scales must be finite")
    zero_norm = column_scales == 0
    sqrt_weights = np.sqrt(weights)
    scaled_X = np.zeros_like(X)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        np.divide(X, column_scales, out=scaled_X, where=~zero_norm)
        A = sqrt_weights[:, None] * scaled_X
    if not bool(np.isfinite(A).all()):
        raise ValueError("weighted scaled source design must be finite")
    singular_values = np.linalg.svd(A, compute_uv=False)
    tau = np.finfo(np.float64).eps * max(n, p) * float(singular_values[0])
    rank = int(np.count_nonzero(singular_values > tau))
    nominal_df = n - rank

    if bool(zero_norm.any()):
        return WeightedOLSResult(
            status=WeightedOLSStatus.SOURCE_ZERO_NORM,
            reason=WeightedOLSReason.SOURCE_ZERO_NORM,
            column_scales=column_scales,
            rank=rank,
            nominal_df=nominal_df,
            tau=tau,
            singular_values=singular_values,
            coefficients=None,
            predictions=None,
            leverage=None,
        )
    if rank < p:
        return WeightedOLSResult(
            status=WeightedOLSStatus.UNDEFINED,
            reason=WeightedOLSReason.RANK_DEFICIENT,
            column_scales=column_scales,
            rank=rank,
            nominal_df=nominal_df,
            tau=tau,
            singular_values=singular_values,
            coefficients=None,
            predictions=None,
            leverage=None,
        )

    Q, R = np.linalg.qr(A, mode="reduced")
    weighted_y = sqrt_weights * y
    scaled_coefficients = np.linalg.solve(R, Q.T @ weighted_y)
    query_scaled = queries / column_scales
    predictions = query_scaled @ scaled_coefficients
    if queries.shape[0] == 0:
        leverage = np.empty(0, dtype=np.float64)
    else:
        leverage_coordinates = np.linalg.solve(R.T, query_scaled.T).T
        leverage = np.sum(np.square(leverage_coordinates), axis=1)
    coefficients = scaled_coefficients / column_scales
    return WeightedOLSResult(
        status=WeightedOLSStatus.FULL_RANK,
        reason=None,
        column_scales=column_scales,
        rank=rank,
        nominal_df=nominal_df,
        tau=tau,
        singular_values=singular_values,
        coefficients=coefficients,
        predictions=predictions,
        leverage=leverage,
    )


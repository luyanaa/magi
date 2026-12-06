"""Independent numerical primitives for the E5 real-data audit.

This module deliberately does not import producer, frozen-model, or old audit
helpers. The integration layer that reads the producer's final output schema is
written only after the run artifact exists; these primitives operate on actual
arrays supplied by that layer and do not synthesize neural responses.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


class AuditError(ValueError):
    """Raised when an audited value violates its frozen numeric contract."""


@dataclass(frozen=True)
class NumericComparison:
    status: str
    finite_pairs: int
    matched_nan_pairs: int
    max_absolute_difference: float | None
    max_scaled_difference: float | None
    within_tolerance: bool


def compare_numeric(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> NumericComparison:
    """Compare numeric arrays while preserving NaN support and infinity errors.

    Matching NaNs are excluded only as unsupported positions. A shape or NaN
    topology mismatch and any infinity fail. An all-NaN pair is explicitly
    unsupported rather than being reported as a successful numeric equality.
    """
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if a.shape != e.shape:
        return NumericComparison("shape_mismatch", 0, 0, None, None, False)
    if absolute_tolerance < 0 or relative_tolerance < 0:
        raise AuditError("tolerances must be nonnegative")
    if a.size == 0:
        return NumericComparison("empty", 0, 0, None, None, False)

    na = np.isnan(a)
    ne = np.isnan(e)
    if np.any(na ^ ne):
        return NumericComparison("nan_mask_mismatch", 0, int(np.count_nonzero(na & ne)), None, None, False)
    matched_nan = int(np.count_nonzero(na & ne))
    finite = np.isfinite(a) & np.isfinite(e)
    if np.any(~finite & ~(na & ne)):
        return NumericComparison("unexpected_infinity", int(np.count_nonzero(finite)), matched_nan, None, None, False)
    count = int(np.count_nonzero(finite))
    if count == 0:
        return NumericComparison("unsupported_all_nan", 0, matched_nan, None, None, False)

    av = a[finite]
    ev = e[finite]
    absolute = np.abs(av - ev)
    scale = absolute_tolerance + relative_tolerance * np.maximum(np.abs(av), np.abs(ev))
    scaled = np.empty_like(absolute)
    positive = scale > 0
    scaled[positive] = absolute[positive] / scale[positive]
    scaled[~positive] = np.where(absolute[~positive] == 0.0, 0.0, np.inf)
    max_absolute = float(np.max(absolute))
    max_scaled = float(np.max(scaled))
    return NumericComparison(
        "compared",
        count,
        matched_nan,
        max_absolute,
        max_scaled,
        bool(max_scaled <= 1.0),
    )


def standardized_ridge_lstsq(
    residual: np.ndarray,
    columns: np.ndarray,
    *,
    alpha: float = 0.001,
    minimum_rows: int = 100,
    row_weights: np.ndarray | None = None,
) -> dict:
    """Fit standardized zero-prior corrections via augmented weighted lstsq.

    The caller must pass the actual finite calibration rows after applying the
    frozen source/truth/feature-validity mask. Intercept is unpenalized. Each
    predictor is centered and scaled using calibration rows only with ddof=0;
    ridge pseudo-rows penalize only standardized correction coordinates.
    """
    r = np.asarray(residual, dtype=np.float64).reshape(-1)
    x = np.asarray(columns, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] != r.size:
        raise AuditError("residual and calibration-column row counts must match")
    n, p = x.shape
    if alpha < 0 or minimum_rows < 0:
        raise AuditError("alpha and minimum_rows must be nonnegative")
    if row_weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(row_weights, dtype=np.float64).reshape(-1)
        if w.size != n:
            raise AuditError("row-weight count must match calibration rows")
    if np.any(~np.isfinite(r)) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(w)):
        return {"status": "numerical_failure", "reason": "nonfinite_calibration_input", "n_calibration": n}
    if np.any(w <= 0):
        raise AuditError("calibration row weights must be positive")
    if n < minimum_rows:
        return {"status": "insufficient_calibration", "reason": "below_minimum_calibration_support", "n_calibration": n}
    if n == 0:
        return {"status": "insufficient_calibration", "reason": "empty_calibration", "n_calibration": 0}

    wsum = float(np.sum(w))
    if not np.isfinite(wsum) or wsum <= 0:
        return {"status": "numerical_failure", "reason": "invalid_weight_sum", "n_calibration": n}
    mean_r = float(np.sum(w * r) / wsum)
    if p == 0:
        if not np.isfinite(mean_r):
            return {"status": "numerical_failure", "reason": "nonfinite_intercept", "n_calibration": n}
        return {
            "status": "fitted",
            "reason": "",
            "n_calibration": n,
            "mean_x": [],
            "sd_x": [],
            "theta_standardized": [],
            "raw_correction": [],
            "intercept_centered": mean_r,
            "intercept_original": mean_r,
            "rank": 1,
            "condition_standardized": 1.0,
            "rank_tolerance": 0.0,
        }

    mean_x = np.sum(w[:, None] * x, axis=0) / wsum
    centered = x - mean_x
    sd = np.sqrt(np.sum(w[:, None] * centered * centered, axis=0) / wsum)
    threshold = 1e-12 * np.maximum(1.0, np.max(np.abs(x), axis=0))
    if np.any(~np.isfinite(sd)):
        return {"status": "numerical_failure", "reason": "nonfinite_predictor_scale", "n_calibration": n}
    if np.any(sd <= threshold):
        return {
            "status": "zero_variance",
            "reason": "centered_component_population_sd_at_or_below_numeric_threshold",
            "n_calibration": n,
            "mean_x": mean_x.tolist(),
            "sd_x": sd.tolist(),
            "sd_threshold": threshold.tolist(),
        }

    z = centered / sd
    design = np.column_stack((np.ones(n, dtype=np.float64), z))
    rank_singular = np.linalg.svd(design, compute_uv=False)
    rank_tolerance = max(design.shape) * np.finfo(np.float64).eps * rank_singular[0]
    rank = int(np.count_nonzero(rank_singular > rank_tolerance))
    condition = float(rank_singular[0] / rank_singular[-1]) if rank_singular[-1] > 0 else float("inf")
    if rank < p + 1:
        return {
            "status": "rank_failure",
            "reason": "rank_deficient_calibration_design",
            "n_calibration": n,
            "mean_x": mean_x.tolist(),
            "sd_x": sd.tolist(),
            "rank": rank,
            "rank_tolerance": float(rank_tolerance),
            "condition_standardized": condition,
        }

    sqrt_w_norm = np.sqrt(w / wsum)
    weighted_design = design * sqrt_w_norm[:, None]
    weighted_response = r * sqrt_w_norm
    penalty = np.zeros((p, p + 1), dtype=np.float64)
    penalty[:, 1:] = np.sqrt(alpha) * np.eye(p, dtype=np.float64)
    augmented_design = np.vstack((weighted_design, penalty))
    augmented_response = np.concatenate((weighted_response, np.zeros(p, dtype=np.float64)))
    try:
        theta, _residuals, augmented_rank, augmented_singular = np.linalg.lstsq(
            augmented_design, augmented_response, rcond=None
        )
    except np.linalg.LinAlgError:
        return {"status": "numerical_failure", "reason": "augmented_lstsq_failed", "n_calibration": n}
    if augmented_rank < p + 1 or np.any(~np.isfinite(theta)):
        return {"status": "numerical_failure", "reason": "nonfinite_or_rank_deficient_augmented_solution", "n_calibration": n}

    beta = theta[1:] / sd
    intercept_original = float(theta[0] - mean_x @ beta)
    if np.any(~np.isfinite(beta)) or not np.isfinite(intercept_original):
        return {"status": "numerical_failure", "reason": "nonfinite_calibration_solution", "n_calibration": n}
    return {
        "status": "fitted",
        "reason": "",
        "n_calibration": n,
        "mean_x": mean_x.tolist(),
        "sd_x": sd.tolist(),
        "sd_threshold": threshold.tolist(),
        "theta_standardized": theta[1:].tolist(),
        "raw_correction": beta.tolist(),
        "intercept_centered": float(theta[0]),
        "intercept_original": intercept_original,
        "rank": rank,
        "rank_tolerance": float(rank_tolerance),
        "condition_standardized": condition,
        "augmented_lstsq_rank": int(augmented_rank),
        "augmented_singular_values": augmented_singular.tolist(),
    }


def apply_standardized_correction(base: np.ndarray, columns: np.ndarray, fit: Mapping) -> np.ndarray:
    """Apply a fitted calibration correction without clipping or imputation."""
    base_array = np.asarray(base, dtype=np.float64)
    if fit.get("status") != "fitted":
        return np.full(base_array.shape, np.nan, dtype=np.float64)
    x = np.asarray(columns, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != base_array.size:
        raise AuditError("prediction base and feature row counts must match")
    mean_x = np.asarray(fit.get("mean_x", []), dtype=np.float64)
    sd_x = np.asarray(fit.get("sd_x", []), dtype=np.float64)
    theta = np.asarray(fit.get("theta_standardized", []), dtype=np.float64)
    if x.shape[1] != mean_x.size or mean_x.size != sd_x.size or sd_x.size != theta.size:
        raise AuditError("fit feature dimension does not match prediction features")
    prediction = base_array + float(fit["intercept_centered"])
    if theta.size:
        prediction = prediction + ((x - mean_x) / sd_x) @ theta
    return prediction


def channel_losses(
    truth: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    masks: Mapping[str, np.ndarray],
) -> dict:
    """Return per-channel MSE/MAE on declared masks; never shrink a mask.

    The supplied mask for each arm/contrast must already be the frozen exact
    joint support. A nonfinite fitted prediction on any true masked point is a
    numerical audit failure, not a reason to silently omit that point.
    """
    y = np.asarray(truth, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    result: dict[str, dict] = {}
    for name, prediction in predictions.items():
        p = np.asarray(prediction, dtype=np.float64)
        if p.ndim == 1:
            p = p[:, None]
        m = np.asarray(masks[name], dtype=bool)
        if p.shape != y.shape or m.shape != y.shape:
            raise AuditError(f"truth, prediction, and mask shapes differ for {name}")
        if np.any(m & ~np.isfinite(y)):
            raise AuditError(f"declared support contains nonfinite truth for {name}")
        if np.any(m & ~np.isfinite(p)):
            raise AuditError(f"nonfinite fitted prediction on declared valid support for {name}")
        by_channel = []
        for c in range(y.shape[1]):
            keep = m[:, c]
            if not np.any(keep):
                by_channel.append({"status": "no_support", "n_frames": 0, "mse": None, "mae": None})
                continue
            error = p[keep, c] - y[keep, c]
            by_channel.append({
                "status": "scored",
                "n_frames": int(np.count_nonzero(keep)),
                "mse": float(np.mean(error * error)),
                "mae": float(np.mean(np.abs(error))),
            })
        defined = [x for x in by_channel if x["status"] == "scored"]
        result[name] = {
            "channels": by_channel,
            "defined_channels": len(defined),
            "channel_mean_mse": float(np.mean([x["mse"] for x in defined])) if defined else None,
            "channel_mean_mae": float(np.mean([x["mae"] for x in defined])) if defined else None,
        }
    return result


def comparator_selfcheck() -> None:
    """Guard against the prior vacuous finite-pair NaN-mask comparison bug."""
    unequal = compare_numeric(
        np.array([1.0, 2.0]), np.array([1.0, 3.0]), absolute_tolerance=0.0, relative_tolerance=0.0
    )
    if unequal.status != "compared" or unequal.max_absolute_difference != 1.0 or unequal.within_tolerance:
        raise AssertionError("finite unequal comparator case did not report absolute difference 1")

    matching_nan = compare_numeric(
        np.array([np.nan, 1.0]), np.array([np.nan, 3.0]), absolute_tolerance=0.0, relative_tolerance=0.0
    )
    if (
        matching_nan.status != "compared"
        or matching_nan.finite_pairs != 1
        or matching_nan.matched_nan_pairs != 1
        or matching_nan.max_absolute_difference != 2.0
        or matching_nan.within_tolerance
    ):
        raise AssertionError("matching NaNs were ignored only at that pair; the unequal finite pair must report difference 2")

    all_nan = compare_numeric(
        np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), absolute_tolerance=0.0, relative_tolerance=0.0
    )
    if all_nan.status != "unsupported_all_nan" or all_nan.within_tolerance:
        raise AssertionError("all-NaN unsupported arrays were mislabeled as numeric equality")

    mismatch = compare_numeric(
        np.array([np.nan, 1.0]), np.array([1.0, np.nan]), absolute_tolerance=0.0, relative_tolerance=0.0
    )
    if mismatch.status != "nan_mask_mismatch" or mismatch.within_tolerance:
        raise AssertionError("different NaN placement was not rejected")


if __name__ == "__main__":
    comparator_selfcheck()
    print("comparator_selfcheck: PASS; all-NaN inputs remain unsupported, not scored")

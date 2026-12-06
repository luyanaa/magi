"""Frozen PCA-pattern-window Gaussian ridge experiment core."""
from __future__ import annotations

import os

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

from dataclasses import dataclass
from math import ceil, floor, pi
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import pdist
from scipy.special import ndtr
from scipy.stats import chi2

LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
HISTORY_LAGS_SECONDS = (1.0, 5.0, 10.0, 20.0, 30.0)
N_PCS = 3
N_TARGETS = 6
ENERGY_DRAWS = 128


class PCARankDeficientError(RuntimeError):
    """A frozen three-component PCA fit cannot be formed without padding."""


class NotEstimableError(RuntimeError):
    """The frozen stage has insufficient legal support for its declared fit."""


class AllCandidatesInvalidError(NotEstimableError):
    """A model group had no valid frozen ridge candidate."""

    def __init__(self, message: str, candidate_audits: Mapping[str, Any]):
        super().__init__(message)
        self.candidate_audits = candidate_audits

class FinalRefitError(RuntimeError):
    """The selected final model could not be refit; retain all inner audits."""

    def __init__(self, message: str, candidate_audits: Mapping[str, Any]):
        super().__init__(message)
        self.candidate_audits = candidate_audits



class NonFiniteDataError(ValueError):
    """A nonfinite value occurred in a frozen analysis stage."""

class CovarianceValidationError(RuntimeError):
    """A calibration covariance failed the frozen symmetry check."""


@dataclass(frozen=True)
class PCAFit:
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    nonconstant_channels: int


@dataclass(frozen=True)
class TargetTransform:
    mean: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class RidgeFit:
    intercept: np.ndarray
    coefficients: np.ndarray


@dataclass(frozen=True)
class CovarianceFit:
    sample_covariance: np.ndarray
    covariance: np.ndarray
    cholesky: np.ndarray
    residual_mean: np.ndarray
    symmetry_tolerance: float


def require_finite(name: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise NonFiniteDataError(f"{name} contains nonfinite values")


def horizon_frames(rate_hz: float) -> dict[str, int]:
    rate = float(rate_hz)
    result = {"H10": int(ceil(10.0 * rate)), "H30": int(floor(30.0 * rate + 0.5))}
    if result != {"H10": 58, "H30": 171}:
        raise ValueError(f"frozen horizon frame counts changed: {result}")
    return result


def cycle_edges(frame_count: int, first_frame: float, half_period_frames: float) -> np.ndarray:
    full = 2.0 * float(half_period_frames)
    count = int(floor((float(frame_count) - float(first_frame)) / full))
    return np.asarray([floor(float(first_frame) + k * full) for k in range(count + 1)], dtype=np.int64)


def legal_origins(
    edges: np.ndarray,
    cycle_start: int,
    cycle_stop: int,
    horizon: int,
    lag_max: int,
) -> np.ndarray:
    """Origins t in the stage with [t+1,t+H+1) entirely inside its block."""
    stage_start = int(edges[cycle_start])
    stage_stop = int(edges[cycle_stop])
    first = max(stage_start, int(lag_max))
    stop_exclusive = stage_stop - int(horizon)
    if first >= stop_exclusive:
        return np.empty(0, dtype=np.int64)
    return np.arange(first, stop_exclusive, dtype=np.int64)


def origin_cycle_ids(origins: np.ndarray, edges: np.ndarray) -> np.ndarray:
    frame_array = np.asarray(origins, dtype=np.int64)
    if frame_array.size and (frame_array.min() < edges[0] or frame_array.max() >= edges[-1]):
        raise ValueError("origin lies outside complete-cycle support")
    return np.searchsorted(edges, frame_array, side="right").astype(np.int64) - 1


def nominal_phase_features(u_nom: np.ndarray, origins: np.ndarray, first_frame: float, half_period_frames: float) -> np.ndarray:
    t = np.asarray(origins, dtype=np.int64)
    full_cycle_frames = 2.0 * float(half_period_frames)
    phase = 2.0 * pi * (t.astype(np.float64) - float(first_frame)) / full_cycle_frames
    columns: list[np.ndarray] = [np.asarray(u_nom, dtype=np.float64)[t]]
    for harmonic in range(1, 5):
        columns.append(np.sin(harmonic * phase))
        columns.append(np.cos(harmonic * phase))
    return np.column_stack(columns)


def phase_quadrants(origins: np.ndarray, first_frame: float, half_period_frames: float) -> np.ndarray:
    full = 2.0 * float(half_period_frames)
    phase = np.mod((np.asarray(origins, dtype=np.float64) - float(first_frame)) / full, 1.0)
    return np.minimum((phase * 4.0).astype(np.int64), 3)


def fit_pca(training_frames: np.ndarray, labels: Sequence[str]) -> PCAFit:
    data = np.asarray(training_frames, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != len(labels):
        raise ValueError("PCA fit data and literal labels do not align")
    if data.shape[0] < 2:
        raise NotEstimableError("PCA coefficient-fit block has fewer than two frames")
    require_finite("PCA training frames", data)
    mean = np.mean(data, axis=0)
    raw_scale = np.std(data, axis=0, ddof=0)
    nonconstant = raw_scale >= 1e-6
    nonconstant_count = int(np.count_nonzero(nonconstant))
    if nonconstant_count < N_PCS:
        raise PCARankDeficientError(
            f"only {nonconstant_count} channels have training SD >= 1e-6; three PCs are required"
        )
    scale = np.where(raw_scale < 1e-6, 1.0, raw_scale)
    standardized = (data - mean) / scale
    covariance = (standardized.T @ standardized) / data.shape[0]
    require_finite("standardized PCA covariance", covariance)
    eigenvalues_all, eigenvectors_all = np.linalg.eigh(covariance)
    order = np.argsort(-eigenvalues_all, kind="stable")[:N_PCS]
    eigenvalues = eigenvalues_all[order]
    components = eigenvectors_all[:, order]
    if np.any(eigenvalues <= 1e-12):
        raise PCARankDeficientError(
            f"top-three standardized covariance eigenvalues must exceed 1e-12; got {eigenvalues.tolist()}"
        )
    for component_index in range(N_PCS):
        pivot = int(np.argmax(np.abs(components[:, component_index])))
        if components[pivot, component_index] < 0.0:
            components[:, component_index] *= -1.0
    require_finite("PCA components", components)
    return PCAFit(mean, scale, components, eigenvalues, nonconstant_count)


def project_pca(data: np.ndarray, pca: PCAFit) -> np.ndarray:
    values = (np.asarray(data, dtype=np.float64) - pca.mean) / pca.scale
    projected = values @ pca.components
    require_finite("projected PCA scores", projected)
    return projected


def window_summary_targets(pc_scores: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """Summarize [t+1,t+H+1); stable two-pass population SD, with no variance clipping."""
    values = np.asarray(pc_scores, dtype=np.float64)
    t = np.asarray(origins, dtype=np.int64)
    width = int(horizon)
    if values.ndim != 2 or values.shape[1] != N_PCS or width < 1:
        raise ValueError("window target requires a time-by-three-PC matrix and positive width")
    if t.size == 0:
        return np.empty((0, N_TARGETS), dtype=np.float64)
    if np.any(t < 0) or np.any(t + width >= values.shape[0]):
        raise ValueError("forecast window exceeds available target frames")
    windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=width, axis=0)
    selected = windows[t + 1]
    means = np.mean(selected, axis=2)
    standard_deviations = np.std(selected, axis=2, ddof=0)
    targets = np.column_stack((means, standard_deviations))
    require_finite("future six-dimensional target", targets)
    return targets


def build_feature_groups(
    y: np.ndarray,
    pc_scores: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    lag_frames: Sequence[int],
    first_frame: float,
    half_period_frames: float,
) -> dict[str, np.ndarray]:
    t = np.asarray(origins, dtype=np.int64)
    base = np.column_stack((np.asarray(y, dtype=np.float64)[t], nominal_phase_features(u_nom, t, first_frame, half_period_frames)))
    history = np.concatenate([pc_scores[t - int(lag)] for lag in lag_frames], axis=1)
    augmented = np.column_stack((base, history))
    require_finite("baseline features", base)
    require_finite("history features", augmented)
    return {"baseline": base, "history": augmented}


def fit_feature_transform(features: np.ndarray, fit_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float64)
    rows = np.asarray(fit_rows, dtype=np.int64)
    if values.ndim != 2 or rows.ndim != 1 or rows.size == 0:
        raise NotEstimableError("feature scaler requires nonempty coefficient-fit rows")
    training = values[rows]
    require_finite("coefficient-fit features", training)
    mean = np.mean(training, axis=0)
    scale = np.std(training, axis=0, ddof=0)
    scale = np.where(scale <= 1e-12, 1.0, scale)
    return mean, scale


def fit_target_transform(targets: np.ndarray, fit_rows: np.ndarray) -> TargetTransform:
    values = np.asarray(targets, dtype=np.float64)
    rows = np.asarray(fit_rows, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != N_TARGETS or rows.ndim != 1 or rows.size == 0:
        raise NotEstimableError("target scaler requires nonempty six-dimensional coefficient-fit rows")
    training = values[rows]
    require_finite("coefficient-fit targets", training)
    mean = np.mean(training, axis=0)
    scale = np.std(training, axis=0, ddof=0)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return TargetTransform(mean, scale)


def fit_ridge(standardized_features: np.ndarray, normalized_targets: np.ndarray, regularization: float) -> RidgeFit:
    x = np.asarray(standardized_features, dtype=np.float64)
    y = np.asarray(normalized_targets, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] <= 1:
        raise NotEstimableError("ridge fit requires aligned nonempty matrices with at least two rows")
    require_finite("ridge fit features", x)
    require_finite("ridge fit targets", y)
    target_mean = np.mean(y, axis=0)
    centered = y - target_mean
    gram = (x.T @ x) / x.shape[0]
    rhs = (x.T @ centered) / x.shape[0]
    coefficients = np.linalg.solve(gram + float(regularization) * np.eye(x.shape[1]), rhs)
    require_finite("ridge coefficients", coefficients)
    require_finite("ridge intercept", target_mean)
    return RidgeFit(target_mean, coefficients)


def predict_ridge(fit: RidgeFit, standardized_features: np.ndarray) -> np.ndarray:
    predicted = fit.intercept + np.asarray(standardized_features, dtype=np.float64) @ fit.coefficients
    require_finite("ridge predictions", predicted)
    return predicted


def fit_residual_covariance(residuals: np.ndarray) -> CovarianceFit:
    values = np.asarray(residuals, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_TARGETS or values.shape[0] <= 1:
        raise NotEstimableError("calibration covariance requires at least two six-dimensional residuals")
    require_finite("calibration residuals", values)
    residual_mean = np.mean(values, axis=0)
    centered = values - residual_mean
    sample_covariance = (centered.T @ centered) / (values.shape[0] - 1)
    covariance = 0.9 * sample_covariance + 0.1 * np.diag(np.diag(sample_covariance)) + 1e-6 * np.eye(N_TARGETS)
    require_finite("regularized calibration covariance", covariance)
    tolerance = 100.0 * np.finfo(np.float64).eps * max(1.0, float(np.linalg.norm(covariance, ord="fro")))
    if float(np.max(np.abs(covariance - covariance.T))) > tolerance:
        raise CovarianceValidationError(f"calibration covariance symmetry check failed at tolerance {tolerance}")
    covariance = 0.5 * (covariance + covariance.T)
    lower = cholesky(covariance, lower=True, check_finite=True)
    require_finite("calibration Cholesky factor", lower)
    return CovarianceFit(sample_covariance, covariance, lower, residual_mean, tolerance)


def gaussian_nll(targets: np.ndarray, means: np.ndarray, lower: np.ndarray) -> np.ndarray:
    observed = np.asarray(targets, dtype=np.float64)
    predicted = np.asarray(means, dtype=np.float64)
    if observed.ndim != 2 or predicted.shape != observed.shape or observed.shape[1] != lower.shape[0]:
        raise ValueError("Gaussian NLL dimensions do not align")
    white = solve_triangular(lower, (observed - predicted).T, lower=True, check_finite=False)
    quadratic = np.sum(white * white, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(lower)))
    nll = 0.5 * (observed.shape[1] * np.log(2.0 * pi) + logdet + quadratic)
    require_finite("joint Gaussian NLL", nll)
    return nll


def _normal_crps(targets: np.ndarray, means: np.ndarray, variance: np.ndarray) -> np.ndarray:
    sigma = np.sqrt(np.asarray(variance, dtype=np.float64))
    standardized = (np.asarray(targets, dtype=np.float64) - np.asarray(means, dtype=np.float64)) / sigma
    density = np.exp(-0.5 * standardized * standardized) / np.sqrt(2.0 * pi)
    return sigma * (
        standardized * (2.0 * ndtr(standardized) - 1.0)
        + 2.0 * density
        - 1.0 / np.sqrt(pi)
    )


def score_predictions(
    targets_normalized: np.ndarray,
    means_normalized: np.ndarray,
    covariance: np.ndarray,
    lower: np.ndarray,
    common_standard_normals: np.ndarray,
    target_transform: TargetTransform,
) -> dict[str, np.ndarray]:
    target = np.asarray(targets_normalized, dtype=np.float64)
    mean = np.asarray(means_normalized, dtype=np.float64)
    normals = np.asarray(common_standard_normals, dtype=np.float64)
    if target.shape != mean.shape or target.ndim != 2 or target.shape[1] != N_TARGETS:
        raise ValueError("score target and prediction dimensions do not align")
    if normals.shape != (ENERGY_DRAWS, N_TARGETS):
        raise ValueError("frozen common energy-score draws have the wrong shape")
    require_finite("score targets", target)
    require_finite("score predictions", mean)
    require_finite("common standard-normal draws", normals)
    nll = gaussian_nll(target, mean, lower)
    noise = normals @ lower.T
    pair_term = float(np.sum(pdist(noise, metric="euclidean")) / (ENERGY_DRAWS * (ENERGY_DRAWS - 1)))
    energy = np.empty(target.shape[0], dtype=np.float64)
    for start in range(0, target.shape[0], 64):
        stop = min(start + 64, target.shape[0])
        difference = mean[start:stop, None, :] + noise[None, :, :] - target[start:stop, None, :]
        energy[start:stop] = np.mean(np.linalg.norm(difference, axis=2), axis=1) - pair_term
    variance = np.diag(covariance)
    marginal_crps = _normal_crps(target, mean, variance)
    white = solve_triangular(lower, (target - mean).T, lower=True, check_finite=False)
    mahalanobis2 = np.sum(white * white, axis=0)
    levels = np.asarray([0.5, 0.8, 0.9], dtype=np.float64)
    coverage = mahalanobis2[:, None] <= chi2.ppf(levels, df=N_TARGETS)[None, :]
    raw_std_mean = mean[:, 3:] * target_transform.scale[None, 3:] + target_transform.mean[None, 3:]
    raw_std_sigma = np.sqrt(variance[3:])[None, :] * target_transform.scale[None, 3:]
    negative_raw_std_probability = ndtr(-raw_std_mean / raw_std_sigma)
    for name, values in (
        ("energy score", energy),
        ("marginal CRPS", marginal_crps),
        ("Mahalanobis distance", mahalanobis2),
        ("ellipsoid coverage", coverage),
        ("negative raw-SD probability", negative_raw_std_probability),
    ):
        if values.dtype.kind == "b":
            continue
        require_finite(name, values)
    return {
        "nll": nll,
        "energy": energy,
        "marginal_crps": marginal_crps,
        "mahalanobis2": mahalanobis2,
        "coverage": coverage,
        "negative_raw_std_probability": negative_raw_std_probability,
    }



def _standardize(features: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    standardized = (np.asarray(features, dtype=np.float64) - mean) / scale
    require_finite("standardized regression features", standardized)
    return standardized


def _normalized_targets(targets: np.ndarray, transform: TargetTransform) -> np.ndarray:
    normalized = (np.asarray(targets, dtype=np.float64) - transform.mean) / transform.scale
    require_finite("normalized six-dimensional targets", normalized)
    return normalized


def _lambda_candidates(
    features_by_group: Mapping[str, np.ndarray],
    targets_normalized: np.ndarray,
    n_fit: int,
    n_calibration: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    fit_rows = np.arange(n_fit, dtype=np.int64)
    candidate_audits: dict[str, dict[str, Any]] = {}
    candidate_arrays: dict[str, dict[str, np.ndarray]] = {}
    validation_start = n_fit + n_calibration
    for group_name, features in features_by_group.items():
        x_mean, x_scale = fit_feature_transform(features, fit_rows)
        standardized = _standardize(features, x_mean, x_scale)
        audits: list[dict[str, Any]] = []
        arrays: dict[str, np.ndarray] = {
            "feature_mean": x_mean,
            "feature_scale": x_scale,
            "validation_features_raw": features[validation_start:],
            "calibration_features_raw": features[n_fit:validation_start],
            "validation_targets_normalized": targets_normalized[validation_start:],
            "calibration_targets_normalized": targets_normalized[n_fit:validation_start],
        }
        valid_losses: list[tuple[float, float]] = []
        for candidate_index, regularization in enumerate(LAMBDA_GRID, start=1):
            prefix = f"candidate_{candidate_index:02d}"
            try:
                fit = fit_ridge(standardized[:n_fit], targets_normalized[:n_fit], regularization)
            except np.linalg.LinAlgError as error:
                audits.append({
                    "lambda": regularization,
                    "status": "failed_linear_solve",
                    "validation_nll": None,
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": __import__("traceback").format_exc(),
                })
                continue
            calibration_mean = predict_ridge(fit, standardized[n_fit:validation_start])
            residuals = targets_normalized[n_fit:validation_start] - calibration_mean
            covariance_fit = fit_residual_covariance(residuals)
            validation_mean = predict_ridge(fit, standardized[validation_start:])
            validation_nll = gaussian_nll(
                targets_normalized[validation_start:], validation_mean, covariance_fit.cholesky
            )
            loss = float(np.mean(validation_nll))
            if not np.isfinite(loss):
                raise NonFiniteDataError(f"candidate lambda={regularization} validation NLL is nonfinite")
            valid_losses.append((loss, regularization))
            audits.append({"lambda": regularization, "status": "ok", "validation_nll": loss})
            arrays[f"{prefix}_intercept"] = fit.intercept
            arrays[f"{prefix}_coefficients"] = fit.coefficients
            arrays[f"{prefix}_calibration_residuals"] = residuals
            arrays[f"{prefix}_calibration_sample_covariance"] = covariance_fit.sample_covariance
            arrays[f"{prefix}_calibration_covariance"] = covariance_fit.covariance
            arrays[f"{prefix}_calibration_cholesky"] = covariance_fit.cholesky
            arrays[f"{prefix}_validation_mean"] = validation_mean
        if not valid_losses:
            candidate_audits[group_name] = {
                "status": "all_candidates_invalid",
                "selected_lambda": None,
                "selected_validation_nll": None,
                "candidates": audits,
            }
            candidate_arrays[group_name] = arrays
            continue
        selected_loss, selected_lambda = min(valid_losses, key=lambda item: (item[0], -item[1]))
        candidate_audits[group_name] = {
            "status": "ok",
            "selected_lambda": float(selected_lambda),
            "selected_validation_nll": float(selected_loss),
            "candidates": audits,
        }
        candidate_arrays[group_name] = arrays
    invalid = [name for name, audit in candidate_audits.items() if audit["status"] != "ok"]
    if invalid:
        raise AllCandidatesInvalidError(
            f"all nine ridge candidates failed for group(s): {', '.join(invalid)}",
            candidate_audits,
        )
    return candidate_audits, candidate_arrays


def _fit_final_group(
    features: np.ndarray,
    normalized_targets: np.ndarray,
    n_fit: int,
    n_calibration: int,
    selected_lambda: float,
) -> tuple[RidgeFit, CovarianceFit, np.ndarray, np.ndarray, np.ndarray]:
    fit_rows = np.arange(n_fit, dtype=np.int64)
    x_mean, x_scale = fit_feature_transform(features, fit_rows)
    standardized = _standardize(features, x_mean, x_scale)
    fit = fit_ridge(standardized[:n_fit], normalized_targets[:n_fit], selected_lambda)
    calibration_stop = n_fit + n_calibration
    calibration_mean = predict_ridge(fit, standardized[n_fit:calibration_stop])
    calibration_residuals = normalized_targets[n_fit:calibration_stop] - calibration_mean
    covariance_fit = fit_residual_covariance(calibration_residuals)
    return fit, covariance_fit, x_mean, x_scale, calibration_residuals


def _metric_mean(scores: Mapping[str, np.ndarray]) -> dict[str, Any]:
    return {
        "mean_normalized_joint_nll": float(np.mean(scores["nll"])),
        "mean_normalized_energy_score": float(np.mean(scores["energy"])),
        "mean_normalized_marginal_crps_by_component": np.mean(scores["marginal_crps"], axis=0).tolist(),
        "chi_square_6_ellipsoid_coverage": {
            "0.5": float(np.mean(scores["coverage"][:, 0])),
            "0.8": float(np.mean(scores["coverage"][:, 1])),
            "0.9": float(np.mean(scores["coverage"][:, 2])),
        },
        "mean_negative_raw_std_support_probability_by_component": np.mean(
            scores["negative_raw_std_probability"], axis=0
        ).tolist(),
    }


def _cycle_metric_rows(
    cycle_ids: np.ndarray,
    end_exclusive: np.ndarray,
    test_cycle_start: int,
    test_cycle_stop: int,
    edges: np.ndarray,
    scores_by_group: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for subset_name in ("all_origins", "within_cycle_targets"):
        cycle_rows: list[dict[str, Any]] = []
        for cycle in range(test_cycle_start, test_cycle_stop):
            cycle_mask = cycle_ids == cycle
            mask = cycle_mask.copy()
            if subset_name == "within_cycle_targets":
                mask &= end_exclusive <= edges[cycle + 1]
            count = int(np.count_nonzero(mask))
            boundary_count = int(np.count_nonzero(cycle_mask & (end_exclusive > edges[cycle + 1]))) if subset_name == "all_origins" else 0
            row: dict[str, Any] = {
                "cycle": cycle,
                "origin_count": count,
                "n_forecasts": count,
                "n_boundary_targets": boundary_count,
            }
            if count == 0:
                row["status"] = "unsupported_no_origins"
                row["baseline"] = None
                row["history"] = None
                row["history_minus_baseline"] = None
            else:
                row["status"] = "ok"
                for group in ("baseline", "history"):
                    selected = {name: values[mask] for name, values in scores_by_group[group].items()}
                    row[group] = _metric_mean(selected)
                row["history_minus_baseline"] = {
                    "normalized_joint_nll": row["history"]["mean_normalized_joint_nll"]
                    - row["baseline"]["mean_normalized_joint_nll"],
                    "normalized_energy_score": row["history"]["mean_normalized_energy_score"]
                    - row["baseline"]["mean_normalized_energy_score"],
                    "normalized_marginal_crps_by_component": (
                        np.asarray(row["history"]["mean_normalized_marginal_crps_by_component"])
                        - np.asarray(row["baseline"]["mean_normalized_marginal_crps_by_component"])
                    ).tolist(),
                    "chi_square_6_ellipsoid_coverage": {
                        level: row["history"]["chi_square_6_ellipsoid_coverage"][level]
                        - row["baseline"]["chi_square_6_ellipsoid_coverage"][level]
                        for level in ("0.5", "0.8", "0.9")
                    },
                    "negative_raw_std_support_probability_by_component": (
                        np.asarray(row["history"]["mean_negative_raw_std_support_probability_by_component"])
                        - np.asarray(row["baseline"]["mean_negative_raw_std_support_probability_by_component"])
                    ).tolist(),
                }
            cycle_rows.append(row)
        valid = [row for row in cycle_rows if row["status"] == "ok"]
        nll_deltas = [row["history_minus_baseline"]["normalized_joint_nll"] for row in valid]
        es_deltas = [row["history_minus_baseline"]["normalized_energy_score"] for row in valid]
        planned = test_cycle_stop - test_cycle_start
        if len(valid) == planned:
            summary_status = "complete"
        elif valid:
            summary_status = "partial_descriptive_valid_subset"
        else:
            summary_status = "unsupported_no_origins"
        summary: dict[str, Any] = {
            "status": summary_status,
            "planned_cycle_count": planned,
            "matched_cycle_denominator": len(valid),
            "nll_improvement_count": sum(delta < 0.0 for delta in nll_deltas),
            "es_improvement_count": sum(delta < 0.0 for delta in es_deltas),
            "nll_improvement_denominator": len(valid),
            "es_improvement_denominator": len(valid),
            "equal_cycle_mean_history_minus_baseline_nll": float(np.mean(nll_deltas)) if valid else None,
            "median_cycle_history_minus_baseline_nll": float(np.median(nll_deltas)) if valid else None,
            "equal_cycle_mean_history_minus_baseline_es": float(np.mean(es_deltas)) if valid else None,
            "median_cycle_history_minus_baseline_es": float(np.median(es_deltas)) if valid else None,
        }
        output[subset_name] = {"cycles": cycle_rows, "summary": summary}
    return output


def _phase_rows(
    cycle_ids: np.ndarray,
    quadrants: np.ndarray,
    end_exclusive: np.ndarray,
    test_cycle_start: int,
    test_cycle_stop: int,
    edges: np.ndarray,
    scores_by_group: Mapping[str, Mapping[str, np.ndarray]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for subset_name in ("all_origins", "within_cycle_targets"):
        by_group: dict[str, Any] = {}
        for group in ("baseline", "history"):
            cells: list[dict[str, Any]] = []
            for cycle in range(test_cycle_start, test_cycle_stop):
                for quadrant in range(4):
                    mask = (cycle_ids == cycle) & (quadrants == quadrant)
                    if subset_name == "within_cycle_targets":
                        mask &= end_exclusive <= edges[cycle + 1]
                    count = int(np.count_nonzero(mask))
                    cell: dict[str, Any] = {"cycle": cycle, "quadrant": quadrant + 1, "origin_count": count}
                    if count:
                        cell["status"] = "ok"
                        cell["metrics"] = _metric_mean(
                            {name: values[mask] for name, values in scores_by_group[group].items()}
                        )
                    else:
                        cell["status"] = "unsupported_no_origins"
                        cell["metrics"] = None
                    cells.append(cell)
            quadrant_summary = []
            for quadrant in range(4):
                available = [cell for cell in cells if cell["quadrant"] == quadrant + 1 and cell["status"] == "ok"]
                if not available:
                    quadrant_summary.append({
                        "quadrant": quadrant + 1,
                        "status": "unsupported_no_origins",
                        "available_cycle_count": 0,
                        "equal_cycle_metrics": None,
                    })
                    continue
                metric_names = (
                    "mean_normalized_joint_nll",
                    "mean_normalized_energy_score",
                )
                equal_cycle = {
                    name: float(np.mean([cell["metrics"][name] for cell in available]))
                    for name in metric_names
                }
                equal_cycle["mean_normalized_marginal_crps_by_component"] = np.mean(
                    [cell["metrics"]["mean_normalized_marginal_crps_by_component"] for cell in available], axis=0
                ).tolist()
                quadrant_summary.append({
                    "quadrant": quadrant + 1,
                    "status": "ok",
                    "available_cycle_count": len(available),
                    "available_cycles": [cell["cycle"] for cell in available],
                    "equal_cycle_metrics": equal_cycle,
                })
            by_group[group] = {"cycle_quadrant_cells": cells, "equal_cycle_quadrant_summary": quadrant_summary}
        result[subset_name] = by_group
    return result


def _run_one_horizon(
    y: np.ndarray,
    u_nom: np.ndarray,
    pca_inner: PCAFit,
    inner_pc_scores: np.ndarray,
    record: Mapping[str, Any],
    edges: np.ndarray,
    fold: Mapping[str, Any],
    horizon_name: str,
    horizon_index: int,
    horizon: int,
    labels: Sequence[str],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    first = float(record["analysis_phase_first_frame_manifest_rounded"])
    half = float(record["analysis_phase_half_period_frames_manifest_rounded"])
    lag_frames = [int(floor(float(record["rate_hz_exact"]) * seconds + 0.5)) for seconds in HISTORY_LAGS_SECONDS]
    lag_max = max(lag_frames)
    inner_spec = fold["inner"]
    inner_ranges = [
        tuple(inner_spec["coefficient_fit_cycles"]),
        tuple(inner_spec["calibration_cycles"]),
        tuple(inner_spec["validation_cycles"]),
    ]
    inner_origins_parts = [legal_origins(edges, start, stop, horizon, lag_max) for start, stop in inner_ranges]
    inner_counts = [int(part.size) for part in inner_origins_parts]
    if any(count <= 1 for count in inner_counts):
        raise NotEstimableError(f"inner fit/calibration/validation support too small: {inner_counts}")
    inner_origins = np.concatenate(inner_origins_parts)
    inner_features = build_feature_groups(y, inner_pc_scores, u_nom, inner_origins, lag_frames, first, half)
    inner_targets_raw = window_summary_targets(inner_pc_scores, inner_origins, horizon)
    n_inner_fit, n_inner_cal = inner_counts[0], inner_counts[1]
    inner_fit_rows = np.arange(n_inner_fit, dtype=np.int64)
    inner_target_transform = fit_target_transform(inner_targets_raw, inner_fit_rows)
    inner_targets_norm = _normalized_targets(inner_targets_raw, inner_target_transform)
    candidate_audits, candidate_arrays_by_group = _lambda_candidates(
        inner_features, inner_targets_norm, n_inner_fit, n_inner_cal
    )

    final_spec = fold["final"]
    final_fit_stop = int(final_spec["coefficient_fit_cycles"][1])
    pca_final = fit_pca(y[int(edges[0]):int(edges[final_fit_stop])], labels)
    final_pc_scores = project_pca(y, pca_final)
    final_ranges = [
        tuple(final_spec["coefficient_fit_cycles"]),
        tuple(final_spec["calibration_cycles"]),
        tuple(final_spec["test_cycles"]),
    ]
    final_origins_parts = [legal_origins(edges, start, stop, horizon, lag_max) for start, stop in final_ranges]
    final_counts = [int(part.size) for part in final_origins_parts]
    if any(count <= 1 for count in final_counts):
        raise NotEstimableError(f"final fit/calibration/test support too small: {final_counts}")
    final_origins = np.concatenate(final_origins_parts)
    final_features = build_feature_groups(y, final_pc_scores, u_nom, final_origins, lag_frames, first, half)
    final_targets_raw = window_summary_targets(final_pc_scores, final_origins, horizon)
    n_final_fit, n_final_cal = final_counts[0], final_counts[1]
    final_fit_rows = np.arange(n_final_fit, dtype=np.int64)
    target_transform = fit_target_transform(final_targets_raw, final_fit_rows)
    final_targets_norm = _normalized_targets(final_targets_raw, target_transform)
    test_start = n_final_fit + n_final_cal
    test_origins = final_origins[test_start:]
    test_targets_raw = final_targets_raw[test_start:]
    test_targets_norm = final_targets_norm[test_start:]
    if test_origins.size == 0:
        raise NotEstimableError("final test stage has no legal forecast origins")

    seed = 20261112 + int(record["sample_id"]) * 10000 + int(fold["index_one_based"]) * 100 + int(horizon_index)
    common_normals = np.random.Generator(np.random.PCG64(seed)).standard_normal((ENERGY_DRAWS, N_TARGETS))
    require_finite("common energy-score normal draws", common_normals)
    model_summary: dict[str, Any] = {}
    score_arrays: dict[str, dict[str, np.ndarray]] = {}
    artifacts: dict[str, np.ndarray] = {
        "inner_origins": inner_origins,
        "inner_targets_raw": inner_targets_raw,
        "inner_targets_normalized": inner_targets_norm,
        "inner_fit_rows": inner_fit_rows,
        "inner_calibration_rows": np.arange(n_inner_fit, n_inner_fit + n_inner_cal, dtype=np.int64),
        "inner_validation_rows": np.arange(n_inner_fit + n_inner_cal, inner_origins.size, dtype=np.int64),
        "final_origins": final_origins,
        "final_targets_raw": final_targets_raw,
        "final_targets_normalized": final_targets_norm,
        "final_fit_rows": final_fit_rows,
        "final_calibration_rows": np.arange(n_final_fit, n_final_fit + n_final_cal, dtype=np.int64),
        "test_rows": np.arange(test_start, final_origins.size, dtype=np.int64),
        "test_origins": test_origins,
        "test_target_end_exclusive": test_origins + horizon + 1,
        "test_targets_raw": test_targets_raw,
        "test_targets_normalized": test_targets_norm,
        "common_standard_normals": common_normals,
        "inner_pca_mean": pca_inner.mean,
        "inner_pca_scale": pca_inner.scale,
        "inner_pca_components": pca_inner.components,
        "inner_pca_eigenvalues": pca_inner.eigenvalues,
        "final_pca_mean": pca_final.mean,
        "final_pca_scale": pca_final.scale,
        "final_pca_components": pca_final.components,
        "final_pca_eigenvalues": pca_final.eigenvalues,
        "inner_target_mean": inner_target_transform.mean,
        "inner_target_scale": inner_target_transform.scale,
        "final_target_mean": target_transform.mean,
        "final_target_scale": target_transform.scale,
        "inner_baseline_features_raw": inner_features["baseline"],
        "inner_history_features_raw": inner_features["history"],
        "final_baseline_features_raw": final_features["baseline"],
        "final_history_features_raw": final_features["history"],
    }
    for group in ("baseline", "history"):
        selected_lambda = float(candidate_audits[group]["selected_lambda"])
        final_features_group = final_features[group]
        try:
            fit, covariance_fit, x_mean, x_scale, calibration_residuals = _fit_final_group(
                final_features_group,
                final_targets_norm,
                n_final_fit,
                n_final_cal,
                selected_lambda,
            )
        except Exception as error:
            raise FinalRefitError(
                f"selected final refit failed for {group} at lambda={selected_lambda}",
                candidate_audits,
            ) from error
        standardized_final = _standardize(final_features_group, x_mean, x_scale)
        calibration_stop = n_final_fit + n_final_cal
        calibration_mean = predict_ridge(fit, standardized_final[n_final_fit:calibration_stop])
        test_mean = predict_ridge(fit, standardized_final[test_start:])
        scores = score_predictions(
            test_targets_norm,
            test_mean,
            covariance_fit.covariance,
            covariance_fit.cholesky,
            common_normals,
            target_transform,
        )
        score_arrays[group] = scores
        raw_test_mean = test_mean * target_transform.scale[None, :] + target_transform.mean[None, :]
        model_summary[group] = {
            "selected_lambda": selected_lambda,
            "candidate_selection": candidate_audits[group],
            "coefficient_fit_origin_count": n_final_fit,
            "calibration_origin_count": n_final_cal,
            "test_origin_count": int(test_origins.size),
            "feature_count": int(final_features_group.shape[1]),
            "calibration": {
                "residual_mean_normalized": covariance_fit.residual_mean.tolist(),
                "sample_covariance_normalized": covariance_fit.sample_covariance.tolist(),
                "regularized_covariance_normalized": covariance_fit.covariance.tolist(),
                "symmetry_tolerance": covariance_fit.symmetry_tolerance,
                "cholesky_diagonal": np.diag(covariance_fit.cholesky).tolist(),
                "calibration_prediction_mean_normalized": np.mean(calibration_mean, axis=0).tolist(),
                "calibration_residual_mean_before_centering_normalized": np.mean(calibration_residuals, axis=0).tolist(),
            },
            "test_metrics": _metric_mean(scores),
        }
        group_prefix = f"final_{group}_"
        artifacts[group_prefix + "feature_mean"] = x_mean
        artifacts[group_prefix + "feature_scale"] = x_scale
        artifacts[group_prefix + "intercept"] = fit.intercept
        artifacts[group_prefix + "coefficients"] = fit.coefficients
        artifacts[group_prefix + "covariance_sample"] = covariance_fit.sample_covariance
        artifacts[group_prefix + "covariance"] = covariance_fit.covariance
        artifacts[group_prefix + "covariance_cholesky"] = covariance_fit.cholesky
        artifacts[group_prefix + "calibration_targets_normalized"] = final_targets_norm[n_final_fit:calibration_stop]
        artifacts[group_prefix + "calibration_predictions_normalized"] = calibration_mean
        artifacts[group_prefix + "calibration_residuals_normalized"] = calibration_residuals
        artifacts[group_prefix + "test_features_raw"] = final_features_group[test_start:]
        artifacts[group_prefix + "test_predictions_normalized"] = test_mean
        artifacts[group_prefix + "test_predictions_raw"] = raw_test_mean
        for candidate_index, candidate in enumerate(candidate_audits[group]["candidates"], start=1):
            prefix = f"inner_{group}_candidate_{candidate_index:02d}_"
            arrays_for_candidate = candidate_arrays_by_group[group]
            artifacts[prefix + "feature_mean"] = arrays_for_candidate["feature_mean"]
            artifacts[prefix + "feature_scale"] = arrays_for_candidate["feature_scale"]
            if candidate["status"] == "ok":
                candidate_prefix = f"candidate_{candidate_index:02d}"
                for key in (
                    "intercept",
                    "coefficients",
                    "calibration_residuals",
                    "calibration_sample_covariance",
                    "calibration_covariance",
                    "calibration_cholesky",
                    "validation_mean",
                ):
                    artifacts[prefix + key] = arrays_for_candidate[candidate_prefix + "_" + key]
        artifacts[f"inner_{group}_calibration_features_raw"] = candidate_arrays_by_group[group]["calibration_features_raw"]
        artifacts[f"inner_{group}_validation_features_raw"] = candidate_arrays_by_group[group]["validation_features_raw"]
        artifacts[f"inner_{group}_calibration_targets_normalized"] = candidate_arrays_by_group[group]["calibration_targets_normalized"]
        artifacts[f"inner_{group}_validation_targets_normalized"] = candidate_arrays_by_group[group]["validation_targets_normalized"]

    cycle_ids = origin_cycle_ids(test_origins, edges)
    end_exclusive = test_origins + horizon + 1
    quadrants = phase_quadrants(test_origins, first, half)
    paired = _cycle_metric_rows(
        cycle_ids,
        end_exclusive,
        int(final_spec["test_cycles"][0]),
        int(final_spec["test_cycles"][1]),
        edges,
        score_arrays,
    )
    phase = _phase_rows(
        cycle_ids,
        quadrants,
        end_exclusive,
        int(final_spec["test_cycles"][0]),
        int(final_spec["test_cycles"][1]),
        edges,
        score_arrays,
    )
    artifacts["test_cycle_ids"] = cycle_ids
    artifacts["test_phase_quadrants_one_based"] = quadrants + 1
    for group in ("baseline", "history"):
        for score_name, score_values in score_arrays[group].items():
            artifacts[f"test_{group}_{score_name}"] = score_values
    summary = {
        "status": "ok",
        "horizon": horizon_name,
        "horizon_frames": int(horizon),
        "realized_horizon_seconds": float(horizon / float(record["rate_hz_exact"])),
        "energy_score_seed": int(seed),
        "energy_score_draw_count": ENERGY_DRAWS,
        "inner_support": {
            "cycle_ranges": [list(item) for item in inner_ranges],
            "origin_counts_fit_calibration_validation": inner_counts,
            "fit_block_frame_range": [int(edges[0]), int(edges[inner_spec["coefficient_fit_cycles"][1]])],
        },
        "final_support": {
            "cycle_ranges": [list(item) for item in final_ranges],
            "origin_counts_fit_calibration_test": final_counts,
            "fit_block_frame_range": [int(edges[0]), int(edges[final_spec["coefficient_fit_cycles"][1]])],
            "test_cycle_count": int(final_spec["test_cycles"][1] - final_spec["test_cycles"][0]),
            "test_origin_count": int(test_origins.size),
        },
        "models": model_summary,
        "paired_cycle_reporting": paired,
        "neutral_phase_reporting": phase,
        "pca": {
            "inner_nonconstant_channel_count": pca_inner.nonconstant_channels,
            "final_nonconstant_channel_count": pca_final.nonconstant_channels,
            "literal_channel_labels": list(labels),
            "component_array_keys": ["inner_pca_components", "final_pca_components"],
        },
    }
    return summary, artifacts



def _aggregate_record_horizon(
    fold_summaries: Mapping[str, Mapping[str, Any]],
    folds: Sequence[Mapping[str, Any]],
    horizon_name: str,
    subset_name: str,
) -> dict[str, Any]:
    cycle_rows: list[dict[str, Any]] = []
    all_folds_ok = True
    planned_count = 0
    for fold in folds:
        fold_id = str(fold["id"])
        horizon = fold_summaries[fold_id]["horizons"][horizon_name]
        test_start, test_stop = map(int, fold["final"]["test_cycles"])
        planned_count += test_stop - test_start
        if horizon["status"] == "ok":
            rows = horizon["paired_cycle_reporting"][subset_name]["cycles"]
            for source_row in rows:
                cycle_rows.append({**source_row, "fold_id": fold_id})
            if any(row["status"] != "ok" for row in rows):
                all_folds_ok = False
        else:
            all_folds_ok = False
            failure = horizon.get("failure")
            for cycle in range(test_start, test_stop):
                cycle_rows.append({
                    "cycle": cycle,
                    "fold_id": fold_id,
                    "status": "numeric_failure",
                    "origin_count": None,
                    "n_forecasts": None,
                    "n_boundary_targets": None,
                    "baseline": None,
                    "history": None,
                    "history_minus_baseline": None,
                    "failure": failure,
                })
    valid = [row for row in cycle_rows if row["status"] == "ok"]
    nll_deltas = [float(row["history_minus_baseline"]["normalized_joint_nll"]) for row in valid]
    es_deltas = [float(row["history_minus_baseline"]["normalized_energy_score"]) for row in valid]
    full = all_folds_ok and len(valid) == planned_count
    status = "complete" if full else ("partial_not_estimable" if valid else "not_estimable")
    descriptive = {
        "status": "descriptive_valid_subset" if valid and not full else ("complete" if full else "not_estimable"),
        "matched_cycle_denominator": len(valid),
        "equal_cycle_mean_history_minus_baseline_nll": float(np.mean(nll_deltas)) if valid else None,
        "median_cycle_history_minus_baseline_nll": float(np.median(nll_deltas)) if valid else None,
        "equal_cycle_mean_history_minus_baseline_es": float(np.mean(es_deltas)) if valid else None,
        "median_cycle_history_minus_baseline_es": float(np.median(es_deltas)) if valid else None,
        "nll_improvement_count": int(sum(delta < 0.0 for delta in nll_deltas)),
        "nll_improvement_denominator": len(valid),
        "es_improvement_count": int(sum(delta < 0.0 for delta in es_deltas)),
        "es_improvement_denominator": len(valid),
    }
    primary = {
        key: value if full else None
        for key, value in descriptive.items()
        if key in (
            "matched_cycle_denominator",
            "equal_cycle_mean_history_minus_baseline_nll",
            "median_cycle_history_minus_baseline_nll",
            "equal_cycle_mean_history_minus_baseline_es",
            "median_cycle_history_minus_baseline_es",
            "nll_improvement_count",
            "nll_improvement_denominator",
            "es_improvement_count",
            "es_improvement_denominator",
        )
    }
    return {
        "status": status,
        "primary_summary": primary,
        "valid_subset_summary": descriptive,
        "planned_cycle_count": planned_count,
        "actual_matched_cycle_denominator": len(valid),
        "cycle_statuses": cycle_rows,
    }


def _aggregate_record_phase(
    fold_summaries: Mapping[str, Mapping[str, Any]],
    folds: Sequence[Mapping[str, Any]],
    horizon_name: str,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for subset_name in ("all_origins", "within_cycle_targets"):
        result[subset_name] = {}
        for group in ("baseline", "history"):
            cells: list[dict[str, Any]] = []
            for fold in folds:
                fold_id = str(fold["id"])
                horizon = fold_summaries[fold_id]["horizons"][horizon_name]
                test_start, test_stop = map(int, fold["final"]["test_cycles"])
                if horizon["status"] == "ok":
                    source_cells = horizon["neutral_phase_reporting"][subset_name][group]["cycle_quadrant_cells"]
                    cells.extend({**cell, "fold_id": fold_id} for cell in source_cells)
                else:
                    for cycle in range(test_start, test_stop):
                        for quadrant in range(1, 5):
                            cells.append({
                                "cycle": cycle,
                                "fold_id": fold_id,
                                "quadrant": quadrant,
                                "origin_count": None,
                                "status": "numeric_failure",
                                "metrics": None,
                            })
            quadrant_summary = []
            for quadrant in range(1, 5):
                available = [cell for cell in cells if cell["quadrant"] == quadrant and cell["status"] == "ok"]
                missing = [cell for cell in cells if cell["quadrant"] == quadrant and cell["status"] != "ok"]
                if not available:
                    quadrant_summary.append({
                        "quadrant": quadrant,
                        "status": "unsupported_no_origins" if not missing else "not_estimable_or_unsupported",
                        "available_cycle_cell_count": 0,
                        "missing_cycle_cells": missing,
                        "equal_cycle_cell_metrics": None,
                    })
                    continue
                mean_crps = np.mean([
                    cell["metrics"]["mean_normalized_marginal_crps_by_component"] for cell in available
                ], axis=0).tolist()
                quadrant_summary.append({
                    "quadrant": quadrant,
                    "status": "complete" if not missing else "partial_descriptive_valid_subset",
                    "available_cycle_cell_count": len(available),
                    "available_cycles": [cell["cycle"] for cell in available],
                    "missing_cycle_cells": missing,
                    "equal_cycle_cell_metrics": {
                        "mean_normalized_joint_nll": float(np.mean([
                            cell["metrics"]["mean_normalized_joint_nll"] for cell in available
                        ])),
                        "mean_normalized_energy_score": float(np.mean([
                            cell["metrics"]["mean_normalized_energy_score"] for cell in available
                        ])),
                        "mean_normalized_marginal_crps_by_component": mean_crps,
                    },
                })
            result[subset_name][group] = {
                "cycle_quadrant_cells": cells,
                "equal_cycle_quadrant_summary": quadrant_summary,
            }
    return result
def analyze_record(
    y_time_major: np.ndarray,
    u_nom: np.ndarray,
    record: Mapping[str, Any],
    labels: Sequence[str],
    folds: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[tuple[int, str], dict[str, np.ndarray]]]:
    """Analyze one synthetic or authorized record; callers enforce the external Gate1."""
    y = np.asarray(y_time_major, dtype=np.float64)
    schedule_input = np.asarray(u_nom, dtype=np.float64).reshape(-1)
    if y.ndim != 2 or y.shape[0] != schedule_input.size or y.shape[1] != len(labels):
        raise ValueError("time-major neural data, stored nominal input, and labels do not align")
    edges = cycle_edges(
        y.shape[0],
        float(record["analysis_phase_first_frame_manifest_rounded"]),
        float(record["analysis_phase_half_period_frames_manifest_rounded"]),
    )
    frozen_edges = np.asarray(record["cycle_edges_frame"], dtype=np.int64)
    if not np.array_equal(edges, frozen_edges):
        raise ValueError("computed complete-cycle edges differ from frozen record metadata")
    horizons = horizon_frames(float(record["rate_hz_exact"]))
    history_lags = [int(floor(float(record["rate_hz_exact"]) * tau + 0.5)) for tau in HISTORY_LAGS_SECONDS]
    if history_lags != [6, 29, 57, 114, 171]:
        raise ValueError(f"history lag frame contract changed: {history_lags}")
    summaries: dict[str, Any] = {}
    artifacts: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for fold in folds:
        fold_index = int(fold["index_one_based"])
        fold_summary: dict[str, Any] = {"fold_index_one_based": fold_index, "fold_id": fold["id"], "horizons": {}}
        try:
            require_finite("stored nominal input", schedule_input)
            inner_fit_stop = int(fold["inner"]["coefficient_fit_cycles"][1])
            pca_inner = fit_pca(y[int(edges[0]):int(edges[inner_fit_stop])], labels)
            inner_pc = project_pca(y, pca_inner)
        except Exception as error:
            import traceback
            tb = traceback.format_exc()
            for horizon_name in horizons:
                fold_summary["horizons"][horizon_name] = {
                    "status": "failed",
                    "failure": {"error_type": type(error).__name__, "error": str(error), "traceback": tb},
                    "paired_comparison_status": "not_estimable",
                }
            summaries[fold["id"]] = fold_summary
            continue
        for horizon_index, horizon_name in enumerate(("H10", "H30"), start=1):
            try:
                horizon_summary, horizon_artifacts = _run_one_horizon(
                    y,
                    schedule_input,
                    pca_inner,
                    inner_pc,
                    record,
                    edges,
                    fold,
                    horizon_name,
                    horizon_index,
                    horizons[horizon_name],
                    labels,
                )
                fold_summary["horizons"][horizon_name] = horizon_summary
                artifacts[(fold_index, horizon_name)] = horizon_artifacts
            except Exception as error:
                import traceback
                failure = {
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
                if isinstance(error, (AllCandidatesInvalidError, FinalRefitError)):
                    failure["candidate_selection"] = error.candidate_audits
                fold_summary["horizons"][horizon_name] = {
                    "status": "failed",
                    "failure": failure,
                    "paired_comparison_status": "not_estimable",
                }
        summaries[fold["id"]] = fold_summary
    contrast_summaries: dict[str, Any] = {}
    phase_summaries: dict[str, Any] = {}
    for horizon_name in ("H10", "H30"):
        contrast_summaries[horizon_name] = {
            subset_name: _aggregate_record_horizon(summaries, folds, horizon_name, subset_name)
            for subset_name in ("all_origins", "within_cycle_targets")
        }
        phase_summaries[horizon_name] = _aggregate_record_phase(summaries, folds, horizon_name)
    record_summary = {
        "status": "complete" if all(
            item["horizons"][horizon]["status"] == "ok"
            for item in summaries.values()
            for horizon in ("H10", "H30")
        ) else "partial_or_failed",
        "record": {"sample_id": str(record["sample_id"]), "animal": str(record["animal"])},
        "horizons": horizons,
        "folds": summaries,
        "contrast_summaries": contrast_summaries,
        "neutral_phase_diagnostics": phase_summaries,
    }
    return record_summary, artifacts

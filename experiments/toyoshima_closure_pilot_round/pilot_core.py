"""Bounded observation-space analysis for the Toyoshima closure pilot.

The full fixed-length delay buffer is the filtering/simulation state.  The
regressions use only the protocol's sparse, predetermined taps as a
parameterization; no latent-state or zero-mean residual head is used.
"""
from __future__ import annotations

import os

# Set before NumPy/SciPy import: one process, one native math thread.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

from dataclasses import dataclass
from math import ceil, floor, log, pi, sqrt
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp, ndtr
from scipy.spatial.distance import cdist, pdist
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
from scipy.stats import chi2

BASE_SEED = 20261112
ALPHAS = (0.01, 0.1, 1.0)
PHASE_BINS = 12
PHASE_HARMONICS = 4
ENERGY_MC = 32
ROLLOUT_PATHS = 16
PARTICLE_COUNT = 64
PARTICLE_ESS_THRESHOLD = 32.0
RECOVERY_SECONDS = (0, 1, 5, 10, 30, 60)
PIT_BINS = 10
COV_SHRINKAGE = 0.10
COV_JITTER_RELATIVE = 1e-6


class NotEstimable(RuntimeError):
    """A frozen law lacks the predeclared training support required to fit."""


@dataclass(frozen=True)
class Schedule:
    fps: float
    first_frame: float
    half_period_frames: float
    stimulus: np.ndarray
    full_cycle_frames: float

    @property
    def buffer_length(self) -> int:
        return int(ceil(self.fps * 60.0)) + 1

    def phase_features(self, frames: np.ndarray | Sequence[int] | int) -> np.ndarray:
        frame_array = np.asarray(frames, dtype=np.float64).reshape(-1)
        phase = 2.0 * np.pi * (frame_array - self.first_frame) / self.full_cycle_frames
        columns: list[np.ndarray] = [self.stimulus[frame_array.astype(np.int64)].astype(np.float64)]
        for harmonic in range(1, PHASE_HARMONICS + 1):
            columns.append(np.sin(harmonic * phase))
            columns.append(np.cos(harmonic * phase))
        return np.column_stack(columns)

    def phase_bins(self, frames: np.ndarray | Sequence[int] | int) -> np.ndarray:
        frame_array = np.asarray(frames, dtype=np.float64)
        phase = np.mod((frame_array - self.first_frame) / self.full_cycle_frames, 1.0)
        return np.minimum((phase * PHASE_BINS).astype(np.int64), PHASE_BINS - 1)


def cycle_edges(frames: int, first_frame: float, half_period_frames: float) -> np.ndarray:
    """Return frozen complete-cycle boundaries using b(k)=floor(first+2*k*P)."""
    full = 2.0 * float(half_period_frames)
    count = int(floor((float(frames) - float(first_frame)) / full))
    return np.asarray([floor(first_frame + k * full) for k in range(count + 1)], dtype=np.int64)


def lag_frames(buffer_length: int) -> np.ndarray:
    """Scale the frozen record-6 tap fractions to the native buffer grid."""
    record6 = np.asarray([0, 1, 2, 3, 5, 8, 12, 18, 27, 41, 61, 91, 136, 202, 277, 343], dtype=np.int64)
    if buffer_length == 344:
        return record6
    return np.unique(np.rint(record6 * (buffer_length - 1) / 343.0).astype(np.int64))


def eligible_origins(
    target_start: int,
    target_stop: int,
    target_width: int,
    minimum_origin: int,
    cutoff: int,
) -> np.ndarray:
    """Origins whose every target lies in [start,stop) and strictly below cutoff."""
    if target_width < 1:
        raise ValueError("target_width must be positive")
    start = max(int(minimum_origin), int(target_start) - 1)
    stop = min(int(target_stop) - int(target_width), int(cutoff) - int(target_width))
    if stop <= start:
        return np.empty(0, dtype=np.int64)
    origins = np.arange(start, stop, dtype=np.int64)
    if np.any(origins + target_width >= cutoff):
        raise AssertionError("target-origin eligibility crossed the strict cutoff")
    if np.any(origins + 1 < target_start) or np.any(origins + target_width >= target_stop):
        raise AssertionError("target-origin eligibility escaped its contiguous interval")
    return origins


def origins_for_cycles(
    edges: np.ndarray,
    cycle_start: int,
    cycle_stop: int,
    target_width: int,
    buffer_length: int,
) -> np.ndarray:
    return eligible_origins(
        int(edges[cycle_start]),
        int(edges[cycle_stop]),
        target_width,
        buffer_length - 1,
        int(edges[cycle_stop]),
    )


def _raw_features_from_data(
    y: np.ndarray,
    origins: np.ndarray,
    target_frames: np.ndarray,
    kind: str,
    schedule: Schedule,
    lags: np.ndarray,
    buffer_length: int,
) -> np.ndarray:
    origins = np.asarray(origins, dtype=np.int64)
    target_frames = np.asarray(target_frames, dtype=np.int64)
    if origins.ndim != 1 or target_frames.shape[0] != origins.size:
        raise ValueError("origins/target_frames must be aligned one-dimensional batches")
    if np.any(origins < buffer_length - 1):
        raise ValueError("origin has no complete full history buffer")
    if np.any(target_frames < 0) or np.any(target_frames >= schedule.stimulus.size):
        raise ValueError("target frame is outside the stored schedule")
    if kind == "phase_only":
        state = np.empty((origins.size, 0), dtype=np.float64)
    elif kind == "current_phase":
        state = y[origins].astype(np.float64, copy=False)
    elif kind == "history_arx":
        indices = origins[:, None] - lags[None, :]
        state = y[indices, :].reshape(origins.size, -1).astype(np.float64, copy=False)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return np.column_stack((state, schedule.phase_features(target_frames)))


def _raw_features_from_buffers(
    buffers: np.ndarray,
    target_frames: np.ndarray,
    kind: str,
    schedule: Schedule,
    lags: np.ndarray,
) -> np.ndarray:
    buffers = np.asarray(buffers)
    target_frames = np.asarray(target_frames, dtype=np.int64).reshape(-1)
    if buffers.ndim != 3 or buffers.shape[0] != target_frames.size:
        raise ValueError("buffers must have shape (batch, full_buffer_length, channels)")
    if kind == "phase_only":
        state = np.empty((buffers.shape[0], 0), dtype=np.float64)
    elif kind == "current_phase":
        state = buffers[:, -1, :].astype(np.float64, copy=False)
    elif kind == "history_arx":
        state = buffers[:, buffers.shape[1] - 1 - lags, :].reshape(buffers.shape[0], -1).astype(np.float64, copy=False)
    else:
        raise ValueError(f"unknown model kind: {kind}")
    return np.column_stack((state, schedule.phase_features(target_frames)))


def _targets(y: np.ndarray, origins: np.ndarray, width: int) -> np.ndarray:
    if width == 1:
        return np.asarray(y[origins + 1], dtype=np.float64)
    if width == 2:
        return np.concatenate((y[origins + 1], y[origins + 2]), axis=1).astype(np.float64)
    raise ValueError("only one- and two-frame laws are frozen")


def _target_frames(origins: np.ndarray, width: int) -> np.ndarray:
    if width == 1:
        return origins + 1
    if width == 2:
        return np.column_stack((origins + 1, origins + 2))
    raise ValueError("only one- and two-frame laws are frozen")


def _feature_matrix(
    y: np.ndarray,
    origins: np.ndarray,
    kind: str,
    width: int,
    schedule: Schedule,
    lags: np.ndarray,
) -> np.ndarray:
    targets = _target_frames(origins, width)
    if width == 1:
        return _raw_features_from_data(y, origins, targets, kind, schedule, lags, schedule.buffer_length)
    first = _raw_features_from_data(y, origins, targets[:, 0], kind, schedule, lags, schedule.buffer_length)
    second_phase = schedule.phase_features(targets[:, 1])
    return np.column_stack((first, second_phase))


@dataclass
class GaussianRidge:
    kind: str
    width: int
    alpha: float
    x_mean: np.ndarray
    x_scale: np.ndarray
    beta: np.ndarray
    covariance: np.ndarray
    cholesky: np.ndarray
    buffer_length: int
    lags: np.ndarray
    fit_rows: int
    calibration_rows: int
    covariance_shrinkage: float = COV_SHRINKAGE
    covariance_jitter_relative: float = COV_JITTER_RELATIVE

    @property
    def output_dim(self) -> int:
        return self.beta.shape[1]

    def predict_features(self, raw_features: np.ndarray) -> np.ndarray:
        z = (np.asarray(raw_features, dtype=np.float64) - self.x_mean) / self.x_scale
        return self.beta[0] + z @ self.beta[1:]

    def predict_data(self, y: np.ndarray, origins: np.ndarray, schedule: Schedule) -> np.ndarray:
        features = _feature_matrix(y, origins, self.kind, self.width, schedule, self.lags)
        return self.predict_features(features)

    def predict_buffers(self, buffers: np.ndarray, target_frames: np.ndarray, schedule: Schedule) -> np.ndarray:
        target_frames = np.asarray(target_frames, dtype=np.int64).reshape(-1)
        features = _raw_features_from_buffers(buffers, target_frames, self.kind, schedule, self.lags)
        if self.width == 2:
            raise ValueError("a direct-two model is not a one-step rollout kernel")
        return self.predict_features(features)


def _fit_ridge_parameters(x: np.ndarray, target: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if x.ndim != 2 or target.ndim != 2 or x.shape[0] != target.shape[0]:
        raise ValueError("ridge inputs must be aligned matrices")
    if x.shape[0] <= 1:
        raise NotEstimable("too few coefficient-fit rows")
    x_mean = np.mean(x, axis=0)
    x_scale = np.std(x, axis=0, ddof=0)
    x_scale = np.where(x_scale > 1e-12, x_scale, 1.0)
    z = (x - x_mean) / x_scale
    design = np.column_stack((np.ones(z.shape[0], dtype=np.float64), z))
    gram = (design.T @ design) / z.shape[0]
    rhs = (design.T @ target) / z.shape[0]
    penalty = np.full(gram.shape[0], float(alpha), dtype=np.float64)
    penalty[0] = 0.0
    beta = np.linalg.solve(gram + np.diag(penalty), rhs)
    return x_mean, x_scale, beta


def _predict_parameters(x: np.ndarray, x_mean: np.ndarray, x_scale: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return beta[0] + ((np.asarray(x, dtype=np.float64) - x_mean) / x_scale) @ beta[1:]


def _residual_covariance(residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    residuals = np.asarray(residuals, dtype=np.float64)
    if residuals.ndim != 2:
        raise NotEstimable("calibration residuals are not a matrix")
    rows, dim = residuals.shape
    if rows <= dim:
        raise NotEstimable(f"calibration support {rows} does not exceed output dimension {dim}")
    centered = residuals - np.mean(residuals, axis=0, keepdims=True)
    sample_cov = centered.T @ centered / (rows - 1)
    diagonal = np.diag(np.diag(sample_cov))
    shrunk = (1.0 - COV_SHRINKAGE) * sample_cov + COV_SHRINKAGE * diagonal
    mean_diagonal = float(np.mean(np.diag(sample_cov)))
    if not np.isfinite(mean_diagonal) or mean_diagonal <= 0.0:
        raise NotEstimable("training-only residual calibration has nonpositive mean variance")
    covariance = shrunk + np.eye(dim, dtype=np.float64) * (COV_JITTER_RELATIVE * mean_diagonal)
    if not np.all(np.isfinite(covariance)):
        raise NotEstimable("training-only residual covariance is nonfinite")
    try:
        lower = cholesky(covariance, lower=True, check_finite=True)
    except Exception as error:
        raise NotEstimable(f"declared regularized covariance failed Cholesky: {type(error).__name__}") from error
    return covariance, lower


def fit_gaussian_ridge(
    y: np.ndarray,
    kind: str,
    width: int,
    alpha: float,
    fit_origins: np.ndarray,
    calibration_origins: np.ndarray,
    schedule: Schedule,
    lags: np.ndarray,
) -> GaussianRidge:
    if not fit_origins.size or not calibration_origins.size:
        raise NotEstimable("empty coefficient-fit or calibration support")
    x_fit = _feature_matrix(y, fit_origins, kind, width, schedule, lags)
    y_fit = _targets(y, fit_origins, width)
    x_mean, x_scale, beta = _fit_ridge_parameters(x_fit, y_fit, alpha)
    x_cal = _feature_matrix(y, calibration_origins, kind, width, schedule, lags)
    y_cal = _targets(y, calibration_origins, width)
    mu_cal = _predict_parameters(x_cal, x_mean, x_scale, beta)
    covariance, lower = _residual_covariance(y_cal - mu_cal)
    return GaussianRidge(
        kind=kind,
        width=width,
        alpha=float(alpha),
        x_mean=x_mean,
        x_scale=x_scale,
        beta=beta,
        covariance=covariance,
        cholesky=lower,
        buffer_length=schedule.buffer_length,
        lags=lags.copy(),
        fit_rows=int(fit_origins.size),
        calibration_rows=int(calibration_origins.size),
    )


def gaussian_logpdf_many(y: np.ndarray, mean: np.ndarray, lower: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    if y.ndim == 1:
        y = y[None, :]
    if mean.ndim == 1:
        mean = mean[None, :]
    if y.shape != mean.shape or y.shape[1] != lower.shape[0]:
        raise ValueError("Gaussian score dimensions do not align")
    white = solve_triangular(lower, (y - mean).T, lower=True, check_finite=False)
    quadratic = np.sum(white * white, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(lower)))
    dim = y.shape[1]
    return -0.5 * (dim * np.log(2.0 * np.pi) + logdet + quadratic)


def gaussian_logpdf_one(y: np.ndarray, mean: np.ndarray, lower: np.ndarray) -> float:
    return float(gaussian_logpdf_many(y, mean, lower)[0])


def _normal_energy_draws(dim: int, lower: np.ndarray, seed: int, count: int = ENERGY_MC) -> tuple[np.ndarray, float]:
    eps = np.random.default_rng(seed).standard_normal((count, dim)) @ lower.T
    pair_mean = float(np.mean(pdist(eps, metric="euclidean"))) if count > 1 else 0.0
    return eps, pair_mean


def gaussian_energy_many(
    y: np.ndarray,
    mean: np.ndarray,
    lower: np.ndarray,
    seed: int,
    count: int = ENERGY_MC,
) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    eps, pair_mean = _normal_energy_draws(y.shape[1], lower, seed, count)
    scores = np.empty(y.shape[0], dtype=np.float64)
    for start in range(0, y.shape[0], 64):
        stop = min(start + 64, y.shape[0])
        difference = mean[start:stop, None, :] + eps[None, :, :] - y[start:stop, None, :]
        scores[start:stop] = np.mean(np.linalg.norm(difference, axis=2), axis=1) - 0.5 * pair_mean
    return scores


def energy_from_samples(target: np.ndarray, samples: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.float64).reshape(1, -1)
    samples = np.asarray(samples, dtype=np.float64)
    count = samples.shape[0]
    if count < 2:
        raise ValueError("unbiased ensemble energy score requires at least two draws")
    first = float(np.mean(np.linalg.norm(samples - target, axis=1)))
    pairwise = cdist(samples, samples, metric="euclidean")
    second = 0.5 * float(np.sum(pairwise) / (count * (count - 1)))
    return first - second


def _normal_crps(target: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    sigma = np.sqrt(np.asarray(variance, dtype=np.float64))
    z = (np.asarray(target) - np.asarray(mean)) / sigma
    phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return sigma * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))


def gaussian_score_arrays(
    target: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
    lower: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    target = np.asarray(target, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    if target.ndim == 1:
        target = target[None, :]
    if mean.ndim == 1:
        mean = mean[None, :]
    logp = gaussian_logpdf_many(target, mean, lower)
    energy = gaussian_energy_many(target, mean, lower, seed)
    variance = np.diag(covariance)
    sigma = np.sqrt(variance)
    z = (target - mean) / sigma
    crps = _normal_crps(target, mean, variance)
    pit = ndtr(z)
    whitened = solve_triangular(lower, (target - mean).T, lower=True, check_finite=False)
    mahalanobis2 = np.sum(whitened * whitened, axis=0)
    coverage = {
        str(level): float(np.mean(mahalanobis2 <= chi2.ppf(level, target.shape[1])))
        for level in (0.5, 0.8, 0.9)
    }
    return {
        "log_score": logp,
        "energy_score": energy,
        "crps": crps,
        "pit": pit,
        "mahalanobis2": mahalanobis2,
        "joint_coverage": coverage,
    }


def _finite_float(value: float) -> float | None:
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def _score_summary(scores: Mapping[str, Any], target_cycles: np.ndarray, phase_bins: np.ndarray) -> dict[str, Any]:
    logp = np.asarray(scores["log_score"], dtype=np.float64)
    energy = np.asarray(scores["energy_score"], dtype=np.float64)
    crps = np.asarray(scores["crps"], dtype=np.float64)
    pit = np.asarray(scores["pit"], dtype=np.float64)
    result: dict[str, Any] = {
        "n_forecasts": int(logp.size),
        "mean_joint_log_score": _finite_float(np.mean(logp)),
        "mean_nll_per_new_coordinate": _finite_float(-np.mean(logp) / crps.shape[1]),
        "mean_energy_score": _finite_float(np.mean(energy)),
        "per_channel_crps": np.mean(crps, axis=0).tolist(),
        "per_channel_pit_mean": np.mean(pit, axis=0).tolist(),
        "pit_histogram_10_bins": np.histogram(pit.reshape(-1), bins=np.linspace(0.0, 1.0, PIT_BINS + 1))[0].astype(int).tolist(),
        "joint_coverage_ellipsoid": scores["joint_coverage"],
        "phase_bin_joint_coverage_80": {},
        "per_cycle": {},
    }
    mahal = np.asarray(scores["mahalanobis2"], dtype=np.float64)
    for phase_bin in range(PHASE_BINS):
        mask = phase_bins == phase_bin
        result["phase_bin_joint_coverage_80"][str(phase_bin)] = {
            "n": int(np.count_nonzero(mask)),
            "coverage": _finite_float(np.mean(mahal[mask] <= chi2.ppf(0.8, crps.shape[1]))) if np.any(mask) else None,
        }
    for cycle in np.unique(target_cycles):
        mask = target_cycles == cycle
        result["per_cycle"][str(int(cycle))] = {
            "n_forecasts": int(np.count_nonzero(mask)),
            "mean_joint_log_score": _finite_float(np.mean(logp[mask])),
            "mean_energy_score": _finite_float(np.mean(energy[mask])),
        }
    return result


def _deterministic_point_summary(target: np.ndarray, forecast: np.ndarray, cycles: np.ndarray) -> dict[str, Any]:
    error = np.asarray(target, dtype=np.float64) - np.asarray(forecast, dtype=np.float64)
    return {
        "n_forecasts": int(error.shape[0]),
        "rmse": _finite_float(np.sqrt(np.mean(error * error))),
        "mae": _finite_float(np.mean(np.abs(error))),
        "degenerate_marginal_crps": _finite_float(np.mean(np.abs(error))),
        "mean_euclidean_error": _finite_float(np.mean(np.linalg.norm(error, axis=1))),
        "per_cycle": {
            str(int(cycle)): {
                "n_forecasts": int(np.count_nonzero(cycles == cycle)),
                "rmse": _finite_float(np.sqrt(np.mean(error[cycles == cycle] ** 2))),
                "mae": _finite_float(np.mean(np.abs(error[cycles == cycle]))),
            }
            for cycle in np.unique(cycles)
        },
    }


def _cycle_for_frame(edges: np.ndarray, frames: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, frames, side="right") - 1


def _model_to_json(model: GaussianRidge) -> dict[str, Any]:
    return {
        "kind": model.kind,
        "width": model.width,
        "alpha": model.alpha,
        "fit_rows": model.fit_rows,
        "calibration_rows": model.calibration_rows,
        "input_dimension": int(model.beta.shape[0] - 1),
        "output_dimension": model.output_dim,
        "buffer_length": model.buffer_length,
        "lags": model.lags.astype(int).tolist(),
        "covariance_shrinkage": model.covariance_shrinkage,
        "covariance_jitter_relative": model.covariance_jitter_relative,
        "covariance_min_cholesky_diagonal": float(np.min(np.diag(model.cholesky))),
        "covariance_condition_number": float(np.linalg.cond(model.covariance)),
    }


def _fit_selected_model(
    y: np.ndarray,
    schedule: Schedule,
    edges: np.ndarray,
    kind: str,
    width: int,
    cutoff_cycle: int,
    lags: np.ndarray,
) -> tuple[GaussianRidge, dict[str, Any]]:
    fit_end = cutoff_cycle - 4
    calibration_end = cutoff_cycle - 2
    fit_origins = origins_for_cycles(edges, 0, fit_end, width, schedule.buffer_length)
    calibration_origins = origins_for_cycles(edges, fit_end, calibration_end, width, schedule.buffer_length)
    validation_origins = origins_for_cycles(edges, calibration_end, cutoff_cycle, width, schedule.buffer_length)
    if not fit_origins.size or not calibration_origins.size or not validation_origins.size:
        raise NotEstimable(f"empty nested chronological support for {kind}, cutoff cycle {cutoff_cycle}")
    validation_target = _targets(y, validation_origins, width)
    validation_rows: dict[str, float] = {}
    for alpha in ALPHAS:
        candidate = fit_gaussian_ridge(y, kind, width, alpha, fit_origins, calibration_origins, schedule, lags)
        validation_mean = candidate.predict_data(y, validation_origins, schedule)
        logp = gaussian_logpdf_many(validation_target, validation_mean, candidate.cholesky)
        validation_rows[str(alpha)] = float(-np.mean(logp))
    selected_alpha = min(ALPHAS, key=lambda value: (validation_rows[str(value)], value))
    final_fit_origins = origins_for_cycles(edges, 0, cutoff_cycle - 2, width, schedule.buffer_length)
    final_calibration_origins = origins_for_cycles(edges, cutoff_cycle - 2, cutoff_cycle, width, schedule.buffer_length)
    final_model = fit_gaussian_ridge(
        y, kind, width, selected_alpha, final_fit_origins, final_calibration_origins, schedule, lags
    )
    audit = {
        "selected_alpha": float(selected_alpha),
        "candidate_validation_mean_nll_per_vector": validation_rows,
        "validation_support": {
            "cycles": [calibration_end, cutoff_cycle],
            "first_target_frame": int(edges[calibration_end]),
            "last_target_frame_exclusive": int(edges[cutoff_cycle]),
            "width": width,
            "origin_count": int(validation_origins.size),
            "last_target_index_exclusive": int(np.max(validation_origins + width) + 1),
        },
        "coefficient_fit_support": {
            "cycles": [0, cutoff_cycle - 2],
            "origin_count": int(final_fit_origins.size),
            "all_targets_strictly_before_frame": int(edges[cutoff_cycle - 2]),
        },
        "residual_calibration_support": {
            "cycles": [cutoff_cycle - 2, cutoff_cycle],
            "origin_count": int(final_calibration_origins.size),
            "all_targets_strictly_before_frame": int(edges[cutoff_cycle]),
        },
    }
    return final_model, audit


def _raw_lag_weights(model: GaussianRidge, channel_count: int) -> dict[int, np.ndarray]:
    if model.kind != "history_arx" or model.width != 1:
        return {}
    weights: dict[int, np.ndarray] = {}
    for lag_index, lag in enumerate(model.lags):
        start = lag_index * channel_count
        stop = start + channel_count
        weights[int(lag)] = model.beta[1 + start : 1 + stop] / model.x_scale[start:stop, None]
    return weights


def compose_joint_gaussian(
    first_mean: np.ndarray,
    second_base: np.ndarray,
    h: np.ndarray,
    first_covariance: np.ndarray,
    second_covariance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact joint Gaussian for Y1~N(m1,V1), Y2|Y1=N(a+H Y1,V2)."""
    first_mean = np.asarray(first_mean, dtype=np.float64)
    second_base = np.asarray(second_base, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    v1 = np.asarray(first_covariance, dtype=np.float64)
    v2 = np.asarray(second_covariance, dtype=np.float64)
    mean = np.concatenate((first_mean, second_base + h @ first_mean))
    cross = v1 @ h.T
    lower_right = h @ v1 @ h.T + v2
    covariance = np.block([[v1, cross], [cross.T, lower_right]])
    return mean, covariance


def symmetric_kl_gaussians(
    mean_a: np.ndarray,
    covariance_a: np.ndarray,
    mean_b: np.ndarray,
    covariance_b: np.ndarray,
) -> np.ndarray:
    """Symmetric KL for aligned Gaussian means with two shared covariances."""
    mean_a = np.asarray(mean_a, dtype=np.float64)
    mean_b = np.asarray(mean_b, dtype=np.float64)
    if mean_a.ndim == 1:
        mean_a = mean_a[None, :]
        mean_b = mean_b[None, :]
    lower_a = cholesky(covariance_a, lower=True)
    lower_b = cholesky(covariance_b, lower=True)
    dim = mean_a.shape[1]
    logdet_a = 2.0 * np.sum(np.log(np.diag(lower_a)))
    logdet_b = 2.0 * np.sum(np.log(np.diag(lower_b)))
    whiten_a = solve_triangular(lower_b, lower_a, lower=True, check_finite=False)
    trace_b_inv_a = float(np.sum(whiten_a * whiten_a))
    whiten_b = solve_triangular(lower_a, lower_b, lower=True, check_finite=False)
    trace_a_inv_b = float(np.sum(whiten_b * whiten_b))
    diff = mean_b - mean_a
    white_b = solve_triangular(lower_b, diff.T, lower=True, check_finite=False)
    white_a = solve_triangular(lower_a, diff.T, lower=True, check_finite=False)
    kl_a_b = 0.5 * (logdet_b - logdet_a - dim + trace_b_inv_a + np.sum(white_b * white_b, axis=0))
    kl_b_a = 0.5 * (logdet_a - logdet_b - dim + trace_a_inv_b + np.sum(white_a * white_a, axis=0))
    return 0.5 * (kl_a_b + kl_b_a)


def _joint_composition(
    y: np.ndarray,
    origins: np.ndarray,
    one_step: GaussianRidge,
    direct_two: GaussianRidge,
    schedule: Schedule,
) -> dict[str, Any]:
    first_mean = one_step.predict_data(y, origins, schedule)
    second_mean_actual = one_step.predict_data(y, origins + 1, schedule)
    first_observed = np.asarray(y[origins + 1], dtype=np.float64)
    h = _raw_lag_weights(one_step, y.shape[1])[0].T
    second_base = second_mean_actual - first_observed @ h.T
    composed_means = np.column_stack((first_mean, second_base + first_mean @ h.T))
    _, composed_cov = compose_joint_gaussian(
        np.zeros(y.shape[1], dtype=np.float64),
        np.zeros(y.shape[1], dtype=np.float64),
        h,
        one_step.covariance,
        one_step.covariance,
    )
    composed_lower = cholesky(composed_cov, lower=True)
    target = _targets(y, origins, 2)
    chain_first = gaussian_logpdf_many(first_observed, first_mean, one_step.cholesky)
    chain_second = gaussian_logpdf_many(y[origins + 2], second_mean_actual, one_step.cholesky)
    chain = chain_first + chain_second
    full = gaussian_logpdf_many(target, composed_means, composed_lower)
    if not np.allclose(chain, full, rtol=1e-8, atol=1e-8):
        raise ArithmeticError("composed Gaussian chain score disagrees with its full joint density")
    direct_mean = direct_two.predict_data(y, origins, schedule)
    direct_scores = gaussian_score_arrays(target, direct_mean, direct_two.covariance, direct_two.cholesky, BASE_SEED + 202)
    composed_scores = gaussian_score_arrays(target, composed_means, composed_cov, composed_lower, BASE_SEED + 203)
    symmetric_kl = symmetric_kl_gaussians(direct_mean, direct_two.covariance, composed_means, composed_cov)
    return {
        "target": target,
        "origin": origins,
        "direct_mean": direct_mean,
        "direct_covariance": direct_two.covariance,
        "direct_cholesky": direct_two.cholesky,
        "direct_score_arrays": direct_scores,
        "composed_mean": composed_means,
        "composed_covariance": composed_cov,
        "composed_cholesky": composed_lower,
        "composed_score_arrays": composed_scores,
        "composed_chain_log_score": chain,
        "max_chain_vs_full_log_density_abs_difference": float(np.max(np.abs(chain - full))),
        "symmetric_kl_direct_vs_composed": symmetric_kl,
    }


def _model_prediction_summary(
    y: np.ndarray,
    origins: np.ndarray,
    model: GaussianRidge,
    schedule: Schedule,
    edges: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    target = _targets(y, origins, 1)
    mean = model.predict_data(y, origins, schedule)
    scores = gaussian_score_arrays(target, mean, model.covariance, model.cholesky, seed)
    frame = origins + 1
    summary = _score_summary(scores, _cycle_for_frame(edges, frame), schedule.phase_bins(frame))
    return summary, {"target": target, "mean": mean, "scores": scores, "frame": frame}


def _free_rollout_origins(edges: np.ndarray, start_cycle: int, stop_cycle: int, max_horizon: int) -> list[int]:
    block_start = int(edges[start_cycle])
    block_stop = int(edges[stop_cycle])
    candidates = [int(edges[cycle]) - 1 for cycle in range(start_cycle, stop_cycle)]
    return [origin for origin in candidates if origin >= 0 and origin + max_horizon < block_stop]


def _sample_gaussian(mean: np.ndarray, lower: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return mean + rng.standard_normal(mean.shape) @ lower.T


def _roll_history_paths(
    model: GaussianRidge,
    initial_buffer: np.ndarray,
    origin: int,
    max_horizon: int,
    horizons: Sequence[int],
    schedule: Schedule,
    n_paths: int,
    seed: int,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    buffers = np.repeat(np.asarray(initial_buffer, dtype=np.float64)[None, :, :], n_paths, axis=0)
    requested = set(int(value) for value in horizons)
    samples: dict[int, np.ndarray] = {}
    maximum = float(np.max(np.abs(buffers)))
    for step in range(1, max_horizon + 1):
        target_frame = origin + step
        frame_array = np.full(n_paths, target_frame, dtype=np.int64)
        means = model.predict_buffers(buffers, frame_array, schedule)
        draw = _sample_gaussian(means, model.cholesky, rng)
        if not np.all(np.isfinite(draw)):
            return samples, {"status": "nonfinite_rollout", "last_step": step, "max_abs_finite": maximum}
        maximum = max(maximum, float(np.max(np.abs(draw))))
        buffers[:, :-1, :] = buffers[:, 1:, :]
        buffers[:, -1, :] = draw
        if step in requested:
            samples[step] = draw.copy()
    return samples, {"status": "complete", "max_abs_sampled_state": maximum, "n_paths": int(n_paths)}


def _current_analytic_forecasts(
    model: GaussianRidge,
    starting_value: np.ndarray,
    origin: int,
    horizons: Sequence[int],
    schedule: Schedule,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    d = starting_value.size
    current_mean = np.asarray(starting_value, dtype=np.float64).copy()
    covariance = np.zeros((d, d), dtype=np.float64)
    current_weights = _raw_current_weight(model, d)
    wanted = set(int(h) for h in horizons)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for step in range(1, max(wanted) + 1):
        target_frame = origin + step
        phase = schedule.phase_features(np.asarray([target_frame]))
        x = np.column_stack((current_mean[None, :], phase))
        current_mean = model.predict_features(x)[0]
        covariance = current_weights @ covariance @ current_weights.T + model.covariance
        if step in wanted:
            out[step] = (current_mean.copy(), covariance.copy())
    return out


def _raw_current_weight(model: GaussianRidge, channel_count: int) -> np.ndarray:
    if model.kind != "current_phase" or model.width != 1:
        return np.zeros((channel_count, channel_count), dtype=np.float64)
    return (model.beta[1 : 1 + channel_count] / model.x_scale[:channel_count, None]).T


def _sample_distribution_summary(target: np.ndarray, samples: np.ndarray, seed: int) -> dict[str, Any]:
    samples = np.asarray(samples, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    count = samples.shape[0]
    mean = np.mean(samples, axis=0)
    absolute_first = np.mean(np.abs(samples - target[None, :]), axis=0)
    pairwise = np.abs(samples[:, None, :] - samples[None, :, :])
    crps = absolute_first - 0.5 * np.sum(pairwise, axis=(0, 1)) / (count * (count - 1))
    ranks = np.sum(samples < target[None, :], axis=0)
    randomized_pit = (ranks + np.random.default_rng(seed).random(target.size)) / (count + 1)
    return {
        "n_samples": int(count),
        "distribution_method": "empirical 16-path ensemble; unbiased U-statistic energy/CRPS; randomized rank-PIT; no fitted sample covariance or 83D Gaussian density",
        "energy_score": energy_from_samples(target, samples),
        "per_channel_empirical_ensemble_crps": crps.tolist(),
        "mean_empirical_ensemble_crps": float(np.mean(crps)),
        "per_channel_randomized_rank_pit": randomized_pit.tolist(),
        "mean_randomized_rank_pit": float(np.mean(randomized_pit)),
        "rank_pit_histogram_17_bins": np.histogram(ranks, bins=np.arange(-0.5, count + 1.5))[0].astype(int).tolist(),
        "randomized_rank_pit_histogram_10_bins": np.histogram(randomized_pit, bins=np.linspace(0.0, 1.0, 11))[0].astype(int).tolist(),
        "randomized_rank_pit_central_90pct_coverage": float(np.mean((randomized_pit >= 0.05) & (randomized_pit <= 0.95))),
        "mean_rmse": _finite_float(np.sqrt(np.mean((mean - target) ** 2))),
        "mean_sampled_abs_value": float(np.mean(np.abs(samples))),
    }


def _gaussian_single_summary(target: np.ndarray, mean: np.ndarray, covariance: np.ndarray, lower: np.ndarray, seed: int) -> dict[str, Any]:
    scores = gaussian_score_arrays(target[None, :], mean[None, :], covariance, lower, seed)
    sigma = np.sqrt(np.diag(covariance))
    lo = mean - 1.6448536269514722 * sigma
    hi = mean + 1.6448536269514722 * sigma
    return {
        "n_samples": None,
        "distribution_method": "analytically propagated affine Gaussian law",
        "log_score": float(scores["log_score"][0]),
        "energy_score": float(scores["energy_score"][0]),
        "mean_marginal_crps": float(np.mean(scores["crps"][0])),
        "per_channel_marginal_crps": scores["crps"][0].tolist(),
        "mean_pit": float(np.mean(scores["pit"][0])),
        "per_channel_pit": scores["pit"][0].tolist(),
        "mean_rmse": _finite_float(np.sqrt(np.mean((mean - target) ** 2))),
        "marginal_90pct_coverage": float(np.mean((target >= lo) & (target <= hi))),
    }


def _free_rollout_fold(
    y: np.ndarray,
    schedule: Schedule,
    edges: np.ndarray,
    fold_index: int,
    start_cycle: int,
    stop_cycle: int,
    models: Mapping[str, GaussianRidge],
) -> dict[str, Any]:
    horizons = (
        1,
        max(1, int(ceil(schedule.fps))),
        int(ceil(schedule.fps * 5.0)),
        int(ceil(schedule.fps * 10.0)),
        int(round(schedule.fps * 30.0)),
        int(round(schedule.fps * 60.0)),
    )
    horizons = tuple(dict.fromkeys(horizons))
    origins = _free_rollout_origins(edges, start_cycle, stop_cycle, 1)
    result: dict[str, Any] = {
        "horizons_frames": list(horizons),
        "horizon_time_support": _horizon_time_metadata(schedule, horizons),
        "origins": origins,
        "n_origins": len(origins),
        "models": {},
    }
    for model_name, model in models.items():
        by_horizon: dict[str, list[dict[str, Any]]] = {str(h): [] for h in horizons}
        diagnostics: list[dict[str, Any]] = []
        for origin_idx, origin in enumerate(origins):
            initial = np.asarray(y[origin - schedule.buffer_length + 1 : origin + 1], dtype=np.float64)
            target_horizons = [h for h in horizons if origin + h < int(edges[stop_cycle])]
            if model_name == "history_arx":
                sampled, diagnostic = _roll_history_paths(
                    model,
                    initial,
                    origin,
                    max(target_horizons),
                    target_horizons,
                    schedule,
                    ROLLOUT_PATHS,
                    BASE_SEED + 1000 + fold_index * 100 + origin_idx,
                )
                diagnostics.append(diagnostic)
                if diagnostic["status"] != "complete":
                    continue
                for horizon in target_horizons:
                    by_horizon[str(horizon)].append(
                        _sample_distribution_summary(
                            y[origin + horizon],
                            sampled[horizon],
                            BASE_SEED + 2_000_000 + fold_index * 100_000 + origin_idx * 100 + horizon,
                        )
                    )
            elif model_name == "phase_only":
                for horizon in target_horizons:
                    target_frame = origin + horizon
                    raw = _raw_features_from_buffers(
                        initial[None, :, :], np.asarray([target_frame]), "phase_only", schedule, model.lags
                    )
                    mean = model.predict_features(raw)[0]
                    by_horizon[str(horizon)].append(
                        _gaussian_single_summary(
                            y[target_frame], mean, model.covariance, model.cholesky, BASE_SEED + 1200 + horizon
                        )
                    )
            elif model_name == "current_phase":
                analytic = _current_analytic_forecasts(model, initial[-1], origin, target_horizons, schedule)
                for horizon in target_horizons:
                    mean, covariance = analytic[horizon]
                    lower = cholesky(covariance, lower=True)
                    by_horizon[str(horizon)].append(
                        _gaussian_single_summary(
                            y[origin + horizon], mean, covariance, lower, BASE_SEED + 1400 + horizon
                        )
                    )
        result["models"][model_name] = {
            "per_horizon": {
                key: {
                    "n_origin_scores": len(rows),
                    "mean_energy_score": _finite_float(np.mean([row["energy_score"] for row in rows])) if rows else None,
                    "mean_marginal_crps": _finite_float(
                        np.mean(
                            [row["mean_marginal_crps"] for row in rows if row.get("mean_marginal_crps") is not None]
                            + [row["mean_empirical_ensemble_crps"] for row in rows if row.get("mean_empirical_ensemble_crps") is not None]
                        )
                    ) if rows else None,
                    "mean_rmse": _finite_float(np.mean([row["mean_rmse"] for row in rows])) if rows else None,
                    "gaussian_marginal_90pct_coverage": _finite_float(
                        np.mean([row["marginal_90pct_coverage"] for row in rows if row.get("marginal_90pct_coverage") is not None])
                    ) if any(row.get("marginal_90pct_coverage") is not None for row in rows) else None,
                    "ensemble_randomized_rank_pit_central_90pct_coverage": _finite_float(
                        np.mean([row["randomized_rank_pit_central_90pct_coverage"] for row in rows if row.get("randomized_rank_pit_central_90pct_coverage") is not None])
                    ) if any(row.get("randomized_rank_pit_central_90pct_coverage") is not None for row in rows) else None,
                    "mean_joint_log_score": _finite_float(
                        np.mean([row["log_score"] for row in rows if row.get("log_score") is not None])
                    ) if any(row.get("log_score") is not None for row in rows) else None,
                    "rank_pit_histogram_17_bins": np.sum(
                        [row["rank_pit_histogram_17_bins"] for row in rows if row.get("rank_pit_histogram_17_bins") is not None],
                        axis=0,
                    ).astype(int).tolist() if any(row.get("rank_pit_histogram_17_bins") is not None for row in rows) else None,
                    "randomized_rank_pit_histogram_10_bins": np.sum(
                        [row["randomized_rank_pit_histogram_10_bins"] for row in rows if row.get("randomized_rank_pit_histogram_10_bins") is not None],
                        axis=0,
                    ).astype(int).tolist() if any(row.get("randomized_rank_pit_histogram_10_bins") is not None for row in rows) else None,
                    "mean_pit": _finite_float(
                        np.mean([row["mean_pit"] for row in rows if row.get("mean_pit") is not None])
                    ) if any(row.get("mean_pit") is not None for row in rows) else None,
                    "distribution_methods": sorted({row["distribution_method"] for row in rows}) if rows else [],
                }
                for key, rows in by_horizon.items()
            },
            "path_diagnostics": diagnostics,
        }
    persistence_rows: dict[str, list[tuple[float, float, float]]] = {str(h): [] for h in horizons}
    for origin in origins:
        for horizon in horizons:
            if origin + horizon < int(edges[stop_cycle]):
                error = np.asarray(y[origin + horizon] - y[origin], dtype=np.float64)
                persistence_rows[str(horizon)].append(
                    (float(np.mean(error * error)), float(np.mean(np.abs(error))), float(np.linalg.norm(error)))
                )
    result["models"]["persistence"] = {
        "per_horizon": {
            key: {
                "n_origin_scores": len(rows),
                "rmse": _finite_float(np.sqrt(np.mean([row[0] for row in rows]))) if rows else None,
                "mae": _finite_float(np.mean([row[1] for row in rows])) if rows else None,
                "mean_marginal_crps": _finite_float(np.mean([row[1] for row in rows])) if rows else None,
                "mean_energy_score": _finite_float(np.mean([row[2] for row in rows])) if rows else None,
                "distribution_score": None,
            }
            for key, rows in persistence_rows.items()
        }
    }
    return result


def _stability_radius(model: GaussianRidge, channel_count: int, seed: int) -> dict[str, Any]:
    if model.kind != "history_arx" or model.width != 1:
        return {"status": "not_applicable"}
    length = model.buffer_length
    weights = _raw_lag_weights(model, channel_count)
    dimension = length * channel_count

    def matvec(vector: np.ndarray) -> np.ndarray:
        state = np.asarray(vector, dtype=np.float64).reshape(length, channel_count)
        shifted = np.empty_like(state)
        shifted[:-1] = state[1:]
        newest = np.zeros(channel_count, dtype=np.float64)
        for lag, weight in weights.items():
            newest += state[length - 1 - lag] @ weight
        shifted[-1] = newest
        return shifted.reshape(-1)

    operator = LinearOperator((dimension, dimension), matvec=matvec, dtype=np.dtype(np.float64))
    try:
        count = min(6, dimension - 2)
        values = eigs(operator, k=count, which="LM", v0=np.random.default_rng(seed).standard_normal(dimension), tol=1e-6, maxiter=300, return_eigenvectors=False)
        magnitude = np.sort(np.abs(values))[::-1]
        return {"status": "estimated", "method": "matrix-free Arnoldi spectral radius of homogeneous full-buffer shift operator", "state_dimension": dimension, "leading_eigenvalue_magnitudes": magnitude.tolist(), "spectral_radius_estimate": float(magnitude[0]), "solver_tolerance": 1e-6, "solver_max_iterations": 300}
    except ArpackNoConvergence as error:
        partial = np.abs(error.eigenvalues) if error.eigenvalues is not None else np.asarray([], dtype=np.float64)
        return {"status": "not_estimable_solver_nonconvergence", "state_dimension": dimension, "partial_eigenvalue_magnitudes": partial.tolist(), "solver_tolerance": 1e-6, "solver_max_iterations": 300}


def run_card_a(y: np.ndarray, schedule: Schedule, protocol: Mapping[str, Any]) -> tuple[dict[str, Any], dict[int, dict[str, GaussianRidge]]]:
    edges = cycle_edges(y.shape[0], schedule.first_frame, schedule.half_period_frames)
    frozen_edges = [int(value) for value in protocol["chronology"]["cycle_boundaries_frames"]]
    if frozen_edges and frozen_edges != edges.tolist():
        raise ValueError("input cycle boundaries do not match the frozen preflight protocol")
    if edges.size - 1 != 17:
        raise ValueError("sample-6 complete-cycle support differs from the frozen 17-cycle protocol")
    lags = lag_frames(schedule.buffer_length)
    if schedule.buffer_length == 344 and lags.tolist() != protocol["state_and_features"]["record6_lags_frames_from_current"]:
        raise ValueError("record-6 sparse lag taps differ from the frozen protocol")
    outer_specs = protocol["chronology"]["outer_folds"]
    folds: dict[int, dict[str, GaussianRidge]] = {}
    fold_rows: list[dict[str, Any]] = []
    cycle_scores: dict[str, dict[str, dict[str, float]]] = {}
    for fold_index, outer in enumerate(outer_specs):
        train_stop = int(outer["train_cycle_prefix"][1])
        test_start, test_stop = (int(outer["heldout_cycles"][0]), int(outer["heldout_cycles"][1]))
        model_map: dict[str, GaussianRidge] = {}
        selection_audit: dict[str, Any] = {}
        for kind in ("phase_only", "current_phase", "history_arx"):
            model, audit = _fit_selected_model(y, schedule, edges, kind, 1, train_stop, lags)
            model_map[kind] = model
            selection_audit[kind] = audit
        try:
            direct_two, direct_audit = _fit_selected_model(y, schedule, edges, "history_arx", 2, train_stop, lags)
        except NotEstimable as error:
            direct_two = None
            direct_audit = {"status": "not_estimable", "reason": str(error)}
        selection_audit["direct_two_history_arx"] = direct_audit
        folds[fold_index] = dict(model_map)
        if direct_two is not None:
            folds[fold_index]["direct_two_history_arx"] = direct_two
        test_origins = origins_for_cycles(edges, test_start, test_stop, 1, schedule.buffer_length)
        if test_origins.size == 0:
            raise NotEstimable(f"empty outer one-step target support in fold {fold_index}")
        test_target = np.asarray(y[test_origins + 1], dtype=np.float64)
        test_cycles = _cycle_for_frame(edges, test_origins + 1)
        fold_result: dict[str, Any] = {
            "id": str(outer["id"]),
            "outer_train_cycles": [0, train_stop],
            "heldout_cycles": [test_start, test_stop],
            "heldout_target_frames": [int(edges[test_start]), int(edges[test_stop])],
            "one_step_origin_count": int(test_origins.size),
            "selection": selection_audit,
            "model_parameters": {name: _model_to_json(model) for name, model in folds[fold_index].items()},
            "one_step": {},
            "direct_vs_composed_two_frame": {},
            "multi_horizon_free_run": {},
            "history_stability": {},
        }
        fold_scored: dict[str, dict[str, Any]] = {}
        for model_index, (name, model) in enumerate(model_map.items()):
            summary, scored = _model_prediction_summary(
                y, test_origins, model, schedule, edges, BASE_SEED + 10_000 + fold_index * 100 + model_index
            )
            fold_result["one_step"][name] = summary
            fold_scored[name] = scored
            for cycle_text, values in summary["per_cycle"].items():
                cycle_scores.setdefault(cycle_text, {})[name] = {
                    "mean_joint_log_score": values["mean_joint_log_score"],
                    "mean_energy_score": values["mean_energy_score"],
                }
        persistence = _deterministic_point_summary(test_target, y[test_origins], test_cycles)
        fold_result["one_step"]["persistence"] = persistence
        direct_origins = origins_for_cycles(edges, test_start, test_stop, 2, schedule.buffer_length)
        if direct_origins.size and direct_two is not None:
            joint = _joint_composition(y, direct_origins, model_map["history_arx"], direct_two, schedule)
            joint_cycles = _cycle_for_frame(edges, direct_origins + 1)
            direct_summary = _score_summary(joint["direct_score_arrays"], joint_cycles, schedule.phase_bins(direct_origins + 1))
            composed_summary = _score_summary(joint["composed_score_arrays"], joint_cycles, schedule.phase_bins(direct_origins + 1))
            fold_result["direct_vs_composed_two_frame"] = {
                "status": "complete_full_joint_law",
                "new_target_dimension": int(2 * y.shape[1]),
                "common_heldout_origin_count": int(direct_origins.size),
                "target_frame_pairs": [int(direct_origins[0] + 1), int(direct_origins[-1] + 2)],
                "direct_two_model": direct_summary,
                "composed_one_step_chain_score": {
                    "mean_joint_log_score": float(np.mean(joint["composed_chain_log_score"])),
                    "mean_nll_per_new_coordinate": float(-np.mean(joint["composed_chain_log_score"]) / (2 * y.shape[1])),
                    "max_chain_vs_full_log_density_abs_difference": joint["max_chain_vs_full_log_density_abs_difference"],
                    "full_joint_metrics": composed_summary,
                },
                "distribution_difference": {
                    "mean_symmetric_kl_nats": float(np.mean(joint["symmetric_kl_direct_vs_composed"])),
                    "per_origin_symmetric_kl_nats": joint["symmetric_kl_direct_vs_composed"].tolist(),
                    "composition_covariance_dimension": int(joint["composed_covariance"].shape[0]),
                    "direct_residual_covariance_dimension": int(direct_two.covariance.shape[0]),
                    "composition_cross_covariance_frobenius_norm": float(
                        np.linalg.norm(joint["composed_covariance"][: y.shape[1], y.shape[1] :], ord="fro")
                    ),
                },
            }
            fold_result["direct_vs_composed_two_frame"]["direct_two_model"]["per_cycle_nll"] = {
                cycle: -values["mean_joint_log_score"] / (2 * y.shape[1])
                for cycle, values in direct_summary["per_cycle"].items()
            }
        else:
            reason = direct_audit.get("reason", "no common heldout two-frame origins") if direct_two is None else "no common heldout two-frame origins"
            fold_result["direct_vs_composed_two_frame"] = {
                "status": "not_estimable_direct_joint_law" if direct_two is None else "not_estimable_no_common_two_frame_support",
                "reason": reason,
                "new_target_dimension": int(2 * y.shape[1]),
                "common_heldout_origin_count": int(direct_origins.size),
            }
        fold_result["multi_horizon_free_run"] = _free_rollout_fold(
            y, schedule, edges, fold_index, test_start, test_stop, model_map
        )
        fold_result["history_stability"] = _stability_radius(
            model_map["history_arx"], y.shape[1], BASE_SEED + 15_000 + fold_index
        )
        fold_rows.append(fold_result)
    paired: dict[str, Any] = {}
    for comparator in ("phase_only", "current_phase"):
        differences = []
        for cycle, values in sorted(cycle_scores.items(), key=lambda pair: int(pair[0])):
            if "history_arx" in values and comparator in values:
                differences.append({
                    "cycle": int(cycle),
                    "history_minus_comparator_nll": -values["history_arx"]["mean_joint_log_score"] + values[comparator]["mean_joint_log_score"],
                    "history_minus_comparator_energy": values["history_arx"]["mean_energy_score"] - values[comparator]["mean_energy_score"],
                })
        paired[comparator] = {
            "unit": "heldout nominal cycle; descriptive paired effects only",
            "n_cycles": len(differences),
            "cycle_differences": differences,
            "median_history_minus_comparator_nll": _finite_float(np.median([row["history_minus_comparator_nll"] for row in differences])) if differences else None,
            "median_history_minus_comparator_energy": _finite_float(np.median([row["history_minus_comparator_energy"] for row in differences])) if differences else None,
        }
    result = {
        "card": "A",
        "status": "complete",
        "target_evaluation": True,
        "scope": protocol["scope"]["claim"],
        "cycle_boundaries_frames": edges.astype(int).tolist(),
        "cycle_wise_paired_effects": paired,
        "folds": fold_rows,
        "limitations": [
            "single record and one physical animal; cycle/origin dependence; descriptive cycle-level effects only",
            "upstream whole-trace processing leaves retrospective processed-signal evaluation, not strict causal/online evidence",
            "learned Gaussian residual support is an observation-prediction distribution, not physical noise",
            "finite-model predictive comparisons do not establish Markov sufficiency, topology, or mechanism",
        ],
    }
    return result, folds


def _train_phase_reference(y: np.ndarray, edges: np.ndarray, train_stop_cycle: int, schedule: Schedule) -> dict[str, Any]:
    frames = np.arange(int(edges[0]), int(edges[train_stop_cycle]), dtype=np.int64)
    values = np.asarray(y[frames], dtype=np.float64)
    center = np.mean(values, axis=0)
    scale = np.std(values, axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    bins = schedule.phase_bins(frames)
    phase_mean = np.zeros((PHASE_BINS, y.shape[1]), dtype=np.float64)
    phase_variance = np.zeros_like(phase_mean)
    counts = np.zeros(PHASE_BINS, dtype=np.int64)
    for phase_bin in range(PHASE_BINS):
        chosen = values[bins == phase_bin]
        counts[phase_bin] = chosen.shape[0]
        if chosen.shape[0] == 0:
            raise NotEstimable(f"training prefix has no samples in nominal phase bin {phase_bin}")
        phase_mean[phase_bin] = np.mean(chosen, axis=0)
        phase_variance[phase_bin] = np.var(chosen, axis=0, ddof=0)
    return {"frames": frames, "center": center, "scale": scale, "phase_mean": phase_mean, "phase_variance": phase_variance, "counts": counts}


def _phase_conditional_stats(values: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    bins = np.asarray(bins, dtype=np.int64)
    d = values.shape[1]
    means = np.full((PHASE_BINS, d), np.nan, dtype=np.float64)
    variances = np.full((PHASE_BINS, d), np.nan, dtype=np.float64)
    counts = np.zeros(PHASE_BINS, dtype=np.int64)
    for phase_bin in range(PHASE_BINS):
        selected = values[bins == phase_bin]
        counts[phase_bin] = selected.shape[0]
        if selected.shape[0]:
            means[phase_bin] = np.mean(selected, axis=0)
            variances[phase_bin] = np.var(selected, axis=0, ddof=0)
    return means, variances, counts


def _cross_moment(values: np.ndarray, reference: Mapping[str, Any]) -> np.ndarray:
    z = (np.asarray(values, dtype=np.float64) - reference["center"]) / reference["scale"]
    return z.T @ z / z.shape[0]


def _periodogram_summary(values: np.ndarray, reference: Mapping[str, Any], fps: float) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    n, d = values.shape
    standardized = (values - reference["center"]) / reference["scale"]
    window = np.hanning(n)
    transform = np.fft.rfft(standardized * window[:, None], axis=0)
    power = (np.abs(transform) ** 2) / max(float(np.sum(window * window)), 1.0)
    frequency = np.fft.rfftfreq(n, d=1.0 / fps)
    output: dict[str, Any] = {"frequency_hz": frequency.tolist()}
    selected: dict[str, np.ndarray] = {}
    for name, requested in (("nominal_full_cycle", 1.0 / 60.0), ("nominal_half_cycle", 1.0 / 30.0)):
        index = int(np.argmin(np.abs(frequency - requested)))
        selected[name] = power[index]
        output[name] = {
            "requested_hz": requested,
            "nearest_frequency_hz": float(frequency[index]),
            "per_channel_power": power[index].tolist(),
        }
    band = (frequency >= 0.05) & (frequency <= 0.5)
    if np.any(band):
        selected["band_0_05_0_5hz"] = np.trapezoid(power[band], frequency[band], axis=0)
        output["band_0_05_0_5hz"] = {"per_channel_integrated_power": selected["band_0_05_0_5hz"].tolist()}
    return output
def _mean_periodogram_paths(paths: np.ndarray, reference: Mapping[str, Any], fps: float) -> dict[str, Any]:
    summaries = [_periodogram_summary(path, reference, fps) for path in np.asarray(paths)]
    output: dict[str, Any] = {"n_paths": len(summaries)}
    for name in ("nominal_full_cycle", "nominal_half_cycle"):
        power = np.asarray([summary[name]["per_channel_power"] for summary in summaries], dtype=np.float64)
        output[name] = {
            "requested_hz": summaries[0][name]["requested_hz"],
            "nearest_frequency_hz": summaries[0][name]["nearest_frequency_hz"],
            "per_channel_power_mean_over_paths": np.mean(power, axis=0).tolist(),
            "per_channel_power_mc_sd_over_paths": np.std(power, axis=0, ddof=1).tolist(),
        }
    if "band_0_05_0_5hz" in summaries[0]:
        band = np.asarray(
            [summary["band_0_05_0_5hz"]["per_channel_integrated_power"] for summary in summaries],
            dtype=np.float64,
        )
        output["band_0_05_0_5hz"] = {
            "per_channel_integrated_power_mean_over_paths": np.mean(band, axis=0).tolist(),
            "per_channel_integrated_power_mc_sd_over_paths": np.std(band, axis=0, ddof=1).tolist(),
        }
    return output


def _mean_cycle_patterns(
    paths: np.ndarray,
    frames: np.ndarray,
    edges: np.ndarray,
    test_start_cycle: int,
    test_stop_cycle: int,
    schedule: Schedule,
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    rows = [
        _cycle_patterns(path, frames, edges, test_start_cycle, test_stop_cycle, schedule, reference)
        for path in np.asarray(paths)
    ]
    similarities: dict[tuple[int, int], list[float]] = {}
    for row in rows:
        for pair in row["adjacent_cycle_pairs"]:
            if pair["cosine_similarity"] is not None:
                key = tuple(pair["cycle_pair"])
                similarities.setdefault(key, []).append(float(pair["cosine_similarity"]))
    return {
        "n_paths": len(rows),
        "mean_complete_cycle_count": float(np.mean([row["complete_cycle_count"] for row in rows])),
        "adjacent_cycle_pairs_mean_over_paths": [
            {
                "cycle_pair": list(pair),
                "mean_cosine_similarity": float(np.mean(values)),
                "cosine_similarity_mc_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                "n_paths": len(values),
            }
            for pair, values in sorted(similarities.items())
        ],
    }


def _horizon_time_metadata(schedule: Schedule, horizons: Sequence[int]) -> list[dict[str, Any]]:
    seconds_by_horizon = {
        1: None,
        max(1, int(ceil(schedule.fps))): 1.0,
        int(ceil(schedule.fps * 5.0)): 5.0,
        int(ceil(schedule.fps * 10.0)): 10.0,
        int(round(schedule.fps * 30.0)): 30.0,
        int(round(schedule.fps * 60.0)): 60.0,
    }
    output = []
    for horizon in horizons:
        requested = seconds_by_horizon.get(int(horizon))
        output.append({
            "frames": int(horizon),
            "requested_nominal_seconds": requested,
            "nominal_row_clock_seconds": float(horizon / schedule.fps),
            "mapping": "native frame" if requested is None else ("round(fps*seconds)" if requested in (30.0, 60.0) else "ceil(fps*seconds)"),
            "physical_elapsed_time_verified": False,
        })
    return output


def _selected_score_summary(log_scores: Sequence[float], energy_scores: Sequence[float], output_dimension: int) -> dict[str, Any]:
    return {
        "n_target_frames": len(log_scores),
        "mean_prior_predictive_log_score": _finite_float(np.mean(log_scores)) if log_scores else None,
        "mean_nll_per_new_coordinate": _finite_float(-np.mean(log_scores) / output_dimension) if log_scores else None,
        "mean_energy_score": _finite_float(np.mean(energy_scores)) if energy_scores else None,
    }


def _cycle_patterns(
    values: np.ndarray,
    frames: np.ndarray,
    edges: np.ndarray,
    test_start_cycle: int,
    test_stop_cycle: int,
    schedule: Schedule,
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    frame_to_offset = {int(frame): index for index, frame in enumerate(frames)}
    patterns: dict[int, np.ndarray] = {}
    for cycle in range(test_start_cycle, test_stop_cycle):
        start, stop = int(edges[cycle]), int(edges[cycle + 1])
        if start not in frame_to_offset or stop - 1 not in frame_to_offset:
            continue
        local = np.arange(start, stop, dtype=np.int64)
        begin = frame_to_offset[start]
        end = frame_to_offset[stop - 1] + 1
        block = values[begin:end]
        bins = schedule.phase_bins(local)
        residual = np.empty((PHASE_BINS, values.shape[1]), dtype=np.float64)
        valid = True
        for phase_bin in range(PHASE_BINS):
            selected = block[bins == phase_bin]
            if not selected.shape[0]:
                valid = False
                break
            residual[phase_bin] = np.mean(selected, axis=0) - reference["phase_mean"][phase_bin]
        if valid:
            patterns[cycle] = residual / reference["scale"][None, :]
    similarities = []
    cycles = sorted(patterns)
    for first, second in zip(cycles[:-1], cycles[1:]):
        if second != first + 1:
            continue
        a = patterns[first].reshape(-1)
        b = patterns[second].reshape(-1)
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        similarities.append({"cycle_pair": [first, second], "cosine_similarity": float(np.dot(a, b) / denominator) if denominator > 0 else None})
    return {"complete_cycle_count": len(patterns), "adjacent_cycle_pairs": similarities}


def _simulate_block_paths(
    model: GaussianRidge,
    y: np.ndarray,
    block_start: int,
    block_stop: int,
    schedule: Schedule,
    n_paths: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    origin = block_start - 1
    initial = np.asarray(y[origin - schedule.buffer_length + 1 : origin + 1], dtype=np.float64)
    sampled, diagnostic = _roll_history_paths(
        model,
        initial,
        origin,
        block_stop - block_start,
        range(1, block_stop - block_start + 1),
        schedule,
        n_paths,
        seed,
    )
    if diagnostic["status"] != "complete":
        raise FloatingPointError(f"Card B rollout failed without clipping/fallback: {diagnostic}")
    return np.stack([sampled[step] for step in range(1, block_stop - block_start + 1)], axis=1), diagnostic


def _phase_statistics_result(values: np.ndarray, frames: np.ndarray, reference: Mapping[str, Any], schedule: Schedule) -> dict[str, Any]:
    bins = schedule.phase_bins(frames)
    mean, variance, counts = _phase_conditional_stats(values, bins)
    floor_variance = np.maximum(reference["scale"] ** 2 * 1e-6, 1e-8)[None, :]
    mean_delta = mean - reference["phase_mean"]
    log_variance_ratio = np.log((variance + floor_variance) / (reference["phase_variance"] + floor_variance))
    return {
        "counts_per_bin": counts.tolist(),
        "per_bin_per_channel_mean": mean.tolist(),
        "per_bin_per_channel_variance": variance.tolist(),
        "mean_phase_mean_deviation_from_training_template_rmse": _finite_float(np.sqrt(np.nanmean(mean_delta * mean_delta))),
        "mean_absolute_log_variance_ratio_vs_training_template": _finite_float(np.nanmean(np.abs(log_variance_ratio))),
    }


def run_card_b(y: np.ndarray, schedule: Schedule, protocol: Mapping[str, Any], folds: Mapping[int, Mapping[str, GaussianRidge]]) -> dict[str, Any]:
    edges = cycle_edges(y.shape[0], schedule.first_frame, schedule.half_period_frames)
    output_folds: list[dict[str, Any]] = []
    specs = protocol["chronology"]["outer_folds"]
    for fold_index, spec in enumerate(specs):
        test_start, test_stop = (int(spec["heldout_cycles"][0]), int(spec["heldout_cycles"][1]))
        block_start, block_stop = int(edges[test_start]), int(edges[test_stop])
        frames = np.arange(block_start, block_stop, dtype=np.int64)
        observed = np.asarray(y[frames], dtype=np.float64)
        reference = _train_phase_reference(y, edges, int(spec["train_cycle_prefix"][1]), schedule)
        phase_model = folds[fold_index]["phase_only"]
        history_model = folds[fold_index]["history_arx"]
        n_paths = ROLLOUT_PATHS
        phase_seed = BASE_SEED + 20_000 + fold_index * 10
        history_seed = BASE_SEED + 20_001 + fold_index * 10
        phase_paths, phase_diag = _simulate_block_paths(phase_model, y, block_start, block_stop, schedule, n_paths, phase_seed)
        history_paths, history_diag = _simulate_block_paths(history_model, y, block_start, block_stop, schedule, n_paths, history_seed)
        model_rows: dict[str, Any] = {}
        for name, paths, diagnostic in (("phase_only", phase_paths, phase_diag), ("history_arx", history_paths, history_diag)):
            generated = paths.reshape(-1, y.shape[1])
            observed_cross = _cross_moment(observed, reference)
            generated_cross = _cross_moment(generated, reference)
            relative_cross = float(np.linalg.norm(generated_cross - observed_cross, ord="fro") / max(np.linalg.norm(observed_cross, ord="fro"), 1e-12))
            generated_frames = np.tile(frames, n_paths)
            model_rows[name] = {
                "n_paths": int(n_paths),
                "rollout_diagnostics": diagnostic,
                "periodogram_observed": _periodogram_summary(observed, reference, schedule.fps),
                "periodogram_generated_mean_over_paths": _mean_periodogram_paths(paths, reference, schedule.fps),
                "path_aggregation": "PSD and adjacent-cycle persistence computed within each complete generated path, then averaged; independent paths are never concatenated for these summaries",
                "cross_channel_train_standardized_zero_lag_second_moment": {
                    "aggregation": "pooled over independent path-frame draws; not a single contiguous trajectory",
                    "observed_matrix": observed_cross.tolist(),
                    "generated_matrix": generated_cross.tolist(),
                    "relative_frobenius_discrepancy": relative_cross,
                    "absolute_frobenius_discrepancy": float(np.linalg.norm(generated_cross - observed_cross, ord="fro")),
                },
                "phase_conditional_observed": _phase_statistics_result(observed, frames, reference, schedule),
                "phase_conditional_generated": _phase_statistics_result(generated, generated_frames, reference, schedule),
                "cycle_persistence_observed": _cycle_patterns(observed, frames, edges, test_start, test_stop, schedule, reference),
                "cycle_persistence_generated_mean_over_paths": _mean_cycle_patterns(paths, frames, edges, test_start, test_stop, schedule, reference),
            }
        output_folds.append({
            "id": str(spec["id"]),
            "heldout_frames": [block_start, block_stop],
            "heldout_cycles": [test_start, test_stop],
            "comparisons": model_rows,
        })
    return {
        "card": "B",
        "status": "complete_descriptive",
        "target_evaluation": True,
        "statistics_are_descriptive_not_equivalence_tests": True,
        "training_only_phase_template": "12 fixed nominal phase bins; phase mean/variance and train mean/SD fitted on the corresponding outer-training prefix",
        "folds": output_folds,
        "interpretation_limit": protocol["card_B"]["interpretation"],
    }


def _mixture_component_logpdf(target: np.ndarray, means: np.ndarray, lower: np.ndarray) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    residual = (target[None, :] - means).T
    white = solve_triangular(lower, residual, lower=True, check_finite=False)
    dim = target.size
    logdet = 2.0 * np.sum(np.log(np.diag(lower)))
    return -0.5 * (dim * np.log(2.0 * np.pi) + logdet + np.sum(white * white, axis=0))


def _mixture_log_score(target: np.ndarray, means: np.ndarray, lower: np.ndarray, log_weights: np.ndarray) -> tuple[float, np.ndarray]:
    component = _mixture_component_logpdf(target, means, lower)
    return float(logsumexp(log_weights + component)), component


def _normalize_log_weights(log_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normalizer = float(logsumexp(log_weights))
    if not np.isfinite(normalizer):
        raise NotEstimable("all particle return likelihood weights are nonfinite")
    normalized = log_weights - normalizer
    weights = np.exp(normalized)
    weights = weights / np.sum(weights)
    return normalized, weights


def _systematic_resample(buffers: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    count = weights.size
    positions = (rng.random() + np.arange(count)) / count
    cumulative = np.cumsum(weights)
    indices = np.searchsorted(cumulative, positions, side="right")
    indices = np.minimum(indices, count - 1)
    return buffers[indices].copy(), np.full(count, -np.log(count), dtype=np.float64)


def _mixture_energy(
    target: np.ndarray,
    means: np.ndarray,
    lower: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
) -> float:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    first_draws = _sample_gaussian(means, lower, rng)
    second_draws = _sample_gaussian(means, lower, rng)
    first = float(weights @ np.linalg.norm(first_draws - target[None, :], axis=1))
    pairwise = cdist(first_draws, second_draws, metric="euclidean")
    second = 0.5 * float(weights @ pairwise @ weights)
    return first - second


def _mixture_marginal_metrics(
    target: np.ndarray,
    means: np.ndarray,
    covariance: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    target = np.asarray(target, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / np.sum(weights)
    sigma = np.sqrt(np.diag(covariance))
    standardized = (target[None, :] - means) / sigma[None, :]
    pit = weights @ ndtr(standardized)
    phi = np.exp(-0.5 * standardized * standardized) / np.sqrt(2.0 * np.pi)
    a_first = sigma[None, :] * (2.0 * phi + standardized * (2.0 * ndtr(standardized) - 1.0))
    first = weights @ a_first
    delta = (means[:, None, :] - means[None, :, :]) / (sqrt(2.0) * sigma[None, None, :])
    pair_phi = np.exp(-0.5 * delta * delta) / np.sqrt(2.0 * np.pi)
    pair_a = sqrt(2.0) * sigma[None, None, :] * (2.0 * pair_phi + delta * (2.0 * ndtr(delta) - 1.0))
    pair_weights = weights[:, None] * weights[None, :]
    crps = first - 0.5 * np.sum(pair_weights[:, :, None] * pair_a, axis=(0, 1))
    low = np.min(means - 8.0 * sigma[None, :], axis=0)
    high = np.max(means + 8.0 * sigma[None, :], axis=0)
    for _ in range(28):
        middle = 0.5 * (low + high)
        cdf = weights @ ndtr((middle[None, :] - means) / sigma[None, :])
        lower_mask = cdf < 0.05
        low = np.where(lower_mask, middle, low)
        high = np.where(lower_mask, high, middle)
    q05 = 0.5 * (low + high)
    low = np.min(means - 8.0 * sigma[None, :], axis=0)
    high = np.max(means + 8.0 * sigma[None, :], axis=0)
    for _ in range(28):
        middle = 0.5 * (low + high)
        cdf = weights @ ndtr((middle[None, :] - means) / sigma[None, :])
        lower_mask = cdf < 0.95
        low = np.where(lower_mask, middle, low)
        high = np.where(lower_mask, high, middle)
    q95 = 0.5 * (low + high)
    mixture_mean = weights @ means
    centered = means - mixture_mean[None, :]
    mixture_cov = covariance + (centered.T * weights) @ centered
    lower_cov = cholesky(mixture_cov, lower=True)
    white = solve_triangular(lower_cov, target - mixture_mean, lower=True, check_finite=False)
    mahalanobis2 = float(white @ white)
    return {
        "mean_marginal_crps": float(np.mean(crps)),
        "per_channel_marginal_crps": crps.tolist(),
        "mean_pit": float(np.mean(pit)),
        "per_channel_pit": pit.tolist(),
        "marginal_90pct_coverage": float(np.mean((target >= q05) & (target <= q95))),
        "per_channel_marginal_90pct_coverage": ((target >= q05) & (target <= q95)).astype(bool).tolist(),
        "gaussian_moment_joint_ellipsoid_90pct_coverage": bool(mahalanobis2 <= chi2.ppf(0.9, target.size)),
        "gaussian_moment_mahalanobis2": mahalanobis2,
    }


def _particle_forecast_score(
    target: np.ndarray,
    means: np.ndarray,
    model: GaussianRidge,
    log_weights: np.ndarray,
    weights: np.ndarray,
    rng: np.random.Generator,
    include_marginal: bool,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    log_score, component_log = _mixture_log_score(target, means, model.cholesky, log_weights)
    energy = _mixture_energy(target, means, model.cholesky, weights, rng)
    metrics: dict[str, Any] = {"log_score": log_score, "energy_score": energy}
    if include_marginal:
        metrics.update(_mixture_marginal_metrics(target, means, model.covariance, weights))
    path_draws = _sample_gaussian(means, model.cholesky, rng)
    return metrics, component_log, path_draws


def _append_observed(buffers: np.ndarray, observed: np.ndarray) -> None:
    buffers[:, :-1, :] = buffers[:, 1:, :]
    buffers[:, -1, :] = np.asarray(observed, dtype=np.float64)[None, :]


def _assimilation_update(
    buffers: np.ndarray,
    log_weights: np.ndarray,
    component_log_likelihood: np.ndarray,
    observed: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    updated_log, weights = _normalize_log_weights(log_weights + component_log_likelihood)
    ess = float(1.0 / np.sum(weights * weights))
    did_resample = ess < PARTICLE_ESS_THRESHOLD
    if did_resample:
        buffers, updated_log = _systematic_resample(buffers, weights, rng)
        weights = np.full(weights.size, 1.0 / weights.size, dtype=np.float64)
    _append_observed(buffers, observed)
    return buffers, updated_log, {
        "ess_before_resampling": ess,
        "ess_after_resampling": float(1.0 / np.sum(weights * weights)),
        "resampled": bool(did_resample),
        "normalized_weight_sum": float(np.sum(weights)),
    }


def _particle_episode(
    y: np.ndarray,
    schedule: Schedule,
    model: GaussianRidge,
    origin_before_mask: int,
    mask_start: int,
    mask_stop: int,
    block_stop: int,
    seed: int,
) -> dict[str, Any]:
    """Filter one episode; every target is scored from its prior, then assimilated."""
    rng = np.random.default_rng(seed)
    count = PARTICLE_COUNT
    initial = np.asarray(y[origin_before_mask - schedule.buffer_length + 1 : origin_before_mask + 1], dtype=np.float64)
    buffers = np.repeat(initial[None, :, :], count, axis=0)
    log_weights = np.full(count, -np.log(count), dtype=np.float64)
    weights = np.full(count, 1.0 / count, dtype=np.float64)
    masked_landmarks: list[dict[str, Any]] = []
    masked_log_scores: list[float] = []
    masked_energy_scores: list[float] = []
    mask_landmarks = {1, max(1, int(ceil(schedule.fps))), int(ceil(schedule.fps * 5.0)), int(ceil(schedule.fps * 10.0))}
    minimum_ess = float(count)
    for frame in range(mask_start, mask_stop):
        frames = np.full(count, frame, dtype=np.int64)
        means = model.predict_buffers(buffers, frames, schedule)
        offset = frame - mask_start + 1
        target = np.asarray(y[frame], dtype=np.float64)
        score, _, draws = _particle_forecast_score(
            target, means, model, log_weights, weights, rng, offset in mask_landmarks
        )
        masked_log_scores.append(float(score["log_score"]))
        masked_energy_scores.append(float(score["energy_score"]))
        if offset in mask_landmarks:
            score["offset_from_mask_start_frames"] = int(offset)
            score["nominal_row_clock_seconds_from_mask_start"] = float(offset / schedule.fps)
            masked_landmarks.append(score)
        buffers[:, :-1, :] = buffers[:, 1:, :]
        buffers[:, -1, :] = draws
    return_frame = int(mask_stop)
    frames = np.full(count, return_frame, dtype=np.int64)
    means = model.predict_buffers(buffers, frames, schedule)
    return_target = np.asarray(y[return_frame], dtype=np.float64)
    return_score, return_component_log, _ = _particle_forecast_score(
        return_target, means, model, log_weights, weights, rng, True
    )
    buffers, log_weights, return_update = _assimilation_update(
        buffers, log_weights, return_component_log, return_target, rng
    )
    return_weights = np.exp(log_weights)
    return_weights /= np.sum(return_weights)
    minimum_ess = min(minimum_ess, return_update["ess_before_resampling"])
    horizon_frames = {1} | {
        int(round(seconds * schedule.fps)) if seconds in (30, 60) else int(ceil(seconds * schedule.fps))
        for seconds in RECOVERY_SECONDS
    }
    max_recovery = min(max(horizon_frames, default=0), block_stop - 1 - return_frame)
    recovery_landmarks: list[dict[str, Any]] = []
    recovery_log_scores: list[float] = []
    recovery_energy_scores: list[float] = []
    recovery_ess: list[dict[str, Any]] = [{"offset_frames": 0, **return_update}]
    resampling_count = int(return_update["resampled"])
    for offset in range(1, max_recovery + 1):
        frame = return_frame + offset
        frames = np.full(count, frame, dtype=np.int64)
        means = model.predict_buffers(buffers, frames, schedule)
        target = np.asarray(y[frame], dtype=np.float64)
        include_marginal = offset in horizon_frames
        score, component_log, draws = _particle_forecast_score(
            target, means, model, log_weights, return_weights, rng, include_marginal
        )
        recovery_log_scores.append(float(score["log_score"]))
        recovery_energy_scores.append(float(score["energy_score"]))
        if include_marginal:
            score["offset_from_return_frames"] = int(offset)
            score["nominal_row_clock_seconds_from_return"] = float(offset / schedule.fps)
            recovery_landmarks.append(score)
        buffers, log_weights, update = _assimilation_update(
            buffers, log_weights, component_log, target, rng
        )
        return_weights = np.exp(log_weights)
        return_weights /= np.sum(return_weights)
        minimum_ess = min(minimum_ess, update["ess_before_resampling"])
        resampling_count += int(update["resampled"])
        recovery_ess.append({"offset_frames": int(offset), **update})
    return {
        "status": "complete",
        "mask_start_frame": int(mask_start),
        "mask_stop_frame_exclusive": int(mask_stop),
        "return_frame": return_frame,
        "masked_frame_count": int(mask_stop - mask_start),
        "masked_prior_predictive_all_frame_scores": _selected_score_summary(
            masked_log_scores, masked_energy_scores, y.shape[1]
        ),
        "masked_prior_predictive_landmarks": masked_landmarks,
        "return_prior_predictive_score_before_assimilation": return_score,
        "return_particle_update_after_score": return_update,
        "recovery_one_step_prior_scores_before_each_frame_assimilation": recovery_landmarks,
        "recovery_all_frame_prior_scores_before_each_assimilation": _selected_score_summary(
            recovery_log_scores, recovery_energy_scores, y.shape[1]
        ),
        "recovery_particle_updates_every_frame": recovery_ess,
        "minimum_recovery_ess_before_resampling": minimum_ess,
        "resampling_count_return_and_recovery": resampling_count,
        "particle_count": count,
        "ess_resampling_threshold": PARTICLE_ESS_THRESHOLD,
        "score_order": "at return and every recovery frame: prior predictive mixture score, then current-frame likelihood weight update, optional systematic resample, and append only this newly observed frame",
        "joint_coverage_interpretation": "90% chi-square ellipsoid of the predictive mixture's total first-two-moment covariance (within covariance plus between-path-mean covariance); surrogate diagnostic only, not exact mixture 90% joint calibration",
        "final_frame_in_evaluation": int(return_frame + max_recovery),
    }

def _persistence_episode(y: np.ndarray, mask_start: int, mask_stop: int, block_stop: int, fps: float) -> dict[str, Any]:
    state = np.asarray(y[mask_start - 1], dtype=np.float64).copy()
    return_frame = int(mask_stop)
    return_target = np.asarray(y[return_frame], dtype=np.float64)
    return_error = return_target - state
    return_score = {
        "frame": return_frame,
        "offset_from_return_frames": 0,
        "score_order": "score from last pre-gap observation before appending the returned observation",
        "rmse": _finite_float(np.sqrt(np.mean(return_error * return_error))),
        "mae": _finite_float(np.mean(np.abs(return_error))),
        "degenerate_marginal_crps": _finite_float(np.mean(np.abs(return_error))),
        "degenerate_energy_score": _finite_float(np.linalg.norm(return_error)),
    }
    state = return_target.copy()
    offsets = {1} | {
        int(round(seconds * fps)) if seconds in (30, 60) else int(ceil(seconds * fps))
        for seconds in RECOVERY_SECONDS
    }
    maximum = min(max(offsets, default=0), block_stop - 1 - return_frame)
    result = []
    for offset in range(1, maximum + 1):
        target = np.asarray(y[return_frame + offset], dtype=np.float64)
        if offset in offsets:
            error = target - state
            result.append({
                "offset_from_return_frames": int(offset),
                "nominal_row_clock_seconds_from_return": float(offset / fps),
                "rmse": _finite_float(np.sqrt(np.mean(error * error))),
                "mae": _finite_float(np.mean(np.abs(error))),
                "degenerate_marginal_crps": _finite_float(np.mean(np.abs(error))),
                "degenerate_energy_score": _finite_float(np.linalg.norm(error)),
            })
        state = target.copy()
    gap_errors = np.asarray(y[mask_start:mask_stop], dtype=np.float64) - y[mask_start - 1][None, :]
    return {
        "masked_point_rmse": _finite_float(np.sqrt(np.mean(gap_errors * gap_errors))),
        "masked_point_mae": _finite_float(np.mean(np.abs(gap_errors))),
        "return_point_score_before_assimilation": return_score,
        "recovery_point_scores": result,
        "distribution_scores": None,
        "coverage": None,
    }


def _make_occlusion_episodes(
    schedule: Schedule,
    edges: np.ndarray,
    start_cycle: int,
    stop_cycle: int,
    heldout_stop_frame: int,
) -> list[dict[str, Any]]:
    episodes = []
    widths = {"5s": int(ceil(schedule.fps * 5.0)), "10s": int(ceil(schedule.fps * 10.0))}
    offsets = {"5s": 0.20, "10s": 0.55}
    max_recovery = int(round(schedule.fps * 60.0))
    for cycle in range(start_cycle, stop_cycle):
        start_cycle_frame, stop_cycle_frame = int(edges[cycle]), int(edges[cycle + 1])
        if start_cycle_frame < int(edges[start_cycle]) or stop_cycle_frame > heldout_stop_frame:
            continue
        length = stop_cycle_frame - start_cycle_frame
        for duration_name in ("5s", "10s"):
            start = start_cycle_frame + int(floor(offsets[duration_name] * length))
            stop = start + widths[duration_name]
            if stop + max_recovery >= heldout_stop_frame:
                continue
            episodes.append({
                "episode_id": f"cycle{cycle}_{duration_name}",
                "cycle": int(cycle),
                "duration": duration_name,
                "mask_start": int(start),
                "mask_stop": int(stop),
                "masked_frames": int(widths[duration_name]),
                "return_frame": int(stop),
                "recovery_max_frame": int(stop + max_recovery),
            })
    return episodes


def run_card_c(y: np.ndarray, schedule: Schedule, protocol: Mapping[str, Any], folds: Mapping[int, Mapping[str, GaussianRidge]]) -> dict[str, Any]:
    edges = cycle_edges(y.shape[0], schedule.first_frame, schedule.half_period_frames)
    output_folds = []
    specs = protocol["chronology"]["outer_folds"]
    model_names = ("phase_only", "current_phase", "history_arx")
    for fold_index, spec in enumerate(specs):
        start_cycle, stop_cycle = (int(spec["heldout_cycles"][0]), int(spec["heldout_cycles"][1]))
        block_stop = int(edges[stop_cycle])
        episodes = _make_occlusion_episodes(schedule, edges, start_cycle, stop_cycle, block_stop)
        episode_rows = []
        for episode_index, episode in enumerate(episodes):
            model_results = {}
            for model_index, name in enumerate(model_names):
                model = folds[fold_index][name]
                model_results[name] = _particle_episode(
                    y,
                    schedule,
                    model,
                    episode["mask_start"] - 1,
                    episode["mask_start"],
                    episode["mask_stop"],
                    block_stop,
                    BASE_SEED + 30_000 + fold_index * 1000 + episode_index * 10 + model_index,
                )
            persistence = _persistence_episode(
                y, episode["mask_start"], episode["mask_stop"], block_stop, schedule.fps
            )
            episode_rows.append({**episode, "models": model_results, "persistence": persistence})
        output_folds.append({
            "id": str(spec["id"]),
            "heldout_cycles": [start_cycle, stop_cycle],
            "heldout_frames": [int(edges[start_cycle]), block_stop],
            "episodes": episode_rows,
        })
    return {
        "card": "C",
        "status": "complete_filtering_diagnostic",
        "target_evaluation": True,
        "score_order_verified_in_execution": "for every masked target, return observation, and recovery observation: calculate prior predictive score first; only then assimilate the current observed value; no score is computed from a posterior/reconstructed state conditioned on that same value",
        "episodes_frozen_from_protocol": True,
        "folds": output_folds,
        "limitations": [
            "retrospective processed-signal occlusion robustness, not causal/online outage performance",
            "upstream preprocessing may have used unmasked frames or whole-trace information before this analysis",
            "particle ESS/degeneracy is an algorithmic diagnostic; no oracle repair or smoother is used",
        ],
    }

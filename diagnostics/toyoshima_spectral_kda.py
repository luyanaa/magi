"""Direct spectral-coordinate stochastic models and held-out evaluation helpers.

Inputs are already projected 14D TDE-RICA occurrences. This module never fits
or transforms a biological basis; cohort preparation belongs to the trainer.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import expm, solve_discrete_lyapunov
from scipy.stats import chi2, wasserstein_distance
import torch

from brain_moe_pinn.core.stochastic_kda import SpectralStochasticKDA
from brain_moe_pinn.diagnostics.toyoshima_transfer import (
    TransitionBatch,
    make_transition_batch,
)

from brain_moe_pinn.diagnostics.covariance_drift import (
    decompose_covariance_drift,
    empirical_lag_covariances,
)
DIMENSION = 14
OU_DECAY = 0.7
MODEL_NAMES = {
    "M0_affine_gaussian": "M0 affine Gaussian",
    "M1_ou_kda": "M1 fixed-lambda OU-KDA",
    "M2_nonlinear_kda": "M2 nonlinear drift and state-dependent diffusion KDA",
    "M3_history_kda": "M3 history-conditioned KDA",
    "OU_nondiagonal_A": "non-diagonal-A linear-Gaussian OU control",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def freeze_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    protocol = dict(protocol)
    protocol.pop("protocol_sha256", None)
    protocol["protocol_sha256"] = canonical_sha256(protocol)
    return protocol


def verify_protocol(protocol: Mapping[str, Any]) -> str:
    saved = str(protocol.get("protocol_sha256", ""))
    body = dict(protocol)
    body.pop("protocol_sha256", None)
    actual = canonical_sha256(body)
    if not saved or saved != actual:
        raise ValueError("protocol hash is missing or does not match its frozen content")
    return saved


def finite_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(finite_json(dict(value)), indent=2,
                               sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as values:
        return {name: values[name].copy() for name in values.files}


def batch_from_segment(segment: Mapping[str, Any], *, lag_frames: int,
                       history_count: int, control_knots: int,
                       recording_id: int = 0) -> TransitionBatch:
    return make_transition_batch(
        np.asarray(segment["z"], dtype=np.float64),
        np.asarray(segment["stimulus"], dtype=np.float64),
        np.asarray(segment["trial_intervals"], dtype=np.int64).reshape(-1, 2),
        dt_s=float(np.asarray(segment["dt_s"]).item()),
        lag_frames=int(lag_frames),
        embed_width=int(np.asarray(segment["embed_width_frames"]).item()),
        history_count=int(history_count),
        control_knots=int(control_knots),
        raw_frame_offset=int(np.asarray(segment["raw_start_frame"]).item()),
        recording_id=recording_id,
    )


def _positive_covariance(covariance: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    cov = np.asarray(covariance, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    values, vectors = np.linalg.eigh(cov)
    scale = max(float(np.max(np.abs(values))), 1.0)
    values = np.maximum(values, floor * scale)
    result = (vectors * values[None, :]) @ vectors.T
    return 0.5 * (result + result.T)


def _covariance_from_residuals(residual: np.ndarray, shrinkage: float = 0.10) -> np.ndarray:
    r = np.asarray(residual, dtype=np.float64)
    if r.ndim != 2 or len(r) < 2:
        raise ValueError("at least two residual transitions are required")
    covariance = np.cov(r, rowvar=False, ddof=1)
    diagonal = np.diag(np.diag(covariance))
    return _positive_covariance((1.0 - shrinkage) * covariance + shrinkage * diagonal)


def _ridge_fit(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def _weighted_standardized(values: np.ndarray,
                          weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    center = np.sum(x * w[:, None], axis=0)
    variance = np.sum((x - center) ** 2 * w[:, None], axis=0)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.0
    return (x - center) / scale, center, scale


def _weighted_ridge_fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray,
                        ridge: float) -> np.ndarray:
    design = np.column_stack((np.ones(len(x)), x))
    root_weight = np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]
    weighted_design = design * root_weight
    weighted_target = np.asarray(y, dtype=np.float64) * root_weight
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    return np.linalg.solve(
        weighted_design.T @ weighted_design + penalty,
        weighted_design.T @ weighted_target,
    )


def _weighted_covariance_from_residuals(
    residual: np.ndarray, weights: np.ndarray, shrinkage: float,
) -> np.ndarray:
    values = np.asarray(residual, dtype=np.float64)
    normalized = np.asarray(weights, dtype=np.float64)
    normalized = normalized / normalized.sum()
    centered = values - np.sum(values * normalized[:, None], axis=0)
    covariance = (centered.T * normalized) @ centered
    diagonal = np.diag(np.diag(covariance))
    return _positive_covariance(
        (1.0 - shrinkage) * covariance + shrinkage * diagonal)


def _ou_phi(rate: float, dt: np.ndarray | float) -> np.ndarray:
    h = np.asarray(dt, dtype=np.float64)
    return -np.expm1(-rate * h) / rate


def _ou_kernel(rate: float, dt: np.ndarray | float) -> np.ndarray:
    h = np.asarray(dt, dtype=np.float64)
    return -np.expm1(-2.0 * rate * h) / (2.0 * rate)


def _standardized(values: np.ndarray, center: np.ndarray | None = None,
                  scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float64)
    if center is None:
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
    return (x - center) / scale, np.asarray(center), np.asarray(scale)


def _stable_cholesky(covariances: np.ndarray) -> np.ndarray:
    covs = np.asarray(covariances, dtype=np.float64)
    if covs.ndim == 2:
        return np.linalg.cholesky(_positive_covariance(covs))
    roots = np.empty_like(covs)
    for i, covariance in enumerate(covs):
        roots[i] = np.linalg.cholesky(_positive_covariance(covariance))
    return roots


def _raw_features(current: np.ndarray, history: np.ndarray,
                  control_path: np.ndarray, tau_s: np.ndarray,
                  include_history: bool, include_tau: bool = True) -> np.ndarray:
    pieces = [np.asarray(current, dtype=np.float64)]
    if include_history:
        past = np.asarray(history, dtype=np.float64)
        if past.ndim != 3 or past.shape[1] < 1:
            raise ValueError("history-conditioned model requires past states")
        pieces.append(past.reshape(len(past), -1))
    pieces.append(np.asarray(control_path, dtype=np.float64))
    if include_tau:
        pieces.append(np.asarray(tau_s, dtype=np.float64).reshape(-1, 1))
    return np.concatenate(pieces, axis=1)


@dataclass
class SpectralTransitionModel:
    """Serializable conditional Gaussian model; KDA is the M1-M3 transition."""
    kind: str
    dimension: int = DIMENSION
    seed: int = 42
    n_features: int = 48
    ridge: float = 5.0
    calibration_scale: float = 1.0
    params: dict[str, np.ndarray] | None = None
    fit_diagnostics: dict[str, Any] | None = None
    fit_mode: str = "finite_h"

    def __post_init__(self) -> None:
        if self.kind not in MODEL_NAMES:
            raise ValueError(f"unknown model kind: {self.kind}")
        if self.dimension != DIMENSION:
            raise ValueError("Toyoshima spectral models require exactly 14 components")
        if self.n_features < 4 or self.ridge <= 0:
            raise ValueError("invalid random-feature or ridge settings")
        if self.fit_mode not in {"finite_h", "shared_generator"}:
            raise ValueError("fit_mode must be finite_h or shared_generator")
        if (self.fit_mode == "shared_generator"
                and self.kind not in {"M1_ou_kda", "M2_nonlinear_kda",
                                      "OU_nondiagonal_A"}):
            raise ValueError("shared-generator mode supports Markov b(state, control) models only")
        if self.params is None:
            self.params = {}
        if self.fit_diagnostics is None:
            self.fit_diagnostics = {}

    @property
    def is_kda(self) -> bool:
        return self.kind in {"M1_ou_kda", "M2_nonlinear_kda", "M3_history_kda"}

    @property
    def uses_history(self) -> bool:
        return self.kind == "M3_history_kda"

    def fit(self, batch: TransitionBatch) -> "SpectralTransitionModel":
        if self.fit_mode != "finite_h":
            raise ValueError("shared-generator models require fit_shared_generator(batches)")
        if batch.current.shape[1] != self.dimension or batch.size < 2:
            raise ValueError("training batch must contain 14D transitions")
        z = np.asarray(batch.current, dtype=np.float64)
        y = np.asarray(batch.delta, dtype=np.float64)
        control = np.asarray(batch.control_path, dtype=np.float64)
        tau = np.asarray(batch.tau_s, dtype=np.float64)
        history = np.asarray(batch.history, dtype=np.float64)
        p: dict[str, np.ndarray] = {}

        if self.kind == "M0_affine_gaussian":
            raw = np.column_stack((z, control, tau))
            x, p["feature_center"], p["feature_scale"] = _standardized(raw)
            p["mean_coef"] = _ridge_fit(x, y, self.ridge)
            fitted = np.column_stack((np.ones(len(x)), x)) @ p["mean_coef"]
            residual = y - fitted
            p["covariance"] = _covariance_from_residuals(residual)
            self.fit_diagnostics = {
                "training_transition_count": int(batch.size),
                "affine_feature_count": int(raw.shape[1]),
                "residual_covariance_shrinkage": 0.10,
            }

        elif self.kind == "M1_ou_kda":
            alpha = np.exp(-OU_DECAY * tau)
            phi = _ou_phi(OU_DECAY, tau)
            transformed = (y + (1.0 - alpha[:, None]) * z) / phi[:, None]
            raw = np.column_stack((control, tau))
            x, p["feature_center"], p["feature_scale"] = _standardized(raw)
            p["mean_coef"] = _ridge_fit(x, transformed, self.ridge)
            g = np.column_stack((np.ones(len(x)), x)) @ p["mean_coef"]
            mean_delta = (alpha[:, None] - 1.0) * z + phi[:, None] * g
            residual = y - mean_delta
            covariance = _covariance_from_residuals(residual)
            kernel = _ou_kernel(OU_DECAY, tau)
            p["diffusion_rate"] = _positive_covariance(
                covariance / float(np.mean(kernel)))
            self.fit_diagnostics = {
                "training_transition_count": int(batch.size),
                "fixed_decay_s_inv": OU_DECAY,
                "diffusion_rate_fit": "shared finite-step residual covariance divided by OU kernel",
            }

        elif self.kind in {"M2_nonlinear_kda", "M3_history_kda"}:
            include_history = self.uses_history
            raw = _raw_features(z, history, control, tau, include_history)
            raw_scaled, p["input_center"], p["input_scale"] = _standardized(raw)
            rng = np.random.default_rng(self.seed)
            sample = raw_scaled
            if len(sample) > 256:
                sample = sample[rng.choice(len(sample), size=256, replace=False)]
            gram = sample @ sample.T
            diagonal = np.diag(gram)
            distances = np.maximum(diagonal[:, None] + diagonal[None, :] - 2.0 * gram, 0.0)
            positive = distances[np.triu_indices(len(sample), k=1)]
            positive = positive[positive > 1e-12]
            median_distance = float(np.median(positive)) if positive.size else 1.0
            gamma = 1.0 / max(median_distance, 1e-8)
            p["rff_weights"] = rng.normal(
                0.0, np.sqrt(2.0 * gamma), size=(raw_scaled.shape[1], self.n_features))
            p["rff_phase"] = rng.uniform(0.0, 2.0 * np.pi, size=self.n_features)
            raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
                raw_scaled @ p["rff_weights"] + p["rff_phase"])
            p["phi_center"] = raw_phi.mean(axis=0)
            p["phi_scale"] = np.where(raw_phi.std(axis=0) < 1e-8, 1.0,
                                      raw_phi.std(axis=0))
            phi_features = (raw_phi - p["phi_center"]) / p["phi_scale"]
            p["target_center"] = y.mean(axis=0)
            gram_features = phi_features.T @ phi_features
            system = gram_features + self.ridge * np.eye(self.n_features)
            p["mean_coef"] = np.linalg.solve(
                system, phi_features.T @ (y - p["target_center"]))
            residual = y - p["target_center"] - phi_features @ p["mean_coef"]
            p["variance_floor"] = np.maximum(
                np.mean(residual * residual, axis=0) * 1e-4, 1e-8)
            log_target = np.log(residual * residual + p["variance_floor"])
            p["logvar_center"] = log_target.mean(axis=0)
            p["logvar_coef"] = np.linalg.solve(
                system, phi_features.T @ (log_target - p["logvar_center"]))
            logvar = p["logvar_center"] + phi_features @ p["logvar_coef"]
            variance = np.maximum(np.exp(np.clip(logvar, -30.0, 20.0)),
                                  p["variance_floor"])
            standardized_residual = residual / np.sqrt(variance)
            correlation = np.corrcoef(standardized_residual, rowvar=False)
            if np.ndim(correlation) == 0:
                correlation = np.ones((1, 1), dtype=np.float64)
            correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
            correlation = 0.5 * (correlation + correlation.T)
            np.fill_diagonal(correlation, 1.0)
            correlation = 0.85 * correlation + 0.15 * np.eye(self.dimension)
            p["correlation"] = _positive_covariance(correlation)
            eigenvalues = np.linalg.eigvalsh(gram_features)
            self.fit_diagnostics = {
                "training_transition_count": int(batch.size),
                "rff_feature_count": int(self.n_features),
                "rff_gamma": float(gamma),
                "rff_median_squared_distance": median_distance,
                "rff_gram_effective_rank": float(
                    np.sum(eigenvalues > max(float(eigenvalues[-1]), 1.0) * 1e-10)),
                "state_dependent_variance": True,
                "history_features_included": include_history,
                "residual_correlation_shrinkage": 0.15,
            }
        else:
            self._fit_nondiagonal_ou(batch, p)

        self.params = p
        self.calibration_scale = 1.0
        return self


    def fit_shared_generator(self, batches: Sequence[TransitionBatch]
                             ) -> "SpectralTransitionModel":
        if self.fit_mode != "shared_generator":
            raise ValueError("fit_shared_generator requires fit_mode='shared_generator'")
        if len(batches) < 2:
            raise ValueError("a shared generator requires transitions at multiple horizons")
        horizons = [float(np.mean(batch.tau_s)) for batch in batches]
        if any(np.max(np.abs(batch.tau_s - horizon)) > 1e-8
               for batch, horizon in zip(batches, horizons)):
            raise ValueError("each shared-generator batch must have one physical horizon")
        if len(np.unique(np.round(horizons, 10))) != len(horizons):
            raise ValueError("shared-generator batches must have distinct horizons")
        if any(batch.current.shape[1] != self.dimension or batch.size < 2
               for batch in batches):
            raise ValueError("every shared-generator batch must contain 14D transitions")

        count = len(batches)
        total = sum(batch.size for batch in batches)
        weights = np.concatenate([
            np.full(batch.size, total / (count * batch.size), dtype=np.float64)
            for batch in batches
        ])
        z = np.concatenate([batch.current for batch in batches])
        delta = np.concatenate([batch.delta for batch in batches])
        history = np.concatenate([batch.history for batch in batches])
        control = np.concatenate([batch.control_path for batch in batches])
        tau = np.concatenate([batch.tau_s for batch in batches])
        p: dict[str, np.ndarray] = {}

        if self.kind == "M1_ou_kda":
            raw = control
            x, p["feature_center"], p["feature_scale"] = _weighted_standardized(
                raw, weights)
            alpha = np.exp(-OU_DECAY * tau)
            phi = _ou_phi(OU_DECAY, tau)
            generator_target = (delta + (1.0 - alpha[:, None]) * z) / phi[:, None]
            coef = _weighted_ridge_fit(x, generator_target, weights, self.ridge)
            p["mean_coef"] = coef
            correction = np.column_stack((np.ones(len(x)), x)) @ coef
            endpoint_mean = alpha[:, None] * z + phi[:, None] * correction
            normalized_residual = (z + delta - endpoint_mean) / np.sqrt(
                _ou_kernel(OU_DECAY, tau))[:, None]
            p["diffusion_rate"] = _weighted_covariance_from_residuals(
                normalized_residual, weights, shrinkage=0.10)
            self.fit_diagnostics = {
                "fit_mode": self.fit_mode,
                "training_transition_count_by_horizon": {
                    f"{horizon:g}": int(batch.size)
                    for horizon, batch in zip(horizons, batches)
                },
                "shared_horizons_s": horizons,
                "horizon_loss_weight": 1.0 / count,
                "generator_contract": "b(z,u)=-0.7*z+g(u); constant full diffusion rate",
            }

        elif self.kind == "M2_nonlinear_kda":
            raw = _raw_features(z, history, control, tau, include_history=False,
                                include_tau=False)
            raw_scaled, p["input_center"], p["input_scale"] = _weighted_standardized(
                raw, weights)
            rng = np.random.default_rng(self.seed)
            samples = []
            per_horizon = max(1, 256 // count)
            offset = 0
            for batch in batches:
                rows = raw_scaled[offset:offset + batch.size]
                offset += batch.size
                size = min(per_horizon, len(rows))
                selected = rng.choice(len(rows), size=size, replace=False)
                samples.append(rows[selected])
            sample = np.concatenate(samples)
            gram = sample @ sample.T
            diagonal = np.diag(gram)
            distances = np.maximum(
                diagonal[:, None] + diagonal[None, :] - 2.0 * gram, 0.0)
            positive = distances[np.triu_indices(len(sample), k=1)]
            positive = positive[positive > 1e-12]
            median_distance = float(np.median(positive)) if positive.size else 1.0
            gamma = 1.0 / max(median_distance, 1e-8)
            p["rff_weights"] = rng.normal(
                0.0, np.sqrt(2.0 * gamma), size=(raw_scaled.shape[1], self.n_features))
            p["rff_phase"] = rng.uniform(0.0, 2.0 * np.pi, size=self.n_features)
            raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
                raw_scaled @ p["rff_weights"] + p["rff_phase"])
            p["phi_center"] = np.sum(raw_phi * (weights / weights.sum())[:, None], axis=0)
            phi_variance = np.sum(
                (raw_phi - p["phi_center"]) ** 2
                * (weights / weights.sum())[:, None], axis=0)
            p["phi_scale"] = np.where(np.sqrt(phi_variance) < 1e-8, 1.0,
                                      np.sqrt(phi_variance))
            features = (raw_phi - p["phi_center"]) / p["phi_scale"]
            alpha = np.exp(-OU_DECAY * tau)
            phi = _ou_phi(OU_DECAY, tau)
            generator_target = (delta + (1.0 - alpha[:, None]) * z) / phi[:, None]
            p["target_center"] = np.sum(
                generator_target * (weights / weights.sum())[:, None], axis=0)
            gram_features = (features.T * weights) @ features
            system = gram_features + self.ridge * np.eye(self.n_features)
            p["mean_coef"] = np.linalg.solve(
                system, (features.T * weights) @ (generator_target - p["target_center"]))
            correction = p["target_center"] + features @ p["mean_coef"]
            endpoint_mean = alpha[:, None] * z + phi[:, None] * correction
            normalized_residual = (z + delta - endpoint_mean) / np.sqrt(
                _ou_kernel(OU_DECAY, tau))[:, None]
            p["variance_floor"] = np.maximum(
                np.sum(normalized_residual**2 * (weights / weights.sum())[:, None],
                       axis=0) * 1e-4, 1e-8)
            log_target = np.log(normalized_residual**2 + p["variance_floor"])
            normalized_weights = weights / weights.sum()
            p["logvar_center"] = np.sum(
                log_target * normalized_weights[:, None], axis=0)
            p["logvar_coef"] = np.linalg.solve(
                system, (features.T * weights)
                @ (log_target - p["logvar_center"]))
            variance_rate = np.maximum(
                np.exp(np.clip(p["logvar_center"] + features @ p["logvar_coef"],
                               -30.0, 20.0)),
                p["variance_floor"])
            standardized_residual = normalized_residual / np.sqrt(variance_rate)
            standardized_center = np.sum(
                standardized_residual * normalized_weights[:, None], axis=0)
            centered = standardized_residual - standardized_center
            covariance = (centered.T * normalized_weights) @ centered
            std = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
            correlation = covariance / np.outer(std, std)
            correlation = 0.85 * correlation + 0.15 * np.eye(self.dimension)
            p["correlation"] = _positive_covariance(correlation)
            self.fit_diagnostics = {
                "fit_mode": self.fit_mode,
                "training_transition_count_by_horizon": {
                    f"{horizon:g}": int(batch.size)
                    for horizon, batch in zip(horizons, batches)
                },
                "shared_horizons_s": horizons,
                "horizon_loss_weight": 1.0 / count,
                "rff_feature_count": int(self.n_features),
                "rff_gamma": gamma,
                "state_dependent_diffusion_rate": True,
                "horizon_feature_included": False,
                "history_features_included": False,
                "residual_correlation_shrinkage": 0.15,
                "generator_contract": "b(z,u)=-0.7*z+g_theta(z,u), D=D_theta(z,u)",
            }
        else:
            self._fit_shared_nondiagonal_ou(batches, weights, p)

        self.params = p
        self.calibration_scale = 1.0
        return self

    def _fit_shared_nondiagonal_ou(
        self, batches: Sequence[TransitionBatch], weights: np.ndarray,
        params: dict[str, np.ndarray],
    ) -> None:
        z = np.concatenate([batch.current for batch in batches])
        delta = np.concatenate([batch.delta for batch in batches])
        tau = np.concatenate([batch.tau_s for batch in batches])
        control = np.concatenate([
            batch.control_path.mean(axis=1, keepdims=True) for batch in batches
        ])
        raw = np.column_stack((z, control))
        x, params["feature_center"], params["feature_scale"] = _weighted_standardized(
            raw, weights)
        coef = _weighted_ridge_fit(x, delta / tau[:, None], weights, self.ridge)
        physical = coef[1:] / params["feature_scale"][:, None]
        intercept = coef[0] - params["feature_center"] @ physical
        a = physical[:self.dimension].T
        control_coef = physical[self.dimension:, :].reshape(self.dimension)
        spectral_abscissa = float(np.max(np.linalg.eigvals(a).real))
        stability_shift = max(0.0, spectral_abscissa + 0.03)
        a = a - stability_shift * np.eye(self.dimension)
        params["A"] = a
        params["drift_intercept"] = intercept
        params["control_coef"] = control_coef
        rates = []
        for batch in batches:
            h = float(np.mean(batch.tau_s))
            u = batch.control_path.mean(axis=1, keepdims=True)
            mean = self._ou_mean_raw(batch.current, u, h, params)
            residual = batch.current + batch.delta - mean
            finite_cov = _covariance_from_residuals(residual)
            rates.append(_recover_ou_diffusion_rate(a, finite_cov, h))
        params["diffusion_rate"] = _positive_covariance(
            np.mean(rates, axis=0))
        self.fit_diagnostics = {
            "fit_mode": self.fit_mode,
            "training_transition_count_by_horizon": {
                f"{float(np.mean(batch.tau_s)):g}": int(batch.size)
                for batch in batches
            },
            "shared_horizons_s": [float(np.mean(batch.tau_s)) for batch in batches],
            "horizon_loss_weight": 1.0 / len(batches),
            "generator_fit": "equal-horizon weighted ridge regression of delta/dt",
            "pre_stabilization_spectral_abscissa_s_inv": spectral_abscissa,
            "stability_shift_s_inv": stability_shift,
            "post_stabilization_spectral_abscissa_s_inv": float(
                np.max(np.linalg.eigvals(a).real)),
            "off_diagonal_frobenius_norm": float(
                np.linalg.norm(a - np.diag(np.diag(a)))),
            "diffusion_rate_estimator": (
                "equal-horizon mean of exact finite-step OU covariance inversions"
            ),
            "generator_contract": "b(z,u)=intercept+A*z+B*u; full constant diffusion",
        }
    def _fit_nondiagonal_ou(self, batch: TransitionBatch,
                            p: dict[str, np.ndarray]) -> None:
        z = np.asarray(batch.current, dtype=np.float64)
        u = np.asarray(batch.control_path, dtype=np.float64).mean(axis=1, keepdims=True)
        tau = np.asarray(batch.tau_s, dtype=np.float64)
        if np.max(tau) - np.min(tau) > 1e-8:
            raise ValueError("linear OU fit requires a fixed native step per checkpoint")
        h = float(np.mean(tau))
        raw = np.column_stack((z, u))
        x, p["feature_center"], p["feature_scale"] = _standardized(raw)
        # Fit average continuous drift; state and scalar-control terms are retained.
        drift_target = np.asarray(batch.delta, dtype=np.float64) / h
        coef = _ridge_fit(x, drift_target, self.ridge)
        physical_coef = coef[1:] / p["feature_scale"][:, None]
        intercept = coef[0] - p["feature_center"] @ physical_coef
        a = physical_coef[:self.dimension].T
        b = physical_coef[self.dimension:, :].reshape(self.dimension)
        eigenvalues = np.linalg.eigvals(a)
        spectral_abscissa = float(np.max(eigenvalues.real))
        stability_shift = max(0.0, spectral_abscissa + 0.03)
        a = a - stability_shift * np.eye(self.dimension)
        p["A"] = a
        p["drift_intercept"] = intercept
        p["control_coef"] = b
        means = self._ou_mean_raw(z, u, h, p)
        residual = np.asarray(batch.delta, dtype=np.float64) - (means - z)
        finite_step_covariance = _covariance_from_residuals(residual)
        covariance_rate = _recover_ou_diffusion_rate(a, finite_step_covariance, h)
        p["diffusion_rate"] = covariance_rate
        self.fit_diagnostics = {
            "training_transition_count": int(batch.size),
            "generator_fit": "ridge regression of delta/dt on [state, mean(control)]",
            "pre_stabilization_spectral_abscissa_s_inv": spectral_abscissa,
            "stability_shift_s_inv": stability_shift,
            "post_stabilization_spectral_abscissa_s_inv": float(
                np.max(np.linalg.eigvals(a).real)),
            "off_diagonal_frobenius_norm": float(
                np.linalg.norm(a - np.diag(np.diag(a)))),
            "diffusion_rate_estimator": (
                "finite-step covariance inverted through the exact OU Lyapunov integral; "
                "PSD projection"
            ),
        }

    @staticmethod
    def _ou_mean_raw(state: np.ndarray, control: np.ndarray, dt: float,
                     params: Mapping[str, np.ndarray]) -> np.ndarray:
        a = np.asarray(params["A"])
        b = np.asarray(params["drift_intercept"])
        beta = np.asarray(params["control_coef"])
        state = np.asarray(state, dtype=np.float64)
        control = np.asarray(control, dtype=np.float64).reshape(-1, 1)
        dim = state.shape[1]
        augmented = np.zeros((dim + 2, dim + 2), dtype=np.float64)
        augmented[:dim, :dim] = a
        augmented[:dim, dim] = b
        augmented[:dim, dim + 1] = beta
        transition = expm(augmented * dt)
        return (state @ transition[:dim, :dim].T
                + transition[:dim, dim][None, :]
                + control * transition[:dim, dim + 1][None, :])

    def _rff_features(self, current: np.ndarray, history: np.ndarray,
                      control_path: np.ndarray, tau_s: np.ndarray) -> np.ndarray:
        p = self.params
        raw = _raw_features(
            current, history, control_path, tau_s, self.uses_history,
            include_tau=self.fit_mode == "finite_h")
        scaled = (raw - p["input_center"]) / p["input_scale"]
        raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
            scaled @ p["rff_weights"] + p["rff_phase"])
        return (raw_phi - p["phi_center"]) / p["phi_scale"]

    def predict_arrays(self, current: np.ndarray, history: np.ndarray,
                       control_path: np.ndarray, tau_s: np.ndarray,
                       *, apply_calibration: bool = True) -> dict[str, np.ndarray]:
        z = np.asarray(current, dtype=np.float64)
        hist = np.asarray(history, dtype=np.float64)
        control = np.asarray(control_path, dtype=np.float64)
        tau = np.asarray(tau_s, dtype=np.float64).reshape(-1)
        if z.ndim != 2 or z.shape[1] != self.dimension:
            raise ValueError("current state must be (batch, 14)")
        if control.shape[0] != len(z) or tau.shape != (len(z),):
            raise ValueError("control paths and horizons must align with current state")
        p = self.params
        if self.kind == "M0_affine_gaussian":
            raw = np.column_stack((z, control, tau))
            x = (raw - p["feature_center"]) / p["feature_scale"]
            features = np.column_stack((np.ones(len(x)), x))
            delta = features @ p["mean_coef"]
            covariance = np.broadcast_to(p["covariance"],
                                         (len(z), self.dimension, self.dimension)).copy()
            generator = delta / tau[:, None]
            rate = covariance / tau[:, None, None]
            mean = z + delta

        elif self.kind == "M1_ou_kda":
            raw = (control if self.fit_mode == "shared_generator"
                   else np.column_stack((control, tau)))
            x = (raw - p["feature_center"]) / p["feature_scale"]
            features = np.column_stack((np.ones(len(x)), x))
            correction = features @ p["mean_coef"]
            alpha = np.exp(-OU_DECAY * tau)
            phi = _ou_phi(OU_DECAY, tau)
            mean = alpha[:, None] * z + phi[:, None] * correction
            delta = mean - z
            kernel = _ou_kernel(OU_DECAY, tau)
            rate = np.broadcast_to(p["diffusion_rate"],
                                   (len(z), self.dimension, self.dimension)).copy()
            covariance = rate * kernel[:, None, None]
            generator = -OU_DECAY * z + correction

        elif self.kind in {"M2_nonlinear_kda", "M3_history_kda"}:
            phi_features = self._rff_features(z, hist, control, tau)
            logvar = p["logvar_center"] + phi_features @ p["logvar_coef"]
            variance = np.maximum(np.exp(np.clip(logvar, -30.0, 20.0)),
                                  p["variance_floor"])
            alpha = np.exp(-OU_DECAY * tau)
            phi = _ou_phi(OU_DECAY, tau)
            kernel = _ou_kernel(OU_DECAY, tau)
            if self.fit_mode == "shared_generator":
                correction = p["target_center"] + phi_features @ p["mean_coef"]
                mean = alpha[:, None] * z + phi[:, None] * correction
                delta = mean - z
                generator = -OU_DECAY * z + correction
                rate = (p["correlation"][None, :, :]
                        * np.sqrt(variance[:, :, None] * variance[:, None, :]))
                covariance = rate * kernel[:, None, None]
            else:
                delta = p["target_center"] + phi_features @ p["mean_coef"]
                covariance = (p["correlation"][None, :, :]
                              * np.sqrt(variance[:, :, None] * variance[:, None, :]))
                mean = z + delta
                correction = (mean - alpha[:, None] * z) / phi[:, None]
                generator = -OU_DECAY * z + correction
                rate = covariance / kernel[:, None, None]

        else:
            u = control.mean(axis=1, keepdims=True)
            mean = self._ou_mean_raw(z, u, float(np.mean(tau)), p)
            delta = mean - z
            covariance_rate = p["diffusion_rate"]
            covariance = np.empty((len(z), self.dimension, self.dimension), dtype=np.float64)
            for h in np.unique(tau):
                selected = tau == h
                covariance[selected] = _ou_covariance(p["A"], covariance_rate, float(h))
            rate = np.broadcast_to(covariance_rate,
                                   (len(z), self.dimension, self.dimension)).copy()
            generator = np.zeros_like(z)
            for i in range(len(z)):
                generator[i] = (p["drift_intercept"] + p["A"] @ z[i]
                                + p["control_coef"] * u[i, 0])

        if apply_calibration:
            covariance = covariance * self.calibration_scale
            rate = rate * self.calibration_scale
        covariance = np.stack([_positive_covariance(item) for item in covariance])
        rate = np.stack([_positive_covariance(item) for item in rate])
        return {
            "mean": mean,
            "delta_mean": delta,
            "covariance": covariance,
            "generator_drift": generator,
            "diffusion_rate": rate,
        }

    def predict(self, batch: TransitionBatch,
                *, apply_calibration: bool = True) -> dict[str, np.ndarray]:
        return self.predict_arrays(batch.current, batch.history, batch.control_path,
                                   batch.tau_s, apply_calibration=apply_calibration)

    def calibrate(self, batch: TransitionBatch) -> dict[str, Any]:
        return self.calibrate_batches([batch])

    def calibrate_batches(self, batches: Sequence[TransitionBatch]) -> dict[str, Any]:
        if not batches:
            raise ValueError("calibration requires at least one held-out batch")
        scales = {}
        mahalanobis_means = {}
        transition_count = 0
        for batch in batches:
            prediction = self.predict(batch, apply_calibration=False)
            residual = batch.current + batch.delta - prediction["mean"]
            solved = np.linalg.solve(prediction["covariance"], residual[..., None])[..., 0]
            mahalanobis = np.einsum("ni,ni->n", residual, solved)
            horizon = float(np.mean(batch.tau_s))
            key = f"{horizon:g}"
            scales[key] = float(np.mean(mahalanobis) / self.dimension)
            mahalanobis_means[key] = float(np.mean(mahalanobis))
            transition_count += int(batch.size)
        self.calibration_scale = float(np.clip(np.mean(list(scales.values())), 1e-3, 1e3))
        return {
            "calibration_transition_count": transition_count,
            "calibration_transition_count_by_horizon": {
                f"{float(np.mean(batch.tau_s)):g}": int(batch.size)
                for batch in batches
            },
            "covariance_scale": self.calibration_scale,
            "covariance_scale_by_horizon": scales,
            "mean_mahalanobis_before": float(
                np.mean(list(mahalanobis_means.values()))),
            "mean_mahalanobis_before_by_horizon": mahalanobis_means,
            "expected_mahalanobis": float(self.dimension),
            "calibration_source": "independent raw-time calibration block(s) only",
        }

    def draw(self, current: np.ndarray, history: np.ndarray,
             control_path: np.ndarray, tau_s: np.ndarray, count: int,
             rng: np.random.Generator) -> np.ndarray:
        pred = self.predict_arrays(current, history, control_path, tau_s)
        n, d = pred["mean"].shape
        if count < 1:
            raise ValueError("draw count must be positive")
        repeated_state = np.repeat(np.asarray(current), count, axis=0)
        repeated_tau = np.repeat(np.asarray(tau_s).reshape(-1), count)
        noise = rng.standard_normal((n * count, d))
        if self.is_kda:
            repeated_pred = {
                key: np.repeat(pred[key], count, axis=0)
                for key in ("generator_drift", "diffusion_rate")
            }
            factor = _stable_cholesky(repeated_pred["diffusion_rate"])
            kda = SpectralStochasticKDA([OU_DECAY] * d, max_dense_dim=64)
            output = kda(
                torch.as_tensor(repeated_state, dtype=torch.float64),
                torch.as_tensor(repeated_tau, dtype=torch.float64),
                drift=torch.as_tensor(repeated_pred["generator_drift"], dtype=torch.float64),
                factor=torch.as_tensor(factor, dtype=torch.float64),
                diag_std=torch.zeros((n * count, d), dtype=torch.float64),
                sample=True,
                noise=torch.as_tensor(noise, dtype=torch.float64),
            )
            return output["z_next"].detach().cpu().numpy().reshape(n, count, d)
        roots = _stable_cholesky(pred["covariance"])
        innovations = np.einsum("nij,ncj->nci", roots,
                                noise.reshape(n, count, d))
        return (pred["mean"][:, None, :] + innovations)

    def checkpoint_arrays(self) -> dict[str, np.ndarray]:
        arrays = {key: np.asarray(value) for key, value in (self.params or {}).items()}
        arrays["calibration_scale"] = np.asarray(self.calibration_scale, dtype=np.float64)
        return arrays

    @classmethod
    def from_checkpoint(cls, kind: str, seed: int, n_features: int, ridge: float,
                        arrays: Mapping[str, np.ndarray],
                        diagnostics: Mapping[str, Any] | None = None,
                        fit_mode: str = "finite_h") -> "SpectralTransitionModel":
        model = cls(kind=kind, seed=int(seed), n_features=int(n_features),
                    ridge=float(ridge), fit_mode=fit_mode)
        model.calibration_scale = float(np.asarray(arrays["calibration_scale"]).item())
        model.params = {key: np.asarray(value).copy() for key, value in arrays.items()
                        if key != "calibration_scale"}
        model.fit_diagnostics = dict(diagnostics or {})
        return model


def _ou_covariance(a: np.ndarray, q: np.ndarray, dt: float) -> np.ndarray:
    dim = len(a)
    block = np.zeros((2 * dim, 2 * dim), dtype=np.float64)
    block[:dim, :dim] = a
    block[:dim, dim:] = q
    block[dim:, dim:] = -a.T
    exponential = expm(block * dt)
    phi = exponential[:dim, :dim]
    covariance = exponential[:dim, dim:] @ phi.T
    return _positive_covariance(covariance)


def _recover_ou_diffusion_rate(a: np.ndarray, finite_step_covariance: np.ndarray,
                               dt: float) -> np.ndarray:
    """Invert the finite-step OU covariance integral, then enforce PSD."""
    generator = np.asarray(a, dtype=np.float64)
    covariance = np.asarray(finite_step_covariance, dtype=np.float64)
    transition = expm(generator * float(dt))
    source = -(generator @ covariance + covariance @ generator.T)
    source = 0.5 * (source + source.T)
    rate = solve_discrete_lyapunov(transition, source)
    return _positive_covariance(rate)


def fit_calibration_scale(
    model: SpectralTransitionModel,
    batch: TransitionBatch | Sequence[TransitionBatch],
) -> dict[str, Any]:
    if isinstance(batch, TransitionBatch):
        return model.calibrate(batch)
    return model.calibrate_batches(batch)


def score_transitions(model: SpectralTransitionModel, batch: TransitionBatch,
                      *, draws: int, seed: int) -> dict[str, np.ndarray]:
    prediction = model.predict(batch)
    target = batch.current + batch.delta
    residual = target - prediction["mean"]
    sign, logdet = np.linalg.slogdet(prediction["covariance"])
    if np.any(sign <= 0):
        raise RuntimeError("predicted conditional covariance is not positive definite")
    solved = np.linalg.solve(prediction["covariance"], residual[..., None])[..., 0]
    mahalanobis = np.einsum("ni,ni->n", residual, solved)
    nll = 0.5 * (model.dimension * np.log(2.0 * np.pi) + logdet + mahalanobis)
    expected = np.full(len(target), model.dimension, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = model.draw(batch.current, batch.history, batch.control_path,
                         batch.tau_s, draws, rng)
    first = np.linalg.norm(samples - target[:, None, :], axis=2).mean(axis=1)
    second_samples = model.draw(batch.current, batch.history, batch.control_path,
                                batch.tau_s, draws, rng)
    pair = np.linalg.norm(samples - second_samples, axis=2).mean(axis=1)
    energy = first - 0.5 * pair
    return {
        "nll": nll,
        "energy_score": energy,
        "conditional_mean_error": np.linalg.norm(residual, axis=1),
        "mahalanobis_squared": mahalanobis,
        "trial_ids": np.asarray(batch.trial_ids, dtype=np.int64),
        "expected_dimension": expected,
    }


def _group_block_means(values: np.ndarray, subjects: np.ndarray,
                       trials: np.ndarray) -> dict[str, dict[int, float]]:
    grouped: dict[str, dict[int, list[float]]] = {}
    for value, subject, trial in zip(values, subjects, trials):
        grouped.setdefault(str(subject), {}).setdefault(int(trial), []).append(float(value))
    return {subject: {trial: float(np.mean(items)) for trial, items in by_trial.items()}
            for subject, by_trial in grouped.items()}


def hierarchical_block_summary(values: Sequence[float], subjects: Sequence[str],
                               trials: Sequence[int], *, draws: int = 500,
                               seed: int = 42) -> dict[str, Any]:
    values_array = np.asarray(values, dtype=np.float64)
    subject_array = np.asarray(subjects, dtype=str)
    trial_array = np.asarray(trials, dtype=np.int64)
    if values_array.ndim != 1 or not len(values_array):
        return {"mean": None, "ci95": None, "animal_count": 0, "trial_block_count": 0}
    grouped = _group_block_means(values_array, subject_array, trial_array)
    animal_means = [float(np.mean(list(by_trial.values()))) for by_trial in grouped.values()]
    point = float(np.mean(animal_means))
    rng = np.random.default_rng(seed)
    animals = sorted(grouped)
    bootstrap = np.empty(draws, dtype=np.float64)
    for b in range(draws):
        selected_animals = rng.choice(animals, size=len(animals), replace=True)
        selected_means = []
        for subject in selected_animals:
            by_trial = grouped[str(subject)]
            trial_keys = np.asarray(sorted(by_trial), dtype=np.int64)
            sampled_trials = rng.choice(trial_keys, size=len(trial_keys), replace=True)
            selected_means.append(float(np.mean([by_trial[int(trial)] for trial in sampled_trials])))
        bootstrap[b] = float(np.mean(selected_means))
    return {
        "mean": point,
        "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "animal_count": len(grouped),
        "trial_block_count": int(sum(len(group) for group in grouped.values())),
        "bootstrap_draws": int(draws),
        "bootstrap_unit": "animals, then whole trial blocks within sampled animal",
    }


def _trial_bootstrap(values_by_context: np.ndarray, trial_ids: np.ndarray,
                     *, draws: int, seed: int) -> list[float] | None:
    context_values = np.asarray(values_by_context, dtype=np.float64)
    labels = np.asarray(trial_ids, dtype=np.int64)
    groups = [context_values[labels == trial].mean(axis=0)
              for trial in np.unique(labels) if np.any(labels == trial)]
    if not groups:
        return None
    group_values = np.asarray(groups, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        indices = rng.integers(0, len(group_values), size=len(group_values))
        sampled[i] = float(np.mean(group_values[indices]))
    return np.quantile(sampled, [0.025, 0.975]).tolist()


def _observable_matrix(states: np.ndarray, dimension: int) -> tuple[list[str], np.ndarray, list[str]]:
    values = np.asarray(states, dtype=np.float64)
    names: list[str] = []
    families: list[str] = []
    columns: list[np.ndarray] = []
    for i in range(dimension):
        names.append(f"s_{i}")
        families.append("s_i")
        columns.append(values[:, i])
    for i in range(dimension):
        for j in range(i, dimension):
            names.append(f"s_{i}*s_{j}")
            families.append("s_i*s_j")
            columns.append(values[:, i] * values[:, j])
    for i in range(dimension):
        names.append(f"sin(s_{i})")
        families.append("sin(s_i)")
        columns.append(np.sin(values[:, i]))
    names.append(f"exp(-||s||^2/{dimension})")
    families.append("exp(-||s||^2/c)")
    columns.append(np.exp(-np.sum(values * values, axis=1) / dimension))
    return names, np.column_stack(columns), families


def _noise_at_level(base_noise: np.ndarray, levels: int, horizon_s: float,
                    *, kda: bool) -> np.ndarray:
    reference_steps = base_noise.shape[2]
    if reference_steps % levels:
        raise ValueError("refinement level must divide the reference grid")
    group = reference_steps // levels
    blocks = base_noise.reshape(base_noise.shape[0], base_noise.shape[1], levels,
                                group, base_noise.shape[-1])
    if not kda:
        return blocks.sum(axis=3) / np.sqrt(group)
    fine_dt = horizon_s / reference_steps
    fine_kernel = _ou_kernel(OU_DECAY, fine_dt)
    coarse_kernel = _ou_kernel(OU_DECAY, horizon_s / levels)
    offsets = np.arange(group - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-OU_DECAY * offsets * fine_dt)
    integrated = np.sum(blocks * weights[None, None, None, :, None], axis=3)
    return integrated * np.sqrt(fine_kernel / coarse_kernel)


def _slice_control_path(path: np.ndarray, start: float, stop: float) -> np.ndarray:
    source_x = np.linspace(0.0, 1.0, path.shape[1])
    target_x = np.linspace(start, stop, path.shape[1])
    return np.stack([np.interp(target_x, source_x, row) for row in path])


def _simulate_scale_level(model: SpectralTransitionModel, initial: np.ndarray,
                          history: np.ndarray, controls: np.ndarray, horizon_s: float,
                          level: int, base_noise: np.ndarray) -> np.ndarray:
    n_initial, n_paths, reference_steps, dimension = base_noise.shape
    if reference_steps % level:
        raise ValueError("scale level must divide reference noise grid")
    dt = horizon_s / level
    z = np.repeat(initial, n_paths, axis=0).copy()
    hist = np.repeat(history, n_paths, axis=0).copy()
    control = np.repeat(controls, n_paths, axis=0)
    step_noise = _noise_at_level(base_noise, level, horizon_s, kda=model.is_kda)
    step_noise = step_noise.reshape(level, n_initial * n_paths, dimension)
    if model.is_kda:
        kda = SpectralStochasticKDA([OU_DECAY] * dimension, max_dense_dim=64)
    for step in range(level):
        tau = np.full(len(z), horizon_s, dtype=np.float64)
        if model.kind == "OU_nondiagonal_A":
            local_control = _slice_control_path(control,
                                                step / level, (step + 1) / level)
            prediction = model.predict_arrays(z, hist, local_control,
                                              np.full(len(z), dt))
            roots = _stable_cholesky(prediction["covariance"])
            z = prediction["mean"] + np.einsum(
                "nij,nj->ni", roots, step_noise[step])
        elif model.is_kda:
            # The learned fields are horizon-conditioned; dt refines only KDA integration.
            local_control = _slice_control_path(control,
                                                step / level, (step + 1) / level)
            prediction = model.predict_arrays(z, hist, local_control, tau)
            factor = _stable_cholesky(prediction["diffusion_rate"])
            output = kda(
                torch.as_tensor(z, dtype=torch.float64),
                torch.full((len(z),), dt, dtype=torch.float64),
                drift=torch.as_tensor(prediction["generator_drift"], dtype=torch.float64),
                factor=torch.as_tensor(factor, dtype=torch.float64),
                diag_std=torch.zeros((len(z), dimension), dtype=torch.float64),
                sample=True,
                noise=torch.as_tensor(step_noise[step], dtype=torch.float64),
            )
            z = output["z_next"].detach().cpu().numpy()
        else:
            local_control = _slice_control_path(control,
                                                step / level, (step + 1) / level)
            prediction = model.predict_arrays(z, hist, local_control, tau)
            drift = prediction["delta_mean"] / horizon_s
            rate = prediction["covariance"] / horizon_s
            roots = _stable_cholesky(rate)
            z = z + drift * dt + np.sqrt(dt) * np.einsum(
                "nij,nj->ni", roots, step_noise[step])
    return z.reshape(n_initial, n_paths, dimension)


def scale_consistency_report(model: SpectralTransitionModel, batch: TransitionBatch,
                             horizon_s: float,
                             *, seed: int, initial_count: int = 8,
                             path_count: int = 64, reference_steps: int = 32,
                             bootstrap_draws: int = 200) -> dict[str, Any]:
    if reference_steps != 32:
        if reference_steps < 8 or reference_steps & (reference_steps - 1):
            raise ValueError("reference grid must be a power of two >=8")
    levels = sorted({level for level in (1, 2, 4, 8, 16, reference_steps)
                     if level <= reference_steps and reference_steps % level == 0})
    candidate = np.arange(batch.size)
    selected = np.unique(np.linspace(0, len(candidate) - 1,
                                    min(initial_count, len(candidate))).round().astype(int))
    current = batch.current[selected]
    history = batch.history[selected]
    control = batch.control_path[selected]
    trial_ids = np.asarray(batch.trial_ids[selected], dtype=np.int64)
    if len(current) == 0:
        raise ValueError("scale audit requires held-out initial states")

    common_rng = np.random.default_rng(seed)
    common_noise = common_rng.standard_normal(
        (len(current), path_count, reference_steps, model.dimension))
    reference_seed = seed + 1009 * len(levels)
    reference_rng = np.random.default_rng(reference_seed)
    reference_noise = reference_rng.standard_normal(
        (len(current), path_count, reference_steps, model.dimension))
    level_states: dict[int, np.ndarray] = {}
    for level in levels:
        noise = reference_noise if level == reference_steps else common_noise
        level_states[level] = _simulate_scale_level(
            model, current, history, control, horizon_s, level, noise)
    reference = level_states[reference_steps]
    names, reference_values, families = _observable_matrix(
        reference.reshape(-1, model.dimension), model.dimension)
    reference_mean = reference_values.mean(axis=0)
    reference_se = reference_values.std(axis=0, ddof=1) / np.sqrt(len(reference_values))
    reference_paths = reference_values.reshape(len(current), path_count, -1)

    records: dict[str, Any] = {}
    family_values: dict[str, list[tuple[float, float]]] = {}
    for level in levels:
        states = level_states[level]
        _, values, _ = _observable_matrix(states.reshape(-1, model.dimension), model.dimension)
        means = values.mean(axis=0)
        mc_se = values.std(axis=0, ddof=1) / np.sqrt(len(values))
        normalized = (means - reference_mean) / np.sqrt(mc_se * mc_se + reference_se * reference_se + 1e-20)
        obs = {}
        level_paths = values.reshape(len(current), path_count, -1)
        by_context = level_paths.mean(axis=1)
        for j, name in enumerate(names):
            family = families[j]
            error = float(means[j] - reference_mean[j])
            family_values.setdefault(family, []).append(
                (horizon_s / level, abs(error)))
            trial_block_values = {}
            for trial in np.unique(trial_ids):
                selected_contexts = trial_ids == trial
                level_samples = level_paths[selected_contexts, :, j].reshape(-1)
                reference_samples = reference_paths[selected_contexts, :, j].reshape(-1)
                block_estimate = float(np.mean(level_samples))
                block_reference = float(np.mean(reference_samples))
                block_se = float(np.std(level_samples, ddof=1) / np.sqrt(len(level_samples)))
                reference_block_se = float(
                    np.std(reference_samples, ddof=1) / np.sqrt(len(reference_samples)))
                trial_block_values[str(int(trial))] = {
                    "estimate": block_estimate,
                    "reference_estimate": block_reference,
                    "absolute_error": abs(block_estimate - block_reference),
                    "normalized_error": float(
                        (block_estimate - block_reference)
                        / np.sqrt(block_se * block_se + reference_block_se * reference_block_se
                                  + 1e-20)),
                }
            obs[name] = {
                "estimate": float(means[j]),
                "mc_se_conditional_on_held_out_contexts": float(mc_se[j]),
                "reference_estimate": float(reference_mean[j]),
                "reference_mc_se": float(reference_se[j]),
                "error_vs_independent_fine_reference": error,
                "normalized_error": float(normalized[j]),
                "trial_block_values": trial_block_values,
                "trial_block_ci95": _trial_bootstrap(
                    by_context[:, j], trial_ids, draws=bootstrap_draws,
                    seed=seed + 17 * j + level),
            }
        summary = {}
        for family in sorted(set(families)):
            indices = [i for i, item in enumerate(families) if item == family]
            summary[family] = {
                "observable_count": len(indices),
                "mean_absolute_normalized_error": float(np.mean(np.abs(normalized[indices]))),
                "maximum_absolute_normalized_error": float(np.max(np.abs(normalized[indices]))),
                "mean_absolute_error": float(np.mean(np.abs(means[indices] - reference_mean[indices]))),
            }
        records[str(level)] = {
            "step_s": horizon_s / level,
            "path_count_per_initial_state": int(path_count),
            "initial_context_count": int(len(current)),
            "control_path_shared_across_refinements": True,
            "common_random_numbers_from_reference_grid": level != reference_steps,
            "family_summary": summary,
            "observables": obs,
        }

    trend = {}
    for family, pairs in family_values.items():
        coarse = [(dt, err) for dt, err in pairs if dt > horizon_s / reference_steps]
        if len(coarse) >= 2:
            x = np.log([item[0] for item in coarse])
            y = np.log(np.maximum([item[1] for item in coarse], 1e-15))
            slope = float(np.polyfit(x, y, 1)[0])
        else:
            slope = None
        trend[family] = {
            "empirical_log_error_vs_log_step_slope": slope,
            "interpretation": "descriptive; compare against paired MC error before claiming convergence",
        }
    return {
        "model": model.kind,
        "horizon_s": float(horizon_s),
        "fixed_test_functions": ["s_i", "s_i*s_j for i<=j", "sin(s_i)",
                                  "exp(-||s||^2/c) with c=14"],
        "reference": {
            "kind": "independent fine-grid simulation from held-out test initial states",
            "grid_steps": int(reference_steps),
            "independent_random_seed": int(seed + 1009 * len(levels)),
            "history_context": "fixed observed test history over this forecast horizon",
            "control_path": "same held-out 5-knot path at every refinement level",
        },
        "levels": records,
        "refinement_trends": trend,
        "trial_bootstrap_unit": "whole test trial blocks; confidence intervals per observable",
        "monte_carlo_se_scope": "conditional on selected held-out test initial states",
    }


def _acf_profile(sequence: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(sequence, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    scale = x.std(axis=0, keepdims=True)
    scale[scale < 1e-12] = 1.0
    x = x / scale
    return np.stack([np.mean(x[:len(x) - lag] * x[lag:], axis=0)
                     for lag in range(max_lag + 1)])


def free_run_report(model: SpectralTransitionModel,
                    test_segment: Mapping[str, Any], *, lag_frames: int,
                    horizon_s: float, history_count: int, control_knots: int,
                    seed: int, path_count: int = 24,
                    rollout_steps: int = 10,
                    train_lag_covariances: Mapping[str, Any] | None = None) -> dict[str, Any]:
    z = np.asarray(test_segment["z"], dtype=np.float64)
    stimulus = np.asarray(test_segment["stimulus"], dtype=np.float64)
    trials = np.asarray(test_segment["trial_intervals"], dtype=np.int64).reshape(-1, 2)
    width = int(np.asarray(test_segment["embed_width_frames"]).item())
    dt_s = float(np.asarray(test_segment["dt_s"]).item())
    actual_horizon_s = float(lag_frames * dt_s)
    # Assign each projected row by the raw timestamp at its TDE right edge.
    # Past frames may precede the interval; transitions and C5 pairs may not.
    label = np.full(len(z), -1, dtype=np.int64)
    for trial, (lo, hi) in enumerate(trials):
        occurrence_lo = max(int(lo) - width + 1, 0)
        occurrence_hi = min(int(hi) - width + 1, len(z))
        if occurrence_hi > occurrence_lo:
            label[occurrence_lo:occurrence_hi] = trial
    candidates_by_trial: dict[int, list[tuple[int, int, int]]] = {}
    for trial in np.unique(label):
        if trial < 0:
            continue
        eligible = np.flatnonzero(label == trial)
        eligible = eligible[eligible >= history_count * lag_frames]
        trial_candidates = []
        for index in eligible:
            available = 0
            while available < rollout_steps:
                target_index = int(index + (available + 1) * lag_frames)
                if target_index >= len(z) or label[target_index] != trial:
                    break
                available += 1
            if available >= 2:
                trial_candidates.append((int(trial), int(index), int(available)))
        if trial_candidates:
            candidates_by_trial[int(trial)] = trial_candidates
    requested_rollout_steps = int(rollout_steps)
    excluded_trial_blocks = []
    if not candidates_by_trial:
        for trial_id in range(len(trials)):
            status = (
                "no_projected_occurrences"
                if not np.any(label == trial_id)
                else "insufficient_within_trial_test_sequence")
            excluded_trial_blocks.append({"trial_id": trial_id, "status": status})
        return {
            "status": "insufficient_within_trial_test_sequence",
            "lag_frames": int(lag_frames),
            "rollout_steps": 0,
            "requested_rollout_steps": requested_rollout_steps,
            "trial_interval_count": len(trials),
            "excluded_trial_blocks": excluded_trial_blocks,
            "occurrence_interval_semantics": (
                "assigned by TDE right-edge timestamp; observed initial history "
                "may precede the interval, but targets remain inside it"),
        }
    rollout_steps = min(
        requested_rollout_steps,
        max(item[2] for group in candidates_by_trial.values() for item in group),
    )
    starts = []
    for trial_id in range(len(trials)):
        trial_candidates = candidates_by_trial.get(trial_id, [])
        eligible = [item for item in trial_candidates if item[2] >= rollout_steps]
        if eligible:
            starts.append(eligible[len(eligible) // 2][1])
        else:
            max_available = max(
                (item[2] for item in trial_candidates), default=0)
            excluded_trial_blocks.append({
                "trial_id": trial_id,
                "status": (
                    "insufficient_for_common_rollout_length"
                    if trial_candidates else
                    "no_projected_occurrences"
                    if not np.any(label == trial_id) else
                    "insufficient_within_trial_test_sequence"),
                "max_available_rollout_steps": int(max_available),
            })
    if not starts:
        return {
            "status": "insufficient_within_trial_test_sequence",
            "lag_frames": int(lag_frames),
            "rollout_steps": 0,
            "requested_rollout_steps": requested_rollout_steps,
            "trial_interval_count": len(trials),
            "excluded_trial_blocks": excluded_trial_blocks,
            "occurrence_interval_semantics": (
                "assigned by TDE right-edge timestamp; observed initial history "
                "may precede the interval, but targets remain inside it"),
        }
    rng = np.random.default_rng(seed)
    observed_sequences = []
    generated_sequences = []
    trial_results = []
    for start in starts:
        initial = z[start][None, :]
        history = np.stack([z[start - back * lag_frames]
                            for back in range(1, history_count + 1)], axis=0)[None, :, :]
        states = np.repeat(initial, path_count, axis=0)
        histories = np.repeat(history, path_count, axis=0)
        generated = [states.copy()]
        observed = [initial[0].copy()]
        for step in range(rollout_steps):
            occurrence_start = start + step * lag_frames
            raw_start = occurrence_start + width - 1
            fractions = np.linspace(0.0, 1.0, control_knots)
            positions = raw_start + fractions * lag_frames
            controls = np.interp(positions, np.arange(len(stimulus)), stimulus)
            paths = np.broadcast_to(controls, (path_count, control_knots)).copy()
            samples = model.draw(states, histories, paths,
                                 np.full(path_count, actual_horizon_s), 1, rng)[:, 0, :]
            states = samples
            generated.append(states.copy())
            observed.append(z[start + (step + 1) * lag_frames].copy())
            if model.uses_history:
                histories = np.concatenate((states[:, None, :], histories[:, :-1, :]), axis=1)
        generated_path = np.stack(generated, axis=1)
        observed_path = np.stack(observed, axis=0)
        observed_sequences.append(observed_path)
        generated_sequences.append(generated_path)
        generated_flat = generated_path[:, 1:, :].reshape(-1, model.dimension)
        observed_flat = np.repeat(observed_path[None, 1:, :], path_count, axis=0).reshape(
            -1, model.dimension)
        trial_results.append({
            "test_occurrence_start_index": int(start),
            "trial_id": int(label[start]),
            "wasserstein_distance_mean_over_components": float(np.mean([
                wasserstein_distance(observed_flat[:, i], generated_flat[:, i])
                for i in range(model.dimension)])),
            "distribution_mean_abs_difference": float(np.mean(np.abs(
                generated_flat.mean(axis=0) - observed_flat.mean(axis=0)))),
            "distribution_std_abs_difference": float(np.mean(np.abs(
                generated_flat.std(axis=0) - observed_flat.std(axis=0)))),
        })
    max_lag = min(rollout_steps, len(observed_sequences[0]) - 1)
    real_profiles = np.stack([_acf_profile(path, max_lag) for path in observed_sequences])
    generated_profiles = np.stack([
        np.mean([_acf_profile(path, max_lag) for path in generated], axis=0)
        for generated in generated_sequences
    ])
    acf_mse = float(np.mean((real_profiles.mean(axis=0) - generated_profiles.mean(axis=0)) ** 2))
    for index, result in enumerate(trial_results):
        result["acf_profile_mse"] = float(np.mean(
            (real_profiles[index] - generated_profiles[index]) ** 2))

    covariance_drift: dict[str, Any] = {
        "status": "training_covariance_summary_not_provided",
        "lag_covariance_orientation": "future_by_present",
        "within_trial_pairs_only": True,
        "occurrence_interval_semantics": (
            "assign by TDE right-edge timestamp; historical windows and initial "
            "observed history may include earlier interval frames"),
        "trial_condition_status": "not_identifiable_from_interval_only_annotations",
        "trial_id_semantics": (
            "zero-based position in the source interval list; not a native trial identifier"),
    }
    if train_lag_covariances is not None:
        drift_trials = []
        trial_bounds = {}
        for trial_id, (raw_lo, raw_hi) in enumerate(trials):
            occurrence_lo = max(int(raw_lo) - width + 1, 0)
            occurrence_hi = min(int(raw_hi) - width + 1, len(z))
            if occurrence_hi > occurrence_lo:
                trial_bounds[int(trial_id)] = (occurrence_lo, occurrence_hi)
        for trial_result, generated_path in zip(trial_results, generated_sequences):
            trial_id = int(trial_result["trial_id"])
            lo, hi = trial_bounds[trial_id]
            flat_generated = generated_path.reshape(-1, model.dimension)
            generated_intervals = [
                (path * (rollout_steps + 1), (path + 1) * (rollout_steps + 1))
                for path in range(path_count)
            ]
            lag_results = {}
            for step in range(rollout_steps + 1):
                lag_key = str(step)
                raw_train = train_lag_covariances.get(lag_key, {})
                train_covariance = raw_train.get("covariance")
                test_lag = step * lag_frames
                test_pair_count = max(hi - lo - test_lag, 0)
                generated_pair_count = path_count * max(rollout_steps + 1 - step, 0)
                train_pair_count = int(raw_train.get("pair_count", 0))
                item: dict[str, Any] = {
                    "lag_steps": int(step),
                    "lag_frames": int(test_lag),
                    "lag_s": float(step * actual_horizon_s),
                    "pair_count_train": train_pair_count,
                    "pair_count_test": int(test_pair_count),
                    "pair_count_generated": int(generated_pair_count),
                    "trial_condition": None,
                    "trial_condition_status": (
                        "not_identifiable_from_interval_only_annotations"),
                    "trial_id_semantics": (
                        "zero-based position in the source interval list; not a native trial identifier"),
                }
                if (raw_train.get("status") != "scored" or train_covariance is None
                        or test_pair_count == 0 or generated_pair_count == 0):
                    item["status"] = "no_covariance_for_requested_lag"
                else:
                    test_covariance = empirical_lag_covariances(
                        z, [(lo, hi)], [test_lag])[test_lag]
                    generated_covariance = empirical_lag_covariances(
                        flat_generated, generated_intervals, [step])[step]
                    decomposition = decompose_covariance_drift(
                        generated_covariance, np.asarray(train_covariance, dtype=np.float64),
                        test_covariance)
                    item.update({
                        "status": "scored",
                        "U": decomposition["U"],
                        "V": decomposition["V"],
                        "U_norm_squared": decomposition["U_norm_squared"],
                        "V_norm_squared": decomposition["V_norm_squared"],
                        "cross_term": decomposition["cross_term"],
                        "cross_sign": decomposition["cross_sign"],
                        "total_norm_squared": decomposition["total_norm_squared"],
                        "reconstruction_error": decomposition["reconstruction_error"],
                        "reconstruction_relative_error": (
                            decomposition["reconstruction_relative_error"]),
                    })
                lag_results[lag_key] = item
            drift_trials.append({
                "trial_id": trial_id,
                "trial_condition": None,
                "trial_condition_status": (
                    "not_identifiable_from_interval_only_annotations"),
                "lag_covariances": lag_results,
            })
        covariance_drift = {
            "status": "scored" if drift_trials else "no_test_trial_blocks",
            "train_segment": "frozen empirical covariance summary",
            "test_segment": "held-out test occurrences, estimated within each trial",
            "generated_segment": "independent free-run paths initialized within each test trial",
            "decomposition": {
                "U": "R_gen - R_train",
                "V": "R_train - R_test",
                "cross_term": "2 * <U,V>_F",
                "identity": (
                    "||R_gen-R_test||_F^2 = ||U||_F^2 + ||V||_F^2 + 2<U,V>_F"),
                "scope": "covariance matrices only; not NLL or Energy Score",
            },
            "within_trial_pairs_only": True,
            "occurrence_interval_semantics": (
                "assign by TDE right-edge timestamp; historical windows and initial "
                "observed history may include earlier interval frames"),
            "trial_condition_status": (
                "not_identifiable_from_interval_only_annotations"),
            "trial_id_semantics": (
                "zero-based position in the source interval list; not a native trial identifier"),
            "trial_blocks": drift_trials,
        }
    return {
        "status": "scored",
        "lag_frames": int(lag_frames),
        "requested_lag_s": float(horizon_s),
        "lag_s": actual_horizon_s,
        "trial_block_count": len(starts),
        "requested_rollout_steps": requested_rollout_steps,
        "trial_interval_count": len(trials),
        "excluded_trial_blocks": excluded_trial_blocks,
        "rollout_steps": int(rollout_steps),
        "sampled_paths_per_trial": int(path_count),
        "history_updates_at_macro_lag": bool(model.uses_history),
        "occurrence_interval_semantics": (
            "assigned by TDE right-edge timestamp; observed initial history may "
            "precede the interval, while free-run targets stay inside it"),
        "same_observed_control_paths": True,
        "acf_profile_mse": acf_mse,
        "acf_max_lag": int(max_lag),
        "tderica_distribution_difference": {
            key: float(np.mean([entry[key] for entry in trial_results]))
            for key in trial_results[0]
        },
        "trial_block_values": trial_results,
        "covariance_drift": covariance_drift,
        "uncertainty_unit": "whole within-trial free-run trajectories",
    }


def report_test_metrics(model: SpectralTransitionModel, batch: TransitionBatch,
                        *, subject_id: str, seed: int, horizon_s: float,
                        energy_draws: int = 32, bootstrap_draws: int = 500) -> dict[str, Any]:
    scores = score_transitions(model, batch, draws=energy_draws,
                               seed=seed + 7001)
    subject_ids = np.full(batch.size, subject_id, dtype=str)
    trial_ids = scores["trial_ids"]
    metric_report: dict[str, Any] = {}
    for metric in ("nll", "energy_score", "conditional_mean_error"):
        summary = hierarchical_block_summary(
            scores[metric], subject_ids, trial_ids,
            draws=bootstrap_draws, seed=seed + 17 * len(metric))
        metric_report[metric] = summary
    coverage = {}
    for nominal in (0.50, 0.80, 0.95):
        threshold = float(chi2.ppf(nominal, df=model.dimension))
        covered = scores["mahalanobis_squared"] <= threshold
        coverage[str(nominal)] = hierarchical_block_summary(
            covered.astype(np.float64), subject_ids, trial_ids,
            draws=bootstrap_draws, seed=seed + int(nominal * 1000))
    trial_blocks = {}
    for trial in np.unique(trial_ids):
        mask = trial_ids == trial
        trial_blocks[str(int(trial))] = {
            metric: float(np.mean(scores[metric][mask]))
            for metric in ("nll", "energy_score", "conditional_mean_error")
        }
        trial_blocks[str(int(trial))]["interval_coverage"] = {
            str(nominal): float(np.mean(
                scores["mahalanobis_squared"][mask]
                <= chi2.ppf(nominal, df=model.dimension)))
            for nominal in (0.50, 0.80, 0.95)
        }
    return {
        "status": "scored",
        "model": model.kind,
        "seed": int(seed),
        "horizon_s": float(horizon_s),
        "transition_count": int(batch.size),
        "trial_block_count": int(len(np.unique(trial_ids))),
        "data_fidelity": metric_report,
        "metric_units": {
            "nll": "nats per 14D conditional transition",
            "energy_score": "14D projected-coordinate units",
            "conditional_mean_error": "Euclidean norm in 14D projected coordinates",
            "interval_coverage": "fraction of 14D chi-square ellipsoids containing test targets",
        },
        "interval_coverage": coverage,
        "calibration": {
            "covariance_scale_fit_on_calibration_only": float(model.calibration_scale),
            "interval_coverage_is_test_only": True,
            "coverage_geometry": "14D chi-square Mahalanobis ellipsoid",
            "conditional_mean_error": "Euclidean error in 14D projected coordinates",
        },
        "trial_block_scores": trial_blocks,
        "uncertainty_unit": "whole animal and trial blocks; not overlapping windows",
        "no_composite_score": True,
    }

"""Conditional-transition model ladder for the finite-lag closure audit (Blocker A).

Analysis-only: nothing here touches MAGI training, checkpoints, or SDE paths.
The ladder asks how much of the finite-lag conditional transition density
``P(delta | conditions)`` each model structure explains on *identical*
held-out transitions, and separates two questions that are easy to conflate:

    M0  affine Gaussian AR          affine conditional mean, constant covariance
    M1  state-dependent diffusion   RFF conditional mean, z-dependent covariance
    M2  history-conditional GMM     conditional Gaussian mixture of linear experts
    M3  rSLDS with causal filter    switching affine dynamics, GPB1 composition
    M4  switching + z-dependent diffusion per mode (variance heads)

plus a capacity-controlled factorial on one model family (RFF conditional
Gaussian, same feature count/ridge/seed for all four):

    Q0   = p(delta | z, u)
    QH   = p(delta | z, u, history)
    QS   = p(delta | z, u, pi)          pi = causal filtered mode probabilities
    QHS  = p(delta | z, u, pi, history)

Gains are cross-validated proper-scoring-rule differences
``NLL(left) - NLL(right)`` on the same test transitions, with trial-block
bootstrap intervals; the residual-history-after-modes gain is
``NLL(QS) - NLL(QHS)``.  Every contrast also reports a variance-model-free
squared conditional-mean-error gain (``MSE(left) - MSE(right)``), because
NLL differences on near-deterministic smoothed recordings can be driven by
covariance hedging rather than by information.  Each model selects its own
ridge from a small grid on the calibration segment (lowest calibration NLL),
then carries one scalar covariance scale fitted on the same segment (closed
form for single Gaussians, grid search for mixtures); log-variance heads are
bounded around their training mean level and strongly regularized.

The switching model's ``pi`` comes from a causal forward filter that never
reads observations after the transition start; multi-step predictions use a
GPB1 (first-order generalized pseudo-Bayesian) moment-matched collapse, the
standard deterministic approximation for switching linear Gaussian systems.
This is a finite-lag conditional-density audit, not a continuous-generator or
Markov test.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent


def _load_sibling(name: str):
    """Import a sibling diagnostics module whether or not it is already loaded."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _HERE / f"{name}.py")
    if spec is None or spec.loader is None:  # pragma: no cover - import guard
        raise ImportError(f"cannot load {name} from {_HERE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_tt = _load_sibling("toyoshima_transfer")

TransitionBatch = _tt.TransitionBatch
LinearConditionalGaussian = _tt.LinearConditionalGaussian
StateConditionalGaussian = _tt.StateConditionalGaussian

_LOG_2PI = float(np.log(2.0 * np.pi))


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def batch_digest(batch: TransitionBatch) -> str:
    """Stable digest of the transition identity, used to prove shared test sets."""
    digest = hashlib.sha256()
    recording_ids = batch.recording_ids
    if recording_ids is None:
        recording_ids = np.zeros(batch.size, dtype=np.int64)
    for name, values in (
        ("recording_ids", recording_ids),
        ("trial_ids", batch.trial_ids),
        ("start_occurrence_indices", batch.start_occurrence_indices),
        ("start_frame_indices", batch.start_frame_indices),
        ("lag_frames", np.asarray([batch.lag_frames])),
        ("embed_width", np.asarray([batch.embed_width])),
    ):
        digest.update(name.encode("utf-8"))
        digest.update(np.asarray(values, dtype=np.int64).tobytes())
    digest.update(b"delta")
    digest.update(np.ascontiguousarray(batch.delta, dtype=np.float64).tobytes())
    digest.update(b"current")
    digest.update(np.ascontiguousarray(batch.current, dtype=np.float64).tobytes())
    return digest.hexdigest()


class AugmentedBatch:
    """A TransitionBatch view with filtered modes and/or extra features.

    Attribute access delegates to the wrapped batch, so existing conditional
    Gaussian models keep working unchanged.
    """

    def __init__(
        self,
        base: TransitionBatch,
        mode_probabilities: np.ndarray | None = None,
        extra_features: np.ndarray | None = None,
    ):
        if mode_probabilities is not None:
            modes = np.asarray(mode_probabilities, dtype=np.float64)
            if modes.ndim != 2 or modes.shape[0] != base.size:
                raise ValueError(
                    "mode probabilities must be (transitions, modes) and align "
                    "with the transition batch")
            if not np.isfinite(modes).all() or (modes < 0).any():
                raise ValueError("mode probabilities must be finite and nonnegative")
            self.__dict__["mode_probabilities"] = modes
        if extra_features is not None:
            extras = np.asarray(extra_features, dtype=np.float64)
            if extras.ndim != 2 or extras.shape[0] != base.size:
                raise ValueError(
                    "extra features must be (transitions, features) and align "
                    "with the transition batch")
            if not np.isfinite(extras).all():
                raise ValueError("extra features must be finite")
            self.__dict__["extra_features"] = extras
        self.__dict__["base"] = base

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["base"], name)


def _standardize_fit(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return center, scale


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.maximum(weights.sum(axis=-1, keepdims=True), 1e-300)


def _logsumexp(logits: np.ndarray) -> np.ndarray:
    maximum = logits.max(axis=-1)
    shifted = np.exp(logits - maximum[:, None])
    return maximum + np.log(np.maximum(shifted.sum(axis=-1), 1e-300))


def _scaled_cholesky(
    covariance: np.ndarray, scale: float, jitter_scale: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cholesky of covariance * scale with a small relative jitter guard."""
    scaled = covariance * max(float(scale), np.finfo(np.float64).tiny)
    average = max(float(np.trace(scaled) / scaled.shape[-1]), 0.0)
    scaled = scaled + max(average * 1e-10 * jitter_scale, 0.0) * np.eye(
        scaled.shape[-1])
    try:
        cholesky = np.linalg.cholesky(scaled)
    except np.linalg.LinAlgError:  # pragma: no cover - defensive jitter loop
        for _ in range(8):
            scaled = scaled + max(average * 1e-8, 1e-12) * np.eye(
                scaled.shape[-1])
            try:
                cholesky = np.linalg.cholesky(scaled)
                break
            except np.linalg.LinAlgError:
                continue
        else:  # pragma: no cover
            raise
    logdet = float(2.0 * np.log(np.diag(cholesky)).sum())
    return scaled, cholesky, logdet


def _weighted_residual_covariance(
    residual: np.ndarray,
    weights: np.ndarray,
    *,
    shrinkage: float,
    jitter_scale: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    mass = float(np.maximum(weights.sum(), np.finfo(np.float64).tiny))
    covariance = (residual * weights[:, None]).T @ residual / mass
    covariance = np.atleast_2d(covariance)
    diagonal = np.diag(np.diag(covariance))
    covariance = (1.0 - shrinkage) * covariance + shrinkage * diagonal
    average_variance = max(float(np.trace(covariance) / covariance.shape[0]), 0.0)
    jitter = max(average_variance * 1e-8 * jitter_scale, np.finfo(np.float64).eps)
    covariance = covariance + jitter * np.eye(covariance.shape[0])
    cholesky = np.linalg.cholesky(covariance)
    logdet = float(2.0 * np.log(np.diag(cholesky)).sum())
    return covariance, cholesky, logdet


def _kmeans(
    values: np.ndarray, n_clusters: int, rng: np.random.Generator, iterations: int
) -> tuple[np.ndarray, np.ndarray]:
    """Small deterministic k-means++ (no sklearn dependency)."""
    n = len(values)
    centers = np.empty((n_clusters, values.shape[1]), dtype=np.float64)
    centers[0] = values[rng.integers(n)]
    closest = ((values - centers[0]) ** 2).sum(axis=1)
    for index in range(1, n_clusters):
        total = float(closest.sum())
        probabilities = closest / total if total > 0 else np.full(n, 1.0 / n)
        centers[index] = values[rng.choice(n, p=probabilities)]
        closest = np.minimum(
            closest, ((values - centers[index]) ** 2).sum(axis=1))
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iterations):
        distances = ((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        for index in range(n_clusters):
            selected = labels == index
            if selected.any():
                centers[index] = values[selected].mean(axis=0)
    return labels, centers


def _ridge_fit(
    design: np.ndarray,
    target: np.ndarray,
    ridge: float,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Weighted ridge regression; the intercept column (0) is unpenalized."""
    if weights is not None:
        root = np.sqrt(np.maximum(weights, 0.0))[:, None]
        design = design * root
        target = target * root
    gram = design.T @ design
    penalty = ridge * np.eye(design.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(gram + penalty, design.T @ target)


def _control_subset(control_path: np.ndarray, step: int, horizon: int) -> np.ndarray:
    """Resample the tau-window's control knots onto one internal step's window.

    Internal step ``s`` covers fractions ``[(s-1)/tau, s/tau]`` of the tau
    window; the resampled knot vector keeps the same knot count as the
    one-step model was fitted with.
    """
    knots = control_path.shape[1]
    if knots < 2:
        return control_path
    local = np.linspace(0.0, 1.0, knots)
    fractions = ((step - 1) + local) / horizon
    position = fractions * (knots - 1)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, knots - 1)
    weight = position - lower
    return (
        control_path[:, lower] * (1.0 - weight)[None, :]
        + control_path[:, upper] * weight[None, :]
    )


# --------------------------------------------------------------------------
# M2: history-conditional Gaussian mixture of linear experts
# --------------------------------------------------------------------------
class MixtureOfExpertsGaussian:
    """Conditional Gaussian mixture over a Gaussian gating density.

    ``p(delta | x) = sum_k r_k(x) N(delta; beta_k' [1, x], Sigma_k)`` with
    ``r_k`` the responsibilities of a diagonal-covariance Gaussian mixture
    fitted on the conditioning vector ``x`` (gKDR-GMM-style conditional
    density; the fixture here is the feature convention of the existing
    conditional Gaussian models).
    """

    def __init__(
        self,
        *,
        n_clusters: int = 6,
        ridge: float = 1.0,
        shrinkage: float = 0.10,
        seed: int = 42,
        include_history: bool = True,
        variance_floor_scale: float = 1.0,
        em_iterations: int = 8,
        kmeans_iterations: int = 50,
    ) -> None:
        if (
            n_clusters < 1
            or ridge <= 0
            or not 0.0 <= shrinkage < 1.0
            or not np.isfinite(variance_floor_scale)
            or variance_floor_scale <= 0
            or em_iterations < 0
        ):
            raise ValueError("invalid mixture-of-experts settings")
        self.n_clusters = int(n_clusters)
        self.ridge = float(ridge)
        self.shrinkage = float(shrinkage)
        self.seed = int(seed)
        self.include_history = bool(include_history)
        self.variance_floor_scale = float(variance_floor_scale)
        self.em_iterations = int(em_iterations)
        self.kmeans_iterations = int(kmeans_iterations)
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None
        self._fitted = False

    def _raw_features(self, batch: TransitionBatch) -> np.ndarray:
        parts = [batch.current, batch.control_path, batch.tau_s[:, None]]
        if self.include_history:
            if batch.history.shape[1] < 1:
                raise ValueError("history model requires past states")
            parts.insert(1, batch.history.reshape(batch.size, -1))
        return np.concatenate(parts, axis=1)

    def fit(self, batch: TransitionBatch) -> "MixtureOfExpertsGaussian":
        if batch.size < 2 * self.n_clusters:
            raise ValueError("too few transitions for the configured mixture")
        raw = self._raw_features(batch)
        self.input_center, self.input_scale = _standardize_fit(raw)
        design = np.concatenate(
            (np.ones((batch.size, 1)), (raw - self.input_center) / self.input_scale),
            axis=1,
        )
        self.components = int(batch.delta.shape[1])
        rng = np.random.default_rng(self.seed)
        labels, centers = _kmeans(
            (raw - self.input_center) / self.input_scale,
            self.n_clusters, rng, self.kmeans_iterations)
        means = centers.copy()
        variances = np.empty_like(centers)
        global_variance = float(np.var((raw - self.input_center) / self.input_scale))
        floor = max(global_variance, 1e-12) * 1e-4 * self.variance_floor_scale
        for index in range(self.n_clusters):
            selected = labels == index
            variances[index] = (
                ((raw[selected] - self.input_center) / self.input_scale
                 - means[index]) ** 2).mean(axis=0) if selected.any() else 1.0
            variances[index] = np.maximum(variances[index], floor)
        weights = np.array(
            [max(np.mean(labels == index), 1.0 / batch.size)
             for index in range(self.n_clusters)])
        scaled = (raw - self.input_center) / self.input_scale
        responsibilities = None
        for _ in range(self.em_iterations):
            log_probability = np.stack(
                [
                    np.log(weights[index])
                    - 0.5 * np.sum(
                        np.log(2.0 * np.pi * variances[index])
                        + (scaled - means[index]) ** 2 / variances[index],
                        axis=1,
                    )
                    for index in range(self.n_clusters)
                ],
                axis=1,
            )
            responsibilities = _softmax(log_probability)
            mass = responsibilities.sum(axis=0)
            weights = np.maximum(mass / batch.size, 1e-12)
            means = (responsibilities.T @ scaled) / np.maximum(mass, 1e-12)[:, None]
            for index in range(self.n_clusters):
                variance = (
                    responsibilities[:, index:index + 1]
                    * (scaled - means[index]) ** 2
                ).sum(axis=0) / max(mass[index], 1e-12)
                variances[index] = np.maximum(variance, floor)
        if responsibilities is None:
            log_probability = np.stack(
                [
                    np.log(weights[index])
                    - 0.5 * np.sum(
                        np.log(2.0 * np.pi * variances[index])
                        + (scaled - means[index]) ** 2 / variances[index],
                        axis=1,
                    )
                    for index in range(self.n_clusters)
                ],
                axis=1,
            )
            responsibilities = _softmax(log_probability)
        self.gating_weights = weights / weights.sum()
        self.gating_means = means
        self.gating_variances = variances
        self.cluster_labels = labels
        self.experts = []
        for index in range(self.n_clusters):
            weights_i = responsibilities[:, index]
            coefficient = _ridge_fit(
                design, batch.delta, self.ridge, weights=weights_i)
            residual = batch.delta - design @ coefficient
            covariance, cholesky, logdet = _weighted_residual_covariance(
                residual, weights_i,
                shrinkage=self.shrinkage,
                jitter_scale=self.variance_floor_scale,
            )
            self.experts.append(
                {
                    "coefficient": coefficient,
                    "covariance": covariance,
                    "cholesky": cholesky,
                    "logdet": logdet,
                    "mass": float(max(weights_i.sum(), 1e-12)),
                }
            )
        self.gating_responsibilities_ = responsibilities
        self._fitted = True
        return self

    def gating_probabilities(self, batch: TransitionBatch) -> np.ndarray:
        raw = self._raw_features(batch)
        scaled = (raw - self.input_center) / self.input_scale
        log_probability = np.stack(
            [
                np.log(self.gating_weights[index])
                - 0.5 * np.sum(
                    np.log(2.0 * np.pi * self.gating_variances[index])
                    + (scaled - self.gating_means[index]) ** 2
                    / self.gating_variances[index],
                    axis=1,
                )
                for index in range(self.n_clusters)
            ],
            axis=1,
        )
        return _softmax(log_probability)

    def _responsibilities_and_terms(
        self, batch: TransitionBatch, scale: float
    ) -> dict[str, np.ndarray]:
        design = np.concatenate(
            (np.ones((batch.size, 1)),
             (self._raw_features(batch) - self.input_center) / self.input_scale),
            axis=1,
        )
        gating = self.gating_probabilities(batch)
        log_likelihood = np.empty((batch.size, self.n_clusters))
        quadratic = np.empty((batch.size, self.n_clusters))
        logdet = np.empty((batch.size, self.n_clusters))
        for index, expert in enumerate(self.experts):
            residual = batch.delta - design @ expert["coefficient"]
            _, cholesky, _ = _scaled_cholesky(
                expert["covariance"], scale, self.variance_floor_scale)
            whitened = np.linalg.solve(cholesky, residual.T).T
            quadratic[:, index] = (whitened ** 2).sum(axis=1)
            logdet[:, index] = expert["logdet"] + self.components * np.log(
                max(scale, np.finfo(np.float64).tiny))
            log_likelihood[:, index] = (
                -0.5 * (quadratic[:, index] + logdet[:, index]
                        + self.components * _LOG_2PI)
            )
        log_joint = np.log(np.maximum(gating, 1e-300)) + log_likelihood
        total = _logsumexp(log_joint)
        posterior = _softmax(log_joint)
        return {
            "nll_per_transition": -total,
            "posterior": posterior,
            "mahalanobis_squared": (posterior * quadratic).sum(axis=1),
            "logdet_covariance": (posterior * logdet).sum(axis=1),
            "gating_responsibility_entropy": -(
                posterior * np.log(np.maximum(posterior, 1e-300))).sum(axis=1),
        }

    def predict_mean(self, batch: TransitionBatch) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the mixture before predicting")
        design = np.concatenate(
            (np.ones((batch.size, 1)),
             (self._raw_features(batch) - self.input_center) / self.input_scale),
            axis=1,
        )
        gating = self.gating_probabilities(batch)
        stacked = np.stack(
            [design @ expert["coefficient"] for expert in self.experts], axis=1)
        return (gating[:, :, None] * stacked).sum(axis=1)

    def score_nll_terms(
        self,
        batch: TransitionBatch,
        *,
        covariance_spectrum_sample_count: int = 0,
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the mixture before scoring")
        scale = max(
            float(self.covariance_calibration_scale),
            np.finfo(np.float64).tiny,
        )
        result = self._responsibilities_and_terms(batch, scale)
        components = self.components
        nll = result["nll_per_transition"]
        return {
            "prediction": None,
            "residual": None,
            "standardized_residual": None,
            "whitened_residual": None,
            "variance_floor_hit": np.zeros(batch.size, dtype=bool),
            "conditional_covariance_eigenvalues": None,
            "mahalanobis_squared": result["mahalanobis_squared"],
            "logdet_covariance": result["logdet_covariance"],
            "normalization_constant": np.full(
                batch.size, components * _LOG_2PI),
            "nll_quadratic_term": 0.5 * result["mahalanobis_squared"],
            "nll_logdet_term": 0.5 * result["logdet_covariance"],
            "nll_constant_term": np.full(
                batch.size, 0.5 * components * _LOG_2PI),
            "nll_per_transition": nll,
            "posterior_responsibilities": result["posterior"],
            "posterior_responsibility_entropy": result[
                "gating_responsibility_entropy"],
            "component_weights": result["posterior"],
        }

    def calibrate(
        self, batch: TransitionBatch, *, seed: int = 42
    ) -> dict[str, Any]:
        """Fit one scalar covariance scale by minimizing calibration NLL."""
        if not self._fitted:
            raise RuntimeError("fit the mixture before calibration")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        grid = 2.0 ** np.arange(-6.0, 6.0 + 1e-9, 0.25)
        objective = np.asarray(
            [self._responsibilities_and_terms(batch, scale)[
                "nll_per_transition"].mean() for scale in grid])
        best = int(objective.argmin())
        unit = int(np.argmin(np.abs(np.log2(grid))))
        self.covariance_calibration_scale = float(grid[best])
        self.calibration_transition_count = int(batch.size)
        self.calibration_diagnostics_ = {
            "covariance_calibration_scale": float(grid[best]),
            "calibration_transition_count": int(batch.size),
            "calibration_mean_nll_at_unit_scale": float(objective[unit]),
            "calibration_mean_nll_after": float(objective[best]),
            "calibration_grid_log2_min": float(np.log2(grid[0])),
            "calibration_grid_log2_max": float(np.log2(grid[-1])),
        }
        return self.calibration_diagnostics_

    def fit_diagnostics(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the mixture before diagnostics")
        return {
            "model": "mixture_of_experts_gaussian",
            "n_clusters": self.n_clusters,
            "include_history": self.include_history,
            "ridge": self.ridge,
            "shrinkage": self.shrinkage,
            "gating_weights": self.gating_weights.tolist(),
            "expert_mass": [expert["mass"] for expert in self.experts],
            "covariance_calibration_scale": self.covariance_calibration_scale,
            "calibration_transition_count": self.calibration_transition_count,
            "calibration_diagnostics": self.calibration_diagnostics_,
        }


# --------------------------------------------------------------------------
# M3/M4: switching affine dynamics with causal filtering and GPB1 composition
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FilteredModes:
    """Causal mode beliefs aligned with occurrence positions of one segment."""

    positions: np.ndarray          # occurrence indices covered
    beta: np.ndarray               # beta[i] = P(s_i | z_{<=i}) for those positions

    def at(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size == 0:
            return np.empty((0, self.beta.shape[1]))
        lookup = {int(position): row for position, row in
                  zip(self.positions.tolist(), range(len(self.positions)))}
        missing = [int(index) for index in indices if int(index) not in lookup]
        if missing:
            raise ValueError(
                f"filtered modes do not cover occurrence positions {missing[:5]}"
                f" (covered {int(self.positions[0])}..{int(self.positions[-1])})")
        rows = np.fromiter((lookup[int(index)] for index in indices),
                           dtype=np.int64, count=len(indices))
        return self.beta[rows]


class CausalSwitchingAR:
    """Switching affine dynamics with a causal mode filter (rSLDS-lite).

    Fit on one-step transitions.  ``filter()`` produces causal beliefs
    ``beta[i] = P(s_i | z_{<=i})`` by a forward pass that only consumes
    observations up to the current transition start.  Multi-step predictive
    densities (for any lag) use a GPB1 moment-matched collapse of the mode
    mixture; optionally each mode's innovation covariance is modulated by a
    per-mode log-variance head (M4: switching + state-dependent diffusion).
    """

    def __init__(
        self,
        *,
        n_modes: int = 4,
        ridge: float = 1.0,
        shrinkage: float = 0.10,
        stickiness: float = 20.0,
        seed: int = 42,
        kmeans_iterations: int = 50,
        em_iterations: int = 12,
        n_restarts: int = 4,
        state_dependent_variance: bool = False,
        variance_floor_scale: float = 1.0,
        variance_ridge: float = 20.0,
        variance_log_clip: float = 2.0,
        variance_scale_bounds: tuple[float, float] = (0.25, 4.0),
    ) -> None:
        if (
            n_modes < 1
            or ridge <= 0
            or not 0.0 <= shrinkage < 1.0
            or stickiness < 0
            or em_iterations < 1
            or n_restarts < 1
            or not np.isfinite(variance_floor_scale)
            or variance_floor_scale <= 0
            or variance_ridge <= 0
            or variance_log_clip <= 0
        ):
            raise ValueError("invalid switching model settings")
        low, high = variance_scale_bounds
        if not (0 < low <= 1.0 <= high):
            raise ValueError("variance scale bounds must bracket one")
        self.n_modes = int(n_modes)
        self.ridge = float(ridge)
        self.shrinkage = float(shrinkage)
        self.stickiness = float(stickiness)
        self.seed = int(seed)
        self.kmeans_iterations = int(kmeans_iterations)
        self.em_iterations = int(em_iterations)
        self.n_restarts = int(n_restarts)
        self.state_dependent_variance = bool(state_dependent_variance)
        self.variance_floor_scale = float(variance_floor_scale)
        self.variance_ridge = float(variance_ridge)
        self.variance_log_clip = float(variance_log_clip)
        self.variance_scale_bounds = (float(low), float(high))
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None
        self._fitted = False

    def _raw_features(self, batch: TransitionBatch) -> np.ndarray:
        expected = getattr(self, "_control_columns", None)
        if expected is not None and batch.control_path.shape[1] != expected:
            raise ValueError(
                "control knot count differs from the fitted switching model")
        return np.concatenate(
            (batch.current, batch.control_path, batch.tau_s[:, None]), axis=1)

    def fit(self, batch: TransitionBatch) -> "CausalSwitchingAR":
        if batch.lag_frames != 1:
            raise ValueError(
                "switching dynamics must be fitted on one-step transitions")
        if batch.size < self.n_modes * 5:
            raise ValueError("too few one-step transitions for the mode count")
        raw = self._raw_features(batch)
        self._control_columns = int(batch.control_path.shape[1])
        self.input_center, self.input_scale = _standardize_fit(raw)
        scaled = (raw - self.input_center) / self.input_scale
        self.design = np.concatenate((np.ones((batch.size, 1)), scaled), axis=1)
        self.components = int(batch.delta.shape[1])
        state_scale = batch.current.std(axis=0)
        state_scale[state_scale < 1e-8] = 1.0
        increment_scale = batch.delta.std(axis=0)
        increment_scale[increment_scale < 1e-8] = 1.0
        # Hidden dynamical modes are not a function of the current state alone;
        # the initial clustering must also see the one-step increment.
        init_features = np.concatenate(
            (batch.current / state_scale, batch.delta / increment_scale),
            axis=1)
        starts = np.asarray(batch.start_occurrence_indices, dtype=np.int64)
        contiguous = np.where(np.diff(starts) == 1)[0]
        best: dict[str, Any] | None = None
        for restart in range(self.n_restarts):
            restart_rng = np.random.default_rng(self.seed + 1009 * restart)
            restart_labels, _ = _kmeans(
                init_features, self.n_modes, restart_rng,
                self.kmeans_iterations)
            restart_responsibilities = np.zeros((batch.size, self.n_modes))
            restart_responsibilities[
                np.arange(batch.size), restart_labels] = 1.0
            trace: list[dict[str, Any]] = []
            for iteration in range(self.em_iterations):
                self._fit_mode_maps(batch, restart_responsibilities)
                counts = (
                    restart_responsibilities[contiguous].T
                    @ restart_responsibilities[contiguous + 1])
                transition = (
                    counts + self.stickiness * np.eye(self.n_modes) + 1e-12)
                self.transition_matrix = transition / np.maximum(
                    transition.sum(axis=1, keepdims=True), 1e-300)
                self.initial_distribution = self._stationary(
                    self.transition_matrix)
                updated, _, _, mean_log_likelihood = self._forward_pass(batch)
                trace.append(
                    {
                        "restart": int(restart),
                        "iteration": int(iteration),
                        "mean_log_likelihood": float(mean_log_likelihood),
                        "responsibility_entropy": float(-np.mean(np.sum(
                            updated
                            * np.log(np.maximum(updated, 1e-300)), axis=1))),
                        "mode_mass": [
                            float(value) for value in updated.sum(axis=0)],
                    })
                restart_responsibilities = updated
            score = trace[-1]["mean_log_likelihood"]
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "restart": restart,
                    "transition_matrix": self.transition_matrix.copy(),
                    "initial_distribution": self.initial_distribution.copy(),
                    "mode_maps": self.mode_maps,
                    "responsibilities": restart_responsibilities.copy(),
                    "trace": trace,
                }
        assert best is not None
        self.transition_matrix = best["transition_matrix"]
        self.initial_distribution = best["initial_distribution"]
        self.mode_maps = best["mode_maps"]
        self.mode_responsibilities = best["responsibilities"]
        self.mode_labels = self.mode_responsibilities.argmax(axis=1)
        self.em_trace = best["trace"]
        self.selected_restart = int(best["restart"])
        if self.state_dependent_variance:
            self._fit_variance_heads(batch)
        self._fitted = True
        return self

    def _fit_mode_maps(
        self, batch: TransitionBatch, responsibilities: np.ndarray
    ) -> None:
        self.mode_maps: list[dict[str, Any]] = []
        design = self.design
        minimum_mass = max(10.0, 2.0 * design.shape[1])
        for index in range(self.n_modes):
            weights = responsibilities[:, index]
            mass = float(weights.sum())
            if mass < minimum_mass:
                coefficient = _ridge_fit(design, batch.delta, self.ridge)
                residual = batch.delta - design @ coefficient
                covariance, cholesky, logdet = _weighted_residual_covariance(
                    residual, np.ones(batch.size),
                    shrinkage=self.shrinkage,
                    jitter_scale=self.variance_floor_scale)
                fallback = True
            else:
                coefficient = _ridge_fit(
                    design, batch.delta, self.ridge, weights=weights)
                residual = batch.delta - design @ coefficient
                covariance, cholesky, logdet = _weighted_residual_covariance(
                    residual, weights,
                    shrinkage=self.shrinkage,
                    jitter_scale=self.variance_floor_scale)
                fallback = False
            self.mode_maps.append(
                {
                    "coefficient": coefficient,
                    "covariance": covariance,
                    "cholesky": cholesky,
                    "logdet": logdet,
                    "mass": mass,
                    "fallback": fallback,
                })

    def _stationary(self, transition: np.ndarray) -> np.ndarray:
        stationary = np.full(self.n_modes, 1.0 / self.n_modes)
        for _ in range(200):
            updated = stationary @ transition
            if np.abs(updated - stationary).max() < 1e-12:
                stationary = updated
                break
            stationary = updated
        return stationary / stationary.sum()

    def _fit_variance_heads(self, batch: TransitionBatch) -> None:
        """Per-mode log-variance heads, bounded around each mode's mean level."""
        self.variance_heads: list[dict[str, Any]] = []
        responsibilities = self.mode_responsibilities
        design = self.design
        gram = design.T @ design
        minimum_mass = max(10.0, 2.0 * design.shape[1])
        for index in range(self.n_modes):
            weights = responsibilities[:, index]
            if float(weights.sum()) < minimum_mass:
                self.variance_heads.append({"coefficient": None})
                continue
            residual = (
                batch.delta
                - design @ self.mode_maps[index]["coefficient"])
            variance = residual ** 2
            floor = np.maximum(
                variance.mean(axis=0) * 1e-4 * self.variance_floor_scale, 1e-12)
            log_target = np.log(variance + floor)
            center = log_target.mean(axis=0)
            penalty = self.variance_ridge * np.eye(design.shape[1])
            penalty[0, 0] = 0.0
            root = np.sqrt(np.maximum(weights, 0.0))[:, None]
            weighted_design = design * root
            weighted_target = (log_target - center) * root
            coefficient = np.linalg.solve(
                weighted_design.T @ weighted_design + penalty,
                weighted_design.T @ weighted_target)
            self.variance_heads.append(
                {"coefficient": coefficient, "center": center, "floor": floor})

    # ---- causal filtering -------------------------------------------------
    def _transition_log_likelihood(self, batch: TransitionBatch) -> np.ndarray:
        raw = self._raw_features(batch)
        scaled = (raw - self.input_center) / self.input_scale
        design = np.concatenate((np.ones((batch.size, 1)), scaled), axis=1)
        log_likelihood = np.empty((batch.size, self.n_modes))
        for index, mode in enumerate(self.mode_maps):
            residual = batch.delta - design @ mode["coefficient"]
            whitened = np.linalg.solve(mode["cholesky"], residual.T).T
            quadratic = (whitened ** 2).sum(axis=1)
            log_likelihood[:, index] = -0.5 * (
                quadratic + mode["logdet"] + self.components * _LOG_2PI)
        return log_likelihood

    def _forward_pass(
        self, batch: TransitionBatch
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Causal forward pass over one segment's one-step transitions.

        Returns (posterior responsibilities per transition, recorded
        occurrence positions, beta rows at those positions, mean log
        evidence per transition).  Only observations up to the current
        transition's end are ever consumed.
        """
        log_likelihood = self._transition_log_likelihood(batch)
        starts = np.asarray(batch.start_occurrence_indices, dtype=np.int64)
        positions: list[int] = []
        rows: list[np.ndarray] = []
        responsibilities = np.empty((batch.size, self.n_modes))
        log_evidence_total = 0.0
        beta = self.initial_distribution.copy()
        contiguity = (
            np.concatenate(([True], np.diff(starts) == 1))
            if len(starts) else np.zeros(0, dtype=bool))
        for index in range(len(starts)):
            if not contiguity[index]:
                beta = self.initial_distribution.copy()
            positions.append(int(starts[index]))
            rows.append(beta.copy())
            log_joint = (
                np.log(np.maximum(beta @ self.transition_matrix, 1e-300))
                + log_likelihood[index])
            log_evidence_total += float(_logsumexp(log_joint[None, :])[0])
            beta = _softmax(log_joint[None, :])[0]
            responsibilities[index] = beta
            positions.append(int(starts[index]) + 1)
            rows.append(beta.copy())
        mean_log_evidence = log_evidence_total / max(len(starts), 1)
        return (responsibilities, np.asarray(positions, dtype=np.int64),
                np.stack(rows), mean_log_evidence)

    def filter(self, batch: TransitionBatch) -> FilteredModes:
        """Causal forward filter over one segment's one-step transitions."""
        if not self._fitted:
            raise RuntimeError("fit the switching model before filtering")
        if batch.lag_frames != 1:
            raise ValueError("the causal filter consumes one-step transitions")
        _, positions, rows, _ = self._forward_pass(batch)
        unique = {}
        for position, row in zip(positions.tolist(), rows):
            unique[position] = row
        ordered = sorted(unique)
        return FilteredModes(
            positions=np.asarray(ordered, dtype=np.int64),
            beta=np.stack([unique[position] for position in ordered]),
        )

    def filter_responsibilities(self, batch: TransitionBatch) -> np.ndarray:
        """Posterior P(s_{t+1} | z_{<=t+1}) per one-step transition."""
        if not self._fitted:
            raise RuntimeError("fit the switching model before filtering")
        if batch.lag_frames != 1:
            raise ValueError("the causal filter consumes one-step transitions")
        return self._forward_pass(batch)[0]

    # ---- multi-step GPB1 composition --------------------------------------
    def _mode_affine(self, index: int):
        coefficient = self.mode_maps[index]["coefficient"]  # (1+p, components)
        components = self.components
        intercept = coefficient[0, :]
        state_matrix = coefficient[1:1 + components, :].T
        control_matrix = coefficient[
            1 + components:1 + components + self._control_columns, :].T
        tau_weight = coefficient[-1, :]
        state_scale = self.input_scale[:components]
        control_scale = self.input_scale[
            components:components + self._control_columns]
        state_center = self.input_center[:components]
        control_center = self.input_center[
            components:components + self._control_columns]
        tau_center = self.input_center[-1]
        tau_scale = self.input_scale[-1]
        linear = np.eye(components) + state_matrix / state_scale[None, :]
        return {
            "linear": linear,
            "intercept": intercept
            - state_matrix @ (state_center / state_scale)
            - control_matrix @ (control_center / control_scale)
            - tau_weight * tau_center / tau_scale,
            "control_matrix": control_matrix / control_scale[None, :],
            "tau_weight": tau_weight,
            "tau_scale": tau_scale,
        }

    def predict_mixture(
        self, batch: TransitionBatch, filtered: FilteredModes,
        horizon_frames: int | None = None,
    ) -> dict[str, np.ndarray]:
        """GPB1 moment-matched predictive mixture of the tau-step increment."""
        if not self._fitted:
            raise RuntimeError("fit the switching model before predicting")
        horizon = int(batch.lag_frames if horizon_frames is None
                      else horizon_frames)
        if horizon < 1:
            raise ValueError("horizon must be positive")
        initial = filtered.at(batch.start_occurrence_indices)
        weights = initial @ self.transition_matrix
        weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-300)
        means = np.broadcast_to(
            batch.current[:, None, :], (batch.size, self.n_modes, self.components)
        ).copy()
        covariances = np.broadcast_to(
            np.stack([mode["covariance"] for mode in self.mode_maps])[None],
            (batch.size, self.n_modes, self.components, self.components),
        ).copy()
        base_covariance = np.stack(
            [mode["covariance"] for mode in self.mode_maps])
        dt_s = float(batch.tau_s[0]) / float(batch.lag_frames)
        affine = [self._mode_affine(index) for index in range(self.n_modes)]
        for step in range(1, horizon + 1):
            if step > 1:
                joint = weights[:, :, None] * self.transition_matrix[None, :, :]
                total = joint.sum(axis=1)
                posterior = joint / np.maximum(total[:, None, :], 1e-300)
                collapsed_mean = np.einsum("njk,njd->nkd", posterior, means)
                difference = means[:, :, None, :] - collapsed_mean[:, None, :, :]
                within = np.einsum("njk,njab->nkab", posterior, covariances)
                between = np.einsum(
                    "njk,njkd,njke->nkde", posterior, difference, difference)
                means = collapsed_mean
                covariances = within + between
                weights = total / np.maximum(
                    total.sum(axis=1, keepdims=True), 1e-300)
            control = _control_subset(batch.control_path, step, horizon)
            for index in range(self.n_modes):
                map_info = affine[index]
                control_term = (
                    map_info["intercept"]
                    + control @ map_info["control_matrix"].T
                    + map_info["tau_weight"] * dt_s / map_info["tau_scale"]
                )
                means[:, index, :] = (
                    means[:, index, :] @ map_info["linear"].T + control_term)
                covariances[:, index] = (
                    map_info["linear"] @ covariances[:, index]
                    @ map_info["linear"].T + base_covariance[index])
        if self.state_dependent_variance:
            variances = self.mode_variance_scales(batch)
            root = np.sqrt(variances)
            covariances = (
                root[..., :, None] * covariances * root[..., None, :])
        return {
            "weights": weights,
            "means": means,
            "covariances": covariances,
            "start": batch.current,
        }

    def mode_variance_scales(self, batch: TransitionBatch) -> np.ndarray:
        """Per-mode diagonal variance multipliers from the fitted heads."""
        if not self.state_dependent_variance:
            raise RuntimeError("variance heads were not fitted")
        raw = self._raw_features(batch)
        scaled = (raw - self.input_center) / self.input_scale
        design = np.concatenate((np.ones((batch.size, 1)), scaled), axis=1)
        low, high = self.variance_scale_bounds
        scales = np.empty((batch.size, self.n_modes, self.components))
        for index in range(self.n_modes):
            head = self.variance_heads[index]
            if head["coefficient"] is None:
                scales[:, index, :] = 1.0
                continue
            deviation = np.clip(
                design @ head["coefficient"],
                -self.variance_log_clip, self.variance_log_clip)
            log_scale = deviation
            scales[:, index, :] = np.clip(np.exp(log_scale), low, high)
        return scales

    def _mixture_terms(
        self, mixture: dict[str, np.ndarray], batch: TransitionBatch,
        scale: float,
    ) -> dict[str, Any]:
        scale = max(float(scale), np.finfo(np.float64).tiny)
        residual = (
            batch.delta[:, None, :]
            - (mixture["means"] - mixture["start"][:, None, :]))
        quadratic = np.empty(residual.shape[:2])
        logdet = np.empty(residual.shape[:2])
        for index in range(self.n_modes):
            covariance = mixture["covariances"][:, index] * scale
            jitter = np.maximum(
                1e-12 * np.trace(covariance, axis1=1, axis2=2)
                / self.components, 0.0)
            cholesky = np.linalg.cholesky(
                covariance + np.eye(self.components)[None] * jitter[:, None, None])
            whitened = np.linalg.solve(cholesky, residual[:, index, :, None])
            quadratic[:, index] = (whitened[:, :, 0] ** 2).sum(axis=1)
            logdet[:, index] = 2.0 * np.log(
                np.diagonal(cholesky, axis1=1, axis2=2)).sum(axis=1)
        weights = np.maximum(mixture["weights"], 1e-300)
        log_joint = np.log(weights) - 0.5 * (
            quadratic + logdet + self.components * _LOG_2PI)
        total = _logsumexp(log_joint)
        posterior = _softmax(log_joint)
        return {
            "prediction": mixture["means"] - mixture["start"][:, None, :],
            "residual": residual,
            "standardized_residual": None,
            "whitened_residual": None,
            "variance_floor_hit": np.zeros(batch.size, dtype=bool),
            "conditional_covariance_eigenvalues": None,
            "mahalanobis_squared": (posterior * quadratic).sum(axis=1),
            "logdet_covariance": (posterior * logdet).sum(axis=1),
            "normalization_constant": np.full(
                batch.size, self.components * _LOG_2PI),
            "nll_quadratic_term": 0.5 * (posterior * quadratic).sum(axis=1),
            "nll_logdet_term": 0.5 * (posterior * logdet).sum(axis=1),
            "nll_constant_term": np.full(
                batch.size, 0.5 * self.components * _LOG_2PI),
            "nll_per_transition": -total,
            "posterior_responsibilities": posterior,
            "component_weights": mixture["weights"],
        }

    def score_nll_terms(
        self,
        batch: TransitionBatch,
        filtered: FilteredModes,
        *,
        covariance_spectrum_sample_count: int = 0,
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the switching model before scoring")
        mixture = self.predict_mixture(batch, filtered)
        return self._mixture_terms(
            mixture, batch, self.covariance_calibration_scale)

    def calibrate(
        self, batch: TransitionBatch, filtered: FilteredModes, *, seed: int = 42
    ) -> dict[str, Any]:
        """Fit one scalar covariance scale by minimizing calibration NLL."""
        if not self._fitted:
            raise RuntimeError("fit the switching model before calibration")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        mixture = self.predict_mixture(batch, filtered)
        coarse = 2.0 ** np.arange(-6.0, 6.0 + 1e-9, 0.5)
        objective = np.asarray([
            self._mixture_terms(mixture, batch, scale)[
                "nll_per_transition"].mean() for scale in coarse])
        best = int(objective.argmin())
        fine = coarse[best] * 2.0 ** np.arange(-0.4, 0.4 + 1e-9, 0.1)
        fine_objective = np.asarray([
            self._mixture_terms(mixture, batch, scale)[
                "nll_per_transition"].mean() for scale in fine])
        best_fine = int(fine_objective.argmin())
        if fine_objective[best_fine] <= objective[best]:
            chosen = float(fine[best_fine])
            chosen_nll = float(fine_objective[best_fine])
        else:
            chosen = float(coarse[best])
            chosen_nll = float(objective[best])
        unit = int(np.argmin(np.abs(np.log2(coarse))))
        self.covariance_calibration_scale = chosen
        self.calibration_transition_count = int(batch.size)
        self.calibration_diagnostics_ = {
            "covariance_calibration_scale": chosen,
            "calibration_transition_count": int(batch.size),
            "calibration_mean_nll_at_unit_scale": float(objective[unit]),
            "calibration_mean_nll_after": chosen_nll,
            "calibration_grid_log2_min": float(np.log2(coarse[0])),
            "calibration_grid_log2_max": float(np.log2(coarse[-1])),
        }
        return self.calibration_diagnostics_

    def fit_diagnostics(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the switching model before diagnostics")
        responsibilities = getattr(self, "mode_responsibilities", None)
        return {
            "model": "causal_switching_affine",
            "n_modes": self.n_modes,
            "em_iterations": self.em_iterations,
            "n_restarts": self.n_restarts,
            "selected_restart": getattr(self, "selected_restart", None),
            "state_dependent_variance": self.state_dependent_variance,
            "ridge": self.ridge,
            "shrinkage": self.shrinkage,
            "stickiness": self.stickiness,
            "transition_matrix": self.transition_matrix.tolist(),
            "initial_distribution": self.initial_distribution.tolist(),
            "mode_mass": [mode["mass"] for mode in self.mode_maps],
            "mode_fallbacks": [bool(mode["fallback"]) for mode in self.mode_maps],
            "em_trace": self.em_trace,
            "responsibility_entropy": (
                None if responsibilities is None else float(-np.mean(np.sum(
                    responsibilities
                    * np.log(np.maximum(responsibilities, 1e-300)), axis=1)))
            ),
            "covariance_calibration_scale": self.covariance_calibration_scale,
            "calibration_transition_count": self.calibration_transition_count,
            "calibration_diagnostics": self.calibration_diagnostics_,
        }


# --------------------------------------------------------------------------
# Q family: capacity-controlled conditional Gaussians
# --------------------------------------------------------------------------
class NestedConditionalGaussian:
    """Conditional Gaussian with a fixed RFF basis on the state block.

    The state block ``[current, control_path, tau]`` receives a random Fourier
    feature expansion (median-heuristic bandwidth, identical for every model
    that shares the block and seed).  Optional extra conditioners (past
    states, filtered mode probabilities) enter as standardized *linear*
    columns, so nested comparisons never move the state representation or its
    bandwidth -- the exact confound that joint-RFF augmentation introduces.

    Mirrors ``toyoshima_transfer.StateConditionalGaussian`` conventions:
    conditional-variance head on the same design, shrunk residual correlation,
    and a single calibration scale fitted by the closed-form Gaussian optimum.
    """

    def __init__(
        self,
        *,
        n_features: int = 64,
        ridge: float = 1.0,
        shrinkage: float = 0.10,
        seed: int = 42,
        include_history: bool = False,
        include_modes: bool = False,
        include_extra_features: bool = False,
        mode_interactions: bool = True,
        variance_floor_scale: float = 1.0,
        variance_ridge: float = 20.0,
        variance_log_clip: float = 3.0,
    ) -> None:
        if (
            n_features < 4
            or ridge <= 0
            or not 0.0 <= shrinkage < 1.0
            or not np.isfinite(variance_floor_scale)
            or variance_floor_scale <= 0
            or variance_ridge <= 0
            or variance_log_clip <= 0
        ):
            raise ValueError("invalid nested conditional Gaussian settings")
        self.n_features = int(n_features)
        self.ridge = float(ridge)
        self.shrinkage = float(shrinkage)
        self.seed = int(seed)
        self.include_history = bool(include_history)
        self.include_modes = bool(include_modes)
        self.include_extra_features = bool(include_extra_features)
        self.mode_interactions = bool(mode_interactions)
        self.variance_ridge = float(variance_ridge)
        self.variance_log_clip = float(variance_log_clip)
        self.variance_floor_scale = float(variance_floor_scale)
        self.covariance_calibration_scale = 1.0
        self.calibration_transition_count = 0
        self.calibration_diagnostics_ = None
        self._fitted = False

    # ---- feature construction --------------------------------------------
    @staticmethod
    def _history_block(batch: TransitionBatch) -> np.ndarray:
        if batch.history.shape[1] < 1:
            raise ValueError("history model requires past states")
        return batch.history.reshape(batch.size, -1)

    def _state_block(self, batch: TransitionBatch) -> np.ndarray:
        return np.concatenate(
            (batch.current, batch.control_path, batch.tau_s[:, None]), axis=1)

    def _extra_block(self, batch: TransitionBatch) -> np.ndarray:
        parts = []
        if self.include_history:
            parts.append(self._history_block(batch))
        if self.include_modes:
            modes = getattr(batch, "mode_probabilities", None)
            if modes is None:
                raise ValueError(
                    "mode-aware model requires batch.mode_probabilities")
            modes = np.asarray(modes, dtype=np.float64)
            if modes.ndim != 2 or modes.shape[0] != batch.size:
                raise ValueError(
                    "mode probabilities must align with the transition batch")
            parts.append(modes)
            if self.mode_interactions:
                # mode-dependent linear response: pi_k * z lets the nested
                # regression modulate the state map by the filtered mode
                parts.append(
                    (modes[:, :, None] * batch.current[:, None, :])
                    .reshape(batch.size, -1))
        if self.include_extra_features:
            extras = getattr(batch, "extra_features", None)
            if extras is None:
                raise ValueError(
                    "extra-feature model requires batch.extra_features")
            extras = np.asarray(extras, dtype=np.float64)
            if extras.ndim != 2 or extras.shape[0] != batch.size:
                raise ValueError(
                    "extra features must align with the transition batch")
            parts.append(extras)
        if not parts:
            return np.empty((batch.size, 0), dtype=np.float64)
        return np.concatenate(parts, axis=1)

    def _rff(self, state: np.ndarray, *, fit: bool) -> np.ndarray:
        """Mirror of StateConditionalGaussian._rff on the state block only."""
        if fit:
            self.state_center = state.mean(axis=0)
            self.state_scale = state.std(axis=0)
            self.state_scale[self.state_scale < 1e-8] = 1.0
            standardized = (state - self.state_center) / self.state_scale
            rng = np.random.default_rng(self.seed)
            sample = standardized
            if len(sample) > 256:
                sample = sample[rng.choice(len(sample), size=256, replace=False)]
            gram = sample @ sample.T
            diagonal = np.diag(gram)
            distances = np.maximum(
                diagonal[:, None] + diagonal[None, :] - 2.0 * gram, 0.0)
            upper = distances[np.triu_indices(len(sample), k=1)]
            positive = upper[upper > 1e-12]
            median_distance = float(np.median(positive)) if len(positive) else 1.0
            self.rff_gamma = 1.0 / max(median_distance, 1e-8)
            self.rff_median_distance = median_distance
            self.state_weights = rng.normal(
                0.0, np.sqrt(2.0 * self.rff_gamma),
                size=(standardized.shape[1], self.n_features))
            self.state_phase = rng.uniform(
                0.0, 2.0 * np.pi, size=self.n_features)
            raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
                standardized @ self.state_weights + self.state_phase)
            self.phi_center = raw_phi.mean(axis=0)
            self.phi_scale = raw_phi.std(axis=0)
            self.phi_scale[self.phi_scale < 1e-8] = 1.0
            return (raw_phi - self.phi_center) / self.phi_scale
        standardized = (state - self.state_center) / self.state_scale
        raw_phi = np.sqrt(2.0 / self.n_features) * np.cos(
            standardized @ self.state_weights + self.state_phase)
        return (raw_phi - self.phi_center) / self.phi_scale

    def _design(self, batch: TransitionBatch, *, fit: bool) -> np.ndarray:
        state = self._state_block(batch)
        extra = self._extra_block(batch)
        features = self._rff(state, fit=fit)
        if extra.shape[1]:
            if fit:
                self.extra_center = extra.mean(axis=0)
                self.extra_scale = extra.std(axis=0)
                self.extra_scale[self.extra_scale < 1e-8] = 1.0
            extra = (extra - self.extra_center) / self.extra_scale
        return np.concatenate(
            (np.ones((batch.size, 1)), features, extra), axis=1)

    # ---- fit / score ------------------------------------------------------
    def fit(self, batch: TransitionBatch) -> "NestedConditionalGaussian":
        if batch.size < self.n_features:
            raise ValueError("too few transitions for the configured RFF model")
        design = self._design(batch, fit=True)
        self.components = int(batch.delta.shape[1])
        self.target_center = batch.delta.mean(axis=0)
        gram = design.T @ design
        penalty = self.ridge * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        system = gram + penalty
        self.mean_coef = np.linalg.solve(
            system, design.T @ (batch.delta - self.target_center))
        residual = batch.delta - self.target_center - design @ self.mean_coef
        self.var_floor = np.maximum(
            np.mean(residual * residual, axis=0)
            * 1e-4 * self.variance_floor_scale, 1e-8)
        log_target = np.log(residual * residual + self.var_floor)
        self.logvar_center = log_target.mean(axis=0)
        variance_penalty = self.variance_ridge * np.eye(design.shape[1])
        variance_penalty[0, 0] = 0.0
        self.logvar_coef = np.linalg.solve(
            gram + variance_penalty,
            design.T @ (log_target - self.logvar_center))
        log_var = self.logvar_center + self._clipped_logvar(design)
        variance = np.maximum(
            np.exp(np.clip(log_var, -30.0, 20.0)), self.var_floor)
        standardized_residual = residual / np.sqrt(variance)
        correlation = np.corrcoef(standardized_residual, rowvar=False)
        if np.ndim(correlation) == 0:
            correlation = np.ones((1, 1), dtype=np.float64)
        correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
        correlation = (correlation + correlation.T) * 0.5
        np.fill_diagonal(correlation, 1.0)
        correlation = (
            (1.0 - self.shrinkage) * correlation
            + self.shrinkage * np.eye(correlation.shape[0]))
        eigenvalues = np.linalg.eigvalsh(correlation)
        if eigenvalues.min() <= 1e-8:
            correlation += np.eye(len(correlation)) * (
                1e-8 - eigenvalues.min() + 1e-8)
            scale = np.sqrt(np.diag(correlation))
            correlation /= scale[:, None] * scale[None, :]
        self.correlation_matrix = correlation
        self.correlation_cholesky = np.linalg.cholesky(correlation)
        self.correlation_logdet = float(
            2.0 * np.log(np.diag(self.correlation_cholesky)).sum())
        self.correlation_condition_number = float(np.linalg.cond(correlation))
        self.effective_degrees_of_freedom = float(
            np.trace(np.linalg.solve(system, gram)))
        self.ridge_system_condition_number = float(np.linalg.cond(system))
        self._fitted = True
        return self

    def _clipped_logvar(self, design: np.ndarray) -> np.ndarray:
        """Log-variance head output, bounded around the training mean level.

        The log-variance target is extremely noisy (log of squared residuals);
        without this bound a handful of held-out points can drive the head to
        near-zero predicted variance and dominate any NLL comparison.
        """
        log_var = design @ self.logvar_coef
        return np.clip(
            log_var, -self.variance_log_clip, self.variance_log_clip)

    def predict_mean(self, batch: TransitionBatch) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the nested conditional model before predicting")
        return self.target_center + self._design(
            batch, fit=False) @ self.mean_coef

    def score_nll_terms(
        self,
        batch: TransitionBatch,
        *,
        covariance_spectrum_sample_count: int = 0,
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the nested conditional model before scoring")
        design = self._design(batch, fit=False)
        prediction = self.target_center + design @ self.mean_coef
        residual = batch.delta - prediction
        log_var = self.logvar_center + self._clipped_logvar(design)
        raw_variance = np.exp(np.clip(log_var, -30.0, 20.0))
        floor_hit = raw_variance < self.var_floor
        scale = max(
            float(self.covariance_calibration_scale),
            np.finfo(np.float64).tiny)
        variance = np.maximum(raw_variance, self.var_floor) * scale
        scales = np.sqrt(variance)
        standardized = residual / scales
        whitened = np.linalg.solve(self.correlation_cholesky, standardized.T).T
        quadratic = np.sum(whitened * whitened, axis=1)
        logdet = self.correlation_logdet + 2.0 * np.log(scales).sum(axis=1)
        constant = np.full(batch.size, self.components * _LOG_2PI)
        return {
            "prediction": prediction,
            "residual": residual,
            "standardized_residual": standardized,
            "whitened_residual": whitened,
            "variance_floor_hit": floor_hit,
            "conditional_covariance_eigenvalues": None,
            "mahalanobis_squared": quadratic,
            "logdet_covariance": logdet,
            "normalization_constant": constant,
            "nll_quadratic_term": 0.5 * quadratic,
            "nll_logdet_term": 0.5 * logdet,
            "nll_constant_term": 0.5 * constant,
            "nll_per_transition": 0.5 * (quadratic + logdet + constant),
        }

    def calibrate(
        self, batch: TransitionBatch, *, seed: int = 42
    ) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the nested conditional model before calibration")
        if batch.size < 1:
            raise ValueError("calibration batch must contain transitions")
        self.covariance_calibration_scale = 1.0
        terms = self.score_nll_terms(batch)
        scale = max(
            float(terms["mahalanobis_squared"].mean() / self.components), 1e-8)
        self.covariance_calibration_scale = scale
        self.calibration_transition_count = int(batch.size)
        self.calibration_diagnostics_ = {
            "covariance_calibration_scale": scale,
            "calibration_transition_count": int(batch.size),
            "calibration_mean_nll_after": float(
                self.score_nll_terms(batch)["nll_per_transition"].mean()),
        }
        return self.calibration_diagnostics_

    def fit_diagnostics(self) -> dict[str, Any]:
        if not self._fitted:
            raise RuntimeError("fit the nested conditional model before diagnostics")
        return {
            "model": "nested_conditional_gaussian",
            "include_history": self.include_history,
            "include_modes": self.include_modes,
            "rff_feature_count": self.n_features,
            "rff_gamma": float(self.rff_gamma),
            "rff_median_squared_distance": float(self.rff_median_distance),
            "ridge": self.ridge,
            "shrinkage": self.shrinkage,
            "design_columns": int(self.mean_coef.shape[0]),
            "effective_degrees_of_freedom": self.effective_degrees_of_freedom,
            "ridge_system_condition_number": self.ridge_system_condition_number,
            "correlation_condition_number": self.correlation_condition_number,
            "variance_floor_hit_fraction_train": None,
            "covariance_calibration_scale": self.covariance_calibration_scale,
            "calibration_transition_count": self.calibration_transition_count,
            "calibration_diagnostics": self.calibration_diagnostics_,
        }


class ModeAwareConditionalGaussian(StateConditionalGaussian):
    """RFF conditional Gaussian that can consume filtered mode probabilities."""

    def __init__(self, *, include_modes: bool = True, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.include_modes = bool(include_modes)

    def _raw_features(self, batch: TransitionBatch) -> np.ndarray:
        parts = [batch.current, batch.control_path, batch.tau_s[:, None]]
        if self.include_history:
            if batch.history.shape[1] < 1:
                raise ValueError("history model requires past states")
            parts.insert(1, batch.history.reshape(batch.size, -1))
        if self.include_modes:
            modes = getattr(batch, "mode_probabilities", None)
            if modes is None:
                raise ValueError(
                    "mode-aware model requires batch.mode_probabilities")
            modes = np.asarray(modes, dtype=np.float64)
            if modes.ndim != 2 or modes.shape[0] != batch.size:
                raise ValueError(
                    "mode probabilities must align with the transition batch")
            parts.append(modes)
        return np.concatenate(parts, axis=1)

    def fit_diagnostics(self) -> dict[str, Any]:
        diagnostics = super().fit_diagnostics()
        diagnostics["include_modes"] = self.include_modes
        diagnostics["model"] = "mode_aware_conditional_gaussian"
        return diagnostics


# --------------------------------------------------------------------------
# ladder runner
# --------------------------------------------------------------------------
def _score_summary(
    scores: np.ndarray,
    batch: TransitionBatch,
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any]:
    recording_ids = batch.recording_ids
    summary = _tt.summarize_scores(
        scores,
        batch.trial_ids,
        draws=bootstrap_draws,
        seed=seed,
        output_dimension=int(batch.delta.shape[1]),
        recording_ids=recording_ids,
    )
    summary["score_definition"] = (
        "teacher-forced conditional NLL of the tau-step increment in nats per "
        "transition on held-out test transitions"
    )
    return summary


def salt_phase_features(
    row: Any, frame_indices: np.ndarray, total_frames: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Salt-stimulus phase conditioners, computable at the prediction moment.

    Returns ``(phase_only, phase_time)`` feature arrays for the given
    occurrence timestamps: ``[sin, cos]`` of the stimulus phase, and the same
    plus the elapsed-frame fraction.  The period and first-frame fields are
    read from either the prefixed (``source_*``) or unprefixed manifest
    columns; a missing or non-positive period is an error, never a constant
    feature block.
    """
    def _manifest_float(*names: str) -> float:
        for name in names:
            value = row.get(name)
            if value not in (None, ""):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return 0.0

    first_frame = _manifest_float(
        "stimulus_first_frame", "source_stimulus_first_frame")
    period_frames = _manifest_float(
        "stimulus_period_frames", "source_stimulus_period_frames")
    if period_frames <= 0:
        raise ValueError(
            "manifest has no positive stimulus period "
            "(stimulus_period_frames/source_stimulus_period_frames)")
    frame = np.asarray(frame_indices, dtype=np.float64)
    angle = 2.0 * np.pi * np.mod(frame - first_frame, period_frames) / period_frames
    elapsed = frame / max(float(total_frames), 1.0)
    phase_only = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    phase_time = np.stack([np.sin(angle), np.cos(angle), elapsed], axis=1)
    return phase_only, phase_time


def _per_block_mean_gain(gain: np.ndarray, batch: TransitionBatch) -> list:
    """Per-trial-block mean gain, so within-recording stability is visible."""
    blocks = np.asarray(batch.trial_ids)
    valid = np.isfinite(gain) & (blocks >= 0)
    result = []
    for label in np.unique(blocks[valid]):
        selected = valid & (blocks == label)
        result.append(
            [int(label), float(gain[selected].mean()), int(selected.sum())])
    return result


def summarize_nll_gain(
    left_scores: np.ndarray,
    right_scores: np.ndarray,
    batch: TransitionBatch,
    *,
    definition: str,
    bootstrap_draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Gain = NLL(left) - NLL(right) on identical test transitions."""
    left = np.asarray(left_scores, dtype=np.float64)
    right = np.asarray(right_scores, dtype=np.float64)
    if left.shape != right.shape or len(left) != batch.size:
        raise ValueError("gain contrasts require identical test transitions")
    gain = left - right
    summary = _tt.summarize_scores(
        gain,
        batch.trial_ids,
        draws=bootstrap_draws,
        seed=seed,
        output_dimension=int(batch.delta.shape[1]),
        recording_ids=batch.recording_ids,
    )
    summary["definition"] = definition
    summary["interpretation"] = (
        "positive means the right model lowers held-out conditional NLL")
    summary["per_trial_block_mean_gain"] = _per_block_mean_gain(gain, batch)
    return summary


def summarize_mean_error_gain(
    left_errors: np.ndarray,
    right_errors: np.ndarray,
    batch: TransitionBatch,
    *,
    definition: str,
    bootstrap_draws: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Variance-model-free gain: squared conditional-mean error difference.

    ``gain = MSE(left) - MSE(right)`` summed over components per transition;
    unlike the NLL contrast this cannot be driven by covariance hedging.
    """
    left = np.asarray(left_errors, dtype=np.float64)
    right = np.asarray(right_errors, dtype=np.float64)
    if left.shape != right.shape or len(left) != batch.size:
        raise ValueError("gain contrasts require identical test transitions")
    gain = left - right
    summary = _tt.summarize_scores(
        gain,
        batch.trial_ids,
        draws=bootstrap_draws,
        seed=seed,
        output_dimension=int(batch.delta.shape[1]),
        recording_ids=batch.recording_ids,
    )
    summary["definition"] = definition
    summary["interpretation"] = (
        "positive means the right model has lower held-out squared "
        "conditional-mean error")
    summary["per_trial_block_mean_gain"] = _per_block_mean_gain(gain, batch)
    return summary


@dataclass(frozen=True)
class LadderConfig:
    rff_features: int = 64
    ridge: float = 1.0
    shrinkage: float = 0.10
    seed: int = 42
    n_modes: int = 4
    gmm_clusters: int = 6
    stickiness: float = 20.0
    bootstrap_draws: int = 250
    variance_floor_scale: float = 1.0
    include_history_in_gmm: bool = True
    joint_rff_sensitivity: bool = True
    ridge_grid: tuple[float, ...] = (1.0, 10.0, 50.0, 200.0)
    variance_ridge: float = 100.0
    variance_log_clip: float = 3.0
    switching_em_iterations: int = 12
    switching_restarts: int = 4


def run_model_ladder(
    train: TransitionBatch,
    calibration: TransitionBatch,
    test: TransitionBatch,
    filter_train: TransitionBatch,
    filter_calibration: TransitionBatch,
    filter_test: TransitionBatch,
    config: LadderConfig | None = None,
    *,
    seed_offset: int = 0,
    extra_conditioner=None,
) -> dict[str, Any]:
    """Fit M0-M4 and the Q0/QH/QS/QHS factorial; score on the same test set.

    ``extra_conditioner`` (optional callable on a TransitionBatch, returning a
    finite ``(transitions, p)`` array) adds the phase/time-conditioned
    quadrants ``QP`` and ``QPH``: the conditioner must be computable from
    information available at the prediction moment (stimulus phase and
    elapsed time are; future observations are not).
    """
    config = config or LadderConfig()
    for name, batch in (
        ("train", train), ("calibration", calibration), ("test", test)):
        if batch.lag_frames != test.lag_frames:
            raise ValueError(f"{name} batch lag differs from the test lag")
        if batch.delta.shape[1] != test.delta.shape[1]:
            raise ValueError(f"{name} batch component count differs from test")
    for name, batch in (
        ("filter_train", filter_train),
        ("filter_calibration", filter_calibration),
        ("filter_test", filter_test),
    ):
        if batch.lag_frames != 1:
            raise ValueError(f"{name} must contain one-step transitions")
    digest = batch_digest(test)
    seed = config.seed + seed_offset
    results: dict[str, Any] = {
        "test_transition_digest": digest,
        "test_transition_count": int(test.size),
        "lag_frames": int(test.lag_frames),
        "actual_tau_s": float(test.tau_s[0]),
        "config": {
            "rff_features": config.rff_features,
            "ridge": config.ridge,
            "ridge_grid": list(config.ridge_grid),
            "variance_ridge": config.variance_ridge,
            "variance_log_clip": config.variance_log_clip,
            "shrinkage": config.shrinkage,
            "seed": seed,
            "n_modes": config.n_modes,
            "gmm_clusters": config.gmm_clusters,
            "stickiness": config.stickiness,
            "bootstrap_draws": config.bootstrap_draws,
            "variance_floor_scale": config.variance_floor_scale,
            "include_history_in_gmm": config.include_history_in_gmm,
        },
        "models": {},
        "contrasts": {},
    }

    switching = CausalSwitchingAR(
        n_modes=config.n_modes,
        ridge=config.ridge,
        shrinkage=config.shrinkage,
        stickiness=config.stickiness,
        seed=seed,
        em_iterations=config.switching_em_iterations,
        n_restarts=config.switching_restarts,
        state_dependent_variance=False,
        variance_floor_scale=config.variance_floor_scale,
    ).fit(filter_train)
    switching_filtered = {
        "train": switching.filter(filter_train),
        "calibration": switching.filter(filter_calibration),
        "test": switching.filter(filter_test),
    }
    results["switching"] = switching.fit_diagnostics()
    results["switching"]["filter_coverage"] = {
        name: {
            "covered_positions": int(len(filtered.positions)),
            "first_position": int(filtered.positions[0]),
            "last_position": int(filtered.positions[-1]),
        }
        for name, filtered in switching_filtered.items()
    }
    switching_variance = CausalSwitchingAR(
        n_modes=config.n_modes,
        ridge=config.ridge,
        shrinkage=config.shrinkage,
        stickiness=config.stickiness,
        seed=seed,
        em_iterations=config.switching_em_iterations,
        n_restarts=config.switching_restarts,
        state_dependent_variance=True,
        variance_floor_scale=config.variance_floor_scale,
        variance_ridge=config.variance_ridge,
        variance_log_clip=2.0,
    ).fit(filter_train)

    models: dict[str, Any] = {}

    def record(
        name: str,
        scores: np.ndarray,
        terms: dict[str, Any],
        diagnostics: dict[str, Any],
        *,
        scored_batch: Any | None = None,
        mean_error: np.ndarray | None = None,
    ) -> np.ndarray:
        batch_used = test if scored_batch is None else scored_batch
        if len(scores) != batch_used.size:
            raise RuntimeError(
                f"{name} scored {len(scores)} transitions, "
                f"test has {batch_used.size}")
        if batch_digest(batch_used) != digest:
            raise RuntimeError(f"{name} scored a different test batch")
        summary = _score_summary(
            scores, test,
            bootstrap_draws=config.bootstrap_draws, seed=seed)
        summary["nll_decomposition"] = _tt.summarize_nll_terms(
            terms, int(test.delta.shape[1]))
        summary["fit_diagnostics"] = diagnostics
        if mean_error is not None:
            if mean_error.shape != (test.size,):
                raise RuntimeError(
                    f"{name} mean error does not align with test transitions")
            summary["mean_squared_error"] = _score_summary(
                mean_error, test,
                bootstrap_draws=config.bootstrap_draws, seed=seed)
        models[name] = {
            "summary": summary, "scores": scores, "mean_error": mean_error}
        return scores

    def select_ridge(build, fit_batch, calibration_batch):
        """Pick the ridge with the lowest calibration NLL (each variant tunes)."""
        best = None
        for ridge in config.ridge_grid:
            candidate = build(float(ridge))
            candidate.fit(fit_batch)
            candidate.calibrate(calibration_batch)
            calibration_nll = float(
                candidate.score_nll_terms(
                    calibration_batch)["nll_per_transition"].mean())
            if best is None or calibration_nll < best[0]:
                best = (calibration_nll, candidate, float(ridge))
        return best[1], best[2]

    def mean_error_of(batch, predicted_mean: np.ndarray) -> np.ndarray:
        return ((batch.delta - predicted_mean) ** 2).sum(axis=1)

    # ---- ladder models ----------------------------------------------------
    m0, m0_ridge = select_ridge(
        lambda r: LinearConditionalGaussian(
            ridge=r, shrinkage=config.shrinkage, include_history=False,
            variance_floor_scale=config.variance_floor_scale),
        train, calibration)
    m0_terms = m0.score_nll_terms(test)
    m0_diagnostics = m0.fit_diagnostics()
    m0_diagnostics["selected_ridge"] = m0_ridge
    m0_diagnostics["segment_mean_squared_error"] = {
        "train": float(mean_error_of(train, m0.predict_mean(train)).mean()),
        "calibration": float(
            mean_error_of(calibration, m0.predict_mean(calibration)).mean()),
        "test": float(mean_error_of(test, m0.predict_mean(test)).mean()),
    }
    m0_diagnostics["segment_mean_squared_error_note"] = (
        "affine baseline error by segment; test/train > 1 indicates a "
        "distribution shift across the chronological split")
    record("M0_affine_ar", m0_terms["nll_per_transition"], m0_terms,
           m0_diagnostics,
           mean_error=mean_error_of(test, m0.predict_mean(test)))

    m0h, m0h_ridge = select_ridge(
        lambda r: LinearConditionalGaussian(
            ridge=r, shrinkage=config.shrinkage, include_history=True,
            variance_floor_scale=config.variance_floor_scale),
        train, calibration)
    m0h_terms = m0h.score_nll_terms(test)
    m0h_diagnostics = m0h.fit_diagnostics()
    m0h_diagnostics["selected_ridge"] = m0h_ridge
    record("M0H_affine_history", m0h_terms["nll_per_transition"], m0h_terms,
           m0h_diagnostics,
           mean_error=mean_error_of(test, m0h.predict_mean(test)))

    m1, m1_ridge = select_ridge(
        lambda r: StateConditionalGaussian(
            n_features=config.rff_features,
            ridge=r,
            shrinkage=config.shrinkage,
            seed=seed,
            include_history=False,
            variance_floor_scale=config.variance_floor_scale,
            covariance_mode="conditional_variance"),
        train, calibration)
    m1_terms = m1.score_nll_terms(test)
    m1_diagnostics = m1.fit_diagnostics()
    m1_diagnostics["selected_ridge"] = m1_ridge
    record("M1_state_dependent_diffusion",
           m1_terms["nll_per_transition"], m1_terms, m1_diagnostics,
           mean_error=mean_error_of(test, m1.predict_mean(test)))

    m2, m2_ridge = select_ridge(
        lambda r: MixtureOfExpertsGaussian(
            n_clusters=config.gmm_clusters,
            ridge=r,
            shrinkage=config.shrinkage,
            seed=seed,
            include_history=config.include_history_in_gmm,
            variance_floor_scale=config.variance_floor_scale),
        train, calibration)
    m2_terms = m2.score_nll_terms(test)
    m2_diagnostics = m2.fit_diagnostics()
    m2_diagnostics["selected_ridge"] = m2_ridge
    record("M2_history_conditional_gmm",
           m2_terms["nll_per_transition"], m2_terms, m2_diagnostics,
           mean_error=mean_error_of(test, m2.predict_mean(test)))

    switching.calibrate(calibration, switching_filtered["calibration"])
    m3_terms = switching.score_nll_terms(test, switching_filtered["test"])
    m3_mixture_mean = (
        m3_terms["component_weights"][:, :, None] * m3_terms["prediction"]
    ).sum(axis=1)
    record("M3_causal_rslds", m3_terms["nll_per_transition"], m3_terms,
           switching.fit_diagnostics(),
           mean_error=mean_error_of(test, m3_mixture_mean))

    switching_variance.calibrate(calibration, switching_filtered["calibration"])
    m4_terms = switching_variance.score_nll_terms(
        test, switching_filtered["test"])
    m4_mixture_mean = (
        m4_terms["component_weights"][:, :, None] * m4_terms["prediction"]
    ).sum(axis=1)
    record("M4_switching_state_dependent_diffusion",
           m4_terms["nll_per_transition"], m4_terms,
           switching_variance.fit_diagnostics(),
           mean_error=mean_error_of(test, m4_mixture_mean))

    # ---- capacity-controlled factorial (nested design) --------------------
    def augmented(batch: TransitionBatch, filtered: FilteredModes) -> AugmentedBatch:
        return AugmentedBatch(
            batch, filtered.at(batch.start_occurrence_indices))

    def quadrant_batches(include_modes: bool):
        if not include_modes:
            return train, calibration, test
        return (
            augmented(train, switching_filtered["train"]),
            augmented(calibration, switching_filtered["calibration"]),
            augmented(test, switching_filtered["test"]),
        )

    quadrants = {
        "Q0_state": dict(include_history=False, include_modes=False),
        "QH_state_history": dict(include_history=True, include_modes=False),
        "QS_state_modes": dict(include_history=False, include_modes=True),
        "QHS_state_modes_history": dict(include_history=True, include_modes=True),
    }
    quadrant_scores: dict[str, np.ndarray] = {}
    for name, flags in quadrants.items():
        fit_batch, calibrate_batch, score_batch = quadrant_batches(
            flags["include_modes"])
        model, selected_ridge = select_ridge(
            lambda r: NestedConditionalGaussian(
                n_features=config.rff_features,
                ridge=r,
                shrinkage=config.shrinkage,
                seed=seed,
                variance_floor_scale=config.variance_floor_scale,
                variance_ridge=config.variance_ridge,
                variance_log_clip=config.variance_log_clip,
                **flags),
            fit_batch, calibrate_batch)
        terms = model.score_nll_terms(score_batch)
        diagnostics = model.fit_diagnostics()
        diagnostics["selected_ridge"] = selected_ridge
        quadrant_scores[name] = record(
            name, terms["nll_per_transition"], terms, diagnostics,
            scored_batch=score_batch,
            mean_error=mean_error_of(score_batch, model.predict_mean(score_batch)))

    # ---- phase/time-conditioned controls (non-stationarity absorbers) -----
    if extra_conditioner is not None:
        if callable(extra_conditioner):
            conditioners: dict[str, Any] = {"phase": extra_conditioner}
        else:
            conditioners = {str(k): v for k, v in dict(extra_conditioner).items()}
        if not conditioners:
            raise ValueError("extra_conditioner mapping is empty")

        def conditioned(batch: TransitionBatch, conditioner) -> AugmentedBatch:
            extras = np.asarray(conditioner(batch), dtype=np.float64)
            if (extras.ndim != 2 or extras.shape[0] != batch.size
                    or not np.isfinite(extras).all()):
                raise ValueError(
                    "extra conditioner must return a finite "
                    "(transitions, features) array")
            return AugmentedBatch(batch, None, extras)

        for key, conditioner in conditioners.items():
            phase_batches = {
                "train": conditioned(train, conditioner),
                "calibration": conditioned(calibration, conditioner),
                "test": conditioned(test, conditioner),
            }
            for include_history in (False, True):
                name = (
                    f"QPH_state_{key}_history" if include_history
                    else f"QP_state_{key}")
                model, selected_ridge = select_ridge(
                    lambda r: NestedConditionalGaussian(
                        n_features=config.rff_features,
                        ridge=r,
                        shrinkage=config.shrinkage,
                        seed=seed,
                        include_history=include_history,
                        include_modes=False,
                        include_extra_features=True,
                        variance_floor_scale=config.variance_floor_scale,
                        variance_ridge=config.variance_ridge,
                        variance_log_clip=config.variance_log_clip),
                    phase_batches["train"], phase_batches["calibration"])
                terms = model.score_nll_terms(phase_batches["test"])
                diagnostics = model.fit_diagnostics()
                diagnostics["selected_ridge"] = selected_ridge
                record(
                    name, terms["nll_per_transition"], terms, diagnostics,
                    scored_batch=phase_batches["test"],
                    mean_error=mean_error_of(
                        phase_batches["test"],
                        model.predict_mean(phase_batches["test"])))
        results["phase_conditioner_columns"] = {
            key: int(np.asarray(conditioner(test)).shape[1])
            for key, conditioner in conditioners.items()
        }
        results["phase_conditioner_note"] = (
            "extra conditioner features must be computable at the prediction "
            "moment; the CLI supplies salt-stimulus phase (periodic, "
            "extrapolable) and a phase+elapsed-time variant (the elapsed-time "
            "trend does not extrapolate across a chronological split)"
        )

    if config.joint_rff_sensitivity:
        sensitivity: dict[str, Any] = {}
        sensitivity_scores: dict[str, np.ndarray] = {}
        for name, flags in quadrants.items():
            fit_batch, calibrate_batch, score_batch = quadrant_batches(
                flags["include_modes"])
            model, selected_ridge = select_ridge(
                lambda r: ModeAwareConditionalGaussian(
                    n_features=config.rff_features,
                    ridge=r,
                    shrinkage=config.shrinkage,
                    seed=seed,
                    variance_floor_scale=config.variance_floor_scale,
                    covariance_mode="conditional_variance",
                    **flags),
                fit_batch, calibrate_batch)
            terms = model.score_nll_terms(score_batch)
            scores = terms["nll_per_transition"]
            if len(scores) != test.size or batch_digest(score_batch) != digest:
                raise RuntimeError(
                    f"joint-RFF sensitivity {name} scored a different "
                    f"test batch")
            sensitivity_scores[name] = scores
            diagnostics = model.fit_diagnostics()
            diagnostics["selected_ridge"] = selected_ridge
            sensitivity[name] = {
                "summary": _score_summary(
                    scores, test,
                    bootstrap_draws=config.bootstrap_draws, seed=seed),
                "fit_diagnostics": diagnostics,
            }

        def sensitivity_contrast(
            left: str, right: str, definition: str
        ) -> dict[str, Any]:
            summary = summarize_nll_gain(
                sensitivity_scores[left], sensitivity_scores[right], test,
                definition=definition,
                bootstrap_draws=config.bootstrap_draws, seed=seed)
            summary["left_model"] = left
            summary["right_model"] = right
            return summary

        results["joint_rff_sensitivity"] = {
            "note": (
                "extra conditioners enter the RFF input block jointly, so the "
                "kernel bandwidth differs across quadrants; reported only as "
                "a robustness check for the nested factorial"
            ),
            "models": sensitivity,
            "delta_history": sensitivity_contrast(
                "Q0_state", "QH_state_history", "Q0 - QH (joint RFF)"),
            "delta_modes": sensitivity_contrast(
                "Q0_state", "QS_state_modes", "Q0 - QS (joint RFF)"),
            "delta_history_given_modes": sensitivity_contrast(
                "QS_state_modes", "QHS_state_modes_history",
                "QS - QHS (joint RFF)"),
        }

    results["models"] = {
        name: {
            "summary": entry["summary"],
            "nll_per_transition": entry["scores"].tolist(),
            "mean_error_per_transition": (
                None if entry["mean_error"] is None
                else entry["mean_error"].tolist()),
        }
        for name, entry in models.items()
    }

    def contrast(left: str, right: str, definition: str) -> dict[str, Any]:
        nll = summarize_nll_gain(
            models[left]["scores"], models[right]["scores"], test,
            definition=definition,
            bootstrap_draws=config.bootstrap_draws,
            seed=seed,
        )
        result = {"left_model": left, "right_model": right, "nll": nll}
        left_error = models[left]["mean_error"]
        right_error = models[right]["mean_error"]
        if left_error is not None and right_error is not None:
            result["mean_error"] = summarize_mean_error_gain(
                left_error, right_error, test,
                definition=definition + " (squared conditional-mean error)",
                bootstrap_draws=config.bootstrap_draws,
                seed=seed,
            )
        return result

    results["contrasts"] = {
        "delta_history": contrast(
            "Q0_state", "QH_state_history",
            "state-only NLL minus state-plus-history NLL (Q0 - QH)",
        ),
        "delta_history_affine": contrast(
            "M0_affine_ar", "M0H_affine_history",
            "affine state-only NLL minus affine state-plus-history NLL "
            "(M0 - M0H): the robust low-capacity history control",
        ),
        "delta_modes": contrast(
            "Q0_state", "QS_state_modes",
            "state-only NLL minus state-plus-filtered-modes NLL (Q0 - QS)",
        ),
        "delta_history_given_modes": contrast(
            "QS_state_modes", "QHS_state_modes_history",
            "modes NLL minus modes-plus-history NLL (QS - QHS): residual "
            "history information after conditioning on causal modes",
        ),
        "delta_modes_given_history": contrast(
            "QH_state_history", "QHS_state_modes_history",
            "history NLL minus history-plus-modes NLL (QH - QHS)",
        ),
        "delta_switching_vs_affine": contrast(
            "M0_affine_ar", "M3_causal_rslds",
            "affine-AR NLL minus causal-switching NLL (M0 - M3)",
        ),
        "delta_diffusion": contrast(
            "M0_affine_ar", "M1_state_dependent_diffusion",
            "affine-AR NLL minus state-dependent-diffusion NLL (M0 - M1)",
        ),
        "delta_switching_diffusion": contrast(
            "M3_causal_rslds", "M4_switching_state_dependent_diffusion",
            "switching NLL minus switching-plus-state-dependent-diffusion "
            "NLL (M3 - M4)",
        ),
    }
    if extra_conditioner is not None:
        if callable(extra_conditioner):
            conditioner_keys = ["phase"]
        else:
            conditioner_keys = [str(k) for k in dict(extra_conditioner)]
        for key in conditioner_keys:
            results["contrasts"].update({
                f"delta_{key}": contrast(
                    "Q0_state", f"QP_state_{key}",
                    f"state-only NLL minus state-plus-{key} NLL "
                    f"(Q0 - QP_{key}): how much slow structure the state "
                    f"misses"),
                f"delta_history_given_{key}": contrast(
                    f"QP_state_{key}", f"QPH_state_{key}_history",
                    f"{key} NLL minus {key}-plus-history NLL "
                    f"(QP_{key} - QPH_{key}): residual history information "
                    f"after absorbing slow non-stationarity"),
                f"delta_{key}_given_history": contrast(
                    "QH_state_history", f"QPH_state_{key}_history",
                    f"history NLL minus history-plus-{key} NLL "
                    f"(QH - QPH_{key})"),
            })
    return results

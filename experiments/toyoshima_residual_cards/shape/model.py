"""Zero-mean X-gated covariance mixture for H_shape.

The family is fixed by the frozen shape protocol: K=2 components with component
means ``[mu_x, 0]``, zero X-error cross covariance, full SPD ``Sigma_xx`` and
full SPD ``Sigma_ee``.  The conditional error mean is therefore exactly zero for
every X, and X can only change the gate weights of two fixed residual covariance
matrices.

Pure numeric module: no dataset and no file access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from experiments.toyoshima_residual_cards.mean.model import WeightedStandardizer

ETA_GRID = (0.05, 0.10, 0.25, 0.50, 1.00)
SEEDS = tuple(range(8))
COMPONENTS = 2
MAX_ITERATIONS = 500
CONVERGENCE_TOLERANCE = 1e-8
PI_BOUNDS = (0.05, 0.95)


class ShapeError(RuntimeError):
    """A shape-fit failure with a machine-readable status."""

    def __init__(self, message: str, *, status: str,
                 context: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = str(status)
        self.context = dict(context or {})


def _as_matrix(values: Any, name: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ShapeError(f"{name} must be a non-empty matrix", status="invalid_matrix",
                         context={"name": name, "shape": list(matrix.shape)})
    if not np.isfinite(matrix).all():
        raise ShapeError(f"{name} contains non-finite values", status="nonfinite_input",
                         context={"name": name})
    return matrix


def _normalized_weights(weights: Any, n_rows: int) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.shape[0] != n_rows:
        raise ShapeError("weights must have one value per row", status="invalid_weights")
    if not np.isfinite(array).all() or np.any(array <= 0.0):
        raise ShapeError("weights must be finite and positive", status="invalid_weights")
    total = float(array.sum())
    return array / total


def zero_centered_rms(errors: Any, weights: Any) -> np.ndarray:
    """Shared per-coordinate RMS of the residual rows; never recentered."""
    e = _as_matrix(errors, "errors")
    w = _normalized_weights(weights, e.shape[0])
    second = np.sum((e * e) * w[:, None], axis=0)
    if not np.isfinite(second).all():
        raise ShapeError("non-finite source second moment",
                         status="nonfinite_source_second_moment",
                         context={"rows": int(e.shape[0])})
    rms = np.sqrt(np.maximum(second, 0.0))
    return np.where(rms == 0.0, 1.0, rms)


def _log_normal(values: np.ndarray, mean: np.ndarray,
                covariance: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    dimension = values.shape[1]
    cholesky = np.linalg.cholesky(covariance)
    diff = values - np.broadcast_to(mean, values.shape)
    solved = np.linalg.solve(cholesky, diff.T).T
    log_det = 2.0 * float(np.sum(np.log(np.diag(cholesky))))
    return -0.5 * (dimension * math.log(2.0 * math.pi) + log_det
                   + np.sum(solved * solved, axis=1))


def _logsumexp(values: np.ndarray, axis: int) -> np.ndarray:
    peak = np.max(values, axis=axis, keepdims=True)
    total = peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))
    return np.squeeze(total, axis=axis)


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


def kmeanspp_labels(features: np.ndarray, weights: np.ndarray, seed: int,
                    components: int = COMPONENTS) -> np.ndarray | None:
    """Frozen weighted k-means++ start on standardized X only.

    First center proportional to row weight, later centers proportional to
    ``weight * nearest-distance^2``; exact distance ties assign to component 0.
    An empty component or an all-zero distance mass invalidates the start.
    """
    x = np.asarray(features, dtype=np.float64)
    w = _normalized_weights(weights, x.shape[0])
    rng = np.random.Generator(np.random.PCG64(seed))
    probability = w / w.sum()
    if not np.isfinite(probability).all() or probability.sum() <= 0.0:
        return None
    centers = [x[int(rng.choice(x.shape[0], p=probability))]]
    distances = np.sum((x - centers[0]) ** 2, axis=1)
    mass = w * distances
    total = float(mass.sum())
    if not math.isfinite(total) or total <= 0.0:
        return None
    centers.append(x[int(rng.choice(x.shape[0], p=mass / total))])
    distance_matrix = np.stack(
        [np.sum((x - center) ** 2, axis=1) for center in centers], axis=1)
    labels = np.argmin(distance_matrix, axis=1)
    if len(set(int(label) for label in labels)) < components:
        return None
    return labels


@dataclass(frozen=True)
class ShapeMixture:
    """Fitted zero-mean X-gated covariance mixture in standardized coordinates."""

    pi: np.ndarray
    mu_x: np.ndarray
    cov_xx: np.ndarray
    cov_ee: np.ndarray
    feature: WeightedStandardizer
    output_scale: np.ndarray
    eta: float
    seed: int
    diagnostics: Mapping[str, Any]

    @property
    def components(self) -> int:
        return int(self.pi.size)

    def _standardized(self, values: Any) -> np.ndarray:
        return self.feature.transform(values)

    def gate_weights(self, values: Any) -> np.ndarray:
        x_z = self._standardized(values)
        logs = np.column_stack([
            math.log(float(self.pi[k])) + _log_normal(x_z, self.mu_x[k], self.cov_xx[k])
            for k in range(self.components)])
        return _softmax(logs)

    def standardized_conditional_covariance(self, values: Any) -> np.ndarray:
        """Gate-weighted mixture covariance in standardized error units."""
        gates = self.gate_weights(values)
        return np.einsum("nk,kyz->nyz", gates, self.cov_ee)

    def conditional_covariance(self, values: Any) -> np.ndarray:
        """Gate-weighted mixture covariance of the raw error (scale applied twice)."""
        gates = self.gate_weights(values)
        standardized = np.einsum("nk,kyz->nyz", gates, self.cov_ee)
        scale = self.output_scale
        return standardized * scale[None, :, None] * scale[None, None, :]

    def log_density(self, features: Any, errors: Any) -> np.ndarray:
        """Raw-coordinate log density ``log q(e|x)`` with the output Jacobian."""
        x_z = self._standardized(features)
        e_z = np.asarray(errors, dtype=np.float64) / self.output_scale[None, :]
        log_gate = np.column_stack([
            math.log(float(self.pi[k])) + _log_normal(x_z, self.mu_x[k], self.cov_xx[k])
            for k in range(self.components)])
        log_gate = log_gate - _logsumexp(log_gate, axis=1)[:, None]
        density = np.column_stack([
            _log_normal(e_z, np.zeros(self.cov_ee[k].shape[0], dtype=np.float64),
                        self.cov_ee[k])
            for k in range(self.components)])
        log_q = _logsumexp(log_gate + density, axis=1)
        return log_q - float(np.sum(np.log(self.output_scale)))

    def nll(self, features: Any, errors: Any) -> np.ndarray:
        return -0.5 * self.log_density(features, errors)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema": "toyoshima_residual_cards_shape_mixture_v1",
            "pi": self.pi.tolist(),
            "mu_x": self.mu_x.tolist(),
            "cov_xx": self.cov_xx.tolist(),
            "cov_ee": self.cov_ee.tolist(),
            "feature": self.feature.to_json_dict(),
            "output_scale": self.output_scale.tolist(),
            "eta": float(self.eta),
            "seed": int(self.seed),
            "diagnostics": dict(self.diagnostics),
        }

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> "ShapeMixture":
        if payload.get("schema") != "toyoshima_residual_cards_shape_mixture_v1":
            raise ShapeError("unexpected shape schema", status="invalid_serialized_shape")
        return cls(
            pi=np.asarray(payload["pi"], dtype=np.float64),
            mu_x=np.asarray(payload["mu_x"], dtype=np.float64),
            cov_xx=np.asarray(payload["cov_xx"], dtype=np.float64),
            cov_ee=np.asarray(payload["cov_ee"], dtype=np.float64),
            feature=WeightedStandardizer.from_json_dict(payload["feature"]),
            output_scale=np.asarray(payload["output_scale"], dtype=np.float64),
            eta=float(payload["eta"]),
            seed=int(payload["seed"]),
            diagnostics=dict(payload.get("diagnostics", {})),
        )


def _initial_parameters(x_z: np.ndarray, e_z: np.ndarray, weights: np.ndarray,
                        seed: int, eta: float):
    labels = kmeanspp_labels(x_z, weights, seed)
    if labels is None:
        return None
    pi = np.empty(COMPONENTS, dtype=np.float64)
    mu = np.empty((COMPONENTS, x_z.shape[1]), dtype=np.float64)
    cov_xx = np.empty((COMPONENTS, x_z.shape[1], x_z.shape[1]), dtype=np.float64)
    cov_ee = np.empty((COMPONENTS, e_z.shape[1], e_z.shape[1]), dtype=np.float64)
    for component in range(COMPONENTS):
        mask = labels == component
        mass = float(weights[mask].sum())
        if mass <= 0.0:
            return None
        local = weights[mask]
        mu[component] = (local[:, None] * x_z[mask]).sum(axis=0) / mass
        centered = x_z[mask] - mu[component][None, :]
        raw_xx = np.einsum("i,ij,ik->jk", local, centered, centered) / mass
        raw_ee = np.einsum("i,ij,ik->jk", local, e_z[mask], e_z[mask]) / mass
        cov_xx[component] = (1.0 - eta) * raw_xx + eta * np.eye(x_z.shape[1])
        cov_ee[component] = (1.0 - eta) * raw_ee + eta * np.eye(e_z.shape[1])
        pi[component] = mass
    pi = pi / pi.sum()
    pi[0] = min(max(pi[0], PI_BOUNDS[0]), PI_BOUNDS[1])
    pi[1] = 1.0 - pi[0]
    return pi, mu, cov_xx, cov_ee


def _responsibilities(pi: np.ndarray, mu: np.ndarray, cov_xx: np.ndarray,
                      cov_ee: np.ndarray, x_z: np.ndarray,
                      e_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros(e_z.shape[1], dtype=np.float64)
    logs = np.column_stack([
        math.log(float(pi[k])) + _log_normal(x_z, mu[k], cov_xx[k])
        + _log_normal(e_z, zero, cov_ee[k])
        for k in range(COMPONENTS)])
    normalizer = _logsumexp(logs, axis=1)
    return np.exp(logs - normalizer[:, None]), normalizer


def _m_step(pi, mu, cov_xx, cov_ee, responsibilities, x_z, e_z, weights, eta):
    mass = np.einsum("i,ik->k", weights, responsibilities)
    if np.any(mass <= 0.0) or not np.isfinite(mass).all():
        return None
    new_mu = np.empty_like(mu)
    new_xx = np.empty_like(cov_xx)
    new_ee = np.empty_like(cov_ee)
    for component in range(COMPONENTS):
        local = weights * responsibilities[:, component]
        new_mu[component] = (local[:, None] * x_z).sum(axis=0) / mass[component]
        centered = x_z - new_mu[component][None, :]
        new_xx[component] = np.einsum("i,ij,ik->jk", local, centered, centered) / mass[component]
        new_ee[component] = np.einsum("i,ij,ik->jk", local, e_z, e_z) / mass[component]
    new_pi = mass / mass.sum()
    new_pi[0] = min(max(new_pi[0], PI_BOUNDS[0]), PI_BOUNDS[1])
    new_pi[1] = 1.0 - new_pi[0]
    shrink_x = (1.0 - eta) * new_xx + eta * np.eye(x_z.shape[1])[None, :, :]
    shrink_e = (1.0 - eta) * new_ee + eta * np.eye(e_z.shape[1])[None, :, :]
    return new_pi, new_mu, shrink_x, shrink_e


def _valid_parameters(pi, mu, cov_xx, cov_ee) -> bool:
    arrays = [pi, mu, cov_xx, cov_ee]
    if not all(np.isfinite(array).all() for array in arrays):
        return False
    if np.any(pi <= 0.0) or abs(float(pi.sum()) - 1.0) > 1e-8:
        return False
    for component in range(COMPONENTS):
        try:
            np.linalg.cholesky(cov_xx[component])
            np.linalg.cholesky(cov_ee[component])
        except np.linalg.LinAlgError:
            return False
    return True


def fit_shape(features: Any, errors: Any, weights: Any, eta: float,
              output_scale: Any, *, seeds: Sequence[int] = SEEDS,
              max_iterations: int = MAX_ITERATIONS,
              tolerance: float = CONVERGENCE_TOLERANCE) -> ShapeMixture:
    """Fit the frozen constrained mixture for one arm and one eta candidate."""
    x = _as_matrix(features, "features")
    e = _as_matrix(errors, "errors")
    if x.shape[0] != e.shape[0]:
        raise ShapeError("features and errors disagree on rows", status="dimension_mismatch")
    if float(eta) not in tuple(float(value) for value in ETA_GRID):
        raise ShapeError("eta outside the frozen grid", status="eta_outside_grid",
                         context={"eta": float(eta)})
    scale = np.asarray(output_scale, dtype=np.float64)
    if scale.shape != (e.shape[1],) or not np.isfinite(scale).all() or np.any(scale <= 0.0):
        raise ShapeError("invalid output scale", status="invalid_output_scale")
    w = _normalized_weights(weights, x.shape[0])
    scaler = WeightedStandardizer.fit(x, w)
    x_z = scaler.transform(x)
    e_z = e / scale[None, :]
    best: tuple[float, tuple, int, int, bool] | None = None
    best_seed = min(int(seed) for seed in seeds)
    attempts: list[dict[str, Any]] = []
    numeric_failures = (np.linalg.LinAlgError, FloatingPointError, ShapeError)
    for seed in seeds:
        seed = int(seed)
        try:
            initial = _initial_parameters(x_z, e_z, w, seed, float(eta))
            if initial is None:
                attempts.append({"seed": seed, "status": "invalid_start"})
                continue
            params = initial
            converged = False
            iterations = 0
            update_failed = False
            for step in range(max_iterations):
                responsibilities, _ = _responsibilities(
                    params[0], params[1], params[2], params[3], x_z, e_z)
                updated = _m_step(params[0], params[1], params[2], params[3],
                                  responsibilities, x_z, e_z, w, float(eta))
                if updated is None:
                    # A failed update invalidates this start; the previous
                    # iterate must never be presented as a capped-valid fit.
                    update_failed = True
                    break
                change = max(
                    float(np.max(np.abs(updated[0] - params[0]))),
                    float(np.max(np.abs(updated[1] - params[1]))),
                    float(np.max(np.abs(updated[2] - params[2]))),
                    float(np.max(np.abs(updated[3] - params[3]))),
                )
                params = updated
                iterations = step + 1
                if change <= tolerance:
                    converged = True
                    break
            if update_failed:
                attempts.append({"seed": seed, "status": "invalid_update",
                                 "iterations": iterations})
                continue
            if not _valid_parameters(*params):
                attempts.append({"seed": seed, "status": "invalid_parameters",
                                 "iterations": iterations})
                continue
            _, log_rows = _responsibilities(
                params[0], params[1], params[2], params[3], x_z, e_z)
            loglik = float(np.sum(w * log_rows))
            if not math.isfinite(loglik):
                attempts.append({"seed": seed, "status": "nonfinite_loglik",
                                 "iterations": iterations})
                continue
            attempts.append({"seed": seed, "status": "ok", "loglik": loglik,
                             "iterations": iterations, "converged": converged})
            if (best is None or loglik > best[0]
                    or (loglik == best[0] and seed < best_seed)):
                best = (loglik, params, seed, iterations, converged)
                best_seed = seed
        except numeric_failures as error:
            attempts.append({"seed": seed,
                             "status": str(getattr(error, "status", "numeric_failure")),
                             "error": type(error).__name__})
            continue
    if best is None:
        raise ShapeError("all shape starts failed", status="gmm_no_valid_start",
                         context={"attempts": attempts})
    loglik, params, seed, iterations, converged = best
    return ShapeMixture(
        pi=params[0].copy(), mu_x=params[1].copy(), cov_xx=params[2].copy(),
        cov_ee=params[3].copy(), feature=scaler, output_scale=scale.copy(),
        eta=float(eta), seed=int(seed),
        diagnostics={"loglik": loglik, "iterations": iterations,
                     "converged": converged, "attempts": attempts,
                     "components": COMPONENTS, "eta": float(eta),
                     "max_iterations": max_iterations, "tolerance": tolerance},
    )


"""Explicit constrained-EM steps exposed for an independent replay.

The frozen fitter keeps its iteration loop private; these thin wrappers expose
exactly one E-step and one forced-zero M-step so a reviewer can reproduce a fit
from the published start labels without re-implementing the model.
"""


import math

import numpy as np

from experiments.toyoshima_residual_cards.shape.model import (
    COMPONENTS, ETA_GRID, ShapeError, _initial_parameters, _m_step,
    _responsibilities, _log_normal, _logsumexp,
)


def initialize(x_z: np.ndarray, e_z: np.ndarray, weights: np.ndarray,
               seed: int, eta: float):
    """Start parameters after the eta shrink (caller standardizes first)."""
    return _initial_parameters(np.asarray(x_z, dtype=np.float64),
                               np.asarray(e_z, dtype=np.float64),
                               np.asarray(weights, dtype=np.float64),
                               int(seed), float(eta))


def responsibilities(pi, mu_x, cov_xx, cov_ee, x_z, e_z):
    """E-step: exact joint-product responsibilities and log row likelihood."""
    return _responsibilities(pi, mu_x, cov_xx, cov_ee,
                             np.asarray(x_z, dtype=np.float64),
                             np.asarray(e_z, dtype=np.float64))


def em_step(pi, mu_x, cov_xx, cov_ee, x_z, e_z, weights, eta):
    """One complete update: E-step then forced-zero M-step with eta shrink."""
    x = np.asarray(x_z, dtype=np.float64)
    e = np.asarray(e_z, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    gamma, _ = _responsibilities(pi, mu_x, cov_xx, cov_ee, x, e)
    return _m_step(pi, mu_x, cov_xx, cov_ee, gamma, x, e, w, float(eta))


def joint_log_likelihood(pi, mu_x, cov_xx, cov_ee, x_z, e_z, weights) -> float:
    """Weighted joint log likelihood of the constrained product."""
    x = np.asarray(x_z, dtype=np.float64)
    e = np.asarray(e_z, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    zero = np.zeros(e.shape[1], dtype=np.float64)
    logs = np.column_stack([
        math.log(float(pi[k]))
        + _log_normal(x, mu_x[k], cov_xx[k])
        + _log_normal(e, zero, cov_ee[k])
        for k in range(COMPONENTS)])
    return float(np.sum(w * _logsumexp(logs, axis=1)))

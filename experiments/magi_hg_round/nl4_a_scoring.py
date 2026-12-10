"""Exact probe joint likelihood, common-random-number ES, and Gaussian variogram."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import erf

from .nl4_a_models import filtered_next


@dataclass(frozen=True)
class ProbeMap:
    slope: np.ndarray
    intercept: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    sd: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    metric_root: np.ndarray

    @classmethod
    def fit(cls, chart, probes, ridge):
        center = probes.mean(axis=0)
        scale = np.maximum(probes.std(axis=0), 1e-6)
        y = (probes - center) / scale
        x = chart - chart.mean(axis=0)
        gram = x.T @ x / len(x)
        gram.flat[::len(gram)+1] += ridge
        slope = np.linalg.solve(gram, x.T @ y / len(x))
        intercept = (y - chart @ slope).mean(axis=0)
        residual = y - chart @ slope - intercept
        sd = np.sqrt(np.maximum(np.mean(residual*residual, axis=0), 1e-4))
        return cls.from_parameters(slope, intercept, center, scale, sd)

    @classmethod
    def from_parameters(cls, slope, intercept, center, scale, sd):
        q, r = np.linalg.qr(slope.T / sd[:, None], mode='reduced')
        if np.min(np.abs(r.diagonal())) <= 1e-10 * np.linalg.norm(r, 2):
            raise ValueError('Shared readout is not full chart rank')
        return cls(slope, intercept, center, scale, sd, q, r, np.linalg.cholesky(slope @ slope.T))

    def center_targets(self, probes):
        return (probes - self.center) / self.scale - self.intercept


@dataclass(frozen=True)
class ChartPath:
    mean: np.ndarray
    cov: np.ndarray


def chart_path(model, mean, cov, horizon):
    # Only P4's numerical reference, not its experiment entry point.
    from tools.p4_a_realization_audit import _joint_future_covariance

    predicted = np.empty((horizon, len(model.H)))
    for i in range(horizon):
        predicted[i] = model.H @ mean
        mean = model.F @ mean + model.c
    cov = _joint_future_covariance(model.F, model.L, np.eye(model.L.shape[1]), model.H, model.D, cov, horizon)
    return ChartPath(predicted, cov)


@dataclass(frozen=True)
class FrozenArm:
    means: np.ndarray
    covs: np.ndarray
    prefix_max_error: float


def freeze_arms(arms, x, origins, horizon, tol):
    frozen = {}
    for key, fit in arms.items():
        model = fit.model
        mean, cov = filtered_next(model, x)
        worst = 0.0
        for i in (origins[0], origins[-1]):
            trunc_mean, trunc_cov = filtered_next(model, x[:i+1])
            frozen_path = chart_path(model, mean[i], cov[i], horizon)
            truncated = chart_path(model, trunc_mean[-1], trunc_cov[-1], horizon)
            worst = max(worst, float(np.abs(frozen_path.mean - truncated.mean).max()),
                        float(np.abs(frozen_path.cov - truncated.cov).max()))
        if worst > tol:
            raise ValueError(f'{key}: future-context prefix invariant failed (max error {worst})')
        frozen[key] = FrozenArm(mean[origins], cov[origins], worst)
    return frozen


def projected_nll(forecast, probes, target, prefixes):
    """Exact probe-density loss with a model-common whitened orthogonal complement."""
    h, d = forecast.mean.shape
    z = target / probes.sd
    projected = z @ probes.Q
    complement_ss = np.einsum('ti,ti->t', z, z) - np.einsum('ti,ti->t', projected, projected)
    projection_cov = np.einsum('ai,tisj,bj->tasb', probes.R, forecast.cov.reshape(h, d, h, d), probes.R,
                                optimize=True).reshape(h*d, h*d)
    projection_cov.flat[::h*d+1] += 1.0
    chol = np.linalg.cholesky(0.5*(projection_cov + projection_cov.T))
    residual = (projected - forecast.mean @ probes.R.T).ravel()
    whitened = solve_triangular(chol, residual, lower=True, check_finite=False)
    terms = (np.log(chol.diagonal()) + 0.5*whitened**2 + 0.5*np.log(2*np.pi)).reshape(h, d)
    projection = np.cumsum(terms.sum(axis=1))
    full = projection + np.cumsum(0.5*complement_ss + 0.5*(target.shape[1]-d)*np.log(2*np.pi)
                                  + np.log(probes.sd).sum())
    return {str(n): float(full[n-1] / (n*target.shape[1])) for n in prefixes}, {
        str(n): float(projection[n-1] / (n*d)) for n in prefixes}


@dataclass(frozen=True)
class SharedEnergy:
    normals: np.ndarray
    noise_gram: np.ndarray
    noise_chart: np.ndarray
    noise_truth_ip: np.ndarray
    truth_chart: np.ndarray
    truth_squared: float
    triangle: tuple
    normalization: float

    @classmethod
    def prepare(cls, target, probes, draws, rng):
        frames, p = target.shape
        d = len(probes.slope)
        normals = rng.standard_normal((draws, frames*d))
        noise = rng.standard_normal((draws, frames, p))
        noise *= probes.sd
        flat_noise, flat_target = noise.reshape(draws, -1), target.ravel()
        return cls(normals, flat_noise @ flat_noise.T, (noise @ probes.slope.T).reshape(draws, -1),
                   flat_noise @ flat_target, (target @ probes.slope.T).ravel(), float(flat_target @ flat_target),
                   np.triu_indices(draws, 1), np.sqrt(target.size))

    def score(self, forecast, probes):
        # y_draw = x_draw @ slope + noise. Form its Gram matrix in chart space.
        chol = np.linalg.cholesky(forecast.cov)
        x = self.normals @ chol.T + forecast.mean.ravel()
        scaled = (x.reshape(-1, *forecast.mean.shape) @ probes.metric_root).reshape(len(x), -1)
        cross = x @ self.noise_chart.T
        gram = scaled @ scaled.T + cross + cross.T + self.noise_gram
        diag = gram.diagonal()
        obs_ip = x @ self.truth_chart + self.noise_truth_ip
        obs = np.maximum(diag + self.truth_squared - 2*obs_ip, 0.0)
        i, j = self.triangle
        pair = np.maximum(diag[i] + diag[j] - 2*gram[i, j], 0.0)
        return float((np.sqrt(obs).mean() - 0.5*np.sqrt(pair).mean()) / self.normalization)


def cross_variogram(forecast, probes, target, lags):
    """Exact p=1 variogram on directed cyclic probe pairs; equal weight over lags."""
    h, d = forecast.mean.shape
    cov = forecast.cov.reshape(h, d, h, d)
    slope = probes.slope
    time = np.arange(h)
    mean = forecast.mean @ slope
    var = np.einsum('ia,tij,ja->ta', slope, cov[time, :, time, :], slope, optimize=True) + probes.sd**2
    ids = np.arange(slope.shape[1])
    terms = []
    for lag in lags:
        t = time[:-lag]
        blocks = cov[t, :, t+lag, :]
        directions = []
        for shift in (1, -1):
            j = (ids + shift) % len(ids)
            xy = np.einsum('ia,tij,ja->ta', slope, blocks, slope[:, j], optimize=True)
            sd = np.sqrt(var[:-lag] + var[lag:, j] - 2*xy)
            mu = mean[:-lag] - mean[lag:, j]
            z = mu / sd
            expected = np.sqrt(2/np.pi)*sd*np.exp(-0.5*z*z) + mu*erf(z/np.sqrt(2))
            actual = np.abs(target[:-lag] - target[lag:, j])
            directions.append(np.square(actual - expected).mean())
        terms.append(float(np.mean(directions)))
    return float(np.mean(terms))
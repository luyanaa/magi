"""Read-only, finite-lag spectral/innovation closure audit for frozen TDE-RICA occurrences.

Intended as an *optional* MAGI diagnostic.  No model weights are updated here.
The source coordinates need not be true generator eigenfunctions.  We test whether
one fitted affine transition and an innovation covariance extrapolate to other
lags and whether omitted past occurrences improve variance prediction.

Use independent animals/sessions for train and test when available.  For a
within-recording exploratory split, project the two raw segments separately.
Do not call an empirical lag-1 covariance an infinitesimal diffusion tensor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence
import numpy as np


@dataclass(frozen=True)
class ClosureAuditConfig:
    dt_s: float
    lags: tuple[int, ...] = (1, 2, 4)
    history: int = 3
    ridge: float = 1.0
    bootstrap_block: int = 32
    bootstrap_draws: int = 250
    seed: int = 2026

    def __post_init__(self) -> None:
        if not np.isfinite(self.dt_s) or self.dt_s <= 0:
            raise ValueError('dt_s must be finite and positive')
        if not self.lags or any(int(v) != v or v < 1 for v in self.lags):
            raise ValueError('lags must be positive integer frame offsets')
        if 1 not in self.lags:
            raise ValueError('lags must contain 1 to identify the one-step map')
        if self.history < 2 or self.ridge < 0:
            raise ValueError('history >=2 and ridge >=0 required')
        if self.bootstrap_block < 1 or self.bootstrap_draws < 0:
            raise ValueError('invalid bootstrap configuration')


def _series(value: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] < 1 or not np.isfinite(value).all():
        raise ValueError(f'{name} must be finite (time, components)')
    return value


def _ridge_fit(x: np.ndarray, y: np.ndarray, ridge: float, intercept: bool = True) -> np.ndarray:
    if intercept:
        x = np.column_stack((np.ones(len(x)), x))
    gram = x.T @ x
    reg = np.eye(gram.shape[0]) * ridge
    if intercept:
        reg[0, 0] = 0.0
    return np.linalg.solve(gram + reg + np.eye(len(reg)) * 1e-10, x.T @ y)


def _lag_pairs(z: np.ndarray, lag: int, history: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(history - 1, len(z) - lag)
    if len(idx) < 20:
        raise ValueError(f'too few valid lag-{lag} pairs after history alignment')
    return idx, z[idx], z[idx + lag]


def _affine_fit(z: np.ndarray, lag: int, history: int, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    _, x, y = _lag_pairs(z, lag, history)
    coefs = _ridge_fit(x, y, ridge)
    return coefs[1:].T, coefs[0]


def _affine_compose(k: np.ndarray, b: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    power = np.eye(len(b))
    bias = np.zeros_like(b)
    for _ in range(steps):
        bias = k @ bias + b
        power = k @ power
    return power, bias


def _cov_compose(k: np.ndarray, q: np.ndarray, steps: int) -> np.ndarray:
    cov = np.zeros_like(q)
    for _ in range(steps):
        cov = k @ cov @ k.T + q
    return (cov + cov.T) * 0.5


def _instruments(z: np.ndarray, idx: np.ndarray, history: int, expanded: bool) -> np.ndarray:
    current = z[idx]
    cols = [current, current ** 2]
    if expanded:
        for offset in range(1, history):
            previous = z[idx - offset]
            cols += [previous, (current - previous) ** 2]
    return np.concatenate(cols, axis=1)


class _ConditionalVariance:
    """Positive diagonal variance regression; a diagnostic, not full G(z)."""
    def __init__(self, ridge: float):
        self.ridge = ridge

    def fit(self, features: np.ndarray, residual: np.ndarray) -> '_ConditionalVariance':
        self.center = features.mean(axis=0)
        self.scale = np.maximum(features.std(axis=0), 1e-4)
        x = np.clip((features - self.center) / self.scale, -8, 8)
        self.var_floor = np.maximum(np.mean(residual ** 2, axis=0), 1e-8) * 1e-4
        target = np.log(residual ** 2 + self.var_floor)
        self.coef = _ridge_fit(x, target, self.ridge)
        preliminary = np.exp(np.clip(np.column_stack((np.ones(len(x)), x)) @ self.coef, -15, 15))
        self.calibration = np.clip(np.mean(residual ** 2 / (preliminary + 1e-12), axis=0), 1e-3, 1e3)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.clip((features - self.center) / self.scale, -8, 8)
        linear = np.column_stack((np.ones(len(x)), x)) @ self.coef
        return np.maximum(np.exp(np.clip(linear, -15, 15)) * self.calibration, self.var_floor)


def _gaussian_diag_nll(residual: np.ndarray, var: np.ndarray) -> np.ndarray:
    return 0.5 * np.sum(np.log(2 * np.pi * var) + residual ** 2 / var, axis=1)


def _block_ci(values: np.ndarray, block: int, draws: int, seed: int) -> tuple[float, float] | None:
    if draws == 0:
        return None
    rng = np.random.default_rng(seed)
    size = len(values)
    block = min(block, size)
    count = int(np.ceil(size / block))
    means = np.empty(draws)
    for r in range(draws):
        starts = rng.integers(0, size - block + 1, size=count)
        draws_idx = np.concatenate([np.arange(s, s + block) for s in starts])[:size]
        means[r] = np.mean(values[draws_idx])
    return tuple(float(v) for v in np.quantile(means, (0.025, 0.975)))


def audit_occurrences(train: np.ndarray, test: np.ndarray, config: ClosureAuditConfig) -> Dict[str, Any]:
    """Evaluate an affine first-lag surrogate on held-out occurrence trajectories.

    `train` and `test` must come from disjoint time ranges or, ideally,
    independent sessions. A fixed TDE-RICA basis must have been established
    without using the held-out data.  Individual lag offsets are *frames*;
    physical lags are returned as lag*dt_s.
    """
    tr = _series(train, 'train')
    te = _series(test, 'test')
    if tr.shape[1] != te.shape[1]:
        raise ValueError('train/test component counts must match')
    if min(len(tr), len(te)) < config.history + max(config.lags) + 25:
        raise ValueError('recordings too short for requested audit settings')
    k, b = _affine_fit(tr, 1, config.history, config.ridge)
    train_idx, xt, yt = _lag_pairs(tr, 1, config.history)
    residual_train = yt - xt @ k.T - b
    q = (residual_train.T @ residual_train) / len(residual_train)
    q = (q + q.T) / 2 + np.eye(tr.shape[1]) * 1e-10

    output: Dict[str, Any] = {
        'status': 'diagnostic_only',
        'units': {'time': 'seconds', 'spectral_lag': 'frames', 'Q1': 'discrete one-step covariance'},
        'train_frames': int(len(tr)), 'test_frames': int(len(te)),
        'components': int(tr.shape[1]), 'dt_s': config.dt_s,
        'one_step_map_eigenvalues': [
            [float(np.real(v)), float(np.imag(v))] for v in np.linalg.eigvals(k)
        ],
        'one_step_noise_cov_trace': float(np.trace(q)),
        'lags': {},
    }
    for lag in sorted(set(config.lags)):
        _, x, y = _lag_pairs(te, lag, config.history)
        kp, bp = _affine_compose(k, b, lag)
        r = y - x @ kp.T - bp
        predcov = _cov_compose(k, q, lag)
        residual_centered = r - r.mean(axis=0, keepdims=True)
        obs_cov = (residual_centered.T @ residual_centered) / len(r)
        k_emp, b_emp = _affine_fit(te, lag, config.history, config.ridge)
        output['lags'][str(lag)] = {
            'seconds': float(lag * config.dt_s),
            'mean_error_rmse': float(np.sqrt(np.mean(r * r))),
            'semigroup_operator_relative_error': float(
                np.linalg.norm(k_emp - kp) / max(np.linalg.norm(k_emp), 1e-12)),
            'semigroup_bias_error': float(np.linalg.norm(b_emp - bp)),
            'covariance_relative_error': float(
                np.linalg.norm(obs_cov - predcov) / max(np.linalg.norm(obs_cov), 1e-12)),
            'variance_trace_ratio': float(np.trace(obs_cov) / max(np.trace(predcov), 1e-12)),
        }

    test_idx, xte, yte = _lag_pairs(te, 1, config.history)
    res_test = yte - xte @ k.T - b
    base_train_feat = _instruments(tr, train_idx, config.history, expanded=False)
    base_test_feat = _instruments(te, test_idx, config.history, expanded=False)
    full_train_feat = _instruments(tr, train_idx, config.history, expanded=True)
    full_test_feat = _instruments(te, test_idx, config.history, expanded=True)
    base_var = _ConditionalVariance(config.ridge).fit(base_train_feat, residual_train)
    full_var = _ConditionalVariance(config.ridge).fit(full_train_feat, residual_train)
    nll_base = _gaussian_diag_nll(res_test, base_var.predict(base_test_feat))
    nll_full = _gaussian_diag_nll(res_test, full_var.predict(full_test_feat))
    gain = nll_base - nll_full
    ci = _block_ci(gain, config.bootstrap_block, config.bootstrap_draws, config.seed)
    # Independent test of conditional *mean* sufficiency: does the held-out
    # history have additional predictive value beyond the current occurrence?
    history_mean_train = np.concatenate(
        [tr[train_idx - j] for j in range(config.history)], axis=1)
    history_mean_test = np.concatenate(
        [te[test_idx - j] for j in range(config.history)], axis=1)
    extra_coef = _ridge_fit(history_mean_train, yt, config.ridge)
    extra_pred = (np.column_stack((np.ones(len(test_idx)), history_mean_test))
                  @ extra_coef)
    base_err = np.mean(res_test ** 2)
    extra_err = np.mean((yte - extra_pred) ** 2)
    output['history_mean_probe'] = {
        'heldout_base_mse': float(base_err),
        'heldout_history_mse': float(extra_err),
        'relative_improvement': float((base_err - extra_err) / max(base_err, 1e-12)),
        'interpretation': 'positive means additional history improves mean prediction',
    }
    output['history_variance_probe'] = {
        'definition': 'held-out diagonal-Gaussian variance-score gain: reduced(Z_t) minus history(Z_t,Z_past)',
        'gain_nats_per_transition': float(np.mean(gain)),
        'block_bootstrap_95pct_ci': None if ci is None else list(ci),
        'test_pairs': int(len(gain)),
        'interpretation': 'positive means history improves variance prediction; not a formal Markov test',
    }
    output['warnings'] = [
        'No infinitesimal generator or Gamma estimate is claimed.',
        'Semigroup error tests only affine conditional means, not full kernels.',
        'Variance probe uses diagonal covariance and past occurrences as instruments.',
        'Measurement noise and unobserved external controls are not yet separated.',
        'Do not compare across animals without matching neuron identity, basis and preprocessing.'
    ]
    return output

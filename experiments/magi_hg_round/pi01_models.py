"""PI0/1 fixed, direct-horizon estimators. Only historical Y predictors take score probes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .nl0_residual_diagnostics import DiagnosticError
from .nl0_zebrafish_diagnostics import _basis, _fit_scale, _rows
from .nl4_a_zebrafish_dev import _digest


@dataclass(frozen=True)
class RRR:
    weight: np.ndarray
    bias: np.ndarray
    ridge_df: float

    def __call__(self, features):
        return features @ self.weight + self.bias


def reduced_rank(x, y, spec):
    scale = _fit_scale(x, 1e-6)
    z = scale(x)
    y_mean = y.mean(axis=0)
    penalty = len(z) * spec['ridge']
    gram = z.T @ z
    gram.flat[::len(gram)+1] += penalty
    root = np.linalg.cholesky(gram)
    cross = np.linalg.solve(root, z.T @ (y - y_mean))
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    r = spec['rank']
    weight = np.linalg.solve(root.T, (u[:, :r] * s[:r]) @ vt[:r]) / scale.sd[:, None]
    df = len(gram) - penalty * np.trace(np.linalg.solve(gram, np.eye(len(gram))))
    return RRR(weight, y_mean - scale.center @ weight, float(df))


def diagonal_ar(y, h, ridge):
    # Direct AR with slope shrunk toward persistence, not toward a zero baseline.
    before, after = y[:-h], y[h:]
    center, future = before.mean(axis=0), after.mean(axis=0)
    z = before - center
    ss = np.einsum('ij,ij->j', z, z)
    cross = np.einsum('ij,ij->j', z, after - future)
    slope = np.divide(cross + ridge * ss, (1 + ridge) * ss, out=np.ones_like(ss), where=ss > 0)
    return slope, future - center * slope


def forward_errors(y, h, spec):
    """Both endpoints of every held-out pair must lie inside its forward block."""
    edges = spec['fold_edges']
    if not 0 < h < edges[0] or edges[-1] != len(y) or min(np.diff(edges)) <= h:
        raise DiagnosticError('Unsupported forward fold or lead')
    origins, residuals = [], []
    for b, c in zip(edges, edges[1:]):
        slope, bias = diagonal_ar(y[:b], h, spec['ridge'])
        origins.append(np.arange(b, c - h))
        residuals.append(y[b+h:c] - (slope * y[b:c-h] + bias))
    return np.concatenate(origins), np.vstack(residuals)


def features(pc, t, lags):
    if t[0] < max(lags):
        raise DiagnosticError('Insufficient history for lagged features')
    now = pc[t]
    return np.column_stack([now, *(now - pc[t-k] for k in lags)])


def quadratic(x):
    i, j = np.triu_indices(8)
    return np.column_stack((x, x[:, i] * x[:, j]))


def scaling(panel):
    x, y = panel[:-1], panel[1:]
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    denom = np.sqrt(np.einsum('ij,ij->j', x, x) * np.einsum('ij,ij->j', y, y))
    valid = denom > 0
    rho = np.einsum('ij,ij->j', x, y)[valid] / denom[valid]
    if not len(rho) or np.any(np.abs(rho) >= 1):
        raise DiagnosticError('No stationary AR1 proxy for panel')
    tau = (1 + rho) / (1 - rho)
    return {'channels': len(rho), **{key: np.percentile(v, [10, 50, 90]).tolist()
            for key, v in [('rho1', rho), ('ar1_iat', tau), ('ar1_mean_ess', len(panel) / tau)]}}


@dataclass(frozen=True)
class Lead:
    slope: np.ndarray
    bias: np.ndarray
    models: dict[str, RRR]
    oof_count: int

    def freeze(self):
        arrays = [self.slope, self.bias]
        for model in self.models.values():
            arrays.extend((model.weight, model.bias))
        return {'parameters_sha256': _digest(arrays), 'oof_count': self.oof_count,
                'ridge_df_before_rank': {k: v.ridge_df for k, v in self.models.items()}}

    def context(self, x):
        xq = quadratic(x)
        return {k: self.models[k](data) for k, data in (
            ('x_rrr', x), ('x_quad', xq), ('correction', x), ('correction_quad', xq))}

    def diagnostic(self, x, y, now):
        return {'ar': self.slope * now + self.bias,
                'y_rrr': now + self.models['y_rrr'](y),
                'xy_rrr': now + self.models['xy_rrr'](np.column_stack((y, x)))}


def probe_projection(y, chart_cfg):
    basis = _basis(y, 8, chart_cfg['pca_resolution_relative'])
    return basis / np.maximum(_rows(y, basis).std(axis=0), chart_cfg['scale_floor'])


def fit_lead(raw, scale, y, x_pc, y_pc, h, spec):
    t = np.arange(max(spec['lags']), len(y) - h)
    x = features(x_pc, t, spec['lags'])
    yp = features(y_pc, t, spec['lags'])
    target = y[t+h]
    change = target - y[t]
    oof, errors = forward_errors(raw, h, spec)
    errors /= scale.sd
    xo = features(x_pc, oof, spec['lags'])
    models = {k: reduced_rank(design, response, spec) for k, design, response in (
        ('x_rrr', x, target), ('x_quad', quadratic(x), target), ('y_rrr', yp, change),
        ('xy_rrr', np.column_stack((yp, x)), change),
        ('correction', xo, errors), ('correction_quad', quadratic(xo), errors))}
    slope, bias = diagonal_ar(raw, h, spec['ridge'])
    return Lead(slope, (bias + (slope - 1) * scale.center) / scale.sd, models, len(oof))


PAIRS = {'delta_x_given_y': ('y_rrr', 'xy_rrr'), 'innovation': ('ar', 'ar_x'),
         'vs_persistence': ('persistence', 'ar_x'), 'raw_quadratic': ('x_rrr', 'x_quad'),
         'innovation_quadratic': ('ar_x', 'ar_x_quad'), 'quadratic_vs_ar': ('ar', 'ar_x_quad')}


def summarize(loss, blocks):
    spans = {k: v.reshape(blocks, -1).mean(axis=1) for k, v in loss.items()}
    risks = {k: float(v.mean()) for k, v in spans.items()}
    if not np.isfinite(list(risks.values())).all():
        raise DiagnosticError('Nonfinite probe risk')
    contrasts = {}
    for name, (base, candidate) in PAIRS.items():
        gaps = spans[base] - spans[candidate]
        leave = (gaps.sum() - gaps) / (blocks - 1)
        delta = risks[base] - risks[candidate]
        contrasts[name] = {'delta': delta, 'gain_percent': 100 * delta / risks[base] if risks[base] else None,
                           'leave_one_out_delta': [float(leave.min()), float(leave.max())]}
    return {'risk': risks, 'contrasts': contrasts, 'span_mse': {k: v.tolist() for k, v in spans.items()},
            'origin_loss_sha256': {k: _digest([v]) for k, v in loss.items()}}

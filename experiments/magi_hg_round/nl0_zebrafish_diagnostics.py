"""Fit-only one-step residual diagnostics on matched zebrafish replay origins."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import nl0_residual_diagnostics as common


class _UnresolvedProjection(common.DiagnosticError):
    pass


@dataclass(frozen=True)
class Scale:
    center: np.ndarray
    sd: np.ndarray

    def __call__(self, values: np.ndarray) -> np.ndarray:
        centered = np.subtract(values, self.center, order='C')
        return np.divide(centered, self.sd, out=centered)


def _fit_scale(values: np.ndarray, floor: float) -> Scale:
    return Scale(values.mean(axis=0, dtype=np.float64), np.maximum(values.std(axis=0, dtype=np.float64), floor))


def _basis(centered: np.ndarray, rank: int, tolerance: float) -> np.ndarray:
    eig, vec = np.linalg.eigh(centered.T @ centered / len(centered))
    top = eig[-rank-1:][::-1]
    if (len(top) != rank+1 or not np.isfinite(top).all() or top[0] <= 0
            or top[rank-1] <= tolerance*top[0] or not np.all(-np.diff(top) > tolerance*top[0])):
        raise _UnresolvedProjection(f'Unresolved rank-{rank} fit projection')
    basis = vec[:, -rank:][:, ::-1].copy(order='C')
    j = np.arange(rank)
    basis *= np.where(basis[np.argmax(np.abs(basis), axis=0), j] >= 0, 1.0, -1.0)
    return basis


def _rows(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    # Contract per origin in a fixed order regardless of prefix length.
    return np.einsum('ij,jk->ik', x, weight, optimize=False, order='C')


@dataclass(frozen=True)
class Chart:
    scaler: Scale
    basis: np.ndarray
    sd: np.ndarray


@dataclass(frozen=True)
class Prepared:
    latent: np.ndarray
    origins: np.ndarray
    variables: np.ndarray
    designs: dict[str, np.ndarray]


def _prepare(z: np.ndarray, projected: np.ndarray, chart: Chart, info: dict, first: int) -> Prepared:
    latent = projected / chart.sd
    window = info['drift_window_frames_including_current']
    warm = max(window-1, max(info['history_lags_frames']))
    if len(latent) <= warm:
        raise common.DiagnosticError('No fully warmed context origin')
    common_mode = np.cumsum(z.mean(axis=1))
    drift = common_mode[warm:].copy()
    drift -= np.r_[0.0, common_mode][warm+1-window:len(latent)+1-window]
    drift /= window
    z -= _rows(projected, chart.basis.T)
    quality = np.log1p(np.einsum('ij,ij->i', z[warm:], z[warm:]) / z.shape[1])
    current = latent[warm:]
    l, r = np.triu_indices(current.shape[1])
    quad = current[:, l] * current[:, r]
    history = np.column_stack([latent[warm-lag:len(latent)-lag] for lag in info['history_lags_frames']])
    d = np.column_stack((current, drift))
    nuisance = np.column_stack((d, quality))
    return Prepared(latent, np.arange(first+warm, first+len(latent)), np.column_stack((current[:, 0], drift, quality)), {
        'linear': current, 'drift': d, 'nuisance': nuisance,
        'curvature': np.column_stack((nuisance, quad)), 'history': np.column_stack((nuisance, history)),
        'full': np.column_stack((nuisance, quad, history)),
    })


BUCKETS = {'pooled': 1, 'state': 2, 'drift': 2, 'quality': 2, 'drift_quality': 4, 'drift_quality_state': 8}
BOUT_NAMES = ('linear', 'nuisance', 'full')


def _groups(values: np.ndarray, cuts: np.ndarray) -> dict[str, np.ndarray]:
    state, drift, quality = (values > cuts).astype(np.intp).T
    joint = 2*drift + quality
    return {'pooled': np.zeros_like(state), 'state': state, 'drift': drift, 'quality': quality,
            'drift_quality': joint, 'drift_quality_state': 2*joint + state}


@dataclass(frozen=True)
class Forecast(common.Prediction):
    latent_means: dict[str, np.ndarray]


@dataclass(frozen=True)
class Backbone:
    transition: common._Affine
    readout: common._Affine
    heads: dict[str, common._Affine]
    proxy_heads: dict[str, common._Affine]
    cuts: np.ndarray

    def forecast(self, p: Prepared) -> Forecast:
        latent = self.transition(p.designs['linear'])
        probe = self.readout(latent)
        means = {'backbone': probe, **{k: probe + h(p.designs[k]) for k, h in self.heads.items()}}
        proxies = {'backbone': latent, **{k: latent + h(p.designs[k]) for k, h in self.proxy_heads.items()}}
        bins = _groups(p.variables, self.cuts)
        for array in (p.origins, *means.values(), *proxies.values(), *bins.values()):
            array.setflags(write=False)
        return Forecast(p.origins, means, bins, proxies)


@dataclass(frozen=True)
class Projection:
    center: np.ndarray
    basis: np.ndarray

    def __call__(self, residual: np.ndarray) -> np.ndarray:
        return _rows(residual - self.center, self.basis)


def _residual_projection(residual: np.ndarray, rank: int, tol: float) -> Projection | None:
    center = residual.mean(axis=0)
    try:
        return Projection(center, _basis(residual - center, rank, tol))
    except _UnresolvedProjection:
        return None


@dataclass(frozen=True)
class Model:
    chart: Chart
    probe_scale: Scale
    backbone: Backbone
    info: dict
    var_cfg: dict
    var_projection: Projection | None
    covariance: dict[str, common._Covariance]
    fit_counts: dict[str, list[int]]
    bout_projection: Projection | None
    bout_cuts: dict[str, float]

    def predict(self, context: np.ndarray, first: int) -> tuple[Forecast, np.ndarray]:
        z = self.chart.scaler(context)
        p = _prepare(z, _rows(z, self.chart.basis), self.chart, self.info, first)
        return self.backbone.forecast(p), p.latent


def fit(context: np.ndarray, probes: np.ndarray, protocol: dict) -> tuple[Model, dict]:
    cfg, info = protocol['backbone'], protocol['information']
    tol, floor = cfg['pca_resolution_relative'], cfg['scale_floor']
    scale = _fit_scale(context, floor)
    z = scale(context)
    basis = _basis(z, cfg['latent_dimension'], tol)
    projected = _rows(z, basis)
    chart = Chart(scale, basis, np.maximum(projected.std(axis=0), floor))
    p = _prepare(z, projected, chart, info, info['fit_frames'][0])
    start = int(p.origins[0] - info['fit_frames'][0] + 1)
    probe_scale = _fit_scale(probes, floor)
    y = probe_scale(probes)
    transition = common._fit_affine(p.latent[:-1], p.latent[1:], cfg)
    readout = common._fit_affine(p.latent, y, cfg)
    base_x = transition(p.designs['linear'][:-1])
    probe_offset_error = y[start:] - readout(base_x)
    latent_offset_error = p.latent[start:] - base_x
    heads = {k: common._fit_affine(x[:-1], probe_offset_error, cfg) for k, x in p.designs.items()}
    proxies = {k: common._fit_affine(x[:-1], latent_offset_error, cfg) for k, x in p.designs.items()}
    backbone = Backbone(transition, readout, heads, proxies, np.median(p.variables[:-1], axis=0))
    forecast = backbone.forecast(p)
    errors = {k: y[start:] - forecast.means[k][:-1] for k in BOUT_NAMES}
    var_cfg = protocol['diagnostics']['variance']
    variance = _residual_projection(errors['full'], var_cfg['residual_dimension'], tol)
    bouts = _residual_projection(errors['linear'], 1, tol)
    counts = {k: np.bincount(forecast.covariance_bins[k][:-1], minlength=n).tolist() for k, n in BUCKETS.items()}
    covs = {}
    if variance is not None:
        r = variance(errors['full'])
        pooled = r.T @ r / len(r)
        solver = {'min_fit_bin_count': var_cfg['min_fit_origins_per_bin'],
                  'covariance_shrinkage': var_cfg['shrinkage_to_pooled'], 'covariance_floor': var_cfg['eigenvalue_floor']}
        for k, n in BUCKETS.items():
            if min(counts[k]) >= solver['min_fit_bin_count']:
                covs[k] = common._fit_covariance(r, forecast.covariance_bins[k][:-1], n, pooled, solver)
    bout_cuts = {k: float(np.median(bouts(e))) for k, e in errors.items()} if bouts is not None else {}
    model = Model(chart, probe_scale, backbone, info, var_cfg, variance, covs, counts, bouts, bout_cuts)
    return model, _score_standardized(model, forecast, y[start:], p.latent[start:], 'fit')['whole']


def _verify_prefix(expected: Forecast, actual: Forecast, cut: int) -> None:
    common._assert_prefix(expected, actual, cut)
    n = int(np.searchsorted(expected.origins, cut))
    if any(not np.array_equal(m[:n].view(np.uint64), actual.latent_means[k][:n].view(np.uint64))
           for k, m in expected.latent_means.items()):
        raise common.DiagnosticError(f'Latent proxy forecast prefix changed before frame {cut}')


def audit_prefix(model: Model, context: np.ndarray, first: int, expected: Forecast, preflight: dict) -> dict:
    checks = []
    for cut in preflight['prefix_cuts_relative_to_calibration_or_score']:
        stop = first + cut
        truncated, _ = model.predict(context[:cut], first)
        _verify_prefix(expected, truncated, stop)
        checks.append({'condition': 'truncated', 'cut_exclusive': stop})
        altered = context.copy()
        for poison in preflight['poisons']:
            altered[cut:] = np.nan if poison == 'NaN' else poison
            replay, _ = model.predict(altered, first)
            _verify_prefix(expected, replay, stop)
            checks.append({'condition': 'future_context_poisoned', 'poison': poison, 'cut_exclusive': stop})
    return {'pass': True, 'check_count': len(checks), 'checks': checks, 'max_abs_delta': 0.0, 'bin_changes': 0}


CONTRASTS = {'nuisance_mse_gain': ('nuisance', 'linear'), 'drift_mse_gain': ('drift', 'linear'),
             'quality_mse_gain_given_drift': ('nuisance', 'drift'), 'curvature_mse_gain': ('curvature', 'nuisance'),
             'history_mse_gain': ('history', 'nuisance'), 'curvature_given_history': ('full', 'history'),
             'history_given_curvature': ('full', 'curvature')}


def _mse(means: dict[str, np.ndarray], target: np.ndarray) -> dict[str, np.ndarray]:
    result = {}
    for k, m in means.items():
        r = target - m[:-1]
        result[k] = np.einsum('ij,ij->i', r, r) / target.shape[1]
    return result


def _mean_report(rows: dict, part: slice) -> dict:
    mse = {k: float(r[part].mean()) for k, r in rows.items()}
    if not all(np.isfinite(v) for v in mse.values()) or any(mse[b] <= 0 for _, b in CONTRASTS.values()):
        raise common.DiagnosticError('Nonfinite MSE or nonpositive diagnostic reference')
    return {'mse': mse, 'gains': {k: 1 - mse[a]/mse[b] for k, (a, b) in CONTRASTS.items()}}


def _bouts(labels: np.ndarray, origins: np.ndarray) -> dict:
    changes = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    lengths = np.diff(np.r_[0, changes, len(labels)])
    return {'repeat_excess': common._repeat_excess(labels, origins), 'positive_occupancy': float(labels.mean()),
            'sign_changes': len(changes), 'median_run_frames': float(np.median(lengths)),
            'p90_run_frames': float(np.quantile(lengths, 0.9, method='linear'))}


def _variance_report(model: Model, forecast: Forecast, projected: np.ndarray | None, part: slice, minimum: int) -> dict:
    arms = {}
    for name, n in BUCKETS.items():
        group = forecast.covariance_bins[name][:-1][part]
        counts = np.bincount(group, minlength=n).tolist()
        nll, reason = None, None
        if projected is None:
            reason = 'unresolved_residual_projection'
        elif name not in model.covariance:
            reason = 'insufficient_fit_bin_support'
        elif min(counts) < minimum:
            reason = 'insufficient_score_bin_support'
        else:
            nll = model.covariance[name].nll(projected[part], group)
            if not np.isfinite(nll):
                raise common.DiagnosticError('Nonfinite residual covariance score')
        arms[name] = {'nll': nll, 'origin_counts': counts, 'status': reason or 'scored'}

    def gain(ref: str, alt: str) -> float | None:
        a, b = arms[ref]['nll'], arms[alt]['nll']
        return a-b if a is not None and b is not None else None

    return {'arms': arms, 'quality_variance_gain_given_drift': gain('drift', 'drift_quality'),
            'state_variance_gain_given_drift_and_quality': gain('drift_quality', 'drift_quality_state')}


def _score_standardized(model: Model, forecast: Forecast, y: np.ndarray, x: np.ndarray, phase: str) -> dict:
    start, stop = model.info[phase + '_origins']
    t = forecast.origins[:-1]
    if not np.array_equal(t, np.arange(start, stop)) or len(y) != len(t) or len(x) != len(t):
        raise common.DiagnosticError('Forecast/target support differs from the sealed matched origins')
    mean, proxy = _mse(forecast.means, y), _mse(forecast.latent_means, x)
    projected = model.var_projection(y - forecast.means['full'][:-1]) if model.var_projection is not None else None
    signs = {k: model.bout_projection(y - forecast.means[k][:-1])[:, 0] > model.bout_cuts[k]
             for k in BOUT_NAMES} if model.bout_projection is not None else {}
    variance = model.var_cfg

    def report(lo: int, hi: int, minimum: int) -> dict:
        part = slice(lo-start, hi-start)
        return {'origins_half_open': [lo, hi], 'origin_count': hi-lo,
                'probe_mean': _mean_report(mean, part), 'latent_proxy_mean': _mean_report(proxy, part),
                'variance': _variance_report(model, forecast, projected, part, minimum),
                'persistence': {k: _bouts(v[part], t[part]) for k, v in signs.items()} if signs else None}

    minimum = variance['min_fit_origins_per_bin' if phase == 'fit' else 'min_scored_origins_per_bin']
    result = {'whole': report(start, stop, minimum)}
    if phase == 'score':
        result['halves'] = [report(lo, hi, variance['min_score_half_origins_per_bin'])
                            for lo, hi in model.info['score_origin_halves']]
    return result


def score(model: Model, forecast: Forecast, targets: np.ndarray, latent: np.ndarray, phase: str) -> dict:
    first = model.info[phase + '_frames'][0]
    indices = forecast.origins[:-1] - first + model.info['primary_horizon_frames']
    return _score_standardized(model, forecast, model.probe_scale(targets), latent[indices], phase)

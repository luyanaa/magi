"""NL0 one-step observation residual diagnostics, using fit-only calibration."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


class DiagnosticError(ValueError):
    """The fixed information, support or score contract was not met."""


@dataclass(frozen=True)
class Frames:
    context: np.ndarray
    quality: np.ndarray
    probe: np.ndarray

    def __getitem__(self, block: slice) -> Frames:
        return Frames(self.context[block], self.quality[block], self.probe[block])


@dataclass(frozen=True)
class _Affine:
    center: np.ndarray
    scale: np.ndarray
    intercept: np.ndarray
    weight: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # Fix the feature reduction order even if a replay truncates the row count.
        return self.intercept + np.einsum('ij,jk->ik', (x - self.center) / self.scale, self.weight, optimize=False)


def _fit_affine(x: np.ndarray, y: np.ndarray, cfg: dict) -> _Affine:
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), cfg['scale_floor'])
    z = (x - center) / scale
    intercept = y.mean(axis=0)
    gram = z.T @ z / len(z)
    gram.flat[::gram.shape[0] + 1] += cfg['ridge_relative']
    weight = np.linalg.solve(gram, z.T @ (y - intercept) / len(z))
    return _Affine(center, scale, intercept, weight)


def _origins(frames: Frames, lookback: int) -> np.ndarray:
    complete = np.isfinite(frames.context).all(axis=1)
    valid = complete[lookback:] & np.isfinite(frames.quality[lookback:])
    for lag in range(1, lookback + 1):
        valid &= complete[lookback-lag:len(complete)-lag]
    return lookback + np.flatnonzero(valid)


def _design(frames: Frames, origins: np.ndarray, lookback: int, scaler: _Affine) -> dict[str, np.ndarray]:
    current = frames.context[origins]
    state = (current - scaler.center) / scaler.scale
    left, right = np.triu_indices(current.shape[1])
    quad = state[:, left] * state[:, right]
    quality = np.column_stack((current, frames.quality[origins]))
    history = np.column_stack([frames.context[origins-lag] for lag in range(1, lookback + 1)])
    return {'linear': current, 'quality': quality,
            'curvature': np.column_stack((quality, quad)), 'history': np.column_stack((quality, history)),
            'full': np.column_stack((quality, quad, history))}


def _covariance_groups(frames: Frames, origins: np.ndarray, state_cut: float, quality_cut: float) -> dict[str, np.ndarray]:
    state = (frames.context[origins, 0] > state_cut).astype(np.intp)
    quality = (frames.quality[origins] > quality_cut).astype(np.intp)
    return {'pooled': np.zeros_like(state), 'state': state, 'quality': quality,
            'quality_state': quality * 2 + state}


@dataclass(frozen=True)
class _Covariance:
    precision: np.ndarray
    logdet: np.ndarray
    counts: np.ndarray

    def nll(self, residuals: np.ndarray, groups: np.ndarray) -> float:
        total = len(residuals) * residuals.shape[1] * np.log(2 * np.pi)
        for idx, (precision, logdet) in enumerate(zip(self.precision, self.logdet, strict=True)):
            r = residuals[groups == idx]
            total += len(r) * logdet + np.einsum('ni,ij,nj->', r, precision, r)
        return float(total / (2 * residuals.size))


def _fit_covariance(residual: np.ndarray, groups: np.ndarray, count: int, pooled: np.ndarray, cfg: dict) -> _Covariance:
    counts = np.bincount(groups, minlength=count)
    if counts.min() < cfg['min_fit_bin_count']:
        raise DiagnosticError(f'Covariance bins have inadequate fit support: {counts.tolist()}')
    shrink = cfg['covariance_shrinkage']
    precision, logdet = [], []
    for idx, n in enumerate(counts):
        raw = pooled
        if count > 1:
            r = residual[groups == idx]
            raw = (1-shrink) * (r.T @ r / n) + shrink * pooled
        eig, vec = np.linalg.eigh(raw)
        eig = np.maximum(eig, cfg['covariance_floor'])
        precision.append((vec / eig) @ vec.T)
        logdet.append(np.log(eig).sum())
    return _Covariance(np.stack(precision), np.array(logdet), counts)


@dataclass(frozen=True)
class Prediction:
    origins: np.ndarray
    means: dict[str, np.ndarray]
    covariance_bins: dict[str, np.ndarray]


@dataclass(frozen=True)
class Diagnostics:
    lookback: int
    transition: _Affine
    readout: _Affine
    heads: dict[str, _Affine]
    state_cut: float
    quality_cut: float
    covariance: dict[str, _Covariance]
    persistence_axis: np.ndarray
    persistence_cuts: dict[str, float]
    fit_origins: int

    def predict(self, frames: Frames) -> Prediction:
        """Forecast even at the last released frame; do not consult its undisclosed probe."""
        if len(frames.context) < self.lookback + 1:
            raise DiagnosticError('Phase does not contain a full history')
        origins = _origins(frames, self.lookback)
        base = self.readout(self.transition(frames.context[origins]))
        designs = _design(frames, origins, self.lookback, self.transition)
        return Prediction(origins, {'backbone': base, **{
            name: base + head(designs[name]) for name, head in self.heads.items()
        }}, _covariance_groups(frames, origins, self.state_cut, self.quality_cut))


def fit(frames: Frames, information: dict, cfg: dict) -> Diagnostics:
    lookback = information['lookback_frames']
    context, quality, probe = frames.context, frames.quality, frames.probe
    if (context.ndim != 2 or probe.ndim != 2 or quality.ndim != 1 or probe.shape[1] < 1
            or not len(context) == len(quality) == len(probe) or len(context) <= lookback + 1
            or not all(np.isfinite(a).all() for a in (context, quality, probe))):
        raise DiagnosticError('Invalid delivered training context, quality or probe')
    transition = _fit_affine(context[:-1], context[1:], cfg)
    readout = _fit_affine(context, probe, cfg)
    origins = np.arange(lookback, len(context) - 1)
    base = readout(transition(context[origins]))
    residuals = probe[origins + 1] - base
    designs = _design(frames, origins, lookback, transition)
    heads = {name: _fit_affine(x, residuals, cfg) for name, x in designs.items()}
    err = {name: residuals - heads[name](designs[name]) for name in ('linear', 'quality', 'full')}
    state_cut = float(np.median(context[origins, 0]))
    quality_cut = float(np.median(quality[origins]))
    bins = _covariance_groups(frames, origins, state_cut, quality_cut)
    sizes = {'pooled': 1, 'state': 2, 'quality': 2, 'quality_state': 4}
    pooled = err['full'].T @ err['full'] / len(origins)
    covariance = {k: _fit_covariance(err['full'], bins[k], n, pooled, cfg) for k, n in sizes.items()}
    _, directions = np.linalg.eigh(err['linear'].T @ err['linear'])
    axis = directions[:, -1]
    cuts = {name: float(np.median(err[name] @ axis)) for name in ('linear', 'quality')}
    return Diagnostics(lookback, transition, readout, heads, state_cut, quality_cut,
                       covariance, axis, cuts, len(origins))


def _repeat_excess(label: np.ndarray, origins: np.ndarray) -> float:
    contiguous = np.diff(origins) == 1
    if not contiguous.any():
        raise DiagnosticError('No adjacent origins for the residual persistence diagnostic')
    left, right = label[:-1][contiguous], label[1:][contiguous]
    p, q = left.mean(), right.mean()
    return float((left == right).mean() - (p*q + (1-p)*(1-q)))


def score(model: Diagnostics, frames: Frames, pred: Prediction) -> dict:
    # Every head is scored on the same present context and t+1 target support.
    n = int(np.searchsorted(pred.origins, len(frames.probe)-1))
    origins = pred.origins[:n]
    truth = frames.probe[origins + 1]
    if not n or not np.isfinite(truth).all():
        raise DiagnosticError('Calibration probe targets are unavailable')
    residual = {name: truth - y[:n] for name, y in pred.means.items()}
    mse = {name: float(np.square(r).mean()) for name, r in residual.items()}
    nll = {name: cov.nll(residual['full'], pred.covariance_bins[name][:n])
           for name, cov in model.covariance.items()}
    if not (mse['linear'] > 0 and mse['quality'] > 0 and np.isfinite(list(mse.values()) + list(nll.values())).all()):
        raise DiagnosticError('Nonfinite score or zero MSE reference')
    flags = {k: residual[k] @ model.persistence_axis > model.persistence_cuts[k] for k in ('linear', 'quality')}
    half = len(origins) // 2
    return {'fit_origins': model.fit_origins, 'calibration_origins': n,
            'mse': mse, 'gaussian_nll_per_probe': nll,
            'covariance_fit_counts': {k: v.counts.tolist() for k, v in model.covariance.items()},
            'metrics': {
                'quality_mse_gain': 1 - mse['quality']/mse['linear'],
                'curvature_mse_gain': 1 - mse['curvature']/mse['quality'],
                'history_mse_gain': 1 - mse['history']/mse['quality'],
                'cov_state_gain': nll['pooled'] - nll['state'],
                'cov_quality_gain': nll['pooled'] - nll['quality'],
                'cov_state_given_quality_gain': nll['quality'] - nll['quality_state'],
                'raw_repeat_excess': _repeat_excess(flags['linear'], origins),
                'quality_repeat_excess': _repeat_excess(flags['quality'], origins),
            },
            'quality_repeat_excess_by_half': [_repeat_excess(flags['quality'][part], origins[part])
                                              for part in (slice(0, half), slice(half, None))]}


def _assert_prefix(expected: Prediction, observed: Prediction, cut: int) -> None:
    n = int(np.searchsorted(expected.origins, cut))
    m = int(np.searchsorted(observed.origins, cut))
    if (not n or not np.array_equal(expected.origins[:n], observed.origins[:m])
            or any(not np.array_equal(v[:n].view(np.uint64), observed.means[k][:m].view(np.uint64))
                   for k, v in expected.means.items())
            or any(not np.array_equal(v[:n], observed.covariance_bins[k][:m])
                   for k, v in expected.covariance_bins.items())):
        raise DiagnosticError(f'Noncausal or empty prediction prefix before offset {cut}')


def audit_prefix(model: Diagnostics, frames: Frames, expected: Prediction, information: dict) -> dict:
    checks = []
    for cut in information['prefix_perturbation_offsets']:
        _assert_prefix(expected, model.predict(frames[:cut]), cut)
        checks.append({'condition': 'truncated', 'cut_exclusive': cut})
        for label, poison in (('future_nan', np.nan), ('future_large', information['poison_constant'])):
            x, q = frames.context.copy(), frames.quality.copy()
            x[cut:], q[cut:] = poison, poison
            _assert_prefix(expected, model.predict(Frames(x, q, frames.probe)), cut)
            checks.append({'condition': label, 'cut_exclusive': cut})
    for label, poison in (('hidden_probe_nan', np.nan), ('hidden_probe_large', information['poison_constant'])):
        altered = Frames(frames.context, frames.quality, np.full_like(frames.probe, poison))
        cut = len(frames.context)
        _assert_prefix(expected, model.predict(altered), cut)
        checks.append({'condition': label, 'cut_exclusive': cut})
    return {'pass': True, 'max_abs_mean_delta': 0.0, 'covariance_bin_changes': 0, 'checks': checks}

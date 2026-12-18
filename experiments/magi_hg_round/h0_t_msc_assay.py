"""Fit-only BOLD forecasting and generation on a fixed complete-volume release grid."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .h0_hcptrt_projection import _need
from ..zebrafish_v2_round import pg2_slow_fast_generation as pg2


@dataclass(frozen=True)
class Model:
    start: np.ndarray
    center: np.ndarray | None = None
    rho: np.ndarray | None = None
    innovation: np.ndarray | None = None
    basis: np.ndarray | None = None
    readout_noise: np.ndarray | None = None


def _released(values, spans):
    valid = np.zeros(len(values), dtype=bool)
    for lo, hi in spans:
        valid[lo:hi] = np.isfinite(values[lo:hi]).all(axis=1)
    return valid


def _ewma(values, indices, alpha, *, relative, floor=1e-6):
    out = np.empty((len(indices), values.shape[1]))
    state = values[indices[0]].copy() if relative else np.zeros(values.shape[1])
    for j, i in enumerate(indices):
        x = values[i]
        state += alpha * (x - state)
        out[j] = (x - state) / np.maximum(np.abs(state), floor) if relative else state
    return out


def _prepare(values, valid, cfg, arm):
    fit, cal, ev = (cfg['split_frames'][key] for key in ('fit', 'calibration', 'evaluation'))
    fit_ids = fit[0] + np.flatnonzero(valid[slice(*fit)])
    post_ids = cal[0] + np.flatnonzero(valid[cal[0]:ev[1]])
    _need(len(fit_ids) > max(cfg['pca_dims']) and len(post_ids) > 0, 'Insufficient fully delivered BOLD frames')
    scale = cfg['scale_floor']
    if arm == 'causal_ewma':
        alpha = -np.expm1(-cfg['_tr_s'] / cfg['ewma_tau_s'])
        train = _ewma(values, fit_ids, alpha, relative=True, floor=scale)
        post = _ewma(values, post_ids, alpha, relative=True, floor=scale)
    else:
        _need(arm == 'raw_slow_drift', 'Unregistered BOLD preprocessing arm')
        train, post = values[fit_ids], values[post_ids]
    center = train.mean(axis=0)
    sigma = np.maximum(train.std(axis=0), scale)
    z = np.full(values.shape, np.nan)
    z[fit_ids] = (train - center) / sigma
    z[post_ids] = (post - center) / sigma
    return z, fit_ids, post_ids


def _ar(x, y, minimum, cap):
    var = np.einsum('ij,ij->j', x, x)
    lag = np.einsum('ij,ij->j', x, y)
    rho = np.clip(np.divide(lag, var, out=np.zeros_like(lag), where=var > 0), minimum, cap)
    noise = np.sqrt(np.mean(np.square(y - x * rho), axis=0))
    return rho, noise


def _fit(z, fit_ids, post_ids, origins, cfg):
    keep = np.diff(fit_ids) == 1
    _need(np.count_nonzero(keep) >= max(cfg['pca_dims']), 'Insufficient adjacent BOLD training pairs')
    previous, following = fit_ids[:-1][keep], fit_ids[1:][keep]
    x, y = z[previous], z[following]
    rho, innovation = _ar(x, y, 0.0, cfg['rho_cap'])
    initial = z[origins]
    local_alpha = -np.expm1(-cfg['_tr_s'] * np.log(2.0) / cfg['local_mean_half_life_s'])
    post_levels = _ewma(z, post_ids, local_alpha, relative=False)
    fit_levels = _ewma(z, fit_ids, local_alpha, relative=False)[:-1][keep]
    local_residual = y - (fit_levels + rho * (x - fit_levels))
    zero = np.zeros(z.shape[1])
    models = {'train_mean': Model(np.broadcast_to(zero, initial.shape)), 'persistence': Model(initial),
              'diag_ar1': Model(initial, zero, rho, innovation),
              'local_causal': Model(initial, post_levels[np.searchsorted(post_ids, origins)], rho,
                                    np.sqrt(np.mean(np.square(local_residual), axis=0)))}
    train = z[fit_ids]
    _, singular, full_basis = np.linalg.svd(train, full_matrices=False)
    d = max(cfg['pca_dims'])
    _need(singular[d - 1] > np.finfo(np.float64).eps * max(train.shape) * singular[0],
          'BOLD training sample cannot support the frozen PCA ranks')
    basis = full_basis[:d]
    pivots = np.argmax(np.abs(basis), axis=1)
    basis *= np.where(basis[np.arange(d), pivots] < 0.0, -1.0, 1.0)[:, None]
    tx, ty, ti, ttrain = (a @ basis.T for a in (x, y, initial, train))
    poles, sigma = _ar(tx, ty, cfg['ou_rho_min'], cfg['rho_cap'])
    for rank in cfg['pca_dims']:
        load = basis[:rank]
        residual = train - ttrain[:, :rank] @ load
        models[f'pca_ou_{rank}'] = Model(ti[:, :rank], np.zeros(rank), poles[:rank], sigma[:rank], load,
                                          np.sqrt(np.mean(np.square(residual), axis=0)))
    return models


def _path_means(model, steps):
    if model.rho is None:
        return np.broadcast_to(model.start[:, None], (len(model.start), steps, model.start.shape[1]))
    powers = model.rho ** np.arange(1, steps + 1)[:, None]
    centered = model.start - model.center
    center = model.center if model.center.ndim == 1 else model.center[:, None]
    paths = center + centered[:, None] * powers
    return paths if model.basis is None else paths @ model.basis


def _rollout(model, index, means, truth, rng, draws):
    if model.rho is None:
        return np.broadcast_to(means, (draws, *means.shape)), None
    center = model.center if model.center.ndim == 1 else model.center[index]
    states = rng(0).standard_normal((draws, len(means), len(model.rho)))
    states *= model.innovation
    x = model.start[index] - center
    for t in range(len(means)):
        states[:, t] += model.rho * x
        x = states[:, t]
    states += center
    if model.basis is None:
        return states, None
    noise = rng(1).standard_normal((draws, *means.shape))
    noise *= model.readout_noise
    return states @ model.basis + noise, (truth @ model.basis.T) @ model.basis + noise


def _ensemble_scores(model, model_number, cfg, seed_index, arm_index, origins, means, target):
    cfg_score = cfg['scoring']
    metrics, floor = [], []
    for i, origin in enumerate(origins):
        truth = target[i]
        ref = pg2._path_statistics(truth[None], cfg_score)
        def rng(tag):
            return np.random.default_rng(np.random.SeedSequence([cfg['seed'], seed_index, arm_index,
                                                                  model_number, int(origin), tag]))
        generated, oracle = _rollout(model, i, means[i], truth, rng, cfg['draws'])
        metrics.append(pg2._score(pg2._ensemble(generated, cfg_score), truth, ref))
        if oracle is not None:
            floor.append(pg2._score(pg2._ensemble(oracle, cfg_score), truth, ref))
    def average(rows):
        return {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
    return average(metrics), average(floor) if floor else None


def score_run(values, cfg, seed_index):
    """On a common grid, compare causal paths and an explicit future-conditioned floor."""
    settings = {**cfg['stage1'], '_tr_s': cfg['stage0']['nominal_tr_s']}
    split = settings['split_frames']
    values = np.asarray(values, dtype=np.float64)
    _need(values.shape == (cfg['stage0']['volumes'], cfg['stage0']['required_parcels']), 'Wrong BOLD assay shape')
    spans = [split[key] for key in ('fit', 'calibration', 'evaluation')]
    valid = _released(values, spans)
    t = settings['rollout_tr']
    start, stop = split['evaluation']
    planned = np.arange(start - 1, stop - t, t)
    _need(len(planned) == settings['planned_origin_count'], 'Frozen forecast grid changed')
    windows = planned[:, None] + np.arange(1, t + 1)
    keep = valid[planned] & valid[windows].all(axis=1)
    origins, windows = planned[keep], windows[keep]
    _need(len(origins) >= settings['minimum_complete_origins'], 'Fewer than eight complete common BOLD origins')
    cut = settings['forecast_prefix_cut_frame']
    before = origins < cut
    _need(before.any(), 'Missing observed origins before the forecast prefix cut')
    mutated = np.full_like(values, np.nan)
    mutated[valid] = values[valid]
    to_poison = np.flatnonzero(valid[cut:]) + cut
    mutated[to_poison] += 1e5 + np.arange(values.shape[1])
    arms, audit = {}, {}
    for j, arm in enumerate(settings['preprocessing']):
        z, fit, post = _prepare(values, valid, settings, arm)
        shifted, sf, sp = _prepare(mutated, valid, settings, arm)
        models = _fit(z, fit, post, origins, settings)
        controls = _fit(shifted, sf, sp, origins, settings)
        target = z[windows]
        scores, checks = {}, {}
        for m, name in enumerate(settings['models']):
            model = models[name]
            mean = _path_means(model, t)
            control = _path_means(controls[name], t)
            difference = float(np.max(np.abs(mean[before] - control[before])))
            _need(difference == 0.0, f'Future BOLD changed causal prefix: {arm}/{name}')
            checks[name] = difference
            error_by_step = np.square(mean - target).mean(axis=(0, 2)).cumsum()
            generation, oracle = _ensemble_scores(model, m, settings, seed_index, j, origins, mean, target)
            scores[name] = {'mse_by_h_tr': {str(h): float(error_by_step[h-1] / h)
                                            for h in settings['prediction_horizons_tr']}, 'generation': generation}
            if oracle is not None:
                scores[name]['obs_oracle'] = oracle
        arms[arm] = {'fit_complete_volumes': len(fit), 'adjacent_fit_pairs': int(np.count_nonzero(np.diff(fit) == 1)),
                     'models': scores}
        audit[arm] = checks
    return {'planned_origins': planned.tolist(), 'origins': origins.tolist(), 'arms': arms,
            'causality_audit': {'pass': True, 'cut_frame': cut, 'compared_origins': int(before.sum()),
                                'max_abs_deltas': audit},
            'complete_volumes_by_phase': {k: int(valid[slice(*split[k])].sum()) for k in ('fit', 'calibration', 'evaluation')}}

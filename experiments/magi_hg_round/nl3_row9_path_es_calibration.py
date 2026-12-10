"""Calibrate path energy-score resolution on synthetic probes with fixed forecasts."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

from .nl2_statespace import augmented_system, build_m1, kalman_filter
from .nl3_row9_synthetic import _es, _origins, _parameters, _path_law
from .nl3_statespace import simulate_m3


class _Norm:
    """Cached Gaussian norm integral; only the mean changes between histories."""

    def __init__(self, cov):
        self.eigenvalues, self.basis = eigh(cov, check_finite=False)
        self.trace = float(self.eigenvalues.sum())
        if self.eigenvalues[0] <= 0.0:
            raise ValueError('Synthetic probe law must be positive definite')

    def at(self, mean=None):
        scale = self.trace if mean is None else self.trace + float(mean @ mean)
        weights = self.eigenvalues / scale
        location = None if mean is None else np.square(self.basis.T @ mean) / scale

        def integrand(s):
            t = s*s
            if t == 0.0:
                return 1.0
            f = 2*t*weights
            log_laplace = -0.5 * np.log1p(f).sum()
            if location is not None:
                log_laplace -= t * (location / (1 + f)).sum()
            return -np.expm1(log_laplace) / t

        value, _ = quad(integrand, 0.0, np.inf, epsabs=2e-12, epsrel=2e-12)
        return float(np.sqrt(scale / np.pi) * value)


def _project_covariance(covariance, readout, variance):
    d = readout.shape[1]
    frames = len(covariance) // d
    dimension = frames * len(variance)
    blocks = covariance.reshape(frames, d, frames, d)
    cov = np.einsum('ai,tisj,bj->tasb', readout, blocks, readout, optimize=True).reshape(dimension, dimension)
    cov.flat[::dimension+1] += np.tile(variance, frames)
    return 0.5 * (cov + cov.T)


def _readout(cfg):
    plan = cfg['path_es']
    rng = np.random.default_rng(np.random.SeedSequence([cfg['base_seed'], plan['lane_seed'], 0]))
    m = rng.standard_normal((plan['readout_channels'], cfg['generator']['dimension']))
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    white, _ = _parameters(cfg, 0.0)
    law = build_m1(white, plan['numerical_tolerance'])
    chart_cov = law.H @ law.cov0 @ law.H.T + law.RR
    noise = plan['readout_noise_variance']
    scales = np.sqrt(np.einsum('ij,ij->i', m @ chart_cov, m) + noise)
    return m / scales[:, None], noise / scales**2


def _rng(cfg, world, replicate, purpose, *suffix):
    lane_seed = cfg['path_es']['lane_seed']
    return np.random.default_rng(np.random.SeedSequence([cfg['base_seed'], lane_seed, 1,
                                                        world, replicate, purpose, *suffix]))


def _mean_paths(model, filtered, readout, frames):
    read = readout @ model.H
    means = np.empty((len(filtered), frames, len(readout)))
    for t in range(frames):
        filtered = filtered @ model.F.T + model.c
        means[:, t] = filtered @ read.T
    return means


def _draw_probes(z, chol, chart_dimension, noise, readout, mean):
    paths = (z @ chol.T).reshape(len(z), len(mean), chart_dimension)
    return (paths @ readout.T + mean + noise).reshape(len(z), -1)


def _collect_histories(cfg, world, true_params, true_model, ref_model, readout, sd, origins):
    g, plan = cfg['generator'], cfg['path_es']
    shape = (plan['replicates_per_world'], len(origins))
    true_mean = np.empty((*shape, len(true_model.F)))
    ref_mean = np.empty((*shape, len(ref_model.F)))
    probes = np.empty((*shape, plan['path_frames'], len(sd)))
    indices = np.asarray(origins)[:, None] + np.arange(1, plan['path_frames'] + 1)
    for rep in range(shape[0]):
        x = simulate_m3(true_params, g['score_frames'], 0, _rng(cfg, world, rep, 0))
        prefix = x[:origins[-1]+1]
        true_mean[rep] = kalman_filter(prefix, true_model).filt_mean[origins]
        ref_mean[rep] = kalman_filter(prefix, ref_model).filt_mean[origins]
        probes[rep] = x[indices] @ readout.T + _rng(cfg, world, rep, 1).standard_normal(probes[rep].shape) * sd
    return true_mean, ref_mean, probes


def _gain(scores):
    means = scores.mean(axis=1)
    if np.any(means[:, 1] <= 0.0):
        raise ValueError('Relative energy-score gain requires a positive collapsed-reference ES')
    return (means[:, 1] - means[:, 0]) / means[:, 1]


def _rmse(delta):
    return float(np.sqrt(np.mean(delta**2)))


def _world(task):
    cfg, index, world, readout, variance = task
    plan = cfg['path_es']
    frames, tol = plan['path_frames'], plan['numerical_tolerance']
    n_small, n_large = plan['draws']
    small, large = plan['windows']
    reps = plan['replicates_per_world']
    dim = cfg['generator']['dimension']
    rho = world['rho']
    ref_params, true_params = _parameters(cfg, rho)
    p, q = augmented_system(true_params, tol), build_m1(ref_params, tol)
    origins, subset = _origins({'generator': cfg['generator'], 'scoring': plan})
    sd = np.sqrt(variance)
    p_obs, q_obs, y = _collect_histories(cfg, index, true_params, p, q, readout, sd, origins)
    zero_history = np.zeros((origins[-1]+1, dim))
    # Conditional covariances depend on origin length but not on history values.
    pf, qf = kalman_filter(zero_history, p), kalman_filter(zero_history, q)
    modes = ('oracle', 'exact', 'independent_small', 'independent_large', 'shared_large')
    components = {key: np.empty((reps, len(origins), 2)) for key in modes}
    size = frames * len(variance)
    normalization = np.sqrt(size)
    for pos, origin in enumerate(origins):
        path_p, path_q = _path_law(p, pf, origin, frames), _path_law(q, qf, origin, frames)
        pc = _project_covariance(path_p.cov, readout, variance)
        qc = _project_covariance(path_q.cov, readout, variance)
        pn, qn, crossing = _Norm(pc), _Norm(qc), _Norm(pc + qc)
        within_p, within_q = pn.at() / np.sqrt(2), qn.at() / np.sqrt(2)
        pm = _mean_paths(p, p_obs[:, pos], readout, frames)
        qm = _mean_paths(q, q_obs[:, pos], readout, frames)
        for rep in range(reps):
            pm_flat, qm_flat = pm[rep].ravel(), qm[rep].ravel()
            truth = y[rep, pos].ravel()
            expected_q = crossing.at(qm_flat - pm_flat) - within_q
            if (expected_q - within_p) / normalization < -tol:
                raise ValueError(f'Negative oracle energy regret in {world["id"]}/{rep}/{origin}')
            components['oracle'][rep, pos] = np.array([within_p, expected_q]) / normalization
            components['exact'][rep, pos] = np.array([pn.at(pm_flat-truth) - within_p,
                                                      qn.at(qm_flat-truth) - within_q]) / normalization
            rng = _rng(cfg, index, rep, 2, origin)
            z = rng.standard_normal((n_large, frames * dim))
            noise = rng.standard_normal((n_large, frames, len(sd))) * sd
            dp = _draw_probes(z, path_p.chol, dim, noise, readout, pm[rep])
            shared = _draw_probes(z, path_q.chol, dim, noise, readout, qm[rep])
            independent = _draw_probes(rng.standard_normal(z.shape), path_q.chol, dim,
                                       rng.standard_normal(noise.shape) * sd, readout, qm[rep])
            p_large = _es(dp, truth)
            components['independent_small'][rep, pos] = (_es(dp[:n_small], truth),
                                                          _es(independent[:n_small], truth))
            components['independent_large'][rep, pos] = (p_large, _es(independent, truth))
            components['shared_large'][rep, pos] = (p_large, _es(shared, truth))
    return _summarize(plan, world, components, subset)


def _summarize(plan, world, components, subset):
    small, large = plan['windows']
    n_small, n_large = plan['draws']
    gate = plan['min_relative_gain']
    oracle = {small: _gain(components['oracle'][:, subset]), large: _gain(components['oracle'])}
    exact = {small: _gain(components['exact'][:, subset]), large: _gain(components['exact'])}
    reference_pass = oracle[large] >= gate
    trials = [{'replicate': rep, 'oracle_gain': {str(n): float(values[rep]) for n, values in oracle.items()},
               'infinite_draw_gain': {str(n): float(values[rep]) for n, values in exact.items()},
               'modes': {}} for rep in range(len(reference_pass))]
    summary = {'oracle_mean_gain': float(oracle[large].mean()),
               'oracle_passes': int(reference_pass.sum()), 'n': len(reference_pass),
               'window_subsample_rmse': _rmse(oracle[small] - oracle[large]),
               'realized_truth_rmse': {str(n): _rmse(exact[n] - oracle[n]) for n in oracle},
               'infinite_draw_passes': {str(n): int(np.count_nonzero(exact[n] >= gate)) for n in exact},
               'modes': {}}
    for key, n, coupled in (('independent_small', n_small, False), ('independent_large', n_large, False),
                           ('shared_large', n_large, True)):
        for windows in ((large,) if coupled else (small, large)):
            selected = components[key] if windows == large else components[key][:, subset]
            gains = _gain(selected)
            passes = gains >= gate
            mode = f'{"shared" if coupled else "independent"}_{n}x{windows}'
            summary['modes'][mode] = {'mean_gain': float(gains.mean()), 'passes': int(passes.sum()),
                                      'false_passes': int(np.count_nonzero(passes & ~reference_pass)),
                                      'misses': int(np.count_nonzero(~passes & reference_pass)),
                                      'draw_rmse': _rmse(gains - exact[windows]),
                                      'total_rmse_to_oracle16': _rmse(gains - oracle[large])}
            for row, val in zip(trials, gains, strict=True):
                row['modes'][mode] = float(val)
    null_error = None
    if world['rho'] == 0.0:
        null_error = max(float(np.abs(v[..., 0] - v[..., 1]).max()) for k, v in components.items()
                         if k in ('oracle', 'exact', 'shared_large'))
        if null_error > plan['numerical_tolerance']:
            raise ValueError(f'Equivalent probe-law ES scores disagree: {null_error:.3g}')
    return {**world, 'trials': trials, 'summary': summary, 'null_control_max_error': null_error}


def run(cfg, jobs):
    plan = cfg['path_es']
    readout, variance = _readout(cfg)
    tasks = [(cfg, i, world, readout, variance) for i, world in enumerate(plan['worlds'])]
    if jobs == 1:
        worlds = list(map(_world, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=get_context('spawn')) as pool:
            worlds = list(pool.map(_world, tasks))
    origins, subset = _origins({'generator': cfg['generator'], 'scoring': plan})
    return {'readout': {'matrix': readout.tolist(), 'noise_variance': variance.tolist()},
            'origins': origins, 'small_origins': [origins[i] for i in subset],
            'min_relative_gain': plan['min_relative_gain'], 'worlds': worlds}

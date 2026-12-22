"""Diagnose NL3 row 9 with stationary synthetic worlds only; no animal I/O."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from multiprocessing import get_context
import os
import platform

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.linalg import eigh, eigvalsh, solve_triangular
from scipy.spatial.distance import cdist, pdist

from . import launch_contract as contract
from . import nl2_analysis as nl2
from . import nl3_statespace as n3
from .nl2_statespace import (LGSSM, augmented_system, build_m1, em_fit_augmented,
                             em_fit_m1, floor_spd, kalman_filter)

PROTOCOL = {
    'path': 'results/magi_hg/nl3_row9_synthetic_diagnostic_v1_protocol.json',
    'sha256': 'e01556848861b4c7aeb55e1728953768a684c92485128421660c376e18b70230',
    'commit': 'bf39bb734d16d90ed39cbcdd2dcad42b0cc3afcb',
}
ARMS = ('m1', 'm2', 'm3')
SOURCES = ('nl3_row9_synthetic.py', 'nl3_statespace.py', 'nl2_analysis.py', 'nl2_statespace.py',
           'nl1_models.py', 'nl0_residual_diagnostics.py', 'launch_contract.py')
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def _rng(cfg, purpose, replicate, *tags):
    return np.random.default_rng(np.random.SeedSequence([cfg['base_seed'], purpose, replicate, *tags]))


def _parameters(cfg, rho):
    g = cfg['generator']
    d = g['dimension']
    a = np.zeros((d, d))
    for i, (radius, theta) in enumerate(zip(g['rotation_radii'], g['rotation_angles_radians'], strict=True)):
        c, s = np.cos(theta), np.sin(theta)
        a[2*i:2*i+2, 2*i:2*i+2] = radius * np.array([[c, -s], [s, c]])
    b = np.linspace(*g['intercept_endpoints'], d)
    q = np.diag(np.linspace(*g['total_forcing_variance_endpoints'], d))
    r = g['measurement_variance_multiple'] * q
    fraction = g['stationary_colored_fraction']
    return ({'A': a, 'b': b, 'Q': q, 'R': r},
            {'A': a, 'b': b, 'Qs': (1 - fraction) * q, 'Qw': (1 - rho*rho) * fraction * q,
             'R': r, 'rho': rho})


def _origins(cfg):
    g, score = cfg['generator'], cfg['scoring']
    h = score['path_frames']
    small, large = score['windows']
    grid = np.arange(g['score_warmup_frames'], g['score_frames'] - h, h)
    origins = grid[np.linspace(0, len(grid) - 1, large, dtype=int)]
    return origins.tolist(), np.linspace(0, large - 1, small, dtype=int)


@dataclass(frozen=True)
class _PathLaw:
    mean: np.ndarray
    cov: np.ndarray
    chol: np.ndarray


def _path_law(model, filtered, origin, frames):
    """Joint law of x[origin+1:origin+1+frames] given history through origin."""
    f, h = model.F, model.H
    mu, p = filtered.filt_mean[origin], filtered.filt_cov[origin]
    d = len(model.RR)
    lag = np.empty((frames, d, len(f)))
    lag[0] = h
    for t in range(1, frames):
        lag[t] = lag[t - 1] @ f
    mean = np.empty((frames, d))
    cov = np.empty((frames, d, frames, d))
    for t in range(frames):
        mu = f @ mu + model.c
        p = f @ p @ f.T + model.QQ
        mean[t] = h @ mu
        col = lag[:frames-t] @ (p @ h.T)
        col[0] += model.RR
        cov[t:, :, t, :] = col
        cov[t, :, t:, :] = col.transpose(2, 0, 1)
    cov = cov.reshape(frames*d, frames*d)
    cov = 0.5 * (cov + cov.T)
    return _PathLaw(mean.ravel(), cov, np.linalg.cholesky(cov))


def _kl_per_dim(p_mean, p_chol, q_mean, q_chol):
    w = solve_triangular(q_chol, p_chol, lower=True, check_finite=False)
    z = solve_triangular(q_chol, p_mean - q_mean, lower=True, check_finite=False)
    n = len(z)
    return float((np.einsum('ij,ij->', w, w) + z @ z - n - 2*np.log(w.diagonal()).sum()) / (2*n))


def _log_score(law, truth):
    z = solve_triangular(law.chol, truth - law.mean, lower=True, check_finite=False)
    return float(0.5 * np.log(2*np.pi) + (np.log(law.chol.diagonal()).sum() + 0.5*z @ z) / len(z))


def _gaussian_expected_norm(cov, mean=None):
    """Integrate E||Z|| via the Laplace transform of ||Z||², Z Gaussian."""
    if mean is None:
        eig = eigvalsh(cov, check_finite=False)
        scale = float(eig.sum())
        location = None
    else:
        eig, u = eigh(cov, check_finite=False)
        scale = float(eig.sum() + mean @ mean)
        location = np.square(u.T @ mean) / scale
    lam = eig / scale

    def integrand(s):
        t = s*s
        if t == 0.0:
            return 1.0
        v = (2*t) * lam
        log_laplace = -0.5 * np.log1p(v).sum()
        if location is not None:
            log_laplace -= t * (location / (1 + v)).sum()
        return -np.expm1(log_laplace) / t

    integral, _ = quad(integrand, 0.0, np.inf, epsabs=2e-12, epsrel=2e-12)
    return float(np.sqrt(scale / np.pi) * integral)


def _expected_es_gain(truth, ref):
    between = _gaussian_expected_norm(truth.cov + ref.cov, truth.mean - ref.mean)
    within_truth = _gaussian_expected_norm(2.0 * truth.cov)
    within_ref = _gaussian_expected_norm(2.0 * ref.cov)
    return float((between - 0.5 * (within_truth + within_ref)) / np.sqrt(len(truth.mean)))


def _es(draws, value):
    return float((cdist(draws, value[None, :]).mean() - 0.5*pdist(draws).mean()) / np.sqrt(len(value)))


def _draw_witness(cfg, replicate, origin, p, q, y, margins, shared, w):
    draws = cfg['scoring']['draws']
    for trial in range(len(shared)):
        rng = _rng(cfg, 2, replicate, trial, origin)
        z = rng.standard_normal((draws[-1], len(y)))
        p_draw = z @ p.chol.T + p.mean
        q_shared = z @ q.chol.T + q.mean
        q_independent = rng.standard_normal(z.shape) @ q.chol.T + q.mean
        for j, n in enumerate(draws):
            p_es = _es(p_draw[:n], y)
            margins[j, trial, w] = _es(q_independent[:n], y) - p_es
        shared[trial, w] = _es(q_shared, y) - p_es


def _ensemble_summary(values):
    return {'mean_margin': float(values.mean()), 'sd_across_draw_repeats': float(values.std(ddof=1)),
            'margins_by_draw_repeat': values.tolist()}


def _oracle(cfg, replicate, rho, score_x, matched, truth, origins, subset):
    g, s = cfg['generator'], cfg['scoring']
    frames, repeats, tol = s['path_frames'], s['draw_repeats_per_forecast'], s['numerical_tolerance']
    d = g['dimension']
    p_filter, q_filter = kalman_filter(score_x, truth), kalman_filter(score_x, matched)
    gap = (q_filter.frame_nll - p_filter.frame_nll) / d
    independent = np.empty((len(s['draws']), repeats, len(origins)))
    shared = np.empty((repeats, len(origins)))
    rows = []
    max_errors = {'chain_log_score': 0.0, 'oracle_path_mean_delta': 0.0, 'oracle_path_cov_delta': 0.0}
    for w, o in enumerate(origins):
        p, q = _path_law(truth, p_filter, o, frames), _path_law(matched, q_filter, o, frames)
        target = score_x[o+1:o+1+frames].ravel()
        p_loss, q_loss = _log_score(p, target), _log_score(q, target)
        max_errors['chain_log_score'] = max(max_errors['chain_log_score'],
            abs(p_loss - p_filter.frame_nll[o:o+frames].mean() / d),
            abs(q_loss - q_filter.frame_nll[o:o+frames].mean() / d))
        max_errors['oracle_path_mean_delta'] = max(max_errors['oracle_path_mean_delta'],
                                                  float(np.max(np.abs(p.mean - q.mean))))
        max_errors['oracle_path_cov_delta'] = max(max_errors['oracle_path_cov_delta'],
                                                 float(np.max(np.abs(p.cov - q.cov))))
        row = {'origin': o, 'one_step_kl_nats_per_dim': _kl_per_dim(p.mean[:d], p.chol[:d, :d],
                                                                 q.mean[:d], q.chol[:d, :d]),
               'path_kl_nats_per_dim_frame': _kl_per_dim(p.mean, p.chol, q.mean, q.chol),
               'sample_path_log_margin': q_loss - p_loss, 'expected_path_es_gain': _expected_es_gain(p, q)}
        if min(row[k] for k in ('one_step_kl_nats_per_dim', 'path_kl_nats_per_dim_frame',
                                'expected_path_es_gain')) < -tol:
            raise ValueError(f'Negative expected oracle regret: replicate={replicate}, rho={rho}, origin={o}')
        rows.append(row)
        _draw_witness(cfg, replicate, o, p, q, target, independent, shared, w)
    if max_errors['chain_log_score'] > tol:
        raise ValueError(f'Dense path law disagrees with causal-chain log score: {max_errors}')
    if rho == 0.0:
        null_max = max(*max_errors.values(), float(np.abs(gap).max()), float(np.abs(shared).max()),
                       *(abs(v) for row in rows for key, v in row.items() if key != 'origin'))
        if null_max > tol:
            raise ValueError(f'Observational-equivalence control failed: {null_max}')
    else:
        null_max = None
    small, large = s['windows']
    sampled = {}
    for j, n in enumerate(s['draws']):
        sampled[f'independent_{n}x{small}'] = _ensemble_summary(independent[j][:, subset].mean(axis=1))
        sampled[f'independent_{n}x{large}'] = _ensemble_summary(independent[j].mean(axis=1))
    sampled[f'shared_{s["draws"][-1]}x{large}'] = _ensemble_summary(shared.mean(axis=1))
    warmup = g['score_warmup_frames']
    return {'one_step_margin_nats_per_dim': float(gap[warmup:].mean()),
            'mean_nll_per_dim': {'true': float(p_filter.frame_nll[warmup:].mean() / d),
                                 'collapsed_m1': float(q_filter.frame_nll[warmup:].mean() / d)},
            'window_means': {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'origin'},
            'window_scores': rows, 'sampled_path_es': sampled, 'path_checks': max_errors,
            'null_equivalence_max_error': null_max}


@dataclass(frozen=True)
class _Fit:
    parameters: dict
    model: LGSSM
    loglik: float
    meta: dict


def _record(cfg, x_fit, arm, params, meta):
    floor = cfg['refit']['eigenvalue_floor']
    model = build_m1(params, floor) if arm == 'm1' else augmented_system(params, floor)
    loglik = kalman_filter(x_fit, model).loglik
    diag = {**meta, 'fit_loglik_at_returned_parameters': loglik}
    for k in ('Q', 'Qs', 'Qw', 'R'):
        if k in params:
            diag[f'{k}_min_eigenvalue'] = float(eigvalsh(params[k], check_finite=False)[0])
    if 'rho' in params:
        rho = params['rho']
        var_w = float(np.trace(params['Qw'])) / (1 - rho*rho)
        diag.update(rho=rho, stationary_w_forcing_fraction=var_w / (var_w + float(np.trace(params['Qs']))))
    return _Fit(params, model, loglik, diag)


def _refit(cfg, x_fit, budget):
    em = {**cfg['refit'], 'max_iterations': budget}
    floor = em['eigenvalue_floor']
    p1, meta1 = nl2.fit_m1_protocol(x_fit, em, floor)
    selected = next(m for m in meta1['initializations'] if m['fraction'] == meta1['selected_fraction'])
    m1 = _record(cfg, x_fit, 'm1', p1, {**meta1, 'start': 'protocol',
                                         'iterations': selected['iterations'], 'converged': selected['converged']})
    p2, meta2 = nl2.fit_m2_protocol(x_fit, em, floor)
    m2 = _record(cfg, x_fit, 'm2', p2, {**meta2, 'start': 'protocol'})
    p3, meta3 = nl2.fit_m3_protocol(x_fit, p1, p2, m1.loglik, m2.loglik, em, floor)
    m3 = _record(cfg, x_fit, 'm3', p3, {**meta3, 'start': 'protocol'})
    return {'m1': m1, 'm2': m2, 'm3': m3}


def _extend(cfg, x_fit, arm, fit, start):
    em = cfg['refit']
    kwargs = dict(max_iter=em['extension_iterations'], tol=em['relative_loglik_tolerance'],
                  floor=em['eigenvalue_floor'])
    if arm == 'm1':
        result = em_fit_m1(x_fit, fit.parameters, **kwargs)
    else:
        result = em_fit_augmented(x_fit, fit.parameters, with_R=True, **kwargs)
    return _record(cfg, x_fit, arm, result.params,
                   {'start': start, 'iterations': result.iterations, 'converged': result.converged,
                    'trace_last_loglik': result.loglik, 'boundary_events': list(result.boundary)})


def _extended_fits(cfg, x_fit, base):
    em = cfg['refit']
    m1_next = _extend(cfg, x_fit, 'm1', base['m1'], 'continued_200')
    m3_next = _extend(cfg, x_fit, 'm3', base['m3'], 'continued_200')
    m1 = max((base['m1'], m1_next), key=lambda fit: fit.loglik)
    m3 = max((base['m3'], m3_next), key=lambda fit: fit.loglik)
    p = m1.parameters
    f, floor = em['nested_start_colored_fraction'], em['eigenvalue_floor']
    qs, qw = floor_spd((1 - f) * p['Q'], floor), floor_spd(f * p['Q'], floor)
    init = {'A': p['A'], 'b': p['b'], 'R': p['R'], 'rho': 0.0, 'Qs': qs, 'Qw': qw}
    nested = _record(cfg, x_fit, 'm3', init,
                     {'start': 'nested_m1_initial', 'iterations': 0,
                      'forcing_covariance_split_delta': float(np.max(np.abs(qs + qw - p['Q'])))})
    nested_next = _extend(cfg, x_fit, 'm3', nested, 'nested_m1_em')
    best = max((m3, nested, nested_next), key=lambda fit: fit.loglik)
    return ({**base, 'm1': m1, 'm3': m3}, {**base, 'm1': m1, 'm3': best},
            {'m1_continued_200': m1_next.meta, 'm3_continued_200': m3_next.meta,
             'nested_m1_initial': nested.meta, 'nested_m1_em': nested_next.meta})


def _strict_winner(scores):
    best = min(scores.values())
    winners = [arm for arm, value in scores.items() if value == best]
    return winners[0] if len(winners) == 1 else None


def _score_refits(cfg, replicate, score_x, fits, origins):
    g, s = cfg['generator'], cfg['scoring']
    cache = {}
    rows = {}
    for budget, models in fits.items():
        witness = budget == str(cfg['refit']['budgets'][0])
        nll, path_es = {}, {}
        for idx, arm in enumerate(ARMS):
            fit = models[arm]
            key = id(fit)
            if witness or key not in cache:
                filt = kalman_filter(score_x, fit.model)
                cache[key] = float(filt.frame_nll[g['score_warmup_frames']:].mean() / g['dimension'])
            nll[arm] = cache[key]
            if witness:
                h, n = s['path_frames'], s['draws'][0]
                values = []
                for o in origins:
                    paths = n3.conditional_rollout_state_space(
                        filt.filt_mean[o], filt.filt_cov[o], fit.model, h, n, _rng(cfg, 3, replicate, idx, o))
                    values.append(_es(paths.reshape(n, -1), score_x[o+1:o+1+h].ravel()))
                path_es[arm] = float(np.mean(values))
        row = {'mean_nll_per_dim': nll, 'm3_over_m1_nll': nll['m1'] - nll['m3'],
               'nll_winner': _strict_winner(nll), 'fits': {a: models[a].meta for a in ARMS}}
        if path_es:
            row.update(path_es=path_es, path_es_winner=_strict_winner(path_es))
        rows[budget] = row
    return rows


def _replicate(args):
    cfg, world, rep = args
    rho = world['rho']
    g, em = cfg['generator'], cfg['refit']
    p1, p3 = _parameters(cfg, rho)
    x_fit = n3.simulate_m3(p3, g['fit_frames'], 0, _rng(cfg, 0, rep))
    x_score = n3.simulate_m3(p3, g['score_frames'], 0, _rng(cfg, 1, rep))
    origins, subset = _origins(cfg)
    floor = em['eigenvalue_floor']
    p, q = augmented_system(p3, floor), build_m1(p1, floor)
    oracle = _oracle(cfg, rep, rho, x_score, q, p, origins, subset)
    fits = {str(n): _refit(cfg, x_fit, n) for n in em['budgets']}
    cont, multi, candidates = _extended_fits(cfg, x_fit, fits[str(em['budgets'][-1])])
    fits.update(continued=cont, multistart=multi)
    return {'world': world['id'], 'rho': rho, 'replicate': rep, 'oracle': oracle,
            'refit': _score_refits(cfg, rep, x_score, fits, [origins[i] for i in subset]),
            'extension_candidates': candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=1, help='single-threaded workers (default: 1)')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    threads = {k: os.environ.get(k) for k in THREADS}
    if any(v != '1' for v in threads.values()):
        parser.error('set all three BLAS/OMP thread variables to 1 before launching')
    cfg = contract.pinned_json(PROTOCOL)
    dest = contract.ROOT / cfg['artifact']
    if dest.exists():
        raise FileExistsError(dest.name)
    tasks = [(cfg, world, r) for world in cfg['worlds'] for r in range(cfg['replicates_per_world'])]
    if args.jobs == 1:
        rows = list(map(_replicate, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks)), mp_context=get_context('spawn')) as pool:
            rows = list(pool.map(_replicate, tasks))
    root = contract.ROOT / 'experiments/magi_hg_round'
    artifact = {
        'schema': 'magi_hg.nl3.row9_synthetic_diagnostic.result.v1', 'status': 'complete',
        'protocol': PROTOCOL, 'scope': cfg['scope'],
        'code_sha256': {path: sha256((root / path).read_bytes()).hexdigest() for path in SOURCES},
        'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                    'threads': threads, 'jobs': min(args.jobs, len(tasks))},
        'replicates': rows,
    }
    encoded = json.dumps(artifact, indent=2, allow_nan=False) + '\n'
    with dest.open('x', encoding='utf-8') as f:
        f.write(encoded)
    print(f'[row9 synthetic] complete: {len(rows)} replicates; {dest.name}', flush=True)


if __name__ == '__main__':
    main()

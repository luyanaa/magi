"""Synthetic calibration of a nested, practically relevant one-step NLL gain."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.stats import binomtest

from .nl1_models import fit_linear, floor_spd
from .nl2_statespace import augmented_system, build_m1, em_fit_augmented, em_fit_m1, kalman_filter
from .nl3_row9_synthetic import _parameters
from .nl3_statespace import simulate_m3


def _rank_p(null_margins, observed):
    null = np.asarray(null_margins)
    return (1 + int(np.count_nonzero(null >= observed))) / (1 + len(null))


def _candidate(x, params, build, floor, result=None):
    model = build(params, floor)
    diagnostic = {'train_loglik': kalman_filter(x, model).loglik,
                  'iterations': 0 if result is None else result.iterations,
                  'converged': None if result is None else result.converged,
                  'boundary_events': [] if result is None else list(result.boundary)}
    if result is not None:
        diagnostic['trace_last_loglik'] = result.loglik
    if 'rho' in params:
        diagnostic['rho'] = float(params['rho'])
        trace_w = float(np.trace(params['Qw'])) / (1 - params['rho']**2)
        diagnostic['stationary_colored_fraction'] = trace_w / (trace_w + float(np.trace(params['Qs'])))
    return params, model, diagnostic


def _fit(x, spec):
    floor = spec['eigenvalue_floor']
    opt = {'max_iter': spec['max_iterations'], 'tol': spec['relative_loglik_tolerance'], 'floor': floor}
    base = fit_linear(x, spec['ridge_relative'], floor)
    white = {}
    for f in spec['m1_initial_noise_fractions']:
        initial = {'A': base['A'], 'b': base['b'], 'Q': (1 - f) * base['Q'],
                   'R': np.diag(f * np.diag(base['Q']))}
        result = em_fit_m1(x, initial, **opt)
        white[f'fraction_{f:g}'] = _candidate(x, result.params, build_m1, floor, result)
    m1 = max(white, key=lambda tag: white[tag][2]['train_loglik'])
    p, model1, _ = white[m1]
    f = spec['m3_stationary_colored_fraction_at_start']
    qs = floor_spd((1 - f) * p['Q'], floor)
    joint = {}
    for rho in spec['m3_initial_rhos']:
        qw = floor_spd((1 - rho*rho) * f * p['Q'], floor)
        initial = {'A': p['A'], 'b': p['b'], 'R': p['R'], 'Qs': qs, 'Qw': qw, 'rho': rho}
        if rho == 0.0:
            joint['embedded_white'] = _candidate(x, initial, augmented_system, floor)
            joint['embedded_white'][2]['covariance_split_max_error'] = float(np.abs(qs + qw - p['Q']).max())
        result = em_fit_augmented(x, initial, with_R=True, **opt)
        joint[f'rho_{rho:g}'] = _candidate(x, result.params, augmented_system, floor, result)
    m3 = max(joint, key=lambda tag: joint[tag][2]['train_loglik'])
    return model1, joint[m3][1], {
        'm1': {'selected': m1, 'candidates': {tag: value[2] for tag, value in white.items()}},
        'm3': {'selected': m3, 'candidates': {tag: value[2] for tag, value in joint.items()}},
    }


def _replicate(task):
    cfg, group_index, group, rep = task
    g, rules = cfg['generator'], cfg['nll']
    floor = rules['fit']['eigenvalue_floor']
    rho = group['rho']
    collapsed, truth = _parameters(cfg, rho)
    r = group['measurement_multiplier'] * truth['R']
    truth['R'] = collapsed['R'] = r
    seed = [cfg['base_seed'], rules['lane_seed'], group_index, rep]
    x_fit = simulate_m3(truth, g['fit_frames'], 0, np.random.default_rng(np.random.SeedSequence([*seed, 0])))
    x_score = simulate_m3(truth, g['score_frames'], 0, np.random.default_rng(np.random.SeedSequence([*seed, 1])))
    model1, model3, fitting = _fit(x_fit, rules['fit'])
    warmup, d = g['score_warmup_frames'], g['dimension']

    def score(model):
        return kalman_filter(x_score, model).frame_nll[warmup:] / d

    m1, m3 = score(model1), score(model3)
    oracle = score(build_m1(collapsed, floor)) - score(augmented_system(truth, floor))
    null_error = float(np.abs(oracle).max()) if rho == 0 else None
    if null_error is not None and null_error > rules['numerical_tolerance']:
        raise ValueError(f'Zero-rho oracle mismatch in {group["id"]}/{rep}: {null_error:.3g}')
    return {'replicate': rep, 'origin_count': len(m1), 'mean_nll_per_dim': {'m1': float(m1.mean()),
             'm3': float(m3.mean())}, 'margin': float((m1 - m3).mean()),
            'oracle_margin': float(oracle.mean()), 'oracle_null_max_abs_error': null_error, 'fit': fitting}


def _rate(outcomes):
    n, k = len(outcomes), sum(outcomes)
    ci = binomtest(k, n).proportion_ci(0.95, method='exact')
    return {'n': n, 'count': k, 'rate': k / n, 'exact95': [float(ci.low), float(ci.high)]}


def _run(cfg, mapper):
    rules = cfg['nll']

    def collect(index, group):
        return list(mapper(_replicate, ((cfg, index, group, rep) for rep in range(group['replicates']))))

    cal = collect(0, rules['calibration'])
    null = np.array([r['margin'] for r in cal])
    alpha, gain = rules['alpha'], rules['min_gain_nats_per_dim']
    allowed_top_ranks = int(np.floor(alpha * (len(null) + 1)))
    critical = None if not allowed_top_ranks else float(np.sort(null)[-allowed_top_ranks])
    print(f'[nll] calibrated on {len(cal)} null trials; rank cutoff {critical}', flush=True)
    tested = []
    for i, group in enumerate(rules['validation'], 1):
        trials = collect(i, group)
        for r in trials:
            p = _rank_p(null, r['margin'])
            point, rank = r['margin'] >= gain, p <= alpha
            r.update(rank_p=p, gates={'raw_sign': r['margin'] > 0.0, 'gain_only': point,
                                      'rank_only': rank, 'rank_and_gain': rank and point})
        rates = {key: _rate([r['gates'][key] for r in trials]) for key in trials[0]['gates']}
        summary = {'rates': rates, 'mean_gain': float(np.mean([r['margin'] for r in trials])),
                   'mean_oracle_gain': float(np.mean([r['oracle_margin'] for r in trials]))}
        tested.append({**group, 'summary': summary, 'trials': trials})
        print(f'[nll] heldout {group["id"]}: {rates["rank_and_gain"]["count"]}/{len(trials)}', flush=True)
    null_checks = [r['oracle_null_max_abs_error'] for r in cal]
    null_checks.extend(r['oracle_null_max_abs_error'] for group in tested if group['rho'] == 0.0
                       for r in group['trials'])
    return {'null_calibration': {**rules['calibration'], 'alpha': alpha,
                                  'critical_margin_strictly_above': critical, 'trials': cal},
            'min_gain_nats_per_dim': gain, 'validation': tested, 'oracle_null_max_abs_error': max(null_checks)}


def run(cfg, jobs):
    if jobs == 1:
        return _run(cfg, map)
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context('spawn')) as pool:
        return _run(cfg, pool.map)

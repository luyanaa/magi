"""NL4-0: compare synthetic stochastic closure realizations in observation space."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import os
import platform

import numpy as np
import scipy
from scipy.linalg import block_diag, cho_factor, cho_solve, solve_triangular
from scipy.special import erf

from . import launch_contract as contract
from .nl2_statespace import stationary_mean_cov
from .nl3_row9_synthetic import _gaussian_expected_norm, _kl_per_dim

PROTOCOL = {
    'path': 'results/magi_hg/nl4_0_synthetic_equivalence_v1_protocol.json',
    'sha256': 'b3c03af1ecac06c379959292d4c28a823a085c5fbf4f5d469a6745f89d62864e',
    'commit': 'd4c390fd1c07fe8381ca407db85a2be86bee339a',
}
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
SOURCES = ('tools/p4_a_realization_audit.py',) + tuple(
    'experiments/magi_hg_round/' + name for name in (
        'nl4_0_synthetic_equivalence.py', 'launch_contract.py', 'nl2_statespace.py',
        'nl3_row9_synthetic.py', 'nl2_analysis.py', 'nl3_statespace.py', 'nl1_models.py',
        'nl0_residual_diagnostics.py'))


class AuditFailure(ValueError):
    """A frozen numerical equality or discrimination control did not pass."""


@dataclass(frozen=True)
class _System:
    transition: np.ndarray
    bias: np.ndarray
    loading: np.ndarray
    output: np.ndarray
    direct: np.ndarray
    initial_mean: np.ndarray
    initial_cov: np.ndarray
    stationary: np.ndarray
    core: int


@dataclass(frozen=True)
class _Law:
    mean: np.ndarray
    cov: np.ndarray


@dataclass(frozen=True)
class _Conditional:
    intercept: np.ndarray
    gain: np.ndarray
    cov: np.ndarray


def _system(cfg, case):
    a, b, c, f = (np.asarray(case[k]) for k in ('A', 'B', 'C', 'F'))
    t = np.block([[a, b], [c, f]])
    d = len(a)
    offset = np.asarray(case['bias'])
    h = np.block([[np.eye(d), np.asarray(case['context_from_aux'])],
                  [np.asarray(cfg['probe_from_core']), np.asarray(case['probe_from_aux'])]])
    l = np.column_stack((block_diag(case['core_noise'], case['aux_noise']), np.zeros((len(t), len(h)))))
    direct = np.column_stack((np.zeros((len(h), len(t))), np.diag(case['observation_sd'])))
    for row, col, value in case.get('direct_shared_loadings', ()):
        direct[row, col] += value
    mean, cov = stationary_mean_cov(t, offset, l @ l.T)
    mu = mean + case['initial_mean_shift'] if 'initial_mean_shift' in case else mean
    rank_one = case.get('initial_covariance_rank_one')
    p0 = cov if rank_one is None else cov + np.outer(rank_one, rank_one)
    return _System(t, offset, l, h, direct, mu, p0, cov, d)


def _joint(model, frames):
    # Import only the numerical P4 reference, after the CLI has checked BLAS settings.
    from tools.p4_a_realization_audit import _joint_future_covariance

    mean = np.empty((frames, len(model.output)))
    state = model.initial_mean
    for i in range(frames):
        mean[i] = model.output @ state
        state = model.transition @ state + model.bias
    cov = _joint_future_covariance(model.transition, model.loading, np.eye(model.loading.shape[1]),
                                   model.output, model.direct, model.initial_cov, frames)
    return _Law(mean.ravel(), cov)


def _stationary_lags(model, count):
    from tools.p4_a_realization_audit import _lag_covariances

    return np.asarray(_lag_covariances(model.transition, model.loading, np.eye(model.loading.shape[1]),
                                       model.output, model.direct, model.stationary, count))


def _source(model, frames, stationary=False):
    s, w = model.loading.shape
    initial = np.zeros((s, 1 + s + frames*w))
    initial[:, 0] = model.initial_mean
    initial[:, 1:1+s] = np.linalg.cholesky(model.stationary if stationary else model.initial_cov)
    return initial


def _noise_slice(model, frame):
    s, w = model.loading.shape
    start = 1 + s + frame*w
    return slice(start, start+w)


def _sample(model, state, noises):
    outputs = np.empty((len(noises), len(model.output)))
    for t, w in enumerate(noises):
        outputs[t] = model.output @ state + model.direct @ w
        state = model.transition @ state + model.bias + model.loading @ w
    return outputs.ravel()


def _aux_powers(model, count):
    f = model.transition[model.core:, model.core:]
    powers = [np.eye(len(f))]
    for _ in range(1, count):
        powers.append(powers[-1] @ f)
    return powers


def _kernel(model, count):
    d = model.core
    b, c = model.transition[:d, d:], model.transition[d:, :d]
    return np.asarray([b @ power @ c for power in _aux_powers(model, count)])


def _gle(model, initial, frames):
    """Eliminate r via the affine history sum, not an auxiliary-state recursion."""
    d = model.core
    a, b, c = model.transition[:d, :d], model.transition[:d, d:], model.transition[d:, :d]
    hx, hr = model.output[:, :d], model.output[:, d:]
    x, r0 = initial[:d], initial[d:]
    past_drives = []
    powers = _aux_powers(model, frames)
    out = np.empty((frames, len(model.output), initial.shape[1]))
    for t in range(frames):
        r = powers[t] @ r0
        for k, drive in enumerate(reversed(past_drives)):
            r += powers[k] @ drive
        support = _noise_slice(model, t)
        out[t] = hx @ x + hr @ r
        out[t, :, support] += model.direct
        if t+1 < frames:
            drive = c @ x
            drive[:, 0] += model.bias[d:]
            drive[:, support] += model.loading[d:]
            past_drives.append(drive)
            x = a @ x + b @ r
            x[:, 0] += model.bias[:d]
            x[:, support] += model.loading[:d]
    return out.reshape(frames*len(model.output), -1)


def _core_recurrence(model, initial, frames, arma):
    """Direct AR(2), or autonomous-color ARMA(2,1) with inherited x_0,x_1."""
    d = model.core
    a, b, f = model.transition[:d, :d], model.transition[:d, d:], model.transition[d:, d:]
    if arma:
        bfbi = np.linalg.solve(b.T, (b @ f).T).T
        a1, a2 = a + bfbi, -bfbi @ a
        offset = model.bias[:d] - bfbi @ model.bias[:d] + b @ model.bias[d:]
        ma = b @ model.loading[d:] - bfbi @ model.loading[:d]
    else:
        a1, a2, offset = a, b, model.bias[:d]
    prev, x = initial[d:], initial[:d]
    out = np.empty((frames, len(model.output), initial.shape[1]))
    for t in range(frames):
        support = _noise_slice(model, t)
        out[t] = model.output[:, :d] @ x
        out[t, :, support] += model.direct
        if t+1 < frames:
            if arma and t == 0:
                following = a @ x + b @ prev
                following[:, 0] += model.bias[:d]
            else:
                following = a1 @ x + a2 @ prev
                following[:, 0] += offset
                if arma:
                    following[:, _noise_slice(model, t-1)] += ma
            following[:, support] += model.loading[:d]
            prev, x = x, following
    return out.reshape(frames*len(model.output), -1)


def _similarity(model, j):
    transform = block_diag(np.eye(model.core), j)
    inverse = np.linalg.solve(transform, np.eye(len(transform)))
    return replace(model, transition=transform @ model.transition @ inverse,
                   bias=transform @ model.bias, loading=transform @ model.loading,
                   output=model.output @ inverse, initial_mean=transform @ model.initial_mean,
                   initial_cov=transform @ model.initial_cov @ transform.T,
                   stationary=transform @ model.stationary @ transform.T), transform


def _from_factors(factors):
    innovations = factors[:, 1:]
    return _Law(factors[:, 0], innovations @ innovations.T)


def _indices(frames, width, lo, hi):
    return (np.asarray(frames)[:, None] * width + np.arange(lo, hi)).ravel()


def _condition(law, history, future):
    cross = law.cov[np.ix_(future, history)]
    given = law.cov[np.ix_(history, history)]
    gain = cho_solve(cho_factor(given, lower=True), cross.T).T
    cov = law.cov[np.ix_(future, future)] - gain @ cross.T
    return _Conditional(law.mean[future] - gain @ law.mean[history], gain, 0.5*(cov + cov.T))


def _nll(mean, cov, actual):
    chol = np.linalg.cholesky(cov)
    residual = solve_triangular(chol, actual - mean, lower=True)
    return float(0.5*np.log(2*np.pi) + (np.log(chol.diagonal()).sum() + 0.5*residual @ residual) / len(mean))


def _pairs(frames, width, lags, kind):
    if kind == 'spatial':
        return [(t*width+i, t*width+j) for t in range(frames) for i in range(width) for j in range(i+1, width)]
    return [(t*width+i, (t+k)*width+j) for k in lags for t in range(frames-k)
            for i in range(width) for j in range(width) if (i == j) == (kind == 'within_channel')]


def _variogram_moment(mean, cov, pairs):
    i, j = np.asarray(pairs).T
    mu = mean[i] - mean[j]
    sd = np.sqrt(cov[i, i] + cov[j, j] - 2*cov[i, j])
    z = mu / sd
    return sd*np.sqrt(2/np.pi)*np.exp(-0.5*z*z) + mu*erf(z/np.sqrt(2))


def _check(cfg, label, reference, candidate):
    a, b = np.asarray(reference), np.asarray(candidate)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AuditFailure(f'{label}: incompatible shapes or nonfinite values')
    delta = a - b
    absolute = float(np.abs(delta).max())
    relative = float(np.linalg.norm(delta.ravel()) / max(1.0, np.linalg.norm(a.ravel())))
    if absolute > cfg['absolute_tolerance'] or relative > cfg['scaled_tolerance']:
        raise AuditFailure(f'{label}: max abs={absolute:.4g}, scaled error={relative:.4g}')
    return {'max_abs': absolute, 'scaled_error': relative}


def _check_forecasts(cfg, tag, reference, candidate, sample, width, d):
    records = []
    for origin in cfg['origins']:
        history = _indices(range(origin+1), width, 0, d)
        for h in cfg['horizons']:
            future = _indices(range(origin+1, origin+1+h), width, d, width)
            a, b = (_condition(law, history, future) for law in (reference, candidate))
            ma, mb = (f.intercept + f.gain @ sample[history] for f in (a, b))
            target = sample[future]
            probe_dim = width - d
            pairs = (_pairs(h, probe_dim, cfg['variogram_lags'], 'spatial')
                     + _pairs(h, probe_dim, cfg['variogram_lags'], 'cross_channel'))
            truth = np.abs(target[np.asarray(pairs)[:, 0]] - target[np.asarray(pairs)[:, 1]])
            va, vb = (float(np.square(_variogram_moment(m, f.cov, pairs) - truth).mean())
                      for m, f in ((ma, a), (mb, b)))
            fields = {'conditional_gain': (a.gain, b.gain), 'conditional_intercept': (a.intercept, b.intercept),
                      'conditional_probe_mean': (ma, mb), 'conditional_probe_cov': (a.cov, b.cov),
                      'nll_per_dim_frame': (_nll(ma, a.cov, target), _nll(mb, b.cov, target)), 'variogram': (va, vb)}
            records.append({'origin': origin, 'horizon': h, 'errors': {
                key: _check(cfg, f'{tag}/{origin}/{h}/{key}', x, y) for key, (x, y) in fields.items()}})
    return records


def _comparisons(cfg, tag, model, reference, sample, law, candidate_sample, stationary_lag, reference_lag):
    errors = {'joint_mean': _check(cfg, tag+'/mean', reference.mean, law.mean),
              'joint_cov': _check(cfg, tag+'/cov', reference.cov, law.cov),
              'same_input_path': _check(cfg, tag+'/path', sample, candidate_sample),
              'stationary_lags': _check(cfg, tag+'/lags', reference_lag, stationary_lag)}
    forecasts = _check_forecasts(cfg, tag, reference, law, sample, len(model.output), model.core)
    all_errors = list(errors.values()) + [value for row in forecasts for value in row['errors'].values()]
    return {'errors': errors, 'conditional': forecasts,
            'max_abs': max(e['max_abs'] for e in all_errors),
            'max_scaled': max(e['scaled_error'] for e in all_errors)}


def _factor_lags(factors, width, count):
    return np.stack([factors[k*width:(k+1)*width, 1:] @ factors[:width, 1:].T for k in range(count+1)])


def _cross_control(cfg, model, lags):
    # Move contemporaneously shared innovations to independent channels, without changing Q or R.
    detached = replace(model, loading=np.column_stack((model.loading, np.zeros_like(model.loading))),
                       direct=np.column_stack((np.zeros_like(model.direct), model.direct)))
    alt = _stationary_lags(detached, 1)
    delta = lags[1] - alt[1]
    analytic = model.output @ model.loading @ model.direct.T
    norm = float(np.linalg.norm(delta, 'fro'))
    if norm < cfg['min_controls']['broken_cross_term_frobenius']:
        raise AuditFailure('Cross-term omission control did not change lag one')
    return {'lag_zero': _check(cfg, 'detached/lag0', lags[0], alt[0]),
            'lag_one_term': _check(cfg, 'detached/analytic_Cov', analytic, delta), 'lag_one_change_frobenius': norm}


def _autonomous_control(cfg, model, reference, kernel):
    origin = cfg['origins'][-1]
    width, d = len(model.output), model.core
    future = _indices([origin+1], width, d, width)
    last = _condition(reference, _indices([origin], width, 0, d), future)
    history = _condition(reference, _indices(range(origin+1), width, 0, d), future)
    delta = last.cov - history.cov
    trace = float(np.trace(delta))
    if trace < cfg['min_controls']['autonomous_full_history_trace_gain'] or np.linalg.eigvalsh(delta)[0] < -cfg['absolute_tolerance']:
        raise AuditFailure('Autonomous color history is not predictively informative')
    return {'zero_structural_kernel': _check(cfg, 'autonomous/kernel', np.zeros_like(kernel), kernel),
            'probe_cov_trace_current': float(np.trace(last.cov)), 'probe_cov_trace_history': float(np.trace(history.cov)),
            'full_history_trace_gain': trace}


def _case(cfg, case, index):
    tag = case['id']
    model = _system(cfg, case)
    frames = 1 + max(cfg['origins']) + max(cfg['horizons'])
    initial = _source(model, frames)
    count = cfg['covariance_lags']
    width = len(model.output)
    kernel = _kernel(model, count)
    reference = _joint(model, frames)
    lags = _stationary_lags(model, count)
    rng = np.random.default_rng(np.random.SeedSequence([cfg['base_seed'], index]))
    source = np.concatenate(([1.0], rng.standard_normal(initial.shape[1]-1)))
    initial_state = initial @ source
    noises = source[1+len(model.transition):].reshape(frames, -1)
    sample = _sample(model, initial_state, noises)
    stationary_initial = _source(model, count+1, stationary=True)
    variants = {}

    def add(candidate, factors, stationary):
        variants[candidate] = _comparisons(cfg, tag+'/'+candidate, model, reference, sample,
                                            _from_factors(factors), factors @ source,
                                            _factor_lags(stationary, width, count), lags)

    add('explicit_gle', _gle(model, initial, frames), _gle(model, stationary_initial, count+1))
    controls = {}
    if tag == 'ar2_companion':
        add('direct_ar2', _core_recurrence(model, initial, frames, arma=False),
            _core_recurrence(model, stationary_initial, count+1, arma=False))
    elif tag == 'autonomous_color':
        add('exact_arma21', _core_recurrence(model, initial, frames, arma=True),
            _core_recurrence(model, stationary_initial, count+1, arma=True))
        controls.update(_autonomous_control(cfg, model, reference, kernel))
    else:
        alt, transform = _similarity(model, case['aux_similarity'])
        alt_sample = _sample(alt, transform @ initial_state, noises)
        variants['similar_augmented'] = _comparisons(cfg, tag+'/similar_augmented', model, reference, sample,
                                                       _joint(alt, frames), alt_sample,
                                                       _stationary_lags(alt, count), lags)
        add('similar_explicit_gle', _gle(alt, transform @ initial, frames),
            _gle(alt, transform @ stationary_initial, count+1))
        controls['similar_kernel'] = _check(cfg, 'similar/kernel', kernel, _kernel(alt, count))
        controls['omitted_cross_term'] = _cross_control(cfg, model, lags)
    return {'id': tag, 'transition_radius': float(np.abs(np.linalg.eigvals(model.transition)).max()),
            'transition_operator_norm': float(np.linalg.norm(model.transition, 2)),
            'kernel_norms': [float(np.linalg.norm(k, 'fro')) for k in kernel],
            'representations': variants, 'controls': controls}


def _positive_control(cfg):
    spec = cfg['positive_control']
    rho, theta, variance = spec['radius'], spec['rotation_radians'], spec['measurement_variance']
    width = 2
    horizon = max(cfg['horizons'])
    eye, zero = np.eye(width), np.zeros((width, width))
    l = np.column_stack((np.sqrt(1-rho*rho)*eye, zero))
    direct = np.column_stack((zero, np.sqrt(variance)*eye))
    p, q = (_System(rho*np.array([[np.cos(theta), -sign*np.sin(theta)], [sign*np.sin(theta), np.cos(theta)]]),
                    np.zeros(width), l, eye, direct, np.zeros(width), eye, eye, width)
            for sign in (1, -1))
    lags_p, lags_q = (_stationary_lags(model, cfg['covariance_lags']) for model in (p, q))
    geometry = {'lag_zero': _check(cfg, 'positive/lag0', lags_p[0], lags_q[0]),
                'individual_acov': _check(cfg, 'positive/channel_acov', lags_p.diagonal(axis1=1, axis2=2),
                                         lags_q.diagonal(axis1=1, axis2=2)),
                'lag1_change_frobenius': float(np.linalg.norm(lags_p[1]-lags_q[1], 'fro'))}
    gp, gq = (_joint(model, horizon) for model in (p, q))
    cp, cq = (np.linalg.cholesky(g.cov) for g in (gp, gq))
    one = _kl_per_dim(gp.mean[:width], cp[:width, :width], gq.mean[:width], cq[:width, :width])
    joint = _kl_per_dim(gp.mean, cp, gq.mean, cq)
    vario = {}
    for kind in ('spatial', 'within_channel', 'cross_channel'):
        pairs = _pairs(horizon, width, cfg['variogram_lags'], kind)
        mp, mq = (_variogram_moment(g.mean, g.cov, pairs) for g in (gp, gq))
        vario[kind] = float(np.square(mp-mq).mean())
        if kind != 'cross_channel':
            _check(cfg, 'positive/variogram/'+kind, mp, mq)
    _check(cfg, 'positive/one_step_kl', 0.0, one)
    es = (_gaussian_expected_norm(gp.cov + gq.cov) - 0.5 *
          (_gaussian_expected_norm(2*gp.cov) + _gaussian_expected_norm(2*gq.cov))) / np.sqrt(horizon*width)
    gate = spec['gate']
    if (joint < gate['min_expected_joint_nll_gain_per_dim_frame']
            or vario['cross_channel'] < gate['min_expected_cross_lag_variogram_gain']
            or geometry['lag1_change_frobenius'] < gate['min_lag1_frobenius']):
        raise AuditFailure('Cross-lag positive control fell below its frozen separation minima')
    return {'id': spec['id'], 'path_frames': horizon, 'geometry': geometry,
            'expected_one_frame_nll_gain_per_dim': one, 'expected_joint_nll_gain_per_dim_frame': joint,
            'expected_variogram_advantage': vario, 'expected_path_es_advantage': float(es)}


def run(cfg):
    return {'cases': [_case(cfg, case, i) for i, case in enumerate(cfg['cases'])],
            'positive_control': _positive_control(cfg)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    threads = {key: os.environ.get(key) for key in THREADS}
    if any(v != '1' for v in threads.values()):
        parser.error('set all three BLAS/OMP thread variables to 1 before launching')
    cfg = contract.pinned_json(PROTOCOL)
    dest = contract.ROOT / cfg['artifact']
    if dest.exists():
        raise FileExistsError(dest.name)
    hashes = {path: sha256((contract.ROOT / path).read_bytes()).hexdigest() for path in SOURCES}
    artifact = {'schema': 'magi_hg.nl4_0.synthetic_equivalence.result.v1', 'protocol': PROTOCOL,
                'scope': cfg['scope'], 'code_sha256': hashes,
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                            'threads': threads}}
    try:
        artifact.update(run(cfg), status='complete')
    except AuditFailure as exc:
        artifact.update(status='failed_closed', failure=str(exc))
    encoded = json.dumps(artifact, indent=2, allow_nan=False) + '\n'
    with dest.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'[NL4-0] {artifact["status"]}: {dest.name}', flush=True)
    if artifact['status'] != 'complete':
        raise SystemExit(artifact['failure'])


if __name__ == '__main__':
    main()

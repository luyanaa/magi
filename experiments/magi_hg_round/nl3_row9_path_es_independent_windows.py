"""Synthetic path_es calibration with one independent trajectory per truth window."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
from multiprocessing import get_context
import os
import platform

import numpy as np
from numpy.polynomial.legendre import leggauss
import scipy
from scipy.stats import binomtest

from . import launch_contract as contract
from .nl2_statespace import augmented_system, build_m1, kalman_filter
from .nl3_row9_path_es_calibration import _Norm, _gain, _mean_paths, _project_covariance, _readout
from .nl3_row9_synthetic import _es, _parameters, _path_law

PROTOCOL = {
    'path': 'results/magi_hg/nl3_row9_path_es_independent_windows_v1_protocol.json',
    'sha256': 'bed43fcf3b4d876e969a4821fc20f51dc1cb95af9c34b629a9be78a620468e11',
    'commit': '1e77217087ee50ef6e03c2db7e111779da6c7fac',
}
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
SOURCES = ('nl3_row9_path_es_independent_windows.py', 'nl3_row9_path_es_calibration.py',
           'nl3_row9_synthetic.py', 'nl3_statespace.py', 'nl2_analysis.py', 'nl2_statespace.py',
           'nl1_models.py', 'nl0_residual_diagnostics.py', 'launch_contract.py')


class _GaussianNorm:
    """Vectorized quadrature for a fixed covariance and many conditional means."""

    def __init__(self, covariance, nodes):
        self.adaptive = _Norm(covariance)
        trace = self.adaptive.trace
        x, weight = leggauss(nodes)
        z = (x + 1) / 2
        t = (z / (1 - z))**2 / trace
        scaled = 2*t[:, None]*self.adaptive.eigenvalues
        self.log_base = -0.5 * np.log1p(scaled).sum(axis=1)
        self.rate = (t[:, None] / (1 + scaled)).T
        self.weight = np.sqrt(trace / np.pi) * (0.5 * weight / z**2)

    def at(self, difference=None):
        log_laplace = self.log_base
        if difference is not None:
            log_laplace = log_laplace - np.square(difference @ self.adaptive.basis) @ self.rate
        return -np.expm1(log_laplace) @ self.weight

    def check(self, difference, normalization):
        # Check the centered case and the first and largest noncentral witness.
        ids = [0, int(np.argmax(np.einsum('ij,ij->i', difference, difference)))]
        sample = difference[ids]
        delta = self.at(sample) - np.array([self.adaptive.at(v) for v in sample])
        return max(abs(self.at() - self.adaptive.at()), float(np.abs(delta).max())) / normalization


def _filter_schedule(model, history, dim):
    witness = kalman_filter(np.zeros((history, dim)), model)
    cross = witness.pred_cov @ model.H.T
    innov = model.H @ cross + model.RR
    return np.linalg.solve(innov, cross.transpose(0, 2, 1)).transpose(0, 2, 1), witness


def _condition(model, gains, histories):
    predicted = model.mean0
    for x, k in zip(histories, gains, strict=True):
        filtered = predicted + (x - predicted @ model.H.T) @ k.T
        predicted = filtered @ model.F.T + model.c
    return filtered


def _rng(seed, purpose):
    return np.random.default_rng(np.random.SeedSequence([*seed, purpose]))


def _truth_windows(model, roots, readout, sd, count, history, frames, seed):
    """Independent rows, with independent generators for context and true future."""
    ctx, future = _rng(seed, 0), _rng(seed, 1)
    l0, lq, lr = roots
    d, m = model.H.shape
    u = model.mean0 + ctx.standard_normal((count, m)) @ l0.T
    x = np.empty((history, count, d))
    for t in range(history):
        if t:
            u = u @ model.F.T + model.c + ctx.standard_normal(u.shape) @ lq.T
        x[t] = u @ model.H.T + ctx.standard_normal((count, d)) @ lr.T
    y = np.empty((count, frames, len(sd)))
    for t in range(frames):
        u = u @ model.F.T + model.c + future.standard_normal(u.shape) @ lq.T
        chart = u @ model.H.T + future.standard_normal((count, d)) @ lr.T
        y[:, t] = chart @ readout.T + future.standard_normal((count, len(sd))) * sd
    return x, y.reshape(count, -1)


def _forecast_draws(z, noise, chol, path_mean, readout):
    count, frames, channels = path_mean.shape
    draws = noise.shape[1]
    paths = (z @ chol.T).reshape(count, draws, frames, readout.shape[1]) @ readout.T
    paths += path_mean[:, None]
    paths += noise
    return paths.reshape(count, draws, frames*channels)


def _world(task):
    cfg, parent, world, world_index, readout, variance = task
    d = parent['generator']['dimension']
    reps, rho = world['replicates'], world['rho']
    history, frames = cfg['history_frames'], cfg['path_frames']
    total = cfg['truth_windows_per_trial'][-1]
    batch, draws, tol = cfg['batch_windows'], cfg['shared_draws_per_window'], cfg['numerical_tolerance']
    ref, true = _parameters(parent, rho)
    p, q = augmented_system(true, tol), build_m1(ref, tol)
    pk, pf = _filter_schedule(p, history, d)
    qk, qf = _filter_schedule(q, history, d)
    pp, qp = _path_law(p, pf, history-1, frames), _path_law(q, qf, history-1, frames)
    pc = _project_covariance(pp.cov, readout, variance)
    qc = _project_covariance(qp.cov, readout, variance)
    pn, qn, pq = (_GaussianNorm(cov, cfg['quadrature_nodes']) for cov in (pc, qc, pc + qc))
    within_p, within_q = pn.at() / np.sqrt(2), qn.at() / np.sqrt(2)
    sd = np.sqrt(variance)
    m = np.sqrt(frames * len(sd))
    roots = tuple(np.linalg.cholesky(a) for a in (p.cov0, p.QQ, p.RR))
    components = {label: np.empty((reps, total, 2)) for label in ('oracle', 'infinite_draw', 'shared')}
    quadrature_error = None
    for rep in range(reps):
        for start in range(0, total, batch):
            stop = min(start + batch, total)
            count = stop - start
            seed = [cfg['base_seed'], world_index, rep, start // batch]
            hist, y = _truth_windows(p, roots, readout, sd, count, history, frames, seed)
            pm = _mean_paths(p, _condition(p, pk, hist), readout, frames)
            qm = _mean_paths(q, _condition(q, qk, hist), readout, frames)
            pflat, qflat = pm.reshape(count, -1), qm.reshape(count, -1)
            if quadrature_error is None:
                quadrature_error = max(pn.check(pflat-y, m), qn.check(qflat-y, m), pq.check(qflat-pflat, m))
                if quadrature_error > tol:
                    raise ValueError(f'Quadrature mismatch against adaptive integral: {world["id"]} {quadrature_error:.4g}')
            expected_q = pq.at(qflat-pflat) - within_q
            if (expected_q.min() - within_p) / m < -tol:
                raise ValueError(f'Negative expected oracle energy regret in {world["id"]}/{rep}/{start}')
            components['oracle'][rep, start:stop, 0] = within_p / m
            components['oracle'][rep, start:stop, 1] = expected_q / m
            components['infinite_draw'][rep, start:stop, 0] = (pn.at(pflat-y) - within_p) / m
            components['infinite_draw'][rep, start:stop, 1] = (qn.at(qflat-y) - within_q) / m
            rng = _rng(seed, 2)
            z = rng.standard_normal((count*draws, frames*d))
            noise = rng.standard_normal((count, draws, frames, len(sd))) * sd
            pd = _forecast_draws(z, noise, pp.chol, pm, readout)
            qd = _forecast_draws(z, noise, qp.chol, qm, readout)
            components['shared'][rep, start:stop] = [(_es(pdraw, actual), _es(qdraw, actual))
                                                     for pdraw, qdraw, actual in zip(pd, qd, y, strict=True)]
    null_error = None
    if rho == 0.0:
        null_error = max(float(np.abs(a[..., 0]-a[..., 1]).max()) for a in components.values())
        if null_error > tol:
            raise ValueError(f'Observationally equivalent scores disagree: {null_error:.4g}')
    result = _summarize(cfg, world, components)
    print(f'[independent windows] {world["id"]}: {reps} × {total} truth windows', flush=True)
    return {**result, 'quadrature_check_max_error': quadrature_error, 'null_control_max_error': null_error}


def _rmse(delta):
    return float(np.sqrt(np.mean(delta**2)))


def _rate(flags):
    k, n = int(np.count_nonzero(flags)), len(flags)
    ci = binomtest(k, n).proportion_ci(0.95, method='exact')
    return {'passes': k, 'n': n, 'rate': k / n, 'exact95': [ci.low, ci.high]}


def _summarize(cfg, world, components):
    budgets = cfg['truth_windows_per_trial']
    gate = cfg['min_relative_gain']
    oracle_full = _gain(components['oracle'])
    positives = oracle_full >= gate
    at_first = _gain(components['shared'][:, :budgets[0]]) >= gate
    budget_summary = {}
    trials = [{'trial': i, 'gains': {}} for i in range(len(positives))]
    for windows in budgets:
        g = {name: _gain(values[:, :windows]) for name, values in components.items()}
        shared = g['shared'] >= gate
        budget_summary[str(windows)] = {
            'mean_gain': {key: float(v.mean()) for key, v in g.items()},
            'rates': {key: _rate(v >= gate) for key, v in g.items()},
            'shared_false_passes_vs_max_oracle': int(np.count_nonzero(shared & ~positives)),
            'shared_misses_vs_max_oracle': int(np.count_nonzero(~shared & positives)),
            'shared_pass_added_vs_first_budget': int(np.count_nonzero(shared & ~at_first)),
            'shared_pass_lost_vs_first_budget': int(np.count_nonzero(~shared & at_first)),
            'draw_rmse': _rmse(g['shared'] - g['infinite_draw']),
            'truth_rmse': _rmse(g['infinite_draw'] - g['oracle']),
            'history_subset_rmse': _rmse(g['oracle'] - oracle_full),
            'total_rmse': _rmse(g['shared'] - oracle_full),
        }
        for i, row in enumerate(trials):
            row['gains'][str(windows)] = {key: float(v[i]) for key, v in g.items()}
    aggregate = components['oracle'].mean(axis=(0, 1))
    return {**world, 'budgets': budget_summary, 'trials': trials,
            'pooled_expected_gain': float((aggregate[1]-aggregate[0]) / aggregate[1])}


def run(cfg, parent, jobs):
    readout, variance = _readout(parent)
    tasks = [(cfg, parent, world, i, readout, variance) for i, world in enumerate(cfg['worlds'])]
    if jobs == 1:
        worlds = list(map(_world, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=get_context('spawn')) as pool:
            worlds = list(pool.map(_world, tasks))
    return {'readout': {'matrix': readout.tolist(), 'noise_variance': variance.tolist()}, 'worlds': worlds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=1, help='single-threaded world workers')
    args = parser.parse_args()
    threads = {k: os.environ.get(k) for k in THREADS}
    if args.jobs < 1 or any(v != '1' for v in threads.values()):
        parser.error('require positive --jobs and all three BLAS/OMP thread variables set to 1')
    cfg = contract.pinned_json(PROTOCOL)
    parent = contract.pinned_json(cfg['parent_synthetic_protocol'])
    dest = contract.ROOT / cfg['artifact']
    if dest.exists():
        raise FileExistsError(dest.name)
    root = contract.ROOT / 'experiments/magi_hg_round'
    hashes = {path: sha256((root / path).read_bytes()).hexdigest() for path in SOURCES}
    result = run(cfg, parent, args.jobs)
    artifact = {'schema': 'magi_hg.nl3.row9_path_es_independent_windows.result.v1', 'status': 'complete',
                'protocol': PROTOCOL, 'parent_synthetic_protocol': cfg['parent_synthetic_protocol'],
                'scope': cfg['scope'], 'code_sha256': hashes,
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                            'scipy': scipy.__version__, 'threads': threads,
                            'jobs': min(args.jobs, len(cfg['worlds']))}, **result}
    encoded = json.dumps(artifact, indent=2, allow_nan=False) + '\n'
    with dest.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'[independent windows] complete: {dest.name}', flush=True)


if __name__ == '__main__':
    main()

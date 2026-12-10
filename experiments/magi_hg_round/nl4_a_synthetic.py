"""NL4-A synthetic fit/score acceptance. No trace, panel or animal I/O."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
import platform

import numpy as np
import scipy

from . import launch_contract as contract
from .nl4_a_models import ARMS, fit_arms, simulate, synthetic_law
from .nl4_a_scoring import (ProbeMap, SharedEnergy, chart_path, cross_variogram, freeze_arms, projected_nll)

PROTOCOL = {
    'path': 'results/magi_hg/nl4_a_synthetic_comparison_v1_protocol.json',
    'sha256': '7df8d86cf073c967be3ca8f585f84da9c0cc2f6e7545e2b5e181a3b58480b598',
    'commit': 'bef66a726d6f1fa284e926ee58d3c1893c4e87dc',
}
SOURCES = ('tools/p4_a_realization_audit.py',) + tuple('experiments/magi_hg_round/' + path for path in (
    'nl4_a_synthetic.py', 'nl4_a_models.py', 'nl4_a_scoring.py', 'launch_contract.py', 'nl2_analysis.py',
    'nl2_statespace.py', 'nl3_statespace.py', 'nl1_models.py', 'nl0_residual_diagnostics.py'))
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
ANCHORS = ('ar2', 'sp')


def _rng(cfg, purpose, world, rep, *tags):
    return np.random.default_rng(np.random.SeedSequence([cfg['seed'], purpose, world, rep, *tags]))


def _probe_truth(x, slope, sd, rng):
    noise = rng.standard_normal((len(x), len(sd)))
    noise *= sd
    return x @ slope + noise


def _origins(cfg):
    h, n = cfg['evaluation']['horizon'], cfg['evaluation']['windows']
    grid = np.arange(cfg['warmup_frames']-1, cfg['score_frames']-h, h)
    if len(grid) < n:
        raise ValueError('Insufficient nonoverlapping future probe windows')
    return grid[np.linspace(0, len(grid)-1, n, dtype=int)]


def _means(scored, prefixes):
    return {'joint_nll_per_probe_frame': {str(h): float(np.mean([r['nll'][str(h)] for r in scored])) for h in prefixes},
            'joint_nll_per_projection_dim_frame': {str(h): float(np.mean([r['projected_nll'][str(h)] for r in scored]))
                                                 for h in prefixes},
            'path_es': float(np.mean([r['path_es'] for r in scored])),
            'cross_lag_variogram': float(np.mean([r['cross_lag_variogram'] for r in scored]))}


def _margins(base, candidate):
    es0 = base['path_es']
    if es0 <= 0.0:
        raise ValueError('Relative path_es requires a positive anchor score')
    key = 'joint_nll_per_projection_dim_frame'
    return {'joint_nll_gain_per_projection_dim_frame': {h: base[key][h] - v for h, v in candidate[key].items()},
            'path_es_relative_gain': (es0-candidate['path_es']) / es0,
            'cross_lag_variogram_gain': base['cross_lag_variogram'] - candidate['cross_lag_variogram']}


def _trial(task):
    cfg, world, index, replicate, slope, sd = task
    evaluation = cfg['evaluation']
    law = synthetic_law(cfg, world)
    raw_fit = simulate(law, cfg['fit_frames'], _rng(cfg, 1, index, replicate))
    fit_probes = _probe_truth(raw_fit, slope, sd, _rng(cfg, 2, index, replicate))
    center, scale = raw_fit.mean(axis=0), np.maximum(raw_fit.std(axis=0), 1e-6)
    x_fit = (raw_fit - center) / scale
    probes = ProbeMap.fit(x_fit, fit_probes, cfg['training']['ridge_relative'])
    arms = fit_arms(x_fit, cfg)
    raw_score = simulate(law, cfg['score_frames'], _rng(cfg, 3, index, replicate))
    x_score = (raw_score - center) / scale
    origins = _origins(cfg)
    horizon = evaluation['horizon']
    frozen = freeze_arms(arms, x_score, origins, horizon, evaluation['causality_tolerance'])
    # Conditioned state laws and deterministic ensemble keys are fixed from here on.
    y_score = probes.center_targets(_probe_truth(raw_score, slope, sd, _rng(cfg, 4, index, replicate)))
    scored = {key: [] for key in ARMS}
    for k, origin in enumerate(origins.tolist()):
        target = y_score[origin+1:origin+1+horizon]
        shared = SharedEnergy.prepare(target, probes, evaluation['paired_draws'], _rng(cfg, 5, index, replicate, origin))
        for key, arm in arms.items():
            state = frozen[key]
            path = chart_path(arm.model, state.means[k], state.covs[k], horizon)
            nll, proj = projected_nll(path, probes, target, evaluation['nll_prefixes'])
            scored[key].append({'origin': origin, 'nll': nll, 'projected_nll': proj,
                                'path_es': shared.score(path, probes),
                                'cross_lag_variogram': cross_variogram(path, probes, target,
                                                                      evaluation['variogram_lags'])})
    means = {key: _means(scores, evaluation['nll_prefixes']) for key, scores in scored.items()}
    margins = {anchor: {key: _margins(means[anchor], values) for key, values in means.items()}
               for anchor in ANCHORS}
    print(f'[NL4-A synthetic] {world}/{replicate}: {len(scored)} arms × {len(origins)} windows', flush=True)
    return {'world': world, 'replicate': replicate, 'origins': origins.tolist(),
            'fit': {key: f.detail for key, f in arms.items()},
            'prefix_max_error': {key: val.prefix_max_error for key, val in frozen.items()},
            'per_window': scored, 'mean_scores': means, 'anchor_margins': margins}


def run(cfg, jobs=1):
    d, p = cfg['dimension'], cfg['probes']
    slope = _rng(cfg, 0, 0, 0).standard_normal((d, p))
    slope /= np.linalg.norm(slope, axis=0)
    sd = np.linspace(0.25, 0.45, p)
    tasks = [(cfg, world, i, r, slope, sd) for i, world in enumerate(cfg['worlds'])
             for r in range(cfg['replicates_per_world'])]
    if jobs == 1:
        trials = list(map(_trial, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=get_context('spawn')) as pool:
            trials = list(pool.map(_trial, tasks))
    h = str(cfg['evaluation']['horizon'])
    means = {}
    for world in cfg['worlds']:
        rows = [r for r in trials if r['world'] == world]
        means[world] = {arm: {
            'joint_nll_per_probe_frame': float(np.mean([r['mean_scores'][arm]['joint_nll_per_probe_frame'][h] for r in rows])),
            'path_es': float(np.mean([r['mean_scores'][arm]['path_es'] for r in rows])),
            'cross_lag_variogram': float(np.mean([r['mean_scores'][arm]['cross_lag_variogram'] for r in rows]))}
            for arm in ARMS}
    return {'trials': trials, 'world_means_at_full_horizon': means}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    threads = {v: os.environ.get(v) for v in THREADS}
    if args.jobs < 1 or any(v != '1' for v in threads.values()):
        parser.error('require positive --jobs and all three BLAS/OMP thread variables set to 1')
    cfg = contract.pinned_json(PROTOCOL)
    parent = contract.pinned_json(cfg['parent'])
    if parent['status'] != 'complete':
        raise ValueError('NL4-0 acceptance absent')
    dest = contract.ROOT / cfg['artifact']
    if dest.exists():
        raise FileExistsError(dest.name)
    artifact = {'schema': 'magi_hg.nl4_a.synthetic_comparison.result.v1', 'protocol': PROTOCOL,
                'parent': cfg['parent'], 'scope': cfg['scope'],
                'code_sha256': {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in SOURCES},
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                            'threads': threads, 'jobs': args.jobs}}
    try:
        artifact.update(run(cfg, args.jobs), status='synthetic_accepted')
    except (ValueError, np.linalg.LinAlgError) as exc:
        artifact.update(status='failed_closed', failure=str(exc))
    encoded = json.dumps(artifact, indent=2, allow_nan=False) + '\n'
    with dest.open('x', encoding='utf-8') as out:
        out.write(encoded)
    print(f'[NL4-A synthetic] {artifact["status"]}: {dest.name}', flush=True)
    if artifact['status'] != 'synthetic_accepted':
        raise SystemExit(artifact['failure'])


if __name__ == '__main__':
    main()

"""Sealed development-only dynamical-capacity scaling replay at fixed chart and emission."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import nl4_a_zebrafish_dev as nl4a
from . import nl4_b_zebrafish_dev as nl4b
from . import nl4_obs_zebrafish_dev as obs
from .nl0_residual_diagnostics import DiagnosticError
from .nl0_zebrafish_diagnostics import _rows
from .nl1_chart import fit_chart
from .nl2_analysis import circular_block_indices
from .nl4_a_zebrafish_dev import _column_order, _digest, _origins, _power_norm, _probe_map
from .nl4_cap_models import ARMS, fit_capacity

PROTOCOL = {
    'path': 'results/magi_hg/nl4_cap_zebrafish_dev_v1_protocol.json',
    'sha256': 'f47dc68a860f8e6ee103a5c9cd70f1d14f8ed3871b6cb634c2608d4d199e2ae6',
    'commit': '9a2261b1351c90783f5ab857303482ba7da4d747',
}
LOCK_SCHEMA = 'magi_hg.nl4_cap.zebrafish_dev.execution_lock.v1'
RESULT_SCHEMA = 'magi_hg.nl4_cap.zebrafish_dev.result.v1'
SOURCES = (*obs.SOURCES, obs.parent.LOCAL + 'nl4_cap_models.py', obs.parent.LOCAL + 'nl4_cap_zebrafish_dev.py')
TESTS = (*obs.TESTS, 'tests/test_magi_hg_nl4_cap_zebrafish_dev.py')
REPLAY_B = ('free12', 'ar4', 'sp')
REPLAY_OBS = ('mem8x4_corrected',)
NL4B_ANCHORS = ('core8', 'mem8x4')
NL4A_ANCHORS = ('ar1', 'ar2', 'm1', 'm3')
PAIRS = (('free12', 'free16'), ('free12', 'free24'), ('free16', 'free24'),
         ('ar4', 'ar8'), ('ar8', 'ar16'), ('ar4', 'ar16'),
         ('mem8x4_corrected', 'mem8x8'), ('mem8x4_corrected', 'mem8x16'), ('mem8x8', 'mem8x16'),
         ('mem8x8', 'free16'), ('mem8x16', 'free24'), ('mem8x4_corrected', 'free12'),
         ('core8', 'mem8x4_corrected'), ('core8', 'free12'), ('sp', 'free24'), ('sp', 'ar8'))
LADDERS = {'lag': ('ar1', 'ar2', 'ar4', 'ar8', 'ar16'),
           'free': ('free12', 'free16', 'free24'),
           'memory': ('mem8x4_corrected', 'mem8x8', 'mem8x16')}


def code_digests():
    return {path: sha256((contract.ROOT / path).read_bytes()).hexdigest() for path in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    receipt = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL
            or lock['fish'] != list(nl4b.FISH) or lock['blind_6'] is not False
            or lock['result_path'] != cfg['artifacts']['result'] or lock['code_sha256'] != digests
            or lock['runtime'] != runtime or any(runtime['threads'][key] != '1' for key in nl4b.THREADS)
            or runtime['hdf5_plugin_path'] != '' or 'openblas' not in runtime['blas']['name']
            or receipt['files'] != list(TESTS) or receipt['exit_code'] != 0 or receipt['passed'] < 1
            or receipt['real_signal_access'] is not False):
        raise DiagnosticError('NL4 capacity execution lock or synthetic receipt mismatch')


def input_contract(cfg, digests):
    pins = cfg['parents']
    obs_protocol, obs_lock, obs_result = (contract.pinned_json(pins[key])
                                          for key in ('protocol', 'execution_lock', 'result'))
    b_pin = {key: obs_protocol['parents'][key] for key in ('protocol', 'execution_lock', 'result')}
    b_protocol, b_lock, b_result = (contract.pinned_json(b_pin[key])
                                    for key in ('protocol', 'execution_lock', 'result'))
    a_result = contract.pinned_json(pins['nl4_a_result'])
    if (cfg['fish'] != list(nl4b.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or pins['nl4_b_result'] != b_pin['result']
            or obs_lock['protocol'] != obs.PROTOCOL or obs_result['protocol'] != obs.PROTOCOL
            or obs_result['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or obs_result['status'] != 'complete' or obs_result['blind_6'] is not False
            or obs_result['nl3_executed'] is not False
            or any(digests.get(path) != digest for path, digest in obs_lock['code_sha256'].items())):
        raise DiagnosticError('NL4 capacity scope or audited NL4-observation chain changed')
    if (b_result['status'] != 'complete' or b_result['blind_6'] is not False
            or b_result['nl3_executed'] is not False or b_result['protocol'] != nl4b.PROTOCOL
            or a_result['status'] != 'complete' or a_result['blind_6'] is not False
            or a_result['nl3_executed'] is not False
            or a_result['protocol']['sha256'] != b_protocol['parents']['nl4a_protocol']['sha256']):
        raise DiagnosticError('NL4 capacity archive chain mismatch')
    if a_result['score_columns'] != list(_column_order(b_protocol['evaluation']['nll_prefixes'])):
        raise DiagnosticError('NL4-A archive score columns changed')
    origins = _origins(b_protocol)
    if (obs_result['origins'] != origins.tolist() or b_result['origins'] != origins.tolist()
            or a_result['origins'] != origins.tolist()):
        raise DiagnosticError('Archive window geometry changed')
    references = []
    old_cols = _column_order(b_protocol['evaluation']['nll_prefixes'])
    for ob_row, b_row, a_row in zip(obs_result['fish'], b_result['fish'], a_result['fish'], strict=True):
        if not (ob_row['fish'] == b_row['fish'] == a_row['fish']):
            raise DiagnosticError('Archive fish ordering changed')
        for arm in REPLAY_B + NL4B_ANCHORS:
            if np.asarray(b_row['per_origin'][arm]).shape != (len(origins), len(old_cols)):
                raise DiagnosticError(f'{b_row["fish"]}.{arm}: NL4-B archive layout changed')
        for arm in REPLAY_OBS:
            if np.asarray(ob_row['per_origin'][arm]).shape != (len(origins), len(ob_row['score_columns'])):
                raise DiagnosticError(f'{ob_row["fish"]}.{arm}: NL4-observation archive layout changed')
        for arm in NL4A_ANCHORS:
            if arm not in a_row['per_origin'] or np.asarray(a_row['per_origin'][arm]).shape[0] != len(origins):
                raise DiagnosticError(f'{a_row["fish"]}.{arm}: NL4-A archive layout changed')
        references.append({'fish': ob_row['fish'], 'obs': ob_row, 'nl4b': b_row, 'nl4a': a_row})
    data, panels, fit_cfg, _ = nl4b._input_contract(b_protocol, digests)
    return b_protocol, data, panels, fit_cfg, references


@dataclass(frozen=True)
class _Prepared:
    fits: dict
    laws: dict
    probes: object
    seed_keys: tuple
    bootstrap: np.ndarray
    receipt: dict


def _prepare(trace, fish_index, cfg, previous, fit_cfg, origins):
    ev = previous['evaluation']
    context, probes = trace.read_fit()
    core = fit_chart(context, probes, previous)
    z = core.scaler(context)
    x_train = _rows(z, core.basis) / core.latent_sd
    fits = fit_capacity(x_train.copy(order='C'), fit_cfg)
    print(f'[NL4 capacity] {trace.fish}: fitted {len(fits)} arms', flush=True)
    z = core.scaler(trace.read_context('score'))
    x = _rows(z, core.basis) / core.latent_sd
    lo = previous['information']['score_frames'][0]
    laws = {name: obs._freeze(fit.model, x, origins - lo, ev['causality_tolerance'])
            for name, fit in fits.items()}
    seed_keys = tuple((previous['seed'], fish_index, 5, t) for t in origins.tolist())
    rng = np.random.default_rng(np.random.SeedSequence([previous['seed'], fish_index, 100]))
    bootstrap = np.array([circular_block_indices(len(origins), ev['bootstrap_block_windows'], rng)
                          for _ in range(ev['bootstrap_resamples'])])
    probe_map = _probe_map(core)
    parts = [core.scaler.center, core.scaler.sd, core.basis, core.latent_sd, np.asarray(seed_keys), bootstrap,
             probe_map.center, probe_map.scale, probe_map.slope, probe_map.intercept, probe_map.sd]
    for name, fit in fits.items():
        law = laws[name]
        m = fit.model
        parts.extend((m.F, m.c, m.H, m.L, m.D, law.means, law.covs))
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'origins': origins.tolist(),
               'sha256': _digest(parts), 'seed_keys': seed_keys,
               'bootstrap_index_sha256': _digest((bootstrap,)),
               'prefix_max_error': {key: law.prefix_max_error for key, law in laws.items()}}
    fit_detail = {name: {**fit.detail, 'max_transition_power_norm': _power_norm(fit.model.F, ev['horizon'])}
                  for name, fit in fits.items()}
    return _Prepared(fits, laws, probe_map, seed_keys, bootstrap, receipt), fit_detail


def _score(trace, pre, fit_detail, cfg, previous, origins, reference):
    ev = previous['evaluation']
    h, prefixes = ev['horizon'], ev['nll_prefixes']
    labels = list(map(str, prefixes))
    width = cfg['model']['observation_dimension']
    pm = pre.probes
    lo = previous['information']['score_frames'][0]
    standardized = (trace.read_targets('score') - pm.center) / pm.scale
    columns = tuple(f'joint_nll_per_probe_frame_h{p}' for p in prefixes) + ('path_es', 'cross_lag_variogram', 'probe_mse')
    values = {arm: np.empty((len(origins), len(columns))) for arm in pre.fits}
    old_cols = _column_order(prefixes)
    replay_b = dict.fromkeys(REPLAY_B, 0.0)
    replay_obs = dict.fromkeys(REPLAY_OBS, 0.0)
    archived_b = reference['nl4b']['per_origin']
    archived_obs = reference['obs']['per_origin']
    for i, t in enumerate(origins - lo):
        at = slice(t + 1, t + 1 + h)
        truth = standardized[at]
        rng = np.random.default_rng(np.random.SeedSequence(pre.seed_keys[i]))
        normals, noise = obs._draws(rng, ev['draws'], h, width, width, truth.shape[1])
        targets = truth - pm.intercept
        energy = obs._energy(targets, pm, normals[width], noise)
        for name, fit in pre.fits.items():
            law = pre.laws[name]
            fc = obs.chart_path(fit.model, law.means[i], law.covs[i], h)
            full, projected = obs.projected_nll(fc, pm, targets, prefixes)
            full_scores = [full[k] for k in labels]
            path_es = energy.score(fc, pm)
            variogram = obs.cross_variogram(fc, pm, targets, ev['variogram_lags'])
            error = targets - fc.mean @ pm.slope
            mse = float(np.square(error).mean())
            values[name][i] = [*full_scores, path_es, variogram, mse]
            if name in replay_b:
                same = np.asarray([*full_scores, *(projected[k] for k in labels), path_es, variogram])
                replay_b[name] = max(replay_b[name], float(np.max(np.abs(same - np.asarray(archived_b[name][i])))))
            if name in replay_obs:
                same = np.asarray([*full_scores, path_es, variogram, mse])
                replay_obs[name] = max(replay_obs[name],
                                       float(np.max(np.abs(same - np.asarray(archived_obs[name][i])))))
    if not all(np.isfinite(v).all() for v in values.values()):
        raise DiagnosticError(f'{trace.fish}: nonfinite score')
    if max(replay_b.values()) > 1e-9:
        raise DiagnosticError(f'{trace.fish}: NL4-B reference replay changed: {replay_b}')
    if max(replay_obs.values()) > 1e-9:
        raise DiagnosticError(f'{trace.fish}: NL4-observation reference replay changed: {replay_obs}')
    effects = _comparisons(values, pre.bootstrap, archived_b, reference['nl4a']['per_origin'],
                           columns, previous)
    joint = columns.index(f'joint_nll_per_probe_frame_h{h}')
    ladders = _ladders(values, archived_b, reference['nl4a']['per_origin'], old_cols,
                       joint, columns[joint], pre.bootstrap)
    return {'fish': trace.fish, 'fit': fit_detail, 'score_columns': columns,
            'freeze_sha256': pre.receipt['sha256'],
            'reference_replay_nl4b_max_abs_error': replay_b,
            'reference_replay_nl4obs_max_abs_error': replay_obs,
            'per_origin': {k: v.tolist() for k, v in values.items()},
            'mean_by_arm': {k: dict(zip(columns, v.mean(axis=0).tolist(), strict=True))
                            for k, v in values.items()},
            'comparisons': effects, 'ladder_increments': ladders}


def _comparisons(values, bootstrap, archived_b, archived_a, columns, previous):
    joint = columns.index(f'joint_nll_per_probe_frame_h{previous["evaluation"]["horizon"]}')
    es, vario, mse = (columns.index(k) for k in ('path_es', 'cross_lag_variogram', 'probe_mse'))
    scores = {name: x[:, [joint, es, vario]] for name, x in values.items()}
    old_cols = _column_order(previous['evaluation']['nll_prefixes'])
    for name in NL4B_ANCHORS:
        idx = [old_cols.index(columns[k]) for k in (joint, es, vario)]
        scores[name] = np.asarray(archived_b[name])[:, idx]
    effects = {}
    for base, new in PAIRS:
        b, a = scores[base].T, scores[new].T
        item = {'nll55': obs._paired(b[0], a[0], bootstrap),
                'path_es_gain_percent': obs._paired(b[1], a[1], bootstrap, relative=True),
                'variogram': obs._paired(b[2], a[2], bootstrap)}
        if base in values and new in values:
            item['probe_mse_gain_percent'] = obs._paired(values[base][:, mse], values[new][:, mse],
                                                         bootstrap, relative=True)
        effects[f'{new}_over_{base}'] = item
    return effects


def _ladders(values, archived_b, archived_a, old_cols, joint, joint_name, bootstrap):
    """Descriptive adjacent-rung increments on joint-horizon NLL; positive favours the larger rung."""
    per_window = {name: x[:, joint] for name, x in values.items()}
    index = old_cols.index(joint_name)
    for name in NL4B_ANCHORS:
        per_window[name] = np.asarray(archived_b[name])[:, index]
    for name in NL4A_ANCHORS:
        per_window[name] = np.asarray(archived_a[name])[:, index]
    increments = {}
    for ladder, rungs in LADDERS.items():
        for low, high in zip(rungs, rungs[1:]):
            increments[f'{ladder}:{high}_over_{low}'] = obs._paired(per_window[low], per_window[high], bootstrap)
    return increments


def _decision(rows, spec):
    def gain(a, minimum=0.0):
        return a is not None and a['gain'] > 0 and a['gain'] >= minimum and a['window_block_percentiles_95'][0] > 0

    def eligible(key):
        def passes(item):
            energy = item['path_es_gain_percent']
            return (gain(item['nll55'], spec['min_nll_gain']) and energy is not None
                    and energy['window_block_percentiles_95'][0] >= -spec['path_es_max_relative_loss_percent'])
        return all(passes(row['comparisons'][key]) for row in rows)

    return {'capacity_scaling_pass': eligible('free24_over_free12'),
            'lag_scaling_pass': eligible('ar8_over_ar4'),
            'memory_width_pass': (eligible('mem8x8_over_mem8x4_corrected')
                                  and eligible('mem8x16_over_mem8x4_corrected')),
            'structure_at_capacity_pass': (eligible('free16_over_mem8x8')
                                           and eligible('free24_over_mem8x16'))}


def _run(root, cfg, previous, data, panels, fit_cfg, references, ledger):
    origins = _origins(previous)
    info = previous['information']
    with ExitStack() as stack:
        traces = []
        for entry in data['fish']:
            ids = panels[entry['id']]
            base = stack.enter_context(nl4b.io.admit(root, data, entry, ids, info, ledger))
            traces.append(nl4b._ScoreTrace(base._dataset, base.fish, ids, info, ledger))
        states = []
        for i, trace in enumerate(traces):
            state = _prepare(trace, i, cfg, previous, fit_cfg, origins)
            states.append(state)
            ledger.append(state[0].receipt)
            print(f'[NL4 capacity] {trace.fish}: frozen', flush=True)
        for trace in traces:
            trace.release_targets()
        rows = []
        for trace, (state, fit_detail), reference in zip(traces, states, references, strict=True):
            rows.append(_score(trace, state, fit_detail, cfg, previous, origins, reference))
            print(f'[NL4 capacity] {trace.fish}: scored {len(origins)} windows', flush=True)
    equal = {name: {key: float(np.mean([row['mean_by_arm'][name][key] for row in rows]))
                    for key in rows[0]['score_columns']} for name in rows[0]['mean_by_arm']}
    return {'origins': origins.tolist(), 'fish': rows, 'equal_fish_mean_by_arm': equal,
            'decision': _decision(rows, cfg['decision'])}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    digests = code_digests()
    validate_lock(cfg, json.loads(raw), digests, nl4b.runtime_identity())
    previous, data, panels, fit_cfg, references = input_contract(cfg, digests)
    path = contract.ROOT / cfg['artifacts']['result']
    ledger = []
    result = {'schema': RESULT_SCHEMA, 'protocol': PROTOCOL, 'execution_lock_sha256': sha256(raw).hexdigest(),
              'blind_6': False, 'nl3_executed': False, 'promotion': 'none', 'ledger': ledger}
    with path.open('x', encoding='utf-8') as output:
        try:
            result.update(_run(Path.home() / nl4b.CACHE, cfg, previous, data, panels, fit_cfg, references, ledger),
                          status='complete')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result.update(status='failed_closed', failure=str(exc))
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    if result['status'] != 'complete':
        raise SystemExit(result['failure'])
    print(f'[NL4 capacity] complete: {path.name}', flush=True)


if __name__ == '__main__':
    main()

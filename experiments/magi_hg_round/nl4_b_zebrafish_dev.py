"""One sealed offline NL4-B equal-state-capacity replay on the two development fish."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path

import h5py
import numpy as np

from . import launch_contract as contract
from . import nl0_zebrafish_io as io
from .nl0_residual_diagnostics import DiagnosticError
from .nl1_chart import fit_chart
from .nl2_analysis import circular_block_indices
from .nl4_a_scoring import ProbeMap, SharedEnergy, chart_path, cross_variogram, freeze_arms, projected_nll
from .nl4_a_zebrafish_dev import _column_order, _digest, _estimate, _origins, _power_norm, _probe_map
from .nl4_b_models import ARMS, fit_arms

FISH = ('5112020_f0_ok', '5112020_f1_ok')
CACHE = 'Library/Caches/magi-zebrafish-crossfish/palieri-10281421'
PROTOCOL = {
    'path': 'results/magi_hg/nl4_b_equal_capacity_v1_protocol.json',
    'sha256': 'ff9f813beb96b3d8614324cb700edd2b4432664dcba29e9f9bcba123ec25e8f6',
    'commit': 'df3643f9221ea3ebc640bb3a990f34a6666449b3',
}
LOCK_SCHEMA = 'magi_hg.nl4_b.zebrafish_dev.execution_lock.v1'
RESULT_SCHEMA = 'magi_hg.nl4_b.zebrafish_dev.result.v1'
LOCAL = 'experiments/magi_hg_round/'
SHARED = ('tools/p4_a_realization_audit.py',) + tuple(LOCAL + p for p in (
    'launch_contract.py', 'nl0_residual_diagnostics.py', 'nl1_models.py', 'nl2_analysis.py',
    'nl2_statespace.py', 'nl3_statespace.py', 'nl4_a_models.py', 'nl4_a_scoring.py'))
SOURCES = SHARED + tuple(LOCAL + p for p in (
    'nl0_zebrafish_diagnostics.py', 'nl0_zebrafish_io.py', 'nl1_chart.py',
    'nl4_a_zebrafish_dev.py', 'nl4_b_models.py', 'nl4_b_zebrafish_dev.py'))
TESTS = ('tests/test_magi_hg_nl4_b_models.py', 'tests/test_magi_hg_nl4_b_zebrafish_dev.py',
         'tests/test_magi_hg_nl4_a_zebrafish_dev.py', 'tests/test_magi_hg_nl4_a_synthetic.py',
         'tests/test_magi_hg_nl4_0_synthetic_equivalence.py', 'tests/test_magi_hg_nl0_zebrafish_dev.py')
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
REPRODUCED = {'core8': 'm1', 'free12': 'augmented', 'ar4': 'ar4', 'sp': 'sp'}


def code_digests():
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def runtime_identity():
    blas = np.__config__.CONFIG['Build Dependencies']['blas']
    return {'python': platform.python_version(), 'platform': platform.platform(), 'machine': platform.machine(),
            'packages': {p: version(p) for p in ('numpy', 'scipy', 'h5py', 'hdf5plugin')},
            'blas': {k: blas[k] for k in ('name', 'version')}, 'hdf5': h5py.version.hdf5_version,
            'threads': {v: os.environ.get(v) for v in THREADS},
            'hdf5_plugin_path': os.environ.get('HDF5_PLUGIN_PATH')}


def _validate_lock(cfg, lock, digests, runtime):
    test = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL or lock['fish'] != list(FISH)
            or lock['blind_6'] is not False or lock['result_path'] != cfg['artifacts']['result']
            or lock['code_sha256'] != digests or lock['runtime'] != runtime
            or any(v != '1' for v in runtime['threads'].values())
            or runtime['hdf5_plugin_path'] != '' or 'openblas' not in runtime['blas']['name']
            or test['files'] != list(TESTS) or test['exit_code'] != 0 or test['passed'] < 1
            or test['real_signal_access'] is not False):
        raise DiagnosticError('NL4-B development execution lock or synthetic receipt mismatch')


def _input_contract(cfg, digests):
    """Resolve tracked manifests only; never inspect a cache or open a trace here."""
    parents = {key: contract.pinned_json(pin) for key, pin in cfg['parents'].items()}
    admission, a_protocol = parents['admission'], parents['nl4a_protocol']
    a_lock, a_results = parents['nl4a_lock'], parents['nl4a_results']
    accepted, synthetic = parents['synthetic_acceptance'], parents['synthetic_protocol']
    data, info = admission['data'], admission['information']
    ev, a_ev = cfg['evaluation'], a_protocol['evaluation']
    files = tuple(f'{name}/traces.h5' for name in FISH)
    if (tuple(cfg['fish']) != FISH or tuple(cfg['files']) != files or cfg['blind_6'] is not False
            or tuple(r['id'] for r in data['fish']) != FISH or tuple(r['file'] for r in data['fish']) != files
            or cfg['cache_root_relative_to_home'] != CACHE or data['cache_root_relative_to_home'] != CACHE
            or admission['blind_6'] is not False or data['dataset'] != 'traces' or data['dtype'] != 'float32'
            or data['storage_axes'] != ['roi', 'volume']
            or any(cfg['information'][k] != info[k] for k in ('fit_frames', 'score_frames', 'embargo_frames'))
            or cfg['information']['unused_calibration_frames'] != info['calibration_frames']
            or cfg['information']['clock_s_nominal'] != data['dt_s_nominal']
            or any(cfg['information'][k] != a_protocol['information'][k] for k in (
                'fit_frames', 'score_frames', 'embargo_frames', 'unused_calibration_frames', 'clock_s_nominal'))
            or cfg['chart'] != a_protocol['chart'] or cfg['seed'] != a_protocol['seed']
            or any(ev[k] != a_ev[k] for k in ('horizon', 'nll_prefixes', 'windows', 'draws', 'variogram_lags',
                                              'causality_tolerance', 'bootstrap_block_windows',
                                              'bootstrap_resamples', 'first_origin'))
            or ev['anchors'] != ['ar4', 'sp'] or cfg['promotion'] != 'none'
            or tuple(cfg['training']['arm_order']) != ARMS
            or cfg['training']['radius_limit'] != a_protocol['training']['radius_limit']
            or cfg['training']['warmup_frames'] != synthetic['warmup_frames']
            or any(cfg['training']['em'][k] != synthetic['training']['em'][k]
                   for k in ('max_iterations', 'relative_loglik_tolerance', 'initial_noise_fractions'))):
        raise DiagnosticError('NL4-B scope, chart, phase or arm binding changed')
    if (a_results['status'] != 'complete' or a_results['blind_6'] is not False
            or a_results['nl3_executed'] is not False
            or a_results['protocol']['sha256'] != cfg['parents']['nl4a_protocol']['sha256']
            or a_results['execution_lock_sha256'] != cfg['parents']['nl4a_lock']['sha256']
            or a_lock['schema'] != 'magi_hg.nl4_a.zebrafish_dev.execution_lock.v1'
            or a_lock['result_path'] != a_protocol['artifacts']['result']
            or a_lock['blind_6'] is not False or a_lock['fish'] != list(FISH)
            or a_lock['protocol']['path'] != cfg['parents']['nl4a_protocol']['path']
            or a_lock['protocol']['sha256'] != cfg['parents']['nl4a_protocol']['sha256']):
        raise DiagnosticError('NL4-A parent receipt or lock chain mismatch')
    if any(digests.get(path) != digest for path, digest in a_lock['code_sha256'].items()):
        raise DiagnosticError('NL4-A pinned source changed since its execution lock')
    if (accepted['status'] != 'synthetic_accepted'
            or any(accepted['protocol'][k] != v for k, v in cfg['parents']['synthetic_protocol'].items())
            or any(accepted['code_sha256'][p] != digests[p] for p in SHARED)):
        raise DiagnosticError('Accepted NL4-A synthetic scoring or fitting source changed')
    pin = admission['parents']['pg1_panel_receipt']
    receipt = contract.pinned_json(pin)
    if (receipt['protocol_sha256'] != admission['parents']['pg1_protocol']['sha256']
            or any(receipt['source_sha256'].get(k) != v
                   for k, v in admission['panels']['selector_code_sha256'].items())):
        raise DiagnosticError('Fit-only panel provenance mismatch')
    panels = io.validate_panels(admission, receipt)
    fit_cfg = {'warmup_frames': cfg['training']['warmup_frames'],
               'training': {**synthetic['training'], 'radius_limit': cfg['training']['radius_limit'],
                            'em': cfg['training']['em']}}
    return data, panels, fit_cfg, a_results


class _ScoreTrace(io.Trace):
    def _read(self, phase, role, lo, hi):
        if phase not in ('fit', 'score'):
            raise DiagnosticError(f'{self.fish}: NL4-B decodes only fit and score slices')
        return super()._read(phase, role, lo, hi)

    def read_context(self, phase):
        if phase != 'score':
            raise DiagnosticError(f'{self.fish}: NL4-B does not decode calibration context')
        return super().read_context(phase)

    def release_targets(self):
        frozen = tuple(e['fish'] for e in self._ledger if e['event'] == 'freeze_predictive_laws')
        if self._targets_released or frozen != FISH or ('score', 'context') not in self._read_slices:
            raise DiagnosticError(f'{self.fish}: both predictive laws must be frozen before release')
        self._targets_released = True
        self._ledger.append({'event': 'release_heldout_targets', 'fish': self.fish})

    def read_targets(self, phase):
        if phase != 'score' or not self._targets_released:
            raise DiagnosticError(f'{self.fish}: score probes not authorized for decoding')
        return self._read(phase, 'probe', *self._info['score_frames'])


@dataclass(frozen=True)
class _Prepared:
    arms: dict
    laws: dict
    probes: ProbeMap
    seed_keys: tuple
    bootstrap: np.ndarray
    receipt: dict


def _prepare(trace, fish_index, cfg, fit_cfg, origins):
    ev = cfg['evaluation']
    context, fit_probes = trace.read_fit()
    chart = fit_chart(context, fit_probes, cfg)
    probes = _probe_map(chart)
    arms = fit_arms(chart.latent(context), fit_cfg)
    print(f'[NL4-B dev] {trace.fish}: fitted {len(arms)} arms', flush=True)
    x = chart.latent(trace.read_context('score'))
    lo = cfg['information']['score_frames'][0]
    laws = freeze_arms(arms, x, origins - lo, ev['horizon'], ev['causality_tolerance'])
    seed_keys = tuple((cfg['seed'], fish_index, 5, t) for t in origins.tolist())
    boot_rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], fish_index, 100]))
    bootstrap = np.array([circular_block_indices(len(origins), ev['bootstrap_block_windows'], boot_rng)
                          for _ in range(ev['bootstrap_resamples'])])
    parts = [chart.scaler.center, chart.scaler.sd, chart.basis, chart.latent_sd, probes.slope,
             probes.intercept, probes.center, probes.scale, probes.sd, bootstrap, np.asarray(seed_keys)]
    for key, fit in arms.items():
        m, law = fit.model, laws[key]
        parts.extend((m.F, m.c, m.H, m.L, m.D, law.means, law.covs))
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'origins': origins.tolist(),
               'sha256': _digest(parts), 'seed_keys': seed_keys, 'bootstrap_index_sha256': _digest((bootstrap,)),
               'prefix_max_error': {key: s.prefix_max_error for key, s in laws.items()}}
    return _Prepared(arms, laws, probes, seed_keys, bootstrap, receipt)


def _report(values, bootstrap, columns, ev):
    means = values.mean(axis=1)
    start = len(ev['nll_prefixes'])
    boot_means = values[:, bootstrap, start:].mean(axis=2)
    margins = {}
    for anchor in ev['anchors']:
        i = ARMS.index(anchor)
        base_es, boot_base_es = means[i, -2], boot_means[i, :, -2]
        by_arm = {}
        for j, key in enumerate(ARMS):
            gain = means[i, start:] - means[j, start:]
            replicates = boot_means[i] - boot_means[j]
            detail = {col: _estimate(g, samples) for col, g, samples in zip(columns[start:], gain, replicates.T)}
            if base_es > 0 and np.all(boot_base_es > 0):
                detail['path_es_percent'] = _estimate(100 * gain[-2] / base_es, 100 * replicates[:, -2] / boot_base_es)
            else:
                detail['path_es_percent'] = None
            by_arm[key] = detail
        margins[anchor] = by_arm
    return ({key: dict(zip(columns, row.tolist())) for key, row in zip(ARMS, means)}, margins)


def _score(trace, frozen, cfg, origins, columns):
    ev = cfg['evaluation']
    h, prefixes = ev['horizon'], ev['nll_prefixes']
    lo = cfg['information']['score_frames'][0]
    target = frozen.probes.center_targets(trace.read_targets('score'))
    values = np.empty((len(ARMS), len(origins), len(columns)))
    prefix_keys = list(map(str, prefixes))
    for k, origin in enumerate(origins.tolist()):
        y = target[origin - lo + 1:origin - lo + 1 + h]
        rng = np.random.default_rng(np.random.SeedSequence(frozen.seed_keys[k]))
        shared = SharedEnergy.prepare(y, frozen.probes, ev['draws'], rng)
        for j, (key, fit) in enumerate(frozen.arms.items()):
            law = frozen.laws[key]
            path = chart_path(fit.model, law.means[k], law.covs[k], h)
            nll, projected = projected_nll(path, frozen.probes, y, prefixes)
            values[j, k] = [*(nll[s] for s in prefix_keys), *(projected[s] for s in prefix_keys),
                            shared.score(path, frozen.probes),
                            cross_variogram(path, frozen.probes, y, ev['variogram_lags'])]
    if not np.isfinite(values).all():
        raise DiagnosticError(f'{trace.fish}: nonfinite heldout probe score')
    means, margins = _report(values, frozen.bootstrap, columns, ev)
    print(f'[NL4-B dev] {trace.fish}: scored {len(origins)} common windows', flush=True)
    return {'fish': trace.fish,
            'fit': {k: {**f.detail, 'max_transition_power_norm': _power_norm(f.model.F, h)}
                    for k, f in frozen.arms.items()},
            'freeze_sha256': frozen.receipt['sha256'], 'per_origin': dict(zip(ARMS, values.tolist())),
            'mean_by_arm': means, 'margins_by_anchor': margins}


def _check_reproduction(rows, reference):
    """Bitwise NL4-A replay gate for every arm NL4-B inherits."""
    archived = {row['fish']: row for row in reference['fish']}
    if tuple(archived) != FISH or tuple(reference['score_columns']) != tuple(rows[0]['mean_by_arm'][ARMS[0]]):
        raise DiagnosticError('NL4-A reference rows or score columns changed')
    score_gap, metadata_gap = 0.0, 0.0
    for row in rows:
        previous = archived[row['fish']]
        for arm, old in REPRODUCED.items():
            now, before = np.asarray(row['per_origin'][arm]), np.asarray(previous['per_origin'][old])
            if now.shape != before.shape:
                raise DiagnosticError(f'{row["fish"]}.{arm}: NL4-A score shape changed')
            score_gap = max(score_gap, float(np.max(np.abs(now - before))))
            current, stored = row['fit'][arm], previous['fit'][old]
            for key in ('state_dimension', 'radius', 'max_transition_power_norm', 'transition_operator_norm'):
                if key not in current or key not in stored:
                    raise DiagnosticError(f'{row["fish"]}.{arm}: NL4-A metadata {key} missing')
                gap = abs(float(current[key]) - float(stored[key])) / max(1.0, abs(float(stored[key])))
                metadata_gap = max(metadata_gap, gap)
            if old in ('m1', 'augmented'):
                current_ll = (current['actual_fit_loglik'] if old == 'm1'
                              else current['fit_loglik_trace'][-1])
                stored_ll = (stored['actual_fit_loglik'] if old == 'm1'
                             else stored['fit_loglik_trace'][-1])
                metadata_gap = max(metadata_gap, abs(current_ll - stored_ll) / max(1.0, abs(stored_ll)))
            if old == 'augmented' and (current['stop'] != stored['stop']
                                       or current['accepted_updates'] != stored['accepted_updates']):
                raise DiagnosticError(f'{row["fish"]}.free12: NL4-A EM trajectory changed')
    if score_gap > 1e-9:
        raise DiagnosticError(f'NL4-B replay deviates from NL4-A scores by {score_gap:.3e}')
    if metadata_gap > 1e-12:
        raise DiagnosticError(f'NL4-B replay deviates from NL4-A metadata by {metadata_gap:.3e}')
    return {'max_score_deviation': score_gap, 'max_metadata_deviation': metadata_gap,
            'mapping': dict(REPRODUCED)}


def _contrast(rows, bootstraps, columns, anchor, candidate, joint):
    """Anchor minus candidate on a lower-is-better score; positive favours the candidate."""
    per_fish = []
    for row, bootstrap in zip(rows, bootstraps, strict=True):
        gap = np.asarray(row['per_origin'][anchor])[:, joint] - np.asarray(row['per_origin'][candidate])[:, joint]
        replicates = gap[bootstrap].mean(axis=1)
        low = float(np.quantile(replicates, 0.025))
        per_fish.append({'mean': float(gap.mean()), 'q025': low,
                         'q975': float(np.quantile(replicates, 0.975)),
                         'support': bool(gap.mean() > 0 and low > 0)})
    return {'per_fish': per_fish, 'supported': all(item['support'] for item in per_fish),
            'positive_both': all(item['mean'] > 0 for item in per_fish)}


def _opposed(rows, columns, anchor, candidate, joint):
    energy = columns.index('path_es')
    for row in rows:
        nll = float(np.mean(np.asarray(row['per_origin'][anchor])[:, joint]
                            - np.asarray(row['per_origin'][candidate])[:, joint]))
        path = float(np.mean(np.asarray(row['per_origin'][anchor])[:, energy]
                             - np.asarray(row['per_origin'][candidate])[:, energy]))
        if nll * path >= 0:
            return False
    return True


def _decide(rows, bootstraps, columns, cfg):
    joint_name = f'joint_nll_per_probe_frame_h{cfg["evaluation"]["horizon"]}'
    if joint_name not in columns or 'path_es' not in columns:
        raise DiagnosticError('NL4-B decision requires joint NLL and path energy columns')
    joint = columns.index(joint_name)
    contrasts = {
        'free12_over_core8': _contrast(rows, bootstraps, columns, 'core8', 'free12', joint),
        'mem8x4_over_core8': _contrast(rows, bootstraps, columns, 'core8', 'mem8x4', joint),
        'free12_over_mem8x4': _contrast(rows, bootstraps, columns, 'mem8x4', 'free12', joint),
        'mem8x4_over_free12': _contrast(rows, bootstraps, columns, 'free12', 'mem8x4', joint),
        'ar4_over_mem8x4': _contrast(rows, bootstraps, columns, 'mem8x4', 'ar4', joint),
        'ar4_over_free12': _contrast(rows, bootstraps, columns, 'free12', 'ar4', joint),
    }
    if contrasts['ar4_over_mem8x4']['supported'] and contrasts['ar4_over_free12']['supported']:
        label, pairs = 'lagged_linear_dominates', [('ar4', 'mem8x4'), ('ar4', 'free12')]
    elif contrasts['mem8x4_over_free12']['supported']:
        label, pairs = 'memory_structure_dominates', [('mem8x4', 'free12')]
    elif contrasts['free12_over_core8']['supported'] and contrasts['free12_over_mem8x4']['supported']:
        label, pairs = 'capacity_without_structure', [('mem8x4', 'free12')]
    elif not contrasts['free12_over_core8']['supported'] and not contrasts['mem8x4_over_core8']['supported']:
        label, pairs = 'no_equal_state_gain', []
    else:
        label, pairs = 'mixed', []
    conflicts = [f'{candidate}_over_{anchor}' for anchor, candidate in pairs
                 if _opposed(rows, columns, anchor, candidate, joint)]
    nesting = {}
    for row in rows:
        memory = float(row['fit']['mem8x4']['fit_loglik_trace'][-1])
        free = float(row['fit']['free12']['fit_loglik_trace'][-1])
        nesting[row['fish']] = {'mem8x4_fit_loglik': memory, 'free12_fit_loglik': free,
                                'ok': bool(free >= memory - 1e-8 * max(1.0, abs(memory)))}
    return {'label': label, 'primary_score': joint_name, 'contrasts': contrasts, 'nesting': nesting,
            'optimization_anomaly': not all(item['ok'] for item in nesting.values()),
            'score_conflict': bool(conflicts), 'conflict_pairs': conflicts,
            'claim_limit': 'Two development fish, overlapping windows; descriptive within-fish evidence only.'}


def _run(root, cfg, data, panels, fit_cfg, ledger, reference=None):
    origins = _origins(cfg)
    info = cfg['information']
    columns = _column_order(cfg['evaluation']['nll_prefixes'])
    with ExitStack() as stack:
        traces = []
        for entry in data['fish']:
            panel = panels[entry['id']]
            base = stack.enter_context(io.admit(root, data, entry, panel, info, ledger))
            traces.append(_ScoreTrace(base._dataset, base.fish, panel, info, ledger))
        states = []
        for i, trace in enumerate(traces):
            try:
                state = _prepare(trace, i, cfg, fit_cfg, origins)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                raise DiagnosticError(f'{trace.fish}: fit or causal replay failed: {exc}') from exc
            states.append(state)
            ledger.append(state.receipt)
        for trace in traces:
            trace.release_targets()
        rows = [_score(t, s, cfg, origins, columns) for t, s in zip(traces, states, strict=True)]
    equal_fish = {arm: {col: float(np.mean([r['mean_by_arm'][arm][col] for r in rows])) for col in columns}
                  for arm in ARMS}
    return {'origins': origins.tolist(), 'score_columns': columns, 'fish': rows,
            'equal_fish_mean_by_arm': equal_fish,
            'reproduction': None if reference is None else _check_reproduction(rows, reference),
            'decision': _decide(rows, [state.bootstrap for state in states], columns, cfg)}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    lock = json.loads(raw)
    digests = code_digests()
    _validate_lock(cfg, lock, digests, runtime_identity())
    data, panels, fit_cfg, reference = _input_contract(cfg, digests)
    path = contract.ROOT / cfg['artifacts']['result']
    ledger = []
    result = {'schema': RESULT_SCHEMA, 'protocol': PROTOCOL, 'execution_lock_sha256': sha256(raw).hexdigest(),
              'scope': cfg['scope'], 'promotion': cfg['promotion'], 'blind_6': False,
              'nl3_executed': False, 'ledger': ledger}
    with path.open('x', encoding='utf-8') as output:
        try:
            result.update(_run(Path.home() / CACHE, cfg, data, panels, fit_cfg, ledger, reference),
                          status='complete')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result.update(status='failed_closed', failure=str(exc))
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'[NL4-B dev] {result["status"]}: {path.name}', flush=True)
    if result['status'] != 'complete':
        raise SystemExit(result['failure'])


if __name__ == '__main__':
    main()

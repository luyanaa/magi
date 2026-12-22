"""One sealed offline NL4-A replay on the two registered development fish."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import h5py
import numpy as np

from . import launch_contract as contract, nl0_zebrafish_io as io
from .nl0_residual_diagnostics import DiagnosticError
from .nl1_chart import fit_chart
from .nl2_analysis import circular_block_indices
from .nl4_a_models import ARMS, fit_arms
from .nl4_a_scoring import ProbeMap, SharedEnergy, chart_path, cross_variogram, freeze_arms, projected_nll

FISH = ('5112020_f0_ok', '5112020_f1_ok')
CACHE = 'Library/Caches/magi-zebrafish-crossfish/palieri-10281421'
PROTOCOL = {
    'path': 'results/magi_hg/nl4_a_zebrafish_dev_v1_protocol.json',
    'sha256': '1fac19e970f0363186cf9df212072bf9974d22b33984c51280deecad89772711',
    'commit': '4e263bd5ce87e81548c199409c311b149e55d980',
}
LOCK_SCHEMA = 'magi_hg.nl4_a.zebrafish_dev.execution_lock.v1'
RESULT_SCHEMA = 'magi_hg.nl4_a.zebrafish_dev.result.v1'
LOCAL = 'experiments/magi_hg_round/'
SHARED = ('tools/p4_a_realization_audit.py',) + tuple(LOCAL + p for p in (
    'launch_contract.py', 'nl0_residual_diagnostics.py', 'nl1_models.py', 'nl2_analysis.py',
    'nl2_statespace.py', 'nl3_statespace.py', 'nl4_a_models.py', 'nl4_a_scoring.py'))
SOURCES = SHARED + tuple(LOCAL + p for p in (
    'nl0_zebrafish_diagnostics.py', 'nl0_zebrafish_io.py', 'nl1_chart.py', 'nl4_a_zebrafish_dev.py'))
TESTS = ('tests/test_magi_hg_nl4_a_zebrafish_dev.py', 'tests/test_magi_hg_nl4_a_synthetic.py',
         'tests/test_magi_hg_nl4_0_synthetic_equivalence.py', 'tests/test_magi_hg_nl0_zebrafish_dev.py')
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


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
        raise DiagnosticError('NL4-A development execution lock or synthetic receipt mismatch')


def _input_contract(cfg, digests):
    """Resolve tracked manifests only; never inspect a cache or open a trace here."""
    parents = {key: contract.pinned_json(pin) for key, pin in cfg['parents'].items()}
    admission, accepted = parents['admission'], parents['synthetic_acceptance']
    data, old_info, info = admission['data'], admission['information'], cfg['information']
    ev = cfg['evaluation']
    files = tuple(f'{name}/traces.h5' for name in FISH)
    if (tuple(cfg['fish']) != FISH or tuple(cfg['files']) != files or cfg['blind_6'] is not False
            or tuple(r['id'] for r in data['fish']) != FISH or tuple(r['file'] for r in data['fish']) != files
            or cfg['cache_root_relative_to_home'] != CACHE or data['cache_root_relative_to_home'] != CACHE
            or admission['blind_6'] is not False or data['dataset'] != 'traces' or data['dtype'] != 'float32'
            or data['storage_axes'] != ['roi', 'volume']
            or any(info[k] != old_info[k] for k in ('fit_frames', 'score_frames', 'embargo_frames'))
            or info['unused_calibration_frames'] != old_info['calibration_frames']
            or ev['first_origin'] != old_info['first_eligible_generation_origin']
            or info['clock_s_nominal'] != data['dt_s_nominal']
            or any(admission['chart'][k] != v for k, v in cfg['chart'].items())
            or admission['panels']['context_size'] != 512 or admission['panels']['hidden_probe_size'] != 512
            or tuple(cfg['training']['arm_order']) != ARMS or cfg['promotion'] != 'none'):
        raise DiagnosticError('Development scope, chart, or phase binding changed')
    if (accepted['status'] != 'synthetic_accepted'
            or any(accepted['protocol'][k] != v for k, v in cfg['parents']['synthetic_protocol'].items())
            or any(accepted['code_sha256'][p] != digests[p] for p in SHARED)):
        raise DiagnosticError('Accepted NL4-A synthetic scoring or fitting source changed')
    pin = admission['parents']['pg1_panel_receipt']
    receipt = contract.pinned_json(pin)
    if (receipt['protocol_sha256'] != admission['parents']['pg1_protocol']['sha256']
            or any(receipt['source_sha256'].get(k) != v for k, v in admission['panels']['selector_code_sha256'].items())):
        raise DiagnosticError('Fit-only panel provenance mismatch')
    panels = io.validate_panels(admission, receipt)
    synthetic = parents['synthetic_protocol']
    fit_cfg = {'warmup_frames': synthetic['warmup_frames'],
               'training': {**synthetic['training'], 'radius_limit': cfg['training']['radius_limit']}}
    return data, panels, fit_cfg


class _ScoreTrace(io.Trace):
    def _read(self, phase, role, lo, hi):
        if phase not in ('fit', 'score'):
            raise DiagnosticError(f'{self.fish}: NL4-A decodes only fit and score slices')
        return super()._read(phase, role, lo, hi)

    def read_context(self, phase):
        if phase != 'score':
            raise DiagnosticError(f'{self.fish}: NL4-A does not decode calibration context')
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


def _origins(cfg):
    ev = cfg['evaluation']
    lo, hi = cfg['information']['score_frames']
    h = ev['horizon']
    grid = np.arange(ev['first_origin'], hi-h, h)
    if ev['first_origin'] < lo or len(grid) < ev['windows']:
        raise DiagnosticError('Insufficient admissible common prediction origins')
    return grid[np.linspace(0, len(grid)-1, ev['windows'], dtype=int)]


def _probe_map(chart):
    affine = chart.readout
    slope = affine.weight / affine.scale[:, None]
    intercept = affine.intercept - affine.center @ slope
    return ProbeMap.from_parameters(slope, intercept, chart.probe_scale.center, chart.probe_scale.sd,
                                    chart.observation_sd)


def _digest(arrays):
    fingerprint = sha256()
    for values in arrays:
        a = np.ascontiguousarray(values)
        fingerprint.update(f'{a.dtype.str}:{a.shape}:'.encode('ascii'))
        fingerprint.update(memoryview(a).cast('B'))
    return fingerprint.hexdigest()


def _power_norm(F, horizon):
    product, worst = F, float(np.linalg.norm(F, 2))
    for _ in range(1, horizon):
        product = F @ product
        worst = max(worst, float(np.linalg.norm(product, 2)))
    return worst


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
    print(f'[NL4-A dev] {trace.fish}: fitted {len(arms)} arms', flush=True)
    x = chart.latent(trace.read_context('score'))
    lo = cfg['information']['score_frames'][0]
    laws = freeze_arms(arms, x, origins-lo, ev['horizon'], ev['causality_tolerance'])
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


def _column_order(prefixes):
    return tuple(f'{k}_h{h}' for k in ('joint_nll_per_probe_frame', 'projected_nll_per_dim_frame') for h in prefixes) + (
        'path_es', 'cross_lag_variogram')


def _estimate(point, sampled):
    return {'gain': float(point), 'window_block_percentiles_95': np.quantile(sampled, [0.025, 0.975]).tolist()}


def _report(values, bootstrap, columns, ev):
    means = values.mean(axis=1)
    start = len(ev['nll_prefixes'])  # Full-probe gains are a scalar multiple of projected gains.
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
                detail['path_es_percent'] = _estimate(100*gain[-2]/base_es, 100*replicates[:, -2]/boot_base_es)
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
        y = target[origin-lo+1:origin-lo+1+h]
        rng = np.random.default_rng(np.random.SeedSequence(frozen.seed_keys[k]))
        shared = SharedEnergy.prepare(y, frozen.probes, ev['draws'], rng)
        for j, (key, fit) in enumerate(frozen.arms.items()):
            law = frozen.laws[key]
            path = chart_path(fit.model, law.means[k], law.covs[k], h)
            nll, projected = projected_nll(path, frozen.probes, y, prefixes)
            values[j, k] = [*(nll[s] for s in prefix_keys), *(projected[s] for s in prefix_keys),
                            shared.score(path, frozen.probes), cross_variogram(path, frozen.probes, y, ev['variogram_lags'])]
    if not np.isfinite(values).all():
        raise DiagnosticError(f'{trace.fish}: nonfinite heldout probe score')
    means, margins = _report(values, frozen.bootstrap, columns, ev)
    print(f'[NL4-A dev] {trace.fish}: scored {len(origins)} common windows', flush=True)
    return {'fish': trace.fish, 'fit': {k: {**f.detail, 'max_transition_power_norm': _power_norm(f.model.F, h)}
                                       for k, f in frozen.arms.items()},
            'freeze_sha256': frozen.receipt['sha256'], 'per_origin': dict(zip(ARMS, values.tolist())),
            'mean_by_arm': means, 'margins_by_anchor': margins}


def _run(root, cfg, data, panels, fit_cfg, ledger):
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
    return {'origins': origins.tolist(), 'score_columns': columns, 'fish': rows, 'equal_fish_mean_by_arm': equal_fish}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    lock = json.loads(raw)
    digests = code_digests()
    _validate_lock(cfg, lock, digests, runtime_identity())
    data, panels, fit_cfg = _input_contract(cfg, digests)
    path = contract.ROOT / cfg['artifacts']['result']
    ledger = []
    result = {'schema': RESULT_SCHEMA, 'protocol': PROTOCOL, 'execution_lock_sha256': sha256(raw).hexdigest(),
              'scope': cfg['scope'], 'promotion': cfg['promotion'], 'blind_6': False,
              'nl3_executed': False, 'ledger': ledger}
    # Claim the single result path before touching the cache, not after scoring.
    with path.open('x', encoding='utf-8') as output:
        try:
            result.update(_run(Path.home() / CACHE, cfg, data, panels, fit_cfg, ledger), status='complete')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            result.update(status='failed_closed', failure=str(exc))
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'[NL4-A dev] {result["status"]}: {path.name}', flush=True)
    if result['status'] != 'complete':
        raise SystemExit(result['failure'])


if __name__ == '__main__':
    main()

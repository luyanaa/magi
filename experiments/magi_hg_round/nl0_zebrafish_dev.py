"""Execute only the sealed, two-fish Palieri development NL0 diagnostics."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import h5py
import numpy as np

from . import launch_contract as contract
from . import nl0_zebrafish_diagnostics as diagnostics
from . import nl0_zebrafish_io as traces
from .nl0_residual_diagnostics import DiagnosticError

PROTOCOL = {'path': 'results/magi_hg/nl0_zebrafish_dev_v1_protocol.json',
            'sha256': '6ceda2d2e7479df13d4db1dd055db4fc6963ddc67f918e921ba40c0114359241',
            'commit': 'e74d2bdb408b0cd6d2faea05b8a4bf36bce7eaa0'}
TESTS = ('tests/test_magi_hg_nl0_zebrafish_dev.py', 'tests/test_magi_hg_nl0.py',
         'tests/test_magi_hg_nl0_quality_timing.py')
SOURCES = ('experiments/magi_hg_round/nl0_zebrafish_dev.py',
           'experiments/magi_hg_round/nl0_zebrafish_diagnostics.py',
           'experiments/magi_hg_round/nl0_zebrafish_io.py',
           'experiments/magi_hg_round/nl0_residual_diagnostics.py',
           'experiments/magi_hg_round/launch_contract.py')
FISH = ('5112020_f0_ok', '5112020_f1_ok')
HELDOUT = ('calibration', 'score')


def code_digests() -> dict[str, str]:
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def runtime_identity() -> dict:
    blas = np.__config__.CONFIG['Build Dependencies']['blas']
    return {'python': platform.python_version(), 'machine': platform.machine(),
            'packages': {p: version(p) for p in ('numpy', 'h5py', 'hdf5plugin', 'pytest', 'torch')},
            'hdf5': h5py.version.hdf5_version,
            'blas': {k: blas[k] for k in ('name', 'version')},
            'threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}}


def _load() -> tuple[dict, dict, str, dict]:
    proto = contract.pinned_json(PROTOCOL)
    result_path = proto['artifacts']['future_result']
    lock_path = contract.ROOT / proto['artifacts']['future_execution_lock']
    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    test_receipt = lock['synthetic_verification']
    if (lock['schema'] != 'magi_hg.nl0.zebrafish_dev.execution_lock.v1' or lock['protocol'] != PROTOCOL
            or lock['result_path'] != result_path or lock['code_sha256'] != code_digests()
            or lock['runtime'] != runtime_identity() or lock['lane'] != 'two_fish_nl0_development_only'
            or lock['blind_6'] is not False or lock['nl1'] is not False
            or test_receipt['files'] != list(TESTS) or test_receipt['exit_code'] != 0
            or test_receipt['passed'] < 1 or test_receipt['real_signal_access'] is not False):
        raise DiagnosticError('Missing or mismatched NL0 execution seal or synthetic-test receipt')
    parents = {name: contract.pinned_json(pin) for name, pin in proto['parents'].items()}
    pg1, receipt = parents['pg1_protocol'], parents['pg1_panel_receipt']
    scope = proto['scope']
    if (tuple(x['id'] for x in proto['data']['fish']) != FISH or any(scope[k] for k in ('blind_6', 'other_cohorts', 'nl1_scoring_or_model_fitting'))
            or parents['synthetic_v1_result']['gates']['synthetic_gate_pass'] is not False
            or parents['synthetic_timing_result']['summary']['interpretation'] != 'timing_attenuation_supported'
            or receipt['protocol_sha256'] != proto['parents']['pg1_protocol']['sha256']
            or proto['information']['fit_frames'] != pg1['data']['fit_frames']):
        raise DiagnosticError('The allowlist, fit-only panel provenance, or archived NL0 adjudication changed')
    for p, digest in proto['panels']['selector_code_sha256'].items():
        if receipt['source_sha256'].get(p) != digest or sha256((contract.ROOT / p).read_bytes()).hexdigest() != digest:
            raise DiagnosticError('The provenance of the PG1 fit-only ROI selector changed')
    return proto, traces.validate_panels(proto, receipt), sha256(raw).hexdigest(), lock


def _primary(report: dict) -> dict:
    mean = report['probe_mean']['gains']
    var = report['variance']
    bouts = report['persistence']
    return {**{k: mean[k] for k in ('nuisance_mse_gain', 'curvature_mse_gain', 'history_mse_gain')},
            **{k: var[k] for k in ('quality_variance_gain_given_drift', 'state_variance_gain_given_drift_and_quality')},
            'full_residual_repeat_excess': bouts['full']['repeat_excess'] if bouts else None,
            'raw_repeat_excess': bouts['linear']['repeat_excess'] if bouts else None,
            'nuisance_repeat_excess': bouts['nuisance']['repeat_excess'] if bouts else None,
            'raw_minus_nuisance_excess': bouts['linear']['repeat_excess'] - bouts['nuisance']['repeat_excess'] if bouts else None}


def adjudicate(outputs: dict, decision: dict) -> dict:
    threshold = decision['empirical_score_thresholds']
    limits = {k: threshold[k + '_min'] for k in ('nuisance_mse_gain', 'curvature_mse_gain', 'history_mse_gain', 'full_residual_repeat_excess')}
    for k in ('quality_variance_gain_given_drift', 'state_variance_gain_given_drift_and_quality'):
        limits[k] = threshold[k + '_min_nats_per_projected_coordinate_origin']
    attenuation = threshold['nuisance_attenuation']
    whole = {fish: _primary(out['score']['whole']) for fish, out in outputs.items()}
    halves = {fish: [_primary(h) for h in out['score']['halves']] for fish, out in outputs.items()}
    flags = {}
    for metric in (*limits, 'nuisance_attenuation'):
        rows = {}
        for fish, m in whole.items():
            key = 'raw_minus_nuisance_excess' if metric == 'nuisance_attenuation' else metric
            values = [row[key] for row in halves[fish]]
            passed = None
            if metric == 'nuisance_attenuation':
                if m[key] is not None:
                    passed = (m['raw_repeat_excess'] >= attenuation['raw_repeat_excess_min']
                              and abs(m['nuisance_repeat_excess']) <= attenuation['abs_nuisance_repeat_excess_max']
                              and m[key] >= attenuation['raw_minus_nuisance_excess_min'])
            elif m[key] is not None:
                passed = m[key] >= limits[metric]
            rows[fish] = {'whole_threshold_pass': passed, 'whole': m[key], 'halves': values,
                          'both_halves_positive': None if any(v is None for v in values) else all(v > 0 for v in values)}
        values = list(rows.values())
        if any(row['whole_threshold_pass'] is None or row['both_halves_positive'] is None for row in values):
            outcome = 'unresolved'
        elif all(row['whole_threshold_pass'] and row['both_halves_positive'] for row in values):
            outcome = 'supported'
        elif any(row['whole_threshold_pass'] for row in values):
            outcome = 'mixed'
        else:
            outcome = 'below_development_threshold'
        flags[metric] = {'outcome': outcome, 'per_fish': rows}
    columns = {k: [m[k] for m in whole.values()] for k in next(iter(whole.values()))}
    return {'flags': flags, 'equal_fish_whole_score_means': {
        k: None if any(v is None for v in vals) else sum(vals)/len(vals) for k, vals in columns.items()}}


def _execute(proto: dict, panels: dict, output: dict, ledger: list) -> dict:
    root = Path.home() / proto['data']['cache_root_relative_to_home']
    data, info = proto['data'], proto['information']
    with ExitStack() as stack:
        inputs = [stack.enter_context(traces.admit(root, data, entry, panels[entry['id']], info, ledger))
                  for entry in data['fish']]
        models = {}
        for stream in inputs:
            fish = stream.fish
            model, fit_scores = diagnostics.fit(*stream.read_fit(), proto)
            models[fish] = model
            output[fish] = {'fit': fit_scores, 'covariance_fit_counts': model.fit_counts,
                            'covariance_fit_medians_state_drift_quality': model.backbone.cuts.tolist(), 'prefix_audits': {}}
        replays = {}
        for stream in inputs:
            fish, model = stream.fish, models[stream.fish]
            for phase in HELDOUT:
                first, stop = info[phase + '_frames']
                raw_context = stream.read_context(phase)
                forecast, latent = model.predict(raw_context, first)
                expected_lo, expected_hi = info[phase + '_origins']
                if expected_hi != stop-1 or not np.array_equal(forecast.origins, np.arange(expected_lo, stop)):
                    raise DiagnosticError(f'{fish}: {phase} replay lost a matched origin or an unscored terminal forecast')
                output[fish]['prefix_audits'][phase] = diagnostics.audit_prefix(model, raw_context, first, forecast, proto['execution_preflight'])
                replays[fish, phase] = forecast, latent
        ledger.append({'event': 'all_heldout_forecasts_frozen', 'replays': len(replays)})
        for stream in inputs:
            fish = stream.fish
            stream.release_targets()
            for phase in HELDOUT:
                forecast, latent = replays.pop((fish, phase))
                output[fish][phase] = diagnostics.score(models[fish], forecast, stream.read_targets(phase), latent, phase)
    return adjudicate(output, proto['decision'])


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    proto, panels, lock_sha, lock = _load()
    destination = contract.ROOT / proto['artifacts']['future_result']
    ledger, results = [], {}
    archive = {'schema': 'magi_hg.nl0.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
               'parents': proto['parents'], 'execution_lock_sha256': lock_sha,
               'code_sha256': lock['code_sha256'], 'runtime': lock['runtime'],
               'synthetic_verification': lock['synthetic_verification'],
               'started_at_utc': datetime.now(timezone.utc).isoformat(), 'slice_ledger': ledger,
               'scope': 'two_fish_offline_development_replay_only', 'blind_6': False, 'nl1': False,
               'promotion': 'none', 'fish': results}
    # Reserve the one-time output before admitting any trace.
    with destination.open('x', encoding='utf-8') as f:
        started = perf_counter()
        try:
            archive['decision'] = _execute(proto, panels, results, ledger)
            archive['status'] = 'complete'
        except (DiagnosticError, np.linalg.LinAlgError) as exc:
            archive['status'] = 'failed_closed'
            archive['failure'] = str(exc)
        archive['elapsed_s'] = perf_counter() - started
        f.write(json.dumps(archive, allow_nan=False, indent=2) + '\n')
    print(f"[zebrafish NL0] {archive['status']}: {destination.name}", flush=True)
    if archive['status'] != 'complete':
        print(archive['failure'], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Execute only the sealed, two-fish Palieri development NL1 mechanism comparison."""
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
from . import nl1_comparison as cmp
from . import nl1_zebrafish_io as traces
from .nl0_residual_diagnostics import DiagnosticError
from .nl1_models import ARM_INDEX, ARM_ORDER

PROTOCOL = {'path': 'results/magi_hg/nl1_zebrafish_mechanisms_v1_protocol.json',
            'sha256': '3bd7126605e2c938c1d5d4424cd82d0be4bbd7f21928ddd970e196a3e2364432',
            'commit': 'ac7998e19ff1e37ba5b6261cd47eec2956762d8f'}
TESTS = ('tests/test_magi_hg_nl1_zebrafish_dev.py',)
SOURCES = ('experiments/magi_hg_round/nl1_zebrafish_dev.py',
           'experiments/magi_hg_round/nl1_comparison.py',
           'experiments/magi_hg_round/nl1_zebrafish_io.py',
           'experiments/magi_hg_round/nl1_chart.py',
           'experiments/magi_hg_round/nl1_models.py',
           'experiments/magi_hg_round/nl1_generation.py',
           'experiments/magi_hg_round/nl0_residual_diagnostics.py',
           'experiments/magi_hg_round/nl0_zebrafish_diagnostics.py',
           'experiments/magi_hg_round/nl0_zebrafish_io.py',
           'experiments/magi_hg_round/launch_contract.py')
FISH = ('5112020_f0_ok', '5112020_f1_ok')


def code_digests() -> dict[str, str]:
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def runtime_identity() -> dict:
    blas = np.__config__.CONFIG['Build Dependencies']['blas']
    return {'python': platform.python_version(), 'machine': platform.machine(),
            'packages': {p: version(p) for p in ('numpy', 'scipy', 'h5py', 'hdf5plugin', 'pytest', 'torch')},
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
    if (lock['schema'] != 'magi_hg.nl1.zebrafish_dev.execution_lock.v1' or lock['protocol'] != PROTOCOL
            or lock['result_path'] != result_path or lock['code_sha256'] != code_digests()
            or lock['runtime'] != runtime_identity() or lock['lane'] != 'two_fish_nl1_development_only'
            or lock['blind_6'] is not False
            or test_receipt['files'] != list(TESTS) or test_receipt['exit_code'] != 0
            or test_receipt['passed'] < 1 or test_receipt['real_signal_access'] is not False):
        raise DiagnosticError('Missing or mismatched NL1 execution seal or synthetic-test receipt')
    parents = {name: contract.pinned_json(pin) for name, pin in proto['parents'].items()}
    pg1, receipt, nl0 = parents['pg1_protocol'], parents['pg1_panel_receipt'], parents['nl0_result']
    scope = proto['scope']
    if (tuple(x['id'] for x in proto['data']['fish']) != FISH or scope['blind_6'] is not False
            or scope['other_cohorts'] is not False or nl0['status'] != 'complete'
            or receipt['protocol_sha256'] != proto['parents']['pg1_protocol']['sha256']
            or proto['information']['fit_frames'] != pg1['data']['fit_frames']):
        raise DiagnosticError('The allowlist, fit-only panel provenance, or NL0 parent adjudication changed')
    for p, digest in proto['panels']['selector_code_sha256'].items():
        if receipt['source_sha256'].get(p) != digest or sha256((contract.ROOT / p).read_bytes()).hexdigest() != digest:
            raise DiagnosticError('The provenance of the PG1 fit-only ROI selector changed')
    return proto, traces.validate_panels(proto, receipt), sha256(raw).hexdigest(), lock


def assemble_arms(fit: cmp.FishFit, selection: dict) -> tuple[dict, dict]:
    """Return (arm -> model, arm -> resolution evidence) for one fish."""
    arms = {'linear': fit.linear_model}
    resolution = {'linear': {'valid': True, 'kind': 'single_regime'}}
    if fit.smooth is not None:
        arms['smooth_nonlinear'] = fit.smooth
        resolution['smooth_nonlinear'] = {'valid': True, 'kind': 'single_regime',
                                          **cmp.support_report(fit.smooth)}
    else:
        resolution['smooth_nonlinear'] = {'valid': False, 'failure': fit.fit_failures.get('smooth_nonlinear', 'fit failed')}
    for arm in ('switch_mean', 'switch_cov', 'slds', 'rslds'):
        sel = selection[arm]['selected']
        evidence = {'selection': selection[arm]}
        if sel is None:
            resolution[arm] = {'valid': False, 'failure': 'regime-count selection unresolved', **evidence}
            continue
        model = fit.candidates[arm].get(sel)
        if model is None:
            resolution[arm] = {'valid': False, 'failure': fit.fit_failures.get(f'{arm}/K{sel}', 'fit failed'), **evidence}
            continue
        arms[arm] = model
        support = cmp.support_report(model)
        resolution[arm] = {'valid': bool(support['supported']), 'selected_k': int(sel), **support, **evidence,
                           'converged': bool(model.converged), 'iterations': int(model.iterations),
                           'fit_loglik': float(model.loglik)}
        if not support['supported']:
            resolution[arm]['failure'] = 'regime support below 64'
    return arms, resolution


def _execute(proto: dict, panels: dict, output: dict, ledger: list) -> dict:
    root = Path.home() / proto['data']['cache_root_relative_to_home']
    data, info = proto['data'], proto['information']
    gen_origins_abs = cmp.generation_origins(proto)
    calib_origins_rel = (np.arange(*info['calibration_prediction_origins'])
                         - info['calibration_frames'][0])
    score_start = info['score_frames'][0]

    with ExitStack() as stack:
        inputs = [stack.enter_context(traces.admit(root, data, entry, panels[entry['id']], info, ledger))
                  for entry in data['fish']]

        fits, frozen, resolution, failures = {}, {}, {}, {}
        for fish_index, stream in enumerate(inputs):
            fish = stream.fish
            context_fit, probe_fit = stream.read_fit()
            fit = cmp.fit_all(context_fit, probe_fit, proto)
            fits[fish] = fit
            failures[fish] = dict(fit.fit_failures)
            contexts = {phase: stream.read_context(phase) for phase in ('calibration', 'score')}
            calib_latent = fit.chart.latent(contexts['calibration'])
            selection = cmp.select_k(fit, calib_latent, calib_origins_rel, proto)
            arms, res = assemble_arms(fit, selection)
            resolution[fish] = res
            score_latent = fit.chart.latent(contexts['score'])
            frozen[fish] = {}
            for arm in ARM_ORDER:
                if arm not in arms:
                    continue
                model = arms[arm]
                fr = cmp.freeze_arm(model, fit, score_latent, proto, fish_index, ARM_INDEX[arm], gen_origins_abs)
                fr['audit'] = cmp.audit_prefix(model, fit, score_latent, proto, fish_index, ARM_INDEX[arm],
                                               gen_origins_abs, fr)
                frozen[fish][arm] = fr
        ledger.append({'event': 'all_predictions_and_generation_ensembles_frozen',
                       'fish': len(frozen), 'arms': {f: sorted(frozen[f]) for f in frozen}})

        scored = {}
        for stream in inputs:
            fish = stream.fish
            stream.release_targets()
            probe_score = stream.read_probe_phase('score')
            probe_std = fits[fish].chart.probe_scale(probe_score)
            scored[fish] = {}
            for arm in ARM_ORDER:
                if arm not in frozen[fish]:
                    scored[fish][arm] = None
                    continue
                scored[fish][arm] = cmp.score_arm(frozen[fish][arm], fits[fish], probe_std, gen_origins_abs, proto)

        # Per-fish gains and validity for the decision rows.
        per_fish = {}
        for fish in scored:
            linear = scored[fish]['linear']
            per_fish[fish] = {}
            for arm in ARM_ORDER:
                row = scored[fish][arm]
                if row is None:
                    per_fish[fish][arm] = {'valid': False, 'prediction_gain': None, 'generation_gain': None}
                    continue
                lin_lin = linear
                pg = 1.0 - row['prediction']['mse'] / lin_lin['prediction']['mse']
                pe_lin = lin_lin['generation']['conditional']['mean']['path_es']
                pe_arm = row['generation']['conditional']['mean']['path_es']
                gg = 1.0 - pe_arm / pe_lin
                audit_ok = frozen[fish][arm]['audit']['bitwise_causal']
                res = resolution[fish].get(arm, {})
                valid = bool(res.get('valid', True)) and audit_ok
                per_fish[fish][arm] = {'valid': valid, 'prediction_gain': float(pg), 'generation_gain': float(gg)}

        for fish in scored:
            output[fish] = {
                'resolution': resolution[fish],
                'fit_failures': failures[fish],
                'arms': {arm: None if scored[fish][arm] is None else {
                    'scores': scored[fish][arm],
                    'audit': frozen[fish][arm]['audit'],
                    'filter_loglik': float(frozen[fish][arm]['filter_loglik']),
                    'gains': per_fish[fish][arm],
                } for arm in ARM_ORDER},
                'gains': per_fish[fish],
            }
    return cmp.apply_decision(per_fish, proto)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    proto, panels, lock_sha, lock = _load()
    destination = contract.ROOT / proto['artifacts']['future_result']
    ledger, results = [], {}
    archive = {'schema': 'magi_hg.nl1.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
               'parents': proto['parents'], 'execution_lock_sha256': lock_sha,
               'code_sha256': lock['code_sha256'], 'runtime': lock['runtime'],
               'synthetic_verification': lock['synthetic_verification'],
               'started_at_utc': datetime.now(timezone.utc).isoformat(), 'slice_ledger': ledger,
               'scope': 'two_fish_offline_development_replay_only', 'blind_6': False,
               'promotion': 'none', 'fish': results}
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
    print(f"[zebrafish NL1] {archive['status']}: {destination.name}", flush=True)
    if archive['status'] != 'complete':
        print(archive['failure'], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()

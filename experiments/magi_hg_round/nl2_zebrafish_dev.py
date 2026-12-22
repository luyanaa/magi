"""Execute only the sealed, two-fish Palieri development NL2 observation-closure comparison."""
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

import numpy as np

from . import launch_contract as contract
from . import nl1_zebrafish_io as traces
from . import nl2_analysis as ana
from .nl0_residual_diagnostics import DiagnosticError
from .nl1_chart import fit_chart
from .nl2_statespace import kalman_filter, build_m1

PROTOCOL = {'path': 'results/magi_hg/nl2_zebrafish_observation_closure_v1_protocol.json',
            'sha256': 'ac1b890817538d9555d1cb8ec31224bdf4d4a863942289758468384db8b47484',
            'commit': 'ef90965150e8e44700227c1a85cbcd586085fdf2'}
TESTS = ('tests/test_magi_hg_nl2_statespace.py',
         'tests/test_magi_hg_nl2_zebrafish_dev.py')
SOURCES = ('experiments/magi_hg_round/nl2_zebrafish_dev.py',
           'experiments/magi_hg_round/nl2_statespace.py',
           'experiments/magi_hg_round/nl2_analysis.py',
           'experiments/magi_hg_round/nl1_zebrafish_io.py',
           'experiments/magi_hg_round/nl1_chart.py',
           'experiments/magi_hg_round/nl1_models.py',
           'experiments/magi_hg_round/nl0_residual_diagnostics.py',
           'experiments/magi_hg_round/nl0_zebrafish_io.py',
           'experiments/magi_hg_round/nl0_zebrafish_diagnostics.py',
           'experiments/magi_hg_round/launch_contract.py')
FISH = ('5112020_f0_ok', '5112020_f1_ok')
BASE_SEED = 20261209
# Protocol-pinned bootstrap scalars (sealed in the protocol analyses text).
EVAL_BOOT_BLOCK = 64
EVAL_BOOT_RESAMPLES = 512
PB_REPLICATES = 8
PB_BURN_IN = 256


def code_digests() -> dict[str, str]:
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def runtime_identity() -> dict:
    blas = np.__config__.CONFIG['Build Dependencies']['blas']
    return {'python': platform.python_version(), 'numpy': version('numpy'), 'scipy': version('scipy'),
            'platform': platform.platform(), 'machine': platform.machine(),
            'blas': {'name': blas['name'], 'version': blas['version']},
            'threads': {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}}


def _load() -> tuple[dict, dict, str, dict]:
    proto = contract.pinned_json(PROTOCOL)
    result_path = proto['artifacts']['future_result']
    lock_path = contract.ROOT / proto['artifacts']['future_execution_lock']
    raw = lock_path.read_bytes()
    lock = json.loads(raw)
    test_receipt = lock['synthetic_verification']
    if (lock['schema'] != 'magi_hg.nl2.zebrafish_dev.execution_lock.v1' or lock['protocol'] != PROTOCOL
            or lock['result_path'] != result_path or lock['code_sha256'] != code_digests()
            or lock['runtime'] != runtime_identity() or lock['lane'] != 'two_fish_nl2_development_only'
            or lock['blind_6'] is not False
            or test_receipt['files'] != list(TESTS) or test_receipt['exit_code'] != 0
            or test_receipt['passed'] < 1 or test_receipt['real_signal_access'] is not False):
        raise DiagnosticError('Missing or mismatched NL2 execution seal or synthetic-test receipt')
    parents = {name: contract.pinned_json(pin) for name, pin in proto['parents'].items()}
    pg1, receipt, nl0, nl1 = parents['pg1_protocol'], parents['pg1_panel_receipt'], parents['nl0_result'], parents['nl1_result']
    scope = proto['scope']
    if (tuple(x['id'] for x in proto['data']['fish']) != FISH or scope['blind_6'] is not False
            or scope['other_cohorts'] is not False or nl0['status'] != 'complete' or nl1['status'] != 'complete'
            or receipt['protocol_sha256'] != proto['parents']['pg1_protocol']['sha256']
            or proto['information']['fit_frames'] != pg1['data']['fit_frames']):
        raise DiagnosticError('The allowlist, fit-only panel provenance, or parent adjudications changed')
    for p, digest in proto['panels']['selector_code_sha256'].items():
        if receipt['source_sha256'].get(p) != digest or sha256((contract.ROOT / p).read_bytes()).hexdigest() != digest:
            raise DiagnosticError('The provenance of the PG1 fit-only ROI selector changed')
    return proto, traces.validate_panels(proto, receipt), sha256(raw).hexdigest(), lock


def boundary_flags(params: dict, floor: float, rho_cap: float) -> dict:
    flags = {}
    if 'rho' in params:
        flags['rho_at_cap'] = bool(abs(abs(float(params['rho'])) - rho_cap) < 1e-12)
    for key in ('Q', 'Qs', 'Qw', 'R'):
        if key in params:
            eig = np.linalg.eigvalsh(params[key])
            flags[f'{key}_at_floor'] = bool(eig.min() <= floor * 1.001)
    return flags


def noise_floor_ratio(fit: ana.ArmFit, latent_fit: np.ndarray, floor: float) -> np.ndarray:
    """Mean diag of m1 innovation covariance over diag of the m0 residual covariance, fit phase."""
    filt = kalman_filter(latent_fit, build_m1(fit.m1, floor))
    d = latent_fit.shape[1]
    innov = filt.pred_cov[:, :d, :d] + fit.m1['R'][None, :, :]
    mean_diag = innov.reshape(len(innov), -1)[:, [i * (d + 1) for i in range(d)]].mean(axis=0)
    return mean_diag / np.diag(fit.m0['Q'])


def all_pairwise() -> list[tuple[str, str]]:
    return [(a, b) for a in ana.ARMS for b in ana.ARMS if a != b]


def correct_in_world(true_arm: str, margins: dict, threshold: float) -> bool:
    if true_arm == 'm0':
        return margins['m1_over_m0'] < threshold and margins['m2_over_m0'] < threshold
    if true_arm == 'm1':
        return margins['m1_over_m0'] >= threshold
    return margins['m2_over_m0'] >= threshold


def audit_causality(fit: 'ana.ArmFit', latent_score: np.ndarray, floor: float, cuts: list) -> dict:
    """Bitwise prefix-causality audit over per-frame predictive NLL values."""
    full = ana.phase_frame_nll(fit, latent_score, floor)
    rows = []
    for cut in cuts:
        if cut >= len(latent_score):
            continue
        sub = ana.phase_frame_nll(fit, latent_score[:cut], floor)
        compared, ok = 0, True
        for arm in ana.ARMS:
            valid = len(sub[arm])
            if valid <= 0:
                continue
            compared += valid
            if not np.array_equal(full[arm][:valid], sub[arm][:valid]):
                ok = False
        rows.append({'cut': int(cut), 'frames_compared': compared, 'bitwise': bool(ok)})
    passed = len(rows) == len(cuts) and all(r['bitwise'] and r['frames_compared'] > 0 for r in rows)
    return {'cuts': rows, 'bitwise_causal': bool(passed)}


def _execute(proto: dict, panels: dict, output: dict, ledger: list) -> dict:
    root = Path.home() / proto['data']['cache_root_relative_to_home']
    data, info = proto['data'], proto['information']
    floor = proto['estimation']['em']['eigenvalue_floor']
    rho_cap = 0.995  # protocol-sealed rho bound in (-0.995, 0.995)
    threshold = proto['decision']['thresholds']['min_nll_margin_nats_per_dim']
    burn = PB_BURN_IN
    n_fit = info['fit_frames'][1] - info['fit_frames'][0]
    score_len = info['score_frames'][1] - info['score_frames'][0]
    score_origins_rel = ana.scored_origins_rel(proto, 'score')
    calib_origins_rel = ana.scored_origins_rel(proto, 'calibration')
    # NL1 unshifted origins for probe-MSE analyses
    nl1_score_origins_rel = np.arange(*info['score_prediction_origins']) - info['score_frames'][0]

    with ExitStack() as stack:
        inputs = [stack.enter_context(traces.admit(root, data, entry, panels[entry['id']], info, ledger))
                  for entry in data['fish']]

        per_fish = {}
        bootstrap_jobs = []
        for fish_index, stream in enumerate(inputs):
            fish = stream.fish
            context_fit, probe_fit = stream.read_fit()
            chart = fit_chart(context_fit, probe_fit, proto)
            latent_fit = chart.latent(context_fit)
            fits = ana.fit_all_arms(latent_fit, proto)
            contexts = {phase: stream.read_context(phase) for phase in ('calibration', 'score')}
            latent = {phase: chart.latent(contexts[phase]) for phase in ('calibration', 'score')}

            nll = {phase: ana.phase_frame_nll(fits, latent[phase], floor) for phase in ('calibration', 'score')}
            score_eval = ana.evaluate_margins(fits, nll['score'], score_origins_rel, latent['score'].shape[1])
            calib_eval = ana.evaluate_margins(fits, nll['calibration'], calib_origins_rel, latent['calibration'].shape[1])
            halves = {}
            d = latent['score'].shape[1]
            abs_shifted = score_origins_rel + info['score_frames'][0]
            for hname, (ha, hb) in zip(('first', 'second'), info['score_origin_halves']):
                sel = (abs_shifted >= ha) & (abs_shifted < hb)
                half_rows = {arm: score_eval['per_frame'][arm][sel] for arm in ana.ARMS}
                halves[hname] = {'interval': [ha, hb], 'frames': int(sel.sum()),
                                 'mean_nll_per_dim': {arm: float(v.mean() / d) for arm, v in half_rows.items()}}

            signature = ana.residual_signature(latent['score'], fits.m0)
            rng_sig = np.random.default_rng(np.random.SeedSequence([BASE_SEED, fish_index, 77]))
            implied = ana.implied_residual_signature(fits, proto, rng_sig)

            # evaluation-noise bootstrap, pre-release (context only)
            eval_seed = np.random.SeedSequence([BASE_SEED, fish_index, 100 + 0])
            boot_eval = ana.evaluation_bootstrap(score_eval['per_frame'], all_pairwise(), EVAL_BOOT_BLOCK, EVAL_BOOT_RESAMPLES, eval_seed,
                                                 latent['score'].shape[1])

            causality = audit_causality(fits, latent['score'], floor,
                                        proto['execution_preflight']['prefix_cuts_relative_to_calibration_or_score'])
            flags = {arm: boundary_flags(getattr(fits, arm), floor, rho_cap) for arm in ('m1', 'm2', 'm3')}
            for arm in ('m1', 'm2', 'm3'):
                ev = fits.em_meta.get(arm, {}).get('boundary_events', ())
                if ev:
                    flags[arm]['em_boundary_events'] = list(ev)
            flags['m0'] = {'spectral_capped': bool(fits.m0['spectral_capped'])}
            flags['m0h'] = {'spectral_capped': bool(fits.m0h['spectral_capped'])}

            per_fish[fish] = {
                'chart': chart, 'fits': fits, 'latent_fit': latent_fit, 'contexts': contexts,
                'context_fit': context_fit,
                'probe_fit': probe_fit, 'latent_score': latent['score'], 'stream': stream,
                'result': {
                    'causality_audit': causality,
                    'fit_loglik': fits.em_meta,
                    'boundary_flags': flags,
                    'noise_floor_ratio': noise_floor_ratio(fits, latent_fit, floor).tolist(),
                    'calibration': {'mean_nll_per_dim': calib_eval['mean_nll_per_dim'],
                                    'margins': calib_eval['margins'], 'frame_count': calib_eval['frame_count']},
                    'score': {'mean_nll_per_dim': score_eval['mean_nll_per_dim'],
                              'margins': score_eval['margins'], 'frame_count': score_eval['frame_count'],
                              'halves': halves},
                    'evaluation_bootstrap': {k: {kk: vv for kk, vv in v.items() if kk != 'resamples'}
                                             for k, v in boot_eval.items()},
                    'residual_signature': {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                           for k, v in signature.items() if k != 'residual'},
                    'implied_signature': {a: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                              for k, v in row.items()} for a, row in implied.items()},
                },
            }
            bootstrap_jobs.append((fish_index, fish, fits))
        ledger.append({'event': 'all_causal_scores_and_evaluation_bootstrap_frozen',
                       'fish': len(per_fish)})

        # estimation-noise parametric bootstrap (fit artifacts only, pre-release)
        true_arms = ('m0', 'm1', 'm2')
        pb = {}
        for fish_index, fish, fits in bootstrap_jobs:
            pb[fish] = {}
            for true_index, true_arm in enumerate(true_arms):
                params = getattr(fits, true_arm)
                sim = ana.SIMULATORS[true_arm]
                rows = []
                for replicate in range(PB_REPLICATES):
                    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, fish_index, true_index, replicate]))
                    x_fit = sim(params, n_fit, burn, rng)
                    x_score = sim(params, score_len, burn, rng)
                    m0r, p1r, p2r, _meta = ana.fit_m012_replicate(x_fit, proto)
                    rel = score_origins_rel  # replicate score series has the same length as the real score phase
                    margins = ana.replicate_margins(m0r, p1r, p2r, x_score, rel, floor)
                    rows.append({'replicate': replicate, 'margins': margins,
                                 'correct': correct_in_world(true_arm, margins, threshold)})
                frac = float(np.mean([r['correct'] for r in rows]))
                pb[fish][true_arm] = {'correct_fraction': frac, 'replicates': rows}
        ledger.append({'event': 'parametric_bootstrap_complete'})

        # probe-based analyses after release
        for fish_index, stream in enumerate(inputs):
            fish = stream.fish
            entry = per_fish[fish]
            stream.release_targets()
            probe_score = stream.read_probe_phase('score')
            probe_fit_std = entry['chart'].probe_scale(entry['probe_fit'])
            probe_score_std = entry['chart'].probe_scale(probe_score)
            readout = ana.readout_nonlinearity(entry['chart'], entry['latent_fit'], probe_fit_std,
                                               entry['latent_score'], probe_score_std, proto)
            chartdim = ana.chart_dimension_analysis(entry['context_fit'],
                                                    entry['probe_fit'], entry['contexts']['score'], probe_score,
                                                    nl1_score_origins_rel, proto)
            entry['result']['readout_nonlinearity'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                       for k, v in readout.items()}
            entry['result']['chart_dimension'] = {k: (v if not isinstance(v, dict) else {'mse': v['mse']})
                                                  for k, v in chartdim.items() if not hasattr(v, 'latent')}
            output[fish] = entry['result']
            output[fish]['parametric_bootstrap'] = pb[fish]

    return apply_decision(output, proto)


def apply_decision(output: dict, proto: dict) -> dict:
    th = proto['decision']['thresholds']
    t_nll = th['min_nll_margin_nats_per_dim']
    fish_rows = {}
    for fish, row in output.items():
        m = row['score']['margins']
        r1 = m['m1_over_m0'] >= t_nll and m['m1_over_m2'] >= t_nll
        r2 = m['m2_over_m0'] >= t_nll and m['m2_over_m1'] >= t_nll
        r3 = (m['m3_over_m0'] >= t_nll and m['m3_over_m1'] >= t_nll and m['m3_over_m2'] >= t_nll)
        noise_any = max(m['m1_over_m0'], m['m2_over_m0'], m['m3_over_m0']) >= t_nll
        r4 = (not noise_any) and m['m0h_over_m0'] < t_nll
        noise_beats_m0h = max(m['m1_over_m0h'], m['m2_over_m0h'], m['m3_over_m0h']) >= t_nll
        r5 = m['m0h_over_m0'] >= t_nll and not noise_beats_m0h
        quad_gain = row['readout_nonlinearity']['gain']
        r6 = quad_gain >= th['min_readout_nonlinearity_gain'] or row['chart_dimension']['strictly_decreasing']
        fish_rows[fish] = {'row1_white_measurement_noise': r1, 'row2_colored_process_noise': r2,
                           'row3_joint_noise': r3, 'row4_no_noise_structure': r4,
                           'row5_generic_memory': r5, 'row6_observation_insufficient': bool(r6),
                           '_margins': m, '_quadratic_gain': quad_gain}
    # rows require both fish
    both = {}
    for key in ('row1_white_measurement_noise', 'row2_colored_process_noise', 'row3_joint_noise',
                'row4_no_noise_structure', 'row5_generic_memory', 'row6_observation_insufficient'):
        both[key] = all(fish_rows[f][key] for f in fish_rows)
    # row 7: minimum over true arms of fish-aggregated correct fraction
    pooled = {}
    for true_arm in ('m0', 'm1', 'm2'):
        allrep = [r for f in output for r in output[f]['parametric_bootstrap'][true_arm]['replicates']]
        pooled[true_arm] = float(np.mean([r['correct'] for r in allrep]))
    row7 = min(pooled.values()) < th['bootstrap_support_fraction']
    both['row7_support_insufficient'] = row7
    return {'per_fish_rows': fish_rows, 'rows_requiring_both_fish': both,
            'pooled_correct_fractions': pooled, 'row7_support_insufficient': row7,
            'thresholds': th}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    proto, panels, lock_sha, lock = _load()
    destination = contract.ROOT / proto['artifacts']['future_result']
    ledger, results = [], {}
    archive = {'schema': 'magi_hg.nl2.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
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
    print(f"[zebrafish NL2] {archive['status']}: {destination.name}", flush=True)
    if archive['status'] != 'complete':
        print(archive['failure'], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()

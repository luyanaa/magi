"""Execute only the sealed, two-fish Palieri development NL3 generation validation."""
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
import re
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist, pdist

from . import launch_contract as contract
from . import nl1_zebrafish_io as traces
from . import nl2_analysis as nl2
from . import nl3_analysis as ana3
from . import nl3_generation as gen3
from . import nl3_statespace as n3
from .nl0_residual_diagnostics import DiagnosticError
from .nl1_chart import fit_chart
from .nl2_statespace import augmented_system, build_m1, kalman_filter

PROTOCOL = {'path': 'results/magi_hg/nl3_zebrafish_generation_v1_protocol.json',
            'sha256': '2d4b9719933888ef0c227e4c48e964bb2bbce12b24b7106cac05631434860727',
            'commit': 'pending-execution-lock'}
TESTS = ('tests/test_magi_hg_nl3_statespace.py',
         'tests/test_magi_hg_nl3_generation.py',
         'tests/test_magi_hg_nl3_zebrafish_dev.py')
SOURCES = ('experiments/magi_hg_round/nl3_zebrafish_dev.py',
           'experiments/magi_hg_round/nl3_statespace.py',
           'experiments/magi_hg_round/nl3_analysis.py',
           'experiments/magi_hg_round/nl3_generation.py',
           'experiments/magi_hg_round/nl2_statespace.py',
           'experiments/magi_hg_round/nl2_analysis.py',
           'experiments/magi_hg_round/nl1_generation.py',
           'experiments/magi_hg_round/nl1_zebrafish_io.py',
           'experiments/magi_hg_round/nl1_chart.py',
           'experiments/magi_hg_round/nl1_models.py',
           'experiments/magi_hg_round/nl0_residual_diagnostics.py',
           'experiments/magi_hg_round/nl0_zebrafish_io.py',
           'experiments/magi_hg_round/nl0_zebrafish_diagnostics.py',
           'experiments/magi_hg_round/launch_contract.py')
FISH = ('5112020_f0_ok', '5112020_f1_ok')
BASE_SEED = 20261210
EVAL_BOOT_BLOCK = 64
EVAL_BOOT_RESAMPLES = 512
PB_REPLICATES = 6
PB_BURN_IN = 256
PB_EM_MAX_ITER = 100
PB_DRAWS = 8
PB_WINDOWS = 4
RHO_CAP = 0.995
HORIZONS = (2, 4, 8, 16)
GATED_HORIZONS = (4, 8, 16)
RECOVERY_FRAMES = 8
GENERATION_METRICS = ('psd_tv', 'acf', 'spatial_cov')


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
    if (lock['schema'] != 'magi_hg.nl3.zebrafish_dev.execution_lock.v1' or lock['protocol'] != PROTOCOL
            or lock['result_path'] != result_path or lock['code_sha256'] != code_digests()
            or lock['runtime'] != runtime_identity() or lock['lane'] != 'two_fish_nl3_development_only'
            or lock['blind_6'] is not False
            or test_receipt['files'] != list(TESTS) or test_receipt['exit_code'] != 0
            or test_receipt['passed'] < 1 or test_receipt['real_signal_access'] is not False):
        raise DiagnosticError('Missing or mismatched NL3 execution seal or synthetic-test receipt')
    parents = {name: contract.pinned_json(pin) for name, pin in proto['parents'].items()}
    pg1, receipt = parents['pg1_protocol'], parents['pg1_panel_receipt']
    nl1, nl2_result = parents['nl1_result'], parents['nl2_result']
    if (tuple(x['id'] for x in proto['data']['fish']) != FISH or proto['blind_6'] is not False
            or nl1['status'] != 'complete' or nl2_result['status'] != 'complete'
            or receipt['protocol_sha256'] != proto['parents']['pg1_protocol']['sha256']
            or proto['information']['fit_frames'] != pg1['data']['fit_frames']
            or int(proto['base_seed']) != BASE_SEED):
        raise DiagnosticError('The allowlist, fit-only panel provenance, or parent adjudications changed')
    for p, digest in proto['panels']['selector_code_sha256'].items():
        if receipt['source_sha256'].get(p) != digest or sha256((contract.ROOT / p).read_bytes()).hexdigest() != digest:
            raise DiagnosticError('The provenance of the PG1 fit-only ROI selector changed')
    boot = proto['evaluation']['evaluation_bootstrap']
    if (tuple(proto['arms']['order']) != ana3.ARMS or list(TESTS) != proto['execution_preflight']['synthetic_tests']
            or boot['block_frames'] != EVAL_BOOT_BLOCK or boot['resamples'] != EVAL_BOOT_RESAMPLES
            or int(proto['parametric_bootstrap']['replicates_per_world']) != PB_REPLICATES
            or tuple(int(h) for h in proto['information']['descriptive_horizons_frames']) != HORIZONS
            or int(proto['information']['primary_horizon_frames']) != 1):
        raise DiagnosticError('The sealed arm, horizon, bootstrap, or preflight configuration changed')
    return proto, traces.validate_panels(proto, receipt), sha256(raw).hexdigest(), lock


def boundary_flags(fits: ana3.ArmFit3, floor: float) -> dict:
    flags = {}
    for arm in ('m1', 'm2', 'm3'):
        params = getattr(fits, arm)
        row = {}
        if 'rho' in params:
            row['rho_at_cap'] = bool(abs(abs(float(params['rho'])) - RHO_CAP) < 1e-12)
        for key in ('Q', 'Qs', 'Qw', 'R'):
            if key in params:
                eig = np.linalg.eigvalsh(params[key])
                row[f'{key}_at_floor'] = bool(eig.min() <= floor * 1.001)
        events = fits.em_meta.get(arm, {}).get('boundary_events', ())
        if events:
            row['em_boundary_events'] = list(events)
        flags[arm] = row
    flags['m0'] = {'radius_before_rescale': float(fits.m0['radius_before_rescale']),
                   'radius_rescaled': bool(fits.m0['radius_rescaled'])}
    flags['m0h'] = {'radius_before_rescale': float(fits.m0h['radius_before_rescale']),
                    'radius_rescaled': bool(fits.m0h['radius_rescaled'])}
    flags['sp'] = {'phi_at_cap': bool(np.max(fits.sp['phi']) >= n3.SP_PHI_CAP - 1e-12),
                   'phi': fits.sp['phi'].tolist(),
                   'phi_uncapped': fits.sp['phi_uncapped'].tolist()}
    return flags


def all_pairwise() -> list[tuple[str, str]]:
    return [(a, b) for a in ana3.ARMS for b in ana3.ARMS if a != b]


def audit_causality(full: dict[str, np.ndarray], fits: ana3.ArmFit3, latent_score: np.ndarray,
                    floor: float, cuts: list[int], m3_full) -> dict:
    """Bitwise prefix-causality audit: frame NLL of all arms plus m3 filter moments."""
    model = ana3.predictive_model(fits, 'm3', floor)
    rows = []
    for cut in cuts:
        if cut >= len(latent_score):
            continue
        sub = ana3.phase_frame_nll(fits, latent_score[:cut], floor)
        sub_filt = kalman_filter(latent_score[:cut], model)
        compared = 0
        nll_ok = True
        for arm in ana3.ARMS:
            valid = len(sub[arm])
            if valid <= 0:
                continue
            compared += valid
            if not np.array_equal(full[arm][:valid], sub[arm][:valid]):
                nll_ok = False
        filter_ok = (np.array_equal(m3_full.filt_mean[:cut], sub_filt.filt_mean)
                     and np.array_equal(m3_full.filt_cov[:cut], sub_filt.filt_cov))
        row = {'cut': int(cut), 'frames_compared': compared, 'frame_nll_bitwise': bool(nll_ok),
               'm3_filter_bitwise': bool(filter_ok), 'bitwise': bool(nll_ok and filter_ok)}
        rows.append(row)
        if not row['bitwise']:
            raise DiagnosticError(f'Bitwise prefix causality failed at score cut {cut}')
    if len(rows) != len(cuts):
        raise DiagnosticError('Prefix causality cuts escape the score phase')
    return {'cuts': rows, 'bitwise_causal': True}


def _plain(value):
    """Recursively convert numpy payloads into deterministic JSON primitives."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _linspace_rule(text: str) -> tuple[int, int, int]:
    """Read the sealed np.linspace(lo, hi, count) origin rule."""
    match = re.search(r'linspace\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', text)
    if match is None:
        raise DiagnosticError('Unparseable evenly-spaced origin rule')
    return tuple(int(v) for v in match.groups())


def downstream_scores(fit: ana3.ArmFit3, x_score: np.ndarray, origins_rel: np.ndarray,
                      floor: float) -> dict:
    """One-step NLL and pairwise margins for one replicate score segment."""
    nll = {arm: ana3.frame_nll(fit, arm, x_score, floor) for arm in ana3.ARMS}
    evaluation = ana3.evaluate_margins(nll, origins_rel, x_score.shape[1])
    return evaluation


def refit_replicate(x_fit: np.ndarray, proto: dict, emcfg: dict) -> ana3.ArmFit3:
    """Refit every arm on a replicate fit segment with the reduced EM budget."""
    floor = emcfg['eigenvalue_floor']
    ridge = proto['chart']['ridge_relative']
    m0 = n3.fit_m0_nl3(x_fit, ridge, floor)
    m0h = n3.fit_m0h_nl3(x_fit, ridge, floor)
    sp = n3.fit_sp(x_fit, floor)
    p1, meta1 = nl2.fit_m1_protocol(x_fit, emcfg, floor)
    p2, meta2 = nl2.fit_m2_protocol(x_fit, emcfg, floor)
    ll1 = kalman_filter(x_fit, build_m1(p1, floor)).loglik
    ll2 = kalman_filter(x_fit, augmented_system(p2, floor)).loglik
    p3, meta3 = nl2.fit_m3_protocol(x_fit, p1, p2, ll1, ll2, emcfg, floor)
    meta = {'m1': meta1, 'm2': {**meta2, 'fit_loglik': ll2},
            'm3': {**meta3, 'fit_loglik': None}, 'm1_fit_loglik': ll1}
    meta['m3']['fit_loglik'] = kalman_filter(x_fit, augmented_system(p3, floor)).loglik
    return ana3.ArmFit3(m0, m0h, p1, p2, p3, sp, meta)


def replicate_conditional(fit: ana3.ArmFit3, x_score: np.ndarray, proto: dict, fish_index: int,
                          world_index: int, replicate: int) -> dict:
    """Reduced conditional path_es per arm in chart space, replicate truth window.

    The replicate worlds have no probe truth, so the comparison is performed in
    the frozen chart space against the replicate realization itself; the PG2
    metrics are space-agnostic (time x channels).  Protocol pins the simulation
    stream; the reduced generation stream is namespaced deterministically.
    """
    cfg = proto['evaluation']['conditional_generation']
    frames = cfg['frames']
    score_start = proto['information']['score_frames'][0]
    origins = gen3.generation_origins(proto)
    picks = np.linspace(0, len(origins) - 1, PB_WINDOWS, dtype=int)
    rel_origins = [int(origins[i]) - score_start for i in picks]
    floor = proto['estimation']['em']['eigenvalue_floor']
    models = {arm: ana3.predictive_model(fit, arm, floor) for arm in ana3.STATE_SPACE}
    filts = {arm: kalman_filter(x_score, models[arm]) for arm in ana3.STATE_SPACE}
    out = {}
    for arm in ana3.STATE_SPACE:
        values = []
        for origin in rel_origins:
            rng = np.random.default_rng(np.random.SeedSequence(
                [BASE_SEED, fish_index, 200 + world_index, replicate, ana3.ARMS.index(arm), origin]))
            paths = n3.conditional_rollout_state_space(filts[arm].filt_mean[origin],
                                                       filts[arm].filt_cov[origin], models[arm],
                                                       frames, PB_DRAWS, rng)
            truth = x_score[origin + 1: origin + 1 + frames]
            # Space-agnostic path_es energy score in the 8-dim chart space: the
            # full PG2 score() computes channel statistics pinned to a 16-channel
            # probe prefix and cannot ingest latent paths; path_es itself depends
            # only on the flattened time x channel geometry, so it is evaluated
            # directly with the identical formula.
            flat = paths.reshape(len(paths), -1)
            values.append(float((cdist(flat, truth.reshape(1, -1)).mean()
                                 - 0.5 * pdist(flat).mean()) / np.sqrt(truth.size)))
        out[arm] = float(np.mean(values))
    return out


def relative_margin_bootstrap(arm_es: np.ndarray, reference_es: np.ndarray, block: int,
                              n_boot: int, seed: np.random.SeedSequence) -> dict:
    """Paired circular-block bootstrap of the per-window relative reduction."""
    rel = (reference_es - arm_es) / reference_es
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for rep in range(n_boot):
        idx = nl2.circular_block_indices(len(rel), block, rng)
        vals[rep] = float(rel[idx].mean())
    return {'mean': float(rel.mean()), 'percentile_2_5': float(np.percentile(vals, 2.5)),
            'percentile_50': float(np.percentile(vals, 50)),
            'percentile_97_5': float(np.percentile(vals, 97.5)), 'windows': int(len(rel))}


def nl2_cross_check(fish: str, score_margins: dict, archive: dict) -> dict:
    """Verify m3-over-m1/m3-over-m2 bitwise equality with the NL2 archive."""
    try:
        legacy = archive['fish'][fish]['score']['margins']
    except (KeyError, TypeError):
        raise DiagnosticError(f'{fish}: NL2 archive lacks score margins') from None
    out = {}
    for key in ('m3_over_m1', 'm3_over_m2'):
        if key not in legacy:
            raise DiagnosticError(f'{fish}: NL2 archive lacks {key}')
        current, archived = float(score_margins[key]), float(legacy[key])
        equal = bool(current == archived)
        if not equal:
            raise DiagnosticError(f'{fish}: NL2 cross-check mismatch on {key} before release')
        out[key] = {'nl3': current, 'nl2': archived, 'bitwise_equal': equal}
    return out


def assimilation_block(fit: ana3.ArmFit3, chart, filts: dict, models: dict, latent_score: np.ndarray,
                       probe_score_std: np.ndarray, proto: dict, base: int, fish_index: int) -> dict:
    score_start = proto['information']['score_frames'][0]
    cfg = proto['evaluation']['assimilation']
    window = int(cfg['window_frames'])
    lo, hi, count = _linspace_rule(cfg['origins_rule'])
    origins = gen3.evenly_spaced_origins(lo, hi, count)
    n_probes = probe_score_std.shape[1]
    even, odd = np.arange(0, n_probes, 2), np.arange(1, n_probes, 2)
    M, beta = gen3.probe_observation_operator(chart)
    obs_var = chart.observation_sd ** 2
    floor = proto['estimation']['em']['eigenvalue_floor']
    squared, rmse = {}, {}
    mean_nis = {}
    for arm in ana3.ARMS:
        sq = np.empty(len(origins))
        nis = np.empty(len(origins))
        for i, origin_abs in enumerate(origins):
            t = int(origin_abs) - score_start
            prediction, nis_probe = gen3.assimilate_window(
                fit, arm, filts, models, latent_score, probe_score_std, M, beta, obs_var, even,
                t, window, floor)
            target = probe_score_std[t + window]
            diff = prediction[odd] - target[odd]
            sq[i] = float(np.mean(diff * diff))
            nis[i] = np.nan if nis_probe is None else float(nis_probe)
        squared[arm] = sq
        rmse[arm] = np.sqrt(sq)
        if arm in ana3.STATE_SPACE:
            mean_nis[arm] = float(np.mean(nis) / (window * len(even)))
    origin_values = [int(o) - score_start for o in origins]
    margins = {}
    for a in ana3.ARMS:
        for b in ana3.ARMS:
            if a != b:
                margins[f'{a}_over_{b}'] = float((rmse[b] - rmse[a]).mean())
    rng = np.random.default_rng(np.random.SeedSequence([base, fish_index, 104]))
    boot = ana3.ratio_bootstrap_series(squared['m3'], squared['m0'], 8,
                                       EVAL_BOOT_RESAMPLES, rng)
    return {'origins': [int(o) for o in origins],
            'origin_rel': origin_values,
            'window_frames': window,
            'revealed_channels': len(even),
            'per_origin_sqerr': {arm: squared[arm].tolist() for arm in ana3.ARMS},
            'per_origin_rmse': {arm: rmse[arm].tolist() for arm in ana3.ARMS},
            'mean_rmse': {arm: float(rmse[arm].mean()) for arm in ana3.ARMS},
            'rmse_margins': margins,
            'mean_nis_normalized': mean_nis,
            'ratio_bootstrap_m3_over_m0': boot}


def black_window_block(fit: ana3.ArmFit3, filts: dict, models: dict, latent_score: np.ndarray,
                       proto: dict, base: int, fish_index: int) -> dict:
    score_start = proto['information']['score_frames'][0]
    cfg = proto['evaluation']['black_window']
    lo, hi, count = _linspace_rule(cfg['origins_rule'])
    origins = gen3.evenly_spaced_origins(lo, hi, count)
    lengths = [int(v) for v in cfg['lengths_frames']]
    out = {}
    for length in lengths:
        arms = {}
        for arm in ana3.ARMS:
            sync, recovery, post = [], [], []
            for origin_abs in origins:
                t = int(origin_abs) - score_start
                if arm in ana3.STATE_SPACE:
                    row = gen3.black_window_state_space(filts[arm], models[arm], latent_score, t,
                                                        length, RECOVERY_FRAMES)
                    recovery.append(int(row['recovery_time']))
                    post.append(row['post_error'].tolist())
                else:
                    row = gen3.black_window_exact_state(fit, arm, latent_score, t, length)
                sync.append(float(row['sync_loss']))
            entry = {'mean_sync_loss': float(np.mean(sync)),
                     'per_origin_sync_loss': [float(v) for v in sync]}
            if arm in ana3.STATE_SPACE:
                entry['mean_recovery_time'] = float(np.mean(recovery))
                entry['per_origin_recovery_time'] = [int(v) for v in recovery]
                entry['per_origin_post_error'] = post
            arms[arm] = entry
        out[str(length)] = {'origins': [int(o) for o in origins], 'arms': arms}
    rng = np.random.default_rng(np.random.SeedSequence([base, fish_index, 105]))
    boot = ana3.ratio_bootstrap_series(
        np.array(out['32']['arms']['m3']['per_origin_sync_loss']),
        np.array(out['32']['arms']['m1']['per_origin_sync_loss']), 4,
        EVAL_BOOT_RESAMPLES, rng)
    out['32']['ratio_bootstrap_m3_over_m1'] = boot
    return out


def _execute(proto: dict, panels: dict, output: dict, ledger: list) -> dict:
    root = Path.home() / proto['data']['cache_root_relative_to_home']
    data, info = proto['data'], proto['information']
    floor = proto['estimation']['em']['eigenvalue_floor']
    base = int(proto['base_seed'])
    d = int(proto['chart']['latent_dimension'])
    n_fit = info['fit_frames'][1] - info['fit_frames'][0]
    score_len = info['score_frames'][1] - info['score_frames'][0]
    score_start = info['score_frames'][0]
    score_origins_rel = ana3.scored_origins_rel(proto, 'score')
    calib_origins_rel = ana3.scored_origins_rel(proto, 'calibration')
    ms_origins_rel = ana3.multistep_origins_rel(proto)
    gen_origins_abs = gen3.generation_origins(proto)
    horizons = tuple(int(h) for h in info['descriptive_horizons_frames'])
    pb_replicates = int(proto['parametric_bootstrap']['replicates_per_world'])
    nl2_archive = contract.pinned_json(proto['parents']['nl2_result'])
    if nl2_archive['status'] != 'complete':
        raise DiagnosticError('NL2 parent result is not complete; cross-check impossible')
    pb_worlds = tuple(proto['parametric_bootstrap']['worlds'])
    emcfg_pb = {**proto['estimation']['em'], 'max_iterations': PB_EM_MAX_ITER}

    with ExitStack() as stack:
        inputs = [stack.enter_context(traces.admit(root, data, entry, panels[entry['id']], info, ledger))
                  for entry in data['fish']]

        per_fish = {}
        for fish_index, stream in enumerate(inputs):
            fish = stream.fish
            context_fit, probe_fit = stream.read_fit()
            chart = fit_chart(context_fit, probe_fit, proto)
            latent_fit = chart.latent(context_fit)
            fits = ana3.fit_all_arms(latent_fit, proto)
            contexts = {phase: stream.read_context(phase) for phase in ('calibration', 'score')}
            latent = {phase: chart.latent(contexts[phase]) for phase in contexts}

            nll = {phase: ana3.phase_frame_nll(fits, latent[phase], floor) for phase in contexts}
            score_eval = ana3.evaluate_margins(nll['score'], score_origins_rel, d)
            calib_eval = ana3.evaluate_margins(nll['calibration'], calib_origins_rel, d)
            cross_check = nl2_cross_check(fish, score_eval['margins'], nl2_archive)

            innovation = ana3.innovation_stats(fits, latent['score'], floor)
            for arm in ana3.ARMS:
                innovation[arm]['nis_mean_raw'] = innovation[arm]['nis_mean'] * d
            multistep = ana3.multistep_evaluate(fits, latent['score'], ms_origins_rel, list(horizons), floor)

            models = {arm: ana3.predictive_model(fits, arm, floor) for arm in ana3.STATE_SPACE}
            filts = {phase: {arm: kalman_filter(latent[phase], models[arm]) for arm in ana3.STATE_SPACE}
                     for phase in contexts}

            frozen_conditional = gen3.freeze_conditional(fits, chart, filts['score'], latent['score'],
                                                          gen_origins_abs, proto, fish_index)
            frozen_stationary = gen3.freeze_stationary(fits, chart, proto, fish_index)

            causality = audit_causality(nll['score'], fits, latent['score'], floor,
                                        list(proto['execution_preflight']['prefix_cuts_relative_to_score']),
                                        filts['score']['m3'])

            boot100 = ana3.evaluation_bootstrap_series(
                score_eval['per_frame'], all_pairwise(), EVAL_BOOT_BLOCK, EVAL_BOOT_RESAMPLES,
                np.random.SeedSequence([base, fish_index, 100]), d)
            rng101 = np.random.default_rng(np.random.SeedSequence([base, fish_index, 101]))
            boot101 = {}
            for horizon in horizons:
                series = {arm: multistep['arms'][arm]['per_origin_nll'][str(horizon)] for arm in ana3.ARMS}
                boot101[str(horizon)] = ana3.evaluation_bootstrap_series(
                    series, [('m3', 'm1'), ('m3', 'm0')], EVAL_BOOT_BLOCK, EVAL_BOOT_RESAMPLES,
                    rng101, d)

            halves = {}
            abs_shifted = score_origins_rel + score_start
            for name, (lo, hi) in zip(('first', 'second'), info['score_origin_halves']):
                sel = (abs_shifted >= lo) & (abs_shifted < hi)
                halves[name] = {'interval': [lo, hi], 'frames': int(sel.sum()),
                                'mean_nll_per_dim': {arm: float(score_eval['per_frame'][arm][sel].mean() / d)
                                                     for arm in ana3.ARMS}}

            per_fish[fish] = {
                'chart': chart, 'fits': fits,
                'latent_score': latent['score'], 'filts': filts,
                'models': models, 'frozen_conditional': frozen_conditional,
                'frozen_stationary': frozen_stationary, 'stream': stream,
                'result': {
                    'latent_dimension': d,
                    'causality_audit': causality,
                    'fit_loglik': fits.em_meta,
                    'boundary_flags': boundary_flags(fits, floor),
                    'calibration': {'frame_count': calib_eval['frame_count'],
                                    'mean_nll_per_dim': calib_eval['mean_nll_per_dim'],
                                    'margins': calib_eval['margins']},
                    'score': {'frame_count': score_eval['frame_count'],
                              'mean_nll_per_dim': score_eval['mean_nll_per_dim'],
                              'margins': score_eval['margins'], 'halves': halves},
                    'nl2_cross_check': cross_check,
                    'innovation': innovation,
                    'multistep': {
                        'origins_count': multistep['origins_count'],
                        'horizons': list(horizons),
                        'nll_per_dim_mean': {arm: multistep['arms'][arm]['nll_per_dim_mean']
                                             for arm in ana3.ARMS},
                        'rmse_mean': {arm: multistep['arms'][arm]['rmse_mean'] for arm in ana3.ARMS},
                        'margins': multistep['margins'],
                        'per_origin_nll': {arm: multistep['arms'][arm]['per_origin_nll']
                                           for arm in ana3.ARMS},
                    },
                    'evaluation_bootstrap': {'100': boot100, '101': boot101},
                },
            }

        # Parametric bootstrap: true worlds m1 and m3, reduced EM and generation budgets.
        for fish_index, stream in enumerate(inputs):
            fish = stream.fish
            entry = per_fish[fish]
            fits = entry['fits']
            pb = {}
            for world_index, world in enumerate(pb_worlds):
                sim = nl2.SIMULATORS['m1'] if world == 'm1' else n3.simulate_m3
                params = getattr(fits, world)
                rows = []
                for replicate in range(pb_replicates):
                    rng = np.random.default_rng(np.random.SeedSequence(
                        [base, fish_index, world_index, replicate]))
                    x_fit = sim(params, n_fit, PB_BURN_IN, rng)
                    x_score = sim(params, score_len, PB_BURN_IN, rng)
                    fit_replicate = refit_replicate(x_fit, proto, emcfg_pb)
                    evaluation = downstream_scores(fit_replicate, x_score, score_origins_rel, floor)
                    conditional = replicate_conditional(fit_replicate, x_score, proto, fish_index,
                                                        world_index, replicate)
                    others = [a for a in ('m1', 'm2', 'm3') if a != world]
                    best_nll = all(evaluation['margins'][f'{world}_over_{other}'] > 0.0 for other in others)
                    best_es = all(conditional[world] < conditional[other] for other in others)
                    rows.append({'replicate': replicate, 'margins': evaluation['margins'],
                                 'conditional_path_es': conditional,
                                 'best_one_step_nll': bool(best_nll),
                                 'best_conditional_path_es': bool(best_es),
                                 'correct': bool(best_nll and best_es)})
                pb[world] = {'correct_fraction': float(np.mean([r['correct'] for r in rows])),
                             'replicates': rows}
            entry['result']['parametric_bootstrap'] = {
                'worlds': list(pb_worlds), 'replicates_per_world': pb_replicates,
                'burn_in': PB_BURN_IN, 'em_max_iterations': PB_EM_MAX_ITER,
                'conditional_draws': PB_DRAWS, 'conditional_windows': PB_WINDOWS,
                'conditional_truth': 'latent chart space against the replicate realization',
                'conditional_origin_rule': '4 evenly spaced selections among the 16 conditional origins',
                'conditional_seed_rule': '[base_seed, fish_index, 200 + world_index, replicate, arm_index, origin]',
                'random_generation': pb}
        ledger.append({'event': 'all_causal_scores_and_evaluation_bootstrap_frozen',
                       'fish': len(per_fish)})
        ledger.append({'event': 'parametric_bootstrap_complete'})

        # Release heldout probes only after every causal/generation quantity is frozen.
        for fish in per_fish:
            per_fish[fish]['stream'].release_targets()

        for fish_index, stream in enumerate(inputs):
            fish = stream.fish
            entry = per_fish[fish]
            result = entry['result']
            chart = entry['chart']
            fits = entry['fits']
            probe_score = stream.read_probe_phase('score')
            probe_score_std = chart.probe_scale(probe_score)

            conditional = gen3.score_conditional(entry['frozen_conditional'], probe_score_std, proto)
            stationary = gen3.score_stationary(entry['frozen_stationary'], probe_score_std, proto)
            for arm, frozen in entry['frozen_stationary'].items():
                if not stationary[arm]['valid']:
                    stationary[arm]['failure'] = frozen.get('failure', 'nonfinite stationary rollout')
            result['conditional'] = conditional
            result['stationary'] = stationary
            entry['frozen_conditional'] = None
            entry['frozen_stationary'] = None

            conditional_es = {arm: np.array([row['path_es'] for row in conditional[arm]['windows']])
                              for arm in ana3.ARMS}
            mean_es = {arm: float(conditional[arm]['mean']['path_es']) for arm in ana3.ARMS}
            ratio_valid = (all(np.isfinite(v) and v > 1e-9 for v in mean_es.values())
                           and bool(np.all(np.isfinite(conditional_es['m1'])))
                           and bool(np.all(conditional_es['m1'] > 1e-12)))
            relative = None
            if ratio_valid:
                relative = relative_margin_bootstrap(
                    conditional_es['m3'], conditional_es['m1'], 4, EVAL_BOOT_RESAMPLES,
                    np.random.SeedSequence([base, fish_index, 102]))
            result['evaluation_bootstrap']['102'] = relative
            result['conditional_gain'] = {
                'mean_path_es': {arm: mean_es[arm] for arm in ('m1', 'm2', 'm3', 'sp')},
                'relative_reduction_m3_over_m1': (None if not ratio_valid
                                                  else float((mean_es['m1'] - mean_es['m3']) / mean_es['m1'])),
                'ratio_m3_over_m1': None if not ratio_valid else float(mean_es['m3'] / mean_es['m1']),
                'm3_lowest_among_m1_m2_m3': bool(mean_es['m3'] < mean_es['m1']
                                                 and mean_es['m3'] < mean_es['m2']),
                'sp_vs_0_99_m3': None if not ratio_valid else bool(mean_es['sp'] <= 0.99 * mean_es['m3']),
                'ratio_valid': bool(ratio_valid)}

            if stationary['m3']['valid'] and stationary['m1']['valid']:
                es3 = np.array([row['path_es'] for row in stationary['m3']['windows']])
                es1 = np.array([row['path_es'] for row in stationary['m1']['windows']])
                if len(es3) == len(es1) and np.isfinite(es3).all() and np.isfinite(es1).all() \
                        and es1.mean() > 0.0:
                    result['evaluation_bootstrap']['103'] = ana3.ratio_bootstrap_series(
                        es3, es1, 2, EVAL_BOOT_RESAMPLES,
                        np.random.default_rng(np.random.SeedSequence([base, fish_index, 103])))
                else:
                    result['evaluation_bootstrap']['103'] = None
            else:
                result['evaluation_bootstrap']['103'] = None
            result['ratio_valid'] = bool(ratio_valid)

            result['assimilation'] = assimilation_block(
                fits, chart, entry['filts']['score'], entry['models'], entry['latent_score'],
                probe_score_std, proto, base, fish_index)
            result['evaluation_bootstrap']['104'] = \
                result['assimilation']['ratio_bootstrap_m3_over_m0']

            result['black_window'] = black_window_block(
                fits, entry['filts']['score'], entry['models'], entry['latent_score'],
                proto, base, fish_index)
            result['evaluation_bootstrap']['105'] = \
                result['black_window']['32']['ratio_bootstrap_m3_over_m1']

            output[fish] = result

    return apply_decision(output, proto)


def _finite_mean(row: dict | None) -> bool:
    if row is None:
        return False
    return all(isinstance(v, (int, float)) and np.isfinite(v) for v in row.values())


def apply_decision(output: dict, proto: dict) -> dict:
    th = proto['decision']['thresholds']
    d = int(proto['chart']['latent_dimension'])
    t_nll = th['min_nll_margin_nats_per_dim']
    t_gen = th['min_generation_gain']
    t_assim = th['min_assimilation_ratio']
    t_support = th['bootstrap_support_fraction']
    nis_lo, nis_hi = th['nis_band'][0] / d, th['nis_band'][1] / d
    cov_lo, cov_hi = th['nis_coverage90_band']
    whitening = th['innovation_lag1_whiteness']

    fish_rows = {}
    for fish, row in output.items():
        margins = row['score']['margins']
        boot100 = row['evaluation_bootstrap']['100']
        r1 = (margins['m3_over_m1'] >= t_nll and margins['m3_over_m0'] >= t_nll
              and boot100['m3_over_m1']['percentile_2_5'] > 0.0
              and boot100['m3_over_m0']['percentile_2_5'] > 0.0)

        m3_inn = row['innovation']['m3']
        r2 = (nis_lo <= m3_inn['nis_mean'] <= nis_hi
              and cov_lo <= m3_inn['nis_coverage90'] <= cov_hi
              and m3_inn['innovation_lag1_mean_abs'] <= whitening)

        ms_margins = row['multistep']['margins']
        boot101 = row['evaluation_bootstrap']['101']
        r3 = all(ms_margins[str(h)]['m3_over_m1'] >= t_nll
                 and boot101[str(h)]['m3_over_m1']['percentile_2_5'] > 0.0
                 for h in GATED_HORIZONS)

        conditional = row['conditional']
        means = {arm: float(conditional[arm]['mean']['path_es'])
                 for arm in ('m1', 'm2', 'm3', 'sp')}
        ratio_valid = bool(row['ratio_valid'])
        relative = row['evaluation_bootstrap']['102']
        gain = None
        if ratio_valid:
            gain = (means['m1'] - means['m3']) / means['m1']
        r4 = bool(ratio_valid and gain is not None and gain >= t_gen
                  and relative is not None and relative['percentile_2_5'] >= t_gen
                  and means['m3'] < means['m1'] and means['m3'] < means['m2'])

        stationary = row['stationary']
        m3_stat = stationary['m3']
        valid_stat = bool(m3_stat['valid'] and _finite_mean(m3_stat['mean']))
        better = 0
        if valid_stat and stationary['m1']['valid'] and _finite_mean(stationary['m1']['mean']):
            better = sum(1 for key in GENERATION_METRICS
                         if m3_stat['mean'][key] <= stationary['m1']['mean'][key])
        r5 = bool(valid_stat and better >= 2)

        assimilation = row['assimilation']
        m3_rmse = assimilation['mean_rmse']['m3']
        m0_rmse = assimilation['mean_rmse']['m0']
        boot104 = row['evaluation_bootstrap']['104']
        r6 = bool(m3_rmse <= t_assim * m0_rmse
                  and boot104['percentile_97_5'] <= t_assim)

        bw32 = row['black_window']['32']['arms']
        losses = {arm: float(bw32[arm]['mean_sync_loss']) for arm in ana3.ARMS}
        m3_loss = losses['m3']
        strict_lowest = all(m3_loss < losses[arm] for arm in ana3.ARMS if arm != 'm3')
        recovery_ok = (bw32['m3']['mean_recovery_time'] <= bw32['m1']['mean_recovery_time'])
        r7 = bool(strict_lowest and recovery_ok)

        r8 = bool(ratio_valid and means['sp'] <= 0.99 * means['m3'])

        fish_rows[fish] = {
            'row1_one_step_reproduction': bool(r1),
            'row2_calibration': bool(r2),
            'row3_multistep': bool(r3),
            'row4_conditional_generation': bool(r4),
            'row5_free_generation': bool(r5),
            'row6_assimilation': bool(r6),
            'row7_blackwindow': bool(r7),
            'row8_sp_alarm': bool(r8),
            '_ratio_valid': ratio_valid,
            '_conditional_gain': None if gain is None else float(gain),
            '_conditional_path_es': means,
            '_m3_nis': {'nis_mean_raw': m3_inn['nis_mean'] * d,
                        'nis_mean_normalized': m3_inn['nis_mean'],
                        'nis_coverage90': m3_inn['nis_coverage90'],
                        'innovation_lag1_mean_abs': m3_inn['innovation_lag1_mean_abs']},
            '_assimilation_ratio': float(m3_rmse / m0_rmse),
            '_blackwindow_losses': losses,
            '_blackwindow_recovery': {arm: float(bw32[arm]['mean_recovery_time'])
                                      for arm in ana3.STATE_SPACE},
            '_stationary_better_count': int(better),
            '_multistep_margins': {h: ms_margins[str(h)]['m3_over_m1'] for h in GATED_HORIZONS},
        }

    row_keys = ('row1_one_step_reproduction', 'row2_calibration', 'row3_multistep',
                'row4_conditional_generation', 'row5_free_generation', 'row6_assimilation',
                'row7_blackwindow', 'row8_sp_alarm')
    both = {key: all(fish_rows[f][key] for f in fish_rows) for key in row_keys}

    pooled = {}
    for world in proto['parametric_bootstrap']['worlds']:
        values = [rep['correct'] for f in output
                  for rep in output[f]['parametric_bootstrap']['random_generation'][world]['replicates']]
        pooled[world] = float(np.mean(values))
    row9 = bool(min(pooled.values()) < t_support)
    both['row9_support'] = row9

    ratio_all_valid = all(fish_rows[f]['_ratio_valid'] for f in fish_rows)
    if not ratio_all_valid:
        synthesis = 'UNRESOLVED'
    elif both['row3_multistep'] and both['row4_conditional_generation'] and not both['row8_sp_alarm']:
        synthesis = 'GENERATOR'
    elif both['row1_one_step_reproduction'] and not (both['row3_multistep']
                                                     and both['row4_conditional_generation']):
        synthesis = 'FILTER_ONLY'
    else:
        synthesis = 'UNRESOLVED'
    if row9:
        synthesis = 'UNRESOLVED'

    return {'per_fish_rows': fish_rows, 'rows_requiring_both_fish': both,
            'pooled_correct_fractions': pooled, 'row9_support': row9,
            'synthesis': synthesis,
            'synthesis_detail': {'row1': both['row1_one_step_reproduction'],
                                 'row3': both['row3_multistep'],
                                 'row4': both['row4_conditional_generation'],
                                 'row8': both['row8_sp_alarm'],
                                 'row9_support': row9,
                                 'ratio_valid_both_fish': ratio_all_valid},
            'thresholds': th}


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    proto, panels, lock_sha, lock = _load()
    destination = contract.ROOT / proto['artifacts']['future_result']
    ledger, results = [], {}
    archive = {'schema': 'magi_hg.nl3.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
               'parents': proto['parents'], 'execution_lock_sha256': lock_sha,
               'code_sha256': lock['code_sha256'], 'runtime': lock['runtime'],
               'synthetic_verification': lock['synthetic_verification'],
               'started_at_utc': datetime.now(timezone.utc).isoformat(), 'slice_ledger': ledger,
               'scope': 'two_fish_offline_development_replay_only', 'blind_6': False,
               'promotion': 'none',
               'evaluation_settings': {
                   'base_seed': int(proto['base_seed']),
                   'eval_bootstrap_block': int(proto['evaluation']['evaluation_bootstrap']['block_frames']),
                   'eval_bootstrap_resamples': int(proto['evaluation']['evaluation_bootstrap']['resamples']),
                   'pb_replicates': int(proto['parametric_bootstrap']['replicates_per_world']),
                   'pb_burn_in': PB_BURN_IN, 'pb_em_max_iterations': PB_EM_MAX_ITER,
                   'pb_conditional_draws': PB_DRAWS, 'pb_conditional_windows': PB_WINDOWS},
               'fish': results}
    with destination.open('x', encoding='utf-8') as f:
        started = perf_counter()
        try:
            archive['decision'] = _execute(proto, panels, results, ledger)
            archive['status'] = 'complete'
        except (DiagnosticError, np.linalg.LinAlgError) as exc:
            archive['status'] = 'failed_closed'
            archive['failure'] = str(exc)
        archive['elapsed_s'] = perf_counter() - started
        f.write(json.dumps(_plain(archive), allow_nan=False, indent=2) + '\n')
    print(f"[zebrafish NL3] {archive['status']}: {destination.name}", flush=True)
    if archive['status'] != 'complete':
        print(archive['failure'], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()

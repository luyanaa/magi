"""Execute the sealed NL0 quality-timing contrast on synthetic data only."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median

import numpy as np

from . import launch_contract as contract
from . import nl0_residual_diagnostics as diag
from . import nl0_synthetic as original

PROTOCOL = {
    'path': 'results/magi_hg/nl0_quality_timing_v1_protocol.json',
    'sha256': 'b118ca31e787edd5b5d0e8e87963c3e4c816160358ce5907e5c49c51548d8dd1',
    'commit': '66e84b97e486f12aa962d8e1e860c08f1d14b49a',
}
ORIGIN = 'origin_quality_driver'
TARGET = 'target_quality_driver'
GAIN = 'cov_quality_gain'
STATE = 'cov_state_given_quality_gain'


def _load() -> tuple[dict, dict, dict]:
    protocol = contract.pinned_json(PROTOCOL)
    pins = protocol['parents']
    parent = contract.pinned_json(pins['synthetic_protocol'])
    archived = contract.pinned_json(pins['synthetic_result'])
    if archived['protocol'] != pins['synthetic_protocol'] or archived['gates']['synthetic_gate_pass'] is not False:
        raise diag.DiagnosticError('Original NL0 negative adjudication is not pinned')
    inherited_hashes = archived['code_sha256']
    for path, digest in inherited_hashes.items():
        if sha256((contract.ROOT / path).read_bytes()).hexdigest() != digest:
            raise diag.DiagnosticError(f'Inherited implementation differs: {path}')
    reference = {'minimum_seed_passes': parent['decision']['minimum_seed_passes'],
                 **parent['decision']['per_world']['quality_noise']}
    if reference != protocol['decision']['inherited_quality_reference']:
        raise diag.DiagnosticError('The inherited quality thresholds changed')
    a, i = protocol['analysis'], parent['information']
    inherited = {'fit_frames': i['fit_frames'], 'embargo_frames': i['embargo_frames'],
                 'calibration_frames': i['development_calibration_frames'],
                 'horizon_frames': i['primary_horizon_frames'], 'lookback_frames': i['lookback_frames']}
    for phase in ('fit', 'calibration'):
        lo, hi = inherited[phase + '_frames']
        inherited[phase + '_origins_half_open'] = [lo + i['lookback_frames'], hi - i['primary_horizon_frames']]
    if any(a[key] != value for key, value in inherited.items()):
        raise diag.DiagnosticError('The inherited phase, horizon or origin support changed')
    return protocol, parent, inherited_hashes


def _generate_pair(parent: dict, design: dict, seed: int) -> tuple[dict[str, diag.Frames], dict]:
    g = parent['generator']
    burn = g['burn_in']
    n = burn + parent['information']['development_calibration_frames'][1]
    rng = np.random.Generator(np.random.PCG64(seed))
    # First three draws in the archived generator; later projection/offset draws are unused here.
    innovations = rng.standard_normal((n, 2))
    shocks = rng.standard_normal((n, 2))
    slow = original._stationary_ar1(rng.standard_normal(n), g['quality_pole'])
    innovations *= g['process_sd']
    x1 = original._ar1(innovations[:, 1], g['x1_pole'])
    x0 = original._ar1(x1 * g['x1_to_x0'] + innovations[:, 0], g['x0_pole'])
    context = np.column_stack((x0, x1))
    sensor = g['quality_noise']
    quality = sensor['quality_slow_weight'] * slow + sensor['quality_x0_weight'] * x0
    lo, hi = sensor['probe_sd_by_sign']
    scale = np.where(quality > 0, hi, lo)
    mean = (context @ np.asarray(g['probe_map_rows']))[burn:]
    x, q, z = context[burn:], quality[burn:], shocks[burn:]
    worlds = {}
    for world, spec in design['worlds'].items():
        offset = spec['noise_driver_offset_from_target']
        worlds[world] = diag.Frames(x, q, mean + z * scale[burn+offset:n+offset, None])
    first, second = worlds[ORIGIN], worlds[TARGET]
    if not (np.array_equal(first.context, second.context) and np.array_equal(first.quality, second.quality)):
        raise diag.DiagnosticError('Paired delivery no longer shares context and quality')
    shared = {'context': x, 'quality': q, 'noiseless_probe_mean': mean, 'standard_normal_probe_shocks': z}
    return worlds, {'pass': True, 'shared_component_sha256': {k: sha256(v).hexdigest() for k, v in shared.items()}}


@dataclass(frozen=True)
class _Causal:
    train: diag.Frames
    calibration: diag.Frames
    model: diag.Diagnostics
    prediction: diag.Prediction
    scores: dict


def _causal(frames: diag.Frames, information: dict, cfg: dict) -> _Causal:
    train = frames[slice(*information['fit_frames'])]
    calibration = frames[slice(*information['development_calibration_frames'])]
    model = diag.fit(train, information, cfg)
    prediction = model.predict(calibration)
    expected = np.arange(model.lookback, len(calibration.context))
    if not np.array_equal(prediction.origins, expected):
        raise diag.DiagnosticError('Calibration forecast support changed, including the last released origin')
    scores = diag.score(model, calibration, prediction)
    if (scores['fit_origins'] != len(train.context) - model.lookback - 1
            or scores['calibration_origins'] != len(expected) - 1):
        raise diag.DiagnosticError('Fit or calibration lost a matched target')
    return _Causal(train, calibration, model, prediction, scores)


def _measure(frames: diag.Frames, info: dict, cfg: dict) -> _Causal:
    fitted = _causal(frames, info, cfg)
    scores = fitted.scores
    scores['prefix'] = diag.audit_prefix(fitted.model, fitted.calibration, fitted.prediction, info)
    gap = slice(*info['embargo_frames'])
    poisoned = diag.Frames(frames.context.copy(), frames.quality.copy(), frames.probe.copy())
    for array in (poisoned.context, poisoned.quality, poisoned.probe):
        array[gap] = np.nan
    replay = _causal(poisoned, info, cfg)
    diag._assert_prefix(fitted.prediction, replay.prediction, len(fitted.calibration.context))
    if any(scores[key] != value for key, value in replay.scores.items()):
        raise diag.DiagnosticError('Poisoning the embargo changed a causal score')
    scores['embargo'] = {'pass': True, 'condition': 'undelivered_context_quality_probe_nan',
                         'frames_half_open': info['embargo_frames'], 'scores_unchanged': True}
    return fitted


def _target_covariance_score(fit_error: np.ndarray, fit_q: np.ndarray, error: np.ndarray,
                             q: np.ndarray, cfg: dict) -> tuple[float, float, list[int]]:
    cut = float(np.median(fit_q))
    pooled = fit_error.T @ fit_error / len(fit_error)
    cov = diag._fit_covariance(fit_error, (fit_q > cut).astype(np.intp), 2, pooled, cfg)
    return cov.nll(error, (q > cut).astype(np.intp)), cut, cov.counts.tolist()


def _retrospective(target: _Causal, cfg: dict) -> dict:
    train, cal, model, prediction = target.train, target.calibration, target.model, target.prediction
    t = np.arange(model.lookback, len(train.context) - 1)
    base = model.readout(model.transition(train.context[t]))
    full = diag._design(train, t, model.lookback, model.transition)['full']
    # Preserve the fit's subtraction order and the score's already frozen calibration mean.
    fit_error = (train.probe[t+1] - base) - model.heads['full'](full)
    origins = prediction.origins[:-1]
    error = cal.probe[origins+1] - prediction.means['full'][:-1]
    released_q = cal.quality[origins+1]
    nll, cut, counts = _target_covariance_score(fit_error, train.quality[t+1], error, released_q, cfg)
    if not np.isfinite(nll):
        raise diag.DiagnosticError('Retrospective NLL is nonfinite')
    pooled = target.scores['gaussian_nll_per_probe']['pooled']
    return {'gaussian_nll_per_probe': nll, 'pooled_nll_per_probe': pooled, 'gain': pooled - nll,
            'fit_target_quality_median': cut, 'fit_bin_counts': counts,
            'calibration_origins': len(origins),
            'driver_sign_agreement': float(np.mean((cal.quality[origins] > 0) == (released_q > 0)))}


def _summarize(protocol: dict, rows: list[dict]) -> dict:
    rule = protocol['decision']['inherited_quality_reference']
    need, floor, ceiling = rule['minimum_seed_passes'], rule[GAIN]['at_least'], rule[STATE]['at_most']
    engineering = [row['seed'] for row in rows] == protocol['design']['seeds'] and all(
        row['pairing'].get('pass') and 'gain' in row['retrospective']
        and all('metrics' in row['causal'].get(world, {}) for world in (ORIGIN, TARGET))
        for row in rows
    )
    reports = {}
    for world in (ORIGIN, TARGET):
        metrics = {str(row['seed']): row['causal'].get(world, {}).get('metrics') for row in rows}
        flags = {seed: m is not None and m[GAIN] >= floor and m[STATE] <= ceiling for seed, m in metrics.items()}
        count = sum(flags.values())
        measured = [m for m in metrics.values() if m is not None]
        reports[world] = {'passes_by_seed': flags, 'passes': count, 'meets_reference': count >= need,
                          'median_metrics': {k: median(m[k] for m in measured) for k in (GAIN, STATE)}
                          if measured else None}
    timing_by_seed, both_by_seed = {}, {}
    delta_by_seed, release_by_seed = {}, {}
    origin_hits = 0
    for row in rows:
        seed = str(row['seed'])
        origin = row['causal'].get(ORIGIN, {}).get('metrics')
        target = row['causal'].get(TARGET, {}).get('metrics')
        released = row['retrospective'].get('gain')
        p_origin = reports[ORIGIN]['passes_by_seed'][seed]
        p_target = reports[TARGET]['passes_by_seed'][seed]
        origin_hits += origin is not None and origin[GAIN] >= floor
        timing_by_seed[seed] = (p_origin and target is not None and target[GAIN] < floor and
                                target[STATE] <= ceiling and released is not None and released >= floor)
        both_by_seed[seed] = p_origin and p_target
        delta_by_seed[seed] = origin[GAIN] - target[GAIN] if origin is not None and target is not None else None
        release_by_seed[seed] = released - target[GAIN] if released is not None and target is not None else None
    timing_count = sum(timing_by_seed.values())
    if not engineering:
        interpretation = 'engineering_failure'
    elif timing_count >= need:
        interpretation = 'timing_attenuation_supported'
    elif origin_hits < need:
        interpretation = 'delivered_driver_missed_floor'
    elif sum(both_by_seed.values()) >= need:
        interpretation = 'no_reproduced_floor_crossing'
    else:
        interpretation = 'unresolved'
    deltas = [d for d in delta_by_seed.values() if d is not None]
    return {'engineering_complete': engineering, 'causal_reference_by_world': reports,
            'timing_pattern_by_seed': timing_by_seed, 'timing_pattern_passes': timing_count,
            'both_causal_meet_reference_by_seed': both_by_seed, 'delivered_driver_floor_hits': origin_hits,
            'origin_minus_target_by_seed': delta_by_seed, 'median_origin_minus_target': median(deltas) if deltas else None,
            'retrospective_minus_target_by_seed': release_by_seed, 'interpretation': interpretation}


def _run(protocol: dict, parent: dict) -> tuple[list[dict], dict]:
    info, cfg = parent['information'], parent['diagnostics']
    rows, delayed = [], []
    for seed in protocol['design']['seeds']:
        row = {'seed': seed, 'causal': {}, 'retrospective': {}}
        rows.append(row)
        try:
            worlds, row['pairing'] = _generate_pair(parent, protocol['design'], seed)
        except diag.DiagnosticError as exc:
            row['pairing'] = {'pass': False, 'engineering_failure': str(exc)}
            continue
        for name, frames in worlds.items():
            try:
                measured = _measure(frames, info, cfg)
            except diag.DiagnosticError as exc:
                row['causal'][name] = {'engineering_failure': str(exc)}
                continue
            row['causal'][name] = measured.scores
            if name == TARGET:
                delayed.append((row, measured))
    # All causal predictions and scores precede any retrospective use of target quality.
    for row, target in delayed:
        try:
            row['retrospective'] = _retrospective(target, cfg)
        except diag.DiagnosticError as exc:
            row['retrospective'] = {'engineering_failure': str(exc)}
    return rows, _summarize(protocol, rows)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    protocol, parent, inherited_hashes = _load()
    out = contract.ROOT / protocol['artifacts']['future_results']
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Refusing overwrite: {out}')
    started = datetime.now(timezone.utc).isoformat()
    rows, summary = _run(protocol, parent)
    code = Path(__file__).resolve()
    archive = {'schema': 'magi_hg.nl0.quality_timing.result.v1', 'protocol': PROTOCOL,
               'parents': protocol['parents'], 'inherited_code_sha256': inherited_hashes,
               'code_sha256': {str(code.relative_to(contract.ROOT)): sha256(code.read_bytes()).hexdigest()},
               'started_at_utc': started, 'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
               'reference': protocol['decision']['inherited_quality_reference'],
               'fit_origins_half_open': protocol['analysis']['fit_origins_half_open'],
               'calibration_origins_half_open': protocol['analysis']['calibration_origins_half_open'],
               'replicas': rows, 'summary': summary, 'scope': 'synthetic_diagnostics_only', 'promotion': 'none'}
    encoded = json.dumps(archive, indent=2, allow_nan=False) + '\n'
    with out.open('x', encoding='utf-8') as f:
        f.write(encoded)
    print(f"[NL0 timing] wrote {out.name}: {summary['interpretation']}", flush=True)


if __name__ == '__main__':
    main()

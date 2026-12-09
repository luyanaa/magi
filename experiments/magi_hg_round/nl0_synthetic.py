"""Run the sealed synthetic NL0 controls; this entrypoint cannot load animal data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from operator import ge, le
from pathlib import Path
import platform
from statistics import median

import numpy as np

from . import launch_contract as contract
from . import nl0_residual_diagnostics as diagnostic

PROTOCOL = {
    'path': 'results/magi_hg/nl0_synthetic_v1_protocol.json',
    'sha256': '15af3f2333c8d03906e87dd44ac51ca0b6485437e76f139e45af5a1cb981cf70',
    'commit': 'ea5211daac7270bc27a113f1d227bfb86f235888',
}


def _ar1(drive: np.ndarray, rho: float) -> np.ndarray:
    values = np.empty_like(drive)
    values[0] = 0.0
    for i in range(len(values) - 1):
        values[i+1] = rho * values[i] + drive[i]
    return values


def _stationary_ar1(shocks: np.ndarray, rho: float) -> np.ndarray:
    return _ar1(shocks * np.sqrt(1 - rho*rho), rho)


def _worlds(cfg: dict, seed: int) -> dict[str, diagnostic.Frames]:
    g = cfg['generator']
    t = g['burn_in'] + cfg['information']['development_calibration_frames'][1]
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((t, 2))
    probe_shocks = rng.standard_normal((t, 2))
    quality = _stationary_ar1(rng.standard_normal(t), g['quality_pole'])
    h = g['projection']
    hidden = _stationary_ar1(rng.standard_normal(t), h['hidden_pole'])
    uniforms = rng.random(t)
    noise *= g['process_sd']
    rho = g['x0_pole']
    x1 = _ar1(noise[:, 1], g['x1_pole'])
    normal_drive = x1 * g['x1_to_x0']
    x0 = _ar1(normal_drive + noise[:, 0], rho)
    affine = np.column_stack((x0, x1))
    projection = np.column_stack((_ar1(normal_drive + h['hidden_to_x0']*hidden
                                       + noise[:, 0]*(h['x0_sd']/g['process_sd'][0]), h['x0_pole']), x1, hidden))
    smooth = g['smooth']
    smooth_x0 = _ar1(normal_drive + noise[:, 0] + smooth['x1_squared_to_x0'] *
                     (np.square(x1) - smooth['square_center']), rho)
    lo, hi = g['state_noise']['x0_sd_relative']
    noisy_x0 = np.empty_like(x0)
    noisy_x0[0] = 0.0
    for i in range(t - 1):
        noisy_x0[i+1] = rho*noisy_x0[i] + normal_drive[i] + noise[i, 0]*(hi if noisy_x0[i] > 0 else lo)
    readout = np.asarray(g['probe_map_rows'])
    measurement = probe_shocks * g['probe_sd']
    affine_mean = affine @ readout
    base_probe = affine_mean + measurement
    proj_probe = projection[:, :2] @ readout + measurement
    qnoise = g['quality_noise']
    sensor_proxy = qnoise['quality_slow_weight']*quality + qnoise['quality_x0_weight']*x0
    lo, hi = qnoise['probe_sd_by_sign']
    sensor_measurement = probe_shocks * np.where(sensor_proxy > 0, hi, lo)[:, None]
    offset = g['offset']
    iid = np.where(uniforms < 0.5, -1.0, 1.0)
    sticky = np.empty_like(iid)
    sticky[0] = iid[0]
    sticky[1:] = sticky[0] * np.cumprod(np.where(uniforms[1:] < offset['sticky_flip_probability'], -1.0, 1.0))
    load = np.asarray(offset['probe_loadings'])
    frames = diagnostic.Frames
    smooth_context = np.column_stack((smooth_x0, x1))
    noisy_context = np.column_stack((noisy_x0, x1))
    world = {
        'affine_null': frames(affine, quality, base_probe),
        'projection_full': frames(projection, quality, proj_probe),
        'projection_reduced': frames(projection[:, :2], quality, proj_probe),
        'smooth_mean': frames(smooth_context, quality, smooth_context @ readout + measurement),
        'state_noise': frames(noisy_context, quality, noisy_context @ readout + measurement),
        'sensor_drift': frames(affine, quality, base_probe + quality[:, None] * g['drift_probe_loadings']),
        'quality_noise': frames(affine, sensor_proxy, affine_mean + sensor_measurement),
        'iid_offset': frames(affine, quality, base_probe + iid[:, None]*load),
        'sticky_offset': frames(affine, quality, base_probe + sticky[:, None]*load),
    }
    return {name: world[name][g['burn_in']:] for name in cfg['worlds']}


def _measure(cfg: dict, frames: diagnostic.Frames) -> dict:
    i = cfg['information']
    fit, gap, cal = (i[key] for key in ('fit_frames', 'embargo_frames', 'development_calibration_frames'))
    if not (0 == fit[0] < fit[1] == gap[0] < gap[1] == cal[0] < cal[1] == len(frames.context)
            and i['primary_horizon_frames'] == 1):
        raise diagnostic.DiagnosticError('The delivered fit, embargo and calibration split changed')
    model = diagnostic.fit(frames[slice(*fit)], i, cfg['diagnostics'])
    calibration = frames[slice(*cal)]
    pred = model.predict(calibration)
    result = diagnostic.score(model, calibration, pred)
    if result['calibration_origins'] != cal[1] - cal[0] - i['lookback_frames'] - 1:
        raise diagnostic.DiagnosticError('Synthetic calibration lost a matched origin')
    return {**result, 'prefix': diagnostic.audit_prefix(model, calibration, pred, i)}


def _within(value: float, bound: dict) -> bool:
    operators = {'at_least': ge, 'at_most': le, 'abs_at_most': lambda a, b: abs(a) <= b}
    return all(operators[k](value, limit) for k, limit in bound.items())


def _adjudicate(cfg: dict, replicas: list[dict]) -> dict:
    plan = cfg['decision']
    minimum = plan['minimum_seed_passes']
    result = {'per_world': {}, 'paired': []}
    for world, requirements in plan['per_world'].items():
        rows = [r['worlds'][world] for r in replicas]
        successful = [row for row in rows if row.get('prefix', {}).get('pass') is True]
        flags = {str(r['seed']): 'metrics' in row and all(_within(row['metrics'][k], bound)
                 for k, bound in requirements.items()) for r, row in zip(replicas, rows, strict=True)}
        result['per_world'][world] = {'passes': sum(flags.values()), 'passed': sum(flags.values()) >= minimum,
                                      'passes_by_seed': flags, 'all_engineering_checks_pass': len(successful) == len(rows),
                                      'median_metrics': {k: median(row['metrics'][k] for row in successful)
                                                         for k in successful[0]['metrics']} if successful else None}
    for contrast in plan['paired']:
        stats = {}
        metric = contrast['metric']
        for replica in replicas:
            left, right = (replica['worlds'][contrast[k]] for k in ('world', 'reference'))
            stats[str(replica['seed'])] = (left['metrics'][metric] - right['metrics'][metric]
                                          if 'metrics' in left and 'metrics' in right else None)
        count = sum(v is not None and v >= contrast['at_least'] for v in stats.values())
        result['paired'].append({**contrast, 'per_seed_delta': stats, 'passes': count, 'passed': count >= minimum})
    result['engineering_complete'] = all(row['all_engineering_checks_pass'] for row in result['per_world'].values())
    result['synthetic_gate_pass'] = (result['engineering_complete'] and
                                     all(row['passed'] for row in (*result['per_world'].values(), *result['paired'])))
    return result


def run(cfg: dict) -> tuple[list[dict], dict]:
    replicas = []
    for seed in cfg['seeds']:
        rows = {}
        for world, frames in _worlds(cfg, seed).items():
            try:
                rows[world] = _measure(cfg, frames)
            except diagnostic.DiagnosticError as exc:
                rows[world] = {'engineering_failure': str(exc)}
        replicas.append({'seed': seed, 'worlds': rows})
    return replicas, _adjudicate(cfg, replicas)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    out = contract.ROOT / cfg['artifacts']['results']
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'Refusing overwrite: {out}')
    started = datetime.now(timezone.utc).isoformat()
    replicas, gates = run(cfg)
    code = (Path(__file__).resolve(), Path(diagnostic.__file__).resolve())
    archive = {'schema': 'magi_hg.nl0.synthetic.result.v1', 'protocol': PROTOCOL,
               'started_at_utc': started, 'runtime': {'python': platform.python_version(), 'numpy': np.__version__},
               'code_sha256': {str(p.relative_to(contract.ROOT)): sha256(p.read_bytes()).hexdigest() for p in code},
               'replicas': replicas, 'gates': gates, 'scope': 'synthetic_diagnostics_only', 'promotion': 'none'}
    encoded = json.dumps(archive, indent=2, allow_nan=False) + '\n'
    with out.open('x', encoding='utf-8') as f:
        f.write(encoded)
    print(f"[NL0] wrote {out} (synthetic_gate_pass={gates['synthetic_gate_pass']})", flush=True)


if __name__ == '__main__':
    main()

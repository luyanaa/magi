"""Offline PI0/1: freeze all parameters and context forecasts before diagnostic Y release."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import launch_contract as contract
from . import nl4_b_zebrafish_dev as dev
from . import nl5_fix_zebrafish_dev as parent
from . import pi01_models as pi
from .nl0_residual_diagnostics import DiagnosticError
from .nl0_zebrafish_diagnostics import _rows
from .nl1_chart import fit_chart
from .nl4_a_models import _augmented, _gle, transition_radius
from .nl4_a_scoring import filtered_next
from .nl4_a_zebrafish_dev import _digest

PROTOCOL = {'path': 'results/magi_hg/pi01_zebrafish_dev_v1_protocol.json',
            'sha256': '5824099921defab8cc028554f8488d8a4dbef54e32ec8a1a19657c0a21fed36c',
            'commit': 'c3b9f361fd48dac605f0f2677b8c685615d8c99b'}
LOCK_SCHEMA = 'magi_hg.pi01.zebrafish_dev.execution_lock.v1'
SOURCES = (*parent.SOURCES, dev.LOCAL + 'pi01_models.py', dev.LOCAL + 'pi01_zebrafish_dev.py')
TESTS = (*parent.TESTS, 'tests/test_magi_hg_pi01_zebrafish_dev.py')
TOL = 1e-9


def code_digests():
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    receipt = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL or lock['runtime'] != runtime
            or lock['fish'] != list(dev.FISH) or lock['blind_6'] is not False or lock['promotion'] != 'none'
            or lock['result_path'] != cfg['artifacts']['result'] or lock['code_sha256'] != digests
            or any(v != '1' for v in runtime['threads'].values()) or runtime['hdf5_plugin_path'] != ''
            or 'openblas' not in runtime['blas']['name'] or receipt['files'] != list(TESTS)
            or receipt['exit_code'] != 0 or receipt['passed'] < len(TESTS) or receipt['real_signal_access'] is not False):
        raise DiagnosticError('PI01 execution lock or synthetic verification mismatch')


def inputs(cfg, digests):
    pins = cfg['parents']
    protocol, lock, result = (contract.pinned_json(pins[k]) for k in ('protocol', 'execution_lock', 'result'))
    if (cfg['fish'] != list(dev.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or result['protocol'] != parent.PROTOCOL or result['status'] != 'complete'
            or result['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or result['blind_6'] is not False or result['nl3_executed'] is not False):
        raise DiagnosticError('Parent archives or development scope changed')
    parent.validate_lock(protocol, lock, digests, dev.runtime_identity())
    previous, data, panels, fit_cfg, _ = parent.input_contract(protocol, digests)
    return previous, data, panels, fit_cfg


def _check(full, cut, index):
    worst = max(float(np.max(np.abs(full[k][index] - cut[k][0]))) for k in full)
    if not np.isfinite(worst) or worst > TOL:
        raise DiagnosticError('Future suffix changed an origin prediction')
    return worst


def _context(chart, model, leads, score_x, t, lags):
    pc = chart.latent(score_x)
    x = pi.features(pc, t, lags)
    # filtered_next at t already predicts t+1. Never update from context inside a forecast.
    means, _ = filtered_next(model, pc)
    state = means[t]
    out = {}
    for h in range(1, max(leads) + 1):
        if h in leads:
            pred = leads[h].context(x)
            pred['free12'] = chart.decode_mean(state @ model.H.T)
            out[h] = pred
        if h < max(leads):
            state = state @ model.F.T + model.c
    return x, out


def _diagnostic(leads, x, y, projection, t, lags):
    yp = pi.features(_rows(y, projection), t, lags)
    now = y[t]
    local = sum(y[t-i] for i in range(16)) / 16
    return {h: {'persistence': now, 'local_mean': local, **lead.diagnostic(x, yp, now)}
            for h, lead in leads.items()}


@dataclass(frozen=True)
class Frozen:
    scale: object
    projection: np.ndarray
    leads: dict
    x: np.ndarray
    predictions: dict
    receipt: dict


def _prepare(trace, previous, fit_cfg, cfg, t):
    context, raw = trace.read_fit()
    chart = fit_chart(context, raw, previous)
    raw = raw.astype(np.float64, copy=False)
    y = chart.probe_scale(raw)
    projection = pi.probe_projection(y, previous['chart'])
    y_pc, x_pc = _rows(y, projection), chart.latent(context)
    spec = fit_cfg['training']
    model = _augmented(x_pc, _gle(x_pc, fit_cfg['warmup_frames'], spec), spec).model
    radius = float(transition_radius(model.F))
    if not np.isfinite(radius) or radius > spec['radius_limit'] + 1e-12:
        raise DiagnosticError('free12 exceeded inherited radius guard')
    settings = cfg['models']
    leads = {h: pi.fit_lead(raw, chart.probe_scale, y, x_pc, y_pc, h, settings)
             for h in cfg['evaluation']['horizons']}
    score_x = trace.read_context('score')
    x, predictions = _context(chart, model, leads, score_x, t, settings['lags'])
    worst = 0.0
    for i in (0, len(t)//2, len(t)-1):
        _, cut = _context(chart, model, leads, score_x[:t[i]+1], t[i:i+1], settings['lags'])
        worst = max(worst, *(_check(predictions[h], cut[h], i) for h in leads))
    arrays = [chart.probe_scale.center, chart.probe_scale.sd, projection, chart.scaler.center,
              chart.scaler.sd, chart.basis, chart.latent_sd, chart.readout.weight, chart.readout.center,
              chart.readout.intercept, chart.readout.scale, model.F, model.c, model.H, model.L, model.D, x, t]
    arrays.extend(v for row in predictions.values() for v in row.values())
    if not all(np.isfinite(a).all() for a in arrays):
        raise DiagnosticError('Nonfinite frozen array')
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'forecast_sha256': _digest(arrays),
               'radius': radius, 'prefix_x': worst, 'leads': {str(h): m.freeze() for h, m in leads.items()},
               'fit_scaling': {'X': pi.scaling(chart.scaler(context)), 'Y': pi.scaling(y)}}
    return Frozen(chart.probe_scale, projection, leads, x, predictions, receipt)


def _score(trace, frozen, cfg, t):
    y = frozen.scale(trace.read_targets('score'))
    lags = cfg['models']['lags']
    diag = _diagnostic(frozen.leads, frozen.x, y, frozen.projection, t, lags)
    worst = 0.0
    for i in (0, len(t)//2, len(t)-1):
        cut = _diagnostic(frozen.leads, frozen.x[i:i+1], y[:t[i]+1], frozen.projection, t[i:i+1], lags)
        worst = max(worst, *(_check(diag[h], cut[h], i) for h in diag))
    results = {}
    for h, pred in diag.items():
        ctx = frozen.predictions[h]
        target = y[t+h]
        pred.update(fit_mean=0., x_rrr=ctx['x_rrr'], x_quad=ctx['x_quad'], free12=ctx['free12'])
        innovation = target - pred['ar']
        for suffix in ('', '_quad'):
            correction = ctx['correction' + suffix]
            pred['ar_x' + suffix] = pred['ar'] + correction
        losses = {k: np.square(target - value).mean(axis=1) for k, value in pred.items()}
        error = max(float(np.max(np.abs(np.square(innovation - ctx['correction' + suffix]).mean(axis=1)
                                        - losses['ar_x' + suffix]))) for suffix in ('', '_quad'))
        if not np.isfinite(error) or error > TOL:
            raise DiagnosticError('Innovation and reconstructed raw risk disagree')
        results[str(h)] = {**pi.summarize(losses, cfg['evaluation']['blocks']), 'identity_error': error}
    return {'fish': trace.fish, 'prefix_y': worst, 'horizons': results}


def decision(rows, cfg):
    h = str(cfg['decision']['primary_horizon'])
    supporting = []
    for row in rows:
        contrasts = row['horizons'][h]['contrasts']
        if contrasts['innovation']['leave_one_out_delta'][0] > 0 and contrasts['vs_persistence']['delta'] > 0:
            supporting.append(row['fish'])
    return {'consistent_development_benefit': supporting == list(dev.FISH), 'supporting_fish': supporting,
            'primary_horizon': int(h), 'diagnostic_only': True, 'promotion': 'none'}


def run(root, cfg, previous, data, panels, fit_cfg, ledger):
    ev = cfg['evaluation']
    info = previous['information']
    origins = np.arange(*ev['origins_half_open'], ev['stride'])
    t = origins - info['score_frames'][0]
    if (len(origins) != 540 or origins[-1] + max(ev['horizons']) >= info['score_frames'][1]
            or t[0] < max(cfg['models']['lags'])):
        raise DiagnosticError('Unsupported common origins')
    with ExitStack() as stack:
        traces = []
        for entry in data['fish']:
            ids = panels[entry['id']]
            base = stack.enter_context(dev.io.admit(root, data, entry, ids, info, ledger))
            traces.append(dev._ScoreTrace(base._dataset, base.fish, ids, info, ledger))
        states = []
        for trace in traces:
            state = _prepare(trace, previous, fit_cfg, cfg, t)
            states.append(state)
            ledger.append(state.receipt)
        for trace in traces:
            trace.release_targets()
        rows = [_score(trace, state, cfg, t) for trace, state in zip(traces, states, strict=True)]
    equal = {h: {k: float(np.mean([r['horizons'][h]['risk'][k] for r in rows]))
                 for k in lead['risk']} for h, lead in rows[0]['horizons'].items()}
    return {'fish': rows, 'origins': origins.tolist(), 'equal_fish_risk': equal, 'decision': decision(rows, cfg)}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    digests = code_digests()
    validate_lock(cfg, json.loads(raw), digests, dev.runtime_identity())
    args = inputs(cfg, digests)
    ledger = []
    result = {'schema': 'magi_hg.pi01.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
              'execution_lock_sha256': sha256(raw).hexdigest(), 'blind_6': False,
              'nl3_executed': False, 'promotion': 'none', 'ledger': ledger}
    with (contract.ROOT / cfg['artifacts']['result']).open('x', encoding='utf-8') as output:
        try:
            result.update(run(Path.home() / dev.CACHE, cfg, *args, ledger), status='complete')
        except (ValueError, np.linalg.LinAlgError, FloatingPointError, OSError) as exc:
            result.update(status='failed_closed', failure=str(exc))
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    if result['status'] != 'complete':
        raise SystemExit(result['failure'])
    print(result['decision'])


if __name__ == '__main__':
    main()

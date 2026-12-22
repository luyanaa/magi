"""PI2 prerequisite: matched and nested forward-error corrections, original panels only."""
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
from . import pi01_models as pi
from . import pi01_zebrafish_dev as parent
from .nl0_residual_diagnostics import DiagnosticError
from .nl0_zebrafish_diagnostics import _rows
from .nl1_chart import fit_chart
from .nl4_a_zebrafish_dev import _digest

PROTOCOL = {'path': 'results/magi_hg/pi2_pre_zebrafish_dev_v1_protocol.json',
            'sha256': '98243d6cbefd7f03039eea714ba9cbb1db5251eb53b7c290113dbde7066579fc',
            'commit': '4bdd448a776ef7c6f04fdbd21180eb2d7e0826bc'}
LOCK_SCHEMA = 'magi_hg.pi2_pre.zebrafish_dev.execution_lock.v1'
SOURCES = (*parent.SOURCES, dev.LOCAL + 'pi2_pre_zebrafish_dev.py')
TESTS = (*parent.TESTS, 'tests/test_magi_hg_pi2_pre_zebrafish_dev.py')


def code_digests():
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    test = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL or lock['runtime'] != runtime
            or lock['fish'] != list(dev.FISH) or lock['blind_6'] is not False or lock['promotion'] != 'none'
            or lock['result_path'] != cfg['artifacts']['result'] or lock['code_sha256'] != digests
            or test['files'] != list(TESTS) or test['exit_code'] != 0 or test['passed'] < len(TESTS)
            or test['real_signal_access'] is not False):
        raise DiagnosticError('PI2 prerequisite lock or synthetic receipt changed')


def inputs(cfg, digests):
    pins = cfg['parents']
    prior, lock, archive = (contract.pinned_json(pins[k]) for k in ('protocol', 'execution_lock', 'result'))
    if (cfg['fish'] != list(dev.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or archive['protocol'] != parent.PROTOCOL or archive['status'] != 'complete'
            or archive['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or archive['blind_6'] is not False or archive['nl3_executed'] is not False
            or archive['promotion'] != 'none' or [row['fish'] for row in archive['fish']] != cfg['fish']):
        raise DiagnosticError('PI01 archive or scope mismatch')
    parent.validate_lock(prior, lock, {k: digests[k] for k in (*parent.SOURCES, *parent.TESTS)},
                         dev.runtime_identity())
    previous, data, panels, _ = parent.inputs(prior, digests)
    ev = prior['evaluation']
    origins = np.arange(*ev['origins_half_open'], ev['stride'])
    lo, hi = previous['information']['score_frames']
    if (origins.tolist() != archive['origins'] or origins[-1] + max(ev['horizons']) >= hi
            or origins[0] - cfg['estimation']['shift'] - max(prior['models']['lags']) < lo):
        raise DiagnosticError('Incompatible parent origin grid')
    return prior, previous, data, panels, origins, archive['fish']


def context_features(pc, t, lags, shift):
    if t[0] < shift + max(lags):
        raise DiagnosticError('Past-only negative control crosses phase boundary')
    return {(p, stale): pi.features(pc[:, :p], t - shift if stale else t, lags)
            for p in (4, 8) for stale in (False, True)}


def designs(x, y_pc, t, lags, arms):
    y = {p: pi.features(y_pc[:, :p], t, lags) for p in (4, 8)}
    for arm, (ny, nx, stale) in arms.items():
        if nx and ny:
            yield arm, np.column_stack((y[ny], x[nx, stale]))
        else:
            yield arm, y[ny] if ny else x[nx, stale]


@dataclass(frozen=True)
class Lead:
    slope: np.ndarray
    bias: np.ndarray
    models: dict
    x_only: dict
    receipt: dict


def fit_lead(raw, scale, x_pc, y_pc, h, spec, est, score_x):
    t, error = pi.forward_errors(raw, h, spec)
    error /= scale.sd
    x = context_features(x_pc, t, spec['lags'], est['shift'])
    arms = est['arms_y_x_shifted']
    models = {name: pi.reduced_rank(z, error, spec) for name, z in designs(x, y_pc, t, spec['lags'], arms)}
    x_only = {name: models[name](score_x[nx, stale]) for name, (ny, nx, stale) in arms.items() if not ny}
    slope, intercept = pi.diagonal_ar(raw, h, spec['ridge'])
    bias = (intercept + (slope - 1) * scale.center) / scale.sd
    params = [slope, bias, *x_only.values()]
    for m in models.values():
        params.extend((m.weight, m.bias))
    if not all(np.isfinite(v).all() for v in params):
        raise DiagnosticError('Nonfinite residual model')
    receipt = {'oof_count': len(t), 'oof_sha256': _digest((t, error)), 'model_sha256': _digest(params),
               'ridge_df_before_rank': {name: m.ridge_df for name, m in models.items()}}
    return Lead(slope, bias, models, x_only, receipt)


@dataclass(frozen=True)
class Frozen:
    scale: object
    projection: np.ndarray
    x: dict
    leads: dict
    receipt: dict


def _cuts(t):
    return (0, len(t)//2, len(t)-1)


def prepare(trace, prior, previous, cfg, t):
    spec, est = prior['models'], cfg['estimation']
    context, raw = trace.read_fit()
    chart = fit_chart(context, raw, previous)
    raw = raw.astype(np.float64, copy=False)
    y = chart.probe_scale(raw)
    projection = pi.probe_projection(y, previous['chart'])
    x_pc, y_pc = chart.latent(context), _rows(y, projection)
    score = trace.read_context('score')
    x = context_features(chart.latent(score), t, spec['lags'], est['shift'])
    worst = 0.0
    for i in _cuts(t):
        cut = context_features(chart.latent(score[:t[i]+1]), t[i:i+1], spec['lags'], est['shift'])
        worst = max(worst, parent._check(x, cut, i))
    leads = {h: fit_lead(raw, chart.probe_scale, x_pc, y_pc, h, spec, est, x)
             for h in prior['evaluation']['horizons']}
    arrays = [t, projection, chart.probe_scale.center, chart.probe_scale.sd, chart.scaler.center,
              chart.scaler.sd, chart.basis, chart.latent_sd, *x.values()]
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'prefix_x': worst,
               'inputs_sha256': _digest(arrays), 'leads': {str(h): m.receipt for h, m in leads.items()}}
    return Frozen(chart.probe_scale, projection, x, leads, receipt)


def predict(lead, x, y, projection, t, lags, arms, index=None):
    # Only pointwise and trailing features can reach these Y-conditioned diagnostic arms.
    now = y[t]
    ar = now * lead.slope + lead.bias
    pred = {'ar': ar, 'persistence': now, 'local_mean': sum(y[t-i] for i in range(16)) / 16}
    for name, z in designs(x, _rows(y, projection), t, lags, arms):
        if name in lead.x_only and index is None:
            correction = lead.x_only[name]
        else:
            correction = lead.models[name](z)
        pred[name] = ar + correction
    return pred


def summarize(loss, ev, blocks, anchors, reference):
    hashes = {name: _digest([values]) for name, values in loss.items()}
    for key, old in anchors.items():
        if hashes[key] != reference['origin_loss_sha256'][old]:
            raise DiagnosticError(f'PI01 per-origin replay mismatch: {key}')
    spans = {name: v.reshape(blocks, -1).mean(axis=1) for name, v in loss.items()}
    risk = {name: float(v.mean()) for name, v in spans.items()}
    if not np.isfinite(list(risk.values())).all():
        raise DiagnosticError('Nonfinite diagnostic score')
    comparisons = {}
    for key, (base, candidate) in ev['pairs'].items():
        gaps = spans[base] - spans[candidate]
        delta = risk[base] - risk[candidate]
        comparisons[key] = {'delta': delta, 'gain_percent': 100 * delta / risk[base] if risk[base] else None,
                            'leave_one_out_delta': ((gaps.sum() - gaps) / (blocks - 1)).tolist()}
    return {'risk': risk, 'contrasts': comparisons, 'origin_loss_sha256': hashes,
            'span_mse': {name: v.tolist() for name, v in spans.items()}}


def score(trace, frozen, prior, cfg, t, reference):
    y = frozen.scale(trace.read_targets('score'))
    est = cfg['estimation']
    args = (prior['models']['lags'], est['arms_y_x_shifted'])
    worst, results = 0.0, {}
    for h, lead in frozen.leads.items():
        pred = predict(lead, frozen.x, y, frozen.projection, t, *args)
        for i in _cuts(t):
            x = {k: v[i:i+1] for k, v in frozen.x.items()}
            cut = predict(lead, x, y[:t[i]+1], frozen.projection, t[i:i+1], *args, index=i)
            worst = max(worst, parent._check(pred, cut, i))
        target = y[t+h]
        loss = {k: np.square(target-v).mean(axis=1) for k, v in pred.items()}
        results[str(h)] = summarize(loss, cfg['evaluation'], prior['evaluation']['blocks'],
                                    est['anchors'], reference['horizons'][str(h)])
    return {'fish': trace.fish, 'prefix_prediction': worst, 'horizons': results}


def decision(rows, ev):
    per_fish = {}
    for row in rows:
        estimates = row['horizons'][str(ev['primary_horizon'])]['contrasts']
        per_fish[row['fish']] = {k: min(estimates[k]['leave_one_out_delta']) > 0 for k in ev['required']}
        per_fish[row['fish']].update({k: estimates[k]['delta'] > 0 for k in ev['guard']})
    passed = tuple(per_fish) == dev.FISH and all(all(checks.values()) for checks in per_fish.values())
    return {'stable_incremental_evidence': passed, 'criteria': per_fish, 'diagnostic_only': True}


def run(root, cfg, prior, previous, data, panels, origins, references, ledger):
    info = previous['information']
    t = origins - info['score_frames'][0]
    with ExitStack() as stack:
        traces, frozen = [], []
        for entry in data['fish']:
            ids = panels[entry['id']]
            file = stack.enter_context(dev.io.admit(root, data, entry, ids, info, ledger))
            traces.append(dev._ScoreTrace(file._dataset, file.fish, ids, info, ledger))
        for trace in traces:
            state = prepare(trace, prior, previous, cfg, t)
            frozen.append(state)
            ledger.append(state.receipt)
        for trace in traces:
            trace.release_targets()
        rows = [score(trace, state, prior, cfg, t, ref)
                for trace, state, ref in zip(traces, frozen, references, strict=True)]
    return {'fish': rows, 'origins': origins.tolist(), 'decision': decision(rows, cfg['evaluation'])}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    digests = code_digests()
    validate_lock(cfg, json.loads(raw), digests, dev.runtime_identity())
    args = inputs(cfg, digests)
    ledger = []
    result = {'schema': 'magi_hg.pi2_pre.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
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

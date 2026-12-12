"""PI2 fixed-Y: cross-fitted incremental X corrections on the frozen PI2-pre y8 baseline."""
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
from . import pi2_pre_zebrafish_dev as pre
from .nl0_residual_diagnostics import DiagnosticError
from .nl0_zebrafish_diagnostics import _fit_scale, _rows
from .nl1_chart import fit_chart
from .nl4_a_zebrafish_dev import _digest

PROTOCOL = {'path': 'results/magi_hg/pi2_fixed_y_dev_v1_protocol.json',
            'sha256': '8a2874bcb975f3bab5e9b78ecede388b5dbeb9b3d675e8d11098c6cf622c837c',
            'commit': 'e2caaad020647e7bc620f550e34ef7c841a22628'}
LOCK_SCHEMA = 'magi_hg.pi2_fixed_y.zebrafish_dev.execution_lock.v1'
SOURCES = (*pre.SOURCES, dev.LOCAL + 'pi2_fixed_y_dev.py')
TESTS = (*pre.TESTS, 'tests/test_magi_hg_pi2_fixed_y_dev.py')
ANCHORS = {'y8': 'y8', 'ar': 'ar', 'local_mean': 'local_mean', 'persistence': 'persistence'}


def code_digests():
    return {p: sha256((contract.ROOT / p).read_bytes()).hexdigest() for p in (*SOURCES, *TESTS)}


def validate_lock(cfg, lock, digests, runtime):
    test = lock['synthetic_verification']
    if (lock['schema'] != LOCK_SCHEMA or lock['protocol'] != PROTOCOL or lock['runtime'] != runtime
            or lock['fish'] != list(dev.FISH) or lock['blind_6'] is not False or lock['promotion'] != 'none'
            or lock['result_path'] != cfg['artifacts']['result'] or lock['code_sha256'] != digests
            or test['files'] != list(TESTS) or test['exit_code'] != 0 or test['passed'] < len(TESTS)
            or test['real_signal_access'] is not False):
        raise DiagnosticError('PI2 fixed-Y lock or synthetic receipt changed')


def inputs(cfg, digests):
    pins = cfg['parents']
    base, lock, archive = (contract.pinned_json(pins[k])
                           for k in ('protocol', 'execution_lock', 'result'))
    if (cfg['fish'] != list(dev.FISH) or cfg['blind_6'] is not False or cfg['promotion'] != 'none'
            or archive['protocol'] != pre.PROTOCOL or archive['status'] != 'complete'
            or archive['execution_lock_sha256'] != pins['execution_lock']['sha256']
            or archive['blind_6'] is not False or archive['nl3_executed'] is not False
            or archive['promotion'] != 'none' or [row['fish'] for row in archive['fish']] != cfg['fish']):
        raise DiagnosticError('PI2 prerequisite archive or fixed-Y scope changed')
    pre.validate_lock(base, lock, {k: digests[k] for k in (*pre.SOURCES, *pre.TESTS)},
                      dev.runtime_identity())
    prior, previous, data, panels, origins, _ = pre.inputs(base, digests)
    est, folds = cfg['estimation'], np.asarray(prior['models']['fold_edges'])
    edges = np.asarray(est['outer_edges'])
    ev = cfg['evaluation']
    if (est['anchors'] != ANCHORS or ev['primary_horizon'] not in prior['evaluation']['horizons']
            or any(k not in ev['pairs'] for k in (*ev['required'], *ev['guard']))
            or edges.ndim != 1 or len(edges) < 3
            or np.any(np.diff(edges) <= max(prior['evaluation']['horizons']))
            or edges[-1] != previous['information']['fit_frames'][1]
            or not np.isin(edges, folds).all() or edges[0] <= folds[0]):
        raise DiagnosticError('Unsupported fixed-Y nested edges, anchors or evaluation')
    leads = tuple(str(h) for h in prior['evaluation']['horizons'])
    anchors = set(est['anchors'].values())
    references = archive['fish']
    for row in references:
        if tuple(row['horizons']) != leads or any(
                not anchors <= set(row['horizons'][h]['origin_loss_sha256']) for h in leads):
            raise DiagnosticError('Inherited PI2-pre anchor archive changed')
    return base, prior, previous, data, panels, origins, references


@dataclass(frozen=True)
class Prefix:
    scale: object
    projection: np.ndarray
    pc: np.ndarray


def prefix_preprocess(raw, b, chart_cfg):
    if not 0 < b <= len(raw):
        raise DiagnosticError('Unsupported nested prefix')
    scale = _fit_scale(raw[:b], chart_cfg['scale_floor'])
    y = scale(raw[:b])
    projection = pi.probe_projection(y, chart_cfg)
    return Prefix(scale, projection, _rows(y, projection))


@dataclass(frozen=True)
class _OuterLead:
    slope: np.ndarray
    bias: np.ndarray
    model: object
    receipt: dict


def prefix_fit(raw, b, h, spec, prefix):
    inner = tuple(int(e) for e in spec['fold_edges'] if e <= b)
    if len(inner) < 2 or inner[-1] != b:
        raise DiagnosticError('Outer boundary has no complete inner forward fold')
    oof, error = pi.forward_errors(raw[:b], h, {**spec, 'fold_edges': inner})
    error = error / prefix.scale.sd
    z = pi.features(prefix.pc, oof, spec['lags'])
    model = pi.reduced_rank(z, error, spec)
    slope, intercept = pi.diagonal_ar(raw[:b], h, spec['ridge'])
    bias = (intercept + (slope - 1) * prefix.scale.center) / prefix.scale.sd
    params = [slope, bias, model.weight, model.bias]
    if not all(np.isfinite(v).all() for v in params):
        raise DiagnosticError('Nonfinite nested prefix fit')
    receipt = {'frames': int(b), 'inner_fold_edges': list(inner), 'oof_count': len(oof),
               'prefix_sha256': _digest((prefix.scale.center, prefix.scale.sd, prefix.projection,
                                         slope, bias, model.weight, model.bias)),
               'oof_sha256': _digest((oof, error)),
               'ridge_df_before_rank': model.ridge_df}
    return _OuterLead(slope, bias, model, receipt)


def outer_predict(lead, prefix, raw, b, c, h, lags):
    t = np.arange(b, c - h)
    y = prefix.scale(raw[:c])
    prediction = lead.slope * y[t] + lead.bias + lead.model(
        pi.features(_rows(y, prefix.projection), t, lags))
    return t, y[t + h], prediction


@dataclass(frozen=True)
class Outer:
    response: np.ndarray
    origins: np.ndarray
    receipt: dict


def nested(raw, full_sd, chart_cfg, h, spec, est, prefixes=None):
    edges = tuple(int(b) for b in est['outer_edges'])
    if prefixes is None:
        prefixes = {b: prefix_preprocess(raw, b, chart_cfg) for b in edges[:-1]}
    response, origins, folds = [], [], []
    for b, c in zip(edges, edges[1:]):
        lead = prefix_fit(raw, b, h, spec, prefixes[b])
        t, target, prediction = outer_predict(lead, prefixes[b], raw, b, c, h, spec['lags'])
        error = prefixes[b].scale.sd * (target - prediction)
        if not np.isfinite(error).all():
            raise DiagnosticError('Nonfinite nested forward residual')
        folds.append({'frames': [b, c], 'residual_count': len(t),
                      'residual_sha256': _digest((t, error)), 'prefix': lead.receipt})
        response.append(error)
        origins.append(t)
    response = np.concatenate(response) / full_sd
    origins = np.concatenate(origins)
    if not np.isfinite(response).all():
        raise DiagnosticError('Nonfinite pooled fixed-Y response')
    receipt = {'outer_edges': list(edges), 'horizon': int(h), 'count': len(origins),
               'response_sha256': _digest((origins, response)), 'folds': folds}
    return Outer(response, origins, receipt)


def plus_fit(outer, x_pc, y_pc, spec, shift):
    t = outer.origins
    if shift <= 0 or t[0] < shift + max(spec['lags']):
        raise DiagnosticError('Past-only correction crosses the phase boundary')
    designs = {'plus_x': pi.features(x_pc, t, spec['lags']),
               'plus_past': pi.features(x_pc, t - shift, spec['lags']),
               'plus_y': pi.features(y_pc, t, spec['lags'])}
    models = {name: pi.reduced_rank(z, outer.response, spec) for name, z in designs.items()}
    if not all(np.isfinite(v).all() for m in models.values() for v in (m.weight, m.bias)):
        raise DiagnosticError('Nonfinite fixed-Y correction')
    receipt = {'count': len(t), 'shift': int(shift),
               'response_sha256': outer.receipt['response_sha256'],
               'model_sha256': {k: _digest((m.weight, m.bias)) for k, m in models.items()},
               'ridge_df_before_rank': {k: m.ridge_df for k, m in models.items()}}
    return models, receipt


@dataclass(frozen=True)
class Addition:
    models: dict
    x: dict
    receipt: dict


@dataclass(frozen=True)
class Frozen:
    scale: object
    projection: np.ndarray
    leads: dict
    plus: dict
    receipt: dict


def prepare(trace, cfg, base, prior, previous, t):
    context, raw = trace.read_fit()
    score = trace.read_context('score')
    chart = fit_chart(context, raw, previous)
    scale = chart.probe_scale
    raw = raw.astype(np.float64, copy=False)
    spec, est = prior['models'], cfg['estimation']
    shift = int(base['estimation']['shift'])
    y = scale(raw)
    projection = pi.probe_projection(y, previous['chart'])
    full = Prefix(scale, projection, _rows(y, projection))
    x_pc = chart.latent(context)

    def features(panel, origins):
        pc = chart.latent(panel)
        return {'plus_x': pi.features(pc, origins, spec['lags']),
                'plus_past': pi.features(pc, origins-shift, spec['lags'])}

    score_x = features(score, t)
    worst = max(pre.parent._check(score_x, features(score[:t[i]+1], t[i:i+1]), i)
                for i in pre._cuts(t))
    prefixes = {int(b): prefix_preprocess(raw, int(b), previous['chart'])
                for b in est['outer_edges'][:-1]}
    leads, plus = {}, {}
    for h in prior['evaluation']['horizons']:
        leads[h] = prefix_fit(raw, len(raw), h, spec, full)
        outer = nested(raw, scale.sd, previous['chart'], h, spec, est, prefixes)
        models, receipt = plus_fit(outer, x_pc, full.pc, spec, shift)
        x = {name: models[name](z) for name, z in score_x.items()}
        plus[h] = Addition(models, x, {'nested': outer.receipt, 'stage_two': receipt})
    arrays = [projection, scale.center, scale.sd]
    for addition in plus.values():
        arrays.extend(addition.x.values())
        for model in addition.models.values():
            arrays.extend((model.weight, model.bias))
    if not all(np.isfinite(a).all() for a in arrays):
        raise DiagnosticError('Nonfinite fixed-Y frozen array')
    receipt = {'event': 'freeze_predictive_laws', 'fish': trace.fish, 'prefix_x': worst,
               'baseline': {str(h): lead.receipt for h, lead in leads.items()},
               'nested': {str(h): a.receipt['nested'] for h, a in plus.items()},
               'stage_two': {str(h): a.receipt['stage_two'] for h, a in plus.items()},
               'x_correction_sha256': {str(h): _digest(tuple(a.x.values()))
                                       for h, a in plus.items()}}
    return Frozen(scale, projection, leads, plus, receipt)


def predict(addition, lead, y, z, t, index=None):
    now = y[t]
    ar = lead.slope * now + lead.bias
    pred = {'ar': ar, 'persistence': now, 'local_mean': sum(y[t-i] for i in range(16)) / 16,
            'y8': ar + lead.model(z)}
    if index is None:
        x_now, x_past = addition.x['plus_x'], addition.x['plus_past']
    else:
        x_now = addition.x['plus_x'][index:index+1]
        x_past = addition.x['plus_past'][index:index+1]
    pred['plus_x'] = pred['y8'] + x_now
    pred['plus_past'] = pred['y8'] + x_past
    pred['plus_y'] = pred['y8'] + addition.models['plus_y'](z)
    return pred


def summarize(loss, prior, cfg, reference):
    return pre.summarize(loss, cfg['evaluation'], prior['evaluation']['blocks'],
                         cfg['estimation']['anchors'], reference)


def score(trace, frozen, prior, cfg, t, reference):
    y = frozen.scale(trace.read_targets('score'))
    lags = prior['models']['lags']
    z = pi.features(_rows(y, frozen.projection), t, lags)
    cuts = {i: pi.features(_rows(y[:t[i]+1], frozen.projection), t[i:i+1], lags)
            for i in pre._cuts(t)}
    worst, results = 0.0, {}
    for h, lead in frozen.leads.items():
        addition = frozen.plus[h]
        pred = predict(addition, lead, y, z, t)
        for i, cut_z in cuts.items():
            cut = predict(addition, lead, y[:t[i]+1], cut_z, t[i:i+1], index=i)
            worst = max(worst, pre.parent._check(pred, cut, i))
        target = y[t+h]
        loss = {k: np.square(target - v).mean(axis=1) for k, v in pred.items()}
        results[str(h)] = summarize(loss, prior, cfg, reference['horizons'][str(h)])
    return {'fish': trace.fish, 'prefix_prediction': worst, 'horizons': results}


def run(root, cfg, base, prior, previous, data, panels, origins, references, ledger):
    info = previous['information']
    t = origins - info['score_frames'][0]
    with ExitStack() as stack:
        traces = []
        for entry in data['fish']:
            ids = panels[entry['id']]
            file = stack.enter_context(dev.io.admit(root, data, entry, ids, info, ledger))
            traces.append(dev._ScoreTrace(file._dataset, file.fish, ids, info, ledger))
        states = []
        for trace in traces:
            state = prepare(trace, cfg, base, prior, previous, t)
            states.append(state)
            ledger.append(state.receipt)
        for trace in traces:
            trace.release_targets()
        rows = [score(trace, state, prior, cfg, t, ref)
                for trace, state, ref in zip(traces, states, references, strict=True)]
    return {'fish': rows, 'origins': origins.tolist(), 'decision': pre.decision(rows, cfg['evaluation'])}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = contract.pinned_json(PROTOCOL)
    raw = (contract.ROOT / cfg['artifacts']['execution_lock']).read_bytes()
    digests = code_digests()
    validate_lock(cfg, json.loads(raw), digests, dev.runtime_identity())
    args = inputs(cfg, digests)
    ledger = []
    result = {'schema': 'magi_hg.pi2_fixed_y.zebrafish_dev.result.v1', 'protocol': PROTOCOL,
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

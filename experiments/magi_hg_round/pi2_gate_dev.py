"""Train-only correction gate. Replay the fixed-Y ledger exactly before reporting."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import pi2_fixed_y_dev as d

PIN = {'path':'results/magi_hg/pi2_gate_dev_v1_protocol.json',
       'sha256':'4a93d4e1805537f3ed76f4592a71f1a4ec62d29712649c4aa39f286581d16b13'}


def gate(error, correction):
    ratios = []
    for e, g in zip(np.array_split(error, 3), np.array_split(correction, 3), strict=True):
        energy = np.mean(g*g)
        ratios.append(float(np.mean(e*g)/energy) if energy else 0.)
    if not np.isfinite(ratios).all():
        raise ValueError('Nonfinite validation slope')
    return {'ratios': ratios, 'weight': float(np.clip(min(ratios), 0, 1))}


def calibrate(context, raw, cfg, prior, previous):
    spec, est = prior['models'], cfg['estimation']
    edges = est['outer_edges']
    b = edges[-2]
    chart = d.fit_chart(context[:b], raw[:b], previous)
    x = chart.latent(context)
    y = raw.astype(float, copy=False)
    prefixes = {i: d.prefix_preprocess(y, i, previous['chart']) for i in edges[:-1]}
    weights = {}
    for h in prior['evaluation']['horizons']:
        train = d.nested(y, chart.probe_scale.sd, previous['chart'], h, spec,
                         {'outer_edges': edges[:-1]}, prefixes)
        model = d.pi.reduced_rank(d.pi.features(x, train.origins, spec['lags']), train.response, spec)
        valid = d.nested(y, chart.probe_scale.sd, previous['chart'], h, spec,
                         {'outer_edges': edges[-2:]}, prefixes)
        g = model(d.pi.features(x, valid.origins, spec['lags']))
        weights[h] = gate(valid.response, g)
    return weights


class Replay:
    def __init__(self, trace, fit=None, targets=None):
        self.fish, self.read_context = trace.fish, trace.read_context
        self.fit, self.targets = fit, targets

    def read_fit(self):
        return self.fit

    def read_targets(self, phase):
        if phase != 'score':
            raise ValueError('Invalid target phase')
        return self.targets


def run(root, cfg, args, old):
    base, prior, previous, data, panels, origins, refs = args
    info = previous['information']
    t = origins - info['score_frames'][0]
    ledger, traces, states, rows, out = [], [], [], [], []
    with ExitStack() as stack:
        for entry in data['fish']:
            ids = panels[entry['id']]
            file = stack.enter_context(d.dev.io.admit(root, data, entry, ids, info, ledger))
            traces.append(d.dev._ScoreTrace(file._dataset, file.fish, ids, info, ledger))
        for trace in traces:
            fit = trace.read_fit()
            weights = calibrate(*fit, cfg, prior, previous)
            state = d.prepare(Replay(trace, fit=fit), cfg, base, prior, previous, t)
            del fit
            states.append((state, weights))
            ledger.append(state.receipt)
        for trace in traces:
            trace.release_targets()
        for trace, (state, weights), ref in zip(traces, states, refs, strict=True):
            raw = trace.read_targets('score')
            row = d.score(Replay(trace, targets=raw), state, prior, cfg, t, ref)
            rows.append(row)
            y = state.scale(raw)
            z = d.pi.features(d._rows(y, state.projection), t, prior['models']['lags'])
            results = {}
            for h, lead in state.leads.items():
                frozen = lead.slope*y[t] + lead.bias + lead.model(z)
                weight = weights[h]['weight']
                pred = frozen + weight*state.plus[h].x['plus_x']
                loss = np.square(y[t+h]-pred).mean(1)
                spans = loss.reshape(4,-1).mean(1)
                parent = row['horizons'][str(h)]
                diff = np.asarray(parent['span_mse']['y8']) - spans
                risk = float(spans.mean())
                results[str(h)] = {**weights[h], 'risk':risk,'spans':spans.tolist(),
                    'loss_sha256':d._digest([loss]), 'gain_percent':100*float(diff.mean())/parent['risk']['y8'],
                    'vs_unit':parent['risk']['plus_x']-risk, 'leave_out':((diff.sum()-diff)/3).tolist()}
            out.append({'fish':trace.fish,'horizons':results})
    replay = {'fish':rows,'ledger':ledger,'origins':origins.tolist(),'decision':d.pre.decision(rows,cfg['evaluation'])}
    if any(json.loads(json.dumps(v)) != old[k] for k,v in replay.items()):
        raise ValueError('Frozen parent replay mismatch')
    primary = [r['horizons']['4'] for r in out]
    return {'fish':out,'replay_exact':True,'fallback_count':sum(v['weight']==0 for r in out for v in r['horizons'].values()),
            'passed':all(min(v['leave_out'])>0 and v['vs_unit']>0 for v in primary)}


def main():
    spec = d.contract.pinned_json(PIN)
    cfg, lock, old = (d.contract.pinned_json(spec['parents'][k]) for k in ('protocol','execution_lock','results'))
    digests = d.code_digests()
    d.validate_lock(cfg, lock, digests, d.dev.runtime_identity())
    args = d.inputs(cfg, digests)
    with (d.contract.ROOT / spec['result']).open('x') as output:
        result = run(Path.home()/d.dev.CACHE, cfg, args, old)
        result.update(protocol=PIN, driver_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), promotion='none')
        json.dump(result, output, indent=2, allow_nan=False)
        print(file=output)
    print(result['passed'], result['fallback_count'])


if __name__ == '__main__':
    main()

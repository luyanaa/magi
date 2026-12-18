"""Synthetic checks for the fixed-Y PI2 diagnostic. No development cache access."""
from copy import deepcopy
from hashlib import sha256
import json

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import pi2_fixed_y_dev as d
from experiments.magi_hg_round.nl0_zebrafish_diagnostics import _fit_scale, _rows


@pytest.fixture(scope='module')
def chain():
    cfg = d.contract.pinned_json(d.PROTOCOL)
    return cfg, *d.inputs(cfg, d.code_digests())


def _project(y, previous):
    return _fit_scale(y, previous['chart']['scale_floor'])


def test_nested_prefix_fit_has_no_future_labels(chain):
    cfg, _, prior, previous, *_ = chain
    spec, est = prior['models'], cfg['estimation']
    rng = np.random.default_rng(41)
    raw = rng.normal(size=(3780, 12))
    honest = {int(b): d.prefix_preprocess(raw, int(b), previous['chart'])
              for b in est['outer_edges'][:-1]}
    for b, c in zip(est['outer_edges'], est['outer_edges'][1:]):
        poisoned = raw.copy()
        poisoned[b:] += 25.
        cut = d.prefix_preprocess(poisoned, b, previous['chart'])
        np.testing.assert_array_equal(honest[b].scale.center, cut.scale.center)
        np.testing.assert_array_equal(honest[b].scale.sd, cut.scale.sd)
        np.testing.assert_array_equal(honest[b].projection, cut.projection)
        lead = d.prefix_fit(raw, b, 4, spec, honest[b])
        assert d.prefix_fit(poisoned, b, 4, spec, cut).receipt == lead.receipt
        t, target, prediction = d.outer_predict(lead, honest[b], raw, b, c, 4, spec['lags'])
        assert len(t) == c - b - 4
        for i in (0, len(t)//2, len(t)-1):
            altered = raw.copy()
            altered[t[i]+1:] += 50.
            _, changed_target, changed = d.outer_predict(
                lead, honest[b], altered, b, c, 4, spec['lags'])
            # Only pointwise history can reach an outer forecast.
            np.testing.assert_array_equal(prediction[i], changed[i])
            assert not np.array_equal(target[i], changed_target[i])


def test_inner_fold_support_and_counts(chain):
    cfg, _, prior, previous, *_ = chain
    spec, est = prior['models'], cfg['estimation']
    raw = np.random.default_rng(5).normal(size=(3780, 12))
    for b in est['outer_edges'][:-1]:
        prefix = d.prefix_preprocess(raw, b, previous['chart'])
        inner = list(d.prefix_fit(raw, b, 4, spec, prefix).receipt['inner_fold_edges'])
        assert inner[-1] == b and inner[0] == spec['fold_edges'][0]
        assert len(inner) == spec['fold_edges'].index(b) + 1
    stray = d.prefix_preprocess(raw, 2000, previous['chart'])
    with pytest.raises(d.DiagnosticError, match='inner'):
        d.prefix_fit(raw, 2000, 4, spec, stray)
    outer = d.nested(raw, np.ones(12), previous['chart'], 4, spec, est)
    assert [fold['residual_count'] for fold in outer.receipt['folds']] == [626, 626, 626]
    assert outer.receipt['count'] == outer.response.shape[0] == outer.origins.size == 1878
    assert outer.receipt['response_sha256'] == d._digest((outer.origins, outer.response))
    x_pc = np.random.default_rng(6).normal(size=(3780, 8))
    for shift in (0, int(outer.origins[0])):
        with pytest.raises(d.DiagnosticError, match='phase'):
            d.plus_fit(outer, x_pc, x_pc, spec, shift)


@pytest.mark.parametrize('world,winner', [('null', None), ('now', 'plus_x'), ('past', 'plus_past')])
def test_plus_controls_recover_only_the_matching_signal(chain, world, winner):
    cfg, base, prior, previous, *_ = chain
    spec, est = prior['models'], cfg['estimation']
    shift = base['estimation']['shift']
    horizon = cfg['evaluation']['primary_horizon']
    rng = np.random.default_rng(90)
    raw = rng.normal(size=(3780, 12))
    x_pc = rng.normal(size=(3780, 8))
    if winner is not None:
        lag = 0 if world == 'now' else shift
        raw[horizon+lag:, :4] += 3. * x_pc[:len(raw)-horizon-lag, :4]
    full = _project(raw, previous)
    y_pc = _rows(full(raw), d.pi.probe_projection(full(raw), previous['chart']))
    train = {**est, 'outer_edges': [1890, 2520, 3150]}
    hold = {**est, 'outer_edges': [3150, 3780]}
    models, receipt = d.plus_fit(
        d.nested(raw, full.sd, previous['chart'], horizon, spec, train), x_pc, y_pc, spec, shift)
    outer = d.nested(raw, full.sd, previous['chart'], horizon, spec, hold)
    assert receipt['response_sha256'] == d.nested(
        raw, full.sd, previous['chart'], horizon, spec, train).receipt['response_sha256']
    t = outer.origins
    designs = {'plus_x': d.pi.features(x_pc, t, spec['lags']),
               'plus_past': d.pi.features(x_pc, t - shift, spec['lags']),
               'plus_y': d.pi.features(y_pc, t, spec['lags'])}
    base = float(np.mean(outer.response**2))
    ratio = {k: float(np.mean((outer.response - models[k](z))**2)) / base
             for k, z in designs.items()}
    if winner is None:
        assert min(ratio.values()) > .99
    else:
        assert ratio[winner] < .8
        assert all(ratio[winner] < .8 * other for k, other in ratio.items() if k != winner)


def test_two_file_replay_matches_pi2_pre_and_freezes(tmp_path, chain):
    cfg, base, prior, previous, _, _, origins, _ = chain
    _, _, _, fit_cfg = d.pre.parent.inputs(prior, d.code_digests())
    fit_cfg['training']['em']['max_iterations'] = 2
    t = origins - 5040
    data = {'dataset': 'traces', 'dtype': 'float32', 'fish': []}
    panels = {}
    for i, fish in enumerate(d.dev.FISH):
        rng = np.random.default_rng(70 + i)
        x = rng.normal(size=(7560, 16)).astype('float32')
        y = (rng.normal(size=(7560, 12)) + .3*x[:, :12]).astype('float32')
        x[3780:5040] = y[3780:5040] = np.nan
        f = tmp_path.resolve() / fish / 'traces.h5'
        f.parent.mkdir()
        with h5py.File(f, 'w') as handle:
            handle['traces'] = np.column_stack((x, y)).T
        panels[fish] = {'context': list(range(16)), 'probe': list(range(16, 28))}
        data['fish'].append({'id': fish, 'file': f'{fish}/traces.h5', 'shape': [28, 7560],
                             'traces_sha256': sha256(f.read_bytes()).hexdigest(),
                             **{f'{k}_panel_sha256': d.dev.io._panel_digest(ids)
                                for k, ids in panels[fish].items()}})
    # Both inherited runners and the fixed-Y runner must see the same transposed layout.
    refs = d.pre.parent.run(tmp_path.resolve(), prior, previous, data, panels, fit_cfg, [])['fish']
    references = d.pre.run(tmp_path.resolve(), base, prior, previous, data, panels, origins, refs, [])['fish']
    ledger = []
    out = d.run(tmp_path.resolve(), cfg, base, prior, previous, data, panels, origins, references, ledger)
    assert [v['event'] for v in ledger[-5:]] == ['freeze_predictive_laws', 'release_heldout_targets',
                                                'release_heldout_targets', 'decode_slice', 'decode_slice']
    receipts = [v for v in ledger if v['event'] == 'freeze_predictive_laws']
    assert [v['fish'] for v in receipts] == list(d.dev.FISH)
    for receipt in receipts:
        assert len(receipt['nested']) == len(prior['evaluation']['horizons'])
        assert all(len(v) == 64 for v in receipt['x_correction_sha256'].values())
    for row, reference in zip(out['fish'], references, strict=True):
        assert row['prefix_prediction'] < 1e-9
        for h, horizon in row['horizons'].items():
            assert set(horizon['risk']) == set(cfg['estimation']['anchors']) | {'plus_x', 'plus_y', 'plus_past'}
            for name in cfg['estimation']['anchors'].values():
                assert horizon['risk'][name] == reference['horizons'][h]['risk'][name]
                assert horizon['span_mse'][name] == reference['horizons'][h]['span_mse'][name]
                assert (horizon['origin_loss_sha256'][name]
                        == reference['horizons'][h]['origin_loss_sha256'][name])
            for key, (baseline, candidate) in cfg['evaluation']['pairs'].items():
                contrast = horizon['contrasts'][key]
                assert contrast['delta'] == horizon['risk'][baseline] - horizon['risk'][candidate]
                assert np.isfinite(contrast['leave_one_out_delta']).all()
            assert np.isfinite(list(horizon['risk'].values())).all()
    assert out['origins'] == origins.tolist()
    assert out['decision']['diagnostic_only'] is True
    assert t[0] == 180 and t.size == origins.size and t[-1] == origins[-1] - 5040
    json.dumps({**out, 'ledger': ledger}, allow_nan=False)


def test_lock_rejects_changed_receipts(chain):
    cfg, *_ = chain
    digests = d.code_digests()
    runtime = d.dev.runtime_identity()
    receipt = {'files': list(d.TESTS), 'exit_code': 0, 'passed': len(d.TESTS),
               'real_signal_access': False}
    lock = {'schema': d.LOCK_SCHEMA, 'protocol': d.PROTOCOL, 'runtime': runtime,
            'fish': list(d.dev.FISH), 'blind_6': False, 'promotion': 'none',
            'result_path': cfg['artifacts']['result'], 'code_sha256': digests,
            'synthetic_verification': receipt}
    d.validate_lock(cfg, lock, digests, runtime)
    mutations = [(('schema',), 'wrong'), (('protocol', 'sha256'), '0'*64),
                 (('runtime', 'threads', 'OPENBLAS_NUM_THREADS'), '2'),
                 (('fish',), list(reversed(d.dev.FISH))), (('blind_6',), True),
                 (('promotion',), 'leaderboard'), (('result_path',), 'results/magi_hg/other.json'),
                 (('code_sha256',), {}), (('synthetic_verification', 'files'), []),
                 (('synthetic_verification', 'exit_code'), 1),
                 (('synthetic_verification', 'passed'), 0),
                 (('synthetic_verification', 'real_signal_access'), True)]
    for path, value in mutations:
        changed, cursor = deepcopy(lock), None
        cursor = changed
        for key in path[:-1]:
            cursor = cursor[key]
        cursor[path[-1]] = value
        with pytest.raises(d.DiagnosticError, match='lock'):
            d.validate_lock(cfg, changed, digests, runtime)
    with pytest.raises(d.DiagnosticError, match='lock'):
        d.validate_lock(cfg, lock, {**digests, d.TESTS[-1]: '0'*64}, runtime)
    assert d.PROTOCOL['sha256'] == sha256((d.contract.ROOT / d.PROTOCOL['path']).read_bytes()).hexdigest()
    assert d.SOURCES[:len(d.pre.SOURCES)] == d.pre.SOURCES
    assert d.TESTS[:len(d.pre.TESTS)] == d.pre.TESTS and d.TESTS[-1].endswith('pi2_fixed_y_dev.py')


def test_archive_scope_and_edges_fail_closed(chain, monkeypatch):
    cfg, _, prior, *_ = chain
    digests = d.code_digests()
    changed = deepcopy(cfg)
    changed['parents']['execution_lock']['sha256'] = '0'*64
    with pytest.raises(ValueError, match='differs from the frozen launch'):
        d.inputs(changed, digests)
    changed = deepcopy(cfg)
    changed['fish'] = [d.dev.FISH[0]]
    with pytest.raises(d.DiagnosticError, match='scope'):
        d.inputs(changed, digests)
    changed = deepcopy(cfg)
    changed['estimation']['outer_edges'] = [1260, 2520, 3150, 3780]
    with pytest.raises(d.DiagnosticError, match='edges'):
        d.inputs(changed, digests)
    changed = deepcopy(cfg)
    changed['estimation']['anchors']['y8'] = 'plus_x'
    with pytest.raises(d.DiagnosticError, match='edges'):
        d.inputs(changed, digests)
    original = d.contract.pinned_json
    def patched(pin):
        value = original(pin)
        return {**value, 'status': 'failed_closed'} if pin == cfg['parents']['result'] else value
    monkeypatch.setattr(d.contract, 'pinned_json', patched)
    with pytest.raises(d.DiagnosticError, match='scope'):
        d.inputs(cfg, digests)


def test_every_anchor_must_replay(chain):
    cfg, _, prior, *_ = chain
    ev = cfg['evaluation']
    arms = {a for pair in ev['pairs'].values() for a in pair} | set(cfg['estimation']['anchors'])
    loss = {a: np.linspace(0.1, 1.0, 8) for a in arms}
    good = {'origin_loss_sha256': {name: d._digest([loss[name]])
                                   for name in cfg['estimation']['anchors'].values()}}
    d.summarize(loss, prior, cfg, good)
    for name in cfg['estimation']['anchors'].values():
        bad = deepcopy(good)
        bad['origin_loss_sha256'][name] = '0'*64
        with pytest.raises(d.DiagnosticError, match='replay mismatch'):
            d.summarize(loss, prior, cfg, bad)


def test_decision_requires_both_files_and_every_span(chain):
    cfg, _, prior, *_ = chain
    ev = cfg['evaluation']
    h = str(ev['primary_horizon'])
    def row(fish):
        return {'fish': fish, 'horizons': {h: {'contrasts': {
            k: {'leave_one_out_delta': [1.]*4, 'delta': 1.} for k in ev['pairs']}}}}
    assert d.pre.decision([row(f) for f in d.dev.FISH], ev)['stable_incremental_evidence']
    for key in ev['required'] + ev['guard']:
        rows = [row(f) for f in d.dev.FISH]
        effect = rows[1]['horizons'][h]['contrasts'][key]
        if key in ev['required']:
            effect['leave_one_out_delta'][2] = 0.
        else:
            effect['delta'] = -1.
        assert not d.pre.decision(rows, ev)['stable_incremental_evidence']
    assert d.pre.decision([row(d.dev.FISH[0])], ev)['stable_incremental_evidence'] is False

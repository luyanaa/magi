"""PI01 tests: synthetic panels and immutable metadata only."""
from hashlib import sha256

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import pi01_models as pi
from experiments.magi_hg_round import pi01_zebrafish_dev as runner
from experiments.magi_hg_round.nl0_zebrafish_diagnostics import _fit_scale


@pytest.fixture
def cfg():
    return runner.contract.pinned_json(runner.PROTOCOL)


@pytest.mark.parametrize('h', [1, 4, 16, 55, 180])
def test_forward_labels_do_not_cross_edges_or_fit_future(cfg, h):
    spec = cfg['models']
    y = np.random.default_rng(7).normal(size=(3780, 3))
    y[:, 1] = 4
    t, e = pi.forward_errors(y, h, spec)
    for b, c in zip(spec['fold_edges'], spec['fold_edges'][1:]):
        block = (t >= b) & (t < c)
        np.testing.assert_array_equal(t[block], np.arange(b, c-h))
        poisoned = y.copy()
        poisoned[b+1:b+h] += 1000
        poisoned[b+h+1:] += 2000
        _, changed = pi.forward_errors(poisoned, h, spec)
        np.testing.assert_array_equal(changed[t == b], e[t == b])
        assert np.all(e[block, 1] == 0)
        slope, bias = pi.diagonal_ar(y[:b], h, spec['ridge'])
        np.testing.assert_allclose(e[block], y[t[block]+h] - y[t[block]] * slope - bias, atol=1e-12)


def test_rrr_matches_augmented_design_projection(cfg):
    rng = np.random.default_rng(50)
    x = rng.normal(size=(130, 11))
    x[:, 2] = x[:, 1] + .01 * x[:, 2]
    y = rng.normal(size=(130, 13)) + 4
    model = pi.reduced_rank(x, y, cfg['models'])
    z = (x - x.mean(0)) / x.std(0)
    a = np.vstack((z, np.sqrt(1.3) * np.eye(11)))
    b = np.vstack((y - y.mean(0), np.zeros((11, 13))))
    w = np.linalg.lstsq(a, b, rcond=None)[0]
    v = np.linalg.svd(a @ w, full_matrices=False)[2][:4]
    np.testing.assert_allclose(model(x), y.mean(0) + z @ w @ v.T @ v, atol=1e-11)


@pytest.mark.parametrize('signal', [True, False])
def test_innovation_positive_and_null(cfg, signal):
    rng = np.random.default_rng(173)
    x = rng.normal(size=(6300, 8))
    y = rng.normal(size=(6300, 12))
    if signal:
        y[4:] += 3 * x[:-4, :2] @ rng.normal(size=(2, 12))
    raw = y[:3780]
    scale = _fit_scale(raw, 1e-6)
    lead = pi.fit_lead(raw, scale, scale(raw), x[:3780], scale(raw)[:, :8], 4, cfg['models'])
    t = np.arange(4500, 6200)
    pred = lead.context(pi.features(x, t, [4, 16]))
    error = scale(y[t+4]) - (scale(y[t]) * lead.slope + lead.bias)
    gain = 1 - np.mean((error - pred['correction'])**2) / np.mean(error**2)
    if signal:
        assert gain > .7
    else:
        assert gain < .02


def test_end_to_end_prefix_release_and_endpoint_mse(tmp_path, cfg):
    previous, _, _, fit_cfg = runner.inputs(cfg, runner.code_digests())
    fit_cfg['training']['em']['max_iterations'] = 2
    panels, signals = {}, {}
    data = {'dataset': 'traces', 'dtype': 'float32', 'fish': []}
    for i, fish in enumerate(runner.dev.FISH):
        rng = np.random.default_rng(71+i)
        raw = rng.normal(size=(24, 7560)).astype('float32')
        raw[:, 3780:5040] = np.nan
        signals[fish] = raw[12:].T.astype(float)
        path = tmp_path.resolve() / fish / 'traces.h5'
        path.parent.mkdir()
        with h5py.File(path, 'w') as f:
            f['traces'] = raw
        panels[fish] = {'context': list(range(12)), 'probe': list(range(12, 24))}
        data['fish'].append({'id': fish, 'file': f'{fish}/traces.h5', 'shape': list(raw.shape),
                             'traces_sha256': sha256(path.read_bytes()).hexdigest(),
                             **{f'{k}_panel_sha256': runner.dev.io._panel_digest(ids)
                                for k, ids in panels[fish].items()}})
    ledger = []
    out = runner.run(tmp_path.resolve(), cfg, previous, data, panels, fit_cfg, ledger)
    events = [v['event'] for v in ledger]
    assert events[-5:] == ['freeze_predictive_laws', 'release_heldout_targets', 'release_heldout_targets',
                           'decode_slice', 'decode_slice']
    assert all(v['prefix_x'] <= 1e-9 for v in ledger if v['event'] == 'freeze_predictive_laws')
    t = np.arange(5220, 7380, 4)
    for row in out['fish']:
        y = signals[row['fish']]
        assert row['prefix_y'] <= 1e-9
        for h in cfg['evaluation']['horizons']:
            lead = row['horizons'][str(h)]
            err = ((y[t+h] - y[t]) / y[:3780].std(0))**2
            np.testing.assert_allclose(lead['span_mse']['persistence'], err.reshape(4, -1).mean(1))
            assert lead['identity_error'] < 1e-12
            assert lead['contrasts']['delta_x_given_y']['delta'] == lead['risk']['y_rrr'] - lead['risk']['xy_rrr']


def test_one_favorable_span_cannot_pass(cfg):
    losses = {key: np.ones(8) for pair in pi.PAIRS.values() for key in pair}
    losses['ar_x'][:2] = .5
    rows = [{'fish': fish, 'horizons': {'4': pi.summarize(losses, 4)}} for fish in runner.dev.FISH]
    assert not runner.decision(rows, cfg)['consistent_development_benefit']
    losses['ar_x'][:] = .9
    for row in rows:
        row['horizons']['4'] = pi.summarize(losses, 4)
    assert runner.decision(rows, cfg)['consistent_development_benefit']

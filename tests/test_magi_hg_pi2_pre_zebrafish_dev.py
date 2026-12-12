"""Synthetic checks for matched residual corrections. No development cache access."""
from hashlib import sha256

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import pi2_pre_zebrafish_dev as d
from experiments.magi_hg_round.nl0_zebrafish_diagnostics import _fit_scale


@pytest.fixture
def configs():
    cfg = d.contract.pinned_json(d.PROTOCOL)
    prior = d.contract.pinned_json(cfg['parents']['protocol'])
    return cfg, prior


def test_past_shift_never_wraps_or_changes_y(configs):
    cfg, prior = configs
    z = np.arange(240*8).reshape(-1, 8)
    lags = prior['models']['lags']
    with pytest.raises(d.DiagnosticError):
        d.context_features(z, np.array([135]), lags, 120)
    t = np.array([136, 155])
    x = d.context_features(z, t, lags, 120)
    m = dict(d.designs(x, z, t, lags, cfg['estimation']['arms_y_x_shifted']))
    np.testing.assert_array_equal(m['x8_past'][:, :8], z[t-120])
    np.testing.assert_array_equal(m['y4_past4'][:, :12], m['y4_x4'][:, :12])
    np.testing.assert_array_equal(m['y8_past8'], np.column_stack((m['y8'], m['x8_past'])))
    assert m['y4_x4'].shape == m['y8'].shape == m['x8'].shape == (2, 24)


@pytest.mark.parametrize('world', ['null', 'own', 'incremental'])
def test_known_time_direction_and_history_controls(configs, world):
    cfg, prior = configs
    spec, est = prior['models'], cfg['estimation']
    rng = np.random.default_rng(781)
    x = rng.normal(size=(6300, 8))
    y = rng.normal(size=(6300, 12))
    if world != 'null':
        y[4:, 4:] += y[:-4, :2] @ rng.normal(size=(2, 8))
    if world == 'incremental':
        y[4:, 4:] += 2 * x[:-4, :2] @ rng.normal(size=(2, 8))
    scale = _fit_scale(y[:3780], 1e-6)
    t = np.arange(180, 2340, 4)
    sx = d.context_features(x[3780:], t, spec['lags'], 120)
    lead = d.fit_lead(y[:3780], scale, x[:3780], y[:3780, :8], 4, spec, est, sx)
    sy = scale(y[3780:])
    pred = d.predict(lead, sx, sy, np.eye(12, 8), t, spec['lags'], est['arms_y_x_shifted'])
    risk = {k: np.mean((v-sy[t+4])**2) for k, v in pred.items()}
    if world == 'incremental':
        assert risk['y4_x4'] < .6 * min(risk['y4_past4'], risk['y8'])
        assert risk['y8_x8'] < .6 * min(risk['y8_past8'], risk['y8'])
    else:
        assert risk['y8_x8'] > .98 * risk['y8']
        if world == 'own':
            assert risk['y8'] < .8 * risk['x8']
        else:
            assert risk['x8'] > .98 * risk['ar']
    changed = sy.copy()
    changed[t[200]+1:] += 400
    poisoned = d.predict(lead, sx, changed, np.eye(12, 8), t, spec['lags'], est['arms_y_x_shifted'])
    for key in pred:
        np.testing.assert_array_equal(pred[key][:201], poisoned[key][:201])
    assert not np.array_equal(pred['ar'][201:], poisoned['ar'][201:])


def test_two_file_replay_matches_pi01_anchors_and_freezes(tmp_path, configs):
    cfg, prior = configs
    _, previous, _, _, origins, _ = d.inputs(cfg, d.code_digests())
    _, _, _, fit_cfg = d.parent.inputs(prior, d.code_digests())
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
                             **{f'{k}_panel_sha256': d.dev.io._panel_digest(ids) for k, ids in panels[fish].items()}})
    # Both runners must use the same transposed HDF5 layout: a row-major
    # reference changes floating-point reduction order in the fit statistics.
    refs = d.parent.run(tmp_path.resolve(), prior, previous, data, panels, fit_cfg, [])['fish']
    chart = d.fit_chart(x[:3780], y[:3780], previous)
    lags = prior['models']['lags']
    ledger = []
    out = d.run(tmp_path.resolve(), cfg, prior, previous, data, panels, origins, refs, ledger)
    assert [v['event'] for v in ledger[-5:]] == ['freeze_predictive_laws', 'release_heldout_targets',
                                                'release_heldout_targets', 'decode_slice', 'decode_slice']
    for row in out['fish']:
        assert row['prefix_prediction'] < 1e-9
        for h, lead in row['horizons'].items():
            assert len(lead['risk']) == 10
            assert lead['contrasts']['nested_vs_y']['delta'] == lead['risk']['y8'] - lead['risk']['y8_x8']
    altered = x[5040:].copy()
    altered[t[200]+1:] = 1e4
    for key, before in d.context_features(chart.latent(x[5040:]), t, lags, 120).items():
        after = d.context_features(chart.latent(altered), t, lags, 120)[key]
        np.testing.assert_array_equal(before[:201], after[:201])


def test_reject_changed_anchor_and_lock(configs):
    cfg, _ = configs
    with pytest.raises(d.DiagnosticError, match='replay mismatch'):
        d.summarize({'ar': np.ones(4)}, {}, 4, {'ar': 'ar'}, {'origin_loss_sha256': {'ar': 'wrong'}})
    with pytest.raises(d.DiagnosticError, match='lock'):
        d.validate_lock(cfg, {'schema': 'wrong', 'synthetic_verification': {}}, {}, {})


def test_one_fish_or_single_block_cannot_pass(configs):
    cfg, _ = configs
    ev = cfg['evaluation']
    def row(fish):
        return {'fish': fish, 'horizons': {'4': {'contrasts': {k: {'leave_one_out_delta': [1.]*4, 'delta': 1.}
                                                             for k in ev['pairs']}}}}
    rows = [row(f) for f in d.dev.FISH]
    assert d.decision(rows, ev)['stable_incremental_evidence']
    for key in ev['required'] + ev['guard']:
        rows[1] = row(d.dev.FISH[1])
        effect = rows[1]['horizons']['4']['contrasts'][key]
        if key in ev['required']:
            effect['leave_one_out_delta'][2] = 0.
        else:
            effect['delta'] = -1.
        assert not d.decision(rows, ev)['stable_incremental_evidence']

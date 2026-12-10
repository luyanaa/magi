"""Synthetic-only tests of the dynamical-capacity scaling experiment."""
from copy import deepcopy
from hashlib import sha256

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl4_b_zebrafish_dev as parent
from experiments.magi_hg_round import nl4_obs_zebrafish_dev as obs
from experiments.magi_hg_round import nl4_cap_zebrafish_dev as dev
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl4_a_models import _gle, _var, simulate, synthetic_law
from experiments.magi_hg_round.nl4_cap_models import ARMS, _gle_widened, fit_capacity, memory_spectrum


def test_memory_spectrum_rule():
    np.testing.assert_array_equal(memory_spectrum(4), [0.25, 0.5, 0.7, 0.8])
    for width in (8, 16):
        spectrum = memory_spectrum(width)
        tau = -1.0 / np.log(spectrum)
        assert tau[0] == pytest.approx(0.5, rel=0, abs=1e-15)
        assert tau[-1] == pytest.approx(16.0, rel=0, abs=1e-12)
        ratio = np.diff(np.log(tau))
        np.testing.assert_allclose(ratio, ratio[0], rtol=0, atol=1e-14)
        assert np.all(np.diff(spectrum) > 0) and np.all(spectrum < 1)


def test_gle_width4_bitwise_and_widened_coupling():
    synth = contract.pinned_json(contract.pinned_json(parent.PROTOCOL)['parents']['synthetic_protocol'])
    spec = dict(synth['training'])
    x = simulate(synthetic_law(synth, 'coupled_memory'), 300, np.random.default_rng(3))
    inherited = _gle(x, synth['warmup_frames'], spec)
    widened = _gle_widened(x, synth['warmup_frames'], spec, 4)
    for key in ('F', 'c', 'H', 'L', 'D'):
        np.testing.assert_array_equal(getattr(inherited.model, key), getattr(widened.model, key))
    g8 = _gle_widened(x, synth['warmup_frames'], spec, 8)
    np.testing.assert_array_equal(g8.model.F[8:, :8], np.eye(8))
    np.testing.assert_array_equal(np.diag(g8.model.F)[8:], memory_spectrum(8))
    g16 = _gle_widened(x, synth['warmup_frames'], spec, 16)
    np.testing.assert_array_equal(g16.model.F[8:, :8], np.tile(np.eye(8), (2, 1)))
    assert len(g16.model.F) == 24


def test_var_order8_companion_structure_and_deep_lag_recovery():
    """Constructive VAR(8) with diagonal first-lag dynamics plus one deep-lag channel pair.

    Channel 1 is white noise (no autocorrelation, so no leakage through shorter lags) and
    drives channel 0 only at lag 8: x_t[0] = 0.35 x_{t-8}[1] + small noise. An order-4 fit
    cannot capture this dependence at all while order-8 recovers it.
    """
    d, order, frames = 8, 8, 4000
    rng = np.random.default_rng(11)
    noise = 0.2 * np.eye(d)
    noise[0, 0] = 0.04
    x = np.zeros((frames, d))
    for t in range(order, frames):
        x[t] = rng.multivariate_normal(np.zeros(d), noise)
        x[t, 2:] += 0.7 * x[t - 1, 2:]
        x[t, 1] += rng.standard_normal()
        x[t, 0] += 0.35 * x[t - 8, 1]
    spec = {'ridge_relative': 0.001, 'eigenvalue_floor': 1e-6, 'radius_limit': 0.9999}
    fit8 = _var(x, 8, 64, spec)
    fit4 = _var(x, 4, 64, spec)
    F = fit8.model.F
    assert F.shape == (64, 64)
    np.testing.assert_array_equal(F[d:, :-d], np.eye(56))
    assert np.isfinite(F).all()
    top = F[:d, :64]
    deep = top[:, 7 * d:8 * d]
    assert abs(deep[0, 1] - 0.35) < 0.1
    lags_2_to_4 = top[:, d:4 * d]
    assert np.abs(lags_2_to_4).max() < 0.15
    assert fit4.model.F.shape == (32, 32)
    resid = {}
    for lag, fit in ((4, fit4), (8, fit8)):
        coef = fit.model.F[:d, :lag * d]
        feats = np.concatenate([x[order - j - 1:frames - j - 1] for j in range(lag)], axis=1)
        feats = feats[:frames - order]
        pred = feats @ coef.T + fit.model.c[:d]
        resid[lag] = np.square(x[order:, 0] - pred[:, 0]).mean()
    assert resid[8] < 0.5 * resid[4]


def _fixtures(root):
    cfg = contract.pinned_json(dev.PROTOCOL)
    obs_cfg = contract.pinned_json(obs.PROTOCOL)
    previous = contract.pinned_json(parent.PROTOCOL)
    synth = contract.pinned_json(previous['parents']['synthetic_protocol'])
    previous['information'].update(fit_frames=[0, 448], score_frames=[496, 624],
                                   unused_calibration_frames=[464, 476], embargo_frames=[[448, 464], [476, 496]])
    previous['evaluation'].update(horizon=12, nll_prefixes=[1, 4, 12], windows=3, draws=8, first_origin=527,
                                  bootstrap_block_windows=2, bootstrap_resamples=16)
    fit = {'training': deepcopy(synth['training']), 'warmup_frames': 32}
    fit['training']['em']['max_iterations'] = 2
    data, panels = {'fish': [], 'dataset': 'traces', 'dtype': 'float32'}, {}
    for i, fish in enumerate(parent.FISH):
        rng = np.random.default_rng(53 + i)
        x = simulate(synthetic_law(synth, 'coupled_memory'), 624, rng)
        cx = x @ rng.normal(size=(8, 44)) + 0.4 * rng.normal(size=(len(x), 44))
        probe = cx @ rng.normal(size=(44, 48)) + 0.2 * rng.normal(size=(len(x), 48))
        blob = np.column_stack((cx, probe)).T.astype('float32')
        blob[:, 448:496] = np.nan
        path = root / fish / 'traces.h5'
        path.parent.mkdir(parents=True)
        with h5py.File(path, 'w') as hf:
            hf['traces'] = blob
        ids = {'context': list(range(44)), 'probe': list(range(44, 92))}
        panels[fish] = ids
        data['fish'].append({'id': fish, 'file': f'{fish}/traces.h5', 'shape': list(blob.shape),
                             'traces_sha256': sha256(path.read_bytes()).hexdigest(),
                             **{f'{role}_panel_sha256': parent.io._panel_digest(group)
                                for role, group in ids.items()}})
    return cfg, obs_cfg, previous, data, panels, fit


def test_two_fish_replay_preserves_reference_scores_and_probe_isolation(tmp_path):
    root = tmp_path.resolve()
    cfg, obs_cfg, previous, data, panels, fit = _fixtures(root)
    b_rows = parent._run(root, previous, data, panels, fit, [])['fish']
    ob_rows = obs._run(root, obs_cfg, previous, data, panels, fit, b_rows, [])['fish']
    references = []
    for b_row, ob_row in zip(b_rows, ob_rows, strict=True):
        a_row = {'fish': b_row['fish'],
                 'per_origin': {arm: b_row['per_origin']['ar4'] for arm in ('ar1', 'ar2', 'm1', 'm3')}}
        references.append({'fish': b_row['fish'], 'obs': ob_row, 'nl4b': b_row, 'nl4a': a_row})
    ledger = []
    result = dev._run(root, cfg, previous, data, panels, fit, references, ledger)
    release = next(i for i, e in enumerate(ledger) if e['event'] == 'release_heldout_targets')
    assert tuple(e['fish'] for e in ledger[:release] if e['event'] == 'freeze_predictive_laws') == parent.FISH
    dims = {'ar8': 64, 'ar16': 128, 'free16': 16, 'free24': 24, 'mem8x8': 16, 'mem8x16': 24,
            'free12': 12, 'mem8x4_corrected': 12, 'ar4': 32, 'sp': 8}
    for row in result['fish']:
        fish = row['fish']
        assert max(row['reference_replay_nl4b_max_abs_error'].values()) < 1e-12
        assert max(row['reference_replay_nl4obs_max_abs_error'].values()) < 1e-12
        assert [(e['phase'], e['role']) for e in ledger if e['event'] == 'decode_slice' and e['fish'] == fish] == [
            ('fit', 'context'), ('fit', 'probe'), ('score', 'context'), ('score', 'probe')]
        assert {name: row['fit'][name]['state_dimension'] for name in ARMS} == dims
        for key in ('free24_over_free12', 'ar8_over_ar4', 'mem8x8_over_mem8x4_corrected',
                    'mem8x16_over_mem8x4_corrected', 'free16_over_mem8x8', 'free24_over_mem8x16'):
            assert key in row['comparisons']
        assert any(k.startswith('lag:') for k in row['ladder_increments'])
    decision = result['decision']
    assert set(decision) == {'capacity_scaling_pass', 'lag_scaling_pass', 'memory_width_pass',
                             'structure_at_capacity_pass'}


def test_gate_independence():
    cfg = contract.pinned_json(dev.PROTOCOL)['decision']

    def margin(nll, es):
        return {'nll55': {'gain': nll, 'window_block_percentiles_95': [nll / 2, 2 * nll]},
                'path_es_gain_percent': {'gain': 1., 'window_block_percentiles_95': [es, 2.]}}

    passing = {key: margin(0.002, -0.5) for key in (
        'free24_over_free12', 'ar8_over_ar4', 'mem8x8_over_mem8x4_corrected', 'mem8x16_over_mem8x4_corrected',
        'free16_over_mem8x8', 'free24_over_mem8x16')}
    row = {'comparisons': passing}
    decision = dev._decision([row, deepcopy(row)], cfg)
    assert all(decision.values())
    cases = [('free24_over_free12', 'capacity_scaling_pass'), ('ar8_over_ar4', 'lag_scaling_pass'),
             ('mem8x8_over_mem8x4_corrected', 'memory_width_pass'), ('free24_over_mem8x16', 'structure_at_capacity_pass')]
    for broken, gate in cases:
        other = deepcopy(row)
        other['comparisons'][broken] = margin(0.0005, -0.5)
        result = dev._decision([row, other], cfg)
        assert not result[gate]
        assert all(value for key, value in result.items() if key != gate)
    weak_es = deepcopy(row)
    weak_es['comparisons']['free24_over_free12'] = margin(0.002, -1.5)
    weak_es['comparisons']['free24_over_free12']['path_es_gain_percent']['window_block_percentiles_95'][0] = -1.5
    assert not dev._decision([weak_es, deepcopy(weak_es)], cfg)['capacity_scaling_pass']
    one_fish_only = deepcopy(row)
    one_fish_only['comparisons']['mem8x16_over_mem8x4_corrected'] = margin(0.0005, 0.)
    assert not dev._decision([row, one_fish_only], cfg)['memory_width_pass']


def test_pinned_contract_rejects_changed_fish_and_source():
    cfg = contract.pinned_json(dev.PROTOCOL)
    digests = dev.code_digests()
    dev.input_contract(cfg, digests)
    with pytest.raises(DiagnosticError, match='scope'):
        dev.input_contract({**cfg, 'fish': ['unregistered']}, digests)
    digests[parent.LOCAL + 'nl4_b_models.py'] = 'replaced'
    with pytest.raises(DiagnosticError, match='chain'):
        dev.input_contract(cfg, digests)

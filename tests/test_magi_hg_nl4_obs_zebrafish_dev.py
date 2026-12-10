"""Synthetic-only tests of the width experiment and the isolated fit correction."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import h5py
import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl4_b_zebrafish_dev as parent
from experiments.magi_hg_round import nl4_obs_zebrafish_dev as dev
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl2_statespace import stationary_mean_cov
from experiments.magi_hg_round.nl4_a_models import filtered_next, independent, simulate, synthetic_law
from experiments.magi_hg_round.nl4_a_scoring import ChartPath, ProbeMap
from experiments.magi_hg_round.nl4_obs_models import _memory_variances, fit_wide_emission


def test_constrained_variance_matches_squared_residual():
    # Population moments for r'=.8*z+.6*r+noise, evaluated with fixed C=1.
    next_var = np.array([0.8**2 + 0.6**2 + 0.2])
    gram = np.eye(3)
    cross = np.array([[0.8, 0.6, 0.]])
    row = np.array([[1., 0.6, 0.]])
    fixed, shortcut = _memory_variances(next_var, gram, cross, row, 1)
    np.testing.assert_allclose(fixed, [0.2 + (0.8 - 1.)**2], atol=1e-14, rtol=0)
    np.testing.assert_allclose(shortcut, [0.04], atol=1e-14, rtol=0)


def test_nested_assimilation_matches_dense_conditioning_with_correlated_noise():
    base = independent(np.array([[0.8, 0.2], [0., 0.6]]), np.array([0.1, -0.2]), np.array([[1., 0.]]),
                       0.3 * np.eye(2), np.array([[0.7]]))
    rng = np.random.default_rng(133)
    generating = independent(base.F, base.c, np.array([[1., 0.], [1.2, 0.6], [-0.6, 0.7]]),
                             0.3 * np.eye(2), np.array([[0.7, 0., 0.], [0.6, 0.22, 0.], [-0.5, 0., 0.30]]))
    x = simulate(generating, 420, rng)
    x[:, 1:] += [0.7, -0.5]
    wide, bias = fit_wide_emission(x, base, 0.001, 1e-6)
    Q, R = base.L @ base.L.T, wide.D @ wide.D.T
    np.testing.assert_array_equal(wide.F, base.F)
    np.testing.assert_allclose(wide.L @ wide.L.T, Q, atol=1e-14, rtol=0)
    np.testing.assert_allclose(R[:1, :1], base.D @ base.D.T, atol=1e-14, rtol=0)
    assert abs(R[1, 0]) > 0.1
    mu, P = stationary_mean_cov(base.F, base.c, Q)
    v = np.r_[0.4, np.array([2.1, 0.7]) - bias]
    for width in (1, 2, 3):
        H = wide.H[:width]
        gain = np.linalg.solve(H @ P @ H.T + R[:width, :width], H @ P).T
        true_mu = base.F @ (mu + gain @ (v[:width] - H @ mu)) + base.c
        true_P = base.F @ (P - gain @ H @ P) @ base.F.T + Q
        mean, cov = filtered_next(replace(wide, H=H, D=wide.D[:width]), v[None, :width])
        np.testing.assert_allclose(mean[0], true_mu, atol=1e-12, rtol=0)
        np.testing.assert_allclose(cov[0], true_P, atol=1e-12, rtol=0)
    core_variance = filtered_next(base, v[None, :1])[1][0, 0, 0]
    assert cov[0, 0, 0] < core_variance - 1e-4


def test_nested_path_energy_matches_explicit_probe_draws():
    rng = np.random.default_rng(45)
    n, h, d, p = 8, 3, 4, 6
    chart = rng.standard_normal((40, d))
    probe = ProbeMap.fit(chart, chart @ rng.standard_normal((d, p)) + 0.1 * rng.standard_normal((40, p)), 0.001)
    target = rng.standard_normal((h, p))
    fc = ChartPath(rng.normal(size=(h, d)), np.eye(h * d) * 0.4)
    normals, eps = dev._draws(rng, n, h, 2, d, p)
    np.testing.assert_array_equal(normals[d].reshape(n, h, d)[:, :, :2].reshape(n, -1), normals[2])
    samples = (normals[d] @ np.linalg.cholesky(fc.cov).T + fc.mean.ravel()).reshape(n, h, d)
    samples = (samples @ probe.slope + eps * probe.sd).reshape(n, -1)
    brute = (cdist(samples, target.reshape(1, -1)).mean() - 0.5 * pdist(samples).mean()) / np.sqrt(target.size)
    assert dev._energy(target, probe, normals[d], eps).score(fc, probe) == pytest.approx(brute, abs=1e-13)


def _fixtures(root):
    cfg = contract.pinned_json(dev.PROTOCOL)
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
                             **{f'{role}_panel_sha256': parent.io._panel_digest(group) for role, group in ids.items()}})
    return cfg, previous, data, panels, fit


def test_two_fish_replay_preserves_reference_scores_and_probe_isolation(tmp_path):
    root = tmp_path.resolve()
    cfg, previous, data, panels, fit = _fixtures(root)
    archived = parent._run(root, previous, data, panels, fit, [])['fish']
    ledger = []
    result = dev._run(root, cfg, previous, data, panels, fit, archived, ledger)
    release = next(i for i, e in enumerate(ledger) if e['event'] == 'release_heldout_targets')
    assert tuple(e['fish'] for e in ledger[:release] if e['event'] == 'freeze_predictive_laws') == parent.FISH
    for row, prior in zip(result['fish'], archived, strict=True):
        fish = row['fish']
        assert max(row['reference_max_abs_error'].values()) < 1e-12
        assert row['oracle_mse']['32'] < row['oracle_mse']['8']
        assert [(e['phase'], e['role']) for e in ledger if e['event'] == 'decode_slice' and e['fish'] == fish] == [
            ('fit', 'context'), ('fit', 'probe'), ('score', 'context'), ('score', 'probe')]
        assert row['fit']['mem8x4_corrected']['fit_loglik_trace'][0] == prior['fit']['mem8x4']['fit_loglik_trace'][0]
        assert 'wide32_obs32_over_wide32_obs8' in row['comparisons']


def test_output_and_additional_information_are_independent_gates():
    cfg = contract.pinned_json(dev.PROTOCOL)['decision']
    def margin(nll, es):
        return {'nll55': {'gain': nll, 'window_block_percentiles_95': [nll / 2, 2 * nll]},
                'path_es_gain_percent': {'gain': 1., 'window_block_percentiles_95': [es, 2.]}}
    comparisons = {f'wide32_obs32_over_{base}': margin(0.002, -0.5) for base in cfg['historical_baselines']}
    comparisons['wide32_obs8_over_free12'] = margin(0.002, -1.01)
    comparisons['wide32_obs32_over_wide32_obs8'] = margin(0.0009, 1.)
    comparisons.update({k: margin(0.00001, 0.) for k in (
        'mem8x4_corrected_over_mem8x4', 'mem8x4_corrected_over_core8',
        'free12_over_mem8x4_corrected', 'ar4_over_mem8x4_corrected')})
    row = {'comparisons': comparisons, 'oracle_comparisons': {'32_over_8': {
        'gain': 10., 'window_block_percentiles_95': [5., 15.]}}}
    first = dev._decision([row, deepcopy(row)], cfg)
    assert first['joint_forecast_pass'] and first['oracle_headroom_pass']
    assert not first['output_redesign_pass'] and not first['added_conditioning_pass']
    other = deepcopy(row)
    other['comparisons']['wide32_obs32_over_ar4'] = margin(0.0009, 0.)
    assert not dev._decision([row, other], cfg)['joint_forecast_pass']


def test_pinned_contract_rejects_changed_fish_and_source():
    cfg = contract.pinned_json(dev.PROTOCOL)
    digests = dev.code_digests()
    dev.input_contract(cfg, digests)
    with pytest.raises(DiagnosticError, match='scope'):
        dev.input_contract({**cfg, 'fish': ['unregistered']}, digests)
    digests[parent.LOCAL + 'nl4_b_models.py'] = 'replaced'
    with pytest.raises(DiagnosticError, match='chain'):
        dev.input_contract(cfg, digests)

"""Synthetic-only tests of the nonlinear chart/emission experiment."""
from copy import deepcopy
from hashlib import sha256

import h5py
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl4_b_zebrafish_dev as parent
from experiments.magi_hg_round import nl4_obs_zebrafish_dev as obs
from experiments.magi_hg_round import nl5_nonlin_zebrafish_dev as dev
from experiments.magi_hg_round import nl5_kernel as kernel
from experiments.magi_hg_round.nl0_residual_diagnostics import DiagnosticError
from experiments.magi_hg_round.nl4_a_models import simulate, synthetic_law


def test_kernel_gaussian_mean_matches_monte_carlo():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((200, 8))
    kr = kernel.KernelRidgeReadout(x, rng.standard_normal((200, 3)), 0.06, 0.1, 1e-4)
    mu = x.mean(axis=0) + 0.1
    a = rng.standard_normal((8, 8))
    cov = a @ a.T / len(x) + np.eye(8)
    mc = kr(rng.multivariate_normal(mu, cov, 100000)).mean(axis=0)
    assert np.max(np.abs(kr.expected(mu, cov) - mc)) < 5e-3
    huge = cov * 4000
    assert np.isfinite(kr.expected(mu, huge)).all()


def test_kernel_pca_determinism_and_out_of_sample_centering():
    rng = np.random.default_rng(11)
    train = rng.standard_normal((400, 16))
    sigma, gamma = kernel.median_gamma(train, 7)
    first, second = kernel.KernelPCAChart(train, gamma, 4, 1e-6), kernel.KernelPCAChart(train, gamma, 4, 1e-6)
    z = first.transform(train)
    assert np.allclose(z, second.transform(train), atol=0.0, rtol=0.0)
    assert np.allclose(z.std(axis=0), 1.0, atol=1e-8)
    probe = rng.standard_normal((9, 16))
    assert np.allclose(first.transform(probe), second.transform(probe), atol=0.0, rtol=0.0)


def test_kernel_oracle_recovers_nonlinear_map_linear_cannot():
    rng = np.random.default_rng(13)
    x = rng.standard_normal((1200, 12))
    nonlinear = np.column_stack((np.sin(x[:, 0] * x[:, 1]), x[:, 2] ** 2 - 1.0, x[:, 3]))
    noise = 0.01 * rng.standard_normal(nonlinear.shape)
    slope, shift = kernel.affine_oracle_fit(x, nonlinear + noise, 1e-3)
    linear_err = float(np.square(nonlinear + noise - (x @ slope + shift)).mean())
    lam = kernel.gcv_select(kernel.gram(x, x, 0.05), nonlinear + noise - (nonlinear + noise).mean(axis=0),
                            dev.GCV_GRID)
    kr = kernel.KernelRidgeReadout(x, nonlinear + noise, 0.05, lam, 1e-4)
    kernel_err = float(np.square(nonlinear + noise - kr(x)).mean())
    assert kernel_err < 0.3 * linear_err


def test_stream_width_nesting_preserves_width8_prefix():
    rng = np.random.default_rng(np.random.SeedSequence([5, 0, 5, 100]))
    narrow, noise, nested = dev._draw_narrow_noise_nested(rng, 4, 12, 24) \
        if hasattr(dev, '_draw_narrow_noise_nested') else (None, None, None)
    normals_by_width, noise = obs._draws(rng, 4, 12, 8, 32, 3)
    ref8 = normals_by_width[8]
    prefix = normals_by_width[32].reshape(4, 12, 32)[:, :, :8].reshape(4, -1)
    assert np.allclose(prefix, ref8, atol=0.0, rtol=0.0)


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
                             **{f'{role}_panel_sha256': parent.io._panel_digest(group)
                                for role, group in ids.items()}})
    return cfg, previous, data, panels, fit


def test_two_fish_replay_preserves_nl4b_reference_and_isolation(tmp_path):
    root = tmp_path.resolve()
    cfg, previous, data, panels, fit = _fixtures(root)
    b_rows = parent._run(root, previous, data, panels, fit, [])['fish']
    references = [{'fish': row['fish'], 'nl4b_free12': np.asarray(row['per_origin']['free12'])}
                  for row in b_rows]
    ledger = []
    result = dev._run(root, cfg, previous, data, panels, fit, references, ledger)
    release = next(i for i, e in enumerate(ledger) if e['event'] == 'release_heldout_targets')
    assert tuple(e['fish'] for e in ledger[:release] if e['event'] == 'freeze_predictive_laws') == parent.FISH
    for row in result['fish']:
        fish = row['fish']
        assert row['reference_replay_nl4b_max_abs_error'] < 1e-12
        assert [(e['phase'], e['role']) for e in ledger if e['event'] == 'decode_slice' and e['fish'] == fish] == [
            ('fit', 'context'), ('fit', 'probe'), ('score', 'context'), ('score', 'probe')]
        assert {name: row['fit'][name]['state_dimension'] for name in dev.CHARTS} == {
            'lin8': 12, 'lin16': 20, 'lin32': 36, 'kpca8': 12}
        assert set(row['per_origin']) == set(dev.AFFINE_ARMS)
        assert set(row['per_origin_kernel']) == set(dev.KERNEL_ARMS)
        assert set(row['oracle_mse']) == {'lin8', 'lin32', 'raw512', 'ker_pc32', 'ker_raw512'}
        for key in ('path_es', 'probe_mse'):
            series = np.asarray(row['per_origin_kernel']['lin8_ker'])[:, 0 if key == 'path_es' else 1]
            assert np.isfinite(series).all()
    decision = result['decision']
    assert set(decision) >= {'chart_nonlinearity_pass', 'emission_nonlinearity_pass',
                             'oracle_information_pass', 'descriptive_reading'}
    for row, oracle in zip(result['fish'], result['oracle_comparisons'], strict=True):
        assert row['fish'] == oracle['fish']


def _fabricated_comparison(fish, es_gain, mse_q025):
    return {'fish': fish,
            'path_es_gain_percent': {'gain': es_gain, 'window_block_percentiles_95': [es_gain * 0.5, es_gain * 1.5]},
            'probe_mse_gain_percent': {'gain': mse_q025, 'window_block_percentiles_95': [mse_q025, mse_q025 + 1.0]}}


def test_gate_independence():
    cfg = contract.pinned_json(dev.PROTOCOL)['decision']

    def effects(fish_values):
        out = {}
        for key in ('kpca8_aff_over_lin8_aff', 'kpca8_aff_over_lin32_aff',
                    'lin8_ker_over_lin8_aff', 'kpca8_ker_over_kpca8_aff'):
            es, mse = fish_values[0] if key.startswith('kpca8_aff') else fish_values[1]
            out[key] = [_fabricated_comparison(fish, es, mse) for fish in parent.FISH]
        return out

    oracle_ok = [{'fish': f, 'ker_raw512_over_raw512': {'gain': 20.0, 'window_block_percentiles_95': [5.0, 40.0]}}
                 for f in parent.FISH]
    oracle_fail = [{'fish': f, 'ker_raw512_over_raw512': {'gain': 3.0, 'window_block_percentiles_95': [1.0, 6.0]}}
                   for f in parent.FISH]
    passing = effects(((15.0, 2.0), (15.0, 2.0)))
    decision = dev._decision(passing, oracle_ok, cfg)
    assert decision['chart_nonlinearity_pass'] and decision['emission_nonlinearity_pass']
    assert decision['oracle_information_pass'] and decision['descriptive_reading'] == 'chart_and_emission_nonlinearity'
    one_fish = {key: [items[0], _fabricated_comparison(parent.FISH[1], 1.0, 0.5)] for key, items in passing.items()}
    decision = dev._decision(one_fish, oracle_ok, cfg)
    assert not decision['chart_nonlinearity_pass'] and not decision['emission_nonlinearity_pass']
    decision = dev._decision(passing, oracle_fail, cfg)
    assert not decision['oracle_information_pass']
    negative_mse = effects(((15.0, -3.0), (15.0, 2.0)))
    assert not dev._decision(negative_mse, oracle_ok, cfg)['chart_nonlinearity_pass']
    only_chart = effects(((15.0, 2.0), (1.0, 0.5)))
    decision = dev._decision(only_chart, oracle_ok, cfg)
    assert decision['chart_nonlinearity_pass'] and not decision['emission_nonlinearity_pass']
    assert decision['descriptive_reading'] == 'nonlinearly_linearizable_dynamics_linear_emission'
    only_emission = effects(((1.0, 0.5), (15.0, 2.0)))
    decision = dev._decision(only_emission, oracle_fail, cfg)
    assert not decision['chart_nonlinearity_pass'] and decision['emission_nonlinearity_pass']
    assert decision['descriptive_reading'] == 'nonlinear_probe_encoding_on_linear_dynamics'


def test_pinned_contract_rejects_changed_source():
    cfg = contract.pinned_json(dev.PROTOCOL)
    digests = dev.code_digests()
    import json
    cap_lock = json.loads((contract.ROOT / cfg['parents']['execution_lock']['path']).read_bytes())
    lock = {**cap_lock, 'schema': dev.LOCK_SCHEMA, 'protocol': dev.PROTOCOL, 'fish': list(parent.FISH),
            'result_path': cfg['artifacts']['result'], 'code_sha256': digests,
            'runtime': parent.runtime_identity(),
            'synthetic_verification': {**cap_lock['synthetic_verification'], 'files': list(dev.TESTS)}}
    with pytest.raises(DiagnosticError, match='execution lock'):
        dev.validate_lock(cfg, {**lock, 'blind_6': True}, digests, parent.runtime_identity())
    dev.validate_lock(cfg, lock, digests, parent.runtime_identity())
    broken = dict(digests)
    broken['experiments/magi_hg_round/nl4_b_models.py'] = '0' * 64
    with pytest.raises(DiagnosticError, match='chain changed'):
        dev.input_contract(cfg, broken)

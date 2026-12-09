"""Exercise timing shifts and information boundaries without the registered seeds."""
from copy import deepcopy
from dataclasses import replace
import sys

import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import nl0_quality_timing as timing


@pytest.fixture
def miniature():
    protocol = contract.pinned_json(timing.PROTOCOL)
    parent = contract.pinned_json(protocol['parents']['synthetic_protocol'])
    parent['information'].update(fit_frames=[0, 160], embargo_frames=[160, 176],
                                 development_calibration_frames=[176, 320],
                                 prefix_perturbation_offsets=[20, 56, 100])
    parent['diagnostics']['min_fit_bin_count'] = 8
    return protocol, parent


def test_pair_changes_only_the_scale_index_for_each_probe_draw(miniature):
    protocol, parent = miniature
    seed = 2543
    worlds, _ = timing._generate_pair(parent, protocol['design'], seed)
    first, second = (worlds[k] for k in (timing.ORIGIN, timing.TARGET))
    np.testing.assert_array_equal(first.context, second.context)
    np.testing.assert_array_equal(first.quality, second.quality)
    g = parent['generator']
    burn, delivered = g['burn_in'], len(first.context)
    rng = np.random.default_rng(seed)
    rng.standard_normal((burn + delivered, 2))
    shock = rng.standard_normal((burn + delivered, 2))[burn+1:]
    noiseless = first.context[1:] @ np.asarray(g['probe_map_rows'])
    q = first.quality > 0
    lo, hi = g['quality_noise']['probe_sd_by_sign']
    np.testing.assert_allclose(first.probe[1:], noiseless + shock * np.where(q[:-1], hi, lo)[:, None], atol=1e-14, rtol=0)
    np.testing.assert_allclose(second.probe[1:], noiseless + shock * np.where(q[1:], hi, lo)[:, None], atol=1e-14, rtol=0)
    flipped = q[1:] != q[:-1]
    assert flipped.any()
    np.testing.assert_array_equal(first.probe[1:][~flipped], second.probe[1:][~flipped])


def test_causal_and_released_quality_paths_use_separate_information(miniature):
    protocol, parent = miniature
    worlds, _ = timing._generate_pair(parent, protocol['design'], 3011)
    cfg = parent['diagnostics']
    causal = timing._measure(worlds[timing.TARGET], parent['information'], cfg)
    assert (causal.scores['fit_origins'], causal.scores['calibration_origins']) == (156, 140)
    assert len(causal.scores['prefix']['checks']) == 11 and causal.scores['embargo']['scores_unchanged']
    held = causal.prediction
    assert held.origins[-1] == len(causal.calibration.quality)-1
    score_snapshot = deepcopy(causal.scores)
    mean_snapshot = held.means['full'].copy()
    released = timing._retrospective(causal, cfg)
    assert released['fit_target_quality_median'] == float(np.median(causal.train.quality[4:]))
    assert released['pooled_nll_per_probe'] == score_snapshot['gaussian_nll_per_probe']['pooled']
    changed_quality = 2*released['fit_target_quality_median'] - causal.calibration.quality
    alternative = timing._retrospective(replace(causal, calibration=replace(causal.calibration, quality=changed_quality)), cfg)
    assert alternative['gaussian_nll_per_probe'] != pytest.approx(released['gaussian_nll_per_probe'])
    assert causal.scores == score_snapshot
    np.testing.assert_array_equal(held.means['full'], mean_snapshot)


def test_released_nll_reuses_fit_median_and_pooled_shrinkage(miniature):
    _, parent = miniature
    cfg = {**parent['diagnostics'], 'min_fit_bin_count': 2}
    fit_error = np.array([[-1.], [1.], [-3.], [3.]])
    error = np.array([[1.], [3.], [3.]])
    nll, cut, support = timing._target_covariance_score(fit_error, np.array([-2., -1., 1., 2.]),
                                                      error, np.array([-0.5, 0.1, 0.3]), cfg)
    var = np.array([1.32, 8.68, 8.68])
    expected = 0.5 * (np.log(2*np.pi) + np.mean(np.log(var) + error[:, 0]**2/var))
    assert nll == pytest.approx(expected)
    assert cut == 0 and support == [2, 2]


def test_frozen_pattern_requires_the_same_five_seed_pairs(miniature):
    protocol, _ = miniature
    # Different failing pairs for the delivered floor, target floor crossing, and retrospective recovery.
    def report(gain):
        return {'metrics': {timing.GAIN: gain, timing.STATE: 0.02}}

    rows = [{'seed': seed, 'pairing': {'pass': True}, 'causal': {
        timing.ORIGIN: report(0.059 if i == 0 else 0.08),
        timing.TARGET: report(0.060 if i == 1 else 0.04)},
        'retrospective': {'gain': 0.059 if i == 2 else 0.10}}
        for i, seed in enumerate(protocol['design']['seeds'])]
    summary = timing._summarize(protocol, rows)
    assert summary['timing_pattern_passes'] == 3 and summary['interpretation'] == 'unresolved'
    rows[0]['causal'][timing.ORIGIN] = report(0.060)
    rows[2]['retrospective']['gain'] = 0.060
    summary = timing._summarize(protocol, rows)
    assert summary['timing_pattern_passes'] == 5 and summary['interpretation'] == 'timing_attenuation_supported'
    assert summary['causal_reference_by_world'][timing.TARGET]['passes'] == 1
    # A failed isolated reference still blocks interpretation when five pairs otherwise match.
    rows[1]['retrospective'] = {'engineering_failure': 'inadequate reference support'}
    summary = timing._summarize(protocol, rows)
    assert summary['timing_pattern_passes'] == 5 and summary['interpretation'] == 'engineering_failure'


@pytest.mark.parametrize('dangling_link', [False, True])
def test_cli_preserves_an_existing_archive(tmp_path, monkeypatch, dangling_link):
    out = tmp_path / 'timing-result.json'
    missing = tmp_path / 'missing.json'
    if dangling_link:
        out.symlink_to(missing)
    else:
        out.write_bytes(b'archived')
    monkeypatch.setattr(contract, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['nl0_quality_timing'])
    monkeypatch.setattr(timing, '_load', lambda: ({'artifacts': {'future_results': out.name}}, {}, {}))
    with pytest.raises(FileExistsError, match='Refusing overwrite'):
        timing.main()
    if dangling_link:
        assert out.is_symlink() and not missing.exists()
    else:
        assert out.read_bytes() == b'archived'

"""Deterministic unit checks for the separated synthetic calibration lanes."""
import numpy as np
import pytest

from experiments.magi_hg_round import nl3_row9_nll_calibration as nll
from experiments.magi_hg_round import nl3_row9_path_es_calibration as es
from experiments.magi_hg_round.launch_contract import pinned_json
from experiments.magi_hg_round.nl3_row9_calibration import PROTOCOL


def test_null_rank_calibration_does_not_declare_at_a_tied_cutoff():
    null = np.array([0.0] * 37 + [0.008, 0.010])
    assert nll._rank_p(null, 0.008) == pytest.approx(0.075)
    assert nll._rank_p(null, np.nextafter(0.008, np.inf)) == pytest.approx(0.05)


def test_probe_covariance_preserves_cross_frame_blocks():
    factor = np.array([[1.2, 0.0, 0.0, 0.0], [0.2, 0.9, 0.0, 0.0],
                       [0.8, 0.1, 0.4, 0.0], [-0.3, 0.4, 0.1, 0.5]])
    covariance = factor @ factor.T
    readout = np.array([[1.1, -0.3], [0.4, 0.5], [-0.8, 1.3]])
    noise = np.array([0.03, 0.05, 0.08])
    full = np.kron(np.eye(2), readout)
    expected = full @ covariance @ full.T + np.diag(np.tile(noise, 2))
    np.testing.assert_allclose(es._project_covariance(covariance, readout, noise), expected, atol=1e-12)


def test_heldout_noise_change_cannot_move_calibration_cutoff():
    cfg = pinned_json(PROTOCOL)
    cfg['generator'].update(fit_frames=144, score_frames=80, score_warmup_frames=8)
    rules = cfg['nll']
    rules['fit']['max_iterations'] = 2
    rules['alpha'] = 0.25
    rules['calibration']['replicates'] = 3
    rules['validation'] = [{**rules['validation'][0], 'replicates': 2}]
    matched = nll.run(cfg, jobs=1)
    rules['validation'][0]['measurement_multiplier'] = 2.0
    shifted = nll.run(cfg, jobs=1)
    assert matched['null_calibration'] == shifted['null_calibration']
    assert matched['validation'][0]['trials'][0]['margin'] != shifted['validation'][0]['trials'][0]['margin']


def test_probe_path_oracle_distinguishes_equivalence_from_color():
    cfg = pinned_json(PROTOCOL)
    cfg['generator'].update(score_frames=60, score_warmup_frames=7)
    plan = cfg['path_es']
    plan.update(path_frames=3, readout_channels=4, replicates_per_world=2,
                worlds=[plan['worlds'][0], plan['worlds'][-1]])
    white, color = es.run(cfg, jobs=1)['worlds']
    assert white['null_control_max_error'] < 1e-12
    assert white['summary']['modes']['shared_64x16']['draw_rmse'] < 1e-12
    assert color['summary']['oracle_mean_gain'] > 1e-5
    assert color['summary']['modes']['independent_8x4']['draw_rmse'] > 0.0
    assert color['summary']['realized_truth_rmse']['16'] > 0.0

"""Analytic and bounded synthetic checks of the new truth-window calibration."""
import numpy as np
import pytest

from experiments.magi_hg_round.launch_contract import pinned_json
from experiments.magi_hg_round.nl2_statespace import augmented_system, kalman_filter
from experiments.magi_hg_round import nl3_row9_path_es_independent_windows as es
from experiments.magi_hg_round.nl3_row9_synthetic import _parameters


def test_batched_norm_matches_adaptive_with_different_locations():
    law = es._GaussianNorm(np.array([[1.5, 0.6], [0.6, 0.9]]), 96)
    locations = np.array([[0.0, 0.0], [1.5, -0.75], [-5.0, 2.0]])
    np.testing.assert_allclose(law.at(locations), [law.adaptive.at(mu) for mu in locations],
                               atol=1e-11, rtol=0.0)


def test_conditioning_batch_keeps_histories_separate():
    cfg = pinned_json(es.PROTOCOL)
    parent = pinned_json(cfg['parent_synthetic_protocol'])
    _, true = _parameters(parent, 0.8)
    model = augmented_system(true, 1e-6)
    history = np.random.default_rng(13).normal(size=(18, 4, 8))
    schedule, _ = es._filter_schedule(model, len(history), 8)
    batched = es._condition(model, schedule, history)
    independent = [kalman_filter(history[:, i], model).filt_mean[-1] for i in range(history.shape[1])]
    np.testing.assert_allclose(batched, independent, atol=1e-12, rtol=0.0)


def test_scaled_window_curve_retains_exact_null_and_positive_oracle():
    cfg = pinned_json(es.PROTOCOL)
    parent = pinned_json(cfg['parent_synthetic_protocol'])
    cfg.update(history_frames=10, path_frames=4, truth_windows_per_trial=[2, 4], batch_windows=2,
               shared_draws_per_window=8, worlds=[{**w, 'replicates': 3} for w in cfg['worlds'][::3]])
    white, color = es.run(cfg, parent, jobs=1)['worlds']
    assert white['null_control_max_error'] < 1e-12
    assert color['pooled_expected_gain'] > 0.0
    assert color['budgets']['2']['history_subset_rmse'] > 0.0
    assert color['budgets']['4']['history_subset_rmse'] == pytest.approx(0.0, abs=1e-12)
    assert color['budgets']['4']['truth_rmse'] > 0.0

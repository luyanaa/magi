"""Causal release assumptions and frozen within-run output contract."""
import numpy as np
import pytest

from experiments.magi_hg_round import h0_t_msc_assay as study, launch_contract as contract
from experiments.magi_hg_round.h0_hcptrt_projection import AuditError

PIN = {'path': 'results/magi_hg/h0_t_msc_v1_protocol.json',
       'sha256': '969fc96dfc20c4e4c859ce924783a2c8bce68b3dc6b344cf4b5f94668e99e415'}


def test_embargo_invisible_and_missing_frame_not_treated_as_adjacent():
    cfg = contract.pinned_json(PIN)
    values = 100 + np.random.default_rng(20261706).normal(size=(818, 100))
    values[100] = np.nan
    values[500, :5] = np.nan
    a = study.score_run(values, cfg, 0)
    values[324:354] = 1e12
    b = study.score_run(values, cfg, 0)
    assert a == b
    assert a['origins'] == a['planned_origins'][1:]
    assert a['arms']['raw_slow_drift']['adjacent_fit_pairs'] == 297
    assert a['causality_audit']['compared_origins'] == 8
    for arm in a['arms'].values():
        assert set(arm['models']['pca_ou_32']['mse_by_h_tr']) == {'1', '2', '4', '8', '16'}
        assert arm['models']['pca_ou_32']['obs_oracle']['path_es'] < arm['models']['train_mean']['generation']['path_es']


def test_insufficient_complete_windows_do_not_change_the_grid():
    cfg = contract.pinned_json(PIN)
    values = np.ones((818, 100))
    values[490:490 + 9*20] = np.nan
    with pytest.raises(AuditError, match='eight complete common'):
        study.score_run(values, cfg, 0)


def test_diagonal_forecast_open_loop_powers_and_center():
    start = np.array([[6.0, -4.0]])
    model = study.Model(start, np.array([2.0, 0.0]), np.array([.5, .75]))
    np.testing.assert_array_equal(study._path_means(model, 3)[0], [[4., -3.], [3., -2.25], [2.5, -1.6875]])

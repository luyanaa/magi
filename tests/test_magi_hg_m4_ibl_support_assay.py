"""Physical-rate labels, rank recovery and strict suffix invariance."""
import numpy as np
import pytest

from experiments.magi_hg_round import launch_contract as contract
from experiments.magi_hg_round import m4_ibl_support_assay as assay

PIN = {"path": "results/magi_hg/m4_ibl_support_v1_protocol.json",
       "sha256": "c3ac2f518d21d8b64f4c5bf8647c09f71844f56c5d6176f43903d42151ef7384"}


def test_physical_endpoint_window_includes_only_relevant_half_open_bins():
    counts = np.zeros((60, 40), dtype=np.int64)
    counts[9, 0], counts[10, 0], counts[19, 20], counts[20, 0], counts[39, 20], counts[40, 0] = (10, 30, 20, 40, 60, 90)
    y = assay._target(assay._bins(counts), np.array([0, 1]), (500, 1000, 2000))
    assert y.tolist() == [[[1.0, 0.0], [2.0, 1.0], [2.0, 3.0]],
                          [[4.0, 0.0], [2.0, 3.0], [4.5, 0.0]]]


def test_minimum_norm_ols_and_ridge_differ_for_collinear_duplicate_columns():
    x = np.linspace(-1.0, 1.0, 17)
    features = np.column_stack((x, x))
    residual = (x + 2)[:, None]
    center, scale, weights, design = assay._fit_head(features, features, residual, residual,
                                                      ["500"], ["ols", "ridge"], .01)
    z = assay._augment((features - center) / scale)
    np.testing.assert_allclose((z @ weights['ols']).ravel(), residual.ravel(), atol=1e-14)
    assert weights['ols'][1, 0] == pytest.approx(weights['ols'][2, 0])
    assert 0 < weights['ridge'][1, 0] < weights['ols'][1, 0]
    assert design['fit']['rank'] == 2 and design['fit']['condition'] is None
    assert 0 < design['validation']['n_eff_over_p']['500'] < len(x) / 3


def test_locked_panel_origin_grid_nesting_and_poison():
    cfg = contract.pinned_json(PIN)
    rng = np.random.default_rng(20261705)
    def phase(seconds):
        return rng.poisson(.25, (20 * seconds, 40))
    old = tuple(phase(180) for _ in range(3))
    right = (phase(1200), phase(180), phase(180))
    scored = assay.score_panel(old, right, cfg)
    assert scored['origins']['evaluation_offsets_s'] == list(range(151))
    assert scored['origins']['fit_offsets_inclusive_s']['1200'] == [1, 1170]
    assert scored['prefix']['model_cut_pairs'] == 92 and scored['prefix']['max_abs_delta'] == 0.0
    p180 = scored['support']['180']['40']['design']['Isocortex']['fit']
    p1200 = scored['support']['1200']['40']['design']['Isocortex']['fit']
    assert (p180['n'], p180['p'], p180['condition']) == (150, 200, None)
    assert p1200['n'] == 1170 and p1200['condition'] is not None

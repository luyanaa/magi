"""Offline tests for Wave-3A HNU1-R manifest, H3-corr invariance, and scoring pipeline."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import hnu1_r_extract as hre
from experiments.magi_hg_round import hnu1_r_score as hrs


def test_hnu1_r_protocol_and_h3_corr_preserves_diagonal() -> None:
    protocol = hrs.read_protocol()
    assert protocol["schema"] == "magi_hg.hnu1_r.protocol.v1"
    unseen = set(protocol["cohort"]["unseen_primary_subjects"])
    dev = set(protocol["cohort"]["dev_subjects_excluded_from_primary"])
    assert len(unseen) == 26
    assert len(dev) == 4
    assert unseen.isdisjoint(dev)

    rng = np.random.default_rng(20261292)
    a = rng.normal(size=(20, 20))
    q = (a @ a.T) / 20.0 + 0.1 * np.eye(20)
    q_corr = hrs.corr_only_spectral_cov(q, gamma=1.6, scale=1.0)
    # Unit-scale H3-corr MUST preserve exact diagonal marginal variances
    assert np.max(np.abs(np.diag(q_corr) - np.diag(q))) < 1e-11
    # And remain strictly SPD
    assert float(np.min(np.linalg.eigvalsh(q_corr))) > 0.0


def test_hnu1_r_synthetic_cohort_scoring_end_to_end() -> None:
    rng = np.random.default_rng(20261293)
    protocol = hrs.read_protocol()
    # Shrink synthetic protocol copy to fast dimensions for unit test
    small_proto = {
        **protocol,
        "cohort": {
            "unseen_primary_subjects": ["s1", "s2", "s3", "s4"],
            "dev_subjects_excluded_from_primary": ["d1"],
            "history_sessions_ordered": ["ses-1", "ses-2"],
            "target_sessions": ["ses-9"],
            "k_history_grid": [1, 2],
            "k_history_slices": {"1": ["ses-2"], "2": ["ses-1", "ses-2"]},
        },
        "design": {
            **protocol["design"],
            "parcels": 12,
            "budget_s_grid": [60, 120],
            "budget_tr_map": {"60": 30, "120": 60},
            "shared_eval_origins": [150, 200],
            "draw_pairs": 8,
        },
        "h1_cv_bounds": {"nu_grid": [6.0, 16.0], "scale_bounds": [0.25, 4.0]},
        "evaluation": {"no_p_values": True, "no_promotion": True, "bootstrap_draws": 50, "bootstrap_seed": 1},
    }
    subs = ["s1", "s2", "s3", "s4", "d1"]
    sub_cache = {}
    for s in subs:
        sub_cache[s] = {
            "ts": {ses: rng.normal(size=(260, 12)) for ses in ("ses-1", "ses-2", "ses-9")},
            "fd": {"ses-9": float(rng.uniform(0.03, 0.20))},
            "tsnr": {"ses-9": float(rng.uniform(40.0, 80.0))},
        }
    out = hrs._evaluate_cohort_group(["s1", "s2", "s3", "s4"], sub_cache, small_proto, donor_pool_subs=["s1", "s2", "s3", "s4"])
    assert out["n_subjects"] == 4
    c_cell = out["summary"]["K2"]["B120s"]["H3_corr_frozen_spec"]["corr_own"]
    for mk in ("joint_nll", "coverage_90", "coverage_95", "interval_log_volume", "point_mse", "energy"):
        assert np.isfinite(c_cell[mk])
    assert 0.0 <= c_cell["coverage_90"] <= 1.0
    assert c_cell["coverage_95"] >= c_cell["coverage_90"] - 1e-12
    assert "low_fd" in out["qc_stratification_k2_b120s"] or len(out["qc_stratification_k2_b120s"]) >= 1


def test_hnu1_r_byte_ranges_contiguous_and_exact() -> None:
    ranges = hre._byte_ranges(102_374_852, 8)
    assert len(ranges) == 8
    assert ranges[0][0] == 0
    assert ranges[-1][1] == 102_374_851
    for i in range(1, len(ranges)):
        assert ranges[i][0] == ranges[i - 1][1] + 1
    assert sum(end - start + 1 for start, end in ranges) == 102_374_852

    small = hre._byte_ranges(5, 8)
    assert small == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]

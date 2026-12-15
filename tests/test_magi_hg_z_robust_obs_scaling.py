"""Tests for Wave-2 Z-Robust-Obs-Scaling and conditional P0-B2 T5-Group4-VB filter."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_pool_realization_hybrid_model as zrhm
from experiments.magi_hg_round import z_robust_obs_scaling
from experiments.magi_hg_round import z_robust_obs_scaling_model as zrosm


def test_z_robust_obs_scaling_protocol_and_selftest() -> None:
    protocol = z_robust_obs_scaling.read_protocol()
    assert protocol["schema"] == "magi_hg.z_robust_obs_scaling.protocol.v1"
    assert protocol["evaluation"]["no_p_values"] is True
    assert protocol["evaluation"]["no_promotion"] is True
    assert protocol["regimes"] == ["T0", "T1_online", "T3_VB", "T3_RBPF", "T5_VB", "T5_RBPF"]
    assert protocol["model"]["obs_scaling"]["k_grid"] == [4, 8, 16, 24, 32, 38]

    res = z_robust_obs_scaling.selftest()
    syn = res["synthetic"]
    assert syn["g4_min_size"] >= 9.0
    assert syn["g4_max_size"] <= 10.0
    assert syn["g1_vs_t5_vb_m_err"] < 1e-12
    assert syn["g1_vs_t5_vb_p_err"] < 1e-12
    assert syn["g4_finite"] == 1.0
    assert syn["prob_normals_prefix_err"] == 0.0


def test_subset_regime_identities_and_spd() -> None:
    rng = np.random.default_rng(20261271)
    protocol = z_robust_obs_scaling.read_protocol()
    d, n_anc, n_held, t_len = 8, 6, 3, 600
    a_m = 0.8 * np.eye(d)
    q_m = 0.15 * np.eye(d)
    c_all_anc = np.zeros((n_anc, d), dtype=np.float64)
    c_all_anc[:, :n_anc] = np.eye(n_anc)
    c_held = np.zeros((n_held, d), dtype=np.float64)
    c_held[:, n_anc : n_anc + 2] = 0.5
    c_held[:, n_anc + 1 : d] += 0.3

    obs_anc = rng.normal(size=(t_len, n_anc))
    st_held = rng.normal(size=(t_len, n_held))
    mu_h = np.zeros(n_held)
    _, ca_blocks = zrhm.path_cov_components(a_m, c_held, 15)
    sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, 15)
    prob_normals = {
        o_t: np.random.default_rng([20261234, 0, o_t]).standard_normal((4, 64, 15 * n_held))
        for o_t in range(420, 585, 5)
    }
    group_labels = zrosm.build_spatial_quadrant_groups(rng.normal(size=(n_anc, 3)), n_groups=4)
    params = {"nu_t3": 5.0, "a0_t5": 50.0, "nu_t5": 3.0}

    for reg in ("T0", "T1_online", "T3_VB", "T3_RBPF", "T5_VB", "T5_RBPF", "T5_Group4_VB"):
        ev = zrosm._eval_subset_regime(
            reg, np.arange(n_anc, dtype=np.int64), st_held, mu_h, obs_anc, a_m, q_m,
            c_all_anc, c_held, 0.01, (420, 600), (450, 480), (480, 510), [5, 10, 15],
            15, 5, prob_normals, ca_blocks, sig_q, protocol, params, f_idx=0, b_budget=180,
            seed_tag=0, eval_path_prob=True, s_mc_out=16, group_labels_all=group_labels,
        )
        for v in ev.values():
            assert np.isfinite(v)
        for tag in ("online", "gap30", "spon_h5", "spon_h10", "spon_h15"):
            assert abs(ev[f"{tag}_r_real"] - (ev[f"{tag}_r_bayes"] + ev[f"{tag}_delta_mismatch"])) < 1e-12
        assert 0.0 <= ev["spon_cov90"] <= 1.0
        assert 0.0 <= ev["spon_cov95"] <= 1.0

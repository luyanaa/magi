"""Unit tests for P0-2/P0-3 Z-Pool-Realization-Hybrid."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_pool_filtercv_hybrid_model as zfhm
from experiments.magi_hg_round import z_pool_realization_hybrid, z_pool_realization_hybrid_model as zrhm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_path_cov_split_matches_ssm_path_cov_matrix() -> None:
    rng = np.random.default_rng(901)
    dim, n_held, ph = 14, 5, 6
    a = zsm.stabilize(0.2 * rng.normal(size=(dim, dim)), cap=0.9)
    q = zsm.reg_cov(rng.normal(size=(40, dim)), shrink=0.5, ridge=1e-4)
    p_init = zsm.reg_cov(rng.normal(size=(40, dim)), shrink=0.5, ridge=1e-4)
    c_h = np.hstack([np.zeros((n_held, dim - n_held)), np.eye(n_held)])
    r_h = 1e-4 * np.eye(n_held)

    sig_ref = zsm.path_cov_matrix(a, q, p_init, c_h, r_h, horizon=ph)
    _, ca = zrhm.path_cov_components(a, c_h, ph)
    sig_split = zrhm.path_cov_init_block(ca, p_init, r_h, ph) + zrhm.path_cov_q_block(ca, q, ph)
    assert float(np.max(np.abs(sig_ref - sig_split))) <= 1e-12


def test_triple_q_decoupling_and_crn_determinism() -> None:
    rng = np.random.default_rng(902)
    dim, n_anc, n_held = 10, 6, 4
    a = zsm.stabilize(0.15 * rng.normal(size=(dim, dim)), cap=0.9)
    q_f = zsm.reg_cov(rng.normal(size=(50, dim)), shrink=0.5, ridge=1e-4)
    q_p = 1.5 * q_f
    q_g = 0.7 * q_f
    c_h = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_h = 1e-4 * np.eye(n_held)
    mu_h = np.zeros(n_held)

    # 1. Unified covariance gives zero rel_frob & unit corr_cos
    rf, cs = zfhm.interface_cov_metrics(a, q_f, q_f, c_h, r_h)
    assert rf == 0.0 and abs(cs - 1.0) <= 1e-11
    rf_fp, _ = zfhm.interface_cov_metrics(a, q_f, q_p, c_h, r_h)
    assert rf_fp > 0.0

    # 2. CRN determinism across calls
    z0 = rng.standard_normal((4, dim))
    eq = rng.standard_normal((4, 30, dim))
    er = rng.standard_normal((4, 30, n_held))
    s1 = zrhm.generate_free_run_crn(a, q_g, c_h, r_h, mu_h, z0, eq, er)
    s2 = zrhm.generate_free_run_crn(a, q_g, c_h, r_h, mu_h, z0, eq, er)
    assert float(np.max(np.abs(s1 - s2))) == 0.0

    # 3. Decoupling check: changing q_pred changes NLL while generation under q_g stays identical
    err = rng.normal(size=(4, n_held))
    normals = rng.standard_normal((2, 16, 4 * n_held))
    _, ca = zrhm.path_cov_components(a, c_h, 4)
    p_init = 0.05 * np.eye(dim)
    sig_init = zrhm.path_cov_init_block(ca, p_init, r_h, 4)
    nll_1, _, _ = zrhm.path_prob_scores_with_cov90(err, sig_init + zrhm.path_cov_q_block(ca, q_f, 4), normals)
    nll_2, _, _ = zrhm.path_prob_scores_with_cov90(err, sig_init + zrhm.path_cov_q_block(ca, q_p, 4), normals)
    assert abs(nll_1 - nll_2) > 1e-3


def test_fit_q_spec_cv_causality_and_selftest() -> None:
    rng = np.random.default_rng(903)
    b, n_anc, n_held = 60, 6, 4
    st_pre = rng.normal(size=(b, n_anc + n_held))
    a = zsm.stabilize(0.15 * rng.normal(size=(n_anc + n_held, n_anc + n_held)), cap=0.9)
    q_f = zsm.reg_cov(rng.normal(size=(50, n_anc + n_held)), shrink=0.5, ridge=1e-4)
    cfg = {
        "gamma_grid": [0.8, 1.0, 1.2],
        "scale_grid": [0.75, 1.0, 1.35],
        "gamma_bounds": [0.4, 1.6],
        "scale_bounds": [0.25, 4.0],
        "polish_maxfev": 10,
    }
    g1, c1, q_s1 = zrhm.fit_q_spec_cv(st_pre, a, q_f, n_anc, 15, 5, 4, 1e-4, cfg)
    assert 0.4 <= g1 <= 1.6 and 0.25 <= c1 <= 4.0 and q_s1.shape == q_f.shape

    res = z_pool_realization_hybrid.selftest()
    assert res["schema"] == "magi_hg.z_pool_realization_hybrid.selftest.v1"
    assert res["synthetic"]["path_cov_split_max_abs_err"] <= 1e-12

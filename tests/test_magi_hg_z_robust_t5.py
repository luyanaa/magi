"""Offline unit tests for Wave-2 P0-A Z-Robust-T5 dual-scale model & Section 5.2 numerical audits."""
from __future__ import annotations

import math

import numpy as np

from experiments.magi_hg_round import z_pool_ssm_model as zsm
from experiments.magi_hg_round import z_robust_ssm_model as rsm
from experiments.magi_hg_round import z_robust_t5 as runner
from experiments.magi_hg_round import z_robust_t5_model as t5m


def test_t5_vb_expected_quad_and_exact_asymptotic_limits() -> None:
    syn = t5m.synthetic_validation()
    assert syn["t5_vb_expected_quad_err"] <= 1e-12
    assert syn["t5_vb_nu1e7_vs_t2_m_err"] <= 1e-5
    assert syn["t5_vb_nu1e7_vs_t2_s_err"] <= 1e-5
    assert syn["t5_rbpf_nu1e7_vs_t2_m_err"] <= 1e-4
    assert syn["t5_rbpf_nu1e7_vs_t2_s_err"] <= 1e-4
    assert syn["t5_vb_a1e9_vs_t3_m_err"] <= 1e-6


def test_t5_rbpf_exact_quadrature_and_t3_equivalence() -> None:
    rng = np.random.default_rng(20261270)
    d, n_anc, t_len = 4, 2, 12
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.2, cap=0.80)
    b = rng.standard_normal((d, d)) * 0.2
    q_m = 0.5 * (b @ b.T) + 0.04 * np.eye(d)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, d - n_anc))])
    r_obs = 0.05 * np.eye(n_anc)
    obs = rng.normal(scale=0.6, size=(t_len, n_anc))
    obs[5] += 5.0  # outlier step

    # Verify T3 equivalence: run_t5_rbpf_filter(..., use_global_scale=False) == rsm.run_rbpf_student_t_filter(..., mode="T3")
    f_ref = rsm.run_rbpf_student_t_filter(obs, a_m, q_m, c_obs, r_obs, mode="T3", nu=4.0, n_particles=32, seed=77)
    f_t5_nog = t5m.run_t5_rbpf_filter(obs, a_m, q_m, c_obs, r_obs, nu_obs=4.0, use_global_scale=False, n_particles=32, seed=77)
    assert float(np.max(np.abs(f_ref["m"] - f_t5_nog["m"]))) <= 1e-13
    assert float(np.max(np.abs(f_ref["p"] - f_t5_nog["p"]))) <= 1e-13

    # Verify exact 1D/2D quadrature posterior convergence at M_p=2048
    ref_q = t5m._exact_t5_one_and_two_step_quadrature(obs[:2], a_m, q_m, c_obs, r_obs, a0=4.0, nu_obs=3.5, use_global_scale=True)
    rb_hi = t5m.run_t5_rbpf_filter(obs[:2], a_m, q_m, c_obs, r_obs, nu_obs=3.5, a0=4.0, use_global_scale=True, n_particles=2048, seed=88, return_p_phys=True)
    assert float(np.linalg.norm(rb_hi["m"][0] - ref_q["t0"]["m"])) < 0.02
    assert float(np.linalg.norm(rb_hi["m"][1] - ref_q["t1"]["m"])) < 0.03
    assert float(np.linalg.norm(rb_hi["p_phys"][1] - ref_q["t1"]["cov"], ord="fro")) < 0.05

    audit = t5m.run_small_dim_quadrature_audit()
    assert audit["T5_dual_scale"]["4096"]["t1_mean_l2_err_vs_quad"] < audit["T5_dual_scale"]["64"]["t1_mean_l2_err_vs_quad"]
    assert audit["T5_dual_scale"]["4096"]["t1_cov_rel_fro_err_vs_quad"] < 0.03


def test_t5_selftest_and_path_t5_nll_vs_t2_limit() -> None:
    res = runner.selftest()
    assert res["synthetic"]["t5_vb_expected_quad_err"] <= 1e-12

    # When gamma_mc == 1 (nu_obs -> inf), _score_t5_path NLL matches exact multivariate_t_joint_nll_per_coord
    rng = np.random.default_rng(19)
    ph, n_h = 4, 3
    dim = ph * n_h
    a_s = rng.normal(size=(dim, dim))
    sig_lat = (a_s @ a_s.T) / float(dim) + 0.05 * np.eye(dim)
    r_h = 0.04 * np.eye(n_h)
    sig_full = sig_lat + np.diag(np.tile(np.diag(r_h), ph))
    chol_f = np.linalg.cholesky(sig_full)
    logdet_f = 2.0 * float(np.sum(np.log(np.diag(chol_f))))
    err = rng.normal(scale=0.6, size=(ph, n_h))
    s_hat, nu_g = 1.35, 18.0
    nll_t2 = rsm.multivariate_t_joint_nll_per_coord(err, chol_f, logdet_f, s_hat, nu_g)
    gam_ones = np.ones((8, ph), dtype=np.float64)
    gam_es = np.ones((2, 32, ph), dtype=np.float64)
    nrm = rng.standard_normal((4, 32, dim))
    nll_t5, _, _, _ = t5m._score_t5_path(err, sig_lat, r_h, s_hat, nu_g, nrm, gam_ones, gam_es, np.random.default_rng(2))
    assert abs(nll_t5 - nll_t2) <= 1e-11

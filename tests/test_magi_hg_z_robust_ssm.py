"""Offline unit tests for P0-1 Z-Robust-SSM (T0..T4_RBPF)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import multivariate_t

from experiments.magi_hg_round import z_pool_ssm_model as zsm
from experiments.magi_hg_round import z_robust_ssm as runner
from experiments.magi_hg_round import z_robust_ssm_model as rsm


def _toy_ssm(seed: int = 101, d: int = 8, n_anc: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.22, cap=0.86)
    b = rng.standard_normal((d, d)) * 0.22
    q_m = 0.5 * (b @ b.T) + 0.04 * np.eye(d)
    n_held = d - n_anc
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs = 0.03 * np.eye(n_anc)
    return a_m, q_m, c_obs, c_held, r_obs


def test_t2_exact_mean_parity_and_multivariate_t_nll() -> None:
    a_m, q_m, c_obs, _, r_obs = _toy_ssm(11)
    rng = np.random.default_rng(12)
    obs = rng.normal(scale=0.5, size=(60, c_obs.shape[0]))
    f0 = rsm.run_gaussian_or_s3_filter(obs, a_m, q_m, c_obs, r_obs, mode="T0")
    f2 = rsm.run_gaussian_or_s3_filter(obs, a_m, q_m, c_obs, r_obs, mode="T2", a0_t2=5.0)
    assert float(np.max(np.abs(f2["m"] - f0["m"]))) <= 1e-13
    assert float(np.max(np.abs(f2["p"] - f0["p"]))) <= 1e-13

    # Exact multivariate_t NLL parity against scipy.stats.multivariate_t
    sig_raw = rng.normal(size=(12, 18))
    sigma_base = (sig_raw @ sig_raw.T) / 18.0 + 0.1 * np.eye(12)
    chol = np.linalg.cholesky(sigma_base)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    err = rng.normal(scale=0.8, size=(3, 4))
    scale_s, nu = 1.75, 14.5
    nll_ours = rsm.multivariate_t_joint_nll_per_coord(err, chol, logdet, scale_s, nu)
    nll_scipy = float(-multivariate_t.logpdf(err.ravel(), loc=np.zeros(12), shape=scale_s * sigma_base, df=nu) / 12.0)
    assert abs(nll_ours - nll_scipy) <= 1e-12


def test_vb_fast_identities_and_nu_inf_limits() -> None:
    a_m, q_m, c_obs, _, r_obs = _toy_ssm(22)
    d, n_anc = a_m.shape[0], c_obs.shape[0]
    rng = np.random.default_rng(23)
    m_prev = rng.normal(size=d)
    p_prev = 0.2 * np.eye(d)
    y_t = rng.normal(size=n_anc)
    lam, om = 0.65, 0.72

    # Direct full-matrix check for T3 VB expected quad
    m_minus = a_m @ m_prev
    p_minus = 0.5 * ((a_m @ p_prev @ a_m.T + q_m) + (a_m @ p_prev @ a_m.T + q_m).T)
    v_t = y_t - c_obs @ m_minus
    r_inv = np.linalg.inv(r_obs)
    c_p_c = 0.5 * ((c_obs @ p_minus @ c_obs.T) + (c_obs @ p_minus @ c_obs.T).T)
    q3_fast = rsm._t3_vb_expected_quad_fast(c_p_c, r_obs, r_inv, v_t, lam)

    r_eff = r_obs / lam
    s3 = c_obs @ p_minus @ c_obs.T + r_eff
    k3 = np.linalg.solve(s3, c_obs @ p_minus).T
    m3 = m_minus + k3 @ v_t
    p3 = (np.eye(d) - k3 @ c_obs) @ p_minus
    e3 = y_t - c_obs @ m3
    q3_full = float(np.trace((c_obs @ p3 @ c_obs.T + np.outer(e3, e3)) @ r_inv))
    assert abs(q3_fast - q3_full) <= 1e-12

    # Direct full-matrix check for T4 VB expected quad
    a0 = 0.5 * ((a_m @ p_prev @ a_m.T) + (a_m @ p_prev @ a_m.T).T)
    c_a0_c = 0.5 * ((c_obs @ a0 @ c_obs.T) + (c_obs @ a0 @ c_obs.T).T)
    c_q_c = 0.5 * ((c_obs @ q_m @ c_obs.T) + (c_obs @ q_m @ c_obs.T).T)
    q4_fast = rsm._t4_vb_expected_quad_fast(c_a0_c, c_q_c, r_obs, v_t, om, d)

    q_eff = q_m / om
    s4 = c_obs @ (a0 + q_eff) @ c_obs.T + r_obs
    mu_eta = q_eff @ c_obs.T @ np.linalg.solve(s4, v_t)
    p_eta = q_eff - q_eff @ c_obs.T @ np.linalg.solve(s4, c_obs @ q_eff)
    assert float(np.min(np.linalg.eigvalsh(0.5 * (p_eta + p_eta.T)))) >= -1e-12
    q_inv = np.linalg.inv(q_m)
    q4_full = float(np.trace(q_inv @ (p_eta + np.outer(mu_eta, mu_eta))))
    assert abs(q4_fast - q4_full) <= 1e-12

    # Convergence to T0 as nu -> 1e6 for VB and RBPF
    obs = rng.normal(scale=0.4, size=(50, n_anc))
    f0 = rsm.run_gaussian_or_s3_filter(obs, a_m, q_m, c_obs, r_obs, mode="T0")
    f3_vb = rsm.run_vb_student_t_filter(obs, a_m, q_m, c_obs, r_obs, mode="T3", nu=1e6)
    f4_vb = rsm.run_vb_student_t_filter(obs, a_m, q_m, c_obs, r_obs, mode="T4", nu=1e6)
    f3_rb = rsm.run_rbpf_student_t_filter(obs, a_m, q_m, c_obs, r_obs, mode="T3", nu=1e6, n_particles=32, seed=5)
    f4_rb = rsm.run_rbpf_student_t_filter(obs, a_m, q_m, c_obs, r_obs, mode="T4", nu=1e6, n_particles=32, seed=6)
    assert float(np.max(np.abs(f3_vb["m"] - f0["m"]))) <= 1e-5
    assert float(np.max(np.abs(f4_vb["m"] - f0["m"]))) <= 1e-5
    assert float(np.max(np.abs(f3_rb["m"] - f0["m"]))) <= 5e-4
    assert float(np.max(np.abs(f4_rb["m"] - f0["m"]))) <= 5e-4


def test_synthetic_heavy_tailed_obs_outliers_and_process_jumps() -> None:
    a_m, q_m, c_obs, c_held, r_obs = _toy_ssm(33)
    d, n_anc = a_m.shape[0], c_obs.shape[0]
    t_len = 140
    l_q = np.linalg.cholesky(q_m)

    # Case A: Observation outliers -> T3_VB and T3_RBPF beat T0 on heldout recon RMSE
    rng_a = np.random.default_rng(34)
    x = np.zeros(d)
    states = np.zeros((t_len, d))
    obs_a = np.zeros((t_len, n_anc))
    for t in range(t_len):
        x = a_m @ x + l_q @ rng_a.standard_normal(d)
        states[t] = x
        obs_a[t] = c_obs @ x + math.sqrt(0.03) * rng_a.standard_normal(n_anc)
        if t in (30, 55, 80, 105, 125):
            obs_a[t] += rng_a.normal(scale=6.5, size=n_anc)
    held_true = states[:, n_anc:]

    f0_a = rsm.run_gaussian_or_s3_filter(obs_a, a_m, q_m, c_obs, r_obs, mode="T0")
    f3_vb_a = rsm.run_vb_student_t_filter(obs_a, a_m, q_m, c_obs, r_obs, mode="T3", nu=3.5)
    f3_rb_a = rsm.run_rbpf_student_t_filter(obs_a, a_m, q_m, c_obs, r_obs, mode="T3", nu=3.5, n_particles=64, seed=7)

    rmse0 = float(np.sqrt(np.mean(np.square(f0_a["m"][20:] @ c_held.T - held_true[20:]))))
    rmse3_vb = float(np.sqrt(np.mean(np.square(f3_vb_a["m"][20:] @ c_held.T - held_true[20:]))))
    rmse3_rb = float(np.sqrt(np.mean(np.square(f3_rb_a["m"][20:] @ c_held.T - held_true[20:]))))
    assert rmse3_vb < rmse0
    assert rmse3_rb < rmse0
    assert np.isfinite(f3_rb_a["mean_ess"]) and f3_rb_a["mean_ess"] >= 2.0

    # Case B: Process innovation jumps with coupled obs/held factor -> T4 adapts omega_t < 1 and tracks jump states better than T0
    rng_b = np.random.default_rng(35)
    factor = np.ones((d, 2))
    factor[:n_anc, 1] = np.linspace(1.0, 0.2, n_anc)
    factor[n_anc:, 1] = np.linspace(0.8, 0.4, d - n_anc)
    q_coupled = 0.25 * (factor @ factor.T) + 0.02 * np.eye(d)
    l_qc = np.linalg.cholesky(q_coupled)
    x = np.zeros(d)
    states_b = np.zeros((t_len, d))
    obs_b = np.zeros((t_len, n_anc))
    jump_steps = [40, 75, 110]
    for t in range(t_len):
        shock = l_qc @ rng_b.standard_normal(d)
        if t in jump_steps:
            shock = 10.0 * shock
        x = a_m @ x + shock
        states_b[t] = x
        obs_b[t] = c_obs @ x + math.sqrt(0.03) * rng_b.standard_normal(n_anc)
    f0_b = rsm.run_gaussian_or_s3_filter(obs_b, a_m, q_coupled, c_obs, r_obs, mode="T0")
    f4_vb_b = rsm.run_vb_student_t_filter(obs_b, a_m, q_coupled, c_obs, r_obs, mode="T4", nu=4.0)
    f4_rb_b = rsm.run_rbpf_student_t_filter(obs_b, a_m, q_coupled, c_obs, r_obs, mode="T4", nu=4.0, n_particles=64, seed=8)
    for t_j in jump_steps:
        assert f4_vb_b["scale_factor"][t_j] < 0.6
    j_idx = np.array(jump_steps)
    rmse0_j = float(np.sqrt(np.mean(np.square(f0_b["m"][j_idx] - states_b[j_idx]))))
    rmse4_vb_j = float(np.sqrt(np.mean(np.square(f4_vb_b["m"][j_idx] - states_b[j_idx]))))
    rmse4_rb_j = float(np.sqrt(np.mean(np.square(f4_rb_b["m"][j_idx] - states_b[j_idx]))))
    assert rmse4_vb_j < rmse0_j
    assert rmse4_rb_j < rmse0_j
    assert np.isfinite(f4_rb_b["mean_ess"]) and f4_rb_b["mean_ess"] >= 2.0


def test_t4_statespace_rollout_matches_exact_conditional_cov_and_scores() -> None:
    a_m, q_m, c_obs, c_held, r_obs = _toy_ssm(77, d=8, n_anc=5)
    d, n_h, ph = a_m.shape[0], c_held.shape[0], 6
    dim = ph * n_h
    r_held = 0.03 * np.eye(n_h)
    q_sym = 0.5 * (q_m + q_m.T)
    l_q = np.linalg.cholesky(q_sym + 1e-12 * np.eye(d))
    l_r = np.linalg.cholesky(r_held + 1e-12 * np.eye(n_h))
    p_o = 0.08 * np.eye(d)

    from experiments.magi_hg_round import z_pool_realization_hybrid_model as zrhm

    _, ca_use = zrhm.path_cov_components(a_m, c_held, ph)
    sig_0 = zrhm.path_cov_init_block(ca_use, p_o, r_held, ph)
    q_blks = rsm._t4_q_step_blocks(a_m, q_sym, c_held, ph)
    q_blks_flat = q_blks.reshape(ph, dim * dim)

    rng = np.random.default_rng(78)
    omega_vec = np.array([0.4, 1.2, 0.7, 1.5, 0.9, 0.5], dtype=np.float64)
    sig_exact = sig_0 + np.sum((1.0 / omega_vec)[:, None, None] * q_blks, axis=0)
    sig_exact = 0.5 * (sig_exact + sig_exact.T)

    # Check empirical covariance of state-space rollout across 25000 draws for fixed omega_vec
    n_mc = 25000
    gam_es_const = np.broadcast_to(omega_vec[None, None, :], (2, n_mc, ph)).copy()
    l_p0 = np.linalg.cholesky(0.5 * (p_o + p_o.T) + 1e-12 * np.eye(d))
    std_z0 = rng.standard_normal((n_mc, d))
    std_q = rng.standard_normal((n_mc, ph, d))
    std_r = rng.standard_normal((n_mc, ph, n_h))
    inv_sq = 1.0 / np.sqrt(gam_es_const[0])
    z = std_z0 @ l_p0.T
    y = np.empty((n_mc, ph, n_h), dtype=np.float64)
    for s in range(ph):
        z = z @ a_m.T + (std_q[:, s] @ l_q.T) * inv_sq[:, s][:, None]
        y[:, s] = z @ c_held.T + std_r[:, s] @ l_r.T
    emp_cov = np.cov(y.reshape(n_mc, dim), rowvar=False, ddof=1)
    rel_cov_err = float(np.linalg.norm(emp_cov - sig_exact, ord="fro") / np.linalg.norm(sig_exact, ord="fro"))
    assert rel_cov_err < 0.03

    # Check _score_t4_path NLL exact parity & close ES/cov90 against full-Cholesky fallback
    err_seq = rng.normal(scale=0.5, size=(ph, n_h))
    gam_mc = rng.gamma(shape=3.0, scale=1.0 / 3.0, size=(32, ph))
    gam_es = rng.gamma(shape=3.0, scale=1.0 / 3.0, size=(2, 512, ph))
    normals = rng.standard_normal((4, 512, dim))
    nll_c, es_c, c90_c = rsm._score_t4_path(err_seq, sig_0, q_blks, 6.0, normals, gam_mc, gam_es)
    nll_s, es_s, c90_s = rsm._score_t4_path(
        err_seq, sig_0, q_blks, 6.0, normals, gam_mc, gam_es,
        q_blocks_flat=q_blks_flat, a_m=a_m, l_q=l_q, c_held=c_held, l_r=l_r, p_o=p_o, rollout_seed=[999, 1],
    )
    assert abs(nll_s - nll_c) <= 1e-13
    assert abs(es_s - es_c) / max(abs(es_c), 1e-12) < 0.05
    assert abs(c90_s - c90_c) < 0.05


def test_selftest_passes() -> None:
    res = runner.selftest()
    syn = res["synthetic"]
    assert syn["t2_vs_t0_mean_max_diff"] <= 1e-13
    assert syn["t3_nu1e6_vs_t0_max_diff"] <= 1e-5
    assert syn["t4_nu1e6_vs_t0_max_diff"] <= 1e-5
    assert syn["t4_q_step_blocks_err"] <= 1e-12

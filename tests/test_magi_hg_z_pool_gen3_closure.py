"""Unit tests for Z-Pool-Gen3-Closure: Gen2-Bound, AR(p) blackout sparse filter, Gen3-B colored SSM, & handoff."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import s2_companion_audit_model as scam
from experiments.magi_hg_round import z_pool_gen3_closure, z_pool_gen3_closure_model as zg3m
from experiments.magi_hg_round import z_pool_gen_closure_model as zgcm
from experiments.magi_hg_round import z_pool_realization_hybrid_model as zrhm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_gen2_bound_inequality_strict_kkt_and_finite_window() -> None:
    rng = np.random.default_rng(3001)
    dim = 8
    a_true = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.86)
    m = rng.normal(size=(dim, 25))
    q_true = (m @ m.T) / 25.0 + 0.08 * np.eye(dim)
    p_true = solve_discrete_lyapunov(a_true, q_true)
    p_true = 0.5 * (p_true + p_true.T)

    lags = (0, 1, 2, 5, 10)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    ap = np.eye(dim)
    gammas = {0: p_true}
    for k in range(1, 11):
        ap = ap @ a_true
        if k in lags:
            gammas[k] = ap @ p_true

    # Non-realizable wrong dynamics A_bad
    a_bad = zsm.stabilize(a_true + 0.30 * rng.normal(size=(dim, dim)), cap=0.92)
    q0 = np.eye(dim)
    lb = zg3m.unconstrained_multilag_lower_bound(a_bad, gammas, weights)
    q_400, d400 = zg3m.solve_lyapunov_moment_q_strict(a_bad, gammas, weights, q0, lam=0.0, min_eig=1e-5, maxiter=400, tol=1e-9, snapshot_iter=80)
    d80_snap = d400["snapshot"]
    q80_snap = d400["snapshot_q"]
    q80_standalone, d80_standalone = zg3m.solve_lyapunov_moment_q_strict(a_bad, gammas, weights, q0, lam=0.0, min_eig=1e-5, maxiter=80, tol=1e-9)
    q_ref, d_ref = zgcm.solve_lyapunov_moment_q(a_bad, gammas, weights, q0, lam=1e-3, min_eig=1e-5, maxiter=400, tol=1e-9)
    q_fast, d_fast = zg3m.solve_lyapunov_moment_q_strict(a_bad, gammas, weights, q0, lam=1e-3, min_eig=1e-5, maxiter=400, tol=1e-9)
    _, d2 = zg3m.solve_lyapunov_moment_q_strict(a_bad, gammas, weights, q0, lam=1e-3, min_eig=1e-5, maxiter=2, tol=1e-12)

    assert float(np.max(np.abs(q80_snap - q80_standalone))) <= 1e-12
    assert abs(d80_snap["obj_opt"] - d80_standalone["obj_opt"]) <= 1e-12
    assert abs(d_fast["obj_opt"] - d_ref["obj_opt"]) <= 1e-10
    assert float(np.max(np.abs(q_fast - q_ref))) <= 1e-7
    assert lb["loss_unc"] <= d400["data_loss_opt"] + 1e-10
    assert d400["data_loss_opt"] <= d80_standalone["data_loss_opt"] + 1e-10
    assert d2["converged"] is False  # strict KKT check, never falsely converged at maxiter=2

    # Finite-window exact attenuation verification
    n_len = 60
    scales_fw = zg3m.finite_window_scales_blocks(lags, [n_len])
    ap_true = np.eye(dim)
    gammas_fw = {0: p_true}
    for k in range(1, 11):
        ap_true = ap_true @ a_true
        if k in lags:
            gammas_fw[k] = scales_fw[k] * (ap_true @ p_true)
    lb_fw = zg3m.unconstrained_multilag_lower_bound(a_true, gammas_fw, weights, scales=scales_fw)
    assert lb_fw["loss_unc"] <= 1e-12
    assert float(np.max(np.abs(lb_fw["p_unc"] - p_true))) <= 1e-10


def test_arp_sparse_filter_with_blackout_and_fork_matches_dense() -> None:
    rng = np.random.default_rng(3002)
    dim, p, n_anc, n_steps = 6, 3, 4, 40
    state_dim = dim * p
    w_top = np.hstack([0.25 * rng.normal(size=(dim, dim)), 0.12 * rng.normal(size=(dim, dim)), 0.05 * rng.normal(size=(dim, dim))])
    a_comp = np.zeros((state_dim, state_dim))
    a_comp[:dim] = w_top
    a_comp[dim:, :-dim] = np.eye(dim * (p - 1))
    a_comp = zsm.stabilize(a_comp, cap=0.88)
    w_top = a_comp[:dim]
    q_m = rng.normal(size=(dim, 12))
    q_top = 0.15 * np.eye(dim) + 0.04 * ((q_m @ q_m.T) / 12.0)
    q_full = np.zeros((state_dim, state_dim))
    q_full[:dim, :dim] = q_top
    r_obs = 0.02 * np.eye(n_anc)
    c_obs = np.zeros((n_anc, state_dim))
    c_obs[:, :n_anc] = np.eye(n_anc)
    c_held = np.zeros((dim - n_anc, state_dim))
    c_held[:, n_anc:dim] = np.eye(dim - n_anc)

    obs_anc = rng.normal(size=(n_steps, n_anc))
    bmask = np.zeros(n_steps, dtype=bool)
    bmask[20:26] = True

    m_dense, p_dense = zsm.kalman_filter(obs_anc, a_comp, q_full, c_obs, r_obs, blackout_mask=bmask)
    cap_idx = {19, 22, 30}
    m_sparse, p_cap, _ = zg3m.kalman_filter_arp_full(
        obs_anc, a_comp, q_top, dim, n_anc, r_obs, blackout_mask=bmask, capture_p_indices=cap_idx
    )
    assert float(np.max(np.abs(m_sparse - m_dense))) <= 1e-11
    for t_i in cap_idx:
        assert float(np.max(np.abs(p_cap[t_i] - p_dense[t_i]))) <= 1e-11

    # Continuous up to t=19 then fork on [20, 40) must match full blackout run to <= 1e-12
    m_cont, p_cont_cap, _ = zg3m.kalman_filter_arp_full(obs_anc, a_comp, q_top, dim, n_anc, r_obs, capture_p_indices={19})
    m_fork, p_fork_cap, _ = zg3m.kalman_filter_arp_full(
        obs_anc[20:],
        a_comp,
        q_top,
        dim,
        n_anc,
        r_obs,
        blackout_mask=bmask[20:],
        capture_p_indices={2, 10},
        init_state=(m_cont[19], p_cont_cap[19]),
    )
    assert float(np.max(np.abs(m_fork - m_sparse[20:]))) <= 1e-12
    assert float(np.max(np.abs(p_fork_cap[2] - p_cap[22]))) <= 1e-12
    assert float(np.max(np.abs(p_fork_cap[10] - p_cap[30]))) <= 1e-12

    # Fast Sigma_Q exploiting zero lower companion noise blocks must match dense path_cov_q_block
    _, ca = zrhm.path_cov_components(a_comp, c_held, horizon=8)
    sq_fast = zg3m.path_cov_q_block_top(ca, q_top, dim=dim, horizon=8)
    sq_dense = zrhm.path_cov_q_block(ca, q_full, horizon=8)
    assert float(np.max(np.abs(sq_fast - sq_dense))) <= 1e-12


def test_gen3_b_colored_block_lyapunov_and_yw_identity() -> None:
    rng = np.random.default_rng(3003)
    dim, m_dim = 6, 3
    a = zsm.stabilize(0.24 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.25 * rng.normal(size=(dim, m_dim))
    f = zsm.stabilize(0.32 * rng.normal(size=(m_dim, m_dim)), cap=0.80)
    q_m = rng.normal(size=(dim, 12))
    q_eps = 0.12 * np.eye(dim) + 0.03 * ((q_m @ q_m.T) / 12.0)
    q_xi = 0.18 * np.eye(m_dim)

    a_aug, q_aug = zg3m.build_augmented_ssm(a, b, f, q_eps, q_xi)
    assert zsm.spectral_radius(a_aug) <= 0.82 + 1e-12

    p_full = solve_discrete_lyapunov(a_aug, q_aug)
    p_mem = solve_discrete_lyapunov(a_aug, zg3m.build_augmented_ssm(a, b, f, np.zeros((dim, dim)), q_xi)[1])
    p_white = solve_discrete_lyapunov(a, q_eps)
    p_decomp = p_mem.copy()
    p_decomp[:dim, :dim] += p_white
    assert float(np.max(np.abs(p_full - p_decomp))) <= 1e-11

    p_z = p_full[:dim, :dim]
    p_uz = p_full[dim:, :dim]
    gamma1 = (a_aug @ p_full)[:dim, :dim]
    assert float(np.max(np.abs(gamma1 - (a @ p_z + b @ p_uz)))) <= 1e-11
    assert float(np.linalg.norm(b @ p_uz, ord="fro")) > 0.01

    # Shifted 6-D solver recovers q_eps from multi-lag moments of the augmented system
    lags = (0, 1, 2, 5)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = {}
    ak = np.eye(dim + m_dim)
    for k in range(6):
        if k in lags:
            gammas[k] = (ak @ p_full)[:dim, :dim]
        ak = ak @ a_aug
    q_eps_rec, opt = zg3m.solve_colored_lyap_q_eps(a, b, f, q_xi, np.eye(dim), gammas, weights, lam=0.0, min_eig=1e-5, maxiter=200, tol=1e-8)
    assert opt["kkt_res"] <= 1e-6
    assert float(np.max(np.abs(q_eps_rec - q_eps))) <= 1e-6


def test_handoff_exact_decomposition_identity() -> None:
    rng = np.random.default_rng(3004)
    dim, n_h = 6, 4
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.85)
    q = 0.15 * np.eye(dim)
    c_h = np.eye(n_h, dim)
    r_h = 0.05 * np.eye(n_h)
    mu_h = np.zeros(n_h)
    p_inf = solve_discrete_lyapunov(a, q)
    p_inf = 0.5 * (p_inf + p_inf.T)

    # Case 1: P_f == P_inf, nonzero m0 -> pure conditional mean effect, cov ratio == 1.0 exactly!
    m0 = rng.normal(size=dim)
    st_held = rng.normal(size=(40, n_h))
    prob_normals = {10: rng.standard_normal((2, 16, 15 * n_h))}
    dec1 = zg3m.handoff_exact_decomposition(a, q, c_h, r_h, mu_h, [m0], [p_inf], [10], st_held, prob_normals, path_horizon=15)
    assert abs(dec1["handoff_cond_cov_ratio"] - 1.0) <= 1e-11
    assert dec1["handoff_total_energy_ratio"] > 1.01
    assert dec1["handoff_cond_mean_share"] > 0.01

    # Case 2: verify identity P_h = P_inf + A^h (P_f - P_inf) (A^h)^T matches direct P recursion
    p_f = 0.4 * p_inf
    p_rec = p_f.copy()
    ap = np.eye(dim)
    for h in range(8):
        p_ana = p_inf + ap @ (p_f - p_inf) @ ap.T
        assert float(np.max(np.abs(p_ana - p_rec))) <= 1e-11
        p_rec = a @ p_rec @ a.T + q
        ap = ap @ a


def test_cv_selectors_end_to_end_synthetic() -> None:
    rng = np.random.default_rng(3005)
    dim, n_anc, m_dim = 8, 5, 3
    donor_blks = [rng.normal(size=(100, dim)) for _ in range(3)]
    a_s1_pop = zsm.stabilize(0.2 * rng.normal(size=(dim, dim)), cap=0.85)
    pop_c = zg3m.fit_colored_s1_population(donor_blks, a_s1_pop, m_dim, q_shrink=0.5, q_ridge=1e-4, f_pop_ridge=5.0, f_cap=0.95)
    st_pre = rng.normal(size=(60, dim))
    cand_f, f_mat, q_xi_loc, q_xi_mix, q_eps_loc, q_eps_mix = zg3m.select_colored_f_filtering_cv(
        st_pre, a_s1_pop, pop_c, n_anc, eval_horizons=[2, 4], f_candidates=["inf", 10.0, 1.0], f_cap=0.95, n_folds=3,
        q_shrink=0.5, q_ridge=1e-4, obs_noise=1e-3,
    )
    assert cand_f in ("inf", 10.0, 1.0)
    assert f_mat.shape == (m_dim, m_dim)
    assert q_eps_mix.shape == (dim, dim) and q_xi_mix.shape == (m_dim, m_dim)
    assert float(np.min(np.linalg.eigvalsh(q_eps_mix))) > 0.0

    w_raw, _, x_pop, y_pop = scam.build_raw_arp(donor_blks, p=3, ridge=1.0)
    w_pop, _, _, _, _ = scam.stabilize_companion(w_raw, p=3, cap=0.95)
    q_top_pop = zsm.reg_cov(y_pop - x_pop @ w_pop.T, shrink=0.5, ridge=1e-4)
    cand_ar, a_ar, q_loc_ar, q_mix_ar, diag_ar = zg3m.select_arp_filtering_cv(
        st_pre, w_pop, q_top_pop, p=3, n_anc=n_anc, eval_horizons=[2, 4], candidates=["inf", 5.0], cap=0.95, n_folds=3,
        q_shrink=0.5, q_ridge=1e-4, obs_noise=1e-3,
    )
    assert cand_ar in ("inf", 5.0)
    assert a_ar.shape == (dim * 3, dim * 3)
    assert float(diag_ar["rho_fixed"]) <= 0.95 + 1e-9
    assert q_loc_ar.shape == (dim, dim) and q_mix_ar.shape == (dim, dim)


def test_selftest_cli() -> None:
    res = z_pool_gen3_closure.selftest()
    assert res["schema"] == "magi_hg.z_pool_gen3_closure.selftest.v1"
    assert res["synthetic"]["colored_yw_exact_err"] <= 1e-11
    assert res["synthetic"]["gen2_bound_ineq_holds"] is True

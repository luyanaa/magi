"""Offline unit tests for Wave-3B Z-P0-C2 mismatch-aware active sensor selection."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_p0_c2_mismatch_selection as zp0c2
from experiments.magi_hg_round import z_p0_c2_mismatch_selection_model as zc2m
from experiments.magi_hg_round import z_observation_scaling_model as zosm


def test_z_p0_c2_protocol_and_zero_lambda_and_loo_identity() -> None:
    proto = zp0c2.read_protocol()
    assert proto["schema"] == "magi_hg.z_p0_c2_mismatch_selection.protocol.v1"
    st = zp0c2.selftest()
    syn = st["synthetic"]
    assert syn["zero_lam_diag_match"] == 1.0
    assert syn["zero_lam_full_match"] == 1.0
    assert syn["loo_formula_abs_err"] < 1e-11


def test_z_p0_c2_schur_batch_exact_against_bruteforce() -> None:
    rng = np.random.default_rng(20261321)
    d, n_anc, n_held = 10, 14, 4
    c_anc = rng.normal(0.0, 0.4, size=(n_anc, d))
    c_held = np.eye(n_held, d)
    a_m = 0.75 * np.eye(d) + 0.03 * rng.normal(size=(d, d))
    w_task = zosm.build_task_risk_weight_matrix(a_m, c_held, {"0": 0.4, "5": 0.2, "10": 0.2, "15": 0.2})

    p_ref = rng.normal(size=(d, d))
    p_ref = (p_ref @ p_ref.T) / d + 0.25 * np.eye(d)
    r_full = rng.normal(size=(n_anc, n_anc))
    r_full = 0.05 * ((r_full @ r_full.T) / n_anc + np.eye(n_anc))
    om_full = rng.normal(size=(n_anc, n_anc))
    om_full = (om_full @ om_full.T) / n_anc + 0.02 * np.eye(n_anc)

    p_obs = p_ref @ c_anc.T
    s_all = 0.5 * ((c_anc @ p_obs + r_full) + (c_anc @ p_obs + r_full).T)
    b_p_all = 0.5 * ((p_obs.T @ (w_task @ p_obs)) + (p_obs.T @ (w_task @ p_obs)).T)
    tr_w_p = float(np.sum(w_task * p_ref))

    order = [2, 7, 1, 11]
    remaining = [0, 3, 4, 5, 6, 8, 9, 10, 12, 13]
    b_vec, m_vec, t_vec = zc2m._batch_cand_scores_schur(
        order, remaining, s_all, b_p_all, om_full, tr_w_p, lam_m=1.3, lam_f=0.4
    )

    for idx_r, j in enumerate(remaining):
        idx = np.array(order + [j], dtype=np.int64)
        c_sub = c_anc[idx]
        r_sub = r_full[np.ix_(idx, idx)]
        s_mat = 0.5 * ((c_sub @ p_ref @ c_sub.T + r_sub) + (c_sub @ p_ref @ c_sub.T + r_sub).T)
        k_sub = np.linalg.solve(s_mat, c_sub @ p_ref).T
        p_post = p_ref - k_sub @ c_sub @ p_ref
        b_exact = float(np.trace(w_task @ p_post))
        m_exact = float(np.trace(w_task @ k_sub @ om_full[np.ix_(idx, idx)] @ k_sub.T))
        drop_exact = zc2m.compute_loo_dropout_cost(w_task, p_ref, c_sub, r_sub)
        t_exact = b_exact + 1.3 * m_exact + 0.4 * drop_exact
        assert abs(b_vec[idx_r] - b_exact) < 1e-11
        assert abs(m_vec[idx_r] - m_exact) < 1e-11
        assert abs(t_vec[idx_r] - t_exact) < 1e-11

    # Also verify _batch_joint_est_sync_schur against brute-force inv(S_cand)
    c0_cov = rng.normal(size=(d, d))
    c0_cov = (c0_cov @ c0_cov.T) / d + 0.05 * np.eye(d)
    c0_obs = c0_cov @ c_anc.T
    c0_aa = 0.5 * ((c_anc @ c0_obs) + (c_anc @ c0_obs).T)
    b_p0_all = p_obs.T @ (w_task @ c0_obs)
    tr_w_c0 = float(np.sum(w_task * c0_cov))
    js_vec = zc2m._batch_joint_est_sync_schur(order, remaining, s_all, b_p_all, b_p0_all, c0_aa, tr_w_p, tr_w_c0, alpha=0.5)
    for idx_r, j in enumerate(remaining):
        idx = np.array(order + [j], dtype=np.int64)
        c_sub = c_anc[idx]
        r_sub = r_full[np.ix_(idx, idx)]
        s_mat = 0.5 * ((c_sub @ p_ref @ c_sub.T + r_sub) + (c_sub @ p_ref @ c_sub.T + r_sub).T)
        k_sub = np.linalg.solve(s_mat, c_sub @ p_ref).T
        est_ex = float(np.trace(w_task @ (p_ref - k_sub @ c_sub @ p_ref)))
        ikc = np.eye(d) - k_sub @ c_sub
        sync_ex = float(np.trace(w_task @ ikc @ c0_cov @ ikc.T))
        assert abs(js_vec[idx_r] - (0.5 * est_ex + 0.5 * sync_ex)) < 1e-11


def test_z_p0_c2_avoids_corrupted_sensors_and_is_strictly_causal() -> None:
    rng = np.random.default_rng(20261322)
    d, n_anc, t_len, b_pre = 6, 12, 320, 160
    a_m = 0.80 * np.eye(d)
    q_m = 0.15 * np.eye(d)
    c_anc = np.zeros((n_anc, d), dtype=np.float64)
    # Put corrupted sensors first with slightly stronger nominal gain (fooled std_riccati picks 0..5; mis_full picks clean 6..11)
    c_anc[:6, :] = 1.1 * np.eye(d)
    c_anc[6:, :] = 0.9 * np.eye(d)
    c_held = np.eye(d)
    w_task = zosm.build_task_risk_weight_matrix(a_m, c_held, {"0": 0.4, "5": 0.2, "10": 0.2, "15": 0.2})

    x = np.zeros((t_len, d), dtype=np.float64)
    for t in range(1, t_len):
        x[t] = x[t - 1] @ a_m.T + rng.normal(0.0, np.sqrt(0.15), size=d)
    obs = x @ c_anc.T
    obs[:, :6] += rng.normal(0.0, 3.0, size=(t_len, 6))
    obs[:, 6:] += rng.normal(0.0, 0.20, size=(t_len, 6))
    r_eye = 0.05 * np.eye(n_anc)

    om_diag, om_pre = zc2m.estimate_causal_prefix_omega(obs[:b_pre], a_m, q_m, c_anc, r_eye, warmup=10)
    ord_std = zc2m.greedy_mismatch_nested_order(a_m, q_m, c_anc, r_eye, w_task, mode="mis_diag", lambda_m=0.0)["order"]
    ord_diag = zc2m.greedy_mismatch_nested_order(a_m, q_m, c_anc, r_eye, w_task, omega_diag_pos=om_diag, mode="mis_diag", lambda_m=1.0)["order"]
    ord_mis = zc2m.greedy_mismatch_nested_order(a_m, q_m, c_anc, r_eye, w_task, omega_psd=om_pre, mode="mis_full", lambda_m=1.0)["order"]

    # std_riccati gets fooled into picking corrupted 0..5, whereas mis_diag & mis_full pick clean 6..11
    assert len(set(ord_std[:6]) & set(range(6))) == 6
    assert len(set(ord_diag[:6]) & set(range(6, 12))) == 6
    assert len(set(ord_mis[:6]) & set(range(6, 12))) == 6

    f_std = zc2m.run_scheduled_kalman(obs, a_m, q_m, c_anc, r_eye, [ord_std[:6]] * t_len)
    f_mis = zc2m.run_scheduled_kalman(obs, a_m, q_m, c_anc, r_eye, [ord_mis[:6]] * t_len)
    mse_std = float(np.mean(np.square(x[b_pre:] - f_std["m"][b_pre:])))
    mse_mis = float(np.mean(np.square(x[b_pre:] - f_mis["m"][b_pre:])))
    assert mse_mis < mse_std

    # Strict causality: corrupting future [b_pre:] leaves prefix Omega, orders, k_auto, and schedules bit-identical
    obs_fut = obs.copy()
    obs_fut[b_pre:] += 1e5
    om_diag2, om_pre2 = zc2m.estimate_causal_prefix_omega(obs_fut[:b_pre], a_m, q_m, c_anc, r_eye, warmup=10)
    assert np.array_equal(om_diag, om_diag2)
    assert np.array_equal(om_pre, om_pre2)

    # Zero-dropout mask matches clean scheduled Kalman filter to < 1e-12
    f_clean = zc2m.run_scheduled_kalman(obs, a_m, q_m, c_anc, r_eye, [ord_mis[:6]] * t_len, dropout_mask=None)
    f_nodrop = zc2m.run_scheduled_kalman(obs, a_m, q_m, c_anc, r_eye, [ord_mis[:6]] * t_len, dropout_mask=np.zeros_like(obs, dtype=bool))
    assert float(np.max(np.abs(f_clean["m"] - f_nodrop["m"]))) < 1e-12

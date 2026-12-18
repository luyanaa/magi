"""Unit tests for Z-Pool-Gen-Closure: adjoint Lyapunov gradients, SPG recovery, and realizability detection."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import z_pool_gen_closure, z_pool_gen_closure_model as zgcm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_adjoint_lyapunov_gradient_matches_finite_diff() -> None:
    rng = np.random.default_rng(1001)
    dim = 8
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.88)
    m = rng.normal(size=(dim, 20))
    q = (m @ m.T) / 20.0 + 0.05 * np.eye(dim)
    q0 = 0.5 * np.eye(dim)
    lags = (0, 1, 2, 5, 10)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    a_pows = {0: np.eye(dim)}
    for k in range(1, 11):
        a_pows[k] = a_pows[k - 1] @ a
    gammas = {k: rng.normal(size=(dim, dim)) for k in lags}
    gammas[0] = (m @ m.T) / 10.0 + 0.1 * np.eye(dim)

    for w_test in ({0: 1.0}, weights):
        _, g_ana = zgcm.lyapunov_moment_obj_and_grad(q, a, a_pows, gammas, w_test, q0, lam=0.15)
        eps = 1e-6
        for i, j in ((0, 0), (2, 5), (4, 4), (1, 7)):
            dq = np.zeros_like(q)
            dq[i, j] += eps
            dq[j, i] += eps  # keep symmetric perturbation so <grad, dq> tests true symmetric gradient
            op, _ = zgcm.lyapunov_moment_obj_and_grad(q + dq, a, a_pows, gammas, w_test, q0, lam=0.15)
            om, _ = zgcm.lyapunov_moment_obj_and_grad(q - dq, a, a_pows, gammas, w_test, q0, lam=0.15)
            num_dir = (op - om) / 2.0
            ana_dir = float(np.sum(g_ana * dq))
            assert abs(ana_dir - num_dir) <= 1e-8 * max(1.0, abs(ana_dir))


def test_realizable_system_recovers_exact_q_and_zero_neg_eigs() -> None:
    rng = np.random.default_rng(1002)
    dim = 10
    a = zsm.stabilize(0.2 * rng.normal(size=(dim, dim)), cap=0.88)
    m = rng.normal(size=(dim, 30))
    q_true = (m @ m.T) / 30.0 + 0.08 * np.eye(dim)
    p_star = solve_discrete_lyapunov(a, q_true)
    p_star = 0.5 * (p_star + p_star.T)
    gammas = {0: p_star, 1: a @ p_star, 2: (a @ a) @ p_star}

    diag = zgcm.gen0_diagnostics(a, q_true, gammas, [rng.normal(size=(50, dim))], transient_max_h=10, res_lags=(1, 2))
    assert diag["d_neg_count"] == 0
    assert diag["d_min_eig"] >= 0.04
    assert diag["yule_walker_rel_err"] <= 1e-12
    assert diag["stationary_cov_rel_err"] <= 1e-12

    q_rec, opt = zgcm.solve_lyapunov_moment_q(a, {0: p_star}, {0: 1.0}, np.eye(dim), lam=0.0, min_eig=1e-5, maxiter=80, tol=1e-8)
    assert opt["kkt_res"] <= 1e-6
    assert float(np.max(np.abs(q_rec - q_true))) <= 1e-6


def test_non_realizable_g3_strictly_beats_g2_on_stationary_cov() -> None:
    rng = np.random.default_rng(1003)
    dim = 10
    a_true = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.85)
    q_true = 0.2 * np.eye(dim) + 0.05 * (rng.normal(size=(dim, 15)) @ rng.normal(size=(15, dim)) / 15.0)
    p_star = solve_discrete_lyapunov(a_true, q_true)
    p_star = 0.5 * (p_star + p_star.T)

    # Corrupt dynamics toward non-realizable regime D = P_* - A_bad P_* A_bad^T having negative eigs
    a_bad = zsm.stabilize(a_true + 0.32 * rng.normal(size=(dim, dim)), cap=0.92)
    diag = zgcm.gen0_diagnostics(a_bad, q_true, {0: p_star, 1: a_true @ p_star}, [rng.normal(size=(40, dim))])
    assert diag["d_neg_count"] > 0
    assert diag["d_min_eig"] < 0.0

    q_g2 = zgcm.project_psd(p_star - a_bad @ p_star @ a_bad.T, min_eig=1e-5)
    q_g3, opt = zgcm.solve_lyapunov_moment_q(a_bad, {0: p_star}, {0: 1.0}, q_true, lam=0.0, min_eig=1e-5, maxiter=100, tol=1e-7)
    p_g2 = solve_discrete_lyapunov(a_bad, q_g2)
    p_g3 = solve_discrete_lyapunov(a_bad, q_g3)
    err_g2 = float(np.linalg.norm(p_g2 - p_star, ord="fro"))
    err_g3 = float(np.linalg.norm(p_g3 - p_star, ord="fro"))
    assert err_g3 < err_g2
    assert opt["obj_opt"] <= opt["obj_init"]


def test_selftest_passes() -> None:
    res = z_pool_gen_closure.selftest()
    assert res["schema"] == "magi_hg.z_pool_gen_closure.selftest.v1"
    assert res["synthetic"]["exact_q_recovery_max_abs_err"] <= 1e-6

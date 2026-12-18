"""Unit tests for Z-Pool-Realization (S0-S4, S1 adjoint gradient, Ho-Kalman exactness, AR(p) causal filter)."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_pool_realization, z_pool_realization_model as zrm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_s1_analytical_gradient_matches_finite_diff() -> None:
    rng = np.random.default_rng(101)
    dim = 12
    blk = rng.normal(0.0, 1.0, size=(120, dim))
    horizons = (1, 2, 3, 5, 10)
    s_xx, s_yx, y_e = zrm.sufficient_stats_multihorizon([blk], horizons)
    a0 = 0.08 * rng.normal(size=(dim, dim))
    prior = 0.03 * rng.normal(size=(dim, dim))
    _, g_ana = zrm.s1_loss_and_grad(a0.ravel(), dim, s_xx, s_yx, horizons, y_e, 0.25, prior)

    eps = 1e-6
    g_num = np.zeros_like(g_ana)
    for idx in range(g_ana.size):
        dp = np.zeros_like(g_ana)
        dp[idx] = eps
        lp, _ = zrm.s1_loss_and_grad(a0.ravel() + dp, dim, s_xx, s_yx, horizons, y_e, 0.25, prior)
        lm, _ = zrm.s1_loss_and_grad(a0.ravel() - dp, dim, s_xx, s_yx, horizons, y_e, 0.25, prior)
        g_num[idx] = (lp - lm) / (2.0 * eps)

    max_err = float(np.max(np.abs(g_ana - g_num)))
    assert max_err <= 1e-7


def test_ho_kalman_exact_rank4_recovery() -> None:
    rng = np.random.default_rng(202)
    n_y, n_u, rank = 7, 11, 4
    a_true = np.array(
        [
            [0.88, 0.12, 0.0, 0.0],
            [-0.10, 0.86, 0.05, 0.0],
            [0.0, 0.0, 0.72, 0.08],
            [0.0, 0.0, -0.06, 0.65],
        ]
    )
    g_true = rng.normal(0.0, 0.3, size=(rank, n_u))
    h_true = rng.normal(0.0, 0.3, size=(n_y, rank))
    markov = []
    p_pow = np.eye(rank)
    for k in range(15):
        if k > 0:
            p_pow = p_pow @ a_true
        markov.append(h_true @ p_pow @ g_true)

    h_r, a_r, g_r, svs, recon = zrm.ho_kalman_realization(markov, block_rows=8, block_cols=8, rank=4, cap=0.995)
    assert h_r.shape == (n_y, 4)
    assert a_r.shape == (4, 4)
    assert g_r.shape == (4, n_u)
    assert svs[4] <= 1e-11 * svs[0]
    err = max(float(np.max(np.abs(m - r))) for m, r in zip(markov, recon))
    assert err <= 1e-10


def test_arp_kalman_causal_and_p1_equivalence() -> None:
    rng = np.random.default_rng(303)
    dim, n_anc, t_len = 8, 5, 40
    a1 = 0.2 * rng.normal(size=(dim, dim))
    a1 = zsm.stabilize(a1, cap=0.9)
    q1 = 0.05 * np.eye(dim)
    obs = rng.normal(size=(t_len, n_anc))
    r_obs = 1e-4 * np.eye(n_anc)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, dim - n_anc))])

    m_ref, _ = zsm.kalman_filter(obs, a1, q1, c_obs, r_obs)
    m_p1 = zrm.kalman_filter_arp(obs, a1, q1, dim, n_anc, r_obs)
    assert float(np.max(np.abs(m_ref - m_p1))) <= 1e-10

    # AR(3) strict causality when perturbing future anchors after t=20
    a_c = np.zeros((dim * 3, dim * 3))
    a_c[:dim, :] = 0.1 * rng.normal(size=(dim, dim * 3))
    a_c[dim:, :-dim] = np.eye(dim * 2)
    a_c = zsm.stabilize(a_c, cap=0.95)
    obs_pert = obs.copy()
    obs_pert[21:] += 50.0
    m_base = zrm.kalman_filter_arp(obs, a_c, q1, dim, n_anc, r_obs)
    m_pert = zrm.kalman_filter_arp(obs_pert, a_c, q1, dim, n_anc, r_obs)
    assert float(np.max(np.abs(m_base[:21] - m_pert[:21]))) == 0.0


def test_selftest_passes() -> None:
    res = z_pool_realization.selftest()
    assert res["schema"] == "magi_hg.z_pool_realization.selftest.v1"
    assert res["synthetic"]["hankel_exact_rank4_max_abs_err"] <= 1e-10
    assert res["synthetic"]["s1_gradient_max_abs_err"] <= 1e-7

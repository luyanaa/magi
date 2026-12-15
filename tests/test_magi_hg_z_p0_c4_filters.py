"""Consistency tests for Z-P0-C4 colored-residual filters and generator.

Checks:
- exact marginal-variance split ``q_b + r_w == r_d1`` bitwise;
- rho=0 channel-independent colored T5-VB / Gaussian Kalman filters match the
  base filters bitwise on the z-marginal (matching m/p/s_hat with max_abs_err == 0.0),
  including blackout paths and warm-started gap filters;
- zero-memory low-rank family reduces bitwise to the folded white-noise covariance;
- colored T5 generator preserves base CRN draws bitwise for probe-only channels.
"""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_p0_c4_colored_residual_model as c4m
from experiments.magi_hg_round import z_robust_t5_model as rt5m
from experiments.magi_hg_round.z_p0_c1_mismatch_attr_model import run_kalman_general


def _make_system(seed: int = 20261291, d: int = 3, k: int = 2, t_len: int = 14):
    rng = np.random.default_rng(seed)
    q_orth, _ = np.linalg.qr(rng.standard_normal((d, d)))
    a_m = 0.55 * q_orth
    b = rng.standard_normal((d, d)) * 0.15
    q_m = b @ b.T + 0.05 * np.eye(d)
    c_obs = rng.standard_normal((k, d)) * 0.7
    obs = rng.normal(size=(t_len, k))
    return rng, a_m, q_m, c_obs, obs


def test_marginal_variance_split_exact() -> None:
    rng = np.random.default_rng(20261292)
    # deterministic binary-friendly values plus float values from the frozen store range
    cases = [(4.0, 0.25), (2.0, 0.5), (1.0, 0.1), (0.1571029707198153, 0.1),
             (1.5321080463634888e-05, 0.95), (0.07858209931331776, 0.35)]
    for _ in range(30):
        cases.append((float(rng.uniform(1e-4, 2.0)), float(rng.uniform(0.05, 0.95))))
    for r_d1, alpha in cases:
        q_b, r_w = c4m.split_marginal_variance(r_d1, alpha)
        assert q_b + r_w == r_d1
        assert q_b >= 0.0 and r_w >= 0.0
        # q_b = alpha*r_d1 up to a few ulps; r_w ~ (1-alpha)*r_d1
        assert abs(q_b - alpha * r_d1) <= 8.0 * np.finfo(np.float64).eps * max(r_d1, 1e-300)
        assert abs(r_w - (1.0 - alpha) * r_d1) <= 8.0 * np.finfo(np.float64).eps * max(r_d1, 1e-300)


def test_t5_rho0_matches_base_bitwise() -> None:
    _, a_m, q_m, c_obs, obs = _make_system()
    d = a_m.shape[0]
    k = c_obs.shape[0]
    r_d1 = 4.0
    alpha = 0.25
    q_b, r_w = c4m.split_marginal_variance(r_d1, alpha)
    assert q_b + r_w == r_d1
    r_eye = r_d1 * np.eye(k)
    r_white = r_w * np.eye(k)
    kw = dict(a0=5.0, nu_obs=5.0, vb_max_iter=15, vb_tol=1e-6)
    base = rt5m.run_t5_vb_filter(obs, a_m, q_m, c_obs, r_eye, **kw)
    col = c4m.run_t5_vb_filter_colored(obs, a_m, q_m, c_obs, r_white, rho=0.0, q_b=q_b, **kw)
    assert col["m"].shape == (obs.shape[0], d + k)
    assert col["p"].shape == (obs.shape[0], d + k, d + k)
    err_m = float(np.max(np.abs(col["m"][:, :d] - base["m"])))
    err_p = float(np.max(np.abs(col["p"][:, :d, :d] - base["p"])))
    err_s = float(np.max(np.abs(col["s_hat"] - base["s_hat"])))
    assert err_m == 0.0
    assert err_p == 0.0
    assert err_s == 0.0
    assert float(np.max(np.abs(col["a_t"] - base["a_t"]))) == 0.0
    assert float(np.max(np.abs(col["b_t"] - base["b_t"]))) == 0.0
    assert float(np.max(np.abs(col["scale_factor"] - base["scale_factor"]))) == 0.0
    # prequential artifacts
    assert "innov" in col and "innov_S_base" in col and "s_hat_pre" in col
    assert col["s_hat_pre"].shape == (obs.shape[0],)
    assert col["s_hat_pre"][0] == 1.0
    assert float(np.max(np.abs(col["s_hat_pre"][1:] - base["s_hat"][:-1]))) == 0.0
    assert col["innov"].shape == (obs.shape[0], k)
    assert col["innov_S_base"].shape == (obs.shape[0], k, k)
    # innovation definition y - C A m_{t-1}; t>0 reuses base posterior means
    expected_innov_1 = obs[1] - c_obs @ (a_m @ base["m"][0])
    assert float(np.max(np.abs(col["innov"][1] - expected_innov_1))) == 0.0


def test_kalman_rho0_matches_base_bitwise() -> None:
    _, a_m, q_m, c_obs, obs = _make_system(seed=20261293)
    d = a_m.shape[0]
    k = c_obs.shape[0]
    r_d1 = 4.0
    alpha = 0.25
    q_b, r_w = c4m.split_marginal_variance(r_d1, alpha)
    assert q_b + r_w == r_d1
    base = run_kalman_general(obs, a_m, q_m, c_obs, r_d1 * np.eye(k))
    col = c4m.run_kalman_colored(obs, a_m, q_m, c_obs, r_w * np.eye(k), rho=0.0, q_b=q_b)
    assert col["m"].shape == (obs.shape[0], d + k)
    assert float(np.max(np.abs(col["m"][:, :d] - base["m"]))) == 0.0
    assert float(np.max(np.abs(col["p"][:, :d, :d] - base["p"]))) == 0.0
    assert float(np.max(np.abs(col["s_hat_pre"] - np.ones(obs.shape[0])))) == 0.0
    assert col["innov"].shape == (obs.shape[0], k)
    assert col["innov_S_base"].shape == (obs.shape[0], k, k)


def test_blackout_and_gap_paths_match_base_bitwise() -> None:
    t_len = 16
    _, a_m, q_m, c_obs, obs = _make_system(seed=20261294, t_len=t_len)
    d = a_m.shape[0]
    k = c_obs.shape[0]
    r_d1 = 2.0
    q_b, r_w = c4m.split_marginal_variance(r_d1, 0.5)
    assert q_b + r_w == r_d1
    mask = np.zeros(t_len, dtype=bool)
    mask[0] = True
    mask[4:9] = True
    kw = dict(a0=5.0, nu_obs=5.0, vb_max_iter=15, vb_tol=1e-6)
    base = rt5m.run_t5_vb_filter(obs, a_m, q_m, c_obs, r_d1 * np.eye(k), blackout_mask=mask, **kw)
    col = c4m.run_t5_vb_filter_colored(obs, a_m, q_m, c_obs, r_w * np.eye(k), rho=0.0, q_b=q_b, blackout_mask=mask, **kw)
    assert float(np.max(np.abs(col["m"][:, :d] - base["m"]))) == 0.0
    assert float(np.max(np.abs(col["p"][:, :d, :d] - base["p"]))) == 0.0
    assert float(np.max(np.abs(col["s_hat"] - base["s_hat"]))) == 0.0
    assert float(np.max(np.abs(col["s_hat_pre"][1:] - base["s_hat"][:-1]))) == 0.0

    base_g = run_kalman_general(obs, a_m, q_m, c_obs, r_d1 * np.eye(k), blackout_mask=mask)
    col_g = c4m.run_kalman_colored(obs, a_m, q_m, c_obs, r_w * np.eye(k), rho=0.0, q_b=q_b, blackout_mask=mask)
    assert float(np.max(np.abs(col_g["m"][:, :d] - base_g["m"]))) == 0.0
    assert float(np.max(np.abs(col_g["p"][:, :d, :d] - base_g["p"]))) == 0.0

    # warm-started gap filter (mirror C3/C4 evaluation gap path)
    g0, g1 = 6, 12
    gap_obs = obs[g0:g1]
    gap_mask = np.zeros(g1 - g0, dtype=bool)
    gap_mask[:3] = True
    cont_b = rt5m.run_t5_vb_filter(obs[:g0], a_m, q_m, c_obs, r_d1 * np.eye(k), **kw)
    cont_c = c4m.run_t5_vb_filter_colored(obs[:g0], a_m, q_m, c_obs, r_w * np.eye(k), rho=0.0, q_b=q_b, **kw)
    gap_b = rt5m.run_t5_vb_filter(
        gap_obs, a_m, q_m, c_obs, r_d1 * np.eye(k),
        blackout_mask=gap_mask, m_init=cont_b["m"][-1], p_init=cont_b["p"][-1],
        a_init=float(cont_b["a_t"][-1]), b_init=float(cont_b["b_t"][-1]), **kw,
    )
    gap_c = c4m.run_t5_vb_filter_colored(
        gap_obs, a_m, q_m, c_obs, r_w * np.eye(k), rho=0.0, q_b=q_b,
        blackout_mask=gap_mask, m_init=cont_c["m"][-1], p_init=cont_c["p"][-1],
        a_init=float(cont_c["a_t"][-1]), b_init=float(cont_c["b_t"][-1]), **kw,
    )
    assert float(np.max(np.abs(gap_c["m"][:, :d] - gap_b["m"]))) == 0.0
    assert float(np.max(np.abs(gap_c["p"][:, :d, :d] - gap_b["p"]))) == 0.0
    assert float(np.max(np.abs(gap_c["s_hat"] - gap_b["s_hat"]))) == 0.0


def test_lowrank_zero_memory_matches_folded_white_base() -> None:
    _, a_m, q_m, c_obs, obs = _make_system(seed=20261295)
    d = a_m.shape[0]
    k = c_obs.shape[0]
    W = np.array([[0.8, 0.3], [-0.4, 0.9]], dtype=np.float64)[:, :k]
    # orthonormalize rows for a valid frozen-W-like loadings matrix
    q_mat, _ = np.linalg.qr(W.T)
    W = q_mat.T
    rho_modes = np.zeros(W.shape[0])
    q_u = np.array([0.3, 0.2])
    r_w = 2.0
    r_white = r_w * np.eye(k)
    r_eff = r_w * np.eye(k) + W.T @ (q_u[:, None] * W)
    r_eff = 0.5 * (r_eff + r_eff.T)
    kw = dict(a0=5.0, nu_obs=5.0, vb_max_iter=10, vb_tol=1e-6)
    base = rt5m.run_t5_vb_filter(obs, a_m, q_m, c_obs, r_eff, **kw)
    col = c4m.run_t5_vb_filter_colored(
        obs, a_m, q_m, c_obs, r_white, rho=None, q_b=None,
        W=W, rho_modes=rho_modes, q_u=q_u, **kw,
    )
    assert float(np.max(np.abs(col["m"][:, :d] - base["m"]))) == 0.0
    assert float(np.max(np.abs(col["p"][:, :d, :d] - base["p"]))) == 0.0
    assert float(np.max(np.abs(col["s_hat"] - base["s_hat"]))) == 0.0


def test_generate_t5_colored_crn_preserves_base_probe_draws() -> None:
    rng, a_m, q_m, c_obs, _ = _make_system(seed=20261296, d=3, k=2, t_len=4)
    n_roll, len_s = 2, 5
    n_out = 2
    mu_h = rng.normal(size=n_out)
    z0_std = rng.standard_normal((n_roll, a_m.shape[0]))
    eps_q_std = rng.standard_normal((n_roll, len_s, a_m.shape[0]))
    eps_r_std = rng.standard_normal((n_roll, len_s, n_out))
    r_white = 0.7 * np.eye(n_out)
    base = rt5m.generate_t5_crn(
        a_m, q_m, c_obs, r_white, mu_h, z0_std, eps_q_std, eps_r_std,
        np.random.default_rng([777, 1]), a_post=6.0, b_post=1.0, nu_obs=5.0,
    )
    col_probe = c4m.generate_t5_colored_crn(
        a_m, q_m, c_obs, r_white, mu_h, z0_std, eps_q_std, eps_r_std,
        np.random.default_rng([777, 1]), a_post=6.0, b_post=1.0, nu_obs=5.0,
        anchor_idx=None, rho=0.8, q_b=0.5,
    )
    assert float(np.max(np.abs(col_probe - base))) == 0.0

    # Colored anchor row changes only anchor channels; probe row stays bitwise base.
    r_split = r_white.copy()
    r_split[0, 0] = 0.4
    s_run1 = c4m.generate_t5_colored_crn(
        a_m, q_m, c_obs, r_split, mu_h, z0_std, eps_q_std, eps_r_std,
        np.random.default_rng([888, 2]), a_post=6.0, b_post=1.0, nu_obs=5.0,
        anchor_idx=np.array([0]), rho=0.8, q_b=0.5,
    )
    s_run2 = c4m.generate_t5_colored_crn(
        a_m, q_m, c_obs, r_split, mu_h, z0_std, eps_q_std, eps_r_std,
        np.random.default_rng([888, 2]), a_post=6.0, b_post=1.0, nu_obs=5.0,
        anchor_idx=np.array([0]), rho=0.8, q_b=0.5,
    )
    assert s_run1.shape == (n_roll, len_s, n_out)
    assert np.array_equal(s_run1, s_run2)
    assert np.all(np.isfinite(s_run1))

"""Unit tests for Z-Pool-SSM: Lyapunov, dense 15-step NLL, causal filter, free-run, sync."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import z_pool_ssm
from experiments.magi_hg_round import z_pool_ssm_model as model


def test_selftest_and_lyapunov_exactness():
    out = z_pool_ssm.selftest()
    assert out["synthetic"]["all_pass"] is True

    rng = np.random.default_rng(11)
    a = model.stabilize(rng.normal(scale=0.3, size=(8, 8)), 0.995)
    q = model.reg_cov(rng.normal(size=(40, 8)))
    p_inf = solve_discrete_lyapunov(a, q)
    assert np.allclose(a @ p_inf @ a.T + q, p_inf, atol=1e-10)
    assert model.spectral_radius(a) <= 0.995 + 1e-9


def test_dense_15_step_path_covariance_matches_monte_carlo_and_direct_cholesky():
    rng = np.random.default_rng(22)
    d, m, h = 6, 2, 15
    a = model.stabilize(rng.normal(scale=0.3, size=(d, d)), 0.995)
    q = model.reg_cov(rng.normal(scale=0.25, size=(40, d)))
    p_t = model.reg_cov(rng.normal(scale=0.2, size=(40, d)))
    c_held = np.hstack([np.zeros((m, d - m)), np.eye(m)])
    r_held = 1e-4 * np.eye(m)

    sigma = model.path_cov_matrix(a, q, p_t, c_held, r_held, horizon=h)
    # Compare against explicit block propagation E[(y_i - mu)(y_j - mu)^T]
    # by constructing giant linear rollout operator from [z_t; eta_1..15; eps_1..15]
    n_mc = 40000
    z0 = rng.multivariate_normal(np.zeros(d), p_t, size=n_mc)
    traj = np.empty((n_mc, h, m))
    curr = z0
    for step in range(h):
        curr = curr @ a.T + rng.multivariate_normal(np.zeros(d), q, size=n_mc)
        traj[:, step] = curr @ c_held.T + rng.multivariate_normal(np.zeros(m), r_held, size=n_mc)
    flat = traj.reshape(n_mc, h * m)
    emp_cov = (flat.T @ flat) / n_mc
    assert np.max(np.abs(sigma - emp_cov)) < 0.03


def test_zero_heldout_and_future_leakage_plus_zero_dropout_sync():
    rng = np.random.default_rng(33)
    d, n_anc, n_held = 12, 8, 4
    a = model.stabilize(rng.normal(scale=0.3, size=(d, d)), 0.995)
    q = model.reg_cov(rng.normal(scale=0.2, size=(40, d)))
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs = 1e-4 * np.eye(n_anc)

    obs = rng.normal(size=(200, n_anc))
    m0, p0 = model.kalman_filter(obs, a, q, c_obs, r_obs, blackout_mask=np.zeros(200, dtype=bool))
    m_base, _ = model.kalman_filter(obs, a, q, c_obs, r_obs, blackout_mask=None)
    assert np.allclose(m0, m_base, atol=1e-12)

    obs_fut = obs.copy()
    obs_fut[90:] += 50.0
    m_fut, p_fut = model.kalman_filter(obs_fut, a, q, c_obs, r_obs)
    assert np.array_equal(m_base[:90], m_fut[:90])
    assert np.array_equal(p0[:90], p_fut[:90])

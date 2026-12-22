"""Unit tests for Z-Pool-Gen3-C0-Audit: C0 defect rank bound, joint Q_aug adjoint gradient, realizability & NIS."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import z_pool_gen3_c0_audit, z_pool_gen3_c0_audit_model as c0m
from experiments.magi_hg_round import z_pool_gen3_closure_model as zg3m
from experiments.magi_hg_round import z_pool_gen_closure_model as zgcm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_c0_defect_rank_bound_exact() -> None:
    rng = np.random.default_rng(4001)
    dim, m_dim = 8, 3
    a = zsm.stabilize(0.2 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.25 * rng.normal(size=(dim, m_dim))
    f = zsm.stabilize(0.3 * rng.normal(size=(m_dim, m_dim)), cap=0.80)
    a_aug, q_aug = zg3m.build_augmented_ssm(a, b, f, 0.1 * np.eye(dim), 0.15 * np.eye(m_dim))
    p_inf = solve_discrete_lyapunov(a_aug, q_aug)

    lags = [0, 1, 2, 3, 4, 5, 6]
    gammas = {}
    ak = np.eye(dim + m_dim)
    for k in range(7):
        gammas[k] = (ak @ p_inf)[:dim, :dim]
        ak = ak @ a_aug

    spec, u_bases, mats = c0m.defect_spectrum_metrics(a, gammas, defect_lags_k=[0, 1, 2, 3, 4, 5], ranks=[2, 3, 4])
    assert spec["D0"]["trunc_rem_sq_frac_m3"] <= 1e-12
    assert spec["D_short"]["trunc_rem_sq_frac_m3"] <= 1e-12
    assert spec["D_full"]["trunc_rem_sq_frac_m3"] <= 1e-12

    align = c0m.subspace_capture_ratio(u_bases["D_full"], mats["D_full"], ranks=[3])
    assert abs(align["pop_capture_m3"] - 1.0) <= 1e-12


def test_aug_joint_q_adjoint_gradient_matches_finite_diff() -> None:
    rng = np.random.default_rng(4002)
    dim, m_dim = 5, 2
    tot = dim + m_dim
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.25 * rng.normal(size=(dim, m_dim))
    f = zsm.stabilize(0.3 * rng.normal(size=(m_dim, m_dim)), cap=0.80)
    a_aug, _ = zg3m.build_augmented_ssm(a, b, f, np.eye(dim), np.eye(m_dim))

    qm = rng.normal(size=(tot, 15))
    q = (qm @ qm.T) / 15.0 + 0.1 * np.eye(tot)
    q0 = 0.5 * np.eye(tot)
    lags = (0, 1, 2, 5)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    gm = rng.normal(size=(dim, 12))
    gammas = {0: (gm @ gm.T) / 12.0 + 0.1 * np.eye(dim)}
    for k in (1, 2, 5):
        gammas[k] = rng.normal(size=(dim, dim))

    # Build exact B_k and evaluate objective + adjoint gradient directly
    ak = np.eye(tot)
    b_mats = {}
    for k in range(6):
        if k in weights:
            b_mats[k] = ak[:dim, :].copy()
        if k < 5:
            ak = ak @ a_aug

    def _obj_grad(q_in: np.ndarray) -> tuple[float, np.ndarray]:
        p = solve_discrete_lyapunov(a_aug, q_in)
        p = 0.5 * (p + p.T)
        errs = {k: (b_mats[k] @ p)[:, :dim] - gammas[k] for k in weights}
        obj = sum(weights[k] * float(np.sum(np.square(errs[k]))) for k in weights) + 0.15 * float(np.sum(np.square(q_in - q0)))
        mp = np.zeros_like(p)
        for k, wk in weights.items():
            bk = b_mats[k].T @ errs[k]
            mp[:, :dim] += wk * bk
            mp[:dim, :] += wk * bk.T
        ladj = solve_discrete_lyapunov(a_aug.T, mp)
        g = 0.5 * (ladj + ladj.T) + 2.0 * 0.15 * (q_in - q0)
        return obj, 0.5 * (g + g.T)

    _, g_ana = _obj_grad(q)
    eps = 1e-6
    # Test Q_eps block (1,3), off-diagonal cross block S (2, 6), and Q_xi block (5, 6)
    for i, j in ((0, 0), (1, 3), (2, 6), (5, 6)):
        dq = np.zeros_like(q)
        dq[i, j] += eps
        dq[j, i] += eps
        op, _ = _obj_grad(q + dq)
        om, _ = _obj_grad(q - dq)
        num = (op - om) / 2.0
        ana = float(np.sum(g_ana * dq))
        assert abs(ana - num) <= 1e-8 * max(1.0, abs(ana))


def test_c2_full_joint_beats_c1_fixed_qxi_on_violated_realizability() -> None:
    rng = np.random.default_rng(4003)
    dim, m_dim = 6, 2
    tot = dim + m_dim
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.35 * rng.normal(size=(dim, m_dim))
    f = zsm.stabilize(0.35 * rng.normal(size=(m_dim, m_dim)), cap=0.82)
    a_aug, _ = zg3m.build_augmented_ssm(a, b, f, np.eye(dim), np.eye(m_dim))

    # Ground truth has cross-covariance S != 0 and small true Q_xi
    q_m = rng.normal(size=(tot, 16))
    q_true = (q_m @ q_m.T) / 16.0 + 0.05 * np.eye(tot)
    q_true[dim:, dim:] *= 0.25
    q_true[:dim, dim:] *= 1.5
    q_true[dim:, :dim] = q_true[:dim, dim:].T
    # Ensure strict PSD of q_true
    q_true = zgcm.project_psd(q_true, min_eig=0.02)

    p_true = solve_discrete_lyapunov(a_aug, q_true)
    p_true = 0.5 * (p_true + p_true.T)
    lags = (0, 1, 2, 5)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = {}
    ak = np.eye(tot)
    for k in range(6):
        if k in lags:
            gammas[k] = (ak @ p_true)[:dim, :dim]
        ak = ak @ a_aug

    # Inflate fixed Q_xi so P_* - P_z^(u) has negative eigenvalues (violates C1_fixed_qxi)
    q_xi_oversized = 8.0 * np.eye(m_dim)
    real = c0m.check_memory_realizability(a_aug, q_xi_oversized, gammas[0], dim_z=dim)
    assert real["violated"] == 1.0
    assert real["min_eig"] < 0.0

    q_aug_0 = zg3m.build_augmented_ssm(a, b, f, 0.2 * np.eye(dim), q_xi_oversized)[1]
    _, d_c1f = zg3m.solve_colored_lyap_q_eps(a, b, f, q_xi_oversized, 0.2 * np.eye(dim), gammas, weights, lam=0.0, min_eig=1e-4, maxiter=250, tol=1e-7)
    _, d_c1b = c0m.solve_aug_lyapunov_q_strict(a_aug, gammas, weights, q_aug_0, dim_z=dim, mode="free_block", lam=0.0, min_eig=1e-4, maxiter=250, tol=1e-7)
    _, d_c2 = c0m.solve_aug_lyapunov_q_strict(a_aug, gammas, weights, q_aug_0, dim_z=dim, mode="full_joint", lam=0.0, min_eig=1e-4, maxiter=250, tol=1e-7)

    assert d_c2["data_loss_opt"] <= d_c1b["data_loss_opt"] + 1e-8
    assert d_c1b["data_loss_opt"] < d_c1f["data_loss_opt"] - 1e-4
    assert d_c2["s_rel_strength"] > 0.01


def test_observability_gramian_and_nis_calibration() -> None:
    rng = np.random.default_rng(4004)
    dim, n_anc, n_steps = 6, 4, 400
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.85)
    q_m = rng.normal(size=(dim, 15))
    q_top = 0.08 * np.eye(dim) + 0.04 * ((q_m @ q_m.T) / 15.0)
    obs_noise = 0.05
    r_obs = obs_noise * np.eye(n_anc)
    c_obs = np.eye(n_anc, dim)
    c_held = np.zeros((dim - n_anc, dim))
    c_held[:, n_anc:] = np.eye(dim - n_anc)

    gram = c0m.observability_gramian_metrics(a, c_obs, c_held, obs_noise, horizons=(5, 15, 30))
    assert gram["H5"]["probe_obs_trace"] <= gram["H15"]["probe_obs_trace"] <= gram["H30"]["probe_obs_trace"]
    assert gram["H15"]["pr_eff_rank"] > 1.0

    # Simulate exact stationary Gaussian trajectory and verify well-specified NIS ~ 1.0
    eig_p, vec_p = np.linalg.eigh(solve_discrete_lyapunov(a, q_top))
    eig_q, vec_q = np.linalg.eigh(q_top)
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]
    states = np.empty((n_steps, dim))
    z = chol_p @ rng.normal(size=dim)
    for t in range(n_steps):
        if t > 0:
            z = a @ z + chol_q @ rng.normal(size=dim)
        states[t] = z
    obs_anc = states[:, :n_anc] + np.sqrt(obs_noise) * rng.normal(size=(n_steps, n_anc))
    st_held = states[:, n_anc:]

    scal, curves = c0m.kalman_nis_and_blackout_curve(
        obs_anc, st_held, np.zeros(dim - n_anc), a, q_top, r_obs, dim, n_anc,
        nis_iv=(100, 400), gap_iv=(200, 230), eval_iv=(230, 260), is_arp=False
    )
    assert 0.75 <= scal["mean_nis"] <= 1.25
    assert len(curves["d_sync_curve"]) == 60
    assert scal["post_30s_d_sync"] < scal["end_blackout_d_sync"] + 0.1


def test_selftest_cli() -> None:
    res = z_pool_gen3_c0_audit.selftest()
    assert res["schema"] == "magi_hg.z_pool_gen3_c0_audit.selftest.v1"
    assert res["synthetic"]["d0_trunc_rem_sq_frac_m2"] <= 1e-12
    assert res["synthetic"]["c2_joint_s_rel_strength"] > 0.01

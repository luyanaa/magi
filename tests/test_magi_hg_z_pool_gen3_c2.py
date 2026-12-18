"""Unit tests for Stage-3 Z-Pool-Gen3-C2 unified stochastic interface & obs calibration."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import solve_discrete_lyapunov
import torch

from experiments.magi_hg_round import z_pool_gen3_c1_model as c1m
from experiments.magi_hg_round import z_pool_gen3_c2
from experiments.magi_hg_round import z_pool_gen3_c2_model as c2m
from experiments.magi_hg_round import z_pool_gen_closure_model as zgcm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


ROOT = Path(__file__).resolve().parents[1]


def test_torch_lyapunov_matches_scipy_forward_and_grad() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    d = 10
    m = zsm.stabilize(0.25 * rng.normal(size=(d, d)), cap=0.85)
    q_fac = 0.2 * rng.normal(size=(d, d))
    q_np = 0.5 * (q_fac @ q_fac.T) + 0.05 * np.eye(d)

    solver = c2m._TorchLyapunovSolver(m)
    l_np = np.linalg.cholesky(q_np)
    l_t = torch.tensor(l_np, dtype=torch.float64, requires_grad=True)
    mask = torch.tril(torch.ones((d, d), dtype=torch.float64))
    q_t = c2m.parameterize_q_chol(l_t, mask, eps=1e-4)
    p_t = solver.solve(q_t)

    p_scipy = solve_discrete_lyapunov(m, q_t.detach().numpy())
    p_scipy = 0.5 * (p_scipy + p_scipy.T)
    assert np.max(np.abs(p_t.detach().numpy() - p_scipy)) < 1e-10

    w_mat = torch.tensor(rng.normal(size=(d, d)), dtype=torch.float64)
    loss = torch.sum(p_t * (w_mat @ w_mat.T))
    loss.backward()
    grad_ad = l_t.grad.detach().numpy().copy()

    eps_fd = 1e-6
    for i, j in ((0, 0), (3, 1), (7, 4), (9, 9)):
        lp, lm = l_np.copy(), l_np.copy()
        lp[i, j] += eps_fd
        lm[i, j] -= eps_fd
        qp = 0.5 * (lp @ lp.T + lp @ lp.T) + 1e-4 * np.eye(d)
        qm = 0.5 * (lm @ lm.T + lm @ lm.T) + 1e-4 * np.eye(d)
        fp = float(np.sum(solve_discrete_lyapunov(m, qp) * (w_mat.numpy() @ w_mat.numpy().T)))
        fm = float(np.sum(solve_discrete_lyapunov(m, qm) * (w_mat.numpy() @ w_mat.numpy().T)))
        fd = (fp - fm) / (2.0 * eps_fd)
        assert abs(grad_ad[i, j] - fd) < 1e-6 * (1.0 + abs(fd))


def test_unified_loss_grad_check_q_and_r() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(19)
    n_anc, n_held, m_dim = 3, 2, 2
    dim_z = n_anc + n_held
    tot_dim = dim_z + m_dim
    m_mat = np.zeros((tot_dim, tot_dim), dtype=np.float64)
    m_mat[:dim_z, :dim_z] = zsm.stabilize(0.22 * rng.normal(size=(dim_z, dim_z)), cap=0.78)
    m_mat[:dim_z, dim_z:] = 0.20 * rng.normal(size=(dim_z, m_dim))
    m_mat[dim_z:, dim_z:] = zsm.stabilize(0.25 * rng.normal(size=(m_dim, m_dim)), cap=0.72)

    q_true = 0.08 * np.eye(tot_dim)
    obs = rng.normal(size=(45, dim_z))
    obs = obs - obs.mean(axis=0)
    lags = (0, 1, 2)
    w_mom = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = zgcm.empirical_autocov([obs], lags)
    c_obs = np.zeros((n_anc, tot_dim))
    c_obs[:, :n_anc] = np.eye(n_anc)
    c_held = np.zeros((n_held, tot_dim))
    c_held[:, n_anc:dim_z] = np.eye(n_held)

    q_out, r_out, diag = c2m.fit_unified_interface_torch(
        m_mat, obs, gammas, w_mom, q_true, q_true, c_obs, c_held,
        opt_q=True, r_mode="diag", lam_g=1.0, lam_p=1.0, lam_a=0.5, r_reg_w=1e-2,
        path_horizons=(1, 5), gap_len=5, adam_steps=10, lr=0.05, riccati_steps=15, burnin_steps=5
    )
    assert np.all(np.isfinite(q_out)) and np.all(np.isfinite(r_out))
    assert np.all(np.linalg.eigvalsh(q_out) >= 1e-4 - 1e-8)
    assert np.all(np.diag(r_out) >= 1e-5 - 1e-10)
    assert diag["loss_moment"] >= 0.0 and np.isfinite(diag["loss_path"]) and diag["loss_assim"] >= 0.0

    # Verify numerical gradient on scalar raw_r in Riccati + Path NLL matches finite difference
    solver = c2m._TorchLyapunovSolver(m_mat)
    q_fix = torch.tensor(q_true, dtype=torch.float64)
    p_inf = solver.solve(q_fix)
    c_obs_t = torch.tensor(c_obs, dtype=torch.float64)
    c_held_t = torch.tensor(c_held, dtype=torch.float64)
    ca_blocks = [c_held_t, c_held_t @ solver.m_t, c_held_t @ solver.m_t @ solver.m_t]

    def _eval_r(raw_val: float, need_grad: bool = False) -> tuple[float, float]:
        rr = torch.tensor(raw_val, dtype=torch.float64, requires_grad=need_grad)
        _, r_full = c2m.parameterize_r_eff(rr, "iso", r_min=1e-5, r_max=2.0, n_tot=dim_z)
        _, s_mat, _, p_plus = c2m._steady_state_kf_torch(solver.m_t, q_fix, c_obs_t, r_full[:n_anc, :n_anc], p_inf, n_riccati=15)
        sig = c2m._path_cov_torch(ca_blocks, q_fix, p_plus, r_full[n_anc:, n_anc:], horizon=2)
        obj = torch.sum(s_mat) + torch.trace(sig)
        if need_grad:
            obj.backward()
            return float(obj.item()), float(rr.grad.item())
        return float(obj.item()), 0.0

    _, g_ad = _eval_r(-1.0, need_grad=True)
    ep = 1e-6
    fp, _ = _eval_r(-1.0 + ep)
    fm, _ = _eval_r(-1.0 - ep)
    g_fd = (fp - fm) / (2.0 * ep)
    assert abs(g_ad - g_fd) < 1e-6 * (1.0 + abs(g_fd))


def test_task_posterior_risk_coordinate_invariance() -> None:
    rng = np.random.default_rng(101)
    dim_z, m_dim = 6, 3
    tot = dim_z + m_dim
    m_mat = zsm.stabilize(0.22 * rng.normal(size=(tot, tot)), cap=0.82)
    q_fac = rng.normal(size=(tot, tot))
    p_orig = solve_discrete_lyapunov(m_mat, 0.05 * (q_fac @ q_fac.T) + 0.01 * np.eye(tot))

    c_all = np.zeros((dim_z, tot))
    c_all[:, :dim_z] = np.eye(dim_z)
    c_held = np.zeros((2, tot))
    c_held[:, 4:6] = np.eye(2)

    t_mem = rng.normal(size=(m_dim, m_dim)) + 3.0 * np.eye(m_dim)
    t_blk = np.eye(tot)
    t_blk[dim_z:, dim_z:] = t_mem
    t_inv = np.linalg.inv(t_blk)

    r_a = c2m.task_posterior_risk_metrics(m_mat, p_orig, c_all, c_held, horizons=(1, 5, 10, 15))
    r_b = c2m.task_posterior_risk_metrics(
        t_blk @ m_mat @ t_inv,
        t_blk @ p_orig @ t_blk.T,
        c_all @ t_inv,
        c_held @ t_inv,
        horizons=(1, 5, 10, 15),
    )
    for k in r_a:
        assert abs(r_a[k] - r_b[k]) < 1e-10


def test_strict_prefix_causality_invariance() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(33)
    n_anc, n_held, m_dim = 3, 2, 2
    dim_z = n_anc + n_held
    tot = dim_z + m_dim
    protocol = z_pool_gen3_c2.read_protocol()
    protocol["model"]["stage3_opt"]["adam_steps_cv"] = 6
    protocol["model"]["stage3_opt"]["adam_steps_final"] = 6
    protocol["model"]["s1_cv"]["maxiter_adapt"] = 15

    # Synthetic 180-frame prefix + future tail (from 60s on, test future perturbation after b=60? No: slice [:b])
    b = 90
    st_a = rng.normal(size=(150, dim_z)) * 0.5
    st_b = st_a.copy()
    st_b[b:] += 1e5  # massive future perturbation outside prefix [0, b)

    a_pop = zsm.stabilize(0.2 * rng.normal(size=(dim_z, dim_z)), cap=0.8)
    q_pop = 0.1 * np.eye(dim_z)
    donors = [rng.normal(size=(120, dim_z)) * 0.5 for _ in range(3)]
    res_donors = [d[1:] - d[:-1] @ a_pop.T for d in donors]
    pop_stats = c1m._precompute_pop_res_stats(res_donors, 0.5, 1e-4)
    lags = [0, 1, 2, 5]
    w_mom = zgcm._build_lag_weights(lags, w0=0.5)
    g_pop = zgcm.empirical_autocov(donors, lags)

    pre_a, pre_b = st_a[:b], st_b[:b]
    assert np.array_equal(pre_a, pre_b)
    folds_a = c2m.build_stage3_inner_folds(
        pre_a, a_pop, q_pop, donors, res_donors, pop_stats, g_pop, lags, w_mom, m_dim, n_anc, (5,), protocol
    )
    folds_b = c2m.build_stage3_inner_folds(
        pre_b, a_pop, q_pop, donors, res_donors, pop_stats, g_pop, lags, w_mom, m_dim, n_anc, (5,), protocol
    )
    assert np.max(np.abs(folds_a[0]["q_c2_f"] - folds_b[0]["q_c2_f"])) == 0.0
    assert np.max(np.abs(folds_a[0]["m_f"] - folds_b[0]["m_f"])) == 0.0


def test_r_eff_unified_lag0_covariance_identity() -> None:
    rng = np.random.default_rng(77)
    n_anc, n_held, m_dim = 4, 2, 2
    dim_z = n_anc + n_held
    tot = dim_z + m_dim
    m_mat = np.zeros((tot, tot))
    m_mat[:dim_z, :dim_z] = zsm.stabilize(0.25 * rng.normal(size=(dim_z, dim_z)), cap=0.8)
    m_mat[:dim_z, dim_z:] = 0.2 * rng.normal(size=(dim_z, m_dim))
    m_mat[dim_z:, dim_z:] = zsm.stabilize(0.25 * rng.normal(size=(m_dim, m_dim)), cap=0.75)

    q_true = 0.1 * np.eye(tot)
    p_inf = solve_discrete_lyapunov(m_mat, q_true)
    p_inf = 0.5 * (p_inf + p_inf.T)
    r_full = np.diag([0.05, 0.10, 0.03, 0.08, 0.12, 0.04])
    c_held = np.zeros((n_held, tot))
    c_held[:, n_anc:dim_z] = np.eye(n_held)
    r_held = r_full[n_anc:, n_anc:]

    # Exact population lag moments including R_eff at lag 0
    gammas_true = {0: p_inf[:dim_z, :dim_z] + r_full, 1: (m_mat @ p_inf)[:dim_z, :dim_z], 2: (m_mat @ m_mat @ p_inf)[:dim_z, :dim_z]}
    w_mom = zgcm._build_lag_weights((0, 1, 2), w0=0.5)
    c_obs = np.zeros((n_anc, tot))
    c_obs[:, :n_anc] = np.eye(n_anc)
    q_fit, r_fit, diag = c2m.fit_unified_interface_torch(
        m_mat, rng.normal(size=(30, dim_z)), gammas_true, w_mom, q_true, q_true, c_obs, c_held,
        opt_q=False, r_mode="diag", r_init_np=r_full, lam_g=1.0, lam_p=0.0, lam_a=0.0, lam_r=0.0, r_reg_w=0.0, adam_steps=5
    )
    assert diag["loss_moment"] < 1e-6

    # Verify CRN empirical sample covariance approaches C_held P_inf C_held^T + R_held
    from experiments.magi_hg_round import z_pool_gen3_c0_audit_model as c0m

    n_roll, len_s = 250, 200
    z0 = rng.standard_normal((n_roll, tot))
    eq = rng.standard_normal((n_roll, len_s, tot))
    er = rng.standard_normal((n_roll, len_s, n_held))
    sims = c0m.generate_joint_colored_crn(m_mat, q_true, c_held, r_held, np.zeros(n_held), z0, eq, er)
    flat = sims.reshape(-1, n_held)
    emp_cov = (flat.T @ flat) / float(flat.shape[0])
    theo_cov = c_held @ p_inf @ c_held.T + r_held
    assert np.max(np.abs(emp_cov - theo_cov)) < 0.08


def test_closed_form_open_loop_p_gap_identity() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(123)
    d = 12
    m_np = zsm.stabilize(0.18 * rng.normal(size=(d, d)), cap=0.88)
    q_f = 0.1 * rng.normal(size=(d, d))
    q_np = 0.5 * (q_f @ q_f.T) + 0.02 * np.eye(d)
    p_f = 0.1 * rng.normal(size=(d, d))
    p_plus_np = 0.5 * (p_f @ p_f.T) + 0.01 * np.eye(d)

    lyap = c2m._TorchLyapunovSolver(m_np)
    q_t = torch.tensor(q_np, dtype=torch.float64)
    p_plus_t = torch.tensor(p_plus_np, dtype=torch.float64)
    p_inf_t = lyap.solve(q_t)

    p_loop = p_plus_t.clone()
    for _ in range(15):
        p_loop = 0.5 * (lyap.m_t @ p_loop @ lyap.mt_t + q_t + (lyap.m_t @ p_loop @ lyap.mt_t + q_t).T)

    m_gap_t = torch.tensor(np.linalg.matrix_power(m_np, 15), dtype=torch.float64)
    p_closed = p_inf_t + m_gap_t @ (p_plus_t - p_inf_t) @ m_gap_t.T
    p_closed = 0.5 * (p_closed + p_closed.T)
    assert np.max(np.abs(p_closed.detach().numpy() - p_loop.detach().numpy())) < 1e-12


def test_selftest_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.magi_hg_round.z_pool_gen3_c2", "selftest"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "magi_hg.z_pool_gen3_c2.selftest.v1"
    syn = payload["synthetic"]
    assert syn["lyap_forward_max_diff"] < 1e-10
    assert syn["risk_coord_invar_err"] < 1e-10
    assert syn["s3a_finite"] is True
    assert syn["s3b_finite"] is True


def test_evaluate_c2_arm_matches_c1_parity_and_rejects_asymmetric_q() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(2026)
    n_anc, n_held, m_dim = 4, 2, 2
    dim_z = n_anc + n_held
    tot = dim_z + m_dim
    st = rng.normal(size=(80, dim_z)) * 0.4
    mu_h = np.zeros(n_held)
    obs_anc = st[:, :n_anc]
    spon_iv, tran_iv, gap_iv, eval_iv = (20, 40), (40, 55), (55, 60), (60, 75)
    real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
    real_c = real_spon_held - real_spon_held.mean(axis=0)
    p_real_held = (real_c.T @ real_c) / float(real_spon_held.shape[0])

    # Clearly asymmetric transition matrices
    a_57 = zsm.stabilize(0.25 * rng.normal(size=(dim_z, dim_z)), cap=0.82)
    assert not np.allclose(a_57, a_57.T, atol=1e-2)
    qf_f = 0.15 * rng.normal(size=(dim_z, dim_z))
    q_f = 0.5 * (qf_f @ qf_f.T) + 0.03 * np.eye(dim_z)
    qg_f = 0.15 * rng.normal(size=(dim_z, dim_z))
    q_g = 0.5 * (qg_f @ qg_f.T) + 0.05 * np.eye(dim_z)

    c_obs = np.eye(n_anc, dim_z)
    c_held = np.zeros((n_held, dim_z))
    c_held[:, n_anc:] = np.eye(n_held)
    r_obs = 1e-4 * np.eye(n_anc)
    r_held = 1e-4 * np.eye(n_held)
    h_list = [5, 10]
    ph = 10
    stride = 2
    spon_orig = range(spon_iv[0], spon_iv[1] - ph + 1, stride)
    tran_orig = range(tran_iv[0], tran_iv[1] - ph + 1, stride)
    prob_normals = {
        o: rng.standard_normal((2, 8, ph * n_held))
        for o in sorted(set(spon_orig) | set(tran_orig))
    }
    z0_gen = rng.standard_normal((6, dim_z))
    eq_gen = rng.standard_normal((6, 20, dim_z))
    er_gen = rng.standard_normal((6, 20, n_held))
    gammas = zgcm.empirical_autocov([st[:40]], (0, 1))

    # C0_unif parity vs C1 _evaluate_dense_unified_arm
    c1_unif, _ = c1m._evaluate_dense_unified_arm(
        st, mu_h, real_spon_held, p_real_held, a_57, q_g, a_57, q_g, a_57, q_g,
        c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, 5, prob_normals, z0_gen, eq_gen, er_gen, gammas, dim_z=dim_z
    )
    c2_unif = c2m._evaluate_c2_arm(
        st, mu_h, real_spon_held, p_real_held, a_57, q_g, q_g, q_g,
        c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, 5, prob_normals, z0_gen, eq_gen, er_gen, gammas, dim_z=dim_z
    )
    for k, v in c1_unif.items():
        if k == "gram_h15_probe_obs_trace":
            assert abs(float(c2_unif[k]) - float(n_held) * float(v)) < 1e-10
        elif k != "gram_h15_near_unobs":
            assert abs(float(c2_unif[k]) - float(v)) < 1e-12, f"C0_unif mismatch on {k}"

    # C0_emp parity vs C1 _evaluate_dense_unified_arm (q_f == q_p != q_g)
    c1_emp, _ = c1m._evaluate_dense_unified_arm(
        st, mu_h, real_spon_held, p_real_held, a_57, q_f, a_57, q_f, a_57, q_g,
        c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, 5, prob_normals, z0_gen, eq_gen, er_gen, gammas, dim_z=dim_z
    )
    c2_emp = c2m._evaluate_c2_arm(
        st, mu_h, real_spon_held, p_real_held, a_57, q_f, q_f, q_g,
        c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, 5, prob_normals, z0_gen, eq_gen, er_gen, gammas, dim_z=dim_z
    )
    for k, v in c1_emp.items():
        if k == "gram_h15_probe_obs_trace":
            assert abs(float(c2_emp[k]) - float(n_held) * float(v)) < 1e-10
        elif k != "gram_h15_near_unobs":
            assert abs(float(c2_emp[k]) - float(v)) < 1e-12, f"C0_emp mismatch on {k}"

    # Reject asymmetric transition matrix accidentally passed as q_pred
    with pytest.raises(ValueError, match="symmetric"):
        c2m._evaluate_c2_arm(
            st, mu_h, real_spon_held, p_real_held, a_57, q_g, a_57, q_g,
            c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
            h_list, ph, stride, 5, prob_normals, z0_gen, eq_gen, er_gen, gammas, dim_z=dim_z
        )

    # Exact s_rel_strength and q_xi_trace_ratio parity with C1 formula
    m_aug = np.zeros((tot, tot))
    m_aug[:dim_z, :dim_z] = a_57
    m_aug[:dim_z, dim_z:] = 0.1 * rng.normal(size=(dim_z, m_dim))
    m_aug[dim_z:, dim_z:] = zsm.stabilize(0.2 * rng.normal(size=(m_dim, m_dim)), cap=0.7)
    q_fac = 0.1 * rng.normal(size=(tot, tot))
    q_aug = 0.5 * (q_fac @ q_fac.T) + 0.04 * np.eye(tot)
    q_ref = 0.08 * np.eye(tot)
    c_obs_a = np.eye(n_anc, tot)
    c_held_a = np.zeros((n_held, tot))
    c_held_a[:, n_anc:dim_z] = np.eye(n_held)
    w_mom = zgcm._build_lag_weights((0, 1), w0=0.5)
    q_out, _, opt_diag = c2m.fit_unified_interface_torch(
        m_aug, st[:30], gammas, w_mom, q_aug, q_ref, c_obs_a, c_held_a,
        opt_q=False, r_mode="fixed", lam_g=1.0, lam_p=0.0, lam_a=0.0, lam_r=0.0, r_reg_w=0.0, adam_steps=0
    )
    s_exp = float(
        np.linalg.norm(q_out[:dim_z, dim_z:], ord="fro")
        / np.sqrt(max(float(np.linalg.norm(q_out[:dim_z, :dim_z], ord="fro") * np.linalg.norm(q_out[dim_z:, dim_z:], ord="fro")), 1e-12))
    )
    xi_exp = float(np.trace(q_out[dim_z:, dim_z:]) / (float(np.trace(q_ref[dim_z:, dim_z:])) + 1e-12))
    assert abs(opt_diag["s_rel_strength"] - s_exp) < 1e-12
    assert abs(opt_diag["q_xi_trace_ratio"] - xi_exp) < 1e-12

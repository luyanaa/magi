"""Unit tests for Z-Pool-Gen3-C1: bidirectional stability gate, strict OOF causality, GLL SPG & kernel."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from experiments.magi_hg_round import z_pool_gen3_c1, z_pool_gen3_c1_model as c1m
from experiments.magi_hg_round import z_pool_gen_closure_model as zgcm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_fast_eig_lyapunov_matches_scipy_forward_and_adjoint() -> None:
    rng = np.random.default_rng(5001)
    d = 12
    a = zsm.stabilize(0.2 * rng.normal(size=(d, d)), cap=0.90)
    qm = rng.normal(size=(d, 20))
    q = (qm @ qm.T) / 20.0 + 0.05 * np.eye(d)
    mm = rng.normal(size=(d, 20))
    m_p = (mm @ mm.T) / 20.0

    solver = c1m._FastLyapunovSolver(a)
    assert solver.use_eig is True
    assert float(np.max(np.abs(solver.solve_forward(q) - solve_discrete_lyapunov(a, q)))) <= 1e-11
    assert float(np.max(np.abs(solver.solve_adjoint(m_p) - solve_discrete_lyapunov(a.T, m_p)))) <= 1e-11


def test_bidirectional_stabilizer_enforces_rho_and_transient_cap() -> None:
    rng = np.random.default_rng(5002)
    dim, m_dim = 6, 3
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.85)
    f = zsm.stabilize(0.25 * rng.normal(size=(m_dim, m_dim)), cap=0.85)
    b = 0.6 * rng.normal(size=(dim, m_dim))
    c_unstable = 3.0 * rng.normal(size=(m_dim, dim))

    m_raw = np.zeros((dim + m_dim, dim + m_dim))
    m_raw[:dim, :dim] = a
    m_raw[:dim, dim:] = b
    m_raw[dim:, :dim] = c_unstable
    m_raw[dim:, dim:] = f
    assert zsm.spectral_radius(m_raw) > 1.0

    m_stab, diag = c1m.stabilize_bidirectional_fixed_a(a, b, c_unstable, f, cap=0.95, transient_sv_cap=10.0)
    assert diag["triggered"] is True
    assert 0.0 < diag["gamma"] < 1.0
    assert diag["rho_stab"] <= 0.95 + 1e-12
    assert diag["max_sv_h30"] <= 10.0 + 1e-9
    # Frozen top-left A_s1 and B must remain untouched
    assert float(np.max(np.abs(m_stab[:dim, :dim] - a))) == 0.0
    assert float(np.max(np.abs(m_stab[:dim, dim:] - b))) == 0.0


def test_strict_oof_fold_causality_invariance() -> None:
    rng = np.random.default_rng(5003)
    dim, n_anc, m_dim = 8, 5, 3
    st_pre = rng.normal(size=(100, dim))
    donor_blks = [rng.normal(size=(120, dim)) for _ in range(3)]
    a_pop = zsm.stabilize(0.18 * rng.normal(size=(dim, dim)), cap=0.85)
    q_pop = 0.2 * np.eye(dim)
    res_donors = [d[1:] - d[:-1] @ a_pop.T for d in donor_blks]
    pop_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink=0.5, q_ridge=1e-4)

    _, _, _, folds_orig = c1m.build_strict_oof_s1_folds(
        st_pre, a_pop, q_pop, n_anc, s1_horizons=[1, 2, 5], eval_horizons=[2, 5],
        s1_cands=["inf", 10.0], cap=0.95, n_folds=3, maxiter_adapt=30, q_shrink=0.5, q_ridge=1e-4, obs_noise=1e-3,
        oof_inner_folds=2, oof_s1_cands=["inf", 10.0]
    )

    # Perturb validation rows of fold 0 massively: fold 0 S1, U_m, B, C, F must change by ZERO!
    st_pert = st_pre.copy()
    st_pert[folds_orig[0]["va_idx"]] += 1e5
    _, _, _, folds_pert = c1m.build_strict_oof_s1_folds(
        st_pert, a_pop, q_pop, n_anc, s1_horizons=[1, 2, 5], eval_horizons=[2, 5],
        s1_cands=["inf", 10.0], cap=0.95, n_folds=3, maxiter_adapt=30, q_shrink=0.5, q_ridge=1e-4, obs_noise=1e-3,
        oof_inner_folds=2, oof_s1_cands=["inf", 10.0]
    )

    assert float(np.max(np.abs(folds_orig[0]["a_s1_fold"] - folds_pert[0]["a_s1_fold"]))) == 0.0
    assert float(np.max(np.abs(folds_orig[0]["res_tr_fold"] - folds_pert[0]["res_tr_fold"]))) == 0.0

    for arm_t in ("unidir", "bidir", "free"):
        u0, b0, m0, q0, _ = c1m._fit_arm_transition_and_q(
            arm_t, donor_blks, res_donors, folds_orig[0]["zc_tr"], folds_orig[0]["res_tr_fold"], folds_orig[0]["a_s1_fold"],
            m_dim, cand=10.0, mem_pop_ridge=5.0, q_shrink=0.5, q_ridge=1e-4, cap=0.95, f_cap=0.92,
            transient_sv_cap=20.0, pop_stats=pop_stats
        )
        u1, b1, m1, q1, _ = c1m._fit_arm_transition_and_q(
            arm_t, donor_blks, res_donors, folds_pert[0]["zc_tr"], folds_pert[0]["res_tr_fold"], folds_pert[0]["a_s1_fold"],
            m_dim, cand=10.0, mem_pop_ridge=5.0, q_shrink=0.5, q_ridge=1e-4, cap=0.95, f_cap=0.92,
            transient_sv_cap=20.0, pop_stats=pop_stats
        )
        assert float(np.max(np.abs(u0 - u1))) == 0.0
        assert float(np.max(np.abs(b0 - b1))) == 0.0
        assert float(np.max(np.abs(m0 - m1))) == 0.0
        assert float(np.max(np.abs(q0 - q1))) == 0.0


def test_warm_started_gll_spg_guarantees_c2_le_c1_and_c4_le_c3_and_kernels() -> None:
    rng = np.random.default_rng(5004)
    dim, m_dim = 6, 2
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.30 * rng.normal(size=(dim, m_dim))
    c_mat = 0.25 * rng.normal(size=(m_dim, dim))
    f = zsm.stabilize(0.32 * rng.normal(size=(m_dim, m_dim)), cap=0.82)

    m_uni, _ = c1m.stabilize_bidirectional_fixed_a(a, b, np.zeros((m_dim, dim)), f, cap=0.95, transient_sv_cap=20.0)
    m_bid, _ = c1m.stabilize_bidirectional_fixed_a(a, b, c_mat, f, cap=0.95, transient_sv_cap=20.0)

    k_uni = c1m.memory_kernel_norms(m_uni, dim_z=dim, horizons=(0, 1, 2))
    k_bid = c1m.memory_kernel_norms(m_bid, dim_z=dim, horizons=(0, 1, 2))
    assert k_uni["kernel_rel_norm_j0"] == 0.0 and k_uni["kernel_rel_norm_j1"] == 0.0
    assert k_bid["kernel_rel_norm_j0"] > 0.01 and k_bid["kernel_rel_norm_j1"] > 0.001

    qm = rng.normal(size=(dim + m_dim, 18))
    q_true = zgcm.project_psd((qm @ qm.T) / 18.0 + 0.05 * np.eye(dim + m_dim), min_eig=0.02)
    p_true = solve_discrete_lyapunov(m_bid, q_true)
    lags = (0, 1, 2, 5)
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = {}
    ak = np.eye(dim + m_dim)
    for k in range(6):
        if k in lags:
            gammas[k] = (ak @ p_true)[:dim, :dim]
        ak = ak @ m_bid

    q_ref = np.eye(dim + m_dim)
    q_c1, d_c1 = c1m.solve_aug_lyapunov_q_gll(m_uni, gammas, weights, q_ref, dim_z=dim, mode="free_block", lam=1e-4, maxiter=350, tol=1e-6)
    q_c2, d_c2 = c1m.solve_aug_lyapunov_q_gll(m_uni, gammas, weights, q_ref, dim_z=dim, mode="full_joint", lam=1e-4, maxiter=350, tol=1e-6, q_warm_start=q_c1)
    q_c3, d_c3 = c1m.solve_aug_lyapunov_q_gll(m_bid, gammas, weights, q_ref, dim_z=dim, mode="free_block", lam=1e-4, maxiter=350, tol=1e-6)
    q_c4, d_c4 = c1m.solve_aug_lyapunov_q_gll(m_bid, gammas, weights, q_ref, dim_z=dim, mode="full_joint", lam=1e-4, maxiter=350, tol=1e-6, q_warm_start=q_c3)

    assert d_c2["obj_opt"] <= d_c1["obj_opt"] + 1e-10
    assert d_c4["obj_opt"] <= d_c3["obj_opt"] + 1e-10
    assert float(np.min(np.linalg.eigvalsh(q_c2))) >= 1e-4 - 1e-12
    assert float(np.min(np.linalg.eigvalsh(q_c4))) >= 1e-4 - 1e-12
    assert d_c4["data_loss_opt"] < 1e-3

    # End-to-end smoke check of _evaluate_dense_unified_arm on augmented (6+2)-D bidirectional twin
    n_anc, n_held = 4, 2
    st = rng.normal(size=(780, dim))
    c_obs_aug = np.zeros((n_anc, dim + m_dim))
    c_obs_aug[:, :n_anc] = np.eye(n_anc)
    c_held_aug = np.zeros((n_held, dim + m_dim))
    c_held_aug[:, n_anc:dim] = np.eye(n_held)
    prob_normals = {o: rng.standard_normal((2, 8, 5 * n_held)) for o in range(420, 780, 5)}
    res_eval, _ = c1m._evaluate_dense_unified_arm(
        st, np.zeros(n_held), st[420:600, n_anc:], np.eye(n_held),
        m_bid, q_c4, m_bid, q_c4, m_bid, q_c4,
        c_obs_aug, c_held_aug, 1e-3 * np.eye(n_anc), 1e-3 * np.eye(n_held), st[:, :n_anc],
        (420, 600), (600, 780), (450, 480), (480, 510), [2, 5], 5, 5, 10,
        prob_normals, rng.standard_normal((4, dim + m_dim)), rng.standard_normal((4, 180, dim + m_dim)),
        rng.standard_normal((4, 180, n_held)), gammas, dim_z=dim
    )
    assert np.isfinite(res_eval["spon_joint_nll"])
    assert np.isfinite(res_eval["mean_nis"]) and res_eval["mean_nis"] > 0.0
    assert res_eval["rho_m"] <= 0.95 + 1e-9


def test_selftest_cli() -> None:
    res = z_pool_gen3_c1.selftest()
    assert res["schema"] == "magi_hg.z_pool_gen3_c1.selftest.v1"
    assert res["synthetic"]["c4_le_c3"] is True
    assert res["synthetic"]["kernel_rel_norm_j0"] > 0.0

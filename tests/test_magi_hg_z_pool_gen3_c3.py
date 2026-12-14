"""Unit tests for Stage-3 Z-Pool-Gen3-C3 progressive dynamics, low-param Q/R, Gramian & no-update gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
import torch

from experiments.magi_hg_round import z_pool_gen3_c2_model as c2m
from experiments.magi_hg_round import z_pool_gen3_c3_model as c3m
from experiments.magi_hg_round import z_pool_gen_closure_model as zgcm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


ROOT = Path(__file__).resolve().parents[1]


def test_smith_lyapunov_matches_scipy_and_grad_m_and_q() -> None:
    torch.set_num_threads(1)
    rng = np.random.default_rng(31)
    d_z, m_d = 5, 3
    tot = d_z + m_d
    a_np = zsm.stabilize(0.22 * rng.normal(size=(d_z, d_z)), cap=0.82)
    b0_np = 0.25 * rng.normal(size=(d_z, m_d))
    f0_np = zsm.stabilize(0.25 * rng.normal(size=(m_d, m_d)), cap=0.75)

    m_np = np.zeros((tot, tot))
    m_np[:d_z, :d_z], m_np[:d_z, d_z:], m_np[d_z:, d_z:] = a_np, b0_np, f0_np

    qf = 0.2 * rng.normal(size=(tot, tot))
    q_joint_np = 0.5 * (qf @ qf.T) + 0.03 * np.eye(tot)
    q_block_np = np.zeros_like(q_joint_np)
    q_block_np[:d_z, :d_z] = q_joint_np[:d_z, :d_z]
    q_block_np[d_z:, d_z:] = q_joint_np[d_z:, d_z:]

    p_t = c3m.solve_discrete_lyapunov_torch(
        torch.tensor(m_np, dtype=torch.float64),
        torch.tensor(q_joint_np, dtype=torch.float64),
        n_doubling=14,
    )
    p_sp = solve_discrete_lyapunov(m_np, q_joint_np)
    assert np.max(np.abs(p_t.numpy() - 0.5 * (p_sp + p_sp.T))) < 1e-11

    a_t = torch.tensor(a_np, dtype=torch.float64)
    b0_t = torch.tensor(b0_np, dtype=torch.float64)
    f0_t = torch.tensor(f0_np, dtype=torch.float64)
    qj_t = torch.tensor(q_joint_np, dtype=torch.float64)
    qb_t = torch.tensor(q_block_np, dtype=torch.float64)
    w = torch.tensor(rng.normal(size=(tot, tot)), dtype=torch.float64)
    w_sym = w @ w.T
    s_f_max = min(1.25, 0.98 / max(zsm.spectral_radius(f0_np), 1e-6))

    raw_q = {
        "raw_az": torch.tensor(0.2, dtype=torch.float64, requires_grad=True),
        "raw_au": torch.tensor(-0.3, dtype=torch.float64, requires_grad=True),
        "raw_gamma": torch.tensor(0.8, dtype=torch.float64, requires_grad=True),
        "raw_delta": torch.tensor(-1.5, dtype=torch.float64, requires_grad=True),
    }
    raw_dyn = {
        "raw_beta": torch.tensor(0.1, dtype=torch.float64, requires_grad=True),
        "raw_sf": torch.tensor(0.4, dtype=torch.float64, requires_grad=True),
    }

    def _eval_obj() -> torch.Tensor:
        mc, _ = c3m.parameterize_unidir_m_torch(raw_dyn, a_t, b0_t, f0_t, "scalar_bf", s_f_max=s_f_max)
        qc, _ = c3m.parameterize_lowparam_q_torch(raw_q, qj_t, qb_t, "lowparam", dim_z=d_z)
        pc = c3m.solve_discrete_lyapunov_torch(mc, qc, n_doubling=14)
        return torch.sum(pc * w_sym)

    loss = _eval_obj()
    loss.backward()

    eps_fd = 1e-6
    for name, ten in list(raw_q.items()) + list(raw_dyn.items()):
        grad_ad = float(ten.grad.item())
        orig = float(ten.detach().item())
        with torch.no_grad():
            ten.fill_(orig + eps_fd)
            fp = float(_eval_obj().item())
            ten.fill_(orig - eps_fd)
            fm = float(_eval_obj().item())
            ten.fill_(orig)
        fd = (fp - fm) / (2.0 * eps_fd)
        assert abs(grad_ad - fd) < 1e-5 * (1.0 + abs(fd)), f"Grad mismatch on {name}: ad={grad_ad}, fd={fd}"


def test_lowparam_q_strict_spd_and_exact_identity() -> None:
    rng = np.random.default_rng(7)
    d_z, m_d = 6, 3
    tot = d_z + m_d
    qf = 0.25 * rng.normal(size=(tot, tot))
    q_joint = 0.5 * (qf @ qf.T) + 0.02 * np.eye(tot)
    q_block = np.zeros_like(q_joint)
    q_block[:d_z, :d_z] = q_joint[:d_z, :d_z]
    q_block[d_z:, d_z:] = q_joint[d_z:, d_z:]
    qj_t = torch.tensor(q_joint, dtype=torch.float64)
    qb_t = torch.tensor(q_block, dtype=torch.float64)

    q_id = c3m.lowparam_q_from_scalars_torch(
        qj_t, qb_t,
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
        dim_z=d_z,
    ).numpy()
    assert np.max(np.abs(q_id - q_joint)) < 1e-13

    for az in (0.2, 5.0):
        for au in (0.2, 5.0):
            for gam in (0.0, 0.5, 1.0):
                for delt in (1e-6, 0.2):
                    qc = c3m.lowparam_q_from_scalars_torch(
                        qj_t, qb_t,
                        torch.tensor(az, dtype=torch.float64),
                        torch.tensor(au, dtype=torch.float64),
                        torch.tensor(gam, dtype=torch.float64),
                        torch.tensor(delt, dtype=torch.float64),
                        dim_z=d_z,
                    ).numpy()
                    assert np.allclose(qc, qc.T, atol=1e-12)
                    assert float(np.min(np.linalg.eigvalsh(qc))) > 0.0


def test_unidir_m_stability_bounds() -> None:
    rng = np.random.default_rng(19)
    d_z, m_d = 8, 4
    a_np = zsm.stabilize(0.25 * rng.normal(size=(d_z, d_z)), cap=0.99)
    b0_np = 0.25 * rng.normal(size=(d_z, m_d))
    f0_np = zsm.stabilize(0.30 * rng.normal(size=(m_d, m_d)), cap=0.97)
    s_f_max = max(0.26, min(1.25, 0.98 / max(zsm.spectral_radius(f0_np), 1e-6)))

    a_t = torch.tensor(a_np, dtype=torch.float64)
    b0_t = torch.tensor(b0_np, dtype=torch.float64)
    f0_t = torch.tensor(f0_np, dtype=torch.float64)

    for mode in ("scalar_b", "scalar_f", "scalar_bf", "diag_b_scalar_f"):
        for ext in (-25.0, 25.0):
            raw = {}
            if mode in ("scalar_b", "scalar_bf"):
                raw["raw_beta"] = torch.tensor(ext, dtype=torch.float64)
            if mode == "diag_b_scalar_f":
                raw["raw_b_vec"] = torch.full((m_d,), ext, dtype=torch.float64)
            if mode in ("scalar_f", "scalar_bf", "diag_b_scalar_f"):
                raw["raw_sf"] = torch.tensor(ext, dtype=torch.float64)
            mc, _ = c3m.parameterize_unidir_m_torch(raw, a_t, b0_t, f0_t, mode, s_f_max=s_f_max)
            m_np = mc.numpy()
            assert np.max(np.abs(m_np[:d_z, :d_z] - a_np)) == 0.0
            assert np.max(np.abs(m_np[d_z:, :d_z])) == 0.0
            assert zsm.spectral_radius(m_np[d_z:, d_z:]) <= 0.98 + 1e-10
            assert zsm.spectral_radius(m_np) <= 0.995 + 1e-10


def test_post_gap_error_decomposition_and_dual_probe_calibration() -> None:
    rng = np.random.default_rng(101)
    n_anc, n_held, m_d = 4, 2, 2
    dim_z = n_anc + n_held
    tot = dim_z + m_d
    a_m = np.zeros((tot, tot))
    a_m[:dim_z, :dim_z] = zsm.stabilize(0.22 * rng.normal(size=(dim_z, dim_z)), cap=0.85)
    a_m[:dim_z, dim_z:] = 0.15 * rng.normal(size=(dim_z, m_d))
    a_m[dim_z:, dim_z:] = zsm.stabilize(0.25 * rng.normal(size=(m_d, m_d)), cap=0.80)
    qf = 0.2 * rng.normal(size=(tot, tot))
    q_f = 0.5 * (qf @ qf.T) + 0.04 * np.eye(tot)

    obs_anc = rng.normal(size=(100, n_anc))
    st_held = rng.normal(size=(100, n_held))
    mu_h = np.zeros(n_held)
    c_obs = np.eye(n_anc, tot)
    c_held = np.zeros((n_held, tot))
    c_held[:, n_anc:dim_z] = np.eye(n_held)

    out_nonzero = c3m._kf_post_gap_and_tv_split(
        obs_anc, st_held, mu_h, a_m, q_f, c_obs, c_held,
        0.05 * np.eye(n_anc), 0.12 * np.eye(n_held),
        spon_iv=(20, 60), gap_iv=(60, 75), eval_iv=(75, 95)
    )
    assert out_nonzero["gap30_decomp_err"] < 1e-12
    assert out_nonzero["gap30_tv_split_max_err"] < 1e-11
    assert out_nonzero["probe_mse_over_post_var_obs"] < out_nonzero["probe_mse_over_post_var_latent"]

    out_zero_r = c3m._kf_post_gap_and_tv_split(
        obs_anc, st_held, mu_h, a_m, q_f, c_obs, c_held,
        0.05 * np.eye(n_anc), np.zeros((n_held, n_held)),
        spon_iv=(20, 60), gap_iv=(60, 75), eval_iv=(75, 95)
    )
    assert abs(out_zero_r["probe_mse_over_post_var_obs"] - out_zero_r["probe_mse_over_post_var_latent"]) < 1e-12


def test_closed_loop_recovery_gramian_identity_and_pd() -> None:
    rng = np.random.default_rng(55)
    tot, n_anc, n_held = 9, 4, 2
    m_np = zsm.stabilize(0.2 * rng.normal(size=(tot, tot)), cap=0.88)
    qf = 0.2 * rng.normal(size=(tot, tot))
    q_np = 0.5 * (qf @ qf.T) + 0.03 * np.eye(tot)
    p_inf = solve_discrete_lyapunov(m_np, q_np)
    p_inf = 0.5 * (p_inf + p_inf.T)
    c_obs = np.eye(n_anc, tot)
    c_held = np.zeros((n_held, tot))
    c_held[:, 4:6] = np.eye(n_held)
    r_obs = 0.04 * np.eye(n_anc)

    _, _, k_g, p_plus = c2m._steady_state_kf_torch(
        torch.tensor(m_np, dtype=torch.float64), torch.tensor(q_np, dtype=torch.float64),
        torch.tensor(c_obs, dtype=torch.float64), torch.tensor(r_obs, dtype=torch.float64),
        torch.tensor(p_inf, dtype=torch.float64), n_riccati=30
    )
    gram = c3m.closed_loop_recovery_gramian_np(
        m_np, k_g.numpy(), c_obs, c_held, p_inf, p_plus.numpy(), gap_len=15, rec_horizon=15
    )
    d0 = rng.normal(size=(tot,))
    rhs = sum(float(np.sum(np.square(c_held @ (np.linalg.matrix_power(gram["phi"], h) @ d0)))) for h in range(15))
    lhs = float(d0 @ gram["g_rec"] @ d0)
    assert abs(lhs - rhs) < 1e-12
    assert float(np.min(np.linalg.eigvalsh(gram["p_d"]))) >= -1e-12


def test_strict_no_update_rejection_gate() -> None:
    rng = np.random.default_rng(88)
    n_anc, n_held, m_d = 4, 2, 2
    dim_z = n_anc + n_held
    tot = dim_z + m_d
    st_pre = rng.normal(size=(90, dim_z)) * 0.4
    mu_tr = st_pre[:60].mean(axis=0)
    zc_pre = st_pre - st_pre.mean(axis=0)
    m_base = np.zeros((tot, tot))
    m_base[:dim_z, :dim_z] = zsm.stabilize(0.2 * rng.normal(size=(dim_z, dim_z)), cap=0.80)
    m_base[:dim_z, dim_z:] = 0.1 * rng.normal(size=(dim_z, m_d))
    m_base[dim_z:, dim_z:] = zsm.stabilize(0.25 * rng.normal(size=(m_d, m_d)), cap=0.75)
    q_c2 = 0.08 * np.eye(tot)
    gammas = zgcm.empirical_autocov([zc_pre], (0, 1))
    w_mom = zgcm._build_lag_weights((0, 1), w0=0.5)
    c_obs = np.eye(n_anc, tot)
    c_held = np.zeros((n_held, tot))
    c_held[:, n_anc:dim_z] = np.eye(n_held)

    inner_folds = [
        {
            "tr_end": 60,
            "va_end": 90,
            "mu_tr": mu_tr,
            "zc_tr": st_pre[:60] - mu_tr,
            "m_f": m_base,
            "q_c2_f": q_c2,
            "gammas_tr_mix": gammas,
        }
    ]
    # Impossible net gain forces hard no-update rejection
    protocol = {
        "model": {
            "spectral_radius_cap": 0.995,
            "transient_sv_cap_h30": 20.0,
            "obs_noise_d57": 1e-4,
            "stage3c_opt": {
                "filter_engine": "approx_riccati_15",
                "r_bounds": [1e-5, 2.0],
                "d1_r_reg_grid": [0.0, 0.1],
                "pareto_weight_grid": [{"lam_p": 1.0, "lam_a_est": 0.5, "lam_a_sync": 0.25}],
                "default_r_reg": 0.0,
                "lam_q_reg": 1e-3,
                "lam_dyn": 1e-2,
                "lam_dyn_dir": 5e-2,
                "adam_steps_cv": 5,
                "adam_steps_final": 5,
                "lr_q": 0.06,
                "lr_r": 0.15,
                "lr_dyn": 0.04,
                "burnin_steps": 5,
                "rejection_gate": {
                    "pred_rmse_ratio_cap": 1.005,
                    "prob_nll_tol": 0.005,
                    "est_gap_ratio_cap": 1.01,
                    "gen_mom_tr_ratio_cap": 1.25,
                    "gen_mom_tr_abs_tol": 0.015,
                    "val_cov01_ratio_cap": 1.05,
                    "min_nll_gain": 100.0,
                    "min_sync_rel_gain": 100.0,
                },
            },
        }
    }
    m_fin, q_fin, r_fin, _, cv_d = c3m.select_c3_arm_gated_cv(
        "D5", st_pre, zc_pre, m_base, q_c2, gammas, w_mom, inner_folds, c_obs, c_held, (5, 10), protocol
    )
    assert cv_d["accepted"] is False
    assert cv_d["fallback_to_base"] is True
    assert cv_d["selected_cfg"] == {"action": "no_update"}
    assert np.max(np.abs(m_fin - m_base)) == 0.0
    assert np.max(np.abs(q_fin - q_c2)) < 1e-14
    assert np.max(np.abs(r_fin - 1e-4 * np.eye(dim_z))) < 1e-14


def test_evaluate_c3_arm_matches_c2_parity_on_ref_and_d0() -> None:
    rng = np.random.default_rng(303)
    n_anc, n_held = 4, 2
    dim_z = n_anc + n_held
    st = rng.normal(size=(80, dim_z)) * 0.4
    mu_h = np.zeros(n_held)
    obs_anc = st[:, :n_anc]
    spon_iv, tran_iv, gap_iv, eval_iv = (20, 40), (40, 55), (55, 60), (60, 75)
    real_spon = st[spon_iv[0] : spon_iv[1], n_anc:]
    real_c = real_spon - real_spon.mean(axis=0)
    p_real = (real_c.T @ real_c) / float(real_spon.shape[0])

    a_m = zsm.stabilize(0.22 * rng.normal(size=(dim_z, dim_z)), cap=0.82)
    qf = 0.15 * rng.normal(size=(dim_z, dim_z))
    q_f = 0.5 * (qf @ qf.T) + 0.03 * np.eye(dim_z)
    qg = 0.15 * rng.normal(size=(dim_z, dim_z))
    q_g = 0.5 * (qg @ qg.T) + 0.05 * np.eye(dim_z)
    c_obs = np.eye(n_anc, dim_z)
    c_held = np.zeros((n_held, dim_z))
    c_held[:, n_anc:] = np.eye(n_held)
    r_obs = 1e-4 * np.eye(n_anc)
    r_held = 1e-4 * np.eye(n_held)
    h_list, ph, stride = [5, 10], 10, 2
    spon_o = range(spon_iv[0], spon_iv[1] - ph + 1, stride)
    tran_o = range(tran_iv[0], tran_iv[1] - ph + 1, stride)
    prob_n = {o: rng.standard_normal((2, 8, ph * n_held)) for o in sorted(set(spon_o) | set(tran_o))}
    z0_g = rng.standard_normal((6, dim_z))
    eq_g = rng.standard_normal((6, 20, dim_z))
    er_g = rng.standard_normal((6, 20, n_held))
    gammas = zgcm.empirical_autocov([st[:40]], (0, 1))

    c2_ref = c2m._evaluate_c2_arm(
        st, mu_h, real_spon, p_real, a_m, q_f, q_f, q_g,
        c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, 5, prob_n, z0_g, eq_g, er_g, gammas, dim_z=dim_z
    )
    c3_ref = c3m._evaluate_c3_arm(
        st, mu_h, real_spon, p_real, a_m, q_f, q_f, q_g,
        c_obs, c_held, r_obs, r_held, obs_anc, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, 5, prob_n, z0_g, eq_g, er_g, gammas, dim_z=dim_z
    )
    for k, v in c2_ref.items():
        assert abs(float(c3_ref[k]) - float(v)) < 1e-12
    assert abs(float(c3_ref["gap30_j_sync_check"]) - float(c3_ref["gap30_j_sync"])) < 1e-12
    assert abs(float(c3_ref["probe_mse_over_post_var_latent"]) - float(c3_ref["probe_mse_over_post_var"])) < 1e-12


def test_selftest_cli() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.magi_hg_round.z_pool_gen3_c3", "selftest"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "magi_hg.z_pool_gen3_c3.selftest.v1"
    syn = payload["synthetic"]
    assert syn["lyap_diff"] < 1e-11
    assert syn["gram_identity_diff"] < 1e-12

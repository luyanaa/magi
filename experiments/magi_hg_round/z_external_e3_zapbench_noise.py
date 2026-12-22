"""Z-External-E3 noise module: M1 (A3-Grid), M2 (A3-Factorial), M3 (R0..R6 incl. AR1 colored noise) & oracles."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov

from . import z_external_e3_zapbench_common as e3c
from . import z_p0_c1_mismatch_attr_model as c1attr
from . import z_p0_c2_mismatch_selection_model as c2m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm


def _sym(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.T)


def _min_eig(m: np.ndarray) -> float:
    return float(np.linalg.eigvalsh(_sym(m))[0])


def _safe_corr_from_cov(cov: np.ndarray) -> np.ndarray:
    """Symmetrized unit-diagonal PSD correlation matrix extracted from empirical covariance."""
    cs = _sym(cov)
    sd = np.sqrt(np.maximum(np.diag(cs), 1.0e-12))
    corr = cs / np.outer(sd, sd)
    corr = _sym(corr)
    ev, ec = np.linalg.eigh(corr)
    if float(ev[0]) < 0.0:
        ev = np.maximum(ev, 0.0)
        corr = _sym((ec * ev[None, :]) @ ec.T)
        d2 = np.sqrt(np.maximum(np.diag(corr), 1.0e-12))
        corr = _sym(corr / np.outer(d2, d2))
    np.fill_diagonal(corr, 1.0)
    return corr


def run_kalman_general_e3(
    obs: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_mat: np.ndarray,
    c_held: np.ndarray | None = None,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    diag_slice: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Exact Joseph Kalman filter matching c1attr.run_kalman_general plus effective_gain_fro."""
    t_len, n_obs = obs.shape
    d = a_m.shape[0]
    q_sym = _sym(q_m)
    r_sym = _sym(r_mat)
    eye_d = np.eye(d, dtype=np.float64)
    at = a_m.T
    ct = c_obs.T

    if p_init is None:
        p = _sym(solve_discrete_lyapunov(a_m, q_sym))
    else:
        p = _sym(p_init)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)

    rec_diag = diag_slice is not None
    d0, d1 = (int(diag_slice[0]), int(diag_slice[1])) if rec_diag else (0, 0)
    n_d = max(d1 - d0, 0)
    e_buf = np.empty((n_d, n_obs), dtype=np.float64)
    s_model_sum = np.zeros((n_obs, n_obs), dtype=np.float64)
    proj_energy_list: list[float] = []
    gain_fro_list: list[float] = []
    n_held = float(c_held.shape[0]) if c_held is not None else 1.0

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_m @ m
            p_minus = _sym(a_m @ p @ at + q_sym)

        if is_black:
            m = m_minus
            p = p_minus
        else:
            cp = c_obs @ p_minus
            s_mat = _sym(cp @ ct + r_sym)
            k_gain = np.linalg.solve(s_mat, cp).T
            innov = obs[t] - c_obs @ m_minus
            m = m_minus + k_gain @ innov
            ikc = eye_d - k_gain @ c_obs
            p = _sym(ikc @ p_minus @ ikc.T + k_gain @ r_sym @ k_gain.T)

            if rec_diag and d0 <= t < d1:
                e_buf[t - d0] = innov
                s_model_sum += s_mat
                if c_held is not None:
                    ck = c_held @ k_gain
                    ke_held = ck @ innov
                    proj_energy_list.append(float(np.dot(ke_held, ke_held) / n_held))
                    gain_fro_list.append(float(np.linalg.norm(ck)))

        m_hist[t] = m
        p_hist[t] = p

    diag_out: dict[str, Any] = {}
    if rec_diag and d1 > d0:
        t_d = float(d1 - d0)
        s_model_mean = s_model_sum / t_d
        cov_emp = (e_buf.T @ e_buf) / t_d
        omega = cov_emp - s_model_mean
        om_diag = np.diag(omega)
        off_om = omega.copy()
        np.fill_diagonal(off_om, 0.0)
        off_denom = math.sqrt(float(max(1, n_obs * (n_obs - 1))))
        if d1 - d0 >= 2:
            sd_e = np.sqrt(np.maximum(np.diag(cov_emp), 1.0e-12))
            lag1_cov = (e_buf[1:].T @ e_buf[:-1]) / float(d1 - d0 - 1)
            lag1_corr = lag1_cov / np.outer(sd_e, sd_e)
            lag1_diag_abs = float(np.mean(np.abs(np.diag(lag1_corr))))
        else:
            lag1_diag_abs = 0.0
        diag_out = {
            "omega": omega,
            "cov_emp": cov_emp,
            "s_model_mean": s_model_mean,
            "omega_diag_excess_mean": float(np.mean(om_diag)),
            "omega_diag_excess_frac_gt0": float(np.mean(om_diag > 0.0)),
            "omega_offdiag_rms": float(np.linalg.norm(off_om) / off_denom),
            "innov_lag1_diag_abs_mean": lag1_diag_abs,
            "probe_proj_innov_energy": float(np.mean(proj_energy_list)) if proj_energy_list else 0.0,
            "effective_gain_fro": float(np.mean(gain_fro_list)) if gain_fro_list else 0.0,
        }
    return {"m": m_hist, "p": p_hist, "diag": diag_out}


def build_ar1_augmented_model(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_sub: np.ndarray,
    c_held: np.ndarray,
    phi_sub: np.ndarray,
    sig_eta_sub: np.ndarray,
    r_jitter: float = e3c.AR1_R_TILDE_JITTER,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact (d+k)-dim augmented SSM for AR(1) colored observation noise."""
    k = int(c_obs_sub.shape[0])
    n_held = int(c_held.shape[0])
    a_tilde = block_diag(a_m, np.diag(phi_sub))
    q_tilde = _sym(block_diag(q_m, _sym(sig_eta_sub)))
    c_obs_tilde = np.hstack([c_obs_sub, np.eye(k, dtype=np.float64)])
    c_held_tilde = np.hstack([c_held, np.zeros((n_held, k), dtype=np.float64)])
    r_tilde = float(r_jitter) * np.eye(k, dtype=np.float64)
    return a_tilde, q_tilde, c_obs_tilde, c_held_tilde, r_tilde


def build_ar1_sig_eta(
    d_v_sub: np.ndarray,
    phi_sub: np.ndarray,
    corr_sub: np.ndarray | None = None,
    gamma: float = 0.0,
) -> np.ndarray:
    """Guaranteed-SPD AR(1) innovation covariance preserving exact marginal stationary variance d_v_sub."""
    d_eta = (1.0 - phi_sub * phi_sub) * np.maximum(d_v_sub, 1.0e-12)
    if corr_sub is None or float(gamma) <= 0.0:
        return np.diag(d_eta)
    g = float(gamma)
    k = int(d_eta.shape[0])
    c_sh = (1.0 - g) * np.eye(k, dtype=np.float64) + g * corr_sub
    sd = np.sqrt(d_eta)
    return _sym(sd[:, None] * c_sh * sd[None, :])


def _eval_prefix_val_mse_general(
    obs_anc_pre: np.ndarray,
    st_held_pre: np.ndarray,
    mu_h_tr: np.ndarray,
    val_start: int,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_mat: np.ndarray,
    c_held: np.ndarray,
) -> float:
    f_out = run_kalman_general_e3(obs_anc_pre, a_m, q_m, c_obs, r_mat)
    pred = mu_h_tr[None, :] + f_out["m"][val_start:] @ c_held.T
    return float(np.mean(np.square(st_held_pre[val_start:] - pred)))


def fit_prefix_noise_models(
    st_pre: np.ndarray,
    a_c2: np.ndarray,
    q_c2: np.ndarray,
    c_all_anc: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    r_a3_cap10: np.ndarray,
    fit_r4: bool = True,
    fit_r6: bool = True,
) -> dict[str, Any]:
    """Strictly causal prefix [0, b) calibration for R0..R6 sharing A3_EXT_SCALE_GRID."""
    b_len = int(st_pre.shape[0])
    n_anc = int(c_all_anc.shape[0])
    tr_end = max(20, b_len // 2)
    mu_tr = st_pre[:tr_end].mean(axis=0)
    mu_h_tr = mu_tr[n_anc:]
    obs_pre = st_pre[:, :n_anc] - mu_tr[:n_anc]
    st_held_pre = st_pre[:, n_anc:]

    r_eye = float(r_d1) * np.eye(n_anc, dtype=np.float64)
    f_base = run_kalman_general_e3(obs_pre, a_c2, q_c2, c_all_anc, r_eye, c_held=c_held, diag_slice=(10, tr_end))
    omega_tr = f_base["diag"]["omega"]
    s_model_tr = f_base["diag"]["s_model_mean"]
    cov_emp_tr = f_base["diag"]["cov_emp"]

    # Exact lag-1 autocorrelation on A0 prefix residuals [10, tr_end)
    m_tr = f_base["m"]
    e_tr = np.empty((tr_end - 10, n_anc), dtype=np.float64)
    for t in range(10, tr_end):
        m_min = a_c2 @ m_tr[t - 1]
        e_tr[t - 10] = obs_pre[t] - c_all_anc @ m_min
    num_l1 = np.sum(e_tr[1:] * e_tr[:-1], axis=0)
    den_l1 = np.sqrt(np.maximum(np.sum(e_tr[1:] ** 2, axis=0) * np.sum(e_tr[:-1] ** 2, axis=0), 1.0e-12))
    phi_hat = np.clip(num_l1 / den_l1, 0.0, e3c.PHI_CLIP_MAX)

    d_raw = np.maximum(float(r_d1), np.diag(omega_tr) + float(r_d1))
    corr_emp = _safe_corr_from_cov(cov_emp_tr)
    min_eig_all = float("inf")

    def _d_alpha(alpha: float) -> np.ndarray:
        return np.maximum((1.0 - float(alpha)) * float(r_d1) + float(alpha) * d_raw, 1.0e-6)

    # R1_Diag_Iso: alpha=0.0, sm in A3_EXT_SCALE_GRID
    best_r1 = None
    for sm in e3c.A3_EXT_SCALE_GRID:
        r_c = np.diag(np.maximum(float(sm) * float(r_d1), 1.0e-6) * np.ones(n_anc, dtype=np.float64))
        mse = _eval_prefix_val_mse_general(obs_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, c_all_anc, r_c, c_held)
        if best_r1 is None or mse < best_r1[0]:
            best_r1 = (mse, float(sm), r_c)

    # R2_Diag_Het (A3_ext): alpha in (0, 0.25, 0.5, 1.0), sm in A3_EXT_SCALE_GRID
    best_r2 = None
    for alpha in e3c.A3_ALPHA_GRID:
        d_a = _d_alpha(alpha)
        for sm in e3c.A3_EXT_SCALE_GRID:
            r_c = np.diag(np.maximum(float(sm) * d_a, 1.0e-6))
            mse = _eval_prefix_val_mse_general(obs_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, c_all_anc, r_c, c_held)
            if best_r2 is None or mse < best_r2[0]:
                best_r2 = (mse, float(alpha), float(sm), d_a.copy(), r_c)

    a3_ext_alpha = best_r2[1]
    a3_ext_sm = best_r2[2]
    d_r2_base = best_r2[3]
    r2_mat = best_r2[4]
    min_eig_all = min(min_eig_all, _min_eig(r2_mat), _min_eig(best_r1[2]))

    # R3_Shrink_Corr: factorized marginal scale (d_r2_base) x correlation shrinkage
    best_r3 = None
    sd_r2 = np.sqrt(d_r2_base)
    for gamma in e3c.R3_GAMMA_GRID:
        c_sh = (1.0 - float(gamma)) * np.eye(n_anc, dtype=np.float64) + float(gamma) * corr_emp
        r_unscaled = _sym(sd_r2[:, None] * c_sh * sd_r2[None, :])
        for sm in e3c.A3_EXT_SCALE_GRID:
            r_c = float(sm) * r_unscaled
            mse = _eval_prefix_val_mse_general(obs_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, c_all_anc, r_c, c_held)
            if best_r3 is None or mse < best_r3[0]:
                best_r3 = (mse, float(gamma), float(sm), r_c)
    min_eig_all = min(min_eig_all, _min_eig(best_r3[3]))

    # R4_LowRank_Scaled: scaled version of E1 A4
    best_r4 = None
    if fit_r4:
        cpc_mean = s_model_tr - r_eye
        om_raw = _sym(cov_emp_tr - cpc_mean)
        evals, evecs = np.linalg.eigh(om_raw)
        evals_pos = np.maximum(evals, 0.0)
        for rk in e3c.R4_RANKS:
            r_int = min(int(rk), n_anc)
            idx_top = np.arange(n_anc - r_int, n_anc)
            u_r = evecs[:, idx_top] * np.sqrt(evals_pos[idx_top])[None, :]
            lr_mat = u_r @ u_r.T
            rem_diag = np.maximum(float(r_d1), np.diag(om_raw) - np.diag(lr_mat))
            r_struct = _sym(np.diag(rem_diag) + lr_mat)
            for alpha in e3c.R4_ALPHAS:
                r_bl = _sym((1.0 - float(alpha)) * r_eye + float(alpha) * r_struct) + 1.0e-6 * np.eye(n_anc)
                for sm in e3c.A3_EXT_SCALE_GRID:
                    r_c = float(sm) * r_bl
                    mse = _eval_prefix_val_mse_general(obs_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, c_all_anc, r_c, c_held)
                    if best_r4 is None or mse < best_r4[0]:
                        best_r4 = (mse, r_int, float(alpha), float(sm), r_c)
        min_eig_all = min(min_eig_all, _min_eig(best_r4[4]))

    # R5_AR1_Colored: diagonal AR(1) colored noise on d_r2_base * sm
    best_r5 = None
    for bphi in e3c.R5_BETA_PHI_GRID:
        phi_c = float(bphi) * phi_hat
        for sm in e3c.A3_EXT_SCALE_GRID:
            d_v = float(sm) * d_r2_base
            sig_eta = build_ar1_sig_eta(d_v, phi_c, corr_sub=None, gamma=0.0)
            at, qt, cot, cht, rt = build_ar1_augmented_model(a_c2, q_c2, c_all_anc, c_held, phi_c, sig_eta)
            mse = _eval_prefix_val_mse_general(obs_pre, st_held_pre, mu_h_tr, tr_end, at, qt, cot, rt, cht)
            if best_r5 is None or mse < best_r5[0]:
                best_r5 = (mse, float(bphi), float(sm), phi_c.copy(), sig_eta)
    min_eig_all = min(min_eig_all, _min_eig(best_r5[4]))

    # R6_AR1_ShrinkCorr: joint temporal AR(1) + guaranteed-SPD correlated innovation
    best_r6 = None
    if fit_r6:
        for gamma in e3c.R6_GAMMA_GRID:
            for bphi in e3c.R5_BETA_PHI_GRID:
                phi_c = float(bphi) * phi_hat
                for sm in e3c.A3_EXT_SCALE_GRID:
                    d_v = float(sm) * d_r2_base
                    sig_eta = build_ar1_sig_eta(d_v, phi_c, corr_sub=corr_emp, gamma=float(gamma))
                    at, qt, cot, cht, rt = build_ar1_augmented_model(a_c2, q_c2, c_all_anc, c_held, phi_c, sig_eta)
                    mse = _eval_prefix_val_mse_general(obs_pre, st_held_pre, mu_h_tr, tr_end, at, qt, cot, rt, cht)
                    if best_r6 is None or mse < best_r6[0]:
                        best_r6 = (mse, float(gamma), float(bphi), float(sm), phi_c.copy(), sig_eta)
        min_eig_all = min(min_eig_all, _min_eig(best_r6[5]))

    # S2_moderate fixed backbone (sm=2, alpha=0.5)
    r_s2_mod = np.diag(np.maximum(2.0 * (0.5 * float(r_d1) + 0.5 * d_raw), 1.0e-6))

    return {
        "phi_hat": phi_hat,
        "phi_hat_summary": {
            "min": float(np.min(phi_hat)),
            "median": float(np.median(phi_hat)),
            "max": float(np.max(phi_hat)),
        },
        "d_raw": d_raw,
        "d_r2_base": d_r2_base,
        "corr_emp": corr_emp,
        "r_eye": r_eye,
        "r_s2_mod": r_s2_mod,
        "r_a3_cap10": r_a3_cap10,
        "min_eig_all": float(min_eig_all),
        "models": {
            "R0_A0": {"r_mat": r_eye, "meta": {"sm": 1.0, "alpha": 0.0}},
            "R1_Diag_Iso": {"r_mat": best_r1[2], "meta": {"sm": best_r1[1], "alpha": 0.0, "val_mse": float(best_r1[0])}},
            "R2_Diag_Het": {
                "r_mat": r2_mat,
                "meta": {
                    "sm": a3_ext_sm,
                    "alpha": a3_ext_alpha,
                    "val_mse": float(best_r2[0]),
                    "hit_upper_1000": bool(a3_ext_sm >= e3c.A3_EXT_SCALE_GRID[-1]),
                },
            },
            "R3_Shrink_Corr": {
                "r_mat": best_r3[3],
                "meta": {"gamma": best_r3[1], "sm": best_r3[2], "alpha": a3_ext_alpha, "val_mse": float(best_r3[0])},
            },
            "R4_LowRank_Scaled": (
                {
                    "r_mat": best_r4[4],
                    "meta": {"rank": best_r4[1], "alpha": best_r4[2], "sm": best_r4[3], "val_mse": float(best_r4[0])},
                }
                if best_r4 is not None
                else None
            ),
            "R5_AR1_Colored": {
                "phi_vec": best_r5[3],
                "d_v_full": float(best_r5[2]) * d_r2_base,
                "sig_eta_full": best_r5[4],
                "meta": {"beta_phi": best_r5[1], "sm": best_r5[2], "alpha": a3_ext_alpha, "val_mse": float(best_r5[0])},
            },
            "R6_AR1_ShrinkCorr": (
                {
                    "phi_vec": best_r6[4],
                    "d_v_full": float(best_r6[3]) * d_r2_base,
                    "gamma": best_r6[1],
                    "sig_eta_full": best_r6[5],
                    "meta": {"gamma": best_r6[1], "beta_phi": best_r6[2], "sm": best_r6[3], "alpha": a3_ext_alpha, "val_mse": float(best_r6[0])},
                }
                if best_r6 is not None
                else None
            ),
        },
    }


def eval_ssm_subset_e3(
    obs_win: np.ndarray,
    st_held_win: np.ndarray,
    mu_h: np.ndarray,
    anchor_idx: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    r_mat_full: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    eval_prob: bool = True,
    eval_gen: bool = False,
    gen_args: tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int] | None = None,
) -> dict[str, float]:
    """Unified exact evaluator for standard (non-AR1) Gaussian SSM subset."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    n_held = int(c_held.shape[0])
    c_sub = c_obs_full[idx]
    r_sub = r_mat_full[np.ix_(idx, idx)]
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    obs_sub = obs_win[:, idx]
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(eval_iv[1])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    bmask = np.zeros(g1 - g0, dtype=bool)
    bmask[: int(gap_iv[1]) - g0] = True

    f_cont = run_kalman_general_e3(obs_sub, a_m, q_m, c_sub, r_sub, c_held=c_held, diag_slice=(s0, s1))
    f_gap = run_kalman_general_e3(
        obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, blackout_mask=bmask,
        m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
    )
    recon = mu_h[None, :] + f_cont["m"][s0:s1] @ c_held.T
    r_real_on = float(np.mean(np.square(st_held_win[s0:s1] - recon)))
    p_spon = np.mean(f_cont["p"][s0:s1], axis=0)
    r_bayes_on = float(np.trace(c_held @ p_spon @ c_held.T) / float(n_held)) + float(r_d1)

    gap_pred = mu_h[None, :] + f_gap["m"][-ev_len:] @ c_held.T
    cont_ev_pred = mu_h[None, :] + f_cont["m"][int(eval_iv[0]) : int(eval_iv[1])] @ c_held.T
    r_real_gap = float(np.mean(np.square(st_held_win[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred)))
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    d = f_cont["diag"]
    out: dict[str, float] = {
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": r_real_on - r_bayes_on,
        "gap30_r_real": r_real_gap,
        "gap30_j_sync": j_sync,
        "omega_diag_excess_mean": float(d["omega_diag_excess_mean"]),
        "omega_diag_excess_frac_gt0": float(d["omega_diag_excess_frac_gt0"]),
        "omega_offdiag_rms": float(d["omega_offdiag_rms"]),
        "innov_lag1_diag_abs_mean": float(d["innov_lag1_diag_abs_mean"]),
        "probe_proj_innov_energy": float(d["probe_proj_innov_energy"]),
        "effective_gain_fro": float(d["effective_gain_fro"]),
    }

    if eval_prob:
        _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
        orig_p = zps.origins(spon_iv, s1, ph, stride)
        pred_seqs = zsm.forecast_rollout(f_cont["m"], a_m, c_held, mu_h, orig_p, range(1, ph + 1))
        nlls, cov90s = [], []
        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held_win[o_i + 1 : o_i + ph + 1] - mean_seq
            sig_init = zrhm.path_cov_init_block(ca_blocks, f_cont["p"][o_i], r_held, ph)
            sig_p = _sym(sig_init + sig_q)
            nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, prob_normals[o_i][:2])
            nlls.append(nll_v)
            cov90s.append(c90_v)
        out["spon_joint_nll"] = float(np.mean(nlls))
        out["spon_cov90"] = float(np.mean(cov90s))

    if eval_gen and gen_args is not None:
        z0_aug, eq_aug, er_19, crn_seed, c_idx, b_bud, acf_lag = gen_args
        s_free = rsm.generate_robust_crn(
            "gaussian_ssm", a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19,
            np.random.default_rng([crn_seed + 777, c_idx, b_bud, 0]),
        )
        g_free = zsm.generation_metrics(st_held_win[s0:s1], s_free, max_lag=acf_lag)
        out["log_psd_rmse"] = float(g_free["log_psd_rmse"])
    return out


def eval_openloop_reference(
    st_held_win: np.ndarray,
    mu_h: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    spon_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
) -> dict[str, float]:
    """Theoretical sm -> infinity open-loop zero-observation asymptote."""
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    n_held = int(c_held.shape[0])
    d = int(a_m.shape[0])
    p_inf = _sym(solve_discrete_lyapunov(a_m, _sym(q_m)))
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    r_real_on = float(np.mean(np.square(st_held_win[s0:s1] - mu_h[None, :])))
    r_real_gap = float(np.mean(np.square(st_held_win[int(eval_iv[0]) : int(eval_iv[1])] - mu_h[None, :])))
    r_bayes = float(np.trace(c_held @ p_inf @ c_held.T) / float(n_held)) + float(r_d1)

    _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
    sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
    sig_init = zrhm.path_cov_init_block(ca_blocks, p_inf, r_held, ph)
    sig_p = _sym(sig_init + sig_q)
    orig_p = zps.origins(spon_iv, s1, ph, stride)
    nlls, cov90s = [], []
    for o_t in orig_p:
        o_i = int(o_t)
        err_seq = st_held_win[o_i + 1 : o_i + ph + 1] - mu_h[None, :]
        nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, prob_normals[o_i][:2])
        nlls.append(nll_v)
        cov90s.append(c90_v)
    return {
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes,
        "online_delta_mismatch": r_real_on - r_bayes,
        "gap30_r_real": r_real_gap,
        "gap30_j_sync": 0.0,
        "spon_joint_nll": float(np.mean(nlls)),
        "spon_cov90": float(np.mean(cov90s)),
        "effective_gain_fro": 0.0,
        "probe_proj_innov_energy": 0.0,
    }


def eval_augmented_ar1_subset(
    obs_win: np.ndarray,
    st_held_win: np.ndarray,
    mu_h: np.ndarray,
    anchor_idx: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs_full: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    phi_full: np.ndarray,
    d_v_full: np.ndarray,
    corr_full: np.ndarray | None,
    gamma: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    eval_prob: bool = True,
) -> dict[str, float]:
    """Exact augmented (d+k) AR(1) colored-noise Kalman evaluation."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    phi_sub = phi_full[idx]
    d_v_sub = d_v_full[idx]
    corr_sub = corr_full[np.ix_(idx, idx)] if (corr_full is not None and float(gamma) > 0.0) else None
    sig_eta = build_ar1_sig_eta(d_v_sub, phi_sub, corr_sub=corr_sub, gamma=gamma)
    a_t, q_t, co_t, ch_t, r_t = build_ar1_augmented_model(a_m, q_m, c_obs_full[idx], c_held, phi_sub, sig_eta)
    return eval_ssm_subset_e3(
        obs_win[:, idx], st_held_win, mu_h, np.arange(len(idx), dtype=np.int64),
        a_t, q_t, co_t, r_t, ch_t, r_d1, spon_iv, gap_iv, eval_iv, ph, stride, prob_normals,
        eval_prob=eval_prob, eval_gen=False,
    )


def _compute_b_weights(om_diag_pos: np.ndarray) -> dict[str, tuple[np.ndarray, float, float, int]]:
    om = np.maximum(np.asarray(om_diag_pos, dtype=np.float64), 0.0)
    n_anc = int(om.size)
    n_pos = int(np.sum(om > 0.0))
    om_med_lit = float(np.median(om))
    pos = om[om > 0.0]
    if om_med_lit > 0.0:
        om_med = om_med_lit
    elif pos.size > 0:
        om_med = float(np.median(pos))
    else:
        om_med = 1.0
    ratio = om / om_med
    w0 = np.ones(n_anc, dtype=np.float64)
    w1 = 1.0 / (1.0 + ratio)
    w2 = 1.0 / (1.0 + ratio) ** 2
    return {
        "W0_equal": (w0, float(np.sum(w0)), om_med_lit, n_pos),
        "W1_inv1": (w1, float(np.sum(w1)), om_med_lit, n_pos),
        "W2_inv2": (w2, float(np.sum(w2)), om_med_lit, n_pos),
    }


def evaluate_m1_m2_m3_window(
    obs_win: np.ndarray,
    st_held_win: np.ndarray,
    mu_h: np.ndarray,
    fit: dict[str, Any],
    nm: dict[str, Any],
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    is_primary: bool,
    gen_args: tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate M1 (A3-Grid + openloop), M2 (4x3 factorial + pre-A3 decoupled), and M3 (R0..R6)."""
    a_c2 = fit["a_c2"]
    q_c2 = fit["q_c2_opt"]
    c_anc = fit["c_all_anc"]
    c_held = fit["c_held_aug"]
    r_d1 = float(fit["r_d1"])
    obs_pre = fit["obs_pre"]
    task_order = fit["task_order"]
    n_anc = int(fit["n_anc"])
    sub_all = np.arange(n_anc, dtype=np.int64)
    mods = nm["models"]

    # M1: A3-Grid
    m1_k_grid = e3c.M1_K_GRID_PRI if is_primary else e3c.M1_K_GRID_TAIL
    a3_ext_curve = {}
    a3_cap10_curve = {}
    a0_curve = {}
    for kk in m1_k_grid:
        sub = sub_all if kk == n_anc else np.asarray(task_order[:kk], dtype=np.int64)
        ev_prob_k = kk in (24, 38)
        a0_curve[str(kk)] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R0_A0"]["r_mat"], c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=ev_prob_k,
            eval_gen=(is_primary and kk == n_anc), gen_args=gen_args,
        )
        a3_cap10_curve[str(kk)] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, nm["r_a3_cap10"], c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=ev_prob_k,
            eval_gen=(is_primary and kk == n_anc), gen_args=gen_args,
        )
        a3_ext_curve[str(kk)] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R2_Diag_Het"]["r_mat"], c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=ev_prob_k,
            eval_gen=(is_primary and kk == n_anc), gen_args=gen_args,
        )

    sm_curve_alpha0 = {}
    sm_curve_sel_alpha = {}
    sel_alpha = float(mods["R2_Diag_Het"]["meta"]["alpha"])
    d_sel = nm["d_r2_base"]
    for sm in e3c.A3_EXT_SCALE_GRID:
        r_iso = np.diag(np.maximum(float(sm) * r_d1, 1.0e-6) * np.ones(n_anc, dtype=np.float64))
        sm_curve_alpha0[str(sm)] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub_all, a_c2, q_c2, c_anc, r_iso, c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
        )
        if sel_alpha == 0.0:
            sm_curve_sel_alpha[str(sm)] = sm_curve_alpha0[str(sm)]
        else:
            r_sa = np.diag(np.maximum(float(sm) * d_sel, 1.0e-6))
            sm_curve_sel_alpha[str(sm)] = eval_ssm_subset_e3(
                obs_win, st_held_win, mu_h, sub_all, a_c2, q_c2, c_anc, r_sa, c_held, r_d1,
                spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
            )
    openloop = eval_openloop_reference(st_held_win, mu_h, a_c2, q_c2, c_held, r_d1, spon_iv, eval_iv, ph, stride, prob_normals)

    # M2: 4x3 orthogonal factorial + decoupled W1_pre_om
    bb_mats = {
        "S1_unscaled": nm["r_eye"],
        "S2_moderate": nm["r_s2_mod"],
        "S3_e1_cap10": nm["r_a3_cap10"],
        "S4_a3_ext": mods["R2_Diag_Het"]["r_mat"],
    }
    m2_cells: dict[str, Any] = {}
    pre_om_s1, _ = c2m.estimate_causal_prefix_omega(obs_pre, a_c2, q_c2, c_anc, nm["r_eye"], warmup=10)
    w_pre_b1 = _compute_b_weights(pre_om_s1)["W1_inv1"][0]
    for bb_name in e3c.M2_BACKBONES:
        r_bb = bb_mats[bb_name]
        om_bb, _ = c2m.estimate_causal_prefix_omega(obs_pre, a_c2, q_c2, c_anc, r_bb, warmup=10)
        ws = _compute_b_weights(om_bb)
        cell: dict[str, Any] = {}
        for w_name in e3c.M2_WEIGHTS:
            w_vec, k_eff, om_lit, n_pos = ws[w_name]
            r_eff = np.diag(np.diag(r_bb) / w_vec)
            ev = eval_ssm_subset_e3(
                obs_win, st_held_win, mu_h, sub_all, a_c2, q_c2, c_anc, r_eff, c_held, r_d1,
                spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
            )
            ev["k_eff"] = float(k_eff)
            ev["n_pos"] = int(n_pos)
            ev["om_med_literal_38ch"] = float(om_lit)
            cell[w_name] = ev
        if bb_name in ("S3_e1_cap10", "S4_a3_ext"):
            r_pre = np.diag(np.diag(r_bb) / w_pre_b1)
            ev_pre = eval_ssm_subset_e3(
                obs_win, st_held_win, mu_h, sub_all, a_c2, q_c2, c_anc, r_pre, c_held, r_d1,
                spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
            )
            ev_pre["k_eff"] = float(np.sum(w_pre_b1))
            cell["W1_pre_om"] = ev_pre
        m2_cells[bb_name] = cell

    # M3: R0..R6 at k in (24, 38)
    m3_out: dict[str, dict[str, Any]] = {a: {} for a in e3c.M3_ARMS}
    for kk in e3c.M3_K_GRID:
        ks = str(kk)
        sub = sub_all if kk == n_anc else np.asarray(task_order[:kk], dtype=np.int64)
        m3_out["R0_A0"][ks] = a0_curve[ks]
        m3_out["R1_Diag_Iso"][ks] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R1_Diag_Iso"]["r_mat"], c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
        )
        m3_out["R2_Diag_Het"][ks] = a3_ext_curve[ks]
        m3_out["R3_Shrink_Corr"][ks] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R3_Shrink_Corr"]["r_mat"], c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
        )
        m3_out["R4_LowRank_Scaled"][ks] = eval_ssm_subset_e3(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R4_LowRank_Scaled"]["r_mat"], c_held, r_d1,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
        )
        r5 = mods["R5_AR1_Colored"]
        m3_out["R5_AR1_Colored"][ks] = eval_augmented_ar1_subset(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, c_held, r_d1,
            r5["phi_vec"], r5["d_v_full"], None, 0.0,
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
        )
        r6 = mods["R6_AR1_ShrinkCorr"]
        m3_out["R6_AR1_ShrinkCorr"][ks] = eval_augmented_ar1_subset(
            obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, c_held, r_d1,
            r6["phi_vec"], r6["d_v_full"], nm["corr_emp"], float(r6["gamma"]),
            spon_iv, gap_iv, eval_iv, ph, stride, prob_normals, eval_prob=True,
        )

    return {
        "M1": {
            "A0": a0_curve,
            "A3_cap10": a3_cap10_curve,
            "A3_ext": a3_ext_curve,
            "sm_curve_alpha0": sm_curve_alpha0,
            "sm_curve_sel_alpha": sm_curve_sel_alpha,
            "openloop": openloop,
        },
        "M2": m2_cells,
        "M3": m3_out,
    }


def run_e3_math_oracles() -> dict[str, Any]:
    """Run all 4 exact mathematical oracles for Z-External-E3."""
    rng = np.random.default_rng(20261230)
    d, k, n_h, T = 8, 5, 3, 45
    g = rng.standard_normal((d, d)) * 0.2
    a_m = zsm.stabilize(g, 0.85)
    gm = rng.standard_normal((d, d))
    q_m = _sym(np.eye(d) * 0.2 + 0.05 * (gm @ gm.T))
    c_obs = np.hstack([np.eye(k), np.zeros((k, d - k))])
    c_held = np.hstack([np.zeros((n_h, k)), np.eye(n_h)])
    obs = rng.standard_normal((T, k))
    st_h = rng.standard_normal((T, n_h))
    mu_h = np.zeros(n_h)
    r_d1 = 0.05
    d_v = np.array([0.4, 0.8, 0.3, 1.2, 0.6], dtype=np.float64)
    cm = rng.standard_normal((30, k))
    corr = _safe_corr_from_cov(cm.T @ cm)
    spon_iv, gap_iv, eval_iv = (15, 30), (30, 35), (35, 40)
    orig_p = zps.origins(spon_iv, 30, 5, 5)
    prob_n = {int(o): rng.standard_normal((4, 16, 5 * n_h)) for o in orig_p}
    idx = np.arange(k, dtype=np.int64)

    # 1. R5(phi=0) == R2 (< 1e-10)
    ev_r2 = eval_ssm_subset_e3(obs, st_h, mu_h, idx, a_m, q_m, c_obs, np.diag(d_v), c_held, r_d1, spon_iv, gap_iv, eval_iv, 5, 5, prob_n)
    ev_r5_0 = eval_augmented_ar1_subset(obs, st_h, mu_h, idx, a_m, q_m, c_obs, c_held, r_d1, np.zeros(k), d_v, None, 0.0, spon_iv, gap_iv, eval_iv, 5, 5, prob_n)
    err_r5 = max(abs(ev_r2["online_r_real"] - ev_r5_0["online_r_real"]), abs(ev_r2["gap30_r_real"] - ev_r5_0["gap30_r_real"]), abs(ev_r2["spon_joint_nll"] - ev_r5_0["spon_joint_nll"]))

    # 2. sm=1e12 == openloop (< 1e-8)
    ev_huge = eval_ssm_subset_e3(obs, st_h, mu_h, idx, a_m, q_m, c_obs, 1.0e12 * np.diag(d_v), c_held, r_d1, spon_iv, gap_iv, eval_iv, 5, 5, prob_n)
    ev_ol = eval_openloop_reference(st_h, mu_h, a_m, q_m, c_held, r_d1, spon_iv, eval_iv, 5, 5, prob_n)
    err_ol = max(abs(ev_huge["online_r_real"] - ev_ol["online_r_real"]), abs(ev_huge["gap30_r_real"] - ev_ol["gap30_r_real"]), abs(ev_huge["spon_joint_nll"] - ev_ol["spon_joint_nll"]))

    # 3. R3(gamma=0) == R2 (< 1e-12)
    sd = np.sqrt(d_v)
    r3_0 = _sym(sd[:, None] * np.eye(k) * sd[None, :])
    ev_r3_0 = eval_ssm_subset_e3(obs, st_h, mu_h, idx, a_m, q_m, c_obs, r3_0, c_held, r_d1, spon_iv, gap_iv, eval_iv, 5, 5, prob_n)
    err_r3 = max(abs(ev_r2["online_r_real"] - ev_r3_0["online_r_real"]), abs(ev_r2["spon_joint_nll"] - ev_r3_0["spon_joint_nll"]))

    # 4. AR(1) SPD check with heterogeneous phi_i != phi_j and gamma=0.75
    phi_het = np.array([0.0, 0.2, 0.6, 0.9, 0.95], dtype=np.float64)
    sig_eta_het = build_ar1_sig_eta(d_v, phi_het, corr_sub=corr, gamma=0.75)
    min_eig_het = _min_eig(sig_eta_het)

    # 5. Gaussian 5-step joint NLL oracle vs rsm._gaussian_path_nll_es_cov90 (< 1e-12)
    dim_p = 5 * n_h
    rm = rng.standard_normal((dim_p * 2, dim_p))
    sig_p = _sym((rm.T @ rm) / float(dim_p * 2)) + 0.1 * np.eye(dim_p)
    err_seq = rng.standard_normal((5, n_h))
    nll_ref, _, c90_ref, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, rng.standard_normal((2, 8, dim_p)))
    ev_vec = err_seq.ravel()
    L = np.linalg.cholesky(sig_p)
    z = np.linalg.solve(L, ev_vec)
    logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
    nll_my = 0.5 * (math.log(2.0 * math.pi) + (logdet + float(np.dot(z, z))) / float(dim_p))
    err_nll = abs(nll_ref - nll_my)

    checks = {
        "r5_phi0_eq_r2": {"max_abs_err": float(err_r5), "tol": 1.0e-10, "ok": bool(err_r5 < 1.0e-10)},
        "sm1e12_eq_openloop": {"max_abs_err": float(err_ol), "tol": 1.0e-8, "ok": bool(err_ol < 1.0e-8)},
        "r3_gamma0_eq_r2": {"max_abs_err": float(err_r3), "tol": 1.0e-12, "ok": bool(err_r3 < 1.0e-12)},
        "r6_het_phi_spd": {"min_eig": float(min_eig_het), "ok": bool(min_eig_het > 0.0)},
        "ridge_5step_nll_eq_rsm": {"max_abs_err": float(err_nll), "tol": 1.0e-12, "ok": bool(err_nll < 1.0e-12)},
    }
    return {"all_ok": bool(all(v["ok"] for v in checks.values())), "checks": checks}

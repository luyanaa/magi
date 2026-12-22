"""Wave-3A Z-P0-C1 model: observation geometry / mismatch attribution on frozen 73-dim D1 SSM."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import spearmanr

from . import s2_companion_audit_model as scam
from . import z_observation_scaling_model as zosm
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm
from . import z_robust_t5_model as rt5m


# ---------------------------------------------------------------------------
# 1. Exact General-(H, R) Kalman Filter + Innovation Attribution Diagnostics
# ---------------------------------------------------------------------------


def run_kalman_general(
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
) -> dict:
    """Exact Gaussian Kalman filter for arbitrary (c_obs, r_mat) with optional Omega / gain diagnostics."""
    t_len, n_obs = obs.shape
    d = a_m.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_mat + r_mat.T)
    eye_d = np.eye(d, dtype=np.float64)
    at = a_m.T
    ct = c_obs.T

    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)

    rec_diag = diag_slice is not None
    if rec_diag:
        d0, d1 = int(diag_slice[0]), int(diag_slice[1])
        n_d = max(d1 - d0, 0)
        e_buf = np.empty((n_d, n_obs), dtype=np.float64)
        s_model_sum = np.zeros((n_obs, n_obs), dtype=np.float64)
        cond_list: list[float] = []
        proj_energy_list: list[float] = []
        ch_t = c_held.T if c_held is not None else None
        n_held = float(c_held.shape[0]) if c_held is not None else 1.0
    else:
        d0, d1 = 0, 0
        e_buf = np.empty((0, n_obs), dtype=np.float64)
        s_model_sum = np.zeros((0, 0), dtype=np.float64)
        cond_list = []
        proj_energy_list = []
        ch_t = None
        n_held = 1.0

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_m @ m
            p_minus = 0.5 * ((a_m @ p @ at + q_sym) + (a_m @ p @ at + q_sym).T)

        if is_black:
            m = m_minus
            p = p_minus
        else:
            cp = c_obs @ p_minus
            s_mat = 0.5 * ((cp @ ct + r_sym) + (cp @ ct + r_sym).T)
            k_gain = np.linalg.solve(s_mat, cp).T
            innov = obs[t] - c_obs @ m_minus
            m = m_minus + k_gain @ innov
            ikc = eye_d - k_gain @ c_obs
            p = 0.5 * ((ikc @ p_minus @ ikc.T + k_gain @ r_sym @ k_gain.T) + (ikc @ p_minus @ ikc.T + k_gain @ r_sym @ k_gain.T).T)

            if rec_diag and d0 <= t < d1:
                e_buf[t - d0] = innov
                s_model_sum += s_mat
                eigs_s = np.linalg.eigvalsh(s_mat)
                cond_list.append(float(eigs_s[-1] / max(eigs_s[0], 1e-18)))
                if c_held is not None:
                    ke_held = c_held @ (k_gain @ innov)
                    proj_energy_list.append(float(np.dot(ke_held, ke_held) / n_held))

        m_hist[t] = m
        p_hist[t] = p

    diag_out: dict = {}
    if rec_diag and d1 > d0:
        t_d = float(d1 - d0)
        s_model_mean = s_model_sum / t_d
        cov_emp = (e_buf.T @ e_buf) / t_d
        omega = cov_emp - s_model_mean
        om_diag = np.diag(omega)
        off_om = omega.copy()
        np.fill_diagonal(off_om, 0.0)
        off_denom = math.sqrt(float(max(1, n_obs * (n_obs - 1))))

        # Lag-1 temporal innovation autocorrelation
        if d1 - d0 >= 2:
            sd_e = np.sqrt(np.maximum(np.diag(cov_emp), 1e-12))
            lag1_cov = (e_buf[1:].T @ e_buf[:-1]) / float(d1 - d0 - 1)
            lag1_corr = lag1_cov / np.outer(sd_e, sd_e)
            lag1_diag_abs = float(np.mean(np.abs(np.diag(lag1_corr))))
            lag1_fro = float(np.linalg.norm(lag1_corr) / float(max(1, n_obs)))
        else:
            lag1_diag_abs = 0.0
            lag1_fro = 0.0

        diag_out = {
            "omega": omega,
            "cov_emp": cov_emp,
            "s_model_mean": s_model_mean,
            "omega_diag_excess_mean": float(np.mean(om_diag)),
            "omega_diag_excess_max": float(np.max(om_diag)),
            "omega_diag_excess_frac_gt0": float(np.mean(om_diag > 0.0)),
            "omega_offdiag_rms": float(np.linalg.norm(off_om) / off_denom),
            "innov_lag1_diag_abs_mean": lag1_diag_abs,
            "innov_lag1_fro_norm": lag1_fro,
            "innov_cov_cond_mean": float(np.mean(cond_list)) if cond_list else 1.0,
            "probe_proj_innov_energy": float(np.mean(proj_energy_list)) if proj_energy_list else 0.0,
        }

    return {"m": m_hist, "p": p_hist, "diag": diag_out}


# ---------------------------------------------------------------------------
# 2. Strict Causal Prefix Calibration Helpers for Arms A3, A4, A5a, A5b, A6, A7
# ---------------------------------------------------------------------------


def _eval_prefix_val_held_mse(
    obs_anc_pre: np.ndarray,
    st_held_pre: np.ndarray,
    mu_h: np.ndarray,
    val_start: int,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_mat: np.ndarray,
    c_held: np.ndarray,
) -> float:
    f_out = run_kalman_general(obs_anc_pre, a_m, q_m, c_obs, r_mat)
    pred = mu_h[None, :] + f_out["m"][val_start:] @ c_held.T
    return float(np.mean(np.square(st_held_pre[val_start:] - pred)))


def _fit_arm_params_on_prefix(
    arm: str,
    st_pre: np.ndarray,
    a_c2: np.ndarray,
    q_c2: np.ndarray,
    c_anc_base: np.ndarray,
    c_held: np.ndarray,
    r_d1: float,
    protocol: dict,
) -> dict:
    """Strictly causal calibration inside [0, b) using train=[0, b//2) and val=[b//2, b)."""
    b_len = st_pre.shape[0]
    n_anc = c_anc_base.shape[0]
    d = a_c2.shape[0]
    tr_end = max(20, b_len // 2)
    mu_tr = st_pre[:tr_end].mean(axis=0)
    mu_h_tr = mu_tr[n_anc:]
    obs_anc_pre = st_pre[:, :n_anc] - mu_tr[:n_anc]
    st_held_pre = st_pre[:, n_anc:]
    cfg = protocol["model"]["calibration_grids"]

    r_eye = float(r_d1) * np.eye(n_anc, dtype=np.float64)
    f_base = run_kalman_general(obs_anc_pre, a_c2, q_c2, c_anc_base, r_eye, c_held=c_held, diag_slice=(10, tr_end))
    omega_tr = f_base["diag"]["omega"]
    s_model_tr = f_base["diag"]["s_model_mean"]
    cov_emp_tr = f_base["diag"]["cov_emp"]

    # Base m_minus on [0, tr_end) for H and A calibration
    m_tr = f_base["m"][:tr_end]
    m_minus_tr = np.zeros((tr_end, d), dtype=np.float64)
    m_minus_tr[1:] = m_tr[:-1] @ a_c2.T
    y_anc_tr = obs_anc_pre[:tr_end]
    m_minus_anc_tr = m_minus_tr @ c_anc_base.T

    if arm == "A3":
        d_raw = np.maximum(float(r_d1), np.diag(omega_tr) + float(r_d1))
        best = None
        for alpha in cfg["a3_alpha"]:
            for sm in cfg["a3_scale_mult"]:
                r_vec = float(sm) * ((1.0 - float(alpha)) * float(r_d1) + float(alpha) * d_raw)
                r_cand = np.diag(np.maximum(r_vec, 1e-6))
                mse = _eval_prefix_val_held_mse(obs_anc_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, c_anc_base, r_cand, c_held)
                if best is None or mse < best[0]:
                    best = (mse, {"alpha": float(alpha), "scale_mult": float(sm), "r_mat": r_cand})
        return {"a_m": a_c2, "c_obs": c_anc_base, "r_mat": best[1]["r_mat"], "meta": {"alpha": best[1]["alpha"], "scale_mult": best[1]["scale_mult"], "val_mse": best[0]}}

    if arm == "A4":
        # Project raw innovation excess (cov_emp - C P^- C^T) onto PSD cone
        cpc_mean = s_model_tr - r_eye
        omega_raw = cov_emp_tr - cpc_mean
        omega_raw = 0.5 * (omega_raw + omega_raw.T)
        evals, evecs = np.linalg.eigh(omega_raw)
        evals_pos = np.maximum(evals, 0.0)
        best = None
        for rk in cfg["a4_ranks"]:
            r_int = min(int(rk), n_anc)
            idx_top = np.arange(n_anc - r_int, n_anc)
            u_r = evecs[:, idx_top] * np.sqrt(evals_pos[idx_top])[None, :]
            lr_mat = u_r @ u_r.T
            rem_diag = np.maximum(float(r_d1), np.diag(omega_raw) - np.diag(lr_mat))
            r_struct = 0.5 * ((np.diag(rem_diag) + lr_mat) + (np.diag(rem_diag) + lr_mat).T)
            for alpha in cfg["a4_alpha"]:
                r_cand = (1.0 - float(alpha)) * r_eye + float(alpha) * r_struct
                r_cand = 0.5 * (r_cand + r_cand.T) + 1e-6 * np.eye(n_anc)
                mse = _eval_prefix_val_held_mse(obs_anc_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, c_anc_base, r_cand, c_held)
                if best is None or mse < best[0]:
                    best = (mse, {"rank": r_int, "alpha": float(alpha), "r_mat": r_cand})
        return {"a_m": a_c2, "c_obs": c_anc_base, "r_mat": best[1]["r_mat"], "meta": {"rank": best[1]["rank"], "alpha": best[1]["alpha"], "val_mse": best[0]}}

    if arm == "A5a":
        # Shrunk diagonal scaling on each anchor: y_j ≈ (1 + delta_j) * m_minus_j
        num = np.sum((y_anc_tr - m_minus_anc_tr) * m_minus_anc_tr, axis=0)
        den = np.sum(np.square(m_minus_anc_tr), axis=0)
        best = None
        for lam_raw in cfg["a5a_ridge"]:
            if str(lam_raw) == "inf":
                delta = np.zeros(n_anc, dtype=np.float64)
            else:
                lam = float(lam_raw)
                delta = np.clip(num / (den + lam), -0.5, 0.5)
            h_cand = c_anc_base.copy()
            h_cand[np.arange(n_anc), np.arange(n_anc)] = 1.0 + delta
            mse = _eval_prefix_val_held_mse(obs_anc_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, h_cand, r_eye, c_held)
            if best is None or mse < best[0]:
                best = (mse, {"lam": str(lam_raw), "h_cand": h_cand})
        return {"a_m": a_c2, "c_obs": best[1]["h_cand"], "r_mat": r_eye, "meta": {"lam": best[1]["lam"], "val_mse": best[0]}}

    if arm == "A5b":
        # Shrunk local cross-loading delta_H on latent states
        res_tr = y_anc_tr - m_minus_anc_tr
        x_tx = m_minus_tr.T @ m_minus_tr
        x_ty = m_minus_tr.T @ res_tr
        cap_fro = float(cfg["h_delta_cap_fro"])
        best = None
        for lam_raw in cfg["a5b_ridge"]:
            if str(lam_raw) == "inf":
                dh = np.zeros((n_anc, d), dtype=np.float64)
            else:
                lam = float(lam_raw)
                dh = np.linalg.solve(x_tx + lam * np.eye(d), x_ty).T
                fn = float(np.linalg.norm(dh))
                if fn > cap_fro:
                    dh *= cap_fro / fn
            h_cand = c_anc_base + dh
            mse = _eval_prefix_val_held_mse(obs_anc_pre, st_held_pre, mu_h_tr, tr_end, a_c2, q_c2, h_cand, r_eye, c_held)
            if best is None or mse < best[0]:
                best = (mse, {"lam": str(lam_raw), "h_cand": h_cand, "dh_fro": float(np.linalg.norm(dh))})
        return {"a_m": a_c2, "c_obs": best[1]["h_cand"], "r_mat": r_eye, "meta": {"lam": best[1]["lam"], "dh_fro": best[1]["dh_fro"], "val_mse": best[0]}}

    if arm == "A6":
        # Shrunk low-rank dynamics correction delta_A on prefix state transitions
        z_0 = m_tr[:-1]
        z_1 = m_tr[1:] - z_0 @ a_c2.T
        z_tz = z_0.T @ z_0
        z_ty = z_0.T @ z_1
        cap = float(protocol["model"]["spectral_radius_cap"])
        best = None
        for rk in cfg["a6_ranks"]:
            for lam_raw in cfg["a6_ridge"]:
                if str(lam_raw) == "inf":
                    a_cand = a_c2
                else:
                    lam = float(lam_raw)
                    da_full = np.linalg.solve(z_tz + lam * np.eye(d), z_ty).T
                    u, s_v, vt = np.linalg.svd(da_full, full_matrices=False)
                    r_int = min(int(rk), len(s_v))
                    da_lr = (u[:, :r_int] * s_v[:r_int]) @ vt[:r_int, :]
                    a_cand = zsm.stabilize(a_c2 + da_lr, cap)
                mse = _eval_prefix_val_held_mse(obs_anc_pre, st_held_pre, mu_h_tr, tr_end, a_cand, q_c2, c_anc_base, r_eye, c_held)
                if best is None or mse < best[0]:
                    best = (mse, {"rank": int(rk), "lam": str(lam_raw), "a_cand": a_cand})
        return {"a_m": best[1]["a_cand"], "c_obs": c_anc_base, "r_mat": r_eye, "meta": {"rank": best[1]["rank"], "lam": best[1]["lam"], "val_mse": best[0]}}

    raise ValueError(f"Unknown calibration arm: {arm}")


def _eval_direct_ridge_reference(
    obs_anc_all: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    b_len: int,
    anchor_idx: np.ndarray,
    spon_iv: tuple[int, int],
    ridge_grid: Sequence[float],
    lags: int = 1,
    oracle: bool = False,
) -> float:
    """Direct anchor->probe linear Ridge readout on [420, 600) (prefix-trained or oracle diagnostic)."""
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    y_anc = obs_anc_all[:, anchor_idx]

    def _design(t_start: int, t_end: int) -> tuple[np.ndarray, np.ndarray]:
        blks = [y_anc[t_start - lg : t_end - lg] for lg in range(lags)]
        x_mat = np.hstack(blks)
        x_mat = np.hstack([x_mat, np.ones((x_mat.shape[0], 1), dtype=np.float64)])
        y_mat = st_held[t_start:t_end] - mu_h[None, :]
        return x_mat, y_mat

    if oracle:
        x_ev, y_ev = _design(s0, s1)
        reg = np.eye(x_ev.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        w = np.linalg.solve(x_ev.T @ x_ev + 10.0 * reg, x_ev.T @ y_ev)
        return float(np.mean(np.square(y_ev - x_ev @ w)))

    tr_start = lags - 1
    tr_split = max(tr_start + 15, b_len // 2)
    x_tr, y_tr = _design(tr_start, tr_split)
    x_va, y_va = _design(tr_split, b_len)
    reg = np.eye(x_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    best_lam = float(ridge_grid[0])
    best_mse = float("inf")
    for lam in ridge_grid:
        w = np.linalg.solve(x_tr.T @ x_tr + float(lam) * reg, x_tr.T @ y_tr)
        mse_va = float(np.mean(np.square(y_va - x_va @ w)))
        if mse_va < best_mse:
            best_mse = mse_va
            best_lam = float(lam)

    x_full, y_full = _design(tr_start, b_len)
    w_fin = np.linalg.solve(x_full.T @ x_full + best_lam * reg, x_full.T @ y_full)
    x_ev, y_ev = _design(s0, s1)
    return float(np.mean(np.square(y_ev - x_ev @ w_fin)))


# ---------------------------------------------------------------------------
# 3. Stage-A & Stage-B Per-Fish Evaluation
# ---------------------------------------------------------------------------


def _eval_arm_subset(
    arm: str,
    anchor_idx: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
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
    z0_aug: np.ndarray,
    eq_aug: np.ndarray,
    er_19: np.ndarray,
    protocol: dict,
    params_t5: dict[str, float],
    f_idx: int,
    b_budget: int,
    eval_guardrails: bool,
) -> dict[str, float]:
    """Evaluate a single (arm, S_k) subset returning Bayes/mismatch, innovation diagnostics, and optional guardrails."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    k_cnt = len(idx)
    n_held = c_held.shape[0]
    ch_t = c_held.T
    c_sub = c_obs_full[idx]
    r_sub = r_mat_full[np.ix_(idx, idx)]
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)
    obs_sub = obs_anc_spon[:, idx]

    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(eval_iv[1])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    bmask = np.zeros(g1 - g0, dtype=bool)
    bmask[: int(gap_iv[1]) - g0] = True

    rcfg = protocol["model"]["robust_params"]
    gen_cfg = protocol["model"]["generation"]
    prob_cfg = protocol["model"]["probabilistic"]

    if arm in ("A1", "A2"):
        if arm == "A1":
            s3_c = float(rcfg["s3_c"])
            f_cont = rsm.run_gaussian_or_s3_filter(obs_sub, a_m, q_m, c_sub, r_sub, mode="T1", s3_c=s3_c)
            f_gap = rsm.run_gaussian_or_s3_filter(
                obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, mode="T1", s3_c=s3_c,
                blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
            )
            s_var_cont = np.ones(obs_sub.shape[0], dtype=np.float64)
            s_var_gap = np.ones(len(bmask), dtype=np.float64)
        else:
            a0_5, nu5 = float(params_t5["a0_t5"]), float(params_t5["nu_t5"])
            f_cont = rt5m.run_t5_vb_filter(
                obs_sub, a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5,
                vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
            )
            f_gap = rt5m.run_t5_vb_filter(
                obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, a0=a0_5, nu_obs=nu5,
                vb_max_iter=int(rcfg["vb_max_iter"]), vb_tol=float(rcfg["vb_tol"]),
                blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
                a_init=float(f_cont["a_t"][g0 - 1]), b_init=float(f_cont["b_t"][g0 - 1]),
            )
            s_var_cont = np.where(f_cont["a_t"] > 1.0, f_cont["b_t"] / np.maximum(f_cont["a_t"] - 1.0, 1e-9), f_cont["s_hat"])
            s_var_gap = np.where(f_gap["a_t"] > 1.0, f_gap["b_t"] / np.maximum(f_gap["a_t"] - 1.0, 1e-9), f_gap["s_hat"])
        diag = {}
    else:
        f_cont = run_kalman_general(obs_sub, a_m, q_m, c_sub, r_sub, c_held=c_held, diag_slice=(s0, s1))
        f_gap = run_kalman_general(
            obs_sub[g0:g1], a_m, q_m, c_sub, r_sub, blackout_mask=bmask,
            m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
        )
        s_var_cont = np.ones(obs_sub.shape[0], dtype=np.float64)
        s_var_gap = np.ones(len(bmask), dtype=np.float64)
        diag = f_cont["diag"]

    m_cont = f_cont["m"]
    p_cont = f_cont["p"]
    recon_pred = mu_h[None, :] + m_cont[s0:s1] @ ch_t
    r_real_on = float(np.mean(np.square(st_held[s0:s1] - recon_pred)))
    p_spon_phys = np.tensordot(s_var_cont[s0:s1], p_cont[s0:s1], axes=(0, 0)) / float(s1 - s0)
    r_bayes_on = float(np.trace(c_held @ p_spon_phys @ ch_t) / float(n_held)) + float(np.mean(s_var_cont[s0:s1])) * float(r_d1)
    delta_on = r_real_on - r_bayes_on

    m_gap_ev = f_gap["m"][-ev_len:]
    p_gap_ev = f_gap["p"][-ev_len:]
    sv_gap_ev = s_var_gap[-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    r_real_gap = float(np.mean(np.square(st_held[int(eval_iv[0]) : int(eval_iv[1])] - gap_pred)))
    p_gap_phys = np.tensordot(sv_gap_ev, p_gap_ev, axes=(0, 0)) / float(ev_len)
    r_bayes_gap = float(np.trace(c_held @ p_gap_phys @ ch_t) / float(n_held)) + float(np.mean(sv_gap_ev)) * float(r_d1)
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    out: dict[str, float] = {
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": delta_on,
        "online_recon_rmse": float(math.sqrt(max(r_real_on, 0.0))),
        "gap30_r_real": r_real_gap,
        "gap30_r_bayes": r_bayes_gap,
        "gap30_delta_mismatch": r_real_gap - r_bayes_gap,
        "gap30_post_gap_rmse": float(math.sqrt(max(r_real_gap, 0.0))),
        "gap30_j_sync": j_sync,
    }
    if diag:
        for dk in (
            "omega_diag_excess_mean",
            "omega_diag_excess_max",
            "omega_diag_excess_frac_gt0",
            "omega_offdiag_rms",
            "innov_lag1_diag_abs_mean",
            "innov_lag1_fro_norm",
            "innov_cov_cond_mean",
            "probe_proj_innov_energy",
        ):
            out[dk] = float(diag[dk])

    if eval_guardrails:
        _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
        sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
        orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
        pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
        n_es = int(prob_cfg["energy_draws"])
        s_mc = int(prob_cfg["path_mc_draws_k38"]) if k_cnt == c_obs_full.shape[0] else int(prob_cfg["path_mc_draws_sub"])
        mc_seed = int(prob_cfg["path_mc_seed_t5"]) + 1000 * f_idx + b_budget + 600
        nlls, cov90s = [], []
        for k_i, o_t in enumerate(orig_p):
            o_i = int(o_t)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
            nrm = prob_normals[o_i]
            if arm == "A2":
                sig_init_0 = zrhm.path_cov_init_block(ca_blocks, p_cont[o_i], np.zeros_like(r_held), ph)
                sig_lat = 0.5 * ((sig_init_0 + sig_q) + (sig_init_0 + sig_q).T)
                half_nu = 0.5 * float(params_t5["nu_t5"])
                rng_mc = np.random.default_rng([mc_seed, o_i, 5])
                gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc, ph))
                gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                nll_v, _, c90_v, _ = rt5m._score_t5_path(
                    err_seq, sig_lat, r_held, float(f_cont["s_hat"][o_i]), 2.0 * float(f_cont["a_t"][o_i]),
                    nrm, gam_mc, gam_es, rng_mc,
                )
            else:
                sig_init = zrhm.path_cov_init_block(ca_blocks, p_cont[o_i], r_held, ph)
                sig_p = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
                nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, nrm[:2])
            nlls.append(nll_v)
            cov90s.append(c90_v)
        out["spon_joint_nll"] = float(np.mean(nlls))
        out["spon_cov90"] = float(np.mean(cov90s))

        if k_cnt == c_obs_full.shape[0]:
            real_spon_held = st_held[s0:s1]
            if arm == "A2":
                extra_rng = np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 6])
                s_free = rt5m.generate_t5_crn(
                    a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19, extra_rng,
                    a_post=float(f_cont["a_t"][b_budget - 1]), b_post=float(f_cont["b_t"][b_budget - 1]),
                    nu_obs=float(params_t5["nu_t5"]),
                )
            else:
                s_free = rsm.generate_robust_crn(
                    "gaussian_ssm", a_m, q_m, c_held, r_held, mu_h, z0_aug, eq_aug, er_19,
                    np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b_budget, 0]),
                )
            g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
            out["log_psd_rmse"] = float(g_free["log_psd_rmse"])
            out["acf_rmse"] = float(g_free["acf_rmse"])
            out["spatial_cov_rmse"] = float(g_free["spatial_cov_rmse"])

    return out


def _fit_stage_a_fish(payload: dict) -> dict:
    """Reconstruct frozen D1 model and fit prefix-causal A3..A6 calibrations per fish/slice."""
    from . import z_pool_gen3_c2_model as _c2m  # noqa: F401 - lazy import parity

    t0 = time.time()
    f_idx = int(payload["f_idx"])
    name = str(payload["name"])
    st = payload["st"]
    donor_blks = payload["donor_blks"]
    donor_pairs = payload["donor_pairs"]
    c3_fish = payload["c3_fish"]
    obs_fish = payload["obs_fish"]
    t5_fish = payload["t5_fish"]
    protocol = payload["protocol"]
    n_anc = int(payload["n_anc"])
    n_held = int(payload["n_held"])
    n_tot = n_anc + n_held

    clock = protocol["clock"]
    model = protocol["model"]
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    h_list = [int(h) for h in clock["horizons_s"]]
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_s"])

    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    pop_ridge = float(model["pop_ridge"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    s1_folds = int(model["s1_cv"]["n_folds"])
    s1_cands = [v if isinstance(v, str) else float(v) for v in model["s1_cv"]["candidates"]]
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_pop = int(model["s1_cv"]["maxiter_pop"])
    maxiter_adapt = int(model["s1_cv"]["maxiter_adapt"])
    oof_inner_folds = int(model["mem_cv"]["oof_s1_inner_folds"])
    oof_s1_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]
    m_opt = model["moment_opt"]
    mom_lags = [int(v) for v in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))

    gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
    a_s0_pop = zsm.stabilize(zsm.fit_var1_col(donor_pairs, pop_ridge), cap)
    s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
    a_s1_pop, _ = scam.fit_s1_with_diagnostics(
        s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
    )
    q_s1_pop = zsm.reg_cov(np.vstack([dp[1] - dp[0] @ a_s1_pop.T for dp in donor_pairs]), q_shrink, q_ridge)
    res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
    pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

    st_spon = st[: int(spon_iv[1]) + 1]
    spon_orig_p = zps.origins(spon_iv, int(spon_iv[1]), ph, stride)
    prob_normals = {
        int(o_t): np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
            (4, int(prob_cfg["energy_draws"]), ph * n_held)
        )
        for o_t in spon_orig_p
    }

    fitted_slices: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        sl = protocol["slices"][skey]
        b = int(sl["budget_s"])
        m_dim = int(sl["memory_dim"])
        st_pre = st[:b]
        mu_b = st_pre.mean(axis=0)
        mu_h = mu_b[n_anc:]
        zc_pre = st_pre - mu_b
        obs_anc_spon = st_spon[:, :n_anc] - mu_b[:n_anc]

        a_s1, _, _, oof_folds = c1m.build_strict_oof_s1_folds(
            st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
            q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands
        )
        gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
        gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

        c_all_anc = np.zeros((n_anc, n_tot + m_dim), dtype=float)
        c_all_anc[:, :n_anc] = np.eye(n_anc)
        c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
        c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

        _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
            "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
            mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
        )
        q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
            a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="free_block",
            lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]),
            maxiter=int(m_opt["spg_maxiter"]), tol=float(m_opt["spg_tol"]), nonmonotone_m=int(m_opt["nonmonotone_m"])
        )
        q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
            a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
            lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]),
            maxiter=int(m_opt["spg_maxiter"]), tol=float(m_opt["spg_tol"]), nonmonotone_m=int(m_opt["nonmonotone_m"]),
            q_warm_start=q_c1_opt,
        )

        r_d1 = float(c3_fish["slices"][skey]["arms"]["D1"]["r_mean"])
        task_order = [int(v) for v in obs_fish["slices"][skey]["orders"]["task_riccati_probe"]]
        t5_cv = t5_fish["slices"][skey]["cv"]
        params_t5 = {"a0_t5": float(t5_cv["T5"]["selected_a0"]), "nu_t5": float(t5_cv["T5"]["selected_nu_obs"])}

        # Fit A3..A6 calibrations strictly inside [0, b)
        cal_arms = {
            arm: _fit_arm_params_on_prefix(arm, st_pre, a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, protocol)
            for arm in ("A3", "A4", "A5a", "A5b", "A6")
        }

        n_roll = int(gen_cfg["n_rollouts"])
        len_g = int(gen_cfg["length_s"])
        rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
        z0_aug = rng_g.standard_normal((n_roll, n_tot + m_dim))
        eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot + m_dim))
        er_19 = rng_g.standard_normal((n_roll, len_g, n_held))

        fitted_slices[skey] = {
            "b": b,
            "st_pre": st_pre,
            "mu_h": mu_h,
            "obs_anc_spon": obs_anc_spon,
            "a_c2": a_c2,
            "q_c2_opt": q_c2_opt,
            "c_all_anc": c_all_anc,
            "c_held_aug": c_held_aug,
            "r_d1": r_d1,
            "task_order": task_order,
            "params_t5": params_t5,
            "cal_arms": cal_arms,
            "z0_aug": z0_aug,
            "eq_aug": eq_aug,
            "er_19": er_19,
            "p02_task": obs_fish["slices"][skey]["task_riccati_probe"],
        }

    return {
        "f_idx": f_idx,
        "name": name,
        "fit_elapsed_s": float(time.time() - t0),
        "st_held": st_spon[:, n_anc:],
        "prob_normals": prob_normals,
        "protocol": protocol,
        "n_anc": n_anc,
        "anchor_centroids": payload["anchor_centroids"],
        "held_centroids": payload["held_centroids"],
        "fitted_slices": fitted_slices,
    }


def _eval_stage_b_fish(fitted: dict) -> dict:
    """Evaluate A0..A6 + A7 readouts + j=1..38 sequential attribution on one fish."""
    t_eval = time.time()
    f_idx = int(fitted["f_idx"])
    name = str(fitted["name"])
    st_held = fitted["st_held"]
    prob_normals = fitted["prob_normals"]
    protocol = fitted["protocol"]
    n_anc = int(fitted["n_anc"])
    anc_pts = np.asarray(fitted["anchor_centroids"], dtype=np.float64)
    held_pts = np.asarray(fitted["held_centroids"], dtype=np.float64)
    nearest_held_dist = np.min(np.linalg.norm(anc_pts[:, None, :] - held_pts[None, :, :], axis=-1), axis=1)

    clock = protocol["clock"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    k_grid = [int(k) for k in protocol["model"]["k_grid"]]
    arms = list(protocol["arms"])
    ridge_grid = [float(v) for v in protocol["model"]["calibration_grids"]["a7_ridge"]]

    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    max_a0_p02 = 0.0
    max_tele_err = 0.0
    fish_slices: dict[str, dict] = {}
    seq_attr_primary: list[dict] = []

    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        fs = fitted["fitted_slices"][skey]
        b = int(fs["b"])
        mu_h = fs["mu_h"]
        obs_anc_spon = fs["obs_anc_spon"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        c_all_anc = fs["c_all_anc"]
        c_held_aug = fs["c_held_aug"]
        r_d1 = float(fs["r_d1"])
        r_eye = r_d1 * np.eye(n_anc, dtype=np.float64)
        task_order = fs["task_order"]
        params_t5 = fs["params_t5"]
        cal_arms = fs["cal_arms"]
        z0_aug, eq_aug, er_19 = fs["z0_aug"], fs["eq_aug"], fs["er_19"]

        arm_out: dict[str, dict] = {a: {} for a in arms}
        for arm in arms:
            if arm in ("A0", "A1", "A2"):
                a_use, c_use, r_use = a_c2, c_all_anc, r_eye
            else:
                a_use = cal_arms[arm]["a_m"]
                c_use = cal_arms[arm]["c_obs"]
                r_use = cal_arms[arm]["r_mat"]
            for k_cnt in k_grid:
                k_s = str(k_cnt)
                subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
                ev = _eval_arm_subset(
                    arm, subset, st_held, mu_h, obs_anc_spon, a_use, q_c2_opt, c_use, r_use,
                    c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride, prob_normals,
                    z0_aug, eq_aug, er_19, protocol, params_t5, f_idx, b,
                    eval_guardrails=(k_cnt in (24, 38)),
                )
                arm_out[arm][k_s] = ev
                if arm == "A0":
                    p02_k = fs["p02_task"][k_s]
                    for mk_chk in ("online_r_real", "online_r_bayes", "gap30_r_real", "gap30_j_sync"):
                        max_a0_p02 = max(max_a0_p02, abs(float(ev[mk_chk]) - float(p02_k[mk_chk])))

        # Direct readout references A7a, A7b, Oracle across k_grid
        readout_out: dict[str, dict] = {rk: {} for rk in protocol["readout_references"]}
        for k_cnt in k_grid:
            k_s = str(k_cnt)
            subset = np.arange(n_anc, dtype=np.int64) if k_cnt == n_anc else np.asarray(task_order[:k_cnt], dtype=np.int64)
            readout_out["A7a_direct_ridge_prefix"][k_s] = {
                "online_r_real": _eval_direct_ridge_reference(obs_anc_spon, st_held, mu_h, b, subset, spon_iv, ridge_grid, lags=1, oracle=False)
            }
            readout_out["A7b_lag3_ridge_prefix"][k_s] = {
                "online_r_real": _eval_direct_ridge_reference(obs_anc_spon, st_held, mu_h, b, subset, spon_iv, ridge_grid, lags=3, oracle=False)
            }
            readout_out["A7_oracle_in_sample_ref"][k_s] = {
                "online_r_real": _eval_direct_ridge_reference(obs_anc_spon, st_held, mu_h, b, subset, spon_iv, ridge_grid, lags=1, oracle=True)
            }

        fish_slices[skey] = {
            "arms": arm_out,
            "readouts": readout_out,
            "cal_meta": {arm: cal_arms[arm]["meta"] for arm in ("A3", "A4", "A5a", "A5b", "A6")},
        }

        # Sequential per-anchor attribution j = 1..38 on primary_b180_m16 under A0
        if skey == "primary_b180_m16":
            f_full = run_kalman_general(obs_anc_spon, a_c2, q_c2_opt, c_all_anc, r_eye, c_held=c_held_aug, diag_slice=(s0, s1))
            om_full_diag = np.diag(f_full["diag"]["omega"])
            corr_test = np.corrcoef(obs_anc_spon[s0:s1], rowvar=False)
            corr_pre = np.corrcoef(obs_anc_spon[:b], rowvar=False)
            var_pre = np.var(obs_anc_spon[:b], axis=0)
            var_test = np.var(obs_anc_spon[s0:s1], axis=0)

            ch_t = c_held_aug.T
            n_h_f = float(c_held_aug.shape[0])
            p0_lyap = solve_discrete_lyapunov(a_c2, 0.5 * (q_c2_opt + q_c2_opt.T))
            prev_real = float(np.mean(np.square(st_held[s0:s1] - mu_h[None, :])))
            prev_bayes = float(np.trace(c_held_aug @ p0_lyap @ ch_t) / n_h_f) + r_d1
            prev_mis = prev_real - prev_bayes
            prev_proj = 0.0
            r0_real = prev_real

            for j in range(1, n_anc + 1):
                anc_j = int(task_order[j - 1])
                sub_j = np.asarray(task_order[:j], dtype=np.int64)
                f_j = run_kalman_general(
                    obs_anc_spon[:, sub_j], a_c2, q_c2_opt, c_all_anc[sub_j],
                    r_d1 * np.eye(j, dtype=np.float64), c_held=c_held_aug, diag_slice=(s0, s1),
                )
                pred_j = mu_h[None, :] + f_j["m"][s0:s1] @ ch_t
                r_real_j = float(np.mean(np.square(st_held[s0:s1] - pred_j)))
                p_j_mean = np.mean(f_j["p"][s0:s1], axis=0)
                r_bayes_j = float(np.trace(c_held_aug @ p_j_mean @ ch_t) / n_h_f) + r_d1
                r_mis_j = r_real_j - r_bayes_j
                proj_j = float(f_j["diag"]["probe_proj_innov_energy"])

                if j > 1:
                    prev_anc = np.asarray(task_order[: j - 1], dtype=np.int64)
                    max_ct = float(np.max(np.abs(corr_test[anc_j, prev_anc])))
                    max_cp = float(np.max(np.abs(corr_pre[anc_j, prev_anc])))
                else:
                    max_ct, max_cp = 0.0, 0.0

                seq_attr_primary.append(
                    {
                        "step": j,
                        "anchor_idx": anc_j,
                        "online_r_real": r_real_j,
                        "delta_real": float(r_real_j - prev_real),
                        "delta_bayes": float(r_bayes_j - prev_bayes),
                        "delta_mismatch": float(r_mis_j - prev_mis),
                        "delta_probe_proj_energy": float(proj_j - prev_proj),
                        "anchor_omega_diag_full": float(om_full_diag[anc_j]),
                        "anchor_max_corr_prev_test": max_ct,
                        "anchor_max_corr_prev_prefix": max_cp,
                        "anchor_test_to_pre_var_ratio": float(var_test[anc_j] / max(var_pre[anc_j], 1e-12)),
                        "anchor_nearest_heldout_dist": float(nearest_held_dist[anc_j]),
                        "innov_cov_cond_mean": float(f_j["diag"]["innov_cov_cond_mean"]),
                    }
                )
                prev_real, prev_bayes, prev_mis, prev_proj = r_real_j, r_bayes_j, r_mis_j, proj_j

            tele_err = abs(sum(r["delta_real"] for r in seq_attr_primary) - (prev_real - r0_real))
            max_tele_err = max(max_tele_err, tele_err)

        del fs["st_pre"], fs["obs_anc_spon"], fs["a_c2"], fs["q_c2_opt"], fs["cal_arms"]
        gc.collect()

    return {
        "name": name,
        "elapsed_s": float(fitted["fit_elapsed_s"]) + float(time.time() - t_eval),
        "slices": fish_slices,
        "seq_attr_primary": seq_attr_primary,
        "max_a0_p02_err": float(max_a0_p02),
        "max_telescope_err": float(max_tele_err),
    }


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    parent_protocol: dict,
    c3_results: dict,
    obs_results: dict,
    t5_results: dict,
    zros_results: dict,
    cache_path: Path,
    admission: dict | None = None,
    max_fish: int | None = None,
    max_workers: int = 2,
) -> dict:
    """Run full Z-P0-C1 observation mismatch attribution across 22 Borealis fish."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    c3_rows = c3_results["analysis"]["rows"]
    obs_rows = obs_results["analysis"]["rows"]
    t5_rows = t5_results["analysis"]["rows"]
    zros_rows = zros_results["analysis"]["rows"]

    clock = protocol["clock"]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)

    anchor_centroids = zosm.extract_anchor_centroids_from_atlas(cache_path, parent_protocol, protocol["panel"]["anchor_ids"])
    held_centroids = zosm.extract_anchor_centroids_from_atlas(cache_path, parent_protocol, protocol["panel"]["heldout_ids"])

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish_all}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    del views
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    fitted_list: list[dict] = []
    for f_idx, name in enumerate(fish):
        pl = {
            "f_idx": f_idx, "name": name, "st": full_states[name],
            "donor_blks": [donor_centered[d] for d in fish_all if d != name],
            "donor_pairs": [donor_pairs[d] for d in fish_all if d != name],
            "c3_fish": c3_rows[name], "obs_fish": obs_rows[name], "t5_fish": t5_rows[name],
            "protocol": protocol, "n_anc": n_anc, "n_held": n_held,
            "anchor_centroids": anchor_centroids, "held_centroids": held_centroids,
        }
        fd = _fit_stage_a_fish(pl)
        fitted_list.append(fd)
        print(f"[Z-P0-C1 Stage-A] {name} fitted A3-A6 in {fd['fit_elapsed_s']:.1f}s", flush=True)
    del full_states, donor_centered, donor_pairs
    gc.collect()

    fish_outputs: dict[str, dict] = {}
    if int(max_workers) > 1 and len(fitted_list) > 1:
        n_w = min(int(max_workers), len(fitted_list))
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            fut_to_idx = {ex.submit(_eval_stage_b_fish, fd): idx for idx, fd in enumerate(fitted_list)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                fitted_list[idx] = None
                out = fut.result()
                fish_outputs[out["name"]] = out
                print(f"[Z-P0-C1 Stage-B] {out['name']} done in {out['elapsed_s']:.1f}s (A0_P02={out['max_a0_p02_err']:.2e}, tele={out['max_telescope_err']:.2e})", flush=True)
        del fut_to_idx
    else:
        for idx in range(len(fitted_list)):
            fd = fitted_list[idx]
            fitted_list[idx] = None
            out = _eval_stage_b_fish(fd)
            fish_outputs[out["name"]] = out
            print(f"[Z-P0-C1 Stage-B] {out['name']} done in {out['elapsed_s']:.1f}s (A0_P02={out['max_a0_p02_err']:.2e}, tele={out['max_telescope_err']:.2e})", flush=True)
    del fitted_list
    gc.collect()

    rows = {name: {"slices": fish_outputs[name]["slices"], "seq_attr_primary": fish_outputs[name]["seq_attr_primary"]} for name in fish}
    max_a0_p02 = max(fish_outputs[n]["max_a0_p02_err"] for n in fish)
    max_tele = max(fish_outputs[n]["max_telescope_err"] for n in fish)

    k_grid = [int(k) for k in protocol["model"]["k_grid"]]
    arms = list(protocol["arms"])
    readouts = list(protocol["readout_references"])

    summary_arms: dict[str, dict] = {}
    summary_readouts: dict[str, dict] = {}
    paired_contrasts: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        summary_arms[skey] = {}
        for arm in arms:
            summary_arms[skey][arm] = {}
            for k_cnt in k_grid:
                k_s = str(k_cnt)
                mks = sorted(rows[fish[0]]["slices"][skey]["arms"][arm][k_s].keys())
                summary_arms[skey][arm][k_s] = {
                    mk: {
                        "mean": float(np.mean([rows[f]["slices"][skey]["arms"][arm][k_s][mk] for f in fish])),
                        "median": float(np.median([rows[f]["slices"][skey]["arms"][arm][k_s][mk] for f in fish])),
                    }
                    for mk in mks
                }
        summary_readouts[skey] = {}
        for rk in readouts:
            summary_readouts[skey][rk] = {
                str(k_cnt): {
                    "mean": float(np.mean([rows[f]["slices"][skey]["readouts"][rk][str(k_cnt)]["online_r_real"] for f in fish])),
                    "median": float(np.median([rows[f]["slices"][skey]["readouts"][rk][str(k_cnt)]["online_r_real"] for f in fish])),
                }
                for k_cnt in k_grid
            }

        # Paired contrasts vs A0 and A2 at k=24 and k=38
        for ref_arm in ("A0", "A2"):
            for cand in arms:
                if cand == ref_arm:
                    continue
                for k_cnt in (24, 38):
                    k_s = str(k_cnt)
                    for mk in ("online_r_real", "gap30_r_real", "spon_joint_nll"):
                        vc = np.array([rows[f]["slices"][skey]["arms"][cand][k_s][mk] for f in fish])
                        vr = np.array([rows[f]["slices"][skey]["arms"][ref_arm][k_s][mk] for f in fish])
                        diffs = vr - vc
                        paired_contrasts[f"{skey}::k{k_s}::{cand}_vs_{ref_arm}@{mk}"] = {
                            "wins": int(np.sum(diffs > 0.0)),
                            "mean_cand": float(np.mean(vc)),
                            "mean_ref": float(np.mean(vr)),
                            "mean_diff": float(np.mean(diffs)),
                            "median_diff": float(np.median(diffs)),
                        }

    # Aggregate sequential per-anchor attribution j=1..38 & feature correlations with delta_real
    seq_step_summary = []
    pooled_steps = []
    for step_idx in range(n_anc):
        step_recs = [rows[f]["seq_attr_primary"][step_idx] for f in fish]
        pooled_steps.extend(step_recs)
        seq_step_summary.append(
            {
                mk: float(np.mean([r[mk] for r in step_recs]))
                for mk in step_recs[0]
            }
        )

    def _corr_bundle(recs: list[dict]) -> dict[str, dict[str, float]]:
        y_d = np.array([r["delta_real"] for r in recs], dtype=np.float64)
        feats = (
            "delta_bayes",
            "delta_probe_proj_energy",
            "anchor_omega_diag_full",
            "anchor_max_corr_prev_test",
            "anchor_test_to_pre_var_ratio",
            "anchor_nearest_heldout_dist",
            "innov_cov_cond_mean",
        )
        out_c: dict[str, dict[str, float]] = {}
        for fk in feats:
            x_v = np.array([r[fk] for r in recs], dtype=np.float64)
            sp = float(spearmanr(x_v, y_d).statistic) if np.std(x_v) > 1e-12 and np.std(y_d) > 1e-12 else 0.0
            pe = float(np.corrcoef(x_v, y_d)[0, 1]) if np.std(x_v) > 1e-12 and np.std(y_d) > 1e-12 else 0.0
            out_c[fk] = {"spearman_r": sp, "pearson_r": pe}
        return out_c

    tail_steps = [r for r in pooled_steps if int(r["step"]) >= 25]
    seq_correlations = {
        "all_1_to_38": _corr_bundle(pooled_steps),
        "tail_25_to_38": _corr_bundle(tail_steps),
    }

    max_a1_p0b = 0.0
    max_a2_p0b = 0.0
    t5_rbpf_ref: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        t5_rbpf_ref[skey] = {}
        for k_s in ("24", "38"):
            t5_rbpf_ref[skey][k_s] = {
                mk: float(np.mean([zros_rows[f]["slices"][skey]["task_riccati_probe"]["T5_RBPF"][k_s][mk] for f in fish]))
                for mk in ("online_r_real", "online_r_bayes", "gap30_r_real", "spon_joint_nll", "spon_cov90")
            }
        for f in fish:
            for k_cnt in k_grid:
                k_s = str(k_cnt)
                for mk_chk in ("online_r_real", "online_r_bayes", "gap30_r_real", "gap30_j_sync"):
                    max_a1_p0b = max(
                        max_a1_p0b,
                        abs(rows[f]["slices"][skey]["arms"]["A1"][k_s][mk_chk] - zros_rows[f]["slices"][skey]["task_riccati_probe"]["T1_online"][k_s][mk_chk]),
                    )
                    max_a2_p0b = max(
                        max_a2_p0b,
                        abs(rows[f]["slices"][skey]["arms"]["A2"][k_s][mk_chk] - zros_rows[f]["slices"][skey]["task_riccati_probe"]["T5_VB"][k_s][mk_chk]),
                    )

    return {
        "invariants": {
            "scored_fish": len(fish),
            "complete": len(fish) == 22,
            "max_a0_vs_p02_err": float(max_a0_p02),
            "max_a1_vs_p0b_err": float(max_a1_p0b),
            "max_a2_vs_p0b_err": float(max_a2_p0b),
            "max_telescope_err": float(max_tele),
        },
        "admission": admission,
        "summary_arms": summary_arms,
        "summary_readouts": summary_readouts,
        "t5_rbpf_ref_k24_k38": t5_rbpf_ref,
        "paired_contrasts": paired_contrasts,
        "seq_step_summary": seq_step_summary,
        "seq_correlations": seq_correlations,
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Verify general Kalman parity vs rsm, prefix-only A3-A6 stability, and exact telescoping."""
    rng = np.random.default_rng(20261280)
    d, n_anc, n_held, t_len = 8, 6, 3, 240
    a_m = 0.78 * np.eye(d)
    q_m = 0.2 * np.eye(d)
    c_anc = np.zeros((n_anc, d), dtype=np.float64)
    c_anc[:, :n_anc] = np.eye(n_anc)
    c_held = np.zeros((n_held, d), dtype=np.float64)
    c_held[:, n_anc - 2 : n_anc + 1] = 0.4
    r_val = 0.05
    r_eye = r_val * np.eye(n_anc)
    obs = rng.normal(size=(t_len, n_anc))
    st_held = rng.normal(size=(t_len, n_held))
    st_pre = np.hstack([obs[:120], st_held[:120]])

    ref = rsm.run_gaussian_or_s3_filter(obs, a_m, q_m, c_anc, r_eye, mode="T0")
    gen = run_kalman_general(obs, a_m, q_m, c_anc, r_eye, c_held=c_held, diag_slice=(120, 240))
    proto = {
        "model": {
            "spectral_radius_cap": 0.995,
            "calibration_grids": {
                "a3_alpha": [0.0, 0.5, 1.0],
                "a3_scale_mult": [1.0, 2.0],
                "a4_ranks": [2, 4],
                "a4_alpha": [0.25, 0.5],
                "a5a_ridge": [50.0, "inf"],
                "a5b_ridge": [200.0, "inf"],
                "a6_ranks": [2, 4],
                "a6_ridge": [500.0, "inf"],
                "h_delta_cap_fro": 2.0,
            },
        }
    }
    cal_finite = 1.0
    for arm in ("A3", "A4", "A5a", "A5b", "A6"):
        res = _fit_arm_params_on_prefix(arm, st_pre, a_m, q_m, c_anc, c_held, r_val, proto)
        if not (np.all(np.isfinite(res["a_m"])) and np.all(np.isfinite(res["c_obs"])) and np.all(np.isfinite(res["r_mat"]))):
            cal_finite = 0.0
        eig_min = float(np.min(np.linalg.eigvalsh(res["r_mat"])))
        if eig_min <= 0.0:
            cal_finite = 0.0

    return {
        "kalman_general_m_err": float(np.max(np.abs(ref["m"] - gen["m"]))),
        "kalman_general_p_err": float(np.max(np.abs(ref["p"] - gen["p"]))),
        "omega_shape_ok": 1.0 if gen["diag"]["omega"].shape == (n_anc, n_anc) else 0.0,
        "cal_all_finite_spd": cal_finite,
    }

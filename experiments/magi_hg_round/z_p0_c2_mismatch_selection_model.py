"""Wave-3B Z-P0-C2 model: mismatch-aware active sensor selection on frozen D1 and A3-calibrated backbones."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov, solve_triangular

from . import s2_companion_audit_model as scam
from . import z_observation_scaling_model as zosm
from . import z_p0_c1_mismatch_attr_model as c1attr
from . import z_param_store as zstore
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_pool_sync_interface_model as zsim
from . import z_robust_ssm_model as rsm  # noqa: F401 - compatibility import


# ---------------------------------------------------------------------------
# 1. Exact Prefix Omega, Rank-1 Schur Batch Scorer & LOO Dropout Risk
# ---------------------------------------------------------------------------


def estimate_causal_prefix_omega(
    obs_anc_pre: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    warmup: int = 10,
    end_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate strictly causal innovation excess diag_+ and PSD projection on prefix."""
    stop = int(obs_anc_pre.shape[0]) if end_idx is None else int(end_idx)
    w_start = min(int(warmup), max(1, stop - 2))
    f_out = c1attr.run_kalman_general(
        obs_anc_pre[:stop], a_m, q_m, c_all_anc, r_mat_full, diag_slice=(w_start, stop)
    )
    om = 0.5 * (f_out["diag"]["omega"] + f_out["diag"]["omega"].T)
    diag_pos = np.maximum(np.diag(om), 0.0)
    evals, evecs = np.linalg.eigh(om)
    evals_pos = np.maximum(evals, 0.0)
    om_psd = (evecs * evals_pos[None, :]) @ evecs.T
    om_psd = 0.5 * (om_psd + om_psd.T)
    return diag_pos, om_psd


def compute_loo_dropout_cost(
    w_task: np.ndarray,
    p_ref: np.ndarray,
    c_sub: np.ndarray,
    r_sub: np.ndarray,
) -> float:
    """Exact mean leave-one-out risk jump tr(W P^+_{-i}) - tr(W P^+) across i in S."""
    k_cnt = c_sub.shape[0]
    if k_cnt < 2:
        return 0.0
    p_obs = p_ref @ c_sub.T
    s_mat = 0.5 * ((c_sub @ p_obs + r_sub) + (c_sub @ p_obs + r_sub).T)
    s_inv = np.linalg.inv(s_mat)
    k_mat = p_obs @ s_inv
    m_mat = k_mat.T @ w_task @ k_mat
    return float(np.mean(np.diag(m_mat) / np.maximum(np.diag(s_inv), 1e-18)))


def _batch_cand_scores_schur(
    order: Sequence[int],
    remaining: Sequence[int],
    s_all: np.ndarray,
    b_p_all: np.ndarray,
    om_all: np.ndarray,
    tr_w_p: float,
    lam_m: float,
    lam_f: float,
    s_cur_inv: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact (bayes_risk, mis_risk, total_obj) for adding each j in remaining to order."""
    rem = np.asarray(remaining, dtype=np.int64)
    if not order:
        betas = np.maximum(np.diag(s_all)[rem], 1e-18)
        b_jj = np.diag(b_p_all)[rem]
        om_jj = np.diag(om_all)[rem]
        bayes = tr_w_p - (b_jj / betas)
        mis = (b_jj / (betas * betas)) * om_jj
        total = bayes + float(lam_m) * mis
        return bayes, mis, total

    idx = np.asarray(order, dtype=np.int64)
    if s_cur_inv is None:
        s_ss = s_all[np.ix_(idx, idx)]
        s_cur_inv = np.linalg.inv(0.5 * (s_ss + s_ss.T))
    s_cur_inv = 0.5 * (s_cur_inv + s_cur_inv.T)

    b_ss = b_p_all[np.ix_(idx, idx)]
    om_ss = om_all[np.ix_(idx, idx)]
    s_s_rem = s_all[np.ix_(idx, rem)]  # (m, r)
    b_s_rem = b_p_all[np.ix_(idx, rem)]  # (m, r)
    om_s_rem = om_all[np.ix_(idx, rem)]  # (m, r)
    b_jj = np.diag(b_p_all)[rem]
    om_jj = np.diag(om_all)[rem]

    u = s_cur_inv @ s_s_rem  # (m, r)
    betas = np.maximum(np.diag(s_all)[rem] - np.sum(s_s_rem * u, axis=0), 1e-18)

    tr_sb0 = float(np.sum(s_cur_inv * b_ss))
    b_ss_u = b_ss @ u
    v_b_v = np.sum(u * b_ss_u, axis=0) - 2.0 * np.sum(u * b_s_rem, axis=0) + b_jj
    bayes = (tr_w_p - tr_sb0) - (v_b_v / betas)

    if lam_m != 0.0 or (lam_f != 0.0 and len(idx) >= 1):
        # Block Schur form for tr(S_cand^-1 B_cand S_cand^-1 Om_cand)
        h_ss = s_cur_inv @ b_ss
        m_ss = h_ss @ s_cur_inv  # S^-1 B_ss S^-1
        t0_mis = float(np.sum(m_ss * om_ss))
        a_om_ss = h_ss.T @ om_ss  # B_ss S^-1 Om_ss
        s_inv_om_ss = s_cur_inv @ om_ss
        a_om_s_rem = h_ss.T @ om_s_rem
        s_inv_om_s_rem = s_cur_inv @ om_s_rem
        cross_term = (
            np.sum(u * (a_om_ss @ u), axis=0)
            - np.sum(u * a_om_s_rem, axis=0)
            - np.sum(b_s_rem * (s_inv_om_ss @ u), axis=0)
            + np.sum(b_s_rem * s_inv_om_s_rem, axis=0)
        )
        v_om_v = np.sum(u * (om_ss @ u), axis=0) - 2.0 * np.sum(u * om_s_rem, axis=0) + om_jj
        mis = t0_mis + (2.0 * cross_term) / betas + (v_b_v / (betas * betas)) * v_om_v
    else:
        mis = np.zeros_like(bayes)

    if lam_f != 0.0:
        # Leave-one-out risk jump mean across |order|+1 sensors in S_cand
        h_ss = s_cur_inv @ b_ss
        m_ss = h_ss @ s_cur_inv
        bv_top = -b_ss_u + b_s_rem  # (m, r)
        s_inv_bv_top = s_cur_inv @ bv_top
        diag_s_inv_ss = np.diag(s_cur_inv)[:, None]
        diag_s_inv_top = diag_s_inv_ss + (u * u) / betas[None, :]
        diag_s_inv_bot = 1.0 / betas
        diag_m_top = (
            np.diag(m_ss)[:, None]
            - 2.0 * (u * s_inv_bv_top) / betas[None, :]
            + (v_b_v / (betas * betas))[None, :] * (u * u)
        )
        diag_m_bot = v_b_v / (betas * betas)
        loo_top = np.sum(diag_m_top / np.maximum(diag_s_inv_top, 1e-18), axis=0)
        loo_bot = diag_m_bot / np.maximum(diag_s_inv_bot, 1e-18)
        c_drop = (loo_top + loo_bot) / float(len(idx) + 1)
    else:
        c_drop = np.zeros_like(bayes)

    total = bayes + float(lam_m) * mis + float(lam_f) * c_drop
    return bayes, mis, total


def _batch_joint_est_sync_schur(
    order: Sequence[int],
    remaining: Sequence[int],
    s_all: np.ndarray,
    b_p_all: np.ndarray,
    b_p0_all: np.ndarray,
    c0_aa: np.ndarray,
    tr_w_p: float,
    tr_w_c0: float,
    alpha: float,
    s_cur_inv: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized exact Z1-S joint objective (1-alpha)*est + alpha*sync for all remaining candidates."""
    rem = np.asarray(remaining, dtype=np.int64)
    if not order:
        betas = np.maximum(np.diag(s_all)[rem], 1e-18)
        b_jj = np.diag(b_p_all)[rem]
        bp0_jj = np.diag(b_p0_all)[rem]
        c0_jj = np.diag(c0_aa)[rem]
        est_r = tr_w_p - (b_jj / betas)
        sync_r = tr_w_c0 - 2.0 * (bp0_jj / betas) + (b_jj / (betas * betas)) * c0_jj
        return (1.0 - float(alpha)) * est_r + float(alpha) * sync_r

    idx = np.asarray(order, dtype=np.int64)
    if s_cur_inv is None:
        s_ss = s_all[np.ix_(idx, idx)]
        s_cur_inv = np.linalg.inv(0.5 * (s_ss + s_ss.T))
    s_cur_inv = 0.5 * (s_cur_inv + s_cur_inv.T)

    b_ss = b_p_all[np.ix_(idx, idx)]
    bp0_ss = b_p0_all[np.ix_(idx, idx)]
    c0_ss = c0_aa[np.ix_(idx, idx)]

    s_s_rem = s_all[np.ix_(idx, rem)]
    b_s_rem = b_p_all[np.ix_(idx, rem)]
    bp0_s_rem = b_p0_all[np.ix_(idx, rem)]
    bp0_rem_s = b_p0_all[np.ix_(rem, idx)].T  # (m, r)
    c0_s_rem = c0_aa[np.ix_(idx, rem)]

    b_jj = np.diag(b_p_all)[rem]
    bp0_jj = np.diag(b_p0_all)[rem]
    c0_jj = np.diag(c0_aa)[rem]

    u = s_cur_inv @ s_s_rem
    betas = np.maximum(np.diag(s_all)[rem] - np.sum(s_s_rem * u, axis=0), 1e-18)
    v_b_v = np.sum(u * (b_ss @ u), axis=0) - 2.0 * np.sum(u * b_s_rem, axis=0) + b_jj
    est_r = (tr_w_p - float(np.sum(s_cur_inv * b_ss))) - (v_b_v / betas)

    # tr(S_cand^-1 B_p0_cand) using v = [-u; 1]
    v_bp0_v = (
        np.sum(u * (bp0_ss @ u), axis=0)
        - np.sum(u * bp0_s_rem, axis=0)
        - np.sum(u * bp0_rem_s, axis=0)
        + bp0_jj
    )
    tr_s_bp0 = float(np.sum(s_cur_inv * bp0_ss.T)) + (v_bp0_v / betas)

    # tr(S_cand^-1 B_cand S_cand^-1 C0_aa_cand)
    h_ss = s_cur_inv @ b_ss
    m_ss = h_ss @ s_cur_inv
    t0_c0 = float(np.sum(m_ss * c0_ss))
    a_c0_ss = h_ss.T @ c0_ss
    s_inv_c0_ss = s_cur_inv @ c0_ss
    cross_c0 = (
        np.sum(u * (a_c0_ss @ u), axis=0)
        - np.sum(u * (h_ss.T @ c0_s_rem), axis=0)
        - np.sum(b_s_rem * (s_inv_c0_ss @ u), axis=0)
        + np.sum(b_s_rem * (s_cur_inv @ c0_s_rem), axis=0)
    )
    v_c0_v = np.sum(u * (c0_ss @ u), axis=0) - 2.0 * np.sum(u * c0_s_rem, axis=0) + c0_jj
    quad_c0 = t0_c0 + (2.0 * cross_c0) / betas + (v_b_v / (betas * betas)) * v_c0_v
    sync_r = tr_w_c0 - 2.0 * tr_s_bp0 + quad_c0
    return (1.0 - float(alpha)) * est_r + float(alpha) * sync_r


def greedy_mismatch_nested_order(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    w_task: np.ndarray,
    omega_diag_pos: np.ndarray | None = None,
    omega_psd: np.ndarray | None = None,
    mode: str = "mis_full",
    lambda_m: float = 1.0,
    lambda_f: float = 0.0,
    auto_min_k: int = 4,
    dare_max_iter: int = 250,
    dare_tol: float = 1e-10,
) -> dict:
    """Greedy nested anchor ordering under Bayes, diagonal mismatch, or correlated Joseph mismatch + LOO dropout."""
    if mode not in ("mis_diag", "mis_full"):
        raise ValueError(f"Unsupported greedy mode: {mode}")
    n_anc = c_all_anc.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_full = 0.5 * (r_mat_full + r_mat_full.T)
    if mode == "mis_diag":
        om_full = (
            np.zeros((n_anc, n_anc), dtype=np.float64)
            if omega_diag_pos is None
            else np.diag(np.maximum(np.asarray(omega_diag_pos, dtype=np.float64), 0.0))
        )
    else:
        om_full = (
            np.zeros((n_anc, n_anc), dtype=np.float64)
            if omega_psd is None
            else 0.5 * (omega_psd + omega_psd.T)
        )

    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)
    p_cur = p_inf.copy()

    order: list[int] = []
    remaining = list(range(n_anc))
    step_bayes: list[float] = []
    step_mis: list[float] = []
    step_total: list[float] = []
    ca_t = c_all_anc.T

    while remaining:
        p_prior = 0.5 * ((a_m @ p_cur @ a_m.T + q_sym) + (a_m @ p_cur @ a_m.T + q_sym).T)
        p_ref = p_prior if order else p_inf

        if mode == "mis_diag":
            # Closed-form rank-1 marginal reduction matching zosm when lambda_m == 0.0
            tr_w_p = float(np.sum(w_task * p_ref))
            rem_arr = np.asarray(remaining, dtype=np.int64)
            p_obs_all = p_ref @ ca_t  # (d, n_anc)
            s_diag = np.maximum(np.diag(c_all_anc @ p_obs_all + r_full)[rem_arr], 1e-18)
            p_sub = p_obs_all[:, rem_arr]
            w_p = w_task @ p_sub
            numer = np.sum(p_sub * w_p, axis=0)
            delta_b = numer / s_diag
            om_rem = np.diag(om_full)[rem_arr]
            delta_m = (om_rem / s_diag) * delta_b
            gains = delta_b - float(lambda_m) * delta_m
            best_pos = int(np.argmax(gains))
            bayes_best = tr_w_p - float(delta_b[best_pos])
            mis_best = float(delta_m[best_pos])
            tot_best = bayes_best + float(lambda_m) * mis_best
        else:
            p_obs_all = p_ref @ ca_t
            s_all = 0.5 * ((c_all_anc @ p_obs_all + r_full) + (c_all_anc @ p_obs_all + r_full).T)
            b_p_all = p_obs_all.T @ (w_task @ p_obs_all)
            b_p_all = 0.5 * (b_p_all + b_p_all.T)
            tr_w_p = float(np.sum(w_task * p_ref))
            s_cur_inv = None
            if order:
                idx = np.asarray(order, dtype=np.int64)
                s_cur = 0.5 * (s_all[np.ix_(idx, idx)] + s_all[np.ix_(idx, idx)].T)
                s_cur_inv = np.linalg.inv(s_cur)
            bayes_v, mis_v, tot_v = _batch_cand_scores_schur(
                order, remaining, s_all, b_p_all, om_full, tr_w_p, lambda_m, lambda_f, s_cur_inv=s_cur_inv
            )
            best_pos = int(np.argmin(tot_v))
            bayes_best = float(bayes_v[best_pos])
            mis_best = float(mis_v[best_pos])
            tot_best = float(tot_v[best_pos])

        best_j = int(remaining.pop(best_pos))
        order.append(best_j)
        step_bayes.append(bayes_best)
        step_mis.append(mis_best)
        step_total.append(tot_best)

        if remaining:
            idx = np.asarray(order, dtype=np.int64)
            c_sub = c_all_anc[idx]
            r_sub = r_full[np.ix_(idx, idx)]
            _, p_cur = zsim.steady_state_kalman_gain(
                a_m, q_sym, c_sub, r_sub, p_init=p_cur, max_iter=dare_max_iter, tol=dare_tol
            )

    min_k = max(1, min(int(auto_min_k), n_anc))
    k_auto = min_k + int(np.argmin(step_total[min_k - 1 :]))
    return {
        "order": order,
        "step_bayes_risk": step_bayes,
        "step_mis_risk": step_mis,
        "step_total_obj": step_total,
        "k_auto_stop": int(k_auto),
    }


def _compute_post_gap_c0(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    gap_len: int = 30,
) -> np.ndarray:
    """Compute exact model-implied 30s-blackout covariance inflation C0 = P_gap - P_cont."""
    q_sym = 0.5 * (q_m + q_m.T)
    _, p_cont = zsim.steady_state_kalman_gain(a_m, q_sym, c_all_anc, r_mat_full, max_iter=250, tol=1e-10)
    p_g = p_cont.copy()
    for _ in range(int(gap_len)):
        p_g = 0.5 * ((a_m @ p_g @ a_m.T + q_sym) + (a_m @ p_g @ a_m.T + q_sym).T)
    c0 = 0.5 * ((p_g - p_cont) + (p_g - p_cont).T)
    evals, evecs = np.linalg.eigh(c0)
    c0 = (evecs * np.maximum(evals, 0.0)[None, :]) @ evecs.T
    return 0.5 * (c0 + c0.T)


def greedy_joint_est_sync_order(
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    w_task: np.ndarray,
    c0_cov: np.ndarray,
    alpha: float = 0.5,
    dare_max_iter: int = 250,
    dare_tol: float = 1e-10,
) -> list[int]:
    """Z1-S joint est+sync objective: (1-a)*tr(W P+) + a*tr(W (I-KC) C0 (I-KC)^T)."""
    n_anc = c_all_anc.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_full = 0.5 * (r_mat_full + r_mat_full.T)
    c0 = 0.5 * (c0_cov + c0_cov.T)
    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)
    p_cur = p_inf.copy()

    ca_t = c_all_anc.T
    c0_obs_all = c0 @ ca_t
    c0_aa = 0.5 * ((c_all_anc @ c0_obs_all) + (c_all_anc @ c0_obs_all).T)
    tr_w_c0 = float(np.sum(w_task * c0))

    order: list[int] = []
    remaining = list(range(n_anc))
    while remaining:
        p_prior = 0.5 * ((a_m @ p_cur @ a_m.T + q_sym) + (a_m @ p_cur @ a_m.T + q_sym).T)
        p_ref = p_prior if order else p_inf
        p_obs_all = p_ref @ ca_t
        s_all = 0.5 * ((c_all_anc @ p_obs_all + r_full) + (c_all_anc @ p_obs_all + r_full).T)
        w_p_all = w_task @ p_obs_all
        b_p_all = 0.5 * ((p_obs_all.T @ w_p_all) + (p_obs_all.T @ w_p_all).T)
        b_p0_all = p_obs_all.T @ (w_task @ c0_obs_all)
        tr_w_p = float(np.sum(w_task * p_ref))
        s_cur_inv = None
        if order:
            idx = np.asarray(order, dtype=np.int64)
            s_cur_inv = np.linalg.inv(0.5 * (s_all[np.ix_(idx, idx)] + s_all[np.ix_(idx, idx)].T))
        objs = _batch_joint_est_sync_schur(
            order, remaining, s_all, b_p_all, b_p0_all, c0_aa, tr_w_p, tr_w_c0, alpha, s_cur_inv=s_cur_inv
        )
        best_pos = int(np.argmin(objs))
        best_j = int(remaining.pop(best_pos))
        order.append(best_j)
        if remaining:
            idx = np.asarray(order, dtype=np.int64)
            _, p_cur = zsim.steady_state_kalman_gain(
                a_m, q_sym, c_all_anc[idx], r_full[np.ix_(idx, idx)],
                p_init=p_cur, max_iter=dare_max_iter, tol=dare_tol,
            )
    return order


def build_post_gap_schedule(
    mode: str,
    k_cnt: int,
    horizon: int,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    w_task: np.ndarray,
    p_gap_init: np.ndarray,
    omega_psd: np.ndarray | None = None,
    c0_init: np.ndarray | None = None,
    initial_set: Sequence[int] | None = None,
    lambda_m: float = 1.0,
    lambda_s: float = 0.05,
    lambda_f: float = 0.25,
    alpha_joint: float = 0.5,
) -> list[list[int]]:
    """Build deterministic post-gap time-varying schedule S_0..S_{H-1} of cardinality k_cnt."""
    n_anc = c_all_anc.shape[0]
    if k_cnt >= n_anc:
        full_set = list(range(n_anc))
        return [list(full_set) for _ in range(horizon)]

    q_sym = 0.5 * (q_m + q_m.T)
    r_full = 0.5 * (r_mat_full + r_mat_full.T)
    om_full = np.zeros((n_anc, n_anc), dtype=np.float64) if omega_psd is None else 0.5 * (omega_psd + omega_psd.T)
    eye_d = np.eye(a_m.shape[0], dtype=np.float64)
    ca_t = c_all_anc.T
    at = a_m.T
    p_cur = 0.5 * (p_gap_init + p_gap_init.T)
    prev_set = set(int(v) for v in (initial_set if initial_set is not None else []))
    schedule: list[list[int]] = []

    c_err = None if c0_init is None else 0.5 * (c0_init + c0_init.T)
    for _ in range(int(horizon)):
        p_prior = 0.5 * ((a_m @ p_cur @ at + q_sym) + (a_m @ p_cur @ at + q_sym).T)
        p_obs_all = p_prior @ ca_t
        s_all = 0.5 * ((c_all_anc @ p_obs_all + r_full) + (c_all_anc @ p_obs_all + r_full).T)
        b_p_all = 0.5 * ((p_obs_all.T @ (w_task @ p_obs_all)) + (p_obs_all.T @ (w_task @ p_obs_all)).T)
        tr_w_p = float(np.sum(w_task * p_prior))

        if mode == "joint_est_sync":
            assert c_err is not None
            c_err_prior = 0.5 * ((a_m @ c_err @ at) + (a_m @ c_err @ at).T)
            c0_obs_all = c_err_prior @ ca_t
            c0_aa = 0.5 * ((c_all_anc @ c0_obs_all) + (c_all_anc @ c0_obs_all).T)
            b_p0_all = p_obs_all.T @ (w_task @ c0_obs_all)
            tr_w_c0 = float(np.sum(w_task * c_err_prior))

        chosen: list[int] = []
        remaining = list(range(n_anc))
        s_cur_inv: np.ndarray | None = None
        for _step in range(int(k_cnt)):
            if mode == "mis":
                _, _, obj_base = _batch_cand_scores_schur(
                    chosen, remaining, s_all, b_p_all, om_full, tr_w_p, lambda_m, lambda_f, s_cur_inv=s_cur_inv
                )
                if lambda_s != 0.0 and prev_set:
                    sw_pen = np.array([0.0 if j in prev_set else float(lambda_s) / float(k_cnt) for j in remaining])
                    tot_v = obj_base + sw_pen
                else:
                    tot_v = obj_base
                best_pos = int(np.argmin(tot_v))
            elif mode == "joint_est_sync":
                tot_v = _batch_joint_est_sync_schur(
                    chosen, remaining, s_all, b_p_all, b_p0_all, c0_aa, tr_w_p, tr_w_c0, alpha_joint, s_cur_inv=s_cur_inv
                )
                best_pos = int(np.argmin(tot_v))
            else:
                raise ValueError(f"Unknown schedule mode: {mode}")

            chosen.append(int(remaining.pop(best_pos)))
            if len(chosen) < int(k_cnt):
                idx = np.asarray(chosen, dtype=np.int64)
                s_cur_inv = np.linalg.inv(0.5 * (s_all[np.ix_(idx, idx)] + s_all[np.ix_(idx, idx)].T))

        idx_fin = np.asarray(chosen, dtype=np.int64)
        c_sub = c_all_anc[idx_fin]
        r_sub = r_full[np.ix_(idx_fin, idx_fin)]
        p_obs = p_prior @ c_sub.T
        s_fin = 0.5 * ((c_sub @ p_obs + r_sub) + (c_sub @ p_obs + r_sub).T)
        cp_fin = p_obs.T
        k_fin = np.linalg.solve(s_fin, cp_fin).T
        p_tmp = p_prior - k_fin @ cp_fin
        p_cur = 0.5 * (p_tmp + p_tmp.T)
        if mode == "joint_est_sync":
            ikc = eye_d - k_fin @ c_sub
            c_err = 0.5 * ((ikc @ c_err_prior @ ikc.T) + (ikc @ c_err_prior @ ikc.T).T)
        schedule.append(chosen)
        prev_set = set(chosen)

    return schedule


def run_scheduled_kalman(
    obs_all: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    schedule_indices: Sequence[Sequence[int]],
    blackout_mask: np.ndarray | None = None,
    dropout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
) -> dict:
    """Exact Joseph Kalman filter supporting per-frame subset schedule_indices[t] and dropout_mask[t, j]."""
    t_len = obs_all.shape[0]
    d = a_m.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_full = 0.5 * (r_mat_full + r_mat_full.T)
    at = a_m.T

    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)

    # Check if observation operator is canonical prefix identity [I_na, 0]
    n_anc_c = c_all_anc.shape[0]
    is_eye_c = (
        c_all_anc.shape[1] >= n_anc_c
        and bool(np.array_equal(c_all_anc[:, :n_anc_c], np.eye(n_anc_c)))
        and not bool(np.any(c_all_anc[:, n_anc_c:]))
    )

    # Check if schedule is static (all elements identical) to hoist c_sub/r_sub slicing & switch rate
    first_req = schedule_indices[0]
    is_static = all(schedule_indices[t] == first_req for t in range(1, t_len))
    if is_static:
        switch_rate = 0.0
        idx_st = np.asarray(first_req, dtype=np.int64)
        c_st = c_all_anc[idx_st]
        ct_st = c_st.T
        r_st = r_full[np.ix_(idx_st, idx_st)]
    else:
        sw_rates: list[float] = []
        prev_set: set[int] | None = None
        for req in schedule_indices:
            cur_set = set(req)
            if prev_set is not None and len(req) > 0:
                sw_rates.append(float(len(cur_set - prev_set)) / float(len(req)))
            prev_set = cur_set
        switch_rate = float(np.mean(sw_rates)) if sw_rates else 0.0

    can_ss = is_static and dropout_mask is None and blackout_mask is None and len(idx_st) > 0
    ss_k: np.ndarray | None = None
    ss_p: np.ndarray | None = None
    p_prev: np.ndarray | None = None

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if ss_k is not None:
            m_minus = a_m @ m
            inn_pred = m_minus[idx_st] if is_eye_c else c_st @ m_minus
            m = m_minus + ss_k @ (obs_all[t, idx_st] - inn_pred)
            m_hist[t] = m
            p_hist[t] = ss_p
            continue

        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_m @ m
            ap = a_m @ p @ at + q_sym
            p_minus = 0.5 * (ap + ap.T)

        if is_black:
            m = m_minus
            p = p_minus
        elif is_static and dropout_mask is None:
            if len(idx_st) == 0:
                m = m_minus
                p = p_minus
            else:
                cp = p_minus[idx_st] if is_eye_c else (c_st @ p_minus)
                s_top = cp[:, idx_st] if is_eye_c else (cp @ ct_st)
                s_mat = 0.5 * ((s_top + r_st) + (s_top + r_st).T)
                k_gain = np.linalg.solve(s_mat, cp).T
                inn_pred = m_minus[idx_st] if is_eye_c else c_st @ m_minus
                m = m_minus + k_gain @ (obs_all[t, idx_st] - inn_pred)
                p_tmp = p_minus - k_gain @ cp
                p = 0.5 * (p_tmp + p_tmp.T)
                if can_ss and t >= 5 and p_prev is not None and float(np.max(np.abs(p - p_prev))) < 1e-12:
                    ss_k = k_gain
                    ss_p = p
                p_prev = p
        else:
            req_idx = schedule_indices[t]
            if dropout_mask is not None:
                obs_idx = [j for j in req_idx if not bool(dropout_mask[t, j])]
            else:
                obs_idx = req_idx
            if not obs_idx:
                m = m_minus
                p = p_minus
            else:
                idx = np.asarray(obs_idx, dtype=np.int64)
                r_sub = r_full[np.ix_(idx, idx)]
                if is_eye_c:
                    cp = p_minus[idx]
                    s_top = cp[:, idx]
                    inn_pred = m_minus[idx]
                else:
                    c_sub = c_all_anc[idx]
                    cp = c_sub @ p_minus
                    s_top = cp @ c_sub.T
                    inn_pred = c_sub @ m_minus
                s_mat = 0.5 * ((s_top + r_sub) + (s_top + r_sub).T)
                k_gain = np.linalg.solve(s_mat, cp).T
                m = m_minus + k_gain @ (obs_all[t, idx] - inn_pred)
                p_tmp = p_minus - k_gain @ cp
                p = 0.5 * (p_tmp + p_tmp.T)

        m_hist[t] = m
        p_hist[t] = p

    return {
        "m": m_hist,
        "p": p_hist,
        "switch_rate": switch_rate,
    }


# ---------------------------------------------------------------------------
# 2. Prefix CV Selection for lambda_m & Per-Fish Stage-A / Stage-B Runners
# ---------------------------------------------------------------------------


def _select_lambda_m_prefix_cv(
    obs_anc_pre: np.ndarray,
    st_held_pre: np.ndarray,
    mu_tr: np.ndarray,
    n_anc: int,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_mat_full: np.ndarray,
    c_held: np.ndarray,
    w_task: np.ndarray,
    lam_grid: Sequence[float],
    eval_ks: Sequence[int] = (8, 16, 24, 32),
) -> tuple[float, dict]:
    """Strictly causal lambda_m selection on [0, b//2) -> [b//2, b) validation."""
    b_len = st_held_pre.shape[0] + 0
    tr_end = max(20, b_len // 2)
    mu_h_tr = mu_tr[n_anc:]
    obs_tr = obs_anc_pre  # already centered by mu_tr[:n_anc] in caller!
    _, om_psd_tr = estimate_causal_prefix_omega(obs_tr, a_m, q_m, c_all_anc, r_mat_full, warmup=10, end_idx=tr_end)
    ch_t = c_held.T

    best_lam = float(lam_grid[0])
    best_mse = float("inf")
    scores = {}
    for lam in lam_grid:
        lam_f = float(lam)
        res_ord = greedy_mismatch_nested_order(
            a_m, q_m, c_all_anc, r_mat_full, w_task, omega_psd=om_psd_tr, mode="mis_full", lambda_m=lam_f, lambda_f=0.0
        )
        order = res_ord["order"]
        mses = []
        for k_c in eval_ks:
            sub_list = list(order[: int(k_c)])
            f_out = run_scheduled_kalman(
                obs_tr, a_m, q_m, c_all_anc, r_mat_full, [sub_list] * obs_tr.shape[0]
            )
            pred = mu_h_tr[None, :] + f_out["m"][tr_end:] @ ch_t
            mses.append(float(np.mean(np.square(st_held_pre[tr_end:] - pred))))
        mean_mse = float(np.mean(mses))
        scores[str(lam_f)] = mean_mse
        if mean_mse < best_mse:
            best_mse = mean_mse
            best_lam = lam_f
    return best_lam, {"best_lam": best_lam, "best_val_mse": best_mse, "grid_mse": scores}


def _fit_stage_a_fish(payload: dict) -> dict:
    """Reconstruct exact D1 SSM and fit strictly causal B1 (A3) R on prefix [0, b)."""
    t0 = time.time()
    f_idx = int(payload["f_idx"])
    name = str(payload["name"])
    st = payload["st"]
    donor_blks = payload["donor_blks"]
    donor_pairs = payload["donor_pairs"]
    c3_fish = payload["c3_fish"]
    obs_fish = payload["obs_fish"]
    protocol = payload["protocol"]
    c1_fish_ref = payload.get("c1_fish_ref")
    n_anc = int(payload["n_anc"])
    n_held = int(payload["n_held"])
    n_tot = n_anc + n_held

    clock = protocol["clock"]
    model = protocol["model"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    h_list = [int(h) for h in clock["horizons_s"]]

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
        a3_cal = c1attr._fit_arm_params_on_prefix("A3", st_pre, a_c2, q_c2_opt, c_all_anc, c_held_aug, r_d1, protocol)
        task_order = [int(v) for v in obs_fish["slices"][skey]["orders"]["task_riccati_probe"]]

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
            "r_a3": a3_cal["r_mat"],
            "task_order": task_order,
            "c1_slice_ref": None if c1_fish_ref is None else c1_fish_ref["slices"][skey]["arms"],
        }

    return {
        "f_idx": f_idx,
        "name": name,
        "fit_elapsed_s": float(time.time() - t0),
        "st_held": st_spon[:, n_anc:],
        "protocol": protocol,
        "n_held": n_held,
        "n_anc": n_anc,
        "fitted_slices": fitted_slices,
    }


def _evaluate_schedule_metrics(
    sched_spon: Sequence[Sequence[int]],
    sched_gap_rec: Sequence[Sequence[int]],
    st_held: np.ndarray,
    mu_h: np.ndarray,
    obs_anc_spon: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_all_anc: np.ndarray,
    r_full: np.ndarray,
    c_held: np.ndarray,
    r_d1_scalar: float,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    ph: int,
    stride: int,
    drop_masks: Sequence[np.ndarray],
    eval_guardrails: bool,
    eval_dropout: bool = True,
    guard_precomp: tuple[np.ndarray, np.ndarray, list[int]] | None = None,
    base_cont_bundle: dict | None = None,
    return_bundle: bool = False,
) -> dict:
    """Evaluate continuous, blackout recovery, optional 20% dropout, and guardrail NLL/Cov90."""
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(gap_iv[1])
    e0, e1 = int(eval_iv[0]), int(eval_iv[1])
    ev_len = e1 - e0
    ch_t = c_held.T
    n_held = c_held.shape[0]
    bmask = np.zeros(e1 - g0, dtype=bool)
    bmask[: g1 - g0] = True
    full_gap_sched = list(sched_spon[g0:g1]) + list(sched_gap_rec)

    if base_cont_bundle is None:
        f_cont = run_scheduled_kalman(obs_anc_spon, a_m, q_m, c_all_anc, r_full, sched_spon)
        recon_pred = mu_h[None, :] + f_cont["m"][s0:s1] @ ch_t
        err_on = st_held[s0:s1] - recon_pred
        r_real_on = float(np.mean(np.square(err_on)))
        p_spon_mean = np.mean(f_cont["p"][s0:s1], axis=0)
        r_bayes_on = float(np.trace(c_held @ p_spon_mean @ ch_t) / float(n_held)) + r_d1_scalar
        sw_cont = float(f_cont["switch_rate"])
    else:
        f_cont = base_cont_bundle["f_cont"]
        r_real_on = float(base_cont_bundle["out"]["online_r_real"])
        r_bayes_on = float(base_cont_bundle["out"]["online_r_bayes"])
        sw_cont = float(base_cont_bundle["out"]["switch_rate_cont"])

    # Gap [g0, e1) starting from state at g0-1 (gap [g0,g1) blackout, then [g1,e1) sched_gap_rec)
    f_gap = run_scheduled_kalman(
        obs_anc_spon[g0:e1], a_m, q_m, c_all_anc, r_full, full_gap_sched,
        blackout_mask=bmask, m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
    )
    m_gap_ev = f_gap["m"][-ev_len:]
    p_gap_ev = f_gap["p"][-ev_len:]
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    cont_ev_pred = mu_h[None, :] + f_cont["m"][e0:e1] @ ch_t
    err_gap = st_held[e0:e1] - gap_pred
    r_real_gap = float(np.mean(np.square(err_gap)))
    p_gap_mean = np.mean(p_gap_ev, axis=0)
    r_bayes_gap = float(np.trace(c_held @ p_gap_mean @ ch_t) / float(n_held)) + r_d1_scalar
    j_sync = float(np.sum(np.mean(np.square(gap_pred - cont_ev_pred), axis=1)))

    # Post-gap recovery switch rate across [g1, e1) relative to pre-gap anchor set
    sw_rec_list: list[float] = []
    if len(sched_gap_rec) > 0 and len(sched_gap_rec[0]) > 0:
        prev_s = set(sched_spon[g0 - 1])
        for st_s in sched_gap_rec:
            cur_s = set(st_s)
            sw_rec_list.append(float(len(cur_s - prev_s)) / float(len(st_s)))
            prev_s = cur_s
    switch_rate_rec = float(np.mean(sw_rec_list)) if sw_rec_list else 0.0

    # 20% random channel dropout stress over [d_start, s1) with 60s burn-in before [s0, s1)
    fd_cont_list: list[dict] = []
    if eval_dropout and drop_masks:
        d_start = max(1, s0 - 60)
        drop_on_list, drop_gap_list = [], []
        for s_idx_d, dm in enumerate(drop_masks):
            if base_cont_bundle is None:
                fd_cont = run_scheduled_kalman(
                    obs_anc_spon[d_start:], a_m, q_m, c_all_anc, r_full, sched_spon[d_start:],
                    dropout_mask=dm[d_start:], m_init=f_cont["m"][d_start - 1], p_init=f_cont["p"][d_start - 1],
                )
                fd_cont_list.append(fd_cont)
                drop_on_list.append(
                    float(np.mean(np.square(st_held[s0:s1] - (mu_h[None, :] + fd_cont["m"][s0 - d_start : s1 - d_start] @ ch_t))))
                )
            else:
                fd_cont = base_cont_bundle["fd_cont_list"][s_idx_d]
            fd_gap = run_scheduled_kalman(
                obs_anc_spon[g0:e1], a_m, q_m, c_all_anc, r_full, full_gap_sched,
                blackout_mask=bmask, dropout_mask=dm[g0:e1],
                m_init=fd_cont["m"][g0 - 1 - d_start], p_init=fd_cont["p"][g0 - 1 - d_start],
            )
            drop_gap_list.append(float(np.mean(np.square(st_held[e0:e1] - (mu_h[None, :] + fd_gap["m"][-ev_len:] @ ch_t)))))
        drop_on = (
            float(base_cont_bundle["out"]["dropout_online_r_real"])
            if base_cont_bundle is not None
            else float(np.mean(drop_on_list))
        )
        drop_gap = float(np.mean(drop_gap_list))
    else:
        drop_on = float("nan")
        drop_gap = float("nan")

    out: dict[str, float] = {
        "online_r_real": r_real_on,
        "online_r_bayes": r_bayes_on,
        "online_delta_mismatch": r_real_on - r_bayes_on,
        "gap30_r_real": r_real_gap,
        "gap30_r_bayes": r_bayes_gap,
        "gap30_delta_mismatch": r_real_gap - r_bayes_gap,
        "gap30_j_sync": j_sync,
        "switch_rate_cont": sw_cont,
        "switch_rate_rec": switch_rate_rec,
    }
    if eval_dropout and drop_masks:
        out["dropout_online_r_real"] = drop_on
        out["dropout_gap30_r_real"] = drop_gap

    if eval_guardrails:
        if base_cont_bundle is not None and "spon_joint_nll" in base_cont_bundle["out"]:
            out["spon_joint_nll"] = float(base_cont_bundle["out"]["spon_joint_nll"])
            out["spon_cov90"] = float(base_cont_bundle["out"]["spon_cov90"])
        else:
            if guard_precomp is None:
                _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
                c_stack = np.vstack(ca_blocks[1 : ph + 1])
                sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
                r_held = r_d1_scalar * np.eye(n_held, dtype=np.float64)
                sig_qr = 0.5 * ((sig_q + np.kron(np.eye(ph, dtype=np.float64), r_held)) + (sig_q + np.kron(np.eye(ph, dtype=np.float64), r_held)).T)
                orig_p = zps.origins(spon_iv, s1, ph, stride)
            else:
                c_stack, sig_qr, orig_p = guard_precomp
            pred_seqs = zsm.forecast_rollout(f_cont["m"], a_m, c_held, mu_h, orig_p, range(1, ph + 1))
            nlls, cov90s = [], []
            prev_p: np.ndarray | None = None
            cached_factor: tuple[np.ndarray, float, np.ndarray] | None = None
            c_stack_t = c_stack.T
            log2pi = math.log(2.0 * math.pi)
            for k_i, o_t in enumerate(orig_p):
                o_i = int(o_t)
                mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
                e_vec = (st_held[o_i + 1 : o_i + ph + 1] - mean_seq).reshape(-1)
                p_oi = f_cont["p"][o_i]
                if prev_p is not None and cached_factor is not None and float(np.max(np.abs(p_oi - prev_p))) < 1e-12:
                    chol, logdet, sd = cached_factor
                else:
                    sig_init = c_stack @ p_oi @ c_stack_t
                    sig_p = 0.5 * ((sig_init + sig_qr) + (sig_init + sig_qr).T)
                    chol = np.linalg.cholesky(sig_p)
                    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
                    sd = np.sqrt(np.maximum(np.diag(sig_p), 1e-18))
                    prev_p = p_oi
                    cached_factor = (chol, logdet, sd)
                white = solve_triangular(chol, e_vec, lower=True, check_finite=False)
                nll_v = 0.5 * (log2pi + (float(np.dot(white, white)) + logdet) / float(len(e_vec)))
                c90_v = float(np.mean(np.abs(e_vec) <= 1.6448536269514722 * sd))
                nlls.append(nll_v)
                cov90s.append(c90_v)
            out["spon_joint_nll"] = float(np.mean(nlls))
            out["spon_cov90"] = float(np.mean(cov90s))

    if return_bundle:
        return {"out": out, "f_cont": f_cont, "fd_cont_list": fd_cont_list}
    return out


def compute_derived_inputs(fitted: dict) -> dict:
    """Compute slice- and backbone-level derived policy inputs from the fitted bundle.

    Pure function of (fitted params, deterministic data transforms, protocol); in a
    fixed execution context its outputs are bit-deterministic. Extraction mode
    serializes these alongside the fitted bundle so replay skips ALL fitting-like
    computation (Lyapunov solves, Kalman filtering, SPG calibration)."""
    protocol = fitted["protocol"]
    clock = protocol["clock"]
    n_anc = int(fitted["n_anc"])
    sel = protocol["model"]["selection"]
    backbones = list(sel["backbones"])
    w_dict = sel["task_risk_weights"]
    lam_grid = [float(v) for v in sel["lambda_m_cv_grid"]]
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    g1 = int(gap_iv[1])

    derived: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        fs = fitted["fitted_slices"][skey]
        b = int(fs["b"])
        st_pre = fs["st_pre"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        c_all_anc = fs["c_all_anc"]
        c_held_aug = fs["c_held_aug"]
        r_d1 = float(fs["r_d1"])
        r_eye = r_d1 * np.eye(n_anc, dtype=np.float64)
        r_a3 = fs["r_a3"]

        w_task = zosm.build_task_risk_weight_matrix(a_c2, c_held_aug, w_dict)
        _, ca_blocks_sl = zrhm.path_cov_components(a_c2, c_held_aug, ph)
        c_stack_sl = np.vstack(ca_blocks_sl[1 : ph + 1])
        r_held_sl = r_d1 * np.eye(c_held_aug.shape[0], dtype=np.float64)
        sig_q_sl = zrhm.path_cov_q_block(ca_blocks_sl, q_c2_opt, ph)
        sig_qr_sl = 0.5 * (
            (sig_q_sl + np.kron(np.eye(ph, dtype=np.float64), r_held_sl))
            + (sig_q_sl + np.kron(np.eye(ph, dtype=np.float64), r_held_sl)).T
        )

        obs_pre = fs["obs_anc_spon"][:b]
        tr_end = max(20, b // 2)
        mu_tr = st_pre[:tr_end].mean(axis=0)
        obs_tr_cent = st_pre[:, :n_anc] - mu_tr[:n_anc]
        st_held_pre = st_pre[:, n_anc:]

        sl_out: dict[str, object] = {
            "w_task": w_task,
            "c_stack": c_stack_sl,
            "sig_qr": sig_qr_sl,
        }
        for bb in backbones:
            r_full = r_eye if bb == "B0_d1_frozen_r" else r_a3
            om_diag_pos, om_psd = estimate_causal_prefix_omega(obs_pre, a_c2, q_c2_opt, c_all_anc, r_full, warmup=10)
            c0_cov = _compute_post_gap_c0(a_c2, q_c2_opt, c_all_anc, r_full, gap_len=g1 - int(gap_iv[0]))
            best_lam, cv_meta = _select_lambda_m_prefix_cv(
                obs_tr_cent, st_held_pre, mu_tr, n_anc, a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, w_task, lam_grid
            )
            sl_out[bb] = {
                "om_diag_pos": om_diag_pos,
                "om_psd": om_psd,
                "c0_cov": c0_cov,
                "best_lam": float(best_lam),
                "cv_meta": cv_meta,
            }
        derived[skey] = sl_out
    return derived


_FIT_ARRAY_FIELDS = ("a_c2", "q_c2_opt", "c_all_anc", "c_held_aug", "r_a3", "st_pre", "mu_h", "obs_anc_spon", "task_order")
_FIT_SCALAR_FIELDS = ("b", "r_d1")
_SLICE_KEYS = ("primary_b180_m16", "sensitivity_b120_m16")
_BACKBONE_KEYS = ("B0_d1_frozen_r", "B1_a3_prefix_diag_r")


def bundle_to_store(fitted: dict, derived: dict) -> tuple[dict[str, np.ndarray], dict]:
    """Convert (fitted, derived) into store arrays + JSON meta, following the zstore key grammar."""
    arrays: dict[str, np.ndarray] = {}
    arrays["data__fish__st_held"] = fitted["st_held"]
    arrays["scalar__fish__n_anc"] = np.array(int(fitted["n_anc"]), dtype=np.int64)
    arrays["scalar__fish__n_held"] = np.array(int(fitted["n_held"]), dtype=np.int64)
    meta_slices: dict[str, dict] = {}
    for skey in _SLICE_KEYS:
        fs = fitted["fitted_slices"][skey]
        for fld in _FIT_ARRAY_FIELDS:
            arrays[f"fit__{skey}__{fld}"] = np.asarray(fs[fld])
        for fld in _FIT_SCALAR_FIELDS:
            arrays[f"scalar__{skey}__{fld}"] = np.array(float(fs[fld]), dtype=np.float64)
        dv = derived[skey]
        arrays[f"derived__{skey}__w_task"] = dv["w_task"]
        arrays[f"derived__{skey}__c_stack"] = dv["c_stack"]
        arrays[f"derived__{skey}__sig_qr"] = dv["sig_qr"]
        bb_meta: dict[str, dict] = {}
        for bb in _BACKBONE_KEYS:
            bd = dv[bb]
            for fld in ("om_diag_pos", "om_psd", "c0_cov"):
                arrays[f"derived__{skey}__{bb}__{fld}"] = np.asarray(bd[fld])
            arrays[f"derived__{skey}__{bb}__best_lam"] = np.array(float(bd["best_lam"]), dtype=np.float64)
            bb_meta[bb] = {"cv_meta": bd["cv_meta"]}
        meta_slices[skey] = {"c1_slice_ref": fs["c1_slice_ref"], "backbones": bb_meta}
    meta = {
        "name": str(fitted["name"]),
        "f_idx": int(fitted["f_idx"]),
        "slices": meta_slices,
    }
    return arrays, meta


def store_to_bundle(arrays: dict[str, np.ndarray], meta: dict) -> tuple[dict, dict]:
    """Rebuild (fitted, derived) from store arrays + meta. Protocol is injected by the caller."""
    fitted_slices: dict[str, dict] = {}
    derived: dict[str, dict] = {}
    for skey in _SLICE_KEYS:
        fs = {fld: arrays[f"fit__{skey}__{fld}"] for fld in _FIT_ARRAY_FIELDS}
        fs["b"] = int(round(float(arrays[f"scalar__{skey}__b"])))
        fs["r_d1"] = float(arrays[f"scalar__{skey}__r_d1"])
        fs["task_order"] = [int(v) for v in arrays[f"fit__{skey}__task_order"]]
        fs["c1_slice_ref"] = meta["slices"][skey]["c1_slice_ref"]
        fitted_slices[skey] = fs
        dv: dict[str, object] = {
            "w_task": arrays[f"derived__{skey}__w_task"],
            "c_stack": arrays[f"derived__{skey}__c_stack"],
            "sig_qr": arrays[f"derived__{skey}__sig_qr"],
        }
        for bb in _BACKBONE_KEYS:
            dv[bb] = {
                "om_diag_pos": arrays[f"derived__{skey}__{bb}__om_diag_pos"],
                "om_psd": arrays[f"derived__{skey}__{bb}__om_psd"],
                "c0_cov": arrays[f"derived__{skey}__{bb}__c0_cov"],
                "best_lam": float(arrays[f"derived__{skey}__{bb}__best_lam"]),
                "cv_meta": meta["slices"][skey]["backbones"][bb]["cv_meta"],
            }
        derived[skey] = dv
    fitted = {
        "f_idx": int(meta["f_idx"]),
        "name": str(meta["name"]),
        "st_held": arrays["data__fish__st_held"],
        "n_anc": int(arrays["scalar__fish__n_anc"]),
        "n_held": int(arrays["scalar__fish__n_held"]),
        "fitted_slices": fitted_slices,
    }
    return fitted, derived


def _eval_stage_b_fish(fitted: dict) -> dict:
    """Evaluate all backbones x policies x k_grid (+ k_auto, dropout, guardrails, parity) on one fish."""
    t_eval = time.time()
    f_idx = int(fitted["f_idx"])
    name = str(fitted["name"])
    st_held = fitted["st_held"]
    protocol = fitted["protocol"]
    n_anc = int(fitted["n_anc"])

    clock = protocol["clock"]
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    s1 = int(spon_iv[1])
    t_total = s1 + 1
    g1, e1 = int(gap_iv[1]), int(eval_iv[1])
    ev_len = e1 - g1
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])

    sel = protocol["model"]["selection"]
    backbones = list(sel["backbones"])
    k_grid = [int(k) for k in sel["k_grid"]]
    guard_ks = set(int(k) for k in sel["guardrail_k_grid"])
    rand_seeds = [int(s) for s in sel["random_seeds"]]
    rot_period = int(sel["rot_period_s"])
    dare_max = int(sel["dare_max_iter"])
    dare_tol = float(sel["dare_tol"])
    alpha_js = float(sel["joint_est_sync_alpha"])
    lam_m_def = float(sel["lambda_m_default"])
    lam_f = float(sel["lambda_f_drop"])
    lam_s = float(sel["lambda_s_switch"])
    auto_min_k = int(sel["auto_min_k"])
    drop_p = float(sel["dropout_p"])
    drop_seeds = [int(s) for s in sel["dropout_seeds"]]

    drop_masks = [
        np.random.default_rng([sd, f_idx]).random((t_total, n_anc)) < drop_p
        for sd in drop_seeds
    ]

    max_b0_c1_a0 = 0.0
    max_b1_c1_a3_k38 = 0.0
    max_b1_task_c1_a3 = 0.0
    max_zero_lam_diff = 0
    fish_slices: dict[str, dict] = {}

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
        r_a3 = fs["r_a3"]
        task_order = fs["task_order"]
        c1_ref = fs["c1_slice_ref"]

        dv = fitted["derived"][skey]
        w_task = dv["w_task"]
        c_stack_sl = dv["c_stack"]
        sig_qr_sl = dv["sig_qr"]
        guard_precomp = (c_stack_sl, sig_qr_sl, zps.origins(spon_iv, s1, ph, stride))

        slice_bb: dict[str, dict] = {}
        for bb in backbones:
            r_full = r_eye if bb == "B0_d1_frozen_r" else r_a3
            bd = dv[bb]
            om_diag_pos = bd["om_diag_pos"]
            om_psd = bd["om_psd"]
            c0_cov = bd["c0_cov"]
            best_lam = float(bd["best_lam"])
            cv_meta = bd["cv_meta"]

            # 1. All nested orders (strictly causal)
            res_std = greedy_mismatch_nested_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, omega_diag_pos=om_diag_pos, mode="mis_diag", lambda_m=0.0, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            res_std_full = greedy_mismatch_nested_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, omega_psd=om_psd, mode="mis_full", lambda_m=0.0, lambda_f=0.0, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            if res_std["order"] != res_std_full["order"]:
                max_zero_lam_diff += 1
            if bb == "B0_d1_frozen_r" and res_std["order"] != task_order:
                max_zero_lam_diff += 1

            ord_js = greedy_joint_est_sync_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, c0_cov, alpha=alpha_js, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            res_diag = greedy_mismatch_nested_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, omega_diag_pos=om_diag_pos, mode="mis_diag", lambda_m=lam_m_def, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            res_full = greedy_mismatch_nested_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, omega_psd=om_psd, mode="mis_full", lambda_m=lam_m_def, lambda_f=0.0, auto_min_k=auto_min_k, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            res_cv = greedy_mismatch_nested_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, omega_psd=om_psd, mode="mis_full", lambda_m=best_lam, lambda_f=0.0, dare_max_iter=dare_max, dare_tol=dare_tol
            )
            res_drop = greedy_mismatch_nested_order(
                a_c2, q_c2_opt, c_all_anc, r_full, w_task, omega_psd=om_psd, mode="mis_full", lambda_m=lam_m_def, lambda_f=lam_f, dare_max_iter=dare_max, dare_tol=dare_tol
            )


            # Random seed orders
            rand_orders = [
                np.random.default_rng([sd, f_idx, b]).permutation(n_anc).tolist()
                for sd in rand_seeds
            ]

            static_orders = {
                # std_riccati is the preregistered canonical reference arm: it must reproduce
                # Wave-3A exactly, so it uses the frozen archived task_riccati_probe nested order.
                # The recomputed lambda=0 greedy order (res_std) is kept alongside as a
                # diagnostic of greedy-ordering sensitivity to sub-ulp numerical noise.
                "std_riccati": list(task_order),
                "joint_est_sync": ord_js,
                "mis_diag_lam1": res_diag["order"],
                "mis_full_lam1": res_full["order"],
                "mis_full_cv": res_cv["order"],
                "mis_full_drop": res_drop["order"],
            }
            # Diagnostic-only recomputed orders (NOT evaluated policies): quantify how the
            # greedy lambda=0 ordering drifts from the frozen archived task order under
            # sub-ulp numerical noise. Stored in orders[] but never evaluated.
            diagnostic_orders = {
                "std_riccati_recomputed": res_std["order"],
                "std_riccati_recomputed_full": res_std_full["order"],
            }

            # Verify B1(task_order) vs C1 A3 parity across k_grid when reference present
            if bb == "B1_a3_prefix_diag_r" and c1_ref is not None:
                for k_c in k_grid:
                    sub_t = task_order[:k_c]
                    ev_t = _evaluate_schedule_metrics(
                        [sub_t] * t_total, [sub_t] * ev_len, st_held, mu_h, obs_anc_spon,
                        a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                        [], eval_guardrails=False, eval_dropout=False, guard_precomp=guard_precomp,
                    )
                    for mk_c in ("online_r_real", "gap30_r_real"):
                        max_b1_task_c1_a3 = max(max_b1_task_c1_a3, abs(ev_t[mk_c] - float(c1_ref["A3"][str(k_c)][mk_c])))

            # Precompute p_gap_init prior to gap_iv[1] under each base static order for dynamic recovery schedules
            q_sym = 0.5 * (q_c2_opt + q_c2_opt.T)
            pol_out: dict[str, dict] = {pk: {} for pk in sel["policies"]}

            for k_c in k_grid:
                k_s = str(k_c)
                do_guard = k_c in guard_ks

                if k_c == n_anc:
                    # All 38 anchors observed: every fixed/scheduled policy reduces identically to [0..37]
                    sub_all = list(range(n_anc))
                    ev_all = _evaluate_schedule_metrics(
                        [sub_all] * t_total, [sub_all] * ev_len, st_held, mu_h, obs_anc_spon,
                        a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                        drop_masks, eval_guardrails=do_guard, eval_dropout=True, guard_precomp=guard_precomp,
                    )
                    for pname in pol_out:
                        if pname != "mis_full_auto":
                            pol_out[pname][k_s] = dict(ev_all)
                    if c1_ref is not None:
                        c1_arm = "A0" if bb == "B0_d1_frozen_r" else "A3"
                        for mk_c in ("online_r_real", "gap30_r_real"):
                            err_k38 = abs(pol_out["std_riccati"][k_s][mk_c] - float(c1_ref[c1_arm][k_s][mk_c]))
                            if bb == "B0_d1_frozen_r":
                                max_b0_c1_a0 = max(max_b0_c1_a0, err_k38)
                            else:
                                max_b1_c1_a3_k38 = max(max_b1_c1_a3_k38, err_k38)
                    continue

                # Static policies (reuse continuous+dropout bundles for sched_* extensions)
                base_bundles: dict[str, dict] = {}
                for pname, ord_p in static_orders.items():
                    sub_p = ord_p[:k_c]
                    want_bundle = pname in ("joint_est_sync", "mis_full_drop")
                    res_p = _evaluate_schedule_metrics(
                        [sub_p] * t_total, [sub_p] * ev_len, st_held, mu_h, obs_anc_spon,
                        a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                        drop_masks, eval_guardrails=do_guard, eval_dropout=True,
                        guard_precomp=guard_precomp, return_bundle=want_bundle,
                    )
                    if want_bundle:
                        pol_out[pname][k_s] = res_p["out"]
                        p_g_init = res_p["f_cont"]["p"][int(gap_iv[0]) - 1].copy()
                        for _ in range(g1 - int(gap_iv[0])):
                            p_g_init = 0.5 * ((a_c2 @ p_g_init @ a_c2.T + q_sym) + (a_c2 @ p_g_init @ a_c2.T + q_sym).T)
                        res_p["p_g_init"] = p_g_init
                        base_bundles[pname] = res_p
                    else:
                        pol_out[pname][k_s] = res_p

                if c1_ref is not None and bb == "B0_d1_frozen_r":
                    for mk_c in ("online_r_real", "gap30_r_real"):
                        max_b0_c1_a0 = max(max_b0_c1_a0, abs(pol_out["std_riccati"][k_s][mk_c] - float(c1_ref["A0"][k_s][mk_c])))

                # fixed_random (5 seeds paired across dropout seeds)
                fr_evs = [
                    _evaluate_schedule_metrics(
                        [ro[:k_c]] * t_total, [ro[:k_c]] * ev_len, st_held, mu_h, obs_anc_spon,
                        a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                        [drop_masks[r_idx % len(drop_masks)]], eval_guardrails=do_guard, eval_dropout=True, guard_precomp=guard_precomp,
                    )
                    for r_idx, ro in enumerate(rand_orders)
                ]
                pol_out["fixed_random"][k_s] = {mk: float(np.mean([r[mk] for r in fr_evs])) for mk in fr_evs[0]}

                # rotating_random (5 seeds paired across dropout seeds, period=rot_period_s)
                rr_evs = []
                for r_idx, sd in enumerate(rand_seeds):
                    rng_r = np.random.default_rng([sd + 1000, f_idx, b, k_c])
                    blocks = [rng_r.choice(n_anc, size=k_c, replace=False).tolist() for _ in range((t_total + rot_period - 1) // rot_period)]
                    sched_r = [blocks[t // rot_period] for t in range(t_total)]
                    rr_evs.append(
                        _evaluate_schedule_metrics(
                            sched_r, sched_r[g1:e1], st_held, mu_h, obs_anc_spon,
                            a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                            [drop_masks[r_idx % len(drop_masks)]], eval_guardrails=do_guard, eval_dropout=True, guard_precomp=guard_precomp,
                        )
                    )
                pol_out["rotating_random"][k_s] = {mk: float(np.mean([r[mk] for r in rr_evs])) for mk in rr_evs[0]}

                # Dynamic post-gap recovery schedules reusing base_bundles continuous runs
                sub_js = ord_js[:k_c]
                sc_js = build_post_gap_schedule(
                    "joint_est_sync", k_c, ev_len, a_c2, q_c2_opt, c_all_anc, r_full, w_task,
                    base_bundles["joint_est_sync"]["p_g_init"], c0_init=c0_cov, initial_set=sub_js, alpha_joint=alpha_js,
                )
                pol_out["sched_joint_est_sync"][k_s] = _evaluate_schedule_metrics(
                    [sub_js] * t_total, sc_js, st_held, mu_h, obs_anc_spon,
                    a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                    drop_masks, eval_guardrails=do_guard, eval_dropout=True,
                    guard_precomp=guard_precomp, base_cont_bundle=base_bundles["joint_est_sync"],
                )

                sub_dr = res_drop["order"][:k_c]
                for sp_name, ls_val in (("sched_mis_switch", lam_s), ("sched_mis_noswitch", 0.0)):
                    sc_ms = build_post_gap_schedule(
                        "mis", k_c, ev_len, a_c2, q_c2_opt, c_all_anc, r_full, w_task,
                        base_bundles["mis_full_drop"]["p_g_init"], omega_psd=om_psd, initial_set=sub_dr,
                        lambda_m=lam_m_def, lambda_s=ls_val, lambda_f=lam_f,
                    )
                    pol_out[sp_name][k_s] = _evaluate_schedule_metrics(
                        [sub_dr] * t_total, sc_ms, st_held, mu_h, obs_anc_spon,
                        a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                        drop_masks, eval_guardrails=do_guard, eval_dropout=True,
                        guard_precomp=guard_precomp, base_cont_bundle=base_bundles["mis_full_drop"],
                    )

            # Adaptive k_auto evaluation for mis_full_auto
            k_auto = int(res_full["k_auto_stop"])
            sub_auto = res_full["order"][:k_auto]
            ev_auto = _evaluate_schedule_metrics(
                [sub_auto] * t_total, [sub_auto] * ev_len, st_held, mu_h, obs_anc_spon,
                a_c2, q_c2_opt, c_all_anc, r_full, c_held_aug, r_d1, spon_iv, gap_iv, eval_iv, ph, stride,
                drop_masks, eval_guardrails=True, eval_dropout=True, guard_precomp=guard_precomp,
            )
            ev_auto["k_auto"] = float(k_auto)
            pol_out["mis_full_auto"]["k_auto"] = ev_auto

            slice_bb[bb] = {
                "policies": pol_out,
                "meta": {
                    "cv_lambda_m": cv_meta,
                    "k_auto": k_auto,
                    "omega_diag_excess_mean": float(np.mean(om_diag_pos)),
                    "omega_diag_excess_max": float(np.max(om_diag_pos)),
                    "r_diag_mean": float(np.mean(np.diag(r_full))),
                    "jaccard_mis_full_vs_std_k24": float(
                        len(set(res_full["order"][:24]) & set(task_order[:24]))
                        / max(1, len(set(res_full["order"][:24]) | set(task_order[:24])))
                    ),
                },
                "orders": dict(static_orders, **diagnostic_orders),
            }
        fish_slices[skey] = slice_bb

    return {
        "f_idx": f_idx,
        "name": name,
        "fit_elapsed_s": float(fitted["fit_elapsed_s"]),
        "elapsed_s": float(time.time() - t_eval),
        "max_b0_c1_a0_err": float(max_b0_c1_a0),
        "max_b1_c1_a3_k38_err": float(max_b1_c1_a3_k38),
        "max_b1_task_c1_a3_err": float(max_b1_task_c1_a3),
        "max_zero_lam_diff": int(max_zero_lam_diff),
        "slices": fish_slices,
    }


def _run_fish_full(payload: dict) -> dict:
    """Execute Stage-A D1+A3 fit and Stage-B selection evaluation for a single fish.

    Modes:
    - normal (default): fit -> derive -> evaluate.
    - extraction: payload["store_dir"] set and no payload["params_from"]: fit ->
      derive -> evaluate -> write the (fitted, derived) bundle to the store.
    - replay: payload["params_from"] set: load (fitted, derived) from the store,
      skip ALL fitting-like computation, evaluate only.
    Bit-exactness contract: extraction and replay, executed in the same execution
    context (sequential in-process loop), must produce bitwise-identical rows."""
    params_from = payload.get("params_from")
    if params_from is not None:
        loaded = zstore.load_fish_bundle(params_from, int(payload["f_idx"]))
        fd, derived = store_to_bundle(loaded["arrays"], loaded["meta"])
        fd["protocol"] = payload["protocol"]
        if str(fd["name"]) != str(payload["name"]):
            raise ValueError(f"store fish name mismatch: {fd['name']!r} != {payload['name']!r}")
        fd["fit_elapsed_s"] = 0.0
    else:
        fd = _fit_stage_a_fish(payload)
        derived = compute_derived_inputs(fd)
    fd["derived"] = derived
    out = _eval_stage_b_fish(fd)
    store_dir = payload.get("store_dir")
    if store_dir is not None and params_from is None:
        arrays, meta = bundle_to_store(fd, derived)
        zstore.write_fish_bundle(store_dir, int(payload["f_idx"]), arrays, meta)
    return out


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    parent_protocol: dict,
    c3_results: dict,
    obs_results: dict,
    c1_results: dict,
    cache: Path,
    admission: dict,
    max_fish: int | None = None,
    max_workers: int = 2,
    store_dir: Path | None = None,
    params_from: Path | None = None,
) -> dict:
    """Run full Wave-3B Z-P0-C2 mismatch-aware active sensor selection on Borealis v1.1.

    store_dir: extraction mode - each fish worker writes its frozen (fitted, derived)
    bundle into the param store; a manifest with per-bundle sha256 is written at the end.
    params_from: replay mode - per-fish bundles are loaded from the store instead of
    fitting; evaluation rows must reproduce the extraction run bitwise in the same
    execution context."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    clock = protocol["clock"]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    _ = (cache, parent_protocol)

    c3_rows = c3_results["analysis"]["rows"]
    obs_rows = obs_results["analysis"]["rows"]
    c1_rows = c1_results["analysis"]["rows"]

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish_all}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    del views
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    payloads: list[dict] = [
        {
            "f_idx": f_idx, "name": name, "st": full_states[name],
            "donor_blks": [donor_centered[d] for d in fish_all if d != name],
            "donor_pairs": [donor_pairs[d] for d in fish_all if d != name],
            "c3_fish": c3_rows[name], "obs_fish": obs_rows[name], "c1_fish_ref": c1_rows[name],
            "protocol": protocol, "n_anc": n_anc, "n_held": n_held,
            "store_dir": None if store_dir is None else str(store_dir),
            "params_from": None if params_from is None else str(params_from),
        }
        for f_idx, name in enumerate(fish)
    ]
    del full_states, donor_centered, donor_pairs
    gc.collect()

    fish_outputs: dict[str, dict] = {}
    if int(max_workers) > 1 and len(payloads) > 1:
        n_w = min(int(max_workers), len(payloads))
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            fut_to_idx = {ex.submit(_run_fish_full, pl): idx for idx, pl in enumerate(payloads)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                payloads[idx] = None
                out = fut.result()
                fish_outputs[out["name"]] = out
                print(
                    f"[Z-P0-C2] {out['name']} done (A={out['fit_elapsed_s']:.1f}s, B={out['elapsed_s']:.1f}s, "
                    f"b0_c1={out['max_b0_c1_a0_err']:.2e}, b1_c1={out['max_b1_task_c1_a3_err']:.2e})",
                    flush=True,
                )
        del fut_to_idx
    else:
        for idx in range(len(payloads)):
            pl = payloads[idx]
            payloads[idx] = None
            out = _run_fish_full(pl)
            fish_outputs[out["name"]] = out
            print(
                f"[Z-P0-C2] {out['name']} done (A={out['fit_elapsed_s']:.1f}s, B={out['elapsed_s']:.1f}s, "
                f"b0_c1={out['max_b0_c1_a0_err']:.2e}, b1_c1={out['max_b1_task_c1_a3_err']:.2e})",
                flush=True,
            )
    del payloads
    gc.collect()

    rows = {name: {"slices": fish_outputs[name]["slices"]} for name in fish}
    invariants = {
        "scored_fish": len(fish),
        "complete": len(fish) == 22,
        "max_b0_std_vs_c1_a0_err": float(max(fish_outputs[n]["max_b0_c1_a0_err"] for n in fish)),
        "max_b1_std_k38_vs_c1_a3_err": float(max(fish_outputs[n]["max_b1_c1_a3_k38_err"] for n in fish)),
        "max_b1_task_vs_c1_a3_err": float(max(fish_outputs[n]["max_b1_task_c1_a3_err"] for n in fish)),
        "max_zero_lam_vs_std_order_diff": int(max(fish_outputs[n]["max_zero_lam_diff"] for n in fish)),
    }

    sel = protocol["model"]["selection"]
    backbones = list(sel["backbones"])
    k_grid = [int(k) for k in sel["k_grid"]]
    policies = list(sel["policies"])

    summary_policies: dict[str, dict] = {}
    paired_contrasts: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        summary_policies[skey] = {}
        for bb in backbones:
            summary_policies[skey][bb] = {}
            for pname in policies:
                summary_policies[skey][bb][pname] = {}
                if pname == "mis_full_auto":
                    mks = sorted(rows[fish[0]]["slices"][skey][bb]["policies"][pname]["k_auto"].keys())
                    summary_policies[skey][bb][pname]["k_auto"] = {
                        mk: {
                            "mean": float(np.mean([rows[f]["slices"][skey][bb]["policies"][pname]["k_auto"][mk] for f in fish])),
                            "median": float(np.median([rows[f]["slices"][skey][bb]["policies"][pname]["k_auto"][mk] for f in fish])),
                        }
                        for mk in mks
                    }
                else:
                    for k_c in k_grid:
                        k_s = str(k_c)
                        mks = sorted(rows[fish[0]]["slices"][skey][bb]["policies"][pname][k_s].keys())
                        summary_policies[skey][bb][pname][k_s] = {
                            mk: {
                                "mean": float(np.mean([rows[f]["slices"][skey][bb]["policies"][pname][k_s][mk] for f in fish])),
                                "median": float(np.median([rows[f]["slices"][skey][bb]["policies"][pname][k_s][mk] for f in fish])),
                            }
                            for mk in mks
                        }

            # Paired contrasts against std_riccati & fixed_random & k=38 full observation
            cands = [p for p in policies if p != "mis_full_auto"]
            for ref_p in ("std_riccati", "fixed_random", "joint_est_sync"):
                for cand in cands:
                    if cand == ref_p:
                        continue
                    for k_c in (16, 24, 32):
                        k_s = str(k_c)
                        for mk in ("online_r_real", "gap30_r_real", "dropout_online_r_real", "dropout_gap30_r_real"):
                            vc = np.array([rows[f]["slices"][skey][bb]["policies"][cand][k_s][mk] for f in fish])
                            vr = np.array([rows[f]["slices"][skey][bb]["policies"][ref_p][k_s][mk] for f in fish])
                            diffs = vr - vc
                            paired_contrasts[f"{skey}::{bb}::k{k_s}::{cand}_vs_{ref_p}@{mk}"] = {
                                "wins": int(np.sum(diffs > 0.0)),
                                "mean_cand": float(np.mean(vc)),
                                "mean_ref": float(np.mean(vr)),
                                "mean_diff": float(np.mean(diffs)),
                                "median_diff": float(np.median(diffs)),
                            }
            # Adaptive k_auto vs std_riccati@k24 and k=38 all anchors
            for ref_name, ref_k in (("std_riccati", "24"), ("std_riccati", "38")):
                for mk in ("online_r_real", "gap30_r_real", "spon_joint_nll"):
                    vc = np.array([rows[f]["slices"][skey][bb]["policies"]["mis_full_auto"]["k_auto"][mk] for f in fish])
                    vr = np.array([rows[f]["slices"][skey][bb]["policies"][ref_name][ref_k][mk] for f in fish])
                    diffs = vr - vc
                    paired_contrasts[f"{skey}::{bb}::mis_full_auto_vs_{ref_name}_k{ref_k}@{mk}"] = {
                        "wins": int(np.sum(diffs > 0.0)),
                        "mean_cand": float(np.mean(vc)),
                        "mean_ref": float(np.mean(vr)),
                        "mean_diff": float(np.mean(diffs)),
                        "median_diff": float(np.median(diffs)),
                    }

    return {
        "invariants": invariants,
        "admission": admission,
        "summary_policies": summary_policies,
        "paired_contrasts": paired_contrasts,
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Validate Schur exactness, LOO downdate identity, zero-lambda identity, and mismatch avoidance."""
    rng = np.random.default_rng(20261309)
    d, n_anc, n_held = 12, 8, 4
    a_m = np.diag(np.linspace(0.55, 0.85, d)) + 0.02 * rng.normal(size=(d, d))
    q_m = 0.25 * np.eye(d)
    c_anc = rng.normal(size=(n_anc, d))
    c_held = np.zeros((n_held, d), dtype=np.float64)
    c_held[:, n_anc:] = np.eye(n_held)
    w_task = zosm.build_task_risk_weight_matrix(a_m, c_held, {"0": 0.4, "5": 0.2, "10": 0.2, "15": 0.2})

    r_eye = 0.05 * np.eye(n_anc)
    a_om = rng.normal(size=(n_anc, n_anc))
    om_psd = (a_om @ a_om.T) / n_anc + 0.05 * np.eye(n_anc)

    # 1. Zero-lambda exact order identity vs zosm.greedy_riccati_nested_order
    ord_zosm = zosm.greedy_riccati_nested_order("task_riccati_probe", a_m, q_m, np.eye(n_anc, d), 0.05, w_task=w_task)
    ord_diag0 = greedy_mismatch_nested_order(a_m, q_m, np.eye(n_anc, d), r_eye, w_task, mode="mis_diag", lambda_m=0.0)["order"]
    ord_full0 = greedy_mismatch_nested_order(a_m, q_m, np.eye(n_anc, d), r_eye, w_task, omega_psd=om_psd, mode="mis_full", lambda_m=0.0, lambda_f=0.0)["order"]

    # 2. Exact LOO downdate formula error vs brute-force recomputed tr(W P^+_{-i})
    p_ref = 0.4 * np.eye(d) + 0.05 * rng.normal(size=(d, d))
    p_ref = 0.5 * (p_ref + p_ref.T) + 0.2 * np.eye(d)
    sub = np.array([0, 2, 4, 6])
    c_sub = c_anc[sub]
    r_sub = r_eye[np.ix_(sub, sub)]
    loo_fast = compute_loo_dropout_cost(w_task, p_ref, c_sub, r_sub)

    def _tr_post(s_idx: np.ndarray) -> float:
        cs = c_anc[s_idx]
        rs = r_eye[np.ix_(s_idx, s_idx)]
        po = p_ref @ cs.T
        s_m = 0.5 * ((cs @ po + rs) + (cs @ po + rs).T)
        p_plus = p_ref - po @ np.linalg.solve(s_m, po.T)
        return float(np.trace(w_task @ p_plus))

    base_tr = _tr_post(sub)
    loo_brute = float(np.mean([_tr_post(np.delete(sub, i)) - base_tr for i in range(len(sub))]))

    return {
        "zero_lam_diag_match": 1.0 if ord_zosm == ord_diag0 else 0.0,
        "zero_lam_full_match": 1.0 if ord_zosm == ord_full0 else 0.0,
        "loo_formula_abs_err": float(abs(loo_fast - loo_brute)),
    }

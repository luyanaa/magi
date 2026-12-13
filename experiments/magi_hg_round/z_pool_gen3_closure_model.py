"""Sealed Z-Pool-Gen3-Closure model: Gen2-Bound + AR(5) full 4D + Gen3-B colored-residual S1 + R0/R3/handoff."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_pool_adapt_model as zpa
from . import z_pool_filtercv_hybrid_model as zfhm
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


# ---------------------------------------------------------------------------
# 1. Gen2-Bound: unconstrained lower bound, finite-window match, & strict SPG
# ---------------------------------------------------------------------------


def empirical_autocov_unbiased(blocks: Sequence[np.ndarray], lags: Sequence[int]) -> dict[int, np.ndarray]:
    """Unbiased sample autocovariance Gamma_tilde(k) = sum_t z_{t+k} z_t^T / sum_blk max(N_blk - k, 0)."""
    dim = blocks[0].shape[1]
    out: dict[int, np.ndarray] = {}
    for lag in lags:
        k = int(lag)
        acc = np.zeros((dim, dim), dtype=float)
        denom = 0.0
        for blk in blocks:
            if blk.shape[0] > k:
                denom += float(blk.shape[0] - k)
                if k == 0:
                    acc += blk.T @ blk
                else:
                    acc += blk[k:].T @ blk[:-k]
        g_k = acc / max(denom, 1.0)
        if k == 0:
            g_k = 0.5 * (g_k + g_k.T)
        out[k] = g_k
    return out


def finite_window_scales_blocks(lags: Sequence[int], block_lengths: Sequence[int]) -> dict[int, float]:
    """Exact biased-estimator attenuation factor E[hat{Gamma}(k)] = c_k * Gamma(k) across blocks."""
    tot = float(sum(block_lengths))
    scales: dict[int, float] = {}
    for lag in lags:
        k = int(lag)
        num = sum(float(max(int(n) - k, 0)) for n in block_lengths)
        scales[k] = num / max(tot, 1.0)
    return scales


def finite_window_scales_mix(lags: Sequence[int], local_b: int, donor_len: int) -> dict[int, float]:
    """Exact finite-window scaling factor for 0.5 * Gamma_loc_biased + 0.5 * Gamma_pop_biased."""
    return {
        int(k): 0.5 * max(1.0 - float(k) / float(local_b), 0.0) + 0.5 * max(1.0 - float(k) / float(donor_len), 0.0)
        for k in lags
    }


def _scaled_powers(a: np.ndarray, lags: Sequence[int], scales: dict[int, float] | None = None) -> dict[int, np.ndarray]:
    max_k = max(int(k) for k in lags)
    a_pows = [np.eye(a.shape[0], dtype=float)]
    for _ in range(max_k):
        a_pows.append(a_pows[-1] @ a)
    out: dict[int, np.ndarray] = {}
    for k in lags:
        ki = int(k)
        c_k = 1.0 if scales is None else float(scales[ki])
        out[ki] = c_k * a_pows[ki]
    return out


def unconstrained_multilag_lower_bound(
    a: np.ndarray,
    gammas: dict[int, np.ndarray],
    weights: dict[int, float],
    scales: dict[int, float] | None = None,
) -> dict:
    """Closed-form unconstrained solution to min_P sum_k w_k ||c_k A^k P - Gamma_k||_F^2."""
    dim = a.shape[0]
    m_mats = _scaled_powers(a, weights.keys(), scales=scales)
    lhs = np.zeros((dim, dim), dtype=float)
    rhs = np.zeros((dim, dim), dtype=float)
    target_energy = 0.0
    for k, wk in weights.items():
        mk = m_mats[k]
        gk = gammas[k]
        lhs += float(wk) * (mk.T @ mk)
        rhs += float(wk) * (mk.T @ gk)
        target_energy += float(wk) * float(np.sum(np.square(gk)))
    lhs = 0.5 * (lhs + lhs.T)
    try:
        p_unc = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        p_unc = np.linalg.solve(lhs + 1e-12 * np.eye(dim), rhs)

    loss_unc = 0.0
    for k, wk in weights.items():
        err = m_mats[k] @ p_unc - gammas[k]
        loss_unc += float(wk) * float(np.sum(np.square(err)))
    rel_rmse = float(np.sqrt(max(loss_unc, 0.0) / max(target_energy, 1e-12)))
    sym_err = float(np.linalg.norm(p_unc - p_unc.T, ord="fro") / (np.linalg.norm(p_unc, ord="fro") + 1e-12))
    eigs_sym = np.linalg.eigvalsh(0.5 * (p_unc + p_unc.T))
    return {
        "p_unc": p_unc,
        "loss_unc": float(loss_unc),
        "target_energy": float(target_energy),
        "rel_rmse": rel_rmse,
        "p_unc_sym_rel_err": sym_err,
        "p_unc_min_eig": float(eigs_sym[0]),
        "p_unc_neg_eigs": int(np.sum(eigs_sym < 0.0)),
    }


def lyapunov_moment_obj_and_grad_ext(
    q: np.ndarray,
    a: np.ndarray,
    m_mats: dict[int, np.ndarray],
    gammas: dict[int, np.ndarray],
    weights: dict[int, float],
    q0: np.ndarray,
    lam: float,
    target_shift: dict[int, np.ndarray] | None = None,
) -> tuple[float, float, np.ndarray]:
    """Objective (total and pure-data) & adjoint Lyapunov gradient with optional scaling & target shift."""
    q_sym = 0.5 * (q + q.T)
    p = solve_discrete_lyapunov(a, q_sym)
    p = 0.5 * (p + p.T)

    data_loss = 0.0
    m_p = np.zeros_like(p)
    for k, wk in weights.items():
        mk = m_mats[k]
        target = gammas[k] if target_shift is None else (gammas[k] - target_shift[k])
        err = mk @ p - target
        data_loss += float(wk) * float(np.sum(np.square(err)))
        term = mk.T @ err
        m_p += float(wk) * (term + term.T)

    obj = data_loss
    if lam > 0.0:
        obj += float(lam) * float(np.sum(np.square(q_sym - q0)))

    lam_adj = solve_discrete_lyapunov(a.T, m_p)
    grad = 0.5 * (lam_adj + lam_adj.T)
    if lam > 0.0:
        grad = grad + 2.0 * float(lam) * (q_sym - q0)
    return float(obj), float(data_loss), 0.5 * (grad + grad.T)


def _spg_diag(
    q_mat: np.ndarray,
    obj_init: float,
    data_init: float,
    obj_val: float,
    data_val: float,
    grad_val: np.ndarray,
    min_eig: float,
    tol: float,
    n_iter: int,
    stop_reason: str,
) -> dict:
    kkt_res = float(
        np.linalg.norm(zgcm.project_psd(q_mat - grad_val, min_eig=min_eig) - q_mat, ord="fro")
        / (np.linalg.norm(q_mat, ord="fro") + 1e-12)
    )
    converged = bool(kkt_res <= tol)
    reason = "kkt_converged" if (converged and stop_reason == "maxiter") else stop_reason
    return {
        "obj_init": float(obj_init),
        "obj_opt": float(obj_val),
        "data_loss_init": float(data_init),
        "data_loss_opt": float(data_val),
        "obj_rel_drop": float((obj_init - obj_val) / (abs(obj_init) + 1e-12)),
        "kkt_res": float(kkt_res),
        "n_iter": int(n_iter),
        "converged": converged,
        "stop_reason": reason,
    }


def solve_lyapunov_moment_q_strict(
    a: np.ndarray,
    gammas: dict[int, np.ndarray],
    weights: dict[int, float],
    q0: np.ndarray,
    lam: float = 1e-3,
    min_eig: float = 1e-5,
    maxiter: int = 400,
    tol: float = 1e-6,
    scales: dict[int, float] | None = None,
    target_shift: dict[int, np.ndarray] | None = None,
    snapshot_iter: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Strict linear-Lyapunov BB SPG (2 lyap solves/iter, zero backtracking solves; converged <=> kkt_res <= tol)."""
    m_mats = _scaled_powers(a, weights.keys(), scales=scales)
    targets = {
        k: (gammas[k] if target_shift is None else (gammas[k] - target_shift[k]))
        for k in weights
    }
    p0_target = targets[0]
    q_curr = zgcm.project_psd(p0_target - a @ p0_target @ a.T, min_eig=min_eig)

    def _eval_state(q_sym: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray], float, float, np.ndarray]:
        p = solve_discrete_lyapunov(a, q_sym)
        p = 0.5 * (p + p.T)
        errs = {k: m_mats[k] @ p - targets[k] for k in weights}
        data_l = sum(float(wk) * float(np.sum(np.square(errs[k]))) for k, wk in weights.items())
        obj_l = data_l + (float(lam) * float(np.sum(np.square(q_sym - q0))) if lam > 0.0 else 0.0)
        m_p = np.zeros_like(p)
        for k, wk in weights.items():
            term = m_mats[k].T @ errs[k]
            m_p += float(wk) * (term + term.T)
        lam_adj = solve_discrete_lyapunov(a.T, m_p)
        g = 0.5 * (lam_adj + lam_adj.T)
        if lam > 0.0:
            g = g + 2.0 * float(lam) * (q_sym - q0)
        return p, errs, float(obj_l), float(data_l), 0.5 * (g + g.T)

    p_curr, errs_curr, obj_curr, data_curr, grad_curr = _eval_state(q_curr)
    obj_init = obj_curr
    data_init = data_curr
    a_t = a.T

    alpha = 1.0
    n_iter = 0
    stop_reason = "maxiter"
    snap_out: tuple[np.ndarray, dict] | None = None

    for it in range(1, int(maxiter) + 1):
        n_iter = it
        q_kkt = zgcm.project_psd(q_curr - grad_curr, min_eig=min_eig)
        kkt_res = float(np.linalg.norm(q_kkt - q_curr, ord="fro") / (np.linalg.norm(q_curr, ord="fro") + 1e-12))
        if kkt_res <= tol:
            stop_reason = "kkt_converged"
            break

        q_trial = zgcm.project_psd(q_curr - alpha * grad_curr, min_eig=min_eig)
        d = 0.5 * ((q_trial - q_curr) + (q_trial - q_curr).T)
        g_dot_d = float(np.sum(grad_curr * d))
        if g_dot_d >= -1e-18:
            alpha = 1.0
            q_trial = q_kkt
            d = 0.5 * ((q_trial - q_curr) + (q_trial - q_curr).T)
            g_dot_d = float(np.sum(grad_curr * d))
            if g_dot_d >= -1e-18:
                stop_reason = "non_descent_dir"
                break

        # Solve forward Lyapunov ONCE along search direction d; closed-form quadratic Armijo line search!
        p_d = solve_discrete_lyapunov(a, d)
        p_d = 0.5 * (p_d + p_d.T)
        md = {k: m_mats[k] @ p_d for k in weights}
        b_data = sum(float(wk) * float(np.sum(errs_curr[k] * md[k])) for k, wk in weights.items())
        a_data = sum(float(wk) * float(np.sum(np.square(md[k]))) for k, wk in weights.items())
        b_tot = b_data + (float(lam) * float(np.sum((q_curr - q0) * d)) if lam > 0.0 else 0.0)
        a_tot = a_data + (float(lam) * float(np.sum(np.square(d))) if lam > 0.0 else 0.0)

        tau = 1.0
        accepted = False
        for _ in range(16):
            o_cand = obj_curr + 2.0 * tau * b_tot + (tau * tau) * a_tot
            if o_cand <= obj_curr + 1e-4 * tau * g_dot_d:
                accepted = True
                break
            tau *= 0.5

        if not accepted:
            stop_reason = "line_search_fail"
            break

        q_next = 0.5 * ((q_curr + tau * d) + (q_curr + tau * d).T)
        p_next = 0.5 * ((p_curr + tau * p_d) + (p_curr + tau * p_d).T)
        errs_next = {k: errs_curr[k] + tau * md[k] for k in weights}
        data_next = float(data_curr + 2.0 * tau * b_data + (tau * tau) * a_data)
        obj_next = float(obj_curr + 2.0 * tau * b_tot + (tau * tau) * a_tot)

        m_p = np.zeros_like(p_next)
        for k, wk in weights.items():
            term = m_mats[k].T @ errs_next[k]
            m_p += float(wk) * (term + term.T)
        lam_adj = solve_discrete_lyapunov(a_t, m_p)
        grad_next = 0.5 * (lam_adj + lam_adj.T)
        if lam > 0.0:
            grad_next = grad_next + 2.0 * float(lam) * (q_next - q0)
        grad_next = 0.5 * (grad_next + grad_next.T)

        s = q_next - q_curr
        y = grad_next - grad_curr
        sy = float(np.sum(s * y))
        alpha = float(np.clip(np.sum(s * s) / sy, 1e-4, 1e3)) if sy > 1e-16 else 1.0

        q_curr, p_curr, errs_curr, obj_curr, data_curr, grad_curr = (
            q_next, p_next, errs_next, obj_next, data_next, grad_next
        )
        if snapshot_iter is not None and it == int(snapshot_iter):
            q_s = zgcm.project_psd(q_curr, min_eig=min_eig)
            _, _, os_f, ds_f, gs_f = _eval_state(q_s)
            snap_out = (q_s, _spg_diag(q_s, obj_init, data_init, os_f, ds_f, gs_f, min_eig, tol, it, "maxiter"))

    q_final = zgcm.project_psd(q_curr, min_eig=min_eig)
    _, _, obj_final, data_final, grad_final = _eval_state(q_final)
    diag_final = _spg_diag(q_final, obj_init, data_init, obj_final, data_final, grad_final, min_eig, tol, n_iter, stop_reason)
    if snapshot_iter is not None:
        if snap_out is None:
            snap_out = (q_final.copy(), dict(diag_final))
        diag_final["snapshot"] = snap_out[1]
        diag_final["snapshot_q"] = snap_out[0]
    return q_final, diag_final


# ---------------------------------------------------------------------------
# 2. Gen3-A: Similarity-stabilized AR(5) sparse companion full 4D utilities
# ---------------------------------------------------------------------------


def kalman_filter_arp_full(
    obs_anc: np.ndarray,
    a_comp: np.ndarray,
    q_top: np.ndarray,
    dim: int,
    n_anc: int,
    r_obs: np.ndarray,
    blackout_mask: np.ndarray | None = None,
    capture_p_indices: set[int] | None = None,
    init_state: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Fast sparse companion Kalman filter with blackout skipping & selective P_cov capture."""
    t_len = obs_anc.shape[0]
    state_dim = a_comp.shape[0]
    p = state_dim // dim
    w_top = a_comp[:dim, :]

    if init_state is None:
        q_full = np.zeros((state_dim, state_dim), dtype=float)
        q_full[:dim, :dim] = q_top
        p_cov = solve_discrete_lyapunov(a_comp, q_full)
        p_cov = 0.5 * (p_cov + p_cov.T)
        m = np.zeros(state_dim, dtype=float)
    else:
        m = init_state[0].copy()
        p_cov = init_state[1].copy()

    means = np.zeros((t_len, state_dim), dtype=float)
    captured: dict[int, np.ndarray] = {}
    cap_set = capture_p_indices or set()

    for t in range(t_len):
        if t > 0 or init_state is not None:
            m_next = np.empty_like(m)
            m_next[:dim] = w_top @ m
            if p > 1:
                m_next[dim:] = m[:-dim]
            m = m_next

            wp = w_top @ p_cov
            p_next = np.empty_like(p_cov)
            p_next[:dim, :dim] = wp @ w_top.T + q_top
            if p > 1:
                shift_top = wp[:, :-dim]
                p_next[:dim, dim:] = shift_top
                p_next[dim:, :dim] = shift_top.T
                p_next[dim:, dim:] = p_cov[:-dim, :-dim]
            p_cov = 0.5 * (p_next + p_next.T)

        if blackout_mask is None or not bool(blackout_mask[t]):
            s_mat = p_cov[:n_anc, :n_anc] + r_obs
            s_mat = 0.5 * (s_mat + s_mat.T)
            k_gain = np.linalg.solve(s_mat, p_cov[:n_anc, :]).T
            innov = obs_anc[t] - m[:n_anc]
            m = m + k_gain @ innov
            u_cov = p_cov - k_gain @ p_cov[:n_anc, :]
            p_cov = u_cov - u_cov[:, :n_anc] @ k_gain.T + k_gain @ (r_obs @ k_gain.T)
            p_cov = 0.5 * (p_cov + p_cov.T)

        means[t] = m
        if t in cap_set:
            captured[t] = p_cov.copy()

    return means, captured, (m, p_cov)


def select_arp_filtering_cv(
    st_pre: np.ndarray,
    w_pop: np.ndarray,
    q_top_pop: np.ndarray,
    p: int,
    n_anc: int,
    eval_horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int,
    q_shrink: float,
    q_ridge: float,
    obs_noise: float,
) -> tuple[str | float, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Select AR(p) shrinkage strictly under causal filtering_cv using similarity stabilization."""
    h_max = max(int(h) for h in eval_horizons)
    dim = st_pre.shape[1]
    n_held = dim - n_anc
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)
    r_obs = obs_noise * np.eye(n_anc)
    c_held = np.zeros((n_held, dim * p), dtype=float)
    c_held[:, n_anc:dim] = np.eye(n_held)

    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            z_tr = st_pre[: int(tr_idx[-1]) + h_max + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            if cand == "inf":
                w_c, a_c, _, _, _ = scam.stabilize_companion(w_pop, p=p, cap=cap)
                xs, ys = [], []
                if zc_tr.shape[0] > p:
                    lag_cols = [zc_tr[p - 1 - k : zc_tr.shape[0] - 1 - k] for k in range(p)]
                    xs.append(np.hstack(lag_cols))
                    ys.append(zc_tr[p:])
                x_all, y_all = np.vstack(xs), np.vstack(ys)
            else:
                w_raw, _, x_all, y_all = scam.build_raw_arp([zc_tr], p, float(cand), prior_top=w_pop)
                w_c, a_c, _, _, _ = scam.stabilize_companion(w_raw, p=p, cap=cap)
            q_loc_c = zsm.reg_cov(y_all - x_all @ w_c.T, q_shrink, q_ridge)
            q_mix_c = 0.5 * (q_loc_c + q_top_pop)
            m_f, _, _ = kalman_filter_arp_full(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], a_c, q_mix_c, dim, n_anc, r_obs)
            preds = zsm.forecast_rollout(m_f, a_c, c_held, mu_tr[n_anc:], va_idx, eval_horizons)
            for h in eval_horizons:
                sse += float(np.sum(np.square(preds[int(h)] - st_pre[va_idx + int(h), n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    lag_cols = [zc_b[p - 1 - k : zc_b.shape[0] - 1 - k] for k in range(p)]
    x_b, y_b = np.hstack(lag_cols), zc_b[p:]
    if best_cand == "inf":
        w_fin, a_fin, rho_raw, g_scale, triggered = scam.stabilize_companion(w_pop, p=p, cap=cap)
    else:
        w_raw, _, x_b, y_b = scam.build_raw_arp([zc_b], p, float(best_cand), prior_top=w_pop)
        w_fin, a_fin, rho_raw, g_scale, triggered = scam.stabilize_companion(w_raw, p=p, cap=cap)
    q_top_loc = zsm.reg_cov(y_b - x_b @ w_fin.T, q_shrink, q_ridge)
    q_top_mix = 0.5 * (q_top_loc + q_top_pop)
    return best_cand, a_fin, q_top_loc, q_top_mix, {
        "cand": zsm._cand_key(best_cand),
        "triggered": bool(triggered),
        "rho_raw": float(rho_raw),
        "rho_fixed": float(zsm.spectral_radius(a_fin)),
        "g_scale": float(g_scale),
    }


def path_cov_q_block_top(
    ca_blocks: Sequence[np.ndarray],
    q_top: np.ndarray,
    dim: int,
    horizon: int,
) -> np.ndarray:
    """Exact Sigma_Q(blkdiag(Q_top, 0)) exploiting zero lower companion noise blocks."""
    n_h = ca_blocks[0].shape[0]
    dim_out = horizon * n_h
    sigma_q = np.zeros((dim_out, dim_out), dtype=float)
    q_sym = 0.5 * (q_top + q_top.T)
    ca_top = [blk[:, :dim] for blk in ca_blocks]
    for i in range(horizon):
        for j in range(i, horizon):
            blk = np.zeros((n_h, n_h), dtype=float)
            for s in range(i + 1):
                blk += ca_top[i - s] @ q_sym @ ca_top[j - s].T
            sigma_q[i * n_h : (i + 1) * n_h, j * n_h : (j + 1) * n_h] = blk
            if j != i:
                sigma_q[j * n_h : (j + 1) * n_h, i * n_h : (i + 1) * n_h] = blk.T
    return 0.5 * (sigma_q + sigma_q.T)


def generate_arp_crn(
    a_comp: np.ndarray,
    q_top: np.ndarray,
    dim: int,
    c_held: np.ndarray,
    r_held: np.ndarray,
    mu_h: np.ndarray,
    z0_std: np.ndarray,
    eps_q_57: np.ndarray,
    eps_r: np.ndarray,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
) -> np.ndarray:
    """Fast vectorized AR(p) free-run or filter-init generation sharing 57-D CRN noise."""
    n_roll, length_s, _ = eps_q_57.shape
    w_top = a_comp[:dim, :]
    c_h_T = c_held.T

    if p_init is None:
        q_full = np.zeros_like(a_comp)
        q_full[:dim, :dim] = q_top
        p_0 = solve_discrete_lyapunov(a_comp, q_full)
        p_0 = 0.5 * (p_0 + p_0.T)
        m_0 = np.zeros(a_comp.shape[0], dtype=float)
    else:
        p_0 = 0.5 * (p_init + p_init.T)
        m_0 = np.zeros(a_comp.shape[0], dtype=float) if m_init is None else m_init

    eig_p, vec_p = np.linalg.eigh(p_0)
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]
    eig_q, vec_q = np.linalg.eigh(0.5 * (q_top + q_top.T))
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]
    eig_r, vec_r = np.linalg.eigh(0.5 * (r_held + r_held.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    z = m_0[None, :] + z0_std @ chol_p.T  # (n_roll, state_dim)
    sims = np.empty((n_roll, length_s, c_held.shape[0]), dtype=np.float64)
    w_top_t = w_top.T
    chol_q_t = chol_q.T
    chol_r_t = chol_r.T
    state_dim = a_comp.shape[0]
    for t in range(length_s):
        sims[:, t, :] = mu_h[None, :] + z @ c_h_T + eps_r[:, t, :] @ chol_r_t
        z_next = np.empty((n_roll, state_dim), dtype=np.float64)
        z_next[:, :dim] = z @ w_top_t + eps_q_57[:, t, :] @ chol_q_t
        if state_dim > dim:
            z_next[:, dim:] = z[:, :-dim]
        z = z_next
    return sims


# ---------------------------------------------------------------------------
# 3. Gen3-B: Fixed 57-D S1 + low-rank colored residual memory state u_t in R^m
# ---------------------------------------------------------------------------


def fit_colored_s1_population(
    donor_blks: Sequence[np.ndarray],
    a_s1_pop: np.ndarray,
    m_dim: int,
    q_shrink: float,
    q_ridge: float,
    f_pop_ridge: float,
    f_cap: float,
) -> dict[str, np.ndarray]:
    """Fit orthonormal memory basis U_m, Schur loading B_pop, F_pop, Q_xi_pop, Q_eps_pop on donor residuals."""
    # Strict residual operator consistency: donor residuals computed strictly under a_s1_pop
    res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
    r_acov = zgcm.empirical_autocov(res_donors, [1, 2])
    u_svd, _, _ = np.linalg.svd(np.hstack([r_acov[1], r_acov[2]]), full_matrices=False)
    u_m = u_svd[:, : int(m_dim)]  # (dim, m)

    sigma_r_pop = zsm.reg_cov(np.vstack(res_donors), q_shrink, q_ridge)
    m0 = u_m.T @ sigma_r_pop @ u_m
    m0 = 0.5 * (m0 + m0.T) + 1e-8 * np.eye(int(m_dim))
    b_pop = np.linalg.solve(m0, (sigma_r_pop @ u_m).T).T  # (dim, m)

    v_donors = [r @ u_m for r in res_donors]
    f_pop = zsm.stabilize(zsm.fit_var1_col([(v[:-1], v[1:]) for v in v_donors], f_pop_ridge), f_cap)
    q_xi_pop = zsm.reg_cov(np.vstack([v[1:] - v[:-1] @ f_pop.T for v in v_donors]), q_shrink, q_ridge)
    eps_donors = [r - v @ b_pop.T for r, v in zip(res_donors, v_donors)]
    q_eps_pop = zsm.reg_cov(np.vstack(eps_donors), q_shrink, q_ridge)

    return {
        "u_m": u_m,
        "b_pop": b_pop,
        "f_pop": f_pop,
        "q_xi_pop": q_xi_pop,
        "q_eps_pop": q_eps_pop,
    }


def build_augmented_ssm(
    a_s1: np.ndarray,
    b_load: np.ndarray,
    f_mat: np.ndarray,
    q_eps: np.ndarray,
    q_xi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (57+m)-D upper-block-triangular transition [[A_s1, B], [0, F]] and blkdiag(Q_eps, Q_xi)."""
    dim = a_s1.shape[0]
    m_dim = f_mat.shape[0]
    tot = dim + m_dim
    a_aug = np.zeros((tot, tot), dtype=float)
    a_aug[:dim, :dim] = a_s1
    a_aug[:dim, dim:] = b_load
    a_aug[dim:, dim:] = f_mat
    q_aug = np.zeros((tot, tot), dtype=float)
    q_aug[:dim, :dim] = 0.5 * (q_eps + q_eps.T)
    q_aug[dim:, dim:] = 0.5 * (q_xi + q_xi.T)
    return a_aug, q_aug


def _fit_target_colored_block(
    res_target: np.ndarray,
    u_m: np.ndarray,
    b_load: np.ndarray,
    f_pop: np.ndarray,
    q_xi_pop: np.ndarray,
    q_eps_pop: np.ndarray,
    cand: str | float,
    f_cap: float,
    q_shrink: float,
    q_ridge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v_loc = res_target @ u_m
    if cand == "inf":
        f_mat = f_pop.copy()
    else:
        f_mat = zsm.stabilize(zsm.adapt_var1_col(f_pop, v_loc[:-1], v_loc[1:], float(cand)), f_cap)
    q_xi_loc = zsm.reg_cov(v_loc[1:] - v_loc[:-1] @ f_mat.T, q_shrink, q_ridge)
    q_xi_mix = 0.5 * (q_xi_loc + q_xi_pop)
    eps_loc = res_target - v_loc @ b_load.T
    q_eps_loc = zsm.reg_cov(eps_loc, q_shrink, q_ridge)
    q_eps_mix = 0.5 * (q_eps_loc + q_eps_pop)
    return f_mat, q_xi_loc, q_xi_mix, q_eps_loc, q_eps_mix


def select_colored_f_filtering_cv(
    st_pre: np.ndarray,
    a_s1: np.ndarray,
    pop_colored: dict[str, np.ndarray],
    n_anc: int,
    eval_horizons: Sequence[int],
    f_candidates: Sequence[str | float],
    f_cap: float,
    n_folds: int,
    q_shrink: float,
    q_ridge: float,
    obs_noise: float,
) -> tuple[str | float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select memory dynamics shrinkage F_i strictly under causal (57+m)-D 38-anchor filtering_cv."""
    u_m = pop_colored["u_m"]
    b_pop = pop_colored["b_pop"]
    f_pop = pop_colored["f_pop"]
    q_xi_pop = pop_colored["q_xi_pop"]
    q_eps_pop = pop_colored["q_eps_pop"]

    dim = a_s1.shape[0]
    m_dim = u_m.shape[1]
    n_held = dim - n_anc
    h_max = max(int(h) for h in eval_horizons)
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)

    c_obs_aug = np.zeros((n_anc, dim + m_dim), dtype=float)
    c_obs_aug[:, :n_anc] = np.eye(n_anc)
    c_held_aug = np.zeros((n_held, dim + m_dim), dtype=float)
    c_held_aug[:, n_anc:dim] = np.eye(n_held)
    r_obs = obs_noise * np.eye(n_anc)

    best_cand, best_sse = f_candidates[0], float("inf")
    for cand in f_candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            z_tr = st_pre[: int(tr_idx[-1]) + h_max + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            # Target residuals strictly under a_s1 (never mixed with a_s1_pop!)
            res_tr = zc_tr[1:] - zc_tr[:-1] @ a_s1.T
            f_c, _, q_xi_mix_c, _, q_eps_mix_c = _fit_target_colored_block(
                res_tr, u_m, b_pop, f_pop, q_xi_pop, q_eps_pop, cand, f_cap, q_shrink, q_ridge
            )
            a_aug_c, q_aug_c = build_augmented_ssm(a_s1, b_pop, f_c, q_eps_mix_c, q_xi_mix_c)
            m_f, _ = zsm.kalman_filter(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], a_aug_c, q_aug_c, c_obs_aug, r_obs)
            preds = zsm.forecast_rollout(m_f, a_aug_c, c_held_aug, mu_tr[n_anc:], va_idx, eval_horizons)
            for h in eval_horizons:
                sse += float(np.sum(np.square(preds[int(h)] - st_pre[va_idx + int(h), n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    zc_b = st_pre - st_pre.mean(axis=0)
    res_b = zc_b[1:] - zc_b[:-1] @ a_s1.T
    f_fin, q_xi_loc, q_xi_mix, q_eps_loc, q_eps_mix = _fit_target_colored_block(
        res_b, u_m, b_pop, f_pop, q_xi_pop, q_eps_pop, best_cand, f_cap, q_shrink, q_ridge
    )
    return best_cand, f_fin, q_xi_loc, q_xi_mix, q_eps_loc, q_eps_mix


def colored_moment_diagnostics(
    a_aug: np.ndarray,
    q_aug: np.ndarray,
    a_s1: np.ndarray,
    b_load: np.ndarray,
    gamma_target: dict[int, np.ndarray],
) -> dict[str, float]:
    """Audit stationary P_z fit and lag-1 Yule-Walker conflict resolution with memory cross-cov B P_uz."""
    dim = a_s1.shape[0]
    p_inf = solve_discrete_lyapunov(a_aug, q_aug)
    p_inf = 0.5 * (p_inf + p_inf.T)
    p_z = p_inf[:dim, :dim]
    p_uz = p_inf[dim:, :dim]
    g0 = gamma_target[0]
    g1 = gamma_target[1]
    g1_norm = float(np.linalg.norm(g1, ord="fro")) + 1e-12
    mem_term = b_load @ p_uz
    return {
        "stat_cov_fit_err": float(np.linalg.norm(p_z - g0, ord="fro") / (np.linalg.norm(g0, ord="fro") + 1e-12)),
        "yw_s1_only_on_pz": float(np.linalg.norm(a_s1 @ p_z - g1, ord="fro") / g1_norm),
        "yw_model_rel_err": float(np.linalg.norm((a_s1 @ p_z + mem_term) - g1, ord="fro") / g1_norm),
        "yw_mem_correction_norm": float(np.linalg.norm(mem_term, ord="fro") / g1_norm),
    }


def solve_colored_lyap_q_eps(
    a_s1: np.ndarray,
    b_load: np.ndarray,
    f_mat: np.ndarray,
    q_xi_mix: np.ndarray,
    q_eps_mix: np.ndarray,
    gammas: dict[int, np.ndarray],
    weights: dict[int, float],
    lam: float = 1e-3,
    min_eig: float = 1e-4,
    maxiter: int = 150,
    tol: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """Block-decoupled convex 57-D shifted Lyapunov solve for Q_eps matching multi-lag Gamma_z(k)."""
    dim = a_s1.shape[0]
    a_aug, q_mem_only = build_augmented_ssm(a_s1, b_load, f_mat, np.zeros((dim, dim)), q_xi_mix)
    p_mem = solve_discrete_lyapunov(a_aug, q_mem_only)
    p_mem = 0.5 * (p_mem + p_mem.T)
    max_k = max(weights)
    target_shift = {}
    ak_aug = np.eye(a_aug.shape[0], dtype=float)
    ak_blocks = [ak_aug]
    for _ in range(max_k):
        ak_aug = ak_aug @ a_aug
        ak_blocks.append(ak_aug)
    for k in weights:
        target_shift[k] = (ak_blocks[k] @ p_mem)[:dim, :dim]

    return solve_lyapunov_moment_q_strict(
        a_s1,
        gammas,
        weights,
        q0=q_eps_mix,
        lam=lam,
        min_eig=min_eig,
        maxiter=maxiter,
        tol=tol,
        target_shift=target_shift,
    )


def generate_colored_crn(
    a_aug: np.ndarray,
    q_aug: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    mu_h: np.ndarray,
    z0_std_aug: np.ndarray,
    eps_q_z_57: np.ndarray,
    eps_q_u_m: np.ndarray,
    eps_r: np.ndarray,
    dim_z: int = 57,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
) -> np.ndarray:
    """CRN generation for (57+m)-D augmented SSM sharing exact 57-D z noise + independent m-D u_t noise."""
    n_roll, length_s, _ = eps_q_z_57.shape
    if p_init is None:
        p_0 = solve_discrete_lyapunov(a_aug, q_aug)
        p_0 = 0.5 * (p_0 + p_0.T)
        m_0 = np.zeros(a_aug.shape[0], dtype=float)
    else:
        p_0 = 0.5 * (p_init + p_init.T)
        m_0 = np.zeros(a_aug.shape[0], dtype=float) if m_init is None else m_init

    eig_p, vec_p = np.linalg.eigh(p_0)
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]
    eig_qz, vec_qz = np.linalg.eigh(0.5 * (q_aug[:dim_z, :dim_z] + q_aug[:dim_z, :dim_z].T))
    chol_qz = vec_qz * np.sqrt(np.maximum(eig_qz, 0.0))[None, :]
    eig_qu, vec_qu = np.linalg.eigh(0.5 * (q_aug[dim_z:, dim_z:] + q_aug[dim_z:, dim_z:].T))
    chol_qu = vec_qu * np.sqrt(np.maximum(eig_qu, 0.0))[None, :]
    eig_r, vec_r = np.linalg.eigh(0.5 * (r_held + r_held.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    state = m_0[None, :] + z0_std_aug @ chol_p.T
    sims = np.empty((n_roll, length_s, c_held.shape[0]), dtype=np.float64)
    a_t, ch_t, cqz_t, cqu_t, cr_t = a_aug.T, c_held.T, chol_qz.T, chol_qu.T, chol_r.T
    for t in range(length_s):
        sims[:, t, :] = mu_h[None, :] + state @ ch_t + eps_r[:, t, :] @ cr_t
        nxt = state @ a_t
        nxt[:, :dim_z] += eps_q_z_57[:, t, :] @ cqz_t
        nxt[:, dim_z:] += eps_q_u_m[:, t, :] @ cqu_t
        state = nxt
    return sims


# ---------------------------------------------------------------------------
# 4. Section 6 Exact Handoff Decomposition & Full 4D Evaluation Harness
# ---------------------------------------------------------------------------


def handoff_exact_decomposition(
    a_g: np.ndarray,
    q_g: np.ndarray,
    c_h: np.ndarray,
    r_h: np.ndarray,
    mu_h: np.ndarray,
    m_init_list: Sequence[np.ndarray],
    p_init_list: Sequence[np.ndarray],
    origin_idx: Sequence[int],
    st_held: np.ndarray,
    prob_normals: dict[int, np.ndarray],
    path_horizon: int = 15,
    ca_blocks: Sequence[np.ndarray] | None = None,
    sig_q: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact Section 6 analytical covariance/mean handoff decomposition & generator conditional path score."""
    n_h = c_h.shape[0]
    p_inf = solve_discrete_lyapunov(a_g, 0.5 * (q_g + q_g.T))
    p_inf = 0.5 * (p_inf + p_inf.T)
    v_inf_base = float(np.trace(c_h @ p_inf @ c_h.T + r_h) / float(n_h))
    v_inf = v_inf_base + 1e-12

    if ca_blocks is None:
        _, ca_blocks_use = zrhm.path_cov_components(a_g, c_h, path_horizon)
    else:
        ca_blocks_use = ca_blocks

    if sig_q is None:
        sig_q_use = zrhm.path_cov_q_block(ca_blocks_use, q_g, path_horizon)
    else:
        sig_q_use = sig_q

    cov_ratios, mean_shares, tot_ratios = [], [], []
    h5s, h10s, h15s, nlls, ess, covs90 = [], [], [], [], [], []

    for o_t, m0, pf in zip(origin_idx, m_init_list, p_init_list):
        dp = 0.5 * ((pf - p_inf) + (pf - p_inf).T)
        v_cov_sum = 0.0
        e_mean_sum = 0.0
        preds_h = []
        for h in range(path_horizon):
            # Exact low-rank projection: trace(C A^h dp (C A^h)^T) / n_h without forming full P_h
            cah = ca_blocks_use[h]
            v_cov_h = v_inf_base + float(np.sum((cah @ dp) * cah)) / float(n_h)
            ym_h = cah @ m0
            e_mean_h = float(np.mean(np.square(ym_h)))
            v_cov_sum += v_cov_h
            e_mean_sum += e_mean_h
            preds_h.append(mu_h + ca_blocks_use[h + 1] @ m0)

        v_cov_avg = v_cov_sum / float(path_horizon)
        e_mean_avg = e_mean_sum / float(path_horizon)
        e_tot_avg = v_cov_avg + e_mean_avg
        cov_ratios.append(v_cov_avg / v_inf)
        mean_shares.append(e_mean_avg / max(e_tot_avg, 1e-12))
        tot_ratios.append(e_tot_avg / v_inf)

        pred_seq = np.vstack(preds_h)
        true_seq = st_held[int(o_t) + 1 : int(o_t) + path_horizon + 1]
        i5, i10, i15 = min(4, path_horizon - 1), min(9, path_horizon - 1), min(14, path_horizon - 1)
        h5s.append(float(np.sqrt(np.mean(np.square(pred_seq[i5] - true_seq[i5])))))
        h10s.append(float(np.sqrt(np.mean(np.square(pred_seq[i10] - true_seq[i10])))))
        h15s.append(float(np.sqrt(np.mean(np.square(pred_seq[i15] - true_seq[i15])))))

        sig_init = zrhm.path_cov_init_block(ca_blocks_use, pf, r_h, path_horizon)
        sigma_p = 0.5 * ((sig_init + sig_q_use) + (sig_init + sig_q_use).T)
        nll_v, es_v, c90_v = zrhm.path_prob_scores_with_cov90(true_seq - pred_seq, sigma_p, prob_normals[int(o_t)])
        nlls.append(nll_v)
        ess.append(es_v)
        covs90.append(c90_v)

    return {
        "handoff_cond_cov_ratio": float(np.mean(cov_ratios)),
        "handoff_cond_mean_share": float(np.mean(mean_shares)),
        "handoff_total_energy_ratio": float(np.mean(tot_ratios)),
        "handoff_gen_h5_rmse": float(np.mean(h5s)),
        "handoff_gen_h10_rmse": float(np.mean(h10s)),
        "handoff_gen_h15_rmse": float(np.mean(h15s)),
        "handoff_gen_joint_nll": float(np.mean(nlls)),
        "handoff_gen_energy": float(np.mean(ess)),
        "handoff_gen_cov90": float(np.mean(covs90)),
    }


def _eval_pred_and_prob(
    st: np.ndarray,
    mu_h: np.ndarray,
    m_cont: np.ndarray,
    p_cont: dict[int, np.ndarray] | np.ndarray,
    a_pred: np.ndarray,
    q_pred_top: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
    h_list: Sequence[int],
    ph: int,
    stride: int,
    prob_normals: dict[int, np.ndarray],
    ca_blocks: Sequence[np.ndarray] | None = None,
    sig_q: np.ndarray | None = None,
    top_dim: int | None = None,
) -> tuple[dict[str, float], list[np.ndarray], np.ndarray]:
    """Evaluate point forecasts + 15-step conditional path NLL/ES/Cov90; return reusable ca_blocks/sig_q."""
    n_anc = st.shape[1] - c_held.shape[0]
    if ca_blocks is None:
        _, ca_use = zrhm.path_cov_components(a_pred, c_held, ph)
    else:
        ca_use = ca_blocks
    if sig_q is None:
        if top_dim is not None:
            sig_q_use = path_cov_q_block_top(ca_use, q_pred_top, top_dim, ph)
        else:
            sig_q_use = zrhm.path_cov_q_block(ca_use, q_pred_top, ph)
    else:
        sig_q_use = sig_q

    metrics: dict[str, float] = {}
    for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
        short = "spon" if cond == "spontaneous" else "tran"
        rmses_h = []
        for h in h_list:
            orig = zps.origins(iv, 780, int(h), stride)
            pred = zsm.forecast_rollout(m_cont, a_pred, c_held, mu_h, orig, [int(h)])[int(h)]
            _, rmse = zps.score_prediction(pred, st[orig + int(h), n_anc:])
            metrics[f"{short}_h{int(h)}_rmse"] = rmse
            rmses_h.append(rmse)
        metrics[f"{short}_mean_rmse"] = float(np.mean(rmses_h))

        orig_p = zps.origins(iv, 780, ph, stride)
        pred_seqs = zsm.forecast_rollout(m_cont, a_pred, c_held, mu_h, orig_p, range(1, ph + 1))
        nlls, ess, covs90 = [], [], []
        for k_i, o_t in enumerate(orig_p):
            p_o = p_cont[int(o_t)]
            sig_init = zrhm.path_cov_init_block(ca_use, p_o, r_held, ph)
            sigma_p = 0.5 * ((sig_init + sig_q_use) + (sig_init + sig_q_use).T)
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
            true_seq = st[int(o_t) + 1 : int(o_t) + ph + 1, n_anc:]
            nll_v, es_v, c90_v = zrhm.path_prob_scores_with_cov90(true_seq - mean_seq, sigma_p, prob_normals[int(o_t)])
            nlls.append(nll_v)
            ess.append(es_v)
            covs90.append(c90_v)
        metrics[f"{short}_joint_nll"] = float(np.mean(nlls))
        metrics[f"{short}_energy"] = float(np.mean(ess))
        metrics[f"{short}_cov90"] = float(np.mean(covs90))

    return metrics, ca_use, sig_q_use


def _score_assim_and_gaps(
    st_held: np.ndarray,
    mu_h: np.ndarray,
    c_held: np.ndarray,
    m_cont: np.ndarray,
    m_gaps: dict[int, np.ndarray],
    spon_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    gap_start_map: dict[int, int],
) -> dict[str, float]:
    """Score continuous assimilation + 10/20/30s post-blackout recovery on [480, 510)."""
    recon_spon = mu_h + m_cont[spon_iv[0] : spon_iv[1]] @ c_held.T
    _, online_recon = zps.score_prediction(recon_spon, st_held[spon_iv[0] : spon_iv[1]])
    true_eval = st_held[eval_iv[0] : eval_iv[1]]
    cont_pred = mu_h + m_cont[eval_iv[0] : eval_iv[1]] @ c_held.T
    _, cont_rmse = zps.score_prediction(cont_pred, true_eval)
    out = {"online_recon_rmse": online_recon}
    for dur, g_start in gap_start_map.items():
        # m_gaps[dur] is evaluated on [g_start, eval_iv[1]), slice last (eval_iv[1] - eval_iv[0]) steps
        len_ev = eval_iv[1] - eval_iv[0]
        gap_pred = mu_h + m_gaps[dur][-len_ev:] @ c_held.T
        _, post_rmse = zps.score_prediction(gap_pred, true_eval)
        d_sync = np.sqrt(np.mean(np.square(gap_pred - cont_pred), axis=1))
        out[f"gap{dur}_cont_eval_rmse"] = cont_rmse
        out[f"gap{dur}_post_gap_rmse"] = post_rmse
        out[f"gap{dur}_delta_gap_rmse"] = float(post_rmse - cont_rmse)
        out[f"gap{dur}_j_sync"] = float(np.sum(np.square(d_sync)))
    return out


def _dense_filter_slice(
    obs_slice: np.ndarray,
    a: np.ndarray,
    q: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    m_start: np.ndarray,
    p_start: np.ndarray,
    blackout_mask: np.ndarray,
) -> np.ndarray:
    """Propagate dense Kalman filter from an existing posterior state across a sliced blackout window."""
    m = m_start.copy()
    p = p_start.copy()
    d = a.shape[0]
    eye_d = np.eye(d, dtype=float)
    ct = c_obs.T
    m_out = np.empty((len(obs_slice), d), dtype=float)
    for t in range(len(obs_slice)):
        m = a @ m
        p = a @ p @ a.T + q
        p = 0.5 * (p + p.T)
        if not bool(blackout_mask[t]):
            s = c_obs @ p @ ct + r_obs
            s = 0.5 * (s + s.T)
            k = np.linalg.solve(s, c_obs @ p).T
            innov = obs_slice[t] - c_obs @ m
            m = m + k @ innov
            ikc = eye_d - k @ c_obs
            p = ikc @ p @ ikc.T + k @ r_obs @ k.T
            p = 0.5 * (p + p.T)
        m_out[t] = m
    return m_out


def _pair_contrast(rows: dict, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["routes"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["routes"][ref][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = lower_better and ("joint_nll" not in key) and ("delta_gap" not in key) and ("cov90" not in key) and np.all(vals_r > 1e-12)
    pcts = 100.0 * diffs / vals_r if can_pct else np.full_like(diffs, np.nan)
    return {
        "n_fish": int(len(rows)),
        "wins": int(np.sum(diffs > 0.0)),
        "mean_cand": float(np.mean(vals_c)),
        "mean_ref": float(np.mean(vals_r)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "mean_rel_pct": float(np.mean(pcts)) if can_pct else None,
        "median_rel_pct": float(np.median(pcts)) if can_pct else None,
    }


def _gen2_bound_bundle(
    a_s0: np.ndarray,
    a_s1: np.ndarray,
    gammas_raw: dict[int, np.ndarray],
    gammas_unb: dict[int, np.ndarray],
    scales_fw: dict[int, float],
    weights: dict[int, float],
    q0_s1: np.ndarray | None,
    g2b_cfg: dict,
    run_spg: bool,
) -> dict:
    """Compute unconstrained lower bounds and (for S1 target) strict 80 vs 400 SPG decomposition."""
    lb_s0_raw = unconstrained_multilag_lower_bound(a_s0, gammas_raw, weights, scales=None)
    lb_s0_fw = unconstrained_multilag_lower_bound(a_s0, gammas_raw, weights, scales=scales_fw)
    lb_s0_unb = unconstrained_multilag_lower_bound(a_s0, gammas_unb, weights, scales=None)

    lb_s1_raw = unconstrained_multilag_lower_bound(a_s1, gammas_raw, weights, scales=None)
    lb_s1_fw = unconstrained_multilag_lower_bound(a_s1, gammas_raw, weights, scales=scales_fw)
    lb_s1_unb = unconstrained_multilag_lower_bound(a_s1, gammas_unb, weights, scales=None)

    out = {
        "s0_unc_raw_loss": lb_s0_raw["loss_unc"],
        "s0_unc_raw_rel_rmse": lb_s0_raw["rel_rmse"],
        "s0_unc_fw_loss": lb_s0_fw["loss_unc"],
        "s0_unc_fw_rel_rmse": lb_s0_fw["rel_rmse"],
        "s0_unc_unb_loss": lb_s0_unb["loss_unc"],
        "s0_unc_unb_rel_rmse": lb_s0_unb["rel_rmse"],
        "s1_unc_raw_loss": lb_s1_raw["loss_unc"],
        "s1_unc_raw_rel_rmse": lb_s1_raw["rel_rmse"],
        "s1_unc_raw_neg_eigs": lb_s1_raw["p_unc_neg_eigs"],
        "s1_unc_fw_loss": lb_s1_fw["loss_unc"],
        "s1_unc_fw_rel_rmse": lb_s1_fw["rel_rmse"],
        "s1_unc_unb_loss": lb_s1_unb["loss_unc"],
        "s1_unc_unb_rel_rmse": lb_s1_unb["rel_rmse"],
        "s1_target_energy": lb_s1_raw["target_energy"],
        "s1_target_energy_unb": lb_s1_unb["target_energy"],
    }
    if run_spg and q0_s1 is not None:
        lam = float(g2b_cfg["q_reg_lambda"])
        min_eig = float(g2b_cfg["q_min_eig"])
        tol = float(g2b_cfg["spg_tol"])
        it80 = int(g2b_cfg["spg_maxiter_ref"])
        it400 = int(g2b_cfg["spg_maxiter_tight"])

        q_400, d_400 = solve_lyapunov_moment_q_strict(
            a_s1, gammas_raw, weights, q0_s1, lam, min_eig, it400, tol, snapshot_iter=it80
        )
        d_80 = d_400.pop("snapshot")
        q_80 = d_400.pop("snapshot_q")
        _, d_400_lam0 = solve_lyapunov_moment_q_strict(a_s1, gammas_raw, weights, q0_s1, 0.0, min_eig, it400, tol)
        q_400_fw, d_400_fw = solve_lyapunov_moment_q_strict(a_s1, gammas_raw, weights, q0_s1, lam, min_eig, it400, tol, scales=scales_fw)

        e_raw = max(lb_s1_raw["target_energy"], 1e-12)
        out.update(
            {
                "spg80_data_loss": d_80["data_loss_opt"],
                "spg80_obj": d_80["obj_opt"],
                "spg80_kkt_res": d_80["kkt_res"],
                "spg80_converged": 1.0 if d_80["converged"] else 0.0,
                "spg80_stop_reason": d_80["stop_reason"],
                "spg80_iter": float(d_80["n_iter"]),
                "spg400_data_loss": d_400["data_loss_opt"],
                "spg400_obj": d_400["obj_opt"],
                "spg400_kkt_res": d_400["kkt_res"],
                "spg400_converged": 1.0 if d_400["converged"] else 0.0,
                "spg400_stop_reason": d_400["stop_reason"],
                "spg400_iter": float(d_400["n_iter"]),
                "spg400_lam0_data_loss": d_400_lam0["data_loss_opt"],
                "spg400_lam0_kkt_res": d_400_lam0["kkt_res"],
                "spg400_lam0_converged": 1.0 if d_400_lam0["converged"] else 0.0,
                "spg400_fw_data_loss": d_400_fw["data_loss_opt"],
                "spg400_fw_rel_rmse": float(np.sqrt(max(d_400_fw["data_loss_opt"], 0.0) / e_raw)),
                "spg400_fw_kkt_res": d_400_fw["kkt_res"],
                "spg400_fw_converged": 1.0 if d_400_fw["converged"] else 0.0,
                "decomp_structural_lb": lb_s1_raw["loss_unc"],
                "decomp_psd_cost": float(d_400_lam0["data_loss_opt"] - lb_s1_raw["loss_unc"]),
                "decomp_reg_cost": float(d_400["data_loss_opt"] - d_400_lam0["data_loss_opt"]),
                "decomp_opt_gap_80_400_data": float(d_80["data_loss_opt"] - d_400["data_loss_opt"]),
                "decomp_opt_gap_80_400_obj": float(d_80["obj_opt"] - d_400["obj_opt"]),
                "_q_80": q_80,
                "_q_400": q_400,
                "_q_400_fw": q_400_fw,
            }
        )
    return out


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    ph = int(protocol["model"]["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_durs = [int(v) for v in clock["blackout_durations_s"]]
    gap_end = int(clock["blackout_end_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    gap_start_map = {dur: gap_end - dur for dur in gap_durs}
    handoff_origins = [int(v) for v in clock["handoff_origins_s"]]

    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    n_folds = int(model["cv"]["n_folds"])
    cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["cv"]["candidates"]]

    s1_cfg = model["s1_multi_horizon"]
    s1_horizons = [int(v) for v in s1_cfg["train_horizons_s"]]
    maxiter_pop = int(s1_cfg["maxiter_pop"])
    maxiter_adapt = int(s1_cfg["maxiter_adapt"])

    g2b_cfg = model["gen2_bound"]
    g2_lags = [int(k) for k in g2b_cfg["lags"]]
    w_gen2 = zgcm._build_lag_weights(g2_lags, w0=float(g2b_cfg["w0"]))

    ar5_cfg = model["gen3_a_ar5"]
    ar_p = int(ar5_cfg["order_p"])
    ar_cap = float(ar5_cfg["cap"])

    col_cfg = model["gen3_b_colored_s1"]
    m_dims = [int(v) for v in col_cfg["memory_dims"]]
    f_cap = float(col_cfg["f_cap"])
    f_pop_ridge = float(col_cfg["f_pop_ridge"])
    f_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in col_cfg["f_cv_candidates"]]
    lyap_gen_maxiter = int(col_cfg["lyap_gen_maxiter"])
    lyap_gen_lam = float(col_cfg["lyap_gen_lambda"])
    q_eps_min_eig = float(col_cfg["q_eps_min_eig"])

    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish}
    full_states: dict[str, np.ndarray] = {}
    donor_centered: dict[str, np.ndarray] = {}
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, view in views.items():
        st = np.hstack([view.context[:, anchors], view.probe[:, held]])
        full_states[name] = st
        seg = st[:donor_stop]
        centered = seg - seg.mean(axis=0)
        donor_centered[name] = centered
        donor_pairs[name] = (centered[:-1], centered[1:])

    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs_57 = obs_noise * np.eye(n_anc)
    r_held_57 = obs_noise * np.eye(n_held)

    c_obs_ar5 = np.zeros((n_anc, n_tot * ar_p), dtype=float)
    c_obs_ar5[:, :n_anc] = np.eye(n_anc)
    c_held_ar5 = np.zeros((n_held, n_tot * ar_p), dtype=float)
    c_held_ar5[:, n_anc:n_tot] = np.eye(n_held)

    spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
    tran_orig_p = zps.origins(tran_iv, 780, ph, stride)
    all_prob_origs = sorted({int(v) for v in spon_orig_p} | {int(v) for v in tran_orig_p} | set(handoff_origins))
    capture_indices_all = set(all_prob_origs) | {g_s - 1 for g_s in gap_start_map.values()}

    rows: dict[str, dict] = {}
    ar5_audit_pop: list[dict] = []
    ar5_audit_adapt: list[dict] = []
    colored_select_log: dict[str, list[str]] = {f"m{m}": [] for m in m_dims}
    all_rho_ok = True

    for f_idx, name in enumerate(fish):
        t_fish = time.time()
        donors = [d for d in fish if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        gamma_pop_raw = zgcm.empirical_autocov(donor_blks, g2_lags)
        gamma_pop_unb = empirical_autocov_unbiased(donor_blks, g2_lags)
        scales_pop_fw = finite_window_scales_blocks(g2_lags, [d.shape[0] for d in donor_blks])

        # S0 & S1 57-D population priors
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        q_s0_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s0_pop.T for d in donors]), q_shrink, q_ridge)

        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)

        # Gen3-A AR(5) population prior with similarity-preserving stabilization
        w_ar5_raw, _, x_ar5_pop, y_ar5_pop = scam.build_raw_arp(donor_blks, ar_p, pop_ridge)
        w_ar5_pop, a_ar5_pop, rho_ar5_raw, g_ar5_pop, trig_ar5_pop = scam.stabilize_companion(w_ar5_raw, p=ar_p, cap=ar_cap)
        q_ar5_pop = zsm.reg_cov(y_ar5_pop - x_ar5_pop @ w_ar5_pop.T, q_shrink, q_ridge)
        ar5_audit_pop.append({"fish": name, "triggered": trig_ar5_pop, "rho_raw": float(rho_ar5_raw), "rho_fixed": float(zsm.spectral_radius(a_ar5_pop)), "g_scale": float(g_ar5_pop)})

        # Gen3-B colored residual memory population priors (strictly under a_s1_pop)
        colored_pops = {
            m: fit_colored_s1_population(donor_blks, a_s1_pop, m, q_shrink, q_ridge, f_pop_ridge, f_cap)
            for m in m_dims
        }

        rows[name] = {"gen2_bound": {}, "colored_yw": {}, "routes": {}}
        rows[name]["gen2_bound"]["P_pop"] = _gen2_bound_bundle(
            a_s0_pop, a_s1_pop, gamma_pop_raw, gamma_pop_unb, scales_pop_fw, w_gen2, None, g2b_cfg, run_spg=False
        )
        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
        real_spon_centered = real_spon_held - real_spon_held.mean(axis=0)
        p_real_held = (real_spon_centered.T @ real_spon_centered) / float(real_spon_held.shape[0])

        # Shared probabilistic CRN normals indexed by origin_t
        prob_normals = {
            o_t: np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
                (2, int(prob_cfg["energy_draws"]), ph * n_held)
            )
            for o_t in all_prob_origs
        }

        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            mu_h = mu_b[n_anc:]
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            # 57-D S0 & S1 adaptation
            _, a_s0 = zfhm.select_57d_regime_cv(
                "filtering_cv", st_pre, a_s0_pop, q_s0_pop, n_anc, h_list, cands, cap, n_folds, q_shrink, q_ridge, obs_noise
            )
            q_s0_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s0.T, q_shrink, q_ridge)
            q_s0_mix = 0.5 * (q_s0_loc + q_s0_pop)

            _, a_s1, _ = zrhm.select_s1_filtering_cv(
                st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, cands, cap, n_folds, maxiter_adapt, q_shrink, q_ridge, obs_noise
            )
            q_s1_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s1.T, q_shrink, q_ridge)
            q_s1_mix = 0.5 * (q_s1_loc + q_s1_pop)
            all_rho_ok &= (zsm.spectral_radius(a_s0) <= cap + 1e-9) and (zsm.spectral_radius(a_s1) <= cap + 1e-9)

            # Moments & Gen2-Bound decomposition (80 vs 400 + finite window)
            gamma_loc_raw = zgcm.empirical_autocov([zc_pre], g2_lags)
            gamma_loc_unb = empirical_autocov_unbiased([zc_pre], g2_lags)
            scales_loc_fw = finite_window_scales_blocks(g2_lags, [b])
            gamma_mix_raw = {k: 0.5 * gamma_loc_raw[k] + 0.5 * gamma_pop_raw[k] for k in g2_lags}
            gamma_mix_unb = {k: 0.5 * gamma_loc_unb[k] + 0.5 * gamma_pop_unb[k] for k in g2_lags}
            scales_mix_fw = finite_window_scales_mix(g2_lags, b, donor_stop)

            b_loc = _gen2_bound_bundle(
                a_s0, a_s1, gamma_loc_raw, gamma_loc_unb, scales_loc_fw, w_gen2, q_s1_loc, g2b_cfg, run_spg=True
            )
            b_mix = _gen2_bound_bundle(
                a_s0, a_s1, gamma_mix_raw, gamma_mix_unb, scales_mix_fw, w_gen2, q_s1_mix, g2b_cfg, run_spg=True
            )
            q_g4_mix_400 = b_mix.pop("_q_400")
            q_g4_mix_fw = b_mix.pop("_q_400_fw")
            for tmp_k in ("_q_80", "_q_400", "_q_400_fw"):
                b_loc.pop(tmp_k, None)
            b_mix.pop("_q_80", None)
            rows[name]["gen2_bound"][f"P_loc_b{b}"] = b_loc
            rows[name]["gen2_bound"][f"P_mix_b{b}"] = b_mix

            # Shared CRN 57-D noise tensors across ALL routes for this (fish, budget)
            n_roll = int(gen_cfg["n_rollouts"])
            len_g = int(gen_cfg["length_s"])
            rng_f = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 1])
            z0_57_free = rng_f.standard_normal((n_roll, n_tot))
            eq_57_free = rng_f.standard_normal((n_roll, len_g, n_tot))
            er_19_free = rng_f.standard_normal((n_roll, len_g, n_held))

            rng_i = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
            z0_57_finit = rng_i.standard_normal((n_roll, n_tot))
            eq_57_finit = rng_i.standard_normal((n_roll, len_g, n_tot))
            er_19_finit = rng_i.standard_normal((n_roll, len_g, n_held))

            # Helper to evaluate any dense (d <= 73) route's full 4D metrics
            def _eval_dense_system(
                a_f: np.ndarray,
                q_f: np.ndarray,
                a_p: np.ndarray,
                q_p: np.ndarray,
                a_g: np.ndarray,
                q_g: np.ndarray,
                c_obs_d: np.ndarray,
                c_h_d: np.ndarray,
                m_cont_pre: np.ndarray | None = None,
                p_cont_pre: np.ndarray | None = None,
                m_gaps_pre: dict[int, np.ndarray] | None = None,
                z0_extra_free: np.ndarray | None = None,
                z0_extra_finit: np.ndarray | None = None,
                eq_u_free: np.ndarray | None = None,
                eq_u_finit: np.ndarray | None = None,
            ) -> tuple[dict[str, float], np.ndarray, np.ndarray, dict[int, np.ndarray]]:
                if m_cont_pre is None or p_cont_pre is None:
                    m_c, p_c = zsm.kalman_filter(obs_anc_all, a_f, q_f, c_obs_d, r_obs_57, blackout_mask=None)
                else:
                    m_c, p_c = m_cont_pre, p_cont_pre

                if m_gaps_pre is None:
                    m_gs: dict[int, np.ndarray] = {}
                    for dur, g_s in gap_start_map.items():
                        bmask = np.zeros(eval_iv[1] - g_s, dtype=bool)
                        bmask[: gap_end - g_s] = True
                        m_gs[dur] = _dense_filter_slice(
                            obs_anc_all[g_s : eval_iv[1]], a_f, q_f, c_obs_d, r_obs_57, m_c[g_s - 1], p_c[g_s - 1], bmask
                        )
                else:
                    m_gs = m_gaps_pre

                pred_prob, _, _ = _eval_pred_and_prob(
                    st, mu_h, m_c, p_c, a_p, q_p, c_h_d, r_held_57, spon_iv, tran_iv, h_list, ph, stride, prob_normals
                )
                assim_m = _score_assim_and_gaps(
                    st[:, n_anc:], mu_h, c_h_d, m_c, m_gs, spon_iv, eval_iv, gap_start_map
                )

                # CRN generation
                if eq_u_free is None:
                    s_free = zrhm.generate_free_run_crn(a_g, q_g, c_h_d, r_held_57, mu_h, z0_57_free, eq_57_free, er_19_free)
                    s_finit, _ = zrhm.filter_init_generation_crn(
                        a_g, q_g, c_h_d, r_held_57, mu_h, m_c[spon_iv[0]], p_c[spon_iv[0]], z0_57_finit, eq_57_finit, er_19_finit
                    )
                else:
                    z0_aug_f = np.hstack([z0_57_free, z0_extra_free])
                    z0_aug_i = np.hstack([z0_57_finit, z0_extra_finit])
                    s_free = generate_colored_crn(a_g, q_g, c_h_d, r_held_57, mu_h, z0_aug_f, eq_57_free, eq_u_free, er_19_free)
                    s_finit = generate_colored_crn(
                        a_g, q_g, c_h_d, r_held_57, mu_h, z0_aug_i, eq_57_finit, eq_u_finit, er_19_finit,
                        m_init=m_c[spon_iv[0]], p_init=p_c[spon_iv[0]]
                    )
                g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
                g_finit = zsm.generation_metrics(real_spon_held, s_finit, max_lag=int(gen_cfg["acf_max_lag"]))
                p_inf_g = solve_discrete_lyapunov(a_g, 0.5 * (q_g + q_g.T))
                p_inf_g = 0.5 * (p_inf_g + p_inf_g.T)
                stat_real = float(np.sqrt(np.mean(np.square((c_h_d @ p_inf_g @ c_h_d.T + r_held_57) - p_real_held))))

                handoff_m = handoff_exact_decomposition(
                    a_g,
                    q_g,
                    c_h_d,
                    r_held_57,
                    mu_h,
                    [m_c[o] for o in handoff_origins],
                    [p_c[o] for o in handoff_origins],
                    handoff_origins,
                    st[:, n_anc:],
                    prob_normals,
                    path_horizon=ph,
                )
                route_dict = {
                    **pred_prob,
                    **assim_m,
                    "log_psd_rmse": g_free["log_psd_rmse"],
                    "acf_rmse": g_free["acf_rmse"],
                    "spatial_cov_rmse": g_free["spatial_cov_rmse"],
                    "filter_init_log_psd_rmse": g_finit["log_psd_rmse"],
                    "filter_init_acf_rmse": g_finit["acf_rmse"],
                    "filter_init_spatial_cov_rmse": g_finit["spatial_cov_rmse"],
                    "stationary_cov_vs_real_rmse": stat_real,
                    **handoff_m,
                }
                return route_dict, m_c, p_c, m_gs

            # --- Routes R0, R0_fw, and R3 (shared S1 filter!) ---
            r0_dict, m_s1, p_s1, mg_s1 = _eval_dense_system(
                a_s1, q_s1_mix, a_s1, q_s1_mix, a_s1, q_g4_mix_400, c_obs_57, c_held_57
            )
            rows[name]["routes"][f"R0_b{b}"] = r0_dict

            r0fw_dict, _, _, _ = _eval_dense_system(
                a_s1, q_s1_mix, a_s1, q_s1_mix, a_s1, q_g4_mix_fw, c_obs_57, c_held_57, m_s1, p_s1, mg_s1
            )
            rows[name]["routes"][f"R0_fw_b{b}"] = r0fw_dict

            # Route R3: S1 filter & S1 forecast, A0_local generator
            r3_dict, _, _, _ = _eval_dense_system(
                a_s1, q_s1_mix, a_s1, q_s1_mix, a_s0, q_s0_loc, c_obs_57, c_held_57, m_s1, p_s1, mg_s1
            )
            # R3 Dual-Law Divergence Audit: what happens when A0_local makes path forecasts from S1 posterior,
            # and when A0_local itself assimilates/re-syncs?
            r3_gen_law, _, _ = _eval_pred_and_prob(
                st, mu_h, m_s1, p_s1, a_s0, q_s0_loc, c_held_57, r_held_57, spon_iv, tran_iv, h_list, ph, stride, prob_normals
            )
            for k_law, v_law in r3_gen_law.items():
                r3_dict[f"r3_gen_{k_law}"] = float(v_law)

            m_s0, p_s0 = zsm.kalman_filter(obs_anc_all, a_s0, q_s0_mix, c_obs_57, r_obs_57, blackout_mask=None)
            mg_s0 = {}
            for dur, g_s in gap_start_map.items():
                bmask = np.zeros(eval_iv[1] - g_s, dtype=bool)
                bmask[: gap_end - g_s] = True
                mg_s0[dur] = _dense_filter_slice(obs_anc_all[g_s : eval_iv[1]], a_s0, q_s0_mix, c_obs_57, r_obs_57, m_s0[g_s - 1], p_s0[g_s - 1], bmask)
            r3_a0_assim = _score_assim_and_gaps(st[:, n_anc:], mu_h, c_held_57, m_s0, mg_s0, spon_iv, eval_iv, gap_start_map)
            for k_a0, v_a0 in r3_a0_assim.items():
                r3_dict[f"r3_a0_{k_a0}"] = float(v_a0)
            rows[name]["routes"][f"R3_b{b}"] = r3_dict

            # --- Routes R1_mix & R1_loc: Similarity-stabilized AR(5) 285-D ---
            _, a_ar5, q_ar5_loc, q_ar5_mix, ar5_diag = select_arp_filtering_cv(
                st_pre, w_ar5_pop, q_ar5_pop, ar_p, n_anc, h_list, cands, ar_cap, n_folds, q_shrink, q_ridge, obs_noise
            )
            ar5_audit_adapt.append({"fish": name, "budget": b, **ar5_diag})
            all_rho_ok &= zsm.spectral_radius(a_ar5) <= ar_cap + 1e-9

            m_ar5, p_ar5_cap, _ = kalman_filter_arp_full(
                obs_anc_all, a_ar5, q_ar5_mix, n_tot, n_anc, r_obs_57, blackout_mask=None, capture_p_indices=capture_indices_all
            )
            mg_ar5: dict[int, np.ndarray] = {}
            for dur, g_s in gap_start_map.items():
                bmask = np.zeros(eval_iv[1] - g_s, dtype=bool)
                bmask[: gap_end - g_s] = True
                mg_ar5[dur], _, _ = kalman_filter_arp_full(
                    obs_anc_all[g_s : eval_iv[1]],
                    a_ar5,
                    q_ar5_mix,
                    n_tot,
                    n_anc,
                    r_obs_57,
                    blackout_mask=bmask,
                    init_state=(m_ar5[g_s - 1], p_ar5_cap[g_s - 1]),
                )

            pred_prob_ar5, ca_ar5, sig_q_ar5 = _eval_pred_and_prob(
                st,
                mu_h,
                m_ar5,
                p_ar5_cap,
                a_ar5,
                q_ar5_mix,
                c_held_ar5,
                r_held_57,
                spon_iv,
                tran_iv,
                h_list,
                ph,
                stride,
                prob_normals,
                top_dim=n_tot,
            )
            assim_ar5 = _score_assim_and_gaps(
                st[:, n_anc:], mu_h, c_held_ar5, m_ar5, mg_ar5, spon_iv, eval_iv, gap_start_map
            )
            # Extend 57-D z0 CRN orthogonally to 285-D for AR(5) without changing 57-D draws
            rng_ar_f = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 51])
            z0_ar5_free = np.hstack([z0_57_free, rng_ar_f.standard_normal((n_roll, n_tot * (ar_p - 1)))])
            rng_ar_i = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 52])
            z0_ar5_finit = np.hstack([z0_57_finit, rng_ar_i.standard_normal((n_roll, n_tot * (ar_p - 1)))])

            for r1_name, q_top_gen in ((f"R1_mix_b{b}", q_ar5_mix), (f"R1_loc_b{b}", q_ar5_loc)):
                s_free = generate_arp_crn(a_ar5, q_top_gen, n_tot, c_held_ar5, r_held_57, mu_h, z0_ar5_free, eq_57_free, er_19_free)
                s_finit = generate_arp_crn(
                    a_ar5, q_top_gen, n_tot, c_held_ar5, r_held_57, mu_h, z0_ar5_finit, eq_57_finit, er_19_finit,
                    m_init=m_ar5[spon_iv[0]], p_init=p_ar5_cap[spon_iv[0]]
                )
                g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=int(gen_cfg["acf_max_lag"]))
                g_finit = zsm.generation_metrics(real_spon_held, s_finit, max_lag=int(gen_cfg["acf_max_lag"]))
                q_full_gen = np.zeros_like(a_ar5)
                q_full_gen[:n_tot, :n_tot] = q_top_gen
                p_inf_ar = solve_discrete_lyapunov(a_ar5, q_full_gen)
                p_inf_ar = 0.5 * (p_inf_ar + p_inf_ar.T)
                stat_real = float(np.sqrt(np.mean(np.square((c_held_ar5 @ p_inf_ar @ c_held_ar5.T + r_held_57) - p_real_held))))
                sig_qg_ar = sig_q_ar5 if r1_name.startswith("R1_mix") else path_cov_q_block_top(ca_ar5, q_top_gen, n_tot, ph)
                handoff_ar = handoff_exact_decomposition(
                    a_ar5,
                    q_full_gen,
                    c_held_ar5,
                    r_held_57,
                    mu_h,
                    [m_ar5[o] for o in handoff_origins],
                    [p_ar5_cap[o] for o in handoff_origins],
                    handoff_origins,
                    st[:, n_anc:],
                    prob_normals,
                    path_horizon=ph,
                    ca_blocks=ca_ar5,
                    sig_q=sig_qg_ar,
                )
                rows[name]["routes"][r1_name] = {
                    **pred_prob_ar5,
                    **assim_ar5,
                    "log_psd_rmse": g_free["log_psd_rmse"],
                    "acf_rmse": g_free["acf_rmse"],
                    "spatial_cov_rmse": g_free["spatial_cov_rmse"],
                    "filter_init_log_psd_rmse": g_finit["log_psd_rmse"],
                    "filter_init_acf_rmse": g_finit["acf_rmse"],
                    "filter_init_spatial_cov_rmse": g_finit["spatial_cov_rmse"],
                    "stationary_cov_vs_real_rmse": stat_real,
                    **handoff_ar,
                }

            # --- Routes R2_m{4,8,16} & R2_m{4,8,16}_lyap: S1 + colored u_t ---
            for m_dim in m_dims:
                pop_c = colored_pops[m_dim]
                sel_f, f_mat, _, q_xi_mix, _, q_eps_mix = select_colored_f_filtering_cv(
                    st_pre, a_s1, pop_c, n_anc, h_list, f_cands, f_cap, n_folds, q_shrink, q_ridge, obs_noise
                )
                colored_select_log[f"m{m_dim}"].append(zsm._cand_key(sel_f))

                b_pop = pop_c["b_pop"]
                a_aug, q_aug_mix = build_augmented_ssm(a_s1, b_pop, f_mat, q_eps_mix, q_xi_mix)
                all_rho_ok &= zsm.spectral_radius(a_aug) <= max(cap, f_cap) + 1e-9

                c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
                c_obs_aug[:, :n_anc] = np.eye(n_anc)
                c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
                c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

                rng_cf = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 60 + m_dim, 1])
                z0_u_f = rng_cf.standard_normal((n_roll, m_dim))
                eq_u_f = rng_cf.standard_normal((n_roll, len_g, m_dim))
                rng_ci = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 60 + m_dim, 2])
                z0_u_i = rng_ci.standard_normal((n_roll, m_dim))
                eq_u_i = rng_ci.standard_normal((n_roll, len_g, m_dim))

                r2_dict, m_aug_c, p_aug_c, mg_aug = _eval_dense_system(
                    a_aug, q_aug_mix, a_aug, q_aug_mix, a_aug, q_aug_mix, c_obs_aug, c_held_aug,
                    z0_extra_free=z0_u_f, z0_extra_finit=z0_u_i, eq_u_free=eq_u_f, eq_u_finit=eq_u_i
                )
                rows[name]["routes"][f"R2_m{m_dim}_b{b}"] = r2_dict
                yw_base = colored_moment_diagnostics(a_aug, q_aug_mix, a_s1, b_pop, gamma_mix_raw)

                # Block-decoupled shifted Lyapunov Q_eps optimization (preserving F, B, Q_xi & causal filter!)
                q_eps_lyap, d_col_lyap = solve_colored_lyap_q_eps(
                    a_s1, b_pop, f_mat, q_xi_mix, q_eps_mix, gamma_mix_raw, w_gen2,
                    lam=lyap_gen_lam, min_eig=q_eps_min_eig, maxiter=lyap_gen_maxiter, tol=float(g2b_cfg["spg_tol"])
                )
                _, q_aug_lyap = build_augmented_ssm(a_s1, b_pop, f_mat, q_eps_lyap, q_xi_mix)
                r2l_dict, _, _, _ = _eval_dense_system(
                    a_aug, q_aug_mix, a_aug, q_aug_mix, a_aug, q_aug_lyap, c_obs_aug, c_held_aug,
                    m_cont_pre=m_aug_c, p_cont_pre=p_aug_c, m_gaps_pre=mg_aug,
                    z0_extra_free=z0_u_f, z0_extra_finit=z0_u_i, eq_u_free=eq_u_f, eq_u_finit=eq_u_i
                )
                rows[name]["routes"][f"R2_m{m_dim}_lyap_b{b}"] = r2l_dict
                yw_lyap = colored_moment_diagnostics(a_aug, q_aug_lyap, a_s1, b_pop, gamma_mix_raw)

                rows[name]["colored_yw"][f"m{m_dim}_b{b}"] = {
                    **{f"base_{k}": v for k, v in yw_base.items()},
                    **{f"lyap_{k}": v for k, v in yw_lyap.items()},
                    "lyap_converged": 1.0 if d_col_lyap["converged"] else 0.0,
                    "lyap_kkt_res": float(d_col_lyap["kkt_res"]),
                }
        print(f"[Z-Pool-Gen3-Closure] fish {f_idx + 1}/{len(fish)} ({name}) done in {time.time() - t_fish:.1f}s", flush=True)

    # --- Summarize across all 22 fish ---
    summary_gen2_bound: dict[str, dict] = {}
    g2b_keys = sorted({k for r in rows.values() for k in r["gen2_bound"]})
    for gk in g2b_keys:
        summary_gen2_bound[gk] = {}
        first_dict = rows[fish[0]]["gen2_bound"][gk]
        for mk, mv in first_dict.items():
            if isinstance(mv, str):
                counts: dict[str, int] = {}
                for f in fish:
                    sv = str(rows[f]["gen2_bound"][gk][mk])
                    counts[sv] = counts.get(sv, 0) + 1
                summary_gen2_bound[gk][mk] = counts
            else:
                vals = np.array([float(rows[f]["gen2_bound"][gk][mk]) for f in fish], dtype=float)
                summary_gen2_bound[gk][mk] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    summary_colored_yw: dict[str, dict] = {}
    cyw_keys = sorted({k for r in rows.values() for k in r["colored_yw"]})
    for ck in cyw_keys:
        summary_colored_yw[ck] = {}
        for mk in rows[fish[0]]["colored_yw"][ck]:
            vals = np.array([float(rows[f]["colored_yw"][ck][mk]) for f in fish], dtype=float)
            summary_colored_yw[ck][mk] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    summary_routes: dict[str, dict] = {}
    all_routes = sorted({k for r in rows.values() for k in r["routes"]})
    for rk in all_routes:
        summary_routes[rk] = {}
        for mk in sorted(rows[fish[0]]["routes"][rk]):
            vals = np.array([float(rows[f]["routes"][rk][mk]) for f in fish], dtype=float)
            summary_routes[rk][mk] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    contrasts: dict[str, dict] = {}
    key_metrics = (
        ("spon_mean_rmse", True),
        ("tran_mean_rmse", True),
        ("spon_joint_nll", True),
        ("tran_joint_nll", True),
        ("spon_energy", True),
        ("log_psd_rmse", True),
        ("acf_rmse", True),
        ("spatial_cov_rmse", True),
        ("filter_init_log_psd_rmse", True),
        ("filter_init_acf_rmse", True),
        ("filter_init_spatial_cov_rmse", True),
        ("online_recon_rmse", True),
        ("gap10_post_gap_rmse", True),
        ("gap20_post_gap_rmse", True),
        ("gap30_post_gap_rmse", True),
        ("gap30_j_sync", True),
        ("handoff_gen_joint_nll", True),
        ("handoff_gen_h15_rmse", True),
    )
    for b in budgets:
        pairs = [
            (f"R0_fw_b{b}", f"R0_b{b}"),
            (f"R1_mix_b{b}", f"R0_b{b}"),
            (f"R1_loc_b{b}", f"R0_b{b}"),
            (f"R1_loc_b{b}", f"R1_mix_b{b}"),
            (f"R2_m4_b{b}", f"R0_b{b}"),
            (f"R2_m8_b{b}", f"R0_b{b}"),
            (f"R2_m16_b{b}", f"R0_b{b}"),
            (f"R2_m16_lyap_b{b}", f"R0_b{b}"),
            (f"R2_m16_lyap_b{b}", f"R2_m16_b{b}"),
            (f"R2_m16_lyap_b{b}", f"R1_mix_b{b}"),
            (f"R3_b{b}", f"R0_b{b}"),
            (f"R3_b{b}", f"R1_mix_b{b}"),
        ]
        for cand, ref in pairs:
            for mk, lb in key_metrics:
                contrasts[f"{cand}_vs_{ref}@{mk}"] = _pair_contrast(rows, cand, ref, mk, lower_better=lb)

    ar5_summary = {
        "pop_total": len(ar5_audit_pop),
        "pop_triggered": sum(1 for d in ar5_audit_pop if d["triggered"]),
        "pop_max_rho_fixed": float(max(d["rho_fixed"] for d in ar5_audit_pop)),
        "adapt_total": len(ar5_audit_adapt),
        "adapt_triggered": sum(1 for d in ar5_audit_adapt if d["triggered"]),
        "adapt_max_rho_fixed": float(max(d["rho_fixed"] for d in ar5_audit_adapt)),
    }
    f_cand_hist = {
        k: {c: sum(1 for v in vals if v == c) for c in sorted(set(vals))}
        for k, vals in colored_select_log.items()
    }

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "all_spectral_radii_bounded": all_rho_ok,
        },
        "admission": admission or {},
        "ar5_audit": ar5_summary,
        "colored_f_selection": f_cand_hist,
        "summary_gen2_bound": summary_gen2_bound,
        "summary_colored_yw": summary_colored_yw,
        "summary_routes": summary_routes,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261230)
    dim, m_dim = 6, 3
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.25 * rng.normal(size=(dim, m_dim))
    f = zsm.stabilize(0.30 * rng.normal(size=(m_dim, m_dim)), cap=0.80)
    q_eps = 0.1 * np.eye(dim)
    q_xi = 0.15 * np.eye(m_dim)
    a_aug, q_aug = build_augmented_ssm(a, b, f, q_eps, q_xi)
    p_inf = solve_discrete_lyapunov(a_aug, q_aug)
    p_z = p_inf[:dim, :dim]
    p_uz = p_inf[dim:, :dim]
    gamma1 = (a_aug @ p_inf)[:dim, :dim]
    yw_err = float(np.max(np.abs(gamma1 - (a @ p_z + b @ p_uz))))

    # Also test Gen2-Bound inequality on non-realizable A_bad
    a_bad = zsm.stabilize(a + 0.35 * rng.normal(size=(dim, dim)), cap=0.90)
    lags = [0, 1, 2, 5]
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    ap = np.eye(dim)
    gammas = {0: p_z}
    for k in range(1, 6):
        ap = ap @ a_bad
        if k in lags:
            gammas[k] = ap @ p_z + 0.05 * rng.normal(size=(dim, dim))
    lb = unconstrained_multilag_lower_bound(a_bad, gammas, weights)
    _, d400 = solve_lyapunov_moment_q_strict(a_bad, gammas, weights, q_eps, lam=0.0, min_eig=1e-5, maxiter=400, tol=1e-7)
    return {
        "colored_yw_exact_err": yw_err,
        "gen2_bound_unc_loss": float(lb["loss_unc"]),
        "gen2_bound_spg400_lam0_loss": float(d400["data_loss_opt"]),
        "gen2_bound_ineq_holds": bool(lb["loss_unc"] <= d400["data_loss_opt"] + 1e-10),
    }

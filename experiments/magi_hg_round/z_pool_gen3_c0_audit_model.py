"""Sealed Stage-1 Z-Pool-Gen3-C0-Audit model: C0 defect spectrum, Gen3-B-Q-Audit, AR(5) Gramian/NIS, & Gen2 exactness."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_pool_filtercv_hybrid_model as zfhm
from . import z_pool_gen3_closure_model as zg3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


# ---------------------------------------------------------------------------
# 1. C0 Closure Defect Spectral Audit
# ---------------------------------------------------------------------------


def _svd_rank_metrics(mat: np.ndarray, ref_mat: np.ndarray, ranks: Sequence[int]) -> dict[str, float]:
    """Compute singular-value decay, effective ranks, and rank-m truncation bounds for defect matrix D."""
    _, svals, _ = np.linalg.svd(mat, full_matrices=False)
    sq = np.square(svals)
    e_tot = float(np.sum(sq))
    ref_sq = float(np.sum(np.square(ref_mat))) + 1e-18
    rel_defect = float(np.sqrt(e_tot / ref_sq))

    if e_tot <= 1e-18:
        out: dict[str, float] = {
            "rel_defect_norm": 0.0,
            "pr_eff_rank": 0.0,
            "entropy_eff_rank": 0.0,
            "top1_sq_frac": 0.0,
            "rank_for_80pct": 0.0,
            "rank_for_90pct": 0.0,
            "rank_for_95pct": 0.0,
        }
        for m in ranks:
            out[f"trunc_rem_sq_frac_m{int(m)}"] = 0.0
            out[f"trunc_rem_rel_rmse_m{int(m)}"] = 0.0
        return out

    probs = sq / e_tot
    pr_eff = float((e_tot * e_tot) / (float(np.sum(np.square(sq))) + 1e-18))
    nz = probs[probs > 1e-18]
    ent_eff = float(np.exp(-float(np.sum(nz * np.log(nz)))))
    cum = np.cumsum(probs)
    r80 = float(int(np.searchsorted(cum, 0.80)) + 1)
    r90 = float(int(np.searchsorted(cum, 0.90)) + 1)
    r95 = float(int(np.searchsorted(cum, 0.95)) + 1)

    out = {
        "rel_defect_norm": rel_defect,
        "pr_eff_rank": pr_eff,
        "entropy_eff_rank": ent_eff,
        "top1_sq_frac": float(probs[0]),
        "rank_for_80pct": r80,
        "rank_for_90pct": r90,
        "rank_for_95pct": r95,
    }
    for m in ranks:
        mi = int(m)
        rem_sq = float(np.sum(sq[mi:])) if mi < len(sq) else 0.0
        out[f"trunc_rem_sq_frac_m{mi}"] = float(rem_sq / e_tot)
        out[f"trunc_rem_rel_rmse_m{mi}"] = float(np.sqrt(max(rem_sq, 0.0) / ref_sq))
    return out


def build_defect_matrices(
    a: np.ndarray,
    gammas: dict[int, np.ndarray],
    defect_lags_k: Sequence[int],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build D_0, D_short=[D_0..D_4], and D_full=[D_k for k in defect_lags_k] plus matching Gamma_{k+1} refs."""
    ks = [int(k) for k in defect_lags_k]
    d_blocks = {k: gammas[k + 1] - a @ gammas[k] for k in ks}
    r_blocks = {k: gammas[k + 1] for k in ks}
    short_ks = [k for k in (0, 1, 2, 3, 4) if k in d_blocks]
    mats = {
        "D0": d_blocks[0],
        "D_short": np.hstack([d_blocks[k] for k in short_ks]),
        "D_full": np.hstack([d_blocks[k] for k in ks]),
    }
    refs = {
        "D0": r_blocks[0],
        "D_short": np.hstack([r_blocks[k] for k in short_ks]),
        "D_full": np.hstack([r_blocks[k] for k in ks]),
    }
    return mats, refs


def defect_spectrum_metrics(
    a: np.ndarray,
    gammas: dict[int, np.ndarray],
    defect_lags_k: Sequence[int],
    ranks: Sequence[int],
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    mats, refs = build_defect_matrices(a, gammas, defect_lags_k)
    res: dict[str, dict[str, float]] = {}
    u_bases: dict[str, np.ndarray] = {}
    for key, mat in mats.items():
        u_left, _, _ = np.linalg.svd(mat, full_matrices=False)
        u_bases[key] = u_left
        res[key] = _svd_rank_metrics(mat, refs[key], ranks)
    return res, u_bases, mats


def subspace_capture_ratio(
    u_pop: np.ndarray,
    mat_loc: np.ndarray,
    ranks: Sequence[int],
) -> dict[str, float]:
    """Compare target-defect squared energy captured by population top-m U vs target's own oracle top-m SVD."""
    e_loc = float(np.sum(np.square(mat_loc))) + 1e-18
    _, s_loc, _ = np.linalg.svd(mat_loc, full_matrices=False)
    sq_loc = np.square(s_loc)
    out: dict[str, float] = {}
    for m in ranks:
        mi = int(m)
        um = u_pop[:, :mi]
        cap_pop = float(np.sum(np.square(um.T @ mat_loc)) / e_loc)
        cap_oracle = float(np.sum(sq_loc[:mi]) / e_loc)
        out[f"pop_capture_m{mi}"] = cap_pop
        out[f"oracle_capture_m{mi}"] = cap_oracle
        out[f"pop_over_oracle_m{mi}"] = float(cap_pop / max(cap_oracle, 1e-12))
    return out


# ---------------------------------------------------------------------------
# 2. Gen3-B-Q-Audit: Memory Realizability & Full Joint Q_aug Convex SPG
# ---------------------------------------------------------------------------


def check_memory_realizability(
    a_aug: np.ndarray,
    q_xi: np.ndarray,
    p_target: np.ndarray,
    dim_z: int = 57,
) -> dict[str, float]:
    """Test necessary condition P_* - P_z^(u) >= 0 when fixing upper-triangular (A, B, F, Q_xi)."""
    m_dim = q_xi.shape[0]
    _, q_mem_only = zg3m.build_augmented_ssm(
        a_aug[:dim_z, :dim_z],
        a_aug[:dim_z, dim_z:],
        a_aug[dim_z:, dim_z:],
        np.zeros((dim_z, dim_z), dtype=float),
        q_xi,
    )
    p_mem = solve_discrete_lyapunov(a_aug, q_mem_only)
    p_zu = 0.5 * (p_mem[:dim_z, :dim_z] + p_mem[:dim_z, :dim_z].T)
    delta = 0.5 * ((p_target - p_zu) + (p_target - p_zu).T)
    eigs = np.linalg.eigvalsh(delta)
    neg = eigs[eigs < 0.0]
    abs_tot = float(np.sum(np.abs(eigs))) + 1e-12
    sq_tot = float(np.sum(np.square(eigs))) + 1e-12
    return {
        "min_eig": float(eigs[0]),
        "neg_count": float(len(neg)),
        "violated": 1.0 if float(eigs[0]) < 0.0 else 0.0,
        "neg_abs_energy_ratio": float(np.sum(np.abs(neg)) / abs_tot),
        "neg_sq_energy_ratio": float(np.sum(np.square(neg)) / sq_tot),
        "p_zu_trace_ratio": float(np.trace(p_zu) / (float(np.trace(p_target)) + 1e-12)),
        "p_zu_frob_ratio": float(np.linalg.norm(p_zu, ord="fro") / (float(np.linalg.norm(p_target, ord="fro")) + 1e-12)),
        "m_dim": float(m_dim),
    }


def _project_q_aug(
    q_mat: np.ndarray,
    mode: str,
    min_eig: float,
    dim_z: int,
) -> np.ndarray:
    sym = 0.5 * (q_mat + q_mat.T)
    if mode == "free_block":
        out = np.zeros_like(sym)
        out[:dim_z, :dim_z] = zgcm.project_psd(sym[:dim_z, :dim_z], min_eig=min_eig)
        out[dim_z:, dim_z:] = zgcm.project_psd(sym[dim_z:, dim_z:], min_eig=min_eig)
        return out
    if mode == "full_joint":
        return zgcm.project_psd(sym, min_eig=min_eig)
    raise ValueError(f"Unsupported mode: {mode}")


def solve_aug_lyapunov_q_strict(
    a_aug: np.ndarray,
    gammas_z: dict[int, np.ndarray],
    weights: dict[int, float],
    q_aug_0: np.ndarray,
    dim_z: int = 57,
    mode: str = "full_joint",
    lam: float = 1e-3,
    min_eig: float = 1e-4,
    maxiter: int = 250,
    tol: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """Linear-Lyapunov BB SPG over full Q_aug (either S=0 free_block or S!=0 full_joint) matching Gamma_z(k)."""
    tot_dim = a_aug.shape[0]
    max_k = max(int(k) for k in weights)
    ak = np.eye(tot_dim, dtype=float)
    b_mats: dict[int, np.ndarray] = {}
    for k in range(max_k + 1):
        if k in weights:
            b_mats[k] = ak[:dim_z, :].copy()
        if k < max_k:
            ak = ak @ a_aug

    a_t = a_aug.T
    q_curr = _project_q_aug(q_aug_0, mode=mode, min_eig=min_eig, dim_z=dim_z)

    def _eval_state(q_sym: np.ndarray) -> tuple[np.ndarray, dict[int, np.ndarray], float, float, np.ndarray]:
        p = solve_discrete_lyapunov(a_aug, q_sym)
        p = 0.5 * (p + p.T)
        errs = {k: (b_mats[k] @ p)[:, :dim_z] - gammas_z[k] for k in weights}
        data_l = sum(float(wk) * float(np.sum(np.square(errs[k]))) for k, wk in weights.items())
        obj_l = data_l + (float(lam) * float(np.sum(np.square(q_sym - q_aug_0))) if lam > 0.0 else 0.0)
        m_p = np.zeros_like(p)
        for k, wk in weights.items():
            bt_ek = b_mats[k].T @ errs[k]
            m_p[:, :dim_z] += float(wk) * bt_ek
            m_p[:dim_z, :] += float(wk) * bt_ek.T
        lam_adj = solve_discrete_lyapunov(a_t, m_p)
        g = 0.5 * (lam_adj + lam_adj.T)
        if lam > 0.0:
            g = g + 2.0 * float(lam) * (q_sym - q_aug_0)
        return p, errs, float(obj_l), float(data_l), 0.5 * (g + g.T)

    p_curr, errs_curr, obj_curr, data_curr, grad_curr = _eval_state(q_curr)
    obj_init, data_init = obj_curr, data_curr

    alpha = 1.0
    n_iter = 0
    stop_reason = "maxiter"

    for it in range(1, int(maxiter) + 1):
        n_iter = it
        q_kkt = _project_q_aug(q_curr - grad_curr, mode=mode, min_eig=min_eig, dim_z=dim_z)
        kkt_res = float(np.linalg.norm(q_kkt - q_curr, ord="fro") / (np.linalg.norm(q_curr, ord="fro") + 1e-12))
        if kkt_res <= tol:
            stop_reason = "kkt_converged"
            break

        q_trial = _project_q_aug(q_curr - alpha * grad_curr, mode=mode, min_eig=min_eig, dim_z=dim_z)
        d = 0.5 * ((q_trial - q_curr) + (q_trial - q_curr).T)
        g_dot_d = float(np.sum(grad_curr * d))
        if g_dot_d >= -1e-18:
            alpha = 1.0
            d = 0.5 * ((q_kkt - q_curr) + (q_kkt - q_curr).T)
            g_dot_d = float(np.sum(grad_curr * d))
            if g_dot_d >= -1e-18:
                stop_reason = "non_descent_dir"
                break

        p_d = solve_discrete_lyapunov(a_aug, d)
        p_d = 0.5 * (p_d + p_d.T)
        md = {k: (b_mats[k] @ p_d)[:, :dim_z] for k in weights}
        b_data = sum(float(wk) * float(np.sum(errs_curr[k] * md[k])) for k, wk in weights.items())
        a_data = sum(float(wk) * float(np.sum(np.square(md[k]))) for k, wk in weights.items())
        b_tot = b_data + (float(lam) * float(np.sum((q_curr - q_aug_0) * d)) if lam > 0.0 else 0.0)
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
            bt_ek = b_mats[k].T @ errs_next[k]
            m_p[:, :dim_z] += float(wk) * bt_ek
            m_p[:dim_z, :] += float(wk) * bt_ek.T
        lam_adj = solve_discrete_lyapunov(a_t, m_p)
        grad_next = 0.5 * (lam_adj + lam_adj.T)
        if lam > 0.0:
            grad_next = grad_next + 2.0 * float(lam) * (q_next - q_aug_0)
        grad_next = 0.5 * (grad_next + grad_next.T)

        s = q_next - q_curr
        y = grad_next - grad_curr
        sy = float(np.sum(s * y))
        alpha = float(np.clip(np.sum(s * s) / sy, 1e-4, 1e3)) if sy > 1e-16 else 1.0
        q_curr, p_curr, errs_curr, obj_curr, data_curr, grad_curr = (
            q_next, p_next, errs_next, obj_next, data_next, grad_next
        )

    q_final = _project_q_aug(q_curr, mode=mode, min_eig=min_eig, dim_z=dim_z)
    _, _, obj_final, data_final, grad_final = _eval_state(q_final)
    kkt_res = float(
        np.linalg.norm(_project_q_aug(q_final - grad_final, mode=mode, min_eig=min_eig, dim_z=dim_z) - q_final, ord="fro")
        / (np.linalg.norm(q_final, ord="fro") + 1e-12)
    )
    converged = bool(kkt_res <= tol)
    if converged and stop_reason == "maxiter":
        stop_reason = "kkt_converged"

    q_eps_f = q_final[:dim_z, :dim_z]
    s_mat = q_final[:dim_z, dim_z:]
    q_xi_f = q_final[dim_z:, dim_z:]
    s_rel = float(
        np.linalg.norm(s_mat, ord="fro")
        / np.sqrt(max(float(np.linalg.norm(q_eps_f, ord="fro") * np.linalg.norm(q_xi_f, ord="fro")), 1e-12))
    )
    q_xi_tr_ratio = float(np.trace(q_xi_f) / (float(np.trace(q_aug_0[dim_z:, dim_z:])) + 1e-12))

    return q_final, {
        "obj_init": float(obj_init),
        "obj_opt": float(obj_final),
        "data_loss_init": float(data_init),
        "data_loss_opt": float(data_final),
        "kkt_res": kkt_res,
        "n_iter": int(n_iter),
        "converged": converged,
        "stop_reason": stop_reason,
        "s_rel_strength": s_rel,
        "q_xi_trace_ratio": q_xi_tr_ratio,
    }


def generate_joint_colored_crn(
    a_aug: np.ndarray,
    q_aug: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    mu_h: np.ndarray,
    z0_std_aug: np.ndarray,
    eps_q_aug: np.ndarray,
    eps_r: np.ndarray,
) -> np.ndarray:
    """CRN free-run generation supporting full joint PSD Q_aug (including cross-covariance S != 0)."""
    n_roll, length_s, _ = eps_q_aug.shape
    p_inf = solve_discrete_lyapunov(a_aug, 0.5 * (q_aug + q_aug.T))
    p_inf = 0.5 * (p_inf + p_inf.T)
    eig_p, vec_p = np.linalg.eigh(p_inf)
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]
    eig_q, vec_q = np.linalg.eigh(0.5 * (q_aug + q_aug.T))
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]
    eig_r, vec_r = np.linalg.eigh(0.5 * (r_held + r_held.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    state = z0_std_aug @ chol_p.T
    sims = np.empty((n_roll, length_s, c_held.shape[0]), dtype=np.float64)
    a_t, ch_t, cq_t, cr_t = a_aug.T, c_held.T, chol_q.T, chol_r.T
    for t in range(length_s):
        sims[:, t, :] = mu_h[None, :] + state @ ch_t + eps_r[:, t, :] @ cr_t
        state = state @ a_t + eps_q_aug[:, t, :] @ cq_t
    return sims


# ---------------------------------------------------------------------------
# 3. Observability Gramian, Kalman NIS Calibration & Blackout Error Curve
# ---------------------------------------------------------------------------


def observability_gramian_metrics(
    a: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    obs_noise: float,
    horizons: Sequence[int] = (5, 15, 30),
    top_dim: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute finite-horizon observability Gramian W_o(H) spectrum & heldout probe observability."""
    state_dim = a.shape[0]
    h_set = sorted(int(h) for h in horizons)
    max_h = h_set[-1]
    w_o = np.zeros((state_dim, state_dim), dtype=float)
    ca = c_obs.copy()
    w_top = a[:top_dim, :] if top_dim is not None else None
    inv_r = 1.0 / float(obs_noise)
    out: dict[str, dict[str, float]] = {}

    for k in range(max_h):
        w_o += inv_r * (ca.T @ ca)
        h_curr = k + 1
        if h_curr in h_set:
            w_sym = 0.5 * (w_o + w_o.T)
            eigs = np.maximum(np.linalg.eigvalsh(w_sym)[::-1], 0.0)
            s1 = float(np.sum(eigs))
            s2 = float(np.sum(np.square(eigs))) + 1e-18
            pr_eff = float((s1 * s1) / s2) if s1 > 0.0 else 0.0
            probs = eigs / (s1 + 1e-18)
            nz = probs[probs > 1e-18]
            ent_eff = float(np.exp(-float(np.sum(nz * np.log(nz))))) if s1 > 0.0 else 0.0

            probe_gram = 0.5 * ((c_held @ w_sym @ c_held.T) + (c_held @ w_sym @ c_held.T).T)
            p_eigs = np.maximum(np.linalg.eigvalsh(probe_gram), 0.0)
            lam_max = float(eigs[0])
            idx57 = min(56, state_dim - 1)
            out[f"H{h_curr}"] = {
                "state_dim": float(state_dim),
                "pr_eff_rank": pr_eff,
                "entropy_eff_rank": ent_eff,
                "eff_rank_over_dim": float(pr_eff / float(state_dim)),
                "lam_max": lam_max,
                "lam_19": float(eigs[min(18, state_dim - 1)]),
                "lam_57": float(eigs[idx57]),
                "lam_min": float(eigs[-1]),
                "near_unobs_count": float(np.sum(eigs < 1e-6 * max(lam_max, 1e-12))),
                "cond_1_to_57": float(lam_max / max(float(eigs[idx57]), 1e-12)),
                "probe_obs_trace": float(np.mean(p_eigs)),
                "probe_obs_min_eig": float(p_eigs[0]),
            }
        if h_curr < max_h:
            if w_top is not None and top_dim is not None and state_dim > top_dim:
                ca_next = np.zeros_like(ca)
                ca_next[:, :] = ca[:, :top_dim] @ w_top
                ca_next[:, :-top_dim] += ca[:, top_dim:]
                ca = ca_next
            else:
                ca = ca @ a
    return out


def kalman_nis_and_blackout_curve(
    obs_anc_all: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    a: np.ndarray,
    q_top: np.ndarray,
    r_obs: np.ndarray,
    dim: int,
    n_anc: int,
    nis_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    is_arp: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Run continuous & 30s-blackout Kalman filter, logging NIS calibration, probe uncertainty & 60s curves."""
    t_tot = obs_anc_all.shape[0]
    state_dim = a.shape[0]
    n_held = dim - n_anc
    p_order = state_dim // dim if is_arp else 1

    q_full = np.zeros((state_dim, state_dim), dtype=float)
    q_full[:dim, :dim] = 0.5 * (q_top + q_top.T)
    p_init = solve_discrete_lyapunov(a, q_full)
    p_init = 0.5 * (p_init + p_init.T)

    w_top = a[:dim, :]
    m_c = np.zeros(state_dim, dtype=float)
    p_c = p_init.copy()

    nis_vals, innov_rmses, probe_vars, probe_mses = [], [], [], []
    m_g = np.zeros(state_dim, dtype=float)
    p_g = p_init.copy()
    forked = False

    curve_len = eval_iv[1] - gap_iv[0]
    d_sync_curve = np.zeros(curve_len, dtype=float)
    gap_rmse_curve = np.zeros(curve_len, dtype=float)
    cont_rmse_curve = np.zeros(curve_len, dtype=float)
    probe_var_gap_curve = np.zeros(curve_len, dtype=float)
    probe_var_cont_curve = np.zeros(curve_len, dtype=float)

    def _step(m_st: np.ndarray, p_st: np.ndarray, obs_t: np.ndarray, do_prop: bool, do_upd: bool) -> tuple[np.ndarray, np.ndarray, float | None, float | None]:
        if do_prop:
            if is_arp:
                m_pr = np.empty_like(m_st)
                m_pr[:dim] = w_top @ m_st
                if p_order > 1:
                    m_pr[dim:] = m_st[:-dim]
                wp = w_top @ p_st
                p_pr = np.empty_like(p_st)
                p_pr[:dim, :dim] = wp @ w_top.T + q_top
                if p_order > 1:
                    st_top = wp[:, :-dim]
                    p_pr[:dim, dim:] = st_top
                    p_pr[dim:, :dim] = st_top.T
                    p_pr[dim:, dim:] = p_st[:-dim, :-dim]
                p_pr = 0.5 * (p_pr + p_pr.T)
            else:
                m_pr = a @ m_st
                p_pr = 0.5 * ((a @ p_st @ a.T + q_full) + (a @ p_st @ a.T + q_full).T)
        else:
            m_pr, p_pr = m_st, p_st

        if not do_upd:
            return m_pr, p_pr, None, None

        s_mat = 0.5 * ((p_pr[:n_anc, :n_anc] + r_obs) + (p_pr[:n_anc, :n_anc] + r_obs).T)
        chol_s = np.linalg.cholesky(s_mat)
        innov = obs_t - m_pr[:n_anc]
        wh = np.linalg.solve(chol_s, innov)
        nis_t = float(np.dot(wh, wh) / float(n_anc))
        in_rmse_t = float(np.sqrt(np.mean(np.square(innov))))
        k_gain = np.linalg.solve(s_mat, p_pr[:n_anc, :]).T
        m_up = m_pr + k_gain @ innov
        u_cov = p_pr - k_gain @ p_pr[:n_anc, :]
        p_up = u_cov - u_cov[:, :n_anc] @ k_gain.T + k_gain @ (r_obs @ k_gain.T)
        return m_up, 0.5 * (p_up + p_up.T), nis_t, in_rmse_t

    for t in range(eval_iv[1] if nis_iv[1] <= eval_iv[1] else nis_iv[1]):
        if t == gap_iv[0]:
            m_g, p_g = m_c.copy(), p_c.copy()
            forked = True

        m_c, p_c, nis_t, in_rmse_t = _step(m_c, p_c, obs_anc_all[t], do_prop=(t > 0), do_upd=True)
        pred_h_c = mu_h + m_c[n_anc:dim]
        pvar_c = float(np.trace(p_c[n_anc:dim, n_anc:dim]) / float(n_held))
        pmse_c = float(np.mean(np.square(pred_h_c - st_held[t])))

        if nis_iv[0] <= t < nis_iv[1]:
            nis_vals.append(float(nis_t))
            innov_rmses.append(float(in_rmse_t))
            probe_vars.append(pvar_c)
            probe_mses.append(pmse_c)

        if forked and gap_iv[0] <= t < eval_iv[1]:
            in_gap = gap_iv[0] <= t < gap_iv[1]
            m_g, p_g, _, _ = _step(m_g, p_g, obs_anc_all[t], do_prop=True, do_upd=(not in_gap))
            pred_h_g = mu_h + m_g[n_anc:dim]
            idx = t - gap_iv[0]
            d_sync_curve[idx] = float(np.sqrt(np.mean(np.square(pred_h_g - pred_h_c))))
            gap_rmse_curve[idx] = float(np.sqrt(np.mean(np.square(pred_h_g - st_held[t]))))
            cont_rmse_curve[idx] = float(np.sqrt(pmse_c))
            probe_var_gap_curve[idx] = float(np.trace(p_g[n_anc:dim, n_anc:dim]) / float(n_held))
            probe_var_cont_curve[idx] = pvar_c

    gap_len = gap_iv[1] - gap_iv[0]
    d_end_gap = float(d_sync_curve[gap_len - 1])
    post_d = d_sync_curve[gap_len:]
    half_hits = np.where(post_d <= 0.5 * max(d_end_gap, 1e-12))[0]
    half_life = float(half_hits[0] + 1) if len(half_hits) > 0 else float(len(post_d))
    xs = np.arange(min(15, len(post_d)), dtype=float)
    ys = np.log(post_d[: len(xs)] + 1e-12)
    slope15 = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 0.0

    mean_pvar = float(np.mean(probe_vars))
    mean_pmse = float(np.mean(probe_mses))
    scalars = {
        "mean_nis": float(np.mean(nis_vals)),
        "median_nis": float(np.median(nis_vals)),
        "anchor_1step_innov_rmse": float(np.mean(innov_rmses)),
        "probe_post_var": mean_pvar,
        "probe_actual_mse": mean_pmse,
        "probe_mse_over_post_var": float(mean_pmse / max(mean_pvar, 1e-12)),
        "peak_blackout_d_sync": float(np.max(d_sync_curve[:gap_len])),
        "end_blackout_d_sync": d_end_gap,
        "post_1s_d_sync": float(post_d[0]),
        "post_5s_d_sync": float(post_d[4]),
        "post_15s_d_sync": float(post_d[14]),
        "post_30s_d_sync": float(post_d[-1]),
        "recovery_half_life_s": half_life,
        "log_decay_slope_15s": slope15,
    }
    curves = {
        "d_sync_curve": d_sync_curve,
        "gap_rmse_curve": gap_rmse_curve,
        "cont_rmse_curve": cont_rmse_curve,
        "probe_var_gap_curve": probe_var_gap_curve,
        "probe_var_cont_curve": probe_var_cont_curve,
    }
    return scalars, curves


# ---------------------------------------------------------------------------
# 4. Main Offline Audit Orchestrator
# ---------------------------------------------------------------------------


def _agg_nested_dicts(per_fish: list[dict]) -> dict:
    """Recursively aggregate leaf scalar floats across 22 fish into {mean, median}."""
    first = per_fish[0]
    out: dict = {}
    for k, v in first.items():
        if isinstance(v, dict):
            out[k] = _agg_nested_dicts([item[k] for item in per_fish])
        else:
            arr = np.array([float(item[k]) for item in per_fish], dtype=float)
            out[k] = {"mean": float(arr.mean()), "median": float(np.median(arr))}
    return out


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None) -> dict:
    clock, model, audit = protocol["clock"], protocol["model"], protocol["audit"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])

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

    ar5_cfg = model["gen3_a_ar5"]
    ar_p = int(ar5_cfg["order_p"])
    ar_cap = float(ar5_cfg["cap"])

    col_cfg = model["gen3_b_colored_s1"]
    f_cap = float(col_cfg["f_cap"])
    f_pop_ridge = float(col_cfg["f_pop_ridge"])
    f_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in col_cfg["f_cv_candidates"]]

    c0_cfg = audit["c0_defect_spectrum"]
    def_ks = [int(v) for v in c0_cfg["defect_lags_k"]]
    all_def_lags = sorted({k for k in def_ks} | {k + 1 for k in def_ks})
    def_ranks = [int(v) for v in c0_cfg["candidate_ranks_m"]]

    bq_cfg = audit["gen3_b_q_audit"]
    m_dims = [int(v) for v in bq_cfg["memory_dims"]]
    joint_b = int(bq_cfg["joint_opt_budget_s"])
    mom_lags = [int(v) for v in bq_cfg["moment_lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(bq_cfg["w0"]))
    bq_lam = float(bq_cfg["q_reg_lambda"])
    bq_min_eig = float(bq_cfg["q_min_eig"])
    bq_maxiter = int(bq_cfg["spg_maxiter"])
    bq_tol = float(bq_cfg["spg_tol"])
    gen_cfg = bq_cfg["generation"]

    obs_cfg = audit["ar5_observability_audit"]
    obs_b = int(obs_cfg["budget_s"])
    gram_hs = [int(v) for v in obs_cfg["gramian_horizons_s"]]
    gap_iv = tuple(int(v) for v in obs_cfg["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in obs_cfg["blackout_eval_s"])
    nis_iv = tuple(int(v) for v in obs_cfg["nis_eval_s"])

    hp_cfg = audit["gen2_high_precision"]
    hp_fish = set(hp_cfg["representative_fish"])
    hp_b = int(hp_cfg["budget_s"])
    hp_lags = [int(v) for v in hp_cfg["lags"]]
    w_hp = zgcm._build_lag_weights(hp_lags, w0=float(hp_cfg["w0"]))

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

    rows: dict[str, dict] = {}
    all_rho_ok = True
    curves_s1, curves_ar5 = [], []

    for f_idx, name in enumerate(fish):
        t_fish = time.time()
        donors = [d for d in fish if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        gamma_pop_def = zgcm.empirical_autocov(donor_blks, all_def_lags)
        gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)

        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        q_s0_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s0_pop.T for d in donors]), q_shrink, q_ridge)

        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)

        w_ar5_raw, _, x_ar5_pop, y_ar5_pop = scam.build_raw_arp(donor_blks, ar_p, pop_ridge)
        w_ar5_pop, a_ar5_pop, _, _, _ = scam.stabilize_companion(w_ar5_raw, p=ar_p, cap=ar_cap)
        q_ar5_pop = zsm.reg_cov(y_ar5_pop - x_ar5_pop @ w_ar5_pop.T, q_shrink, q_ridge)

        colored_pops = {
            m: zg3m.fit_colored_s1_population(donor_blks, a_s1_pop, m, q_shrink, q_ridge, f_pop_ridge, f_cap)
            for m in m_dims
        }

        # Module 1 (Population level): D_k under A_s1_pop & A_s0_pop on P_pop
        spec_pop_s1, u_pop_s1, _ = defect_spectrum_metrics(a_s1_pop, gamma_pop_def, def_ks, def_ranks)
        spec_pop_s0, _, _ = defect_spectrum_metrics(a_s0_pop, gamma_pop_def, def_ks, def_ranks)

        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
        rows[name] = {
            "c0_defect_spectrum": {"P_pop__S1": spec_pop_s1, "P_pop__S0": spec_pop_s0},
            "c0_subspace_alignment": {},
            "gen3_b_realizability": {},
            "gen3_b_q_audit": {},
            "ar5_observability": {},
            "gen2_high_precision": {},
        }

        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            mu_h = mu_b[n_anc:]
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            _, a_s0 = zfhm.select_57d_regime_cv(
                "filtering_cv", st_pre, a_s0_pop, q_s0_pop, n_anc, h_list, cands, cap, n_folds, q_shrink, q_ridge, obs_noise
            )
            _, a_s1, _ = zrhm.select_s1_filtering_cv(
                st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, cands, cap, n_folds, maxiter_adapt, q_shrink, q_ridge, obs_noise
            )
            q_s1_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s1.T, q_shrink, q_ridge)
            q_s1_mix = 0.5 * (q_s1_loc + q_s1_pop)
            all_rho_ok &= (zsm.spectral_radius(a_s0) <= cap + 1e-9) and (zsm.spectral_radius(a_s1) <= cap + 1e-9)

            # Defect spectra for P_loc and P_mix (both S1 & S0) + Pop-vs-Loc subspace capture
            gamma_loc_def = zgcm.empirical_autocov([zc_pre], all_def_lags)
            gamma_mix_def = {k: 0.5 * gamma_loc_def[k] + 0.5 * gamma_pop_def[k] for k in all_def_lags}

            sp_loc_s1, _, mats_loc_s1 = defect_spectrum_metrics(a_s1, gamma_loc_def, def_ks, def_ranks)
            sp_loc_s0, _, _ = defect_spectrum_metrics(a_s0, gamma_loc_def, def_ks, def_ranks)
            sp_mix_s1, _, _ = defect_spectrum_metrics(a_s1, gamma_mix_def, def_ks, def_ranks)
            sp_mix_s0, _, _ = defect_spectrum_metrics(a_s0, gamma_mix_def, def_ks, def_ranks)

            rows[name]["c0_defect_spectrum"][f"P_loc_b{b}__S1"] = sp_loc_s1
            rows[name]["c0_defect_spectrum"][f"P_loc_b{b}__S0"] = sp_loc_s0
            rows[name]["c0_defect_spectrum"][f"P_mix_b{b}__S1"] = sp_mix_s1
            rows[name]["c0_defect_spectrum"][f"P_mix_b{b}__S0"] = sp_mix_s0
            rows[name]["c0_subspace_alignment"][f"b{b}"] = {
                mk: subspace_capture_ratio(u_pop_s1[mk], mats_loc_s1[mk], def_ranks)
                for mk in ("D0", "D_short", "D_full")
            }

            # Module 2: Realizability check P_* - P_z^(u) >= 0 across all budgets & m_dims
            gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
            gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

            for m_dim in m_dims:
                pop_c = colored_pops[m_dim]
                _, f_mat, _, q_xi_mix, _, q_eps_mix = zg3m.select_colored_f_filtering_cv(
                    st_pre, a_s1, pop_c, n_anc, h_list, f_cands, f_cap, n_folds, q_shrink, q_ridge, obs_noise
                )
                b_pop = pop_c["b_pop"]
                a_aug, q_aug_0 = zg3m.build_augmented_ssm(a_s1, b_pop, f_mat, q_eps_mix, q_xi_mix)
                all_rho_ok &= zsm.spectral_radius(a_aug) <= max(cap, f_cap) + 1e-9

                rows[name]["gen3_b_realizability"][f"m{m_dim}_b{b}__P_mix"] = check_memory_realizability(
                    a_aug, q_xi_mix, gamma_mix_mom[0], dim_z=n_tot
                )
                rows[name]["gen3_b_realizability"][f"m{m_dim}_b{b}__P_loc"] = check_memory_realizability(
                    a_aug, q_xi_mix, gamma_loc_mom[0], dim_z=n_tot
                )

                # At joint_b=180, solve C1_fixed_qxi vs C1_free_block vs C2_full_joint + R0 reference
                if b == joint_b:
                    n_roll = int(gen_cfg["n_rollouts"])
                    len_g = int(gen_cfg["length_s"])
                    rng_f = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 1])
                    z0_57 = rng_f.standard_normal((n_roll, n_tot))
                    eq_57 = rng_f.standard_normal((n_roll, len_g, n_tot))
                    er_19 = rng_f.standard_normal((n_roll, len_g, n_held))
                    rng_u = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 60 + m_dim])
                    z0_u = rng_u.standard_normal((n_roll, m_dim))
                    eq_u = rng_u.standard_normal((n_roll, len_g, m_dim))
                    z0_aug = np.hstack([z0_57, z0_u])
                    eq_aug = np.concatenate([eq_57, eq_u], axis=-1)
                    c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
                    c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

                    if m_dim == m_dims[0]:
                        # Solve R0 (S1 + G4_mix white noise) once per fish under same CRN
                        q_r0, d_r0 = zg3m.solve_lyapunov_moment_q_strict(
                            a_s1, gamma_mix_mom, w_mom, q_s1_mix, lam=bq_lam, min_eig=float(hp_cfg["q_min_eig"]), maxiter=400, tol=bq_tol
                        )
                        s_r0 = zrhm.generate_free_run_crn(a_s1, q_r0, c_held_57, r_held_57, mu_h, z0_57, eq_57, er_19)
                        g_r0 = zsm.generation_metrics(real_spon_held, s_r0, max_lag=int(gen_cfg["acf_max_lag"]))
                        p_r0 = solve_discrete_lyapunov(a_s1, q_r0)
                        p_r0 = 0.5 * (p_r0 + p_r0.T)
                        yw_r0 = float(np.linalg.norm(a_s1 @ p_r0 - gamma_mix_mom[1], ord="fro") / (np.linalg.norm(gamma_mix_mom[1], ord="fro") + 1e-12))
                        scov_r0 = float(np.linalg.norm(p_r0 - gamma_mix_mom[0], ord="fro") / (np.linalg.norm(gamma_mix_mom[0], ord="fro") + 1e-12))
                        rows[name]["gen3_b_q_audit"]["R0_S1_G4"] = {
                            "data_loss_opt": d_r0["data_loss_opt"],
                            "kkt_res": d_r0["kkt_res"],
                            "converged": 1.0 if d_r0["converged"] else 0.0,
                            "stat_cov_fit_err": scov_r0,
                            "yw_model_rel_err": yw_r0,
                            "s_rel_strength": 0.0,
                            "q_xi_trace_ratio": 0.0,
                            "log_psd_rmse": g_r0["log_psd_rmse"],
                            "acf_rmse": g_r0["acf_rmse"],
                            "spatial_cov_rmse": g_r0["spatial_cov_rmse"],
                        }

                    # Arm 1: C1_fixed_qxi (same as R2_lyap)
                    q_eps_c1f, d_c1f = zg3m.solve_colored_lyap_q_eps(
                        a_s1, b_pop, f_mat, q_xi_mix, q_eps_mix, gamma_mix_mom, w_mom,
                        lam=bq_lam, min_eig=bq_min_eig, maxiter=bq_maxiter, tol=bq_tol
                    )
                    _, q_aug_c1f = zg3m.build_augmented_ssm(a_s1, b_pop, f_mat, q_eps_c1f, q_xi_mix)

                    # Arm 2: C1_free_block (Q_eps >= dI, Q_xi >= dI, S = 0)
                    q_aug_c1b, d_c1b = solve_aug_lyapunov_q_strict(
                        a_aug, gamma_mix_mom, w_mom, q_aug_0, dim_z=n_tot, mode="free_block",
                        lam=bq_lam, min_eig=bq_min_eig, maxiter=bq_maxiter, tol=bq_tol
                    )

                    # Arm 3: C2_full_joint (full joint Q_aug >= dI, S != 0 allowed)
                    q_aug_c2, d_c2 = solve_aug_lyapunov_q_strict(
                        a_aug, gamma_mix_mom, w_mom, q_aug_0, dim_z=n_tot, mode="full_joint",
                        lam=bq_lam, min_eig=bq_min_eig, maxiter=bq_maxiter, tol=bq_tol
                    )

                    c1f_diag = {
                        "data_loss_opt": d_c1f["data_loss_opt"],
                        "kkt_res": d_c1f["kkt_res"],
                        "converged": 1.0 if d_c1f["converged"] else 0.0,
                        "s_rel_strength": 0.0,
                        "q_xi_trace_ratio": 1.0,
                    }
                    for tag, q_use, diag_use in (
                        (f"C1_fixed_qxi_m{m_dim}", q_aug_c1f, c1f_diag),
                        (f"C1_free_block_m{m_dim}", q_aug_c1b, d_c1b),
                        (f"C2_full_joint_m{m_dim}", q_aug_c2, d_c2),
                    ):
                        yw_m = zg3m.colored_moment_diagnostics(a_aug, q_use, a_s1, b_pop, gamma_mix_mom)
                        sims_m = generate_joint_colored_crn(a_aug, q_use, c_held_aug, r_held_57, mu_h, z0_aug, eq_aug, er_19)
                        gen_m = zsm.generation_metrics(real_spon_held, sims_m, max_lag=int(gen_cfg["acf_max_lag"]))
                        rows[name]["gen3_b_q_audit"][tag] = {
                            "data_loss_opt": float(diag_use["data_loss_opt"]),
                            "kkt_res": float(diag_use["kkt_res"]),
                            "converged": float(diag_use["converged"]),
                            "s_rel_strength": float(diag_use["s_rel_strength"]),
                            "q_xi_trace_ratio": float(diag_use["q_xi_trace_ratio"]),
                            "stat_cov_fit_err": yw_m["stat_cov_fit_err"],
                            "yw_model_rel_err": yw_m["yw_model_rel_err"],
                            "log_psd_rmse": gen_m["log_psd_rmse"],
                            "acf_rmse": gen_m["acf_rmse"],
                            "spatial_cov_rmse": gen_m["spatial_cov_rmse"],
                        }

            # Module 3: AR(5) vs S1 Observability Gramian, NIS, & 60s Blackout Curve at b=180
            if b == obs_b:
                _, a_ar5, _, q_ar5_mix, ar5_diag = zg3m.select_arp_filtering_cv(
                    st_pre, w_ar5_pop, q_ar5_pop, ar_p, n_anc, h_list, cands, ar_cap, n_folds, q_shrink, q_ridge, obs_noise
                )
                all_rho_ok &= float(ar5_diag["rho_fixed"]) <= ar_cap + 1e-9

                rows[name]["ar5_observability"]["S1_gramian"] = observability_gramian_metrics(
                    a_s1, c_obs_57, c_held_57, obs_noise, horizons=gram_hs, top_dim=None
                )
                rows[name]["ar5_observability"]["AR5_gramian"] = observability_gramian_metrics(
                    a_ar5, c_obs_ar5, c_held_ar5, obs_noise, horizons=gram_hs, top_dim=n_tot
                )
                s1_nis, c_s1 = kalman_nis_and_blackout_curve(
                    obs_anc_all, st[:, n_anc:], mu_h, a_s1, q_s1_mix, r_obs_57, n_tot, n_anc, nis_iv, gap_iv, eval_iv, is_arp=False
                )
                ar5_nis, c_ar5 = kalman_nis_and_blackout_curve(
                    obs_anc_all, st[:, n_anc:], mu_h, a_ar5, q_ar5_mix, r_obs_57, n_tot, n_anc, nis_iv, gap_iv, eval_iv, is_arp=True
                )
                rows[name]["ar5_observability"]["S1_nis_blackout"] = s1_nis
                rows[name]["ar5_observability"]["AR5_nis_blackout"] = ar5_nis
                curves_s1.append(c_s1)
                curves_ar5.append(c_ar5)

            # Module 4: Gen2 High-Precision Exact Check (maxiter=5000, tol=1e-9) on representative 4 fish
            if b == hp_b and name in hp_fish:
                for reg_name, gam_use, q0_use in (
                    ("P_mix_b180", gamma_mix_mom, q_s1_mix),
                    ("P_loc_b180", gamma_loc_mom, q_s1_loc),
                ):
                    _, d_ex = zg3m.solve_lyapunov_moment_q_strict(
                        a_s1,
                        gam_use,
                        w_hp,
                        q0_use,
                        lam=float(hp_cfg["q_reg_lambda"]),
                        min_eig=float(hp_cfg["q_min_eig"]),
                        maxiter=int(hp_cfg["spg_maxiter_exact"]),
                        tol=float(hp_cfg["spg_tol_exact"]),
                        snapshot_iter=int(hp_cfg["spg_maxiter_ref"]),
                    )
                    d400 = d_ex.pop("snapshot")
                    d_ex.pop("snapshot_q", None)
                    rows[name]["gen2_high_precision"][reg_name] = {
                        "spg400_data_loss": float(d400["data_loss_opt"]),
                        "spg400_kkt_res": float(d400["kkt_res"]),
                        "spg400_converged": bool(d400["converged"]),
                        "spg5000_data_loss": float(d_ex["data_loss_opt"]),
                        "spg5000_kkt_res": float(d_ex["kkt_res"]),
                        "spg5000_converged": bool(d_ex["converged"]),
                        "spg5000_iter": int(d_ex["n_iter"]),
                        "spg5000_stop_reason": d_ex["stop_reason"],
                        "gap_400_to_5000_abs": float(d400["data_loss_opt"] - d_ex["data_loss_opt"]),
                        "gap_400_to_5000_pct": float(100.0 * (d400["data_loss_opt"] - d_ex["data_loss_opt"]) / max(d_ex["data_loss_opt"], 1e-12)),
                    }

        print(f"[Z-Pool-Gen3-C0-Audit] fish {f_idx + 1}/{len(fish)} ({name}) done in {time.time() - t_fish:.1f}s", flush=True)

    summary_c0 = _agg_nested_dicts([rows[f]["c0_defect_spectrum"] for f in fish])
    summary_align = _agg_nested_dicts([rows[f]["c0_subspace_alignment"] for f in fish])
    summary_realizability = _agg_nested_dicts([rows[f]["gen3_b_realizability"] for f in fish])
    summary_q_audit = _agg_nested_dicts([rows[f]["gen3_b_q_audit"] for f in fish])
    summary_obs = _agg_nested_dicts([rows[f]["ar5_observability"] for f in fish])

    curve_summary = {
        "t_rel_gap_start_s": list(range(gap_iv[0], eval_iv[1])),
        "S1": {k: np.mean([c[k] for c in curves_s1], axis=0).tolist() for k in curves_s1[0]},
        "AR5": {k: np.mean([c[k] for c in curves_ar5], axis=0).tolist() for k in curves_ar5[0]},
    }
    hp_table = {f: rows[f]["gen2_high_precision"] for f in sorted(hp_fish)}

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "all_spectral_radii_bounded": all_rho_ok,
        },
        "admission": admission or {},
        "summary_c0_defect_spectrum": summary_c0,
        "summary_c0_subspace_alignment": summary_align,
        "summary_gen3_b_realizability": summary_realizability,
        "summary_gen3_b_q_audit": summary_q_audit,
        "summary_ar5_observability": summary_obs,
        "blackout_curves_mean": curve_summary,
        "gen2_high_precision_table": hp_table,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261232)
    dim, m_dim = 6, 2
    a = zsm.stabilize(0.22 * rng.normal(size=(dim, dim)), cap=0.82)
    b = 0.25 * rng.normal(size=(dim, m_dim))
    f = zsm.stabilize(0.30 * rng.normal(size=(m_dim, m_dim)), cap=0.80)
    a_aug, _ = zg3m.build_augmented_ssm(a, b, f, np.eye(dim), np.eye(m_dim))
    q_m = rng.normal(size=(dim + m_dim, 20))
    q_true = (q_m @ q_m.T) / 20.0 + 0.05 * np.eye(dim + m_dim)
    p_true = solve_discrete_lyapunov(a_aug, q_true)
    p_true = 0.5 * (p_true + p_true.T)

    lags = [0, 1, 2, 5]
    weights = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = {}
    ak = np.eye(dim + m_dim)
    for k in range(6):
        if k in lags:
            gammas[k] = (ak @ p_true)[:dim, :dim]
        ak = ak @ a_aug

    d0 = gammas[1] - a @ gammas[0]
    m_res = _svd_rank_metrics(d0, gammas[1], ranks=(2, 4))
    _, d_c2 = solve_aug_lyapunov_q_strict(a_aug, gammas, weights, np.eye(dim + m_dim), dim_z=dim, mode="full_joint", lam=0.0, maxiter=200, tol=1e-7)
    return {
        "d0_trunc_rem_sq_frac_m2": m_res["trunc_rem_sq_frac_m2"],
        "c2_joint_data_loss": float(d_c2["data_loss_opt"]),
        "c2_joint_s_rel_strength": float(d_c2["s_rel_strength"]),
    }

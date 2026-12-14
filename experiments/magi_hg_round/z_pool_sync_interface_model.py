"""Z-Pool-Sync-Interface model: operational post-blackout recovery regimes (S0-S4) with fixed (M, Q, R) and explicit no-update gate."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import s2_companion_audit_model as scam
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen3_c2_model as c2m
from . import z_pool_gen3_c3_model as c3m
from . import z_pool_gen3_closure_model as zg3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


# ---------------------------------------------------------------------------
# 1. Steady-State Kalman Gain & Task-Oriented Recovery Projector
# ---------------------------------------------------------------------------


def steady_state_kalman_gain(
    a_m: np.ndarray,
    q_f: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    p_init: np.ndarray | None = None,
    max_iter: int = 500,
    tol: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute DARE steady-state Kalman gain K_ss and posterior covariance P_ss^+ via Joseph iteration."""
    d = a_m.shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    q_sym = 0.5 * (q_f + q_f.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    ct = c_obs.T
    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)

    k_prev: np.ndarray | None = None
    k = np.zeros((d, c_obs.shape[0]), dtype=np.float64)
    for it in range(int(max_iter)):
        if it > 0:
            apa = a_m @ p @ a_m.T + q_sym
            p = 0.5 * (apa + apa.T)
        cp = c_obs @ p
        s = 0.5 * ((cp @ ct + r_sym) + (cp @ ct + r_sym).T)
        k = np.linalg.solve(s, cp).T
        ikc = eye_d - k @ c_obs
        p_up = ikc @ p @ ikc.T + k @ r_sym @ k.T
        p = 0.5 * (p_up + p_up.T)
        if k_prev is not None and float(np.max(np.abs(k - k_prev))) <= float(tol):
            break
        k_prev = k
    return k, p


def task_recovery_projector(
    a_m: np.ndarray,
    k_ss: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    horizon: int = 30,
    rank: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-r orthonormal basis U_r of steady-state closed-loop probe recovery Gramian G_rec(H)."""
    d = a_m.shape[0]
    phi_ss = (np.eye(d, dtype=np.float64) - k_ss @ c_obs) @ a_m
    hp = np.asarray(c_held, dtype=np.float64).copy()
    g_rec = hp.T @ hp
    for _ in range(1, int(horizon)):
        hp = hp @ phi_ss
        g_rec = g_rec + hp.T @ hp
    g_rec = 0.5 * (g_rec + g_rec.T)
    eigvals, eigvecs = np.linalg.eigh(g_rec)
    idx_desc = np.argsort(eigvals)[::-1]
    eigvals_desc = eigvals[idx_desc]
    eigvecs_desc = eigvecs[:, idx_desc]
    r_clip = max(1, min(int(rank), d))
    return eigvecs_desc[:, :r_clip].copy(), eigvals_desc


# ---------------------------------------------------------------------------
# 2. Operational Post-Blackout Recovery Filter & Exact Split Identities
# ---------------------------------------------------------------------------


def _select_operational_gain(
    regime: str,
    cfg: dict,
    idx_post: int,
    k_tv: np.ndarray,
    k_ss: np.ndarray,
    innov_g: np.ndarray,
    s_mat: np.ndarray,
    proj_pi: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """Return effective post-blackout recovery gain K_t^eff and scaling ratio diagnostic."""
    if regime == "S0":
        return k_tv, 1.0
    if regime == "S1":
        return k_ss, 0.0
    if regime == "S2":
        mode = str(cfg["mode"])
        if mode == "const":
            eta = float(cfg["eta"])
        elif mode == "ramp":
            eta = 1.0 - math.exp(-float(idx_post) / max(float(cfg["tau"]), 1e-12))
        else:
            raise ValueError(f"Unknown S2 mode: {mode}")
        return k_ss + eta * (k_tv - k_ss), float(eta)
    if regime == "S3":
        n_anc = float(innov_g.shape[0])
        maha_sq = float(innov_g @ np.linalg.solve(s_mat, innov_g))
        u_t = math.sqrt(max(0.0, maha_sq / max(n_anc, 1.0)))
        w_t = min(1.0, float(cfg["c"]) / max(u_t, 1e-12))
        mode = str(cfg["mode"])
        if mode == "scale_full":
            return w_t * k_tv, float(w_t)
        if mode == "scale_excess":
            return k_ss + w_t * (k_tv - k_ss), float(w_t)
        raise ValueError(f"Unknown S3 mode: {mode}")
    if regime == "S4":
        if proj_pi is None:
            raise ValueError("S4 requires proj_pi")
        diff_k = k_tv - k_ss
        k_par = proj_pi @ diff_k
        k_perp = diff_k - k_par
        a_par = float(cfg["alpha_par"])
        a_perp = float(cfg["alpha_perp"])
        k_eff = k_ss + a_par * k_par + a_perp * k_perp
        return k_eff, float(0.5 * (a_par + a_perp))
    raise ValueError(f"Unknown sync-interface regime: {regime}")


def run_sync_interface_filter(
    a_m: np.ndarray,
    q_f: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    r_obs: np.ndarray,
    r_held: np.ndarray,
    obs_anc_all: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    regime: str,
    cfg: dict | None = None,
    k_ss: np.ndarray | None = None,
    proj_u: np.ndarray | None = None,
    dare_max_iter: int = 500,
    dare_tol: float = 1e-12,
    gram_horizon: int = 30,
) -> dict[str, float]:
    """Run exact continuous reference (S0) vs operational blackout recovery (S0-S4) with exact algebraic splits."""
    cfg_eff = cfg or {}
    d = a_m.shape[0]
    n_anc, n_held = c_obs.shape[0], c_held.shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    ct, ch_t = c_obs.T, c_held.T
    q_sym = 0.5 * (q_f + q_f.T)
    r_sym = 0.5 * (r_obs + r_obs.T)

    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)

    if k_ss is None and regime in ("S1", "S2", "S3", "S4"):
        k_ss, _ = steady_state_kalman_gain(a_m, q_sym, c_obs, r_sym, p_init=p_inf, max_iter=dare_max_iter, tol=dare_tol)

    proj_pi: np.ndarray | None = None
    if regime == "S4":
        if proj_u is None:
            proj_u, _ = task_recovery_projector(
                a_m, k_ss, c_obs, c_held, horizon=gram_horizon, rank=int(cfg_eff.get("rank", 8))
            )
        proj_pi = proj_u @ proj_u.T

    # 1. Exact continuous reference S0 over [0, eval_iv[1])
    n_steps = int(eval_iv[1])
    m = np.zeros(d, dtype=np.float64)
    p = p_inf.copy()
    m_cont = np.empty((n_steps, d), dtype=np.float64)
    k_cont = np.empty((n_steps, d, n_anc), dtype=np.float64)
    innov_cont = np.empty((n_steps, n_anc), dtype=np.float64)
    m_pre_gap = np.zeros(d, dtype=np.float64)
    p_pre_gap = p_inf.copy()

    for t in range(n_steps):
        if t > 0:
            m = a_m @ m
            apa = a_m @ p @ a_m.T + q_sym
            p = 0.5 * (apa + apa.T)
        cp = c_obs @ p
        s = 0.5 * ((cp @ ct + r_sym) + (cp @ ct + r_sym).T)
        k = np.linalg.solve(s, cp).T
        innov = obs_anc_all[t] - c_obs @ m
        m = m + k @ innov
        ikc = eye_d - k @ c_obs
        p_up = ikc @ p @ ikc.T + k @ r_sym @ k.T
        p = 0.5 * (p_up + p_up.T)
        m_cont[t] = m
        k_cont[t] = k
        innov_cont[t] = innov
        if t == int(gap_iv[0]) - 1:
            m_pre_gap = m.copy()
            p_pre_gap = p.copy()

    # 2. Blackout open-loop propagation over [gap_iv[0], gap_iv[1])
    m_g = m_pre_gap.copy()
    p_g = p_pre_gap.copy()
    for _ in range(int(gap_iv[0]), int(gap_iv[1])):
        m_g = a_m @ m_g
        apa = a_m @ p_g @ a_m.T + q_sym
        p_g = 0.5 * (apa + apa.T)

    # End-of-blackout divergence prior to first recovery observation
    d_end_vec = (m_g - m_cont[int(gap_iv[1]) - 1]) @ ch_t
    d_end_rms = float(np.sqrt(np.mean(np.square(d_end_vec))))

    dm_hom = (m_g - m_cont[int(gap_iv[1]) - 1]).copy()
    dm_inj = np.zeros(d, dtype=np.float64)

    # 3. Post-blackout recovery filter over [eval_iv[0], eval_iv[1])
    ev_len = int(eval_iv[1]) - int(eval_iv[0])
    m_gap_ev = np.empty((ev_len, d), dtype=np.float64)
    d_hom_ev = np.empty((ev_len, d), dtype=np.float64)
    d_inj_ev = np.empty((ev_len, d), dtype=np.float64)
    pvars_joseph_obs = np.empty(ev_len, dtype=np.float64)
    gain_scales = np.empty(ev_len, dtype=np.float64)
    min_eig_p = float("inf")
    r_held_mean = float(np.trace(r_held) / float(n_held))

    for idx, t in enumerate(range(int(eval_iv[0]), int(eval_iv[1]))):
        m_g = a_m @ m_g
        apa = a_m @ p_g @ a_m.T + q_sym
        p_g = 0.5 * (apa + apa.T)
        cp = c_obs @ p_g
        s = 0.5 * ((cp @ ct + r_sym) + (cp @ ct + r_sym).T)
        k_tv = np.linalg.solve(s, cp).T
        innov_g = obs_anc_all[t] - c_obs @ m_g

        k_eff, g_sc = _select_operational_gain(regime, cfg_eff, idx, k_tv, k_ss, innov_g, s, proj_pi)
        gain_scales[idx] = g_sc
        m_g = m_g + k_eff @ innov_g
        ikc = eye_d - k_eff @ c_obs
        p_up = ikc @ p_g @ ikc.T + k_eff @ r_sym @ k_eff.T
        p_g = 0.5 * (p_up + p_up.T)
        min_eig_p = min(min_eig_p, float(np.min(np.linalg.eigvalsh(p_g))))
        pvars_joseph_obs[idx] = float(np.trace(c_held @ p_g @ ch_t) / float(n_held)) + r_held_mean
        m_gap_ev[idx] = m_g

        # Exact time-varying recovery split for arbitrary operational gain K_t^eff
        phi_t = ikc @ a_m
        dm_hom = phi_t @ dm_hom
        dm_inj = phi_t @ dm_inj + (k_eff - k_cont[t]) @ innov_cont[t]
        d_hom_ev[idx] = dm_hom
        d_inj_ev[idx] = dm_inj

    true_ev = st_held[int(eval_iv[0]) : int(eval_iv[1])]
    cont_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ ch_t
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    e_c = true_ev - cont_pred
    e_g = true_ev - gap_pred
    delta = gap_pred - cont_pred

    j_est_cont_sum = float(np.sum(np.mean(np.square(e_c), axis=1)))
    j_est_gap_sum = float(np.sum(np.mean(np.square(e_g), axis=1)))
    j_sync_sum = float(np.sum(np.mean(np.square(delta), axis=1)))
    j_cross_sum = float(-2.0 * np.sum(np.mean(e_c * delta, axis=1)))
    decomp_err = abs(j_est_gap_sum - (j_est_cont_sum + j_sync_sum + j_cross_sum))
    if decomp_err > 1e-10:
        raise ValueError(f"Post-gap decomposition mismatch: {decomp_err}")

    delta_hom = d_hom_ev @ ch_t
    delta_inj = d_inj_ev @ ch_t
    tv_split_err = float(np.max(np.abs(delta - (delta_hom + delta_inj))))
    if tv_split_err > 1e-9:
        raise ValueError(f"TV hom+inj split mismatch: {tv_split_err}")

    j_hom = float(np.sum(np.mean(np.square(delta_hom), axis=1)))
    j_inj = float(np.sum(np.mean(np.square(delta_inj), axis=1)))
    j_hom_inj = float(2.0 * np.sum(np.mean(delta_hom * delta_inj, axis=1)))
    sync_split_err = abs(j_sync_sum - (j_hom + j_inj + j_hom_inj))
    if sync_split_err > 1e-10:
        raise ValueError(f"Sync hom+inj+cross split mismatch: {sync_split_err}")

    post_d = np.sqrt(np.mean(np.square(delta), axis=1))
    half_hits = np.where(post_d <= 0.5 * max(d_end_rms, 1e-12))[0]
    half_life = float(half_hits[0] + 1) if len(half_hits) > 0 else float(len(post_d))

    post_rmse = float(np.sqrt(np.mean(np.square(e_g))))
    cont_rmse = float(np.sqrt(np.mean(np.square(e_c))))
    first5 = min(5, ev_len)
    first5_rmse = float(np.sqrt(np.mean(np.square(e_g[:first5]))))
    first5_jsync = float(np.sum(np.mean(np.square(delta[:first5]), axis=1)))
    post_mses = np.mean(np.square(e_g), axis=1)
    post_cal_obs = float(np.mean(post_mses) / max(float(np.mean(pvars_joseph_obs)), 1e-12))

    return {
        "gap30_j_est_gap_sum": j_est_gap_sum,
        "gap30_j_est_cont_sum": j_est_cont_sum,
        "gap30_j_sync": j_sync_sum,
        "gap30_j_cross_sum": j_cross_sum,
        "gap30_decomp_err": float(decomp_err),
        "gap30_j_sync_hom": j_hom,
        "gap30_j_sync_inj": j_inj,
        "gap30_j_sync_hom_inj": j_hom_inj,
        "gap30_sync_split_err": float(sync_split_err),
        "gap30_tv_split_max_err": tv_split_err,
        "gap30_gain_inj_energy_ratio": float(j_inj / max(j_hom + j_inj, 1e-12)),
        "gap30_gain_inj_share_total": float(j_inj / max(j_sync_sum, 1e-12)),
        "gap30_hom_inj_share_total": float(j_hom_inj / max(j_sync_sum, 1e-12)),
        "gap30_post_gap_rmse": post_rmse,
        "gap30_cont_eval_rmse": cont_rmse,
        "gap30_delta_gap_rmse": float(post_rmse - cont_rmse),
        "gap30_first5s_rmse": first5_rmse,
        "gap30_first5s_j_sync": first5_jsync,
        "recovery_half_life_s": half_life,
        "post_gap_probe_mse_over_joseph_var_obs": post_cal_obs,
        "mean_gain_scale_ratio": float(np.mean(gain_scales)),
        "joseph_min_eig": float(min_eig_p),
    }


# ---------------------------------------------------------------------------
# 3. Causal Inner-Prefix CV with Explicit no-update (S0) Rejection Gate
# ---------------------------------------------------------------------------


def _fold_blackout_intervals(tr_end: int, va_end: int, cv_cfg: dict) -> tuple[tuple[int, int], tuple[int, int]]:
    avail = int(va_end) - int(tr_end)
    burn_cfg = int(cv_cfg["burnin_steps"])
    gap_cfg = int(cv_cfg["prefix_blackout_len_s"])
    eval_cfg = int(cv_cfg["prefix_eval_len_s"])
    if avail >= burn_cfg + gap_cfg + eval_cfg:
        va_s = int(tr_end) + burn_cfg
        ge = va_s + gap_cfg
        return (va_s, ge), (ge, ge + eval_cfg)
    burn = max(2, min(burn_cfg, avail // 5))
    rem = avail - burn
    gap_d = max(4, min(gap_cfg, rem // 2))
    va_s = int(tr_end) + burn
    ge = va_s + gap_d
    return (va_s, ge), (ge, int(va_end))


def check_sync_rejection_gate(
    cand_scores: dict[str, float],
    base_scores: dict[str, float],
    gate_cfg: dict,
) -> tuple[bool, dict[str, bool]]:
    """Enforce no-update (S0) rejection gate on heldout inner-prefix blackout windows."""
    c_est = cand_scores["val_j_est_gap"] <= float(gate_cfg["est_gap_ratio_cap"]) * base_scores["val_j_est_gap"]
    est_rel = (base_scores["val_j_est_gap"] - cand_scores["val_j_est_gap"]) / max(base_scores["val_j_est_gap"], 1e-9)
    sync_rel = (base_scores["val_j_sync"] - cand_scores["val_j_sync"]) / max(base_scores["val_j_sync"], 1e-9)
    est_gain = est_rel >= float(gate_cfg["min_est_gap_rel_gain"])
    sync_gain = (sync_rel >= float(gate_cfg["min_sync_rel_gain"])) and (cand_scores["val_j_est_gap"] <= base_scores["val_j_est_gap"])
    c_net = bool(est_gain or sync_gain)
    flags = {"est_gap_ok": bool(c_est), "net_gain_ok": bool(c_net)}
    return all(flags.values()), flags


def select_sync_interface_cv(
    regime: str,
    st_pre: np.ndarray,
    inner_folds: list[dict],
    r_val: float,
    c_obs_aug: np.ndarray,
    c_held_aug: np.ndarray,
    protocol: dict,
) -> tuple[dict, bool, dict]:
    """Select causal operational recovery hyperparameters or fall back explicitly to S0."""
    si_cfg = protocol["model"]["sync_interface"]
    cv_cfg = si_cfg["inner_cv"]
    gate_cfg = si_cfg["rejection_gate"]
    dare_max = int(si_cfg["dare_max_iter"])
    dare_tol = float(si_cfg["dare_tol"])
    gram_h = int(si_cfg["gram_horizon_s"])
    n_anc = c_obs_aug.shape[0]
    n_held = c_held_aug.shape[0]
    r_obs = float(r_val) * np.eye(n_anc, dtype=np.float64)
    r_held = float(r_val) * np.eye(n_held, dtype=np.float64)

    if regime in ("S0", "S1"):
        return {}, True, {"accepted": True, "fallback_to_s0": False, "n_feasible_cands": 1, "selected_cfg": {}, "cand_records": []}

    grid_key = {"S2": "s2_grid", "S3": "s3_grid", "S4": "s4_grid"}[regime]
    grid = list(si_cfg[grid_key])

    # Precompute fold-specific inputs & S0 anchor scores
    fold_cache: list[dict] = []
    for f in inner_folds:
        tr_end, va_end = int(f["tr_end"]), int(f["va_end"])
        mu_tr = f["mu_tr"]
        mu_h = mu_tr[n_anc:]
        m_f = f["m_f"]
        q_f = 0.5 * (f["q_c2_f"] + f["q_c2_f"].T)
        gap_iv, eval_iv = _fold_blackout_intervals(tr_end, va_end, cv_cfg)
        st_sub = st_pre[:va_end]
        obs_anc = st_sub[:, :n_anc] - mu_tr[:n_anc]
        st_held = st_sub[:, n_anc:]
        k_ss_f, _ = steady_state_kalman_gain(m_f, q_f, c_obs_aug, r_obs, max_iter=dare_max, tol=dare_tol)
        u_max_f: np.ndarray | None = None
        if regime == "S4":
            max_r = max(int(c["rank"]) for c in grid)
            u_max_f, _ = task_recovery_projector(m_f, k_ss_f, c_obs_aug, c_held_aug, horizon=gram_h, rank=max_r)
        s0_m = run_sync_interface_filter(
            m_f, q_f, c_obs_aug, c_held_aug, r_obs, r_held, obs_anc, st_held, mu_h,
            gap_iv, eval_iv, "S0", k_ss=k_ss_f, dare_max_iter=dare_max, dare_tol=dare_tol, gram_horizon=gram_h,
        )
        fold_cache.append(
            {
                "m_f": m_f, "q_f": q_f, "obs_anc": obs_anc, "st_held": st_held, "mu_h": mu_h,
                "gap_iv": gap_iv, "eval_iv": eval_iv, "k_ss": k_ss_f, "u_max": u_max_f, "s0": s0_m,
            }
        )

    base_mean = {
        "val_j_est_gap": float(np.mean([fc["s0"]["gap30_j_est_gap_sum"] for fc in fold_cache])),
        "val_j_sync": float(np.mean([fc["s0"]["gap30_j_sync"] for fc in fold_cache])),
    }

    cand_records: list[dict] = []
    feas_cands: list[dict] = []
    for idx_c, cfg in enumerate(grid):
        f_est, f_sync = [], []
        for fc in fold_cache:
            u_use = fc["u_max"][:, : int(cfg["rank"])] if regime == "S4" else None
            cm = run_sync_interface_filter(
                fc["m_f"], fc["q_f"], c_obs_aug, c_held_aug, r_obs, r_held,
                fc["obs_anc"], fc["st_held"], fc["mu_h"], fc["gap_iv"], fc["eval_iv"],
                regime, cfg=cfg, k_ss=fc["k_ss"], proj_u=u_use,
                dare_max_iter=dare_max, dare_tol=dare_tol, gram_horizon=gram_h,
            )
            f_est.append(cm["gap30_j_est_gap_sum"])
            f_sync.append(cm["gap30_j_sync"])
        cand_scores = {"val_j_est_gap": float(np.mean(f_est)), "val_j_sync": float(np.mean(f_sync))}
        passed, flags = check_sync_rejection_gate(cand_scores, base_mean, gate_cfg)
        rec = {
            "idx": int(idx_c),
            "cfg": dict(cfg),
            "mean_scores": cand_scores,
            "gate_passed": bool(passed),
            "gate_flags": flags,
        }
        cand_records.append(rec)
        if passed:
            feas_cands.append(rec)

    if feas_cands:
        chosen = min(feas_cands, key=lambda r: (r["mean_scores"]["val_j_est_gap"], r["mean_scores"]["val_j_sync"]))
        accepted = True
        selected_cfg = dict(chosen["cfg"])
    else:
        accepted = False
        selected_cfg = {"action": "no_update"}

    return selected_cfg, accepted, {
        "accepted": bool(accepted),
        "fallback_to_s0": bool(not accepted),
        "n_feasible_cands": int(len(feas_cands)),
        "base_mean": base_mean,
        "selected_cfg": selected_cfg,
        "cand_records": cand_records,
    }


# ---------------------------------------------------------------------------
# 4. Full 22-Fish Controlled Runner & Contrasts
# ---------------------------------------------------------------------------


def _pair_contrast(rows: dict, slice_key: str, bkey_c: str, reg_c: str, bkey_r: str, reg_r: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["slices"][slice_key][bkey_c][reg_c][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["slices"][slice_key][bkey_r][reg_r][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = (
        lower_better
        and ("delta_gap" not in key)
        and ("cross" not in key)
        and ("hom_inj" not in key)
        and ("share" not in key)
        and np.all(vals_r > 1e-12)
    )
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


def _eval_verdict(summary_slices: dict, accept_summary: dict) -> dict:
    out: dict[str, dict] = {}
    for skey in ("primary_b180_m16", "sensitivity_b120_m16"):
        ref = summary_slices[skey]["REF"]["S0"]
        d0_s0 = summary_slices[skey]["BASE_D0"]["S0"]
        out[skey] = {}
        for bkey in ("BASE_D0", "BASE_D1"):
            b_s0 = summary_slices[skey][bkey]["S0"]
            per_reg = {}
            for reg in ("S1", "S2", "S3", "S4"):
                cand = summary_slices[skey][bkey][reg]
                den_sync_ref = float(d0_s0["gap30_j_sync"]["mean"]) - float(ref["gap30_j_sync"]["mean"])
                sync_vs_base_pct = 100.0 * (float(b_s0["gap30_j_sync"]["mean"]) - float(cand["gap30_j_sync"]["mean"])) / max(float(b_s0["gap30_j_sync"]["mean"]), 1e-12)
                est_vs_base_pct = 100.0 * (float(b_s0["gap30_j_est_gap_sum"]["mean"]) - float(cand["gap30_j_est_gap_sum"]["mean"])) / max(float(b_s0["gap30_j_est_gap_sum"]["mean"]), 1e-12)
                sync_closure_vs_d0 = 100.0 * (float(d0_s0["gap30_j_sync"]["mean"]) - float(cand["gap30_j_sync"]["mean"])) / den_sync_ref if abs(den_sync_ref) > 1e-12 else 0.0
                per_reg[reg] = {
                    "epistemic_class": "operational_approximate_assimilator",
                    "accepted_count": accept_summary[skey][bkey][reg]["accepted_count"],
                    "accepted_rate": accept_summary[skey][bkey][reg]["accepted_rate"],
                    "gap30_j_sync_rel_gain_vs_own_s0_pct": float(sync_vs_base_pct),
                    "gap30_j_est_gap_rel_gain_vs_own_s0_pct": float(est_vs_base_pct),
                    "gap30_j_sync_closure_vs_d0_s0_to_ref_pct": float(sync_closure_vs_d0),
                }
            out[skey][bkey] = per_reg
    return out


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    c3_results: dict,
    admission: dict | None = None,
    max_fish: int | None = None,
) -> dict:
    """Run controlled Z-Pool-Sync-Interface ablation across REF, BASE_D0, and BASE_D1 with fixed (M, Q, R)."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    c3_rows = c3_results["analysis"]["rows"]
    clock = protocol["clock"]
    model = protocol["model"]
    si_cfg = model["sync_interface"]
    dare_max = int(si_cfg["dare_max_iter"])
    dare_tol = float(si_cfg["dare_tol"])
    gram_h = int(si_cfg["gram_horizon_s"])

    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    gap_iv = (int(clock["blackout_gap_s"][0]), int(clock["blackout_gap_s"][1]))
    eval_iv = (int(clock["blackout_eval_s"][0]), int(clock["blackout_eval_s"][1]))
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
    opt_lam = float(m_opt["q_reg_lambda"])
    opt_min_eig = float(m_opt["q_min_eig"])
    spg_maxiter = int(m_opt["spg_maxiter"])
    spg_tol = float(m_opt["spg_tol"])
    nm_m = int(m_opt["nonmonotone_m"])

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish_all}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs_0 = obs_noise * np.eye(n_anc)
    r_held_0 = obs_noise * np.eye(n_held)

    rows: dict[str, dict] = {}
    max_s0_parity_err = 0.0
    max_decomp_err = 0.0
    max_sync_split_err = 0.0
    max_tv_split_err = 0.0
    all_joseph_psd = True

    slice_order = ["primary_b180_m16", "sensitivity_b120_m16"]
    slices_cfg = protocol["slices"]

    for name in fish:
        donors = [d for d in fish_all if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)
        res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
        pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

        rows[name] = {"slices": {}}
        for skey in slice_order:
            sl = slices_cfg[skey]
            b = int(sl["budget_s"])
            m_dim = int(sl["memory_dim"])
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            mu_h = mu_b[n_anc:]
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]
            st_held_all = st[:, n_anc:]

            a_s1, _, q_s1_mix, oof_folds = c1m.build_strict_oof_s1_folds(
                st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
                q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands
            )
            gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
            gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

            c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
            c_obs_aug[:, :n_anc] = np.eye(n_anc)
            c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
            c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

            _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
                "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
                mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
            )
            q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
                a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="free_block",
                lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m
            )
            q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
                a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
                lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m, q_warm_start=q_c1_opt
            )
            inner_folds = c2m.build_stage3_inner_folds(
                st_pre, a_s1_pop, q_s1_pop, donor_blks, res_donors, pop_res_stats,
                gamma_pop_mom, mom_lags, w_mom, m_dim, n_anc, h_list, protocol,
            )

            # 1. REF S0 (exact match check vs C3 REF)
            ref_s0 = run_sync_interface_filter(
                a_s1, q_s1_mix, c_obs_57, c_held_57, r_obs_0, r_held_0,
                obs_anc_all, st_held_all, mu_h, gap_iv, eval_iv, "S0",
                dare_max_iter=dare_max, dare_tol=dare_tol, gram_horizon=gram_h,
            )
            ref_s0["accepted"] = 1.0
            ref_s0["fallback_to_s0"] = 0.0
            ref_s0["r_mean"] = obs_noise

            c3_arms = c3_rows[name]["slices"][skey]["arms"]
            for chk_k in ("gap30_j_est_gap_sum", "gap30_j_sync", "gap30_j_cross_sum", "gap30_post_gap_rmse"):
                max_s0_parity_err = max(max_s0_parity_err, abs(float(ref_s0[chk_k]) - float(c3_arms["REF"][chk_k])))

            # 2. Evaluate BASE_D0 (R=1e-4*I) and BASE_D1 (R=r_D1*I from frozen C3 archive)
            r_d1 = float(c3_arms["D1"]["r_mean"])
            d1_accepted_in_c3 = bool(float(c3_arms["D1"]["accepted"]) > 0.5)
            base_configs = {
                "BASE_D0": {"r_val": obs_noise, "c3_arm": "D0", "c3_accepted": True},
                "BASE_D1": {"r_val": r_d1, "c3_arm": "D1", "c3_accepted": d1_accepted_in_c3},
            }

            slice_out: dict[str, dict] = {
                "REF": {"S0": ref_s0},
                "base_model_law": {
                    "model_prob_law_changed": False,
                    "REF": dict(c3_arms["REF"]),
                    "BASE_D0": dict(c3_arms["D0"]),
                    "BASE_D1": dict(c3_arms["D1"]),
                },
                "cv_diags": {},
            }

            for bkey, binfo in base_configs.items():
                r_val = float(binfo["r_val"])
                r_obs_b = r_val * np.eye(n_anc, dtype=np.float64)
                r_held_b = r_val * np.eye(n_held, dtype=np.float64)
                k_ss_b, _ = steady_state_kalman_gain(a_c2, q_c2_opt, c_obs_aug, r_obs_b, max_iter=dare_max, tol=dare_tol)
                max_r_s4 = max(int(c["rank"]) for c in si_cfg["s4_grid"])
                u_max_b, _ = task_recovery_projector(a_c2, k_ss_b, c_obs_aug, c_held_aug, horizon=gram_h, rank=max_r_s4)

                base_out: dict[str, dict] = {}
                cv_out: dict[str, dict] = {}
                s0_metrics: dict[str, float] | None = None

                for reg in ("S0", "S1", "S2", "S3", "S4"):
                    sel_cfg, acc, cv_diag = select_sync_interface_cv(
                        reg, st_pre, inner_folds, r_val, c_obs_aug, c_held_aug, protocol
                    )
                    cv_out[reg] = cv_diag
                    if reg in ("S2", "S3", "S4") and not acc:
                        # Explicit no-update fallback: identical to S0
                        ev = dict(s0_metrics)
                        ev["accepted"] = 0.0
                        ev["fallback_to_s0"] = 1.0
                        ev["r_mean"] = r_val
                    else:
                        u_use = u_max_b[:, : int(sel_cfg["rank"])] if reg == "S4" else None
                        ev = run_sync_interface_filter(
                            a_c2, q_c2_opt, c_obs_aug, c_held_aug, r_obs_b, r_held_b,
                            obs_anc_all, st_held_all, mu_h, gap_iv, eval_iv,
                            reg, cfg=sel_cfg, k_ss=k_ss_b, proj_u=u_use,
                            dare_max_iter=dare_max, dare_tol=dare_tol, gram_horizon=gram_h,
                        )
                        ev["accepted"] = 1.0 if reg != "S0" else 1.0
                        ev["fallback_to_s0"] = 0.0
                        ev["r_mean"] = r_val
                        if reg == "S0":
                            s0_metrics = ev
                    base_out[reg] = ev

                    max_decomp_err = max(max_decomp_err, float(ev["gap30_decomp_err"]))
                    max_sync_split_err = max(max_sync_split_err, float(ev["gap30_sync_split_err"]))
                    max_tv_split_err = max(max_tv_split_err, float(ev["gap30_tv_split_max_err"]))
                    if float(ev["joseph_min_eig"]) < -1e-9:
                        all_joseph_psd = False

                # Strict S0 parity audit vs frozen C3
                c3_ref_arm = c3_arms[binfo["c3_arm"]]
                for chk_k in ("gap30_j_est_gap_sum", "gap30_j_sync", "gap30_j_cross_sum", "gap30_post_gap_rmse"):
                    max_s0_parity_err = max(max_s0_parity_err, abs(float(base_out["S0"][chk_k]) - float(c3_ref_arm[chk_k])))

                slice_out[bkey] = base_out
                slice_out["cv_diags"][bkey] = cv_out

            rows[name]["slices"][skey] = slice_out

    # Summary slices & accept rates
    sample_row = next(iter(rows.values()))
    metric_keys = sorted(sample_row["slices"]["primary_b180_m16"]["BASE_D0"]["S0"].keys())
    summary_slices: dict[str, dict] = {}
    accept_summary: dict[str, dict] = {}

    for skey in slice_order:
        summary_slices[skey] = {"REF": {"S0": {}}, "BASE_D0": {}, "BASE_D1": {}}
        accept_summary[skey] = {}
        for mk in metric_keys:
            vals = [float(rows[f]["slices"][skey]["REF"]["S0"][mk]) for f in fish]
            summary_slices[skey]["REF"]["S0"][mk] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
        for bkey in ("BASE_D0", "BASE_D1"):
            accept_summary[skey][bkey] = {}
            for reg in ("S0", "S1", "S2", "S3", "S4"):
                summary_slices[skey][bkey][reg] = {}
                for mk in metric_keys:
                    vals = [float(rows[f]["slices"][skey][bkey][reg][mk]) for f in fish]
                    summary_slices[skey][bkey][reg][mk] = {"mean": float(np.mean(vals)), "median": float(np.median(vals))}
                if reg in ("S1", "S2", "S3", "S4"):
                    acc_n = int(sum(int(rows[f]["slices"][skey][bkey][reg]["accepted"] > 0.5) for f in fish))
                    accept_summary[skey][bkey][reg] = {
                        "accepted_count": acc_n,
                        "fallback_count": len(fish) - acc_n,
                        "accepted_rate": float(acc_n / len(fish)),
                    }

    # Key paired contrasts
    c_specs = [
        ("gap30_j_est_gap_sum", True),
        ("gap30_j_sync", True),
        ("gap30_j_sync_hom", True),
        ("gap30_j_sync_inj", True),
        ("gap30_j_sync_hom_inj", True),
        ("gap30_j_cross_sum", False),
        ("gap30_post_gap_rmse", True),
        ("gap30_first5s_rmse", True),
        ("gap30_first5s_j_sync", True),
        ("recovery_half_life_s", True),
        ("post_gap_probe_mse_over_joseph_var_obs", True),
    ]
    contrasts: dict[str, dict] = {}
    for skey in slice_order:
        for bkey in ("BASE_D0", "BASE_D1"):
            for r_c, r_r in (("S1", "S0"), ("S2", "S0"), ("S3", "S0"), ("S4", "S0"), ("S2", "S1"), ("S3", "S1"), ("S4", "S1"), ("S4", "S2")):
                for mk, lb in c_specs:
                    contrasts[f"{skey}::{bkey}::{r_c}_vs_{r_r}@{mk}"] = _pair_contrast(rows, skey, bkey, r_c, bkey, r_r, mk, lower_better=lb)
        for mk, lb in c_specs:
            contrasts[f"{skey}::BASE_D1_S4_vs_BASE_D0_S0@{mk}"] = _pair_contrast(rows, skey, "BASE_D1", "S4", "BASE_D0", "S0", mk, lower_better=lb)
            contrasts[f"{skey}::BASE_D1_S2_vs_BASE_D0_S0@{mk}"] = _pair_contrast(rows, skey, "BASE_D1", "S2", "BASE_D0", "S0", mk, lower_better=lb)

    return {
        "invariants": {
            "scored_fish": len(fish),
            "complete": len(fish) == 22,
            "max_s0_parity_err_vs_c3": float(max_s0_parity_err),
            "max_gap30_decomp_err": float(max_decomp_err),
            "max_gap30_sync_split_err": float(max_sync_split_err),
            "max_gap30_tv_split_max_err": float(max_tv_split_err),
            "all_joseph_psd": bool(all_joseph_psd),
        },
        "admission": admission,
        "summary_slices": summary_slices,
        "accept_summary": accept_summary,
        "verdict": _eval_verdict(summary_slices, accept_summary),
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Verify exact decomposition, S1 zero-injection, S2/S3/S4 boundary equivalences, and Joseph PSD on synthetic SSM."""
    rng = np.random.default_rng(20261240)
    d, n_anc, n_held, n_steps = 12, 8, 4, 140
    a_raw = rng.standard_normal((d, d)) * 0.22
    a_m = zsm.stabilize(a_raw, cap=0.88)
    b = rng.standard_normal((d, d)) * 0.25
    q_f = 0.5 * (b @ b.T) + 0.05 * np.eye(d)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs = 0.02 * np.eye(n_anc)
    r_held = 0.02 * np.eye(n_held)

    x = np.zeros(d, dtype=np.float64)
    y_all = np.zeros((n_steps, d), dtype=np.float64)
    q_chol = np.linalg.cholesky(q_f)
    for t in range(n_steps):
        x = a_m @ x + q_chol @ rng.standard_normal(d)
        y_all[t] = x + math.sqrt(0.02) * rng.standard_normal(d)
    obs_anc = y_all[:, :n_anc]
    st_held = y_all[:, n_anc:]
    mu_h = np.zeros(n_held, dtype=np.float64)
    gap_iv, eval_iv = (90, 110), (110, 140)

    k_ss, _ = steady_state_kalman_gain(a_m, q_f, c_obs, r_obs)
    u_full, _ = task_recovery_projector(a_m, k_ss, c_obs, c_held, horizon=20, rank=d)

    m_s0 = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S0", k_ss=k_ss)
    m_s1 = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S1", k_ss=k_ss)
    m_s2_0 = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S2", cfg={"mode": "const", "eta": 0.0}, k_ss=k_ss)
    m_s2_1 = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S2", cfg={"mode": "const", "eta": 1.0}, k_ss=k_ss)
    m_s3_inf = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S3", cfg={"mode": "scale_full", "c": 1e9}, k_ss=k_ss)
    m_s4_full = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S4", cfg={"rank": d, "alpha_par": 1.0, "alpha_perp": 0.0}, k_ss=k_ss, proj_u=u_full)
    m_s4_zero = run_sync_interface_filter(a_m, q_f, c_obs, c_held, r_obs, r_held, obs_anc, st_held, mu_h, gap_iv, eval_iv, "S4", cfg={"rank": 4, "alpha_par": 0.0, "alpha_perp": 0.0}, k_ss=k_ss, proj_u=u_full[:, :4])

    return {
        "decomp_err_s0": m_s0["gap30_decomp_err"],
        "sync_split_err_s0": m_s0["gap30_sync_split_err"],
        "s1_inj": m_s1["gap30_j_sync_inj"],
        "s2_eta0_vs_s1": abs(m_s2_0["gap30_j_sync"] - m_s1["gap30_j_sync"]),
        "s2_eta1_vs_s0": abs(m_s2_1["gap30_j_sync"] - m_s0["gap30_j_sync"]),
        "s3_cinf_vs_s0": abs(m_s3_inf["gap30_j_sync"] - m_s0["gap30_j_sync"]),
        "s4_full_vs_s0": abs(m_s4_full["gap30_j_sync"] - m_s0["gap30_j_sync"]),
        "s4_zero_vs_s1": abs(m_s4_zero["gap30_j_sync"] - m_s1["gap30_j_sync"]),
    }

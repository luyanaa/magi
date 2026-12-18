"""Sealed P0-1 S2-Companion-Audit model: similarity-preserving AR(p) stabilization & S1 L-BFGS-B audit."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize

from . import z_pool_adapt_model as zpa
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


def build_raw_arp(
    blocks: Sequence[np.ndarray],
    p: int,
    ridge: float,
    prior_top: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit raw AR(p) top block W_top before stabilization; return (w_raw, a_raw, x_all, y_all)."""
    dim = blocks[0].shape[1]
    xs, ys = [], []
    for blk in blocks:
        if blk.shape[0] <= p:
            continue
        lag_cols = [blk[p - 1 - k : blk.shape[0] - 1 - k] for k in range(p)]
        xs.append(np.hstack(lag_cols))
        ys.append(blk[p:])
    x_all = np.vstack(xs)
    y_all = np.vstack(ys)
    xtx = x_all.T @ x_all + ridge * np.eye(dim * p)
    xty = x_all.T @ y_all
    if prior_top is not None:
        xty = xty + ridge * prior_top.T
    w_raw = np.linalg.solve(xtx, xty).T  # (dim, dim * p)
    a_raw = np.zeros((dim * p, dim * p), dtype=float)
    a_raw[:dim, :] = w_raw
    if p > 1:
        a_raw[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
    return w_raw, a_raw, x_all, y_all


def stabilize_companion(
    w_raw: np.ndarray,
    p: int,
    cap: float = 0.995,
) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Scale companion eigenvalues by g = cap / rho via A_j_new = g^j A_j, keeping unit shift block I."""
    dim = w_raw.shape[0]
    a_raw = np.zeros((dim * p, dim * p), dtype=float)
    a_raw[:dim, :] = w_raw
    if p > 1:
        a_raw[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
    rho_raw = zsm.spectral_radius(a_raw)
    if rho_raw <= cap:
        return w_raw.copy(), a_raw, rho_raw, 1.0, False

    g = float(cap) / float(rho_raw)
    w_new = np.empty_like(w_raw)
    for j in range(1, p + 1):
        w_new[:, (j - 1) * dim : j * dim] = (g**j) * w_raw[:, (j - 1) * dim : j * dim]
    a_fixed = np.zeros((dim * p, dim * p), dtype=float)
    a_fixed[:dim, :] = w_new
    if p > 1:
        a_fixed[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
    return w_new, a_fixed, rho_raw, g, True


def kalman_filter_dense(
    obs_anc: np.ndarray,
    a_comp: np.ndarray,
    q_top: np.ndarray,
    dim: int,
    n_anc: int,
    r_obs: np.ndarray,
) -> np.ndarray:
    """Reference dense matrix propagation Kalman filter for checking sparse companion consistency."""
    t_len = obs_anc.shape[0]
    state_dim = a_comp.shape[0]
    q_full = np.zeros((state_dim, state_dim), dtype=float)
    q_full[:dim, :dim] = q_top
    p_cov = solve_discrete_lyapunov(a_comp, q_full)
    p_cov = 0.5 * (p_cov + p_cov.T)
    m = np.zeros(state_dim, dtype=float)
    c_obs = np.zeros((n_anc, state_dim), dtype=float)
    c_obs[:, :n_anc] = np.eye(n_anc, dtype=float)
    eye_d = np.eye(state_dim, dtype=float)
    means = np.zeros((t_len, state_dim), dtype=float)
    for t in range(t_len):
        if t > 0:
            m = a_comp @ m
            p_cov = a_comp @ p_cov @ a_comp.T + q_full
            p_cov = 0.5 * (p_cov + p_cov.T)
        s_mat = p_cov[:n_anc, :n_anc] + r_obs
        s_mat = 0.5 * (s_mat + s_mat.T)
        k_gain = np.linalg.solve(s_mat, p_cov[:n_anc, :]).T
        innov = obs_anc[t] - m[:n_anc]
        m = m + k_gain @ innov
        ikc = eye_d - k_gain @ c_obs
        p_cov = ikc @ p_cov @ ikc.T + k_gain @ r_obs @ k_gain.T
        p_cov = 0.5 * (p_cov + p_cov.T)
        means[t] = m
    return means


def lyapunov_residual(a_eff: np.ndarray, a_for_lyap: np.ndarray, q_full: np.ndarray) -> float:
    """Relative Frobenius residual ||A_eff P_inf A_eff^T + Q - P_inf||_F / ||P_inf||_F."""
    p_inf = solve_discrete_lyapunov(a_for_lyap, q_full)
    p_inf = 0.5 * (p_inf + p_inf.T)
    res = a_eff @ p_inf @ a_eff.T + q_full - p_inf
    return float(np.linalg.norm(res, ord="fro") / (np.linalg.norm(p_inf, ord="fro") + 1e-12))


def fit_s1_with_diagnostics(
    s_xx: np.ndarray,
    s_yx: dict[int, np.ndarray],
    horizons: Sequence[int],
    init_a: np.ndarray,
    ridge: float,
    prior_a: np.ndarray | None = None,
    maxiter: int = 120,
    cap: float = 0.995,
    y_energy: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """Fit S1 via L-BFGS-B and record convergence flags, iterations, pre/post rho & losses."""
    dim = init_a.shape[0]
    loss_init, _ = zrm.s1_loss_and_grad(init_a.ravel(), dim, s_xx, s_yx, horizons, y_energy, ridge, prior_a)
    res = minimize(
        lambda x: zrm.s1_loss_and_grad(x, dim, s_xx, s_yx, horizons, y_energy, ridge, prior_a),
        init_a.ravel().copy(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(maxiter), "ftol": 1e-10, "gtol": 1e-7},
    )
    a_opt = res.x.reshape(dim, dim)
    rho_pre = zsm.spectral_radius(a_opt)
    loss_pre, _ = zrm.s1_loss_and_grad(a_opt.ravel(), dim, s_xx, s_yx, horizons, y_energy, ridge, prior_a)
    a_stab = zsm.stabilize(a_opt, cap=cap)
    rho_post = zsm.spectral_radius(a_stab)
    stabilized = bool(rho_pre > cap)
    loss_post, _ = zrm.s1_loss_and_grad(a_stab.ravel(), dim, s_xx, s_yx, horizons, y_energy, ridge, prior_a)
    diag = {
        "success": bool(res.success),
        "status": int(res.status),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "rho_pre": float(rho_pre),
        "rho_post": float(rho_post),
        "stabilized": stabilized,
        "loss_init": float(loss_init),
        "loss_pre": float(loss_pre),
        "loss_post": float(loss_post),
        "loss_delta_stab": float(loss_post - loss_pre),
    }
    return a_stab, diag


def _audit_companion_pair(
    w_raw: np.ndarray,
    x_all: np.ndarray,
    y_all: np.ndarray,
    p: int,
    cap: float,
    obs_short: np.ndarray | None,
    n_anc: int,
    r_obs: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Audit old uniform scaling vs fixed similarity scaling on one AR(p) fit."""
    dim = w_raw.shape[0]
    a_raw = np.zeros((dim * p, dim * p), dtype=float)
    a_raw[:dim, :] = w_raw
    if p > 1:
        a_raw[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
    rho_raw = zsm.spectral_radius(a_raw)

    # Old broken stabilization: scales entire matrix by g (including I shift block)
    a_old_dense = zsm.stabilize(a_raw, cap=cap)
    w_old = a_old_dense[:dim, :]
    a_old_eff = np.zeros_like(a_old_dense)
    a_old_eff[:dim, :] = w_old
    if p > 1:
        a_old_eff[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
    rho_old_eff = zsm.spectral_radius(a_old_eff)
    q_old = zsm.reg_cov(y_all - x_all @ w_old.T, shrink=0.5, ridge=1e-4)

    # Fixed similarity-preserving stabilization
    w_fix, a_fix, _, g_fix, triggered = stabilize_companion(w_raw, p=p, cap=cap)
    rho_fix = zsm.spectral_radius(a_fix)
    q_fix = zsm.reg_cov(y_all - x_all @ w_fix.T, shrink=0.5, ridge=1e-4)

    info: dict = {
        "triggered": triggered,
        "rho_raw": float(rho_raw),
        "g_scale": float(g_fix),
        "rho_old_dense": float(zsm.spectral_radius(a_old_dense)),
        "rho_old_eff": float(rho_old_eff),
        "rho_fixed": float(rho_fix),
        "old_dense_vs_sparse_filter_diff": None,
        "fixed_dense_vs_sparse_filter_diff": None,
        "old_lyap_res": None,
        "fixed_lyap_res": None,
    }
    if obs_short is not None and triggered:
        q_full_old = np.zeros((dim * p, dim * p), dtype=float)
        q_full_old[:dim, :dim] = q_old
        q_full_fix = np.zeros((dim * p, dim * p), dtype=float)
        q_full_fix[:dim, :dim] = q_fix

        m_old_sp = zrm.kalman_filter_arp(obs_short, a_old_dense, q_old, dim, n_anc, r_obs)
        m_old_dn = kalman_filter_dense(obs_short, a_old_dense, q_old, dim, n_anc, r_obs)
        m_fix_sp = zrm.kalman_filter_arp(obs_short, a_fix, q_fix, dim, n_anc, r_obs)
        m_fix_dn = kalman_filter_dense(obs_short, a_fix, q_fix, dim, n_anc, r_obs)

        info["old_dense_vs_sparse_filter_diff"] = float(np.max(np.abs(m_old_sp - m_old_dn)))
        info["fixed_dense_vs_sparse_filter_diff"] = float(np.max(np.abs(m_fix_sp - m_fix_dn)))
        info["old_lyap_res"] = lyapunov_residual(a_old_eff, a_old_dense, q_full_old)
        info["fixed_lyap_res"] = lyapunov_residual(a_fix, a_fix, q_full_fix)
    return info, a_fix, q_fix


def _select_arp_fixed_and_audit(
    st_pre: np.ndarray,
    w_pop: np.ndarray,
    p: int,
    n_anc: int,
    eval_horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int,
) -> tuple[str | float, np.ndarray, np.ndarray, list[dict]]:
    h_max = max(eval_horizons)
    dim = st_pre.shape[1]
    n_held = dim - n_anc
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)
    r_obs = 1e-4 * np.eye(n_anc)
    c_held = np.zeros((n_held, dim * p), dtype=float)
    c_held[:, n_anc:dim] = np.eye(n_held)

    cv_events: list[dict] = []
    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            z_tr = st_pre[: int(tr_idx[-1]) + h_max + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            if cand == "inf":
                a_c = np.zeros((dim * p, dim * p), dtype=float)
                a_c[:dim, :] = w_pop
                if p > 1:
                    a_c[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
                xs_tr = np.hstack([zc_tr[p - 1 - k : len(zc_tr) - 1 - k] for k in range(p)])
                q_c = zsm.reg_cov(zc_tr[p:] - xs_tr @ a_c[:dim, :].T, shrink=0.5, ridge=1e-4)
            else:
                w_raw_cv, a_raw_cv, x_cv, y_cv = build_raw_arp([zc_tr], p=p, ridge=float(cand), prior_top=w_pop)
                rho_raw = zsm.spectral_radius(a_raw_cv)
                w_c, a_c, _, g_c, trig = stabilize_companion(w_raw_cv, p=p, cap=cap)
                q_c = zsm.reg_cov(y_cv - x_cv @ w_c.T, shrink=0.5, ridge=1e-4)
                cv_events.append({"triggered": trig, "rho_raw": float(rho_raw), "g": float(g_c)})
            m_tr = zrm.kalman_filter_arp(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], a_c, q_c, dim, n_anc, r_obs)
            curr = m_tr[va_idx]
            for step in range(1, h_max + 1):
                curr = curr @ a_c.T
                if step in eval_horizons:
                    pred = mu_tr[n_anc:] + curr @ c_held.T
                    sse += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    if best_cand == "inf":
        a_b = np.zeros((dim * p, dim * p), dtype=float)
        a_b[:dim, :] = w_pop
        if p > 1:
            a_b[dim:, :-dim] = np.eye(dim * (p - 1), dtype=float)
        xs_b = np.hstack([zc_b[p - 1 - k : len(zc_b) - 1 - k] for k in range(p)])
        q_b = zsm.reg_cov(zc_b[p:] - xs_b @ a_b[:dim, :].T, shrink=0.5, ridge=1e-4)
        return best_cand, a_b, q_b, cv_events

    w_raw_f, _, x_f, y_f = build_raw_arp([zc_b], p=p, ridge=float(best_cand), prior_top=w_pop)
    w_f, a_f, _, _, _ = stabilize_companion(w_raw_f, p=p, cap=cap)
    q_f = zsm.reg_cov(y_f - x_f @ w_f.T, shrink=0.5, ridge=1e-4)
    return best_cand, a_f, q_f, cv_events


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    adapt_archive: dict,
    realization_archive: dict,
    admission: dict | None = None,
) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    n_folds = int(model["cv"]["n_folds"])
    cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["cv"]["candidates"]]
    s1_cfg = model["s1_multi_horizon"]
    s1_horizons = [int(v) for v in s1_cfg["train_horizons_s"]]
    s1_maxiter = int(s1_cfg["maxiter"])
    s2_lags = [int(v) for v in model["s2_lags"]]
    stride = int(clock["origin_stride_s"])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])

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

    r_obs_57 = obs_noise * np.eye(n_anc)
    adapt_rows = adapt_archive["analysis"]["rows"]
    real_rows = realization_archive["analysis"]["rows"]
    old_cv_choices = realization_archive["analysis"]["cv_choices"]

    pop_audit_events: list[dict] = []
    final_audit_events: list[dict] = []
    cv_audit_events: list[dict] = []
    s1_pop_diags: list[dict] = []
    s1_adapt_diags: list[dict] = []
    rows_fixed: dict[str, dict] = {}

    for name in fish:
        donors = [d for d in fish if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        # S1 population audit
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, d_pop = fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=s1_maxiter, cap=cap, y_energy=y_e_pop
        )
        s1_pop_diags.append({"fish": name, **d_pop})

        # Audit population AR(p) fits and get fixed pop companion
        s2_pop_fixed: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for p in s2_lags:
            w_raw_p, _, x_p, y_p = build_raw_arp(donor_blks, p=p, ridge=pop_ridge, prior_top=None)
            obs_short = (st[:180, :n_anc] - st[:60, :n_anc].mean(axis=0))
            p_info, a_fix_p, q_fix_p = _audit_companion_pair(w_raw_p, x_p, y_p, p, cap, obs_short, n_anc, r_obs_57)
            pop_audit_events.append({"fish": name, "p": p, **p_info})
            s2_pop_fixed[p] = (a_fix_p[:n_tot, :], a_fix_p, q_fix_p)

        rows_fixed[name] = {}
        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]
            obs_short = obs_anc_all[:180]

            # Audit S1 final fit at archived CV lambda
            s1_cand_str = old_cv_choices[name][str(b)]["s1_adapt"]
            s1_cand = "inf" if s1_cand_str == "inf" else float(s1_cand_str)
            if s1_cand == "inf":
                s1_adapt_diags.append({"fish": name, "budget": b, "cand": "inf", "success": True, "status": 0, "nit": 0, "rho_pre": float(zsm.spectral_radius(a_s1_pop)), "rho_post": float(zsm.spectral_radius(a_s1_pop)), "stabilized": False, "loss_delta_stab": 0.0})
            else:
                s_xx_b, s_yx_b, y_e_b = zrm.sufficient_stats_multihorizon([zc_pre], s1_horizons)
                _, d_ad = fit_s1_with_diagnostics(
                    s_xx_b, s_yx_b, s1_horizons, a_s1_pop, float(s1_cand), prior_a=a_s1_pop, maxiter=s1_maxiter, cap=cap, y_energy=y_e_b
                )
                s1_adapt_diags.append({"fish": name, "budget": b, "cand": s1_cand_str, **d_ad})

            # Audit old AR(p) final fits & re-evaluate fixed AR(p)
            for p in s2_lags:
                w_pop_p, a_pop_fix, q_pop_fix = s2_pop_fixed[p]
                c_held_p = np.zeros((n_held, n_tot * p), dtype=float)
                c_held_p[:, n_anc:n_tot] = np.eye(n_held)

                # Audit archived CV final fit under old stabilizer
                old_cand_str = old_cv_choices[name][str(b)]["s2_arp"][f"p{p}"]
                if old_cand_str == "inf":
                    final_audit_events.append({
                        "fish": name, "budget": b, "p": p, "cand": "inf",
                        "triggered": False, "rho_raw": float(zsm.spectral_radius(a_pop_fix)),
                        "g_scale": 1.0, "rho_old_dense": float(zsm.spectral_radius(a_pop_fix)),
                        "rho_old_eff": float(zsm.spectral_radius(a_pop_fix)), "rho_fixed": float(zsm.spectral_radius(a_pop_fix)),
                        "old_dense_vs_sparse_filter_diff": None, "fixed_dense_vs_sparse_filter_diff": None,
                        "old_lyap_res": None, "fixed_lyap_res": None,
                    })
                else:
                    w_raw_f, _, x_f, y_f = build_raw_arp([zc_pre], p=p, ridge=float(old_cand_str), prior_top=w_pop_p)
                    f_info, _, _ = _audit_companion_pair(w_raw_f, x_f, y_f, p, cap, obs_short, n_anc, r_obs_57)
                    final_audit_events.append({"fish": name, "budget": b, "p": p, "cand": old_cand_str, **f_info})

                # Re-run purged 4-fold CV & evaluation strictly with fixed similarity stabilizer
                sel_fix, a_adapt_fix, q_loc_fix, cv_evs = _select_arp_fixed_and_audit(
                    st_pre, w_pop_p, p, n_anc, h_list, cands, cap, n_folds
                )
                for ev in cv_evs:
                    cv_audit_events.append({"fish": name, "budget": b, "p": p, **ev})
                q_mix_fix = 0.5 * (q_loc_fix + q_pop_fix)

                for arm_name, a_p, q_p in (
                    (f"s2_p{p}_pop_fixed_b{b}", a_pop_fix, q_pop_fix),
                    (f"s2_p{p}_adapt_fixed_b{b}", a_adapt_fix, q_mix_fix),
                ):
                    m_p = zrm.kalman_filter_arp(obs_anc_all, a_p, q_p, n_tot, n_anc, r_obs_57)
                    rows_fixed[name][arm_name] = zrm._eval_kalman_rollout(
                        st, mu_b, n_anc, m_p, a_p, c_held_p, h_list, spon_iv, tran_iv, stride
                    )

    def _agg_events(events: list[dict], by_p: bool = False) -> dict:
        if not by_p:
            trigs = [e for e in events if e["triggered"]]
            return {
                "total_fits": len(events),
                "triggered_count": len(trigs),
                "trigger_rate": float(len(trigs) / max(len(events), 1)),
                "min_g_scale": float(min((e.get("g_scale", e.get("g")) for e in trigs), default=1.0)),
                "max_rho_raw": float(max((e["rho_raw"] for e in events), default=0.0)),
                "max_rho_old_eff": float(max((e.get("rho_old_eff", e["rho_raw"]) for e in events), default=0.0)),
                "max_rho_fixed": float(max((e.get("rho_fixed", cap) for e in trigs), default=0.0)),
                "max_old_dense_vs_sparse_diff": float(max((e["old_dense_vs_sparse_filter_diff"] for e in trigs if e.get("old_dense_vs_sparse_filter_diff") is not None), default=0.0)),
                "max_fixed_dense_vs_sparse_diff": float(max((e["fixed_dense_vs_sparse_filter_diff"] for e in trigs if e.get("fixed_dense_vs_sparse_filter_diff") is not None), default=0.0)),
                "max_old_lyap_res": float(max((e["old_lyap_res"] for e in trigs if e.get("old_lyap_res") is not None), default=0.0)),
                "max_fixed_lyap_res": float(max((e["fixed_lyap_res"] for e in trigs if e.get("fixed_lyap_res") is not None), default=0.0)),
            }
        return {str(p): _agg_events([e for e in events if e["p"] == p], by_p=False) for p in s2_lags}

    # Summarize fixed AR(p) vs archived AR(p) and archived hier_cv
    summary_comparison: dict[str, dict] = {}
    for b in budgets:
        for p in s2_lags:
            for variant in ("pop", "adapt"):
                old_arm = f"s2_p{p}_{variant}_b{b}"
                fix_arm = f"s2_p{p}_{variant}_fixed_b{b}"
                summary_comparison[fix_arm] = {}
                for cond in ("spontaneous", "transferred"):
                    for h in h_list:
                        key = f"{cond}_h{h}"
                        old_vals = np.array([float(real_rows[f]["forecast"][old_arm][key]) for f in fish])
                        fix_vals = np.array([float(rows_fixed[f][fix_arm][key]) for f in fish])
                        hier_vals = np.array([float(adapt_rows[f]["conditions"][cond]["horizons"][str(h)]["arms"][f"hier_cv_b{b}"]["mean_rmse"]) for f in fish])
                        summary_comparison[fix_arm][key] = {
                            "old_mean_rmse": float(old_vals.mean()),
                            "fixed_mean_rmse": float(fix_vals.mean()),
                            "mean_diff_fixed_minus_old": float((fix_vals - old_vals).mean()),
                            "max_abs_fish_diff": float(np.max(np.abs(fix_vals - old_vals))),
                            "hier_cv_mean_rmse": float(hier_vals.mean()),
                        }

    s1_summary = {
        "pop_total": len(s1_pop_diags),
        "pop_success_count": sum(1 for d in s1_pop_diags if d["success"]),
        "pop_stabilized_count": sum(1 for d in s1_pop_diags if d["stabilized"]),
        "pop_max_rho_pre": float(max(d["rho_pre"] for d in s1_pop_diags)),
        "pop_mean_nit": float(np.mean([d["nit"] for d in s1_pop_diags])),
        "adapt_total": len(s1_adapt_diags),
        "adapt_success_count": sum(1 for d in s1_adapt_diags if d["success"]),
        "adapt_stabilized_count": sum(1 for d in s1_adapt_diags if d["stabilized"]),
        "adapt_max_rho_pre": float(max(d["rho_pre"] for d in s1_adapt_diags)),
        "adapt_max_abs_loss_delta_stab": float(max(abs(d["loss_delta_stab"]) for d in s1_adapt_diags)),
        "adapt_mean_nit": float(np.mean([d["nit"] for d in s1_adapt_diags if d["nit"] > 0] or [0.0])),
    }

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows_fixed) == len(fish),
        },
        "admission": admission or {},
        "stabilization_audit": {
            "population_fits": _agg_events(pop_audit_events, by_p=True),
            "cv_inner_fits": _agg_events(cv_audit_events, by_p=True),
            "final_adapted_fits": _agg_events(final_audit_events, by_p=True),
        },
        "s1_lbfgs_audit": {
            "summary": s1_summary,
            "pop_details": s1_pop_diags,
            "adapt_details": s1_adapt_diags,
        },
        "summary_comparison": summary_comparison,
        "rows_fixed": rows_fixed,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261224)
    dim, n_anc, p = 8, 5, 3
    w_raw = 0.35 * rng.normal(size=(dim, dim * p))
    a_raw = np.zeros((dim * p, dim * p))
    a_raw[:dim, :] = w_raw
    a_raw[dim:, :-dim] = np.eye(dim * (p - 1))
    rho_raw = zsm.spectral_radius(a_raw)
    w_fix, a_fix, _, g, triggered = stabilize_companion(w_raw, p=p, cap=0.995)
    q_top = 0.05 * np.eye(dim)
    q_full = np.zeros((dim * p, dim * p))
    q_full[:dim, :dim] = q_top
    obs = rng.normal(size=(30, n_anc))
    r_obs = 1e-4 * np.eye(n_anc)
    m_sp = zrm.kalman_filter_arp(obs, a_fix, q_top, dim, n_anc, r_obs)
    m_dn = kalman_filter_dense(obs, a_fix, q_top, dim, n_anc, r_obs)
    lyap_res = lyapunov_residual(a_fix, a_fix, q_full)
    return {
        "rho_raw": float(rho_raw),
        "triggered": bool(triggered),
        "g": float(g),
        "rho_fixed": float(zsm.spectral_radius(a_fix)),
        "fixed_dense_vs_sparse_diff": float(np.max(np.abs(m_sp - m_dn))),
        "fixed_lyap_res": float(lyap_res),
    }

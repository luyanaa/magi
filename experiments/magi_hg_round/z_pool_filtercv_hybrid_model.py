"""Sealed Z-Pool-FilterCV and MAGI-Hybrid model & interface diagnostics."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import z_pool_adapt_model as zpa
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


def _fit_direct_h15_mat(
    blocks: Sequence[np.ndarray], n_anc: int, h: int, ridge: float, prior_m: np.ndarray | None = None
) -> np.ndarray:
    """Fit centered 38-anchor -> 19-heldout ridge map at single horizon h."""
    xs = [blk[: blk.shape[0] - h, :n_anc] for blk in blocks if blk.shape[0] > h]
    ys = [blk[h:, n_anc:] for blk in blocks if blk.shape[0] > h]
    x_all = np.vstack(xs)
    y_all = np.vstack(ys)
    sys_reg = x_all.T @ x_all + ridge * np.eye(n_anc)
    rhs = x_all.T @ y_all
    if prior_m is not None:
        rhs = rhs + ridge * prior_m.T
    return np.linalg.solve(sys_reg, rhs).T  # (n_held, n_anc)


def _select_direct_h15_cv(
    st_pre: np.ndarray, m_pop_15: np.ndarray, n_anc: int, h: int, candidates: Sequence[str | float], n_folds: int
) -> np.ndarray:
    """Purged 4-fold CV ridge selection for single-horizon h=15 direct predictor."""
    folds = zpa.purged_cv_folds(len(st_pre) - h, h, n_folds=n_folds)
    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            z_tr = st_pre[: int(tr_idx[-1]) + h + 1]
            mu_tr = z_tr.mean(axis=0)
            m_c = m_pop_15 if cand == "inf" else _fit_direct_h15_mat([z_tr - mu_tr], n_anc, h, float(cand), m_pop_15)
            pred = mu_tr[n_anc:] + (st_pre[va_idx, :n_anc] - mu_tr[:n_anc]) @ m_c.T
            sse += float(np.sum(np.square(pred - st_pre[va_idx + h, n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand
    if best_cand == "inf":
        return m_pop_15.copy()
    return _fit_direct_h15_mat([st_pre - st_pre.mean(axis=0)], n_anc, h, float(best_cand), m_pop_15)


def _stationary_obs_cov(a: np.ndarray, q: np.ndarray, c_h: np.ndarray, r_h: np.ndarray) -> np.ndarray:
    p_inf = solve_discrete_lyapunov(a, q)
    p_inf = 0.5 * (p_inf + p_inf.T)
    cov = c_h @ p_inf @ c_h.T + r_h
    return 0.5 * (cov + cov.T)


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    return corr


def interface_cov_metrics(
    a: np.ndarray, q_filter: np.ndarray, q_gen: np.ndarray, c_h: np.ndarray, r_h: np.ndarray
) -> tuple[float, float]:
    """Return stationary_cov_rel_frob and upper-triangle correlation cosine similarity."""
    cov_f = _stationary_obs_cov(a, q_filter, c_h, r_h)
    cov_g = _stationary_obs_cov(a, q_gen, c_h, r_h)
    diff_frob = float(np.linalg.norm(cov_f - cov_g, ord="fro"))
    denom = float(np.linalg.norm(cov_g, ord="fro")) + 1e-12
    rel_frob = diff_frob / denom

    corr_f = _cov_to_corr(cov_f)
    corr_g = _cov_to_corr(cov_g)
    iu = np.triu_indices(cov_g.shape[0], k=1)
    v_f, v_g = corr_f[iu], corr_g[iu]
    norm_prod = max(float(np.linalg.norm(v_f) * np.linalg.norm(v_g)), 1e-12)
    cos_sim = float(np.dot(v_f, v_g) / norm_prod)
    return rel_frob, cos_sim


def filter_initialized_generation(
    a: np.ndarray,
    q_gen: np.ndarray,
    c_h: np.ndarray,
    r_h: np.ndarray,
    mu_h: np.ndarray,
    m_init: np.ndarray,
    p_init: np.ndarray,
    n_rollouts: int,
    length_s: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Simulate (A, Q_gen) trajectories seeded from filter posterior N(m_init, P_init)."""
    d = a.shape[0]
    p_obs = c_h.shape[0]
    eig_p, vec_p = np.linalg.eigh(0.5 * (p_init + p_init.T))
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]
    eig_q, vec_q = np.linalg.eigh(0.5 * (q_gen + q_gen.T))
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]
    eig_r, vec_r = np.linalg.eigh(0.5 * (r_h + r_h.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    sims = np.empty((n_rollouts, length_s, p_obs), dtype=np.float64)
    centered_sims = np.empty((n_rollouts, length_s, p_obs), dtype=np.float64)
    for k in range(n_rollouts):
        z = m_init + chol_p @ rng.standard_normal(d)
        for t in range(length_s):
            obs_c = c_h @ z + chol_r @ rng.standard_normal(p_obs)
            centered_sims[k, t] = obs_c
            sims[k, t] = mu_h + obs_c
            z = a @ z + chol_q @ rng.standard_normal(d)
    early_var = float(np.mean(np.square(centered_sims[:, :15, :])))
    late_var = float(np.mean(np.square(centered_sims[:, -15:, :]))) + 1e-12
    return sims, early_var / late_var


def _make_fold_blackout_mask(n_steps: int, va_idx: np.ndarray, window_s: int = 10) -> np.ndarray:
    """Create causal anchor blackout preceding and covering start of validation block."""
    mask = np.zeros(n_steps, dtype=bool)
    v0 = int(va_idx[0])
    start = max(1, v0 - int(window_s) + 3)
    stop = min(n_steps, max(start + 1, v0 + min(3, max(1, len(va_idx) // 3))))
    mask[start:stop] = True
    return mask


def select_57d_regime_cv(
    regime: str,
    st_pre: np.ndarray,
    a_pop: np.ndarray,
    q_pop: np.ndarray,
    n_anc: int,
    horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int,
    q_shrink: float,
    q_ridge: float,
    obs_noise: float,
    blackout_win_s: int = 10,
) -> tuple[str | float, np.ndarray]:
    """Select regularization for 57-D SSM under full_state_cv, filtering_cv, or blackout_cv."""
    h_max = max(int(h) for h in horizons)
    h_set = set(int(h) for h in horizons)
    n_held = st_pre.shape[1] - n_anc
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    r_obs = obs_noise * np.eye(n_anc)
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)

    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            tr_end = int(tr_idx[-1]) + h_max
            z_tr = st_pre[: tr_end + 1]
            mu_tr = z_tr.mean(axis=0)
            x_tr, y_tr = z_tr[:-1] - mu_tr, z_tr[1:] - mu_tr
            if cand == "inf":
                a_c = a_pop.copy()
            else:
                a_c = zsm.stabilize(zsm.adapt_var1_col(a_pop, x_tr, y_tr, float(cand)), cap)
            if regime == "full_state_cv":
                curr = st_pre[va_idx] - mu_tr
            else:
                q_loc = zsm.reg_cov(y_tr - x_tr @ a_c.T, shrink=q_shrink, ridge=q_ridge)
                q_c = 0.5 * (q_loc + q_pop)
                obs_anc = st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc]
                blk_mask = None
                if regime == "blackout_cv":
                    blk_mask = _make_fold_blackout_mask(len(obs_anc), va_idx, window_s=blackout_win_s)
                m_f, _ = zsm.kalman_filter(obs_anc, a_c, q_c, c_obs, r_obs, blackout_mask=blk_mask)
                curr = m_f[va_idx]
            at = a_c.T
            for step in range(1, h_max + 1):
                curr = curr @ at
                if step in h_set:
                    pred = mu_tr[n_anc:] + curr[:, n_anc:]
                    sse += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    a_fin = a_pop.copy() if best_cand == "inf" else zsm.stabilize(zsm.adapt_var1_col(a_pop, zc_b[:-1], zc_b[1:], float(best_cand)), cap)
    return best_cand, a_fin


def select_lat16_regime_cv(
    regime: str,
    st_pre: np.ndarray,
    h_pop: np.ndarray,
    a_pop: np.ndarray,
    q_pop: np.ndarray,
    r_full: np.ndarray,
    n_anc: int,
    horizons: Sequence[int],
    dyn_cands: Sequence[str | float],
    ro_cands: Sequence[str | float],
    cap: float,
    n_folds: int,
    q_shrink: float,
    q_ridge: float,
    blackout_win_s: int = 10,
) -> tuple[str | float, str | float, np.ndarray, np.ndarray]:
    """Select 16-D readout and dynamics under full_state_cv, filtering_cv, or blackout_cv."""
    h_max = max(int(h) for h in horizons)
    h_set = set(int(h) for h in horizons)
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)
    r_anc = r_full[:n_anc, :n_anc]

    # Step 1: Select readout C_adapt (note: filtering/blackout regimes reconstruct heldout from causal anchor filter!)
    best_ro, best_ro_sse = ro_cands[0], float("inf")
    for rc in ro_cands:
        sse = 0.0
        for tr_idx, va_idx in folds:
            tr_end = int(tr_idx[-1]) + h_max
            z_tr = st_pre[: tr_end + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            u_tr = zc_tr @ h_pop
            h_c = h_pop.copy() if rc == "inf" else zsm.adapt_readout_col(h_pop, u_tr, zc_tr, float(rc))
            if regime == "full_state_cv":
                u_va = (st_pre[va_idx] - mu_tr) @ h_pop
            else:
                obs_anc = st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc]
                blk_mask = None
                if regime == "blackout_cv":
                    blk_mask = _make_fold_blackout_mask(len(obs_anc), va_idx, window_s=blackout_win_s)
                m_f, _ = zsm.kalman_filter(obs_anc, a_pop, q_pop, h_c[:n_anc], r_anc, blackout_mask=blk_mask)
                u_va = m_f[va_idx]
            pred_held = mu_tr[n_anc:] + u_va @ h_c[n_anc:].T
            sse += float(np.sum(np.square(pred_held - st_pre[va_idx, n_anc:])))
        if sse < best_ro_sse:
            best_ro_sse, best_ro = sse, rc

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    h_fin = h_pop.copy() if best_ro == "inf" else zsm.adapt_readout_col(h_pop, zc_b @ h_pop, zc_b, float(best_ro))

    # Step 2: Select dynamics A_16 under the exact same CV regime
    best_dyn, best_dyn_sse = dyn_cands[0], float("inf")
    for dc in dyn_cands:
        sse = 0.0
        for tr_idx, va_idx in folds:
            tr_end = int(tr_idx[-1]) + h_max
            z_tr = st_pre[: tr_end + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            u_tr = zc_tr @ h_pop
            if dc == "inf":
                a_c = a_pop.copy()
            else:
                a_c = zsm.stabilize(zsm.adapt_var1_col(a_pop, u_tr[:-1], u_tr[1:], float(dc)), cap)
            if regime == "full_state_cv":
                curr = (st_pre[va_idx] - mu_tr) @ h_pop
            else:
                q_loc = zsm.reg_cov(u_tr[1:] - u_tr[:-1] @ a_c.T, shrink=q_shrink, ridge=q_ridge)
                q_c = 0.5 * (q_loc + q_pop)
                obs_anc = st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc]
                blk_mask = None
                if regime == "blackout_cv":
                    blk_mask = _make_fold_blackout_mask(len(obs_anc), va_idx, window_s=blackout_win_s)
                m_f, _ = zsm.kalman_filter(obs_anc, a_c, q_c, h_fin[:n_anc], r_anc, blackout_mask=blk_mask)
                curr = m_f[va_idx]
            at = a_c.T
            for step in range(1, h_max + 1):
                curr = curr @ at
                if step in h_set:
                    pred = mu_tr[n_anc:] + curr @ h_fin[n_anc:].T
                    sse += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
        if sse < best_dyn_sse:
            best_dyn_sse, best_dyn = sse, dc

    u_b = zc_b @ h_pop
    a_fin = a_pop.copy() if best_dyn == "inf" else zsm.stabilize(zsm.adapt_var1_col(a_pop, u_b[:-1], u_b[1:], float(best_dyn)), cap)
    return best_ro, best_dyn, h_fin, a_fin


def _eval_sync_forecast_bundle(
    st: np.ndarray,
    mu_b: np.ndarray,
    obs_anc_all: np.ndarray,
    blackout_mask: np.ndarray,
    n_anc: int,
    a_mat: np.ndarray,
    q_filter: np.ndarray,
    c_o: np.ndarray,
    r_o: np.ndarray,
    c_h: np.ndarray,
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    h_prim: int,
    stride: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run continuous & blackout causal filters and return all 7 required FilterCV metrics."""
    m_cont, p_cont = zsm.kalman_filter(obs_anc_all, a_mat, q_filter, c_o, r_o, blackout_mask=None)
    m_gap, _ = zsm.kalman_filter(obs_anc_all, a_mat, q_filter, c_o, r_o, blackout_mask=blackout_mask)

    orig_sp = zps.origins(spon_iv, st.shape[0], h_prim, stride)
    orig_tr = zps.origins(tran_iv, st.shape[0], h_prim, stride)
    pred_sp = zsm.forecast_rollout(m_cont, a_mat, c_h, mu_b[n_anc:], orig_sp, [h_prim])[h_prim]
    pred_tr = zsm.forecast_rollout(m_cont, a_mat, c_h, mu_b[n_anc:], orig_tr, [h_prim])[h_prim]
    _, sp_rmse = zps.score_prediction(pred_sp, st[orig_sp + h_prim, n_anc:])
    _, tr_rmse = zps.score_prediction(pred_tr, st[orig_tr + h_prim, n_anc:])

    real_spon = st[spon_iv[0] : spon_iv[1], n_anc:]
    recon_spon = mu_b[n_anc:] + m_cont[spon_iv[0] : spon_iv[1]] @ c_h.T
    _, online_recon = zps.score_prediction(recon_spon, real_spon)

    true_eval = st[eval_iv[0] : eval_iv[1], n_anc:]
    cont_pred = mu_b[n_anc:] + m_cont[eval_iv[0] : eval_iv[1]] @ c_h.T
    gap_pred = mu_b[n_anc:] + m_gap[eval_iv[0] : eval_iv[1]] @ c_h.T
    _, cont_rmse = zps.score_prediction(cont_pred, true_eval)
    _, post_rmse = zps.score_prediction(gap_pred, true_eval)
    d_sync = np.sqrt(np.mean(np.square(gap_pred - cont_pred), axis=1))
    j_sync = float(np.sum(np.square(d_sync)))

    metrics = {
        "spontaneous_h15": sp_rmse,
        "transferred_h15": tr_rmse,
        "online_recon_rmse": online_recon,
        "cont_eval_rmse": cont_rmse,
        "post_gap_rmse": post_rmse,
        "delta_gap_rmse": float(post_rmse - cont_rmse),
        "j_sync": j_sync,
    }
    return metrics, m_cont, p_cont


def _pair_rel_metric(rows: dict, section: str, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f][section][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f][section][ref][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = lower_better and ("joint_nll" not in key) and ("delta_gap" not in key) and np.all(np.abs(vals_r) > 1e-12) and np.all(vals_r > 0.0)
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


def run_analysis(records: dict, panel: dict, protocol: dict, adapt_archive: dict, admission: dict | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    fish = list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    h_prim = int(clock["primary_horizon_s"])
    budgets = [int(v) for v in clock["local_budgets_s"]]
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    cap = float(model["spectral_radius_cap"])
    pop_ridge = float(model["pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    cv_cfg = model["cv"]
    n_folds = int(cv_cfg["n_folds"])
    cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in cv_cfg["candidates"]]
    blk_win = int(cv_cfg["blackout_cv_window_s"])
    regimes = [str(r) for r in cv_cfg["regimes"]]
    lat_dim = int(model["latent"]["dim"])
    ro_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in model["latent"]["readout_candidates"]]
    stride = int(clock["origin_stride_s"])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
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

    blackout_mask = np.zeros(780, dtype=bool)
    blackout_mask[gap_iv[0] : gap_iv[1]] = True

    adapt_rows = adapt_archive["analysis"]["rows"]
    rows: dict[str, dict] = {}
    cv_choices: dict[str, dict] = {}
    all_rho_ok = True

    for f_idx, name in enumerate(fish):
        donors = [d for d in fish if d != name]
        st = full_states[name]

        # 57-D & 16-D population priors
        a_pop_57 = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        q_pop_57 = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_pop_57.T for d in donors]), q_shrink, q_ridge)

        h_pop_16 = zsm.fit_latent_basis([donor_centered[d] for d in donors], lat_dim)
        lat_pairs = [(donor_centered[d][:-1] @ h_pop_16, donor_centered[d][1:] @ h_pop_16) for d in donors]
        lat_res_obs = [donor_centered[d] - (donor_centered[d] @ h_pop_16) @ h_pop_16.T for d in donors]
        a_pop_16 = zsm.stabilize(zsm.fit_var1_col(lat_pairs, pop_ridge), cap)
        r_full_16 = np.diag(np.var(np.vstack(lat_res_obs), axis=0) + q_ridge)
        q_pop_16 = zsm.reg_cov(np.vstack([y - x @ a_pop_16.T for x, y in lat_pairs]), q_shrink, q_ridge)

        # Direct anchor->heldout population regression for handoff tests (h=15)
        m_pop_15 = _fit_direct_h15_mat([donor_centered[d] for d in donors], n_anc, h_prim, pop_ridge)

        rows[name] = {"filtercv": {}, "hybrid": {}}
        cv_choices[name] = {}
        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]

        for b in budgets:
            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]
            u_pre = zc_pre @ h_pop_16

            cv_choices[name][str(b)] = {}
            fit_57: dict[str, np.ndarray] = {}
            fit_16: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            # --- Part A: FilterCV across three regimes ---
            for reg in regimes:
                sel57, a57 = select_57d_regime_cv(
                    reg, st_pre, a_pop_57, q_pop_57, n_anc, h_list, cands, cap, n_folds, q_shrink, q_ridge, obs_noise, blk_win
                )
                q57_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a57.T, q_shrink, q_ridge)
                q57_mix = 0.5 * (q57_loc + q_pop_57)
                all_rho_ok &= (zsm.spectral_radius(a57) <= cap + 1e-9)
                met57, _, _ = _eval_sync_forecast_bundle(
                    st, mu_b, obs_anc_all, blackout_mask, n_anc, a57, q57_mix, c_obs_57, r_obs_57, c_held_57, spon_iv, tran_iv, eval_iv, h_prim, stride
                )
                rows[name]["filtercv"][f"d57_{reg}_b{b}"] = met57
                fit_57[reg] = a57

                sel_ro, sel_dyn, h16, a16 = select_lat16_regime_cv(
                    reg, st_pre, h_pop_16, a_pop_16, q_pop_16, r_full_16, n_anc, h_list, cands, ro_cands, cap, n_folds, q_shrink, q_ridge, blk_win
                )
                q16_loc = zsm.reg_cov(u_pre[1:] - u_pre[:-1] @ a16.T, q_shrink, q_ridge)
                q16_mix = 0.5 * (q16_loc + q_pop_16)
                all_rho_ok &= (zsm.spectral_radius(a16) <= cap + 1e-9)
                met16, _, _ = _eval_sync_forecast_bundle(
                    st,
                    mu_b,
                    obs_anc_all,
                    blackout_mask,
                    n_anc,
                    a16,
                    q16_mix,
                    h16[:n_anc],
                    r_full_16[:n_anc, :n_anc],
                    h16[n_anc:],
                    spon_iv,
                    tran_iv,
                    eval_iv,
                    h_prim,
                    stride,
                )
                rows[name]["filtercv"][f"lat16_{reg}_b{b}"] = met16
                fit_16[reg] = (h16, a16)

                cv_choices[name][str(b)][reg] = {
                    "d57": zsm._cand_key(sel57),
                    "lat16_readout": zsm._cand_key(sel_ro),
                    "lat16_dyn": zsm._cand_key(sel_dyn),
                }

            # --- Part B: MAGI-Hybrid (using causal filtering_cv selected A/H) ---
            a57_f = fit_57["filtering_cv"]
            q57_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a57_f.T, q_shrink, q_ridge)
            q57_mix = 0.5 * (q57_loc + q_pop_57)

            h16_f, a16_f = fit_16["filtering_cv"]
            q16_loc = zsm.reg_cov(u_pre[1:] - u_pre[:-1] @ a16_f.T, q_shrink, q_ridge)
            q16_mix = 0.5 * (q16_loc + q_pop_16)

            # Direct multi-horizon predictor M_15 adapted inside [0, b) for handoff tests
            m_dir_15 = _select_direct_h15_cv(st_pre, m_pop_15, n_anc, h_prim, cands, n_folds)
            orig_sp = zps.origins(spon_iv, st.shape[0], h_prim, stride)
            pred_raw_sp = mu_b[n_anc:] + (st[orig_sp, :n_anc] - mu_b[:n_anc]) @ m_dir_15.T
            _, handoff_raw_rmse = zps.score_prediction(pred_raw_sp, st[orig_sp + h_prim, n_anc:])

            hyb_specs = [
                (f"d57_unified_qlocal_b{b}", a57_f, q57_loc, q57_loc, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"d57_unified_qmix_b{b}", a57_f, q57_mix, q57_mix, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"d57_hybrid_split_q_b{b}", a57_f, q57_mix, q57_loc, c_obs_57, r_obs_57, c_held_57, r_held_57),
                (f"lat16_unified_qlocal_b{b}", a16_f, q16_loc, q16_loc, h16_f[:n_anc], r_full_16[:n_anc, :n_anc], h16_f[n_anc:], r_full_16[n_anc:, n_anc:]),
                (f"lat16_unified_qmix_b{b}", a16_f, q16_mix, q16_mix, h16_f[:n_anc], r_full_16[:n_anc, :n_anc], h16_f[n_anc:], r_full_16[n_anc:, n_anc:]),
                (f"lat16_hybrid_split_q_b{b}", a16_f, q16_mix, q16_loc, h16_f[:n_anc], r_full_16[:n_anc, :n_anc], h16_f[n_anc:], r_full_16[n_anc:, n_anc:]),
            ]

            for h_idx, (hname, a_m, q_f, q_g, c_o, r_o, c_h, r_h) in enumerate(hyb_specs):
                base_met, m_cont, p_cont = _eval_sync_forecast_bundle(
                    st, mu_b, obs_anc_all, blackout_mask, n_anc, a_m, q_f, c_o, r_o, c_h, spon_iv, tran_iv, eval_iv, h_prim, stride
                )

                # Probabilistic path scores (using filter posterior P_cont & Q_filter = q_f)
                ph = int(prob_cfg["path_horizon_s"])
                orig_ph = zps.origins(spon_iv, 780, ph, stride)
                nlls, ess = [], []
                for o_t in orig_ph:
                    sigma_p = zsm.path_cov_matrix(a_m, q_f, p_cont[o_t], c_h, r_h, horizon=ph)
                    pred_seq = zsm.forecast_rollout(m_cont, a_m, c_h, mu_b[n_anc:], np.array([o_t]), range(1, ph + 1))
                    mean_seq = np.vstack([pred_seq[s][0] for s in range(1, ph + 1)])
                    true_seq = st[o_t + 1 : o_t + ph + 1, n_anc:]
                    rng_p = np.random.default_rng([int(prob_cfg["seed"]), f_idx, int(o_t)])
                    normals = rng_p.standard_normal((2, int(prob_cfg["energy_draws"]), ph * n_held))
                    nll_v, es_v = zsm.path_prob_scores(true_seq - mean_seq, sigma_p, normals)
                    nlls.append(nll_v)
                    ess.append(es_v)

                # Free-run generation under Q_gen = q_g
                rng_g1 = np.random.default_rng([int(gen_cfg["seed"]), f_idx, b, h_idx, 1])
                sims_free = zsm.generate_free_run(
                    a_m, q_g, c_h, r_h, mu_b[n_anc:], int(gen_cfg["n_rollouts"]), int(gen_cfg["length_s"]), rng_g1
                )
                gen_free = zsm.generation_metrics(real_spon_held, sims_free, max_lag=int(gen_cfg["acf_max_lag"]))

                # Interface diagnostics:
                # 1-2. Stationary covariance mismatch & correlation cosine similarity
                rel_frob, cos_sim = interface_cov_metrics(a_m, q_f, q_g, c_h, r_h)

                # 3-4. Filter-initialized generation transient ratio & PSD/ACF/cov
                rng_g2 = np.random.default_rng([int(gen_cfg["seed"]), f_idx, b, h_idx, 2])
                sims_finit, trans_ratio = filter_initialized_generation(
                    a_m,
                    q_g,
                    c_h,
                    r_h,
                    mu_b[n_anc:],
                    m_cont[spon_iv[0]],
                    p_cont[spon_iv[0]],
                    int(gen_cfg["n_rollouts"]),
                    int(gen_cfg["length_s"]),
                    rng_g2,
                )
                gen_finit = zsm.generation_metrics(real_spon_held, sims_finit, max_lag=int(gen_cfg["acf_max_lag"]))

                # 5. Denoised-anchor vs raw-anchor direct predictor handoff
                denoised_anc = m_cont[orig_sp] @ c_o.T
                pred_den_sp = mu_b[n_anc:] + denoised_anc @ m_dir_15.T
                handoff_diff = float(np.sqrt(np.mean(np.square(pred_den_sp - pred_raw_sp))))
                _, handoff_den_rmse = zps.score_prediction(pred_den_sp, st[orig_sp + h_prim, n_anc:])

                rows[name]["hybrid"][hname] = {
                    **base_met,
                    "hier_cv_spontaneous_h15": float(adapt_rows[name]["conditions"]["spontaneous"]["horizons"][str(h_prim)]["arms"][f"hier_cv_b{b}"]["mean_rmse"]),
                    "spontaneous_joint_nll": float(np.mean(nlls)),
                    "spontaneous_energy": float(np.mean(ess)),
                    "log_psd_rmse": gen_free["log_psd_rmse"],
                    "acf_rmse": gen_free["acf_rmse"],
                    "spatial_cov_rmse": gen_free["spatial_cov_rmse"],
                    "stationary_cov_rel_frob": rel_frob,
                    "corr_cos_sim": cos_sim,
                    "filter_init_gen_transient_ratio": trans_ratio,
                    "filter_init_log_psd_rmse": gen_finit["log_psd_rmse"],
                    "filter_init_acf_rmse": gen_finit["acf_rmse"],
                    "filter_init_spatial_cov_rmse": gen_finit["spatial_cov_rmse"],
                    "handoff_rms_diff": handoff_diff,
                    "handoff_raw_h15_rmse": handoff_raw_rmse,
                    "handoff_denoised_h15_rmse": handoff_den_rmse,
                }

    # Aggregate summaries and CV mismatch rates
    summary: dict[str, dict] = {"filtercv": {}, "hybrid": {}, "contrasts": {"filtercv": {}, "hybrid": {}}, "cv_mismatch": {}}
    for sec in ("filtercv", "hybrid"):
        arms = sorted({k for r in rows.values() for k in r[sec]})
        keys = sorted({k for r in rows.values() for arm in arms if arm in r[sec] for k in r[sec][arm]})
        for arm in arms:
            summary[sec][arm] = {}
            for k in keys:
                vals = np.array([float(rows[f][sec][arm][k]) for f in fish], dtype=float)
                summary[sec][arm][k] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    for b in budgets:
        bs = str(b)
        m_d57_f = sum(1 for f in fish if cv_choices[f][bs]["filtering_cv"]["d57"] != cv_choices[f][bs]["full_state_cv"]["d57"])
        m_d57_b = sum(1 for f in fish if cv_choices[f][bs]["blackout_cv"]["d57"] != cv_choices[f][bs]["full_state_cv"]["d57"])
        m_l16_f = sum(
            1
            for f in fish
            if (cv_choices[f][bs]["filtering_cv"]["lat16_dyn"], cv_choices[f][bs]["filtering_cv"]["lat16_readout"])
            != (cv_choices[f][bs]["full_state_cv"]["lat16_dyn"], cv_choices[f][bs]["full_state_cv"]["lat16_readout"])
        )
        m_l16_b = sum(
            1
            for f in fish
            if (cv_choices[f][bs]["blackout_cv"]["lat16_dyn"], cv_choices[f][bs]["blackout_cv"]["lat16_readout"])
            != (cv_choices[f][bs]["full_state_cv"]["lat16_dyn"], cv_choices[f][bs]["full_state_cv"]["lat16_readout"])
        )
        summary["cv_mismatch"][bs] = {
            "d57_filtering_vs_full": m_d57_f,
            "d57_blackout_vs_full": m_d57_b,
            "lat16_filtering_vs_full": m_l16_f,
            "lat16_blackout_vs_full": m_l16_b,
        }

        for k in ("spontaneous_h15", "online_recon_rmse", "post_gap_rmse", "delta_gap_rmse", "j_sync"):
            for prefix in ("d57", "lat16"):
                for reg in ("filtering_cv", "blackout_cv"):
                    summary["contrasts"]["filtercv"][f"{prefix}_{reg}_vs_full_state_cv_b{b}@{k}"] = _pair_rel_metric(
                        rows, "filtercv", f"{prefix}_{reg}_b{b}", f"{prefix}_full_state_cv_b{b}", k, lower_better=True
                    )

        for prefix in ("d57", "lat16"):
            for k in ("spontaneous_joint_nll", "log_psd_rmse", "acf_rmse", "spatial_cov_rmse", "filter_init_spatial_cov_rmse", "online_recon_rmse", "post_gap_rmse", "j_sync"):
                summary["contrasts"]["hybrid"][f"{prefix}_split_vs_unified_qlocal_b{b}@{k}"] = _pair_rel_metric(
                    rows, "hybrid", f"{prefix}_hybrid_split_q_b{b}", f"{prefix}_unified_qlocal_b{b}", k, lower_better=True
                )
                summary["contrasts"]["hybrid"][f"{prefix}_split_vs_unified_qmix_b{b}@{k}"] = _pair_rel_metric(
                    rows, "hybrid", f"{prefix}_hybrid_split_q_b{b}", f"{prefix}_unified_qmix_b{b}", k, lower_better=True
                )

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "all_spectral_radii_bounded": all_rho_ok,
        },
        "admission": admission or {},
        "summary": summary,
        "cv_choices": cv_choices,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    """In-memory synthetic invariants check for FilterCV & MAGI-Hybrid."""
    rng = np.random.default_rng(20261223)
    d, p_obs = 12, 5
    a = zsm.stabilize(0.2 * rng.normal(size=(d, d)), cap=0.9)
    q1 = zsm.reg_cov(rng.normal(size=(60, d)), shrink=0.5, ridge=1e-4)
    q2 = zsm.reg_cov(rng.normal(size=(60, d)), shrink=0.5, ridge=1e-4)
    c_h = np.hstack([np.zeros((p_obs, d - p_obs)), np.eye(p_obs)])
    r_h = 1e-4 * np.eye(p_obs)

    rel_same, cos_same = interface_cov_metrics(a, q1, q1, c_h, r_h)
    rel_diff, cos_diff = interface_cov_metrics(a, q1, q2, c_h, r_h)
    return {
        "unified_stationary_cov_rel_frob": float(rel_same),
        "unified_corr_cos_sim": float(cos_same),
        "split_stationary_cov_rel_frob": float(rel_diff),
        "split_corr_cos_sim": float(cos_diff),
    }

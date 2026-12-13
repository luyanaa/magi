"""Sealed P0-2/P0-3 Z-Pool-Realization-Hybrid model: S1 57-D dynamics + triple-Q (filter, predict, gen) decoupling."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize

from . import s2_companion_audit_model as scam
from . import z_pool_adapt_model as zpa
from . import z_pool_filtercv_hybrid_model as zfhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm

Z90 = 1.6448536269514722


def spectral_cov(q: np.ndarray, gamma: float, scale: float) -> np.ndarray:
    """Transform SPD covariance Q = U diag(lam) U^T to U diag(scale * lam^gamma) U^T."""
    q_sym = 0.5 * (q + q.T)
    vals, vecs = np.linalg.eigh(q_sym)
    vals = np.maximum(vals, 1e-12)
    out = (vecs * (float(scale) * np.power(vals, float(gamma)))[None, :]) @ vecs.T
    return 0.5 * (out + out.T)


def path_cov_components(a: np.ndarray, c_h: np.ndarray, horizon: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Precompute C_h A^k blocks for k=0..horizon to accelerate split path_cov_matrix evaluation."""
    n_h = c_h.shape[0]
    a_pows = [np.eye(a.shape[0], dtype=float)]
    ca_blocks = [c_h.copy()]
    for _ in range(horizon):
        a_next = a_pows[-1] @ a
        a_pows.append(a_next)
        ca_blocks.append(c_h @ a_next)
    return a_pows, ca_blocks


def path_cov_q_block(ca_blocks: Sequence[np.ndarray], q_pred: np.ndarray, horizon: int) -> np.ndarray:
    """Innovation contribution Sigma_Q(Q_predict) independent of initial filter covariance P_t."""
    n_h = ca_blocks[0].shape[0]
    dim_out = horizon * n_h
    sigma_q = np.zeros((dim_out, dim_out), dtype=float)
    q_sym = 0.5 * (q_pred + q_pred.T)
    # Build C A^k Q (C A^m)^T terms cleanly
    # Z_{t+i+1} innovation sum = sum_{s=0..i} (C A^{i-s}) eta_{t+s+1} (0-indexed i in 0..H-1)
    for i in range(horizon):
        for j in range(i, horizon):
            blk = np.zeros((n_h, n_h), dtype=float)
            for s in range(i + 1):
                blk += ca_blocks[i - s] @ q_sym @ ca_blocks[j - s].T
            sigma_q[i * n_h : (i + 1) * n_h, j * n_h : (j + 1) * n_h] = blk
            if j != i:
                sigma_q[j * n_h : (j + 1) * n_h, i * n_h : (i + 1) * n_h] = blk.T
    return 0.5 * (sigma_q + sigma_q.T)


def path_cov_init_block(ca_blocks: Sequence[np.ndarray], p_init: np.ndarray, r_h: np.ndarray, horizon: int) -> np.ndarray:
    """Initial posterior state contribution Sigma_init(P_t) + diag(R_h) independent of Q_predict."""
    n_h = ca_blocks[0].shape[0]
    dim_out = horizon * n_h
    phi = np.vstack([ca_blocks[i + 1] for i in range(horizon)])  # (H*n_h, d)
    p_sym = 0.5 * (p_init + p_init.T)
    sigma_init = phi @ p_sym @ phi.T
    r_sym = 0.5 * (r_h + r_h.T)
    for i in range(horizon):
        sigma_init[i * n_h : (i + 1) * n_h, i * n_h : (i + 1) * n_h] += r_sym
    return 0.5 * (sigma_init + sigma_init.T)


def path_prob_scores_with_cov90(
    err_seq: np.ndarray,
    sigma_p: np.ndarray,
    normals: np.ndarray,
) -> tuple[float, float, float]:
    """Compute (joint_nll, energy_score, marginal_cov90) from trajectory error (H, P) and joint path covariance."""
    nll, es = zsm.path_prob_scores(err_seq, sigma_p, normals)
    var_diag = np.maximum(np.diag(sigma_p), 1e-12)
    cov90 = float(np.mean(np.abs(err_seq.ravel()) <= Z90 * np.sqrt(var_diag)))
    return nll, es, cov90


def generate_free_run_crn(
    a: np.ndarray,
    q_gen: np.ndarray,
    c_h: np.ndarray,
    r_h: np.ndarray,
    mu_h: np.ndarray,
    z0_std: np.ndarray,
    eps_q: np.ndarray,
    eps_r: np.ndarray,
) -> np.ndarray:
    """Free-run generation using externally supplied CRN standard normal tensors."""
    n_rollouts, length_s, _ = eps_q.shape
    p_inf = solve_discrete_lyapunov(a, q_gen)
    p_inf = 0.5 * (p_inf + p_inf.T)
    eig_p, vec_p = np.linalg.eigh(p_inf)
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]

    eig_q, vec_q = np.linalg.eigh(0.5 * (q_gen + q_gen.T))
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]

    eig_r, vec_r = np.linalg.eigh(0.5 * (r_h + r_h.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    sims = np.empty((n_rollouts, length_s, c_h.shape[0]), dtype=np.float64)
    for k in range(n_rollouts):
        z = chol_p @ z0_std[k]
        for t in range(length_s):
            sims[k, t] = mu_h + c_h @ z + chol_r @ eps_r[k, t]
            z = a @ z + chol_q @ eps_q[k, t]
    return sims


def filter_init_generation_crn(
    a: np.ndarray,
    q_gen: np.ndarray,
    c_h: np.ndarray,
    r_h: np.ndarray,
    mu_h: np.ndarray,
    m_init: np.ndarray,
    p_init: np.ndarray,
    z0_std: np.ndarray,
    eps_q: np.ndarray,
    eps_r: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Filter-posterior-initialized generation under (A, Q_gen) with CRN tensors."""
    n_rollouts, length_s, _ = eps_q.shape
    eig_p, vec_p = np.linalg.eigh(0.5 * (p_init + p_init.T))
    chol_p = vec_p * np.sqrt(np.maximum(eig_p, 0.0))[None, :]

    eig_q, vec_q = np.linalg.eigh(0.5 * (q_gen + q_gen.T))
    chol_q = vec_q * np.sqrt(np.maximum(eig_q, 0.0))[None, :]

    eig_r, vec_r = np.linalg.eigh(0.5 * (r_h + r_h.T))
    chol_r = vec_r * np.sqrt(np.maximum(eig_r, 0.0))[None, :]

    sims = np.empty((n_rollouts, length_s, c_h.shape[0]), dtype=np.float64)
    centered = np.empty((n_rollouts, length_s, c_h.shape[0]), dtype=np.float64)
    for k in range(n_rollouts):
        z = m_init + chol_p @ z0_std[k]
        for t in range(length_s):
            oc = c_h @ z + chol_r @ eps_r[k, t]
            centered[k, t] = oc
            sims[k, t] = mu_h + oc
            z = a @ z + chol_q @ eps_q[k, t]
    early_var = float(np.mean(np.square(centered[:, :15, :])))
    late_var = float(np.mean(np.square(centered[:, -15:, :]))) + 1e-12
    return sims, early_var / late_var


def select_s1_filtering_cv(
    st_pre: np.ndarray,
    a_pop: np.ndarray,
    q_pop: np.ndarray,
    n_anc: int,
    train_horizons: Sequence[int],
    eval_horizons: Sequence[int],
    candidates: Sequence[str | float],
    cap: float,
    n_folds: int,
    maxiter_adapt: int,
    q_shrink: float,
    q_ridge: float,
    obs_noise: float,
) -> tuple[str | float, np.ndarray, dict]:
    """Select S1 ridge shrinkage strictly under causal 38-anchor filtering_cv and return L-BFGS-B diagnostics."""
    h_max = max(eval_horizons)
    h_set = set(int(h) for h in eval_horizons)
    n_held = st_pre.shape[1] - n_anc
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    r_obs = obs_noise * np.eye(n_anc)
    folds = zpa.purged_cv_folds(len(st_pre) - h_max, h_max, n_folds=n_folds)

    best_cand, best_sse = candidates[0], float("inf")
    for cand in candidates:
        sse = 0.0
        for tr_idx, va_idx in folds:
            z_tr = st_pre[: int(tr_idx[-1]) + h_max + 1]
            mu_tr = z_tr.mean(axis=0)
            zc_tr = z_tr - mu_tr
            if cand == "inf":
                ac = a_pop.copy()
            else:
                s_xx, s_yx, _ = zrm.sufficient_stats_multihorizon([zc_tr], train_horizons)
                ac = zrm.fit_s1_multi_horizon(
                    s_xx, s_yx, train_horizons, a_pop, float(cand), prior_a=a_pop, maxiter=maxiter_adapt, cap=cap
                )
            q_loc = zsm.reg_cov(zc_tr[1:] - zc_tr[:-1] @ ac.T, shrink=q_shrink, ridge=q_ridge)
            q_c = 0.5 * (q_loc + q_pop)
            m_tr, _ = zsm.kalman_filter(st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc], ac, q_c, c_obs, r_obs)
            curr = m_tr[va_idx]
            at = ac.T
            for step in range(1, h_max + 1):
                curr = curr @ at
                if step in h_set:
                    pred = mu_tr[n_anc:] + curr[:, n_anc:]
                    sse += float(np.sum(np.square(pred - st_pre[va_idx + step, n_anc:])))
        if sse < best_sse:
            best_sse, best_cand = sse, cand

    mu_b = st_pre.mean(axis=0)
    zc_b = st_pre - mu_b
    if best_cand == "inf":
        diag = {
            "cand": "inf",
            "success": True,
            "status": 0,
            "nit": 0,
            "nfev": 0,
            "rho_pre": float(zsm.spectral_radius(a_pop)),
            "rho_post": float(zsm.spectral_radius(a_pop)),
            "stabilized": False,
            "loss_delta_stab": 0.0,
        }
        return best_cand, a_pop.copy(), diag

    s_xx_b, s_yx_b, y_e_b = zrm.sufficient_stats_multihorizon([zc_b], train_horizons)
    a_fin, diag = scam.fit_s1_with_diagnostics(
        s_xx_b, s_yx_b, train_horizons, a_pop, float(best_cand), prior_a=a_pop, maxiter=maxiter_adapt, cap=cap, y_energy=y_e_b
    )
    diag["cand"] = zsm._cand_key(best_cand)
    return best_cand, a_fin, diag


def fit_q_spec_cv(
    st_pre: np.ndarray,
    a_s1: np.ndarray,
    q_filter: np.ndarray,
    n_anc: int,
    horizon: int,
    stride: int,
    n_folds: int,
    obs_noise: float,
    q_spec_cfg: dict,
) -> tuple[float, float, np.ndarray]:
    """Causally fit Q_spec = U diag(c * lam^gamma) U^T inside [0, b) via 4-fold purged CV minimizing 15-step path NLL."""
    n_tot = st_pre.shape[1]
    n_held = n_tot - n_anc
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs = obs_noise * np.eye(n_anc)
    r_held = obs_noise * np.eye(n_held)
    folds = zpa.purged_cv_folds(len(st_pre) - horizon, horizon, n_folds=n_folds)

    _, ca_blocks = path_cov_components(a_s1, c_held, horizon)
    # Precompute validation path residuals and initial-state cov blocks strictly causally inside each fold
    val_items: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in folds:
        z_tr = st_pre[: int(tr_idx[-1]) + horizon + 1]
        mu_tr = z_tr.mean(axis=0)
        obs_va = st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc]
        m_f, p_f = zsm.kalman_filter(obs_va, a_s1, q_filter, c_obs, r_obs)
        sub_va = va_idx[::stride]
        if len(sub_va) == 0:
            sub_va = va_idx[:1]
        pred_seqs = zsm.forecast_rollout(m_f, a_s1, c_held, mu_tr[n_anc:], sub_va, range(1, horizon + 1))
        for k_i, o_t in enumerate(sub_va):
            mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, horizon + 1)])
            err_seq = (st_pre[o_t + 1 : o_t + horizon + 1, n_anc:] - mean_seq).ravel()
            sig_init = path_cov_init_block(ca_blocks, p_f[o_t], r_held, horizon)
            val_items.append((err_seq, sig_init))

    vals, vecs = np.linalg.eigh(0.5 * (q_filter + q_filter.T))
    vals = np.maximum(vals, 1e-12)
    dim = float(horizon * n_held)
    c_gauss = 0.5 * np.log(2.0 * np.pi)

    def _eval_nll(gamma: float, scale: float) -> float:
        q_s = (vecs * (float(scale) * np.power(vals, float(gamma)))[None, :]) @ vecs.T
        sig_q = path_cov_q_block(ca_blocks, q_s, horizon)
        tot = 0.0
        for err_flat, sig_init in val_items:
            cov = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
            chol = np.linalg.cholesky(cov)
            logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
            w = np.linalg.solve(chol, err_flat)
            tot += c_gauss + 0.5 * (logdet + float(np.dot(w, w))) / dim
        return tot / float(len(val_items))

    # Coarse grid search followed by bounded Nelder-Mead polish
    best_g, best_c, best_val = 1.0, 1.0, float("inf")
    for gg in q_spec_cfg["gamma_grid"]:
        for sc in q_spec_cfg["scale_grid"]:
            val = _eval_nll(float(gg), float(sc))
            if val < best_val:
                best_val, best_g, best_c = val, float(gg), float(sc)

    g_lo, g_hi = [float(v) for v in q_spec_cfg["gamma_bounds"]]
    c_lo, c_hi = [float(v) for v in q_spec_cfg["scale_bounds"]]
    res = minimize(
        lambda x: _eval_nll(float(np.clip(x[0], g_lo, g_hi)), float(np.clip(x[1], c_lo, c_hi))),
        x0=np.array([best_g, best_c]),
        method="Nelder-Mead",
        options={"maxfev": int(q_spec_cfg["polish_maxfev"])},
    )
    opt_g = float(np.clip(res.x[0], g_lo, g_hi))
    opt_c = float(np.clip(res.x[1], c_lo, c_hi))
    if _eval_nll(opt_g, opt_c) <= best_val:
        best_g, best_c = opt_g, opt_c
    return best_g, best_c, spectral_cov(q_filter, best_g, best_c)


def _pair_rel_metric(rows: dict, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["arms"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["arms"][ref][key]) for f in rows], dtype=float)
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
    s1_cfg = model["s1_multi_horizon"]
    s1_horizons = [int(v) for v in s1_cfg["train_horizons_s"]]
    maxiter_pop = int(s1_cfg["maxiter_pop"])
    maxiter_adapt = int(s1_cfg["maxiter_adapt"])
    q_spec_cfg = model["q_spec_calibration"]
    stride = int(clock["origin_stride_s"])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]
    ph = int(prob_cfg["path_horizon_s"])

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

    blackout_mask = np.zeros(780, dtype=bool)
    blackout_mask[gap_iv[0] : gap_iv[1]] = True

    adapt_rows = adapt_archive["analysis"]["rows"]
    rows: dict[str, dict] = {}
    s1_pop_diags: list[dict] = []
    s1_adapt_diags: list[dict] = []
    q_spec_params: dict[str, dict] = {}
    all_rho_ok = True

    for f_idx, name in enumerate(fish):
        donors = [d for d in fish if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        # Population S0 & S1 (maxiter_pop=300 for full convergence)
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        q_s0_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s0_pop.T for d in donors]), q_shrink, q_ridge)

        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, diag_pop = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)
        s1_pop_diags.append({"fish": name, **diag_pop})
        all_rho_ok &= (zsm.spectral_radius(a_s0_pop) <= cap + 1e-9) and (zsm.spectral_radius(a_s1_pop) <= cap + 1e-9)

        rows[name] = {"arms": {}, "benchmarks": {}}
        q_spec_params[name] = {}
        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]

        for b in budgets:
            for cond in ("spontaneous", "transferred"):
                for h in h_list:
                    for b_arm in (f"hier_cv_b{b}", "persistence"):
                        val = adapt_rows[name]["conditions"][cond]["horizons"][str(h)]["arms"][b_arm]["mean_rmse"]
                        rows[name]["benchmarks"][f"{b_arm}__{cond}_h{h}"] = float(val)

            st_pre = st[:b]
            mu_b = st_pre.mean(axis=0)
            zc_pre = st_pre - mu_b
            obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

            # Causal filtering_cv for S0 and S1
            sel_s0, a_s0 = zfhm.select_57d_regime_cv(
                "filtering_cv", st_pre, a_s0_pop, q_s0_pop, n_anc, h_list, cands, cap, n_folds, q_shrink, q_ridge, obs_noise
            )
            q_s0_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s0.T, q_shrink, q_ridge)
            q_s0_mix = 0.5 * (q_s0_loc + q_s0_pop)

            sel_s1, a_s1, diag_ad = select_s1_filtering_cv(
                st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, cands, cap, n_folds, maxiter_adapt, q_shrink, q_ridge, obs_noise
            )
            s1_adapt_diags.append({"fish": name, "budget": b, **diag_ad})
            q_s1_loc = zsm.reg_cov(zc_pre[1:] - zc_pre[:-1] @ a_s1.T, q_shrink, q_ridge)
            q_s1_mix = 0.5 * (q_s1_loc + q_s1_pop)
            all_rho_ok &= (zsm.spectral_radius(a_s0) <= cap + 1e-9) and (zsm.spectral_radius(a_s1) <= cap + 1e-9)

            # Causal Q_spec calibration inside [0, b) for A4
            opt_gamma, opt_scale, q_s1_spec = fit_q_spec_cv(
                st_pre, a_s1, q_s1_mix, n_anc, ph, stride, n_folds, obs_noise, q_spec_cfg
            )
            q_spec_params[name][str(b)] = {"gamma": opt_gamma, "scale": opt_scale, "s0_cand": zsm._cand_key(sel_s0), "s1_cand": zsm._cand_key(sel_s1)}

            # Shared Common Random Numbers (CRN) across all A0..A4 for this (fish, budget)
            n_roll = int(gen_cfg["n_rollouts"])
            len_g = int(gen_cfg["length_s"])
            rng_crn_free = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 1])
            z0_free = rng_crn_free.standard_normal((n_roll, n_tot))
            eq_free = rng_crn_free.standard_normal((n_roll, len_g, n_tot))
            er_free = rng_crn_free.standard_normal((n_roll, len_g, n_held))

            rng_crn_finit = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
            z0_finit = rng_crn_finit.standard_normal((n_roll, n_tot))
            eq_finit = rng_crn_finit.standard_normal((n_roll, len_g, n_tot))
            er_finit = rng_crn_finit.standard_normal((n_roll, len_g, n_held))

            # Precompute prob normals per (cond, o_t)
            prob_normals: dict[tuple[str, int], np.ndarray] = {}
            for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
                for o_t in zps.origins(iv, 780, ph, stride):
                    rng_p = np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)])
                    prob_normals[(cond, int(o_t))] = rng_p.standard_normal((2, int(prob_cfg["energy_draws"]), ph * n_held))

            # Run filter cache per (dynamics_key) since Q_filter = Q_mix for all A0..A4 (only dynamics differs A0 vs A1..A4)
            filter_cache: dict[str, tuple[np.ndarray, np.ndarray, dict[str, float]]] = {}
            for dyn_key, a_m, q_f in (("s0", a_s0, q_s0_mix), ("s1", a_s1, q_s1_mix)):
                m_cont, p_cont = zsm.kalman_filter(obs_anc_all, a_m, q_f, c_obs_57, r_obs_57, blackout_mask=None)
                m_gap, _ = zsm.kalman_filter(obs_anc_all, a_m, q_f, c_obs_57, r_obs_57, blackout_mask=blackout_mask)
                fc_sync: dict[str, float] = {}
                for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
                    for h in h_list:
                        orig = zps.origins(iv, 780, h, stride)
                        pred = zsm.forecast_rollout(m_cont, a_m, c_held_57, mu_b[n_anc:], orig, [h])[h]
                        _, rmse = zps.score_prediction(pred, st[orig + h, n_anc:])
                        fc_sync[f"{cond}_h{h}"] = rmse
                recon_spon = mu_b[n_anc:] + m_cont[spon_iv[0] : spon_iv[1]] @ c_held_57.T
                _, online_recon = zps.score_prediction(recon_spon, real_spon_held)
                true_eval = st[eval_iv[0] : eval_iv[1], n_anc:]
                cont_pred = mu_b[n_anc:] + m_cont[eval_iv[0] : eval_iv[1]] @ c_held_57.T
                gap_pred = mu_b[n_anc:] + m_gap[eval_iv[0] : eval_iv[1]] @ c_held_57.T
                _, cont_rmse = zps.score_prediction(cont_pred, true_eval)
                _, post_rmse = zps.score_prediction(gap_pred, true_eval)
                d_sync = np.sqrt(np.mean(np.square(gap_pred - cont_pred), axis=1))
                fc_sync.update(
                    {
                        "online_recon_rmse": online_recon,
                        "cont_eval_rmse": cont_rmse,
                        "post_gap_rmse": post_rmse,
                        "delta_gap_rmse": float(post_rmse - cont_rmse),
                        "j_sync": float(np.sum(np.square(d_sync))),
                    }
                )
                filter_cache[dyn_key] = (m_cont, p_cont, fc_sync)

            arm_defs = [
                (f"A0_b{b}", "s0", a_s0, q_s0_mix, q_s0_mix, q_s0_mix),
                (f"A1_b{b}", "s1", a_s1, q_s1_mix, q_s1_mix, q_s1_mix),
                (f"A2_b{b}", "s1", a_s1, q_s1_mix, q_s1_mix, q_s1_loc),
                (f"A3_b{b}", "s1", a_s1, q_s1_mix, q_s1_loc, q_s1_loc),
                (f"A4_b{b}", "s1", a_s1, q_s1_mix, q_s1_spec, q_s1_loc),
            ]

            ca_cache = {
                "s0": path_cov_components(a_s0, c_held_57, ph)[1],
                "s1": path_cov_components(a_s1, c_held_57, ph)[1],
            }
            init_cov_cache: dict[tuple[str, str, int], np.ndarray] = {}
            for arm_name, dyn_key, a_m, q_f, q_p, q_g in arm_defs:
                m_cont, p_cont, fc_sync = filter_cache[dyn_key]
                ca_blocks = ca_cache[dyn_key]
                sig_q = path_cov_q_block(ca_blocks, q_p, ph)

                prob_scores: dict[str, float] = {}
                for cond, iv in (("spontaneous", spon_iv), ("transferred", tran_iv)):
                    orig = zps.origins(iv, 780, ph, stride)
                    nlls, ess, covs90 = [], [], []
                    pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held_57, mu_b[n_anc:], orig, range(1, ph + 1))
                    for k_i, o_t in enumerate(orig):
                        ck = (dyn_key, cond, int(o_t))
                        if ck not in init_cov_cache:
                            init_cov_cache[ck] = path_cov_init_block(ca_blocks, p_cont[o_t], r_held_57, ph)
                        sigma_p = init_cov_cache[ck] + sig_q
                        mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
                        true_seq = st[o_t + 1 : o_t + ph + 1, n_anc:]
                        nll_v, es_v, c90_v = path_prob_scores_with_cov90(
                            true_seq - mean_seq, sigma_p, prob_normals[(cond, int(o_t))]
                        )
                        nlls.append(nll_v)
                        ess.append(es_v)
                        covs90.append(c90_v)
                    prob_scores[f"{cond}_joint_nll"] = float(np.mean(nlls))
                    prob_scores[f"{cond}_energy"] = float(np.mean(ess))
                    prob_scores[f"{cond}_cov90"] = float(np.mean(covs90))

                # CRN generation metrics
                sims_free = generate_free_run_crn(a_m, q_g, c_held_57, r_held_57, mu_b[n_anc:], z0_free, eq_free, er_free)
                gen_free = zsm.generation_metrics(real_spon_held, sims_free, max_lag=int(gen_cfg["acf_max_lag"]))

                sims_finit, trans_ratio = filter_init_generation_crn(
                    a_m,
                    q_g,
                    c_held_57,
                    r_held_57,
                    mu_b[n_anc:],
                    m_cont[spon_iv[0]],
                    p_cont[spon_iv[0]],
                    z0_finit,
                    eq_finit,
                    er_finit,
                )
                gen_finit = zsm.generation_metrics(real_spon_held, sims_finit, max_lag=int(gen_cfg["acf_max_lag"]))

                # Pairwise triple-Q stationary interface diagnostics
                rf_fp, cs_fp = zfhm.interface_cov_metrics(a_m, q_f, q_p, c_held_57, r_held_57)
                rf_fg, cs_fg = zfhm.interface_cov_metrics(a_m, q_f, q_g, c_held_57, r_held_57)
                rf_pg, cs_pg = zfhm.interface_cov_metrics(a_m, q_p, q_g, c_held_57, r_held_57)

                rows[name]["arms"][arm_name] = {
                    **fc_sync,
                    **prob_scores,
                    "log_psd_rmse": gen_free["log_psd_rmse"],
                    "acf_rmse": gen_free["acf_rmse"],
                    "spatial_cov_rmse": gen_free["spatial_cov_rmse"],
                    "filter_init_gen_transient_ratio": trans_ratio,
                    "filter_init_log_psd_rmse": gen_finit["log_psd_rmse"],
                    "filter_init_acf_rmse": gen_finit["acf_rmse"],
                    "filter_init_spatial_cov_rmse": gen_finit["spatial_cov_rmse"],
                    "iface_filter_vs_predict_rel_frob": rf_fp,
                    "iface_filter_vs_predict_corr_cos": cs_fp,
                    "iface_filter_vs_gen_rel_frob": rf_fg,
                    "iface_filter_vs_gen_corr_cos": cs_fg,
                    "iface_predict_vs_gen_rel_frob": rf_pg,
                    "iface_predict_vs_gen_corr_cos": cs_pg,
                }

    # Summarize across 22 fish
    summary_arms: dict[str, dict] = {}
    all_arms = sorted({k for r in rows.values() for k in r["arms"]})
    all_keys = sorted({k for r in rows.values() for a_k in r["arms"].values() for k in a_k})
    for arm in all_arms:
        summary_arms[arm] = {}
        for k in all_keys:
            vals = np.array([float(rows[f]["arms"][arm][k]) for f in fish], dtype=float)
            summary_arms[arm][k] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    summary_benchmarks: dict[str, dict] = {}
    bench_keys = sorted({k for r in rows.values() for k in r["benchmarks"]})
    for bk in bench_keys:
        vals = np.array([float(rows[f]["benchmarks"][bk]) for f in fish], dtype=float)
        summary_benchmarks[bk] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

    contrasts: dict[str, dict] = {}
    for b in budgets:
        for k in (
            "spontaneous_h15",
            "transferred_h15",
            "spontaneous_joint_nll",
            "spontaneous_energy",
            "spontaneous_cov90",
            "transferred_joint_nll",
            "log_psd_rmse",
            "acf_rmse",
            "spatial_cov_rmse",
            "filter_init_spatial_cov_rmse",
            "online_recon_rmse",
            "post_gap_rmse",
            "delta_gap_rmse",
            "j_sync",
        ):
            for c_arm, r_arm in (
                (f"A1_b{b}", f"A0_b{b}"),
                (f"A2_b{b}", f"A0_b{b}"),
                (f"A3_b{b}", f"A0_b{b}"),
                (f"A4_b{b}", f"A0_b{b}"),
                (f"A2_b{b}", f"A1_b{b}"),
                (f"A3_b{b}", f"A1_b{b}"),
                (f"A4_b{b}", f"A1_b{b}"),
                (f"A4_b{b}", f"A2_b{b}"),
                (f"A4_b{b}", f"A3_b{b}"),
            ):
                contrasts[f"{c_arm}_vs_{r_arm}@{k}"] = _pair_rel_metric(rows, c_arm, r_arm, k, lower_better=True)

    s1_lbfgs_summary = {
        "pop_total": len(s1_pop_diags),
        "pop_success_count": sum(1 for d in s1_pop_diags if d["success"]),
        "pop_stabilized_count": sum(1 for d in s1_pop_diags if d["stabilized"]),
        "pop_mean_nit": float(np.mean([d["nit"] for d in s1_pop_diags])),
        "adapt_total": len(s1_adapt_diags),
        "adapt_success_count": sum(1 for d in s1_adapt_diags if d["success"]),
        "adapt_stabilized_count": sum(1 for d in s1_adapt_diags if d["stabilized"]),
        "adapt_mean_nit": float(np.mean([d["nit"] for d in s1_adapt_diags if d["nit"] > 0] or [0.0])),
    }

    q_spec_summary = {
        str(b): {
            "mean_gamma": float(np.mean([q_spec_params[f][str(b)]["gamma"] for f in fish])),
            "median_gamma": float(np.median([q_spec_params[f][str(b)]["gamma"] for f in fish])),
            "mean_scale": float(np.mean([q_spec_params[f][str(b)]["scale"] for f in fish])),
            "median_scale": float(np.median([q_spec_params[f][str(b)]["scale"] for f in fish])),
        }
        for b in budgets
    }

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(fish),
            "all_spectral_radii_bounded": all_rho_ok,
        },
        "admission": admission or {},
        "s1_lbfgs_summary": s1_lbfgs_summary,
        "q_spec_summary": q_spec_summary,
        "q_spec_params": q_spec_params,
        "summary_arms": summary_arms,
        "summary_benchmarks": summary_benchmarks,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    rng = np.random.default_rng(20261227)
    dim, n_held, ph = 12, 4, 5
    a = zsm.stabilize(0.18 * rng.normal(size=(dim, dim)), cap=0.9)
    q = zsm.reg_cov(rng.normal(size=(50, dim)), shrink=0.5, ridge=1e-4)
    p_init = zsm.reg_cov(rng.normal(size=(50, dim)), shrink=0.5, ridge=1e-4)
    c_h = np.hstack([np.zeros((n_held, dim - n_held)), np.eye(n_held)])
    r_h = 1e-4 * np.eye(n_held)

    sig_ref = zsm.path_cov_matrix(a, q, p_init, c_h, r_h, horizon=ph)
    _, ca = path_cov_components(a, c_h, ph)
    sig_split = path_cov_init_block(ca, p_init, r_h, ph) + path_cov_q_block(ca, q, ph)
    return {
        "path_cov_split_max_abs_err": float(np.max(np.abs(sig_ref - sig_split))),
    }

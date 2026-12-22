"""Z-External-E3 M5 (Ridge-Fair common targets) and M6 (Route-Stability) module."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from . import z_external_e3_zapbench_common as e3c
from . import z_external_e3_zapbench_noise as e3n
from . import z_p0_c2_mismatch_selection_model as c2m
from . import z_p0_c5_stable_routing_model as c5m
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_ssm_model as zsm
from . import z_robust_ssm_model as rsm


def _sym(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.T)


def _design_from_obs(obs_anc_sub: np.ndarray, t_idx: np.ndarray, lags: int) -> np.ndarray:
    """Build lagged design matrix (with zero causal fill if t - lg < 0) without intercept."""
    t_i = np.asarray(t_idx, dtype=np.int64)
    k = int(obs_anc_sub.shape[1])
    cols = []
    for lg in range(int(lags)):
        src = t_i - lg
        blk = np.zeros((t_i.size, k), dtype=np.float64)
        valid = src >= 0
        if bool(np.any(valid)):
            blk[valid] = obs_anc_sub[src[valid]]
        cols.append(blk)
    return np.hstack(cols)


def _design_post_blackout(obs_win_sub: np.ndarray, eval_start: int, eval_end: int, lags: int) -> np.ndarray:
    """Strictly causal lag design after blackout: never reads frames inside [gap_start, eval_start)."""
    k = int(obs_win_sub.shape[1])
    t_i = np.arange(int(eval_start), int(eval_end), dtype=np.int64)
    cols = []
    for lg in range(int(lags)):
        src = t_i - lg
        blk = np.zeros((t_i.size, k), dtype=np.float64)
        valid = src >= int(eval_start)
        if bool(np.any(valid)):
            blk[valid] = obs_win_sub[src[valid]]
        cols.append(blk)
    return np.hstack(cols)


def _fit_ridge_prior_w(
    donor_stds: list[np.ndarray],
    donor_stop: int,
    anchor_idx: np.ndarray,
    n_anc_full: int,
    lags: int,
    h: int,
    lam_pop: float = 10.0,
) -> np.ndarray:
    """Fit LOCO donor ridge weight matrix W_pop for horizon h on [0, donor_stop)."""
    xs, ys = [], []
    idx = np.asarray(anchor_idx, dtype=np.int64)
    t_start = max(0, int(lags) - 1)
    t_end = int(donor_stop) - int(h)
    t_arr = np.arange(t_start, t_end, dtype=np.int64)
    for d in donor_stds:
        blk = d[:donor_stop]
        mu = blk.mean(axis=0)
        obs_d = blk[:, idx] - mu[idx]
        y_d = blk[:, n_anc_full:] - mu[n_anc_full:]
        xs.append(_design_from_obs(obs_d, t_arr, lags))
        ys.append(y_d[t_arr + int(h)])
    X = np.vstack(xs)
    Y = np.vstack(ys)
    reg = float(lam_pop) * np.eye(X.shape[1], dtype=np.float64)
    return np.linalg.solve(X.T @ X + reg, X.T @ Y)


def _fit_ridge_h(
    obs_pre_sub: np.ndarray,
    y_pre_c: np.ndarray,
    lags: int,
    h: int,
    w_pop: np.ndarray | None,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Causal CV on [0, b) for horizon h; returns (W_fin, best_lam, best_wp, E_va, t_va)."""
    b_len = int(obs_pre_sub.shape[0])
    t_start = max(0, int(lags) - 1)
    max_t = b_len - int(h)
    tr_split = max(t_start + 15, b_len // 2)
    t_tr = np.arange(t_start, max(t_start + 1, tr_split - int(h)), dtype=np.int64)
    t_va = np.arange(tr_split, max_t, dtype=np.int64)
    X_tr = _design_from_obs(obs_pre_sub, t_tr, lags)
    Y_tr = y_pre_c[t_tr + int(h)]
    X_va = _design_from_obs(obs_pre_sub, t_va, lags)
    Y_va = y_pre_c[t_va + int(h)]
    xtx = X_tr.T @ X_tr
    xty = X_tr.T @ Y_tr
    eye_p = np.eye(X_tr.shape[1], dtype=np.float64)

    wp_grid = e3c.M5_WPOP_GRID if w_pop is not None else (0.0,)
    best = None
    for lam in e3c.M5_RIDGE_GRID:
        lhs = xtx + float(lam) * eye_p
        for wp in wp_grid:
            rhs = xty if (w_pop is None or wp == 0.0) else (xty + float(lam) * float(wp) * w_pop)
            w_c = np.linalg.solve(lhs, rhs)
            err = Y_va - X_va @ w_c
            mse = float(np.mean(np.square(err)))
            if best is None or mse < best[0]:
                best = (mse, float(lam), float(wp), err)

    best_lam, best_wp, err_va = best[1], best[2], best[3]
    t_full = np.arange(t_start, max_t, dtype=np.int64)
    X_full = _design_from_obs(obs_pre_sub, t_full, lags)
    Y_full = y_pre_c[t_full + int(h)]
    rhs_f = X_full.T @ Y_full
    if w_pop is not None and best_wp > 0.0:
        rhs_f = rhs_f + best_lam * best_wp * w_pop
    w_fin = np.linalg.solve(X_full.T @ X_full + best_lam * eye_p, rhs_f)
    return w_fin, best_lam, best_wp, err_va, t_va


def _gaussian_vec_nll_cov90(err_vec: np.ndarray, chol_sig: np.ndarray, logdet: float) -> tuple[float, float]:
    dim = float(err_vec.size)
    z = np.linalg.solve(chol_sig, err_vec)
    q_val = float(np.dot(z, z))
    nll = 0.5 * (math.log(2.0 * math.pi) + (logdet + q_val) / dim)
    sd = np.sqrt(np.maximum(np.diag(chol_sig @ chol_sig.T), 1.0e-18))
    cov90 = float(np.mean(np.abs(err_vec) <= 1.6448536269514722 * sd))
    return float(nll), float(cov90)


def _select_shrunk_cov(E_va: np.ndarray) -> tuple[np.ndarray, float]:
    """Chronological 2-fold CV selection of diagonal shrinkage eta for Ridge joint residual covariance."""
    n_va, dim = E_va.shape
    half = max(2, n_va // 2)
    e1, e2 = E_va[:half], E_va[half:]
    s1 = _sym((e1.T @ e1) / float(max(e1.shape[0], 1)))
    s2 = _sym((e2.T @ e2) / float(max(e2.shape[0], 1)))
    d1, d2 = np.diag(np.diag(s1)), np.diag(np.diag(s2))
    eye_d = e3c.M5_COV_FLOOR * np.eye(dim, dtype=np.float64)

    best_eta = 0.5
    best_nll = float("inf")
    for eta in e3c.M5_COV_SHRINK_GRID:
        et = float(eta)
        c1 = _sym((1.0 - et) * s1 + et * d1) + eye_d
        c2 = _sym((1.0 - et) * s2 + et * d2) + eye_d
        L1 = np.linalg.cholesky(c1)
        ld1 = 2.0 * float(np.sum(np.log(np.diag(L1))))
        L2 = np.linalg.cholesky(c2)
        ld2 = 2.0 * float(np.sum(np.log(np.diag(L2))))
        z12 = np.linalg.solve(L1, e2.T)
        z21 = np.linalg.solve(L2, e1.T)
        nll = 0.5 * (
            0.5 * (math.log(2.0 * math.pi) + (ld1 + float(np.mean(np.sum(z12 * z12, axis=0)))) / float(dim))
            + 0.5 * (math.log(2.0 * math.pi) + (ld2 + float(np.mean(np.sum(z21 * z21, axis=0)))) / float(dim))
        )
        if nll < best_nll:
            best_nll = float(nll)
            best_eta = et

    s_full = _sym((E_va.T @ E_va) / float(max(n_va, 1)))
    d_full = np.diag(np.diag(s_full))
    sig_fin = _sym((1.0 - best_eta) * s_full + best_eta * d_full) + eye_d
    return sig_fin, best_eta


def fit_and_eval_ridge_arm(
    arm_name: str,
    obs_pre: np.ndarray,
    st_pre_held: np.ndarray,
    mu_h: np.ndarray,
    donor_stds: list[np.ndarray],
    donor_stop: int,
    anchor_idx: np.ndarray,
    n_anc_full: int,
    obs_win: np.ndarray,
    st_held_win: np.ndarray,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    stride: int,
    eval_joint_ph5: bool = True,
) -> dict[str, Any]:
    """Fit DR1..DR4 strictly causally on [0, b) and evaluate on identical M5 targets."""
    lags = 1 if "Lag1" in arm_name else 3
    use_loco = "LOCO" in arm_name
    idx = np.asarray(anchor_idx, dtype=np.int64)
    obs_pre_sub = obs_pre[:, idx]
    obs_win_sub = obs_win[:, idx]
    y_pre_c = st_pre_held - mu_h[None, :]
    n_held = int(mu_h.size)
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(gap_iv[1])
    ev0, ev1 = int(eval_iv[0]), int(eval_iv[1])

    need_hs = sorted(set((0,) + e3c.M5_FORECAST_HORIZONS + (tuple(range(1, e3c.M5_JOINT_PH + 1)) if eval_joint_ph5 else ())))
    w_by_h: dict[int, np.ndarray] = {}
    meta_by_h: dict[str, dict[str, float]] = {}
    err_va_by_h: dict[int, np.ndarray] = {}
    t_va_by_h: dict[int, np.ndarray] = {}

    for h in need_hs:
        w_pop = _fit_ridge_prior_w(donor_stds, donor_stop, idx, n_anc_full, lags, h) if use_loco else None
        wf, bl, bwp, eva, tva = _fit_ridge_h(obs_pre_sub, y_pre_c, lags, h, w_pop)
        w_by_h[h] = wf
        err_va_by_h[h] = eva
        t_va_by_h[h] = tva
        if h in (0, 1, 5, 10, 15):
            meta_by_h[str(h)] = {"lam": bl, "w_pop": bwp}

    # h=0 concurrent online_r_real
    t_on = np.arange(s0, s1, dtype=np.int64)
    pred_on = mu_h[None, :] + _design_from_obs(obs_win_sub, t_on, lags) @ w_by_h[0]
    online_r_real = float(np.mean(np.square(st_held_win[s0:s1] - pred_on)))

    # Open-loop forecasting h in (1, 5, 10, 15) on identical origins np.arange(s0, s1 - h, stride)
    fc_mse: dict[str, float] = {}
    for h in e3c.M5_FORECAST_HORIZONS:
        orig_h = np.arange(s0, s1 - int(h), stride, dtype=np.int64)
        pred_h = mu_h[None, :] + _design_from_obs(obs_win_sub, orig_h, lags) @ w_by_h[h]
        fc_mse[str(h)] = float(np.mean(np.square(st_held_win[orig_h + int(h)] - pred_h)))

    # 30-frame blackout_during_mse: hold_last & prefix_mean
    last_pred = mu_h[None, :] + _design_from_obs(obs_win_sub, np.array([g0 - 1], dtype=np.int64), lags) @ w_by_h[0]
    blk_truth = st_held_win[g0:g1]
    blk_hold_last = float(np.mean(np.square(blk_truth - last_pred)))
    blk_prefix_mean = float(np.mean(np.square(blk_truth - mu_h[None, :])))

    # post_blackout_eval_mse (strictly causal: zero peek into [g0, ev0))
    X_post = _design_post_blackout(obs_win_sub, ev0, ev1, lags)
    pred_post = mu_h[None, :] + X_post @ w_by_h[0]
    post_mse = float(np.mean(np.square(st_held_win[ev0:ev1] - pred_post)))

    out: dict[str, Any] = {
        "online_r_real": online_r_real,
        "forecast_mse_h": fc_mse,
        "blackout_during_mse_hold_last": blk_hold_last,
        "blackout_during_mse_prefix_mean": blk_prefix_mean,
        "gap30_r_real": post_mse,
        "ridge_meta": meta_by_h,
    }

    if eval_joint_ph5:
        ph = e3c.M5_JOINT_PH
        # Align common prefix-val origins for h=1..ph (all t_va_by_h[ph])
        t_common = t_va_by_h[ph]
        va_blks = []
        for h in range(1, ph + 1):
            t_h = t_va_by_h[h]
            start_off = int(t_common[0] - t_h[0])
            va_blks.append(err_va_by_h[h][start_off : start_off + t_common.size])
        E_va = np.hstack(va_blks)  # (N_va, ph * n_held)
        sig_p, eta_sel = _select_shrunk_cov(E_va)
        L_p = np.linalg.cholesky(sig_p)
        ld_p = 2.0 * float(np.sum(np.log(np.diag(L_p))))
        sd_p = np.sqrt(np.maximum(np.diag(sig_p), 1.0e-18))

        orig_5 = np.arange(s0, s1 - ph, stride, dtype=np.int64)
        nlls, c90s = [], []
        X_o5 = _design_from_obs(obs_win_sub, orig_5, lags)
        preds_5 = [mu_h[None, :] + X_o5 @ w_by_h[h] for h in range(1, ph + 1)]
        for k_i, o_t in enumerate(orig_5):
            o_i = int(o_t)
            mean_seq = np.vstack([preds_5[h - 1][k_i] for h in range(1, ph + 1)])
            err_v = (st_held_win[o_i + 1 : o_i + ph + 1] - mean_seq).ravel()
            z = np.linalg.solve(L_p, err_v)
            nlls.append(0.5 * (math.log(2.0 * math.pi) + (ld_p + float(np.dot(z, z))) / float(err_v.size)))
            c90s.append(float(np.mean(np.abs(err_v) <= 1.6448536269514722 * sd_p)))

        out["spon_joint_nll_ph5"] = float(np.mean(nlls))
        out["spon_cov90_ph5"] = float(np.mean(c90s))
        out["cov_shrink_eta"] = float(eta_sel)
        out["cov_min_eig"] = float(np.linalg.eigvalsh(sig_p)[0])
    return out


def eval_ssm_for_m5(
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
    stride: int,
) -> dict[str, Any]:
    """Evaluate SSM (base or AR1 augmented) on exact same M5 targets & origins as Direct Ridge."""
    idx = np.asarray(anchor_idx, dtype=np.int64)
    n_held = int(c_held.shape[0])
    s0, s1 = int(spon_iv[0]), int(spon_iv[1])
    g0, g1 = int(gap_iv[0]), int(gap_iv[1])
    ev0, ev1 = int(eval_iv[0]), int(eval_iv[1])
    gap_len = g1 - g0
    ev_len = ev1 - ev0
    obs_sub = obs_win[:, idx]
    c_sub = c_obs_full[idx]
    r_sub = r_mat_full[np.ix_(idx, idx)]
    r_held = float(r_d1) * np.eye(n_held, dtype=np.float64)

    f_cont = e3n.run_kalman_general_e3(obs_sub, a_m, q_m, c_sub, r_sub)
    bmask = np.zeros(ev1 - g0, dtype=bool)
    bmask[:gap_len] = True
    f_gap = e3n.run_kalman_general_e3(
        obs_sub[g0:ev1], a_m, q_m, c_sub, r_sub, blackout_mask=bmask,
        m_init=f_cont["m"][g0 - 1], p_init=f_cont["p"][g0 - 1],
    )
    recon = mu_h[None, :] + f_cont["m"][s0:s1] @ c_held.T
    online_r_real = float(np.mean(np.square(st_held_win[s0:s1] - recon)))

    fc_mse: dict[str, float] = {}
    for h in e3c.M5_FORECAST_HORIZONS:
        orig_h = np.arange(s0, s1 - int(h), stride, dtype=np.int64)
        pred_h = zsm.forecast_rollout(f_cont["m"], a_m, c_held, mu_h, orig_h, [int(h)])[int(h)]
        fc_mse[str(h)] = float(np.mean(np.square(st_held_win[orig_h + int(h)] - pred_h)))

    blk_pred = mu_h[None, :] + f_gap["m"][:gap_len] @ c_held.T
    blk_mse = float(np.mean(np.square(st_held_win[g0:g1] - blk_pred)))
    post_pred = mu_h[None, :] + f_gap["m"][-ev_len:] @ c_held.T
    post_mse = float(np.mean(np.square(st_held_win[ev0:ev1] - post_pred)))

    ph = e3c.M5_JOINT_PH
    _, ca_blocks = zrhm.path_cov_components(a_m, c_held, ph)
    sig_q = zrhm.path_cov_q_block(ca_blocks, q_m, ph)
    orig_5 = np.arange(s0, s1 - ph, stride, dtype=np.int64)
    preds_5 = zsm.forecast_rollout(f_cont["m"], a_m, c_held, mu_h, orig_5, range(1, ph + 1))
    nlls, c90s = [], []
    rng_dummy = np.zeros((2, 2, ph * n_held), dtype=np.float64)
    for k_i, o_t in enumerate(orig_5):
        o_i = int(o_t)
        mean_seq = np.vstack([preds_5[s][k_i] for s in range(1, ph + 1)])
        err_seq = st_held_win[o_i + 1 : o_i + ph + 1] - mean_seq
        sig_init = zrhm.path_cov_init_block(ca_blocks, f_cont["p"][o_i], r_held, ph)
        sig_p = _sym(sig_init + sig_q)
        nll_v, _, c90_v, _, _ = rsm._gaussian_path_nll_es_cov90(err_seq, sig_p, rng_dummy)
        nlls.append(nll_v)
        c90s.append(c90_v)

    return {
        "online_r_real": online_r_real,
        "forecast_mse_h": fc_mse,
        "blackout_during_mse": blk_mse,
        "gap30_r_real": post_mse,
        "spon_joint_nll_ph5": float(np.mean(nlls)),
        "spon_cov90_ph5": float(np.mean(c90s)),
    }


def evaluate_m5_window(
    obs_win: np.ndarray,
    st_held_win: np.ndarray,
    mu_h: np.ndarray,
    fit: dict[str, Any],
    nm: dict[str, Any],
    donor_stds: list[np.ndarray],
    donor_stop: int,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    stride: int,
) -> dict[str, Any]:
    """Run full M5 Ridge-Fair comparison across k in (8, 16, 24, 32, 38)."""
    a_c2 = fit["a_c2"]
    q_c2 = fit["q_c2_opt"]
    c_anc = fit["c_all_anc"]
    c_held = fit["c_held_aug"]
    r_d1 = float(fit["r_d1"])
    n_anc = int(fit["n_anc"])
    obs_pre = fit["obs_pre"]
    st_pre_held = fit["st_pre"][:, n_anc:]
    task_order = fit["task_order"]
    mods = nm["models"]

    out: dict[str, Any] = {a: {} for a in (e3c.M5_RIDGE_ARMS + e3c.M5_SSM_ARMS)}
    for kk in e3c.M5_K_GRID:
        ks = str(kk)
        sub = np.arange(n_anc, dtype=np.int64) if kk == n_anc else np.asarray(task_order[:kk], dtype=np.int64)
        for ra in e3c.M5_RIDGE_ARMS:
            out[ra][ks] = fit_and_eval_ridge_arm(
                ra, obs_pre, st_pre_held, mu_h, donor_stds, donor_stop, sub, n_anc,
                obs_win, st_held_win, spon_iv, gap_iv, eval_iv, stride, eval_joint_ph5=True,
            )
        out["SSM_A0"][ks] = eval_ssm_for_m5(obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R0_A0"]["r_mat"], c_held, r_d1, spon_iv, gap_iv, eval_iv, stride)
        out["SSM_A3_cap10"][ks] = eval_ssm_for_m5(obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, nm["r_a3_cap10"], c_held, r_d1, spon_iv, gap_iv, eval_iv, stride)
        out["SSM_A3_ext"][ks] = eval_ssm_for_m5(obs_win, st_held_win, mu_h, sub, a_c2, q_c2, c_anc, mods["R2_Diag_Het"]["r_mat"], c_held, r_d1, spon_iv, gap_iv, eval_iv, stride)

        r5 = mods["R5_AR1_Colored"]
        se5 = e3n.build_ar1_sig_eta(r5["d_v_full"][sub], r5["phi_vec"][sub], None, 0.0)
        at5, qt5, cot5, cht5, rt5 = e3n.build_ar1_augmented_model(a_c2, q_c2, c_anc[sub], c_held, r5["phi_vec"][sub], se5)
        out["SSM_R5_AR1"][ks] = eval_ssm_for_m5(
            obs_win[:, sub], st_held_win, mu_h, np.arange(len(sub), dtype=np.int64),
            at5, qt5, cot5, rt5, cht5, r_d1, spon_iv, gap_iv, eval_iv, stride,
        )

        r6 = mods["R6_AR1_ShrinkCorr"]
        se6 = e3n.build_ar1_sig_eta(r6["d_v_full"][sub], r6["phi_vec"][sub], nm["corr_emp"][np.ix_(sub, sub)], float(r6["gamma"]))
        at6, qt6, cot6, cht6, rt6 = e3n.build_ar1_augmented_model(a_c2, q_c2, c_anc[sub], c_held, r6["phi_vec"][sub], se6)
        out["SSM_R6_AR1_ShrinkCorr"][ks] = eval_ssm_for_m5(
            obs_win[:, sub], st_held_win, mu_h, np.arange(len(sub), dtype=np.int64),
            at6, qt6, cot6, rt6, cht6, r_d1, spon_iv, gap_iv, eval_iv, stride,
        )
    return out


# ---------------------------------------------------------------------------
# M6: Route-Stability (7 causal selectors x 2 backbones x 3 future HE4 windows)
# ---------------------------------------------------------------------------


def _eval_prefix_val_held_mse_bank(
    obs_pre: np.ndarray,
    st_held_pre: np.ndarray,
    mu_h: np.ndarray,
    orders: dict[str, list[int]],
    cands: list[str],
    a_c2: np.ndarray,
    q_c2: np.ndarray,
    c_anc: np.ndarray,
    r_mat: np.ndarray,
    c_held: np.ndarray,
    val_k: int,
    val_win: tuple[int, int],
) -> dict[str, float]:
    w0, w1 = int(val_win[0]), int(val_win[1])
    out: dict[str, float] = {}
    for nm in cands:
        sub = [int(x) for x in orders[nm][:val_k]]
        f_o = e3n.run_kalman_general_e3(obs_pre[:w1, sub], a_c2, q_c2, c_anc[sub], r_mat[np.ix_(sub, sub)])
        pred = mu_h[None, :] + f_o["m"][w0:w1] @ c_held.T
        out[nm] = float(np.mean(np.square(st_held_pre[w0:w1] - pred)))
    return out


def _eval_prefix_obs_mse_bank(
    obs_seq: np.ndarray,
    orders: dict[str, list[int]],
    cands: list[str],
    a_c2: np.ndarray,
    q_c2: np.ndarray,
    c_anc: np.ndarray,
    r_mat: np.ndarray,
    c0_cov: np.ndarray,
    val_k: int,
    val_win: tuple[int, int],
) -> dict[str, float]:
    cache: dict[tuple[int, ...], float] = {}
    out: dict[str, float] = {}
    for nm in cands:
        sub_k = tuple(int(x) for x in orders[nm][:val_k])
        if sub_k not in cache:
            cache[sub_k] = c5m._prefix_prediction_mse(
                obs_seq[: int(val_win[1])], list(sub_k), a_c2, q_c2, c_anc, r_mat, c0_cov, val_win
            )
        out[nm] = float(cache[sub_k])
    return out


def _select_split_agree(mses_h1: dict[str, float], mses_h2: dict[str, float], cands: list[str], delta: float) -> str:
    s1 = c5m._select_validation(cands, mses_h1, delta)
    s2 = c5m._select_validation(cands, mses_h2, delta)
    c1, c2 = str(s1["chosen"]), str(s2["chosen"])
    if c1 == c2 and c1 != "std_riccati":
        return c1
    return "std_riccati"


def _derive_pinfo_for_backbone(
    fit: dict[str, Any],
    r_mat: np.ndarray,
    cond_idx: int,
    skey: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    om_dp, om_psd = c2m.estimate_causal_prefix_omega(fit["obs_pre"], fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], r_mat, warmup=10)
    c0 = c2m._compute_post_gap_c0(fit["a_c2"], fit["q_c2_opt"], fit["c_all_anc"], r_mat, gap_len=30)
    fitted_shim = {
        "n_anc": int(fit["n_anc"]),
        "fitted_slices": {
            skey: {
                "a_c2": fit["a_c2"],
                "q_c2_opt": fit["q_c2_opt"],
                "c_all_anc": fit["c_all_anc"],
                "r_a3": r_mat,
                "task_order": fit["task_order"],
                "obs_anc_spon": fit["obs_pre"],
            }
        },
    }
    derived_shim = {
        skey: {
            "w_task": fit["w_task"],
            e3c.BACKBONE_NAME: {"c0_cov": c0, "om_diag_pos": om_dp, "om_psd": om_psd},
        }
    }
    pinfo = c5m.derive_policy_inputs(fitted_shim, derived_shim, protocol, int(cond_idx), skey, obs_anc_spon_override=fit["obs_pre"])
    return {"pinfo": pinfo, "c0_cov": c0}


def evaluate_m6_slice(
    fit: dict[str, Any],
    nm: dict[str, Any],
    obs_pri: np.ndarray,
    st_held_pri: np.ndarray,
    obs_tail: np.ndarray,
    st_held_tail: np.ndarray,
    mu_h: np.ndarray,
    cond_idx: int,
    skey: str,
    protocol: dict[str, Any],
    pri_ivs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    tail_ivs: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    ph: int,
    stride: int,
    prob_normals_pri: dict[int, np.ndarray],
    prob_normals_tail: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Evaluate M6 Route-Stability across 2 backbones, 7 causal rules, and 3 future windows."""
    a_c2 = fit["a_c2"]
    q_c2 = fit["q_c2_opt"]
    c_anc = fit["c_all_anc"]
    c_held = fit["c_held_aug"]
    r_d1 = float(fit["r_d1"])
    obs_pre = fit["obs_pre"]
    st_held_pre = fit["st_pre"][:, fit["n_anc"] :]
    b_len = int(fit["b"])
    val_k = e3c.M6_VAL_K
    cands = ["std_riccati", "joint_est_sync", "rotating_static", "consensus"]
    cands_a1 = ["std_riccati", "joint_est_sync", "rotating_static"]
    mid = (20 + b_len) // 2

    out: dict[str, Any] = {}
    for bb_name in e3c.M6_BACKBONES:
        r_mat = nm["r_a3_cap10"] if bb_name == "S3_e1_cap10" else nm["models"]["R2_Diag_Het"]["r_mat"]
        if bb_name == "S3_e1_cap10" and fit["pinfo_cap10"] is not None:
            pinfo = fit["pinfo_cap10"]
            c0 = fit["c0_cov_cap10"]
        else:
            dv = _derive_pinfo_for_backbone(fit, r_mat, cond_idx, skey, protocol)
            pinfo = dv["pinfo"]
            c0 = dv["c0_cov"]

        orders = pinfo["orders"]
        m_s40 = _eval_prefix_obs_mse_bank(obs_pre, orders, cands_a1, a_c2, q_c2, c_anc, r_mat, c0, val_k, (20, 60))
        m_lng = _eval_prefix_obs_mse_bank(obs_pre, orders, cands, a_c2, q_c2, c_anc, r_mat, c0, val_k, (20, b_len))
        m_h1 = _eval_prefix_obs_mse_bank(obs_pre, orders, cands, a_c2, q_c2, c_anc, r_mat, c0, val_k, (20, mid))
        m_h2 = _eval_prefix_obs_mse_bank(obs_pre, orders, cands, a_c2, q_c2, c_anc, r_mat, c0, val_k, (mid, b_len))
        m_hld = _eval_prefix_val_held_mse_bank(obs_pre, st_held_pre, mu_h, orders, cands, a_c2, q_c2, c_anc, r_mat, c_held, val_k, (b_len // 2, b_len))

        chosen = {
            "R_A0_std": "std_riccati",
            "R_A2_js": "joint_est_sync",
            "R_A1_e1_short40": str(c5m._select_validation(cands_a1, m_s40, e3c.M6_DELTA_DEFAULT)["chosen"]),
            "R_A1_long": str(c5m._select_validation(cands, m_lng, e3c.M6_DELTA_DEFAULT)["chosen"]),
            "R_A1_strict_margin": str(c5m._select_validation(cands, m_lng, e3c.M6_DELTA_STRICT)["chosen"]),
            "R_A1_split_agree": _select_split_agree(m_h1, m_h2, cands, e3c.M6_DELTA_SPLIT),
            "R_A1_held_val": str(c5m._select_validation(cands, m_hld, e3c.M6_DELTA_DEFAULT)["chosen"]),
        }

        # 3 disjoint future-window selections (HE4 cross-window drift diagnostic)
        m_f_pri = _eval_prefix_obs_mse_bank(obs_pri, orders, cands, a_c2, q_c2, c_anc, r_mat, c0, val_k, (180, 260))
        m_f_tw = _eval_prefix_obs_mse_bank(obs_tail, orders, cands, a_c2, q_c2, c_anc, r_mat, c0, val_k, (20, 60))
        m_f_tm = _eval_prefix_obs_mse_bank(obs_tail, orders, cands, a_c2, q_c2, c_anc, r_mat, c0, val_k, (80, 120))
        he4_3w = {
            "primary_180_260": str(c5m._select_validation(cands, m_f_pri, e3c.M6_DELTA_DEFAULT)["chosen"]),
            "tail_warmup_320_360": str(c5m._select_validation(cands, m_f_tw, e3c.M6_DELTA_DEFAULT)["chosen"]),
            "tail_mirror_380_420": str(c5m._select_validation(cands, m_f_tm, e3c.M6_DELTA_DEFAULT)["chosen"]),
        }

        # Evaluate all 4 bank orders on primary & tail across k in (16, 24, 32)
        bank_pri: dict[str, dict[str, dict[str, float]]] = {c: {} for c in cands}
        bank_tail: dict[str, dict[str, dict[str, float]]] = {c: {} for c in cands}
        for c in cands:
            for kk in e3c.M6_K_GRID:
                ks = str(kk)
                sub = np.asarray(orders[c][:kk], dtype=np.int64)
                bank_pri[c][ks] = e3n.eval_ssm_subset_e3(
                    obs_pri, st_held_pri, mu_h, sub, a_c2, q_c2, c_anc, r_mat, c_held, r_d1,
                    pri_ivs[0], pri_ivs[1], pri_ivs[2], ph, stride, prob_normals_pri, eval_prob=True,
                )
                bank_tail[c][ks] = e3n.eval_ssm_subset_e3(
                    obs_tail, st_held_tail, mu_h, sub, a_c2, q_c2, c_anc, r_mat, c_held, r_d1,
                    tail_ivs[0], tail_ivs[1], tail_ivs[2], ph, stride, prob_normals_tail, eval_prob=True,
                )

        rules_pri: dict[str, dict[str, Any]] = {}
        rules_tail: dict[str, dict[str, Any]] = {}
        for rname in e3c.M6_RULES:
            ch = chosen[rname]
            rules_pri[rname] = {ks: bank_pri[ch][ks] for ks in [str(k) for k in e3c.M6_K_GRID]}
            rules_tail[rname] = {ks: bank_tail[ch][ks] for ks in [str(k) for k in e3c.M6_K_GRID]}

        oracle_pri = {str(k): min(cands, key=lambda c: bank_pri[c][str(k)]["online_r_real"]) for k in e3c.M6_K_GRID}
        oracle_tail = {str(k): min(cands, key=lambda c: bank_tail[c][str(k)]["online_r_real"]) for k in e3c.M6_K_GRID}

        out[bb_name] = {
            "chosen": chosen,
            "he4_3win": he4_3w,
            "bank_primary": bank_pri,
            "bank_tail": bank_tail,
            "rules_primary": rules_pri,
            "rules_tail": rules_tail,
            "oracle_best_online_primary": oracle_pri,
            "oracle_best_online_tail": oracle_tail,
            "stab_jaccard_consensus_loo": float(pinfo["stability"]["stab_jaccard_consensus_loo"]),
        }
    return out

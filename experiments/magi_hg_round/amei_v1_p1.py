"""AMEI v1 fixed-parameter Softplus-NB P1 admission diagnostics.

Runs only after all P0 entry gates pass.  Uses fixed latent dynamics/decoder
parameters recovered by the read-only Bridge reconstruction, solves a
training-only mean-matched Softplus intercept and training-only NB dispersion
r_i (frozen at test origins), then evaluates four admission checks:

* P1-MARGINAL  stationary marginal predictive NLL / tails / corrected PIT
* P1-MOMENTS   analytic stationary joint moments vs same-model MC and held-out
* P1-FREEGEN   autonomous long-generation using stationary fixed parameters
* P1-IDENT     r train/validation profiles plus A/Q/b sensitivity

No old P1 fit function is imported or used as a correctness reference.
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize_scalar

from experiments.magi_hg_round import amei_v1_common as A
from experiments.magi_hg_round import amei_v1_moments as M
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_common as R

MODULE = "experiments.magi_hg_round.amei_v1_p1"
SCHEMA = "magi_hg.amei_v1.p1.v1"
OUT_PATH = "results/magi_hg/amei_v1_p1.json"
P1_GATES = ("P1-MARGINAL", "P1-MOMENTS", "P1-FREEGEN", "P1-IDENT")

DEFAULTS = {
    "fit_start": 0,
    "fit_end": int(B.FIT_BINS),
    "eval_start": int(B.FIT_BINS),
    "eval_end": int(B.TOTAL_BINS),
    "moment_horizon": 4,
    "moment_mc_draws": 4096,
    "moment_gh_order": 24,
    "eval_gh_order": 128,
    "r_gh_order": 64,
    "r_bounds": [0.01, 1e6],
    "r_profile_grid_count": 9,
    "free_steps": int(B.TOTAL_BINS - B.FIT_BINS),
    "free_draws": 16,
    "sensitivity_b_shift": 0.05,
    "sensitivity_scale": 0.05,
    "marginal_pit_ks_max": 0.20,
    "marginal_mean_rel_mae_max": 0.50,
    "marginal_var_rel_mae_max": 1.00,
    "marginal_tail_abs_mae_max": 0.10,
    "moment_mc_rel_frob_max": 0.15,
    "moment_emp_rel_frob_max": 1.00,
    "moment_psd_tol": 1e-8,
    "freegen_mean_rel_mae_max": 0.50,
    "freegen_var_rel_mae_max": 1.00,
    "freegen_lag1_abs_max": 0.25,
    "freegen_tail_abs_mae_max": 0.10,
    "ident_profile_corr_median_min": 0.20,
    "ident_boundary_fraction_max": 0.25,
    "ident_sensitivity_min_abs_delta": 1e-8,
    "seed_prefix_marginal": "magi_hg.amei_v1.p1.marginal|",
    "seed_prefix_moment_mc": "magi_hg.amei_v1.p1.moment_mc|",
    "seed_prefix_free": "magi_hg.amei_v1.p1.free|",
}


def _cfg(proto: dict) -> dict:
    cfg = dict(DEFAULTS)
    over = proto.get("p1_admission", {})
    if isinstance(over, dict):
        for k, v in over.items():
            if k in cfg:
                cfg[k] = v
    return cfg


def _rel_frob(X, Y) -> float:
    return float(np.linalg.norm(np.asarray(X) - np.asarray(Y))
                 / max(np.linalg.norm(np.asarray(Y)), 1e-300))


def _safe_rel(x, ref):
    x = np.asarray(x, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return np.abs(x - ref) / np.maximum(np.abs(ref), 1.0)


def _r_nll(obs_col, b_i, v_i, r, order, dt):
    pred = A.mixture_predictive(
        "nb", "softplus", float(b_i), float(v_i), obs_col,
        r=float(r), order=int(order), dt=dt, need_tails=False)
    return float(np.mean(-pred["logpmf"]))


def _fit_r(obs_col, b_i, v_i, cfg, dt):
    lo, hi = [float(x) for x in cfg["r_bounds"]]
    log_lo, log_hi = math.log(lo), math.log(hi)
    grid = np.linspace(log_lo, log_hi, int(cfg["r_profile_grid_count"]))
    order = int(cfg["r_gh_order"])
    vals = [_r_nll(obs_col, b_i, v_i, math.exp(float(g)), order, dt) for g in grid]
    best = int(np.argmin(vals))
    left = float(grid[max(0, best - 1)])
    right = float(grid[min(len(grid) - 1, best + 1)])
    res = minimize_scalar(
        lambda x: _r_nll(obs_col, b_i, v_i, math.exp(float(x)), order, dt),
        bounds=(max(log_lo, left), min(log_hi, right)), method="bounded",
        options={"xatol": 1e-7, "maxiter": 80})
    r_hat = float(math.exp(float(res.x)))
    nll_hat = _r_nll(obs_col, b_i, v_i, r_hat, order, dt)
    strict_boundary = bool(r_hat <= lo * (1.0 + 1e-3) or r_hat >= hi * (1.0 - 1e-3))
    effective_boundary = bool(r_hat <= max(lo * 2.0, lo + 1e-12)
                             or r_hat >= hi * 0.5)
    return {
        "r_hat": r_hat,
        "train_nll_mean": float(nll_hat),
        "optimizer_success": bool(res.success),
        "optimizer_nit": int(getattr(res, "nit", -1)),
        "optimizer_message": str(res.message),
        "grid_log_r": [float(x) for x in grid],
        "grid_train_nll": [float(x) for x in vals],
        "strict_boundary_hit": strict_boundary,
        "effective_boundary_hit": effective_boundary,
    }


def _stationary_k4(A_mat, Pinf, C, H):
    k = A_mat.shape[0]
    m = C.shape[0]
    pows = [np.eye(k)]
    for _ in range(1, H):
        pows.append(pows[-1] @ A_mat)
    K4 = np.empty((1, H, H, m, m), dtype=np.float64)
    for h in range(H):
        for kk in range(H):
            if h >= kk:
                Czk = pows[h - kk] @ Pinf
            else:
                Czk = Pinf @ pows[kk - h].T
            K4[0, h, kk] = C @ Czk @ C.T
    return K4


def _simulate_cumulative(rng, A_mat, Pinf, Q, C, b, r, H, draws, dt):
    k = A_mat.shape[0]
    m = C.shape[0]
    L0 = np.linalg.cholesky(Pinf)
    Lq = np.linalg.cholesky(Q)
    z = rng.standard_normal((draws, k)) @ L0.T
    total = np.zeros((draws, m), dtype=np.float64)
    p_clip_count = 0
    for _ in range(H):
        lam = dt * A.softplus(z @ C.T + b[None, :])
        p_raw = r[None, :] / (r[None, :] + lam)
        p_clip_count += int(np.sum((p_raw < 1e-300) | (p_raw > 1.0 - 1e-12)))
        p = np.clip(p_raw, 1e-300, 1.0 - 1e-12)
        yy = rng.negative_binomial(
            np.broadcast_to(r[None, :], (draws, m)), p)
        total += yy
        z = z @ A_mat.T + rng.standard_normal((draws, k)) @ Lq.T
    return total, p_clip_count


def _simulate_free(rng, A_mat, Pinf, Q, C, b, r, steps, draws, dt):
    k = A_mat.shape[0]
    m = C.shape[0]
    L0 = np.linalg.cholesky(Pinf)
    Lq = np.linalg.cholesky(Q)
    z = rng.standard_normal((draws, k)) @ L0.T
    out = np.empty((draws, steps, m), dtype=np.float64)
    p_clip_count = 0
    for t in range(steps):
        lam = dt * A.softplus(z @ C.T + b[None, :])
        p_raw = r[None, :] / (r[None, :] + lam)
        p_clip_count += int(np.sum((p_raw < 1e-300) | (p_raw > 1.0 - 1e-12)))
        p = np.clip(p_raw, 1e-300, 1.0 - 1e-12)
        out[:, t, :] = rng.negative_binomial(
            np.broadcast_to(r[None, :], (draws, m)), p)
        z = z @ A_mat.T + rng.standard_normal((draws, k)) @ Lq.T
    return out, p_clip_count


def _tail_abs_mae(model_tail_by_thr, emp_counts, thresholds):
    diffs = []
    per_thr = {}
    for thr in thresholds:
        key = str(int(thr))
        p_model = np.asarray(model_tail_by_thr[key], dtype=np.float64)
        if p_model.ndim == 2:
            p_model = np.mean(p_model, axis=0)
        p_emp = np.mean(emp_counts >= float(thr), axis=0)
        d = np.abs(p_model - p_emp)
        diffs.extend(d.tolist())
        per_thr[key] = float(np.mean(d))
    return float(np.mean(diffs)), per_thr


def _lag1_series(x):
    # x: (..., T, m) -> column-wise lag1 autocorrelation averaged over leading axes
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None, ...]
    out = np.zeros(x.shape[-1], dtype=np.float64)
    for j in range(x.shape[-1]):
        vals = []
        for idx in range(x.shape[0]):
            v = x[idx, :, j]
            if np.std(v) > 0.0:
                vals.append(float(np.corrcoef(v[:-1], v[1:])[0, 1]))
        out[j] = float(np.mean(vals)) if vals else 0.0
    return out


def _marginal_pit(pred, obs, prefix, animal, dt_meta):
    T, m = obs.shape
    u = np.empty((T, m), dtype=np.float64)
    for t in range(T):
        for j in range(m):
            rng = np.random.default_rng(A.amei_seed(prefix, animal, t + 1, j))
            u[t, j] = rng.random()
    cdf_prev = np.asarray(pred["cdf_prev"], dtype=np.float64)
    pmf = np.asarray(pred["pmf"], dtype=np.float64)
    pit_raw = cdf_prev + u * pmf
    tol = 1e-12
    illegal = (pit_raw < -tol) | (pit_raw > 1.0 + tol)
    pit = np.clip(pit_raw, 0.0, 1.0)
    flat = np.sort(pit.reshape(-1))
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N)))
    return {
        "pit_mean": float(np.mean(flat)),
        "pit_var": float(np.var(flat)),
        "pit_ks": ks,
        "pit_min": float(flat[0]),
        "pit_max": float(flat[-1]),
        "pit_raw_min": float(np.min(pit_raw)),
        "pit_raw_max": float(np.max(pit_raw)),
        "pit_clipped_count": int(np.sum((pit_raw < 0.0) | (pit_raw > 1.0))),
        "pit_illegal_count": int(np.sum(illegal)),
        "pit_legal_before_clip": bool(not np.any(illegal)),
        "seed_prefix": prefix,
        "seed_parts": ["animal", "time_index", "probe_index"],
        "dt_meta": dt_meta,
    }


def _animal_run(animal, cfg, proto):
    t0 = time.time()
    dt = float(B.DT)
    cell = A.load_json(R.old_p0b_cell_path(animal))
    data = B.build_animal_arm_data(animal, cell)
    rec = data["rec"]
    fit_start, fit_end = int(cfg["fit_start"]), int(cfg["fit_end"])
    eval_start, eval_end = int(cfg["eval_start"]), int(cfg["eval_end"])
    Y_train = np.asarray(rec["hist_full"][fit_start:fit_end, B.PROBES], dtype=np.float64)
    Y_test = np.asarray(rec["hist_full"][eval_start:eval_end, B.PROBES], dtype=np.float64)
    A_fix = np.asarray(rec["A"], dtype=np.float64)
    Q_fix = 0.5 * (np.asarray(rec["Q_calc"], dtype=np.float64)
                   + np.asarray(rec["Q_calc"], dtype=np.float64).T)
    C_fix = np.asarray(rec["plugin_W"], dtype=np.float64)
    k = A_fix.shape[0]
    m = C_fix.shape[0]
    if A_fix.shape != (k, k) or Q_fix.shape != (k, k) or C_fix.shape != (m, k):
        raise RuntimeError(f"unexpected fixed parameter shapes for {animal}")
    eigA = np.linalg.eigvals(A_fix)
    spec_rad = float(np.max(np.abs(eigA)))
    eigQ = np.linalg.eigvalsh(Q_fix)
    Pinf = solve_discrete_lyapunov(A_fix, Q_fix)
    Pinf = 0.5 * (Pinf + Pinf.T)
    eigP = np.linalg.eigvalsh(Pinf)
    v = np.einsum("ik,kl,il->i", C_fix, Pinf, C_fix)
    v = np.asarray(v, dtype=np.float64)
    # Mean-match Softplus intercepts from the training window only, using
    # the same GH order as the predictive evaluation.
    b_hat, b_solve = A.solve_softplus_intercepts(
        np.mean(Y_train, axis=0), v, order=int(cfg["eval_gh_order"]), dt=dt)
    b_hat = np.asarray(b_hat, dtype=np.float64)

    # Training-only r_i estimation.
    r_rows = {}
    r_vec = []
    boundary_strict = 0
    boundary_eff = 0
    for ui, probe in enumerate(B.PROBES):
        obs_col = Y_train[:, ui:ui + 1]
        fit = _fit_r(obs_col, b_hat[ui], v[ui], cfg, dt)
        # Validation profile on the same log-r grid (not used in fitting).
        val_vals = [
            _r_nll(Y_test[:, ui:ui + 1], b_hat[ui], v[ui],
                   math.exp(float(lg)), int(cfg["r_gh_order"]), dt)
            for lg in fit["grid_log_r"]
        ]
        fit["grid_val_nll"] = [float(x) for x in val_vals]
        corr = float(np.corrcoef(fit["grid_train_nll"], val_vals)[0, 1])
        fit["profile_corr"] = corr
        fit["probe"] = int(probe)
        fit["used_eval_data"] = False
        r_rows[str(int(probe))] = fit
        r_vec.append(float(fit["r_hat"]))
        boundary_strict += int(fit["strict_boundary_hit"])
        boundary_eff += int(fit["effective_boundary_hit"])
    r_vec = np.asarray(r_vec, dtype=np.float64)

    # --- P1-MARGINAL: stationary marginal predictive on held-out window ---
    order_eval = int(cfg["eval_gh_order"])
    pred_test = A.mixture_predictive(
        "nb", "softplus", b_hat[None, :], v[None, :], Y_test,
        r=r_vec, order=order_eval, dt=dt, need_tails=True)
    pit = _marginal_pit(pred_test, Y_test, cfg["seed_prefix_marginal"],
                        animal, {"fit_start": fit_start, "fit_end": fit_end,
                                 "eval_start": eval_start, "eval_end": eval_end})
    pred_mean = np.mean(pred_test["mean"], axis=0)
    pred_var = np.mean(pred_test["var"], axis=0)
    emp_mean = np.mean(Y_test, axis=0)
    emp_var = np.var(Y_test, axis=0)
    mean_abs_rel = _safe_rel(pred_mean, emp_mean)
    var_abs_rel = _safe_rel(pred_var, emp_var)
    tail_mae, tail_per_thr = _tail_abs_mae(
        pred_test["tail_thresholds"], Y_test, A.TAIL_THRESHOLDS)
    marginal_checks = {
        "all_finite": bool(A.strict_finite(pred_test["logpmf"])
                           and A.strict_finite(pred_test["pmf"])
                           and A.strict_finite(pred_test["mean"])
                           and A.strict_finite(pred_test["var"])),
        "nll_mean": float(np.mean(-pred_test["logpmf"])),
        "pit_legal_before_clip": pit["pit_legal_before_clip"],
        "pit_clipped_count": pit["pit_clipped_count"],
        "pit_illegal_count": pit["pit_illegal_count"],
        "pit_ks": pit["pit_ks"],
        "pit_ks_pass": bool(pit["pit_ks"] <= float(cfg["marginal_pit_ks_max"])),
        "mean_rel_mae": float(np.mean(mean_abs_rel)),
        "mean_rel_mae_pass": bool(np.mean(mean_abs_rel)
                                  <= float(cfg["marginal_mean_rel_mae_max"])),
        "var_rel_mae": float(np.mean(var_abs_rel)),
        "var_rel_mae_pass": bool(np.mean(var_abs_rel)
                                 <= float(cfg["marginal_var_rel_mae_max"])),
        "tail_abs_mae": float(tail_mae),
        "tail_abs_mae_pass": bool(tail_mae
                                  <= float(cfg["marginal_tail_abs_mae_max"])),
        "tail_abs_mae_by_threshold": tail_per_thr,
        "pred_mean": [float(x) for x in pred_mean],
        "pred_var": [float(x) for x in pred_var],
        "emp_mean": [float(x) for x in emp_mean],
        "emp_var": [float(x) for x in emp_var],
        "pit": pit,
    }
    marginal_checks["pass"] = bool(
        marginal_checks["all_finite"]
        and marginal_checks["pit_legal_before_clip"]
        and marginal_checks["pit_clipped_count"] == 0
        and marginal_checks["pit_ks_pass"]
        and marginal_checks["mean_rel_mae_pass"]
        and marginal_checks["var_rel_mae_pass"]
        and marginal_checks["tail_abs_mae_pass"])

    # --- P1-MOMENTS: analytic stationary cumulative covariance vs MC/empirical ---
    H = int(cfg["moment_horizon"])
    K4 = _stationary_k4(A_fix, Pinf, C_fix, H)
    diag_err = float(np.max(np.abs(
        np.einsum("ohhii->ohi", K4) - np.broadcast_to(v[None, None, :], (1, H, m)))))
    a_h = np.broadcast_to(b_hat[None, None, :], (1, H, m)).copy()
    v_h = np.broadcast_to(v[None, None, :], (1, H, m)).copy()
    core = M.softplus_core(a_h, v_h, K4, order=int(cfg["moment_gh_order"]), dt=dt)
    S_analytic = M.conditional_cumulative_cov(core, r=r_vec)
    mean_analytic = np.mean(np.sum(core["m1"], axis=1), axis=0)
    rng_mc = np.random.default_rng(
        A.amei_seed(cfg["seed_prefix_moment_mc"], animal))
    Ycum_mc, p_clip_mc = _simulate_cumulative(
        rng_mc, A_fix, Pinf, Q_fix, C_fix, b_hat, r_vec, H,
        int(cfg["moment_mc_draws"]), dt)
    mean_mc = np.mean(Ycum_mc, axis=0)
    S_mc = np.cov(Ycum_mc, rowvar=False, bias=True)
    n_win = Y_test.shape[0] // H
    Ycum_emp = Y_test[:n_win * H].reshape(n_win, H, m).sum(axis=1)
    S_emp = np.cov(Ycum_emp, rowvar=False, bias=True)
    mean_emp = np.mean(Ycum_emp, axis=0)
    min_eig_analytic = float(np.min(np.linalg.eigvalsh(
        0.5 * (S_analytic + S_analytic.T))))
    min_eig_mc = float(np.min(np.linalg.eigvalsh(0.5 * (S_mc + S_mc.T))))
    rel_mc = _rel_frob(S_analytic, S_mc)
    rel_emp = _rel_frob(S_analytic, S_emp)
    mean_rel_mc = float(np.mean(_safe_rel(mean_analytic, mean_mc)))
    mean_rel_emp = float(np.mean(_safe_rel(mean_analytic, mean_emp)))
    moment_checks = {
        "horizon": H,
        "empirical_windows": int(n_win),
        "gh_order": int(cfg["moment_gh_order"]),
        "mc_draws": int(cfg["moment_mc_draws"]),
        "nb_p_clip_count": int(p_clip_mc),
        "diag_variance_max_abs_diff": diag_err,
        "rho_clip_count": int(core["rho_clip_count"]),
        "max_abs_rho_excess": float(core["max_abs_rho_excess"]),
        "analytic_min_eig": min_eig_analytic,
        "analytic_psd": bool(min_eig_analytic >= -float(cfg["moment_psd_tol"])),
        "mc_min_eig": min_eig_mc,
        "analytic_vs_mc_rel_frob": float(rel_mc),
        "analytic_vs_mc_rel_frob_pass": bool(
            rel_mc <= float(cfg["moment_mc_rel_frob_max"])),
        "analytic_vs_emp_rel_frob": float(rel_emp),
        "analytic_vs_emp_rel_frob_pass": bool(
            rel_emp <= float(cfg["moment_emp_rel_frob_max"])),
        "mean_vs_mc_rel_mae": mean_rel_mc,
        "mean_vs_emp_rel_mae": mean_rel_emp,
        "analytic_mean": [float(x) for x in mean_analytic],
        "mc_mean": [float(x) for x in mean_mc],
        "emp_mean": [float(x) for x in mean_emp],
        "analytic_cov": [[float(x) for x in row] for row in S_analytic],
        "mc_cov": [[float(x) for x in row] for row in S_mc],
        "emp_cov": [[float(x) for x in row] for row in S_emp],
        "core_all_finite": bool(core["all_finite"]),
        "nb_p_clip_count": int(p_clip_mc),
    }
    moment_checks["pass"] = bool(
        moment_checks["core_all_finite"]
        and diag_err <= 1e-8
        and moment_checks["nb_p_clip_count"] == 0
        and moment_checks["rho_clip_count"] == 0
        and moment_checks["analytic_psd"]
        and moment_checks["analytic_vs_mc_rel_frob_pass"]
        and moment_checks["analytic_vs_emp_rel_frob_pass"])

    # --- P1-FREEGEN: autonomous long-range generation from stationary fixed params ---
    rng_free = np.random.default_rng(
        A.amei_seed(cfg["seed_prefix_free"], animal))
    steps = int(cfg["free_steps"])
    draws = int(cfg["free_draws"])
    gen, p_clip_free = _simulate_free(
        rng_free, A_fix, Pinf, Q_fix, C_fix, b_hat, r_vec, steps, draws, dt)
    flat = gen.reshape(-1, m)
    gen_mean = np.mean(flat, axis=0)
    gen_var = np.var(flat, axis=0)
    gen_cov = np.cov(flat, rowvar=False, bias=True)
    gen_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (gen_cov + gen_cov.T))))
    gen_lag1 = _lag1_series(gen)
    emp_lag1 = _lag1_series(Y_test[None, ...])
    gen_mean_rel = float(np.mean(_safe_rel(gen_mean, emp_mean)))
    gen_var_rel = float(np.mean(_safe_rel(gen_var, emp_var)))
    gen_lag1_abs = float(np.mean(np.abs(gen_lag1 - emp_lag1)))
    gen_tail_mae, gen_tail_by_thr = _tail_abs_mae(
        {str(int(k)): [np.mean(flat >= float(k), axis=0)] for k in A.TAIL_THRESHOLDS},
        Y_test, A.TAIL_THRESHOLDS)
    free_checks = {
        "steps": steps,
        "draws": draws,
        "all_finite": bool(A.strict_finite(gen)),
        "nb_p_clip_count": int(p_clip_free),
        "gen_cov_min_eig": gen_min_eig,
        "gen_cov_psd": bool(gen_min_eig >= -float(cfg["moment_psd_tol"])),
        "mean_rel_mae": gen_mean_rel,
        "mean_rel_mae_pass": bool(gen_mean_rel
                                  <= float(cfg["freegen_mean_rel_mae_max"])),
        "var_rel_mae": gen_var_rel,
        "var_rel_mae_pass": bool(gen_var_rel
                                 <= float(cfg["freegen_var_rel_mae_max"])),
        "lag1_abs_mean": gen_lag1_abs,
        "lag1_abs_max": float(np.max(np.abs(gen_lag1 - emp_lag1))),
        "lag1_abs_pass": bool(gen_lag1_abs
                              <= float(cfg["freegen_lag1_abs_max"])),
        "tail_abs_mae": gen_tail_mae,
        "tail_abs_mae_pass": bool(gen_tail_mae
                                  <= float(cfg["freegen_tail_abs_mae_max"])),
        "tail_abs_mae_by_threshold": gen_tail_by_thr,
        "gen_mean": [float(x) for x in gen_mean],
        "gen_var": [float(x) for x in gen_var],
        "gen_lag1": [float(x) for x in gen_lag1],
        "emp_lag1": [float(x) for x in emp_lag1],
        "uses_conditional_prefix": False,
        "seed_prefix": cfg["seed_prefix_free"],
    }
    free_checks["pass"] = bool(
        free_checks["all_finite"]
        and free_checks["nb_p_clip_count"] == 0
        and free_checks["gen_cov_psd"]
        and free_checks["mean_rel_mae_pass"]
        and free_checks["var_rel_mae_pass"]
        and free_checks["lag1_abs_pass"]
        and free_checks["tail_abs_mae_pass"])

    # --- P1-IDENT: train/val r profiles, boundary diagnostics, A/Q/b sensitivity ---
    prof_corr = np.asarray([r_rows[str(int(p))]["profile_corr"] for p in B.PROBES],
                           dtype=np.float64)
    profile_corr_median = float(np.nanmedian(prof_corr)) if np.any(np.isfinite(prof_corr)) else 0.0
    profile_all_finite = bool(np.all(np.isfinite(prof_corr)))
    profile_corr_ok = bool(profile_all_finite
                           and profile_corr_median
                           >= float(cfg["ident_profile_corr_median_min"]))
    boundary_fraction = float(boundary_eff / len(B.PROBES))
    boundary_ok = bool(boundary_fraction
                       <= float(cfg["ident_boundary_fraction_max"]))
    # Sensitivity of held-out marginal NLL to A/Q/b perturbations on a
    # deterministic stride subsample to keep the check bounded in runtime.
    stride = max(1, Y_test.shape[0] // 28)
    Y_sens = Y_test[::stride]
    base_pred = A.mixture_predictive(
        "nb", "softplus", b_hat[None, :], v[None, :], Y_sens,
        r=r_vec, order=min(64, order_eval), dt=dt, need_tails=False)
    base_nll = float(np.mean(-base_pred["logpmf"]))
    sens_rows = {}
    sens_finite = True
    sens_nonflat = True
    scale = float(cfg["sensitivity_scale"])
    bshift = float(cfg["sensitivity_b_shift"])
    for label, mode, factor in (
        ("A_plus", "A", 1.0 + scale),
        ("A_minus", "A", 1.0 - scale),
        ("Q_plus", "Q", 1.0 + scale),
        ("Q_minus", "Q", 1.0 - scale),
        ("b_plus", "b", bshift),
        ("b_minus", "b", -bshift),
    ):
        A_p = A_fix * factor if mode == "A" else A_fix
        Q_p = Q_fix * factor if mode == "Q" else Q_fix
        b_p = b_hat + factor if mode == "b" else b_hat
        if mode in ("A", "Q"):
            P_p = solve_discrete_lyapunov(A_p, Q_p)
        else:
            P_p = Pinf
        P_p = 0.5 * (P_p + P_p.T)
        eigP_p = np.linalg.eigvalsh(P_p)
        spec_p = float(np.max(np.abs(np.linalg.eigvals(A_p))))
        v_p = np.einsum("ik,kl,il->i", C_fix, P_p, C_fix)
        finite_ok = bool(np.all(np.isfinite(v_p)) and np.all(np.isfinite(P_p))
                         and np.all(eigP_p > 0.0) and spec_p < 1.0)
        if finite_ok:
            pr = A.mixture_predictive(
                "nb", "softplus", b_p[None, :], v_p[None, :], Y_sens,
                r=r_vec, order=min(64, order_eval), dt=dt, need_tails=False)
            nll = float(np.mean(-pr["logpmf"]))
            finite_ok = bool(math.isfinite(nll))
        else:
            nll = 0.0
        delta = float(nll - base_nll)
        sens_finite = bool(sens_finite and finite_ok)
        if abs(delta) < float(cfg["ident_sensitivity_min_abs_delta"]):
            sens_nonflat = False
        sens_rows[label] = {
            "nll_mean": float(nll) if finite_ok else 0.0,
            "delta_nll": float(delta) if finite_ok else 0.0,
            "finite_ok": finite_ok,
            "spectral_radius_A": spec_p,
            "min_eig_Pinf": float(np.min(eigP_p)),
        }
    ident_checks = {
        "r_boundary_strict_count": int(boundary_strict),
        "r_boundary_effective_count": int(boundary_eff),
        "r_boundary_fraction": boundary_fraction,
        "r_boundary_pass": boundary_ok,
        "profile_corr_median": profile_corr_median,
        "profile_corr_all_finite": profile_all_finite,
        "profile_corr_pass": profile_corr_ok,
        "profile_corr_by_probe": {str(int(p)): float(x)
                                  for p, x in zip(B.PROBES, prof_corr)},
        "sensitivity_base_nll": base_nll,
        "sensitivity_all_finite": bool(sens_finite),
        "sensitivity_nonflat": bool(sens_nonflat),
        "sensitivity_rows": sens_rows,
        "b_solve": b_solve,
        "fixed_provenance": {
            "A_source": "frozen Bridge reconstruction rec['A']",
            "Q_source": "frozen Bridge reconstruction rec['Q_calc'] (symmetrized)",
            "C_source": "frozen Bridge reconstruction rec['plugin_W']",
            "b_source": "training-only Softplus intercept mean match with stationary Pinf variance",
            "r_source": "training-only NB dispersion MLE; frozen at test origins",
            "used_eval_data_for_fit": False,
        },
    }
    ident_checks["pass"] = bool(
        profile_corr_ok
        and boundary_ok
        and sens_finite
        and sens_nonflat
        and all(rec["finite_ok"] for rec in sens_rows.values())
        and all(rec["optimizer_success"] for rec in r_rows.values()))

    gates = {
        "P1-MARGINAL": bool(marginal_checks["pass"]),
        "P1-MOMENTS": bool(moment_checks["pass"]),
        "P1-FREEGEN": bool(free_checks["pass"]),
        "P1-IDENT": bool(ident_checks["pass"]),
    }
    out = {
        "animal": animal,
        "source": {
            "cell_path": R.old_p0b_cell_path(animal),
            "sha256": A.sha_file(R.old_p0b_cell_path(animal)),
            "fit_window": [fit_start, fit_end],
            "eval_window": [eval_start, eval_end],
            "probes": [int(x) for x in B.PROBES],
        },
        "fixed_parameters": {
            "A": [[float(x) for x in row] for row in A_fix],
            "Q": [[float(x) for x in row] for row in Q_fix],
            "C": [[float(x) for x in row] for row in C_fix],
            "b": [float(x) for x in b_hat],
            "r": [float(x) for x in r_vec],
            "stationary_Pinf": [[float(x) for x in row] for row in Pinf],
            "stationary_v": [float(x) for x in v],
            "spectral_radius_A": spec_rad,
            "min_eig_Q": float(np.min(eigQ)),
            "min_eig_Pinf": float(np.min(eigP)),
            "b_solve": b_solve,
        },
        "r_estimation": {
            "per_probe": r_rows,
            "strict_boundary_hits": int(boundary_strict),
            "effective_boundary_hits": int(boundary_eff),
            "r_bounds": [float(x) for x in cfg["r_bounds"]],
        },
        "marginal": marginal_checks,
        "moments": moment_checks,
        "free_generation": free_checks,
        "identifiability": ident_checks,
        "gates": gates,
        "seconds": float(time.time() - t0),
    }
    print("P1_ANIMAL", animal,
          "MARG", gates["P1-MARGINAL"],
          "MOM", gates["P1-MOMENTS"],
          "FREE", gates["P1-FREEGEN"],
          "IDENT", gates["P1-IDENT"],
          "ks", round(marginal_checks["pit_ks"], 3),
          "mc", round(moment_checks["analytic_vs_mc_rel_frob"], 3),
          "emp", round(moment_checks["analytic_vs_emp_rel_frob"], 3),
          "sec", round(out["seconds"], 1))
    return out


def run(quick: bool = False) -> dict:
    t0 = time.time()
    proto = A.load_json(A.PROTOCOL_PATH)
    fc_before = A.verify_protocol()
    if not fc_before.get("all_ok"):
        raise RuntimeError("protocol frozen verification failed before P1 admission")
    cfg = _cfg(proto)
    if quick:
        cfg["moment_mc_draws"] = 256
        cfg["r_gh_order"] = 32
        cfg["eval_gh_order"] = 64
    animals = {}
    for animal in B.ANIMALS:
        animals[animal] = _animal_run(animal, cfg, proto)
    gates = {g: bool(all(animals[a]["gates"][g] for a in B.ANIMALS))
             for g in P1_GATES}
    fc_after = A.verify_protocol()
    if not fc_after.get("all_ok"):
        raise RuntimeError("protocol frozen verification failed after P1 admission")
    out = {
        "schema": SCHEMA,
        "module": MODULE,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ADMITTED" if all(gates.values()) else "HOLD",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scored": False,
        "promotion": "none",
        "all_finite": False,
        "protocol_sha256": A.sha_file(A.PROTOCOL_PATH),
        "design_sha256": proto["design_sha256"],
        "frozen_checks": {
            "schema": "magi_hg.amei_v1.frozen_checks.v1",
            "before": fc_before,
            "after": fc_after,
            "all_ok": bool(fc_before.get("all_ok") and fc_after.get("all_ok")),
        },
        "gates": gates,
        "config": cfg,
        "animals": animals,
        "seconds": float(time.time() - t0),
        "note": ("Fixed-parameter Softplus-NB P1 admission diagnostics on the frozen "
                 "historical animals; no real-panel joint fit executed. P1-GATE is "
                 "true only if all four admission gates pass, otherwise status=HOLD."),
    }
    out["all_finite"] = bool(A.strict_finite(out))
    out["gates"] = {k: bool(v) for k, v in out["gates"].items()}
    if not quick:
        A.write_json(OUT_PATH, out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("formal", "quick"))
    args = parser.parse_args()
    out = run(quick=(args.cmd == "quick"))
    if args.cmd == "quick":
        print("QUICK gates", out["gates"], "seconds", round(out["seconds"], 1))
    else:
        print("WROTE", OUT_PATH)
        print("GATES", out["gates"])
        print("STATUS", out["status"], "seconds", round(out["seconds"], 1))


if __name__ == "__main__":
    main()

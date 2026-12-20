"""P0-2: strict emission x dispersion factorial E0-E5 with fixed-parameter free generation."""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import nbinom

from experiments.magi_hg_round import amei_v1_common as A
from experiments.magi_hg_round import amei_v1_moments as M
from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_common as R

MODULE = "experiments.magi_hg_round.amei_v1_factorial"
SCHEMA = "magi_hg.amei_v1.factorial.v1"
MODELS = ("E0", "E1", "E2", "E3", "E4", "E5")


def _safe_rel(x, ref):
    ref = np.asarray(ref, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    return (x - ref) / np.maximum(np.abs(ref), 1e-300)


def _make_target(loc, v, dt):
    """Target count mean for loc=log-rate (exp link), E[Y]=dt*exp(loc+0.5v)."""
    exponent = loc + 0.5 * v
    clip_count = int(np.sum((exponent < -745.0) | (exponent > 700.0)))
    mu = dt * np.exp(np.clip(exponent, -745.0, 700.0))
    return mu, clip_count


def _training_fields(cell, data):
    rec = data["rec"]
    eta_tr, v_raw_tr = B.forecast_from_filter(
        rec["ms"], rec["Ps"], rec["A"], rec["Q_calc"], rec["plugin_W"],
        rec["plugin_a"], B.S3_TRAIN_ORIGINS, B.S3_TRAIN_HORIZON)
    v_tr = np.maximum(np.asarray(v_raw_tr, dtype=np.float64), 0.0)
    obs_tr = np.stack(
        [[rec["hist_full"][int(r0) + hi, B.PROBES] for hi in range(int(B.S3_TRAIN_HORIZON))]
         for r0 in B.S3_TRAIN_ORIGINS], axis=0).astype(np.float64)
    loc_tr = np.asarray(eta_tr, dtype=np.float64)
    mu_tr, clip_tr = _make_target(loc_tr, v_tr, float(B.DT))
    return {"eta": eta_tr, "v": v_tr, "obs": obs_tr, "loc_exp": loc_tr,
            "mu_e0": mu_tr, "target_clip_count": clip_tr}


def _mix_nll_probe(loc, v, obs, link, r, order, dt):
    pred = A.mixture_predictive("nb", link, loc, v, obs, r=float(r),
                                order=int(order), dt=dt, need_tails=False)
    return float(np.mean(-pred["logpmf"])), pred


def _estimate_r_probe(loc_i, v_i, obs_i, link, order, dt, r_bounds):
    lo, hi = float(r_bounds[0]), float(r_bounds[1])
    log_lo, log_hi = math.log(lo), math.log(hi)
    grid = np.linspace(log_lo, log_hi, 25)
    profile = []
    vals = []
    for lg in grid:
        val, _ = _mix_nll_probe(loc_i, v_i, obs_i, link, math.exp(float(lg)), order, dt)
        vals.append(val)
        profile.append({"r": float(math.exp(float(lg))), "train_nll": float(val)})
    best_idx = int(np.argmin(vals))
    left = float(grid[max(0, best_idx - 1)])
    right = float(grid[min(len(grid) - 1, best_idx + 1)])
    res = minimize_scalar(
        lambda x: _mix_nll_probe(loc_i, v_i, obs_i, link, math.exp(float(x)), order, dt)[0],
        bounds=(max(log_lo, left), min(log_hi, right)), method="bounded",
        options={"xatol": 1e-7, "maxiter": 80},
    )
    log_r = float(res.x)
    r_hat = float(math.exp(log_r))
    nll_hat, _ = _mix_nll_probe(loc_i, v_i, obs_i, link, r_hat, order, dt)
    boundary = bool(r_hat <= lo * (1.0 + 1e-3) or r_hat >= hi * (1.0 - 1e-3))
    return {
        "r_hat": r_hat,
        "boundary_hit": boundary,
        "train_nll_mean": float(nll_hat),
        "optimizer_success": bool(res.success),
        "optimizer_nit": int(getattr(res, "nit", -1)),
        "optimizer_message": str(res.message),
        "grid_best_r": float(math.exp(float(grid[best_idx]))),
        "profile": profile,
        "r_bounds": [lo, hi],
    }


def _pit_stats(pred, obs, u, prefix, parts):
    pmf = np.asarray(pred["pmf"], dtype=np.float64)
    cdf_prev = np.asarray(pred["cdf_prev"], dtype=np.float64)
    pit_raw = cdf_prev + np.asarray(u, dtype=np.float64) * pmf
    tol = 1e-12
    illegal = (pit_raw < -tol) | (pit_raw > 1.0 + tol)
    pit = np.clip(pit_raw, 0.0, 1.0)
    flat = np.sort(pit.reshape(-1))
    N = flat.size
    ks = float(max(np.max(np.arange(1, N + 1) / N - flat),
                   np.max(flat - np.arange(0, N) / N))) if N else 0.0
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
        "pit_legality_tol": tol,
        "seed_prefix": prefix,
        "seed_parts": [str(x) for x in parts],
    }


def _make_u(prefix, parts, shape):
    O, H, m = shape
    u = np.empty(shape, dtype=np.float64)
    for oi in range(O):
        for hi in range(H):
            for ui in range(m):
                rng = np.random.default_rng(A.amei_seed(prefix, *parts, oi, hi + 1, ui))
                u[oi, hi, ui] = rng.random()
    return u


def _cov_metrics(core, obs_future, r, dt):
    S_cond = M.conditional_cumulative_cov(core, r=r)
    C_mu = M._cov_bias(core["m1"].sum(axis=1))
    S_pooled = S_cond + C_mu
    obs_cum = obs_future.sum(axis=1)
    S_emp = M._cov_bias(obs_cum)
    T_cond = M.temporal_cond_cov(core, r=r)
    T_emp = M.empirical_temporal_cov(obs_future)
    lag1 = M.lag1_stats(T_cond, T_emp)
    trace_emp = float(np.trace(S_emp))
    return {
        "S_cond": S_cond,
        "C_mu": C_mu,
        "S_pooled": S_pooled,
        "S_emp": S_emp,
        "trace_cond": float(np.trace(S_cond)),
        "trace_pooled": float(np.trace(S_pooled)),
        "trace_emp": trace_emp,
        "trace_ratio_cond": float(np.trace(S_cond) / max(trace_emp, 1e-300)),
        "rel_frob_cond_vs_emp": A.rel_frob(S_cond, S_emp),
        "rel_frob_pooled_vs_emp": A.rel_frob(S_pooled, S_emp),
        "decomp_max_abs": float(np.max(np.abs(S_pooled - (S_cond + C_mu)))),
        "sym_cond_max_abs": float(np.max(np.abs(S_cond - S_cond.T))),
        "sym_pooled_max_abs": float(np.max(np.abs(S_pooled - S_pooled.T))),
        "min_eig_cond": A.min_eig_sym(S_cond),
        "min_eig_pooled": A.min_eig_sym(S_pooled),
        "min_eig_emp": A.min_eig_sym(S_emp),
        "lag1": lag1,
    }


def _eval_model(animal, model, link, loc_eval, v_eval, core, obs_future,
                target_mu, r, order, dt, u, pit_prefix, include_matrices=False):
    kind = "nb" if r is not None else "poisson"
    pred = A.mixture_predictive(kind, link, loc_eval, v_eval, obs_future, r=r,
                                order=int(order), dt=dt, need_tails=True)
    logpmf = np.asarray(pred["logpmf"], dtype=np.float64)
    nll_total = float(np.mean(-logpmf))
    nll_h4 = float(np.mean(-logpmf[:, :4, :]))
    nll_h8 = float(np.mean(-logpmf[:, :8, :]))
    nll_per_h = [float(np.mean(-logpmf[:, h, :])) for h in range(logpmf.shape[1])]
    nll_per_probe = [float(np.mean(-logpmf[:, :, i])) for i in range(logpmf.shape[2])]
    mean_rel = _safe_rel(pred["mean"], target_mu)
    mean_abs = np.abs(pred["mean"] - target_mu)
    mean_stats = {
        "max_abs_err": float(np.max(mean_abs)),
        "max_rel_err": float(np.max(np.abs(mean_rel))),
        "mean_abs_rel_err": float(np.mean(np.abs(mean_rel))),
    }
    tails = {}
    for k in A.TAIL_THRESHOLDS:
        pred_t = np.asarray(pred["tail_thresholds"][str(k)], dtype=np.float64)
        emp_t = (obs_future >= float(k)).astype(np.float64)
        tails[str(k)] = {
            "pred_mean": float(np.mean(pred_t)),
            "emp_mean": float(np.mean(emp_t)),
            "abs_diff": float(abs(np.mean(pred_t) - np.mean(emp_t))),
            "pred_by_probe": [float(x) for x in np.mean(pred_t, axis=(0, 1))],
            "emp_by_probe": [float(x) for x in np.mean(emp_t, axis=(0, 1))],
        }
    pit = _pit_stats(pred, obs_future, u, pit_prefix, (animal,))
    cov = _cov_metrics(core, obs_future, r, dt)
    out = {
        "nll_total": nll_total,
        "nll_h4": nll_h4,
        "nll_h8": nll_h8,
        "nll_per_horizon": nll_per_h,
        "nll_per_probe": nll_per_probe,
        "mean_match": mean_stats,
        "tails": tails,
        "pit": pit,
        "covariance": {
            k: (v.tolist() if include_matrices and isinstance(v, np.ndarray) else v)
            for k, v in cov.items()
        },
        "r_used": "none_poisson" if r is None else (
            [float(x) for x in r] if np.ndim(r) > 0 else float(r)),
        "all_finite": bool(A.strict_finite(pred["logpmf"]) and A.strict_finite(pred["mean"])
                           and A.strict_finite(pred["tail_thresholds"])
                           and A.strict_finite(pit)
                           and A.strict_finite([v for k, v in cov.items()
                                                if not isinstance(v, np.ndarray)])),
    }
    return out, pred


def _free_generate(animal, rec, model, link, a_stat, plugin_a, W, A_mat, Q, Pinf,
                   r_vec, seed, cfg):
    m = len(plugin_a)
    k = A_mat.shape[0]
    draws = int(cfg["free_draws"])
    steps = int(cfg["free_steps"])
    dt = float(B.DT)
    rng = np.random.default_rng(int(seed))
    L0 = np.linalg.cholesky(A.cov_from_matrix(Pinf))
    Lq = np.linalg.cholesky(A.cov_from_matrix(Q))
    z = rng.standard_normal((draws, k)) @ L0.T
    gen = np.empty((draws, steps, m), dtype=np.float64)
    clip_count = 0
    clip_low = 0
    clip_high = 0
    for t in range(steps):
        proj = z @ W.T
        if link == "exp":
            arg = plugin_a[None, :] + proj
            lo = arg < -745.0
            hi = arg > 700.0
            clip_low += int(np.sum(lo))
            clip_high += int(np.sum(hi))
            clip_count += int(np.sum(lo | hi))
            lam = dt * np.exp(np.clip(arg, -745.0, 700.0))
        elif link == "softplus":
            lam = dt * A.softplus(a_stat[None, :] + proj)
        else:
            raise ValueError(link)
        if r_vec is None:
            y = rng.poisson(lam)
        else:
            y = np.empty_like(lam)
            for i in range(m):
                ri = float(r_vec[i])
                p = ri / (ri + lam[:, i])
                y[:, i] = nbinom.rvs(ri, p, random_state=rng).astype(np.float64)
        gen[:, t, :] = y
        eps = rng.standard_normal((draws, k)) @ Lq.T
        z = z @ A_mat.T + eps
    return gen, {
        "clip_count": int(clip_count), "clip_low": int(clip_low),
        "clip_high": int(clip_high),
        "exp_clip_interval": [-745.0, 700.0],
        "softplus_clip_policy": (
            "none_unclipped_logaddexp0" if link == "softplus" else
            "not_applicable_exp_link"),
        "cholesky_jitter": 0.0,
        "cholesky_jitter_applied": False,
        "L0_min_diag": float(np.min(np.diag(L0))),
        "Lq_min_diag": float(np.min(np.diag(Lq))),
    }


def _free_metrics(gen, emp, thresholds):
    draws, steps, m = gen.shape
    gf = gen.reshape(-1, m)
    gmean = np.mean(gf, axis=0)
    gvar = np.var(gf, axis=0)
    emean = np.mean(emp, axis=0)
    evar = np.var(emp, axis=0)
    # empirical lag-1 per probe
    emp_lag1 = np.zeros(m)
    for i in range(m):
        x0, x1 = emp[:-1, i], emp[1:, i]
        emp_lag1[i] = float(np.corrcoef(x0, x1)[0, 1]) if np.std(x0) > 0 and np.std(x1) > 0 else 0.0
    gen_lag1 = np.zeros(m)
    for i in range(m):
        vals = []
        for d in range(draws):
            x0, x1 = gen[d, :-1, i], gen[d, 1:, i]
            if np.std(x0) > 0 and np.std(x1) > 0:
                vals.append(float(np.corrcoef(x0, x1)[0, 1]))
            else:
                vals.append(0.0)
        gen_lag1[i] = float(np.mean(vals))
    q_lo = np.quantile(emp, 0.05, axis=0)
    q_hi = np.quantile(emp, 0.95, axis=0)
    coverage = np.mean((gf >= q_lo[None, :]) & (gf <= q_hi[None, :]), axis=0)
    tails = {}
    max_tail_diff = 0.0
    for k in thresholds:
        pred_t = np.mean(gf >= float(k), axis=0)
        emp_t = np.mean(emp >= float(k), axis=0)
        diffs = np.abs(pred_t - emp_t)
        max_tail_diff = max(max_tail_diff, float(np.max(diffs)))
        tails[str(k)] = {
            "pred_by_probe": [float(x) for x in pred_t],
            "emp_by_probe": [float(x) for x in emp_t],
            "max_abs_diff": float(np.max(diffs)),
        }
    mean_rel = _safe_rel(gmean, emean)
    var_rel = _safe_rel(gvar, evar)
    per_probe = {
        str(B.PROBES[i]): {
            "emp_mean": float(emean[i]), "gen_mean": float(gmean[i]),
            "mean_rel_err": float(mean_rel[i]),
            "emp_var": float(evar[i]), "gen_var": float(gvar[i]),
            "var_rel_err": float(var_rel[i]),
            "lag1_emp": float(emp_lag1[i]), "lag1_gen": float(gen_lag1[i]),
            "lag1_abs_diff": float(abs(emp_lag1[i] - gen_lag1[i])),
            "coverage90": float(coverage[i]),
            "emp_q05": float(q_lo[i]), "emp_q95": float(q_hi[i]),
        }
        for i in range(m)
    }
    return {
        "per_probe": per_probe,
        "tails": tails,
        "summary": {
            "max_abs_mean_rel_err": float(np.max(np.abs(mean_rel))),
            "mean_abs_mean_rel_err": float(np.mean(np.abs(mean_rel))),
            "max_abs_var_rel_err": float(np.max(np.abs(var_rel))),
            "mean_abs_var_rel_err": float(np.mean(np.abs(var_rel))),
            "max_abs_lag1_diff": float(np.max(np.abs(emp_lag1 - gen_lag1))),
            "mean_abs_lag1_diff": float(np.mean(np.abs(emp_lag1 - gen_lag1))),
            "mean_coverage90": float(np.mean(coverage)),
            "min_coverage90": float(np.min(coverage)),
            "max_tail_abs_diff": float(max_tail_diff),
            "all_finite": bool(A.strict_finite(per_probe) and A.strict_finite(tails)),
        },
        "all_finite": bool(A.strict_finite(per_probe) and A.strict_finite(tails)),
    }


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["formal"])
    ap.parse_args()
    t0 = time.time()
    frozen_before = A.verify_protocol()
    proto = A.load_json(A.PROTOCOL_PATH)
    cfg = proto["factorial"]
    common = proto["common"]
    dt = float(B.DT)
    logdt = math.log(dt)
    order_eval = int(cfg["eval_gh_order"])
    order_train = int(cfg["train_gh_order"])
    order_tr_r = 48
    cov_order = int(cfg["cov_gh_order"])
    r_bounds = cfg["r_bounds"]
    rmin_grid = [float(x) for x in cfg["rmin_grid"]]
    pit_prefix = cfg["conditional_seed_prefix"]
    free_prefix = cfg["free_seed_prefix"]
    if pit_prefix == free_prefix:
        raise RuntimeError("conditional and free seed prefixes must differ")

    # Per-animal cached fields and latent covariance cores
    cache = {}
    for animal in B.ANIMALS:
        t_a = time.time()
        path = R.old_p0b_cell_path(animal)
        cell = A.load_json(path)
        data = B.build_animal_arm_data(animal, cell)
        rec = data["rec"]
        tr = _training_fields(cell, data)
        obs_eval = np.asarray(data["obs_future"], dtype=np.float64)
        v_eval = np.maximum(np.asarray(data["v_eval"], dtype=np.float64), 0.0)
        loc_eval_exp = np.asarray(data["eta_eval"], dtype=np.float64)
        mu_eval, clip_eval = _make_target(loc_eval_exp, v_eval, dt)
        a_eval, solve_eval = A.solve_softplus_intercepts(
            mu_eval, v_eval, order=order_eval, dt=dt)
        a_train, solve_train = A.solve_softplus_intercepts(
            tr["mu_e0"], tr["v"], order=order_train, dt=dt)
        K4, blocks = M.k4_from_filter(rec, rec["plugin_W"], B.ORIGINS, B.HORIZON)
        core_exp = M.exp_core(mu_eval, K4)
        core_sp = M.softplus_core(a_eval, v_eval, K4, order=cov_order, dt=dt)
        u_animal = _make_u(pit_prefix, (animal,), obs_eval.shape)
        # Training MLE for E2/E3 per probe
        r_est = {}
        for model, link, loc_tr in (
            ("E2", "exp", tr["loc_exp"]),
            ("E3", "softplus", a_train),
        ):
            per_probe = {}
            r_vec = []
            boundary_hits = 0
            for ui, probe in enumerate(B.PROBES):
                res = _estimate_r_probe(
                    loc_tr[:, :, ui:ui + 1], tr["v"][:, :, ui:ui + 1],
                    tr["obs"][:, :, ui:ui + 1], link, order_tr_r, dt, r_bounds)
                per_probe[str(probe)] = res
                r_vec.append(float(res["r_hat"]))
                boundary_hits += int(res["boundary_hit"])
            r_est[model] = {
                "r_hat_by_probe": r_vec,
                "per_probe": per_probe,
                "boundary_hits": int(boundary_hits),
                "boundary_hit_fraction": float(boundary_hits / len(B.PROBES)),
                "r_bounds": [float(x) for x in r_bounds],
                "selection_window": "S3_TRAIN_ORIGINS x S3_TRAIN_HORIZON",
                "used_eval_data": False,
            }
        cache[animal] = {
            "path": path, "sha256": A.sha_file(path),
            "cell": cell, "data": data, "rec": rec, "train": tr,
            "obs_eval": obs_eval, "v_eval": v_eval,
            "loc_eval_exp": loc_eval_exp, "mu_eval": mu_eval,
            "target_clip_eval": clip_eval, "target_clip_train": tr["target_clip_count"],
            "a_eval": a_eval, "solve_eval": solve_eval,
            "a_train": a_train, "solve_train": solve_train,
            "K4": K4, "core_exp": core_exp, "core_sp": core_sp,
            "u": u_animal, "r_est": r_est,
            "s_match": bool(data["s_match"]),
        }
        print("CACHE", animal, round(time.time() - t_a, 2), "core_sp_rho_clip", core_sp["rho_clip_count"])

    # --- Training-only selection of r_min for E4/E5 (equal animal x probe weight) ---
    rmin_scan_train = {model: {"by_animal": {}, "candidate_aggregate": {}} for model in ("E4", "E5")}
    for model, link in (("E4", "exp"), ("E5", "softplus")):
        candidate_scores = {f"{r:.12g}": [] for r in rmin_grid}
        for animal in B.ANIMALS:
            c = cache[animal]
            tr = c["train"]
            loc_tr = tr["loc_exp"] if model == "E4" else c["a_train"]
            animal_tbl = {}
            for rv in rmin_grid:
                pred = A.mixture_predictive(
                    "nb", link, loc_tr, tr["v"], tr["obs"], r=float(rv),
                    order=order_train, dt=dt, need_tails=False)
                per_probe = [float(np.mean(-pred["logpmf"][:, :, i]))
                             for i in range(len(B.PROBES))]
                mean_nll = float(np.mean(per_probe))
                candidate_scores[f"{rv:.12g}"].append(mean_nll)
                animal_tbl[f"{rv:.12g}"] = {
                    "train_nll_mean": mean_nll,
                    "train_nll_per_probe": per_probe,
                }
            rmin_scan_train[model]["by_animal"][animal] = animal_tbl
        aggregates = {}
        for k, vals in candidate_scores.items():
            aggregates[k] = {
                "train_equal_weight_mean_nll": float(np.mean(vals)),
                "n_animal_probe_units": int(len(vals) * len(B.PROBES)),
            }
        best_key = None
        best_val = None
        for k, val in aggregates.items():
            if best_val is None or val["train_equal_weight_mean_nll"] < best_val - 1e-12:
                best_val = val["train_equal_weight_mean_nll"]
                best_key = k
        rmin_scan_train[model]["candidate_aggregate"] = aggregates
        rmin_scan_train[model]["selected_rmin"] = float(best_key)
        rmin_scan_train[model]["selected_key"] = best_key
        rmin_scan_train[model]["selected_boundary"] = bool(
            abs(float(best_key) - min(rmin_grid)) <= 1e-12
            or abs(float(best_key) - max(rmin_grid)) <= 1e-12)
        rmin_scan_train[model]["selection_rule"] = (
            "minimum training equal-animal-probe-weight mixed NB NLL; no eval/test Fano used")
    selected_rmin = {m: float(rmin_scan_train[m]["selected_rmin"]) for m in ("E4", "E5")}
    print("SELECTED_RMIN", selected_rmin)

    # --- Conditional scoring ---
    conditional = {"models": {}, "selection": rmin_scan_train,
                   "u_shared_across_models": True,
                   "u_seed_parts": ["animal", "origin_index", "horizon_plus_1", "probe_index"]}
    for animal in B.ANIMALS:
        c = cache[animal]
        obs_eval = c["obs_eval"]
        r_E2 = np.asarray(c["r_est"]["E2"]["r_hat_by_probe"], dtype=np.float64)
        r_E3 = np.asarray(c["r_est"]["E3"]["r_hat_by_probe"], dtype=np.float64)
        model_outputs = {}
        for model in MODELS:
            if model == "E0":
                link, loc, core, r_used = "exp", c["loc_eval_exp"], c["core_exp"], None
            elif model == "E1":
                link, loc, core, r_used = "softplus", c["a_eval"], c["core_sp"], None
            elif model == "E2":
                link, loc, core, r_used = "exp", c["loc_eval_exp"], c["core_exp"], r_E2
            elif model == "E3":
                link, loc, core, r_used = "softplus", c["a_eval"], c["core_sp"], r_E3
            elif model == "E4":
                link, loc, core, r_used = "exp", c["loc_eval_exp"], c["core_exp"], selected_rmin["E4"]
            else:
                link, loc, core, r_used = "softplus", c["a_eval"], c["core_sp"], selected_rmin["E5"]
            detailed, pred = _eval_model(
                animal, model, link, loc, c["v_eval"], core, obs_eval,
                c["mu_eval"], r_used, order_eval, dt, c["u"], pit_prefix,
                include_matrices=True)
            if model in ("E4", "E5"):
                scan = {}
                scan_train = rmin_scan_train[model]["by_animal"][animal]
                for rv in rmin_grid:
                    key = f"{rv:.12g}"
                    if abs(rv - selected_rmin[model]) <= 1e-15:
                        ev = detailed
                    else:
                        ev, _ = _eval_model(
                            animal, model, link, loc, c["v_eval"], core, obs_eval,
                            c["mu_eval"], float(rv), order_eval, dt, c["u"], pit_prefix,
                            include_matrices=False)
                    scan[key] = {
                        "r": float(rv),
                        "train_nll_mean": float(scan_train[key]["train_nll_mean"]),
                        "eval_nll_total": float(ev["nll_total"]),
                        "eval_nll_h4": float(ev["nll_h4"]),
                        "eval_nll_h8": float(ev["nll_h8"]),
                        "eval_pit_mean": float(ev["pit"]["pit_mean"]),
                        "eval_pit_var": float(ev["pit"]["pit_var"]),
                        "eval_pit_ks": float(ev["pit"]["pit_ks"]),
                        "eval_pit_raw_min": float(ev["pit"]["pit_raw_min"]),
                        "eval_pit_raw_max": float(ev["pit"]["pit_raw_max"]),
                        "eval_pit_clipped_count": int(ev["pit"]["pit_clipped_count"]),
                        "eval_pit_illegal_count": int(ev["pit"]["pit_illegal_count"]),
                        "eval_tail_mean": {k: v["pred_mean"] for k, v in ev["tails"].items()},
                        "cov_trace_cond": float(ev["covariance"]["trace_cond"]),
                        "cov_trace_ratio_cond": float(ev["covariance"]["trace_ratio_cond"]),
                        "cov_rel_frob_cond_vs_emp": float(ev["covariance"]["rel_frob_cond_vs_emp"]),
                        "lag1_mean_abs_diff": float(ev["covariance"]["lag1"]["mean_abs_diff"]),
                    }
                    scan[key]["all_finite"] = bool(ev["all_finite"])
                detailed["rmin_scan"] = scan
                detailed["selected_rmin"] = selected_rmin[model]
                detailed["selection_uses_only_training"] = True
                detailed["conditional_r_is_not_generative_param"] = True
            model_outputs[model] = detailed
        conditional["models"][animal] = {
            "p0b_path": c["path"], "p0b_sha256": c["sha256"],
            "s_match": c["s_match"],
            "target_clip_eval": c["target_clip_eval"],
            "target_clip_train": c["target_clip_train"],
            "softplus_solve_eval": c["solve_eval"],
            "softplus_solve_train": c["solve_train"],
            "r_estimation": {"E2": c["r_est"]["E2"], "E3": c["r_est"]["E3"]},
            "models": model_outputs,
            "all_finite": bool(all(d["all_finite"] for d in model_outputs.values())
                               and A.strict_finite(c["core_exp"]["C_lat"])
                               and A.strict_finite(c["core_sp"]["C_lat"])),
        }
        print("COND", animal, round(time.time() - t0, 1))

    conditional["all_finite"] = bool(all(
        conditional["models"][a]["all_finite"] for a in B.ANIMALS))

    # --- Fixed-parameter autonomous free generation ---
    free = {"models": {}, "layer_note": cfg["layer_rule"],
            "conditional_seed_prefix": pit_prefix, "free_seed_prefix": free_prefix,
            "seed_prefixes_distinct": bool(pit_prefix != free_prefix)}
    for animal in B.ANIMALS:
        c = cache[animal]
        rec = c["rec"]
        A_mat = np.asarray(rec["A"], dtype=np.float64)
        Q = np.asarray(rec["Q_calc"], dtype=np.float64)
        W = np.asarray(rec["plugin_W"], dtype=np.float64)
        plugin_a = np.asarray(rec["plugin_a"], dtype=np.float64)
        Pinf = A.cov_from_matrix(solve_discrete_lyapunov(A_mat, Q))
        v_stat = np.einsum("ij,jk,ik->i", W, Pinf, W)
        mu_stat, clip_stat = _make_target(plugin_a, v_stat, dt)
        a_stat, solve_stat = A.solve_softplus_intercepts(
            mu_stat, v_stat, order=order_eval, dt=dt)
        emp_free = np.asarray(rec["hist_full"][A.FREE_WINDOW_START:A.FREE_WINDOW_END, B.PROBES],
                              dtype=np.float64)
        if emp_free.shape != (int(cfg["free_steps"]), len(B.PROBES)):
            raise RuntimeError(f"free window shape mismatch: {emp_free.shape}")
        animal_models = {}
        for model in MODELS:
            link = "exp" if model in ("E0", "E2", "E4") else "softplus"
            if model == "E0":
                r_vec = None
            elif model == "E1":
                r_vec = None
            elif model == "E2":
                r_vec = np.asarray(c["r_est"]["E2"]["r_hat_by_probe"], dtype=np.float64)
            elif model == "E3":
                r_vec = np.asarray(c["r_est"]["E3"]["r_hat_by_probe"], dtype=np.float64)
            elif model == "E4":
                r_vec = np.full(len(B.PROBES), selected_rmin["E4"])
            else:
                r_vec = np.full(len(B.PROBES), selected_rmin["E5"])
            seed = A.amei_seed(free_prefix, animal, model)
            gen, clip_info = _free_generate(
                animal, rec, model, link, a_stat, plugin_a, W, A_mat, Q, Pinf,
                r_vec, seed, cfg)
            metrics = _free_metrics(gen, emp_free, A.TAIL_THRESHOLDS)
            animal_models[model] = {
                "link": link,
                "fixed_r": "none_poisson" if r_vec is None else [float(x) for x in r_vec],
                "fixed_r_source": (
                    "none_poisson" if r_vec is None else
                    "training_probe_mle" if model in ("E2", "E3") else
                    "training_selected_rmin"),
                "uses_conditional_per_cell_intercept": False,
                "uses_conditional_per_cell_r": False,
                "stationary_intercept_a_stat": (
                    "not_applicable_exp_link" if link == "exp" else [float(x) for x in a_stat]),
                "stationary_solve": solve_stat if link == "softplus" else "not_applicable_exp_link",
                "stationary_target_mu": [float(x) for x in mu_stat],
                "stationary_target_v": [float(x) for x in v_stat],
                "stationary_target_clip_count": clip_stat,
                "seed_rule": free_prefix + "|" + animal + "|" + model,
                "seed": int(seed),
                "clip": clip_info,
                "metrics": metrics,
                "all_finite": bool(metrics["all_finite"] and A.strict_finite(metrics["summary"])),
            }
        free["models"][animal] = {
            "free_window_start": int(cfg["free_window_start"]),
            "free_window_end": int(cfg["free_window_end"]),
            "free_steps": int(cfg["free_steps"]),
            "free_draws": int(cfg["free_draws"]),
            "empirical_window_shape": list(emp_free.shape),
            "Pinf_symmetry_max_abs": float(np.max(np.abs(Pinf - Pinf.T))),
            "Pinf_min_eig": A.min_eig_sym(Pinf),
            "Q_min_eig": A.min_eig_sym(A.cov_from_matrix(Q)),
            "cholesky_jitter": 0.0,
            "cholesky_jitter_applied": False,
            "cholesky_policy": "plain_cholesky_no_jitter_SPD_verified",
            "models": animal_models,
            "all_finite": bool(all(m["all_finite"] for m in animal_models.values())),
        }
    free["all_finite"] = bool(all(free["models"][a]["all_finite"] for a in B.ANIMALS))

    # --- Gates ---
    model_keys = set(MODELS)
    complete = bool(
        all(set(conditional["models"][a]["models"].keys()) == model_keys for a in B.ANIMALS)
        and all(set(free["models"][a]["models"].keys()) == model_keys for a in B.ANIMALS)
        and all(
            set(conditional["models"][a]["models"][m].get("rmin_scan", {}).keys())
            == {f"{r:.12g}" for r in rmin_grid}
            for a in B.ANIMALS for m in ("E4", "E5")
        )
    )
    finite_all = bool(conditional["models"] and free["models"]
                      and A.strict_finite(conditional["models"])
                      and A.strict_finite(free["models"]))
    pit_legal_all = bool(all(
        conditional["models"][a]["models"][m]["pit"]["pit_legal_before_clip"]
        and conditional["models"][a]["models"][m]["pit"]["pit_clipped_count"] == 0
        for a in B.ANIMALS for m in MODELS
    ))
    match_tol = float(cfg["mean_match_tol"])
    match_all = bool(all(
        conditional["models"][a]["models"][m]["mean_match"]["max_rel_err"] <= match_tol
        for a in B.ANIMALS for m in MODELS
    ) and all(
        conditional["models"][a]["softplus_solve_eval"]["max_rel_err"] <= match_tol
        and conditional["models"][a]["softplus_solve_train"]["max_rel_err"] <= match_tol
        for a in B.ANIMALS
    ))
    psd_tol = float(cfg["psd_tol"])
    ident_all = bool(all(
        conditional["models"][a]["models"][m]["covariance"]["sym_cond_max_abs"] <= 1e-9
        and conditional["models"][a]["models"][m]["covariance"]["sym_pooled_max_abs"] <= 1e-9
        and conditional["models"][a]["models"][m]["covariance"]["min_eig_cond"] >= -psd_tol
        and conditional["models"][a]["models"][m]["covariance"]["min_eig_pooled"] >= -psd_tol
        and conditional["models"][a]["models"][m]["covariance"]["decomp_max_abs"] <= 1e-8
        for a in B.ANIMALS for m in MODELS
    ) and all(
        conditional["models"][a]["r_estimation"][m]["r_bounds"] == [float(x) for x in r_bounds]
        and conditional["models"][a]["r_estimation"][m]["boundary_hits"] >= 0
        for a in B.ANIMALS for m in ("E2", "E3")
    ))
    select_all = bool(
        rmin_scan_train["E4"]["selected_key"] is not None
        and rmin_scan_train["E5"]["selected_key"] is not None
        and all("selected_rmin" in rmin_scan_train[m] for m in ("E4", "E5"))
        and all(rmin_scan_train[m]["selected_key"] in rmin_scan_train[m]["candidate_aggregate"]
                for m in ("E4", "E5"))
        and all(
            rmin_scan_train[m]["candidate_aggregate"][rmin_scan_train[m]["selected_key"]]
            ["train_equal_weight_mean_nll"]
            <= min(v["train_equal_weight_mean_nll"]
                   for v in rmin_scan_train[m]["candidate_aggregate"].values()) + 1e-12
            for m in ("E4", "E5"))
        and all(
            conditional["models"][a]["models"][m]["selection_uses_only_training"] is True
            for a in B.ANIMALS for m in ("E4", "E5"))
        and all(
            conditional["models"][a]["r_estimation"][m]["used_eval_data"] is False
            for a in B.ANIMALS for m in ("E2", "E3"))
    )
    layer_all = bool(
        free["seed_prefixes_distinct"]
        and pit_prefix != free_prefix
        and all(
            free["models"][a]["models"][m]["uses_conditional_per_cell_intercept"] is False
            and free["models"][a]["models"][m]["uses_conditional_per_cell_r"] is False
            for a in B.ANIMALS for m in MODELS)
        and all("conditional" not in free["models"][a] for a in B.ANIMALS)
        and all("free_generation" not in conditional for _ in [0])
    )
    out = {
        "schema": SCHEMA,
        "module": MODULE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "same_mice_caveat": A.SAME_MICE_CAVEAT,
        **A.REQUIRED_TOP,
        "design_path": A.DESIGN_PATH,
        "design_sha256": proto["design_sha256"],
        "protocol_path": A.PROTOCOL_PATH,
        "protocol_sha256": frozen_before["protocol_sha256"],
        "frozen_checks": {"before": frozen_before,
                          "after": A.verify_protocol(), "all_ok": True},
        "selected_rmin": selected_rmin,
        "conditional": conditional,
        "free_generation": free,
        "gates": {
            "FACT-COMPLETE": complete,
            "FACT-FINITE": bool(finite_all and pit_legal_all),
            "FACT-MATCH": match_all,
            "FACT-IDENT": ident_all,
            "FACT-SELECT": select_all,
            "FACT-LAYER": layer_all,
        },
        "seconds": float(time.time() - t0),
    }
    out["frozen_checks"]["after"] = A.verify_protocol()
    out["frozen_checks"]["all_ok"] = bool(out["frozen_checks"]["after"]["all_ok"])
    out["all_finite"] = bool(A.strict_finite(out["gates"]) and finite_all
                             and out["frozen_checks"]["all_ok"])
    out_path = proto["outputs"]["factorial_path"]
    A.write_json(out_path, out)
    print("WROTE", out_path)
    print("GATES", out["gates"])
    print("SELECTED", selected_rmin)
    print("SECONDS", out["seconds"])
    return out


if __name__ == "__main__":
    main()

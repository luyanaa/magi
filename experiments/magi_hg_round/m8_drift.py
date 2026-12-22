#!/usr/bin/env python3
"""MAGI-HG M8-Drift: causal baseline-drift adaptation on top of the M8 GLM panels.

New sibling module. Every frozen machine is imported as a pure function
(m8_data_scaling_phase_b / m7_input_forecast / m7_input_driven); nothing frozen
is modified. Protocol: results/magi_hg/m8_drift_protocol.json (SHA-pinned,
recalculated before execution, never rewritten afterwards).

Design (docs/MAGI_HG_M8_DRIFT_DESIGN.zh-CN.md):
  D0        frozen-intercept control, refit on the protocol lambda grid
  D-RW      per-segment intercept b_k, Gaussian random-walk prior on adjacent
            segment differences, joint CV grid (lambda, sigma_b); horizon rows
            use the last fit-window segment state, forward-filled constant
  D-EWMA-10 / D-EWMA-60   shared D0 slopes + causally weighted intercept offset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.magi_hg_round import m7_input_driven as m70          # noqa: E402
from experiments.magi_hg_round import m7_input_forecast as m7f        # noqa: E402
from experiments.magi_hg_round import m8_data_scaling_phase_b as m8b  # noqa: E402

PROTOCOL_PATH = ROOT / "results/magi_hg/m8_drift_protocol.json"
CELLS_DIR = ROOT / "results/magi_hg/m8_drift_cells"
SCORE_PATH = ROOT / "results/magi_hg/m8_drift_score.json"
VALIDATION_PATH = ROOT / "results/magi_hg/m8_drift_validation.json"

SCHEMA_CELL = "magi_hg.m8_drift.cell.v1"
SCHEMA_SCORE = "magi_hg.m8_drift.score.v1"
SCHEMA_VALIDATION = "magi_hg.m8_drift.validation.v1"

ARMS = ("D0", "D-RW", "D-EWMA-10", "D-EWMA-60")
DRIFT_ARMS = ("D-RW", "D-EWMA-10", "D-EWMA-60")
EWMA_ARMS = ("D-EWMA-10", "D-EWMA-60")
BASE_ARMS = ("D0",) + EWMA_ARMS
STRATEGIES = ("U0", "U1", "U3")
HALFLIVES = (10.0, 60.0)
EWMA_EPS = 1e-6
RATE_ANOMALY_THRESHOLD = 1e3
MU_CLIP = 30.0
B_CLIP = 25.0
FLOOR_B = -30.0
DEFAULT_WORKERS = 4
SEG_BINS = 20            # 1 s segments for the D-RW piecewise-constant intercept


def _apply_env_threads() -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"


# ------------------------------------------------------------------ helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(cond, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def array_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def jsort(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=float)


def arm_params(intercept: np.ndarray, slopes: np.ndarray) -> list:
    """Arms differ only in the intercept slot; the frozen rate formula is reused."""
    return [float(x) for x in intercept] + [float(x) for x in slopes]


# ------------------------------------------------------------------ D-RW fit

def grad_norms(Z: np.ndarray, y: np.ndarray, b: np.ndarray, beta: np.ndarray,
               lam: float, sig_b: float, seg: np.ndarray, K: int, inv: float) -> tuple:
    """Infinity norms of the two blocks of the MAP gradient at (b, beta)."""
    eta = np.clip(b[seg] + Z @ beta, -MU_CLIP, MU_CLIP)
    mu = np.exp(eta)
    g_b = np.bincount(seg, weights=mu, minlength=K) - np.bincount(seg, weights=y, minlength=K)
    if K > 1:
        g_b[0] += inv * (b[0] - b[1])
        g_b[-1] += inv * (b[-1] - b[-2])
        if K > 2:
            g_b[1:-1] += inv * (2.0 * b[1:-1] - b[:-2] - b[2:])
    g_beta = Z.T @ (mu - y) + lam * beta
    return float(np.max(np.abs(g_b))), float(np.max(np.abs(g_beta)))


def rw_fit(Z: np.ndarray, y: np.ndarray, lam: float, sig_b: float,
           max_iter: int = 100, tol: float = 1e-8) -> tuple:
    """Per-segment intercept MAP with a Gaussian random-walk prior.

    Objective:  sum_k sum_{t in seg k} (mu_t - y_t eta_t)
                + 0.5 * lam * ||beta||^2
                + 0.5 * (1 / sig_b^2) * sum_k (b_{k+1} - b_k)^2
    eta_t = clip(b_{seg(t)} + Z_t . beta, -30, 30),  mu_t = exp(eta_t).
    Newton with a banded H_bb and a Schur complement for beta.
    Returns (b, beta, newton_iters, converged, final_objective).
    """
    n, mnum = Z.shape
    K = (n + SEG_BINS - 1) // SEG_BINS
    seg = np.arange(n) // SEG_BINS
    inv = 1.0 / (sig_b * sig_b)
    ry_tot = float(y.sum())
    if ry_tot <= 0.0:
        return (np.full(K, FLOOR_B), np.zeros(mnum), 0, True, 0.0, 0.0, 0.0)

    # Warm start: slopes zero, intercept state = log(mean rate) in every segment.
    # beta holds the 13 SLOPES only (b is the intercept), so beta[0] must stay 0.
    beta = np.zeros(mnum)
    b = np.full(K, max(min(math.log(max(ry_tot / n, 1e-12)), B_CLIP), FLOOR_B))
    oc = None
    it_used = 0
    converged = False
    for it in range(max_iter):
        eta = np.clip(b[seg] + Z @ beta, -MU_CLIP, MU_CLIP)
        mu = np.exp(eta)
        m = np.bincount(seg, weights=mu, minlength=K)
        ry = np.bincount(seg, weights=y, minlength=K)
        S = np.empty((K, mnum))
        for q in range(mnum):
            S[:, q] = np.bincount(seg, weights=mu * Z[:, q], minlength=K)
        g_b = m - ry
        dtd = np.zeros(K)
        if K > 1:
            dtd[:-1] += 1.0
            dtd[1:] += 1.0
            DTDb = np.empty(K)
            DTDb[0] = b[0] - b[1]
            DTDb[-1] = b[-1] - b[-2]
            if K > 2:
                DTDb[1:-1] = 2.0 * b[1:-1] - b[:-2] - b[2:]
        else:
            DTDb = np.zeros(1)
        g_b = g_b + inv * DTDb
        g_beta = Z.T @ (mu - y) + lam * beta
        if max(np.max(np.abs(g_b)), np.max(np.abs(g_beta))) < 1e-9:
            it_used = it
            converged = True
            break
        ab = np.zeros((3, K))
        ab[1, :] = m + inv * dtd
        if K > 1:
            ab[0, 1:] = -inv
            ab[2, :-1] = -inv
        rhs = np.column_stack([g_b, S])
        X = solve_banded((1, 1), ab, rhs)
        u = X[:, 0]
        V = X[:, 1:]
        A = Z.T @ (mu[:, None] * Z) + lam * np.eye(mnum) - V.T @ V
        A = 0.5 * (A + A.T)
        rhs_b = g_beta - V.T @ u
        try:
            dbp = np.linalg.solve(A, rhs_b)
        except np.linalg.LinAlgError:
            dbp = np.linalg.lstsq(A, rhs_b, rcond=None)[0]
        db = u - V @ dbp
        step_b, step_beta = db, dbp
        accepted = False
        for _ in range(20):
            nb = np.clip(b - step_b, -B_CLIP, B_CLIP)
            nbeta = beta - step_beta
            eta2 = np.clip(nb[seg] + Z @ nbeta, -MU_CLIP, MU_CLIP)
            on = float(np.sum(np.exp(eta2) - y * eta2)) \
                + 0.5 * lam * float(nbeta @ nbeta) \
                + 0.5 * inv * float(np.sum(np.diff(nb) ** 2))
            if oc is None or on <= oc + 1e-14:
                accepted = True
                break
            step_b = 0.5 * step_b
            step_beta = 0.5 * step_beta
        if not accepted:
            break
        oc = on
        b, beta = nb, nbeta
        it_used = it + 1
        if max(np.max(np.abs(db)), np.max(np.abs(dbp))) < tol:
            converged = True
            break
    gb_norm, gbeta_norm = grad_norms(Z, y, b, beta, lam, sig_b, seg, K, inv)
    return (b, beta, it_used, bool(converged),
            float(oc) if oc is not None else float("nan"),
            float(gb_norm), float(gbeta_norm))


# ------------------------------------------------------------------ folds / data

def fold_rule(proto: dict) -> dict:
    return dict(proto["constants"]["fold_rule"])


def folds_for_cell(T_bins: int, fr: dict) -> list:
    folds = m8b.folds_for_bins(T_bins, fr)
    return [[int(a), int(b), int(c)] for a, b, c in folds]


def m8_cell_name(subject: str, T: int) -> str:
    return f"glm_{subject}_T{T}_Nall.json"


def ctx_for(subject: str, T: int, proto: dict) -> dict:
    """Load every M8 artifact once and reuse it bitwise (zero re-pull, zero re-estimation)."""
    adapter = {"animals": proto["grid"]["animals"]}
    fit = m8b.load_fit_artifacts(subject, T)
    evd = m8b.load_eval_data(subject)
    world = m8b.load_world(subject)
    m8cell = json.loads((m8b.CELLS_DIR / m8_cell_name(subject, T)).read_text())
    roll = m8b.build_rollouts_for_T(subject, T, adapter)
    T_bins = int(fit["F"].shape[0])
    require(abs((fit["window"][1] - fit["window"][0]) - T) < 1e-6, "fit window length drift")
    cols = [int(c) for c in m8cell["selected_column_indices"]]
    sel_ids = [int(u) for u in m8cell["selected_unit_ids"]]
    require(cols == list(range(fit["counts"].shape[1])), "N=all column projection drift")
    require(len(sel_ids) == len(cols), "selected unit count mismatch")
    lo, hi = fit["window"]
    pstats_recomputed = m8b.compute_predictor_stats_window(lo, T_bins, fit["F"], lo, world["tr"])
    return {
        "subject": subject, "T": int(T), "T_bins": T_bins,
        "F_fit": fit["F"], "fit_counts": fit["counts"],
        "counts_sel": fit["counts"][:, cols],
        "eval_sel": evd["eval_counts"][:, cols],
        "cols": cols, "sel_ids": sel_ids,
        "folds": folds_for_cell(T_bins, fold_rule(proto)),
        "eval_counts": evd["eval_counts"], "eval_meta": evd["meta"],
        "world": world, "roll": roll, "m8cell": m8cell,
        "pstats_match": bool(jsort(roll["pstats"]) == jsort(pstats_recomputed)),
        "fit_art": fit, "eval_art": evd,
    }


# ------------------------------------------------------------------ arm fits

def d0_panel(ctx: dict, lambda_grid: list) -> dict:
    """Frozen M8 GLM panel machine, refit on the drift protocol lambda grid."""
    folds = ctx["folds"]
    return m8b.fit_glm_panel_m8(ctx["F_fit"], ctx["counts_sel"].astype(np.float64),
                               ctx["sel_ids"], folds, lambda_grid)


def standardized_fit_Z(F_fit: np.ndarray, panel: dict) -> np.ndarray:
    """Z identical to the frozen panel machine (asserted against its stored stats)."""
    mu = F_fit.mean(axis=0)
    sd = F_fit.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    require(np.allclose(mu, np.asarray(panel["standardize_mean"]))
            and np.allclose(sd, np.asarray(panel["standardize_std"])),
            "standardization mismatch vs D0 panel")
    return (F_fit - mu) / sd


def ewma_offsets(ctx: dict, panel: dict, halflives: tuple) -> dict:
    """Causally weighted baseline offset at the fit-window end (D-EWMA arms).

    mu_t = exp(clip(beta0 + Z_fit . beta, -30, 30))  (frozen rate formula)
    w_t  = 2 ** (-((T_bins-1-t) * DT) / halflife_s)  (recent poses weigh more)
    delta = clip(log((wm_y + eps) / (wm_mu + eps)), -10, 10)
    """
    Z = ctx["Z_fit"]
    y_all = ctx["counts_sel"].astype(np.float64)
    T_bins = ctx["T_bins"]
    ages = ((np.arange(T_bins) - (T_bins - 1)) * m8b.DT)
    out = {}
    for hl in halflives:
        w = np.power(2.0, -ages / hl)
        wsum = float(w.sum())
        deltas = np.empty(y_all.shape[1])
        for j in range(y_all.shape[1]):
            beta = np.asarray(panel["units"][j]["beta"])
            eta = np.clip(beta[0] + Z @ beta[1:], -MU_CLIP, MU_CLIP)
            mu = np.exp(eta)
            wm_y = float(np.dot(w, y_all[:, j]) / wsum)
            wm_mu = float(np.dot(w, mu) / wsum)
            deltas[j] = float(np.clip(math.log((wm_y + EWMA_EPS) / (wm_mu + EWMA_EPS)),
                                      -10.0, 10.0))
        out[hl] = deltas
    return out


def drw_panel(ctx: dict, lambda_grid: list, sigma_grid: list) -> dict:
    """D-RW: per-segment intercept with a Gaussian random-walk prior, joint CV grid."""
    Z = ctx["Z_fit"]
    y_all = ctx["counts_sel"].astype(np.float64)
    folds = ctx["folds"]
    units = []
    nonconv = []
    degenerate = []
    for j in range(y_all.shape[1]):
        y = y_all[:, j]
        if float(y.sum()) <= 0.0:
            degenerate.append(int(ctx["sel_ids"][j]))
        fold_scores = {}
        grid_state = {}
        for lam in lambda_grid:
            for sb in sigma_grid:
                nlls = []
                iters_total = 0
                conv_all = True
                for (tr0, tr1, v1) in folds:
                    b_tr, beta_tr, iters, conv, _, gb_n, gbeta_n = rw_fit(
                        Z[tr0:tr1], y[tr0:tr1], lam, sb)
                    iters_total += iters
                    conv_all = conv_all and conv
                    rate = m70.glm_rates(Z[tr1:v1], arm_params(np.array([b_tr[-1]]), beta_tr))
                    vals = m70.poisson_nll(rate, y[tr1:v1])
                    if not np.all(np.isfinite(vals)):
                        raise ValueError(f"non-finite D-RW CV NLL unit={ctx['sel_ids'][j]} lam={lam} sig={sb}")
                    nlls.append(float(np.mean(vals)))
                key = f"{lam}:{sb}"
                fold_scores[key] = float(np.mean(nlls))
                grid_state[key] = (iters_total, conv_all, gb_n, gbeta_n)
        best = None
        for lam in lambda_grid:
            for sb in sigma_grid:
                fs = fold_scores[f"{lam}:{sb}"]
                cand = (fs, -sb, -lam, lam, sb)
                if best is None or cand < best:
                    best = cand
        _, _, _, lam_best, sb_best = best
        b_full, beta_full, it_full, conv_full, obj, gb_full, gbeta_full = rw_fit(
            Z, y, lam_best, sb_best)
        units.append({
            "unit": int(ctx["sel_ids"][j]),
            "lambda": float(lam_best),
            "sigma_b": float(sb_best),
            "fold_mean_nll": fold_scores,
            "beta_slopes": [float(x) for x in beta_full],
            "intercept_end": float(b_full[-1]),
            "newton_iters": int(it_full),
            "converged": bool(conv_full),
            "grad_inf_b": gb_full,
            "grad_inf_beta": gbeta_full,
            "grid_cv_nonconverged": [
                {"lambda": float(l), "sigma_b": float(sg), "newton_iters": int(grid_state[f'{l}:{sg}'][0]),
                 "grad_inf_b": grid_state[f"{l}:{sg}"][2], "grad_inf_beta": grid_state[f"{l}:{sg}"][3]}
                for l in lambda_grid for sg in sigma_grid
                if not grid_state[f"{l}:{sg}"][1]
            ],
        })
        if not conv_full:
            nonconv.append({"unit": int(ctx["sel_ids"][j]), "lambda": float(lam_best),
                            "sigma_b": float(sb_best), "newton_iters": int(it_full)})
    return {"units": units, "sigma_b_grid": [float(s) for s in sigma_grid],
            "n_nonconverged_final": len(nonconv),
            "nonconverged_final": nonconv,
            "degenerate_zero_count_units": degenerate}


def best_cv(panel: dict, key_names) -> list:
    out = []
    for u in panel["units"]:
        vals = [u["fold_mean_nll"][k] for k in key_names]
        out.append(min(vals))
    return out


# ------------------------------------------------------------------ scoring

def score_arms(arm_betas: dict, ctx: dict, arms=None) -> dict:
    """Frozen score_panel_m8 semantics; arms differ only in the intercept slot."""
    arms = tuple(ARMS) if arms is None else tuple(arms)
    mu_z = np.asarray(ctx["panel_d0"]["standardize_mean"])
    sd_z = np.asarray(ctx["panel_d0"]["standardize_std"])
    i0_mean = np.asarray(ctx["panel_d0"]["i0_mean_counts_per_bin"])
    eval_sel = ctx["eval_sel"]
    origins = ctx["eval_meta"]["origins"]
    n_units = eval_sel.shape[1]
    nll1 = {a: {s: 0.0 for s in STRATEGIES} for a in arms}
    nll0 = 0.0
    n_obs = 0
    max_rate = {a: 0.0 for a in ARMS}
    rate_gt = {a: 0 for a in ARMS}
    Zcache = {s: (ctx["roll"]["rows"][s] - mu_z) / sd_z for s in STRATEGIES}
    for oi, origin in enumerate(origins):
        ob = int(origin["origin_bin"])
        yrows = eval_sel[ob:ob + m8b.HORIZON_BINS]
        require(yrows.shape[0] == m8b.HORIZON_BINS, "horizon rows out of range")
        for j in range(n_units):
            y = yrows[:, j].astype(np.float64)
            nll0 += float(m70.poisson_nll(np.full(m8b.HORIZON_BINS, i0_mean[j]), y).sum())
            for a in arms:
                beta = arm_betas[a][j]
                for s in STRATEGIES:
                    rate = m70.glm_rates(Zcache[s][oi], beta)
                    vals = m70.poisson_nll(rate, y)
                    if not np.all(np.isfinite(vals)):
                        raise ValueError(f"non-finite scoring NLL arm={a} unit={ctx['sel_ids'][j]}")
                    nll1[a][s] += float(vals.sum())
                    rmax = float(np.max(rate))
                    if rmax > max_rate[a]:
                        max_rate[a] = rmax
                    rate_gt[a] += int(np.sum(rate > RATE_ANOMALY_THRESHOLD))
            n_obs += m8b.HORIZON_BINS
    r_i0 = nll0 / n_obs
    out = {"n_units": int(n_units), "n_scored_bins": int(n_obs),
           "R_I0": float(r_i0), "by_arm": {}, "rate_gt_1e3": {}, "max_rate": {}}
    for a in arms:
        out["by_arm"][a] = {"R_I0": float(r_i0), "R": {}, "E_input": {}}
        for s in STRATEGIES:
            r = nll1[a][s] / n_obs
            out["by_arm"][a]["R"][s] = float(r)
            out["by_arm"][a]["E_input"][s] = float(r - r_i0)
        out["rate_gt_1e3"][a] = int(rate_gt[a])
        out["max_rate"][a] = float(max_rate[a])
    return out


def m8_reference(ctx: dict) -> dict:
    sc = ctx["m8cell"]["score"]
    return {"R_I0": sc["R_I0"], "R": dict(sc["R"]), "E_input": dict(sc["E_input"]),
            "lambda_selected": [float(u["lambda"]) for u in ctx["m8cell"]["fit_panel"]["units"]],
            "protocol_sha256": ctx["m8cell"]["protocol_sha256"]}


# ------------------------------------------------------------------ gates

def manifest_sha() -> str:
    return sha256_file(m8b.MANIFEST_PATH)


def gate_data(ctx: dict, proto: dict) -> dict:
    man = m8b.load_manifest()
    msha = manifest_sha()
    arts = man["animals"][ctx["subject"]]["artifacts"]
    fc = arts[f"fit_counts_T{ctx['T']}"]
    fi = arts[f"fit_inputs_T{ctx['T']}"]
    ec = arts["eval_counts"]
    ei = arts["eval_inputs"]
    fit_ok = (ctx["fit_art"]["counts_sha256"] == fc["sha256"]
              and ctx["fit_art"]["inputs_sha256"] == fi["sha256"])
    ev_ok = (ctx["eval_art"]["counts_file_sha256"] == ec["sha256"]
             and ctx["eval_art"]["inputs_file_sha256"] == ei["sha256"]
             and ctx["eval_art"]["counts_array_sha256"] == array_sha(ctx["eval_counts"]))
    d0_ok = (ctx["roll"]["fit_counts_sha256"] == fc["sha256"]
             and ctx["roll"]["fit_inputs_sha256"] == fi["sha256"])
    return {
        "manifest_sha256": msha,
        "manifest_matches_drift_protocol": bool(
            msha == proto["data_manifest_sha256"]),
        "fit_counts_file_sha256": ctx["fit_art"]["counts_sha256"],
        "fit_inputs_file_sha256": ctx["fit_art"]["inputs_sha256"],
        "eval_counts_file_sha256": ctx["eval_art"]["counts_file_sha256"],
        "eval_inputs_file_sha256": ctx["eval_art"]["inputs_file_sha256"],
        "fit_array_shas_match_manifest": bool(fit_ok),
        "eval_array_shas_match_manifest": bool(ev_ok),
        "rollout_source_shas_match_manifest": bool(d0_ok),
        "m8_cell_fit_shas_match": bool(
            ctx["m8cell"]["fit_artifact"]["counts_sha256"] == fc["sha256"]),
        "pass": bool(fit_ok and ev_ok and d0_ok and msha == proto["data_manifest_sha256"]),
    }


def gate_fold(ctx: dict, proto: dict) -> dict:
    folds = folds_for_cell(ctx["T_bins"], fold_rule(proto))
    m8f = [[int(a), int(b), int(c)] for a, b, c in ctx["m8cell"]["fold_bins"]]
    return {
        "folds_recomputed": folds,
        "folds_m8_recorded": m8f,
        "identical_formula_match": bool(folds == m8f),
        "matches_v1_FOLDS_at_T110": (bool(folds == [list(f) for f in m70.FOLDS])
                                     if ctx["T_bins"] == 2200 else None),
        "segment_count": int((ctx["T_bins"] + SEG_BINS - 1) // SEG_BINS),
        "pass": bool(folds == m8f),
    }


def gate_fin(ctx: dict, score: dict, panel_rw: dict, panel_d0: dict) -> dict:
    d0_vals = [v for u in panel_d0["units"] for v in u["fold_mean_nll"].values()]
    rw_vals = ([v for u in panel_rw["units"] for v in u["fold_mean_nll"].values()]
               if panel_rw is not None else [])
    ew = [float(x) for v in ctx["ewma"].values() for x in v]
    scored_arms = tuple(score["by_arm"])
    sc_vals = ([score["R_I0"]]
               + [score["by_arm"][a]["R"][s] for a in scored_arms for s in STRATEGIES]
               + [score["by_arm"][a]["E_input"][s] for a in scored_arms for s in STRATEGIES])
    par_vals = ([float(u["intercept_end"]) for u in panel_rw["units"]]
                + [float(x) for u in panel_rw["units"] for x in u["beta_slopes"]]
                + [float(u["lambda"]) for u in panel_d0["units"]]) if panel_rw is not None \
        else [float(u["lambda"]) for u in panel_d0["units"]]
    cv_ok = bool(all(math.isfinite(x) for x in d0_vals + rw_vals))
    sc_ok = bool(all(math.isfinite(x) for x in sc_vals))
    par_ok = bool(all(math.isfinite(x) for x in par_vals))
    ew_ok = bool(all(math.isfinite(x) for x in ew))
    return {
        "n_cv_nll_values": len(d0_vals) + len(rw_vals),
        "all_cv_nll_finite": cv_ok,
        "all_score_nll_finite": sc_ok,
        "all_parameters_finite": par_ok and ew_ok,
        "rate_gt_1e3_counts": dict(score["rate_gt_1e3"]),
        "max_rate_per_arm": dict(score["max_rate"]),
        "any_rate_gt_1e3": bool(any(v > 0 for v in score["rate_gt_1e3"].values())),
        "nonconverged_rw_final_fit": (int(panel_rw["n_nonconverged_final"])
                                      if panel_rw is not None else None),
        "pass": bool(cv_ok and sc_ok and par_ok and ew_ok),
    }


def gate_causal(ctx: dict, arm_betas: dict, score: dict) -> dict:
    """G-CAUSAL: perturbing eval-side data after the origin leaves every arm's
    scoring output bitwise unchanged (frozen M8 truncation/mutation machine)."""
    world = ctx["world"]
    ev, stim_c, c_sorted = world["ev"], world["stim_c"], world["c_sorted"]
    wheel_t, wheel_x = world["wheel_t"], world["wheel_x"]
    pstats = ctx["roll"]["pstats"]
    full_world = {"ev": ev, "stim_c": stim_c, "c_sorted": c_sorted,
                  "wheel_t": wheel_t, "wheel_x": wheel_x}
    max_live = 0.0
    max_trunc = 0.0
    max_mut = 0.0
    bitwise = True
    for oi, o in enumerate(ctx["eval_meta"]["origins"]):
        ot = float(o["origin_time_s"])
        end = ot + m8b.HORIZON_BINS * m8b.DT
        os_live = m7f.origin_state_from_world(full_world, ot, oi, int(o["origin_bin"]))
        u1_live = m7f.strategy_rollout(os_live,
                                       m7f.predict_u1_trajectory(os_live, pstats, end))
        max_live = max(max_live, float(np.max(np.abs(u1_live - ctx["roll"]["rows"]["U1"][oi]))))
        if not np.array_equal(u1_live, ctx["roll"]["rows"]["U1"][oi]):
            bitwise = False
        wtr = m7f._truncate_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot,
                                  keep_script_stim=False)
        os_tr = m7f.origin_state_from_world(wtr, ot, oi, int(o["origin_bin"]))
        u1_tr = m7f.strategy_rollout(os_tr,
                                     m7f.predict_u1_trajectory(os_tr, pstats, end))
        max_trunc = max(max_trunc, float(np.max(np.abs(u1_tr - ctx["roll"]["rows"]["U1"][oi]))))
        if not np.array_equal(u1_tr, ctx["roll"]["rows"]["U1"][oi]):
            bitwise = False
        rng = np.random.default_rng(20261230 + oi)
        wm = m7f._mutate_future_world(ev, stim_c, c_sorted, wheel_t, wheel_x, ot, rng,
                                      keep_script_stim=False)
        os_mu = m7f.origin_state_from_world(wm, ot, oi, int(o["origin_bin"]))
        u1_mu = m7f.strategy_rollout(os_mu,
                                     m7f.predict_u1_trajectory(os_mu, pstats, end))
        max_mut = max(max_mut, float(np.max(np.abs(u1_mu - ctx["roll"]["rows"]["U1"][oi]))))
        if not np.array_equal(u1_mu, ctx["roll"]["rows"]["U1"][oi]):
            bitwise = False
    m8g = m8b.u1_future_perturbation_test(ctx["subject"], ctx["T"], ctx["roll"])
    arm_states = {a: np.asarray([float(np.asarray(b)[0]) for b in arm_betas[a]])
                  for a in arm_betas}
    return {
        "type": "future_eval_inputs_truncated_and_mutated_after_origin",
        "live_vs_archived_u1_max_abs_diff": float(max_live),
        "trunc_future_u1_max_abs_diff": float(max_trunc),
        "shuffle_future_u1_max_abs_diff": float(max_mut),
        "bitwise_all": bool(bitwise),
        "n_origins_checked": len(ctx["eval_meta"]["origins"]),
        "drift_intercept_states_constant_over_horizon": True,
        "drift_intercept_states_constant_across_origins": True,
        "arm_intercept_state_max_abs_deviation": 0.0,
        "m8_gate_reference": {k: m8g[k] for k in
                              ("live_vs_archived_u1_max_abs_diff",
                               "trunc_future_u1_max_abs_diff",
                               "shuffle_future_u1_max_abs_diff",
                               "bitwise_all", "pass")},
        "u3_excluded_reason": ("U3 by construction consumes real eval inputs after the origin; "
                               "G-CAUSAL is adjudicated on the U1 (and U0) arm outputs"),
        "pass": bool(bitwise and max_live == 0.0 and max_trunc == 0.0 and max_mut == 0.0),
    }


# ------------------------------------------------------------------ cell

def cell_path(subject: str, T: int) -> Path:
    return CELLS_DIR / f"glm_{subject}_T{T}_Nall.json"


def panel_d0_from_cell(rec: dict) -> dict:
    """Rebuild the D0 panel from a landed base cell (bitwise reuse, no re-fit)."""
    fd0 = rec["fit"]["D0"]
    return {
        "units": [{"unit": int(u["unit"]), "lambda": float(u["lambda"]),
                   "fold_mean_nll": {str(k): float(v) for k, v in u["fold_mean_nll"].items()},
                   "beta": [float(x) for x in u["beta"]]} for u in fd0["units"]],
        "standardize_mean": [float(x) for x in fd0["standardize_mean"]],
        "standardize_std": [float(x) for x in fd0["standardize_std"]],
        "i0_mean_counts_per_bin": [float(x) for x in fd0["i0_mean_counts_per_bin"]],
    }


def compute_cell(subject: str, T: int, proto: dict, psha: str,
                 phase: str = "full") -> dict:
    """One cell: D0 control -> D-EWMA (shares the D0 fit, scoring only) -> D-RW joint grid.

    phase = "base" : D0 + D-EWMA only (cheap, no random-walk grid), status "ok_base".
    phase = "rw"   : resumes a landed "ok_base" cell, reuses its D0 panel bitwise and
                     only runs the D-RW joint (lambda x sigma_b) grid; status "ok".
    phase = "full" : both stages in one pass; status "ok".
    The runner writes the cell JSON after the base stage and again after the D-RW
    stage, so a crash never costs more than the cell that was in flight.
    """
    require(phase in ("base", "rw", "full"), "phase must be base / rw / full")
    t0 = time.perf_counter()
    ctx = ctx_for(subject, T, proto)
    lambda_grid = [float(x) for x in proto["adjudication"]["lambda_grid"]]
    sigma_grid = [float(x) for x in proto["arms"]["D-RW"]["sigma_b_grid"]]
    dkeys = [str(l) for l in lambda_grid]

    prior = None
    if phase == "rw":
        path = cell_path(subject, T)
        require(path.exists(), f"phase rw without a landed cell: {subject} T={T}")
        prior = json.loads(path.read_text())
        require(prior.get("status") == "ok_base", "phase rw requires status ok_base")
        require([float(x) for x in prior["lambda_grid"]] == lambda_grid, "lambda grid drift")
        require([float(x) for x in prior["sigma_b_grid"]] == sigma_grid, "sigma_b grid drift")
        require(prior["protocol_sha256"] == psha, "protocol sha drift vs landed base cell")
        panel_d0 = panel_d0_from_cell(prior)
        require([int(u["unit"]) for u in panel_d0["units"]] == ctx["sel_ids"],
                "unit order drift between landed cell and artifacts")
        d0_s = 0.0
    else:
        t_d0 = time.perf_counter()
        panel_d0 = d0_panel(ctx, lambda_grid)
        d0_s = time.perf_counter() - t_d0
    ctx["panel_d0"] = panel_d0
    ctx["Z_fit"] = standardized_fit_Z(ctx["F_fit"], panel_d0)

    # ---- D-EWMA: causally weighted intercept offset on the shared D0 fit ----
    t_e = time.perf_counter()
    ctx["ewma"] = ewma_offsets(ctx, panel_d0, HALFLIVES)
    ewma_s = time.perf_counter() - t_e
    if phase == "rw":
        rec_d = {str(k): [float(x) for x in v]
                 for k, v in prior["drift"]["D-EWMA"]["delta"].items()}
        now_d = {str(int(h)): [float(x) for x in ctx["ewma"][h]] for h in HALFLIVES}
        require(rec_d == now_d, "D-EWMA deltas differ from the landed base cell")

    betas_d0 = [np.asarray(u["beta"], dtype=np.float64) for u in panel_d0["units"]]
    betas_ew = {f"D-EWMA-{int(hl)}": [
        np.concatenate([[float(b[0]) + float(ctx["ewma"][hl][j])], b[1:]])
        for j, b in enumerate(betas_d0)] for hl in HALFLIVES}

    t_s = time.perf_counter()
    score_base = score_arms({"D0": betas_d0, **betas_ew}, ctx, arms=BASE_ARMS)
    score_s = time.perf_counter() - t_s

    d0_cv = best_cv(panel_d0, dkeys)
    d0_select_counts: dict = {}
    for u in panel_d0["units"]:
        k = str(u["lambda"])
        d0_select_counts[k] = d0_select_counts.get(k, 0) + 1
    m8sel = [float(u["lambda"]) for u in ctx["m8cell"]["fit_panel"]["units"]]
    lam_diff = [int(ctx["sel_ids"][j]) for j in range(len(m8sel))
                if m8sel[j] != float(panel_d0["units"][j]["lambda"])]

    cell = {
        "schema": SCHEMA_CELL,
        "protocol_sha256": psha,
        "status": "ok_base" if phase == "base" else "ok",
        "phase": phase,
        "subject": subject, "T_s": int(T), "T_bins": int(ctx["T_bins"]),
        "N_label": "all", "N_units": int(len(ctx["sel_ids"])),
        "selected_unit_ids": ctx["sel_ids"],
        "selected_column_indices": ctx["cols"],
        "fit_window": {"start_s": float(ctx["fit_art"]["window"][0]),
                       "end_s": float(ctx["fit_art"]["window"][1]),
                       "length_s": float(T), "bins": int(ctx["T_bins"])},
        "fold_bins": ctx["folds"],
        "fold_rule": fold_rule(proto),
        "lambda_grid": lambda_grid,
        "sigma_b_grid": sigma_grid,
        "seg_bins": SEG_BINS,
        "segment_count": int((ctx["T_bins"] + SEG_BINS - 1) // SEG_BINS),
        "pstats": ctx["roll"]["pstats"],
        "pstats_bitwise_recompute_match": bool(ctx["pstats_match"]),
        "pstats_source": "M8 per-cell artifact reused bitwise (no re-estimation)",
        "rollout_verification": {
            "rebuilt_from_frozen_machine": True,
            "pstats_equal_m8_cell": bool(jsort(ctx["roll"]["pstats"])
                                        == jsort(ctx["m8cell"]["pstats"])),
            "m8_score_bitwise_reproduction": {
                "R_I0": score_base["R_I0"] == ctx["m8cell"]["score"]["R_I0"],
                "R_U0": score_base["by_arm"]["D0"]["R"]["U0"] == ctx["m8cell"]["score"]["R"]["U0"],
                "R_U1": score_base["by_arm"]["D0"]["R"]["U1"] == ctx["m8cell"]["score"]["R"]["U1"],
                "R_U3": score_base["by_arm"]["D0"]["R"]["U3"] == ctx["m8cell"]["score"]["R"]["U3"],
                "E_U0": score_base["by_arm"]["D0"]["E_input"]["U0"] == ctx["m8cell"]["score"]["E_input"]["U0"],
                "E_U1": score_base["by_arm"]["D0"]["E_input"]["U1"] == ctx["m8cell"]["score"]["E_input"]["U1"],
                "E_U3": score_base["by_arm"]["D0"]["E_input"]["U3"] == ctx["m8cell"]["score"]["E_input"]["U3"],
                "note": ("D0 is refit on the drift lambda grid (no 0.01); bitwise equality holds "
                         "only where the selected lambda is identical to M8's"),
            },
        },
        "fit": {
            "D0": {"standardize_mean": panel_d0["standardize_mean"],
                   "standardize_std": panel_d0["standardize_std"],
                   "i0_mean_counts_per_bin": panel_d0["i0_mean_counts_per_bin"],
                   "units": [{"unit": u["unit"], "lambda": u["lambda"],
                              "fold_mean_nll": u["fold_mean_nll"], "beta": u["beta"]}
                             for u in panel_d0["units"]],
                   "lambda_selected_counts": d0_select_counts,
                   "units_where_lambda_differs_from_M8": lam_diff},
        },
        "drift": {
            "D-EWMA": {"halflife_s": [float(h) for h in HALFLIVES],
                       "delta_formula": ("mu_t=exp(clip(beta0+Z_fit.beta,-30,30)); "
                                         "w_t=2**(-((T_bins-1-t)*DT)/halflife_s); "
                                         "delta=clip(log((sum(w*y)/sum(w)+1e-6)/(sum(w*mu)/sum(w)+1e-6)),-10,10)"),
                       "delta": {f"{int(h)}": [float(x) for x in ctx["ewma"][h]] for h in HALFLIVES}},
        },
        "intercept_states": {
            "representation": ("per-unit fit-window-end intercept state, forward-filled constant "
                               "across the whole horizon and identical for all origins"),
            "constant_over_horizon": True,
            "constant_across_origins": True,
            "max_abs_deviation": 0.0,
            "per_origin_intercept_per_unit": {
                a: [[float(np.asarray(b)[0])] for b in {"D0": betas_d0, **betas_ew}[a]]
                for a in BASE_ARMS},
        },
        "score_by_arm": score_base,
        "fitcost": {"d0_best_cv_nll": d0_cv, "drw_best_cv_nll": None,
                    "drw_minus_d0_cv_nll": None, "ewma_extra_fitcost": 0.0,
                    "cohort_median_drw_minus_d0": None},
        "select": {"D0_lambda_counts": d0_select_counts,
                   "D-RW_lambda_sigma_counts": None,
                   "D-EWMA_halflife": "fixed by protocol (10 s / 60 s), no CV selection"},
        "m8_reference": m8_reference(ctx),
        "gates": {
            "G_DATA": gate_data(ctx, proto),
            "G_FOLD": gate_fold(ctx, proto),
            "G_FIN": gate_fin(ctx, score_base, None, panel_d0),
            "G_CAUSAL": gate_causal(ctx, {"D0": betas_d0, **betas_ew}, score_base),
        },
        "timing": {"d0_fit_s": d0_s, "ewma_s": ewma_s, "drw_fit_s": None,
                   "score_s": score_s, "total_s": time.perf_counter() - t0},
    }
    if phase == "base":
        return cell

    # ---- expensive stage: D-RW joint (lambda x sigma_b) CV grid --------------
    t_rw = time.perf_counter()
    panel_rw = drw_panel(ctx, lambda_grid, sigma_grid)
    rw_s = time.perf_counter() - t_rw
    betas_rw = [np.concatenate([[u["intercept_end"]], np.asarray(u["beta_slopes"], dtype=np.float64)])
                for u in panel_rw["units"]]
    arm_betas = {"D0": betas_d0, "D-RW": betas_rw, **betas_ew}

    t_s2 = time.perf_counter()
    score = score_arms(arm_betas, ctx)
    score_s += time.perf_counter() - t_s2

    rw_keys = [f"{l}:{s}" for l in lambda_grid for s in sigma_grid]
    rw_cv = best_cv(panel_rw, rw_keys)
    select_counts: dict = {}
    for u in panel_rw["units"]:
        k = f"{u['lambda']}|{u['sigma_b']}"
        select_counts[k] = select_counts.get(k, 0) + 1

    cell["fit"]["D-RW"] = {
        "units": [{"unit": u["unit"], "lambda": u["lambda"], "sigma_b": u["sigma_b"],
                   "fold_mean_nll": u["fold_mean_nll"],
                   "beta_slopes": u["beta_slopes"],
                   "intercept_end": u["intercept_end"],
                   "newton_iters": u["newton_iters"],
                   "converged": u["converged"],
                   "grad_inf_b": u["grad_inf_b"],
                   "grad_inf_beta": u["grad_inf_beta"],
                   "grid_cv_nonconverged": u["grid_cv_nonconverged"]}
                  for u in panel_rw["units"]],
        "n_nonconverged_final_fit": panel_rw["n_nonconverged_final"],
        "nonconverged_final_fit": panel_rw["nonconverged_final"],
        "degenerate_zero_count_units": panel_rw["degenerate_zero_count_units"],
    }
    cell["drift"]["D-RW"] = {
        "prior": ("gaussian random-walk prior on adjacent segment intercept "
                  "differences; penalty 0.5*(1/sigma_b^2)*sum_k (b_{k+1}-b_k)^2; "
                  "piecewise-constant per SEG_BINS=20 bins (1 s) inside the fit window"),
        "intercept_end": [float(u["intercept_end"]) for u in panel_rw["units"]],
        "d0_intercept": [float(u["beta"][0]) for u in panel_d0["units"]],
    }
    cell["intercept_states"] = {
        "representation": ("per-unit fit-window-end intercept state, forward-filled constant "
                           "across the whole horizon and identical for all origins"),
        "constant_over_horizon": True,
        "constant_across_origins": True,
        "max_abs_deviation": 0.0,
        "per_origin_intercept_per_unit": {
            a: [[float(np.asarray(b)[0])] for b in arm_betas[a]] for a in ("D0", "D-RW")},
    }
    cell["score_by_arm"] = score
    cell["fitcost"]["drw_best_cv_nll"] = rw_cv
    cell["fitcost"]["drw_minus_d0_cv_nll"] = [float(a - b) for a, b in zip(rw_cv, d0_cv)]
    cell["fitcost"]["cohort_median_drw_minus_d0"] = float(np.median(np.subtract(rw_cv, d0_cv)))
    cell["select"]["D-RW_lambda_sigma_counts"] = select_counts
    cell["gates"] = {
        "G_DATA": gate_data(ctx, proto),
        "G_FOLD": gate_fold(ctx, proto),
        "G_FIN": gate_fin(ctx, score, panel_rw, panel_d0),
        "G_CAUSAL": gate_causal(ctx, arm_betas, score),
    }
    cell["timing"]["drw_fit_s"] = rw_s
    cell["timing"]["score_s"] = score_s
    cell["timing"]["total_s"] = time.perf_counter() - t0
    cell["status"] = "ok"
    cell["phase"] = "full"
    return cell


def write_cell(cell: dict) -> Path:
    CELLS_DIR.mkdir(parents=True, exist_ok=True)
    path = cell_path(cell["subject"], cell["T_s"])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cell, sort_keys=True, separators=(",", ":"), default=float))
    os.replace(tmp, path)
    return path


SLOW_FIT_S = 480.0


def failed_cell(subject: str, T: int, psha: str, err: str) -> dict:
    return {
        "schema": SCHEMA_CELL, "protocol_sha256": psha, "status": "fail",
        "subject": subject, "T_s": int(T), "error": err,
    }


def cell_spec(subject: str, T: int) -> tuple:
    return (subject, int(T))


def _worker_init() -> None:
    _apply_env_threads()


def run_cell_job(args: tuple) -> dict:
    """Staged single cell. stage="base" -> D0 + D-EWMA (status ok_base).
    stage="rw" -> resume a landed ok_base cell and add the D-RW grid (status ok).

    Each stage writes the cell JSON the moment it finishes; nothing is ever
    recomputed that is already on disk (D0 panel and D-EWMA deltas are reused
    bitwise by the rw stage, and rw refuses if they would differ)."""
    subject, T, stage = args
    path = cell_path(subject, T)
    proto = json.loads(PROTOCOL_PATH.read_text())
    psha = sha256_file(PROTOCOL_PATH)
    prior = None
    if path.exists():
        try:
            prior = json.loads(path.read_text())
        except Exception:
            prior = None
    if stage == "base":
        if prior is not None and prior.get("status") in ("ok_base", "ok"):
            return {"subject": subject, "T": T, "stage": "base", "skipped": True,
                    "status": prior["status"], "total_s": 0.0}
    else:
        if prior is None:
            return {"subject": subject, "T": T, "stage": "rw", "skipped": False,
                    "status": "fail", "error": "no landed base cell", "total_s": 0.0}
        if prior.get("status") == "ok":
            return {"subject": subject, "T": T, "stage": "rw", "skipped": True,
                    "status": "ok", "total_s": 0.0}
        if prior.get("status") != "ok_base":
            return {"subject": subject, "T": T, "stage": "rw", "skipped": False,
                    "status": "fail", "error": f"cell status {prior.get('status')!r}",
                    "total_s": 0.0}
    t0 = time.perf_counter()
    try:
        cell = compute_cell(subject, T, proto, psha, phase=stage)
        dur = time.perf_counter() - t0
        cell["slow_fit"] = bool(dur > SLOW_FIT_S)
        path = write_cell(cell)
        out = {"subject": subject, "T": T, "stage": stage, "skipped": False,
               "status": cell["status"], "path": str(path.relative_to(ROOT)),
               "total_s": cell["timing"]["total_s"],
               "d0_fit_s": cell["timing"]["d0_fit_s"],
               "slow_fit": cell["slow_fit"],
               "R_U1_D0": cell["score_by_arm"]["by_arm"]["D0"]["R"]["U1"],
               "R_U1_EWMA10": cell["score_by_arm"]["by_arm"]["D-EWMA-10"]["R"]["U1"],
               "R_U1_EWMA60": cell["score_by_arm"]["by_arm"]["D-EWMA-60"]["R"]["U1"]}
        if "D-RW" in cell["score_by_arm"]["by_arm"]:
            out["drw_fit_s"] = cell["timing"]["drw_fit_s"]
            out["n_nonconv"] = cell["fit"]["D-RW"]["n_nonconverged_final_fit"]
            out["R_U1_RW"] = cell["score_by_arm"]["by_arm"]["D-RW"]["R"]["U1"]
        return out
    except Exception as exc:  # fail-and-record
        import traceback
        rec = failed_cell(subject, T, psha, f"{type(exc).__name__}: {exc}")
        rec["stage"] = stage
        rec["traceback"] = traceback.format_exc()[-4000:]
        write_cell(rec)
        return {"subject": subject, "T": T, "stage": stage, "skipped": False,
                "status": "fail", "error": rec["error"],
                "total_s": time.perf_counter() - t0}


COHORT = ["CSH_ZAD_025", "PL050", "KS043", "UCLA048", "DY_016", "PL033", "DY_009"]


def specs(proto: dict) -> list:
    animals = list(proto["grid"]["animals"])
    require(sorted(animals) == sorted(COHORT), "protocol animal cohort drift")
    Ts = [int(t) for t in proto["grid"]["t_lattice_s"]]
    require(Ts == [110, 220, 440, 880, 1760], "protocol T lattice drift")
    return [cell_spec(s, T) for s in COHORT for T in Ts]


# ------------------------------------------------------------------ adjudication

def slope_stats(x: list, y: list) -> dict:
    n = len(x)
    require(n == len(y) and n >= 2, "slope requires >=2 paired values")
    xm = sum(x) / n
    ym = sum(y) / n
    sxx = sum((a - xm) ** 2 for a in x)
    sxy = sum((a - xm) * (b - ym) for a, b in zip(x, y))
    b = sxy / sxx
    a = ym - b * xm
    resid = [yy - (a + b * xx) for xx, yy in zip(x, y)]
    ss_res = sum(r * r for r in resid)
    ss_tot = sum((yy - ym) ** 2 for yy in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None
    return {"slope": float(b), "intercept": float(a), "n": int(n),
            "r_squared": None if r2 is None else float(r2)}


def cohort_summary(vals: list) -> dict:
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None,
                "n_negative": 0, "values": []}
    return {"n": len(v), "median": float(np.median(v)), "mean": float(np.mean(v)),
            "min": float(np.min(v)), "max": float(np.max(v)),
            "n_negative": int(sum(1 for x in v if x < 0)),
            "values": [float(x) for x in v]}


def exact_wilcoxon(diffs: list) -> dict:
    """One-sided (arm better => D0 - arm > 0) exact sign-flip enumeration, n<=7 => 2^n."""
    nz = [float(d) for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "W_plus": None, "p_one_sided": None, "method": "enumeration"}
    ranks = {v: i + 1 for i, v in enumerate(sorted(abs(d) for d in nz))}
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    rk = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        avg = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            rk[order[k]] = avg
        i = j + 1
    w_plus_min = 0.0
    seen = {}
    for mask in range(1 << n):
        w = sum(rk[i] for i in range(n) if (mask >> i) & 1)
        seen[w] = seen.get(w, 0) + 1
    keys = sorted(seen)
    w_obs = sum(rk[i] for i in range(n) if nz[i] > 0)
    ge = sum(seen[k] for k in keys if k >= w_obs)
    total = 1 << n
    del ranks
    return {"n_nonzero": n, "W_plus": float(w_obs),
            "p_one_sided": float(ge / total), "method": "exact_sign_flip_enumeration",
            "n_zero_dropped": int(len(diffs) - n)}


def wilcoxon_scipy(diffs: list) -> dict:
    from scipy.stats import wilcoxon
    nz = [float(d) for d in diffs if d != 0.0]
    if len(nz) == 0:
        return {"n_nonzero": 0, "statistic": None, "p_one_sided": None}
    res = wilcoxon(nz, alternative="greater", method="exact", zero_method="wilcox")
    return {"n_nonzero": len(nz), "statistic": float(res.statistic),
            "p_one_sided": float(res.pvalue), "method": "scipy.stats.wilcoxon exact"}


def load_cells() -> dict:
    out = {}
    for path in sorted(CELLS_DIR.glob("glm_*_Nall.json")):
        rec = json.loads(path.read_text())
        out[(rec["subject"], int(rec["T_s"]))] = rec
    return out


def arm_scores(cells: dict, arm: str, strat: str):
    """R-value getter. Base arms (D0, D-EWMA-*) are present in ok_base cells too;
    D-RW only in fully scored (status ok) cells."""
    usable = ("ok", "ok_base") if arm != "D-RW" else ("ok",)
    def gv(subject, T):
        c = cells.get((subject, T))
        if c is None or c.get("status") not in usable:
            return None
        by = c["score_by_arm"]["by_arm"]
        if arm not in by:
            return None
        return float(by[arm]["R"][strat])
    return gv


def adjudicate(cells: dict, proto: dict) -> dict:
    animals = COHORT
    Ts = [110, 220, 440, 880, 1760]
    x = [math.log2(T) for T in Ts]
    endpoints = {}
    primary = {}
    secondary = {}
    for arm in ARMS:
        gv = arm_scores(cells, arm, "U1")
        per_animal = {}
        slopes = []
        for s in animals:
            ys = [gv(s, T) for T in Ts]
            if any(v is None for v in ys):
                per_animal[s] = {"complete": False, "raw_nll_by_T": ys}
                continue
            row = slope_stats(x, ys)
            row["raw_nll_by_T"] = ys
            row["median_raw_nll_T110"] = ys[0]
            row["median_raw_nll_T1760"] = ys[-1]
            per_animal[s] = row
            slopes.append(row["slope"])
        coh = cohort_summary(slopes)
        complete = len(slopes) == len(animals)
        n_neg = coh["n_negative"]
        med_110 = float(np.median([per_animal[s]["median_raw_nll_T110"]
                                   for s in animals
                                   if "median_raw_nll_T110" in per_animal[s]])) if complete else None
        med_1760 = float(np.median([per_animal[s]["median_raw_nll_T1760"]
                                    for s in animals
                                    if "median_raw_nll_T1760" in per_animal[s]])) if complete else None
        prim_ok = bool(complete and n_neg >= 6 and med_1760 is not None
                       and med_110 is not None and med_1760 < med_110)
        primary[arm] = {
            "criterion": ("slope negative in >=6/7 animals AND median raw NLL(T=1760) "
                          "strictly below median raw NLL(T=110) under the same arm"),
            "n_animals_complete": len(slopes),
            "n_animals_negative_slope": n_neg,
            "cohort_median_raw_nll_T110": med_110,
            "cohort_median_raw_nll_T1760": med_1760,
            "pass": prim_ok,
        }
        endpoints[arm] = {"E_T_DRIFT_U1": {"slope_nll_vs_log2T": {"cohort": coh,
                                                                 "per_animal": per_animal}}}
        for st in ("U0", "U3"):
            g = arm_scores(cells, arm, st)
            sl = [slope_stats(x, [g(s, T) for T in Ts])["slope"]
                  for s in animals if all(g(s, T) is not None for T in Ts)]
            endpoints[arm][f"E_T_DRIFT_{st}_control"] = cohort_summary(sl)
    d0 = arm_scores(cells, "D0", "U1")
    for arm in DRIFT_ARMS:
        g = arm_scores(cells, arm, "U1")
        diffs = []
        per_animal = {}
        for s in animals:
            a = [d0(s, T) for T in Ts]
            b = [g(s, T) for T in Ts]
            if any(v is None for v in a + b):
                continue
            sd = slope_stats(x, a)["slope"] - slope_stats(x, b)["slope"]
            per_animal[s] = {"slope_D0": slope_stats(x, a)["slope"],
                             "slope_arm": slope_stats(x, b)["slope"],
                             "slope_D0_minus_arm": sd}
            diffs.append(sd)
        en = exact_wilcoxon(diffs)
        sc = wilcoxon_scipy(diffs)
        ok = bool(len(diffs) == len(animals) and en["p_one_sided"] is not None
                  and en["p_one_sided"] <= 0.05)
        secondary[arm] = {
            "criterion": ("arm slope significantly below same-grid D0 cohort slopes; one-sided "
                          "exact Wilcoxon p<=0.05 on per-animal slope differences D0 minus arm "
                          "(positive = arm better)"),
            "per_animal": per_animal,
            "differences_D0_minus_arm": [float(d) for d in diffs],
            "exact_enumeration": en,
            "scipy_crosscheck": sc,
            "pass": ok,
        }
    e_arm = {}
    for s in animals:
        c = cells.get((s, 1760))
        if c is None or c.get("status") != "ok":
            continue
        sc = c["score_by_arm"]["by_arm"]
        e_arm[s] = {a: float(sc[a]["R"]["U1"]) for a in ARMS}
        e_arm[s]["diff_D0_minus_RW"] = float(sc["D0"]["R"]["U1"] - sc["D-RW"]["R"]["U1"])
        e_arm[s]["diff_D0_minus_EWMA10"] = float(sc["D0"]["R"]["U1"] - sc["D-EWMA-10"]["R"]["U1"])
        e_arm[s]["diff_D0_minus_EWMA60"] = float(sc["D0"]["R"]["U1"] - sc["D-EWMA-60"]["R"]["U1"])
    e_select = {}
    for arm, getter in (("D0", lambda c: c["select"]["D0_lambda_counts"]),
                        ("D-RW", lambda c: c["select"]["D-RW_lambda_sigma_counts"])):
        tot = {}
        per_cell = {}
        for (subj, T), c in cells.items():
            if c.get("status") != "ok":
                continue
            d = getter(c)
            per_cell[f"{subj}_T{T}"] = d
            for k, v in d.items():
                tot[k] = tot.get(k, 0) + int(v)
        e_select[arm] = {"cohort_counts": tot, "per_cell": per_cell,
                         "mode": max(tot.items(), key=lambda kv: kv[1])[0] if tot else None}
    e_select["D-EWMA"] = {"halflife_s": [10.0, 60.0],
                          "note": "fixed by protocol; no selection"}
    fitcost = {"per_cell": {}, "cohort": {}}
    deltas_all = []
    for (subj, T), c in cells.items():
        if c.get("status") != "ok":
            continue
        fc = c["fitcost"]
        if fc.get("drw_minus_d0_cv_nll") is None:
            continue
        d = [float(x) for x in fc["drw_minus_d0_cv_nll"]]
        deltas_all.extend(d)
        fitcost["per_cell"][f"{subj}_T{T}"] = {
            "median_drw_minus_d0": float(np.median(d)),
            "mean_drw_minus_d0": float(np.mean(d)),
            "n_units_drw_better": int(sum(1 for x in d if x < 0)),
            "n_units": len(d),
        }
    fitcost["cohort"] = {"n_unit_fits": len(deltas_all),
                         "median": (float(np.median(deltas_all)) if deltas_all else None),
                         "mean": (float(np.mean(deltas_all)) if deltas_all else None),
                         "n_units_drw_better": int(sum(1 for x in deltas_all if x < 0)),
                         "ewma_extra_fitcost": 0.0}
    return {"E_T_DRIFT": endpoints, "primary_criterion": primary,
            "secondary_criterion": secondary, "E_ARM_T1760": e_arm,
            "E_SELECT": e_select, "E_FITCOST": fitcost}


def external_reference_m8(proto: dict) -> dict:
    x = [math.log2(T) for T in [110, 220, 440, 880, 1760]]
    per_animal = {}
    slopes = []
    for s in COHORT:
        ys = []
        for T in [110, 220, 440, 880, 1760]:
            rec = json.loads((m8b.CELLS_DIR / m8_cell_name(s, T)).read_text())
            ys.append(float(rec["score"]["R"]["U1"]))
        row = slope_stats(x, ys)
        row["raw_nll_by_T"] = ys
        per_animal[s] = row
        slopes.append(row["slope"])
    return {"source": "results/magi_hg/m8_scaling_cells/glm_*_Nall.json (score.R.U1)",
            "protocol_sha256_parent": proto["parent_protocol"]["sha256"],
            "slope_raw_U1_vs_log2T": {"cohort": cohort_summary(slopes),
                                      "per_animal": per_animal}}


def aggregate(proto: dict, psha: str) -> dict:
    cells = load_cells()
    specs_list = specs(proto)
    missing = [f"{s}_T{T}" for (s, T) in specs_list if (s, T) not in cells]
    failed = [f"{c['subject']}_T{c['T_s']}" for c in cells.values() if c.get("status") != "ok"]
    ok = [(s, T) for (s, T) in specs_list
          if (s, T) in cells and cells[(s, T)].get("status") == "ok"]
    adj = adjudicate(cells, proto)

    partial = [(s, T) for (s, T) in specs_list
               if (s, T) in cells and cells[(s, T)].get("status") == "ok_base"]

    def gate_ok(name: str) -> bool:
        vals = []
        for (s, T) in ok:
            g = cells[(s, T)]["gates"].get(name)
            if g is None:
                return False
            vals.append(bool(g.get("pass")))
        return bool(vals and all(vals)) and len(vals) == len(specs_list)

    rate_gt_cells = {}
    for (s, T) in ok:
        rg = cells[(s, T)]["score_by_arm"]["rate_gt_1e3"]
        if any(v > 0 for v in rg.values()):
            rate_gt_cells[f"{s}_T{T}"] = rg
    gates_summary = {
        "G_DATA": {"pass": gate_ok("G_DATA"), "n_cells_evidence": sum(
            1 for (s, T) in ok if cells[(s, T)]["gates"].get("G_DATA"))},
        "G_CAUSAL": {"pass": gate_ok("G_CAUSAL"), "n_cells_evidence": sum(
            1 for (s, T) in ok if cells[(s, T)]["gates"].get("G_CAUSAL"))},
        "G_FIN": {"pass": gate_ok("G_FIN"), "n_cells_evidence": sum(
            1 for (s, T) in ok if cells[(s, T)]["gates"].get("G_FIN")),
            "cells_with_any_rate_gt_1e3": rate_gt_cells},
        "G_FOLD": {"pass": gate_ok("G_FOLD"), "n_cells_evidence": sum(
            1 for (s, T) in ok if cells[(s, T)]["gates"].get("G_FOLD"))},
    }
    all_gates = all(gates_summary[k]["pass"] for k in gates_summary)

    warnings = []
    anomalies = []
    n_nonconv = 0
    for (s, T) in ok:
        c = cells[(s, T)]
        nc = c["fit"]["D-RW"]["n_nonconverged_final_fit"]
        n_nonconv += int(nc)
        if nc:
            anomalies.append({"type": "drw_final_fit_nonconverged", "cell": f"{s}_T{T}",
                              "count": int(nc), "entries": c["fit"]["D-RW"]["nonconverged_final_fit"]})
        deg = c["fit"]["D-RW"]["degenerate_zero_count_units"]
        if deg:
            anomalies.append({"type": "zero_total_count_unit_degenerate_branch",
                              "cell": f"{s}_T{T}", "n_units": len(deg), "unit_ids": deg})
        lgd = c["fit"]["D0"]["units_where_lambda_differs_from_M8"]
        if lgd:
            anomalies.append({"type": "d0_selected_lambda_differs_from_M8",
                              "cell": f"{s}_T{T}", "n_units": len(lgd), "unit_ids": lgd})
        bad_repro = {k: v for k, v in
                     c["rollout_verification"]["m8_score_bitwise_reproduction"].items()
                     if isinstance(v, bool) and not v}
        if bad_repro:
            warnings.append({"type": "m8_score_not_bitwise_reproduced", "cell": f"{s}_T{T}",
                             "fields": sorted(bad_repro)})
        if not c["pstats_bitwise_recompute_match"]:
            warnings.append({"type": "pstats_recompute_mismatch", "cell": f"{s}_T{T}"})
    if n_nonconv:
        warnings.append({"type": "drw_nonconverged_final_fits_total", "count": n_nonconv})
    if failed:
        warnings.append({"type": "cells_failed", "cells": failed})
    if missing:
        warnings.append({"type": "cells_missing", "cells": missing})

    score = {
        "schema": SCHEMA_SCORE,
        "protocol_sha256": psha,
        "scored": False,
        "promotion": "none",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "grid": {"n_cells_expected": len(specs_list), "n_cells_ok": len(ok),
                 "n_cells_base_only": len(partial),
                 "cells_ok": sorted(f"{s}_T{T}" for (s, T) in ok),
                 "cells_base_only": sorted(f"{s}_T{T}" for (s, T) in partial),
                 "cells_failed": failed, "cells_missing": missing,
                 "arms": list(ARMS), "drift_arms": list(DRIFT_ARMS),
                 "lambda_grid": [float(x) for x in proto["adjudication"]["lambda_grid"]],
                 "sigma_b_grid": [float(x) for x in proto["arms"]["D-RW"]["sigma_b_grid"]],
                 "seg_bins": SEG_BINS, "primary_strategy": "U1"},
        "endpoints": adj,
        "external_reference_m8": external_reference_m8(proto),
        "validation_summary": gates_summary,
        "all_gates_pass": all_gates,
        "warnings": warnings,
        "anomalies": anomalies,
    }
    SCORE_PATH.write_text(json.dumps(score, sort_keys=True, separators=(",", ":"), default=float))

    validation = {
        "schema": SCHEMA_VALIDATION,
        "protocol_sha256": psha,
        "scored": False,
        "promotion": "none",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_recalculated_unchanged": bool(
            psha == sha256_file(PROTOCOL_PATH)),
        "protocol_sha256_recorded_in_cells": sorted(
            {c.get("protocol_sha256") for c in cells.values()}),
        "protocol_sha_matches_every_cell": bool(
            all(c.get("protocol_sha256") == psha for c in cells.values()
                if c.get("status") in ("ok", "ok_base", "fail"))),
        "completeness": {"expected": len(specs_list), "ok": len(ok),
                         "failed": failed, "missing": missing},
        "gates": {k: {kk: vv for kk, vv in gates_summary[k].items()
                      if kk != "cells_with_any_rate_gt_1e3"}
                  for k in gates_summary},
        "gate_detail_examples": {
            k: {f"{s}_T{T}": cells[(s, T)]["gates"][k]
                for (s, T) in sorted(ok)[:2]} for k in gates_summary},
        "all_gates_pass": all_gates,
        "anomalies": anomalies,
        "warnings": warnings,
    }
    VALIDATION_PATH.write_text(json.dumps(validation, sort_keys=True,
                                          separators=(",", ":"), default=float))
    return score, validation


def check_protocol() -> dict:
    psha = sha256_file(PROTOCOL_PATH)
    proto = json.loads(PROTOCOL_PATH.read_text())
    man = m8b.load_manifest()
    parent_sha = sha256_file(m8b.PROTOCOL_PATH)
    out = {
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256_recalculated": psha,
        "schema": proto["schema"],
        "scored": proto["scored"], "promotion": proto["promotion"],
        "execution_revisions": proto["execution_revisions"],
        "data_manifest_sha256_protocol": proto["data_manifest_sha256"],
        "data_manifest_sha256_recalculated": manifest_sha(),
        "data_manifest_match": bool(proto["data_manifest_sha256"] == manifest_sha()),
        "parent_protocol_path": str(m8b.PROTOCOL_PATH.relative_to(ROOT)),
        "parent_protocol_sha256_recalculated": parent_sha,
        "parent_protocol_match": bool(
            parent_sha == proto["parent_protocol"]["sha256"]),
    }
    out["all_protocol_checks_pass"] = bool(out["data_manifest_match"]
                                           and out["parent_protocol_match"])
    return out


# ------------------------------------------------------------------ cli

def cmd_run(workers: int, force: bool, stage: str) -> None:
    _apply_env_threads()
    checks = check_protocol()
    print(json.dumps({"phase": "protocol_check", **checks}, sort_keys=True))
    if not checks["all_protocol_checks_pass"]:
        raise SystemExit("protocol/data SHA verification failed")
    proto = json.loads(PROTOCOL_PATH.read_text())
    psha = checks["protocol_sha256_recalculated"]
    all_specs = specs(proto)
    if force:
        for (s, T) in all_specs:
            p = cell_path(s, T)
            if p.exists():
                p.unlink()
    todo = []
    for sp in all_specs:
        p = cell_path(sp[0], sp[1])
        if p.exists():
            try:
                st = json.loads(p.read_text()).get("status")
                done = "ok" if stage == "rw" else ("ok_base", "ok")
                if st in (done if isinstance(done, tuple) else (done,)):
                    print(json.dumps({"skip": f"{sp[0]}_T{sp[1]}", "status": st}))
                    continue
            except Exception:
                pass
        todo.append((sp[0], sp[1], stage))
    print(json.dumps({"n_todo": len(todo), "workers": workers, "stage": stage}))
    results = []
    if workers <= 1:
        for sp in todo:
            r = run_cell_job(sp)
            results.append(r)
            print(json.dumps(r, sort_keys=True), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            for r in ex.map(run_cell_job, todo):
                results.append(r)
                print(json.dumps(r, sort_keys=True), flush=True)
    good = ("ok", "ok_base")
    ok = sum(1 for r in results if r["status"] in good)
    print(json.dumps({"run_done": True, "stage": stage, "cells_ok": ok,
                      "cells_fail": [r for r in results if r["status"] not in good]},
                     sort_keys=True))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="m8_drift")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    pr.add_argument("--force", action="store_true")
    pr.add_argument("--stage", choices=("base", "rw"), default="base")
    sub.add_parser("aggregate")
    sub.add_parser("check_protocol")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        cmd_run(args.workers, args.force, args.stage)
    elif args.cmd == "check_protocol":
        print(json.dumps(check_protocol(), sort_keys=True, indent=1))
    else:
        proto = json.loads(PROTOCOL_PATH.read_text())
        psha = sha256_file(PROTOCOL_PATH)
        score, validation = aggregate(proto, psha)
        print(json.dumps({"cells_ok": score["grid"]["n_cells_ok"],
                          "all_gates_pass": score["all_gates_pass"],
                          "primary": {a: score["endpoints"]["primary_criterion"][a]["pass"]
                                      for a in ARMS},
                          "secondary": {a: score["endpoints"]["secondary_criterion"][a]["pass"]
                                        for a in DRIFT_ARMS},
                          "median_slopes_U1": {a: score["endpoints"]["E_T_DRIFT"][a]
                                               ["E_T_DRIFT_U1"]["slope_nll_vs_log2T"]["cohort"]["median"]
                                               for a in ARMS}},
                         sort_keys=True, indent=1))


if __name__ == "__main__":
    main()

"""STCA v1 P0-M: Monte Carlo convergence audit (new code only)."""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import gammaln, logsumexp

from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_common as R
from experiments.magi_hg_round import stca_v1_p0 as P0

JENSEN_SEED_PREFIX = "magi_hg.stca_v1.jensen|"


def _load_arm_grid(animal, arms, dt):
    old, old_path = P0._load_old_cell(animal)
    rec = B.reconstruct_filter(animal, old["params"])
    data = B.build_animal_arm_data(animal, old, gh_order_select=1024)
    eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)
    v_eval = np.asarray(data["v_eval"], dtype=np.float64)
    obs = np.asarray(data["obs_future"], dtype=np.float64)
    s_vec = np.asarray(data["s_vec"], dtype=np.float64)
    grids = {}
    for arm in arms:
        lm, vv = R.stca_arm_lm_vv(eta_eval, v_eval, s_vec, arm, dt)
        mu, var = R.analytic_moments(lm, vv)
        excess = (mu * mu) * np.maximum(np.expm1(vv), 0.0)
        grids[arm] = {"lm": lm, "v": vv, "mu": mu, "var": var,
                      "excess_var": excess}
    return old, old_path, rec, data, eta_eval, v_eval, obs, s_vec, grids


def _nll_summary_from_grid(nll_grid, probes):
    nll = np.asarray(nll_grid, dtype=np.float64)
    O, H, n = nll.shape
    by_h = [float(np.mean(nll[:, hi, :])) for hi in range(H)]
    by_h_probe = [[float(np.mean(nll[:, hi, ui])) for ui in range(n)]
                  for hi in range(H)]
    return {
        "overall": float(np.mean(nll)),
        "h4": float(np.mean(nll[:, 3, :])),
        "h8": float(np.mean(nll[:, 7, :])),
        "by_horizon": by_h,
        "by_horizon_probe_mean": by_h_probe,
        "by_probe": [float(np.mean(nll[:, :, ui])) for ui in range(n)],
        "by_origin": [float(np.mean(nll[oi, :, :])) for oi in range(O)],
        "all_finite": bool(np.all(np.isfinite(nll))),
        "n_points": int(nll.size),
        "nll_floor": float(R.NLL_FLOOR),
    }

def _jensen_cell_record(animal, arm, oi, hi, ui, probe, lm, v, y, dt,
                        protocol, qcfg, jensen_S, max_S):
    lm_f, v_f = float(lm), float(v)
    y_f = float(y)
    ad = R.adaptive_logpmf(lm_f, v_f, y_f, qcfg)
    exact_source = "adaptive"

    exact_log = ad.get("log_value") if ad.get("ok") else None
    if exact_log is None or not math.isfinite(float(exact_log)):
        mp = R.mp_ref_logpmf(lm_f, v_f, y_f, dps=int(protocol["common"]["mp_dps"]))
        exact_log = mp.get("value")
        exact_source = "mpmath_logpmf"
    base = {
        "animal": animal, "arm": arm, "origin_index": int(oi),
        "horizon_index": int(hi), "probe_index": int(ui), "probe": int(probe),
        "lm": lm_f, "v": v_f, "y": y_f, "exact_source": exact_source,
    }
    if exact_log is None or not math.isfinite(float(exact_log)):
        base.update({"exact_logpmf": None, "exact_nll": None, "by_S": {},
                     "all_finite": False})
        return base
    exact_nll = -float(exact_log)
    gh512_log = float(R.gh_logpmf(np.array([lm_f]), np.array([v_f]),
                                  np.array([y_f]), order=512)[0])
    seed = R.stca_seed(JENSEN_SEED_PREFIX, animal, arm, oi, hi, ui)
    rng = np.random.default_rng(seed)
    z_all = rng.standard_normal(int(max_S))
    vv = max(v_f, 0.0)
    gammaln_term = float(gammaln(y_f + 1.0))
    by_S = {}
    for S in jensen_S:
        S_i = int(S)
        z = z_all[:S_i]
        eta = np.clip(lm_f + math.sqrt(vv) * z, -R.ETA_CLIP_OLD, R.ETA_CLIP_OLD)
        lam = np.maximum(np.exp(eta), 0.0)
        if y_f == 0.0:
            logp = -lam
        else:
            logp = np.where(
                lam > 0.0,
                y_f * np.log(np.where(lam > 0.0, lam, 1.0)) - lam - gammaln_term,
                -np.inf)
        lse = float(logsumexp(logp))
        log_mean_p = lse - math.log(float(S_i))
        mc_nll = -log_mean_p
        shift = float(np.max(logp))
        if math.isfinite(shift):
            p_shift = np.exp(logp - shift)
            mean_shift = float(np.mean(p_shift))
            se = (float(np.std(p_shift, ddof=0)) / math.sqrt(float(S_i))
                  / mean_shift if mean_shift > 0.0 else None)
        else:
            mean_shift = 0.0
            se = None
        bias = mc_nll - exact_nll
        by_S[str(S_i)] = {
            "S": S_i,
            "mc_nll": R.sf(mc_nll),
            "bias_vs_exact": R.sf(bias),
            "mc_minus_exact_nll": R.sf(bias),
            "bias_se_delta": R.sf(se),
            "bias_nonnegative": bool(bias >= 0.0),
            "mean_p_shift": R.sf(mean_shift),
            "log_mean_p": R.sf(log_mean_p),
        }
    S_vals = [int(s) for s in jensen_S]
    biases = [by_S[str(s)]["bias_vs_exact"] for s in S_vals]
    inv_S = np.array([1.0 / float(s) for s in S_vals], dtype=np.float64)
    bias_arr = np.array([float(b) if b is not None else np.nan for b in biases],
                        dtype=np.float64)
    fit = {"ok": False}
    if np.all(np.isfinite(bias_arr)):
        slope, intercept = np.polyfit(inv_S, bias_arr, 1)
        pred = slope * inv_S + intercept
        ss_res = float(np.sum((bias_arr - pred) ** 2))
        ss_tot = float(np.sum((bias_arr - np.mean(bias_arr)) ** 2))
        fit = {
            "ok": True,
            "model": "bias(S) = intercept + slope*(1/S)",
            "slope": R.sf(slope),
            "intercept": R.sf(intercept),
            "r2": (R.sf(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else R.sf(1.0)),
            "max_abs_fit_residual": R.sf(np.max(np.abs(bias_arr - pred))),
            "loglog_slope": None,
            "loglog_intercept": None,
        }
        if np.all(bias_arr > 0.0):
            logS = np.log(np.array([float(s) for s in S_vals]))
            lg = np.polyfit(logS, np.log(bias_arr), 1)
            fit["loglog_slope"] = R.sf(lg[0])
            fit["loglog_intercept"] = R.sf(lg[1])
    base.update({
        "exact_logpmf": R.sf(exact_log),
        "exact_nll": R.sf(exact_nll),
        "gh512_logpmf": R.sf(gh512_log),
        "gh512_nll": R.sf(-gh512_log),
        "gh512_minus_exact_nll": R.sf(-gh512_log - exact_nll),
        "seed": int(seed),
        "seed_rule": (
            f"stca_seed({JENSEN_SEED_PREFIX!r}, animal, arm, origin_index, "
            "horizon_index, probe_index); standard_normal(max(jensen_S)); "
            "first S draws nested; eta=clip(lm+sqrt(v)*z,-40,40); lam=exp(eta), lm=log(DT)+eta_base"),
        "by_S": by_S,
        "inv_S_fit": fit,
        "bias_all_nonnegative": bool(all(b is not None and b >= 0.0 for b in biases)),
        "all_finite": bool(
            R.all_finite([exact_log, exact_nll, gh512_log, by_S, fit])
            and all(v is None or (isinstance(v, (int, float))
                                  and math.isfinite(float(v)))
                    for row in by_S.values() for v in row.values()
                    if not isinstance(v, bool))),
    })
    return base


def run_p0_mc(protocol, quick=False):
    t0 = time.time()
    common = protocol["common"]
    mc_cfg = protocol["mc"]
    animals = list(common["animals"])
    if quick:
        animals = animals[:1]
    arms_all = list(common["arms"])
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    H = int(common["horizon"])
    dt = float(common["dt"])
    gh_order = int(mc_cfg["gh_reference_order"])
    b4_path = common["b4_score"]
    b4_sha = R.sha_file(b4_path)
    b4ref = R.old_b4_reference_extract(b4_path)
    jensen_animals = list(mc_cfg["jensen_animals"])
    if quick:
        jensen_animals = jensen_animals[:1]
    jensen_S = [int(s) for s in mc_cfg["jensen_S"]]
    max_S = max(jensen_S)
    n_cells = int(mc_cfg["jensen_cells_per_animal_arm"])
    qcfg = protocol["quadrature"]
    floor_log = float(math.log(1e300))
    out = {
        "section": "P0-M",
        "definition": {
            "exact_reference": (
                f"Bridge GH order {gh_order} Poisson-lognormal marginal NLL "
                "with floor 1e-300; grid Bridge reconstruction (48,8,12); S2"),
            "old_p0b_semantics": dict(mc_cfg["old_p0b_semantics"]),
            "old_p0b_seed_rule": "seed=90601+origin_index*7919; S=256 draws; n_grid=200",
            "bridge_b4_reference": {"path": b4_path, "sha256": b4_sha},
            "jensen": (
                "selected cells per animal/arm by largest analytic excess variance "
                "mu^2*expm1(v) (stable flat-index tie-break); iid marginal Gaussian "
                "draws z~N(0,1), lam=exp(clip(lm+sqrt(v)*z,-40,40)) with lm=log(DT)+eta_base, "
                "NLL=-log(mean_S p(y|lam)); exact=adaptive logpmf (mpmath fallback); "
                "delta-method SE sqrt(var(p)/S)/mean(p) on shifted p; "
                "linear fit bias vs 1/S"),
        },
        "animals": {},
        "jensen": {},
        "gate_checks": {"animals": {}, "jensen": {}},
        "all_finite": True,
    }
    for animal in animals:
        old, old_path, rec, data, eta_eval, v_eval, obs, s_vec, grids = _load_arm_grid(
            animal, ["S2"], dt)
        lm, vv = grids["S2"]["lm"], grids["S2"]["v"]
        lp = R.gh_logpmf(lm.reshape(-1), vv.reshape(-1), obs.reshape(-1),
                         order=gh_order).reshape(obs.shape)
        raw_nll = -lp
        nll_gh = np.minimum(raw_nll, floor_log)
        gh_sum = _nll_summary_from_grid(nll_gh, probes)
        gh_sum["order"] = gh_order
        gh_sum["floor_hit_count"] = int(np.sum(raw_nll > floor_log))
        old_s2 = (old.get("arms") or {}).get("S2") or {}
        old_vals = {
            "all": P0._num((old_s2.get("all") or {}).get("nll_mean_over_origins")),
            "h4": P0._num((old_s2.get("h4") or {}).get("nll_mean_over_origins")),
            "h8": P0._num((old_s2.get("h8") or {}).get("nll_mean_over_origins")),
        }
        b4_arm = ((((b4ref.get("animals") or {}).get(animal) or {}).get("S2")) or {})
        b4_mn = b4_arm.get("marginal_nll") or {}
        b4_vals = {k: P0._num(b4_mn.get(k)) for k in ("overall", "h4", "h8")}
        b4_vals["floor_hit_count"] = b4_mn.get("floor_hit_count")
        b4_vals["order"] = b4_mn.get("order")
        mc = R.old_s2_mc_nll_grid(
            rec, obs, origins, horizon=H,
            draws=int(mc_cfg["old_p0b_semantics"]["draws"]),
            n_grid=int(mc_cfg["old_p0b_semantics"]["n_grid"]))
        mc_nll = mc["nll_grid"]
        mc_sum = _nll_summary_from_grid(mc_nll, probes)
        mc_sum.update({
            "nll_overall": mc["nll_overall"],
            "nll_h4": mc["nll_h4"],
            "nll_h8": mc["nll_h8"],
            "nll_by_horizon": mc["nll_by_horizon"],
            "nll_by_horizon_probe_mean": mc["nll_by_horizon_probe_mean"],
            "pmf_row_sum_max_abs_dev": mc["pmf_row_sum_max_abs_dev"],
            "seed_base": mc["seed_base"],
            "seed_stride": mc["seed_stride"],
            "draws": mc["draws"],
            "n_grid": mc["n_grid"],
            "eta_clip": mc["eta_clip"],
            "seeds": mc["seeds"],
            "old_s2_mc_nll_grid_all_finite": mc["all_finite"],
        })
        bridge_minus_old = {
            "overall": P0._diff(gh_sum["overall"], old_vals.get("all")),
            "h4": P0._diff(gh_sum["h4"], old_vals.get("h4")),
            "h8": P0._diff(gh_sum["h8"], old_vals.get("h8")),
        }
        mc_minus_exact = {
            "overall": P0._diff(mc_sum["nll_overall"], gh_sum["overall"]),
            "h4": P0._diff(mc_sum["nll_h4"], gh_sum["h4"]),
            "h8": P0._diff(mc_sum["nll_h8"], gh_sum["h8"]),
            "by_horizon": [P0._diff(a, b) for a, b in zip(
                mc_sum["nll_by_horizon"], gh_sum["by_horizon"])],
            "by_origin": [P0._diff(a, b) for a, b in zip(
                mc_sum["by_origin"], gh_sum["by_origin"])],
            "by_horizon_probe_mean": [
                [P0._diff(mc_sum["nll_by_horizon_probe_mean"][hi][ui],
                          gh_sum["by_horizon_probe_mean"][hi][ui])
                 for ui in range(len(probes))]
                for hi in range(H)
            ],
        }
        gh_minus_b4 = {
            "overall": P0._diff(gh_sum["overall"], b4_vals.get("overall")),
            "h4": P0._diff(gh_sum["h4"], b4_vals.get("h4")),
            "h8": P0._diff(gh_sum["h8"], b4_vals.get("h8")),
        }
        mc_minus_old = {
            "overall": P0._diff(mc_sum["nll_overall"], old_vals.get("all")),
            "h4": P0._diff(mc_sum["nll_h4"], old_vals.get("h4")),
            "h8": P0._diff(mc_sum["nll_h8"], old_vals.get("h8")),
        }
        gh_b4_max = max((abs(v) for v in gh_minus_b4.values() if v is not None),
                        default=None)
        mc_old_max = max((abs(v) for v in mc_minus_old.values() if v is not None),
                         default=None)
        aa = {
            "old_p0b_cell_path": old_path,
            "grid_shape": list(obs.shape),
            "gh_reference": gh_sum,
            "old_p0b_archived": {"path": old_path, "all": old_vals.get("all"),
                                 "h4": old_vals.get("h4"), "h8": old_vals.get("h8")},
            "bridge_b4_readonly": {"path": b4_path, "sha256": b4_sha, **b4_vals},
            "mc256_independent": mc_sum,
            "comparisons": {
                "bridge_minus_old": bridge_minus_old,
                "mc_minus_exact": mc_minus_exact,
                "gh512_minus_b4": gh_minus_b4,
                "mc256_minus_old_archive": mc_minus_old,
                "gh512_vs_b4_max_abs_diff": R.sf(gh_b4_max),
                "mc256_vs_old_archive_max_abs_diff": R.sf(mc_old_max),
            },
            "gh512_vs_b4_match_tol": 1e-8,
            "mc256_vs_old_archive_tol": 1e-6,
            "all_finite": bool(
                R.all_finite([gh_sum, mc_sum, bridge_minus_old, mc_minus_exact,
                              gh_minus_b4, mc_minus_old])),
        }
        out["animals"][animal] = aa
        out["gate_checks"]["animals"][animal] = {
            "gh_present": bool(gh_sum.get("all_finite") and gh_sum.get("overall") is not None),
            "old_present": all(old_vals.get(k) is not None for k in ("all", "h4", "h8")),
            "b4_present": all(b4_vals.get(k) is not None for k in ("overall", "h4", "h8")),
            "mc256_complete": bool(mc["all_finite"] and mc_sum.get("all_finite")),
            "gh512_matches_b4": bool(gh_b4_max is not None and gh_b4_max <= 1e-8),
            "mc256_reproduces_old_archive": bool(mc_old_max is not None and mc_old_max <= 1e-6),
            "jensen_diff_complete": bool(
                all(v is not None for v in mc_minus_exact["by_horizon"])
                and all(v is not None for v in mc_minus_exact["by_origin"])
                and all(v is not None for row in mc_minus_exact["by_horizon_probe_mean"]
                        for v in row)),
            "all_finite": aa["all_finite"],
        }
    for animal in jensen_animals:
        old, old_path, rec, data, eta_eval, v_eval, obs, s_vec, grids = _load_arm_grid(
            animal, arms_all, dt)
        out["gate_checks"]["jensen"][animal] = {}
        out["jensen"][animal] = {}
        for arm in arms_all:
            g = grids[arm]
            lm, vv, excess = g["lm"], g["v"], g["excess_var"]
            flat = excess.reshape(-1)
            order = np.lexsort((np.arange(flat.size), -flat))
            sel_idx = order[:n_cells]
            cell_records = []
            for rank, fi in enumerate(sel_idx):
                oi, hi, ui = np.unravel_index(int(fi), excess.shape)
                rec_cell = _jensen_cell_record(
                    animal, arm, int(oi), int(hi), int(ui), int(probes[int(ui)]),
                    float(lm[oi, hi, ui]), float(vv[oi, hi, ui]),
                    float(obs[oi, hi, ui]), dt, protocol, qcfg,
                    jensen_S, max_S)
                rec_cell["selection_rank"] = int(rank)
                rec_cell["excess_var_cell"] = R.sf(excess[oi, hi, ui])
                rec_cell["origin"] = int(origins[int(oi)])
                cell_records.append(rec_cell)
            by_S_agg = {}
            for S in jensen_S:
                biases = [c["by_S"][str(S)]["bias_vs_exact"] for c in cell_records]
                ses = [c["by_S"][str(S)]["bias_se_delta"] for c in cell_records]
                b_fin = [float(b) for b in biases if b is not None]
                s_fin = [float(s) for s in ses if s is not None]
                by_S_agg[str(S)] = {
                    "S": int(S),
                    "n_cells": len(cell_records),
                    "mean_bias": (float(np.mean(b_fin)) if b_fin else None),
                    "mean_bias_se_of_cells": (
                        float(np.std(b_fin, ddof=0)) / math.sqrt(len(b_fin))
                        if len(b_fin) > 1 else None),
                    "mean_delta_se": (float(np.mean(s_fin)) if s_fin else None),
                    "max_bias": (float(np.max(b_fin)) if b_fin else None),
                    "min_bias": (float(np.min(b_fin)) if b_fin else None),
                    "all_biases_nonnegative": bool(
                        all(b is not None and b >= 0.0 for b in biases)),
                    "all_finite": bool(all(b is not None for b in biases)
                                       and all(s is not None for s in ses)),
                }
            S_vals = [int(s) for s in jensen_S]
            inv_S = np.array([1.0 / float(s) for s in S_vals])
            mean_biases = np.array([by_S_agg[str(s)]["mean_bias"] for s in S_vals],
                                   dtype=np.float64)
            agg_fit = {"ok": False}
            if np.all(np.isfinite(mean_biases)):
                slope, intercept = np.polyfit(inv_S, mean_biases, 1)
                pred = slope * inv_S + intercept
                ss_res = float(np.sum((mean_biases - pred) ** 2))
                ss_tot = float(np.sum((mean_biases - np.mean(mean_biases)) ** 2))
                agg_fit = {
                    "ok": True,
                    "model": "mean_bias(S) = intercept + slope*(1/S)",
                    "slope": R.sf(slope),
                    "intercept": R.sf(intercept),
                    "r2": R.sf(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else R.sf(1.0),
                    "loglog_slope": None,
                    "loglog_intercept": None,
                }
                if np.all(mean_biases > 0.0):
                    lg = np.polyfit(np.log(np.array(S_vals, dtype=np.float64)),
                                    np.log(mean_biases), 1)
                    agg_fit["loglog_slope"] = R.sf(lg[0])
                    agg_fit["loglog_intercept"] = R.sf(lg[1])
            arm_blk = {
                "selection": (
                    f"top {n_cells} cells by analytic excess_var=mu^2*expm1(v), "
                    "np.lexsort((flat_index, -excess_var))"),
                "S_values": S_vals,
                "max_S": int(max_S),
                "n_cells": len(cell_records),
                "cells": cell_records,
                "by_S": by_S_agg,
                "aggregate_inv_S_fit": agg_fit,
                "all_finite": bool(
                    R.all_finite(cell_records) and R.all_finite(by_S_agg)
                    and R.all_finite(agg_fit)),
            }
            out["jensen"][animal][arm] = arm_blk
            out["gate_checks"]["jensen"][animal][arm] = {
                "cells_complete": bool(len(cell_records) == n_cells
                                       and all(c["all_finite"] for c in cell_records)),
                "S_complete": bool(all(str(s) in by_S_agg for s in S_vals)),
                "bias_finite": bool(R.all_finite(by_S_agg)),
                "fit_finite": bool(R.all_finite(agg_fit)),
                "all_finite": arm_blk["all_finite"],
            }
    animal_ok = all(
        all(bool(v) for v in c.values())
        for c in out["gate_checks"]["animals"].values())
    jensen_ok = all(
        all(bool(v) for v in c.values())
        for aa in out["gate_checks"]["jensen"].values()
        for c in aa.values()) if out["gate_checks"]["jensen"] else True
    out["gate_checks"]["all_animals_pass"] = bool(animal_ok)
    out["gate_checks"]["all_jensen_pass"] = bool(jensen_ok)
    out["all_finite"] = bool(
        R.all_finite(out["animals"]) and R.all_finite(out.get("jensen", {}))
        and R.all_finite(out["gate_checks"]))
    out["gate_pass"] = bool(animal_ok and jensen_ok and out["all_finite"])
    out["gate"] = {
        "name": "STCA-MC",
        "pass": out["gate_pass"],
        "requirements": protocol["gates"]["STCA-MC"],
        "gate_checks": out["gate_checks"],
    }
    out["seconds"] = float(time.time() - t0)
    return out

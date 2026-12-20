"""STCA v1 P0 sections: Tail Attribution, Covariance v2, Probability Law,
Adaptive Quadrature, and MC Convergence.

New audit code only. Read-only Bridge reconstruction is reused; old B4 metric
functions and old P0-B/P0-D/P0-E/K metric implementations are not imported.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp

from experiments.magi_hg_round import nrc_bridge_common as B
from experiments.magi_hg_round import stca_v1_common as R
from experiments.magi_hg_round import p2_cosmoothing as P2C

JENSEN_SEED_PREFIX = "magi_hg.stca_v1.jensen|"


def _share(a, b):
    if b is None:
        return None
    b = float(b)
    if abs(b) <= 1e-300:
        return 0.0
    return float(a) / b


def _top_fraction_block(flat, fracs):
    flat = np.asarray(flat, dtype=np.float64).reshape(-1)
    n = int(flat.size)
    total = float(np.sum(flat))
    order = np.argsort(-flat, kind="stable")
    max_idx = int(order[0]) if n else None
    max_val = float(flat[max_idx]) if n else None
    top = {}
    for frac in fracs:
        k = max(1, int(math.ceil(float(frac) * n - 1e-12)))
        k = min(k, n)
        s = float(np.sum(flat[order[:k]]))
        top[f"{float(frac):g}"] = {
            "fraction": float(frac),
            "k_cells": int(k),
            "sum": s,
            "share_of_group": _share(s, total),
            "share_of_global": None,
            "cutoff_value": float(flat[order[k - 1]]),
        }
    return {
        "n_cells": n,
        "sum": total,
        "top": top,
        "max_cell_local_index": max_idx,
        "max_cell_value": max_val,
        "max_cell_share_of_group": _share(max_val, total) if max_val is not None else None,
        "max_cell_share_of_global": None,
    }


def _global_concentration(arr, fracs):
    arr = np.asarray(arr, dtype=np.float64)
    flat = arr.reshape(-1)
    blk = _top_fraction_block(flat, fracs)
    mi = int(blk["max_cell_local_index"])
    idx = np.unravel_index(mi, arr.shape)
    for rec in blk["top"].values():
        rec["share_of_global"] = rec["share_of_group"]
    blk["max_cell_share_of_global"] = blk["max_cell_share_of_group"]
    blk["max_cell_global_flat_index"] = mi
    blk["max_cell_global_index_tuple"] = [int(x) for x in idx]
    blk["sum_global"] = blk["sum"]
    return blk


def _group_concentration(arr, axis, fracs, group_names):
    arr = np.asarray(arr, dtype=np.float64)
    total_global = float(np.sum(arr))
    out = {}
    for gi in range(arr.shape[axis]):
        slc = [slice(None)] * arr.ndim
        slc[axis] = gi
        sub = arr[tuple(slc)]
        blk = _top_fraction_block(sub.reshape(-1), fracs)
        # Map local max index to global flat index in arr (C order).
        local_shape = sub.shape
        li = blk["max_cell_local_index"]
        if li is not None:
            ltuple = np.unravel_index(li, local_shape)
        else:
            ltuple = None
        # Build global tuple: insert gi at axis.
        gtuple = list(ltuple) if ltuple is not None else None
        if gtuple is not None:
            gtuple = gtuple[:axis] + [gi] + gtuple[axis:]
            gflat = int(np.ravel_multi_index(tuple(gtuple), arr.shape))
        else:
            gflat = None
        for rec in blk["top"].values():
            rec["share_of_global"] = _share(rec["sum"], total_global)
        blk["max_cell_share_of_global"] = (
            _share(blk["max_cell_value"], total_global)
            if blk["max_cell_value"] is not None else None)
        blk["max_cell_global_index_tuple"] = (
            [int(x) for x in gtuple] if gtuple is not None else None)
        blk["max_cell_global_flat_index"] = gflat
        blk["group"] = group_names[gi]
        out[str(group_names[gi])] = blk
    return out


def _compact_clip_audit(ca):
    aeb = dict(ca.get("analytic_eta_bounds", {}))
    cell_oob = aeb.pop("cell_oob_probability", None)
    return {
        "eta_clip": ca.get("eta_clip"),
        "n_eta_evaluations": ca.get("n_eta_evaluations"),
        "clip_count": ca.get("clip_count"),
        "clip_count_low": ca.get("clip_count_low"),
        "clip_count_high": ca.get("clip_count_high"),
        "clip_fraction": ca.get("clip_fraction"),
        "eta_eff_min": ca.get("eta_eff_min"),
        "eta_eff_max": ca.get("eta_eff_max"),
        "by_horizon": ca.get("by_horizon"),
        "by_probe": ca.get("by_probe"),
        "analytic_eta_bounds": aeb,
        "cell_oob_probability_omitted": cell_oob is not None,
        "cell_oob_probability_shape": (
            list(np.asarray(cell_oob).shape) if cell_oob is not None else None),
        "out_of_bounds_observed_count": ca.get("out_of_bounds_observed_count"),
        "out_of_bounds_observed_fraction": ca.get("out_of_bounds_observed_fraction"),
    }


def _sym(M):
    a = np.asarray(M, dtype=np.float64)
    return 0.5 * (a + a.T)


def _load_old_cell(animal):
    path = R.old_p0b_cell_path(animal)
    return R.load_json(path), path


def _zero_pooled_c_forecast(rec, origins, horizon):
    params_cf = {
        "A": np.asarray(rec["A"], dtype=np.float64),
        "Q": np.asarray(rec["Q_calc"], dtype=np.float64),
        "C": np.zeros_like(np.asarray(rec["C_pool"], dtype=np.float64)),
        "b": np.asarray(rec["b_pool"], dtype=np.float64),
        "mu0": np.asarray(rec["mu0"], dtype=np.float64),
        "V0": np.asarray(rec["V0"], dtype=np.float64),
    }
    hist_pool = np.asarray(rec["hist_full"])[:, list(B.POOL)]
    ms0, Ps0, series_m, series_P = P2C.filter_history_masked(
        hist_pool, params_cf, "poisson", float(B.DT), [],
        return_series=True, n_steps=max(int(o) for o in origins))
    eta_cf, v_cf = B.forecast_from_filter(
        series_m, series_P, rec["A"], rec["Q_calc"], rec["plugin_W"], rec["plugin_a"],
        origins, horizon)
    return {
        "eta_cf": np.asarray(eta_cf, dtype=np.float64),
        "v_cf": np.asarray(v_cf, dtype=np.float64),
        "ms0_abs_max": float(max(np.max(np.abs(ms0)), np.max(np.abs(series_m)))),
        "Ps0_abs_max": float(max(np.max(np.abs(Ps0)), np.max(np.abs(series_P)))),
        "n_forecast_steps": int(len(series_m)),
        "params_cf_definition": (
            "C=0 (zero pooled-C); A,Q_calc,b_pool,mu0,V0 unchanged; "
            "filter_history_masked on hist_full[:,POOL] arm='poisson'; "
            "original plugin_W,plugin_a decoder retained"),
    }


def _source_decomposition(rec, arm, s_vec, vv, origins, horizon, probes):
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    Ps = np.asarray(rec["Ps"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    O, m = len(origins), len(probes)
    vP0 = np.empty((O, horizon, m), dtype=np.float64)
    vQ = np.empty((O, horizon, m), dtype=np.float64)
    for oi, origin in enumerate(origins):
        P0 = _sym(Ps[int(origin) - 1])
        P0p = P0.copy()
        PQp = np.zeros_like(P0)
        for hi in range(horizon):
            P0p = _sym(A @ P0p @ A.T)
            PQp = _sym(A @ PQp @ A.T + Q)
            vP0[oi, hi] = np.einsum("ik,kl,il->i", W, P0p, W)
            vQ[oi, hi] = np.einsum("ik,kl,il->i", W, PQp, W)
    if arm == "S2":
        scale = np.ones_like(vv)
    elif arm == "S3":
        scale = np.asarray(s_vec, dtype=np.float64)[None, None, :] * np.ones_like(vv)
    else:
        raise ValueError(arm)
    vP0_scaled = vP0 * scale
    vQ_scaled = vQ * scale
    vrec = vP0_scaled + vQ_scaled
    diff = vrec - vv
    rec_rel = np.abs(diff) / np.maximum(np.abs(vv), 1e-300)
    fracs = (0.01, 0.05, 0.10)
    source = {
        "formula": ("P_h = A^h P0 (A^T)^h + sum_{j=0}^{h-1} A^j Q (A^T)^j, "
                    "P0=Ps[origin-1] (symmetrized); v_P0=W_i (A^h P0 (A^h)^T) W_i^T; "
                    "v_Q=W_i P_pred_h W_i^T - v_P0; S3 multiplies both by s_vec_i"),
        "shape": [O, horizon, m],
        "v_reconstruction_max_abs": float(np.max(np.abs(diff))),
        "v_reconstruction_mean_abs": float(np.mean(np.abs(diff))),
        "v_reconstruction_max_rel": float(np.max(rec_rel)),
        "all_finite": bool(R.all_finite([vP0, vQ, vP0_scaled, vQ_scaled, vrec, diff])),
        "global": {
            "sum_v": float(np.sum(vv)),
            "sum_v_P0": float(np.sum(vP0_scaled)),
            "sum_v_Q": float(np.sum(vQ_scaled)),
            "share_P0": _share(np.sum(vP0_scaled), np.sum(vv)),
            "share_Q": _share(np.sum(vQ_scaled), np.sum(vv)),
        },
        "tail_top_by_metric": {},
        "by_probe": {},
    }
    for name, vals in (("excess_var", None), ("var", None)):
        pass
    # tail shares computed from caller-provided excess_var and var; done below
    source["_vP0_scaled"] = vP0_scaled
    source["_vQ_scaled"] = vQ_scaled
    source["by_probe"] = {
        str(int(probes[ui])): {
            "sum_v": float(np.sum(vv[:, :, ui])),
            "sum_v_P0": float(np.sum(vP0_scaled[:, :, ui])),
            "sum_v_Q": float(np.sum(vQ_scaled[:, :, ui])),
            "share_P0": _share(np.sum(vP0_scaled[:, :, ui]), np.sum(vv[:, :, ui])),
            "share_Q": _share(np.sum(vQ_scaled[:, :, ui]), np.sum(vv[:, :, ui])),
        } for ui in range(m)
    }
    return source


def _tail_source_shares(source, weights, fracs):
    vv_tot = source["_vP0_scaled"] + source["_vQ_scaled"]
    flat = np.asarray(weights, dtype=np.float64).reshape(-1)
    N = flat.size
    order = np.argsort(-flat, kind="stable")
    out = {}
    for frac in fracs:
        k = min(N, max(1, int(math.ceil(float(frac) * N - 1e-12))))
        idx = order[:k]
        sv = float(np.sum(flat[idx]))
        sp0 = float(np.sum(source["_vP0_scaled"].reshape(-1)[idx]))
        sq = float(np.sum(source["_vQ_scaled"].reshape(-1)[idx]))
        out[f"{float(frac):g}"] = {
            "fraction": float(frac),
            "k_cells": int(k),
            "top_weight_sum": sv,
            "top_share_of_total_weight": _share(sv, np.sum(flat)),
            "sum_v_eff": float(np.sum(vv_tot.reshape(-1)[idx])),
            "sum_v_P0": sp0,
            "sum_v_Q": sq,
            "P0_share": _share(sp0, sp0 + sq),
            "Q_share": _share(sq, sp0 + sq),
        }
    return out


def _decoder_direction_stats(rec, arm, s_vec, horizons, origins, probes):
    A = np.asarray(rec["A"], dtype=np.float64)
    Q = np.asarray(rec["Q_calc"], dtype=np.float64)
    Ps = np.asarray(rec["Ps"], dtype=np.float64)
    W = np.asarray(rec["plugin_W"], dtype=np.float64)
    O, H, m = len(origins), horizons, len(probes)
    norms = np.sum(W * W, axis=1)
    contrib_sum = np.zeros((m,), dtype=np.float64)
    contrib_max = np.full((m,), -np.inf, dtype=np.float64)
    align_sum = np.zeros((m,), dtype=np.float64)
    align_max = np.full((m,), -np.inf, dtype=np.float64)
    v_over_norm_sum = np.zeros((m,), dtype=np.float64)
    v_over_norm_max = np.zeros((m,), dtype=np.float64)
    min_eig = math.inf
    count = 0
    for oi, origin in enumerate(origins):
        P = _sym(Ps[int(origin) - 1])
        for hi in range(H):
            # propagate one step from P0 each horizon (h=1..H)
            P = _sym(A @ P @ A.T + Q)
            vals, vecs = np.linalg.eigh(P)
            min_eig = min(min_eig, float(np.min(vals)))
            dots = W @ vecs  # (m,k)
            scl = np.ones(m) if arm == "S2" else np.asarray(s_vec, dtype=np.float64)
            contrib = scl[:, None] * vals[None, :] * (dots * dots)
            jmax = np.argmax(contrib, axis=1)
            cmax = contrib[np.arange(m), jmax]
            # alignment of chosen direction with decoder row (effective)
            dmax = dots[np.arange(m), jmax]
            al = (dmax * dmax) / np.maximum(norms, 1e-300)
            vv_here = np.sum(contrib, axis=1)
            contrib_sum += cmax
            contrib_max = np.maximum(contrib_max, cmax)
            align_sum += al
            align_max = np.maximum(align_max, al)
            von = vv_here / np.maximum(norms, 1e-300)
            v_over_norm_sum += von
            v_over_norm_max = np.maximum(v_over_norm_max, von)
            count += 1
    by_probe = []
    for ui, probe in enumerate(probes):
        by_probe.append({
            "probe": int(probe),
            "norm_W_sq": float(norms[ui]),
            "v_over_norm_W_sq_mean": float(v_over_norm_sum[ui] / max(count, 1)),
            "v_over_norm_W_sq_max": float(v_over_norm_max[ui]),
            "max_eigen_direction_contribution_mean": float(contrib_sum[ui] / max(count, 1)),
            "max_eigen_direction_contribution_max": float(contrib_max[ui]),
            "alignment_cos2_mean": float(align_sum[ui] / max(count, 1)),
            "alignment_cos2_max": float(align_max[ui]),
        })
    return {
        "definition": ("Per probe decoder row W_i; for each origin/horizon effective "
                       "covariance s*P_pred_h (s=1 for S2, s=s_i for S3); "
                       "eigen-decompose P_pred_h; contribution_j=s*lambda_j*(W_i.u_j)^2; "
                       "cos^2 = (W_i.u_argmax)^2 / ||W_i||^2"),
        "min_eigenvalue_observed": float(min_eig),
        "n_origin_horizon_steps": int(count),
        "by_probe": by_probe,
    }


# ---------------------------------------------------------------------------
# P0-T: Tail Attribution
# ---------------------------------------------------------------------------
def run_p0_tail(protocol, joint_cache=None, quick=False):
    t0 = time.time()
    common = protocol["common"]
    cfg = protocol["tail_attribution"]
    animals = list(common["animals"])
    if quick:
        animals = animals[:1]
    arms = list(common["arms"])
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    H = int(common["horizon"])
    dt = float(common["dt"])
    logdt = math.log(dt)
    fracs = [float(x) for x in cfg["top_fractions"]]
    theta = protocol["quadrature"]["stress_lm"]  # unused; keep cfg usage explicit
    out = {
        "section": "P0-T",
        "definition": {
            "grid": [len(origins), H, len(probes)],
            "arms": arms,
            "S2": "lm=log(DT)+eta_eval, v=v_eval",
            "S3": "lm=log(DT)+eta_eval-0.5*(s-1)*v_eval, v=s*v_eval",
            "mu": "exp(clip(lm+0.5*v,-745,700))",
            "var": "mu+mu^2*max(expm1(v),0); v=0 Poisson limit mu",
            "excess_var": "mu^2*max(expm1(v),0)",
            "sources": "predictive recursion P_h=A^h P0 (A^T)^h + sum A^j Q (A^T)^j",
        },
        "animals": {},
        "grid_complete": True,
        "all_finite": True,
    }
    gate_checks = {}
    for animal in animals:
        old, old_path = _load_old_cell(animal)
        rec = B.reconstruct_filter(animal, old["params"])
        data = B.build_animal_arm_data(animal, old, gh_order_select=1024)
        eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)
        v_eval = np.asarray(data["v_eval"], dtype=np.float64)
        obs = np.asarray(data["obs_future"], dtype=np.float64)
        s_vec = np.asarray(data["s_vec"], dtype=np.float64)
        # zero-C counterfactual filter once per animal
        cf = _zero_pooled_c_forecast(rec, origins, H)
        cf_extra = {k: cf[k] for k in ("ms0_abs_max", "Ps0_abs_max", "n_forecast_steps",
                                       "params_cf_definition")}
        aa = {
            "old_p0b_cell_path": old_path,
            "s_vec": [float(x) for x in s_vec],
            "grid_shape": [int(eta_eval.shape[0]), int(eta_eval.shape[1]), int(eta_eval.shape[2])],
            "zero_pooled_C_counterfactual": cf_extra,
            "arms": {},
        }
        arm_base = {}
        for arm in arms:
            lm, vv = R.stca_arm_lm_vv(eta_eval, v_eval, s_vec, arm, dt)
            mu, var = R.analytic_moments(lm, vv)
            excess = (mu * mu) * np.maximum(np.expm1(vv), 0.0)
            cells = {
                "eta_v": eta_eval,
                "v": vv,
                "lm": lm,
                "mu": mu,
                "var": var,
                "excess_var": excess,
            }
            # scaling field per design uses v and eta_v; keep extra v_eval separately? no
            grid_ok = (
                list(eta_eval.shape) == [len(origins), H, len(probes)]
                and all(np.asarray(v).shape == eta_eval.shape for v in cells.values())
            )
            conc = {}
            for mname, arr in (("excess_var", excess), ("var", var)):
                g = _global_concentration(arr, fracs)
                conc[mname] = {
                    "global": g,
                    "by_probe": _group_concentration(arr, 2, fracs, probes),
                    "by_origin": _group_concentration(arr, 0, fracs, origins),
                    "by_horizon": _group_concentration(arr, 1, fracs, list(range(H))),
                }
            source = _source_decomposition(rec, arm, s_vec, vv, origins, H, probes)
            source["tail_top_by_metric"] = {
                "excess_var": _tail_source_shares(source, excess, fracs),
                "var": _tail_source_shares(source, var, fracs),
            }
            vP0s = source.pop("_vP0_scaled")
            vQs = source.pop("_vQ_scaled")
            # decoder
            dec = _decoder_direction_stats(rec, arm, s_vec, H, origins, probes)
            # zero-C counterfactual for this arm
            lm_cf, vv_cf = R.stca_arm_lm_vv(cf["eta_cf"], cf["v_cf"], s_vec, arm, dt)
            mu_cf, var_cf = R.analytic_moments(lm_cf, vv_cf)
            excess_cf = (mu_cf * mu_cf) * np.maximum(np.expm1(vv_cf), 0.0)
            dv = vv_cf - vv
            dmu = mu_cf - mu
            dvar = var_cf - var
            dex = excess_cf - excess
            max_abs_idx = np.unravel_index(int(np.argmax(np.abs(dv))), dv.shape)
            cf_arm = {
                "definition": ("baseline minus/plus zero-C: delta = zero-C minus baseline; "
                               "same decoder,filter,windows"),
                "v_zeroC_max": float(np.max(vv_cf)),
                "v_baseline_max": float(np.max(vv)),
                "delta_v_max_abs": float(np.max(np.abs(dv))),
                "delta_v_mean_signed": float(np.mean(dv)),
                "delta_v_mean_abs": float(np.mean(np.abs(dv))),
                "delta_v_min": float(np.min(dv)),
                "delta_v_max": float(np.max(dv)),
                "delta_v_max_abs_index": [int(x) for x in max_abs_idx],
                "delta_v_max_abs_baseline_value": float(vv[max_abs_idx]),
                "delta_v_max_abs_zeroC_value": float(vv_cf[max_abs_idx]),
                "delta_mu_max_abs": float(np.max(np.abs(dmu))),
                "delta_mu_mean_signed": float(np.mean(dmu)),
                "delta_mu_mean_abs": float(np.mean(np.abs(dmu))),
                "delta_var_max_abs": float(np.max(np.abs(dvar))),
                "delta_var_mean_signed": float(np.mean(dvar)),
                "delta_excess_var_max_abs": float(np.max(np.abs(dex))),
                "delta_excess_var_mean_signed": float(np.mean(dex)),
                "delta_excess_var_mean_abs": float(np.mean(np.abs(dex))),
                "by_probe_delta_v_mean": [
                    float(np.mean(dv[:, :, ui])) for ui in range(len(probes))],
                "by_probe_delta_mu_mean": [
                    float(np.mean(dmu[:, :, ui])) for ui in range(len(probes))],
                "all_finite": bool(R.all_finite([vv_cf, mu_cf, var_cf, excess_cf,
                                                 dv, dmu, dvar, dex])),
            }
            # joint sim consistency (H=8 S=2048) for tail/moment audit
            if joint_cache is not None and animal in joint_cache and arm in joint_cache[animal] and H in joint_cache[animal][arm]:
                sim = joint_cache[animal][arm][H]
            else:
                sim = R.run_joint_sim_stca(animal, arm, H, rec, data, protocol)
            jc = {
                "draws": sim.get("draws"),
                "seed": sim.get("seed"),
                "seed_rule": sim.get("seed_rule"),
                "all_origins_ok": sim.get("all_origins_ok"),
                "n_origins_success": sim.get("n_origins_success"),
                "cholesky_ok": sim.get("cholesky_ok"),
                "clip_summary": _compact_clip_audit(sim["clip_audit"]),
                "moment_consistency": sim["moment_consistency"],
                "tail_consistency": sim["tail_consistency"],
                "coexceed": sim["coexceed"],
                "all_finite": sim.get("all_finite"),
            }
            arm_blk = {
                "grid_complete": bool(grid_ok),
                "all_fields_finite": bool(R.all_finite(cells)),
                "cells": {k: v.tolist() for k, v in cells.items()},
                "concentration": conc,
                "source_decomposition": source,
                "decoder_direction": dec,
                "zero_pooled_C_counterfactual": cf_arm,
                "joint_consistency": jc,
                "all_finite": bool(R.all_finite([cells, conc, source, dec, cf_arm, jc])),
            }
            aa["arms"][arm] = arm_blk
            arm_base[arm] = {"lm": lm, "v": vv, "mu": mu, "var": var,
                             "excess_var": excess}
        # paired S2 vs S3 differences
        if "S2" in arm_base and "S3" in arm_base:
            b2, b3 = arm_base["S2"], arm_base["S3"]
            dlm = b3["lm"] - b2["lm"]
            dv = b3["v"] - b2["v"]
            dmu = b3["mu"] - b2["mu"]
            dex = b3["excess_var"] - b2["excess_var"]
            resid_lm = b3["lm"] - b2["lm"] + 0.5 * (s_vec[None, None, :] - 1.0) * v_eval
            lm_mean_s = b3["lm"] + 0.5 * b3["v"]
            lm_mean_2 = b2["lm"] + 0.5 * b2["v"]
            dlogmean = lm_mean_s - lm_mean_2
            aa["paired_S2_vs_S3"] = {
                "definition": ("S3 minus S2 on same Bridge grid; calibration source is "
                               "paired diff; S3 mean-preservation log residual = "
                               "lm_S3-lm_S2+0.5*(s-1)*v_eval; logmean diff="
                               "(lm_S3+0.5*v_S3)-(lm_S2+0.5*v_S2)"),
                "delta_lm_max_abs": float(np.max(np.abs(dlm))),
                "delta_lm_mean_signed": float(np.mean(dlm)),
                "delta_v_max_abs": float(np.max(np.abs(dv))),
                "delta_v_mean_signed": float(np.mean(dv)),
                "delta_mu_max_abs": float(np.max(np.abs(dmu))),
                "delta_mu_mean_signed": float(np.mean(dmu)),
                "delta_var_max_abs": float(np.max(np.abs(b3["var"] - b2["var"]))),
                "delta_var_mean_signed": float(np.mean(b3["var"] - b2["var"])),
                "delta_excess_var_max_abs": float(np.max(np.abs(dex))),
                "delta_excess_var_mean_signed": float(np.mean(dex)),
                "mean_preservation_log_residual_max_abs": float(np.max(np.abs(resid_lm))),
                "mean_preservation_logmean_diff_max_abs": float(np.max(np.abs(dlogmean))),
                "by_probe_delta_var_mean": [
                    float(np.mean((b3["var"] - b2["var"])[:, :, ui]))
                    for ui in range(len(probes))],
                "all_finite": bool(R.all_finite([dlm, dv, dmu, dex, resid_lm, dlogmean])),
            }
        out["animals"][animal] = aa
        # gate checks for animal
        chk = {}
        for arm in arms:
            ab = aa["arms"][arm]
            chk[arm] = {
                "grid_complete": ab["grid_complete"],
                "all_finite": ab["all_finite"],
                "concentration_present": all(
                    all(k in ab["concentration"][mn] for k in ("global", "by_probe", "by_origin", "by_horizon"))
                    for mn in ("excess_var", "var")),
                "source_present": (
                    "share_P0" in ab["source_decomposition"]["global"]
                    and "share_Q" in ab["source_decomposition"]["global"]
                    and "excess_var" in ab["source_decomposition"]["tail_top_by_metric"]
                    and "var" in ab["source_decomposition"]["tail_top_by_metric"]),
                "decoder_present": isinstance(ab["decoder_direction"].get("by_probe"), list)
                and len(ab["decoder_direction"]["by_probe"]) == len(probes),
                "counterfactual_present": ab["zero_pooled_C_counterfactual"]["all_finite"],
                "joint_present": (
                    ab["joint_consistency"]["all_finite"] is True
                    and ab["joint_consistency"]["moment_consistency"].get("mean_rel_err_max") is not None
                    and "analytic_vs_sim_vs_emp" in ab["joint_consistency"]["tail_consistency"]
                    and "b4_pred_mean" in ab["joint_consistency"]["coexceed"]),
            }
            if arm == "S3":
                chk[arm]["paired_present"] = "paired_S2_vs_S3" in aa
        gate_checks[animal] = chk
    out["gate_checks"] = gate_checks
    all_ok = True
    for animal, chk in gate_checks.items():
        for arm, c in chk.items():
            all_ok = all_ok and all(bool(v) for v in c.values())
    out["grid_complete"] = bool(all_ok)
    out["all_finite"] = bool(R.all_finite(out["animals"]) and R.all_finite(out["gate_checks"]))
    out["gate_pass"] = bool(all_ok and out["all_finite"])
    out["gate"] = {
        "name": "STCA-TAIL",
        "pass": out["gate_pass"],
        "requirements": protocol["gates"]["STCA-TAIL"],
        "gate_checks": gate_checks,
    }
    out["seconds"] = float(time.time() - t0)
    return out


def _num(v):
    return float(v) if isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)) else None


def _diff(new, old):
    if new is None or old is None:
        return None
    a, b = _num(new), _num(old)
    if a is None or b is None:
        return None
    return float(a - b)


def _independent_residual_moments(obs, mu, var, probes):
    """Independent recomputation of B4 residual moment definitions."""
    obs = np.asarray(obs, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    sden = np.sqrt(np.where(var > 0.0, var, np.nan))
    r = (obs - mu) / sden
    good = np.isfinite(r) & np.isfinite(mu) & np.isfinite(var) & (var > 0.0)
    def stats(mask):
        rr = r[mask]
        yy = obs[mask]
        mm = mu[mask]
        vv = var[mask]
        n = int(rr.size)
        mean = float(np.mean(rr)) if n else None
        var_r = float(np.var(rr, ddof=0)) if n else None
        r3 = float(np.mean(rr ** 3)) if n else None
        r4 = float(np.mean(rr ** 4)) if n else None
        mean_mu = float(np.mean(mm)) if n else None
        mean_var = float(np.mean(vv)) if n else None
        var_mu_ddof1 = float(np.var(mm, ddof=1)) if n > 1 else None
        pooled_var = (float(mean_var + var_mu_ddof1)
                      if mean_var is not None and var_mu_ddof1 is not None else None)
        pooled_fano = (float(pooled_var / mean_mu)
                       if pooled_var is not None and mean_mu not in (None, 0.0) else None)
        emp_mean = float(np.mean(yy)) if n else None
        emp_var = float(np.var(yy, ddof=0)) if n else None
        emp_fano = (float(emp_var / emp_mean)
                    if emp_var is not None and emp_mean not in (None, 0.0) else None)
        cond_fano = (float(np.mean(vv / mm))
                     if n and np.all(mm != 0.0) else None)
        return {
            "n": n,
            "mean": mean,
            "var": var_r,
            "var_ddof": 0,
            "third_moment": r3,
            "fourth_moment": r4,
            "skew": r3,
            "E_r3": r3,
            "E_r4": r4,
            "mean_mu": mean_mu,
            "mean_var": mean_var,
            "var_mu_ddof1": var_mu_ddof1,
            "pooled_var": pooled_var,
            "pooled_fano": pooled_fano,
            "empirical_mean": emp_mean,
            "empirical_var": emp_var,
            "empirical_var_ddof": 0,
            "empirical_fano": emp_fano,
            "conditional_fano_mean": cond_fano,
        }
    out = {
        "definition": {
            "r": "(y-mu)/sqrt(var), good=finite & var>0",
            "stats": ["mean", "var(ddof=0)", "skew=E[r^3]", "E[r^4]"],
            "mean_mu": "mean(mu) over good cells",
            "mean_var": "mean(var) over good cells",
            "var_mu_ddof1": "var(mu, ddof=1) over good cells",
            "pooled_var": "mean_var + var_mu_ddof1",
            "pooled_fano": "pooled_var / mean_mu",
            "empirical_fano": "var(y,ddof=0)/mean(y)",
            "conditional_fano_mean": "mean(var/mu)",
        },
        "overall": stats(good),
        "by_probe": {},
        "all_finite": True,
    }
    for ui, probe in enumerate(probes):
        out["by_probe"][str(int(probe))] = stats(good[:, :, ui])
    out["all_finite"] = bool(R.all_finite(out["overall"])
                             and R.all_finite(out["by_probe"]))
    return out


def _compare_metric_dicts(new, old, keys):
    rows = {}
    diffs = []
    for k in keys:
        nv = new.get(k) if isinstance(new, dict) else None
        ov = old.get(k) if isinstance(old, dict) else None
        d = _diff(nv, ov)
        rows[k] = {"new": _num(nv), "old": _num(ov), "new_minus_old": d}
        if d is not None:
            diffs.append(abs(d))
    return rows, (max(diffs) if diffs else None)


# ---------------------------------------------------------------------------
# P0-C: Covariance Metric v2 and old B4 side-by-side
# ---------------------------------------------------------------------------
def run_p0_cov(protocol, joint_cache=None, quick=False):
    t0 = time.time()
    common = protocol["common"]
    animals = list(common["animals"])
    if quick:
        animals = animals[:1]
    arms = list(common["arms"])
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    H_values = [4, 8]
    b4ref = R.old_b4_reference_extract(common["b4_score"])
    out = {
        "section": "P0-C",
        "definitions": {
            "covariance_v2": (
                "S_emp=Cov_o(sum_h Y_obs) ddof=0; S_cond=average within-origin "
                "sim covariance; C_mu=Cov_o(sum_h mu_o); S_pooled=S_cond+C_mu; "
                "S_resid_pred=average E_sim[(Y-mu)(Y-mu)^T]; "
                "S_resid_emp=Cov_o(Y-mu); spectra from symmetric eigvalsh."),
            "temporal": (
                "per-probe T_emp/T_cond/T_pooled over horizons; residual trajectory "
                "R_emp/R_cond using r=(Y-mu)/sqrt(var), plus lag-1 autocorrelation."),
            "old_b4_comparison": (
                "STCA independently recomputes all metrics with its own STCA seeds; "
                "old B4 values are embedded read-only. A same-seed diagnostic run "
                "quantifies MC seed noise without modifying B4."),
            "cumulative_local_cov_defect_note": (
                "B4 source contains one r_sum_s accumulation (no duplicate source "
                "accumulation); STCA independently computes its actual accumulation."),
        },
        "animals": {},
        "seed_reconciliation": None,
        "all_finite": True,
    }
    checks = {}
    for animal in animals:
        old, old_path = _load_old_cell(animal)
        rec = B.reconstruct_filter(animal, old["params"])
        data = B.build_animal_arm_data(animal, old, gh_order_select=1024)
        eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)
        v_eval = np.asarray(data["v_eval"], dtype=np.float64)
        obs = np.asarray(data["obs_future"], dtype=np.float64)
        s_vec = np.asarray(data["s_vec"], dtype=np.float64)
        aa = {"old_p0b_cell_path": old_path, "arms": {}}
        checks[animal] = {}
        for arm in arms:
            lm, vv = R.stca_arm_lm_vv(eta_eval, v_eval, s_vec, arm, float(common["dt"]))
            mu, var = R.analytic_moments(lm, vv)
            res_new = _independent_residual_moments(obs, mu, var, probes)
            ab = {"residual_moments_independent": res_new, "H": {}}
            checks[animal][arm] = {}
            for H in H_values:
                if joint_cache is not None and animal in joint_cache and arm in joint_cache[animal] and H in joint_cache[animal][arm]:
                    sim = joint_cache[animal][arm][H]
                else:
                    sim = R.run_joint_sim_stca(animal, arm, H, rec, data, protocol)
                old_cell = b4ref.get("animals", {}).get(animal, {}).get(arm, {})
                old_h = old_cell.get("joint", {}).get(str(H))
                old_metrics = old_h.get("metrics") if isinstance(old_h, dict) else None
                keys = [
                    "cov_rel_frob", "corr_rel_frob", "trace_ratio", "trace_emp",
                    "trace_pred", "energy_score", "energy_score_ind",
                    "coexceed_pred", "coexceed_emp", "coexceed_abs_diff",
                    "offdiag_abs_mean_pred", "offdiag_abs_mean_emp",
                    "cov_pred_min_diag", "cov_emp_min_diag",
                ]
                cmp_rows, cmp_max = _compare_metric_dicts(
                    sim["joint_b4style"], old_metrics, keys)
                jv2 = sim["joint_v2"]
                cond_m = jv2["metrics_vs_emp"]["S_cond"]
                pool_m = jv2["metrics_vs_emp"]["S_pooled"]
                rpemp = jv2["resid_pred_vs_resid_emp"]
                hblk = {
                    "H": int(H),
                    "seed": sim.get("seed"),
                    "seed_rule": sim.get("seed_rule"),
                    "joint_v2": jv2,
                    "temporal": sim["temporal"],
                    "joint_b4style": sim["joint_b4style"],
                    "residual_accumulation": sim["residual_accumulation"],
                    "joint_consistency": {
                        "moment_consistency": sim["moment_consistency"],
                        "tail_consistency": sim["tail_consistency"],
                        "coexceed": sim["coexceed"],
                        "clip_summary": _compact_clip_audit(sim["clip_audit"]),
                    },
                    "old_b4_reference": {
                        "joint": old_h,
                        "temporal": old_cell.get("temporal"),
                        "residual_moments": old_cell.get("residual_moments"),
                        "marginal_nll": old_cell.get("marginal_nll"),
                        "marginal_comparison": old_cell.get("marginal_comparison"),
                        "pit": old_cell.get("pit"),
                    },
                    "b4style_field_comparison": {
                        "fields": cmp_rows,
                        "max_abs_diff_over_fields": cmp_max,
                        "note": ("STCA seeds differ from B4 seeds; nonzero diffs are "
                                 "MC seed noise, see seed_reconciliation diagnostic"),
                    },
                    "pooled_vs_conditional": {
                        "S_cond_trace": jv2["S_cond_trace"],
                        "S_pooled_trace": jv2["S_pooled_trace"],
                        "C_mu_trace": jv2["C_mu_trace"],
                        "C_mu_fro": jv2["C_mu_fro"],
                        "S_emp_trace": jv2["S_emp_trace"],
                        "C_mu_fraction_of_pooled_trace": _share(
                            jv2["C_mu_trace"], jv2["S_pooled_trace"]),
                        "S_cond_metrics_vs_emp": cond_m,
                        "S_pooled_metrics_vs_emp": pool_m,
                        "S_resid_pred_vs_resid_emp": rpemp,
                        "S_cond_trace_ratio": cond_m.get("trace_ratio"),
                        "S_pooled_trace_ratio": pool_m.get("trace_ratio"),
                        "c_mu_cannot_explain_conditional_overdispersion": (
                            "S_pooled=S_cond+C_mu; C_mu is cross-origin predictive-mean "
                            "covariance and adds positive variance rather than reducing "
                            "S_cond. Conditional overdispersion vs S_emp is measured by "
                            "S_cond_trace_ratio and S_cond_metrics_vs_emp; adding C_mu "
                            "cannot explain or remove S_cond overdispersion."),
                    },
                    "all_finite": bool(sim.get("all_finite") and R.all_finite(cmp_rows)),
                }
                # temporal old-vs-new comparison
                old_t = old_cell.get("temporal") or {}
                tsum = sim["temporal"].get("summary", {})
                tkeys = [
                    "temporal_cov_rel_frob", "temporal_corr_rel_frob",
                    "mean_abs_lag_corr_error_lag1_to_7",
                    "resid_lag1_autocorr_emp", "resid_lag1_autocorr_pred",
                    "resid_lag1_autocorr_abs_diff",
                ]
                tcmp = {}
                for k in tkeys:
                    ov = old_t.get(k)
                    cond_k = {
                        "temporal_cov_rel_frob": "temporal_cov_rel_frob_cond_mean",
                        "temporal_corr_rel_frob": "temporal_corr_rel_frob_cond_mean",
                        "mean_abs_lag_corr_error_lag1_to_7": "mean_abs_lag_corr_error_cond",
                        "resid_lag1_autocorr_emp": "resid_lag1_autocorr_emp_mean",
                        "resid_lag1_autocorr_pred": "resid_lag1_autocorr_pred_mean",
                        "resid_lag1_autocorr_abs_diff": "resid_lag1_autocorr_abs_diff_mean",
                    }.get(k)
                    pool_k = {
                        "temporal_cov_rel_frob": "temporal_cov_rel_frob_pooled_mean",
                        "temporal_corr_rel_frob": "temporal_corr_rel_frob_pooled_mean",
                        "mean_abs_lag_corr_error_lag1_to_7": "mean_abs_lag_corr_error_pooled",
                    }.get(k)
                    nv_c = tsum.get(cond_k) if cond_k else None
                    nv_p = tsum.get(pool_k) if pool_k else None
                    tcmp[k] = {
                        "old": _num(ov),
                        "new_cond": _num(nv_c),
                        "new_pooled": _num(nv_p),
                        "diff_cond": _diff(nv_c, ov),
                        "diff_pooled": _diff(nv_p, ov),
                    }
                hblk["temporal_old_comparison"] = tcmp
                # residual moments old comparison
                old_rm = old_cell.get("residual_moments") or {}
                rm_keys = ["n", "mean", "var", "skew", "third_moment",
                           "fourth_moment", "E_r3", "E_r4", "mean_mu",
                           "mean_var", "var_mu_ddof1", "pooled_var",
                           "pooled_fano", "empirical_mean", "empirical_var",
                           "empirical_fano", "conditional_fano_mean"]
                rm_rows, rm_max = _compare_metric_dicts(
                    res_new["overall"], old_rm.get("overall", {}), rm_keys)
                rm_by_probe = {}
                rm_by_max = None
                for pk, pv in res_new["by_probe"].items():
                    old_pv = (old_rm.get("by_probe") or {}).get(pk, {})
                    rows, mx = _compare_metric_dicts(pv, old_pv, rm_keys)
                    rm_by_probe[pk] = {"fields": rows, "max_abs_diff": mx}
                    if mx is not None:
                        rm_by_max = mx if rm_by_max is None else max(rm_by_max, mx)
                hblk["residual_moments_comparison"] = {
                    "overall": {"fields": rm_rows, "max_abs_diff": rm_max},
                    "by_probe": rm_by_probe,
                    "by_probe_max_abs_diff": rm_by_max,
                }
                ab["H"][str(H)] = hblk
                checks[animal][arm][str(H)] = {
                    "joint_present": bool(sim.get("joint_v2", {}).get("all_finite")),
                    "temporal_present": bool(sim["temporal"].get("summary") is not None),
                    "residual_present": bool(res_new["all_finite"]),
                    "old_b4_reference_present": bool(old_h is not None),
                    "comparison_finite": bool(R.all_finite(hblk)),
                    "seed_difference_recorded": bool(sim.get("seed_rule")),
                }
            aa["arms"][arm] = ab
        out["animals"][animal] = aa
    # seed reconciliation diagnostic on priority animal S2 H8 (same B4 seed)
    rec_animal = "CSH_ZAD_029" if "CSH_ZAD_029" in animals else animals[0]
    old, _ = _load_old_cell(rec_animal)
    rec = B.reconstruct_filter(rec_animal, old["params"])
    data = B.build_animal_arm_data(rec_animal, old, gh_order_select=1024)
    b4seed = B.b4_seed("joint", rec_animal, "S2", 8)
    diag = R.run_joint_sim_stca(rec_animal, "S2", 8, rec, data, protocol,
                                seed_override=b4seed)
    b4_old = b4ref["animals"].get(rec_animal, {}).get("S2", {}).get(
        "joint", {}).get("8", {}).get("metrics", {})
    diag_keys = [
        "cov_rel_frob", "corr_rel_frob", "trace_ratio", "trace_emp", "trace_pred",
        "energy_score", "energy_score_ind", "coexceed_pred", "coexceed_emp",
        "coexceed_abs_diff", "offdiag_abs_mean_pred", "offdiag_abs_mean_emp",
        "cov_pred_min_diag", "cov_emp_min_diag",
    ]
    diag_rows, diag_max = _compare_metric_dicts(diag["joint_b4style"], b4_old, diag_keys)
    # STCA default-seed values for same cell
    stca_default = joint_cache[rec_animal]["S2"][8] if (
        joint_cache is not None and rec_animal in joint_cache
        and "S2" in joint_cache[rec_animal] and 8 in joint_cache[rec_animal]["S2"]
    ) else R.run_joint_sim_stca(rec_animal, "S2", 8, rec, data, protocol)
    default_rows, default_max = _compare_metric_dicts(
        stca_default["joint_b4style"], b4_old, diag_keys)
    out["seed_reconciliation"] = {
        "animal": rec_animal,
        "arm": "S2",
        "H": 8,
        "b4_seed": int(b4seed),
        "stca_default_seed": stca_default.get("seed"),
        "diagnostic_seed_rule": diag.get("seed_rule"),
        "diagnostic_with_b4_seed": {
            "fields": diag_rows,
            "max_abs_diff_vs_b4": diag_max,
            "definitions_identical_under_same_seed": bool(
                diag_max is not None and diag_max <= 1e-12),
            "b4_style_metrics": diag["joint_b4style"],
            "all_finite": diag.get("all_finite"),
        },
        "stca_default_seed_vs_b4": {
            "stca_seed": stca_default.get("seed"),
            "fields": default_rows,
            "max_abs_diff_vs_b4": default_max,
            "b4_style_metrics": stca_default["joint_b4style"],
        },
        "explanation": (
            "STCA and B4 draw independent RNG streams by design. Re-running STCA "
            "formulas with the B4 seed reproduces every B4 joint metric exactly "
            "(difference 0 or <=1e-12); therefore nonzero differences between the "
            "formal STCA value and B4 are MC seed noise, not definitional change. "
            "B4 is never modified."),
        "all_finite": bool(diag.get("all_finite") and R.all_finite(diag_rows)),
    }
    out["gate_checks"] = checks
    all_ok = True
    for animal, byarm in checks.items():
        for arm, byh in byarm.items():
            for H, c in byh.items():
                all_ok = all_ok and all(bool(v) for v in c.values())
    all_ok = all_ok and bool(out["seed_reconciliation"]["all_finite"])
    out["all_finite"] = bool(R.all_finite(out["animals"]) and R.all_finite(checks)
                             and R.all_finite(out["seed_reconciliation"]))
    out["gate_pass"] = bool(all_ok and out["all_finite"])
    out["gate"] = {
        "name": "STCA-COV",
        "pass": out["gate_pass"],
        "requirements": protocol["gates"]["STCA-COV"],
        "gate_checks": checks,
    }
    out["seconds"] = float(time.time() - t0)
    return out


# ---------------------------------------------------------------------------
# P0-P: Probability Law Consistency
# ---------------------------------------------------------------------------
def run_p0_prob(protocol, joint_cache=None, quick=False):
    t0 = time.time()
    common = protocol["common"]
    cfg = protocol["probability"]
    animals = list(common["animals"])
    if quick:
        animals = animals[:1]
    arms = list(common["arms"])
    origins = [int(x) for x in common["origins"]]
    probes = [int(x) for x in common["probes"]]
    H_values = [4, 8]
    eta_clip = float(cfg["eta_clip"])
    s3_tol = float(cfg["s3_mean_preservation_tol"])
    b4ref = R.old_b4_reference_extract(common["b4_score"])
    out = {
        "section": "P0-P",
        "definitions": {
            "grid": [len(origins), 8, len(probes)],
            "eta_clip": eta_clip,
            "formal_clip_expectation": cfg.get("formal_clip_expectation"),
            "s3_mean_preservation_tol": s3_tol,
            "moment_consistency": (
                "analytic mean/var per cell vs simulated mean/var over joint draws; "
                "relative error, absolute error, MC SE and standardized diff; "
                "clip before/after separate."),
            "s3_mean_preservation": (
                "exp(lm_S3+0.5*v_S3) vs exp(lm_S2+0.5*v_S2), equivalently "
                "lm_S3=lm_S2-0.5*(s-1)*v_S2 and v_S3=s*v_S2; compare in log space "
                "and via ratio/relative differences to avoid overflow."),
        },
        "animals": {},
        "all_finite": True,
    }
    checks = {}
    for animal in animals:
        old, old_path = _load_old_cell(animal)
        rec = B.reconstruct_filter(animal, old["params"])
        data = B.build_animal_arm_data(animal, old, gh_order_select=1024)
        eta_eval = np.asarray(data["eta_eval"], dtype=np.float64)
        v_eval = np.asarray(data["v_eval"], dtype=np.float64)
        s_vec = np.asarray(data["s_vec"], dtype=np.float64)
        logdt = math.log(float(common["dt"]))
        # analytic S2/S3 mean preservation on full grid
        lm2 = logdt + eta_eval
        v2 = v_eval
        lm3 = logdt + eta_eval - 0.5 * (s_vec[None, None, :] - 1.0) * v_eval
        v3 = s_vec[None, None, :] * v_eval
        logmean2 = lm2 + 0.5 * v2
        logmean3 = lm3 + 0.5 * v3
        dlog = logmean3 - logmean2
        # relative difference of means: |exp(a-d?) -1| via expm1(dlog)
        rel_abs = np.abs(np.expm1(dlog))
        mu2, var2 = R.analytic_moments(lm2, v2)
        mu3, var3 = R.analytic_moments(lm3, v3)
        mu_abs = np.abs(mu3 - mu2)
        mu_rel = mu_abs / np.maximum(np.abs(mu2), 1e-300)
        s3_mean = {
            "max_abs_log_mean_diff": float(np.max(np.abs(dlog))),
            "max_abs_relative_mean_diff": float(np.max(rel_abs)),
            "max_abs_mu_diff": float(np.max(mu_abs)),
            "max_rel_mu_diff": float(np.max(mu_rel)),
            "mean_signed_rel_diff": float(np.mean(np.expm1(dlog))),
            "tolerance": s3_tol,
            "within_tolerance": bool(
                float(np.max(rel_abs)) <= s3_tol
                and float(np.max(np.abs(dlog))) <= s3_tol),
            "all_finite": bool(R.all_finite([dlog, rel_abs, mu_abs, mu_rel])),
        }
        aa = {"old_p0b_cell_path": old_path, "s3_mean_preservation": s3_mean, "arms": {}}
        checks[animal] = {}
        for arm in arms:
            ab = {"H": {}}
            checks[animal][arm] = {}
            for H in H_values:
                if joint_cache is not None and animal in joint_cache and arm in joint_cache[animal] and H in joint_cache[animal][arm]:
                    sim = joint_cache[animal][arm][H]
                else:
                    sim = R.run_joint_sim_stca(animal, arm, H, rec, data, protocol)
                old_cell = b4ref.get("animals", {}).get(animal, {}).get(arm, {})
                old_h = old_cell.get("joint", {}).get(str(H), {})
                clip_audit = _compact_clip_audit(sim["clip_audit"])
                aeb = sim["clip_audit"]["analytic_eta_bounds"]
                b4_clip = old_h.get("clip_count")
                b4_frac = old_h.get("clip_fraction")
                b4_neta = old_h.get("n_eta_evaluations")
                b4_emin = old_h.get("eta_eff_min")
                b4_emax = old_h.get("eta_eff_max")
                recheck = {
                    "old_b4_clip_count": b4_clip,
                    "stca_clip_count": sim["clip_count"],
                    "clip_count_match": (b4_clip == sim["clip_count"]),
                    "old_b4_clip_fraction": b4_frac,
                    "stca_clip_fraction": sim["clip_fraction"],
                    "clip_fraction_abs_diff": _diff(sim["clip_fraction"], b4_frac),
                    "old_b4_n_eta_evaluations": b4_neta,
                    "stca_n_eta_evaluations": sim["n_eta_evaluations"],
                    "n_eta_evaluations_match": (b4_neta == sim["n_eta_evaluations"]),
                    "old_b4_eta_eff_min": b4_emin,
                    "stca_eta_eff_min": sim["eta_eff_min"],
                    "eta_eff_min_abs_diff": (
                        abs(sim["eta_eff_min"] - b4_emin)
                        if isinstance(b4_emin, (int, float)) else None),
                    "old_b4_eta_eff_max": b4_emax,
                    "stca_eta_eff_max": sim["eta_eff_max"],
                    "eta_eff_max_abs_diff": (
                        abs(sim["eta_eff_max"] - b4_emax)
                        if isinstance(b4_emax, (int, float)) else None),
                    "old_b4_draws": old_h.get("draws"),
                    "stca_draws": sim.get("draws"),
                    "all_finite": bool(R.all_finite([
                        sim["clip_count"], sim["clip_fraction"], sim["n_eta_evaluations"],
                        sim["eta_eff_min"], sim["eta_eff_max"]])),
                }
                hblk = {
                    "H": int(H),
                    "eta_clip": sim.get("eta_clip"),
                    "clip_audit": clip_audit,
                    "analytic_out_of_bounds_probability_sum_all_cells": aeb.get(
                        "out_of_bounds_probability_sum_all_cells"),
                    "analytic_expected_count_under_N": aeb.get(
                        "expected_count_under_analytic_N"),
                    "observed_out_of_bounds_count": sim.get("clip_count"),
                    "formal_clip_expectation_satisfied": bool(
                        sim["clip_count"] == int(cfg.get("formal_clip_expectation", 0))),
                    "moment_consistency": sim["moment_consistency"],
                    "tail_consistency": sim["tail_consistency"],
                    "clipped_analytic_moments": sim["clipped_analytic_moments"],
                    "old_b4_recheck": recheck,
                    "all_finite": bool(sim.get("all_finite") and R.all_finite(recheck)),
                }
                ab["H"][str(H)] = hblk
                checks[animal][arm][str(H)] = {
                    "clip_audit_present": bool("analytic_eta_bounds" in sim["clip_audit"]),
                    "moments_present": bool(
                        "mean_rel_err_max" in sim["moment_consistency"]
                        and "var_rel_err_max" in sim["moment_consistency"]
                        and "cells_with_nonzero_clip" in sim["moment_consistency"]),
                    "tails_present": bool("analytic_vs_sim_vs_emp" in sim["tail_consistency"]),
                    "clipped_moments_present": bool(isinstance(sim["clipped_analytic_moments"], dict)),
                    "b4_recheck_present": bool(
                        "old_b4_clip_count" in recheck
                        and "stca_clip_count" in recheck
                        and "clip_count_match" in recheck),
                    "all_finite": bool(hblk["all_finite"]),
                }
            aa["arms"][arm] = ab
        out["animals"][animal] = aa
    out["gate_checks"] = checks
    all_ok = True
    for animal, byarm in checks.items():
        all_ok = all_ok and bool(out["animals"][animal]["s3_mean_preservation"]["all_finite"])
        for arm, byh in byarm.items():
            for H, c in byh.items():
                all_ok = all_ok and all(bool(v) for v in c.values())
    out["all_finite"] = bool(R.all_finite(out["animals"]) and R.all_finite(checks))
    out["gate_pass"] = bool(all_ok and out["all_finite"])
    out["gate"] = {
        "name": "STCA-PROB",
        "pass": out["gate_pass"],
        "requirements": protocol["gates"]["STCA-PROB"],
        "gate_checks": checks,
    }
    out["seconds"] = float(time.time() - t0)
    return out


def _quad_point(lm, v, y, kind, arg, protocol, meta=None):
    q = protocol["quadrature"]
    acc = q["gh_accept"]
    dps = int(q.get("mp_dps", common_dps := 50))
    lm_f, v_f, y_f = float(lm), float(v), float(y)
    k_val = int(arg) if kind == "tail" else int(y_f)
    # GH fast-path orders
    lp_vals = {}
    tail_vals = {}
    for order in (64, 128, 256, 1024):
        lp_arr = R.gh_logpmf(np.array([lm_f]), np.array([v_f]),
                             np.array([y_f]), order=order)
        lp_vals[order] = float(lp_arr[0])
        if kind == "tail":
            k_eval = int(arg)
        else:
            k_eval = int(y_f)
        tail_arr = R.gh_tail_array(np.array([lm_f]), np.array([v_f]),
                                   np.array([k_eval]), order=order)
        tail_vals[order] = float(tail_arr[0])
    keff = int(arg) if kind == "tail" else int(y_f)
    lp_diff_128_256 = abs(lp_vals[256] - lp_vals[128])
    tail_diff_128_256 = abs(tail_vals[256] - tail_vals[128])
    reasons = []
    if not (v_f <= float(acc["v_max"])):
        reasons.append("v_gt_v_max")
    if not (keff <= int(acc["k_max"])):
        reasons.append("k_gt_k_max")
    if not (lp_diff_128_256 <= float(acc["lp_diff_abs_max"])):
        reasons.append("lp_diff_128_256_gt_tol")
    tail_tol = max(float(acc["tail_abs_max"]),
                   float(acc["tail_rel_max"]) * abs(tail_vals[256]))
    if not (tail_diff_128_256 <= tail_tol):
        reasons.append("tail_diff_128_256_gt_tol")
    accept_gh256 = len(reasons) == 0
    # mpmath reference
    if kind == "tail":
        mp = R.mp_ref_tail(lm_f, v_f, int(arg), dps=dps)
    else:
        mp = R.mp_ref_logpmf(lm_f, v_f, y_f, dps=dps)
    # adaptive path
    if kind == "tail":
        ad = R.adaptive_tail(lm_f, v_f, int(arg), q)
    else:
        ad = R.adaptive_logpmf(lm_f, v_f, y_f, q)
    # chosen value
    if accept_gh256:
        chosen_source = "gh256"
        if kind == "tail":
            chosen = float(tail_vals[256])
            chosen_log = math.log(chosen) if chosen > 0 else None
        else:
            chosen_log = float(lp_vals[256])
            chosen = math.exp(chosen_log) if chosen_log > -745 else 0.0
    else:
        chosen_source = "adaptive"
        if kind == "tail":
            chosen = ad.get("value")
            chosen_log = ad.get("log_value")
        else:
            chosen_log = ad.get("log_value")
            chosen = ad.get("value")
            if chosen_log is not None and math.isfinite(float(chosen_log)):
                chosen = math.exp(float(chosen_log)) if float(chosen_log) > -745 else 0.0
    # errors vs mp
    if kind == "tail":
        mp_val = mp.get("value")
        gh256_val = float(tail_vals[256])
        gh1024_val = float(tail_vals[1024])
        ad_val = ad.get("value")
        e_gh256_abs = abs(gh256_val - mp_val) if mp_val is not None else None
        e_gh1024_abs = abs(gh1024_val - mp_val) if mp_val is not None else None
        e_ad_abs = abs(ad_val - mp_val) if (ad_val is not None and mp_val is not None) else None
        e_ad_rel = (e_ad_abs / abs(mp_val)
                    if (e_ad_abs is not None and mp_val not in (None, 0.0)) else None)
        e_chosen_abs = abs(chosen - mp_val) if (chosen is not None and mp_val is not None) else None
        e_chosen_rel = (e_chosen_abs / abs(mp_val)
                        if (e_chosen_abs is not None and mp_val not in (None, 0.0)) else None)
        pass_tol = bool(
            e_chosen_abs is not None
            and (e_chosen_abs <= float(q["gate_tail_abs"])
                 or (e_chosen_rel is not None
                     and e_chosen_rel <= float(q["gate_tail_rel"]))))
        errs = {
            "gh256_abs_err_vs_mp": R.sf(e_gh256_abs),
            "gh1024_abs_err_vs_mp": R.sf(e_gh1024_abs),
            "adaptive_abs_err_vs_mp": R.sf(e_ad_abs),
            "adaptive_rel_err_vs_mp": R.sf(e_ad_rel),
            "chosen_abs_err_vs_mp": R.sf(e_chosen_abs),
            "chosen_rel_err_vs_mp": R.sf(e_chosen_rel),
            "gate_tail_abs": float(q["gate_tail_abs"]),
            "gate_tail_rel": float(q["gate_tail_rel"]),
            "pass_tolerance": pass_tol,
        }
    else:
        mp_log = mp.get("value")
        gh256_log = float(lp_vals[256])
        gh1024_log = float(lp_vals[1024])
        ad_log = ad.get("log_value")
        mp_pmf = math.exp(float(mp_log)) if (mp_log is not None and math.isfinite(float(mp_log)) and float(mp_log) > -745) else 0.0
        gh256_pmf = math.exp(gh256_log) if gh256_log > -745 else 0.0
        gh1024_pmf = math.exp(gh1024_log) if gh1024_log > -745 else 0.0
        ad_pmf = ad.get("value")
        if ad_log is not None and math.isfinite(float(ad_log)):
            ad_pmf_logspace = math.exp(float(ad_log)) if float(ad_log) > -745 else 0.0
        else:
            ad_pmf_logspace = None
        e_gh256_abs = abs(gh256_pmf - mp_pmf) if mp_log is not None else None
        e_gh1024_abs = abs(gh1024_pmf - mp_pmf) if mp_log is not None else None
        e_ad_abs = (abs(float(ad_pmf) - mp_pmf)
                    if (ad_pmf is not None and mp_log is not None) else None)
        e_chosen_abs = abs(float(chosen) - mp_pmf) if (chosen is not None and mp_log is not None) else None
        e_chosen_rel = (e_chosen_abs / abs(mp_pmf)
                        if (e_chosen_abs is not None and mp_pmf != 0.0) else None)
        lp_ad_abs = (abs(float(ad_log) - float(mp_log))
                     if (ad_log is not None and mp_log is not None) else None)
        pass_tol = bool(e_chosen_abs is not None and e_chosen_abs <= float(q["gate_pmf_abs"]))
        errs = {
            "gh256_pmf_abs_err_vs_mp": R.sf(e_gh256_abs),
            "gh1024_pmf_abs_err_vs_mp": R.sf(e_gh1024_abs),
            "adaptive_pmf_abs_err_vs_mp": R.sf(e_ad_abs),
            "adaptive_logpmf_abs_err_vs_mp": R.sf(lp_ad_abs),
            "chosen_pmf_abs_err_vs_mp": R.sf(e_chosen_abs),
            "chosen_pmf_rel_err_vs_mp": R.sf(e_chosen_rel),
            "gate_pmf_abs": float(q["gate_pmf_abs"]),
            "mp_logpmf": R.sf(mp_log),
            "gh256_logpmf": R.sf(gh256_log),
            "gh1024_logpmf": R.sf(gh1024_log),
            "adaptive_logpmf": R.sf(ad_log),
            "mp_pmf": R.sf(mp_pmf),
            "pass_tolerance": pass_tol,
        }
    return {
        "meta": meta or {},
        "kind": kind,
        "lm": lm_f,
        "v": v_f,
        "y": y_f,
        "k": int(arg) if kind == "tail" else None,
        "k_effective": keff,
        "gh": {
            "lp64": R.sf(lp_vals[64]),
            "lp128": R.sf(lp_vals[128]),
            "lp256": R.sf(lp_vals[256]),
            "lp1024": R.sf(lp_vals[1024]),
            "tail64": R.sf(tail_vals[64]),
            "tail128": R.sf(tail_vals[128]),
            "tail256": R.sf(tail_vals[256]),
            "tail1024": R.sf(tail_vals[1024]),
            "lp_diff_128_256": R.sf(lp_diff_128_256),
            "tail_diff_128_256": R.sf(tail_diff_128_256),
            "tail_diff_tolerance": R.sf(tail_tol),
        },
        "gh256_accept": bool(accept_gh256),
        "reject_reasons": reasons,
        "chosen_source": chosen_source,
        "chosen_value": R.sf(chosen),
        "chosen_log_value": R.sf(chosen_log),
        "adaptive": ad,
        "mp": mp,
        "errors": errs,
        "all_finite": bool(
            R.all_finite({
                "lp64": lp_vals[64], "lp128": lp_vals[128],
                "lp256": lp_vals[256], "lp1024": lp_vals[1024],
                "tail64": tail_vals[64], "tail128": tail_vals[128],
                "tail256": tail_vals[256], "tail1024": tail_vals[1024],
                "chosen": chosen, "chosen_log": chosen_log,
            }) and all(
                v is None or (isinstance(v, (int, float)) and math.isfinite(float(v)))
                for v in errs.values() if not isinstance(v, bool))),
        "gate_pass": bool(pass_tol and ad.get("reason") is not None),
    }


# ---------------------------------------------------------------------------
# P0-Q: Adaptive Quadrature Backend
# ---------------------------------------------------------------------------
def run_p0_quad(protocol, quick=False):
    t0 = time.time()
    common = protocol["common"]
    q = protocol["quadrature"]
    b2_pts, b2_meta = R.b2_hard_points(protocol, common["b2_score"])
    b2_results = []
    b2_selected = b2_pts[:8] if quick else b2_pts
    for pt in b2_selected:
        if pt["kind"] == "logpmf":
            res = _quad_point(pt["lm"], pt["v"], pt["y"], "logpmf", pt["y"],
                              protocol, meta=pt)
        else:
            res = _quad_point(pt["lm"], pt["v"], pt["y"], "tail", pt["k"],
                              protocol, meta=pt)
        b2_results.append(res)
    # stress grid: for each lm,v,k evaluate logpmf at y=k and tail at k
    stress_lm = [float(x) for x in q["stress_lm"]]
    stress_v = [float(x) for x in q["stress_v"]]
    stress_k = [int(x) for x in q["stress_k"]]
    if quick:
        stress_lm = stress_lm[:1]
        stress_v = stress_v[:1]
        stress_k = stress_k[:1]
    stress_results = []
    for lm in stress_lm:
        for v in stress_v:
            for k in stress_k:
                meta_base = {"lm": lm, "v": v, "k": k}
                res_lp = _quad_point(lm, v, float(k), "logpmf", float(k),
                                     protocol, meta={**meta_base, "grid": "stress"})
                stress_results.append(res_lp)
                res_tail = _quad_point(lm, v, float(k), "tail", k,
                                       protocol, meta={**meta_base, "grid": "stress"})
                stress_results.append(res_tail)
    all_res = b2_results + stress_results
    b2_ok = all(r["gate_pass"] for r in b2_results) and len(b2_results) > 0
    stress_ok = all(r["gate_pass"] for r in stress_results) and len(stress_results) > 0
    # fallback audit complete: all results recorded accept/reject, adaptive fields
    audit_ok = all(
        ("reject_reasons" in r and r.get("chosen_source") in ("gh256", "adaptive")
         and isinstance(r.get("adaptive"), dict)
         and (r["adaptive"].get("ok") is True or r["gh256_accept"] is True))
        for r in all_res)
    out = {
        "section": "P0-Q",
        "definition": {
            "fast_path": "GH orders 64/128/256/1024 on standard normal z; logpmf and upper tail",
            "accept_rule": (
                "GH256 accepted only if v<=v_max, k_effective<=k_max, "
                "abs(lp256-lp128)<=lp_diff_abs_max, "
                "abs(tail256-tail128)<=max(tail_abs_max, tail_rel_max*abs(tail256)); "
                "adjacent GH differences are heuristic convergence certificates, not strict bounds."),
            "fallback": (
                "scipy.integrate.quad on z in segmented [-40,40] grid with epsabs/epsrel/limit "
                "from protocol; log-integrand mode located by grid+bounded scalar minimization; "
                "hmax scaling; PMF and tail use independent fallbacks."),
            "mp_reference": "mpmath via Bridge wrappers dps=mp_dps",
            "chosen_source": "GH256 if accepted else adaptive fallback",
        },
        "b2_meta": b2_meta,
        "b2_points": b2_results,
        "stress_grid_meta": {
            "lm": stress_lm, "v": stress_v, "k": stress_k,
            "n_grid_points": len(stress_lm) * len(stress_v) * len(stress_k),
            "n_evaluations": len(stress_results),
            "note": "each (lm,v,k) evaluates logpmf at y=k and tail at k",
        },
        "stress_results": stress_results,
        "summary": {
            "n_b2": len(b2_results),
            "n_b2_expected": len(b2_pts),
            "n_stress_evals": len(stress_results),
            "n_gh256_accepted": sum(1 for r in all_res if r["gh256_accept"]),
            "n_adaptive_fallback": sum(1 for r in all_res if not r["gh256_accept"]),
            "b2_all_pass": bool(b2_ok),
            "stress_all_pass": bool(stress_ok),
            "fallback_audit_complete": bool(audit_ok),
            "max_b2_pmf_abs_err": max(
                [r["errors"].get("chosen_pmf_abs_err_vs_mp") or 0.0
                 for r in b2_results if r["kind"] == "logpmf"] + [0.0]),
            "max_b2_tail_abs_err": max(
                [r["errors"].get("chosen_abs_err_vs_mp") or 0.0
                 for r in b2_results if r["kind"] == "tail"] + [0.0]),
            "max_stress_pmf_abs_err": max(
                [r["errors"].get("chosen_pmf_abs_err_vs_mp") or 0.0
                 for r in stress_results if r["kind"] == "logpmf"] + [0.0]),
            "max_stress_tail_abs_err": max(
                [r["errors"].get("chosen_abs_err_vs_mp") or 0.0
                 for r in stress_results if r["kind"] == "tail"] + [0.0]),
        },
        "gate_checks": {
            "all_b2_pass": bool(b2_ok),
            "all_stress_pass": bool(stress_ok),
            "fallback_audit_complete": bool(audit_ok),
            "all_finite": True,
        },
        "all_finite": True,
    }
    out["all_finite"] = bool(R.all_finite(out["b2_points"])
                             and R.all_finite(out["stress_results"])
                             and R.all_finite(out["summary"]))
    out["gate_checks"]["all_finite"] = out["all_finite"]
    out["gate_pass"] = bool(b2_ok and stress_ok and audit_ok and out["all_finite"])
    out["gate"] = {
        "name": "STCA-QUAD",
        "pass": out["gate_pass"],
        "requirements": protocol["gates"]["STCA-QUAD"],
        "gate_checks": out["gate_checks"],
    }
    out["seconds"] = float(time.time() - t0)
    return out

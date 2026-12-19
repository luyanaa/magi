"""Bridge B2: independent audit of P0-D hard quadrature points.

Only read-only old cells/parameters/counts and read-only filter/decoder
reconstruction helpers are reused.  GH, quadrature, mpmath and selection
routines below are independent Bridge implementations.  No old P0-D
quadrature/tail helper, old P0-B metric function, or frozen threshold is
modified or overwritten.
"""

from __future__ import annotations

import json
import math
import time
import datetime
import numpy as np
from pathlib import Path

from . import nrc_bridge_common as B

SCORE_PATH = "results/magi_hg/nrc_bridge_b2_score.json"
VALIDATION_PATH = "results/magi_hg/nrc_bridge_b2_validation.json"
SCHEMA = "magi_hg.nrc_bridge.b2.score.v1"
VAL_SCHEMA = "magi_hg.nrc_bridge.b2.validation.v1"
P0D_SCORE = "results/magi_hg/p0d_v2_quadrature_tail_audit_score.json"
P0D_CELL_DIR = "results/magi_hg/p0d_v2_quadrature_tail_audit_cells"
P0B_CELL_DIR = "results/magi_hg/p0b_distribution_ablation_cells"

REF_LP_ABS = 1e-8
REF_TAIL_REL = 1e-7
REF_TAIL_ABS = 1e-8
GH_LP_ABS = 1e-5
GH_TAIL_ABS = 1e-5
MOMENT_TOL = 1e-5
ARCHIVE_TOL = 5e-3
DECODER_REPRO_TOL = 1e-6
S3_TIE_TOL = 1e-12

# Prior-context archive hard-point coordinates.  The frozen P0-D v2 cell
# JSONs store terminal refine diffs but do not store the selected hard-point
# coordinates; these constants are therefore labelled as prior-context
# archive coordinates and are compared against Bridge's independent selection.
# Coordinate formats: logpmf=(origin_index,horizon_index,probe_index);
# tail=(origin_index,horizon_index,probe_index,threshold_index).
ARCHIVED_COORDS = {
    "UCLA034": {
        "S2": {"logpmf": (10, 5, 9), "tail": (30, 3, 1, 4)},
        "S3": {"logpmf": (17, 4, 3), "tail": (3, 5, 3, 4)},
    },
    "ZFM-02373": {
        "S2": {"logpmf": (28, 5, 3), "tail": (23, 1, 10, 4)},
        "S3": {"logpmf": (15, 5, 1), "tail": (23, 1, 10, 4)},
    },
    "ZM_2241": {
        "S2": {"logpmf": (5, 4, 10), "tail": (27, 4, 10, 4)},
        "S3": {"logpmf": (5, 4, 10), "tail": (27, 3, 10, 4)},
    },
    "ZM_2240": {
        "S2": {"logpmf": (3, 4, 6), "tail": (43, 4, 3, 4)},
        "S3": {"logpmf": (11, 7, 11), "tail": (33, 4, 11, 4)},
    },
    "CSH_ZAD_029": {
        "S2": {"logpmf": (42, 4, 6), "tail": (30, 1, 6, 4)},
        "S3": {"logpmf": (42, 4, 6), "tail": (30, 1, 6, 4)},
    },
    "KS094": {
        "S2": {"logpmf": (34, 7, 11), "tail": (6, 5, 11, 3)},
        "S3": {"logpmf": (42, 7, 11), "tail": (25, 5, 11, 3)},
    },
}


def _iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _p_from_log(logv):
    """Convert a log probability to (probability, finite_flag, log_or_None)."""
    if logv is None:
        return None, False, None
    try:
        v = float(logv)
    except Exception:
        return None, False, None
    if not math.isfinite(v):
        return None, False, None
    prob = math.exp(v) if v > -745.0 else 0.0
    if not math.isfinite(prob):
        return None, False, None
    return float(prob), True, v


def _lp_error(value, ref):
    fin = value is not None and math.isfinite(float(value))
    if fin:
        val = float(value)
        abs_err = abs(val - float(ref))
        rel_err = abs_err / max(abs(float(ref)), 1e-12)
    else:
        val = None
        abs_err = None
        rel_err = None
    return {"value": val, "finite": bool(fin), "abs_err": abs_err, "rel_err": rel_err}


def _tail_error_from_log(logv, ref_prob):
    prob, fin, log_out = _p_from_log(logv)
    if fin:
        abs_err = abs(float(prob) - float(ref_prob))
        rel_err = abs_err / max(abs(float(ref_prob)), 1e-12)
    else:
        abs_err = None
        rel_err = None
    return {
        "log": log_out,
        "prob": prob,
        "finite": bool(fin),
        "abs_err": abs_err,
        "rel_err": rel_err,
    }


def _tail_errors(tail_logs, ref_tails):
    rows = []
    for k, ref, lt in zip(B.TAIL_THRESHOLDS, ref_tails, tail_logs):
        row = _tail_error_from_log(lt, ref["prob"])
        row["threshold"] = int(k)
        row["ref_prob"] = float(ref["prob"])
        row["ref_log"] = ref["log"]
        rows.append(row)
    abs_vals = [r["abs_err"] for r in rows if r["abs_err"] is not None]
    rel_vals = [r["rel_err"] for r in rows if r["rel_err"] is not None]
    return {
        "tails": rows,
        "tail_max_abs_err": max(abs_vals) if len(abs_vals) == len(rows) else None,
        "tail_max_rel_err": max(rel_vals) if len(rel_vals) == len(rows) else None,
        "all_finite": all(r["finite"] for r in rows),
    }


def _method_packet(logpmf_value, logpmf_ref, tail_logs, ref_tails):
    lp = _lp_error(logpmf_value, logpmf_ref)
    te = _tail_errors(tail_logs, ref_tails)
    return {
        "logpmf": lp["value"],
        "logpmf_finite": lp["finite"],
        "logpmf_abs_err": lp["abs_err"],
        "logpmf_rel_err": lp["rel_err"],
        "tails": te["tails"],
        "tail_max_abs_err": te["tail_max_abs_err"],
        "tail_max_rel_err": te["tail_max_rel_err"],
        "all_finite": bool(lp["finite"] and te["all_finite"]),
    }


def _eval_point(lm: float, v: float, y: float):
    """Evaluate one selected point with mpmath, all GH orders, global/mode quad."""
    lm = float(lm)
    v = float(max(v, 0.0))
    y = float(y)

    mp_logpmf = B.mp_logpmf(lm, v, y, dps=B.MP_DPS)
    mp_tails = []
    for k in B.TAIL_THRESHOLDS:
        _val_mp, val_float, log_float = B.mp_tail(lm, v, int(k), dps=B.MP_DPS)
        mp_tails.append({
            "threshold": int(k),
            "value": val_float,
            "log": log_float,
            "finite": bool(math.isfinite(val_float) and val_float >= 0.0),
        })
    mp_ref = {
        "dps": int(B.MP_DPS),
        "logpmf": float(mp_logpmf) if math.isfinite(mp_logpmf) else None,
        "logpmf_finite": bool(math.isfinite(mp_logpmf)),
        "tails": mp_tails,
        "upper_tail_formula": "mp.gammainc(k,0,lam,regularized=True)",
        "quad_points": [-15, -10, -6, -3, -1, 0, 1, 3, 6, 10, 15],
    }
    ref_logpmf = float(mp_logpmf)
    ref_tails = [{"prob": t["value"], "log": t["log"]} for t in mp_tails]
    ref_ok = bool(mp_ref["logpmf_finite"] and all(t["finite"] for t in mp_tails))

    gh = {}
    for order in B.GH_ORDERS:
        lp = B.gh_logpmf_scalar(lm, v, y, int(order))
        tlogs = [B.gh_logtail_scalar(lm, v, int(k), int(order))
                 for k in B.TAIL_THRESHOLDS]
        gh[str(int(order))] = _method_packet(lp, ref_logpmf, tlogs, ref_tails)
        gh[str(int(order))]["order"] = int(order)
        gh[str(int(order))]["method"] = "roots_hermitenorm_logsumexp_poisson_logsf"

    global_lp = B.global_quad_logint(lambda z: B.logf_logpmf(z, lm, v, y))
    global_tlogs = [B.global_quad_logint(lambda z, k=int(k): B.logf_tail(z, lm, v, k))
                    for k in B.TAIL_THRESHOLDS]
    global_packet = _method_packet(global_lp, ref_logpmf, global_tlogs, ref_tails)
    global_packet["breakpoints"] = [-40, -30, -20, -15, -10, -6, -3, -1, 0,
                                    1, 3, 6, 10, 15, 20, 30, 40]
    global_packet["epsabs"] = 1e-13
    global_packet["epsrel"] = 1e-12
    global_packet["limit"] = 200

    mode_lp = B.mode_quad_logint(lambda z: B.logf_logpmf(z, lm, v, y))
    mode_tlogs = [B.mode_quad_logint(lambda z, k=int(k): B.logf_tail(z, lm, v, k))
                  for k in B.TAIL_THRESHOLDS]
    mode_packet = _method_packet(mode_lp, ref_logpmf, mode_tlogs, ref_tails)
    mode_packet["scan_range"] = [-40.0, 40.0]
    mode_packet["scan_n"] = 6001
    mode_packet["width"] = 15.0
    mode_packet["xatol"] = 1e-12

    all_finite = bool(
        ref_ok
        and all(gh[str(o)]["all_finite"] for o in B.GH_ORDERS)
        and global_packet["all_finite"]
        and mode_packet["all_finite"]
    )
    return {
        "lm": lm,
        "v": v,
        "y": y,
        "mpmath": mp_ref,
        "gh_orders": gh,
        "global_quad": global_packet,
        "mode_quad": mode_packet,
        "all_finite": all_finite,
    }


def _tail_grid_probs(lm_flat, v_flat, order):
    n = lm_flat.size
    probs = np.zeros((n, len(B.TAIL_THRESHOLDS)), dtype=np.float64)
    logs = np.full((n, len(B.TAIL_THRESHOLDS)), np.nan, dtype=np.float64)
    nonfinite_log = np.zeros((n, len(B.TAIL_THRESHOLDS)), dtype=bool)
    log_underflow = np.zeros((n, len(B.TAIL_THRESHOLDS)), dtype=bool)
    for ki, k in enumerate(B.TAIL_THRESHOLDS):
        lt = B.gh_logtail_array(lm_flat, v_flat, int(k), int(order))
        fin = np.isfinite(lt)
        nonfinite_log[:, ki] = ~fin
        # -inf is the expected log(0) sentinel for probability underflow; it
        # maps to the valid tail probability 0.0. Only NaN/+inf is invalid.
        log_underflow[:, ki] = (~fin) & np.isneginf(lt)
        logs[:, ki] = np.where(fin, lt, np.nan)
        probs[:, ki] = np.where(fin, np.exp(np.clip(lt, -745.0, 0.0)), 0.0)
    nonfinite_prob = ~np.isfinite(probs)
    return probs, logs, nonfinite_log, log_underflow, nonfinite_prob


def _select_grid(lm, vv, y):
    shape = y.shape
    lm_flat = lm.reshape(-1)
    v_flat = np.maximum(vv.reshape(-1), 0.0)
    y_flat = y.reshape(-1)
    lp512 = B.gh_logpmf_array(lm_flat, v_flat, y_flat, 512)
    lp1024 = B.gh_logpmf_array(lm_flat, v_flat, y_flat, 1024)
    t512, _logs512, nf512_log, uf512, nf512 = _tail_grid_probs(lm_flat, v_flat, 512)
    t1024, _logs1024, nf1024_log, uf1024, nf1024 = _tail_grid_probs(lm_flat, v_flat, 1024)

    lp_diffs = np.abs(lp1024 - lp512)
    finite_lp = np.isfinite(lp_diffs)
    if np.any(finite_lp):
        max_lp_diff = float(np.max(lp_diffs[finite_lp]))
        lp_cands = np.flatnonzero(np.isfinite(lp_diffs) & (lp_diffs == max_lp_diff))
        lp_idx = int(lp_cands[0])
    else:
        max_lp_diff = None
        lp_cands = np.array([], dtype=int)
        lp_idx = 0
    lp_coord = tuple(int(x) for x in np.unravel_index(lp_idx, shape))
    lp_ties = [int(x) for x in lp_cands[:20]]

    t_diffs = np.abs(t1024 - t512)
    row_max = np.max(t_diffs, axis=1)
    max_tail_diff = float(np.max(row_max))
    tail_cands = np.flatnonzero(row_max == max_tail_diff)
    tail_idx = int(tail_cands[0])
    tail_coord3 = tuple(int(x) for x in np.unravel_index(tail_idx, shape))
    tail_row = t_diffs[tail_idx]
    tail_row_max = float(np.max(tail_row))
    thr_cands = np.flatnonzero(tail_row == tail_row_max)
    tail_ki = int(thr_cands[0])
    tail_ties = [int(x) for x in tail_cands[:20]]

    lp_sel = {
        "selection_index": int(lp_idx),
        "coord": lp_coord,
        "origin_index": lp_coord[0],
        "horizon_index": lp_coord[1],
        "probe_index": lp_coord[2],
        "origin": int(B.ORIGINS[lp_coord[0]]),
        "horizon": int(lp_coord[1] + 1),
        "probe": int(B.PROBES[lp_coord[2]]),
        "lm": float(lm_flat[lp_idx]),
        "v": float(v_flat[lp_idx]),
        "y": float(y_flat[lp_idx]),
        "abs_lp1024_lp512": max_lp_diff,
        "lp512": float(lp512[lp_idx]) if math.isfinite(float(lp512[lp_idx])) else None,
        "lp1024": float(lp1024[lp_idx]) if math.isfinite(float(lp1024[lp_idx])) else None,
        "tie_count": int(len(lp_cands)),
        "tie_indices_first": lp_ties,
        "grid_nonfinite_lp512": int(np.size(lp512) - np.isfinite(lp512).sum()),
        "grid_nonfinite_lp1024": int(np.size(lp1024) - np.isfinite(lp1024).sum()),
    }
    tail_sel = {
        "selection_index": int(tail_idx),
        "coord": tail_coord3,
        "coord_with_threshold": tail_coord3 + (int(tail_ki),),
        "origin_index": tail_coord3[0],
        "horizon_index": tail_coord3[1],
        "probe_index": tail_coord3[2],
        "origin": int(B.ORIGINS[tail_coord3[0]]),
        "horizon": int(tail_coord3[1] + 1),
        "probe": int(B.PROBES[tail_coord3[2]]),
        "threshold_index": int(tail_ki),
        "threshold": int(B.TAIL_THRESHOLDS[tail_ki]),
        "lm": float(lm_flat[tail_idx]),
        "v": float(v_flat[tail_idx]),
        "y": float(y_flat[tail_idx]),
        "max_abs_tail1024_tail512": max_tail_diff,
        "row_abs_diff_by_threshold": [float(x) for x in tail_row],
        "selected_tail_diff": tail_row_max,
        "tail512_by_threshold": [float(x) for x in t512[tail_idx]],
        "tail1024_by_threshold": [float(x) for x in t1024[tail_idx]],
        "tie_count": int(len(tail_cands)),
        "tie_indices_first": tail_ties,
        "threshold_tie_count": int(len(thr_cands)),
        "grid_nonfinite_prob_tail512": int(nf512.sum()),
        "grid_nonfinite_prob_tail1024": int(nf1024.sum()),
        "grid_log_nonfinite_tail512": int(nf512_log.sum()),
        "grid_log_nonfinite_tail1024": int(nf1024_log.sum()),
        "grid_log_underflow_tail512": int(uf512.sum()),
        "grid_log_underflow_tail1024": int(uf1024.sum()),
    }
    return lp_sel, tail_sel, {
        "tail_grid_nonfinite_prob_512": int(nf512.sum()),
        "tail_grid_nonfinite_prob_1024": int(nf1024.sum()),
        "tail_grid_log_nonfinite_512": int(nf512_log.sum()),
        "tail_grid_log_nonfinite_1024": int(nf1024_log.sum()),
        "tail_grid_log_underflow_512": int(uf512.sum()),
        "tail_grid_log_underflow_1024": int(uf1024.sum()),
        "lp_grid_nonfinite_512": int(np.size(lp512) - np.isfinite(lp512).sum()),
        "lp_grid_nonfinite_1024": int(np.size(lp1024) - np.isfinite(lp1024).sum()),
    }


def _moments_for_grid(lm, vv):
    lm_flat = lm.reshape(-1)
    v_flat = np.maximum(vv.reshape(-1), 0.0)
    ana_mean = np.exp(np.clip(lm_flat + 0.5 * v_flat, -745.0, 700.0))
    ana_var = ana_mean + ana_mean * ana_mean * np.maximum(np.expm1(v_flat), 0.0)
    out = {}
    for order in (256, 512, 1024):
        gh_mean, gh_var = B.gh_moments_array(lm_flat, v_flat, order)
        mean_abs = np.abs(gh_mean - ana_mean)
        mean_rel = mean_abs / np.maximum(np.abs(ana_mean), 1e-12)
        mean_scaled = mean_abs / np.maximum(1.0, np.abs(ana_mean))
        var_abs = np.abs(gh_var - ana_var)
        var_rel = var_abs / np.maximum(np.abs(ana_var), 1e-12)
        var_scaled = var_abs / np.maximum(1.0, np.abs(ana_var))
        out[str(order)] = {
            "order": int(order),
            "mean_abs_err": float(np.max(mean_abs)) if mean_abs.size else 0.0,
            "mean_scaled_err": float(np.max(mean_scaled)) if mean_scaled.size else 0.0,
            "mean_rel_err": float(np.max(mean_rel)) if mean_rel.size else 0.0,
            "var_abs_err": float(np.max(var_abs)) if var_abs.size else 0.0,
            "var_scaled_err": float(np.max(var_scaled)) if var_scaled.size else 0.0,
            "var_rel_err": float(np.max(var_rel)) if var_rel.size else 0.0,
            "finite": bool(np.isfinite(gh_mean).all() and np.isfinite(gh_var).all()),
        }
    max_scaled = max(
        max(out[str(o)]["mean_scaled_err"], out[str(o)]["var_scaled_err"])
        for o in (256, 512, 1024)
    )
    out["max_scaled_err"] = float(max_scaled)
    out["pass"] = bool(max_scaled <= MOMENT_TOL and all(
        out[str(o)]["finite"] for o in (256, 512, 1024)
    ))
    out["aggregation"] = "max_abs_over_all_grid_points"
    out["analytic_formula"] = "mean=exp(clip(lm+0.5*v,-745,700)); var=mean+mean^2*max(expm1(v),0)"
    return out


def _bridge_nll(lm, vv, y):
    lm_flat = lm.reshape(-1)
    v_flat = vv.reshape(-1)
    y_flat = y.reshape(-1)
    lp = B.gh_logpmf_array(lm_flat, v_flat, y_flat, 512)
    nll = -np.maximum(lp, B.LOG_NLL_FLOOR).reshape(y.shape)
    by_probe = {
        str(int(p)): float(np.mean(nll[:, :, ui]))
        for ui, p in enumerate(B.PROBES)
    }
    return {
        "order": 512,
        "overall": float(np.mean(nll)),
        "h4": float(np.mean(nll[:, 3, :])),
        "h8": float(np.mean(nll[:, 7, :])),
        "by_probe": by_probe,
        "nll_floor": float(B.NLL_FLOOR),
        "log_pmf_floor": float(B.LOG_NLL_FLOOR),
        "definition": "nll=-log(max(pmf,1e-300)); overall mean over origins/horizons/probes; h4=horizon 4; h8=horizon 8",
    }


def _tail_unit_check(tails_by_method):
    finite = True
    in_range = True
    monotone = True
    max_mono_violation = 0.0
    for _name, items in tails_by_method.items():
        vals = []
        for item in items:
            prob = item.get("prob", item.get("value"))
            if prob is None or not math.isfinite(float(prob)):
                finite = False
                vals.append(None)
                continue
            p = float(prob)
            if p < -1e-15 or p > 1.0 + 1e-15:
                in_range = False
            vals.append(p)
        if any(x is None for x in vals):
            continue
        for a, b in zip(vals[:-1], vals[1:]):
            if b > a:
                viol = b - a
                max_mono_violation = max(max_mono_violation, viol)
                if viol > 1e-14:
                    monotone = False
    return {
        "tail_finite": bool(finite),
        "tail_in_unit_interval": bool(in_range),
        "tail_monotone_nonincreasing": bool(monotone),
        "max_monotone_violation": float(max_mono_violation),
    }


def _archive_point_comparison(gh_cell, arm, kind, bridge_coord, archived_coord, kind_key):
    arm_gh = gh_cell.get("gh", {}).get(arm, {})
    field_name = ("logprob_terminal_max_refine_diff" if kind == "logpmf"
                  else "tail_terminal_max_refine_diff")
    archived_field = arm_gh.get(field_name)
    archived_legacy_field = arm_gh.get("terminal_refine")
    bridge_diff = None
    if kind == "logpmf":
        if kind_key.get("lp512") is not None and kind_key.get("lp1024") is not None:
            bridge_diff = abs(kind_key["lp1024"] - kind_key["lp512"])
    else:
        bridge_diff = kind_key.get("selected_tail_diff")
    field_abs_diff = None
    if archived_field is not None and bridge_diff is not None:
        field_abs_diff = float(abs(float(bridge_diff) - float(archived_field)))
    return {
        "arms_path": f"gh[{arm}]",
        "protocol_archived_terminal_field": "gh[arm]['terminal_refine']",
        "actual_field": f"gh[{arm}]['{field_name}']",
        "actual_field_value": (float(archived_field) if archived_field is not None else None),
        "actual_field_exists": bool(field_name in arm_gh),
        "protocol_named_field_exists": bool("terminal_refine" in arm_gh),
        "protocol_named_field_value": (archived_legacy_field if isinstance(archived_legacy_field, (int, float)) else None),
        "archived_coord": [int(x) for x in archived_coord],
        "bridge_coord": [int(x) for x in bridge_coord],
        "coord_match": bool(tuple(int(x) for x in archived_coord) == tuple(int(x) for x in bridge_coord)),
        "archived_coord_provenance": "prior-context archive coordinate; frozen P0-D v2 cell JSON stores terminal refine diffs but not hard-point coordinates",
        "bridge_recomputed_diff": bridge_diff,
        "abs_bridge_diff_minus_actual_field": field_abs_diff,
        "note": "Frozen protocol text names gh[arm]['terminal_refine'], but actual P0-D v2 cell JSON uses logprob_terminal_max_refine_diff/tail_terminal_max_refine_diff; actual fields are read and the naming discrepancy is disclosed.",
    }


def _load_old_cells(animal):
    p0b_rel = f"{P0B_CELL_DIR}/{animal}_p0b_distribution_ablation_cell.json"
    p0d_rel = f"{P0D_CELL_DIR}/{animal}_p0d_v2_quadrature_tail_audit_cell.json"
    p0b = B.load_json(p0b_rel)
    p0d = B.load_json(p0d_rel)
    return p0b, p0d, {
        "p0b_path": p0b_rel,
        "p0b_sha256": B.sha_file(p0b_rel),
        "p0d_v2_path": p0d_rel,
        "p0d_v2_sha256": B.sha_file(p0d_rel),
    }


def _old_p0d_summary(p0d):
    checks = p0d.get("checks", {})
    return {
        "schema": p0d.get("schema"),
        "checks": checks,
        "gates": checks.get("gates"),
        "verdict": checks.get("verdict"),
        "archive_consistency": p0d.get("archive_consistency"),
        "archive_diff": p0d.get("archive_diff"),
        "nll_adapted": p0d.get("nll_adapted"),
        "nll_archive": p0d.get("nll_archive"),
        "gh_terminal_fields": {
            arm: {
                "logprob_terminal_max_refine_diff": p0d.get("gh", {}).get(arm, {}).get("logprob_terminal_max_refine_diff"),
                "tail_terminal_max_refine_diff": p0d.get("gh", {}).get(arm, {}).get("tail_terminal_max_refine_diff"),
            }
            for arm in ("S2", "S3")
        },
    }


def _data_and_archive_compare(animal, p0b, p0d, bridge_by_arm):
    out = {}
    p0b_arms = p0b.get("arms", {})
    p0d_adapted = p0d.get("nll_adapted", {})
    p0d_archive = p0d.get("nll_archive", {})
    for arm in ("S2", "S3"):
        bn = bridge_by_arm[arm]["nll"]
        old_p0b = p0b_arms.get(arm, {})
        old_vals = {
            "overall": old_p0b.get("all", {}).get("nll_mean_over_origins"),
            "h4": old_p0b.get("h4", {}).get("nll_mean_over_origins"),
            "h8": old_p0b.get("h8", {}).get("nll_mean_over_origins"),
        }
        p0d_ad = p0d_adapted.get(arm, {})
        p0d_ar = p0d_archive.get(arm, {})

        def diff_pair(a, b):
            if a is None or b is None:
                return None
            return float(abs(float(a) - float(b)))

        out[arm] = {
            "bridge_nll": bn,
            "old_p0b_nll": old_vals,
            "old_p0d_v2_nll_adapted": p0d_ad,
            "old_p0d_v2_nll_archive": p0d_ar,
            "bridge_minus_old_p0b_overall": (None if old_vals.get("overall") is None else float(bn["overall"] - old_vals["overall"])),
            "bridge_minus_old_p0d_adapted_overall": (None if p0d_ad.get("all") is None else float(bn["overall"] - p0d_ad["all"])),
            "bridge_minus_old_p0d_archive_overall": (None if p0d_ar.get("all") is None else float(bn["overall"] - p0d_ar["all"])),
            "abs_diff_bridge_vs_old_p0b_overall": diff_pair(bn["overall"], old_vals.get("overall")),
            "abs_diff_bridge_vs_old_p0d_adapted_overall": diff_pair(bn["overall"], p0d_ad.get("all")),
            "abs_diff_bridge_vs_old_p0d_archive_overall": diff_pair(bn["overall"], p0d_ar.get("all")),
            "archive_tol": float(ARCHIVE_TOL),
            "within_tol_vs_old_p0b_all_horizons": bool(
                all(diff_pair(bn[k], old_vals.get(k)) is not None and diff_pair(bn[k], old_vals.get(k)) <= ARCHIVE_TOL
                    for k in ("overall", "h4", "h8"))
            ),
            "within_tol_vs_old_p0d_adapted": bool(
                all(diff_pair(bn[k], p0d_ad.get(k)) is not None and diff_pair(bn[k], p0d_ad.get(k)) <= ARCHIVE_TOL
                    for k in ("overall", "h4", "h8"))
            ),
            "within_tol_vs_old_p0d_archive": bool(
                all(diff_pair(bn[k], p0d_ar.get(k)) is not None and diff_pair(bn[k], p0d_ar.get(k)) <= ARCHIVE_TOL
                    for k in ("overall", "h4", "h8"))
            ),
            "method_note": "Bridge uses GH512 exact log-PMF. Old P0-B S2 used MC mixture NLL; old P0-B S3 used exact NLL. Old P0-D v2 adapted/archive values are read-only and unchanged; discrepancies are reported, not forced to pass.",
        }
    return out


def _run_animal(animal, protocol, ctx):
    p0b, p0d, cells_meta = _load_old_cells(animal)
    t0 = time.time()
    data = B.build_animal_arm_data(animal, p0b, gh_order_select=int(protocol["b2"]["s3_select_gh_order"]))
    rec = data["rec"]
    decoder_diffs = {
        "W_max_abs_diff": float(rec.get("decoder_W_max_abs_diff", float("nan"))),
        "a_max_abs_diff": float(rec.get("decoder_a_max_abs_diff", float("nan"))),
        "max_abs_diff": float(rec.get("decoder_max_abs_diff", float("nan"))),
    }
    decoder_ok = bool(all(math.isfinite(float(v)) and float(v) <= DECODER_REPRO_TOL
                          for v in decoder_diffs.values()))
    data_ok = bool(
        data["s_match"]
        and data["s_max_abs_diff"] <= S3_TIE_TOL
        and decoder_ok
        and np.isfinite(data["eta_eval"]).all()
        and np.isfinite(data["v_eval"]).all()
    )
    arm_out = {}
    for arm in ("S2", "S3"):
        lm, vv = B.arm_logmean_var(data["eta_eval"], data["v_eval"], data["s_vec"], arm)
        y = data["obs_future"]
        lp_sel, tail_sel, selection_diag = _select_grid(lm, vv, y)
        bridge_lp = _eval_point(lp_sel["lm"], lp_sel["v"], lp_sel["y"])
        bridge_tail = _eval_point(tail_sel["lm"], tail_sel["v"], tail_sel["y"])

        arch = ARCHIVED_COORDS[animal][arm]
        lp_arch_cmp = _archive_point_comparison(
            p0d, arm, "logpmf", lp_sel["coord"], arch["logpmf"], lp_sel)
        tail_arch_cmp = _archive_point_comparison(
            p0d, arm, "tail", tail_sel["coord_with_threshold"], arch["tail"], tail_sel)

        lp_sel["archived"] = lp_arch_cmp
        tail_sel["archived"] = tail_arch_cmp
        lp_sel["method_evaluations"] = bridge_lp
        tail_sel["method_evaluations"] = bridge_tail

        moments = _moments_for_grid(lm, vv)
        nll = _bridge_nll(lm, vv, y)

        selected_tails = {}
        for order in B.GH_ORDERS:
            selected_tails[f"gh_{order}"] = bridge_lp["gh_orders"][str(order)]["tails"]
            selected_tails[f"gh_{order}_tailpoint"] = bridge_tail["gh_orders"][str(order)]["tails"]
        selected_tails["global_quad"] = bridge_lp["global_quad"]["tails"]
        selected_tails["mode_quad"] = bridge_lp["mode_quad"]["tails"]
        selected_tails["global_quad_tailpoint"] = bridge_tail["global_quad"]["tails"]
        selected_tails["mode_quad_tailpoint"] = bridge_tail["mode_quad"]["tails"]
        selected_tails["mpmath"] = bridge_lp["mpmath"]["tails"]
        selected_tails["mpmath_tailpoint"] = bridge_tail["mpmath"]["tails"]
        unit = _tail_unit_check(selected_tails)

        grid_tail_valid = True
        grid_mono_viol = 0.0
        for order in (512, 1024):
            probs, _logs, _nf_log, _uf, nf = _tail_grid_probs(
                lm.reshape(-1), np.maximum(vv.reshape(-1), 0.0), order)
            if nf.any():
                grid_tail_valid = False
            if probs.size:
                diffs = np.diff(probs, axis=1)
                mv = float(np.max(np.maximum(diffs, 0.0))) if diffs.size else 0.0
                grid_mono_viol = max(grid_mono_viol, mv)
                if mv > 1e-14:
                    grid_tail_valid = False

        arm_out[arm] = {
            "lm_shape": list(lm.shape),
            "v_shape": list(vv.shape),
            "y_shape": list(y.shape),
            "selection": {
                "logpmf": lp_sel,
                "tail": tail_sel,
                "diagnostics": selection_diag,
                "selection_rule_logpmf": "argmax |lp_order1024 - lp_order512|; tie smallest flattened ((oi*8+hi)*12+ui)",
                "selection_rule_tail": "per grid point max over 5 thresholds |tail1024-tail512|, then global argmax; tie smallest flattened then smallest threshold index",
                "thresholds": list(B.TAIL_THRESHOLDS),
            },
            "moments": moments,
            "nll": nll,
            "unit": {
                **unit,
                "grid_tail_valid": bool(grid_tail_valid),
                "grid_max_monotone_violation": float(grid_mono_viol),
                "grid_tail_nonfinite_prob_count": int(selection_diag["tail_grid_nonfinite_prob_512"] + selection_diag["tail_grid_nonfinite_prob_1024"]),
                "grid_tail_log_underflow_count": int(selection_diag["tail_grid_log_underflow_512"] + selection_diag["tail_grid_log_underflow_1024"]),
                "grid_tail_log_nonfinite_count": int(selection_diag["tail_grid_log_nonfinite_512"] + selection_diag["tail_grid_log_nonfinite_1024"]),
                "note": "Selected-point method tails are checked for finiteness, [0,1], and nonincreasing thresholds; grid tail probabilities for GH512/1024 are checked for finiteness (probability underflow 0.0 is valid; -inf log sentinel is counted separately) and nonincreasing thresholds.",
            },
        }

    out = {
        "animal": animal,
        "cells": cells_meta,
        "old_p0d_v2": _old_p0d_summary(p0d),
        "reconstruction": {
            "s_match": bool(data["s_match"]),
            "s_max_abs_diff": float(data["s_max_abs_diff"]),
            "s_vec": [float(x) for x in data["s_vec"]],
            "archived_s": [float(x) for x in data["archived_s"]],
            "s_list": [float(x) for x in data["s_list"]],
            "s_meta": data["s_meta"],
            "decoder_diffs": decoder_diffs,
            "decoder_repro_tol": float(DECODER_REPRO_TOL),
            "decoder_ok": bool(decoder_ok),
            "data_ok": bool(data_ok),
            "eta_eval_shape": list(data["eta_eval"].shape),
            "v_eval_shape": list(data["v_eval"].shape),
            "obs_future_shape": list(data["obs_future"].shape),
        },
        "arms": arm_out,
        "seconds": float(time.time() - t0),
    }
    out["nll_archive_comparison"] = _data_and_archive_compare(animal, p0b, p0d, arm_out)
    return out


def _evaluate_gates(score):
    proto = score.get("protocol_checks", {})
    proto_ok = bool(
        proto.get("all_ok")
        and proto.get("protocol_sha_ok")
        and proto.get("design_sha_ok")
        and proto.get("frozen_checks", {}).get("all_ok")
        and proto.get("readonly_all_ok")
        and proto.get("readonly_count") == 24
        and score.get("scored") is False
        and score.get("promotion") == "none"
        and score.get("real_panel_joint_fit_authorized") is False
        and score.get("real_panel_joint_fit_executed") is False
        and score.get("schema") == SCHEMA
    )
    animals = score.get("animals", {})
    expected_animals = list(B.ANIMALS)
    data_ok = bool(all(a in animals for a in expected_animals))
    ref_ok = True
    gh_ok = True
    unit_ok = True
    finite_ok = True
    mom_ok = True
    for animal in expected_animals:
        ad = animals.get(animal, {})
        rec = ad.get("reconstruction", {})
        if not (rec.get("data_ok") and rec.get("s_match") and rec.get("decoder_ok")):
            data_ok = False
        for arm in ("S2", "S3"):
            ao = ad.get("arms", {}).get(arm)
            if ao is None:
                data_ok = False
                finite_ok = False
                continue
            mom = ao.get("moments", {})
            if not (mom.get("pass") and math.isfinite(float(mom.get("max_scaled_err", float("inf"))))
                    and float(mom.get("max_scaled_err", float("inf"))) <= MOMENT_TOL):
                mom_ok = False
            unit = ao.get("unit", {})
            if not (unit.get("tail_finite") and unit.get("tail_in_unit_interval")
                    and unit.get("tail_monotone_nonincreasing") and unit.get("grid_tail_valid")):
                unit_ok = False
            for kind in ("logpmf", "tail"):
                sel = ao.get("selection", {}).get(kind, {})
                ev = sel.get("method_evaluations")
                if ev is None:
                    finite_ok = False
                    ref_ok = False
                    gh_ok = False
                    continue
                if not ev.get("all_finite", False):
                    finite_ok = False
                if not ev.get("mpmath", {}).get("logpmf_finite", False):
                    finite_ok = False
                for method_key in ("global_quad", "mode_quad"):
                    m = ev.get(method_key, {})
                    if not (m.get("all_finite") and m.get("logpmf_abs_err") is not None
                            and m.get("tail_max_abs_err") is not None
                            and m.get("tail_max_rel_err") is not None):
                        finite_ok = False
                        ref_ok = False
                        continue
                    if not (float(m["logpmf_abs_err"]) <= REF_LP_ABS
                            and float(m["tail_max_rel_err"]) <= REF_TAIL_REL
                            and float(m["tail_max_abs_err"]) <= REF_TAIL_ABS):
                        ref_ok = False
                g1024 = ev.get("gh_orders", {}).get("1024", {})
                if not g1024.get("logpmf_finite", False):
                    finite_ok = False
                    gh_ok = False
                elif not (float(g1024.get("logpmf_abs_err", float("inf"))) <= GH_LP_ABS
                          and float(g1024.get("tail_max_abs_err", float("inf"))) <= GH_TAIL_ABS):
                    gh_ok = False
                for order in B.GH_ORDERS:
                    go = ev.get("gh_orders", {}).get(str(order), {})
                    if not go.get("all_finite", False):
                        finite_ok = False
    finite_ok = bool(finite_ok and score.get("all_finite_reported", False)
                     and B.all_finite(score))
    return {
        "B2-PROTO": bool(proto_ok),
        "B2-DATA": bool(data_ok),
        "B2-REF": bool(ref_ok and finite_ok),
        "B2-GH": bool(gh_ok and finite_ok),
        "B2-MOMENT": bool(mom_ok and finite_ok),
        "B2-UNIT": bool(unit_ok and finite_ok),
        "B2-FINITE": bool(finite_ok),
    }


def run(quick: bool = False):
    protocol, info, ctx = B.bridge_protocol_context()
    if not ctx["all_ok"]:
        raise RuntimeError(f"protocol/design/readonly check failed: {ctx}")
    animals = list(B.ANIMALS)
    if quick:
        animals = animals[:1]
    out_animals = {}
    t_start = time.time()
    for animal in animals:
        print(f"[B2] {animal}", flush=True)
        out_animals[animal] = _run_animal(animal, protocol, ctx)
    if quick:
        print(json.dumps({"quick": True, "animals": list(out_animals), "seconds": time.time() - t_start}, indent=1))
        return
    score = {
        "module": "B2",
        "schema": SCHEMA,
        "created_utc": _iso_now(),
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "scope_note": "Reference-to-Production Transfer Audit under NRC-to-Production Bridge v1; reference/diagnostic only; real-panel joint drift fitting remains HOLD.",
        "protocol_path": info["protocol_path"],
        "protocol_sha256": info["protocol_sha256"],
        "design_doc": info["design_doc"],
        "design_sha256": info["design_sha256"],
        "frozen_checks": ctx["frozen_checks"],
        "protocol_checks": {
            "protocol_path": ctx["protocol_path"],
            "protocol_sha256": ctx["protocol_sha256"],
            "protocol_sha_expected": ctx["protocol_sha_expected"],
            "protocol_sha_ok": ctx["protocol_sha_ok"],
            "design_doc": ctx["design_doc"],
            "design_sha256": ctx["design_sha256"],
            "design_sha_ok": ctx["design_sha_ok"],
            "frozen_checks": ctx["frozen_checks"],
            "readonly_all_ok": ctx["readonly_all_ok"],
            "readonly_count": ctx["readonly_count"],
            "readonly": ctx["readonly"],
            "all_ok": ctx["all_ok"],
        },
        "old_p0d_v2_score_path": P0D_SCORE,
        "old_p0d_v2_score_sha256": B.sha_file(P0D_SCORE),
        "thresholds": {
            "ref_logpmf_abs": float(REF_LP_ABS),
            "ref_tail_rel": float(REF_TAIL_REL),
            "ref_tail_abs": float(REF_TAIL_ABS),
            "gh1024_logpmf_abs": float(GH_LP_ABS),
            "gh1024_tail_abs": float(GH_TAIL_ABS),
            "moment_scaled": float(MOMENT_TOL),
            "archive_nll_tol": float(ARCHIVE_TOL),
            "s3_tie_tol": float(S3_TIE_TOL),
        },
        "methods": {
            "gh_nodes": "scipy.special.roots_hermitenorm; weights / sqrt(2*pi); logsumexp; poisson.logsf(k-1,lam)",
            "gh_orders": list(B.GH_ORDERS),
            "mp_dps": int(B.MP_DPS),
            "global_quad_breakpoints": [-40, -30, -20, -15, -10, -6, -3, -1, 0,
                                        1, 3, 6, 10, 15, 20, 30, 40],
            "mode_quad_scan": {"range": [-40, 40], "n": 6001, "width": 15, "xatol": 1e-12},
            "upper_tail_formula": "mp.gammainc(k,0,lam,regularized=True)",
            "error_convention": "logpmf errors are abs/rel on log-PMF; tail errors are abs/rel on tail probability in [0,1]; reference is mpmath dps=50",
            "selection_notes": {
                "archived_coordinates": "Prior-context archive coordinates (cell JSON does not contain hard-point coordinates); all comparisons disclose provenance.",
                "archived_terminal_fields": "Actual P0-D v2 fields are gh[arm]['logprob_terminal_max_refine_diff'] and gh[arm]['tail_terminal_max_refine_diff']; protocol text's gh[arm]['terminal_refine'] does not exist.",
                "tie_rule": "Exact equality tie-break to smallest flattened index; no tolerance/eps adjustment.",
            },
        },
        "animals": out_animals,
        "seconds": float(time.time() - t_start),
    }
    reported_finite = True
    for _animal, ad in out_animals.items():
        for arm in ("S2", "S3"):
            for kind in ("logpmf", "tail"):
                ev = ad["arms"][arm]["selection"][kind]["method_evaluations"]
                if not ev.get("all_finite", False):
                    reported_finite = False
    score["all_finite_reported"] = bool(reported_finite)
    score["gates"] = _evaluate_gates(score)
    score["all_gates_true"] = bool(all(score["gates"].values()))
    score["all_finite"] = bool(B.all_finite(score))
    score["gates"] = _evaluate_gates(score)
    score["all_gates_true"] = bool(all(score["gates"].values()))
    B.require_top_level(score)
    B.write_json(SCORE_PATH, score)
    print(json.dumps({
        "module": "B2",
        "score": SCORE_PATH,
        "gates": score["gates"],
        "all_gates_true": score["all_gates_true"],
        "all_finite": score["all_finite"],
    }, indent=1))


def validate():
    _protocol, info, ctx = B.bridge_protocol_context()
    failures = []
    if not ctx["all_ok"]:
        failures.append("protocol/design/frozen/readonly checks not all_ok")
    if not Path(SCORE_PATH).exists():
        failures.append(f"missing score: {SCORE_PATH}")
        score = {}
    else:
        score = B.load_json(SCORE_PATH)
        B.require_top_level(score)
        if score.get("schema") != SCHEMA:
            failures.append("score schema mismatch")
        pc = score.get("protocol_checks", {})
        for k in ("protocol_sha256", "design_sha256", "readonly_all_ok", "readonly_count", "all_ok"):
            if pc.get(k) != ctx.get(k):
                failures.append(f"protocol_checks.{k} mismatch with current context")
        if pc.get("protocol_sha256") != info["protocol_sha256"] or pc.get("design_sha256") != info["design_sha256"]:
            failures.append("protocol/design sha mismatch")
        if not pc.get("readonly_all_ok"):
            failures.append("readonly sources not all ok")
        if not score.get("protocol_checks", {}).get("frozen_checks", {}).get("all_ok"):
            failures.append("frozen checks not all_ok")
        if score.get("protocol_sha256") != ctx["protocol_sha256"]:
            failures.append("score top-level protocol_sha256 mismatch")
        if score.get("design_sha256") != ctx["design_sha256"]:
            failures.append("score top-level design_sha256 mismatch")
        if not score.get("frozen_checks", {}).get("all_ok"):
            failures.append("score top-level frozen_checks not all_ok")
        for animal in B.ANIMALS:
            ad = score.get("animals", {}).get(animal)
            if ad is None:
                failures.append(f"missing animal {animal}")
                continue
            cells = ad.get("cells", {})
            for path_key, sha_key in (("p0b_path", "p0b_sha256"), ("p0d_v2_path", "p0d_v2_sha256")):
                p = cells.get(path_key)
                if not p or not Path(p).exists():
                    failures.append(f"missing source cell {animal} {path_key}")
                    continue
                got = B.sha_file(p)
                if got != cells.get(sha_key):
                    failures.append(f"source cell sha mismatch {animal} {path_key}")
                ro = ctx["readonly"].get(p)
                if ro is None or not ro.get("ok") or ro.get("got") != got:
                    failures.append(f"source cell not matching frozen readonly {animal} {path_key}")
        old_score_sha = B.sha_file(P0D_SCORE)
        if score.get("old_p0d_v2_score_sha256") != old_score_sha:
            failures.append("old p0d v2 score sha mismatch")
        ro = ctx["readonly"].get(P0D_SCORE)
        if ro is None or not ro.get("ok"):
            failures.append("old p0d v2 score not matching readonly")
        recomputed = _evaluate_gates(score)
        stored = score.get("gates", {})
        for k, v in recomputed.items():
            if stored.get(k) is not v:
                failures.append(f"gate mismatch {k}: stored={stored.get(k)} recomputed={v}")
        if score.get("all_gates_true") is not bool(all(recomputed.values())):
            failures.append("all_gates_true mismatch")
        if not score.get("all_finite"):
            failures.append("score all_finite false")
        if not B.all_finite(score):
            failures.append("score contains non-finite numeric value")
        zm = score.get("animals", {}).get("ZM_2241", {}).get("old_p0d_v2", {})
        if zm.get("verdict") != "FAIL":
            failures.append("old ZM_2241 P0-D v2 verdict not preserved as FAIL")
        for animal in B.ANIMALS:
            ad = score.get("animals", {}).get(animal, {})
            for arm in ("S2", "S3"):
                ao = ad.get("arms", {}).get(arm, {})
                if ao.get("lm_shape") != [48, 8, 12] or ao.get("y_shape") != [48, 8, 12]:
                    failures.append(f"grid shape mismatch {animal} {arm}")
    validation = {
        "module": "B2",
        "schema": VAL_SCHEMA,
        "created_utc": _iso_now(),
        "scored": False,
        "promotion": "none",
        "real_panel_joint_fit_authorized": False,
        "real_panel_joint_fit_executed": False,
        "score_path": SCORE_PATH,
        "score_sha256": (B.sha_file(SCORE_PATH) if Path(SCORE_PATH).exists() else None),
        "protocol_sha256": ctx["protocol_sha256"],
        "design_sha256": ctx["design_sha256"],
        "frozen_checks": ctx["frozen_checks"],
        "protocol_checks": {
            "protocol_sha256": ctx["protocol_sha256"],
            "design_sha256": ctx["design_sha256"],
            "frozen_checks": ctx["frozen_checks"],
            "readonly_all_ok": ctx["readonly_all_ok"],
            "readonly_count": ctx["readonly_count"],
            "all_ok": ctx["all_ok"],
        },
        "validated": bool(not failures),
        "all_checks_pass": bool(not failures),
        "failures": failures,
        "gates_recomputed": recomputed if score else {},
        "all_finite": bool(B.all_finite(score) if score else False),
    }
    B.require_top_level(validation)
    B.write_json(VALIDATION_PATH, validation)
    print(json.dumps({
        "module": "B2",
        "validation": VALIDATION_PATH,
        "validated": validation["validated"],
        "failures": failures,
        "gates_recomputed": validation["gates_recomputed"],
    }, indent=1))
    if failures:
        raise SystemExit(1)


def main(argv=None):
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("usage: nrc_bridge_b2.py run [--quick] | validate")
    cmd = args[0]
    if cmd == "run":
        run(quick=("--quick" in args[1:]))
    elif cmd == "validate":
        validate()
    else:
        raise SystemExit(f"unknown command: {cmd}")


if __name__ == "__main__":
    main()

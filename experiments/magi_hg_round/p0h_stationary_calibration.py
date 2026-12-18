"""P0-H: Stationary mean/variance calibration ablation H0-H4 (new files only)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

from experiments.magi_hg_round import p0defg_common as C
from experiments.magi_hg_round import p0e_emission_ablation as E
from experiments.magi_hg_round import p0hij_common as H

SCHEMA_CELL = "magi_hg.p0h.cell.v1"
SCHEMA_SCORE = "magi_hg.p0h.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0h.validation.v1"
CELL_DIR = "results/magi_hg/p0h_stationary_calibration_cells"
SCORE_PATH = "results/magi_hg/p0h_stationary_calibration_score.json"
VALIDATION_PATH = "results/magi_hg/p0h_stationary_calibration_validation.json"
ARMS = ("H0", "H1", "H2", "H3", "H4")
ARM_SPEC = {
    "H0": {"model": "E1", "mean_cal": False, "var_cal": False},
    "H1": {"model": "E1", "mean_cal": True, "var_cal": False},
    "H2": {"model": "E1", "mean_cal": True, "var_cal": True},
    "H3": {"model": "E3", "mean_cal": True, "var_cal": False},
    "H4": {"model": "E3", "mean_cal": True, "var_cal": True},
}
EXTRA_ARMS = ("E3_frozen",)


def _cell_path(animal: str) -> str:
    return f"{CELL_DIR}/{animal}_p0h_stationary_calibration_cell.json"


def _p0e_cell_path(animal: str) -> str:
    return f"results/magi_hg/p0e_emission_ablation_cells/{animal}_p0e_emission_ablation_cell.json"


def _p0e_params_and_baseline(animal: str) -> tuple[dict, dict, dict]:
    path = _p0e_cell_path(animal)
    cell = H.load_json(path)
    sha = H.sha_file(path)
    params = {}
    for m in ("E1", "E3"):
        raw = cell["fit"]["models"][m]["params"]
        params[m] = H.params_np(raw)
    baseline = {
        "path": path, "sha256": sha,
        "E1_params": params["E1"], "E3_params": params["E3"],
        "E1_scope_all": copy.deepcopy(cell["predictive"]["models"]["E1"]["scopes"]["all"]),
        "E1_free_metrics": copy.deepcopy(cell["predictive"]["free_generation"]["E1"]["metrics"]),
        "E3_scope_all": copy.deepcopy(cell["predictive"]["models"]["E3"]["scopes"]["all"]),
        "E3_free_metrics": copy.deepcopy(cell["predictive"]["free_generation"]["E3"]["metrics"]),
        "p0e_all_finite": bool(cell.get("all_finite", False)),
    }
    return params, baseline, cell


def _param_copy(p: dict) -> dict:
    return H.params_np(p)


def _param_max_diff(a: dict, b: dict) -> float:
    diffs = []
    for k in ("A", "Q", "V0", "C", "b", "mu0", "r"):
        if k in a and k in b:
            diffs.append(float(np.max(np.abs(np.asarray(a[k], dtype=np.float64) - np.asarray(b[k], dtype=np.float64)))))
    return float(max(diffs)) if diffs else 0.0


def _compute_variance_metrics(pred: dict) -> dict:
    sc_all = pred["scopes"]["all"]
    by = pred["by_probe"]
    emp_vars = np.array([float(by[str(p)]["emp_var_all"]) for p in H.PROBES], dtype=np.float64)
    cond_abs_p = np.array([float(by[str(p)]["cond_var_abs_err_all"]) for p in H.PROBES], dtype=np.float64)
    cond_rel_old_p = np.array([float(by[str(p)]["cond_var_rel_err_all"]) for p in H.PROBES], dtype=np.float64)
    mean_emp_var = float(np.mean(emp_vars))
    nmae = float(float(sc_all["cond_var_abs_err"]) / max(mean_emp_var, 1.0))
    denom = np.maximum(emp_vars, max(0.05 * mean_emp_var, 0.05))
    rel_floor = float(np.mean(cond_abs_p / denom))
    return {
        "cond_var_abs_err_all_scope": float(sc_all["cond_var_abs_err"]),
        "cond_var_rel_err_all_scope_old": float(sc_all["cond_var_rel_err"]),
        "cond_var_nmae": nmae,
        "cond_var_rel_floor": rel_floor,
        "cond_var_rel_floor_by_probe": (cond_abs_p / denom),
        "cond_var_rel_err_by_probe_old": cond_rel_old_p,
        "emp_var_by_probe": emp_vars,
        "emp_var_mean": mean_emp_var,
        "rel_floor_denom_by_probe": denom,
    }


def _stationary_compare(params: dict, model: str, ybar: np.ndarray, vbar: np.ndarray) -> dict:
    mom = H.stationary_moments(params, model, H.DT)
    mean_rel = np.abs(mom["mean"] - ybar) / np.maximum(np.abs(ybar), 1e-12)
    var_rel = np.abs(mom["var"] - vbar) / np.maximum(np.abs(vbar), 1e-12)
    return {
        "mean": mom["mean"], "var": mom["var"], "fano": mom["fano"],
        "v_latent_proj": mom["v_latent_proj"], "Pinf_trace": mom["Pinf_trace"],
        "mean_rel_err": mean_rel, "var_rel_err": var_rel,
        "mean_rel_err_mean": float(np.mean(mean_rel)), "mean_rel_err_max": float(np.max(mean_rel)),
        "var_rel_err_mean": float(np.mean(var_rel)), "var_rel_err_max": float(np.max(var_rel)),
        "mean_abs_err_mean": float(np.mean(np.abs(mom["mean"] - ybar))),
        "var_abs_err_mean": float(np.mean(np.abs(mom["var"] - vbar))),
        "fano_mean": float(np.mean(mom["fano"])),
        "target_mean": ybar, "target_var": vbar,
    }



def _eval_arm_full(arm: str, base_params: dict, model: str, animal: str,
                   Yprobes: np.ndarray, Yfit_mean: np.ndarray, Yfit_var: np.ndarray,
                   obs_future: np.ndarray, pit_u: np.ndarray, eval_full: np.ndarray) -> dict:
    """Evaluate one arm including free generation with the animal-specific P0-E seed."""
    spec = ARM_SPEC[arm]
    params = _param_copy(base_params)
    cal_info = {
        "applied": bool(spec["mean_cal"] or spec["var_cal"]),
        "mean_cal": bool(spec["mean_cal"]),
        "var_cal": bool(spec["var_cal"]),
        "uses_eval": False,
        "target_mean": Yfit_mean, "target_var": Yfit_var,
    }
    if spec["mean_cal"] and not spec["var_cal"]:
        cal = H.calibrate_mean(params, model, H.DT, Yfit_mean,
                               order=H.GH_ORDER, lmax=H.LMAX)
        params = cal["params"]
        cal_info.update({
            "kind": "mean_only",
            "b_new": cal["b_new"],
            "achieved_mean": cal["achieved_mean"],
            "mean_rel_err": cal["mean_rel_err"],
            "feasible": cal["feasible"],
            "calibrated_ok": cal["calibrated_ok"],
            "reasons": cal["reasons"],
            "v_latent_proj": cal["v0"],
        })
        cal_pass = bool(np.all(cal["feasible"]) and np.max(cal["mean_rel_err"]) <= 1e-6)
    elif spec["mean_cal"] and spec["var_cal"]:
        cal = H.calibrate_mean_var(params, model, H.DT, Yfit_mean, Yfit_var,
                                   order=H.GH_ORDER, lmax=H.LMAX,
                                   s_log_bounds=(math.log(1e-4), math.log(1e2)),
                                   n_grid=81, root_tol=1e-10,
                                   b_bounds=(-60.0, 60.0), mean_rel_tol=1e-6)
        params = cal["params"]
        feas = np.asarray(cal["feasible"], dtype=bool)
        cal_info.update({
            "kind": "mean_var",
            "s": cal["s"], "b_new": cal["b_new"],
            "achieved_mean": cal["achieved_mean"], "achieved_var": cal["achieved_var"],
            "mean_rel_err": cal["mean_rel_err"], "var_rel_err": cal["var_rel_err"],
            "var_abs_err": cal["var_abs_err"],
            "feasible": feas, "raw_feasible": cal["raw_feasible"],
            "feasible_fraction": float(np.mean(feas)),
            "reasons": cal["reasons"], "per_probe": cal["per_probe"],
            "v0": cal["v0"],
        })
        cal_pass = bool(np.mean(feas) >= 0.75
                        and (not np.any(feas) or np.max(cal["mean_rel_err"][feas]) <= 1e-6)
                        and (not np.any(feas) or np.max(cal["var_rel_err"][feas]) <= 1e-5))
    else:
        cal_info["kind"] = "none"
        cal_pass = True
    t0 = time.time()
    ms, Ps, finfo = E._filter_laplace_general(
        Yprobes, params, model, H.DT, n_steps=int(max(H.ORIGINS)),
        lmax=H.LMAX, max_newton=25, tol=1e-8)
    finfo["seconds"] = float(time.time() - t0)
    C.require(finfo["finite"], f"non-finite filter {arm} {model}")
    eta_pred, v_pred = E._forecast_general(ms, Ps, params, model)
    r_vec = np.asarray(params["r"], dtype=np.float64) if model == "E3" else None
    pred = E._mixture_predictive(eta_pred, v_pred, obs_future, model, H.DT, H.LMAX, r_vec, pit_u)
    qmet = E._quantile_metrics(eta_pred, v_pred, obs_future, model, H.DT, H.LMAX, r_vec)
    for sc in ("h4", "h8", "all"):
        pred["scopes"][sc].update(qmet["scopes"][sc])
    for ui, probe in enumerate(H.PROBES):
        pred["by_probe"][str(probe)].update(qmet["by_probe"][str(probe)])
    gen, ginfo = E._simulate_free_counts(params, model, animal)
    fmet_full = E._free_generation_metrics(gen, eval_full)
    fmet = {k: v for k, v in fmet_full.items() if not k.startswith("_")}
    free_rec = {
        "method": {
            "draws": E.FREE_DRAWS, "steps": E.FREE_STEPS,
            "seed_prefix": E.FREE_PREFIX, "seed_rule": ginfo["seed_rule"],
            "initial_state": ginfo["initial_state"],
            "max_lambda": ginfo["max_lambda"],
            "lambda_clip_count": ginfo["lambda_clip_count"],
        },
        "metrics": fmet,
        "scopes": {"h4": None, "h8": None, "all": E._free_scope_metrics(fmet_full)},
    }
    var_metrics = _compute_variance_metrics(pred)
    mom_fit = _stationary_compare(params, model, Yfit_mean, Yfit_var)
    eval_mean = np.mean(eval_full, axis=0)
    eval_var = np.var(eval_full, axis=0, ddof=0)
    mom_eval = _stationary_compare(params, model, eval_mean, eval_var)
    return {
        "model": model, "link": C.model_link_family(model)[0],
        "family": C.model_link_family(model)[1],
        "params": H.json_native(params),
        "calibration": cal_info,
        "calibration_pass": bool(cal_pass),
        "stationary_fit": mom_fit,
        "stationary_eval": mom_eval,
        "filter": finfo,
        "predictive": {
            "model": model,
            "link": C.model_link_family(model)[0],
            "family": C.model_link_family(model)[1],
            "r": [float(x) for x in params["r"]] if "r" in params else None,
            "filter": finfo,
            "scopes": pred["scopes"],
            "by_probe": pred["by_probe"],
            "tails": pred["tails"],
            "pit": pred["pit"],
            "empirical": H.json_native({
                "emp_mean": pred["empirical"]["emp_mean"],
                "emp_var": pred["empirical"]["emp_var"],
                "emp_fano": pred["empirical"]["emp_fano"],
            }),
        },
        "free_generation": free_rec,
        "variance_metrics": var_metrics,
    }


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "P0-H stationary calibration ablation; same 6 animals/different endpoints not independent replication; "
            "no promotion; scored=false; calibration uses training bins 0..439 only"
        ),
    }


def _run_animal(animal: str) -> dict:
    t_all = time.time()
    proto = H.require_protocol()
    proto_info = H.sha_check_protocol(proto)
    prep = H.fit_slice_prep(animal)
    Yprobes = prep["Yprobes"]
    eval_full = Yprobes[H.FIT_BINS:]
    Yfit = prep["Yfit"]
    Yfit_mean = prep["Yfit_mean"]
    Yfit_var = prep["Yfit_var"]
    # Sanity: recompute from train slice (causality check).
    Yfit_mean_re = np.mean(Yprobes[:H.FIT_BINS], axis=0)
    Yfit_var_re = np.var(Yprobes[:H.FIT_BINS], axis=0, ddof=0)
    train_slice_ok = bool(
        Yfit.shape == (H.FIT_BINS, len(H.PROBES))
        and np.array_equal(Yfit, Yprobes[:H.FIT_BINS])
        and np.max(np.abs(Yfit_mean - Yfit_mean_re)) <= 1e-12
        and np.max(np.abs(Yfit_var - Yfit_var_re)) <= 1e-12
    )
    obs_future = np.stack([Yprobes[int(r0):int(r0) + H.HORIZON, :] for r0 in H.ORIGINS], axis=0)
    pit_u = E._pit_uniforms(animal)
    params_base, baseline, p0e_cell = _p0e_params_and_baseline(animal)
    records = {}
    for arm in (*ARMS, *EXTRA_ARMS):
        spec = ARM_SPEC[arm] if arm in ARM_SPEC else {"model": "E3", "mean_cal": False, "var_cal": False}
        model = spec["model"]
        base = baseline["E3_params"] if model == "E3" else baseline["E1_params"]
        if arm in ARM_SPEC:
            rec = _eval_arm_full(arm, base, model, animal, Yprobes, Yfit_mean, Yfit_var,
                                 obs_future, pit_u, eval_full)
        else:
            rec = _eval_frozen_e3(animal, base, Yprobes, Yfit_mean, Yfit_var,
                                  obs_future, pit_u, eval_full)
        records[arm] = rec
    # H0 reproduction against frozen P0-E cell.
    h0 = records["H0"]
    h0_params = H.params_np(h0["params"])
    param_diff = _param_max_diff(h0_params, baseline["E1_params"])
    keys_cmp = ("nll", "tail_mae", "cond_var_abs_err", "pit_mean", "pit_var")
    metric_diffs = {}
    for k in keys_cmp:
        metric_diffs[k] = abs(float(h0["predictive"]["scopes"]["all"][k]) - float(baseline["E1_scope_all"][k]))
    free_keys = ("free_mean_rel_err", "free_fano_abs_err", "free_lag1_abs_err")
    free_diffs = {}
    for k in free_keys:
        free_diffs[k] = abs(float(h0["free_generation"]["metrics"][k]) - float(baseline["E1_free_metrics"][k]))
    repro_max = max([param_diff, *metric_diffs.values(), *free_diffs.values()])
    repro = {
        "p0e_cell_path": baseline["path"], "p0e_cell_sha256": baseline["sha256"],
        "param_max_abs_diff": param_diff,
        "scope_all_abs_diff": metric_diffs,
        "free_metric_abs_diff": free_diffs,
        "max_abs_diff": float(repro_max),
        "pass": bool(param_diff <= 1e-12 and max(metric_diffs.values()) <= 1e-8
                     and max(free_diffs.values()) <= 1e-8),
    }
    # H0/E3_frozen calibration not applied; ensure their params exactly equal frozen base.
    e3_diff = _param_max_diff(H.params_np(records["E3_frozen"]["params"]), baseline["E3_params"])
    # Calibration/train-only checks across arms.
    cal_checks = {}
    for arm in ARMS:
        rec = records[arm]
        cal = rec["calibration"]
        cal_checks[arm] = {
            "pass": bool(rec["calibration_pass"]),
            "uses_eval": bool(cal.get("uses_eval", False)),
            "target_mean_is_fit_mean": bool(np.allclose(cal["target_mean"], Yfit_mean_re, atol=1e-12, rtol=0)),
            "target_var_is_fit_var": bool(np.allclose(cal["target_var"], Yfit_var_re, atol=1e-12, rtol=0)),
            "mean_cal_max_rel_err": float(np.max(cal["mean_rel_err"])) if "mean_rel_err" in cal else 0.0,
            "var_cal_max_rel_err_feasible": (
                float(np.max(cal["var_rel_err"][np.asarray(cal["feasible"], dtype=bool)]))
                if "var_rel_err" in cal and np.any(cal["feasible"]) else 0.0),
            "feasible_fraction": float(cal.get("feasible_fraction", 1.0)),
        }
    cal_all = bool(all(v["pass"] and not v["uses_eval"] and v["target_mean_is_fit_mean"]
                       and v["target_var_is_fit_var"] for v in cal_checks.values()))
    cal_targets_ok = bool(all((not v["uses_eval"]) and v["target_mean_is_fit_mean"]
                              and v["target_var_is_fit_var"] for v in cal_checks.values()))
    causal_ok = bool(train_slice_ok and cal_targets_ok and e3_diff <= 1e-12
                     and all(records[a]["filter"]["finite"] for a in records)
                     and not records["H0"]["calibration"]["applied"]
                     and not records["E3_frozen"]["calibration"]["applied"])
    # Assemble cleaned records (remove duplicate predictive/filter top-level copies smaller)
    for arm, rec in records.items():
        rec["predictive"].pop("filter", None)
    all_finite = H.all_finite({
        "records": records, "repro": repro, "cal_checks": cal_checks,
    })
    checks = {
        "protocol_ok": bool(proto_info["ok"]),
        "data_checks_ok": bool(train_slice_ok and Yprobes.shape == (H.TOTAL_BINS, len(H.PROBES))
                               and np.isfinite(Yprobes).all()),
        "train_only": bool(train_slice_ok),
        "calibration_ok": bool(cal_all),
        "causal_ok": bool(causal_ok),
        "h0_repro_ok": bool(repro["pass"]),
        "e3_frozen_param_diff": float(e3_diff),
        "all_arms_filter_finite": bool(all(records[a]["filter"]["finite"] for a in records)),
        "all_finite": bool(all_finite),
    }
    doc = _base_doc(SCHEMA_CELL)
    doc.update({
        "animal": animal,
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "protocol_checks": proto_info["checks"],
        "design_doc_sha256": proto_info["design_sha256"],
        "p1_data": {
            "animal": animal,
            "Y_shape": list(prep["Yfull"].shape),
            "probe_shape": list(Yprobes.shape),
            "fit_slice_sha256": _sha_bytes(np.ascontiguousarray(Yfit.astype("<f8")).tobytes()),
        },
        "data_checks": {
            "train_slice_is_first_440": bool(train_slice_ok),
            "probe_count": len(H.PROBES),
            "fit_bins": H.FIT_BINS,
            "eval_bins": H.EVAL_BINS,
            "fit_mean": Yfit_mean,
            "fit_var": Yfit_var,
            "eval_mean": np.mean(eval_full, axis=0),
            "eval_var": np.var(eval_full, axis=0, ddof=0),
            "Yprobes_sha256": _sha_bytes(np.ascontiguousarray(Yprobes.astype("<f8")).tobytes()),
            "Yfit_sha256": _sha_bytes(np.ascontiguousarray(Yfit.astype("<f8")).tobytes()),
        },
        "p0e_baseline": {
            "path": baseline["path"], "sha256": baseline["sha256"],
            "p0e_all_finite": baseline["p0e_all_finite"],
            "e3_frozen_param_max_abs_diff": float(e3_diff),
        },
        "repro_h0": repro,
        "calibration_checks": cal_checks,
        "arms": records,
        "checks": checks,
        "all_finite": bool(all_finite),
        "seconds": float(time.time() - t_all),
    })
    doc["p1_data"]["fit_slice_sha256"] = doc["data_checks"]["Yfit_sha256"]
    C.require(doc["all_finite"], f"P0-H non-finite cell: {animal}")
    return doc


def _sha_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def _eval_frozen_e3(animal: str, base: dict, Yprobes: np.ndarray, Yfit_mean: np.ndarray,
                    Yfit_var: np.ndarray, obs_future: np.ndarray, pit_u: np.ndarray,
                    eval_full: np.ndarray) -> dict:
    """Frozen E3 baseline (no calibration), same code path as arms but no calibration."""
    # Reuse _eval_arm_full logic with an internal non-calibrating spec.
    model = "E3"
    params = _param_copy(base)
    cal_info = {
        "applied": False, "mean_cal": False, "var_cal": False, "uses_eval": False,
        "kind": "none", "target_mean": Yfit_mean, "target_var": Yfit_var,
    }
    t0 = time.time()
    ms, Ps, finfo = E._filter_laplace_general(
        Yprobes, params, model, H.DT, n_steps=int(max(H.ORIGINS)),
        lmax=H.LMAX, max_newton=25, tol=1e-8)
    finfo["seconds"] = float(time.time() - t0)
    C.require(finfo["finite"], "non-finite filter E3_frozen")
    eta_pred, v_pred = E._forecast_general(ms, Ps, params, model)
    r_vec = np.asarray(params["r"], dtype=np.float64)
    pred = E._mixture_predictive(eta_pred, v_pred, obs_future, model, H.DT, H.LMAX, r_vec, pit_u)
    qmet = E._quantile_metrics(eta_pred, v_pred, obs_future, model, H.DT, H.LMAX, r_vec)
    for sc in ("h4", "h8", "all"):
        pred["scopes"][sc].update(qmet["scopes"][sc])
    for ui, probe in enumerate(H.PROBES):
        pred["by_probe"][str(probe)].update(qmet["by_probe"][str(probe)])
    gen, ginfo = E._simulate_free_counts(params, model, animal)
    fmet_full = E._free_generation_metrics(gen, eval_full)
    fmet = {k: v for k, v in fmet_full.items() if not k.startswith("_")}
    free_rec = {
        "method": {
            "draws": E.FREE_DRAWS, "steps": E.FREE_STEPS,
            "seed_prefix": E.FREE_PREFIX, "seed_rule": ginfo["seed_rule"],
            "initial_state": ginfo["initial_state"],
            "max_lambda": ginfo["max_lambda"],
            "lambda_clip_count": ginfo["lambda_clip_count"],
        },
        "metrics": fmet,
        "scopes": {"h4": None, "h8": None, "all": E._free_scope_metrics(fmet_full)},
    }
    var_metrics = _compute_variance_metrics(pred)
    mom_fit = _stationary_compare(params, model, Yfit_mean, Yfit_var)
    mom_eval = _stationary_compare(params, model, np.mean(eval_full, axis=0),
                                   np.var(eval_full, axis=0, ddof=0))
    return {
        "model": model, "link": C.model_link_family(model)[0],
        "family": C.model_link_family(model)[1],
        "params": H.json_native(params),
        "calibration": cal_info,
        "calibration_pass": True,
        "stationary_fit": mom_fit,
        "stationary_eval": mom_eval,
        "filter": finfo,
        "predictive": {
            "model": model,
            "link": C.model_link_family(model)[0],
            "family": C.model_link_family(model)[1],
            "r": [float(x) for x in params["r"]],
            "scopes": pred["scopes"],
            "by_probe": pred["by_probe"],
            "tails": pred["tails"],
            "pit": pred["pit"],
            "empirical": H.json_native({
                "emp_mean": pred["empirical"]["emp_mean"],
                "emp_var": pred["empirical"]["emp_var"],
                "emp_fano": pred["empirical"]["emp_fano"],
            }),
        },
        "free_generation": free_rec,
        "variance_metrics": var_metrics,
    }


def cmd_cell(animal: str) -> dict:
    doc = _run_animal(animal)
    H.write_json(_cell_path(animal), doc)
    print(json.dumps({"animal": animal, "path": _cell_path(animal), "seconds": doc["seconds"],
                      "checks": doc["checks"], "all_finite": doc["all_finite"]}, indent=1))
    return doc


def _median(xs) -> float:
    arr = np.asarray([v for v in xs if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(np.median(arr)) if arr.size else float("nan")


def _arm_summary(records: dict) -> dict:
    arms = (*ARMS, *EXTRA_ARMS)
    out = {}
    for arm in arms:
        rows = [records[a][arm] for a in H.ANIMALS]
        scopes = [r["predictive"]["scopes"]["all"] for r in rows]
        fmet = [r["free_generation"]["metrics"] for r in rows]
        vm = [r["variance_metrics"] for r in rows]
        sf = [r["stationary_fit"] for r in rows]
        se = [r["stationary_eval"] for r in rows]
        cal = [r["calibration"] for r in rows]
        out[arm] = {
            "model": rows[0]["model"],
            "n_animals": len(rows),
            "nll_median": _median([s["nll"] for s in scopes]),
            "tail_mae_median": _median([s["tail_mae"] for s in scopes]),
            "tail_max_abs_median": _median([s["tail_max_abs"] for s in scopes]),
            "cond_var_abs_err_median": _median([s["cond_var_abs_err"] for s in scopes]),
            "cond_var_rel_err_median_old": _median([s["cond_var_rel_err"] for s in scopes]),
            "cond_var_nmae_median": _median([v["cond_var_nmae"] for v in vm]),
            "cond_var_rel_floor_median": _median([v["cond_var_rel_floor"] for v in vm]),
            "free_mean_rel_err_median": _median([f["free_mean_rel_err"] for f in fmet]),
            "free_fano_abs_err_median": _median([f["free_fano_abs_err"] for f in fmet]),
            "free_lag1_abs_err_median": _median([f["free_lag1_abs_err"] for f in fmet]),
            "free_cov_rel_frob_median": _median([f["free_cov_rel_frob"] for f in fmet]),
            "free_corr_rel_frob_median": _median([f["free_corr_rel_frob"] for f in fmet]),
            "pit_mean_median": _median([s["pit_mean"] for s in scopes]),
            "pit_var_median": _median([s["pit_var"] for s in scopes]),
            "stationary_fit_mean_rel_err_median": _median([x["mean_rel_err_mean"] for x in sf]),
            "stationary_fit_var_rel_err_median": _median([x["var_rel_err_mean"] for x in sf]),
            "stationary_eval_mean_rel_err_median": _median([x["mean_rel_err_mean"] for x in se]),
            "stationary_eval_var_rel_err_median": _median([x["var_rel_err_mean"] for x in se]),
            "calibration_feasible_fraction_median": _median([c.get("feasible_fraction", 1.0) for c in cal]),
            "per_animal": {
                a: {
                    "nll": records[a][arm]["predictive"]["scopes"]["all"]["nll"],
                    "tail_mae": records[a][arm]["predictive"]["scopes"]["all"]["tail_mae"],
                    "tail_max_abs": records[a][arm]["predictive"]["scopes"]["all"]["tail_max_abs"],
                    "cond_var_abs_err": records[a][arm]["predictive"]["scopes"]["all"]["cond_var_abs_err"],
                    "cond_var_nmae": records[a][arm]["variance_metrics"]["cond_var_nmae"],
                    "cond_var_rel_floor": records[a][arm]["variance_metrics"]["cond_var_rel_floor"],
                    "cond_var_rel_err_old": records[a][arm]["predictive"]["scopes"]["all"]["cond_var_rel_err"],
                    "free_mean_rel_err": records[a][arm]["free_generation"]["metrics"]["free_mean_rel_err"],
                    "free_fano_abs_err": records[a][arm]["free_generation"]["metrics"]["free_fano_abs_err"],
                    "free_lag1_abs_err": records[a][arm]["free_generation"]["metrics"]["free_lag1_abs_err"],
                    "pit_mean": records[a][arm]["predictive"]["scopes"]["all"]["pit_mean"],
                    "pit_var": records[a][arm]["predictive"]["scopes"]["all"]["pit_var"],
                    "stationary_fit_mean_rel_err": records[a][arm]["stationary_fit"]["mean_rel_err_mean"],
                    "stationary_fit_var_rel_err": records[a][arm]["stationary_fit"]["var_rel_err_mean"],
                    "stationary_eval_mean_rel_err": records[a][arm]["stationary_eval"]["mean_rel_err_mean"],
                    "stationary_eval_var_rel_err": records[a][arm]["stationary_eval"]["var_rel_err_mean"],
                }
                for a in H.ANIMALS
            },
        }
    return out


def cmd_aggregate() -> dict:
    proto = H.require_protocol()
    proto_info = H.sha_check_protocol(proto)
    cells = {}
    for animal in H.ANIMALS:
        p = _cell_path(animal)
        if not (H.ROOT / p).is_file():
            raise RuntimeError(f"missing cell {p}")
        cells[animal] = H.load_json(p)
    records = {a: cells[a]["arms"] for a in H.ANIMALS}
    summary = _arm_summary(records)
    gates = {}
    gates["H-PROTO"] = bool(proto_info["ok"] and all(c["checks"]["protocol_ok"] for c in cells.values()))
    gates["H-DATA"] = bool(all(c["checks"]["data_checks_ok"] for c in cells.values()))
    gates["H-REPRO"] = bool(all(c["repro_h0"]["pass"] for c in cells.values()))
    gates["H-CAL"] = bool(all(c["checks"]["calibration_ok"] for c in cells.values()))
    gates["H-CAUSAL"] = bool(all(c["checks"]["causal_ok"] and c["checks"]["train_only"] for c in cells.values()))
    gates["H-FINITE"] = bool(all(c["all_finite"] and c["checks"]["all_finite"] for c in cells.values()))
    var_gate = {}
    for base_name, arms in (("E1", ("H1", "H2")), ("E3", ("H3", "H4"))):
        arm_ok = {}
        for arm in arms:
            med_nmae = summary[arm]["cond_var_nmae_median"]
            med_fano = summary[arm]["free_fano_abs_err_median"]
            arm_ok[arm] = bool(med_nmae <= 0.25 and med_fano <= 0.50)
        var_gate[base_name] = {
            "arms": arm_ok,
            "any_ok": bool(any(arm_ok.values())),
        }
    gates["H-VAR-ABS"] = bool(all(v["any_ok"] for v in var_gate.values()))
    verdict = "PASS" if all(gates.values()) else "FAIL"
    doc = _base_doc(SCHEMA_SCORE)
    doc.update({
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_doc_sha256": proto_info["design_sha256"],
        "animals": list(H.ANIMALS),
        "cell_paths": {a: _cell_path(a) for a in H.ANIMALS},
        "cell_sha256": {a: H.sha_file(_cell_path(a)) for a in H.ANIMALS},
        "gates": gates,
        "variance_absolute_gate": var_gate,
        "verdict": verdict,
        "arm_summary": summary,
        "h0_repro": {
            a: {
                "max_abs_diff": cells[a]["repro_h0"]["max_abs_diff"],
                "pass": cells[a]["repro_h0"]["pass"],
            } for a in H.ANIMALS
        },
        "calibration_checks": {a: cells[a]["calibration_checks"] for a in H.ANIMALS},
        "all_finite": bool(H.all_finite(summary) and all(c["all_finite"] for c in cells.values())),
    })
    H.write_json(SCORE_PATH, doc)
    print(json.dumps({"path": SCORE_PATH, "verdict": verdict, "gates": gates,
                      "variance_absolute_gate": var_gate,
                      "arm_medians": {a: {k: summary[a][k] for k in (
                          "nll_median", "tail_mae_median", "cond_var_abs_err_median",
                          "cond_var_nmae_median", "cond_var_rel_floor_median",
                          "free_mean_rel_err_median", "free_fano_abs_err_median",
                          "stationary_fit_mean_rel_err_median",
                          "stationary_fit_var_rel_err_median")}
                          for a in summary}}, indent=1))
    return doc


def _validate_from_doc(score: dict) -> dict:
    proto_info = H.sha_check_protocol()
    checks = {}
    checks["protocol"] = bool(proto_info["ok"] and score.get("protocol_sha256") == proto_info["protocol_sha256"])
    checks["scored_false"] = score.get("scored") is False
    checks["promotion_none"] = score.get("promotion") == "none"
    cells = {}
    for a in H.ANIMALS:
        p = score["cell_paths"][a]
        if not (H.ROOT / p).is_file():
            checks[f"cell_exists_{a}"] = False
            continue
        checks[f"cell_exists_{a}"] = True
        cells[a] = H.load_json(p)
        checks[f"cell_sha_{a}"] = H.sha_file(p) == score["cell_sha256"][a]
        checks[f"cell_scored_{a}"] = cells[a].get("scored") is False and cells[a].get("promotion") == "none"
        checks[f"cell_finite_{a}"] = bool(cells[a].get("all_finite"))
        ck = cells[a].get("checks", {})
        cell_core = {k: v for k, v in ck.items()
                     if k not in ("calibration_ok", "e3_frozen_param_diff")}
        checks[f"cell_checks_{a}"] = bool(
            cell_core and all(cell_core.values())
            and isinstance(ck.get("calibration_ok"), bool)
            and ck.get("e3_frozen_param_diff") == 0.0
        )
    gates_ok = bool(all(score.get("gates", {}).values()))
    # Recompute gate statuses from cell checks (consistency).
    rec_gates = {
        "H-PROTO": bool(proto_info["ok"] and all(c["checks"]["protocol_ok"] for c in cells.values())),
        "H-DATA": bool(all(c["checks"]["data_checks_ok"] for c in cells.values())),
        "H-REPRO": bool(all(c["repro_h0"]["pass"] for c in cells.values())),
        "H-CAL": bool(all(c["checks"]["calibration_ok"] for c in cells.values())),
        "H-CAUSAL": bool(all(c["checks"]["causal_ok"] and c["checks"]["train_only"] for c in cells.values())),
        "H-FINITE": bool(all(c["all_finite"] and c["checks"]["all_finite"] for c in cells.values())),
    }
    checks["gates_consistency"] = bool(all(score.get("gates", {}).get(k) == v for k, v in rec_gates.items()))
    checks["verdict_consistency"] = bool(score.get("verdict") == ("PASS" if gates_ok else "FAIL"))
    checks["var_gate_consistency"] = bool(set(score.get("variance_absolute_gate", {}).keys()) == {"E1", "E3"})
    checks["all_finite"] = bool(H.all_finite(score))
    ok = bool(all(checks.values()))
    doc = _base_doc(SCHEMA_VALIDATION)
    doc.update({
        "score_path": SCORE_PATH,
        "score_sha256": H.sha_file(SCORE_PATH),
        "checks": checks,
        "all_checks_pass": ok,
        "verdict": score.get("verdict"),
    })
    return doc


def cmd_validate() -> dict:
    score = H.load_json(SCORE_PATH)
    doc = _validate_from_doc(score)
    H.write_json(VALIDATION_PATH, doc)
    print(json.dumps({"path": VALIDATION_PATH, "all_checks_pass": doc["all_checks_pass"],
                      "checks": doc["checks"]}, indent=1))
    return doc


def cmd_check() -> dict:
    proto = H.require_protocol()
    info = H.sha_check_protocol(proto)
    tail = H.check_tail_direction()
    p0e_cells = {}
    for a in H.ANIMALS:
        p = _p0e_cell_path(a)
        c = H.load_json(p)
        p0e_cells[a] = {
            "exists": True,
            "sha256": H.sha_file(p),
            "E1_converged": c["fit"]["models"]["E1"]["converged"],
            "E3_converged": c["fit"]["models"]["E3"]["converged"],
            "all_finite": bool(c.get("all_finite")),
        }
    ok = bool(info["ok"] and tail["ok"] and all(v["all_finite"] for v in p0e_cells.values()))
    print(json.dumps({"protocol_ok": info["ok"], "tail_ok": tail["ok"],
                      "tail_max_abs": tail["max_abs_diff"],
                      "p0e_cells_ok": all(v["all_finite"] for v in p0e_cells.values()),
                      "ok": ok}, indent=1))
    return {"ok": ok}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cell", "aggregate", "validate"])
    ap.add_argument("animal", nargs="?")
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check()
    elif args.cmd == "cell":
        if not args.animal:
            raise SystemExit("animal required")
        cmd_cell(args.animal)
    elif args.cmd == "aggregate":
        cmd_aggregate()
    elif args.cmd == "validate":
        cmd_validate()


if __name__ == "__main__":
    main()

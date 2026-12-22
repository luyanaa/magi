"""P0-J: stationary mismatch vs temporal nonstationarity decomposition (new files only).

Consumes read-only P0-H cells and the frozen P1 probe slice; refits no model.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from experiments.magi_hg_round import p0hij_common as H

SCHEMA_CELL = "magi_hg.p0j.cell.v1"
SCHEMA_SCORE = "magi_hg.p0j.score.v1"
SCHEMA_VALIDATION = "magi_hg.p0j.validation.v1"
CELL_DIR = "results/magi_hg/p0j_mismatch_decomposition_cells"
SCORE_PATH = "results/magi_hg/p0j_mismatch_decomposition_score.json"
VALIDATION_PATH = "results/magi_hg/p0j_mismatch_decomposition_validation.json"
P0H_CELL_DIR = "results/magi_hg/p0h_stationary_calibration_cells"


def _base_doc(schema: str) -> dict:
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "scope_note": (
            "Exploratory diagnostic; scored=false, promotion=none. "
            "Same 6 animals, different endpoint/dimension comparison, not independent replication. "
            "P0-J refits no model; real 6-mouse joint drift fit remains on HOLD."
        ),
    }


def _p0h_cell_path(animal: str) -> str:
    return f"{P0H_CELL_DIR}/{animal}_p0h_stationary_calibration_cell.json"


def _cell_path(animal: str) -> str:
    return f"{CELL_DIR}/{animal}_p0j_mismatch_decomposition_cell.json"


def _metrics(A: np.ndarray, B: np.ndarray, D: np.ndarray, mu_fit: np.ndarray) -> dict:
    abs_A = np.abs(A)
    abs_B = np.abs(B)
    abs_D = np.abs(D)
    mae_A = float(np.mean(abs_A))
    mae_B = float(np.mean(abs_B))
    mae_D = float(np.mean(abs_D))
    mean_mu_fit = float(np.mean(mu_fit))
    denom_mu = max(mean_mu_fit, 1e-12)
    signs_A = np.sign(A)
    signs_B = np.sign(B)
    return {
        "mae_A": mae_A,
        "mae_B": mae_B,
        "mae_D": mae_D,
        "max_abs_A": float(np.max(abs_A)),
        "max_abs_B": float(np.max(abs_B)),
        "max_abs_D": float(np.max(abs_D)),
        "ratio_B_over_A": float(mae_B / max(mae_A, 1e-12)),
        "denom_ratio_A": 1e-12,
        "mean_mu_fit": mean_mu_fit,
        "relA": float(mae_A / denom_mu),
        "relB": float(mae_B / denom_mu),
        "relD": float(mae_D / denom_mu),
        "sign_agree": float(np.mean(signs_A == signs_B)),
        "sign_agree_count": int(np.sum(signs_A == signs_B)),
        "n_probes": int(A.size),
        "identity_max_abs": float(np.max(np.abs(D - (A + B)))),
    }


def _build_cell(proto: dict, animal: str, p0h: dict | None = None,
                prep: dict | None = None) -> dict:
    p0j = proto["p0j"]
    identity_tol = float(p0j["identity_tol"])
    arms = list(p0j["arms"])
    fit_bins = int(p0j["fit_bins"])
    eval_window = [int(x) for x in p0j["eval_window"]]
    proto_info = H.sha_check_protocol(proto)
    p0h_path = _p0h_cell_path(animal)
    if not (H.ROOT / p0h_path).is_file():
        raise RuntimeError(f"missing P0-H cell {p0h_path}")
    p0h_sha = H.sha_file(p0h_path)
    if p0h is None:
        p0h = H.load_json(p0h_path)
    if prep is None:
        prep = H.fit_slice_prep(animal)
    Yfit = np.asarray(prep["Yfit"], dtype=np.float64)
    Yprobes = np.asarray(prep["Yprobes"], dtype=np.float64)
    fit_mean_prep = Yfit.mean(axis=0)
    eval_mean_prep = Yprobes[eval_window[0]:eval_window[1]].mean(axis=0)
    dc = p0h["data_checks"]
    mu_fit = np.asarray(dc["fit_mean"], dtype=np.float64)
    mu_eval = np.asarray(dc["eval_mean"], dtype=np.float64)
    fit_mean_diff = float(np.max(np.abs(mu_fit - fit_mean_prep)))
    eval_mean_diff = float(np.max(np.abs(mu_eval - eval_mean_prep)))
    prep_mean_diff = float(np.max(np.abs(mu_fit - np.asarray(prep["Yfit_mean"], dtype=np.float64))))
    fit_var_prep = Yfit.var(axis=0)
    fit_var_diff = float(np.max(np.abs(np.asarray(dc["fit_var"], dtype=np.float64) - fit_var_prep)))
    tol_data = 1e-12
    probes_expected = [int(x) for x in proto["common"]["probes"]]
    probes_match = bool(
        len(mu_fit) == len(H.PROBES)
        and list(H.PROBES) == probes_expected
        and int(dc.get("probe_count", -1)) == len(probes_expected)
    )
    arms_match = bool(all(a in p0h.get("arms", {}) for a in arms))
    uses_eval_flags = {}
    for a in arms:
        if a in p0h.get("arms", {}):
            uses_eval_flags[a] = bool(p0h["arms"][a].get("calibration", {}).get("uses_eval", True))
    all_uses_eval_false = bool(arms_match and all(v is False for v in uses_eval_flags.values()))
    h0_cal = p0h["arms"].get("H0", {}).get("calibration", {}) if arms_match else {}
    e3_cal = p0h["arms"].get("E3_frozen", {}).get("calibration", {}) if arms_match else {}
    h0_sf = p0h["arms"].get("H0", {}).get("stationary_fit", {}) if arms_match else {}
    h0_target_mean_diff = float(np.max(np.abs(
        np.asarray(h0_sf.get("target_mean", np.zeros_like(mu_fit)), dtype=np.float64) - mu_fit)))
    h0_target_var_diff = float(np.max(np.abs(
        np.asarray(h0_sf.get("target_var", np.zeros_like(mu_fit)), dtype=np.float64)
        - np.asarray(dc["fit_var"], dtype=np.float64))))
    h0_freegen_diff = 0.0
    if "H0" in p0h.get("arms", {}):
        fg = np.asarray(p0h["arms"]["H0"]["free_generation"]["metrics"]["gen_mean_by_probe"], dtype=np.float64)
        h0_freegen_diff = float(np.max(np.abs(np.asarray(h0_sf.get("mean", mu_fit), dtype=np.float64) - fg)))
    fit_consistent_ok = bool(
        arms_match
        and h0_target_mean_diff <= 1e-12
        and h0_target_var_diff <= 1e-12
        and h0_cal.get("applied") is False
        and h0_cal.get("uses_eval") is False
        and e3_cal.get("applied") is False
        and e3_cal.get("uses_eval") is False
        and all_uses_eval_false
        and p0h.get("checks", {}).get("h0_repro_ok") is True
        and p0h.get("checks", {}).get("e3_frozen_param_diff") == 0.0
    )
    arm_records = {}
    identity_max_abs = 0.0
    for a in arms:
        if a not in p0h.get("arms", {}):
            continue
        arm = p0h["arms"][a]
        mu_gen = np.asarray(arm["stationary_fit"]["mean"], dtype=np.float64)
        free_gen_mean = np.asarray(arm["free_generation"]["metrics"]["gen_mean_by_probe"], dtype=np.float64)
        A = mu_gen - mu_fit
        B = mu_fit - mu_eval
        D = mu_gen - mu_eval
        met = _metrics(A, B, D, mu_fit)
        identity_max_abs = max(identity_max_abs, met["identity_max_abs"])
        per_probe = []
        for idx, p in enumerate(H.PROBES):
            per_probe.append({
                "probe": int(p),
                "mu_fit": float(mu_fit[idx]),
                "mu_eval": float(mu_eval[idx]),
                "mu_gen": float(mu_gen[idx]),
                "A": float(A[idx]),
                "B": float(B[idx]),
                "D": float(D[idx]),
                "identity_abs": float(abs(D[idx] - (A[idx] + B[idx]))),
            })
        arm_records[a] = {
            "arm": a,
            "mu_gen_source": "P0-H arms[arm].stationary_fit.mean",
            "mu_fit_source": "P0-H data_checks.fit_mean (= Yfit.mean(0))",
            "mu_eval_source": "P0-H data_checks.eval_mean (= Yprobes[440:720].mean(0))",
            "mae_B_gt_mae_A": bool(met["mae_B"] > met["mae_A"]),
            "stationary_vs_freegen_mean_max_abs": float(np.max(np.abs(mu_gen - free_gen_mean))),
            "metrics": met,
            "per_probe": per_probe,
        }
    data_checks = {
        "p0h_cell_exists": True,
        "p0h_cell_path": p0h_path,
        "p0h_cell_sha256": p0h_sha,
        "p0h_cell_animal": p0h.get("animal"),
        "p0h_schema": p0h.get("schema"),
        "p0h_protocol_ok": bool(p0h.get("checks", {}).get("protocol_ok", False)),
        "p0h_data_checks_ok": bool(p0h.get("checks", {}).get("data_checks_ok", False)),
        "p0h_train_only": bool(p0h.get("checks", {}).get("train_only", False)),
        "p0h_scored_false": p0h.get("scored") is False,
        "p0h_promotion_none": p0h.get("promotion") == "none",
        "animal_match": bool(p0h.get("animal") == animal),
        "probes_match": probes_match,
        "fit_bins": fit_bins,
        "fit_bins_match": bool(int(dc.get("fit_bins", -1)) == fit_bins),
        "eval_window": eval_window,
        "eval_window_match": bool(int(dc.get("eval_bins", -1)) == eval_window[1] - eval_window[0]),
        "fit_mean_prep": fit_mean_prep,
        "eval_mean_prep": eval_mean_prep,
        "fit_mean_max_abs_diff": fit_mean_diff,
        "eval_mean_max_abs_diff": eval_mean_diff,
        "prep_Yfit_mean_max_abs_diff": prep_mean_diff,
        "fit_var_max_abs_diff": fit_var_diff,
        "fit_mean_match": bool(fit_mean_diff <= tol_data),
        "eval_mean_match": bool(eval_mean_diff <= tol_data),
        "fit_var_match": bool(fit_var_diff <= tol_data),
        "prep_Yfit_mean_match": bool(prep_mean_diff <= tol_data),
        "calibration_uses_eval_by_arm": uses_eval_flags,
        "calibration_uses_eval_false": all_uses_eval_false,
        "arms_match": arms_match,
        "h0_target_mean_max_abs_diff": h0_target_mean_diff,
        "h0_target_var_max_abs_diff": h0_target_var_diff,
        "h0_stationary_vs_freegen_mean_max_abs_diff": h0_freegen_diff,
        "h0_calibration_applied": h0_cal.get("applied"),
        "e3_frozen_calibration_applied": e3_cal.get("applied"),
    }
    data_ok = bool(
        data_checks["p0h_cell_exists"]
        and data_checks["p0h_protocol_ok"]
        and data_checks["p0h_data_checks_ok"]
        and data_checks["p0h_train_only"]
        and data_checks["p0h_scored_false"]
        and data_checks["p0h_promotion_none"]
        and data_checks["animal_match"]
        and data_checks["probes_match"]
        and data_checks["fit_bins_match"]
        and data_checks["eval_window_match"]
        and data_checks["fit_mean_match"]
        and data_checks["eval_mean_match"]
        and data_checks["fit_var_match"]
        and data_checks["prep_Yfit_mean_match"]
        and data_checks["calibration_uses_eval_false"]
        and data_checks["arms_match"]
    )
    identity_ok = bool(identity_max_abs <= identity_tol)
    checks = {
        "p0h_cell_exists": True,
        "p0h_protocol_ok": data_checks["p0h_protocol_ok"],
        "p0h_data_checks_ok": data_checks["p0h_data_checks_ok"],
        "p0h_train_only": data_checks["p0h_train_only"],
        "p0h_scored_false": data_checks["p0h_scored_false"],
        "p0h_promotion_none": data_checks["p0h_promotion_none"],
        "animal_match": data_checks["animal_match"],
        "probes_match": data_checks["probes_match"],
        "fit_bins_match": data_checks["fit_bins_match"],
        "eval_window_match": data_checks["eval_window_match"],
        "fit_mean_match": data_checks["fit_mean_match"],
        "eval_mean_match": data_checks["eval_mean_match"],
        "fit_var_match": data_checks["fit_var_match"],
        "prep_Yfit_mean_match": data_checks["prep_Yfit_mean_match"],
        "calibration_uses_eval_false": data_checks["calibration_uses_eval_false"],
        "arms_match": data_checks["arms_match"],
        "data_ok": data_ok,
        "identity_ok": identity_ok,
        "fit_consistent_ok": fit_consistent_ok,
    }
    doc = _base_doc(SCHEMA_CELL)
    doc.update({
        "animal": animal,
        "probes": [int(x) for x in H.PROBES],
        "fit_bins": fit_bins,
        "eval_window": eval_window,
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_doc_sha256": proto_info["design_sha256"],
        "protocol_ok": bool(proto_info["ok"]),
        "identity_tol": identity_tol,
        "identity_max_abs": float(identity_max_abs),
        "data_checks": data_checks,
        "arms": arm_records,
        "checks": checks,
    })

    doc["all_finite"] = bool(H.all_finite(doc))
    checks["all_finite"] = doc["all_finite"]
    checks["ok"] = bool(all(v for k, v in checks.items() if k != "ok"))
    return doc


def _utc_now() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _median(xs) -> float:
    arr = np.asarray([v for v in xs if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(np.median(arr)) if arr.size else float("nan")


def _classify(cells: dict, proto: dict) -> dict:
    p0j = proto["p0j"]
    c = p0j["classification"]
    ratio_min = float(c["ratio_B_over_A_median_min"])
    relA_max = float(c["relA_median_max"])
    majority_min = int(c["majority_animals_B_gt_A_min"])
    relB_min = float(c["relB_median_min"])
    arms = list(p0j["arms"])
    per_arm = {}
    for arm in arms:
        rows = [cells[a]["arms"][arm] for a in H.ANIMALS]
        mets = [r["metrics"] for r in rows]
        ratio_med = _median([m["ratio_B_over_A"] for m in mets])
        relA_med = _median([m["relA"] for m in mets])
        relB_med = _median([m["relB"] for m in mets])
        relD_med = _median([m["relD"] for m in mets])
        mae_A_med = _median([m["mae_A"] for m in mets])
        mae_B_med = _median([m["mae_B"] for m in mets])
        mae_D_med = _median([m["mae_D"] for m in mets])
        n_B_gt_A = int(sum(1 for r in rows if r.get("mae_B_gt_mae_A") is True))
        flags = {
            "J-REALIZATION-SMALL": bool(ratio_med >= ratio_min and relA_med <= relA_max),
            "J-TEMPORAL-MAJORITY": bool(n_B_gt_A >= majority_min),
            "J-TEMPORAL-LARGE": bool(relB_med >= relB_min),
        }
        flags["J-TEMPORAL-DOMINANT"] = bool(
            flags["J-REALIZATION-SMALL"] and flags["J-TEMPORAL-MAJORITY"] and flags["J-TEMPORAL-LARGE"]
        )
        per_arm[arm] = {
            "n_animals": len(rows),
            "n_animals_B_gt_A": n_B_gt_A,
            "ratio_B_over_A_median": ratio_med,
            "relA_median": relA_med,
            "relB_median": relB_med,
            "relD_median": relD_med,
            "mae_A_median": mae_A_med,
            "mae_B_median": mae_B_med,
            "mae_D_median": mae_D_med,
            "sign_agree_median": _median([m["sign_agree"] for m in mets]),
            "identity_max_abs": float(max(m["identity_max_abs"] for m in mets)),
            "flags": flags,
        }
    primary = list(p0j["primary_arms"])
    both_dom = bool(all(per_arm[a]["flags"]["J-TEMPORAL-DOMINANT"] for a in primary))
    priority = ["independent drift", "external input", "switching state"] if both_dom else []
    if both_dom:
        note = ("Both primary arms satisfy J-REALIZATION-SMALL, J-TEMPORAL-MAJORITY and "
                "J-TEMPORAL-LARGE; next-phase priority: independent drift / external input / switching state.")
    else:
        parts = []
        for a in primary:
            f = per_arm[a]["flags"]
            got = [k for k in ("J-REALIZATION-SMALL", "J-TEMPORAL-MAJORITY", "J-TEMPORAL-LARGE",
                               "J-TEMPORAL-DOMINANT") if f[k]]
            parts.append(f"{a}: {got}")
        note = ("Both primary arms do not satisfy J-TEMPORAL-DOMINANT; observed pre-registered flags -> "
                + "; ".join(parts))
    return {
        "thresholds": {
            "ratio_B_over_A_median_min": ratio_min,
            "relA_median_max": relA_max,
            "majority_animals_B_gt_A_min": majority_min,
            "relB_median_min": relB_min,
        },
        "primary_arms": primary,
        "per_arm": per_arm,
        "all_arms_classification": {a: per_arm[a]["flags"] for a in arms},
        "primary_arms_classification": {a: per_arm[a]["flags"] for a in primary},
        "primary_arms_both_temporal_dominant": both_dom,
        "next_phase_priority": priority,
        "next_phase_note": note,
    }


def _arm_summary(cells: dict, proto: dict) -> dict:
    arms = list(proto["p0j"]["arms"])
    out = {}
    for arm in arms:
        rows = [cells[a]["arms"][arm] for a in H.ANIMALS]
        mets = [r["metrics"] for r in rows]
        out[arm] = {
            "n_animals": len(rows),
            "mae_A_median": _median([m["mae_A"] for m in mets]),
            "mae_B_median": _median([m["mae_B"] for m in mets]),
            "mae_D_median": _median([m["mae_D"] for m in mets]),
            "max_abs_A_max": float(max(m["max_abs_A"] for m in mets)),
            "max_abs_B_max": float(max(m["max_abs_B"] for m in mets)),
            "max_abs_D_max": float(max(m["max_abs_D"] for m in mets)),
            "ratio_B_over_A_median": _median([m["ratio_B_over_A"] for m in mets]),
            "relA_median": _median([m["relA"] for m in mets]),
            "relB_median": _median([m["relB"] for m in mets]),
            "relD_median": _median([m["relD"] for m in mets]),
            "sign_agree_median": _median([m["sign_agree"] for m in mets]),
            "identity_max_abs": float(max(m["identity_max_abs"] for m in mets)),
            "n_animals_B_gt_A": int(sum(1 for r in rows if r["mae_B_gt_mae_A"])),
            "stationary_vs_freegen_mean_max_abs": float(max(
                r["stationary_vs_freegen_mean_max_abs"] for r in rows)),
            "per_animal": {
                a: {
                    "mae_A": cells[a]["arms"][arm]["metrics"]["mae_A"],
                    "mae_B": cells[a]["arms"][arm]["metrics"]["mae_B"],
                    "mae_D": cells[a]["arms"][arm]["metrics"]["mae_D"],
                    "ratio_B_over_A": cells[a]["arms"][arm]["metrics"]["ratio_B_over_A"],
                    "relA": cells[a]["arms"][arm]["metrics"]["relA"],
                    "relB": cells[a]["arms"][arm]["metrics"]["relB"],
                    "relD": cells[a]["arms"][arm]["metrics"]["relD"],
                    "sign_agree": cells[a]["arms"][arm]["metrics"]["sign_agree"],
                    "mae_B_gt_mae_A": cells[a]["arms"][arm]["mae_B_gt_mae_A"],
                    "identity_max_abs": cells[a]["arms"][arm]["metrics"]["identity_max_abs"],
                }
                for a in H.ANIMALS
            },
        }
    return out


def cmd_cell(animal: str) -> dict:
    proto = H.require_protocol()
    doc = _build_cell(proto, animal)
    H.write_json(_cell_path(animal), doc)
    print(json.dumps({
        "animal": animal,
        "path": _cell_path(animal),
        "checks": doc["checks"],
        "identity_max_abs": doc["identity_max_abs"],
        "all_finite": doc["all_finite"],
    }, indent=1))
    return doc


def cmd_cells() -> dict:
    proto = H.require_protocol()
    out = {}
    for animal in H.ANIMALS:
        doc = _build_cell(proto, animal)
        H.write_json(_cell_path(animal), doc)
        out[animal] = {
            "path": _cell_path(animal),
            "checks_ok": doc["checks"].get("ok"),
            "data_ok": doc["checks"].get("data_ok"),
            "fit_consistent_ok": doc["checks"].get("fit_consistent_ok"),
            "identity_max_abs": doc["identity_max_abs"],
            "all_finite": doc["all_finite"],
        }
        print(json.dumps({"animal": animal, **out[animal]}, indent=1), flush=True)
    return out


def cmd_aggregate() -> dict:
    proto = H.require_protocol()
    proto_info = H.sha_check_protocol(proto)
    p0j = proto["p0j"]
    cells = {}
    for animal in H.ANIMALS:
        p = _cell_path(animal)
        if not (H.ROOT / p).is_file():
            raise RuntimeError(f"missing P0-J cell {p}")
        cells[animal] = H.load_json(p)
    tol = float(p0j["identity_tol"])
    gates = {}
    gates["J-PROTO"] = bool(
        proto_info["ok"]
        and all(c.get("protocol_ok") is True for c in cells.values())
        and all(c["checks"].get("p0h_protocol_ok") is True for c in cells.values())
    )
    gates["J-DATA"] = bool(all(c["checks"].get("data_ok") is True for c in cells.values()))
    gates["J-FINITE"] = bool(all(c.get("all_finite") is True and c["checks"].get("all_finite") is True
                                   for c in cells.values()))
    gates["J-IDENTITY"] = bool(all(
        c.get("identity_max_abs", float("inf")) <= tol
        and all(r["metrics"]["identity_max_abs"] <= tol for r in c["arms"].values())
        for c in cells.values()
    ))
    gates["J-FIT-CONSISTENT"] = bool(
        all(c["checks"].get("fit_consistent_ok") is True for c in cells.values()))
    gates = {k: gates[k] for k in p0j["gates"]}
    verdict = "PASS" if all(gates.values()) else "FAIL"
    classification = _classify(cells, proto)
    summary = _arm_summary(cells, proto)
    doc = _base_doc(SCHEMA_SCORE)
    doc.update({
        "created_utc": _utc_now(),
        "protocol_path": H.PROTOCOL_PATH,
        "protocol_sha256": proto_info["protocol_sha256"],
        "design_doc_sha256": proto_info["design_sha256"],
        "animals": list(H.ANIMALS),
        "cell_paths": {a: _cell_path(a) for a in H.ANIMALS},
        "cell_sha256": {a: H.sha_file(_cell_path(a)) for a in H.ANIMALS},
        "identity_tol": tol,
        "gates": gates,
        "verdict": verdict,
        "classification": classification,
        "arm_summary": summary,
        "all_finite": bool(
            H.all_finite(classification) and H.all_finite(summary)
            and all(c.get("all_finite") is True for c in cells.values())
        ),
        "cell_checks": {a: cells[a]["checks"] for a in H.ANIMALS},
    })
    H.write_json(SCORE_PATH, doc)
    print(json.dumps({
        "path": SCORE_PATH,
        "verdict": verdict,
        "gates": gates,
        "primary_classification": classification["primary_arms_classification"],
        "primary_medians": {
            a: {k: classification["per_arm"][a][k] for k in (
                "ratio_B_over_A_median", "relA_median", "relB_median", "relD_median",
                "mae_A_median", "mae_B_median", "mae_D_median", "n_animals_B_gt_A"
            )} for a in classification["primary_arms"]
        },
        "next_phase_priority": classification["next_phase_priority"],
    }, indent=1))
    return doc


def _validate_from_doc(score: dict) -> dict:
    proto = H.load_json(H.PROTOCOL_PATH)
    proto_info = H.sha_check_protocol(proto)
    checks = {}
    checks["protocol"] = bool(
        proto_info["ok"] and score.get("protocol_sha256") == proto_info["protocol_sha256"]
        and score.get("design_doc_sha256") == proto_info["design_sha256"]
    )
    checks["scored_false"] = score.get("scored") is False
    checks["promotion_none"] = score.get("promotion") == "none"
    cells = {}
    for a in H.ANIMALS:
        p = score.get("cell_paths", {}).get(a)
        if not p or not (H.ROOT / p).is_file():
            checks[f"cell_exists_{a}"] = False
            continue
        checks[f"cell_exists_{a}"] = True
        cell = H.load_json(p)
        cells[a] = cell
        checks[f"cell_sha_{a}"] = H.sha_file(p) == score["cell_sha256"][a]
        checks[f"cell_scored_{a}"] = cell.get("scored") is False and cell.get("promotion") == "none"
        checks[f"cell_finite_{a}"] = bool(cell.get("all_finite"))
        ck = cell.get("checks", {})
        checks[f"cell_checks_{a}"] = bool(ck and ck.get("ok") is True and all(
            v is True for k, v in ck.items() if k != "ok"))
    if len(cells) != len(H.ANIMALS):
        checks["cells_complete"] = False
    else:
        checks["cells_complete"] = True
        tol = float(proto["p0j"]["identity_tol"])
        p0j = proto["p0j"]
        rec_gates = {
            "J-PROTO": bool(
                proto_info["ok"]
                and all(c.get("protocol_ok") is True for c in cells.values())
                and all(c["checks"].get("p0h_protocol_ok") is True for c in cells.values())
            ),
            "J-DATA": bool(all(c["checks"].get("data_ok") is True for c in cells.values())),
            "J-FINITE": bool(all(c.get("all_finite") is True and c["checks"].get("all_finite") is True
                                   for c in cells.values())),
            "J-IDENTITY": bool(all(
                c.get("identity_max_abs", float("inf")) <= tol
                and all(r["metrics"]["identity_max_abs"] <= tol for r in c["arms"].values())
                for c in cells.values()
            )),
            "J-FIT-CONSISTENT": bool(
                all(c["checks"].get("fit_consistent_ok") is True for c in cells.values())),
        }
        rec_gates = {k: rec_gates[k] for k in p0j["gates"]}
        checks["gates_consistency"] = bool(
            set(score.get("gates", {}).keys()) == set(p0j["gates"])
            and all(score["gates"].get(k) is v for k, v in rec_gates.items())
        )
        checks["verdict_consistency"] = bool(
            score.get("verdict") == ("PASS" if all(score.get("gates", {}).values()) else "FAIL"))
        rec_cls = _classify(cells, proto)
        scls = score.get("classification", {})
        cls_ok = True
        for arm in p0j["arms"]:
            a_rec = rec_cls["per_arm"].get(arm, {})
            s_rec = scls.get("per_arm", {}).get(arm, {})
            if a_rec.get("flags") != s_rec.get("flags"):
                cls_ok = False
            for key in ("ratio_B_over_A_median", "relA_median", "relB_median", "relD_median",
                        "mae_A_median", "mae_B_median", "mae_D_median"):
                va = a_rec.get(key)
                vb = s_rec.get(key)
                if va is None or vb is None or abs(float(va) - float(vb)) > 1e-12 * max(1.0, abs(float(va))):
                    cls_ok = False
            if a_rec.get("n_animals_B_gt_A") != s_rec.get("n_animals_B_gt_A"):
                cls_ok = False
        checks["classification_consistency"] = bool(cls_ok)
        checks["next_priority_consistency"] = bool(
            scls.get("next_phase_priority") == rec_cls["next_phase_priority"]
            and scls.get("primary_arms_both_temporal_dominant")
            == rec_cls["primary_arms_both_temporal_dominant"]
        )
    checks["all_finite"] = bool(H.all_finite(score))
    ok = bool(all(checks.values()))
    doc = _base_doc(SCHEMA_VALIDATION)
    doc.update({
        "created_utc": _utc_now(),
        "score_path": SCORE_PATH,
        "score_sha256": H.sha_file(SCORE_PATH),
        "checks": checks,
        "all_checks_pass": ok,
        "verdict": score.get("verdict"),
    })
    doc["all_finite"] = bool(H.all_finite(doc))
    return doc


def cmd_validate() -> dict:
    score = H.load_json(SCORE_PATH)
    doc = _validate_from_doc(score)
    H.write_json(VALIDATION_PATH, doc)
    print(json.dumps({
        "path": VALIDATION_PATH,
        "all_checks_pass": doc["all_checks_pass"],
        "checks": doc["checks"],
    }, indent=1))
    return doc


def cmd_check() -> dict:
    proto = H.require_protocol()
    info = H.sha_check_protocol(proto)
    p0j = proto["p0j"]
    cells = {}
    for a in H.ANIMALS:
        p = _p0h_cell_path(a)
        if not (H.ROOT / p).is_file():
            cells[a] = {"exists": False}
            continue
        c = H.load_json(p)
        cells[a] = {
            "exists": True,
            "sha256": H.sha_file(p),
            "protocol_ok": bool(c.get("checks", {}).get("protocol_ok", False)),
            "data_checks_ok": bool(c.get("checks", {}).get("data_checks_ok", False)),
            "all_finite": bool(c.get("all_finite", False)),
            "has_arms": bool(all(x in c.get("arms", {}) for x in p0j["arms"])),
            "uses_eval_any": bool(any(
                c.get("arms", {})[x].get("calibration", {}).get("uses_eval", True)
                for x in p0j["arms"] if x in c.get("arms", {}))),
        }
    ok = bool(
        info["ok"]
        and all(v.get("exists") and v.get("protocol_ok") and v.get("data_checks_ok")
                and v.get("all_finite") and v.get("has_arms") and not v.get("uses_eval_any")
                for v in cells.values())
    )
    print(json.dumps({
        "protocol_ok": info["ok"],
        "p0h_cells": cells,
        "ok": ok,
    }, indent=1))
    return {"ok": ok}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "cell", "cells", "aggregate", "validate"])
    ap.add_argument("animal", nargs="?")
    args = ap.parse_args()
    if args.cmd == "check":
        cmd_check()
    elif args.cmd == "cell":
        if not args.animal:
            raise SystemExit("animal required")
        cmd_cell(args.animal)
    elif args.cmd == "cells":
        cmd_cells()
    elif args.cmd == "aggregate":
        cmd_aggregate()
    elif args.cmd == "validate":
        cmd_validate()


if __name__ == "__main__":
    main()

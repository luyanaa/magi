"""MAGI-HG P0-F multi-metric non-inferiority/Pareto acceptance gate.

Read-only consumer of the P0-E new archive cells/score. Does not refit models,
modify frozen protocol/design/P0-E artifacts or prior archives. All outputs
carry scored=false and promotion="none"; protocol thresholds are pre-registered
and never adjusted post hoc.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from experiments.magi_hg_round import p0defg_common as C

ROOT = Path(__file__).resolve().parents[2]
M6_PATH = "experiments/magi_hg_round/m6_plds.py"
M6_SHA256 = "4abd6c4b03a28db178958662c916ca035ca04e241fdef1ad96b96b02f7b6cb4e"
P0E_SCORE_PATH = "results/magi_hg/p0e_emission_ablation_score.json"
P0E_CELL_DIR = "results/magi_hg/p0e_emission_ablation_cells"
P0E_CELL_SCHEMA = "magi_hg.p0e_emission_ablation_cell.v1"
P0E_SCORE_SCHEMA = "magi_hg.p0e_emission_ablation_score.v1"
SCORE_PATH = "results/magi_hg/p0f_multimetric_gate_score.json"
VALID_PATH = "results/magi_hg/p0f_multimetric_gate_validation.json"
SCHEMA_SCORE = "magi_hg.p0f_multimetric_gate_score.v1"
SCHEMA_VALID = "magi_hg.p0f_multimetric_gate_validation.v1"

ANIMALS = C.ANIMALS
MODELS = ("E0", "E1", "E2", "E3", "E4")
CANDIDATES = ("E1", "E2", "E3", "E4")
PARETO_AXES = (
    "nll",
    "tail_mae",
    "abs_cond_var_err",
    "abs_free_fano_err",
    "free_mean_rel_err",
)
P0F_GATES = (
    "G-PROTO",
    "G-DATA",
    "G-METRIC",
    "G-PARETO",
    "G-GATE",
    "G-REPRO",
    "G-FIN",
)
THRESHOLDS = {
    "nll_add": 0.02,
    "nll_min_improved_animals": 4,
    "tail_mae_add": 0.01,
    "tail_abs_max": 0.10,
    "free_fano_ratio_max": 2.0,
    "free_fano_abs_max": 10.0,
    "cond_var_err_add": 0.25,
    "free_mean_err_add": 0.05,
    "free_mean_err_max": 0.25,
    "pit_mean_range": [0.40, 0.60],
    "pit_var_min": 0.05,
}
STRICT_IMPROVEMENT_EPS = 1e-12
COHORT_COMPARE_TOL = 1e-12

PRED_SCOPE_KEYS = (
    "nll",
    "tail_mae",
    "tail_max_abs",
    "cond_var_abs_err",
    "cond_var_rel_err",
    "cond_mean_rel_err",
    "cond_mean_abs_err_max",
    "mean_bias_abs_max",
    "mean_bias_mean",
    "mse",
    "poisson_deviance",
    "std_resid_sq_mean",
    "std_resid_sq_frac_gt1",
    "pit_mean",
    "pit_var",
    "pit_ks",
    "count_quantile_abs_err",
)
FREE_KEYS = (
    "free_mean_rel_err",
    "free_mean_rel_err_max",
    "free_mean_abs_err",
    "free_fano_abs_err",
    "free_fano_abs_err_max",
    "free_fano_signed_err",
    "free_fano_gen_mean",
    "free_fano_emp_mean",
    "free_lag1_abs_err",
    "free_lag1_abs_err_max",
    "free_cov_rel_frob",
    "free_corr_rel_frob",
    "free_psd_eig_log_mae",
    "free_psd_matrix_log_rel_frob",
    "free_psd_log_spectral_mae",
)
FREE_META_KEYS = ("max_lambda", "lambda_clip_count", "draws", "steps")
ERROR_NONNEG_KEYS = (
    "tail_mae",
    "tail_max_abs",
    "cond_var_abs_err",
    "cond_var_rel_err",
    "cond_mean_rel_err",
    "cond_mean_abs_err_max",
    "std_resid_sq_mean",
    "pit_var",
    "free_mean_rel_err",
    "free_mean_rel_err_max",
    "free_mean_abs_err",
    "free_fano_abs_err",
    "free_fano_abs_err_max",
    "free_lag1_abs_err",
    "free_lag1_abs_err_max",
    "free_cov_rel_frob",
    "free_corr_rel_frob",
    "free_psd_eig_log_mae",
    "free_psd_matrix_log_rel_frob",
    "free_psd_log_spectral_mae",
)
CALIBRATION_KEYS = (
    "mean_bias_mean",
    "mean_bias_abs_max",
    "std_resid_sq_mean",
    "std_resid_sq_frac_gt1",
)
FORMULA_NOTE = (
    "P0-A errata: E[(Y-mu_q)^2/V_q] = (V_* + (mu_*-mu_q)^2)/V_q = "
    "variance calibration ratio + conditional-mean bias contribution; "
    "std_resid_sq>1 alone does not establish variance failure. "
    "S-CAL reports standardized residual and mean bias diagnostics separately "
    "with no single std_resid_sq>1 threshold."
)


def _design_key(proto: dict) -> str:
    for k, v in proto.items():
        if isinstance(v, str) and v == C.DESIGN_DOC_SHA256:
            return str(k)
    raise RuntimeError("design SHA key not found in protocol")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cell_path(animal: str) -> str:
    return f"{P0E_CELL_DIR}/{animal}_p0e_emission_ablation_cell.json"


def _canonical(obj: Any) -> str:
    return json.dumps(C.json_native(obj), sort_keys=True, separators=(",", ":"))


def _base_doc(schema: str) -> dict:
    proto, info = C.verify_protocol()
    C.require(info["pass"], "protocol verification failed")
    dk = _design_key(proto)
    return {
        "schema": schema,
        "created_utc": _utc_now(),
        "scored": False,
        "promotion": "none",
        "protocol_path": C.PROTOCOL_PATH,
        "protocol_sha256": C.PROTOCOL_SHA256,
        "design_doc": C.DESIGN_DOC,
        dk: C.DESIGN_DOC_SHA256,
        "m6_path": M6_PATH,
        "m6_sha256": M6_SHA256,
        "m6_sha_actual": C.sha_file(M6_PATH),
        "scope": {
            "real_panel_joint_fit_authorized": False,
            "real_panel_joint_fit_executed": False,
            "frozen_archive_read_only": True,
            "same_animals_different_endpoint_not_independent_replication": True,
            "no_nll_only_promotion": True,
            "thresholds_pre_registered_no_post_hoc_adjustment": True,
        },
        "scope_note": (
            "P0-F reads only the new P0-E cells/score; same animals/different "
            "endpoints or dimensions, not independent cohort replication; "
            "real_panel_joint_fit_authorized=false; "
            "real_panel_joint_fit_executed=false; scored=false; promotion=none"
        ),
    }


def _p0f_protocol_checks(proto: dict) -> dict:
    p = proto.get("p0f", {})
    nii = p.get("noninferiority", {})
    common = proto.get("common", {})
    checks = {
        "p0f_present": bool(p),
        "pareto_axes": list(p.get("pareto_axes", [])) == list(PARETO_AXES),
        "gates": list(p.get("gates", [])) == list(P0F_GATES),
        "nll_add": float(nii.get("nll_add", -1.0)) == THRESHOLDS["nll_add"],
        "nll_min_improved_animals": int(nii.get("nll_min_improved_animals", -1))
        == THRESHOLDS["nll_min_improved_animals"],
        "tail_mae_add": float(nii.get("tail_mae_add", -1.0)) == THRESHOLDS["tail_mae_add"],
        "tail_abs_max": float(nii.get("tail_abs_max", -1.0)) == THRESHOLDS["tail_abs_max"],
        "free_fano_ratio_max": float(nii.get("free_fano_ratio_max", -1.0))
        == THRESHOLDS["free_fano_ratio_max"],
        "free_fano_abs_max": float(nii.get("free_fano_abs_max", -1.0))
        == THRESHOLDS["free_fano_abs_max"],
        "cond_var_err_add": float(nii.get("cond_var_err_add", -1.0))
        == THRESHOLDS["cond_var_err_add"],
        "free_mean_err_add": float(nii.get("free_mean_err_add", -1.0))
        == THRESHOLDS["free_mean_err_add"],
        "free_mean_err_max": float(nii.get("free_mean_err_max", -1.0))
        == THRESHOLDS["free_mean_err_max"],
        "pit_mean_range": [float(x) for x in nii.get("pit_mean_range", [])]
        == THRESHOLDS["pit_mean_range"],
        "pit_var_min": float(nii.get("pit_var_min", -1.0)) == THRESHOLDS["pit_var_min"],
        "common_animals": list(common.get("animals", [])) == list(ANIMALS),
        "common_dt": float(common.get("dt", -1.0)) == C.DT,
        "common_latent_dim_probe": int(proto.get("p0e", {}).get("latent_dim", -1)) == 4,
    }
    scope = proto.get("scope", {})
    for k in (
        "frozen_archive_read_only",
        "no_latent_dimension_expansion",
        "no_new_random_seeds_for_p0a",
        "p0_a_gradient_quadrature_decoder_not_substitute",
        "same_animals_different_endpoint_not_independent_replication",
        "thresholds_pre_registered_no_post_hoc_adjustment",
    ):
        checks[f"scope_{k}"] = scope.get(k) is True
    checks["scope_joint_hold"] = (
        scope.get("real_panel_joint_fit_authorized") is False
        and scope.get("real_panel_joint_fit_executed") is False
    )
    checks["scope_errata"] = scope.get("p0a_errata_std_resid_count") == "10/12 (not 12/12)"
    return checks


def _load_p0e_inputs() -> tuple[dict, str, dict[str, dict], dict[str, dict]]:
    score_path = ROOT / P0E_SCORE_PATH
    C.require(score_path.is_file(), f"missing P0-E score: {P0E_SCORE_PATH}")
    score_sha = C.sha_file(P0E_SCORE_PATH)
    p0e_score = C.load_json(P0E_SCORE_PATH)
    cells: dict[str, dict] = {}
    cell_meta: dict[str, dict] = {}
    for animal in ANIMALS:
        rel = _cell_path(animal)
        C.require((ROOT / rel).is_file(), f"missing P0-E cell: {rel}")
        sha = C.sha_file(rel)
        cell = C.load_json(rel)
        cells[animal] = cell
        cell_meta[animal] = {"path": rel, "sha256": sha}
    return p0e_score, score_sha, cells, cell_meta


def _data_checks(
    p0e_score: dict,
    p0e_score_sha: str,
    cells: dict[str, dict],
    cell_meta: dict[str, dict],
    proto: dict,
) -> dict:
    dk = _design_key(proto)
    checks: dict[str, bool] = {}
    checks["m6_sha_match"] = C.sha_file(M6_PATH) == M6_SHA256
    checks["p0e_score_schema"] = p0e_score.get("schema") == P0E_SCORE_SCHEMA
    checks["p0e_score_top_flags"] = (
        p0e_score.get("scored") is False and p0e_score.get("promotion") == "none"
    )
    checks["p0e_score_design_sha"] = p0e_score.get(dk) == C.DESIGN_DOC_SHA256
    checks["p0e_score_protocol_sha"] = p0e_score.get("protocol_sha256") == C.PROTOCOL_SHA256
    checks["p0e_score_m6_sha"] = (
        p0e_score.get("m6_sha256") == M6_SHA256
        and p0e_score.get("m6_sha_actual") == M6_SHA256
    )
    checks["p0e_score_all_finite"] = bool(
        p0e_score.get("all_finite") is True and C.all_finite(p0e_score)
    )
    checks["p0e_score_gates_pass"] = bool(
        p0e_score.get("verdict") == "PASS"
        and p0e_score.get("all_gates") is True
        and all(bool(v) for v in p0e_score.get("gates", {}).values())
    )
    meta = p0e_score.get("cells", {})
    checks["p0e_score_cell_meta_present"] = bool(
        isinstance(meta, dict) and all(a in meta for a in ANIMALS)
    )
    meta_sha_ok = True
    meta_path_ok = True
    cell_ok = True
    cell_animal_ok = True
    cell_finite_ok = True
    cell_proto_ok = True
    for animal in ANIMALS:
        rec = meta.get(animal, {}) if isinstance(meta, dict) else {}
        rel = _cell_path(animal)
        meta_sha_ok = meta_sha_ok and (rec.get("sha256") == cell_meta[animal]["sha256"])
        meta_path_ok = meta_path_ok and (rec.get("path") == rel)
        cell = cells[animal]
        cell_ok = cell_ok and (
            cell.get("schema") == P0E_CELL_SCHEMA
            and cell.get("scored") is False
            and cell.get("promotion") == "none"
            and cell.get(dk) == C.DESIGN_DOC_SHA256
            and cell.get("protocol_sha256") == C.PROTOCOL_SHA256
            and cell.get("sim_artifact", {}).get("e4_reg_selected") == 0.01
            and cell.get("sim_artifact", {}).get("sha256")
            == "968e05185497fa01623a59bf475d5f2e077f95699199d9ea07134791af9dfba4"
        )
        cell_animal_ok = cell_animal_ok and cell.get("animal") == animal
        cell_finite_ok = cell_finite_ok and bool(
            cell.get("all_finite") is True and C.all_finite(cell)
        )
        cchecks = cell.get("checks", {})
        bool_keys = [k for k, v in cchecks.items() if isinstance(v, bool)]
        cell_proto_ok = cell_proto_ok and bool(
            all(cell.get("p0e_protocol_checks", {}).values())
            and all(cchecks[k] for k in bool_keys)
            and len(bool_keys) >= 6
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                for v in cchecks.values()
                if not isinstance(v, bool)
            )
            and all(cell.get("data_checks", {}).values())
            and all(cell.get("p1_protocol_info", {}).get("checks", {}).values())
            and cell.get("p1_protocol_info", {}).get("pass") is True
        )
    checks["p0e_cell_meta_sha_match"] = bool(meta_sha_ok)
    checks["p0e_cell_meta_path_match"] = bool(meta_path_ok)
    checks["p0e_cell_schema_flags"] = bool(cell_ok)
    checks["p0e_cell_animal_match"] = bool(cell_animal_ok)
    checks["p0e_cell_all_finite"] = bool(cell_finite_ok)
    checks["p0e_cell_checks_pass"] = bool(cell_proto_ok)
    checks["p0e_score_sha_recorded"] = bool(
        isinstance(p0e_score_sha, str) and len(p0e_score_sha) == 64
    )
    return checks


def _extract_records(
    cells: dict[str, dict],
) -> tuple[dict[str, dict[str, dict]], list[str], dict[str, dict[str, dict]]]:
    records: dict[str, dict[str, dict]] = {}
    missing: list[str] = []
    meta: dict[str, dict[str, dict]] = {}
    for animal in ANIMALS:
        records[animal] = {}
        meta[animal] = {}
        pred_models = cells[animal].get("predictive", {}).get("models", {})
        free_models = cells[animal].get("predictive", {}).get("free_generation", {})
        fit_models = cells[animal].get("fit", {}).get("models", {})
        for model in MODELS:
            rec: dict[str, float] = {}
            pred = pred_models.get(model, {})
            scopes = pred.get("scopes", {})
            all_scope = scopes.get("all", {})
            for key in PRED_SCOPE_KEYS:
                if key not in all_scope:
                    missing.append(f"{animal}.{model}.all.{key}")
                    continue
                rec[key] = float(all_scope[key])
            for scope_name in ("h4", "h8"):
                scope = scopes.get(scope_name, {})
                for key in (
                    "nll",
                    "tail_mae",
                    "tail_max_abs",
                    "cond_var_abs_err",
                    "cond_var_rel_err",
                    "cond_mean_rel_err",
                    "std_resid_sq_mean",
                    "pit_mean",
                    "pit_var",
                ):
                    k2 = f"{scope_name}_{key}"
                    if key not in scope:
                        missing.append(f"{animal}.{model}.{scope_name}.{key}")
                        continue
                    rec[k2] = float(scope[key])
            free = free_models.get(model, {})
            fm = free.get("metrics", {})
            for key in FREE_KEYS:
                if key not in fm:
                    missing.append(f"{animal}.{model}.free.{key}")
                    continue
                rec[key] = float(fm[key])
            if "tail_mae_all" in pred:  # defensive legacy key; not expected
                pass
            # A few explicitly required aliases from the P0-E cell surface.
            if "free_mean_rel_err" not in rec:
                missing.append(f"{animal}.{model}.free.free_mean_rel_err")
            records[animal][model] = rec
            method = free.get("method", {})
            fit = fit_models.get(model, {})
            meta[animal][model] = {
                "link": pred.get("link"),
                "family": pred.get("family"),
                "fit_converged": bool(fit.get("converged")) if "converged" in fit else None,
                "fit_iterations": int(fit.get("iterations", -1)) if fit else None,
                **{
                    f"free_{k}": (
                        float(method[k]) if isinstance(method.get(k), (int, float)) else method.get(k)
                    )
                    for k in FREE_META_KEYS
                },
            }
    return records, missing, meta


def _metric_checks(records: dict[str, dict[str, dict]], missing: list[str]) -> dict:
    finite = bool(C.all_finite(records))
    range_violations: list[str] = []
    nonneg_keys = set(ERROR_NONNEG_KEYS)
    for animal in ANIMALS:
        for model in MODELS:
            rec = records.get(animal, {}).get(model, {})
            for key, val in rec.items():
                if key in nonneg_keys and float(val) < 0.0:
                    range_violations.append(f"{animal}.{model}.{key}={val}")
                if key.endswith("pit_mean") or key == "pit_mean":
                    if not (0.0 <= float(val) <= 1.0):
                        range_violations.append(f"{animal}.{model}.{key}={val}")
                if key.endswith("std_resid_sq_frac_gt1") or key == "std_resid_sq_frac_gt1":
                    if not (0.0 <= float(val) <= 1.0):
                        range_violations.append(f"{animal}.{model}.{key}={val}")
    return {
        "complete": len(missing) == 0,
        "missing_count": len(missing),
        "missing": missing[:50],
        "finite": finite,
        "range_violations": range_violations[:50],
        "range_ok": len(range_violations) == 0,
        "count_animals": len(ANIMALS),
        "count_models": len(MODELS),
        "count_records": sum(len(records.get(a, {})) for a in ANIMALS),
    }


def _summary(records: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict]]:
    keys = sorted({k for a in ANIMALS for m in MODELS for k in records[a][m]})
    out: dict[str, dict[str, dict]] = {m: {} for m in MODELS}
    for model in MODELS:
        for key in keys:
            vals = [float(records[a][model][key]) for a in ANIMALS]
            out[model][key] = {
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
    return out


def _cohort_compare(
    cohort: dict[str, dict[str, dict]], p0e_score: dict
) -> tuple[bool, float, list[str]]:
    diffs: list[float] = []
    notes: list[str] = []
    p0e_cohort = p0e_score.get("cohort", {})
    for model in MODELS:
        for key, stat in cohort[model].items():
            p0e_stat = (
                p0e_cohort.get("predictive", {})
                .get(model, {})
                .get("all", {})
                .get(key)
            )
            if p0e_stat is None:
                p0e_stat = p0e_cohort.get("free", {}).get(model, {}).get(key)
            if p0e_stat is None:
                continue
            for name in ("mean", "median", "min", "max"):
                if name not in p0e_stat:
                    continue
                diff = abs(float(stat[name]) - float(p0e_stat[name]))
                diffs.append(diff)
                if diff > COHORT_COMPARE_TOL:
                    notes.append(f"{model}.{key}.{name}: {diff}")
    max_diff = float(max(diffs)) if diffs else 0.0
    return (len(notes) == 0), max_diff, notes[:20]


def _pareto_for_animal(animal: str, records: dict[str, dict[str, dict]]) -> dict:
    axes: dict[str, dict[str, float]] = {}
    for model in MODELS:
        rec = records[animal][model]
        axes[model] = {
            "nll": float(rec["nll"]),
            "tail_mae": float(rec["tail_mae"]),
            "abs_cond_var_err": abs(float(rec["cond_var_abs_err"])),
            "abs_free_fano_err": abs(float(rec["free_fano_abs_err"])),
            "free_mean_rel_err": float(rec["free_mean_rel_err"]),
        }
    dominated_by: dict[str, list[str]] = {m: [] for m in MODELS}
    for m in MODELS:
        for o in MODELS:
            if o == m:
                continue
            if all(axes[o][k] <= axes[m][k] for k in PARETO_AXES) and any(
                axes[o][k] < axes[m][k] for k in PARETO_AXES
            ):
                dominated_by[m].append(o)
    pareto_models = [m for m in MODELS if not dominated_by[m]]
    signed_fano = {
        m: {
            "free_fano_abs_err": float(records[animal][m]["free_fano_abs_err"]),
            "free_fano_signed_err": float(records[animal][m]["free_fano_signed_err"]),
            "free_fano_gen_mean": float(records[animal][m]["free_fano_gen_mean"]),
            "free_fano_emp_mean": float(records[animal][m]["free_fano_emp_mean"]),
        }
        for m in MODELS
    }
    return {
        "axes": axes,
        "pareto_models": pareto_models,
        "dominated_by": dominated_by,
        "signed_fano": signed_fano,
    }


def _compute_pareto(records: dict[str, dict[str, dict]]) -> dict[str, dict]:
    return {animal: _pareto_for_animal(animal, records) for animal in ANIMALS}


def _med(records: dict[str, dict[str, dict]], model: str, key: str) -> float:
    return float(np.median([float(records[a][model][key]) for a in ANIMALS]))


def _evaluate_candidates(
    records: dict[str, dict[str, dict]], thresholds: dict
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    e0 = "E0"
    nll_min_improved = int(thresholds["nll_min_improved_animals"])
    pit_lo, pit_hi = [float(x) for x in thresholds["pit_mean_range"]]
    for cand in CANDIDATES:
        nll_c = [float(records[a][cand]["nll"]) for a in ANIMALS]
        nll_0 = [float(records[a][e0]["nll"]) for a in ANIMALS]
        nll_med_c = float(np.median(nll_c))
        nll_med_0 = float(np.median(nll_0))
        improved_strict = [
            a
            for a in ANIMALS
            if float(records[a][cand]["nll"])
            < float(records[a][e0]["nll"]) - STRICT_IMPROVEMENT_EPS
        ]
        improved_exact = [
            a
            for a in ANIMALS
            if float(records[a][cand]["nll"]) < float(records[a][e0]["nll"])
        ]
        s_nll = bool(
            nll_med_c <= nll_med_0 + float(thresholds["nll_add"])
            and len(improved_strict) >= nll_min_improved
        )

        tail_med_c = _med(records, cand, "tail_mae")
        tail_med_0 = _med(records, e0, "tail_mae")
        tail_max_c = float(max(float(records[a][cand]["tail_max_abs"]) for a in ANIMALS))
        tail_max_0 = float(max(float(records[a][e0]["tail_max_abs"]) for a in ANIMALS))
        s_tail = bool(
            tail_med_c <= tail_med_0 + float(thresholds["tail_mae_add"])
            and tail_max_c <= float(thresholds["tail_abs_max"])
        )

        fano_med_c = _med(records, cand, "free_fano_abs_err")
        fano_med_0 = _med(records, e0, "free_fano_abs_err")
        fano_ratio_limit = float(thresholds["free_fano_ratio_max"]) * fano_med_0
        cond_med_c = _med(records, cand, "cond_var_rel_err")
        cond_med_0 = _med(records, e0, "cond_var_rel_err")
        s_var = bool(
            fano_med_c <= fano_ratio_limit
            and fano_med_c <= float(thresholds["free_fano_abs_max"])
            and cond_med_c <= cond_med_0 + float(thresholds["cond_var_err_add"])
        )

        mean_med_c = _med(records, cand, "free_mean_rel_err")
        mean_med_0 = _med(records, e0, "free_mean_rel_err")
        s_mean = bool(
            mean_med_c <= mean_med_0 + float(thresholds["free_mean_err_add"])
            and mean_med_c <= float(thresholds["free_mean_err_max"])
        )

        pit_mean_med_c = _med(records, cand, "pit_mean")
        pit_var_med_c = _med(records, cand, "pit_var")
        s_pit = bool(
            pit_lo <= pit_mean_med_c <= pit_hi
            and pit_var_med_c >= float(thresholds["pit_var_min"])
        )

        cal_finite = bool(
            all(
                math.isfinite(float(records[a][cand][k]))
                for a in ANIMALS
                for k in CALIBRATION_KEYS
            )
        )
        s_cal = bool(cal_finite)
        gate_map = {
            "S-NLL": s_nll,
            "S-TAIL": s_tail,
            "S-VAR": s_var,
            "S-MEAN": s_mean,
            "S-PIT": s_pit,
            "S-CAL": s_cal,
        }
        failed_gates = [g for g, ok in gate_map.items() if not ok]
        failed_reasons: list[str] = []
        if not s_nll:
            if nll_med_c > nll_med_0 + float(thresholds["nll_add"]):
                failed_reasons.append(
                    f"S-NLL median NLL {nll_med_c:.9g} > E0 median "
                    f"{nll_med_0:.9g}+{thresholds['nll_add']}"
                )
            if len(improved_strict) < nll_min_improved:
                failed_reasons.append(
                    f"S-NLL strict improved animals {len(improved_strict)}/6 < {nll_min_improved}"
                )
        if not s_tail:
            if tail_med_c > tail_med_0 + float(thresholds["tail_mae_add"]):
                failed_reasons.append(
                    f"S-TAIL median tail MAE {tail_med_c:.9g} > E0 median "
                    f"{tail_med_0:.9g}+{thresholds['tail_mae_add']}"
                )
            if tail_max_c > float(thresholds["tail_abs_max"]):
                failed_reasons.append(
                    f"S-TAIL max tail abs error {tail_max_c:.9g} > "
                    f"{thresholds['tail_abs_max']}"
                )
        if not s_var:
            if fano_med_c > fano_ratio_limit:
                failed_reasons.append(
                    f"S-VAR free Fano abs error median {fano_med_c:.9g} > "
                    f"{thresholds['free_fano_ratio_max']}x E0 median {fano_med_0:.9g}"
                )
            if fano_med_c > float(thresholds["free_fano_abs_max"]):
                failed_reasons.append(
                    f"S-VAR free Fano abs error median {fano_med_c:.9g} > "
                    f"{thresholds['free_fano_abs_max']}"
                )
            if cond_med_c > cond_med_0 + float(thresholds["cond_var_err_add"]):
                failed_reasons.append(
                    f"S-VAR cond var rel error median {cond_med_c:.9g} > E0 median "
                    f"{cond_med_0:.9g}+{thresholds['cond_var_err_add']}"
                )
        if not s_mean:
            if mean_med_c > mean_med_0 + float(thresholds["free_mean_err_add"]):
                failed_reasons.append(
                    f"S-MEAN free mean rel error median {mean_med_c:.9g} > E0 median "
                    f"{mean_med_0:.9g}+{thresholds['free_mean_err_add']}"
                )
            if mean_med_c > float(thresholds["free_mean_err_max"]):
                failed_reasons.append(
                    f"S-MEAN free mean rel error median {mean_med_c:.9g} > "
                    f"{thresholds['free_mean_err_max']}"
                )
        if not s_pit:
            if not (pit_lo <= pit_mean_med_c <= pit_hi):
                failed_reasons.append(
                    f"S-PIT median PIT mean {pit_mean_med_c:.9g} outside "
                    f"[{pit_lo},{pit_hi}]"
                )
            if pit_var_med_c < float(thresholds["pit_var_min"]):
                failed_reasons.append(
                    f"S-PIT median PIT variance {pit_var_med_c:.9g} < "
                    f"{thresholds['pit_var_min']}"
                )
        if not s_cal:
            failed_reasons.append("S-CAL calibration diagnostics not finite")
        out[cand] = {
            "candidate": cand,
            "baseline": e0,
            "gates": gate_map,
            "pass_vector": [g for g in gate_map if gate_map[g]],
            "all_pass": bool(all(gate_map.values())),
            "failed_gates": failed_gates,
            "failed_reasons": failed_reasons,
            "values": {
                "nll_median_candidate": nll_med_c,
                "nll_median_E0": nll_med_0,
                "nll_median_diff": nll_med_c - nll_med_0,
                "nll_add_limit": nll_med_0 + float(thresholds["nll_add"]),
                "nll_strict_improved_animals": improved_strict,
                "nll_strict_improved_count": len(improved_strict),
                "nll_exact_improved_animals": improved_exact,
                "nll_exact_improved_count": len(improved_exact),
                "nll_min_improved_required": nll_min_improved,
                "tail_mae_median_candidate": tail_med_c,
                "tail_mae_median_E0": tail_med_0,
                "tail_mae_median_diff": tail_med_c - tail_med_0,
                "tail_mae_add_limit": tail_med_0 + float(thresholds["tail_mae_add"]),
                "tail_max_abs_candidate": tail_max_c,
                "tail_max_abs_E0": tail_max_0,
                "tail_abs_max_limit": float(thresholds["tail_abs_max"]),
                "free_fano_abs_err_median_candidate": fano_med_c,
                "free_fano_abs_err_median_E0": fano_med_0,
                "free_fano_ratio_limit": fano_ratio_limit,
                "free_fano_abs_max_limit": float(thresholds["free_fano_abs_max"]),
                "free_fano_signed_err_median_candidate": _med(
                    records, cand, "free_fano_signed_err"
                ),
                "free_fano_signed_err_median_E0": _med(
                    records, e0, "free_fano_signed_err"
                ),
                "cond_var_rel_err_median_candidate": cond_med_c,
                "cond_var_rel_err_median_E0": cond_med_0,
                "cond_var_err_add_limit": cond_med_0
                + float(thresholds["cond_var_err_add"]),
                "cond_var_abs_err_median_candidate": _med(
                    records, cand, "cond_var_abs_err"
                ),
                "cond_var_abs_err_median_E0": _med(records, e0, "cond_var_abs_err"),
                "free_mean_rel_err_median_candidate": mean_med_c,
                "free_mean_rel_err_median_E0": mean_med_0,
                "free_mean_err_add_limit": mean_med_0
                + float(thresholds["free_mean_err_add"]),
                "free_mean_err_max_limit": float(thresholds["free_mean_err_max"]),
                "pit_mean_median_candidate": pit_mean_med_c,
                "pit_var_median_candidate": pit_var_med_c,
                "pit_mean_range": [pit_lo, pit_hi],
                "pit_var_min": float(thresholds["pit_var_min"]),
                "calibration_finite": cal_finite,
                "strict_improvement_eps": STRICT_IMPROVEMENT_EPS,
            },
        }
    return out


def _calibration_block(
    records: dict[str, dict[str, dict]],
    candidate_gates: dict[str, dict],
) -> dict:
    out: dict[str, dict] = {}
    for model in MODELS:
        out[model] = {}
        for animal in ANIMALS:
            out[model][animal] = {
                k: float(records[animal][model][k]) for k in CALIBRATION_KEYS
            }
    return {
        "formula": FORMULA_NOTE,
        "p0a_errata_count": "10/12 (not 12/12); CSH_ZAD_029 h4=0.8085, h8=0.8210",
        "no_single_std_resid_threshold": True,
        "diagnostics_by_model_animal": out,
        "s_cal_by_candidate": {
            m: bool(candidate_gates[m]["gates"]["S-CAL"]) for m in CANDIDATES
        },
    }


def _pareto_valid(
    pareto: dict[str, dict], records: dict[str, dict[str, dict]]
) -> bool:
    ok = True
    for animal in ANIMALS:
        if animal not in pareto:
            ok = False
            continue
        p = pareto[animal]
        if set(p.get("axes", {}).keys()) != set(MODELS):
            ok = False
        pm = p.get("pareto_models", [])
        if not isinstance(pm, list) or len(pm) == 0 or set(pm) - set(MODELS):
            ok = False
        for model in MODELS:
            if model not in p.get("dominated_by", {}):
                ok = False
        # Recompute non-domination directly from stored axes.
        axes = p.get("axes", {})
        for m in MODELS:
            dominated = any(
                o != m
                and all(axes[o][k] <= axes[m][k] for k in PARETO_AXES)
                and any(axes[o][k] < axes[m][k] for k in PARETO_AXES)
                for o in MODELS
            )
            if (m in pm) == dominated:
                ok = False
    return bool(ok)


def cmd_check(_args: argparse.Namespace) -> None:
    proto, info = C.verify_protocol()
    p0f = _p0f_protocol_checks(proto)
    p0e_score, p0e_score_sha, cells, cell_meta = _load_p0e_inputs()
    data = _data_checks(p0e_score, p0e_score_sha, cells, cell_meta, proto)
    out = {
        "protocol_pass": bool(info["pass"]),
        "protocol_info": info,
        "p0f_checks": p0f,
        "p0f_pass": bool(all(p0f.values())),
        "m6_sha_actual": C.sha_file(M6_PATH),
        "m6_sha_match": C.sha_file(M6_PATH) == M6_SHA256,
        "p0e_score_present": (ROOT / P0E_SCORE_PATH).is_file(),
        "p0e_score_sha256": p0e_score_sha,
        "p0e_cells_present": all((ROOT / cell_meta[a]["path"]).is_file() for a in ANIMALS),
        "p0e_data_checks": data,
        "p0e_data_pass": bool(all(data.values())),
    }
    C.require(
        out["protocol_pass"]
        and out["p0f_pass"]
        and out["m6_sha_match"]
        and out["p0e_score_present"]
        and out["p0e_cells_present"]
        and out["p0e_data_pass"],
        f"P0-F check failed: {out}",
    )
    print(json.dumps(C.json_native(out), indent=1, sort_keys=True, allow_nan=False))


def cmd_aggregate(_args: argparse.Namespace) -> None:
    t0 = time.time()
    proto, proto_info = C.verify_protocol()
    dk = _design_key(proto)
    p0f_checks = _p0f_protocol_checks(proto)
    p0f_proto_ok = bool(proto_info.get("pass") is True and all(p0f_checks.values()))
    p0e_score, p0e_score_sha, cells, cell_meta = _load_p0e_inputs()
    data_checks = _data_checks(p0e_score, p0e_score_sha, cells, cell_meta, proto)
    records, missing, meta = _extract_records(cells)
    C.require(not missing, f"missing P0-E metrics: {missing[:10]}")
    metric_checks = _metric_checks(records, missing)
    C.require(metric_checks["finite"], "non-finite P0-E metric")
    cohort = _summary(records)
    cohort_ok, cohort_max_diff, cohort_notes = _cohort_compare(cohort, p0e_score)
    pareto = _compute_pareto(records)
    candidate_gates = _evaluate_candidates(records, THRESHOLDS)
    # Deterministic recomputation for G-REPRO.
    pareto_again = _compute_pareto(records)
    candidate_gates_again = _evaluate_candidates(records, THRESHOLDS)
    repro_gates_ok = _canonical(candidate_gates) == _canonical(candidate_gates_again)
    repro_pareto_ok = _canonical(pareto) == _canonical(pareto_again)
    pareto_valid = _pareto_valid(pareto, records)
    any_candidate_pass = bool(any(candidate_gates[m]["all_pass"] for m in CANDIDATES))
    proto_all = bool(
        p0f_proto_ok
        and C.sha_file(M6_PATH) == M6_SHA256
        and p0e_score.get(dk) == C.DESIGN_DOC_SHA256
    )
    data_all = bool(all(data_checks.values()))
    metric_all = bool(
        metric_checks["complete"]
        and metric_checks["finite"]
        and metric_checks["range_ok"]
        and metric_checks["count_records"] == len(ANIMALS) * len(MODELS)
    )
    repro_ok = bool(
        repro_gates_ok
        and repro_pareto_ok
        and cohort_ok
        and all(data_checks.get(k, False) for k in ("m6_sha_match",))
    )

    # Evaluate G-FIN on all content excluding the gate vector itself.
    pre_finite_payload = {
        "records": records,
        "meta": meta,
        "cohort": cohort,
        "pareto": pareto,
        "candidate_gates": candidate_gates,
        "calibration": _calibration_block(records, candidate_gates),
        "metric_checks": metric_checks,
        "data_checks": data_checks,
        "p0f_checks": p0f_checks,
    }
    finite_all = bool(C.all_finite(pre_finite_payload))
    gates = {
        "G-PROTO": bool(proto_all),
        "G-DATA": bool(data_all),
        "G-METRIC": bool(metric_all),
        "G-PARETO": bool(pareto_valid and repro_pareto_ok),
        "G-GATE": bool(any_candidate_pass),
        "G-REPRO": bool(repro_ok),
        "G-FIN": bool(finite_all),
    }
    all_gates = bool(all(gates.values()))
    verdict = "PASS" if all_gates else "FAIL"
    pass_vector = {m: bool(candidate_gates[m]["all_pass"]) for m in CANDIDATES}
    accepted = [m for m in CANDIDATES if candidate_gates[m]["all_pass"]]

    doc = _base_doc(SCHEMA_SCORE)
    doc.update(
        {
            "protocol_info": C.json_native(proto_info),
            "p0f_protocol_checks": p0f_checks,
            "thresholds": {k: v for k, v in THRESHOLDS.items()},
            "thresholds_source": C.PROTOCOL_PATH,
            "thresholds_sha256": C.PROTOCOL_SHA256,
            "pareto": {
                "axes": list(PARETO_AXES),
                "directions": {
                    "nll": "lower_better",
                    "tail_mae": "lower_better",
                    "abs_cond_var_err": "lower_better",
                    "abs_free_fano_err": "lower_better",
                    "free_mean_rel_err": "lower_better",
                },
                "direction_disclosure": (
                    "Design text writes 'free Fano error↑' while the pre-registered "
                    "protocol axis key is abs_free_fano_err (an absolute error); "
                    "this gate uses abs(free_fano_abs_err) with lower-better direction "
                    "and also reports signed Fano differences. No weighted total score "
                    "is computed; a single-dimension degradation cannot be hidden."
                ),
                "by_animal": pareto,
                "validation": {
                    "valid": bool(pareto_valid),
                    "recompute_equal": bool(repro_pareto_ok),
                },
            },
            "inputs": {
                "p0e_score": {
                    "path": P0E_SCORE_PATH,
                    "sha256": p0e_score_sha,
                    "schema": p0e_score.get("schema"),
                    "all_gates": p0e_score.get("all_gates"),
                    "verdict": p0e_score.get("verdict"),
                },
                "p0e_cells": cell_meta,
                "p0e_read_only": True,
            },
            "animals": list(ANIMALS),
            "models": list(MODELS),
            "candidates": list(CANDIDATES),
            "per_animal": {
                a: {
                    m: {
                        "metrics": records[a][m],
                        "meta": meta[a][m],
                    }
                    for m in MODELS
                }
                for a in ANIMALS
            },
            "cohort": cohort,
            "metric_checks": metric_checks,
            "data_checks": data_checks,
            "candidate_gates": candidate_gates,
            "pass_vector": pass_vector,
            "accepted_candidates": accepted,
            "accepted_any": bool(any_candidate_pass),
            "calibration": _calibration_block(records, candidate_gates),
            "cohort_recompute": {
                "p0e_score_cohort_match": bool(cohort_ok),
                "max_abs_diff": float(cohort_max_diff),
                "diff_notes": cohort_notes,
            },
            "gate_definitions": {
                "G-PROTO": "frozen protocol/design/M6 checks pass; thresholds match protocol",
                "G-DATA": "P0-E score/cells present, SHAs match, finite, protocol checks pass, P0-E gates PASS",
                "G-METRIC": "all required P0-E metrics present, finite, and in valid ranges",
                "G-PARETO": "five-axis per-animal Pareto sets valid and deterministic (no weighted total)",
                "G-GATE": "at least one candidate satisfies all pre-registered S-NLL/S-TAIL/S-VAR/S-MEAN/S-PIT/S-CAL gates",
                "G-REPRO": "candidate gates, Pareto sets, and cohort summary deterministically recompute from P0-E cells",
                "G-FIN": "all emitted values finite",
            },
            "evaluation_layers": {
                "conditional_mean": ["mse", "poisson_deviance", "cond_mean_rel_err", "cond_mean_abs_err_max"],
                "marginal_probability": ["nll", "pit_mean", "pit_var", "pit_ks", "count_quantile_abs_err"],
                "conditional_variance": ["cond_var_abs_err", "cond_var_rel_err", "std_resid_sq_mean", "std_resid_sq_frac_gt1", "mean_bias_mean", "mean_bias_abs_max"],
                "tails": ["tail_mae", "tail_max_abs"],
                "joint_dependence": ["free_lag1_abs_err", "free_cov_rel_frob", "free_corr_rel_frob", "free_psd_eig_log_mae", "free_psd_matrix_log_rel_frob", "free_psd_log_spectral_mae"],
                "free_generation": ["free_mean_rel_err", "free_fano_abs_err", "free_fano_signed_err", "free_fano_gen_mean", "free_fano_emp_mean", "free_lag1_abs_err", "free_cov_rel_frob", "free_corr_rel_frob", "free_psd_log_spectral_mae"],
                "numerical_stability": ["P0-E checks all finite/monotone/repro/causal", "P0-F G-FIN", "P0-F G-REPRO"],
                "calibration": list(CALIBRATION_KEYS),
            },
            "disclosures": {
                "nll_strict_improvement_tolerance": STRICT_IMPROVEMENT_EPS,
                "nll_single_metric_promotion_forbidden": True,
                "thresholds_frozen_no_post_hoc_adjustment": True,
                "fano_direction": (
                    "protocol axis key abs_free_fano_err used lower-better; "
                    "signed free_fano_signed_err also recorded per animal/model"
                ),
                "p0a_errata_applied": FORMULA_NOTE,
                "same_animals_not_independent_replication": True,
                "p1_joint_fit_hold": {
                    "real_panel_joint_fit_authorized": False,
                    "real_panel_joint_fit_executed": False,
                },
                "p0e_poisson_tail_fix_note": (
                    "P0-E Poisson tail now uses gammainc(thr, lam)=P(Y>=thr); "
                    "P0-D frozen archive used gammaincc(k, lam)=P(Y<=k-1) and is "
                    "not modified or rerun; P0-F consumes P0-E cells only."
                ),
            },
            "checks": {
                "proto_all": proto_all,
                "data_all": data_all,
                "metric_all": metric_all,
                "pareto_valid": pareto_valid,
                "any_candidate_pass": any_candidate_pass,
                "repro_gates_ok": repro_gates_ok,
                "repro_pareto_ok": repro_pareto_ok,
                "cohort_ok": cohort_ok,
                "finite_all": finite_all,
                "p0f_protocol_checks_pass": bool(all(p0f_checks.values())),
            },
            "gates": gates,
            "all_gates": all_gates,
            "verdict": verdict,
            "scoring": {
                "scored": False,
                "promotion": "none",
                "note": (
                    "P0-F is a pre-registered multi-metric non-inferiority/Pareto "
                    "acceptance audit; no weighted total score and no promotion"
                ),
            },
            "seconds": float(time.time() - t0),
        }
    )
    doc["all_finite"] = bool(C.all_finite(doc))
    C.require(doc["all_finite"], "P0-F score output non-finite")
    C.write_json(SCORE_PATH, doc)
    print(
        json.dumps(
            {
                "score_path": SCORE_PATH,
                "sha256": C.sha_file(SCORE_PATH),
                "gates": gates,
                "all_gates": all_gates,
                "verdict": verdict,
                "pass_vector": pass_vector,
                "accepted_candidates": accepted,
                "cohort_recompute_max_abs_diff": cohort_max_diff,
                "seconds": doc["seconds"],
            },
            indent=1,
            sort_keys=True,
        )
    )


def cmd_validate(_args: argparse.Namespace) -> None:
    proto, proto_info = C.verify_protocol()
    dk = _design_key(proto)
    p0f_checks = _p0f_protocol_checks(proto)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    score_path = ROOT / SCORE_PATH
    checks["score_present"] = bool(score_path.is_file())
    score = C.load_json(SCORE_PATH) if checks["score_present"] else {}
    details["score_sha256"] = C.sha_file(SCORE_PATH) if checks["score_present"] else None
    checks["score_schema"] = score.get("schema") == SCHEMA_SCORE
    checks["score_scored_false"] = score.get("scored") is False
    checks["score_promotion_none"] = score.get("promotion") == "none"
    checks["design_sha"] = score.get(dk) == C.DESIGN_DOC_SHA256
    checks["protocol_sha"] = score.get("protocol_sha256") == C.PROTOCOL_SHA256
    checks["m6_frozen"] = bool(
        C.sha_file(M6_PATH) == M6_SHA256
        and score.get("m6_sha256") == M6_SHA256
        and score.get("m6_sha_actual") == M6_SHA256
    )
    checks["score_finite"] = bool(
        score.get("all_finite") is True and C.all_finite(score)
    )
    checks["proto_checks_pass"] = bool(
        proto_info.get("pass") is True and all(p0f_checks.values())
    )
    checks["thresholds_match_protocol"] = bool(
        score.get("thresholds") == THRESHOLDS
        and score.get("pareto", {}).get("axes") == list(PARETO_AXES)
    )
    try:
        p0e_score, p0e_score_sha, cells, cell_meta = _load_p0e_inputs()
        data = _data_checks(p0e_score, p0e_score_sha, cells, cell_meta, proto)
        details["p0e_score_sha256"] = p0e_score_sha
        details["p0e_data_checks"] = data
        checks["p0e_data_pass"] = bool(all(data.values()))
        inputs = score.get("inputs", {})
        checks["p0e_score_sha_match"] = bool(
            inputs.get("p0e_score", {}).get("sha256") == p0e_score_sha
        )
        rec_cells = inputs.get("p0e_cells", {})
        checks["p0e_cell_shas_match"] = bool(
            all(
                rec_cells.get(a, {}).get("sha256") == cell_meta[a]["sha256"]
                and rec_cells.get(a, {}).get("path") == cell_meta[a]["path"]
                for a in ANIMALS
            )
        )
    except Exception as exc:  # pragma: no cover - defensive validation reporting
        checks["p0e_data_pass"] = False
        checks["p0e_score_sha_match"] = False
        checks["p0e_cell_shas_match"] = False
        details["p0e_load_error"] = repr(exc)
    checks["gate_keys"] = set(score.get("gates", {}).keys()) == set(P0F_GATES)
    gates = score.get("gates", {})
    checks["gate_vector_consistent"] = bool(
        score.get("all_gates") is all(bool(v) for v in gates.values())
        and (
            (score.get("all_gates") is True and score.get("verdict") == "PASS")
            or (score.get("all_gates") is False and score.get("verdict") == "FAIL")
        )
    )
    try:
        per_animal = score.get("per_animal", {})
        records = {
            a: {m: per_animal[a][m]["metrics"] for m in MODELS} for a in ANIMALS
        }
        recomputed_gates = _evaluate_candidates(records, THRESHOLDS)
        recomputed_pareto = _compute_pareto(records)
        score_cg = score.get("candidate_gates", {})
        checks["candidate_gates_recompute"] = bool(
            _canonical(recomputed_gates) == _canonical(score_cg)
        )
        score_pareto = score.get("pareto", {}).get("by_animal", {})
        checks["pareto_recompute"] = bool(
            _canonical(recomputed_pareto) == _canonical(score_pareto)
        )
        checks["pass_vector_consistent"] = bool(
            score.get("pass_vector")
            == {
                m: bool(score_cg.get(m, {}).get("all_pass")) for m in CANDIDATES
            }
        )
        checks["accepted_candidates_consistent"] = bool(
            score.get("accepted_candidates")
            == [m for m in CANDIDATES if bool(score_cg.get(m, {}).get("all_pass"))]
        )
        checks["g_gate_consistent"] = bool(
            bool(gates.get("G-GATE"))
            == any(bool(score_cg.get(m, {}).get("all_pass")) for m in CANDIDATES)
        )
        details["recompute_note"] = (
            "candidate gates and Pareto sets recomputed from score per_animal metrics"
        )
    except Exception as exc:  # pragma: no cover - defensive validation reporting
        checks["candidate_gates_recompute"] = False
        checks["pareto_recompute"] = False
        checks["pass_vector_consistent"] = False
        checks["accepted_candidates_consistent"] = False
        checks["g_gate_consistent"] = False
        details["recompute_error"] = repr(exc)
    checks["calibration_formula_present"] = bool(
        isinstance(score.get("calibration", {}).get("formula"), str)
        and "P0-A errata" in score.get("calibration", {}).get("formula", "")
    )
    checks["scope_hold_flags"] = bool(
        score.get("scope", {}).get("real_panel_joint_fit_authorized") is False
        and score.get("scope", {}).get("real_panel_joint_fit_executed") is False
    )
    checks["scoring_flags"] = bool(
        score.get("scoring", {}).get("scored") is False
        and score.get("scoring", {}).get("promotion") == "none"
    )
    doc = _base_doc(SCHEMA_VALID)
    doc.update(
        {
            "checks": checks,
            "pass": bool(all(checks.values())),
            "details": details,
            "verdict": score.get("verdict"),
            "validation_note": (
                "validation checks structure/SHA/finite/input provenance/gate and "
                "Pareto recomputation consistency; score verdict may be FAIL and "
                "G-GATE may be false when no candidate passes all pre-specified gates"
            ),
            "score_path": SCORE_PATH,
            "p0e_score_path": P0E_SCORE_PATH,
            "all_finite": bool(C.all_finite(checks)),
        }
    )
    C.require(doc["all_finite"], "P0-F validation output non-finite")
    C.write_json(VALID_PATH, doc)
    print(
        json.dumps(
            {
                "validation_path": VALID_PATH,
                "pass": doc["pass"],
                "checks": checks,
                "sha256": C.sha_file(VALID_PATH),
            },
            indent=1,
            sort_keys=True,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="P0-F multi-metric acceptance gate runner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("aggregate").set_defaults(func=cmd_aggregate)
    sub.add_parser("validate").set_defaults(func=cmd_validate)
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

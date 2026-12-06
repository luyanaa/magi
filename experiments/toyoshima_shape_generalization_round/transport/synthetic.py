from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")

import numpy as np

from experiments.toyoshima_residual_cards import baseline
from experiments.toyoshima_residual_cards.shape import model as shape_model
from experiments.toyoshima_mode_transition_round import data as old_data
from experiments.toyoshima_residual_cards import synthetic as old_synthetic
from experiments.toyoshima_shape_generalization_round.matched_eta import matched_eta as matched
from experiments.toyoshima_shape_generalization_round.transport import transport

REPO_ROOT = transport.REPO_ROOT
CARD_DIR = transport.CARD_DIR
EXPECTATIONS_PATH = CARD_DIR / "smoke_expectations.json"
ARCHIVE_DIR = CARD_DIR / "synthetic_smoke_attempt5"
THREAD_ENV_KEYS = (
    "PYTHONDONTWRITEBYTECODE", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
    "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
)


class SyntheticSmokeError(transport.TransportError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _write_text_exclusive(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(value.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    matched.write_json_exclusive(path, payload)


def _json_hash(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def synthetic_dataset(*, seed: int = 13, windows: int = 12) -> dict[str, Any]:
    dataset = old_synthetic.dataset(per_an=10, windows=windows, seed=seed, strata=("0", "1"))
    tables = dataset["tables"]
    drop_record = "ra1_9"
    if drop_record not in tables["supported"]:
        raise SyntheticSmokeError("synthetic_roster_fixture_mismatch", "Synthetic fixture did not contain the expected extra AN1 record")
    tables["supported"] = [record for record in tables["supported"] if record != drop_record]
    tables["cohort"] = [record for record in tables["cohort"] if record != drop_record]
    for field in ("animals", "anesthesia", "unit_of", "geometry", "transition_counts", "records"):
        tables[field].pop(drop_record, None)
    dataset["states"].pop(drop_record, None)
    for record in tables["supported"]:
        original_animal = str(tables["animals"][record])
        stratum, raw_index = original_animal[1:].split("_")
        index = int(raw_index)
        physical = "15" if index == 0 else "17" if index == 1 else str((100 if stratum == "0" else 200) + index)
        anesthesia = str(tables["anesthesia"][record])
        tables["animals"][record] = physical
        tables["unit_of"][record] = f"{physical}|{anesthesia}"
        dataset["states"][record]["animal"] = physical
        dataset["states"][record]["unit"] = tables["unit_of"][record]
    dataset["rows"] = old_data.build_design_rows(tables, dataset["states"])
    rows_by_record: dict[str, list[int]] = {}
    for index, row in enumerate(dataset["rows"]):
        rows_by_record.setdefault(str(row["record_id"]), []).append(index)
    dataset["rows_by_record"] = rows_by_record
    unit_of = tables["unit_of"]
    animals_per_unit = Counter(unit_of[record] for record in tables["supported"])
    units_per_animal: dict[str, set[str]] = {}
    for record in tables["supported"]:
        units_per_animal.setdefault(str(tables["animals"][record]), set()).add(str(unit_of[record]))
    weights = {}
    for record in tables["supported"]:
        animal = str(tables["animals"][record])
        unit = str(unit_of[record])
        row_count = len(rows_by_record[record])
        weights[str(record)] = 1.0 / (17.0 * len(units_per_animal[animal]) * animals_per_unit[unit] * row_count)
    dataset["target_row_weight"] = weights
    identity = {"fixture": "toyoshima-transport-full-reduced-dual-an", "seed": int(seed), "windows": int(windows), "supported": list(tables["supported"]), "physical_animal_by_record": {record: tables["animals"][record] for record in tables["supported"]}}
    dataset["input_identity"] = "synthetic-transport-" + _json_hash(identity)
    dataset["artifact_mode"] = "synthetic_only"
    return dataset


def _target_unit(dataset: Mapping[str, Any], unit: str) -> dict[str, Any]:
    groups = transport._unit_groups(dataset)
    if unit not in groups:
        raise SyntheticSmokeError("synthetic_target_unit_missing", "Required dual-AN target unit is missing", {"unit": unit})
    return groups[unit]


def _max_abs(left: Any, right: Any) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return math.inf
    if not a.size:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _ensure(name: str, condition: bool, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"name": name, "status": "passed" if condition else "failed", "details": dict(details or {})}


def _raw_nll2_independent(fit: Any, features: Any, error: Any) -> float:
    x = np.asarray(features, dtype=np.float64).reshape(1, -1)
    e = np.asarray(error, dtype=np.float64).reshape(1, -1)
    x_z = fit.feature.transform(x)
    e_z = e / fit.output_scale[None, :]
    gate_log = np.column_stack([
        math.log(float(fit.pi[k])) + shape_model._log_normal(x_z, fit.mu_x[k], fit.cov_xx[k])
        for k in range(fit.components)
    ])
    gate_log = gate_log - shape_model._logsumexp(gate_log, axis=1)[:, None]
    error_log = np.column_stack([
        shape_model._log_normal(e_z, np.zeros(fit.cov_ee[k].shape[0], dtype=np.float64), fit.cov_ee[k])
        for k in range(fit.components)
    ])
    raw_log_density = shape_model._logsumexp(gate_log + error_log, axis=1) - float(np.sum(np.log(fit.output_scale)))
    return -0.5 * float(raw_log_density[0])


def _direct_row_loss(dataset: Mapping[str, Any], unit: str, row_index: int,
                     context: Mapping[str, Any], arm: str, row_value: Mapping[str, Any]) -> float:
    fit = context["models"][arm]
    feature = np.asarray(row_value[arm], dtype=np.float64)
    error = np.asarray(row_value["error"], dtype=np.float64)
    actual = float(np.asarray(fit.nll(feature[None, :], error[None, :])).reshape(-1)[0])
    independent = _raw_nll2_independent(fit, feature, error)
    if abs(actual - independent) > 1e-10:
        raise SyntheticSmokeError("raw_jacobian_check_failed", "Raw NLL2 differs from the explicit density-plus-output-Jacobian computation", {"unit": unit, "row_index": row_index, "arm": arm, "actual": actual, "independent": independent})
    return independent


def _check_source_weight_and_models(dataset: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    problems = []
    max_sum_error = 0.0
    max_mass_error = 0.0
    max_scaler_error = 0.0
    for key, context in state["source_pool_contexts"].items():
        stack = context.get("stack") or {}
        if stack.get("status") != "ok":
            problems.append({"source_pool": key, "status": stack.get("status")})
            continue
        max_sum_error = max(max_sum_error, abs(float(stack["weight_sum"]) - 1.0), abs(float(stack["unnormalized_weight_sum"]) - 1.0))
        d = len(context["pool_animals"])
        for animal, detail in stack["animals"].items():
            max_mass_error = max(max_mass_error, abs(float(detail["raw_weight_sum"]) - 1.0 / d))
            for record in detail["source_records"]:
                unit = str(dataset["tables"]["unit_of"][record])
                unit_record_count = sum(1 for rid in dataset["tables"]["supported"] if str(dataset["tables"]["unit_of"][rid]) == unit)
                rows_in_record = len(dataset["rows_by_record"][record])
                expected = 1.0 / (d * unit_record_count * rows_in_record)
                actual = float(detail["raw_weight_by_record"][record])
                max_mass_error = max(max_mass_error, abs(actual - expected * rows_in_record))
        for item in context.get("model_records", {}).values():
            check = item.get("scaling_verification") or {}
            if check.get("status") != "verified":
                problems.append({"source_pool": key, "fit_identity": item.get("fit_identity"), "status": check.get("status")})
                continue
            max_scaler_error = max(max_scaler_error, float(check.get("mean_max_abs", 0.0)), float(check.get("scale_max_abs", 0.0)), float(check.get("rms_max_abs", 0.0)))
    return {"status": "passed" if not problems and max_sum_error <= 1e-12 and max_mass_error <= 1e-12 and max_scaler_error <= 1e-12 else "failed", "max_normalized_weight_sum_error": max_sum_error, "max_per_animal_weight_mass_error": max_mass_error, "max_scaler_rms_error": max_scaler_error, "problems": problems}


def _scenario_checks(dataset: dict[str, Any], result: Mapping[str, Any],
                     output_dir: Path, cache_dir: Path) -> dict[str, Any]:
    results = result["results"]
    state = result["state"]
    contexts = state["source_pool_contexts"]
    groups = state["groups"]
    checks: list[dict[str, Any]] = []
    support = results["support"]
    top_policies = [context["policy"] for context in contexts.values()]
    full_policies = [policy for policy in top_policies if policy.get("pool_kind") == "transport_full_source"]
    reduced_policies = [policy for policy in top_policies if policy.get("pool_kind") != "transport_full_source" and policy.get("status") == "ok"]
    checks.append(_ensure("registered_support_and_six_source_roles", len(results["rows"]) == len(dataset["rows"]) == 114 and len(groups) == 19 and support["physical_animal_count"] == 17 and len(contexts) == 6 and len(full_policies) == 2 and len(reduced_policies) == 4 and results["status"] == "scored", {"rows": len(results["rows"]), "units": len(groups), "physical_animals": support["physical_animal_count"], "source_pools": len(contexts), "full_policy_adapters": len(full_policies), "reduced_policies": len(reduced_policies), "result_status": results["status"]}))
    exclusion_problems = []
    overlap_units = ("15|0", "15|1", "17|0", "17|1")
    for unit in overlap_units:
        unit_info = groups[unit]
        source_an, pool, overlap = transport._source_pool(dataset, unit_info["anesthesia"], unit_info["animal"])
        context = contexts[(source_an, pool)]
        record_ids = list(unit_info["records"])
        if not overlap or unit_info["animal"] in context["pool_animals"] or any(record_id == unit_info["animal"] for record_id in record_ids):
            exclusion_problems.append({"unit": unit, "source_anesthesia": source_an, "pool": list(pool), "record_ids": record_ids})
    checks.append(_ensure("physical_15_17_dual_an_source_exclusion", not exclusion_problems, {"units": list(overlap_units), "problems": exclusion_problems}))
    source_fit_problems = []
    for (source_an, pool), policy in state["policy_memo"].items.items():
        if str(policy.get("anesthesia")) != str(source_an):
            source_fit_problems.append({"pool": list(pool), "requested_an": source_an, "policy_an": policy.get("anesthesia")})
        for record_id in baseline.old_data.pool_records(dataset["tables"], source_an, list(pool)):
            if str(dataset["tables"]["anesthesia"][record_id]) != str(source_an):
                source_fit_problems.append({"pool": list(pool), "record_id": record_id, "record_an": dataset["tables"]["anesthesia"][record_id]})
    checks.append(_ensure("source_only_policy_domain", not source_fit_problems, {"problems": source_fit_problems, "policy_count": len(state["policy_memo"].items)}))
    eta_problems = []
    for unit, rows in _rows_by_unit(results["rows"]).items():
        for row in rows:
            key = (str(row["source_anesthesia"]), tuple(row["source_pool_animals"]))
            expected_eta = contexts[key].get("eta_shape")
            if row.get("eta_shape_X0") != row.get("eta_shape_X1") or row.get("eta_shape_X0") != expected_eta:
                eta_problems.append({"unit": unit, "row_index": row["row_index"], "expected_eta": expected_eta, "eta_X0": row.get("eta_shape_X0"), "eta_X1": row.get("eta_shape_X1")})
    checks.append(_ensure("one_source_selected_eta_for_both_arms", not eta_problems and all(context.get("eta_shape") is not None for context in contexts.values()), {"problems": eta_problems, "etas_by_source_pool": {str(key): context.get("eta_shape") for key, context in contexts.items()}}))
    weight_check = _check_source_weight_and_models(dataset, state)
    checks.append(_ensure("source_weights_scalers_and_rms", weight_check["status"] == "passed", weight_check))

    target_unit = "15|0"
    unit_info = _target_unit(dataset, target_unit)
    source_an, pool, _overlap = transport._source_pool(dataset, unit_info["anesthesia"], unit_info["animal"])
    context = contexts[(source_an, pool)]
    baseline_rows = {int(row["row_index"]): row for row in results["rows"] if row["unit"] == target_unit}
    first_index = min(baseline_rows)
    first = baseline_rows[first_index]
    direct_mean = baseline.predict_rows(dataset, unit_info["anesthesia"], unit_info["animal"], context["policy"])
    direct_pos = {int(index): pos for pos, index in enumerate(direct_mean["indices"])}[first_index]
    mean_difference = _max_abs(first["mP_source"], direct_mean["full_mean"][direct_pos])
    # Use a large observed-prefix intervention to prove predictions condition on this target's own prefix.
    prefix_changed = copy.deepcopy(dataset)
    record_id = unit_info["records"][0]
    current = int(dataset["rows"][first_index]["current"])
    prefix_changed["states"][record_id]["Z"][:current + 1] += 7.0
    prefix_changed["rows"] = old_data.build_design_rows(prefix_changed["tables"], prefix_changed["states"])
    prefix_changed["rows_by_record"] = {}
    for index, row in enumerate(prefix_changed["rows"]):
        prefix_changed["rows_by_record"].setdefault(str(row["record_id"]), []).append(index)
    prefix_rows = transport._target_unit_prediction(prefix_changed, target_unit, unit_info, context)
    prefix_first = next(row for row in prefix_rows if int(row["row_index"]) == first_index)
    prefix_direct = baseline.predict_rows(prefix_changed, unit_info["anesthesia"], unit_info["animal"], context["policy"])
    prefix_direct_pos = {int(index): pos for pos, index in enumerate(prefix_direct["indices"])}[first_index]
    prefix_mean_error = _max_abs(prefix_first["mP_source"], prefix_direct["full_mean"][prefix_direct_pos])
    prefix_g_expected = baseline.old_background.prefix_background(context["policy"]["nuisance"], prefix_changed["states"][record_id]["Z"], [prefix_changed["rows"][first_index]["prefix_count"]])
    prefix_g_error = _max_abs(prefix_direct["g"][prefix_direct_pos], prefix_g_expected[0])
    prefix_feature_change = max(_max_abs(first["X0"], prefix_first["X0"]), _max_abs(first["X1"], prefix_first["X1"]))
    prefix_label_change = _max_abs(first["Y"], prefix_first["Y"])
    prefix_delta = _max_abs(first["mP_source"], prefix_first["mP_source"])
    prefix_check = mean_difference <= 1e-12 and prefix_mean_error <= 1e-12 and prefix_g_error <= 1e-12 and prefix_feature_change > 1e-8 and prefix_label_change <= 1e-12 and first["eta_shape_X0"] == first["eta_shape_X1"]
    checks.append(_ensure("own_prefix_conditioning_and_shared_mean", prefix_check, {"baseline_mean_reconstruction_max_abs": mean_difference, "prefix_mean_reconstruction_max_abs": prefix_mean_error, "prefix_G_reconstruction_max_abs": prefix_g_error, "own_prefix_feature_change_max_abs": prefix_feature_change, "own_prefix_mP_change_max_abs": prefix_delta, "prefix_label_change_max_abs": prefix_label_change, "eta_shape_X0": first["eta_shape_X0"], "eta_shape_X1": first["eta_shape_X1"]}))

    future_changed = copy.deepcopy(dataset)
    old_synthetic.set_animal_targets(future_changed, "15", 8.0, anesthesia="0")
    future_rows = transport._target_unit_prediction(future_changed, target_unit, unit_info, context)
    future_first = next(row for row in future_rows if int(row["row_index"]) == first_index)
    forecast_difference = max(_max_abs(first["mP_source"], future_first["mP_source"]), _max_abs(first["X0"], future_first["X0"]), _max_abs(first["X1"], future_first["X1"]))
    score_change = abs(float(first["nll2_X1"]) - float(future_first["nll2_X1"]))
    direct_loss = _direct_row_loss(future_changed, target_unit, first_index, context, "X1", future_first)
    score_recompute_error = abs(float(future_first["nll2_X1"]) - direct_loss)
    checks.append(_ensure("future_label_score_recomputation_without_forecast_change", forecast_difference <= 1e-12 and score_change > 1e-8 and score_recompute_error <= 1e-10, {"forecast_feature_mean_max_abs_difference": forecast_difference, "X1_score_change": score_change, "direct_raw_nll2_max_abs_difference": score_recompute_error}))

    suffix_changed = copy.deepcopy(dataset)
    old_synthetic.corrupt_window(suffix_changed, "15", windows := int(suffix_changed["states"][record_id]["Z"].shape[0]) - 1, anesthesia="0")
    suffix_rows = transport._target_unit_prediction(suffix_changed, target_unit, unit_info, context)
    suffix_first = next(row for row in suffix_rows if int(row["row_index"]) == first_index)
    suffix_difference = max(_max_abs(first["mP_source"], suffix_first["mP_source"]), _max_abs(first["X0"], suffix_first["X0"]), _max_abs(first["X1"], suffix_first["X1"]))
    suffix_score_difference = abs(float(first["nll2_X1"]) - float(suffix_first["nll2_X1"]))
    checks.append(_ensure("later_post_label_suffix_invariance", suffix_difference <= 1e-12 and suffix_score_difference <= 1e-10 and windows > 6, {"window_mutated": windows, "feature_mean_max_abs_difference": suffix_difference, "raw_nll2_max_abs_difference": suffix_score_difference}))

    missing_changed = copy.deepcopy(dataset)
    missing_index = old_synthetic.mark_missing_target(missing_changed, "15", anesthesia="0")
    missing_rows = transport._target_unit_prediction(missing_changed, target_unit, unit_info, context)
    missing_row = next(row for row in missing_rows if int(row["row_index"]) == missing_index)
    missing_forecast_difference = _max_abs(baseline_rows[missing_index]["mP_source"], missing_row["mP_source"])
    combined_rows = [row for row in results["rows"] if row["unit"] != target_unit] + missing_rows
    missing_results = transport._build_results(missing_changed, combined_rows, results["support"], state["source_pool_summaries"], [])
    fixed_mass = float(missing_results["primary_delta_X1_minus_X0"]["weight_sum"])
    checks.append(_ensure("missing_label_keeps_forecast_and_fixed_support", missing_forecast_difference <= 1e-12 and missing_row["nll2_X0"] is None and missing_row["nll2_X1"] is None and missing_results["status"] == "support_unavailable" and missing_results["primary_delta_X1_minus_X0"]["value"] is None and abs(fixed_mass - 1.0) <= 1e-12 and missing_results["global_original_weighted_scores"]["delta_X1_minus_X0"]["status"] == "support_unavailable_no_renormalization", {"missing_row_index": missing_index, "forecast_mean_difference": missing_forecast_difference, "registered_global_weight_mass": fixed_mass, "primary_status": missing_results["primary_delta_X1_minus_X0"]["status"]}))

    raw_jacobian_checks = []
    for arm in ("X0", "X1"):
        direct = _direct_row_loss(dataset, target_unit, first_index, context, arm, first)
        observed = float(first[f"nll2_{arm}"])
        raw_jacobian_checks.append(abs(direct - observed))
    checks.append(_ensure("raw_density_jacobian", max(raw_jacobian_checks) <= 1e-10, {"arm_nll2_max_abs_difference": max(raw_jacobian_checks), "raw_scale_log_jacobian": float(np.sum(np.log(context["models"]["X1"].output_scale))) }))

    # Refit the entire synthetic policy on a changed target domain with a distinct input identity.
    # Source AN1 laws must be numerically unchanged because AN0 labels are not source fit data for AN1.
    target_domain_changed = copy.deepcopy(dataset)
    for row in target_domain_changed["rows"]:
        rid = str(row["record_id"])
        if str(target_domain_changed["tables"]["anesthesia"][rid]) == "0" and str(row.get("target_status")) == old_data.STATUS_OBSERVED:
            row["Y"] = np.full(2, -9.0, dtype=np.float64)
    target_domain_changed["input_identity"] = str(dataset["input_identity"]) + "-target-an0-label-intervention"
    isolated_cache = cache_dir.parent / "target-domain-isolation-cache"
    isolated_result = transport.run_transport(target_domain_changed, output_dir=output_dir.parent / "target-domain-isolation-output", cache_dir=isolated_cache, mode="synthetic_only", old_selection={"schema": "synthetic_fixture", "input_identity": target_domain_changed["input_identity"], "p_policies": [], "shape_fits": []}, matched_fits=None, synthetic_exact_sizes={an: len(baseline.an_universe(target_domain_changed["tables"], an)) - 2 for an in ("0", "1")}, write_outputs=False)
    source_isolation_differences = []
    for key, before in contexts.items():
        if key[0] != "1":
            continue
        after = isolated_result["state"]["source_pool_contexts"][key]
        for field, left, right in (
            ("selected_P", before["policy"].get("selected"), after["policy"].get("selected")),
            ("P_model", before["policy"].get("model_params"), after["policy"].get("model_params")),
            ("G_model", before["policy"]["nuisance"].to_json_dict(), after["policy"]["nuisance"].to_json_dict()),
            ("eta_shape", before.get("eta_shape"), after.get("eta_shape")),
        ):
            if _json_hash({"value": left}) != _json_hash({"value": right}):
                source_isolation_differences.append({"source_pool": key, "field": field})
        for arm in ("X0", "X1"):
            left_model = before.get("models", {}).get(arm)
            right_model = after.get("models", {}).get(arm)
            if left_model is None or right_model is None or _json_hash(left_model.to_json_dict()) != _json_hash(right_model.to_json_dict()):
                source_isolation_differences.append({"source_pool": key, "field": f"{arm}_model"})
    checks.append(_ensure("target_domain_fit_isolation", not source_isolation_differences, {"mutated_target_anesthesia": "0", "held_source_anesthesia": "1", "differences": source_isolation_differences}))

    failed = [item["name"] for item in checks if item["status"] != "passed"]
    return {
        "schema": "toyoshima_shape_generalization_transport_synthetic_smoke_checks_v1",
        "status": "passed" if not failed else "failed",
        "input_identity": dataset["input_identity"],
        "expected_synthetic_only": True,
        "row_count": len(results["rows"]), "unit_count": len(groups), "physical_animal_count": support["physical_animal_count"],
        "source_pool_count": len(contexts), "checks": checks, "failed_check_names": failed,
        "numerical_tolerances": {"mP_and_feature_invariance_atol": 1e-12, "source_weights_scaler_rms_atol": 1e-12, "raw_nll2_atol": 1e-10, "target_domain_fit_parameter_equality": "exact serialized source-only parameters"},
        "producer_code_sha256": matched.sha256_file(Path(transport.__file__)),
        "output_files": ["results.json", "fits.json", "numerics.npz", "artifact_manifest.json", "smoke_checks.json"],
    }


def _rows_by_unit(rows: list[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    output: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        output.setdefault(str(row["unit"]), []).append(row)
    return output


def run_synthetic_child(output_dir: Path, cache_dir: Path) -> dict[str, Any]:
    transport._verify_implementation_release()
    output_dir = Path(output_dir).resolve()
    cache_dir = Path(cache_dir).resolve()
    matched._assert_not_old_root(output_dir)
    matched._assert_not_old_root(cache_dir)
    if output_dir.exists():
        raise SyntheticSmokeError("synthetic_output_exists", "Synthetic child refuses to overwrite an existing isolated output directory", {"path": str(output_dir)})
    if output_dir == cache_dir or output_dir.is_relative_to(cache_dir) or cache_dir.is_relative_to(output_dir):
        raise SyntheticSmokeError("synthetic_output_cache_overlap", "Synthetic output and cache paths must be isolated", {"output": str(output_dir), "cache": str(cache_dir)})
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset = synthetic_dataset()
    old_selection = {"schema": "synthetic_only_prior_selection_fixture_v1", "input_identity": dataset["input_identity"], "p_policies": [], "shape_fits": []}
    synthetic_exact_sizes = {an: len(baseline.an_universe(dataset["tables"], an)) - 2 for an in ("0", "1")}
    result = transport.run_transport(dataset, output_dir=output_dir, cache_dir=cache_dir, mode="synthetic_only", old_selection=old_selection, matched_fits=None, synthetic_exact_sizes=synthetic_exact_sizes, write_outputs=True)
    if result["results"]["status"] != "scored":
        raise SyntheticSmokeError("synthetic_transport_incomplete", "Synthetic run did not score its complete fixed support", {"status": result["results"]["status"], "failures": result["results"]["failures"]})
    checks = _scenario_checks(dataset, result, output_dir, cache_dir)
    _write_json(output_dir / "smoke_checks.json", checks)
    if checks["status"] != "passed":
        raise SyntheticSmokeError("synthetic_smoke_checks_failed", "One or more required transport synthetic checks failed", {"failed_check_names": checks["failed_check_names"]})
    return {"status": "passed", "output_dir": str(output_dir), "checks": checks}


def _check_expectations(output_dir: Path, expectation: Mapping[str, Any]) -> dict[str, Any]:
    results = matched.read_json(output_dir / "results.json")
    fits = matched.read_json(output_dir / "fits.json")
    checks = matched.read_json(output_dir / "smoke_checks.json")
    expected = expectation["expected_bundle"]
    observed = {
        "results_schema": results.get("schema"), "results_status": results.get("status"),
        "fits_schema": fits.get("schema"), "fits_mode": fits.get("artifact_mode"),
        "smoke_schema": checks.get("schema"), "smoke_status": checks.get("status"),
        "row_count": results.get("row_count"), "unit_count": results.get("support", {}).get("unit_count"),
        "physical_animal_count": results.get("support", {}).get("physical_animal_count"),
        "source_pool_count": results.get("source_pool_count"),
    }
    if observed != expected:
        raise SyntheticSmokeError("synthetic_bundle_expectation_mismatch", "Synthetic output does not match the prebound artifact/status tuple", {"expected": expected, "observed": observed})
    if checks.get("failed_check_names"):
        raise SyntheticSmokeError("synthetic_smoke_check_failed", "Smoke check report contains failed cases", {"failed_check_names": checks["failed_check_names"]})
    return {"status": "passed", "expected": dict(expected), "observed": observed, "check_count": len(checks.get("checks") or [])}


def run_synthetic_smoke() -> dict[str, Any]:
    transport._verify_implementation_release()
    expectations = matched.read_json(EXPECTATIONS_PATH)
    if expectations.get("schema") != "toyoshima_shape_generalization_transport_smoke_expectations_v1":
        raise SyntheticSmokeError("synthetic_expectations_schema_mismatch", "Prebound smoke expectations schema is not recognized")
    if ARCHIVE_DIR.exists():
        raise SyntheticSmokeError("synthetic_smoke_archive_exists", "Refusing to overwrite an earlier synthetic smoke archive", {"path": matched._relative(ARCHIVE_DIR)})
    matched._assert_not_old_root(ARCHIVE_DIR)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=False)
    temporary = tempfile.TemporaryDirectory(prefix="toyoshima_transport_smoke_")
    temp_root = Path(temporary.name).resolve()
    child_output = temp_root / "output"
    child_cache = temp_root / "cache"
    argv = [sys.executable, "-B", "-m", "experiments.toyoshima_shape_generalization_round.runner", "transport", "--synthetic-child", "--output-dir", str(child_output), "--cache-dir", str(child_cache)]
    env = os.environ.copy()
    for key in THREAD_ENV_KEYS:
        env[key] = "1" if key != "PYTHONDONTWRITEBYTECODE" else "1"
    started = _utc_now()
    started_clock = time.monotonic()
    process = subprocess.Popen(argv, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = process.communicate()
    ended = _utc_now()
    wall = time.monotonic() - started_clock
    _write_text_exclusive(ARCHIVE_DIR / "stdout.log", stdout)
    _write_text_exclusive(ARCHIVE_DIR / "stderr.log", stderr)
    if child_output.exists():
        shutil.copytree(child_output, ARCHIVE_DIR / "output")
    if child_cache.exists():
        shutil.copytree(child_cache, ARCHIVE_DIR / "cache")
    process_receipt = {
        "schema": "toyoshima_shape_generalization_transport_synthetic_process_receipt_v1",
        "status": "passed" if process.returncode == 0 else "failed",
        "command": "python -B -m experiments.toyoshima_shape_generalization_round.runner transport --synthetic-smoke",
        "child_argv": argv, "cwd": str(REPO_ROOT), "pid": process.pid,
        "start_utc": started, "end_utc": ended, "wall_seconds": wall,
        "python_executable": sys.executable, "environment": {key: env.get(key) for key in THREAD_ENV_KEYS},
        "exit_code": int(process.returncode), "stdout_path": "stdout.log", "stdout_sha256": hashlib.sha256(stdout.encode("utf-8")).hexdigest(),
        "stderr_path": "stderr.log", "stderr_sha256": hashlib.sha256(stderr.encode("utf-8")).hexdigest(),
        "isolated_output": "output", "isolated_cache": "cache",
    }
    _write_json(ARCHIVE_DIR / "process_receipt.json", process_receipt)
    try:
        if process.returncode != 0:
            raise SyntheticSmokeError("synthetic_child_exit_nonzero", "Full-card synthetic CLI subprocess exited nonzero", {"exit_code": process.returncode, "stdout": stdout, "stderr": stderr, "archive": matched._relative(ARCHIVE_DIR)})
        result_check = _check_expectations(child_output, expectations)
        receipt = {"schema": "toyoshima_shape_generalization_transport_synthetic_smoke_receipt_v1", "status": "passed", "expectations_sha256": matched.sha256_file(EXPECTATIONS_PATH), "process_receipt_sha256": matched.sha256_file(ARCHIVE_DIR / "process_receipt.json"), "artifact_manifest_sha256": matched.sha256_file(child_output / "artifact_manifest.json"), "results_sha256": matched.sha256_file(child_output / "results.json"), "fits_sha256": matched.sha256_file(child_output / "fits.json"), "numerics_sha256": matched.sha256_file(child_output / "numerics.npz"), "smoke_checks_sha256": matched.sha256_file(child_output / "smoke_checks.json"), "bundle_check": result_check, "real_data_or_cache_access": False}
        _write_json(ARCHIVE_DIR / "smoke_receipt.json", receipt)
        return {"status": "passed", "archive": matched._relative(ARCHIVE_DIR), "process_receipt": matched._relative(ARCHIVE_DIR / "process_receipt.json"), "smoke_receipt": matched._relative(ARCHIVE_DIR / "smoke_receipt.json"), "bundle_check": result_check}
    finally:
        temporary.cleanup()

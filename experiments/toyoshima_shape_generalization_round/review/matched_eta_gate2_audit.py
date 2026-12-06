#!/usr/bin/env python3
"""Independent, post-release numerical replay for matched_eta Card A.

Uses only the pinned review reference primitives and legacy P/G/data helpers;
never imports the current-round producer's fit, score, or selector code.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sys

from experiments.toyoshima_shape_generalization_round.review import matched_eta_reference as ref



ROOT = ref.ROOT
A_REVIEW_DIR = ROOT / "experiments/toyoshima_shape_generalization_round/review"
DEFAULT_REPORT = A_REVIEW_DIR / "matched_eta_gate2_report.json"


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "to_json_dict"):
        return _plain(value.to_json_dict())
    if hasattr(value, "__dict__"):
        return _plain(vars(value))
    return value


def _json_equal(left: Any, right: Any) -> bool:
    try:
        return json.dumps(left, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False) == json.dumps(
            right, sort_keys=True, separators=(",", ":"),
            ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return False


def _digest_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()
def _append_check(checks: dict[str, Any], failures: list[dict[str, Any]],
                  key: str, check: Mapping[str, Any], unit: str | None = None) -> None:
    item = dict(check)
    item.setdefault("ok", False)
    checks[key] = item
    if not item["ok"]:
        failure = {"check": key, "details": item}
        if unit is not None:
            failure["unit"] = unit
        failures.append(failure)


def _exact_check(actual: Any, expected: Any, description: str) -> dict[str, Any]:
    return {"ok": _json_equal(actual, expected), "description": description,
            "actual": actual, "expected": expected}


def _model_parameter_check(actual: Mapping[str, Any], expected: Mapping[str, Any],
                           description: str) -> dict[str, Any]:
    equal = _json_equal(actual, expected)
    return {"ok": equal, "description": description,
            "actual_present": isinstance(actual, Mapping),
            "expected_present": isinstance(expected, Mapping)}

def _compact_fit_check(label: str, check: Mapping[str, Any]) -> dict[str, Any]:
    if label == "matched_X1_identity_and_reuse":
        identity = check.get("identity_check") or {}
        return {
            "ok": bool(check.get("ok")),
            "disposition": check.get("disposition"),
            "eta0": check.get("eta0"),
            "old_X1_eta1": check.get("old_X1_eta1"),
            "actual_fit_identity": check.get("actual_fit_identity"),
            "expected_fit_identity": check.get("expected_fit_identity"),
            "old_fit_identity": check.get("old_fit_identity"),
            "identity_payload_matches": identity.get("ok"),
            "exact_parameter_reuse": check.get("exact_parameter_reuse"),
            "identity_payload_present": check.get("identity_payload_present"),
        }
    return {
        "ok": bool(check.get("ok")),
        "actual_fit_identity": check.get("actual_identity"),
        "expected_fit_identity": check.get("expected_identity"),
        "identity_payload_matches": check.get("ok"),
    }


def _model_scaler_checks(model: Mapping[str, Any], source_stack: Mapping[str, Any],
                         arm: str) -> dict[str, dict[str, Any]]:
    parameters = model.get("parameters")
    if not isinstance(parameters, Mapping):
        return {"parameters": {"ok": False, "reason": "model parameters missing"}}
    feature = parameters.get("feature")
    if not isinstance(feature, Mapping):
        return {"feature": {"ok": False, "reason": "model feature scaler missing"}}
    scaler = source_stack.get("scaler_X0" if arm == "X0" else "scaler_X1")
    if not isinstance(scaler, (tuple, list)) or len(scaler) != 2:
        return {"source_scaler": {"ok": False, "reason": "independent source scaler missing"}}
    mean, scale = scaler
    atol, rtol = ref.FIXED_TOLERANCES["source_scaler_rms"]
    return {
        "feature_mean": ref.compare_array(feature.get("mean"), mean,
                                            atol=atol, rtol=rtol),
        "feature_scale": ref.compare_array(feature.get("scale"), scale,
                                             atol=atol, rtol=rtol),
        "output_scale": ref.compare_array(parameters.get("output_scale"),
                                            source_stack["rms"],
                                            atol=atol, rtol=rtol),
    }


def _fit_use_check(models: Mapping[str, Any],
                   source_animals: Sequence[str]) -> dict[str, Any]:
    expected = [str(animal) for animal in source_animals]
    role_keys = {
        "X0_eta0": "X0_eta0",
        "X1_original_eta1": "X1_original_eta1",
        "X1_matched_eta0": "X1_matched_eta0",
    }
    checks: dict[str, Any] = {}
    for role, model_key in role_keys.items():
        model = models.get(model_key) or {}
        identity = model.get("identity_payload") or {}
        actual = identity.get("ordered_pool_animals")
        checks[role] = {
            "ok": isinstance(actual, list) and [str(item) for item in actual] == expected,
            "actual_ordered_pool_animals": actual,
            "expected_source_only_pool": expected,
        }
    return {"ok": all(item["ok"] for item in checks.values()), "models": checks,
            "proof_basis": "frozen fit identity payload ordered_pool_animals"}


def _oof_policy_uses_check(source_record: Mapping[str, Any], anesthesia: str,
                           source_animals: Sequence[str],
                           source_policies: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    policy_by_pool = {
        tuple(str(animal) for animal in policy.get("pool_animals", [])): policy
        for policy in source_policies
    }
    expected = []
    for validation_animal in source_animals:
        pool = tuple(str(animal) for animal in source_animals
                     if str(animal) != str(validation_animal))
        policy = policy_by_pool.get(pool)
        if policy is None:
            return {"ok": False, "reason": "nested source P policy missing",
                    "validation_animal": str(validation_animal),
                    "expected_pool": list(pool)}
        expected.append({
            "anesthesia": str(anesthesia),
            "policy_identity": ref.gate4.source_policy_identity(policy),
            "pool_animals": list(pool),
        })
    actual = source_record.get("oof_policy_uses")
    return {"ok": isinstance(actual, list) and actual == expected,
            "actual": actual, "expected": expected,
            "boundary": "each OOF P policy excludes its own validation animal"}


def _target_anchor_checks(anchor: Mapping[str, Any], policy: Mapping[str, Any],
                          runtime: Mapping[str, Any], prediction: Mapping[str, Any],
                          nuisance: Any) -> dict[str, Any]:
    actual_pool = [str(animal) for animal in anchor.get("source_animals", [])]
    expected_pool = [str(animal) for animal in policy.get("pool_animals", [])]
    actual_records = [str(record) for record in anchor.get("source_records", [])]
    expected_records = [str(record) for record in runtime["job"]["source_records"]]
    selected = policy.get("selected") or {}
    checks = {
        "source_only_pool": _exact_check(actual_pool, expected_pool,
                                         "pinned same-AN target-excluded P anchor pool"),
        "source_records": _exact_check(actual_records, expected_records,
                                       "pinned same-AN target-excluded P source records"),
        "rho": {"ok": ref.compare_float(anchor.get("rho"), selected.get("rho"),
                                         atol=0.0, rtol=0.0),
                "actual": anchor.get("rho"), "expected": selected.get("rho")},
        "eta_P": {"ok": ref.compare_float(anchor.get("eta_P"), selected.get("eta"),
                                           atol=0.0, rtol=0.0),
                  "actual": anchor.get("eta_P"), "expected": selected.get("eta")},
        "P_job_key": _exact_check(anchor.get("job_key"), runtime["job"]["key"],
                                  "pinned selected original P cache job"),
        "P_cache_sha256": _exact_check(anchor.get("cache_sha256"),
                                        runtime["cache_sha256"],
                                        "whole cached P payload identity"),
        "P_model_parameters": {
            "ok": _json_equal(anchor.get("model_parameters"),
                              runtime["payload"].get("model")),
            "anchor_model_sha256": _digest_json(anchor.get("model_parameters")),
            "pinned_cache_model_sha256": _digest_json(runtime["payload"].get("model")),
        },
    }
    anchor_g = anchor.get("G_nuisance")
    expected_g = _plain(nuisance)
    if not isinstance(anchor_g, Mapping) or not isinstance(expected_g, Mapping):
        checks["G_nuisance"] = {"ok": False, "reason": "serialized or rebuilt G nuisance missing"}
    else:
        g_checks: dict[str, Any] = {}
        atol, rtol = ref.FIXED_TOLERANCES["conditional_mean"]
        for field in ("mu", "B", "V", "W"):
            g_checks[field] = ref.compare_array(anchor_g.get(field), expected_g.get(field),
                                                 atol=atol, rtol=rtol)
        g_checks["q"] = {"ok": ref.compare_float(anchor_g.get("q"), expected_g.get("q"),
                                                   atol=0.0, rtol=0.0),
                          "actual": anchor_g.get("q"), "expected": expected_g.get("q")}
        checks["G_nuisance"] = {"ok": all(v.get("ok", False) for v in g_checks.values()),
                               "fields": g_checks}
    checks["reconstructed_target_mean_present"] = {
        "ok": prediction.get("status") == "ok" and "m_P" in prediction,
        "status": prediction.get("status"),
        "role": prediction.get("role"),
    }
    return checks


def _model_shape_checks(parameters: Any, dimension: int) -> dict[str, Any]:
    if not isinstance(parameters, Mapping):
        return {"ok": False, "reason": "model parameter payload missing"}
    try:
        pi = np.asarray(parameters["pi"], dtype=np.float64)
        mu_x = np.asarray(parameters["mu_x"], dtype=np.float64)
        cov_xx = np.asarray(parameters["cov_xx"], dtype=np.float64)
        cov_ee = np.asarray(parameters["cov_ee"], dtype=np.float64)
        out = np.asarray(parameters["output_scale"], dtype=np.float64)
        feature = parameters["feature"]
        feature_mean = np.asarray(feature["mean"], dtype=np.float64)
        feature_scale = np.asarray(feature["scale"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        return {"ok": False, "reason": str(error)}
    expected = {
        "pi": (2,), "mu_x": (2, dimension),
        "cov_xx": (2, dimension, dimension), "cov_ee": (2, 2, 2),
        "output_scale": (2,), "feature_mean": (dimension,),
        "feature_scale": (dimension,),
    }
    actual = {"pi": pi, "mu_x": mu_x, "cov_xx": cov_xx, "cov_ee": cov_ee,
              "output_scale": out, "feature_mean": feature_mean,
              "feature_scale": feature_scale}
    shapes = {key: list(value.shape) for key, value in actual.items()}
    finite = all(np.isfinite(value).all() for value in actual.values())
    return {"ok": finite and all(actual[key].shape == shape for key, shape in expected.items()),
            "finite": bool(finite), "shapes": shapes,
            "expected_shapes": {key: list(shape) for key, shape in expected.items()}}


def _target_policy_map_by_unit(
    old_selection: Mapping[str, Any], old_results: Mapping[str, Any],
    dataset: Mapping[str, Any],
) -> tuple[dict[str, Mapping[str, Any]], list[dict[str, Any]]]:
    """Bind frozen original target anchors to their pinned legacy P caches.

    This reads the original per-unit outer anchor and verifies it against the
    old results baseline plus the exact cached P job. It does not synthesize a
    selector job key or rerun selection/fitting.
    """
    tables = dataset["tables"]
    roster_by_an = {
        str(anesthesia): tuple(str(animal) for animal in animals)
        for anesthesia, animals in
        ref.gate4.old_data.animal_an_groups(tables).items()
    }
    anchors_by_unit: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for anchor in old_selection.get("outer_original_P_anchors", []):
        if isinstance(anchor, Mapping):
            anchors_by_unit[str(anchor.get("unit"))].append(anchor)
    result: dict[str, Mapping[str, Any]] = {}
    failures: list[dict[str, Any]] = []
    old_units = old_results.get("units") or {}
    for unit, candidates in anchors_by_unit.items():
        if len(candidates) != 1:
            failures.append({"unit": unit, "status": "duplicate_full_P_anchor",
                             "candidate_count": len(candidates)})
            continue
        anchor = candidates[0]
        try:
            target, anesthesia = unit.split("|", 1)
            roster = roster_by_an[anesthesia]
            pool = tuple(animal for animal in roster if animal != target)
            records = [str(record) for animal in pool
                       for record in ref.gate4.old_data.pool_records(
                           tables, anesthesia, [animal])]
            rho, eta = float(anchor["rho"]), float(anchor["eta"])
            baseline = (old_units.get(unit) or {}).get("baseline") or {}
            pinned = {
                "unit": str(anchor.get("unit")) == unit,
                "anesthesia": str(anchor.get("anesthesia")) == anesthesia,
                "target_animal": str(anchor.get("target_animal")) == target,
                "source_animals": [str(item) for item in anchor.get("source_animals", [])]
                                  == list(pool),
                "source_records": [str(item) for item in anchor.get("source_records", [])]
                                  == records,
                "old_baseline_present": isinstance(baseline, Mapping),
                "baseline_source_animals": [str(item) for item in baseline.get("source_animals", [])]
                                           == list(pool),
                "baseline_source_records": [str(item) for item in baseline.get("source_records", [])]
                                          == records,
                "baseline_job_key": str(baseline.get("job_key")) == str(anchor.get("job_key")),
                "baseline_cache_file": str(baseline.get("cache_file")) == str(anchor.get("cache_file")),
                "baseline_identity": str(baseline.get("identity")) == str(anchor.get("identity")),
                "baseline_rho": float(baseline.get("rho")) == rho,
                "baseline_eta": float(baseline.get("eta")) == eta,
            }
            if not all(pinned.values()):
                failures.append({"unit": unit, "status": "pinned_original_P_anchor_lineage_mismatch",
                                 "checks": pinned,
                                 "anchor_job_key": anchor.get("job_key"),
                                 "baseline_job_key": baseline.get("job_key")})
                continue
            runtime = ref.load_pinned_original_target_p_anchor(dataset, anchor)
            model_equal = _json_equal(baseline.get("model"),
                                      runtime["payload"].get("model"))
            if not model_equal:
                failures.append({"unit": unit, "status": "baseline_model_differs_from_pinned_cache",
                                 "anchor_job_key": anchor.get("job_key"),
                                 "cache_path": runtime.get("cache_path"),
                                 "baseline_model_sha256": _digest_json(baseline.get("model")),
                                 "cache_model_sha256": _digest_json(
                                     runtime["payload"].get("model"))})
                continue
            policy: dict[str, Any] = {
                "status": "ok", "anesthesia": anesthesia,
                "pool_animals": list(pool), "pool_kind": "outer_original_P_anchor",
                "selected": {"rho": rho, "eta": eta},
            }
            result[unit] = {"policy": policy, "anchor": anchor,
                            "runtime": runtime}
        except (KeyError, TypeError, ValueError, FileNotFoundError) as error:
            failures.append({"unit": unit, "status": "invalid_pinned_original_P_anchor",
                             "error_type": type(error).__name__, "error": str(error)})
    missing = sorted(set(str(unit) for unit in old_units) - set(result) - {
        str(item.get("unit")) for item in failures})
    if missing:
        failures.append({"status": "original_P_anchor_units_missing", "units": missing})
    return result, failures


def _record_input_hashes(dataset: Mapping[str, Any]) -> dict[str, Any]:
    receipt = dataset.get("receipt") or {}
    signals = receipt.get("signals") or []
    labels = receipt.get("labels") or []
    signal_ok = all(item.get("matched") is True
                    and item.get("actual_sha256") == item.get("declared_sha256")
                    for item in signals)
    labels_ok = all(item.get("matched") is True
                    and item.get("actual_sha256") == item.get("declared_sha256")
                    for item in labels)
    return {
        "ok": (receipt.get("status") == "verified" and signal_ok and labels_ok
               and len(signals) == 20 and len(labels) == 20),
        "receipt_schema": receipt.get("schema"),
        "receipt_status": receipt.get("status"),
        "signals": [{"record_id": item.get("record_id"),
                     "path": item.get("path"),
                     "sha256": item.get("actual_sha256"),
                     "bytes": item.get("file_bytes"),
                     "matched": item.get("matched")}
                    for item in signals],
        "labels": [{"record_id": item.get("record_id"),
                    "path": item.get("path"),
                    "sha256": item.get("actual_sha256"),
                    "matched": item.get("matched")}
                   for item in labels],
        "policy": "legacy loader hashed every complete .npy file before np.load and verified labels before rebuilding features",
    }


def _all_close_check(actual: Any, expected: Any, *, tol: str = "raw_nll2") -> dict[str, Any]:
    atol, rtol = ref.FIXED_TOLERANCES[tol]
    return ref.compare_array(actual, expected, atol=atol, rtol=rtol)


def audit_loaded_bundle(replay: Mapping[str, Any]) -> dict[str, Any]:
    bundle = replay["bundle"]
    dataset = replay["dataset"]
    old_results = replay["old_results"]
    old_selection = replay["old_selection"]
    results = bundle["results"]
    fits = bundle["fits"]
    arrays = bundle["arrays"]
    rows = results["rows"]
    fit_units = fits["units"]
    rows_by_unit: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for position, row in enumerate(rows):
        rows_by_unit[str(row["unit"])].append((position, row))
    row_by_index: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        index = int(row["index"])
        if index in row_by_index:
            raise ValueError(f"duplicate registered target row index: {index}")
        row_by_index[index] = row

    checks: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    _append_check(checks, failures, "processed_input_whole_file_hashes",
                  _record_input_hashes(dataset))
    _append_check(checks, failures, "processed_input_identity",
                  _exact_check(dataset.get("input_identity"), ref.gate4.P_INPUT_IDENTITY,
                               "pinned processed analysis identity"))
    _append_check(checks, failures, "source_selected_eta0_authority",
                  replay["eta0_source_authority"])
    _append_check(checks, failures, "registered_target_rows",
                  {"ok": len(rows) == 1176 and len(row_by_index) == 1176,
                   "rows": len(rows), "unique_indices": len(row_by_index),
                   "required": 1176})
    _append_check(checks, failures, "registered_units",
                  {"ok": len(fit_units) == 19 and set(fit_units) == set(rows_by_unit),
                   "fit_units": len(fit_units), "row_units": len(rows_by_unit),
                   "unit_set_matches": set(fit_units) == set(rows_by_unit)})

    expected_weights = ref.target_row_weights(rows, dataset["tables"])
    _append_check(checks, failures, "fixed_target_weights",
                  _all_close_check(arrays["target_weights"], expected_weights, tol="row_weight"))
    target_weight_sum = math.fsum(float(value) for value in expected_weights)
    _append_check(checks, failures, "fixed_target_weight_sum",
                  {"ok": abs(target_weight_sum - 1.0) <= 1e-15,
                   "sum": target_weight_sum, "expected": 1.0})

    target_policy_by_unit, full_policy_failures = _target_policy_map_by_unit(
        old_selection, old_results, dataset)
    _append_check(checks, failures, "pinned_original_leave_target_out_P_anchor_policies",
                  {"ok": (not full_policy_failures
                          and set(target_policy_by_unit) == set(fit_units)),
                   "unit_count": len(target_policy_by_unit),
                   "failures": full_policy_failures})

    runtime_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    nuisance_cache: dict[tuple[str, tuple[str, ...]], Any] = {}
    source_stack_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    target_predictions: dict[str, dict[str, Any]] = {}
    independent_scores: dict[str, np.ndarray] = {
        key: np.full(1176, np.nan, dtype=np.float64)
        for key in ("X0", "matched_X0", "old_X1", "matched_X1")
    }
    old_x0_rows: list[float | None] = [None] * 1176
    old_x1_rows: list[float | None] = [None] * 1176
    old_x0_status: list[str] = ["missing"] * 1176
    producer_x0_rows: list[float | None] = [None] * 1176
    producer_x0_status: list[str] = ["missing"] * 1176
    unit_reports: dict[str, Any] = {}
    legacy_units = old_results.get("units") or {}
    old_model_parameters: dict[str, Any] = {}
    all_unit_rows_complete = True

    for unit in sorted(fit_units, key=lambda key: (int(str(key).split("|", 1)[1]),
                                                    int(str(key).split("|", 1)[0]))):
        unit = str(unit)
        entry = fit_units[unit]
        target, anesthesia = unit.split("|", 1)
        unit_checks: dict[str, Any] = {}
        unit_failures: list[dict[str, Any]] = []
        old_unit = legacy_units.get(unit)
        lineage = replay["source_policy_lineage"].get(unit, {"ok": False})
        lineage_summary = {
            "ok": bool(lineage.get("ok")),
            "unit": unit,
            "expected_source_animals": lineage.get("expected_source_animals"),
            "expected_source_record_count": len(lineage.get("expected_source_records", [])),
            "nested_source_P_policy_count": len(lineage.get("source_policies_for_replay", [])),
            "reasons": lineage.get("reasons", []),
        }
        _append_check(unit_checks, unit_failures, "pinned_source_policy_lineage",
                      lineage_summary, unit)
        if not isinstance(old_unit, Mapping):
            unit_failures.append({"unit": unit, "check": "legacy_unit", "details": {"ok": False}})
            unit_reports[unit] = {"status": "failed", "checks": unit_checks,
                                 "failures": unit_failures}
            failures.extend(unit_failures)
            all_unit_rows_complete = False
            continue
        if not lineage.get("ok"):
            unit_reports[unit] = {"status": "failed", "checks": unit_checks,
                                 "failures": unit_failures}
            failures.extend(unit_failures)
            all_unit_rows_complete = False
            continue

        source = entry.get("source") or {}
        source_animals = [str(animal) for animal in lineage["expected_source_animals"]]
        source_policies = lineage["source_policies_for_replay"]
        source_key = (anesthesia, tuple(source_animals))
        try:
            if source_key not in source_stack_cache:
                source_stack_cache[source_key] = ref.rebuild_source_oof_stack(
                    dataset, anesthesia, source_animals, source_policies,
                    runtime_cache=runtime_cache, nuisance_cache=nuisance_cache)
            source_stack = source_stack_cache[source_key]
            source_compare = ref.compare_source_stack_artifact(
                source_stack, source, entry, arrays)
            _append_check(unit_checks, unit_failures, "independent_source_stack", source_compare, unit)
            _append_check(unit_checks, unit_failures, "source_only_fit_pool",
                          _fit_use_check(entry.get("models") or {}, source_animals), unit)
            _append_check(unit_checks, unit_failures, "nested_OOF_P_policy_use",
                          _oof_policy_uses_check(source, anesthesia, source_animals,
                                                 source_policies), unit)
        except Exception as error:
            source_stack = None
            unit_failures.append({"unit": unit, "check": "source_stack_rebuild",
                                  "details": {"ok": False, "error_type": type(error).__name__,
                                              "error": str(error)}})
        old_models = old_unit.get("models") or {}
        current_models = entry.get("models") or {}
        selectors = entry.get("selector") or {}
        eta0 = float(selectors.get("eta0_X0")) if selectors.get("eta0_X0") is not None else None
        eta1 = float(selectors.get("eta1_original_X1")) if selectors.get("eta1_original_X1") is not None else None
        old_eta0 = old_unit.get("eta", {}).get("X0", {}).get("eta")
        old_eta1 = old_unit.get("eta", {}).get("X1", {}).get("eta")
        _append_check(unit_checks, unit_failures, "source_eta0_exact_legacy_selector",
                      {"ok": eta0 is not None and old_eta0 is not None and eta0 == float(old_eta0),
                       "actual_eta0": eta0, "pinned_old_X0_eta": old_eta0}, unit)
        _append_check(unit_checks, unit_failures, "original_X1_eta_exact_legacy_selector",
                      {"ok": eta1 is not None and old_eta1 is not None and eta1 == float(old_eta1),
                       "actual_eta1": eta1, "pinned_old_X1_eta": old_eta1}, unit)

        x0_fit = current_models.get("X0_eta0") or {}
        x1_old_fit = current_models.get("X1_original_eta1") or {}
        x1_matched_fit = current_models.get("X1_matched_eta0") or {}
        old_x0_fit = old_models.get("X0") or {}
        old_x1_fit = old_models.get("X1") or {}
        fit_checks: dict[str, Any] = {}
        if source_stack is not None and eta0 is not None and eta1 is not None:
            pool = source_animals
            fit_checks["X0_identity"] = ref.verify_fit_identity(
                dataset, anesthesia, pool, "X0", eta0, source_stack,
                ref.LEGACY_PINS["experiments/toyoshima_residual_cards/shape/run.py"],
                ref.LEGACY_PINS["experiments/toyoshima_residual_cards/shape/model.py"],
                str(x0_fit.get("fit_identity", "")),
                x0_fit.get("identity_payload") if isinstance(x0_fit.get("identity_payload"), Mapping) else None)
            fit_checks["original_X1_identity"] = ref.verify_fit_identity(
                dataset, anesthesia, pool, "X1", eta1, source_stack,
                ref.LEGACY_PINS["experiments/toyoshima_residual_cards/shape/run.py"],
                ref.LEGACY_PINS["experiments/toyoshima_residual_cards/shape/model.py"],
                str(x1_old_fit.get("fit_identity", "")),
                x1_old_fit.get("identity_payload") if isinstance(x1_old_fit.get("identity_payload"), Mapping) else None)
            fit_checks["matched_X1_identity_and_reuse"] = ref.verify_matched_x1_fit_identity(
                dataset, anesthesia, pool, source_stack, old_unit,
                x1_matched_fit, eta0)
            fit_checks["X0_exact_old_parameters"] = _model_parameter_check(
                x0_fit.get("parameters") or {}, old_x0_fit.get("parameters") or {},
                "X0 eta0 model parameters unchanged from pinned original")
            fit_checks["original_X1_exact_old_parameters"] = _model_parameter_check(
                x1_old_fit.get("parameters") or {}, old_x1_fit.get("parameters") or {},
                "original X1 eta1 model parameters unchanged from pinned original")
            for label, model, arm in (("X0", x0_fit, "X0"),
                                      ("original_X1", x1_old_fit, "X1"),
                                      ("matched_X1", x1_matched_fit, "X1")):
                params = model.get("parameters") or {}
                fit_checks[label + "_K2_shape"] = _model_shape_checks(
                    params, 8 if arm == "X0" else 10)
                fit_checks[label + "_independent_training_scalers"] = _model_scaler_checks(
                    model, source_stack, arm)
            for key, fit_check in fit_checks.items():
                if key.endswith("_independent_training_scalers"):
                    _append_check(unit_checks, unit_failures, "model_" + key,
                                  {"ok": all(v.get("ok", False)
                                              for v in fit_check.values()),
                                   "fields": fit_check}, unit)
                elif key.endswith("_identity") or key.endswith("_identity_and_reuse"):
                    _append_check(unit_checks, unit_failures, "model_" + key,
                                  _compact_fit_check(key, fit_check), unit)
                else:
                    _append_check(unit_checks, unit_failures, "model_" + key,
                                  fit_check, unit)
        else:
            unit_failures.append({"unit": unit, "check": "fit_identity_inputs",
                                  "details": {"ok": False,
                                              "source_stack_status": None if source_stack is None else source_stack.get("status"),
                                              "eta0": eta0, "eta1": eta1}})

        target_anchor_entry = target_policy_by_unit.get(unit)
        if target_anchor_entry is None:
            unit_failures.append({"unit": unit, "check": "pinned_original_P_anchor_policy",
                                  "details": {"ok": False, "unit": unit}})
            unit_reports[unit] = {"status": "failed", "checks": unit_checks,
                                 "failures": unit_failures}
            failures.extend(unit_failures)
            all_unit_rows_complete = False
            continue
        target_policy = target_anchor_entry["policy"]
        target_runtime = target_anchor_entry["runtime"]
        try:
            target_prediction = ref.rebuild_original_full_p_target_rows(
                dataset, anesthesia, target, target_policy,
                runtime_cache=runtime_cache, nuisance_cache=nuisance_cache,
                p_runtime_override=target_runtime)
            target_predictions[unit] = target_prediction
            target_nuisance = nuisance_cache[(anesthesia,
                                              tuple(str(a) for a in target_policy["pool_animals"]))]
            target_anchor_checks = _target_anchor_checks(
                entry.get("target_P_anchor") or {}, target_policy, target_runtime,
                target_prediction, target_nuisance)
            _append_check(unit_checks, unit_failures, "original_full_P_and_G_anchor",
                          {"ok": all(value.get("ok", False)
                                      for value in target_anchor_checks.values()),
                           "fields": target_anchor_checks}, unit)
            if target_prediction.get("status") != "ok":
                raise ValueError("full-P target feature reconstruction did not complete")
            actual_unit_rows = rows_by_unit.get(unit, [])
            prediction_indices = [int(index) for index in target_prediction["indices"]]
            expected_indices = [int(row["index"]) for _, row in actual_unit_rows]
            _append_check(unit_checks, unit_failures, "unit_target_row_support_order",
                          {"ok": prediction_indices == expected_indices,
                           "prediction_count": len(prediction_indices),
                           "registered_count": len(expected_indices),
                           "prediction_first_last": prediction_indices[:1] + prediction_indices[-1:],
                           "registered_first_last": expected_indices[:1] + expected_indices[-1:]}, unit)
            if prediction_indices != expected_indices:
                raise ValueError("independently rebuilt target support differs from registered unit rows")
            prediction_position = {index: local for local, index in enumerate(prediction_indices)}
            row_key_checks = []
            row_value_checks = []
            row_weights = []
            expected_row_weights = []
            array_checks: dict[str, Any] = {}
            target_array_mapping = {
                "target_Y": target_prediction["Y"],
                "target_mP": target_prediction["m_P"],
                "target_errors": target_prediction["e"],
                "target_X0": target_prediction["X0"],
                "target_X1": target_prediction["X1"],
                "target_available": target_prediction["target_available"],
            }
            for key, reference_values in target_array_mapping.items():
                positions = [position for position, _ in actual_unit_rows]
                local_rows = [prediction_position[int(row["index"])]
                              for _, row in actual_unit_rows]
                if key == "target_available":
                    actual_values = np.asarray(arrays[key][positions], dtype=bool)
                    expected_values = np.asarray(reference_values, dtype=bool)[local_rows]
                    array_checks[key] = {"ok": np.array_equal(actual_values, expected_values),
                                         "count": int(len(actual_values))}
                else:
                    actual_values = arrays[key][positions]
                    expected_values = np.asarray(reference_values)[local_rows]
                    tol = "conditional_mean" if key in {"target_mP", "target_errors", "target_Y"} else "source_scaler_rms"
                    array_checks[key] = _all_close_check(actual_values, expected_values, tol=tol)
            for global_position, row in actual_unit_rows:
                index = int(row["index"])
                local = prediction_position[index]
                expected_key = target_prediction["row_keys"][local]
                fields = ("index", "record_id", "animal", "anesthesia", "unit", "current", "target")
                row_key_checks.append(all(row.get(field) == expected_key.get(field)
                                          for field in fields))
                row_value_checks.append(
                    _all_close_check(row.get("Y"), target_prediction["Y"][local],
                                     tol="conditional_mean")["ok"]
                    and _all_close_check(row.get("m_P"), target_prediction["m_P"][local],
                                         tol="conditional_mean")["ok"])
                row_weights.append(row.get("weight"))
                expected_row_weights.append(float(expected_weights[global_position]))
            _append_check(unit_checks, unit_failures, "target_row_key_identity",
                          {"ok": all(row_key_checks),
                           "count": len(row_key_checks),
                           "mismatch_count": len(row_key_checks) - sum(row_key_checks)}, unit)
            _append_check(unit_checks, unit_failures, "target_result_row_values",
                          {"ok": all(row_value_checks),
                           "count": len(row_value_checks),
                           "mismatch_count": len(row_value_checks) - sum(row_value_checks)}, unit)
            _append_check(unit_checks, unit_failures, "registered_row_weights",
                          _all_close_check(row_weights, expected_row_weights,
                                           tol="row_weight"), unit)
            _append_check(unit_checks, unit_failures, "target_features_and_mean",
                          {"ok": all(value.get("ok", False) for value in array_checks.values()),
                           "arrays": array_checks}, unit)
            if (not target_prediction.get("prefix_complete")
                    or not target_prediction.get("labels_complete")):
                raise ValueError("target prefix/label support incomplete; fixed weights are not renormalized")

            positions = [position for position, _ in actual_unit_rows]
            indices = [int(row["index"]) for _, row in actual_unit_rows]
            local_rows = [prediction_position[index] for index in indices]
            x0 = np.asarray(target_prediction["X0"], dtype=np.float64)[local_rows]
            x1 = np.asarray(target_prediction["X1"], dtype=np.float64)[local_rows]
            error = np.asarray(target_prediction["e"], dtype=np.float64)[local_rows]
            p_x0 = x0_fit.get("parameters")
            p_old_x1 = old_x1_fit.get("parameters")
            p_matched_x1 = x1_matched_fit.get("parameters")
            if not all(isinstance(p, Mapping) for p in (p_x0, p_old_x1, p_matched_x1)):
                raise ValueError("one or more registered K2 parameter payloads are missing")
            unit_scores = {
                "X0": ref.shape_raw_nll2(p_x0, x0, error),
                "matched_X0": ref.shape_raw_nll2(p_x0, x0, error),
                "old_X1": ref.shape_raw_nll2(p_old_x1, x1, error),
                "matched_X1": ref.shape_raw_nll2(p_matched_x1, x1, error),
            }
            score_array_names = {
                "X0": "target_nll_X0",
                "matched_X0": "target_nll_matched_X0",
                "old_X1": "target_nll_old_X1",
                "matched_X1": "target_nll_matched_X1",
            }
            row_score_names = {
                "X0": "nll_X0", "matched_X0": "nll_matched_X0",
                "old_X1": "nll_old_X1", "matched_X1": "nll_matched_X1",
            }
            score_checks: dict[str, Any] = {}
            for score_name, expected_values in unit_scores.items():
                independent_scores[score_name][positions] = expected_values
                producer_values = arrays[score_array_names[score_name]][positions]
                score_checks[score_name + "_numeric_array"] = _all_close_check(
                    producer_values, expected_values, tol="raw_nll2")
                row_values = [row.get(row_score_names[score_name])
                              for _, row in actual_unit_rows]
                score_checks[score_name + "_result_rows"] = _all_close_check(
                    row_values, expected_values, tol="raw_nll2")
                status_field = row_score_names[score_name] + "_status"
                statuses = [row.get(status_field) for _, row in actual_unit_rows]
                score_checks[score_name + "_row_status"] = {
                    "ok": all(status == "scored" for status in statuses),
                    "unique_statuses": sorted({str(status) for status in statuses}),
                    "count": len(statuses),
                }
            legacy_row_by_index = {
                int(old_row["index"]): old_row for old_row in old_unit.get("rows", [])
            }
            old_row_checks = []
            for position, result_row in actual_unit_rows:
                index = int(result_row["index"])
                old_row = legacy_row_by_index.get(index)
                local = prediction_position[index]
                if old_row is None:
                    old_row_checks.append(False)
                    old_x0_rows[position] = None
                    old_x1_rows[position] = None
                    old_x0_status[position] = "missing"
                    continue
                old_x0_rows[position] = old_row.get("nll_X0")
                old_x1_rows[position] = old_row.get("nll_X1")
                old_x0_status[position] = str(old_row.get("nll_X0_status"))
                producer_x0_rows[position] = result_row.get("nll_X0")
                producer_x0_status[position] = str(result_row.get("nll_X0_status"))
                old_x0_score = float(unit_scores["X0"][local])
                old_x1_score = float(unit_scores["old_X1"][local])
                old_row_checks.append(
                    ref.compare_float(old_row.get("nll_X0"), old_x0_score,
                                      atol=ref.FIXED_TOLERANCES["raw_nll2"][0],
                                      rtol=ref.FIXED_TOLERANCES["raw_nll2"][1])
                    and ref.compare_float(old_row.get("nll_X1"), old_x1_score,
                                          atol=ref.FIXED_TOLERANCES["raw_nll2"][0],
                                          rtol=ref.FIXED_TOLERANCES["raw_nll2"][1])
                    and old_row.get("nll_X0_status") == "scored"
                    and old_row.get("nll_X1_status") == "scored")
            score_checks["pinned_legacy_target_scores"] = {
                "ok": all(old_row_checks), "count": len(old_row_checks),
                "mismatch_count": len(old_row_checks) - sum(old_row_checks),
                "replayed_from_pinned_legacy_X0_X1_parameters": True}
            _append_check(unit_checks, unit_failures, "independent_raw_K2_NLL2_and_Jacobian",
                          {"ok": all(value.get("ok", False) for value in score_checks.values()),
                           "checks": score_checks,
                           "density": "pinned Gate4 K=2 zero-mean full-covariance density, including raw output-scale Jacobian"}, unit)
            old_model_parameters[unit] = {
                "X0": old_x0_fit.get("parameters"),
                "X1": old_x1_fit.get("parameters"),
            }
        except Exception as error:
            unit_failures.append({"unit": unit, "check": "target_replay_or_scoring",
                                  "details": {"ok": False, "error_type": type(error).__name__,
                                              "error": str(error)}})
            all_unit_rows_complete = False

        unit_status = "ok" if not unit_failures else "failed"
        unit_reports[unit] = {"status": unit_status, "checks": unit_checks,
                             "failures": unit_failures,
                             "target_rows": len(rows_by_unit.get(unit, [])),
                             "source_pool": source_animals,
                             "eta0": eta0, "original_X1_eta1": eta1,
                             "matched_X1_disposition": (
                                 "exact_old_X1_reuse" if eta0 is not None and eta1 is not None and eta0 == eta1
                                 else "new_X1_at_source_selected_eta0")}
        failures.extend(unit_failures)

    for position, row in enumerate(rows):
        if old_x0_rows[position] is None or producer_x0_rows[position] is None:
            all_unit_rows_complete = False
    original_x0_check = ref.assert_original_x0_unchanged(
        old_x0_rows, producer_x0_rows, old_x0_status, producer_x0_status)
    _append_check(checks, failures, "original_X0_scores_unchanged",
                  original_x0_check)

    finite_scores = all(np.isfinite(values).all() for values in independent_scores.values())
    _append_check(checks, failures, "complete_independent_score_support",
                  {"ok": all_unit_rows_complete and finite_scores,
                   "registered_rows": 1176,
                   "scored_rows_by_arm": {key: int(np.isfinite(value).sum())
                                           for key, value in independent_scores.items()},
                   "fixed_support_failures_do_not_renormalize": True})
    _append_check(checks, failures, "unit_anesthesia_partition",
                  {"ok": len(unit_reports) == 19
                   and sum(1 for unit in fit_units if str(unit).endswith("|0")) == 11
                   and sum(1 for unit in fit_units if str(unit).endswith("|1")) == 8,
                   "units_total": len(fit_units),
                   "units_by_anesthesia": dict(sorted(Counter(
                       str(unit).split("|", 1)[1] for unit in fit_units).items())),
                   "dual_anesthesia_physical_animals": sorted(
                       animal for animal, ans in _animal_anesthesia_sets(rows).items()
                       if len(ans) > 1)})

    if finite_scores:
        score_rows = {name: independent_scores[name].tolist()
                      for name in independent_scores}
        decomposition = ref.matched_eta_decomposition(
            score_rows["X0"], score_rows["matched_X0"],
            score_rows["matched_X1"], score_rows["old_X1"], expected_weights)
        contrast = results.get("contrasts") or {}
        primary_expected = decomposition["delta_matched"]
        increment_expected = decomposition[
            "selector_increment_old_x1_eta1_minus_matched_x1_eta0"]
        original_expected = decomposition["delta_original_reconstructed"]
        delta_checks = {
            "primary_delta_matched": {
                "ok": ref.compare_float((contrast.get("delta_matched_eta") or {}).get("value"),
                                         primary_expected,
                                         atol=ref.FIXED_TOLERANCES["primary_delta"][0],
                                         rtol=ref.FIXED_TOLERANCES["primary_delta"][1]),
                "producer": (contrast.get("delta_matched_eta") or {}).get("value"),
                "independent": primary_expected,
            },
            "selector_policy_increment": {
                "ok": ref.compare_float((contrast.get("selector_policy_increment") or {}).get("value"),
                                         increment_expected,
                                         atol=ref.FIXED_TOLERANCES["primary_delta"][0],
                                         rtol=ref.FIXED_TOLERANCES["primary_delta"][1]),
                "producer": (contrast.get("selector_policy_increment") or {}).get("value"),
                "independent": increment_expected,
            },
            "arithmetic_delta_original": {
                "ok": ref.compare_float((contrast.get("delta_original") or {}).get("value"),
                                         original_expected,
                                         atol=ref.FIXED_TOLERANCES["primary_delta"][0],
                                         rtol=ref.FIXED_TOLERANCES["primary_delta"][1]),
                "producer": (contrast.get("delta_original") or {}).get("value"),
                "independent": original_expected,
            },
            "decomposition_identity": {
                "ok": decomposition["arithmetic_identity_residual"] is not None
                and abs(float(decomposition["arithmetic_identity_residual"]))
                <= ref.FIXED_TOLERANCES["primary_delta"][0],
                "identity_residual": decomposition["arithmetic_identity_residual"],
                "formula": "Delta_original = Delta_matched + [L(old X1 eta1)-L(matched X1 eta0)]",
            },
        }
        for key, check in delta_checks.items():
            _append_check(checks, failures, key, check)
        checks["independent_decomposition_values"] = decomposition
        checks["independent_scores_weighted"] = {
            "X0": ref.fixed_weight_mean(score_rows["X0"], expected_weights),
            "matched_X0": ref.fixed_weight_mean(score_rows["matched_X0"], expected_weights),
            "old_X1": ref.fixed_weight_mean(score_rows["old_X1"], expected_weights),
            "matched_X1": ref.fixed_weight_mean(score_rows["matched_X1"], expected_weights),
            "fixed_weight_sum": target_weight_sum,
        }
        checks["anesthesia_weight_partition"] = _anesthesia_partition(
            rows, expected_weights, score_rows)
        expected_partition = checks["anesthesia_weight_partition"]
        _append_check(checks, failures, "anesthesia_row_and_weight_masses",
                      {"ok": expected_partition["AN0"]["rows"] == 720
                       and expected_partition["AN1"]["rows"] == 456
                       and ref.compare_float(expected_partition["AN0"]["weight_mass"],
                                             10 / 17, atol=1e-15, rtol=0.0)
                       and ref.compare_float(expected_partition["AN1"]["weight_mass"],
                                             7 / 17, atol=1e-15, rtol=0.0)
                       and expected_partition["AN0"]["physical_animals"] == 11
                       and expected_partition["AN1"]["physical_animals"] == 8,
                       "partition": expected_partition})
        delta_sum = math.fsum(float(expected_partition[an]["primary_weighted_contribution"])
                              for an in ("AN0", "AN1"))
        _append_check(checks, failures, "AN_contributions_reconcile_global_delta",
                      {"ok": ref.compare_float(delta_sum, primary_expected,
                                               atol=ref.FIXED_TOLERANCES["primary_delta"][0],
                                               rtol=ref.FIXED_TOLERANCES["primary_delta"][1]),
                       "AN_contribution_sum": delta_sum,
                       "global_delta": primary_expected})
    else:
        checks["independent_decomposition_values"] = {
            "status": "unavailable_incomplete_fixed_support",
            "missing_score_rows": {key: int((~np.isfinite(value)).sum())
                                    for key, value in independent_scores.items()},
        }
        checks["anesthesia_weight_partition"] = {"status": "unavailable_incomplete_fixed_support"}

    new_x1_units = sorted(unit for unit, item in unit_reports.items()
                          if item.get("matched_X1_disposition") == "new_X1_at_source_selected_eta0")
    reused_x1_units = sorted(unit for unit, item in unit_reports.items()
                             if item.get("matched_X1_disposition") == "exact_old_X1_reuse")
    _append_check(checks, failures, "matched_X1_refit_reuse_coverage",
                  {"ok": set(new_x1_units) == ref.EXPECTED_NEW_X1_UNITS
                   and set(reused_x1_units) == ref.EXPECTED_REUSE_X1_UNITS,
                   "new_eta0_X1_parameter_sets": new_x1_units,
                   "exact_old_X1_reuse_parameter_sets": reused_x1_units,
                   "new_count": len(new_x1_units), "reuse_count": len(reused_x1_units),
                   "interpretation": "19 X0/original-X1/matched-X1 artifact slots audited; only 13 matched X1 fits are new and 6 are exact old X1 reuses; no literal fit-count inferred"})

    technical_ok = not failures and all(item.get("status") == "ok"
                                        for item in unit_reports.values())
    return {
        "schema": "toyoshima_shape_generalization_matched_eta_gate2_independent_review_v1",
        "status": "technical_numeric_replay_complete" if technical_ok
                  else "technical_discrepancy_or_support_failure",
        "technical_numeric_review": "NO_DISCREPANCY" if technical_ok else "DISCREPANCY_OR_BLOCKER",
        "scientific_status": "NOT_ASSESSED_BY_NUMERIC_GATE",
        "card": "matched_eta",
        "artifact_mode": "real_run",
        "independent_replay_performed": True,
        "real_score_recomputed": True,
        "claim_boundary": "incremental d in the centered-error K=2 shape head conditional on the exact original full-P mean; not d-free whole forecasting, history-specific dynamics, or a pure covariance mechanism",
        "processed_input_identity": dataset.get("input_identity"),
        "main_release": bundle.get("release"),
        "artifact_manifest_sha256": bundle.get("manifest_sha256"),
        "verified_artifacts": bundle.get("verified_files"),
        "producer_code_identity_checks": bundle.get("code_identity_checks"),
        "legacy_source_pins": ref.verify_legacy_code_pins(),
        "fixed_tolerances": {key: {"atol": value[0], "rtol": value[1]}
                             for key, value in ref.FIXED_TOLERANCES.items()},
        "checks": checks,
        "unit_reports": unit_reports,
        "failure_count": len(failures),
        "failures": failures,
        "coverage": {
            "target_rows": len(rows), "units": len(fit_units),
            "source_stack_pools": len(source_stack_cache),
            "full_P_target_prediction_units": len(target_predictions),
            "model_artifact_slots_audited": 3 * len(fit_units),
            "new_matched_X1_parameter_sets": len(new_x1_units),
            "exact_old_X1_reuses": len(reused_x1_units),
        },
        "independence_boundary": {
            "reference": "review/matched_eta_reference.py pinned Gate4 replay helpers",
            "reused": ["pinned legacy processed-data/G primitives", "pinned selected P cache parameters", "pinned original source-only eta0 selector summary", "pinned legacy X0/X1 model parameters for exact identity/replay"],
            "not_imported": ["current matched_eta producer fit/score/select code"],
            "not_performed": ["new K2 optimization/refit", "eta/grid search", "target-domain selection or calibration", "Card B", "population or fresh-replication inference"],
            "source_selector_scope": "pinned source-only summary reranked by frozen tie rule; per-fold selector scores are not independently replayed",
        },
        "provenance_note": "Earlier preparatory review included an incidental broad READ of already-exposed LEGACY cached unit/NLL fields; those values did not determine or alter frozen choices. This Gate2 replay independently recomputes current matched_eta scores after explicit Main release.",
    }


def _animal_anesthesia_sets(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        result[str(row["animal"])].add(str(row["anesthesia"]))
    return result


def _anesthesia_partition(rows: Sequence[Mapping[str, Any]], weights: np.ndarray,
                          scores: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row["anesthesia"])].append(index)
    deltas = [float(x1) - float(x0)
              for x1, x0 in zip(scores["matched_X1"], scores["matched_X0"])]
    for anesthesia, positions in groups.items():
        mass = math.fsum(float(weights[index]) for index in positions)
        contribution = math.fsum(float(weights[index]) * deltas[index]
                                 for index in positions)
        result["AN" + anesthesia] = {
            "rows": len(positions),
            "units": len({str(rows[index]["unit"]) for index in positions}),
            "physical_animals": len({str(rows[index]["animal"]) for index in positions}),
            "weight_mass": mass,
            "primary_weighted_contribution": contribution,
            "conditional_weighted_delta_descriptive_only": contribution / mass if mass else None,
        }
    animal_sets = _animal_anesthesia_sets(rows)
    result["cross_anesthesia_physical_animals"] = sorted(
        animal for animal, groups_for_animal in animal_sets.items()
        if len(groups_for_animal) > 1)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="immutable matched_eta real_run bundle")
    parser.add_argument("--main-release-receipt", type=Path, required=True,
                        help="Main's post-run replay release receipt")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT,
                        help="review-only JSON report destination")
    args = parser.parse_args(argv)
    ref.enforce_runtime_boundary()
    try:
        replay = ref.load_real_replay_inputs(args.bundle, args.main_release_receipt)
        report = audit_loaded_bundle(replay)
    except Exception as error:
        report = {
            "schema": "toyoshima_shape_generalization_matched_eta_gate2_independent_review_v1",
            "status": "audit_execution_failed",
            "technical_numeric_review": "INCOMPLETE",
            "scientific_status": "NOT_ASSESSED_BY_NUMERIC_GATE",
            "independent_replay_performed": False,
            "error_type": type(error).__name__, "error": str(error),
            "report_path": str(args.report),
        }
    report["report_path"] = str(args.report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, sort_keys=True, ensure_ascii=False,
                                      allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False))
    return 0 if report.get("status") == "technical_numeric_replay_complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())

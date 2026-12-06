"""Compare frozen Card 1 independent reference artifacts to serialized producer outputs.

This script performs no real-data fitting or CV; it only joins and compares JSON outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
REVIEW = ROOT / "experiments/toyoshima_operator_transport_round" / "review"
REF_PATH = REVIEW / "card1_reference.json"
DESIGN_PATH = ROOT / "experiments/toyoshima_operator_transport_round" / "DESIGN.zh-CN.md"
PROTOCOL_PATH = ROOT / "experiments/toyoshima_operator_transport_round" / "protocol.json"
CACHE_PATH = ROOT / "experiments/toyoshima_predictive_state_round" / "card3_state_cache.json"
PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency" / "source_plan.json"
EXPECTED = {
    "design": "8e643f7a1199f385f74463f0bef114fccf41d45cd26acb04a657a8341c89c294",
    "protocol": "ff14165cc6405847f0ded321f0d53ddb1c1c912459dd4ca877a1e5a277ad7f53",
    "cache": "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    "plan": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
    "preflight": "a0f11607801c9503934fb0ee06435c789069805079af406f1c011f6261066c1f",
    "preflight_script": "13cfb2f6b4fbf4e79b1cfe4eea75f3c63c00c35aa392d533ce3d6be0d8e04020",
}
FROZEN_DEPENDENCY_PINS = {
    "accepted_state_round_card3_results": "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    "accepted_state_round_protocol": "dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb",
    "frozen_state_cache": EXPECTED["cache"],
    "reused_temporal_order_protocol": "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
    "reused_triple_mask_card3_results": "bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605",
    "source_plan": EXPECTED["plan"],
}
ABS_TOL = 3e-10
REL_TOL = 1e-10
LAMBDA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
SMOKE_ANIMALS = {"1", "15", "17", "23"}
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")


class Audit:
    def __init__(self) -> None:
        self.numeric_count = 0
        self.max_abs = 0.0
        self.max_rel = 0.0
        self.worst_path: str | None = None
        self.failures: list[dict[str, Any]] = []
        self.exact_checks = 0
        self.counts: Counter[str] = Counter()

    def exact(self, path: str, expected: Any, observed: Any) -> None:
        self.exact_checks += 1
        if expected != observed:
            self.failures.append({"path": path, "expected": expected, "observed": observed})

    def number(self, path: str, expected: Any, observed: Any) -> None:
        self.numeric_count += 1
        if expected is None or observed is None:
            self.exact(path, expected, observed)
            return
        try:
            left = float(expected)
            right = float(observed)
        except (TypeError, ValueError, OverflowError):
            self.exact(path, expected, observed)
            return
        if not math.isfinite(left) or not math.isfinite(right):
            self.failures.append({"path": path, "expected": expected, "observed": observed, "reason": "nonfinite_numeric"})
            return
        difference = abs(left - right)
        relative = difference / max(abs(left), abs(right), 1e-300)
        if difference > self.max_abs:
            self.max_abs = difference
            self.worst_path = path
        self.max_rel = max(self.max_rel, relative)
        if difference > ABS_TOL + REL_TOL * max(abs(left), abs(right)):
            self.failures.append({"path": path, "expected": left, "observed": right, "abs_diff": difference, "rel_diff": relative})

    def vector(self, path: str, expected: Any, observed: Any) -> None:
        if not isinstance(expected, list) or not isinstance(observed, list):
            self.exact(path, expected, observed)
            return
        self.exact(path + ".length", len(expected), len(observed))
        for index, (left, right) in enumerate(zip(expected, observed)):
            self.number(f"{path}[{index}]", left, right)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def require_pinned_inputs(audit: Audit, ref: dict[str, Any]) -> dict[str, str]:
    actual = {
        "design": sha256(DESIGN_PATH),
        "protocol": sha256(PROTOCOL_PATH),
        "cache": sha256(CACHE_PATH),
        "plan": sha256(PLAN_PATH),
        "preflight": sha256(ROOT / "experiments/toyoshima_operator_transport_round" / "preflight.json"),
        "preflight_script": sha256(ROOT / "experiments/toyoshima_operator_transport_round" / "preflight.py"),
    }
    for name in ("design", "protocol", "cache", "plan"):
        audit.exact(f"pinned_input.{name}", EXPECTED[name], actual[name])
        reference_name = {"cache": "state_cache", "plan": "source_plan"}.get(name, name)
        reference_pin = ref["provenance"]["input_hashes"][reference_name]["sha256"]
        audit.exact(f"reference_input.{name}", EXPECTED[name], reference_pin)
    for name in ("preflight", "preflight_script"):
        audit.exact(f"pinned_input.{name}", EXPECTED[name], actual[name])
    return actual


def validate_receipt(audit: Audit, result_path: Path, receipt_path: Path, producer: dict[str, Any], expected_phase: str) -> dict[str, Any]:
    receipt = read_json(receipt_path)
    audit.exact(f"receipt.{expected_phase}.exit_status", 0, receipt.get("exit_status"))
    audit.exact(f"receipt.{expected_phase}.status", "success", receipt.get("status"))
    audit.exact(f"receipt.{expected_phase}.phase", expected_phase, receipt.get("phase"))
    audit.exact(f"receipt.{expected_phase}.output", result_path.as_posix(), receipt.get("output"))
    audit.exact(f"receipt.{expected_phase}.output_sha256", sha256(result_path), receipt.get("output_sha256"))
    audit.exact(f"receipt.{expected_phase}.design_sha256", EXPECTED["design"], receipt.get("design_sha256"))
    audit.exact(f"receipt.{expected_phase}.protocol_sha256", EXPECTED["protocol"], receipt.get("protocol_sha256"))
    audit.exact(f"receipt.{expected_phase}.preflight_sha256", EXPECTED["preflight"], receipt.get("preflight_sha256"))
    audit.exact(f"receipt.{expected_phase}.preflight_script_sha256", EXPECTED["preflight_script"], receipt.get("preflight_script_sha256"))
    for pin, expected in FROZEN_DEPENDENCY_PINS.items():
        audit.exact(f"receipt.{expected_phase}.dependency_pin.{pin}", expected, receipt.get("new_protocol_pins", {}).get(pin))
    for relative, expected in receipt.get("code_pins", {}).items():
        audit.exact(f"receipt.{expected_phase}.code_pin.{relative}", expected, sha256(ROOT / relative))
    audit.exact(f"result.{expected_phase}.protocol_sha256", EXPECTED["protocol"], producer.get("protocol_sha256"))
    audit.exact(f"result.{expected_phase}.design_sha256", EXPECTED["design"], producer.get("design_sha256"))
    return receipt


def expected_record_slots(plan: dict[str, Any], cache: dict[str, Any]) -> dict[str, dict[str, Any]]:
    ready: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for state in cache["states"]:
        ready.setdefault((str(state["record_id"]), str(state["neuron"])), []).append(state)
    slots: dict[str, dict[str, Any]] = {}
    for record in plan["records"]:
        record_id = str(record["sample_id"])
        animal = str(record["animal"])
        anesthesia = int(record["anesthesia"])
        for neuron in NEURONS:
            trace = sorted(ready.get((record_id, neuron), ()), key=lambda item: int(item["j"]))
            label_status = record["labels"]["literal_primary_rows"][neuron]["status"]
            status = "missing_label" if label_status != "present" else ("present" if trace else "present_without_trace")
            unit_id = f"animal={animal}|AN={anesthesia}|neuron={neuron}"
            slots[record_id + "|" + neuron] = {
                "animal": animal,
                "AN": anesthesia,
                "neuron": neuron,
                "record_id": record_id,
                "label_status": label_status,
                "status": status,
                "present_trace": bool(trace),
                "L": len(trace) if trace else None,
                "unit_id": unit_id,
                "early_rows": int(bool(trace)),
                "final_rows": int(bool(trace)),
            }
    return slots


def map_by(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    mapped = {str(row[key]): row for row in rows}
    if len(mapped) != len(rows):
        raise ValueError(f"duplicate {key} values")
    return mapped


def check_record_slots(audit: Audit, producer: dict[str, Any], plan: dict[str, Any], cache: dict[str, Any], phase_animals: set[str] | None = None) -> None:
    expected = expected_record_slots(plan, cache)
    observed = {row["record_id"] + "|" + row["neuron"]: row for row in producer["record_slots"]}
    audit.exact("record_slots.count", 80, len(observed))
    audit.exact("record_slots.keys", sorted(expected), sorted(observed))
    for key in sorted(set(expected) & set(observed)):
        left, right = expected[key], observed[key]
        for field in ("animal", "AN", "neuron", "record_id", "label_status", "status", "present_trace", "L", "unit_id", "early_rows", "final_rows"):
            audit.exact(f"record_slot.{key}.{field}", left[field], right.get(field))
        audit.exact(f"record_slot.{key}.phase_selected", left["animal"] in phase_animals if phase_animals is not None else True, right.get("phase_selected"))


def compare_source_rows(audit: Audit, reference: dict[str, Any], producer: dict[str, Any], unit_id: str, phase: str) -> None:
    reference_phase = "early" if phase == "early" else "relative_final"
    producer_phase = "early_rows" if phase == "early" else "final_rows"
    left_rows = reference["source_rows"][reference_phase]
    right_rows = producer["source"][producer_phase]
    audit.exact(f"{unit_id}.source.{phase}.row_count", len(left_rows), len(right_rows))
    for index, (left, right) in enumerate(zip(left_rows, right_rows)):
        path = f"{unit_id}.source.{phase}[{index}]"
        for field in ("animal", "record_id"):
            other = "donor" if field == "animal" else field
            audit.exact(f"{path}.{field}", left[field], right.get(other))
        audit.exact(f"{path}.input_index", left["j"], right.get("input_index"))
        audit.exact(f"{path}.target_index", left["j"] + 1, right.get("target_index"))
        audit.vector(f"{path}.input_raw", left["input_raw"], right.get("input_raw"))
        audit.vector(f"{path}.target_raw", left["target_raw"], right.get("target_raw"))
        audit.number(f"{path}.weight", left["source_weight"], right.get("weight"))


def compare_inner_cv(audit: Audit, reference: dict[str, Any], producer: dict[str, Any], unit_id: str, family: str, key: str) -> None:
    ref_cv = reference["fits"][family]["inner_cv"]
    prod_cv = producer["source"][key]
    audit.exact(f"{unit_id}.{family}.cv.status", "selected", prod_cv.get("status"))
    audit.exact(f"{unit_id}.{family}.cv.active_animals", sorted((fold["validation_animal"] for fold in ref_cv["validation_folds"]), key=int), prod_cv.get("active_animals"))
    audit.exact(f"{unit_id}.{family}.cv.lambda_grid", list(LAMBDA_GRID), [float(value) for value in ref_cv["lambda_grid"]])
    ref_cells: dict[tuple[str, str], float] = {}
    for fold in ref_cv["validation_folds"]:
        animal = str(fold["validation_animal"])
        for evaluation in fold["lambda_evaluations"]:
            ref_cells[(animal, repr(float(evaluation["lambda"])))] = float(evaluation["validation_animal_MSE3"])
    audit.exact(f"{unit_id}.{family}.cv.cell_count", len(ref_cells), sum(len(cells) for cells in prod_cv.get("animal_losses", {}).values()))
    for (animal, lam), value in ref_cells.items():
        audit.number(f"{unit_id}.{family}.cv.{animal}.{lam}", value, prod_cv.get("animal_losses", {}).get(animal, {}).get(lam))
    for evaluation in ref_cv["mean_validation_MSE3_by_lambda"]:
        lam = repr(float(evaluation["lambda"]))
        audit.number(f"{unit_id}.{family}.cv.mean.{lam}", evaluation["mean_validation_animal_MSE3"], prod_cv.get("mean_loss", {}).get(lam))
    audit.number(f"{unit_id}.{family}.cv.selected_lambda", ref_cv["selected_lambda"], prod_cv.get("selected_lambda"))
    audit.number(f"{unit_id}.{family}.cv.selected_risk", ref_cv["selected_mean_validation_MSE3"], prod_cv.get("selected_cv_loss"))


def compare_unit(audit: Audit, reference: dict[str, Any], producer: dict[str, Any], scope: str) -> None:
    unit_id = reference["unit_id"]
    path = f"{scope}.{unit_id}"
    audit.exact(path + ".status", reference["status"], producer.get("status"))
    audit.exact(path + ".target_record_ids", reference["target_record_ids"], producer.get("present_record_ids"))
    audit.exact(path + ".expected_record_ids", sorted(reference["target_record_ids"] + producer.get("missing_record_ids", []), key=int), producer.get("expected_record_ids"))
    audit.exact(path + ".missing_record_ids", producer.get("missing_record_ids", []), sorted([rid for rid in producer.get("expected_record_ids", []) if rid not in reference["target_record_ids"]], key=int))
    if reference["status"] != "scored":
        return
    src = producer.get("source")
    if src is None:
        audit.failures.append({"path": path + ".source", "reason": "missing_source_for_scored_unit"})
        return
    audit.exact(path + ".D_s", reference["D_s"], src.get("D_s"))
    audit.exact(path + ".R_a", {item["animal"]: item["R_a"] for item in reference["source_donors"]}, src.get("R_a"))
    audit.exact(path + ".source_record_count", reference["source_record_count"], src.get("early_row_count"))
    for phase in ("early", "relative_final"):
        compare_source_rows(audit, reference, producer, unit_id, phase)
    moments = reference["early_only_source_normalizer"]
    producer_moments = src["moments"]
    audit.vector(path + ".normalizer.mean", moments["mean"], producer_moments.get("mean"))
    audit.vector(path + ".normalizer.scale", moments["scale"], producer_moments.get("scale"))
    audit.exact(path + ".normalizer.weighted_state_count", moments["weighted_state_count"], producer_moments.get("n_blocks"))
    audit.number(path + ".normalizer.weight_sum", moments["weight_sum"], producer_moments.get("state_weight_sum"))
    audit.vector(path + ".M_E_common", reference["source_baselines"]["M_E_common"], src["constant_means"]["ME"]["mean"])
    audit.vector(path + ".M_L_common", reference["source_baselines"]["M_L_common"], src["constant_means"]["ML"]["mean"])
    compare_inner_cv(audit, reference, producer, unit_id, "T_E", "cv_early")
    compare_inner_cv(audit, reference, producer, unit_id, "T_L", "cv_final")
    for family, producer_key in (("T_E", "outer_fit_early"), ("T_L", "outer_fit_final")):
        ref_fit = reference["fits"][family]["outer_fit"]
        prod_fit = src[producer_key]
        audit.number(f"{path}.{family}.outer.lambda", ref_fit["lambda"], prod_fit.get("lambda"))
        audit.vector(f"{path}.{family}.outer.intercept", ref_fit["intercept"], prod_fit.get("b"))
        for i, row in enumerate(ref_fit["slope_out_by_in"]):
            audit.vector(f"{path}.{family}.outer.A[{i}]", row, prod_fit.get("A", [])[i] if i < len(prod_fit.get("A", [])) else None)
        audit.exact(f"{path}.{family}.outer.rows", ref_fit["training_source_rows"], prod_fit.get("n_rows"))
        audit.exact(f"{path}.{family}.outer.rank", 4, prod_fit.get("rank"))
    pred_rows = producer.get("target_rows", [])
    pred_by = {(str(row["record_id"]), str(row["phase"])): row for row in pred_rows}
    audit.exact(path + ".target_row_count", 2 * len(reference["target_record_ids"]), len(pred_rows))
    aliases = {
        "early": {"T_E": "TE_early", "P": "P_early", "M_E": "ME_early"},
        "relative_final": {"T_E": "TE_final", "T_L": "TL_final", "P": "P_final", "M_E": "ME_final", "M_L": "ML_final"},
    }
    for phase in ("early", "relative_final"):
        for expected_row in reference["target_predictions"][phase]:
            phase_name = "early" if phase == "early" else "final"
            observed = pred_by.get((str(expected_row["record_id"]), phase_name))
            row_path = f"{path}.target.{phase}.{expected_row['record_id']}"
            if observed is None:
                audit.failures.append({"path": row_path, "reason": "missing_target_row"})
                continue
            for field in ("input_raw", "target_raw"):
                audit.vector(row_path + "." + field, expected_row[field], observed.get(field))
            audit.vector(row_path + ".input_common", expected_row["input_common"], observed.get("input_z"))
            audit.vector(row_path + ".target_common", expected_row["target_common"], observed.get("target_z"))
            for model, producer_field in aliases[phase].items():
                ref_pred = expected_row["predictions"][model]
                audit.vector(row_path + "." + model + ".prediction", ref_pred["prediction_common"], observed.get("predictions", {}).get(producer_field))
                audit.number(row_path + "." + model + ".MSE3", ref_pred["MSE3"], observed.get("losses", {}).get(producer_field))
            audit.number(row_path + ".target_weight", 1.0 / len(reference["target_record_ids"]), observed.get("weight"))
            audit.exact(row_path + ".unit_id", unit_id, observed.get("target_unit_id"))
            audit.exact(row_path + ".input_index", expected_row["j"], observed.get("input_index"))
    # Derive fold-level means and contrasts from the independently stored per-record losses.
    unit_values: dict[str, float] = {}
    base_aliases = {
        "TE_early": ("early", "T_E"),
        "P_early": ("early", "P"),
        "ME_early": ("early", "M_E"),
        "TE_final": ("relative_final", "T_E"),
        "TL_final": ("relative_final", "T_L"),
        "P_final": ("relative_final", "P"),
        "ME_final": ("relative_final", "M_E"),
        "ML_final": ("relative_final", "M_L"),
    }
    for field, (phase, model) in base_aliases.items():
        unit_values[field] = sum(row["predictions"][model]["MSE3"] for row in reference["target_predictions"][phase]) / len(reference["target_predictions"][phase])
    unit_values["delta_late"] = unit_values["TE_final"] - unit_values["TL_final"]
    unit_values["gamma_vs_persistence"] = (unit_values["TE_final"] - unit_values["P_final"]) - (unit_values["TE_early"] - unit_values["P_early"])
    unit_values["TE_final_minus_P_final"] = unit_values["TE_final"] - unit_values["P_final"]
    unit_values["TE_final_minus_ME_final"] = unit_values["TE_final"] - unit_values["ME_final"]
    unit_values["TE_final_minus_ML_final"] = unit_values["TE_final"] - unit_values["ML_final"]
    unit_values["TE_final_minus_TE_early"] = unit_values["TE_final"] - unit_values["TE_early"]
    for field, value in unit_values.items():
        audit.number(f"{path}.unit_value.{field}", value, producer.get("unit_values", {}).get(field))


def compare_full_hierarchy(audit: Audit, ref: dict[str, Any], producer: dict[str, Any]) -> None:
    field_alias = {
        ("T_E", "early"): "TE_early",
        ("P", "early"): "P_early",
        ("M_E", "early"): "ME_early",
        ("T_E", "relative_final"): "TE_final",
        ("T_L", "relative_final"): "TL_final",
        ("P", "relative_final"): "P_final",
        ("M_E", "relative_final"): "ME_final",
        ("M_L", "relative_final"): "ML_final",
    }
    for key, risk in ref["risk_hierarchy"].items():
        model, phase = key.split("|")
        field = field_alias[(model, phase)]
        audit.number(f"hierarchy.group.{key}", risk["group_animal_equal_mean_MSE3"], producer["summary"]["metrics"][field]["mean"])
        prod_units = map_by(producer["unit_rows"], "target_unit_id")
        ref_units = map_by([row for row in ref["units"] if row["status"] == "scored"], "unit_id")
        risk_an_groups: dict[str, list[float]] = {}
        producer_an_groups: dict[str, list[float]] = {}
        for unit_id, value in risk["unit_MSE3"].items():
            reference_unit = ref_units[unit_id]
            pair_key = f"animal={reference_unit['animal']}|AN={reference_unit['AN']}"
            risk_an_groups.setdefault(pair_key, []).append(float(value))
            producer_an_groups.setdefault(pair_key, []).append(float(prod_units[unit_id][field]))
            audit.number(f"hierarchy.unit.{key}.{unit_id}", value, prod_units[unit_id][field])
        audit.exact(f"hierarchy.animal_AN.keys.{key}", sorted(risk["animal_AN_MSE3"]), sorted(producer_an_groups))
        for pair_key, value in risk["animal_AN_MSE3"].items():
            audit.number(f"hierarchy.animal_AN.reference_consistency.{key}.{pair_key}", value, sum(risk_an_groups[pair_key]) / len(risk_an_groups[pair_key]))
            audit.number(f"hierarchy.animal_AN.producer.{key}.{pair_key}", value, sum(producer_an_groups[pair_key]) / len(producer_an_groups[pair_key]))
        rows_by_animal = map_by(producer["animal_rows"], "animal")
        for animal, value in risk["animal_MSE3"].items():
            audit.number(f"hierarchy.animal.{key}.{animal}", value, rows_by_animal[animal]["values"][field])
    contrast_alias = {
        "delta_late_operator": "delta_late",
        "relative_to_persistence_change": "gamma_vs_persistence",
        "T_E_late_vs_P": "TE_final_minus_P_final",
        "T_E_late_vs_M_E": "TE_final_minus_ME_final",
        "T_E_late_vs_M_L": "TE_final_minus_ML_final",
        "T_E_raw_early_late_change": "TE_final_minus_TE_early",
    }
    rows_by_animal = map_by(producer["animal_rows"], "animal")
    for contrast in ref["paired_animal_equal_contrasts"]:
        field = contrast_alias[contrast["name"]]
        for animal, value in contrast["per_animal"].items():
            audit.number(f"contrast.{contrast['name']}.{animal}", value, rows_by_animal[animal]["values"][field])
        audit.number(f"contrast.{contrast['name']}.group", contrast["group_animal_equal_mean"], producer["summary"]["metrics"][field]["mean"])


def compare_one_result(audit: Audit, ref: dict[str, Any], producer: dict[str, Any], scope: str, allowed_animals: set[str] | None = None) -> dict[str, int]:
    ref_units = [row for row in ref["units"] if allowed_animals is None or row["animal"] in allowed_animals]
    prod_units = [row for row in producer["folds"] if allowed_animals is None or row["animal"] in allowed_animals]
    ref_map = map_by(ref_units, "unit_id")
    prod_map = map_by(prod_units, "target_unit_id")
    audit.exact(scope + ".unit_count_reference", len(ref_map), len(ref_map))
    audit.exact(scope + ".unit_count_producer", len(ref_map), len(prod_map))
    audit.exact(scope + ".unit_keys", sorted(ref_map), sorted(prod_map))
    for unit_id in sorted(set(ref_map) & set(prod_map)):
        compare_unit(audit, ref_map[unit_id], prod_map[unit_id], scope)
    source_rows_early = sum(len(row["source_rows"]["early"]) for row in ref_units if row["status"] == "scored")
    source_rows_final = sum(len(row["source_rows"]["relative_final"]) for row in ref_units if row["status"] == "scored")
    producer_source_rows_early = sum((row.get("source") or {}).get("early_row_count", 0) for row in prod_map.values())
    producer_source_rows_final = sum((row.get("source") or {}).get("final_row_count", 0) for row in prod_map.values())
    cv_cells_reference = sum(
        len(fold["lambda_evaluations"])
        for row in ref_units if row["status"] == "scored"
        for family in ("T_E", "T_L")
        for fold in row["fits"][family]["inner_cv"]["validation_folds"]
    )
    cv_cells_producer = sum(
        sum(len(cells) for cells in (row.get("source") or {}).get(key, {}).get("animal_losses", {}).values())
        for row in prod_map.values()
        for key in ("cv_early", "cv_final")
    )
    outer_fits = sum(2 for row in ref_units if row["status"] == "scored")
    audit.exact(scope + ".source_rows.early", source_rows_early, producer_source_rows_early)
    audit.exact(scope + ".source_rows.relative_final", source_rows_final, producer_source_rows_final)
    audit.exact(scope + ".inner_lambda_validation_cells", cv_cells_reference, cv_cells_producer)
    if allowed_animals is None:
        audit.exact(scope + ".expected_source_rows_early", 482, source_rows_early)
        audit.exact(scope + ".expected_source_rows_final", 482, source_rows_final)
        audit.exact(scope + ".expected_outer_fits", 126, outer_fits)
        audit.exact(scope + ".expected_inner_lambda_validation_cells", 5544, cv_cells_reference)
        audit.exact(scope + ".reference_all76_early_source_rows", 569, ref["coverage"]["source_row_counts_by_scope_and_phase"]["all76"]["early"])
        audit.exact(scope + ".reference_all76_final_source_rows", 569, ref["coverage"]["source_row_counts_by_scope_and_phase"]["all76"]["relative_final"])
        audit.exact(scope + ".reference_unsupported13_early_source_rows", 87, ref["coverage"]["source_row_counts_by_scope_and_phase"]["unsupported13"]["early"])
        audit.exact(scope + ".reference_unsupported13_final_source_rows", 87, ref["coverage"]["source_row_counts_by_scope_and_phase"]["unsupported13"]["relative_final"])
        audit.exact(scope + ".target_rows.early", 65, producer["summary"]["coverage"]["target_rows"]["early"])
        audit.exact(scope + ".target_rows.final", 65, producer["summary"]["coverage"]["target_rows"]["final"])
        producer_outer_fits = sum(
            int((row.get("source") or {}).get("outer_fit_early", {}).get("status") == "ok")
            + int((row.get("source") or {}).get("outer_fit_final", {}).get("status") == "ok")
            for row in prod_map.values()
        )
        audit.exact(scope + ".outer_fits.producer", 126, producer_outer_fits)
        compare_full_hierarchy(audit, ref, producer)
        check_record_slots(audit, producer, read_json(PLAN_PATH), read_json(CACHE_PATH))
        for model, producer_model in (("T_E", "TE"), ("T_L", "TL")):
            expected_counts = {repr(float(item["lambda"])): int(item["unit_count"]) for item in ref["lambda_selection_counts"][model] if item["unit_count"]}
            audit.exact(scope + f".lambda_counts.{model}", expected_counts, producer["summary"]["lambda_counts"][producer_model])
    else:
        check_record_slots(audit, producer, read_json(PLAN_PATH), read_json(CACHE_PATH), allowed_animals)
        audit.exact(scope + ".target_rows.early", 20, producer["summary"]["coverage"]["target_rows"]["early"])
        audit.exact(scope + ".target_rows.final", 20, producer["summary"]["coverage"]["target_rows"]["final"])
        audit.exact(scope + ".scored_units", 18, producer["summary"]["coverage"]["scored_units"])
        audit.exact(scope + ".unsupported_units", 6, producer["summary"]["coverage"]["unsupported_units"])
        audit.exact(scope + ".record_slots.selected", 28, producer["summary"]["coverage"]["record_slots"]["phase_selected"])
    return {
        "units_reference": len(ref_map),
        "units_producer": len(prod_map),
        "scored_reference": sum(row["status"] == "scored" for row in ref_map.values()),
        "scored_producer": sum(row["status"] == "scored" for row in prod_map.values()),
        "source_rows_early_reference": source_rows_early,
        "source_rows_early_producer": producer_source_rows_early,
        "source_rows_relative_final_reference": source_rows_final,
        "source_rows_relative_final_producer": producer_source_rows_final,
        "outer_fits": outer_fits,
        "inner_lambda_validation_cells_reference": cv_cells_reference,
        "inner_lambda_validation_cells_producer": cv_cells_producer,
        "target_rows_early": producer["summary"]["coverage"]["target_rows"]["early"],
        "target_rows_final": producer["summary"]["coverage"]["target_rows"]["final"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JSON-only independent Card 1 technical comparator")
    parser.add_argument("--producer", required=True, type=Path, help="Card 1 result JSON")
    parser.add_argument("--receipt", required=True, type=Path, help="matching run receipt JSON")
    parser.add_argument("--output", required=True, type=Path, help="comparison JSON under review/")
    parser.add_argument("--smoke", type=Path, help="optional matching smoke result JSON")
    parser.add_argument("--smoke-receipt", type=Path, help="optional smoke receipt JSON")
    args = parser.parse_args(argv)
    audit = Audit()
    ref = read_json(REF_PATH)
    producer = read_json(args.producer)
    plan = read_json(PLAN_PATH)
    cache = read_json(CACHE_PATH)
    input_hashes = require_pinned_inputs(audit, ref)
    expected_phase = "full" if args.smoke is None else "full"
    receipt = validate_receipt(audit, args.producer, args.receipt, producer, expected_phase)
    if producer.get("phase") != "full":
        audit.exact("producer.phase", "full", producer.get("phase"))
    if producer.get("summary", {}).get("coverage", {}).get("executed_unit_slots") != 76:
        audit.exact("producer.full.executed_unit_slots", 76, producer.get("summary", {}).get("coverage", {}).get("executed_unit_slots"))
    coverage = compare_one_result(audit, ref, producer, "full")
    smoke_coverage = None
    smoke_provenance = None
    if args.smoke is not None:
        if args.smoke_receipt is None:
            raise ValueError("--smoke-receipt is required with --smoke")
        smoke = read_json(args.smoke)
        smoke_receipt = validate_receipt(audit, args.smoke, args.smoke_receipt, smoke, "smoke")
        if smoke.get("phase") != "smoke":
            audit.exact("smoke.phase", "smoke", smoke.get("phase"))
        audit.exact("smoke.target_animals", sorted(SMOKE_ANIMALS, key=int), sorted(smoke_receipt.get("smoke_target_animals", []), key=int))
        smoke_coverage = compare_one_result(audit, ref, smoke, "smoke", SMOKE_ANIMALS)
        smoke_provenance = {
            "result_path": args.smoke.as_posix(),
            "result_sha256": sha256(args.smoke),
            "receipt_path": args.smoke_receipt.as_posix(),
            "receipt_sha256": sha256(args.smoke_receipt),
            "status": smoke_receipt.get("status"),
            "exit_status": smoke_receipt.get("exit_status"),
        }
    script_path = Path(__file__).resolve()
    status = "PASS_NUMERIC_COMPARISON" if not audit.failures else "FAIL_NUMERIC_COMPARISON"
    if "superseded" in args.producer.as_posix():
        status = "NONCANONICAL_ARCHIVE_" + status
    result = {
        "schema": "toyoshima_operator_transport_card1_independent_comparison_v1",
        "status": status,
        "exit_status": 0 if not audit.failures else 1,
        "comparison_only_no_fitting": True,
        "tolerance": {"absolute": ABS_TOL, "relative": REL_TOL, "rule": "abs(diff) <= abs_tol + rel_tol*max(abs(reference),abs(producer))", "role": "predeclared implementation-comparison tolerance; not a scientific threshold"},
        "command": ["python3", script_path.relative_to(ROOT).as_posix(), *sys.argv[1:]],
        "provenance": {
            "script": {"path": script_path.relative_to(ROOT).as_posix(), "sha256": sha256(script_path)},
            "reference": {"path": REF_PATH.relative_to(ROOT).as_posix(), "sha256": sha256(REF_PATH)},
            "reference_script": ref["provenance"]["reference_script"],
            "inputs": input_hashes,
            "producer": {"path": args.producer.as_posix(), "sha256": sha256(args.producer), "receipt_path": args.receipt.as_posix(), "receipt_sha256": sha256(args.receipt), "status": receipt.get("status"), "exit_status": receipt.get("exit_status"), "code_pins": receipt.get("code_pins")},
            "smoke": smoke_provenance,
        },
        "coverage": {"full": coverage, "smoke": smoke_coverage},
        "checks": {"numeric_comparisons": audit.numeric_count, "exact_comparisons": audit.exact_checks, "max_abs_difference": audit.max_abs, "max_relative_difference": audit.max_rel, "max_abs_path": audit.worst_path, "failures": audit.failures},
        "scope_note": "Unsupported no-present units have their frozen status/record-slot support compared; producer intentionally has no per-fold source fit output for them. Independent source rows are reconstructed for all 76 units in the reference, while numerical producer-source rows are directly compared for all 63 scored folds.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": status, "comparison": args.output.as_posix(), "numeric_comparisons": audit.numeric_count, "exact_comparisons": audit.exact_checks, "max_abs_difference": audit.max_abs, "max_abs_path": audit.worst_path, "failures": len(audit.failures), "exit_status": result["exit_status"]}, ensure_ascii=False, sort_keys=True))
    return result["exit_status"]


if __name__ == "__main__":
    raise SystemExit(main())

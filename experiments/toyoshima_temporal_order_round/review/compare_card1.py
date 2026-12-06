#!/usr/bin/env python3
"""Read-only numerical audit of the completed Card 1 producer artifacts.

This compares the already prepared independent reference with saved results;
it does not import producer modules, fit models, or rerun the science output.
Run with ``python -B``. Writes only review/card1_review.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ROUND = ROOT / "experiments/toyoshima_temporal_order_round"
REF_PATH = HERE / "reference_card1.json"
FULL_PATH = ROUND / "card1_results.json"
FULL_RECEIPT_PATH = ROUND / "card1_receipt.json"
SMOKE_PATH = ROUND / "card1_smoke_results.json"
SMOKE_RECEIPT_PATH = ROUND / "card1_smoke_receipt.json"
PREFLIGHT_PATH = ROUND / "preflight.json"
PROTOCOL_PATH = ROUND / "protocol.json"
DESIGN_PATH = ROUND / "DESIGN.zh-CN.md"
STATE_CACHE_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json"
OLD_CARD3_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json"
OLD_PROTOCOL_PATH = ROOT / "experiments/toyoshima_predictive_state_round/protocol.json"
SOURCE_PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
OUTPUT_PATH = HERE / "card1_review.json"
TOL = 2e-9
EXPECTED_SHA = {
    "full_results": "a375dfa0849951fe43248924c3697009a09d3ff6890424b9fb0f3b2307c653da",
    "full_receipt": "cc070731aa3f995d9e4731742d65e1557beef5a2a445c3cef36a135c2e76726b",
    "smoke_results": "53b1253b749993c48fe2f39642c800504de8ec0d8e09fced0a37aa80d4e6dc94",
    "smoke_receipt": "a574ae5aefeb0f008c4304ce675fb42b6383405c79cb29289b4a87cbf4de7599",
    "design": "912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5",
    "protocol": "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
    "state_cache": "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    "old_card3_results": "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    "old_protocol": "dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb",
    "source_plan": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
}
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")


def load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_float(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


class Audit:
    def __init__(self) -> None:
        self.checks: dict[str, bool] = {}
        self.errors: list[dict[str, Any]] = []
        self.max_abs: dict[str, float] = defaultdict(float)
        self.comparison_counts: Counter[str] = Counter()

    def check(self, name: str, ok: bool, detail: Any = None) -> None:
        self.checks[name] = bool(ok)
        if not ok:
            self.errors.append({"check": name, "detail": detail})

    def exact(self, name: str, left: Any, right: Any) -> None:
        self.check(name, left == right, {"left": left, "right": right} if left != right else None)

    def close(self, category: str, name: str, left: Any, right: Any, tol: float = TOL) -> float:
        if not finite_float(left) or not finite_float(right):
            self.check(name, left == right, {"left": left, "right": right})
            return math.inf if left != right else 0.0
        delta = abs(float(left) - float(right))
        self.max_abs[category] = max(self.max_abs[category], delta)
        self.comparison_counts[category] += 1
        self.check(name, delta <= tol, {"left": left, "right": right, "abs_diff": delta, "tol": tol} if delta > tol else None)
        return delta

    def nested(self, category: str, name: str, left: Any, right: Any, path: str = "") -> float:
        if isinstance(left, dict) and isinstance(right, dict):
            keys_equal = set(left) == set(right)
            self.check(f"{name}:{path or 'keys'}", keys_equal, {"left_keys": sorted(left), "right_keys": sorted(right)} if not keys_equal else None)
            delta = 0.0
            for key in sorted(set(left) & set(right), key=str):
                delta = max(delta, self.nested(category, name, left[key], right[key], f"{path}.{key}" if path else str(key)))
            return delta
        if isinstance(left, list) and isinstance(right, list):
            self.check(f"{name}:{path or 'length'}", len(left) == len(right), {"left_len": len(left), "right_len": len(right)} if len(left) != len(right) else None)
            delta = 0.0
            for index, (a, b) in enumerate(zip(left, right)):
                delta = max(delta, self.nested(category, name, a, b, f"{path}[{index}]"))
            return delta
        if finite_float(left) and finite_float(right):
            d = abs(float(left) - float(right))
            self.max_abs[category] = max(self.max_abs[category], d)
            self.comparison_counts[category] += 1
            self.check(f"{name}:{path}", d <= TOL, {"left": left, "right": right, "abs_diff": d, "tol": TOL} if d > TOL else None)
            return d
        self.check(f"{name}:{path}", left == right, {"left": left, "right": right} if left != right else None)
        return 0.0


def unit_counts_by_animal(folds: Mapping[str, Mapping[str, Any]]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    animals = sorted({str(fold["animal"]) for fold in folds.values()}, key=lambda x: int(x))
    for animal in animals:
        rows = [fold for fold in folds.values() if str(fold["animal"]) == animal]
        out[animal] = (sum(fold["status"] == "scored" for fold in rows), len(rows))
    return out


def loss_stats(values: Mapping[str, float]) -> dict[str, Any]:
    ordered = [float(values[animal]) for animal in sorted(values, key=lambda x: int(x))]
    return {
        "animals": len(ordered),
        "mean": float(statistics.fmean(ordered)),
        "median": float(statistics.median(ordered)),
        "negative": sum(value < 0 for value in ordered),
        "positive": sum(value > 0 for value in ordered),
        "zero": sum(value == 0 for value in ordered),
    }


def main() -> None:
    audit = Audit()
    pins = {
        "full_results": FULL_PATH,
        "full_receipt": FULL_RECEIPT_PATH,
        "smoke_results": SMOKE_PATH,
        "smoke_receipt": SMOKE_RECEIPT_PATH,
        "design": DESIGN_PATH,
        "protocol": PROTOCOL_PATH,
        "state_cache": STATE_CACHE_PATH,
        "old_card3_results": OLD_CARD3_PATH,
        "old_protocol": OLD_PROTOCOL_PATH,
        "source_plan": SOURCE_PLAN_PATH,
    }
    actual_sha = {name: sha256(path) for name, path in pins.items()}
    for name, expected in EXPECTED_SHA.items():
        audit.check(f"pin:{name}", actual_sha[name] == expected, {"expected": expected, "actual": actual_sha[name]} if actual_sha[name] != expected else None)

    ref = load(REF_PATH)
    full = load(FULL_PATH)
    full_receipt = load(FULL_RECEIPT_PATH)
    smoke = load(SMOKE_PATH)
    smoke_receipt = load(SMOKE_RECEIPT_PATH)
    preflight = load(PREFLIGHT_PATH)
    protocol = load(PROTOCOL_PATH)
    source_plan = load(SOURCE_PLAN_PATH)
    state_cache = load(STATE_CACHE_PATH)
    old_card3 = load(OLD_CARD3_PATH)

    audit.check("full_receipt_success", full_receipt.get("status") == "success" and full_receipt.get("exit_status") == 0)
    audit.check("full_result_receipt_hash_matches", full_receipt.get("output_sha256") == actual_sha["full_results"])
    audit.check("full_receipt_phase", full_receipt.get("phase") == "full" and full.get("phase") == "full")
    audit.check("smoke_receipt_success", smoke_receipt.get("status") == "success" and smoke_receipt.get("exit_status") == 0)
    audit.check("smoke_result_receipt_hash_matches", smoke_receipt.get("output_sha256") == actual_sha["smoke_results"])
    audit.check("smoke_receipt_phase", smoke_receipt.get("phase") == "smoke" and smoke.get("phase") == "smoke")

    # Frozen inputs and preflight evidence, without opening raw signal files.
    audit.check("protocol_status_frozen", protocol.get("status") == "FROZEN_BEFORE_FIRST_NEW_FIT")
    audit.check("protocol_design_sha_matches_receipt", full_receipt.get("design_sha256") == EXPECTED_SHA["design"] and full_receipt.get("protocol_sha256") == EXPECTED_SHA["protocol"])
    audit.check("result_design_protocol_sha_match", full.get("design_sha256") == EXPECTED_SHA["design"] and full.get("protocol_sha256") == EXPECTED_SHA["protocol"])
    audit.check("new_protocol_pins_match", full_receipt.get("new_protocol_pins") == {
        "prior_protocol": EXPECTED_SHA["old_protocol"],
        "accepted_card3_results": EXPECTED_SHA["old_card3_results"],
        "frozen_card3_state_cache": EXPECTED_SHA["state_cache"],
    })
    prior_pins = full_receipt.get("prior_protocol_nested_pins", {})
    audit.check("nested_source_plan_pin_matches", prior_pins.get("source_plan") == EXPECTED_SHA["source_plan"])
    preflight_source = preflight.get("source_pins", {})
    audit.check("preflight_40_signal_label_pins_matched", preflight_source.get("count") == 40 and preflight_source.get("matched") == 40 and preflight_source.get("binding_checked") == 65 and preflight_source.get("binding_mismatches") == [])
    cache_pin = preflight.get("state_cache", {}).get("pins", {})
    audit.check("preflight_state_cache_40_pins_matched", cache_pin.get("count") == 40 and cache_pin.get("matched") == 40 and cache_pin.get("plan_cross_check_mismatches") == [])
    audit.check("protocol_old_nested_pin_set_matches_receipt", preflight.get("protocol_pins", {}).get("checked") == prior_pins)
    audit.check("reference_pins_match_independent_reference", ref.get("inputs", {}).get(str(STATE_CACHE_PATH.relative_to(ROOT))) == EXPECTED_SHA["state_cache"] and ref.get("inputs", {}).get(str(OLD_CARD3_PATH.relative_to(ROOT))) == EXPECTED_SHA["old_card3_results"] and ref.get("inputs", {}).get(str(SOURCE_PLAN_PATH.relative_to(ROOT))) == EXPECTED_SHA["source_plan"])

    # Cohort and record slots are checked against source-plan label metadata and cached states.
    metadata_by_record = {str(row["sample_id"]): row for row in source_plan["records"]}
    state_counts: Counter[tuple[str, str]] = Counter((str(state["record_id"]), str(state["neuron"])) for state in state_cache["states"] if state.get("status") == "ready")
    expected_slot_rows = {}
    expected_units = set()
    for record_id, metadata in metadata_by_record.items():
        animal = str(metadata["animal"])
        an = int(metadata["anesthesia"])
        for neuron in NEURONS:
            label = metadata["labels"]["literal_primary_rows"][neuron]
            present = label["status"] == "present"
            expected_states = int(state_counts.get((record_id, neuron), 0))
            expected_slot_rows[(record_id, animal, an, neuron)] = ("present" if present else "missing_label", expected_states)
            expected_units.add(f"animal={animal}|AN={an}|neuron={neuron}")
            audit.check(f"metadata_state_presence:{record_id}:{neuron}", present == (expected_states > 0))
    actual_slots = {
        (str(row["record_id"]), str(row["animal"]), int(row["AN"]), str(row["neuron"])): row
        for row in full.get("record_slots", [])
    }
    audit.check("record_slot_keys_are_unique", len(actual_slots) == len(full.get("record_slots", [])))
    audit.check("all_80_record_neuron_slots_match_metadata", set(actual_slots) == set(expected_slot_rows) and len(actual_slots) == 80)
    for slot_key, (status, states) in expected_slot_rows.items():
        row = actual_slots.get(slot_key)
        if row is None:
            continue
        audit.exact(f"record_slot_status:{slot_key}", row.get("status"), status)
        audit.exact(f"record_slot_state_count:{slot_key}", row.get("states"), states)
    record_statuses = Counter(row.get("status") for row in full.get("record_slots", []))
    audit.check("65_present_15_missing_record_slots", record_statuses == Counter({"present": 65, "missing_label": 15}))

    full_folds = {str(row["target_unit_id"]): row for row in full.get("folds", [])}
    smoke_folds = {str(row["target_unit_id"]): row for row in smoke.get("folds", [])}
    ref_folds = {str(row["target_unit_id"]): row for row in ref.get("E_folds", [])}
    old_folds = {str(row["target_unit_id"]): row for row in old_card3.get("folds", [])}
    unit_rows = {str(row["target_unit_id"]): row for row in full.get("unit_rows", [])}
    audit.check("76_full_units_match_metadata", set(full_folds) == expected_units and len(full_folds) == 76)
    audit.check("76_independent_unit_folds_match_full", set(ref_folds) == set(full_folds))
    audit.check("76_unit_summary_rows_match_full", set(unit_rows) == set(full_folds) and len(unit_rows) == 76)
    audit.check("old_card3_76_folds_available", len(old_folds) == 76 and set(old_folds) == set(full_folds))

    lambda_counts: Counter[str] = Counter()
    scored_count = 0
    target_count = 0
    source_record_total = 0
    source_pair_total = 0
    cv_validation_cells = 0
    max_outer_moment_diff = 0.0
    max_source_cv_diff = 0.0
    max_fit_diff = 0.0
    max_E_prediction_diff = 0.0
    max_baseline_prediction_diff = 0.0
    max_target_loss_diff = 0.0
    max_unit_loss_diff = 0.0
    source23_r23 = None
    source23_record_ids: list[str] = []
    per_fold_review: list[dict[str, Any]] = []
    reference_baseline_units = ref.get("accepted_card3_h1_reference_reconstruction", {}).get("per_unit_reference_fields", {})
    old_h1_rows = {}
    for uid, fold in old_folds.items():
        old_h1_rows[uid] = {
            (str(row["record_id"]), int(row["j"])): row
            for row in fold.get("target_pairs", []) if int(row.get("horizon", -1)) == 1
        }

    for uid, full_fold in full_folds.items():
        reference_fold = ref_folds.get(uid)
        old_fold = old_folds.get(uid)
        audit.check(f"fold_status_matches:{uid}", (full_fold.get("status") == "scored") == (reference_fold is not None and reference_fold.get("status") == "ok"))
        audit.exact(f"fold_expected_records_match:{uid}", full_fold.get("expected_record_ids"), reference_fold.get("expected_record_ids") if reference_fold else None)
        audit.exact(f"fold_present_records_match:{uid}", full_fold.get("present_record_ids"), reference_fold.get("present_record_ids") if reference_fold else None)
        if full_fold.get("status") != "scored":
            audit.exact(f"unsupported_reason:{uid}", full_fold.get("status"), "unsupported_no_present_record")
            audit.exact(f"unsupported_has_no_source:{uid}", full_fold.get("source"), None)
            audit.exact(f"unsupported_has_no_targets:{uid}", full_fold.get("target_pairs"), [])
            continue

        scored_count += 1
        source = full_fold["source"]
        ref_source = reference_fold
        R_a = {str(a): int(n) for a, n in source["R_a"].items()}
        audit.exact(f"outer_D_s:{uid}", int(source["D_s"]), int(ref_source["D_s"]))
        audit.exact(f"outer_R_a:{uid}", R_a, {str(a): int(n) for a, n in ref_source["R_a"].items()})
        audit.exact(f"outer_donor_excludes_target:{uid}", str(full_fold["animal"]) not in R_a, True)
        actual_records = {str(row["record_id"]): row for row in source.get("records", [])}
        expected_records = {str(row["record_id"]): row for row in ref_source["source_record_pair_weight_audit"]}
        audit.check(f"outer_source_record_ids:{uid}", set(actual_records) == set(expected_records), {"actual": sorted(actual_records), "expected": sorted(expected_records)} if set(actual_records) != set(expected_records) else None)
        audit.exact(f"outer_source_record_count:{uid}", len(actual_records), len(expected_records))
        for rid, expected in expected_records.items():
            actual = actual_records.get(rid)
            if actual is None:
                continue
            donor = str(expected["animal"])
            audit.exact(f"outer_source_record_donor:{uid}:{rid}", str(actual.get("donor")), donor)
            audit.exact(f"outer_source_record_L:{uid}:{rid}", int(actual["L"]), int(expected["L"]))
            audit.exact(f"outer_source_record_R:{uid}:{rid}", int(R_a[donor]), int(expected["R_a"]))
            audit.exact(f"outer_pair_count:{uid}:{rid}", int(actual["pair_count"]), int(expected["pair_rows"]))
            audit.close("source_weights", f"record_weight:{uid}:{rid}", actual["record_weight"], 1.0 / (int(source["D_s"]) * R_a[donor]))
            audit.close("source_weights", f"distinct_block_weight:{uid}:{rid}", actual["distinct_block_weight"], float(expected["record_weight_fraction"].split("/")[0]) / float(expected["record_weight_fraction"].split("/")[1]) / int(expected["L"]))
        audit.exact(f"outer_source_pair_rows:{uid}", int(source["pair_row_count"]), int(ref_source["source_pair_rows"]))
        audit.close("source_weights", f"pair_weight_sum:{uid}", source["pair_weight_sum"], 1.0)
        audit.close("source_weights", f"block_weight_sum:{uid}", source["block_weight_sum"], 1.0)
        source_record_total += len(actual_records)
        source_pair_total += int(source["pair_row_count"])
        max_outer_moment_diff = max(
            max_outer_moment_diff,
            AuditValue.diff(source["moments"]["mean"], ref_source["normalizer"]["mean"]),
            AuditValue.diff(source["moments"]["scale"], ref_source["normalizer"]["scale"]),
        )
        audit.nested("outer_moments", f"outer_moments_match:{uid}", source["moments"], {
            "mean": ref_source["normalizer"]["mean"],
            "scale": ref_source["normalizer"]["scale"],
            "n_blocks": ref_source["normalizer"]["distinct_source_blocks"],
            "status": "ok",
        })
        audit.close("outer_moments", f"moments_vs_accepted_card3:{uid}", source["moments_max_abs_diff_vs_accepted_card3"], 0.0)
        audit.exact(f"outer_fit_status:{uid}", source["outer_fit"]["status"], "ok")
        ref_fit = ref_source["fit"]
        for field, ref_field in (("lambda", "lambda"), ("A", "A_output_input"), ("b", "b")):
            d = audit.nested("outer_fit", f"outer_fit_{field}:{uid}", source["outer_fit"][field], ref_fit[ref_field], field)
            max_fit_diff = max(max_fit_diff, d)
        audit.exact(f"outer_fit_rank_affine_convention:{uid}", int(source["outer_fit"]["rank"]), int(ref_fit["rank"]) + 1)
        audit.exact(f"outer_fit_n_rows:{uid}", int(source["outer_fit"]["n_rows"]), int(ref_source["source_pair_rows"]))
        selected = float(source["cv"]["selected_lambda"])
        lambda_counts[repr(selected)] += 1
        audit.exact(f"cv_status:{uid}", source["cv"]["status"], "selected")
        audit.exact(f"cv_failure_list_empty:{uid}", source["cv"].get("failures"), [])
        expected_active = list(ref_source["lambda_selection"]["donors"])
        audit.exact(f"cv_validation_animals:{uid}", source["cv"]["active_animals"], expected_active)
        candidate_keys = [repr(float(value)) for value in LAMBDAS]
        for validation in expected_active:
            validation_losses = source["cv"]["animal_losses"].get(validation, {})
            audit.exact(f"cv_validation_candidate_keys:{uid}:{validation}", sorted(validation_losses, key=float), sorted(candidate_keys, key=float))
            for candidate in candidate_keys:
                expected_loss = ref_source["lambda_selection"]["grid"][candidate]["validation_animal_losses"][validation]
                observed_loss = validation_losses.get(candidate)
                audit.check(f"cv_loss_finite:{uid}:{validation}:{candidate}", finite_float(observed_loss), observed_loss)
                d = audit.close("inner_cv", f"cv_loss:{uid}:{validation}:{candidate}", observed_loss, expected_loss)
                max_source_cv_diff = max(max_source_cv_diff, d)
                cv_validation_cells += 1
        for candidate in candidate_keys:
            expected_mean = ref_source["lambda_selection"]["grid"][candidate]["animal_equal_mean_loss"]
            observed_mean = source["cv"]["mean_loss"].get(candidate)
            audit.check(f"cv_candidate_mean_finite:{uid}:{candidate}", finite_float(observed_mean), observed_mean)
            d = audit.close("inner_cv", f"cv_mean:{uid}:{candidate}", observed_mean, expected_mean)
            max_source_cv_diff = max(max_source_cv_diff, d)
        audit.exact(f"cv_selected_lambda:{uid}", selected, float(ref_source["lambda_selection"]["selected_lambda"]))
        audit.close("inner_cv", f"cv_selected_loss:{uid}", source["cv"]["selected_cv_loss"], ref_source["lambda_selection"]["selected_cv_loss"])

        # Compare the held-out target mask, independent E predictions, and the exact reused Card 3 references.
        producer_rows = {(str(row["record_id"]), int(row["j"])): row for row in full_fold.get("target_pairs", [])}
        ref_rows = {(str(row["record_id"]), int(row["j"])): row for row in ref_source["predictions"]}
        audit.check(f"target_keys_match_reference:{uid}", set(producer_rows) == set(ref_rows))
        audit.check(f"target_keys_match_old_card3_h1:{uid}", set(producer_rows) == set(old_h1_rows[uid]))
        audit.exact(f"target_pair_count:{uid}", len(producer_rows), len(ref_rows))
        target_count += len(producer_rows)
        for pair_key, row in producer_rows.items():
            rr = ref_rows.get(pair_key)
            old = old_h1_rows[uid].get(pair_key)
            if rr is None or old is None:
                continue
            audit.exact(f"target_input_state:{uid}:{pair_key}", row.get("input_state"), rr["input_state"])
            audit.exact(f"target_state:{uid}:{pair_key}", row.get("target_state"), rr["target_state"])
            audit.nested("target_states", f"target_Z:{uid}:{pair_key}", [row.get("input_z"), row.get("target_z")], [rr["input_z"], rr["target_z"]])
            for field in ("E",):
                d = audit.nested("E_predictions", f"prediction_{field}:{uid}:{pair_key}", row["predictions"][field], rr["prediction_E"])
                max_E_prediction_diff = max(max_E_prediction_diff, d)
            d = audit.close("E_losses", f"loss_E:{uid}:{pair_key}", row["losses"]["E"], rr["mse3_E"])
            max_target_loss_diff = max(max_target_loss_diff, d)
            # Reuse means exact equality to the previously accepted Card 3 forward h1 rows.
            for model in ("T1", "persistence", "source_mean"):
                old_prediction = old["input_z"] if model == "persistence" else old["predictions"][model]
                d = audit.nested("reused_references", f"reused_prediction_{model}:{uid}:{pair_key}", row["predictions"][model], old_prediction)
                max_baseline_prediction_diff = max(max_baseline_prediction_diff, d)
                d = audit.close("reused_references", f"reused_loss_{model}:{uid}:{pair_key}", row["losses"][model], old["losses"][model])
                max_baseline_prediction_diff = max(max_baseline_prediction_diff, d)

        baseline = reference_baseline_units.get(uid, {})
        ref_unit = ref_source.get("unit_loss_E")
        expected_unit_values = {
            "E": ref_unit,
            "T1": baseline.get("h1_T1"),
            "persistence": baseline.get("h1_persistence"),
            "source_mean": baseline.get("h1_source_mean"),
        }
        for field, expected in expected_unit_values.items():
            d = audit.close("unit_losses", f"unit_loss_{field}:{uid}", full_fold["unit_values"][field], expected)
            max_unit_loss_diff = max(max_unit_loss_diff, d)
        for contrast, base_field in (("E_minus_T1", "T1"), ("E_minus_persistence", "persistence"), ("E_minus_source_mean", "source_mean")):
            expected = expected_unit_values["E"] - expected_unit_values[base_field]
            d = audit.close("unit_losses", f"unit_contrast_{contrast}:{uid}", full_fold["unit_values"][contrast], expected)
            max_unit_loss_diff = max(max_unit_loss_diff, d)
        summary_unit = unit_rows[uid]
        for field, expected in expected_unit_values.items():
            audit.close("unit_losses", f"unit_summary_{field}:{uid}", summary_unit.get(field), expected)
        per_fold_review.append({
            "target_unit_id": uid,
            "D_s": int(source["D_s"]),
            "R_a": R_a,
            "source_record_count": len(actual_records),
            "source_pair_rows": int(source["pair_row_count"]),
            "selected_lambda": selected,
            "validation_animals": len(expected_active),
            "validation_lambda_cells_checked": len(expected_active) * len(candidate_keys),
            "target_h1_rows": len(producer_rows),
        })
        if uid == "animal=1|AN=0|neuron=ASER":
            source23_r23 = R_a.get("23")
            source23_record_ids = sorted(rid for rid, rec in actual_records.items() if str(rec.get("donor")) == "23")

    audit.exact("outer_fits_count_63", scored_count, 63)
    audit.exact("unsupported_units_count_13", sum(row.get("status") == "unsupported_no_present_record" for row in full_folds.values()), 13)
    audit.exact("forward_predictions_count_165", target_count, 165)
    audit.exact("source_cv_validation_lambda_cells_all_finite", cv_validation_cells, sum(len(fold["source"]["cv"]["active_animals"]) * len(LAMBDAS) for fold in full_folds.values() if fold.get("status") == "scored"))
    audit.exact("outer_source_records_sum_482", source_record_total, 482)
    audit.exact("outer_source_pair_rows_sum_4704", source_pair_total, 4704)
    lambda_counts_all = {repr(float(lam)): int(lambda_counts.get(repr(float(lam)), 0)) for lam in LAMBDAS}
    audit.exact("lambda_counts_match_reference", lambda_counts_all, full["summary"]["lambda_counts"])
    audit.exact("reference_lambda_counts_match_independent", lambda_counts_all, {
        "0.0001": 8, "0.001": 0, "0.01": 3, "0.1": 18, "1.0": 10, "10.0": 24
    })
    audit.check("record23_ASER_source_slot_not_halved", source23_r23 == 1 and source23_record_ids == ["23"], {"R_23": source23_r23, "record_ids": source23_record_ids})
    audit.check("animal23_target_excluded_from_source", "23" not in full_folds["animal=23|AN=0|neuron=ASER"]["source"]["R_a"] and all(row["record_id"] != "23" for row in full_folds["animal=23|AN=0|neuron=ASER"]["source"]["records"]))

    # Unit / animal / 17-animal equal-weight hierarchy from independent reference.
    ref_animal_E = {str(a): float(v) for a, v in ref["E_animal_losses"].items()}
    ref_animal_bases = ref.get("accepted_card3_h1_reference_reconstruction", {}).get("per_animal_reference_losses", {})
    producer_animals = {str(row["animal"]): row for row in full.get("animal_rows", [])}
    audit.check("17_animal_rows_match_reference", len(producer_animals) == 17 and set(producer_animals) == set(ref_animal_E))
    counts_by_animal = unit_counts_by_animal(full_folds)
    animal_diff_max = 0.0
    for animal, row in producer_animals.items():
        bases = ref_animal_bases[animal]
        expected_fields = {
            "E": ref_animal_E[animal],
            "T1": float(bases["h1_T1"]),
            "persistence": float(bases["h1_persistence"]),
            "source_mean": float(bases["h1_source_mean"]),
        }
        for field, expected in expected_fields.items():
            d = audit.close("animal_hierarchy", f"animal_{field}:{animal}", row[field], expected)
            animal_diff_max = max(animal_diff_max, d)
        for contrast, base_field in (("E_minus_T1", "T1"), ("E_minus_persistence", "persistence"), ("E_minus_source_mean", "source_mean")):
            d = audit.close("animal_hierarchy", f"animal_{contrast}:{animal}", row[contrast], expected_fields["E"] - expected_fields[base_field])
            animal_diff_max = max(animal_diff_max, d)
        scored, slots = counts_by_animal[animal]
        audit.exact(f"animal_scored_unit_count:{animal}", int(row["scored_units"]), scored)
        audit.exact(f"animal_unit_slot_count:{animal}", int(row["unit_slots"]), slots)

    metric_animals: dict[str, dict[str, float]] = {
        "E": ref_animal_E,
        "T1": {a: float(v["h1_T1"]) for a, v in ref_animal_bases.items()},
        "persistence": {a: float(v["h1_persistence"]) for a, v in ref_animal_bases.items()},
        "source_mean": {a: float(v["h1_source_mean"]) for a, v in ref_animal_bases.items()},
    }
    for name, base in (("E_minus_T1", "T1"), ("E_minus_persistence", "persistence"), ("E_minus_source_mean", "source_mean")):
        metric_animals[name] = {a: metric_animals["E"][a] - metric_animals[base][a] for a in metric_animals["E"]}
    metrics = full["summary"]["metrics"]
    for name, per_animal in metric_animals.items():
        audit.nested("group_metrics", f"summary_metric_{name}", metrics[name], loss_stats(per_animal))
    audit.exact("summary_animals_17", int(full["summary"]["coverage"]["animals"]), 17)
    audit.exact("summary_unit_slots_76", int(full["summary"]["coverage"]["unit_slots"]), 76)
    audit.exact("summary_scored_units_63", int(full["summary"]["coverage"]["scored_units"]), 63)
    audit.exact("summary_target_rows_165", int(full["summary"]["coverage"]["target_h1_pairs"]), 165)

    # Smoke must be a subset of the full run at identical target units, with the full donor pool intact.
    smoke_targets = sorted(str(x) for x in smoke_receipt.get("smoke_target_animals", []))
    protocol_smoke_targets = sorted(str(x) for x in protocol["execution_smoke"]["target_physical_animals"])
    audit.exact("smoke_target_animals_match_frozen_protocol", smoke_targets, protocol_smoke_targets)
    expected_smoke_units = {uid for uid, fold in full_folds.items() if str(fold["animal"]) in set(smoke_targets)}
    audit.check("smoke_has_all_24_target_unit_slots", set(smoke_folds) == expected_smoke_units and len(smoke_folds) == 24)
    smoke_fold_max_diff = 0.0
    smoke_donor_pool_checks = 0
    for uid, smoke_fold in smoke_folds.items():
        full_fold = full_folds.get(uid)
        if full_fold is None:
            audit.check(f"smoke_fold_in_full:{uid}", False)
            continue
        d = audit.nested("smoke_full_fold", f"smoke_fold_matches_full:{uid}", smoke_fold, full_fold)
        smoke_fold_max_diff = max(smoke_fold_max_diff, d)
        if smoke_fold.get("status") == "scored":
            smoke_donors = set(str(x) for x in smoke_fold["source"]["R_a"])
            audit.check(f"smoke_source_excludes_target:{uid}", str(smoke_fold["animal"]) not in smoke_donors)
            audit.exact(f"smoke_source_donors_equal_full:{uid}", smoke_donors, set(str(x) for x in full_fold["source"]["R_a"]))
            smoke_donor_pool_checks += 1
    smoke_cov = smoke.get("summary", {}).get("coverage", {})
    audit.check("smoke_source_pool_not_restricted_to_target_set", any(
        str(donor) not in set(smoke_targets)
        for fold in smoke_folds.values() if fold.get("status") == "scored"
        for donor in fold.get("source", {}).get("R_a", {})
    ))
    audit.exact("smoke_coverage_expected", {
        "animals": smoke_cov.get("animals"), "unit_slots": smoke_cov.get("unit_slots"),
        "scored_units": smoke_cov.get("scored_units"), "target_h1_pairs": smoke_cov.get("target_h1_pairs"),
        "source_records": smoke_cov.get("source_records"), "source_pair_rows": smoke_cov.get("source_pair_rows"),
    }, {"animals": 4, "unit_slots": 24, "scored_units": 18, "target_h1_pairs": 49, "source_records": 148, "source_pair_rows": 1476})
    audit.exact("smoke_scored_target_animals_count", smoke_cov.get("animals"), 4)
    audit.exact("smoke_comparison_fold_count", smoke_donor_pool_checks, 18)

    # Contract review: current result is fully defined; inspect saved code semantics without rerunning it.
    all_cv_cells = all(
        fold.get("status") != "scored" or (
            not fold["source"]["cv"].get("failures")
            and all(finite_float(value) for loss_by_lam in fold["source"]["cv"]["animal_losses"].values() for value in loss_by_lam.values())
            and all(finite_float(value) for value in fold["source"]["cv"]["mean_loss"].values())
        )
        for fold in full_folds.values()
    )
    audit.check("all_current_full_cv_cells_finite_no_failures", all_cv_cells)
    audit.check("reference_old_card3_consistency_checks_pass", all(ref["accepted_card3_h1_reference_reconstruction"]["checks"].values()))

    failures = audit.errors
    report = {
        "schema": "toyoshima_temporal_order_card1_formal_review_v1",
        "review_number": "1/3",
        "status": "complete_numerical_match_with_bounded_non_numeric_recommendations" if not failures else "discrepancy_found",
        "decision": {
            "numeric_reproduction": "MATCH" if not failures else "MISMATCH",
            "producer_full_result_recomputed": False,
            "formal_review_gate_added": False,
            "scientific_PASS_or_veto": False,
            "card2_card3_fit_or_outcome_computed": False,
        },
        "artifacts": {
            "independent_reference": {"path": str(REF_PATH.relative_to(ROOT)), "sha256": sha256(REF_PATH)},
            "comparison_script": str(Path(__file__).resolve().relative_to(ROOT)),
            "producer_full_results": {"path": str(FULL_PATH.relative_to(ROOT)), "sha256": actual_sha["full_results"]},
            "producer_full_receipt": {"path": str(FULL_RECEIPT_PATH.relative_to(ROOT)), "sha256": actual_sha["full_receipt"]},
            "producer_smoke_results": {"path": str(SMOKE_PATH.relative_to(ROOT)), "sha256": actual_sha["smoke_results"]},
            "producer_smoke_receipt": {"path": str(SMOKE_RECEIPT_PATH.relative_to(ROOT)), "sha256": actual_sha["smoke_receipt"]},
        },
        "input_pin_verification": {"actual_sha256": actual_sha, "checks": {key: value for key, value in audit.checks.items() if key.startswith("pin:") or key.startswith("preflight_") or key.startswith("nested_") or key.startswith("protocol_") or key.startswith("reference_pins")}},
        "inner_cv_and_target_statistics": {
            "producer_inner_split_path": "card1.py:256-260 constructs training donors by excluding the validation animal, calls build_population(training) to rebuild D/R and source-only moments, then scores that validation animal's forward rows with those moments.",
            "producer_serializes_inner_moments": False,
            "independent_validation": "reference_card1.py independently rebuilds each inner source population and its D/R/mu/sigma; all 2772 validation-animal x lambda risk cells and the 63 selected lambdas match the producer.",
            "target_statistics": "Outer source records exclude the target animal; all outer means/scales match the independent source-only moments. score_unit applies the accepted source-standardized target rows and reuses Card 3 T1/persistence/source-mean predictions; it does not estimate target normalization statistics.",
            "animal23_AN0_ASER_inner_example": {
                "outer_target_unit": "animal=1|AN=0|neuron=ASER",
                "outer_donors": ["2", "5", "6", "7", "17", "20", "23"],
                "outer_R_23": 1,
                "outer_source_record_23": "23",
                "record_24_status": "missing_label; absent from outer and every inner source population",
                "inner_D_s": 6,
                "inner_R_23": "1 unless validation animal is 23; when validation is 23, animal 23 is excluded from inner training",
            },
            "rank_convention": "Producer rank=4 includes the unpenalized intercept; independent centered QR reports the 3-slope rank=3. The comparison checks the expected +1 convention and compares b/A coefficients directly.",
        },
        "numeric_audit": {
            "coverage": {
                "all_pair_rows_once": 618,
                "outer_E_fits": scored_count,
                "forward_heldout_predictions": target_count,
                "unit_slots": len(full_folds),
                "unsupported_no_present_record": sum(row.get("status") == "unsupported_no_present_record" for row in full_folds.values()),
                "record_neuron_slots": len(actual_slots),
                "present_record_slots": record_statuses.get("present", 0),
                "missing_label_slots": record_statuses.get("missing_label", 0),
                "animals": len(producer_animals),
                "source_records_across_outer_fits": source_record_total,
                "source_pair_rows_across_outer_fits": source_pair_total,
                "source_cv_validation_lambda_losses_checked": cv_validation_cells,
                "source_cv_finite_and_failure_free": all_cv_cells,
            },
            "lambda_counts": lambda_counts_all,
            "max_abs_differences": dict(audit.max_abs),
            "comparison_counts": dict(audit.comparison_counts),
            "animal23_ASER_source_audit": {"R_23_when_donor": source23_r23, "source_record_ids": source23_record_ids, "record_24_is_missing_from_slot_metadata": next((row.get("status") for row in full["record_slots"] if str(row["record_id"]) == "24" and str(row["neuron"]) == "ASER"), None)},
            "smoke_targets": smoke_targets,
            "smoke_target_unit_folds_equal_full_source_pool": len(smoke_folds),
            "smoke_full_fold_max_abs_diff": smoke_fold_max_diff,
            "per_fold": per_fold_review,
        },
        "contract_and_test_findings": [
            {
                "id": "card1-cv-fail-closed-review",
                "severity": "no-current-output-impact; diagnostic/test-hardening only",
                "finding": "The reported partial-grid selection bug is not present in the checked-in implementation: inner_cv sets a candidate mean to None if any validation loss is missing; core.choose_lambda filters defined entries but returns no selection unless the defined count equals the full LAMBDA_GRID length; inner_cv then returns tuning_unsupported. The only refinement is that the returned reason is generic (common_inner_comparison_impossible), not a named incomplete-grid reason. All saved full CV matrices are complete and finite; smoke folds exactly match their full-run counterparts.",
                "evidence": ["card1.py:284-300", "toyoshima_predictive_state_round/core.py:540-546", "saved result: all 2772 full scored-fold validation x lambda cells finite; failures empty"],
                "bounded_recommendation": "Optionally make the fail-closed contract locally explicit before choose_lambda and return reason incomplete_candidate_validation_grid for precise diagnostics; add a consumer-path regression where one validation/lambda cell is missing while other candidates remain finite, asserting no lambda is selected. Reuse the strict policy in Card 2/3. No numeric refit or new review gate is needed for this run.",
            },
            {
                "id": "card1-permutation-objective-test",
                "severity": "nonblocking-test-quality",
                "finding": "PermutationObjective computes a hand-written fixture loss matrix and verifies the algebraic identity, but never calls build_population or consumes its production rows/weights. It cannot catch an implementation that emits incorrect ordered-pair weights while the theorem remains true.",
                "evidence": ["test_card1.py:88-115"],
                "bounded_recommendation": "Keep the exhaustive fixture oracle, but feed it production build_population rows/weights and compare the weighted all-pairs risk with the exhaustive per-record permutation expectation for the same deterministic predictor and record weights.",
            },
            {
                "id": "card1-forward-validation-test",
                "severity": "nonblocking-test-quality",
                "finding": "The forward_pairs test checks row count, unit-sum weights, and adjacent indexed raw values. load_context sorts states by original j and rejects non-contiguous j, so list-position adjacency is valid for current inputs; there is no observed gap bug. The test does not verify inner CV's forward risk aggregation/selection behavior.",
                "evidence": ["card1.py:84-93", "card1.py:129-149", "test_card1.py:77-85"],
                "bounded_recommendation": "Replace/augment with a real inner-validation behavior case whose forward validation risk is compared to an independently calculated record-balanced oracle (and differs from an all-pairs validation score), rather than only asserting internal row fields.",
            },
            {
                "id": "card1-results-donor-wording",
                "severity": "nonblocking-document-precision",
                "finding": "RESULTS.zh-CN.md:105 lists donor composition differences as a competing explanation for the E-vs-T1 contrast. The models use the same donor animals within each paired outer fold; the phrase can imply different donor pools.",
                "bounded_recommendation": "Clarify as finite donor heterogeneity interacting with different pairings/estimated risks, not donor-pool composition differing between E and T1.",
            },
            {
                "id": "card1-results-lambda-wording",
                "severity": "nonblocking-document-precision",
                "finding": "RESULTS.zh-CN.md:120-121 infers limited CV discrimination of penalty strength from boundary-selection counts and no 1e-3 selections alone; those counts do not establish the claimed sensitivity statement.",
                "bounded_recommendation": "Report the boundary counts and that 1e-3 was unselected, and state only that grid strengths outside the frozen range were not explored; do not infer limited CV sensitivity from counts alone.",
            },
        ],
        "checks": {
            "total_comparisons": len(audit.checks),
            "failed_comparisons": len(failures),
            "all_passed": not failures,
            "families": dict(Counter(name.split(":", 1)[0] for name in audit.checks)),
        },
        "errors": failures,
        "scope": {
            "producer_files_modified": False,
            "only_review_directory_written": True,
            "raw_signal_or_movie_read": False,
            "producer_numeric_imports": False,
            "full_or_smoke_science_rerun": False,
        },
    }
    report["decision"]["numerical_reproduction"] = "MATCH" if not failures else "MISMATCH"
    report["status"] = "complete_numerical_match_with_bounded_non_numeric_recommendations" if not failures else "discrepancy_found"
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "status": report["status"],
        "review": str(OUTPUT_PATH.relative_to(ROOT)),
        "check_count": len(audit.checks),
        "failed_check_count": len(failures),
        "cv_cells_checked": cv_validation_cells,
        "max_abs_differences": dict(audit.max_abs),
        "findings": [item["id"] for item in report["contract_and_test_findings"]],
    }, ensure_ascii=False, indent=2))


class AuditValue:
    @staticmethod
    def diff(left: Any, right: Any) -> float:
        if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            return max((AuditValue.diff(a, b) for a, b in zip(left, right)), default=0.0)
        if finite_float(left) and finite_float(right):
            return abs(float(left) - float(right))
        return 0.0 if left == right else math.inf


if __name__ == "__main__":
    main()

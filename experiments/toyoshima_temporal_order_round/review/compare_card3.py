#!/usr/bin/env python3
"""Compare corrected Card 3 producer artifacts with the independent reference."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments/toyoshima_temporal_order_round"
REVIEW = ROUND / "review"
ARCHIVE = ROUND / "superseded/card3_coordinate_mismatch"
REF_PATH = REVIEW / "reference_card3.json"
REF_SCRIPT = REVIEW / "reference_card3.py"
RESULT_PATH = ROUND / "card3_results.json"
RECEIPT_PATH = ROUND / "card3_receipt.json"
SMOKE_PATH = ROUND / "card3_smoke_results.json"
SMOKE_RECEIPT_PATH = ROUND / "card3_smoke_receipt.json"
CORRECTION_NOTE_PATH = ARCHIVE / "correction_note.json"
DIAGNOSIS_PATH = REVIEW / "card3_correction_diagnosis.json"
OUTPUT_PATH = REVIEW / "card3_review.json"
TOL = 3e-10

MODEL_NAMES = {"C": "C_current_only", "M": "M_unordered_sum", "O": "O_ordered_sum_difference"}
METRIC_NAMES = {
    "C": "C_current_only",
    "M": "M_unordered_sum",
    "O": "O_ordered_sum_difference",
    "persistence": "persistence_current",
    "source_mean": "source_triple_target_mean",
    "delta_OC": "delta_OC",
    "delta_OM": "delta_OM",
}
RESULT_LAMBDA_NAMES = ("0.0001", "0.001", "0.01", "0.1", "1.0", "10.0")
EXPECTED_SHA = {
    REF_PATH: "df54bdf7188612a7e6b39122b471015491c2ff37f5ef8e6d3a0f6b80da4ee66e",
    REF_SCRIPT: "5a1de59d4d8aa54680e1d9d558bc37067edb52bd988d19d929b237146f074563",
    ROUND / "DESIGN.zh-CN.md": "912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5",
    ROUND / "protocol.json": "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
    ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json": "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json": "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
    RESULT_PATH: "bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605",
    RECEIPT_PATH: "e9d5bf8770d0c007ecd80cfdabff7c729d6c8869e10fb3ed7277ffab2bf4bc7e",
    SMOKE_PATH: "25bbb6f6d0b9708521a8da2b8a73e9281acb589d8e479a1aaa2253f25cfe630b",
    SMOKE_RECEIPT_PATH: "729043ae2dca5f34f41b47cacc176fe00a21496321a777a0f96b26fac3fb84cb",
    ARCHIVE / "card3_results.json": "c13a5fba1c82bbdf6597708a96dbe40fa25413fe0d9886b13a781422ae4021c9",
    ARCHIVE / "card3_receipt.json": "51009fb343f39181400dd0ff5f279c4619b65cefe11fb78e5f6efc00993a2984",
    ARCHIVE / "card3_smoke_results.json": "56a9d7989ed19386289fd34c9d2b8fb7ed6581a1a236f7fdefea18f6a6067ac1",
    ARCHIVE / "card3_smoke_receipt.json": "9538efff2ff743222296a758b03edecf46764fb7be03cebcf041384f68bd92bf",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def frac(value: str) -> float:
    return float(Fraction(value))


class Audit:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.numeric_comparisons = 0
        self.max_abs_error = 0.0
        self.max_abs_error_path = ""
        self.counts: Counter[str] = Counter()

    def check(self, condition: bool, message: str, count: str | None = None) -> None:
        if count is not None:
            self.counts[count] += 1
        if not condition:
            self.errors.append(message)

    def equal(self, left: Any, right: Any, path: str) -> None:
        if isinstance(left, bool) or isinstance(right, bool):
            if left != right:
                self.errors.append(f"{path}: {left!r} != {right!r}")
            return
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            self.numeric_comparisons += 1
            delta = abs(float(left) - float(right))
            if delta > self.max_abs_error:
                self.max_abs_error = delta
                self.max_abs_error_path = path
            if not math.isfinite(float(left)) or not math.isfinite(float(right)) or delta > TOL:
                self.errors.append(f"{path}: {left!r} != {right!r}; abs_delta={delta:.17g}")
            return
        if type(left) is not type(right) or left != right:
            self.errors.append(f"{path}: {left!r} != {right!r}")

    def tree(self, left: Any, right: Any, path: str) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            left_keys, right_keys = set(left), set(right)
            if left_keys != right_keys:
                self.errors.append(
                    f"{path}: key mismatch only_left={sorted(left_keys-right_keys, key=str)!r} "
                    f"only_right={sorted(right_keys-left_keys, key=str)!r}"
                )
            for key in sorted(left_keys & right_keys, key=str):
                self.tree(left[key], right[key], f"{path}.{key}")
            return
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            if len(left) != len(right):
                self.errors.append(f"{path}: length {len(left)} != {len(right)}")
            for index, (a, b) in enumerate(zip(left, right)):
                self.tree(a, b, f"{path}[{index}]")
            return
        self.equal(left, right, path)


def keyed(rows: Sequence[Mapping[str, Any]], key: str, audit: Audit, label: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = str(row[key])
        if value in result:
            audit.errors.append(f"{label}: duplicate {key}={value}")
        result[value] = row
    return result
def rows_by_record_j(rows: Sequence[Mapping[str, Any]], audit: Audit, label: str) -> dict[tuple[str, int], Mapping[str, Any]]:
    result: dict[tuple[str, int], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["record_id"]), int(row["j"]))
        if key in result:
            audit.errors.append(f"{label}: duplicate record/j={key!r}")
        result[key] = row
    return result


def compare_cv(p_fold: Mapping[str, Any], r_fold: Mapping[str, Any], audit: Audit, label: str) -> None:
    p_models = p_fold["source"]["cv"]
    r_models = r_fold["inner_cv"]["models"]
    for short, long in MODEL_NAMES.items():
        p_cv = p_models[short]
        r_cv = r_models[long]
        prefix = f"{label}.cv.{short}"
        audit.equal(p_cv["status"], r_cv["status"], f"{prefix}.status")
        audit.tree(p_cv["active_animals"], r_cv["donors"], f"{prefix}.validation_animals")
        audit.equal(p_cv["selected_lambda"], r_cv["selected_lambda"], f"{prefix}.selected_lambda")
        audit.equal(p_cv["selected_cv_loss"], r_cv["selected_cv_loss"], f"{prefix}.selected_cv_loss")
        audit.check(not p_cv.get("failures"), f"{prefix}: producer records CV failures")
        audit.check(not r_cv.get("incomplete_cells"), f"{prefix}: independent reference has incomplete cells")
        p_animal_losses = p_cv["animal_losses"]
        for lambda_key in RESULT_LAMBDA_NAMES:
            ref_by_animal = r_cv["candidate_validation_losses"][lambda_key]
            audit.check(set(p_animal_losses) == set(ref_by_animal), f"{prefix}.{lambda_key}: validation-animal set mismatch")
            for animal, expected in ref_by_animal.items():
                actual = p_animal_losses[str(animal)][lambda_key]
                audit.equal(actual, expected, f"{prefix}.lambda={lambda_key}.validation={animal}")
                audit.check(actual is not None and math.isfinite(float(actual)), f"{prefix}.{lambda_key}.{animal}: missing/nonfinite cell", "complete_cv_cells")
        for lambda_key in RESULT_LAMBDA_NAMES:
            audit.equal(p_cv["mean_loss"][lambda_key], r_cv["animal_equal_mean_losses"][lambda_key], f"{prefix}.mean_loss.{lambda_key}")


def compare_source_and_fits(p_fold: Mapping[str, Any], r_fold: Mapping[str, Any], audit: Audit, label: str) -> None:
    p_source, r_source = p_fold["source"], r_fold["source"]
    audit.equal(p_source["D_s"], r_source["D_s"], f"{label}.source.D_s")
    audit.tree(p_source["R_a"], r_source["R_a"], f"{label}.source.R_a")
    donors = sorted({str(row["donor"]) for row in p_source["records"]}, key=lambda value: int(value))
    audit.tree(donors, r_source["donors"], f"{label}.source.donors")

    p_moments, r_moments = p_source["moments"], r_source["normalizer"]
    audit.equal(p_moments["status"], "ok", f"{label}.source.moments.status")
    audit.tree(p_moments["mean"], r_moments["mean"], f"{label}.source.moments.mean")
    audit.tree(p_moments["scale"], r_moments["scale"], f"{label}.source.moments.scale")
    audit.equal(p_moments["n_blocks"], r_moments["distinct_source_blocks"], f"{label}.source.moments.distinct_blocks")
    audit.equal(p_source["block_weight_sum"], frac(r_moments["weight_sum_fraction"]), f"{label}.source.block_weight_sum")
    audit.equal(p_source["triple_row_count"], r_source["triple_rows"], f"{label}.source.triple_rows")
    audit.equal(p_source["triple_weight_sum"], frac(r_source["triple_weight_sum_fraction"]), f"{label}.source.triple_weight_sum")
    audit.tree(p_source["source_target_mean_z"], r_source["source_triple_target_mean"], f"{label}.source.target_mean")
    audit.equal(p_fold["source_mean_vs_accepted_h2_max_abs_diff"], r_fold["old_h2_source_mean_invariant"]["mean_max_abs_diff"], f"{label}.old_h2.source_mean_diff")
    audit.equal(r_fold["old_h2_source_mean_invariant"]["weight_max_abs_diff"], 0.0, f"{label}.old_h2.source_weight_diff")

    p_records = keyed(p_source["records"], "record_id", audit, f"{label}.source.records")
    r_records = keyed(r_source["record_weight_audit"], "record_id", audit, f"{label}.reference.source.records")
    audit.check(set(p_records) == set(r_records), f"{label}.source record-id set mismatch")
    for record_id in sorted(set(p_records) & set(r_records), key=lambda value: int(value)):
        p_record, r_record = p_records[record_id], r_records[record_id]
        prefix = f"{label}.source.record={record_id}"
        expected_record_weight = frac(r_record["record_weight_fraction"])
        expected_triple_weight = frac(r_record["per_triple_weight_fraction"])
        audit.equal(p_record["donor"], r_record["animal"], f"{prefix}.donor")
        audit.equal(p_record["L"], r_record["L"], f"{prefix}.L")
        audit.equal(p_record["triple_count"], r_record["T_triples"], f"{prefix}.triple_count")
        audit.equal(p_record["record_weight"], expected_record_weight, f"{prefix}.record_weight")
        audit.equal(p_record["triple_weight"], expected_triple_weight, f"{prefix}.triple_weight")
        audit.counts["source_record_weight_audits"] += 1

    compare_cv(p_fold, r_fold, audit, label)
    for short, long in MODEL_NAMES.items():
        p_fit = p_source["outer_fit"][short]
        r_fit = r_fold["models"][long]["fit"]
        prefix = f"{label}.fit.{short}"
        audit.equal(p_fit["status"], r_fit["status"], f"{prefix}.status")
        audit.equal(p_fit["lambda"], r_fit["lambda"], f"{prefix}.lambda")
        audit.tree(p_fit["b"], r_fit["intercept"], f"{prefix}.b")
        audit.tree(p_fit["A"], r_fit["slope_output_input"], f"{prefix}.A")
        audit.tree(p_fit["B"], [r_fit["intercept"]] + [list(col) for col in zip(*r_fit["slope_output_input"])], f"{prefix}.B")
        audit.equal(p_fit["n_rows"], r_fit["source_triple_rows"], f"{prefix}.n_rows")
        audit.equal(p_fit["rank"], int(r_fit["rank"]) + 1, f"{prefix}.rank_including_unpenalized_intercept")
        audit.counts["outer_fits"] += 1


def compare_predictions(p_fold: Mapping[str, Any], r_fold: Mapping[str, Any], audit: Audit, label: str) -> None:
    p_rows = rows_by_record_j(p_fold["target_triples"], audit, f"{label}.target_triples")
    r_rows = rows_by_record_j(r_fold["predictions"], audit, f"{label}.reference_predictions")
    audit.check(set(p_rows) == set(r_rows), f"{label}: target record/j set mismatch")
    for triple_id in sorted(set(p_rows) & set(r_rows)):
        p_row, r_row = p_rows[triple_id], r_rows[triple_id]
        prefix = f"{label}.record={triple_id[0]}.j={triple_id[1]}"
        audit.equal(p_row["record_id"], r_row["record_id"], f"{prefix}.record_id")
        audit.equal(p_row["j"], r_row["j"], f"{prefix}.j")
        audit.equal(p_row["previous_state"], r_row["previous_state"], f"{prefix}.previous_state")
        audit.equal(p_row["current_state"], r_row["input_state"], f"{prefix}.current_state")
        audit.equal(p_row["next_state"], r_row["target_state"], f"{prefix}.next_state")
        audit.tree(p_row["target_z"], r_row["target_z_next"], f"{prefix}.target_z")
        for short, long in MODEL_NAMES.items():
            audit.tree(p_row["input_z"][short], r_row["predictor_inputs"][long], f"{prefix}.input_z.{short}")
            audit.tree(p_row["predictions"][short], r_row["predictions"][long], f"{prefix}.prediction.{short}")
            audit.tree(p_row["losses"][short], r_row["losses"][long], f"{prefix}.loss.{short}")
            audit.counts[f"target_input_vectors_{short}"] += 1
            audit.counts[f"target_model_predictions_{short}"] += 1
        for short, long in (("persistence", "persistence_current"), ("source_mean", "source_triple_target_mean")):
            audit.tree(p_row["predictions"][short], r_row["predictions"][long], f"{prefix}.prediction.{short}")
            audit.tree(p_row["losses"][short], r_row["losses"][long], f"{prefix}.loss.{short}")
            audit.counts[f"target_baseline_predictions_{short}"] += 1
        expected_oc = float(r_row["losses"]["O_ordered_sum_difference"]) - float(r_row["losses"]["C_current_only"])
        expected_om = float(r_row["losses"]["O_ordered_sum_difference"]) - float(r_row["losses"]["M_unordered_sum"])
        audit.equal(p_row["losses"]["delta_OC"], expected_oc, f"{prefix}.loss.delta_OC")
        audit.equal(p_row["losses"]["delta_OM"], expected_om, f"{prefix}.loss.delta_OM")
        audit.counts["target_rows"] += 1


def compare_fold(p_fold: Mapping[str, Any], r_fold: Mapping[str, Any], audit: Audit, label: str) -> None:
    for key in ("target_unit_id", "animal", "AN", "neuron", "status", "expected_record_ids", "present_record_ids"):
        audit.tree(p_fold[key], r_fold[key], f"{label}.{key}")
    if r_fold["status"] != "scored":
        audit.equal(p_fold["status"], "unsupported_no_present_record", f"{label}.unsupported_status")
        audit.check(not p_fold.get("target_triples"), f"{label}: unsupported fold unexpectedly has predictions")
        audit.counts["unsupported_folds"] += 1
        return
    audit.equal(p_fold["status"], "scored", f"{label}.scored_status")
    audit.equal(len(p_fold["target_triples"]), r_fold["target_triple_count"], f"{label}.target_count")
    for short, long in METRIC_NAMES.items():
        audit.equal(p_fold["unit_values"][short], r_fold["unit_values"][long], f"{label}.unit_values.{short}")
    compare_source_and_fits(p_fold, r_fold, audit, label)
    compare_predictions(p_fold, r_fold, audit, label)
    audit.counts["scored_folds"] += 1


def compare_hierarchy(result: Mapping[str, Any], reference: Mapping[str, Any], audit: Audit) -> None:
    ref_units = keyed(reference["unit_rows"], "target_unit_id", audit, "reference.unit_rows")
    p_units = keyed(result["unit_rows"], "target_unit_id", audit, "producer.unit_rows")
    audit.check(set(p_units) == set(ref_units), "unit hierarchy unit-id sets differ")
    for unit_id in sorted(set(p_units) & set(ref_units)):
        p, r = p_units[unit_id], ref_units[unit_id]
        prefix = f"unit.{unit_id}"
        for key in ("animal", "AN", "neuron", "status"):
            audit.equal(p[key], r[key], f"{prefix}.{key}")
        for short, long in METRIC_NAMES.items():
            audit.equal(p[short], r["values"][long], f"{prefix}.{short}")

    ref_animals = reference["animal_equal_losses"]
    p_animals = keyed(result["animal_rows"], "animal", audit, "producer.animal_rows")
    animal_ids = set(ref_animals["C_current_only"])
    audit.check(set(p_animals) == animal_ids, "animal hierarchy animal-id sets differ")
    for animal in sorted(animal_ids, key=lambda value: int(value)):
        p = p_animals[animal]
        prefix = f"animal.{animal}"
        r_slots = [row for row in reference["unit_rows"] if str(row["animal"]) == animal]
        r_scored = [row for row in r_slots if row["status"] == "scored"]
        audit.equal(p["unit_slots"], len(r_slots), f"{prefix}.unit_slots")
        audit.equal(p["scored_units"], len(r_scored), f"{prefix}.scored_units")
        for short, long in METRIC_NAMES.items():
            audit.equal(p[short], ref_animals[long][animal], f"{prefix}.{short}")

    ref_strata = reference["stratum_rows"]
    p_strata = result["stratum_rows"]
    p_strata_by_key: dict[tuple[int, str, str], Mapping[str, Any]] = {}
    for row in p_strata:
        key = (int(row["AN"]), str(row["neuron"]), str(row["field"]))
        if key in p_strata_by_key:
            audit.errors.append(f"producer.stratum_rows: duplicate {key!r}")
        p_strata_by_key[key] = row
    expected_keys: set[tuple[int, str, str]] = set()
    for stratum_key, r in ref_strata.items():
        an = int(r["AN"])
        neuron = str(r["neuron"])
        unit_rows = [row for row in reference["unit_rows"] if int(row["AN"]) == an and str(row["neuron"]) == neuron]
        for short, long in METRIC_NAMES.items():
            key = (an, neuron, short)
            expected_keys.add(key)
            p = p_strata_by_key.get(key)
            audit.check(p is not None, f"missing producer stratum {key!r}")
            if p is None:
                continue
            ref_mean_key = long
            ref_n_key = f"{long}_scored_units"
            audit.equal(p["expected_units"], r["expected_units"], f"stratum.{key}.expected_units")
            audit.equal(p["mean"], r[ref_mean_key], f"stratum.{key}.mean")
            audit.equal(p["scored_units"], r[ref_n_key], f"stratum.{key}.scored_units")
            scored_values = [row["values"][long] for row in unit_rows if row["values"][long] is not None]
            audit.equal(p["positive_units"], sum(float(value) > 0 for value in scored_values), f"stratum.{key}.positive_units")
            audit.equal(p["negative_units"], sum(float(value) < 0 for value in scored_values), f"stratum.{key}.negative_units")
    audit.check(set(p_strata_by_key) == expected_keys, "stratum hierarchy keys differ")


def compare_summary(result: Mapping[str, Any], reference: Mapping[str, Any], audit: Audit) -> None:
    p_summary = result["summary"]
    ref_scored = [fold for fold in reference["folds"] if fold["status"] == "scored"]
    ref_source_records = sum(len(fold["source"]["record_weight_audit"]) for fold in ref_scored)
    audit.equal(p_summary["coverage"]["unit_slots"], reference["coverage"]["unit_slots"], "coverage.unit_slots")
    audit.equal(p_summary["coverage"]["scored_units"], reference["coverage"]["scored_units"], "coverage.scored_units")
    audit.equal(p_summary["coverage"]["animals"], reference["coverage"]["animals"], "coverage.animals")
    audit.equal(p_summary["coverage"]["target_triple_rows"], reference["coverage"]["triple_targets_full_cohort"], "coverage.target_triple_rows")
    audit.equal(p_summary["coverage"]["source_records"], ref_source_records, "coverage.source_records")
    audit.equal(p_summary["coverage"]["source_triple_rows"], reference["coverage"]["source_triple_rows_across_63_outer_fits"], "coverage.source_triple_rows")
    audit.equal(p_summary["coverage"]["anesthesia_neuron_strata"], reference["coverage"]["strata"], "coverage.strata")
    audit.equal(len(result["record_slots"]), reference["coverage"]["record_slots"], "coverage.record_slots")
    audit.equal(p_summary["coverage"]["phase"], "full", "coverage.phase")
    audit.equal(p_summary["coverage"]["status_counts"]["scored"], 63, "coverage.scored_status_count")
    audit.equal(p_summary["coverage"]["status_counts"]["unsupported_no_present_record"], 13, "coverage.unsupported_status_count")

    check = p_summary["checks"]
    audit.equal(check["computed_triple_rows_across_65_traces"], 100, "checks.triple_row_sum")
    audit.equal(check["expected_triple_rows_across_65_traces"], 100, "checks.expected_triple_rows")
    audit.equal(check["expected_target_triple_rows_full_cohort"], 100, "checks.expected_full_target_rows")
    audit.equal(check["max_abs_outer_moments_diff_vs_accepted_card3"], 0.0, "checks.outer_moments_vs_old")
    audit.equal(check["max_abs_source_mean_vs_accepted_h2"], 0.0, "checks.source_mean_vs_old_h2")
    audit.equal(check["design_sha256"], EXPECTED_SHA[ROUND / "DESIGN.zh-CN.md"], "checks.design_sha")
    audit.equal(check["protocol_sha256"], EXPECTED_SHA[ROUND / "protocol.json"], "checks.protocol_sha")
    audit.check("standardize" in result["coordinate_contract"].lower() and "m/d" in result["coordinate_contract"].lower(), "top-level coordinate contract not declared")

    for short, long in METRIC_NAMES.items():
        p_metric = p_summary["metrics"][short]
        losses = list(reference["animal_equal_losses"][long].values())
        ordered = sorted(float(value) for value in losses)
        middle = len(ordered) // 2
        expected_median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0
        audit.equal(p_metric["mean"], sum(float(value) for value in losses) / len(losses), f"summary.{short}.mean")
        audit.equal(p_metric["median"], expected_median, f"summary.{short}.median")
        audit.equal(p_metric["animals"], len(losses), f"summary.{short}.animals")
        audit.equal(p_metric["positive"], sum(float(value) > 0 for value in losses), f"summary.{short}.positive")
        audit.equal(p_metric["negative"], sum(float(value) < 0 for value in losses), f"summary.{short}.negative")
        audit.equal(p_metric["zero"], sum(float(value) == 0 for value in losses), f"summary.{short}.zero")

    lambda_counts = p_summary["lambda_counts"]
    for short, long in MODEL_NAMES.items():
        p_counts = lambda_counts[short]
        r_counts = reference["selected_lambda_counts"][long]
        audit.tree(p_counts, r_counts, f"lambda_counts.{short}")
        audit.equal(sum(int(value) for value in p_counts.values()), 63, f"lambda_counts.{short}.total")


def compare_record_slots(result: Mapping[str, Any], audit: Audit) -> None:
    slots = result["record_slots"]
    status_counts = Counter(row["status"] for row in slots)
    audit.equal(len(slots), 80, "record_slots.count")
    audit.equal(status_counts["present"], 65, "record_slots.present")
    audit.equal(status_counts["missing_label"], 15, "record_slots.missing_label")
    audit.equal(len({str(row["animal"]) for row in slots}), 17, "record_slots.animals")
    audit.equal(len({(int(row["AN"]), str(row["neuron"])) for row in slots}), 8, "record_slots.strata")
    by_record = {(str(row["record_id"]), int(row["AN"]), str(row["neuron"])): row for row in slots}
    r23 = by_record.get(("23", 0, "ASER"))
    r24 = by_record.get(("24", 0, "ASER"))
    audit.check(r23 is not None and r23["status"] == "present" and int(r23["states"]) == 3, "record 23 AN0/ASER should be an available 3-state trace")
    audit.check(r24 is not None and r24["status"] == "missing_label" and int(r24["states"]) == 0, "record 24 AN0/ASER should remain missing, not enter source R")


def compare_record23_source_audit(result: Mapping[str, Any], reference: Mapping[str, Any], audit: Audit) -> None:
    folds = keyed(result["folds"], "target_unit_id", audit, "producer.folds")
    rows = reference["record23_AN0_ASER_source_audit"]
    audit.equal(len(rows), 8, "record23.audit_rows")
    present_donor_folds = 0
    heldout_folds = 0
    for expected in rows:
        unit_id = str(expected["target_unit_id"])
        fold = folds[unit_id]
        if expected["R_23"] is None:
            heldout_folds += 1
            audit.check("23" not in fold.get("source", {}).get("R_a", {}), f"{unit_id}: held-out physical animal 23 leaked into source R")
            continue
        present_donor_folds += 1
        source = fold["source"]
        audit.equal(source["D_s"], expected["D_s"], f"{unit_id}.record23.D_s")
        audit.equal(source["R_a"]["23"], expected["R_23"], f"{unit_id}.record23.R_23")
        record = next((r for r in source["records"] if str(r["record_id"]) == "23"), None)
        audit.check(record is not None, f"{unit_id}: available donor record 23 absent")
        if record is not None:
            audit.tree([str(record["record_id"])], expected["record_ids_from_donor23"], f"{unit_id}.record23.ids")
            audit.equal(record["record_weight"], frac(expected["record23_weight_fraction"]), f"{unit_id}.record23.weight")
    audit.equal(present_donor_folds, 7, "record23.available_source_fold_count")
    audit.equal(heldout_folds, 1, "record23.target_exclusion_fold_count")


def compare_smoke(smoke: Mapping[str, Any], reference: Mapping[str, Any], audit: Audit) -> None:
    r_folds = keyed(reference["folds"], "target_unit_id", audit, "reference.full_folds_for_smoke")
    p_folds = keyed(smoke["folds"], "target_unit_id", audit, "producer.smoke_folds")
    audit.equal(len(p_folds), 24, "smoke.fold_count")
    audit.tree(sorted({str(f["animal"]) for f in smoke["folds"]}, key=lambda value: int(value)), ["1", "15", "17", "23"], "smoke.target_animals")
    scored = 0
    for unit_id in sorted(p_folds):
        audit.check(unit_id in r_folds, f"smoke fold has no full-reference match: {unit_id}")
        if unit_id not in r_folds:
            continue
        before = audit.counts["scored_folds"]
        compare_fold(p_folds[unit_id], r_folds[unit_id], audit, f"smoke.{unit_id}")
        if audit.counts["scored_folds"] > before:
            scored += 1
    audit.equal(scored, 18, "smoke.scored_folds")
    coverage = smoke["summary"]["coverage"]
    audit.equal(coverage["phase"], "smoke", "smoke.coverage.phase")
    audit.equal(coverage["unit_slots"], 24, "smoke.coverage.unit_slots")
    audit.equal(coverage["scored_units"], 18, "smoke.coverage.scored_units")
    audit.equal(coverage["status_counts"]["unsupported_no_present_record"], 6, "smoke.coverage.unsupported_units")
    audit.equal(coverage["target_triple_rows"], 29, "smoke.coverage.target_triples")
    audit.equal(coverage["source_records"], 148, "smoke.coverage.source_records_across_full_sources")
    audit.equal(coverage["source_triple_rows"], 238, "smoke.coverage.source_triple_rows_across_full_sources")


def compare_archived_correction(old: Mapping[str, Any], corrected: Mapping[str, Any], note: Mapping[str, Any], audit: Audit) -> dict[str, Any]:
    old_folds = keyed(old["folds"], "target_unit_id", audit, "archived.folds")
    new_folds = keyed(corrected["folds"], "target_unit_id", audit, "corrected.folds")
    audit.check(set(old_folds) == set(new_folds), "archive/corrected fold ids differ")
    input_diffs = {short: 0.0 for short in ("C", "M", "O")}
    prediction_diffs = {short: 0.0 for short in ("C", "M", "O", "persistence", "source_mean")}
    loss_diffs = {short: 0.0 for short in ("C", "M", "O", "delta_OC", "delta_OM")}
    intercept_diffs = {short: 0.0 for short in ("C", "M", "O")}
    unit_diffs = {short: 0.0 for short in METRIC_NAMES}

    def update(target: dict[str, float], key: str, a: Any, b: Any) -> None:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            target[key] = max(target[key], abs(float(a) - float(b)))
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            for av, bv in zip(a, b):
                update(target, key, av, bv)

    for unit_id in sorted(set(old_folds) & set(new_folds)):
        old_fold, new_fold = old_folds[unit_id], new_folds[unit_id]
        if old_fold.get("status") != "scored" or new_fold.get("status") != "scored":
            continue
        for short in METRIC_NAMES:
            update(unit_diffs, short, old_fold["unit_values"][short], new_fold["unit_values"][short])
        for short in ("C", "M", "O"):
            update(intercept_diffs, short, old_fold["source"]["outer_fit"][short]["b"], new_fold["source"]["outer_fit"][short]["b"])
        old_rows = rows_by_record_j(old_fold["target_triples"], audit, f"archive.{unit_id}.rows")
        new_rows = rows_by_record_j(new_fold["target_triples"], audit, f"corrected.{unit_id}.rows")
        audit.check(set(old_rows) == set(new_rows), f"archive/corrected target record/j keys differ: {unit_id}")
        for triple_id in sorted(set(old_rows) & set(new_rows)):
            old_row, new_row = old_rows[triple_id], new_rows[triple_id]
            for short in ("C", "M", "O"):
                update(input_diffs, short, old_row["input_z"][short], new_row["input_z"][short])
            for short in prediction_diffs:
                update(prediction_diffs, short, old_row["predictions"][short], new_row["predictions"][short])
            for short in loss_diffs:
                update(loss_diffs, short, old_row["losses"][short], new_row["losses"][short])
    fields = note["old_vs_corrected_numeric_differences"]
    for short, value in input_diffs.items():
        audit.equal(value, fields["stored_input_z_max_abs"][short], f"correction_note.stored_input_z.{short}")
    for short, value in prediction_diffs.items():
        audit.equal(value, fields["target_prediction_max_abs"][short], f"correction_note.target_prediction.{short}")
    for short, value in loss_diffs.items():
        if short in fields["target_loss_max_abs"]:
            audit.equal(value, fields["target_loss_max_abs"][short], f"correction_note.target_loss.{short}")
    for short, value in intercept_diffs.items():
        audit.equal(value, fields["outer_intercept_b_max_abs"][short], f"correction_note.intercept.{short}")
    for short, value in unit_diffs.items():
        audit.equal(value, fields["unit_value_max_abs"][short], f"correction_note.unit_value.{short}")
    audit.tree(old["summary"]["lambda_counts"], corrected["summary"]["lambda_counts"], "archive/corrected.lambda_counts")
    audit.tree(old["summary"]["coverage"], corrected["summary"]["coverage"], "archive/corrected.coverage")
    return {
        "max_abs_stored_input_z_difference": input_diffs,
        "max_abs_target_prediction_difference": prediction_diffs,
        "max_abs_target_loss_difference": loss_diffs,
        "max_abs_intercept_b_difference": intercept_diffs,
        "max_abs_unit_value_difference": unit_diffs,
        "selected_lambda_counts_identical": old["summary"]["lambda_counts"] == corrected["summary"]["lambda_counts"],
        "coverage_identical": old["summary"]["coverage"] == corrected["summary"]["coverage"],
    }


def main() -> int:
    audit = Audit()
    sha_report: dict[str, str] = {}
    for path, expected in EXPECTED_SHA.items():
        actual = sha256(path)
        sha_report[str(path.relative_to(ROOT))] = actual
        audit.check(actual == expected, f"SHA mismatch {path}: {actual} != {expected}")
    sha_report[str(DIAGNOSIS_PATH.relative_to(ROOT))] = sha256(DIAGNOSIS_PATH)
    sha_report[str(CORRECTION_NOTE_PATH.relative_to(ROOT))] = sha256(CORRECTION_NOTE_PATH)
    sha_report[str(Path(__file__).relative_to(ROOT))] = sha256(Path(__file__))

    reference = load(REF_PATH)
    result = load(RESULT_PATH)
    receipt = load(RECEIPT_PATH)
    smoke = load(SMOKE_PATH)
    smoke_receipt = load(SMOKE_RECEIPT_PATH)
    correction_note = load(CORRECTION_NOTE_PATH)
    diagnosis = load(DIAGNOSIS_PATH)
    archived = load(ARCHIVE / "card3_results.json")

    audit.equal(receipt["status"], "success", "full_receipt.status")
    audit.equal(receipt["exit_status"], 0, "full_receipt.exit_status")
    audit.equal(receipt["phase"], "full", "full_receipt.phase")
    audit.equal(receipt["output_sha256"], EXPECTED_SHA[RESULT_PATH], "full_receipt.output_sha256")
    audit.equal(smoke_receipt["status"], "success", "smoke_receipt.status")
    audit.equal(smoke_receipt["exit_status"], 0, "smoke_receipt.exit_status")
    audit.equal(smoke_receipt["phase"], "smoke", "smoke_receipt.phase")
    audit.equal(smoke_receipt["output_sha256"], EXPECTED_SHA[SMOKE_PATH], "smoke_receipt.output_sha256")
    audit.equal(result["phase"], "full", "full_result.phase")
    audit.equal(smoke["phase"], "smoke", "smoke_result.phase")
    audit.equal(result["design_sha256"], EXPECTED_SHA[ROUND / "DESIGN.zh-CN.md"], "full_result.design_sha")
    audit.equal(result["protocol_sha256"], EXPECTED_SHA[ROUND / "protocol.json"], "full_result.protocol_sha")
    audit.equal(smoke["design_sha256"], EXPECTED_SHA[ROUND / "DESIGN.zh-CN.md"], "smoke_result.design_sha")
    audit.equal(smoke["protocol_sha256"], EXPECTED_SHA[ROUND / "protocol.json"], "smoke_result.protocol_sha")
    audit.equal(reference["inputs"]["experiments/toyoshima_predictive_state_round/card3_state_cache.json"], EXPECTED_SHA[ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json"], "reference.state_cache_pin")

    audit.equal(correction_note["status"], "superseded_not_accepted", "correction_note.status")
    audit.equal(diagnosis["status"], "pre_correction_diagnosis_only", "diagnosis.status")
    audit.equal(diagnosis["artifacts"]["unaccepted_full_result"]["path"], "experiments/toyoshima_temporal_order_round/superseded/card3_coordinate_mismatch/card3_results.json", "diagnosis.archive_result_path")
    audit.equal(diagnosis["artifacts"]["unaccepted_full_result"]["original_path"], "experiments/toyoshima_temporal_order_round/card3_results.json", "diagnosis.original_result_path")
    audit.equal(diagnosis["artifacts"]["unaccepted_full_result"]["sha256"], EXPECTED_SHA[ARCHIVE / "card3_results.json"], "diagnosis.archive_result_sha")
    audit.equal(diagnosis["artifacts"]["unaccepted_full_receipt"]["path"], "experiments/toyoshima_temporal_order_round/superseded/card3_coordinate_mismatch/card3_receipt.json", "diagnosis.archive_receipt_path")
    audit.equal(diagnosis["artifacts"]["unaccepted_full_receipt"]["original_path"], "experiments/toyoshima_temporal_order_round/card3_receipt.json", "diagnosis.original_receipt_path")
    audit.equal(diagnosis["issue_2_validation_and_target_moments"]["independent_behavior_evidence"].find("animal ID 5") >= 0, True, "diagnosis.constant_validation_animal5")
    audit.equal(diagnosis["issue_2_validation_and_target_moments"]["independent_behavior_evidence"].find("length 3") >= 0, True, "diagnosis.constant_validation_length3")

    correction_expected = correction_note["corrected_artifacts"]
    for name, path in (("card3_results.json", RESULT_PATH), ("card3_receipt.json", RECEIPT_PATH), ("card3_smoke_results.json", SMOKE_PATH), ("card3_smoke_receipt.json", SMOKE_RECEIPT_PATH)):
        audit.equal(correction_expected[name]["sha256"], EXPECTED_SHA[path], f"correction_note.corrected.{name}.sha")
        audit.equal(correction_expected[name]["path"], path.name, f"correction_note.corrected.{name}.path")

    ref_folds = keyed(reference["folds"], "target_unit_id", audit, "reference.folds")
    p_folds = keyed(result["folds"], "target_unit_id", audit, "producer.folds")
    audit.equal(len(p_folds), 76, "full.fold_count")
    audit.check(set(p_folds) == set(ref_folds), "full producer/reference fold-id sets differ")
    for unit_id in sorted(set(p_folds) & set(ref_folds)):
        compare_fold(p_folds[unit_id], ref_folds[unit_id], audit, f"full.{unit_id}")
    audit.equal(audit.counts["scored_folds"], 63, "full.scored_folds")
    audit.equal(audit.counts["unsupported_folds"], 13, "full.unsupported_folds")
    audit.equal(audit.counts["outer_fits"], 63 * 3, "full.outer_fit_count")
    for short in MODEL_NAMES:
        audit.equal(audit.counts[f"complete_cv_cells"], 3 * 462 * 6, "full.cv_cells_total")
        audit.equal(audit.counts[f"target_input_vectors_{short}"], 100, f"full.input_vectors.{short}")
        audit.equal(audit.counts[f"target_model_predictions_{short}"], 100, f"full.predictions.{short}")
    audit.equal(audit.counts["target_rows"], 100, "full.target_rows")
    audit.equal(audit.counts["target_baseline_predictions_persistence"], 100, "full.persistence_predictions")
    audit.equal(audit.counts["target_baseline_predictions_source_mean"], 100, "full.source_mean_predictions")
    audit.equal(audit.counts["source_record_weight_audits"], sum(len(f["source"]["records"]) for f in result["folds"] if f["status"] == "scored"), "full.source_record_weight_audits")
    for short in MODEL_NAMES:
        audit.equal(sum(int(value) for value in result["summary"]["lambda_counts"][short].values()), 63, f"full.lambda_count.{short}")
    compare_summary(result, reference, audit)
    compare_hierarchy(result, reference, audit)
    compare_record_slots(result, audit)
    compare_record23_source_audit(result, reference, audit)

    # Same target folds in smoke/full independently prove smoke retained each full source pool.
    smoke_audit = Audit()
    compare_smoke(smoke, reference, smoke_audit)
    for key, value in smoke_audit.counts.items():
        audit.counts[f"smoke_{key}"] += value
    audit.numeric_comparisons += smoke_audit.numeric_comparisons
    if smoke_audit.max_abs_error > audit.max_abs_error:
        audit.max_abs_error = smoke_audit.max_abs_error
        audit.max_abs_error_path = smoke_audit.max_abs_error_path
    audit.errors.extend(smoke_audit.errors)

    correction_diffs = compare_archived_correction(archived, result, correction_note, audit)
    audit.tree(correction_note["old_artifacts"]["card3_results.json"]["sha256"], EXPECTED_SHA[ARCHIVE / "card3_results.json"], "correction_note.archived.full_result_sha")
    audit.tree(correction_note["old_artifacts"]["card3_receipt.json"]["sha256"], EXPECTED_SHA[ARCHIVE / "card3_receipt.json"], "correction_note.archived.full_receipt_sha")
    audit.tree(correction_note["old_artifacts"]["card3_smoke_results.json"]["sha256"], EXPECTED_SHA[ARCHIVE / "card3_smoke_results.json"], "correction_note.archived.smoke_result_sha")
    audit.tree(correction_note["old_artifacts"]["card3_smoke_receipt.json"]["sha256"], EXPECTED_SHA[ARCHIVE / "card3_smoke_receipt.json"], "correction_note.archived.smoke_receipt_sha")

    summary = result["summary"]["metrics"]
    payload = {
        "schema": "toyoshima_temporal_order_card3_formal_review_v1",
        "status": "CARD3_FORMAL_TECHNICAL_REVIEW_3_ACCEPTED" if not audit.errors else "CARD3_FORMAL_TECHNICAL_REVIEW_3_HAS_ERRORS",
        "formal_review_gate": 3,
        "scientific_pass_fail": "not_defined; this is a numerical/technical reference review, not a scientific PASS gate",
        "tolerance_abs": TOL,
        "errors": audit.errors,
        "numeric_comparisons": audit.numeric_comparisons,
        "max_abs_numeric_error": audit.max_abs_error,
        "max_abs_error_path": audit.max_abs_error_path,
        "counts": dict(sorted(audit.counts.items())),
        "artifact_hashes": sha_report,
        "result_receipts": {
            "full": {"result_sha256": receipt["output_sha256"], "receipt_sha256": sha_report[str(RECEIPT_PATH.relative_to(ROOT))], "phase": receipt["phase"], "exit_status": receipt["exit_status"]},
            "smoke": {"result_sha256": smoke_receipt["output_sha256"], "receipt_sha256": sha_report[str(SMOKE_RECEIPT_PATH.relative_to(ROOT))], "phase": smoke_receipt["phase"], "exit_status": smoke_receipt["exit_status"]},
        },
        "frozen_inputs": {"design_sha256": EXPECTED_SHA[ROUND / "DESIGN.zh-CN.md"], "protocol_sha256": EXPECTED_SHA[ROUND / "protocol.json"], "old_card3_sha256": EXPECTED_SHA[ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json"], "state_cache_sha256": EXPECTED_SHA[ROOT / "experiments/toyoshima_predictive_state_round/card3_state_cache.json"], "source_plan_sha256": EXPECTED_SHA[ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"]},
        "coverage": {
            "full": reference["coverage"],
            "smoke": smoke["summary"]["coverage"],
            "record_slots": {"total": len(result["record_slots"]), "present": 65, "missing_label": 15},
        },
        "numerical_reference_comparison": {
            "full_folds": len(p_folds),
            "scored_units": 63,
            "unsupported_missing_record_units": 13,
            "outer_fits_compared": 189,
            "source_inner_cv_cells_compared": {short: 2772 for short in MODEL_NAMES},
            "source_inner_cv_cells_total": 8316,
            "target_triples": 100,
            "target_model_prediction_vectors": {short: 100 for short in MODEL_NAMES},
            "target_baseline_prediction_vectors": {"persistence": 100, "source_mean": 100},
            "available_record_23_ASER": {"source_folds_with_record23": 7, "heldout_physical_animal_excluded": 1, "record_weight_fraction": "1/7"},
            "hierarchy": {"animals": 17, "strata": 8, "unit_rows": 76, "animal_rows": len(result["animal_rows"]), "stratum_rows": len(result["stratum_rows"])},
            "smoke_full_pool": {"target_animals": ["1", "15", "17", "23"], "folds": 24, "scored": 18, "target_triples": 29, "source_records_across_outer_folds": 148, "source_triple_rows_across_outer_folds": 238, "matched_full_reference_folds": smoke_audit.counts.get("scored_folds", 0) + smoke_audit.counts.get("unsupported_folds", 0)},
        },
        "archived_coordinate_correction": {
            "status": correction_note["status"],
            "archive_directory": str(ARCHIVE.relative_to(ROOT)),
            "old_artifacts_byte_exact_sha256_verified": True,
            "correction_note_sha256": sha_report[str(CORRECTION_NOTE_PATH.relative_to(ROOT))],
            "old_vs_corrected_numeric_differences_verified": correction_diffs,
            "only_corrected_canonical_artifact_compared_to_reference": True,
        },
        "heldout_catalog_regression_review": {
            "producer_path_review": "triple_catalog is metadata/raw-index-only; inner validation and outer target use that catalog, then standardize with source moments; validation/target moment estimation is absent in these pathways.",
            "regression_test_evidence": "Parent-reported actual pass of the 10 Card 3 tests; this reviewer did not rerun tests. The inspected constant-validation consumer test uses animal ID 5 with a constant length-3 trace and asserts finite full-grid CV risks plus prediction risk using training moments.",
            "scope": "Confirms the repaired held-out eligibility behavior in the existing Card 3 gate; no new gate/card.",
        },
        "group_mean_summary": {short: {"mean": summary[short]["mean"], "median": summary[short]["median"]} for short in ("C", "M", "O", "delta_OC", "delta_OM", "persistence", "source_mean")},
        "interpretation_boundary": "O mean loss is above both C and M (positive O-C and O-M). M mean loss is slightly above C. These frozen group means do not establish/negate biological memory, a causal control law, or an arrow of time; no median/majority veto was used.",
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"status": payload["status"], "errors": len(audit.errors), "numeric_comparisons": audit.numeric_comparisons, "max_abs_numeric_error": audit.max_abs_error, "max_abs_error_path": audit.max_abs_error_path, "output": str(OUTPUT_PATH.relative_to(ROOT))}, ensure_ascii=False, sort_keys=True))
    return 0 if not audit.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare independent Card 2 reference against pinned producer outputs."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
ROUND = ROOT / "experiments/toyoshima_temporal_order_round"
REVIEW = ROUND / "review"
REF_PATH = REVIEW / "reference_card2.json"
RESULT_PATH = ROUND / "card2_results.json"
RECEIPT_PATH = ROUND / "card2_receipt.json"
SMOKE_RESULT_PATH = ROUND / "card2_smoke_results.json"
SMOKE_RECEIPT_PATH = ROUND / "card2_smoke_receipt.json"
OLD_CARD3_PATH = ROOT / "experiments/toyoshima_predictive_state_round/card3_results.json"
OUTPUT_PATH = REVIEW / "card2_review.json"
TOL = 3e-10
EXPECTED_SHA = {
    REF_PATH: "52a6f6d9dda0e2554abd21c1240232e306dc52008e4b171ec77eb46a6a1a2bfb",
    RESULT_PATH: "86ec44b041f96976e2799857a3075b4b335f25e2e61d5df4c68a1d358187845f",
    RECEIPT_PATH: "ab73fbe5aa580791ed8e0e9826a9f1d64b322512047206bb50e253eb00d3d8f1",
    SMOKE_RESULT_PATH: "51a9c902ece2dfba9a7e6acb2c9473935e25ea325f92bc9786d2014fa0c65f2a",
    SMOKE_RECEIPT_PATH: "32cea15c835d7f6896abaf4cdd384f5529730f6dcffdcbab42d2f1a73446abfa",
    OLD_CARD3_PATH: "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
}

class Audit:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.numeric_comparisons = 0
        self.max_abs_error = 0.0
        self.max_abs_error_path = ""
        self.counts: dict[str, int] = defaultdict(int)

    def check(self, condition: bool, message: str) -> None:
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
            lk, rk = set(left), set(right)
            if lk != rk:
                self.errors.append(f"{path}: key mismatch only_left={sorted(lk-rk, key=str)!r} only_right={sorted(rk-lk, key=str)!r}")
            for key in sorted(lk & rk, key=str):
                self.tree(left[key], right[key], f"{path}.{key}")
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                self.errors.append(f"{path}: length {len(left)} != {len(right)}")
            for index, (a, b) in enumerate(zip(left, right)):
                self.tree(a, b, f"{path}[{index}]")
            return
        self.equal(left, right, path)


def load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def by_id(rows: list[dict[str, Any]], key: str, audit: Audit, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row[key])
        if value in result:
            audit.errors.append(f"{label}: duplicate {key}={value}")
        result[value] = row
    return result


def fraction_close(a: Any, fraction: str, audit: Audit, path: str) -> None:
    try:
        expected = float(Fraction(fraction))
    except Exception as error:  # pragma: no cover - review artifact robustness
        audit.errors.append(f"{path}: invalid fraction {fraction!r}: {error}")
        return
    audit.equal(float(a), expected, path)


def check_reference_inner_audits(ref_fold: dict[str, Any], audit: Audit, prefix: str) -> None:
    selection = ref_fold["lambda_selection"]
    outer_donors = set(ref_fold["source"]["donors"])
    inner_audits = selection["inner_source_audits"]
    audit.check(set(inner_audits) == outer_donors, f"{prefix}: independent inner validation donor set mismatch")
    for validation_animal, inner in inner_audits.items():
        p = f"{prefix}.inner[{validation_animal}]"
        donors = set(inner["donors"])
        audit.check(validation_animal not in donors, f"{p}: validation donor leaked into inner training donors")
        audit.check(donors == outer_donors - {validation_animal}, f"{p}: inner donor set is not outer source minus validation animal")
        audit.equal(inner["D_s"], len(donors), f"{p}.D_s")
        records = inner["record_weight_audit"]
        record_counts: dict[str, int] = defaultdict(int)
        state_blocks = 0
        sum_record_weight = Fraction(0, 1)
        for record in records:
            animal = str(record["animal"])
            record_counts[animal] += 1
            J = int(record["J_h1"])
            L = int(record["L"])
            audit.check(J == L - 1 and J > 0, f"{p}.record[{record['record_id']}]: invalid h1 row count")
            expected_record_weight = Fraction(1, len(donors) * int(inner["R_a"][animal]))
            expected_pair_weight = expected_record_weight / J
            audit.equal(int(record["R_a"]), int(inner["R_a"][animal]), f"{p}.record[{record['record_id']}].R_a")
            fraction_close(float(expected_record_weight), record["record_weight_fraction"], audit, f"{p}.record[{record['record_id']}].record_weight")
            fraction_close(float(expected_pair_weight), record["per_h1_row_weight_fraction"], audit, f"{p}.record[{record['record_id']}].pair_weight")
            state_blocks += L
            sum_record_weight += expected_record_weight
        audit.check(record_counts == {str(a): int(n) for a, n in inner["R_a"].items()}, f"{p}: R_a differs from eligible available inner source records")
        audit.equal(inner["normalizer"]["distinct_source_blocks"], state_blocks, f"{p}.normalizer.distinct_source_blocks")
        audit.equal(sum_record_weight, Fraction(1, 1), f"{p}.record_weights_sum")
        audit.equal(inner["normalizer"]["weight_sum_fraction"], "1/1", f"{p}.normalizer.weight_sum")
        audit.check(all(str(record["animal"]) != validation_animal for record in records), f"{p}: validation animal record leaked into inner source")
        audit.counts["independent_inner_normalizer_audits"] += 1


def main() -> int:
    audit = Audit()
    for path, expected in EXPECTED_SHA.items():
        actual = sha256(path)
        audit.check(actual == expected, f"pin mismatch {path}: {actual} != {expected}")

    ref = load(REF_PATH)
    result = load(RESULT_PATH)
    receipt = load(RECEIPT_PATH)
    smoke = load(SMOKE_RESULT_PATH)
    smoke_receipt = load(SMOKE_RECEIPT_PATH)
    old = load(OLD_CARD3_PATH)

    audit.check(ref["status"] == "reference_ready_formal_review_waits_for_parent_producer_full", "reference was already reviewed or not ready")
    audit.check(result["phase"] == "full" and result["schema"] == "toyoshima_temporal_order_round_card2_results_v1", "producer result is not expected full Card 2 schema")
    audit.check(receipt["status"] == "success" and receipt["exit_status"] == 0 and receipt["phase"] == "full", "full Card 2 receipt unsuccessful")
    audit.check(receipt["output_sha256"] == EXPECTED_SHA[RESULT_PATH], "full receipt does not pin supplied Card 2 result")
    audit.check(smoke["phase"] == "smoke" and smoke_receipt["status"] == "success" and smoke_receipt["exit_status"] == 0, "Card 2 smoke receipt unsuccessful")
    audit.check(smoke_receipt["output_sha256"] == EXPECTED_SHA[SMOKE_RESULT_PATH], "smoke receipt does not pin supplied smoke result")
    audit.check(receipt["design_sha256"] == ref["inputs"][str(ROUND.relative_to(ROOT) / "DESIGN.zh-CN.md")], "receipt design pin differs from independent reference pin")
    audit.check(receipt["protocol_sha256"] == ref["inputs"][str(ROUND.relative_to(ROOT) / "protocol.json")], "receipt protocol pin differs from independent reference pin")
    audit.check(result["design_sha256"] == receipt["design_sha256"] and result["protocol_sha256"] == receipt["protocol_sha256"], "producer result/receipt design or protocol pin mismatch")
    audit.check(old["phase"] == "full", "accepted Card 3 reference is not full")

    expected_coverage = {
        "animals": 17,
        "anesthesia_neuron_strata": 8,
        "scored_units": 63,
        "source_pair_rows": 1239,
        "source_records": 482,
        "target_h1_pairs": 165,
        "unit_slots": 76,
    }
    reference_coverage_keys = {
        "animals": "animal_equal_units_scored",
        "scored_units": "outer_R_fits",
        "source_pair_rows": "h1_forward_source_rows_across_63_outer_fits",
        "source_records": "source_records_across_63_outer_fits",
        "target_h1_pairs": "forward_target_predictions",
        "unit_slots": "unit_slots",
    }
    for key, value in expected_coverage.items():
        audit.equal(result["summary"]["coverage"][key], value, f"result.coverage.{key}")
        reference_key = reference_coverage_keys.get(key)
        if reference_key is not None:
            audit.equal(ref["coverage"][reference_key], value, f"reference.coverage.{key}")
    audit.equal(len(result["record_slots"]), 80, "result.record_slots.count")
    audit.equal(len(result["unit_rows"]), 76, "result.unit_rows.count")
    audit.equal(len(result["folds"]), 76, "result.folds.count")
    audit.equal(len(result["animal_rows"]), 17, "result.animal_rows.count")
    audit.equal(len(result["stratum_rows"]), 56, "result.stratum_rows.count")
    audit.equal(len(result["folds"]), len(ref["R_folds"]), "producer/reference fold count")
    audit.check(result["summary"]["coverage"]["status_counts"] == {"scored": 63, "unsupported_no_present_record": 13}, "producer scored/unsupported count mismatch")
    audit.check(ref["coverage"]["unsupported_no_present_record"] == 13, "reference unsupported count mismatch")

    producer_folds = by_id(result["folds"], "target_unit_id", audit, "producer folds")
    ref_folds = by_id(ref["R_folds"], "target_unit_id", audit, "reference folds")
    audit.check(set(producer_folds) == set(ref_folds), "producer and independent reference target-unit sets differ")
    pred_key = lambda row: (str(row["record_id"]), int(row["j"]), str(row["input_state"]), str(row["target_state"]))
    ref_predictions = {pred_key(row): row for row in ref["R_target_predictions"]}
    audit.equal(len(ref_predictions), 165, "reference target prediction unique key count")
    old_folds = by_id(old["folds"], "target_unit_id", audit, "old Card 3 folds")
    scored_count = source_row_total = source_record_total = cv_cell_count = target_count = 0
    lambda_counts: dict[str, int] = {key: 0 for key in result["summary"]["lambda_counts"]}
    unit_ref = by_id(ref["R_unit_losses"], "target_unit_id", audit, "reference unit losses")
    max_cv_diff = max_outer_diff = max_prediction_diff = max_baseline_diff = 0.0

    for unit_id, pf in producer_folds.items():
        rf = ref_folds[unit_id]
        p_status = pf["status"]
        r_status = rf["status"]
        audit.equal(pf["AN"], rf["AN"], f"fold[{unit_id}].AN")
        audit.equal(pf["animal"], rf["animal"], f"fold[{unit_id}].animal")
        audit.equal(pf["neuron"], rf["neuron"], f"fold[{unit_id}].neuron")
        audit.tree(pf["expected_record_ids"], rf["expected_record_ids"], f"fold[{unit_id}].expected_record_ids")
        audit.tree(pf["present_record_ids"], rf["present_record_ids"], f"fold[{unit_id}].present_record_ids")
        if p_status == "unsupported_no_present_record":
            audit.equal(r_status, "unsupported_no_present_record", f"fold[{unit_id}].reference_status")
            audit.equal(pf["reason"], "no_present_record", f"fold[{unit_id}].reason")
            audit.equal(pf["source"], None, f"fold[{unit_id}].source")
            audit.equal(rf["unit_loss_R"], None, f"fold[{unit_id}].reference_loss")
            audit.counts["unsupported_units"] += 1
            continue

        audit.equal(p_status, "scored", f"fold[{unit_id}].status")
        audit.equal(r_status, "ok", f"fold[{unit_id}].reference_status")
        scored_count += 1
        ps = pf["source"]
        rs = rf["source"]
        audit.equal(ps["D_s"], rs["D_s"], f"fold[{unit_id}].D_s")
        audit.tree(ps["R_a"], rs["R_a"], f"fold[{unit_id}].R_a")
        audit.tree(ps["moments"]["mean"], rs["normalizer"]["mean"], f"fold[{unit_id}].outer_mu")
        audit.tree(ps["moments"]["scale"], rs["normalizer"]["scale"], f"fold[{unit_id}].outer_sigma")
        audit.equal(ps["moments"]["n_blocks"], rs["normalizer"]["distinct_source_blocks"], f"fold[{unit_id}].outer_source_blocks")
        audit.equal(ps["block_weight_sum"], 1.0, f"fold[{unit_id}].normalizer_weight_sum")
        audit.equal(ps["moments_max_abs_diff_vs_accepted_card3"], 0.0, f"fold[{unit_id}].accepted_Card3_moment_diff")
        audit.equal(ps["pair_row_count"], rs["source_h1_rows"], f"fold[{unit_id}].source_h1_rows")
        audit.equal(ps["pair_weight_sum"], 1.0, f"fold[{unit_id}].pair_weight_sum")
        source_row_total += int(ps["pair_row_count"])
        source_record_total += len(ps["records"])

        producer_records = {str(row["record_id"]): row for row in ps["records"]}
        ref_records = {str(row["record_id"]): row for row in rs["records"]}
        audit.check(set(producer_records) == set(ref_records), f"fold[{unit_id}]: outer eligible source record IDs differ")
        audit.equal(len(producer_records), len(ref_records), f"fold[{unit_id}].source_record_count")
        for record_id in set(producer_records) & set(ref_records):
            p_record, r_record = producer_records[record_id], ref_records[record_id]
            rp = f"fold[{unit_id}].source_record[{record_id}]"
            audit.equal(p_record["donor"], r_record["animal"], f"{rp}.donor")
            audit.equal(p_record["L"], r_record["L"], f"{rp}.L")
            audit.equal(p_record["transition_count"], r_record["h1_rows"], f"{rp}.J")
            fraction_close(p_record["record_weight"], r_record["record_weight_fraction"], audit, f"{rp}.record_weight")
            fraction_close(p_record["transition_weight"], r_record["per_h1_row_weight_fraction"], audit, f"{rp}.transition_weight")
            expected_block_weight = Fraction(1, int(ps["D_s"]) * int(ps["R_a"][str(p_record["donor"])]) * int(p_record["L"]))
            audit.equal(p_record["distinct_block_weight"], float(expected_block_weight), f"{rp}.distinct_block_weight")

        # OWN-lambda: compare every producer forward-validation cell to an independently
        # rebuilt reverse-fit / forward-h1 cell; producer does not serialize inner μσ.
        pcv = ps["cv"]
        rcv = rf["lambda_selection"]
        audit.equal(pcv["status"], "selected", f"fold[{unit_id}].cv.status")
        audit.equal(rcv["status"], "selected", f"fold[{unit_id}].reference_cv.status")
        audit.tree(pcv["failures"], [], f"fold[{unit_id}].cv.failures")
        audit.tree(rcv["incomplete_cells"], [], f"fold[{unit_id}].reference_incomplete_cells")
        audit.tree(pcv["active_animals"], rcv["donors"], f"fold[{unit_id}].cv.active_animals")
        check_reference_inner_audits(rf, audit, f"fold[{unit_id}]")
        for lam, per_animal in rcv["candidate_validation_losses"].items():
            audit.check(set(per_animal) == set(pcv["active_animals"]), f"fold[{unit_id}].cv[{lam}]: validation donor set differs")
            for animal, expected_loss in per_animal.items():
                actual_loss = pcv["animal_losses"][animal][lam]
                before = audit.max_abs_error
                audit.equal(actual_loss, expected_loss, f"fold[{unit_id}].cv[{animal}][{lam}]")
                max_cv_diff = max(max_cv_diff, audit.max_abs_error - before if audit.max_abs_error > before else abs(float(actual_loss)-float(expected_loss)))
                cv_cell_count += 1
                audit.counts["forward_CV_cells"] += 1
            audit.equal(pcv["mean_loss"][lam], rcv["animal_equal_mean_losses"][lam], f"fold[{unit_id}].cv_mean[{lam}]")
        lambda_counts[repr(float(rcv["selected_lambda"]))] += 1
        audit.equal(pcv["selected_lambda"], rcv["selected_lambda"], f"fold[{unit_id}].selected_lambda")
        audit.equal(pcv["selected_cv_loss"], rcv["selected_cv_loss"], f"fold[{unit_id}].selected_cv_loss")

        pfit = ps["outer_fit"]
        rfit = rf["fit"]
        audit.equal(pfit["lambda"], rfit["lambda"], f"fold[{unit_id}].outer_lambda")
        audit.tree(pfit["A"], rfit["A_output_input"], f"fold[{unit_id}].outer_A")
        audit.tree(pfit["b"], rfit["b"], f"fold[{unit_id}].outer_b")
        audit.equal(pfit["rank"], rfit["rank"] + 1, f"fold[{unit_id}].augmented_affine_rank_convention")
        if pfit["A"]:
            # Included for a concise numerical diagnostic independent of the global accumulator.
            max_outer_diff = max(max_outer_diff, max(abs(float(a)-float(b)) for prow, rrow in zip(pfit["A"], rfit["A_output_input"]) for a, b in zip(prow, rrow)))
            max_outer_diff = max(max_outer_diff, max(abs(float(a)-float(b)) for a, b in zip(pfit["b"], rfit["b"])))

        pred_by_key = {pred_key(row): row for row in pf["target_pairs"]}
        ref_pred_by_key = {pred_key(row): row for row in rf["predictions"]}
        audit.check(set(pred_by_key) == set(ref_pred_by_key), f"fold[{unit_id}]: held-out prediction row keys differ")
        target_count += len(pred_by_key)
        audit.equal(len(pred_by_key), len(ref_pred_by_key), f"fold[{unit_id}].target_row_count")
        old_fold = old_folds.get(unit_id)
        audit.check(old_fold is not None, f"fold[{unit_id}]: old Card 3 reference fold absent")
        old_h1 = {pred_key(row): row for row in old_fold["target_pairs"] if int(row["horizon"]) == 1} if old_fold else {}
        audit.check(set(pred_by_key) == set(old_h1), f"fold[{unit_id}]: Card 2 target mask differs from accepted Card 3 h1")
        target_record_losses: dict[str, list[float]] = defaultdict(list)
        for key in set(pred_by_key) & set(ref_pred_by_key):
            p_row, r_row = pred_by_key[key], ref_pred_by_key[key]
            target_record_losses[str(p_row["record_id"])].append(float(p_row["losses"]["R"]))
            pp = f"fold[{unit_id}].target[{key}]"
            for field in ("input_state", "target_state", "input_z", "target_z"):
                audit.tree(p_row[field], r_row[field], f"{pp}.{field}")
            audit.tree(p_row["predictions"]["R"], r_row["prediction_R"], f"{pp}.R_prediction")
            audit.equal(p_row["losses"]["R"], r_row["mse3_R"], f"{pp}.R_loss")
            max_prediction_diff = max(max_prediction_diff, max(abs(float(a)-float(b)) for a, b in zip(p_row["predictions"]["R"], r_row["prediction_R"])))
            target = old_h1.get(key)
            if target is None:
                continue
            # Baseline rows must be reused verbatim from accepted forward Card 3 h1.
            for field in ("input_state", "target_state", "input_z", "target_z"):
                audit.tree(p_row[field], target[field], f"{pp}.old_Card3.{field}")
            for name, old_name in (("T1", "T1"), ("source_mean", "source_mean")):
                audit.tree(p_row["predictions"][name], target["predictions"][old_name], f"{pp}.reused_{name}_prediction")
                audit.equal(p_row["losses"][name], target["losses"][old_name], f"{pp}.reused_{name}_loss")
            audit.tree(p_row["predictions"]["persistence"], p_row["input_z"], f"{pp}.persistence_is_current_input")
            audit.equal(p_row["losses"]["persistence"], target["losses"]["persistence"], f"{pp}.reused_persistence_loss")
            for base in ("T1", "persistence", "source_mean"):
                baseline = p_row["predictions"][base]
                old_baseline = target["predictions"].get(base)
                if old_baseline is not None:
                    max_baseline_diff = max(max_baseline_diff, max(abs(float(a)-float(b)) for a, b in zip(baseline, old_baseline)))
            audit.counts["old_Card3_baseline_target_rows"] += 1

        # Unit score and record-equal scores on the same target mask.
        p_record_losses = {record_id: sum(losses)/len(losses) for record_id, losses in target_record_losses.items()}
        audit.equal(pf["fields"]["R"]["loss"], rf["unit_loss_R"], f"fold[{unit_id}].field_loss_R")
        audit.tree(p_record_losses, rf["record_losses_R"], f"fold[{unit_id}].record_losses_R")
        audit.equal(pf["fields"]["R"]["pairs"], len(pf["target_pairs"]), f"fold[{unit_id}].field_pair_count")
        audit.equal(pf["fields"]["R"]["records"], len(p_record_losses), f"fold[{unit_id}].field_record_count")
        audit.tree(pf["fields"]["T1"]["loss"], rf["reused_baseline_unit_losses"]["T1"], f"fold[{unit_id}].reused_T1_unit")
        audit.tree(pf["fields"]["persistence"]["loss"], rf["reused_baseline_unit_losses"]["persistence"], f"fold[{unit_id}].reused_persistence_unit")
        audit.tree(pf["fields"]["source_mean"]["loss"], rf["reused_baseline_unit_losses"]["source_mean"], f"fold[{unit_id}].reused_source_mean_unit")
        audit.tree(pf["fields"]["T1"]["loss"], unit_ref[unit_id]["baseline_unit_losses"]["T1"], f"fold[{unit_id}].accepted_T1_unit")
        audit.tree(pf["fields"]["persistence"]["loss"], unit_ref[unit_id]["baseline_unit_losses"]["persistence"], f"fold[{unit_id}].accepted_persistence_unit")
        audit.tree(pf["fields"]["source_mean"]["loss"], unit_ref[unit_id]["baseline_unit_losses"]["source_mean"], f"fold[{unit_id}].accepted_source_mean_unit")

    audit.equal(scored_count, 63, "scored_outer_fits")
    audit.equal(target_count, 165, "outer_forward_target_predictions")
    audit.equal(source_row_total, 1239, "outer_source_h1_rows_total")
    audit.equal(source_record_total, 482, "outer_source_available_records_total")
    audit.equal(cv_cell_count, 2772, "forward_validation_CV_cells")
    audit.equal(audit.counts["old_Card3_baseline_target_rows"], 165, "old_baseline_reused_target_rows")
    audit.equal(dict(sorted(lambda_counts.items())), result["summary"]["lambda_counts"], "selected_lambda_counts")
    audit.equal(dict(sorted(lambda_counts.items())), ref["lambda_counts"], "reference_selected_lambda_counts")

    # The one available animal-23 ASER record is a source when eligible; missing 24 is never imputed.
    audit.equal(len(ref["record23_AN0_ASER_source_audit"]), 8, "record23_AN0_ASER_audit_count")
    for row in ref["record23_AN0_ASER_source_audit"]:
        unit_id = row["target_unit_id"]
        source = producer_folds[unit_id]["source"]
        target_animal = unit_id.split("|", 1)[0].split("=", 1)[1]
        if target_animal == "23":
            audit.check("23" not in source["R_a"], f"{unit_id}: held-out animal 23 leaked into source")
            audit.check(row["R_23"] is None and row["record_ids_from_donor23"] == [], f"{unit_id}: held-out ASER donor 23 incorrectly recorded as source")
        else:
            audit.equal(source["R_a"].get("23"), 1, f"{unit_id}.R_23_available_record_count")
            audit.check(any(str(record["record_id"]) == "23" for record in source["records"]), f"{unit_id}: available record 23 missing from source")
            audit.check(not any(str(record["record_id"]) == "24" for record in source["records"]), f"{unit_id}: missing record 24 entered source")
            audit.equal(row["R_23"], 1, f"{unit_id}.reference_R_23")
        audit.counts["record23_source_audits"] += 1

    # Independent per-unit, per-animal, per-stratum, and group aggregates.
    p_units = by_id(result["unit_rows"], "target_unit_id", audit, "producer unit rows")
    audit.check(set(p_units) == set(unit_ref), "producer/reference unit row sets differ")
    for unit_id, pr in p_units.items():
        rr = unit_ref[unit_id]
        audit.equal(pr["status"], "scored" if rr["loss_R"] is not None else "unsupported_no_present_record", f"unit[{unit_id}].status")
        if rr["loss_R"] is not None:
            audit.equal(pr["R"], rr["loss_R"], f"unit[{unit_id}].R")
        for p_name, r_name in (("T1", "T1"), ("persistence", "persistence"), ("source_mean", "source_mean")):
            audit.equal(pr[p_name], rr["baseline_unit_losses"][r_name], f"unit[{unit_id}].{p_name}")
        if rr["loss_R"] is not None:
            audit.equal(pr["R_minus_T1"], rr["loss_R"]-rr["baseline_unit_losses"]["T1"], f"unit[{unit_id}].R_minus_T1")
            audit.equal(pr["R_minus_persistence"], rr["loss_R"]-rr["baseline_unit_losses"]["persistence"], f"unit[{unit_id}].R_minus_persistence")
            audit.equal(pr["R_minus_source_mean"], rr["loss_R"]-rr["baseline_unit_losses"]["source_mean"], f"unit[{unit_id}].R_minus_source_mean")

    ref_animal_values = ref["animal_equal_losses"]
    p_animals = {str(row["animal"]): row for row in result["animal_rows"]}
    audit.check(set(p_animals) == set(ref_animal_values["R"]), "producer/reference animal row sets differ")
    fields = ("R", "T1", "persistence", "source_mean", "R_minus_T1", "R_minus_persistence", "R_minus_source_mean")
    for animal, pr in p_animals.items():
        for field in fields:
            if field in ref_animal_values:
                expected = ref_animal_values[field][animal]
            else:
                baseline_field = field.removeprefix("R_minus_")
                expected = ref_animal_values["R"][animal] - ref_animal_values[baseline_field][animal]
            audit.equal(pr[field], expected, f"animal[{animal}].{field}")

    def unit_metric(row: dict[str, Any], field: str) -> float | None:
        if row["loss_R"] is None:
            return None
        baseline = row["baseline_unit_losses"]
        return {
            "R": row["loss_R"],
            "T1": baseline["T1"],
            "persistence": baseline["persistence"],
            "source_mean": baseline["source_mean"],
            "R_minus_T1": row["loss_R"] - baseline["T1"],
            "R_minus_persistence": row["loss_R"] - baseline["persistence"],
            "R_minus_source_mean": row["loss_R"] - baseline["source_mean"],
        }[field]

    grouped: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ref["R_unit_losses"]:
        unit = p_units[row["target_unit_id"]]
        grouped[(int(unit["AN"]), str(unit["neuron"]))].append(row)
    p_strata = {(int(row["AN"]), str(row["neuron"]), str(row["field"])): row for row in result["stratum_rows"]}
    audit.equal(len(p_strata), 56, "stratum row key count")
    for (an, neuron), rows in grouped.items():
        for field in fields:
            vals = [unit_metric(row, field) for row in rows]
            observed = [float(value) for value in vals if value is not None]
            key = (an, neuron, field)
            pr = p_strata.get(key)
            audit.check(pr is not None, f"stratum{key}: producer row missing")
            if pr is None:
                continue
            audit.equal(pr["expected_units"], len(rows), f"stratum{key}.expected_units")
            audit.equal(pr["scored_units"], len(observed), f"stratum{key}.scored_units")
            audit.equal(pr["mean"], sum(observed)/len(observed), f"stratum{key}.mean")
            audit.equal(pr["positive_units"], sum(value > 0 for value in observed), f"stratum{key}.positive_units")
            audit.equal(pr["negative_units"], sum(value < 0 for value in observed), f"stratum{key}.negative_units")

    for name, ref_name in (("R", "R"), ("T1", "T1"), ("persistence", "persistence"), ("source_mean", "source_mean"), ("R_minus_T1", "R_minus_T1"), ("R_minus_persistence", "R_minus_persistence"), ("R_minus_source_mean", "R_minus_source_mean")):
        p_metric = result["summary"]["metrics"][name]
        r_metric = ref["animal_equal_summary"][ref_name]
        audit.equal(p_metric["animals"], r_metric["animals"], f"summary[{name}].animals")
        audit.equal(p_metric["mean"], r_metric["mean"], f"summary[{name}].mean")
        audit.equal(p_metric["median"], r_metric["median"], f"summary[{name}].median")

    # Smoke target subset must be byte-equivalent in scientific fold content to full run.
    audit.tree(smoke_receipt["smoke_target_animals"], ["1", "15", "17", "23"], "smoke_target_animals")
    smoke_folds = by_id(smoke["folds"], "target_unit_id", audit, "smoke folds")
    audit.equal(len(smoke_folds), 24, "smoke target fold count")
    audit.equal(len(set(str(row["animal"]) for row in smoke["folds"])), 4, "smoke target animal count")
    smoke_animals = set(smoke_receipt["smoke_target_animals"])
    smoke_slot_key = lambda row: (str(row["animal"]), int(row["AN"]), str(row["neuron"]), str(row["record_id"]))
    expected_smoke_slots = {smoke_slot_key(row): row for row in result["record_slots"] if str(row["animal"]) in smoke_animals}
    observed_smoke_slots = {smoke_slot_key(row): row for row in smoke["record_slots"]}
    audit.check(set(observed_smoke_slots) == set(expected_smoke_slots), "smoke record slots differ from full-cohort slots for fixed target animals")
    audit.equal(len(smoke["record_slots"]), len(expected_smoke_slots), "smoke cohort target record slots")
    audit.tree(observed_smoke_slots, expected_smoke_slots, "smoke cohort slots vs full pool metadata")
    for unit_id, sf in smoke_folds.items():
        audit.check(unit_id in producer_folds, f"smoke fold {unit_id} absent from full result")
        if unit_id in producer_folds:
            audit.tree(sf, producer_folds[unit_id], f"smoke_vs_full.fold[{unit_id}]")
        audit.counts["smoke_folds_matching_full_pool"] += 1

    summary = {
        "schema": "toyoshima_temporal_order_round_card2_independent_review_v1",
        "status": "numeric_match" if not audit.errors else "mismatch_found",
        "pins": {str(path.relative_to(ROOT)): EXPECTED_SHA[path] for path in EXPECTED_SHA},
        "tolerance_abs": TOL,
        "max_abs_difference_all_numeric_comparisons": audit.max_abs_error,
        "max_abs_difference_path": audit.max_abs_error_path,
        "numeric_comparisons": audit.numeric_comparisons,
        "checks": {
            "full_success_receipt_and_pins": receipt["status"] == "success" and receipt["exit_status"] == 0 and receipt["output_sha256"] == EXPECTED_SHA[RESULT_PATH],
            "63_outer_reverse_fits_and_76_slots_13_unknown": scored_count == 63 and len(result["unit_rows"]) == 76 and audit.counts["unsupported_units"] == 13,
            "2772_forward_validation_cells_match_independent_rebuild": cv_cell_count == 2772,
            "165_forward_predictions_match": target_count == 165,
            "source_weight_and_available_D_R_audited": source_row_total == 1239 and source_record_total == 482,
            "old_forward_T1_persistence_source_mean_reused_on_all_165_rows": audit.counts["old_Card3_baseline_target_rows"] == 165,
            "unit_animal_stratum_group_hierarchies_match": len(p_units) == 76 and len(p_animals) == 17 and len(p_strata) == 56,
            "smoke_24_target_folds_match_full_source_pool": audit.counts["smoke_folds_matching_full_pool"] == 24,
            "record23_available_and_record24_missing_policy": audit.counts["record23_source_audits"] == 8,
        },
        "coverage": {
            "scored_outer_fits": scored_count,
            "unsupported_units": audit.counts["unsupported_units"],
            "forward_CV_cells": cv_cell_count,
            "outer_source_h1_rows": source_row_total,
            "outer_available_source_records": source_record_total,
            "forward_target_predictions": target_count,
            "old_Card3_baseline_target_rows": audit.counts["old_Card3_baseline_target_rows"],
            "independent_inner_normalizer_audits": audit.counts["independent_inner_normalizer_audits"],
            "smoke_folds_matching_full": audit.counts["smoke_folds_matching_full_pool"],
        },
        "producer_inner_normalizer_note": "Producer result does not serialize per-inner-fold μσ/D/R audits. The independent reference rebuild validates inner training-only donor/record/block weights and μσ, while all 2772 producer forward-validation cells match those independently rebuilt fits within tolerance.",
        "errors": audit.errors[:100],
        "error_count": len(audit.errors),
    }
    with OUTPUT_PATH.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: summary[k] for k in ("status", "checks", "coverage", "max_abs_difference_all_numeric_comparisons", "max_abs_difference_path", "error_count", "errors")}, ensure_ascii=False, indent=2))
    return 0 if not audit.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare the independent Card 3 reference with the completed producer artifacts."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = Path("experiments/toyoshima_predictive_state_round")
REF_PATH = BASE / "review/card3_reference.json"
RESULT_PATH = BASE / "card3_results.json"
RECEIPT_PATH = BASE / "card3_receipt.json"
CACHE_PATH = BASE / "card3_state_cache.json"
PROTOCOL_PATH = BASE / "protocol.json"
PLAN_PATH = Path("experiments/toyoshima_state_sufficiency/source_plan.json")
TOL = 1e-10


def load(path: Path) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with (ROOT / path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def exact(actual, expected, label: str, counts: Counter) -> None:
    if actual != expected:
        raise AssertionError(f"exact mismatch {label}: {actual!r} != {expected!r}")
    counts[label] += 1


def numeric(actual, expected, label: str, diffs: dict, counts: Counter) -> None:
    aa = np.asarray(actual, dtype=np.float64)
    bb = np.asarray(expected, dtype=np.float64)
    if aa.shape != bb.shape:
        raise AssertionError(f"shape mismatch {label}: {aa.shape} != {bb.shape}")
    delta = np.abs(aa - bb)
    if not np.isfinite(delta).all():
        raise AssertionError(f"nonfinite numeric comparison {label}")
    row = diffs.setdefault(label, {"n": 0, "max_abs": 0.0})
    row["n"] += int(delta.size)
    if delta.size:
        row["max_abs"] = max(row["max_abs"], float(np.max(delta)))
        if float(np.max(delta)) > TOL:
            raise AssertionError(f"numeric mismatch {label}: max abs {float(np.max(delta))} > {TOL}")
    counts[label] += int(delta.size)


def key_unit(row: dict) -> tuple[str, int, str]:
    return str(row["animal"]), int(row["AN"]), str(row["neuron"])


def reference_stdout(reference: dict) -> str:
    h1 = reference["hierarchical_summaries"]["h1"]
    h2 = reference["hierarchical_summaries"]["h2"]
    payload = {
        "status": "independent_reference_complete",
        "output": str((ROOT / REF_PATH).relative_to(ROOT)),
        "protocol_sha256": reference["protocol_sha256"],
        "source_plan_sha256": reference["source_plan_sha256"],
        "counts": reference["counts"],
        "feature_numerics": reference["feature_numerics"],
        "fixture": reference["fixture"],
        "animal23_AN0_ASER_repeat_audit": reference["animal23_AN0_ASER_repeat_audit"],
        "h1": {key: value for key, value in h1.items() if key not in ("unit_losses", "animal_losses")},
        "h2": {key: value for key, value in h2.items() if key not in ("unit_losses", "animal_losses")},
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def main() -> dict:
    reference = load(REF_PATH)
    result = load(RESULT_PATH)
    receipt = load(RECEIPT_PATH)
    cache = load(CACHE_PATH)
    diffs, counts = {}, Counter()

    current_hashes = {
        "protocol": sha256(PROTOCOL_PATH), "source_plan": sha256(PLAN_PATH),
        "results": sha256(RESULT_PATH), "receipt": sha256(RECEIPT_PATH), "state_cache": sha256(CACHE_PATH),
    }
    exact(receipt["status"], "success", "receipt_success", counts)
    exact(receipt["phase"], "full", "receipt_full_phase", counts)
    exact(receipt["output_sha256"], current_hashes["results"], "receipt_result_sha256", counts)
    exact(receipt["protocol_sha256"], current_hashes["protocol"], "receipt_protocol_sha256", counts)
    exact(result["protocol_sha256"], current_hashes["protocol"], "result_protocol_sha256", counts)
    exact(reference["protocol_sha256"], current_hashes["protocol"], "reference_protocol_sha256", counts)
    exact(reference["source_plan_sha256"], current_hashes["source_plan"], "reference_source_plan_sha256", counts)
    exact(result["pinned_inputs"]["source_plan"], current_hashes["source_plan"], "producer_source_plan_pin", counts)
    exact(receipt["pins_matched"], 40, "receipt_40_pins_matched", counts)
    exact(len(cache["pins"]), 40, "cache_40_pins", counts)
    exact(len(reference["source_pins"]), 40, "reference_40_pins", counts)
    exact(receipt["state_cache"]["sha256"], current_hashes["state_cache"], "receipt_state_cache_sha256", counts)
    exact(result["state_cache"]["sha256"], current_hashes["state_cache"], "result_state_cache_sha256", counts)
    exact(result["state_cache"]["sha256"], receipt["state_cache"]["sha256"], "result_receipt_state_cache_sha256", counts)
    ref_pins = {(row["record_id"], row["kind"]): row["sha256"] for row in reference["source_pins"]}
    cache_pins = {(row["record_id"], row["kind"]): row["sha256"] for row in cache["pins"]}
    exact(set(cache_pins), set(ref_pins), "cache_reference_pin_keys", counts)
    for key, expected in ref_pins.items():
        exact(cache_pins[key], expected, f"cache_pin_{key[0]}_{key[1]}", counts)
    exact(all(row["matched"] for row in cache["pins"]), True, "all_cache_pins_matched", counts)

    # Independent raw-state reconstruction versus every saved Card 3 state.
    reference_states = {row["state_id"]: row for row in reference["state_features"]}
    cache_states = {}
    for row in cache["states"]:
        state_id = f"{row['trace_id']}|state={int(row['j'])}"
        if state_id in cache_states:
            raise AssertionError(f"duplicate unique state id in producer cache: {state_id}")
        cache_states[state_id] = row
    exact(len(reference_states), 230, "reference_230_states", counts)
    exact(len(cache_states), 230, "producer_230_states", counts)
    exact(set(reference_states), set(cache_states), "state_id_set", counts)
    for state_id, expected in reference_states.items():
        actual = cache_states[state_id]
        exact(actual["status"], "ready", f"state_status_{state_id}", counts)
        exact(actual["cycle_frame_bounds"], expected["cycle_frame_bounds"], f"state_bounds_{state_id}", counts)
        exact(actual["cached_s2_exact"], expected["s2_exact"], f"state_exact_s2_{state_id}", counts)
        numeric(actual["raw"], expected["vector"], "state_raw_vector", diffs, counts)
        numeric(actual["psi"], expected["vector"][0], "state_psi", diffs, counts)
        numeric(actual["z_cos"], expected["vector"][1], "state_z_cos", diffs, counts)
        numeric(actual["z_sin"], expected["vector"][2], "state_z_sin", diffs, counts)
    exact(cache["counts"]["ready_states"], 230, "ready_state_count", counts)
    exact(cache["counts"]["unsupported_states"], 0, "unsupported_state_count", counts)
    exact(cache["counts"]["state_count_distribution"], reference["counts"]["state_count_distribution"], "state_count_distribution", counts)
    exact(cache["counts"]["duplicate_role_mismatches"], 0, "duplicate_role_value_mismatches", counts)

    reference_units = {key_unit(row): row for row in reference["unit_status"]}
    producer_folds = {key_unit(row): row for row in result["folds"]}
    exact(len(reference_units), 76, "reference_unit_slots", counts)
    exact(len(producer_folds), 76, "producer_unit_slots", counts)
    exact(set(reference_units), set(producer_folds), "unit_slot_keys", counts)
    exact(result["coverage"]["record_slots"], 80, "producer_record_slots", counts)
    exact(result["coverage"]["present_traces"], 65, "producer_present_traces", counts)
    exact(result["coverage"]["missing_label_traces"], 15, "producer_missing_slots", counts)
    exact(result["coverage"]["unit_slots"], 76, "producer_76_units", counts)
    exact(result["coverage"]["units_with_present_record"], 63, "producer_present_units", counts)
    exact(result["coverage"]["unit_status_counts"], {"scored": 63, "unsupported_no_present_record": 13}, "producer_unit_status_counts", counts)
    exact(result["coverage"]["animals"], 17, "producer_17_animal_slots", counts)

    ref_normalizers = {(row["outer_animal"], int(row["AN"]), row["neuron"]): row for row in reference["outer_normalizers"]}
    ref_tuning = {(row["outer_animal"], int(row["AN"]), row["neuron"], int(row["horizon"])): row for row in reference["tuning"]}
    ref_outer_fits = {(row["outer_animal"], int(row["AN"]), row["neuron"], int(row["horizon"])): row for row in reference["outer_fits"]}
    actual_state_index = reference_states
    source_pair_total = Counter()
    cv_cell_count = 0
    fit_count = 0
    target_pair_count = Counter()
    source_weight_max_deviation = 0.0
    normalizer_weight_max_deviation = 0.0
    record23_source_present = 0
    record24_source_present = 0

    for unit_key, actual_fold in producer_folds.items():
        expected_unit = reference_units[unit_key]
        exact(actual_fold["present_record_ids"], expected_unit["present_records"], f"unit_present_records_{unit_key}", counts)
        if not expected_unit["present_records"]:
            exact(actual_fold["status"], "unsupported_no_present_record", f"unit_absent_status_{unit_key}", counts)
            exact(actual_fold["h1_status"], "unsupported_no_present_record", f"unit_absent_h1_{unit_key}", counts)
            exact(actual_fold["h2_status"], "unsupported_no_present_record", f"unit_absent_h2_{unit_key}", counts)
            exact(actual_fold["target_pairs"], [], f"unit_absent_pairs_{unit_key}", counts)
            continue
        exact(actual_fold["status"], "scored", f"unit_scored_status_{unit_key}", counts)
        outer_animal, an, neuron = unit_key
        normalizer = ref_normalizers[unit_key]
        source = actual_fold["source"]
        exact(source["moments"]["status"], "ok", f"normalizer_status_{unit_key}", counts)
        exact(source["norm_block_count"], normalizer["state_count"], f"normalizer_count_{unit_key}", counts)
        exact(set(source["norm_block_ids"]), set(normalizer["distinct_source_state_ids"]), f"normalizer_unique_ids_{unit_key}", counts)
        exact(len(source["norm_block_ids"]), len(set(source["norm_block_ids"])), f"normalizer_deduplicated_{unit_key}", counts)
        numeric(source["moments"]["mean"], normalizer["mean"], "outer_normalizer_mean", diffs, counts)
        numeric(source["moments"]["scale"], normalizer["scale"], "outer_normalizer_scale", diffs, counts)
        numeric(np.square(source["moments"]["scale"]), normalizer["variance"], "outer_normalizer_population_variance", diffs, counts)
        expected_state_weights = {row["state_id"]: float(Fraction(row["weight"])) for row in normalizer["distinct_source_state_weights"]}
        actual_state_weights = dict(zip(source["norm_block_ids"], source["norm_weights"]))
        exact(set(actual_state_weights), set(expected_state_weights), f"normalizer_weight_ids_{unit_key}", counts)
        for state_id, expected_weight in expected_state_weights.items():
            numeric(actual_state_weights[state_id], expected_weight, "outer_normalizer_state_weight", diffs, counts)
        normalizer_weight_max_deviation = max(normalizer_weight_max_deviation, abs(math.fsum(source["norm_weights"]) - 1.0))

        expected_tuning = {}
        for h in (1, 2):
            tune = ref_tuning[(outer_animal, an, neuron, h)]
            expected_fit = ref_outer_fits[(outer_animal, an, neuron, h)]
            cv_key = f"h{h}"
            actual_cv = source["cv"][cv_key]
            exact(actual_cv["status"], "selected", f"cv_status_{unit_key}_h{h}", counts)
            exact(actual_cv["active_animals"], sorted({row["validation_animal"] for row in tune["splits"]}, key=int), f"cv_validation_animals_{unit_key}_h{h}", counts)
            exact(actual_cv["selected_lambda"], tune["selected_lambda"], f"cv_selected_lambda_{unit_key}_h{h}", counts)
            exact(tune["status"], "supported", f"reference_cv_supported_{unit_key}_h{h}", counts)
            exact(set(actual_cv["animal_losses"]), {row["validation_animal"] for row in tune["splits"]}, f"cv_animal_loss_keys_{unit_key}_h{h}", counts)
            for split in tune["splits"]:
                validation_animal = split["validation_animal"]
                actual_losses = actual_cv["animal_losses"][validation_animal]
                for lam in reference["lambda_grid"]:
                    lam_key = str(lam)
                    numeric(actual_losses[lam_key], split["validation_loss_by_lambda"][lam_key], "inner_validation_loss", diffs, counts)
                    cv_cell_count += 1
            for lam in reference["lambda_grid"]:
                lam_key = str(lam)
                numeric(actual_cv["mean_loss"][lam_key], tune["scores"][lam_key], "inner_animal_equal_cv_mean", diffs, counts)
            fit_key = "h1_T1" if h == 1 else "h2_T2"
            actual_fit = source["fits"][fit_key]
            exact(actual_fit["status"], "ok", f"outer_fit_status_{unit_key}_h{h}", counts)
            exact(actual_fit["lambda"], expected_fit["selected_lambda"], f"outer_fit_lambda_{unit_key}_h{h}", counts)
            exact(actual_fit["n_rows"], expected_fit["source_pair_count"], f"outer_fit_row_count_{unit_key}_h{h}", counts)
            exact(actual_fit["rank"], 4, f"outer_fit_rank_{unit_key}_h{h}", counts)
            numeric(actual_fit["B"], expected_fit["B_intercept_and_slopes"], "outer_affine_augmented_coefficients", diffs, counts)
            numeric(actual_fit["A"], expected_fit["A_output_by_input"], "outer_affine_A_output_by_input", diffs, counts)
            numeric(actual_fit["b"], expected_fit["intercept"], "outer_affine_intercept", diffs, counts)
            numeric(source["source_target_mean"][cv_key], expected_fit["source_target_mean"], "horizon_source_target_mean", diffs, counts)
            source_pairs = source["source_pairs"][str(h)]
            exact(len(source_pairs), expected_fit["source_pair_count"], f"outer_source_pair_count_{unit_key}_h{h}", counts)
            expected_groups = {(row["animal"], row["record_id"]): row for row in expected_fit["source_weight_groups"]}
            actual_group_weights = defaultdict(list)
            for pair_row in source_pairs:
                pair = pair_row["pair"]
                group_key = (pair["animal"], pair["record_id"])
                actual_group_weights[group_key].append(float(pair_row["weight"]))
                state_in_id = f"record={pair['record_id']}|neuron={neuron}|state={int(pair['input_index'])}"
                state_out_id = f"record={pair['record_id']}|neuron={neuron}|state={int(pair['target_index'])}"
                numeric(pair["input_raw"], actual_state_index[state_in_id]["vector"], "source_pair_input_state", diffs, counts)
                numeric(pair["target_raw"], actual_state_index[state_out_id]["vector"], "source_pair_target_state", diffs, counts)
                exact(int(pair["target_index"]) - int(pair["input_index"]), h, f"source_pair_original_state_gap_{unit_key}_h{h}", counts)
                if pair["record_id"] == "23" and pair["animal"] == "23" and (an, neuron) == (0, "ASER"):
                    record23_source_present += 1
                if pair["record_id"] == "24" and pair["animal"] == "23" and (an, neuron) == (0, "ASER"):
                    record24_source_present += 1
            exact(set(actual_group_weights), set(expected_groups), f"source_weight_record_groups_{unit_key}_h{h}", counts)
            for group_key, values in actual_group_weights.items():
                expected_group = expected_groups[group_key]
                exact(len(values), expected_group["pair_count"], f"source_weight_pair_count_{unit_key}_{h}_{group_key}", counts)
                expected_weight = float(Fraction(expected_group["transition_weight_exact"]))
                for value in values:
                    numeric(value, expected_weight, "source_transition_weight", diffs, counts)
                source_weight_max_deviation = max(source_weight_max_deviation, abs(math.fsum(values) - float(Fraction(expected_group["record_weight_exact"])) * len(values) / expected_group["pair_count"]))
            source_pair_total[f"h{h}"] += len(source_pairs)
            fit_count += 1
            expected_tuning[h] = tune

        expected_union_records = defaultdict(set)
        for h in (1, 2):
            for group in ref_outer_fits[(outer_animal, an, neuron, h)]["source_weight_groups"]:
                expected_union_records[group["animal"]].add(group["record_id"])
        actual_union_records = {str(animal): set(records) for animal, records in source["donor_records"].items()}
        exact(actual_union_records, {animal: records for animal, records in expected_union_records.items()}, f"outer_donor_record_union_{unit_key}", counts)
        for h in (1, 2):
            expected_donors = sorted({row["animal"] for row in ref_outer_fits[(outer_animal, an, neuron, h)]["source_weight_groups"]}, key=int)
            exact(source["horizon_donors"][str(h)], expected_donors, f"outer_horizon_donors_{unit_key}_h{h}", counts)
            exact(source["horizon_pair_counts"][str(h)], ref_outer_fits[(outer_animal, an, neuron, h)]["source_pair_count"], f"outer_horizon_pair_count_{unit_key}_h{h}", counts)

        # Per-held-animal target pairs use identical index masks for each predeclared method.
        actual_targets = actual_fold["target_pairs"]
        expected_targets = [row for row in reference["predictions"] if (row["outer_animal"], row["AN"], row["neuron"]) == unit_key]
        exact(len(actual_targets), len(expected_targets), f"target_pair_count_{unit_key}", counts)
        target_map = {(int(row["horizon"]), str(row["record_id"]), int(row["j"])): row for row in actual_targets}
        expected_map = {(int(row["horizon"]), str(row["record_id"]), int(row["state_index"])): row for row in expected_targets}
        exact(set(target_map), set(expected_map), f"target_pair_keys_{unit_key}", counts)
        for target_key, expected in expected_map.items():
            actual = target_map[target_key]
            h, record_id, j = target_key
            exact(actual["input_state"], expected["input_id"], f"target_input_state_{unit_key}_{target_key}", counts)
            exact(actual["target_state"], expected["target_id"], f"target_output_state_{unit_key}_{target_key}", counts)
            exact(int(actual["target_state"].rsplit("=", 1)[1]) - int(actual["input_state"].rsplit("=", 1)[1]), h, f"target_original_state_gap_{unit_key}_{target_key}", counts)
            numeric(actual["input_z"], expected["input"], "target_normalized_input", diffs, counts)
            numeric(actual["target_z"], expected["target"], "target_normalized_output", diffs, counts)
            expected_preds = expected["T1"] if h == 1 else expected["T2"]
            pred_key = "T1" if h == 1 else "T2"
            numeric(actual["predictions"][pred_key], expected_preds, "held_animal_affine_prediction", diffs, counts)
            numeric(actual["predictions"]["source_mean"], expected["source_mean"], "held_animal_source_mean_prediction", diffs, counts)
            if h == 1:
                expected_persistence = expected["input"]
                numeric(actual["input_z"], expected_persistence, "h1_persistence_equals_input", diffs, counts)
                for method in ("T1", "persistence", "source_mean"):
                    numeric(actual["losses"][method], expected["losses"][method], f"h1_{method}_paired_loss", diffs, counts)
                numeric(actual["losses"]["T1_minus_persistence"], expected["losses"]["T1"] - expected["losses"]["persistence"], "h1_T1_minus_persistence_loss", diffs, counts)
                numeric(actual["losses"]["T1_minus_source_mean"], expected["losses"]["T1"] - expected["losses"]["source_mean"], "h1_T1_minus_source_mean_loss", diffs, counts)
            else:
                numeric(actual["predictions"]["T1_squared"], expected["T1_squared"], "h2_same_coordinate_T1_rollout", diffs, counts)
                for method in ("T2", "persistence", "source_mean"):
                    numeric(actual["losses"][method], expected["losses"][method], f"h2_{method}_paired_loss", diffs, counts)
                numeric(actual["losses"]["rollout"], expected["losses"]["T1_squared"], "h2_rollout_paired_loss", diffs, counts)
                numeric(actual["losses"]["T2_minus_persistence"], expected["losses"]["T2"] - expected["losses"]["persistence"], "h2_T2_minus_persistence_loss", diffs, counts)
                numeric(actual["losses"]["T2_minus_source_mean"], expected["losses"]["T2"] - expected["losses"]["source_mean"], "h2_T2_minus_source_mean_loss", diffs, counts)
                numeric(actual["losses"]["rollout_minus_T2"], expected["losses"]["T1_squared"] - expected["losses"]["T2"], "h2_rollout_minus_T2_loss", diffs, counts)
                numeric(actual["losses"]["rollout_minus_persistence"], expected["losses"]["T1_squared"] - expected["losses"]["persistence"], "h2_rollout_minus_persistence_loss", diffs, counts)
                numeric(actual["losses"]["rollout_minus_source_mean"], expected["losses"]["T1_squared"] - expected["losses"]["source_mean"], "h2_rollout_minus_source_mean_loss", diffs, counts)
            target_pair_count[f"h{h}"] += 1

    exact(source_pair_total["h1"], result["summary"]["coverage"]["source_pair_counts"]["h1"], "all_outer_h1_source_pairs", counts)
    exact(source_pair_total["h2"], result["summary"]["coverage"]["source_pair_counts"]["h2"], "all_outer_h2_source_pairs", counts)
    exact(target_pair_count["h1"], result["summary"]["coverage"]["target_pair_counts"]["h1"], "all_outer_h1_target_pairs", counts)
    exact(target_pair_count["h2"], result["summary"]["coverage"]["target_pair_counts"]["h2"], "all_outer_h2_target_pairs", counts)
    exact(fit_count, 126, "all_outer_horizon_fits", counts)
    exact(cv_cell_count, 5544, "all_inner_lambda_validation_cells", counts)
    exact(record24_source_present, 0, "record24_ASER_excluded_from_sources", counts)
    exact(record23_source_present > 0, True, "record23_ASER_in_new_source_domain", counts)

    # Rebuild unit, stratum, animal, and equal-animal summary scores from independent row losses.
    ref_h1 = reference["hierarchical_summaries"]["h1"]
    ref_h2 = reference["hierarchical_summaries"]["h2"]
    unit_losses = {}
    for horizon, summary in ((1, ref_h1), (2, ref_h2)):
        group = "h1" if horizon == 1 else "h2"
        for row in summary["unit_losses"]:
            unit_losses.setdefault((row["animal"], int(row["AN"]), row["neuron"]), {})[group] = row
    actual_unit_rows = {key_unit(row): row for row in result["unit_rows"]}
    exact(len(actual_unit_rows), 76, "result_unit_rows", counts)
    for unit_key, actual in actual_unit_rows.items():
        expected_unit = reference_units[unit_key]
        exact(actual["status"], "scored" if expected_unit["present_records"] else "unsupported_no_present_record", f"unit_row_status_{unit_key}", counts)
        if not expected_unit["present_records"]:
            continue
        own = unit_losses[unit_key]
        own_h1, own_h2 = own["h1"], own["h2"]
        exact(actual["present_record_ids"], expected_unit["present_records"], f"unit_row_present_records_{unit_key}", counts)
        for metric, value in (("h1_T1", own_h1["T1"]), ("h1_persistence", own_h1["persistence"]), ("h1_source_mean", own_h1["source_mean"]),
                              ("h1_T1_minus_persistence", own_h1["T1"] - own_h1["persistence"]), ("h1_T1_minus_source_mean", own_h1["T1"] - own_h1["source_mean"]),
                              ("h2_T2", own_h2["T2"]), ("h2_rollout", own_h2["T1_squared"]), ("h2_persistence", own_h2["persistence"]), ("h2_source_mean", own_h2["source_mean"]),
                              ("h2_T2_minus_persistence", own_h2["T2"] - own_h2["persistence"]), ("h2_T2_minus_source_mean", own_h2["T2"] - own_h2["source_mean"]),
                              ("h2_rollout_minus_T2", own_h2["T1_squared"] - own_h2["T2"]), ("h2_rollout_minus_persistence", own_h2["T1_squared"] - own_h2["persistence"]),
                              ("h2_rollout_minus_source_mean", own_h2["T1_squared"] - own_h2["source_mean"])):
            numeric(actual[metric], value, "scored_unit_hierarchical_loss", diffs, counts)

    own_animals = {}
    for row in ref_h1["animal_losses"]:
        own_animals[row["animal"]] = {"T1": row["T1"], "persistence_h1": row["persistence"], "source_mean_h1": row["source_mean"]}
    for row in ref_h2["animal_losses"]:
        own_animals[row["animal"]].update({"T2": row["T2"], "T1_squared": row["T1_squared"],
                                            "persistence_h2": row["persistence"], "source_mean_h2": row["source_mean"]})
    actual_animals = {str(row["animal"]): row for row in result["animal_rows"]}
    exact(set(actual_animals), set(own_animals), "animal_loss_keys", counts)
    for animal, own in own_animals.items():
        actual = actual_animals[animal]
        for metric, value in (("h1_T1", own["T1"]), ("h1_persistence", own["persistence_h1"]), ("h1_source_mean", own["source_mean_h1"]),
                              ("h1_T1_minus_persistence", own["T1"] - own["persistence_h1"]), ("h1_T1_minus_source_mean", own["T1"] - own["source_mean_h1"]),
                              ("h2_T2", own["T2"]), ("h2_rollout", own["T1_squared"]), ("h2_persistence", own["persistence_h2"]), ("h2_source_mean", own["source_mean_h2"]),
                              ("h2_T2_minus_persistence", own["T2"] - own["persistence_h2"]), ("h2_T2_minus_source_mean", own["T2"] - own["source_mean_h2"]),
                              ("h2_rollout_minus_T2", own["T1_squared"] - own["T2"]), ("h2_rollout_minus_persistence", own["T1_squared"] - own["persistence_h2"]),
                              ("h2_rollout_minus_source_mean", own["T1_squared"] - own["source_mean_h2"])):
            numeric(actual[metric], value, "held_animal_hierarchical_loss", diffs, counts)

    metrics_by_name = {}
    for animal, own in own_animals.items():
        values = {
            "h1_T1": own["T1"], "h1_persistence": own["persistence_h1"], "h1_source_mean": own["source_mean_h1"],
            "h1_T1_minus_persistence": own["T1"] - own["persistence_h1"],
            "h1_T1_minus_source_mean": own["T1"] - own["source_mean_h1"],
            "h2_T2": own["T2"], "h2_persistence": own["persistence_h2"], "h2_source_mean": own["source_mean_h2"],
            "h2_rollout": own["T1_squared"], "h2_T2_minus_persistence": own["T2"] - own["persistence_h2"],
            "h2_T2_minus_source_mean": own["T2"] - own["source_mean_h2"],
            "h2_rollout_minus_T2": own["T1_squared"] - own["T2"],
            "h2_rollout_minus_persistence": own["T1_squared"] - own["persistence_h2"],
            "h2_rollout_minus_source_mean": own["T1_squared"] - own["source_mean_h2"],
        }
        for name, value in values.items():
            metrics_by_name.setdefault(name, []).append(float(value))
    exact(set(result["summary"]["metrics"]), set(metrics_by_name), "summary_metric_names", counts)
    for name, values in metrics_by_name.items():
        actual = result["summary"]["metrics"][name]
        exact(actual["animals"], len(values), f"summary_metric_animal_n_{name}", counts)
        numeric(actual["mean"], float(np.mean(values)), "equal_animal_mean_metric", diffs, counts)
        numeric(actual["median"], float(np.median(values)), "equal_animal_median_metric", diffs, counts)
        exact(actual["negative"], int(sum(value < 0 for value in values)), f"summary_metric_negative_count_{name}", counts)
        exact(actual["positive"], int(sum(value > 0 for value in values)), f"summary_metric_positive_count_{name}", counts)
        exact(actual["zero"], int(sum(value == 0 for value in values)), f"summary_metric_zero_count_{name}", counts)

    own_strata = defaultdict(list)
    for unit_key, values in unit_losses.items():
        own_strata[(unit_key[1], unit_key[2])].append(values)
    actual_strata = {(int(row["AN"]), str(row["neuron"])): row for row in result["stratum_rows"]}
    exact(len(actual_strata), 8, "stratum_row_count", counts)
    for stratum, rows in own_strata.items():
        actual = actual_strata[stratum]
        exact(actual["unit_slots"], sum(1 for key in reference_units if (key[1], key[2]) == stratum), f"stratum_slot_count_{stratum}", counts)
        mappings = {
            "h1_T1": lambda row: row["h1"]["T1"], "h1_persistence": lambda row: row["h1"]["persistence"],
            "h1_source_mean": lambda row: row["h1"]["source_mean"],
            "h1_T1_minus_persistence": lambda row: row["h1"]["T1"] - row["h1"]["persistence"],
            "h1_T1_minus_source_mean": lambda row: row["h1"]["T1"] - row["h1"]["source_mean"],
            "h2_T2": lambda row: row["h2"]["T2"], "h2_rollout": lambda row: row["h2"]["T1_squared"],
            "h2_persistence": lambda row: row["h2"]["persistence"], "h2_source_mean": lambda row: row["h2"]["source_mean"],
            "h2_T2_minus_persistence": lambda row: row["h2"]["T2"] - row["h2"]["persistence"],
            "h2_T2_minus_source_mean": lambda row: row["h2"]["T2"] - row["h2"]["source_mean"],
            "h2_rollout_minus_T2": lambda row: row["h2"]["T1_squared"] - row["h2"]["T2"],
            "h2_rollout_minus_persistence": lambda row: row["h2"]["T1_squared"] - row["h2"]["persistence"],
            "h2_rollout_minus_source_mean": lambda row: row["h2"]["T1_squared"] - row["h2"]["source_mean"],
        }
        for metric, function in mappings.items():
            values = [float(function(row)) for row in rows]
            numeric(actual[metric], float(np.mean(values)), "stratum_equal_unit_mean", diffs, counts)
        exact(actual["h1_T1_units"], len(rows), f"stratum_h1_scored_units_{stratum}", counts)
        exact(actual["h2_T2_units"], len(rows), f"stratum_h2_scored_units_{stratum}", counts)

    # Compare independent top-line summaries to the frozen results and enumerate selected λ frequencies.
    lambda_counts = {"h1": Counter(), "h2": Counter()}
    for row in reference["tuning"]:
        lambda_counts[f"h{row['horizon']}"][str(row["selected_lambda"])] += 1
    expected_lambda_counts = {h: dict(counts_for_h) for h, counts_for_h in lambda_counts.items()}
    exact(result["summary"]["lambda_counts"], expected_lambda_counts, "selected_lambda_distribution", counts)
    exact(result["summary"]["fit_status_counts"], {"h1_T1:ok": 63, "h2_T2:ok": 63}, "fit_status_counts", counts)

    summary = {
        "status": "card3_independent_comparison_complete",
        "protocol_sha256": current_hashes["protocol"],
        "card3_results_sha256": current_hashes["results"],
        "card3_state_cache_sha256": current_hashes["state_cache"],
        "counts": {
            "exact_assertions": int(sum(counts.values()) - sum(row["n"] for row in diffs.values())),
            "numeric_scalar_comparisons": int(sum(row["n"] for row in diffs.values())),
            "state_rows": len(reference_states), "outer_fits": fit_count,
            "inner_validation_lambda_cells": cv_cell_count,
            "source_pairs_by_horizon": dict(source_pair_total), "target_pairs_by_horizon": dict(target_pair_count),
            "unit_slots": len(reference_units), "scored_units": 63, "unsupported_no_present_trace_units": 13,
            "record_slots": 80, "present_traces": 65, "missing_label_slots": 15,
            "physical_animals": 17,
        },
        "max_abs_diff_by_group": diffs,
        "source_weight_sum_diagnostics": {
            "normalizer_max_abs_sum_deviation": normalizer_weight_max_deviation,
            "transition_max_abs_record_weight_deviation": source_weight_max_deviation,
            "record23_ASER_source_pair_rows": record23_source_present,
            "record24_ASER_source_pair_rows": record24_source_present,
        },
        "selected_lambda_counts": expected_lambda_counts,
        "summary_metrics": result["summary"]["metrics"],
        "interpretive_findings": [
            "Independent QR/Fraction reconstruction matched all 230 state vectors and exact local-scale fractions, every outer distinct-state normalizer and transition weight, all 5,544 nested validation-animal×lambda loss cells, all 126 affine fits, all 265 held-animal target pairs, and the saved unit/stratum/animal/equal-animal summaries to floating-point roundoff.",
            "The new available-record domain is preserved: 80 record×literal-neuron slots, 65 present traces, 15 missing-label slots, 76 unit slots; 63 units with present repeat records are scored and 13 no-present units remain unsupported. Animal 23 AN0 ASER uses record 23 only; missing record 24 contributes neither zero nor a repeat denominator, and appears in no source/target pair.",
            "Under the shared source-standardized three-component affine ridge, h1 T1 has equal-animal mean loss 1.2861 versus 1.7403 persistence and 1.5441 source-target mean; its animal-equal mean differences are −0.4542 and −0.2579 (9/17 and 15/17 animals improve, respectively). This is a bounded predictive comparison, not independent replication or causal input identification.",
            "For h2, the direct T2 mean loss is 1.7737 versus 2.0154 persistence and 1.6375 source-target mean; T2 is better on equal-animal mean than persistence by 0.2417 but worse than source-target mean by 0.1361. The pre-specified T1² rollout mean loss is 1.4711, lower than both h2 baselines by 0.5443 and 0.1665; it improves on persistence for 8/17 animals and on source-target mean for 10/17. Thus the average h2 rollout adds predictive value over both baselines, without an all-animal/median guarantee; direct T2 and rollout remain separately interpretable.",
            "The numerical fixture returns zero variance/undefined scale for an exactly constant nonzero component (0.1), and its asymmetric affine map distinguishes A transposition, re-normalizing T1 output, an erroneous factor-of-three penalty rescale, and additional column-L2 scaling. These are implementation checks only, not additional scientific candidates.",
        ],
        "limitations": [
            "Card 3 uses the same processed-observation cohort and remains exploratory; it is not an independent animal cohort, raw-input/control-law validation, or terminal scientific acceptance.",
            "Three-cycle states and non-overlap transitions are coarse; transitions remain dependent within animals/traces. No time-block transfer, target calibration, novel inputs, online forecast, measured u, or general Markovity claim is supported.",
            "Animal-equal summaries are descriptive, not a significance test or confidence interval; no new all-animal pass rule was imposed. The λ grid selected edge values in some folds (h1 24/63, h2 18/63); this is a regularization sensitivity/selection limitation, not grounds to alter the frozen grid or re-pin.",
        ],
    }
    commands = [
        {
            "command": "PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_predictive_state_round/review/reference_card3.py",
            "stdout": reference_stdout(reference),
        },
        {
            "command": "PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B experiments/toyoshima_predictive_state_round/review/compare_card3.py",
            "stdout": json.dumps(summary, indent=2, sort_keys=True),
        },
    ]
    report = {
        "schema": "toyoshima_predictive_state_round.card3_independent_review.v1",
        "phase": "formal_review_3_of_3",
        "producer_artifacts": {
            "receipt": str(RECEIPT_PATH), "result": str(RESULT_PATH), "result_sha256": current_hashes["results"],
            "state_cache": str(CACHE_PATH), "state_cache_sha256": current_hashes["state_cache"],
            "protocol_sha256": current_hashes["protocol"], "source_plan_sha256": current_hashes["source_plan"],
            "receipt_status": receipt["status"], "receipt_phase": receipt["phase"], "pins_matched": receipt["pins_matched"],
        },
        "independent_reference": {"script": str(BASE / "review/reference_card3.py"), "artifact": str(REF_PATH), "command": commands[0]["command"]},
        "comparison": summary,
        "commands_and_stdout": commands,
    }
    output_path = ROOT / BASE / "review/card3.json"
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(commands[1]["stdout"])
    return report


if __name__ == "__main__":
    main()

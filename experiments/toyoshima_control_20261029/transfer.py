"""Animal-heldout transfer analysis for the frozen real Toyoshima calcium data.

This is an exploratory retrospective analysis of supplied processed traces, not a
strict-online forecast or evidence for a protocol-general intervention law.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import analysis_core as core

BASE = core.BASE
SOURCE = Path(__file__).resolve()
GROUPS = {
    "all_named": None,
    "prespecified_sensory": ("ASEL", "ASER", "BAGL", "BAGR"),
}
EVIDENCE_SCHEMA = "toyoshima_transfer_saved_arrays_v1"
RESULT_SCHEMA = "toyoshima_transfer_result_v1"
ARTIFACT_SCHEMA = "toyoshima_transfer_artifact_hashes_v1"


def _snapshot_hashes(manifest: dict) -> dict[str, str]:
    """Verify and record every frozen processed-data snapshot used by the cohort."""
    hashes = {}
    for row in manifest["records"]:
        path = BASE / row["snapshot"]
        actual = core.sha256(path)
        if actual != row["snapshot_sha256"]:
            raise ValueError(f"frozen calcium snapshot changed for sample {row['sample_id']}")
        hashes[row["sample_id"]] = actual
    return hashes


def _names(cache: dict) -> list[str]:
    names = [str(name) for name in cache["names"]]
    if len(names) != len(set(names)):
        raise ValueError("canonical neuron names must be unique within each record")
    return names



def _donor_moments(
    row: dict,
    neuron: str,
    scenario_rows: list[dict],
    caches: dict[str, dict],
    horizon: int,
) -> tuple[dict | None, list[dict], int]:
    """Combine valid records equally within animal, then animals equally."""
    records_by_animal: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    candidate_count = 0
    for donor_row in scenario_rows:
        # Exclude every recording of the heldout biological animal, irrespective
        # of stratum; then require the frozen same-anesthesia donor stratum.
        if donor_row["animal"] == row["animal"]:
            continue
        if donor_row["anesthesia"] != row["anesthesia"]:
            continue
        donor_cache = caches[donor_row["sample_id"]]
        donor_names = _names(donor_cache)
        if neuron not in donor_names:
            continue
        candidate_count += 1
        donor_channel = donor_names.index(neuron)
        stats = core.moment(donor_cache, donor_channel, horizon)
        if stats is not None:
            records_by_animal[donor_row["animal"]].append((donor_row, stats))

    donor_animal_moments = []
    donor_metadata = []
    for animal in sorted(records_by_animal):
        entries = records_by_animal[animal]
        # Each record has equal weight within its biological animal.  The
        # resulting animal moments then have equal weight across donor animals.
        animal_stats = core.combine_moments([stats for _, stats in entries])
        donor_animal_moments.append(animal_stats)
        donor_metadata.append({
            "animal": animal,
            "records": [
                {"sample_id": record["sample_id"], "training_examples": int(stats["count"])}
                for record, stats in entries
            ],
            "record_count": len(entries),
        })
    if len(donor_animal_moments) < 3:
        return None, donor_metadata, candidate_count
    return core.combine_moments(donor_animal_moments), donor_metadata, candidate_count


def _case_arrays(
    row: dict,
    scenario: str,
    horizon: int,
    data: dict,
    cache: dict,
    batch: dict,
    scenario_rows: list[dict],
    caches: dict[str, dict],
    protocol: dict,
) -> tuple[dict[str, np.ndarray], dict]:
    all_names = _names(cache)
    data_names = [str(name) for name in data["names"]]
    if data_names != all_names:
        raise ValueError(f"cached channel order differs from sample {row['sample_id']} snapshot")
    n_windows = int(batch["origins"].size)
    truth_saved = np.asarray(batch["truth"], dtype=np.float64).copy()
    valid_saved = np.zeros((n_windows, len(all_names)), dtype=np.bool_)
    channel_status = []
    supported_indices = []
    fit_inputs = {}
    for channel, neuron in enumerate(all_names):
        shared_stats, donors, candidate_count = _donor_moments(
            row, neuron, scenario_rows, caches, horizon
        )
        own_stats = core.moment(cache, channel, horizon)
        features, truth, valid = core.channel_examples(batch, channel)
        valid_saved[:, channel] = valid
        valid_count = int(valid.sum())
        reasons = []
        if len(donors) < int(protocol["estimation"]["minimum_distinct_donor_animals"]):
            reasons.append("fewer_than_minimum_distinct_donor_animals")
        if own_stats is None:
            reasons.append("missing_target_within_training_moment")
        if valid_count < int(protocol["split"]["minimum_test_examples"]):
            reasons.append("fewer_than_minimum_test_examples")
        scored = not reasons
        status = {
            "name": neuron,
            "channel_index": channel,
            "scored": scored,
            "status": "scored" if scored else "unsupported",
            "unsupported_reasons": reasons,
            "donor_candidate_record_count": candidate_count,
            "valid_donor_record_count": sum(donor["record_count"] for donor in donors),
            "donor_animals": donors,
            "distinct_donor_animal_count": len(donors),
            "valid_test_examples": valid_count,
            "target_training_examples": None if own_stats is None else int(own_stats["count"]),
        }
        channel_status.append(status)
        if scored:
            if shared_stats is None or own_stats is None:
                raise ValueError("supported channel lacks required training moments")
            supported_indices.append(channel)
            fit_inputs[channel] = (shared_stats, own_stats, features, truth, valid)

    supported_indices_array = np.asarray(supported_indices, dtype=np.int64)
    n_supported = len(supported_indices)
    shared_prediction = np.full((len(core.MODELS), n_windows, n_supported), np.nan, dtype=np.float64)
    within_prediction = np.full_like(shared_prediction, np.nan)
    prediction_mask = np.zeros((len(core.MODELS), n_windows, n_supported), dtype=np.bool_)
    shared_coefficient = np.empty((len(core.MODELS), n_supported, 23), dtype=np.float64)
    shared_intercept = np.empty((len(core.MODELS), n_supported), dtype=np.float64)
    within_coefficient = np.empty_like(shared_coefficient)
    within_intercept = np.empty_like(shared_intercept)

    for scored_channel, channel in enumerate(supported_indices):
        shared_stats, own_stats, features, channel_truth, valid = fit_inputs[channel]
        if int(valid.sum()) != channel_status[channel]["valid_test_examples"]:
            raise ValueError("test validity changed while fitting a supported channel")
        for model_index, model in enumerate(core.MODELS):
            shared_fit = core.fit_ridge(shared_stats, model, protocol)
            within_fit = core.fit_ridge(own_stats, model, protocol)
            shared_coefficient[model_index, scored_channel] = shared_fit["coefficient"]
            shared_intercept[model_index, scored_channel] = shared_fit["intercept"]
            within_coefficient[model_index, scored_channel] = within_fit["coefficient"]
            within_intercept[model_index, scored_channel] = within_fit["intercept"]
            shared_prediction[model_index, valid, scored_channel] = core.predict(
                shared_fit, features[valid]
            )
            within_prediction[model_index, valid, scored_channel] = core.predict(
                within_fit, features[valid]
            )
            prediction_mask[model_index, valid, scored_channel] = True

    scored_mask = np.zeros(len(all_names), dtype=np.bool_)
    scored_mask[supported_indices_array] = True
    arrays = {
        "origins": np.asarray(batch["origins"], dtype=np.int64),
        "targets": np.asarray(batch["targets"], dtype=np.int64),
        "all_channel_names": np.asarray(all_names, dtype=np.str_),
        "scored_channel_indices": supported_indices_array,
        "scored_channel_mask": scored_mask,
        "truth": truth_saved,
        "valid_window_mask": valid_saved,
        "shared_predictions": shared_prediction,
        "within_predictions": within_prediction,
        "prediction_mask": prediction_mask,
        "shared_coefficients": shared_coefficient,
        "shared_intercepts": shared_intercept,
        "within_coefficients": within_coefficient,
        "within_intercepts": within_intercept,
    }
    metadata = {
        "scenario": scenario,
        "sample_id": row["sample_id"],
        "animal": row["animal"],
        "anesthesia": int(row["anesthesia"]),
        "horizon_seconds": int(horizon),
        "realized_horizon_seconds": float(batch["realized_horizon_seconds"]),
        "fps": float(row["fps"]),
        "all_channel_names": all_names,
        "supported_channel_names": [all_names[index] for index in supported_indices],
        "channel_status": channel_status,
        "excluded_heldout_animal_sample_ids": sorted(
            candidate["sample_id"] for candidate in scenario_rows
            if candidate["animal"] == row["animal"]
        ),
        "split": core.split_bounds(row, protocol),
        "test_window_count": n_windows,
    }
    if any(donor["animal"] == row["animal"] for status in channel_status for donor in status["donor_animals"]):
        raise ValueError("heldout animal leaked into donor metadata")
    return arrays, metadata
def _iter_case_arrays(output: Path, case: dict) -> dict[str, np.ndarray]:
    fields = (
        "origins", "targets", "all_channel_names", "scored_channel_indices",
        "scored_channel_mask", "truth", "valid_window_mask", "shared_predictions",
        "within_predictions", "prediction_mask", "shared_coefficients", "shared_intercepts",
        "within_coefficients", "within_intercepts",
    )
    with np.load(output / case["evidence_file"], allow_pickle=False) as archive:
        if set(archive.files) != set(fields):
            raise ValueError("per-case evidence archive has an unexpected array schema")
        return {field: archive[field] for field in fields}




def _selected_group_names(names: list[str], group: str) -> list[str]:
    selected = GROUPS[group]
    return names if selected is None else [name for name in names if name in selected]


def _checked_losses(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    result = core.losses(truth, prediction)
    if not np.isfinite([result["mse"], result["mae"]]).all():
        raise ValueError("nonfinite heldout loss; retain the numerical failure")
    return result


def _validate_saved_case(case: dict, values: dict[str, np.ndarray]) -> None:
    names = [str(name) for name in values["all_channel_names"]]
    indices = np.asarray(values["scored_channel_indices"], dtype=np.int64)
    score_mask = np.asarray(values["scored_channel_mask"], dtype=np.bool_)
    truth = np.asarray(values["truth"])
    valid = np.asarray(values["valid_window_mask"], dtype=np.bool_)
    shared = np.asarray(values["shared_predictions"])
    within = np.asarray(values["within_predictions"])
    prediction_mask = np.asarray(values["prediction_mask"], dtype=np.bool_)
    if len(names) != len(set(names)) or score_mask.shape != (len(names),):
        raise ValueError("saved canonical channel names or scored mask are malformed")
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(names)):
        raise ValueError("saved scored channel indices are malformed")
    expected_mask = np.zeros(len(names), dtype=np.bool_)
    expected_mask[indices] = True
    if not np.array_equal(score_mask, expected_mask):
        raise ValueError("saved scored channel mask disagrees with its indices")
    n_windows, n_all_channels = truth.shape
    n_scored = len(indices)
    if n_windows != case["test_window_count"] or n_all_channels != len(names):
        raise ValueError("saved truth dimensions disagree with case metadata")
    if valid.shape != truth.shape or shared.shape != (len(core.MODELS), n_windows, n_scored):
        raise ValueError("saved test truth/prediction dimensions disagree")
    if within.shape != shared.shape or prediction_mask.shape != shared.shape:
        raise ValueError("saved within predictions or masks have invalid dimensions")
    scored_valid = valid[:, indices]
    if not np.array_equal(prediction_mask, np.broadcast_to(scored_valid, prediction_mask.shape)):
        raise ValueError("shared/within scoring masks are not matched")
    if not np.isfinite(truth[valid]).all():
        raise ValueError("saved valid target truth contains nonfinite values")
    if not np.isfinite(shared[prediction_mask]).all() or not np.isfinite(within[prediction_mask]).all():
        raise ValueError("saved scored prediction contains nonfinite values")
    if np.any(np.isfinite(shared[~prediction_mask])) or np.any(np.isfinite(within[~prediction_mask])):
        raise ValueError("saved predictions contain values outside their explicit masks")
    for channel in indices:
        if int(valid[:, channel].sum()) != case["channel_status"][int(channel)]["valid_test_examples"]:
            raise ValueError("saved scored validity disagrees with channel metadata")
    if values["shared_coefficients"].shape != (len(core.MODELS), n_scored, 23):
        raise ValueError("saved shared coefficients have invalid dimensions")
    if values["within_coefficients"].shape != (len(core.MODELS), n_scored, 23):
        raise ValueError("saved within coefficients have invalid dimensions")
    if values["shared_intercepts"].shape != (len(core.MODELS), n_scored):
        raise ValueError("saved shared intercepts have invalid dimensions")
    if values["within_intercepts"].shape != (len(core.MODELS), n_scored):
        raise ValueError("saved within intercepts have invalid dimensions")
    if not np.isfinite(values["shared_coefficients"]).all() or not np.isfinite(values["within_coefficients"]).all():
        raise ValueError("saved fitted coefficients contain nonfinite values")
    if not np.isfinite(values["shared_intercepts"]).all() or not np.isfinite(values["within_intercepts"]).all():
        raise ValueError("saved fitted intercepts contain nonfinite values")
    if [names[index] for index in indices] != case["supported_channel_names"]:
        raise ValueError("saved supported channel names disagree with scored indices")


def _analyze_saved_arrays(cases: list[dict], output: Path, protocol: dict) -> dict:
    record_rows = []
    case_groups = []
    donor_report = []
    for case in cases:
        values = _iter_case_arrays(output, case)
        _validate_saved_case(case, values)
        all_names = [str(name) for name in values["all_channel_names"]]
        scored_indices = np.asarray(values["scored_channel_indices"], dtype=np.int64)
        scored_names = [all_names[index] for index in scored_indices]
        truth = np.asarray(values["truth"])
        valid = np.asarray(values["valid_window_mask"], dtype=np.bool_)
        shared = np.asarray(values["shared_predictions"])
        within = np.asarray(values["within_predictions"])
        score_by_name = {name: index for index, name in enumerate(scored_names)}
        all_channel_by_name = {name: index for index, name in enumerate(all_names)}
        for group in GROUPS:
            observed_names = _selected_group_names(all_names, group)
            scored_group_names = [name for name in observed_names if name in score_by_name]
            denominator = len(observed_names)
            numerator = len(scored_group_names)
            coverage = float(numerator / denominator) if denominator else None
            per_model_shared = {model: [] for model in core.MODELS}
            per_model_within = {model: [] for model in core.MODELS}
            for name in scored_group_names:
                channel = score_by_name[name]
                target_channel = all_channel_by_name[name]
                mask = valid[:, target_channel]
                if int(mask.sum()) < int(protocol["split"]["minimum_test_examples"]):
                    raise ValueError("a saved scored channel is below the frozen test-example minimum")
                for model_index, model in enumerate(core.MODELS):
                    per_model_shared[model].append(_checked_losses(
                        truth[mask, target_channel], shared[model_index, mask, channel]
                    ))
                    per_model_within[model].append(_checked_losses(
                        truth[mask, target_channel], within[model_index, mask, channel]
                    ))
            case_group = {
                "scenario": case["scenario"],
                "sample_id": case["sample_id"],
                "animal": case["animal"],
                "anesthesia": case["anesthesia"],
                "horizon_seconds": case["horizon_seconds"],
                "group": group,
                "observed_channel_count": denominator,
                "scored_channel_count": numerator,
                "coverage": coverage,
                "observed_channel_names": observed_names,
                "scored_channel_names": scored_group_names,
                "unsupported_channel_names": [name for name in observed_names if name not in score_by_name],
                "scored": numerator > 0,
            }
            case_groups.append(case_group)
            if numerator:
                ar_shared = per_model_shared[core.MODELS[0]]
                ar_mse = float(np.mean([item["mse"] for item in ar_shared]))
                ar_mae = float(np.mean([item["mae"] for item in ar_shared]))
                for model in core.MODELS:
                    channel_losses = per_model_shared[model]
                    within_losses = per_model_within[model]
                    record_rows.append({
                        "scenario": case["scenario"],
                        "anesthesia": case["anesthesia"],
                        "horizon_seconds": case["horizon_seconds"],
                        "group": group,
                        "model": model,
                        "sample_id": case["sample_id"],
                        "animal": case["animal"],
                        "mse": float(np.mean([item["mse"] for item in channel_losses])),
                        "mae": float(np.mean([item["mae"] for item in channel_losses])),
                        "ar_mse": ar_mse,
                        "ar_mae": ar_mae,
                        "coverage": coverage,
                        "within_mse": float(np.mean([item["mse"] for item in within_losses])),
                        "within_mae": float(np.mean([item["mae"] for item in within_losses])),
                        "scored_channel_count": numerator,
                        "observed_channel_count": denominator,
                        "valid_test_examples_by_channel": {
                            name: int(valid[:, all_channel_by_name[name]].sum()) for name in scored_group_names
                        },
                    })
        scored_status = [item for item in case["channel_status"] if item["scored"]]
        donor_report.append({
            "scenario": case["scenario"],
            "sample_id": case["sample_id"],
            "target_animal": case["animal"],
            "anesthesia": case["anesthesia"],
            "horizon_seconds": case["horizon_seconds"],
            "supported_channel_count": len(scored_status),
            "unsupported_channel_count": len(case["channel_status"]) - len(scored_status),
            "minimum_distinct_donor_animals": int(protocol["estimation"]["minimum_distinct_donor_animals"]),
            "donor_weighting": protocol["estimation"]["donor_weighting"],
            "channels": [
                {
                    "name": item["name"],
                    "scored": item["scored"],
                    "status": item["status"],
                    "unsupported_reasons": item["unsupported_reasons"],
                    "donor_animals": item["donor_animals"],
                    "distinct_donor_animal_count": item["distinct_donor_animal_count"],
                    "donor_candidate_record_count": item["donor_candidate_record_count"],
                    "valid_donor_record_count": item["valid_donor_record_count"],
                    "valid_test_examples": item["valid_test_examples"],
                    "target_training_examples": item["target_training_examples"],
                }
                for item in case["channel_status"]
            ],
        })

    record_summary = core.summarize_records(record_rows)
    cohort = _cohort_coverage(case_groups)
    hypotheses = _hypotheses(record_summary, cohort, protocol)
    return {
        "record_loss_summary": record_summary,
        "case_group_coverage": case_groups,
        "cohort_coverage": cohort,
        "donor_report": donor_report,
        "hypotheses": hypotheses,
    }


def _cohort_coverage(case_groups: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in case_groups:
        key = (row["scenario"], row["anesthesia"], row["horizon_seconds"], row["group"])
        grouped[key].append(row)
    result = []
    for key in sorted(grouped):
        records = grouped[key]
        by_animal: dict[str, list[dict]] = defaultdict(list)
        for row in records:
            by_animal[row["animal"]].append(row)
        animal_entries = []
        for animal in sorted(by_animal):
            animal_records = by_animal[animal]
            observed_records = [record for record in animal_records if record["observed_channel_count"] > 0]
            coverages = [record["coverage"] for record in observed_records]
            scored_records = [record for record in observed_records if record["scored_channel_count"] > 0]
            animal_entries.append({
                "animal": animal,
                "target_record_count": len(animal_records),
                "records_with_observed_labels": len(observed_records),
                "records_with_scored_labels": len(scored_records),
                "zero_support_observed_records": len(observed_records) - len(scored_records),
                "observed_label_count": sum(record["observed_channel_count"] for record in animal_records),
                "scored_label_count": sum(record["scored_channel_count"] for record in animal_records),
                "coverage": float(np.mean(coverages)) if coverages else None,
                "all_observed_records_scored": bool(observed_records) and len(observed_records) == len(scored_records),
            })
        coverage_values = [item["coverage"] for item in animal_entries if item["coverage"] is not None]
        result.append({
            "scenario": key[0],
            "anesthesia": key[1],
            "horizon_seconds": key[2],
            "group": key[3],
            "target_record_count": len(records),
            "target_animal_count": len(by_animal),
            "records_with_observed_labels": sum(row["observed_channel_count"] > 0 for row in records),
            "records_with_scored_labels": sum(row["scored_channel_count"] > 0 for row in records),
            "zero_support_observed_record_count": sum(
                row["observed_channel_count"] > 0 and row["scored_channel_count"] == 0 for row in records
            ),
            "zero_support_animal_count": sum(
                item["records_with_observed_labels"] > 0 and item["records_with_scored_labels"] == 0
                for item in animal_entries
            ),
            "no_observed_label_animal_count": sum(
                item["records_with_observed_labels"] == 0 for item in animal_entries
            ),
            "incomplete_score_animal_count": sum(
                item["records_with_observed_labels"] > item["records_with_scored_labels"] for item in animal_entries
            ),
            "coverage_defined_animal_count": len(coverage_values),
            "coverage_over_animals": _distribution(coverage_values),
            "animals": animal_entries,
        })
    return result


def _distribution(values: list[float]) -> dict:
    values = [float(value) for value in values]
    return {
        "count": len(values),
        "mean": float(np.mean(values)) if values else None,
        "median": float(np.median(values)) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _hypotheses(record_summary: dict, cohort: list[dict], protocol: dict) -> dict:
    primary_horizon = int(protocol["prediction"]["primary_horizon_seconds"])
    summary_animals = record_summary["animal_rows"]
    summary_lookup = {
        (row["scenario"], row["anesthesia"], row["horizon_seconds"], row["group"], row["model"], row["animal"]): row
        for row in summary_animals
    }
    coverage_cells = {
        (row["scenario"], row["anesthesia"], row["horizon_seconds"], row["group"]): row
        for row in cohort
    }
    h1_results = []
    h2_results = []
    h3_results = []
    for cell_key, coverage_cell in sorted(coverage_cells.items()):
        scenario, anesthesia, horizon, group = cell_key
        if horizon != primary_horizon:
            continue
        animal_coverage = {item["animal"]: item for item in coverage_cell["animals"]}
        target_animals = sorted(animal_coverage)
        total_animals = len(target_animals)
        total_tested = total_animals > 0

        # A repeated-record animal is contrast-complete only when every record
        # with an observed group label is scored; otherwise its contrast is
        # explicitly unavailable rather than silently improved by dropping it.
        complete_metrics = {}
        for animal in target_animals:
            coverage_item = animal_coverage[animal]
            observed_records = coverage_item["records_with_observed_labels"]
            available = {}
            for model in core.MODELS:
                summary_row = summary_lookup.get((scenario, anesthesia, horizon, group, model, animal))
                if (summary_row is not None and observed_records > 0
                        and summary_row["records"] == observed_records
                        and coverage_item["all_observed_records_scored"]):
                    available[model] = summary_row
            complete_metrics[animal] = available

        ar_level_skills = []
        h1_per_animal = []
        for animal in target_animals:
            row = complete_metrics[animal].get("AR_level")
            skill = None if row is None else row["mse_skill"]
            if skill is not None:
                ar_level_skills.append(skill)
            h1_per_animal.append({"animal": animal, "mse_skill": skill})
        h1_positive = sum(item["mse_skill"] is not None and item["mse_skill"] > 0 for item in h1_per_animal)
        h1_median = float(np.median(ar_level_skills)) if ar_level_skills else None
        h1_rule = protocol["hypotheses"]["H1_nominal_predictive_information"]["support"]
        h1_results.append({
            "scenario": scenario,
            "anesthesia": anesthesia,
            "horizon_seconds": horizon,
            "group": group,
            "contrast": "shared AR_level versus shared AR on identical supported channels/windows",
            "median_mse_skill": h1_median,
            "valid_complete_animals": len(ar_level_skills),
            "target_animals": total_animals,
            "positive_animals": h1_positive,
            "positive_fraction_all_target_animals": float(h1_positive / total_animals) if total_animals else None,
            "median_skill_condition_met": h1_median is not None and h1_median > 0.05,
            "two_thirds_positive_condition_met": bool(total_tested and h1_positive * 3 >= total_animals * 2),
            "frozen_support_rule": h1_rule,
            "meets_frozen_support_rule": bool(
                h1_median is not None and h1_median > 0.05 and total_tested
                and h1_positive * 3 >= total_animals * 2
            ),
            "animals": h1_per_animal,
        })

        h2_deltas = []
        h2_per_animal = []
        for animal in target_animals:
            rows = complete_metrics[animal]
            ar_row = rows.get("AR")
            level_row = rows.get("AR_level")
            clock_row = rows.get("AR_clock")
            delta = None
            if (ar_row is not None and level_row is not None and clock_row is not None
                    and ar_row["mse"] is not None and level_row["mse"] is not None
                    and clock_row["mse"] is not None):
                delta = core.safe_ratio(clock_row["mse"] - level_row["mse"], ar_row["mse"])
            if delta is not None:
                h2_deltas.append(delta)
            h2_per_animal.append({"animal": animal, "finite_clock_contrast": delta})
        h2_positive = sum(item["finite_clock_contrast"] is not None and item["finite_clock_contrast"] > 0 for item in h2_per_animal)
        h2_median = float(np.median(h2_deltas)) if h2_deltas else None
        h2_rule = protocol["hypotheses"]["H2_finite_clock_contrast"]["support"]
        h2_results.append({
            "scenario": scenario,
            "anesthesia": anesthesia,
            "horizon_seconds": horizon,
            "group": group,
            "contrast": "(shared AR_clock MSE - shared AR_level MSE) / shared AR MSE",
            "median_finite_clock_contrast": h2_median,
            "valid_complete_animals": len(h2_deltas),
            "target_animals": total_animals,
            "positive_animals": h2_positive,
            "positive_fraction_all_target_animals": float(h2_positive / total_animals) if total_animals else None,
            "median_condition_met": h2_median is not None and h2_median > 0.05,
            "two_thirds_positive_condition_met": bool(total_tested and h2_positive * 3 >= total_animals * 2),
            "frozen_support_rule": h2_rule,
            "meets_frozen_support_rule": bool(
                h2_median is not None and h2_median > 0.05 and total_tested
                and h2_positive * 3 >= total_animals * 2
            ),
            "animals": h2_per_animal,
        })

        for model in core.MODELS:
            ratios = []
            coverage_values = []
            animal_results = []
            ratio_at_or_below = 0
            for animal in target_animals:
                coverage_item = animal_coverage[animal]
                summary_row = complete_metrics[animal].get(model)
                ratio = None if summary_row is None else summary_row["transfer_mse_ratio"]
                coverage_value = coverage_item["coverage"]
                if ratio is not None:
                    ratios.append(ratio)
                    if ratio <= 1.1:
                        ratio_at_or_below += 1
                if coverage_value is not None:
                    coverage_values.append(coverage_value)
                animal_results.append({
                    "animal": animal,
                    "records_with_observed_labels": coverage_item["records_with_observed_labels"],
                    "records_with_scored_labels": coverage_item["records_with_scored_labels"],
                    "all_observed_records_scored": coverage_item["all_observed_records_scored"],
                    "transfer_mse_ratio": ratio,
                    "coverage": coverage_value,
                })
            ratio_median = float(np.median(ratios)) if ratios else None
            coverage_median = float(np.median(coverage_values)) if coverage_values else None
            ratio_condition = ratio_median is not None and ratio_median <= 1.1
            fraction_condition = bool(total_tested and ratio_at_or_below * 3 >= total_animals * 2)
            coverage_condition = coverage_median is not None and coverage_median >= 0.5
            h3_results.append({
                "scenario": scenario,
                "anesthesia": anesthesia,
                "horizon_seconds": horizon,
                "group": group,
                "model": model,
                "median_transfer_mse_ratio": ratio_median,
                "valid_complete_animals": len(ratios),
                "target_animals": total_animals,
                "animal_ratios_at_or_below_1_1": ratio_at_or_below,
                "ratio_fraction_all_target_animals": float(ratio_at_or_below / total_animals) if total_animals else None,
                "median_coverage_all_observed_group_labels": coverage_median,
                "coverage_defined_animals": len(coverage_values),
                "ratio_median_condition_met": ratio_condition,
                "two_thirds_ratio_condition_met": fraction_condition,
                "coverage_median_condition_met": coverage_condition,
                "meets_frozen_H3_rule": bool(ratio_condition and fraction_condition and coverage_condition),
                "frozen_support_rule": protocol["hypotheses"]["H3_calibrated_transfer"]["support"],
                "animals": animal_results,
                "shared_AR_level_incremental_control_skill": {
                    "median_mse_skill": h1_median,
                    "valid_complete_animals": len(ar_level_skills),
                    "positive_animals": h1_positive,
                    "target_animals": total_animals,
                },
                "interpretation_limit": (
                    "Good shared AR transfer alone is generic calcium-history transfer, "
                    "not evidence that nominal-input dynamics transfer; inspect AR_level "
                    "incremental skill against shared AR."
                ),
            })
    return {"H1_nominal_predictive_information": h1_results,
            "H2_finite_clock_contrast": h2_results,
            "H3_calibrated_transfer": h3_results}


def _actual_counts(cases: list[dict], analysis: dict, manifest: dict) -> dict:
    scenario_record_rows: dict[str, dict[str, set]] = defaultdict(lambda: {"samples": set(), "animals": set()})
    scored_channels = 0
    scored_truth_values = 0
    for case in cases:
        scenario_counts = scenario_record_rows[case["scenario"]]
        scenario_counts["samples"].add(case["sample_id"])
        scenario_counts["animals"].add(case["animal"])
        supported = [item for item in case["channel_status"] if item["scored"]]
        scored_channels += len(supported)
        scored_truth_values += sum(item["valid_test_examples"] for item in supported)
    per_scenario = {
        scenario: {
            "target_records": len(value["samples"]),
            "target_animals": len(value["animals"]),
        }
        for scenario, value in sorted(scenario_record_rows.items())
    }
    channel_fit_count = scored_channels
    shared_predictions = scored_truth_values * len(core.MODELS)
    within_predictions = scored_truth_values * len(core.MODELS)
    return {
        "manifest_record_count": len(manifest["records"]),
        "scenario_target_cohorts": per_scenario,
        "scenario_record_horizon_cases": len(cases),
        "case_group_slots": len(analysis["case_group_coverage"]),
        "scored_case_groups": sum(row["scored"] for row in analysis["case_group_coverage"]),
        "zero_support_case_groups": sum(not row["scored"] for row in analysis["case_group_coverage"]),
        "scored_target_channel_horizon_cases": scored_channels,
        "shared_model_fits": channel_fit_count * len(core.MODELS),
        "within_model_fits": channel_fit_count * len(core.MODELS),
        "saved_scored_truth_values": scored_truth_values,
        "shared_scored_prediction_values": shared_predictions,
        "within_scored_prediction_values": within_predictions,
        "saved_scored_model_test_predictions": shared_predictions + within_predictions,
        "donor_summary_channel_cases": scored_channels,
        "cohort_coverage_cells": len(analysis["cohort_coverage"]),
        "cohort_zero_support_animals_across_cells": sum(
            row["zero_support_animal_count"] for row in analysis["cohort_coverage"]
        ),
        "cohort_no_observed_label_animals_across_cells": sum(
            row["no_observed_label_animal_count"] for row in analysis["cohort_coverage"]
        ),
    }


def _build_cases(
    protocol: dict,
    manifest: dict,
    caches: dict[str, dict],
    output: Path,
) -> list[dict]:
    all_cases = []
    evidence_dir = output / "evidence"
    evidence_dir.mkdir()
    case_number = 0
    for scenario in protocol["scenarios"]:
        scenario_rows = core.scenario_records(manifest, protocol, scenario)
        for row in scenario_rows:
            data = core.load_record(row)
            target_cache = caches[row["sample_id"]]
            if [str(name) for name in data["names"]] != _names(target_cache):
                raise ValueError(f"training cache channel order differs for sample {row['sample_id']}")
            prepared = core.prepared_record(row, data, target_cache, protocol)
            for horizon in protocol["prediction"]["horizons_seconds"]:
                batch = core.examples(row, prepared, int(horizon), "test", protocol)
                arrays, metadata = _case_arrays(
                    row, scenario, int(horizon), data, target_cache,
                    batch, scenario_rows, caches, protocol,
                )
                evidence_path = evidence_dir / f"case{case_number:05d}.npz"
                np.savez_compressed(evidence_path, **arrays)
                metadata["evidence_file"] = evidence_path.relative_to(output).as_posix()
                metadata["evidence_sha256"] = core.sha256(evidence_path)
                all_cases.append(metadata)
                del arrays
                case_number += 1
    return all_cases


def _method_metadata(protocol: dict, manifest: dict) -> dict:
    return {
        "analysis_scope": "independent animal-heldout transfer; no dependency on within_record outputs",
        "data": "real supplied processed Toyoshima calcium; no synthetic or imputed biological data",
        "scenarios": list(protocol["scenarios"]),
        "scenario_definitions": protocol["scenarios"],
        "source_clock_assumption": manifest["clock_assumption"],
        "source_preprocessing_limit": manifest["preprocessing_limit"],
        "frozen_protocol_limits": protocol["limits"],
        "models": list(core.MODELS),
        "groups": {name: ("all observed literal canonical channel labels" if labels is None else list(labels))
                   for name, labels in GROUPS.items()},
        "donor_policy": {
            "eligibility": "scenario-eligible records, same anesthesia, different biological animal, same literal neuron name, valid training moments",
            "minimum_distinct_donor_animals": int(protocol["estimation"]["minimum_distinct_donor_animals"]),
            "weighting": "combine training moments equally across records within each donor animal, then equally across donor animals using analysis_core.combine_moments",
            "heldout_animal_exclusion": "all target-animal recordings are excluded from donor records, including other anesthesia strata",
        },
        "normalization": protocol["normalization"],
        "forecast": protocol["prediction"],
        "split": protocol["split"],
        "estimation": protocol["estimation"],
        "target_within_comparator": "target record's own training-only moments; exact same supported channels and valid test windows as shared fit",
        "score_eligibility": "at least the frozen minimum number of valid test examples per channel for both models; all model comparisons share identical channels and windows",
        "aggregation": protocol["metrics"]["aggregation"],
        "retrospective_preprocessing_limit": (
            "Supplied processed calcium may include global/acausal preprocessing; this is not a strict-online raw-signal claim."
        ),
        "generalization_limit": (
            "Only the observed nominal 25/50mM 30s-switch protocol is represented; no new frequency, amplitude, policy or sensor calibration is validated."
        ),
        "inference_limit": "No p-values or population confidence intervals.",
    }


def run() -> Path:
    protocol, manifest = core.context()
    snapshot_hashes = _snapshot_hashes(manifest)
    caches = core.ensure_training_cache(protocol, manifest)
    if set(caches) != {row["sample_id"] for row in manifest["records"]}:
        raise ValueError("training cache cohort does not match the frozen manifest")
    output = core.new_output("transfer", SOURCE)
    (output / "training_cache_manifest.json").write_bytes(
        (BASE / "training_cache" / "manifest.json").read_bytes()
    )
    cases = _build_cases(protocol, manifest, caches, output)
    analysis = _analyze_saved_arrays(cases, output, protocol)
    actual_counts = _actual_counts(cases, analysis, manifest)
    result = {
        "schema": RESULT_SCHEMA,
        "provenance": core.result_provenance(SOURCE),
        "dataset_snapshot_sha256": snapshot_hashes,
        "method": _method_metadata(protocol, manifest),
        "actual_counts": actual_counts,
        "analysis": analysis,
    }
    core.write_json(output / "evidence_index.json", {
        "schema": EVIDENCE_SCHEMA,
        "cases": cases,
        "source_data_snapshot_sha256": snapshot_hashes,
    })
    core.write_json(output / "results.json", result)
    artifacts = {
        "source_snapshot.py", "analysis_core_snapshot.py", "protocol.json",
        "training_cache_manifest.json", "evidence_index.json", "results.json",
    }
    hashes = {name: core.sha256(output / name) for name in sorted(artifacts)}
    hashes.update({case["evidence_file"]: case["evidence_sha256"] for case in cases})
    core.write_json(output / "artifact_manifest.json", {
        "schema": ARTIFACT_SCHEMA,
        "sha256": hashes,
    })
    return output

def recompute() -> dict:
    output = BASE / "outputs" / "transfer"
    artifact_path = output / "artifact_manifest.json"
    if not artifact_path.is_file():
        raise FileNotFoundError("outputs/transfer artifact manifest is missing")
    artifact_manifest = json.loads(artifact_path.read_text(encoding="utf-8"))
    hashes = artifact_manifest.get("sha256", {})
    required_artifacts = {
        "source_snapshot.py", "analysis_core_snapshot.py", "protocol.json",
        "training_cache_manifest.json", "evidence_index.json", "results.json",
    }
    if artifact_manifest.get("schema") != ARTIFACT_SCHEMA or not required_artifacts.issubset(hashes):
        raise ValueError("transfer artifact hash manifest has an unexpected structure")
    for filename in required_artifacts:
        path = output / filename
        if not path.is_file() or core.sha256(path) != hashes[filename]:
            raise ValueError(f"transfer artifact hash mismatch: {filename}")

    protocol, manifest = core.context()
    snapshot_hashes = _snapshot_hashes(manifest)
    index = json.loads((output / "evidence_index.json").read_text(encoding="utf-8"))
    if index.get("schema") != EVIDENCE_SCHEMA or index.get("source_data_snapshot_sha256") != snapshot_hashes:
        raise ValueError("saved evidence index does not match the frozen data snapshots")
    cases = index.get("cases")
    if not isinstance(cases, list):
        raise ValueError("saved evidence index has no case list")
    evidence_files = set()
    for case_number, case in enumerate(cases):
        expected_file = f"evidence/case{case_number:05d}.npz"
        if case.get("evidence_file") != expected_file:
            raise ValueError("saved evidence index has an unexpected case-file path")
        evidence_hash = case.get("evidence_sha256")
        if not isinstance(evidence_hash, str) or hashes.get(expected_file) != evidence_hash:
            raise ValueError("per-case evidence hash disagrees with the artifact manifest")
        evidence_files.add(expected_file)
    if set(hashes) != required_artifacts | evidence_files:
        raise ValueError("transfer artifact manifest contains missing or unreferenced files")
    for filename in evidence_files:
        path = output / filename
        if not path.is_file() or core.sha256(path) != hashes[filename]:
            raise ValueError(f"transfer artifact hash mismatch: {filename}")

    saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
    if saved.get("schema") != RESULT_SCHEMA or saved.get("dataset_snapshot_sha256") != snapshot_hashes:
        raise ValueError("saved transfer result does not match the frozen data snapshots")
    if core.sha256(output / "source_snapshot.py") != core.sha256(SOURCE):
        raise ValueError("transfer source snapshot differs from the current analysis script")
    if core.sha256(output / "analysis_core_snapshot.py") != core.sha256(Path(core.__file__)):
        raise ValueError("analysis-core snapshot differs from the current shared core")
    if core.sha256(output / "protocol.json") != core.sha256(BASE / "protocol.json"):
        raise ValueError("saved protocol snapshot differs from the frozen protocol")
    training_cache_snapshot = output / "training_cache_manifest.json"
    current_training_cache = BASE / "training_cache" / "manifest.json"
    if current_training_cache.is_file() and core.sha256(current_training_cache) != core.sha256(training_cache_snapshot):
        raise ValueError("current training-cache manifest differs from the saved provenance snapshot")
    current_provenance = {
        "source_sha256": core.sha256(SOURCE),
        "core_sha256": core.sha256(Path(core.__file__)),
        "protocol_sha256": core.sha256(BASE / "protocol.json"),
        "dataset_manifest_sha256": core.sha256(BASE / "dataset" / "manifest.json"),
        "training_cache_manifest_sha256": core.sha256(training_cache_snapshot),
        "numpy": np.__version__,
        "no_synthetic_biological_data": True,
    }
    core.assert_close(saved["provenance"], current_provenance)

    analysis = _analyze_saved_arrays(cases, output, protocol)
    actual_counts = _actual_counts(cases, analysis, manifest)
    core.assert_close(saved["analysis"], analysis)
    core.assert_close(saved["actual_counts"], actual_counts)
    return {
        "status": "recomputed_from_saved_arrays_and_verified",
        "output": str(output),
        "case_count": len(cases),
        "actual_counts": actual_counts,
        "verified_record_summary_cells": len(analysis["record_loss_summary"]["summary_cells"]),
        "verified_coverage_cells": len(analysis["cohort_coverage"]),
        "verified_hypothesis_cells": {
            name: len(rows) for name, rows in analysis["hypotheses"].items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run",), nargs="?", default="run")
    parser.add_argument("--recompute", action="store_true", help="recompute losses and claims from outputs/transfer saved arrays without fitting")
    args = parser.parse_args(argv)
    if args.recompute:
        report = recompute()
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        output = run()
        print(json.dumps({"status": "completed", "output": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

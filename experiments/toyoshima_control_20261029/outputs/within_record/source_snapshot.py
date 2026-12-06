"""Within-record conditional forecasts on the frozen real Toyoshima calcium data.

One set of record/horizon predictions is saved and reused in both frozen
scenarios; scenario differences are cohort membership only. The model inputs
and splits are defined by analysis_core.py and protocol.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import analysis_core as core

BASE = core.BASE
SOURCE = Path(__file__).resolve()
OUTPUT_NAME = "within_record"
EVIDENCE_NAME = "evidence"


def _group_definitions(protocol: dict) -> dict[str, list[str] | None]:
    definitions = protocol["metrics"]["groups"]
    return {
        name: None if name == "all_named" else list(channels)
        for name, channels in definitions.items()
    }


def _group_channel_indices(names: np.ndarray, group: str, definitions: dict) -> list[int]:
    selected = definitions[group]
    if selected is None:
        return list(range(len(names)))
    selected_names = set(selected)
    return [index for index, name in enumerate(names.tolist()) if name in selected_names]


def _make_case_eligibility(
    row: dict,
    evidence: dict[str, np.ndarray],
    scenario_membership: dict[str, bool],
    protocol: dict,
    definitions: dict,
) -> dict:
    names = evidence["names"].astype(str)
    valid = evidence["valid_test_mask"].astype(bool)
    scored = evidence["scored_channel_mask"].astype(bool)
    calibration = evidence["precalibration_valid_mask"].astype(bool)
    training_moment = evidence["training_moment_valid_mask"].astype(bool)
    test_counts = valid.sum(axis=0).astype(np.int64)
    train_counts = evidence["training_valid_counts"].astype(np.int64)
    moment_counts = evidence["training_moment_counts"].astype(np.int64)
    min_test = int(protocol["split"]["minimum_test_examples"])
    min_train = int(protocol["split"]["minimum_train_examples"])

    if not np.array_equal(test_counts, evidence["test_valid_counts"]):
        raise ValueError("saved test-valid counts disagree with the validity mask")
    expected_scored = calibration & training_moment & (test_counts >= min_test)
    if not np.array_equal(scored, expected_scored):
        raise ValueError("saved scored-channel mask disagrees with frozen eligibility")
    if np.any(training_moment & (moment_counts < min_train)):
        raise ValueError("training-moment eligibility is below the frozen minimum")

    missing_calibration = [str(names[i]) for i in np.flatnonzero(~calibration)]
    missing_training = [
        {"channel": str(names[i]), "valid_training_examples": int(train_counts[i]),
         "moment_examples": int(moment_counts[i])}
        for i in np.flatnonzero(~training_moment)
    ]
    too_few_test = [
        {"channel": str(names[i]), "valid_test_examples": int(test_counts[i])}
        for i in np.flatnonzero(test_counts < min_test)
    ]

    groups = {}
    for group in definitions:
        indices = _group_channel_indices(names, group, definitions)
        supported = [str(names[i]) for i in indices if scored[i]]
        unsupported = [str(names[i]) for i in indices if not scored[i]]
        if not indices:
            status = "empty_group"
            coverage = None
        elif not supported:
            status = "zero_supported_channels"
            coverage = 0.0
        elif len(supported) == len(indices):
            status = "all_channels_supported"
            coverage = 1.0
        else:
            status = "partially_supported"
            coverage = float(len(supported) / len(indices))
        groups[group] = {
            "status": status,
            "observed_channel_count": len(indices),
            "supported_channel_count": len(supported),
            "coverage": coverage,
            "supported_channels": supported,
            "unsupported_channels": unsupported,
        }

    return {
        "sample_id": str(row["sample_id"]),
        "animal": str(row["animal"]),
        "anesthesia": int(row["anesthesia"]),
        "horizon_seconds": int(evidence["horizon_seconds"]),
        "realized_horizon_seconds": float(evidence["realized_horizon_seconds"]),
        "scenario_inclusion": scenario_membership,
        "origin_count": int(evidence["origins"].size),
        "channel_counts": {
            "canonical_channels": int(len(names)),
            "precalibrated_channels": int(calibration.sum()),
            "valid_training_moment_channels": int(training_moment.sum()),
            "channels_with_minimum_test_examples": int((test_counts >= min_test).sum()),
            "scored_channels": int(scored.sum()),
        },
        "channels_lacking_precalibration": missing_calibration,
        "channels_lacking_valid_training_moment": missing_training,
        "channels_below_minimum_test_examples": too_few_test,
        "groups": groups,
    }


def _fit_record_horizon(
    row: dict,
    data: dict[str, np.ndarray],
    cache: dict[str, np.ndarray],
    horizon: int,
    protocol: dict,
) -> dict[str, np.ndarray]:
    names = data["names"].astype(str)
    prepared = core.prepared_record(row, data, cache, protocol)
    train = core.examples(row, prepared, horizon, "train", protocol)
    test = core.examples(row, prepared, horizon, "test", protocol)
    channel_count = len(names)
    window_count = int(test["origins"].size)
    model_count = len(core.MODELS)

    valid_test = np.zeros((window_count, channel_count), dtype=bool)
    training_counts = np.zeros(channel_count, dtype=np.int64)
    test_counts = np.zeros(channel_count, dtype=np.int64)
    moment_counts = np.zeros(channel_count, dtype=np.int64)
    calibration_valid = (
        np.isfinite(cache["calibration_mean"])
        & np.isfinite(cache["calibration_scale"])
        & (cache["calibration_scale"] > protocol["normalization"]["minimum_std"])
    )
    moment_valid = np.zeros(channel_count, dtype=bool)
    moments: list[dict | None] = [None] * channel_count

    for channel in range(channel_count):
        _, _, train_valid = core.channel_examples(train, channel)
        _, _, test_valid = core.channel_examples(test, channel)
        training_counts[channel] = int(train_valid.sum())
        test_counts[channel] = int(test_valid.sum())
        valid_test[:, channel] = test_valid
        stats = core.moment(cache, channel, horizon)
        if stats is None:
            continue
        moment_counts[channel] = int(stats["count"])
        if stats["count"] != training_counts[channel]:
            raise ValueError("cached training moment count disagrees with training examples")
        arrays = (stats["mean_x"], stats["cov_x"], stats["cov_xy"])
        moment_valid[channel] = (
            stats["count"] >= protocol["split"]["minimum_train_examples"]
            and np.isfinite(stats["mean_y"])
            and all(np.isfinite(array).all() for array in arrays)
        )
        if moment_valid[channel]:
            moments[channel] = stats

    minimum_test = int(protocol["split"]["minimum_test_examples"])
    scored = calibration_valid & moment_valid & (test_counts >= minimum_test)
    predictions = np.full((window_count, channel_count, model_count), np.nan, dtype=np.float64)
    coefficients = np.full((channel_count, model_count, 23), np.nan, dtype=np.float64)
    intercepts = np.full((channel_count, model_count), np.nan, dtype=np.float64)

    for channel in np.flatnonzero(scored):
        features, _, test_valid = core.channel_examples(test, int(channel))
        stats = moments[int(channel)]
        if stats is None:
            raise ValueError("scored channel has no valid training moment")
        for model_index, model in enumerate(core.MODELS):
            fit = core.fit_ridge(stats, model, protocol)
            coefficients[channel, model_index] = fit["coefficient"]
            intercepts[channel, model_index] = fit["intercept"]
            predictions[test_valid, channel, model_index] = core.predict(fit, features[test_valid])

    split = core.split_bounds(row, protocol)
    source_ids = np.where(scored, str(row["sample_id"]), "")
    source_animals = np.where(scored, str(row["animal"]), "")
    return {
        "sample_id": np.asarray(str(row["sample_id"])),
        "animal": np.asarray(str(row["animal"])),
        "anesthesia": np.asarray(int(row["anesthesia"]), dtype=np.int64),
        "horizon_seconds": np.asarray(int(horizon), dtype=np.int64),
        "realized_horizon_seconds": np.asarray(float(test["realized_horizon_seconds"])),
        "frame_offset": np.asarray(int(max(1, int(np.rint(horizon * row["fps"])))), dtype=np.int64),
        "fps": np.asarray(float(row["fps"])),
        "names": names,
        "model_names": np.asarray(core.MODELS),
        "origins": test["origins"],
        "targets": test["targets"],
        "truth": test["truth"],
        "valid_test_mask": valid_test,
        "scored_channel_mask": scored,
        "precalibration_valid_mask": calibration_valid,
        "training_moment_valid_mask": moment_valid,
        "training_valid_counts": training_counts,
        "training_moment_counts": moment_counts,
        "test_valid_counts": test_counts,
        "predictions": predictions,
        "coefficients": coefficients,
        "intercepts": intercepts,
        "fit_channel_mask": scored.copy(),
        "training_source_sample_ids": source_ids,
        "training_source_animal_ids": source_animals,
        "train_partition": np.asarray(split["train"], dtype=np.int64),
        "test_partition": np.asarray(split["test"], dtype=np.int64),
    }


def _read_evidence(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _record_group_losses(
    evidence: dict[str, np.ndarray],
    protocol: dict,
    definitions: dict,
) -> dict[str, dict[str, dict[str, float]]]:
    names = evidence["names"].astype(str)
    truth = evidence["truth"]
    predictions = evidence["predictions"]
    valid = evidence["valid_test_mask"].astype(bool)
    scored = evidence["scored_channel_mask"].astype(bool)
    models = evidence["model_names"].astype(str).tolist()
    minimum_test = int(protocol["split"]["minimum_test_examples"])
    channel_losses: dict[int, dict[str, dict[str, float]]] = {}

    for channel in np.flatnonzero(scored):
        mask = valid[:, channel]
        if int(mask.sum()) < minimum_test:
            raise ValueError("scored channel has fewer than the frozen test examples")
        target = truth[mask, channel]
        if not np.isfinite(target).all():
            raise ValueError("scored channel has nonfinite heldout truth")
        channel_losses[int(channel)] = {}
        for model_index, model in enumerate(models):
            predicted = predictions[mask, channel, model_index]
            if not np.isfinite(predicted).all():
                raise ValueError("scored channel has unavailable model predictions")
            channel_losses[int(channel)][model] = core.losses(target, predicted)

    group_losses = {}
    for group in definitions:
        indices = [index for index in _group_channel_indices(names, group, definitions)
                   if index in channel_losses]
        if not indices:
            continue
        group_losses[group] = {
            model: {
                metric: float(np.mean([channel_losses[index][model][metric] for index in indices]))
                for metric in ("mse", "mae")
            }
            for model in models
        }
    return group_losses


def _record_rows(
    evidence: dict[str, np.ndarray],
    scenario: str,
    group_losses: dict[str, dict[str, dict[str, float]]],
    definitions: dict,
) -> list[dict]:
    names = evidence["names"].astype(str)
    scored = evidence["scored_channel_mask"].astype(bool)
    models = evidence["model_names"].astype(str).tolist()
    rows = []
    for group, metrics in group_losses.items():
        denominator = len(_group_channel_indices(names, group, definitions))
        supported = sum(
            bool(scored[index]) for index in _group_channel_indices(names, group, definitions)
        )
        if denominator <= 0 or supported <= 0:
            raise ValueError("record row has no observed supported channels")
        coverage = float(supported / denominator)
        ar_mse = metrics["AR"]["mse"]
        ar_mae = metrics["AR"]["mae"]
        for model in models:
            rows.append({
                "scenario": scenario,
                "anesthesia": int(evidence["anesthesia"]),
                "horizon_seconds": int(evidence["horizon_seconds"]),
                "group": group,
                "model": model,
                "sample_id": str(evidence["sample_id"]),
                "animal": str(evidence["animal"]),
                "mse": float(metrics[model]["mse"]),
                "mae": float(metrics[model]["mae"]),
                "ar_mse": float(ar_mse),
                "ar_mae": float(ar_mae),
                "coverage": coverage,
            })
    return rows


def _animal_metric(values: list[float | None], expected_animals: int, threshold: float) -> dict:
    estimable = [float(value) for value in values if value is not None]
    positive = sum(value > 0.0 for value in estimable)
    positive_fraction = float(positive / expected_animals) if expected_animals else None
    median = float(np.median(estimable)) if estimable else None
    if not expected_animals or not estimable:
        status = "not_estimable"
    elif median is not None and median > threshold and positive_fraction is not None and positive_fraction >= (2.0 / 3.0):
        status = "supported"
    else:
        status = "not_supported"
    return {
        "expected_animals": int(expected_animals),
        "estimable_animals": int(len(estimable)),
        "not_estimable_animals": int(expected_animals - len(estimable)),
        "median": median,
        "mean": float(np.mean(estimable)) if estimable else None,
        "min": min(estimable) if estimable else None,
        "max": max(estimable) if estimable else None,
        "positive_animals": int(positive),
        "positive_fraction_of_expected": positive_fraction,
        "median_threshold": float(threshold),
        "required_positive_fraction": 2.0 / 3.0,
        "support_status": status,
    }


def _hypotheses(
    animal_rows: list[dict],
    manifest: dict,
    protocol: dict,
    definitions: dict,
) -> list[dict]:
    primary_horizon = int(protocol["prediction"]["primary_horizon_seconds"])
    threshold = 0.05
    by_animal = {
        (row["scenario"], row["anesthesia"], row["horizon_seconds"], row["group"], row["model"], row["animal"]): row
        for row in animal_rows
    }
    summaries = []
    for scenario in protocol["scenarios"]:
        included = core.scenario_records(manifest, protocol, scenario)
        for anesthesia in sorted({int(row["anesthesia"]) for row in manifest["records"]}):
            expected_records = [row for row in included if int(row["anesthesia"]) == anesthesia]
            animals = sorted({str(row["animal"]) for row in expected_records})
            for group in definitions:
                h1_values = []
                h2_values = []
                h1_animals = []
                h2_animals = []
                for animal in animals:
                    ar = by_animal.get((scenario, anesthesia, primary_horizon, group, "AR", animal))
                    level = by_animal.get((scenario, anesthesia, primary_horizon, group, "AR_level", animal))
                    clock = by_animal.get((scenario, anesthesia, primary_horizon, group, "AR_clock", animal))
                    ar_loss = ar["mse"] if ar is not None else None
                    level_loss = level["mse"] if level is not None else None
                    clock_loss = clock["mse"] if clock is not None else None
                    if ar_loss is None or level_loss is None or ar_loss <= 1e-12:
                        h1 = None
                        h1_status = "undefined_missing_group_loss" if ar_loss is None or level_loss is None else "undefined_ar_mse"
                    else:
                        h1 = float(1.0 - level_loss / ar_loss)
                        h1_status = "estimable"
                    if ar_loss is None or level_loss is None or clock_loss is None or ar_loss <= 1e-12:
                        h2 = None
                        if ar_loss is None or level_loss is None or clock_loss is None:
                            h2_status = "undefined_missing_group_loss"
                        else:
                            h2_status = "undefined_ar_mse"
                    else:
                        h2 = float((clock_loss - level_loss) / ar_loss)
                        h2_status = "estimable"
                    h1_values.append(h1)
                    h2_values.append(h2)
                    h1_animals.append({
                        "animal": animal,
                        "value": h1,
                        "status": h1_status,
                        "ar_mse": ar_loss,
                        "level_mse": level_loss,
                    })
                    h2_animals.append({
                        "animal": animal,
                        "value": h2,
                        "status": h2_status,
                        "ar_mse": ar_loss,
                        "level_mse": level_loss,
                        "clock_mse": clock_loss,
                    })
                h1_summary = _animal_metric(h1_values, len(animals), threshold)
                h2_summary = _animal_metric(h2_values, len(animals), threshold)
                summaries.append({
                    "scenario": scenario,
                    "anesthesia": anesthesia,
                    "group": group,
                    "horizon_seconds": primary_horizon,
                    "H1_nominal_control_skill": {
                        "formula": "1 - animal_mean_MSE_AR_level / animal_mean_MSE_AR",
                        **h1_summary,
                        "animals": h1_animals,
                    },
                    "H2_finite_clock_contrast": {
                        "formula": "(animal_mean_MSE_AR_clock - animal_mean_MSE_AR_level) / animal_mean_MSE_AR",
                        **h2_summary,
                        "animals": h2_animals,
                    },
                })
    return summaries


def _cohort_counts(manifest: dict, protocol: dict, evidence_entries: list[dict],
                   eligibility_cases: list[dict], record_rows: list[dict]) -> dict:
    scenario_cohorts = {}
    for scenario in protocol["scenarios"]:
        rows = core.scenario_records(manifest, protocol, scenario)
        scenario_cohorts[scenario] = {
            "records": len(rows),
            "animals_by_anesthesia": {
                str(anesthesia): len({str(row["animal"]) for row in rows if int(row["anesthesia"]) == anesthesia})
                for anesthesia in sorted({int(row["anesthesia"]) for row in manifest["records"]})
            },
        }
    return {
        "records_in_manifest": int(len(manifest["records"])),
        "distinct_animals_in_manifest": int(len({str(row["animal"]) for row in manifest["records"]})),
        "unique_record_horizon_evidence_files": int(len(evidence_entries)),
        "scenario_cohorts": scenario_cohorts,
        "scored_record_channel_horizons": int(sum(case["channel_counts"]["scored_channels"] for case in eligibility_cases)),
        "fitted_record_channel_models": int(sum(case["channel_counts"]["scored_channels"] for case in eligibility_cases) * len(core.MODELS)),
        "record_rows": int(len(record_rows)),
    }


def _make_result(
    protocol: dict,
    manifest: dict,
    source_provenance: dict,
    output_hashes: dict,
    evidence_entries: list[dict],
    eligibility_cases: list[dict],
    record_rows: list[dict],
) -> dict:
    summary = core.summarize_records(record_rows)
    return {
        "schema": "toyoshima_within_record_results_v1",
        "analysis_intent": protocol["intent"],
        "limits": protocol["limits"],
        "source_provenance": source_provenance,
        "output_hashes": output_hashes,
        "counts": _cohort_counts(manifest, protocol, evidence_entries, eligibility_cases, record_rows),
        "record_rows": summary["record_rows"],
        "animal_rows": summary["animal_rows"],
        "summary_cells": summary["summary_cells"],
        "primary_hypotheses": _hypotheses(summary["animal_rows"], manifest, protocol, _group_definitions(protocol)),
    }


def _save_evidence(path: Path, evidence: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **evidence)


def _run() -> dict:
    protocol, manifest = core.context()
    cache_by_sample = core.ensure_training_cache(protocol, manifest)
    scenarios = list(protocol["scenarios"])
    scenario_sample_ids = {
        scenario: {str(row["sample_id"]) for row in core.scenario_records(manifest, protocol, scenario)}
        for scenario in scenarios
    }
    definitions = _group_definitions(protocol)
    horizons = [int(value) for value in protocol["prediction"]["horizons_seconds"]]
    output = core.new_output(OUTPUT_NAME, SOURCE)
    evidence_dir = output / EVIDENCE_NAME
    evidence_dir.mkdir()

    entries = []
    eligibility_cases = []
    record_rows = []
    for row in manifest["records"]:
        sample_id = str(row["sample_id"])
        data = core.load_record(row)
        cache = cache_by_sample[sample_id]
        for horizon in horizons:
            evidence = _fit_record_horizon(row, data, cache, horizon, protocol)
            filename = f"record_{sample_id}_h{horizon}.npz"
            evidence_path = evidence_dir / filename
            _save_evidence(evidence_path, evidence)
            entry = {
                "sample_id": sample_id,
                "horizon_seconds": horizon,
                "file": f"{EVIDENCE_NAME}/{filename}",
                "sha256": core.sha256(evidence_path),
            }
            entries.append(entry)

            saved = _read_evidence(evidence_path)
            membership = {scenario: sample_id in scenario_sample_ids[scenario] for scenario in scenarios}
            eligibility_cases.append(_make_case_eligibility(row, saved, membership, protocol, definitions))
            group_losses = _record_group_losses(saved, protocol, definitions)
            for scenario, included in membership.items():
                if included:
                    record_rows.extend(_record_rows(saved, scenario, group_losses, definitions))

    evidence_manifest = {
        "schema": "toyoshima_within_record_evidence_v1",
        "records": entries,
    }
    core.write_json(output / "evidence_manifest.json", evidence_manifest)
    eligibility_document = {
        "schema": "toyoshima_within_record_eligibility_v1",
        "thresholds": {
            "minimum_training_examples": int(protocol["split"]["minimum_train_examples"]),
            "minimum_test_examples": int(protocol["split"]["minimum_test_examples"]),
            "minimum_prefix_frames": int(protocol["normalization"]["minimum_prefix_frames"]),
            "minimum_prefix_std": float(protocol["normalization"]["minimum_std"]),
        },
        "cases": eligibility_cases,
    }
    core.write_json(output / "eligibility.json", eligibility_document)
    output_hashes = {
        filename: core.sha256(output / filename)
        for filename in (
            "source_snapshot.py", "analysis_core_snapshot.py", "protocol.json",
            "evidence_manifest.json", "eligibility.json",
        )
    }
    source_provenance = core.result_provenance(SOURCE)
    result = _make_result(
        protocol, manifest, source_provenance, output_hashes, entries, eligibility_cases, record_rows
    )
    core.write_json(output / "result.json", result)
    return {
        "output": str(output),
        "counts": result["counts"],
        "primary_hypothesis_cells": len(result["primary_hypotheses"]),
        "source_sha256": source_provenance["source_sha256"],
    }


def _validate_evidence(evidence: dict[str, np.ndarray], row: dict, horizon: int) -> None:
    if str(evidence["sample_id"]) != str(row["sample_id"]):
        raise ValueError("evidence sample id disagrees with manifest")
    if str(evidence["animal"]) != str(row["animal"]):
        raise ValueError("evidence animal id disagrees with manifest")
    if int(evidence["anesthesia"]) != int(row["anesthesia"]):
        raise ValueError("evidence anesthesia disagrees with manifest")
    if int(evidence["horizon_seconds"]) != int(horizon):
        raise ValueError("evidence horizon disagrees with protocol")
    if evidence["model_names"].astype(str).tolist() != list(core.MODELS):
        raise ValueError("evidence model order disagrees with frozen model order")
    if len(set(evidence["names"].astype(str).tolist())) != len(evidence["names"]):
        raise ValueError("evidence canonical channel names are not unique")
    if not np.array_equal(evidence["fit_channel_mask"], evidence["scored_channel_mask"]):
        raise ValueError("fit and scored channel masks differ")
    channel_count = len(evidence["names"])
    window_count = len(evidence["origins"])
    offset = int(evidence["frame_offset"])
    test_bounds = evidence["test_partition"]
    if test_bounds.shape != (2,):
        raise ValueError("evidence test partition is malformed")
    if evidence["origins"].shape != (window_count,) or evidence["targets"].shape != (window_count,):
        raise ValueError("evidence origin/target dimensions disagree")
    if not np.array_equal(evidence["targets"], evidence["origins"] + offset):
        raise ValueError("evidence targets disagree with the declared horizon")
    if window_count and (
        np.any(evidence["origins"] < test_bounds[0]) or np.any(evidence["targets"] >= test_bounds[1])
    ):
        raise ValueError("evidence forecast crosses the heldout partition")
    if evidence["truth"].shape != (window_count, channel_count):
        raise ValueError("evidence truth dimensions disagree")
    if evidence["valid_test_mask"].shape != (window_count, channel_count):
        raise ValueError("evidence validity-mask dimensions disagree")
    if evidence["predictions"].shape != (window_count, channel_count, len(core.MODELS)):
        raise ValueError("evidence prediction dimensions disagree")
    if evidence["coefficients"].shape != (channel_count, len(core.MODELS), 23):
        raise ValueError("evidence coefficient dimensions disagree")
    if evidence["intercepts"].shape != (channel_count, len(core.MODELS)):
        raise ValueError("evidence intercept dimensions disagree")
    scored = evidence["scored_channel_mask"].astype(bool)
    valid = evidence["valid_test_mask"].astype(bool)
    expected_prediction_mask = np.broadcast_to(valid[:, :, None] & scored[None, :, None], evidence["predictions"].shape)
    if not np.array_equal(np.isfinite(evidence["predictions"]), expected_prediction_mask):
        raise ValueError("saved predictions do not match the paired/scored masks")
    expected_sources = np.where(scored, str(row["sample_id"]), "")
    expected_animals = np.where(scored, str(row["animal"]), "")
    if not np.array_equal(evidence["training_source_sample_ids"].astype(str), expected_sources):
        raise ValueError("training source sample ids disagree with the within-record fit")
    if not np.array_equal(evidence["training_source_animal_ids"].astype(str), expected_animals):
        raise ValueError("training source animal ids disagree with the within-record fit")
    for channel in range(channel_count):
        mask = valid[:, channel]
        if scored[channel]:
            if not np.isfinite(evidence["truth"][mask, channel]).all():
                raise ValueError("scored evidence has nonfinite target truth")
            if not np.isfinite(evidence["predictions"][mask, channel, :]).all():
                raise ValueError("scored evidence has nonfinite model predictions")
            if not np.isfinite(evidence["coefficients"][channel]).all() or not np.isfinite(evidence["intercepts"][channel]).all():
                raise ValueError("scored evidence has nonfinite fitted coefficients")
        elif np.isfinite(evidence["predictions"][:, channel, :]).any():
            raise ValueError("unscored channel has unmasked predictions")


def _recompute() -> dict:
    protocol, manifest = core.context()
    output = BASE / "outputs" / OUTPUT_NAME
    result_path = output / "result.json"
    evidence_manifest_path = output / "evidence_manifest.json"
    eligibility_path = output / "eligibility.json"
    saved_result = json.loads(result_path.read_text(encoding="utf-8"))
    saved_manifest = json.loads(evidence_manifest_path.read_text(encoding="utf-8"))
    saved_eligibility = json.loads(eligibility_path.read_text(encoding="utf-8"))
    if saved_result.get("schema") != "toyoshima_within_record_results_v1":
        raise ValueError("unrecognized within-record result schema")
    if saved_manifest.get("schema") != "toyoshima_within_record_evidence_v1":
        raise ValueError("unrecognized within-record evidence schema")
    if saved_eligibility.get("schema") != "toyoshima_within_record_eligibility_v1":
        raise ValueError("unrecognized within-record eligibility schema")

    source_provenance = saved_result["source_provenance"]
    current_hashes = {
        "source_sha256": core.sha256(SOURCE),
        "core_sha256": core.sha256(Path(core.__file__).resolve()),
        "protocol_sha256": core.sha256(BASE / "protocol.json"),
        "dataset_manifest_sha256": core.sha256(BASE / "dataset/manifest.json"),
    }
    for key, digest in current_hashes.items():
        if source_provenance.get(key) != digest:
            raise ValueError(f"current {key} differs from the saved run")
    output_hashes = saved_result["output_hashes"]
    expected_output_files = {
        "source_snapshot.py", "analysis_core_snapshot.py", "protocol.json",
        "evidence_manifest.json", "eligibility.json",
    }
    if set(output_hashes) != expected_output_files:
        raise ValueError("saved output-hash inventory differs")
    for filename, digest in output_hashes.items():
        if core.sha256(output / filename) != digest:
            raise ValueError(f"output artifact hash differs: {filename}")
    if output_hashes["source_snapshot.py"] != source_provenance["source_sha256"]:
        raise ValueError("source snapshot hash disagrees with run provenance")
    if output_hashes["analysis_core_snapshot.py"] != source_provenance["core_sha256"]:
        raise ValueError("core snapshot hash disagrees with run provenance")
    if output_hashes["protocol.json"] != source_provenance["protocol_sha256"]:
        raise ValueError("protocol snapshot hash disagrees with run provenance")

    horizons = [int(value) for value in protocol["prediction"]["horizons_seconds"]]
    rows_by_sample = {str(row["sample_id"]): row for row in manifest["records"]}
    expected_keys = {(sample_id, horizon) for sample_id in rows_by_sample for horizon in horizons}
    entries = saved_manifest["records"]
    entry_keys = [(str(entry["sample_id"]), int(entry["horizon_seconds"])) for entry in entries]
    if len(entry_keys) != len(set(entry_keys)) or set(entry_keys) != expected_keys:
        raise ValueError("saved evidence coverage differs from all frozen records/horizons")

    definitions = _group_definitions(protocol)
    scenarios = list(protocol["scenarios"])
    scenario_sample_ids = {
        scenario: {str(row["sample_id"]) for row in core.scenario_records(manifest, protocol, scenario)}
        for scenario in scenarios
    }
    entries = sorted(entries, key=lambda entry: (int(entry["sample_id"]), int(entry["horizon_seconds"])))
    record_rows = []
    eligibility_cases = []
    for entry in entries:
        evidence_path = output / entry["file"]
        if core.sha256(evidence_path) != entry["sha256"]:
            raise ValueError(f"evidence artifact hash differs: {entry['file']}")
        evidence = _read_evidence(evidence_path)
        sample_id = str(entry["sample_id"])
        row = rows_by_sample[sample_id]
        horizon = int(entry["horizon_seconds"])
        _validate_evidence(evidence, row, horizon)
        membership = {scenario: sample_id in scenario_sample_ids[scenario] for scenario in scenarios}
        eligibility_cases.append(_make_case_eligibility(row, evidence, membership, protocol, definitions))
        group_losses = _record_group_losses(evidence, protocol, definitions)
        for scenario, included in membership.items():
            if included:
                record_rows.extend(_record_rows(evidence, scenario, group_losses, definitions))

    recomputed_eligibility = {
        "schema": "toyoshima_within_record_eligibility_v1",
        "thresholds": {
            "minimum_training_examples": int(protocol["split"]["minimum_train_examples"]),
            "minimum_test_examples": int(protocol["split"]["minimum_test_examples"]),
            "minimum_prefix_frames": int(protocol["normalization"]["minimum_prefix_frames"]),
            "minimum_prefix_std": float(protocol["normalization"]["minimum_std"]),
        },
        "cases": eligibility_cases,
    }
    core.assert_close(saved_eligibility, recomputed_eligibility)
    counts = _cohort_counts(manifest, protocol, entries, eligibility_cases, record_rows)
    summary = core.summarize_records(record_rows)
    hypotheses = _hypotheses(summary["animal_rows"], manifest, protocol, definitions)
    for key, actual in (
        ("counts", counts),
        ("record_rows", summary["record_rows"]),
        ("animal_rows", summary["animal_rows"]),
        ("summary_cells", summary["summary_cells"]),
        ("primary_hypotheses", hypotheses),
    ):
        core.assert_close(saved_result[key], actual)
    return {
        "output": str(output),
        "recomputed": True,
        "evidence_files_verified": len(entries),
        "record_rows_recomputed": len(record_rows),
        "hypothesis_cells_recomputed": len(hypotheses),
        "hashes_verified": len(output_hashes) + len(entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="recalculate evidence metrics and aggregation without fitting")
    arguments = parser.parse_args()
    summary: dict[str, Any] = _recompute() if arguments.recompute else _run()
    print(json.dumps(summary, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

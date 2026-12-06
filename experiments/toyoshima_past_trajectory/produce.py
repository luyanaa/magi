#!/usr/bin/env python3
"""Produce smoke/full exploratory prediction results only after explicit parent GO."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

_THREAD_CAPS = ("PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def _require_thread_caps() -> None:
    missing = [name for name in _THREAD_CAPS if os.environ.get(name) != "1"]
    if missing:
        raise RuntimeError("start this process with all required thread caps set to 1: "
                           + ", ".join(missing))


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL_REL = "experiments/toyoshima_past_trajectory/protocol.json"
SCHEMA_REL = "experiments/toyoshima_past_trajectory/result_schema.json"
SOURCE_REL = "experiments/toyoshima_observable_state/source_manifest.json"
CONTRACT_REL = "experiments/toyoshima_observable_state/data_contract/contract.json"
PLAN_REL = "experiments/toyoshima_state_recency_design/window_plan.json"
RECEIPT_REL = "experiments/toyoshima_past_trajectory/pre_score_source_hash_receipt.json"
PRIOR_REL = "experiments/toyoshima_observable_state/results.json"
PRODUCER_REL = "experiments/toyoshima_past_trajectory/produce.py"
CARD_REL = "experiments/toyoshima_past_trajectory/CARD.md"
CORE_REL = "experiments/toyoshima_past_trajectory/pure_core.py"
TEST_REL = "experiments/toyoshima_past_trajectory/test_pure_core.py"
RECEIPT_PRODUCER_REL = "experiments/toyoshima_past_trajectory/prepare_source_hash_receipt.py"


def repo_path(value: str) -> Path:
    return (ROOT / value).resolve()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str, description: str) -> str:
    observed = sha256(path)
    if observed != expected:
        raise ValueError(f"{description} hash differs from pre-score receipt: {observed} != {expected}")
    return observed


def load_inputs() -> dict[str, Any]:
    from pure_core import split_calibration_frames

    protocol_path = repo_path(PROTOCOL_REL)
    schema_path = repo_path(SCHEMA_REL)
    source_path = repo_path(SOURCE_REL)
    contract_path = repo_path(CONTRACT_REL)
    plan_path = repo_path(PLAN_REL)
    receipt_path = repo_path(RECEIPT_REL)
    prior_path = repo_path(PRIOR_REL)
    protocol = read_json(protocol_path)
    source = read_json(source_path)
    receipt = read_json(receipt_path)
    if receipt.get("schema") != "toyoshima_past_trajectory_pre_score_source_hash_receipt_v1":
        raise ValueError("pre-score source identity receipt schema mismatch")
    if receipt.get("status") != "PRE_FEATURE_STATS_SOURCE_IDENTITY_VERIFIED_NO_Y_VALUE_READ":
        raise ValueError("pre-score receipt is not a no-Y-value-read identity receipt")
    source_records = source["records"]
    primary20 = tuple(str(row["sample_id"]) for row in source_records)
    if primary20 != tuple(protocol["scope"]["record_ids"]) or len(primary20) != 20:
        raise ValueError("source manifest does not bind the fixed primary20 order")
    if receipt.get("record_ids") != list(primary20):
        raise ValueError("pre-score receipt record order differs from source manifest")
    bound_files = receipt.get("bound_files", {})
    expected_static = {
        PROTOCOL_REL: protocol_path,
        SCHEMA_REL: schema_path,
        SOURCE_REL: source_path,
        source["signal_contract"]["path"]: contract_path,
        source["frozen_geometry"]["path"]: plan_path,
        source["active_profile"]["path"]: repo_path(source["active_profile"]["path"]),
        source["record_manifest"]["path"]: repo_path(source["record_manifest"]["path"]),
        PRIOR_REL: prior_path,
        PRODUCER_REL: repo_path(PRODUCER_REL),
        CARD_REL: repo_path(CARD_REL),
        CORE_REL: repo_path(CORE_REL),
        TEST_REL: repo_path(TEST_REL),
        RECEIPT_PRODUCER_REL: repo_path(RECEIPT_PRODUCER_REL),
    }
    for relative, path in expected_static.items():
        expected = bound_files.get(relative)
        if not isinstance(expected, str):
            raise ValueError(f"pre-score receipt missing bound file: {relative}")
        verify_hash(path, expected, relative)
    for source_key, hash_key in (("signal_contract", "signal_contract"),
                                 ("frozen_geometry", "frozen_geometry"),
                                 ("active_profile", "active_profile"),
                                 ("record_manifest", "record_manifest")):
        ref = source[source_key]
        if bound_files[ref["path"]] != ref["sha256"]:
            raise ValueError(f"source manifest identity changed for {source_key}")

    profile_path = repo_path(source["active_profile"]["path"])
    profile = read_json(profile_path)
    resolved_root = (profile_path.parent / profile["root"]).resolve()
    expected_root = repo_path(source["active_profile"]["resolved_repo_relative_root"])
    if resolved_root != expected_root:
        raise ValueError("configured profile root no longer matches source manifest")
    record_manifest_path = repo_path(source["record_manifest"]["path"])
    with record_manifest_path.open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_by_id = {str(row["sample_id"]): row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError("record manifest contains duplicate sample_id values")

    hash_rows = receipt.get("source_record_hashes", [])
    if [str(row.get("sample_id")) for row in hash_rows] != list(primary20):
        raise ValueError("pre-score receipt does not contain all primary20 source hashes")
    source_hash_by_id = {str(row["sample_id"]): row for row in hash_rows}
    processed = source["processed_signal_contract"]
    for item in source_records:
        record_id = str(item["sample_id"])
        if record_id not in manifest_by_id:
            raise ValueError(f"record manifest is missing primary20 record {record_id}")
        bound = source_hash_by_id[record_id]
        signal_path = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels_path = processed["labels_path_template"].replace("{sample_id}", record_id)
        if (bound.get("signal_path") != signal_path or bound.get("labels_path") != labels_path
                or bound.get("signal_sha256") != item["signal_sha256"]
                or bound.get("labels_sha256") != item["labels_sha256"]):
            raise ValueError(f"pre-score source hashes do not bind manifest record {record_id}")
        verify_hash(repo_path(signal_path), bound["signal_sha256"], f"signal {record_id}")
        verify_hash(repo_path(labels_path), bound["labels_sha256"], f"literal labels {record_id}")

    metadata, windows = record_metadata(
        primary20, manifest_by_id, read_json(plan_path), split_calibration_frames
    )
    expected_by_unit: dict[tuple[str, int], list[str]] = {}
    for record_id in primary20:
        key = (metadata[record_id]["animal"], metadata[record_id]["anesthesia"])
        expected_by_unit.setdefault(key, []).append(record_id)
    for key in expected_by_unit:
        expected_by_unit[key].sort(key=int)
    actual_denominators = {
        f"AN{an}": len({animal for animal, stratum in expected_by_unit if stratum == an})
        for an in (0, 1)
    }
    if actual_denominators != protocol["scope"]["fixed_animal_an_denominators"]:
        raise ValueError("fixed animal×AN denominators differ from protocol")
    for record_id in primary20:
        metadata_an = metadata[record_id]["anesthesia"]
        if metadata_an not in (0, 1):
            raise ValueError(f"unexpected anesthesia stratum for record {record_id}")
    return {
        "protocol": protocol,
        "source": source,
        "primary20": primary20,
        "receipt": receipt,
        "metadata": metadata,
        "windows": windows,
        "expected_by_unit": expected_by_unit,
        "manifest_by_id": manifest_by_id,
        "provenance": {
            "protocol_path": PROTOCOL_REL,
            "protocol_sha256": sha256(protocol_path),
            "result_schema_path": SCHEMA_REL,
            "result_schema_sha256": sha256(schema_path),
            "source_manifest_path": SOURCE_REL,
            "source_manifest_sha256": sha256(source_path),
            "data_contract_path": CONTRACT_REL,
            "data_contract_sha256": sha256(contract_path),
            "window_plan_path": PLAN_REL,
            "window_plan_sha256": sha256(plan_path),
            "profile_path": source["active_profile"]["path"],
            "profile_sha256": sha256(profile_path),
            "record_manifest_path": source["record_manifest"]["path"],
            "record_manifest_sha256": sha256(record_manifest_path),
            "pre_score_source_hash_receipt_path": RECEIPT_REL,
            "pre_score_source_hash_receipt_sha256": sha256(receipt_path),
            "prior_results_path": PRIOR_REL,
            "prior_results_sha256": sha256(prior_path),
            "source_record_hashes": hash_rows,
        },
        "prior_results": read_json(prior_path),
    }


def record_metadata(primary20: tuple[str, ...], manifest_by_id: dict[str, dict[str, str]],
                    plan: dict[str, Any], split_calibration_frames: Any
                    ) -> tuple[dict[str, dict[str, Any]],
                               dict[str, dict[int, dict[str, list[int]]]]]:
    from pure_core import LAG_CYCLES

    plan_by_id = {str(row["sample_id"]): row for row in plan["records"]}
    metadata: dict[str, dict[str, Any]] = {}
    windows: dict[str, dict[int, dict[str, list[int]]]] = {}
    for record_id in primary20:
        if record_id not in manifest_by_id or record_id not in plan_by_id:
            raise ValueError(f"primary20 record missing from manifest/window plan: {record_id}")
        manifest_row = manifest_by_id[record_id]
        plan_row = plan_by_id[record_id]
        animal = str(int(manifest_row["animal"]))
        anesthesia = int(manifest_row["anesthesia"])
        if animal != str(plan_row["animal"]) or anesthesia != int(plan_row["anesthesia"]):
            raise ValueError(f"record animal/AN mismatch between manifest and plan: {record_id}")
        metadata[record_id] = {"animal": animal, "anesthesia": anesthesia}
        by_lag: dict[int, dict[str, list[int]]] = {}
        for lag_cycles in LAG_CYCLES:
            matches = [cell for cell in plan_row["cells"]
                       if cell["anchor_id"] == "late" and cell["arm_id"] == f"ell{lag_cycles}"]
            if len(matches) != 1:
                raise ValueError(f"record {record_id} lacks unique frozen late lag_cycles={lag_cycles}")
            cell = matches[0]
            cycles = [int(value) for value in cell["calibration_cycles"]]
            calibration_frames = [int(value) for value in cell["calibration_frames"]]
            target_frames = [int(value) for value in cell["assessment_frames"]]
            if (len(cycles) != 2 or cycles[1] - cycles[0] != 2
                    or int(cell["ell"]) != lag_cycles
                    or int(cell["gap_cycles_intended"]) != lag_cycles):
                raise ValueError(f"record {record_id} has unexpected frozen cycle geometry")
            first_frames, last_frames = split_calibration_frames(
                calibration_frames, float(plan_row["first_frame"]),
                float(plan_row["half_period_frames"]), cycles[0]
            )
            if (len(calibration_frames) != 2 or len(target_frames) != 2
                    or calibration_frames[0] < 0 or calibration_frames[1] > 6000
                    or target_frames[0] < 0 or target_frames[1] > 6000
                    or calibration_frames[0] >= calibration_frames[1]
                    or target_frames[0] >= target_frames[1]
                    or first_frames[0] != calibration_frames[0]
                    or last_frames[1] != calibration_frames[1]):
                raise ValueError(f"record {record_id} has invalid copied half-open frame bounds")
            by_lag[lag_cycles] = {
                "calibration_frames": calibration_frames,
                "first_cycle_frames": first_frames,
                "last_cycle_frames": last_frames,
                "target_frames": target_frames,
                "calibration_cycle_start": cycles[0],
                "first_frame": float(plan_row["first_frame"]),
                "half_period_frames": float(plan_row["half_period_frames"]),
            }
        if by_lag[1]["target_frames"] != by_lag[5]["target_frames"]:
            raise ValueError(f"late target frames differ across lag_cycles for record {record_id}")
        windows[record_id] = by_lag
    return metadata, windows


def stream_feature_rows(context: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np
    from pure_core import CHANNELS, LAG_CYCLES, feature_row, missing_feature_row

    source = context["source"]
    primary20 = context["primary20"]
    processed = source["processed_signal_contract"]
    by_source = {str(row["sample_id"]): row for row in source["records"]}
    result: list[dict[str, Any]] = []
    for record_id in primary20:
        item = by_source[record_id]
        paths = {
            "signal": processed["signal_path_template"].replace("{sample_id}", record_id),
            "labels": processed["labels_path_template"].replace("{sample_id}", record_id),
        }
        labels = repo_path(paths["labels"]).read_text(encoding="utf-8").splitlines()
        if len(labels) != int(item["channels"]) or len(labels) != len(set(labels)):
            raise ValueError(f"literal label count/uniqueness mismatch for record {record_id}")
        label_index = {label: index for index, label in enumerate(labels)}
        array = np.load(repo_path(paths["signal"]), mmap_mode="r", allow_pickle=False)
        if (array.dtype != np.dtype("float32") or array.ndim != 2
                or array.shape != (len(labels), 6000) or array.nbytes > 1_000_000_000):
            raise ValueError(f"unexpected stored Y dtype/shape/workset for record {record_id}")
        meta = context["metadata"][record_id]
        for channel in CHANNELS:
            for lag_cycles in LAG_CYCLES:
                frames = context["windows"][record_id][lag_cycles]
                if channel not in label_index:
                    row = missing_feature_row(record_id, meta["animal"], meta["anesthesia"],
                                              channel, lag_cycles, frames)
                else:
                    row = feature_row(record_id, meta["animal"], meta["anesthesia"],
                                      channel, lag_cycles, frames,
                                      array[label_index[channel], :])
                result.append(row)
        del array
    return result


def _fit_id(animal: str, anesthesia: int, channel: str, lag_cycles: int) -> str:
    return (f"animal={animal}|anesthesia={anesthesia}|channel={channel}|"
            f"lag_cycles={lag_cycles}")


def fit_targets(context: dict[str, Any], feature_rows: list[dict[str, Any]],
                target_record_ids: tuple[str, ...]) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str, int], dict[str, Any]]]:
    from pure_core import CHANNELS, LAG_CYCLES, fit_models, strict_source_pool

    feature_by_key = {(row["record_id"], row["channel"], row["lag_cycles"]): row
                      for row in feature_rows}
    metadata = context["metadata"]
    requested_units = sorted(
        {(metadata[record_id]["animal"], metadata[record_id]["anesthesia"])
         for record_id in target_record_ids},
        key=lambda unit: (unit[1], int(unit[0]))
    )
    rows: list[dict[str, Any]] = []
    lookup: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for animal, anesthesia in requested_units:
        heldout = sorted((record_id for record_id in context["primary20"]
                          if metadata[record_id]["animal"] == animal), key=int)
        for channel in CHANNELS:
            for lag_cycles in LAG_CYCLES:
                pool = strict_source_pool(feature_by_key, context["expected_by_unit"],
                                          animal, anesthesia, channel, lag_cycles)
                model_fits = fit_models(pool)
                fit_id = _fit_id(animal, anesthesia, channel, lag_cycles)
                row = {
                    "fit_id": fit_id, "animal": animal, "anesthesia": anesthesia,
                    "channel": channel, "lag_cycles": lag_cycles,
                    "heldout_record_ids_across_AN": heldout,
                    "eligible_source_animals": pool["eligible_source_animals"],
                    "source_records": pool["source_records"],
                    "excluded_source_animals": pool["excluded_source_animals"],
                    "n_source_animals": pool["n_source_animals"],
                    "n_source_records": pool["n_source_records"],
                    "models": model_fits,
                }
                rows.append(row)
                lookup[(animal, anesthesia, channel, lag_cycles)] = row
    return rows, lookup


def score_targets(context: dict[str, Any], feature_rows: list[dict[str, Any]],
                  fit_lookup: dict[tuple[str, int, str, int], dict[str, Any]],
                  target_record_ids: tuple[str, ...]
                  ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    from pure_core import CHANNELS, LAG_CYCLES, aggregate_record, score_channel

    metadata = context["metadata"]
    feature_by_key = {(row["record_id"], row["channel"], row["lag_cycles"]): row
                      for row in feature_rows}
    channel_rows: list[dict[str, Any]] = []
    record_rows: list[dict[str, Any]] = []
    record_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for record_id in target_record_ids:
        meta = metadata[record_id]
        for lag_cycles in LAG_CYCLES:
            current_channels = []
            for channel in CHANNELS:
                feature = feature_by_key[(record_id, channel, lag_cycles)]
                fit = fit_lookup[(meta["animal"], meta["anesthesia"], channel, lag_cycles)]
                scored = score_channel(feature, fit["models"])
                score_id = f"{feature['feature_row_id']}|score"
                row = {
                    "score_id": score_id, "record_id": record_id,
                    "animal": meta["animal"], "anesthesia": meta["anesthesia"],
                    "channel": channel, "lag_cycles": lag_cycles,
                    "feature_row_id": feature["feature_row_id"],
                    "source_fit_id": fit["fit_id"], **scored,
                }
                channel_rows.append(row)
                current_channels.append(row)
            aggregate = aggregate_record(current_channels)
            record_row = {
                "record_id": record_id, "animal": meta["animal"],
                "anesthesia": meta["anesthesia"], "lag_cycles": lag_cycles,
                "expected_channel_labels": list(CHANNELS), **aggregate,
            }
            record_rows.append(record_row)
            record_lookup[(record_id, lag_cycles)] = record_row
    return channel_rows, record_rows, record_lookup


def _prior_pool_matches(new_fit: dict[str, Any] | None,
                        prior_fit: dict[str, Any] | None) -> bool:
    if new_fit is None or prior_fit is None:
        return False
    new_records = [(row["record_id"], float(row["weight"]))
                   for row in new_fit["source_records"]]
    prior_records = [(row["record_id"], float(row["weight"]))
                     for row in prior_fit["source_records"] if row["included"]]
    new_records.sort(key=lambda item: int(item[0]))
    prior_records.sort(key=lambda item: int(item[0]))
    return (len(new_records) == len(prior_records)
            and all(a_id == b_id and math.isclose(a_weight, b_weight, rel_tol=1e-10, abs_tol=1e-10)
                    for (a_id, a_weight), (b_id, b_weight) in zip(new_records, prior_records)))


def baseline_comparison(context: dict[str, Any],
                        feature_rows: list[dict[str, Any]],
                        fit_lookup: dict[tuple[str, int, str, int], dict[str, Any]],
                        target_record_ids: tuple[str, ...]) -> dict[str, Any]:
    from pure_core import CHANNELS, LAG_CYCLES

    prior = context["prior_results"]
    prior_fits = {(row["target_animal"], row["target_anesthesia"],
                   row["channel"], row["lag_cycles"]): row
                  for row in prior["source_fit_rows"]}
    prior_channels = {(row["record_id"], row["channel"], row["lag_cycles"]): row
                      for row in prior["channel_rows"]}
    feature_by_key = {(row["record_id"], row["channel"], row["lag_cycles"]): row
                      for row in feature_rows}
    metadata = context["metadata"]
    model_map = {
        "level_affine": "affine_window_mean",
        "donor_target_mean": "donor_weighted_mean",
        "persistence": "persistence",
    }
    checks = []
    absolute_tolerance = 1e-10
    relative_tolerance = 1e-10
    for record_id in target_record_ids:
        meta = metadata[record_id]
        for channel in CHANNELS:
            for lag_cycles in LAG_CYCLES:
                key = (record_id, channel, lag_cycles)
                feature = feature_by_key[key]
                new_fit = fit_lookup[(meta["animal"], meta["anesthesia"], channel, lag_cycles)]
                prior_fit = prior_fits.get((meta["animal"], meta["anesthesia"], channel, lag_cycles))
                prior_channel = prior_channels.get(key)
                same_pool = _prior_pool_matches(new_fit, prior_fit)
                same_frames = bool(prior_channel is not None
                                   and feature["calibration_frames"] == prior_channel["calibration_frames"]
                                   and feature["target_frames"] == prior_channel["late_frames"])
                same_features = False
                if (prior_channel is not None and feature["status"] == "ok"
                        and prior_channel["common_support"] is True
                        and prior_channel["calibration_mean"] is not None
                        and prior_channel["late_mean"] is not None):
                    same_features = (
                        math.isclose(float(feature["m"]), float(prior_channel["calibration_mean"]),
                                     rel_tol=relative_tolerance, abs_tol=absolute_tolerance)
                        and math.isclose(float(feature["y"]), float(prior_channel["late_mean"]),
                                         rel_tol=relative_tolerance, abs_tol=absolute_tolerance)
                    )
                for model, prior_model in model_map.items():
                    model_fit = new_fit["models"][model]
                    new_prediction = None
                    if feature["status"] == "ok":
                        if model == "persistence":
                            new_prediction = float(feature["m"])
                        elif model_fit["status"] == "fitted":
                            coefficient = model_fit["coefficients"]
                            if model == "level_affine":
                                new_prediction = (coefficient["m"] * float(feature["m"])
                                                  + coefficient["intercept"])
                            else:
                                new_prediction = coefficient["intercept"]
                    old_prediction = None
                    if prior_channel is not None:
                        old_prediction = prior_channel["predictions"].get(prior_model)
                        if old_prediction is not None:
                            old_prediction = float(old_prediction)
                    if new_prediction is not None and not math.isfinite(new_prediction):
                        new_prediction = None
                    if old_prediction is not None and not math.isfinite(old_prediction):
                        old_prediction = None
                    reason = None
                    if prior_fit is None or prior_channel is None:
                        reason = "prior_prediction_or_fit_missing"
                    elif not same_pool:
                        reason = "eligible_source_records_or_normalized_weights_differ"
                    elif not same_frames:
                        reason = "target_frame_bounds_differ"
                    elif not same_features:
                        reason = "target_support_or_mean_differs"
                    elif new_prediction is None:
                        reason = "new_baseline_prediction_unavailable"
                    elif old_prediction is None:
                        reason = "prior_baseline_prediction_unavailable"
                    comparable = reason is None
                    absolute_error = (abs(new_prediction - old_prediction) if comparable else None)
                    relative_error = (absolute_error / abs(old_prediction)
                                      if comparable and old_prediction != 0.0 else None)
                    matched = (comparable and absolute_error <= absolute_tolerance
                               + relative_tolerance * abs(old_prediction))
                    checks.append({
                        "record_id": record_id, "channel": channel,
                        "lag_cycles": lag_cycles, "model": model,
                        "prior_model": prior_model,
                        "feature_row_id": feature["feature_row_id"],
                        "source_fit_id": new_fit["fit_id"],
                        "prior_source_fit_key": prior_fit["key"] if prior_fit else None,
                        "status": ("matched" if matched else "mismatch" if comparable
                                   else "not_comparable"),
                        "reason": None if comparable else reason,
                        "equal_source_pool": same_pool,
                        "equal_target_frames": same_frames,
                        "equal_target_features": same_features,
                        "new_prediction": new_prediction,
                        "prior_prediction": old_prediction,
                        "absolute_error": absolute_error,
                        "relative_error": relative_error,
                    })
    comparable_count = sum(row["status"] != "not_comparable" for row in checks)
    matched_count = sum(row["status"] == "matched" for row in checks)
    mismatch_count = sum(row["status"] == "mismatch" for row in checks)
    not_comparable_count = sum(row["status"] == "not_comparable" for row in checks)
    if mismatch_count:
        status = "mismatch"
    elif comparable_count == 0:
        status = "no_equal_support"
    elif not_comparable_count:
        status = "partial_comparable_matched"
    else:
        status = "all_comparable_matched"
    return {
        "prior_results_path": PRIOR_REL,
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "status": status,
        "candidate_count": len(checks),
        "comparable_count": comparable_count,
        "matched_count": matched_count,
        "mismatch_count": mismatch_count,
        "not_comparable_count": not_comparable_count,
        "checks": checks,
    }


def run(phase: str) -> dict[str, Any]:
    from pure_core import LAG_CYCLES, aggregate_animal, summarize_stratum

    output_path = HERE / ("smoke_results.json" if phase == "smoke" else "results.json")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_path}")
    context = load_inputs()
    protocol = context["protocol"]
    target_record_ids = (tuple(protocol["scope"]["smoke_target_record_ids"])
                         if phase == "smoke" else context["primary20"])
    if phase not in ("smoke", "full"):
        raise ValueError("phase must be smoke or full")
    if any(record_id not in context["primary20"] for record_id in target_record_ids):
        raise ValueError("requested target record is outside primary20")
    feature_rows = stream_feature_rows(context)
    source_fit_rows, fit_lookup = fit_targets(context, feature_rows, target_record_ids)
    channel_rows, record_rows, record_lookup = score_targets(
        context, feature_rows, fit_lookup, target_record_ids
    )

    requested_by_unit: dict[tuple[str, int], list[str]] = {}
    for record_id in target_record_ids:
        meta = context["metadata"][record_id]
        requested_by_unit.setdefault((meta["animal"], meta["anesthesia"]), []).append(record_id)
    animal_rows = []
    fixed_animals_by_an: dict[int, list[str]] = {0: [], 1: []}
    for animal, anesthesia in context["expected_by_unit"]:
        fixed_animals_by_an[anesthesia].append(animal)
        expected_ids = context["expected_by_unit"][(animal, anesthesia)]
        requested_ids = requested_by_unit.get((animal, anesthesia), [])
        for lag_cycles in LAG_CYCLES:
            row_lookup = {
                record_id: record_lookup[(record_id, lag_cycles)]
                for record_id in requested_ids
                if (record_id, lag_cycles) in record_lookup
            }
            animal_rows.append(aggregate_animal(
                animal, anesthesia, lag_cycles, expected_ids, requested_ids, row_lookup
            ))
    for anesthesia in fixed_animals_by_an:
        fixed_animals_by_an[anesthesia].sort(key=int)
    stratum_summaries = [
        summarize_stratum(animal_rows, anesthesia, lag_cycles,
                          fixed_animals_by_an[anesthesia])
        for anesthesia in (0, 1) for lag_cycles in LAG_CYCLES
    ]
    baseline = baseline_comparison(context, feature_rows, fit_lookup, target_record_ids)
    requested_animal_count = len({context["metadata"][record_id]["animal"]
                                  for record_id in target_record_ids})
    result = {
        "schema": "toyoshima_past_trajectory_results_v1",
        "status": "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
        "phase": phase,
        "explicit_go": True,
        "provenance": context["provenance"],
        "execution": {
            "phase": phase,
            "primary20_records_streamed": len(context["primary20"]),
            "input_record_ids_streamed": list(context["primary20"]),
            "requested_target_record_ids": list(target_record_ids),
            "requested_target_animal_count": requested_animal_count,
            "source_pool_complete": True,
            "source_pool_semantics": "All primary20 source records were streamed; each target animal's records across AN were held out, and fits use only matching-AN strict-complete donor animals.",
            "feature_row_count": len(feature_rows),
            "source_fit_row_count": len(source_fit_rows),
            "channel_score_row_count": len(channel_rows),
            "record_row_count": len(record_rows),
            "animal_row_count": len(animal_rows),
            "stratum_summary_count": len(stratum_summaries),
        },
        "feature_rows": feature_rows,
        "source_fit_rows": source_fit_rows,
        "channel_score_rows": channel_rows,
        "record_rows": record_rows,
        "animal_rows": animal_rows,
        "stratum_summaries": stratum_summaries,
        "baseline_comparison": baseline,
    }
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return result


def main() -> int:
    _require_thread_caps()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--go", action="store_true",
                        help="required explicit parent authorization for this scored phase")
    args = parser.parse_args()
    if not args.go:
        parser.error("refusing to compute feature means/fits/scores without explicit parent --go")
    result = run(args.phase)
    baseline = result["baseline_comparison"]
    comparable_checks = [row for row in baseline["checks"] if row["absolute_error"] is not None]
    relative_errors = [row["relative_error"] for row in comparable_checks
                       if row["relative_error"] is not None]
    support_counts = {
        "feature_rows": dict(Counter(row["status"] for row in result["feature_rows"])),
        "channel_score_rows": dict(Counter(row["status"] for row in result["channel_score_rows"])),
        "record_rows": dict(Counter(row["status"] for row in result["record_rows"])),
        "animal_rows": dict(Counter(row["status"] for row in result["animal_rows"])),
        "source_model_fits": dict(Counter(model["status"]
                                          for fit in result["source_fit_rows"]
                                          for model in fit["models"].values())),
    }
    summary = {
        "status": result["status"], "phase": result["phase"],
        "output": "smoke_results.json" if args.phase == "smoke" else "results.json",
        "counts": result["execution"],
        "support_status_counts": support_counts,
        "stratum_summaries": result["stratum_summaries"],
        "baseline_comparison": {
            key: baseline[key] for key in (
                "status", "candidate_count", "comparable_count", "matched_count",
                "mismatch_count", "not_comparable_count")
        } | {
            "max_absolute_error": max((row["absolute_error"] for row in comparable_checks),
                                      default=None),
            "max_relative_error_nonzero_reference": max(relative_errors, default=None),
            "checks_in_result_file": len(baseline["checks"]),
        },
    }
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

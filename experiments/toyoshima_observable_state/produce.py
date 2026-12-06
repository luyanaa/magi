"""Run the frozen existing-signal animal-disjoint window-mean transfer test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

from pure_core import (CHANNELS, LAGS, aggregate_animal, aggregate_record,
                       fit_weighted_affine, score_channel, strict_source_pool,
                       summarize_stratum, window_mean)

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PRIMARY20 = ("1", "2", "4", "5", "6", "7", "9", "10", "11", "12",
             "13", "14", "15", "17", "18", "19", "20", "22", "23", "24")
MODELS = ("affine_window_mean", "persistence", "donor_weighted_mean")
CONTRASTS = ("D_persistence", "D_donor_mean")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def repo_path(value: str) -> Path:
    return (ROOT / value).resolve()


def check_hash(path: Path, expected: str, description: str) -> None:
    observed = sha256(path)
    if observed != expected:
        raise ValueError(f"{description} SHA256 mismatch: {path} {observed} != {expected}")


def verify_frozen_inputs(receipt_path: Path, primary20: tuple[str, ...]) -> dict[str, Any]:
    receipt = read_json(receipt_path)
    if tuple(receipt.get("input_record_ids", ())) != primary20:
        raise ValueError("original freeze receipt does not bind the primary20 input order")
    files = receipt.get("file_sha256", {})
    required = {
        "experiments/toyoshima_observable_state/data_contract/contract.json",
        "experiments/toyoshima_state_recency_design/window_plan.json",
        "configs/data/c_elegans_salt.json",
        "../data_ladder/c_elegans_salt/manifest.csv",
    }
    for sample_id in primary20:
        required.add(f"../data_ladder/c_elegans_salt/calcium/{sample_id}.npy")
        required.add(f"../data_ladder/c_elegans_salt/calcium_ids/{sample_id}.txt")
    missing = sorted(required - set(files))
    if missing:
        raise ValueError(f"original freeze receipt omits bound input files: {missing}")
    for relative_path in sorted(required):
        check_hash(repo_path(relative_path), files[relative_path], "originally frozen input")
    return receipt


def verify_post_audit_binding(receipt_path: Path,
                              primary20: tuple[str, ...]) -> dict[str, Any]:
    receipt = read_json(receipt_path)
    if (receipt.get("schema") != "toyoshima_observed_signal_post_audit_bugfix_v1"
            or receipt.get("not_a_prescore_freeze") is not True
            or receipt.get("full20_authorized_by_parent") is not True
            or receipt.get("source_input_record_ids") != list(primary20)):
        raise ValueError("post-audit bugfix receipt does not bind the authorized primary20 replay")
    freeze_path = HERE / "freeze_receipt.json"
    if receipt.get("prior_freeze_receipt_path") != str(freeze_path.relative_to(ROOT)):
        raise ValueError("post-audit receipt refers to a different original freeze receipt")
    check_hash(freeze_path, receipt["prior_freeze_receipt_sha256"],
               "original freeze receipt referenced by post-audit binding")
    files = receipt.get("file_sha256", {})
    required = {
        "experiments/toyoshima_observable_state/CARD.md",
        "experiments/toyoshima_observable_state/protocol.json",
        "experiments/toyoshima_observable_state/result_schema.json",
        "experiments/toyoshima_observable_state/source_manifest.json",
        "experiments/toyoshima_observable_state/pure_core.py",
        "experiments/toyoshima_observable_state/produce.py",
        "experiments/toyoshima_observable_state/test_pure_core.py",
        "experiments/toyoshima_observable_state/data_contract/contract.json",
        "experiments/toyoshima_state_recency_design/window_plan.json",
        "configs/data/c_elegans_salt.json",
        "../data_ladder/c_elegans_salt/manifest.csv",
        "experiments/toyoshima_observable_state/freeze_receipt.json",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/initial_AUDIT_RECEIPT.json",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/smoke_results.json",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/results.json",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/protocol.json",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/result_schema.json",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/produce.py",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/pure_core.py",
        "experiments/toyoshima_observable_state/audit_archive/pre_weight_schema_fix/test_pure_core.py",
    }
    for sample_id in primary20:
        required.add(f"../data_ladder/c_elegans_salt/calcium/{sample_id}.npy")
        required.add(f"../data_ladder/c_elegans_salt/calcium_ids/{sample_id}.txt")
    missing = sorted(required - set(files))
    if missing:
        raise ValueError(f"post-audit receipt omits bound files: {missing}")
    for relative_path in sorted(required):
        check_hash(repo_path(relative_path), files[relative_path], "post-audit bound file")
    return receipt

def load_frozen_metadata() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = HERE / "protocol.json"
    schema_path = HERE / "result_schema.json"
    source_path = HERE / "source_manifest.json"
    contract_path = HERE / "data_contract" / "contract.json"
    plan_path = repo_path("experiments/toyoshima_state_recency_design/window_plan.json")
    protocol = read_json(protocol_path)
    source = read_json(source_path)
    contract_ref = protocol["data_input_contract"]["data_contract"]
    source_ref = protocol["data_input_contract"]["source_manifest"]
    plan_ref = protocol["data_input_contract"]["window_plan"]
    profile_ref = protocol["data_input_contract"]["config"]
    manifest_ref = protocol["data_input_contract"]["record_manifest"]
    schema_ref = protocol["output_contract"]["schema"]
    output_source_ref = protocol["output_contract"]["source_manifest"]
    if schema_ref["path"] != str(schema_path.relative_to(ROOT)):
        raise ValueError("protocol result-schema path differs from local schema")
    if output_source_ref != source_ref:
        raise ValueError("protocol output/source-manifest bindings disagree")
    for path, expected, label in (
        (contract_path, contract_ref["sha256"], "data contract"),
        (source_path, source_ref["sha256"], "source manifest"),
        (schema_path, schema_ref["sha256"], "result schema"),
        (plan_path, plan_ref["sha256"], "window plan"),
        (repo_path(profile_ref["path"]), profile_ref["sha256"], "data profile"),
        (repo_path(manifest_ref["path"]), manifest_ref["sha256"], "record manifest"),
    ):
        check_hash(path, expected, label)
    if source["signal_contract"]["sha256"] != contract_ref["sha256"]:
        raise ValueError("source manifest is not bound to the protocol's data contract")
    if source["frozen_geometry"]["sha256"] != plan_ref["sha256"]:
        raise ValueError("source manifest is not bound to the protocol's window plan")
    processed = source["processed_signal_contract"]
    if (processed["dtype"] != "float32" or processed["orientation"] != "channel_first"
            or processed["shape_rule"] != "(channel_count, 6000)"
            or "maps literally to Y[r,:]" not in processed["label_mapping"]):
        raise ValueError("current processed-signal orientation/label contract changed")
    if source["active_profile"]["sha256"] != profile_ref["sha256"]:
        raise ValueError("source manifest profile hash differs from protocol")
    if source["record_manifest"]["sha256"] != manifest_ref["sha256"]:
        raise ValueError("source manifest record-manifest hash differs from protocol")
    if source["records"] and tuple(r["sample_id"] for r in source["records"]) != PRIMARY20:
        raise ValueError("source manifest record order/cohort differs from primary20")
    plan = read_json(plan_path)
    return protocol, source, plan, read_json(contract_path), {
        "protocol_path": str(protocol_path.relative_to(ROOT)),
        "protocol_sha256": sha256(protocol_path),
        "result_schema_path": str(schema_path.relative_to(ROOT)),
        "result_schema_sha256": sha256(schema_path),
        "source_manifest_path": str(source_path.relative_to(ROOT)),
        "source_manifest_sha256": sha256(source_path),
        "data_contract_path": str(contract_path.relative_to(ROOT)),
        "data_contract_sha256": sha256(contract_path),
        "window_plan_path": str(plan_path.relative_to(ROOT)),
        "window_plan_sha256": sha256(plan_path),
        "profile_path": profile_ref["path"],
        "profile_sha256": profile_ref["sha256"],
        "record_manifest_path": manifest_ref["path"],
        "record_manifest_sha256": manifest_ref["sha256"],
    }


def record_metadata(manifest_path: Path, plan: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, dict[str, list[int]]]]]:
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    windows: dict[str, dict[int, dict[str, list[int]]]] = {}
    records = {row["sample_id"]: row for row in plan["records"]}
    metadata: dict[str, dict[str, Any]] = {}
    for sample_id in PRIMARY20:
        if sample_id not in rows or sample_id not in records:
            raise ValueError(f"primary20 record missing from manifest/window plan: {sample_id}")
        row = rows[sample_id]
        plan_row = records[sample_id]
        animal = str(int(row["animal"]))
        anesthesia = int(row["anesthesia"])
        if animal != str(plan_row["animal"]) or anesthesia != int(plan_row["anesthesia"]):
            raise ValueError(f"animal/AN mismatch for record {sample_id}")
        metadata[sample_id] = {"animal": animal, "anesthesia": anesthesia}
        by_lag: dict[int, dict[str, list[int]]] = {}
        for lag in LAGS:
            matches = [cell for cell in plan_row["cells"]
                       if cell["anchor_id"] == "late" and cell["arm_id"] == f"ell{lag}"]
            if len(matches) != 1:
                raise ValueError(f"record {sample_id} has no unique frozen late ell{lag} cell")
            cell = matches[0]
            cal = [int(v) for v in cell["calibration_frames"]]
            late = [int(v) for v in cell["assessment_frames"]]
            if len(cal) != 2 or len(late) != 2 or cal[0] >= cal[1] or late[0] >= late[1]:
                raise ValueError(f"invalid frozen frame interval for record {sample_id} lag {lag}")
            by_lag[lag] = {"calibration_frames": cal, "late_frames": late}
        if by_lag[1]["late_frames"] != by_lag[5]["late_frames"]:
            raise ValueError(f"late target window differs by lag for record {sample_id}")
        windows[sample_id] = by_lag
    return metadata, windows


def stream_record_means(sample_id: str, item: dict[str, Any],
                        paths: dict[str, str], windows: dict[int, dict[str, list[int]]]) -> dict[tuple[str, int], dict[str, Any]]:
    array_path = repo_path(paths["signal"])
    labels_path = repo_path(paths["labels"])
    if sha256(array_path) != item["signal_sha256"]:
        raise ValueError(f"signal hash differs from frozen source manifest for record {sample_id}")
    if sha256(labels_path) != item["labels_sha256"]:
        raise ValueError(f"label hash differs from frozen source manifest for record {sample_id}")
    labels = labels_path.read_text(encoding="utf-8").splitlines()
    if len(labels) != item["channels"] or len(labels) != len(set(labels)):
        raise ValueError(f"literal label count/uniqueness mismatch for record {sample_id}")
    label_index = {label: index for index, label in enumerate(labels)}
    array = __import__("numpy").load(array_path, mmap_mode="r", allow_pickle=False)
    if array.dtype.name != "float32" or array.ndim != 2 or array.shape != (len(labels), 6000):
        raise ValueError(f"unexpected Y dtype/orientation/shape for record {sample_id}: {array.dtype} {array.shape}")
    if array.nbytes > 1_000_000_000:
        raise ValueError(f"record {sample_id} exceeds 1,000,000,000 bytes")
    measures: dict[tuple[str, int], dict[str, Any]] = {}
    for channel in CHANNELS:
        for lag in LAGS:
            frame = windows[lag]
            if channel not in label_index:
                measures[(channel, lag)] = {
                    "status": "missing_channel_label", "calibration_mean": None,
                    "late_mean": None, "calibration_n_valid": 0, "late_n_valid": 0,
                }
                continue
            series = array[label_index[channel], :]
            cal = window_mean(series, *frame["calibration_frames"])
            late = window_mean(series, *frame["late_frames"])
            status = "ok" if cal["status"] == late["status"] == "ok" else (
                cal["status"] if cal["status"] != "ok" else late["status"])
            measures[(channel, lag)] = {
                "status": status,
                "calibration_mean": cal["mean"], "late_mean": late["mean"],
                "calibration_n_valid": cal["n_valid"], "late_n_valid": late["n_valid"],
            }
    del array
    return measures


def null_map(names: tuple[str, ...]) -> dict[str, None]:
    return {name: None for name in names}


def run(phase: str, requested: list[str]) -> dict[str, Any]:
    protocol, source, plan, _contract, provenance = load_frozen_metadata()
    if tuple(protocol["cohort"]["record_ids"]) != PRIMARY20:
        raise ValueError("protocol cohort differs from fixed primary20 IDs")
    manifest_path = repo_path(protocol["data_input_contract"]["record_manifest"]["path"])
    metadata, windows = record_metadata(manifest_path, plan)
    source_by_id = {str(row["sample_id"]): row for row in source["records"]}
    if set(source_by_id) != set(PRIMARY20):
        raise ValueError("source manifest does not bind exactly the primary20 signal records")
    input_paths = {
        sample_id: {
            "signal": protocol["data_input_contract"]["signal_template"].replace("{sample_id}", sample_id),
            "labels": protocol["data_input_contract"]["literal_ids_template"].replace("{sample_id}", sample_id),
        }
        for sample_id in PRIMARY20
    }
    freeze_receipt_path = HERE / "freeze_receipt.json"
    verify_frozen_inputs(freeze_receipt_path, PRIMARY20)
    bugfix_receipt_path = HERE / "post_audit_bugfix_receipt.json"
    verify_post_audit_binding(bugfix_receipt_path, PRIMARY20)
    means: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for sample_id in PRIMARY20:
        means[sample_id] = stream_record_means(
            sample_id, source_by_id[sample_id], input_paths[sample_id], windows[sample_id]
        )

    grouped_records: dict[tuple[str, int], list[str]] = defaultdict(list)
    for sample_id in PRIMARY20:
        meta = metadata[sample_id]
        grouped_records[(meta["animal"], meta["anesthesia"])].append(sample_id)
    eligible_by_an = {
        anesthesia: sorted({animal for animal, an in grouped_records if an == anesthesia}, key=int)
        for anesthesia in (0, 1)
    }
    expected_by_animal = {
        key: sorted(ids, key=int) for key, ids in grouped_records.items()
    }
    source_fit_rows: list[dict[str, Any]] = []
    source_fit_lookup: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    target_animals = sorted({metadata[sid]["animal"] for sid in requested}, key=int)
    target_units = sorted({(metadata[sid]["animal"], metadata[sid]["anesthesia"])
                           for sid in requested}, key=lambda unit: (unit[1], int(unit[0])))
    for target_animal, target_an in target_units:
        heldout_ids = sorted((sid for sid in PRIMARY20
                              if metadata[sid]["animal"] == target_animal), key=int)
        candidate_ids = [sid for sid in PRIMARY20
                         if metadata[sid]["anesthesia"] == target_an
                         and metadata[sid]["animal"] != target_animal]
        for channel in CHANNELS:
            for lag in LAGS:
                pair_rows = []
                for sample_id in candidate_ids:
                    measure = means[sample_id][(channel, lag)]
                    pair_rows.append({
                        "record_id": sample_id,
                        "animal": metadata[sample_id]["animal"],
                        "anesthesia": target_an,
                        "status": measure["status"],
                        "x": measure["calibration_mean"],
                        "y": measure["late_mean"],
                    })
                pool = strict_source_pool(pair_rows, target_animal, target_an)
                fit = fit_weighted_affine(pool["pairs"])
                fit_key = f"animal{target_animal}|AN{target_an}|{channel}|lag{lag}"
                weights = {(row["animal"], row["record_id"]): row["weight"]
                           for row in fit.get("weights", [])}
                included = set(pool["included_animals"])
                excluded = {entry["animal"]: entry for entry in pool["excluded_animals"]}
                source_animals = []
                for animal in sorted({row["animal"] for row in pair_rows}, key=int):
                    rows = [row for row in pair_rows if row["animal"] == animal]
                    if animal in included:
                        source_animals.append({
                            "animal": animal, "record_ids": [row["record_id"] for row in rows],
                            "status": "included",
                            "total_fit_weight": 1.0 / fit["n_animals"], "failures": [],
                        })
                    else:
                        failure = excluded.get(animal, {})
                        source_animals.append({
                            "animal": animal, "record_ids": [row["record_id"] for row in rows],
                            "status": "excluded_incomplete_repeats", "total_fit_weight": None,
                            "failures": failure.get("failures", []),
                        })
                source_records = []
                for row in pair_rows:
                    sid, animal = row["record_id"], row["animal"]
                    measure = means[sid][(channel, lag)]
                    frame = windows[sid][lag]
                    source_records.append({
                        "record_id": sid, "animal": animal,
                        "included": animal in included,
                        "status": measure["status"],
                        "calibration_frames": frame["calibration_frames"],
                        "late_frames": frame["late_frames"],
                        "calibration_n_valid": measure["calibration_n_valid"],
                        "late_n_valid": measure["late_n_valid"],
                        "x": measure["calibration_mean"], "y": measure["late_mean"],
                        "weight": weights.get((animal, sid)),
                    })
                fit_row = {
                    "key": fit_key, "target_animal": target_animal,
                    "target_anesthesia": target_an, "channel": channel, "lag_cycles": lag,
                    "heldout_record_ids_across_AN": heldout_ids,
                    "status": fit["status"],
                    "source_animals": source_animals, "source_records": source_records,
                    "n_source_animals": fit["n_animals"], "n_source_records": fit["n_records"],
                    "rank": fit["rank"], "rcond": fit["rcond"],
                    "singular_values": fit["singular_values"],
                    "weighted_x_variance": fit["weighted_x_variance"],
                    "slope": fit["slope"], "intercept": fit["intercept"],
                    "donor_weighted_mean": fit["donor_mean"],
                }
                source_fit_rows.append(fit_row)
                source_fit_lookup[(target_animal, target_an, channel, lag)] = fit

    channel_rows: list[dict[str, Any]] = []
    channels_by_record_lag: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for sample_id in requested:
        meta = metadata[sample_id]
        for channel in CHANNELS:
            for lag in LAGS:
                measure = means[sample_id][(channel, lag)]
                fit = source_fit_lookup[(meta["animal"], meta["anesthesia"], channel, lag)]
                score = score_channel(measure["calibration_mean"], measure["late_mean"], fit)
                status = measure["status"] if measure["status"] != "ok" else score["status"]
                row = {
                    "record_id": sample_id, "animal": meta["animal"],
                    "anesthesia": meta["anesthesia"], "channel": channel,
                    "lag_cycles": lag,
                    "source_fit_key": f"animal{meta['animal']}|AN{meta['anesthesia']}|{channel}|lag{lag}",
                    "calibration_frames": windows[sample_id][lag]["calibration_frames"],
                    "late_frames": windows[sample_id][lag]["late_frames"],
                    "calibration_n_valid": measure["calibration_n_valid"],
                    "late_n_valid": measure["late_n_valid"],
                    "calibration_mean": measure["calibration_mean"],
                    "late_mean": measure["late_mean"],
                    "fit_status": fit["status"], "status": status,
                    "common_support": score["common_support"],
                    "predictions": {name: score.get("predictions", {}).get(name) for name in MODELS},
                    "losses": {name: score.get("losses", {}).get(name) for name in MODELS},
                    "contrasts": {name: score.get("contrasts", {}).get(name) for name in CONTRASTS},
                }
                channel_rows.append(row)
                channels_by_record_lag[(sample_id, lag)].append(row)

    record_rows: list[dict[str, Any]] = []
    record_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    for sample_id in requested:
        meta = metadata[sample_id]
        for lag in LAGS:
            aggregate = aggregate_record(channels_by_record_lag[(sample_id, lag)])
            row = {
                "record_id": sample_id, "animal": meta["animal"],
                "anesthesia": meta["anesthesia"], "lag_cycles": lag,
                "calibration_frames": windows[sample_id][lag]["calibration_frames"],
                "late_frames": windows[sample_id][lag]["late_frames"],
                "common_channels": aggregate["channels"],
                "n_common_channels": aggregate["n_channels"],
                "status": aggregate["status"],
                "losses": {name: aggregate.get("losses", {}).get(name) for name in MODELS},
                "contrasts": {name: aggregate.get("contrasts", {}).get(name) for name in CONTRASTS},
            }
            record_rows.append(row)
            record_lookup[(sample_id, lag)] = row

    animal_rows: list[dict[str, Any]] = []
    for anesthesia in (0, 1):
        for animal in eligible_by_an[anesthesia]:
            expected = expected_by_animal[(animal, anesthesia)]
            requested_for_unit = [sid for sid in expected if sid in requested]
            for lag in LAGS:
                if not requested_for_unit:
                    result = {
                        "status": "not_requested_smoke", "missing_record_ids": [],
                        "unsupported_record_ids": [], "losses": {}, "contrasts": {},
                    }
                elif requested_for_unit != expected:
                    result = {
                        "status": "partial_target_unit", "missing_record_ids": [],
                        "unsupported_record_ids": [sid for sid in expected if sid not in requested],
                        "losses": {}, "contrasts": {},
                    }
                else:
                    per_record = {sid: record_lookup[(sid, lag)] for sid in expected}
                    result = aggregate_animal(expected, per_record)
                animal_rows.append({
                    "animal": animal, "anesthesia": anesthesia, "lag_cycles": lag,
                    "expected_record_ids": expected, "requested_record_ids": requested_for_unit,
                    "scored_record_ids": [sid for sid in requested_for_unit
                                           if record_lookup.get((sid, lag), {}).get("status") == "scored"],
                    "missing_record_ids": result.get("missing_record_ids", []),
                    "unsupported_record_ids": result.get("unsupported_record_ids", []),
                    "status": result["status"],
                    "losses": {name: result.get("losses", {}).get(name) for name in MODELS},
                    "contrasts": {name: result.get("contrasts", {}).get(name) for name in CONTRASTS},
                })

    stratum_summaries = []
    for anesthesia in (0, 1):
        for lag in LAGS:
            summary_rows = [{**row, "lag": row["lag_cycles"]} for row in animal_rows]
            summary = summarize_stratum(summary_rows, eligible_by_an[anesthesia], anesthesia, lag)
            summary["animal_losses"] = {
                row["animal"]: row["losses"] for row in animal_rows
                if row["anesthesia"] == anesthesia and row["lag_cycles"] == lag
                and row["status"] == "scored"
            }
            stratum_summaries.append(summary)

    input_record_hashes = [
        {"sample_id": sid, "signal_path": input_paths[sid]["signal"],
         "signal_sha256": source_by_id[sid]["signal_sha256"],
         "labels_path": input_paths[sid]["labels"],
         "labels_sha256": source_by_id[sid]["labels_sha256"]}
        for sid in PRIMARY20
    ]
    provenance.update({
        "freeze_receipt_path": str(freeze_receipt_path.relative_to(ROOT)),
        "freeze_receipt_sha256": sha256(freeze_receipt_path),
        "post_audit_bugfix_receipt_path": str(bugfix_receipt_path.relative_to(ROOT)),
        "post_audit_bugfix_receipt_sha256": sha256(bugfix_receipt_path),
        "source_record_hashes": input_record_hashes,
        "source_input_record_ids": list(PRIMARY20),
        "requested_target_record_ids": requested,
        "stored_Y_units": "Existing cleandata_smoothened2 YC2.60 YFP/CFP ratio values; no added normalization. Losses are in stored Y squared units.",
        "lookahead_warning": "Current stored Y has whole-series detrend and per-trace full-series mean/std normalization, so retrospective windows have definite future-sample dependence; median/fill temporal support and edge handling are unknown. Results are retrospective processed-signal transfer only, not causal, online, or state-transition identification.",
    })
    return {
        "schema": "toyoshima_observed_signal_results_v1",
        "status": "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
        "phase": phase, "explicit_go": True,
        "provenance": provenance,
        "execution": {
            "phase": phase, "primary20_records_streamed": len(PRIMARY20),
            "input_record_ids_streamed": list(PRIMARY20),
            "requested_target_record_ids": requested,
            "requested_target_animal_count": len(target_animals),
            "source_pool_complete": True,
            "source_pool_semantics": "All primary20 current records were read as candidate donors; each fit then excludes the held-out target animal across AN, and strict repeat-support failures are explicitly recorded rather than counted as eligible donors.",
            "source_fit_row_count": len(source_fit_rows),
            "channel_row_count": len(channel_rows),
            "record_row_count": len(record_rows),
            "animal_row_count": len(animal_rows),
            "stratum_summary_count": len(stratum_summaries),
        },
        "source_fit_rows": source_fit_rows,
        "channel_rows": channel_rows,
        "record_rows": record_rows,
        "animal_rows": animal_rows,
        "stratum_summaries": stratum_summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--go", action="store_true", help="required to compute any new means or scores")
    args = parser.parse_args()
    if not args.go:
        parser.error("--go is required before reading signal arrays or computing means/fits/scores")
    if args.phase == "smoke":
        requested = args.records.split(",")
        if requested != ["9", "1", "23", "24"]:
            parser.error("smoke is frozen to --records 9,1,23,24")
        output = HERE / "smoke_results.json"
    else:
        if args.records != "all":
            parser.error("full phase is frozen to --records all")
        requested = list(PRIMARY20)
        output = HERE / "results.json"
    if output.exists():
        parser.error(f"refusing to overwrite existing output: {output}")
    result = run(args.phase, requested)
    serialized = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print(json.dumps({
        "status": result["status"], "output": str(output.relative_to(ROOT)),
        "phase": args.phase, "exit_code": 0, **result["execution"],
    }, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

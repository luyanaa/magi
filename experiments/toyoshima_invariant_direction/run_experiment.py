#!/usr/bin/env python3
"""Freeze metadata or run the explicitly authorized direction-prediction experiment."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Iterable

sys.dont_write_bytecode = True

_THREAD_CAPS = (
    "PYTHONDONTWRITEBYTECODE",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROTOCOL_REL = "experiments/toyoshima_invariant_direction/protocol.json"
SCHEMA_REL = "experiments/toyoshima_invariant_direction/result_schema.json"
RUN_CARD_REL = "experiments/toyoshima_invariant_direction/RUN_CARD.zh-CN.md"
PRODUCER_REL = "experiments/toyoshima_invariant_direction/run_experiment.py"
TEST_REL = "experiments/toyoshima_invariant_direction/test_experiment.py"
RECEIPT_REL = "experiments/toyoshima_invariant_direction/source_identity_receipt.json"
CARD_REL = "experiments/toyoshima_dynamics_identifiability/NEXT_CARD.zh-CN.md"
SOURCE_REL = "experiments/toyoshima_observable_state/source_manifest.json"
CONTRACT_REL = "experiments/toyoshima_observable_state/data_contract/contract.json"
PROFILE_REL = "configs/data/c_elegans_salt.json"
RECORD_MANIFEST_REL = "../data_ladder/c_elegans_salt/manifest.csv"
PLAN_REL = "experiments/toyoshima_state_recency_design/window_plan.json"
CHANNELS = ("ASEL", "ASER", "BAGL", "BAGR")
GAPS = (1, 5)
CLASSES = (-1, 0, 1)


def _require_thread_caps() -> None:
    missing = [name for name in _THREAD_CAPS if os.environ.get(name) != "1"]
    if missing:
        raise RuntimeError(
            "start this process with all required thread caps set to 1: "
            + ", ".join(missing)
        )


def repo_path(relative: str) -> Path:
    return (ROOT / relative).resolve()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str, description: str) -> str:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{description} SHA-256 mismatch: {observed} != {expected}")
    return observed


def fraction_text(value: Fraction) -> str:
    return str(value)


def rational_object(value: Fraction) -> dict[str, Any]:
    return {"exact": fraction_text(value), "value": float(value)}


def _fraction_from_text(value: str | None) -> Fraction | None:
    return None if value is None else Fraction(value)


def _sign(value: Fraction) -> int:
    return (value > 0) - (value < 0)


def _verify_static_inputs() -> dict[str, Any]:
    protocol_path = repo_path(PROTOCOL_REL)
    protocol = read_json(protocol_path)
    if protocol.get("schema") != "toyoshima_invariant_direction_protocol_v1":
        raise ValueError("protocol schema mismatch")
    if protocol.get("status") != "FROZEN_PRE_EXTRACTION_AWAITING_INDEPENDENT_REVIEW_AND_DIRECTOR_GO":
        raise ValueError("protocol is not in the frozen pre-extraction state")

    source = read_json(repo_path(SOURCE_REL))
    static_paths = {
        PROTOCOL_REL: protocol_path,
        SCHEMA_REL: repo_path(SCHEMA_REL),
        RUN_CARD_REL: repo_path(RUN_CARD_REL),
        PRODUCER_REL: repo_path(PRODUCER_REL),
        TEST_REL: repo_path(TEST_REL),
        CARD_REL: repo_path(CARD_REL),
        SOURCE_REL: repo_path(SOURCE_REL),
        CONTRACT_REL: repo_path(CONTRACT_REL),
        PROFILE_REL: repo_path(PROFILE_REL),
        RECORD_MANIFEST_REL: repo_path(RECORD_MANIFEST_REL),
        PLAN_REL: repo_path(PLAN_REL),
    }
    expected_static = {
        CARD_REL: protocol["design_reference"]["sha256"],
        SOURCE_REL: protocol["inputs"]["source_manifest"]["sha256"],
        CONTRACT_REL: protocol["inputs"]["signal_contract"]["sha256"],
        PROFILE_REL: protocol["inputs"]["active_profile"]["sha256"],
        RECORD_MANIFEST_REL: protocol["inputs"]["record_manifest"]["sha256"],
        PLAN_REL: protocol["inputs"]["window_plan"]["sha256"],
    }
    for relative, expected in expected_static.items():
        verify_hash(static_paths[relative], expected, relative)

    if source.get("schema") != "toyoshima_observed_signal_source_manifest_v1":
        raise ValueError("processed-signal source manifest schema mismatch")
    if [str(item["sample_id"]) for item in source["records"]] != protocol["cohort"]["record_ids_in_frozen_source_order"]:
        raise ValueError("source manifest record order differs from frozen protocol")
    source_contract = source["signal_contract"]
    source_profile = source["active_profile"]
    source_manifest = source["record_manifest"]
    source_geometry = source["frozen_geometry"]
    checks = (
        (source_contract["path"], source_contract["sha256"], CONTRACT_REL),
        (source_profile["path"], source_profile["sha256"], PROFILE_REL),
        (source_manifest["path"], source_manifest["sha256"], RECORD_MANIFEST_REL),
        (source_geometry["path"], source_geometry["sha256"], PLAN_REL),
    )
    for declared_path, declared_hash, expected_path in checks:
        if declared_path != expected_path or declared_hash != protocol["inputs"][
            {CONTRACT_REL: "signal_contract", PROFILE_REL: "active_profile",
             RECORD_MANIFEST_REL: "record_manifest", PLAN_REL: "window_plan"}[expected_path]
        ]["sha256"]:
            raise ValueError(f"source manifest binding differs for {expected_path}")

    processed = source["processed_signal_contract"]
    if (processed["dtype"] != "float32" or processed["orientation"] != "channel_first"
            or processed["shape_rule"] != "(channel_count, 6000)"):
        raise ValueError("stored-Y contract differs from frozen protocol")
    if (processed["signal_path_template"] != protocol["inputs"]["processed_Y"]["signal_path_template"]
            or processed["labels_path_template"] != protocol["inputs"]["processed_Y"]["literal_id_path_template"]):
        raise ValueError("stored-Y path templates differ from frozen protocol")

    profile = read_json(static_paths[PROFILE_REL])
    resolved_root = (static_paths[PROFILE_REL].parent / profile["root"]).resolve()
    expected_root = repo_path(protocol["inputs"]["active_profile"]["resolved_repo_relative_root"])
    if resolved_root != expected_root:
        raise ValueError("active profile root no longer matches frozen source identity")

    with static_paths[RECORD_MANIFEST_REL].open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest_by_id = {str(row["sample_id"]): row for row in manifest_rows}
    if len(manifest_by_id) != len(manifest_rows):
        raise ValueError("record manifest contains duplicate sample_id values")

    plan = read_json(static_paths[PLAN_REL])
    plan_by_id = {str(row["sample_id"]): row for row in plan["records"]}
    record_ids = tuple(protocol["cohort"]["record_ids_in_frozen_source_order"])
    if set(plan_by_id) != set(record_ids):
        raise ValueError("frozen window plan record set differs from source cohort")

    metadata: dict[str, dict[str, Any]] = {}
    expected_by_unit: dict[tuple[str, int], list[str]] = {}
    geometry_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    geometry_rows: list[dict[str, Any]] = []
    for record_id in record_ids:
        if record_id not in manifest_by_id:
            raise ValueError(f"record manifest lacks frozen primary record {record_id}")
        manifest_row = manifest_by_id[record_id]
        plan_row = plan_by_id[record_id]
        animal = str(int(manifest_row["animal"]))
        anesthesia = int(manifest_row["anesthesia"])
        if animal != str(plan_row["animal"]) or anesthesia != int(plan_row["anesthesia"]):
            raise ValueError(f"animal/AN mismatch between record manifest and window plan for {record_id}")
        frames = int(manifest_row["frames"])
        if frames != 6000 or frames != int(plan_row["frames"]):
            raise ValueError(f"unexpected frame count for record {record_id}")
        first_frame = float(plan_row["first_frame"])
        half_period_frames = float(plan_row["half_period_frames"])
        if not math.isfinite(first_frame) or not math.isfinite(half_period_frames) or half_period_frames <= 0:
            raise ValueError(f"invalid full-precision frame geometry for record {record_id}")
        n_cycles = math.floor((frames - first_frame) / (2 * half_period_frames))
        if n_cycles != int(plan_row["N"]) or n_cycles < 13:
            raise ValueError(f"derived complete cycle count mismatch for record {record_id}")
        metadata[record_id] = {
            "animal": animal,
            "anesthesia": anesthesia,
            "frames": frames,
            "N": n_cycles,
            "first_frame": first_frame,
            "half_period_frames": half_period_frames,
        }
        expected_by_unit.setdefault((animal, anesthesia), []).append(record_id)
        for gap in GAPS:
            geometry = _geometry_row(record_id, metadata[record_id], gap)
            geometry_rows.append(geometry["row"])
            geometry_by_key[(record_id, gap)] = geometry
    for key in expected_by_unit:
        expected_by_unit[key].sort(key=int)
    denominators = {
        f"AN{an}": len({animal for animal, unit_an in expected_by_unit if unit_an == an})
        for an in (0, 1)
    }
    expected_denominators = protocol["cohort"]["fixed_animal_unit_denominators"]
    if denominators != expected_denominators:
        raise ValueError(f"fixed animal×AN denominators differ: {denominators}")
    if len(metadata) != 20 or len(expected_by_unit) != 19:
        raise ValueError("frozen primary20 cohort unit count mismatch")

    return {
        "protocol": protocol,
        "source": source,
        "plan": plan,
        "record_ids": record_ids,
        "metadata": metadata,
        "expected_by_unit": expected_by_unit,
        "geometry_by_key": geometry_by_key,
        "geometry_rows": geometry_rows,
        "static_paths": static_paths,
        "manifest_by_id": manifest_by_id,
        "provenance_hashes": {relative: sha256_file(path) for relative, path in static_paths.items()},
    }


def _cycle_bounds(first_frame: float, half_period_frames: float,
                  cycle_interval: tuple[int, int]) -> list[list[int]]:
    def boundary(k: int) -> int:
        return math.floor(first_frame + 2 * k * half_period_frames)

    start, stop = cycle_interval
    return [[boundary(k), boundary(k + 1)] for k in range(start, stop)]


def _center(bounds: list[int]) -> Fraction:
    return Fraction(bounds[0] + bounds[1] - 1, 2)


def _coefficients(centers: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    c1, c2, c3 = centers
    return (c3 - c2, c1 - c3, c2 - c1)


def _geometry_row(record_id: str, meta: dict[str, Any], gap: int) -> dict[str, Any]:
    n_cycles = meta["N"]
    past_cycles = (n_cycles - 6 - gap, n_cycles - 3 - gap)
    gap_cycles = (n_cycles - 3 - gap, n_cycles - 3)
    future_cycles = (n_cycles - 3, n_cycles)
    if (past_cycles[1] != gap_cycles[0] or gap_cycles[1] != future_cycles[0]
            or past_cycles[1] - past_cycles[0] != 3
            or gap_cycles[1] - gap_cycles[0] != gap
            or future_cycles[1] - future_cycles[0] != 3):
        raise ValueError(f"invalid frozen cycle intervals for record {record_id}, gap {gap}")
    p_bounds = _cycle_bounds(meta["first_frame"], meta["half_period_frames"], past_cycles)
    g_bounds = _cycle_bounds(meta["first_frame"], meta["half_period_frames"], gap_cycles)
    f_bounds = _cycle_bounds(meta["first_frame"], meta["half_period_frames"], future_cycles)
    all_bounds = p_bounds + g_bounds + f_bounds
    if any(start < 0 or stop > meta["frames"] or start >= stop for start, stop in all_bounds):
        raise ValueError(f"cycle frame bounds outside signal for record {record_id}, gap {gap}")
    p_centers = tuple(_center(bounds) for bounds in p_bounds)
    f_centers = tuple(_center(bounds) for bounds in f_bounds)
    p_b = _coefficients(p_centers)  # type: ignore[arg-type]
    f_b = _coefficients(f_centers)  # type: ignore[arg-type]
    for centers, coefficients in ((p_centers, p_b), (f_centers, f_b)):
        if sum(coefficients, Fraction(0)) != 0 or sum(
            (b * center for b, center in zip(coefficients, centers)), Fraction(0)
        ) != 0:
            raise ValueError("affine-invariant coefficient identity failed")
    frame_row = {
        "record_id": record_id,
        "animal": meta["animal"],
        "anesthesia": meta["anesthesia"],
        "gap_cycles": gap,
        "N": n_cycles,
        "first_frame": meta["first_frame"],
        "half_period_frames": meta["half_period_frames"],
        "past_cycles": list(past_cycles),
        "gap_cycles_interval": list(gap_cycles),
        "future_cycles": list(future_cycles),
        "past_frame_bounds": p_bounds,
        "gap_frame_bounds": [g_bounds[0][0], g_bounds[-1][1]],
        "future_frame_bounds": f_bounds,
        "past_centers_exact": [fraction_text(c) for c in p_centers],
        "future_centers_exact": [fraction_text(c) for c in f_centers],
        "past_B_exact": [fraction_text(value) for value in p_b],
        "future_B_exact": [fraction_text(value) for value in f_b],
    }
    return {
        "row": frame_row,
        "past_bounds": p_bounds,
        "future_bounds": f_bounds,
        "past_centers": p_centers,
        "future_centers": f_centers,
        "past_B": p_b,
        "future_B": f_b,
    }


def _read_labels(path: Path, expected_count: int) -> list[str]:
    labels = path.read_text(encoding="utf-8").splitlines()
    if len(labels) != expected_count:
        raise ValueError(f"literal label line count mismatch in {path}: {len(labels)} != {expected_count}")
    if any(label == "" for label in labels) or len(set(labels)) != len(labels):
        raise ValueError(f"empty or duplicate literal label in {path}")
    return labels


def _frozen_code_hashes(context: dict[str, Any]) -> dict[str, str]:
    paths = context["static_paths"]
    return {
        relative: paths[relative] and sha256_file(paths[relative])
        for relative in (PROTOCOL_REL, SCHEMA_REL, RUN_CARD_REL, PRODUCER_REL, TEST_REL, CARD_REL)
    }


def freeze_source_identity() -> dict[str, Any]:
    """Hash source bytes and inspect array headers/IDs only; never index a Y sample."""
    receipt_path = repo_path(RECEIPT_REL)
    if receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing source identity receipt: {receipt_path}")
    context = _verify_static_inputs()
    import numpy as np

    source = context["source"]
    processed = source["processed_signal_contract"]
    source_by_id = {str(row["sample_id"]): row for row in source["records"]}
    record_receipts: list[dict[str, Any]] = []
    for record_id in context["record_ids"]:
        item = source_by_id[record_id]
        signal_rel = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels_rel = processed["labels_path_template"].replace("{sample_id}", record_id)
        signal_path = repo_path(signal_rel)
        labels_path = repo_path(labels_rel)
        signal_hash = verify_hash(signal_path, item["signal_sha256"], f"signal {record_id}")
        labels_hash = verify_hash(labels_path, item["labels_sha256"], f"literal IDs {record_id}")
        labels = _read_labels(labels_path, int(item["channels"]))
        array = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        if (array.dtype != np.dtype("float32") or array.ndim != 2
                or tuple(array.shape) != (len(labels), 6000)):
            raise ValueError(f"NPY header dtype/shape mismatch for record {record_id}")
        header = {"dtype": str(array.dtype), "shape": list(array.shape), "nbytes": int(array.nbytes)}
        del array
        record_receipts.append({
            "sample_id": record_id,
            "animal": context["metadata"][record_id]["animal"],
            "anesthesia": context["metadata"][record_id]["anesthesia"],
            "signal_path": signal_rel,
            "signal_sha256": signal_hash,
            "labels_path": labels_rel,
            "labels_sha256": labels_hash,
            "literal_labels_in_file_order": labels,
            "npy_header": header,
        })

    frozen_files = _frozen_code_hashes(context)
    receipt = {
        "schema": "toyoshima_invariant_direction_source_identity_receipt_v1",
        "status": "SOURCE_BYTES_IDS_HEADERS_AND_FRAME_GEOMETRY_FROZEN_NO_Y_VALUES_READ",
        "scope_note": "This receipt verifies byte identity, literal ID lines, NPY headers and metadata-derived geometry only; no array sample was indexed or summarized.",
        "protocol_path": PROTOCOL_REL,
        "protocol_sha256": frozen_files[PROTOCOL_REL],
        "result_schema_path": SCHEMA_REL,
        "result_schema_sha256": frozen_files[SCHEMA_REL],
        "historical_card_path": CARD_REL,
        "historical_card_sha256": frozen_files[CARD_REL],
        "frozen_files": frozen_files,
        "source_manifest_path": SOURCE_REL,
        "source_manifest_sha256": context["provenance_hashes"][SOURCE_REL],
        "window_plan_path": PLAN_REL,
        "window_plan_sha256": context["provenance_hashes"][PLAN_REL],
        "record_ids_in_order": list(context["record_ids"]),
        "record_receipts": record_receipts,
        "geometry_rows": context["geometry_rows"],
        "geometry_row_count": len(context["geometry_rows"]),
        "fixed_animal_an_denominators": context["protocol"]["cohort"]["fixed_animal_unit_denominators"],
    }
    serialized = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    with receipt_path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    return receipt


def _validate_source_identity_bindings(context: dict[str, Any], receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Bind every receipt identity claim back to the protocol-pinned source manifest."""
    if receipt.get("frozen_files") != _frozen_code_hashes(context):
        raise ValueError("source identity receipt frozen file hashes differ from current artifacts")
    if (receipt.get("source_manifest_path") != SOURCE_REL
            or receipt.get("source_manifest_sha256") != context["provenance_hashes"][SOURCE_REL]):
        raise ValueError("source identity receipt source manifest path/hash mismatch")
    if (receipt.get("window_plan_path") != PLAN_REL
            or receipt.get("window_plan_sha256") != context["provenance_hashes"][PLAN_REL]):
        raise ValueError("source identity receipt window plan path/hash mismatch")
    if receipt.get("record_ids_in_order") != list(context["record_ids"]):
        raise ValueError("source identity receipt record order mismatch")
    if receipt.get("geometry_rows") != context["geometry_rows"]:
        raise ValueError("metadata frame geometry differs from frozen source identity receipt")
    if receipt.get("geometry_row_count") != len(context["geometry_rows"]):
        raise ValueError("source identity receipt geometry row count mismatch")
    if receipt.get("fixed_animal_an_denominators") != context["protocol"]["cohort"][
        "fixed_animal_unit_denominators"
    ]:
        raise ValueError("source identity receipt fixed denominators mismatch")

    frozen_files = receipt.get("frozen_files", {})
    original_bindings = (
        ("protocol_path", "protocol_sha256", PROTOCOL_REL),
        ("result_schema_path", "result_schema_sha256", SCHEMA_REL),
        ("historical_card_path", "historical_card_sha256", CARD_REL),
    )
    for path_field, hash_field, expected_path in original_bindings:
        if (receipt.get(path_field) != expected_path
                or receipt.get(hash_field) != frozen_files.get(expected_path)):
            raise ValueError(f"source identity receipt original {expected_path} lineage mismatch")

    source = context["source"]
    processed = source["processed_signal_contract"]
    source_by_id = {str(row["sample_id"]): row for row in source["records"]}
    receipt_records = receipt.get("record_receipts")
    if not isinstance(receipt_records, list) or [
        str(row.get("sample_id")) for row in receipt_records
    ] != list(context["record_ids"]):
        raise ValueError("source identity receipt paired record rows/order mismatch")
    receipt_by_id = {str(row["sample_id"]): row for row in receipt_records}
    if set(receipt_by_id) != set(context["record_ids"]):
        raise ValueError("source identity receipt does not bind all primary20 records")

    for record_id in context["record_ids"]:
        source_item = source_by_id[record_id]
        receipt_item = receipt_by_id[record_id]
        signal_rel = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels_rel = processed["labels_path_template"].replace("{sample_id}", record_id)
        if (receipt_item.get("signal_path") != signal_rel
                or receipt_item.get("labels_path") != labels_rel
                or receipt_item.get("signal_sha256") != source_item["signal_sha256"]
                or receipt_item.get("labels_sha256") != source_item["labels_sha256"]):
            raise ValueError(f"source identity receipt record path/hash differs from manifest for {record_id}")
        meta = context["metadata"][record_id]
        if (receipt_item.get("animal") != meta["animal"]
                or receipt_item.get("anesthesia") != meta["anesthesia"]):
            raise ValueError(f"source identity receipt animal/AN mismatch for {record_id}")
        expected_channels = int(source_item["channels"])
        expected_header = {
            "dtype": "float32",
            "shape": [expected_channels, 6000],
            "nbytes": expected_channels * 6000 * 4,
        }
        if receipt_item.get("npy_header") != expected_header:
            raise ValueError(f"source identity receipt NPY header differs from manifest for {record_id}")
        labels = receipt_item.get("literal_labels_in_file_order")
        if (not isinstance(labels, list) or len(labels) != expected_channels
                or any(not isinstance(label, str) or label == "" for label in labels)
                or len(set(labels)) != len(labels)):
            raise ValueError(f"source identity receipt literal ID lines invalid for {record_id}")
    return receipt_by_id

def _verify_source_identity_receipt(context: dict[str, Any]) -> dict[str, Any]:
    receipt_path = repo_path(RECEIPT_REL)
    receipt = read_json(receipt_path)
    if (receipt.get("schema") != "toyoshima_invariant_direction_source_identity_receipt_v1"
            or receipt.get("status") != "SOURCE_BYTES_IDS_HEADERS_AND_FRAME_GEOMETRY_FROZEN_NO_Y_VALUES_READ"):
        raise ValueError("source identity receipt schema/status mismatch")
    receipt_by_id = _validate_source_identity_bindings(context, receipt)

    source = context["source"]
    processed = source["processed_signal_contract"]
    source_by_id = {str(row["sample_id"]): row for row in source["records"]}
    import numpy as np

    for record_id in context["record_ids"]:
        item = receipt_by_id[record_id]
        source_item = source_by_id[record_id]
        signal_rel = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels_rel = processed["labels_path_template"].replace("{sample_id}", record_id)
        verify_hash(repo_path(signal_rel), source_item["signal_sha256"], f"signal {record_id}")
        verify_hash(repo_path(labels_rel), source_item["labels_sha256"], f"literal IDs {record_id}")
        labels = _read_labels(repo_path(labels_rel), int(source_item["channels"]))
        if labels != item["literal_labels_in_file_order"]:
            raise ValueError(f"literal ID lines changed after source freeze for record {record_id}")
        array = np.load(repo_path(signal_rel), mmap_mode="r", allow_pickle=False)
        actual_header = {"dtype": str(array.dtype), "shape": list(array.shape), "nbytes": int(array.nbytes)}
        del array
        if actual_header != item["npy_header"]:
            raise ValueError(f"NPY header changed after source freeze for record {record_id}")
    return receipt


def _exact_cycle_mean(values: Any) -> Fraction:
    total = Fraction(0)
    for value in values:
        total += Fraction.from_float(float(value))
    return total / len(values)


def _block_direction(series: Any, cycle_bounds: list[list[int]],
                     coefficients: tuple[Fraction, Fraction, Fraction]
                     ) -> tuple[list[int], Fraction | None]:
    import numpy as np

    counts: list[int] = []
    means: list[Fraction] = []
    all_finite = True
    for start, stop in cycle_bounds:
        values = series[start:stop]
        finite = np.isfinite(values)
        count = int(np.count_nonzero(finite))
        counts.append(count)
        if count != stop - start:
            all_finite = False
            means.append(Fraction(0))
        else:
            means.append(_exact_cycle_mean(values))
    if not all_finite:
        return counts, None
    value = sum((b * mean for b, mean in zip(coefficients, means)), Fraction(0))
    return counts, value


def extract_feature_rows(context: dict[str, Any]) -> list[dict[str, Any]]:
    """Read signal values after the caller has passed the explicit scored-phase gate."""
    import numpy as np

    source = context["source"]
    processed = source["processed_signal_contract"]
    source_by_id = {str(row["sample_id"]): row for row in source["records"]}
    feature_rows: list[dict[str, Any]] = []
    for record_id in context["record_ids"]:
        item = source_by_id[record_id]
        labels_rel = processed["labels_path_template"].replace("{sample_id}", record_id)
        signal_rel = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels = _read_labels(repo_path(labels_rel), int(item["channels"]))
        label_index = {label: index for index, label in enumerate(labels)}
        array = np.load(repo_path(signal_rel), mmap_mode="r", allow_pickle=False)
        if (array.dtype != np.dtype("float32") or array.ndim != 2
                or tuple(array.shape) != (len(labels), 6000)):
            raise ValueError(f"signal reader header mismatch for record {record_id}")
        meta = context["metadata"][record_id]
        for neuron in CHANNELS:
            for gap in GAPS:
                geometry = context["geometry_by_key"][(record_id, gap)]
                feature_id = f"{record_id}|{neuron}|gap={gap}"
                if neuron not in label_index:
                    feature_rows.append({
                        "feature_row_id": feature_id,
                        "record_id": record_id,
                        "animal": meta["animal"],
                        "anesthesia": meta["anesthesia"],
                        "neuron": neuron,
                        "gap_cycles": gap,
                        "past_frame_bounds": geometry["past_bounds"],
                        "future_frame_bounds": geometry["future_bounds"],
                        "past_cycle_finite_counts": None,
                        "future_cycle_finite_counts": None,
                        "status": "missing_label",
                        "past_U_exact": None,
                        "past_U_value": None,
                        "past_sign": None,
                        "future_U_exact": None,
                        "future_U_value": None,
                        "future_sign": None,
                    })
                    continue
                series = array[label_index[neuron], :]
                past_counts, past_u = _block_direction(series, geometry["past_bounds"], geometry["past_B"])
                future_counts, future_u = _block_direction(series, geometry["future_bounds"], geometry["future_B"])
                past_ok = past_u is not None
                future_ok = future_u is not None
                if past_ok and future_ok:
                    status = "ok"
                elif not past_ok and not future_ok:
                    status = "nonfinite_past_and_future_support"
                elif not past_ok:
                    status = "nonfinite_past_support"
                else:
                    status = "nonfinite_future_support"
                feature_rows.append({
                    "feature_row_id": feature_id,
                    "record_id": record_id,
                    "animal": meta["animal"],
                    "anesthesia": meta["anesthesia"],
                    "neuron": neuron,
                    "gap_cycles": gap,
                    "past_frame_bounds": geometry["past_bounds"],
                    "future_frame_bounds": geometry["future_bounds"],
                    "past_cycle_finite_counts": past_counts,
                    "future_cycle_finite_counts": future_counts,
                    "status": status,
                    "past_U_exact": None if past_u is None else fraction_text(past_u),
                    "past_U_value": None if past_u is None else float(past_u),
                    "past_sign": None if past_u is None else _sign(past_u),
                    "future_U_exact": None if future_u is None else fraction_text(future_u),
                    "future_U_value": None if future_u is None else float(future_u),
                    "future_sign": None if future_u is None else _sign(future_u),
                })
        del array
    if len(feature_rows) != 160:
        raise ValueError(f"unexpected feature row count: {len(feature_rows)}")
    return feature_rows


def _zero_class_map() -> dict[str, Fraction]:
    return {str(value): Fraction(0) for value in CLASSES}


def _fraction_class_map(values: dict[str, Fraction] | None) -> dict[str, Any] | None:
    return None if values is None else {key: rational_object(values[key]) for key in ("-1", "0", "1")}


def _unit_feature_ok(row: dict[str, Any]) -> bool:
    return row["status"] == "ok" and row["past_sign"] is not None and row["future_sign"] is not None


def build_source_fold(target_animal: str, anesthesia: int, neuron: str, gap: int,
                      context: dict[str, Any], feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
                      requested: bool) -> dict[str, Any]:
    fold_id = f"animal={target_animal}|AN={anesthesia}|neuron={neuron}|gap={gap}"
    heldout_records = sorted(
        (record_id for record_id in context["record_ids"]
         if context["metadata"][record_id]["animal"] == target_animal), key=int
    )
    zeros = _zero_class_map()
    if not requested:
        zero_mass = {str(p): {str(f): rational_object(Fraction(0)) for f in CLASSES} for p in CLASSES}
        zero_past = {key: rational_object(Fraction(0)) for key in ("-1", "0", "1")}
        return {
            "fold_id": fold_id,
            "animal": target_animal,
            "anesthesia": anesthesia,
            "neuron": neuron,
            "gap_cycles": gap,
            "fold_status": "not_requested_smoke",
            "requested": False,
            "heldout_record_ids_across_AN": heldout_records,
            "candidate_source_animals": [],
            "eligible_source_animals": [],
            "excluded_source_animals": [],
            "source_records": [],
            "n_source_animals": 0,
            "n_source_records": 0,
            "source_joint_mass": zero_mass,
            "source_past_mass": zero_past,
            "source_future_mass": dict(zero_past),
            "p0_future_probability": None,
            "p1_future_probability_given_past": {key: None for key in ("-1", "0", "1")},
        }

    expected_by_unit = context["expected_by_unit"]
    candidate_animals = sorted(
        (animal for animal, unit_an in expected_by_unit if unit_an == anesthesia and animal != target_animal),
        key=int,
    )
    eligible_animals: list[str] = []
    excluded: list[dict[str, Any]] = []
    eligible_records: list[dict[str, Any]] = []
    for donor in candidate_animals:
        record_ids = expected_by_unit[(donor, anesthesia)]
        donor_rows = [feature_by_key[(record_id, neuron, gap)] for record_id in record_ids]
        failures = [
            {"record_id": row["record_id"], "reasons": [row["status"]]}
            for row in donor_rows if not _unit_feature_ok(row)
        ]
        if failures:
            excluded.append({"animal": donor, "record_ids": list(record_ids), "failures": failures})
        else:
            eligible_animals.append(donor)
            eligible_records.extend(donor_rows)

    d_count = len(eligible_animals)
    source_rows: list[dict[str, Any]] = []
    joint = {str(p): _zero_class_map() for p in CLASSES}
    past_mass = _zero_class_map()
    future_mass = _zero_class_map()
    prior_probabilities: dict[str, Fraction] | None = None
    conditional_probabilities: dict[str, dict[str, Fraction] | None] = {
        key: None for key in ("-1", "0", "1")
    }
    if d_count:
        counts_by_animal = {
            animal: len(expected_by_unit[(animal, anesthesia)])
            for animal in eligible_animals
        }
        for feature in sorted(eligible_records, key=lambda row: (int(row["animal"]), int(row["record_id"]))):
            animal = feature["animal"]
            weight = Fraction(1, d_count * counts_by_animal[animal])
            p_class = str(feature["past_sign"])
            f_class = str(feature["future_sign"])
            joint[p_class][f_class] += weight
            past_mass[p_class] += weight
            future_mass[f_class] += weight
            source_rows.append({
                "record_id": feature["record_id"],
                "animal": animal,
                "weight": rational_object(weight),
                "past_sign": feature["past_sign"],
                "future_sign": feature["future_sign"],
                "feature_row_id": feature["feature_row_id"],
            })
        total_mass = sum(future_mass.values(), Fraction(0))
        if total_mass != 1:
            raise ValueError(f"source record weights do not sum to 1 for {fold_id}")
        prior_probabilities = {key: future_mass[key] / total_mass for key in ("-1", "0", "1")}
        for p_class in ("-1", "0", "1"):
            if past_mass[p_class] > 0:
                conditional_probabilities[p_class] = {
                    f_class: joint[p_class][f_class] / past_mass[p_class]
                    for f_class in ("-1", "0", "1")
                }

    return {
        "fold_id": fold_id,
        "animal": target_animal,
        "anesthesia": anesthesia,
        "neuron": neuron,
        "gap_cycles": gap,
        "fold_status": "computed" if d_count else "no_source_prior",
        "requested": True,
        "heldout_record_ids_across_AN": heldout_records,
        "candidate_source_animals": candidate_animals,
        "eligible_source_animals": eligible_animals,
        "excluded_source_animals": excluded,
        "source_records": source_rows,
        "n_source_animals": d_count,
        "n_source_records": len(source_rows),
        "source_joint_mass": {
            p: {f: rational_object(joint[p][f]) for f in ("-1", "0", "1")}
            for p in ("-1", "0", "1")
        },
        "source_past_mass": _fraction_class_map(past_mass),
        "source_future_mass": _fraction_class_map(future_mass),
        "p0_future_probability": _fraction_class_map(prior_probabilities),
        "p1_future_probability_given_past": {
            p: _fraction_class_map(conditional_probabilities[p])
            for p in ("-1", "0", "1")
        },
    }


def brier_score(probabilities: dict[str, Fraction], actual: int) -> Fraction:
    if actual not in CLASSES or set(probabilities) != {"-1", "0", "1"}:
        raise ValueError("Brier score requires all three frozen classes")
    if sum(probabilities.values(), Fraction(0)) != 1:
        raise ValueError("Brier probabilities do not sum to one")
    return sum(
        ((probabilities[str(value)] - Fraction(int(actual == value))) ** 2 for value in CLASSES),
        Fraction(0),
    )


def _read_fold_probabilities(value: dict[str, Any] | None) -> dict[str, Fraction] | None:
    if value is None:
        return None
    return {key: Fraction(value[key]["exact"]) for key in ("-1", "0", "1")}


def score_target_record(feature: dict[str, Any], fold: dict[str, Any]) -> dict[str, Any]:
    prior = _read_fold_probabilities(fold["p0_future_probability"])
    conditional_map = fold["p1_future_probability_given_past"]
    target_supported = _unit_feature_ok(feature)
    true_p = feature["past_sign"]
    true_f = feature["future_sign"]
    prior_score: Fraction | None = None
    conditional_score: Fraction | None = None
    conditional_probabilities: dict[str, Fraction] | None = None
    if not target_supported:
        conditional_status = "unsupported_target"
        target_status = feature["status"]
    elif prior is None:
        conditional_status = "no_source_prior"
        target_status = "supported"
    else:
        target_status = "supported"
        prior_score = brier_score(prior, int(true_f))
        conditional_value = conditional_map[str(true_p)]
        if conditional_value is None:
            conditional_status = "undefined_source_category"
        else:
            conditional_status = "defined"
            conditional_probabilities = _read_fold_probabilities(conditional_value)
            if conditional_probabilities is None:
                raise ValueError("defined source category lacks conditional probabilities")
            conditional_score = brier_score(conditional_probabilities, int(true_f))
    delta = None
    if prior_score is not None and conditional_score is not None:
        delta = conditional_score - prior_score
    return {
        "score_id": f"{feature['feature_row_id']}|score",
        "record_id": feature["record_id"],
        "animal": feature["animal"],
        "anesthesia": feature["anesthesia"],
        "neuron": feature["neuron"],
        "gap_cycles": feature["gap_cycles"],
        "feature_row_id": feature["feature_row_id"],
        "fold_id": fold["fold_id"],
        "target_status": target_status,
        "true_past_sign": true_p,
        "true_future_sign": true_f,
        "prior_probabilities": _fraction_class_map(prior),
        "conditional_probabilities": _fraction_class_map(conditional_probabilities),
        "conditional_status": conditional_status,
        "prior_brier_exact": None if prior_score is None else fraction_text(prior_score),
        "prior_brier_value": None if prior_score is None else float(prior_score),
        "conditional_brier_exact": None if conditional_score is None else fraction_text(conditional_score),
        "conditional_brier_value": None if conditional_score is None else float(conditional_score),
        "paired_delta_exact": None if delta is None else fraction_text(delta),
        "paired_delta_value": None if delta is None else float(delta),
    }


def score_target_records(context: dict[str, Any], feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
                         fold_by_key: dict[tuple[str, int, str, int], dict[str, Any]],
                         requested_animals: set[str]) -> list[dict[str, Any]]:
    record_rows: list[dict[str, Any]] = []
    for record_id in context["record_ids"]:
        meta = context["metadata"][record_id]
        if meta["animal"] not in requested_animals:
            continue
        for neuron in CHANNELS:
            for gap in GAPS:
                feature = feature_by_key[(record_id, neuron, gap)]
                fold = fold_by_key[(meta["animal"], meta["anesthesia"], neuron, gap)]
                record_rows.append(score_target_record(feature, fold))
    return record_rows


def _mean_fraction(values: list[Fraction]) -> Fraction:
    if not values:
        raise ValueError("cannot average an empty score list")
    return sum(values, Fraction(0)) / len(values)


def aggregate_target_unit(animal: str, anesthesia: int, neuron: str, gap: int,
                          expected_record_ids: list[str], requested: bool,
                          feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
                          record_row_by_key: dict[tuple[str, str, int], dict[str, Any]],
                          fold: dict[str, Any]) -> dict[str, Any]:
    score_ids: list[str] = []
    unit_status = "not_requested_smoke"
    defined_target_records = 0
    prior_unit: Fraction | None = None
    conditional_unit: Fraction | None = None
    paired_delta: Fraction | None = None
    if requested:
        record_rows = [record_row_by_key[(record_id, neuron, gap)] for record_id in expected_record_ids]
        score_ids = [row["score_id"] for row in record_rows]
        supported = all(
            _unit_feature_ok(feature_by_key[(record_id, neuron, gap)])
            for record_id in expected_record_ids
        )
        defined_target_records = sum(row["target_status"] == "supported" for row in record_rows)
        if not supported:
            unit_status = "unsupported_expected_repeat"
        elif fold["p0_future_probability"] is None:
            unit_status = "no_source_prior"
        else:
            prior_values = [_fraction_from_text(row["prior_brier_exact"]) for row in record_rows]
            if any(value is None for value in prior_values):
                raise ValueError("complete supported target unit lacks a source-prior score")
            prior_unit = _mean_fraction([value for value in prior_values if value is not None])
            category_missing = any(
                row["conditional_status"] == "undefined_source_category" for row in record_rows
            )
            if category_missing:
                unit_status = "undefined_source_category"
            else:
                conditional_values = [_fraction_from_text(row["conditional_brier_exact"]) for row in record_rows]
                if any(value is None for value in conditional_values):
                    raise ValueError("supported target unit lacks a defined conditional record score")
                conditional_unit = _mean_fraction(
                    [value for value in conditional_values if value is not None]
                )
                paired_delta = conditional_unit - prior_unit
                unit_status = "scored"
    return {
        "animal": animal,
        "anesthesia": anesthesia,
        "neuron": neuron,
        "gap_cycles": gap,
        "unit_id": f"animal={animal}|AN={anesthesia}|neuron={neuron}|gap={gap}",
        "requested": requested,
        "expected_record_ids": list(expected_record_ids),
        "record_score_ids": score_ids,
        "fold_id": fold["fold_id"],
        "status": unit_status,
        "n_expected_records": len(expected_record_ids),
        "defined_target_records": defined_target_records,
        "prior_brier_exact": None if prior_unit is None else fraction_text(prior_unit),
        "prior_brier_value": None if prior_unit is None else float(prior_unit),
        "conditional_brier_exact": None if conditional_unit is None else fraction_text(conditional_unit),
        "conditional_brier_value": None if conditional_unit is None else float(conditional_unit),
        "paired_delta_exact": None if paired_delta is None else fraction_text(paired_delta),
        "paired_delta_value": None if paired_delta is None else float(paired_delta),
    }


def aggregate_target_units(context: dict[str, Any], feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
                           record_row_by_key: dict[tuple[str, str, int], dict[str, Any]],
                           fold_by_key: dict[tuple[str, int, str, int], dict[str, Any]],
                           requested_animals: set[str]) -> list[dict[str, Any]]:
    unit_rows: list[dict[str, Any]] = []
    for (animal, anesthesia), expected_record_ids in sorted(
        context["expected_by_unit"].items(), key=lambda item: (item[0][1], int(item[0][0]))
    ):
        requested = animal in requested_animals
        for neuron in CHANNELS:
            for gap in GAPS:
                fold = fold_by_key[(animal, anesthesia, neuron, gap)]
                unit_rows.append(aggregate_target_unit(
                    animal, anesthesia, neuron, gap, expected_record_ids, requested,
                    feature_by_key, record_row_by_key, fold,
                ))
    return unit_rows


def _metric_summary(values: Iterable[Fraction]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {
            "n": 0,
            "median_exact": None,
            "median_value": None,
            "min_exact": None,
            "min_value": None,
            "max_exact": None,
            "max_value": None,
        }
    count = len(ordered)
    median_value = ordered[count // 2] if count % 2 else (ordered[count // 2 - 1] + ordered[count // 2]) / 2
    return {
        "n": count,
        "median_exact": fraction_text(median_value),
        "median_value": float(median_value),
        "min_exact": fraction_text(ordered[0]),
        "min_value": float(ordered[0]),
        "max_exact": fraction_text(ordered[-1]),
        "max_value": float(ordered[-1]),
    }


def build_stratum_summaries(unit_rows: list[dict[str, Any]], phase: str) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for anesthesia in (0, 1):
        expected_n = 11 if anesthesia == 0 else 8
        for neuron in CHANNELS:
            for gap in GAPS:
                fixed_rows = [row for row in unit_rows if row["anesthesia"] == anesthesia
                              and row["neuron"] == neuron and row["gap_cycles"] == gap]
                requested_rows = [row for row in fixed_rows if row["requested"]]
                paired = [row for row in requested_rows if row["paired_delta_exact"] is not None]
                prior_all = [row for row in requested_rows if row["prior_brier_exact"] is not None]
                status_counts = Counter(row["status"] for row in fixed_rows)
                requested_status_counts = Counter(row["status"] for row in requested_rows)
                delta_values = [Fraction(row["paired_delta_exact"]) for row in paired]
                prior_pair_values = [Fraction(row["prior_brier_exact"]) for row in paired]
                conditional_pair_values = [Fraction(row["conditional_brier_exact"]) for row in paired]
                prior_all_values = [Fraction(row["prior_brier_exact"]) for row in prior_all]
                sign_counts = Counter((value > 0) - (value < 0) for value in delta_values)
                summaries.append({
                    "anesthesia": anesthesia,
                    "neuron": neuron,
                    "gap_cycles": gap,
                    "expected_animal_n": expected_n,
                    "requested_animal_n": len(requested_rows),
                    "defined_paired_n": len(paired),
                    "prior_defined_n": len(prior_all),
                    "unit_status_counts": dict(sorted(status_counts.items())),
                    "requested_unit_status_counts": dict(sorted(requested_status_counts.items())),
                    "paired_delta_summary": _metric_summary(delta_values),
                    "paired_prior_brier_summary": _metric_summary(prior_pair_values),
                    "paired_conditional_brier_summary": _metric_summary(conditional_pair_values),
                    "prior_all_defined_brier_summary": _metric_summary(prior_all_values),
                    "paired_delta_sign_counts": {
                        "positive": sign_counts[1],
                        "negative": sign_counts[-1],
                        "zero": sign_counts[0],
                    },
                })
    return summaries


def _build_provenance(context: dict[str, Any], receipt_path: Path) -> dict[str, Any]:
    hashes = context["provenance_hashes"]
    receipt = read_json(receipt_path)
    source_record_hashes = [
        {
            "sample_id": row["sample_id"],
            "signal_path": row["signal_path"],
            "signal_sha256": row["signal_sha256"],
            "labels_path": row["labels_path"],
            "labels_sha256": row["labels_sha256"],
        }
        for row in receipt["record_receipts"]
    ]
    return {
        "protocol_path": PROTOCOL_REL,
        "protocol_sha256": hashes[PROTOCOL_REL],
        "result_schema_path": SCHEMA_REL,
        "result_schema_sha256": hashes[SCHEMA_REL],
        "historical_card_path": CARD_REL,
        "historical_card_sha256": hashes[CARD_REL],
        "source_manifest_path": SOURCE_REL,
        "source_manifest_sha256": hashes[SOURCE_REL],
        "signal_contract_path": CONTRACT_REL,
        "signal_contract_sha256": hashes[CONTRACT_REL],
        "profile_path": PROFILE_REL,
        "profile_sha256": hashes[PROFILE_REL],
        "record_manifest_path": RECORD_MANIFEST_REL,
        "record_manifest_sha256": hashes[RECORD_MANIFEST_REL],
        "window_plan_path": PLAN_REL,
        "window_plan_sha256": hashes[PLAN_REL],
        "source_identity_receipt_path": RECEIPT_REL,
        "source_identity_receipt_sha256": sha256_file(receipt_path),
        "source_record_hashes": source_record_hashes,
    }


def run_scored_phase(phase: str) -> dict[str, Any]:
    if phase not in ("smoke", "full"):
        raise ValueError("scored phase must be smoke or full")
    output_name = "smoke_results.json" if phase == "smoke" else "results.json"
    output_path = HERE / output_name
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing result: {output_path}")
    context = _verify_static_inputs()
    receipt_path = repo_path(RECEIPT_REL)
    _verify_source_identity_receipt(context)

    feature_rows = extract_feature_rows(context)
    feature_by_key = {
        (row["record_id"], row["neuron"], row["gap_cycles"]): row
        for row in feature_rows
    }
    requested_animals = set(context["protocol"]["cohort"]["smoke_target_animals"] if phase == "smoke"
                            else {meta["animal"] for meta in context["metadata"].values()})
    unit_keys = sorted(context["expected_by_unit"], key=lambda unit: (unit[1], int(unit[0])))
    fold_rows: list[dict[str, Any]] = []
    fold_by_key: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for animal, anesthesia in unit_keys:
        requested = animal in requested_animals
        for neuron in CHANNELS:
            for gap in GAPS:
                fold = build_source_fold(animal, anesthesia, neuron, gap, context, feature_by_key, requested)
                fold_rows.append(fold)
                fold_by_key[(animal, anesthesia, neuron, gap)] = fold

    record_rows = score_target_records(context, feature_by_key, fold_by_key, requested_animals)
    record_row_by_key = {
        (row["record_id"], row["neuron"], row["gap_cycles"]): row
        for row in record_rows
    }
    unit_rows = aggregate_target_units(
        context, feature_by_key, record_row_by_key, fold_by_key, requested_animals
    )
    summaries = build_stratum_summaries(unit_rows, phase)
    if (len(context["geometry_rows"]) != 40 or len(feature_rows) != 160
            or len(fold_rows) != 152 or len(unit_rows) != 152 or len(summaries) != 16):
        raise ValueError("fixed output row geometry/count contract failed")
    result = {
        "schema": "toyoshima_invariant_direction_results_v1",
        "status": "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED",
        "phase": phase,
        "explicit_go": True,
        "provenance": _build_provenance(context, receipt_path),
        "execution": {
            "phase": phase,
            "primary20_records_streamed": len(context["record_ids"]),
            "input_record_ids_streamed": list(context["record_ids"]),
            "requested_target_animals": sorted(requested_animals, key=int),
            "requested_target_an_units": sum(
                1 for animal, _ in context["expected_by_unit"] if animal in requested_animals
            ),
            "source_pool_complete": True,
            "geometry_row_count": len(context["geometry_rows"]),
            "feature_row_count": len(feature_rows),
            "source_fold_row_count": len(fold_rows),
            "record_row_count": len(record_rows),
            "animal_stratum_row_count": len(unit_rows),
            "stratum_summary_count": len(summaries),
            "scope_note": (
                "SMOKE_PARTIAL_TARGET_SCOPE; all records are features/donors, but target scores are limited to animals 1,15,17,23 and all their AN units/repeats."
                if phase == "smoke" else
                "FULL_FIXED_COHORT_SCOPE; all fixed animal×AN units are target-scored."
            ),
        },
        "geometry_rows": context["geometry_rows"],
        "feature_rows": feature_rows,
        "source_fold_rows": fold_rows,
        "record_rows": record_rows,
        "animal_stratum_rows": unit_rows,
        "stratum_summaries": summaries,
    }
    with output_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> int:
    _require_thread_caps()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "smoke", "full"), required=True)
    parser.add_argument("--go", action="store_true", help="required explicit director GO for scored extraction")
    args = parser.parse_args()
    if args.phase == "freeze":
        if args.go:
            parser.error("--go is not used for metadata-only source identity freeze")
        receipt = freeze_source_identity()
        print(json.dumps({
            "status": receipt["status"],
            "output": RECEIPT_REL,
            "record_count": len(receipt["record_receipts"]),
            "geometry_row_count": receipt["geometry_row_count"],
            "neural_sample_values_read": False,
        }, sort_keys=True))
        return 0
    if not args.go:
        parser.error("refusing to extract U/sign/probabilities/scores without explicit director --go")
    result = run_scored_phase(args.phase)
    statuses = {
        "feature_rows": dict(Counter(row["status"] for row in result["feature_rows"])),
        "unit_rows": dict(Counter(row["status"] for row in result["animal_stratum_rows"])),
    }
    print(json.dumps({
        "status": result["status"],
        "phase": result["phase"],
        "output": "smoke_results.json" if args.phase == "smoke" else "results.json",
        "counts": result["execution"],
        "support_status_counts": statuses,
    }, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

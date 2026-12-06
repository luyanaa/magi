#!/usr/bin/env python3
"""Independently reconstruct the frozen direction analysis after director GO.

This consumer deliberately does not import the producer. It decodes each finite
stored binary32 word into integer units of 2**-149, sums with Python integers,
and applies exact Fraction geometry/weights/scores. It writes only beneath this
file's audit directory and never emits raw signal samples.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

sys.dont_write_bytecode = True

_THREAD_CAPS = (
    "PYTHONDONTWRITEBYTECODE",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EXP = ROOT / "experiments" / "toyoshima_invariant_direction"
PROTOCOL_REL = "experiments/toyoshima_invariant_direction/protocol.json"
SCHEMA_REL = "experiments/toyoshima_invariant_direction/result_schema.json"
RUN_CARD_REL = "experiments/toyoshima_invariant_direction/RUN_CARD.zh-CN.md"
PRODUCER_REL = "experiments/toyoshima_invariant_direction/run_experiment.py"
TEST_REL = "experiments/toyoshima_invariant_direction/test_experiment.py"
CARD_REL = "experiments/toyoshima_dynamics_identifiability/NEXT_CARD.zh-CN.md"
SOURCE_REL = "experiments/toyoshima_observable_state/source_manifest.json"
CONTRACT_REL = "experiments/toyoshima_observable_state/data_contract/contract.json"
PROFILE_REL = "configs/data/c_elegans_salt.json"
MANIFEST_REL = "../data_ladder/c_elegans_salt/manifest.csv"
PLAN_REL = "experiments/toyoshima_state_recency_design/window_plan.json"
RECEIPT_REL = "experiments/toyoshima_invariant_direction/source_identity_receipt.json"
PRIMARY20 = ("1", "2", "4", "5", "6", "7", "9", "10", "11", "12",
             "13", "14", "15", "17", "18", "19", "20", "22", "23", "24")
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
GAPS = (1, 5)
CLASSES = (-1, 0, 1)
TOLERANCE = 1e-10


class AuditFailure(AssertionError):
    pass


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise AuditFailure(message)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    _need(isinstance(value, dict), f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_path(relative: str) -> Path:
    return (ROOT / relative).resolve()


def _text_fraction(value: Fraction) -> str:
    return str(value)


def _float_close(actual: Any, expected: float, path: str) -> None:
    _need(isinstance(actual, (int, float)) and not isinstance(actual, bool),
          f"{path}: expected finite numeric cross-check, got {actual!r}")
    actual_float = float(actual)
    _need(math.isfinite(actual_float), f"{path}: numeric cross-check is nonfinite")
    _need(math.isclose(actual_float, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE),
          f"{path}: numeric mismatch {actual_float!r} != {expected!r}")


def _compare(actual: Any, expected: Any, path: str) -> int:
    """Compare a JSON tree; Fraction leaves map to exact+numeric schema objects."""
    if isinstance(expected, Fraction):
        _need(isinstance(actual, dict) and set(actual) == {"exact", "value"},
              f"{path}: expected rational object")
        _need(actual["exact"] == _text_fraction(expected),
              f"{path}.exact: {actual['exact']!r} != {_text_fraction(expected)!r}")
        _float_close(actual["value"], float(expected), f"{path}.value")
        return 1
    if isinstance(expected, dict):
        _need(isinstance(actual, dict), f"{path}: expected object")
        _need(set(actual) == set(expected),
              f"{path}: object keys differ: {sorted(actual)} != {sorted(expected)}")
        return sum(_compare(actual[key], value, f"{path}.{key}")
                   for key, value in expected.items())
    if isinstance(expected, list):
        _need(isinstance(actual, list) and len(actual) == len(expected),
              f"{path}: list length differs")
        return sum(_compare(a, e, f"{path}[{i}]") for i, (a, e) in enumerate(zip(actual, expected)))
    if isinstance(expected, float):
        _float_close(actual, expected, path)
        return 1
    _need(actual == expected, f"{path}: {actual!r} != {expected!r}")
    return 1


def _validate_static_bindings(protocol: dict[str, Any]) -> dict[str, Path]:
    path_map = {
        PROTOCOL_REL: _repo_path(PROTOCOL_REL),
        SCHEMA_REL: _repo_path(SCHEMA_REL),
        RUN_CARD_REL: _repo_path(RUN_CARD_REL),
        PRODUCER_REL: _repo_path(PRODUCER_REL),
        TEST_REL: _repo_path(TEST_REL),
        CARD_REL: _repo_path(CARD_REL),
        SOURCE_REL: _repo_path(SOURCE_REL),
        CONTRACT_REL: _repo_path(CONTRACT_REL),
        PROFILE_REL: _repo_path(PROFILE_REL),
        MANIFEST_REL: _repo_path(MANIFEST_REL),
        PLAN_REL: _repo_path(PLAN_REL),
    }
    expected = {
        CARD_REL: protocol["design_reference"]["sha256"],
        SOURCE_REL: protocol["inputs"]["source_manifest"]["sha256"],
        CONTRACT_REL: protocol["inputs"]["signal_contract"]["sha256"],
        PROFILE_REL: protocol["inputs"]["active_profile"]["sha256"],
        MANIFEST_REL: protocol["inputs"]["record_manifest"]["sha256"],
        PLAN_REL: protocol["inputs"]["window_plan"]["sha256"],
    }
    for rel, digest in expected.items():
        _need(_sha256(path_map[rel]) == digest, f"frozen input hash mismatch: {rel}")
    return path_map


def _cycle_bounds(first_frame: float, half_period_frames: float,
                  interval: tuple[int, int]) -> list[list[int]]:
    lo, hi = interval
    return [[math.floor(first_frame + 2 * k * half_period_frames),
             math.floor(first_frame + 2 * (k + 1) * half_period_frames)]
            for k in range(lo, hi)]


def _center(bounds: list[int]) -> Fraction:
    return Fraction(bounds[0] + bounds[1] - 1, 2)


def _coefficients(centers: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    c1, c2, c3 = centers
    return c3 - c2, c1 - c3, c2 - c1


def _geometry(record_id: str, meta: dict[str, Any], gap: int) -> dict[str, Any]:
    n = meta["N"]
    past_cycles = (n - 6 - gap, n - 3 - gap)
    gap_cycles = (n - 3 - gap, n - 3)
    future_cycles = (n - 3, n)
    _need(past_cycles[1] == gap_cycles[0] and gap_cycles[1] == future_cycles[0],
          f"cycle chronology mismatch for {record_id}, gap {gap}")
    _need(past_cycles[1] - past_cycles[0] == 3 and gap_cycles[1] - gap_cycles[0] == gap
          and future_cycles[1] - future_cycles[0] == 3,
          f"cycle length mismatch for {record_id}, gap {gap}")
    past_bounds = _cycle_bounds(meta["first_frame"], meta["half_period_frames"], past_cycles)
    gap_bounds = _cycle_bounds(meta["first_frame"], meta["half_period_frames"], gap_cycles)
    future_bounds = _cycle_bounds(meta["first_frame"], meta["half_period_frames"], future_cycles)
    all_bounds = past_bounds + gap_bounds + future_bounds
    _need(all(start >= 0 and start < stop <= meta["frames"] for start, stop in all_bounds),
          f"frame support outside stored array for {record_id}, gap {gap}")
    past_centers = tuple(_center(pair) for pair in past_bounds)
    future_centers = tuple(_center(pair) for pair in future_bounds)
    past_b = _coefficients(past_centers)  # type: ignore[arg-type]
    future_b = _coefficients(future_centers)  # type: ignore[arg-type]
    for centers, coeffs in ((past_centers, past_b), (future_centers, future_b)):
        _need(sum(coeffs, Fraction(0)) == 0, "sum(B) identity failed")
        _need(sum((b * c for b, c in zip(coeffs, centers)), Fraction(0)) == 0,
              "sum(B*c) identity failed")
    row = {
        "record_id": record_id,
        "animal": meta["animal"],
        "anesthesia": meta["anesthesia"],
        "gap_cycles": gap,
        "N": n,
        "first_frame": meta["first_frame"],
        "half_period_frames": meta["half_period_frames"],
        "past_cycles": list(past_cycles),
        "gap_cycles_interval": list(gap_cycles),
        "future_cycles": list(future_cycles),
        "past_frame_bounds": past_bounds,
        "gap_frame_bounds": [gap_bounds[0][0], gap_bounds[-1][1]],
        "future_frame_bounds": future_bounds,
        "past_centers_exact": [_text_fraction(c) for c in past_centers],
        "future_centers_exact": [_text_fraction(c) for c in future_centers],
        "past_B_exact": [_text_fraction(v) for v in past_b],
        "future_B_exact": [_text_fraction(v) for v in future_b],
    }
    return {"row": row, "past_bounds": past_bounds, "future_bounds": future_bounds,
            "past_B": past_b, "future_B": future_b}


def _load_context() -> dict[str, Any]:
    protocol = _read_json(_repo_path(PROTOCOL_REL))
    _need(protocol.get("schema") == "toyoshima_invariant_direction_protocol_v1",
          "protocol schema mismatch")
    paths = _validate_static_bindings(protocol)
    source = _read_json(paths[SOURCE_REL])
    plan = _read_json(paths[PLAN_REL])
    with paths[MANIFEST_REL].open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))
    manifest = {str(row["sample_id"]): row for row in manifest_rows}
    _need(len(manifest) == len(manifest_rows), "duplicate source manifest sample IDs")
    plan_by_id = {str(row["sample_id"]): row for row in plan["records"]}
    _need(set(plan_by_id) == set(PRIMARY20), "window plan record set mismatch")
    source_by_id = {str(row["sample_id"]): row for row in source["records"]}
    _need(tuple(str(row["sample_id"]) for row in source["records"]) == PRIMARY20,
          "source manifest order mismatch")
    _need(set(source_by_id) == set(PRIMARY20), "source manifest cohort mismatch")
    metadata: dict[str, dict[str, Any]] = {}
    expected_by_unit: dict[tuple[str, int], list[str]] = defaultdict(list)
    geometries: dict[tuple[str, int], dict[str, Any]] = {}
    geometry_rows: list[dict[str, Any]] = []
    for record_id in PRIMARY20:
        _need(record_id in manifest, f"record manifest lacks {record_id}")
        row, plan_row = manifest[record_id], plan_by_id[record_id]
        animal, anesthesia = str(int(row["animal"])), int(row["anesthesia"])
        _need(animal == str(plan_row["animal"]) and anesthesia == int(plan_row["anesthesia"]),
              f"animal/AN metadata mismatch for {record_id}")
        frames = int(row["frames"])
        _need(frames == 6000 == int(plan_row["frames"]), f"frame count mismatch for {record_id}")
        first_frame = float(plan_row["first_frame"])
        half_period = float(plan_row["half_period_frames"])
        _need(math.isfinite(first_frame) and math.isfinite(half_period) and half_period > 0,
              f"invalid period metadata for {record_id}")
        n = math.floor((frames - first_frame) / (2 * half_period))
        _need(n == int(plan_row["N"]) and n >= 13, f"cycle-count mismatch for {record_id}")
        metadata[record_id] = {"animal": animal, "anesthesia": anesthesia, "frames": frames,
                               "first_frame": first_frame, "half_period_frames": half_period, "N": n}
        expected_by_unit[(animal, anesthesia)].append(record_id)
        for gap in GAPS:
            geometry = _geometry(record_id, metadata[record_id], gap)
            geometries[(record_id, gap)] = geometry
            geometry_rows.append(geometry["row"])
    for values in expected_by_unit.values():
        values.sort(key=int)
    expected_units = {0: 11, 1: 8}
    for anesthesia in (0, 1):
        actual = len({animal for animal, an in expected_by_unit if an == anesthesia})
        _need(actual == expected_units[anesthesia], f"AN{anesthesia} fixed denominator mismatch")
    _need(len(metadata) == 20 and len(expected_by_unit) == 19 and len(geometry_rows) == 40,
          "fixed cohort/geometry counts mismatch")
    receipt_path = _repo_path(RECEIPT_REL)
    receipt = _read_json(receipt_path)
    _need(receipt.get("status") == "SOURCE_BYTES_IDS_HEADERS_AND_FRAME_GEOMETRY_FROZEN_NO_Y_VALUES_READ",
          "source identity receipt status mismatch")
    _need(receipt.get("record_ids_in_order") == list(PRIMARY20), "source receipt order mismatch")
    receipt_by_id = {str(row["sample_id"]): row for row in receipt["record_receipts"]}
    _need(set(receipt_by_id) == set(PRIMARY20), "source receipt record set mismatch")
    _need(receipt.get("geometry_rows") == geometry_rows, "source receipt geometry differs independently")
    _need(receipt.get("geometry_row_count") == 40, "source receipt geometry count mismatch")
    source_manifest_hash = _sha256(paths[SOURCE_REL])
    window_plan_hash = _sha256(paths[PLAN_REL])
    _need(receipt.get("source_manifest_sha256") == source_manifest_hash,
          "source receipt is not bound to frozen source manifest")
    _need(receipt.get("window_plan_sha256") == window_plan_hash,
          "source receipt is not bound to frozen window plan")
    frozen_code_files = (PROTOCOL_REL, SCHEMA_REL, RUN_CARD_REL, PRODUCER_REL, TEST_REL, CARD_REL)
    frozen_files = receipt.get("frozen_files", {})
    for relative in frozen_code_files:
        _need(frozen_files.get(relative) == _sha256(_repo_path(relative)),
              f"source receipt does not bind current frozen code: {relative}")
    import numpy as np
    for record_id in PRIMARY20:
        _need(receipt_by_id[record_id]["animal"] == metadata[record_id]["animal"]
              and receipt_by_id[record_id]["anesthesia"] == metadata[record_id]["anesthesia"],
              f"source receipt animal/AN mismatch for {record_id}")
        item = source_by_id[record_id]
        header_array = np.load(_repo_path(
            source["processed_signal_contract"]["signal_path_template"].replace("{sample_id}", record_id)
        ), mmap_mode="r", allow_pickle=False)
        header = {"dtype": str(header_array.dtype), "shape": list(header_array.shape),
                  "nbytes": int(header_array.nbytes)}
        del header_array
        _need(header == receipt_by_id[record_id]["npy_header"]
              and header["dtype"] == "float32"
              and header["shape"] == [int(item["channels"]), 6000],
              f"source receipt NPY header mismatch for {record_id}")
    processed = source["processed_signal_contract"]
    labels_by_id: dict[str, list[str]] = {}
    for record_id in PRIMARY20:
        item, frozen = source_by_id[record_id], receipt_by_id[record_id]
        signal_rel = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels_rel = processed["labels_path_template"].replace("{sample_id}", record_id)
        _need(frozen["signal_path"] == signal_rel and frozen["labels_path"] == labels_rel,
              f"source receipt paths mismatch for {record_id}")
        _need(frozen["signal_sha256"] == item["signal_sha256"]
              and frozen["labels_sha256"] == item["labels_sha256"],
              f"source receipt hashes differ from frozen source manifest for {record_id}")
        signal_path, labels_path = _repo_path(signal_rel), _repo_path(labels_rel)
        _need(_sha256(signal_path) == item["signal_sha256"], f"signal source hash mismatch for {record_id}")
        _need(_sha256(labels_path) == item["labels_sha256"], f"literal-ID source hash mismatch for {record_id}")
        labels = labels_path.read_text(encoding="utf-8").splitlines()
        _need(labels == frozen["literal_labels_in_file_order"], f"literal ID lines changed for {record_id}")
        _need(len(labels) == int(item["channels"]) and len(labels) == len(set(labels)),
              f"literal ID count/uniqueness mismatch for {record_id}")
        labels_by_id[record_id] = labels
    return {"protocol": protocol, "source": source, "metadata": metadata,
            "expected_by_unit": dict(expected_by_unit), "geometries": geometries,
            "geometry_rows": geometry_rows, "source_by_id": source_by_id,
            "receipt": receipt, "receipt_by_id": receipt_by_id,
            "labels_by_id": labels_by_id, "paths": paths}


def _binary32_units(word: int) -> int | None:
    """Return finite binary32 as an integer multiple of 2**-149; None if nonfinite."""
    sign = -1 if word & 0x80000000 else 1
    exponent = (word >> 23) & 0xFF
    fraction = word & 0x7FFFFF
    if exponent == 0xFF:
        return None
    if exponent == 0:
        significand, shift = fraction, 0
    else:
        significand, shift = (1 << 23) | fraction, exponent - 1
    return sign * (significand << shift)


def _block_u(series: Any, cycle_bounds: list[list[int]],
             coefficients: tuple[Fraction, Fraction, Fraction]) -> tuple[list[int], Fraction | None]:
    import numpy as np

    _need(series.dtype == np.dtype("float32"), f"expected stored float32, found {series.dtype}")
    unsigned_dtype = np.dtype(series.dtype.str.replace("f", "u", 1))
    counts: list[int] = []
    sums: list[int] = []
    supported = True
    for start, stop in cycle_bounds:
        units = 0
        count = 0
        for raw in series[start:stop].view(unsigned_dtype):
            value = _binary32_units(int(raw))
            if value is None:
                supported = False
            else:
                units += value
                count += 1
        counts.append(count)
        sums.append(units)
    if not supported:
        return counts, None
    u_units = sum((b * Fraction(total, stop - start)
                   for b, total, (start, stop) in zip(coefficients, sums, cycle_bounds)),
                  Fraction(0))
    return counts, u_units / (1 << 149)


def _feature_rows(context: dict[str, Any]) -> list[dict[str, Any]]:
    import numpy as np

    rows: list[dict[str, Any]] = []
    source = context["source"]
    processed = source["processed_signal_contract"]
    for record_id in PRIMARY20:
        item = context["source_by_id"][record_id]
        signal_rel = processed["signal_path_template"].replace("{sample_id}", record_id)
        labels = context["labels_by_id"][record_id]
        label_index = {label: i for i, label in enumerate(labels)}
        array = np.load(_repo_path(signal_rel), mmap_mode="r", allow_pickle=False)
        _need(array.dtype == np.dtype("float32") and array.ndim == 2
              and tuple(array.shape) == (len(labels), 6000), f"signal header mismatch for {record_id}")
        meta = context["metadata"][record_id]
        for neuron in NEURONS:
            for gap in GAPS:
                geo = context["geometries"][(record_id, gap)]
                row_id = f"{record_id}|{neuron}|gap={gap}"
                common = {"feature_row_id": row_id, "record_id": record_id,
                          "animal": meta["animal"], "anesthesia": meta["anesthesia"],
                          "neuron": neuron, "gap_cycles": gap,
                          "past_frame_bounds": geo["past_bounds"],
                          "future_frame_bounds": geo["future_bounds"]}
                if neuron not in label_index:
                    rows.append({**common, "past_cycle_finite_counts": None,
                                 "future_cycle_finite_counts": None, "status": "missing_label",
                                 "past_U_exact": None, "past_U_value": None, "past_sign": None,
                                 "future_U_exact": None, "future_U_value": None, "future_sign": None})
                    continue
                series = array[label_index[neuron], :]
                pc, pu = _block_u(series, geo["past_bounds"], geo["past_B"])
                fc, fu = _block_u(series, geo["future_bounds"], geo["future_B"])
                past_ok, future_ok = pu is not None, fu is not None
                if past_ok and future_ok:
                    status = "ok"
                elif not past_ok and not future_ok:
                    status = "nonfinite_past_and_future_support"
                elif not past_ok:
                    status = "nonfinite_past_support"
                else:
                    status = "nonfinite_future_support"
                rows.append({**common, "past_cycle_finite_counts": pc,
                             "future_cycle_finite_counts": fc, "status": status,
                             "past_U_exact": None if pu is None else _text_fraction(pu),
                             "past_U_value": None if pu is None else float(pu),
                             "past_sign": None if pu is None else (pu > 0) - (pu < 0),
                             "future_U_exact": None if fu is None else _text_fraction(fu),
                             "future_U_value": None if fu is None else float(fu),
                             "future_sign": None if fu is None else (fu > 0) - (fu < 0)})
        del array
    _need(len(rows) == 160, "feature row count mismatch")
    return rows


def _rat_map(values: dict[str, Fraction] | None) -> dict[str, Any] | None:
    return None if values is None else {key: values[key] for key in ("-1", "0", "1")}


def _source_fold(target_animal: str, anesthesia: int, neuron: str, gap: int,
                 context: dict[str, Any], feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
                 requested: bool) -> dict[str, Any]:
    fold_id = f"animal={target_animal}|AN={anesthesia}|neuron={neuron}|gap={gap}"
    heldout = sorted((rid for rid in PRIMARY20 if context["metadata"][rid]["animal"] == target_animal), key=int)
    if not requested:
        zeros = {str(p): {str(f): Fraction(0) for f in CLASSES} for p in CLASSES}
        marginals = {str(cls): Fraction(0) for cls in CLASSES}
        return {
            "fold_id": fold_id, "animal": target_animal, "anesthesia": anesthesia,
            "neuron": neuron, "gap_cycles": gap, "fold_status": "not_requested_smoke",
            "requested": False, "heldout_record_ids_across_AN": heldout,
            "candidate_source_animals": [], "eligible_source_animals": [],
            "excluded_source_animals": [], "source_records": [],
            "n_source_animals": 0, "n_source_records": 0,
            "source_joint_mass": zeros, "source_past_mass": marginals,
            "source_future_mass": dict(marginals), "p0_future_probability": None,
            "p1_future_probability_given_past": {str(cls): None for cls in CLASSES},
        }
    candidates = sorted((animal for animal, an in context["expected_by_unit"]
                         if an == anesthesia and animal != target_animal), key=int)
    eligible: list[str] = []
    excluded: list[dict[str, Any]] = []
    source_features: list[dict[str, Any]] = []
    for donor in candidates:
        rids = context["expected_by_unit"][(donor, anesthesia)]
        donor_rows = [feature_by_key[(rid, neuron, gap)] for rid in rids]
        failures = [{"record_id": row["record_id"], "reasons": [row["status"]]}
                    for row in donor_rows if row["status"] != "ok"]
        if failures:
            excluded.append({"animal": donor, "record_ids": list(rids), "failures": failures})
        else:
            eligible.append(donor)
            source_features.extend(donor_rows)
    joint = {str(p): {str(f): Fraction(0) for f in CLASSES} for p in CLASSES}
    past_mass = {str(p): Fraction(0) for p in CLASSES}
    future_mass = {str(f): Fraction(0) for f in CLASSES}
    source_records: list[dict[str, Any]] = []
    d = len(eligible)
    if d:
        for feature in sorted(source_features, key=lambda r: (int(r["animal"]), int(r["record_id"]))):
            k = len(context["expected_by_unit"][(feature["animal"], anesthesia)])
            weight = Fraction(1, d * k)
            p, f = str(feature["past_sign"]), str(feature["future_sign"])
            joint[p][f] += weight
            past_mass[p] += weight
            future_mass[f] += weight
            source_records.append({"record_id": feature["record_id"], "animal": feature["animal"],
                                  "weight": weight, "past_sign": feature["past_sign"],
                                  "future_sign": feature["future_sign"],
                                  "feature_row_id": feature["feature_row_id"]})
        total = sum(future_mass.values(), Fraction(0))
        _need(total == 1, f"source joint mass does not sum to one for {fold_id}")
        prior = {key: future_mass[key] / total for key in ("-1", "0", "1")}
        conditional = {
            p: ({f: joint[p][f] / past_mass[p] for f in ("-1", "0", "1")}
                if past_mass[p] > 0 else None)
            for p in ("-1", "0", "1")
        }
        status = "computed"
    else:
        prior = None
        conditional = {key: None for key in ("-1", "0", "1")}
        status = "no_source_prior"
    return {
        "fold_id": fold_id, "animal": target_animal, "anesthesia": anesthesia,
        "neuron": neuron, "gap_cycles": gap, "fold_status": status, "requested": True,
        "heldout_record_ids_across_AN": heldout, "candidate_source_animals": candidates,
        "eligible_source_animals": eligible, "excluded_source_animals": excluded,
        "source_records": source_records, "n_source_animals": d,
        "n_source_records": len(source_records), "source_joint_mass": joint,
        "source_past_mass": past_mass, "source_future_mass": future_mass,
        "p0_future_probability": _rat_map(prior),
        "p1_future_probability_given_past": {key: _rat_map(conditional[key]) for key in ("-1", "0", "1")},
    }


def _brier(probabilities: dict[str, Fraction], actual: int) -> Fraction:
    _need(set(probabilities) == {"-1", "0", "1"} and sum(probabilities.values(), Fraction(0)) == 1,
          "invalid probability vector")
    return sum(((probabilities[str(cls)] - int(actual == cls)) ** 2 for cls in CLASSES), Fraction(0))


def _record_score(feature: dict[str, Any], fold: dict[str, Any]) -> dict[str, Any]:
    prior = fold["p0_future_probability"]
    conditional_map = fold["p1_future_probability_given_past"]
    supported = feature["status"] == "ok"
    true_p, true_f = feature["past_sign"], feature["future_sign"]
    prior_score: Fraction | None = None
    conditional_score: Fraction | None = None
    conditional_probabilities: dict[str, Fraction] | None = None
    if not supported:
        conditional_status, target_status = "unsupported_target", feature["status"]
    elif prior is None:
        conditional_status, target_status = "no_source_prior", "supported"
    else:
        target_status = "supported"
        prior_score = _brier(prior, int(true_f))
        row = conditional_map[str(true_p)]
        if row is None:
            conditional_status = "undefined_source_category"
        else:
            conditional_status = "defined"
            conditional_probabilities = row
            conditional_score = _brier(row, int(true_f))
    delta = None if prior_score is None or conditional_score is None else conditional_score - prior_score
    return {
        "score_id": f"{feature['feature_row_id']}|score", "record_id": feature["record_id"],
        "animal": feature["animal"], "anesthesia": feature["anesthesia"],
        "neuron": feature["neuron"], "gap_cycles": feature["gap_cycles"],
        "feature_row_id": feature["feature_row_id"], "fold_id": fold["fold_id"],
        "target_status": target_status, "true_past_sign": true_p, "true_future_sign": true_f,
        "prior_probabilities": prior, "conditional_probabilities": conditional_probabilities,
        "conditional_status": conditional_status,
        "prior_brier_exact": None if prior_score is None else _text_fraction(prior_score),
        "prior_brier_value": None if prior_score is None else float(prior_score),
        "conditional_brier_exact": None if conditional_score is None else _text_fraction(conditional_score),
        "conditional_brier_value": None if conditional_score is None else float(conditional_score),
        "paired_delta_exact": None if delta is None else _text_fraction(delta),
        "paired_delta_value": None if delta is None else float(delta),
    }


def _average(values: list[Fraction]) -> Fraction:
    _need(bool(values), "cannot average empty record score list")
    return sum(values, Fraction(0)) / len(values)


def _unit_row(animal: str, anesthesia: int, neuron: str, gap: int,
              rids: list[str], feature_by_key: dict[tuple[str, str, int], dict[str, Any]],
              score_by_key: dict[tuple[str, str, int], dict[str, Any]],
              fold: dict[str, Any], requested: bool) -> dict[str, Any]:
    if not requested:
        return {
            "animal": animal, "anesthesia": anesthesia, "neuron": neuron, "gap_cycles": gap,
            "unit_id": f"animal={animal}|AN={anesthesia}|neuron={neuron}|gap={gap}",
            "requested": False, "expected_record_ids": list(rids), "record_score_ids": [],
            "fold_id": fold["fold_id"], "status": "not_requested_smoke",
            "n_expected_records": len(rids), "defined_target_records": 0,
            "prior_brier_exact": None, "prior_brier_value": None,
            "conditional_brier_exact": None, "conditional_brier_value": None,
            "paired_delta_exact": None, "paired_delta_value": None,
        }
    scores = [score_by_key[(rid, neuron, gap)] for rid in rids]
    supported = all(feature_by_key[(rid, neuron, gap)]["status"] == "ok" for rid in rids)
    defined_records = sum(row["target_status"] == "supported" for row in scores)
    prior: Fraction | None = None
    conditional: Fraction | None = None
    delta: Fraction | None = None
    if not supported:
        status = "unsupported_expected_repeat"
    elif fold["p0_future_probability"] is None:
        status = "no_source_prior"
    else:
        prior_values = [Fraction(row["prior_brier_exact"]) for row in scores]
        prior = _average(prior_values)
        if any(row["conditional_status"] == "undefined_source_category" for row in scores):
            status = "undefined_source_category"
        else:
            conditional_values = [Fraction(row["conditional_brier_exact"]) for row in scores]
            conditional = _average(conditional_values)
            delta = conditional - prior
            status = "scored"
    return {
        "animal": animal, "anesthesia": anesthesia, "neuron": neuron, "gap_cycles": gap,
        "unit_id": f"animal={animal}|AN={anesthesia}|neuron={neuron}|gap={gap}",
        "requested": True, "expected_record_ids": list(rids),
        "record_score_ids": [row["score_id"] for row in scores], "fold_id": fold["fold_id"],
        "status": status, "n_expected_records": len(rids), "defined_target_records": defined_records,
        "prior_brier_exact": None if prior is None else _text_fraction(prior),
        "prior_brier_value": None if prior is None else float(prior),
        "conditional_brier_exact": None if conditional is None else _text_fraction(conditional),
        "conditional_brier_value": None if conditional is None else float(conditional),
        "paired_delta_exact": None if delta is None else _text_fraction(delta),
        "paired_delta_value": None if delta is None else float(delta),
    }


def _metric(values: list[Fraction]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {"n": 0, "median_exact": None, "median_value": None,
                "min_exact": None, "min_value": None, "max_exact": None, "max_value": None}
    n = len(ordered)
    median = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return {"n": n, "median_exact": _text_fraction(median), "median_value": float(median),
            "min_exact": _text_fraction(ordered[0]), "min_value": float(ordered[0]),
            "max_exact": _text_fraction(ordered[-1]), "max_value": float(ordered[-1])}


def _summary_rows(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for anesthesia in (0, 1):
        expected_n = 11 if anesthesia == 0 else 8
        for neuron in NEURONS:
            for gap in GAPS:
                fixed = [r for r in units if r["anesthesia"] == anesthesia
                         and r["neuron"] == neuron and r["gap_cycles"] == gap]
                requested_rows = [r for r in fixed if r["requested"]]
                paired = [r for r in requested_rows if r["paired_delta_exact"] is not None]
                prior_all = [r for r in requested_rows if r["prior_brier_exact"] is not None]
                deltas = [Fraction(r["paired_delta_exact"]) for r in paired]
                prior_pair = [Fraction(r["prior_brier_exact"]) for r in paired]
                cond_pair = [Fraction(r["conditional_brier_exact"]) for r in paired]
                prior_values = [Fraction(r["prior_brier_exact"]) for r in prior_all]
                signs = Counter((v > 0) - (v < 0) for v in deltas)
                result.append({
                    "anesthesia": anesthesia, "neuron": neuron, "gap_cycles": gap,
                    "expected_animal_n": expected_n, "requested_animal_n": len(requested_rows),
                    "defined_paired_n": len(paired), "prior_defined_n": len(prior_all),
                    "unit_status_counts": dict(sorted(Counter(r["status"] for r in fixed).items())),
                    "requested_unit_status_counts": dict(sorted(Counter(r["status"] for r in requested_rows).items())),
                    "paired_delta_summary": _metric(deltas),
                    "paired_prior_brier_summary": _metric(prior_pair),
                    "paired_conditional_brier_summary": _metric(cond_pair),
                    "prior_all_defined_brier_summary": _metric(prior_values),
                    "paired_delta_sign_counts": {"positive": signs[1], "negative": signs[-1], "zero": signs[0]},
                })
    return result

def _audit_repr(value: Any) -> Any:
    if isinstance(value, Fraction):
        return _text_fraction(value)
    if isinstance(value, dict):
        return {key: _audit_repr(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_audit_repr(item) for item in value]
    return value


def _audit_result(context: dict[str, Any], result: dict[str, Any], phase: str) -> dict[str, Any]:
    _need(phase in ("smoke", "full"), "invalid audit phase")
    _need(result.get("schema") == "toyoshima_invariant_direction_results_v1", "result schema mismatch")
    expected_status = "SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED"
    _need(result.get("phase") == phase and result.get("status") == expected_status
          and result.get("explicit_go") is True, f"expected authorized {phase} results")
    provenance = result.get("provenance", {})
    source_record_hashes = [
        {key: context["receipt_by_id"][record_id][key]
         for key in ("sample_id", "signal_path", "signal_sha256", "labels_path", "labels_sha256")}
        for record_id in PRIMARY20
    ]
    expected_provenance = {
        "protocol_path": PROTOCOL_REL, "protocol_sha256": _sha256(_repo_path(PROTOCOL_REL)),
        "result_schema_path": SCHEMA_REL, "result_schema_sha256": _sha256(_repo_path(SCHEMA_REL)),
        "historical_card_path": CARD_REL, "historical_card_sha256": _sha256(_repo_path(CARD_REL)),
        "source_manifest_path": SOURCE_REL, "source_manifest_sha256": _sha256(_repo_path(SOURCE_REL)),
        "signal_contract_path": CONTRACT_REL, "signal_contract_sha256": _sha256(_repo_path(CONTRACT_REL)),
        "profile_path": PROFILE_REL, "profile_sha256": _sha256(_repo_path(PROFILE_REL)),
        "record_manifest_path": MANIFEST_REL, "record_manifest_sha256": _sha256(_repo_path(MANIFEST_REL)),
        "window_plan_path": PLAN_REL, "window_plan_sha256": _sha256(_repo_path(PLAN_REL)),
        "source_identity_receipt_path": RECEIPT_REL,
        "source_identity_receipt_sha256": _sha256(_repo_path(RECEIPT_REL)),
        "source_record_hashes": source_record_hashes,
    }
    _compare(provenance, expected_provenance, "provenance")
    if phase == "smoke":
        requested_animals = set(context["protocol"]["cohort"]["smoke_target_animals"])
    else:
        requested_animals = {meta["animal"] for meta in context["metadata"].values()}
    requested_animal_list = sorted(requested_animals, key=int)
    requested_units = sum(animal in requested_animals for animal, _ in context["expected_by_unit"])
    requested_records = [rid for rid in PRIMARY20 if context["metadata"][rid]["animal"] in requested_animals]
    expected_record_rows = len(requested_records) * len(NEURONS) * len(GAPS)
    execution = result.get("execution", {})
    _need(execution.get("phase") == phase and execution.get("primary20_records_streamed") == 20
          and execution.get("input_record_ids_streamed") == list(PRIMARY20)
          and execution.get("requested_target_animals") == requested_animal_list
          and execution.get("requested_target_an_units") == requested_units
          and execution.get("source_pool_complete") is True
          and execution.get("geometry_row_count") == 40
          and execution.get("feature_row_count") == 160
          and execution.get("source_fold_row_count") == 152
          and execution.get("record_row_count") == expected_record_rows
          and execution.get("animal_stratum_row_count") == 152
          and execution.get("stratum_summary_count") == 16,
          f"{phase} execution metadata/count contract mismatch")
    _compare(result["geometry_rows"], context["geometry_rows"], "geometry_rows")
    feature_rows = _feature_rows(context)
    feature_by_key = {(r["record_id"], r["neuron"], r["gap_cycles"]): r for r in feature_rows}
    _need(len(feature_by_key) == 160, "duplicate independent feature keys")
    _compare(result["feature_rows"], feature_rows, "feature_rows")
    units_meta = sorted(context["expected_by_unit"], key=lambda item: (item[1], int(item[0])))
    folds: list[dict[str, Any]] = []
    fold_by_key: dict[tuple[str, int, str, int], dict[str, Any]] = {}
    for animal, anesthesia in units_meta:
        for neuron in NEURONS:
            for gap in GAPS:
                fold = _source_fold(animal, anesthesia, neuron, gap, context, feature_by_key,
                                    animal in requested_animals)
                folds.append(fold)
                fold_by_key[(animal, anesthesia, neuron, gap)] = fold
    _compare(result["source_fold_rows"], folds, "source_fold_rows")
    record_rows: list[dict[str, Any]] = []
    for record_id in PRIMARY20:
        meta = context["metadata"][record_id]
        if meta["animal"] not in requested_animals:
            continue
        for neuron in NEURONS:
            for gap in GAPS:
                feature = feature_by_key[(record_id, neuron, gap)]
                fold = fold_by_key[(meta["animal"], meta["anesthesia"], neuron, gap)]
                record_rows.append(_record_score(feature, fold))
    record_by_key = {(r["record_id"], r["neuron"], r["gap_cycles"]): r for r in record_rows}
    _compare(result["record_rows"], record_rows, "record_rows")
    units: list[dict[str, Any]] = []
    for animal, anesthesia in units_meta:
        rids = context["expected_by_unit"][(animal, anesthesia)]
        for neuron in NEURONS:
            for gap in GAPS:
                fold = fold_by_key[(animal, anesthesia, neuron, gap)]
                units.append(_unit_row(animal, anesthesia, neuron, gap, rids,
                                       feature_by_key, record_by_key, fold,
                                       animal in requested_animals))
    _compare(result["animal_stratum_rows"], units, "animal_stratum_rows")
    summaries = _summary_rows(units)
    _compare(result["stratum_summaries"], summaries, "stratum_summaries")
    _need(len(feature_rows) == 160 and len(folds) == 152 and len(record_rows) == expected_record_rows
          and len(units) == 152 and len(summaries) == 16, f"{phase} output row contract mismatch")
    producer_features = {r["feature_row_id"]: r for r in result["feature_rows"]}
    u_rows = []
    for audited in feature_rows:
        producer = producer_features[audited["feature_row_id"]]
        u_rows.append({
            "feature_row_id": audited["feature_row_id"],
            "audit_past_U_exact": audited["past_U_exact"],
            "producer_past_U_exact": producer["past_U_exact"],
            "past_U_exact_match": audited["past_U_exact"] == producer["past_U_exact"],
            "audit_past_sign": audited["past_sign"],
            "producer_past_sign": producer["past_sign"],
            "past_sign_match": audited["past_sign"] == producer["past_sign"],
            "audit_future_U_exact": audited["future_U_exact"],
            "producer_future_U_exact": producer["future_U_exact"],
            "future_U_exact_match": audited["future_U_exact"] == producer["future_U_exact"],
            "audit_future_sign": audited["future_sign"],
            "producer_future_sign": producer["future_sign"],
            "future_sign_match": audited["future_sign"] == producer["future_sign"],
            "audit_status": audited["status"],
            "producer_status": producer["status"],
            "status_match": audited["status"] == producer["status"],
        })
    fold_checks = [{
        "fold_id": fold["fold_id"],
        "candidate_source_animals": fold["candidate_source_animals"],
        "eligible_source_animals": fold["eligible_source_animals"],
        "excluded_source_animals": fold["excluded_source_animals"],
        "donor_records": [{
            "record_id": row["record_id"], "animal": row["animal"],
            "weight_exact": _text_fraction(row["weight"]),
            "past_sign": row["past_sign"], "future_sign": row["future_sign"],
        } for row in fold["source_records"]],
        "source_joint_mass_exact": _audit_repr(fold["source_joint_mass"]),
        "source_past_mass_exact": _audit_repr(fold["source_past_mass"]),
        "source_future_mass_exact": _audit_repr(fold["source_future_mass"]),
        "p0_exact": _audit_repr(fold["p0_future_probability"]),
        "p1_exact": _audit_repr(fold["p1_future_probability_given_past"]),
        "status": fold["fold_status"],
        "matches_independent_reconstruction": True,
    } for fold in folds]
    record_checks = [{
        "score_id": row["score_id"], "record_id": row["record_id"],
        "neuron": row["neuron"], "gap_cycles": row["gap_cycles"],
        "target_status": row["target_status"], "conditional_status": row["conditional_status"],
        "true_past_sign": row["true_past_sign"], "true_future_sign": row["true_future_sign"],
        "prior_probabilities_exact": _audit_repr(row["prior_probabilities"]),
        "conditional_probabilities_exact": _audit_repr(row["conditional_probabilities"]),
        "prior_brier_exact": row["prior_brier_exact"],
        "conditional_brier_exact": row["conditional_brier_exact"],
        "paired_delta_exact": row["paired_delta_exact"],
        "matches_independent_reconstruction": True,
    } for row in record_rows]
    unit_checks = [{
        "unit_id": row["unit_id"], "status": row["status"],
        "expected_record_ids": row["expected_record_ids"],
        "defined_target_records": row["defined_target_records"],
        "prior_brier_exact": row["prior_brier_exact"],
        "conditional_brier_exact": row["conditional_brier_exact"],
        "paired_delta_exact": row["paired_delta_exact"],
        "matches_independent_reconstruction": True,
    } for row in units]
    summary_checks = [{
        "anesthesia": row["anesthesia"], "neuron": row["neuron"],
        "gap_cycles": row["gap_cycles"], "expected_animal_n": row["expected_animal_n"],
        "requested_animal_n": row["requested_animal_n"], "defined_paired_n": row["defined_paired_n"],
        "prior_defined_n": row["prior_defined_n"],
        "unit_status_counts": row["unit_status_counts"],
        "paired_delta_summary": row["paired_delta_summary"],
        "paired_prior_brier_summary": row["paired_prior_brier_summary"],
        "paired_conditional_brier_summary": row["paired_conditional_brier_summary"],
        "prior_all_defined_brier_summary": row["prior_all_defined_brier_summary"],
        "paired_delta_sign_counts": row["paired_delta_sign_counts"],
        "matches_independent_reconstruction": True,
    } for row in summaries]
    status_counts = dict(sorted(Counter(r["status"] for r in feature_rows).items()))
    unit_status_counts = dict(sorted(Counter(r["status"] for r in units).items()))
    return {"phase": phase, "status": f"INDEPENDENT_{phase.upper()}_AUDIT_PASSED",
            "feature_row_count": len(feature_rows),
            "source_fold_row_count": len(folds), "record_row_count": len(record_rows),
            "animal_stratum_row_count": len(units), "stratum_summary_count": len(summaries),
            "requested_animals": requested_animal_list,
            "feature_status_counts": status_counts, "unit_status_counts": unit_status_counts,
            "exact_U_comparisons": u_rows,
            "donor_probability_score_status_summary_checks": {
                "source_fold_rows": fold_checks,
                "record_rows": record_checks,
                "animal_stratum_rows": unit_checks,
                "stratum_summaries": summary_checks,
                "numeric_crosscheck_tolerance_abs_rel": TOLERANCE,
            },
            "source_manifest_sha256": context["receipt"]["source_manifest_sha256"],
            "source_identity_receipt_sha256": _sha256(_repo_path(RECEIPT_REL)),
            "no_raw_Y_values_written": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--results", default=None,
                        help="producer result JSON; defaults to smoke_results.json or results.json")
    parser.add_argument("--go", action="store_true",
                        help="required director SMOKE GO to read stored Y samples and compare smoke results")
    parser.add_argument("--full-go", action="store_true",
                        help="required separate director FULL GO to read stored Y samples and compare full results")
    args = parser.parse_args()
    missing_caps = [name for name in _THREAD_CAPS if os.environ.get(name) != "1"]
    if missing_caps:
        parser.error("set all required thread caps to 1: " + ", ".join(missing_caps))
    if args.phase == "smoke" and not args.go:
        parser.error("refusing smoke extraction without explicit director SMOKE GO")
    if args.phase == "full" and not args.full_go:
        parser.error("refusing full extraction without separate explicit director FULL GO")
    context = _load_context()
    default_results = "smoke_results.json" if args.phase == "smoke" else "results.json"
    results_path = Path(args.results or (EXP / default_results)).resolve()
    _need(results_path.is_file(), f"producer results are missing: {results_path}")
    producer_result = _read_json(results_path)
    audit = _audit_result(context, producer_result, args.phase)
    output_path = HERE / f"independent_{args.phase}_audit.json"
    _need(not output_path.exists(), f"refusing to overwrite audit output: {output_path}")
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": audit["status"], "phase": args.phase,
                      "output": str(output_path),
                      "exact_U_rows": len(audit["exact_U_comparisons"]),
                      "source_fold_rows": audit["source_fold_row_count"],
                      "record_rows": audit["record_row_count"],
                      "unit_rows": audit["animal_stratum_row_count"],
                      "stratum_summaries": audit["stratum_summary_count"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

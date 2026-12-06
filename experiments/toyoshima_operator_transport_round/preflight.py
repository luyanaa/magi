"""Metadata-only preflight for the toyoshima operator-transport round.

This script inspects frozen pins, the accepted state cache, the accepted
predictive-state Card 3 results, and the frozen source plan.  It computes only
row/index/frame availability and structural weight sums.  It performs no
moments, no ridge fit, no lambda selection, no CV, no prediction, and no score.

It writes ``preflight.json`` next to itself (create-only unless --overwrite)
and exits nonzero if any hard metadata fact disagrees with the frozen inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_state_sufficiency import state_core
from experiments.toyoshima_temporal_order_round import card3 as temporal_card3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

TEMPORAL = ROOT / "experiments/toyoshima_temporal_order_round"
PREDICTIVE = ROOT / "experiments/toyoshima_predictive_state_round"
SUFFICIENCY = ROOT / "experiments/toyoshima_state_sufficiency"

PATHS = {
    "temporal_protocol": TEMPORAL / "protocol.json",
    "temporal_design": TEMPORAL / "DESIGN.zh-CN.md",
    "temporal_card3_results": TEMPORAL / "card3_results.json",
    "predictive_protocol": PREDICTIVE / "protocol.json",
    "predictive_card3_results": PREDICTIVE / "card3_results.json",
    "state_cache": PREDICTIVE / "card3_state_cache.json",
    "source_plan": SUFFICIENCY / "source_plan.json",
}
EXPECTED_SHA = {
    "temporal_protocol": "5d3c13d6b26b5835974c172c55bc8c18d9de59be82588385fd31f9c78a1516e2",
    "temporal_design": "912cbb2e59cf11c93a10e0b1a01d25f571bdc8a6e40fcc774ae47cc4d12cbaf5",
    "temporal_card3_results": "bd55b2d79ad6849aa1bb14f77de326bbc4d8c23a03e3fc8884ae801ece0a6605",
    "predictive_protocol": "dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb",
    "predictive_card3_results": "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    "state_cache": "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
    "source_plan": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
}
LITERAL_NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
EXPECTED_COUNTS = {
    "records": 20,
    "physical_animals": 17,
    "animal_an_units": 19,
    "anesthesia_neuron_strata": 8,
    "record_neuron_slots": 80,
    "present_record_neuron_slots": 65,
    "missing_record_neuron_slots": 15,
    "unit_slots": 76,
    "scored_units": 63,
    "unsupported_units": 13,
    "states": 230,
    "traces": 65,
    "trace_length_3": 36,
    "trace_length_4": 26,
    "trace_length_6": 3,
    "target_h1_rows": 165,
    "target_h2_rows": 100,
    "target_early_rows": 65,
    "target_late_rows": 65,
    "target_prefix_rows": 100,
    "source_early_rows_per_unit_sum": 569,
    "source_late_rows_per_unit_sum": 569,
    "source_prefix_rows_per_unit_sum": 895,
}
EXPECTED_NESTED_PINS = {
    "state_sufficiency_results": "3b26f37b2339d2a61b649b100314f009266b3a8489d174deb0f2bdbe0d092253",
    "history_ablation_results": "580c394829b39991e7fd9568b2d5d138d30c8c10c3ca85dae7cd2f253222eb72",
    "source_plan": "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
    "parent_protocol": "d026ab4f8ebd4936ff1031d59c8661d62811d7b75dc4af3c5d3db32c548f8917",
    "current_quadratic_results": "354ac5d9562314dfa7f29e1f2a9be3877b3a65b8bf635eeb9b8f71dd026d5762",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def add_check(rows: list[dict[str, Any]], failures: list[str], name: str, ok: bool, observed: Any, expected: Any) -> None:
    rows.append({"name": name, "ok": bool(ok), "observed": observed, "expected": expected})
    if not ok:
        failures.append(name)


def check_pins() -> dict[str, Any]:
    rows = []
    for name, path in PATHS.items():
        actual = sha256_file(path)
        rows.append(
            {
                "name": name,
                "path": str(path.relative_to(ROOT)),
                "expected_sha256": EXPECTED_SHA[name],
                "actual_sha256": actual,
                "present": path.is_file(),
                "matched": actual == EXPECTED_SHA[name],
            }
        )
    predictive_protocol = read_json(PATHS["predictive_protocol"])
    nested = []
    for name, entry in predictive_protocol["pinned_inputs"].items():
        path = core.project_path(str(entry["path"]))
        actual = sha256_file(path)
        nested.append(
            {
                "name": name,
                "path": str(entry["path"]),
                "expected_sha256": str(entry["sha256"]),
                "actual_sha256": actual,
                "matched": actual == str(entry["sha256"]),
            }
        )
    return {
        "files": rows,
        "file_count": len(rows),
        "files_matched": sum(row["matched"] for row in rows),
        "nested_prior_pins": nested,
        "nested_count": len(nested),
        "nested_matched": sum(row["matched"] for row in nested),
        "nested_names": sorted(row["name"] for row in nested),
        "all_matched": all(row["matched"] for row in rows) and all(row["matched"] for row in nested),
    }


def cycle_boundary(record: Mapping[str, Any], k: int) -> int:
    return int(state_core.cycle_boundary(float(record["first_frame"]), float(record["half_period_frames"]), k))


def expected_state_bounds(record: Mapping[str, Any], j: int) -> list[list[int]]:
    return [[cycle_boundary(record, k), cycle_boundary(record, k + 1)] for k in range(4 + 3 * j, 7 + 3 * j)]


def check_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    cohort = plan["cohort"]
    records = plan["records"]
    record_by_id = {str(record["sample_id"]): record for record in records}
    n_mismatches = []
    anchor_count_mismatches = []
    bounds_mismatches = []
    interval_mismatches = []
    anchor_index_mismatches = []
    anchor_total = 0
    for record in records:
        first = float(record["first_frame"])
        half = float(record["half_period_frames"])
        expected_n = int((int(record["frames"]) - first) // (2.0 * half))
        if int(record["N"]) != expected_n:
            n_mismatches.append((str(record["sample_id"]), int(record["N"]), expected_n))
        expected_anchors = int(record["N"]) - 12
        if int(record["anchor_count"]) != expected_anchors or len(record["anchors"]) != expected_anchors:
            anchor_count_mismatches.append((str(record["sample_id"]), int(record["anchor_count"]), len(record["anchors"]), expected_anchors))
        anchor_total += len(record["anchors"])
        for container_index, anchor in enumerate(record["anchors"]):
            index = int(anchor["anchor_index"])
            if index != container_index:
                anchor_index_mismatches.append((str(record["sample_id"]), container_index, index))
            for role, start in (("H", 4 + index), ("C", 7 + index), ("F", 10 + index)):
                observed = [[int(a), int(b)] for a, b in anchor[role]["cycle_frame_bounds"]]
                expected = [[cycle_boundary(record, k), cycle_boundary(record, k + 1)] for k in range(start, start + 3)]
                if observed != expected:
                    bounds_mismatches.append((str(record["sample_id"]), index, role))
                if [int(value) for value in anchor[role]["cycle_interval"]] != [start, start + 3]:
                    interval_mismatches.append((str(record["sample_id"]), index, role))
    present_slots = 0
    missing_slots = []
    for record in records:
        for neuron in LITERAL_NEURONS:
            spec = record["labels"]["literal_primary_rows"][neuron]
            if spec["status"] == "present":
                present_slots += 1
            else:
                missing_slots.append(
                    {
                        "record_id": str(record["sample_id"]),
                        "animal": str(record["animal"]),
                        "AN": int(record["anesthesia"]),
                        "neuron": neuron,
                        "status": str(spec["status"]),
                    }
                )
    stratum_rows = sorted({(int(record["anesthesia"]), neuron) for record in records for neuron in LITERAL_NEURONS})
    unit_23 = cohort["expected_record_repeats_by_animal_an"]["23|0"]
    return {
        "schema": plan["schema"],
        "status": plan["status"],
        "records": len(records),
        "record_ids": [str(record["sample_id"]) for record in records],
        "physical_animals": len({str(record["animal"]) for record in records}),
        "animal_an_units": len({(str(record["animal"]), int(record["anesthesia"])) for record in records}),
        "animal_an_units_declared": int(cohort["animal_an_units"]),
        "anesthesia_neuron_strata": len(stratum_rows),
        "record_neuron_slots": len(records) * len(LITERAL_NEURONS),
        "present_record_neuron_slots": present_slots,
        "missing_record_neuron_slots": len(missing_slots),
        "missing_slots": missing_slots,
        "record_anchor_count_declared": int(cohort["record_anchor_count"]),
        "record_anchor_count_observed": anchor_total,
        "unit_slots": int(cohort["animal_an_neuron_units"]),
        "literal_neurons": list(LITERAL_NEURONS),
        "record_label_counts": cohort["record_label_counts"],
        "expected_record_repeats_by_animal_an": cohort["expected_record_repeats_by_animal_an"],
        "animal_23_an_0_note": {
            "expected_records": list(unit_23),
            "record_23_ASER_label": record_by_id["23"]["labels"]["literal_primary_rows"]["ASER"]["status"],
            "record_24_ASER_label": record_by_id["24"]["labels"]["literal_primary_rows"]["ASER"]["status"],
            "record_23_ASER_present": record_by_id["23"]["labels"]["literal_primary_rows"]["ASER"]["status"] == "present",
            "record_24_ASER_present": record_by_id["24"]["labels"]["literal_primary_rows"]["ASER"]["status"] == "present",
            "available_ASER_records": sum(
                1
                for record_id in unit_23
                if record_by_id[str(record_id)]["labels"]["literal_primary_rows"]["ASER"]["status"] == "present"
            ),
            "note": "R(animal 23, AN 0, ASER) = 1, not 2; repeated records are not new animals.",
        },
        "geometry": {
            "cycle_count_formula": plan["geometry"]["cycle_count_formula"],
            "boundary_formula": plan["geometry"]["boundary_formula"],
            "cycle_interval_convention": plan["geometry"]["cycle_interval_convention"],
            "blocks": plan["geometry"]["blocks"],
            "anchor_total": anchor_total,
            "N_formula_mismatches": n_mismatches,
            "anchor_count_mismatches": anchor_count_mismatches,
            "anchor_index_mismatches": anchor_index_mismatches,
            "anchor_bounds_mismatches": bounds_mismatches,
            "anchor_interval_mismatches": interval_mismatches,
            "all_geometry_consistent": not (n_mismatches or anchor_count_mismatches or anchor_index_mismatches or bounds_mismatches or interval_mismatches),
        },
    }


def build_traces(cache: Mapping[str, Any]) -> dict[tuple[str, str], list[Mapping[str, Any]]]:
    traces: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for state in cache["states"]:
        if state.get("status") != "ready":
            continue
        traces[(str(state["record_id"]), str(state["neuron"]))].append(state)
    for values in traces.values():
        values.sort(key=lambda row: int(row["j"]))
    return dict(traces)


def check_cache(plan: Mapping[str, Any], cache: Mapping[str, Any], traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    bounds_mismatches = []
    role_mismatches = []
    identity_mismatches = []
    raw_mismatches = []
    non_ready = []
    non_contiguous = []
    length_mismatches = []
    frame_overflow = []
    frame_gaps = []
    trace_ids = []
    for (record_id, neuron), values in traces.items():
        record = record_by_id[record_id]
        if [int(state["j"]) for state in values] != list(range(len(values))):
            non_contiguous.append({"record_id": record_id, "neuron": neuron})
        expected_length = (int(record["N"]) - 7) // 3 + 1
        if len(values) != expected_length:
            length_mismatches.append({"record_id": record_id, "neuron": neuron, "observed": len(values), "expected": expected_length})
        if values[-1]["cycle_frame_bounds"][-1][1] > int(record["frames"]):
            frame_overflow.append({"record_id": record_id, "neuron": neuron})
        for left, right in zip(values, values[1:]):
            if left["cycle_frame_bounds"][-1][1] != right["cycle_frame_bounds"][0][0]:
                frame_gaps.append({"record_id": record_id, "neuron": neuron, "left_j": int(left["j"]), "right_j": int(right["j"])})
        for state in values:
            j = int(state["j"])
            expected_role = "H" if j == 0 else ("C" if j == 1 else "F")
            expected_anchor = 0 if j <= 1 else 3 * (j - 2)
            observed_bounds = [[int(a), int(b)] for a, b in state["cycle_frame_bounds"]]
            if observed_bounds != expected_state_bounds(record, j):
                bounds_mismatches.append({"trace_id": state.get("trace_id"), "j": j})
            expected_block_id = f"record={record_id}|anchor={expected_anchor}|neuron={neuron}|block={expected_role}"
            if str(state["block_role"]) != expected_role or str(state["block_id"]) != expected_block_id:
                role_mismatches.append({"trace_id": state.get("trace_id"), "j": j, "block_role": state["block_role"], "block_id": state["block_id"]})
            raw = state.get("raw")
            if raw is None or [float(raw[0]), float(raw[1]), float(raw[2])] != [float(state["psi"]), float(state["z_cos"]), float(state["z_sin"])]:
                raw_mismatches.append({"trace_id": state.get("trace_id"), "j": j})
            if int(state["animal"]) != int(record["animal"]) or int(state["AN"]) != int(record["anesthesia"]):
                identity_mismatches.append({"trace_id": state.get("trace_id"), "record_id": record_id})
            if str(state["trace_id"]) != f"record={record_id}|neuron={neuron}":
                trace_ids.append({"trace_id": state.get("trace_id"), "record_id": record_id, "neuron": neuron})
    non_ready = [state.get("block_id") for state in cache["states"] if state.get("status") != "ready"]
    non_ready = list(dict.fromkeys(non_ready))
    length_distribution = Counter(len(values) for values in traces.values())
    animal_ans = sorted({(str(state["animal"]), int(state["AN"])) for state in cache["states"]})
    plan_pins = {}
    for record in plan["records"]:
        plan_pins[(str(record["sample_id"]), "signal")] = str(record["signal"]["sha256"])
        plan_pins[(str(record["sample_id"]), "labels")] = str(record["labels"]["sha256"])
    pin_mismatches = [
        {
            "record_id": str(row["record_id"]),
            "kind": row["kind"],
            "cache_sha256": row["sha256"],
            "plan_sha256": plan_pins.get((str(row["record_id"]), str(row["kind"]))),
        }
        for row in cache["pins"]
        if plan_pins.get((str(row["record_id"]), str(row["kind"]))) != str(row["sha256"])
    ]
    observed_counts = {
        "states": len(cache["states"]),
        "ready_states": sum(1 for state in cache["states"] if state.get("status") == "ready"),
        "present_traces": len(traces),
        "unsupported_states": sum(1 for state in cache["states"] if state.get("status") != "ready"),
        "state_count_distribution": {str(key): value for key, value in sorted(length_distribution.items())},
    }
    cache_counts = cache.get("counts", {})
    count_mismatches = {
        key: {"cached": cache_counts.get(key), "observed": observed_counts[key]}
        for key in observed_counts
        if key in cache_counts and cache_counts.get(key) != observed_counts[key]
    }
    return {
        "path": str(PATHS["state_cache"].relative_to(ROOT)),
        "sha256": sha256_file(PATHS["state_cache"]),
        "schema": cache["schema"],
        "top_level_keys": sorted(cache.keys()),
        "state_keys": sorted(cache["states"][0].keys()),
        "cached_counts": cache.get("counts"),
        "observed_counts": observed_counts,
        "count_mismatches": count_mismatches,
        "trace_length_distribution": {str(key): value for key, value in sorted(length_distribution.items())},
        "trace_length_formula": "L = (N - 7) // 3 + 1 states per present record x neuron trace",
        "length_mismatches": length_mismatches,
        "animals": len({str(state["animal"]) for state in cache["states"]}),
        "animal_an_units": len(animal_ans),
        "animal_an_neuron_units_with_states": len({(str(state["animal"]), int(state["AN"]), str(state["neuron"])) for state in cache["states"]}),
        "anesthesia_neuron_strata": len({(int(state["AN"]), str(state["neuron"])) for state in cache["states"]}),
        "j_contiguous_mismatches": non_contiguous,
        "bounds_mismatch_count": len(bounds_mismatches),
        "bounds_mismatches": bounds_mismatches[:10],
        "role_mismatch_count": len(role_mismatches),
        "role_mismatches": role_mismatches[:10],
        "identity_mismatch_count": len(identity_mismatches),
        "raw_field_mismatch_count": len(raw_mismatches),
        "trace_id_mismatch_count": len(trace_ids),
        "non_ready_state_count": len(set(non_ready)),
        "frame_gap_count": len(frame_gaps),
        "frame_gaps": frame_gaps[:10],
        "frame_overflow_count": len(frame_overflow),
        "pins_count": len(cache["pins"]),
        "pins_matched_flag_count": sum(bool(row.get("matched")) for row in cache["pins"]),
        "pins_plan_cross_check_mismatches": pin_mismatches,
        "role_mapping": "j=0 -> H anchor 0; j=1 -> C anchor 0; j>=2 -> F anchor 3*(j-2); each state = cycles [4+3j, 7+3j)",
        "reusable_fields": {
            "identity": ["record_id", "animal", "AN", "neuron", "trace_id"],
            "state_index": ["j", "block_role", "block_id", "cycle_frame_bounds"],
            "state_value": ["psi", "z_cos", "z_sin", "raw (=[psi,z_cos,z_sin])", "cached_s2_exact"],
            "quality": ["status", "reason", "rms_abs_diff"],
        },
    }


def check_card3(plan: Mapping[str, Any], card3: Mapping[str, Any], traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    cohort = plan["cohort"]
    unit_rows = card3["unit_rows"]
    folds = card3["folds"]
    expected = cohort["expected_record_repeats_by_animal_an"]
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    present_mismatches = []
    donor_mismatches = []
    expected_mismatches = []
    fold_status_mismatches = []
    unit_status_mismatches = []
    target_pair_mismatches = []
    early_late_witness_missing = []
    target_h1 = 0
    target_h2 = 0
    for fold in folds:
        animal = str(fold["animal"])
        anesthesia = int(fold["AN"])
        neuron = str(fold["neuron"])
        records = tuple(str(value) for value in expected[f"{animal}|{anesthesia}"])
        pres = tuple(record for record in records if (record, neuron) in traces)
        if tuple(str(value) for value in fold["expected_record_ids"]) != records:
            expected_mismatches.append(fold["target_unit_id"])
        if tuple(str(value) for value in fold["present_record_ids"]) != pres:
            present_mismatches.append({"unit": fold["target_unit_id"], "observed": fold["present_record_ids"], "expected": list(pres)})
        donors = {}
        for key, candidate_records in expected.items():
            candidate, candidate_an = key.split("|")
            if int(candidate_an) != anesthesia or candidate == animal:
                continue
            available = [record for record in candidate_records if (record, neuron) in traces]
            if available:
                donors[candidate] = tuple(sorted(available, key=int))
        donors = dict(sorted(donors.items(), key=lambda item: int(item[0])))
        if [str(value) for value in fold["source_donors"]] != list(donors):
            donor_mismatches.append({"unit": fold["target_unit_id"], "observed": fold["source_donors"], "expected": list(donors)})
        derived_status = "scored" if pres else "unsupported_no_present_record"
        if str(fold["status"]) != derived_status:
            fold_status_mismatches.append({"unit": fold["target_unit_id"], "observed": fold["status"], "expected": derived_status})
        if str(fold["status"]) == "scored":
            h1_rows = [row for row in fold["target_pairs"] if int(row["horizon"]) == 1]
            h2_rows = [row for row in fold["target_pairs"] if int(row["horizon"]) == 2]
            target_h1 += len(h1_rows)
            target_h2 += len(h2_rows)
            computed_h1 = sum(len(traces[(record, neuron)]) - 1 for record in pres)
            computed_h2 = sum(len(traces[(record, neuron)]) - 2 for record in pres)
            if len(h1_rows) != computed_h1 or len(h2_rows) != computed_h2:
                target_pair_mismatches.append(
                    {"unit": fold["target_unit_id"], "h1": [len(h1_rows), computed_h1], "h2": [len(h2_rows), computed_h2]}
                )
            if dict(fold["target_pair_counts"]) != {"h1": computed_h1, "h2": computed_h2}:
                target_pair_mismatches.append({"unit": fold["target_unit_id"], "counts": fold["target_pair_counts"]})
            for record in pres:
                length = len(traces[(record, neuron)])
                h1_by_j = {int(row["j"]) for row in h1_rows if str(row["record_id"]) == record}
                if 0 not in h1_by_j or (length - 2) not in h1_by_j:
                    early_late_witness_missing.append({"unit": fold["target_unit_id"], "record_id": record, "L": length, "h1_j": sorted(h1_by_j)})
        for unit in unit_rows:
            if str(unit["target_unit_id"]) == str(fold["target_unit_id"]) and str(unit["status"]) != str(fold["status"]):
                unit_status_mismatches.append(unit["target_unit_id"])
    coverage = card3["coverage"]
    observed_coverage = {
        "animals": len({str(unit["animal"]) for unit in unit_rows}),
        "unit_slots": len(unit_rows),
        "scored_units": sum(1 for unit in unit_rows if str(unit["status"]) == "scored"),
        "unsupported_units": sum(1 for unit in unit_rows if str(unit["status"]) != "scored"),
        "present_traces": len(traces),
        "record_slots": len(plan["records"]) * len(LITERAL_NEURONS),
        "missing_label_traces": len(plan["records"]) * len(LITERAL_NEURONS) - len(traces),
        "target_h1_rows": target_h1,
        "target_h2_rows": target_h2,
    }
    coverage_keys = {
        "animals": "animals",
        "unit_slots": "unit_slots",
        "scored_units": "h1_scored_units",
        "present_traces": "present_traces",
        "record_slots": "record_slots",
        "missing_label_traces": "missing_label_traces",
    }
    coverage_mismatches = {
        key: {"declared": coverage.get(target), "observed": observed_coverage[key]}
        for key, target in coverage_keys.items()
        if coverage.get(target) != observed_coverage[key]
    }
    if coverage.get("target_pair_total", {}).get("h1") != target_h1:
        coverage_mismatches["target_pair_total.h1"] = {"declared": coverage.get("target_pair_total", {}).get("h1"), "observed": target_h1}
    if coverage.get("target_pair_total", {}).get("h2") != target_h2:
        coverage_mismatches["target_pair_total.h2"] = {"declared": coverage.get("target_pair_total", {}).get("h2"), "observed": target_h2}
    stratum_counts = Counter((int(fold["AN"]), str(fold["neuron"])) for fold in folds)
    return {
        "path": str(PATHS["predictive_card3_results"].relative_to(ROOT)),
        "sha256": sha256_file(PATHS["predictive_card3_results"]),
        "schema": card3["schema"],
        "top_level_keys": sorted(card3.keys()),
        "folds": len(folds),
        "unit_rows": len(unit_rows),
        "animals": observed_coverage["animals"],
        "anesthesia_neuron_strata": len(stratum_counts),
        "stratum_unit_counts": {f"AN={an}|{neuron}": count for (an, neuron), count in sorted(stratum_counts.items())},
        "status_counts": {str(key): value for key, value in sorted(Counter(str(unit["status"]) for unit in unit_rows).items())},
        "declared_coverage": coverage,
        "observed_coverage": observed_coverage,
        "coverage_mismatches": coverage_mismatches,
        "expected_record_mismatches": expected_mismatches,
        "present_record_mismatches": present_mismatches,
        "source_donor_mismatches": donor_mismatches,
        "fold_status_mismatches": fold_status_mismatches,
        "unit_status_mismatches": unit_status_mismatches,
        "target_pair_mismatches": target_pair_mismatches,
        "early_late_witness_missing": early_late_witness_missing,
        "early_late_witness_rule": "for every present record, accepted Card 3 h1 rows include j=0 (S0->S1) and j=L-2 (S_{L-2}->S_{L-1})",
        "note": "Accepted Card 3 values are read as frozen metadata/reference only; no fit, CV, prediction, or score is recomputed.",
    }


def build_unit_table(plan: Mapping[str, Any], card3: Mapping[str, Any], traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    expected = plan["cohort"]["expected_record_repeats_by_animal_an"]
    rows = []
    for unit in sorted(card3["unit_rows"], key=lambda row: (int(row["animal"]), int(row["AN"]), str(row["neuron"]))):
        animal = str(unit["animal"])
        anesthesia = int(unit["AN"])
        neuron = str(unit["neuron"])
        records = tuple(str(value) for value in expected[f"{animal}|{anesthesia}"])
        present = tuple(record for record in records if (record, neuron) in traces)
        missing = tuple(record for record in records if (record, neuron) not in traces)
        donors: dict[str, tuple[str, ...]] = {}
        for key, candidate_records in expected.items():
            candidate, candidate_an = key.split("|")
            if int(candidate_an) != anesthesia or candidate == animal:
                continue
            available = tuple(sorted((record for record in candidate_records if (record, neuron) in traces), key=int))
            if available:
                donors[candidate] = available
        donors = dict(sorted(donors.items(), key=lambda item: int(item[0])))
        donor_trace_count = sum(len(value) for value in donors.values())
        donor_lengths = [len(traces[(record, neuron)]) for value in donors.values() for record in value]
        target_lengths = [len(traces[(record, neuron)]) for record in present]
        target_early = len(present)
        target_late = len(present)
        target_prefix = sum(length - 2 for length in target_lengths)
        source_early = donor_trace_count
        source_late = donor_trace_count
        source_prefix = sum(length - 2 for length in donor_lengths)
        weight_early = sum(
            Fraction(len(records_for_donor), len(donors) * len(records_for_donor)) for records_for_donor in donors.values()
        )
        weight_prefix = sum(
            Fraction(1, len(donors) * len(records_for_donor) * (length - 2))
            for records_for_donor in donors.values()
            for length in (len(traces[(record, neuron)]) for record in records_for_donor)
            for _ in range(length - 2)
        )
        rows.append(
            {
                "target_unit_id": str(unit["target_unit_id"]),
                "animal": animal,
                "AN": anesthesia,
                "neuron": neuron,
                "status": str(unit["status"]),
                "expected_record_ids": list(records),
                "present_record_ids": list(present),
                "missing_record_ids": list(missing),
                "donor_animals": list(donors),
                "donor_record_counts": {donor: len(values) for donor, values in donors.items()},
                "D": len(donors),
                "source_record_count": sum(len(values) for values in donors.values()),
                "target_L": target_lengths,
                "source_L": donor_lengths,
                "target_rows": {
                    "early_S0_S1": target_early,
                    "late_Slast": target_late,
                    "prefix_j_ge_1": target_prefix,
                },
                "source_rows": {
                    "early_S0_S1": source_early,
                    "late_Slast": source_late,
                    "prefix_j_ge_1": source_prefix,
                },
                "source_weight_sum_early": float(weight_early),
                "source_weight_sum_prefix": float(weight_prefix),
                "source_weight_sums_unit": bool(weight_early == 1 and weight_prefix == 1),
                "zero_target_support": target_early == 0,
                "zero_source_support": source_early == 0,
            }
        )
    return rows


def build_trace_geometry(plan: Mapping[str, Any], traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    rows = []
    classification = Counter()
    for (record_id, neuron), values in sorted(traces.items(), key=lambda item: (int(item[0][0]), item[0][1])):
        record = record_by_id[record_id]
        length = len(values)
        indices = list(range(length))
        roles = ["H" if j == 0 else ("C" if j == 1 else "F") for j in indices]
        state_frames = [[int(state["cycle_frame_bounds"][0][0]), int(state["cycle_frame_bounds"][-1][1])] for state in values]
        early = {"indices": [0, 1], "frames": state_frames[0:2], "span": [state_frames[0][0], state_frames[1][1]]}
        late = {"indices": [length - 2, length - 1], "frames": state_frames[length - 2 : length], "span": [state_frames[length - 2][0], state_frames[length - 1][1]]}
        shares_state = length == 3
        disjoint = not shares_state
        skipped = max(0, length - 4)
        skipped_indices = list(range(2, length - 2)) if skipped else []
        skipped_frames = [state_frames[index] for index in skipped_indices]
        if shares_state:
            kind = "shared_state_S1"
        elif skipped:
            kind = "disjoint_with_gap"
        else:
            kind = "disjoint_adjacent"
        classification[kind] += 1
        rows.append(
            {
                "trace_id": str(values[0]["trace_id"]),
                "record_id": record_id,
                "animal": str(values[0]["animal"]),
                "AN": int(values[0]["AN"]),
                "neuron": neuron,
                "L": length,
                "j_values": indices,
                "block_roles": roles,
                "state_frame_spans": state_frames,
                "early": early,
                "late": late,
                "early_late": {
                    "shares_state": shares_state,
                    "shared_state_indices": [1] if shares_state else [],
                    "disjoint": disjoint,
                    "skipped_state_count": skipped,
                    "skipped_state_indices": skipped_indices,
                    "skipped_frame_spans": skipped_frames,
                    "kind": kind,
                },
            }
        )
    return {
        "cycle_formula": "state j covers cycles [4+3j, 7+3j); frames [b(4+3j), b(7+3j)) with b(k)=floor(first_frame+2*k*half_period_frames)",
        "early_rule": "S0 -> S1: state indices [0,1]",
        "late_rule": "S(L-2) -> S(L-1): last two state indices",
        "traces": len(rows),
        "trace_length_distribution": {str(key): value for key, value in sorted(Counter(row["L"] for row in rows).items())},
        "classification_counts": dict(sorted(classification.items())),
        "traces_with_early_and_late": sum(1 for row in rows if row["L"] >= 3),
        "L3_shared_state_traces": sum(1 for row in rows if row["L"] == 3),
        "disjoint_early_late_traces": sum(1 for row in rows if row["early_late"]["disjoint"]),
        "gap_traces": [row["trace_id"] for row in rows if row["early_late"]["skipped_state_count"] > 0],
        "gap_geometry_role": "availability metadata only; no subset model, mask, or scoring is planned or pre-committed by this preflight",
        "gap_support_analysis_authorized": False,
        "rows": rows,
    }


def check_prefix(unit_rows: Sequence[Mapping[str, Any]], traces: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    j_distribution = Counter()
    for values in traces.values():
        for j in range(1, len(values) - 1):
            j_distribution[j] += 1
    target_prefix = sum(int(row["target_rows"]["prefix_j_ge_1"]) for row in unit_rows)
    source_prefix = sum(int(row["source_rows"]["prefix_j_ge_1"]) for row in unit_rows)
    per_unit = [
        {
            "target_unit_id": row["target_unit_id"],
            "prefix_rows_target": int(row["target_rows"]["prefix_j_ge_1"]),
            "prefix_rows_source": int(row["source_rows"]["prefix_j_ge_1"]),
        }
        for row in unit_rows
    ]
    scored_rows = [row for row in unit_rows if row["status"] == "scored"]
    unsupported_rows = [row for row in unit_rows if row["status"] != "scored"]
    scored_source_prefix = sum(int(row["source_rows"]["prefix_j_ge_1"]) for row in scored_rows)
    unsupported_source_prefix = sum(int(row["source_rows"]["prefix_j_ge_1"]) for row in unsupported_rows)
    scored_target_prefix = sum(int(row["target_rows"]["prefix_j_ge_1"]) for row in scored_rows)
    return {
        "rule": "For each trace and each j in 1..L-2, one row has observed prefix states S0..Sj as features and target S_{j+1}; no future state beyond j+1 is used.",
        "target_rows_total": target_prefix,
        "target_rows_scored_63_slots": scored_target_prefix,
        "source_rows_per_unit_sum": {
            "scope_all_76_slots": source_prefix,
            "scope_scored_63_slots": scored_source_prefix,
            "scope_unsupported_13_slots": unsupported_source_prefix,
            "note": "Repeated source appearances across target-unit folds, not independent N; model cards fit only the 63 scored slots.",
        },
        "j_distribution": {str(key): value for key, value in sorted(j_distribution.items())},
        "per_unit": per_unit,
        "min_source_prefix_rows_per_unit": min(row["source_rows"]["prefix_j_ge_1"] for row in unit_rows),
        "max_source_prefix_rows_per_unit": max(row["source_rows"]["prefix_j_ge_1"] for row in unit_rows),
        "min_source_prefix_rows_per_scored_unit": min(row["source_rows"]["prefix_j_ge_1"] for row in scored_rows),
        "max_source_prefix_rows_per_scored_unit": max(row["source_rows"]["prefix_j_ge_1"] for row in scored_rows),
        "same_count_as_old_h2_not_same_rows": "100 equals the accepted s2<h2> distance-2 row count, but the prefix mask is the consecutive-transition h1 index set with j>=1 (j -> j+1), not the old j -> j+2 rows.",
        "covariance_or_lambda_fit_performed": False,
    }


def signature_rows(module: Any, module_name: str, names: Sequence[tuple[str, str]]) -> list[dict[str, Any]]:
    rows = []
    for name, purpose in names:
        function = getattr(module, name, None)
        rows.append(
            {
                "module": module_name,
                "name": name,
                "present": function is not None,
                "signature": str(inspect.signature(function)) if function is not None else None,
                "purpose": purpose,
            }
        )
    return rows


def interface_inventory() -> dict[str, Any]:
    core_rows = [
        ("weighted_state_moments", "weighted ddof=0 source moments for 3-D distinct state blocks; status ok/no_source_blocks/zero_or_invalid_scale"),
        ("fit_affine_ridge", "3-input x 3-output weighted affine ridge; Frobenius penalty on slopes; unpenalized intercept"),
        ("affine_predict", "apply a 3-input affine fit"),
        ("affine_rollout", "apply a 3-input affine fit twice"),
        ("choose_lambda", "six-cell complete-grid lambda guard; larger lambda wins exact ties"),
        ("weighted_loss", "Fraction-weighted loss aggregation across hierarchy members"),
        ("weighted_mean", "Fraction-weighted mean across hierarchy members"),
        ("summarize_values", "animal-level mean/median/negative/zero/positive summary"),
        ("unit_animal_summary", "unit -> animal aggregation using equal unit weights within animal"),
        ("stratum_summary", "AN x neuron stratum summaries"),
        ("fit_ridge", "old model-specific 1/2-feature ridge with sign categories; not a generic transport solver"),
    ]
    old_rows = [
        ("_normalize", "standardize each 3-D raw state with supplied moments"),
        ("write_create_only", "create-only JSON writer used by archived card receipts"),
        ("runtime_info", "runtime block for receipts"),
        ("verify_signal_label_pins", "signal/label pin verifier; it reads raw arrays, so it is intentionally NOT called in this metadata-only preflight"),
    ]
    state_rows = [
        ("hierarchical_source_weights", "exact Fraction weights: donors equal, records equal within donor, transitions equal within record"),
        ("hierarchical_target_weights", "exact Fraction weights: records equal within unit, transitions equal within record"),
        ("cycle_boundary", "pinned binary64 frame-boundary expression"),
    ]
    temporal_rows = [
        ("fit_generic_ridge", "3- or 6-input x 3-output weighted affine ridge; lambda*||A||_F^2; unpenalized intercept; rank guard"),
        ("predict_generic", "apply a 3- or 6-input affine fit"),
    ]
    functions = (
        signature_rows(core, "experiments.toyoshima_predictive_state_round.core", core_rows)
        + signature_rows(old_run, "experiments.toyoshima_predictive_state_round.run", old_rows)
        + signature_rows(state_core, "experiments.toyoshima_state_sufficiency.state_core", state_rows)
        + signature_rows(temporal_card3, "experiments.toyoshima_temporal_order_round.card3", temporal_rows)
    )
    return {
        "functions": functions,
        "function_count": len(functions),
        "missing_functions": [row["name"] for row in functions if not row["present"]],
        "constants": {
            "LAMBDA_GRID": list(core.LAMBDA_GRID),
            "lambda_grid_guard": "core.choose_lambda requires all six lambda keys (via repr(lam)) to be defined; otherwise returns (None, None); exact ties select the largest lambda.",
            "moment_tolerance": float(getattr(temporal_card3, "MOMENT_TOLERANCE", 1e-9)),
            "weight_tolerance": float(getattr(temporal_card3, "WEIGHT_TOLERANCE", 1e-12)),
        },
        "weighting_contract": {
            "source": "donor animals equal; records equal within donor; candidate transitions/prefix rows equal within record",
            "target_scoring": "records equal within unit; units equal within AN; ANs equal within physical animal; defined animals equal; all 17 animal slots retained",
            "forbidden": ["median/majority/all-animal veto", "outcome-based exclusion", "global scientific PASS"],
        },
        "receipt_convention": {
            "archived_producer_pattern": "result JSON + receipt JSON with schema, card, phase, argv, status, exit_status, started/finished UTC, runtime, output/output_sha256, protocol/design pins, nested prior pins, runtime block, coverage, status counts, lambda counts, metrics, checks",
            "writer": "old_run.write_create_only (create-only; explicit overwrite only)",
            "this_turn": "preflight manifest only; no card result or receipt is produced",
        },
    }


def guardrails() -> list[dict[str, str]]:
    return [
        {
            "id": "GT1",
            "rule": "Early-operator normalization and lambda selection must use source EARLY rows only (source donor animals/records, S0->S1). Target rows, late rows, and target-prefix moments are forbidden for that fit.",
        },
        {
            "id": "GT2",
            "rule": "A late-operator counterpart, if frozen by design, likewise uses only source LATE rows for its normalizer/lambda; no pooled early+late normalization unless the design explicitly freezes it.",
        },
        {
            "id": "GT3",
            "rule": "Early and late model risk must be compared on a common metric with an explicit common row/mask and aggregation; their natural target rows differ in L and span.",
        },
        {
            "id": "GT4",
            "rule": "Target full-record or future-record means are forbidden as features, normalizers, lambdas, or references; no target-prefix calibration.",
        },
        {
            "id": "GT5",
            "rule": "Simple anchor subtraction (e.g. S_j - S_0) reuses one state in both sides and induces shared noise; this is a design rival for Good to adjudicate, not an implementation licensed by this preflight.",
        },
        {
            "id": "GT6",
            "rule": "L=3 early and late transitions share state S1, so they are not independent. The 29 disjoint traces (3 with skipped states) are availability geometry only; this round is the all-17-animal main cohort with two cards, and no subset sensitivity model, scoring, AN/neuron/mask change is planned or pre-committed unless the final frozen design explicitly adds one.",
        },
        {
            "id": "GT7",
            "rule": "No median/majority/all-animal veto, no outcome exclusion, and no global scientific PASS; review completion is not a scientific verdict.",
        },
        {
            "id": "GT8",
            "rule": "This preflight computes no moments, no covariance, no ridge, no lambda, no CV, no prediction, and no score; all card execution awaits Parent design freeze and per-card authorization.",
        },
    ]


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "single_thread_defaults": True,
        "argv": list(sys.argv),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Metadata-only preflight for the toyoshima operator-transport round")
    parser.add_argument("--overwrite", action="store_true", help="rewrite preflight.json")
    args = parser.parse_args(argv)

    output_path = HERE / "preflight.json"
    if output_path.exists() and not args.overwrite:
        print(f"preflight.json already exists; pass --overwrite to rewrite: {output_path}", file=sys.stderr)
        return 1

    plan = read_json(PATHS["source_plan"])
    cache = read_json(PATHS["state_cache"])
    card3 = read_json(PATHS["predictive_card3_results"])
    traces = build_traces(cache)

    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    pins = check_pins()
    add_check(checks, failures, "all_input_pins_match", pins["all_matched"], {"files": pins["files_matched"], "nested": pins["nested_matched"]}, {"files": 7, "nested": 5})
    add_check(checks, failures, "nested_pin_names", set(pins["nested_names"]) == set(EXPECTED_NESTED_PINS), pins["nested_names"], sorted(EXPECTED_NESTED_PINS))
    add_check(
        checks,
        failures,
        "nested_pin_hashes",
        all(row["actual_sha256"] == EXPECTED_NESTED_PINS[row["name"]] for row in pins["nested_prior_pins"]),
        {row["name"]: row["actual_sha256"] for row in pins["nested_prior_pins"]},
        EXPECTED_NESTED_PINS,
    )

    plan_info = check_plan(plan)
    add_check(checks, failures, "plan_record_count", plan_info["records"] == EXPECTED_COUNTS["records"], plan_info["records"], EXPECTED_COUNTS["records"])
    add_check(checks, failures, "plan_physical_animals", plan_info["physical_animals"] == EXPECTED_COUNTS["physical_animals"], plan_info["physical_animals"], EXPECTED_COUNTS["physical_animals"])
    add_check(checks, failures, "plan_animal_an_units", plan_info["animal_an_units"] == EXPECTED_COUNTS["animal_an_units"], plan_info["animal_an_units"], EXPECTED_COUNTS["animal_an_units"])
    add_check(checks, failures, "plan_strata", plan_info["anesthesia_neuron_strata"] == EXPECTED_COUNTS["anesthesia_neuron_strata"], plan_info["anesthesia_neuron_strata"], EXPECTED_COUNTS["anesthesia_neuron_strata"])
    add_check(checks, failures, "plan_record_neuron_slots", plan_info["record_neuron_slots"] == EXPECTED_COUNTS["record_neuron_slots"], plan_info["record_neuron_slots"], EXPECTED_COUNTS["record_neuron_slots"])
    add_check(checks, failures, "plan_present_slots", plan_info["present_record_neuron_slots"] == EXPECTED_COUNTS["present_record_neuron_slots"], plan_info["present_record_neuron_slots"], EXPECTED_COUNTS["present_record_neuron_slots"])
    add_check(checks, failures, "plan_missing_slots", plan_info["missing_record_neuron_slots"] == EXPECTED_COUNTS["missing_record_neuron_slots"], plan_info["missing_record_neuron_slots"], EXPECTED_COUNTS["missing_record_neuron_slots"])
    add_check(checks, failures, "plan_geometry_consistent", plan_info["geometry"]["all_geometry_consistent"], "see geometry", "no mismatches")
    add_check(
        checks,
        failures,
        "animal_23_ASER_record_availability",
        plan_info["animal_23_an_0_note"]["record_23_ASER_present"]
        and not plan_info["animal_23_an_0_note"]["record_24_ASER_present"]
        and plan_info["animal_23_an_0_note"]["available_ASER_records"] == 1,
        plan_info["animal_23_an_0_note"],
        {"record_23_ASER_present": True, "record_24_ASER_present": False, "available_ASER_records": 1},
    )

    cache_info = check_cache(plan, cache, traces)
    add_check(checks, failures, "cache_states", cache_info["observed_counts"]["states"] == EXPECTED_COUNTS["states"], cache_info["observed_counts"]["states"], EXPECTED_COUNTS["states"])
    add_check(checks, failures, "cache_traces", cache_info["observed_counts"]["present_traces"] == EXPECTED_COUNTS["traces"], cache_info["observed_counts"]["present_traces"], EXPECTED_COUNTS["traces"])
    add_check(
        checks,
        failures,
        "cache_trace_length_distribution",
        cache_info["trace_length_distribution"] == {"3": 36, "4": 26, "6": 3},
        cache_info["trace_length_distribution"],
        {"3": 36, "4": 26, "6": 3},
    )
    add_check(checks, failures, "cache_geometry", cache_info["bounds_mismatch_count"] == 0 and cache_info["role_mismatch_count"] == 0, {"bounds": cache_info["bounds_mismatch_count"], "roles": cache_info["role_mismatch_count"]}, 0)
    add_check(checks, failures, "cache_state_fields", cache_info["raw_field_mismatch_count"] == 0 and cache_info["identity_mismatch_count"] == 0 and cache_info["trace_id_mismatch_count"] == 0, {"raw": cache_info["raw_field_mismatch_count"], "identity": cache_info["identity_mismatch_count"], "trace_id": cache_info["trace_id_mismatch_count"]}, 0)
    add_check(checks, failures, "cache_frames_contiguous", cache_info["frame_gap_count"] == 0 and cache_info["frame_overflow_count"] == 0, {"gaps": cache_info["frame_gap_count"], "overflow": cache_info["frame_overflow_count"]}, 0)
    add_check(checks, failures, "cache_pins", cache_info["pins_count"] == 40 and cache_info["pins_matched_flag_count"] == 40 and not cache_info["pins_plan_cross_check_mismatches"], {"count": cache_info["pins_count"], "matched": cache_info["pins_matched_flag_count"], "mismatches": len(cache_info["pins_plan_cross_check_mismatches"])}, {"count": 40, "matched": 40, "mismatches": 0})
    add_check(checks, failures, "cache_counts_declared_match", not cache_info["count_mismatches"], cache_info["count_mismatches"], {})

    card3_info = check_card3(plan, card3, traces)
    unit_rows = build_unit_table(plan, card3, traces)
    add_check(checks, failures, "card3_folds", card3_info["folds"] == EXPECTED_COUNTS["unit_slots"], card3_info["folds"], EXPECTED_COUNTS["unit_slots"])
    add_check(checks, failures, "card3_unit_rows", card3_info["unit_rows"] == EXPECTED_COUNTS["unit_slots"], card3_info["unit_rows"], EXPECTED_COUNTS["unit_slots"])
    add_check(checks, failures, "card3_units", len(unit_rows) == EXPECTED_COUNTS["unit_slots"], len(unit_rows), EXPECTED_COUNTS["unit_slots"])
    add_check(checks, failures, "card3_status_counts", card3_info["status_counts"] == {"scored": 63, "unsupported_no_present_record": 13}, card3_info["status_counts"], {"scored": 63, "unsupported_no_present_record": 13})
    add_check(checks, failures, "card3_animals", card3_info["animals"] == EXPECTED_COUNTS["physical_animals"], card3_info["animals"], EXPECTED_COUNTS["physical_animals"])
    add_check(checks, failures, "card3_strata", card3_info["anesthesia_neuron_strata"] == EXPECTED_COUNTS["anesthesia_neuron_strata"], card3_info["anesthesia_neuron_strata"], EXPECTED_COUNTS["anesthesia_neuron_strata"])
    add_check(checks, failures, "card3_coverage", not card3_info["coverage_mismatches"], card3_info["coverage_mismatches"], {})
    add_check(checks, failures, "card3_membership", not (card3_info["expected_record_mismatches"] or card3_info["present_record_mismatches"] or card3_info["source_donor_mismatches"]), {"expected": len(card3_info["expected_record_mismatches"]), "present": len(card3_info["present_record_mismatches"]), "donors": len(card3_info["source_donor_mismatches"])}, 0)
    add_check(checks, failures, "card3_fold_status", not (card3_info["fold_status_mismatches"] or card3_info["unit_status_mismatches"]), {"fold": len(card3_info["fold_status_mismatches"]), "unit": len(card3_info["unit_status_mismatches"])}, 0)
    add_check(checks, failures, "card3_target_pairs", not card3_info["target_pair_mismatches"], card3_info["target_pair_mismatches"], [])
    add_check(checks, failures, "card3_early_late_witness", not card3_info["early_late_witness_missing"], card3_info["early_late_witness_missing"], [])
    add_check(checks, failures, "card3_target_h1_rows", card3_info["observed_coverage"]["target_h1_rows"] == EXPECTED_COUNTS["target_h1_rows"], card3_info["observed_coverage"]["target_h1_rows"], EXPECTED_COUNTS["target_h1_rows"])
    add_check(checks, failures, "card3_target_h2_rows", card3_info["observed_coverage"]["target_h2_rows"] == EXPECTED_COUNTS["target_h2_rows"], card3_info["observed_coverage"]["target_h2_rows"], EXPECTED_COUNTS["target_h2_rows"])

    trace_geometry = build_trace_geometry(plan, traces)
    add_check(checks, failures, "early_late_available_all_traces", trace_geometry["traces_with_early_and_late"] == len(traces), trace_geometry["traces_with_early_and_late"], len(traces))
    add_check(checks, failures, "L3_boundary_sharing_count", trace_geometry["L3_shared_state_traces"] == 36, trace_geometry["L3_shared_state_traces"], 36)
    add_check(checks, failures, "disjoint_early_late_count", trace_geometry["disjoint_early_late_traces"] == 29, trace_geometry["disjoint_early_late_traces"], 29)
    add_check(checks, failures, "gap_trace_count", len(trace_geometry["gap_traces"]) == 3, len(trace_geometry["gap_traces"]), 3)

    def scope_sums(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "unit_slots": len(rows),
            "source_record_count": sum(int(row["source_record_count"]) for row in rows),
            "source_rows": {
                "early_S0_S1": sum(int(row["source_rows"]["early_S0_S1"]) for row in rows),
                "late_Slast": sum(int(row["source_rows"]["late_Slast"]) for row in rows),
                "prefix_j_ge_1": sum(int(row["source_rows"]["prefix_j_ge_1"]) for row in rows),
            },
            "target_rows": {
                "early_S0_S1": sum(int(row["target_rows"]["early_S0_S1"]) for row in rows),
                "late_Slast": sum(int(row["target_rows"]["late_Slast"]) for row in rows),
                "prefix_j_ge_1": sum(int(row["target_rows"]["prefix_j_ge_1"]) for row in rows),
            },
        }

    all_scope = scope_sums(unit_rows)
    scored_scope = scope_sums([row for row in unit_rows if row["status"] == "scored"])
    unsupported_scope = scope_sums([row for row in unit_rows if row["status"] != "scored"])
    total_target_early = all_scope["target_rows"]["early_S0_S1"]
    total_target_late = all_scope["target_rows"]["late_Slast"]
    total_target_prefix = all_scope["target_rows"]["prefix_j_ge_1"]
    total_source_early = all_scope["source_rows"]["early_S0_S1"]
    total_source_late = all_scope["source_rows"]["late_Slast"]
    total_source_prefix = all_scope["source_rows"]["prefix_j_ge_1"]
    zero_source_units = sum(1 for row in unit_rows if row["zero_source_support"])
    zero_target_units = sum(1 for row in unit_rows if row["zero_target_support"])
    weight_failures = [row["target_unit_id"] for row in unit_rows if not row["source_weight_sums_unit"]]
    add_check(checks, failures, "target_early_rows", total_target_early == EXPECTED_COUNTS["target_early_rows"], total_target_early, EXPECTED_COUNTS["target_early_rows"])
    add_check(checks, failures, "target_late_rows", total_target_late == EXPECTED_COUNTS["target_late_rows"], total_target_late, EXPECTED_COUNTS["target_late_rows"])
    add_check(checks, failures, "target_prefix_rows", total_target_prefix == EXPECTED_COUNTS["target_prefix_rows"], total_target_prefix, EXPECTED_COUNTS["target_prefix_rows"])
    add_check(checks, failures, "source_early_rows_all76", total_source_early == EXPECTED_COUNTS["source_early_rows_per_unit_sum"], total_source_early, EXPECTED_COUNTS["source_early_rows_per_unit_sum"])
    add_check(checks, failures, "source_late_rows_all76", total_source_late == EXPECTED_COUNTS["source_late_rows_per_unit_sum"], total_source_late, EXPECTED_COUNTS["source_late_rows_per_unit_sum"])
    add_check(checks, failures, "source_prefix_rows_all76", total_source_prefix == EXPECTED_COUNTS["source_prefix_rows_per_unit_sum"], total_source_prefix, EXPECTED_COUNTS["source_prefix_rows_per_unit_sum"])
    add_check(
        checks,
        failures,
        "source_scope_partition",
        all_scope["source_record_count"] == scored_scope["source_record_count"] + unsupported_scope["source_record_count"]
        and all_scope["source_rows"] == {key: scored_scope["source_rows"][key] + unsupported_scope["source_rows"][key] for key in all_scope["source_rows"]},
        {"all": all_scope["source_rows"], "scored": scored_scope["source_rows"], "unsupported": unsupported_scope["source_rows"]},
        "all = scored + unsupported",
    )
    add_check(checks, failures, "no_zero_source_support_units", zero_source_units == 0, zero_source_units, 0)
    add_check(checks, failures, "unsupported_units_retained", zero_target_units == EXPECTED_COUNTS["unsupported_units"] and sum(1 for row in unit_rows if row["status"] != "scored") == EXPECTED_COUNTS["unsupported_units"], zero_target_units, EXPECTED_COUNTS["unsupported_units"])
    add_check(checks, failures, "source_weight_sums", not weight_failures, weight_failures, [])

    prefix = check_prefix(unit_rows, traces)
    add_check(checks, failures, "prefix_j_distribution", prefix["j_distribution"] == {"1": 65, "2": 29, "3": 3, "4": 3}, prefix["j_distribution"], {"1": 65, "2": 29, "3": 3, "4": 3})
    add_check(checks, failures, "prefix_target_rows", prefix["target_rows_total"] == EXPECTED_COUNTS["target_prefix_rows"], prefix["target_rows_total"], EXPECTED_COUNTS["target_prefix_rows"])
    add_check(
        checks,
        failures,
        "prefix_source_rows_scored63",
        prefix["source_rows_per_unit_sum"]["scope_scored_63_slots"] == scored_scope["source_rows"]["prefix_j_ge_1"],
        prefix["source_rows_per_unit_sum"]["scope_scored_63_slots"],
        scored_scope["source_rows"]["prefix_j_ge_1"],
    )

    interfaces = interface_inventory()
    add_check(checks, failures, "reuse_interfaces_present", not interfaces["missing_functions"], interfaces["missing_functions"], [])

    hard_failures = failures
    status = "PASS" if not hard_failures else "FAIL"
    stratum_trace_counts = {}
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    for (record_id, neuron), values in traces.items():
        stratum_trace_counts.setdefault((int(record_by_id[record_id]["anesthesia"]), neuron), set()).add((record_id, neuron))
    candidate_availability = {
        "early_rule": "one row per present trace: state indices [0,1]",
        "late_rule": "one row per present trace: last two state indices [L-2,L-1]",
        "prefix_rule": "one row per trace and j in 1..L-2: prefix S0..Sj -> target S_{j+1}",
        "traces": len(traces),
        "traces_with_early": len(traces),
        "traces_with_late": len(traces),
        "traces_with_prefix": len(traces),
        "target_rows": {"early": total_target_early, "late": total_target_late, "prefix": total_target_prefix},
        "source_rows": {
            "scope_all_76_slots": all_scope["source_rows"],
            "scope_scored_63_slots": scored_scope["source_rows"],
            "scope_unsupported_13_slots": unsupported_scope["source_rows"],
            "note": "Per-unit sums count repeated source appearances across target-unit folds, not independent N. Model cards run only on the 63 slots with target rows; the 13 unsupported slots are status-retained.",
        },
        "source_record_count": {
            "scope_all_76_slots": all_scope["source_record_count"],
            "scope_scored_63_slots": scored_scope["source_record_count"],
            "scope_unsupported_13_slots": unsupported_scope["source_record_count"],
        },
        "unique_source_traces": len(traces),
        "source_trace_reuse_factor": {
            "scope_all_76_slots": total_source_early / len(traces),
            "scope_scored_63_slots": scored_scope["source_rows"]["early_S0_S1"] / len(traces),
            "note": "Repeated appearances, not independent N.",
        },
        "stratum_source_trace_counts": {f"AN={an}|{neuron}": len(values) for (an, neuron), values in sorted(stratum_trace_counts.items())},
        "unit_rows": unit_rows,
    }

    result = {
        "schema": "toyoshima_operator_transport_round_preflight_v1",
        "round": "toyoshima_operator_transport_round",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "exit_status": 0 if status == "PASS" else 1,
        "environment": environment(),
        "scope": {
            "metadata_only": True,
            "no_moments": True,
            "no_covariance": True,
            "no_ridge_fit": True,
            "no_lambda_selection": True,
            "no_cv": True,
            "no_predictions": True,
            "no_scores": True,
            "no_rawdata_read": True,
            "no_writes_outside_owned_round": True,
            "excluded": ["raw .npy signal reads", "label text reads", "model parameters", "old-artifact rewrites", "third experiment or model search"],
        },
        "pins": pins,
        "plan": plan_info,
        "cache": cache_info,
        "card3": card3_info,
        "trace_geometry": trace_geometry,
        "candidate_availability": candidate_availability,
        "prefix_feasibility": prefix,
        "interfaces": interfaces,
        "guardrails": guardrails(),
        "checks": checks,
        "hard_failures": hard_failures,
        "summary": {
            "status": status,
            "checks": len(checks),
            "failed_checks": len(hard_failures),
            "records": plan_info["records"],
            "physical_animals": plan_info["physical_animals"],
            "animal_an_units": plan_info["animal_an_units"],
            "anesthesia_neuron_strata": plan_info["anesthesia_neuron_strata"],
            "record_neuron_slots": plan_info["record_neuron_slots"],
            "present_record_neuron_slots": plan_info["present_record_neuron_slots"],
            "missing_record_neuron_slots": plan_info["missing_record_neuron_slots"],
            "unit_slots": len(unit_rows),
            "scored_units": card3_info["status_counts"].get("scored"),
            "unsupported_units": card3_info["status_counts"].get("unsupported_no_present_record"),
            "states": cache_info["observed_counts"]["states"],
            "traces": len(traces),
            "trace_length_distribution": cache_info["trace_length_distribution"],
            "target_rows": {"early": total_target_early, "late": total_target_late, "prefix": total_target_prefix},
            "source_rows": {
                "scope_all_76_slots": all_scope["source_rows"],
                "scope_scored_63_slots": scored_scope["source_rows"],
                "scope_unsupported_13_slots": unsupported_scope["source_rows"],
                "note": "Repeated source appearances across target-unit folds, not independent N; model cards run only on the 63 slots with target rows.",
            },
            "source_record_count": {
                "scope_all_76_slots": all_scope["source_record_count"],
                "scope_scored_63_slots": scored_scope["source_record_count"],
                "scope_unsupported_13_slots": unsupported_scope["source_record_count"],
            },
            "L3_boundary_sharing_traces": trace_geometry["L3_shared_state_traces"],
            "disjoint_early_late_traces": trace_geometry["disjoint_early_late_traces"],
            "gap_traces": trace_geometry["gap_traces"],
            "zero_source_support_units": zero_source_units,
            "zero_target_support_units": zero_target_units,
            "weight_sum_failures": weight_failures,
            "prefix_j_distribution": prefix["j_distribution"],
            "protocol_sha256": EXPECTED_SHA["temporal_protocol"],
            "design_sha256": EXPECTED_SHA["temporal_design"],
            "corrected_card3_sha256": EXPECTED_SHA["temporal_card3_results"],
            "accepted_card3_sha256": EXPECTED_SHA["predictive_card3_results"],
            "state_cache_sha256": EXPECTED_SHA["state_cache"],
            "source_plan_sha256": EXPECTED_SHA["source_plan"],
        },
    }

    payload = json.dumps(result, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    output_path.write_text(payload, encoding="utf-8")
    output_sha = sha256_file(output_path)
    print(
        json.dumps(
            {
                "status": status,
                "exit_status": result["exit_status"],
                "output": str(output_path),
                "output_sha256": output_sha,
                "checks": len(checks),
                "failed_checks": hard_failures,
                "summary": result["summary"],
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return result["exit_status"]


if __name__ == "__main__":
    raise SystemExit(main())

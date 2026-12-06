"""Read-only preflight manifest for the toyoshima temporal-order round.

This script inspects frozen inputs and reusable interfaces only. It performs no
model fit, no lambda selection, no CV, and no raw acquisition. It writes
``preflight.json`` next to itself and exits nonzero if any hard input fact
disagrees with the frozen source plan or accepted artifacts.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_key, "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import scipy

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_state_sufficiency import state_core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "experiments/toyoshima_predictive_state_round"
PLAN_PATH = ROOT / "experiments/toyoshima_state_sufficiency/source_plan.json"
SNAPSHOT_PATH = ROOT / "experiments/toyoshima_state_sufficiency/results.json"
PROTOCOL_PATH = OLD / "protocol.json"

LITERAL_NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")

EXPECTED_OLD_ARTIFACTS = {
    "protocol.json": "dadc2f22cae7693a6d96312e59047d6b52c2ff3c734e7d3cdbc10e6d19ac22eb",
    "card1_results.json": "730a7f5d159487566fe4b53b82f4f875b0e3e83990939ddfea87ea668cf356bd",
    "card2_results.json": "418fc4175313afd4ebdb92db3bb90e107738870f3905b147a80ac2810128e88a",
    "card3_results.json": "089dadacc1e209eddd45e442c4d2d3dc384ee79c2a1b5151dfa26fb62002e380",
    "card3_state_cache.json": "45f2472dac79090320359e4133103096cb5c583be37298bd93c2fc78ea57ab3a",
}

REUSE_CORE = (
    "build_episodes",
    "build_folds",
    "target_membership",
    "weighted_state_moments",
    "fit_affine_ridge",
    "affine_predict",
    "affine_rollout",
    "choose_lambda",
    "select_lambda",
    "unit_animal_summary",
    "summarize_values",
    "stratum_summary",
    "weighted_loss",
    "weighted_mean",
)
REUSE_RUN = (
    "verify_signal_label_pins",
    "build_card3_states",
    "build_card3_pairs",
    "card3_fit_and_score_unit",
    "fit_and_score_fold",
    "_normalize",
    "_source_components",
    "_fit_horizon",
    "_cv_horizon",
    "_component_mse",
    "_source_target_mean",
    "_aggregate_pair_field",
)
REUSE_STATE_CORE = (
    "cycle_boundary",
    "hierarchical_source_weights",
    "hierarchical_target_weights",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def signature_rows(module: Any, names: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        function = getattr(module, name, None)
        if function is None:
            rows.append({"name": name, "present": False, "signature": None})
            continue
        rows.append({"name": name, "present": True, "signature": str(inspect.signature(function))})
    return rows


def load_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    card3 = json.loads((OLD / "card3_results.json").read_text(encoding="utf-8"))
    cache = json.loads((OLD / "card3_state_cache.json").read_text(encoding="utf-8"))
    return plan, snapshot, protocol, card3, cache


def check_old_artifacts() -> dict[str, Any]:
    rows = []
    for name, expected in EXPECTED_OLD_ARTIFACTS.items():
        path = OLD / name
        actual = sha256_file(path) if path.is_file() else None
        rows.append(
            {
                "path": str(path.relative_to(ROOT)),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "present": path.is_file(),
                "matched": actual == expected,
            }
        )
    return {"rows": rows, "count": len(rows), "matched": sum(row["matched"] for row in rows)}


def check_signal_labels(plan: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, list[str]]]:
    pin_rows, labels_by_record = old_run.verify_signal_label_pins(plan)
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    rows = []
    channel_counts = []
    binding_mismatches = []
    present_slots = 0
    for row in pin_rows:
        record = record_by_id[str(row["record_id"])]
        item = dict(row)
        if row["kind"] == "signal":
            path = core.project_path(str(record["signal"]["path"]))
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            try:
                item.update(
                    dtype=str(array.dtype),
                    shape=[int(value) for value in array.shape],
                    frames=int(record["frames"]),
                    dtype_matches=str(array.dtype) == str(record["signal"]["dtype"]),
                    shape_matches=[int(value) for value in array.shape] == [int(value) for value in record["signal"]["shape"]],
                    frame_length_matches=int(array.shape[1]) == int(record["frames"]),
                )
                channel_counts.append(int(array.shape[0]))
            finally:
                del array
        else:
            lines = labels_by_record[str(row["record_id"])]
            item.update(line_count=len(lines), unique_lines=len(set(lines)), nonempty=all(line != "" for line in lines))
            for neuron in LITERAL_NEURONS:
                spec = record["labels"]["literal_primary_rows"][neuron]
                if spec["status"] != "present":
                    continue
                present_slots += 1
                index = int(spec["line_1based"]) - 1
                if index < 0 or index >= len(lines) or lines[index] != neuron:
                    binding_mismatches.append(
                        {
                            "record_id": str(row["record_id"]),
                            "neuron": neuron,
                            "line_1based": int(spec["line_1based"]),
                            "resolved_line": index,
                            "line_text": lines[index] if 0 <= index < len(lines) else None,
                        }
                    )
        rows.append(item)
    signal_rows = [row for row in rows if row["kind"] == "signal"]
    summary = {
        "count": len(rows),
        "matched": sum(bool(row.get("matched")) for row in rows),
        "signal_shape_matched": all(row["shape_matches"] and row["dtype_matches"] and row["frame_length_matches"] for row in signal_rows),
        "channels_min": min(channel_counts),
        "channels_max": max(channel_counts),
        "frames_per_record": sorted({int(row["frames"]) for row in signal_rows}),
        "present_record_neuron_slots": present_slots,
        "missing_record_neuron_slots": len(plan["records"]) * len(LITERAL_NEURONS) - present_slots,
        "binding_rule": "label row index = line_1based - 1; record_id = sample_id (sparse, never list position)",
        "binding_checked": present_slots,
        "binding_mismatches": binding_mismatches,
        "rows": rows,
    }
    return summary, labels_by_record


def check_cohort(plan: Mapping[str, Any]) -> dict[str, Any]:
    cohort = plan["cohort"]
    records = [str(record["sample_id"]) for record in plan["records"]]
    sparse_ids = [str(value) for value in cohort["record_ids"]]
    label_counts = {neuron: sum(1 for record in plan["records"] if record["labels"]["literal_primary_rows"][neuron]["status"] == "present") for neuron in LITERAL_NEURONS}
    return {
        "record_count": len(records),
        "record_ids_sparse": sparse_ids,
        "records_equal_cohort_ids_in_order": records == sparse_ids,
        "distinct_animals": int(cohort["distinct_animals"]),
        "animal_an_units": int(cohort["animal_an_units"]),
        "record_neuron_slots": int(cohort["record_neuron_slots"]),
        "present_record_neuron_slots": sum(label_counts.values()),
        "missing_record_neuron_slots": int(cohort["record_neuron_slots"]) - sum(label_counts.values()),
        "present_slots_by_neuron": label_counts,
        "animal_an_neuron_units": int(cohort["animal_an_neuron_units"]),
        "anesthesia_neuron_strata": int(cohort["anesthesia_neuron_strata"]),
        "record_anchor_count": int(cohort["record_anchor_count"]),
        "record_label_counts": cohort["record_label_counts"],
        "expected_record_repeats_by_animal_an": cohort["expected_record_repeats_by_animal_an"],
        "animal_23_note": {
            "expected_records": cohort["expected_record_repeats_by_animal_an"].get("23|0"),
            "ASER_record_23_present": plan_record_label(plan, "23", "ASER"),
            "ASER_record_24_present": plan_record_label(plan, "24", "ASER"),
        },
    }


def plan_record_label(plan: Mapping[str, Any], record_id: str, neuron: str) -> str | None:
    for record in plan["records"]:
        if str(record["sample_id"]) == record_id:
            return record["labels"]["literal_primary_rows"][neuron]["status"]
    return None


def state_bounds(record: Mapping[str, Any], j: int) -> list[list[int]]:
    start = 4 + 3 * int(j)
    return [
        [
            int(state_core.cycle_boundary(float(record["first_frame"]), float(record["half_period_frames"]), k)),
            int(state_core.cycle_boundary(float(record["first_frame"]), float(record["half_period_frames"]), k + 1)),
        ]
        for k in range(start, start + 3)
    ]


def check_cache(plan: Mapping[str, Any], cache: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    record_by_id = {str(record["sample_id"]): record for record in plan["records"]}
    states = cache["states"]
    bounds_mismatches = []
    role_mismatches = []
    raw_mismatches = []
    trace_states: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    key_sets = Counter()
    for state in states:
        key_sets[tuple(sorted(state.keys()))] += 1
        record = record_by_id[str(state["record_id"])]
        j = int(state["j"])
        expected_role = "H" if j == 0 else ("C" if j == 1 else "F")
        expected_anchor = 0 if j <= 1 else 3 * (j - 2)
        expected_bounds = state_bounds(record, j)
        observed_bounds = [[int(a), int(b)] for a, b in state["cycle_frame_bounds"]]
        if observed_bounds != expected_bounds:
            bounds_mismatches.append({"block_id": state["block_id"], "observed": observed_bounds, "expected": expected_bounds})
        if state["block_role"] != expected_role or state["block_id"] != f"record={state['record_id']}|anchor={expected_anchor}|neuron={state['neuron']}|block={expected_role}":
            role_mismatches.append({"block_id": state["block_id"], "j": j, "block_role": state["block_role"]})
        raw = state["raw"]
        if raw is None or [float(raw[0]), float(raw[1]), float(raw[2])] != [float(state["psi"]), float(state["z_cos"]), float(state["z_sin"])]:
            raw_mismatches.append(state["block_id"])
        if state["status"] == "ready":
            trace_states[(str(state["record_id"]), str(state["neuron"]))].append(state)
    for trace in trace_states.values():
        trace.sort(key=lambda row: int(row["j"]))
    length_distribution = Counter(len(values) for values in trace_states.values())
    expected_lengths = Counter((int(record["N"]) - 7) // 3 + 1 for record in plan["records"] if record["labels"])
    pair_counts = {1: 0, 2: 0}
    triple_count = 0
    triple_union_total = 0
    triple_union_missing_first = 0
    for values in trace_states.values():
        length = len(values)
        pair_counts[1] += length - 1
        pair_counts[2] += length - 2
        triple_count += length - 2
        union: set[int] = set()
        for j in range(length - 2):
            union.update((j, j + 1, j + 2))
        triple_union_total += len(union)
        if 0 not in union:
            triple_union_missing_first += 1
    animal_ans = sorted({(str(state["animal"]), int(state["AN"])) for state in states})
    plan_pin_shas = {}
    for record in plan["records"]:
        plan_pin_shas[(str(record["sample_id"]), "signal")] = str(record["signal"]["sha256"])
        plan_pin_shas[(str(record["sample_id"]), "labels")] = str(record["labels"]["sha256"])
    cache_pin_mismatches = [
        {"record_id": str(row["record_id"]), "kind": row["kind"], "cache_sha256": row["sha256"], "plan_sha256": plan_pin_shas.get((str(row["record_id"]), str(row["kind"])))}
        for row in cache["pins"]
        if plan_pin_shas.get((str(row["record_id"]), str(row["kind"]))) != str(row["sha256"])
    ]
    return {
        "path": str((OLD / "card3_state_cache.json").relative_to(ROOT)),
        "sha256": sha256_file(OLD / "card3_state_cache.json"),
        "schema": cache["schema"],
        "top_level_keys": sorted(cache.keys()),
        "state_keys": sorted(states[0].keys()),
        "state_key_sets": [{"keys": list(keys), "count": count} for keys, count in key_sets.items()],
        "counts": cache["counts"],
        "state_count": len(states),
        "traces": len(trace_states),
        "trace_length_distribution": {str(key): value for key, value in sorted(length_distribution.items())},
        "expected_trace_lengths_from_N_all_records": dict(sorted(expected_lengths.items())),
        "animals": len({str(state["animal"]) for state in states}),
        "animal_an_units": len(animal_ans),
        "animal_an_neuron_units_with_states": len({(str(state["animal"]), int(state["AN"]), str(state["neuron"])) for state in states}),
        "anesthesia_neuron_strata": len({(int(state["AN"]), str(state["neuron"])) for state in states}),
        "pair_counts": {"h1": pair_counts[1], "h2": pair_counts[2], "triples": triple_count},
        "triple_position_union": {
            "rule": "distinct union of the three ordered positions of every eligible triple",
            "union_state_blocks": triple_union_total,
            "total_states": len(states),
            "equals_all_states": triple_union_total == len(states) == sum(len(values) for values in trace_states.values()),
            "traces_missing_first_state": triple_union_missing_first,
        },
        "role_mapping": "j=0 -> H anchor 0; j=1 -> C anchor 0; j>=2 -> F anchor 3*(j-2); cycles [4+3j, 7+3j)",
        "bounds_mismatches": bounds_mismatches[:10],
        "bounds_mismatch_count": len(bounds_mismatches),
        "role_mismatch_count": len(role_mismatches),
        "raw_field_mismatch_count": len(raw_mismatches),
        "reusable_fields": {
            "identity": ["record_id", "animal", "AN", "neuron", "trace_id"],
            "state_index": ["j", "block_role", "block_id", "cycle_frame_bounds"],
            "state_value": ["psi", "z_cos", "z_sin", "raw (=[psi,z_cos,z_sin])", "cached_s2_exact"],
            "quality": ["status", "reason", "rms_abs_diff"],
        },
        "pins": {
            "count": len(cache["pins"]),
            "matched": sum(bool(row.get("matched")) for row in cache["pins"]),
            "plan_cross_check_mismatches": cache_pin_mismatches,
        },
    }, {"trace_states": trace_states, "pair_counts": pair_counts}


def check_fold_contract(
    plan: Mapping[str, Any], snapshot: Mapping[str, Any], card3: Mapping[str, Any], cache_info: Mapping[str, Any]
) -> dict[str, Any]:
    episodes = core.build_episodes(snapshot)
    folds = core.build_folds(snapshot, plan, episodes)
    old_unit_status = Counter(str(row["status"]) for row in snapshot["unit_rows"])
    round_unit_status = Counter(str(row["status"]) for row in card3["unit_rows"])
    round_status_by_unit = {str(row["target_unit_id"]): str(row["status"]) for row in card3["unit_rows"]}
    donor_count_distribution = Counter(len(fold.donors) for fold in folds)
    strata = sorted({(fold.animal, fold.AN, fold.neuron) for fold in folds})
    trace_states = cache_info["trace_states"]
    target_pairs = {1: 0, 2: 0}
    unit_pair_rows = []
    for fold in folds:
        present = [record for record in fold.expected_record_ids if (record, fold.neuron) in trace_states]
        counts = {1: 0, 2: 0}
        for record in present:
            length = len(trace_states[(record, fold.neuron)])
            counts[1] += length - 1
            counts[2] += length - 2
        for horizon in (1, 2):
            target_pairs[horizon] += counts[horizon]
        unit_pair_rows.append(
            {
                "target_unit_id": fold.target_unit_id,
                "animal": fold.animal,
                "AN": fold.AN,
                "neuron": fold.neuron,
                "status": round_status_by_unit[fold.target_unit_id],
                "old_psiF_status": fold.old_status,
                "expected_record_ids": list(fold.expected_record_ids),
                "present_record_ids": present,
                "donors": len(fold.donors),
                "target_pairs": counts,
            }
        )
    return {
        "folds": len(folds),
        "unit_rows": len(snapshot["unit_rows"]),
        "unit_status_counts": dict(sorted(round_unit_status.items())),
        "old_psiF_unit_status_counts": dict(sorted(old_unit_status.items())),
        "episodes": len(episodes),
        "blocks": len(snapshot["block_rows"]),
        "animal_an_neuron_units": len(strata),
        "anesthesia_neuron_strata": len({(fold.AN, fold.neuron) for fold in folds}),
        "scored_by_anesthesia_neuron": {
            f"AN={an}|{neuron}": {
                "units": sum(1 for fold in folds if fold.AN == an and fold.neuron == neuron),
                "scored": sum(
                    1
                    for fold in folds
                    if fold.AN == an and fold.neuron == neuron and round_status_by_unit[fold.target_unit_id] == "scored"
                ),
            }
            for an, neuron in sorted({(fold.AN, fold.neuron) for fold in folds})
        },
        "animals": len({fold.animal for fold in folds}),
        "donor_count_distribution": {str(key): value for key, value in sorted(donor_count_distribution.items())},
        "target_pair_counts_from_cache": {"h1": target_pairs[1], "h2": target_pairs[2]},
        "unit_pair_rows": unit_pair_rows,
        "unsupported_units": [row for row in unit_pair_rows if row["status"] != "scored"],
    }


def check_reuse(card3: Mapping[str, Any], cache_rows: Mapping[str, Any]) -> dict[str, Any]:
    scored = [fold for fold in card3["folds"] if fold["status"] == "scored"]
    fit_status = Counter()
    lambda_values = {"h1_T1": Counter(), "h2_T2": Counter()}
    moment_scales = []
    moment_blocks = []
    moment_failures = []
    prediction_max_diff = {"T1": 0.0, "T2": 0.0, "T1_squared": 0.0}
    pair_count = 0
    missing = []
    for fold in scored:
        source = fold.get("source") or {}
        fits = source.get("fits") or {}
        moments = source.get("moments") or {}
        if moments.get("status") != "ok" or not moments.get("mean") or not moments.get("scale"):
            moment_failures.append(fold["target_unit_id"])
        else:
            moment_scales.extend(float(value) for value in moments["scale"])
            moment_blocks.append(int(moments.get("n_blocks") or 0))
        for name in ("h1_T1", "h2_T2"):
            fit = fits.get(name) or {}
            fit_status[f"{name}:{fit.get('status')}"] += 1
            if fit.get("lambda") is not None:
                lambda_values[name][repr(float(fit["lambda"]))] += 1
            if fit.get("status") == "ok" and (fit.get("A") is None or fit.get("b") is None):
                missing.append(f"{fold['target_unit_id']}:{name}")
        for pair in fold.get("target_pairs") or []:
            pair_count += 1
            predictions = pair.get("predictions") or {}
            input_z = pair["input_z"]
            if pair["horizon"] == 1:
                fit = fits.get("h1_T1") or {}
                recomputed = core.affine_predict(fit, input_z)
                if recomputed is not None and predictions.get("T1") is not None:
                    prediction_max_diff["T1"] = max(prediction_max_diff["T1"], max(abs(recomputed[i] - float(predictions["T1"][i])) for i in range(3)))
            else:
                fit2 = fits.get("h2_T2") or {}
                fit1 = fits.get("h1_T1") or {}
                recomputed2 = core.affine_predict(fit2, input_z)
                recomputed_rollout = core.affine_rollout(fit1, input_z)
                if recomputed2 is not None and predictions.get("T2") is not None:
                    prediction_max_diff["T2"] = max(prediction_max_diff["T2"], max(abs(recomputed2[i] - float(predictions["T2"][i])) for i in range(3)))
                if recomputed_rollout is not None and predictions.get("T1_squared") is not None:
                    prediction_max_diff["T1_squared"] = max(prediction_max_diff["T1_squared"], max(abs(recomputed_rollout[i] - float(predictions["T1_squared"][i])) for i in range(3)))
    return {
        "core": signature_rows(core, REUSE_CORE),
        "run": signature_rows(old_run, REUSE_RUN),
        "state_core": signature_rows(state_core, REUSE_STATE_CORE),
        "accepted_card3_reuse": {
            "scored_folds": len(scored),
            "fit_status": dict(sorted(fit_status.items())),
            "lambda_counts": {name: dict(sorted(values.items())) for name, values in lambda_values.items()},
            "moment_ok": len(scored) - len(moment_failures),
            "moment_failures": moment_failures,
            "moment_scale_min": min(moment_scales) if moment_scales else None,
            "moment_blocks_min": min(moment_blocks) if moment_blocks else None,
            "moment_blocks_max": max(moment_blocks) if moment_blocks else None,
            "pair_rows_total": pair_count,
            "stored_coefficients": "source.fits.{h1_T1,h2_T2}.{A(3x3),b(3),lambda,n_rows,rank,status}",
            "stored_normalization": "source.moments.{mean(3),scale(3),n_blocks,status}",
            "stored_predictions": "target_pairs[].{input_z,target_z,predictions.{T1,T2,T1_squared,source_mean},losses}",
            "affine_replay_max_abs_diff": prediction_max_diff,
            "affine_replay_missing": missing[:10],
        },
        "cache_reuse": cache_rows["reusable_fields"],
    }


def environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "executable": sys.executable,
        "venv": str(ROOT / ".venv"),
        "venv_executable_exists": (ROOT / ".venv/bin/python").is_file(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "thread_env": {key: os.environ.get(key) for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "network_used": False,
        "raw_acquisition": False,
    }


def main() -> int:
    plan, snapshot, protocol, card3, cache = load_inputs()
    old_artifacts = check_old_artifacts()
    protocol_pins = core.verify_protocol_pins(protocol)
    signal_labels, _ = check_signal_labels(plan)
    cohort = check_cohort(plan)
    cache_rows, cache_info = check_cache(plan, cache)
    fold_contract = check_fold_contract(plan, snapshot, card3, cache_info)
    reuse = check_reuse(card3, cache_rows)
    hard_failures = []
    if old_artifacts["matched"] != old_artifacts["count"]:
        hard_failures.append("old_artifact_hash_mismatch")
    if signal_labels["matched"] != signal_labels["count"]:
        hard_failures.append("source_pin_hash_mismatch")
    if signal_labels["binding_mismatches"]:
        hard_failures.append("label_binding_mismatch")
    if not signal_labels["signal_shape_matched"]:
        hard_failures.append("signal_header_mismatch")
    if cache_rows["bounds_mismatch_count"] or cache_rows["role_mismatch_count"] or cache_rows["raw_field_mismatch_count"]:
        hard_failures.append("state_cache_structure_mismatch")
    if cache_rows["pins"]["plan_cross_check_mismatches"]:
        hard_failures.append("state_cache_pin_mismatch")
    if not cache_rows["triple_position_union"]["equals_all_states"]:
        hard_failures.append("triple_position_union_mismatch")
    if fold_contract["folds"] != 76 or fold_contract["unit_status_counts"].get("scored") != 63:
        hard_failures.append("fold_contract_mismatch")
    if reuse["accepted_card3_reuse"]["fit_status"].get("h1_T1:ok") != 63 or reuse["accepted_card3_reuse"]["fit_status"].get("h2_T2:ok") != 63:
        hard_failures.append("accepted_fit_reuse_mismatch")
    manifest = {
        "schema": "toyoshima_temporal_order_round_preflight_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "round": {
            "name": "toyoshima_temporal_order_round",
            "scope": "New three-card contrast round separating temporal state updates from stable individual/record effects plus noise denoising. Not a rerun of the predictive-state cards.",
            "design_owner": "ToyoshimaTemporalDesignReview",
            "producer_owner": "ToyoshimaTemporalExecution",
            "design_files": "DESIGN.zh-CN.md, protocol.json, review/ are owned by the design/review role and are absent or untouched at preflight time.",
        },
        "no_fit_declaration": {
            "new_model_fit": False,
            "hyperparameter_search": False,
            "old_model_refit": False,
            "outcome_sensitivity": False,
            "raw_array_reads": "npy headers only (mmap, no full read)",
            "purpose": "input and interface preflight only",
        },
        "old_artifacts": old_artifacts,
        "protocol_pins": {"checked": protocol_pins, "count": len(protocol_pins)},
        "source_pins": signal_labels,
        "label_binding": {
            "rule": signal_labels["binding_rule"],
            "checked": signal_labels["binding_checked"],
            "mismatches": signal_labels["binding_mismatches"],
        },
        "cohort": cohort,
        "state_cache": cache_rows,
        "fold_contract": fold_contract,
        "reusable_api": reuse,
        "reserved_interfaces": {
            "implemented": False,
            "reason": "reserved now so card execution does not invent ad hoc interfaces after seeing results",
            "smoke_policy": {
                "target_scope": "restrict target units/animals only; keep each fold's complete source donor pool",
                "reason": "avoid comparing an old full-trained forward (all donors) with a new control trained on a reduced smoke donor pool",
                "target_selection": "fixed in advance from metadata (AN coverage plus the animal 23 partial-repeat case); never selected by loss",
                "example_from_accepted_round": "old smoke preset animals 1/15/17/23 from metadata, including AN0/AN1 and animal 23's 1-of-2 record support",
                "claim_status": "wiring proof only; no scientific conclusion",
            },
            "generic_affine_ridge": {
                "old_core_limit": "core.weighted_state_moments and core.fit_affine_ridge hard-require input dimension 3",
                "card3_need": "ordered (m, d) 6-input affine map for the temporal-order card",
                "contract": "Y = b + A X with 3 outputs; weighted sum of squared output losses + lambda*||A||_F^2; intercept b unpenalized; no extra feature L2; report component-mean MSE",
                "implementation_location": "local minimal helper inside the new round supporting dimension 3 or 6",
                "reuse": "old normalizer and score helpers may be imported; old core must not be edited or monkeypatched",
            },
            "normalizer_source_blocks": {
                "rule": "use the distinct union of the three ordered positions of every eligible triple",
                "reason": "prevents dropping the first state of a triple",
                "verified_fact": "all 230 states are ready and every trace has L>=3; the triple-position union equals all 230 states across the 65 traces",
            },
        },
        "environment": environment(),
        "blockers": hard_failures,
        "pending_outside_ownership": {
            "design_and_protocol": "awaiting ToyoshimaTemporalDesignReview freeze",
            "card_release": "Cards 1-3 remain locked until Parent explicitly releases card 1, then review 1, then card 2, then review 2, then card 3, then review 3.",
            "no_scientific_gate": "No scientific win/loss gate and no extra menus are part of this round.",
        },
        "write_scope": {
            "owned": "experiments/toyoshima_temporal_order_round/* except DESIGN.zh-CN.md, protocol.json, review/; .slim/deepwork/toyoshima-temporal-order-round.md",
            "read_only": "all sources and accepted artifacts outside the round",
        },
    }
    (HERE / "preflight.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "blockers": hard_failures,
        "old_artifacts": f"{old_artifacts['matched']}/{old_artifacts['count']}",
        "source_pins": f"{signal_labels['matched']}/{signal_labels['count']}",
        "binding_mismatches": len(signal_labels["binding_mismatches"]),
        "states": cache_rows["state_count"],
        "traces": cache_rows["traces"],
        "pairs": cache_rows["pair_counts"],
        "folds": fold_contract["folds"],
        "unit_status": fold_contract["unit_status_counts"],
        "target_pairs": fold_contract["target_pair_counts_from_cache"],
        "affine_replay_max_abs_diff": reuse["accepted_card3_reuse"]["affine_replay_max_abs_diff"],
    }
    print(json.dumps(summary, indent=2))
    return 0 if not hard_failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

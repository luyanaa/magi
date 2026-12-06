"""Create-only metadata receipt and gated state-sufficiency experiment runner."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from experiments.toyoshima_state_sufficiency import state_core as core

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CARD_REL = "experiments/toyoshima_state_sufficiency/CARD.zh-CN.md"
PROTOCOL_REL = "experiments/toyoshima_state_sufficiency/protocol.json"
PLAN_REL = "experiments/toyoshima_state_sufficiency/source_plan.json"
RUNNER_REL = "experiments/toyoshima_state_sufficiency/runner.py"
CORE_REL = "experiments/toyoshima_state_sufficiency/state_core.py"
SCHEMA_REL = "experiments/toyoshima_state_sufficiency/result_schema.json"
TESTS_REL = "experiments/toyoshima_state_sufficiency/test_state_sufficiency.py"
RECEIPT_REL = "experiments/toyoshima_state_sufficiency/run_receipt_revision_2.json"
SMOKE_RESULT_REL = "experiments/toyoshima_state_sufficiency/smoke_results.json"
FULL_RESULT_REL = "experiments/toyoshima_state_sufficiency/results.json"
SMOKE_TARGET_ANIMALS = ("1", "15", "17", "23")
THREAD_ENV_KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
REQUIRED_ENV = {"PYTHONDONTWRITEBYTECODE": "1", **{name: "1" for name in THREAD_ENV_KEYS}}

CANONICAL_PINS = {
    CARD_REL: "f7b96d1ba6f21eae412f81ed171f2beca493e02e02df951b2ccf2b7f10ba9a6d",
    PROTOCOL_REL: "d026ab4f8ebd4936ff1031d59c8661d62811d7b75dc4af3c5d3db32c548f8917",
    PLAN_REL: "9500b98e00c7890bbceafe84236929005976c6628daedf4bb199507ae96dbafe",
}
HELPER_REFERENCES = (
    ("experiments/toyoshima_invariant_direction/run_experiment.py", "780583eea7ee746ffe6dff91ac2803d2076479ebfa2464aa0713497bcf234f36"),
    ("experiments/toyoshima_observable_state/pure_core.py", "771c725732123c0bfa0b1ce1649ba6a8fcab6a52ca0353ad4bbbfec5587a742f"),
    ("experiments/toyoshima_observable_state/produce.py", "191a50b93521dcf70f6493cf071d723f82ad88704f0653d9010cb0e598369cbf"),
)


class PreflightError(RuntimeError):
    pass


def project_path(relative_or_absolute: str | Path) -> Path:
    path = Path(relative_or_absolute)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_environment() -> dict[str, str]:
    values = {name: os.environ.get(name, "") for name in ("PYTHONDONTWRITEBYTECODE",) + THREAD_ENV_KEYS}
    bad = {name: value for name, value in values.items() if value != "1"}
    if bad:
        raise PreflightError(f"required single-thread/no-bytecode environment is not set to 1: {bad}")
    return values


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PreflightError(f"JSON artifact must be an object: {path}")
    return value


def _assert_file_hash(relative: str, expected: str) -> Path:
    path = project_path(relative)
    if not path.is_file():
        raise PreflightError(f"pinned file is missing: {relative}")
    actual = sha256_file(path)
    if actual != expected:
        raise PreflightError(f"pinned SHA-256 mismatch for {relative}: expected {expected}, observed {actual}")
    return path


def load_frozen_study() -> tuple[dict[str, Any], dict[str, Any]]:
    for relative, expected in CANONICAL_PINS.items():
        _assert_file_hash(relative, expected)
    protocol = _read_json(project_path(PROTOCOL_REL))
    plan = _read_json(project_path(PLAN_REL))
    canonical = protocol.get("canonical_artifacts", {})
    if canonical.get("card", {}).get("path") != CARD_REL or canonical.get("card", {}).get("sha256") != CANONICAL_PINS[CARD_REL]:
        raise PreflightError("protocol CARD pin is not the frozen canonical identity")
    if canonical.get("metadata_source_plan", {}).get("path") != PLAN_REL or canonical.get("metadata_source_plan", {}).get("sha256") != CANONICAL_PINS[PLAN_REL]:
        raise PreflightError("protocol source-plan pin is not the frozen canonical identity")
    if len(plan.get("records", [])) != 20:
        raise PreflightError("source plan does not contain the frozen 20 records")
    cohort = plan.get("cohort", {})
    expected_counts = {
        "record_count": 20,
        "distinct_animals": 17,
        "animal_an_units": 19,
        "record_anchor_count": 65,
        "record_neuron_slots": 80,
        "episode_neuron_slots": 260,
        "animal_an_neuron_units": 76,
        "anesthesia_neuron_strata": 8,
    }
    for name, expected in expected_counts.items():
        if cohort.get(name) != expected:
            raise PreflightError(f"source-plan cohort count changed for {name}: {cohort.get(name)!r}")
    return protocol, plan


def validate_source_plan_geometry(plan: Mapping[str, Any]) -> None:
    records = plan.get("records", [])
    seen_record_ids: set[str] = set()
    anchor_total = 0
    for record in records:
        record_id = str(record["sample_id"])
        if record_id in seen_record_ids:
            raise PreflightError(f"duplicate record identity in source plan: {record_id}")
        seen_record_ids.add(record_id)
        frames = int(record["frames"])
        ncycles = int(record["N"])
        first = float(record["first_frame"])
        half = float(record["half_period_frames"])
        if math.floor((frames - first) / (2 * half)) != ncycles:
            raise PreflightError(f"cycle count no longer follows frozen binary64 rule in record {record_id}")
        boundaries = [core.cycle_boundary(first, half, k) for k in range(ncycles + 1)]
        if boundaries[0] != math.floor(first) or boundaries[-1] > frames or any(right <= left for left, right in zip(boundaries, boundaries[1:])):
            raise PreflightError(f"cycle boundary construction failed for record {record_id}")
        if len(record.get("anchors", [])) != ncycles - 12 or int(record["anchor_count"]) != ncycles - 12:
            raise PreflightError(f"anchor count changed in record {record_id}")

        def check_block(spec: Mapping[str, Any], start: int, stop: int) -> None:
            expected_cycles = [[boundaries[k], boundaries[k + 1]] for k in range(start, stop)]
            expected_frames = [expected_cycles[0][0], expected_cycles[-1][1]]
            if spec.get("cycle_interval") != [start, stop] or spec.get("cycle_frame_bounds") != expected_cycles or spec.get("frame_bounds") != expected_frames:
                raise PreflightError(f"planned integer frame bounds differ from frozen geometry: record={record_id}, interval={[start, stop]}")

        check_block(record["P"], 0, 3)
        check_block(record["guard"], 3, 4)
        for anchor_index, anchor in enumerate(record["anchors"]):
            check_block(anchor["H"], 4 + anchor_index, 7 + anchor_index)
            check_block(anchor["C"], 7 + anchor_index, 10 + anchor_index)
            check_block(anchor["F"], 10 + anchor_index, 13 + anchor_index)
        anchor_total += len(record["anchors"])
    if len(seen_record_ids) != 20 or anchor_total != 65:
        raise PreflightError("source plan record/anchor membership differs from the frozen cohort")


def _dependency_entries(protocol: Mapping[str, Any]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for dependency in protocol.get("source_dependencies", []):
        relative = str(dependency["path"])
        expected = str(dependency["sha256"])
        path = _assert_file_hash(relative, expected)
        entries.append({"path": relative, "resolved_path": path.as_posix(), "sha256": expected})
    return entries


def _helper_entries() -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for relative, expected in HELPER_REFERENCES:
        path = _assert_file_hash(relative, expected)
        entries.append({"path": relative, "sha256": expected})
    return entries


def _code_hashes() -> dict[str, dict[str, str]]:
    mapping = {
        "card": CARD_REL,
        "protocol": PROTOCOL_REL,
        "source_plan": PLAN_REL,
        "runner": RUNNER_REL,
        "state_core": CORE_REL,
        "result_schema": SCHEMA_REL,
        "tests": TESTS_REL,
    }
    result: dict[str, dict[str, str]] = {}
    for key, relative in mapping.items():
        path = project_path(relative)
        if not path.is_file():
            raise PreflightError(f"code-bound artifact is missing: {relative}")
        result[key] = {"path": relative, "sha256": sha256_file(path)}
    return result


def _read_label_lines(path: Path) -> list[str]:
    try:
        labels = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise PreflightError(f"cannot read literal label file {path}: {exc}") from exc
    if any(label == "" for label in labels) or len(labels) != len(set(labels)):
        raise PreflightError(f"literal labels must be nonempty and unique within file: {path}")
    return labels


def _literal_rows_from_labels(labels: Sequence[str], record_id: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for neuron in core.LITERAL_NEURONS:
        positions = [index + 1 for index, label in enumerate(labels) if label == neuron]
        if len(positions) > 1:
            raise PreflightError(f"literal primary label is duplicated in record {record_id}: {neuron}")
        if positions:
            result[neuron] = {"status": "present", "line_1based": positions[0]}
        else:
            result[neuron] = {"status": "missing_label", "line_1based": None}
    return result


def _read_npy_header(path: Path) -> dict[str, Any]:
    try:
        mapped = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:
        raise PreflightError(f"cannot inspect NPY header without loading array values: {path}: {exc}") from exc
    try:
        header = {"shape": [int(value) for value in mapped.shape], "dtype": str(mapped.dtype), "array_nbytes": int(mapped.nbytes)}
    finally:
        del mapped
    return header


def _expected_input_entries(plan: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any], str]]:
    entries: list[tuple[str, Mapping[str, Any], str]] = []
    for record in plan["records"]:
        record_id = str(record["sample_id"])
        entries.append((record_id, record, "signal"))
        entries.append((record_id, record, "labels"))
    return entries


def _pin_and_validate_inputs(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    input_rows: list[dict[str, Any]] = []
    for record_id, record, kind in _expected_input_entries(plan):
        spec = record[kind]
        relative = str(spec["path"])
        path = project_path(relative)
        if not path.is_file():
            raise PreflightError(f"current source input is missing: {relative}")
        actual_sha = sha256_file(path)
        expected_sha = str(spec["sha256"])
        if actual_sha != expected_sha:
            raise PreflightError(f"current source input SHA-256 differs from source plan: {relative}")
        if kind == "signal":
            header = _read_npy_header(path)
            expected_header = {"shape": list(spec["shape"]), "dtype": str(spec["dtype"]), "array_nbytes": int(spec["array_nbytes"])}
            if header != expected_header or header["dtype"] != "float32" or len(header["shape"]) != 2:
                raise PreflightError(f"processed signal header differs from metadata-only source plan: {relative}")
            labels = None
            input_kind = "signal_npy"
        else:
            labels = _read_label_lines(path)
            if len(labels) != int(spec["line_count"]):
                raise PreflightError(f"literal label line count differs from source plan: {relative}")
            literal_rows = _literal_rows_from_labels(labels, record_id)
            if literal_rows != spec["literal_primary_rows"]:
                raise PreflightError(f"literal primary rows differ from source plan: {relative}")
            header = None
            input_kind = "literal_labels"
        input_rows.append({
            "kind": input_kind,
            "record_id": record_id,
            "path": relative,
            "resolved_path": path.as_posix(),
            "sha256": actual_sha,
            "header": header,
            "literal_labels_in_file_order": labels,
        })
    if len(input_rows) != 40:
        raise PreflightError(f"metadata receipt requires exactly 40 signal/label inputs, found {len(input_rows)}")
    return input_rows


def _runtime_info(thread_environment: Mapping[str, str]) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "thread_environment": dict(thread_environment),
    }


def write_create_only_json(relative: str, value: Mapping[str, Any]) -> None:
    path = project_path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError:
        raise FileExistsError(f"create-only output already exists: {relative}")


def freeze_metadata_receipt() -> dict[str, Any]:
    thread_environment = check_environment()
    protocol, plan = load_frozen_study()
    validate_source_plan_geometry(plan)
    dependencies = _dependency_entries(protocol)
    helpers = _helper_entries()
    inputs = _pin_and_validate_inputs(plan)
    code_hashes = _code_hashes()
    receipt = {
        "schema": "toyoshima_state_sufficiency_run_receipt_v1",
        "status": "REVIEWED_METADATA_ONLY_NO_Y_VALUES_READ",
        "study": "toyoshima_state_sufficiency",
        "metadata_only": True,
        "signal_values_read": False,
        "code_hashes": code_hashes,
        "source_dependencies": dependencies,
        "helper_references": helpers,
        "inputs": inputs,
        "runtime": _runtime_info(thread_environment),
        "code_bound_output_paths": {
            "receipt": RECEIPT_REL,
            "smoke": SMOKE_RESULT_REL,
            "full": FULL_RESULT_REL,
        },
    }
    write_create_only_json(RECEIPT_REL, receipt)
    return receipt


def verify_metadata_receipt() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    thread_environment = check_environment()
    receipt_path = project_path(RECEIPT_REL)
    if not receipt_path.is_file():
        raise PreflightError(f"metadata-only reviewed {RECEIPT_REL} is required before any real phase")
    receipt = _read_json(receipt_path)
    if receipt.get("schema") != "toyoshima_state_sufficiency_run_receipt_v1" or receipt.get("status") != "REVIEWED_METADATA_ONLY_NO_Y_VALUES_READ":
        raise PreflightError("run receipt is not the expected reviewed metadata-only contract")
    if receipt.get("metadata_only") is not True or receipt.get("signal_values_read") is not False:
        raise PreflightError("run receipt does not certify metadata-only preflight")
    protocol, plan = load_frozen_study()
    validate_source_plan_geometry(plan)
    current_code_hashes = _code_hashes()
    if receipt.get("code_hashes") != current_code_hashes:
        raise PreflightError("source code or frozen-study artifact hashes changed after metadata receipt")
    expected_dependencies = _dependency_entries(protocol)
    if receipt.get("source_dependencies") != expected_dependencies:
        raise PreflightError("source dependency identities changed after metadata receipt")
    expected_helpers = _helper_entries()
    if receipt.get("helper_references") != expected_helpers:
        raise PreflightError("referenced legacy helper identities changed after metadata receipt")
    current_inputs = _pin_and_validate_inputs(plan)
    if receipt.get("inputs") != current_inputs:
        raise PreflightError("one or more current signal/label hashes or headers differ from the reviewed receipt")
    expected_paths = {"receipt": RECEIPT_REL, "smoke": SMOKE_RESULT_REL, "full": FULL_RESULT_REL}
    if receipt.get("code_bound_output_paths") != expected_paths:
        raise PreflightError("receipt output paths are not the fixed create-only paths")
    if receipt.get("runtime") != _runtime_info(thread_environment):
        raise PreflightError("Python, NumPy, or required thread environment changed after metadata receipt")
    return receipt, protocol, plan


def _unit_id(animal: str, anesthesia: int, neuron: str) -> str:
    return f"animal={animal}|AN={anesthesia}|neuron={neuron}"


def _record_neuron_id(record_id: str, neuron: str) -> str:
    return f"record={record_id}|neuron={neuron}"


def _episode_id(record_id: str, anchor_index: int, neuron: str) -> str:
    return f"record={record_id}|anchor={anchor_index}|neuron={neuron}"


def _block_id(record_id: str, anchor_index: int | None, neuron: str, name: str) -> str:
    if name == "P":
        return f"record={record_id}|neuron={neuron}|block=P"
    return f"record={record_id}|anchor={anchor_index}|neuron={neuron}|block={name}"


def _block_row(record: Mapping[str, Any], neuron: str, anchor_index: int | None, name: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    cycle_bounds = [tuple(pair) for pair in spec["cycle_frame_bounds"]]
    centers = [core.cycle_center(pair) for pair in cycle_bounds]
    coefficients = core.contrast_coefficients(cycle_bounds)
    return {
        "block_id": _block_id(str(record["sample_id"]), anchor_index, neuron, name),
        "record_id": str(record["sample_id"]),
        "animal": str(record["animal"]),
        "AN": int(record["anesthesia"]),
        "neuron": neuron,
        "block": name,
        "anchor_index": anchor_index,
        "cycle_interval": [int(value) for value in spec["cycle_interval"]],
        "cycle_frame_bounds": [[int(value) for value in pair] for pair in spec["cycle_frame_bounds"]],
        "frame_bounds": [int(value) for value in spec["frame_bounds"]],
        "cycle_centers_exact": [core.fraction_text(value) for value in centers],
        "contrast_coefficients_exact": [core.fraction_text(value) for value in coefficients],
        "cycle_means_exact": None,
        "U_tilde_exact": None,
        "s2_exact": None,
        "psi": None,
        "sign": None,
        "finite_counts_by_cycle": None,
        "exact_constant_pair": None,
        "status": "not_extracted",
    }


def build_fixed_slots(plan: Mapping[str, Any]) -> dict[str, Any]:
    block_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    episode_by_id: dict[str, dict[str, Any]] = {}
    record_rows: list[dict[str, Any]] = []
    record_row_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    record_meta = {str(row["sample_id"]): row for row in plan["records"]}
    units: dict[str, dict[str, Any]] = {}
    unit_episode_ids: dict[str, list[str]] = defaultdict(list)
    anchor_ids_by_record: dict[str, tuple[str, ...]] = {}
    anchor_counts: dict[str, int] = {}

    for record in plan["records"]:
        record_id = str(record["sample_id"])
        animal = str(record["animal"])
        anesthesia = int(record["anesthesia"])
        anchor_count = int(record["anchor_count"])
        anchor_counts[record_id] = anchor_count
        anchor_ids_by_record[record_id] = tuple(str(index) for index in range(anchor_count))
        for neuron in core.LITERAL_NEURONS:
            unit_id = _unit_id(animal, anesthesia, neuron)
            if unit_id not in units:
                key = f"{animal}|{anesthesia}"
                expected_records = tuple(str(value) for value in plan["cohort"]["expected_record_repeats_by_animal_an"][key])
                units[unit_id] = {"target_unit_id": unit_id, "animal": animal, "AN": anesthesia, "neuron": neuron, "expected_record_ids": expected_records}
            record_row = {
                "record_neuron_id": _record_neuron_id(record_id, neuron),
                "target_unit_id": unit_id,
                "record_id": record_id,
                "animal": animal,
                "AN": anesthesia,
                "neuron": neuron,
                "expected_anchor_ids": list(anchor_ids_by_record[record_id]),
                "status": "not_processed",
                "losses": None,
                "deltas": None,
            }
            record_rows.append(record_row)
            record_row_by_key[(record_id, neuron)] = record_row
            p_spec = record["P"]
            p_row = _block_row(record, neuron, None, "P", p_spec)
            block_rows.append(p_row)
            for anchor_index, anchor in enumerate(record["anchors"]):
                episode_id = _episode_id(record_id, anchor_index, neuron)
                refs: dict[str, str] = {"P": p_row["block_id"]}
                for name in ("H", "C", "F"):
                    row = _block_row(record, neuron, anchor_index, name, anchor[name])
                    block_rows.append(row)
                    refs[name] = row["block_id"]
                episode = {
                    "episode_id": episode_id,
                    "target_unit_id": unit_id,
                    "record_id": record_id,
                    "animal": animal,
                    "AN": anesthesia,
                    "neuron": neuron,
                    "anchor_index": anchor_index,
                    "block_refs": refs,
                    "target_weight_exact": core.fraction_text(Fraction(1, len(units[unit_id]["expected_record_ids"]) * anchor_count)),
                    "target_status": "not_processed",
                    "target_extrapolation_diagnostics": None,
                    "models": {model: {"status": "not_run", "prediction": None, "loss": None, "weighted_leverage": None} for model in core.MODEL_NAMES},
                    "psi_F_exact_constant_pair": None,
                }
                episode_rows.append(episode)
                episode_by_id[episode_id] = episode
                unit_episode_ids[unit_id].append(episode_id)

    if len(block_rows) != 860 or len(episode_rows) != 260 or len(record_rows) != 80 or len(units) != 76:
        raise PreflightError(f"fixed slot dimensions changed: blocks={len(block_rows)}, episodes={len(episode_rows)}, records={len(record_rows)}, units={len(units)}")
    return {
        "record_meta": record_meta,
        "block_rows": block_rows,
        "episode_rows": episode_rows,
        "episode_by_id": episode_by_id,
        "record_rows": record_rows,
        "record_row_by_key": record_row_by_key,
        "units": units,
        "unit_episode_ids": unit_episode_ids,
        "anchor_ids_by_record": anchor_ids_by_record,
        "anchor_counts": anchor_counts,
    }


def _store_block_state(row: dict[str, Any], state: core.ExactBlockState) -> None:
    row["cycle_means_exact"] = None if state.cycle_means is None else [core.fraction_text(value) for value in state.cycle_means]
    row["U_tilde_exact"] = core.fraction_text(state.u_tilde)
    row["s2_exact"] = core.fraction_text(state.s2)
    row["psi"] = state.psi
    row["sign"] = state.sign
    row["finite_counts_by_cycle"] = list(state.finite_counts)
    pair = state.exact_constant_pair
    row["exact_constant_pair"] = None if pair is None else [pair[0], core.fraction_text(pair[1])]
    row["status"] = state.status


def extract_block_states(plan: Mapping[str, Any], slots: Mapping[str, Any]) -> dict[str, core.ExactBlockState | None]:
    """Read only the selected float32 neuron series and frozen block frame slices."""
    states: dict[str, core.ExactBlockState | None] = {}
    block_rows_by_record_neuron: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in slots["block_rows"]:
        block_rows_by_record_neuron[(row["record_id"], row["neuron"])].append(row)
    for record in plan["records"]:
        record_id = str(record["sample_id"])
        signal_path = project_path(record["signal"]["path"])
        label_path = project_path(record["labels"]["path"])
        labels = _read_label_lines(label_path)
        if len(labels) != int(record["labels"]["line_count"]) or _literal_rows_from_labels(labels, record_id) != record["labels"]["literal_primary_rows"]:
            raise PreflightError(f"literal label mapping changed during extraction for record {record_id}")
        signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        try:
            if list(signal.shape) != list(record["signal"]["shape"]) or str(signal.dtype) != "float32":
                raise PreflightError(f"signal header changed after receipt verification for record {record_id}")
            for neuron in core.LITERAL_NEURONS:
                label_spec = record["labels"]["literal_primary_rows"][neuron]
                rows = block_rows_by_record_neuron[(record_id, neuron)]
                if label_spec["status"] != "present":
                    for row in rows:
                        row["status"] = "missing_label"
                        states[row["block_id"]] = None
                    continue
                channel_index = int(label_spec["line_1based"]) - 1
                if channel_index < 0 or channel_index >= signal.shape[0]:
                    raise PreflightError(f"literal label row is outside signal channel axis in record {record_id}")
                series = signal[channel_index]
                for row in rows:
                    state = core.block_state(series, row["cycle_frame_bounds"])
                    _store_block_state(row, state)
                    states[row["block_id"]] = state
        finally:
            del signal
    if len(states) != 860:
        raise PreflightError(f"expected 860 distinct block states, found {len(states)}")
    return states


def _episode_state(episode: Mapping[str, Any], states: Mapping[str, core.ExactBlockState | None]) -> dict[str, Any]:
    blocks = {name: states.get(block_id) for name, block_id in episode["block_refs"].items()}
    unsupported = [name for name in ("P", "H", "C", "F") if blocks.get(name) is None or blocks[name].status != "supported"]
    if unsupported:
        statuses = ["missing_label" if blocks.get(name) is None else blocks[name].status for name in unsupported]
        return {"status": "unsupported_episode", "unsupported_blocks": unsupported, "block_statuses": statuses, "blocks": blocks}
    c_state = blocks["C"]
    return {
        "status": "supported",
        "unsupported_blocks": [],
        "block_statuses": [],
        "blocks": blocks,
        "sign_C": int(c_state.sign),
        "psi_C": float(c_state.psi),
        "psi_P": float(blocks["P"].psi),
        "psi_H": float(blocks["H"].psi),
        "psi_F": float(blocks["F"].psi),
        "exact_pair_F": blocks["F"].exact_constant_pair,
    }


def _range_from_episodes(episodes: Sequence[Mapping[str, Any]], feature: str) -> dict[str, float] | None:
    values = [float(episode[feature]) for episode in episodes if episode.get("status") == "supported"]
    if not values:
        return None
    return {"min": float(min(values)), "max": float(max(values))}


def _fit_diagnostic_row(fit: core.WLSFit, k: int) -> dict[str, Any]:
    return {
        "status": fit.status,
        "K": int(k),
        "n_rows": fit.n_rows,
        "p_columns": fit.n_columns,
        "rank": fit.rank,
        "nominal_df": fit.nominal_df,
        "tau": fit.tau,
        "sigma_max": fit.sigma_max,
        "column_names": list(fit.column_names),
        "source_column_norms": list(fit.column_norms),
        "singular_values": list(fit.singular_values),
        "beta_basis": "original_unscaled_declared_columns",
        "beta": None if fit.beta is None else list(fit.beta),
    }


def _empty_fit_diagnostic(status: str) -> dict[str, Any]:
    return {"status": status, "K": 0, "n_rows": 0, "p_columns": 0, "rank": None, "nominal_df": None, "tau": None, "sigma_max": None, "column_names": [], "source_column_norms": [], "singular_values": [], "beta_basis": "original_unscaled_declared_columns", "beta": None}


def _unrequested_fit_diagnostic(model: str) -> dict[str, Any]:
    return _empty_fit_diagnostic("not_requested_smoke")


def _target_ranges_for_unit(unit: Mapping[str, Any], slots: Mapping[str, Any], episode_data: Mapping[str, Mapping[str, Any]]) -> dict[str, Any] | None:
    episode_ids = [
        _episode_id(record_id, anchor_index, str(unit["neuron"]))
        for record_id in unit["expected_record_ids"]
        for anchor_index in range(int(slots["record_meta"][str(record_id)]["anchor_count"]))
    ]
    episodes = [episode_data.get(episode_id) for episode_id in episode_ids]
    if any(episode is None or episode.get("status") != "supported" for episode in episodes):
        return None
    return {feature: _range_from_episodes(episodes, feature) for feature in ("psi_C", "psi_P", "psi_H", "psi_F")}


def _donor_episodes_for_fold(
    unit: Mapping[str, Any],
    plan: Mapping[str, Any],
    slots: Mapping[str, Any],
    episode_data: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str], list[dict[str, Any]], list[str], dict[str, tuple[str, ...]]]:
    target_animal = str(unit["animal"])
    anesthesia = int(unit["AN"])
    neuron = str(unit["neuron"])
    records = plan["records"]
    pool_record_ids = [str(record["sample_id"]) for record in records]
    heldout_ids = list(core.holdout_record_ids(records, target_animal))
    candidate_animals = sorted({str(record["animal"]) for record in records if int(record["anesthesia"]) == anesthesia and str(record["animal"]) != target_animal}, key=lambda value: int(value))
    cohort_map = plan["cohort"]["expected_record_repeats_by_animal_an"]
    record_meta = slots["record_meta"]
    eligible: list[str] = []
    excluded: list[dict[str, Any]] = []
    source_episode_ids: list[str] = []
    expected_records_by_animal: dict[str, tuple[str, ...]] = {}
    for donor in candidate_animals:
        key = f"{donor}|{anesthesia}"
        expected_records = tuple(str(value) for value in cohort_map[key])
        expected_records_by_animal[donor] = expected_records
        invalid_episode_ids: list[str] = []
        failure_statuses: list[str] = []
        donor_ids: list[str] = []
        for record_id in expected_records:
            record = record_meta[record_id]
            for anchor_index in range(int(record["anchor_count"])):
                episode_id = _episode_id(record_id, anchor_index, neuron)
                donor_ids.append(episode_id)
                item = episode_data.get(episode_id)
                if item is None or item.get("status") != "supported":
                    invalid_episode_ids.append(episode_id)
                    if item is None:
                        failure_statuses.append("missing_expected_episode")
                    else:
                        failure_statuses.extend(item.get("block_statuses", []) or [item.get("status", "unsupported")])
        if invalid_episode_ids:
            excluded.append({
                "animal": donor,
                "expected_record_ids": list(expected_records),
                "unsupported_episode_ids": invalid_episode_ids,
                "reason": sorted(set(failure_statuses)),
            })
            continue
        eligible.append(donor)
        source_episode_ids.extend(donor_ids)
    return pool_record_ids, heldout_ids, excluded, eligible, {animal: tuple(ids) for animal, ids in expected_records_by_animal.items()} | {"__source_episode_ids__": tuple(source_episode_ids)}


def _target_extrapolation_flags(target_episode: Mapping[str, Any], source_ranges: Mapping[str, Any]) -> dict[str, bool]:
    """Shared range diagnostics include psi_F, but never alter predictors or scoring membership."""
    flags: dict[str, bool] = {}
    for feature in ("psi_C", "psi_P", "psi_H", "psi_F"):
        bounds = source_ranges.get(feature)
        value = target_episode.get(feature)
        flags[feature] = bool(bounds is not None and value is not None and (float(value) < bounds["min"] or float(value) > bounds["max"]))
    return flags


def _score_requested_unit(
    unit: Mapping[str, Any],
    slots: Mapping[str, Any],
    episode_data: Mapping[str, Mapping[str, Any]],
    episode_output_by_id: Mapping[str, dict[str, Any]],
    fit_objects: Mapping[str, core.WLSFit],
    categories: Sequence[int],
    source_ranges: Mapping[str, Any],
) -> tuple[str, dict[str, Any] | None, list[dict[str, Any]]]:
    record_ids = tuple(str(value) for value in unit["expected_record_ids"])
    target_ids = [
        _episode_id(record_id, anchor_index, str(unit["neuron"]))
        for record_id in record_ids
        for anchor_index in range(int(slots["record_meta"][record_id]["anchor_count"]))
    ]
    target_episodes = [episode_data.get(episode_id) for episode_id in target_ids]
    if any(item is None or item.get("status") != "supported" for item in target_episodes):
        return "unsupported_target_unit", None, []
    target_values = [item for item in target_episodes if item is not None]
    unseen = sorted({int(item["sign_C"]) for item in target_values} - set(categories))
    if unseen:
        return "undefined_source_sign_category", None, []
    if any(fit_objects.get(model) is None or fit_objects[model].status != "full_rank" for model in core.MODEL_NAMES):
        return "undefined_source_fit", None, []

    episode_losses: dict[tuple[str, str], dict[str, float]] = {}
    target_summary_rows: list[dict[str, Any]] = []
    target_weights = core.hierarchical_target_weights(
        [{"record_id": episode_output_by_id[episode_id]["record_id"]} for episode_id in target_ids],
        record_ids,
        slots["anchor_counts"],
    )
    for episode_id, episode_item, exact_weight in zip(target_ids, target_values, target_weights):
        output = episode_output_by_id[episode_id]
        if output["target_weight_exact"] != core.fraction_text(exact_weight):
            raise PreflightError("stored target episode weight differs from the metadata-planned weight")
        output["target_status"] = "scored"
        output["psi_F_exact_constant_pair"] = None if episode_item["exact_pair_F"] is None else [episode_item["exact_pair_F"][0], core.fraction_text(episode_item["exact_pair_F"][1])]
        output["target_extrapolation_diagnostics"] = _target_extrapolation_flags(episode_item, source_ranges)
        losses: dict[str, float] = {}
        for model in core.MODEL_NAMES:
            row, _, row_status = core.predictor_row(model, episode_item["sign_C"], episode_item["psi_C"], episode_item["psi_P"], episode_item["psi_H"], categories)
            if row_status != "supported" or row is None:
                return "undefined_source_sign_category", None, []
            prediction, leverage, prediction_status = core.predict_and_leverage(fit_objects[model], row)
            if prediction_status != "supported" or prediction is None or leverage is None:
                return "undefined_prediction", None, []
            error = float(episode_item["psi_F"] - prediction)
            loss = float(error * error)
            if not math.isfinite(loss):
                return "undefined_prediction", None, []
            losses[model] = loss
            output["models"][model] = {
                "status": "scored",
                "prediction": prediction,
                "loss": loss,
                "weighted_leverage": leverage,
            }
        episode_key = (output["record_id"], str(output["anchor_index"]))
        episode_losses[episode_key] = losses
        target_summary_rows.append({
            "target_unit_id": unit["target_unit_id"],
            "psi_F": episode_item["psi_F"],
            "exact_pair": episode_item["exact_pair_F"],
            "weight": exact_weight,
        })
    aggregate = core.aggregate_target_unit_losses(
        record_ids,
        slots["anchor_ids_by_record"],
        episode_losses,
        target_weights,
    )
    if aggregate["status"] != "complete":
        return "unsupported_target_unit", None, []
    return "scored", {"losses": aggregate["losses"], "record_losses": aggregate["record_losses"]}, target_summary_rows


def summarize_result_strata(
    unit_rows: Sequence[Mapping[str, Any]],
    target_episode_rows: Sequence[Mapping[str, Any]],
    phase: str,
) -> list[dict[str, Any]]:
    """Use the result contract's target_unit_id through unit aggregation and stratum summaries."""
    if phase not in ("smoke", "full"):
        raise ValueError(f"unknown phase: {phase}")
    rows: list[dict[str, Any]] = []
    for anesthesia in (0, 1):
        for neuron in core.LITERAL_NEURONS:
            stratum_units = [row for row in unit_rows if int(row["AN"]) == anesthesia and row["neuron"] == neuron]
            stratum_unit_ids = {str(row["target_unit_id"]) for row in stratum_units}
            selected_episodes = [row for row in target_episode_rows if str(row["target_unit_id"]) in stratum_unit_ids]
            summary = core.summarize_stratum(stratum_units, selected_episodes)
            requested_count = sum(bool(row["requested"]) for row in stratum_units)
            unrequested_count = len(stratum_units) - requested_count
            status = summary["status"]
            if phase == "smoke" and unrequested_count:
                status = "partial_smoke" if summary["complete_estimable_units"] else "partial_smoke_empty_common_domain"
            rows.append({
                "stratum_id": f"AN={anesthesia}|neuron={neuron}",
                "AN": anesthesia,
                "neuron": neuron,
                "requested_units": requested_count,
                "unrequested_units": unrequested_count,
                "status": status,
                "expected_units": summary["expected_units"],
                "complete_estimable_units": summary["complete_estimable_units"],
                "primary_mean_delta": summary["primary_mean_delta"],
                "delta_median": summary["delta_median"],
                "delta_range": summary["delta_range"],
                "delta_sign_counts": summary["delta_sign_counts"],
                "psi_F_range": summary["psi_F_range"],
                "psi_F_weighted_population_variance": summary["psi_F_weighted_population_variance"],
                "exact_constant_psi_F": summary["exact_constant_psi_F"],
            })
    return rows


def run_phase(phase: str) -> dict[str, Any]:
    if phase not in ("smoke", "full"):
        raise PreflightError(f"unknown phase: {phase}")
    result_relative = SMOKE_RESULT_REL if phase == "smoke" else FULL_RESULT_REL
    result_path = project_path(result_relative)
    if result_path.exists():
        raise FileExistsError(f"create-only output already exists: {result_relative}")
    receipt, protocol, plan = verify_metadata_receipt()
    slots = build_fixed_slots(plan)
    states = extract_block_states(plan, slots)
    episode_data = {episode_id: _episode_state(episode, states) for episode_id, episode in slots["episode_by_id"].items()}
    episode_output_by_id = slots["episode_by_id"]
    unit_rows_by_id: dict[str, dict[str, Any]] = {}
    source_fold_rows: list[dict[str, Any]] = []
    target_summary_rows: list[dict[str, Any]] = []
    source_pool_record_ids = [str(record["sample_id"]) for record in plan["records"]]
    requested_animals = set(SMOKE_TARGET_ANIMALS) if phase == "smoke" else {str(record["animal"]) for record in plan["records"]}

    for unit_id in sorted(slots["units"], key=lambda value: (
        int(slots["units"][value]["animal"]), int(slots["units"][value]["AN"]), core.LITERAL_NEURONS.index(slots["units"][value]["neuron"])
    )):
        unit = slots["units"][unit_id]
        requested = str(unit["animal"]) in requested_animals
        pool_ids, heldout_ids, excluded_donors, eligible_donors, expected_records_with_episodes = _donor_episodes_for_fold(unit, plan, slots, episode_data)
        source_episode_ids = list(expected_records_with_episodes.pop("__source_episode_ids__", ()))
        fit_objects: dict[str, core.WLSFit] = {}
        categories: tuple[int, ...] = ()
        category_support: list[dict[str, Any]] = []
        source_ranges: dict[str, Any] = {feature: None for feature in ("psi_C", "psi_P", "psi_H", "psi_F")}
        source_episode_weights: list[dict[str, Any]] = []
        fits_out = {
            model: _empty_fit_diagnostic("no_source_rows_or_columns") if requested else _unrequested_fit_diagnostic(model)
            for model in core.MODEL_NAMES
        }
        fold_status = "not_requested_smoke" if not requested else "unsupported_no_eligible_donor"
        if requested and eligible_donors and source_episode_ids:
            source_items = [episode_data[episode_id] for episode_id in source_episode_ids]
            categories = tuple(sorted({int(item["sign_C"]) for item in source_items if item.get("status") == "supported"}))
            source_episode_metadata = [
                {"animal": slots["episode_by_id"][episode_id]["animal"], "record_id": slots["episode_by_id"][episode_id]["record_id"], "anchor_index": slots["episode_by_id"][episode_id]["anchor_index"]}
                for episode_id in source_episode_ids
            ]
            source_weights = core.hierarchical_source_weights(
                source_episode_metadata,
                eligible_donors,
                expected_records_with_episodes,
                slots["anchor_counts"],
            )
            weight_by_episode = dict(zip(source_episode_ids, source_weights))
            source_episode_weights = [
                {
                    "episode_id": episode_id,
                    "record_id": slots["episode_by_id"][episode_id]["record_id"],
                    "animal": slots["episode_by_id"][episode_id]["animal"],
                    "anchor_index": slots["episode_by_id"][episode_id]["anchor_index"],
                    "weight_exact": core.fraction_text(weight_by_episode[episode_id]),
                }
                for episode_id in source_episode_ids
            ]
            for category in categories:
                contributing_ids = [episode_id for episode_id in source_episode_ids if episode_data[episode_id]["sign_C"] == category]
                contributing_donors = sorted({slots["episode_by_id"][episode_id]["animal"] for episode_id in contributing_ids}, key=int)
                mass = sum((weight_by_episode[episode_id] for episode_id in contributing_ids), Fraction(0))
                category_support.append({
                    "s_C": category,
                    "episode_rows": len(contributing_ids),
                    "exact_weight_mass": core.fraction_text(mass),
                    "contributing_donor_animals": contributing_donors,
                    "distinct_donor_animal_count": len(contributing_donors),
                })
            source_ranges = {feature: _range_from_episodes(source_items, feature) for feature in ("psi_C", "psi_P", "psi_H", "psi_F")}
            for model in core.MODEL_NAMES:
                x_rows: list[tuple[float, ...]] = []
                y_values: list[float] = []
                for item in source_items:
                    row, _, row_status = core.predictor_row(model, item["sign_C"], item["psi_C"], item["psi_P"], item["psi_H"], categories)
                    if row_status != "supported" or row is None:
                        raise PreflightError("eligible source episode could not form a declared predictor row")
                    x_rows.append(row)
                    y_values.append(float(item["psi_F"]))
                fit = core.fit_weighted_ols(x_rows, y_values, source_weights, core.model_columns(model, categories))
                fit_objects[model] = fit
                fits_out[model] = _fit_diagnostic_row(fit, len(categories))
            fold_status = "fits_estimable" if all(fit_objects[model].status == "full_rank" for model in core.MODEL_NAMES) else "source_fit_undefined"
        elif requested and not eligible_donors:
            fold_status = "unsupported_no_eligible_donor"

        source_fold_row = {
            "target_unit_id": unit_id,
            "target_animal": str(unit["animal"]),
            "AN": int(unit["AN"]),
            "neuron": str(unit["neuron"]),
            "requested": requested,
            "status": fold_status,
            "source_pool_record_ids": pool_ids,
            "heldout_record_ids_all_AN": heldout_ids,
            "eligible_donor_animals": eligible_donors if requested else [],
            "excluded_donors": excluded_donors if requested else [],
            "eligible_source_episode_count": len(source_episode_ids) if requested else 0,
            "eligible_donor_count": len(eligible_donors) if requested else 0,
            "source_episode_weights": source_episode_weights if requested else [],
            "category_support": category_support if requested else [],
            "fits": fits_out,
            "source_ranges": source_ranges if requested and source_episode_ids else None,
            "target_ranges": _target_ranges_for_unit(unit, slots, episode_data) if requested else None,
        }
        if requested and source_episode_ids:
            for episode_id in slots["unit_episode_ids"][unit_id]:
                target_item = episode_data[episode_id]
                if target_item.get("status") == "supported":
                    episode_output_by_id[episode_id]["target_extrapolation_diagnostics"] = _target_extrapolation_flags(target_item, source_ranges)
        source_fold_rows.append(source_fold_row)

        unit_status = "not_requested_smoke" if not requested else fold_status
        aggregate: dict[str, Any] | None = None
        if requested and fold_status == "fits_estimable":
            unit_status, aggregate, unit_target_summary = _score_requested_unit(
                unit, slots, episode_data, episode_output_by_id, fit_objects, categories, source_ranges,
            )
            if aggregate is not None:
                target_summary_rows.extend(unit_target_summary)
        elif requested:
            target_ids = [episode_id for episode_id in slots["unit_episode_ids"][unit_id]]
            for episode_id in target_ids:
                episode_output_by_id[episode_id]["target_status"] = unit_status
        if requested and fold_status == "fits_estimable" and unit_status != "scored":
            for episode_id in slots["unit_episode_ids"][unit_id]:
                episode_output_by_id[episode_id]["target_status"] = unit_status
                episode_output_by_id[episode_id]["models"] = {model: {"status": unit_status, "prediction": None, "loss": None, "weighted_leverage": None} for model in core.MODEL_NAMES}

        unit_row = {
            "target_unit_id": unit_id,
            "animal": str(unit["animal"]),
            "AN": int(unit["AN"]),
            "neuron": str(unit["neuron"]),
            "expected_record_ids": list(unit["expected_record_ids"]),
            "requested": requested,
            "status": unit_status,
            "complete_estimable": unit_status == "scored",
            "scored_episode_count": len(slots["unit_episode_ids"][unit_id]) if unit_status == "scored" else 0,
            "losses": None if aggregate is None else aggregate["losses"],
            "deltas": None if aggregate is None else core.unit_deltas(aggregate["losses"]),
        }
        unit_rows_by_id[unit_id] = unit_row
        if unit_status == "scored" and aggregate is not None:
            for record_id, record_losses in zip(unit["expected_record_ids"], aggregate["record_losses"]):
                record_row = slots["record_row_by_key"][(str(record_id), str(unit["neuron"]))]
                record_row["status"] = "scored"
                record_row["losses"] = record_losses
                record_row["deltas"] = core.unit_deltas(record_losses)
        else:
            for record_id in unit["expected_record_ids"]:
                record_row = slots["record_row_by_key"][(str(record_id), str(unit["neuron"]))]
                record_row["status"] = unit_status

    stratum_rows = summarize_result_strata(list(unit_rows_by_id.values()), target_summary_rows, phase)

    for row in slots["episode_rows"]:
        row["target_status"] = row["target_status"] if row["target_status"] != "not_processed" else "not_requested_smoke"
        if row["target_status"] != "scored" and any(model["status"] == "not_run" for model in row["models"].values()):
            row["models"] = {model: {"status": row["target_status"], "prediction": None, "loss": None, "weighted_leverage": None} for model in core.MODEL_NAMES}
    result = {
        "schema": "toyoshima_state_sufficiency_result_v1",
        "phase": phase,
        "provenance": {
            "study": "Toyoshima processed-signal state sufficiency and context competition",
            "claim_type": protocol["claim_type"],
            "card_sha256": CANONICAL_PINS[CARD_REL],
            "protocol_sha256": CANONICAL_PINS[PROTOCOL_REL],
            "source_plan_sha256": CANONICAL_PINS[PLAN_REL],
            "run_receipt_sha256": sha256_file(project_path(RECEIPT_REL)),
            "code_hashes": receipt["code_hashes"],
            "helper_references": receipt["helper_references"],
            "source_dependencies": receipt["source_dependencies"],
            "phase_target_animals": sorted(requested_animals, key=int),
            "source_pool_record_ids": source_pool_record_ids,
            "smoke_source_pool_includes_all_20_records": phase == "smoke",
            "no_causal_or_no_memory_inference": True,
            "output_path": result_relative,
        },
        "block_rows": slots["block_rows"],
        "episode_rows": slots["episode_rows"],
        "source_fold_rows": source_fold_rows,
        "record_rows": slots["record_rows"],
        "unit_rows": [unit_rows_by_id[key] for key in sorted(unit_rows_by_id, key=lambda value: (
            int(unit_rows_by_id[value]["animal"]), int(unit_rows_by_id[value]["AN"]), core.LITERAL_NEURONS.index(unit_rows_by_id[value]["neuron"])
        ))],
        "stratum_rows": stratum_rows,
    }
    write_create_only_json(result_relative, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-inputs", action="store_true", help="create the metadata-only code-bound run receipt")
    parser.add_argument("--reviewed", action="store_true", help="explicit Main metadata-review authorization for the receipt")
    parser.add_argument("--phase", choices=("smoke", "full"), help="execute one separately authorized real-data phase")
    parser.add_argument("--go", action="store_true", help="explicit Main phase-specific execution authorization")
    args = parser.parse_args(argv)
    try:
        if args.freeze_inputs:
            if args.phase is not None or args.go:
                parser.error("--freeze-inputs cannot be combined with --phase or --go")
            if not args.reviewed:
                parser.error("--freeze-inputs requires --reviewed after Main metadata GO")
            freeze_metadata_receipt()
            return 0
        if args.phase is not None:
            if not args.go or args.reviewed:
                parser.error("--phase smoke/full requires --go and cannot combine with --reviewed")
            run_phase(args.phase)
            return 0
        if args.reviewed or args.go:
            parser.error("--reviewed and --go require their corresponding operation")
        parser.print_help()
        return 0
    except (PreflightError, FileExistsError, OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

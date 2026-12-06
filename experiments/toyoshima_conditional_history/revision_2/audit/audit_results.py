#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from experiments.toyoshima_conditional_history.audit.independent_math import (
    audit_all_cached_source_folds,
    audit_new_source_fold,
    audit_record_row,
    audit_stratum_summary,
    audit_unit_row,
)

REVISION_DIR = "experiments/toyoshima_conditional_history/revision_2"
LEGACY_DIR = "experiments/toyoshima_conditional_history"
PROTOCOL_PATH = f"{REVISION_DIR}/protocol.json"
SCHEMA_PATH = f"{REVISION_DIR}/result_schema.json"
CARD_PATH = f"{REVISION_DIR}/CARD.zh-CN.md"
CODE_PATH = f"{REVISION_DIR}/run_experiment.py"
TEST_PATH = f"{REVISION_DIR}/test_conditional_history_revision_2.py"
RECEIPT_PATH = f"{REVISION_DIR}/input_receipt.json"
BASELINE_PATH = f"{REVISION_DIR}/audit/frozen_baseline_hashes.json"
AUDIT_TEST_PATH = f"{REVISION_DIR}/audit/test_empty_source_revision_2.py"
OUTPUT_PATHS = {
    "smoke": f"{REVISION_DIR}/smoke_results.json",
    "full": f"{REVISION_DIR}/results.json",
}
LEGACY_OUTPUT_PATHS = {
    "smoke": f"{LEGACY_DIR}/smoke_results.json",
    "full": f"{LEGACY_DIR}/results.json",
}
AUDIT_RECEIPT_PATHS = {
    "smoke": f"{REVISION_DIR}/audit/smoke_independent_receipt.json",
    "full": f"{REVISION_DIR}/audit/full_independent_receipt.json",
}
INPUT_NAMES = (
    "cached_consistency_results",
    "cached_consistency_schema",
    "cached_consistency_input_receipt",
    "cached_independent_full_audit",
    "cached_independent_full_receipt",
)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
SMOKE_ANIMALS = ["1", "15", "17", "23"]
SOURCE_REUSE = (
    "cached source_folds.source_joint_cells; source_contributions used only for exact "
    "matching-record/animal support and mass checks"
)
SCIENCE_PAYLOAD_FIELDS = (
    "source_folds",
    "record_rows",
    "unit_rows",
    "stratum_summaries",
)
SCIENCE_PAYLOAD_COUNTS = {
    "source_folds": 76,
    "record_rows": 80,
    "unit_rows": 76,
    "stratum_summaries": 8,
}
PINNED_PROTOCOL_SHA256 = "09a06197a79acaab7acfaf34b3c6d9ac3e6549dd0994ed321666ab90c223b60c"
PINNED_INPUT_RECEIPT_SHA256 = "bee7c99eece8599fe93ce942d443dda40767263642a67ecadad3d09539ef035d"
PINNED_CODE_BUNDLE = {
    "run_experiment.py": "4939150546ac95ee4c9a8a5e14e785a2ead21c8dbb224a487ad36070dacd6793",
    "result_schema.json": "697b72854b470cb1dc3dc60e9e777a800e2289f6f70586b182bfac77e087ca00",
    "CARD.zh-CN.md": "3860da58597fbb7e5ed81546f8bfae0f086b9fef696cc5fc94bded206aee94ef",
    "test_conditional_history_revision_2.py": "886b852e49fa49bfa230e6d4cd809f2cef4f31c10635873345f35851dc93c6b7",
}
SHARED_MATH_PATH = f"{LEGACY_DIR}/audit/independent_math.py"
SHARED_MATH_FIXTURE_PATH = f"{LEGACY_DIR}/audit/test_independent_math.py"
PINNED_SHARED_MATH_SHA256 = "0f9339c40da48280ab44086cf71cd863f4656f9ca72422afe1ef834d7c898b4c"
PINNED_SHARED_MATH_FIXTURE_SHA256 = "6789444a952411959454cb34af18c1b49c9c37ce5ecfdee9dcf8082f9ae38c0a"


def sha256(path):
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def canonical_json_sha256(value):
    encoded = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def unique_map(rows, key, label):
    result = {}
    for row in rows:
        item_key = key(row)
        if item_key in result:
            raise ValueError(f"duplicate {label} key: {item_key!r}")
        result[item_key] = row
    return result


def verify_legacy_baseline(baseline):
    legacy = baseline["legacy_artifacts"]
    for name, expected in legacy["producer"].items():
        path = f"{LEGACY_DIR}/{name}"
        if sha256(path) != expected:
            raise ValueError(f"legacy frozen producer artifact changed: {path}")
    for name, expected in legacy["independent_audit"].items():
        path = f"{LEGACY_DIR}/audit/{name}"
        if sha256(path) != expected:
            raise ValueError(f"legacy frozen audit artifact changed: {path}")
    for name, item in baseline["pinned_source_artifacts"].items():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"legacy pinned source artifact changed: {name}")

    findings = baseline["schema_local_reference_resolution"]
    if findings["legacy_schema_sha256"] != legacy["producer"]["result_schema.json"]:
        raise ValueError("legacy schema pointer evidence is not bound to its frozen hash")
    if findings["revision_2_schema_sha256_after_fix"] != sha256(SCHEMA_PATH):
        raise ValueError("revision_2 schema changed after local-reference resolution evidence")
    if (findings["legacy_local_ref_n"] != 109
            or findings["legacy_unresolved_local_ref_n"] != 27
            or findings["revision_2_local_ref_n_after_fix"] != 109
            or findings["revision_2_unresolved_local_ref_n_after_fix"] != 0):
        raise ValueError("schema local-reference resolution evidence differs from reviewed counts")

    if sha256(SHARED_MATH_PATH) != PINNED_SHARED_MATH_SHA256:
        raise ValueError("shared independent math library differs from its reviewed hash")
    if sha256(SHARED_MATH_FIXTURE_PATH) != PINNED_SHARED_MATH_FIXTURE_SHA256:
        raise ValueError("shared independent math fixture differs from its reviewed hash")


def normalized_revision_protocol(protocol):
    """Replace revision-only paths and metadata so scientific protocol compares exactly."""
    normalized = json.loads(json.dumps(protocol))
    revision = normalized.pop("revision_metadata", None)
    expected_revision = {
        "revision": 2,
        "directory": f"{REVISION_DIR}/",
        "kind": "implementation_bugfix",
        "change": (
            "Check no_source before the computed-only history-table lookup for known target "
            "S0,S1; restore the existing result-schema definitions to root $defs by closing "
            "recordRow.forecasts first, without changing output fields."
        ),
        "science_protocol": "Inherited unchanged from the original frozen experiment.",
    }
    if revision != expected_revision:
        raise ValueError("revision metadata differs from reviewed bug-fix scope")
    old = read_json(f"{LEGACY_DIR}/protocol.json")
    execution_paths = (
        ("producer", "producer"),
        ("schema_path", "schema_path"),
        ("card_path", "card_path"),
        ("tests_path", "tests_path"),
        ("receipt_path", "receipt_path"),
    )
    for revision_key, legacy_key in execution_paths:
        normalized["execution"][revision_key] = old["execution"][legacy_key]
    for phase in ("smoke", "full"):
        normalized["execution"]["phases"][phase]["output"] = (
            old["execution"]["phases"][phase]["output"]
        )
    return old, normalized


def verify_protocol_contract(protocol):
    if sha256(PROTOCOL_PATH) != PINNED_PROTOCOL_SHA256:
        raise ValueError("revision_2 protocol differs from the independently reviewed hash")
    if protocol.get("schema") != "toyoshima_conditional_history_protocol_v1":
        raise ValueError("unexpected conditional-history protocol schema")
    if protocol.get("status") != "DESIGN_AND_CODE_READY_PENDING_INDEPENDENT_REVIEW_AND_DIRECTOR_METADATA_FREEZE":
        raise ValueError("protocol status is not the reviewed pre-freeze status")
    old, normalized = normalized_revision_protocol(protocol)
    if normalized != old:
        raise ValueError("scientific or non-path protocol fields differ from frozen legacy protocol")
    if set(protocol.get("input_artifacts", {})) != set(INPUT_NAMES):
        raise ValueError("revision_2 pinned input artifact names differ")
    old_inputs = old["input_artifacts"]
    if protocol["input_artifacts"] != old_inputs:
        raise ValueError("revision_2 pinned input artifacts differ from the frozen legacy set")


def verify_bindings(protocol, producer_receipt, result, phase):
    if sha256(RECEIPT_PATH) != PINNED_INPUT_RECEIPT_SHA256:
        raise ValueError("revision_2 input receipt differs from the metadata-freeze hash")
    protocol_hash = sha256(PROTOCOL_PATH)
    actual_inputs = {}
    for name in INPUT_NAMES:
        spec = protocol["input_artifacts"][name]
        digest = sha256(spec["path"])
        if digest != spec["sha256"]:
            raise ValueError(f"pinned input digest mismatch: {name}")
        actual_inputs[name] = {"path": spec["path"], "sha256": digest}

    code_bundle = {
        "run_experiment.py": sha256(CODE_PATH),
        "result_schema.json": sha256(SCHEMA_PATH),
        "CARD.zh-CN.md": sha256(CARD_PATH),
        "test_conditional_history_revision_2.py": sha256(TEST_PATH),
    }
    if code_bundle != PINNED_CODE_BUNDLE:
        raise ValueError("revision_2 producer bundle differs from reviewed hashes")
    if producer_receipt.get("schema") != "toyoshima_conditional_history_input_receipt_v1":
        raise ValueError("unexpected revision_2 input receipt schema")
    if (producer_receipt.get("status") != "FINAL_CODE_BOUND_INPUTS_FROZEN"
            or producer_receipt.get("independent_review_attested") is not True
            or producer_receipt.get("director_metadata_freeze_authorized") is not True):
        raise ValueError("final reviewed and authorized input receipt is required")
    if (producer_receipt.get("protocol_path") != PROTOCOL_PATH
            or producer_receipt.get("protocol_sha256") != protocol_hash):
        raise ValueError("final input receipt is not bound to the reviewed revision_2 protocol")
    if producer_receipt.get("code_bundle_sha256") != code_bundle:
        raise ValueError("producer code bundle differs from final input receipt")
    if producer_receipt.get("input_artifacts") != actual_inputs:
        raise ValueError("pinned inputs differ from final input receipt")

    schema = read_json(SCHEMA_PATH)
    provenance = result["provenance"]
    expected_bindings = {
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": protocol_hash,
        "schema_path": SCHEMA_PATH,
        "schema_sha256": sha256(SCHEMA_PATH),
        "card_path": CARD_PATH,
        "card_sha256": sha256(CARD_PATH),
        "code_sha256": sha256(CODE_PATH),
        "tests_sha256": sha256(TEST_PATH),
        "input_receipt_path": RECEIPT_PATH,
        "input_receipt_sha256": sha256(RECEIPT_PATH),
    }
    for field, expected in expected_bindings.items():
        if provenance.get(field) != expected:
            raise ValueError(f"result provenance binding differs: {field}")
    reported_inputs = unique_map(
        provenance["input_artifacts"], lambda row: row["name"], "result input artifact"
    )
    if set(reported_inputs) != set(INPUT_NAMES):
        raise ValueError("result input artifact names differ")
    for name in INPUT_NAMES:
        if reported_inputs[name] != {"name": name, **actual_inputs[name]}:
            raise ValueError(f"result input artifact binding differs: {name}")
    if provenance.get("source_reuse") != SOURCE_REUSE:
        raise ValueError("result source-reuse declaration differs")

    if result.get("schema") != schema.get("$id"):
        raise ValueError("result schema identity differs from the pinned schema $id")
    if (result.get("phase") != phase
            or result.get("status") != ("SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED")
            or result.get("explicit_go") is not True):
        raise ValueError("result phase/status/explicit-GO fields differ")
    execution = result["execution"]
    if execution.get("phase") != phase or execution.get("explicit_go") is not True:
        raise ValueError("result execution phase/explicit-GO fields differ")
    return actual_inputs, code_bundle


def first_difference(left, right, pointer="#"):
    if type(left) is not type(right):
        return pointer, left, right
    if isinstance(left, dict):
        left_keys, right_keys = set(left), set(right)
        if left_keys != right_keys:
            return pointer + "/<keys>", sorted(left_keys), sorted(right_keys)
        for key in sorted(left_keys):
            difference = first_difference(left[key], right[key], pointer + "/" + str(key))
            if difference is not None:
                return difference
        return None
    if isinstance(left, list):
        if len(left) != len(right):
            return pointer + "/<length>", len(left), len(right)
        for index, (left_value, right_value) in enumerate(zip(left, right)):
            difference = first_difference(left_value, right_value, f"{pointer}/{index}")
            if difference is not None:
                return difference
        return None
    if left != right:
        return pointer, left, right
    return None


def collect_differences(left, right, pointer=""):
    if type(left) is not type(right):
        return [{"path": pointer, "legacy": left, "revision_2": right}]
    if isinstance(left, dict):
        differences = []
        left_keys, right_keys = set(left), set(right)
        if left_keys != right_keys:
            differences.append({
                "path": pointer + "/<keys>",
                "legacy": sorted(left_keys),
                "revision_2": sorted(right_keys),
            })
        for key in sorted(left_keys & right_keys):
            differences.extend(collect_differences(
                left[key], right[key], pointer + "/" + str(key)
            ))
        return differences
    if isinstance(left, list):
        if len(left) != len(right):
            return [{"path": pointer + "/<length>", "legacy": len(left), "revision_2": len(right)}]
        differences = []
        for index, (left_value, right_value) in enumerate(zip(left, right)):
            differences.extend(collect_differences(left_value, right_value, f"{pointer}/{index}"))
        return differences
    if left != right:
        return [{"path": pointer, "legacy": left, "revision_2": right}]
    return []


def is_result_schema_version(value):
    prefix = "toyoshima_conditional_history_results_v"
    return (
        isinstance(value, str)
        and value.startswith(prefix)
        and value[len(prefix):].isdigit()
    )


def compare_scientific_payloads(legacy, revision_2):
    sections = {}
    for field, expected_count in SCIENCE_PAYLOAD_COUNTS.items():
        old_rows = legacy.get(field)
        new_rows = revision_2.get(field)
        if not isinstance(old_rows, list) or not isinstance(new_rows, list):
            raise ValueError(f"{field} must be present as an array in both results")
        if len(old_rows) != expected_count or len(new_rows) != expected_count:
            raise ValueError(f"{field} fixed-slot count differs from {expected_count}")
        difference = first_difference(old_rows, new_rows, f"/{field}")
        if difference is not None:
            pointer, old_value, new_value = difference
            raise ValueError(
                f"legacy/revision_2 scientific payload differs at {pointer}: "
                f"legacy={old_value!r} revision_2={new_value!r}"
            )
        sections[field] = {
            "count": expected_count,
            "legacy_canonical_json_sha256": canonical_json_sha256(old_rows),
            "revision_2_canonical_json_sha256": canonical_json_sha256(new_rows),
            "exact_fieldwise_match": True,
        }

    old_parity = legacy["provenance"]["direct_probability_exact_parity"]
    new_parity = revision_2["provenance"]["direct_probability_exact_parity"]
    difference = first_difference(old_parity, new_parity, "/provenance/direct_probability_exact_parity")
    if difference is not None:
        pointer, old_value, new_value = difference
        raise ValueError(
            f"legacy/revision_2 direct parity counts differ at {pointer}: "
            f"legacy={old_value!r} revision_2={new_value!r}"
        )

    legacy_metadata = {key: value for key, value in legacy.items() if key not in SCIENCE_PAYLOAD_FIELDS}
    revision_metadata = {
        key: value for key, value in revision_2.items() if key not in SCIENCE_PAYLOAD_FIELDS
    }
    metadata_differences = collect_differences(legacy_metadata, revision_metadata)
    allowed_paths = {
        "/schema",
        "/execution/python_version",
        "/provenance/protocol_path",
        "/provenance/protocol_sha256",
        "/provenance/schema_path",
        "/provenance/schema_sha256",
        "/provenance/card_path",
        "/provenance/card_sha256",
        "/provenance/code_sha256",
        "/provenance/tests_sha256",
        "/provenance/input_receipt_path",
        "/provenance/input_receipt_sha256",
    }
    for item in metadata_differences:
        if item["path"] == "/schema":
            if not (is_result_schema_version(item["legacy"])
                    and is_result_schema_version(item["revision_2"])):
                raise ValueError("result schema metadata difference is not a version-only change")
        elif item["path"] not in allowed_paths:
            raise ValueError(
                "unexpected non-provenance difference outside scientific payloads: "
                f"{item['path']}"
            )
    return {
        "scientific_payload_sections": sections,
        "direct_probability_exact_parity_counts": {
            "legacy": old_parity,
            "revision_2": new_parity,
            "exact_match": True,
        },
        "metadata_differences": metadata_differences,
        "metadata_difference_boundary": (
            "Only result-schema version, execution python_version, or provenance path/hash "
            "fields may differ; all observed differences are itemized above."
        ),
    }


def audit_result(result_path, receipt_path, phase):
    if phase not in OUTPUT_PATHS or result_path != OUTPUT_PATHS[phase]:
        raise ValueError("result path must be the fixed revision_2 phase output path")
    if receipt_path != AUDIT_RECEIPT_PATHS[phase]:
        raise ValueError("independent receipt path must be the fixed revision_2 audit receipt path")
    receipt_relative = Path(receipt_path)
    if (receipt_relative.is_absolute() or ".." in receipt_relative.parts
            or receipt_relative.suffix != ".json"):
        raise ValueError("audit receipt must be a relative JSON path within revision_2/audit")

    baseline = read_json(BASELINE_PATH)
    verify_legacy_baseline(baseline)
    protocol = read_json(PROTOCOL_PATH)
    verify_protocol_contract(protocol)
    producer_receipt = read_json(RECEIPT_PATH)
    result = read_json(result_path)
    actual_inputs, code_bundle = verify_bindings(protocol, producer_receipt, result, phase)

    cached_path = protocol["input_artifacts"]["cached_consistency_results"]["path"]
    cached = read_json(cached_path)
    if (cached.get("schema") != "toyoshima_direction_consistency_results_v1"
            or cached.get("status") != "FULL_COMPLETED"
            or cached.get("phase") != "full"
            or cached.get("explicit_go") is not True):
        raise ValueError("pinned source is not the existing full consistency result")

    cached_triples = unique_map(
        cached["triple_rows"], lambda row: (row["record_id"], row["neuron"]), "cached triple"
    )
    cached_folds = unique_map(
        cached["source_folds"], lambda row: row["fold_id"], "cached source fold"
    )
    cached_records = unique_map(
        cached["record_rows"], lambda row: (row["record_id"], row["neuron"]), "cached record"
    )
    cached_units = unique_map(
        cached["unit_rows"], lambda row: row["unit_id"], "cached unit"
    )
    if (len(cached_triples) != 80 or len(cached_folds) != 76
            or len(cached_records) != 80 or len(cached_units) != 76):
        raise ValueError("pinned cached fixed-slot counts differ")
    source_rebuild = audit_all_cached_source_folds(
        cached["triple_rows"], cached["source_folds"]
    )

    expected_animals = (
        SMOKE_ANIMALS if phase == "smoke"
        else sorted({row["animal"] for row in cached["unit_rows"]}, key=int)
    )
    execution = result["execution"]
    if execution["requested_target_animals"] != expected_animals:
        raise ValueError("requested target-animal set differs from phase protocol")
    if (execution["fixed_record_slots"] != 80
            or execution["fixed_unit_slots"] != 76
            or execution["strata_count"] != 8):
        raise ValueError("result fixed-slot execution metadata differs")
    requested_animals = set(expected_animals)

    conditional_folds = unique_map(
        result["source_folds"], lambda row: row["fold_id"], "revision_2 source fold"
    )
    if set(conditional_folds) != set(cached_folds):
        raise ValueError("revision_2 source-fold IDs differ from cached fixed folds")
    requested_fold_n = pair_row_n = 0
    for unit_id, old_fold in cached_folds.items():
        actual = conditional_folds[unit_id]
        requested = old_fold["animal"] in requested_animals
        fold_audit = audit_new_source_fold(old_fold, actual, requested)
        requested_fold_n += int(requested)
        pair_row_n += fold_audit["pair_count"]

    conditional_records = unique_map(
        result["record_rows"], lambda row: (row["record_id"], row["neuron"]),
        "revision_2 record",
    )
    if set(conditional_records) != set(cached_triples):
        raise ValueError("revision_2 record IDs differ from cached fixed triples")
    record_parity = {
        "current_record_probability_n": 0,
        "current_record_brier_n": 0,
        "future_prior_record_probability_n": 0,
        "future_prior_record_brier_n": 0,
    }
    for key, old_triple in cached_triples.items():
        requested = old_triple["animal"] in requested_animals
        unit_id = f"{old_triple['animal']}:AN{old_triple['anesthesia']}:{old_triple['neuron']}"
        parity = audit_record_row(
            old_triple, cached_folds[unit_id], cached_records[key],
            conditional_records[key], requested,
        )
        record_parity["current_record_probability_n"] += parity["current_probability_n"]
        record_parity["current_record_brier_n"] += parity["current_record_brier_n"]
        record_parity["future_prior_record_probability_n"] += parity["future_prior_probability_n"]
        record_parity["future_prior_record_brier_n"] += parity["future_prior_record_brier_n"]

    conditional_units = unique_map(
        result["unit_rows"], lambda row: row["unit_id"], "revision_2 unit"
    )
    if set(conditional_units) != set(cached_folds):
        raise ValueError("revision_2 unit IDs differ from cached fixed units")
    expected_units = []
    unit_parity = {"current_unit_loss_n": 0, "future_prior_unit_loss_n": 0}
    for unit_id, old_fold in cached_folds.items():
        requested = old_fold["animal"] in requested_animals
        expected, parity = audit_unit_row(
            old_fold, cached_triples, conditional_records, cached_units[unit_id],
            conditional_units[unit_id], requested,
        )
        expected_units.append(expected)
        for key in unit_parity:
            unit_parity[key] += parity[key]

    summaries = result["stratum_summaries"]
    summary_by_key = unique_map(
        summaries, lambda row: (row["anesthesia"], row["neuron"]),
        "revision_2 stratum summary",
    )
    expected_strata = {(anesthesia, neuron) for anesthesia in (0, 1) for neuron in NEURONS}
    if set(summary_by_key) != expected_strata:
        raise ValueError("revision_2 summary IDs differ from fixed eight strata")
    for summary in summary_by_key.values():
        audit_stratum_summary(summary, expected_units, cached_triples, conditional_records)

    expected_parity = {**record_parity, **unit_parity}
    if result["provenance"]["direct_probability_exact_parity"] != expected_parity:
        raise ValueError("reported legacy probability/record/unit parity counts differ")

    legacy_result_path = LEGACY_OUTPUT_PATHS[phase]
    legacy_result = read_json(legacy_result_path)
    comparison = compare_scientific_payloads(legacy_result, result)

    auditor_files = {
        "audit_results.py": sha256(f"{REVISION_DIR}/audit/audit_results.py"),
        "test_empty_source_revision_2.py": sha256(AUDIT_TEST_PATH),
    }
    audit_code = {
        "revision_2_audit_results_path": f"{REVISION_DIR}/audit/audit_results.py",
        "revision_2_audit_results_sha256": auditor_files["audit_results.py"],
        "revision_2_empty_source_test_path": AUDIT_TEST_PATH,
        "revision_2_empty_source_test_sha256": auditor_files["test_empty_source_revision_2.py"],
        "shared_math_dependency_path": SHARED_MATH_PATH,
        "shared_math_dependency_sha256": sha256(SHARED_MATH_PATH),
        "shared_math_fixture_path": SHARED_MATH_FIXTURE_PATH,
        "shared_math_fixture_sha256": sha256(SHARED_MATH_FIXTURE_PATH),
        "shared_math_fixture_case_n": 17,
        "shared_math_fixture_status": "The unchanged legacy fixture file contains 17 exact-math checks; this audit reuses its pinned math library and does not rerun that suite.",
    }
    schema_evidence = baseline["schema_local_reference_resolution"]
    report = {
        "schema": "toyoshima_conditional_history_revision_2_independent_audit_v1",
        "status": "INDEPENDENT_AUDIT_PASSED",
        "phase": phase,
        "result_path": result_path,
        "result_sha256": sha256(result_path),
        "legacy_result_path": legacy_result_path,
        "legacy_result_sha256": sha256(legacy_result_path),
        "producer_input_receipt_path": RECEIPT_PATH,
        "producer_input_receipt_sha256": sha256(RECEIPT_PATH),
        "protocol_path": PROTOCOL_PATH,
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "producer_code_bundle_sha256": code_bundle,
        "auditor_code": audit_code,
        "pinned_input_artifacts": actual_inputs,
        "schema_local_reference_resolution": {
            "legacy_schema_path": schema_evidence["legacy_schema_path"],
            "legacy_schema_sha256": schema_evidence["legacy_schema_sha256"],
            "legacy_local_ref_n": schema_evidence["legacy_local_ref_n"],
            "legacy_unresolved_local_ref_n": schema_evidence["legacy_unresolved_local_ref_n"],
            "revision_2_schema_sha256_before_fix": schema_evidence["revision_2_schema_sha256_before_fix"],
            "revision_2_local_ref_n_before_fix": schema_evidence["revision_2_local_ref_n_before_fix"],
            "revision_2_unresolved_local_ref_n_before_fix": schema_evidence["revision_2_unresolved_local_ref_n_before_fix"],
            "revision_2_schema_sha256_after_fix": schema_evidence["revision_2_schema_sha256_after_fix"],
            "revision_2_local_ref_n_after_fix": schema_evidence["revision_2_local_ref_n_after_fix"],
            "revision_2_unresolved_local_ref_n_after_fix": schema_evidence["revision_2_unresolved_local_ref_n_after_fix"],
            "method": schema_evidence["method"],
            "standard_json_schema_validation": "NOT_RUN; jsonschema unavailable; no dependency installed",
        },
        "source_j_rebuild": {
            "cached_fold_n": source_rebuild["audited_fold_n"],
            "revision_2_fold_n": len(conditional_folds),
            "requested_fold_n": requested_fold_n,
            "checked_pair_row_n": pair_row_n,
        },
        "fixed_slots": {
            "source_fold_n": len(conditional_folds),
            "record_row_n": len(conditional_records),
            "unit_row_n": len(conditional_units),
            "stratum_summary_n": len(summaries),
        },
        "legacy_direct_parity_counts": legacy_result["provenance"]["direct_probability_exact_parity"],
        "revision_2_direct_parity_counts": expected_parity,
        "cross_version_scientific_comparison": comparison,
        "invocation": list(sys.argv),
        "runtime": {
            "python": sys.version,
            "PYTHONDONTWRITEBYTECODE": os.environ.get("PYTHONDONTWRITEBYTECODE"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        },
    }

    destination = ROOT / receipt_path
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Independent cached-J and legacy-parity audit of revision_2 results"
    )
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    report = audit_result(args.result, args.receipt, args.phase)
    print(json.dumps({
        "status": report["status"],
        "phase": report["phase"],
        "result_sha256": report["result_sha256"],
        "legacy_result_sha256": report["legacy_result_sha256"],
        "receipt": args.receipt,
        "source_fold_n": report["fixed_slots"]["source_fold_n"],
        "record_row_n": report["fixed_slots"]["record_row_n"],
        "unit_row_n": report["fixed_slots"]["unit_row_n"],
        "stratum_summary_n": report["fixed_slots"]["stratum_summary_n"],
        "scientific_payload_sections": report["cross_version_scientific_comparison"]["scientific_payload_sections"],
        "metadata_differences": report["cross_version_scientific_comparison"]["metadata_differences"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

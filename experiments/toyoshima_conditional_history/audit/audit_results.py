import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.toyoshima_conditional_history.audit.independent_math import (
    audit_all_cached_source_folds,
    audit_new_source_fold,
    audit_record_row,
    audit_stratum_summary,
    audit_unit_row,
)

PROTOCOL_PATH = "experiments/toyoshima_conditional_history/protocol.json"
SCHEMA_PATH = "experiments/toyoshima_conditional_history/result_schema.json"
CARD_PATH = "experiments/toyoshima_conditional_history/CARD.zh-CN.md"
CODE_PATH = "experiments/toyoshima_conditional_history/run_experiment.py"
TEST_PATH = "experiments/toyoshima_conditional_history/test_conditional_history.py"
RECEIPT_PATH = "experiments/toyoshima_conditional_history/input_receipt.json"
OUTPUT_PATHS = {
    "smoke": "experiments/toyoshima_conditional_history/smoke_results.json",
    "full": "experiments/toyoshima_conditional_history/results.json",
}
INPUT_NAMES = (
    "cached_consistency_results", "cached_consistency_schema",
    "cached_consistency_input_receipt", "cached_independent_full_audit",
    "cached_independent_full_receipt",
)
NEURONS = ("ASEL", "ASER", "BAGL", "BAGR")
SMOKE_ANIMALS = ["1", "15", "17", "23"]
SOURCE_REUSE = (
    "cached source_folds.source_joint_cells; source_contributions used only for exact "
    "matching-record/animal support and mass checks"
)

PINNED_PROTOCOL_SHA256 = "25e81ecef406c71034410c02aa2f39d7c3da131539f1efe2d10f7a91c08a4771"
PINNED_RECEIPT_SHA256 = "d7c7baa2f3a48edcc63a10986ff0a047d4bed7d3b3e7d2f2edb10d0d85473f9e"
PINNED_CODE_BUNDLE = {
    "run_experiment.py": "36c599f40cb19b5e23fd9cb88538bc4e319433bf036d4ffd88fef570cf15a9cc",
    "result_schema.json": "30d524e680f0c98a7ba08a43e2764648f81c960d87101783052b8482ed523c44",
    "CARD.zh-CN.md": "ca0fd337ab4eded5f1e83ec01ad7b9445d69edda69adab3accd3e7319b1aed6e",
    "test_conditional_history.py": "b3f9890c44dbb485736c637aa4cece9292fc4792a9637d8a0566a868f80abb6b",
}


def sha256(path):
    digest = hashlib.sha256()
    with (ROOT / path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def unique_map(rows, key, label):
    result = {}
    for row in rows:
        item_key = key(row)
        if item_key in result:
            raise ValueError(f"duplicate {label} key: {item_key!r}")
        result[item_key] = row
    return result


def verify_bindings(protocol, receipt, result, phase):
    protocol_hash = sha256(PROTOCOL_PATH)
    if protocol_hash != PINNED_PROTOCOL_SHA256:
        raise ValueError("protocol differs from the independently verified freeze")
    if protocol.get("schema") != "toyoshima_conditional_history_protocol_v1":
        raise ValueError("unexpected conditional-history protocol schema")
    if set(protocol["input_artifacts"]) != set(INPUT_NAMES):
        raise ValueError("pinned input artifact names differ from protocol")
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
        "test_conditional_history.py": sha256(TEST_PATH),
    }
    if code_bundle != PINNED_CODE_BUNDLE:
        raise ValueError("producer code bundle differs from the independently verified freeze")
    if (receipt.get("schema") != "toyoshima_conditional_history_input_receipt_v1"
            or receipt.get("status") != "FINAL_CODE_BOUND_INPUTS_FROZEN"
            or receipt.get("independent_review_attested") is not True
            or receipt.get("director_metadata_freeze_authorized") is not True):
        raise ValueError("final reviewed and authorized input receipt is required")
    if receipt.get("protocol_path") != PROTOCOL_PATH or receipt.get("protocol_sha256") != protocol_hash:
        raise ValueError("protocol differs from final input receipt")
    if receipt.get("code_bundle_sha256") != code_bundle:
        raise ValueError("producer code bundle differs from final input receipt")
    if receipt.get("input_artifacts") != actual_inputs:
        raise ValueError("pinned inputs differ from final input receipt")

    provenance = result["provenance"]
    expected_bindings = {
        "protocol_path": PROTOCOL_PATH, "protocol_sha256": protocol_hash,
        "schema_path": SCHEMA_PATH, "schema_sha256": sha256(SCHEMA_PATH),
        "card_path": CARD_PATH, "card_sha256": sha256(CARD_PATH),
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

    if result.get("schema") != "toyoshima_conditional_history_results_v1":
        raise ValueError("unexpected conditional-history result schema")
    if (result.get("phase") != phase
            or result.get("status") != ("SMOKE_COMPLETED" if phase == "smoke" else "FULL_COMPLETED")
            or result.get("explicit_go") is not True):
        raise ValueError("result phase/status/explicit-GO fields differ")
    if result.get("execution", {}).get("phase") != phase or result["execution"].get("explicit_go") is not True:
        raise ValueError("result execution phase/explicit-GO fields differ")
    return actual_inputs, code_bundle


def audit_result(result_path, receipt_path, phase):
    receipt_relative = Path(receipt_path)
    if (phase not in OUTPUT_PATHS or result_path != OUTPUT_PATHS[phase]):
        raise ValueError("result path must be the fixed phase output path")
    if (receipt_relative.is_absolute() or ".." in receipt_relative.parts
            or not receipt_path.startswith("experiments/toyoshima_conditional_history/audit/")
            or receipt_relative.suffix != ".json"):
        raise ValueError("audit receipt must be a JSON file inside the conditional-history audit directory")
    if sha256(RECEIPT_PATH) != PINNED_RECEIPT_SHA256:
        raise ValueError("input receipt differs from the independently verified freeze")
    protocol = read_json(PROTOCOL_PATH)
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
        result["source_folds"], lambda row: row["fold_id"], "conditional source fold"
    )
    if set(conditional_folds) != set(cached_folds):
        raise ValueError("conditional source-fold IDs differ from cached fixed folds")
    requested_fold_n = pair_row_n = 0
    for unit_id, old_fold in cached_folds.items():
        actual = conditional_folds[unit_id]
        requested = old_fold["animal"] in requested_animals
        fold_audit = audit_new_source_fold(old_fold, actual, requested)
        requested_fold_n += int(requested)
        pair_row_n += fold_audit["pair_count"]

    conditional_records = unique_map(
        result["record_rows"], lambda row: (row["record_id"], row["neuron"]), "conditional record"
    )
    if set(conditional_records) != set(cached_triples):
        raise ValueError("conditional record IDs differ from cached fixed triples")
    record_parity = {
        "current_record_probability_n": 0, "current_record_brier_n": 0,
        "future_prior_record_probability_n": 0, "future_prior_record_brier_n": 0,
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
        result["unit_rows"], lambda row: row["unit_id"], "conditional unit"
    )
    if set(conditional_units) != set(cached_folds):
        raise ValueError("conditional unit IDs differ from cached fixed units")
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

    summary_rows = result["stratum_summaries"]
    summary_by_key = unique_map(
        summary_rows, lambda row: (row["anesthesia"], row["neuron"]), "stratum summary"
    )
    expected_strata = {(anesthesia, neuron) for anesthesia in (0, 1) for neuron in NEURONS}
    if set(summary_by_key) != expected_strata:
        raise ValueError("stratum summary IDs differ from fixed eight strata")
    for key, summary in summary_by_key.items():
        audit_stratum_summary(summary, expected_units, cached_triples, conditional_records)

    expected_parity = {**record_parity, **unit_parity}
    if result["provenance"]["direct_probability_exact_parity"] != expected_parity:
        raise ValueError("reported old probability/record/unit parity counts differ")

    audit_code_hashes = {
        "audit_results.py": sha256("experiments/toyoshima_conditional_history/audit/audit_results.py"),
        "independent_math.py": sha256("experiments/toyoshima_conditional_history/audit/independent_math.py"),
        "test_independent_math.py": sha256("experiments/toyoshima_conditional_history/audit/test_independent_math.py"),
    }
    report = {
        "schema": "toyoshima_conditional_history_independent_audit_v1",
        "status": "INDEPENDENT_AUDIT_PASSED",
        "phase": phase,
        "result_path": result_path,
        "result_sha256": sha256(result_path),
        "producer_input_receipt_path": RECEIPT_PATH,
        "producer_input_receipt_sha256": sha256(RECEIPT_PATH),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "producer_code_bundle_sha256": code_bundle,
        "auditor_code_sha256": audit_code_hashes,
        "pinned_input_artifacts": actual_inputs,
        "source_j_rebuild": {
            "cached_fold_n": source_rebuild["audited_fold_n"],
            "new_fold_n": len(conditional_folds),
            "requested_fold_n": requested_fold_n,
            "checked_pair_row_n": pair_row_n,
        },
        "fixed_slots": {
            "record_row_n": len(conditional_records),
            "unit_row_n": len(conditional_units),
            "stratum_summary_n": len(summary_rows),
        },
        "old_direct_parity_counts": expected_parity,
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
    parser = argparse.ArgumentParser(description="Independent audit of a completed conditional-history phase")
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args(argv)
    report = audit_result(args.result, args.receipt, args.phase)
    print(json.dumps({
        "status": report["status"], "phase": report["phase"],
        "result_sha256": report["result_sha256"],
        "receipt": args.receipt,
        "source_fold_n": report["source_j_rebuild"]["cached_fold_n"],
        "record_row_n": report["fixed_slots"]["record_row_n"],
        "unit_row_n": report["fixed_slots"]["unit_row_n"],
        "stratum_summary_n": report["fixed_slots"]["stratum_summary_n"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

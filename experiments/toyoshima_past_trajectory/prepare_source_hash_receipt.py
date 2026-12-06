#!/usr/bin/env python3
"""Hash the frozen input bytes without loading or summarizing calcium values."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE_MANIFEST_PATH = "experiments/toyoshima_observable_state/source_manifest.json"
PROTOCOL_PATH = "experiments/toyoshima_past_trajectory/protocol.json"
RESULT_SCHEMA_PATH = "experiments/toyoshima_past_trajectory/result_schema.json"
PRIOR_RESULTS_PATH = "experiments/toyoshima_observable_state/results.json"
CARD_PATH = "experiments/toyoshima_past_trajectory/CARD.md"
PRODUCER_PATH = "experiments/toyoshima_past_trajectory/produce.py"
CORE_PATH = "experiments/toyoshima_past_trajectory/pure_core.py"
TEST_PATH = "experiments/toyoshima_past_trajectory/test_pure_core.py"
RECEIPT_PRODUCER_PATH = "experiments/toyoshima_past_trajectory/prepare_source_hash_receipt.py"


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


def bound_hash(path: Path, expected: str | None, label: str) -> str:
    observed = sha256(path)
    if expected is not None and observed != expected:
        raise ValueError(f"{label} hash differs from source manifest: {observed} != {expected}")
    return observed


def main() -> int:
    output_path = HERE / "pre_score_source_hash_receipt.json"
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing receipt: {output_path}")
    protocol_path = repo_path(PROTOCOL_PATH)
    protocol = read_json(protocol_path)
    source_path = repo_path(SOURCE_MANIFEST_PATH)
    source = read_json(source_path)
    record_ids = [str(row["sample_id"]) for row in source["records"]]
    if record_ids != protocol["scope"]["record_ids"] or len(record_ids) != 20:
        raise ValueError("source manifest does not bind exactly the fixed primary20 order")

    profile_path = repo_path(source["active_profile"]["path"])
    manifest_path = repo_path(source["record_manifest"]["path"])
    contract_path = repo_path(source["signal_contract"]["path"])
    window_plan_path = repo_path(source["frozen_geometry"]["path"])
    profile = read_json(profile_path)
    resolved_profile_root = (profile_path.parent / profile["root"]).resolve()
    expected_root = repo_path(source["active_profile"]["resolved_repo_relative_root"])
    if resolved_profile_root != expected_root:
        raise ValueError("profile root does not resolve to the source manifest's configured root")

    bound_files = {
        PROTOCOL_PATH: bound_hash(protocol_path, None, "protocol"),
        RESULT_SCHEMA_PATH: bound_hash(repo_path(RESULT_SCHEMA_PATH), None, "result schema"),
        SOURCE_MANIFEST_PATH: bound_hash(source_path, None, "source manifest"),
        source["signal_contract"]["path"]: bound_hash(
            contract_path, source["signal_contract"]["sha256"], "data contract"),
        source["frozen_geometry"]["path"]: bound_hash(
            window_plan_path, source["frozen_geometry"]["sha256"], "window plan"),
        source["active_profile"]["path"]: bound_hash(
            profile_path, source["active_profile"]["sha256"], "profile"),
        source["record_manifest"]["path"]: bound_hash(
            manifest_path, source["record_manifest"]["sha256"], "record manifest"),
        PRIOR_RESULTS_PATH: bound_hash(repo_path(PRIOR_RESULTS_PATH), None, "prior results"),
        CARD_PATH: bound_hash(repo_path(CARD_PATH), None, "design card"),
        PRODUCER_PATH: bound_hash(repo_path(PRODUCER_PATH), None, "producer"),
        CORE_PATH: bound_hash(repo_path(CORE_PATH), None, "analysis core"),
        TEST_PATH: bound_hash(repo_path(TEST_PATH), None, "focused tests"),
        RECEIPT_PRODUCER_PATH: bound_hash(
            repo_path(RECEIPT_PRODUCER_PATH), None, "source-hash receipt producer"),
    }
    processed = source["processed_signal_contract"]
    source_record_hashes = []
    for item in source["records"]:
        sample_id = str(item["sample_id"])
        signal_path = processed["signal_path_template"].replace("{sample_id}", sample_id)
        labels_path = processed["labels_path_template"].replace("{sample_id}", sample_id)
        signal_sha256 = bound_hash(repo_path(signal_path), item["signal_sha256"],
                                   f"signal {sample_id}")
        labels_sha256 = bound_hash(repo_path(labels_path), item["labels_sha256"],
                                   f"literal labels {sample_id}")
        source_record_hashes.append({
            "sample_id": sample_id,
            "signal_path": signal_path,
            "signal_sha256": signal_sha256,
            "labels_path": labels_path,
            "labels_sha256": labels_sha256,
        })
    receipt = {
        "schema": "toyoshima_past_trajectory_pre_score_source_hash_receipt_v1",
        "status": "PRE_FEATURE_STATS_SOURCE_IDENTITY_VERIFIED_NO_Y_VALUE_READ",
        "record_ids": record_ids,
        "bound_files": bound_files,
        "source_record_hashes": source_record_hashes,
        "profile_root_matches_source_manifest": True,
        "signal_values_loaded_or_summarized": False,
    }
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"wrote {output_path.relative_to(ROOT)} ({len(source_record_hashes)} verified record identities)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

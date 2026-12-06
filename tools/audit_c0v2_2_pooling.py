#!/usr/bin/env python3
"""Freeze and run the C0v2.2 two-source pooling comparison."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

for _thread_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_var] = "1"

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_c0v2_1_single_source import (  # noqa: E402
    _capture_rica_fit,
    _fit_diagnostics,
    _fit_values,
    _projection_metrics,
    PROJECTION_ATOL,
    PROJECTION_RTOL,
    _save_basis,
    _sha256,
    _validate_record_files,
)
from tools.audit_c0v2_1b_generalization import (  # noqa: E402
    _fold_ranges,
    _frame_blocks,
    _select_blocks,
    _training_segments,
)

C0_DIR = ROOT / "results" / "closure" / "c0"
C0_REPORT = C0_DIR / "c0_data_feasibility.json"
V21_MANIFEST = C0_DIR / "c0v2_1_source_manifest.json"
V21B_PROTOCOL = C0_DIR / "c0v2_1b_protocol_v2.json"
V21B_REPORT = C0_DIR / "c0v2_1b_generalization_audit.json"
V21C_PROTOCOL = C0_DIR / "c0v2_1c_protocol.json"
V21C_REPORT = C0_DIR / "c0v2_1c_representation_control_audit.json"
DEFAULT_PROTOCOL = C0_DIR / "c0v2_2_pooling_protocol.json"
DEFAULT_REPORT = C0_DIR / "c0v2_2_pooling_audit.json"
DEFAULT_BASES = C0_DIR / "c0v2_2_bases"
WIDTHS = (30, 120)
FOLDS = 5
SEEDS = (42, 43, 44, 45, 46)
MAXIMUM_RELATIVE_DT = 0.0025
TDERICA_FILES = (
    "_decompose.py",
    "_project.py",
    "_rica.py",
    "_tde.py",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, value: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    digest = _sha256(path)
    sidecar = path.with_suffix(path.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _verify_optional_sidecar(path: Path, digest: str) -> None:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.exists():
        return
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    if expected != digest:
        raise ValueError(f"SHA-256 sidecar mismatch: {sidecar}")


def _check_digest(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual} != {expected}")
    _verify_optional_sidecar(path, actual)
    return actual


def _verify_prior_sequence() -> dict[str, Any]:
    c0 = _load_json(C0_REPORT)
    v21 = _load_json(V21_MANIFEST)
    v21b_protocol = _load_json(V21B_PROTOCOL)
    v21b_report = _load_json(V21B_REPORT)
    v21c_protocol = _load_json(V21C_PROTOCOL)
    v21c_report = _load_json(V21C_REPORT)

    c0_sha = _sha256(C0_REPORT)
    v21_sha = _sha256(V21_MANIFEST)
    v21b_protocol_sha = _sha256(V21B_PROTOCOL)
    v21b_report_sha = _sha256(V21B_REPORT)
    v21c_protocol_sha = _sha256(V21C_PROTOCOL)
    v21c_report_sha = _sha256(V21C_REPORT)
    for path, digest in (
        (C0_REPORT, c0_sha),
        (V21_MANIFEST, v21_sha),
        (V21B_PROTOCOL, v21b_protocol_sha),
        (V21B_REPORT, v21b_report_sha),
        (V21C_PROTOCOL, v21c_protocol_sha),
        (V21C_REPORT, v21c_report_sha),
    ):
        _verify_optional_sidecar(path, digest)

    if v21.get("c0v1_report_sha256") != c0_sha:
        raise ValueError("C0v2.1 source manifest does not match the C0 report")
    if v21.get("status") != "frozen_for_fit":
        raise ValueError(f"Unexpected C0v2.1 source manifest status: {v21.get('status')}")
    if v21.get("source_selection_frozen_before_any_rica_fit_or_test_score") is not True:
        raise ValueError("C0v2.1 source selection was not frozen before fitting")
    if v21b_protocol.get("c0v2_1_source_manifest_sha256") != v21_sha:
        raise ValueError("C0v2.1b protocol does not match the C0v2.1 source manifest")
    if v21b_protocol.get("prefit_freeze_before_any_c0v2_1b_fit_or_score") is not True:
        raise ValueError("C0v2.1b protocol was not frozen before fitting")
    if v21b_report.get("protocol_manifest_sha256") != v21b_protocol_sha:
        raise ValueError("C0v2.1b report does not match its frozen protocol")
    if v21b_report.get("status") != "completed_all_frozen_attempts_passed_numeric_gates":
        raise ValueError(f"Unexpected C0v2.1b status: {v21b_report.get('status')}")
    if v21b_report.get("calibration_values_loaded") is not False:
        raise ValueError("C0v2.1b calibration values were loaded")
    if v21b_report.get("test_values_loaded") is not False:
        raise ValueError("C0v2.1b test values were loaded")
    if v21b_report.get("calibration_or_test_scores_computed") is not False:
        raise ValueError("C0v2.1b computed calibration/test scores")
    if v21b_report.get("prediction_models_fitted") is not False:
        raise ValueError("C0v2.1b fitted prediction models")
    if v21c_protocol.get("prior_protocol_sha256") != v21b_protocol_sha:
        raise ValueError("C0v2.1c does not descend from the sealed C0v2.1b protocol")
    if v21c_protocol.get("prior_report_sha256") != v21b_report_sha:
        raise ValueError("C0v2.1c does not descend from the sealed C0v2.1b report")
    if v21c_report.get("protocol_manifest_sha256") != v21c_protocol_sha:
        raise ValueError("C0v2.1c report does not match its frozen protocol")
    if v21c_report.get("prior_report_sha256") != v21b_report_sha:
        raise ValueError("C0v2.1c report does not match the sealed C0v2.1b report")
    if v21c_report.get("status") != "completed_all_pca_and_projection_gates_passed":
        raise ValueError(f"Unexpected C0v2.1c status: {v21c_report.get('status')}")
    for key in (
        "calibration_values_loaded",
        "test_values_loaded",
        "calibration_or_test_scores_computed",
        "prediction_models_fitted",
    ):
        if v21c_report.get(key) is not False:
            raise ValueError(f"C0v2.1c invariant failed: {key}")

    return {
        "c0_report": c0,
        "v21_manifest": v21,
        "v21b_protocol": v21b_protocol,
        "v21b_report": v21b_report,
        "v21c_protocol": v21c_protocol,
        "v21c_report": v21c_report,
        "hashes": {
            "c0_report_sha256": c0_sha,
            "c0v2_1_source_manifest_sha256": v21_sha,
            "c0v2_1b_protocol_sha256": v21b_protocol_sha,
            "c0v2_1b_report_sha256": v21b_report_sha,
            "c0v2_1c_protocol_sha256": v21c_protocol_sha,
            "c0v2_1c_report_sha256": v21c_report_sha,
        },
    }


def _records_by_sample(c0_report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = c0_report["data_inventory"]["recordings"]
    return {str(record["sample_id"]): record for record in records}


def _common_channel_names(*channel_lists: list[str]) -> list[str]:
    if not channel_lists:
        return []
    common = set(channel_lists[0])
    for names in channel_lists[1:]:
        common.intersection_update(names)
    return sorted(common)


def _pool_eligibility(
    channel_count: int,
    target_channel_count: int,
    minimum_shared_channels: int,
    minimum_target_coverage: float,
) -> tuple[bool, float]:
    coverage = channel_count / target_channel_count if target_channel_count else 0.0
    eligible = (
        channel_count >= minimum_shared_channels
        and coverage >= minimum_target_coverage
    )
    return eligible, coverage


def _balanced_even_block_count(available_counts: list[int]) -> int:
    if not available_counts or any(count < 0 for count in available_counts):
        raise ValueError("Available block counts must be a non-empty list of non-negative integers")
    smallest = min(available_counts)
    return smallest - (smallest % 2)


def _pooling_delta(pooled: float, source_a: float, source_b: float) -> float:
    return float(pooled - 0.5 * (source_a + source_b))


def _sample_provenance(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": str(record["sample_id"]),
        "subject": str(record["subject"]),
        "protocol_key": record["protocol_key"],
        "dt_s": float(record["dt_s"]),
        "frame_count": int(record["frame_count"]),
        "fit_range": list(record["split"]["fit"]),
        "calcium_path": record["calcium"]["path"],
        "calcium_sha256": record["calcium"]["sha256"],
        "channel_ids_path": record["channel_ids"]["path"],
        "channel_ids_sha256": record["file_sha256"]["channel_ids"],
        "ordered_channel_names_sha256": record["channel_ids"]["ordered_names_sha256"],
        "calcium_mask_path": record["calcium_mask"]["path"],
        "calcium_mask_sha256": record["calcium_mask"]["sha256"],
        "calcium_mask_present": bool(record["calcium_mask"]["present"]),
        "fit_valid_channel_count": len(record["fit_valid_channels"]),
    }


def _candidate_pools(
    source_manifest: dict[str, Any],
    records: dict[str, dict[str, Any]],
    minimum_shared_channels: int,
    minimum_target_coverage: float,
    maximum_relative_dt: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    screened: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for choice in source_manifest["choices"]:
        target_id = str(choice["target_sample_id"])
        target_subject = str(choice["target_subject"])
        target_record = records[target_id]
        target_count = len(target_record["fit_valid_channels"])
        if target_count != int(choice["target_fit_channel_count"]):
            raise ValueError(f"Target channel count changed for subject {target_subject}")
        candidates = choice["candidate_sources"]
        for candidate_a, candidate_b in itertools.combinations(candidates, 2):
            source_a_id = str(candidate_a["source_sample_id"])
            source_b_id = str(candidate_b["source_sample_id"])
            source_a_subject = str(candidate_a["source_subject"])
            source_b_subject = str(candidate_b["source_subject"])
            if source_a_id == target_id or source_b_id == target_id:
                raise ValueError("A pooling source cannot equal its target")
            channels = _common_channel_names(
                candidate_a["shared_channel_names"],
                candidate_b["shared_channel_names"],
            )
            passed, coverage = _pool_eligibility(
                len(channels),
                target_count,
                minimum_shared_channels,
                minimum_target_coverage,
            )
            passed = passed and bool(candidate_a["prefit_gate_pass"])
            passed = passed and bool(candidate_b["prefit_gate_pass"])
            screened_item = {
                "target_sample_id": target_id,
                "target_subject": target_subject,
                "source_a_sample_id": source_a_id,
                "source_a_subject": source_a_subject,
                "source_b_sample_id": source_b_id,
                "source_b_subject": source_b_subject,
                "joint_channel_count": len(channels),
                "target_coverage_fraction": coverage,
                "eligible": passed,
            }
            screened.append(screened_item)
            if not passed:
                continue
            source_a_record = records[source_a_id]
            source_b_record = records[source_b_id]
            actual_channels = _common_channel_names(
                target_record["fit_valid_channels"],
                source_a_record["fit_valid_channels"],
                source_b_record["fit_valid_channels"],
            )
            if channels != actual_channels:
                raise ValueError(
                    f"Candidate channel intersection differs from the data inventory: "
                    f"target={target_id}, sources={source_a_id}+{source_b_id}"
                )
            if channels != sorted(channels) or len(set(channels)) != len(channels):
                raise ValueError("Pooled observation channels are not unique and lexical")
            dt_values = [
                float(target_record["dt_s"]),
                float(source_a_record["dt_s"]),
                float(source_b_record["dt_s"]),
            ]
            relative_differences = [
                abs(dt_a / dt_b - 1.0)
                for dt_a, dt_b in itertools.combinations(dt_values, 2)
            ]
            max_relative_dt = max(relative_differences, default=0.0)
            if max_relative_dt > maximum_relative_dt:
                raise ValueError(
                    f"Pooling sources exceed the frame-rate tolerance: {max_relative_dt}"
                )
            eligible.append(
                {
                    **screened_item,
                    "pool_id": f"target_{target_subject}_sources_{source_a_subject}_{source_b_subject}",
                    "channel_names": channels,
                    "target_fit_valid_channel_count": target_count,
                    "source_a_dt_s": dt_values[1],
                    "source_b_dt_s": dt_values[2],
                    "target_dt_s": dt_values[0],
                    "maximum_pairwise_relative_dt_difference": max_relative_dt,
                }
            )
    eligible.sort(
        key=lambda item: (
            int(item["target_subject"]),
            int(item["source_a_subject"]),
            int(item["source_b_subject"]),
        )
    )
    screened.sort(
        key=lambda item: (
            int(item["target_subject"]),
            int(item["source_a_subject"]),
            int(item["source_b_subject"]),
        )
    )
    return screened, eligible


def _fit_range_length(record: dict[str, Any]) -> int:
    start, stop = map(int, record["split"]["fit"])
    if start != 0 or stop <= start:
        raise ValueError(f"Expected a non-empty fit prefix beginning at frame zero: {record['sample_id']}")
    return stop - start


def _width_plan(
    pool: dict[str, Any],
    records: dict[str, dict[str, Any]],
    width: int,
    fold_count: int,
) -> dict[str, Any]:
    target = records[str(pool["target_sample_id"])]
    source_a = records[str(pool["source_a_sample_id"])]
    source_b = records[str(pool["source_b_sample_id"])]
    target_frames = _fit_range_length(target)
    source_a_frames = _fit_range_length(source_a)
    source_b_frames = _fit_range_length(source_b)
    block_frames = 2 * width
    target_folds = _fold_ranges(target_frames)
    if len(target_folds) != fold_count:
        raise ValueError(f"Expected {fold_count} target folds, got {len(target_folds)}")
    source_a_blocks = _frame_blocks([[0, source_a_frames]], block_frames)
    source_b_blocks = _frame_blocks([[0, source_b_frames]], block_frames)
    fold_options: list[dict[str, Any]] = []
    available_counts = [len(source_a_blocks), len(source_b_blocks)]
    for fold_spec in target_folds:
        fold_index = int(fold_spec["fold"])
        start = int(fold_spec["start_frame"])
        stop = int(fold_spec["stop_frame"])
        training_segments = _training_segments(target_frames, fold_spec, width - 1)
        target_blocks = _frame_blocks(training_segments, block_frames)
        heldout_window_count = max(0, stop - start - width + 1)
        if heldout_window_count <= 0:
            raise ValueError(f"Target held-out fold is too short for width {width}")
        available_counts.append(len(target_blocks))
        fold_options.append(
            {
                "fold": fold_index,
                "heldout_frame_range": [int(start), int(stop)],
                "heldout_window_count": int(heldout_window_count),
                "available_target_training_block_count": len(target_blocks),
                "target_training_blocks_available": target_blocks,
                "target_training_blocks": target_blocks,
            }
        )
    block_count = _balanced_even_block_count(available_counts)
    if block_count < 2:
        raise ValueError(
            f"No even, matched two-source block budget for {pool['pool_id']} at width {width}"
        )
    pool_block_count_per_source = block_count // 2
    for fold in fold_options:
        fold["target_training_blocks"] = _select_blocks(
            fold["target_training_blocks_available"], block_count
        )
    return {
        "pair_id": f"{pool['pool_id']}_width_{width}",
        "pool_id": pool["pool_id"],
        "target_sample_id": str(pool["target_sample_id"]),
        "target_subject": str(pool["target_subject"]),
        "source_a_sample_id": str(pool["source_a_sample_id"]),
        "source_a_subject": str(pool["source_a_subject"]),
        "source_b_sample_id": str(pool["source_b_sample_id"]),
        "source_b_subject": str(pool["source_b_subject"]),
        "width_frames": width,
        "delay_embedding_windows_per_block": width + 1,
        "block_frames": block_frames,
        "channels": list(pool["channel_names"]),
        "channel_count": len(pool["channel_names"]),
        "target_dt_s": pool["target_dt_s"],
        "source_a_dt_s": pool["source_a_dt_s"],
        "source_b_dt_s": pool["source_b_dt_s"],
        "maximum_pairwise_relative_dt_difference": pool[
            "maximum_pairwise_relative_dt_difference"
        ],
        "fit_prefix_frames": {
            "target": target_frames,
            "source_a": source_a_frames,
            "source_b": source_b_frames,
        },
        "available_source_a_block_count": len(source_a_blocks),
        "available_source_b_block_count": len(source_b_blocks),
        "available_target_training_block_count_by_fold": [
            fold["available_target_training_block_count"] for fold in fold_options
        ],
        "training_block_count_per_single_source_or_target_fit": block_count,
        "training_block_count_per_source_in_pooled_fit": pool_block_count_per_source,
        "training_window_count_per_fit": block_count * (width + 1),
        "pooled_training_window_count_per_source": pool_block_count_per_source * (width + 1),
        "source_a_single_training_blocks": _select_blocks(source_a_blocks, block_count),
        "source_b_single_training_blocks": _select_blocks(source_b_blocks, block_count),
        "source_a_pooled_training_blocks": _select_blocks(
            source_a_blocks, pool_block_count_per_source
        ),
        "source_b_pooled_training_blocks": _select_blocks(
            source_b_blocks, pool_block_count_per_source
        ),
        "target_folds": fold_options,
    }


def _tderica_state(v21b_report: dict[str, Any]) -> tuple[Path, dict[str, str], str]:
    tderica_root = Path(v21b_report["tderica_source_path"]).resolve()
    setup_path = tderica_root / "setup.py"
    setup_text = setup_path.read_text(encoding="utf-8")
    match = re.search(r"version\s*=\s*['\"]([^'\"]+)['\"]", setup_text)
    if not match:
        raise ValueError(f"Could not read TDE-RICA package version: {setup_path}")
    version = match.group(1)
    if version != "0.1.1":
        raise ValueError(f"C0v2.2 requires the maintained TDE-RICA 0.1.1 source; found {version}")
    hashes = {"setup.py": _sha256(setup_path)}
    for filename in TDERICA_FILES:
        hashes[f"tderica/{filename}"] = _sha256(tderica_root / "tderica" / filename)
    return tderica_root, hashes, version


def _build_protocol(args: argparse.Namespace) -> dict[str, Any]:
    prior = _verify_prior_sequence()
    c0 = prior["c0_report"]
    v21 = prior["v21_manifest"]
    v21b_protocol = prior["v21b_protocol"]
    v21b_report = prior["v21b_report"]
    records = _records_by_sample(c0)
    same_protocol_key = list(v21b_protocol["parameters"]["same_protocol_key"])
    candidates_by_sample = {
        str(record["sample_id"]): record
        for record in records.values()
        if list(record["protocol_key"]) == same_protocol_key
    }
    selected_sample_ids = sorted(
        {str(choice["target_sample_id"]) for choice in v21["choices"]}
        | {
            str(candidate["source_sample_id"])
            for choice in v21["choices"]
            for candidate in choice["candidate_sources"]
        },
        key=int,
    )
    for sample_id in selected_sample_ids:
        if sample_id not in candidates_by_sample:
            raise ValueError(f"C0v2.1 candidate is absent from the same-protocol data: {sample_id}")
        _validate_record_files(candidates_by_sample[sample_id])
    candidate_screen, pools = _candidate_pools(
        v21,
        candidates_by_sample,
        int(v21b_protocol["parameters"]["minimum_shared_channels"]),
        float(v21b_protocol["parameters"]["minimum_target_coverage_fraction"]),
        MAXIMUM_RELATIVE_DT,
    )
    if len(candidate_screen) != 168 or len(pools) != 15:
        raise ValueError(
            f"C0v2.2 prefit screen changed: expected 168 candidate pairs and 15 eligible, "
            f"observed {len(candidate_screen)} and {len(pools)}"
        )
    target_ids_with_pools = {pool["target_subject"] for pool in pools}
    all_target_ids = {str(choice["target_subject"]) for choice in v21["choices"]}
    target_specific_intersections: dict[str, list[str]] = {}
    for target_subject in sorted(target_ids_with_pools, key=int):
        target_channels = [
            set(pool["channel_names"])
            for pool in pools
            if pool["target_subject"] == target_subject
        ]
        common = set.intersection(*target_channels)
        target_specific_intersections[target_subject] = sorted(common)
    all_pool_channels = [set(pool["channel_names"]) for pool in pools]
    global_common = sorted(set.intersection(*all_pool_channels))
    plans = [
        _width_plan(pool, candidates_by_sample, width, FOLDS)
        for pool in pools
        for width in WIDTHS
    ]
    tderica_root, tderica_hashes, tderica_version = _tderica_state(v21b_report)
    parameters = v21b_protocol["parameters"]
    expected_fits = len(plans) * (
        3 * len(SEEDS) + FOLDS * len(SEEDS)
    )
    if expected_fits != 1200:
        raise ValueError(f"Unexpected planned RICA fit count: {expected_fits}")
    return {
        "schema": "magi_c0v2_2_two_source_pooling_protocol_v1",
        "status": "frozen_for_fit",
        "frozen_at_utc": _now(),
        "analysis_scope": (
            "Fit-prefix-only, two-source pooling versus matched single-source bases and a "
            "fold-specific target basis; no calibration/test scores or predictions."
        ),
        "prior_artifacts": {
            "c0_report_path": str(C0_REPORT),
            "c0_report_sha256": prior["hashes"]["c0_report_sha256"],
            "c0v2_1_source_manifest_path": str(V21_MANIFEST),
            "c0v2_1_source_manifest_sha256": prior["hashes"]["c0v2_1_source_manifest_sha256"],
            "c0v2_1b_protocol_path": str(V21B_PROTOCOL),
            "c0v2_1b_protocol_sha256": prior["hashes"]["c0v2_1b_protocol_sha256"],
            "c0v2_1b_report_path": str(V21B_REPORT),
            "c0v2_1b_report_sha256": prior["hashes"]["c0v2_1b_report_sha256"],
            "c0v2_1c_protocol_path": str(V21C_PROTOCOL),
            "c0v2_1c_protocol_sha256": prior["hashes"]["c0v2_1c_protocol_sha256"],
            "c0v2_1c_report_path": str(V21C_REPORT),
            "c0v2_1c_report_sha256": prior["hashes"]["c0v2_1c_report_sha256"],
        },
        "prior_artifact_hashes": prior["hashes"],
        "runner_script_path": str(Path(__file__).resolve()),
        "runner_script_sha256": _sha256(Path(__file__)),
        "shared_c0v2_1_runner_path": str(ROOT / "tools" / "audit_c0v2_1_single_source.py"),
        "shared_c0v2_1_runner_sha256": _sha256(
            ROOT / "tools" / "audit_c0v2_1_single_source.py"
        ),
        "window_planning_helper_path": str(ROOT / "tools" / "audit_c0v2_1b_generalization.py"),
        "window_planning_helper_sha256": _sha256(
            ROOT / "tools" / "audit_c0v2_1b_generalization.py"
        ),
        "tderica_source_path": str(tderica_root),
        "tderica_package_version": tderica_version,
        "tderica_source_files_sha256": tderica_hashes,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "blas_openmp_threads": 1,
        },
        "parameters": {
            "components": int(parameters["components"]),
            "maximum_gram_condition_number": float(
                parameters["maximum_gram_condition_number"]
            ),
            "maximum_normal_equation_relative_residual": float(
                parameters["maximum_normal_equation_relative_residual"]
            ),
            "relative_singular_value_tolerance": float(
                parameters["relative_singular_value_tolerance"]
            ),
            "lambda": float(parameters["lambda"]),
            "max_iter": int(parameters["max_iter"]),
            "tolerance": float(parameters["tolerance"]),
            "whiten": bool(parameters["whiten"]),
            "normalization": parameters["normalization"],
            "widths_frames": list(WIDTHS),
            "fold_count": FOLDS,
            "seeds": list(SEEDS),
            "minimum_shared_channels": int(parameters["minimum_shared_channels"]),
            "minimum_target_coverage_fraction": float(
                parameters["minimum_target_coverage_fraction"]
            ),
            "maximum_pairwise_relative_dt_difference": MAXIMUM_RELATIVE_DT,
            "embargo_frames": "width_frames - 1",
            "delay_embedding_block_frames": "2 * width_frames",
            "delay_embedding_windows_per_block": "width_frames + 1",
            "fit_attempt_count_expected": expected_fits,
            "optimizer_numeric_gates": {
                "maximum_gram_condition_number": float(
                    parameters["maximum_gram_condition_number"]
                ),
                "maximum_normal_equation_relative_residual": float(
                    parameters["maximum_normal_equation_relative_residual"]
                ),
                "relative_singular_value_tolerance": float(
                    parameters["relative_singular_value_tolerance"]
                ),
            },
        },
        "design": {
            "source_pair_screen_rule": (
                "Enumerate all unordered pairs among the prefit C0v2.1 candidate sources for "
                "each target. Keep a pair only when the three-way intersection of the target, "
                "source A, and source B fit-valid channel sets has at least 32 channels, covers "
                "at least 50% of target fit-valid channels, and both inherited single-source "
                "candidates passed their prefit gates."
            ),
            "candidate_pair_screen_count": len(candidate_screen),
            "candidate_pair_screen": candidate_screen,
            "eligible_pool_count": len(pools),
            "eligible_target_subjects": sorted(target_ids_with_pools, key=int),
            "target_subjects_without_eligible_pool": sorted(
                all_target_ids - target_ids_with_pools, key=int
            ),
            "eligible_pools": pools,
            "observation_space": {
                "rule": (
                    "Within each target/source-A/source-B comparison, use exactly the sorted "
                    "three-way fit-valid channel intersection for pooled, source-A-only, "
                    "source-B-only, and target-individual fits. Channel sets are frozen per "
                    "pool comparison before fitting; no arm changes its observation space."
                ),
                "global_intersection_channel_count": len(global_common),
                "global_intersection_channel_names": global_common,
                "target_specific_intersection_channel_counts": {
                    target: len(names)
                    for target, names in target_specific_intersections.items()
                },
                "rationale": (
                    "The common intersection across all eligible pools is smaller than rank 14; "
                    "pair-specific fixed observation sets preserve each eligible comparison "
                    "while holding channels identical across its four arms."
                ),
            },
            "fit_split_and_fold_rule": (
                "Use only the C0-vetted chronological fit prefix [0, calibration_boundary). "
                "Partition target fit-prefix frames into five chronological held-out folds; "
                "training delay windows are built from the remaining fit-prefix segments after "
                "a width-1 raw-frame embargo. Source fits use the complete source fit prefix."
            ),
            "matched_window_budget_rule": (
                "For each target/source pair and width, choose q as the largest even block count "
                "not exceeding the minimum available count across both source fit prefixes and "
                "all five target training folds. Each block spans 2*width raw frames and yields "
                "width+1 delay windows. Each single-source fit and target-fold fit uses q blocks; "
                "the pooled fit uses q/2 blocks from each source, so every arm has exactly "
                "q*(width+1) training windows. Counts may differ across pairs and widths."
            ),
            "width_plans": plans,
            "comparison_arms": [
                "single_source_A",
                "single_source_B",
                "pooled_source_A_plus_B",
                "individual_target_fold_specific",
            ],
            "fit_order_within_seed": [
                "single_source_A",
                "single_source_B",
                "pooled_source_A_plus_B",
                "individual_target_fold_specific_by_fold",
            ],
            "primary_estimand": {
                "metric": "held-out target projection-energy retention fraction",
                "contrast": "R_pool - mean(R_source_A, R_source_B)",
                "interpretation": (
                    "Positive values indicate greater target held-out projection-energy retention "
                    "for the pooled source basis than the average of the two matched single-source "
                    "bases, on the same held-out windows and fixed channel set."
                ),
                "scoring_windows": "target held-out fit-prefix windows only",
                "primary_centering": "raw target activity",
                "secondary_centering": (
                    "Subtract the target fold's training-window mean from held-out target windows "
                    "before projection; use the same mean for every representation arm."
                ),
                "additional_descriptive_contrasts": [
                    "R_pool - R_source_A",
                    "R_pool - R_source_B",
                ],
                "metric_limit": "Projection-energy proxy; not mutual information.",
            },
            "aggregation": {
                "within_pool": "Equal mean across five chronological folds and five seeds.",
                "within_target": "Equal mean across eligible source pairs for the target.",
                "across_targets": "Equal mean across eligible target animals.",
                "target_level_primary_comparison": "Five eligible target animals; widths reported separately.",
                "inference": (
                    "Report descriptive contrasts only; folds, seeds, and candidate pairs are "
                    "correlated repeated measurements. No p-values or acceptance threshold."
                ),
            },
            "fit_count_rule": (
                "Per pool and width: 3 source arms * 5 seeds + 5 target folds * 5 seeds = 40 fits."
            ),
            "fit_count_expected": expected_fits,
            "data_access_exclusions": {
                "calibration_values_loaded": False,
                "test_values_loaded": False,
                "calibration_or_test_scores_computed": False,
                "prediction_models_fitted": False,
                "previous_bases_reused": False,
            },
            "numerical_maintenance_separation": (
                "TDE-RICA 0.1.1 is recorded as the implementation/source version used for new "
                "C0v2.2 fits. It does not change rank, observation sets, source eligibility, "
                "window budgets, seeds, contrasts, or aggregation. Sealed C0v2.1b/C0v2.1c "
                "artifacts are read-only provenance inputs and are not refitted or overwritten."
            ),
        },
        "input_provenance": [
            _sample_provenance(candidates_by_sample[sample_id])
            for sample_id in selected_sample_ids
        ],
        "fit_prefix_only": True,
        "calibration_values_loaded": False,
        "test_values_loaded": False,
        "calibration_or_test_scores_computed": False,
        "prediction_models_fitted": False,
        "previous_bases_reused": False,
    }


def _check_fit_outputs(report_path: Path, basis_dir: Path) -> None:
    for path in (
        report_path,
        report_path.with_suffix(report_path.suffix + ".sha256"),
    ):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite C0v2.2 output: {path}")
    if basis_dir.exists() and any(basis_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty C0v2.2 basis directory: {basis_dir}")


def _check_new_outputs(protocol_path: Path, report_path: Path, basis_dir: Path) -> None:
    for path in (
        protocol_path,
        protocol_path.with_suffix(protocol_path.suffix + ".sha256"),
    ):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite C0v2.2 output: {path}")
    _check_fit_outputs(report_path, basis_dir)


def _check_replaceable_prefit_protocol(
    protocol_path: Path, report_path: Path, basis_dir: Path
) -> str:
    if not protocol_path.is_file():
        raise FileNotFoundError(f"No existing C0v2.2 protocol to replace: {protocol_path}")
    existing = _load_json(protocol_path)
    if existing.get("status") != "frozen_for_fit":
        raise ValueError("Only an unfitted frozen C0v2.2 protocol can be replaced")
    digest = _sha256(protocol_path)
    _verify_optional_sidecar(protocol_path, digest)
    _check_fit_outputs(report_path, basis_dir)
    return digest


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _embed_frames(values: np.ndarray, width: int, delayembed_batch: Any) -> np.ndarray:
    batch = np.ascontiguousarray(values[:, :, None], dtype=np.float64)
    embedded = delayembed_batch(batch, width, n_jobs=1)[:, :, :, 0]
    if embedded.ndim != 3 or not np.all(np.isfinite(embedded)):
        raise ValueError("Delay embedding returned invalid values")
    return np.ascontiguousarray(embedded, dtype=np.float64)


def _embed_blocks(
    values: np.ndarray,
    blocks: list[dict[str, int]],
    width: int,
    delayembed_batch: Any,
) -> np.ndarray:
    embedded_blocks = [
        _embed_frames(values[int(block["start_frame"]) : int(block["stop_frame"])], width, delayembed_batch)
        for block in blocks
    ]
    if not embedded_blocks:
        raise ValueError("Cannot embed an empty block set")
    embedded = np.concatenate(embedded_blocks, axis=0)
    expected = len(blocks) * (width + 1)
    if embedded.shape[0] != expected:
        raise ValueError(f"Delay-window count mismatch: {embedded.shape[0]} != {expected}")
    return embedded


def _fit_one(
    audit: dict[str, Any],
    plan: dict[str, Any],
    basis_dir: Path,
    representation: str,
    fold: int | None,
    seed: int,
    embedded: np.ndarray,
    rica_module: Any,
    project: Any,
    parameters: dict[str, Any],
) -> tuple[np.ndarray | None, dict[str, Any]]:
    fold_label = "source" if fold is None else f"fold_{fold}"
    basis_name = (
        f"{plan['pair_id']}_{representation}_{fold_label}_seed_{seed}.npz"
    )
    basis_path = basis_dir / basis_name
    attempt: dict[str, Any] = {
        "attempt_index": len(audit["fit_attempts"]),
        "pair_id": plan["pair_id"],
        "target_subject": plan["target_subject"],
        "source_subjects": [plan["source_a_subject"], plan["source_b_subject"]],
        "width_frames": plan["width_frames"],
        "representation": representation,
        "fold": fold,
        "seed": seed,
        "channel_count": plan["channel_count"],
        "training_window_count": int(embedded.shape[0]),
        "feature_count": int(embedded.shape[1] * embedded.shape[2]),
        "basis_path": str(basis_path),
        "status": "started",
    }
    audit["fit_attempts"].append(attempt)
    _atomic_json(Path(audit["report_path"]), audit)
    coefficients: np.ndarray | None = None
    try:
        coefficients, optimizer = _capture_rica_fit(
            embedded,
            components=int(parameters["components"]),
            seed=int(seed),
            lambda_=float(parameters["lambda"]),
            max_iter=int(parameters["max_iter"]),
            tol=float(parameters["tolerance"]),
            rica_module=rica_module,
        )
        basis_sha256 = _save_basis(
            basis_path,
            coefficients,
            plan["channels"],
            int(plan["width_frames"]),
        )
        diagnostics = _fit_diagnostics(
            coefficients, optimizer, embedded, project, parameters
        )
        optimizer_success = bool(optimizer.get("success", False))
        numeric_gates_pass = bool(diagnostics.get("numeric_gates_pass", False))
        attempt.update(
            {
                "status": "fit_completed",
                "basis_sha256": basis_sha256,
                "optimizer": optimizer,
                "diagnostics": diagnostics,
                "optimizer_success": optimizer_success,
                "numeric_gates_pass": numeric_gates_pass,
                "downstream_eligible": optimizer_success and numeric_gates_pass,
            }
        )
    except Exception as exc:  # retain each failed fit in the audit
        attempt.update(
            {
                "status": "fit_failed",
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "optimizer_success": False,
                "numeric_gates_pass": False,
                "downstream_eligible": False,
            }
        )
        if basis_path.is_file():
            attempt["basis_sha256"] = _sha256(basis_path)
    _atomic_json(Path(audit["report_path"]), audit)
    return coefficients, attempt


def _score_basis(
    heldout: np.ndarray,
    coefficients: np.ndarray | None,
    target_training_mean: np.ndarray,
    project: Any,
    downstream_eligible: bool,
) -> dict[str, Any]:
    if coefficients is None or not downstream_eligible:
        return {"status": "fit_not_eligible"}
    try:
        raw = _projection_metrics(
            heldout,
            coefficients,
            project,
            rtol=PROJECTION_RTOL,
            atol=PROJECTION_ATOL,
        )
        centered_values = heldout - target_training_mean[None, :, :]
        centered = _projection_metrics(
            centered_values,
            coefficients,
            project,
            rtol=PROJECTION_RTOL,
            atol=PROJECTION_ATOL,
        )
        return {
            "status": "scored",
            "raw": raw,
            "target_training_mean_centered": centered,
        }
    except Exception as exc:
        return {
            "status": "projection_failed",
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }


def _retention(score: dict[str, Any], centering: str) -> float | None:
    if score.get("status") != "scored":
        return None
    value = score[centering].get("projection_energy_retention_fraction")
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _finite_mean(values: list[float | None]) -> dict[str, Any]:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    return {
        "count": len(finite),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "minimum": float(min(finite)),
        "maximum": float(max(finite)),
    }


def _make_seed_result(
    fold: int,
    seed: int,
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    score_pool: dict[str, Any],
    score_target: dict[str, Any],
    target_mean: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "fold": fold,
        "seed": seed,
        "target_training_mean_sha256": _array_sha256(target_mean),
        "scores": {
            "single_source_A": score_a,
            "single_source_B": score_b,
            "pooled_source_A_plus_B": score_pool,
            "individual_target": score_target,
        },
        "contrasts": {},
    }
    for centering, suffix in (
        ("raw", "raw"),
        ("target_training_mean_centered", "centered"),
    ):
        values = {
            "source_a": _retention(score_a, centering),
            "source_b": _retention(score_b, centering),
            "pooled": _retention(score_pool, centering),
        }
        if all(value is not None for value in values.values()):
            result["contrasts"][f"pool_minus_mean_single_{suffix}"] = _pooling_delta(
                values["pooled"], values["source_a"], values["source_b"]
            )
            result["contrasts"][f"pool_minus_source_a_{suffix}"] = float(
                values["pooled"] - values["source_a"]
            )
            result["contrasts"][f"pool_minus_source_b_{suffix}"] = float(
                values["pooled"] - values["source_b"]
            )
        else:
            result["contrasts"][f"pool_minus_mean_single_{suffix}"] = None
            result["contrasts"][f"pool_minus_source_a_{suffix}"] = None
            result["contrasts"][f"pool_minus_source_b_{suffix}"] = None
    return result


def _run_pair_width(
    audit: dict[str, Any],
    plan: dict[str, Any],
    records: dict[str, dict[str, Any]],
    basis_dir: Path,
    delayembed_batch: Any,
    rica_module: Any,
    project: Any,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    target_record = records[plan["target_sample_id"]]
    source_a_record = records[plan["source_a_sample_id"]]
    source_b_record = records[plan["source_b_sample_id"]]
    channels = plan["channels"]
    target_values = _fit_values(target_record, channels)
    source_a_values = _fit_values(source_a_record, channels)
    source_b_values = _fit_values(source_b_record, channels)
    width = int(plan["width_frames"])
    source_a_single = _embed_blocks(
        source_a_values, plan["source_a_single_training_blocks"], width, delayembed_batch
    )
    source_b_single = _embed_blocks(
        source_b_values, plan["source_b_single_training_blocks"], width, delayembed_batch
    )
    source_a_pool = _embed_blocks(
        source_a_values, plan["source_a_pooled_training_blocks"], width, delayembed_batch
    )
    source_b_pool = _embed_blocks(
        source_b_values, plan["source_b_pooled_training_blocks"], width, delayembed_batch
    )
    pooled_training = np.concatenate((source_a_pool, source_b_pool), axis=0)
    expected_windows = int(plan["training_window_count_per_fit"])
    if any(
        embedded.shape[0] != expected_windows
        for embedded in (source_a_single, source_b_single, pooled_training)
    ):
        raise ValueError(f"Matched source window budget failed for {plan['pair_id']}")

    prepared_folds: list[dict[str, Any]] = []
    for fold_plan in plan["target_folds"]:
        start, stop = map(int, fold_plan["heldout_frame_range"])
        training = _embed_blocks(
            target_values, fold_plan["target_training_blocks"], width, delayembed_batch
        )
        heldout = _embed_frames(target_values[start:stop], width, delayembed_batch)
        if training.shape[0] != expected_windows:
            raise ValueError(f"Target training window budget failed for {plan['pair_id']}")
        if heldout.shape[0] != int(fold_plan["heldout_window_count"]):
            raise ValueError(f"Target held-out window count changed for {plan['pair_id']}")
        prepared_folds.append(
            {
                "fold": int(fold_plan["fold"]),
                "training": training,
                "heldout": heldout,
                "target_training_mean": np.mean(training, axis=0),
            }
        )

    result: dict[str, Any] = {
        "pair_id": plan["pair_id"],
        "pool_id": plan["pool_id"],
        "target_subject": plan["target_subject"],
        "source_subjects": [plan["source_a_subject"], plan["source_b_subject"]],
        "width_frames": width,
        "channel_count": plan["channel_count"],
        "training_block_count_per_fit": plan[
            "training_block_count_per_single_source_or_target_fit"
        ],
        "training_block_count_per_source_in_pool": plan[
            "training_block_count_per_source_in_pooled_fit"
        ],
        "training_window_count_per_fit": expected_windows,
        "fold_results": [
            {
                "fold": fold["fold"],
                "heldout_window_count": int(fold["heldout"].shape[0]),
                "seed_results": [],
            }
            for fold in prepared_folds
        ],
    }
    audit["target_pair_width_results"].append(result)
    _atomic_json(Path(audit["report_path"]), audit)
    for seed in parameters["seeds"]:
        fit_a = _fit_one(
            audit, plan, basis_dir, "single_source_A", None, int(seed), source_a_single,
            rica_module, project, parameters,
        )
        fit_b = _fit_one(
            audit, plan, basis_dir, "single_source_B", None, int(seed), source_b_single,
            rica_module, project, parameters,
        )
        fit_pool = _fit_one(
            audit, plan, basis_dir, "pooled_source_A_plus_B", None, int(seed), pooled_training,
            rica_module, project, parameters,
        )
        for fold_index, fold in enumerate(prepared_folds):
            fold_plan = plan["target_folds"][fold_index]
            fit_target = _fit_one(
                audit,
                plan,
                basis_dir,
                "individual_target",
                int(fold["fold"]),
                int(seed),
                fold["training"],
                rica_module,
                project,
                parameters,
            )
            scores = [
                _score_basis(fold["heldout"], coeff, fold["target_training_mean"], project, bool(attempt.get("downstream_eligible")))
                for coeff, attempt in (fit_a, fit_b, fit_pool, fit_target)
            ]
            seed_result = _make_seed_result(
                int(fold["fold"]),
                int(seed),
                scores[0],
                scores[1],
                scores[2],
                scores[3],
                fold["target_training_mean"],
            )
            fold_result = result["fold_results"][fold_index]
            fold_result["seed_results"].append(seed_result)
            _atomic_json(Path(audit["report_path"]), audit)
    contrast_names = (
        "pool_minus_mean_single_raw",
        "pool_minus_source_a_raw",
        "pool_minus_source_b_raw",
        "pool_minus_mean_single_centered",
        "pool_minus_source_a_centered",
        "pool_minus_source_b_centered",
    )
    result["contrast_summaries"] = {
        name: _finite_mean(
            [
                seed_result["contrasts"][name]
                for fold in result["fold_results"]
                for seed_result in fold["seed_results"]
            ]
        )
        for name in contrast_names
    }
    result["individual_target_retention_summaries"] = {
        centering: _finite_mean(
            [
                _retention(seed_result["scores"]["individual_target"], centering)
                for fold in result["fold_results"]
                for seed_result in fold["seed_results"]
            ]
        )
        for centering in ("raw", "target_training_mean_centered")
    }
    return result


def _target_level_summary(pair_results: list[dict[str, Any]]) -> dict[str, Any]:
    widths = sorted({int(result["width_frames"]) for result in pair_results})
    by_width: list[dict[str, Any]] = []
    for width in widths:
        width_results = [result for result in pair_results if int(result["width_frames"]) == width]
        target_rows: list[dict[str, Any]] = []
        for target in sorted({str(result["target_subject"]) for result in width_results}, key=int):
            target_pairs = [result for result in width_results if str(result["target_subject"]) == target]
            target_rows.append(
                {
                    "target_subject": target,
                    "eligible_source_pair_count": len(target_pairs),
                    "primary_raw_delta_pool_minus_mean_single": _finite_mean(
                        [
                            result["contrast_summaries"]["pool_minus_mean_single_raw"]["mean"]
                            for result in target_pairs
                        ]
                    ),
                    "secondary_centered_delta_pool_minus_mean_single": _finite_mean(
                        [
                            result["contrast_summaries"]["pool_minus_mean_single_centered"]["mean"]
                            for result in target_pairs
                        ]
                    ),
                    "raw_delta_pool_minus_source_a": _finite_mean(
                        [result["contrast_summaries"]["pool_minus_source_a_raw"]["mean"] for result in target_pairs]
                    ),
                    "raw_delta_pool_minus_source_b": _finite_mean(
                        [result["contrast_summaries"]["pool_minus_source_b_raw"]["mean"] for result in target_pairs]
                    ),
                }
            )
        by_width.append(
            {
                "width_frames": width,
                "eligible_target_count": len(target_rows),
                "target_summaries": target_rows,
                "equal_target_weighted_primary_raw_delta": _finite_mean(
                    [row["primary_raw_delta_pool_minus_mean_single"]["mean"] for row in target_rows]
                ),
                "equal_target_weighted_secondary_centered_delta": _finite_mean(
                    [row["secondary_centered_delta_pool_minus_mean_single"]["mean"] for row in target_rows]
                ),
            }
        )
    return {
        "aggregation_rule": (
            "Equal means over folds and seeds within pair, equal means over source pairs within "
            "target, then equal means over eligible target animals. Widths are separate."
        ),
        "by_width": by_width,
        "inference_limit": (
            "Descriptive only. Folds, seeds, and source-pair conditions are correlated repeated "
            "measurements; no p-values or acceptance threshold."
        ),
    }


def _check_frozen_protocol(protocol_path: Path, report_path: Path, basis_dir: Path) -> tuple[dict[str, Any], str]:
    protocol = _load_json(protocol_path)
    protocol_sha = _sha256(protocol_path)
    _verify_optional_sidecar(protocol_path, protocol_sha)
    if protocol.get("status") != "frozen_for_fit":
        raise ValueError(f"C0v2.2 protocol is not frozen: {protocol.get('status')}")
    if protocol.get("runner_script_sha256") != _sha256(Path(__file__)):
        raise ValueError("C0v2.2 runner changed after protocol freeze")
    if protocol.get("shared_c0v2_1_runner_sha256") != _sha256(
        ROOT / "tools" / "audit_c0v2_1_single_source.py"
    ):
        raise ValueError("Shared C0v2.1 data/fit helper changed after protocol freeze")
    if protocol.get("window_planning_helper_sha256") != _sha256(
        ROOT / "tools" / "audit_c0v2_1b_generalization.py"
    ):
        raise ValueError("C0v2.1b window-planning helper changed after protocol freeze")
    tderica_root, current_tderica_hashes, version = _tderica_state(
        _load_json(V21B_REPORT)
    )
    if version != protocol.get("tderica_package_version"):
        raise ValueError("TDE-RICA package version changed after C0v2.2 protocol freeze")
    if current_tderica_hashes != protocol.get("tderica_source_files_sha256"):
        raise ValueError("TDE-RICA sources changed after C0v2.2 protocol freeze")
    if str(tderica_root) != protocol.get("tderica_source_path"):
        raise ValueError("TDE-RICA source path changed after C0v2.2 protocol freeze")
    prior = _verify_prior_sequence()
    if prior["hashes"] != protocol.get("prior_artifact_hashes"):
        raise ValueError("C0v2.1b/c or C0v2.1 input artifacts changed after freeze")
    records = _records_by_sample(prior["c0_report"])
    for item in protocol["input_provenance"]:
        record = records[item["sample_id"]]
        _validate_record_files(record)
        if _sample_provenance(record) != item:
            raise ValueError(f"C0 data provenance changed after C0v2.2 freeze: {item['sample_id']}")
    _check_fit_outputs(report_path, basis_dir)
    return protocol, protocol_sha


def _run_fit(args: argparse.Namespace) -> None:
    protocol, protocol_sha = _check_frozen_protocol(args.protocol, args.report, args.basis_dir)
    tderica_root = Path(protocol["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import _rica, delayembed_batch, project  # noqa: E402

    if args.basis_dir.exists() and not any(args.basis_dir.iterdir()):
        args.basis_dir.rmdir()
    args.basis_dir.mkdir(parents=True, exist_ok=True)
    prior = _verify_prior_sequence()
    records = _records_by_sample(prior["c0_report"])
    audit: dict[str, Any] = {
        "schema": "magi_c0v2_2_two_source_pooling_audit_v1",
        "status": "running",
        "started_at_utc": _now(),
        "protocol_manifest_path": str(args.protocol.resolve()),
        "protocol_manifest_sha256": protocol_sha,
        "report_path": str(args.report.resolve()),
        "basis_directory": str(args.basis_dir.resolve()),
        "runner_script_sha256": _sha256(Path(__file__)),
        "tderica_package_version": protocol["tderica_package_version"],
        "tderica_source_files_sha256": protocol["tderica_source_files_sha256"],
        "fit_prefix_only": True,
        "calibration_values_loaded": False,
        "test_values_loaded": False,
        "calibration_or_test_scores_computed": False,
        "prediction_models_fitted": False,
        "previous_bases_reused": False,
        "expected_fit_attempt_count": protocol["parameters"]["fit_attempt_count_expected"],
        "input_provenance": protocol["input_provenance"],
        "target_pair_width_results": [],
        "fit_attempts": [],
        "summary": None,
        "primary_summary": None,
    }
    _atomic_json(args.report, audit)
    parameters = protocol["parameters"]
    for plan in protocol["design"]["width_plans"]:
        _run_pair_width(
            audit,
            plan,
            records,
            args.basis_dir,
            delayembed_batch,
            _rica,
            project,
            parameters,
        )
    expected = int(protocol["parameters"]["fit_attempt_count_expected"])
    fit_attempts = audit["fit_attempts"]
    optimizer_passes = all(
        attempt.get("status") == "fit_completed"
        and attempt.get("optimizer_success") is True
        and attempt.get("numeric_gates_pass") is True
        for attempt in fit_attempts
    )
    score_rows = [
        seed_result
        for pair_result in audit["target_pair_width_results"]
        for fold_result in pair_result["fold_results"]
        for seed_result in fold_result["seed_results"]
    ]
    expected_score_rows = len(protocol["design"]["width_plans"]) * FOLDS * len(SEEDS)
    complete_score_rows = all(
        all(
            _retention(seed_result["scores"][arm], centering) is not None
            for arm in (
                "single_source_A",
                "single_source_B",
                "pooled_source_A_plus_B",
                "individual_target",
            )
            for centering in ("raw", "target_training_mean_centered")
        )
        for seed_result in score_rows
    )
    audit["primary_summary"] = _target_level_summary(audit["target_pair_width_results"])
    audit["summary"] = {
        "fit_attempt_count": len(fit_attempts),
        "expected_fit_attempt_count": expected,
        "fit_attempts_all_completed": len(fit_attempts) == expected
        and all(attempt.get("status") == "fit_completed" for attempt in fit_attempts),
        "optimizer_and_numeric_gates_all_passed": optimizer_passes,
        "score_row_count": len(score_rows),
        "expected_score_row_count": expected_score_rows,
        "all_raw_and_centered_scores_finite": complete_score_rows,
        "pool_width_comparison_count": len(audit["target_pair_width_results"]),
        "eligible_target_count": len(protocol["design"]["eligible_target_subjects"]),
        "all_gates_passed": (
            len(fit_attempts) == expected
            and optimizer_passes
            and len(score_rows) == expected_score_rows
            and complete_score_rows
        ),
    }
    audit["status"] = (
        "completed_all_fits_and_transfer_scores_passed"
        if audit["summary"]["all_gates_passed"]
        else "completed_with_fit_or_transfer_failures"
    )
    audit["completed_at_utc"] = _now()
    _atomic_json(args.report, audit)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "fit"), required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--basis-dir", type=Path, default=DEFAULT_BASES)
    parser.add_argument(
        "--replace-prefit-protocol",
        action="store_true",
        help="replace a frozen C0v2.2 protocol only when no fit report or bases exist",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.protocol = args.protocol.resolve()
    args.report = args.report.resolve()
    args.basis_dir = args.basis_dir.resolve()
    if args.phase == "freeze":
        previous_protocol_sha256 = None
        if args.replace_prefit_protocol:
            previous_protocol_sha256 = _check_replaceable_prefit_protocol(
                args.protocol, args.report, args.basis_dir
            )
        else:
            _check_new_outputs(args.protocol, args.report, args.basis_dir)
        protocol = _build_protocol(args)
        if previous_protocol_sha256 is not None:
            protocol["prefit_revision"] = {
                "supersedes_protocol_sha256": previous_protocol_sha256,
                "reason": (
                    "The first fit preflight incorrectly treated the existing frozen protocol "
                    "as an output collision. It failed before creating a report or any fit bases."
                ),
            }
        protocol_sha = _atomic_json(args.protocol, protocol)
        print(
            json.dumps(
                {
                    "status": protocol["status"],
                    "protocol_path": str(args.protocol),
                    "protocol_sha256": protocol_sha,
                    "eligible_pool_count": protocol["design"]["eligible_pool_count"],
                    "fit_attempt_count_expected": protocol["parameters"]["fit_attempt_count_expected"],
                    "calibration_values_loaded": False,
                    "test_values_loaded": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    if args.replace_prefit_protocol:
        raise ValueError("--replace-prefit-protocol is valid only with --phase freeze")
    _run_fit(args)
    print(
        json.dumps(
            {
                "status": _load_json(args.report)["status"],
                "report_path": str(args.report),
                "report_sha256": _sha256(args.report),
                "basis_directory": str(args.basis_dir),
                "fit_attempt_count": len(_load_json(args.report)["fit_attempts"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

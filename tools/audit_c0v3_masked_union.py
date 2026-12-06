#!/usr/bin/env python3
"""Freeze and run C0v3 fixed-ID observation and masked-union transfer."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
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
    PROJECTION_ATOL,
    PROJECTION_RTOL,
    _resolve_record_path,
    _save_basis,
    _sha256,
    _validate_record_files,
    _projection_metrics,
)
from tools.audit_c0v2_1b_generalization import (  # noqa: E402
    _fold_ranges,
    _frame_blocks,
    _select_blocks,
)
from tools.audit_c0v2_2_pooling import (  # noqa: E402
    _load_json,
    _records_by_sample,
    _sample_provenance,
    _tderica_state,
    _verify_optional_sidecar,
    _verify_prior_sequence,
)

C0_DIR = ROOT / "results" / "closure" / "c0"
C0_REPORT = C0_DIR / "c0_data_feasibility.json"
V21_MANIFEST = C0_DIR / "c0v2_1_source_manifest.json"
V21B_REPORT = C0_DIR / "c0v2_1b_generalization_audit.json"
V22_PROTOCOL = C0_DIR / "c0v2_2_pooling_protocol.json"
V22_REPORT = C0_DIR / "c0v2_2_pooling_audit.json"
DEFAULT_PROTOCOL = C0_DIR / "c0v3_masked_union_protocol.json"
DEFAULT_REPORT = C0_DIR / "c0v3_masked_union_audit.json"
DEFAULT_BASES = C0_DIR / "c0v3_bases"
WIDTHS = (30, 120)
FOLDS = 5
SEEDS = (42, 43, 44, 45, 46)
COMPONENTS = 14
MAXIMUM_RELATIVE_DT = 0.0025
IDENTITY_SHUFFLE_SEED = 314159
OBSERVATION_MODES = ("fixed_intersection", "masked_union", "matched_budget_union")
IDENTITY_MODES = ("correct", "shuffled")
MODEL_MODES = ("single_source_A", "single_source_B", "pooled_source_A_plus_B")
TDERICA_FILES = ("_decompose.py", "_project.py", "_rica.py", "_tde.py")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )
    return digest


def _check_digest(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {actual} != {expected}")
    _verify_optional_sidecar(path, actual)
    return actual


def _verify_c0v2_2() -> dict[str, Any]:
    protocol = _load_json(V22_PROTOCOL)
    report = _load_json(V22_REPORT)
    protocol_sha = _sha256(V22_PROTOCOL)
    report_sha = _sha256(V22_REPORT)
    _verify_optional_sidecar(V22_PROTOCOL, protocol_sha)
    _verify_optional_sidecar(V22_REPORT, report_sha)
    if protocol.get("status") != "frozen_for_fit":
        raise ValueError("C0v2.2 protocol is not a frozen fit protocol")
    if report.get("protocol_manifest_sha256") != protocol_sha:
        raise ValueError("C0v2.2 report does not match its frozen protocol")
    if report.get("status") != "completed_all_fits_and_transfer_scores_passed":
        raise ValueError("C0v2.2 report is not a completed passing result")
    if report.get("summary", {}).get("all_gates_passed") is not True:
        raise ValueError("C0v2.2 numerical or score gates did not all pass")
    if report.get("calibration_values_loaded") is not False:
        raise ValueError("C0v2.2 unexpectedly loaded target calibration values")
    if report.get("test_values_loaded") is not False:
        raise ValueError("C0v2.2 unexpectedly loaded target test values")
    return {
        "protocol": protocol,
        "report": report,
        "protocol_sha256": protocol_sha,
        "report_sha256": report_sha,
    }


def _pairwise_relative_dt(records: list[dict[str, Any]]) -> float:
    differences = [
        abs(float(left["dt_s"]) / float(right["dt_s"]) - 1.0)
        for left, right in itertools.combinations(records, 2)
    ]
    return max(differences, default=0.0)


def _selection_matrix(
    native_names: list[str],
    union_names: list[str],
    true_to_label: dict[str, str] | None = None,
) -> np.ndarray:
    """Return the fixed one-hot H with shape (union IDs, native IDs)."""
    mapping = true_to_label or {name: name for name in native_names}
    if set(mapping) != set(native_names) or len(set(mapping.values())) != len(native_names):
        raise ValueError("Observation map must be a one-to-one mapping of native IDs")
    union_index = {name: index for index, name in enumerate(union_names)}
    if any(label not in union_index for label in mapping.values()):
        raise ValueError("Observation map contains a label outside the frozen union")
    operator = np.zeros((len(union_names), len(native_names)), dtype=np.float64)
    for native_index, native_name in enumerate(native_names):
        operator[union_index[mapping[native_name]], native_index] = 1.0
    if not np.all(operator.sum(axis=0) == 1.0) or np.any(operator.sum(axis=1) > 1.0):
        raise ValueError("Observation operator is not a one-hot selection/permutation")
    return operator


def _identity_shuffle(
    native_names: list[str], target_id: str, source_id: str, seed: int
) -> dict[str, Any]:
    names = sorted(native_names)
    if len(names) < 2:
        raise ValueError("Cannot define a non-identity shuffle for fewer than two IDs")
    key = f"{seed}:{target_id}:{source_id}".encode("utf-8")
    offset = 1 + int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (len(names) - 1)
    mapping = {name: names[(index + offset) % len(names)] for index, name in enumerate(names)}
    if any(mapping[name] == name for name in names):
        raise AssertionError("Cyclic identity control must be a derangement")
    return {"offset": offset, "true_to_label": mapping}


def _budget_channels(native_labels: list[str], count: int, block_index: int) -> list[str]:
    labels = sorted(native_labels)
    if count <= 0 or count > len(labels):
        raise ValueError("Matched observation count is outside the native ID set")
    start = (block_index * count) % len(labels)
    return [labels[(start + offset) % len(labels)] for offset in range(count)]


def _choose_target_pairs(
    manifest: dict[str, Any], records: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chosen: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for choice in manifest["choices"]:
        target_id = str(choice["target_sample_id"])
        target = records[target_id]
        selected = choice["selected_source"]
        if selected is None:
            excluded.append({"target_sample_id": target_id, "reason": "no prefit source A"})
            continue
        source_a_id = str(selected["source_sample_id"])
        source_a = records[source_a_id]
        if not selected.get("prefit_gate_pass", False):
            raise ValueError(f"Source A failed its frozen C0v2.1 eligibility gate: {source_a_id}")
        if target["protocol_key"] != source_a["protocol_key"]:
            raise ValueError(f"Source A is not in target {target_id}'s frozen protocol stratum")
        eligible: list[tuple[tuple[int, int, int], dict[str, Any], dict[str, Any], float]] = []
        candidates_audit: list[dict[str, Any]] = []
        target_names = set(target["fit_valid_channels"])
        a_names = set(source_a["fit_valid_channels"])
        for candidate in choice["candidate_sources"]:
            source_b_id = str(candidate["source_sample_id"])
            if source_b_id == source_a_id or source_b_id == target_id:
                continue
            source_b = records[source_b_id]
            relative_dt = _pairwise_relative_dt([target, source_a, source_b])
            b_names = set(source_b["fit_valid_channels"])
            intersection = target_names & a_names & b_names
            added_target_ids = len(target_names & (b_names - a_names))
            candidates_audit.append({
                "source_b_sample_id": source_b_id,
                "prefit_gate_pass": bool(candidate["prefit_gate_pass"]),
                "additional_target_ids": added_target_ids,
                "three_way_intersection_count": len(intersection),
                "maximum_pairwise_relative_dt_difference": relative_dt,
                "eligible_for_pair_selection": bool(candidate["prefit_gate_pass"])
                and relative_dt <= MAXIMUM_RELATIVE_DT,
            })
            if not candidate["prefit_gate_pass"] or relative_dt > MAXIMUM_RELATIVE_DT:
                continue
            key = (added_target_ids, len(intersection), -int(source_b["subject"]))
            eligible.append((key, candidate, source_b, relative_dt))
        if not eligible:
            excluded.append({
                "target_sample_id": target_id,
                "reason": "no candidate B passes inherited source and time-grid gates",
                "candidate_audit": candidates_audit,
            })
            continue
        _, candidate_b, source_b, relative_dt = max(eligible, key=lambda item: item[0])
        intersection_names = sorted(
            target_names & a_names & set(source_b["fit_valid_channels"])
        )
        union_names = sorted(
            target_names | a_names | set(source_b["fit_valid_channels"])
        )
        target_eval_names = sorted(target_names)
        pair = {
            "target_sample_id": target_id,
            "target_subject": str(target["subject"]),
            "source_a_sample_id": source_a_id,
            "source_a_subject": str(source_a["subject"]),
            "source_b_sample_id": str(source_b["sample_id"]),
            "source_b_subject": str(source_b["subject"]),
            "target_native_channel_names": target_eval_names,
            "source_a_native_channel_names": sorted(a_names),
            "source_b_native_channel_names": sorted(source_b["fit_valid_channels"]),
            "fixed_intersection_channel_names": intersection_names,
            "union_channel_names": union_names,
            "target_evaluation_channel_names": target_eval_names,
            "target_union_coverage_count": len(target_names & (a_names | set(source_b["fit_valid_channels"]))),
            "maximum_pairwise_relative_dt_difference": relative_dt,
            "candidate_b_selection_rule": (
                "maximize additional target fit-valid IDs beyond source A, then maximize the "
                "three-way fixed intersection, then smallest numeric source subject ID"
            ),
            "candidate_b_audit": candidates_audit,
            "identity_shuffles": {
                "source_a": _identity_shuffle(
                    sorted(a_names), target_id, source_a_id, IDENTITY_SHUFFLE_SEED
                ),
                "source_b": _identity_shuffle(
                    sorted(source_b["fit_valid_channels"]), target_id,
                    str(source_b["sample_id"]), IDENTITY_SHUFFLE_SEED,
                ),
            },
            "selection_operators": {
                "target": [
                    {"native_channel": name, "union_column": union_names.index(name), "label": name}
                    for name in target_eval_names
                ],
                "source_a": [
                    {"native_channel": name, "union_column": union_names.index(name), "label": name}
                    for name in sorted(a_names)
                ],
                "source_b": [
                    {
                        "native_channel": name,
                        "union_column": union_names.index(name),
                        "label": name,
                    }
                    for name in sorted(source_b["fit_valid_channels"])
                ],
            },
        }
        if not intersection_names or len(intersection_names) < COMPONENTS:
            raise ValueError(f"Target {target_id} does not support rank-{COMPONENTS} intersection")
        if set(target["calibration_valid_channels"]) != target_names:
            raise ValueError(f"Target {target_id} calibration channel set differs from fit")
        if set(target["test_valid_channels"]) != target_names:
            raise ValueError(f"Target {target_id} test channel set differs from fit")
        for record in (target, source_a, source_b):
            if record["calcium_mask"]["present"]:
                raise ValueError(
                    f"C0v3 v1 uses static ID selection only; sample {record['sample_id']} has a frame mask"
                )
        chosen.append(pair)
    chosen.sort(key=lambda item: int(item["target_subject"]))
    if [item["target_sample_id"] for item in chosen] != ["2", "3", "4", "5", "6", "7", "8"]:
        raise ValueError("C0v3 pair feasibility changed from the prefit targets 2–8")
    return chosen, excluded




def _width_plan(
    pair: dict[str, Any],
    records: dict[str, dict[str, Any]],
    width: int,
) -> dict[str, Any]:
    target = records[pair["target_sample_id"]]
    source_a = records[pair["source_a_sample_id"]]
    source_b = records[pair["source_b_sample_id"]]
    block_frames = 2 * width
    a_fit_blocks = _frame_blocks([[0, int(source_a["split"]["fit"][1])]], block_frames)
    b_fit_blocks = _frame_blocks([[0, int(source_b["split"]["fit"][1])]], block_frames)
    target_fit_blocks_a = len(a_fit_blocks)
    target_fit_blocks_b = len(b_fit_blocks)
    q0 = min(target_fit_blocks_a, target_fit_blocks_b)
    q0 -= q0 % 2
    if q0 < 2:
        raise ValueError(f"No even source-only fit budget for target {pair['target_sample_id']} width {width}")
    cal_start, cal_stop = map(int, target["split"]["calibration"])
    cal_blocks = _frame_blocks([[cal_start, cal_stop]], block_frames)
    qcal = min(len(a_fit_blocks), len(b_fit_blocks), 3 * len(cal_blocks))
    qcal -= qcal % 3
    if qcal < 3:
        raise ValueError(f"No three-way calibrated fit budget for target {pair['target_sample_id']} width {width}")
    test_start, test_stop = map(int, target["split"]["test"])
    test_folds = []
    for fold in _fold_ranges(test_stop - test_start):
        start = test_start + int(fold["start_frame"])
        stop = test_start + int(fold["stop_frame"])
        window_count = stop - start - width + 1
        if window_count <= 0:
            raise ValueError(f"Target {pair['target_sample_id']} test fold shorter than width {width}")
        test_folds.append({
            "fold": int(fold["fold"]),
            "frame_range": [start, stop],
            "window_count": window_count,
        })
    source_a_single = _select_blocks(a_fit_blocks, q0)
    source_b_single = _select_blocks(b_fit_blocks, q0)
    source_a_pool = _select_blocks(a_fit_blocks, q0 // 2)
    source_b_pool = _select_blocks(b_fit_blocks, q0 // 2)
    cal_a_single = _select_blocks(a_fit_blocks, qcal)
    cal_b_single = _select_blocks(b_fit_blocks, qcal)
    cal_a_pool = _select_blocks(a_fit_blocks, qcal // 3)
    cal_b_pool = _select_blocks(b_fit_blocks, qcal // 3)
    cal_target_pool = _select_blocks(cal_blocks, qcal // 3)
    return {
        "target_sample_id": pair["target_sample_id"],
        "target_subject": pair["target_subject"],
        "source_a_sample_id": pair["source_a_sample_id"],
        "source_b_sample_id": pair["source_b_sample_id"],
        "width_frames": width,
        "block_frames": block_frames,
        "windows_per_block": width + 1,
        "union_channel_count": len(pair["union_channel_names"]),
        "target_evaluation_channel_count": len(pair["target_evaluation_channel_names"]),
        "target_calibration_frame_range": [cal_start, cal_stop],
        "target_test_frame_range": [test_start, test_stop],
        "fixed_intersection_channel_count": len(pair["fixed_intersection_channel_names"]),
        "fit_blocks_available": {"source_a": len(a_fit_blocks), "source_b": len(b_fit_blocks)},
        "target_calibration_blocks_available": len(cal_blocks),
        "no_target_fit": {
            "block_count_per_single_or_pool_fit": q0,
            "blocks_per_source_in_pool": q0 // 2,
            "window_count_per_fit": q0 * (width + 1),
            "source_a_single_blocks": source_a_single,
            "source_b_single_blocks": source_b_single,
            "source_a_pool_blocks": source_a_pool,
            "source_b_pool_blocks": source_b_pool,
        },
        "finite_calibration": {
            "block_count_per_fit": qcal,
            "block_count_per_source_or_target_in_adapted_pool": qcal // 3,
            "window_count_per_fit": qcal * (width + 1),
            "source_a_single_blocks": cal_a_single,
            "source_b_single_blocks": cal_b_single,
            "source_a_pool_blocks": cal_a_pool,
            "source_b_pool_blocks": cal_b_pool,
            "target_calibration_pool_blocks": cal_target_pool,
        },
        "test_folds": test_folds,
        "budget_matched_schedule": {
            "no_target_single_source_a": [
                _budget_channels(pair["source_a_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(q0)
            ],
            "no_target_single_source_b": [
                _budget_channels(pair["source_b_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(q0)
            ],
            "no_target_pool_source_a": [
                _budget_channels(pair["source_a_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(q0 // 2)
            ],
            "no_target_pool_source_b": [
                _budget_channels(pair["source_b_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(q0 // 2)
            ],
            "calibration_source_a_single": [
                _budget_channels(pair["source_a_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(qcal)
            ],
            "calibration_source_b_single": [
                _budget_channels(pair["source_b_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(qcal)
            ],
            "calibration_pool_source_a": [
                _budget_channels(pair["source_a_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(qcal // 3)
            ],
            "calibration_pool_source_b": [
                _budget_channels(pair["source_b_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(qcal // 3)
            ],
            "calibration_pool_target": [
                _budget_channels(pair["target_native_channel_names"], len(pair["fixed_intersection_channel_names"]), index)
                for index in range(qcal // 3)
            ],
        },
    }


def _build_protocol() -> dict[str, Any]:
    prior = _verify_prior_sequence()
    c0v2 = _verify_c0v2_2()
    records = _records_by_sample(prior["c0_report"])
    manifest = prior["v21_manifest"]
    pairs, excluded = _choose_target_pairs(manifest, records)
    input_ids = sorted(
        {pair[key] for pair in pairs for key in ("target_sample_id", "source_a_sample_id", "source_b_sample_id")},
        key=int,
    )
    for sample_id in input_ids:
        _validate_record_files(records[sample_id])
    tderica_root, tderica_hashes, tderica_version = _tderica_state(prior["v21b_report"])
    width_plans = [
        _width_plan(pair, records, width)
        for pair in pairs
        for width in WIDTHS
    ]
    no_target_fit_count = len(pairs) * len(WIDTHS) * len(OBSERVATION_MODES) * len(IDENTITY_MODES) * len(MODEL_MODES) * len(SEEDS)
    calibration_fit_count = len(pairs) * len(WIDTHS) * len(OBSERVATION_MODES) * 3 * len(SEEDS)
    return {
        "schema": "magi_c0v3_masked_union_protocol_v1",
        "status": "frozen_for_fit",
        "frozen_at_utc": _now(),
        "c0v3_prefit_frozen_before_any_fit_or_calibration": True,
        "previous_bases_reused": False,
        "user_question": (
            "Do fixed canonical neuron-ID observation operators over a union coordinate frame, "
            "with explicit missing-channel masks, improve transfer beyond a fixed intersection "
            "and beyond one-source transfer under controlled identity and observation budgets?"
        ),
        "estimands": {
            "no_target_fit": (
                "Source-only rank-14 bases trained from source fit prefixes; target calibration "
                "values are never loaded; target test is used only for the common-space held-out score."
            ),
            "finite_target_calibration": (
                "Source single bases use source fit prefixes; calibration R selects the stronger "
                "single source. The adapted pooled basis uses equal block counts from source A, "
                "source B, and target calibration; target test is score-only. This regime is reported "
                "separately and is not pooled with no-target-fit transfer."
            ),
            "learnable_observation_operator": "deferred; no learnable H_a is fit in C0v3",
        },
        "parameters": {
            "components": COMPONENTS,
            "widths_frames": list(WIDTHS),
            "fold_count": FOLDS,
            "seeds": list(SEEDS),
            "lambda": 0.001,
            "max_iter": 2000,
            "tolerance": 1e-6,
            "whiten": False,
            "optimizer": "L-BFGS-B",
            "objective": "0.5*sum(O*(X-WM)^2) + lambda*sum(logcosh(M))",
            "observation_mask": "explicit binary matrix in delay-feature coordinates; unobserved storage values are zero but excluded from the reconstruction term",
            "relative_singular_value_tolerance": 1e-10,
            "maximum_gram_condition_number": 1e8,
            "maximum_normal_equation_relative_residual": 1e-8,
            "maximum_pairwise_relative_dt_difference": MAXIMUM_RELATIVE_DT,
            "identity_shuffle_seed": IDENTITY_SHUFFLE_SEED,
            "observation_modes": list(OBSERVATION_MODES),
            "identity_modes_no_target_fit": list(IDENTITY_MODES),
            "model_modes_no_target_fit": list(MODEL_MODES),
            "calibration_models": ["single_source_A", "single_source_B", "pooled_source_A_plus_B_plus_target_calibration"],
            "fit_attempt_count_expected": no_target_fit_count + calibration_fit_count,
            "no_target_fit_attempt_count_expected": no_target_fit_count,
            "finite_calibration_fit_attempt_count_expected": calibration_fit_count,
            "test_score_count_expected": (no_target_fit_count + calibration_fit_count) * FOLDS,
            "calibration_selection_score_count_expected": (
                len(pairs) * len(WIDTHS) * len(OBSERVATION_MODES) * 2 * len(SEEDS)
            ),
            "calibration_source_selection_count_expected": (
                len(pairs) * len(WIDTHS) * len(OBSERVATION_MODES)
            ),
            "no_target_fit_calibration_values_loaded": False,
            "target_test_used_for_fit_or_selection": False,
            "previous_basis_reuse": False,
        },
        "design": {
            "coordinate_rule": "sorted canonical neuron IDs in U=T∪S_A∪S_B; each animal uses a fixed one-hot H_a into U",
            "target_evaluation_rule": "E_t is the target fit-valid canonical ID set, fixed before evaluation; all models use the same E_t, same test folds, same raw projection-retention denominator",
            "fixed_intersection_rule": "I=T∩S_A∩S_B; each source observes I",
            "masked_union_rule": "Each source observes its full native fit-valid ID set in the shared U; absent IDs have O=0, never interpreted as measured zeros",
            "matched_budget_rule": "Each 2×width block observes exactly |I| source IDs; cyclic schedule balances per-ID counts to within one over the selected blocks",
            "identity_control_rule": "A deterministic non-identity cyclic permutation maps each source's true ID to a false union label; per-animal observed cardinality is unchanged; target labels remain correct",
            "pooling_rule": "Single models use q blocks; source-only pool uses q/2 blocks from A and B; calibrated pool uses qcal/3 blocks from A, B, and target calibration; total TDE-window count is matched within each regime",
            "target_test_folds": "Five chronological equal-frame folds within the C0 test split; each fold is delay-embedded independently; no fold/split-boundary window is included",
            "source_fit_boundary": "Only source fit prefixes are eligible for source basis fitting",
            "target_calibration_boundary": "Target calibration is used only for calibration-based source selection and the explicitly separate calibrated pooled fit",
            "target_test_boundary": "Target test values are never used for fit, source choice, width/seed/channel selection, or protocol revision",
            "target_pairs": pairs,
            "excluded_targets": excluded,
            "width_plans": width_plans,
        },
        "input_provenance": [_sample_provenance(records[sample_id]) for sample_id in input_ids],
        "prior_artifact_hashes": {
            **prior["hashes"],
            "c0v2_2_protocol_sha256": c0v2["protocol_sha256"],
            "c0v2_2_report_sha256": c0v2["report_sha256"],
        },
        "prior_artifacts": {
            "c0_report_path": str(C0_REPORT.resolve()),
            "c0v2_1_source_manifest_path": str((C0_DIR / "c0v2_1_source_manifest.json").resolve()),
            "c0v2_1b_report_path": str(V21B_REPORT.resolve()),
            "c0v2_2_protocol_path": str(V22_PROTOCOL.resolve()),
            "c0v2_2_report_path": str(V22_REPORT.resolve()),
        },
        "runner_script_path": str(Path(__file__).resolve()),
        "runner_script_sha256": _sha256(Path(__file__)),
        "shared_c0v2_1_runner_path": str((ROOT / "tools" / "audit_c0v2_1_single_source.py").resolve()),
        "shared_c0v2_1_runner_sha256": _sha256(ROOT / "tools" / "audit_c0v2_1_single_source.py"),
        "window_planning_helper_path": str((ROOT / "tools" / "audit_c0v2_1b_generalization.py").resolve()),
        "window_planning_helper_sha256": _sha256(ROOT / "tools" / "audit_c0v2_1b_generalization.py"),
        "c0v2_2_runner_path": str((ROOT / "tools" / "audit_c0v2_2_pooling.py").resolve()),
        "c0v2_2_runner_sha256": _sha256(ROOT / "tools" / "audit_c0v2_2_pooling.py"),
        "tderica_package_version": tderica_version,
        "tderica_source_path": str(tderica_root),
        "tderica_source_files_sha256": tderica_hashes,
        "software_versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }


def _load_segment_values(
    record: dict[str, Any], channel_names: list[str], frame_range: list[int]
) -> np.ndarray:
    start, stop = map(int, frame_range)
    if start < 0 or stop <= start or stop > int(record["frame_count"]):
        raise ValueError(f"Invalid frame range for sample {record['sample_id']}: {frame_range}")
    ordered_names = record["channel_ids"]["ordered_names"]
    index_by_name = {name: index for index, name in enumerate(ordered_names)}
    try:
        indices = np.asarray([index_by_name[name] for name in channel_names], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"Sample {record['sample_id']} lacks a frozen channel ID") from error
    calcium = np.load(
        _resolve_record_path(record, "calcium"), mmap_mode="r", allow_pickle=False
    )
    if list(calcium.shape) != record["calcium"]["shape"]:
        raise ValueError(f"Sample {record['sample_id']} calcium shape differs from C0 metadata")
    values = calcium[indices, start:stop]
    if record["calcium_mask"]["present"]:
        mask = np.load(
            _resolve_record_path(record, "calcium_mask"), mmap_mode="r", allow_pickle=False
        )
        if mask.shape != calcium.shape or not np.asarray(mask[indices, start:stop], dtype=bool).all():
            raise ValueError(f"Sample {record['sample_id']} has an unsupported missing frame mask")
    if not np.isfinite(values).all():
        raise ValueError(f"Sample {record['sample_id']} has non-finite values in a frozen range")
    return np.ascontiguousarray(values.T, dtype=np.float64)


def _embed_frames(values: np.ndarray, width: int, delayembed_batch: Any) -> np.ndarray:
    if values.ndim != 2 or not np.isfinite(values).all() or values.shape[0] < width:
        raise ValueError("Frame values must be finite and at least one embedding width long")
    batch = np.ascontiguousarray(values[:, :, None], dtype=np.float64)
    embedded = delayembed_batch(batch, width, n_jobs=1)[:, :, :, 0]
    if embedded.ndim != 3 or not np.isfinite(embedded).all():
        raise ValueError("TDE returned invalid embedded values")
    return np.ascontiguousarray(embedded, dtype=np.float64)


def _embed_masked_blocks(
    values: np.ndarray,
    native_names: list[str],
    union_names: list[str],
    intersection_names: list[str],
    blocks: list[dict[str, int]],
    width: int,
    observation_mode: str,
    true_to_label: dict[str, str],
    segment_origin: int,
    delayembed_batch: Any,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    if observation_mode not in OBSERVATION_MODES:
        raise ValueError(f"Unknown observation mode: {observation_mode}")
    if values.ndim != 2 or values.shape[1] != len(native_names):
        raise ValueError("Native frame values and ID list do not align")
    if set(true_to_label) != set(native_names) or len(set(true_to_label.values())) != len(native_names):
        raise ValueError("Fixed observation map must be one-to-one over native IDs")
    native_index = {name: index for index, name in enumerate(native_names)}
    label_to_true = {label: name for name, label in true_to_label.items()}
    all_labels = sorted(true_to_label.values())
    embedded_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    block_metadata: list[dict[str, Any]] = []
    for block_index, block in enumerate(blocks):
        relative_start = int(block["start_frame"]) - segment_origin
        relative_stop = int(block["stop_frame"]) - segment_origin
        if relative_start < 0 or relative_stop > values.shape[0] or relative_stop <= relative_start:
            raise ValueError("Frozen block is outside the loaded data segment")
        if observation_mode == "fixed_intersection":
            selected_labels = list(intersection_names)
        elif observation_mode == "masked_union":
            selected_labels = all_labels
        else:
            selected_labels = _budget_channels(
                all_labels, len(intersection_names), block_index
            )
        if not set(selected_labels) <= set(label_to_true):
            raise ValueError("Selected observed labels are not present under this animal's H_a")
        selected_true = [label_to_true[label] for label in selected_labels]
        native_columns = [native_index[name] for name in selected_true]
        raw = values[relative_start:relative_stop, native_columns]
        embedded_native = _embed_frames(raw, width, delayembed_batch)
        operator = _selection_matrix(
            selected_true,
            union_names,
            {true_name: label for true_name, label in zip(selected_true, selected_labels)},
        )
        embedded_union = embedded_native @ operator.T
        observed_channels = operator.sum(axis=1) > 0
        observed = np.broadcast_to(
            observed_channels[None, None, :], embedded_union.shape
        ).copy()
        if embedded_union.shape[0] != width + 1:
            raise ValueError("Each 2×width raw-frame block must yield width+1 delay windows")
        embedded_parts.append(embedded_union.reshape(embedded_union.shape[0], -1))
        mask_parts.append(observed.reshape(observed.shape[0], -1))
        block_metadata.append({
            "block_index": block_index,
            "frame_range": [int(block["start_frame"]), int(block["stop_frame"])],
            "selected_label_names": selected_labels,
            "observed_channel_count": len(selected_labels),
            "window_count": int(embedded_union.shape[0]),
            "observed_scalar_count": int(observed.sum()),
        })
    if not embedded_parts:
        raise ValueError("Masked RICA requires at least one training block")
    x = np.concatenate(embedded_parts, axis=0)
    observed = np.concatenate(mask_parts, axis=0)
    if x.shape != observed.shape or not np.isfinite(x).all():
        raise ValueError("Masked RICA matrix and observation mask are invalid")
    return x, observed, block_metadata


def _masked_rica_objective(
    params: np.ndarray,
    x: np.ndarray,
    observed: np.ndarray,
    n_samples: int,
    n_features: int,
    n_components: int,
    lambda_: float,
    rica_module: Any,
) -> tuple[float, np.ndarray]:
    if x.shape != observed.shape or x.shape != (n_samples, n_features):
        raise ValueError("RICA values and explicit observation mask must align")
    w = params[: n_samples * n_components].reshape(n_samples, n_components)
    m = params[n_samples * n_components :].reshape(n_components, n_features)
    residual = (x - w @ m) * observed
    reconstruction_loss = 0.5 * np.sum(residual * residual)
    penalty = lambda_ * np.sum(rica_module._contrast_super_gaussian(m))
    gradient_w = -(residual @ m.T)
    gradient_m = -(w.T @ residual) + lambda_ * rica_module._contrast_super_gaussian_deriv(m)
    return float(reconstruction_loss + penalty), np.concatenate((gradient_w.ravel(), gradient_m.ravel()))


def _capture_masked_rica_fit(
    x: np.ndarray,
    observed: np.ndarray,
    *,
    components: int,
    seed: int,
    lambda_: float,
    max_iter: int,
    tolerance: float,
    rica_module: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from scipy.optimize import minimize

    if x.ndim != 2 or x.shape != observed.shape or not np.isfinite(x).all():
        raise ValueError("Masked RICA input must be finite, 2-D, and mask-aligned")
    if x.shape[0] < components or x.shape[1] < components:
        raise ValueError("C0v3 must retain exactly rank 14; silently reducing rank is forbidden")
    n_samples, n_features = x.shape
    rng = np.random.default_rng(seed)
    initial_m = rng.standard_normal((components, n_features)) * 0.01
    initial_w = rng.standard_normal((n_samples, components)) * 0.01
    initial = np.concatenate((initial_w.ravel(), initial_m.ravel()))
    result = minimize(
        _masked_rica_objective,
        initial,
        args=(x, observed, n_samples, n_features, components, lambda_, rica_module),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": tolerance, "gtol": tolerance},
    )
    weights = result.x[: n_samples * components].reshape(n_samples, components)
    coefficients = result.x[n_samples * components :].reshape(components, n_features)
    diagnostics = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(getattr(result, "nfev", 0)),
        "objective": float(result.fun) if np.isfinite(result.fun) else None,
        "gradient_inf_norm": (
            float(np.max(np.abs(result.jac)))
            if result.jac is not None and np.isfinite(result.jac).all()
            else None
        ),
    }
    return coefficients, weights, diagnostics


def _rank_diagnostics(coefficients: np.ndarray, tolerance: float) -> dict[str, Any]:
    flat = coefficients.reshape(coefficients.shape[0], -1)
    singular = np.linalg.svd(flat, compute_uv=False)
    relative = singular / singular[0] if singular.size and singular[0] > 0 else np.zeros_like(singular)
    rank = int(np.count_nonzero(relative > tolerance))
    condition_value = float(np.linalg.cond(flat @ flat.T))
    condition = condition_value if np.isfinite(condition_value) else None
    return {
        "component_count": int(coefficients.shape[0]),
        "feature_count": int(flat.shape[1]),
        "component_rank": rank,
        "relative_singular_values": [float(value) for value in relative],
        "gram_condition_number": condition,
    }


def _fit_diagnostics(
    coefficients: np.ndarray,
    optimizer: dict[str, Any],
    union_names: list[str],
    target_names: list[str],
    observed: np.ndarray,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    full = _rank_diagnostics(coefficients, float(parameters["relative_singular_value_tolerance"]))
    target_indices = [union_names.index(name) for name in target_names]
    target_coefficients = coefficients.reshape(
        coefficients.shape[0], coefficients.shape[1], len(union_names)
    )[:, :, target_indices]
    target = _rank_diagnostics(
        target_coefficients, float(parameters["relative_singular_value_tolerance"])
    )
    gates = {
        "optimizer_success": bool(optimizer["success"]),
        "full_union_rank_14": full["component_rank"] == COMPONENTS,
        "target_evaluation_rank_14": target["component_rank"] == COMPONENTS,
        "full_union_gram_condition": (
            full["gram_condition_number"] is not None
            and full["gram_condition_number"] <= parameters["maximum_gram_condition_number"]
        ),
        "target_evaluation_gram_condition": (
            target["gram_condition_number"] is not None
            and target["gram_condition_number"] <= parameters["maximum_gram_condition_number"]
        ),
        "observation_mask_nonempty": bool(np.any(observed)),
        "exact_component_count": coefficients.shape[0] == COMPONENTS,
    }
    return {
        "full_union": full,
        "target_evaluation_restriction": target,
        "observed_scalar_count": int(observed.sum()),
        "observed_feature_count_per_window_min": int(observed.sum(axis=1).min()),
        "observed_feature_count_per_window_max": int(observed.sum(axis=1).max()),
        "numeric_gates": gates,
        "numeric_gates_pass": all(gates.values()),
    }


def _load_basis(path: Path, expected_sha256: str) -> np.ndarray:
    if _sha256(path) != expected_sha256:
        raise ValueError(f"Stored basis digest mismatch: {path}")
    with np.load(path, allow_pickle=False) as payload:
        coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
    if coefficients.ndim != 3 or not np.isfinite(coefficients).all():
        raise ValueError(f"Stored basis has invalid shape or values: {path}")
    return coefficients


def _fit_one(
    audit: dict[str, Any],
    pair: dict[str, Any],
    plan: dict[str, Any],
    basis_dir: Path,
    regime: str,
    observation_mode: str,
    identity_mode: str,
    model_mode: str,
    seed: int,
    samples: list[dict[str, Any]],
    parameters: dict[str, Any],
    rica_module: Any,
    flush: bool,
) -> dict[str, Any]:
    union_names = pair["union_channel_names"]
    target_names = pair["target_evaluation_channel_names"]
    intersection_names = pair["fixed_intersection_channel_names"]
    embedded_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    block_metadata: list[dict[str, Any]] = []
    expected_windows = int(
        plan["no_target_fit"]["window_count_per_fit"]
        if regime == "no_target_fit"
        else plan["finite_calibration"]["window_count_per_fit"]
    )
    for sample in samples:
        x_part, mask_part, metadata = _embed_masked_blocks(
            sample["values"],
            sample["native_names"],
            union_names,
            intersection_names,
            sample["blocks"],
            int(plan["width_frames"]),
            observation_mode,
            sample["true_to_label"],
            int(sample["segment_origin"]),
            sample["delayembed_batch"],
        )
        embedded_parts.append(x_part)
        mask_parts.append(mask_part)
        block_metadata.append({
            "animal": sample["animal_label"],
            "block_count": len(metadata),
            "window_count": sum(int(entry["window_count"]) for entry in metadata),
            "observed_channel_counts": sorted({
                int(entry["observed_channel_count"]) for entry in metadata
            }),
            "observed_scalar_count": sum(
                int(entry["observed_scalar_count"]) for entry in metadata
            ),
        })
    x = np.concatenate(embedded_parts, axis=0)
    observed = np.concatenate(mask_parts, axis=0)
    if x.shape[0] != expected_windows:
        raise ValueError(
            f"Training window budget mismatch for {pair['target_sample_id']} width {plan['width_frames']}: "
            f"{x.shape[0]} != {expected_windows}"
        )
    fit_id = (
        f"t{pair['target_sample_id']}_w{plan['width_frames']}_{regime}_"
        f"{observation_mode}_{identity_mode}_{model_mode}_s{seed}"
    )
    basis_path = basis_dir / f"{fit_id}.npz"
    if basis_path.exists():
        raise FileExistsError(f"Fit output already exists; refusing retry: {basis_path}")
    attempt = {
        "fit_id": fit_id,
        "attempt_index": len(audit["fit_attempts"]),
        "regime": regime,
        "target_sample_id": pair["target_sample_id"],
        "source_sample_ids": [sample["sample_id"] for sample in samples],
        "width_frames": int(plan["width_frames"]),
        "observation_mode": observation_mode,
        "identity_mode": identity_mode,
        "model_mode": model_mode,
        "seed": int(seed),
        "union_channel_count": len(union_names),
        "target_evaluation_channel_count": len(target_names),
        "training_window_count": int(x.shape[0]),
        "full_feature_count": int(x.shape[1]),
        "observed_scalar_count": int(observed.sum()),
        "block_observation_metadata": block_metadata,
        "basis_path": str(basis_path),
        "status": "started",
    }
    audit["fit_attempts"].append(attempt)
    try:
        coefficients_flat, _weights, optimizer = _capture_masked_rica_fit(
            x,
            observed,
            components=int(parameters["components"]),
            seed=int(seed),
            lambda_=float(parameters["lambda"]),
            max_iter=int(parameters["max_iter"]),
            tolerance=float(parameters["tolerance"]),
            rica_module=rica_module,
        )
        coefficients = coefficients_flat.reshape(
            int(parameters["components"]), int(plan["width_frames"]), len(union_names)
        )
        basis_sha = _save_basis(
            basis_path,
            coefficients,
            union_names,
            int(plan["width_frames"]),
        )
        diagnostics = _fit_diagnostics(
            coefficients,
            optimizer,
            union_names,
            target_names,
            observed,
            parameters,
        )
        attempt.update({
            "status": "fit_completed",
            "basis_sha256": basis_sha,
            "optimizer": optimizer,
            "diagnostics": diagnostics,
            "numeric_gates_pass": bool(diagnostics["numeric_gates_pass"]),
            "downstream_eligible": bool(diagnostics["numeric_gates_pass"]),
        })
    except Exception as error:
        attempt.update({
            "status": "fit_failed",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "numeric_gates_pass": False,
            "downstream_eligible": False,
        })
    if flush:
        _atomic_json(Path(audit["report_path"]), audit)
    return attempt


def _score_one(
    audit: dict[str, Any],
    attempt: dict[str, Any],
    pair: dict[str, Any],
    embedded: np.ndarray,
    project: Any,
    evaluation_split: str,
    fold: int | None,
    coefficients: np.ndarray | None = None,
) -> dict[str, Any]:
    row = {
        "fit_id": attempt["fit_id"],
        "regime": attempt["regime"],
        "target_sample_id": attempt["target_sample_id"],
        "width_frames": attempt["width_frames"],
        "observation_mode": attempt["observation_mode"],
        "identity_mode": attempt["identity_mode"],
        "model_mode": attempt["model_mode"],
        "seed": attempt["seed"],
        "evaluation_split": evaluation_split,
        "fold": fold,
        "target_evaluation_channel_names": pair["target_evaluation_channel_names"],
        "target_evaluation_channel_count": len(pair["target_evaluation_channel_names"]),
        "evaluation_feature_count_per_window": int(
            embedded.shape[1] * embedded.shape[2]
        ),
        "window_count": int(embedded.shape[0]),
    }
    if not attempt.get("downstream_eligible", False):
        row.update({"status": "fit_not_eligible", "metrics": None})
        audit["score_results"].append(row)
        return row
    try:
        if coefficients is None:
            coefficients = _load_basis(
                Path(attempt["basis_path"]), attempt["basis_sha256"]
            )
        union_names = pair["union_channel_names"]
        target_indices = [union_names.index(name) for name in pair["target_evaluation_channel_names"]]
        target_coefficients = coefficients[:, :, target_indices]
        metrics = _projection_metrics(
            embedded,
            target_coefficients,
            project,
            rtol=PROJECTION_RTOL,
            atol=PROJECTION_ATOL,
        )
        pass_residual = (
            metrics["normal_equation_relative_residual"] is not None
            and metrics["normal_equation_relative_residual"]
            <= 1e-8
        )
        if not metrics["tderica_project_matches_direct_lstsq"] or not pass_residual:
            row.update({"status": "projection_gate_failed", "metrics": metrics})
        else:
            row.update({"status": "scored", "metrics": metrics})
    except Exception as error:
        row.update({
            "status": "projection_failed",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "metrics": None,
        })
    audit["score_results"].append(row)
    return row


def _metric_value(row: dict[str, Any] | None) -> float | None:
    if row is None or row.get("status") != "scored":
        return None
    value = row["metrics"].get("projection_energy_retention_fraction")
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def _comparison_rows(audit: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in audit["score_results"]:
        if row["evaluation_split"] != "test":
            continue
        key = (
            row["regime"], row["target_sample_id"], row["width_frames"],
            row["observation_mode"], row["identity_mode"], row["seed"], row["fold"],
        )
        grouped.setdefault(key, {})[row["model_mode"]] = row
    comparisons: list[dict[str, Any]] = []
    for key, models in sorted(grouped.items(), key=lambda item: str(item[0])):
        regime, target_id, width, observation_mode, identity_mode, seed, fold = key
        value_a = _metric_value(models.get("single_source_A"))
        value_b = _metric_value(models.get("single_source_B"))
        pool_key = (
            "pooled_source_A_plus_B" if regime == "no_target_fit"
            else "pooled_source_A_plus_B_plus_target_calibration"
        )
        value_pool = _metric_value(models.get(pool_key))
        row = {
            "regime": regime,
            "target_sample_id": target_id,
            "width_frames": width,
            "observation_mode": observation_mode,
            "identity_mode": identity_mode,
            "seed": seed,
            "fold": fold,
            "R_A": value_a,
            "R_B": value_b,
            "R_pool": value_pool,
            "R_source_average": (
                0.5 * (value_a + value_b)
                if value_a is not None and value_b is not None else None
            ),
            "pool_minus_source_average": (
                value_pool - 0.5 * (value_a + value_b)
                if value_pool is not None and value_a is not None and value_b is not None
                else None
            ),
            "pool_minus_A": value_pool - value_a if value_pool is not None and value_a is not None else None,
            "pool_minus_B": value_pool - value_b if value_pool is not None and value_b is not None else None,
            "best_single_test_oracle": max(value_a, value_b) if value_a is not None and value_b is not None else None,
        }
        comparisons.append(row)
    return comparisons

def _factorial_contrasts(
    audit: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_observation: dict[tuple[Any, ...], dict[str, float | None]] = {}
    by_identity: dict[tuple[Any, ...], dict[str, float | None]] = {}
    for row in audit["score_results"]:
        if row["evaluation_split"] != "test":
            continue
        value = _metric_value(row)
        observation_key = (
            row["regime"], row["target_sample_id"], row["width_frames"],
            row["identity_mode"], row["model_mode"], row["seed"], row["fold"],
        )
        by_observation.setdefault(observation_key, {})[row["observation_mode"]] = value
        identity_key = (
            row["regime"], row["target_sample_id"], row["width_frames"],
            row["observation_mode"], row["model_mode"], row["seed"], row["fold"],
        )
        by_identity.setdefault(identity_key, {})[row["identity_mode"]] = value
    observation_rows = []
    for key, values in sorted(by_observation.items(), key=lambda item: str(item[0])):
        regime, target_id, width, identity, model, seed, fold = key
        fixed = values.get("fixed_intersection")
        union = values.get("masked_union")
        budget = values.get("matched_budget_union")
        observation_rows.append({
            "regime": regime,
            "target_sample_id": target_id,
            "width_frames": width,
            "identity_mode": identity,
            "model_mode": model,
            "seed": seed,
            "fold": fold,
            "R_fixed_intersection": fixed,
            "R_masked_union": union,
            "R_matched_budget_union": budget,
            "masked_union_minus_fixed_intersection": (
                union - fixed if union is not None and fixed is not None else None
            ),
            "matched_budget_minus_fixed_intersection": (
                budget - fixed if budget is not None and fixed is not None else None
            ),
            "masked_union_minus_matched_budget": (
                union - budget if union is not None and budget is not None else None
            ),
        })
    identity_rows = []
    for key, values in sorted(by_identity.items(), key=lambda item: str(item[0])):
        regime, target_id, width, observation_mode, model, seed, fold = key
        if regime != "no_target_fit":
            continue
        correct = values.get("correct")
        shuffled = values.get("shuffled")
        identity_rows.append({
            "regime": regime,
            "target_sample_id": target_id,
            "width_frames": width,
            "observation_mode": observation_mode,
            "model_mode": model,
            "seed": seed,
            "fold": fold,
            "R_correct_identity": correct,
            "R_shuffled_identity": shuffled,
            "correct_minus_shuffled": (
                correct - shuffled if correct is not None and shuffled is not None else None
            ),
        })
    return observation_rows, identity_rows


def _calibration_selection(audit: dict[str, Any], pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pair_by_target = {pair["target_sample_id"]: pair for pair in pairs}
    group: dict[tuple[Any, ...], dict[str, list[float | None]]] = {}
    for row in audit["score_results"]:
        if row["evaluation_split"] != "calibration_for_source_selection":
            continue
        key = (row["target_sample_id"], row["width_frames"], row["observation_mode"])
        group.setdefault(key, {}).setdefault(row["model_mode"], []).append(_metric_value(row))
    selections = []
    for key, models in sorted(group.items(), key=lambda item: str(item[0])):
        target_id, width, observation_mode = key
        vals_a = models.get("single_source_A", [])
        vals_b = models.get("single_source_B", [])
        mean_a = (
            _mean(vals_a)
            if len(vals_a) == len(SEEDS) and all(value is not None for value in vals_a)
            else None
        )
        mean_b = (
            _mean(vals_b)
            if len(vals_b) == len(SEEDS) and all(value is not None for value in vals_b)
            else None
        )
        selected = None
        if mean_a is not None and mean_b is not None:
            selected = "single_source_A" if mean_a >= mean_b else "single_source_B"
        pair = pair_by_target[target_id]
        selections.append({
            "target_sample_id": target_id,
            "width_frames": width,
            "observation_mode": observation_mode,
            "calibration_R_A_mean_over_seeds": mean_a,
            "calibration_R_B_mean_over_seeds": mean_b,
            "selected_source": selected,
            "selection_rule": "larger mean calibration R across all five frozen seeds; ties select A; incomplete sources do not yield a selection",
            "calibration_values_used_for_source_selection": True,
            "target_test_values_used_for_selection": False,
            "target_evaluation_channel_count": len(pair["target_evaluation_channel_names"]),
        })
    return selections


def _calibrated_best_single_rows(
    comparisons: list[dict[str, Any]], selections: list[dict[str, Any]], audit: dict[str, Any]
) -> list[dict[str, Any]]:
    selected_by_key = {
        (row["target_sample_id"], row["width_frames"], row["observation_mode"]): row["selected_source"]
        for row in selections
    }
    scores = {
        (
            row["target_sample_id"], row["width_frames"], row["observation_mode"],
            row["seed"], row["fold"], row["model_mode"],
        ): _metric_value(row)
        for row in audit["score_results"]
        if row["evaluation_split"] == "test" and row["regime"] == "finite_calibration"
    }
    results = []
    for comparison in comparisons:
        if comparison["regime"] != "finite_calibration":
            continue
        key = (
            comparison["target_sample_id"], comparison["width_frames"], comparison["observation_mode"]
        )
        selected_model = selected_by_key.get(key)
        best_value = scores.get((
            comparison["target_sample_id"], comparison["width_frames"],
            comparison["observation_mode"], comparison["seed"], comparison["fold"], selected_model,
        )) if selected_model else None
        pool = comparison["R_pool"]
        results.append({
            **comparison,
            "calibration_selected_single_source": selected_model,
            "R_calibration_selected_single_source": best_value,
            "pool_minus_calibration_selected_single": (
                pool - best_value if pool is not None and best_value is not None else None
            ),
            "target_test_values_used_for_selection": False,
        })
    return results


def _aggregate_summary(rows: list[dict[str, Any]], value_key: str) -> dict[str, Any]:
    by_target: dict[str, list[float | None]] = {}
    for row in rows:
        by_target.setdefault(str(row["target_sample_id"]), []).append(row.get(value_key))
    target_means = {
        target: _mean(values) for target, values in sorted(by_target.items(), key=lambda item: int(item[0]))
    }
    valid = [value for value in target_means.values() if value is not None]
    return {
        "per_target_mean": target_means,
        "equal_target_weighted_mean": _mean(valid),
        "target_count_with_finite_mean": len(valid),
        "inference": "descriptive only; targets, folds, and optimizer seeds are not independent replicates",
    }


def _summarize(audit: dict[str, Any], protocol: dict[str, Any]) -> None:
    comparisons = _comparison_rows(audit)
    selections = audit["calibration_source_selections"]
    calibrated_best = _calibrated_best_single_rows(comparisons, selections, audit)
    observation_contrasts, identity_contrasts = _factorial_contrasts(audit)
    summary: dict[str, Any] = {
        "no_target_fit": {},
        "finite_calibration": {},
        "calibration_source_selection": selections,
        "calibration_selected_single_test_rows": calibrated_best,
    }
    for regime, rows in (
        ("no_target_fit", [row for row in comparisons if row["regime"] == "no_target_fit"]),
        ("finite_calibration", calibrated_best),
    ):
        modes = sorted({row["observation_mode"] for row in rows})
        identities = sorted({row["identity_mode"] for row in rows})
        widths = sorted({int(row["width_frames"]) for row in rows})
        target_summaries = []
        for width in widths:
            for mode in modes:
                for identity in (identities if regime == "no_target_fit" else ["correct"]):
                    subset = [
                        row for row in rows
                        if int(row["width_frames"]) == width
                        and row["observation_mode"] == mode
                        and row["identity_mode"] == identity
                    ]
                    target_summaries.append({
                        "width_frames": width,
                        "observation_mode": mode,
                        "identity_mode": identity,
                        "pool_minus_source_average": _aggregate_summary(subset, "pool_minus_source_average"),
                        "pool_minus_A": _aggregate_summary(subset, "pool_minus_A"),
                        "pool_minus_B": _aggregate_summary(subset, "pool_minus_B"),
                        "pool_minus_calibration_selected_single": (
                            _aggregate_summary(subset, "pool_minus_calibration_selected_single")
                            if regime == "finite_calibration" else None
                        ),
                        "target_count": len({row["target_sample_id"] for row in subset}),
                    })
        summary[regime] = {
            "fit_attempt_count": sum(1 for item in audit["fit_attempts"] if item["regime"] == regime),
            "score_row_count": sum(1 for row in audit["score_results"] if row["regime"] == regime),
            "comparisons": target_summaries,
            "source_average_or_best_single_rule": (
                "source-average is the mean of A/B test R; max(A,B) on test is oracle-only"
                if regime == "no_target_fit"
                else "best single source is selected only by calibration R, then scored on test"
            ),
        }
    audit["factorial_contrasts"] = {
        "observation_space": observation_contrasts,
        "identity": identity_contrasts,
    }
    audit["comparisons"] = comparisons
    audit["summary"] = summary


def _check_new_outputs(protocol_path: Path, report_path: Path, basis_dir: Path) -> None:
    if protocol_path.exists() or protocol_path.with_suffix(protocol_path.suffix + ".sha256").exists():
        raise FileExistsError(f"Refusing to overwrite a C0v3 protocol: {protocol_path}")
    if report_path.exists() or report_path.with_suffix(report_path.suffix + ".sha256").exists():
        raise FileExistsError(f"Refusing to overwrite a C0v3 report: {report_path}")
    if basis_dir.exists():
        raise FileExistsError(f"Refusing to overwrite C0v3 bases: {basis_dir}")


def _check_frozen_protocol(
    protocol_path: Path,
    report_path: Path,
    basis_dir: Path,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    protocol = _load_json(protocol_path)
    protocol_sha = _sha256(protocol_path)
    _verify_optional_sidecar(protocol_path, protocol_sha)
    if protocol.get("schema") != "magi_c0v3_masked_union_protocol_v1" or protocol.get("status") != "frozen_for_fit":
        raise ValueError("C0v3 protocol is not frozen under the expected schema")
    if protocol.get("c0v3_prefit_frozen_before_any_fit_or_calibration") is not True:
        raise ValueError("C0v3 protocol freeze marker is absent")
    if protocol.get("runner_script_sha256") != _sha256(Path(__file__)):
        raise ValueError("C0v3 runner changed after protocol freeze")
    for key, path in (
        ("shared_c0v2_1_runner_sha256", ROOT / "tools" / "audit_c0v2_1_single_source.py"),
        ("window_planning_helper_sha256", ROOT / "tools" / "audit_c0v2_1b_generalization.py"),
        ("c0v2_2_runner_sha256", ROOT / "tools" / "audit_c0v2_2_pooling.py"),
    ):
        if protocol.get(key) != _sha256(path):
            raise ValueError(f"Frozen C0v3 input code changed: {key}")
    prior = _verify_prior_sequence()
    c0v2 = _verify_c0v2_2()
    expected_prior = {**prior["hashes"], "c0v2_2_protocol_sha256": c0v2["protocol_sha256"], "c0v2_2_report_sha256": c0v2["report_sha256"]}
    if protocol.get("prior_artifact_hashes") != expected_prior:
        raise ValueError("C0v3 prior C0 artifact hashes changed after freeze")
    tderica_root, tderica_hashes, version = _tderica_state(prior["v21b_report"])
    if str(tderica_root) != protocol.get("tderica_source_path") or version != protocol.get("tderica_package_version"):
        raise ValueError("TDE-RICA provenance changed after C0v3 freeze")
    if tderica_hashes != protocol.get("tderica_source_files_sha256"):
        raise ValueError("TDE-RICA source files changed after C0v3 freeze")
    records = _records_by_sample(prior["c0_report"])
    for item in protocol["input_provenance"]:
        record = records[item["sample_id"]]
        _validate_record_files(record)
        if _sample_provenance(record) != item:
            raise ValueError(f"C0 input provenance changed after freeze: sample {item['sample_id']}")
    pairs, excluded = _choose_target_pairs(prior["v21_manifest"], records)
    if pairs != protocol["design"]["target_pairs"] or excluded != protocol["design"]["excluded_targets"]:
        raise ValueError("C0v3 prefit target/source pair selection changed after freeze")
    expected_plans = [_width_plan(pair, records, width) for pair in pairs for width in WIDTHS]
    if expected_plans != protocol["design"]["width_plans"]:
        raise ValueError("C0v3 block/fold plan changed after freeze")
    _check_new_outputs_for_fit(report_path, basis_dir)
    return protocol, protocol_sha, prior


def _check_new_outputs_for_fit(report_path: Path, basis_dir: Path) -> None:
    if report_path.exists() or report_path.with_suffix(report_path.suffix + ".sha256").exists():
        raise FileExistsError(f"Refusing to rerun C0v3 fit/report: {report_path}")
    if basis_dir.exists():
        raise FileExistsError(f"Refusing to reuse or overwrite C0v3 bases: {basis_dir}")


def _build_samples(
    pair: dict[str, Any],
    plan: dict[str, Any],
    values_by_sample: dict[str, np.ndarray],
    observation_mode: str,
    identity_mode: str,
    regime: str,
    model_mode: str,
    delayembed_batch: Any,
) -> list[dict[str, Any]]:
    target_id = pair["target_sample_id"]
    source_a_id = pair["source_a_sample_id"]
    source_b_id = pair["source_b_sample_id"]
    source_maps = {
        "correct": {
            source_a_id: {name: name for name in pair["source_a_native_channel_names"]},
            source_b_id: {name: name for name in pair["source_b_native_channel_names"]},
        },
        "shuffled": {
            source_a_id: pair["identity_shuffles"]["source_a"]["true_to_label"],
            source_b_id: pair["identity_shuffles"]["source_b"]["true_to_label"],
        },
    }
    if regime == "no_target_fit":
        block_key = "no_target_fit"
        if model_mode == "single_source_A":
            sample_ids = [source_a_id]
            block_lists = [plan[block_key]["source_a_single_blocks"]]
        elif model_mode == "single_source_B":
            sample_ids = [source_b_id]
            block_lists = [plan[block_key]["source_b_single_blocks"]]
        else:
            sample_ids = [source_a_id, source_b_id]
            block_lists = [plan[block_key]["source_a_pool_blocks"], plan[block_key]["source_b_pool_blocks"]]
        origins = {source_a_id: 0, source_b_id: 0}
        labels = {source_a_id: "source_a", source_b_id: "source_b"}
        return [
            {
                "sample_id": sample_id,
                "animal_label": labels[sample_id],
                "values": values_by_sample[sample_id],
                "native_names": pair[f"{labels[sample_id]}_native_channel_names"],
                "blocks": blocks,
                "true_to_label": source_maps[identity_mode][sample_id],
                "segment_origin": origins[sample_id],
                "delayembed_batch": delayembed_batch,
            }
            for sample_id, blocks in zip(sample_ids, block_lists)
        ]
    block_key = "finite_calibration"
    if model_mode == "single_source_A":
        sample_ids = [source_a_id]
        block_lists = [plan[block_key]["source_a_single_blocks"]]
        origins = [0]
        maps = [source_maps["correct"][source_a_id]]
        names = [pair["source_a_native_channel_names"]]
        animal_labels = ["source_a"]
    elif model_mode == "single_source_B":
        sample_ids = [source_b_id]
        block_lists = [plan[block_key]["source_b_single_blocks"]]
        origins = [0]
        maps = [source_maps["correct"][source_b_id]]
        names = [pair["source_b_native_channel_names"]]
        animal_labels = ["source_b"]
    else:
        sample_ids = [source_a_id, source_b_id, target_id]
        block_lists = [
            plan[block_key]["source_a_pool_blocks"],
            plan[block_key]["source_b_pool_blocks"],
            plan[block_key]["target_calibration_pool_blocks"],
        ]
        target_start = int(plan["target_calibration_frame_range"][0])
        origins = [0, 0, target_start]
        maps = [
            source_maps["correct"][source_a_id],
            source_maps["correct"][source_b_id],
            {name: name for name in pair["target_native_channel_names"]},
        ]
        names = [
            pair["source_a_native_channel_names"],
            pair["source_b_native_channel_names"],
            pair["target_native_channel_names"],
        ]
        animal_labels = ["source_a", "source_b", "target_calibration"]
    return [
        {
            "sample_id": sample_id,
            "animal_label": animal_label,
            "values": values_by_sample[sample_id],
            "native_names": native_names,
            "blocks": blocks,
            "true_to_label": true_to_label,
            "segment_origin": origin,
            "delayembed_batch": delayembed_batch,
        }
        for sample_id, animal_label, native_names, blocks, true_to_label, origin in zip(
            sample_ids, animal_labels, names, block_lists, maps, origins
        )
    ]


def _run_fit(args: argparse.Namespace) -> None:
    protocol, protocol_sha, prior = _check_frozen_protocol(
        args.protocol, args.report, args.basis_dir
    )
    tderica_root = Path(protocol["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import _rica, delayembed_batch, project  # noqa: E402

    args.basis_dir.mkdir(parents=True, exist_ok=False)
    records = _records_by_sample(prior["c0_report"])
    parameters = protocol["parameters"]
    pairs = protocol["design"]["target_pairs"]
    pair_by_target = {pair["target_sample_id"]: pair for pair in pairs}
    plans = protocol["design"]["width_plans"]
    audit: dict[str, Any] = {
        "schema": "magi_c0v3_masked_union_audit_v1",
        "status": "running",
        "started_at_utc": _now(),
        "protocol_manifest_path": str(args.protocol.resolve()),
        "protocol_manifest_sha256": protocol_sha,
        "report_path": str(args.report.resolve()),
        "basis_directory": str(args.basis_dir.resolve()),
        "runner_script_sha256": _sha256(Path(__file__)),
        "tderica_package_version": protocol["tderica_package_version"],
        "tderica_source_files_sha256": protocol["tderica_source_files_sha256"],
        "no_target_fit_source_prefixes_only": True,
        "no_target_fit_calibration_values_loaded": False,
        "no_target_fit_completed_before_target_calibration_values_loaded": False,
        "target_calibration_values_loaded": False,
        "target_calibration_fits_completed_before_target_test_values_loaded": False,
        "calibration_source_selection_completed_before_target_test_values_loaded": False,
        "calibration_source_selections": [],
        "target_test_values_loaded": False,
        "target_test_values_used_for_fit_or_selection": False,
        "previous_bases_reused": False,
        "expected_fit_attempt_count": parameters["fit_attempt_count_expected"],
        "input_provenance": protocol["input_provenance"],
        "fit_attempts": [],
        "score_results": [],
        "comparisons": [],
        "summary": None,
    }
    _atomic_json(args.report, audit)

    no_target_attempts_by_plan: dict[tuple[str, int], dict[tuple[str, str, str, int], dict[str, Any]]] = {}
    calibration_attempts_by_plan: dict[tuple[str, int], dict[tuple[str, str, int], dict[str, Any]]] = {}
    source_values_by_plan: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    completed_fits = 0

    # Phase 1: fit every source-only arm before opening any target calibration/test values.
    for plan in plans:
        pair = pair_by_target[plan["target_sample_id"]]
        source_a = records[pair["source_a_sample_id"]]
        source_b = records[pair["source_b_sample_id"]]
        key = (pair["target_sample_id"], int(plan["width_frames"]))
        source_values = {
            pair["source_a_sample_id"]: _load_segment_values(
                source_a, pair["source_a_native_channel_names"], source_a["split"]["fit"]
            ),
            pair["source_b_sample_id"]: _load_segment_values(
                source_b, pair["source_b_native_channel_names"], source_b["split"]["fit"]
            ),
        }
        source_values_by_plan[key] = source_values
        attempts: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        for observation_mode in OBSERVATION_MODES:
            for identity_mode in IDENTITY_MODES:
                for model_mode in MODEL_MODES:
                    for seed in SEEDS:
                        samples = _build_samples(
                            pair, plan, source_values, observation_mode, identity_mode,
                            "no_target_fit", model_mode, delayembed_batch,
                        )
                        attempt = _fit_one(
                            audit, pair, plan, args.basis_dir, "no_target_fit",
                            observation_mode, identity_mode, model_mode, int(seed),
                            samples, parameters, _rica, flush=False,
                        )
                        attempts[(observation_mode, identity_mode, model_mode, int(seed))] = attempt
                        completed_fits += 1
                        if completed_fits % 10 == 0:
                            audit["fit_progress"] = {
                                "completed": completed_fits,
                                "expected": audit["expected_fit_attempt_count"],
                                "phase": "source_only_no_target_fit",
                            }
                            _atomic_json(args.report, audit)
        no_target_attempts_by_plan[key] = attempts
    expected_no_target = int(parameters["no_target_fit_attempt_count_expected"])
    observed_no_target = sum(len(group) for group in no_target_attempts_by_plan.values())
    if observed_no_target != expected_no_target:
        raise RuntimeError(f"No-target fit count mismatch: {observed_no_target} != {expected_no_target}")
    audit["no_target_fit_completed_before_target_calibration_values_loaded"] = True
    audit["no_target_fit_attempt_count"] = observed_no_target
    audit["fit_progress"] = {
        "completed": completed_fits,
        "expected": audit["expected_fit_attempt_count"],
        "phase": "no_target_fit_complete",
    }
    _atomic_json(args.report, audit)

    # Phase 2: open calibration values only for the separate finite-calibration estimand.
    for plan in plans:
        pair = pair_by_target[plan["target_sample_id"]]
        target = records[pair["target_sample_id"]]
        key = (pair["target_sample_id"], int(plan["width_frames"]))
        source_values = source_values_by_plan[key]
        cal_range = plan["target_calibration_frame_range"]
        target_cal_values = _load_segment_values(
            target, pair["target_native_channel_names"], cal_range
        )
        audit["target_calibration_values_loaded"] = True
        target_cal_embedded = _embed_frames(
            target_cal_values, int(plan["width_frames"]), delayembed_batch
        )
        values_by_sample = {**source_values, pair["target_sample_id"]: target_cal_values}
        attempts: dict[tuple[str, str, int], dict[str, Any]] = {}
        for observation_mode in OBSERVATION_MODES:
            for model_mode in ("single_source_A", "single_source_B"):
                for seed in SEEDS:
                    samples = _build_samples(
                        pair, plan, values_by_sample, observation_mode, "correct",
                        "finite_calibration", model_mode, delayembed_batch,
                    )
                    attempt = _fit_one(
                        audit, pair, plan, args.basis_dir, "finite_calibration",
                        observation_mode, "correct", model_mode, int(seed),
                        samples, parameters, _rica, flush=False,
                    )
                    attempts[(observation_mode, model_mode, int(seed))] = attempt
                    _score_one(
                        audit, attempt, pair, target_cal_embedded, project,
                        "calibration_for_source_selection", None,
                    )
                    completed_fits += 1
                    if completed_fits % 10 == 0:
                        audit["fit_progress"] = {
                            "completed": completed_fits,
                            "expected": audit["expected_fit_attempt_count"],
                            "phase": "finite_target_calibration",
                        }
                        _atomic_json(args.report, audit)
            for seed in SEEDS:
                model_mode = "pooled_source_A_plus_B_plus_target_calibration"
                samples = _build_samples(
                    pair, plan, values_by_sample, observation_mode, "correct",
                    "finite_calibration", model_mode, delayembed_batch,
                )
                attempt = _fit_one(
                    audit, pair, plan, args.basis_dir, "finite_calibration",
                    observation_mode, "correct", model_mode, int(seed),
                    samples, parameters, _rica, flush=False,
                )
                attempts[(observation_mode, model_mode, int(seed))] = attempt
                completed_fits += 1
                if completed_fits % 10 == 0:
                    audit["fit_progress"] = {
                        "completed": completed_fits,
                        "expected": audit["expected_fit_attempt_count"],
                        "phase": "finite_target_calibration",
                    }
                    _atomic_json(args.report, audit)
        calibration_attempts_by_plan[key] = attempts
    expected_calibration = int(parameters["finite_calibration_fit_attempt_count_expected"])
    observed_calibration = sum(len(group) for group in calibration_attempts_by_plan.values())
    if observed_calibration != expected_calibration:
        raise RuntimeError(
            f"Calibration fit count mismatch: {observed_calibration} != {expected_calibration}"
        )
    audit["finite_calibration_fit_attempt_count"] = observed_calibration
    selections = _calibration_selection(audit, pairs)
    expected_selections = int(parameters["calibration_source_selection_count_expected"])
    if len(selections) != expected_selections:
        raise RuntimeError(
            f"Calibration source-selection count mismatch: {len(selections)} != {expected_selections}"
        )
    if any(item["target_test_values_used_for_selection"] is not False for item in selections):
        raise RuntimeError("Calibration source selection depends on target-test values")
    audit["calibration_source_selections"] = selections
    audit["calibration_source_selection_completed_before_target_test_values_loaded"] = True
    audit["target_calibration_fits_completed_before_target_test_values_loaded"] = True
    audit["fit_progress"] = {
        "completed": completed_fits,
        "expected": audit["expected_fit_attempt_count"],
        "phase": "all_fits_complete_before_test_scoring",
    }
    _atomic_json(args.report, audit)

    # Phase 3: read target test only after all fits and calibration-based source choices are fixed.
    for plan in plans:
        pair = pair_by_target[plan["target_sample_id"]]
        target = records[pair["target_sample_id"]]
        key = (pair["target_sample_id"], int(plan["width_frames"]))
        fold_embeddings = []
        for fold in plan["test_folds"]:
            target_test_values = _load_segment_values(
                target, pair["target_evaluation_channel_names"], fold["frame_range"]
            )
            embedded = _embed_frames(target_test_values, int(plan["width_frames"]), delayembed_batch)
            if embedded.shape[0] != int(fold["window_count"]):
                raise ValueError("Frozen test-fold window count changed")
            fold_embeddings.append({"fold": int(fold["fold"]), "embedded": embedded})
        audit["target_test_values_loaded"] = True
        for attempt in no_target_attempts_by_plan[key].values():
            coefficients = (
                _load_basis(Path(attempt["basis_path"]), attempt["basis_sha256"])
                if attempt.get("downstream_eligible") else None
            )
            for fold in fold_embeddings:
                _score_one(
                    audit, attempt, pair, fold["embedded"], project, "test",
                    fold["fold"], coefficients=coefficients,
                )
        for attempt in calibration_attempts_by_plan[key].values():
            coefficients = (
                _load_basis(Path(attempt["basis_path"]), attempt["basis_sha256"])
                if attempt.get("downstream_eligible") else None
            )
            for fold in fold_embeddings:
                _score_one(
                    audit, attempt, pair, fold["embedded"], project, "test",
                    fold["fold"], coefficients=coefficients,
                )
        _validate_common_test_space(
            audit["score_results"], pair, int(plan["width_frames"])
        )
        audit["fit_progress"] = {
            "completed": completed_fits,
            "expected": audit["expected_fit_attempt_count"],
            "phase": "test_scoring",
        }
        _atomic_json(args.report, audit)

    _summarize(audit, protocol)
    attempts = audit["fit_attempts"]
    expected = int(parameters["fit_attempt_count_expected"])
    target_score_rows = [
        row for row in audit["score_results"] if row["evaluation_split"] == "test"
    ]
    calibration_selection_rows = [
        row for row in audit["score_results"]
        if row["evaluation_split"] == "calibration_for_source_selection"
    ]
    all_fits_complete = len(attempts) == expected and all(
        attempt.get("status") == "fit_completed" for attempt in attempts
    )
    all_gates_pass = all(
        attempt.get("downstream_eligible") is True for attempt in attempts
    )
    expected_test_scores = int(parameters["test_score_count_expected"])
    expected_calibration_scores = int(parameters["calibration_selection_score_count_expected"])
    expected_selections = int(parameters["calibration_source_selection_count_expected"])
    selections = audit["calibration_source_selections"]
    calibration_selections_frozen = (
        audit["calibration_source_selection_completed_before_target_test_values_loaded"] is True
        and len(selections) == expected_selections
        and all(item["target_test_values_used_for_selection"] is False for item in selections)
    )
    all_target_scores_pass = len(target_score_rows) == expected_test_scores and all(
        row.get("status") == "scored" for row in target_score_rows
    )
    all_calibration_scores_pass = len(calibration_selection_rows) == expected_calibration_scores and all(
        row.get("status") == "scored" for row in calibration_selection_rows
    )
    audit["summary"].update({
        "fit_attempt_count": len(attempts),
        "fit_attempt_count_expected": expected,
        "all_fit_attempts_completed": all_fits_complete,
        "all_fit_numeric_gates_passed": all_gates_pass,
        "target_test_score_count": len(target_score_rows),
        "target_test_score_count_expected": expected_test_scores,
        "all_target_test_scores_passed": all_target_scores_pass,
        "calibration_selection_score_count": len(calibration_selection_rows),
        "calibration_selection_score_count_expected": expected_calibration_scores,
        "calibration_source_selection_count": len(selections),
        "calibration_source_selection_count_expected": expected_selections,
        "calibration_source_selection_completed_before_target_test_values_loaded": (
            audit["calibration_source_selection_completed_before_target_test_values_loaded"]
        ),
        "all_calibration_selection_scores_passed": all_calibration_scores_pass,
        "all_gates_passed": (
            all_fits_complete and all_gates_pass and all_target_scores_pass
            and all_calibration_scores_pass and calibration_selections_frozen
        ),
    })
    audit["status"] = (
        "completed_all_fits_and_common_space_scores_passed"
        if audit["summary"]["all_gates_passed"]
        else "completed_with_fit_or_score_failures"
    )
    audit["completed_at_utc"] = _now()
    audit.pop("fit_progress", None)
    _atomic_json(args.report, audit)


def _validate_common_test_space(
    score_rows: list[dict[str, Any]],
    pair: dict[str, Any],
    width: int,
) -> None:
    by_group: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in score_rows:
        if (
            row["evaluation_split"] == "test"
            and row["target_sample_id"] == pair["target_sample_id"]
            and int(row["width_frames"]) == width
        ):
            key = (row["regime"], row["seed"], row["fold"])
            by_group.setdefault(key, []).append(row)
    expected_eval_names = pair["target_evaluation_channel_names"]
    for (regime, _seed, _fold), rows in by_group.items():
        expected_rows = (
            len(OBSERVATION_MODES) * len(IDENTITY_MODES) * len(MODEL_MODES)
            if regime == "no_target_fit"
            else len(OBSERVATION_MODES) * 3
        )
        if len(rows) != expected_rows:
            raise ValueError(
                f"Common-space score row count changed for target {pair['target_sample_id']} {regime}"
            )
        signatures = {
            (
                tuple(row["target_evaluation_channel_names"]),
                int(row["target_evaluation_channel_count"]),
                int(row["evaluation_feature_count_per_window"]),
                int(row["window_count"]),
            )
            for row in rows
        }
        if len(signatures) != 1:
            raise ValueError("Methods do not share target evaluation coordinates/denominator/windows")
        signature = next(iter(signatures))
        if signature[0] != tuple(expected_eval_names) or signature[1] != len(expected_eval_names):
            raise ValueError("Target evaluation coordinates changed from the frozen E_t")

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "fit"), required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--basis-dir", type=Path, default=DEFAULT_BASES)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.protocol = args.protocol.resolve()
    args.report = args.report.resolve()
    args.basis_dir = args.basis_dir.resolve()
    if args.phase == "freeze":
        _check_new_outputs(args.protocol, args.report, args.basis_dir)
        protocol = _build_protocol()
        digest = _atomic_json(args.protocol, protocol)
        print(json.dumps({
            "status": protocol["status"],
            "protocol_path": str(args.protocol),
            "protocol_sha256": digest,
            "target_count": len(protocol["design"]["target_pairs"]),
            "fit_attempt_count_expected": protocol["parameters"]["fit_attempt_count_expected"],
            "target_calibration_values_loaded": False,
            "target_test_values_loaded": False,
        }, indent=2, sort_keys=True))
        return
    _run_fit(args)
    report = _load_json(args.report)
    print(json.dumps({
        "status": report["status"],
        "report_path": str(args.report),
        "report_sha256": _sha256(args.report),
        "basis_directory": str(args.basis_dir),
        "fit_attempt_count": len(report["fit_attempts"]),
        "all_gates_passed": report["summary"]["all_gates_passed"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Freeze and run the fit-prefix-only C0v2.1b representation generalization audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_c0v2_1_single_source import (  # noqa: E402
    _capture_rica_fit,
    _fit_diagnostics,
    _fit_values,
    _numeric_key,
    _paired_representation_diagnostics,
    _projection_metrics,
    _sha256,
    _validate_record_files,
)

C0V1_REPORT = ROOT / "results" / "closure" / "c0" / "c0_data_feasibility.json"
C0V21_MANIFEST = ROOT / "results" / "closure" / "c0" / "c0v2_1_source_manifest.json"
C0V21_REPORT = ROOT / "results" / "closure" / "c0" / "c0v2_1_single_source_audit.json"
SUPERSEDED_MANIFEST = ROOT / "results" / "closure" / "c0" / "c0v2_1b_protocol.json"
DEFAULT_MANIFEST = ROOT / "results" / "closure" / "c0" / "c0v2_1b_protocol_v2.json"
DEFAULT_REPORT = ROOT / "results" / "closure" / "c0" / "c0v2_1b_generalization_audit.json"
DEFAULT_BASIS_DIR = ROOT / "results" / "closure" / "c0" / "c0v2_1b_bases"
WIDTHS = (30, 120)
FOLDS = 5
SEEDS = (42, 43, 44, 45, 46)
PHASE_NULL_DRAWS = 20
RANDOM_SUBSPACE_DRAWS = 100
PHASE_NULL_SEED_BASE = 12000
RANDOM_SUBSPACE_SEED_BASE = 51000
NULL_OPTIMIZER_SEED = 42
NEAR_RATE_MAX_RELATIVE_DT_DIFFERENCE = 0.0025
PROJECT_RTOL = 1e-10
PROJECT_ATOL = 1e-12


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _numeric_summary(values: list[float]) -> dict[str, float | None]:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    array = np.asarray(finite, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
    }


def _check_digest(path: Path, sidecar: Path) -> str:
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{path.name} differs from its frozen digest")
    return actual


def _fold_ranges(frame_count: int) -> list[dict[str, int]]:
    edges = [(index * frame_count) // FOLDS for index in range(FOLDS + 1)]
    return [
        {"fold": index, "start_frame": edges[index], "stop_frame": edges[index + 1]}
        for index in range(FOLDS)
    ]


def _training_segments(frame_count: int, fold: dict[str, int], embargo: int) -> list[list[int]]:
    heldout_start = int(fold["start_frame"])
    heldout_stop = int(fold["stop_frame"])
    left_stop = max(0, heldout_start - embargo)
    right_start = min(frame_count, heldout_stop + embargo)
    segments = [[0, left_stop], [right_start, frame_count]]
    return [segment for segment in segments if segment[1] > segment[0]]


def _frame_blocks(segments: list[list[int]], block_frames: int) -> list[dict[str, int]]:
    blocks = []
    for segment_index, (segment_start, segment_stop) in enumerate(segments):
        start = int(segment_start)
        while start + block_frames <= int(segment_stop):
            blocks.append({
                "segment_index": segment_index,
                "start_frame": start,
                "stop_frame": start + block_frames,
            })
            start += block_frames
    return blocks


def _evenly_spaced_indices(count: int, selected_count: int) -> list[int]:
    if selected_count < 0 or selected_count > count:
        raise ValueError("selected block count is outside the available range")
    if selected_count == 0:
        return []
    if selected_count == 1:
        return [count // 2]
    return [(index * (count - 1)) // (selected_count - 1) for index in range(selected_count)]


def _select_blocks(blocks: list[dict[str, int]], selected_count: int) -> list[dict[str, int]]:
    return [blocks[index] for index in _evenly_spaced_indices(len(blocks), selected_count)]


def _physical_support_frames(width: int, target_dt_s: float, source_dt_s: float) -> int:
    span_s = (width - 1) * target_dt_s
    intervals = int(math.ceil(np.nextafter(span_s / source_dt_s, -np.inf)))
    return intervals + 1


def _build_target_plan(
    choice: dict[str, Any],
    target_record: dict[str, Any],
    source_record: dict[str, Any],
) -> list[dict[str, Any]]:
    target_subject = str(choice["target_subject"])
    source_subject = str(choice["selected_source"]["source_subject"])
    target_dt = float(target_record["dt_s"])
    source_dt = float(source_record["dt_s"])
    relative_dt_difference = abs(source_dt / target_dt - 1.0)
    alignment_mode = "physical_lag_grid" if target_subject == "1" else "native_frame_grid"
    if alignment_mode == "native_frame_grid" and relative_dt_difference > NEAR_RATE_MAX_RELATIVE_DT_DIFFERENCE:
        raise ValueError(
            f"subjects {target_subject}/{source_subject} exceed the frozen near-rate bound"
        )

    target_fit_stop = int(target_record["split"]["fit"][1])
    source_fit_stop = int(source_record["split"]["fit"][1])
    fold_ranges = _fold_ranges(target_fit_stop)
    plans = []
    for width in WIDTHS:
        target_block_frames = 2 * width
        source_support_frames = (
            width if alignment_mode == "native_frame_grid"
            else _physical_support_frames(width, target_dt, source_dt)
        )
        source_block_frames = source_support_frames + width
        source_blocks = _frame_blocks([[0, source_fit_stop]], source_block_frames)
        fold_plans = []
        target_block_sets = []
        for fold in fold_ranges:
            heldout_frames = int(fold["stop_frame"] - fold["start_frame"])
            heldout_windows = max(0, heldout_frames - width + 1)
            training_segments = _training_segments(
                target_fit_stop, fold, embargo=width - 1
            )
            target_blocks = _frame_blocks(training_segments, target_block_frames)
            target_block_sets.append(target_blocks)
            fold_plans.append({
                **fold,
                "heldout_window_count": heldout_windows,
                "training_segments_after_embargo": training_segments,
                "available_target_training_block_count": len(target_blocks),
            })
        common_block_count = min(
            [len(source_blocks)] + [len(blocks) for blocks in target_block_sets]
        )
        if common_block_count < 1:
            raise ValueError(
                f"target {target_subject}, width {width}: no equalized non-overlapping time blocks"
            )
        selected_source_blocks = _select_blocks(source_blocks, common_block_count)
        for fold_plan, target_blocks in zip(fold_plans, target_block_sets):
            selected_target_blocks = _select_blocks(target_blocks, common_block_count)
            fold_plan["selected_target_training_blocks"] = selected_target_blocks
            fold_plan["equalized_training_window_count"] = common_block_count * (width + 1)
        plans.append({
            "target_subject": target_subject,
            "target_sample_id": str(choice["target_sample_id"]),
            "source_subject": source_subject,
            "source_sample_id": str(choice["selected_source"]["source_sample_id"]),
            "shared_channel_names": list(choice["selected_source"]["shared_channel_names"]),
            "shared_channel_count": len(choice["selected_source"]["shared_channel_names"]),
            "width_frames": width,
            "alignment_mode": alignment_mode,
            "target_dt_s": target_dt,
            "source_dt_s": source_dt,
            "relative_dt_difference_source_over_target": relative_dt_difference,
            "target_fit_prefix_frames": target_fit_stop,
            "source_fit_prefix_frames": source_fit_stop,
            "target_window_support_frames": width,
            "source_window_support_frames": source_support_frames,
            "target_block_frames": target_block_frames,
            "source_block_frames": source_block_frames,
            "common_training_block_count_per_fold": common_block_count,
            "training_windows_per_fit": common_block_count * (width + 1),
            "selected_source_training_blocks": selected_source_blocks,
            "folds": fold_plans,
            "target_physical_support_s": (width - 1) * target_dt,
            "source_physical_support_s": (width - 1) * target_dt,
            "physical_source_lag_grid_dt_s": target_dt if alignment_mode == "physical_lag_grid" else None,
        })
    return plans


def _load_records(c0_report_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    report = json.loads(c0_report_path.read_text(encoding="utf-8"))
    if report.get("status") != "blocked_no_two_prefit_eligible_same_protocol_subjects":
        raise ValueError("C0v1 status changed; refusing to alter the archived blocker")
    records = report["data_inventory"]["recordings"]
    return report, {str(record["sample_id"]): record for record in records}


def _freeze(args: argparse.Namespace) -> None:
    if args.manifest.exists() or args.manifest.with_suffix(args.manifest.suffix + ".sha256").exists():
        raise FileExistsError(f"protocol manifest or digest already exists: {args.manifest}")
    if _sha256(args.c0v1_report) != "99ad35e771e6020e4e74d5f5ac4d00899f4125480633704644c3b367f98e707c":
        raise ValueError("C0v1 report hash differs from the archived report")
    v21_manifest_digest = _check_digest(
        args.v21_manifest,
        args.v21_manifest.with_suffix(args.v21_manifest.suffix + ".sha256"),
    )
    v21 = json.loads(args.v21_manifest.read_text(encoding="utf-8"))
    v21_report = json.loads(args.v21_report.read_text(encoding="utf-8"))
    if v21.get("status") != "frozen_for_fit" or not v21.get(
        "source_selection_frozen_before_any_rica_fit_or_test_score"
    ):
        raise ValueError("C0v2.1 source selection is not a prefit freeze")
    if v21_report.get("status") != "completed_all_fit_attempts_passed_numeric_and_optimizer_gates":
        raise ValueError("C0v2.1 audit is not complete and numerically valid")
    if v21_report.get("test_values_loaded") is not False or v21_report.get("test_scores_computed") is not False:
        raise ValueError("C0v2.1 report indicates calibration/test use")
    if v21_report.get("prediction_models_fitted") is not False:
        raise ValueError("C0v2.1 prediction path is not deferred")
    if v21_report.get("source_manifest_sha256") != v21_manifest_digest:
        raise ValueError("C0v2.1 audit does not match its source manifest")
    if _sha256(args.c0v1_report) != v21.get("c0v1_report_sha256"):
        raise ValueError("C0v1 report changed after the C0v2.1 freeze")

    c0, records_by_sample = _load_records(args.c0v1_report)
    choices = v21["choices"]
    if len(choices) != 8 or any(choice["selected_source"] is None for choice in choices):
        raise ValueError("C0v2.1b requires the eight frozen C0v2.1 target/source pairs")
    used_sample_ids = {
        str(choice["target_sample_id"]) for choice in choices
    } | {
        str(choice["selected_source"]["source_sample_id"]) for choice in choices
    }
    used_records = [records_by_sample[sample_id] for sample_id in sorted(used_sample_ids, key=_numeric_key)]
    for record in used_records:
        _validate_record_files(record)
    plans = []
    for choice in choices:
        target = records_by_sample[str(choice["target_sample_id"])]
        source = records_by_sample[str(choice["selected_source"]["source_sample_id"])]
        plans.extend(_build_target_plan(choice, target, source))
    if len(plans) != 16:
        raise ValueError(f"expected 16 target/width plans, got {len(plans)}")

    provenance = []
    for record in used_records:
        provenance.append({
            "sample_id": str(record["sample_id"]),
            "subject": str(record["subject"]),
            "calcium_path": str(record["calcium"]["path"]),
            "calcium_sha256": record["file_sha256"]["calcium"],
            "channel_ids_path": str(record["channel_ids"]["path"]),
            "channel_ids_sha256": record["file_sha256"]["channel_ids"],
            "calcium_mask_path": str(record["calcium_mask"]["path"])
            if record["calcium_mask"]["present"] else None,
            "calcium_mask_sha256": record["file_sha256"].get("calcium_mask"),
            "fit_range": record["split"]["fit"],
            "dt_s": float(record["dt_s"]),
        })

    parameters = v21["parameters"]
    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    tderica_hashes = {
        name: _sha256(tderica_root / "tderica" / name)
        for name in ("_decompose.py", "_project.py", "_rica.py", "_tde.py")
    }
    if tderica_hashes != v21_report["tderica_source_files_sha256"]:
        raise ValueError("TDE-RICA sources changed after C0v2.1")
    superseded_manifest_digest = _check_digest(
        SUPERSEDED_MANIFEST,
        SUPERSEDED_MANIFEST.with_suffix(SUPERSEDED_MANIFEST.suffix + ".sha256"),
    )
    manifest = {
        "schema": "magi_c0v2_1b_generalization_protocol_v2",
        "status": "frozen_for_fit",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_scope": "C0v2.1b controlled held-out-fit-prefix representation generalization; no calibration/test use or prediction scoring",
        "c0v1_report_sha256": _sha256(args.c0v1_report),
        "c0v1_status_preserved": c0["status"],
        "c0v2_1_source_manifest_path": str(args.v21_manifest),
        "c0v2_1_source_manifest_sha256": v21_manifest_digest,
        "c0v2_1_report_path": str(args.v21_report),
        "c0v2_1_report_sha256": _sha256(args.v21_report),
        "c0v2_1_result_preserved": v21_report["status"],
        "supersedes_protocol_path": str(SUPERSEDED_MANIFEST),
        "supersedes_protocol_sha256": superseded_manifest_digest,
        "supersession_reason": "Explicitly freeze seed-stability comparisons and complete principal-angle/S reporting before any C0v2.1b fit or score; the superseded protocol was never run.",
        "tderica_source_path": str(tderica_root),
        "tderica_source_files_sha256": tderica_hashes,
        "runner_script_sha256": _sha256(Path(__file__)),
        "shared_c0v2_1_runner_sha256": _sha256(Path(__file__).with_name("audit_c0v2_1_single_source.py")),
        "prefit_freeze_before_any_c0v2_1b_fit_or_score": True,
        "calibration_values_loaded": False,
        "test_values_loaded": False,
        "calibration_or_test_scores_computed": False,
        "prediction_models_fitted": False,
        "source_selection": "reuse the immutable C0v2.1 target/source pairs and identical ordered shared-channel names; no reselection",
        "primary_targets": ["2", "3", "4", "5", "6", "7", "8"],
        "target_1_role": "separate physical-time-aligned sensitivity; report separately from the near-rate primary stratum",
        "parameters": parameters,
        "design": {
            "widths_frames": list(WIDTHS),
            "fold_count": FOLDS,
            "fold_rule": "five chronological contiguous, near-equal frame blocks of the target fit prefix; each block is held out once",
            "heldout_rule": "score only delay windows whose complete raw-frame support lies inside the held-out fit-prefix block",
            "embargo_rule": "exclude the width-1 raw frames immediately before and after each held-out block from target training windows; training and held-out TDE raw support cannot overlap",
            "training_block_rule": "partition each permitted training segment into non-overlapping contiguous blocks; select the same number of blocks for target and source using evenly spaced block indices; each block yields width+1 windows",
            "block_lengths": "target frame-grid block=2*width; source frame-grid block=2*width; physical-time source block=source support frames+target width",
            "equalization_rule": "common block count is the minimum available across all target folds and the source fit prefix for each pair/width; same exact effective window count for Individual and source fits in every fold",
            "optimizer_seeds": list(SEEDS),
            "seed_stability": {
                "individual_basis_comparisons": "all pairwise optimizer-seed comparisons within each held-out fold and target/width",
                "single_source_basis_comparisons": "all pairwise optimizer-seed comparisons per target/width",
                "pairwise_comparisons_per_target_width": {
                    "individual": FOLDS * math.comb(len(SEEDS), 2),
                    "single_source": math.comb(len(SEEDS), 2),
                },
                "metrics": "complete principal-angle spectrum and mean squared-cosine overlap; descriptive, no threshold",
            },
            "subspace_geometry": {
                "paired_basis_rule": "compare each held-out-fold Individual basis with the single-source basis using the same optimizer seed",
                "principal_angle_spectrum": "store all component_count principal angles in degrees and principal cosines for every fold/seed",
                "mean_squared_cosine_overlap": "S = component_count^-1 * sum_k(cos(theta_k)^2), stored per fold/seed",
                "acceptance_threshold": None,
            },
            "covariance_preserving_null": {
                "method": "common random Fourier phase per frequency, shared across source channels, followed by irfft; preserves the source multichannel cross-periodogram exactly (and circular covariance), while randomizing common phase",
                "draw_count_per_target_width": PHASE_NULL_DRAWS,
                "phase_seed_rule": f"{PHASE_NULL_SEED_BASE}+target_numeric_id*100+width+draw_index",
                "optimizer_seed": NULL_OPTIMIZER_SEED,
                "fit_windows_equalized_to_main_source_fit": True,
                "boundary_caveat": "circular phase randomization preserves the global cross-spectrum but can alter local nonstationarity and create edge discontinuities; descriptive null, not a biological generative model",
            },
            "random_subspace_null": {
                "method": "Haar-distributed rank-14 row spaces from Gaussian QR in the same matched TDE feature coordinates",
                "draw_count_per_target_width": RANDOM_SUBSPACE_DRAWS,
                "seed_rule": f"{RANDOM_SUBSPACE_SEED_BASE}+target_numeric_id*100+width",
            },
            "physical_time": {
                "near_rate_subjects": ["2", "3", "4", "5", "6", "7", "8"],
                "near_rate_relative_dt_max": NEAR_RATE_MAX_RELATIVE_DT_DIFFERENCE,
                "subject_1_target_source": ["1", "6"],
                "span_definition": "(width-1)*target_dt_s, matching the first-to-last sample support of TDE",
                "subject_1_source_embedding": "linearly interpolate source samples at the target's same ordered physical lag grid; resulting feature coordinates and width match the target embedding",
            },
            "primary_estimand": "Delta_R_j = mean over folds and optimizer seeds of Individual held-out-fit-prefix projection-energy retention minus single-source held-out-fit-prefix projection-energy retention; positive means an extra transfer loss",
            "primary_aggregation": "average equally across target animals 2-8; report target 1 separately; folds and seeds are repeated fits, not independent animals",
            "thresholds": {
                "component_rank": int(parameters["components"]),
                "maximum_gram_condition_number": float(parameters["maximum_gram_condition_number"]),
                "maximum_normal_equation_relative_residual": float(parameters["maximum_normal_equation_relative_residual"]),
                "delta_r_pass_fail_threshold": None,
                "inference_rule": "no p-values or transfer pass/fail claim; report animal-level Delta_R and null distributions descriptively",
                "principal_angle_threshold": None,
            },
        },
        "target_plans": plans,
        "input_provenance": provenance,
        "expected_regular_fit_count": len(plans) * (len(SEEDS) * (FOLDS + 1)),
        "expected_covariance_null_fit_count": len(plans) * PHASE_NULL_DRAWS,
        "expected_total_rica_fit_count": len(plans) * (len(SEEDS) * (FOLDS + 1) + PHASE_NULL_DRAWS),
    }
    if manifest["expected_total_rica_fit_count"] != 800:
        raise ValueError("frozen C0v2.1b fit count no longer matches the declared design")
    _atomic_json(args.manifest, manifest)
    digest = _sha256(args.manifest)
    args.manifest.with_suffix(args.manifest.suffix + ".sha256").write_text(
        f"{digest}  {args.manifest.name}\n", encoding="utf-8"
    )
    print(f"C0v2.1b protocol frozen: {args.manifest}")
    print(f"sha256={digest} target_width_plans={len(plans)} fits={manifest['expected_total_rica_fit_count']}")


def _embed_frames(values: np.ndarray, width: int, delayembed_batch: Any) -> np.ndarray:
    batch = np.ascontiguousarray(values[:, :, None], dtype=np.float64)
    embedded = delayembed_batch(batch, width, n_jobs=1)[:, :, :, 0]
    if not np.isfinite(embedded).all():
        raise ValueError("frame-grid TDE embedding contains non-finite values")
    return embedded


def _embed_physical(values: np.ndarray, width: int, target_dt_s: float, source_dt_s: float) -> np.ndarray:
    support_frames = _physical_support_frames(width, target_dt_s, source_dt_s)
    if values.shape[0] < support_frames:
        raise ValueError("source fit segment is shorter than the physical TDE support")
    endpoints = np.arange(support_frames - 1, values.shape[0], dtype=np.int64)
    lag_positions = np.arange(width - 1, -1, -1, dtype=np.float64) * target_dt_s / source_dt_s
    positions = endpoints[:, None].astype(np.float64) - lag_positions[None, :]
    lower = np.floor(positions).astype(np.int64)
    upper = np.ceil(positions).astype(np.int64)
    fraction = positions - lower
    result = values[lower] * (1.0 - fraction[:, :, None]) + values[upper] * fraction[:, :, None]
    if not np.isfinite(result).all():
        raise ValueError("physical-lag TDE embedding contains non-finite values")
    return np.ascontiguousarray(result, dtype=np.float64)


def _embed_blocks(
    values: np.ndarray,
    blocks: list[dict[str, int]],
    plan: dict[str, Any],
    delayembed_batch: Any,
    *,
    source: bool = False,
) -> np.ndarray:
    pieces = []
    for block in blocks:
        segment = values[int(block["start_frame"]):int(block["stop_frame"])]
        if source and plan["alignment_mode"] == "physical_lag_grid":
            embedded = _embed_physical(
                segment,
                int(plan["width_frames"]),
                float(plan["target_dt_s"]),
                float(plan["source_dt_s"]),
            )
        else:
            embedded = _embed_frames(segment, int(plan["width_frames"]), delayembed_batch)
        expected = int(plan["width_frames"]) + 1
        if embedded.shape[0] != expected:
            raise ValueError(
                f"time block produced {embedded.shape[0]} windows; frozen count is {expected}"
            )
        pieces.append(embedded)
    if not pieces:
        raise ValueError("frozen design selected no training blocks")
    return np.concatenate(pieces, axis=0)


def _common_phase_surrogate(values: np.ndarray, seed: int) -> np.ndarray:
    spectrum = np.fft.rfft(values, axis=0)
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=spectrum.shape[0])
    phases[0] = 0.0
    if values.shape[0] % 2 == 0:
        phases[-1] = 0.0
    surrogate = np.fft.irfft(spectrum * np.exp(1j * phases[:, None]), n=values.shape[0], axis=0)
    return np.ascontiguousarray(surrogate, dtype=np.float64)


def _save_basis(
    path: Path,
    coefficients: np.ndarray,
    channel_names: list[str],
    plan: dict[str, Any],
    *,
    basis_kind: str,
    seed: int,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        coefficients=coefficients,
        channel_names=np.asarray(channel_names, dtype="U"),
        width_frames=np.asarray(plan["width_frames"], dtype=np.int64),
        components=np.asarray(coefficients.shape[0], dtype=np.int64),
        basis_kind=np.asarray(basis_kind),
        alignment_mode=np.asarray(plan["alignment_mode"]),
        target_dt_s=np.asarray(plan["target_dt_s"], dtype=np.float64),
        source_dt_s=np.asarray(plan["source_dt_s"], dtype=np.float64),
        seed=np.asarray(seed, dtype=np.int64),
    )
    return _sha256(path)


def _subspace_geometry(first: np.ndarray, second: np.ndarray) -> dict[str, Any]:
    first_flat = first.reshape(first.shape[0], -1)
    second_flat = second.reshape(second.shape[0], -1)
    if first_flat.shape != second_flat.shape:
        return {"status": "feature_shape_mismatch"}
    _, _, first_right = np.linalg.svd(first_flat, full_matrices=False)
    _, _, second_right = np.linalg.svd(second_flat, full_matrices=False)
    cosines = np.linalg.svd(first_right @ second_right.T, compute_uv=False)
    cosines = np.clip(cosines, 0.0, 1.0)
    angles = np.degrees(np.arccos(cosines))
    return {
        "status": "descriptive_no_acceptance_threshold_frozen",
        "principal_cosines": [float(value) for value in cosines],
        "principal_angles_degrees": [float(value) for value in angles],
        "maximum_principal_angle_degrees": float(np.max(angles)),
        "mean_squared_cosine_overlap": float(np.mean(cosines * cosines)),
    }


def _fit_attempt(
    audit: dict[str, Any],
    checkpoint: Any,
    *,
    plan: dict[str, Any],
    representation: str,
    fold: int | None,
    seed: int,
    embedded: np.ndarray,
    basis_kind: str,
    basis_path: Path,
    channel_names: list[str],
    rica_module: Any,
    project: Any,
    parameters: dict[str, Any],
    attempt_index: int,
    null_draw: int | None = None,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    attempt: dict[str, Any] = {
        "attempt_index": attempt_index,
        "target_subject": plan["target_subject"],
        "source_subject": plan["source_subject"],
        "width_frames": plan["width_frames"],
        "alignment_mode": plan["alignment_mode"],
        "representation": representation,
        "basis_kind": basis_kind,
        "fold": fold,
        "seed": seed,
        "null_draw": null_draw,
        "training_window_count": int(embedded.shape[0]),
        "shared_channel_count": len(channel_names),
        "status": "started",
    }
    audit["fit_attempts"].append(attempt)
    checkpoint()
    coefficients = None
    optimizer = None
    try:
        coefficients, optimizer = _capture_rica_fit(
            embedded,
            components=int(parameters["components"]),
            seed=seed,
            lambda_=float(parameters["lambda"]),
            max_iter=int(parameters["max_iter"]),
            tol=float(parameters["tolerance"]),
            rica_module=rica_module,
        )
        basis_sha256 = _save_basis(
            basis_path,
            coefficients,
            channel_names,
            plan,
            basis_kind=basis_kind,
            seed=seed,
        )
        attempt.update({
            "status": "fit_returned",
            "basis_path": str(basis_path),
            "basis_sha256": basis_sha256,
            "optimizer": optimizer,
        })
        checkpoint()
        diagnostics = _fit_diagnostics(
            coefficients, optimizer, embedded, project, parameters
        )
        attempt.update({"status": "fit_completed", "diagnostics": diagnostics})
        checkpoint()
        return coefficients, diagnostics
    except Exception as error:
        attempt.update({
            "status": "fit_or_diagnostic_failed",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        })
        if optimizer is not None:
            attempt["optimizer"] = optimizer
        if basis_path.exists():
            attempt.setdefault("basis_path", str(basis_path))
            attempt.setdefault("basis_sha256", _sha256(basis_path))
        checkpoint()
        return None, None


def _score(embedded: np.ndarray, coefficients: np.ndarray, project: Any) -> dict[str, Any]:
    return _projection_metrics(
        embedded,
        coefficients,
        project,
        rtol=PROJECT_RTOL,
        atol=PROJECT_ATOL,
    )


def _run_fit(args: argparse.Namespace) -> None:
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".sha256").exists():
        raise FileExistsError(f"C0v2.1b report or digest already exists; refusing a retry: {args.output}")
    if args.basis_dir.exists() and any(args.basis_dir.iterdir()):
        raise FileExistsError(f"C0v2.1b basis directory is nonempty; refusing a retry: {args.basis_dir}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "magi_c0v2_1b_generalization_protocol_v2" or manifest.get("status") != "frozen_for_fit":
        raise ValueError("C0v2.1b protocol is not frozen")
    manifest_digest = _check_digest(
        args.manifest,
        args.manifest.with_suffix(args.manifest.suffix + ".sha256"),
    )
    if _sha256(Path(__file__)) != manifest["runner_script_sha256"]:
        raise ValueError("C0v2.1b runner changed after the prefit freeze")
    shared_runner = Path(__file__).with_name("audit_c0v2_1_single_source.py")
    if _sha256(shared_runner) != manifest["shared_c0v2_1_runner_sha256"]:
        raise ValueError("C0v2.1 helper runner changed after the prefit freeze")
    if _sha256(args.c0v1_report) != manifest["c0v1_report_sha256"]:
        raise ValueError("C0v1 report changed after the C0v2.1b freeze")
    if _sha256(args.v21_manifest) != manifest["c0v2_1_source_manifest_sha256"]:
        raise ValueError("C0v2.1 source manifest changed after the C0v2.1b freeze")
    if _sha256(args.v21_report) != manifest["c0v2_1_report_sha256"]:
        raise ValueError("C0v2.1 report changed after the C0v2.1b freeze")

    c0, records_by_sample = _load_records(args.c0v1_report)
    used_sample_ids = {
        str(entry["sample_id"]) for entry in manifest["input_provenance"]
    }
    input_records = [records_by_sample[sample_id] for sample_id in sorted(used_sample_ids, key=_numeric_key)]
    for record in input_records:
        _validate_record_files(record)
    provenance = manifest["input_provenance"]
    for record, frozen in zip(input_records, provenance):
        if str(record["sample_id"]) != frozen["sample_id"]:
            raise ValueError("input provenance ordering differs from the frozen manifest")

    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import _rica, delayembed_batch, project

    tderica_hashes = {
        name: _sha256(tderica_root / "tderica" / name)
        for name in ("_decompose.py", "_project.py", "_rica.py", "_tde.py")
    }
    if tderica_hashes != manifest["tderica_source_files_sha256"]:
        raise ValueError("TDE-RICA source changed after the prefit protocol freeze")
    audit: dict[str, Any] = {
        "schema": "magi_c0v2_1b_generalization_audit_v1",
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_manifest_path": str(args.manifest),
        "protocol_manifest_sha256": manifest_digest,
        "c0v1_report_sha256": manifest["c0v1_report_sha256"],
        "c0v1_status_preserved": c0["status"],
        "c0v2_1_source_manifest_sha256": manifest["c0v2_1_source_manifest_sha256"],
        "c0v2_1_report_sha256": manifest["c0v2_1_report_sha256"],
        "runner_script_sha256": manifest["runner_script_sha256"],
        "shared_c0v2_1_runner_sha256": manifest["shared_c0v2_1_runner_sha256"],
        "source_selection_frozen_before_any_rica_fit_or_test_score": True,
        "c0v2_1b_protocol_frozen_before_any_fit_or_score": True,
        "tderica_source_path": str(tderica_root),
        "tderica_source_files_sha256": tderica_hashes,
        "input_provenance": provenance,
        "fit_prefix_only": True,
        "calibration_values_loaded": False,
        "test_values_loaded": False,
        "calibration_or_test_scores_computed": False,
        "prediction_models_fitted": False,
        "expected_fit_attempt_count": int(manifest["expected_total_rica_fit_count"]),
        "fit_attempts": [],
        "target_width_results": [],
        "target_summaries": [],
        "primary_summary": None,
        "null_summary": None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint() -> None:
        audit["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(args.output, audit)

    _atomic_json(args.output, audit)
    attempt_index = 0
    parameters = manifest["parameters"]
    primary_target_summaries = []
    for plan in manifest["target_plans"]:
        target_record = records_by_sample[plan["target_sample_id"]]
        source_record = records_by_sample[plan["source_sample_id"]]
        channel_names = list(plan["shared_channel_names"])
        target_values = _fit_values(target_record, channel_names)
        source_values = _fit_values(source_record, channel_names)
        width = int(plan["width_frames"])
        target_holdout_embeds = []
        target_training_embeds = []
        for fold in plan["folds"]:
            start = int(fold["start_frame"])
            stop = int(fold["stop_frame"])
            heldout = _embed_frames(target_values[start:stop], width, delayembed_batch)
            if heldout.shape[0] != int(fold["heldout_window_count"]):
                raise ValueError("held-out window count differs from the frozen protocol")
            target_holdout_embeds.append(heldout)
            target_training_embeds.append(_embed_blocks(
                target_values,
                fold["selected_target_training_blocks"],
                plan,
                delayembed_batch,
            ))
        source_training_embedded = _embed_blocks(
            source_values,
            plan["selected_source_training_blocks"],
            plan,
            delayembed_batch,
            source=True,
        )
        expected_windows = int(plan["training_windows_per_fit"])
        if source_training_embedded.shape[0] != expected_windows or any(
            embedded.shape[0] != expected_windows for embedded in target_training_embeds
        ):
            raise ValueError("source and target effective training-window counts are not equal")
        all_target_heldout = np.concatenate(target_holdout_embeds, axis=0)

        pair_result: dict[str, Any] = {
            "target_subject": plan["target_subject"],
            "source_subject": plan["source_subject"],
            "width_frames": width,
            "alignment_mode": plan["alignment_mode"],
            "target_dt_s": plan["target_dt_s"],
            "source_dt_s": plan["source_dt_s"],
            "relative_dt_difference_source_over_target": plan["relative_dt_difference_source_over_target"],
            "target_physical_support_s": plan["target_physical_support_s"],
            "source_physical_support_s": plan["source_physical_support_s"],
            "shared_channel_names": channel_names,
            "training_window_count_per_fit": expected_windows,
            "heldout_fit_prefix_window_count": int(all_target_heldout.shape[0]),
            "fold_results": [],
            "seed_stability": {},
            "random_subspace_null": {},
            "covariance_preserving_null": {},
            "status": "running",
        }
        source_coefficients_by_seed: dict[int, np.ndarray] = {}
        source_optimizer_by_seed: dict[int, dict[str, Any]] = {}
        source_fold_scores: dict[int, dict[int, dict[str, Any]]] = {}
        for seed in SEEDS:
            attempt_index += 1
            source_path = args.basis_dir / (
                f"target_{plan['target_subject']}_source_{plan['source_subject']}"
                f"_width_{width}_single_source_seed_{seed}.npz"
            )
            coefficients, diagnostics = _fit_attempt(
                audit,
                checkpoint,
                plan=plan,
                representation="single_source",
                fold=None,
                seed=seed,
                embedded=source_training_embedded,
                basis_kind="single_source",
                basis_path=source_path,
                channel_names=channel_names,
                rica_module=_rica,
                project=project,
                parameters=parameters,
                attempt_index=attempt_index,
            )
            if coefficients is None or diagnostics is None:
                continue
            source_coefficients_by_seed[seed] = coefficients
            source_optimizer_by_seed[seed] = diagnostics["optimizer"]
            source_fold_scores[seed] = {}
            for fold_plan, heldout_embedded in zip(plan["folds"], target_holdout_embeds):
                try:
                    score = _score(heldout_embedded, coefficients, project)
                    source_fold_scores[seed][int(fold_plan["fold"])] = score
                except Exception as error:
                    source_fold_scores[seed][int(fold_plan["fold"])] = {
                        "status": "projection_failed",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    }

        individual_coefficients_by_fold_seed: dict[tuple[int, int], np.ndarray] = {}
        individual_fold_scores: dict[int, dict[int, dict[str, Any]]] = {}
        for fold_plan, training_embedded, heldout_embedded in zip(
            plan["folds"], target_training_embeds, target_holdout_embeds
        ):
            fold_id = int(fold_plan["fold"])
            individual_fold_scores[fold_id] = {}
            for seed in SEEDS:
                attempt_index += 1
                individual_path = args.basis_dir / (
                    f"target_{plan['target_subject']}_source_{plan['source_subject']}"
                    f"_width_{width}_fold_{fold_id}_individual_seed_{seed}.npz"
                )
                coefficients, diagnostics = _fit_attempt(
                    audit,
                    checkpoint,
                    plan=plan,
                    representation="individual",
                    fold=fold_id,
                    seed=seed,
                    embedded=training_embedded,
                    basis_kind="individual",
                    basis_path=individual_path,
                    channel_names=channel_names,
                    rica_module=_rica,
                    project=project,
                    parameters=parameters,
                    attempt_index=attempt_index,
                )
                if coefficients is None or diagnostics is None:
                    continue
                individual_coefficients_by_fold_seed[(fold_id, seed)] = coefficients
                try:
                    individual_fold_scores[fold_id][seed] = _score(
                        heldout_embedded, coefficients, project
                    )
                except Exception as error:
                    individual_fold_scores[fold_id][seed] = {
                        "status": "projection_failed",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    }

        delta_records = []
        for fold_plan in plan["folds"]:
            fold_id = int(fold_plan["fold"])
            seed_records = []
            for seed in SEEDS:
                individual_score = individual_fold_scores.get(fold_id, {}).get(seed)
                source_score = source_fold_scores.get(seed, {}).get(fold_id)
                delta = None
                if (
                    individual_score is not None
                    and source_score is not None
                    and isinstance(individual_score.get("projection_energy_retention_fraction"), (int, float))
                    and isinstance(source_score.get("projection_energy_retention_fraction"), (int, float))
                ):
                    delta = float(
                        individual_score["projection_energy_retention_fraction"]
                        - source_score["projection_energy_retention_fraction"]
                    )
                    delta_records.append(delta)
                geometry = None
                individual_basis = individual_coefficients_by_fold_seed.get((fold_id, seed))
                source_basis = source_coefficients_by_seed.get(seed)
                if individual_basis is not None and source_basis is not None:
                    geometry = _paired_representation_diagnostics(individual_basis, source_basis)
                seed_records.append({
                    "seed": seed,
                    "individual_target_energy": individual_score,
                    "single_source_target_energy": source_score,
                    "delta_r_individual_minus_transfer": delta,
                    "principal_angle_spectrum": geometry,
                })
            pair_result["fold_results"].append({
                "fold": fold_id,
                "heldout_fit_frame_range": [fold_plan["start_frame"], fold_plan["stop_frame"]],
                "heldout_fit_window_count": fold_plan["heldout_window_count"],
                "target_training_block_count": len(fold_plan["selected_target_training_blocks"]),
                "source_training_block_count": len(plan["selected_source_training_blocks"]),
                "effective_training_window_count_per_representation": expected_windows,
                "seed_results": seed_records,
            })
        individual_energy_values = [
            float(row["individual_target_energy"]["projection_energy_retention_fraction"])
            for fold in pair_result["fold_results"] for row in fold["seed_results"]
            if row["individual_target_energy"] is not None
            and isinstance(row["individual_target_energy"].get("projection_energy_retention_fraction"), (int, float))
        ]
        source_energy_values = [
            float(row["single_source_target_energy"]["projection_energy_retention_fraction"])
            for fold in pair_result["fold_results"] for row in fold["seed_results"]
            if row["single_source_target_energy"] is not None
            and isinstance(row["single_source_target_energy"].get("projection_energy_retention_fraction"), (int, float))
        ]
        pair_result["individual_target_energy_summary"] = _numeric_summary(individual_energy_values)
        pair_result["single_source_target_energy_summary"] = _numeric_summary(source_energy_values)
        pair_result["delta_r_j"] = float(np.mean(delta_records)) if delta_records else None
        pair_result["delta_r_summary_over_fold_seed_repeats"] = _numeric_summary(delta_records)
        pair_result["principal_angle_spectrum_complete"] = all(
            row["principal_angle_spectrum"] is not None
            and row["principal_angle_spectrum"].get("status") == "descriptive_no_acceptance_threshold_frozen"
            for fold in pair_result["fold_results"] for row in fold["seed_results"]
        )

        source_seed_pairs = []
        for first_seed, second_seed in itertools.combinations(SEEDS, 2):
            first = source_coefficients_by_seed.get(first_seed)
            second = source_coefficients_by_seed.get(second_seed)
            if first is not None and second is not None:
                source_seed_pairs.append({
                    "seed_pair": [first_seed, second_seed],
                    **_subspace_geometry(first, second),
                })
        individual_seed_pairs = []
        for fold_plan in plan["folds"]:
            fold_id = int(fold_plan["fold"])
            for first_seed, second_seed in itertools.combinations(SEEDS, 2):
                first = individual_coefficients_by_fold_seed.get((fold_id, first_seed))
                second = individual_coefficients_by_fold_seed.get((fold_id, second_seed))
                if first is not None and second is not None:
                    individual_seed_pairs.append({
                        "fold": fold_id,
                        "seed_pair": [first_seed, second_seed],
                        **_subspace_geometry(first, second),
                    })
        pair_result["seed_stability"] = {
            "individual_pairwise_subspaces": individual_seed_pairs,
            "single_source_pairwise_subspaces": source_seed_pairs,
            "individual_mean_overlap": _numeric_summary([
                item["mean_squared_cosine_overlap"] for item in individual_seed_pairs
                if "mean_squared_cosine_overlap" in item
            ]),
            "single_source_mean_overlap": _numeric_summary([
                item["mean_squared_cosine_overlap"] for item in source_seed_pairs
                if "mean_squared_cosine_overlap" in item
            ]),
        }

        phase_null_values = []
        for draw in range(PHASE_NULL_DRAWS):
            phase_seed = PHASE_NULL_SEED_BASE + int(plan["target_subject"]) * 100 + width + draw
            surrogate = _common_phase_surrogate(source_values, phase_seed)
            null_embedded = _embed_blocks(
                surrogate,
                plan["selected_source_training_blocks"],
                plan,
                delayembed_batch,
                source=True,
            )
            attempt_index += 1
            null_path = args.basis_dir / (
                f"target_{plan['target_subject']}_source_{plan['source_subject']}"
                f"_width_{width}_covariance_null_{draw:02d}.npz"
            )
            null_coefficients, null_diagnostics = _fit_attempt(
                audit,
                checkpoint,
                plan=plan,
                representation="covariance_preserving_null",
                fold=None,
                seed=NULL_OPTIMIZER_SEED,
                embedded=null_embedded,
                basis_kind="common_phase_randomized_source",
                basis_path=null_path,
                channel_names=channel_names,
                rica_module=_rica,
                project=project,
                parameters=parameters,
                attempt_index=attempt_index,
                null_draw=draw,
            )
            if null_coefficients is None or null_diagnostics is None:
                phase_null_values.append({"draw": draw, "status": "fit_failed"})
                continue
            try:
                score = _score(all_target_heldout, null_coefficients, project)
                phase_null_values.append({
                    "draw": draw,
                    "phase_seed": phase_seed,
                    "optimizer_seed": NULL_OPTIMIZER_SEED,
                    "projection_energy_retention_fraction": score["projection_energy_retention_fraction"],
                    "projection_api_matches_direct_lstsq": score["tderica_project_matches_direct_lstsq"],
                    "source_cross_spectrum_preserved": True,
                })
            except Exception as error:
                phase_null_values.append({
                    "draw": draw,
                    "status": "projection_failed",
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                })
        phase_energy = [
            float(item["projection_energy_retention_fraction"])
            for item in phase_null_values
            if isinstance(item.get("projection_energy_retention_fraction"), (int, float))
        ]
        pair_result["covariance_preserving_null"] = {
            "method": "common-phase Fourier surrogate preserving source cross-spectrum",
            "draws": phase_null_values,
            "energy_summary": _numeric_summary(phase_energy),
            "empirical_quantiles_05_50_95": (
                [float(value) for value in np.quantile(phase_energy, [0.05, 0.5, 0.95])]
                if phase_energy else None
            ),
        }

        random_rng = np.random.default_rng(
            RANDOM_SUBSPACE_SEED_BASE + int(plan["target_subject"]) * 100 + width
        )
        feature_count = width * len(channel_names)
        random_subspace_values = []
        for draw in range(RANDOM_SUBSPACE_DRAWS):
            gaussian = random_rng.standard_normal((int(parameters["components"]), feature_count))
            orthonormal_columns, _ = np.linalg.qr(gaussian.T, mode="reduced")
            coefficients = orthonormal_columns.T.reshape(
                int(parameters["components"]), width, len(channel_names)
            )
            try:
                score = _score(all_target_heldout, coefficients, project)
                random_subspace_values.append({
                    "draw": draw,
                    "projection_energy_retention_fraction": score["projection_energy_retention_fraction"],
                    "projection_api_matches_direct_lstsq": score["tderica_project_matches_direct_lstsq"],
                })
            except Exception as error:
                random_subspace_values.append({
                    "draw": draw,
                    "status": "projection_failed",
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                })
        random_energy = [
            float(item["projection_energy_retention_fraction"])
            for item in random_subspace_values
            if isinstance(item.get("projection_energy_retention_fraction"), (int, float))
        ]
        pair_result["random_subspace_null"] = {
            "method": "Haar rank-14 row spaces in the matched TDE feature coordinates",
            "draw_seed": RANDOM_SUBSPACE_SEED_BASE + int(plan["target_subject"]) * 100 + width,
            "draws": random_subspace_values,
            "energy_summary": _numeric_summary(random_energy),
            "empirical_quantiles_05_50_95": (
                [float(value) for value in np.quantile(random_energy, [0.05, 0.5, 0.95])]
                if random_energy else None
            ),
        }
        pair_result["null_draws_complete"] = (
            len(phase_energy) == PHASE_NULL_DRAWS
            and len(random_energy) == RANDOM_SUBSPACE_DRAWS
        )
        pair_result["paired_heldout_scores_complete"] = (
            len(delta_records) == FOLDS * len(SEEDS)
        )
        pair_result["status"] = (
            "completed_descriptive_metrics"
            if pair_result["principal_angle_spectrum_complete"]
            and pair_result["paired_heldout_scores_complete"]
            and pair_result["null_draws_complete"]
            else "completed_with_missing_fit_or_score"
        )
        audit["target_width_results"].append(pair_result)
        checkpoint()
        if plan["target_subject"] in manifest["primary_targets"]:
            primary_target_summaries.append({
                "target_subject": plan["target_subject"],
                "width_frames": width,
                "delta_r_j": pair_result["delta_r_j"],
                "individual_target_energy_mean": pair_result["individual_target_energy_summary"]["mean"],
                "single_source_target_energy_mean": pair_result["single_source_target_energy_summary"]["mean"],
                "mean_squared_cosine_overlap": _numeric_summary([
                    row["principal_angle_spectrum"]["mean_squared_cosine_overlap"]
                    for fold in pair_result["fold_results"] for row in fold["seed_results"]
                    if row["principal_angle_spectrum"] is not None
                ])["mean"],
            })
        del target_values, source_values, target_holdout_embeds, target_training_embeds
        del source_training_embedded, all_target_heldout

    audit["target_summaries"] = primary_target_summaries
    primary_summary_by_width = {}
    for width in WIDTHS:
        width_records = [
            float(item["delta_r_j"])
            for item in primary_target_summaries
            if item["width_frames"] == width and isinstance(item["delta_r_j"], (int, float))
        ]
        primary_summary_by_width[str(width)] = _numeric_summary(width_records)
    audit["primary_summary"] = {
        "primary_subjects_2_to_8_equal_weighted_delta_r_by_width": primary_summary_by_width,
        "subject_1_physical_time_sensitivity_delta_r_by_width": [
            {"width_frames": item["width_frames"], "delta_r_j": item["delta_r_j"]}
            for item in audit["target_width_results"] if item["target_subject"] == "1"
        ],
        "interpretation": "descriptive only; folds and seeds are repeated fits, not independent animals",
    }
    all_phase_null = [
        float(draw["projection_energy_retention_fraction"])
        for result in audit["target_width_results"]
        for draw in result["covariance_preserving_null"]["draws"]
        if isinstance(draw.get("projection_energy_retention_fraction"), (int, float))
    ]
    all_random_null = [
        float(draw["projection_energy_retention_fraction"])
        for result in audit["target_width_results"]
        for draw in result["random_subspace_null"]["draws"]
        if isinstance(draw.get("projection_energy_retention_fraction"), (int, float))
    ]
    audit["null_summary"] = {
        "covariance_preserving_energy": _numeric_summary(all_phase_null),
        "random_subspace_energy": _numeric_summary(all_random_null),
        "nulls_are_descriptive_only": True,
    }
    attempts = audit["fit_attempts"]
    completed = [attempt for attempt in attempts if attempt["status"] == "fit_completed"]
    failed = [attempt for attempt in attempts if attempt["status"] != "fit_completed"]
    audit["summary"] = {
        "fit_attempt_count": len(attempts),
        "expected_fit_attempt_count": audit["expected_fit_attempt_count"],
        "successful_fit_count": len(completed),
        "failed_fit_count": len(failed),
        "optimizer_success_count": sum(
            bool(attempt.get("diagnostics", {}).get("optimizer", {}).get("success"))
            for attempt in completed
        ),
        "numeric_gate_pass_count": sum(
            bool(attempt.get("diagnostics", {}).get("numeric_gates_pass"))
            for attempt in completed
        ),
        "all_numeric_gates_pass": len(completed) == len(attempts) and all(
            bool(attempt.get("diagnostics", {}).get("numeric_gates_pass")) for attempt in completed
        ),
        "all_optimizers_success": len(completed) == len(attempts) and all(
            bool(attempt.get("diagnostics", {}).get("optimizer", {}).get("success"))
            for attempt in completed
        ),
        "target_width_plan_count": len(audit["target_width_results"]),
        "all_target_width_metrics_complete": all(
            result["status"] == "completed_descriptive_metrics"
            for result in audit["target_width_results"]
        ),
        "delta_r_acceptance_threshold": None,
        "c0_3_or_c0_4_authorized": False,
    }
    audit["status"] = (
        "completed_all_frozen_attempts_passed_numeric_gates"
        if len(attempts) == audit["expected_fit_attempt_count"]
        and not failed
        and audit["summary"]["all_numeric_gates_pass"]
        and audit["summary"]["all_optimizers_success"]
        and audit["summary"]["all_target_width_metrics_complete"]
        else "completed_or_incomplete_with_fit_or_gate_failures"
    )
    audit["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    report_digest = _sha256(args.output)
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(
        f"{report_digest}  {args.output.name}\n", encoding="utf-8"
    )
    print(f"C0v2.1b audit: {args.output}")
    print(
        f"status={audit['status']} fits={len(attempts)}/{audit['expected_fit_attempt_count']} "
        f"successful={len(completed)} failed={len(failed)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "fit"), required=True)
    parser.add_argument("--c0v1-report", type=Path, default=C0V1_REPORT)
    parser.add_argument("--v21-manifest", type=Path, default=C0V21_MANIFEST)
    parser.add_argument("--v21-report", type=Path, default=C0V21_REPORT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--basis-dir", type=Path, default=DEFAULT_BASIS_DIR)
    args = parser.parse_args()
    if args.phase == "freeze":
        _freeze(args)
    else:
        _run_fit(args)


if __name__ == "__main__":
    main()

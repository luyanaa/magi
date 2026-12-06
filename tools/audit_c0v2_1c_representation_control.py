#!/usr/bin/env python3
"""Freeze and run the C0v2.1c PCA-versus-RICA representation control."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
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
    _fit_values,
    _projection_metrics,
    _sha256,
)
from tools.audit_c0v2_1b_generalization import (  # noqa: E402
    _embed_blocks,
    _embed_frames,
    _load_records,
)

C0V1_REPORT = ROOT / "results/closure/c0/c0_data_feasibility.json"
PRIOR_MANIFEST = ROOT / "results/closure/c0/c0v2_1b_protocol_v2.json"
PRIOR_REPORT = ROOT / "results/closure/c0/c0v2_1b_generalization_audit.json"
DEFAULT_MANIFEST = ROOT / "results/closure/c0/c0v2_1c_protocol.json"
DEFAULT_REPORT = ROOT / "results/closure/c0/c0v2_1c_representation_control_audit.json"
DEFAULT_BASIS_DIR = ROOT / "results/closure/c0/c0v2_1c_bases"
PROJECT_RTOL = 1e-10
PROJECT_ATOL = 1e-12
PCA_RANK_TOL = 1e-10
ORTHONORMAL_TOL = 1e-8


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )


def _check_digest(path: Path, expected: str, label: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"{label} digest changed: expected {expected}, got {actual}")


def _check_sidecar(path: Path) -> str:
    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not sidecar.is_file():
        raise FileNotFoundError(f"missing SHA-256 sidecar: {sidecar}")
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    actual = _sha256(path)
    if expected != actual:
        raise ValueError(f"sidecar digest mismatch for {path}")
    return actual


def _prior_basis_records(report: dict[str, Any]) -> list[dict[str, Any]]:
    attempts = report.get("fit_attempts", [])
    records = [
        {"path": item["basis_path"], "sha256": item["basis_sha256"]}
        for item in attempts
        if item.get("basis_path") and item.get("basis_sha256")
    ]
    if len(records) != 800 or len({item["path"] for item in records}) != 800:
        raise ValueError("C0v2.1b must retain 800 unique hashed basis files")
    return sorted(records, key=lambda item: item["path"])


def _validate_inputs(prior_manifest: dict[str, Any]) -> None:
    for item in prior_manifest["input_provenance"]:
        for path_key, hash_key in (
            ("calcium_path", "calcium_sha256"),
            ("channel_ids_path", "channel_ids_sha256"),
        ):
            _check_digest(Path(item[path_key]), item[hash_key], path_key)
        if item.get("calcium_mask_path"):
            _check_digest(
                Path(item["calcium_mask_path"]),
                item["calcium_mask_sha256"],
                "calcium_mask_path",
            )


def _validate_prior(manifest_path: Path, report_path: Path) -> tuple[dict[str, Any], dict[str, Any], str, str, list[dict[str, Any]]]:
    manifest_digest = _check_sidecar(manifest_path)
    report_digest = _check_sidecar(report_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "magi_c0v2_1b_generalization_protocol_v2":
        raise ValueError("C0v2.1c requires the authoritative C0v2.1b protocol v2")
    if report.get("schema") != "magi_c0v2_1b_generalization_audit_v1":
        raise ValueError("unexpected C0v2.1b report schema")
    if report.get("protocol_manifest_sha256") != manifest_digest:
        raise ValueError("C0v2.1b report does not match the frozen protocol")
    if report.get("status") != "completed_all_frozen_attempts_passed_numeric_gates":
        raise ValueError("C0v2.1b baseline is incomplete or failed its numeric gates")
    if report.get("summary", {}).get("all_optimizers_success") is not True:
        raise ValueError("C0v2.1b baseline contains optimizer failures")
    if report.get("summary", {}).get("all_numeric_gates_pass") is not True:
        raise ValueError("C0v2.1b baseline contains numeric-gate failures")
    if report.get("calibration_values_loaded") or report.get("test_values_loaded"):
        raise ValueError("C0v2.1b baseline indicates calibration/test values were loaded")
    if report.get("calibration_or_test_scores_computed") or report.get("prediction_models_fitted"):
        raise ValueError("C0v2.1b baseline indicates excluded downstream work")
    if len(report.get("target_width_results", [])) != 16:
        raise ValueError("C0v2.1b baseline does not contain all 16 target/width results")
    _check_digest(C0V1_REPORT, manifest["c0v1_report_sha256"], "C0.0/C0v1 status source")
    _check_digest(
        ROOT / "results/closure/c0/c0v2_1_source_manifest.json",
        manifest["c0v2_1_source_manifest_sha256"],
        "C0v2.1 source manifest",
    )
    _check_digest(
        ROOT / "results/closure/c0/c0v2_1_single_source_audit.json",
        manifest["c0v2_1_report_sha256"],
        "C0v2.1 report",
    )
    _check_digest(Path(__file__).with_name("audit_c0v2_1_single_source.py"), manifest["shared_c0v2_1_runner_sha256"], "shared C0v2.1 helper")
    _check_digest(Path(__file__).with_name("audit_c0v2_1b_generalization.py"), manifest["runner_script_sha256"], "C0v2.1b runner")
    _validate_inputs(manifest)
    basis_records = _prior_basis_records(report)
    for item in basis_records:
        _check_digest(Path(item["path"]), item["sha256"], "C0v2.1b basis")
    tderica_root = Path(report["tderica_source_path"])
    tderica_hashes = report["tderica_source_files_sha256"]
    for name, digest in tderica_hashes.items():
        _check_digest(tderica_root / "tderica" / name, digest, f"TDE-RICA {name}")
    return manifest, report, manifest_digest, report_digest, basis_records


def _basis_inventory_digest(records: list[dict[str, Any]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _freeze(args: argparse.Namespace) -> None:
    for path in (args.manifest, args.manifest.with_suffix(args.manifest.suffix + ".sha256")):
        if path.exists():
            raise FileExistsError(f"C0v2.1c manifest already exists: {path}")
    prior, report, prior_manifest_sha, prior_report_sha, basis_records = _validate_prior(
        args.prior_manifest, args.prior_report
    )
    tderica_hashes = report["tderica_source_files_sha256"]
    input_provenance = prior["input_provenance"]
    frozen = {
        "schema": "magi_c0v2_1c_representation_control_protocol_v1",
        "status": "frozen_for_pca_fit_and_score",
        "created_at_utc": _utc_now(),
        "analysis_scope": "controlled second-order/PCA versus RICA representation comparison on C0v2.1b held-out fit-prefix blocks only",
        "prior_protocol_path": str(args.prior_manifest),
        "prior_protocol_sha256": prior_manifest_sha,
        "prior_report_path": str(args.prior_report),
        "prior_report_sha256": prior_report_sha,
        "prior_runner_sha256": report["runner_script_sha256"],
        "shared_c0v2_1_runner_sha256": report["shared_c0v2_1_runner_sha256"],
        "runner_script_sha256": _sha256(Path(__file__)),
        "tderica_source_path": report["tderica_source_path"],
        "tderica_source_files_sha256": tderica_hashes,
        "c0v1_status_source_sha256": prior["c0v1_report_sha256"],
        "c0v2_1_source_manifest_sha256": prior["c0v2_1_source_manifest_sha256"],
        "c0v2_1_report_sha256": prior["c0v2_1_report_sha256"],
        "input_provenance": input_provenance,
        "prior_basis_file_count": len(basis_records),
        "prior_basis_inventory_sha256": _basis_inventory_digest(basis_records),
        "design": {
            "target_source_pairs": "reuse the eight C0v2.1b frozen target/source pairs and identical ordered shared channels",
            "widths_frames": [30, 120],
            "split_and_windows": "reuse C0v2.1b five blocked fit-prefix folds, L-1 raw-frame embargo, deterministic selected source/target blocks, and exact equalized training-window counts; no re-selection",
            "physical_time": "reuse target-1/source-6 interpolation onto target physical lag grid and native target frame lags for targets 2-8",
            "pca_fit": "standard rank-14 PCA from the top 14 right singular vectors of the mean-centered selected training TDE windows; source PCA uses selected source blocks, target PCA is fit separately on each fold's selected target blocks; save the fit mean and singular values",
            "score_windows": "score source PCA, target PCA, source RICA, target RICA, and covariance-preserving-null RICA on identical held-out target fit-prefix windows per fold",
            "energy_metric": "R = ||X P||_F^2 / ||X||_F^2 using the C0v2.1b projection convention; report raw scores and scores after subtracting the fold's target-training mean from every evaluated basis input",
            "primary_contrasts": {
                "delta_pca": "target-PCA R minus source-PCA R, averaged equally over five held-out folds",
                "delta_rica": "target-RICA R minus source-RICA R from the frozen C0v2.1b five-seed/fold scores, averaged equally over folds and seeds",
                "delta_extra": "delta_rica minus delta_pca; descriptive contrast, not a causal decomposition or inferential test"
            },
            "covariance_preserving_null": "reuse the 20 source phase-surrogate RICA bases per target/width from C0v2.1b; do not refit RICA",
            "pca_fit_count": 96,
            "new_rica_fit_count": 0,
            "pca_numeric_gates": {
                "rank": 14,
                "relative_singular_value_tolerance": PCA_RANK_TOL,
                "orthonormality_max_abs_error": ORTHONORMAL_TOL,
                "projection_api_rtol": PROJECT_RTOL,
                "projection_api_atol": PROJECT_ATOL
            },
            "inference": "descriptive only; fold/seed scores are repeated measures, not independent animals; no p-values or acceptance thresholds",
            "excluded": ["calibration values", "test values", "calibration/test scores", "prediction models"]
        },
        "execution": {
            "fit_or_score_started": False,
            "expected_new_pca_fit_count": 96,
            "expected_new_rica_fit_count": 0,
            "report_path": str(args.output),
            "basis_dir": str(args.basis_dir)
        }
    }
    _write_json(args.manifest, frozen)
    print(f"C0v2.1c protocol: {args.manifest}")
    print(f"sha256={_sha256(args.manifest)}")


def _fit_pca(embedded: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x = embedded.reshape(embedded.shape[0], -1)
    mean = x.mean(axis=0)
    centered = x - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if len(singular_values) < 14 or not np.isfinite(singular_values).all():
        raise ValueError("PCA returned fewer than 14 finite singular values")
    scale = max(float(singular_values[0]), np.finfo(np.float64).tiny)
    relative = singular_values / scale
    rank = int(np.count_nonzero(relative[:14] > PCA_RANK_TOL))
    components_flat = vt[:14]
    orth_error = float(np.max(np.abs(components_flat @ components_flat.T - np.eye(14))))
    if rank != 14:
        raise ValueError(f"PCA numerical rank {rank}, expected 14")
    if not np.isfinite(orth_error) or orth_error > ORTHONORMAL_TOL:
        raise ValueError(f"PCA orthonormality error {orth_error} exceeds gate")
    components = components_flat.reshape(14, embedded.shape[1], embedded.shape[2])
    diagnostics = {
        "component_rank": rank,
        "relative_singular_values": [float(value) for value in relative[:14]],
        "orthonormality_max_abs_error": orth_error,
        "numeric_gates_pass": True,
    }
    return components, mean, diagnostics


def _score_pair(
    embedded: np.ndarray,
    coefficients: np.ndarray,
    target_training_mean: np.ndarray,
    project: Any,
) -> dict[str, Any]:
    width, channel_count = embedded.shape[1], embedded.shape[2]
    centered = embedded - target_training_mean.reshape(1, width, channel_count)
    raw_metrics = _projection_metrics(
        embedded, coefficients, project, rtol=PROJECT_RTOL, atol=PROJECT_ATOL
    )
    centered_metrics = _projection_metrics(
        centered, coefficients, project, rtol=PROJECT_RTOL, atol=PROJECT_ATOL
    )
    return {"raw": raw_metrics, "target_mean_centered": centered_metrics}


def _load_basis(attempt: dict[str, Any], plan: dict[str, Any]) -> np.ndarray:
    path = Path(attempt["basis_path"])
    if _sha256(path) != attempt["basis_sha256"]:
        raise ValueError(f"baseline basis hash changed: {path}")
    with np.load(path, allow_pickle=False) as data:
        coefficients = np.asarray(data["coefficients"], dtype=np.float64)
        names = [str(value) for value in data["channel_names"].tolist()]
        width = int(data["width_frames"])
    if names != plan["shared_channel_names"] or width != int(plan["width_frames"]):
        raise ValueError(f"baseline basis coordinates differ from frozen plan: {path}")
    if coefficients.shape != (14, width, len(names)) or not np.isfinite(coefficients).all():
        raise ValueError(f"baseline basis shape or values invalid: {path}")
    return coefficients


def _write_pca_basis(
    path: Path,
    coefficients: np.ndarray,
    mean: np.ndarray,
    singular_values: list[float],
    plan: dict[str, Any],
    kind: str,
    fold: int | None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        coefficients=coefficients,
        training_mean=mean,
        relative_singular_values=np.asarray(singular_values, dtype=np.float64),
        channel_names=np.asarray(plan["shared_channel_names"], dtype="U"),
        width_frames=np.asarray(plan["width_frames"], dtype=np.int64),
        components=np.asarray(14, dtype=np.int64),
        target_subject=np.asarray(plan["target_subject"]),
        source_subject=np.asarray(plan["source_subject"]),
        basis_kind=np.asarray(kind),
        fold=np.asarray(-1 if fold is None else fold, dtype=np.int64),
        alignment_mode=np.asarray(plan["alignment_mode"]),
    )
    return _sha256(path)


def _baseline_attempts(report: dict[str, Any]) -> dict[tuple[Any, ...], dict[str, Any]]:
    result = {}
    for attempt in report["fit_attempts"]:
        key = (
            str(attempt["target_subject"]), int(attempt["width_frames"]),
            attempt["representation"], attempt.get("seed"), attempt.get("fold"),
            attempt.get("null_draw"),
        )
        if key in result:
            raise ValueError(f"duplicate C0v2.1b fit attempt key: {key}")
        result[key] = attempt
    return result


def _finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite score in C0v2.1c")
    return number


def _run_fit(args: argparse.Namespace) -> None:
    if args.output.exists() or args.output.with_suffix(args.output.suffix + ".sha256").exists():
        raise FileExistsError(f"C0v2.1c report exists; refusing a retry: {args.output}")
    if args.basis_dir.exists() and any(args.basis_dir.iterdir()):
        raise FileExistsError(f"C0v2.1c basis directory is nonempty; refusing a retry: {args.basis_dir}")
    manifest_digest = _check_sidecar(args.manifest)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "magi_c0v2_1c_representation_control_protocol_v1" or manifest.get("status") != "frozen_for_pca_fit_and_score":
        raise ValueError("C0v2.1c protocol is not frozen")
    if _sha256(Path(__file__)) != manifest["runner_script_sha256"]:
        raise ValueError("C0v2.1c runner changed after prefit freeze")
    prior, prior_report, prior_manifest_digest, prior_report_digest, basis_records = _validate_prior(
        Path(manifest["prior_protocol_path"]), Path(manifest["prior_report_path"])
    )
    if prior_manifest_digest != manifest["prior_protocol_sha256"] or prior_report_digest != manifest["prior_report_sha256"]:
        raise ValueError("C0v2.1b baseline changed after C0v2.1c freeze")
    if _basis_inventory_digest(basis_records) != manifest["prior_basis_inventory_sha256"]:
        raise ValueError("C0v2.1b basis inventory changed after C0v2.1c freeze")
    if manifest["prior_runner_sha256"] != prior_report["runner_script_sha256"]:
        raise ValueError("C0v2.1b runner reference mismatch")
    if len(prior["target_plans"]) != 16 or len(prior_report["target_width_results"]) != 16:
        raise ValueError("C0v2.1c requires all 16 C0v2.1b plans and results")
    tderica_root = Path(manifest["tderica_source_path"])
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import delayembed_batch, project  # noqa: E402

    c0_report, records_by_sample = _load_records(C0V1_REPORT)
    del c0_report
    attempts_by_key = _baseline_attempts(prior_report)
    pair_results_by_key = {
        (str(item["target_subject"]), int(item["width_frames"])): item
        for item in prior_report["target_width_results"]
    }
    audit: dict[str, Any] = {
        "schema": "magi_c0v2_1c_representation_control_audit",
        "status": "running",
        "started_at_utc": _utc_now(),
        "protocol_manifest_path": str(args.manifest),
        "protocol_manifest_sha256": manifest_digest,
        "prior_protocol_sha256": manifest["prior_protocol_sha256"],
        "prior_report_sha256": manifest["prior_report_sha256"],
        "runner_script_sha256": manifest["runner_script_sha256"],
        "fit_prefix_only": True,
        "calibration_values_loaded": False,
        "test_values_loaded": False,
        "calibration_or_test_scores_computed": False,
        "prediction_models_fitted": False,
        "pca_fit_attempts": [],
        "target_width_results": [],
        "input_provenance": manifest["input_provenance"],
        "prior_basis_file_count": manifest["prior_basis_file_count"],
        "prior_basis_inventory_sha256": manifest["prior_basis_inventory_sha256"],
    }

    def checkpoint() -> None:
        audit["updated_at_utc"] = _utc_now()
        _write_json(args.output, audit)

    checkpoint()
    try:
        for plan in prior["target_plans"]:
            target = str(plan["target_subject"])
            source = str(plan["source_subject"])
            width = int(plan["width_frames"])
            channels = list(plan["shared_channel_names"])
            target_values = _fit_values(records_by_sample[str(plan["target_sample_id"])], channels)
            source_values = _fit_values(records_by_sample[str(plan["source_sample_id"])], channels)
            source_training = _embed_blocks(
                source_values, plan["selected_source_training_blocks"], plan, delayembed_batch, source=True
            )
            expected_training_windows = int(plan["training_windows_per_fit"])
            if source_training.shape[0] != expected_training_windows:
                raise ValueError("source PCA training-window count differs from the frozen equalized plan")
            source_components, source_mean, source_diag = _fit_pca(source_training)
            source_path = args.basis_dir / f"target_{target}_source_{source}_width_{width}_source_pca.npz"
            source_hash = _write_pca_basis(
                source_path, source_components, source_mean, source_diag["relative_singular_values"], plan, "source_pca", None
            )
            source_attempt = {
                "target_subject": target, "source_subject": source, "width_frames": width,
                "basis_kind": "source_pca", "fold": None, "basis_path": str(source_path),
                "basis_sha256": source_hash, "training_window_count": int(source_training.shape[0]),
                "diagnostics": source_diag, "status": "fit_completed",
            }
            audit["pca_fit_attempts"].append(source_attempt)
            checkpoint()
            pair_prior = pair_results_by_key[(target, width)]
            pair_result: dict[str, Any] = {
                "target_subject": target, "source_subject": source, "width_frames": width,
                "alignment_mode": plan["alignment_mode"],
                "source_training_window_count": int(source_training.shape[0]),
                "target_training_window_count_per_fold": int(plan["training_windows_per_fit"]),
                "fold_results": [], "covariance_preserving_null": [],
                "prior_c0v2_1b_delta_r": pair_prior["delta_r_summary_over_fold_seed_repeats"],
            }
            target_means_by_fold: dict[int, np.ndarray] = {}
            heldout_by_fold: dict[int, np.ndarray] = {}
            pca_by_fold: dict[int, dict[str, Any]] = {}
            for fold_plan in plan["folds"]:
                fold = int(fold_plan["fold"])
                target_training = _embed_blocks(
                    target_values, fold_plan["selected_target_training_blocks"], plan, delayembed_batch
                )
                if target_training.shape[0] != expected_training_windows:
                    raise ValueError("target PCA training-window count differs from the frozen equalized plan")
                target_components, target_mean, target_diag = _fit_pca(target_training)
                target_path = args.basis_dir / f"target_{target}_source_{source}_width_{width}_fold_{fold}_target_pca.npz"
                target_hash = _write_pca_basis(
                    target_path, target_components, target_mean, target_diag["relative_singular_values"], plan, "target_pca", fold
                )
                target_attempt = {
                    "target_subject": target, "source_subject": source, "width_frames": width,
                    "basis_kind": "target_pca", "fold": fold, "basis_path": str(target_path),
                    "basis_sha256": target_hash, "training_window_count": int(target_training.shape[0]),
                    "diagnostics": target_diag, "status": "fit_completed",
                }
                audit["pca_fit_attempts"].append(target_attempt)
                checkpoint()
                heldout = _embed_frames(
                    target_values[int(fold_plan["start_frame"]):int(fold_plan["stop_frame"])],
                    width, delayembed_batch,
                )
                if heldout.shape[0] != int(fold_plan["heldout_window_count"]):
                    raise ValueError("held-out fit-prefix window count differs from frozen C0v2.1b plan")
                target_means_by_fold[fold] = target_mean
                heldout_by_fold[fold] = heldout
                pca_by_fold[fold] = {
                    "source_pca": _score_pair(heldout, source_components, target_mean, project),
                    "target_pca": _score_pair(heldout, target_components, target_mean, project),
                    "target_pca_basis_sha256": target_hash,
                }
            fold_prior_by_id = {int(item["fold"]): item for item in pair_prior["fold_results"]}
            for fold_plan in plan["folds"]:
                fold = int(fold_plan["fold"])
                heldout = heldout_by_fold[fold]
                target_mean = target_means_by_fold[fold]
                pca_scores = pca_by_fold[fold]
                seed_scores = []
                fold_prior = fold_prior_by_id[fold]
                for seed_row in fold_prior["seed_results"]:
                    seed = int(seed_row["seed"])
                    target_attempt = attempts_by_key[(target, width, "individual", seed, fold, None)]
                    source_attempt = attempts_by_key[(target, width, "single_source", seed, None, None)]
                    expected_training_windows = int(plan["training_windows_per_fit"])
                    if (
                        int(target_attempt["training_window_count"]) != expected_training_windows
                        or int(source_attempt["training_window_count"]) != expected_training_windows
                    ):
                        raise ValueError("C0v2.1b RICA basis training-window count differs from the frozen plan")
                    target_basis = _load_basis(target_attempt, plan)
                    source_basis = _load_basis(source_attempt, plan)
                    target_score = _score_pair(heldout, target_basis, target_mean, project)
                    source_score = _score_pair(heldout, source_basis, target_mean, project)
                    old_target_raw = float(seed_row["individual_target_energy"]["projection_energy_retention_fraction"])
                    old_source_raw = float(seed_row["single_source_target_energy"]["projection_energy_retention_fraction"])
                    if not math.isclose(target_score["raw"]["projection_energy_retention_fraction"], old_target_raw, rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError("recomputed target RICA score differs from sealed C0v2.1b score")
                    if not math.isclose(source_score["raw"]["projection_energy_retention_fraction"], old_source_raw, rel_tol=1e-10, abs_tol=1e-12):
                        raise ValueError("recomputed source RICA score differs from sealed C0v2.1b score")
                    seed_scores.append({
                        "seed": seed,
                        "target_rica": target_score,
                        "source_rica": source_score,
                        "delta_rica_raw": _finite_float(target_score["raw"]["projection_energy_retention_fraction"] - source_score["raw"]["projection_energy_retention_fraction"]),
                        "delta_rica_target_mean_centered": _finite_float(target_score["target_mean_centered"]["projection_energy_retention_fraction"] - source_score["target_mean_centered"]["projection_energy_retention_fraction"]),
                        "prior_delta_rica_raw": float(seed_row["delta_r_individual_minus_transfer"]),
                    })
                pair_result["fold_results"].append({
                    "fold": fold,
                    "heldout_window_count": int(heldout.shape[0]),
                    "equalized_training_window_count_per_representation": int(plan["training_windows_per_fit"]),
                    "source_pca": pca_scores["source_pca"],
                    "target_pca": pca_scores["target_pca"],
                    "source_pca_basis_sha256": source_hash,
                    "target_pca_basis_sha256": pca_scores["target_pca_basis_sha256"],
                    "delta_pca_raw": _finite_float(pca_scores["target_pca"]["raw"]["projection_energy_retention_fraction"] - pca_scores["source_pca"]["raw"]["projection_energy_retention_fraction"]),
                    "delta_pca_target_mean_centered": _finite_float(pca_scores["target_pca"]["target_mean_centered"]["projection_energy_retention_fraction"] - pca_scores["source_pca"]["target_mean_centered"]["projection_energy_retention_fraction"]),
                    "seed_results": seed_scores,
                })
            all_heldout = np.concatenate([heldout_by_fold[index] for index in sorted(heldout_by_fold)], axis=0)
            all_centered = np.concatenate([
                heldout_by_fold[index] - target_means_by_fold[index].reshape(1, width, len(channels))
                for index in sorted(heldout_by_fold)
            ], axis=0)
            null_draws = pair_prior["covariance_preserving_null"]["draws"]
            for draw_row in null_draws:
                draw = int(draw_row["draw"])
                null_optimizer_seed = int(prior["design"]["covariance_preserving_null"]["optimizer_seed"])
                null_attempt = attempts_by_key[(target, width, "covariance_preserving_null", null_optimizer_seed, None, draw)]
                null_basis = _load_basis(null_attempt, plan)
                raw = _projection_metrics(all_heldout, null_basis, project, rtol=PROJECT_RTOL, atol=PROJECT_ATOL)
                centered = _projection_metrics(all_centered, null_basis, project, rtol=PROJECT_RTOL, atol=PROJECT_ATOL)
                prior_raw = float(draw_row["projection_energy_retention_fraction"])
                if not math.isclose(raw["projection_energy_retention_fraction"], prior_raw, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("recomputed phase-null score differs from sealed C0v2.1b score")
                if int(null_attempt["training_window_count"]) != int(plan["training_windows_per_fit"]):
                    raise ValueError("C0v2.1b phase-null basis training-window count differs from the frozen plan")
                pair_result["covariance_preserving_null"].append({
                    "draw": draw,
                    "basis_sha256": null_attempt["basis_sha256"],
                    "source_cross_spectrum_preserved": bool(draw_row["source_cross_spectrum_preserved"]),
                    "raw": raw,
                    "target_mean_centered": centered,
                })
            audit["target_width_results"].append(pair_result)
            checkpoint()
            del target_values, source_values, source_training, target_means_by_fold, heldout_by_fold

        all_pca_attempts = audit["pca_fit_attempts"]
        def pair_deltas(centered: bool, kind: str) -> dict[str, dict[str, float]]:
            result = {}
            for width in (30, 120):
                target_means = []
                for pair in audit["target_width_results"]:
                    if pair["width_frames"] != width or int(pair["target_subject"]) not in range(2, 9):
                        continue
                    fold_values = []
                    for fold in pair["fold_results"]:
                        if kind == "pca":
                            key = "delta_pca_target_mean_centered" if centered else "delta_pca_raw"
                            fold_values.append(float(fold[key]))
                        else:
                            key = "delta_rica_target_mean_centered" if centered else "delta_rica_raw"
                            fold_values.extend(float(seed[key]) for seed in fold["seed_results"])
                    target_means.append(sum(fold_values) / len(fold_values))
                result[str(width)] = {
                    "count": len(target_means),
                    "mean": float(sum(target_means) / len(target_means)),
                    "min": float(min(target_means)),
                    "max": float(max(target_means)),
                }
            return result
        pca_raw = pair_deltas(False, "pca")
        pca_centered = pair_deltas(True, "pca")
        rica_raw = pair_deltas(False, "rica")
        rica_centered = pair_deltas(True, "rica")
        rica_score_pair_count = sum(
            len(fold["seed_results"])
            for pair in audit["target_width_results"]
            for fold in pair["fold_results"]
        )
        covariance_null_draw_count = sum(
            len(pair["covariance_preserving_null"])
            for pair in audit["target_width_results"]
        )
        projection_metrics = []
        for pair in audit["target_width_results"]:
            for fold in pair["fold_results"]:
                projection_metrics.extend(fold["source_pca"].values())
                projection_metrics.extend(fold["target_pca"].values())
                for seed in fold["seed_results"]:
                    projection_metrics.extend(seed["target_rica"].values())
                    projection_metrics.extend(seed["source_rica"].values())
            for draw in pair["covariance_preserving_null"]:
                projection_metrics.extend((draw["raw"], draw["target_mean_centered"]))
        expected_rica_score_pairs = sum(
            attempt["representation"] == "individual"
            for attempt in prior_report["fit_attempts"]
        )
        expected_null_draws = sum(
            attempt["representation"] == "covariance_preserving_null"
            for attempt in prior_report["fit_attempts"]
        )
        expected_projection_metric_count = (
            4 * sum(len(plan["folds"]) for plan in prior["target_plans"])
            + 4 * expected_rica_score_pairs
            + 2 * expected_null_draws
        )
        pca_basis_records = sorted(
            (
                {"path": item["basis_path"], "sha256": item["basis_sha256"]}
                for item in all_pca_attempts
            ),
            key=lambda item: item["path"],
        )
        source_pca_fit_count = sum(item["basis_kind"] == "source_pca" for item in all_pca_attempts)
        target_pca_fit_count = sum(item["basis_kind"] == "target_pca" for item in all_pca_attempts)
        expected_source_pca_fit_count = len(prior["target_plans"])
        expected_target_pca_fit_count = sum(len(plan["folds"]) for plan in prior["target_plans"])
        audit["summary"] = {
            "target_width_count": len(audit["target_width_results"]),
            "all_target_width_results_present": len(audit["target_width_results"]) == len(prior["target_plans"]),
            "pca_fit_count": len(all_pca_attempts),
            "source_pca_fit_count": source_pca_fit_count,
            "expected_source_pca_fit_count": expected_source_pca_fit_count,
            "target_pca_fit_count": target_pca_fit_count,
            "expected_target_pca_fit_count": expected_target_pca_fit_count,
            "pca_basis_file_count": len(pca_basis_records),
            "pca_basis_inventory_sha256": _basis_inventory_digest(pca_basis_records),
            "all_pca_fits_passed": (
                len(all_pca_attempts) == int(manifest["design"]["pca_fit_count"])
                and len(pca_basis_records) == len({item["path"] for item in pca_basis_records})
                and source_pca_fit_count == expected_source_pca_fit_count
                and target_pca_fit_count == expected_target_pca_fit_count
                and all(
                    item["status"] == "fit_completed" and item["diagnostics"]["numeric_gates_pass"]
                    for item in all_pca_attempts
                )
            ),
            "reproduced_rica_score_pair_count": rica_score_pair_count,
            "expected_rica_score_pair_count": expected_rica_score_pairs,
            "all_paired_raw_rica_scores_reproduced": rica_score_pair_count == expected_rica_score_pairs,
            "reproduced_covariance_null_draw_count": covariance_null_draw_count,
            "expected_covariance_null_draw_count": expected_null_draws,
            "all_pooled_raw_covariance_null_scores_reproduced": covariance_null_draw_count == expected_null_draws,
            "projection_metric_count": len(projection_metrics),
            "expected_projection_metric_count": expected_projection_metric_count,
            "all_projection_apis_match_direct_lstsq": (
                len(projection_metrics) == expected_projection_metric_count
                and all(item["tderica_project_matches_direct_lstsq"] for item in projection_metrics)
            ),
            "delta_pca_raw_targets_2_to_8_by_width": pca_raw,
            "delta_pca_centered_targets_2_to_8_by_width": pca_centered,
            "delta_rica_raw_targets_2_to_8_by_width": rica_raw,
            "delta_rica_centered_targets_2_to_8_by_width": rica_centered,
            "delta_extra_centered_rica_minus_pca_targets_2_to_8_by_width": {
                str(width): {
                    "mean": rica_centered[str(width)]["mean"] - pca_centered[str(width)]["mean"],
                    "interpretation": "descriptive difference of transfer gaps, not a causal decomposition",
                }
                for width in (30, 120)
            },
            "calibration_values_loaded": False,
            "test_values_loaded": False,
            "calibration_or_test_scores_computed": False,
            "prediction_models_fitted": False,
            "inference": "descriptive only; repeated fold/seed scores are not independent animals",
        }
        summary = audit["summary"]
        audit["status"] = (
            "completed_all_pca_and_projection_gates_passed"
            if (
                summary["all_pca_fits_passed"]
                and summary["all_target_width_results_present"]
                and summary["all_paired_raw_rica_scores_reproduced"]
                and summary["all_pooled_raw_covariance_null_scores_reproduced"]
                and summary["all_projection_apis_match_direct_lstsq"]
            )
            else "completed_with_numeric_or_projection_gate_failures"
        )
        audit["completed_at_utc"] = _utc_now()
        checkpoint()
    except Exception as error:
        audit["status"] = "interrupted_with_retained_failure"
        audit["failure"] = {"type": type(error).__name__, "message": str(error)}
        audit["completed_at_utc"] = _utc_now()
        checkpoint()
        raise
    print(f"C0v2.1c audit: {args.output}")
    print(f"status={audit['status']} PCA_fits={len(audit['pca_fit_attempts'])}/96")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "fit"), required=True)
    parser.add_argument("--prior-manifest", type=Path, default=PRIOR_MANIFEST)
    parser.add_argument("--prior-report", type=Path, default=PRIOR_REPORT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--basis-dir", type=Path, default=DEFAULT_BASIS_DIR)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.phase == "freeze":
        _freeze(args)
    else:
        _run_fit(args)


if __name__ == "__main__":
    main()

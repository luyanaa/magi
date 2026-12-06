#!/usr/bin/env python3
"""Freeze single-source candidates, then run the separate C0v2.1 RICA audit."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
C0V1_REPORT = ROOT / "results" / "closure" / "c0" / "c0_data_feasibility.json"
DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
DEFAULT_MANIFEST = ROOT / "results" / "closure" / "c0" / "c0v2_1_source_manifest.json"
DEFAULT_REPORT = ROOT / "results" / "closure" / "c0" / "c0v2_1_single_source_audit.json"
DEFAULT_BASIS_DIR = ROOT / "results" / "closure" / "c0" / "c0v2_1_bases"
WIDTHS = (30, 120)
N_COMPONENTS = 14
SEED = 42
LAMBDA = 0.001
MAX_ITER = 2000
TOL = 1e-6
PROJECTION_ATOL = 1e-12
PROJECTION_RTOL = 1e-10


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _numeric_key(value: str) -> tuple[int, int, str]:
    try:
        return (0, int(value), value)
    except (TypeError, ValueError):
        return (1, 0, str(value))


def choose_best_eligible_source(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Choose the eligible source with most shared channels, then lowest ID."""
    eligible = [candidate for candidate in candidates if candidate["prefit_gate_pass"]]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda candidate: (
            -int(candidate["shared_channel_count"]),
            _numeric_key(str(candidate["source_subject"])),
        ),
    )


def _frozen_parameters(report: dict[str, Any]) -> dict[str, Any]:
    frozen = report["frozen_protocol"]
    thresholds = frozen["screening_thresholds"]
    pilot = report["pilot_selection"]
    if (
        int(thresholds["minimum_component_rank"]) != N_COMPONENTS
        or int(pilot["seed"]) != SEED
        or tuple(int(width) for width in pilot["widths"]) != WIDTHS
    ):
        raise ValueError("C0v1 basis configuration differs from frozen C0v2.1 settings")
    return {
        "same_protocol_key": pilot["primary_protocol_key"],
        "minimum_shared_channels": int(thresholds["minimum_shared_channels"]),
        "minimum_target_coverage_fraction": float(
            thresholds["minimum_target_channel_coverage_fraction"]
        ),
        "relative_singular_value_tolerance": float(
            thresholds["relative_singular_value_tolerance"]
        ),
        "maximum_gram_condition_number": float(
            thresholds["maximum_gram_condition_number"]
        ),
        "maximum_normal_equation_relative_residual": float(
            thresholds["maximum_normal_equation_relative_residual"]
        ),
        "components": N_COMPONENTS,
        "widths_frames": list(WIDTHS),
        "seed": SEED,
        "lambda": LAMBDA,
        "max_iter": MAX_ITER,
        "tolerance": TOL,
        "whiten": False,
        "subsample": 1,
        "normalization": "supplied processed-calcium values unchanged",
        "split_rule": frozen["split"],
    }


def _candidate_record(record: dict[str, Any]) -> bool:
    return (
        record.get("status") != "missing_required_files"
        and record.get("split") is not None
        and bool(record.get("fit_valid_channels"))
    )


def build_source_manifest(c0_path: Path) -> dict[str, Any]:
    report = json.loads(c0_path.read_text(encoding="utf-8"))
    if report.get("status") != "blocked_no_two_prefit_eligible_same_protocol_subjects":
        raise ValueError("C0v1 status changed; refusing to freeze a C0v2.1 branch silently")
    if "no basis fitting" not in report.get("analysis_scope", ""):
        raise ValueError("C0v1 report no longer describes the frozen no-fit audit")

    parameters = _frozen_parameters(report)
    protocol_key = parameters["same_protocol_key"]
    records = report["data_inventory"]["recordings"]
    protocol_records = [
        record for record in records
        if record.get("protocol_key") == protocol_key and _candidate_record(record)
    ]
    protocol_records.sort(key=lambda record: _numeric_key(str(record["subject"])))
    subjects = [str(record["subject"]) for record in protocol_records]
    if len(subjects) != len(set(subjects)):
        raise ValueError("C0v2.1 requires one eligible recording per primary-protocol subject")
    if not protocol_records:
        raise ValueError("primary protocol contains no fit-split eligible recordings")

    choices = []
    for target in protocol_records:
        target_subject = str(target["subject"])
        target_channels = set(target["fit_valid_channels"])
        candidates = []
        for source in protocol_records:
            source_subject = str(source["subject"])
            if source_subject == target_subject:
                continue
            shared = sorted(target_channels & set(source["fit_valid_channels"]))
            coverage = len(shared) / len(target_channels) if target_channels else 0.0
            candidates.append({
                "source_subject": source_subject,
                "source_sample_id": str(source["sample_id"]),
                "shared_channel_count": len(shared),
                "target_fit_channel_count": len(target_channels),
                "source_fit_channel_count": len(source["fit_valid_channels"]),
                "target_coverage_fraction": coverage,
                "shared_channel_names": shared,
                "prefit_gate_pass": (
                    len(shared) >= parameters["minimum_shared_channels"]
                    and coverage >= parameters["minimum_target_coverage_fraction"]
                ),
            })
        candidates.sort(key=lambda item: _numeric_key(item["source_subject"]))
        selected = choose_best_eligible_source(candidates)
        choices.append({
            "target_subject": target_subject,
            "target_sample_id": str(target["sample_id"]),
            "target_fit_channel_count": len(target_channels),
            "target_fit_prefix_frames": int(target["split"]["fit"][1]),
            "selected_source": selected,
            "eligible_source_count": sum(
                bool(candidate["prefit_gate_pass"]) for candidate in candidates
            ),
            "candidate_sources": candidates,
        })

    eligible_choices = [choice for choice in choices if choice["selected_source"] is not None]
    return {
        "schema": "magi_c0v2_1_source_manifest_v1",
        "status": (
            "frozen_for_fit" if len(eligible_choices) == len(choices)
            else "frozen_with_ineligible_targets"
        ),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_selection_frozen_before_any_rica_fit_or_test_score": True,
        "c0v1_report_path": str(c0_path),
        "c0v1_report_sha256": _sha256(c0_path),
        "c0v1_status_preserved": report["status"],
        "analysis_scope": "C0v2.1 prefit source selection only; no RICA fit or score",
        "parameters": parameters,
        "source_selection_rule": (
            "For each target, among same-protocol non-target recordings passing the "
            "frozen shared-channel and target-coverage gates, maximize the number of "
            "fit-prefix shared channels; ties go to the numerically smallest source Subject ID."
        ),
        "paired_basis_channel_rule": (
            "Both the Individual target basis and the single-source basis use the exact "
            "same lexically ordered shared fit-prefix channel names."
        ),
        "target_observation_layout_use": (
            "Target channel names and fit-prefix observability determine the shared set; "
            "target amplitudes are excluded from the single-source basis objective."
        ),
        "candidate_pair_count": sum(len(choice["candidate_sources"]) for choice in choices),
        "target_count": len(choices),
        "eligible_target_count": len(eligible_choices),
        "choices": choices,
    }


def _check_fresh_outputs(manifest: Path, report: Path, basis_dir: Path) -> None:
    if manifest.exists():
        raise FileExistsError(f"source manifest already exists; refusing to rewrite: {manifest}")
    digest_path = manifest.with_suffix(manifest.suffix + ".sha256")
    if digest_path.exists():
        raise FileExistsError(f"source manifest digest already exists: {digest_path}")
    if report.exists():
        raise FileExistsError(f"fit report already exists; refusing to refit: {report}")
    if basis_dir.exists() and any(basis_dir.iterdir()):
        raise FileExistsError(f"basis output directory is nonempty; refusing to refit: {basis_dir}")


def _freeze(args: argparse.Namespace) -> None:
    _check_fresh_outputs(args.manifest, args.output, args.basis_dir)
    manifest = build_source_manifest(args.c0v1_report)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    digest_path = args.manifest.with_suffix(args.manifest.suffix + ".sha256")
    digest_path.write_text(
        f"{_sha256(args.manifest)}  {args.manifest.name}\n",
        encoding="utf-8",
    )
    print(f"C0v2.1 source manifest: {args.manifest}")
    print(
        f"status={manifest['status']} targets={manifest['target_count']} "
        f"eligible={manifest['eligible_target_count']} "
        f"candidate_pairs={manifest['candidate_pair_count']}"
    )
    for choice in manifest["choices"]:
        source = choice["selected_source"]
        if source is None:
            print(f"target={choice['target_subject']} source=none")
        else:
            print(
                f"target={choice['target_subject']} source={source['source_subject']} "
                f"shared={source['shared_channel_count']} "
                f"coverage={source['target_coverage_fraction']:.6f}"
            )


def _resolve_record_path(record: dict[str, Any], kind: str) -> Path:
    field = {
        "calcium": "calcium",
        "channel_ids": "channel_ids",
        "calcium_mask": "calcium_mask",
    }[kind]
    recorded = Path(record[field]["path"])
    if recorded.is_file():
        return recorded
    sample_id = str(record["sample_id"])
    fallback = {
        "calcium": DEFAULT_DATA_ROOT / "calcium" / f"{sample_id}.npy",
        "channel_ids": DEFAULT_DATA_ROOT / "calcium_ids" / f"{sample_id}.txt",
        "calcium_mask": DEFAULT_DATA_ROOT / "calcium_mask" / f"{sample_id}.npy",
    }[kind]
    return fallback if fallback.is_file() else recorded


def _record_input_paths(record: dict[str, Any]) -> list[tuple[str, Path, str | None]]:
    paths = [
        ("calcium", _resolve_record_path(record, "calcium"), record["file_sha256"]["calcium"]),
        ("channel_ids", _resolve_record_path(record, "channel_ids"), record["file_sha256"]["channel_ids"]),
    ]
    mask = record["calcium_mask"]
    if mask["present"]:
        paths.append((
            "calcium_mask",
            _resolve_record_path(record, "calcium_mask"),
            record["file_sha256"]["calcium_mask"],
        ))
    return paths


def _validate_record_files(record: dict[str, Any]) -> None:
    for kind, path, expected in _record_input_paths(record):
        if not path.is_file():
            raise FileNotFoundError(f"record {record['sample_id']} {kind} input is missing")
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(f"record {record['sample_id']} {kind} input hash differs from C0v1")
    names_path = _resolve_record_path(record, "channel_ids")
    actual_names = [line.strip() for line in names_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if actual_names != record["channel_ids"]["ordered_names"]:
        raise ValueError(f"record {record['sample_id']} ordered channel IDs differ from C0v1")
    if len(actual_names) != int(record["calcium"]["shape"][0]):
        raise ValueError(f"record {record['sample_id']} channel count differs from C0v1")


def _fit_values(record: dict[str, Any], channel_names: list[str]) -> np.ndarray:
    bounds = record["split"]["fit"]
    start, stop = int(bounds[0]), int(bounds[1])
    if start != 0 or stop <= start:
        raise ValueError(f"record {record['sample_id']} does not have the frozen prefix fit split")
    ordered_names = record["channel_ids"]["ordered_names"]
    index_by_name = {name: index for index, name in enumerate(ordered_names)}
    try:
        indices = np.asarray([index_by_name[name] for name in channel_names], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"record {record['sample_id']} is missing a frozen shared channel") from error

    calcium = np.load(
        _resolve_record_path(record, "calcium"),
        mmap_mode="r",
        allow_pickle=False,
    )
    if list(calcium.shape) != record["calcium"]["shape"]:
        raise ValueError(f"record {record['sample_id']} calcium shape differs from C0v1")
    values = calcium[indices, start:stop]
    if record["calcium_mask"]["present"]:
        mask = np.load(
            _resolve_record_path(record, "calcium_mask"),
            mmap_mode="r",
            allow_pickle=False,
        )
        if mask.shape != calcium.shape:
            raise ValueError(f"record {record['sample_id']} calcium mask shape differs from calcium")
        observed = np.asarray(mask[indices, start:stop], dtype=bool)
        if not observed.all():
            raise ValueError(f"record {record['sample_id']} frozen shared channel is unobserved in fit prefix")
    if not np.isfinite(values).all():
        raise ValueError(f"record {record['sample_id']} frozen shared channel is non-finite in fit prefix")
    return np.ascontiguousarray(values.T, dtype=np.float64)


def _embed(train_values: np.ndarray, width: int, delayembed_batch: Any) -> np.ndarray:
    if train_values.ndim != 2 or not np.isfinite(train_values).all():
        raise ValueError("fit values must be a finite (frames, channels) matrix")
    if train_values.shape[0] < width:
        raise ValueError(f"fit prefix has {train_values.shape[0]} frames, shorter than width {width}")
    batch = np.ascontiguousarray(train_values[:, :, None])
    embedded = delayembed_batch(batch, width, n_jobs=1)
    result = embedded[:, :, :, 0]
    if not np.isfinite(result).all():
        raise ValueError("TDE fit-prefix embedding contains non-finite values")
    return result


def _capture_rica_fit(
    embedded: np.ndarray,
    *,
    components: int,
    seed: int,
    lambda_: float,
    max_iter: int,
    tol: float,
    rica_module: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    x = embedded.reshape(embedded.shape[0], -1)
    valid = ~np.any(np.isnan(x), axis=1)
    x_fit = x[valid]
    captured = []
    original_minimize = rica_module.minimize

    def capture_minimize(*args: Any, **kwargs: Any) -> Any:
        result = original_minimize(*args, **kwargs)
        captured.append(result)
        return result

    rica_module.minimize = capture_minimize
    try:
        model = rica_module.RICA(
            n_components=components,
            lambda_=lambda_,
            max_iter=max_iter,
            tol=tol,
            whiten=False,
            random_state=seed,
        ).fit(x_fit)
    finally:
        rica_module.minimize = original_minimize

    if len(captured) != 1:
        raise RuntimeError(f"expected one RICA optimizer result, captured {len(captured)}")
    result = captured[0]
    coefficients = model.components_.reshape(
        components, embedded.shape[1], embedded.shape[2]
    )
    optimizer = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "iterations": int(result.nit),
        "function_evaluations": int(getattr(result, "nfev", 0)),
        "objective": float(result.fun) if np.isfinite(result.fun) else None,
        "gradient_inf_norm": (
            float(np.max(np.abs(result.jac)))
            if getattr(result, "jac", None) is not None and np.isfinite(result.jac).all()
            else None
        ),
    }
    del model, result, captured
    return coefficients, optimizer


def _projection_metrics(
    embedded: np.ndarray,
    coefficients: np.ndarray,
    project: Any,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    x = embedded.reshape(embedded.shape[0], -1)
    c = coefficients.reshape(coefficients.shape[0], -1)
    projected = project(embedded, coefficients)
    reference = np.linalg.lstsq(c.T, x.T, rcond=None)[0].T
    delta = projected - reference
    finite = bool(np.isfinite(projected).all() and np.isfinite(reference).all())
    agreement = finite and bool(np.allclose(projected, reference, rtol=rtol, atol=atol))
    common = {
        "window_count": int(x.shape[0]),
        "tderica_project_matches_direct_lstsq": agreement,
        "projection_api_max_abs_difference": (
            float(np.max(np.abs(delta))) if finite and delta.size else None
        ),
        "projection_api_relative_difference": (
            float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12))
            if finite else None
        ),
        "projection_api_rtol": rtol,
        "projection_api_atol": atol,
    }
    if not agreement:
        return {
            **common,
            "normal_equation_relative_residual": None,
            "relative_reconstruction_residual": None,
            "projection_energy_retention_fraction": None,
            "information_interpretation": (
                "withheld because direct TDE-RICA projection agreement failed"
            ),
        }

    gram = c @ c.T
    right_hand_side = x @ c.T
    normal_residual = projected @ gram - right_hand_side
    normal_relative_value = (
        np.linalg.norm(normal_residual) / max(np.linalg.norm(right_hand_side), 1e-12)
    )
    normal_relative = (
        float(normal_relative_value) if np.isfinite(normal_relative_value) else None
    )
    reconstruction = projected @ c
    input_norm = float(np.linalg.norm(x))
    reconstruction_residual_value = (
        np.linalg.norm(x - reconstruction) / max(input_norm, 1e-12)
    )
    reconstruction_residual = (
        float(reconstruction_residual_value)
        if np.isfinite(reconstruction_residual_value) else None
    )
    energy_fraction_value = (
        np.sum(reconstruction * reconstruction) / max(np.sum(x * x), 1e-24)
    )
    energy_fraction = (
        float(energy_fraction_value) if np.isfinite(energy_fraction_value) else None
    )
    return {
        **common,
        "normal_equation_relative_residual": normal_relative,
        "relative_reconstruction_residual": reconstruction_residual,
        "projection_energy_retention_fraction": energy_fraction,
        "information_interpretation": (
            "linear projection-energy proxy on fit-prefix delay windows; not mutual information"
        ),
    }


def _basis_geometry(coefficients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = coefficients.reshape(coefficients.shape[0], -1)
    _, _, right = np.linalg.svd(flat, full_matrices=False)
    return flat, right.T


def _paired_representation_diagnostics(
    individual: np.ndarray,
    transfer: np.ndarray,
) -> dict[str, Any]:
    individual_flat, individual_space = _basis_geometry(individual)
    transfer_flat, transfer_space = _basis_geometry(transfer)
    if individual_flat.shape != transfer_flat.shape:
        return {
            "status": "unavailable_feature_shape_mismatch",
            "individual_shape": list(individual_flat.shape),
            "transfer_shape": list(transfer_flat.shape),
        }
    correlations = np.linalg.svd(
        individual_space.T @ transfer_space, compute_uv=False
    )
    correlations = np.clip(correlations, 0.0, 1.0)
    angles = np.degrees(np.arccos(correlations))
    return {
        "status": "descriptive_no_acceptance_threshold_frozen",
        "method": "principal angles between rank-14 row spaces in the same ordered TDE feature coordinates",
        "principal_cosines": [float(value) for value in correlations],
        "principal_angles_degrees": [float(value) for value in angles],
        "maximum_principal_angle_degrees": float(np.max(angles)),
        "mean_squared_cosine_overlap": float(np.mean(correlations * correlations)),
        "test_or_calibration_values_used": False,
    }


def _fit_diagnostics(
    coefficients: np.ndarray,
    optimizer: dict[str, Any],
    embedded_fit: np.ndarray,
    project: Any,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    flat = coefficients.reshape(coefficients.shape[0], -1)
    singular = np.linalg.svd(flat, compute_uv=False)
    relative = singular / singular[0] if singular.size and singular[0] > 0 else np.zeros_like(singular)
    rank = int(np.count_nonzero(relative > parameters["relative_singular_value_tolerance"]))
    gram_condition_value = float(np.linalg.cond(flat @ flat.T))
    gram_condition = (
        gram_condition_value if np.isfinite(gram_condition_value) else None
    )
    projection = _projection_metrics(
        embedded_fit,
        coefficients,
        project,
        rtol=PROJECTION_RTOL,
        atol=PROJECTION_ATOL,
    )
    normal_residual = projection["normal_equation_relative_residual"]
    gates = {
        "component_rank": rank == parameters["components"],
        "gram_condition": (
            gram_condition is not None
            and gram_condition <= parameters["maximum_gram_condition_number"]
        ),
        "normal_equation_residual": (
            normal_residual is not None
            and np.isfinite(normal_residual)
            and normal_residual <= parameters["maximum_normal_equation_relative_residual"]
        ),
        "direct_projection_api_agreement": projection["tderica_project_matches_direct_lstsq"],
    }
    return {
        "component_count": int(coefficients.shape[0]),
        "feature_count": int(flat.shape[1]),
        "component_rank": rank,
        "relative_singular_values": [float(value) for value in relative],
        "relative_singular_value_tolerance": parameters["relative_singular_value_tolerance"],
        "gram_condition_number": gram_condition,
        "optimizer": optimizer,
        "fit_prefix_projection": projection,
        "numeric_gates": gates,
        "numeric_gates_pass": all(gates.values()),
        "optimizer_success_required_for_downstream": bool(optimizer["success"]),
    }


def _save_basis(path: Path, coefficients: np.ndarray, channel_names: list[str], width: int) -> str:
    np.savez_compressed(
        path,
        coefficients=coefficients,
        channel_names=np.asarray(channel_names, dtype="U"),
        width_frames=np.asarray(width, dtype=np.int64),
        components=np.asarray(coefficients.shape[0], dtype=np.int64),
    )
    return _sha256(path)


def _run_fit(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"fit report already exists; refusing any retry: {args.output}")
    if args.basis_dir.exists() and any(args.basis_dir.iterdir()):
        raise FileExistsError(f"basis output directory is nonempty; refusing any retry: {args.basis_dir}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema") != "magi_c0v2_1_source_manifest_v1":
        raise ValueError("source manifest schema is not C0v2.1")
    if manifest.get("status") != "frozen_for_fit" or not manifest.get(
        "source_selection_frozen_before_any_rica_fit_or_test_score"
    ):
        raise ValueError("source manifest is not a complete prefit freeze")
    if _sha256(args.c0v1_report) != manifest["c0v1_report_sha256"]:
        raise ValueError("C0v1 report changed after source selection was frozen")
    digest_path = args.manifest.with_suffix(args.manifest.suffix + ".sha256")
    expected_manifest_hash = digest_path.read_text(encoding="utf-8").split()[0]
    actual_manifest_hash = _sha256(args.manifest)
    if actual_manifest_hash != expected_manifest_hash:
        raise ValueError("source manifest differs from its prefit freeze digest")

    c0 = json.loads(args.c0v1_report.read_text(encoding="utf-8"))
    report_records = c0["data_inventory"]["recordings"]
    records_by_sample = {str(record["sample_id"]): record for record in report_records}
    choices = manifest["choices"]
    if any(choice["selected_source"] is None for choice in choices):
        raise ValueError("one or more targets failed the frozen prefit gates")

    used_samples = {
        choice["target_sample_id"] for choice in choices
    } | {
        choice["selected_source"]["source_sample_id"] for choice in choices
    }
    input_records = [records_by_sample[sample_id] for sample_id in sorted(used_samples, key=_numeric_key)]
    for record in input_records:
        _validate_record_files(record)
    input_provenance = [
        {
            "sample_id": str(record["sample_id"]),
            "subject": str(record["subject"]),
            "calcium_path": str(_resolve_record_path(record, "calcium")),
            "calcium_sha256": record["file_sha256"]["calcium"],
            "channel_ids_path": str(_resolve_record_path(record, "channel_ids")),
            "channel_ids_sha256": record["file_sha256"]["channel_ids"],
            "calcium_mask_path": (
                str(_resolve_record_path(record, "calcium_mask"))
                if record["calcium_mask"]["present"] else None
            ),
            "calcium_mask_sha256": record["file_sha256"]["calcium_mask"],
            "fit_range": record["split"]["fit"],
        }
        for record in input_records
    ]

    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import _rica, delayembed_batch, project

    tderica_files = {
        name: _sha256(tderica_root / "tderica" / name)
        for name in ("_decompose.py", "_project.py", "_rica.py", "_tde.py")
    }
    parameters = manifest["parameters"]
    manifest_digest = _sha256(args.manifest)
    args.basis_dir.mkdir(parents=True, exist_ok=True)
    audit: dict[str, Any] = {
        "schema": "magi_c0v2_1_single_source_audit_v1",
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_path": str(args.manifest),
        "source_manifest_sha256": manifest_digest,
        "c0v1_report_path": str(args.c0v1_report),
        "c0v1_report_sha256": manifest["c0v1_report_sha256"],
        "c0v1_status_preserved": manifest["c0v1_status_preserved"],
        "source_selection_frozen_before_any_rica_fit_or_test_score": True,
        "tderica_source_path": str(tderica_root),
        "tderica_source_files_sha256": tderica_files,
        "script_sha256": _sha256(Path(__file__)),
        "parameters": parameters,
        "input_provenance": input_provenance,
        "test_values_loaded": False,
        "test_scores_computed": False,
        "prediction_models_fitted": False,
        "basis_output_dir": str(args.basis_dir),
        "intended_fit_count": len(choices) * len(WIDTHS) * 2,
        "fit_attempts": [],
        "target_pairs": [],
        "downstream_status": {
            "C0v1": "archived_blocked_no_two_prefit_eligible_same_protocol_subjects",
            "C0.3_representation_geometry": "HOLD",
            "C0.4_prediction_comparison": "HOLD",
            "C0.5_C0.6": "HOLD",
            "strict_online_prediction": "blocked_unknown_upstream_smoothing_causality",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    def checkpoint() -> None:
        audit["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        args.output.write_text(
            json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    all_numeric_gates_pass = True
    all_optimizers_success = True
    all_pairs_comparable = True
    for choice in choices:
        target = records_by_sample[choice["target_sample_id"]]
        selected = choice["selected_source"]
        source = records_by_sample[selected["source_sample_id"]]
        channel_names = list(selected["shared_channel_names"])
        target_values = _fit_values(target, channel_names)
        source_values = _fit_values(source, channel_names)

        for width in WIDTHS:
            pair_result: dict[str, Any] = {
                "target_subject": choice["target_subject"],
                "target_sample_id": choice["target_sample_id"],
                "source_subject": selected["source_subject"],
                "source_sample_id": selected["source_sample_id"],
                "width_frames": width,
                "shared_channel_count": len(channel_names),
                "shared_channel_names": channel_names,
                "target_fit_prefix_frames": int(target_values.shape[0]),
                "source_fit_prefix_frames": int(source_values.shape[0]),
                "target_fit_window_count": max(0, int(target_values.shape[0]) - width + 1),
                "source_fit_window_count": max(0, int(source_values.shape[0]) - width + 1),
                "training_window_counts_equalized": False,
                "status": "running",
            }
            target_embedded = None
            coefficients_by_representation: dict[str, np.ndarray] = {}
            for representation, values in (
                ("individual", target_values),
                ("single_source", source_values),
            ):
                attempt: dict[str, Any] = {
                    "target_subject": choice["target_subject"],
                    "target_sample_id": choice["target_sample_id"],
                    "source_subject": selected["source_subject"],
                    "source_sample_id": selected["source_sample_id"],
                    "representation": representation,
                    "basis_fit_subject": (
                        choice["target_subject"] if representation == "individual"
                        else selected["source_subject"]
                    ),
                    "width_frames": width,
                    "components": N_COMPONENTS,
                    "seed": SEED,
                    "fit_prefix_frames": int(values.shape[0]),
                    "fit_window_count": max(0, int(values.shape[0]) - width + 1),
                    "shared_channel_count": len(channel_names),
                    "shared_channel_names": channel_names,
                    "status": "started",
                }
                audit["fit_attempts"].append(attempt)
                checkpoint()
                optimizer = None
                basis_path = None
                try:
                    embedded = _embed(values, width, delayembed_batch)
                    if representation == "individual":
                        target_embedded = embedded
                    coefficients, optimizer = _capture_rica_fit(
                        embedded,
                        components=N_COMPONENTS,
                        seed=SEED,
                        lambda_=LAMBDA,
                        max_iter=MAX_ITER,
                        tol=TOL,
                        rica_module=_rica,
                    )
                    basis_name = (
                        f"target_{choice['target_subject']}_source_{selected['source_subject']}"
                        f"_width_{width}_{representation}.npz"
                    )
                    basis_path = args.basis_dir / basis_name
                    basis_sha = _save_basis(basis_path, coefficients, channel_names, width)
                    attempt.update({
                        "status": "fit_returned",
                        "basis_path": str(basis_path),
                        "basis_sha256": basis_sha,
                        "optimizer": optimizer,
                    })
                    checkpoint()
                    diagnostics = _fit_diagnostics(
                        coefficients, optimizer, embedded, project, parameters
                    )
                    attempt.update({
                        "status": "fit_completed",
                        "diagnostics": diagnostics,
                    })
                    coefficients_by_representation[representation] = coefficients
                    all_numeric_gates_pass &= bool(diagnostics["numeric_gates_pass"])
                    all_optimizers_success &= bool(optimizer["success"])
                except Exception as error:
                    attempt.update({
                        "status": "fit_or_diagnostic_failed",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    })
                    if optimizer is not None:
                        attempt["optimizer"] = optimizer
                    if basis_path is not None:
                        attempt.setdefault("basis_path", str(basis_path))
                    all_numeric_gates_pass = False
                    all_optimizers_success = False
                checkpoint()

            if "individual" in coefficients_by_representation and "single_source" in coefficients_by_representation:
                try:
                    target_projection = {
                        representation: _projection_metrics(
                            target_embedded,
                            coefficients,
                            project,
                            rtol=PROJECTION_RTOL,
                            atol=PROJECTION_ATOL,
                        )
                        for representation, coefficients in coefficients_by_representation.items()
                    }
                    geometry = _paired_representation_diagnostics(
                        coefficients_by_representation["individual"],
                        coefficients_by_representation["single_source"],
                    )
                    pair_result.update({
                        "status": "paired_fit_diagnostics_complete",
                        "target_fit_prefix_projection": target_projection,
                        "representation_comparability": geometry,
                        "representation_comparability_threshold": "not_frozen; descriptive only",
                    })
                    all_pairs_comparable &= (
                        all(
                            item["tderica_project_matches_direct_lstsq"]
                            for item in target_projection.values()
                        )
                        and geometry["status"] == "descriptive_no_acceptance_threshold_frozen"
                    )
                except Exception as error:
                    pair_result.update({
                        "status": "paired_diagnostics_failed",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    })
                    all_pairs_comparable = False
            else:
                pair_result["status"] = "paired_fit_unavailable"
                all_pairs_comparable = False
            audit["target_pairs"].append(pair_result)
            checkpoint()
            del target_embedded, coefficients_by_representation

    attempts = audit["fit_attempts"]
    successful = [attempt for attempt in attempts if attempt["status"] == "fit_completed"]
    failed = [attempt for attempt in attempts if attempt["status"] != "fit_completed"]
    audit["summary"] = {
        "fit_attempt_count": len(attempts),
        "successful_fit_count": len(successful),
        "failed_fit_count": len(failed),
        "numeric_gate_pass_count": sum(
            bool(attempt.get("diagnostics", {}).get("numeric_gates_pass"))
            for attempt in successful
        ),
        "optimizer_success_count": sum(
            bool(attempt.get("diagnostics", {}).get("optimizer", {}).get("success"))
            for attempt in successful
        ),
        "paired_target_width_count": len(audit["target_pairs"]),
        "paired_representation_diagnostics_complete": all_pairs_comparable,
        "all_numeric_gates_pass": all_numeric_gates_pass,
        "all_optimizers_success": all_optimizers_success,
        "representation_geometry_threshold_frozen": False,
        "c0_3_or_c0_4_authorized": False,
    }
    audit["status"] = (
        "completed_all_fit_attempts_passed_numeric_and_optimizer_gates"
        if len(attempts) == audit["intended_fit_count"]
        and not failed and all_numeric_gates_pass and all_optimizers_success and all_pairs_comparable
        else "completed_all_fit_attempts_with_failures_or_gate_failures"
        if len(attempts) == audit["intended_fit_count"]
        else "incomplete_fit_attempts"
    )
    audit["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    print(f"C0v2.1 audit: {args.output}")
    print(
        f"status={audit['status']} fits={len(attempts)}/{audit['intended_fit_count']} "
        f"successful={len(successful)} failed={len(failed)} "
        f"numeric_gates_pass={audit['summary']['numeric_gate_pass_count']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("freeze", "fit"), required=True)
    parser.add_argument("--c0v1-report", type=Path, default=C0V1_REPORT)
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

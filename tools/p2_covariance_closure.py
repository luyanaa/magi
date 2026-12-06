#!/usr/bin/env python3
"""P2-A: covariance weighting, held-out local closure, and scale nulls."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import a4_delay_overlap as a4  # noqa: E402

DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_unified"
DEFAULT_PROTOCOL = ROOT / "results" / "blocker_b" / "p2_a_protocol.json"
DEFAULT_BASIS = ROOT / "results" / "blocker_b" / "g3" / "basis_tderica_train_only.npz"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "p2_a_covariance_closure.json"
SAMPLES = ("toyoshima_salt__14", "toyoshima_salt__15")
WIDTH = 300
DIMENSION = 14


def _trace_cov(value: np.ndarray) -> float:
    if value.ndim != 2 or value.shape[0] < 2:
        raise ValueError("covariance trace requires at least two observation rows")
    centered = value - value.mean(axis=0, keepdims=True)
    return float(np.sum(centered * centered) / (len(value) - 1))


def _support_disjoint(train_origins: np.ndarray, validation_origins: np.ndarray,
                      width: int) -> bool:
    if train_origins.size == 0 or validation_origins.size == 0:
        return False
    return int(train_origins.max()) + width <= int(validation_origins.min())


def _take_rows(width_data: dict[str, np.ndarray], origins: np.ndarray
               ) -> dict[str, np.ndarray]:
    return {key: width_data[key][origins] for key in ("z", "shifted")}


def _fit_operator(datasets: dict[str, dict[str, Any]],
                  origins_by_sample: dict[str, np.ndarray]) -> dict[str, Any]:
    selected = {
        sample_id: {
            WIDTH: _take_rows(datasets[sample_id]["width_data"][WIDTH],
                              origins_by_sample[sample_id])
        }
        for sample_id in SAMPLES
    }
    fitted = a4._fit_shift_map(selected, WIDTH)
    report = fitted["report"]
    rank = int(report["training_design_rank"])
    matrix = fitted["matrix"] if rank == DIMENSION else None
    design = np.concatenate([
        selected[sample_id][WIDTH]["z"] -
        selected[sample_id][WIDTH]["z"].mean(axis=0, keepdims=True)
        for sample_id in SAMPLES
    ], axis=0)
    singular_values = np.linalg.svd(design, compute_uv=False)
    if matrix is not None and not np.all(np.isfinite(matrix)):
        raise FloatingPointError("non-finite fitted shift operator")
    return {
        "matrix": matrix,
        "rank": rank,
        "condition_number": report["training_design_condition_number"],
        "singular_values": singular_values.tolist(),
        "fit_report": report,
        "origins_per_sample": {
            sample_id: int(len(origins_by_sample[sample_id]))
            for sample_id in SAMPLES
        },
    }


def _score(matrix: np.ndarray | None, item: dict[str, Any],
           origins: np.ndarray) -> dict[str, Any] | None:
    if matrix is None:
        return None
    width_data = item["width_data"][WIDTH]
    z = width_data["z"][origins]
    shifted = width_data["shifted"][origins]
    residual = shifted - z @ matrix.T
    target_trace = _trace_cov(shifted)
    residual_trace = _trace_cov(residual)
    return {
        "n_occurrences": int(len(origins)),
        "trace_covariance_shift_target": target_trace,
        "trace_covariance_residual": residual_trace,
        "normalized_weighted_defect": float(
            residual_trace / max(target_trace, np.finfo(float).tiny)
        ),
        "residual_mean_l2": float(np.linalg.norm(residual.mean(axis=0))),
    }


def _gaussian_moment_score(z: np.ndarray, shifted: np.ndarray,
                           matrix: np.ndarray) -> dict[str, float]:
    """Expected quadratic risk for the Gaussian with the empirical [Z,Y] covariance."""
    if len(z) < 2 or z.shape != shifted.shape:
        raise ValueError("invalid projected-pair arrays")
    joint = np.concatenate((z, shifted), axis=1)
    centered = joint - joint.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / (len(joint) - 1)
    residual_map = np.concatenate((-matrix, np.eye(matrix.shape[0])), axis=1)
    expected_residual = float(np.trace(residual_map @ covariance @ residual_map.T))
    target = float(np.trace(covariance[matrix.shape[0]:, matrix.shape[0]:]))
    direct_residual = _trace_cov(shifted - z @ matrix.T)
    return {
        "gaussian_expected_residual_trace": expected_residual,
        "gaussian_expected_target_trace": target,
        "direct_empirical_residual_trace": direct_residual,
        "absolute_identity_error": abs(expected_residual - direct_residual),
    }

def _scalar_scale_null(train_score: dict[str, Any],
                       calibration_score: dict[str, Any]) -> dict[str, float]:
    train_target = float(train_score["trace_covariance_shift_target"])
    calibration_target = float(
        calibration_score["trace_covariance_shift_target"]
    )
    if train_target <= 0.0 or calibration_target <= 0.0:
        raise ValueError("scalar scale null requires positive target covariance")
    scale = calibration_target / train_target
    scaled_residual = float(train_score["trace_covariance_residual"]) * scale
    scaled_target = train_target * scale
    scaled_ratio = scaled_residual / scaled_target
    train_ratio = float(train_score["normalized_weighted_defect"])
    return {
        "target_covariance_scale_factor": scale,
        "scaled_train_residual_trace": scaled_residual,
        "scaled_train_target_trace": scaled_target,
        "scaled_train_normalized_defect": scaled_ratio,
        "train_normalized_defect": train_ratio,
        "calibration_validation_normalized_defect": float(
            calibration_score["normalized_weighted_defect"]
        ),
        "normalized_defect_scale_invariance_error": abs(scaled_ratio - train_ratio),
    }


def _array_fit_summary(fit: dict[str, Any]) -> dict[str, Any]:
    report = fit["fit_report"]
    return {
        "rank": fit["rank"],
        "condition_number": fit["condition_number"],
        "singular_values": fit["singular_values"],
        "origins_per_sample": fit["origins_per_sample"],
        "operator_matrix": fit["matrix"].tolist() if fit["matrix"] is not None else None,
        "rank_deficient_matrix_used": False,
        "fit_centering": report["centering"],
        "in_sample_fit_by_subject": report["per_subject"] if fit["matrix"] is not None else None,
    }


def _load_inputs(data_root: Path, protocol_path: Path,
                 basis_path: Path) -> tuple[dict[str, Any],
                                             dict[str, dict[str, Any]],
                                             dict[str, dict[str, Any]],
                                             dict[str, Any]]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_new_fit":
        raise ValueError("P2-A protocol must be frozen before new fits")
    if tuple(protocol["source_and_projection"]["sample_ids"]) != SAMPLES:
        raise ValueError("P2-A sample scope differs from the runner")
    if a4._sha256_file(basis_path) != protocol["source_and_projection"]["basis_archive_sha256"]:
        raise ValueError("frozen basis archive SHA-256 mismatch")
    with np.load(basis_path, allow_pickle=False) as archive:
        projection = np.asarray(archive["projection"], dtype=np.float64)
        shared_names = tuple(map(str, archive["shared_channel_names"]))
        basis_names = tuple(map(str, archive["basis_names"]))
        coefficients = np.asarray(archive["coefficients"], dtype=np.float64)
    if projection.shape != (WIDTH * len(shared_names), DIMENSION):
        raise ValueError("frozen projection dimensions changed")
    if a4._sha256_array(projection) != protocol["source_and_projection"]["projection_array_sha256"]:
        raise ValueError("frozen projection array SHA-256 mismatch")
    if len(shared_names) != int(protocol["source_and_projection"]["shared_channels"]):
        raise ValueError("frozen shared-channel count changed")

    provenance_path = ROOT / "results" / "blocker_b" / "g3" / "basis_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance["excluded_subjects"] != ["toyoshima_salt::14", "toyoshima_salt::15"]:
        raise ValueError("frozen basis no longer excludes both analysis subjects")
    if tuple(provenance["shared_projection_channel_names"]) != shared_names:
        raise ValueError("frozen basis channel order changed")

    data_root = data_root.resolve()
    with (data_root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    if any(sample_id not in rows for sample_id in SAMPLES):
        raise ValueError("P2-A development sample missing from source manifest")
    transfer = a4._load_transfer_module()
    basis = {"projection": projection, "shared_names": shared_names}
    train: dict[str, dict[str, Any]] = {}
    calibration: dict[str, dict[str, Any]] = {}
    access_log = []
    for sample_id in SAMPLES:
        for split_name, destination in (("train", train), ("calibration", calibration)):
            item = a4._load_split(transfer, data_root, rows, sample_id, split_name, basis)
            destination[sample_id] = item
            access_log.append({
                "sample_id": sample_id,
                "split": split_name,
                "raw_frame_interval_half_open": item["raw_frame_interval_half_open"],
                "source_calcium_path": item["source_calcium_path"],
                "materialized_frames": item["materialized_source_frames"],
                "shared_channels": len(shared_names),
                "test_frames_materialized": False,
                "projection_reconstruction_max_abs_error": item["saved_projection_max_abs_error"],
            })
    assets = {
        "transfer": transfer,
        "projection": projection,
        "shared_names": shared_names,
        "basis_names": basis_names,
        "coefficients_shape": list(coefficients.shape),
        "manifest_sha256": a4._sha256_file(data_root / "manifest.csv"),
        "basis_provenance_sha256": a4._sha256_file(provenance_path),
        "access_log": access_log,
    }
    return protocol, train, calibration, assets


def _scale_counterfactual(item: dict[str, Any], calibration_item: dict[str, Any],
                          projection: np.ndarray, shared_names: tuple[str, ...],
                          transfer: Any, matrix: np.ndarray,
                          validation_origins: np.ndarray) -> dict[str, Any]:
    train_calcium = item["calcium"]
    validation_raw = calibration_item["calcium"][:, int(validation_origins.min()):]
    if validation_raw.shape[1] == 0:
        raise ValueError("empty calibration raw support for scale counterfactual")
    train_sd = np.std(train_calcium, axis=1, ddof=1)
    calibration_sd = np.std(validation_raw, axis=1, ddof=1)
    if np.any(train_sd <= 0) or np.any(calibration_sd <= 0):
        raise ValueError("cannot define diagonal scale gains with zero channel variance")
    gains = calibration_sd / train_sd
    centered_train = train_calcium - train_calcium.mean(axis=1, keepdims=True)
    scaled_calcium = centered_train * gains[:, None]
    z, windows, blocks = a4._project_width(
        transfer, scaled_calcium, shared_names, projection, WIDTH
    )
    shifted = a4._shifted_projection(windows, blocks)
    if len(z) != len(item["width_data"][WIDTH]["z"]):
        raise RuntimeError("scale counterfactual changed occurrence alignment")
    origins = np.arange(len(z), dtype=np.int64)
    scores = _score(matrix, {"width_data": {WIDTH: {"z": z, "shifted": shifted}}}, origins)
    if scores is None:
        raise RuntimeError("rank-valid A_train unexpectedly produced no scale score")
    scores["channel_gains"] = gains.tolist()
    scores["train_channel_sd"] = train_sd.tolist()
    scores["calibration_validation_channel_sd"] = calibration_sd.tolist()
    scores["calibration_validation_raw_frame_interval_within_split"] = [
        int(validation_origins.min()), int(calibration_item["calcium"].shape[1])
    ]
    scores["counterfactual"] = (
        "Train calcium centered and rescaled channelwise to calibration-validation marginal SDs; "
        "fixed B, deterministic shift, and A_train. Descriptive scale-only transformation."
    )
    return scores


def run_analysis(data_root: Path, protocol_path: Path, basis_path: Path,
                 output_path: Path) -> dict[str, Any]:
    protocol, train, calibration, assets = _load_inputs(
        data_root, protocol_path, basis_path
    )
    cal_blocks = protocol["calibration_time_blocks"]
    cal_fit_start, cal_fit_end = map(int, cal_blocks["fit_occurrence_indices_half_open"])
    cal_purge_start, cal_purge_end = map(int, cal_blocks["purged_occurrence_indices_half_open"])
    cal_val_start, cal_val_end = map(int, cal_blocks["validation_occurrence_indices_half_open"])
    train_blocks = protocol["train_block_stability"]
    block_length = int(train_blocks["occurrence_count_per_subject_per_block"])
    block_starts = tuple(map(int, train_blocks["start_indices"]))

    train_origins: dict[str, np.ndarray] = {}
    cal_fit_origins: dict[str, np.ndarray] = {}
    cal_val_origins: dict[str, np.ndarray] = {}
    for sample_id in SAMPLES:
        train_z = train[sample_id]["width_data"][WIDTH]["z"]
        cal_z = calibration[sample_id]["width_data"][WIDTH]["z"]
        if len(train_z) != int(train_blocks["expected_train_occurrences_per_subject"]):
            raise ValueError(f"unexpected train occurrence count for {sample_id}")
        if len(cal_z) != int(cal_blocks["full_width_occurrences_per_subject"]):
            raise ValueError(f"unexpected calibration occurrence count for {sample_id}")
        train_origins[sample_id] = np.arange(len(train_z), dtype=np.int64)
        cal_fit_origins[sample_id] = np.arange(cal_fit_start, cal_fit_end, dtype=np.int64)
        cal_val_origins[sample_id] = np.arange(cal_val_start, cal_val_end, dtype=np.int64)
        if not _support_disjoint(cal_fit_origins[sample_id], cal_val_origins[sample_id], WIDTH):
            raise ValueError("calibration fit and validation windows share source frames")
        if cal_purge_start != cal_fit_end or cal_val_start != cal_purge_end:
            raise ValueError("calibration split is not contiguous around the frozen purge")
        if cal_purge_end - cal_purge_start != WIDTH:
            raise ValueError("calibration purge is not one full embedding width")
        for start in block_starts:
            origins = np.arange(start, start + block_length, dtype=np.int64)
            if len(origins) != block_length or origins[-1] >= len(train_z):
                raise ValueError("train stability block is outside train occurrences")
    for left, right in zip(block_starts, block_starts[1:]):
        if left + block_length - 1 + WIDTH > right:
            raise ValueError("same-regime train blocks share source frames")

    a_train = _fit_operator(
        train, {sample_id: train_origins[sample_id] for sample_id in SAMPLES}
    )
    a_cal = _fit_operator(calibration, cal_fit_origins)
    train_block_fits = [
        _fit_operator(train, {sample_id: np.arange(start, start + block_length,
                                                    dtype=np.int64)
                              for sample_id in SAMPLES})
        for start in block_starts
    ]

    evaluation_segments: dict[str, dict[str, dict[str, Any]]] = {
        "train": train,
        "calibration_validation": calibration,
    }
    evaluation_origins = {
        "train": train_origins,
        "calibration_validation": cal_val_origins,
    }
    operators = {"A_train": a_train, "A_cal": a_cal}
    cross_matrix: dict[str, Any] = {}
    gaussian_null: dict[str, Any] = {}
    scale_null: dict[str, Any] = {}
    for sample_id in SAMPLES:
        cross_matrix[sample_id] = {}
        gaussian_null[sample_id] = {}
        for operator_name, fit in operators.items():
            cross_matrix[sample_id][operator_name] = {}
            for segment_name, datasets in evaluation_segments.items():
                item = datasets[sample_id]
                origins = evaluation_origins[segment_name][sample_id]
                scores = _score(fit["matrix"], item, origins)
                cross_matrix[sample_id][operator_name][segment_name] = scores
                if scores is None:
                    continue
                width_data = item["width_data"][WIDTH]
                z = width_data["z"][origins]
                shifted = width_data["shifted"][origins]
                moment = _gaussian_moment_score(z, shifted, fit["matrix"])
                scores["gaussian_moment_matched"] = moment
                gaussian_null[sample_id].setdefault(operator_name, {})[segment_name] = {
                    "expected_residual_trace": moment["gaussian_expected_residual_trace"],
                    "expected_target_trace": moment["gaussian_expected_target_trace"],
                    "normalized_defect": float(
                        moment["gaussian_expected_residual_trace"] /
                        max(moment["gaussian_expected_target_trace"], np.finfo(float).tiny)
                    ),
                    "direct_identity_error": moment["absolute_identity_error"],
                    "joint_covariance_dimension": int(2 * DIMENSION),
                    "monte_carlo_used": False,
                }
        train_score = cross_matrix[sample_id]["A_train"]["train"]
        cal_score = cross_matrix[sample_id]["A_train"]["calibration_validation"]
        scale_null[sample_id] = (
            _scalar_scale_null(train_score, cal_score)
            if train_score is not None and cal_score is not None else None
        )

    stability = []
    for start, fit in zip(block_starts, train_block_fits):
        matrix = fit["matrix"]
        stability.append({
            "start_occurrence": start,
            "fit": _array_fit_summary(fit),
            "frobenius_distance_to_A_train": (
                float(np.linalg.norm(matrix - a_train["matrix"], ord="fro"))
                if matrix is not None and a_train["matrix"] is not None else None
            ),
            "frobenius_distance_to_A_cal": (
                float(np.linalg.norm(matrix - a_cal["matrix"], ord="fro"))
                if matrix is not None and a_cal["matrix"] is not None else None
            ),
        })
    if a_train["matrix"] is not None and a_cal["matrix"] is not None:
        a_distance = float(np.linalg.norm(a_cal["matrix"] - a_train["matrix"], ord="fro"))
    else:
        a_distance = None
    train_distances = [
        entry["frobenius_distance_to_A_train"] for entry in stability
        if entry["frobenius_distance_to_A_train"] is not None
    ]
    cal_distance_to_train = [
        entry["frobenius_distance_to_A_cal"] for entry in stability
        if entry["frobenius_distance_to_A_cal"] is not None
    ]
    stability_summary = {
        "calibration_vs_full_train_operator_frobenius_distance": a_distance,
        "train_block_distance_to_full_train_min": min(train_distances) if train_distances else None,
        "train_block_distance_to_full_train_median": (
            float(np.median(train_distances)) if train_distances else None
        ),
        "train_block_distance_to_full_train_max": max(train_distances) if train_distances else None,
        "train_block_distance_to_A_cal_min": min(cal_distance_to_train) if cal_distance_to_train else None,
        "train_block_distance_to_A_cal_median": (
            float(np.median(cal_distance_to_train)) if cal_distance_to_train else None
        ),
        "train_block_distance_to_A_cal_max": max(cal_distance_to_train) if cal_distance_to_train else None,
        "calibration_fit_is_within_train_block_distance_range": (
            bool(min(train_distances) <= a_distance <= max(train_distances))
            if train_distances and a_distance is not None else None
        ),
        "interpretation_limit": "Descriptive same-regime temporal block sensitivity only; not an independent-animal variance estimate or formal test.",
    }

    channel_scale = {}
    for sample_id in SAMPLES:
        channel_scale[sample_id] = _scale_counterfactual(
            train[sample_id], calibration[sample_id], assets["projection"],
            assets["shared_names"], assets["transfer"], a_train["matrix"],
            cal_val_origins[sample_id]
        ) if a_train["matrix"] is not None else None
    report = {
        "schema": "magi_p2a_covariance_closure_result_v1",
        "status": "completed_development_only",
        "protocol_sha256": a4._sha256_file(protocol_path),
        "a4_protocol_sha256": a4._sha256_file(ROOT / "results" / "blocker_b" / "a4_p1_protocol.json"),
        "frozen_basis_archive_sha256": a4._sha256_file(basis_path),
        "frozen_projection_array_sha256": a4._sha256_array(assets["projection"]),
        "basis_coefficient_tensor_shape": assets["coefficients_shape"],
        "basis_names": list(assets["basis_names"]),
        "shared_projection_channel_names": list(assets["shared_names"]),
        "source_manifest_sha256": assets["manifest_sha256"],
        "basis_provenance_sha256": assets["basis_provenance_sha256"],
        "biological_n": 2,
        "sample_ids": list(SAMPLES),
        "data_access": {
            "source_origin": "cleandata_smoothened2 supplied preprocessed values; upstream acquisition preprocessing unresolved",
            "access_log": assets["access_log"],
            "test_neural_frames_materialized": False,
            "g3_e_confirmation_arrays_loaded": False,
            "g3_e_confirmation_metrics_used": False,
            "g3_test_npz_loaded": False,
        },
        "operators": {
            "A_train": _array_fit_summary(a_train),
            "A_cal": _array_fit_summary(a_cal),
            "A_cal_fit_occurrence_indices_half_open": [cal_fit_start, cal_fit_end],
            "A_cal_validation_occurrence_indices_half_open": [cal_val_start, cal_val_end],
            "A_cal_purge_occurrence_indices_half_open": [cal_purge_start, cal_purge_end],
            "train_block_fit_sensitivity": stability,
            "same_regime_estimation_stability_summary": stability_summary,
        },
        "cross_covariance_risk_matrix": cross_matrix,
        "gaussian_covariance_shift_null": {
            "fixed_frozen_B_and_deterministic_S": True,
            "joint_covariance": "Empirical covariance of [Z, BSH], dimension 28; sufficient for the linear quadratic risk, avoiding materializing a 3300x3300 covariance.",
            "interpretation": "For a Gaussian with the same joint covariance, the expected quadratic residual is exactly the reported trace. This is a second-moment surrogate, not a temporal-process simulation or a test of Gaussianity.",
            "per_subject_operator_segment": gaussian_null,
        },
        "global_scalar_scale_null": scale_null,
        "diagonal_channel_scale_counterfactual": channel_scale,
        "estimator_limits": {
            "operator_fit": "Common unregularized least squares, pooled across subjects after subject-specific centering; no ridge or projection refit.",
            "A_train_train_score": "In-sample, included only as the requested cross-covariance reference.",
            "A_cal_score": "Fit on an early calibration block; scored on a later block with disjoint source-frame support and a 300-occurrence purge.",
            "dependence": "A 300-frame purge prevents direct raw-window reuse; it does not ensure independence from longer biological/preprocessing autocorrelation. Origin-level rows are not independent replicates.",
            "interpretation": "Operator differences, covariance weighting, and block sensitivity are descriptive; n=2 cannot establish biological mechanism or population effects.",
        },
        "decision_guardrail": "Exploratory P2-A only; does not reopen G3-E endpoints, authorize MAGI integration, or unblock G4.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--basis", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_analysis(args.data_root, args.protocol, args.basis, args.output)
    print(json.dumps({
        "status": report["status"],
        "output": str(args.output),
        "biological_n": report["biological_n"],
        "operator_ranks": {
            name: report["operators"][name]["rank"] for name in ("A_train", "A_cal")
        },
        "test_neural_frames_materialized": report["data_access"]["test_neural_frames_materialized"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

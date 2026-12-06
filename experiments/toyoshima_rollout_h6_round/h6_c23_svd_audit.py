"""Read-only SVD audit of frozen C23 source designs and held-out schedules.

This script reconstructs only the frozen 12-column Iso feature design and
label-free held-out feature matrices. It never refits, reselects, or scores a
model. See the JSON output for replay details and scope limits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

for _thread_var in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c23_equivariant_transfer_card as c23

RESULTS_DIR = ROUND_DIR / "c23_transfer_results"
PROTOCOL_PATH = RESULTS_DIR / "c23_record_transfer_protocol.json"
RESULT_PATH = RESULTS_DIR / "c23_record_transfer_results.json"
PREFLIGHT_PATH = RESULTS_DIR / "c23_eligibility_preflight.json"
OUTPUT_PATH = ROUND_DIR / "c23_svd_audit" / "c23_svd_audit.json"
LOCKED_PROTOCOL_SHA256 = "49e8ecb4838eb7d01b400a57e55adb3e4d72b3cf87c1a5a7f6e069cbe8160e85"
P = 12
HORIZON = 6
N_COORDS = 3
N_STEPS = 6
ROWS_PER_EVENT = N_COORDS * N_STEPS
W24_STEPS = np.asarray((2, 3, 4), dtype=np.int64) - 1
W46_STEPS = np.asarray((4, 5, 6), dtype=np.int64) - 1
COEFFICIENT_ORDER = [
    *(f"target_lag_bin_{i}" for i in range(6)),
    *(f"origin_lag_bin_{i}" for i in range(6)),
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rank_from_singular_values(singular: np.ndarray, shape: tuple[int, int]) -> tuple[int, float]:
    if singular.size == 0 or singular[0] == 0.0:
        return 0, 0.0
    tolerance = float(max(shape) * np.finfo(np.float64).eps * singular[0])
    return int(np.count_nonzero(singular > tolerance)), tolerance


def _matrix_rank(matrix: np.ndarray) -> tuple[int, float, np.ndarray]:
    singular = np.linalg.svd(matrix, compute_uv=False, full_matrices=False)
    rank, tolerance = _rank_from_singular_values(singular, matrix.shape)
    return rank, tolerance, singular


def _weighted_gram(features: np.ndarray) -> np.ndarray:
    n_events = int(features.shape[0])
    if n_events <= 0:
        raise ValueError("source record has no frozen Iso training events")
    return np.einsum("nsdp,nsdq->pq", features, features) / float(n_events * ROWS_PER_EVENT)


def _feature_rows(record: Mapping[str, Any], origins: Sequence[int]) -> np.ndarray:
    if len(origins) == 0:
        return np.empty((0, N_STEPS, N_COORDS, P), dtype=np.float64)
    return np.stack(
        [c23._iso_feature(record, int(origin)) for origin in origins], axis=0
    ).astype(np.float64, copy=False)


def _svd_basis(matrix: np.ndarray) -> dict[str, Any]:
    _, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    rank, rank_tolerance = _rank_from_singular_values(singular, matrix.shape)
    if rank != 6:
        raise ValueError(f"expected rank-6 frozen Iso design, reconstructed rank={rank}")
    vr = vh[:rank].T.copy()
    v0 = vh[rank:].T.copy()
    p_plus = vr @ vr.T
    p_zero = v0 @ v0.T
    p_plus = (p_plus + p_plus.T) * 0.5
    p_zero = (p_zero + p_zero.T) * 0.5
    tie_tolerance = 10.0 * rank_tolerance
    groups: list[list[int]] = []
    start = 0
    for index in range(1, rank):
        if abs(float(singular[index - 1] - singular[index])) > tie_tolerance:
            if index - start > 1:
                groups.append(list(range(start + 1, index + 1)))
            start = index
    if rank - start > 1:
        groups.append(list(range(start + 1, rank + 1)))
    return {
        "singular_values": singular,
        "rank": rank,
        "rank_tolerance": rank_tolerance,
        "tie_tolerance": tie_tolerance,
        "near_degenerate_observed_mode_groups_1_based": groups,
        "observed_basis_nonunique_at_svd_resolution": bool(groups),
        "V_r": vr,
        "V_0": v0,
        "P_plus": p_plus,
        "P_zero": p_zero,
    }


def _projector_distance(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    difference = left - right
    return {
        "spectral_norm": float(np.linalg.norm(difference, ord=2)),
        "frobenius_norm": float(np.linalg.norm(difference, ord="fro")),
    }


def _deletion_stability(
    source_ids: Sequence[str], source_grams: Mapping[str, np.ndarray],
    base_projector: np.ndarray, base_singular: np.ndarray,
) -> dict[str, Any]:
    ranks: list[int] = []
    shifts: list[tuple[float, str]] = []
    angles: list[tuple[float, str]] = []
    for deleted_id in source_ids:
        remaining = [source_grams[source_id] for source_id in source_ids if source_id != deleted_id]
        leave_gram = np.mean(np.stack(remaining), axis=0)
        leave_gram = (leave_gram + leave_gram.T) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(leave_gram)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]
        leave_singular = np.sqrt(np.maximum(eigenvalues, 0.0))
        rank = int(np.linalg.matrix_rank(leave_gram))
        ranks.append(rank)
        compared = min(6, rank)
        if compared:
            shift = float(np.max(np.abs(leave_singular[:compared] - base_singular[:compared]) / base_singular[:compared]))
        else:
            shift = math.inf
        shifts.append((shift, str(deleted_id)))
        if rank == 6:
            leave_vr = eigenvectors[:, :rank]
            leave_projector = leave_vr @ leave_vr.T
            angle = float(np.linalg.norm(base_projector - leave_projector, ord=2))
            angles.append((angle, str(deleted_id)))
    worst_shift = max(shifts, default=(0.0, ""))
    worst_angle = max(angles, default=(0.0, ""))
    return {
        "n_single_source_deletions": len(source_ids),
        "deletion_rank_min": min(ranks) if ranks else None,
        "deletion_rank_max": max(ranks) if ranks else None,
        "rank_6_in_every_deletion": bool(ranks and all(rank == 6 for rank in ranks)),
        "maximum_relative_nonzero_singular_value_shift": worst_shift[0],
        "source_deleted_for_maximum_singular_shift": worst_shift[1],
        "maximum_sin_largest_principal_angle": worst_angle[0] if angles else None,
        "source_deleted_for_maximum_subspace_change": worst_angle[1] if angles else None,
        "principal_angle_measure_defined_for_all_deletions": bool(len(angles) == len(source_ids)),
        "method": "equal-record mean of saved per-source weighted Gram matrices; no fit or lambda reselection",
    }


def _matrix_metrics(matrix: np.ndarray) -> dict[str, Any]:
    if matrix.size == 0:
        return {
            "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "rank": 0,
            "rank_tolerance": 0.0,
            "singular_values": [],
            "operator_norm": 0.0,
        }
    singular = np.linalg.svd(matrix, compute_uv=False, full_matrices=False)
    rank, tolerance = _rank_from_singular_values(singular, matrix.shape)
    return {
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "rank": rank,
        "rank_tolerance": tolerance,
        "singular_values": singular.tolist(),
        "operator_norm": float(singular[0]) if singular.size else 0.0,
    }


def _heldout_matrix(
    record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], steps: np.ndarray,
    expected_count: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    if len(rows) != expected_count:
        raise ValueError(f"reconstructed held-out support mismatch: {len(rows)} != {expected_count}")
    if not rows:
        return np.empty((0, P), dtype=np.float64), []
    event_features = _feature_rows(record, [int(row["test_origin"]) for row in rows])
    selected = event_features[:, steps, :, :].reshape(len(rows) * 9, P)
    matrix = selected / math.sqrt(float(9 * len(rows)))
    axis_exposure = [
        {"coefficient": COEFFICIENT_ORDER[index], "rms_operator_norm": float(np.linalg.norm(matrix[:, index]))}
        for index in range(P)
    ]
    return matrix, axis_exposure


def _heldout_diagnostics(
    matrix: np.ndarray, axis_exposure: list[dict[str, Any]], theta: np.ndarray,
    basis: Mapping[str, Any], sigma: np.ndarray, alpha: float, design: np.ndarray,
) -> dict[str, Any]:
    vr = np.asarray(basis["V_r"], dtype=np.float64)
    v0 = np.asarray(basis["V_0"], dtype=np.float64)
    p_plus = np.asarray(basis["P_plus"], dtype=np.float64)
    r_vr = matrix @ vr
    r_v0 = matrix @ v0
    rv_rank = _matrix_metrics(r_vr)["rank"]
    r0_metrics = _matrix_metrics(r_v0)
    observed_metrics = _matrix_metrics(r_vr)
    r_metrics = _matrix_metrics(matrix)
    observed_norm = float(np.linalg.norm(r_vr, ord=2)) if matrix.size else 0.0
    null_norm = float(np.linalg.norm(r_v0, ord=2)) if matrix.size else 0.0
    ratio = observed_norm / null_norm if null_norm > 0.0 else None
    theta_output = matrix @ theta
    projected_theta = p_plus @ theta
    projected_output = matrix @ projected_theta
    output_error = theta_output - projected_output
    filters = sigma[:6] / (sigma[:6] * sigma[:6] + alpha)
    ridge_jacobian = r_vr @ np.diag(filters)
    source_jacobian_norm = float(np.max((sigma[:6] * sigma[:6]) / (sigma[:6] * sigma[:6] + alpha)))
    return {
        "R_shape": r_metrics["shape"],
        "R_rank": r_metrics["rank"],
        "R_rank_tolerance": r_metrics["rank_tolerance"],
        "R_observed_subspace_rank": rv_rank,
        "R_null_subspace_rank": r0_metrics["rank"],
        "R_times_Vr_operator_norm": observed_norm,
        "R_times_V0_operator_norm": null_norm,
        "observed_to_null_operator_norm_ratio": ratio,
        "R_times_Vr_mode_column_norms": [float(np.linalg.norm(r_vr[:, index])) for index in range(r_vr.shape[1])],
        "R_times_V0_mode_column_norms": [float(np.linalg.norm(r_v0[:, index])) for index in range(r_v0.shape[1])],
        "coordinate_axis_exposure": axis_exposure,
        "saved_theta_output_rms": float(np.linalg.norm(theta_output)),
        "projected_theta_output_rms": float(np.linalg.norm(projected_output)),
        "theta_output_vs_projected_output_difference_rms": float(np.linalg.norm(output_error)),
        "theta_output_vs_projected_output_relative_difference": float(
            np.linalg.norm(output_error) / max(float(np.linalg.norm(theta_output)), np.finfo(np.float64).tiny)
        ),
        "ridge_noise_amplification": {
            "alpha_from_original_12d_trace_scale": float(alpha),
            "per_observed_mode_sigma_over_sigma2_plus_alpha": filters.tolist(),
            "coefficient_jacobian_operator_norm_Vr_filter": float(np.linalg.norm(vr @ np.diag(filters), ord=2)),
            "heldout_prediction_jacobian_operator_norm_R_Vr_filter": float(np.linalg.norm(ridge_jacobian, ord=2)) if matrix.size else 0.0,
            "source_fitted_response_jacobian_operator_norm_X_Vr_filter": source_jacobian_norm,
            "interpretation": "unit normalized source-residual perturbation in observed U_r coordinates; fixed archived lambda and original 12D trace scale",
        },
    }


def _shifted_rows(
    record: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
) -> tuple[list[int], dict[str, int]]:
    edges = np.asarray(record["edges"], dtype=np.int64)
    H = int(record["H"])
    lo, hi = int(edges[12]), int(edges[-1])
    lower = max(lo, int(record["quiet_end"]), H)
    phi_length = int(np.asarray(record["phi_true"]).shape[0])
    valid: list[int] = []
    reasons = {"shifted_6H_test_guard": 0, "shifted_phi_bounds": 0}
    for row in rows:
        shifted = int(row["test_origin"]) + 1
        if shifted < lower or shifted + 6 * H >= hi:
            reasons["shifted_6H_test_guard"] += 1
            continue
        if shifted + 6 * H >= phi_length or shifted + H >= phi_length:
            reasons["shifted_phi_bounds"] += 1
            continue
        valid.append(shifted)
    reasons["valid_shifted_events"] = len(valid)
    return valid, reasons


def _self_check() -> dict[str, Any]:
    """Tiny deterministic numerical checks; no C23 response data is involved."""
    x = np.asarray([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    _, s, vh = np.linalg.svd(x, full_matrices=False)
    rank, _ = _rank_from_singular_values(s, x.shape)
    if rank != 1:
        raise AssertionError("fixture failed known-rank SVD check")
    vr, v0 = vh[:rank].T, vh[rank:].T
    p0 = v0 @ v0.T
    if abs(float(np.linalg.norm(np.asarray([[1.0, 0.0]]) @ v0, ord=2))) > 1e-12:
        raise AssertionError("fixture observed anchor exposed a null direction")
    shifted = np.asarray([[1.0, 1.0]], dtype=np.float64)
    if float(np.linalg.norm(shifted @ v0, ord=2)) <= 0.5:
        raise AssertionError("fixture shifted anchor did not expose a null direction")

    x2 = np.asarray([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]], dtype=np.float64)
    _, sigma, vh2 = np.linalg.svd(x2, full_matrices=False)
    u2 = np.linalg.svd(x2, full_matrices=False)[0]
    alpha = 0.3
    residual_delta = np.asarray([0.2, -0.4, 0.7], dtype=np.float64)
    filters = sigma / (sigma * sigma + alpha)
    analytic = vh2.T @ (filters * (u2.T @ residual_delta))
    gram = x2.T @ x2
    numeric = np.linalg.solve(gram + alpha * np.eye(2), x2.T @ residual_delta)
    if not np.allclose(analytic, numeric, rtol=1e-12, atol=1e-12):
        raise AssertionError("fixture failed ridge-Jacobian consistency check")
    heldout = np.asarray([[0.7, -0.2], [1.3, 0.5]], dtype=np.float64)
    jacobian = heldout @ vh2.T @ np.diag(filters) @ u2.T
    observed_change = heldout @ numeric
    predicted_change = jacobian @ residual_delta
    if not np.allclose(observed_change, predicted_change, rtol=1e-12, atol=1e-12):
        raise AssertionError("fixture failed held-out Jacobian perturbation check")
    return {
        "known_rank": rank,
        "shifted_null_visibility_fixture": True,
        "ridge_jacobian_linear_perturbation_relative_error": float(
            np.linalg.norm(observed_change - predicted_change) / max(np.linalg.norm(observed_change), 1e-30)
        ),
        "assertions_passed": True,
    }


def _load_label_free_records(record_ids: Sequence[str], preflight_rows: Mapping[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, int]]:
    manifest = c23._load_manifest_rows()
    records: dict[str, dict[str, Any]] = {}
    training_features: dict[str, np.ndarray] = {}
    training_counts: dict[str, int] = {}
    keep = (
        "record_id", "rate_hz", "H", "edges", "quiet_end", "phi_true",
        "text_events", "union_events", "event_log_available",
    )
    for record_id in record_ids:
        if record_id not in manifest:
            raise ValueError(f"frozen manifest missing record {record_id}")
        loaded = c23._load_record(record_id, manifest[record_id], preflight_rows[record_id])
        anchors = c23._stage_anchors(loaded, 0, 10)
        features = _feature_rows(loaded, anchors)
        training_features[record_id] = features
        training_counts[record_id] = int(features.shape[0])
        # Keep only frozen prefix-derived directions, schedule, and split metadata.
        records[record_id] = {key: loaded[key] for key in keep}
        del loaded
    return records, training_features, training_counts


def _run_audit() -> dict[str, Any]:
    input_paths = {
        "protocol": PROTOCOL_PATH,
        "results": RESULT_PATH,
        "preflight": PREFLIGHT_PATH,
    }
    hashes_before = {name: _sha256_file(path) for name, path in input_paths.items()}
    protocol_payload = h6_core.strict_json_load(PROTOCOL_PATH)
    spec = protocol_payload["protocol_lock"]["spec"]
    protocol_sha = h6_core.canonical_sha256(spec)
    if protocol_sha != LOCKED_PROTOCOL_SHA256:
        raise ValueError("frozen protocol SHA does not match supplied locked evidence")
    if protocol_payload.get("status") != "locked_pre_score":
        raise ValueError("C23 protocol is not locked_pre_score")
    result = h6_core.strict_json_load(RESULT_PATH)
    preflight = h6_core.strict_json_load(PREFLIGHT_PATH)
    if result.get("status") != "complete_retrospective_cross_recording_feasibility":
        raise ValueError("unexpected archived C23 results status")
    preflight_rows = c23._preflight_rows(preflight)
    tasks = result.get("tasks", {})
    fitted_ids = [
        str(record_id) for record_id, task in tasks.items()
        if isinstance(task, Mapping) and isinstance(task.get("source_fit"), Mapping)
        and isinstance(task["source_fit"].get("iso_increment_design"), Mapping)
    ]
    if len(fitted_ids) != 22:
        raise ValueError(f"expected 22 archived fitted folds, found {len(fitted_ids)}")
    records, training_features, training_counts = _load_label_free_records(fitted_ids, preflight_rows)
    fold_results: dict[str, Any] = {}
    singular_by_mode: list[list[float]] = [[] for _ in range(P)]
    conditions: list[float] = []
    delete_shift_max: list[float] = []
    delete_angle_max: list[float] = []
    total_w24 = 0
    total_w46 = 0
    target_coordinate_projector = np.diag([1.0] * 6 + [0.0] * 6)
    origin_coordinate_projector = np.diag([0.0] * 6 + [1.0] * 6)

    for target_id in fitted_ids:
        task = tasks[target_id]
        source_ids = [str(value) for value in task["source_ids"]]
        fit = task["source_fit"]
        saved_design = fit["iso_increment_design"]
        if target_id in source_ids:
            raise ValueError(f"outer target {target_id} appears in its source_ids")
        if set(source_ids) != set(str(value) for value in fit["iso_train_records"]):
            raise ValueError(f"source membership mismatch for outer target {target_id}")
        if not source_ids or any(source_id not in training_features for source_id in source_ids):
            raise ValueError(f"source feature cache incomplete for outer target {target_id}")

        source_grams: dict[str, np.ndarray] = {}
        source_parts: list[np.ndarray] = []
        total_source_events = 0
        gram_stack: list[np.ndarray] = []
        for source_id in source_ids:
            features = training_features[source_id]
            n_events = int(features.shape[0])
            if n_events <= 0:
                raise ValueError(f"empty frozen source design for {source_id}")
            source_gram = _weighted_gram(features)
            source_grams[source_id] = source_gram
            gram_stack.append(source_gram)
            total_source_events += n_events
        # Preserve the original reduction: source_ids order, per-source einsum,
        # equal-record average. Do not derive the archived hash from X.T @ X.
        gram = np.mean(np.stack(gram_stack), axis=0)
        gram_hash = c23._array_sha256(gram)
        gram_rank = int(np.linalg.matrix_rank(gram))
        trace_scale = float(np.trace(gram) / P)
        if gram_hash != saved_design["gram_sha256"]:
            raise ValueError(f"exact archived Iso Gram SHA mismatch for target {target_id}")
        if gram_rank != int(saved_design["rank"]):
            raise ValueError(f"archived Gram rank mismatch for target {target_id}")
        if not math.isclose(trace_scale, float(saved_design["trace_scale"]), rel_tol=0.0, abs_tol=1e-15):
            raise ValueError(f"archived trace_scale mismatch for target {target_id}")
        if total_source_events != int(fit["iso_train_events"]):
            raise ValueError(f"archived source event count mismatch for target {target_id}")

        source_count = len(source_ids)
        for source_id in source_ids:
            features = training_features[source_id]
            n_events = int(features.shape[0])
            source_parts.append(
                features.reshape(-1, P) / math.sqrt(float(source_count * ROWS_PER_EVENT * n_events))
            )
        design = np.concatenate(source_parts, axis=0)
        gram_from_design = design.T @ design
        gram_error = gram_from_design - gram
        gram_error_fro = float(np.linalg.norm(gram_error, ord="fro"))
        gram_error_relative = gram_error_fro / max(float(np.linalg.norm(gram, ord="fro")), np.finfo(np.float64).tiny)
        if gram_error_relative > 1e-12:
            raise ValueError(f"weighted rectangular design does not reproduce Gram for target {target_id}")
        basis = _svd_basis(design)
        sigma = np.asarray(basis["singular_values"], dtype=np.float64)
        vr = np.asarray(basis["V_r"], dtype=np.float64)
        p_plus = np.asarray(basis["P_plus"], dtype=np.float64)
        p_zero = np.asarray(basis["P_zero"], dtype=np.float64)
        for index, value in enumerate(sigma.tolist()):
            singular_by_mode[index].append(float(value))
        restricted_condition = float(sigma[0] / sigma[5])
        conditions.append(restricted_condition)
        zero_columns = [COEFFICIENT_ORDER[index] for index in range(P) if np.count_nonzero(design[:, index]) == 0]
        theta = np.asarray(fit["iso_beta"], dtype=np.float64)
        if theta.shape != (P,):
            raise ValueError(f"archived theta shape mismatch for target {target_id}")
        projected_theta = p_plus @ theta
        design_theta = design @ theta
        design_projected_theta = design @ projected_theta
        saved_support = task["support"]
        w24_rows, _ = c23._focal_rows(records[target_id], 4)
        w24_rows = c23._supported_rows(records[target_id], w24_rows, 12, len(records[target_id]["edges"]) - 1)
        w46_rows, _ = c23._focal_rows(records[target_id], 6)
        w46_rows = c23._supported_rows(records[target_id], w46_rows, 12, len(records[target_id]["edges"]) - 1)
        expected_w24 = int(saved_support["W24_test_events"])
        expected_w46 = int(saved_support["W46_test_events"])
        if len(w24_rows) != expected_w24 or len(w46_rows) != expected_w46:
            raise ValueError(f"archived held-out schedule support mismatch for target {target_id}")
        total_w24 += len(w24_rows)
        total_w46 += len(w46_rows)
        r24, axes24 = _heldout_matrix(records[target_id], w24_rows, W24_STEPS, expected_w24)
        r46, axes46 = _heldout_matrix(records[target_id], w46_rows, W46_STEPS, expected_w46)
        alpha = float(task["selected_iso_lambda"]) * trace_scale
        heldout = {
            "W24": _heldout_diagnostics(r24, axes24, theta, basis, sigma, alpha, design),
            "W46": _heldout_diagnostics(r46, axes46, theta, basis, sigma, alpha, design),
            "interpretation_limit": "schedule- and prefix-loading-only; no held-out response values or forecast metrics",
        }

        shifted: dict[str, Any] = {}
        for name, rows, steps in (("W24", w24_rows, W24_STEPS), ("W46", w46_rows, W46_STEPS)):
            shifted_origins, shift_reasons = _shifted_rows(records[target_id], rows)
            shifted_features = _feature_rows(records[target_id], shifted_origins)
            if shifted_origins:
                shifted_matrix = shifted_features[:, steps, :, :].reshape(len(shifted_origins) * 9, P)
                shifted_matrix = shifted_matrix / math.sqrt(float(9 * len(shifted_origins)))
            else:
                shifted_matrix = np.empty((0, P), dtype=np.float64)
            shifted_null = shifted_matrix @ np.asarray(basis["V_0"], dtype=np.float64)
            shifted_null_norm = float(np.linalg.norm(shifted_null, ord=2)) if shifted_matrix.size else 0.0
            shifted_design_metrics = _matrix_metrics(shifted_matrix)
            shifted_null_metrics = _matrix_metrics(shifted_null)
            roundoff_bound = float(
                max(shifted_null.shape) * np.finfo(np.float64).eps * shifted_design_metrics["operator_norm"]
            ) if shifted_null.size else 0.0
            shifted[name] = {
                "anchor_shift": "u_prime = u + 1 = logged event start s",
                "same_original_focal_events": len(rows),
                "shifted_valid_events": len(shifted_origins),
                "invalid_shift_counts": shift_reasons,
                "R_shift_shape": shifted_design_metrics["shape"],
                "R_shift_rank": shifted_design_metrics["rank"],
                "R_shift_null_subspace_rank": shifted_null_metrics["rank"],
                "R_shift_times_V0_operator_norm": shifted_null_norm,
                "R_shift_times_V0_strictly_positive": bool(shifted_null_norm > 0.0),
                "R_shift_times_V0_exceeds_roundoff": bool(shifted_null_norm > roundoff_bound),
                "null_visibility_roundoff_bound": roundoff_bound,
                "interpretation": "feature-only out-of-support issuance-time perturbation; not a scored alternate model",
            }

        stability = _deletion_stability(source_ids, source_grams, p_plus, sigma)
        delete_shift_max.append(float(stability["maximum_relative_nonzero_singular_value_shift"]))
        if stability["maximum_sin_largest_principal_angle"] is not None:
            delete_angle_max.append(float(stability["maximum_sin_largest_principal_angle"]))
        fold_results[target_id] = {
            "source_ids_in_original_gram_average_order": source_ids,
            "source_count": source_count,
            "source_training_event_count": total_source_events,
            "saved_iso_lambda": float(task["selected_iso_lambda"]),
            "archived_iso_beta_diagnostic": theta.tolist(),
            "archived_gram": {
                "sha256_reconstructed_exactly": gram_hash,
                "sha256_matches_archived": True,
                "rank_reconstructed": gram_rank,
                "rank_archived": int(saved_design["rank"]),
                "trace_scale_reconstructed": trace_scale,
                "trace_scale_archived": float(saved_design["trace_scale"]),
                "weighted_rectangular_X_transpose_X_relative_frobenius_error": gram_error_relative,
                "X_shape": [int(design.shape[0]), int(design.shape[1])],
            },
            "svd": {
                "rank": int(basis["rank"]),
                "rank_tolerance": float(basis["rank_tolerance"]),
                "all_12_singular_values": sigma.tolist(),
                "restricted_condition_sigma1_over_sigma6": restricted_condition,
                "near_degenerate_observed_mode_groups_1_based": basis["near_degenerate_observed_mode_groups_1_based"],
                "observed_right_basis_nonunique_at_svd_resolution": basis["observed_basis_nonunique_at_svd_resolution"],
                "basis_tie_tolerance": float(basis["tie_tolerance"]),
                "exact_zero_coefficient_columns": zero_columns,
                "P_plus": p_plus.tolist(),
                "P_zero": p_zero.tolist(),
                "P_plus_distance_to_target_coordinate_projector": _projector_distance(p_plus, target_coordinate_projector),
                "P_plus_distance_to_origin_coordinate_projector": _projector_distance(p_plus, origin_coordinate_projector),
            },
            "saved_theta_row_space_reconstruction": {
                "null_component_norm_P0_theta": float(np.linalg.norm(p_zero @ theta)),
                "X_theta_norm": float(np.linalg.norm(design_theta)),
                "X_Pplus_theta_norm": float(np.linalg.norm(design_projected_theta)),
                "X_theta_minus_X_Pplus_theta_norm": float(np.linalg.norm(design_theta - design_projected_theta)),
                "X_reconstruction_relative_error": float(
                    np.linalg.norm(design_theta - design_projected_theta)
                    / max(float(np.linalg.norm(design_theta)), np.finfo(np.float64).tiny)
                ),
            },
            "single_source_deletion_geometry": stability,
            "heldout_schedule_design": {
                "W24_test_events_archived_and_reconstructed": expected_w24,
                "W46_test_events_archived_and_reconstructed": expected_w46,
                **heldout,
            },
            "one_frame_shift_feature_only_diagnostic": shifted,
        }

    if total_w24 != 657 or total_w46 != 657:
        raise ValueError(f"expected 657 paired held-out support events per window; reconstructed W24={total_w24}, W46={total_w46}")
    hashes_after = {name: _sha256_file(path) for name, path in input_paths.items()}
    if hashes_before != hashes_after:
        raise ValueError("one or more frozen C23 input files changed during read-only audit")

    aggregate = {
        "n_fitted_folds": len(fitted_ids),
        "exact_archived_gram_hashes_reconstructed": len(fold_results),
        "exact_archived_gram_hashes_expected": 22,
        "rank_min": min(int(fold["svd"]["rank"]) for fold in fold_results.values()),
        "rank_max": max(int(fold["svd"]["rank"]) for fold in fold_results.values()),
        "restricted_condition_min": min(conditions),
        "restricted_condition_max": max(conditions),
        "source_training_events_min": min(int(fold["source_training_event_count"]) for fold in fold_results.values()),
        "source_training_events_max": max(int(fold["source_training_event_count"]) for fold in fold_results.values()),
        "W24_test_events_total": total_w24,
        "W46_test_events_total": total_w46,
        "singular_value_ranges_by_mode": [
            {"mode_1_based": index + 1, "minimum": min(values), "maximum": max(values)}
            for index, values in enumerate(singular_by_mode)
        ],
        "zero_coefficient_columns_by_fold": {
            target_id: fold["svd"]["exact_zero_coefficient_columns"]
            for target_id, fold in fold_results.items()
        },
        "max_single_source_relative_nonzero_singular_shift": max(delete_shift_max),
        "max_single_source_sin_largest_principal_angle": max(delete_angle_max) if delete_angle_max else None,
        "all_folds_rank_6": all(int(fold["svd"]["rank"]) == 6 for fold in fold_results.values()),
        "all_deletions_remain_rank_6": all(fold["single_source_deletion_geometry"]["rank_6_in_every_deletion"] for fold in fold_results.values()),
    }
    return {
        "schema": "omp.toyoshima.rollout_h6_c23_svd_audit.v1",
        "status": "complete_read_only_svd_audit",
        "scope": {
            "purpose": "C23 source-design and schedule-only numerical identifiability audit; no model-selection implication",
            "coefficient_order": COEFFICIENT_ORDER,
            "design_definition": "X = concat_a reshape(F_a,(-1,12))/sqrt(S*18*N_a), source_ids order; G = mean_a einsum(F_a,F_a)/(18*N_a)",
            "singular_value_rank_tolerance": "max(X.shape)*float64_eps*sigma1; rank-6 restricted condition is sigma1/sigma6 (not Gram condition)",
            "response_use": {
                "frozen_loader_reads_full_raw_export": True,
                "frozen_loader_materializes_full_series_PCA_transform": True,
                "training_design_uses_only_prefix_derived_PCA_directions_and_logged_schedule": True,
                "heldout_response_values_used_in_audit": False,
                "heldout_response_scores_or_residuals_computed": False,
                "heldout_features_use_logged_schedule_and_prefix_loadings_only": True,
                "unused_full_series_arrays_discarded_after_each_single_load": ["y", "standardized", "x", "chart", "p", "d"],
            },
            "prohibited_actions_not_performed": [
                "no old C23 CLI or tests invoked",
                "no refit, lambda selection, ES/NLL/MSE scoring, or C23 reselection",
                "no future held-out response labels used",
                "no old artifact modified",
            ],
            "conditional_input_identifiability": "joint ScalarPulse-plus-Iso conditional rank/condition not assessed; conclusions are limited to the frozen Iso increment design with the scalar arm held fixed",
            "interpretation_limits": [
                "record-level retrospective feasibility only; no verified animal identity or independent inference",
                "highly overlapping event windows are not independent samples",
                "feature-only shifted issuance-time diagnostic is not a scored alternate model",
                "no physiological or wet-experiment conclusion",
            ],
        },
        "provenance": {
            "locked_protocol_sha256": LOCKED_PROTOCOL_SHA256,
            "computed_protocol_sha256": protocol_sha,
            "input_file_sha256_before": hashes_before,
            "input_file_sha256_after": hashes_after,
            "frozen_inputs_unchanged": hashes_before == hashes_after,
        },
        "self_check": _self_check(),
        "aggregate": aggregate,
        "folds": fold_results,
    }


def _assert_finite(value: Any, path: str = "audit") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")
    elif isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        raise ValueError(f"non-finite output at {path}")


def main() -> None:
    audit = _run_audit()
    _assert_finite(audit)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": audit["status"], "aggregate": audit["aggregate"], "output": str(OUTPUT_PATH.relative_to(REPO_ROOT))}, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

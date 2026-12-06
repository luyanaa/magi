#!/usr/bin/env python3
"""Execute the frozen P4-B noiseless-recovery and correlated-observer audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "results/blocker_b/p4_b_protocol.json"
DEFAULT_NOISELESS_OUTPUT = ROOT / "results/blocker_b/p4_b_noiseless_recovery.json"
DEFAULT_OUTPUT = ROOT / "results/blocker_b/p4_b_causal_observer_audit.json"
FROZEN_P4B_SHA256 = "5158a61eb28bc956c514a75a1558e22f1c73d58e2fe3812edf152dfc67574b81"
FROZEN_P2C_SHA256 = "a6597534225776a402e61b81e9edeb6a015b5002ef265bad6dc42f3cf56802e4"
FROZEN_PROJECTION_SHA256 = "dbae8045a98f9e5c58e40ea89afdb37e9da92774b155dc61d824e61da0a9a4d6"
TRANSITIONS = 8192
TRAJECTORIES = 32
FORECAST_SEED = 20261211
_COVERAGE_Z = {0.5: 0.6744897501960817, 0.9: 1.6448536269514722}


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    return _sha256(np.ascontiguousarray(array, dtype=np.float64).view(np.uint8).tobytes())


def _control_at(global_transition: int) -> np.ndarray:
    return np.array([
        np.sin(2.0 * np.pi * global_transition / 37.0),
        np.cos(2.0 * np.pi * global_transition / 83.0),
    ], dtype=np.float64)


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def _stationary_covariance(
    transition: np.ndarray,
    process_covariance: np.ndarray,
    *,
    tolerance: float = 1e-13,
    residual_tolerance: float = 1e-12,
    max_iterations: int = 100_000,
) -> tuple[np.ndarray, float, int]:
    covariance = np.zeros_like(process_covariance, dtype=np.float64)
    process_norm = float(np.linalg.norm(process_covariance, ord="fro"))
    for iteration in range(1, max_iterations + 1):
        updated = transition @ covariance @ transition.T + process_covariance
        updated = _symmetrize(updated)
        scale = max(
            float(np.linalg.norm(updated, ord="fro")),
            process_norm,
            np.finfo(np.float64).tiny,
        )
        relative_change = float(np.linalg.norm(updated - covariance, ord="fro")) / scale
        covariance = updated
        if relative_change <= tolerance:
            break
    else:
        raise RuntimeError("stationary covariance iteration did not converge")

    residual = covariance - transition @ covariance @ transition.T - process_covariance
    residual_scale = max(
        float(np.linalg.norm(covariance, ord="fro")),
        process_norm,
        np.finfo(np.float64).tiny,
    )
    relative_residual = float(np.linalg.norm(residual, ord="fro")) / residual_scale
    if relative_residual > residual_tolerance:
        raise RuntimeError("stationary covariance residual exceeds 1e-12")
    return covariance, relative_residual, iteration


def _load_system(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = _sha256(protocol_bytes)
    if protocol_sha != FROZEN_P4B_SHA256:
        raise ValueError("P4-B protocol hash differs from the frozen protocol")
    protocol = json.loads(protocol_bytes)
    if protocol.get("schema") != "magi_p4b_causal_state_recovery_protocol_v1":
        raise ValueError("unexpected P4-B protocol schema")
    if protocol.get("status") != "frozen_before_p4_sampling":
        raise ValueError("P4-B protocol is not frozen for execution")

    source = protocol["source_artifacts"]
    p2_path = ROOT / source["generator_protocol"]
    p2_bytes = p2_path.read_bytes()
    p2_sha = _sha256(p2_bytes)
    if p2_sha != FROZEN_P2C_SHA256 or p2_sha != source["generator_protocol_sha256"]:
        raise ValueError("P2-C generator protocol hash differs from frozen P4-B")
    p2 = json.loads(p2_bytes)
    process = p2["synthetic_process"]
    dimension = int(process["observation_dimension"])
    history_length = int(process["history_length"])
    full_dimension = dimension * history_length
    projected_dimension = int(process["projected_state_dimension"])
    if (dimension, history_length, projected_dimension) != (3, 8, 14):
        raise ValueError("P2-C dimensions differ from the frozen P4-B design")

    process_spec = process["conditional_mean"]
    control = np.asarray(process_spec["D"], dtype=np.float64)
    omega = np.asarray(process["innovation_covariance"], dtype=np.float64)
    shift = np.zeros((full_dimension, full_dimension), dtype=np.float64)
    injection = np.zeros((full_dimension, dimension), dtype=np.float64)
    identity_x = np.eye(dimension, dtype=np.float64)
    for block in range(history_length - 1):
        shift[(block + 1) * dimension:(block + 2) * dimension,
              block * dimension:(block + 1) * dimension] = identity_x
    injection[:dimension] = identity_x

    conditional_map = np.zeros((dimension, full_dimension), dtype=np.float64)
    for block, name in ((0, "A0"), (2, "A2"), (5, "A5")):
        start = block * dimension
        conditional_map[:, start:start + dimension] = np.asarray(
            process_spec[name], dtype=np.float64
        )

    projection_rng = np.random.default_rng(int(process["projection"]["seed"]))
    orthogonal, _ = np.linalg.qr(
        projection_rng.standard_normal((full_dimension, projected_dimension)),
        mode="reduced",
    )
    projection = orthogonal.T.copy()
    projection_sha = _array_sha256(projection)
    if (projection_sha != FROZEN_PROJECTION_SHA256
            or projection_sha != source["projection_array_sha256"]):
        raise ValueError("regenerated projection hash differs from frozen P4-B")
    if not np.allclose(
        projection @ projection.T,
        np.eye(projected_dimension),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("pinned projection rows fail the orthogonality check")

    full_transition = shift + injection @ conditional_map
    full_control = injection @ control
    full_process_covariance = injection @ omega @ injection.T
    full_stationary, full_residual, full_iterations = _stationary_covariance(
        full_transition, full_process_covariance
    )

    reduced_dimension = dimension * (history_length - 1)
    reduced_projection = np.zeros((reduced_dimension, full_dimension), dtype=np.float64)
    reduced_projection[:, :reduced_dimension] = np.eye(reduced_dimension)
    reduced_shift = np.zeros((reduced_dimension, reduced_dimension), dtype=np.float64)
    for block in range(history_length - 2):
        reduced_shift[(block + 1) * dimension:(block + 2) * dimension,
                      block * dimension:(block + 1) * dimension] = identity_x
    reduced_injection = np.zeros((reduced_dimension, dimension), dtype=np.float64)
    reduced_injection[:dimension] = identity_x
    reduced_map = conditional_map[:, :reduced_dimension]
    reduced_transition = reduced_shift + reduced_injection @ reduced_map
    reduced_process_covariance = reduced_injection @ omega @ reduced_injection.T

    blocks = [
        projection[:, block * dimension:(block + 1) * dimension]
        for block in range(history_length)
    ]
    z_matrix = blocks[0] @ reduced_map + np.hstack(blocks[1:])
    z_direct = blocks[0]
    joint_output_matrix = np.vstack((reduced_map, z_matrix))
    joint_output_noise = np.vstack((identity_x, z_direct))

    pair_matrix = np.vstack((
        np.hstack(blocks + [np.zeros((projected_dimension, dimension), dtype=np.float64)]),
        np.hstack([np.zeros((projected_dimension, dimension), dtype=np.float64)] + blocks),
    ))
    if pair_matrix.shape != (28, 27):
        raise ValueError("P4-B consecutive-Z map has an unexpected shape")

    systems = {
        "protocol_sha256": protocol_sha,
        "p2_protocol_sha256": p2_sha,
        "projection_sha256": projection_sha,
        "full_transition": full_transition,
        "full_control": full_control,
        "full_stationary": full_stationary,
        "full_stationary_residual": full_residual,
        "full_stationary_iterations": full_iterations,
        "omega": omega,
        "projection": projection,
        "reduced_projection": reduced_projection,
        "reduced_transition": reduced_transition,
        "reduced_process_covariance": reduced_process_covariance,
        "reduced_map": reduced_map,
        "z_matrix": z_matrix,
        "z_direct": z_direct,
        "joint_output_matrix": joint_output_matrix,
        "joint_output_noise": joint_output_noise,
        "pair_matrix": pair_matrix,
        "reduced_stationary": reduced_projection @ full_stationary @ reduced_projection.T,
    }
    return protocol, systems


def _deterministic_means(systems: dict[str, Any]) -> np.ndarray:
    start = 10_000
    mean = np.zeros(systems["full_transition"].shape[0], dtype=np.float64)
    for global_transition in range(start):
        mean = (systems["full_transition"] @ mean
                + systems["full_control"] @ _control_at(global_transition))
    means = np.empty((TRANSITIONS + 1, mean.size), dtype=np.float64)
    means[0] = mean
    for step in range(TRANSITIONS):
        global_transition = start + step
        mean = (systems["full_transition"] @ mean
                + systems["full_control"] @ _control_at(global_transition))
        means[step + 1] = mean
    return means




def _generate_process_paths(systems: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, str]:
    """Generate paths using the exact shift-register innovation injection."""
    stationary = systems["full_stationary"]
    omega = systems["omega"]
    injection = np.zeros((stationary.shape[0], omega.shape[0]), dtype=np.float64)
    injection[:omega.shape[0]] = np.eye(omega.shape[0], dtype=np.float64)
    stationary_factor = np.linalg.cholesky(_symmetrize(stationary))
    omega_factor = np.linalg.cholesky(_symmetrize(omega))
    means = _deterministic_means(systems)
    rng = np.random.default_rng(20261201)
    paths = np.empty((TRAJECTORIES, TRANSITIONS + 1, stationary.shape[0]), dtype=np.float64)
    for trajectory in range(TRAJECTORIES):
        centered = rng.standard_normal(stationary.shape[0]) @ stationary_factor.T
        innovations = rng.standard_normal((TRANSITIONS, omega.shape[0])) @ omega_factor.T
        paths[trajectory, 0] = means[0] + centered
        for step in range(TRANSITIONS):
            centered = (systems["full_transition"] @ centered
                        + injection @ innovations[step])
            paths[trajectory, step + 1] = means[step + 1] + centered
    return paths, means, _array_sha256(paths)


def _pinv_from_svd(
    matrix: np.ndarray, relative_threshold: float
) -> tuple[np.ndarray, np.ndarray, int, float]:
    u, singular_values, vh = np.linalg.svd(matrix, full_matrices=False)
    tau = relative_threshold * float(singular_values[0])
    retained = singular_values > tau
    inverse = (vh[retained].T / singular_values[retained]) @ u[:, retained].T
    return inverse, singular_values, int(np.count_nonzero(retained)), tau


def _noiseless_analysis(
    systems: dict[str, Any], paths: np.ndarray,
    path_sha256: str, runner_sha256: str,
) -> dict[str, Any]:
    eps = np.finfo(np.float64).eps
    pair_matrix = systems["pair_matrix"]
    relative_threshold = eps * max(pair_matrix.shape)
    pair_inverse, singular_values, rank, tau = _pinv_from_svd(
        pair_matrix, relative_threshold
    )
    left_inverse = pair_inverse @ pair_matrix
    left_error = left_inverse - np.eye(pair_matrix.shape[1], dtype=np.float64)
    basis_rows = pair_matrix.T
    basis_recovered = basis_rows @ pair_inverse.T
    basis_reconstructed = basis_recovered @ pair_matrix.T
    basis_residuals = np.linalg.norm(basis_reconstructed - basis_rows, axis=1) / np.maximum(
        1.0, np.linalg.norm(basis_rows, axis=1)
    )

    projection = systems["projection"]
    full_stationary = systems["full_stationary"]
    reduced_projection = systems["reduced_projection"]
    covariance_r = reduced_projection @ full_stationary @ reduced_projection.T
    covariance_rz = reduced_projection @ full_stationary @ projection.T
    covariance_z = projection @ full_stationary @ projection.T
    z_values, z_vectors = np.linalg.eigh(_symmetrize(covariance_z))
    z_tau = eps * max(covariance_z.shape) * max(float(z_values[-1]), 0.0)
    z_support = z_values > z_tau
    z_inverse = (z_vectors[:, z_support] / z_values[z_support]) @ z_vectors[:, z_support].T
    conditional_r = _symmetrize(covariance_r - covariance_rz @ z_inverse @ covariance_rz.T)
    conditional_values = np.linalg.eigvalsh(conditional_r)
    conditional_tau = eps * max(conditional_r.shape) * max(float(conditional_values[-1]), 0.0)
    conditional_rank = int(np.count_nonzero(conditional_values > conditional_tau))

    max_normalized_pair_residual = 0.0
    max_absolute_pair_residual = 0.0
    sum_history_squared = np.zeros(pair_matrix.shape[1], dtype=np.float64)
    sum_r_squared = np.zeros(covariance_r.shape[0], dtype=np.float64)
    sample_count = 0
    for trajectory in range(TRAJECTORIES):
        history = np.concatenate((
            paths[trajectory, 2:, :24],
            paths[trajectory, 1:-1, -3:],
        ), axis=1)
        pair = np.concatenate((
            paths[trajectory, 2:] @ projection.T,
            paths[trajectory, 1:-1] @ projection.T,
        ), axis=1)
        recovered = pair @ pair_inverse.T
        reconstructed_pair = recovered @ pair_matrix.T
        residual = reconstructed_pair - pair
        normalized = np.linalg.norm(residual, axis=1) / np.maximum(
            1.0, np.linalg.norm(pair, axis=1)
        )
        max_normalized_pair_residual = max(
            max_normalized_pair_residual, float(normalized.max(initial=0.0))
        )
        max_absolute_pair_residual = max(
            max_absolute_pair_residual, float(np.max(np.abs(residual), initial=0.0))
        )
        history_error = recovered - history
        sum_history_squared += np.sum(history_error * history_error, axis=0)
        sum_r_squared += np.sum(history_error[:, :21] ** 2, axis=0)
        sample_count += history.shape[0]

    history_rmse = np.sqrt(sum_history_squared / sample_count)
    r_rmse = np.sqrt(sum_r_squared / sample_count)
    rank_passed = rank == pair_matrix.shape[1]
    basis_passed = float(basis_residuals.max(initial=0.0)) <= 1e-12
    left_passed = float(np.linalg.norm(left_error, ord="fro")) <= 1e-12
    one_observation_insufficient = conditional_rank > 0 and float(np.trace(conditional_r)) > 0.0
    path_passed = max_normalized_pair_residual <= 1e-12
    passed = bool(
        rank_passed and basis_passed and left_passed
        and one_observation_insufficient and path_passed
    )
    return {
        "schema": "magi_p4b_noiseless_recovery_result_v1",
        "stage": "noiseless_algebraic_and_path_recovery",
        "protocol_sha256": systems["protocol_sha256"],
        "p2_protocol_sha256": systems["p2_protocol_sha256"],
        "projection_array_sha256": systems["projection_sha256"],
        "runner_sha256": runner_sha256,
        "process_seed": 20261201,
        "trajectory_count": TRAJECTORIES,
        "transitions_per_trajectory": TRANSITIONS,
        "process_paths_sha256": path_sha256,
        "stationary_covariance": {
            "relative_lyapunov_residual": systems["full_stationary_residual"],
            "fixed_point_iterations": systems["full_stationary_iterations"],
            "minimum_eigenvalue": float(np.linalg.eigvalsh(full_stationary)[0]),
        },
        "two_observation_map": {
            "shape": [int(value) for value in pair_matrix.shape],
            "rank_threshold": float(tau),
            "singular_values_descending": singular_values.tolist(),
            "numerical_column_rank": rank,
            "condition_number_2": float(singular_values[0] / singular_values[-1]),
            "rank_passed": rank_passed,
            "left_inverse_frobenius_error": float(np.linalg.norm(left_error, ord="fro")),
            "max_basis_normalized_reconstruction_residual": float(
                basis_residuals.max(initial=0.0)
            ),
            "basis_and_left_inverse_passed": bool(basis_passed and left_passed),
        },
        "one_observation_lower_bound": {
            "conditional_covariance_rank_threshold": float(conditional_tau),
            "conditional_covariance_rank": conditional_rank,
            "conditional_covariance_trace": float(np.trace(conditional_r)),
            "conditional_covariance_eigenvalues_descending": np.sort(
                conditional_values
            )[::-1].tolist(),
            "conditional_uncertainty_positive": one_observation_insufficient,
            "covariance_support_rank_for_Z_inverse": int(np.count_nonzero(z_support)),
            "claim": "one noiseless Z_t does not determine R_t for this pinned synthetic prior",
        },
        "noiseless_path_recovery": {
            "valid_pair_count": sample_count,
            "global_time_range": [10002, 10000 + TRANSITIONS],
            "max_normalized_pair_residual": max_normalized_pair_residual,
            "max_absolute_pair_residual": max_absolute_pair_residual,
            "raw_history_coordinate_rmse": history_rmse.tolist(),
            "raw_history_pooled_rmse": float(np.sqrt(np.mean(history_rmse ** 2))),
            "reduced_state_coordinate_rmse": r_rmse.tolist(),
            "reduced_state_pooled_rmse": float(np.sqrt(np.mean(r_rmse ** 2))),
            "passed": path_passed,
        },
        "n_causal_two_supported_for_pinned_noiseless_system": passed,
        "passed": passed,
    }


def _write_json(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8")


def _support_inverse(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    symmetric = _symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    maximum = max(float(eigenvalues[-1]), 0.0)
    tau = np.finfo(np.float64).eps * 14.0 * maximum
    support = eigenvalues > tau
    if not np.any(support):
        raise RuntimeError("innovation covariance has empty numerical support")
    inverse = (eigenvectors[:, support] / eigenvalues[support]) @ eigenvectors[:, support].T
    inverse_sqrt = (
        eigenvectors[:, support] / np.sqrt(eigenvalues[support])
    ) @ eigenvectors[:, support].T
    return inverse, inverse_sqrt, eigenvalues, tau


def _joseph_covariance_update(
    a: np.ndarray, c: np.ndarray, j: np.ndarray, e: np.ndarray,
    omega: np.ndarray, measurement_covariance: np.ndarray,
    covariance: np.ndarray, gain: np.ndarray, zero_floor: float,
) -> np.ndarray:
    # Algebraically equals A P A.T + Q - K S K.T for the optimal correlated-noise gain.
    state_error_map = a - gain @ c
    innovation_noise_map = j - gain @ e
    updated = _symmetrize(
        state_error_map @ covariance @ state_error_map.T
        + innovation_noise_map @ omega @ innovation_noise_map.T
        + gain @ measurement_covariance @ gain.T
    )
    if float(np.linalg.norm(updated, ord="fro")) <= zero_floor:
        return np.zeros_like(updated)
    return updated


def _riccati_solution(
    systems: dict[str, Any], measurement_covariance: np.ndarray,
) -> dict[str, Any]:
    a = systems["reduced_transition"]
    c = systems["z_matrix"]
    e = systems["z_direct"]
    omega = systems["omega"]
    j = systems["reduced_projection"][:, :omega.shape[0]]
    prior = systems["reduced_stationary"]
    cross = j @ omega @ e.T
    rv = e @ omega @ e.T + measurement_covariance
    covariance = prior.copy()
    consecutive = 0
    tolerance = 1e-12
    denominator_floor = np.finfo(np.float64).eps * max(
        1.0, float(np.linalg.norm(prior, ord="fro"))
    )
    expected_support_rank = 14 if np.any(measurement_covariance) else None
    for iteration in range(1, 100_001):
        innovation_covariance = c @ covariance @ c.T + rv
        inverse, _, eigenvalues, tau = _support_inverse(innovation_covariance)
        support_rank = int(np.count_nonzero(eigenvalues > tau))
        if expected_support_rank is not None and support_rank != expected_support_rank:
            raise RuntimeError("positive measurement noise must give innovation support rank 14")
        gain = (a @ covariance @ c.T + cross) @ inverse
        updated = _joseph_covariance_update(
            a, c, j, e, omega, measurement_covariance,
            covariance, gain, denominator_floor,
        )
        delta = float(np.linalg.norm(updated - covariance, ord="fro")) / max(
            float(np.linalg.norm(covariance, ord="fro")), denominator_floor
        )
        consecutive = consecutive + 1 if delta <= tolerance else 0
        covariance = updated
        if consecutive >= 100:
            break
    else:
        raise RuntimeError("correlated-noise Riccati recursion did not converge")

    innovation_covariance = _symmetrize(c @ covariance @ c.T + rv)
    inverse, inverse_sqrt, eigenvalues, tau = _support_inverse(innovation_covariance)
    support_rank = int(np.count_nonzero(eigenvalues > tau))
    if expected_support_rank is not None and support_rank != expected_support_rank:
        raise RuntimeError("positive measurement noise must give steady-state support rank 14")
    gain = (a @ covariance @ c.T + cross) @ inverse
    return {
        "P_infinity": covariance,
        "K_infinity": gain,
        "S_infinity": innovation_covariance,
        "S_inverse_sqrt": inverse_sqrt,
        "support_rank": support_rank,
        "support_threshold": float(tau),
        "S_eigenvalues_descending": np.sort(eigenvalues)[::-1],
        "process_measurement_cross_covariance": cross,
        "post_prediction_observation_covariance": rv,
        "measurement_noise_covariance": measurement_covariance,
        "iterations": iteration,
        "last_relative_change": delta,
        "denominator_floor": denominator_floor,
        "zero_covariance_roundoff_floor": denominator_floor,
        "observer_spectral_radius": float(np.max(np.abs(np.linalg.eigvals(a - gain @ c)))),
    }


def _observer_covariance_sequence(
    systems: dict[str, Any], solution: dict[str, Any],
    forecast_origins: list[int],
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    a = systems["reduced_transition"]
    c = systems["z_matrix"]
    e = systems["z_direct"]
    omega = systems["omega"]
    j = systems["reduced_projection"][:, :omega.shape[0]]
    rv = solution["post_prediction_observation_covariance"]
    measurement_covariance = solution["measurement_noise_covariance"]
    zero_floor = solution["denominator_floor"]
    steady_gain = solution["K_infinity"]
    steady_covariance = solution["P_infinity"]
    warmup = max(256, int(solution["iterations"]) + 20)
    gain_sequence = np.empty((TRANSITIONS, a.shape[0], c.shape[0]), dtype=np.float64)
    covariance_diagonal = np.empty((TRANSITIONS + 1, a.shape[0]), dtype=np.float64)
    covariance_diagonal[0] = np.diag(systems["reduced_stationary"])
    origin_covariances: dict[int, np.ndarray] = {}
    covariance = systems["reduced_stationary"].copy()
    origin_set = set(forecast_origins)
    if 0 in origin_set:
        origin_covariances[0] = covariance.copy()
    for step in range(TRANSITIONS):
        if step < warmup:
            innovation_covariance = c @ covariance @ c.T + rv
            inverse, _, eigenvalues, tau = _support_inverse(innovation_covariance)
            support_rank = int(np.count_nonzero(eigenvalues > tau))
            if solution["support_rank"] == 14 and support_rank != 14:
                raise RuntimeError("positive measurement noise must give transient support rank 14")
            gain = (a @ covariance @ c.T + solution[
                "process_measurement_cross_covariance"
            ]) @ inverse
            covariance = _joseph_covariance_update(
                a, c, j, e, omega, measurement_covariance,
                covariance, gain, zero_floor,
            )
        else:
            gain = steady_gain
            covariance = steady_covariance.copy()
        gain_sequence[step] = gain
        covariance_diagonal[step + 1] = np.maximum(np.diag(covariance), 0.0)
        if step + 1 in origin_set:
            origin_covariances[step + 1] = covariance.copy()
    if set(origin_covariances) != origin_set:
        raise RuntimeError("observer covariance sequence missed a forecast origin")
    return gain_sequence, covariance_diagonal, origin_covariances


def _cluster_mean_se(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    if values.shape[0] < 2:
        return values.mean(axis=0), np.zeros(values.shape[1:], dtype=np.float64)
    return values.mean(axis=0), values.std(axis=0, ddof=1) / math.sqrt(values.shape[0])


def _scalar_cluster_summary(values: np.ndarray) -> dict[str, Any]:
    mean, se = _cluster_mean_se(np.asarray(values, dtype=np.float64))
    return {
        "mean": float(mean),
        "trajectory_cluster_se": float(se),
        "independent_trajectory_clusters": int(np.asarray(values).shape[0]),
    }


def _multivariate_ljung_box(whitened: np.ndarray) -> tuple[float, float, list[float]]:
    sample_count, rank = whitened.shape
    centered = whitened - whitened.mean(axis=0, keepdims=True)
    covariance = _symmetrize(centered.T @ centered / sample_count)
    values, vectors = np.linalg.eigh(covariance)
    tolerance = np.finfo(np.float64).eps * max(rank, 1) * max(float(values[-1]), 0.0)
    if np.any(values <= tolerance):
        raise RuntimeError("sample covariance of steady-state innovations is rank deficient")
    whitening = (vectors / np.sqrt(values)) @ vectors.T
    standardized = centered @ whitening
    q_statistic = 0.0
    effects: list[float] = []
    for lag in range(1, 21):
        correlation = standardized[lag:].T @ standardized[:-lag] / sample_count
        trace = float(np.sum(correlation * correlation))
        q_statistic += trace / (sample_count - lag)
        effects.append(float(np.sqrt(trace)))
    q_statistic *= sample_count * (sample_count + 2.0)
    degrees_freedom = rank * rank * 20
    p_value = float(chi2.sf(q_statistic, degrees_freedom))
    return float(q_statistic), p_value, effects


def _energy_score(
    mean: np.ndarray, covariance: np.ndarray, outcome: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, int]:
    covariance = _symmetrize(covariance)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    maximum = max(float(eigenvalues[-1]), 0.0)
    tolerance = np.finfo(np.float64).eps * max(covariance.shape) * maximum
    if float(eigenvalues[0]) < -max(1e-12 * maximum, 1e-14):
        raise RuntimeError("forecast covariance has a materially negative eigenvalue")
    support = eigenvalues > tolerance
    rank = int(np.count_nonzero(support))
    factor = eigenvectors[:, support] * np.sqrt(np.maximum(eigenvalues[support], 0.0))
    draws = mean + rng.standard_normal((64, rank)) @ factor.T
    batch_scores = np.empty(8, dtype=np.float64)
    for batch in range(8):
        sample = draws[batch * 8:(batch + 1) * 8]
        first_term = float(np.linalg.norm(sample - outcome[None, :], axis=1).mean())
        pairwise = np.linalg.norm(
            sample[:, None, :] - sample[None, :, :], axis=2
        )
        second_term = float((pairwise.sum() - np.trace(pairwise)) / (8 * 7))
        batch_scores[batch] = first_term - 0.5 * second_term
    return float(batch_scores.mean()), float(np.var(batch_scores, ddof=1) / 8), rank


def _forecast_moments(
    systems: dict[str, Any], origin_mean: np.ndarray, origin_covariance: np.ndarray,
    deterministic_means: np.ndarray, origin: int, horizons: list[int],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    a = systems["reduced_transition"]
    q = systems["reduced_process_covariance"]
    c = systems["joint_output_matrix"]
    e = systems["joint_output_noise"]
    omega = systems["omega"]
    max_horizon = max(horizons)
    state_mean = origin_mean.copy()
    state_covariance = origin_covariance.copy()
    result: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    horizon_set = set(horizons)
    for step in range(1, max_horizon + 1):
        output_mean = c @ state_mean
        deterministic = np.concatenate((
            deterministic_means[origin + step, :3],
            systems["projection"] @ deterministic_means[origin + step],
        ))
        output_covariance = _symmetrize(
            c @ state_covariance @ c.T + e @ omega @ e.T
        )
        if step in horizon_set:
            result[step] = (deterministic + output_mean, output_covariance)
        state_mean = a @ state_mean
        state_covariance = _symmetrize(a @ state_covariance @ a.T + q)
    return result


def _fisher_pvalue(log_pvalues: list[float | None]) -> tuple[float | None, float]:
    if any(value is None for value in log_pvalues):
        return None, 0.0
    statistic = -2.0 * sum(float(value) for value in log_pvalues)
    if not math.isfinite(statistic):
        return None, 0.0
    return float(statistic), float(chi2.sf(statistic, 2 * len(log_pvalues)))


def _holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(np.asarray(pvalues, dtype=np.float64))
    adjusted_sorted = np.empty(len(pvalues), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(pvalues) - rank) * float(pvalues[int(index)])
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    for rank, index in enumerate(order):
        adjusted[int(index)] = adjusted_sorted[rank]
    return adjusted.tolist()


def _metric_summary(
    observer_rmse: np.ndarray, observer_pooled: np.ndarray,
    coverage50: np.ndarray, coverage90: np.ndarray,
    pair_history_rmse: np.ndarray, pair_history_pooled: np.ndarray,
    pair_r_rmse: np.ndarray, pair_r_pooled: np.ndarray,
) -> dict[str, Any]:
    rmse_mean, rmse_se = _cluster_mean_se(observer_rmse)
    cov50_mean, cov50_se = _cluster_mean_se(coverage50)
    cov90_mean, cov90_se = _cluster_mean_se(coverage90)
    pair_h_mean, pair_h_se = _cluster_mean_se(pair_history_rmse)
    pair_r_mean, pair_r_se = _cluster_mean_se(pair_r_rmse)
    return {
        "posterior_state_error": {
            "coordinate_normalized_rmse": rmse_mean.tolist(),
            "coordinate_normalized_rmse_cluster_se": rmse_se.tolist(),
            "pooled_normalized_rmse": _scalar_cluster_summary(observer_pooled),
            "normalization": "coordinate RMSE divided by sqrt(diag(P_R)); pooled per trajectory over normalized coordinates",
        },
        "posterior_marginal_coverage": {
            "50_percent": {
                "mean_coverage": float(cov50_mean.mean()),
                "trajectory_cluster_se": float(np.std(coverage50.mean(axis=1), ddof=1)
                                                  / math.sqrt(coverage50.shape[0])),
                "coverage_by_coordinate": cov50_mean.tolist(),
                "coverage_cluster_se_by_coordinate": cov50_se.tolist(),
            },
            "90_percent": {
                "mean_coverage": float(cov90_mean.mean()),
                "trajectory_cluster_se": float(np.std(coverage90.mean(axis=1), ddof=1)
                                                  / math.sqrt(coverage90.shape[0])),
                "coverage_by_coordinate": cov90_mean.tolist(),
                "coverage_cluster_se_by_coordinate": cov90_se.tolist(),
            },
        },
        "two_sample_history_estimator": {
            "gls_operator": "M2_dagger; for lambda>0 the block covariance is scalar*I_28, so GLS equals the Moore-Penrose least-squares operator",
            "raw_history_coordinate_rmse": pair_h_mean.tolist(),
            "raw_history_coordinate_rmse_cluster_se": pair_h_se.tolist(),
            "raw_history_pooled_rmse": _scalar_cluster_summary(pair_history_pooled),
            "reduced_state_coordinate_rmse": pair_r_mean.tolist(),
            "reduced_state_coordinate_rmse_cluster_se": pair_r_se.tolist(),
            "reduced_state_pooled_rmse": _scalar_cluster_summary(pair_r_pooled),
        },
    }


def _run_noise_level(
    level_index: int, noise_lambda: float, snr_db: int | None,
    systems: dict[str, Any], paths: np.ndarray, deterministic_means: np.ndarray,
    pair_inverse: np.ndarray, pair_condition_number: float, sigma_z_squared: float,
    forecast_rng: np.random.Generator,
) -> dict[str, Any]:
    transitions = TRANSITIONS
    projection = systems["projection"]
    reduced_projection = systems["reduced_projection"]
    prior_r = systems["reduced_stationary"]
    measurement_variance = noise_lambda * sigma_z_squared
    measurement_covariance = measurement_variance * np.eye(14, dtype=np.float64)
    solution = _riccati_solution(systems, measurement_covariance)
    origins = [128 + 256 * index for index in range(32)]
    gains, covariance_diagonal, origin_covariances = _observer_covariance_sequence(
        systems, solution, origins
    )
    discard = max(256, int(solution["iterations"]) + 20)
    coverage_gamma = 28.0 * np.finfo(np.float64).eps / (
        1.0 - 28.0 * np.finfo(np.float64).eps
    )
    if discard >= transitions - 20:
        raise RuntimeError("too few steady-state innovations remain for the frozen Q20 test")

    n_origin = len(origins)
    horizons = [1, 2, 4, 8, 16]
    horizon_count = len(horizons)
    joint_dimension = 17
    observer_rmse = np.empty((TRAJECTORIES, 21), dtype=np.float64)
    observer_pooled = np.empty(TRAJECTORIES, dtype=np.float64)
    coverage50 = np.empty((TRAJECTORIES, 21), dtype=np.float64)
    coverage90 = np.empty((TRAJECTORIES, 21), dtype=np.float64)
    pair_history_rmse = np.empty((TRAJECTORIES, 27), dtype=np.float64)
    pair_history_pooled = np.empty(TRAJECTORIES, dtype=np.float64)
    pair_r_rmse = np.empty((TRAJECTORIES, 21), dtype=np.float64)
    pair_r_pooled = np.empty(TRAJECTORIES, dtype=np.float64)
    trajectory_q = np.empty(TRAJECTORIES, dtype=np.float64)
    trajectory_p = np.empty(TRAJECTORIES, dtype=np.float64)
    trajectory_log_p: list[float | None] = []
    nullspace_residuals = np.zeros(TRAJECTORIES, dtype=np.float64)
    lag_effects = np.empty((TRAJECTORIES, 20), dtype=np.float64)
    energy_scores = np.empty((TRAJECTORIES, n_origin, horizon_count), dtype=np.float64)
    energy_mc_variances = np.empty_like(energy_scores)
    forecast_ranks = np.empty((TRAJECTORIES, n_origin, horizon_count), dtype=np.int16)
    forecast_coverage50 = np.empty(
        (TRAJECTORIES, n_origin, horizon_count, joint_dimension), dtype=np.float64
    )
    forecast_coverage90 = np.empty_like(forecast_coverage50)

    s_values = solution["S_eigenvalues_descending"]
    s_vectors_values, s_vectors = np.linalg.eigh(solution["S_infinity"])
    tau_s = solution["support_threshold"]
    innovation_support = s_vectors_values > tau_s
    support_vectors = s_vectors[:, innovation_support]
    null_vectors = s_vectors[:, ~innovation_support]
    inverse_sqrt = solution["S_inverse_sqrt"]
    c = systems["z_matrix"]
    a = systems["reduced_transition"]
    state_scale = np.sqrt(np.maximum(np.diag(prior_r), 0.0))
    if np.any(state_scale == 0.0):
        raise RuntimeError("stationary reduced state has a zero coordinate variance")

    for trajectory in range(TRAJECTORIES):
        if noise_lambda == 0.0:
            noise_seed = None
            measurement_noise = np.zeros((transitions, 14), dtype=np.float64)
        else:
            noise_seed = 20261210 + 100 * level_index + trajectory
            noise_rng = np.random.default_rng(noise_seed)
            measurement_noise = noise_rng.standard_normal((transitions, 14)) * math.sqrt(
                measurement_variance
            )
        observations = paths[trajectory, 1:] @ projection.T + measurement_noise
        centered_truth = paths[trajectory, 1:] - deterministic_means[1:]
        truth_r = centered_truth @ reduced_projection.T

        estimate = np.zeros(21, dtype=np.float64)
        innovations = np.empty((transitions, 14), dtype=np.float64)
        sum_squared = np.zeros(21, dtype=np.float64)
        hits50 = np.zeros(21, dtype=np.float64)
        hits90 = np.zeros(21, dtype=np.float64)
        origin_means: dict[int, np.ndarray] = {}
        for step in range(transitions):
            innovation = (
                observations[step] - projection @ deterministic_means[step + 1]
                - c @ estimate
            )
            innovations[step] = innovation
            estimate = a @ estimate + gains[step] @ innovation
            if noise_lambda == 0.0 and step >= 1:
                exact_history = np.concatenate(
                    (observations[step], observations[step - 1])
                ) @ pair_inverse.T
                estimate = exact_history[:21] - deterministic_means[step + 1, :21]
            error = estimate - truth_r[step]
            sum_squared += error * error
            standard_deviation = np.sqrt(covariance_diagonal[step + 1])
            interval50 = _COVERAGE_Z[0.5] * standard_deviation
            interval90 = _COVERAGE_Z[0.9] * standard_deviation
            if noise_lambda == 0.0:
                point_interval = standard_deviation == 0.0
                if np.any(point_interval):
                    equality_tolerance = (
                        coverage_gamma * pair_condition_number
                        * np.maximum(
                            1.0,
                            np.maximum(np.abs(estimate), np.abs(truth_r[step])),
                        )
                    )
                    interval50[point_interval] = equality_tolerance[point_interval]
                    interval90[point_interval] = equality_tolerance[point_interval]
            hits50 += np.abs(error) <= interval50
            hits90 += np.abs(error) <= interval90
            relative_state = step + 1
            if relative_state in origin_covariances:
                origin_means[relative_state] = estimate.copy()
        observer_rmse[trajectory] = np.sqrt(sum_squared / transitions) / state_scale
        observer_pooled[trajectory] = float(np.sqrt(np.mean(
            sum_squared / transitions / (state_scale * state_scale)
        )))
        coverage50[trajectory] = hits50 / transitions
        coverage90[trajectory] = hits90 / transitions

        pair_observations = np.concatenate((observations[1:], observations[:-1]), axis=1)
        raw_history = np.concatenate((
            paths[trajectory, 2:, :24], paths[trajectory, 1:-1, -3:]
        ), axis=1)
        recovered_history = pair_observations @ pair_inverse.T
        history_error = recovered_history - raw_history
        pair_history_rmse[trajectory] = np.sqrt(np.mean(history_error * history_error, axis=0))
        pair_history_pooled[trajectory] = float(np.sqrt(np.mean(history_error * history_error)))
        state_pair_error = history_error[:, :21]
        pair_r_rmse[trajectory] = np.sqrt(np.mean(state_pair_error * state_pair_error, axis=0))
        pair_r_pooled[trajectory] = float(np.sqrt(np.mean(state_pair_error * state_pair_error)))

        tail = innovations[discard:]
        if null_vectors.shape[1]:
            null_residual = tail @ null_vectors
            nullspace_residuals[trajectory] = float(np.max(
                np.linalg.norm(null_residual, axis=1)
                / np.maximum(1.0, np.linalg.norm(tail, axis=1)),
                initial=0.0,
            ))
        # Project the symmetric-whitened vector into an orthonormal support basis.
        # This is an isometry and keeps Q20 at the declared support dimension.
        whitened = tail @ inverse_sqrt.T @ support_vectors
        q_statistic, p_value, effects = _multivariate_ljung_box(whitened)
        trajectory_q[trajectory] = q_statistic
        trajectory_p[trajectory] = p_value
        log_p_value = float(chi2.logsf(
            q_statistic, solution["support_rank"] ** 2 * 20
        ))
        trajectory_log_p.append(log_p_value if math.isfinite(log_p_value) else None)
        lag_effects[trajectory] = effects

        for origin_index, origin in enumerate(origins):
            if origin not in origin_means:
                raise RuntimeError("observer did not retain a forecast-origin posterior mean")
            distributions = _forecast_moments(
                systems, origin_means[origin], origin_covariances[origin],
                deterministic_means, origin, horizons,
            )
            for horizon_index, horizon in enumerate(horizons):
                mean, covariance = distributions[horizon]
                target_state = paths[trajectory, origin + horizon]
                target = np.concatenate((target_state[:3], projection @ target_state))
                score, mc_variance, rank = _energy_score(
                    mean, covariance, target, forecast_rng
                )
                energy_scores[trajectory, origin_index, horizon_index] = score
                energy_mc_variances[trajectory, origin_index, horizon_index] = mc_variance
                forecast_ranks[trajectory, origin_index, horizon_index] = rank
                standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 0.0))
                forecast_coverage50[trajectory, origin_index, horizon_index] = (
                    np.abs(target - mean) <= _COVERAGE_Z[0.5] * standard_deviation
                )
                forecast_coverage90[trajectory, origin_index, horizon_index] = (
                    np.abs(target - mean) <= _COVERAGE_Z[0.9] * standard_deviation
                )

    fisher_statistic, fisher_p = _fisher_pvalue(trajectory_log_p)
    forecast_result: dict[str, Any] = {}
    for horizon_index, horizon in enumerate(horizons):
        trajectory_scores = energy_scores[:, :, horizon_index].mean(axis=1)
        score_mean, score_se = _cluster_mean_se(trajectory_scores)
        trajectory_mc_variance = energy_mc_variances[:, :, horizon_index].sum(axis=1) / (
            n_origin * n_origin
        )
        forecast_mcse = math.sqrt(float(trajectory_mc_variance.mean()) / TRAJECTORIES)
        h_summary: dict[str, Any] = {
            "mean_energy_score": float(score_mean),
            "energy_score_trajectory_cluster_se": float(score_se),
            "forecast_monte_carlo_se": forecast_mcse,
            "score_batches": 8,
            "forecast_draws_per_batch": 8,
            "total_forecast_draws_per_origin": 64,
            "forecast_covariance_rank_min": int(forecast_ranks[:, :, horizon_index].min()),
            "forecast_covariance_rank_max": int(forecast_ranks[:, :, horizon_index].max()),
        }
        for level, samples in ((0.5, forecast_coverage50), (0.9, forecast_coverage90)):
            by_trajectory_coordinate = samples[:, :, horizon_index].mean(axis=1)
            coordinate_mean, coordinate_se = _cluster_mean_se(by_trajectory_coordinate)
            pooled_cluster = by_trajectory_coordinate.mean(axis=1)
            h_summary[f"{int(level * 100)}_percent_coverage"] = {
                "mean_coverage": float(coordinate_mean.mean()),
                "trajectory_cluster_se": float(
                    np.std(pooled_cluster, ddof=1) / math.sqrt(TRAJECTORIES)
                ),
                "coverage_by_coordinate": coordinate_mean.tolist(),
                "coverage_cluster_se_by_coordinate": coordinate_se.tolist(),
            }
        forecast_result[str(horizon)] = h_summary

    median_lag_effects = np.median(lag_effects, axis=0)
    return {
        "lambda": float(noise_lambda),
        "nominal_snr_db": snr_db,
        "observer_mean_implementation": (
            "Use the latest exact two-Z sufficient statistic after the first update; full-rank M2 makes this identical to the all-history noiseless posterior mean and prevents roundoff growth under the reported observer error transition."
            if noise_lambda == 0.0 else
            "Use correlated-noise Kalman updates with the transient gain, then K_infinity after the frozen discard count."
        ),
        "posterior_coverage_numeric_rule": (
            {
                "zero_variance_interval": "Count as covered within gamma_28*kappa_2(M2)*max(1,|estimate|,|truth|), the numerical equality tolerance for the exact noiseless point posterior; positive-variance intervals are unchanged.",
                "gamma_28": float(coverage_gamma),
                "condition_number_2_M2": float(pair_condition_number),
            } if noise_lambda == 0.0 else None
        ),
        "measurement_noise_variance_per_coordinate": float(measurement_variance),
        "measurement_noise_seed_base": 20261210,
        "measurement_noise_seeds_by_trajectory": [
            None if noise_lambda == 0.0 else 20261210 + 100 * level_index + trajectory
            for trajectory in range(TRAJECTORIES)
        ],
        "riccati": {
            "convergence_iterations": int(solution["iterations"]),
            "last_relative_change": float(solution["last_relative_change"]),
            "denominator_floor": float(solution["denominator_floor"]),
            "zero_covariance_roundoff_floor": float(
                solution["zero_covariance_roundoff_floor"]
            ),
            "K_infinity": solution["K_infinity"].tolist(),
            "S_infinity": solution["S_infinity"].tolist(),
            "S_infinity_eigenvalues_descending": s_values.tolist(),
            "innovation_support_threshold": float(solution["support_threshold"]),
            "innovation_support_rank": int(solution["support_rank"]),
            "process_measurement_cross_covariance_N": solution[
                "process_measurement_cross_covariance"
            ].tolist(),
            "observer_error_transition_spectral_radius": solution[
                "observer_spectral_radius"
            ],
            "steady_state_covariance_frobenius_norm": float(
                np.linalg.norm(solution["P_infinity"], ord="fro")
            ),
            "steady_state_covariance_trace": float(np.trace(solution["P_infinity"])),
            "steady_state_covariance_eigenvalues_descending": np.sort(
                np.linalg.eigvalsh(solution["P_infinity"])
            )[::-1].tolist(),
            "steady_state_gain_used_after_filter_updates": int(discard),
        },
        "zero_noise_covariance_collapse_diagnostic": (
            {
                "roundoff_cleanup_threshold_frobenius": float(
                    solution["zero_covariance_roundoff_floor"]
                ),
                "roundoff_cleanup_applied": bool(
                    np.linalg.norm(solution["P_infinity"], ord="fro")
                    <= solution["zero_covariance_roundoff_floor"]
                ),
                "steady_state_covariance_trace": float(np.trace(solution["P_infinity"])),
                "steady_state_covariance_frobenius_norm": float(
                    np.linalg.norm(solution["P_infinity"], ord="fro")
                ),
                "ratio_to_initial_P_R_frobenius_norm": float(
                    np.linalg.norm(solution["P_infinity"], ord="fro")
                    / np.linalg.norm(prior_r, ord="fro")
                ),
                "diagnostic_only_no_additional_acceptance_threshold": True,
            } if noise_lambda == 0.0 else None
        ),
        "observer_state_metrics": _metric_summary(
            observer_rmse, observer_pooled, coverage50, coverage90,
            pair_history_rmse, pair_history_pooled, pair_r_rmse, pair_r_pooled,
        ),
        "innovation_whiteness": {
            "filter_updates_discarded": int(discard),
            "steady_state_innovation_support_rank": int(solution["support_rank"]),
            "whitening_coordinates": "orthogonal support coordinates of symmetric inverse-square-root-whitened innovations; Frobenius lag norms are unchanged",
            "trajectory_Q20": trajectory_q.tolist(),
            "trajectory_p_values": trajectory_p.tolist(),
            "trajectory_log_p_values": trajectory_log_p,
            "fisher_combined_Q20": fisher_statistic,
            "fisher_combined_p_value": fisher_p,
            "holm_adjusted_p_value": None,
            "familywise_alpha": 0.05,
            "trajectory_nullspace_residual_max": float(nullspace_residuals.max(initial=0.0)),
            "trajectory_nullspace_residuals": nullspace_residuals.tolist(),
            "median_frobenius_lag_correlation_by_lag_1_to_20": median_lag_effects.tolist(),
            "mean_frobenius_lag_correlation_by_lag_1_to_20": lag_effects.mean(axis=0).tolist(),
            "maximum_frobenius_lag_correlation_by_lag_1_to_20": lag_effects.max(axis=0).tolist(),
            "degrees_of_freedom_per_trajectory": int(solution["support_rank"] ** 2 * 20),
            "independent_trajectory_p_values": TRAJECTORIES,
        },
        "future_joint_generation": {
            "target": "[X_(t+h); Z_(t+h)] conditional on observations through t and known controls",
            "forecast_origins_relative_to_global_transition_10000": origins,
            "horizons": horizons,
            "origin_aggregation": "average origins within each trajectory before trajectory-cluster uncertainty",
            "metrics_by_horizon": forecast_result,
        },
    }


def _run_full(
    protocol: dict[str, Any], systems: dict[str, Any], paths: np.ndarray,
    means: np.ndarray, path_sha256: str, runner_sha256: str,
    noiseless_result_sha256: str,
) -> dict[str, Any]:
    if protocol["simulation_and_metrics"]["trajectories"] != TRAJECTORIES:
        raise ValueError("frozen P4-B trajectory count differs from runner constants")
    if protocol["simulation_and_metrics"]["transitions_per_trajectory"] != TRANSITIONS:
        raise ValueError("frozen P4-B transition count differs from runner constants")
    if int(protocol["simulation_and_metrics"]["process_seed"]) != 20261201:
        raise ValueError("frozen P4-B process seed differs from runner constants")

    pair_matrix = systems["pair_matrix"]
    pair_inverse, singular_values, pair_rank, _ = _pinv_from_svd(
        pair_matrix, np.finfo(np.float64).eps * max(pair_matrix.shape)
    )
    if pair_rank != 27:
        raise RuntimeError("two-observation map is not full column rank")
    pair_condition_number = float(singular_values[0] / singular_values[-1])
    sigma_z_squared = float(np.trace(
        systems["projection"] @ systems["full_stationary"] @ systems["projection"].T
    ) / 14.0)
    lambdas = [float(value) for value in
               protocol["measurement_noise_design"]["relative_variance_levels_lambda"]]
    snr_values: list[int | None] = [None] + [
        int(value) for value in protocol["measurement_noise_design"]["nominal_snr_db_for_nonzero_levels"]
    ]
    if len(lambdas) != 5 or len(snr_values) != 5:
        raise ValueError("frozen P4-B noise-level grid has an unexpected shape")
    forecast_rng = np.random.default_rng(FORECAST_SEED)
    level_results = [
        _run_noise_level(
            level_index, noise_lambda, snr_values[level_index], systems, paths,
            means, pair_inverse, pair_condition_number, sigma_z_squared, forecast_rng,
        )
        for level_index, noise_lambda in enumerate(lambdas)
    ]
    adjusted = _holm_adjust([
        float(item["innovation_whiteness"]["fisher_combined_p_value"])
        for item in level_results
    ])
    for item, adjusted_p in zip(level_results, adjusted, strict=True):
        item["innovation_whiteness"]["holm_adjusted_p_value"] = float(adjusted_p)
    return {
        "schema": "magi_p4b_causal_observer_result_v1",
        "stage": "correlated_observer_two_sample_gls_and_future_generation",
        "protocol_sha256": systems["protocol_sha256"],
        "p2_protocol_sha256": systems["p2_protocol_sha256"],
        "projection_array_sha256": systems["projection_sha256"],
        "runner_sha256": runner_sha256,
        "noiseless_result_sha256_reviewed_before_noise": noiseless_result_sha256,
        "process_paths_sha256": path_sha256,
        "process_seed": 20261201,
        "trajectory_count": TRAJECTORIES,
        "transitions_per_trajectory": TRANSITIONS,
        "deterministic_mean_initialization_global_transition": 10000,
        "deterministic_control_schedule": "u_t=[sin(2*pi*t/37), cos(2*pi*t/83)] at global transition indices",
        "stationary_process": {
            "relative_lyapunov_residual": systems["full_stationary_residual"],
            "fixed_point_iterations": systems["full_stationary_iterations"],
            "sigma_Z_squared": sigma_z_squared,
        },
        "two_observation_map": {
            "shape": [int(value) for value in pair_matrix.shape],
            "numerical_column_rank": pair_rank,
            "condition_number_2": pair_condition_number,
            "gls_reduction": "R2=lambda*sigma_Z_squared*I_28, so for lambda>0 the GLS operator is exactly M2_dagger; lambda=0 uses M2_dagger",
        },
        "forecast_rng": {
            "seed": FORECAST_SEED,
            "generator": "numpy default_rng",
            "draws_per_forecast_origin": 64,
            "score_batches": 8,
            "draws_per_score_batch": 8,
            "energy_score_estimator": "unbiased within-batch U-statistic using distinct pairs among each batch's eight draws",
        },
        "riccati_numerics": {
            "covariance_update": "correlated-noise Joseph form, algebraically equivalent to A P A.T + Q - K S K.T for the optimal support-restricted gain",
            "zero_noise_roundoff_cleanup": "set P to zero only when ||P||_F <= eps64*max(1,||P_R||_F), the frozen convergence denominator floor",
        },
        "measurement_noise_levels": level_results,
        "holm_familywise_alpha": 0.05,
        "inferential_scope": "Frozen 3D/8-frame/24D P2-C synthetic process only; no empirical or MAGI claim.",
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    protocol, systems = _load_system(args.protocol)
    runner_sha256 = _sha256(Path(__file__).read_bytes())
    paths, means, path_sha256 = _generate_process_paths(systems)
    noiseless = _noiseless_analysis(
        systems, paths, path_sha256, runner_sha256
    )
    if args.stage == "noiseless":
        _write_json(args.noiseless_output, noiseless)
        return noiseless

    phase1_bytes = args.noiseless_output.read_bytes()
    phase1_sha256 = _sha256(phase1_bytes)
    if args.reviewed_noiseless_result_sha256 != phase1_sha256:
        raise ValueError("--reviewed-noiseless-result-sha256 must match the reviewed phase-one artifact")
    phase1 = json.loads(phase1_bytes)
    if (not phase1.get("passed")
            or phase1.get("protocol_sha256") != systems["protocol_sha256"]
            or phase1.get("runner_sha256") != runner_sha256
            or phase1.get("process_paths_sha256") != path_sha256):
        raise ValueError("reviewed phase-one artifact does not match this run or failed its gate")
    result = _run_full(
        protocol, systems, paths, means, path_sha256, runner_sha256, phase1_sha256
    )
    _write_json(args.output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("noiseless", "full"), default="noiseless")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--noiseless-output", type=Path, default=DEFAULT_NOISELESS_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--reviewed-noiseless-result-sha256", default="")
    args = parser.parse_args()
    result = run(args)
    if args.stage == "noiseless":
        print(json.dumps({
            "stage": result["stage"],
            "passed": result["passed"],
            "numerical_rank": result["two_observation_map"]["numerical_column_rank"],
            "condition_number_2": result["two_observation_map"]["condition_number_2"],
            "one_observation_conditional_rank": result["one_observation_lower_bound"][
                "conditional_covariance_rank"
            ],
            "process_paths_sha256": result["process_paths_sha256"],
        }, sort_keys=True))
    else:
        print(json.dumps({
            "stage": result["stage"],
            "noise_levels": len(result["measurement_noise_levels"]),
            "process_paths_sha256": result["process_paths_sha256"],
            "output": str(args.output),
        }, sort_keys=True))


if __name__ == "__main__":
    main()

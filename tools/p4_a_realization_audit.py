#!/usr/bin/env python3
"""Execute the frozen, deterministic P4-A realization and minimality audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

def control_at(global_transition: int) -> np.ndarray:
    return np.array([
        np.sin(2.0 * np.pi * global_transition / 37.0),
        np.cos(2.0 * np.pi * global_transition / 83.0),
    ], dtype=np.float64)

ROOT = Path(__file__).resolve().parents[1]
FROZEN_PROTOCOL_SHA256 = "7fcf4e7863520511844cb76c9a2bf5d13d843bce4514c98b5f2e4630a71d9257"
ABS_TOL = 1e-12
REL_TOL = 1e-12
RANK_RELATIVE_TOLERANCES = (1e-8, 1e-10, 1e-12)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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
        updated = (updated + updated.T) * 0.5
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
        raise RuntimeError("discrete Lyapunov iteration did not converge")

    residual = covariance - transition @ covariance @ transition.T - process_covariance
    residual_scale = max(
        float(np.linalg.norm(covariance, ord="fro")),
        process_norm,
        np.finfo(np.float64).tiny,
    )
    relative_residual = float(np.linalg.norm(residual, ord="fro")) / residual_scale
    if relative_residual > residual_tolerance:
        raise RuntimeError("discrete Lyapunov residual exceeds 1e-12")
    return covariance, relative_residual, iteration


def _comparison(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise ValueError(f"comparison shape mismatch: {reference.shape} vs {candidate.shape}")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        raise ValueError("non-finite value in P4-A comparison")
    difference = candidate - reference
    max_absolute = float(np.max(np.abs(difference))) if difference.size else 0.0
    difference_norm = float(np.linalg.norm(difference.ravel()))
    reference_norm = float(np.linalg.norm(reference.ravel()))
    near_zero = reference_norm <= ABS_TOL
    relative = None if near_zero else difference_norm / reference_norm
    passed = max_absolute <= ABS_TOL and (relative is None or relative <= REL_TOL)
    return {
        "candidate_frobenius_norm": float(np.linalg.norm(candidate.ravel())),
        "max_absolute_error": max_absolute,
        "near_zero_reference_uses_absolute_tolerance_only": near_zero,
        "reference_frobenius_norm": reference_norm,
        "relative_frobenius_error": relative,
        "passed": bool(passed),
    }


def _aggregate(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    relative = [
        item["relative_frobenius_error"]
        for item in comparisons
        if item["relative_frobenius_error"] is not None
    ]
    return {
        "comparison_count": len(comparisons),
        "max_absolute_error": max(
            (item["max_absolute_error"] for item in comparisons), default=0.0
        ),
        "max_relative_frobenius_error_non_near_zero": max(relative, default=0.0),
        "near_zero_reference_count": sum(
            item["near_zero_reference_uses_absolute_tolerance_only"]
            for item in comparisons
        ),
        "passed": all(item["passed"] for item in comparisons),
    }


def _mean_sequence(
    transition: np.ndarray,
    control_matrix: np.ndarray,
    output_matrix: np.ndarray,
    output_control: np.ndarray,
    initial_mean: np.ndarray,
    controls: list[np.ndarray],
) -> np.ndarray:
    state = np.asarray(initial_mean, dtype=np.float64).copy()
    outputs = np.empty((len(controls), output_matrix.shape[0]), dtype=np.float64)
    for index, control in enumerate(controls):
        outputs[index] = output_matrix @ state + output_control @ control
        state = transition @ state + control_matrix @ control
    return outputs


def _joint_future_covariance(
    transition: np.ndarray,
    noise_injection: np.ndarray,
    innovation_covariance: np.ndarray,
    output_matrix: np.ndarray,
    output_noise: np.ndarray,
    initial_covariance: np.ndarray,
    horizon: int,
) -> np.ndarray:
    state_dimension = transition.shape[0]
    output_dimension = output_matrix.shape[0]
    joint = np.zeros((horizon * output_dimension, horizon * output_dimension), dtype=np.float64)
    state_covariance = np.asarray(initial_covariance, dtype=np.float64).copy()
    state_to_past_outputs = np.empty((state_dimension, 0), dtype=np.float64)
    process_covariance = noise_injection @ innovation_covariance @ noise_injection.T
    output_innovation_covariance = output_noise @ innovation_covariance @ output_noise.T
    process_output_cross = noise_injection @ innovation_covariance @ output_noise.T

    for step in range(horizon):
        block = slice(step * output_dimension, (step + 1) * output_dimension)
        joint[block, block] = (
            output_matrix @ state_covariance @ output_matrix.T
            + output_innovation_covariance
        )
        if step:
            cross_with_past = output_matrix @ state_to_past_outputs
            joint[block, :step * output_dimension] = cross_with_past
            joint[:step * output_dimension, block] = cross_with_past.T

        new_state_to_current_output = (
            transition @ state_covariance @ output_matrix.T + process_output_cross
        )
        state_to_past_outputs = np.concatenate(
            (transition @ state_to_past_outputs, new_state_to_current_output), axis=1
        )
        state_covariance = (
            transition @ state_covariance @ transition.T + process_covariance
        )
        state_covariance = (state_covariance + state_covariance.T) * 0.5

    return (joint + joint.T) * 0.5


def _innovation_responses(
    transition: np.ndarray,
    noise_injection: np.ndarray,
    output_matrix: np.ndarray,
    output_noise: np.ndarray,
    lag_count: int,
) -> np.ndarray:
    responses = np.empty(
        (lag_count, output_matrix.shape[0], noise_injection.shape[1]), dtype=np.float64
    )
    state_response = noise_injection.copy()
    for lag in range(lag_count):
        if lag == 0:
            responses[lag] = output_noise
        else:
            responses[lag] = output_matrix @ state_response
            state_response = transition @ state_response
    return responses


def _lag_covariances(
    transition: np.ndarray,
    noise_injection: np.ndarray,
    innovation_covariance: np.ndarray,
    output_matrix: np.ndarray,
    output_noise: np.ndarray,
    stationary: np.ndarray,
    max_lag: int,
) -> list[np.ndarray]:
    gamma = [
        output_matrix @ stationary @ output_matrix.T
        + output_noise @ innovation_covariance @ output_noise.T
    ]
    state_output_cross = (
        transition @ stationary @ output_matrix.T
        + noise_injection @ innovation_covariance @ output_noise.T
    )
    for _lag in range(1, max_lag + 1):
        gamma.append(output_matrix @ state_output_cross)
        state_output_cross = transition @ state_output_cross
    return gamma


def _hankel(gamma: list[np.ndarray], p: int, q: int) -> np.ndarray:
    block_dimension = gamma[0].shape[0]
    matrix = np.empty((p * block_dimension, q * block_dimension), dtype=np.float64)
    for row in range(p):
        row_slice = slice(row * block_dimension, (row + 1) * block_dimension)
        for column in range(q):
            column_slice = slice(column * block_dimension, (column + 1) * block_dimension)
            matrix[row_slice, column_slice] = gamma[row + column + 1]
    return matrix


def _rank_profile(matrix: np.ndarray) -> dict[str, Any]:
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    sigma_max = float(singular_values[0]) if singular_values.size else 0.0
    machine_threshold = (
        np.finfo(np.float64).eps * max(matrix.shape) * sigma_max
    )
    thresholds = {"machine": machine_threshold}
    thresholds.update(
        {f"relative_{relative:.0e}": relative * sigma_max
         for relative in RANK_RELATIVE_TOLERANCES}
    )
    ranks: dict[str, Any] = {}
    for name, threshold in thresholds.items():
        rank = int(np.count_nonzero(singular_values > threshold))
        smallest = float(singular_values[rank - 1]) if rank else None
        ranks[name] = {
            "rank": rank,
            "smallest_retained_singular_value": smallest,
            "threshold": float(threshold),
            "retained_condition_number": (
                sigma_max / smallest if smallest is not None and smallest > 0.0 else None
            ),
        }
    return {
        "matrix_shape": [int(value) for value in matrix.shape],
        "rank_sensitivity": ranks,
        "singular_values_descending": [float(value) for value in singular_values],
        "sigma_max": sigma_max,
    }


def _load_systems(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = _sha256(protocol_bytes)
    if protocol_sha != FROZEN_PROTOCOL_SHA256:
        raise ValueError("P4-A protocol hash differs from the frozen protocol")
    protocol = json.loads(protocol_bytes)
    if protocol.get("status") != "frozen_before_p4_sampling":
        raise ValueError("P4-A protocol is not frozen for execution")

    source = protocol["source_artifacts"]
    p2_path = ROOT / source["generator_protocol"]
    p2_bytes = p2_path.read_bytes()
    p2_sha = _sha256(p2_bytes)
    if p2_sha != source["generator_protocol_sha256"]:
        raise ValueError("P2-C generator protocol hash differs from frozen P4-A")
    p2_protocol = json.loads(p2_bytes)
    process = p2_protocol["synthetic_process"]
    observation_dimension = int(process["observation_dimension"])
    history_length = int(process["history_length"])
    full_dimension = observation_dimension * history_length
    projected_dimension = int(process["projected_state_dimension"])
    process_spec = process["conditional_mean"]
    control = np.asarray(process_spec["D"], dtype=np.float64)
    omega = np.asarray(process["innovation_covariance"], dtype=np.float64)

    shift = np.zeros((full_dimension, full_dimension), dtype=np.float64)
    injection = np.zeros((full_dimension, observation_dimension), dtype=np.float64)
    identity = np.eye(observation_dimension, dtype=np.float64)
    for block in range(history_length - 1):
        shift[(block + 1) * observation_dimension:(block + 2) * observation_dimension,
              block * observation_dimension:(block + 1) * observation_dimension] = identity
    injection[:observation_dimension] = identity

    observation_map = np.zeros((observation_dimension, full_dimension), dtype=np.float64)
    for block, name in ((0, "A0"), (2, "A2"), (5, "A5")):
        start = block * observation_dimension
        observation_map[:, start:start + observation_dimension] = np.asarray(
            process_spec[name], dtype=np.float64
        )

    projection_seed = int(process["projection"]["seed"])
    rng = np.random.default_rng(projection_seed)
    orthogonal, _ = np.linalg.qr(
        rng.standard_normal((full_dimension, projected_dimension)), mode="reduced"
    )
    projection = orthogonal.T.copy()
    projection_sha = _sha256(np.ascontiguousarray(projection).view(np.uint8).tobytes())
    if projection_sha != source["projection_array_sha256"]:
        raise ValueError("regenerated projection hash differs from frozen P4-A")
    if not np.allclose(projection @ projection.T,
                       np.eye(projected_dimension), rtol=0.0, atol=1e-12):
        raise ValueError("pinned projection rows fail the orthogonality check")

    transition = shift + injection @ observation_map
    state_control = injection @ control
    process_covariance = injection @ omega @ injection.T

    state_dimension = observation_dimension * (history_length - 1)
    reduced_projection = np.zeros((state_dimension, full_dimension), dtype=np.float64)
    reduced_projection[:, :state_dimension] = np.eye(state_dimension)
    reduced_shift = np.zeros((state_dimension, state_dimension), dtype=np.float64)
    for block in range(history_length - 2):
        reduced_shift[(block + 1) * observation_dimension:(block + 2) * observation_dimension,
                      block * observation_dimension:(block + 1) * observation_dimension] = identity
    reduced_injection = np.zeros((state_dimension, observation_dimension), dtype=np.float64)
    reduced_injection[:observation_dimension] = identity
    reduced_map = observation_map[:, :state_dimension]
    reduced_transition = reduced_shift + reduced_injection @ reduced_map
    reduced_control = reduced_injection @ control
    reduced_process_covariance = reduced_injection @ omega @ reduced_injection.T

    p2_blocks = [
        projection[:, block * observation_dimension:(block + 1) * observation_dimension]
        for block in range(history_length)
    ]
    z_matrix = projection @ transition
    z_direct = projection @ injection
    z_control = projection @ state_control
    reduced_z_matrix = p2_blocks[0] @ reduced_map + np.hstack(p2_blocks[1:])
    reduced_z_direct = p2_blocks[0]
    reduced_z_control = p2_blocks[0] @ control

    full_outputs = {
        "X": {
            "C": observation_map,
            "D": control,
            "E": identity,
        },
        "Z": {
            "C": z_matrix,
            "D": z_control,
            "E": z_direct,
        },
        "joint_Y": {
            "C": np.vstack((observation_map, z_matrix)),
            "D": np.vstack((control, z_control)),
            "E": np.vstack((identity, z_direct)),
        },
    }
    reduced_outputs = {
        "X": {
            "C": reduced_map,
            "D": control,
            "E": identity,
        },
        "Z": {
            "C": reduced_z_matrix,
            "D": reduced_z_control,
            "E": reduced_z_direct,
        },
        "joint_Y": {
            "C": np.vstack((reduced_map, reduced_z_matrix)),
            "D": np.vstack((control, reduced_z_control)),
            "E": np.vstack((identity, reduced_z_direct)),
        },
    }

    systems = {
        "full": {
            "A": transition,
            "G": state_control,
            "J": injection,
            "Q": process_covariance,
            "outputs": full_outputs,
        },
        "reduced": {
            "A": reduced_transition,
            "G": reduced_control,
            "J": reduced_injection,
            "Q": reduced_process_covariance,
            "outputs": reduced_outputs,
        },
        "metadata": {
            "p4_protocol_sha256": protocol_sha,
            "p2_protocol_sha256": p2_sha,
            "projection_array_sha256": projection_sha,
            "full_state_dimension": full_dimension,
            "reduced_state_dimension": state_dimension,
            "observation_dimension": observation_dimension,
            "projected_dimension": projected_dimension,
            "innovation_covariance": omega,
            "full_transition": transition,
            "reduced_transition": reduced_transition,
            "reduced_state_projection": reduced_projection,
            "history_projection": projection,
            "observation_map": observation_map,
            "reduced_observation_map": reduced_map,
        },
    }
    return protocol, systems


def _deterministic_mean_at(
    transition: np.ndarray, control_matrix: np.ndarray, index: int
) -> np.ndarray:
    mean = np.zeros(transition.shape[0], dtype=np.float64)
    for global_index in range(index):
        mean = transition @ mean + control_matrix @ control_at(global_index)
    return mean


def run_audit(protocol_path: Path) -> dict[str, Any]:
    protocol, systems = _load_systems(protocol_path)
    full = systems["full"]
    reduced = systems["reduced"]
    metadata = systems["metadata"]
    omega = metadata["innovation_covariance"]
    full_dimension = metadata["full_state_dimension"]
    reduced_dimension = metadata["reduced_state_dimension"]
    horizon = 64
    identity_reduced = metadata["reduced_state_projection"]

    stationary_full, full_residual, full_iterations = _stationary_covariance(
        full["A"], full["Q"]
    )
    stationary_reduced, reduced_residual, reduced_iterations = _stationary_covariance(
        reduced["A"], reduced["Q"]
    )
    stationary_block = (
        identity_reduced @ stationary_full @ identity_reduced.T
    )
    stationary_comparison = _comparison(stationary_block, stationary_reduced)

    zero_controls = [np.zeros(full["G"].shape[1], dtype=np.float64) for _ in range(horizon)]
    equivalence: dict[str, Any] = {
        "tolerances": {
            "absolute": ABS_TOL,
            "relative_frobenius_for_non_near_zero_references": REL_TOL,
            "near_zero_rule": "Reference Frobenius norm <= absolute tolerance uses absolute error only.",
        },
        "initial_basis": {},
        "control_impulses": {},
        "global_sinusoidal_control": {},
        "joint_future_covariance": {},
        "innovation_responses": {},
        "stationary_covariance": {
            "full_24d": {
                "fixed_point_iterations": full_iterations,
                "relative_lyapunov_residual": full_residual,
            },
            "reduced_21d": {
                "fixed_point_iterations": reduced_iterations,
                "relative_lyapunov_residual": reduced_residual,
            },
            "reduced_vs_full_principal_block": stationary_comparison,
        },
    }
    all_equivalence_comparisons: list[dict[str, Any]] = [stationary_comparison]

    basis_comparisons: dict[str, list[dict[str, Any]]] = {
        name: [] for name in full["outputs"]
    }
    basis = np.eye(full_dimension, dtype=np.float64)
    for column in range(full_dimension):
        initial_full = basis[:, column]
        initial_reduced = identity_reduced @ initial_full
        for name in full["outputs"]:
            reference = _mean_sequence(
                full["A"], full["G"], full["outputs"][name]["C"],
                full["outputs"][name]["D"], initial_full, zero_controls,
            )
            candidate = _mean_sequence(
                reduced["A"], reduced["G"], reduced["outputs"][name]["C"],
                reduced["outputs"][name]["D"], initial_reduced, zero_controls,
            )
            basis_comparisons[name].append(_comparison(reference, candidate))
    zero_mean_comparisons: dict[str, dict[str, Any]] = {}
    for name in full["outputs"]:
        reference = _mean_sequence(
            full["A"], full["G"], full["outputs"][name]["C"],
            full["outputs"][name]["D"], np.zeros(full_dimension), zero_controls,
        )
        candidate = _mean_sequence(
            reduced["A"], reduced["G"], reduced["outputs"][name]["C"],
            reduced["outputs"][name]["D"], np.zeros(reduced_dimension), zero_controls,
        )
        zero_mean_comparisons[name] = _comparison(reference, candidate)
        basis_comparisons[name].append(zero_mean_comparisons[name])
        equivalence["initial_basis"][name] = _aggregate(basis_comparisons[name])
        equivalence["initial_basis"][name]["coordinate_basis_count"] = full_dimension
        equivalence["initial_basis"][name]["includes_zero_mean_control_case"] = True
        all_equivalence_comparisons.extend(basis_comparisons[name])

    impulse_results: dict[str, Any] = {}
    for name in full["outputs"]:
        by_channel: dict[str, Any] = {}
        channel_comparisons: list[dict[str, Any]] = []
        for channel in range(full["G"].shape[1]):
            comparisons: list[dict[str, Any]] = []
            for offset in range(horizon):
                controls = [np.zeros(full["G"].shape[1], dtype=np.float64)
                            for _ in range(horizon)]
                controls[offset][channel] = 1.0
                reference = _mean_sequence(
                    full["A"], full["G"], full["outputs"][name]["C"],
                    full["outputs"][name]["D"], np.zeros(full_dimension), controls,
                )
                candidate = _mean_sequence(
                    reduced["A"], reduced["G"], reduced["outputs"][name]["C"],
                    reduced["outputs"][name]["D"], np.zeros(reduced_dimension), controls,
                )
                comparisons.append(_comparison(reference, candidate))
            by_channel[str(channel)] = _aggregate(comparisons)
            by_channel[str(channel)]["impulse_offsets"] = horizon
            channel_comparisons.extend(comparisons)
        impulse_results[name] = _aggregate(channel_comparisons)
        impulse_results[name]["per_control_channel"] = by_channel
        all_equivalence_comparisons.extend(channel_comparisons)
    equivalence["control_impulses"] = impulse_results

    global_start = 10_000
    full_start_mean = _deterministic_mean_at(full["A"], full["G"], global_start)
    reduced_start_mean = identity_reduced @ full_start_mean
    global_controls = [control_at(global_start + offset) for offset in range(horizon)]
    for name in full["outputs"]:
        reference = _mean_sequence(
            full["A"], full["G"], full["outputs"][name]["C"],
            full["outputs"][name]["D"], full_start_mean, global_controls,
        )
        candidate = _mean_sequence(
            reduced["A"], reduced["G"], reduced["outputs"][name]["C"],
            reduced["outputs"][name]["D"], reduced_start_mean, global_controls,
        )
        metric = _comparison(reference, candidate)
        equivalence["global_sinusoidal_control"][name] = metric
        all_equivalence_comparisons.append(metric)
    equivalence["global_sinusoidal_control"]["global_start_transition"] = global_start

    covariance_initializations = {
        "fixed_initial_state": (
            np.zeros((full_dimension, full_dimension), dtype=np.float64),
            np.zeros((reduced_dimension, reduced_dimension), dtype=np.float64),
        ),
        "stationary_initial_covariance": (stationary_full, stationary_reduced),
    }
    for initialization, (full_p0, reduced_p0) in covariance_initializations.items():
        equivalence["joint_future_covariance"][initialization] = {}
        for name in full["outputs"]:
            full_joint = _joint_future_covariance(
                full["A"], full["J"], omega, full["outputs"][name]["C"],
                full["outputs"][name]["E"], full_p0, horizon,
            )
            reduced_joint = _joint_future_covariance(
                reduced["A"], reduced["J"], omega, reduced["outputs"][name]["C"],
                reduced["outputs"][name]["E"], reduced_p0, horizon,
            )
            dimension = full["outputs"][name]["C"].shape[0]
            comparisons = []
            for step_horizon in range(1, horizon + 1):
                end = step_horizon * dimension
                metric = _comparison(full_joint[:end, :end], reduced_joint[:end, :end])
                metric["horizon"] = step_horizon
                comparisons.append(metric)
            aggregate = _aggregate(comparisons)
            aggregate["by_horizon"] = comparisons
            equivalence["joint_future_covariance"][initialization][name] = aggregate
            all_equivalence_comparisons.extend(comparisons)

    for name in full["outputs"]:
        reference = _innovation_responses(
            full["A"], full["J"], full["outputs"][name]["C"],
            full["outputs"][name]["E"], horizon,
        )
        candidate = _innovation_responses(
            reduced["A"], reduced["J"], reduced["outputs"][name]["C"],
            reduced["outputs"][name]["E"], horizon,
        )
        metric = _comparison(reference, candidate)
        metric["lag_count"] = horizon
        metric["innovation_coordinate_count"] = omega.shape[0]
        equivalence["innovation_responses"][name] = metric
        all_equivalence_comparisons.append(metric)

    equivalence_passed = all(item["passed"] for item in all_equivalence_comparisons)
    equivalence["overall"] = _aggregate(all_equivalence_comparisons)
    equivalence["overall"]["passed"] = bool(equivalence_passed)

    max_hankel_lag = 2 * 64 - 1
    minimality: dict[str, Any] = {
        "primary_output": "Z",
        "covariance_formula": "Gamma_0=C P C^T+E Omega E^T; Gamma_l=C A^(l-1)(A P C^T+J Omega E^T), l>=1.",
        "gamma_sequence_comparison": {},
        "hankel": {},
        "stochastic_reachability": {},
        "observability": {},
    }
    full_gamma: dict[str, list[np.ndarray]] = {}
    reduced_gamma: dict[str, list[np.ndarray]] = {}
    for name in full["outputs"]:
        full_gamma[name] = _lag_covariances(
            full["A"], full["J"], omega, full["outputs"][name]["C"],
            full["outputs"][name]["E"], stationary_full, max_hankel_lag,
        )
        reduced_gamma[name] = _lag_covariances(
            reduced["A"], reduced["J"], omega, reduced["outputs"][name]["C"],
            reduced["outputs"][name]["E"], stationary_reduced, max_hankel_lag,
        )
        gamma_metric = _comparison(
            np.stack(full_gamma[name]), np.stack(reduced_gamma[name])
        )
        gamma_metric["lag_count_including_zero"] = max_hankel_lag + 1
        minimality["gamma_sequence_comparison"][name] = gamma_metric

        output_hankels: dict[str, Any] = {}
        for block_size in (32, 64):
            oracle_hankel = _hankel(full_gamma[name], block_size, block_size)
            reduced_hankel = _hankel(reduced_gamma[name], block_size, block_size)
            output_hankels[str(block_size)] = {
                "24d_oracle": _rank_profile(oracle_hankel),
                "reduced_vs_oracle_hankel": _comparison(oracle_hankel, reduced_hankel),
            }
        minimality["hankel"][name] = output_hankels

    chol_omega = np.linalg.cholesky(omega)
    reachability_blocks = []
    reachability_power = np.eye(reduced_dimension, dtype=np.float64)
    for _ in range(reduced_dimension):
        reachability_blocks.append(reachability_power @ reduced["J"] @ chol_omega)
        reachability_power = reduced["A"] @ reachability_power
    reachability_matrix = np.concatenate(reachability_blocks, axis=1)
    minimality["stochastic_reachability"] = _rank_profile(reachability_matrix)

    observability_blocks = []
    observability_power = np.eye(reduced_dimension, dtype=np.float64)
    z_output = reduced["outputs"]["Z"]["C"]
    for _ in range(reduced_dimension):
        observability_blocks.append(z_output @ observability_power)
        observability_power = observability_power @ reduced["A"]
    observability_matrix = np.concatenate(observability_blocks, axis=0)
    minimality["observability"] = _rank_profile(observability_matrix)

    primary_ranks = []
    for block_size in (32, 64):
        profile = minimality["hankel"]["Z"][str(block_size)]["24d_oracle"]["rank_sensitivity"]
        primary_ranks.append({name: profile[name]["rank"] for name in profile})
    structure_ranks = [
        {name: item["rank"] for name, item in minimality[key]["rank_sensitivity"].items()}
        for key in ("stochastic_reachability", "observability")
    ]
    all_primary_hankel_ranks_21 = all(
        rank == reduced_dimension
        for block in primary_ranks
        for rank in block.values()
    )
    all_structure_ranks_21 = all(
        rank == reduced_dimension
        for profile in structure_ranks
        for rank in profile.values()
    )
    minimality["n_gen_assessment"] = {
        "candidate_dimension": reduced_dimension,
        "claim_scope": protocol["minimality_design"]["claim_limit"],
        "conditions": {
            "p4a_equivalence_passed": bool(equivalence_passed),
            "primary_Z_oracle_hankel_rank_21_across_block_sizes_and_thresholds": bool(
                all_primary_hankel_ranks_21
            ),
            "reduced_stochastic_reachability_rank_21_across_thresholds": all(
                rank == reduced_dimension for rank in structure_ranks[0].values()
            ),
            "reduced_Z_observability_rank_21_across_thresholds": all(
                rank == reduced_dimension for rank in structure_ranks[1].values()
            ),
        },
    }
    minimality["n_gen_assessment"]["supported_within_declared_class"] = bool(
        equivalence_passed
        and all_primary_hankel_ranks_21
        and all(structure_ranks[0][name] == reduced_dimension for name in structure_ranks[0])
        and all(structure_ranks[1][name] == reduced_dimension for name in structure_ranks[1])
    )
    minimality["n_gen_assessment"]["conclusion"] = (
        "The 21D candidate is supported as minimal for the declared projected Z process "
        "within the frozen finite-dimensional linear-Gaussian class and numerical thresholds."
        if minimality["n_gen_assessment"]["supported_within_declared_class"]
        else "n_gen=21 is not established by the frozen equivalence, Hankel, reachability, and observability criteria."
    )

    result = {
        "schema": "magi_p4a_realization_audit_v1",
        "status": "completed",
        "execution_scope": "Frozen true P2-C synthetic generator only; deterministic matrix recursions, no Monte Carlo sampling.",
        "protocol_sha256": metadata["p4_protocol_sha256"],
        "source_artifacts": {
            "p2_c_generator_protocol_sha256": metadata["p2_protocol_sha256"],
            "projection_array_sha256": metadata["projection_array_sha256"],
            "runner_sha256": _sha256(Path(__file__).read_bytes()),
        },
        "realization_dimensions": {
            "reference_history": full_dimension,
            "candidate_state": reduced_dimension,
            "observed_X": metadata["observation_dimension"],
            "projected_Z": metadata["projected_dimension"],
        },
        "equivalence": equivalence,
        "minimality": minimality,
        "invariants": {
            "all_reported_comparisons_finite": True,
            "projection_row_orthogonality_max_abs_error": float(np.max(np.abs(
                metadata["history_projection"] @ metadata["history_projection"].T
                - np.eye(metadata["projected_dimension"])
            ))),
            "no_p4_b_or_real_data_access": True,
            "p4a_equivalence_passed": bool(equivalence_passed),
        },
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default=str(ROOT / "results/blocker_b/p4_a_protocol.json"),
        help="frozen P4-A protocol JSON",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "results/blocker_b/p4_a_realization_audit.json"),
        help="audit result JSON path",
    )
    args = parser.parse_args()
    protocol_path = Path(args.protocol)
    output_path = Path(args.output)
    result = run_audit(protocol_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "status": result["status"],
        "result": str(output_path.relative_to(ROOT)) if output_path.is_relative_to(ROOT) else output_path.name,
        "equivalence_passed": result["equivalence"]["overall"]["passed"],
        "equivalence_max_absolute_error": result["equivalence"]["overall"]["max_absolute_error"],
        "n_gen_supported": result["minimality"]["n_gen_assessment"]["supported_within_declared_class"],
        "n_gen_conclusion": result["minimality"]["n_gen_assessment"]["conclusion"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

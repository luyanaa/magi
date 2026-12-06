#!/usr/bin/env python3
"""Execute the frozen P4-C finite-history versus full-history comparison."""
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

import p4_b_causal_observer_audit as p4b

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "results/blocker_b/p4_c_protocol.json"
DEFAULT_OUTPUT = ROOT / "results/blocker_b/p4_c_oracle_comparison.json"
DEFAULT_COVARIANCE_OUTPUT = ROOT / "results/blocker_b/p4_c_oracle_covariances.npz"
FROZEN_P4C_SHA256 = "dc5fc3d94b5b52c1e46885a8f0695680fc314575e5e10048c8872462049ded56"
TRAJECTORIES = 32
TRANSITIONS = 8192
LAMBDA_LEVELS = (0.0, 0.001, 0.01, 0.1, 1.0)
SNR_DB = (None, 30, 20, 10, 0)
HORIZONS = (1, 2, 4, 8, 16)
ORIGINS = tuple(128 + 256 * index for index in range(32))
METHODS = (
    "current_z_bayesian",
    "two_z_bayesian",
    "full_history_kalman",
    "true_state_oracle",
)
POSTERIOR_METHODS = METHODS[:3]
COVERAGE_Z = {0.5: 0.6744897501960817, 0.9: 1.6448536269514722}


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256(path.read_bytes())


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def _write_json(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8")


def _verify_pinned_sources(protocol: dict[str, Any]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name, item in protocol["source_artifacts"].items():
        if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
            continue
        path = ROOT / item["path"]
        actual = _sha256_file(path)
        if actual != item["sha256"]:
            raise ValueError(f"P4-C source hash mismatch for {name}: {actual}")
        hashes[name] = actual
    return hashes


def _load_inputs(protocol_path: Path) -> tuple[
    dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, str, dict[str, str]
]:
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = _sha256(protocol_bytes)
    if protocol_sha != FROZEN_P4C_SHA256:
        raise ValueError("P4-C protocol hash differs from the independently reviewed frozen file")
    protocol = json.loads(protocol_bytes)
    if protocol.get("schema") != "magi_p4c_oracle_comparison_protocol_v1":
        raise ValueError("unexpected P4-C protocol schema")
    if protocol.get("status") != "frozen_before_execution":
        raise ValueError("P4-C protocol is not frozen")
    source_hashes = _verify_pinned_sources(protocol)

    p4b_protocol_path = ROOT / protocol["source_artifacts"]["p4_b_protocol"]["path"]
    _, systems = p4b._load_system(p4b_protocol_path)
    if systems["protocol_sha256"] != protocol["source_artifacts"]["p4_b_protocol"]["sha256"]:
        raise ValueError("P4-B system loader returned a different protocol hash")
    if systems["p2_protocol_sha256"] != protocol["source_artifacts"]["generator_protocol"]["sha256"]:
        raise ValueError("P2-C protocol hash differs from the frozen P4-C source pin")
    if systems["projection_sha256"] != protocol["source_artifacts"]["projection_array_sha256"]:
        raise ValueError("regenerated projection differs from the frozen P4-C source pin")
    source_hashes["projection_array_sha256"] = systems["projection_sha256"]

    paths, deterministic_means, path_sha = p4b._generate_process_paths(systems)
    p4b_result_path = ROOT / protocol["source_artifacts"]["p4_b_full_result"]["path"]
    p4b_result = json.loads(p4b_result_path.read_text(encoding="utf-8"))
    if path_sha != p4b_result.get("process_paths_sha256"):
        raise ValueError("regenerated P4-C paths do not match the reviewed P4-B process paths")
    if p4b_result.get("protocol_sha256") != protocol["source_artifacts"]["p4_b_protocol"]["sha256"]:
        raise ValueError("P4-B result is not tied to the frozen P4-B protocol")
    if p4b_result.get("p2_protocol_sha256") != protocol["source_artifacts"]["generator_protocol"]["sha256"]:
        raise ValueError("P4-B result is not tied to the frozen P2-C protocol")
    if p4b_result.get("projection_array_sha256") != protocol["source_artifacts"]["projection_array_sha256"]:
        raise ValueError("P4-B result is not tied to the frozen projection")
    if len(protocol["measurement_noise_and_pairing"]["lambda_levels"]) != len(LAMBDA_LEVELS):
        raise ValueError("frozen P4-C noise grid has an unexpected length")
    if tuple(protocol["measurement_noise_and_pairing"]["lambda_levels"]) != LAMBDA_LEVELS:
        raise ValueError("frozen P4-C noise grid differs from the runner constants")
    if tuple(protocol["joint_future_generation"]["horizons"]) != HORIZONS:
        raise ValueError("frozen P4-C forecast horizons differ from the runner constants")
    if paths.shape != (TRAJECTORIES, TRANSITIONS + 1, 24):
        raise ValueError(f"unexpected process path shape {paths.shape}")
    if deterministic_means.shape != (TRANSITIONS + 1, 24):
        raise ValueError(f"unexpected deterministic mean shape {deterministic_means.shape}")
    return protocol, systems, paths, deterministic_means, path_sha, source_hashes


def _support_inverse(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    symmetric = _symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    maximum = max(float(eigenvalues[-1]), 0.0)
    dimension = symmetric.shape[0]
    threshold = np.finfo(np.float64).eps * dimension * maximum
    psd_tolerance = 1e-12 * max(1.0, float(np.linalg.norm(symmetric, ord=2)))
    if float(eigenvalues[0]) < -psd_tolerance:
        raise RuntimeError("observation covariance has a materially negative eigenvalue")
    support = eigenvalues > threshold
    rank = int(np.count_nonzero(support))
    if rank == 0:
        raise RuntimeError("observation covariance has empty numerical support")
    inverse = (eigenvectors[:, support] / eigenvalues[support]) @ eigenvectors[:, support].T
    projector = eigenvectors[:, support] @ eigenvectors[:, support].T
    return inverse, projector, {
        "dimension": dimension,
        "support_rank": rank,
        "support_threshold": float(threshold),
        "minimum_eigenvalue": float(eigenvalues[0]),
        "maximum_eigenvalue": float(eigenvalues[-1]),
        "psd_tolerance": float(psd_tolerance),
    }


def _clean_psd(
    matrix: np.ndarray,
    *,
    reference_scale: float,
    label: str,
    force_zero: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = _symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    tolerance = 1e-12 * max(1.0, reference_scale)
    raw_minimum = float(eigenvalues[0])
    raw_norm = float(np.linalg.norm(symmetric, ord="fro"))
    if raw_minimum < -tolerance:
        raise RuntimeError(f"{label} covariance has a materially negative eigenvalue")
    if force_zero:
        if raw_norm > tolerance:
            raise RuntimeError(f"{label} covariance is not zero within the frozen tolerance")
        cleaned = np.zeros_like(symmetric)
        clipped_count = int(np.count_nonzero(eigenvalues > 0.0))
    else:
        clipped = np.maximum(eigenvalues, 0.0)
        clipped_count = int(np.count_nonzero(eigenvalues < 0.0))
        cleaned = _symmetrize((eigenvectors * clipped) @ eigenvectors.T)
    return cleaned, {
        "raw_minimum_eigenvalue": raw_minimum,
        "raw_frobenius_norm": raw_norm,
        "psd_tolerance": float(tolerance),
        "clipped_eigenvalue_count": clipped_count,
        "forced_exact_zero": force_zero,
    }


def _conditional_gaussian(
    prior: np.ndarray,
    cross_covariance: np.ndarray,
    observation_covariance: np.ndarray,
    *,
    noise_lambda: float,
    label: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    inverse, projector, support = _support_inverse(observation_covariance)
    if noise_lambda > 0.0 and support["support_rank"] != support["dimension"]:
        raise RuntimeError(f"{label} positive-noise observation covariance is not full support")
    gain = cross_covariance @ inverse
    raw_posterior = _symmetrize(prior - gain @ cross_covariance.T)
    covariance_tolerance = 1e-12 * max(1.0, float(np.linalg.norm(prior, ord=2)))
    force_zero = noise_lambda == 0.0 and float(
        np.linalg.norm(raw_posterior, ord="fro")
    ) <= covariance_tolerance and label == "Two-Z"
    posterior, covariance_diagnostics = _clean_psd(
        raw_posterior,
        reference_scale=float(np.linalg.norm(prior, ord=2)),
        label=f"{label} posterior",
        force_zero=force_zero,
    )
    null_residual = float(
        np.linalg.norm(cross_covariance @ (np.eye(projector.shape[0]) - projector), ord="fro")
        / max(1.0, float(np.linalg.norm(cross_covariance, ord="fro")))
    )
    eigenvalues = np.linalg.eigvalsh(posterior)
    max_eigenvalue = max(float(eigenvalues[-1]), 0.0)
    rank_threshold = np.finfo(np.float64).eps * posterior.shape[0] * max_eigenvalue
    rank = int(np.count_nonzero(eigenvalues > rank_threshold)) if max_eigenvalue else 0
    return gain, posterior, {
        "observation_support": support,
        "normalized_cross_covariance_nullspace_residual": null_residual,
        "posterior_raw_minimum_eigenvalue": covariance_diagnostics["raw_minimum_eigenvalue"],
        "posterior_frobenius_norm_before_cleanup": covariance_diagnostics["raw_frobenius_norm"],
        "posterior_psd_tolerance": covariance_diagnostics["psd_tolerance"],
        "posterior_clipped_eigenvalue_count": covariance_diagnostics["clipped_eigenvalue_count"],
        "posterior_rank": rank,
        "posterior_rank_threshold": float(rank_threshold),
        "posterior_trace": float(np.trace(posterior)),
        "posterior_eigenvalues_ascending": eigenvalues.tolist(),
    }


def _local_posteriors(
    systems: dict[str, Any],
    noise_lambda: float,
    sigma_z_squared: float,
) -> dict[str, Any]:
    projection = systems["projection"]
    full_transition = systems["full_transition"]
    full_covariance = systems["full_stationary"]
    reduced_projection = systems["reduced_projection"]
    prior = systems["reduced_stationary"]
    measurement_covariance = noise_lambda * sigma_z_squared * np.eye(14, dtype=np.float64)
    output_signal_covariance = projection @ full_covariance @ projection.T
    current_covariance = _symmetrize(output_signal_covariance + measurement_covariance)
    current_cross = reduced_projection @ full_covariance @ projection.T

    lag_cross = projection @ full_transition @ full_covariance @ projection.T
    pair_covariance = np.block([
        [current_covariance, lag_cross],
        [lag_cross.T, current_covariance],
    ])
    pair_cross = np.hstack((
        current_cross,
        reduced_projection @ full_transition @ full_covariance @ projection.T,
    ))
    current_gain, current_posterior, current_diagnostics = _conditional_gaussian(
        prior, current_cross, current_covariance,
        noise_lambda=noise_lambda, label="Current-Z",
    )
    two_gain, two_posterior, two_diagnostics = _conditional_gaussian(
        prior, pair_cross, pair_covariance,
        noise_lambda=noise_lambda, label="Two-Z",
    )
    return {
        "measurement_covariance": measurement_covariance,
        "current_gain": current_gain,
        "current_covariance": current_posterior,
        "current_diagnostics": current_diagnostics,
        "pair_gain": two_gain,
        "pair_covariance": two_posterior,
        "pair_diagnostics": two_diagnostics,
    }


def _joseph_covariance_update(
    systems: dict[str, Any],
    covariance: np.ndarray,
    gain: np.ndarray,
    measurement_covariance: np.ndarray,
) -> np.ndarray:
    a = systems["reduced_transition"]
    c = systems["z_matrix"]
    j = systems["reduced_projection"][:, :3]
    e = systems["z_direct"]
    omega = systems["omega"]
    state_error_map = a - gain @ c
    innovation_noise_map = j - gain @ e
    updated = (
        state_error_map @ covariance @ state_error_map.T
        + innovation_noise_map @ omega @ innovation_noise_map.T
        + gain @ measurement_covariance @ gain.T
    )
    return _symmetrize(updated)


def _finite_history_covariances(
    systems: dict[str, Any],
    local: dict[str, Any],
    noise_lambda: float,
    origins: tuple[int, ...],
) -> dict[str, Any]:
    a = systems["reduced_transition"]
    c = systems["z_matrix"]
    e = systems["z_direct"]
    j = systems["reduced_projection"][:, :3]
    omega = systems["omega"]
    prior = systems["reduced_stationary"]
    measurement_covariance = local["measurement_covariance"]
    process_measurement_cross = j @ omega @ e.T
    observation_noise_covariance = e @ omega @ e.T + measurement_covariance
    state_tolerance = 1e-12 * max(1.0, float(np.linalg.norm(prior, ord=2)))
    gains = np.empty((TRANSITIONS, 21, 14), dtype=np.float64)
    covariance_diagonal = np.empty((TRANSITIONS + 1, 21), dtype=np.float64)
    covariance_diagonal[0] = np.diag(prior)
    origin_covariances: dict[int, np.ndarray] = {}
    support_ranks: list[int] = []
    first_threshold: float | None = None
    first_local_difference = 0.0
    second_local_difference = 0.0
    second_pair_raw_norm = 0.0
    maximum_zero_noise_raw_norm = 0.0
    raw_minimum_eigenvalue = float("inf")
    covariance = prior.copy()
    origin_set = set(origins)

    for step in range(1, TRANSITIONS + 1):
        innovation_covariance = _symmetrize(
            c @ covariance @ c.T + observation_noise_covariance
        )
        inverse, _, support = _support_inverse(innovation_covariance)
        support_ranks.append(support["support_rank"])
        if first_threshold is None:
            first_threshold = support["support_threshold"]
        gain = (a @ covariance @ c.T + process_measurement_cross) @ inverse
        updated_raw = _joseph_covariance_update(
            systems, covariance, gain, measurement_covariance
        )
        updated_minimum = float(np.linalg.eigvalsh(updated_raw)[0])
        raw_minimum_eigenvalue = min(raw_minimum_eigenvalue, updated_minimum)
        if updated_minimum < -state_tolerance:
            raise RuntimeError("finite-history posterior covariance is not PSD")
        if step == 1:
            first_local_difference = float(np.linalg.norm(
                updated_raw - local["current_covariance"], ord="fro"
            ))
            if first_local_difference > state_tolerance:
                raise RuntimeError("one-observation Kalman covariance disagrees with Current-Z")
        if step == 2:
            second_local_difference = float(np.linalg.norm(
                updated_raw - local["pair_covariance"], ord="fro"
            ))
            second_pair_raw_norm = float(np.linalg.norm(updated_raw, ord="fro"))
            if second_local_difference > state_tolerance:
                raise RuntimeError("two-observation Kalman covariance disagrees with Two-Z")

        if noise_lambda == 0.0 and step >= 2:
            maximum_zero_noise_raw_norm = max(
                maximum_zero_noise_raw_norm,
                float(np.linalg.norm(updated_raw, ord="fro")),
            )
            if step == 2:
                covariance, _ = _clean_psd(
                    updated_raw,
                    reference_scale=float(np.linalg.norm(prior, ord=2)),
                    label="two-observation Full-history",
                    force_zero=True,
                )
                covariance = local["pair_covariance"].copy()
            else:
                if float(np.linalg.norm(updated_raw, ord="fro")) > state_tolerance:
                    raise RuntimeError("noiseless Full-history covariance grew above tolerance")
                covariance = np.zeros_like(prior)
        else:
            covariance, _ = _clean_psd(
                updated_raw,
                reference_scale=float(np.linalg.norm(prior, ord=2)),
                label="Full-history",
            )
        gains[step - 1] = gain
        covariance_diagonal[step] = np.diag(covariance)
        if step in origin_set:
            origin_covariances[step] = covariance.copy()

    if set(origin_covariances) != origin_set:
        raise RuntimeError("finite-history covariance sequence omitted a forecast origin")
    return {
        "gains": gains,
        "covariance_diagonal": covariance_diagonal,
        "origin_covariances": origin_covariances,
        "process_measurement_cross_covariance": process_measurement_cross,
        "observation_noise_covariance": observation_noise_covariance,
        "support_rank_minimum": int(min(support_ranks)),
        "support_rank_maximum": int(max(support_ranks)),
        "first_innovation_support_rank": int(support_ranks[0]),
        "last_innovation_support_rank": int(support_ranks[-1]),
        "first_support_threshold": float(first_threshold or 0.0),
        "minimum_raw_covariance_eigenvalue": raw_minimum_eigenvalue,
        "one_observation_covariance_difference_frobenius": first_local_difference,
        "two_observation_covariance_difference_frobenius": second_local_difference,
        "two_observation_raw_covariance_frobenius": second_pair_raw_norm,
        "maximum_noiseless_raw_covariance_frobenius_after_two": maximum_zero_noise_raw_norm,
        "state_covariance_tolerance": float(state_tolerance),
    }


def _state_covariance_summary(covariance: np.ndarray) -> dict[str, Any]:
    symmetric = _symmetrize(covariance)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    maximum = max(float(eigenvalues[-1]), 0.0)
    threshold = np.finfo(np.float64).eps * symmetric.shape[0] * maximum
    rank = int(np.count_nonzero(eigenvalues > threshold)) if maximum else 0
    return {
        "rank": rank,
        "rank_threshold": float(threshold),
        "trace": float(np.trace(symmetric)),
        "minimum_eigenvalue": float(eigenvalues[0]),
        "eigenvalues_ascending": eigenvalues.tolist(),
    }




def _normalized_trace(covariance: np.ndarray, state_scale: np.ndarray) -> float:
    inverse_scale = 1.0 / state_scale
    return float(np.trace(
        covariance * inverse_scale[:, None] * inverse_scale[None, :]
    ) / covariance.shape[0])


def _cluster_mean_se(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    mean = values.mean(axis=0)
    if values.shape[0] < 2:
        return mean, np.zeros_like(mean)
    return mean, values.std(axis=0, ddof=1) / math.sqrt(values.shape[0])


def _psd_factor(covariance: np.ndarray, label: str) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    symmetric = _symmetrize(covariance)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    tolerance = 1e-12 * max(1.0, float(np.linalg.norm(symmetric, ord=2)))
    raw_minimum = float(eigenvalues[0])
    if raw_minimum < -tolerance:
        raise RuntimeError(f"{label} has a materially negative eigenvalue")
    clipped = np.maximum(eigenvalues, 0.0)
    maximum = max(float(clipped[-1]), 0.0)
    rank_threshold = np.finfo(np.float64).eps * symmetric.shape[0] * maximum
    rank = int(np.count_nonzero(clipped > rank_threshold)) if maximum else 0
    factor = eigenvectors * np.sqrt(clipped)
    cleaned = _symmetrize((eigenvectors * clipped) @ eigenvectors.T)
    return factor, {
        "rank": rank,
        "rank_threshold": float(rank_threshold),
        "minimum_eigenvalue_before_cleanup": raw_minimum,
        "psd_tolerance": float(tolerance),
        "eigenvalues_ascending": clipped.tolist(),
        "clipped_eigenvalue_count": int(np.count_nonzero(eigenvalues < 0.0)),
    }, cleaned


def _batch_energy_score(draws: np.ndarray, target: np.ndarray) -> np.ndarray:
    batch_scores = np.empty(8, dtype=np.float64)
    for batch in range(8):
        sample = draws[batch * 8:(batch + 1) * 8]
        first_term = float(np.linalg.norm(sample - target[None, :], axis=1).mean())
        pairwise = np.linalg.norm(
            sample[:, None, :] - sample[None, :, :], axis=2
        )
        second_term = float((pairwise.sum() - np.trace(pairwise)) / (8 * 7))
        batch_scores[batch] = first_term - 0.5 * second_term
    return batch_scores


def _coverage_intervals(
    estimate: np.ndarray,
    truth: np.ndarray,
    covariance_diagonal: np.ndarray,
    noise_lambda: float,
    method: str,
    pair_condition_number: float,
) -> tuple[np.ndarray, np.ndarray]:
    standard_deviation = np.sqrt(np.maximum(covariance_diagonal, 0.0))
    interval50 = COVERAGE_Z[0.5] * standard_deviation
    interval90 = COVERAGE_Z[0.9] * standard_deviation
    if noise_lambda == 0.0 and method in ("two_z_bayesian", "full_history_kalman"):
        point = standard_deviation == 0.0
        if np.any(point):
            tolerance = (
                28.0 * np.finfo(np.float64).eps / (1.0 - 28.0 * np.finfo(np.float64).eps)
                * pair_condition_number
                * np.maximum(1.0, np.maximum(np.abs(estimate), np.abs(truth)))
            )
            interval50 = np.where(point, tolerance, interval50)
            interval90 = np.where(point, tolerance, interval90)
    error = np.abs(estimate - truth)
    return error <= interval50, error <= interval90


def _build_pairwise_contrasts(
    state_rmse: np.ndarray,
    state_pooled: np.ndarray,
    energy_by_trajectory: np.ndarray,
) -> dict[str, Any]:
    contrasts: dict[str, Any] = {}
    for left in range(len(METHODS)):
        for right in range(left + 1, len(METHODS)):
            left_name, right_name = METHODS[left], METHODS[right]
            coordinate_difference = state_rmse[left] - state_rmse[right]
            coordinate_mean, coordinate_se = _cluster_mean_se(coordinate_difference)
            pooled_difference = state_pooled[left] - state_pooled[right]
            pooled_mean, pooled_se = _cluster_mean_se(pooled_difference)
            energy_difference = energy_by_trajectory[left] - energy_by_trajectory[right]
            energy_mean, energy_se = _cluster_mean_se(energy_difference)
            contrasts[f"{left_name}_minus_{right_name}"] = {
                "normalized_state_rmse_difference": {
                    "coordinate_mean": coordinate_mean.tolist(),
                    "coordinate_trajectory_cluster_se": coordinate_se.tolist(),
                    "pooled_mean": float(pooled_mean),
                    "pooled_trajectory_cluster_se": float(pooled_se),
                },
                "energy_score_difference_by_horizon": {
                    "mean": energy_mean.tolist(),
                    "trajectory_cluster_se": energy_se.tolist(),
                },
            }
    return contrasts


def _evaluate_forecasts(
    *,
    level_index: int,
    noise_lambda: float,
    systems: dict[str, Any],
    paths: np.ndarray,
    deterministic_means: np.ndarray,
    origin_means: np.ndarray,
    origin_covariances: list[np.ndarray],
    forecast_covariances: np.ndarray,
    forecast_batch_scores: np.ndarray,
    forecast_coverage50: np.ndarray,
    forecast_coverage90: np.ndarray,
    forecast_ranks: np.ndarray,
    forecast_minimum_eigenvalues: np.ndarray,
    forecast_rng: np.random.Generator,
) -> None:
    joint_dimension = 17
    joint_matrix = systems["joint_output_matrix"]
    transition = systems["reduced_transition"]
    projection = systems["projection"]
    deterministic_joint = np.concatenate((
        deterministic_means[:, :3],
        deterministic_means @ projection.T,
    ), axis=1)
    horizon_index = {horizon: index for index, horizon in enumerate(HORIZONS)}
    covariance_factors = np.empty((len(METHODS), len(ORIGINS), len(HORIZONS),
                                   joint_dimension, joint_dimension), dtype=np.float64)

    for origin_index, origin in enumerate(ORIGINS):
        for method_index, covariance in enumerate(origin_covariances[origin_index]):
            moments = p4b._forecast_moments(
                systems, np.zeros(21, dtype=np.float64), covariance,
                deterministic_means, origin, list(HORIZONS),
            )
            for horizon in HORIZONS:
                h_index = horizon_index[horizon]
                _, raw_covariance = moments[horizon]
                factor, diagnostic, cleaned = _psd_factor(
                    raw_covariance, f"forecast covariance at lambda={noise_lambda}, "
                    f"method={METHODS[method_index]}, origin={origin}, horizon={horizon}"
                )
                forecast_covariances[level_index, method_index, origin_index, h_index] = cleaned
                covariance_factors[method_index, origin_index, h_index] = factor
                forecast_ranks[method_index, origin_index, h_index] = diagnostic["rank"]
                forecast_minimum_eigenvalues[
                    method_index, origin_index, h_index
                ] = diagnostic["minimum_eigenvalue_before_cleanup"]

    for origin_index, origin in enumerate(ORIGINS):
        centered_origin_means = origin_means[:, :, origin_index, :]
        predicted_state = centered_origin_means.copy()
        wanted = set(HORIZONS)
        for step in range(1, max(HORIZONS) + 1):
            predicted_output = predicted_state @ joint_matrix.T + deterministic_joint[origin + step]
            if step in wanted:
                h_index = horizon_index[step]
                target_state = paths[:, origin + step]
                target = np.concatenate((target_state[:, :3], target_state @ projection.T), axis=1)
                for trajectory in range(TRAJECTORIES):
                    common_normals = forecast_rng.standard_normal((64, joint_dimension))
                    for method_index in range(len(METHODS)):
                        factor = covariance_factors[method_index, origin_index, h_index]
                        draws = predicted_output[method_index, trajectory] + common_normals @ factor.T
                        forecast_batch_scores[
                            method_index, trajectory, origin_index, h_index
                        ] = _batch_energy_score(draws, target[trajectory])
                        covariance = forecast_covariances[
                            level_index, method_index, origin_index, h_index
                        ]
                        standard_deviation = np.sqrt(np.maximum(np.diag(covariance), 0.0))
                        error = np.abs(target[trajectory] - predicted_output[method_index, trajectory])
                        forecast_coverage50[
                            method_index, trajectory, origin_index, h_index
                        ] = error <= COVERAGE_Z[0.5] * standard_deviation
                        forecast_coverage90[
                            method_index, trajectory, origin_index, h_index
                        ] = error <= COVERAGE_Z[0.9] * standard_deviation
            predicted_state = predicted_state @ transition.T



def _summarize_level(
    *,
    noise_lambda: float,
    snr_db: int | None,
    local: dict[str, Any],
    finite_history: dict[str, Any],
    prior: np.ndarray,
    state_scale: np.ndarray,
    state_rmse: np.ndarray,
    state_pooled: np.ndarray,
    state_coverage50: np.ndarray,
    state_coverage90: np.ndarray,
    forecast_batch_scores: np.ndarray,
    forecast_coverage50: np.ndarray,
    forecast_coverage90: np.ndarray,
    forecast_ranks: np.ndarray,
    forecast_minimum_eigenvalues: np.ndarray,
    origins: tuple[int, ...],
    pair_diagnostics: dict[str, Any],
    state_validation: dict[str, Any],
) -> dict[str, Any]:
    posterior_summaries: dict[str, Any] = {}
    for method_index, method in enumerate(POSTERIOR_METHODS):
        matrices = (
            [local["current_covariance"]] * len(origins)
            if method_index == 0 else
            [local["pair_covariance"]] * len(origins)
            if method_index == 1 else
            [finite_history["origin_covariances"][origin] for origin in origins]
        )
        summaries = []
        for origin, covariance in zip(origins, matrices, strict=True):
            summary = _state_covariance_summary(covariance)
            summary["normalized_trace_over_21"] = _normalized_trace(covariance, state_scale)
            summary["origin_relative_index"] = int(origin)
            summaries.append(summary)
        posterior_summaries[method] = summaries

    current_trace = np.asarray([
        _normalized_trace(local["current_covariance"], state_scale)
    ] * len(origins))
    two_trace = np.asarray([
        _normalized_trace(local["pair_covariance"], state_scale)
    ] * len(origins))
    full_trace = np.asarray([
        _normalized_trace(finite_history["origin_covariances"][origin], state_scale)
        for origin in origins
    ])
    trace_reductions = []
    for index, origin in enumerate(origins):
        trace_reductions.append({
            "origin_relative_index": int(origin),
            "two_z_vs_current_fractional_reduction": (
                float((current_trace[index] - two_trace[index]) / current_trace[index])
                if current_trace[index] > 0.0 else None
            ),
            "full_history_vs_two_z_fractional_reduction": (
                float((two_trace[index] - full_trace[index]) / two_trace[index])
                if two_trace[index] > 0.0 else None
            ),
        })

    tolerance = 1e-12 * max(1.0, float(np.linalg.norm(prior, ord=2)))
    order_differences = {
        "prior_minus_current": [],
        "current_minus_two_z": [],
        "two_z_minus_full_history": [],
    }
    for origin in origins:
        current = local["current_covariance"]
        two = local["pair_covariance"]
        full = finite_history["origin_covariances"][origin]
        for name, difference in (
            ("prior_minus_current", prior - current),
            ("current_minus_two_z", current - two),
            ("two_z_minus_full_history", two - full),
        ):
            minimum = float(np.linalg.eigvalsh(_symmetrize(difference))[0])
            order_differences[name].append({
                "origin_relative_index": int(origin),
                "minimum_eigenvalue": minimum,
                "passed_tolerance": minimum >= -tolerance,
            })
    covariance_order_passed = all(
        item["passed_tolerance"]
        for entries in order_differences.values() for item in entries
    )

    state_metric_summary: dict[str, Any] = {}
    posterior_index = {method: index for index, method in enumerate(POSTERIOR_METHODS)}
    for method_index, method in enumerate(METHODS):
        coordinate_mean, coordinate_se = _cluster_mean_se(state_rmse[method_index])
        pooled_mean, pooled_se = _cluster_mean_se(state_pooled[method_index])
        if method in posterior_index:
            p_index = posterior_index[method]
            cov50 = state_coverage50[p_index]
            cov90 = state_coverage90[p_index]
            cov50_mean, cov50_se = _cluster_mean_se(cov50)
            cov90_mean, cov90_se = _cluster_mean_se(cov90)
            state_metric_summary[method] = {
                "coordinate_normalized_rmse_mean": coordinate_mean.tolist(),
                "coordinate_normalized_rmse_trajectory_cluster_se": coordinate_se.tolist(),
                "pooled_normalized_rmse": {
                    "mean": float(pooled_mean), "trajectory_cluster_se": float(pooled_se),
                },
                "posterior_coverage_50_percent": {
                    "mean_by_coordinate": cov50_mean.tolist(),
                    "trajectory_cluster_se_by_coordinate": cov50_se.tolist(),
                    "pooled_mean": float(cov50_mean.mean()),
                    "pooled_trajectory_cluster_se": float(
                        cov50.mean(axis=1).std(ddof=1) / math.sqrt(TRAJECTORIES)
                    ),
                },
                "posterior_coverage_90_percent": {
                    "mean_by_coordinate": cov90_mean.tolist(),
                    "trajectory_cluster_se_by_coordinate": cov90_se.tolist(),
                    "pooled_mean": float(cov90_mean.mean()),
                    "pooled_trajectory_cluster_se": float(
                        cov90.mean(axis=1).std(ddof=1) / math.sqrt(TRAJECTORIES)
                    ),
                },
            }
        else:
            state_metric_summary[method] = {
                "state_error_zero_by_construction": True,
                "coordinate_normalized_rmse_mean": coordinate_mean.tolist(),
                "coordinate_normalized_rmse_trajectory_cluster_se": coordinate_se.tolist(),
                "pooled_normalized_rmse": {
                    "mean": float(pooled_mean), "trajectory_cluster_se": float(pooled_se),
                },
                "posterior_coverage": None,
            }

    energy_scores = forecast_batch_scores.mean(axis=-1)
    batch_mcse = forecast_batch_scores.std(axis=-1, ddof=1) / math.sqrt(8.0)
    energy_by_trajectory = energy_scores.mean(axis=2)
    energy_mean, energy_se = _cluster_mean_se(
        energy_by_trajectory.transpose(1, 0, 2)
    )
    expected_energy_mean = forecast_batch_scores.mean(axis=-1).mean(axis=(1, 2))
    expected_energy_se = (
        energy_by_trajectory.std(axis=1, ddof=1) / math.sqrt(TRAJECTORIES)
    )
    energy_aggregation_matches = bool(
        np.allclose(energy_mean, expected_energy_mean, rtol=0.0, atol=1e-12)
        and np.allclose(energy_se, expected_energy_se, rtol=0.0, atol=1e-12)
    )
    if not energy_aggregation_matches:
        raise RuntimeError("reported Energy Score summary disagrees with stored batches")
    forecast_coverage_summary: dict[str, Any] = {}
    forecast_mcse_summary: dict[str, Any] = {}
    for method_index, method in enumerate(METHODS):
        c50_by_trajectory = forecast_coverage50[method_index].mean(axis=1)
        c90_by_trajectory = forecast_coverage90[method_index].mean(axis=1)
        c50_mean, c50_se = _cluster_mean_se(c50_by_trajectory)
        c90_mean, c90_se = _cluster_mean_se(c90_by_trajectory)
        forecast_coverage_summary[method] = {
            "50_percent_mean_by_horizon_coordinate": c50_mean.tolist(),
            "50_percent_trajectory_cluster_se_by_horizon_coordinate": c50_se.tolist(),
            "90_percent_mean_by_horizon_coordinate": c90_mean.tolist(),
            "90_percent_trajectory_cluster_se_by_horizon_coordinate": c90_se.tolist(),
            "50_percent_pooled_mean_by_horizon": c50_mean.mean(axis=-1).tolist(),
            "50_percent_pooled_trajectory_cluster_se_by_horizon":
                (c50_by_trajectory.mean(axis=-1).std(axis=0, ddof=1)
                 / math.sqrt(TRAJECTORIES)).tolist(),
            "90_percent_pooled_mean_by_horizon": c90_mean.mean(axis=-1).tolist(),
            "90_percent_pooled_trajectory_cluster_se_by_horizon":
                (c90_by_trajectory.mean(axis=-1).std(axis=0, ddof=1)
                 / math.sqrt(TRAJECTORIES)).tolist(),
        }
        mean_per_forecast_mcse = batch_mcse[method_index].mean(axis=(0, 1))
        per_trajectory_mc_variance = batch_mcse[method_index] ** 2
        trajectory_average_mcse = np.sqrt(
            per_trajectory_mc_variance.sum(axis=1) / (len(ORIGINS) ** 2)
        )
        forecast_mcse_summary[method] = {
            "mean_per_origin_energy_score_mcse_by_horizon": mean_per_forecast_mcse.tolist(),
            "mean_mcse_of_origin_averaged_trajectory_score_by_horizon":
                trajectory_average_mcse.mean(axis=0).tolist(),
        }

    contrasts = _build_pairwise_contrasts(state_rmse, state_pooled, energy_by_trajectory)
    return {
        "lambda": float(noise_lambda),
        "snr_db": snr_db,
        "measurement_noise_variance_per_coordinate": float(
            local["measurement_covariance"][0, 0]
        ),
        "local_bayesian_conditioning": {
            "current_z": local["current_diagnostics"],
            "two_z": local["pair_diagnostics"],
        },
        "finite_history_filter": {
            "gain": "K_g=(A_R P_g C_Z^T+N) S_g_dagger; correlated-noise Joseph covariance update",
            "process_measurement_cross_covariance_N":
                finite_history["process_measurement_cross_covariance"].tolist(),
            "observation_noise_covariance_Rv":
                finite_history["observation_noise_covariance"].tolist(),
            "first_innovation_support_rank": finite_history["first_innovation_support_rank"],
            "last_innovation_support_rank": finite_history["last_innovation_support_rank"],
            "support_rank_minimum": finite_history["support_rank_minimum"],
            "support_rank_maximum": finite_history["support_rank_maximum"],
            "first_support_threshold": finite_history["first_support_threshold"],
            "minimum_raw_covariance_eigenvalue":
                finite_history["minimum_raw_covariance_eigenvalue"],
            "one_observation_covariance_difference_frobenius":
                finite_history["one_observation_covariance_difference_frobenius"],
            "two_observation_covariance_difference_frobenius":
                finite_history["two_observation_covariance_difference_frobenius"],
            "two_observation_raw_covariance_frobenius":
                finite_history["two_observation_raw_covariance_frobenius"],
            "maximum_noiseless_raw_covariance_frobenius_after_two":
                finite_history["maximum_noiseless_raw_covariance_frobenius_after_two"],
            "state_covariance_tolerance": finite_history["state_covariance_tolerance"],
        },
        "posterior_covariance_by_method_and_origin": posterior_summaries,
        "normalized_trace_reductions": trace_reductions,
        "covariance_order": {
            "expected_order": "0 <= Sigma_full_history <= Sigma_two_z <= Sigma_current_z <= P_R",
            "tolerance": float(tolerance),
            "passed": bool(covariance_order_passed),
            "minimum_eigenvalue_by_difference_and_origin": order_differences,
        },
        "state_metrics": state_metric_summary,
        "forecast_metrics": {
            "energy_score_mean_by_horizon_after_origin_averaging": {
                method: energy_mean[index].tolist() for index, method in enumerate(METHODS)
            },
            "energy_score_trajectory_cluster_se_by_horizon": {
                method: energy_se[index].tolist() for index, method in enumerate(METHODS)
            },
            "energy_score_batch_aggregation_matches": energy_aggregation_matches,
            "marginal_coverage_after_origin_averaging": forecast_coverage_summary,
            "forecast_mcse": forecast_mcse_summary,
            "predictive_covariance_rank_minimum": {
                method: int(forecast_ranks[method_index].min())
                for method_index, method in enumerate(METHODS)
            },
            "predictive_covariance_rank_maximum": {
                method: int(forecast_ranks[method_index].max())
                for method_index, method in enumerate(METHODS)
            },
            "minimum_predictive_covariance_eigenvalue_before_cleanup": {
                method: float(forecast_minimum_eigenvalues[method_index].min())
                for method_index, method in enumerate(METHODS)
            },
        },
        "paired_method_contrasts": contrasts,
        "zero_noise_and_alignment_checks": state_validation,
        "two_z_exact_inverse_reference": pair_diagnostics,
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    protocol, systems, paths, deterministic_means, path_sha, source_hashes = _load_inputs(
        args.protocol
    )
    runner_sha = _sha256_file(Path(__file__))
    p4b_runner_sha = _sha256_file(Path(p4b.__file__))
    full_covariance = systems["full_stationary"]
    projection = systems["projection"]
    prior = systems["reduced_stationary"]
    state_scale = np.sqrt(np.diag(prior))
    if np.any(state_scale <= 0.0):
        raise RuntimeError("P_R contains a zero or negative coordinate variance")

    sigma_z_squared = float(np.trace(
        projection @ full_covariance @ projection.T
    ) / projection.shape[0])
    expected_sigma = float(
        protocol["measurement_noise_and_pairing"]["reviewed_reference_variance_value"]
    )
    if not math.isclose(sigma_z_squared, expected_sigma, rel_tol=0.0, abs_tol=1e-14):
        raise RuntimeError("recomputed sigma_Z^2 differs from the reviewed P4-B reference")

    pair_matrix = systems["pair_matrix"]
    pair_inverse, singular_values, pair_rank, _ = p4b._pinv_from_svd(
        pair_matrix, np.finfo(np.float64).eps * max(pair_matrix.shape)
    )
    if pair_rank != 27:
        raise RuntimeError("frozen two-observation M2 map is not full column rank")
    pair_condition_number = float(singular_values[0] / singular_values[-1])

    origins = tuple(int(value) for value in ORIGINS)
    origin_count = len(origins)
    horizon_count = len(HORIZONS)
    method_count = len(METHODS)
    state_covariance_current = np.empty((len(LAMBDA_LEVELS), 21, 21), dtype=np.float64)
    state_covariance_two = np.empty_like(state_covariance_current)
    state_covariance_full = np.empty(
        (len(LAMBDA_LEVELS), origin_count, 21, 21), dtype=np.float64
    )
    joint_forecast_covariance = np.empty(
        (len(LAMBDA_LEVELS), method_count, origin_count, horizon_count, 17, 17),
        dtype=np.float64,
    )
    forecast_ranks = np.empty(
        (len(LAMBDA_LEVELS), method_count, origin_count, horizon_count), dtype=np.int16
    )
    forecast_minimum_eigenvalues = np.empty(
        (len(LAMBDA_LEVELS), method_count, origin_count, horizon_count), dtype=np.float64
    )
    state_rmse_by_trajectory = np.empty(
        (len(LAMBDA_LEVELS), method_count, TRAJECTORIES, 21), dtype=np.float64
    )
    state_pooled_by_trajectory = np.empty(
        (len(LAMBDA_LEVELS), method_count, TRAJECTORIES), dtype=np.float64
    )
    state_coverage50_by_trajectory = np.empty(
        (len(LAMBDA_LEVELS), len(POSTERIOR_METHODS), TRAJECTORIES, 21), dtype=np.float64
    )
    state_coverage90_by_trajectory = np.empty_like(state_coverage50_by_trajectory)
    forecast_batch_scores = np.empty(
        (len(LAMBDA_LEVELS), method_count, TRAJECTORIES, origin_count, horizon_count, 8),
        dtype=np.float64,
    )
    forecast_coverage50 = np.empty(
        (len(LAMBDA_LEVELS), method_count, TRAJECTORIES, origin_count, horizon_count, 17),
        dtype=np.bool_,
    )
    forecast_coverage90 = np.empty_like(forecast_coverage50)

    deterministic_z = deterministic_means @ projection.T
    noise_level_results: list[dict[str, Any]] = []
    forecast_rng = np.random.default_rng(20261212)
    all_finite = True
    all_local_support_checks_passed = True

    for level_index, (noise_lambda, snr_db) in enumerate(zip(LAMBDA_LEVELS, SNR_DB, strict=True)):
        local = _local_posteriors(systems, noise_lambda, sigma_z_squared)
        current_support_rank = local["current_diagnostics"]["observation_support"]["support_rank"]
        two_support_rank = local["pair_diagnostics"]["observation_support"]["support_rank"]
        expected_current_support = 14
        expected_two_support = 28 if noise_lambda > 0.0 else 27
        local_support_checks_passed = (
            current_support_rank == expected_current_support
            and two_support_rank == expected_two_support
            and math.isfinite(local["current_diagnostics"][
                "normalized_cross_covariance_nullspace_residual"
            ])
            and math.isfinite(local["pair_diagnostics"][
                "normalized_cross_covariance_nullspace_residual"
            ])
        )
        if not local_support_checks_passed:
            raise RuntimeError("local Gaussian conditioning support checks failed")
        all_local_support_checks_passed &= local_support_checks_passed
        if noise_lambda == 0.0:
            if local["current_diagnostics"]["posterior_rank"] != 10:
                raise RuntimeError("lambda=0 Current-Z posterior rank is not the reviewed rank 10")
            if not math.isclose(
                local["current_diagnostics"]["posterior_trace"],
                0.19739746062561236,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise RuntimeError("lambda=0 Current-Z posterior trace differs from P4-B")
            if local["pair_diagnostics"]["posterior_rank"] != 0:
                raise RuntimeError("lambda=0 Two-Z posterior is not a point mass")
        finite_history = _finite_history_covariances(systems, local, noise_lambda, origins)
        state_covariance_current[level_index] = local["current_covariance"]
        state_covariance_two[level_index] = local["pair_covariance"]
        for origin_index, origin in enumerate(origins):
            state_covariance_full[level_index, origin_index] = (
                finite_history["origin_covariances"][origin]
            )

        sum_squared = np.zeros((method_count, TRAJECTORIES, 21), dtype=np.float64)
        coverage_hits50 = np.zeros(
            (len(POSTERIOR_METHODS), TRAJECTORIES, 21), dtype=np.float64
        )
        coverage_hits90 = np.zeros_like(coverage_hits50)
        origin_means = np.empty(
            (method_count, TRAJECTORIES, origin_count, 21), dtype=np.float64
        )
        origin_index_by_step = {origin: index for index, origin in enumerate(origins)}
        observations = paths[:, 1:] @ projection.T
        observations -= deterministic_z[None, 1:]
        noise_seeds: list[int | None] = []
        noise_digest = hashlib.sha256()
        zero_noise = np.zeros((TRANSITIONS, 14), dtype=np.float64)
        for trajectory in range(TRAJECTORIES):
            if noise_lambda == 0.0:
                measurement_noise = zero_noise
                seed = None
            else:
                seed = 20261210 + 100 * level_index + trajectory
                noise_rng = np.random.default_rng(seed)
                measurement_noise = noise_rng.standard_normal((TRANSITIONS, 14)) * math.sqrt(
                    noise_lambda * sigma_z_squared
                )
            observations[trajectory] += measurement_noise
            noise_digest.update(np.ascontiguousarray(measurement_noise).view(np.uint8).tobytes())
            noise_seeds.append(seed)

        recursive_estimate = np.zeros((TRAJECTORIES, 21), dtype=np.float64)
        current_covariance_diagonal = np.diag(local["current_covariance"])
        two_covariance_diagonal = np.diag(local["pair_covariance"])
        history_covariance_diagonal = finite_history["covariance_diagonal"]
        maximum_first_mean_difference = 0.0
        maximum_second_mean_difference = 0.0
        maximum_exact_inverse_mean_difference = 0.0
        maximum_exact_inverse_state_error = 0.0
        state_evaluation_count = 0
        for step in range(1, TRANSITIONS + 1):
            centered_observation = observations[:, step - 1]
            innovation = centered_observation - recursive_estimate @ systems["z_matrix"].T
            recursive_candidate = (
                recursive_estimate @ systems["reduced_transition"].T
                + innovation @ finite_history["gains"][step - 1].T
            )
            pair_estimate: np.ndarray | None = None
            pair_observations: np.ndarray | None = None
            exact_history: np.ndarray | None = None
            if step >= 2:
                pair_observations = np.concatenate((
                    observations[:, step - 1], observations[:, step - 2]
                ), axis=1)
                pair_estimate = pair_observations @ local["pair_gain"].T
                if noise_lambda == 0.0:
                    exact_history = pair_observations @ pair_inverse.T
                    maximum_exact_inverse_mean_difference = max(
                        maximum_exact_inverse_mean_difference,
                        float(np.max(np.abs(pair_estimate - exact_history[:, :21]))),
                    )
            if step == 1:
                first_estimate = centered_observation @ local["current_gain"].T
                maximum_first_mean_difference = float(np.max(np.abs(
                    recursive_candidate - first_estimate
                )))
            if step == 2 and pair_estimate is not None:
                maximum_second_mean_difference = float(np.max(np.abs(
                    recursive_candidate - pair_estimate
                )))
            if noise_lambda == 0.0 and step >= 2 and pair_estimate is not None:
                recursive_estimate = pair_estimate
            else:
                recursive_estimate = recursive_candidate

            if step >= 2:
                truth_centered = paths[:, step, :21] - deterministic_means[step, :21]
                if exact_history is not None:
                    maximum_exact_inverse_state_error = max(
                        maximum_exact_inverse_state_error,
                        float(np.max(np.abs(exact_history[:, :21] - truth_centered))),
                    )
                current_estimate = centered_observation @ local["current_gain"].T
                if pair_estimate is None:
                    raise RuntimeError("Two-Z estimate unavailable on a scored state")
                estimates = (
                    current_estimate,
                    pair_estimate,
                    recursive_estimate,
                    truth_centered,
                )
                for method_index, estimate in enumerate(estimates):
                    error = estimate - truth_centered
                    sum_squared[method_index] += error * error
                for posterior_index, method in enumerate(POSTERIOR_METHODS):
                    estimate = estimates[posterior_index]
                    if posterior_index == 0:
                        variance = current_covariance_diagonal
                    elif posterior_index == 1:
                        variance = two_covariance_diagonal
                    else:
                        variance = history_covariance_diagonal[step]
                    hit50, hit90 = _coverage_intervals(
                        estimate, truth_centered, variance, noise_lambda, method,
                        pair_condition_number,
                    )
                    coverage_hits50[posterior_index] += hit50
                    coverage_hits90[posterior_index] += hit90
                state_evaluation_count += 1
                if step in origin_index_by_step:
                    origin_index = origin_index_by_step[step]
                    origin_means[0, :, origin_index] = current_estimate
                    origin_means[1, :, origin_index] = pair_estimate
                    origin_means[2, :, origin_index] = recursive_estimate
                    origin_means[3, :, origin_index] = truth_centered
        if state_evaluation_count != TRANSITIONS - 1:
            raise RuntimeError("P4-C state metric window has an unexpected number of states")
        state_rmse = np.sqrt(sum_squared / state_evaluation_count) / state_scale[None, None, :]
        state_pooled = np.sqrt(np.mean(
            sum_squared / state_evaluation_count / (state_scale[None, None, :] ** 2),
            axis=2,
        ))
        state_rmse_by_trajectory[level_index] = state_rmse
        state_pooled_by_trajectory[level_index] = state_pooled
        state_coverage50_by_trajectory[level_index] = (
            coverage_hits50 / state_evaluation_count
        )
        state_coverage90_by_trajectory[level_index] = (
            coverage_hits90 / state_evaluation_count
        )

        order_checks_at_origins = []
        covariance_tolerance = 1e-12 * max(1.0, float(np.linalg.norm(prior, ord=2)))
        for origin_index, origin in enumerate(origins):
            current = local["current_covariance"]
            two = local["pair_covariance"]
            full = finite_history["origin_covariances"][origin]
            order_checks_at_origins.append({
                "origin_relative_index": int(origin),
                "minimum_eigenvalues": {
                    "prior_minus_current": float(np.linalg.eigvalsh(
                        _symmetrize(prior - current)
                    )[0]),
                    "current_minus_two_z": float(np.linalg.eigvalsh(
                        _symmetrize(current - two)
                    )[0]),
                    "two_z_minus_full_history": float(np.linalg.eigvalsh(
                        _symmetrize(two - full)
                    )[0]),
                },
            })

        # True-state oracle has no posterior; its state error and state covariance are zero.
        forecast_batch_for_level = np.empty(
            (method_count, TRAJECTORIES, origin_count, horizon_count, 8), dtype=np.float64
        )
        forecast_coverage50_for_level = np.empty(
            (method_count, TRAJECTORIES, origin_count, horizon_count, 17), dtype=np.bool_
        )
        forecast_coverage90_for_level = np.empty_like(forecast_coverage50_for_level)
        forecast_ranks_for_level = np.empty(
            (method_count, origin_count, horizon_count), dtype=np.int16
        )
        forecast_minimums_for_level = np.empty(
            (method_count, origin_count, horizon_count), dtype=np.float64
        )
        origin_covariance_list = []
        zero_state_covariance = np.zeros_like(prior)
        for origin in origins:
            origin_covariance_list.append((
                local["current_covariance"],
                local["pair_covariance"],
                finite_history["origin_covariances"][origin],
                zero_state_covariance,
            ))
        _evaluate_forecasts(
            level_index=level_index,
            noise_lambda=noise_lambda,
            systems=systems,
            paths=paths,
            deterministic_means=deterministic_means,
            origin_means=origin_means,
            origin_covariances=origin_covariance_list,
            forecast_covariances=joint_forecast_covariance,
            forecast_batch_scores=forecast_batch_for_level,
            forecast_coverage50=forecast_coverage50_for_level,
            forecast_coverage90=forecast_coverage90_for_level,
            forecast_ranks=forecast_ranks_for_level,
            forecast_minimum_eigenvalues=forecast_minimums_for_level,
            forecast_rng=forecast_rng,
        )
        forecast_batch_scores[level_index] = forecast_batch_for_level
        forecast_coverage50[level_index] = forecast_coverage50_for_level
        forecast_coverage90[level_index] = forecast_coverage90_for_level
        forecast_ranks[level_index] = forecast_ranks_for_level
        forecast_minimum_eigenvalues[level_index] = forecast_minimums_for_level

        pair_mean_tolerance = max(
            1e-10,
            28.0 * np.finfo(np.float64).eps / (1.0 - 28.0 * np.finfo(np.float64).eps)
            * pair_condition_number,
        )
        if maximum_first_mean_difference > 1e-8:
            raise RuntimeError("first full-history posterior mean disagrees with Current-Z")
        if maximum_second_mean_difference > 1e-8:
            raise RuntimeError("second full-history posterior mean disagrees with Two-Z")
        if noise_lambda == 0.0 and maximum_exact_inverse_mean_difference > pair_mean_tolerance:
            raise RuntimeError("zero-noise Two-Z mean disagrees with the exact M2 left inverse")
        if noise_lambda == 0.0 and maximum_exact_inverse_state_error > pair_mean_tolerance:
            raise RuntimeError("zero-noise exact M2 left inverse fails state recovery")
        zero_noise_exact_recovery_checks_passed = bool(
            noise_lambda == 0.0
            and local_support_checks_passed
            and local["current_diagnostics"]["posterior_rank"] == 10
            and local["pair_diagnostics"]["posterior_rank"] == 0
            and abs(local["current_diagnostics"]["posterior_trace"]
                    - 0.19739746062561236) <= 1e-12
            and maximum_exact_inverse_mean_difference <= pair_mean_tolerance
            and maximum_exact_inverse_state_error <= pair_mean_tolerance
            and finite_history["two_observation_covariance_difference_frobenius"]
                <= finite_history["state_covariance_tolerance"]
        )

        order_passed = all(
            value >= -covariance_tolerance
            for item in order_checks_at_origins
            for value in item["minimum_eigenvalues"].values()
        )
        zero_checks = {
            "single_z_reference_rank": local["current_diagnostics"]["posterior_rank"],
            "single_z_reference_trace": local["current_diagnostics"]["posterior_trace"],
            "single_z_reference_trace_abs_difference": abs(
                local["current_diagnostics"]["posterior_trace"]
                - 0.19739746062561236
            ) if noise_lambda == 0.0 else None,
            "two_z_posterior_rank": local["pair_diagnostics"]["posterior_rank"],
            "two_z_posterior_trace": local["pair_diagnostics"]["posterior_trace"],
            "two_z_full_history_covariance_difference_frobenius_after_two":
                finite_history["two_observation_covariance_difference_frobenius"],
            "maximum_two_z_vs_exact_m2_mean_difference": maximum_exact_inverse_mean_difference,
            "maximum_exact_m2_state_recovery_error": maximum_exact_inverse_state_error,
            "maximum_full_history_vs_current_mean_difference_after_one":
                maximum_first_mean_difference,
            "maximum_full_history_vs_two_z_mean_difference_after_two":
                maximum_second_mean_difference,
            "point_mass_coverage_uses_gamma28_kappa2_m2_tolerance": True,
            "fixed_gain_zero_noise_stability_claim": False,
        }
        state_validation = {
            "state_evaluation_count_per_trajectory": int(state_evaluation_count),
            "state_evaluation_indices_relative_to_initial_transition": "2..8192 inclusive",
            "origin_order_checks": order_checks_at_origins,
            "covariance_order_passed": bool(order_passed),
            "covariance_order_tolerance": float(covariance_tolerance),
            "zero_noise_checks": zero_checks,
            "local_covariance_support_checks_passed": local_support_checks_passed,
            "zero_noise_exact_recovery_checks_passed":
                zero_noise_exact_recovery_checks_passed,
            "measurement_noise_seed_by_trajectory": noise_seeds,
            "measurement_noise_sha256": noise_digest.hexdigest(),
            "pair_map_shape": list(pair_matrix.shape),
            "pair_map_rank": int(pair_rank),
            "pair_map_condition_number_2": pair_condition_number,
        }
        level_summary = _summarize_level(
            noise_lambda=noise_lambda,
            snr_db=snr_db,
            local=local,
            finite_history=finite_history,
            prior=prior,
            state_scale=state_scale,
            state_rmse=state_rmse,
            state_pooled=state_pooled,
            state_coverage50=state_coverage50_by_trajectory[level_index],
            state_coverage90=state_coverage90_by_trajectory[level_index],
            forecast_batch_scores=forecast_batch_for_level,
            forecast_coverage50=forecast_coverage50_for_level,
            forecast_coverage90=forecast_coverage90_for_level,
            forecast_ranks=forecast_ranks_for_level,
            forecast_minimum_eigenvalues=forecast_minimums_for_level,
            origins=origins,
            pair_diagnostics={
                "shape": list(pair_matrix.shape),
                "numerical_column_rank": int(pair_rank),
                "condition_number_2": pair_condition_number,
                "lambda_zero_exact_inverse_comparison": noise_lambda == 0.0,
            },
            state_validation=state_validation,
        )
        level_summary["covariance_order"]["passed"] = bool(order_passed)
        level_summary["zero_noise_checks"] = zero_checks
        level_summary["measurement_noise_seed_base"] = 20261210
        level_summary["measurement_noise_seeds_by_trajectory"] = noise_seeds
        level_summary["measurement_noise_sha256"] = noise_digest.hexdigest()
        noise_level_results.append(level_summary)
        all_finite = all_finite and bool(
            np.isfinite(state_rmse).all()
            and np.isfinite(state_pooled).all()
            and np.isfinite(state_coverage50_by_trajectory[level_index]).all()
            and np.isfinite(state_coverage90_by_trajectory[level_index]).all()
            and np.isfinite(forecast_batch_for_level).all()
            and np.isfinite(forecast_coverage50_for_level).all()
            and np.isfinite(forecast_coverage90_for_level).all()
            and np.isfinite(state_covariance_current[level_index]).all()
            and np.isfinite(state_covariance_two[level_index]).all()
            and np.isfinite(state_covariance_full[level_index]).all()
            and np.isfinite(joint_forecast_covariance[level_index]).all()
        )

    covariance_path = args.covariances
    covariance_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_arrays = {
        "method_ids": np.asarray(METHODS, dtype="U32"),
        "posterior_method_ids": np.asarray(POSTERIOR_METHODS, dtype="U32"),
        "lambda_levels": np.asarray(LAMBDA_LEVELS, dtype=np.float64),
        "forecast_origins_relative": np.asarray(ORIGINS, dtype=np.int64),
        "forecast_horizons": np.asarray(HORIZONS, dtype=np.int64),
        "state_covariance_current_z": state_covariance_current,
        "state_covariance_two_z": state_covariance_two,
        "state_covariance_full_history": state_covariance_full,
        "joint_forecast_covariance": joint_forecast_covariance,
        "state_normalized_rmse_coordinate_by_trajectory": state_rmse_by_trajectory,
        "state_normalized_rmse_pooled_by_trajectory": state_pooled_by_trajectory,
        "state_coverage50_by_trajectory": state_coverage50_by_trajectory,
        "state_coverage90_by_trajectory": state_coverage90_by_trajectory,
        "joint_energy_score_batch_by_trajectory_origin_horizon": forecast_batch_scores,
        "joint_predictive_coverage50_by_trajectory_origin_horizon_coordinate": forecast_coverage50,
        "joint_predictive_coverage90_by_trajectory_origin_horizon_coordinate": forecast_coverage90,
        "joint_forecast_covariance_rank": forecast_ranks,
        "joint_forecast_covariance_minimum_eigenvalue_before_cleanup": forecast_minimum_eigenvalues,
    }
    np.savez_compressed(covariance_path, **sidecar_arrays)
    covariance_sha = _sha256_file(covariance_path)
    array_shapes = {name: list(value.shape) for name, value in sidecar_arrays.items()}

    result = {
        "schema": "magi_p4c_oracle_comparison_result_v1",
        "stage": "finite_history_versus_full_history_bayesian_sufficiency",
        "protocol_sha256": FROZEN_P4C_SHA256,
        "source_artifact_sha256": source_hashes,
        "p4b_runner_sha256": p4b_runner_sha,
        "runner_sha256": runner_sha,
        "process_paths_sha256": path_sha,
        "process_seed": 20261201,
        "trajectory_count": TRAJECTORIES,
        "transitions_per_trajectory": TRANSITIONS,
        "initial_global_transition": 10000,
        "full_history_observation_window": "Y_10001 through Y_g; no observation at initialization",
        "oracle_information_sets": {
            "current_z_bayesian": "Y_g only",
            "two_z_bayesian": "[Y_g;Y_(g-1)] only",
            "full_history_kalman": "Y_10001,...,Y_g",
            "true_state_oracle": "true R_g; no observation posterior",
        },
        "measurement_noise": {
            "sigma_z_squared": sigma_z_squared,
            "lambda_levels": list(LAMBDA_LEVELS),
            "snr_db": list(SNR_DB),
            "seed_mapping": "20261210+100*lambda_index+trajectory_index for positive lambda; zero otherwise",
        },
        "two_observation_map": {
            "shape": list(pair_matrix.shape),
            "numerical_column_rank": int(pair_rank),
            "condition_number_2": pair_condition_number,
        },
        "forecast_rng": {
            "seed": 20261212,
            "generator": "numpy default_rng",
            "draws_per_method_origin_horizon": 64,
            "batches": 8,
            "draws_per_batch": 8,
            "common_standard_normals_across_methods": True,
            "energy_score": "unbiased within-batch U-statistic over distinct pairs; MCSE is the standard error across eight batch scores",
        },
        "state_error_normalization": "D_R=diag(sqrt(diag(P_R))); coordinate RMSE and pooled RMSE use this same scale for all posterior methods; true-state error is zero by construction",
        "posterior_covariance_order_is_predeclared_not_assumed_observed": True,
        "posterior_covariance_order_expected": "0 <= Sigma_full_history <= Sigma_two_z <= Sigma_current_z <= P_R",
        "measurement_noise_levels": noise_level_results,
        "covariance_sidecar": {
            "path": str(covariance_path.relative_to(ROOT)),
            "sha256": covariance_sha,
            "array_shapes": array_shapes,
            "contains_full_21x21_state_posterior_covariances": True,
            "contains_full_17x17_joint_forecast_covariances": True,
            "contains_trajectory_level_metrics_and_forecast_batch_scores": True,
        },
        "acceptance": {
            "all_finite": bool(all_finite),
            "all_energy_score_summaries_match_sidecar": all(
                item["forecast_metrics"]["energy_score_batch_aggregation_matches"]
                for item in noise_level_results
            ),
            "all_noise_levels_covariance_order_passed": all(
                item["covariance_order"]["passed"] for item in noise_level_results
            ),
            "all_local_covariance_support_checks_passed": bool(
                all_local_support_checks_passed
            ),
            "zero_noise_exact_recovery_checks_passed": bool(any(
                item["zero_noise_and_alignment_checks"][
                    "zero_noise_exact_recovery_checks_passed"
                ] for item in noise_level_results
            )),
            "full_history_first_two_updates_match_local_posteriors": all(
                item["finite_history_filter"][
                    "one_observation_covariance_difference_frobenius"
                ] <= item["finite_history_filter"]["state_covariance_tolerance"]
                and item["finite_history_filter"][
                    "two_observation_covariance_difference_frobenius"
                ] <= item["finite_history_filter"]["state_covariance_tolerance"]
                for item in noise_level_results
            ),
            "full_dimensional_gaussian_nll_reported": False,
        },
        "interpretation_limits": protocol["interpretation_limits"],
        "execution_authorization": "Separate explicit user authorization received; no real-data, G4, 192D, or MAGI execution is included.",
    }
    result["acceptance"]["passed"] = all(
        result["acceptance"][key]
        for key in (
            "all_finite",
            "all_energy_score_summaries_match_sidecar",
            "all_noise_levels_covariance_order_passed",
            "all_local_covariance_support_checks_passed",
            "zero_noise_exact_recovery_checks_passed",
            "full_history_first_two_updates_match_local_posteriors",
        )
    )
    _write_json(args.output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--covariances", type=Path, default=DEFAULT_COVARIANCE_OUTPUT)
    args = parser.parse_args()
    result = _run(args)
    print(json.dumps({
        "stage": result["stage"],
        "acceptance_passed": result["acceptance"]["passed"],
        "noise_levels": len(result["measurement_noise_levels"]),
        "process_paths_sha256": result["process_paths_sha256"],
        "covariance_sidecar_sha256": result["covariance_sidecar"]["sha256"],
        "output": str(args.output),
        "covariance_output": str(args.covariances),
    }, sort_keys=True))


if __name__ == "__main__":
    main()

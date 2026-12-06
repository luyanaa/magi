#!/usr/bin/env python3
"""Execute only the frozen P5-A lambda=0.1 pilot and precision plan."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

BLAS_THREAD_LIMIT = (
    1 if __name__ == "__mp_main__"
    else max(1, min(6, os.cpu_count() or 1))
)
for _thread_env in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_thread_env] = str(BLAS_THREAD_LIMIT)

import numpy as np
import scipy
from scipy.linalg import cho_solve, solve_discrete_lyapunov

import p5_a_estimator as estimator

p4b: Any | None = None

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "results/blocker_b/p5_a_protocol.json"
OUTPUT_PATH = ROOT / "results/blocker_b/p5_a_pilot_result.json"
ARRAYS_PATH = ROOT / "results/blocker_b/p5_a_pilot_arrays.npz"
PROGRESS_PATH = ROOT / "results/blocker_b/p5_a_pilot_progress.json"
PROTOCOL_SHA256 = "a86534fe7038140f6d9fbb8aaeb6511318eb36df994f386f0f043c63aa10ef13"
P4B_PROTOCOL_SHA256 = "5158a61eb28bc956c514a75a1558e22f1c73d58e2fe3812edf152dfc67574b81"
P4B_RESULT_SHA256 = "318c7c3ea61caefc16f96465ea5cf332f7bdd4f790f40bb479ea21e1ba88fc82"
P4C_PROTOCOL_SHA256 = "dc5fc3d94b5b52c1e46885a8f0695680fc314575e5e10048c8872462049ded56"
P4C_RESULT_SHA256 = "d020881c9a4fe59a48a9d05b912a1a100baafb7581bf8bdf85dc5509b3ce7ca4"
P4C_ARRAYS_SHA256 = "e01aa7c1e238a5e850e67f03ad7cdf975cb093868c77dd94114fdf1d02ffe346"
P4B_RUNNER_SHA256 = "c4eb6cf369f8ce9c2f66650187f146e3b353f05d77ba6f15223a07d1e1596b61"
P4C_RUNNER_SHA256 = "fa08b535fc7d23c68ac73f7365cf2183a27c56920701b54e2bbbb75d2cf52126"
P2C_PROTOCOL_SHA256 = "a6597534225776a402e61b81e9edeb6a015b5002ef265bad6dc42f3cf56802e4"
PROJECTION_SHA256 = "dbae8045a98f9e5c58e40ea89afdb37e9da92774b155dc61d824e61da0a9a4d6"

LAMBDA = 0.1
LAMBDA_INDEX = 3
TRAINING_SIZES = (4, 16, 32)
TRAINING_BUNDLES = 12
TEST_PATHS = 32
TRANSITIONS = 8192
STATE_DIMENSION = 21
OUTPUT_DIMENSION = 14
INPUT_DIMENSION = 2
ORIGINS = tuple(128 + 256 * index for index in range(32))
HORIZONS = (1, 2, 4, 8, 16)
BATCHES = 8
DRAWS_PER_BATCH = 8
FORECAST_DRAWS = 64
BOOTSTRAP_REPLICATES = 5000
PLANNING_REPLICATES = 5000
R_GRID = (12, 16, 20, 24, 28, 32)
T_GRID = (32, 40, 48, 56, 64)
COVERAGE_Z = {0.5: 0.6744897501960817, 0.9: 1.6448536269514722}
WILSON_Z_975 = 1.959963984540054
CONDITIONS = (
    "oracle_current",
    "oracle_history",
    "learned_current_N4",
    "learned_current_N16",
    "learned_current_N32",
    "learned_history_N4",
    "learned_history_N16",
    "learned_history_N32",
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256(path.read_bytes())

_RUN_STARTED_MONOTONIC: float | None = None
_RUN_STARTED_UTC: str | None = None
_RUN_PROGRESS_STATE: dict[str, Any] = {}


def _write_progress(update: dict[str, Any]) -> None:
    global _RUN_STARTED_MONOTONIC, _RUN_STARTED_UTC, _RUN_PROGRESS_STATE
    if _RUN_STARTED_MONOTONIC is None:
        _RUN_STARTED_MONOTONIC = time.perf_counter()
        _RUN_STARTED_UTC = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _RUN_PROGRESS_STATE = dict(update)
    payload = {
        "schema": "magi_p5a_progress_v1",
        "status": update.get("status", "running"),
        "run_started_at": _RUN_STARTED_UTC,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": time.perf_counter() - _RUN_STARTED_MONOTONIC,
        **_RUN_PROGRESS_STATE,
    }
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = PROGRESS_PATH.with_name(PROGRESS_PATH.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, PROGRESS_PATH)
    print(json.dumps({"p5_a_progress": payload}, sort_keys=True), flush=True)


def _sym(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_hash(path: Path, expected: str) -> str:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(f"frozen source hash mismatch: {path.relative_to(ROOT)}")
    return actual



def _ensure_p4b_loaded() -> None:
    global p4b
    if p4b is None:
        import p4_b_causal_observer_audit as p4b

    for _thread_env in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[_thread_env] = str(BLAS_THREAD_LIMIT)


def _load_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    _ensure_p4b_loaded()
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    if _sha256(protocol_bytes) != PROTOCOL_SHA256:
        raise ValueError("P5-A frozen protocol hash mismatch")
    protocol = json.loads(protocol_bytes)
    if protocol.get("schema") != "magi_p5a_oracle_to_learned_protocol_v1":
        raise ValueError("unexpected P5-A protocol schema")
    if protocol.get("status") != "frozen_before_execution":
        raise ValueError("P5-A protocol is not frozen")
    if protocol.get("execution_authorized") is not False:
        raise ValueError("global protocol authorization must remain false")
    if protocol["scope"].get("no_p5_b_or_p5_c_execution") is not True:
        raise ValueError("protocol scope does not prohibit P5-B/P5-C execution")

    paths = {
        "p2_c_protocol": ROOT / "results/blocker_b/p2_c_protocol.json",
        "p4_a_protocol": ROOT / "results/blocker_b/p4_a_protocol.json",
        "p4_a_result": ROOT / "results/blocker_b/p4_a_realization_audit.json",
        "p4_b_protocol": ROOT / "results/blocker_b/p4_b_protocol.json",
        "p4_b_result": ROOT / "results/blocker_b/p4_b_causal_observer_audit.json",
        "p4_b_noiseless_result": ROOT / "results/blocker_b/p4_b_noiseless_recovery.json",
        "p4_c_protocol": ROOT / "results/blocker_b/p4_c_protocol.json",
        "p4_c_result": ROOT / "results/blocker_b/p4_c_oracle_comparison.json",
        "p4_c_arrays": ROOT / "results/blocker_b/p4_c_oracle_covariances.npz",
        "p4_b_runner": ROOT / "tools/p4_b_causal_observer_audit.py",
        "p4_c_runner": ROOT / "tools/p4_c_oracle_comparison.py",
    }
    expected = {
        "p2_c_protocol": P2C_PROTOCOL_SHA256,
        "p4_a_protocol": protocol["provenance"]["p4_a_protocol_sha256"],
        "p4_a_result": "4f9b9862a616cef2eacfd382e7def076cb35fa82e51730c32bb4101316696162",
        "p4_b_protocol": P4B_PROTOCOL_SHA256,
        "p4_b_result": P4B_RESULT_SHA256,
        "p4_b_noiseless_result": "0315c33519b610b42ceaa8916ef31e187bb6b0b821dfd115b3aa6ad5add0db10",
        "p4_c_protocol": P4C_PROTOCOL_SHA256,
        "p4_c_result": P4C_RESULT_SHA256,
        "p4_c_arrays": P4C_ARRAYS_SHA256,
        "p4_b_runner": P4B_RUNNER_SHA256,
        "p4_c_runner": P4C_RUNNER_SHA256,
    }
    hashes = {name: _verify_hash(path, expected[name]) for name, path in paths.items()}
    hashes["p5_a_protocol"] = _sha256(protocol_bytes)
    p4c_protocol = _json(paths["p4_c_protocol"])
    if p4c_protocol["source_artifacts"]["generator_protocol"]["sha256"] != P2C_PROTOCOL_SHA256:
        raise ValueError("P4-C generator protocol pin differs from P5-A")
    p4b_protocol, systems = p4b._load_system(paths["p4_b_protocol"])
    p2c = _json(paths["p2_c_protocol"])
    if p4b_protocol["source_artifacts"]["generator_protocol_sha256"] != P2C_PROTOCOL_SHA256:
        raise ValueError("P4-B generator protocol pin differs from P5-A")
    if systems["projection_sha256"] != PROJECTION_SHA256:
        raise ValueError("regenerated projection differs from the frozen P5-A projection")
    return protocol, p2c, systems, hashes


def _seed_inventory() -> dict[str, Any]:
    process_train = [
        20_300_000 + 1000 * bundle + path
        for bundle in range(TRAINING_BUNDLES) for path in range(32)
    ]
    process_test = [20_320_000 + path for path in range(TEST_PATHS)]
    measurement_train = [
        20_380_000 + 1000 * bundle + 100 * LAMBDA_INDEX + path
        for bundle in range(TRAINING_BUNDLES) for path in range(32)
    ]
    measurement_test = [
        20_392_000 + 100 * LAMBDA_INDEX + path for path in range(TEST_PATHS)
    ]
    optimizer = [
        20_500_000 + 1000 * bundle + 100 * LAMBDA_INDEX
        + 10 * training_index + start
        for bundle in range(TRAINING_BUNDLES)
        for training_index in range(3) for start in range(8)
    ]
    forecast = [
        21_000_000 + 1_000_000 * LAMBDA_INDEX + 10_000 * path
        + 100 * origin + 10 * horizon + batch
        for path in range(TEST_PATHS) for origin in range(32)
        for horizon in range(len(HORIZONS)) for batch in range(BATCHES)
    ]
    oracle_bootstrap = [32_010_000 + replicate for replicate in range(BOOTSTRAP_REPLICATES)]
    planning = [32_000_000 + replicate for replicate in range(PLANNING_REPLICATES)]
    groups = {
        "pilot_training_process": process_train,
        "pilot_test_process": process_test,
        "pilot_training_measurement": measurement_train,
        "pilot_test_measurement": measurement_test,
        "pilot_optimizer_start": optimizer,
        "pilot_forecast_draw_batches": forecast,
        "pilot_bootstrap": oracle_bootstrap,
        "precision_planning": planning,
    }
    values = [value for group in groups.values() for value in group]
    if len(values) != len(set(values)):
        raise RuntimeError("pilot seed namespaces collide")
    if any(value < 0 or value > 0xFFFFFFFF for value in values):
        raise RuntimeError("pilot seed is outside unsigned 32-bit range")
    return {
        "scheduled_seed_values_distinct": True,
        "scheduled_seed_values_unsigned_32_bit": True,
        "scheduled_seed_value_count": len(values),
        "precision_planning_seed_values_used": False,
        "precision_planning_seed_value_count_used": 0,
        "seed_formulae": {
            "pilot_training_process": "20300000 + 1000*bundle_id + path_id",
            "pilot_test_process": "20320000 + path_id",
            "pilot_training_measurement": "20380000 + 1000*bundle_id + 100*lambda_index + path_id",
            "pilot_test_measurement": "20392000 + 100*lambda_index + path_id",
            "pilot_optimizer_start": "20500000 + 1000*global_bundle_id + 100*lambda_index + 10*N_index + start_index",
            "pilot_forecast_draws": "21000000 + 1000000*lambda_index + 10000*path_id + 100*origin_index + 10*horizon_index + batch_index",
            "pilot_oracle_bootstrap": "32010000 + replicate_index",
            "planning_simulations": "32000000 + simulation_index",
        },
        "confirmatory_seeds_generated": False,
    }


def _truth_model(
    p2c: dict[str, Any], systems: dict[str, Any]
) -> tuple[dict[str, np.ndarray], float, np.ndarray]:
    process = p2c["synthetic_process"]
    omega = np.asarray(process["innovation_covariance"], dtype=np.float64)
    control_model = np.asarray(process["conditional_mean"]["D"], dtype=np.float64)
    projection = systems["projection"]
    direct = projection[:, :3]
    injection = np.zeros((STATE_DIMENSION, 3), dtype=np.float64)
    injection[:3] = np.eye(3)
    a = systems["reduced_transition"]
    b = injection @ control_model
    c = systems["z_matrix"]
    d = direct @ control_model
    q = injection @ omega @ injection.T
    n = injection @ omega @ direct.T
    sigma_z_squared = float(
        np.trace(projection @ systems["full_stationary"] @ projection.T)
        / OUTPUT_DIMENSION
    )
    expected_sigma = 0.03498049966054336
    if not math.isclose(sigma_z_squared, expected_sigma, rel_tol=0.0, abs_tol=1e-14):
        raise ValueError("recomputed sigma_Z^2 differs from the frozen P4-B reference")
    measurement = LAMBDA * sigma_z_squared * np.eye(OUTPUT_DIMENSION)
    ry = direct @ omega @ direct.T + measurement
    model = {"A": a.copy(), "B": b, "C": c.copy(), "D": d,
             "Q": _sym(q), "N": n, "R": _sym(ry)}
    prior = _sym(systems["reduced_stationary"])
    return model, sigma_z_squared, prior


def _control_schedule() -> np.ndarray:
    return np.asarray([p4b._control_at(index) for index in range(18_192)], dtype=np.float64)


def _generate_paths(
    systems: dict[str, Any],
    deterministic_h: np.ndarray,
    process_seeds: list[int],
    measurement_seeds: list[int],
    sigma_z_squared: float,
    *,
    include_true_state: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Generate only fresh P5 paths; true R is returned evaluator-side, never to fitting."""
    count = len(process_seeds)
    if len(measurement_seeds) != count:
        raise ValueError("process and measurement seed counts differ")
    stationary = _sym(systems["full_stationary"])
    omega = _sym(systems["omega"])
    stationary_factor = np.linalg.cholesky(stationary)
    omega_factor = np.linalg.cholesky(omega)
    injection = np.zeros((stationary.shape[0], omega.shape[0]), dtype=np.float64)
    injection[:omega.shape[0]] = np.eye(omega.shape[0])
    projection = systems["projection"]
    centered = np.empty((count, stationary.shape[0]), dtype=np.float64)
    innovations = np.empty((count, TRANSITIONS, omega.shape[0]), dtype=np.float64)
    measurement_noise = np.empty(
        (count, TRANSITIONS, OUTPUT_DIMENSION), dtype=np.float64
    )
    observations = np.empty((count, TRANSITIONS, OUTPUT_DIMENSION), dtype=np.float64)
    true_state = (
        np.empty((count, TRANSITIONS + 1, STATE_DIMENSION), dtype=np.float64)
        if include_true_state else None
    )
    last_progress_time = time.perf_counter()
    if progress_callback is not None:
        progress_callback({
            "phase": "path_generation",
            "event": "path_generation_started",
            "paths": count,
            "transitions_per_path": TRANSITIONS,
            "include_true_state": bool(include_true_state),
        })
    measurement_sd = math.sqrt(LAMBDA * sigma_z_squared)
    for path_index, (process_seed, measurement_seed) in enumerate(
        zip(process_seeds, measurement_seeds, strict=True)
    ):
        process_rng = np.random.default_rng(process_seed)
        centered[path_index] = (
            process_rng.standard_normal(stationary.shape[0]) @ stationary_factor.T
        )
        innovations[path_index] = process_rng.standard_normal(
            (TRANSITIONS, omega.shape[0])
        ) @ omega_factor.T
        measurement_rng = np.random.default_rng(measurement_seed)
        measurement_noise[path_index] = measurement_rng.standard_normal(
            (TRANSITIONS, OUTPUT_DIMENSION)
        )
    if true_state is not None:
        true_state[:, 0] = deterministic_h[0, :STATE_DIMENSION] \
            + centered[:, :STATE_DIMENSION]
    for step in range(TRANSITIONS):
        centered = centered @ systems["full_transition"].T \
            + innovations[:, step] @ injection.T
        output_mean = deterministic_h[step + 1] @ projection.T
        output_centered = centered @ projection.T
        observations[:, step] = (
            output_mean[None, :] + output_centered
            + measurement_sd * measurement_noise[:, step]
        )
        if true_state is not None:
            true_state[:, step + 1] = (
                deterministic_h[step + 1, :STATE_DIMENSION]
                + centered[:, :STATE_DIMENSION]
            )
        if progress_callback is not None and (step + 1) % 256 == 0:
            now = time.perf_counter()
            if now - last_progress_time >= 60.0:
                progress_callback({
                    "phase": "path_generation",
                    "event": "path_generation_progress",
                    "step": step + 1,
                    "transitions_per_path": TRANSITIONS,
                    "paths": count,
                })
                last_progress_time = now
    payload = np.ascontiguousarray(observations).view(np.uint8).tobytes()
    if progress_callback is not None:
        progress_callback({
            "phase": "path_generation",
            "event": "path_generation_complete",
            "paths": count,
            "transitions_per_path": TRANSITIONS,
        })
    return observations, true_state, _sha256(payload)


def _model_stationary(model: dict[str, np.ndarray]) -> np.ndarray:
    return _sym(solve_discrete_lyapunov(model["A"], model["Q"]))


def _deterministic_state_path(
    model: dict[str, np.ndarray], prehistory: np.ndarray, controls: np.ndarray
) -> np.ndarray:
    mean0, _ = estimator._controlled_mean_and_path(model["A"], model["B"], prehistory)
    means = np.empty((controls.shape[0] + 1, model["A"].shape[0]), dtype=np.float64)
    means[0] = mean0
    for index, value in enumerate(controls):
        means[index + 1] = model["A"] @ means[index] + model["B"] @ value
    return means


def _filter_paths(
    model: dict[str, np.ndarray],
    observations: np.ndarray,
    controls: np.ndarray,
    prehistory: np.ndarray,
    origins: tuple[int, ...] = (),
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Exact finite-history correlated-noise filter from the global stationary prior."""
    a, b, c, d, q, n, r = (model[key] for key in ("A", "B", "C", "D", "Q", "N", "R"))
    n_paths, time_count, output_dimension = observations.shape
    state_dimension = a.shape[0]
    p = _model_stationary(model)
    initial_mean, _ = estimator._controlled_mean_and_path(a, b, prehistory)
    means = np.empty((n_paths, time_count + 1, state_dimension), dtype=np.float64)
    covariances = np.empty((time_count + 1, state_dimension, state_dimension), dtype=np.float64)
    means[:, 0] = initial_mean
    covariances[0] = p
    origin_set = set(origins)
    origin_covariances: dict[int, np.ndarray] = {}
    last_progress_time = time.perf_counter()
    if progress_callback is not None:
        progress_callback({
            "event": "filter_started",
            "paths": n_paths,
            "transitions": time_count,
        })
    identity = np.eye(output_dimension, dtype=np.float64)
    for index in range(time_count):
        current_p = covariances[index]
        s = _sym(c @ current_p @ c.T + r)
        chol = np.linalg.cholesky(s)
        inverse = cho_solve((chol, True), identity, check_finite=False)
        cross = a @ current_p @ c.T + n
        gain = cross @ inverse
        innovation = observations[:, index] - means[:, index] @ c.T \
            - controls[index] @ d.T
        means[:, index + 1] = means[:, index] @ a.T \
            + controls[index] @ b.T + innovation @ gain.T
        covariances[index + 1] = _sym(
            a @ current_p @ a.T + q - gain @ s @ gain.T
        )
        if index + 1 in origin_set:
            origin_covariances[index + 1] = covariances[index + 1].copy()
        if progress_callback is not None and (index + 1) % 256 == 0:
            now = time.perf_counter()
            if now - last_progress_time >= 60.0:
                progress_callback({
                    "event": "filter_progress",
                    "time_index": index + 1,
                    "time_count": time_count,
                    "paths": n_paths,
                })
                last_progress_time = now
    if set(origin_covariances) != origin_set:
        raise RuntimeError("finite-history filter missed a frozen forecast origin")
    deterministic_states = _deterministic_state_path(model, prehistory, controls)
    if progress_callback is not None:
        progress_callback({
            "event": "filter_complete",
            "paths": n_paths,
            "transitions": time_count,
        })
    return means, covariances, origin_covariances, deterministic_states


def _current_covariances(
    model: dict[str, np.ndarray], horizons: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    a, c, n, r = model["A"], model["C"], model["N"], model["R"]
    stationary = _model_stationary(model)
    gamma0 = _sym(c @ stationary @ c.T + r)
    inverse, rank, _ = estimator._psd_pseudoinverse(gamma0)
    if rank != OUTPUT_DIMENSION:
        raise RuntimeError("positive-lambda stationary output covariance lacks rank 14")
    covariances = np.empty((len(horizons), OUTPUT_DIMENSION, OUTPUT_DIMENSION))
    cross_covariances = np.empty_like(covariances)
    for horizon_index, horizon in enumerate(horizons):
        power = np.linalg.matrix_power(a, horizon - 1)
        cross = c @ (
            a @ power @ stationary @ c.T + power @ n
        )
        cross_covariances[horizon_index] = cross
        covariances[horizon_index] = _sym(gamma0 - cross @ inverse @ cross.T)
    return covariances, cross_covariances, gamma0, rank


def _forecast_covariances(
    model: dict[str, np.ndarray],
    origin_covariances: dict[int, np.ndarray],
    origins: tuple[int, ...],
    horizons: tuple[int, ...],
) -> np.ndarray:
    a, c, q, r = model["A"], model["C"], model["Q"], model["R"]
    result = np.empty((len(origins), len(horizons), OUTPUT_DIMENSION, OUTPUT_DIMENSION))
    for origin_index, origin in enumerate(origins):
        state_covariance = origin_covariances[origin].copy()
        horizon_set = set(horizons)
        for step in range(1, max(horizons) + 1):
            output_covariance = _sym(c @ state_covariance @ c.T + r)
            if step in horizon_set:
                result[origin_index, horizons.index(step)] = output_covariance
            state_covariance = _sym(a @ state_covariance @ a.T + q)
    return result


def _forecast_means_history(
    model: dict[str, np.ndarray],
    posterior_mean: np.ndarray,
    origin: int,
    controls: np.ndarray,
    horizons: tuple[int, ...],
) -> dict[int, np.ndarray]:
    a, b, c, d = model["A"], model["B"], model["C"], model["D"]
    state = posterior_mean.copy()
    result: dict[int, np.ndarray] = {}
    wanted = set(horizons)
    for step in range(1, max(horizons) + 1):
        transition_index = origin + step - 1
        output_mean = c @ state + d @ controls[transition_index]
        if step in wanted:
            result[step] = output_mean
        state = a @ state + b @ controls[transition_index]
    return result


def _forecast_means_current(
    gamma0_inverse: np.ndarray,
    cross_covariances: np.ndarray,
    deterministic_output_means: np.ndarray,
    observations_at_origin: np.ndarray,
    origin: int,
    horizons: tuple[int, ...],
) -> dict[int, np.ndarray]:
    residual = observations_at_origin - deterministic_output_means[origin - 1]
    return {
        horizon: deterministic_output_means[origin + horizon - 1]
        + cross_covariances[horizon_index] @ gamma0_inverse @ residual
        for horizon_index, horizon in enumerate(horizons)
    }


def _energy_score_batches(
    mean: np.ndarray, covariance: np.ndarray, target: np.ndarray, normals: np.ndarray
) -> np.ndarray:
    factor = np.linalg.cholesky(_sym(covariance))
    draws = mean[None, :] + normals @ factor.T
    scores = np.empty(BATCHES, dtype=np.float64)
    for batch in range(BATCHES):
        sample = draws[batch * DRAWS_PER_BATCH:(batch + 1) * DRAWS_PER_BATCH]
        first = float(np.linalg.norm(sample - target[None, :], axis=1).mean())
        pairwise = np.linalg.norm(sample[:, None, :] - sample[None, :, :], axis=2)
        second = float((pairwise.sum() - np.trace(pairwise))
                       / (DRAWS_PER_BATCH * (DRAWS_PER_BATCH - 1)))
        scores[batch] = first - 0.5 * second
    return scores


def _common_forecast_normals(
    path_id: int, origin_index: int, horizon_index: int
) -> np.ndarray:
    batches = []
    for batch_index in range(BATCHES):
        seed = 21_000_000 + 1_000_000 * LAMBDA_INDEX + 10_000 * path_id \
            + 100 * origin_index + 10 * horizon_index + batch_index
        rng = np.random.default_rng(seed)
        batches.append(rng.standard_normal((DRAWS_PER_BATCH, OUTPUT_DIMENSION)))
    return np.concatenate(batches, axis=0)


def _fit_similarity(
    learned_means: np.ndarray,
    learned_deterministic: np.ndarray,
    oracle_means: np.ndarray,
    oracle_deterministic: np.ndarray,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    learned = (learned_means[:, 1:] - learned_deterministic[None, 1:]).reshape(-1, STATE_DIMENSION)
    oracle = (oracle_means[:, 1:] - oracle_deterministic[None, 1:]).reshape(-1, STATE_DIMENSION)
    xx = learned.T @ learned
    yx = oracle.T @ learned
    inverse, rank, _ = estimator._psd_pseudoinverse(xx)
    transform = yx @ inverse
    singular_values = np.linalg.svd(transform, compute_uv=False)
    transform_rank = int(np.count_nonzero(
        singular_values > np.finfo(np.float64).eps * STATE_DIMENSION
        * (float(singular_values[0]) if singular_values.size else 0.0)
    ))
    finite = bool(np.all(np.isfinite(transform)) and np.all(np.isfinite(singular_values)))
    residual = float(np.linalg.norm(oracle - learned @ transform.T)
                     / max(np.linalg.norm(oracle), np.finfo(np.float64).tiny)) if finite else None
    valid = bool(finite and rank == STATE_DIMENSION and transform_rank == STATE_DIMENSION)
    return (transform if valid else None), {
        "training_state_rank": rank,
        "transform_rank": transform_rank,
        "condition_number": float(np.linalg.cond(transform)) if valid else None,
        "relative_training_residual": residual,
        "training_state_pairs": int(learned.shape[0]),
        "valid_nonsingular_map": valid,
    }


def _output_autocovariances(model: dict[str, np.ndarray], max_lag: int = 64) -> np.ndarray:
    a, c, q, n, r = model["A"], model["C"], model["Q"], model["N"], model["R"]
    stationary = _sym(solve_discrete_lyapunov(a, q))
    result = np.empty((max_lag + 1, OUTPUT_DIMENSION, OUTPUT_DIMENSION))
    result[0] = _sym(c @ stationary @ c.T + r)
    previous_power = np.eye(a.shape[0], dtype=np.float64)
    for lag in range(1, max_lag + 1):
        current_power = a @ previous_power
        result[lag] = (
            c @ current_power @ stationary @ c.T + c @ previous_power @ n
        )
        previous_power = current_power
    return result


def _control_response(
    model: dict[str, np.ndarray], prehistory: np.ndarray, controls: np.ndarray,
    input_index: int,
) -> np.ndarray:
    selected_pre = np.zeros_like(prehistory)
    selected_pre[:, input_index] = prehistory[:, input_index]
    selected_controls = np.zeros_like(controls)
    selected_controls[:, input_index] = controls[:, input_index]
    a, b, c, d = (model[key] for key in ("A", "B", "C", "D"))
    mean0, _ = estimator._controlled_mean_and_path(
        a, b, selected_pre
    )
    state = mean0
    response = np.empty((controls.shape[0], OUTPUT_DIMENSION), dtype=np.float64)
    for index, value in enumerate(selected_controls):
        response[index] = c @ state + d @ value
        state = a @ state + b @ value
    return response


def _observable_fit(
    model: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    true_output_mean: np.ndarray,
    prehistory: np.ndarray,
    controls: np.ndarray,
    truth_autocovariances: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    means = _deterministic_state_path(model, prehistory, controls)
    fitted_output_mean = means[:-1] @ model["C"].T + controls @ model["D"].T
    mean_error = fitted_output_mean - true_output_mean
    response_errors = []
    response_component_errors = []
    for input_index in range(INPUT_DIMENSION):
        fitted_component = _control_response(model, prehistory, controls, input_index)
        truth_component = _control_response(truth, prehistory, controls, input_index)
        component_error = fitted_component - truth_component
        response_component_errors.append(float(np.sqrt(np.mean(component_error ** 2))))
        response_errors.append(component_error)
    fitted_autocovariance = _output_autocovariances(model, 64)
    difference = fitted_autocovariance - truth_autocovariances
    denominator = np.maximum(
        np.linalg.norm(truth_autocovariances, axis=(1, 2)), np.finfo(np.float64).tiny
    )
    response_bias = np.stack(response_errors, axis=0).mean(axis=1)
    relative_autocovariance_error = np.linalg.norm(
        difference, axis=(1, 2)
    ) / denominator
    return {
        "control_conditioned_output_mean_rmse": float(np.sqrt(np.mean(mean_error ** 2))),
        "control_conditioned_output_mean_max_absolute_error": float(np.max(np.abs(mean_error))),
        "control_conditioned_output_mean_signed_bias_by_coordinate": (
            mean_error.mean(axis=0).tolist()
        ),
        "control_to_output_response_rmse_by_input": response_component_errors,
        "control_to_output_response_signed_bias_by_input_and_coordinate": (
            response_bias.tolist()
        ),
        "autocovariance_relative_frobenius_error_by_lag_0_to_64": (
            relative_autocovariance_error.tolist()
        ),
        "autocovariance_relative_frobenius_error_mean": float(
            np.mean(relative_autocovariance_error)
        ),
    }, difference


def _observable_bundle_summary(
    fit_records: list[list[dict[str, Any]]],
    covariance_differences: np.ndarray,
    truth_autocovariances: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    denominator = np.maximum(
        np.linalg.norm(truth_autocovariances, axis=(1, 2)),
        np.finfo(np.float64).tiny,
    )
    for size_index, size in enumerate(TRAINING_SIZES):
        records = [
            bundle[size_index]["observable_fit"]
            for bundle in fit_records
            if len(bundle) > size_index and bundle[size_index].get("observable_fit") is not None
        ]
        differences = covariance_differences[:, size_index]
        differences = differences[
            np.all(np.isfinite(differences), axis=(1, 2, 3))
        ]
        if not records:
            result[str(size)] = {
                "training_bundles_contributing": 0,
                "summary_status": "unavailable_due_fit_failure",
            }
            continue
        if differences.shape[0] != len(records):
            raise RuntimeError("observable-fit summary has inconsistent valid bundle counts")
        output_bias = np.asarray([
            record["control_conditioned_output_mean_signed_bias_by_coordinate"]
            for record in records
        ])
        response_bias = np.asarray([
            record["control_to_output_response_signed_bias_by_input_and_coordinate"]
            for record in records
        ])
        output_rmse = np.asarray([
            record["control_conditioned_output_mean_rmse"] for record in records
        ])
        response_rmse = np.asarray([
            record["control_to_output_response_rmse_by_input"] for record in records
        ])
        relative_errors = np.linalg.norm(differences, axis=(2, 3)) / denominator[None, :]
        mean_covariance_bias = differences.mean(axis=0)
        relative_covariance_bias = (
            np.linalg.norm(mean_covariance_bias, axis=(1, 2)) / denominator
        )
        enough_bundles = len(records) > 1
        result[str(size)] = {
            "training_bundles_contributing": len(records),
            "mean_signed_output_mean_error_by_coordinate": output_bias.mean(axis=0).tolist(),
            "between_bundle_variance_of_signed_output_mean_error_by_coordinate": (
                np.var(output_bias, axis=0, ddof=1).tolist() if enough_bundles else None
            ),
            "control_conditioned_output_mean_rmse_across_bundles": {
                "mean": float(output_rmse.mean()),
                "sample_variance": (
                    float(np.var(output_rmse, ddof=1)) if enough_bundles else None
                ),
            },
            "mean_signed_control_response_error_by_input_and_coordinate": (
                response_bias.mean(axis=0).tolist()
            ),
            "between_bundle_variance_of_signed_control_response_error_by_input_and_coordinate": (
                np.var(response_bias, axis=0, ddof=1).tolist() if enough_bundles else None
            ),
            "control_to_output_response_rmse_by_input_across_bundles": {
                "mean": response_rmse.mean(axis=0).tolist(),
                "sample_variance": (
                    np.var(response_rmse, axis=0, ddof=1).tolist()
                    if enough_bundles else None
                ),
            },
            "across_bundle_mean_autocovariance_bias_norm_relative_by_lag_0_to_64": (
                relative_covariance_bias.tolist()
            ),
            "mean_relative_autocovariance_error_by_lag_0_to_64": (
                relative_errors.mean(axis=0).tolist()
            ),
            "between_bundle_variance_of_relative_autocovariance_error_by_lag_0_to_64": (
                np.var(relative_errors, axis=0, ddof=1).tolist()
                if enough_bundles else None
            ),
        }
    return result


def _generate_seed_lists() -> tuple[list[int], list[int], list[int], list[int]]:
    # The comprehensions are explicit to preserve the protocol's bundle/path indices.
    train_process = [20_300_000 + 1000 * bundle + path
                     for bundle in range(TRAINING_BUNDLES) for path in range(32)]
    train_measurement = [20_380_000 + 1000 * bundle + 100 * LAMBDA_INDEX + path
                         for bundle in range(TRAINING_BUNDLES) for path in range(32)]
    test_process = [20_320_000 + path for path in range(TEST_PATHS)]
    test_measurement = [20_392_000 + 100 * LAMBDA_INDEX + path
                        for path in range(TEST_PATHS)]
    return train_process, train_measurement, test_process, test_measurement


def _bootstrap_metrics(
    score_batches: np.ndarray,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    n_conditions, n_bundles, n_paths, n_origins, n_horizons, n_batches = score_batches.shape
    metric_batches: dict[str, np.ndarray] = {}
    for condition_index, condition in enumerate(CONDITIONS):
        for horizon_index, horizon in enumerate(HORIZONS):
            metric_batches[f"energy_score/{condition}/h{horizon}"] = (
                score_batches[condition_index, :, :, :, horizon_index, :].mean(axis=2)
            )
    for horizon_index, horizon in enumerate(HORIZONS):
        oracle_delta = (
            score_batches[0, 0, :, :, horizon_index, :]
            - score_batches[1, 0, :, :, horizon_index, :]
        ).mean(axis=1)
        metric_batches[f"delta_history_oracle/h{horizon}"] = np.broadcast_to(
            oracle_delta[None, :, :], (n_bundles, n_paths, n_batches)
        ).copy()
        for size_index, size in enumerate(TRAINING_SIZES):
            current_index = 2 + size_index
            history_index = 5 + size_index
            learned_delta = (
                score_batches[current_index, :, :, :, horizon_index, :]
                - score_batches[history_index, :, :, :, horizon_index, :]
            ).mean(axis=2)
            remaining_gap = (
                score_batches[history_index, :, :, :, horizon_index, :]
                - score_batches[1, :, :, :, horizon_index, :]
            ).mean(axis=2)
            metric_batches[f"delta_history_learned_N{size}/h{horizon}"] = learned_delta
            metric_batches[f"remaining_history_gap_N{size}/h{horizon}"] = remaining_gap
        gap_reduction = (
            score_batches[5, :, :, :, horizon_index, :]
            - score_batches[7, :, :, :, horizon_index, :]
        ).mean(axis=2)
        metric_batches[f"gap_reduction_4_to_32/h{horizon}"] = gap_reduction

    oracle_path_values = (
        score_batches[0, 0, :, :, 0, :] - score_batches[1, 0, :, :, 0, :]
    ).mean(axis=(1, 2))
    oracle_boot = np.empty((BOOTSTRAP_REPLICATES,), dtype=np.float64)
    keys = tuple(metric_batches)
    boot = {key: np.empty((BOOTSTRAP_REPLICATES,), dtype=np.float64) for key in keys}
    if progress_callback is not None:
        progress_callback({
            "phase": "bootstrap_inference",
            "event": "bootstrap_started",
            "replicates": BOOTSTRAP_REPLICATES,
        })
    for replicate in range(BOOTSTRAP_REPLICATES):
        rng = np.random.default_rng(32_010_000 + replicate)
        bundle_index = rng.integers(n_bundles, size=n_bundles)
        path_index = rng.integers(n_paths, size=n_paths)
        batch_index = rng.integers(n_batches, size=(n_bundles, n_paths, n_batches))
        oracle_boot[replicate] = oracle_path_values[path_index].mean()
        for key, values in metric_batches.items():
            selected = values[bundle_index[:, None], path_index[None, :], :]
            chosen = np.take_along_axis(selected, batch_index, axis=2)
            boot[key][replicate] = chosen.mean()
        if progress_callback is not None and (replicate + 1) % 100 == 0:
            progress_callback({
                "phase": "bootstrap_inference",
                "event": "bootstrap_progress",
                "replicate": replicate + 1,
                "replicates": BOOTSTRAP_REPLICATES,
            })
    summaries: dict[str, Any] = {}
    for key, values in metric_batches.items():
        point = float(values.mean())
        lower, upper = np.quantile(boot[key], [0.025, 0.975])
        summaries[key] = {
            "mean": point,
            "two_sided_95_crossed_bootstrap_interval": [float(lower), float(upper)],
            "crossed_bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed_formula": "32010000 + replicate_index; shared paired resamples across metrics",
            "training_bundle_clusters": n_bundles,
            "test_path_clusters": n_paths,
            "forecast_score_batches": n_batches,
        }
    lower, upper = np.quantile(oracle_boot, [0.025, 0.975])
    oracle_gate = {
        "mean": float(oracle_path_values.mean()),
        "test_path_cluster_standard_error": float(
            oracle_path_values.std(ddof=1) / math.sqrt(oracle_path_values.size)
        ),
        "two_sided_95_percentile_interval": [float(lower), float(upper)],
        "lower_95_percentile_bound": float(lower),
        "independent_test_path_clusters": int(oracle_path_values.size),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed_formula": "32010000 + replicate_index; test-path resamples shared with crossed paired metrics",
    }
    if progress_callback is not None:
        progress_callback({
            "phase": "bootstrap_inference",
            "event": "bootstrap_complete",
            "replicates": BOOTSTRAP_REPLICATES,
        })
    return summaries, boot, oracle_gate


def _score_summary(
    score_batches: np.ndarray,
    coverage50: np.ndarray,
    coverage90: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    score_result: dict[str, Any] = {}
    coverage_result: dict[str, Any] = {}
    n_origins = score_batches.shape[3]
    for condition_index, condition in enumerate(CONDITIONS):
        score_result[condition] = {}
        coverage_result[condition] = {}
        for horizon_index, horizon in enumerate(HORIZONS):
            batches = score_batches[condition_index, :, :, :, horizon_index, :]
            path_score = batches.mean(axis=(0, 2, 3))
            mc_variance = batches.var(axis=-1, ddof=1).sum(axis=2) / (BATCHES * n_origins ** 2)
            mcse = float(np.sqrt(mc_variance).mean())
            score_result[condition][str(horizon)] = {
                "mean_energy_score": float(batches.mean()),
                "test_path_cluster_se_after_bundle_averaging": float(
                    path_score.std(ddof=1) / math.sqrt(path_score.size)
                ),
                "forecast_monte_carlo_se_of_origin_averaged_path_score": mcse,
            }
            c50 = coverage50[condition_index, :, :, horizon_index, :].mean(axis=0)
            c90 = coverage90[condition_index, :, :, horizon_index, :].mean(axis=0)
            coverage_result[condition][str(horizon)] = {
                "50_percent_marginal_coverage_by_coordinate": c50.mean(axis=0).tolist(),
                "50_percent_marginal_coverage_pooled": float(c50.mean()),
                "50_percent_path_cluster_se_pooled": float(
                    c50.mean(axis=1).std(ddof=1) / math.sqrt(c50.shape[0])
                ),
                "90_percent_marginal_coverage_by_coordinate": c90.mean(axis=0).tolist(),
                "90_percent_marginal_coverage_pooled": float(c90.mean()),
                "90_percent_path_cluster_se_pooled": float(
                    c90.mean(axis=1).std(ddof=1) / math.sqrt(c90.shape[0])
                ),
            }
    return score_result, coverage_result


def _state_diagnostic_summary(
    learned_rmse: np.ndarray,
    oracle_rmse: np.ndarray,
    bayes_sd: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for size_index, size in enumerate(TRAINING_SIZES):
        learned = learned_rmse[:, size_index]
        oracle = oracle_rmse[:, size_index]
        bayes = bayes_sd[:, size_index]
        valid_bundles = np.all(np.isfinite(learned), axis=(1, 2))
        learned_summary: dict[str, Any] = {
            "valid_training_bundle_count": int(valid_bundles.sum()),
            "learned_mapped_normalized_rmse_by_coordinate": None,
            "learned_mapped_normalized_rmse_pooled": None,
            "learned_mapped_path_cluster_se_pooled": None,
        }
        if np.any(valid_bundles):
            valid_learned = learned[valid_bundles]
            path_learned = valid_learned.mean(axis=0)
            path_rmse = np.sqrt(np.mean(path_learned ** 2, axis=1))
            learned_summary.update({
                "learned_mapped_normalized_rmse_by_coordinate": (
                    valid_learned.mean(axis=(0, 1)).tolist()
                ),
                "learned_mapped_normalized_rmse_pooled": float(
                    np.sqrt(np.mean(valid_learned ** 2))
                ),
                "learned_mapped_path_cluster_se_pooled": float(
                    path_rmse.std(ddof=1) / math.sqrt(path_rmse.size)
                ),
            })
        result[str(size)] = {
            **learned_summary,
            "oracle_posterior_normalized_rmse_by_coordinate": (
                oracle.mean(axis=(0, 1)).tolist()
            ),
            "oracle_posterior_normalized_rmse_pooled": float(
                np.sqrt(np.mean(oracle ** 2))
            ),
            "oracle_bayes_posterior_sd_normalized_by_coordinate": (
                bayes.mean(axis=(0, 1)).tolist()
            ),
            "independent_test_path_clusters": int(oracle.shape[1]),
            "interpretation": "evaluator-only state diagnostics; not a prerequisite for observable-Y gains",
        }
    return result


def _psd_projection(matrix: np.ndarray) -> tuple[np.ndarray, list[float]]:
    symmetric = _sym(matrix)
    values, vectors = np.linalg.eigh(symmetric)
    projected = (vectors * np.maximum(values, 0.0)) @ vectors.T
    return _sym(projected), [float(value) for value in values]


def _crossed_variance_components(
    batch_outcomes: np.ndarray,
) -> dict[str, Any]:
    values = np.asarray(batch_outcomes, dtype=np.float64)
    bundles, paths, batches, outcomes = values.shape
    cell = values.mean(axis=2)
    grand = cell.mean(axis=(0, 1))
    row = cell.mean(axis=1)
    column = cell.mean(axis=0)
    residual = cell - row[:, None, :] - column[None, :, :] + grand
    ms_row = paths * (row - grand).T @ (row - grand) / (bundles - 1)
    ms_column = bundles * (column - grand).T @ (column - grand) / (paths - 1)
    ms_interaction = np.einsum("rtq,rts->qs", residual, residual) \
        / ((bundles - 1) * (paths - 1))
    batch_centered = values - values.mean(axis=2, keepdims=True)
    mc_covariance = np.einsum("rtbq,rtbs->qs", batch_centered, batch_centered) \
        / (bundles * paths * (batches - 1) * batches)
    raw_train = (ms_row - ms_interaction) / paths
    raw_test = (ms_column - ms_interaction) / bundles
    raw_interaction = ms_interaction - mc_covariance
    train_cov, train_eigs = _psd_projection(raw_train)
    test_cov, test_eigs = _psd_projection(raw_test)
    interaction_cov, interaction_eigs = _psd_projection(raw_interaction)
    mc_cov, mc_eigs = _psd_projection(mc_covariance)
    return {
        "pilot_mean_vector": grand.tolist(),
        "training_bundle_covariance": train_cov.tolist(),
        "test_path_covariance": test_cov.tolist(),
        "bundle_by_path_interaction_covariance": interaction_cov.tolist(),
        "forecast_score_monte_carlo_mean_covariance": mc_cov.tolist(),
        "raw_eigenvalues_before_psd_projection": {
            "training_bundle": train_eigs,
            "test_path": test_eigs,
            "bundle_by_path_interaction": interaction_eigs,
            "forecast_score_monte_carlo": mc_eigs,
        },
        "estimation_method": "balanced crossed two-way ANOVA method of moments; forecast batch-mean covariance subtracted from interaction component",
    }


def _wilson(successes: int, trials: int) -> list[float]:
    z = WILSON_Z_975
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2.0 * trials)) / denominator
    half = z * math.sqrt(
        proportion * (1.0 - proportion) / trials + z * z / (4.0 * trials * trials)
    ) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _bootstrap_weight_table(
    rng: np.random.Generator, bundles: int, paths: int, batches: int = BATCHES,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> np.ndarray:
    row_draws = rng.integers(bundles, size=(replicates, bundles), dtype=np.uint8)
    path_draws = rng.integers(paths, size=(replicates, paths), dtype=np.uint8)
    batch_draws = rng.integers(
        batches, size=(replicates, bundles, paths, batches), dtype=np.uint8
    )
    linear_indices = (
        row_draws.astype(np.uint32)[:, :, None, None] * (paths * batches)
        + path_draws.astype(np.uint32)[:, None, :, None] * batches
        + batch_draws.astype(np.uint32)
    )
    cell_count = bundles * paths * batches
    weights = np.empty((replicates, cell_count), dtype=np.uint16)
    for replicate in range(replicates):
        weights[replicate] = np.bincount(
            linear_indices[replicate].ravel(), minlength=cell_count
        ).astype(np.uint16)
    del row_draws, path_draws, batch_draws, linear_indices
    return weights.reshape(replicates, bundles, paths, batches)


def _precision_planning(
    pilot_batch_outcomes: np.ndarray,
    delta_reference: float,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    components = _crossed_variance_components(pilot_batch_outcomes)
    train_cov = np.asarray(components["training_bundle_covariance"], dtype=np.float64)
    test_cov = np.asarray(components["test_path_covariance"], dtype=np.float64)
    interaction_cov = np.asarray(
        components["bundle_by_path_interaction_covariance"], dtype=np.float64
    )
    mc_cov = np.asarray(components["forecast_score_monte_carlo_mean_covariance"], dtype=np.float64)
    if not all(np.all(np.isfinite(matrix)) for matrix in
               (train_cov, test_cov, interaction_cov, mc_cov)):
        if progress_callback is not None:
            progress_callback({
                "phase": "precision_planning",
                "event": "precision_planning_skipped_unestimable_variance",
            })
        return {"status": "no_go_unestimable_variance_components", "components": components}

    maximum_bundles, maximum_paths = max(R_GRID), max(T_GRID)
    dimensions = pilot_batch_outcomes.shape[-1]
    factors = []
    for covariance in (train_cov, test_cov, interaction_cov, 8.0 * mc_cov):
        values, vectors = np.linalg.eigh(_sym(covariance))
        factors.append(vectors * np.sqrt(np.maximum(values, 0.0)))
    train_factor, test_factor, interaction_factor, batch_factor = factors
    sim_shape = (PLANNING_REPLICATES, maximum_bundles, maximum_paths, BATCHES, dimensions)
    precision_results: dict[tuple[int, int], dict[str, Any]] = {}
    grid_total = len(R_GRID) * len(T_GRID)
    if progress_callback is not None:
        progress_callback({
            "phase": "precision_planning",
            "event": "precision_simulation_started",
            "replicates": PLANNING_REPLICATES,
            "grid_pairs": grid_total,
        })
    grid_index = 0
    with tempfile.TemporaryDirectory(prefix="p5a_precision_") as temporary:
        simulation_path = Path(temporary) / "crossed_effect_simulations.bin"
        simulations = np.memmap(simulation_path, mode="w+", dtype=np.float64, shape=sim_shape)
        bootstrap_rng: np.random.Generator | None = None
        for simulation_index in range(PLANNING_REPLICATES):
            seed = 32_000_000 + simulation_index
            rng = np.random.default_rng(seed)
            bundle_effect = rng.standard_normal((maximum_bundles, dimensions)) @ train_factor.T
            path_effect = rng.standard_normal((maximum_paths, dimensions)) @ test_factor.T
            interaction = rng.standard_normal(
                (maximum_bundles, maximum_paths, dimensions)
            ) @ interaction_factor.T
            batch_error = rng.standard_normal(
                (maximum_bundles, maximum_paths, BATCHES, dimensions)
            ) @ batch_factor.T
            simulations[simulation_index] = (
                bundle_effect[:, None, None, :]
                + path_effect[None, :, None, :]
                + interaction[:, :, None, :]
                + batch_error
            )
            if progress_callback is not None and (simulation_index + 1) % 100 == 0:
                progress_callback({
                    "phase": "precision_planning",
                    "event": "precision_simulation_progress",
                    "simulation_index": simulation_index + 1,
                    "simulation_replicates": PLANNING_REPLICATES,
                    "grid_pairs": grid_total,
                })
            if simulation_index == PLANNING_REPLICATES - 1:
                bootstrap_rng = rng
        simulations.flush()
        if progress_callback is not None:
            progress_callback({
                "phase": "precision_planning",
                "event": "precision_simulation_complete",
                "simulation_replicates": PLANNING_REPLICATES,
                "grid_pairs": grid_total,
            })
        if bootstrap_rng is None:
            raise RuntimeError("precision simulation did not initialize its bootstrap stream")

        for bundles in R_GRID:
            for paths in T_GRID:
                grid_index += 1
                if progress_callback is not None:
                    progress_callback({
                        "phase": "precision_planning",
                        "event": "precision_grid_pair_started",
                        "grid_index": grid_index,
                        "grid_pairs": grid_total,
                        "R": bundles,
                        "T": paths,
                    })
                weights = _bootstrap_weight_table(
                    bootstrap_rng, bundles, paths, replicates=BOOTSTRAP_REPLICATES
                )
                flat_weights = weights.reshape(BOOTSTRAP_REPLICATES, -1)
                denominator = float(bundles * paths * BATCHES)
                half_widths = np.empty((PLANNING_REPLICATES, dimensions), dtype=np.float64)
                null_coverage = np.empty((PLANNING_REPLICATES, dimensions), dtype=np.bool_)
                for simulation_start in range(0, PLANNING_REPLICATES, 8):
                    simulation_stop = min(simulation_start + 8, PLANNING_REPLICATES)
                    simulation_count = simulation_stop - simulation_start
                    outcomes = np.asarray(
                        simulations[simulation_start:simulation_stop, :bundles, :paths],
                        dtype=np.float64,
                    )
                    outcomes_matrix = outcomes.transpose(1, 2, 3, 0, 4).reshape(
                        -1, simulation_count * dimensions
                    )
                    bootstrap_means = np.empty(
                        (BOOTSTRAP_REPLICATES, simulation_count, dimensions),
                        dtype=np.float64,
                    )
                    for start in range(0, BOOTSTRAP_REPLICATES, 128):
                        stop = min(start + 128, BOOTSTRAP_REPLICATES)
                        chunk = flat_weights[start:stop].astype(np.float64)
                        bootstrap_means[start:stop] = (
                            (chunk @ outcomes_matrix).reshape(
                                stop - start, simulation_count, dimensions
                            ) / denominator
                        )
                    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975], axis=0)
                    half_widths[simulation_start:simulation_stop] = (upper - lower) * 0.5
                    null_coverage[simulation_start:simulation_stop] = (
                        (lower <= 0.0) & (upper >= 0.0)
                    )
                    if progress_callback is not None and simulation_start % 800 == 0:
                        progress_callback({
                            "phase": "precision_planning",
                            "event": "precision_grid_pair_progress",
                            "grid_index": grid_index,
                            "grid_pairs": grid_total,
                            "R": bundles,
                            "T": paths,
                            "simulation_index": simulation_stop,
                            "simulation_replicates": PLANNING_REPLICATES,
                        })
                sensitivity: dict[str, Any] = {}
                for fraction in (0.25, 0.5, 1.0):
                    target = fraction * delta_reference
                    attained = np.all(half_widths <= target, axis=1)
                    successes = int(attained.sum())
                    sensitivity[str(fraction)] = {
                        "half_width_target": target,
                        "both_primary_contrasts_attained": successes / PLANNING_REPLICATES,
                        "wilson_95_interval": _wilson(successes, PLANNING_REPLICATES),
                    }
                coverage = {}
                for index, name in enumerate(("delta_history_learned_N32", "gap_reduction_4_to_32")):
                    successes = int(null_coverage[:, index].sum())
                    coverage[name] = {
                        "null_interval_coverage": successes / PLANNING_REPLICATES,
                        "wilson_95_interval": _wilson(successes, PLANNING_REPLICATES),
                    }
                meets = (
                    sensitivity["0.25"]["wilson_95_interval"][0] >= 0.90
                    and all(
                        item["wilson_95_interval"][0] <= 0.95
                        <= item["wilson_95_interval"][1]
                        for item in coverage.values()
                    )
                )
                precision_results[(bundles, paths)] = {
                    "R": bundles,
                    "T": paths,
                    "cost_R_times_T": bundles * paths,
                    "precision_sensitivity": sensitivity,
                    "null_coverage": coverage,
                    "selected_by_rule": bool(meets),
                    "planning_simulation_replicates": PLANNING_REPLICATES,
                    "bootstrap_interval_replicates_per_simulation": BOOTSTRAP_REPLICATES,
                    "planning_seed_formula": "32000000 + simulation_index",
                    "bootstrap_weights": "5000 crossed row/test resamples with within-cell energy-score batch resampling; common resamples across simulated data",
                }
                if progress_callback is not None:
                    progress_callback({
                        "phase": "precision_planning",
                        "event": "precision_grid_pair_complete",
                        "grid_index": grid_index,
                        "grid_pairs": grid_total,
                        "R": bundles,
                        "T": paths,
                        "selected_by_rule": bool(meets),
                    })
                del weights, flat_weights, half_widths, null_coverage
        del simulations
    ordered = sorted(precision_results.values(), key=lambda item: (
        item["cost_R_times_T"], item["R"], item["T"]
    ))
    selected = next((item for item in ordered if item["selected_by_rule"]), None)
    if progress_callback is not None:
        progress_callback({
            "phase": "precision_planning",
            "event": "precision_planning_complete",
            "grid_pairs_evaluated": len(precision_results),
            "recommended_R_T": None if selected is None else {
                "R": selected["R"], "T": selected["T"],
            },
        })
    return {
        "status": "completed",
        "variance_components": components,
        "precision_target_reference": delta_reference,
        "precision_fractions": [0.25, 0.5, 1.0],
        "selection_rule": "lowest R*T with Wilson lower bound >=0.90 for both primary contrasts at 0.25*delta_ref, and each null-coverage Wilson interval containing 0.95; ties smaller R then smaller T",
        "grid_results": [precision_results[(r, t)] for r in R_GRID for t in T_GRID],
        "recommended_R_T": None if selected is None else {"R": selected["R"], "T": selected["T"]},
        "meets_precision_rule": selected is not None,
        "confirmatory_fits_run": False,
    }


def _summarize_fit_failures(fit_records: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    failures = []
    for bundle_index, bundle in enumerate(fit_records):
        for item in bundle:
            if not item["fit_succeeded"]:
                failures.append({
                    "bundle_id": bundle_index,
                    "training_size": item["training_size"],
                    "failure": item.get("failure"),
                })
    return failures


def _result_base(
    protocol: dict[str, Any], hashes: dict[str, str], seed_manifest: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema": "magi_p5a_pilot_result_v1",
        "phase": "P5-A",
        "status": "running",
        "authorization": {
            "pilot_authorized_by_user": True,
            "scope": "lambda=0.1 pilot, its predeclared precision-planning simulation, and result review only",
            "confirmatory_execution_authorized": False,
            "protocol_global_execution_authorized_field_unchanged": protocol["execution_authorized"],
        },
        "protocol": {
            "path": str(PROTOCOL_PATH.relative_to(ROOT)),
            "sha256": PROTOCOL_SHA256,
            "status": protocol["status"],
            "independent_review": protocol["independent_review"],
        },
        "source_hashes": hashes,
        "execution_environment": {
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "available_cpu_count": os.cpu_count(),
            "blas_thread_limit": BLAS_THREAD_LIMIT,
            "optimizer_worker_cap": estimator.MAX_OPTIMIZER_WORKERS,
            "optimizer_worker_blas_thread_limit": 1,
            "blas_thread_environment": {
                name: os.environ[name]
                for name in (
                    "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                )
            },
            "nll_gradient_backend": "NumPy/SciPy exact analytic gradient",
            "progress_file": str(PROGRESS_PATH.relative_to(ROOT)),
        },
        "lambda_zero_analytic_check": {
            "status": "analytic_only_no_fit_forecast_or_score",
            "true_model_output_innovation_support_rank": 3,
            "source_p4_b_result_sha256": hashes["p4_b_result"],
            "p5_lambda_zero_model_fit_run": False,
            "p5_lambda_zero_forecast_or_score_generated": False,
        },
        "pilot_design": {
            "lambda": LAMBDA,
            "lambda_index": LAMBDA_INDEX,
            "independent_training_bundles": TRAINING_BUNDLES,
            "nested_training_sizes": list(TRAINING_SIZES),
            "independent_test_paths": TEST_PATHS,
            "transitions_per_path": TRANSITIONS,
            "forecast_origins_relative_to_transition_10000": list(ORIGINS),
            "horizons": list(HORIZONS),
            "forecast_draws": FORECAST_DRAWS,
            "forecast_score_batches": BATCHES,
            "draws_per_batch": DRAWS_PER_BATCH,
            "target": "future observable Y in R^14",
            "test_paths_crossed_with_training_bundles": True,
            "pilot_paths_reused_for_confirmatory_inference": False,
        },
        "seed_manifest": seed_manifest,
        "confirmatory": {
            "status": "not_run",
            "training_fits_run": 0,
            "confirmatory_seed_namespace_generated": False,
            "user_authorization_required": True,
        },
    }


def _write_artifacts(result: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    if OUTPUT_PATH.exists() or ARRAYS_PATH.exists():
        raise FileExistsError("refusing to overwrite frozen P5-A pilot artifacts")
    ARRAYS_PATH.parent.mkdir(parents=True, exist_ok=True)
    json.dumps(result, allow_nan=False)
    with tempfile.TemporaryDirectory(
        prefix="p5a_artifacts_", dir=ARRAYS_PATH.parent
    ) as temporary:
        temporary_directory = Path(temporary)
        temporary_arrays = temporary_directory / ARRAYS_PATH.name
        temporary_result = temporary_directory / OUTPUT_PATH.name
        with temporary_arrays.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        result["artifacts"] = {
            "result_json": str(OUTPUT_PATH.relative_to(ROOT)),
            "array_sidecar": str(ARRAYS_PATH.relative_to(ROOT)),
            "array_sidecar_sha256": _sha256_file(temporary_arrays),
        }
        payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        temporary_result.write_text(payload, encoding="utf-8")
        os.replace(temporary_arrays, ARRAYS_PATH)
        os.replace(temporary_result, OUTPUT_PATH)


def run_pilot() -> dict[str, Any]:
    _write_progress({"phase": "input_validation", "event": "input_validation_started"})
    _write_progress({"phase": "input_validation", "event": "p4b_dependency_import_started"})
    _ensure_p4b_loaded()
    _write_progress({"phase": "input_validation", "event": "p4b_dependency_import_complete"})
    protocol, p2c, systems, hashes = _load_inputs()
    _write_progress({"phase": "input_validation", "event": "input_validation_complete"})
    hashes["p5_a_runner"] = _sha256_file(Path(__file__).resolve())
    hashes["p5_a_estimator"] = _sha256_file(Path(estimator.__file__).resolve())
    seed_manifest = _seed_inventory()
    result = _result_base(protocol, hashes, seed_manifest)
    truth, sigma_z_squared, prior_r = _truth_model(p2c, systems)
    global_controls = _control_schedule()
    prehistory = global_controls[:10_000]
    local_controls = global_controls[10_000:10_000 + TRANSITIONS]
    deterministic_h = p4b._deterministic_means(systems)
    deterministic_y = deterministic_h[1:] @ systems["projection"].T
    truth_autocovariance = _output_autocovariances(truth, 64)
    truth_deterministic_state = deterministic_h[:, :STATE_DIMENSION]

    train_process_seeds, train_measurement_seeds, test_process_seeds, test_measurement_seeds = _generate_seed_lists()
    fit_records: list[list[dict[str, Any]]] = []
    selected_models: list[list[dict[str, np.ndarray] | None]] = []
    similarity_maps = np.full(
        (TRAINING_BUNDLES, len(TRAINING_SIZES), STATE_DIMENSION, STATE_DIMENSION),
        np.nan, dtype=np.float64,
    )
    similarity_metadata: list[list[dict[str, Any]]] = []
    observable_records: list[list[dict[str, Any] | None]] = []
    observable_covariance_differences = np.full(
        (TRAINING_BUNDLES, len(TRAINING_SIZES), 65, OUTPUT_DIMENSION, OUTPUT_DIMENSION),
        np.nan, dtype=np.float64,
    )

    for bundle_id in range(TRAINING_BUNDLES):
        process_seeds = train_process_seeds[bundle_id * 32:(bundle_id + 1) * 32]
        measurement_seeds = train_measurement_seeds[bundle_id * 32:(bundle_id + 1) * 32]
        _write_progress({
            "phase": "training_path_generation",
            "event": "training_bundle_started",
            "bundle_id": bundle_id,
            "bundles_total": TRAINING_BUNDLES,
        })
        training_y, _, training_digest = _generate_paths(
            systems, deterministic_h, process_seeds, measurement_seeds,
            sigma_z_squared, include_true_state=False,
            progress_callback=lambda event: _write_progress({
                **event,
                "phase": "training_path_generation",
                "bundle_id": bundle_id,
            }),
        )
        _write_progress({
            "phase": "oracle_training_filter",
            "event": "oracle_training_filter_started",
            "bundle_id": bundle_id,
        })
        oracle_train_means, _, _, _ = _filter_paths(
            truth, training_y, local_controls, prehistory,
            progress_callback=lambda event: _write_progress({
                "phase": "oracle_training_filter",
                "bundle_id": bundle_id,
                **event,
            }),
        )
        bundle_records: list[dict[str, Any]] = []
        bundle_models: list[dict[str, np.ndarray] | None] = []
        bundle_similarity: list[dict[str, Any]] = []
        bundle_observable: list[dict[str, Any] | None] = []
        for size_index, size in enumerate(TRAINING_SIZES):
            _write_progress({
                "phase": "training_fit",
                "event": "training_fit_started",
                "bundle_id": bundle_id,
                "training_size": size,
                "training_size_index": size_index,
            })
            model, fit_record = estimator.fit_model(
                training_y[:size], local_controls, prehistory,
                global_bundle_id=bundle_id,
                lambda_index=LAMBDA_INDEX,
                training_size_index=size_index,
                progress_callback=_write_progress,
            )
            _write_progress({
                "phase": "training_fit",
                "event": "training_fit_complete",
                "bundle_id": bundle_id,
                "training_size": size,
                "fit_succeeded": bool(fit_record.get("fit_succeeded", False)),
                "optimizer_starts": len(fit_record.get("starts", [])),
            })
            fit_record["training_process_seed_start"] = int(process_seeds[0])
            fit_record["training_process_seed_end"] = int(process_seeds[size - 1])
            fit_record["training_measurement_seed_start"] = int(measurement_seeds[0])
            fit_record["training_measurement_seed_end"] = int(measurement_seeds[size - 1])
            fit_record["training_observation_sha256"] = _sha256(
                np.ascontiguousarray(training_y[:size]).view(np.uint8).tobytes()
            )
            bundle_records.append(fit_record)
            bundle_models.append(model)
            if model is None:
                bundle_similarity.append({"valid_nonsingular_map": False,
                                          "failure": "fit not estimable"})
                bundle_observable.append(None)
                continue
            learned_train_means, _, _, learned_deterministic = _filter_paths(
                model, training_y[:size], local_controls, prehistory,
                progress_callback=lambda event: _write_progress({
                    "phase": "learned_training_filter",
                    "bundle_id": bundle_id,
                    "training_size": size,
                    **event,
                }),
            )
            transform, map_record = _fit_similarity(
                learned_train_means,
                learned_deterministic,
                oracle_train_means[:size],
                truth_deterministic_state,
            )
            bundle_similarity.append(map_record)
            if transform is not None:
                similarity_maps[bundle_id, size_index] = transform
                fit_record["representation_map"] = transform.tolist()
            fit_record["representation_alignment"] = map_record
            observable, covariance_difference = _observable_fit(
                model, truth, deterministic_y, prehistory, local_controls,
                truth_autocovariance,
            )
            fit_record["observable_fit"] = observable
            observable_covariance_differences[bundle_id, size_index] = covariance_difference
            bundle_observable.append(observable)
        fit_records.append(bundle_records)
        selected_models.append(bundle_models)
        similarity_metadata.append(bundle_similarity)
        observable_records.append(bundle_observable)
        result.setdefault("training_bundle_observation_sha256", []).append(training_digest)
        _write_progress({
            "phase": "training",
            "event": "training_bundle_complete",
            "bundle_id": bundle_id,
            "bundles_completed": bundle_id + 1,
            "fits_completed": sum(len(records) for records in fit_records),
        })
        del training_y, oracle_train_means

    failures = _summarize_fit_failures(fit_records)
    _write_progress({
        "phase": "fit_validation",
        "event": "all_training_fits_complete",
        "fit_cells": sum(len(records) for records in fit_records),
        "fit_failures": len(failures),
    })
    result["training_fits"] = fit_records
    result["fit_failure_count"] = len(failures)
    result["fit_failures"] = failures
    result["observable_fit_error"] = {
        "by_bundle_and_training_size": observable_records,
        "across_bundle_bias_and_variance": _observable_bundle_summary(
            fit_records, observable_covariance_differences, truth_autocovariance
        ),
        "interpretation": "synthetic observable-law diagnostics; no raw latent-matrix comparison",
    }
    model_shapes = {
        "A": (STATE_DIMENSION, STATE_DIMENSION),
        "B": (STATE_DIMENSION, INPUT_DIMENSION),
        "C": (OUTPUT_DIMENSION, STATE_DIMENSION),
        "D": (OUTPUT_DIMENSION, INPUT_DIMENSION),
        "G": (STATE_DIMENSION + OUTPUT_DIMENSION, STATE_DIMENSION + OUTPUT_DIMENSION),
    }
    model_arrays = {
        key: np.full(
            (TRAINING_BUNDLES, len(TRAINING_SIZES), *shape), np.nan, dtype=np.float64
        )
        for key, shape in model_shapes.items()
    }
    for bundle_id, bundle_models in enumerate(selected_models):
        for size_index, model in enumerate(bundle_models):
            if model is not None:
                for key in model_arrays:
                    model_arrays[key][bundle_id, size_index] = model[key]
    arrays: dict[str, np.ndarray] = {
        "representation_maps": similarity_maps,
        "observable_autocovariance_difference": observable_covariance_differences,
        **{f"fitted_{key}": value for key, value in model_arrays.items()},
    }
    if failures:
        result["status"] = "protocol_failure"
        result["test_paths_generated"] = False
        result["oracle_gate"] = {"status": "not_run_due_fit_failure"}
        result["precision_planning"] = {"status": "not_run_due_fit_failure"}
        result["pilot_go_no_go"] = "NO_GO_PROTOCOL_FAILURE"
        result["primary_claim"] = "not estimable; a primary-cell fit failed under the frozen convergence rule"
        arrays["fit_objectives"] = np.asarray([
            [record.get("selected_training_negative_log_likelihood", np.nan) for record in bundle]
            for bundle in fit_records
        ], dtype=np.float64)
        _write_progress({
            "status": "protocol_failure",
            "phase": "artifact_writing",
            "event": "artifact_writing_started",
        })
        _write_artifacts(result, arrays)
        _write_progress({
            "status": "protocol_failure",
            "phase": "artifact_writing",
            "event": "pilot_artifacts_written",
            "result_path": str(OUTPUT_PATH.relative_to(ROOT)),
            "array_sidecar_path": str(ARRAYS_PATH.relative_to(ROOT)),
        })
        return result

    _write_progress({"phase": "test_path_generation", "event": "held_out_test_generation_started"})
    test_y, test_r, test_digest = _generate_paths(
        systems, deterministic_h, test_process_seeds, test_measurement_seeds,
        sigma_z_squared, include_true_state=True,
        progress_callback=lambda event: _write_progress({
            **event,
            "phase": "test_path_generation",
        }),
    )
    if test_r is None:
        raise RuntimeError("evaluator-only true state was not generated for held-out paths")
    origins = tuple(ORIGINS)
    oracle_means, oracle_cov_sequence, oracle_origin_covariances, oracle_deterministic = _filter_paths(
        truth, test_y, local_controls, prehistory, origins,
        progress_callback=lambda event: _write_progress({
            "phase": "oracle_test_filter",
            **event,
        }),
    )
    oracle_current_covariance, oracle_cross_covariance, oracle_gamma0, oracle_rank = _current_covariances(
        truth, HORIZONS
    )
    oracle_gamma0_inverse, oracle_gamma_rank, _ = estimator._psd_pseudoinverse(oracle_gamma0)
    oracle_full_covariance = _forecast_covariances(
        truth, oracle_origin_covariances, origins, HORIZONS
    )
    forecast_normals = np.empty(
        (TEST_PATHS, len(origins), len(HORIZONS), FORECAST_DRAWS, OUTPUT_DIMENSION),
        dtype=np.float64,
    )
    for path_id in range(TEST_PATHS):
        for origin_index in range(len(origins)):
            for horizon_index in range(len(HORIZONS)):
                forecast_normals[path_id, origin_index, horizon_index] = (
                    _common_forecast_normals(path_id, origin_index, horizon_index)
                )

    score_batches = np.empty(
        (len(CONDITIONS), TRAINING_BUNDLES, TEST_PATHS, len(origins),
         len(HORIZONS), BATCHES), dtype=np.float64,
    )
    coverage50 = np.zeros(
        (len(CONDITIONS), TRAINING_BUNDLES, TEST_PATHS, len(HORIZONS), OUTPUT_DIMENSION),
        dtype=np.float64,
    )
    coverage90 = np.zeros_like(coverage50)
    oracle_scores = np.empty(
        (2, TEST_PATHS, len(origins), len(HORIZONS), BATCHES), dtype=np.float64
    )
    oracle_coverage50 = np.zeros(
        (2, TEST_PATHS, len(HORIZONS), OUTPUT_DIMENSION), dtype=np.float64
    )
    oracle_coverage90 = np.zeros_like(oracle_coverage50)
    oracle_deterministic_output = (
        oracle_deterministic[:-1] @ truth["C"].T + local_controls @ truth["D"].T
    )
    _write_progress({"phase": "oracle_scoring", "event": "oracle_scoring_started"})
    for path_id in range(TEST_PATHS):
        for origin_index, origin in enumerate(origins):
            observed = test_y[path_id, origin - 1]
            oracle_current_means = _forecast_means_current(
                oracle_gamma0_inverse, oracle_cross_covariance,
                oracle_deterministic_output, observed, origin, HORIZONS,
            )
            oracle_history_means = _forecast_means_history(
                truth, oracle_means[path_id, origin], origin, local_controls, HORIZONS
            )
            for horizon_index, horizon in enumerate(HORIZONS):
                target = test_y[path_id, origin + horizon - 1]
                normals = forecast_normals[path_id, origin_index, horizon_index]
                oracle_scores[0, path_id, origin_index, horizon_index] = _energy_score_batches(
                    oracle_current_means[horizon],
                    oracle_current_covariance[horizon_index], target, normals,
                )
                oracle_scores[1, path_id, origin_index, horizon_index] = _energy_score_batches(
                    oracle_history_means[horizon],
                    oracle_full_covariance[origin_index, horizon_index], target, normals,
                )
                for condition, mean_value, covariance_value in (
                    (0, oracle_current_means[horizon], oracle_current_covariance[horizon_index]),
                    (1, oracle_history_means[horizon], oracle_full_covariance[origin_index, horizon_index]),
                ):
                    sd = np.sqrt(np.diag(covariance_value))
                    error = np.abs(target - mean_value)
                    oracle_coverage50[condition, path_id, horizon_index] += (
                        error <= COVERAGE_Z[0.5] * sd
                    )
                    oracle_coverage90[condition, path_id, horizon_index] += (
                        error <= COVERAGE_Z[0.9] * sd
                    )
        if (path_id + 1) % 4 == 0:
            _write_progress({
                "phase": "oracle_scoring",
                "event": "oracle_scoring_progress",
                "paths_completed": path_id + 1,
                "paths_total": TEST_PATHS,
            })
    score_batches[0] = oracle_scores[0][None, ...]
    score_batches[1] = oracle_scores[1][None, ...]
    coverage50[0] = (oracle_coverage50[0] / len(origins))[None, ...]
    coverage50[1] = (oracle_coverage50[1] / len(origins))[None, ...]
    coverage90[0] = (oracle_coverage90[0] / len(origins))[None, ...]
    coverage90[1] = (oracle_coverage90[1] / len(origins))[None, ...]

    current_covariances = np.empty(
        (TRAINING_BUNDLES, len(TRAINING_SIZES), len(HORIZONS), OUTPUT_DIMENSION, OUTPUT_DIMENSION),
        dtype=np.float64,
    )
    full_covariances = np.empty(
        (TRAINING_BUNDLES, len(TRAINING_SIZES), len(origins), len(HORIZONS),
         OUTPUT_DIMENSION, OUTPUT_DIMENSION), dtype=np.float64,
    )
    oracle_state_rmse = np.empty(
        (TRAINING_BUNDLES, len(TRAINING_SIZES), TEST_PATHS, STATE_DIMENSION),
        dtype=np.float64,
    )
    learned_state_rmse = np.full_like(oracle_state_rmse, np.nan)
    bayes_state_sd = np.empty_like(oracle_state_rmse)
    true_scale = np.sqrt(np.diag(prior_r))
    if np.any(true_scale <= 0.0):
        raise RuntimeError("true reduced-state stationary covariance has a nonpositive coordinate scale")
    oracle_covariance_diagonal = np.diagonal(oracle_cov_sequence, axis1=1, axis2=2)
    oracle_bayes_coordinate = np.sqrt(
        np.mean(oracle_covariance_diagonal[1:] / np.diag(prior_r)[None, :], axis=0)
    )
    oracle_covariance_current = oracle_current_covariance.copy()
    oracle_covariance_full = oracle_full_covariance.copy()

    _write_progress({"phase": "learned_scoring", "event": "learned_scoring_started"})
    for bundle_id in range(TRAINING_BUNDLES):
        for size_index, size in enumerate(TRAINING_SIZES):
            model = selected_models[bundle_id][size_index]
            assert model is not None
            learned_means, learned_cov_sequence, learned_origin_covariances, learned_deterministic = _filter_paths(
                model, test_y, local_controls, prehistory, origins,
                progress_callback=lambda event: _write_progress({
                    "phase": "learned_test_filter",
                    "bundle_id": bundle_id,
                    "training_size": size,
                    **event,
                }),
            )
            current_cov, cross_cov, gamma0, gamma_rank = _current_covariances(model, HORIZONS)
            gamma0_inverse, rank, _ = estimator._psd_pseudoinverse(gamma0)
            if rank != OUTPUT_DIMENSION or gamma_rank != OUTPUT_DIMENSION:
                raise RuntimeError("fitted current-only output covariance lost positive-lambda support")
            full_cov = _forecast_covariances(
                model, learned_origin_covariances, origins, HORIZONS
            )
            current_covariances[bundle_id, size_index] = current_cov
            full_covariances[bundle_id, size_index] = full_cov
            current_condition = 2 + size_index
            history_condition = 5 + size_index
            deterministic_output = (
                learned_deterministic[:-1] @ model["C"].T
                + local_controls @ model["D"].T
            )
            for path_id in range(TEST_PATHS):
                for origin_index, origin in enumerate(origins):
                    observed = test_y[path_id, origin - 1]
                    current_means = _forecast_means_current(
                        gamma0_inverse, cross_cov, deterministic_output,
                        observed, origin, HORIZONS,
                    )
                    history_means = _forecast_means_history(
                        model, learned_means[path_id, origin], origin, local_controls, HORIZONS
                    )
                    for horizon_index, horizon in enumerate(HORIZONS):
                        target = test_y[path_id, origin + horizon - 1]
                        normals = forecast_normals[path_id, origin_index, horizon_index]
                        current_score = _energy_score_batches(
                            current_means[horizon], current_cov[horizon_index], target, normals
                        )
                        history_score = _energy_score_batches(
                            history_means[horizon], full_cov[origin_index, horizon_index],
                            target, normals,
                        )
                        score_batches[current_condition, bundle_id, path_id,
                                      origin_index, horizon_index] = current_score
                        score_batches[history_condition, bundle_id, path_id,
                                      origin_index, horizon_index] = history_score
                        for condition, mean_value, covariance_value in (
                            (current_condition, current_means[horizon], current_cov[horizon_index]),
                            (history_condition, history_means[horizon], full_cov[origin_index, horizon_index]),
                        ):
                            sd = np.sqrt(np.diag(covariance_value))
                            error = np.abs(target - mean_value)
                            coverage50[condition, bundle_id, path_id, horizon_index] += (
                                error <= COVERAGE_Z[0.5] * sd
                            )
                            coverage90[condition, bundle_id, path_id, horizon_index] += (
                                error <= COVERAGE_Z[0.9] * sd
                            )
                oracle_error = oracle_means[path_id, 1:] - test_r[path_id, 1:]
                oracle_state_rmse[bundle_id, size_index, path_id] = np.sqrt(
                    np.mean((oracle_error / true_scale[None, :]) ** 2, axis=0)
                )
                bayes_state_sd[bundle_id, size_index, path_id] = oracle_bayes_coordinate
                if (path_id + 1) % 4 == 0:
                    _write_progress({
                        "phase": "learned_scoring",
                        "event": "learned_scoring_progress",
                        "bundle_id": bundle_id,
                        "training_size": size,
                        "paths_completed": path_id + 1,
                        "paths_total": TEST_PATHS,
                    })
            coverage50[current_condition, bundle_id] /= len(origins)
            coverage50[history_condition, bundle_id] /= len(origins)
            coverage90[current_condition, bundle_id] /= len(origins)
            coverage90[history_condition, bundle_id] /= len(origins)
            transform = similarity_maps[bundle_id, size_index]
            if np.all(np.isfinite(transform)):
                for path_id in range(TEST_PATHS):
                    learned_centered = learned_means[path_id, 1:] \
                        - learned_deterministic[None, 1:]
                    mapped = truth_deterministic_state[None, 1:] \
                        + learned_centered @ transform.T
                    learned_error = mapped - test_r[path_id, 1:]
                    learned_state_rmse[bundle_id, size_index, path_id] = np.sqrt(
                        np.mean((learned_error / true_scale[None, :]) ** 2, axis=0)
                    )
            del learned_means, learned_cov_sequence
            _write_progress({
                "phase": "learned_scoring",
                "event": "learned_model_cell_complete",
                "bundle_id": bundle_id,
                "training_size": size,
            })

    metric_summaries, bootstrap_arrays, oracle_gate = _bootstrap_metrics(
        score_batches, progress_callback=_write_progress
    )
    primary_metric_names = {
        "delta_history_oracle/h1": "delta_history_oracle",
        "delta_history_learned_N32/h1": "delta_history_learned_N32",
        "gap_reduction_4_to_32/h1": "gap_reduction_4_to_32",
    }
    pilot_primary_gate = {
        "interval_rule": "all three two-sided 95% crossed-cluster interval lower bounds must exceed zero",
        "metrics": {},
    }
    for metric_key, label in primary_metric_names.items():
        summary = metric_summaries[metric_key]
        interval = summary["two_sided_95_crossed_bootstrap_interval"]
        pilot_primary_gate["metrics"][label] = {
            "mean": summary["mean"],
            "two_sided_95_crossed_bootstrap_interval": interval,
            "lower_bound_positive": bool(interval[0] > 0.0),
        }
    pilot_primary_gate["joint_pass"] = all(
        item["lower_bound_positive"] for item in pilot_primary_gate["metrics"].values()
    )
    score_summary, coverage_summary = _score_summary(score_batches, coverage50, coverage90)
    crossed_batch_outcomes = np.stack((
        (score_batches[4, :, :, :, 0, :] - score_batches[7, :, :, :, 0, :]).mean(axis=2),
        (score_batches[5, :, :, :, 0, :] - score_batches[7, :, :, :, 0, :]).mean(axis=2),
    ), axis=-1)
    precision = {"status": "skipped_oracle_gate_failed"}
    if oracle_gate["lower_95_percentile_bound"] > 0.0:
        _write_progress({"phase": "precision_planning", "event": "precision_planning_started"})
        precision = _precision_planning(
            crossed_batch_outcomes, oracle_gate["lower_95_percentile_bound"],
            progress_callback=_write_progress,
        )
    else:
        _write_progress({
            "phase": "precision_planning",
            "event": "precision_planning_skipped_oracle_gate_failed",
        })
    result["seed_manifest"]["precision_planning_seed_values_used"] = (
        precision.get("status") == "completed"
    )
    result["seed_manifest"]["precision_planning_seed_value_count_used"] = (
        PLANNING_REPLICATES if precision.get("status") == "completed" else 0
    )
    no_go = (
        oracle_gate["lower_95_percentile_bound"] <= 0.0
        or precision.get("status") != "completed"
        or not precision.get("meets_precision_rule", False)
    )
    result["status"] = "complete"
    result["test_paths_generated"] = True
    result["test_observation_sha256"] = test_digest
    result["reference_variance_sigma_Z_squared"] = sigma_z_squared
    result["oracle_gate"] = {
        "lambda": LAMBDA,
        "horizon": 1,
        "paired_contrast": "ES(oracle_current)-ES(oracle_full_history)",
        **oracle_gate,
        "passed": bool(oracle_gate["lower_95_percentile_bound"] > 0.0),
    }
    result["energy_score_summary"] = score_summary
    result["paired_contrast_summary"] = metric_summaries
    result["forecast_marginal_coverage"] = coverage_summary
    result["forecast_covariance_support"] = {
        "oracle_stationary_output_support_rank": oracle_rank,
        "oracle_current_output_covariance_support_rank": oracle_gamma_rank,
        "positive_lambda_expected_rank": OUTPUT_DIMENSION,
        "no_covariance_jitter": True,
    }
    result["representation_alignment"] = {
        "by_bundle_and_training_size": similarity_metadata,
        "physical_state_metrics": _state_diagnostic_summary(
            learned_state_rmse, oracle_state_rmse, bayes_state_sd
        ),
    }
    result["precision_planning"] = precision
    result["pilot_primary_gate"] = pilot_primary_gate
    result["pilot_go_no_go"] = (
        "NO_GO_ORACLE_OR_PRECISION_RULE_NOT_MET" if no_go
        else "ORACLE_AND_PRECISION_GATES_PASS_RECOMMENDED_R_T_REQUIRES_SEPARATE_CONFIRMATORY_AUTHORIZATION"
    )
    result["primary_claim"] = (
        "pilot-only joint primary interval result is reported; no confirmatory inference, and pilot data are excluded from confirmation"
    )
    result["confirmatory"]["training_fits_run"] = 0
    result["confirmatory"]["status"] = "not_run"
    arrays.update({
        "held_out_test_observations": test_y,
        "energy_score_batches": score_batches,
        "forecast_current_covariance": current_covariances,
        "forecast_full_history_covariance": full_covariances,
        "oracle_current_covariance": oracle_covariance_current,
        "oracle_full_history_covariance": oracle_covariance_full,
        "marginal_coverage50_by_path": coverage50,
        "marginal_coverage90_by_path": coverage90,
        "learned_mapped_state_rmse_by_coordinate": learned_state_rmse,
        "oracle_state_rmse_by_coordinate": oracle_state_rmse,
        "oracle_bayes_state_sd_by_coordinate": bayes_state_sd,
    })
    arrays.update({
        f"paired_metric_bootstrap_{key.replace('/', '_')}": values
        for key, values in bootstrap_arrays.items()
    })
    _write_progress({
        "phase": "artifact_writing",
        "event": "artifact_writing_started",
    })
    _write_artifacts(result, arrays)
    _write_progress({
        "status": "complete",
        "phase": "artifact_writing",
        "event": "pilot_complete",
        "result_path": str(OUTPUT_PATH.relative_to(ROOT)),
        "array_sidecar_path": str(ARRAYS_PATH.relative_to(ROOT)),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authorized-pilot", action="store_true",
        help="required acknowledgment of the explicit user authorization for this pilot only",
    )
    args = parser.parse_args()
    if not args.authorized_pilot:
        parser.error("--authorized-pilot is required; no confirmatory mode exists")
    try:
        result = run_pilot()
    except KeyboardInterrupt:
        _write_progress({
            **_RUN_PROGRESS_STATE,
            "status": "interrupted",
            "event": "pilot_interrupted",
        })
        raise
    except Exception as error:
        _write_progress({
            **_RUN_PROGRESS_STATE,
            "status": "failed",
            "event": "pilot_failed",
            "error_type": type(error).__name__,
            "error": str(error),
        })
        raise
    print(json.dumps({
        "status": result["status"],
        "pilot_go_no_go": result.get("pilot_go_no_go"),
        "oracle_gate": result.get("oracle_gate"),
        "pilot_primary_gate": result.get("pilot_primary_gate"),
        "precision_planning": result.get("precision_planning", {}).get("status"),
        "confirmatory_execution_authorized": result["authorization"]["confirmatory_execution_authorized"],
        "result": result.get("artifacts", {}).get("result_json"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()

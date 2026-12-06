#!/usr/bin/env python3
"""N4SID-only controlled Kalman observer for the P5-A-v2 protocol.

This module deliberately has no optimizer.  It reuses only the frozen
training-only N4SID initialization routine, converts its joint residual factor
into ``Q, N, R``, and applies the exact correlated-noise Kalman recursion used
for the observable forecast target.  It is a separate v2 implementation
namespace; the frozen P5-A MLE estimator and runner are unchanged.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
from scipy.linalg import cho_solve, solve_discrete_lyapunov

try:  # Works both as ``tools.p5_a_v2_observer`` and as a script-side import.
    from . import p5_a_estimator as frozen_estimator
except ImportError:  # pragma: no cover - used when tools/ is sys.path[0].
    import p5_a_estimator as frozen_estimator


STATE_DIMENSION = 21
OUTPUT_DIMENSION = 14
INPUT_DIMENSION = 2
N4SID_BLOCK_ROWS = 42
N4SID_TRANSITION_RADIUS = 0.8
STABILITY_MARGIN = 1e-6
MODEL_KEYS = ("A", "B", "C", "D", "Q", "N", "R")

ProgressCallback = Callable[[dict[str, Any]], None]


def _sym(matrix: np.ndarray) -> np.ndarray:
    return (np.asarray(matrix, dtype=np.float64) + np.asarray(matrix, dtype=np.float64).T) * 0.5


def _psd_pseudoinverse(matrix: np.ndarray) -> tuple[np.ndarray, int, float]:
    symmetric = _sym(matrix)
    values, vectors = np.linalg.eigh(symmetric)
    maximum = max(float(values[-1]), 0.0)
    tolerance = np.finfo(np.float64).eps * max(matrix.shape) * maximum
    support = values > tolerance
    inverse = (vectors[:, support] / values[support]) @ vectors[:, support].T
    return _sym(inverse), int(np.count_nonzero(support)), float(tolerance)


def _spectral_radius(transition: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(transition))))


def _factor_to_covariances(
    factor: np.ndarray, state_dimension: int, output_dimension: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expected = state_dimension + output_dimension
    factor = np.asarray(factor, dtype=np.float64)
    if factor.shape != (expected, expected):
        raise ValueError("N4SID joint residual factor has an unexpected shape")
    joint = _sym(factor @ factor.T)
    q = _sym(joint[:state_dimension, :state_dimension])
    cross = joint[:state_dimension, state_dimension:]
    r = _sym(joint[state_dimension:, state_dimension:])
    return joint, q, cross, r


def _model_from_initialization(
    initialization: dict[str, np.ndarray | float | int],
) -> dict[str, np.ndarray]:
    matrices = {
        key: np.asarray(initialization[key], dtype=np.float64).copy()
        for key in ("A", "B", "C", "D", "G")
    }
    state_dimension = matrices["A"].shape[0]
    output_dimension = matrices["C"].shape[0]
    joint, q, cross, r = _factor_to_covariances(
        matrices.pop("G"), state_dimension, output_dimension,
    )
    return {
        **matrices,
        "Q": q,
        "N": cross,
        "R": r,
        "Omega": joint,
    }


def _require_finite_model(model: dict[str, np.ndarray]) -> None:
    missing = [key for key in MODEL_KEYS if key not in model]
    if missing:
        raise ValueError(f"observer model is missing matrices: {missing}")
    if not all(np.all(np.isfinite(np.asarray(model[key]))) for key in MODEL_KEYS):
        raise FloatingPointError("N4SID observer contains a non-finite matrix")


def validate_observer(
    model: dict[str, np.ndarray],
    *,
    output_dimension: int = OUTPUT_DIMENSION,
    stability_margin: float = STABILITY_MARGIN,
    require_full_output_support: bool = True,
) -> dict[str, Any]:
    """Validate the N4SID candidate without repairing or regularizing it."""
    _require_finite_model(model)
    a, b, c, d, q, n, r = (
        model[key] for key in ("A", "B", "C", "D", "Q", "N", "R")
    )
    if a.ndim != 2:
        raise ValueError("observer A must be a matrix")
    state_dimension = a.shape[0]
    if a.shape != (state_dimension, state_dimension):
        raise ValueError("observer A must be square")
    if b.ndim != 2 or b.shape[0] != state_dimension:
        raise ValueError("observer B has an unexpected shape")
    input_dimension = b.shape[1]
    if c.shape != (output_dimension, state_dimension):
        raise ValueError("observer C has an unexpected shape")
    if d.shape != (output_dimension, input_dimension):
        raise ValueError("observer D has an unexpected shape")
    if q.shape != (state_dimension, state_dimension):
        raise ValueError("observer Q has an unexpected shape")
    if n.shape != (state_dimension, output_dimension):
        raise ValueError("observer N has an unexpected shape")
    if r.shape != (output_dimension, output_dimension):
        raise ValueError("observer R has an unexpected shape")

    radius = _spectral_radius(a)
    if not math.isfinite(radius) or radius >= 1.0 - stability_margin:
        raise ValueError("N4SID observer transition is not strictly stable")

    omega = _sym(np.block([[q, n], [n.T, r]]))
    omega_eigenvalues = np.linalg.eigvalsh(omega)
    omega_scale = max(float(np.max(np.abs(omega_eigenvalues))), 1.0)
    omega_psd_tolerance = 1e-12 * omega_scale
    if float(omega_eigenvalues[0]) < -omega_psd_tolerance:
        raise ValueError("N4SID joint residual covariance is not PSD")

    stationary = _sym(solve_discrete_lyapunov(a, q))
    if not np.all(np.isfinite(stationary)):
        raise FloatingPointError("N4SID stationary covariance is non-finite")
    stationary_eigenvalues = np.linalg.eigvalsh(stationary)
    stationary_scale = max(float(np.max(np.abs(stationary_eigenvalues))), 1.0)
    if float(stationary_eigenvalues[0]) < -1e-10 * stationary_scale:
        raise ValueError("N4SID stationary covariance is not PSD")

    innovation_covariance = _sym(c @ stationary @ c.T + r)
    innovation_eigenvalues = np.linalg.eigvalsh(innovation_covariance)
    innovation_scale = max(float(np.max(np.abs(innovation_eigenvalues))), 0.0)
    rank_tolerance = np.finfo(np.float64).eps * output_dimension * innovation_scale
    innovation_rank = int(np.count_nonzero(innovation_eigenvalues > rank_tolerance))
    if require_full_output_support and innovation_rank != output_dimension:
        raise ValueError("N4SID stationary output innovation lacks rank-14 support")
    # This is an actual factorization check.  No diagonal jitter is permitted.
    np.linalg.cholesky(innovation_covariance)
    return {
        "state_dimension": int(state_dimension),
        "output_dimension": int(output_dimension),
        "spectral_radius": radius,
        "joint_noise_minimum_eigenvalue": float(omega_eigenvalues[0]),
        "joint_noise_psd_tolerance": omega_psd_tolerance,
        "stationary_minimum_eigenvalue": float(stationary_eigenvalues[0]),
        "innovation_minimum_eigenvalue": float(innovation_eigenvalues[0]),
        "innovation_support_rank": innovation_rank,
        "innovation_rank_tolerance": float(rank_tolerance),
        "stability_margin": stability_margin,
        "covariance_jitter_added": False,
    }


def fit_n4sid_observer(
    observations: np.ndarray,
    controls: np.ndarray,
    *,
    state_order: int = STATE_DIMENSION,
    block_rows: int = N4SID_BLOCK_ROWS,
    chunk_columns: int = 128,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Fit one deterministic N4SID observer from training ``Y`` and ``u`` only.

    The only estimator operation is the frozen training-only N4SID routine.
    There are no perturbations, likelihood evaluations, optimizer iterations,
    validation-set choices, or MLE fallback paths.
    """
    started = time.perf_counter()
    if progress_callback is not None:
        progress_callback({
            "event": "n4sid_observer_started",
            "state_order": int(state_order),
            "block_rows": int(block_rows),
        })
    try:
        initialization = frozen_estimator.n4sid_initialization(
            observations,
            controls,
            state_order=state_order,
            block_rows=block_rows,
            chunk_columns=chunk_columns,
            progress_callback=progress_callback,
        )
        model = _model_from_initialization(initialization)
        validation = validate_observer(
            model, output_dimension=model["C"].shape[0],
        )
    except (FloatingPointError, np.linalg.LinAlgError, RuntimeError, ValueError) as error:
        metadata = {
            key: value for key, value in locals().get("initialization", {}).items()
            if key not in {"A", "B", "C", "D", "G"}
        }
        record = {
            "estimator": "N4SID_only",
            "fit_succeeded": False,
            "failure": f"{type(error).__name__}: {error}",
            "n4sid_metadata": metadata,
            "elapsed_seconds": float(time.perf_counter() - started),
        }
        if progress_callback is not None:
            progress_callback({"event": "n4sid_observer_failed", **record})
        return None, record

    record = {
        "estimator": "N4SID_only",
        "fit_succeeded": True,
        "failure": None,
        "n4sid_metadata": {
            key: value for key, value in initialization.items()
            if key not in {"A", "B", "C", "D", "G"}
        },
        "observer_validation": validation,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    if progress_callback is not None:
        progress_callback({"event": "n4sid_observer_complete", **record})
    return model, record


def controlled_mean_path(
    model: dict[str, np.ndarray],
    prehistory_controls: np.ndarray,
    controls: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the initial state and all local state-boundary means."""
    a, b = model["A"], model["B"]
    prehistory_controls = np.asarray(prehistory_controls, dtype=np.float64)
    state = np.zeros(a.shape[0], dtype=np.float64)
    for value in prehistory_controls:
        state = a @ state + b @ value
    if controls is None:
        return state, state[None, :].copy()
    controls = np.asarray(controls, dtype=np.float64)
    state_path = np.empty((controls.shape[0] + 1, a.shape[0]), dtype=np.float64)
    initial_state = state.copy()
    state_path[0] = state
    for index, value in enumerate(controls):
        state = a @ state + b @ value
        state_path[index + 1] = state
    return initial_state, state_path


def stationary_covariance(model: dict[str, np.ndarray]) -> np.ndarray:
    return _sym(solve_discrete_lyapunov(model["A"], model["Q"]))


def filter_paths(
    model: dict[str, np.ndarray],
    observations: np.ndarray,
    controls: np.ndarray,
    prehistory_controls: np.ndarray,
    origins: tuple[int, ...] = (),
    progress_callback: ProgressCallback | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], np.ndarray]:
    """Run the exact finite-history filter with correlated process/output noise."""
    _require_finite_model(model)
    y = np.asarray(observations, dtype=np.float64)
    u = np.asarray(controls, dtype=np.float64)
    if y.ndim != 3 or u.ndim != 2 or y.shape[1] != u.shape[0]:
        raise ValueError("observer inputs must have shapes (paths,time,output) and (time,input)")
    a, b, c, d, q, n, r = (model[key] for key in ("A", "B", "C", "D", "Q", "N", "R"))
    n_paths, time_count, output_dimension = y.shape
    state_dimension = a.shape[0]
    if (b.shape[1], c.shape[0], d.shape[1]) != (u.shape[1], output_dimension, u.shape[1]):
        raise ValueError("observer dimensions do not match observations and controls")
    p = stationary_covariance(model)
    initial_mean, _ = controlled_mean_path(model, prehistory_controls)
    means = np.empty((n_paths, time_count + 1, state_dimension), dtype=np.float64)
    covariances = np.empty((time_count + 1, state_dimension, state_dimension), dtype=np.float64)
    means[:, 0] = initial_mean
    covariances[0] = p
    origin_set = set(int(origin) for origin in origins)
    origin_covariances: dict[int, np.ndarray] = {}
    identity = np.eye(output_dimension, dtype=np.float64)
    last_progress_time = time.perf_counter()
    if progress_callback is not None:
        progress_callback({
            "event": "observer_filter_started",
            "paths": int(n_paths),
            "transitions": int(time_count),
        })
    for index in range(time_count):
        current_p = covariances[index]
        innovation_covariance = _sym(c @ current_p @ c.T + r)
        chol = np.linalg.cholesky(innovation_covariance)
        inverse = cho_solve((chol, True), identity, check_finite=False)
        cross = a @ current_p @ c.T + n
        gain = cross @ inverse
        innovation = y[:, index] - means[:, index] @ c.T - u[index] @ d.T
        means[:, index + 1] = (
            means[:, index] @ a.T + u[index] @ b.T + innovation @ gain.T
        )
        covariances[index + 1] = _sym(
            a @ current_p @ a.T + q - gain @ innovation_covariance @ gain.T
        )
        if index + 1 in origin_set:
            origin_covariances[index + 1] = covariances[index + 1].copy()
        if progress_callback is not None and (index + 1) % 256 == 0:
            now = time.perf_counter()
            if now - last_progress_time >= 60.0:
                progress_callback({
                    "event": "observer_filter_progress",
                    "time_index": int(index + 1),
                    "time_count": int(time_count),
                    "paths": int(n_paths),
                })
                last_progress_time = now
    if set(origin_covariances) != origin_set:
        raise RuntimeError("observer filter missed a requested forecast origin")
    _, deterministic_states = controlled_mean_path(model, prehistory_controls, u)
    if progress_callback is not None:
        progress_callback({
            "event": "observer_filter_complete",
            "paths": int(n_paths),
            "transitions": int(time_count),
        })
    return means, covariances, origin_covariances, deterministic_states


def deterministic_output_path(
    model: dict[str, np.ndarray],
    prehistory_controls: np.ndarray,
    controls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return state means at local boundaries and aligned output means."""
    _, state_path = controlled_mean_path(model, prehistory_controls, controls)
    output = (
        state_path[:-1] @ model["C"].T
        + np.asarray(controls, dtype=np.float64) @ model["D"].T
    )
    return state_path, output


def stationary_output_conditionals(
    model: dict[str, np.ndarray],
    horizons: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return current-only covariance, output cross-covariance, and support data."""
    a, c, n, r = (model[key] for key in ("A", "C", "N", "R"))
    stationary = stationary_covariance(model)
    gamma0 = _sym(c @ stationary @ c.T + r)
    gamma0_inverse, rank, _ = _psd_pseudoinverse(gamma0)
    if rank != c.shape[0]:
        raise ValueError("N4SID current-only output covariance lacks full support")
    covariances = np.empty((len(horizons), c.shape[0], c.shape[0]), dtype=np.float64)
    cross_covariances = np.empty_like(covariances)
    for horizon_index, horizon in enumerate(horizons):
        if horizon < 1:
            raise ValueError("forecast horizons must be positive")
        power = np.linalg.matrix_power(a, horizon - 1)
        cross = c @ (a @ power @ stationary @ c.T + power @ n)
        cross_covariances[horizon_index] = cross
        covariances[horizon_index] = _sym(gamma0 - cross @ gamma0_inverse @ cross.T)
        np.linalg.cholesky(covariances[horizon_index])
    return covariances, cross_covariances, gamma0, gamma0_inverse, rank


def forecast_covariances(
    model: dict[str, np.ndarray],
    origin_covariances: dict[int, np.ndarray],
    origins: tuple[int, ...],
    horizons: tuple[int, ...],
) -> np.ndarray:
    a, c, q, r = (model[key] for key in ("A", "C", "Q", "R"))
    result = np.empty(
        (len(origins), len(horizons), c.shape[0], c.shape[0]), dtype=np.float64,
    )
    horizon_set = set(horizons)
    for origin_index, origin in enumerate(origins):
        if origin not in origin_covariances:
            raise ValueError("missing posterior covariance for forecast origin")
        state_covariance = origin_covariances[origin].copy()
        for step in range(1, max(horizons) + 1):
            output_covariance = _sym(c @ state_covariance @ c.T + r)
            if step in horizon_set:
                result[origin_index, horizons.index(step)] = output_covariance
                np.linalg.cholesky(output_covariance)
            state_covariance = _sym(a @ state_covariance @ a.T + q)
    return result


def forecast_means_history(
    model: dict[str, np.ndarray],
    posterior_mean: np.ndarray,
    origin: int,
    controls: np.ndarray,
    horizons: tuple[int, ...],
) -> dict[int, np.ndarray]:
    a, b, c, d = (model[key] for key in ("A", "B", "C", "D"))
    state = np.asarray(posterior_mean, dtype=np.float64).copy()
    result: dict[int, np.ndarray] = {}
    wanted = set(horizons)
    for step in range(1, max(horizons) + 1):
        transition_index = origin + step - 1
        output_mean = c @ state + d @ controls[transition_index]
        if step in wanted:
            result[step] = output_mean
        state = a @ state + b @ controls[transition_index]
    return result


def forecast_means_current(
    gamma0_inverse: np.ndarray,
    cross_covariances: np.ndarray,
    deterministic_output_means: np.ndarray,
    observation_at_origin: np.ndarray,
    origin: int,
    horizons: tuple[int, ...],
) -> dict[int, np.ndarray]:
    residual = np.asarray(observation_at_origin) - deterministic_output_means[origin - 1]
    return {
        horizon: deterministic_output_means[origin + horizon - 1]
        + cross_covariances[horizon_index] @ gamma0_inverse @ residual
        for horizon_index, horizon in enumerate(horizons)
    }


__all__ = [
    "INPUT_DIMENSION",
    "N4SID_BLOCK_ROWS",
    "N4SID_TRANSITION_RADIUS",
    "OUTPUT_DIMENSION",
    "STATE_DIMENSION",
    "controlled_mean_path",
    "deterministic_output_path",
    "filter_paths",
    "fit_n4sid_observer",
    "forecast_covariances",
    "forecast_means_current",
    "forecast_means_history",
    "stationary_covariance",
    "stationary_output_conditionals",
    "validate_observer",
]

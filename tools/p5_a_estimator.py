#!/usr/bin/env python3
"""Training-only N4SID initialization and exact correlated-noise Kalman MLE."""
from __future__ import annotations

import math
import multiprocessing
import os
import queue
import time
from typing import Any, Callable

import numpy as np
from scipy.linalg import cho_solve, solve_discrete_lyapunov


def _sym(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * 0.5


def _psd_pseudoinverse(matrix: np.ndarray) -> tuple[np.ndarray, int, float]:
    values, vectors = np.linalg.eigh(_sym(matrix))
    maximum = max(float(values[-1]), 0.0)
    tolerance = np.finfo(np.float64).eps * max(matrix.shape) * maximum
    support = values > tolerance
    inverse = (vectors[:, support] / values[support]) @ vectors[:, support].T
    return _sym(inverse), int(np.count_nonzero(support)), float(tolerance)


def _hankel_chunk(
    y_windows: np.ndarray,
    u_windows: np.ndarray,
    starts: np.ndarray,
    block_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    future_y = y_windows[starts].transpose(2, 1, 0).reshape(-1, starts.size)
    past_y = y_windows[starts - block_rows].transpose(2, 1, 0).reshape(-1, starts.size)
    future_u = u_windows[starts].transpose(2, 1, 0).reshape(-1, starts.size)
    past_u = u_windows[starts - block_rows].transpose(2, 1, 0).reshape(-1, starts.size)
    return future_y, future_u, np.concatenate((past_u, past_y), axis=0)


def n4sid_initialization(
    observations: np.ndarray,
    controls: np.ndarray,
    *,
    state_order: int = 21,
    block_rows: int = 42,
    chunk_columns: int = 128,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, np.ndarray | float | int]:
    """Deterministic N4SID with future-input projection and known controls."""
    y = np.asarray(observations, dtype=np.float64)
    u = np.asarray(controls, dtype=np.float64)
    if y.ndim != 3 or u.ndim != 2 or y.shape[1] != u.shape[0]:
        raise ValueError("N4SID inputs must have shapes (paths,time,output) and (time,input)")
    paths, time_count, output_dimension = y.shape
    input_dimension = u.shape[1]
    if time_count <= 2 * block_rows or state_order <= 0:
        raise ValueError("N4SID training sequence is too short for the frozen block rows")
    first_starts = np.arange(block_rows, time_count - block_rows + 1, dtype=np.int64)
    last_progress_time = time.perf_counter()
    chunks_per_path = (first_starts.size + chunk_columns - 1) // chunk_columns

    def report_progress(
        subphase: str, path_index: int | None = None, chunk_index: int | None = None,
        *, force: bool = False,
    ) -> None:
        nonlocal last_progress_time
        now = time.perf_counter()
        if progress_callback is None or (not force and now - last_progress_time < 60.0):
            return
        progress_callback({
            "event": "n4sid_progress",
            "subphase": subphase,
            "path_index": path_index,
            "paths": paths,
            "chunk_index": chunk_index,
            "chunks_per_path": chunks_per_path,
        })
        last_progress_time = now
    report_progress("future_input_projection", 0, 0, force=True)

    u_windows = np.lib.stride_tricks.sliding_window_view(u, block_rows, axis=0)
    yf_input = np.zeros((output_dimension * block_rows, input_dimension * block_rows))
    uf_gram = np.zeros((input_dimension * block_rows, input_dimension * block_rows))
    for path_index in range(paths):
        y_path = y[path_index]
        y_path_windows = np.lib.stride_tricks.sliding_window_view(
            y_path, block_rows, axis=0
        )
        for offset in range(0, first_starts.size, chunk_columns):
            starts = first_starts[offset:offset + chunk_columns]
            future_y, future_u, _ = _hankel_chunk(
                y_path_windows, u_windows, starts, block_rows
            )
            yf_input += future_y @ future_u.T
            uf_gram += future_u @ future_u.T
            report_progress("future_input_projection", path_index, offset // chunk_columns + 1)
    report_progress("past_projection", 0, 0, force=True)
    uf_inverse, uf_rank, _ = _psd_pseudoinverse(uf_gram)
    future_input_regression = yf_input @ uf_inverse

    past_dimension = (output_dimension + input_dimension) * block_rows
    past_gram = np.zeros((past_dimension, past_dimension))
    projected_cross = np.zeros((output_dimension * block_rows, past_dimension))
    for path_index in range(paths):
        y_path_windows = np.lib.stride_tricks.sliding_window_view(
            y[path_index], block_rows, axis=0
        )
        for offset in range(0, first_starts.size, chunk_columns):
            starts = first_starts[offset:offset + chunk_columns]
            future_y, future_u, past = _hankel_chunk(
                y_path_windows, u_windows, starts, block_rows
            )
            future_residual = future_y - future_input_regression @ future_u
            projected_cross += future_residual @ past.T
            past_gram += past @ past.T
            report_progress("past_projection", path_index, offset // chunk_columns + 1)
    report_progress("state_reconstruction", 0, 0, force=True)
    _, past_rank, _ = _psd_pseudoinverse(past_gram)
    gram_values, gram_vectors = np.linalg.eigh(_sym(past_gram))
    gram_tolerance = np.finfo(np.float64).eps * past_dimension * max(
        float(gram_values[-1]), 0.0
    )
    gram_support = gram_values > gram_tolerance
    gram_inverse_sqrt = (
        gram_vectors[:, gram_support] / np.sqrt(gram_values[gram_support])
    ) @ gram_vectors[:, gram_support].T
    projected = projected_cross @ gram_inverse_sqrt
    _, singular_values, right = np.linalg.svd(projected, full_matrices=False)
    if singular_values.size < state_order or singular_values[state_order - 1] <= 0.0:
        raise RuntimeError("training-only N4SID projection does not support order 21")
    state_transform = (
        np.sqrt(singular_values[:state_order])[:, None]
        * right[:state_order]
    ) @ gram_inverse_sqrt
    states = np.zeros((paths, time_count, state_order), dtype=np.float64)
    for path_index in range(paths):
        y_path_windows = np.lib.stride_tricks.sliding_window_view(
            y[path_index], block_rows, axis=0
        )
        for offset in range(0, first_starts.size, chunk_columns):
            starts = first_starts[offset:offset + chunk_columns]
            _, _, past = _hankel_chunk(y_path_windows, u_windows, starts, block_rows)
            states[path_index, starts] = (state_transform @ past).T
            report_progress("state_reconstruction", path_index, offset // chunk_columns + 1)

    output_indices = first_starts
    output_state = states[:, output_indices].reshape(-1, state_order)
    output_controls = np.broadcast_to(
        u[output_indices], (paths, output_indices.size, input_dimension)
    ).reshape(-1, input_dimension)
    output_design = np.concatenate((output_state, output_controls), axis=1)
    output_target = y[:, output_indices].reshape(-1, output_dimension)
    output_gram = output_design.T @ output_design
    output_cross = output_target.T @ output_design
    output_inverse, output_rank, _ = _psd_pseudoinverse(output_gram)
    output_coefficients = output_cross @ output_inverse

    transition_indices = np.arange(block_rows, time_count - block_rows, dtype=np.int64)
    state_now = states[:, transition_indices].reshape(-1, state_order)
    state_next = states[:, transition_indices + 1].reshape(-1, state_order)
    transition_controls = np.broadcast_to(
        u[transition_indices], (paths, transition_indices.size, input_dimension)
    ).reshape(-1, input_dimension)
    transition_design = np.concatenate((state_now, transition_controls), axis=1)
    transition_inverse, transition_rank, _ = _psd_pseudoinverse(
        transition_design.T @ transition_design
    )
    transition_coefficients = state_next.T @ transition_design @ transition_inverse

    transition = transition_coefficients[:, :state_order]
    control = transition_coefficients[:, state_order:]
    output = output_coefficients[:, :state_order]
    direct = output_coefficients[:, state_order:]
    radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
    if not math.isfinite(radius):
        raise RuntimeError("N4SID transition has a non-finite spectral radius")
    if radius > 0.8:
        transition = transition * (0.8 / radius)

    state_residual = state_next - state_now @ transition.T - transition_controls @ control.T
    output_residual = y[:, transition_indices].reshape(-1, output_dimension) - (
        state_now @ output.T + transition_controls @ direct.T
    )
    joint_residual = np.concatenate((state_residual, output_residual), axis=1)
    joint_residual -= joint_residual.mean(axis=0, keepdims=True)
    joint_covariance = _sym(joint_residual.T @ joint_residual / joint_residual.shape[0])
    covariance_values, covariance_vectors = np.linalg.eigh(joint_covariance)
    covariance_maximum = max(float(covariance_values[-1]), 0.0)
    covariance_tolerance = np.finfo(np.float64).eps * joint_covariance.shape[0] * covariance_maximum
    if float(covariance_values[0]) < -max(1e-12 * covariance_maximum, 1e-14):
        raise RuntimeError("training-only joint residual covariance is not PSD")
    covariance_factor = covariance_vectors * np.sqrt(np.maximum(covariance_values, 0.0))
    return {
        "A": transition,
        "B": control,
        "C": output,
        "D": direct,
        "G": covariance_factor,
        "n4sid_future_input_rank": uf_rank,
        "n4sid_past_regressor_rank": past_rank,
        "n4sid_output_design_rank": output_rank,
        "n4sid_transition_design_rank": transition_rank,
        "n4sid_order": state_order,
        "n4sid_block_rows": block_rows,
        "n4sid_singular_values": singular_values[:state_order].tolist(),
        "residual_covariance_rank": int(np.count_nonzero(covariance_values > covariance_tolerance)),
    }


def _controlled_mean_and_path(
    transition: np.ndarray, control: np.ndarray, inputs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    state_dimension = transition.shape[0]
    state = np.zeros(state_dimension, dtype=np.float64)
    before = np.empty((inputs.shape[0], state_dimension), dtype=np.float64)
    for index, value in enumerate(inputs):
        before[index] = state
        state = transition @ state + control @ value
    return state, before


def _filter_nll_gradient(
    transition: np.ndarray,
    control: np.ndarray,
    output: np.ndarray,
    direct: np.ndarray,
    factor: np.ndarray,
    observations: np.ndarray,
    inputs: np.ndarray,
    prehistory_inputs: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """Exact batch innovation NLL and reverse-mode gradient; no covariance jitter."""
    transition = np.asarray(transition, dtype=np.float64)
    control = np.asarray(control, dtype=np.float64)
    output = np.asarray(output, dtype=np.float64)
    direct = np.asarray(direct, dtype=np.float64)
    factor = np.asarray(factor, dtype=np.float64)
    y = np.asarray(observations, dtype=np.float64)
    u = np.asarray(inputs, dtype=np.float64)
    n_paths, time_count, output_dimension = y.shape
    state_dimension = transition.shape[0]
    joint_covariance = factor @ factor.T
    process = _sym(joint_covariance[:state_dimension, :state_dimension])
    cross_noise = joint_covariance[:state_dimension, state_dimension:]
    observation_noise = _sym(joint_covariance[state_dimension:, state_dimension:])
    stationary = _sym(solve_discrete_lyapunov(transition, process))
    if not np.all(np.isfinite(stationary)):
        raise FloatingPointError("stationary covariance is non-finite")
    mean0, prehistory_states = _controlled_mean_and_path(
        transition, control, prehistory_inputs
    )

    means = np.empty((time_count + 1, n_paths, state_dimension), dtype=np.float64)
    covariances = np.empty((time_count + 1, state_dimension, state_dimension), dtype=np.float64)
    innovations = np.empty((time_count, n_paths, output_dimension), dtype=np.float64)
    inverses = np.empty((time_count, output_dimension, output_dimension), dtype=np.float64)
    cross_terms = np.empty((time_count, state_dimension, output_dimension), dtype=np.float64)
    gains = np.empty_like(cross_terms)
    means[0] = mean0[None, :]
    covariances[0] = stationary
    objective = 0.0
    identity = np.eye(output_dimension, dtype=np.float64)
    for index in range(time_count):
        state_mean = means[index]
        state_covariance = covariances[index]
        innovation_covariance = _sym(
            output @ state_covariance @ output.T + observation_noise
        )
        cholesky = np.linalg.cholesky(innovation_covariance)
        inverse = cho_solve((cholesky, True), identity, check_finite=False)
        inverse = _sym(inverse)
        cross = transition @ state_covariance @ output.T + cross_noise
        gain = cross @ inverse
        innovation = y[:, index] - state_mean @ output.T - u[index] @ direct.T
        objective += 0.5 * (
            n_paths * (output_dimension * math.log(2.0 * math.pi)
                       + 2.0 * float(np.log(np.diag(cholesky)).sum()))
            + float(np.sum((innovation @ inverse) * innovation))
        )
        means[index + 1] = (
            state_mean @ transition.T + u[index] @ control.T + innovation @ gain.T
        )
        predicted_covariance = (
            transition @ state_covariance @ transition.T
            + process - cross @ inverse @ cross.T
        )
        covariances[index + 1] = _sym(predicted_covariance)
        innovations[index] = innovation
        inverses[index] = inverse
        cross_terms[index] = cross
        gains[index] = gain

    grad_transition = np.zeros_like(transition)
    grad_control = np.zeros_like(control)
    grad_output = np.zeros_like(output)
    grad_direct = np.zeros_like(direct)
    grad_process = np.zeros_like(process)
    grad_cross_noise = np.zeros_like(cross_noise)
    grad_observation_noise = np.zeros_like(observation_noise)
    mean_adjoint = np.zeros_like(means[-1])
    covariance_adjoint = np.zeros_like(covariances[-1])
    for index in range(time_count - 1, -1, -1):
        state_mean = means[index]
        state_covariance = covariances[index]
        innovation = innovations[index]
        inverse = inverses[index]
        cross = cross_terms[index]
        gain = gains[index]
        gp_next = _sym(covariance_adjoint)

        grad_transition += gp_next @ transition @ state_covariance
        grad_transition += gp_next.T @ transition @ state_covariance
        grad_state_covariance = transition.T @ gp_next @ transition
        grad_process += gp_next
        grad_cross = -(gp_next + gp_next.T) @ cross @ inverse
        grad_inverse = -cross.T @ gp_next @ cross

        grad_transition += mean_adjoint.T @ state_mean
        grad_state_mean = mean_adjoint @ transition
        grad_control += np.outer(mean_adjoint.sum(axis=0), u[index])
        grad_innovation = mean_adjoint @ gain
        grad_gain = mean_adjoint.T @ innovation
        grad_cross += grad_gain @ inverse.T
        grad_inverse += cross.T @ grad_gain
        grad_innovation += innovation @ inverse

        grad_innovation_covariance = 0.5 * (
            n_paths * inverse
            - inverse @ innovation.T @ innovation @ inverse
        )
        grad_inverse = _sym(grad_inverse)
        grad_innovation_covariance -= inverse @ grad_inverse @ inverse
        grad_innovation_covariance = _sym(grad_innovation_covariance)

        grad_output += (
            grad_innovation_covariance + grad_innovation_covariance.T
        ) @ output @ state_covariance
        grad_state_covariance += output.T @ grad_innovation_covariance @ output
        grad_observation_noise += grad_innovation_covariance

        grad_transition += grad_cross @ output @ state_covariance.T
        grad_state_covariance += transition.T @ grad_cross @ output
        grad_output += grad_cross.T @ transition @ state_covariance
        grad_cross_noise += grad_cross

        grad_output -= grad_innovation.T @ state_mean
        grad_state_mean -= grad_innovation @ output
        grad_direct -= np.outer(grad_innovation.sum(axis=0), u[index])
        mean_adjoint = grad_state_mean
        covariance_adjoint = _sym(grad_state_covariance)

    # Differentiate the stationary prior P=A P A.T+Q.
    stationary_adjoint = _sym(solve_discrete_lyapunov(
        transition.T, _sym(covariance_adjoint)
    ))
    grad_transition += stationary_adjoint @ transition @ stationary
    grad_transition += stationary_adjoint.T @ transition @ stationary
    grad_process += stationary_adjoint

    # Differentiate the control-driven mean propagated from global u_0..u_9999.
    mean_adjoint = mean_adjoint.sum(axis=0)
    for index in range(prehistory_inputs.shape[0] - 1, -1, -1):
        grad_transition += np.outer(mean_adjoint, prehistory_states[index])
        grad_control += np.outer(mean_adjoint, prehistory_inputs[index])
        mean_adjoint = transition.T @ mean_adjoint

    joint_gradient = np.zeros_like(joint_covariance)
    joint_gradient[:state_dimension, :state_dimension] = _sym(grad_process)
    joint_gradient[:state_dimension, state_dimension:] = grad_cross_noise
    joint_gradient[state_dimension:, state_dimension:] = _sym(grad_observation_noise)
    grad_factor = (joint_gradient + joint_gradient.T) @ factor
    gradients = {
        "A": grad_transition,
        "B": grad_control,
        "C": grad_output,
        "D": grad_direct,
        "G": grad_factor,
    }
    if not math.isfinite(objective) or not all(
        np.all(np.isfinite(value)) for value in gradients.values()
    ):
        raise FloatingPointError("innovation objective or gradient is non-finite")
    return objective, gradients


def _pack(matrices: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([matrices[key].ravel() for key in ("A", "B", "C", "D", "G")])


def _unpack(
    vector: np.ndarray,
    state_dimension: int,
    output_dimension: int,
    input_dimension: int,
) -> dict[str, np.ndarray]:
    sizes = (
        state_dimension * state_dimension,
        state_dimension * input_dimension,
        output_dimension * state_dimension,
        output_dimension * input_dimension,
        (state_dimension + output_dimension) ** 2,
    )
    shapes = (
        (state_dimension, state_dimension),
        (state_dimension, input_dimension),
        (output_dimension, state_dimension),
        (output_dimension, input_dimension),
        (state_dimension + output_dimension, state_dimension + output_dimension),
    )
    result: dict[str, np.ndarray] = {}
    offset = 0
    for key, size, shape in zip(("A", "B", "C", "D", "G"), sizes, shapes, strict=True):
        result[key] = vector[offset:offset + size].reshape(shape)
        offset += size
    if offset != vector.size:
        raise ValueError("parameter vector has an unexpected length")
    return result


def _spectral_radius(transition: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(transition))))


def _project_transition(transition: np.ndarray, radius: float = 0.8) -> np.ndarray:
    current = _spectral_radius(transition)
    if not math.isfinite(current):
        raise RuntimeError("transition spectral radius is non-finite")
    return transition.copy() if current <= radius or current == 0.0 else transition * (radius / current)


def _support_rank_for_fit(
    matrices: dict[str, np.ndarray],
    observations: np.ndarray,
    inputs: np.ndarray,
    prehistory_inputs: np.ndarray,
) -> dict[str, Any]:
    a, b, c, d, factor = (matrices[key] for key in ("A", "B", "C", "D", "G"))
    n = a.shape[0]
    omega = factor @ factor.T
    q = _sym(omega[:n, :n])
    cross_noise = omega[:n, n:]
    ry = _sym(omega[n:, n:])
    p = _sym(solve_discrete_lyapunov(a, q))
    mean, _ = _controlled_mean_and_path(a, b, prehistory_inputs)
    ranks = np.empty(observations.shape[1], dtype=np.int16)
    min_eigenvalue = math.inf
    for index in range(observations.shape[1]):
        s = _sym(c @ p @ c.T + ry)
        eigenvalues = np.linalg.eigvalsh(s)
        tau = np.finfo(np.float64).eps * c.shape[0] * max(float(eigenvalues[-1]), 0.0)
        ranks[index] = np.count_nonzero(eigenvalues > tau)
        min_eigenvalue = min(min_eigenvalue, float(eigenvalues[0]))
        chol = np.linalg.cholesky(s)
        inverse = cho_solve((chol, True), np.eye(c.shape[0]), check_finite=False)
        cross = a @ p @ c.T + cross_noise
        gain = cross @ inverse
        innovation = observations[:, index] - mean @ c.T - inputs[index] @ d.T
        mean = a @ mean + b @ inputs[index] + gain @ innovation.mean(axis=0)
        p = _sym(a @ p @ a.T + q - gain @ s @ gain.T)
    return {
        "minimum_innovation_support_rank": int(ranks.min()),
        "maximum_innovation_support_rank": int(ranks.max()),
        "innovation_support_rank_sequence_length": int(ranks.size),
        "minimum_innovation_covariance_eigenvalue": min_eigenvalue,
        "all_positive_lambda_innovations_rank_14": bool(ranks.min() == c.shape[0] == 14),
    }


MAX_OPTIMIZER_WORKERS = 6
_OPTIMIZER_WORKER_DATA: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_OPTIMIZER_PROGRESS_QUEUE: Any = None


def _initialize_optimizer_worker(
    observations: np.ndarray,
    controls: np.ndarray,
    prehistory_controls: np.ndarray,
    progress_queue: Any,
) -> None:
    global _OPTIMIZER_WORKER_DATA, _OPTIMIZER_PROGRESS_QUEUE
    for name in (
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[name] = "1"
    _OPTIMIZER_WORKER_DATA = (observations, controls, prehistory_controls)
    _OPTIMIZER_PROGRESS_QUEUE = progress_queue


def _fit_one_optimizer_start(
    start_index: int,
    seed: int,
    initial: np.ndarray,
    maxiter: int,
    maxls: int,
    ftol: float,
    gtol: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    if _OPTIMIZER_WORKER_DATA is None:
        raise RuntimeError("optimizer worker was not initialized")
    y, u, u_pre = _OPTIMIZER_WORKER_DATA
    invalid_value = 1e100
    accepted_radii: list[float] = []
    objective_evaluations = 0
    last_objective_value: float | None = None
    worker_started = time.perf_counter()
    optimizer_started: float | None = None
    last_progress_time = worker_started

    def report_optimizer_progress(event: str, *, force: bool = False) -> None:
        nonlocal last_progress_time
        now = time.perf_counter()
        if _OPTIMIZER_PROGRESS_QUEUE is None or (
            not force and now - last_progress_time < 60.0
        ):
            return
        _OPTIMIZER_PROGRESS_QUEUE.put({
            "event": event,
            "start_index": int(start_index),
            "seed": int(seed),
            "function_evaluations": int(objective_evaluations),
            "iterations": len(accepted_radii),
            "last_objective": last_objective_value,
            "worker_setup_elapsed_seconds": now - worker_started,
            "optimizer_elapsed_seconds": (
                now - optimizer_started if optimizer_started is not None else None
            ),
            "worker_pid": os.getpid(),
        })
        last_progress_time = now

    report_optimizer_progress("optimizer_worker_started", force=True)
    from scipy.optimize import minimize

    optimizer_started = time.perf_counter()
    last_progress_time = optimizer_started
    report_optimizer_progress("optimizer_started", force=True)

    def objective(vector: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal objective_evaluations, last_objective_value
        objective_evaluations += 1
        report_optimizer_progress("optimizer_progress")
        matrices = _unpack(vector, 21, 14, 2)
        radius = _spectral_radius(matrices["A"])
        if not math.isfinite(radius) or radius >= 1.0 - 1e-6:
            return invalid_value, np.zeros_like(vector)
        try:
            value, gradients = _filter_nll_gradient(
                matrices["A"], matrices["B"], matrices["C"], matrices["D"],
                matrices["G"], y, u, u_pre,
            )
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return invalid_value, np.zeros_like(vector)
        gradient = _pack(gradients)
        if not math.isfinite(value) or not np.all(np.isfinite(gradient)):
            return invalid_value, np.zeros_like(vector)
        last_objective_value = float(value)
        report_optimizer_progress("optimizer_progress")
        return value, gradient

    def callback(vector: np.ndarray) -> None:
        radius = _spectral_radius(_unpack(vector, 21, 14, 2)["A"])
        if not math.isfinite(radius) or radius >= 1.0 - 1e-6:
            raise RuntimeError("L-BFGS-B accepted an infeasible transition")
        accepted_radii.append(radius)
        report_optimizer_progress("optimizer_progress")

    began = time.perf_counter()
    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        callback=callback,
        options={"maxiter": maxiter, "maxls": maxls, "ftol": ftol, "gtol": gtol},
    )
    elapsed = time.perf_counter() - began
    final_matrices = _unpack(np.asarray(result.x), 21, 14, 2)
    final_radius = _spectral_radius(final_matrices["A"])
    gradient = np.asarray(result.jac, dtype=np.float64)
    gradient_inf = float(np.max(np.abs(gradient))) if gradient.size else math.inf
    finite = (
        math.isfinite(float(result.fun)) and np.all(np.isfinite(result.x))
        and np.all(np.isfinite(gradient)) and float(result.fun) < invalid_value
    )
    is_converged = bool(
        result.success and finite and final_radius < 1.0 - 1e-6
        and gradient_inf <= gtol
    )
    start_record = {
        "start_index": int(start_index),
        "seed": int(seed),
        "optimizer_success": bool(result.success),
        "converged": is_converged,
        "objective": float(result.fun) if math.isfinite(float(result.fun)) else None,
        "gradient_infinity_norm": gradient_inf if math.isfinite(gradient_inf) else None,
        "spectral_radius": final_radius if math.isfinite(final_radius) else None,
        "accepted_iterates": len(accepted_radii),
        "maximum_accepted_spectral_radius": max(accepted_radii, default=None),
        "iterations": int(result.nit),
        "function_evaluations": int(result.nfev),
        "gradient_evaluations": int(result.njev),
        "status": int(result.status),
        "message": str(result.message),
        "elapsed_seconds": float(elapsed),
        "worker_pid": os.getpid(),
    }
    if _OPTIMIZER_PROGRESS_QUEUE is not None:
        _OPTIMIZER_PROGRESS_QUEUE.put({
            "event": "optimizer_worker_complete",
            "start_index": int(start_index),
            "worker_pid": os.getpid(),
        })
    return start_record, final_matrices if is_converged else None


def fit_model(
    observations: np.ndarray,
    controls: np.ndarray,
    prehistory_controls: np.ndarray,
    *,
    global_bundle_id: int,
    lambda_index: int,
    training_size_index: int,
    maxiter: int = 5000,
    maxls: int = 50,
    ftol: float = 1e-12,
    gtol: float = 1e-6,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Attempt all eight frozen starts and select the lowest-NLL converged fit."""
    y = np.asarray(observations, dtype=np.float64)
    u = np.asarray(controls, dtype=np.float64)
    u_pre = np.asarray(prehistory_controls, dtype=np.float64)
    n_paths, _, p = y.shape
    m = u.shape[1]

    def report_fit_progress(event: dict[str, Any]) -> None:
        if progress_callback is not None:
            progress_callback({
                "phase": "training_fit",
                "global_bundle_id": int(global_bundle_id),
                "training_size": int(n_paths),
                "training_size_index": int(training_size_index),
                **event,
            })

    report_fit_progress({"event": "n4sid_started"})
    initialization = n4sid_initialization(
        y, u, progress_callback=report_fit_progress
    )
    report_fit_progress({
        "event": "n4sid_complete",
        "n4sid_order": int(initialization["n4sid_order"]),
        "residual_covariance_rank": int(initialization["residual_covariance_rank"]),
    })
    base = {key: np.asarray(initialization[key], dtype=np.float64).copy()
            for key in ("A", "B", "C", "D", "G")}
    base["A"] = _project_transition(base["A"], 0.8)
    base_vector = _pack(base)
    base_norm = float(np.linalg.norm(base_vector))
    worker_count = max(1, min(
        MAX_OPTIMIZER_WORKERS, os.cpu_count() or 1
    ))
    start_specs: list[tuple[int, int, np.ndarray]] = []
    for start_index in range(8):
        seed = 20_500_000 + 1000 * global_bundle_id + 100 * lambda_index \
            + 10 * training_size_index + start_index
        if start_index == 0:
            initial = base_vector.copy()
        else:
            rng = np.random.default_rng(seed)
            perturbation = rng.standard_normal(base_vector.size)
            norm = float(np.linalg.norm(perturbation))
            if norm == 0.0 or base_norm == 0.0:
                raise RuntimeError("invalid deterministic N4SID perturbation scale")
            initial = base_vector + perturbation * (0.01 * base_norm / norm)
            initial_matrices = _unpack(initial, 21, 14, 2)
            initial_matrices["A"] = _project_transition(initial_matrices["A"], 0.8)
            initial = _pack(initial_matrices)
        start_specs.append((start_index, seed, initial))

    report_fit_progress({
        "event": "optimizer_pool_started",
        "optimizer_worker_count": worker_count,
        "worker_blas_thread_limit": 1,
        "optimizer_start_count": len(start_specs),
    })
    process_context = multiprocessing.get_context("spawn")
    progress_queue = process_context.Queue()
    start_records: list[dict[str, Any] | None] = [None] * len(start_specs)
    converged_by_index: list[
        tuple[int, float, dict[str, np.ndarray]] | None
    ] = [None] * len(start_specs)
    completed_starts: set[int] = set()
    worker_completed_starts: set[int] = set()
    pool: Any = None
    try:
        pool = process_context.Pool(
            processes=worker_count,
            initializer=_initialize_optimizer_worker,
            initargs=(y, u, u_pre, progress_queue),
        )
        async_results = {
            start_index: pool.apply_async(
                _fit_one_optimizer_start,
                (
                    start_index,
                    seed,
                    initial,
                    maxiter,
                    maxls,
                    ftol,
                    gtol,
                ),
            )
            for start_index, seed, initial in start_specs
        }
        while len(completed_starts) < len(start_specs):
            try:
                event = progress_queue.get(timeout=1.0)
            except queue.Empty:
                event = None
            if event is not None:
                if event["event"] == "optimizer_worker_complete":
                    worker_completed_starts.add(int(event["start_index"]))
                else:
                    report_fit_progress(event)

            for start_index, async_result in async_results.items():
                if start_records[start_index] is None:
                    if not async_result.ready():
                        continue
                    start_record, final_matrices = async_result.get()
                    start_records[start_index] = start_record
                    if final_matrices is not None:
                        objective_value = start_record["objective"]
                        if objective_value is None:
                            raise RuntimeError(
                                "converged optimizer returned a non-finite objective"
                            )
                        converged_by_index[start_index] = (
                            start_index, float(objective_value), final_matrices
                        )
                if (
                    start_index in worker_completed_starts
                    and start_index not in completed_starts
                ):
                    start_record = start_records[start_index]
                    if start_record is None:
                        continue
                    report_fit_progress({
                        "event": "optimizer_complete",
                        "start_index": start_index,
                        "seed": start_record["seed"],
                        "iterations": start_record["iterations"],
                        "function_evaluations": start_record["function_evaluations"],
                        "elapsed_seconds": start_record["elapsed_seconds"],
                        "converged": start_record["converged"],
                        "worker_pid": start_record["worker_pid"],
                    })
                    completed_starts.add(start_index)
        pool.close()
        pool.join()
    except BaseException:
        if pool is not None:
            pool.terminate()
            pool.join()
        raise
    finally:
        progress_queue.close()
        progress_queue.join_thread()
    starts = [record for record in start_records if record is not None]
    if len(starts) != len(start_specs):
        raise RuntimeError("optimizer pool did not return all eight start records")
    converged = [candidate for candidate in converged_by_index if candidate is not None]
    worker_pids = sorted({int(record["worker_pid"]) for record in starts})
    report_fit_progress({
        "event": "optimizer_pool_complete",
        "optimizer_worker_count": worker_count,
        "worker_pids": worker_pids,
        "optimizer_start_count": len(starts),
    })
    selected: tuple[int, float, dict[str, np.ndarray]] | None = None
    for candidate in converged:
        if selected is None or candidate[1] < selected[1] - 1e-10:
            selected = candidate
    if selected is None:
        return None, {
            "global_bundle_id": global_bundle_id,
            "training_size": int(n_paths),
            "initialization": {key: value for key, value in initialization.items()
                               if key not in {"A", "B", "C", "D", "G"}},
            "starts": starts,
            "optimizer_worker_count": worker_count,
            "optimizer_worker_pids": worker_pids,
            "selected_start_index": None,
            "converged_starts": 0,
            "fit_succeeded": False,
            "failure": "no restart met the frozen optimizer convergence criteria",
        }

    selected_index, selected_nll, model = selected
    support = _support_rank_for_fit(model, y, u, u_pre)
    fit_succeeded = bool(support["all_positive_lambda_innovations_rank_14"])
    joint_noise = model["G"] @ model["G"].T
    model["Q"] = _sym(joint_noise[:21, :21])
    model["N"] = joint_noise[:21, 21:]
    model["R"] = _sym(joint_noise[21:, 21:])
    record = {
        "global_bundle_id": global_bundle_id,
        "training_size": int(n_paths),
        "initialization": {key: value for key, value in initialization.items()
                           if key not in {"A", "B", "C", "D", "G"}},
        "starts": starts,
        "optimizer_worker_count": worker_count,
        "optimizer_worker_pids": worker_pids,
        "selected_start_index": selected_index,
        "selected_training_negative_log_likelihood": selected_nll,
        "converged_starts": len(converged),
        "innovation_support": support,
        "fit_succeeded": fit_succeeded,
        "failure": None if fit_succeeded else "selected converged model lacks full rank-14 innovations",
    }
    return (model if fit_succeeded else None), record

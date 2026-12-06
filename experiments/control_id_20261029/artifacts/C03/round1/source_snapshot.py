"""C03: exercise the repository's real N4SID initializer on new synthetic data.

The fitted model class is a fixed-order linear state-space initialization, not
an optimizer or a claim about the real 21D system. The returned A is clipped to
spectral radius 0.8 by the original routine; the script reports that radius and
whether the fit lands at the clip. Future-input and past-regressor pseudoinverses
use the original machine-precision rank cutoffs, which are reported rather than
silently interpreted as full-rank identification. State coordinates are not
identified: dynamics are compared only through C(zI-A)^-1 B + D, and marginal
centered covariance is reported separately from periodic mean and forecast
scores. The fixture is only the registered 2-state linear synthetic model.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_io import ROOT, load_registration, read_experiment, save_experiment, sha256_file

# Import the actual estimator and exact projection helpers directly from the
# repository-owned path, avoiding an unrelated site-packages `tools` package.
_P5_SOURCE = ROOT / "tools" / "p5_a_estimator.py"
_P5_TOOLS_DIR = _P5_SOURCE.parent
if str(_P5_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_P5_TOOLS_DIR))
from p5_a_estimator import (  # noqa: E402
    _hankel_chunk,
    _psd_pseudoinverse,
    _sym,
    n4sid_initialization,
)


_CLIP_RADIUS = 0.8
_NEGATIVE_CONTROL_RHO = 0.45
_NEGATIVE_CONTROL_D = np.array([[0.35, -0.16], [0.12, 0.28]], dtype=np.float64)
_NEGATIVE_CONTROL_INTERPRETATION = (
    "D-only instantaneous control response plus an autonomous AR(1) noise state; "
    "rho=0.45 and D are frozen in this source, while process/measurement noise "
    "scales reuse the registration. This is a negative control, not a replacement plant."
)


def _control_schedule(times: np.ndarray, periods: list[int]) -> np.ndarray:
    times = np.asarray(times, dtype=np.float64)
    return np.column_stack(
        (
            np.sin(2.0 * np.pi * times / periods[0]),
            np.cos(2.0 * np.pi * times / periods[1]),
        )
    )


def _periodic_state_cycle(
    transition: np.ndarray,
    control: np.ndarray,
    periods: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    period = math.lcm(*periods)
    cycle_controls = _control_schedule(np.arange(period, dtype=np.int64), periods)
    state_dimension = transition.shape[0]
    transition_power = np.eye(state_dimension, dtype=np.float64)
    forcing = np.zeros(state_dimension, dtype=np.float64)
    for control_row in cycle_controls:
        forcing = transition @ forcing + control @ control_row
        transition_power = transition @ transition_power
    state_zero = np.linalg.solve(
        np.eye(state_dimension, dtype=np.float64) - transition_power,
        forcing,
    )
    states = np.empty((period, state_dimension), dtype=np.float64)
    state = state_zero.copy()
    for time_index, control_row in enumerate(cycle_controls):
        states[time_index] = state
        state = transition @ state + control @ control_row
    return cycle_controls, states


def _periodic_mean_response(
    model: dict[str, np.ndarray], periods: list[int], start_time: int, length: int
) -> np.ndarray:
    cycle_controls, cycle_states = _periodic_state_cycle(model["A"], model["B"], periods)
    period = cycle_controls.shape[0]
    times = np.arange(start_time, start_time + length, dtype=np.int64)
    controls = _control_schedule(times, periods)
    states = cycle_states[np.mod(times, period)]
    return states @ model["C"].T + controls @ model["D"].T


def _frequency_response(model: dict[str, np.ndarray], angular_frequency: float) -> np.ndarray:
    state_dimension = model["A"].shape[0]
    z = np.exp(1j * angular_frequency)
    return (
        model["C"]
        @ np.linalg.solve(z * np.eye(state_dimension) - model["A"], model["B"])
        + model["D"]
    )


def _relative_matrix_error(estimate: np.ndarray, target: np.ndarray) -> float:
    target_norm = float(np.linalg.norm(target, ord="fro"))
    if target_norm == 0.0:
        raise ValueError("cannot normalize a zero dynamic response")
    return float(np.linalg.norm(estimate - target, ord="fro") / target_norm)


def _simulate_path(
    model: dict[str, np.ndarray],
    controls: np.ndarray,
    initial_state: np.ndarray,
    process_sigma: float,
    measurement_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    state = np.asarray(initial_state, dtype=np.float64).copy()
    state_dimension = model["A"].shape[0]
    output_dimension = model["C"].shape[0]
    observations = np.empty((controls.shape[0], output_dimension), dtype=np.float64)
    for time_index, control_row in enumerate(controls):
        observations[time_index] = (
            model["C"] @ state
            + model["D"] @ control_row
            + rng.normal(0.0, measurement_sigma, size=output_dimension)
        )
        # This is w[t+1] in x[t+1] = A x[t] + B u[t] + w[t+1].
        state = (
            model["A"] @ state
            + model["B"] @ control_row
            + rng.normal(0.0, process_sigma, size=state_dimension)
        )
    return observations


def _model_from_registration(settings: dict) -> dict[str, np.ndarray]:
    return {
        name: np.asarray(settings[name], dtype=np.float64)
        for name in ("A", "B", "C", "D")
    }


def _generate_data(registration: dict) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    train_length = int(settings["train_length"])
    path_count = int(settings["paths"])
    burn = int(settings["burn"])
    periods = [int(value) for value in settings["periods"]]
    process_sigma = float(settings["process_sigma"])
    measurement_sigma = float(settings["measurement_sigma"])
    truth = _model_from_registration(settings)
    if truth["A"].shape != (2, 2) or truth["B"].shape != (2, 2) or truth["C"].shape != (2, 2):
        raise ValueError("registered C03 state-space dimensions do not match the source")

    process_covariance = process_sigma**2 * np.eye(truth["A"].shape[0])
    measurement_covariance = measurement_sigma**2 * np.eye(truth["C"].shape[0])
    negative_model = {
        "A": _NEGATIVE_CONTROL_RHO * np.eye(2, dtype=np.float64),
        "B": np.zeros((2, 2), dtype=np.float64),
        "C": np.eye(2, dtype=np.float64),
        "D": _NEGATIVE_CONTROL_D.copy(),
    }
    negative_process_covariance = process_covariance.copy()
    negative_measurement_covariance = measurement_covariance.copy()

    all_times = np.arange(-burn, train_length, dtype=np.int64)
    all_controls = _control_schedule(all_times, periods)
    training_controls = _control_schedule(np.arange(train_length, dtype=np.int64), periods)
    _, true_state_cycle = _periodic_state_cycle(truth["A"], truth["B"], periods)
    true_mean = _periodic_mean_response(truth, periods, 0, train_length)
    negative_mean = training_controls @ negative_model["D"].T
    main_observations = np.empty(
        (seeds.size, path_count, train_length, truth["C"].shape[0]), dtype=np.float64
    )
    negative_observations = np.empty_like(main_observations)

    for seed_index, seed in enumerate(seeds):
        main_seed, negative_seed = np.random.SeedSequence(int(seed)).spawn(2)
        main_path_seeds = main_seed.spawn(path_count)
        negative_path_seeds = negative_seed.spawn(path_count)
        exact_initial_mean = true_state_cycle[(-burn) % true_state_cycle.shape[0]]
        for path_index in range(path_count):
            main_rng = np.random.default_rng(main_path_seeds[path_index])
            negative_rng = np.random.default_rng(negative_path_seeds[path_index])
            full_main = _simulate_path(
                truth,
                all_controls,
                exact_initial_mean,
                process_sigma,
                measurement_sigma,
                main_rng,
            )
            full_negative = _simulate_path(
                negative_model,
                all_controls,
                np.zeros(2, dtype=np.float64),
                process_sigma,
                measurement_sigma,
                negative_rng,
            )
            main_observations[seed_index, path_index] = full_main[burn:]
            negative_observations[seed_index, path_index] = full_negative[burn:]

    main_fits = [
        n4sid_initialization(
            main_observations[index],
            training_controls,
            state_order=int(settings["state_order"]),
            block_rows=int(settings["block_rows"]),
        )
        for index in range(seeds.size)
    ]
    negative_fits = [
        n4sid_initialization(
            negative_observations[index],
            training_controls,
            state_order=int(settings["state_order"]),
            block_rows=int(settings["block_rows"]),
        )
        for index in range(seeds.size)
    ]

    def stacked_fit(fits: list[dict]) -> dict[str, np.ndarray]:
        matrix_names = ("A", "B", "C", "D", "G")
        result = {name: np.stack([np.asarray(fit[name]) for fit in fits]) for name in matrix_names}
        result["ranks"] = np.array(
            [
                [
                    fit["n4sid_future_input_rank"],
                    fit["n4sid_past_regressor_rank"],
                    fit["n4sid_output_design_rank"],
                    fit["n4sid_transition_design_rank"],
                ]
                for fit in fits
            ],
            dtype=np.int64,
        )
        result["singular_values"] = np.array(
            [fit["n4sid_singular_values"] for fit in fits], dtype=np.float64
        )
        return result

    main_fit = stacked_fit(main_fits)
    negative_fit = stacked_fit(negative_fits)
    arrays = {
        "seeds": seeds,
        "controls": training_controls,
        "main_observations": main_observations,
        "negative_observations": negative_observations,
        "main_true_mean": true_mean,
        "negative_true_mean": negative_mean,
        "true_A": truth["A"],
        "true_B": truth["B"],
        "true_C": truth["C"],
        "true_D": truth["D"],
        "true_process_covariance": process_covariance,
        "true_measurement_covariance": measurement_covariance,
        "negative_A": negative_model["A"],
        "negative_B": negative_model["B"],
        "negative_C": negative_model["C"],
        "negative_D": negative_model["D"],
        "negative_process_covariance": negative_process_covariance,
        "negative_measurement_covariance": negative_measurement_covariance,
    }
    for prefix, fit in (("main_fit", main_fit), ("negative_fit", negative_fit)):
        for name, value in fit.items():
            arrays[f"{prefix}_{name}"] = value
    return arrays


def _projection_reconstruction_diagnostic(
    observations: np.ndarray,
    controls: np.ndarray,
    known_mean: np.ndarray,
    periods: list[int],
    state_order: int,
    block_rows: int,
) -> dict[str, float | int]:
    """Reproduce p5_a_estimator's projection, whitening and state transform."""
    y = np.asarray(observations, dtype=np.float64)
    u = np.asarray(controls, dtype=np.float64)
    paths, time_count, output_dimension = y.shape
    input_dimension = u.shape[1]
    first_starts = np.arange(block_rows, time_count - block_rows + 1, dtype=np.int64)
    u_windows = np.lib.stride_tricks.sliding_window_view(u, block_rows, axis=0)
    y_windows = [
        np.lib.stride_tricks.sliding_window_view(y[path_index], block_rows, axis=0)
        for path_index in range(paths)
    ]

    future_y_input_cross = np.zeros(
        (output_dimension * block_rows, input_dimension * block_rows), dtype=np.float64
    )
    future_input_gram = np.zeros(
        (input_dimension * block_rows, input_dimension * block_rows), dtype=np.float64
    )
    for path_index in range(paths):
        future_y, future_u, _ = _hankel_chunk(
            y_windows[path_index], u_windows, first_starts, block_rows
        )
        future_y_input_cross += future_y @ future_u.T
        future_input_gram += future_u @ future_u.T

    future_input_inverse, future_input_rank, _ = _psd_pseudoinverse(future_input_gram)
    future_input_regression = future_y_input_cross @ future_input_inverse
    past_dimension = (output_dimension + input_dimension) * block_rows
    past_gram = np.zeros((past_dimension, past_dimension), dtype=np.float64)
    projected_cross = np.zeros(
        (output_dimension * block_rows, past_dimension), dtype=np.float64
    )
    residual_input_cross = np.zeros_like(future_input_gram)
    residual_squared = 0.0
    future_input_squared = 0.0
    for path_index in range(paths):
        future_y, future_u, past = _hankel_chunk(
            y_windows[path_index], u_windows, first_starts, block_rows
        )
        future_residual = future_y - future_input_regression @ future_u
        projected_cross += future_residual @ past.T
        past_gram += past @ past.T
        residual_input_cross += future_residual @ future_u.T
        residual_squared += float(np.sum(future_residual * future_residual))
        future_input_squared += float(np.sum(future_u * future_u))

    past_rank_matrix, past_rank, _ = _psd_pseudoinverse(past_gram)
    del past_rank_matrix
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
    state_transform = (
        np.sqrt(singular_values[:state_order])[:, None] * right[:state_order]
    ) @ gram_inverse_sqrt
    states = np.zeros((paths, time_count, state_order), dtype=np.float64)
    for path_index in range(paths):
        _, _, past = _hankel_chunk(
            y_windows[path_index], u_windows, first_starts, block_rows
        )
        states[path_index, first_starts] = (state_transform @ past).T

    phase_time = first_starts.astype(np.float64)
    phase_basis = np.column_stack(
        (
            np.sin(2.0 * np.pi * phase_time / periods[0]),
            np.cos(2.0 * np.pi * phase_time / periods[0]),
            np.sin(2.0 * np.pi * phase_time / periods[1]),
            np.cos(2.0 * np.pi * phase_time / periods[1]),
        )
    )
    state_rows = states[:, first_starts, :].reshape(-1, state_order)
    phase_rows = np.broadcast_to(phase_basis, (paths, *phase_basis.shape)).reshape(-1, 4)
    phase_cross = state_rows.T @ phase_rows
    phase_denominator = float(np.linalg.norm(state_rows, ord="fro") * np.linalg.norm(phase_rows, ord="fro"))
    state_phase_cross = (
        float(np.linalg.norm(phase_cross, ord="fro") / phase_denominator)
        if phase_denominator > 0.0
        else 0.0
    )
    residual_denominator = math.sqrt(residual_squared * future_input_squared)
    residual_orthogonality = (
        float(np.linalg.norm(residual_input_cross, ord="fro") / residual_denominator)
        if residual_denominator > 0.0
        else 0.0
    )

    mean_windows = np.lib.stride_tricks.sliding_window_view(
        np.asarray(known_mean, dtype=np.float64), block_rows, axis=0
    )
    mean_future_y = mean_windows[first_starts].transpose(2, 1, 0).reshape(
        -1, first_starts.size
    )
    mean_future_u = u_windows[first_starts].transpose(2, 1, 0).reshape(
        -1, first_starts.size
    )
    # Recompute the same projection on the exact periodic mean itself. This
    # separates mean removal by the algorithm from finite-sample noise in the
    # regression estimated on the stochastic observations above.
    mean_input_regression = (
        (paths * mean_future_y @ mean_future_u.T) @ future_input_inverse
    )
    mean_future_residual = mean_future_y - mean_input_regression @ mean_future_u
    mean_future_norm = float(np.linalg.norm(mean_future_y, ord="fro"))
    mean_residual_fraction = (
        float(np.linalg.norm(mean_future_residual, ord="fro") / mean_future_norm)
        if mean_future_norm > 0.0
        else 0.0
    )
    mean_observation_fit_residual = (
        mean_future_y - future_input_regression @ mean_future_u
    )
    mean_observation_fit_residual_fraction = (
        float(
            np.linalg.norm(mean_observation_fit_residual, ord="fro")
            / mean_future_norm
        )
        if mean_future_norm > 0.0
        else 0.0
    )
    return {
        "state_phase_cross_projection": state_phase_cross,
        "future_residual_input_orthogonality": residual_orthogonality,
        "known_mean_future_projection_residual_fraction": mean_residual_fraction,
        "known_mean_residual_using_observation_fit_fraction": mean_observation_fit_residual_fraction,
        "future_input_rank": int(future_input_rank),
        "past_regressor_rank": int(past_rank),
        "first_start_count": int(first_starts.size),
    }


def _stationary_output_covariance(
    transition: np.ndarray,
    output: np.ndarray,
    process_covariance: np.ndarray,
    measurement_covariance: np.ndarray,
) -> np.ndarray:
    state_covariance = solve_discrete_lyapunov(transition, process_covariance)
    result = output @ state_covariance @ output.T + measurement_covariance
    return (result + result.T) * 0.5


def _fit_model(arrays: dict[str, np.ndarray], prefix: str, seed_index: int) -> dict[str, np.ndarray]:
    return {
        name: np.asarray(arrays[f"{prefix}_{name}"][seed_index], dtype=np.float64)
        for name in ("A", "B", "C", "D", "G")
    }


def _complex_pair(values: np.ndarray) -> list:
    return np.stack((values.real, values.imag), axis=-1).tolist()


def _panel_summary(values: np.ndarray) -> dict[str, object]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": np.mean(values, axis=0).tolist(),
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
    }


def _analyze(
    registration: dict, arrays: dict[str, np.ndarray], estimator_hash: str
) -> tuple[dict, dict[str, np.ndarray]]:
    settings = registration["settings"]
    periods = [int(value) for value in settings["periods"]]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    controls = np.asarray(arrays["controls"], dtype=np.float64)
    main_observations = np.asarray(arrays["main_observations"], dtype=np.float64)
    negative_observations = np.asarray(arrays["negative_observations"], dtype=np.float64)
    main_true_mean = np.asarray(arrays["main_true_mean"], dtype=np.float64)
    negative_true_mean = np.asarray(arrays["negative_true_mean"], dtype=np.float64)
    truth = {
        name: np.asarray(arrays[f"true_{name}"], dtype=np.float64)
        for name in ("A", "B", "C", "D")
    }
    true_process_covariance = np.asarray(arrays["true_process_covariance"], dtype=np.float64)
    true_measurement_covariance = np.asarray(arrays["true_measurement_covariance"], dtype=np.float64)
    negative_truth = {
        name: np.asarray(arrays[f"negative_{name}"], dtype=np.float64)
        for name in ("A", "B", "C", "D")
    }
    expected_seeds = np.asarray(settings["seeds"], dtype=np.int64)
    if not np.array_equal(seeds, expected_seeds):
        raise ValueError("saved C03 seed panel differs from the locked registration")
    expected_controls = _control_schedule(
        np.arange(int(settings["train_length"]), dtype=np.int64), periods
    )
    if not np.allclose(controls, expected_controls, rtol=0.0, atol=1e-14):
        raise ValueError("saved C03 controls differ from the frozen global schedule")
    calculated_main_mean = _periodic_mean_response(
        truth, periods, 0, int(settings["train_length"])
    )
    calculated_negative_mean = controls @ negative_truth["D"].T
    if not np.allclose(main_true_mean, calculated_main_mean, rtol=1e-12, atol=1e-12):
        raise ValueError("saved C03 control mean differs from the exact periodic solution")
    if not np.allclose(
        negative_true_mean, calculated_negative_mean, rtol=1e-12, atol=1e-12
    ):
        raise ValueError("saved C03 negative-control mean differs from its known D-only response")
    main_true_mean = calculated_main_mean
    negative_true_mean = calculated_negative_mean
    expected_observation_shape = (
        seeds.size,
        int(settings["paths"]),
        int(settings["train_length"]),
        truth["C"].shape[0],
    )
    if main_observations.shape != expected_observation_shape or negative_observations.shape != expected_observation_shape:
        raise ValueError("saved C03 observations do not match registered dimensions")
    if controls.shape != (int(settings["train_length"]), truth["B"].shape[1]):
        raise ValueError("saved C03 control schedule does not match registered dimensions")

    angular_frequencies = [2.0 * np.pi / period for period in periods]
    true_frequency_response = np.stack(
        [_frequency_response(truth, frequency) for frequency in angular_frequencies]
    )
    negative_true_frequency_response = np.stack(
        [_frequency_response(negative_truth, frequency) for frequency in angular_frequencies]
    )
    true_stationary_covariance = _stationary_output_covariance(
        truth["A"],
        truth["C"],
        true_process_covariance,
        true_measurement_covariance,
    )
    true_a_radius = float(np.max(np.abs(np.linalg.eigvals(truth["A"]))))
    true_mean_rms = float(np.sqrt(np.mean(main_true_mean * main_true_mean)))
    main_mean_nrmse = np.empty(seeds.size, dtype=np.float64)
    negative_mean_nrmse = np.empty(seeds.size, dtype=np.float64)
    main_frequency_response = np.empty(
        (seeds.size, len(periods), truth["C"].shape[0], truth["B"].shape[1]),
        dtype=np.complex128,
    )
    negative_frequency_response = np.empty_like(main_frequency_response)
    main_frequency_relative_error = np.empty((seeds.size, len(periods)), dtype=np.float64)
    negative_frequency_relative_error = np.empty_like(main_frequency_relative_error)
    main_active_frequency_response = np.empty(
        (seeds.size, len(periods), truth["C"].shape[0]), dtype=np.complex128
    )
    negative_active_frequency_response = np.empty_like(main_active_frequency_response)
    main_active_frequency_relative_error = np.empty(
        (seeds.size, len(periods)), dtype=np.float64
    )
    negative_active_frequency_relative_error = np.empty_like(
        main_active_frequency_relative_error
    )
    main_stationary_covariance = np.empty(
        (seeds.size, truth["C"].shape[0], truth["C"].shape[0]), dtype=np.float64
    )
    main_stationary_covariance_relative_error = np.empty(seeds.size, dtype=np.float64)
    main_empirical_centered_covariance = np.empty_like(main_stationary_covariance)
    empirical_covariance_relative_error = np.empty(seeds.size, dtype=np.float64)
    main_radii = np.empty(seeds.size, dtype=np.float64)
    negative_radii = np.empty(seeds.size, dtype=np.float64)
    main_projection = {
        name: np.empty(seeds.size, dtype=np.float64)
        for name in (
            "state_phase_cross_projection",
            "future_residual_input_orthogonality",
            "known_mean_future_projection_residual_fraction",
            "known_mean_residual_using_observation_fit_fraction",
        )
    }
    projection_ranks = np.empty((seeds.size, 2), dtype=np.int64)
    true_mean_nonzero = np.empty(seeds.size, dtype=bool)

    for seed_index in range(seeds.size):
        main_model = _fit_model(arrays, "main_fit", seed_index)
        negative_model = _fit_model(arrays, "negative_fit", seed_index)
        main_prediction = _periodic_mean_response(
            main_model, periods, 0, int(settings["train_length"])
        )
        negative_prediction = _periodic_mean_response(
            negative_model, periods, 0, int(settings["train_length"])
        )
        main_mean_nrmse[seed_index] = float(
            np.sqrt(np.mean((main_prediction - main_true_mean) ** 2)) / true_mean_rms
        )
        negative_mean_rms = float(np.sqrt(np.mean(negative_true_mean * negative_true_mean)))
        negative_mean_nrmse[seed_index] = float(
            np.sqrt(np.mean((negative_prediction - negative_true_mean) ** 2))
            / negative_mean_rms
        )
        for frequency_index, frequency in enumerate(angular_frequencies):
            main_frequency_response[seed_index, frequency_index] = _frequency_response(
                main_model, frequency
            )
            negative_frequency_response[seed_index, frequency_index] = _frequency_response(
                negative_model, frequency
            )
            active_input = frequency_index
            main_active_frequency_response[seed_index, frequency_index] = (
                main_frequency_response[seed_index, frequency_index, :, active_input]
            )
            negative_active_frequency_response[seed_index, frequency_index] = (
                negative_frequency_response[seed_index, frequency_index, :, active_input]
            )
            main_active_frequency_relative_error[seed_index, frequency_index] = (
                _relative_matrix_error(
                    main_frequency_response[
                        seed_index, frequency_index, :, active_input
                    ][:, None],
                    true_frequency_response[
                        frequency_index, :, active_input
                    ][:, None],
                )
            )
            negative_active_frequency_relative_error[seed_index, frequency_index] = (
                _relative_matrix_error(
                    negative_frequency_response[
                        seed_index, frequency_index, :, active_input
                    ][:, None],
                    negative_true_frequency_response[
                        frequency_index, :, active_input
                    ][:, None],
                )
            )
            main_frequency_relative_error[seed_index, frequency_index] = _relative_matrix_error(
                main_frequency_response[seed_index, frequency_index],
                true_frequency_response[frequency_index],
            )
            negative_frequency_relative_error[seed_index, frequency_index] = _relative_matrix_error(
                negative_frequency_response[seed_index, frequency_index],
                negative_true_frequency_response[frequency_index],
            )

        main_residual_covariance = main_model["G"] @ main_model["G"].T
        main_residual_covariance = (main_residual_covariance + main_residual_covariance.T) * 0.5
        state_dimension = main_model["A"].shape[0]
        output_dimension = main_model["C"].shape[0]
        fitted_process_covariance = main_residual_covariance[:state_dimension, :state_dimension]
        fitted_measurement_covariance = main_residual_covariance[
            state_dimension : state_dimension + output_dimension,
            state_dimension : state_dimension + output_dimension,
        ]
        main_stationary_covariance[seed_index] = _stationary_output_covariance(
            main_model["A"],
            main_model["C"],
            fitted_process_covariance,
            fitted_measurement_covariance,
        )
        main_stationary_covariance_relative_error[seed_index] = float(
            np.linalg.norm(
                main_stationary_covariance[seed_index] - true_stationary_covariance,
                ord="fro",
            )
            / np.linalg.norm(true_stationary_covariance, ord="fro")
        )
        centered_observations = (
            main_observations[seed_index] - main_true_mean[None, :, :]
        ).reshape(-1, output_dimension)
        centered_observations -= centered_observations.mean(axis=0, keepdims=True)
        empirical = centered_observations.T @ centered_observations / centered_observations.shape[0]
        main_empirical_centered_covariance[seed_index] = (empirical + empirical.T) * 0.5
        empirical_covariance_relative_error[seed_index] = float(
            np.linalg.norm(
                main_empirical_centered_covariance[seed_index] - true_stationary_covariance,
                ord="fro",
            )
            / np.linalg.norm(true_stationary_covariance, ord="fro")
        )
        main_radii[seed_index] = float(np.max(np.abs(np.linalg.eigvals(main_model["A"]))))
        negative_radii[seed_index] = float(
            np.max(np.abs(np.linalg.eigvals(negative_model["A"])))
        )
        diagnostic = _projection_reconstruction_diagnostic(
            main_observations[seed_index],
            controls,
            main_true_mean,
            periods,
            int(settings["state_order"]),
            int(settings["block_rows"]),
        )
        for name in main_projection:
            main_projection[name][seed_index] = float(diagnostic[name])
        projection_ranks[seed_index] = [
            int(diagnostic["future_input_rank"]),
            int(diagnostic["past_regressor_rank"]),
        ]
        true_mean_nonzero[seed_index] = true_mean_rms > np.finfo(np.float64).eps

    criteria_settings = registration["support_criteria"]
    clip_tolerance = 1e-8
    projection_threshold = float(criteria_settings["relative_state_input_projection_lt"])
    mean_error_threshold = float(criteria_settings["legacy_mean_nrmse_gt"])
    criteria = {
        "state_phase_cross_projection_below_registered_limit_for_every_seed": bool(
            np.all(
                main_projection["state_phase_cross_projection"]
                < projection_threshold
            )
        ),
        "known_periodic_control_mean_is_nonzero_for_every_seed": bool(np.all(true_mean_nonzero)),
        "legacy_mean_nrmse_above_registered_limit_for_every_seed": bool(
            np.all(main_mean_nrmse > mean_error_threshold)
        ),
        "negative_control_mean_nrmse_below_main_threshold_for_every_seed": bool(
            np.all(negative_mean_nrmse < mean_error_threshold)
        ),
    }
    phase_refuted = bool(
        np.all(main_projection["state_phase_cross_projection"] >= projection_threshold)
    )
    mean_refuted = bool(np.all(main_mean_nrmse <= mean_error_threshold))
    control_attribution_gate_failed = not criteria[
        "negative_control_mean_nrmse_below_main_threshold_for_every_seed"
    ]
    if control_attribution_gate_failed:
        verdict = {"periodic_mean_suppression_branch": "unresolved"}
    elif all(criteria.values()):
        verdict = {"periodic_mean_suppression_branch": "supported_in_fixture"}
    elif phase_refuted or mean_refuted:
        verdict = {"periodic_mean_suppression_branch": "refuted_in_fixture"}
    else:
        verdict = {"periodic_mean_suppression_branch": "unresolved"}

    fit_rank_names = [
        "future_input",
        "past_regressor",
        "output_design",
        "transition_design",
    ]
    metrics = {
        "seed_values": seeds.tolist(),
        "training_periods": periods,
        "training_angular_frequencies": angular_frequencies,
        "n4sid_estimator_source_sha256": estimator_hash,
        "periodic_mean": {
            "exact_period_samples": math.lcm(*periods),
            "construction": "steady periodic state solves (I-A^L)x[0] = sum_k A^(L-1-k) B u[k]; burn uses the same global schedule from its exact periodic phase",
            "true_mean_rms": true_mean_rms,
            "true_mean_nonzero_per_seed": true_mean_nonzero.tolist(),
            "main_fitted_mean_nrmse_per_seed": main_mean_nrmse.tolist(),
            "main_fitted_mean_nrmse_summary": {
                "mean": float(np.mean(main_mean_nrmse)),
                "min": float(np.min(main_mean_nrmse)),
                "max": float(np.max(main_mean_nrmse)),
            },
            "negative_control_mean_nrmse_per_seed": negative_mean_nrmse.tolist(),
            "main_minus_negative_control_mean_nrmse_per_seed": (
                main_mean_nrmse - negative_mean_nrmse
            ).tolist(),
            "main_mean_error_exceeds_negative_control_per_seed": (
                main_mean_nrmse > negative_mean_nrmse
            ).tolist(),
            "negative_control_attribution_threshold": mean_error_threshold,
            "negative_control_attribution_pass_per_seed": (
                negative_mean_nrmse < mean_error_threshold
            ).tolist(),
            "negative_control_acceptance_cutoff": "each D-only control mean NRMSE must be strictly below the registered main mean threshold for attribution",
            "negative_control_mean_nrmse_summary": {
                "mean": float(np.mean(negative_mean_nrmse)),
                "min": float(np.min(negative_mean_nrmse)),
                "max": float(np.max(negative_mean_nrmse)),
            },
            "negative_control_definition": _NEGATIVE_CONTROL_INTERPRETATION,
        },
        "similarity_invariant_dynamic_response": {
            "frequency_order": angular_frequencies,
            "true_response_real_imag": _complex_pair(true_frequency_response),
            "main_estimated_response_real_imag_per_seed": _complex_pair(main_frequency_response),
            "main_full_matrix_relative_frobenius_error_per_seed_and_frequency": main_frequency_relative_error.tolist(),
            "negative_control_true_response_real_imag": _complex_pair(negative_true_frequency_response),
            "negative_control_estimated_response_real_imag_per_seed": _complex_pair(negative_frequency_response),
            "negative_control_full_matrix_relative_frobenius_error_per_seed_and_frequency": negative_frequency_relative_error.tolist(),
            "active_input_index_for_each_frequency": list(range(len(periods))),
            "main_active_input_column_estimated_response_real_imag_per_seed": _complex_pair(main_active_frequency_response),
            "main_active_input_column_relative_error_per_seed_and_frequency": main_active_frequency_relative_error.tolist(),
            "negative_control_active_input_column_estimated_response_real_imag_per_seed": _complex_pair(negative_active_frequency_response),
            "negative_control_active_input_column_relative_error_per_seed_and_frequency": negative_active_frequency_relative_error.tolist(),
            "full_matrix_error_scope": "the full 2x2 transfer is reported, but only input 0 at period 37 and input 1 at period 83 are excited; off-frequency columns are not identified by this schedule",
        },
        "projection_and_state_phase_diagnostic": {
            "state_phase_cross_normalization": "normalized cross-moment ||S.T @ Phi||_F / (||S||_F * ||Phi||_F), not the fraction of state variance explained by phase; S is the actual routine's whitened past reconstruction at valid starts and Phi contains sin/cos phase columns for both frozen frequencies",
            "known_mean_projection_note": "the exact noiseless periodic mean is projected using the same future-input Gram/pseudoinverse; its residual under the observation-fitted regression is also reported separately",
            "state_phase_cross_projection_per_seed": main_projection["state_phase_cross_projection"].tolist(),
            "future_residual_input_orthogonality_per_seed": main_projection["future_residual_input_orthogonality"].tolist(),
            "known_mean_future_projection_residual_fraction_per_seed": main_projection["known_mean_future_projection_residual_fraction"].tolist(),
            "future_input_and_past_regressor_ranks_per_seed": projection_ranks.tolist(),
            "known_mean_residual_using_observation_fit_fraction_per_seed": main_projection[
                "known_mean_residual_using_observation_fit_fraction"
            ].tolist(),
            "rank_order": ["future_input", "past_regressor"],
        },
        "centered_output_covariance": {
            "stationary_covariance_formula": "C @ solve_discrete_lyapunov(A, Q) @ C.T + R; fitted covariance uses fitted A/C and Qhat/Rhat from G @ G.T, compared with the same formula under registered true A/C/Q/R",
            "true_stationary_covariance": true_stationary_covariance.tolist(),
            "main_fitted_stationary_covariance_per_seed": main_stationary_covariance.tolist(),
            "fitted_stationary_covariance_relative_frobenius_error_per_seed": main_stationary_covariance_relative_error.tolist(),
            "empirical_centered_covariance_per_seed": main_empirical_centered_covariance.tolist(),
            "empirical_centered_covariance_relative_frobenius_error_per_seed": empirical_covariance_relative_error.tolist(),
            "interpretation": "marginal stationary covariance comparison after separating the exact periodic mean; not a full forecast Energy Score and not automatically evidence of covariance absorption",
        },
        "rank_and_clipping": {
            "fitted_state_order": int(settings["state_order"]),
            "block_rows": int(settings["block_rows"]),
            "fit_rank_order": fit_rank_names,
            "main_fit_ranks_per_seed": np.asarray(arrays["main_fit_ranks"], dtype=np.int64).tolist(),
            "main_fit_singular_values_per_seed": np.asarray(arrays["main_fit_singular_values"], dtype=np.float64).tolist(),
            "negative_control_fit_ranks_per_seed": np.asarray(arrays["negative_fit_ranks"], dtype=np.int64).tolist(),
            "negative_control_fit_singular_values_per_seed": np.asarray(arrays["negative_fit_singular_values"], dtype=np.float64).tolist(),
            "main_fitted_spectral_radius_per_seed": main_radii.tolist(),
            "negative_control_fitted_spectral_radius_per_seed": negative_radii.tolist(),
            "clip_radius": _CLIP_RADIUS,
            "known_true_A_spectral_radius": true_a_radius,
            "known_true_A_is_below_clip": bool(true_a_radius < _CLIP_RADIUS),
            "main_fit_at_clip_per_seed": (main_radii >= _CLIP_RADIUS - clip_tolerance).tolist(),
            "negative_control_fit_at_clip_per_seed": (negative_radii >= _CLIP_RADIUS - clip_tolerance).tolist(),
            "rank_cutoff_note": "original pseudoinverses retain eigenvalues above machine epsilon times matrix dimension times maximum eigenvalue; unsupported directions are discarded",
        },
        "panel_summaries": {
            "main_mean_nrmse": _panel_summary(main_mean_nrmse),
            "negative_control_mean_nrmse": _panel_summary(negative_mean_nrmse),
            "main_full_transfer_error_by_frequency": _panel_summary(
                main_frequency_relative_error
            ),
            "negative_full_transfer_error_by_frequency": _panel_summary(
                negative_frequency_relative_error
            ),
            "main_active_transfer_error_by_frequency": _panel_summary(
                main_active_frequency_relative_error
            ),
            "negative_active_transfer_error_by_frequency": _panel_summary(
                negative_active_frequency_relative_error
            ),
            "fitted_stationary_covariance_relative_error": _panel_summary(
                main_stationary_covariance_relative_error
            ),
            "empirical_centered_covariance_relative_error": _panel_summary(
                empirical_covariance_relative_error
            ),
            "state_phase_cross_projection": _panel_summary(
                main_projection["state_phase_cross_projection"]
            ),
            "future_residual_input_orthogonality": _panel_summary(
                main_projection["future_residual_input_orthogonality"]
            ),
            "known_mean_projection_residual_fraction": _panel_summary(
                main_projection["known_mean_future_projection_residual_fraction"]
            ),
            "known_mean_residual_using_observation_fit_fraction": _panel_summary(
                main_projection["known_mean_residual_using_observation_fit_fraction"]
            ),
            "main_fitted_spectral_radius": _panel_summary(main_radii),
            "negative_control_fitted_spectral_radius": _panel_summary(negative_radii),
            "projection_ranks": _panel_summary(projection_ranks),
            "main_fit_ranks": _panel_summary(
                np.asarray(arrays["main_fit_ranks"], dtype=np.float64)
            ),
            "negative_control_fit_ranks": _panel_summary(
                np.asarray(arrays["negative_fit_ranks"], dtype=np.float64)
            ),
            "main_fit_singular_values_by_component": _panel_summary(
                np.asarray(arrays["main_fit_singular_values"], dtype=np.float64)
            ),
            "negative_control_fit_singular_values_by_component": _panel_summary(
                np.asarray(arrays["negative_fit_singular_values"], dtype=np.float64)
            ),
            "main_minus_negative_control_mean_nrmse": _panel_summary(
                main_mean_nrmse - negative_mean_nrmse
            ),
        },
        "registered_criteria": criteria,
    }
    derived = {
        "main_mean_nrmse": main_mean_nrmse,
        "main_projection_mean_residual_using_observation_fit_fraction": main_projection[
            "known_mean_residual_using_observation_fit_fraction"
        ],
        "negative_mean_nrmse": negative_mean_nrmse,
        "main_frequency_response": main_frequency_response,
        "negative_frequency_response": negative_frequency_response,
        "main_frequency_relative_error": main_frequency_relative_error,
        "main_active_frequency_response": main_active_frequency_response,
        "negative_active_frequency_response": negative_active_frequency_response,
        "main_active_frequency_relative_error": main_active_frequency_relative_error,
        "negative_active_frequency_relative_error": negative_active_frequency_relative_error,
        "negative_frequency_relative_error": negative_frequency_relative_error,
        "main_stationary_covariance": main_stationary_covariance,
        "main_stationary_covariance_relative_error": main_stationary_covariance_relative_error,
        "main_empirical_centered_covariance": main_empirical_centered_covariance,
        "empirical_covariance_relative_error": empirical_covariance_relative_error,
        "main_projection_state_phase_cross": main_projection["state_phase_cross_projection"],
        "main_projection_residual_input_orthogonality": main_projection["future_residual_input_orthogonality"],
        "main_projection_mean_residual_fraction": main_projection["known_mean_future_projection_residual_fraction"],
        "main_projection_ranks": projection_ranks,
        "main_fitted_spectral_radius": main_radii,
        "negative_fitted_spectral_radius": negative_radii,
    }
    return {"metrics": metrics, "criteria": criteria, "verdict": verdict}, derived


def _compare_values(saved: object, recomputed: object, path: str = "metrics") -> None:
    if isinstance(saved, dict) and isinstance(recomputed, dict):
        if saved.keys() != recomputed.keys():
            raise ValueError(f"recompute mismatch at {path}: keys differ")
        for key in saved:
            _compare_values(saved[key], recomputed[key], f"{path}.{key}")
        return
    if isinstance(saved, list) and isinstance(recomputed, list):
        if len(saved) != len(recomputed):
            raise ValueError(f"recompute mismatch at {path}: list lengths differ")
        for index, (left, right) in enumerate(zip(saved, recomputed)):
            _compare_values(left, right, f"{path}[{index}]")
        return
    if isinstance(saved, (int, float)) and isinstance(recomputed, (int, float)):
        if not np.isclose(float(saved), float(recomputed), rtol=1e-10, atol=1e-12):
            raise ValueError(f"recompute mismatch at {path}: {saved!r} != {recomputed!r}")
        return
    if saved != recomputed:
        raise ValueError(f"recompute mismatch at {path}: {saved!r} != {recomputed!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if args.round != 1:
        parser.error("only the registered round 1 is implemented")

    registration = load_registration("C03", args.round)
    estimator_hash = sha256_file(_P5_SOURCE)
    if args.recompute:
        saved_report, arrays = read_experiment("C03", args.round)
        recomputed, _ = _analyze(registration, arrays, estimator_hash)
        _compare_values(saved_report["metrics"], recomputed["metrics"])
        _compare_values(saved_report["criteria"], recomputed["criteria"], "criteria")
        _compare_values(saved_report["verdict"], recomputed["verdict"], "verdict")
        print(
            json.dumps(
                {
                    "card_id": "C03",
                    "round": args.round,
                    "recomputed_metrics": recomputed["metrics"],
                    "agreement": "saved metrics independently recomputed from saved observations and fitted matrices",
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    arrays = _generate_data(registration)
    result, derived = _analyze(registration, arrays, estimator_hash)
    arrays.update(derived)
    save_experiment("C03", args.round, result, arrays, source=__file__)


if __name__ == "__main__":
    main()

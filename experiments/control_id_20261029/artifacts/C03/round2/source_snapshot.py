"""C03 round-two phase-mean and bounded-rich-input remedies.

This is limited to the registered two-state synthetic fixture. It calls the
unchanged repository N4SID initializer and reports phase mean, centered
covariance, and rich-input response as separate branches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from c03 import (  # noqa: E402
    _control_schedule,
    _frequency_response,
    _stationary_output_covariance,
)
from experiment_io import ROOT, load_registration, read_experiment, save_experiment, sha256_file  # noqa: E402

_P5_SOURCE = ROOT / "tools" / "p5_a_estimator.py"
_P5_TOOLS_DIR = _P5_SOURCE.parent
if str(_P5_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_P5_TOOLS_DIR))
from p5_a_estimator import n4sid_initialization  # noqa: E402

_HASH_NAMES = (
    "round1_source_sha256",
    "initializer_source_sha256",
    "round1_arrays_sha256",
    "round1_result_sha256",
)
_MULTISINE_PERIODS = (17, 29, 53)
# The six phase values and equal 1/3 component amplitudes are frozen here because
# the registration specifies fixed-phase multisine inputs but not their values.
_MULTISINE_PHASES = np.asarray(
    ((0.17, 0.61, -0.42), (-0.29, 0.83, 0.37)), dtype=np.float64
)
_INPUT_BOUND = 1.0


def _round1_paths() -> dict[str, Path]:
    artifact_dir = SCRIPT_DIR / "artifacts" / "C03" / "round1"
    return {
        _HASH_NAMES[0]: SCRIPT_DIR / "c03.py",
        _HASH_NAMES[1]: _P5_SOURCE,
        _HASH_NAMES[2]: artifact_dir / "arrays.npz",
        _HASH_NAMES[3]: artifact_dir / "result.json",
    }


def _current_hashes() -> dict[str, str]:
    return {name: sha256_file(path) for name, path in _round1_paths().items()}


def _check_saved_hashes(saved: np.ndarray) -> dict[str, str]:
    values = np.asarray(saved).astype(str)
    if values.shape != (len(_HASH_NAMES),):
        raise ValueError("saved C03 source/data hash evidence has the wrong shape")
    recorded = dict(zip(_HASH_NAMES, values.tolist(), strict=True))
    if recorded != _current_hashes():
        raise ValueError("original C03 initializer source or round-one evidence changed")
    return recorded




def _stack_models(models: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    names = ("A", "B", "C", "D", "G")
    return {name: np.stack([np.asarray(model[name], dtype=np.float64) for model in models]) for name in names}


def _bounded_signals(rng: np.random.Generator, shape: tuple[int, ...], amplitude: np.ndarray | float) -> np.ndarray:
    signs = (2 * rng.integers(0, 2, size=shape, dtype=np.int8) - 1).astype(np.float64)
    return signs * amplitude


def _simulate_training_path(
    model: dict[str, np.ndarray],
    controls: np.ndarray,
    process_sigma: float,
    measurement_sigma: float,
    process_rng: np.random.Generator,
    measurement_rng: np.random.Generator,
) -> np.ndarray:
    state = np.zeros(model["A"].shape[0], dtype=np.float64)
    observations = np.empty((controls.shape[0], model["C"].shape[0]), dtype=np.float64)
    for time_index, control in enumerate(controls):
        # Match c03.py: y[t] is observed before the x[t+1] update.
        observations[time_index] = (
            model["C"] @ state
            + model["D"] @ control
            + measurement_rng.normal(0.0, measurement_sigma, size=model["C"].shape[0])
        )
        state = (
            model["A"] @ state
            + model["B"] @ control
            + process_rng.normal(0.0, process_sigma, size=model["A"].shape[0])
        )
    return observations


def _generate_rich_training_data(
    registration: dict, truth: dict[str, np.ndarray], target_rms: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["rich_seeds"], dtype=np.int64)
    burn = int(settings["burn"])
    train_length = int(settings["train_length"])
    path_count = int(settings["paths"])
    process_sigma = float(settings["process_sigma"])
    measurement_sigma = float(settings["measurement_sigma"])
    full_controls = np.empty((seeds.size, burn + train_length, truth["B"].shape[1]), dtype=np.float64)
    observations = np.empty(
        (seeds.size, path_count, train_length, truth["C"].shape[0]), dtype=np.float64
    )
    if np.any(target_rms > _INPUT_BOUND):
        raise ValueError("original per-channel RMS cannot be kept inside the declared [-1, 1] input range")

    for seed_index, seed in enumerate(seeds):
        control_seed, process_seed, measurement_seed = np.random.SeedSequence(int(seed)).spawn(3)
        control_rng = np.random.default_rng(control_seed)
        controls = _bounded_signals(
            control_rng, (burn + train_length, truth["B"].shape[1]), target_rms
        )
        full_controls[seed_index] = controls
        process_path_seeds = process_seed.spawn(path_count)
        measurement_path_seeds = measurement_seed.spawn(path_count)
        for path_index in range(path_count):
            full_observations = _simulate_training_path(
                truth,
                controls,
                process_sigma,
                measurement_sigma,
                np.random.default_rng(process_path_seeds[path_index]),
                np.random.default_rng(measurement_path_seeds[path_index]),
            )
            observations[seed_index, path_index] = full_observations[burn:]
    if np.any(np.abs(full_controls) > _INPUT_BOUND + 1e-14):
        raise ValueError("generated rich training input exceeds the declared synthetic input bound")
    return full_controls, observations


def _generate_validation_controls(registration: dict) -> np.ndarray:
    settings = registration["settings"]
    seeds = np.asarray(settings["validation_seeds"], dtype=np.int64)
    length = int(settings["validation_length"])
    family_names = list(settings["validation_families"])
    if family_names != ["new_multisine", "piecewise_constant_16", "bounded_rich"]:
        raise ValueError("C03 round-two validation family order differs from registration")
    time = np.arange(length, dtype=np.float64)
    validation = np.empty((seeds.size, len(family_names), length, 2), dtype=np.float64)
    for seed_index, seed in enumerate(seeds):
        multisine_seed, piecewise_seed, rich_seed = np.random.SeedSequence(int(seed)).spawn(3)
        del multisine_seed  # The declared multisine is deterministic with frozen phases.
        multisine = np.empty((length, 2), dtype=np.float64)
        for channel in range(2):
            components = []
            for component_index, period in enumerate(_MULTISINE_PERIODS):
                phase = _MULTISINE_PHASES[channel, component_index]
                angle = 2.0 * np.pi * time / period + phase
                components.append(np.sin(angle) if channel == 0 else np.cos(angle))
            multisine[:, channel] = np.sum(components, axis=0) / len(_MULTISINE_PERIODS)

        piecewise_rng = np.random.default_rng(piecewise_seed)
        segment_count = (length + 15) // 16
        segment_values = _bounded_signals(piecewise_rng, (segment_count, 2), _INPUT_BOUND)
        piecewise = np.repeat(segment_values, 16, axis=0)[:length]

        rich_rng = np.random.default_rng(rich_seed)
        bounded_rich = _bounded_signals(rich_rng, (length, 2), _INPUT_BOUND)
        validation[seed_index] = np.stack((multisine, piecewise, bounded_rich), axis=0)
    if np.any(np.abs(validation) > _INPUT_BOUND + 1e-14):
        raise ValueError("generated rich validation input exceeds the declared synthetic input bound")
    return validation


def _initial_evidence(registration: dict) -> dict[str, np.ndarray]:
    round1_registration = load_registration("C03", 1)
    round1_report, round1_arrays = read_experiment("C03", 1)
    paths = _round1_paths()
    hashes = _current_hashes()
    if round1_report["provenance"]["source_sha256"] != hashes[_HASH_NAMES[0]]:
        raise ValueError("C03 source no longer matches the round-one source snapshot hash")
    if round1_report["provenance"]["arrays_sha256"] != hashes[_HASH_NAMES[2]]:
        raise ValueError("C03 round-one arrays no longer match their saved provenance hash")
    if round1_report["metrics"]["n4sid_estimator_source_sha256"] != hashes[_HASH_NAMES[1]]:
        raise ValueError("N4SID initializer no longer matches its C03 round-one recorded hash")
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("a required C03 original source or round-one evidence file is missing")

    settings = registration["settings"]
    round1_settings = round1_registration["settings"]
    round1_seeds = np.asarray(round1_arrays["seeds"], dtype=np.int64)
    if not np.array_equal(round1_seeds, np.asarray(round1_settings["seeds"], dtype=np.int64)):
        raise ValueError("C03 round-one saved seeds differ from their original registration")
    for key in (
        "train_length",
        "paths",
        "burn",
        "state_order",
        "block_rows",
        "A",
        "B",
        "C",
        "D",
        "process_sigma",
        "measurement_sigma",
        "periods",
    ):
        if settings[key] != round1_settings[key]:
            raise ValueError(f"C03 round-two fixture setting {key} differs from round one")
    if int(settings["fit_source_round"]) != 1:
        raise ValueError("C03 round-two registration does not identify round one as its fit source")

    truth = {
        name: np.asarray(round1_arrays[f"true_{name}"], dtype=np.float64)
        for name in ("A", "B", "C", "D")
    }
    for name in ("A", "B", "C", "D"):
        if not np.array_equal(truth[name], np.asarray(settings[name], dtype=np.float64)):
            raise ValueError(f"round-one and round-two registered C03 fixture matrix {name} differs")
    periods = [int(value) for value in round1_settings["periods"]]
    original_controls = np.asarray(round1_arrays["controls"], dtype=np.float64)
    expected_controls = _control_schedule(
        np.arange(int(round1_settings["train_length"]), dtype=np.int64), periods
    )
    if not np.array_equal(original_controls, expected_controls):
        raise ValueError("saved C03 round-one controls do not match the frozen original schedule")
    target_rms = np.sqrt(np.mean(expected_controls * expected_controls, axis=0))
    full_rich_controls, rich_observations = _generate_rich_training_data(
        registration, truth, target_rms
    )
    validation_controls = _generate_validation_controls(registration)
    prior_hash_values = np.asarray([hashes[name] for name in _HASH_NAMES], dtype="U64")
    outcome = {"criteria": round1_report["criteria"], "verdict": round1_report["verdict"]}
    evidence: dict[str, np.ndarray] = {
        "round1_seeds": round1_seeds,
        "round1_controls": original_controls,
        "round1_main_observations": np.asarray(round1_arrays["main_observations"], dtype=np.float64),
        "round1_true_process_covariance": np.asarray(
            round1_arrays["true_process_covariance"], dtype=np.float64
        ),
        "round1_true_measurement_covariance": np.asarray(
            round1_arrays["true_measurement_covariance"], dtype=np.float64
        ),
        "round1_outcome_json": np.asarray(json.dumps(outcome, sort_keys=True), dtype="U4096"),
        "prior_hash_values": prior_hash_values,
        "rich_seeds": np.asarray(settings["rich_seeds"], dtype=np.int64),
        "rich_full_controls": full_rich_controls,
        "rich_training_observations": rich_observations,
        "validation_seeds": np.asarray(settings["validation_seeds"], dtype=np.int64),
        "validation_controls": validation_controls,
    }
    for name, value in truth.items():
        evidence[f"round1_true_{name}"] = value.copy()
    for name in ("A", "B", "C", "D", "G", "ranks", "singular_values"):
        evidence[f"round1_main_fit_{name}"] = np.asarray(
            round1_arrays[f"main_fit_{name}"]
        ).copy()
    return evidence


def _phase_design(controls: np.ndarray, periods: list[int]) -> np.ndarray:
    previous = np.vstack(
        (
            _control_schedule(np.asarray([-1], dtype=np.int64), periods),
            np.asarray(controls[:-1], dtype=np.float64),
        )
    )
    return np.column_stack((controls, previous))


def _phase_complete_response(
    model: dict[str, np.ndarray], periods: list[int], phases: list[float], length: int
) -> np.ndarray:
    """Steady response to sin(input 0) plus cos(input 1), with separate phases."""
    time = np.arange(length, dtype=np.float64)
    response = np.zeros((length, model["C"].shape[0]), dtype=np.float64)
    for channel, (period, phase) in enumerate(zip(periods, phases, strict=True)):
        frequency = 2.0 * np.pi / period
        transfer = _frequency_response(model, frequency)[:, channel]
        rotating_input = np.exp(1j * (frequency * time + phase))
        component = transfer[:, None] * rotating_input[None, :]
        response += (component.imag if channel == 0 else component.real).T
    return response


def _zero_initial_mean_response(model: dict[str, np.ndarray], controls: np.ndarray) -> np.ndarray:
    state = np.zeros(model["A"].shape[0], dtype=np.float64)
    output = np.empty((controls.shape[0], model["C"].shape[0]), dtype=np.float64)
    for time_index, control in enumerate(controls):
        # This is output-before-state-update, matching the original C03 generator.
        output[time_index] = model["C"] @ state + model["D"] @ control
        state = model["A"] @ state + model["B"] @ control
    return output


def _relative_nrmse(prediction: np.ndarray, target: np.ndarray) -> float | None:
    denominator = float(np.sqrt(np.mean(np.asarray(target, dtype=np.float64) ** 2)))
    if not np.isfinite(denominator) or denominator <= 0.0:
        return None
    value = float(
        np.sqrt(np.mean((np.asarray(prediction, dtype=np.float64) - target) ** 2))
        / denominator
    )
    return value if np.isfinite(value) else None


def _relative_frobenius(estimate: np.ndarray, target: np.ndarray) -> float | None:
    denominator = float(np.linalg.norm(target, ord="fro"))
    if not np.isfinite(denominator) or denominator <= 0.0:
        return None
    value = float(np.linalg.norm(estimate - target, ord="fro") / denominator)
    return value if np.isfinite(value) else None


def _matrix_json(values: np.ndarray, valid: np.ndarray) -> list[list[float | None]]:
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if values.shape != valid.shape or values.ndim != 2:
        raise ValueError("error values and validity mask must be matching matrices")
    return [
        [float(value) if is_valid and np.isfinite(value) else None
         for value, is_valid in zip(row, valid_row, strict=True)]
        for row, valid_row in zip(values, valid, strict=True)
    ]



def _analyze(
    registration: dict, arrays: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    settings = registration["settings"]
    periods = [int(value) for value in load_registration("C03", 1)["settings"]["periods"]]
    phases = [float(value) for value in settings["phase_validation_phases"]]
    phase_seeds = np.asarray(arrays["round1_seeds"], dtype=np.int64)
    phase_controls = np.asarray(arrays["round1_controls"], dtype=np.float64)
    phase_observations = np.asarray(arrays["round1_main_observations"], dtype=np.float64)
    true_model = {
        name: np.asarray(arrays[f"round1_true_{name}"], dtype=np.float64)
        for name in ("A", "B", "C", "D")
    }
    true_process = np.asarray(arrays["round1_true_process_covariance"], dtype=np.float64)
    true_measurement = np.asarray(arrays["round1_true_measurement_covariance"], dtype=np.float64)
    round1_fit = {
        name: np.asarray(arrays[f"round1_main_fit_{name}"], dtype=np.float64)
        for name in ("A", "B", "C", "D", "G")
    }
    rich_seeds = np.asarray(arrays["rich_seeds"], dtype=np.int64)
    rich_controls_full = np.asarray(arrays["rich_full_controls"], dtype=np.float64)
    rich_observations = np.asarray(arrays["rich_training_observations"], dtype=np.float64)
    validation_seeds = np.asarray(arrays["validation_seeds"], dtype=np.int64)
    validation_controls = np.asarray(arrays["validation_controls"], dtype=np.float64)
    recorded_hashes = _check_saved_hashes(np.asarray(arrays["prior_hash_values"]))
    round1_outcome = json.loads(str(np.asarray(arrays["round1_outcome_json"]).item()))

    if not np.array_equal(phase_seeds, np.asarray(load_registration("C03", 1)["settings"]["seeds"], dtype=np.int64)):
        raise ValueError("saved C03 phase-mean training seeds do not match round one")
    if not np.array_equal(rich_seeds, np.asarray(settings["rich_seeds"], dtype=np.int64)):
        raise ValueError("saved C03 rich-training seeds differ from registration")
    if not np.array_equal(validation_seeds, np.asarray(settings["validation_seeds"], dtype=np.int64)):
        raise ValueError("saved C03 validation seeds differ from registration")
    expected_phase_shape = (
        phase_seeds.size,
        int(load_registration("C03", 1)["settings"]["paths"]),
        int(load_registration("C03", 1)["settings"]["train_length"]),
        true_model["C"].shape[0],
    )
    if phase_observations.shape != expected_phase_shape:
        raise ValueError("saved C03 round-one observations have an inconsistent shape")
    if phase_controls.shape != (expected_phase_shape[2], true_model["B"].shape[1]):
        raise ValueError("saved C03 round-one controls have an inconsistent shape")
    if round1_fit["A"].shape[0] != phase_seeds.size:
        raise ValueError("saved original C03 fits do not align with round-one seeds")
    if rich_controls_full.shape != (
        rich_seeds.size,
        int(settings["burn"]) + int(settings["train_length"]),
        true_model["B"].shape[1],
    ):
        raise ValueError("saved C03 rich-training controls have an inconsistent shape")
    if rich_observations.shape != (
        rich_seeds.size,
        int(settings["paths"]),
        int(settings["train_length"]),
        true_model["C"].shape[0],
    ):
        raise ValueError("saved C03 rich-training observations have an inconsistent shape")
    if validation_controls.shape != (
        validation_seeds.size,
        len(settings["validation_families"]),
        int(settings["validation_length"]),
        true_model["B"].shape[1],
    ):
        raise ValueError("saved C03 validation controls have an inconsistent shape")
    if np.any(np.abs(rich_controls_full) > _INPUT_BOUND + 1e-14) or np.any(
        np.abs(validation_controls) > _INPUT_BOUND + 1e-14
    ):
        raise ValueError("saved C03 controls exceed the registered bounded synthetic input domain")

    # A: fit the phase-only mean on round-one ensemble means, then apply the
    # original initializer to centered observations with zero controls.
    phase_design = _phase_design(phase_controls, periods)
    phase_coefficients = np.empty(
        (phase_seeds.size, phase_design.shape[1], true_model["C"].shape[0]), dtype=np.float64
    )
    centered_training = np.empty_like(phase_observations)
    phase_fit_models: list[dict[str, np.ndarray]] = []
    zero_controls = np.zeros_like(phase_controls)
    for seed_index in range(phase_seeds.size):
        ensemble_mean = np.mean(phase_observations[seed_index], axis=0)
        coefficient, _, _, _ = np.linalg.lstsq(phase_design, ensemble_mean, rcond=None)
        phase_coefficients[seed_index] = coefficient
        fitted_mean = phase_design @ coefficient
        centered_training[seed_index] = phase_observations[seed_index] - fitted_mean[None, :, :]
        phase_fit_models.append(
            n4sid_initialization(
                centered_training[seed_index],
                zero_controls,
                state_order=int(settings["state_order"]),
                block_rows=int(settings["block_rows"]),
            )
        )
    phase_fit = _stack_models(phase_fit_models)

    phase_length = int(settings["phase_validation_length"])
    phase_validation_time = np.arange(-1, phase_length, dtype=np.float64)
    phase_controls_with_prehistory = np.column_stack(
        (
            np.sin(2.0 * np.pi * phase_validation_time / periods[0] + phases[0]),
            np.cos(2.0 * np.pi * phase_validation_time / periods[1] + phases[1]),
        )
    )
    phase_validation_design = np.column_stack(
        (phase_controls_with_prehistory[1:], phase_controls_with_prehistory[:-1])
    )
    phase_truth_response = _phase_complete_response(true_model, periods, phases, phase_length)
    phase_original_prediction = np.empty(
        (phase_seeds.size, phase_length, true_model["C"].shape[0]), dtype=np.float64
    )
    phase_repaired_prediction = np.empty_like(phase_original_prediction)
    phase_original_error = np.full(phase_seeds.size, np.nan, dtype=np.float64)
    phase_repaired_error = np.full(phase_seeds.size, np.nan, dtype=np.float64)
    phase_ratio = np.full(phase_seeds.size, np.nan, dtype=np.float64)
    phase_error_valid = np.zeros((phase_seeds.size, 3), dtype=bool)
    for seed_index in range(phase_seeds.size):
        original_model = {
            name: round1_fit[name][seed_index] for name in ("A", "B", "C", "D", "G")
        }
        phase_original_prediction[seed_index] = _phase_complete_response(
            original_model, periods, phases, phase_length
        )
        phase_repaired_prediction[seed_index] = (
            phase_validation_design @ phase_coefficients[seed_index]
        )
        original_error = _relative_nrmse(phase_original_prediction[seed_index], phase_truth_response)
        repaired_error = _relative_nrmse(phase_repaired_prediction[seed_index], phase_truth_response)
        if original_error is not None:
            phase_original_error[seed_index] = original_error
            phase_error_valid[seed_index, 0] = True
        if repaired_error is not None:
            phase_repaired_error[seed_index] = repaired_error
            phase_error_valid[seed_index, 1] = True
        if original_error is not None and repaired_error is not None and original_error > 0.0:
            phase_ratio[seed_index] = repaired_error / original_error
            phase_error_valid[seed_index, 2] = np.isfinite(phase_ratio[seed_index])

    # Covariance is evaluated after centering and is separate from the forced mean.
    true_stationary_covariance = _stationary_output_covariance(
        true_model["A"], true_model["C"], true_process, true_measurement
    )
    phase_fit_covariance = np.empty(
        (phase_seeds.size, true_model["C"].shape[0], true_model["C"].shape[0]),
        dtype=np.float64,
    )
    covariance_error = np.full(phase_seeds.size, np.nan, dtype=np.float64)
    covariance_valid = np.zeros(phase_seeds.size, dtype=bool)
    state_dimension = true_model["A"].shape[0]
    output_dimension = true_model["C"].shape[0]
    for seed_index in range(phase_seeds.size):
        residual_covariance = phase_fit["G"][seed_index] @ phase_fit["G"][seed_index].T
        residual_covariance = (residual_covariance + residual_covariance.T) * 0.5
        fitted_process = residual_covariance[:state_dimension, :state_dimension]
        fitted_measurement = residual_covariance[
            state_dimension:state_dimension + output_dimension,
            state_dimension:state_dimension + output_dimension,
        ]
        phase_fit_covariance[seed_index] = _stationary_output_covariance(
            phase_fit["A"][seed_index],
            phase_fit["C"][seed_index],
            fitted_process,
            fitted_measurement,
        )
        error = _relative_frobenius(phase_fit_covariance[seed_index], true_stationary_covariance)
        if error is not None:
            covariance_error[seed_index] = error
            covariance_valid[seed_index] = True

    # B: the new training inputs/observations are saved evidence; rerunning this
    # analysis fits only the same original N4SID method to those saved arrays.
    burn = int(settings["burn"])
    rich_train_controls = rich_controls_full[:, burn:, :]
    rich_models: list[dict[str, np.ndarray]] = []
    for seed_index in range(rich_seeds.size):
        rich_models.append(
            n4sid_initialization(
                rich_observations[seed_index],
                rich_train_controls[seed_index],
                state_order=int(settings["state_order"]),
                block_rows=int(settings["block_rows"]),
            )
        )
    rich_fit = _stack_models(rich_models)

    validation_family_names = list(settings["validation_families"])
    family_count = len(validation_family_names)
    validation_length = int(settings["validation_length"])
    rich_prediction = np.empty(
        (rich_seeds.size, family_count, validation_length, output_dimension), dtype=np.float64
    )
    original_prediction = np.empty_like(rich_prediction)
    truth_prediction = np.empty_like(rich_prediction)
    rich_error = np.full((rich_seeds.size, family_count), np.nan, dtype=np.float64)
    original_error = np.full_like(rich_error, np.nan)
    rich_error_valid = np.zeros_like(rich_error, dtype=bool)
    original_error_valid = np.zeros_like(rich_error, dtype=bool)
    for seed_index in range(rich_seeds.size):
        original_seed_index = seed_index % phase_seeds.size
        original_model = {
            name: round1_fit[name][original_seed_index] for name in ("A", "B", "C", "D", "G")
        }
        new_model = {name: rich_fit[name][seed_index] for name in ("A", "B", "C", "D", "G")}
        for family_index in range(family_count):
            controls = validation_controls[seed_index, family_index]
            truth_prediction[seed_index, family_index] = _zero_initial_mean_response(true_model, controls)
            original_prediction[seed_index, family_index] = _zero_initial_mean_response(original_model, controls)
            rich_prediction[seed_index, family_index] = _zero_initial_mean_response(new_model, controls)
            baseline = _relative_nrmse(original_prediction[seed_index, family_index], truth_prediction[seed_index, family_index])
            improved = _relative_nrmse(rich_prediction[seed_index, family_index], truth_prediction[seed_index, family_index])
            if baseline is not None:
                original_error[seed_index, family_index] = baseline
                original_error_valid[seed_index, family_index] = True
            if improved is not None:
                rich_error[seed_index, family_index] = improved
                rich_error_valid[seed_index, family_index] = True

    phase_mean_error_limit = float(registration["support_criteria"]["phase_repaired_mean_nrmse_lt"])
    phase_ratio_limit = float(registration["support_criteria"]["phase_repaired_to_original_mean_error_ratio_lt"])
    covariance_limit = float(registration["support_criteria"]["phase_centered_covariance_relative_error_lt"])
    rich_error_limit = float(registration["support_criteria"]["rich_mean_nrmse_lt_every_seed_family"])
    phase_mean_criterion = bool(
        np.all(phase_error_valid[:, 1] & (phase_repaired_error < phase_mean_error_limit))
    )
    phase_ratio_criterion = bool(
        np.all(phase_error_valid[:, 2] & (phase_ratio < phase_ratio_limit))
    )
    covariance_criterion = bool(np.all(covariance_valid & (covariance_error < covariance_limit)))
    rich_error_criterion = bool(
        np.all(rich_error_valid & (rich_error < rich_error_limit))
    )
    rich_improvement_criterion = bool(
        np.all(
            rich_error_valid
            & original_error_valid
            & (rich_error < original_error)
        )
    )
    criteria = {
        "phase_repaired_mean_nrmse_below_registered_limit_for_every_seed": phase_mean_criterion,
        "phase_repaired_to_original_mean_error_ratio_below_registered_limit_for_every_seed": phase_ratio_criterion,
        "phase_centered_covariance_relative_error_below_registered_limit_for_every_seed": covariance_criterion,
        "rich_input_mean_nrmse_below_registered_limit_for_every_seed_and_family": rich_error_criterion,
        "rich_input_mean_error_below_original_fit_for_every_seed_and_family": rich_improvement_criterion,
    }

    phase_refuted = bool(
        (np.all(phase_error_valid[:, 1] & (phase_repaired_error >= phase_mean_error_limit)))
        or (np.all(phase_error_valid[:, 2] & (phase_ratio >= phase_ratio_limit)))
    )
    covariance_refuted = bool(
        np.all(covariance_valid & (covariance_error >= covariance_limit))
    )
    rich_refuted = bool(
        np.all(rich_error_valid & (rich_error >= rich_error_limit))
        or np.all(
            rich_error_valid
            & original_error_valid
            & (rich_error >= original_error)
        )
    )

    def branch_status(supported: bool, refuted: bool) -> str:
        if supported:
            return "supported_in_fixture"
        if refuted:
            return "refuted_in_fixture"
        return "unresolved"

    verdict = {
        "phase_mean_transfer_branch": branch_status(
            phase_mean_criterion and phase_ratio_criterion, phase_refuted
        ),
        "centered_covariance_branch": branch_status(covariance_criterion, covariance_refuted),
        "rich_input_response_branch": branch_status(
            rich_error_criterion and rich_improvement_criterion, rich_refuted
        ),
    }

    original_radii = np.max(np.abs(np.linalg.eigvals(round1_fit["A"])), axis=1)
    phase_radii = np.max(np.abs(np.linalg.eigvals(phase_fit["A"])), axis=1)
    rich_radii = np.max(np.abs(np.linalg.eigvals(rich_fit["A"])), axis=1)
    metrics = {
        "phase_seed_values": phase_seeds.tolist(),
        "rich_seed_values": rich_seeds.tolist(),
        "validation_seed_values": validation_seeds.tolist(),
        "round1_outcome_preserved": round1_outcome,
        "input_hashes": recorded_hashes,
        "phase_mean_repair": {
            "mean_design": "OLS on the round-one ensemble mean with columns [u_t, u_(t-1)]; u[-1] is evaluated from the frozen periodic schedule; fit uses no true states, true matrices, or held-out phase outcomes",
            "centered_fit_controls": "all-zero controls passed to the unchanged original n4sid_initialization; state_order=2 and block_rows=12 from registration",
            "heldout_mean_predictor": "Apply training-only phase coefficients to fresh-phase [u_t,u_(t-1)] including the declared periodic prehistory at t=-1; the zero-control centered stochastic fit supplies covariance, not forced mean",
            "fresh_phase_convention": "input 0 is sin(2*pi*t/period_0 + phase_0); input 1 is cos(2*pi*t/period_1 + phase_1); exact truth and original fitted-model baselines use Im for sine and Re for cosine",
            "phases": phases,
            "nrmse_denominator": "RMS of exact true steady forced response over the two-channel phase-complete output",
            "original_mean_nrmse_per_seed": [float(v) if ok else None for v, ok in zip(phase_original_error, phase_error_valid[:, 0], strict=True)],
            "repaired_mean_nrmse_per_seed": [float(v) if ok else None for v, ok in zip(phase_repaired_error, phase_error_valid[:, 1], strict=True)],
            "repaired_to_original_error_ratio_per_seed": [float(v) if ok else None for v, ok in zip(phase_ratio, phase_error_valid[:, 2], strict=True)],
            "invalid_seed_count": int(np.sum(~np.all(phase_error_valid, axis=1))),
            "original_fit_spectral_radius_per_seed": original_radii.tolist(),
            "repaired_fit_spectral_radius_per_seed": phase_radii.tolist(),
        },
        "centered_covariance": {
            "formula": "C @ solve_discrete_lyapunov(A, Qhat) @ C.T + Rhat; Qhat/Rhat are the state/output diagonal blocks of G @ G.T from the centered-data fit",
            "true_stationary_covariance": true_stationary_covariance.tolist(),
            "phase_repaired_stationary_covariance_per_seed": phase_fit_covariance.tolist(),
            "relative_frobenius_error_per_seed": [float(v) if ok else None for v, ok in zip(covariance_error, covariance_valid, strict=True)],
            "invalid_seed_count": int(np.sum(~covariance_valid)),
            "interpretation": "marginal centered stationary output covariance only; not a full forecast Energy Score or causal attribution of the round-one score gap",
        },
        "rich_input_response": {
            "training_control_formula": "independent Rademacher signs at each frame/channel times the original frozen-control per-channel RMS, shared across all eight paths; exact per-channel RMS and bounded by [-1,1]",
            "training_initialization": "true state mean starts at zero at the beginning of the 256-frame burn-in; all outputs are output-before-state-update; discard burn-in before the registered fit",
            "noise_streams": "per rich seed, controls, process noise, and measurement noise use separate SeedSequence children; process and measurement streams also spawn distinct children per path",
            "multisine_formula": "per channel, average three sinusoids (input 0) or cosines (input 1) at periods 17, 29, 53; component amplitude 1/3; frozen phases are recorded in source; absolute input is bounded by 1",
            "multisine_phases_by_channel_and_period_order_17_29_53": _MULTISINE_PHASES.tolist(),
            "piecewise_formula": "independent channel signs in {-1,+1}, switched every 16 frames; validation-seed stream; bounded by 1",
            "bounded_rich_formula": "independent per-frame/channel signs in {-1,+1}; separate validation-seed stream; bounded by 1",
            "validation_family_order": validation_family_names,
            "validation_initialization": "both fitted-model and true mean state start at zero; output-before-state-update; no future validation observations are generated or used",
            "rich_fit_mean_nrmse_per_seed_family": _matrix_json(rich_error, rich_error_valid),
            "original_round1_fit_mean_nrmse_on_same_families_per_seed": _matrix_json(original_error, original_error_valid),
            "fit_pairing_by_panel_index": [
                {
                    "rich_fit_seed": int(rich_seeds[index]),
                    "original_round1_fit_seed": int(phase_seeds[index % phase_seeds.size]),
                    "validation_seed": int(validation_seeds[index]),
                }
                for index in range(rich_seeds.size)
            ],
            "invalid_rich_cell_count": int(np.size(rich_error_valid) - np.count_nonzero(rich_error_valid)),
            "invalid_original_fit_cell_count": int(np.size(original_error_valid) - np.count_nonzero(original_error_valid)),
            "rich_fit_spectral_radius_per_seed": rich_radii.tolist(),
        },
        "class_limitations": "Only the registered two-state linear synthetic plant and finite seed/frequency/family panels are evaluated. The fixed-order original N4SID initializer retains its own rank cutoffs and spectral-radius clipping. No general 21D, biological, historical Energy Score attribution, or arbitrary-control guarantee is established.",
    }
    derived = {
        "phase_mean_coefficients": phase_coefficients,
        "phase_validation_controls_with_prehistory": phase_controls_with_prehistory,
        "phase_validation_design": phase_validation_design,
        "phase_centered_training_observations": centered_training,
        **{f"phase_fit_{name}": value for name, value in phase_fit.items()},
        "phase_true_steady_response": phase_truth_response,
        "phase_original_steady_prediction": phase_original_prediction,
        "phase_repaired_steady_prediction": phase_repaired_prediction,
        "phase_original_mean_nrmse": phase_original_error,
        "phase_repaired_mean_nrmse": phase_repaired_error,
        "phase_repaired_to_original_error_ratio": phase_ratio,
        "phase_mean_valid": phase_error_valid,
        "true_stationary_centered_covariance": true_stationary_covariance,
        "phase_repaired_stationary_covariance": phase_fit_covariance,
        "phase_covariance_relative_frobenius_error": covariance_error,
        "phase_covariance_valid": covariance_valid,
        "rich_training_controls_after_burn": rich_train_controls,
        **{f"rich_fit_{name}": value for name, value in rich_fit.items()},
        "rich_validation_target_means": truth_prediction,
        "rich_validation_original_predictions": original_prediction,
        "rich_validation_predictions": rich_prediction,
        "rich_validation_original_nrmse": original_error,
        "rich_validation_nrmse": rich_error,
        "rich_validation_original_nrmse_valid": original_error_valid,
        "rich_validation_nrmse_valid": rich_error_valid,
        "phase_original_spectral_radius": original_radii,
        "phase_repaired_spectral_radius": phase_radii,
        "rich_fit_spectral_radius": rich_radii,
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
    if isinstance(saved, (int, float)) and not isinstance(saved, bool) and isinstance(recomputed, (int, float)) and not isinstance(recomputed, bool):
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
    if args.round != 2:
        parser.error("only the registered round 2 is implemented")

    registration = load_registration("C03", args.round)
    if args.recompute:
        saved_report, arrays = read_experiment("C03", args.round)
        recomputed, derived = _analyze(registration, arrays)
        _compare_values(saved_report["metrics"], recomputed["metrics"])
        _compare_values(saved_report["criteria"], recomputed["criteria"], "criteria")
        _compare_values(saved_report["verdict"], recomputed["verdict"], "verdict")
        for key, value in derived.items():
            if key not in arrays or not np.allclose(
                np.asarray(arrays[key]), np.asarray(value), rtol=1e-12, atol=1e-14, equal_nan=True
            ):
                raise ValueError(f"recompute mismatch in saved evidence array {key}")
        print(
            json.dumps(
                {
                    "card_id": "C03",
                    "round": args.round,
                    "recomputed_metrics": recomputed["metrics"],
                    "agreement": "phase, covariance, and rich-input metrics independently recomputed from saved observations, controls, and fitted evidence",
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    arrays = _initial_evidence(registration)
    result, derived = _analyze(registration, arrays)
    arrays.update(derived)
    save_experiment("C03", args.round, result, arrays, source=__file__)


if __name__ == "__main__":
    main()

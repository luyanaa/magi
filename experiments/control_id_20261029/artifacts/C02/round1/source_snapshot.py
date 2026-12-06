"""C02: finite-FIR excitation and identifiability counterexample.

The model class is exactly a stable, finite eight-tap MIMO FIR with known input
and exogenous output noise; it is not a general state-space or biological plant.
Rank-deficient fixed-tone least squares has non-unique tap coefficients (NumPy's
minimum-norm solution is only one representative), while full-rank rich-control
design makes every declared FIR coefficient identifiable up to finite-sample noise.
There is no pole clipping in this FIR experiment. All forecast errors target
the known noiseless FIR response.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from experiment_io import load_registration, read_experiment, save_experiment

# Frozen, nonzero causal FIR taps: lag x input x output.
_TAPS = np.array(
    [
        [[0.34, -0.12, 0.21], [0.18, 0.27, -0.16]],
        [[0.22, 0.16, -0.09], [-0.13, 0.19, 0.24]],
        [[-0.17, 0.11, 0.26], [0.23, -0.18, 0.14]],
        [[0.12, -0.24, 0.17], [0.16, 0.08, -0.21]],
        [[0.19, 0.13, -0.15], [-0.11, 0.22, 0.09]],
        [[-0.14, 0.18, 0.12], [0.25, -0.10, 0.16]],
        [[0.09, -0.16, 0.23], [-0.20, 0.14, 0.11]],
        [[0.15, 0.07, -0.19], [0.10, -0.23, 0.20]],
    ],
    dtype=np.float64,
)
_VALIDATION_FAMILIES = (
    "same_schedule",
    "fresh_phases",
    "unseen_spectral_mix_a",
    "unseen_spectral_mix_b",
    "bounded_rich",
)


def _schedule(length: int, periods: list[int] | tuple[int, int], phases=(0.0, 0.0)) -> np.ndarray:
    time = np.arange(length, dtype=np.float64)
    return np.column_stack(
        (
            np.sin(2.0 * np.pi * time / periods[0] + phases[0]),
            np.cos(2.0 * np.pi * time / periods[1] + phases[1]),
        )
    )


def _normalize_rms(values: np.ndarray, target_rms: np.ndarray) -> np.ndarray:
    observed_rms = np.sqrt(np.mean(values * values, axis=-2, keepdims=True))
    if np.any(observed_rms == 0.0):
        raise ValueError("cannot RMS-normalize a zero input channel")
    return values * (target_rms / observed_rms)


def _design_matrix(inputs: np.ndarray, taps: int) -> np.ndarray:
    time_indices = np.arange(taps - 1, inputs.shape[0], dtype=np.int64)
    return np.column_stack([inputs[time_indices - lag] for lag in range(taps)])


def _fir_response(inputs: np.ndarray, taps: np.ndarray) -> np.ndarray:
    length = inputs.shape[0]
    result = np.zeros((length, taps.shape[2]), dtype=np.float64)
    for lag in range(taps.shape[0]):
        result[lag:] += inputs[: length - lag] @ taps[lag]
    return result


def _make_validation_inputs(
    length: int,
    periods: list[int],
    target_rms: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    time = np.arange(length, dtype=np.float64)
    first = _schedule(length, periods)
    fresh = _schedule(length, periods, phases=(0.73, -1.11))

    mix_a = np.column_stack(
        (
            np.sin(2.0 * np.pi * time / 53.0)
            + 0.37 * np.sin(2.0 * np.pi * time / 71.0 + 0.41),
            np.cos(2.0 * np.pi * time / 71.0)
            + 0.31 * np.sin(2.0 * np.pi * time / 53.0 - 0.29),
        )
    )
    mix_b = np.column_stack(
        (
            np.sin(2.0 * np.pi * time / 29.0 + 0.22)
            + 0.43 * np.cos(2.0 * np.pi * time / 61.0),
            np.cos(2.0 * np.pi * time / 61.0 - 0.48)
            + 0.28 * np.sin(2.0 * np.pi * time / 29.0),
        )
    )
    mix_a = _normalize_rms(mix_a, target_rms)
    mix_b = _normalize_rms(mix_b, target_rms)
    rich = _normalize_rms(rng.uniform(-1.0, 1.0, size=(length, 2)), target_rms)
    return np.stack((first, fresh, mix_a, mix_b, rich), axis=0)


def _generate_data(registration: dict) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    input_count = int(settings["inputs"])
    output_count = int(settings["outputs"])
    taps = int(settings["taps"])
    train_length = int(settings["train_length"])
    test_length = int(settings["test_length"])
    periods = [int(value) for value in settings["frozen_periods"]]
    noise_sigma = float(settings["noise_sigma"])
    if input_count != 2 or output_count != 3 or taps != _TAPS.shape[0]:
        raise ValueError("registered C02 dimensions do not match the frozen FIR source")

    path_count = max(int(value) for value in settings["training_paths"])
    training_inputs = np.empty(
        (seeds.size, 2, path_count, train_length, input_count), dtype=np.float64
    )
    training_observed = np.empty(
        (seeds.size, 2, path_count, train_length, output_count), dtype=np.float64
    )
    validation_inputs = np.empty(
        (seeds.size, len(_VALIDATION_FAMILIES), test_length, input_count), dtype=np.float64
    )

    for seed_index, seed in enumerate(seeds):
        control_seed, fixed_noise_seed, rich_noise_seed, validation_seed = (
            np.random.SeedSequence(int(seed)).spawn(4)
        )
        control_rng = np.random.default_rng(control_seed)
        fixed_noise_rng = np.random.default_rng(fixed_noise_seed)
        rich_noise_rng = np.random.default_rng(rich_noise_seed)
        validation_rng = np.random.default_rng(validation_seed)

        fixed = _schedule(train_length, periods)
        target_rms = np.sqrt(np.mean(fixed * fixed, axis=0))
        training_inputs[seed_index, 0] = np.broadcast_to(
            fixed, (path_count, train_length, input_count)
        )
        rich = _normalize_rms(
            control_rng.uniform(-1.0, 1.0, size=(path_count, train_length, input_count)),
            target_rms,
        )
        training_inputs[seed_index, 1] = rich

        for excitation_index, noise_rng in enumerate((fixed_noise_rng, rich_noise_rng)):
            for path_index in range(path_count):
                mean = _fir_response(
                    training_inputs[seed_index, excitation_index, path_index], _TAPS
                )
                noise = noise_rng.normal(
                    0.0, noise_sigma, size=(train_length, output_count)
                )
                training_observed[seed_index, excitation_index, path_index] = mean + noise

        validation_inputs[seed_index] = _make_validation_inputs(
            test_length, periods, target_rms, validation_rng
        )

    return {
        "seeds": seeds,
        "taps": _TAPS.copy(),
        "training_inputs": training_inputs,
        "training_observed": training_observed,
        "validation_inputs": validation_inputs,
    }


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64) ** 2)))


def _nrmse(predicted: np.ndarray, target: np.ndarray) -> float:
    denominator = _rms(target)
    if denominator == 0.0:
        raise ValueError("known noiseless response has zero RMS")
    return _rms(predicted - target) / denominator


def _relative_response(response: np.ndarray, target: np.ndarray) -> float:
    denominator = _rms(target)
    if denominator == 0.0:
        raise ValueError("known noiseless response has zero RMS")
    return _rms(response) / denominator


def _analyze(
    registration: dict, arrays: dict[str, np.ndarray]
) -> tuple[dict, dict[str, np.ndarray]]:
    settings = registration["settings"]
    path_counts = [int(value) for value in settings["training_paths"]]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    training_inputs = np.asarray(arrays["training_inputs"], dtype=np.float64)
    training_observed = np.asarray(arrays["training_observed"], dtype=np.float64)
    validation_inputs = np.asarray(arrays["validation_inputs"], dtype=np.float64)
    taps = np.asarray(arrays["taps"], dtype=np.float64)
    expected_shape = (
        seeds.size,
        2,
        max(path_counts),
        int(settings["train_length"]),
        int(settings["inputs"]),
    )
    if training_inputs.shape != expected_shape:
        raise ValueError("saved C02 training-input shape is inconsistent with registration")
    if training_observed.shape[:-1] != expected_shape[:-1]:
        raise ValueError("saved C02 output shape is inconsistent with registration")
    if validation_inputs.shape != (
        seeds.size,
        len(_VALIDATION_FAMILIES),
        int(settings["test_length"]),
        int(settings["inputs"]),
    ):
        raise ValueError("saved C02 validation-input shape is inconsistent with source")

    path_count_dimension = len(path_counts)
    coefficient_count = taps.shape[0] * taps.shape[1]
    family_count = validation_inputs.shape[1]
    fit_coefficients = np.empty(
        (seeds.size, 2, path_count_dimension, coefficient_count, taps.shape[2]),
        dtype=np.float64,
    )
    fit_ranks = np.empty((seeds.size, 2, path_count_dimension), dtype=np.int64)
    fit_singular_values = np.empty(
        (seeds.size, 2, path_count_dimension, coefficient_count), dtype=np.float64
    )
    train_errors = np.empty((seeds.size, 2, path_count_dimension), dtype=np.float64)
    validation_errors = np.empty(
        (seeds.size, 2, path_count_dimension, family_count), dtype=np.float64
    )
    null_vectors = np.empty((seeds.size, coefficient_count), dtype=np.float64)
    null_ranks = np.empty(seeds.size, dtype=np.int64)
    null_training_relative = np.empty(seeds.size, dtype=np.float64)
    null_new_relative_by_family = np.empty(
        (seeds.size, family_count - 1), dtype=np.float64
    )

    for seed_index in range(seeds.size):
        validation_targets = [
            _fir_response(validation_inputs[seed_index, family], taps)[taps.shape[0] - 1 :]
            for family in range(family_count)
        ]
        validation_designs = [
            _design_matrix(validation_inputs[seed_index, family], taps.shape[0])
            for family in range(family_count)
        ]

        for excitation_index in range(2):
            for path_configuration, path_count in enumerate(path_counts):
                designs = []
                observed_targets = []
                clean_targets = []
                for path_index in range(path_count):
                    inputs = training_inputs[seed_index, excitation_index, path_index]
                    designs.append(_design_matrix(inputs, taps.shape[0]))
                    observed_targets.append(
                        training_observed[seed_index, excitation_index, path_index, taps.shape[0] - 1 :]
                    )
                    clean_targets.append(
                        _fir_response(inputs, taps)[taps.shape[0] - 1 :]
                    )
                design = np.concatenate(designs, axis=0)
                observed = np.concatenate(observed_targets, axis=0)
                clean = np.concatenate(clean_targets, axis=0)
                coefficients, _, rank, singular_values = np.linalg.lstsq(
                    design, observed, rcond=None
                )
                fit_coefficients[seed_index, excitation_index, path_configuration] = coefficients
                fit_ranks[seed_index, excitation_index, path_configuration] = int(rank)
                fit_singular_values[seed_index, excitation_index, path_configuration] = singular_values
                train_errors[seed_index, excitation_index, path_configuration] = _nrmse(
                    design @ coefficients, clean
                )
                for family in range(family_count):
                    validation_errors[
                        seed_index, excitation_index, path_configuration, family
                    ] = _nrmse(
                        validation_designs[family] @ coefficients,
                        validation_targets[family],
                    )

        fixed_designs = [
            _design_matrix(training_inputs[seed_index, 0, path], taps.shape[0])
            for path in range(max(path_counts))
        ]
        fixed_design = np.concatenate(fixed_designs, axis=0)
        fixed_clean = np.concatenate(
            [
                _fir_response(training_inputs[seed_index, 0, path], taps)[taps.shape[0] - 1 :]
                for path in range(max(path_counts))
            ],
            axis=0,
        )
        _, _, right = np.linalg.svd(fixed_design, full_matrices=False)
        fixed_rank = int(np.linalg.matrix_rank(fixed_design))
        if fixed_rank >= coefficient_count:
            raise RuntimeError("registered fixed-tone design unexpectedly has no FIR nullspace")
        null_direction = right[fixed_rank].copy()
        null_direction /= np.linalg.norm(null_direction)
        null_vectors[seed_index] = null_direction
        null_ranks[seed_index] = fixed_rank

        perturbation = np.zeros((coefficient_count, taps.shape[2]), dtype=np.float64)
        perturbation[:, 0] = null_direction
        null_training_relative[seed_index] = _relative_response(
            fixed_design @ perturbation, fixed_clean
        )
        for family in range(1, family_count):
            null_new_relative_by_family[seed_index, family - 1] = _relative_response(
                validation_designs[family] @ perturbation,
                validation_targets[family],
            )
    # Fresh phase is a same-spectral-support check; the preregistered unseen-spectrum
    # gate uses both off-frequency mixtures and bounded-rich controls only.
    primary_unseen_family_indices = list(range(2, family_count))
    unseen_errors = validation_errors[:, :, :, primary_unseen_family_indices]
    null_new_response = np.sqrt(np.mean(null_new_relative_by_family**2, axis=1))
    criteria_settings = registration["support_criteria"]
    criteria = {
        "fixed_rank_at_most_registered_max": bool(
            np.all(fit_ranks[:, 0, :] <= int(criteria_settings["fixed_rank_max"]))
        ),
        "rich_rank_equals_registered": bool(
            np.all(fit_ranks[:, 1, :] == int(criteria_settings["rich_rank"]))
        ),
        "null_training_relative_response_below_registered_limit": bool(
            np.all(null_training_relative < float(criteria_settings["null_training_relative_response_lt"]))
        ),
        "null_new_input_relative_response_above_registered_limit": bool(
            np.all(null_new_response > float(criteria_settings["null_new_response_gt"]))
        ),
        "rich_8_path_primary_unseen_spectrum_nrmse_below_registered_limit_for_every_seed_and_family": bool(
            np.all(
                unseen_errors[:, 1, 1, :]
                < float(criteria_settings["rich_unseen_nrmse_lt"])
            )
        ),
        "fixed_8_path_primary_unseen_spectrum_nrmse_above_registered_limit_for_every_seed_and_family": bool(
            np.all(
                unseen_errors[:, 0, 1, :]
                > float(criteria_settings["fixed_unseen_nrmse_gt"])
            )
        ),
    }
    structural_supported = all(
        criteria[key]
        for key in (
            "fixed_rank_at_most_registered_max",
            "rich_rank_equals_registered",
            "null_training_relative_response_below_registered_limit",
            "null_new_input_relative_response_above_registered_limit",
        )
    )
    structural_refuted = any(
        (
            np.all(fit_ranks[:, 0, :] > int(criteria_settings["fixed_rank_max"])),
            np.all(fit_ranks[:, 1, :] != int(criteria_settings["rich_rank"])),
            np.all(
                null_training_relative
                >= float(criteria_settings["null_training_relative_response_lt"])
            ),
            np.all(null_new_response <= float(criteria_settings["null_new_response_gt"])),
        )
    )
    rich_unseen = unseen_errors[:, 1, 1, :]
    fixed_unseen = unseen_errors[:, 0, 1, :]
    empirical_supported = (
        criteria[
            "rich_8_path_primary_unseen_spectrum_nrmse_below_registered_limit_for_every_seed_and_family"
        ]
        and criteria[
            "fixed_8_path_primary_unseen_spectrum_nrmse_above_registered_limit_for_every_seed_and_family"
        ]
    )
    empirical_refuted = bool(
        np.all(rich_unseen >= float(criteria_settings["rich_unseen_nrmse_lt"]))
        or np.all(fixed_unseen <= float(criteria_settings["fixed_unseen_nrmse_gt"]))
    )

    def branch_status(supported: bool, refuted: bool) -> str:
        if supported:
            return "supported_in_fixture"
        if refuted:
            return "refuted_in_fixture"
        return "unresolved"

    verdict = {
        "structural_rank_nullspace_branch": branch_status(
            structural_supported, structural_refuted
        ),
        "finite_panel_prediction_error_branch": branch_status(
            empirical_supported, empirical_refuted
        ),
    }

    metrics = {
        "seed_values": seeds.tolist(),
        "validation_family_order": list(_VALIDATION_FAMILIES),
        "primary_unseen_spectrum_family_order": [
            _VALIDATION_FAMILIES[index] for index in range(2, len(_VALIDATION_FAMILIES))
        ],
        "training_nrmse_against_known_noiseless_mean": {
            "excitation_order": ["fixed_two_tone", "bounded_rich"],
            "path_count_order": path_counts,
            "per_seed": train_errors.tolist(),
            "mean_by_excitation_and_path_count": np.mean(train_errors, axis=0).tolist(),
            "range_by_excitation_and_path_count": [
                [
                    [float(np.min(train_errors[:, excitation, path])), float(np.max(train_errors[:, excitation, path]))]
                    for path in range(path_count_dimension)
                ]
                for excitation in range(2)
            ],
        },
        "validation_nrmse_against_known_noiseless_mean": {
            "excitation_order": ["fixed_two_tone", "bounded_rich"],
            "path_count_order": path_counts,
            "family_order": list(_VALIDATION_FAMILIES),
            "per_seed": validation_errors.tolist(),
            "mean_by_excitation_path_count_and_family": np.mean(validation_errors, axis=0).tolist(),
            "range_by_excitation_path_count_and_family": [
                [
                    [
                        [
                            float(np.min(validation_errors[:, excitation, path, family])),
                            float(np.max(validation_errors[:, excitation, path, family])),
                        ]
                        for family in range(family_count)
                    ]
                    for path in range(path_count_dimension)
                ]
                for excitation in range(2)
            ],
        },
        "design_rank": {
            "excitation_order": ["fixed_two_tone", "bounded_rich"],
            "path_count_order": path_counts,
            "per_seed": fit_ranks.tolist(),
        },
        "design_singular_values": {
            "excitation_order": ["fixed_two_tone", "bounded_rich"],
            "path_count_order": path_counts,
            "per_seed": fit_singular_values.tolist(),
        },
        "nullspace_witness": {
            "relative_response_normalization": "RMS null-perturbation output divided by RMS true noiseless output on the same inputs",
            "per_seed_training_relative_response": null_training_relative.tolist(),
            "training_relative_response_summary": {
                "mean": float(np.mean(null_training_relative)),
                "min": float(np.min(null_training_relative)),
                "max": float(np.max(null_training_relative)),
            },
            "new_input_relative_response_summary": {
                "per_seed": null_new_response.tolist(),
                "mean": float(np.mean(null_new_response)),
                "min": float(np.min(null_new_response)),
                "max": float(np.max(null_new_response)),
            },
            "new_input_relative_response_mean_by_family": np.mean(
                null_new_relative_by_family, axis=0
            ).tolist(),
            "new_input_relative_response_range_by_family": [
                [
                    float(np.min(null_new_relative_by_family[:, family])),
                    float(np.max(null_new_relative_by_family[:, family])),
                ]
                for family in range(family_count - 1)
            ],
            "per_seed_new_input_relative_response_by_family": null_new_relative_by_family.tolist(),
            "new_input_family_order": list(_VALIDATION_FAMILIES[1:]),
            "new_input_relative_response_rms_across_all_new_families": np.sqrt(
                np.mean(null_new_relative_by_family**2, axis=1)
            ).tolist(),
            "per_seed_fixed_design_rank": null_ranks.tolist(),
            "coefficient_vector_norm": float(np.linalg.norm(null_vectors[0])),
        },
        "registered_criteria": criteria,
        "error_target": "known noiseless finite-FIR mean response; never a realized noisy path",
        "fixed_design_scope": "rank-deficient lagged-input regression; tap vectors are non-unique and lstsq returns one minimum-norm representative",
    }
    derived = {
        "fit_coefficients": fit_coefficients,
        "fit_ranks": fit_ranks,
        "fit_singular_values": fit_singular_values,
        "nullspace_vectors": null_vectors,
        "nullspace_ranks": null_ranks,
        "nullspace_training_relative_response": null_training_relative,
        "nullspace_new_relative_response_by_family": null_new_relative_by_family,
        "training_nrmse": train_errors,
        "validation_nrmse": validation_errors,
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

    registration = load_registration("C02", args.round)
    if args.recompute:
        saved_report, arrays = read_experiment("C02", args.round)
        recomputed, _ = _analyze(registration, arrays)
        _compare_values(saved_report["metrics"], recomputed["metrics"])
        _compare_values(saved_report["criteria"], recomputed["criteria"], "criteria")
        _compare_values(saved_report["verdict"], recomputed["verdict"], "verdict")
        print(
            json.dumps(
                {
                    "card_id": "C02",
                    "round": args.round,
                    "recomputed_metrics": recomputed["metrics"],
                    "agreement": "saved metrics independently recomputed from saved inputs and observations",
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    arrays = _generate_data(registration)
    result, derived = _analyze(registration, arrays)
    arrays.update(derived)
    save_experiment("C02", args.round, result, arrays, source=__file__)


if __name__ == "__main__":
    main()

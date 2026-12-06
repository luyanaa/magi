"""C05 round 2: train-only identity alignment with an explicit missing-map refusal."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from experiment_io import load_registration, read_experiment, save_experiment
from resident_metadata import capture_resident_metadata, validate_snapshot


# Exact operator and observation-noise scale frozen in the original C05 synthetic
# fixture. Rows are physical outputs; columns are physical input targets.
SYNTHETIC_NOISE_SIGMA = 0.01
SYNTHETIC_OPERATOR = np.asarray(
    [
        [0.82, 0.13, -0.21, 0.08],
        [-0.17, 0.71, 0.19, -0.11],
        [0.24, -0.16, 0.76, 0.12],
        [-0.09, 0.22, -0.14, 0.68],
    ],
    dtype=np.float64,
)
_CONDITION_NAMES = ("common_permutation", "independent_permutations")


def _simulate_synthetic(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    target_count = int(settings["targets"])
    output_count = int(settings["outputs"])
    train_subjects = int(settings["train_subjects"])
    test_subjects = int(settings["test_subjects"])
    subject_count = train_subjects + test_subjects
    length = int(settings["length_per_subject"])
    missing_test_index = int(settings["missing_map_test_subject_index"])
    if target_count != output_count or target_count != SYNTHETIC_OPERATOR.shape[0]:
        raise ValueError("C05 round-two fixture requires the registered fixed 4x4 operator")
    if not 0 <= missing_test_index < test_subjects:
        raise ValueError("registered missing-map test subject index is out of range")

    physical_action_indices = np.empty(
        (seeds.size, subject_count, length), dtype=np.int64
    )
    local_action_indices = np.empty(
        (seeds.size, 2, subject_count, length), dtype=np.int64
    )
    physical_output_noise = np.empty(
        (seeds.size, subject_count, length, output_count), dtype=np.float64
    )
    input_maps = np.empty(
        (seeds.size, 2, subject_count, target_count), dtype=np.int64
    )
    output_maps = np.empty_like(input_maps)
    observed_local_outputs = np.empty(
        (seeds.size, 2, subject_count, length, output_count), dtype=np.float64
    )
    conditional_mean_local_outputs = np.empty_like(observed_local_outputs)

    for seed_index, seed in enumerate(seeds):
        action_seed, noise_seed, map_seed = np.random.SeedSequence(int(seed)).spawn(3)
        action_rng = np.random.default_rng(action_seed)
        noise_rng = np.random.default_rng(noise_seed)
        map_rng = np.random.default_rng(map_seed)
        physical_actions = action_rng.integers(
            0, target_count, size=(subject_count, length), dtype=np.int64
        )
        noise = noise_rng.normal(
            0.0, SYNTHETIC_NOISE_SIGMA,
            size=(subject_count, length, output_count),
        )
        physical_action_indices[seed_index] = physical_actions
        physical_output_noise[seed_index] = noise

        common_map = map_rng.permutation(target_count)
        input_maps[seed_index, 0] = common_map
        output_maps[seed_index, 0] = common_map
        for subject_index in range(subject_count):
            local_map = map_rng.permutation(target_count)
            input_maps[seed_index, 1, subject_index] = local_map
            output_maps[seed_index, 1, subject_index] = local_map

        physical_means = np.eye(target_count, dtype=np.float64)[physical_actions] @ (
            SYNTHETIC_OPERATOR.T
        )
        physical_observations = physical_means + noise
        for condition_index in range(2):
            for subject_index in range(subject_count):
                input_map = input_maps[seed_index, condition_index, subject_index]
                output_map = output_maps[seed_index, condition_index, subject_index]
                local_action_indices[seed_index, condition_index, subject_index] = (
                    np.argsort(input_map)[physical_actions[subject_index]]
                )
                conditional_mean_local_outputs[
                    seed_index, condition_index, subject_index
                ] = physical_means[subject_index][:, output_map]
                observed_local_outputs[seed_index, condition_index, subject_index] = (
                    physical_observations[subject_index][:, output_map]
                )

    # This is the only map view used by the prespecified missing-map sensitivity
    # branch. -1 denotes unavailable map metadata, never a physical identity.
    provided_input_maps_missing = input_maps[:, 1].copy()
    provided_output_maps_missing = output_maps[:, 1].copy()
    missing_subject = train_subjects + missing_test_index
    provided_input_maps_missing[:, missing_subject] = -1
    provided_output_maps_missing[:, missing_subject] = -1

    return {
        "seeds": seeds,
        "physical_action_indices": physical_action_indices,
        "local_action_indices": local_action_indices,
        "physical_output_noise": physical_output_noise,
        "input_maps": input_maps,
        "output_maps": output_maps,
        "provided_input_maps_missing_condition": provided_input_maps_missing,
        "provided_output_maps_missing_condition": provided_output_maps_missing,
        "observed_local_outputs": observed_local_outputs,
        "conditional_mean_local_outputs": conditional_mean_local_outputs,
        "physical_operator": SYNTHETIC_OPERATOR.copy(),
        "synthetic_noise_sigma": np.asarray(SYNTHETIC_NOISE_SIGMA, dtype=np.float64),
        "missing_map_test_subject_index": np.asarray(missing_test_index, dtype=np.int64),
    }


def _score_nrmse(prediction: np.ndarray, reference: np.ndarray) -> tuple[float | None, str]:
    scale = float(np.sqrt(np.mean((reference - reference.mean(axis=0)) ** 2)))
    if not np.isfinite(scale) or scale <= 0.0:
        return None, "invalid_noiseless_conditional_mean_scale"
    value = float(np.sqrt(np.mean((prediction - reference) ** 2)) / scale)
    if not np.isfinite(value):
        return None, "nonfinite_nrmse"
    return value, "ok"


def _fit_operator(inputs: np.ndarray, outputs: np.ndarray) -> tuple[np.ndarray | None, int, str]:
    if inputs.ndim != 2 or outputs.ndim != 2 or inputs.shape[0] != outputs.shape[0]:
        return None, 0, "invalid_training_matrix_shape"
    if inputs.shape[0] == 0 or inputs.shape[1] == 0:
        return None, 0, "empty_training_design"
    coefficients, _, rank, _ = np.linalg.lstsq(inputs, outputs, rcond=None)
    rank = int(rank)
    if rank < inputs.shape[1]:
        return None, rank, "rank_deficient_training_design"
    if not np.isfinite(coefficients).all():
        return None, rank, "nonfinite_training_coefficients"
    return coefficients, rank, "ok"


def _summary(values: list[float | None]) -> dict[str, Any]:
    if not values or any(value is None for value in values):
        return {
            "status": "incomplete_invalid_or_missing_values",
            "valid_count": sum(value is not None for value in values),
            "expected_count": len(values),
            "mean": None,
            "min": None,
            "max": None,
        }
    finite = np.asarray(values, dtype=np.float64)
    return {
        "status": "complete",
        "valid_count": int(finite.size),
        "expected_count": int(finite.size),
        "mean": float(finite.mean()),
        "min": float(finite.min()),
        "max": float(finite.max()),
    }


def _criterion_all(
    values: list[float | None], threshold: float, *, relation: str
) -> dict[str, Any]:
    if not values or any(value is None for value in values):
        return {"status": "incomplete_invalid_or_missing_values", "all_seeds": None}
    if relation == "gt":
        passed = all(value > threshold for value in values if value is not None)
    elif relation == "lt":
        passed = all(value < threshold for value in values if value is not None)
    else:
        raise ValueError(f"unsupported criterion relation: {relation}")
    return {"status": "evaluated", "all_seeds": bool(passed)}


def _synthetic_metrics(
    arrays: dict[str, np.ndarray], registration: dict[str, Any]
) -> dict[str, Any]:
    settings = registration["settings"]
    thresholds = registration["support_criteria"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    physical_actions = np.asarray(arrays["physical_action_indices"], dtype=np.int64)
    local_actions = np.asarray(arrays["local_action_indices"], dtype=np.int64)
    observed = np.asarray(arrays["observed_local_outputs"], dtype=np.float64)
    conditional_means = np.asarray(
        arrays["conditional_mean_local_outputs"], dtype=np.float64
    )
    input_maps = np.asarray(arrays["input_maps"], dtype=np.int64)
    output_maps = np.asarray(arrays["output_maps"], dtype=np.int64)
    provided_input_maps = np.asarray(
        arrays["provided_input_maps_missing_condition"], dtype=np.int64
    )
    provided_output_maps = np.asarray(
        arrays["provided_output_maps_missing_condition"], dtype=np.int64
    )
    operator = np.asarray(arrays["physical_operator"], dtype=np.float64)
    noise_sigma = float(np.asarray(arrays["synthetic_noise_sigma"]).item())
    target_count = int(settings["targets"])
    output_count = int(settings["outputs"])
    train_subjects = int(settings["train_subjects"])
    test_subjects = int(settings["test_subjects"])
    subject_count = train_subjects + test_subjects
    length = int(settings["length_per_subject"])
    missing_test_index = int(settings["missing_map_test_subject_index"])
    saved_missing_index = int(np.asarray(arrays["missing_map_test_subject_index"]).item())

    expected_map_shape = (seeds.size, 2, subject_count, target_count)
    expected_output_shape = (
        seeds.size, 2, subject_count, length, output_count
    )
    if input_maps.shape != expected_map_shape or output_maps.shape != expected_map_shape:
        raise ValueError("saved C05 maps have the wrong shape")
    if not np.array_equal(input_maps, output_maps):
        raise ValueError("input and output maps must be identical within each subject")
    if local_actions.shape != (seeds.size, 2, subject_count, length):
        raise ValueError("saved C05 local action inputs have the wrong shape")
    if physical_actions.shape != (seeds.size, subject_count, length):
        raise ValueError("saved C05 physical actions have the wrong shape")
    if observed.shape != expected_output_shape or conditional_means.shape != expected_output_shape:
        raise ValueError("saved C05 output evidence has the wrong shape")
    if provided_input_maps.shape != (seeds.size, subject_count, target_count):
        raise ValueError("saved C05 missing-map input availability has the wrong shape")
    if provided_output_maps.shape != (seeds.size, subject_count, output_count):
        raise ValueError("saved C05 missing-map output availability has the wrong shape")
    if saved_missing_index != missing_test_index or not 0 <= missing_test_index < test_subjects:
        raise ValueError("saved C05 missing-map index differs from registration")
    if not np.array_equal(operator, SYNTHETIC_OPERATOR):
        raise ValueError("saved C05 physical operator differs from the frozen fixture")
    if not np.isfinite(observed).all() or not np.isfinite(conditional_means).all():
        raise ValueError("saved C05 output evidence contains nonfinite values")

    identity = np.eye(target_count, dtype=np.float64)
    local_input_matrices = identity[local_actions]
    pooled_operators: list[list[list[list[float]] | None]] = []
    aligned_operators: list[list[list[float]] | None] = []
    pooled_fit_statuses: list[list[dict[str, Any]]] = []
    aligned_fit_statuses: list[dict[str, Any]] = []
    naive_errors = [[[] for _ in range(test_subjects)] for _ in range(seeds.size)]
    common_errors = [[[] for _ in range(test_subjects)] for _ in range(seeds.size)]
    aligned_errors = [[[] for _ in range(test_subjects)] for _ in range(seeds.size)]
    naive_observed_errors = [[[] for _ in range(test_subjects)] for _ in range(seeds.size)]
    common_observed_errors = [[[] for _ in range(test_subjects)] for _ in range(seeds.size)]
    aligned_observed_errors = [[[] for _ in range(test_subjects)] for _ in range(seeds.size)]
    missing_errors: list[list[float | None]] = []
    missing_observed_errors: list[list[float | None]] = []
    missing_statuses: list[list[dict[str, Any]]] = []
    missing_coverage: list[float] = []

    for seed_index in range(seeds.size):
        seed_pooled: list[list[list[float]] | None] = []
        seed_fit_status: list[dict[str, Any]] = []
        for condition_index in range(2):
            train_x_local = np.concatenate([
                local_input_matrices[seed_index, condition_index, subject_index]
                for subject_index in range(train_subjects)
            ], axis=0)
            train_y_local = np.concatenate([
                observed[seed_index, condition_index, subject_index]
                for subject_index in range(train_subjects)
            ], axis=0)
            pooled_fit, pooled_rank, pooled_status = _fit_operator(
                train_x_local, train_y_local
            )
            seed_pooled.append(
                pooled_fit.tolist() if pooled_fit is not None else None
            )
            seed_fit_status.append({
                "condition": _CONDITION_NAMES[condition_index],
                "status": pooled_status,
                "rank": pooled_rank,
            })
            if pooled_fit is not None:
                for test_offset in range(test_subjects):
                    subject_index = train_subjects + test_offset
                    local_x = local_input_matrices[
                        seed_index, condition_index, subject_index
                    ]
                    prediction = local_x @ pooled_fit
                    reference = conditional_means[
                        seed_index, condition_index, subject_index
                    ]
                    noisy_reference = observed[
                        seed_index, condition_index, subject_index
                    ]
                    error, status = _score_nrmse(prediction, reference)
                    noisy_error, noisy_status = _score_nrmse(
                        prediction, noisy_reference
                    )
                    if condition_index == 0:
                        common_errors[seed_index][test_offset].append((error, status))
                        common_observed_errors[seed_index][test_offset].append(
                            (noisy_error, noisy_status)
                        )
                    else:
                        naive_errors[seed_index][test_offset].append((error, status))
                        naive_observed_errors[seed_index][test_offset].append(
                            (noisy_error, noisy_status)
                        )

        # Invert the GIVEN training maps in both input and output coordinates,
        # then estimate the shared physical operator using training subjects only.
        aligned_train_x_parts: list[np.ndarray] = []
        aligned_train_y_parts: list[np.ndarray] = []
        for subject_index in range(train_subjects):
            input_map = input_maps[seed_index, 1, subject_index]
            output_map = output_maps[seed_index, 1, subject_index]
            if not np.array_equal(np.sort(input_map), np.arange(target_count)):
                raise ValueError("saved C05 input identity map is not a permutation")
            if not np.array_equal(np.sort(output_map), np.arange(output_count)):
                raise ValueError("saved C05 output identity map is not a permutation")
            inverse_input = np.argsort(input_map)
            inverse_output = np.argsort(output_map)
            aligned_train_x_parts.append(
                local_input_matrices[seed_index, 1, subject_index][:, inverse_input]
            )
            aligned_train_y_parts.append(
                observed[seed_index, 1, subject_index][:, inverse_output]
            )
        aligned_train_x = np.concatenate(aligned_train_x_parts, axis=0)
        aligned_train_y = np.concatenate(aligned_train_y_parts, axis=0)
        aligned_fit, aligned_rank, aligned_status = _fit_operator(
            aligned_train_x, aligned_train_y
        )
        aligned_operators.append(
            aligned_fit.tolist() if aligned_fit is not None else None
        )
        aligned_fit_statuses.append({"status": aligned_status, "rank": aligned_rank})
        if aligned_fit is not None:
            for test_offset in range(test_subjects):
                subject_index = train_subjects + test_offset
                input_map = input_maps[seed_index, 1, subject_index]
                output_map = output_maps[seed_index, 1, subject_index]
                if not np.array_equal(np.sort(input_map), np.arange(target_count)):
                    raise ValueError("saved held-out C05 input map is not a permutation")
                if not np.array_equal(np.sort(output_map), np.arange(output_count)):
                    raise ValueError("saved held-out C05 output map is not a permutation")
                physical_x = local_input_matrices[
                    seed_index, 1, subject_index
                ][:, np.argsort(input_map)]
                prediction = (physical_x @ aligned_fit)[:, output_map]
                reference = conditional_means[seed_index, 1, subject_index]
                noisy_reference = observed[seed_index, 1, subject_index]
                error, status = _score_nrmse(prediction, reference)
                noisy_error, noisy_status = _score_nrmse(prediction, noisy_reference)
                aligned_errors[seed_index][test_offset].append((error, status))
                aligned_observed_errors[seed_index][test_offset].append(
                    (noisy_error, noisy_status)
                )

        # The missing-map branch reads only the masked map view. It skips the
        # withheld subject before retrieving its map, input, or target output.
        seed_missing_errors: list[float | None] = []
        seed_missing_noisy_errors: list[float | None] = []
        seed_missing_statuses: list[dict[str, Any]] = []
        scored_count = 0
        for test_offset in range(test_subjects):
            subject_index = train_subjects + test_offset
            if test_offset == missing_test_index:
                if not (
                    np.all(provided_input_maps[seed_index, subject_index] == -1)
                    and np.all(provided_output_maps[seed_index, subject_index] == -1)
                ):
                    raise ValueError("withheld C05 maps must be unavailable sentinels")
                seed_missing_errors.append(None)
                seed_missing_noisy_errors.append(None)
                seed_missing_statuses.append({
                    "test_subject_index": test_offset,
                    "prediction_status": "refused_missing_input_and_output_maps",
                    "prediction_created": False,
                    "scored": False,
                    "nrmse": None,
                    "noisy_observed_nrmse": None,
                })
                continue

            input_map = provided_input_maps[seed_index, subject_index]
            output_map = provided_output_maps[seed_index, subject_index]
            if np.any(input_map < 0) or np.any(output_map < 0):
                raise ValueError("available C05 test subject unexpectedly lacks a map")
            if aligned_fit is None:
                seed_missing_errors.append(None)
                seed_missing_noisy_errors.append(None)
                seed_missing_statuses.append({
                    "test_subject_index": test_offset,
                    "prediction_status": "unavailable_due_to_invalid_training_fit",
                    "prediction_created": False,
                    "scored": False,
                    "nrmse": None,
                    "noisy_observed_nrmse": None,
                })
                continue
            physical_x = local_input_matrices[
                seed_index, 1, subject_index
            ][:, np.argsort(input_map)]
            prediction = (physical_x @ aligned_fit)[:, output_map]
            reference = conditional_means[seed_index, 1, subject_index]
            noisy_reference = observed[seed_index, 1, subject_index]
            error, status = _score_nrmse(prediction, reference)
            noisy_error, noisy_status = _score_nrmse(prediction, noisy_reference)
            seed_missing_errors.append(error)
            seed_missing_noisy_errors.append(noisy_error)
            seed_missing_statuses.append({
                "test_subject_index": test_offset,
                "prediction_status": status,
                "prediction_created": status == "ok",
                "scored": status == "ok",
                "nrmse": error,
                "noisy_observed_nrmse": noisy_error,
                "noisy_observed_status": noisy_status,
            })
            if status == "ok":
                scored_count += 1
        missing_errors.append(seed_missing_errors)
        missing_observed_errors.append(seed_missing_noisy_errors)
        missing_statuses.append(seed_missing_statuses)
        missing_coverage.append(scored_count / test_subjects)
        pooled_operators.append(seed_pooled)
        pooled_fit_statuses.append(seed_fit_status)

    def _one_value(records: list[tuple[float | None, str]]) -> float | None:
        return records[0][0] if len(records) == 1 else None

    common_by_seed: list[float | None] = []
    naive_by_seed: list[float | None] = []
    aligned_by_seed: list[float | None] = []
    common_observed_by_seed: list[float | None] = []
    naive_observed_by_seed: list[float | None] = []
    aligned_observed_by_seed: list[float | None] = []
    missing_by_seed: list[float | None] = []
    missing_observed_by_seed: list[float | None] = []
    for seed_index in range(seeds.size):
        common_values = [
            _one_value(common_errors[seed_index][offset])
            for offset in range(test_subjects)
        ]
        naive_values = [
            _one_value(naive_errors[seed_index][offset])
            for offset in range(test_subjects)
        ]
        aligned_values = [
            _one_value(aligned_errors[seed_index][offset])
            for offset in range(test_subjects)
        ]
        common_noisy = [
            _one_value(common_observed_errors[seed_index][offset])
            for offset in range(test_subjects)
        ]
        naive_noisy = [
            _one_value(naive_observed_errors[seed_index][offset])
            for offset in range(test_subjects)
        ]
        aligned_noisy = [
            _one_value(aligned_observed_errors[seed_index][offset])
            for offset in range(test_subjects)
        ]
        common_by_seed.append(
            float(np.mean(common_values))
            if all(value is not None for value in common_values) else None
        )
        naive_by_seed.append(
            float(np.mean(naive_values))
            if all(value is not None for value in naive_values) else None
        )
        aligned_by_seed.append(
            float(np.mean(aligned_values))
            if all(value is not None for value in aligned_values) else None
        )
        common_observed_by_seed.append(
            float(np.mean(common_noisy))
            if all(value is not None for value in common_noisy) else None
        )
        naive_observed_by_seed.append(
            float(np.mean(naive_noisy))
            if all(value is not None for value in naive_noisy) else None
        )
        aligned_observed_by_seed.append(
            float(np.mean(aligned_noisy))
            if all(value is not None for value in aligned_noisy) else None
        )
        scored_missing = [
            value for offset, value in enumerate(missing_errors[seed_index])
            if offset != missing_test_index
        ]
        scored_missing_noisy = [
            value for offset, value in enumerate(missing_observed_errors[seed_index])
            if offset != missing_test_index
        ]
        missing_by_seed.append(
            float(np.mean(scored_missing))
            if scored_missing and all(value is not None for value in scored_missing) else None
        )
        missing_observed_by_seed.append(
            float(np.mean(scored_missing_noisy))
            if scored_missing_noisy and all(
                value is not None for value in scored_missing_noisy
            ) else None
        )

    naive_limit = float(thresholds["permuted_naive_nrmse_gt"])
    aligned_limit = float(thresholds["aligned_nrmse_lt"])
    common_limit = float(thresholds["common_permutation_nrmse_lt"])
    target_coverage = float(thresholds["missing_map_coverage"])
    coverage_criterion = {
        "status": "evaluated" if missing_coverage else "incomplete",
        "all_seeds": bool(missing_coverage) and all(
            np.isclose(value, target_coverage, rtol=0.0, atol=1e-12)
            for value in missing_coverage
        ),
    }
    missing_refusal = {
        "status": "evaluated" if missing_statuses else "incomplete",
        "all_seeds": bool(missing_statuses) and all(
            statuses[missing_test_index]["prediction_status"]
            == "refused_missing_input_and_output_maps"
            and statuses[missing_test_index]["prediction_created"] is False
            and statuses[missing_test_index]["scored"] is False
            and statuses[missing_test_index]["nrmse"] is None
            for statuses in missing_statuses
        ),
    }

    return {
        "seed_values": seeds.tolist(),
        "condition_order": list(_CONDITION_NAMES),
        "physical_operator_output_by_input": operator.tolist(),
        "synthetic_noise_sigma": noise_sigma,
        "input_definition": "Independent exogenous one-hot target actions per subject; action, output-noise, and map streams use independent SeedSequence children.",
        "map_convention": "Each map gives physical identity at a local coordinate. Input and output maps are identical within every subject; the common control shares one permutation across subjects, while the independent condition draws per-subject permutations.",
        "alignment_method": "Fit a shared physical input-by-output operator by OLS after inverse-permuting training inputs and noisy outputs with GIVEN training maps; remap held-out predictions with GIVEN maps only, never held-out outcomes.",
        "primary_target": "Noiseless conditional mean; per subject RMSE divided by the RMS of centered noiseless outputs, averaged across held-out subjects within seed.",
        "secondary_target": "Noisy held-out observed outputs, scored with the same conditional-mean scale; not used for support criteria.",
        "fit_uses_training_subjects_only": True,
        "heldout_outcomes_used_for_fit_or_alignment": False,
        "pooled_operator_estimates_input_by_output_by_seed_condition": pooled_operators,
        "aligned_physical_operator_estimates_input_by_output_by_seed": aligned_operators,
        "pooled_fit_status_by_seed_condition": pooled_fit_statuses,
        "aligned_fit_status_by_seed": aligned_fit_statuses,
        "held_out_noiseless_mean_nrmse_by_seed_and_condition": {
            "common_permutation": [
                [_one_value(common_errors[s][offset]) for offset in range(test_subjects)]
                for s in range(seeds.size)
            ],
            "independent_permutations_naive_pooling": [
                [_one_value(naive_errors[s][offset]) for offset in range(test_subjects)]
                for s in range(seeds.size)
            ],
            "independent_permutations_given_map_alignment": [
                [_one_value(aligned_errors[s][offset]) for offset in range(test_subjects)]
                for s in range(seeds.size)
            ],
        },
        "held_out_noisy_observed_nrmse_by_seed_and_condition": {
            "common_permutation": [
                [_one_value(common_observed_errors[s][offset])
                 for offset in range(test_subjects)]
                for s in range(seeds.size)
            ],
            "independent_permutations_naive_pooling": [
                [_one_value(naive_observed_errors[s][offset])
                 for offset in range(test_subjects)]
                for s in range(seeds.size)
            ],
            "independent_permutations_given_map_alignment": [
                [_one_value(aligned_observed_errors[s][offset])
                 for offset in range(test_subjects)]
                for s in range(seeds.size)
            ],
        },
        "common_permutation_nrmse_by_seed": common_by_seed,
        "independent_permutation_naive_nrmse_by_seed": naive_by_seed,
        "independent_permutation_aligned_nrmse_by_seed": aligned_by_seed,
        "common_permutation_nrmse_mean_and_range": _summary(common_by_seed),
        "independent_permutation_naive_nrmse_mean_and_range": _summary(naive_by_seed),
        "independent_permutation_aligned_nrmse_mean_and_range": _summary(aligned_by_seed),
        "held_out_noisy_observed_nrmse_mean_by_seed": {
            "common_permutation": common_observed_by_seed,
            "independent_permutations_naive_pooling": naive_observed_by_seed,
            "independent_permutations_given_map_alignment": aligned_observed_by_seed,
        },
        "missing_map_condition": {
            "withheld_heldout_subject_index": missing_test_index,
            "withheld_maps": ["input", "output"],
            "unavailable_map_sentinel": -1,
            "unavailable_subject_prediction": {
                "status": "refused_missing_input_and_output_maps",
                "prediction": None,
                "prediction_created": False,
                "scored": False,
            },
            "scored_heldout_subject_indices_by_seed": [
                [offset for offset in range(test_subjects)
                 if offset != missing_test_index]
                for _ in range(seeds.size)
            ],
            "scored_subject_nrmse_by_seed": missing_errors,
            "scored_subject_noisy_observed_nrmse_by_seed": missing_observed_errors,
            "scoring_status_by_seed_and_subject": missing_statuses,
            "scored_prediction_coverage_by_seed": missing_coverage,
            "available_map_coverage": float((test_subjects - 1) / test_subjects),
            "mean_scored_subject_nrmse_by_seed": missing_by_seed,
            "mean_scored_subject_noisy_observed_nrmse_by_seed": missing_observed_by_seed,
            "mean_scored_subject_nrmse_summary": _summary(missing_by_seed),
        },
        "criteria": {
            "permuted_naive_nrmse_gt_registered_limit_for_every_seed":
                _criterion_all(naive_by_seed, naive_limit, relation="gt"),
            "aligned_nrmse_lt_registered_limit_for_every_seed":
                _criterion_all(aligned_by_seed, aligned_limit, relation="lt"),
            "common_permutation_nrmse_lt_registered_limit_for_every_seed":
                _criterion_all(common_by_seed, common_limit, relation="lt"),
            "missing_map_coverage_matches_registered_fraction_for_every_seed":
                coverage_criterion,
            "missing_map_prediction_refused_for_every_seed": missing_refusal,
        },
    }


def _metadata_summary(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": snapshot["sample_id"],
        "selection": snapshot["selection"],
        "is_full_corpus_payload_audit": snapshot["is_full_corpus_payload_audit"],
        "complete_payload_audit_status": snapshot["complete_payload_audit_status"],
        "text_limit_bytes": snapshot["text_limit_bytes"],
        "residency_policy": snapshot["residency_policy"],
        "sources": [
            {
                "logical_name": record["logical_name"],
                "path": record["path"],
                "status": record["status"],
                "bytes": record.get("bytes"),
                "allocated_blocks": record.get("allocated_blocks"),
                "raw_flags": record.get("raw_flags"),
                "sha256": record.get("sha256"),
                "error_type": record.get("error_type"),
                "errno": record.get("errno"),
            }
            for record in snapshot["sources"]
        ],
        "export_inventory_status": snapshot["export_inventory_status"],
        "top_level_export_entry_names": snapshot["top_level_export_entry_names"],
        "filename_candidates_only": snapshot["filename_candidates_only"],
        "capture_implementation_sha256": snapshot["capture_implementation_sha256"],
        "scope": snapshot["scope"],
    }


def _metrics(
    arrays: dict[str, np.ndarray],
    registration: dict[str, Any],
    metadata_snapshot: dict[str, Any],
) -> dict[str, Any]:
    return {
        "synthetic_identity_transfer": _synthetic_metrics(arrays, registration),
        "resident_metadata_capture": _metadata_summary(metadata_snapshot),
        "real_evidence_scope": {
            "full_corpus_payload_audit": "paused_missing_locally_available_payloads",
            "canonical_identity_mapping": "paused_missing_independently_verified_mapping",
            "inference_from_source_label_strings": "not_permitted",
        },
    }


def _assert_close(saved: Any, recomputed: Any, path: str = "metrics") -> None:
    if isinstance(recomputed, dict):
        if not isinstance(saved, dict) or saved.keys() != recomputed.keys():
            raise ValueError(f"saved {path} structure does not match recomputed metrics")
        for key, value in recomputed.items():
            _assert_close(saved[key], value, f"{path}.{key}")
    elif isinstance(recomputed, list):
        if not isinstance(saved, list) or len(saved) != len(recomputed):
            raise ValueError(f"saved {path} list does not match recomputed metrics")
        for index, (saved_value, value) in enumerate(zip(saved, recomputed)):
            _assert_close(saved_value, value, f"{path}[{index}]")
    elif isinstance(recomputed, bool) or isinstance(recomputed, str) or recomputed is None:
        if saved != recomputed:
            raise ValueError(f"saved {path} differs from recomputed value")
    elif isinstance(recomputed, (int, float)):
        if not np.isclose(float(saved), float(recomputed), rtol=1e-12, atol=1e-14):
            raise ValueError(f"saved {path} differs from recomputed value")
    else:
        raise TypeError(f"unsupported metric value at {path}: {type(recomputed).__name__}")


def _synthetic_verdict(
    metrics: dict[str, Any], registration: dict[str, Any]
) -> str:
    criteria = metrics["criteria"]
    primary = criteria[
        "permuted_naive_nrmse_gt_registered_limit_for_every_seed"
    ]
    aligned = criteria["aligned_nrmse_lt_registered_limit_for_every_seed"]
    if primary["status"] != "evaluated" or aligned["status"] != "evaluated":
        return "unresolved"
    if primary["all_seeds"] and aligned["all_seeds"]:
        return "supported_in_fixture"
    thresholds = registration["support_criteria"]
    naive = metrics["independent_permutation_naive_nrmse_by_seed"]
    aligned_values = metrics["independent_permutation_aligned_nrmse_by_seed"]
    if (
        naive and all(value is not None for value in naive)
        and all(value <= float(thresholds["permuted_naive_nrmse_gt"]) for value in naive)
    ):
        return "refuted_in_fixture"
    if (
        aligned_values and all(value is not None for value in aligned_values)
        and all(value >= float(thresholds["aligned_nrmse_lt"]) for value in aligned_values)
    ):
        return "refuted_in_fixture"
    return "unresolved"


def _verdict(metrics: dict[str, Any], registration: dict[str, Any]) -> dict[str, str]:
    synthetic = metrics["synthetic_identity_transfer"]
    common_control = synthetic["criteria"][
        "common_permutation_nrmse_lt_registered_limit_for_every_seed"
    ]
    missing_criteria = synthetic["criteria"]
    if (
        common_control["status"] == "evaluated"
        and common_control["all_seeds"] is True
    ):
        common_control_verdict = "valid_negative_control_in_fixture"
    elif common_control["status"] == "evaluated":
        common_control_verdict = "negative_control_failed_in_fixture"
    else:
        common_control_verdict = "unresolved"
    if (
        missing_criteria[
            "missing_map_coverage_matches_registered_fraction_for_every_seed"
        ]["all_seeds"] is True
        and missing_criteria["missing_map_prediction_refused_for_every_seed"][
            "all_seeds"
        ] is True
    ):
        missing_map_verdict = "refusal_and_three_of_four_coverage_observed"
    else:
        missing_map_verdict = "unresolved"
    return {
        "synthetic_naive_pooling_vs_given_map_alignment": _synthetic_verdict(
            synthetic, registration
        ),
        "common_map_negative_control": common_control_verdict,
        "missing_map_sensitivity": missing_map_verdict,
        "complete_real_corpus_audit": "paused_missing_locally_available_payloads",
        "canonical_real_identity_transfer": "paused_missing_independently_verified_mapping",
        "scope": "Synthetic given maps test a bounded transfer mechanism only; no real identities are inferred from source strings.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(2,), required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C05", args.round)

    if args.recompute:
        report, arrays = read_experiment("C05", args.round)
        metadata_snapshot = report["resident_metadata_snapshot"]
        validate_snapshot(metadata_snapshot)
        metrics = _metrics(arrays, registration, metadata_snapshot)
        _assert_close(report["metrics"], metrics)
        print(json.dumps({
            "card_id": "C05",
            "round": args.round,
            "recomputed_metrics": metrics,
            "saved_metrics_match": True,
        }, indent=2, sort_keys=True, allow_nan=False))
        return

    metadata_snapshot = capture_resident_metadata(registration)
    validate_snapshot(metadata_snapshot)
    arrays = _simulate_synthetic(registration)
    metrics = _metrics(arrays, registration, metadata_snapshot)
    report = {
        "hypothesis": registration["hypothesis"],
        "criteria": registration["support_criteria"],
        "resident_metadata_snapshot": metadata_snapshot,
        "metrics": metrics,
        "verdict": _verdict(metrics, registration),
    }
    save_experiment("C05", args.round, report, arrays, source=__file__)


if __name__ == "__main__":
    main()

"""C02 round-two exploratory frequency-grid evaluation of frozen round-one FIR fits.

This evaluates the exact eight-path coefficients saved by C02 round one. It does
not refit, generate training noise, or broaden the finite-FIR synthetic scope.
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

from c02 import _design_matrix, _fir_response  # noqa: E402
from experiment_io import load_registration, read_experiment, save_experiment, sha256_file  # noqa: E402


_HASH_NAMES = (
    "round1_source_sha256",
    "round1_arrays_sha256",
    "round1_result_sha256",
)
_LOW_FREQUENCY_PERIODS = (67, 97)


def _round1_paths() -> dict[str, Path]:
    artifact_dir = SCRIPT_DIR / "artifacts" / "C02" / "round1"
    return {
        _HASH_NAMES[0]: SCRIPT_DIR / "c02.py",
        _HASH_NAMES[1]: artifact_dir / "arrays.npz",
        _HASH_NAMES[2]: artifact_dir / "result.json",
    }


def _current_hashes() -> dict[str, str]:
    return {name: sha256_file(path) for name, path in _round1_paths().items()}


def _check_saved_hashes(saved: np.ndarray) -> dict[str, str]:
    values = np.asarray(saved).astype(str)
    if values.shape != (len(_HASH_NAMES),):
        raise ValueError("saved C02 round-one hash evidence has the wrong shape")
    recorded = dict(zip(_HASH_NAMES, values.tolist(), strict=True))
    current = _current_hashes()
    if recorded != current:
        raise ValueError("original C02 source or round-one evidence changed after follow-up execution")
    return recorded


def _initial_evidence(registration: dict) -> dict[str, np.ndarray]:
    round1_registration = load_registration("C02", 1)
    round1_report, round1_arrays = read_experiment("C02", 1)
    paths = _round1_paths()
    hashes = _current_hashes()
    if round1_report["provenance"]["source_sha256"] != hashes[_HASH_NAMES[0]]:
        raise ValueError("C02 source no longer matches the round-one source snapshot hash")
    if round1_report["provenance"]["arrays_sha256"] != hashes[_HASH_NAMES[1]]:
        raise ValueError("C02 round-one arrays no longer match their saved provenance hash")
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("a required C02 round-one source or evidence file is missing")

    settings = round1_registration["settings"]
    seed_values = np.asarray(round1_arrays["seeds"], dtype=np.int64)
    if not np.array_equal(seed_values, np.asarray(settings["seeds"], dtype=np.int64)):
        raise ValueError("C02 round-one fitted seeds differ from their registration")
    path_counts = [int(value) for value in settings["training_paths"]]
    if 8 not in path_counts:
        raise ValueError("C02 round-one registration does not contain an eight-path fit")
    coefficient_array = np.asarray(round1_arrays["fit_coefficients"], dtype=np.float64)
    expected_shape = (
        seed_values.size,
        2,
        len(path_counts),
        int(settings["taps"]) * int(settings["inputs"]),
        int(settings["outputs"]),
    )
    if coefficient_array.shape != expected_shape:
        raise ValueError(
            "saved C02 fit_coefficients do not match the original lagged-input/output orientation"
        )
    eight_path_index = path_counts.index(8)
    frozen_coefficients = coefficient_array[:, :, eight_path_index].copy()

    grid_periods = [int(value) for value in registration["settings"]["grid_periods"]]
    phase = float(registration["settings"]["grid_phase"])
    grid_length = int(registration["settings"]["grid_length"])
    active_channels = int(registration["settings"]["inputs"])
    time = np.arange(grid_length, dtype=np.float64)
    cell_inputs = []
    cell_periods = []
    cell_channels = []
    for channel in range(active_channels):
        for period in grid_periods:
            inputs = np.zeros((grid_length, active_channels), dtype=np.float64)
            inputs[:, channel] = np.sin(2.0 * np.pi * time / period + phase)
            cell_inputs.append(inputs)
            cell_periods.append(period)
            cell_channels.append(channel)
    grid_inputs = np.stack(cell_inputs, axis=0)
    true_taps = np.asarray(round1_arrays["taps"], dtype=np.float64)
    if true_taps.shape != (
        int(settings["taps"]),
        int(settings["inputs"]),
        int(settings["outputs"]),
    ):
        raise ValueError("saved C02 round-one FIR taps do not match registered dimensions")
    grid_targets = np.stack([_fir_response(inputs, true_taps) for inputs in grid_inputs])
    outcome = {
        "criteria": round1_report["criteria"],
        "verdict": round1_report["verdict"],
    }
    hash_values = np.asarray([hashes[name] for name in _HASH_NAMES], dtype="U64")
    return {
        "seeds": seed_values,
        "frozen_fit_coefficients_8path": frozen_coefficients,
        "grid_inputs": grid_inputs,
        "grid_target_means": grid_targets,
        "grid_periods": np.asarray(cell_periods, dtype=np.int64),
        "grid_active_channels": np.asarray(cell_channels, dtype=np.int64),
        "true_taps": true_taps,
        "round1_input_hash_values": hash_values,
        "round1_outcome_json": np.asarray(json.dumps(outcome, sort_keys=True), dtype="U4096"),
    }


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if np.isfinite(number) else None


def _matrix_as_json(values: np.ndarray) -> list[list[float | None]]:
    return [
        [_finite_or_none(item) for item in row]
        for row in np.asarray(values, dtype=np.float64).tolist()
    ]


def _same_array(left: np.ndarray, right: np.ndarray) -> bool:
    left = np.asarray(left)
    right = np.asarray(right)
    if left.dtype.kind in "fc" or right.dtype.kind in "fc":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def _analyze(
    registration: dict, arrays: dict[str, np.ndarray]
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    settings = registration["settings"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    coefficients = np.asarray(arrays["frozen_fit_coefficients_8path"], dtype=np.float64)
    inputs = np.asarray(arrays["grid_inputs"], dtype=np.float64)
    targets = np.asarray(arrays["grid_target_means"], dtype=np.float64)
    cell_periods = np.asarray(arrays["grid_periods"], dtype=np.int64)
    cell_channels = np.asarray(arrays["grid_active_channels"], dtype=np.int64)
    taps = np.asarray(arrays["true_taps"], dtype=np.float64)
    expected_seeds = np.asarray(settings["seeds"], dtype=np.int64)
    expected_cells = len(settings["grid_periods"]) * int(settings["inputs"])
    feature_count = taps.shape[0] * taps.shape[1]
    if not np.array_equal(seeds, expected_seeds):
        raise ValueError("saved C02 fit seeds differ from the round-two registration")
    if coefficients.shape != (seeds.size, 2, feature_count, int(settings["outputs"])):
        raise ValueError("saved frozen eight-path C02 coefficient shape is inconsistent")
    if inputs.shape != (expected_cells, int(settings["grid_length"]), int(settings["inputs"])):
        raise ValueError("saved C02 frequency-grid inputs have an inconsistent shape")
    if targets.shape != (expected_cells, int(settings["grid_length"]), int(settings["outputs"])):
        raise ValueError("saved C02 frequency-grid target means have an inconsistent shape")
    if cell_periods.shape != (expected_cells,) or cell_channels.shape != (expected_cells,):
        raise ValueError("saved C02 frequency-grid cell labels have an inconsistent shape")
    if taps.shape != (int(settings["taps"]), int(settings["inputs"]), int(settings["outputs"])):
        raise ValueError("saved C02 true FIR operator has an inconsistent shape")
    hashes = _check_saved_hashes(np.asarray(arrays["round1_input_hash_values"]))
    round1_outcome = json.loads(str(np.asarray(arrays["round1_outcome_json"]).item()))

    seed_count, cell_count, scored_rows = seeds.size, inputs.shape[0], inputs.shape[1] - taps.shape[0] + 1
    predictions = np.zeros(
        (seed_count, 2, cell_count, scored_rows, int(settings["outputs"])), dtype=np.float64
    )
    scored_targets = np.empty_like(predictions)
    errors = np.full((seed_count, 2, cell_count), np.nan, dtype=np.float64)
    valid = np.zeros((seed_count, 2, cell_count), dtype=bool)
    start = taps.shape[0] - 1
    for cell_index in range(cell_count):
        design = _design_matrix(inputs[cell_index], taps.shape[0])
        target = targets[cell_index, start:]
        scored_targets[:, :, cell_index] = target
        denominator = float(np.sqrt(np.mean(target * target)))
        for seed_index in range(seed_count):
            for excitation_index in range(2):
                prediction = design @ coefficients[seed_index, excitation_index]
                predictions[seed_index, excitation_index, cell_index] = prediction
                if np.isfinite(denominator) and denominator > 0.0 and np.all(np.isfinite(prediction)):
                    error = float(np.sqrt(np.mean((prediction - target) ** 2)) / denominator)
                    if np.isfinite(error):
                        errors[seed_index, excitation_index, cell_index] = error
                        valid[seed_index, excitation_index, cell_index] = True

    fixed_limit = float(registration["support_criteria"]["fixed_worst_grid_nrmse_gt_every_fit_seed"])
    rich_limit = float(registration["support_criteria"]["rich_worst_grid_nrmse_lt_every_fit_seed"])
    worst = np.full((seed_count, 2), np.nan, dtype=np.float64)
    for seed_index in range(seed_count):
        for excitation_index in range(2):
            if np.all(valid[seed_index, excitation_index]):
                worst[seed_index, excitation_index] = float(
                    np.max(errors[seed_index, excitation_index])
                )
    fixed_supported = bool(np.all(np.isfinite(worst[:, 0]) & (worst[:, 0] > fixed_limit)))
    rich_supported = bool(np.all(np.isfinite(worst[:, 1]) & (worst[:, 1] < rich_limit)))
    fixed_refuted = bool(np.all(np.isfinite(worst[:, 0]) & (worst[:, 0] <= fixed_limit)))
    rich_refuted = bool(np.all(np.isfinite(worst[:, 1]) & (worst[:, 1] >= rich_limit)))

    def branch_status(supported: bool, refuted: bool) -> str:
        if supported:
            return "supported_in_fixture"
        if refuted:
            return "refuted_in_fixture"
        return "unresolved"

    criteria = {
        "fixed_8_path_worst_grid_nrmse_above_registered_limit_for_every_fit_seed": fixed_supported,
        "rich_8_path_worst_grid_nrmse_below_registered_limit_for_every_fit_seed": rich_supported,
    }
    verdict = {
        "fixed_8_path_frequency_grid_branch": branch_status(fixed_supported, fixed_refuted),
        "rich_8_path_frequency_grid_branch": branch_status(rich_supported, rich_refuted),
    }

    cell_order = [
        {
            "cell_index": int(index),
            "active_input_channel": int(cell_channels[index]),
            "period_frames": int(cell_periods[index]),
            "frequency_radians_per_frame": float(2.0 * np.pi / cell_periods[index]),
        }
        for index in range(cell_count)
    ]
    low_frequency_cell_indices = [
        index for index, period in enumerate(cell_periods.tolist())
        if int(period) in _LOW_FREQUENCY_PERIODS
    ]
    error_json = [
        [_matrix_as_json(errors[seed_index, excitation_index:excitation_index + 1])[0]
         for excitation_index in range(2)]
        for seed_index in range(seed_count)
    ]
    worst_json = [
        [_finite_or_none(worst[seed_index, excitation_index]) for excitation_index in range(2)]
        for seed_index in range(seed_count)
    ]
    low_json = [
        [
            [
                _finite_or_none(errors[seed_index, excitation_index, index])
                for index in low_frequency_cell_indices
            ]
            for excitation_index in range(2)
        ]
        for seed_index in range(seed_count)
    ]
    metrics = {
        "seed_values": seeds.tolist(),
        "fit_source": "C02 round-one saved fit_coefficients, excitation order fixed_two_tone then bounded_rich, eight-path fit only; no round-two fitting or training-noise generation",
        "coefficient_layout_from_original_source": "fit_coefficients[seed, excitation, path_count_index, lag_major_input_feature, output]; feature columns are [u[t], u[t-1], ... u[t-7]] via c02._design_matrix",
        "grid": {
            "cell_order": cell_order,
            "waveform": "u[channel,t]=sin(2*pi*t/period+0.37); all other input channels are zero; unit amplitude",
            "length": int(settings["grid_length"]),
            "discarded_startup_rows": int(taps.shape[0] - 1),
            "score_rows": [int(taps.shape[0] - 1), int(settings["grid_length"]) - 1],
            "nrmse_per_seed_excitation_and_cell": error_json,
            "excitation_order": ["fixed_two_tone", "bounded_rich"],
            "worst_nrmse_per_seed_and_excitation": worst_json,
            "mean_worst_nrmse_by_excitation": [
                _finite_or_none(np.mean(worst[:, index])) if np.all(np.isfinite(worst[:, index])) else None
                for index in range(2)
            ],
            "lowest_frequency_grid_cells_periods_67_and_97_nrmse_per_seed_excitation": low_json,
            "lowest_frequency_grid_periods": list(_LOW_FREQUENCY_PERIODS),
            "invalid_cell_count": int(np.size(valid) - np.count_nonzero(valid)),
        },
        "round1_outcome_preserved_without_reclassification": round1_outcome,
        "input_hashes": hashes,
        "scope_limitation": "Exploratory finite-grid evaluation of this finite eight-tap MIMO FIR fixture only; not failure at every frequency, not a universal 21D identifiability result, and not a biological frequency-band claim.",
    }
    derived = {
        "frequency_grid_predictions_after_startup": predictions,
        "frequency_grid_target_means_after_startup": scored_targets,
        "frequency_grid_nrmse": errors,
        "frequency_grid_nrmse_valid": valid,
        "frequency_grid_worst_nrmse": worst,
        "frequency_grid_cell_order_periods": cell_periods,
        "frequency_grid_cell_order_active_channels": cell_channels,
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

    registration = load_registration("C02", args.round)
    if args.recompute:
        saved_report, arrays = read_experiment("C02", args.round)
        recomputed, derived = _analyze(registration, arrays)
        _compare_values(saved_report["metrics"], recomputed["metrics"])
        _compare_values(saved_report["criteria"], recomputed["criteria"], "criteria")
        _compare_values(saved_report["verdict"], recomputed["verdict"], "verdict")
        for key, value in derived.items():
            if key not in arrays or not _same_array(arrays[key], value):
                raise ValueError(f"recompute mismatch in saved evidence array {key}")
        print(
            json.dumps(
                {
                    "card_id": "C02",
                    "round": args.round,
                    "recomputed_metrics": recomputed["metrics"],
                    "agreement": "grid predictions, means, and errors independently recomputed from saved frozen round-one coefficients and saved grid inputs",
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
    save_experiment("C02", args.round, result, arrays, source=__file__)


if __name__ == "__main__":
    main()

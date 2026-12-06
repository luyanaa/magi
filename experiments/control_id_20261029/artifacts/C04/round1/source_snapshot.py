"""C04: exact neural/sensor pole swapping on pinned synthetic inputs."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from experiment_io import load_registration, read_experiment, save_experiment


def _filter_neural(inputs: np.ndarray, a: float, initial_state: float) -> np.ndarray:
    state = np.empty_like(inputs, dtype=np.float64)
    previous = initial_state
    for index, command in enumerate(inputs):
        previous = a * previous + (1.0 - a) * float(command)
        state[index] = previous
    return state


def _filter_sensor(neural: np.ndarray, b: float, initial_state: float) -> np.ndarray:
    output = np.empty_like(neural, dtype=np.float64)
    previous = initial_state
    for index, state in enumerate(neural):
        previous = b * previous + (1.0 - b) * float(state)
        output[index] = previous
    return output


def _estimate_neural_a(state: np.ndarray, inputs: np.ndarray) -> float:
    # The first sample is an initial-condition response, not a transition row.
    design = np.column_stack((state[:-1], inputs[1:]))
    coefficients, _, _, _ = np.linalg.lstsq(design, state[1:], rcond=None)
    return float(coefficients[0])


def _simulate(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    length = int(settings["length"])
    a, b = (float(value) for value in settings["pole_pair"])
    initial_state = float(settings["initial_state"])
    inputs = np.empty((seeds.size, length), dtype=np.float64)
    neural_states = np.empty((seeds.size, 2, length), dtype=np.float64)
    sensor_outputs = np.empty_like(neural_states)

    for seed_index, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        command = rng.uniform(-1.0, 1.0, size=length)
        inputs[seed_index] = command
        neural_states[seed_index, 0] = _filter_neural(command, a, initial_state)
        sensor_outputs[seed_index, 0] = _filter_sensor(
            neural_states[seed_index, 0], b, initial_state
        )
        neural_states[seed_index, 1] = _filter_neural(command, b, initial_state)
        sensor_outputs[seed_index, 1] = _filter_sensor(
            neural_states[seed_index, 1], a, initial_state
        )

    return {
        "seeds": seeds,
        "inputs": inputs,
        "neural_states": neural_states,
        "sensor_outputs": sensor_outputs,
    }


def _metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    inputs = np.asarray(arrays["inputs"], dtype=np.float64)
    neural = np.asarray(arrays["neural_states"], dtype=np.float64)
    observed = np.asarray(arrays["sensor_outputs"], dtype=np.float64)
    a, b = (float(value) for value in settings["pole_pair"])

    output_difference = np.max(np.abs(observed[:, 0] - observed[:, 1]), axis=1)
    neural_difference = np.sqrt(np.mean((neural[:, 0] - neural[:, 1]) ** 2, axis=1))

    # Identity sensor: y=z. This is a control where the neural pole contrast
    # is directly visible rather than hidden by an unknown sensor cascade.
    identity_output_difference = np.sqrt(
        np.mean((neural[:, 0] - neural[:, 1]) ** 2, axis=1)
    )
    identity_a_estimates = np.empty((seeds.size, 2), dtype=np.float64)
    known_sensor_a_estimates = np.empty_like(identity_a_estimates)
    known_sensor_recovered_states = np.empty_like(neural)
    known_sensor_state_error = np.empty_like(identity_a_estimates)
    for seed_index in range(seeds.size):
        command = inputs[seed_index]
        for system_index in range(2):
            identity_a_estimates[seed_index, system_index] = _estimate_neural_a(
                neural[seed_index, system_index], command
            )
            sensor_pole = (b, a)[system_index]
            measured = observed[seed_index, system_index]
            recovered = np.empty_like(measured)
            recovered[0] = measured[0] / (1.0 - sensor_pole)
            recovered[1:] = (
                measured[1:] - sensor_pole * measured[:-1]
            ) / (1.0 - sensor_pole)
            known_sensor_recovered_states[seed_index, system_index] = recovered
            known_sensor_state_error[seed_index, system_index] = np.max(
                np.abs(recovered - neural[seed_index, system_index])
            )
            known_sensor_a_estimates[seed_index, system_index] = _estimate_neural_a(
                recovered, command
            )

    output_limit = float(criteria["max_observed_output_difference_lt"])
    neural_limit = float(criteria["internal_neural_rms_difference_gt"])
    output_criterion = bool(np.all(output_difference < output_limit))
    expected_neural_poles = np.broadcast_to(
        np.asarray((a, b), dtype=np.float64), identity_a_estimates.shape
    )
    control_tolerance = {"rtol": 1e-12, "atol": 1e-14}
    identity_control_ok = bool(np.allclose(
        identity_a_estimates, expected_neural_poles, **control_tolerance
    ))
    known_sensor_state_control_ok = bool(np.allclose(
        known_sensor_recovered_states, neural, **control_tolerance
    ))
    known_sensor_parameter_control_ok = bool(np.allclose(
        known_sensor_a_estimates, expected_neural_poles, **control_tolerance
    ))
    neural_criterion = bool(np.all(neural_difference > neural_limit))
    return {
        "seed_values": seeds.tolist(),
        "input_definition": "independent iid Uniform[-1, 1] per seed; same input drives both pole orders",
        "max_observed_output_difference_by_seed": output_difference.tolist(),
        "internal_neural_rms_difference_by_seed": neural_difference.tolist(),
        "identity_sensor_output_rms_difference_by_seed": identity_output_difference.tolist(),
        "identity_sensor_neural_a_estimates_by_seed": identity_a_estimates.tolist(),
        "known_sensor_neural_a_estimates_by_seed": known_sensor_a_estimates.tolist(),
        "known_sensor_state_reconstruction_max_abs_error_by_seed": known_sensor_state_error.tolist(),
        "control_tolerance": control_tolerance,
        "controls": {
            "identity_sensor_recovers_neural_poles": identity_control_ok,
            "known_sensor_recovers_internal_states": known_sensor_state_control_ok,
            "known_sensor_recovers_neural_poles": known_sensor_parameter_control_ok,
        },
        "criteria": {
            "max_observed_output_difference_below_registered_limit_for_all_seeds": output_criterion,
            "internal_neural_rms_difference_above_registered_limit_for_all_seeds": neural_criterion,
        },
        "max_observed_output_difference": float(np.max(output_difference)),
        "min_internal_neural_rms_difference": float(np.min(neural_difference)),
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(1,), required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C04", args.round)

    if args.recompute:
        report, arrays = read_experiment("C04", args.round)
        metrics = _metrics(arrays, registration)
        _assert_close(report["metrics"], metrics)
        print(json.dumps({"card_id": "C04", "round": args.round,
                          "recomputed_metrics": metrics,
                          "saved_metrics_match": True}, indent=2, sort_keys=True,
                         allow_nan=False))
        return

    arrays = _simulate(registration)
    metrics = _metrics(arrays, registration)
    output_ok = metrics["criteria"][
        "max_observed_output_difference_below_registered_limit_for_all_seeds"
    ]
    neural_ok = metrics["criteria"][
        "internal_neural_rms_difference_above_registered_limit_for_all_seeds"
    ]
    controls_ok = all(metrics["controls"].values())
    if controls_ok and output_ok and neural_ok:
        fixture_verdict = "supported_in_fixture"
    elif not controls_ok:
        fixture_verdict = "unresolved"
    elif (
        all(value >= registration["support_criteria"]["max_observed_output_difference_lt"]
            for value in metrics["max_observed_output_difference_by_seed"])
        or all(value <= registration["support_criteria"]["internal_neural_rms_difference_gt"]
               for value in metrics["internal_neural_rms_difference_by_seed"])
    ):
        fixture_verdict = "refuted_in_fixture"
    else:
        fixture_verdict = "unresolved"
    report = {
        "hypothesis": registration["hypothesis"],
        "criteria": registration["support_criteria"],
        "metrics": metrics,
        "verdict": {
            "synthetic_structural_ambiguity": fixture_verdict,
            "real_sensor_calibration": "not_assessed_by_synthetic_fixture",
            "scope": "Synthetic cascade only; this fixture does not calibrate real sensors or establish biological time constants.",
        },
    }
    save_experiment("C04", args.round, report, arrays, source=__file__)


if __name__ == "__main__":
    main()

"""C04 round 2: noisy measurements, calibrated inverse, and forward cascade fits."""
from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from experiment_io import load_registration, read_experiment, save_experiment


def _filter_neural(inputs: np.ndarray, a: float) -> np.ndarray:
    states = np.empty_like(inputs, dtype=np.float64)
    previous = 0.0
    for index, command in enumerate(inputs):
        previous = a * previous + (1.0 - a) * float(command)
        states[index] = previous
    return states


def _filter_sensor(neural: np.ndarray, b: float) -> np.ndarray:
    outputs = np.empty_like(neural, dtype=np.float64)
    previous = 0.0
    for index, state in enumerate(neural):
        previous = b * previous + (1.0 - b) * float(state)
        outputs[index] = previous
    return outputs


def _cascade_output(inputs: np.ndarray, a: float, b: float) -> np.ndarray:
    return _filter_sensor(_filter_neural(inputs, a), b)


def _simulate(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    length = int(settings["length"])
    test_length = int(settings["test_length"])
    a, b = (float(value) for value in settings["pole_pair"])
    sigma = float(settings["measurement_sigma"])

    train_inputs = np.empty((seeds.size, length), dtype=np.float64)
    train_measurement_noise = np.empty_like(train_inputs)
    train_noiseless_outputs = np.empty_like(train_inputs)
    train_observed_outputs = np.empty_like(train_inputs)
    test_inputs = np.empty((seeds.size, test_length), dtype=np.float64)
    test_measurement_noise = np.empty_like(test_inputs)
    test_noiseless_outputs = np.empty_like(test_inputs)
    test_observed_outputs = np.empty_like(test_inputs)

    for seed_index, seed in enumerate(seeds):
        input_train_seed, noise_train_seed, input_test_seed, noise_test_seed = (
            np.random.SeedSequence(int(seed)).spawn(4)
        )
        train_input_rng = np.random.default_rng(input_train_seed)
        train_noise_rng = np.random.default_rng(noise_train_seed)
        test_input_rng = np.random.default_rng(input_test_seed)
        test_noise_rng = np.random.default_rng(noise_test_seed)

        train_inputs[seed_index] = train_input_rng.uniform(-1.0, 1.0, size=length)
        train_measurement_noise[seed_index] = train_noise_rng.normal(
            0.0, sigma, size=length
        )
        train_noiseless_outputs[seed_index] = _cascade_output(
            train_inputs[seed_index], a, b
        )
        train_observed_outputs[seed_index] = (
            train_noiseless_outputs[seed_index] + train_measurement_noise[seed_index]
        )

        test_inputs[seed_index] = test_input_rng.uniform(-1.0, 1.0, size=test_length)
        test_measurement_noise[seed_index] = test_noise_rng.normal(
            0.0, sigma, size=test_length
        )
        test_noiseless_outputs[seed_index] = _cascade_output(
            test_inputs[seed_index], a, b
        )
        test_observed_outputs[seed_index] = (
            test_noiseless_outputs[seed_index] + test_measurement_noise[seed_index]
        )

    return {
        "seeds": seeds,
        "train_inputs": train_inputs,
        "train_measurement_noise": train_measurement_noise,
        "train_noiseless_outputs": train_noiseless_outputs,
        "train_observed_outputs": train_observed_outputs,
        "test_inputs": test_inputs,
        "test_measurement_noise": test_measurement_noise,
        "test_noiseless_outputs": test_noiseless_outputs,
        "test_observed_outputs": test_observed_outputs,
    }


def _fit_naive_inverse(
    inputs: np.ndarray,
    observed: np.ndarray,
    sensor_b: float,
    bounds: tuple[float, float],
) -> tuple[float | None, float | None, str, float | None]:
    if inputs.size < 2 or observed.size != inputs.size or not 0.0 <= sensor_b < 1.0:
        return None, None, "invalid_input_shape_or_sensor_calibration", None
    recovered = np.empty_like(observed, dtype=np.float64)
    recovered[0] = observed[0] / (1.0 - sensor_b)
    recovered[1:] = (observed[1:] - sensor_b * observed[:-1]) / (1.0 - sensor_b)

    # Rows t=1..T-1 implement zrec[t]-u[t] = a*(zrec[t-1]-u[t]).
    response = recovered[1:] - inputs[1:]
    regressor = recovered[:-1] - inputs[1:]
    denominator = float(np.dot(regressor, regressor))
    if not np.isfinite(denominator) or denominator <= 0.0:
        return None, None, "degenerate_inverse_regression", None
    unconstrained = float(np.dot(regressor, response) / denominator)
    if not np.isfinite(unconstrained):
        return None, None, "nonfinite_inverse_regression", None
    estimate = float(np.clip(unconstrained, bounds[0], bounds[1]))
    residual = response - estimate * regressor
    sse = float(np.dot(residual, residual))
    if not np.isfinite(sse):
        return None, unconstrained, "nonfinite_inverse_regression_sse", None
    return estimate, unconstrained, "ok", sse


def _fit_forward(
    inputs: np.ndarray,
    observed: np.ndarray,
    sensor_b: float,
    bounds: tuple[float, float],
    xatol: float,
) -> tuple[float | None, str, float | None]:
    if inputs.size == 0 or observed.size != inputs.size or not np.isfinite(sensor_b):
        return None, "invalid_input_shape_or_sensor_calibration", None

    def objective(candidate_a: float) -> float:
        residual = _cascade_output(inputs, float(candidate_a), sensor_b) - observed
        value = float(np.dot(residual, residual))
        return value if np.isfinite(value) else float("inf")

    result = minimize_scalar(
        objective,
        method="bounded",
        bounds=bounds,
        options={"xatol": xatol},
    )
    estimate = float(result.x)
    sse = float(result.fun)
    if not result.success or not np.isfinite(estimate) or not np.isfinite(sse):
        return None, f"optimizer_failed:{result.message}", None
    return estimate, "ok", sse


def _finite_value(value: float | None) -> float | None:
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def _summary(values: list[float | None]) -> dict[str, Any]:
    if not values or any(value is None for value in values):
        return {
            "status": "incomplete_invalid_or_missing_seed_values",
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
        return {"status": "incomplete_invalid_or_missing_seed_values", "all_seeds": None}
    if relation == "gt":
        passed = all(value > threshold for value in values if value is not None)
    elif relation == "lt":
        passed = all(value < threshold for value in values if value is not None)
    else:
        raise ValueError(f"unsupported criterion relation: {relation}")
    return {"status": "evaluated", "all_seeds": bool(passed)}


def _metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    train_inputs = np.asarray(arrays["train_inputs"], dtype=np.float64)
    train_observed = np.asarray(arrays["train_observed_outputs"], dtype=np.float64)
    calibrated_b = float(settings["calibrated_sensor_b"])
    wrong_b = float(settings["wrong_sensor_b"])
    bounds = tuple(float(value) for value in settings["a_bounds"])
    xatol = float(settings["optimization_xatol"])

    expected_train_shape = (seeds.size, int(settings["length"]))
    if train_inputs.shape != expected_train_shape or train_observed.shape != expected_train_shape:
        raise ValueError("saved C04 training inputs/measurements have the wrong shape")
    if not bounds[0] < bounds[1] or xatol <= 0.0:
        raise ValueError("registered scalar optimization settings are invalid")

    # Fit all three methods from training evidence before touching held-out means
    # or the registered latent a truth.
    fit_rows: list[dict[str, Any]] = []
    for seed_index in range(seeds.size):
        naive_a, naive_unconstrained, naive_status, naive_sse = _fit_naive_inverse(
            train_inputs[seed_index], train_observed[seed_index], calibrated_b, bounds
        )
        calibrated_a, calibrated_status, calibrated_sse = _fit_forward(
            train_inputs[seed_index], train_observed[seed_index], calibrated_b,
            bounds, xatol,
        )
        wrong_a, wrong_status, wrong_sse = _fit_forward(
            train_inputs[seed_index], train_observed[seed_index], wrong_b,
            bounds, xatol,
        )
        fit_rows.append({
            "naive_inverse_a": naive_a,
            "naive_inverse_unconstrained_a": naive_unconstrained,
            "naive_inverse_status": naive_status,
            "naive_inverse_train_sse": naive_sse,
            "calibrated_forward_a": calibrated_a,
            "calibrated_forward_status": calibrated_status,
            "calibrated_forward_train_sse": calibrated_sse,
            "wrong_calibration_forward_a": wrong_a,
            "wrong_calibration_forward_status": wrong_status,
            "wrong_calibration_forward_train_sse": wrong_sse,
        })
    # Do not access held-out evidence until every training-only fit is complete.
    test_inputs = np.asarray(arrays["test_inputs"], dtype=np.float64)
    test_means = np.asarray(arrays["test_noiseless_outputs"], dtype=np.float64)
    expected_test_shape = (seeds.size, int(settings["test_length"]))
    if test_inputs.shape != expected_test_shape or test_means.shape != expected_test_shape:
        raise ValueError("saved C04 held-out inputs/means have the wrong shape")


    # Held-out conditional means and latent-a truth enter only after the fits.
    true_a = float(settings["pole_pair"][0])
    naive_a_errors: list[float | None] = []
    calibrated_a_errors: list[float | None] = []
    wrong_a_errors: list[float | None] = []
    naive_mean_nrmse: list[float | None] = []
    calibrated_mean_nrmse: list[float | None] = []
    wrong_mean_nrmse: list[float | None] = []
    test_statuses: list[dict[str, str]] = []

    for seed_index, fit in enumerate(fit_rows):
        error_row: dict[str, str] = {}
        for key, target in (
            ("naive_inverse_a", naive_a_errors),
            ("calibrated_forward_a", calibrated_a_errors),
            ("wrong_calibration_forward_a", wrong_a_errors),
        ):
            estimate = fit[key]
            target.append(
                abs(float(estimate) - true_a) if estimate is not None else None
            )

        denominator = float(np.sqrt(np.mean(
            (test_means[seed_index] - test_means[seed_index].mean()) ** 2
        )))
        if not np.isfinite(denominator) or denominator <= 0.0:
            denominator_status = "invalid_heldout_conditional_mean_scale"
        else:
            denominator_status = "ok"

        for method, estimate_key, assumed_b, target in (
            ("naive_inverse", "naive_inverse_a", calibrated_b, naive_mean_nrmse),
            ("calibrated_forward", "calibrated_forward_a", calibrated_b,
             calibrated_mean_nrmse),
            ("wrong_calibration_forward", "wrong_calibration_forward_a", wrong_b,
             wrong_mean_nrmse),
        ):
            estimate = fit[estimate_key]
            if denominator_status != "ok":
                target.append(None)
                error_row[method] = denominator_status
            elif estimate is None:
                target.append(None)
                error_row[method] = "fit_estimate_unavailable"
            else:
                prediction = _cascade_output(test_inputs[seed_index], estimate, assumed_b)
                value = float(np.sqrt(np.mean(
                    (prediction - test_means[seed_index]) ** 2
                )) / denominator)
                if np.isfinite(value):
                    target.append(value)
                    error_row[method] = "ok"
                else:
                    target.append(None)
                    error_row[method] = "nonfinite_heldout_mean_error"
        test_statuses.append(error_row)

    naive_limit = float(criteria["naive_deconvolution_a_error_gt"])
    calibrated_limit = float(criteria["calibrated_forward_a_error_lt"])
    wrong_a_limit = float(criteria["wrong_calibration_a_error_gt"])
    wrong_mean_limit = float(criteria["wrong_calibration_observable_mean_nrmse_lt"])
    criteria_result = {
        "naive_deconvolution_a_error_gt_registered_limit_for_every_seed":
            _criterion_all(naive_a_errors, naive_limit, relation="gt"),
        "calibrated_forward_a_error_lt_registered_limit_for_every_seed":
            _criterion_all(calibrated_a_errors, calibrated_limit, relation="lt"),
        "wrong_calibration_a_error_gt_registered_limit_for_every_seed":
            _criterion_all(wrong_a_errors, wrong_a_limit, relation="gt"),
        "wrong_calibration_mean_nrmse_lt_registered_limit_for_every_seed":
            _criterion_all(wrong_mean_nrmse, wrong_mean_limit, relation="lt"),
    }

    return {
        "seed_values": seeds.tolist(),
        "input_definition": "Independent iid Uniform[-1,1] train/test inputs, each on its own SeedSequence child stream.",
        "measurement_definition": "Independent iid white observation noise sigma=0.02 on each train/test recording; zero neural and sensor initial states.",
        "fit_method_details": {
            "naive_inverse": "Invert the known calibrated sensor causally, then bounded no-intercept OLS for zrec[t]-u[t] = a*(zrec[t-1]-u[t]), t=1..T-1.",
            "calibrated_forward": "Bounded scalar train-SSE output-error fit through the causal neural/sensor cascade using supplied true b.",
            "wrong_calibration_forward": "Same train-only forward fit and bounds using fixed wrong b=0.55; b is not learned.",
            "a_bounds": list(bounds),
            "optimization_xatol": xatol,
            "test_fit_use": "No held-out inputs, noisy measurements, noiseless means, or latent a truth enter any fit.",
        },
        "fit_status_by_seed": [
            {key: value for key, value in fit.items() if key.endswith("_status")}
            for fit in fit_rows
        ],
        "fitted_a_by_seed": {
            "naive_inverse": [_finite_value(row["naive_inverse_a"]) for row in fit_rows],
            "naive_inverse_unconstrained": [
                _finite_value(row["naive_inverse_unconstrained_a"]) for row in fit_rows
            ],
            "calibrated_forward": [
                _finite_value(row["calibrated_forward_a"]) for row in fit_rows
            ],
            "wrong_calibration_forward": [
                _finite_value(row["wrong_calibration_forward_a"]) for row in fit_rows
            ],
        },
        "training_sse_by_seed": {
            "naive_inverse": [_finite_value(row["naive_inverse_train_sse"]) for row in fit_rows],
            "calibrated_forward": [
                _finite_value(row["calibrated_forward_train_sse"]) for row in fit_rows
            ],
            "wrong_calibration_forward": [
                _finite_value(row["wrong_calibration_forward_train_sse"]) for row in fit_rows
            ],
        },
        "absolute_a_error_by_seed": {
            "naive_inverse": naive_a_errors,
            "calibrated_forward": calibrated_a_errors,
            "wrong_calibration_forward": wrong_a_errors,
        },
        "heldout_noiseless_mean_nrmse_by_seed": {
            "naive_inverse": naive_mean_nrmse,
            "calibrated_forward": calibrated_mean_nrmse,
            "wrong_calibration_forward": wrong_mean_nrmse,
        },
        "heldout_scoring_status_by_seed": test_statuses,
        "absolute_a_error_mean_and_range": {
            "naive_inverse": _summary(naive_a_errors),
            "calibrated_forward": _summary(calibrated_a_errors),
            "wrong_calibration_forward": _summary(wrong_a_errors),
        },
        "heldout_noiseless_mean_nrmse_mean_and_range": {
            "naive_inverse": _summary(naive_mean_nrmse),
            "calibrated_forward": _summary(calibrated_mean_nrmse),
            "wrong_calibration_forward": _summary(wrong_mean_nrmse),
        },
        "criteria": criteria_result,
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


def _branch_verdict(
    primary_errors: list[float | None],
    supporting_condition: dict[str, Any],
    primary_threshold: float,
    *,
    primary_opposite_relation: str,
    secondary_errors: list[float | None] | None = None,
    secondary_condition: dict[str, Any] | None = None,
    secondary_threshold: float | None = None,
    secondary_opposite_relation: str | None = None,
) -> str:
    conditions = [supporting_condition]
    if secondary_condition is not None:
        conditions.append(secondary_condition)
    if any(condition["status"] != "evaluated" for condition in conditions):
        return "unresolved"
    if all(condition["all_seeds"] is True for condition in conditions):
        return "supported_in_fixture"
    if not primary_errors or any(value is None for value in primary_errors):
        return "unresolved"
    if primary_opposite_relation == "le" and all(
        value <= primary_threshold for value in primary_errors if value is not None
    ):
        return "refuted_in_fixture"
    if primary_opposite_relation == "ge" and all(
        value >= primary_threshold for value in primary_errors if value is not None
    ):
        return "refuted_in_fixture"
    if secondary_errors is not None and secondary_threshold is not None:
        if any(value is None for value in secondary_errors):
            return "unresolved"
        if secondary_opposite_relation == "le" and all(
            value <= secondary_threshold for value in secondary_errors if value is not None
        ):
            return "refuted_in_fixture"
        if secondary_opposite_relation == "ge" and all(
            value >= secondary_threshold for value in secondary_errors if value is not None
        ):
            return "refuted_in_fixture"
    return "unresolved"


def _verdict(metrics: dict[str, Any], registration: dict[str, Any]) -> dict[str, str]:
    criteria = metrics["criteria"]
    thresholds = registration["support_criteria"]
    noise_aware = _branch_verdict(
        metrics["absolute_a_error_by_seed"]["naive_inverse"],
        criteria["naive_deconvolution_a_error_gt_registered_limit_for_every_seed"],
        float(thresholds["naive_deconvolution_a_error_gt"]),
        primary_opposite_relation="le",
        secondary_errors=metrics["absolute_a_error_by_seed"]["calibrated_forward"],
        secondary_condition=criteria[
            "calibrated_forward_a_error_lt_registered_limit_for_every_seed"
        ],
        secondary_threshold=float(thresholds["calibrated_forward_a_error_lt"]),
        secondary_opposite_relation="ge",
    )
    wrong_calibration = _branch_verdict(
        metrics["absolute_a_error_by_seed"]["wrong_calibration_forward"],
        criteria["wrong_calibration_a_error_gt_registered_limit_for_every_seed"],
        float(thresholds["wrong_calibration_a_error_gt"]),
        primary_opposite_relation="le",
        secondary_errors=metrics["heldout_noiseless_mean_nrmse_by_seed"][
            "wrong_calibration_forward"
        ],
        secondary_condition=criteria[
            "wrong_calibration_mean_nrmse_lt_registered_limit_for_every_seed"
        ],
        secondary_threshold=float(thresholds["wrong_calibration_observable_mean_nrmse_lt"]),
        secondary_opposite_relation="ge",
    )
    return {
        "noise_aware_repair": noise_aware,
        "wrong_calibration_preserves_observable_mean_but_misidentifies_a": wrong_calibration,
        "scope": "Synthetic cascade only; b is supplied calibration metadata, not learned from held-out data or evidence about real sensors.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(2,), required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C04", args.round)

    if args.recompute:
        report, arrays = read_experiment("C04", args.round)
        metrics = _metrics(arrays, registration)
        _assert_close(report["metrics"], metrics)
        print(json.dumps({
            "card_id": "C04",
            "round": args.round,
            "recomputed_metrics": metrics,
            "saved_metrics_match": True,
        }, indent=2, sort_keys=True, allow_nan=False))
        return

    arrays = _simulate(registration)
    metrics = _metrics(arrays, registration)
    report = {
        "hypothesis": registration["hypothesis"],
        "criteria": registration["support_criteria"],
        "metrics": metrics,
        "verdict": _verdict(metrics, registration),
    }
    save_experiment("C04", args.round, report, arrays, source=__file__)


if __name__ == "__main__":
    main()

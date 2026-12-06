#!/usr/bin/env python3
"""P2-C: synthetic exact shift-register observation-process prototype."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "results" / "blocker_b" / "p2_c_protocol.json"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "p2_c_synthetic_shift_register.json"


def _validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("schema") != "magi_p2c_synthetic_shift_register_protocol_v1":
        raise ValueError("unexpected P2-C protocol schema")
    if protocol.get("status") != "frozen_before_synthetic_fit":
        raise ValueError("P2-C protocol must be frozen before fitting or generation")
    process = protocol["synthetic_process"]
    if (int(process["observation_dimension"]) != 3
            or int(process["history_length"]) != 8
            or int(process["history_state_dimension"]) != 24
            or int(process["projected_state_dimension"]) != 14
            or int(process["burn_in_transitions"]) != 1000
            or int(process["recorded_transitions"]) != 8000
            or int(process["random_seed"]) != 20261013):
        raise ValueError("P2-C synthetic dimensions, seeds, or sequence lengths changed")
    temporal = protocol["temporal_design"]
    if (temporal["train_transition_indices_half_open"] != [0, 6000]
            or temporal["calibration_transition_indices_half_open"] != [6000, 8000]
            or temporal["alpha_fit_indices_half_open"] != [0, 3600]
            or temporal["alpha_purge_indices_half_open"] != [3600, 3616]
            or temporal["alpha_validation_indices_half_open"] != [3616, 5000]):
        raise ValueError("P2-C train/calibration or purged validation boundaries changed")
    if protocol["learned_models"]["ridge_grid"] != [1e-6, 1e-4, 0.01, 0.1, 1.0]:
        raise ValueError("P2-C ridge grid changed")
    if int(process["projection"]["seed"]) != 314159:
        raise ValueError("P2-C projection seed changed")
    if int(protocol["scoring"]["rollout_count"]) != 32:
        raise ValueError("P2-C rollout count changed")
    if int(protocol["rollout_seed_base"]) != 20261014:
        raise ValueError("P2-C rollout seed contract changed")
    if protocol["data_scope"]["source"] != "synthetic only; no empirical files or G3 artifacts are read":
        raise ValueError("P2-C data scope changed")


def _shift_register_matrices(observation_dimension: int,
                             history_length: int) -> tuple[np.ndarray, np.ndarray]:
    state_dimension = observation_dimension * history_length
    shift = np.zeros((state_dimension, state_dimension), dtype=np.float64)
    for block in range(history_length - 1):
        destination = slice((block + 1) * observation_dimension,
                            (block + 2) * observation_dimension)
        source = slice(block * observation_dimension,
                       (block + 1) * observation_dimension)
        shift[destination, source] = np.eye(observation_dimension)
    injection = np.zeros((state_dimension, observation_dimension), dtype=np.float64)
    injection[:observation_dimension] = np.eye(observation_dimension)
    return shift, injection


def _projection(protocol: dict[str, Any]) -> np.ndarray:
    process = protocol["synthetic_process"]
    state_dimension = int(process["history_state_dimension"])
    projected_dimension = int(process["projected_state_dimension"])
    seed = int(process["projection"]["seed"])
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(
        rng.standard_normal((state_dimension, projected_dimension)), mode="reduced"
    )
    return q.T.copy()


def _control(global_transition: int) -> np.ndarray:
    return np.array([
        np.sin(2.0 * np.pi * global_transition / 37.0),
        np.cos(2.0 * np.pi * global_transition / 83.0),
    ], dtype=np.float64)


def _generate_process(protocol: dict[str, Any], shift: np.ndarray,
                      injection: np.ndarray, projection: np.ndarray
                      ) -> dict[str, Any]:
    process = protocol["synthetic_process"]
    mean_spec = process["conditional_mean"]
    observation_dimension = int(process["observation_dimension"])
    history_length = int(process["history_length"])
    burn_in = int(process["burn_in_transitions"])
    recorded = int(process["recorded_transitions"])
    total = burn_in + recorded
    a0 = np.asarray(mean_spec["A0"], dtype=np.float64)
    a2 = np.asarray(mean_spec["A2"], dtype=np.float64)
    a5 = np.asarray(mean_spec["A5"], dtype=np.float64)
    control_map = np.asarray(mean_spec["D"], dtype=np.float64)
    covariance = np.asarray(process["innovation_covariance"], dtype=np.float64)
    if (a0.shape != (observation_dimension, observation_dimension)
            or a2.shape != a0.shape or a5.shape != a0.shape
            or control_map.shape != (observation_dimension, 2)
            or covariance.shape != a0.shape):
        raise ValueError("P2-C synthetic coefficient dimensions are inconsistent")
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) * 0.5)
    if float(eigenvalues.min()) <= 0.0:
        raise ValueError("P2-C innovation covariance must be positive definite")
    innovation_factor = eigenvectors * np.sqrt(eigenvalues)
    rng = np.random.default_rng(int(process["random_seed"]))
    history = np.zeros(observation_dimension * history_length, dtype=np.float64)
    histories = np.empty((recorded, len(history)), dtype=np.float64)
    controls = np.empty((recorded, 2), dtype=np.float64)
    x_target = np.empty((recorded, observation_dimension), dtype=np.float64)
    h_target = np.empty_like(histories)
    z_current = np.empty((recorded, projection.shape[0]), dtype=np.float64)
    z_target = np.empty_like(z_current)
    maximum_shift_error = 0.0
    for transition in range(total):
        control = _control(transition)
        x_next = (
            a0 @ history[:observation_dimension]
            + a2 @ history[2 * observation_dimension:3 * observation_dimension]
            + a5 @ history[5 * observation_dimension:6 * observation_dimension]
            + control_map @ control
            + innovation_factor @ rng.standard_normal(observation_dimension)
        )
        h_next = shift @ history + injection @ x_next
        exact_shift = np.concatenate((x_next, history[:-observation_dimension]))
        maximum_shift_error = max(
            maximum_shift_error, float(np.max(np.abs(h_next - exact_shift)))
        )
        if transition >= burn_in:
            index = transition - burn_in
            histories[index] = history
            controls[index] = control
            x_target[index] = x_next
            h_target[index] = h_next
            z_current[index] = projection @ history
            z_target[index] = projection @ h_next
        history = h_next
    maximum_projection_error = max(
        float(np.max(np.abs(z_current - histories @ projection.T))),
        float(np.max(np.abs(z_target - h_target @ projection.T))),
    )
    return {
        "history": histories,
        "control": controls,
        "x_target": x_target,
        "h_target": h_target,
        "z_current": z_current,
        "z_target": z_target,
        "maximum_shift_error": maximum_shift_error,
        "maximum_projection_error": maximum_projection_error,
        "innovation_covariance_true": covariance,
    }


def _standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    return (x - mean) / scale, mean, scale


def _select_alpha(x: np.ndarray, y: np.ndarray, fit_interval: tuple[int, int],
                  validation_interval: tuple[int, int],
                  ridge_grid: tuple[float, ...]) -> dict[str, Any]:
    fit_start, fit_stop = fit_interval
    validation_start, validation_stop = validation_interval
    if fit_stop <= fit_start or validation_stop <= validation_start:
        raise ValueError("P2-C alpha-selection blocks must be nonempty")
    x_fit = x[fit_start:fit_stop]
    y_fit = y[fit_start:fit_stop]
    x_validation = x[validation_start:validation_stop]
    y_validation = y[validation_start:validation_stop]
    x_fit_scaled, x_mean, x_scale = _standardize(x_fit)
    x_validation_scaled = (x_validation - x_mean) / x_scale
    y_mean = y_fit.mean(axis=0)
    y_scale = np.maximum(y_fit.std(axis=0), np.finfo(np.float64).eps)
    y_fit_centered = y_fit - y_mean
    gram = x_fit_scaled.T @ x_fit_scaled / len(x_fit_scaled)
    cross = x_fit_scaled.T @ y_fit_centered / len(x_fit_scaled)
    scores = {}
    for alpha in ridge_grid:
        beta = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), cross)
        prediction = x_validation_scaled @ beta + y_mean
        scores[str(alpha)] = float(np.mean(((prediction - y_validation) / y_scale) ** 2))
    selected = min(ridge_grid, key=lambda alpha: (scores[str(alpha)], alpha))
    return {
        "alpha": float(selected),
        "validation_scores": scores,
        "fit_rows": int(fit_stop - fit_start),
        "purged_rows": int(validation_start - fit_stop),
        "validation_rows": int(validation_stop - validation_start),
    }


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> dict[str, Any]:
    x_scaled, x_mean, x_scale = _standardize(x)
    y_mean = y.mean(axis=0)
    y_centered = y - y_mean
    gram = x_scaled.T @ x_scaled / len(x_scaled)
    cross = x_scaled.T @ y_centered / len(x_scaled)
    beta = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), cross)
    return {"x_mean": x_mean, "x_scale": x_scale, "y_mean": y_mean, "beta": beta}


def _predict(model: dict[str, Any], x: np.ndarray) -> np.ndarray:
    return ((x - model["x_mean"]) / model["x_scale"]) @ model["beta"] + model["y_mean"]


def _risk(prediction: np.ndarray, target: np.ndarray) -> float:
    if prediction.shape != target.shape:
        raise ValueError("P2-C prediction and target shapes differ")
    return float(np.mean(np.sum((prediction - target) ** 2, axis=1)))


def _residual_covariance(model: dict[str, Any], x: np.ndarray,
                         y: np.ndarray) -> np.ndarray:
    residual = y - _predict(model, x)
    residual = residual - residual.mean(axis=0)
    covariance = residual.T @ residual / len(residual)
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = 1e-12 * max(float(np.trace(covariance)), 1.0)
    if float(eigenvalues.min()) < -tolerance:
        raise ValueError("P2-C learned innovation covariance is not positive semidefinite")
    return (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T


def _rollout_scores(protocol: dict[str, Any], data: dict[str, Any],
                    shift: np.ndarray, injection: np.ndarray,
                    projection: np.ndarray, full_model: dict[str, Any],
                    state_z_model: dict[str, Any], innovation_covariance: np.ndarray
                    ) -> dict[str, Any]:
    process = protocol["synthetic_process"]
    calibration_start, calibration_stop = map(
        int, protocol["temporal_design"]["calibration_transition_indices_half_open"]
    )
    observation_dimension = int(process["observation_dimension"])
    rollout_count = int(protocol["scoring"]["rollout_count"])
    seed_base = int(protocol["rollout_seed_base"])
    factor = np.linalg.cholesky(innovation_covariance)
    control = data["control"][calibration_start:calibration_stop]
    x_truth = data["x_target"][calibration_start:calibration_stop]
    z_truth = data["z_target"][calibration_start:calibration_stop]
    x_sum = np.zeros_like(x_truth)
    z_sum = np.zeros_like(z_truth)
    max_shift_error = 0.0
    max_projection_error = 0.0
    for rollout in range(rollout_count):
        rng = np.random.default_rng(seed_base + rollout)
        history = data["history"][calibration_start].copy()
        for index, u in enumerate(control):
            feature = np.concatenate((history, u))[None, :]
            x_next = _predict(full_model, feature)[0] + factor @ rng.standard_normal(observation_dimension)
            h_next = shift @ history + injection @ x_next
            exact_shift = np.concatenate((x_next, history[:-observation_dimension]))
            max_shift_error = max(
                max_shift_error, float(np.max(np.abs(h_next - exact_shift)))
            )
            x_sum[index] += x_next
            z_next = projection @ h_next
            max_projection_error = max(
                max_projection_error,
                float(np.max(np.abs(z_next - h_next @ projection.T))),
            )
            z_sum[index] += z_next
            history = h_next
    x_ensemble_mean = x_sum / rollout_count
    z_ensemble_mean = z_sum / rollout_count

    state_z = data["z_current"][calibration_start].copy()
    state_z_prediction = np.empty_like(z_truth)
    for index, u in enumerate(control):
        feature = np.concatenate((state_z, u))[None, :]
        state_z = _predict(state_z_model, feature)[0]
        state_z_prediction[index] = state_z
    return {
        "rollout_count": rollout_count,
        "transitions_per_rollout": int(calibration_stop - calibration_start),
        "full_generator_ensemble_mean_x_risk": _risk(x_ensemble_mean, x_truth),
        "full_generator_ensemble_mean_z_risk": _risk(z_ensemble_mean, z_truth),
        "state_only_z_recursive_risk": _risk(state_z_prediction, z_truth),
        "maximum_shift_update_abs_error": max_shift_error,
        "maximum_projection_abs_error": max_projection_error,
    }


def run_analysis(protocol_path: Path, output_path: Path) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    _validate_protocol(protocol)
    process = protocol["synthetic_process"]
    temporal = protocol["temporal_design"]
    learned = protocol["learned_models"]
    observation_dimension = int(process["observation_dimension"])
    history_length = int(process["history_length"])
    shift, injection = _shift_register_matrices(observation_dimension, history_length)
    projection = _projection(protocol)
    projection_orthogonality_error = float(
        np.max(np.abs(projection @ projection.T - np.eye(projection.shape[0])))
    )
    if projection_orthogonality_error > 1e-12:
        raise AssertionError("synthetic projection rows are not orthonormal")

    data = _generate_process(protocol, shift, injection, projection)
    if data["maximum_shift_error"] > 1e-12:
        raise AssertionError("synthetic truth violates the exact shift-register update")
    if data["maximum_projection_error"] > 1e-12:
        raise AssertionError("synthetic truth violates Z=B H")
    history = data["history"]
    control = data["control"]
    z_current = data["z_current"]
    features_full = np.concatenate((history, control), axis=1)
    features_state = np.concatenate((z_current, control), axis=1)
    targets = {
        "full_new_observation": (features_full, data["x_target"]),
        "state_only_new_observation": (features_state, data["x_target"]),
        "state_only_projected_state": (features_state, data["z_target"]),
    }
    fit_interval = tuple(map(int, temporal["alpha_fit_indices_half_open"]))
    validation_interval = tuple(map(int, temporal["alpha_validation_indices_half_open"]))
    train_interval = tuple(map(int, temporal["train_transition_indices_half_open"]))
    ridge_grid = tuple(map(float, learned["ridge_grid"]))
    selected = {}
    models = {}
    fit_diagnostics = {}
    for name, (features, target) in targets.items():
        selection = _select_alpha(
            features, target, fit_interval, validation_interval, ridge_grid
        )
        selected[name] = selection["alpha"]
        fit_diagnostics[name] = selection
        train_features = features[train_interval[0]:train_interval[1]]
        train_target = target[train_interval[0]:train_interval[1]]
        models[name] = _fit_ridge(train_features, train_target, selection["alpha"])

    calibration_start, calibration_stop = map(
        int, temporal["calibration_transition_indices_half_open"]
    )
    calibration_slice = slice(calibration_start, calibration_stop)
    full_x_prediction = _predict(models["full_new_observation"], features_full[calibration_slice])
    state_x_prediction = _predict(models["state_only_new_observation"], features_state[calibration_slice])
    state_z_prediction = _predict(models["state_only_projected_state"], features_state[calibration_slice])
    next_history_prediction = (
        history[calibration_slice] @ shift.T
        + full_x_prediction @ injection.T
    )
    full_z_prediction = next_history_prediction @ projection.T
    one_step = {
        "full_generator_new_x_risk": _risk(full_x_prediction, data["x_target"][calibration_slice]),
        "state_only_new_x_risk": _risk(state_x_prediction, data["x_target"][calibration_slice]),
        "full_generator_projected_z_risk": _risk(full_z_prediction, data["z_target"][calibration_slice]),
        "state_only_projected_z_risk": _risk(state_z_prediction, data["z_target"][calibration_slice]),
    }
    one_step["new_x_gain_over_state_only"] = (
        one_step["state_only_new_x_risk"] - one_step["full_generator_new_x_risk"]
    )
    one_step["projected_z_gain_over_state_only"] = (
        one_step["state_only_projected_z_risk"] - one_step["full_generator_projected_z_risk"]
    )
    residual_covariance = _residual_covariance(
        models["full_new_observation"],
        features_full[train_interval[0]:train_interval[1]],
        data["x_target"][train_interval[0]:train_interval[1]],
    )
    rollout = _rollout_scores(
        protocol, data, shift, injection, projection,
        models["full_new_observation"], models["state_only_projected_state"],
        residual_covariance,
    )
    if (data["maximum_shift_error"] > 1e-12
            or rollout["maximum_shift_update_abs_error"] > 1e-12
            or rollout["maximum_projection_abs_error"] > 1e-12):
        raise AssertionError("P2-C rollout violates shift or projection invariants")
    if not all(np.isfinite(value) for value in (*one_step.values(), *rollout.values())
               if isinstance(value, (int, float))):
        raise ValueError("P2-C score output contains non-finite values")

    projection_bytes = np.ascontiguousarray(projection).view(np.uint8)
    model_reports = {
        name: {key: value.tolist() for key, value in model.items()}
        for name, model in models.items()
    }
    report = {
        "schema": "magi_p2c_synthetic_shift_register_result_v1",
        "status": "completed_synthetic_only",
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "projection_array_sha256": hashlib.sha256(projection_bytes).hexdigest(),
        "dimensions": {
            "observation_x": observation_dimension,
            "history_h": int(history.shape[1]),
            "projected_z": int(projection.shape[0]),
            "full_model_features": int(features_full.shape[1]),
            "state_only_features": int(features_state.shape[1]),
        },
        "data_access": {
            "empirical_files_read": False,
            "g3_e_confirmation_arrays_loaded": False,
            "g3_e_confirmation_metrics_used": False,
            "g3_test_npz_loaded": False,
        },
        "alpha_selection": fit_diagnostics,
        "selected_alpha": selected,
        "learned_ridge_models": model_reports,
        "learned_innovation_covariance": residual_covariance.tolist(),
        "one_step_calibration_risk": one_step,
        "free_running_calibration_rollout": rollout,
        "invariants": {
            "projection_row_orthogonality_max_abs_error": projection_orthogonality_error,
            "recorded_truth_shift_update_max_abs_error": data["maximum_shift_error"],
            "recorded_truth_projection_max_abs_error": data["maximum_projection_error"],
            "rollout_shift_update_max_abs_error": rollout["maximum_shift_update_abs_error"],
            "rollout_projection_max_abs_error": rollout["maximum_projection_abs_error"],
            "all_reported_scores_finite": True,
        },
        "interpretation": "Synthetic observation-process engineering result only; X is not calcium or a biological latent state. No MAGI integration, G3-E endpoint change, G4 unblocking, or 192D training.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_analysis(args.protocol, args.output)
    print(json.dumps({
        "status": report["status"],
        "output": str(args.output),
        "one_step_calibration_risk": report["one_step_calibration_risk"],
        "free_running_calibration_rollout": report["free_running_calibration_rollout"],
        "empirical_files_read": report["data_access"]["empirical_files_read"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

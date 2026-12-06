"""Train/calibration-only diagnostics for frozen Toyoshima G3 generators."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from brain_moe_pinn.core.stochastic_kda import SpectralStochasticKDA
from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    OU_DECAY,
    SpectralTransitionModel,
    _noise_at_level,
    _slice_control_path,
    _stable_cholesky,
)
from brain_moe_pinn.diagnostics.toyoshima_transfer import TransitionBatch


def _summary(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = array[np.isfinite(array)]
    return {
        "count": int(array.size),
        "nonfinite_count": int(array.size - finite.size),
        "mean": float(np.mean(finite)) if finite.size else None,
        "p95": float(np.quantile(finite, 0.95)) if finite.size else None,
        "max": float(np.max(finite)) if finite.size else None,
    }


def mahalanobis_distance(
    states: np.ndarray, center: np.ndarray, inverse_covariance: np.ndarray,
) -> np.ndarray:
    delta = np.asarray(states, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    squared = np.einsum("ni,ij,nj->n", delta, inverse_covariance, delta)
    return np.sqrt(np.maximum(squared, 0.0))


def fit_train_support(
    samples_by_horizon: Mapping[str, np.ndarray], *, quantile: float = 0.99,
) -> dict[str, Any]:
    if not samples_by_horizon or not 0.5 < quantile < 1.0:
        raise ValueError("train support needs non-empty horizons and a valid quantile")
    arrays = [np.asarray(value, dtype=np.float64) for _, value in sorted(
        samples_by_horizon.items(), key=lambda item: float(item[0]))]
    dimension = arrays[0].shape[1]
    if any(value.ndim != 2 or value.shape[1] != dimension or len(value) < 2
           or not np.isfinite(value).all() for value in arrays):
        raise ValueError("train support arrays must be finite (n, dimension) matrices")

    horizon_weight = 1.0 / len(arrays)
    weights = np.concatenate([
        np.full(len(value), horizon_weight / len(value), dtype=np.float64)
        for value in arrays
    ])
    states = np.concatenate(arrays, axis=0)
    center = np.sum(states * weights[:, None], axis=0)
    centered = states - center
    covariance = (centered.T * weights) @ centered
    scale = max(float(np.trace(covariance)) / dimension, 1e-12)
    regularizer = max(scale * 1e-8, 1e-12)
    covariance_regularized = covariance + regularizer * np.eye(dimension)
    inverse_covariance = np.linalg.inv(covariance_regularized)
    distances_by_horizon = {
        key: mahalanobis_distance(value, center, inverse_covariance)
        for key, value in samples_by_horizon.items()
    }
    pooled_distances = np.concatenate(list(distances_by_horizon.values()))
    return {
        "center": center,
        "covariance": covariance_regularized,
        "inverse_covariance": inverse_covariance,
        "quantile": float(quantile),
        "threshold": float(np.quantile(pooled_distances, quantile)),
        "distance_summary_by_horizon": {
            key: _summary(value) for key, value in distances_by_horizon.items()
        },
        "sample_count_by_horizon": {
            key: int(len(value)) for key, value in samples_by_horizon.items()
        },
        "regularizer": regularizer,
    }


def _rate_summaries(rate: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    covariances = np.asarray(rate, dtype=np.float64)
    traces = np.trace(covariances, axis1=1, axis2=2)
    max_eigenvalues = np.full(len(covariances), np.nan, dtype=np.float64)
    for index, covariance in enumerate(covariances):
        if np.isfinite(covariance).all():
            max_eigenvalues[index] = float(np.linalg.eigvalsh(covariance)[-1])
    return _summary(traces), _summary(max_eigenvalues)


def _field_summary(
    states: np.ndarray,
    drift: np.ndarray,
    predicted_rate: np.ndarray,
    used_rate: np.ndarray,
    support: Mapping[str, Any],
) -> dict[str, Any]:
    predicted_trace, predicted_max_eigenvalue = _rate_summaries(predicted_rate)
    used_trace, used_max_eigenvalue = _rate_summaries(used_rate)
    support_distance = mahalanobis_distance(
        states, support["center"], support["inverse_covariance"])
    return {
        "state_norm": _summary(np.linalg.norm(states, axis=1)),
        "generator_drift_norm": _summary(np.linalg.norm(drift, axis=1)),
        "train_support_mahalanobis": _summary(support_distance),
        "predicted_diffusion_trace": predicted_trace,
        "predicted_diffusion_max_eigenvalue": predicted_max_eigenvalue,
        "used_diffusion_trace": used_trace,
        "used_diffusion_max_eigenvalue": used_max_eigenvalue,
        "support_exit_count": int(np.count_nonzero(
            support_distance > float(support["threshold"]))),
        "support_distance_values": support_distance,
    }


def teacher_forced_diagnostics(
    model: SpectralTransitionModel,
    batch: TransitionBatch,
    support: Mapping[str, Any],
) -> dict[str, Any]:
    prediction = model.predict(batch)
    uncalibrated_prediction = model.predict(batch, apply_calibration=False)
    fields = _field_summary(
        batch.current, prediction["generator_drift"], prediction["diffusion_rate"],
        prediction["diffusion_rate"], support)
    fields.pop("support_distance_values")
    uncalibrated_trace, uncalibrated_max_eigenvalue = _rate_summaries(
        uncalibrated_prediction["diffusion_rate"])
    fields["uncalibrated_diffusion_trace"] = uncalibrated_trace
    fields["uncalibrated_diffusion_max_eigenvalue"] = uncalibrated_max_eigenvalue
    return {
        "transition_count": int(batch.size),
        "horizon_s": float(np.mean(batch.tau_s)),
        "calibrated_diffusion_rate_used_for_paths": True,
        "fields": fields,
    }


def select_matched_starts(
    segment: Mapping[str, np.ndarray],
    batch: TransitionBatch,
    *,
    requested_rollout_steps: int,
) -> dict[str, Any]:
    z = np.asarray(segment["z"], dtype=np.float64)
    intervals = np.asarray(segment["trial_intervals"], dtype=np.int64).reshape(-1, 2)
    width = int(np.asarray(segment["embed_width_frames"]).item())
    lag_frames = int(batch.lag_frames)
    labels = np.full(len(z), -1, dtype=np.int64)
    for trial_id, (raw_lo, raw_hi) in enumerate(intervals):
        occurrence_lo = max(int(raw_lo) - width + 1, 0)
        occurrence_hi = min(int(raw_hi) - width + 1, len(z))
        if occurrence_hi > occurrence_lo:
            labels[occurrence_lo:occurrence_hi] = trial_id

    controls_by_start = {
        int(start): path for start, path in zip(
            batch.start_occurrence_indices, batch.control_path)
    }
    frames_by_start = {
        int(start): int(frame) for start, frame in zip(
            batch.start_occurrence_indices, batch.start_frame_indices)
    }
    candidates_by_trial: dict[int, list[tuple[int, int]]] = {}
    for trial_id in range(len(intervals)):
        candidates = []
        for start in controls_by_start:
            if labels[start] != trial_id:
                continue
            available = 0
            while available < requested_rollout_steps:
                target = start + (available + 1) * lag_frames
                if target >= len(z) or labels[target] != trial_id:
                    break
                available += 1
            if available >= 2:
                candidates.append((start, available))
        if candidates:
            candidates_by_trial[trial_id] = sorted(candidates)

    if not candidates_by_trial:
        return {
            "status": "insufficient_within_interval_sequence",
            "requested_rollout_steps": int(requested_rollout_steps),
            "rollout_steps": 0,
            "start_records": [],
            "excluded_trial_blocks": [
                {
                    "trial_id": trial_id,
                    "status": (
                        "no_projected_occurrences"
                        if not np.any(labels == trial_id)
                        else "insufficient_within_trial_sequence"),
                }
                for trial_id in range(len(intervals))
            ],
            "control_paths": np.empty((0, 0, batch.control_path.shape[1])),
        }

    rollout_steps = min(
        requested_rollout_steps,
        max(available for values in candidates_by_trial.values()
            for _, available in values),
    )
    starts = []
    excluded = []
    for trial_id in range(len(intervals)):
        candidates = candidates_by_trial.get(trial_id, [])
        eligible = [item for item in candidates if item[1] >= rollout_steps]
        if not eligible:
            excluded.append({
                "trial_id": trial_id,
                "status": "insufficient_for_common_rollout_length",
                "max_available_rollout_steps": max(
                    (available for _, available in candidates), default=0),
            })
            continue
        starts.append((trial_id, *eligible[len(eligible) // 2]))

    controls = np.stack([
        [controls_by_start[start + step * lag_frames] for start in
         (item[1] for item in starts)]
        for step in range(rollout_steps)
    ])
    start_records = [
        {
            "trial_id": trial_id,
            "start_occurrence_index": start,
            "start_frame_index": frames_by_start[start],
            "available_rollout_steps": available,
        }
        for trial_id, start, available in starts
    ]
    return {
        "status": "scored",
        "requested_rollout_steps": int(requested_rollout_steps),
        "rollout_steps": int(rollout_steps),
        "start_records": start_records,
        "excluded_trial_blocks": excluded,
        "control_paths": controls,
    }


def _support_exits(
    first_exit: np.ndarray,
    start_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    per_start = []
    for index, record in enumerate(start_records):
        values = first_exit[index]
        exited = values[values >= 0]
        per_start.append({
            "trial_id": int(record["trial_id"]),
            "start_occurrence_index": int(record["start_occurrence_index"]),
            "path_count": int(values.size),
            "exited_path_count": int(exited.size),
            "never_exited_path_count": int(values.size - exited.size),
            "first_exit_step_values": [
                int(value) if value >= 0 else None for value in values
            ],
            "first_exit_step_summary": _summary(exited),
        })
    all_values = first_exit.reshape(-1)
    exited = all_values[all_values >= 0]
    return {
        "path_count": int(all_values.size),
        "exited_path_count": int(exited.size),
        "never_exited_path_count": int(all_values.size - exited.size),
        "first_exit_step_summary": _summary(exited),
        "by_start": per_start,
    }


class _PrecomputedNormals:
    def __init__(self, normals: Sequence[np.ndarray]):
        self._normals = list(normals)
        self._index = 0

    def standard_normal(self, shape: tuple[int, ...]) -> np.ndarray:
        if self._index >= len(self._normals):
            raise RuntimeError("model.draw requested more normal arrays than expected")
        values = self._normals[self._index]
        self._index += 1
        if tuple(shape) != values.shape:
            raise ValueError("precomputed KDA noise shape differs from model.draw request")
        return values.copy()

    @property
    def consumed(self) -> int:
        return self._index


def _initial_states(initial: np.ndarray, path_count: int) -> np.ndarray:
    return np.repeat(np.asarray(initial, dtype=np.float64)[:, None, :],
                     path_count, axis=1)




def simulate_original_stochastic_free_run(
    model: SpectralTransitionModel,
    initial: np.ndarray,
    control_paths: np.ndarray,
    horizon_s: float,
    path_count: int,
    support: Mapping[str, Any],
    noise_by_macro_step: Sequence[np.ndarray],
    start_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], np.ndarray]:
    starts = np.asarray(initial, dtype=np.float64)
    rollout_steps = int(control_paths.shape[0])
    states_3d = _initial_states(starts, path_count)
    states = states_3d.reshape(-1, model.dimension)
    initial_distances = mahalanobis_distance(
        states, support["center"], support["inverse_covariance"])
    first_exit = np.where(
        initial_distances.reshape(len(starts), path_count) > support["threshold"], 0, -1)
    rng = _PrecomputedNormals(noise_by_macro_step)
    per_step = []
    for macro_step in range(rollout_steps):
        controls = np.repeat(control_paths[macro_step][:, None, :], path_count, axis=1)
        controls = controls.reshape(-1, controls.shape[-1])
        history = np.empty((len(states), 0, model.dimension), dtype=np.float64)
        prediction = model.predict_arrays(
            states, history, controls,
            np.full(len(states), horizon_s, dtype=np.float64))
        used_rate = prediction["diffusion_rate"]
        fields = _field_summary(
            states, prediction["generator_drift"], prediction["diffusion_rate"],
            used_rate, support)
        fields.pop("support_distance_values")
        fields["support_exit_fraction"] = fields["support_exit_count"] / len(states)
        per_step.append({
            "step_index": macro_step + 1,
            "macro_step": macro_step + 1,
            "substep": 1,
            "elapsed_time_s": float((macro_step + 1) * horizon_s),
            **fields,
        })
        next_states = model.draw(
            states, history, controls,
            np.full(len(states), horizon_s, dtype=np.float64), 1, rng)[:, 0, :]
        next_distances = mahalanobis_distance(
            next_states, support["center"], support["inverse_covariance"])
        exits = first_exit.reshape(-1)
        newly_exited = (exits < 0) & (next_distances > support["threshold"])
        exits[newly_exited] = macro_step + 1
        per_step[-1]["first_support_exit_fraction_by_this_step"] = float(
            np.mean(exits >= 0))
        states = next_states
    if rng.consumed != rollout_steps:
        raise RuntimeError("model.draw did not consume one noise array per macro step")
    terminal = states.reshape(len(starts), path_count, model.dimension)
    terminal_distances = mahalanobis_distance(
        states, support["center"], support["inverse_covariance"])
    report = {
        "status": "scored",
        "mode": "original_model_draw_stochastic",
        "first_support_exit_step_unit": "native_macro_steps",
        "integration_level": 1,
        "rollout_steps": rollout_steps,
        "matched_starts_and_controls": True,
        "per_step": per_step,
        "first_support_exit": _support_exits(first_exit, start_records),
        "terminal_state_norm": _summary(np.linalg.norm(terminal.reshape(-1, model.dimension), axis=1)),
        "terminal_train_support_mahalanobis": _summary(terminal_distances),
        "terminal_support_exit_fraction": float(np.mean(
            terminal_distances > support["threshold"])),
    }
    return report, terminal


def simulate_refinement_level(
    model: SpectralTransitionModel,
    initial: np.ndarray,
    control_paths: np.ndarray,
    horizon_s: float,
    path_count: int,
    support: Mapping[str, Any],
    fixed_diffusion_rate: np.ndarray,
    base_noise: np.ndarray,
    level: int,
    mode: str,
    start_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], np.ndarray]:
    if mode not in {
        "deterministic", "state_dependent_diffusion",
        "state_dependent_diffusion_uncalibrated", "fixed_train_diffusion",
    }:
        raise ValueError(f"unknown integration mode: {mode}")
    if level < 1 or base_noise.shape[3] % level:
        raise ValueError("integration level must divide the reference noise grid")
    if mode == "fixed_train_diffusion":
        fixed_diffusion_rate = np.asarray(fixed_diffusion_rate, dtype=np.float64)
        if fixed_diffusion_rate.shape != (model.dimension, model.dimension):
            raise ValueError("fixed diffusion rate must be a square state covariance")

    starts = np.asarray(initial, dtype=np.float64)
    n_starts = len(starts)
    rollout_steps = int(control_paths.shape[0])
    states = _initial_states(starts, path_count).reshape(-1, model.dimension)
    initial_distances = mahalanobis_distance(
        states, support["center"], support["inverse_covariance"])
    first_exit = np.where(
        initial_distances.reshape(n_starts, path_count) > support["threshold"], 0, -1)
    dimension = model.dimension
    kda = SpectralStochasticKDA([OU_DECAY] * dimension, max_dense_dim=64)
    per_step = []
    step_index = 0
    for macro_step in range(rollout_steps):
        coarse_noise = _noise_at_level(
            base_noise[macro_step], level, horizon_s, kda=True)
        controls_by_start = np.asarray(control_paths[macro_step], dtype=np.float64)
        controls = np.repeat(controls_by_start[:, None, :], path_count, axis=1)
        for substep in range(level):
            local_control = _slice_control_path(
                controls.reshape(-1, controls.shape[-1]),
                substep / level, (substep + 1) / level)
            history = np.empty((len(states), 0, dimension), dtype=np.float64)
            prediction = model.predict_arrays(
                states, history, local_control,
                np.full(len(states), horizon_s, dtype=np.float64),
                apply_calibration=(mode != "state_dependent_diffusion_uncalibrated"))
            predicted_rate = prediction["diffusion_rate"]
            if mode in {
                "state_dependent_diffusion",
                "state_dependent_diffusion_uncalibrated",
            }:
                used_rate = predicted_rate
            elif mode == "fixed_train_diffusion":
                used_rate = np.broadcast_to(
                    fixed_diffusion_rate, (len(states), dimension, dimension))
            else:
                used_rate = np.zeros_like(predicted_rate)
            fields = _field_summary(
                states, prediction["generator_drift"], predicted_rate,
                used_rate, support)
            support_distance = fields.pop("support_distance_values")
            step_index += 1
            per_step.append({
                "step_index": step_index,
                "macro_step": macro_step + 1,
                "substep": substep + 1,
                "elapsed_time_s": float(
                    macro_step * horizon_s + (substep + 1) * horizon_s / level),
                **fields,
            })

            if mode == "deterministic":
                factor = np.zeros((len(states), dimension, 1), dtype=np.float64)
                sample = False
                noise = None
            else:
                factor = _stable_cholesky(used_rate)
                sample = True
                noise = coarse_noise[:, :, substep, :].reshape(-1, dimension)
            output = kda(
                torch.as_tensor(states, dtype=torch.float64),
                torch.full((len(states),), horizon_s / level, dtype=torch.float64),
                drift=torch.as_tensor(prediction["generator_drift"], dtype=torch.float64),
                factor=torch.as_tensor(factor, dtype=torch.float64),
                diag_std=torch.zeros((len(states), dimension), dtype=torch.float64),
                sample=sample,
                noise=(torch.as_tensor(noise, dtype=torch.float64)
                       if noise is not None else None),
            )
            next_states = output["z_next"].detach().cpu().numpy()
            next_distances = mahalanobis_distance(
                next_states, support["center"], support["inverse_covariance"])
            exits = first_exit.reshape(-1)
            newly_exited = (exits < 0) & (next_distances > support["threshold"])
            exits[newly_exited] = step_index
            per_step[-1]["support_exit_fraction"] = float(np.mean(
                support_distance > support["threshold"]))
            per_step[-1]["first_support_exit_fraction_by_this_step"] = float(
                np.mean(exits >= 0))
            states = next_states

    terminal = states.reshape(n_starts, path_count, dimension)
    terminal_distances = mahalanobis_distance(
        states, support["center"], support["inverse_covariance"])
    report = {
        "status": "scored",
        "mode": mode,
        "integration_level": int(level),
        "first_support_exit_step_unit": "integration_substeps",
        "generator_horizon_context_s": float(horizon_s),
        "rollout_steps": rollout_steps,
        "matched_starts_and_controls": True,
        "common_random_numbers_reference_steps": int(base_noise.shape[3]),
        "per_step": per_step,
        "first_support_exit": _support_exits(first_exit, start_records),
        "terminal_state_norm": _summary(np.linalg.norm(terminal.reshape(-1, dimension), axis=1)),
        "terminal_train_support_mahalanobis": _summary(terminal_distances),
        "terminal_support_exit_fraction": float(np.mean(
            terminal_distances > support["threshold"])),
    }
    return report, terminal

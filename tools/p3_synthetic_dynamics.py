"""Shared linear-Gaussian mechanics for the synthetic P3 audits."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class HistoryModel:
    """Affine Gaussian transition for the exact delay-register history H."""

    transition: np.ndarray
    control: np.ndarray
    offset: np.ndarray
    innovation_covariance: np.ndarray
    projection: np.ndarray


def control_at(global_transition: int) -> np.ndarray:
    return np.array([
        np.sin(2.0 * np.pi * global_transition / 37.0),
        np.cos(2.0 * np.pi * global_transition / 83.0),
    ], dtype=np.float64)


def _history_matrices(observation_dimension: int,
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


def _projection(process: dict[str, Any]) -> np.ndarray:
    state_dimension = int(process["history_state_dimension"])
    projected_dimension = int(process["projected_state_dimension"])
    seed = int(process["projection"]["seed"])
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(
        rng.standard_normal((state_dimension, projected_dimension)), mode="reduced"
    )
    return q.T.copy()


def _model(shift: np.ndarray, injection: np.ndarray, projection: np.ndarray,
           observation_map: np.ndarray, control_map: np.ndarray,
           offset: np.ndarray, innovation_covariance: np.ndarray) -> HistoryModel:
    return HistoryModel(
        transition=shift + injection @ observation_map,
        control=injection @ control_map,
        offset=injection @ offset,
        innovation_covariance=injection @ innovation_covariance @ injection.T,
        projection=projection,
    )


def load_models(audit_protocol: dict[str, Any]) -> tuple[HistoryModel, HistoryModel,
                                                           dict[str, Any]]:
    """Load the pinned P2-C generator and its saved, read-only learned model."""
    source = audit_protocol["source_artifacts"]
    protocol_path = ROOT / source["generator_protocol"]
    result_path = ROOT / source["saved_model_result"]
    protocol_bytes = protocol_path.read_bytes()
    result_bytes = result_path.read_bytes()
    if hashlib.sha256(protocol_bytes).hexdigest() != source["generator_protocol_sha256"]:
        raise ValueError("P2-C generator protocol hash differs from frozen P3 protocol")
    if hashlib.sha256(result_bytes).hexdigest() != source["saved_model_result_sha256"]:
        raise ValueError("saved P2-C model result hash differs from frozen P3 protocol")
    p2_protocol = json.loads(protocol_bytes)
    p2_result = json.loads(result_bytes)
    if p2_result.get("protocol_sha256") != source["generator_protocol_sha256"]:
        raise ValueError("saved P2-C result does not identify the pinned generator protocol")

    process = p2_protocol["synthetic_process"]
    observation_dimension = int(process["observation_dimension"])
    history_length = int(process["history_length"])
    shift, injection = _history_matrices(observation_dimension, history_length)
    projection = _projection(process)
    projection_hash = hashlib.sha256(
        np.ascontiguousarray(projection).view(np.uint8)
    ).hexdigest()
    if projection_hash != source["projection_array_sha256"]:
        raise ValueError("regenerated projection differs from pinned P2-C projection")
    if not np.allclose(projection @ projection.T,
                       np.eye(projection.shape[0]), rtol=0.0, atol=1e-12):
        raise ValueError("P2-C projection rows are not orthonormal")

    mean_spec = process["conditional_mean"]
    true_map = np.zeros((observation_dimension,
                         observation_dimension * history_length), dtype=np.float64)
    for block, key in ((0, "A0"), (2, "A2"), (5, "A5")):
        start = block * observation_dimension
        true_map[:, start:start + observation_dimension] = np.asarray(
            mean_spec[key], dtype=np.float64
        )
    true_control = np.asarray(mean_spec["D"], dtype=np.float64)
    true_covariance = np.asarray(process["innovation_covariance"], dtype=np.float64)
    true_model = _model(
        shift, injection, projection, true_map, true_control,
        np.zeros(observation_dimension, dtype=np.float64), true_covariance,
    )

    saved = p2_result["learned_ridge_models"]["full_new_observation"]
    beta = np.asarray(saved["beta"], dtype=np.float64)
    x_mean = np.asarray(saved["x_mean"], dtype=np.float64)
    x_scale = np.asarray(saved["x_scale"], dtype=np.float64)
    y_mean = np.asarray(saved["y_mean"], dtype=np.float64)
    feature_count = history_length * observation_dimension + true_control.shape[1]
    if (beta.shape != (feature_count, observation_dimension)
            or x_mean.shape != (feature_count,)
            or x_scale.shape != (feature_count,)
            or y_mean.shape != (observation_dimension,)
            or not np.all(np.isfinite(beta))
            or not np.all(np.isfinite(x_mean))
            or not np.all(np.isfinite(x_scale))
            or np.any(x_scale <= 0.0)
            or not np.all(np.isfinite(y_mean))):
        raise ValueError("saved P2-C ridge model has invalid dimensions or values")
    coefficient = beta / x_scale[:, None]
    learned_map = coefficient[:history_length * observation_dimension].T
    learned_control = coefficient[history_length * observation_dimension:].T
    learned_offset = y_mean - x_mean @ coefficient
    learned_covariance = np.asarray(
        p2_result["learned_innovation_covariance"], dtype=np.float64
    )
    if learned_covariance.shape != (observation_dimension, observation_dimension):
        raise ValueError("saved P2-C innovation covariance has invalid dimensions")
    if (not np.all(np.isfinite(learned_covariance))
            or not np.allclose(learned_covariance, learned_covariance.T,
                               rtol=0.0, atol=1e-12)):
        raise ValueError("saved P2-C innovation covariance is not finite symmetric")
    learned_model = _model(
        shift, injection, projection, learned_map, learned_control,
        learned_offset, learned_covariance,
    )
    return true_model, learned_model, p2_protocol


def stationary_covariance(model: HistoryModel, *, tolerance: float = 1e-13,
                          residual_tolerance: float = 1e-12,
                          max_iterations: int = 100_000
                          ) -> tuple[np.ndarray, float, int]:
    """Solve P=F P F.T+Q by fixed-point iteration without spectral checks."""
    dimension = model.transition.shape[0]
    covariance = np.zeros((dimension, dimension), dtype=np.float64)
    for iteration in range(1, max_iterations + 1):
        updated = (model.transition @ covariance @ model.transition.T
                   + model.innovation_covariance)
        updated = (updated + updated.T) * 0.5
        denominator = max(float(np.linalg.norm(updated, ord="fro")),
                          float(np.linalg.norm(model.innovation_covariance, ord="fro")),
                          np.finfo(np.float64).tiny)
        relative_change = float(np.linalg.norm(updated - covariance, ord="fro")) / denominator
        covariance = updated
        if relative_change <= tolerance:
            break
    else:
        raise RuntimeError("discrete Lyapunov fixed-point iteration did not converge")
    residual = covariance - model.transition @ covariance @ model.transition.T \
        - model.innovation_covariance
    residual_scale = max(float(np.linalg.norm(covariance, ord="fro")),
                         float(np.linalg.norm(model.innovation_covariance, ord="fro")),
                         np.finfo(np.float64).tiny)
    relative_residual = float(np.linalg.norm(residual, ord="fro")) / residual_scale
    if relative_residual > residual_tolerance:
        raise RuntimeError("discrete Lyapunov residual exceeds tolerance")
    return covariance, relative_residual, iteration


def deterministic_mean(model: HistoryModel, start_index: int) -> np.ndarray:
    """Mean at a global control index, initialized from H_0=0."""
    mean = np.zeros(model.transition.shape[0], dtype=np.float64)
    for index in range(start_index):
        mean = (model.transition @ mean + model.control @ control_at(index)
                + model.offset)
    return mean


def covariance_factor(covariance: np.ndarray, *, relative_tolerance: float = 1e-10
                      ) -> tuple[np.ndarray, int]:
    """Return a factor restricted to positive covariance support and its rank."""
    symmetric = (covariance + covariance.T) * 0.5
    values, vectors = np.linalg.eigh(symmetric)
    largest = max(float(values[-1]), 0.0) if values.size else 0.0
    tolerance = relative_tolerance * largest
    if values.size and float(values[0]) < -max(tolerance, 1e-14):
        raise ValueError("forecast covariance is not positive semidefinite")
    active = values > tolerance
    factor = vectors[:, active] * np.sqrt(np.maximum(values[active], 0.0))
    return factor, int(np.count_nonzero(active))


def gaussian_samples(mean: np.ndarray, covariance: np.ndarray, count: int,
                     rng: np.random.Generator, *, relative_tolerance: float = 1e-10
                     ) -> tuple[np.ndarray, int]:
    factor, rank = covariance_factor(covariance, relative_tolerance=relative_tolerance)
    standard = rng.standard_normal((count, rank))
    return mean + standard @ factor.T, rank


def full_history_moments(model: HistoryModel, initial_mean: np.ndarray,
                         controls: list[np.ndarray]
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Return projected conditional means/covariances after each control."""
    mean = np.asarray(initial_mean, dtype=np.float64).copy()
    covariance = np.zeros((mean.size, mean.size), dtype=np.float64)
    means = np.empty((len(controls), model.projection.shape[0]), dtype=np.float64)
    covariances = np.empty((len(controls), model.projection.shape[0],
                            model.projection.shape[0]), dtype=np.float64)
    for step, control in enumerate(controls):
        mean = model.transition @ mean + model.control @ control + model.offset
        covariance = (model.transition @ covariance @ model.transition.T
                      + model.innovation_covariance)
        covariance = (covariance + covariance.T) * 0.5
        means[step] = model.projection @ mean
        covariances[step] = model.projection @ covariance @ model.projection.T
    return means, covariances


def projected_prior(model: HistoryModel, stationary: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Return K and covariance of H conditioned on Z=B H."""
    projection = model.projection
    projected_covariance = projection @ stationary @ projection.T
    gain = np.linalg.solve(projected_covariance, projection @ stationary).T
    conditional = stationary - gain @ projection @ stationary
    conditional = (conditional + conditional.T) * 0.5
    return gain, conditional


def projected_state_moments(model: HistoryModel, initial_z: np.ndarray,
                             prior_mean: np.ndarray, gain: np.ndarray,
                             conditional_covariance: np.ndarray,
                             controls: list[np.ndarray]
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Return optimal Z-only conditional means/covariances at all horizons."""
    mean = prior_mean + gain @ (initial_z - model.projection @ prior_mean)
    covariance = conditional_covariance.copy()
    means = np.empty((len(controls), model.projection.shape[0]), dtype=np.float64)
    covariances = np.empty((len(controls), model.projection.shape[0],
                            model.projection.shape[0]), dtype=np.float64)
    for step, control in enumerate(controls):
        mean = model.transition @ mean + model.control @ control + model.offset
        covariance = (model.transition @ covariance @ model.transition.T
                      + model.innovation_covariance)
        covariance = (covariance + covariance.T) * 0.5
        means[step] = model.projection @ mean
        covariances[step] = model.projection @ covariance @ model.projection.T
    return means, covariances

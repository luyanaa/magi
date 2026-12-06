#!/usr/bin/env python3
"""P3-B: audit long-run stochastic realization and projected semigroups."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from tools.p3_synthetic_dynamics import (
    ROOT,
    HistoryModel,
    control_at,
    covariance_factor,
    deterministic_mean,
    gaussian_samples,
    load_models,
    projected_prior,
    stationary_covariance,
)

DEFAULT_PROTOCOL = ROOT / "results" / "blocker_b" / "p3_b_protocol.json"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "p3_b_long_run_distribution.json"


def _validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("schema") != "magi_p3b_long_run_distribution_protocol_v1":
        raise ValueError("unexpected P3-B protocol schema")
    if protocol.get("status") != "frozen_before_long_run_sampling":
        raise ValueError("P3-B protocol must be frozen before simulation")
    if protocol.get("revision") != 2:
        raise ValueError("P3-B revision 2 uncertainty protocol is required")
    design = protocol.get("long_run_design", {})
    transitions = int(design.get("transitions_per_trajectory", 0))
    prefixes = design.get("report_prefix_transitions")
    lags = design.get("lags")
    if (transitions <= 0 or not isinstance(prefixes, list)
            or any(not isinstance(length, int) or length <= 0 or length > transitions
                   for length in prefixes)):
        raise ValueError("P3-B prefix lengths must be within the simulated trajectory")
    if (not isinstance(lags, list) or not lags
            or any(not isinstance(lag, int) or lag <= 0 or lag >= transitions for lag in lags)
            or lags != sorted(set(lags))):
        raise ValueError("P3-B lags must be positive, unique, increasing, and simulated")
    periodogram = design.get("periodogram", {})
    segment = int(periodogram.get("segment_length", 0))
    overlap = int(periodogram.get("segment_overlap", -1))
    if segment <= 0 or overlap < 0 or overlap >= segment or segment > transitions:
        raise ValueError("P3-B periodogram segment/overlap is invalid")


def _output_matrix(model: HistoryModel, output: str) -> np.ndarray:
    if output == "X":
        matrix = np.zeros((3, model.transition.shape[0]), dtype=np.float64)
        matrix[:, :3] = np.eye(3)
        return matrix
    if output == "Z":
        return model.projection.copy()
    raise ValueError(f"unknown P3-B output {output!r}")


def _deterministic_mean_path(model: HistoryModel, start: int,
                             transitions: int) -> np.ndarray:
    means = np.empty((transitions + 1, model.transition.shape[0]), dtype=np.float64)
    means[0] = deterministic_mean(model, start)
    for step in range(transitions):
        means[step + 1] = (
            model.transition @ means[step]
            + model.control @ control_at(start + step)
            + model.offset
        )
    return means


def _simulate_stationary_fluctuations(model: HistoryModel, stationary: np.ndarray,
                                      trajectories: int, transitions: int,
                                      seed: int, start: int,
                                      expected_innovation_rank: int
                                      ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    state_dimension = model.transition.shape[0]
    initial, initial_rank = gaussian_samples(
        np.zeros(state_dimension), stationary, trajectories, rng
    )
    if initial_rank != state_dimension:
        raise ValueError("stationary residual state covariance is rank deficient")
    innovation_factor, innovation_rank = covariance_factor(model.innovation_covariance)
    if innovation_rank != expected_innovation_rank:
        raise ValueError("history innovation support rank differs from frozen protocol")
    state = initial
    x_residual = np.empty((trajectories, transitions, 3), dtype=np.float64)
    z_residual = np.empty((trajectories, transitions, model.projection.shape[0]),
                          dtype=np.float64)
    for step in range(transitions):
        x_residual[:, step] = state[:, :3]
        z_residual[:, step] = state @ model.projection.T
        noise = rng.standard_normal((trajectories, innovation_rank)) @ innovation_factor.T
        state = state @ model.transition.T + noise

    mean_path = _deterministic_mean_path(model, start, transitions)
    mean_x = mean_path[:-1, :3]
    mean_z = mean_path[:-1] @ model.projection.T
    mean_summary = {
        "X_min_by_coordinate": mean_x.min(axis=0).tolist(),
        "X_max_by_coordinate": mean_x.max(axis=0).tolist(),
        "Z_min_by_coordinate": mean_z.min(axis=0).tolist(),
        "Z_max_by_coordinate": mean_z.max(axis=0).tolist(),
    }
    return {"X": x_residual, "Z": z_residual}, {
        "initial_stationary_rank": int(initial_rank),
        "innovation_support_rank": int(innovation_rank),
        "deterministic_mean_path": mean_summary,
    }


def _relative_frobenius(error: np.ndarray, reference: np.ndarray) -> float:
    denominator = float(np.linalg.norm(reference, ord="fro"))
    if denominator <= np.finfo(np.float64).tiny:
        raise ValueError("analytic reference has zero Frobenius norm")
    return float(np.linalg.norm(error, ord="fro") / denominator)


def _cluster_jackknife_standard_error(
    cluster_values: tuple[np.ndarray, ...],
    statistic: Callable[..., np.ndarray],
) -> np.ndarray:
    if not cluster_values:
        raise ValueError("jackknife requires at least one clustered value array")
    cluster_count = cluster_values[0].shape[0]
    if cluster_count < 2 or any(
        values.shape[0] != cluster_count for values in cluster_values
    ):
        raise ValueError("jackknife requires matching arrays from at least two clusters")
    totals = tuple(values.sum(axis=0) for values in cluster_values)
    leave_one_out = np.stack([
        np.asarray(
            statistic(*[
                (total - values[index]) / (cluster_count - 1)
                for total, values in zip(totals, cluster_values)
            ]),
            dtype=np.float64,
        )
        for index in range(cluster_count)
    ])
    centered = leave_one_out - leave_one_out.mean(axis=0)
    return np.sqrt(
        (cluster_count - 1) / cluster_count
        * np.sum(centered * centered, axis=0)
    )


def _covariance_metrics(signal: np.ndarray, output_matrix: np.ndarray,
                        stationary: np.ndarray, prefixes: list[int]
                        ) -> dict[str, Any]:
    analytic = output_matrix @ stationary @ output_matrix.T
    result: dict[str, Any] = {}
    trajectory_count = signal.shape[0]
    for length in prefixes:
        samples = signal[:, :length]
        per_trajectory = np.einsum("nti,ntj->nij", samples, samples) / length
        empirical_mean = per_trajectory.mean(axis=0)
        relative_errors = np.asarray([
            _relative_frobenius(covariance - analytic, analytic)
            for covariance in per_trajectory
        ])
        jackknife_se = _cluster_jackknife_standard_error(
            (per_trajectory,),
            lambda mean_covariance: np.asarray(
                _relative_frobenius(mean_covariance - analytic, analytic)
            ),
        )
        result[str(length)] = {
            "analytic_covariance": analytic.tolist(),
            "empirical_mean_covariance": empirical_mean.tolist(),
            "relative_error_of_mean_covariance": _relative_frobenius(
                empirical_mean - analytic, analytic
            ),
            "trajectory_cluster_jackknife_se_of_relative_error_of_mean_covariance": (
                float(jackknife_se)
            ),
            "mean_per_trajectory_relative_error": float(relative_errors.mean()),
            "trajectory_cluster_se_of_mean_per_trajectory_relative_error": float(
                np.std(relative_errors, ddof=1) / np.sqrt(trajectory_count)
            ),
            "trajectories": int(trajectory_count),
            "samples_per_trajectory": int(length),
        }
    return result


def _lagged_metrics(signal: np.ndarray, model: HistoryModel,
                    stationary: np.ndarray, output_matrix: np.ndarray,
                    lags: list[int]
                    ) -> dict[str, Any]:
    trajectory_count, transition_count, _ = signal.shape
    gamma_zero_per_trajectory = np.einsum(
        "nti,ntj->nij", signal, signal
    ) / transition_count
    gamma_zero = gamma_zero_per_trajectory.mean(axis=0)
    analytic_zero = output_matrix @ stationary @ output_matrix.T
    result: dict[str, Any] = {}
    for lag in lags:
        products = np.einsum(
            "nti,ntj->nij", signal[:, lag:], signal[:, :-lag]
        ) / (transition_count - lag)
        empirical = products.mean(axis=0)
        analytic = output_matrix @ np.linalg.matrix_power(model.transition, lag) \
            @ stationary @ output_matrix.T
        per_trajectory_errors = np.asarray([
            _relative_frobenius(value - analytic, analytic) for value in products
        ])
        analytic_acf = np.diag(analytic) / np.diag(analytic_zero)
        empirical_acf = np.diag(empirical) / np.diag(gamma_zero)
        per_trajectory_acf = (
            np.diagonal(products, axis1=1, axis2=2)
            / np.diagonal(gamma_zero_per_trajectory, axis1=1, axis2=2)
        )
        per_trajectory_acf_errors = np.mean(
            np.abs(per_trajectory_acf - analytic_acf[None, :]), axis=1
        )
        acf_error = np.abs(empirical_acf - analytic_acf)

        def pooled_acf_error(mean_lag: np.ndarray,
                             mean_zero: np.ndarray) -> np.ndarray:
            return np.abs(
                np.diag(mean_lag) / np.diag(mean_zero) - analytic_acf
            )

        lag_covariance_jackknife_se = _cluster_jackknife_standard_error(
            (products,),
            lambda mean_lag: np.asarray(
                _relative_frobenius(mean_lag - analytic, analytic)
            ),
        )
        acf_coordinate_jackknife_se = _cluster_jackknife_standard_error(
            (products, gamma_zero_per_trajectory), pooled_acf_error
        )
        acf_mean_jackknife_se = _cluster_jackknife_standard_error(
            (products, gamma_zero_per_trajectory),
            lambda mean_lag, mean_zero: np.asarray(
                pooled_acf_error(mean_lag, mean_zero).mean()
            ),
        )
        acf_max_jackknife_se = _cluster_jackknife_standard_error(
            (products, gamma_zero_per_trajectory),
            lambda mean_lag, mean_zero: np.asarray(
                pooled_acf_error(mean_lag, mean_zero).max()
            ),
        )
        result[str(lag)] = {
            "analytic_lag_covariance": analytic.tolist(),
            "empirical_mean_lag_covariance": empirical.tolist(),
            "relative_error_of_mean_lag_covariance": _relative_frobenius(
                empirical - analytic, analytic
            ),
            "trajectory_cluster_jackknife_se_of_relative_error_of_mean_lag_covariance": (
                float(lag_covariance_jackknife_se)
            ),
            "mean_per_trajectory_relative_error": float(per_trajectory_errors.mean()),
            "trajectory_cluster_se_of_mean_per_trajectory_relative_error": float(
                np.std(per_trajectory_errors, ddof=1) / np.sqrt(trajectory_count)
            ),
            "analytic_acf_by_coordinate": analytic_acf.tolist(),
            "empirical_mean_acf_by_coordinate": empirical_acf.tolist(),
            "absolute_acf_error_by_coordinate": acf_error.tolist(),
            "trajectory_cluster_jackknife_se_of_absolute_acf_error_by_coordinate": (
                acf_coordinate_jackknife_se.tolist()
            ),
            "mean_absolute_acf_error": float(acf_error.mean()),
            "trajectory_cluster_jackknife_se_of_mean_absolute_acf_error": float(
                acf_mean_jackknife_se
            ),
            "mean_per_trajectory_absolute_acf_error": float(
                per_trajectory_acf_errors.mean()
            ),
            "trajectory_cluster_se_of_mean_per_trajectory_absolute_acf_error": float(
                np.std(per_trajectory_acf_errors, ddof=1)
                / np.sqrt(trajectory_count)
            ),
            "max_absolute_acf_error": float(acf_error.max()),
            "trajectory_cluster_jackknife_se_of_max_absolute_acf_error": float(
                acf_max_jackknife_se
            ),
        }
    return result


def _analytic_diagonal_psd(model: HistoryModel, output_matrix: np.ndarray,
                           frequencies: np.ndarray) -> np.ndarray:
    identity = np.eye(model.transition.shape[0], dtype=np.complex128)
    transition = model.transition.astype(np.complex128)
    innovation = model.innovation_covariance.astype(np.complex128)
    spectra = np.empty((frequencies.size, output_matrix.shape[0]), dtype=np.float64)
    output = output_matrix.astype(np.complex128)
    for index, frequency in enumerate(frequencies):
        phase = np.exp(-2j * np.pi * frequency)
        transfer = np.linalg.solve(identity - transition * phase, identity)
        spectral_matrix = output @ transfer @ innovation @ transfer.conj().T @ output.T
        spectra[index] = np.maximum(np.real(np.diag(spectral_matrix)), 0.0)
    return spectra


def _welch_diagonal_psd(signal: np.ndarray, segment_length: int,
                        overlap: int) -> tuple[np.ndarray, int]:
    trajectory_count, transition_count, output_dimension = signal.shape
    step = segment_length - overlap
    starts = range(0, transition_count - segment_length + 1, step)
    window = np.hanning(segment_length)
    normalization = float(np.sum(window * window))
    frequency_count = segment_length // 2 + 1
    empirical = np.zeros((trajectory_count, frequency_count, output_dimension),
                         dtype=np.float64)
    segment_count = 0
    for start in starts:
        segment_count += 1
        segment = signal[:, start:start + segment_length].copy()
        segment -= segment.mean(axis=1, keepdims=True)
        transformed = np.fft.rfft(segment * window[None, :, None], axis=1)
        empirical += (np.abs(transformed) ** 2) / normalization
    if segment_count == 0:
        raise ValueError("P3-B Welch design has no complete segments")
    return empirical / segment_count, segment_count


def _spectrum_metrics(signal: np.ndarray, model: HistoryModel,
                      output_matrix: np.ndarray, segment_length: int,
                      overlap: int
                      ) -> dict[str, Any]:
    empirical, segment_count = _welch_diagonal_psd(signal, segment_length, overlap)
    frequencies = np.fft.rfftfreq(segment_length, d=1.0)
    analytic = _analytic_diagonal_psd(model, output_matrix, frequencies)
    empirical_mean = empirical.mean(axis=0)
    channel_norms = np.linalg.norm(analytic, axis=0)
    if np.any(channel_norms <= np.finfo(np.float64).tiny):
        raise ValueError("analytic PSD has a zero-power output coordinate")

    def coordinate_relative_error(mean_spectrum: np.ndarray) -> np.ndarray:
        return np.linalg.norm(mean_spectrum - analytic, axis=0) / channel_norms

    channel_error = coordinate_relative_error(empirical_mean)
    channel_error_jackknife_se = _cluster_jackknife_standard_error(
        (empirical,), coordinate_relative_error
    )
    mean_error_jackknife_se = _cluster_jackknife_standard_error(
        (empirical,),
        lambda mean_spectrum: np.asarray(
            coordinate_relative_error(mean_spectrum).mean()
        ),
    )
    trajectory_errors = np.linalg.norm(
        empirical - analytic[None, :, :], axis=(1, 2)
    ) / np.linalg.norm(analytic)
    return {
        "frequency_bins": int(frequencies.size),
        "welch_segments_per_trajectory": int(segment_count),
        "relative_l2_error_of_mean_spectrum_by_coordinate": channel_error.tolist(),
        "trajectory_cluster_jackknife_se_of_relative_l2_error_of_mean_spectrum_by_coordinate": (
            channel_error_jackknife_se.tolist()
        ),
        "mean_relative_l2_error_of_mean_spectrum": float(channel_error.mean()),
        "trajectory_cluster_jackknife_se_of_mean_relative_l2_error_of_mean_spectrum": (
            float(mean_error_jackknife_se)
        ),
        "mean_per_trajectory_relative_frobenius_error": float(
            trajectory_errors.mean()
        ),
        "trajectory_cluster_se_of_mean_per_trajectory_relative_frobenius_error": float(
            np.std(trajectory_errors, ddof=1) / np.sqrt(signal.shape[0])
        ),
        "analytic_peak_frequency_by_coordinate": frequencies[
            np.argmax(analytic, axis=0)
        ].tolist(),
        "empirical_peak_frequency_by_coordinate": frequencies[
            np.argmax(empirical_mean, axis=0)
        ].tolist(),
        "mean_empirical_power_by_coordinate": empirical_mean.mean(axis=0).tolist(),
        "mean_analytic_power_by_coordinate": analytic.mean(axis=0).tolist(),
    }


def _long_run_metrics(model: HistoryModel, stationary: np.ndarray,
                      residuals: dict[str, np.ndarray], protocol: dict[str, Any]
                      ) -> dict[str, Any]:
    design = protocol["long_run_design"]
    prefixes = [int(value) for value in design["report_prefix_transitions"]]
    lags = [int(value) for value in design["lags"]]
    periodogram = design["periodogram"]
    result: dict[str, Any] = {}
    for name, signal in residuals.items():
        output_matrix = _output_matrix(model, name)
        result[name] = {
            "covariance_by_prefix": _covariance_metrics(
                signal, output_matrix, stationary, prefixes
            ),
            "lagged_covariance_and_acf": _lagged_metrics(
                signal, model, stationary, output_matrix, lags
            ),
            "power_spectrum": _spectrum_metrics(
                signal, model, output_matrix,
                int(periodogram["segment_length"]),
                int(periodogram["segment_overlap"]),
            ),
        }
    return result


def _full_history_ck(model: HistoryModel, stationary: np.ndarray,
                     start_mean: np.ndarray, rng: np.random.Generator,
                     start: int, horizons: list[int], contexts: int
                     ) -> dict[str, Any]:
    state_factor, state_rank = covariance_factor(stationary)
    if state_rank != model.transition.shape[0]:
        raise ValueError("full-H CK test requires a full-rank stationary state law")
    states = start_mean + rng.standard_normal((contexts, state_rank)) @ state_factor.T
    max_horizon = max(horizons)
    powers = [np.eye(model.transition.shape[0])]
    for _ in range(max_horizon):
        powers.append(model.transition @ powers[-1])
    controls = [control_at(start + step) for step in range(max_horizon)]
    by_horizon: dict[str, Any] = {}
    for horizon in horizons:
        mean_errors = []
        composed_covariance = np.zeros_like(model.innovation_covariance)
        direct_covariance = np.zeros_like(model.innovation_covariance)
        for lag in range(horizon):
            direct_covariance += powers[lag] @ model.innovation_covariance @ powers[lag].T
        for initial in states:
            composed_mean = initial.copy()
            composed_covariance[:] = 0.0
            for step in range(horizon):
                composed_mean = (
                    model.transition @ composed_mean
                    + model.control @ controls[step]
                    + model.offset
                )
                composed_covariance = (
                    model.transition @ composed_covariance @ model.transition.T
                    + model.innovation_covariance
                )
            direct_mean = powers[horizon] @ initial
            for step in range(horizon):
                forcing = model.control @ controls[step] + model.offset
                direct_mean += powers[horizon - 1 - step] @ forcing
            mean_errors.append(float(np.linalg.norm(composed_mean - direct_mean)))
        by_horizon[str(horizon)] = {
            "mean_l2_error_max_over_contexts": float(np.max(mean_errors)),
            "covariance_frobenius_relative_error": _relative_frobenius(
                composed_covariance - direct_covariance, direct_covariance
            ),
            "contexts": int(contexts),
        }
    return by_horizon


def _projected_ck(model: HistoryModel, stationary: np.ndarray,
                  context_rng: np.random.Generator, start: int,
                  horizons: list[int], contexts: int
                  ) -> dict[str, Any]:
    projection = model.projection
    start_mean = deterministic_mean(model, start)
    projected_mean = projection @ start_mean
    projected_covariance = projection @ stationary @ projection.T
    z_contexts, _ = gaussian_samples(projected_mean, projected_covariance, contexts,
                                     context_rng)
    gain, conditional_covariance = projected_prior(model, stationary)
    kernel_matrix = projection @ model.transition @ gain
    one_step_covariance = projection @ (
        model.transition @ conditional_covariance @ model.transition.T
        + model.innovation_covariance
    ) @ projection.T
    max_horizon = max(horizons)
    controls = [control_at(start + step) for step in range(max_horizon)]
    start_means = np.empty((max_horizon + 1, model.transition.shape[0]), dtype=np.float64)
    start_means[0] = start_mean
    for step in range(max_horizon):
        start_means[step + 1] = (
            model.transition @ start_means[step]
            + model.control @ controls[step]
            + model.offset
        )
    horizon_set = set(horizons)
    mean_errors: dict[int, list[float]] = {horizon: [] for horizon in horizons}
    covariance_errors: dict[int, float] = {}
    for z in z_contexts:
        direct_mean = start_mean + gain @ (z - projection @ start_mean)
        direct_covariance = conditional_covariance.copy()
        composed_mean = z.copy()
        composed_covariance = np.zeros_like(projected_covariance)
        for step in range(max_horizon):
            control = controls[step]
            direct_mean = (
                model.transition @ direct_mean + model.control @ control + model.offset
            )
            direct_covariance = (
                model.transition @ direct_covariance @ model.transition.T
                + model.innovation_covariance
            )
            mean_t = start_means[step]
            drift = projection @ (
                model.transition @ mean_t + model.control @ control + model.offset
                - model.transition @ gain @ (projection @ mean_t)
            )
            composed_mean = kernel_matrix @ composed_mean + drift
            composed_covariance = (
                kernel_matrix @ composed_covariance @ kernel_matrix.T
                + one_step_covariance
            )
            horizon = step + 1
            if horizon in horizon_set:
                mean_errors[horizon].append(float(np.linalg.norm(
                    projection @ direct_mean - composed_mean
                )))
                direct_projected_covariance = (
                    projection @ direct_covariance @ projection.T
                )
                covariance_errors[horizon] = _relative_frobenius(
                    composed_covariance - direct_projected_covariance,
                    direct_projected_covariance,
                )
    return {
        str(horizon): {
            "mean_l2_error_mean_over_contexts": float(np.mean(mean_errors[horizon])),
            "mean_l2_error_max_over_contexts": float(np.max(mean_errors[horizon])),
            "covariance_frobenius_relative_error": covariance_errors[horizon],
            "contexts": int(contexts),
        }
        for horizon in horizons
    }


def run_analysis(protocol_path: Path = DEFAULT_PROTOCOL,
                 output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    _validate_protocol(protocol)
    true_model, learned_model, p2_protocol = load_models(protocol)
    source = protocol["source_artifacts"]
    p2_result = json.loads((ROOT / source["saved_model_result"]).read_text(encoding="utf-8"))
    innovation_true = np.asarray(
        p2_protocol["synthetic_process"]["innovation_covariance"], dtype=np.float64
    )
    innovation_learned = np.asarray(p2_result["learned_innovation_covariance"],
                                    dtype=np.float64)
    design = protocol["long_run_design"]
    transitions = int(design["transitions_per_trajectory"])
    trajectory_count = int(design["trajectories_per_model"])
    start = int(design["simulation_start_global_transition"])
    models = {"true": true_model, "saved_learned": learned_model}
    stationary: dict[str, np.ndarray] = {}
    model_diagnostics: dict[str, Any] = {}
    long_run: dict[str, Any] = {}
    for name, model in models.items():
        covariance, residual, iterations = stationary_covariance(model)
        stationary[name] = covariance
        residuals, simulation_diagnostics = _simulate_stationary_fluctuations(
            model,
            covariance,
            trajectory_count,
            transitions,
            int(design[f"simulation_seed_{'true' if name == 'true' else 'learned'}"]),
            start,
            int(design["innovation_support_rank"]),
        )
        model_diagnostics[name] = {
            "stationary_covariance_relative_lyapunov_residual": residual,
            "stationary_covariance_iterations": iterations,
            **simulation_diagnostics,
        }
        long_run[name] = _long_run_metrics(model, covariance, residuals, protocol)

    true_x = _output_matrix(true_model, "X")
    learned_x = _output_matrix(learned_model, "X")
    true_z = _output_matrix(true_model, "Z")
    learned_z = _output_matrix(learned_model, "Z")
    covariance_comparisons = {
        "history_state": _relative_frobenius(
            stationary["saved_learned"] - stationary["true"], stationary["true"]
        ),
        "stationary_X": _relative_frobenius(
            learned_x @ stationary["saved_learned"] @ learned_x.T
            - true_x @ stationary["true"] @ true_x.T,
            true_x @ stationary["true"] @ true_x.T,
        ),
        "stationary_Z": _relative_frobenius(
            learned_z @ stationary["saved_learned"] @ learned_z.T
            - true_z @ stationary["true"] @ true_z.T,
            true_z @ stationary["true"] @ true_z.T,
        ),
    }
    innovation_distance = _relative_frobenius(
        innovation_learned - innovation_true, innovation_true
    )

    ck_spec = protocol["chapman_kolmogorov_design"]
    ck_horizons = [int(value) for value in ck_spec["horizons"]]
    ck_count = int(ck_spec["contexts_per_model"])
    ck_rng = np.random.default_rng(int(ck_spec["context_seed"]))
    semigroup: dict[str, Any] = {}
    for name, model in models.items():
        start_mean = deterministic_mean(model, start)
        semigroup[name] = {
            "full_history_direct_vs_composed": _full_history_ck(
                model, stationary[name], start_mean, ck_rng, start,
                ck_horizons, ck_count,
            ),
            "projected_z_direct_vs_composed": _projected_ck(
                model, stationary[name], ck_rng, start, ck_horizons, ck_count
            ),
        }

    result = {
        "schema": "magi_p3b_long_run_distribution_result_v1",
        "status": "completed_synthetic_only",
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "protocol_revision": protocol["revision"],
        "source_artifacts": source,
        "user_reported_diagnostics": protocol["user_reported_diagnostics"],
        "dimensions": {
            "trajectories_per_model": trajectory_count,
            "transitions_per_trajectory": transitions,
            "report_prefix_transitions": design["report_prefix_transitions"],
            "lags": design["lags"],
            "outputs": {"X": 3, "Z": int(true_model.projection.shape[0])},
        },
        "model_diagnostics": model_diagnostics,
        "long_run_distribution": long_run,
        "true_vs_learned": {
            "stationary_covariance_relative_frobenius_distance": covariance_comparisons,
            "innovation_covariance_relative_frobenius_distance": innovation_distance,
        },
        "chapman_kolmogorov": {
            "horizons": ck_horizons,
            "contexts_per_model": ck_count,
            "by_model": semigroup,
        },
        "interpretation": protocol["interpretation"],
        "data_access": {
            "empirical_files_read": False,
            "g3_e_confirmation_data_read": False,
            "p2c_checkpoint_modified_or_refit": False,
            "user_spectral_radii_recomputed": False,
            "user_innovation_traces_recomputed": False,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_analysis(args.protocol, args.output)
    print(json.dumps({
        "status": result["status"],
        "output": str(args.output),
        "models": list(result["long_run_distribution"]),
        "horizons": result["chapman_kolmogorov"]["horizons"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

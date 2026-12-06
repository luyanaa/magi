#!/usr/bin/env python3
"""P3-A: compare conditional distribution oracles on fresh synthetic paths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.p3_synthetic_dynamics import (
    ROOT,
    HistoryModel,
    control_at,
    covariance_factor,
    deterministic_mean,
    full_history_moments,
    gaussian_samples,
    load_models,
    projected_prior,
    projected_state_moments,
    stationary_covariance,
)

DEFAULT_PROTOCOL = ROOT / "results" / "blocker_b" / "p3_a_protocol.json"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "p3_a_conditional_distribution.json"
_COVERAGE_Z = {0.5: 0.6744897501960817, 0.9: 1.6448536269514722}


def _validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("schema") != "magi_p3a_conditional_distribution_protocol_v1":
        raise ValueError("unexpected P3-A protocol schema")
    if protocol.get("protocol_revision") != 3:
        raise ValueError("P3-A hierarchical covariance protocol revision is required")
    if protocol.get("status") != "frozen_before_validation_sampling":
        raise ValueError("P3-A protocol must be frozen before validation sampling")
    validation = protocol.get("validation_design", {})
    horizons = validation.get("horizons")
    if (not isinstance(horizons, list) or not horizons
            or any(not isinstance(horizon, int) or horizon <= 0 for horizon in horizons)
            or horizons != sorted(set(horizons))):
        raise ValueError("P3-A horizons must be positive, unique, and increasing")
    if int(validation.get("contexts", 0)) < 2:
        raise ValueError("P3-A requires at least two independent Z contexts")
    if int(validation.get("conditional_history_draws_per_context", 0)) < 1:
        raise ValueError("P3-A requires hidden-history draws within every Z context")
    if int(validation.get("future_replicates_per_history", 0)) < 2:
        raise ValueError("P3-A requires at least two future replicates per H context")


def _draw_initial_contexts(protocol: dict[str, Any], model: HistoryModel,
                           stationary: np.ndarray, initial_mean: np.ndarray,
                           rng: np.random.Generator
                           ) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    validation = protocol["validation_design"]
    context_count = int(validation["contexts"])
    histories_per_context = int(validation["conditional_history_draws_per_context"])
    projection = model.projection
    projected_mean = projection @ initial_mean
    projected_covariance = projection @ stationary @ projection.T
    projected_contexts, projected_rank = gaussian_samples(
        projected_mean,
        projected_covariance,
        context_count,
        rng,
        relative_tolerance=float(protocol["scoring"]["covariance_rank_relative_tolerance"]),
    )
    if projected_rank != projection.shape[0]:
        raise ValueError("stationary projected-state prior is rank deficient")
    gain, conditional_covariance = projected_prior(model, stationary)
    conditional_factor, conditional_rank = covariance_factor(
        conditional_covariance,
        relative_tolerance=float(protocol["scoring"]["covariance_rank_relative_tolerance"]),
    )
    expected_conditional_rank = int(validation["conditional_history_support_rank"])
    if conditional_rank != expected_conditional_rank:
        raise ValueError("H|Z support rank differs from frozen P3-A protocol")
    histories = np.empty((context_count, histories_per_context,
                          model.transition.shape[0]), dtype=np.float64)
    for context_index, projected in enumerate(projected_contexts):
        conditional_mean = initial_mean + gain @ (projected - projection @ initial_mean)
        histories[context_index] = (
            conditional_mean
            + rng.standard_normal((histories_per_context, conditional_rank))
            @ conditional_factor.T
        )
    projection_error = float(np.max(np.abs(
        histories @ projection.T - projected_contexts[:, None, :]
    )))
    if projection_error > 1e-10:
        raise ValueError("sampled H|Z histories do not project to their conditioning Z")
    ranks = {
        "projected_context_rank": int(projected_rank),
        "conditional_history_rank": int(conditional_rank),
        "stationary_history_rank": int(np.linalg.matrix_rank(stationary)),
        "conditional_projection_max_abs_error": projection_error,
    }
    return projected_contexts, histories, ranks


def _generate_validation(protocol: dict[str, Any], model: HistoryModel,
                         initial_histories: np.ndarray, rng: np.random.Generator,
                         horizons: list[int]) -> np.ndarray:
    validation = protocol["validation_design"]
    start = int(validation["control_start_global_transition"])
    replicates = int(validation["future_replicates_per_history"])
    max_horizon = max(horizons)
    output_dimension = model.projection.shape[0]
    context_count, history_count = initial_histories.shape[:2]
    targets = np.empty((context_count, history_count, replicates, len(horizons),
                        output_dimension), dtype=np.float64)
    innovation_factor, innovation_rank = covariance_factor(
        model.innovation_covariance,
        relative_tolerance=float(protocol["scoring"]["covariance_rank_relative_tolerance"]),
    )
    expected_rank = int(validation["true_innovation_support_rank"])
    if innovation_rank != expected_rank:
        raise ValueError("true innovation support rank differs from frozen P3-A protocol")
    horizon_index = {horizon: index for index, horizon in enumerate(horizons)}
    for context_index in range(context_count):
        for history_index in range(history_count):
            initial = initial_histories[context_index, history_index]
            for replicate in range(replicates):
                state = initial.copy()
                for step in range(max_horizon):
                    state = (model.transition @ state
                             + model.control @ control_at(start + step)
                             + model.offset
                             + innovation_factor @ rng.standard_normal(innovation_rank))
                    horizon = step + 1
                    if horizon in horizon_index:
                        targets[context_index, history_index, replicate,
                                horizon_index[horizon]] = model.projection @ state
    return targets


def _forecast_arrays(protocol: dict[str, Any], true_model: HistoryModel,
                     learned_model: HistoryModel, projected_contexts: np.ndarray,
                     initial_histories: np.ndarray, true_stationary: np.ndarray,
                     initial_mean: np.ndarray, horizons: list[int]
                     ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    start = int(protocol["validation_design"]["control_start_global_transition"])
    controls = [control_at(start + step) for step in range(max(horizons))]
    gain, conditional_covariance = projected_prior(true_model, true_stationary)
    context_count, history_count = initial_histories.shape[:2]
    horizon_indices = np.asarray(horizons, dtype=np.int64) - 1
    output_dimension = true_model.projection.shape[0]
    full_names = ("true_full_history", "saved_learned_full_history")
    means = {
        name: np.empty((context_count, history_count, len(horizons), output_dimension),
                       dtype=np.float64)
        for name in full_names
    }
    covariances = {
        name: np.empty((context_count, history_count, len(horizons),
                        output_dimension, output_dimension), dtype=np.float64)
        for name in full_names
    }
    means["optimal_true_z_only"] = np.empty(
        (context_count, len(horizons), output_dimension), dtype=np.float64
    )
    covariances["optimal_true_z_only"] = np.empty(
        (context_count, len(horizons), output_dimension, output_dimension),
        dtype=np.float64,
    )
    for context_index, projected in enumerate(projected_contexts):
        z_mean, z_covariance = projected_state_moments(
            true_model, projected, initial_mean, gain, conditional_covariance, controls
        )
        means["optimal_true_z_only"][context_index] = z_mean[horizon_indices]
        covariances["optimal_true_z_only"][context_index] = z_covariance[horizon_indices]
        for history_index in range(history_count):
            initial = initial_histories[context_index, history_index]
            true_moments = full_history_moments(true_model, initial, controls)
            learned_moments = full_history_moments(learned_model, initial, controls)
            for name, moments in (("true_full_history", true_moments),
                                  ("saved_learned_full_history", learned_moments)):
                candidate_means, candidate_covariances = moments
                means[name][context_index, history_index] = candidate_means[horizon_indices]
                covariances[name][context_index, history_index] = (
                    candidate_covariances[horizon_indices]
                )
    return means, covariances


def _context_se(values: np.ndarray) -> float:
    if values.shape[0] < 2:
        return 0.0
    return float(np.std(values, ddof=1) / np.sqrt(values.shape[0]))


def _evaluation_groups(model_name: str, means: dict[str, np.ndarray],
                       covariances: dict[str, np.ndarray], observed: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    context_count, history_count, replicates, horizon_count, output_dimension = observed.shape
    forecast_mean = means[model_name]
    forecast_covariance = covariances[model_name]
    if model_name == "optimal_true_z_only":
        pooled = observed.reshape(context_count, history_count * replicates,
                                  horizon_count, output_dimension)
        return (forecast_mean, forecast_covariance, pooled, context_count, 1,
                history_count, replicates)
    return (
        forecast_mean.reshape(context_count * history_count, horizon_count, output_dimension),
        forecast_covariance.reshape(context_count * history_count, horizon_count,
                                    output_dimension, output_dimension),
        observed.reshape(context_count * history_count, replicates,
                         horizon_count, output_dimension),
        context_count,
        history_count,
        1,
        replicates,
    )


def _validation_covariance(values: np.ndarray, hidden_history_groups: int,
                           replicates_per_history: int) -> np.ndarray:
    if (hidden_history_groups < 1 or replicates_per_history < 2
            or values.shape[0] != hidden_history_groups * replicates_per_history):
        raise ValueError("validation covariance groups do not match the frozen design")
    if hidden_history_groups == 1:
        return np.atleast_2d(np.cov(values, rowvar=False, ddof=1))
    grouped = values.reshape(hidden_history_groups, replicates_per_history, values.shape[1])
    within = np.mean(np.stack([
        np.atleast_2d(np.cov(group, rowvar=False, ddof=1)) for group in grouped
    ]), axis=0)
    group_means = grouped.mean(axis=1)
    between = np.atleast_2d(np.cov(group_means, rowvar=False, ddof=1))
    return (1.0 - 1.0 / replicates_per_history) * within + between


def _moment_metrics(forecast_mean: np.ndarray, forecast_covariance: np.ndarray,
                    observed: np.ndarray, independent_contexts: int,
                    groups_per_context: int, hidden_histories_per_score_group: int,
                    future_replicates_per_history: int) -> dict[str, Any]:
    group_count, replicate_count, horizon_count, output_dimension = observed.shape
    if group_count != independent_contexts * groups_per_context:
        raise ValueError("P3-A score groups do not match independent-context clustering")
    if replicate_count != (hidden_histories_per_score_group
                           * future_replicates_per_history):
        raise ValueError("P3-A hierarchical covariance groups do not match the design")
    summary: dict[str, Any] = {}
    for horizon_index in range(horizon_count):
        mean_errors = np.empty(group_count, dtype=np.float64)
        covariance_errors = np.empty(group_count, dtype=np.float64)
        for group_index in range(group_count):
            values = observed[group_index, :, horizon_index]
            empirical_mean = values.mean(axis=0)
            empirical_covariance = _validation_covariance(
                values, hidden_histories_per_score_group,
                future_replicates_per_history,
            )
            mean_errors[group_index] = np.linalg.norm(
                forecast_mean[group_index, horizon_index] - empirical_mean
            )
            denominator = float(np.linalg.norm(empirical_covariance, ord="fro"))
            if denominator <= np.finfo(np.float64).tiny:
                raise ValueError("validation covariance has zero Frobenius norm")
            covariance_errors[group_index] = float(np.linalg.norm(
                forecast_covariance[group_index, horizon_index] - empirical_covariance,
                ord="fro",
            ) / denominator)
        clustered_mean_errors = mean_errors.reshape(
            independent_contexts, groups_per_context
        ).mean(axis=1)
        clustered_covariance_errors = covariance_errors.reshape(
            independent_contexts, groups_per_context
        ).mean(axis=1)
        summary[str(horizon_index)] = {
            "mean_conditional_mean_error_l2": float(clustered_mean_errors.mean()),
            "mean_conditional_mean_error_z_context_se": _context_se(clustered_mean_errors),
            "mean_relative_covariance_frobenius_error": float(
                clustered_covariance_errors.mean()
            ),
            "relative_covariance_error_z_context_se": _context_se(
                clustered_covariance_errors
            ),
            "independent_z_contexts": int(independent_contexts),
            "conditional_groups_per_z_context": int(groups_per_context),
            "hidden_history_draws_per_covariance_estimate": int(
                hidden_histories_per_score_group
            ),
            "future_replicates_per_hidden_history": int(
                future_replicates_per_history
            ),
            "replicates_per_conditional_group": int(replicate_count),
            "projected_dimension": int(output_dimension),
        }
    return summary


def _coverage_metrics(forecast_mean: np.ndarray, forecast_covariance: np.ndarray,
                      observed: np.ndarray, levels: list[float],
                      independent_contexts: int, groups_per_context: int
                      ) -> dict[str, Any]:
    group_count, _, horizon_count, output_dimension = observed.shape
    if group_count != independent_contexts * groups_per_context:
        raise ValueError("P3-A coverage groups do not match independent-context clustering")
    result: dict[str, Any] = {}
    for level in levels:
        z_value = _COVERAGE_Z[float(level)]
        by_horizon: dict[str, Any] = {}
        for horizon_index in range(horizon_count):
            per_group = np.empty((group_count, output_dimension), dtype=np.float64)
            for group_index in range(group_count):
                mean = forecast_mean[group_index, horizon_index]
                variance = np.diag(forecast_covariance[group_index, horizon_index])
                if float(variance.min()) < -1e-12:
                    raise ValueError("forecast marginal variance is negative")
                standard_deviation = np.sqrt(np.maximum(variance, 0.0))
                lower = mean - z_value * standard_deviation
                upper = mean + z_value * standard_deviation
                values = observed[group_index, :, horizon_index]
                per_group[group_index] = np.mean(
                    (values >= lower[None, :]) & (values <= upper[None, :]), axis=0
                )
            per_context = per_group.reshape(
                independent_contexts, groups_per_context, output_dimension
            ).mean(axis=1)
            coordinate_mean = per_context.mean(axis=0)
            coordinate_se = np.std(per_context, axis=0, ddof=1) / np.sqrt(
                independent_contexts
            )
            context_average = per_context.mean(axis=1)
            by_horizon[str(horizon_index)] = {
                "mean_coverage": float(coordinate_mean.mean()),
                "mean_coverage_z_context_se": _context_se(context_average),
                "coverage_by_coordinate": coordinate_mean.tolist(),
                "coverage_z_context_se_by_coordinate": coordinate_se.tolist(),
                "min_coordinate_coverage": float(coordinate_mean.min()),
                "max_coordinate_coverage": float(coordinate_mean.max()),
            }
        result[str(level)] = by_horizon
    return result


def _energy_score_metrics(forecast_mean: np.ndarray, forecast_covariance: np.ndarray,
                          observed: np.ndarray, batches: int, rng: np.random.Generator,
                          rank_tolerance: float, independent_contexts: int,
                          groups_per_context: int
                          ) -> tuple[dict[str, Any], dict[str, list[int]]]:
    group_count, replicate_count, horizon_count, _ = observed.shape
    if group_count != independent_contexts * groups_per_context:
        raise ValueError("P3-A score groups do not match independent-context clustering")
    horizon_summary: dict[str, Any] = {}
    ranks: dict[str, list[int]] = {}
    for horizon_index in range(horizon_count):
        group_scores = np.empty(group_count, dtype=np.float64)
        group_mc_variances = np.empty(group_count, dtype=np.float64)
        horizon_ranks: list[int] = []
        for group_index in range(group_count):
            mean = forecast_mean[group_index, horizon_index]
            covariance = forecast_covariance[group_index, horizon_index]
            factor, rank = covariance_factor(covariance,
                                             relative_tolerance=rank_tolerance)
            horizon_ranks.append(rank)
            outcome = observed[group_index, :, horizon_index]
            batch_scores = np.empty(batches, dtype=np.float64)
            for batch_index in range(batches):
                draws = mean + rng.standard_normal((replicate_count, rank)) @ factor.T
                independent_draws = (
                    mean + rng.standard_normal((replicate_count, rank)) @ factor.T
                )
                first_term = np.linalg.norm(draws - outcome, axis=1).mean()
                second_term = np.linalg.norm(draws - independent_draws, axis=1).mean()
                batch_scores[batch_index] = first_term - 0.5 * second_term
            group_scores[group_index] = batch_scores.mean()
            group_mc_variances[group_index] = np.var(batch_scores, ddof=1) / batches
        cluster_scores = group_scores.reshape(
            independent_contexts, groups_per_context
        ).mean(axis=1)
        cluster_mc_variances = group_mc_variances.reshape(
            independent_contexts, groups_per_context
        ).sum(axis=1) / groups_per_context**2
        horizon_summary[str(horizon_index)] = {
            "mean_energy_score": float(cluster_scores.mean()),
            "energy_score_z_context_se": _context_se(cluster_scores),
            "forecast_monte_carlo_se": float(
                np.sqrt(cluster_mc_variances.mean() / independent_contexts)
            ),
            "score_batches": int(batches),
            "forecast_draws_per_batch": int(replicate_count),
            "independent_z_contexts": int(independent_contexts),
            "conditional_groups_per_z_context": int(groups_per_context),
        }
        ranks[str(horizon_index)] = horizon_ranks
    return horizon_summary, ranks


def run_analysis(protocol_path: Path = DEFAULT_PROTOCOL,
                 output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    _validate_protocol(protocol)
    true_model, learned_model, _ = load_models(protocol)
    validation_spec = protocol["validation_design"]
    scoring_spec = protocol["scoring"]
    horizons = [int(value) for value in validation_spec["horizons"]]
    true_stationary, lyapunov_residual, lyapunov_iterations = stationary_covariance(true_model)
    initial_mean = deterministic_mean(
        true_model, int(validation_spec["control_start_global_transition"])
    )
    validation_rng = np.random.default_rng(int(validation_spec["validation_seed"]))
    projected_contexts, initial_histories, context_ranks = _draw_initial_contexts(
        protocol, true_model, true_stationary, initial_mean, validation_rng
    )
    observed = _generate_validation(
        protocol, true_model, initial_histories, validation_rng, horizons
    )
    means, covariances = _forecast_arrays(
        protocol, true_model, learned_model, projected_contexts, initial_histories,
        true_stationary, initial_mean, horizons,
    )

    score_rng = np.random.default_rng(int(validation_spec["forecast_monte_carlo_seed"]))
    model_results: dict[str, Any] = {}
    covariance_rank_results: dict[str, Any] = {}
    for model_name in means:
        (forecast_mean, forecast_covariance, model_observed,
         independent_contexts, groups_per_context, hidden_history_groups,
         future_replicates_per_history) = _evaluation_groups(
            model_name, means, covariances, observed
        )
        moment_summary = _moment_metrics(
            forecast_mean, forecast_covariance, model_observed,
            independent_contexts, groups_per_context, hidden_history_groups,
            future_replicates_per_history,
        )
        coverage_summary = _coverage_metrics(
            forecast_mean, forecast_covariance, model_observed,
            [float(level) for level in scoring_spec["marginal_coverage"]["central_levels"]],
            independent_contexts, groups_per_context,
        )
        energy_summary, ranks_by_horizon_index = _energy_score_metrics(
            forecast_mean, forecast_covariance, model_observed,
            int(scoring_spec["energy_score"]["batches_per_conditional_group_horizon_model"]),
            score_rng,
            float(scoring_spec["covariance_rank_relative_tolerance"]),
            independent_contexts,
            groups_per_context,
        )
        rank_by_horizon = {
            str(horizon): ranks_by_horizon_index[str(index)][0]
            for index, horizon in enumerate(horizons)
        }
        if any(len(set(ranks_by_horizon_index[str(index)])) != 1
               for index in range(len(horizons))):
            raise AssertionError("forecast covariance rank unexpectedly depends on context")
        model_results[model_name] = {
            "conditional_moment_errors_by_horizon": {
                str(horizon): moment_summary[str(index)]
                for index, horizon in enumerate(horizons)
            },
            "energy_score_by_horizon": {
                str(horizon): energy_summary[str(index)]
                for index, horizon in enumerate(horizons)
            },
            "marginal_coverage_by_level_and_horizon": {
                level: {
                    str(horizon): coverage_summary[level][str(index)]
                    for index, horizon in enumerate(horizons)
                }
                for level in coverage_summary
            },
        }
        covariance_rank_results[model_name] = {
            str(horizon): {"rank": int(rank_by_horizon[str(horizon)])}
            for horizon in horizons
        }

    if not all(np.all(np.isfinite(array)) for array in (*means.values(), *covariances.values())):
        raise ValueError("P3-A forecast moments contain non-finite values")
    if not np.all(np.isfinite(observed)):
        raise ValueError("P3-A validation outcomes contain non-finite values")
    result = {
        "schema": "magi_p3a_conditional_distribution_result_v1",
        "status": "completed_synthetic_only",
        "protocol_revision": int(protocol["protocol_revision"]),
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "supersedes_protocol_sha256": protocol["supersedes_protocol_sha256"],
        "superseded_protocol_sha256_history": protocol[
            "superseded_protocol_sha256_history"
        ],
        "source_artifacts": protocol["source_artifacts"],
        "dimensions": {
            "independent_z_contexts": int(validation_spec["contexts"]),
            "conditional_history_draws_per_z_context": int(
                validation_spec["conditional_history_draws_per_context"]
            ),
            "future_replicates_per_history": int(
                validation_spec["future_replicates_per_history"]
            ),
            "future_replicates_per_z_context": int(
                validation_spec["conditional_history_draws_per_context"]
                * validation_spec["future_replicates_per_history"]
            ),
            "horizons": horizons,
            "projected_state": int(true_model.projection.shape[0]),
            "history_state": int(true_model.transition.shape[0]),
        },
        "true_initialization": {
            "control_start_global_transition": int(
                validation_spec["control_start_global_transition"]
            ),
            "stationary_covariance_relative_lyapunov_residual": lyapunov_residual,
            "stationary_covariance_iterations": lyapunov_iterations,
            **context_ranks,
        },
        "scores": model_results,
        "forecast_covariance_rank": covariance_rank_results,
        "true_full_history_rank_upper_bound_by_horizon": {
            str(horizon): int(min(true_model.projection.shape[0], 3 * horizon))
            for horizon in horizons
        },
        "gaussian_nll": "not computed; full-dimensional NLL is omitted uniformly because true full-history covariance is singular for horizons <=4",
        "interpretation": protocol["interpretation"],
        "data_access": {
            "empirical_files_read": False,
            "g3_e_confirmation_data_read": False,
            "p2c_checkpoint_modified_or_refit": False,
            "superseded_non_nested_result_used": False,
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
        "protocol_revision": result["protocol_revision"],
        "output": str(args.output),
        "horizons": result["dimensions"]["horizons"],
        "models": list(result["scores"]),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

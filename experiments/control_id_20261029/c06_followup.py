"""C06 round2: frozen round-one gains under sequential feedback policies.

This implementation does not refit OLS or IV. It evaluates each saved gain
under a pinned two-state Gaussian law and independently checks the true law
with direct sequential stochastic rollouts. Noise parameters are known synthetic
nuisance parameters; gain posterior uncertainty is not modeled.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

import numpy as np

from experiment_io import BASE, load_registration, read_experiment, save_experiment, sha256_file

_REFERENCE_FAMILIES = ("multisine", "piecewise_constant_8", "bounded_rich")
_REFERENCE_FORMULAS = {
    "multisine": (
        "r[t]=0.5*sin(2*pi*t/7+phi1)+0.5*sin(2*pi*t/13+phi2), "
        "phi1,phi2 are independent U[0,2*pi) draws from the validation-seed multisine child stream"
    ),
    "piecewise_constant_8": (
        "eight consecutive blocks of four frames; one independent U[-1,1] value per block "
        "from the validation-seed piecewise child stream"
    ),
    "bounded_rich": (
        "32 independent U[-1,1] values from the validation-seed bounded-rich child stream"
    ),
}


def _frozen_round1_metrics() -> tuple[list[dict[str, float | int]], str]:
    """Read only the integrity-checked saved round-one result; never refit gains."""
    report, _saved_arrays = read_experiment("C06", 1)
    source_path = BASE / "artifacts" / "C06" / "round1" / "result.json"
    rows = report["metrics"]["per_seed"]["feedback_colored"]
    frozen_rows: list[dict[str, float | int]] = []
    for row in rows:
        frozen_rows.append({
            "seed": int(row["seed"]),
            "ols_gain": float(row["ols_gain"]),
            "iv_gain": float(row["iv_gain"]),
            "ols_abs_gain_error": float(row["ols_abs_gain_error"]),
            "iv_abs_gain_error": float(row["iv_abs_gain_error"]),
        })
    return frozen_rows, sha256_file(source_path)


def _validation_references(registration: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["validation_seeds"], dtype=np.int64)
    horizon = int(settings["horizon"])
    expected_families = tuple(settings["reference_families"])
    if expected_families != _REFERENCE_FAMILIES:
        raise ValueError("round2 reference families differ from the source-frozen definitions")
    if horizon != 32:
        raise ValueError("source-frozen reference formulas are defined for horizon32")
    references = np.empty((seeds.size, len(_REFERENCE_FAMILIES), horizon), dtype=np.float64)
    times = np.arange(horizon, dtype=np.float64)
    for seed_index, seed in enumerate(seeds):
        child_sequences = np.random.SeedSequence(int(seed)).spawn(len(_REFERENCE_FAMILIES))
        multisine_rng = np.random.default_rng(child_sequences[0])
        phase_1, phase_2 = multisine_rng.uniform(0.0, 2.0 * np.pi, size=2)
        references[seed_index, 0] = (
            0.5 * np.sin(2.0 * np.pi * times / 7.0 + phase_1)
            + 0.5 * np.sin(2.0 * np.pi * times / 13.0 + phase_2)
        )

        piecewise_rng = np.random.default_rng(child_sequences[1])
        block_values = piecewise_rng.uniform(-1.0, 1.0, size=8)
        references[seed_index, 1] = np.repeat(block_values, 4)

        rich_rng = np.random.default_rng(child_sequences[2])
        references[seed_index, 2] = rich_rng.uniform(-1.0, 1.0, size=horizon)
    if not np.all(np.isfinite(references)) or np.any(np.abs(references) > 1.0 + 1e-14):
        raise ValueError("source-frozen validation references must be finite and bounded by1")
    return seeds, references


def _analytic_path_law(
    *, b: float, k: float, rho: float, sigma: float,
    reference: np.ndarray, initial_y: float, initial_v: float,
) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """Gaussian law for y[1..H]; deterministic y[0] is excluded."""
    horizon = int(reference.size)
    scalars = (b, k, rho, sigma, initial_y, initial_v)
    if horizon < 1 or not all(math.isfinite(value) for value in scalars):
        return None, None, "invalid_law_parameters"
    if not np.all(np.isfinite(reference)) or sigma <= 0.0:
        return None, None, "invalid_reference_or_noise_scale"

    transition = np.asarray([[-b * k, rho], [0.0, rho]], dtype=np.float64)
    input_vector = np.asarray([b, 0.0], dtype=np.float64)
    innovation_covariance = (sigma * sigma) * np.ones((2, 2), dtype=np.float64)
    state_mean = np.asarray([initial_y, initial_v], dtype=np.float64)
    state_covariance = np.zeros((2, 2), dtype=np.float64)
    output_mean = np.empty(horizon, dtype=np.float64)
    state_covariances: list[np.ndarray] = []
    for time_index in range(horizon):
        state_mean = transition @ state_mean + input_vector * float(reference[time_index])
        state_covariance = (
            transition @ state_covariance @ transition.T + innovation_covariance
        )
        output_mean[time_index] = state_mean[0]
        state_covariances.append(state_covariance.copy())

    output_covariance = np.empty((horizon, horizon), dtype=np.float64)
    output_selector = np.asarray([1.0, 0.0], dtype=np.float64)
    for left_index, covariance_at_left in enumerate(state_covariances):
        transition_power = np.eye(2, dtype=np.float64)
        for right_index in range(left_index, horizon):
            cross_covariance = covariance_at_left @ transition_power.T
            value = float(output_selector @ cross_covariance @ output_selector)
            output_covariance[left_index, right_index] = value
            output_covariance[right_index, left_index] = value
            transition_power = transition @ transition_power
    output_covariance = 0.5 * (output_covariance + output_covariance.T)
    if not np.all(np.isfinite(output_mean)) or not np.all(np.isfinite(output_covariance)):
        return None, None, "nonfinite_path_law"
    return output_mean, output_covariance, "valid"


def _gaussian_kl(
    true_mean: np.ndarray, true_covariance: np.ndarray,
    model_mean: np.ndarray, model_covariance: np.ndarray,
) -> dict[str, float | int | str | None]:
    dimension = int(true_mean.size)
    if dimension < 1 or model_mean.size != dimension or (
        true_covariance.shape != (dimension, dimension)
        or model_covariance.shape != (dimension, dimension)
    ):
        return {"status": "invalid_gaussian_shapes", "total_nats": None, "nats_per_step": None}
    values = (true_mean, true_covariance, model_mean, model_covariance)
    if any(not np.all(np.isfinite(value)) for value in values):
        return {"status": "nonfinite_gaussian_parameters", "total_nats": None, "nats_per_step": None}
    try:
        true_cholesky = np.linalg.cholesky(true_covariance)
        model_cholesky = np.linalg.cholesky(model_covariance)
    except np.linalg.LinAlgError:
        return {"status": "non_positive_definite_path_covariance", "total_nats": None, "nats_per_step": None}

    whitened_true_factor = np.linalg.solve(model_cholesky, true_cholesky)
    whitened_mean_difference = np.linalg.solve(model_cholesky, true_mean - model_mean)
    trace_term = float(np.sum(np.square(whitened_true_factor)))
    quadratic_term = float(np.dot(whitened_mean_difference, whitened_mean_difference))
    logdet_true = float(2.0 * np.sum(np.log(np.diag(true_cholesky))))
    logdet_model = float(2.0 * np.sum(np.log(np.diag(model_cholesky))))
    total = 0.5 * (trace_term + quadratic_term - dimension + logdet_model - logdet_true)
    if not math.isfinite(total):
        return {"status": "nonfinite_gaussian_kl", "total_nats": None, "nats_per_step": None}
    if total < 0.0:
        return {"status": "negative_kl_numerical_invalid", "total_nats": None, "nats_per_step": None}
    return {
        "status": "valid",
        "dimension": dimension,
        "trace_term": trace_term,
        "mean_quadratic_term": quadratic_term,
        "logdet_true": logdet_true,
        "logdet_model": logdet_model,
        "total_nats": float(total),
        "nats_per_step": float(total / dimension),
    }


def _mean_error(true_mean: np.ndarray, model_mean: np.ndarray) -> dict[str, float | None]:
    difference = np.asarray(model_mean, dtype=np.float64) - np.asarray(true_mean, dtype=np.float64)
    if difference.shape != true_mean.shape or not np.all(np.isfinite(difference)):
        return {"rmse": None, "max_abs": None}
    return {
        "rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "max_abs": float(np.max(np.abs(difference))),
    }


def _analytic_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    seeds = np.asarray(arrays["fit_seeds"], dtype=np.int64)
    expected_fit_seeds = np.asarray(settings["seeds"], dtype=np.int64)
    validation_seeds = np.asarray(arrays["validation_seeds"], dtype=np.int64)
    expected_validation_seeds = np.asarray(settings["validation_seeds"], dtype=np.int64)
    if not np.array_equal(seeds, expected_fit_seeds):
        raise ValueError("saved frozen-gain seed order differs from registration")
    if not np.array_equal(validation_seeds, expected_validation_seeds):
        raise ValueError("saved validation seed order differs from registration")
    if tuple(settings["reference_families"]) != _REFERENCE_FAMILIES:
        raise ValueError("registered reference families differ from source-frozen formulas")

    gains = {
        "ols": np.asarray(arrays["frozen_ols_gains"], dtype=np.float64),
        "iv": np.asarray(arrays["frozen_iv_gains"], dtype=np.float64),
    }
    references = np.asarray(arrays["validation_references"], dtype=np.float64)
    policies = np.asarray(settings["policy_gains"], dtype=np.float64)
    horizon = int(settings["horizon"])
    if references.shape != (validation_seeds.size, len(_REFERENCE_FAMILIES), horizon):
        raise ValueError("saved C06 validation references have inconsistent dimensions")
    if any(value.shape != (seeds.size,) or not np.all(np.isfinite(value)) for value in gains.values()):
        raise ValueError("frozen round-one gain evidence is missing, nonfinite, or misaligned")
    if not np.all(np.isfinite(references)):
        raise ValueError("saved validation references contain nonfinite values")
    if np.any(np.abs(references) > 1.0 + 1e-14):
        raise ValueError("saved validation references violate their bounded source formulas")
    initial_y = float(settings["initial_y"])
    initial_v = float(settings["initial_v"])
    if initial_y != 0.0 or initial_v != 0.0:
        raise ValueError("registered round2 law requires the known zero initial state")

    b_true = float(settings["b"])
    rho = float(settings["rho"])
    sigma = float(settings["epsilon_sigma"])
    rows: list[dict[str, Any]] = []
    for pair_index in range(seeds.size * validation_seeds.size):
        seed_index, validation_index = divmod(pair_index, validation_seeds.size)
        seed = int(seeds[seed_index])
        for policy in policies:
            for family_index, family in enumerate(_REFERENCE_FAMILIES):
                reference = references[validation_index, family_index]
                true_mean, true_covariance, true_status = _analytic_path_law(
                    b=b_true, k=float(policy), rho=rho, sigma=sigma,
                    reference=reference, initial_y=initial_y, initial_v=initial_v,
                )
                row: dict[str, Any] = {
                    "fit_seed": int(seed),
                    "validation_seed": int(validation_seeds[validation_index]),
                    "policy_gain": float(policy),
                    "reference_family": family,
                    "ols_gain": float(gains["ols"][seed_index]),
                    "iv_gain": float(gains["iv"][seed_index]),
                    "true_law_status": true_status,
                }
                if true_status != "valid" or true_mean is None or true_covariance is None:
                    row.update({
                        "cell_status": "invalid_true_path_law",
                        "ols_expected_kl_total_nats": None,
                        "ols_expected_kl_nats_per_step": None,
                        "iv_expected_kl_total_nats": None,
                        "iv_expected_kl_nats_per_step": None,
                        "iv_to_ols_expected_kl_ratio": None,
                        "ratio_status": "invalid_true_path_law",
                        "ols_conditional_mean_rmse": None,
                        "ols_conditional_mean_max_abs": None,
                        "iv_conditional_mean_rmse": None,
                        "iv_conditional_mean_max_abs": None,
                    })
                    rows.append(row)
                    continue

                fit_laws: dict[str, tuple[np.ndarray | None, np.ndarray | None, str]] = {}
                for method in ("ols", "iv"):
                    fit_laws[method] = _analytic_path_law(
                        b=float(gains[method][seed_index]), k=float(policy), rho=rho, sigma=sigma,
                        reference=reference, initial_y=initial_y, initial_v=initial_v,
                    )
                method_metrics: dict[str, dict[str, Any]] = {}
                for method in ("ols", "iv"):
                    model_mean, model_covariance, law_status = fit_laws[method]
                    if law_status != "valid" or model_mean is None or model_covariance is None:
                        method_metrics[method] = {
                            "law_status": law_status,
                            "kl": {"status": "invalid_model_path_law", "total_nats": None, "nats_per_step": None},
                            "mean_error": {"rmse": None, "max_abs": None},
                        }
                    else:
                        method_metrics[method] = {
                            "law_status": law_status,
                            "kl": _gaussian_kl(true_mean, true_covariance, model_mean, model_covariance),
                            "mean_error": _mean_error(true_mean, model_mean),
                        }
                ols = method_metrics["ols"]
                iv = method_metrics["iv"]
                ols_kl = ols["kl"]["nats_per_step"]
                iv_kl = iv["kl"]["nats_per_step"]
                ratio: float | None = None
                if ols_kl is not None and iv_kl is not None and float(ols_kl) > 0.0:
                    ratio = float(iv_kl) / float(ols_kl)
                row.update({
                    "ols_law_status": ols["law_status"],
                    "iv_law_status": iv["law_status"],
                    "ols_kl_status": ols["kl"]["status"],
                    "iv_kl_status": iv["kl"]["status"],
                    "cell_status": "valid" if (
                        ols["kl"]["status"] == "valid" and iv["kl"]["status"] == "valid"
                        and ols["mean_error"]["rmse"] is not None
                        and iv["mean_error"]["rmse"] is not None
                    ) else "invalid_gaussian_metric",
                    "ols_expected_kl_total_nats": ols["kl"]["total_nats"],
                    "ols_expected_kl_nats_per_step": ols_kl,
                    "iv_expected_kl_total_nats": iv["kl"]["total_nats"],
                    "iv_expected_kl_nats_per_step": iv_kl,
                    "iv_to_ols_expected_kl_ratio": ratio,
                    "ols_conditional_mean_rmse": ols["mean_error"]["rmse"],
                    "ols_conditional_mean_max_abs": ols["mean_error"]["max_abs"],
                    "iv_conditional_mean_rmse": iv["mean_error"]["rmse"],
                    "iv_conditional_mean_max_abs": iv["mean_error"]["max_abs"],
                })
                if ratio is None and row["cell_status"] == "valid":
                    row["ratio_status"] = "undefined_nonpositive_ols_kl"
                else:
                    row["ratio_status"] = "valid" if ratio is not None else "invalid_gaussian_metric"
                rows.append(row)

    expected_cells = seeds.size * validation_seeds.size * policies.size * len(_REFERENCE_FAMILIES)
    if len(rows) != expected_cells:
        raise AssertionError("C06 analytic metric panel omitted a registered cell")
    all_metrics_valid = all(row["cell_status"] == "valid" for row in rows)
    ratios_valid = all(row["ratio_status"] == "valid" for row in rows)
    if all_metrics_valid:
        kl_below = all(
            float(row["iv_expected_kl_nats_per_step"]) < float(row["ols_expected_kl_nats_per_step"])
            for row in rows
        )
    else:
        kl_below = None
    if ratios_valid:
        ratio_cutoff = float(criteria["iv_to_ols_expected_kl_ratio_le_every_cell"])
        ratio_pass = all(float(row["iv_to_ols_expected_kl_ratio"]) <= ratio_cutoff for row in rows)
    else:
        ratio_pass = None

    def summary(values: list[float | None]) -> dict[str, Any]:
        finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
        return {
            "valid_count": len(finite),
            "total_count": len(values),
            "mean": float(np.mean(finite)) if finite else None,
            "minimum": float(np.min(finite)) if finite else None,
            "maximum": float(np.max(finite)) if finite else None,
            "status": "valid" if len(finite) == len(values) else "partial_or_invalid",
        }

    summaries: dict[str, Any] = {}
    for method in ("ols", "iv"):
        key = f"{method}_expected_kl_nats_per_step"
        mean_key = f"{method}_conditional_mean_rmse"
        summaries[method] = {
            "all_cells_expected_kl_nats_per_step": summary([row[key] for row in rows]),
            "all_cells_conditional_mean_rmse": summary([row[mean_key] for row in rows]),
            "by_policy_gain": {
                str(float(policy)): {
                    "expected_kl_nats_per_step": summary([
                        row[key] for row in rows if row["policy_gain"] == float(policy)
                    ]),
                    "conditional_mean_rmse": summary([
                        row[mean_key] for row in rows if row["policy_gain"] == float(policy)
                    ]),
                }
                for policy in policies
            },
            "by_reference_family": {
                family: {
                    "expected_kl_nats_per_step": summary([
                        row[key] for row in rows if row["reference_family"] == family
                    ]),
                    "conditional_mean_rmse": summary([
                        row[mean_key] for row in rows if row["reference_family"] == family
                    ]),
                }
                for family in _REFERENCE_FAMILIES
            },
        }

    if kl_below is True and ratio_pass is True:
        transfer_status = "supported_in_pinned_synthetic_family"
    elif all_metrics_valid and ratios_valid and (
        all(float(row["iv_expected_kl_nats_per_step"]) >= float(row["ols_expected_kl_nats_per_step"])
            for row in rows)
        or all(float(row["iv_to_ols_expected_kl_ratio"]) > float(criteria["iv_to_ols_expected_kl_ratio_le_every_cell"])
               for row in rows)
    ):
        transfer_status = "refuted_in_pinned_synthetic_family"
    else:
        transfer_status = "unresolved"

    return {
        "output_path_indices": [int(value) for value in range(1, horizon + 1)],
        "frozen_round1_gains": [
            {"seed": int(seed), "ols_gain": float(gains["ols"][index]), "iv_gain": float(gains["iv"][index])}
            for index, seed in enumerate(seeds)
        ],
        "reference_families": list(_REFERENCE_FAMILIES),
        "reference_formulas_frozen_in_source": _REFERENCE_FORMULAS,
        "cell_axes": {
            "fit_seeds": [int(value) for value in seeds],
            "validation_seeds": [int(value) for value in validation_seeds],
            "policy_gains": [float(value) for value in policies],
            "reference_families": list(_REFERENCE_FAMILIES),
            "cells_are_independent_statistical_replicates": False,
        },
        "cell_count": len(rows),
        "validation_seed_count": int(validation_seeds.size),
        "model_seed_count": int(seeds.size),
        "policy_count": int(policies.size),
        "reference_family_count": len(_REFERENCE_FAMILIES),
        "all_cells": rows,
        "all_cell_mean_and_range_summaries": summaries,
        "criteria": {
            "iv_expected_kl_below_ols_every_seed_policy_reference": {
                "passed": kl_below,
                "status": "valid" if all_metrics_valid else "invalid_cells",
                "valid_cell_count": sum(row["cell_status"] == "valid" for row in rows),
                "cell_count": len(rows),
            },
            "iv_to_ols_expected_kl_ratio_le_every_cell": {
                "cutoff": float(criteria["iv_to_ols_expected_kl_ratio_le_every_cell"]),
                "passed": ratio_pass,
                "status": "valid" if ratios_valid else "invalid_or_undefined_ratio",
                "valid_ratio_count": sum(row["ratio_status"] == "valid" for row in rows),
                "cell_count": len(rows),
            },
        },
        "transfer_status": transfer_status,
        "sequential_law_scope": {
            "state": "[y,v]",
            "transition": "[[-b*k,rho],[0,rho]]",
            "reference_input_vector": "[b,0]",
            "innovation_loading": "[sigma,sigma]",
            "initial_state": [initial_y, initial_v],
            "output_path": "y[1..32], excluding deterministic y0",
            "predictor_conditions_on_realized_future_u_or_y": False,
            "noise_parameters_known_to_both_methods": True,
            "parameter_posterior_uncertainty_modeled": False,
        },
    }


def _simulate_direct_paths(
    *, b: float, rho: float, sigma: float, k: float, reference: np.ndarray,
    initial_y: float, initial_v: float, path_count: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Directly recurse through y, v, u and innovations; no analytic transition call."""
    horizon = int(reference.size)
    rng = np.random.default_rng(int(seed))
    y_paths = np.empty((path_count, horizon), dtype=np.float64)
    v_paths = np.empty((path_count, horizon), dtype=np.float64)
    u_paths = np.empty((path_count, horizon), dtype=np.float64)
    innovation_paths = np.empty((path_count, horizon), dtype=np.float64)
    y = np.full(path_count, float(initial_y), dtype=np.float64)
    v = np.full(path_count, float(initial_v), dtype=np.float64)
    for time_index in range(horizon):
        innovation = rng.normal(0.0, sigma, size=path_count)
        control = -k * y + float(reference[time_index])
        v_next = rho * v + innovation
        y_next = b * control + v_next
        y_paths[:, time_index] = y_next
        v_paths[:, time_index] = v_next
        u_paths[:, time_index] = control
        innovation_paths[:, time_index] = innovation
        y = y_next
        v = v_next
    return y_paths, v_paths, u_paths, innovation_paths


def _make_evidence(
    registration: dict[str, Any], frozen_rows: list[dict[str, float | int]], source_hash: str
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    settings = registration["settings"]
    expected_seeds = [int(value) for value in settings["seeds"]]
    if [int(row["seed"]) for row in frozen_rows] != expected_seeds:
        raise ValueError("saved round-one gain metrics do not match the registered seed panel")
    if any(not math.isfinite(float(row["ols_gain"])) or not math.isfinite(float(row["iv_gain"]))
           for row in frozen_rows):
        raise ValueError("saved round-one gain metrics contain nonfinite estimates")
    validation_seeds, references = _validation_references(registration)
    fit_seeds = np.asarray([row["seed"] for row in frozen_rows], dtype=np.int64)
    ols_gains = np.asarray([row["ols_gain"] for row in frozen_rows], dtype=np.float64)
    iv_gains = np.asarray([row["iv_gain"] for row in frozen_rows], dtype=np.float64)
    horizon = int(settings["horizon"])
    mc_seeds = np.asarray(settings["monte_carlo_law_check_seeds"], dtype=np.int64)
    policies = np.asarray(settings["policy_gains"], dtype=np.float64)
    path_count = int(settings["monte_carlo_paths_per_policy"])
    if mc_seeds.size != policies.size:
        raise ValueError("one independent registered Monte Carlo seed is required per policy")
    mc_reference = references[0, 0].copy()
    b = float(settings["b"])
    rho = float(settings["rho"])
    sigma = float(settings["epsilon_sigma"])
    initial_y = float(settings["initial_y"])
    initial_v = float(settings["initial_v"])
    if initial_y != 0.0 or initial_v != 0.0:
        raise ValueError("round2 Monte Carlo law requires the known zero initial state")
    mc_y = np.empty((policies.size, path_count, horizon), dtype=np.float64)
    mc_v = np.empty_like(mc_y)
    mc_u = np.empty_like(mc_y)
    mc_innovations = np.empty_like(mc_y)
    for policy_index, policy in enumerate(policies):
        y_paths, v_paths, u_paths, innovations = _simulate_direct_paths(
            b=b, rho=rho, sigma=sigma, k=float(policy), reference=mc_reference,
            initial_y=initial_y, initial_v=initial_v, path_count=path_count,
            seed=int(mc_seeds[policy_index]),
        )
        mc_y[policy_index] = y_paths
        mc_v[policy_index] = v_paths
        mc_u[policy_index] = u_paths
        mc_innovations[policy_index] = innovations

    arrays = {
        "fit_seeds": fit_seeds,
        "frozen_ols_gains": ols_gains,
        "frozen_iv_gains": iv_gains,
        "validation_seeds": validation_seeds,
        "validation_references": references,
        "reference_family_names": np.asarray(_REFERENCE_FAMILIES, dtype="U32"),
        "mc_simulation_seeds": mc_seeds,
        "mc_policy_gains": policies,
        "mc_reference": mc_reference,
        "mc_path_indices": np.arange(1, horizon + 1, dtype=np.int64),
        "mc_y_paths": mc_y,
        "mc_v_paths": mc_v,
        "mc_u_paths": mc_u,
        "mc_innovation_paths": mc_innovations,
        "mc_initial_state": np.asarray([initial_y, initial_v], dtype=np.float64),
    }
    source = {
        "card_id": "C06",
        "round": 1,
        "result_path": "experiments/control_id_20261029/artifacts/C06/round1/result.json",
        "result_sha256": source_hash,
        "gain_metric_path": "metrics.per_seed.feedback_colored",
        "refit": False,
        "gain_rows": frozen_rows,
    }
    return arrays, source


def _mc_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    policies = np.asarray(arrays["mc_policy_gains"], dtype=np.float64)
    seeds = np.asarray(arrays["mc_simulation_seeds"], dtype=np.int64)
    expected_policies = np.asarray(settings["policy_gains"], dtype=np.float64)
    expected_seeds = np.asarray(settings["monte_carlo_law_check_seeds"], dtype=np.int64)
    if not np.array_equal(policies, expected_policies) or not np.array_equal(seeds, expected_seeds):
        raise ValueError("saved direct-rollout policy/seed assignment differs from registration")
    reference = np.asarray(arrays["mc_reference"], dtype=np.float64)
    validation_references = np.asarray(arrays["validation_references"], dtype=np.float64)
    if reference.shape != (int(settings["horizon"]),) or not np.array_equal(reference, validation_references[0, 0]):
        raise ValueError("direct rollout must use the first validation seed's multisine reference")
    if not np.all(np.isfinite(reference)) or np.any(np.abs(reference) > 1.0 + 1e-14):
        raise ValueError("direct rollout reference is invalid or outside its bounded domain")

    y_paths = np.asarray(arrays["mc_y_paths"], dtype=np.float64)
    v_paths = np.asarray(arrays["mc_v_paths"], dtype=np.float64)
    u_paths = np.asarray(arrays["mc_u_paths"], dtype=np.float64)
    innovation_paths = np.asarray(arrays["mc_innovation_paths"], dtype=np.float64)
    horizon = int(settings["horizon"])
    path_count = int(settings["monte_carlo_paths_per_policy"])
    expected_shape = (policies.size, path_count, horizon)
    if any(value.shape != expected_shape for value in (y_paths, v_paths, u_paths, innovation_paths)):
        raise ValueError("saved direct Monte Carlo paths have inconsistent dimensions")
    if any(not np.all(np.isfinite(value)) for value in (y_paths, v_paths, u_paths, innovation_paths)):
        raise ValueError("saved direct Monte Carlo paths contain nonfinite values")

    b = float(settings["b"])
    rho = float(settings["rho"])
    sigma = float(settings["epsilon_sigma"])
    initial_y, initial_v = (float(value) for value in arrays["mc_initial_state"])
    if initial_y != 0.0 or initial_v != 0.0:
        raise ValueError("saved direct paths do not use the registered known zero initial state")
    rows: list[dict[str, Any]] = []
    for policy_index, policy in enumerate(policies):
        ys = y_paths[policy_index]
        vs = v_paths[policy_index]
        us = u_paths[policy_index]
        eps = innovation_paths[policy_index]
        y_previous = np.concatenate((np.full((path_count, 1), initial_y), ys[:, :-1]), axis=1)
        v_previous = np.concatenate((np.full((path_count, 1), initial_v), vs[:, :-1]), axis=1)
        expected_u = -float(policy) * y_previous + reference[None, :]
        expected_v = rho * v_previous + eps
        expected_y = b * us + vs
        residuals = {
            "control_max_abs": float(np.max(np.abs(us - expected_u))),
            "disturbance_max_abs": float(np.max(np.abs(vs - expected_v))),
            "output_max_abs": float(np.max(np.abs(ys - expected_y))),
        }
        recursion_valid = all(value <= 1e-12 for value in residuals.values())
        analytic_mean, analytic_covariance, law_status = _analytic_path_law(
            b=b, k=float(policy), rho=rho, sigma=sigma, reference=reference,
            initial_y=initial_y, initial_v=initial_v,
        )
        if law_status != "valid" or analytic_mean is None or analytic_covariance is None:
            rows.append({
                "policy_gain": float(policy),
                "simulation_seed": int(seeds[policy_index]),
                "path_count": path_count,
                "analytic_law_status": law_status,
                "direct_recursion_status": "valid" if recursion_valid else "invalid_direct_path_recursion",
                "direct_recursion_max_abs_residuals": residuals,
                "sample_mean": None,
                "analytic_mean": None,
                "mean_difference": None,
                "max_abs_mean_difference": None,
                "covariance_relative_frobenius_error": None,
                "status": "invalid_analytic_law",
            })
            continue
        sample_mean = np.mean(ys, axis=0)
        sample_covariance = np.cov(ys, rowvar=False, ddof=1)
        mean_difference = sample_mean - analytic_mean
        covariance_denominator = float(np.linalg.norm(analytic_covariance, ord="fro"))
        if covariance_denominator <= 0.0 or not math.isfinite(covariance_denominator):
            covariance_error = None
            covariance_status = "invalid_zero_or_nonfinite_analytic_covariance_norm"
        else:
            covariance_error = float(
                np.linalg.norm(sample_covariance - analytic_covariance, ord="fro")
                / covariance_denominator
            )
            covariance_status = "valid" if math.isfinite(covariance_error) else "nonfinite_covariance_error"
            if not math.isfinite(covariance_error):
                covariance_error = None
        max_mean_abs = float(np.max(np.abs(mean_difference)))
        status = "valid" if (
            recursion_valid and math.isfinite(max_mean_abs) and covariance_error is not None
        ) else "invalid_direct_rollout_or_moment"
        rows.append({
            "policy_gain": float(policy),
            "simulation_seed": int(seeds[policy_index]),
            "path_count": path_count,
            "analytic_law_status": "valid",
            "direct_recursion_status": "valid" if recursion_valid else "invalid_direct_path_recursion",
            "direct_recursion_max_abs_residuals": residuals,
            "sample_mean": [float(value) for value in sample_mean],
            "analytic_mean": [float(value) for value in analytic_mean],
            "mean_difference": [float(value) for value in mean_difference],
            "max_abs_mean_difference": max_mean_abs,
            "covariance_relative_frobenius_error": covariance_error,
            "covariance_status": covariance_status,
            "status": status,
        })

    mean_values = [row["max_abs_mean_difference"] for row in rows]
    covariance_values = [row["covariance_relative_frobenius_error"] for row in rows]
    all_valid = all(row["status"] == "valid" for row in rows)
    mean_cutoff = float(criteria["direct_simulation_mean_max_abs_error_lt"])
    covariance_cutoff = float(criteria["direct_simulation_covariance_relative_error_lt"])
    mean_pass = all(float(value) < mean_cutoff for value in mean_values) if all_valid else None
    covariance_pass = all(float(value) < covariance_cutoff for value in covariance_values) if all_valid else None
    return {
        "path_count_per_policy": path_count,
        "reference": "first validation seed (6200) multisine",
        "direct_simulation_uses_sequential_y_v_policy_recursion": True,
        "simulation_seed_assignment": [
            {"policy_gain": float(policy), "seed": int(seed)}
            for policy, seed in zip(policies, seeds)
        ],
        "per_policy_moment_checks": rows,
        "criteria": {
            "direct_simulation_mean_max_abs_error_lt": {
                "cutoff": mean_cutoff,
                "passed": mean_pass,
                "status": "valid" if all_valid else "invalid_rollout_or_moments",
            },
            "direct_simulation_covariance_relative_error_lt": {
                "cutoff": covariance_cutoff,
                "passed": covariance_pass,
                "status": "valid" if all_valid else "invalid_rollout_or_moments",
            },
        },
    }


def _calculate_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    return {
        "analytic_policy_law_comparison": _analytic_metrics(arrays, registration),
        "direct_monte_carlo_law_check": _mc_metrics(arrays, registration),
        "known_noise_and_uncertainty_scope": {
            "rho": float(registration["settings"]["rho"]),
            "innovation_sigma": float(registration["settings"]["epsilon_sigma"]),
            "noise_structure_supplied_to_both_methods": True,
            "gain_parameter_posterior_uncertainty_modeled": False,
            "future_realized_controls_or_outputs_used_as_predictors": False,
        },
    }


def _same_value(saved: Any, recomputed: Any) -> bool:
    if isinstance(saved, dict) and isinstance(recomputed, dict):
        return saved.keys() == recomputed.keys() and all(
            _same_value(saved[key], recomputed[key]) for key in saved
        )
    if isinstance(saved, list) and isinstance(recomputed, list):
        return len(saved) == len(recomputed) and all(
            _same_value(left, right) for left, right in zip(saved, recomputed)
        )
    if isinstance(saved, bool) or isinstance(recomputed, bool):
        return saved is recomputed
    if isinstance(saved, (int, float)) and isinstance(recomputed, (int, float)):
        return math.isclose(float(saved), float(recomputed), rel_tol=1e-10, abs_tol=1e-12)
    return saved == recomputed


def _verify_frozen_source(report: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    frozen_rows, source_hash = _frozen_round1_metrics()
    if source_hash != report["frozen_gain_source"]["result_sha256"]:
        raise ValueError("round-one C06 gain source changed since round2 execution")
    expected_seeds = np.asarray([row["seed"] for row in frozen_rows], dtype=np.int64)
    expected_ols = np.asarray([row["ols_gain"] for row in frozen_rows], dtype=np.float64)
    expected_iv = np.asarray([row["iv_gain"] for row in frozen_rows], dtype=np.float64)
    if not np.array_equal(arrays["fit_seeds"], expected_seeds):
        raise ValueError("saved round2 fit-seed panel no longer matches the frozen round1 source")
    if not np.array_equal(arrays["frozen_ols_gains"], expected_ols) or not np.array_equal(
        arrays["frozen_iv_gains"], expected_iv
    ):
        raise ValueError("saved round2 gains differ from the immutable round1 estimates")


def _run(registration: dict[str, Any]) -> None:
    frozen_rows, source_hash = _frozen_round1_metrics()
    arrays, frozen_source = _make_evidence(registration, frozen_rows, source_hash)
    metrics = _calculate_metrics(arrays, registration)
    analytic = metrics["analytic_policy_law_comparison"]
    report = {
        "card_id": "C06",
        "round": 2,
        "scope": "Frozen round-one OLS/IV gains under the registered sequential two-state synthetic law.",
        "frozen_gain_source": frozen_source,
        "reference_definitions": _REFERENCE_FORMULAS,
        "metrics": metrics,
        "verdict": {
            "sequential_policy_law_transfer": analytic["transfer_status"],
            "direct_monte_carlo_mean_check": metrics["direct_monte_carlo_law_check"]["criteria"]["direct_simulation_mean_max_abs_error_lt"]["passed"],
            "direct_monte_carlo_covariance_check": metrics["direct_monte_carlo_law_check"]["criteria"]["direct_simulation_covariance_relative_error_lt"]["passed"],
        },
        "scientific_limits": [
            "Round-one OLS and IV estimates are copied from integrity-checked saved metrics; no gain refit is performed.",
            "The true rho and innovation sigma are known synthetic nuisance parameters supplied to both predictive laws.",
            "The path law is y[1..32], with deterministic y0 excluded and no conditioning on realized future controls or outputs.",
            "Gain parameter posterior uncertainty is not modeled.",
            "Any supported transfer claim is limited to this pinned one-parameter synthetic family and does not guarantee real deployment stability.",
        ],
    }
    save_experiment("C06", 2, report, arrays, source=__file__)


def _recompute(registration: dict[str, Any]) -> None:
    report, arrays = read_experiment("C06", 2)
    _verify_frozen_source(report, arrays)
    metrics = _calculate_metrics(arrays, registration)
    agrees = _same_value(report["metrics"], metrics)
    print(json.dumps({
        "card_id": "C06",
        "round": 2,
        "recomputed_metrics": metrics,
        "matches_saved_metrics": agrees,
        "comparison_tolerance": {"rtol": 1e-10, "atol": 1e-12},
        "frozen_round1_gains_refit": False,
    }, indent=2, sort_keys=True, allow_nan=False))
    if not agrees:
        raise AssertionError("recomputed C06 metrics differ from saved result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, choices=(2,), required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C06", args.round)
    if args.recompute:
        _recompute(registration)
    else:
        _run(registration)


if __name__ == "__main__":
    main()

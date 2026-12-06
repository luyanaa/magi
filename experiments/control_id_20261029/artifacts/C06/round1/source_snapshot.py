"""C06: a pinned feedback fixture, aligned OLS/IV, controls, and leakage algebra.

This is a one-parameter synthetic gain model, not general closed-loop system
identification.  The feedback bias mechanism is correlation of the input with
the colored disturbance component; it is not a claim that future innovations
are automatically correlated with past information, nor that correctly
specified direct PEM is inconsistent.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any

import numpy as np

from experiment_io import load_registration, read_experiment, save_experiment

_SCENARIOS = {
    "feedback_colored": "registered k_train feedback with colored disturbance",
    "no_feedback_colored": "negative control k=0 with colored disturbance",
    "feedback_white": "negative control rho=0 with feedback",
}
_NUMERIC_ROW_FIELDS = (
    "ols_gain", "iv_gain", "ols_abs_gain_error", "iv_abs_gain_error",
    "instrument_r_u_mean_product", "instrument_r_u_correlation",
    "instrument_first_stage_coefficient", "instrument_v_next_correlation",
    "innovation_u_correlation", "innovation_y_current_correlation",
    "innovation_r_correlation", "u_v_next_projection",
    "u_colored_disturbance_projection", "u_future_innovation_projection",
    "u_disturbance_projection_decomposition_residual",
)


def _simulate(
    *, b: float, rho: float, k: float, epsilon: np.ndarray, reference: np.ndarray,
    burn: int, train_length: int,
) -> dict[str, np.ndarray]:
    total = burn + train_length
    y = np.zeros(total + 1, dtype=np.float64)
    disturbance = np.zeros(total + 1, dtype=np.float64)
    control = np.zeros(total, dtype=np.float64)
    for time_index in range(total):
        disturbance[time_index + 1] = rho * disturbance[time_index] + epsilon[time_index + 1]
        control[time_index] = -k * y[time_index] + reference[time_index]
        y[time_index + 1] = b * control[time_index] + disturbance[time_index + 1]

    train = slice(burn, total)
    return {
        "u": control[train].copy(),
        "r": reference[train].copy(),
        "y_current": y[burn:total].copy(),
        "y_next": y[burn + 1:total + 1].copy(),
        "v_current": disturbance[burn:total].copy(),
        "v_next": disturbance[burn + 1:total + 1].copy(),
        "innovation_next": epsilon[burn + 1:total + 1].copy(),
    }


def _generate_arrays(registration: dict[str, Any]) -> dict[str, np.ndarray]:
    settings = registration["settings"]
    seeds = np.asarray(settings["seeds"], dtype=np.int64)
    burn = int(settings["burn"])
    train_length = int(settings["train_length"])
    total = burn + train_length
    scenarios = {
        "feedback_colored": (float(settings["k_train"]), float(settings["rho"])),
        "no_feedback_colored": (0.0, float(settings["rho"])),
        "feedback_white": (float(settings["k_train"]), 0.0),
    }
    arrays: dict[str, np.ndarray] = {
        "seeds": seeds,
        "transition_indices": np.arange(burn, total, dtype=np.int64),
    }
    for scenario in scenarios:
        for field in ("u", "r", "y_current", "y_next", "v_current", "v_next", "innovation_next"):
            arrays[f"{scenario}_{field}"] = np.empty(
                (seeds.size, train_length), dtype=np.float64
            )

    for seed_index, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        reference = rng.uniform(-1.0, 1.0, size=total).astype(np.float64)
        epsilon = rng.normal(
            loc=0.0, scale=float(settings["epsilon_sigma"]), size=total + 1
        ).astype(np.float64)
        for scenario, (k, rho) in scenarios.items():
            traces = _simulate(
                b=float(settings["b"]), rho=rho, k=k, epsilon=epsilon,
                reference=reference, burn=burn, train_length=train_length,
            )
            for field, values in traces.items():
                arrays[f"{scenario}_{field}"][seed_index] = values

    # Exact finite-support algebra: observing the realized future feedback
    # control reveals y1 and epsilon1; intervening to set that control does not.
    leakage_epsilon = np.linspace(-1.0, 1.0, 101, dtype=np.float64)
    leakage_u0 = np.full_like(leakage_epsilon, 0.25)
    leakage_y1 = leakage_u0 + leakage_epsilon
    leakage_k = float(settings["k_train"])
    leakage_future_u1 = -leakage_k * leakage_y1
    leakage_decoded_epsilon = -leakage_future_u1 / leakage_k - leakage_u0
    intervention_value = float(np.mean(leakage_future_u1))
    arrays.update({
        "leakage_epsilon": leakage_epsilon,
        "leakage_u0": leakage_u0,
        "leakage_y1": leakage_y1,
        "leakage_future_u1_observed": leakage_future_u1,
        "leakage_epsilon_decoded_from_future_u1": leakage_decoded_epsilon,
        "leakage_future_u1_intervened": np.full_like(leakage_epsilon, intervention_value),
    })
    return arrays


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_centered = left - float(np.mean(left))
    right_centered = right - float(np.mean(right))
    denominator = float(np.sqrt(np.dot(left_centered, left_centered)
                                 * np.dot(right_centered, right_centered)))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left_centered, right_centered) / denominator)


def _scenario_rows(
    arrays: dict[str, np.ndarray], scenario: str, seeds: np.ndarray,
    *, b: float, rho: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(seeds):
        u = arrays[f"{scenario}_u"][seed_index]
        r = arrays[f"{scenario}_r"][seed_index]
        y_current = arrays[f"{scenario}_y_current"][seed_index]
        y_next = arrays[f"{scenario}_y_next"][seed_index]
        v_current = arrays[f"{scenario}_v_current"][seed_index]
        v_next = arrays[f"{scenario}_v_next"][seed_index]
        innovation_next = arrays[f"{scenario}_innovation_next"][seed_index]
        ols_denominator = float(np.dot(u, u))
        iv_denominator = float(np.dot(r, u))
        if ols_denominator <= 0.0 or abs(iv_denominator) <= np.finfo(np.float64).tiny:
            raise ValueError(f"degenerate design matrix in {scenario}, seed {seed}")
        ols_gain = float(np.dot(u, y_next) / ols_denominator)
        iv_gain = float(np.dot(r, y_next) / iv_denominator)
        colored_component = rho * v_current
        colored_projection = float(np.dot(u, colored_component) / ols_denominator)
        innovation_projection = float(np.dot(u, innovation_next) / ols_denominator)
        rows.append({
            "seed": int(seed),
            "ols_gain": ols_gain,
            "iv_gain": iv_gain,
            "ols_abs_gain_error": abs(ols_gain - b),
            "iv_abs_gain_error": abs(iv_gain - b),
            "instrument_r_u_mean_product": float(np.mean(r * u)),
            "instrument_r_u_correlation": _correlation(r, u),
            "instrument_first_stage_coefficient": float(iv_denominator / np.dot(r, r)),
            "instrument_v_next_correlation": _correlation(r, v_next),
            "innovation_u_correlation": _correlation(innovation_next, u),
            "innovation_y_current_correlation": _correlation(innovation_next, y_current),
            "innovation_r_correlation": _correlation(innovation_next, r),
            "u_v_next_projection": float(np.dot(u, v_next) / ols_denominator),
            "u_colored_disturbance_projection": colored_projection,
            "u_future_innovation_projection": innovation_projection,
            "u_disturbance_projection_decomposition_residual": float(
                (ols_gain - b) - colored_projection - innovation_projection
            ),
        })
    return rows


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for field in _NUMERIC_ROW_FIELDS:
        values = np.asarray([row[field] for row in rows], dtype=np.float64)
        summary[field] = {
            "mean": float(np.mean(values)),
            "minimum": float(np.min(values)),
            "maximum": float(np.max(values)),
        }
    return summary


def _leakage_metrics(arrays: dict[str, np.ndarray], k: float) -> dict[str, Any]:
    if k == 0.0:
        raise ValueError("future-control inversion requires nonzero feedback gain")
    epsilon = arrays["leakage_epsilon"]
    observed_u1 = arrays["leakage_future_u1_observed"]
    intervened_u1 = arrays["leakage_future_u1_intervened"]
    decoded = -observed_u1 / k - arrays["leakage_u0"]
    saved_decoded = arrays["leakage_epsilon_decoded_from_future_u1"]
    if not np.all(intervened_u1 == intervened_u1[0]):
        raise ValueError("intervention control must be fixed independently of epsilon")
    remaining_variance = float(np.var(epsilon))
    observed_residual = epsilon - decoded
    intervention_baseline = epsilon - float(np.mean(epsilon))
    return {
        "observed_future_control_unique_values": int(np.unique(observed_u1).size),
        "observed_future_control_reconstruction_max_abs_error": float(
            np.max(np.abs(arrays["leakage_y1"] - (-observed_u1 / k)))
        ),
        "observed_epsilon_decode_saved_array_max_abs_difference": float(
            np.max(np.abs(decoded - saved_decoded))
        ),
        "observed_future_control_epsilon_reconstruction_rmse": float(
            np.sqrt(np.mean(observed_residual ** 2))
        ),
        "observed_conditioning_residual_variance": float(np.var(observed_residual)),
        "epsilon_variance_before_conditioning": remaining_variance,
        "intervened_future_control_unique_values": int(np.unique(intervened_u1).size),
        "epsilon_variance_after_intervening_on_future_control": float(np.var(epsilon)),
        "intervention_only_unconditional_mean_rmse": float(
            np.sqrt(np.mean(intervention_baseline ** 2))
        ),
        "interpretation": (
            "INVALID as model evidence: the observed future feedback control is a deterministic "
            "function of y1 and therefore leaks y1 (and epsilon1 when u0 is known). A do(u1=c) "
            "intervention breaks that information path and leaves epsilon1 unresolved."
        ),
    }


def _calculate_metrics(arrays: dict[str, np.ndarray], registration: dict[str, Any]) -> dict[str, Any]:
    settings = registration["settings"]
    criteria = registration["support_criteria"]
    seeds = np.asarray(arrays["seeds"], dtype=np.int64)
    expected_seeds = np.asarray(settings["seeds"], dtype=np.int64)
    if not np.array_equal(seeds, expected_seeds):
        raise ValueError("saved seed panel differs from the C06 registration")
    expected_transitions = np.arange(
        int(settings["burn"]), int(settings["burn"]) + int(settings["train_length"]),
        dtype=np.int64,
    )
    if not np.array_equal(arrays["transition_indices"], expected_transitions):
        raise ValueError("saved transition indices do not match burn-in and training length")

    b = float(settings["b"])
    rho = float(settings["rho"])
    scenarios = {
        "feedback_colored": rho,
        "no_feedback_colored": rho,
        "feedback_white": 0.0,
    }
    per_seed: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for scenario, scenario_rho in scenarios.items():
        rows = _scenario_rows(arrays, scenario, seeds, b=b, rho=scenario_rho)
        per_seed[scenario] = rows
        summaries[scenario] = _summarize_rows(rows)

    ols_cutoff = float(criteria["ols_absolute_gain_error_gt"])
    iv_cutoff = float(criteria["iv_absolute_gain_error_lt"])
    control_cutoff = float(criteria["negative_control_ols_absolute_gain_error_lt"])
    main_rows = per_seed["feedback_colored"]
    no_feedback_rows = per_seed["no_feedback_colored"]
    white_noise_rows = per_seed["feedback_white"]
    criteria_results = {
        "feedback_colored_ols_error_exceeds_cutoff_all_seeds": {
            "passed": all(row["ols_abs_gain_error"] > ols_cutoff for row in main_rows),
            "seeds_meeting": sum(row["ols_abs_gain_error"] > ols_cutoff for row in main_rows),
            "seed_count": len(main_rows),
            "cutoff": ols_cutoff,
        },
        "feedback_colored_iv_error_below_cutoff_all_seeds": {
            "passed": all(row["iv_abs_gain_error"] < iv_cutoff for row in main_rows),
            "seeds_meeting": sum(row["iv_abs_gain_error"] < iv_cutoff for row in main_rows),
            "seed_count": len(main_rows),
            "cutoff": iv_cutoff,
        },
        "k_zero_control_ols_error_below_cutoff_all_seeds": {
            "passed": all(row["ols_abs_gain_error"] < control_cutoff for row in no_feedback_rows),
            "seeds_meeting": sum(row["ols_abs_gain_error"] < control_cutoff for row in no_feedback_rows),
            "seed_count": len(no_feedback_rows),
            "cutoff": control_cutoff,
        },
        "rho_zero_control_ols_error_below_cutoff_all_seeds": {
            "passed": all(row["ols_abs_gain_error"] < control_cutoff for row in white_noise_rows),
            "seeds_meeting": sum(row["ols_abs_gain_error"] < control_cutoff for row in white_noise_rows),
            "seed_count": len(white_noise_rows),
            "cutoff": control_cutoff,
        },
    }
    all_criteria = all(item["passed"] for item in criteria_results.values())
    if all_criteria:
        mechanism_status = "supported_in_fixture"
    elif not (
        criteria_results["k_zero_control_ols_error_below_cutoff_all_seeds"]["passed"]
        and criteria_results["rho_zero_control_ols_error_below_cutoff_all_seeds"]["passed"]
    ):
        mechanism_status = "unresolved"
    elif (
        all(
            row["ols_abs_gain_error"] < ols_cutoff
            and not math.isclose(row["ols_abs_gain_error"], ols_cutoff,
                                 rel_tol=1e-10, abs_tol=1e-12)
            for row in main_rows
        )
        or all(
            row["iv_abs_gain_error"] > iv_cutoff
            and not math.isclose(row["iv_abs_gain_error"], iv_cutoff,
                                 rel_tol=1e-10, abs_tol=1e-12)
            for row in main_rows
        )
    ):
        mechanism_status = "refuted_in_fixture"
    else:
        mechanism_status = "unresolved"

    leakage = _leakage_metrics(arrays, float(settings["k_train"]))
    leakage["algebra"] = {
        "observational_feedback": "y1 = u0 + epsilon1; u1 = -k*y1; epsilon1 = -u1/k - u0",
        "intervention": "do(u1=c) replaces the feedback equation; the fixed c does not identify epsilon1",
        "evidence_class": "deterministic leakage counterexample, INVALID as model/predictor evidence",
    }
    return {
        "scenario_descriptions": _SCENARIOS,
        "seed_order": [int(seed) for seed in seeds],
        "per_seed": per_seed,
        "panel_summary_mean_and_range": summaries,
        "registered_criteria": criteria_results,
        "mechanism_status": mechanism_status,
        "future_control_leakage": leakage,
        "scope": (
            "Synthetic one-parameter gain model. Future innovations are generated independently "
            "of past information; the colored disturbance component rho*v[t] can project onto the "
            "feedback input u[t]. This fixture does not imply automatic nonzero E[epsilon[t+1] Z_past], "
            "does not test correctly specified direct PEM, and is not full stochastic subspace identification."
        ),
        "followup_status": "Sequential policy-distribution evaluation is a round2 candidate only; not implemented or executed here.",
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


def _run(registration: dict[str, Any]) -> None:
    arrays = _generate_arrays(registration)
    metrics = _calculate_metrics(arrays, registration)
    report = {
        "card_id": "C06",
        "round": 1,
        "metrics": metrics,
        "verdict": {
            "feedback_colored_gain_mechanism": metrics["mechanism_status"],
            "future_control_leakage": "invalid_as_model_evidence",
        },
        "scientific_limits": [
            "OLS/IV comparisons concern this registered one-parameter synthetic law only.",
            "Both negative controls are reported separately; a failed control makes the mechanism unresolved.",
            "An innovation is orthogonal to past information by construction; finite-sample correlations are diagnostics, not proof of a universal condition.",
            "Direct PEM may be consistent under a correct noise model; this card does not test or refute it.",
            "The future-control-conditioned oracle-looking result is INVALID as predictive/model evidence.",
            "Sequential closed-loop policy-distribution evaluation remains a round2 candidate and was not run.",
        ],
    }
    save_experiment("C06", 1, report, arrays, source=__file__)


def _recompute(round_number: int, registration: dict[str, Any]) -> None:
    report, arrays = read_experiment("C06", round_number)
    recalculated = _calculate_metrics(arrays, registration)
    agrees = _same_value(report["metrics"], recalculated)
    print(json.dumps({
        "card_id": "C06",
        "round": round_number,
        "recomputed_metrics": recalculated,
        "matches_saved_metrics": agrees,
        "comparison_tolerance": {"rtol": 1e-10, "atol": 1e-12},
    }, indent=2, sort_keys=True, allow_nan=False))
    if not agrees:
        raise AssertionError("recomputed C06 metrics differ from saved result")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    registration = load_registration("C06", args.round)
    if args.recompute:
        _recompute(args.round, registration)
    else:
        _run(registration)


if __name__ == "__main__":
    main()

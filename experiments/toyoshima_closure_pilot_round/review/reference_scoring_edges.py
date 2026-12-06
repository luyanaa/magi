#!/usr/bin/env python3
"""Small synthetic math checks for finite-ensemble scoring edge cases.

Local only: no project data, model fits, frame data, network access, or outputs
other than the JSON summary on stdout. Run with the repository's existing venv.
"""

import json
import math

import numpy as np
from scipy.special import ndtr

SEED = 20261112
N_ENERGY_REPS = 50_000
N_ENSEMBLE_REPS = 100_000
ENSEMBLE_SIZE = 16


def expected_abs_normal(mean: float, sd: float) -> float:
    """Return E|Z| for Z ~ N(mean, sd**2), analytically."""
    a = abs(mean)
    z = a / sd
    return sd * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * z * z) + a * (
        2.0 * float(ndtr(z)) - 1.0
    )


def mean_and_se(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def main() -> None:
    rng = np.random.default_rng(SEED)

    # (a) A small 3-component 1D Gaussian mixture.  Analytic absolute-normal
    # expectations give the exact mixture energy score and the V-statistic's
    # missing within-component diagonal contribution.
    weights = np.array([0.2, 0.5, 0.3])
    means = np.array([-0.8, 0.25, 1.3])
    sds = np.array([0.4, 1.1, 0.6])
    target = 0.1
    first_moment = sum(
        weights[k] * expected_abs_normal(means[k] - target, sds[k])
        for k in range(weights.size)
    )
    pair_moment = sum(
        weights[i]
        * weights[j]
        * expected_abs_normal(means[i] - means[j], math.hypot(sds[i], sds[j]))
        for i in range(weights.size)
        for j in range(weights.size)
    )
    exact_mixture_es = first_moment - 0.5 * pair_moment
    diagonal_bias = 0.5 * sum(
        weights[k] ** 2 * expected_abs_normal(0.0, math.sqrt(2.0) * sds[k])
        for k in range(weights.size)
    )
    expected_v_es = exact_mixture_es + diagonal_bias

    # One independent draw per component for each replicate. The V-statistic
    # reuses each draw on its diagonal; the independent cross-set estimator
    # does not, and includes i=j component pairs.
    x_a = rng.normal(means, sds, size=(N_ENERGY_REPS, weights.size))
    x_b = rng.normal(means, sds, size=(N_ENERGY_REPS, weights.size))
    first_term = np.sum(weights * np.abs(x_a - target), axis=1)
    within_set_distance = np.abs(x_a[:, :, None] - x_a[:, None, :])
    cross_set_distance = np.abs(x_a[:, :, None] - x_b[:, None, :])
    pair_weights = weights[:, None] * weights[None, :]
    v_scores = first_term - 0.5 * np.sum(within_set_distance * pair_weights, axis=(1, 2))
    cross_scores = first_term - 0.5 * np.sum(cross_set_distance * pair_weights, axis=(1, 2))
    v_mean, v_se = mean_and_se(v_scores)
    cross_mean, cross_se = mean_and_se(cross_scores)
    v_ok = abs(v_mean - expected_v_es) <= 6.0 * v_se
    cross_ok = abs(cross_mean - exact_mixture_es) <= 6.0 * cross_se

    # Required one-component closed-form illustration.
    one_component_true_crps = (math.sqrt(2.0) - 1.0) / math.sqrt(math.pi)
    one_draw_v_expectation = math.sqrt(2.0 / math.pi)
    one_component_bias = 1.0 / math.sqrt(math.pi)
    one_component_identity_ok = math.isclose(
        one_draw_v_expectation - one_component_true_crps,
        one_component_bias,
        rel_tol=0.0,
        abs_tol=1e-14,
    )

    # (b) NumPy's default linear (type-7) 5th/95th sample quantiles. For
    # Uniform(0,1), their expected width/coverage is .9*(M-1)/(M+1).
    m = ENSEMBLE_SIZE
    uniform_draws = rng.random((N_ENSEMBLE_REPS, m))
    uniform_targets = rng.random(N_ENSEMBLE_REPS)
    interval = np.quantile(uniform_draws, [0.05, 0.95], axis=1, method="linear")
    empirical_coverage = float(
        np.mean((uniform_targets >= interval[0]) & (uniform_targets <= interval[1]))
    )
    expected_coverage = 0.90 * (m - 1.0) / (m + 1.0)
    coverage_se = math.sqrt(expected_coverage * (1.0 - expected_coverage) / N_ENSEMBLE_REPS)
    coverage_ok = abs(empirical_coverage - expected_coverage) <= 6.0 * coverage_se

    ranks = np.sum(uniform_draws < uniform_targets[:, None], axis=1)
    randomized_pit = (ranks + rng.random(N_ENSEMBLE_REPS)) / (m + 1.0)
    pit_counts, _ = np.histogram(randomized_pit, bins=np.linspace(0.0, 1.0, 11))
    pit_frequencies = pit_counts / N_ENSEMBLE_REPS
    pit_max_abs_deviation = float(np.max(np.abs(pit_frequencies - 0.1)))
    pit_bin_se = math.sqrt(0.1 * 0.9 / N_ENSEMBLE_REPS)
    pit_ok = pit_max_abs_deviation <= 6.0 * pit_bin_se

    result = {
        "seed": SEED,
        "energy_score": {
            "replicates": N_ENERGY_REPS,
            "mixture_weights": weights.tolist(),
            "component_means": means.tolist(),
            "component_sds": sds.tolist(),
            "target": target,
            "exact_mixture_es": exact_mixture_es,
            "diagonal_v_statistic_bias": diagonal_bias,
            "expected_v_statistic_es": expected_v_es,
            "v_statistic_mc_mean": v_mean,
            "v_statistic_mc_se": v_se,
            "independent_cross_set_mc_mean": cross_mean,
            "independent_cross_set_mc_se": cross_se,
            "v_matches_expected_biased_value_within_6se": bool(v_ok),
            "cross_set_matches_exact_es_within_6se": bool(cross_ok),
            "one_component_n01_target0_true_crps": one_component_true_crps,
            "one_draw_v_expectation": one_draw_v_expectation,
            "one_component_bias": one_component_bias,
            "one_component_identity_ok": bool(one_component_identity_ok),
        },
        "finite_ensemble": {
            "replicates": N_ENSEMBLE_REPS,
            "ensemble_size": m,
            "interval_quantiles": [0.05, 0.95],
            "quantile_method": "linear/type-7",
            "expected_coverage": expected_coverage,
            "empirical_coverage": empirical_coverage,
            "coverage_mc_se": coverage_se,
            "coverage_matches_expectation_within_6se": bool(coverage_ok),
            "randomized_rank_pit_definition": "(count(draw < target) + U)/(M+1), U~Uniform(0,1)",
            "pit_10_bin_frequencies": pit_frequencies.tolist(),
            "pit_max_abs_bin_deviation_from_0.1": pit_max_abs_deviation,
            "pit_bins_within_6se": bool(pit_ok),
        },
        "all_checks_pass": bool(v_ok and cross_ok and one_component_identity_ok and coverage_ok and pit_ok),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

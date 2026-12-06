#!/usr/bin/env python3
"""Synthetic Gaussian oracle audit for the G3 delay-projection contract.

This audit intentionally does not load Toyoshima arrays, checkpoints, or prior
scores.  It uses a stationary raw Gaussian VAR(1), projects a width-two delay
window, and compares an exact conditional Gaussian kernel with two fitted
contracts on independent validation trajectories.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "diagnostics") not in sys.path:
    sys.path.insert(0, str(ROOT / "diagnostics"))

from finite_sample_gaussian import (  # noqa: E402
    projected_var1_covariances,
    simulate_gaussian_var1,
)

RAW_DIMENSION = 2
EMBED_WIDTH = 2
DT_SECONDS = 0.5
HORIZON_STEPS = (4, 10, 20)  # 2, 5, and 10 seconds
TRAINING_LENGTHS = (256, 1024, 4096)
TRAIN_REPLICATES = 16
TRAIN_TRIALS = 4
VALIDATION_TRIALS = 16
VALIDATION_FRAMES = 2048
RAW_SEED = 51731
VALIDATION_SEED = 51829
DRIFT_RATE = 0.7


def _condition_covariance(covariance: np.ndarray) -> np.ndarray:
    """Return a deterministic strictly-positive covariance for NLL evaluation."""
    symmetric = 0.5 * (np.asarray(covariance, dtype=float) + np.asarray(covariance, dtype=float).T)
    values, vectors = np.linalg.eigh(symmetric)
    scale = max(1.0, float(np.max(np.abs(values))))
    floor = max(1e-12 * scale, 32.0 * np.finfo(float).eps * scale)
    return 0.5 * ((vectors * np.maximum(values, floor)) @ vectors.T +
                  ((vectors * np.maximum(values, floor)) @ vectors.T).T)


def _stationary_covariance(transition: np.ndarray, innovation: np.ndarray) -> np.ndarray:
    """Solve P=A P A.T+Q without introducing a numerical fitting step."""
    dimension = transition.shape[0]
    system = np.eye(dimension * dimension) - np.kron(transition, transition)
    covariance = np.linalg.solve(system, innovation.reshape(-1, order="F"))
    covariance = covariance.reshape((dimension, dimension), order="F")
    return _condition_covariance(covariance)


def make_raw_spec() -> dict[str, Any]:
    """Construct the fixed, known stable Gaussian VAR(1) used by this audit."""
    transition = np.asarray([[0.78, 0.16], [-0.08, 0.61]], dtype=float)
    innovation = np.asarray([[0.32, 0.06], [0.06, 0.24]], dtype=float)
    stationary = _stationary_covariance(transition, innovation)
    return {
        "mean": np.zeros(RAW_DIMENSION),
        "transition_matrix": transition,
        "stimulus_coefficient": np.zeros(RAW_DIMENSION),
        "intercept": np.zeros(RAW_DIMENSION),
        "innovation_covariance": innovation,
        "stationary_covariance": stationary,
    }


def make_delay_projection() -> np.ndarray:
    """Project adjacent raw states by their orthonormal average."""
    identity = np.eye(RAW_DIMENSION)
    return np.vstack((identity, identity)) / np.sqrt(float(EMBED_WIDTH))


def exact_projected_kernel(
    spec: Mapping[str, Any], projection: np.ndarray, horizon_steps: int
) -> dict[str, np.ndarray]:
    """Return the exact Gaussian kernel for z[t+h] conditional on z[t].

    ``Gamma_h`` is Cov(z[t+h], z[t]).  Thus the conditional mean is
    ``mu_z + Gamma_h Gamma_0^-1 (z[t]-mu_z)`` and the conditional covariance
    is ``Gamma_0-Gamma_h Gamma_0^-1 Gamma_h.T``.  This is a horizon-wise
    conditional oracle; it does not assert that the delay projection is a
    first-order Markov process.
    """
    if int(horizon_steps) != horizon_steps or horizon_steps < 0:
        raise ValueError("horizon_steps must be a non-negative integer")
    covariances = projected_var1_covariances(
        spec, projection, EMBED_WIDTH, (0, int(horizon_steps)))
    gamma_0 = np.asarray(covariances[0], dtype=float)
    gamma_h = np.asarray(covariances[int(horizon_steps)], dtype=float)
    gain = gamma_h @ np.linalg.inv(gamma_0)
    conditional = _condition_covariance(gamma_0 - gain @ gamma_h.T)
    return {
        "gamma_0": gamma_0,
        "gamma_h": gamma_h,
        "mean_matrix": gain,
        "covariance": conditional,
    }


def _simulate_trials(
    spec: Mapping[str, Any], trials: int, frames: int, seed: int
) -> np.ndarray:
    """Simulate independent raw trials using the shared finite-sample helper."""
    if trials < 1 or frames < EMBED_WIDTH + max(HORIZON_STEPS):
        raise ValueError("trials/frames are too short for the requested horizons")
    intervals = [(i * frames, (i + 1) * frames) for i in range(trials)]
    stimulus = np.zeros(trials * frames, dtype=float)
    raw = simulate_gaussian_var1(spec, stimulus, intervals, seed=int(seed))
    return raw.T.reshape(trials, frames, RAW_DIMENSION)


def project_trajectories(raw: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Apply the fixed width-two delay projection to raw trajectories."""
    values = np.asarray(raw, dtype=float)
    if values.ndim != 3 or values.shape[-1] != RAW_DIMENSION:
        raise ValueError("raw must have shape (trials, frames, raw_dimension)")
    windows = np.lib.stride_tricks.sliding_window_view(
        values, EMBED_WIDTH, axis=1).transpose(0, 1, 3, 2)
    flat = windows.reshape(windows.shape[0], windows.shape[1], -1)
    return flat @ np.asarray(projection, dtype=float)


def validation_pairs(projected: np.ndarray, horizon_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Flatten independent-trajectory projected pairs at one horizon."""
    if horizon_steps < 0 or horizon_steps >= projected.shape[1]:
        raise ValueError("horizon exceeds projected trajectory length")
    limit = projected.shape[1] - horizon_steps
    return projected[:, :limit].reshape(-1, projected.shape[-1]), projected[:, horizon_steps:limit + horizon_steps].reshape(-1, projected.shape[-1])


def fit_affine_gaussian(x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Fit an affine conditional mean and Gaussian residual covariance."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape or x.shape[0] <= x.shape[1]:
        raise ValueError("x and y must be equal two-dimensional arrays with enough rows")
    design = np.column_stack((x, np.ones(x.shape[0])))
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    mean_matrix = coefficients[:-1].T
    intercept = coefficients[-1]
    residual = y - (x @ mean_matrix.T + intercept)
    covariance = _condition_covariance((residual.T @ residual) / float(x.shape[0]))
    return {"mean_matrix": mean_matrix, "intercept": intercept, "covariance": covariance}


def fit_restricted_m1(
    train_pairs: Mapping[int, tuple[np.ndarray, np.ndarray]],
    *,
    dt_seconds: float = DT_SECONDS,
    offset_enabled: bool = True,
) -> dict[str, Any]:
    """Fit fixed-decay OU mean and diffusion moments with equal horizon weight."""
    if not train_pairs:
        raise ValueError("train_pairs cannot be empty")
    dimension = next(iter(train_pairs.values()))[0].shape[1]
    horizon_statistics: list[tuple[float, float, np.ndarray]] = []
    for steps, (x, y) in train_pairs.items():
        alpha = float(np.exp(-DRIFT_RATE * steps * dt_seconds))
        factor = float(
            (1.0 - np.exp(-2.0 * DRIFT_RATE * steps * dt_seconds))
            / (2.0 * DRIFT_RATE))
        horizon_statistics.append((alpha, factor, y - alpha * x))
    if offset_enabled:
        numerator = sum(
            (1.0 - alpha) * residual.mean(axis=0)
            for alpha, _, residual in horizon_statistics)
        denominator = sum(
            (1.0 - alpha) ** 2 for alpha, _, _ in horizon_statistics)
        offset = numerator / denominator
    else:
        offset = np.zeros(dimension)
    diffusion_by_horizon = []
    for alpha, factor, raw_residual in horizon_statistics:
        residual = raw_residual - (1.0 - alpha) * offset
        diffusion_by_horizon.append(
            (residual.T @ residual) / (len(residual) * factor))
    diffusion = _condition_covariance(np.mean(diffusion_by_horizon, axis=0))
    return {
        "drift_rate": float(DRIFT_RATE),
        "offset": offset,
        "diffusion": diffusion,
        "offset_enabled": bool(offset_enabled),
        "horizon_weighting": "equal total training weight per horizon",
        "dt_seconds": float(dt_seconds),
    }


def m1_kernel(model: Mapping[str, Any], horizon_steps: int) -> dict[str, np.ndarray]:
    """Materialize one M1 horizon's affine mean and diffusion covariance."""
    tau = float(horizon_steps) * float(model["dt_seconds"])
    rate = float(model["drift_rate"])
    alpha = float(np.exp(-rate * tau))
    factor = float((1.0 - np.exp(-2.0 * rate * tau)) / (2.0 * rate))
    return {
        "mean_matrix": alpha * np.eye(len(model["offset"])),
        "intercept": (1.0 - alpha) * np.asarray(model["offset"]),
        "covariance": _condition_covariance(factor * np.asarray(model["diffusion"])),
    }


def gaussian_nll(x: np.ndarray, y: np.ndarray, kernel: Mapping[str, np.ndarray]) -> float:
    """Compute mean multivariate Gaussian negative log likelihood in nats."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    matrix = np.asarray(kernel["mean_matrix"], dtype=float)
    intercept = np.asarray(kernel.get("intercept", np.zeros(y.shape[1])), dtype=float)
    covariance = _condition_covariance(np.asarray(kernel["covariance"], dtype=float))
    residual = y - (x @ matrix.T + intercept)
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("conditional covariance must be positive definite")
    quadratic = np.einsum("ni,ij,nj->n", residual, np.linalg.inv(covariance), residual)
    return float(0.5 * (y.shape[1] * np.log(2.0 * np.pi) + logdet + quadratic.mean()))


def _empirical_covariances(projected: np.ndarray, horizons: Sequence[int]) -> dict[int, np.ndarray]:
    centered = projected - projected.mean(axis=(0, 1), keepdims=True)
    result: dict[int, np.ndarray] = {}
    for horizon in horizons:
        x = centered[:, :centered.shape[1] - horizon]
        y = centered[:, horizon:]
        result[int(horizon)] = np.einsum("nti,ntj->ij", y, x) / float(x.shape[0] * x.shape[1])
    return result


def _json_array(value: np.ndarray) -> list[list[float]] | list[float]:
    return np.asarray(value, dtype=float).tolist()


def run_audit(*, seed: int = RAW_SEED) -> dict[str, Any]:
    """Run the complete synthetic-only oracle and training sweep."""
    spec = make_raw_spec()
    projection = make_delay_projection()
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(spec["transition_matrix"]))))
    if spectral_radius >= 1.0:
        raise AssertionError("raw VAR(1) must be stable")
    if not np.allclose(projection.T @ projection, np.eye(RAW_DIMENSION), atol=1e-12):
        raise AssertionError("delay projection columns must be orthonormal")

    all_horizons = tuple(sorted({0, 1, 2, *HORIZON_STEPS}))
    exact = {h: exact_projected_kernel(spec, projection, h) for h in all_horizons}
    non_markov_residual = exact[2]["gamma_h"] - exact[1]["gamma_h"] @ np.linalg.inv(exact[0]["gamma_0"]) @ exact[1]["gamma_h"]
    non_markov_norm = float(np.linalg.norm(non_markov_residual, ord="fro"))
    if non_markov_norm <= 1e-8:
        raise AssertionError("chosen delay projection unexpectedly appears Markov")

    validation_raw = _simulate_trials(spec, VALIDATION_TRIALS, VALIDATION_FRAMES, VALIDATION_SEED + seed)
    validation_projected = project_trajectories(validation_raw, projection)
    empirical = _empirical_covariances(validation_projected, all_horizons)
    simulation_check: dict[str, Any] = {}
    gamma0_norm = float(np.linalg.norm(exact[0]["gamma_0"], ord="fro"))
    for horizon in all_horizons:
        analytic = exact[horizon]["gamma_h"]
        error = float(np.linalg.norm(empirical[horizon] - analytic, ord="fro"))
        relative = error / max(np.linalg.norm(analytic, ord="fro"), 1e-12)
        relative_to_gamma0 = error / gamma0_norm
        # At long lags Gamma_h is small, so a raw relative error would make
        # a finite Monte Carlo moment check spuriously impossible.
        tolerance = 0.10
        if relative_to_gamma0 >= tolerance:
            raise AssertionError(f"simulated covariance check failed at horizon {horizon}: {relative_to_gamma0}")
        conditional_check: dict[str, Any] = {}
        if horizon:
            check_x, check_y = validation_pairs(validation_projected, horizon)
            check_residual = check_y - check_x @ exact[horizon]["mean_matrix"].T
            empirical_conditional = (check_residual.T @ check_residual) / float(check_x.shape[0])
            conditional_error = float(np.linalg.norm(
                empirical_conditional - exact[horizon]["covariance"], ord="fro"))
            conditional_relative = conditional_error / gamma0_norm
            if conditional_relative >= 0.10:
                raise AssertionError(
                    f"simulated conditional covariance check failed at horizon {horizon}: {conditional_relative}")
            conditional_check = {
                "relative_to_gamma0_error": conditional_relative,
                "empirical_conditional_covariance": _json_array(empirical_conditional),
            }
        simulation_check[str(horizon)] = {
            "relative_frobenius_error": relative,
            "relative_to_gamma0_error": relative_to_gamma0,
            "tolerance_relative_to_gamma0": tolerance,
            "empirical_gamma_h": _json_array(empirical[horizon]),
            "conditional_moment_check": conditional_check,
        }

    oracle_kernels = {h: {"mean_matrix": exact[h]["mean_matrix"], "intercept": np.zeros(RAW_DIMENSION), "covariance": exact[h]["covariance"]} for h in HORIZON_STEPS}
    validation = {h: validation_pairs(validation_projected, h) for h in HORIZON_STEPS}
    oracle_nll = {h: gaussian_nll(*validation[h], oracle_kernels[h]) for h in HORIZON_STEPS}

    replicate_rows: list[dict[str, Any]] = []
    for length in TRAINING_LENGTHS:
        frames = length // TRAIN_TRIALS
        for replicate in range(TRAIN_REPLICATES):
            train_seed = seed + length * 17 + replicate
            train_raw = _simulate_trials(spec, TRAIN_TRIALS, frames, train_seed)
            train_projected = project_trajectories(train_raw, projection)
            train_pairs = {h: validation_pairs(train_projected, h) for h in HORIZON_STEPS}
            m1 = fit_restricted_m1(train_pairs)
            horizon_rows: dict[str, Any] = {}
            for horizon in HORIZON_STEPS:
                m0 = fit_affine_gaussian(*train_pairs[horizon])
                m1_horizon = m1_kernel(m1, horizon)
                m0_nll = gaussian_nll(*validation[horizon], m0)
                m1_nll = gaussian_nll(*validation[horizon], m1_horizon)
                horizon_rows[str(horizon)] = {
                    "horizon_steps": horizon,
                    "horizon_seconds": horizon * DT_SECONDS,
                    "oracle_nll": oracle_nll[horizon],
                    "m0_mean_matrix": _json_array(m0["mean_matrix"]),
                    "m0_intercept": _json_array(m0["intercept"]),
                    "m0_covariance": _json_array(m0["covariance"]),
                    "m0_nll": m0_nll,
                    "m0_gap_vs_oracle": m0_nll - oracle_nll[horizon],
                    "m1_mean_matrix": _json_array(m1_horizon["mean_matrix"]),
                    "m1_intercept": _json_array(m1_horizon["intercept"]),
                    "m1_covariance": _json_array(m1_horizon["covariance"]),
                    "m1_nll": m1_nll,
                    "m1_gap_vs_oracle": m1_nll - oracle_nll[horizon],
                    "m1_excess_gap_over_m0": m1_nll - m0_nll,
                }
            replicate_rows.append({
                "training_length_frames": length,
                "training_trial_count": TRAIN_TRIALS,
                "training_frames_per_trial": frames,
                "training_seed": int(train_seed),
                "training_projected_pair_counts_by_horizon": {
                    str(horizon): int(train_pairs[horizon][0].shape[0])
                    for horizon in HORIZON_STEPS
                },
                "replicate": replicate,
                "m1_drift_rate": float(m1["drift_rate"]),
                "m1_offset_enabled": bool(m1["offset_enabled"]),
                "m1_fitted_offset": _json_array(m1["offset"]),
                "m1_fitted_diffusion": _json_array(m1["diffusion"]),
                "horizons": horizon_rows,
            })

    aggregates: list[dict[str, Any]] = []
    for length in TRAINING_LENGTHS:
        rows = [row for row in replicate_rows if row["training_length_frames"] == length]
        by_horizon: dict[str, Any] = {}
        for horizon in HORIZON_STEPS:
            values = [row["horizons"][str(horizon)] for row in rows]
            def summary(name: str) -> dict[str, float]:
                numbers = np.asarray([item[name] for item in values], dtype=float)
                return {"mean": float(numbers.mean()), "spread_std": float(numbers.std(ddof=1))}
            by_horizon[str(horizon)] = {
                "horizon_seconds": horizon * DT_SECONDS,
                "oracle_nll": oracle_nll[horizon],
                "m0": summary("m0_nll"),
                "m0_finite_sample_gap_vs_oracle": summary("m0_gap_vs_oracle"),
                "m1": summary("m1_nll"),
                "m1_gap_vs_oracle": summary("m1_gap_vs_oracle"),
                "m1_restricted_excess_gap_over_m0": summary("m1_excess_gap_over_m0"),
            }
        aggregates.append({"training_length_frames": length, "by_horizon": by_horizon})
    largest = aggregates[-1]
    for item in aggregates:
        for horizon in HORIZON_STEPS:
            current = item["by_horizon"][str(horizon)]
            reference = largest["by_horizon"][str(horizon)]
            current["m1_finite_sample_component_vs_largest_length"] = {
                "mean": current["m1_gap_vs_oracle"]["mean"] - reference["m1_gap_vs_oracle"]["mean"],
                "spread_std": current["m1_gap_vs_oracle"]["spread_std"],
            }
            current["m1_residual_class_bias_reference_largest_length"] = reference["m1_gap_vs_oracle"]

    report = {
        "schema_version": 1,
        "audit": "synthetic_g3_delay_projected_gaussian_oracle",
        "seed": int(seed),
        "synthetic_only": True,
        "real_data_inputs_read": [],
        "checkpoint_inputs_read": [],
        "validation_leakage": False,
        "calibration_split_used": False,
        "units": {"time": "seconds", "sampling_interval_seconds": DT_SECONDS, "loss": "nats per projected state"},
        "raw_process": {
            "dimension": RAW_DIMENSION,
            "transition_matrix": _json_array(spec["transition_matrix"]),
            "innovation_covariance": _json_array(spec["innovation_covariance"]),
            "stationary_covariance": _json_array(spec["stationary_covariance"]),
            "spectral_radius": spectral_radius,
        },
        "projection": {
            "embed_width": EMBED_WIDTH,
            "matrix_delay_major": _json_array(projection),
            "column_orthonormal": True,
            "non_markov_assertion": True,
            "non_markov_residual_frobenius_norm": non_markov_norm,
            "interpretation": "The horizon-wise oracle conditions on projected z[t]; it does not claim z is first-order Markov.",
        },
        "exact_kernels": {
            str(h): {
                "horizon_steps": h,
                "horizon_seconds": h * DT_SECONDS,
                "gamma_0": _json_array(exact[h]["gamma_0"]),
                "gamma_h": _json_array(exact[h]["gamma_h"]),
                "mean_matrix_gamma_h_gamma_0_inverse": _json_array(exact[h]["mean_matrix"]),
                "conditional_covariance": _json_array(exact[h]["covariance"]),
            } for h in HORIZON_STEPS
        },
        "simulated_moment_check": simulation_check,
        "models": {
            "oracle": "known-parameter conditional Gaussian kernel at each horizon",
            "M0": "finite-sample fitted affine Gaussian conditional estimator separately at each horizon",
            "M1": (
                "synthetic restricted OU analogue: fixed continuous drift -0.7 per second, "
                "constant diffusion and shared offset; equal total training weight per horizon"
            ),
            "M1_fit_contract": (
                "equal total training weight per horizon; shared offset by endpoint-mean least squares; "
                "constant diffusion by equal-weight horizon-normalized residual covariance; "
                "not the original checkpoint fitting run"
            ),
        },
        "training_sweep": {
            "training_lengths_frames": list(TRAINING_LENGTHS),
            "training_replicates": TRAIN_REPLICATES,
            "training_trials_per_replicate": TRAIN_TRIALS,
            "training_length_semantics": (
                "total raw training frames across four independent trials per replicate"
            ),
            "validation_seed": int(VALIDATION_SEED + seed),
            "validation_trials": VALIDATION_TRIALS,
            "validation_frames_per_trial": VALIDATION_FRAMES,
            "replicates": replicate_rows,
            "aggregates": aggregates,
            "interpretation": (
                "M0 gap is the finite-sample gap; the M1 reference is the largest tested length, "
                "not an asymptotic estimate. M1 excess over M0 diagnoses restricted-class cost."
            ),
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/blocker_b/g3_d/gaussian_oracle_training_sweep.json")
    parser.add_argument("--seed", type=int, default=RAW_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise SystemExit(f"refusing to overwrite existing output without --overwrite: {output}")
    report = run_audit(seed=args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "schema_version": report["schema_version"], "synthetic_only": True}, indent=2))


if __name__ == "__main__":
    main()

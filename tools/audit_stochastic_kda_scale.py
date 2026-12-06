#!/usr/bin/env python3
"""Synthetic finite-step scale audit for the diagonal stochastic KDA kernel.

The positive control compares one coarse OU step with two independently
sampled half steps.  The analytic composition is formed explicitly as
``A_half @ Q_half @ A_half.T + Q_half``; the coarse covariance is never
constructed from the fine path.  The two negative controls intentionally
replace Gaussian innovations with Rademacher innovations or reuse one noise
vector for both half steps.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


_ROOT = Path(__file__).resolve().parents[1]
_KDA_PATH = _ROOT / "core" / "stochastic_kda.py"
_spec = importlib.util.spec_from_file_location("spectral_stochastic_kda", _KDA_PATH)
if _spec is None or _spec.loader is None:  # pragma: no cover - installation failure
    raise ImportError(f"cannot load stochastic KDA kernel from {_KDA_PATH}")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
SpectralStochasticKDA = _module.SpectralStochasticKDA


# This small, fixed kernel is intentionally unrelated to any data or trained
# parameter.  All quantities are in arbitrary synthetic physical units.
_DECAY = np.array([0.35, 0.9, 1.7], dtype=np.float64)
_SIGMA = np.array([0.8, 1.1, 0.6], dtype=np.float64)
_INITIAL_STATE = np.array([0.7, -0.45, 0.25], dtype=np.float64)
_H = 0.8
_HALF_H = _H / 2.0


def _analytic_ou(decay: np.ndarray, sigma: np.ndarray,
                 state: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the exact diagonal OU mean and integrated covariance."""
    alpha = np.exp(-decay * dt)
    mean = alpha * state
    rates = decay[:, None] + decay[None, :]
    # This branch also states the zero-rate limit, although this audit uses
    # strictly positive rates.
    kernel = np.where(
        rates > 0,
        -np.expm1(-rates * dt) / rates,
        dt,
    )
    covariance = np.diag(sigma**2) * kernel
    return mean, 0.5 * (covariance + covariance.T)


def _covariance(samples: np.ndarray) -> np.ndarray:
    """Population-normalized sample covariance, matching moment estimates."""
    centered = samples - samples.mean(axis=0, keepdims=True)
    return centered.T @ centered / samples.shape[0]


def _relative_error(candidate: np.ndarray, reference: np.ndarray) -> float:
    scale = max(float(np.linalg.norm(reference)), 1e-300)
    return float(np.linalg.norm(candidate - reference) / scale)


def _max_abs(candidate: np.ndarray, reference: np.ndarray) -> float:
    return float(np.max(np.abs(candidate - reference)))


def _as_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(array, dtype=torch.float64)


def _kernel_call(kernel: torch.nn.Module, states: np.ndarray, dt: float,
                 noise: np.ndarray) -> dict[str, torch.Tensor]:
    batch = states.shape[0]
    sigma = np.broadcast_to(_SIGMA, (batch, _SIGMA.size)).copy()
    return kernel(
        _as_tensor(states), dt, diag_std=_as_tensor(sigma), sample=True,
        noise=_as_tensor(noise),
    )


def _nonlinear_local_frozen_control() -> dict[str, Any]:
    """Check refinement of the kernel's locally frozen nonlinear drift."""
    decay = 0.5
    drive_amplitude = 0.9
    drive_slope = 1.3
    initial_value = 0.7
    horizon = 0.8
    kernel = SpectralStochasticKDA([decay])

    def drift_value(value: float) -> float:
        return -decay * value + drive_amplitude * np.tanh(
            drive_slope * value)

    def advance(value: float, dt: float) -> float:
        state = torch.tensor([[value]], dtype=torch.float64)
        drift = -decay * state + drive_amplitude * torch.tanh(
            drive_slope * state)
        result = kernel(
            state,
            dt,
            drift=drift,
            factor=torch.zeros((1, 1, 1), dtype=torch.float64),
            diag_std=torch.zeros((1, 1), dtype=torch.float64),
            sample=False,
        )
        return float(result["z_next"].item())

    reference_steps = 4096
    nonlinear_absolute_tolerance = 1e-2
    reference_dt = horizon / reference_steps
    reference = initial_value
    for _ in range(reference_steps):
        k1 = drift_value(reference)
        k2 = drift_value(reference + reference_dt * k1 / 2.0)
        k3 = drift_value(reference + reference_dt * k2 / 2.0)
        k4 = drift_value(reference + reference_dt * k3)
        reference += reference_dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    subdivisions = (1, 2, 4, 8, 16, 32)
    composed = {}
    errors = {}
    for count in subdivisions:
        state = initial_value
        step_dt = horizon / count
        for _ in range(count):
            state = advance(state, step_dt)
        composed[str(count)] = state
        errors[str(count)] = abs(state - reference)
    error_values = [errors[str(count)] for count in subdivisions]
    return {
        "passed": bool(
            all(
                next_error < current_error
                for current_error, next_error in zip(
                    error_values, error_values[1:])
            )
            and error_values[-1] <= nonlinear_absolute_tolerance
        ),
        "semantics": (
            "nonlinear drift is left-endpoint frozen per step; refinement "
            "converges to an independent RK4 ODE reference"),
        "decay": decay,
        "drive_amplitude": drive_amplitude,
        "drive_slope": drive_slope,
        "initial_state": initial_value,
        "horizon": horizon,
        "reference_integrator": "classical RK4",
        "reference_substeps": reference_steps,
        "reference_state": reference,
        "absolute_error_tolerance": nonlinear_absolute_tolerance,
        "subdivisions": list(subdivisions),
        "composed_states": composed,
        "absolute_mean_errors": errors,
    }


def _distribution_fourth_moment(values: np.ndarray) -> float:
    centered = values - float(values.mean())
    std = float(np.sqrt(np.mean(centered**2)))
    if std == 0.0:
        return float("inf")
    return float(np.mean((centered / std) ** 4))


def run_audit(seed: int, sample_count: int) -> dict[str, Any]:
    """Run the deterministic synthetic OU scale audit.

    ``seed`` controls NumPy's local generator only; every stochastic KDA call
    receives an explicit noise tensor.  ``sample_count`` is the number of
    independent trajectories in each Monte Carlo path.
    """
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    if not isinstance(sample_count, (int, np.integer)):
        raise TypeError("sample_count must be an integer")
    sample_count = int(sample_count)
    if sample_count < 32:
        raise ValueError("sample_count must be at least 32 for the moment audit")

    rng = np.random.default_rng(int(seed))
    initial = np.broadcast_to(_INITIAL_STATE, (sample_count, _INITIAL_STATE.size)).copy()
    coarse_noise = rng.standard_normal((sample_count, _DECAY.size))
    fine_noise_first = rng.standard_normal((sample_count, _DECAY.size))
    fine_noise_second = rng.standard_normal((sample_count, _DECAY.size))

    coarse_mean, coarse_cov = _analytic_ou(_DECAY, _SIGMA, _INITIAL_STATE, _H)
    half_mean, half_cov = _analytic_ou(_DECAY, _SIGMA, _INITIAL_STATE, _HALF_H)
    half_alpha = np.exp(-_DECAY * _HALF_H)
    half_transition = np.diag(half_alpha)
    # Explicit Markov composition of the two fine steps.  This is independent
    # of the direct coarse calculation above.
    composed_mean = half_transition @ half_mean
    composed_cov = half_transition @ half_cov @ half_transition.T + half_cov

    coarse_kernel = SpectralStochasticKDA(_DECAY)
    fine_kernel = SpectralStochasticKDA(_DECAY)
    coarse = _kernel_call(coarse_kernel, initial, _H, coarse_noise)
    fine_first = _kernel_call(fine_kernel, initial, _HALF_H, fine_noise_first)
    fine_first_states = fine_first["z_next"].detach().cpu().numpy()
    fine_second = _kernel_call(
        fine_kernel, fine_first_states, _HALF_H, fine_noise_second)

    coarse_samples = coarse["z_next"].detach().cpu().numpy()
    fine_samples = fine_second["z_next"].detach().cpu().numpy()
    coarse_empirical_mean = coarse_samples.mean(axis=0)
    fine_empirical_mean = fine_samples.mean(axis=0)
    coarse_empirical_cov = _covariance(coarse_samples)
    fine_empirical_cov = _covariance(fine_samples)

    # Verify both the kernel's reported moments and the two Monte Carlo paths.
    coarse_reported_mean = coarse["transition_mean"][0].detach().cpu().numpy()
    coarse_reported_cov = coarse["transition_covariance"][0].detach().cpu().numpy()
    mean_tolerance = max(0.08, 5.0 / np.sqrt(sample_count))
    covariance_tolerance = max(0.12, 8.0 / np.sqrt(sample_count))
    analytic_atol = 2e-12
    analytic_rtol = 2e-12

    direct_kernel_mean_error = _max_abs(coarse_reported_mean, coarse_mean)
    direct_kernel_covariance_error = _relative_error(coarse_reported_cov, coarse_cov)
    composed_analytic_mean_error = _max_abs(composed_mean, coarse_mean)
    composed_analytic_covariance_error = _relative_error(composed_cov, coarse_cov)
    monte_carlo_mean_error = _max_abs(coarse_empirical_mean, fine_empirical_mean)
    monte_carlo_covariance_error = _relative_error(
        coarse_empirical_cov, fine_empirical_cov)
    coarse_mean_mc_error = _max_abs(coarse_empirical_mean, coarse_mean)
    fine_mean_mc_error = _max_abs(fine_empirical_mean, composed_mean)
    coarse_cov_mc_error = _relative_error(coarse_empirical_cov, coarse_cov)
    fine_cov_mc_error = _relative_error(fine_empirical_cov, composed_cov)

    positive_passed = bool(
        direct_kernel_mean_error <= analytic_atol + analytic_rtol * np.max(np.abs(coarse_mean))
        and direct_kernel_covariance_error <= analytic_atol + analytic_rtol
        and composed_analytic_mean_error <= analytic_atol + analytic_rtol * np.max(np.abs(coarse_mean))
        and composed_analytic_covariance_error <= analytic_atol + analytic_rtol
        and monte_carlo_mean_error <= mean_tolerance
        and monte_carlo_covariance_error <= covariance_tolerance
        and coarse_mean_mc_error <= mean_tolerance
        and fine_mean_mc_error <= mean_tolerance
        and coarse_cov_mc_error <= covariance_tolerance
        and fine_cov_mc_error <= covariance_tolerance
    )

    # Negative control 1: Rademacher innovations have fourth standardized
    # moment 1 rather than the Gaussian value 3.  The statistic is evaluated
    # after the exact KDA coarse-step scaling, so it tests the innovation law.
    rademacher_noise = np.where(
        rng.integers(0, 2, size=(sample_count, _DECAY.size)) == 0, -1.0, 1.0)
    rademacher = _kernel_call(coarse_kernel, initial, _H, rademacher_noise)
    rademacher_samples = rademacher["z_next"].detach().cpu().numpy()
    rademacher_increment = rademacher_samples[:, 0] - coarse_mean[0]
    rademacher_fourth = _distribution_fourth_moment(rademacher_increment)
    gaussian_fourth = 3.0
    rademacher_deviation = abs(rademacher_fourth - gaussian_fourth)
    rademacher_tolerance = 0.5
    rademacher_detected = bool(rademacher_deviation >= rademacher_tolerance)

    # Negative control 2: use exactly the same noise vector in both fine
    # calls.  Correct composition has independent innovations and therefore a
    # different final covariance.
    reused_first = _kernel_call(fine_kernel, initial, _HALF_H, fine_noise_first)
    reused_first_states = reused_first["z_next"].detach().cpu().numpy()
    reused_second = _kernel_call(
        fine_kernel, reused_first_states, _HALF_H, fine_noise_first)
    reused_samples = reused_second["z_next"].detach().cpu().numpy()
    reused_cov = _covariance(reused_samples)
    reused_covariance_error = _relative_error(reused_cov, composed_cov)
    reused_trace_ratio = float(np.trace(reused_cov) / np.trace(composed_cov))
    reused_tolerance = 0.2
    reused_detected = bool(reused_covariance_error >= reused_tolerance)
    nonlinear_report = _nonlinear_local_frozen_control()

    negative_passed = bool(rademacher_detected and reused_detected)
    report: dict[str, Any] = {
        "audit": "synthetic_stochastic_kda_finite_step_scale",
        "passed": bool(
            positive_passed and nonlinear_report["passed"] and negative_passed),
        "seed": int(seed),
        "sample_count": sample_count,
        "semantics": {
            "kernel": "diagonal OU dX=-Lambda X dt+Sigma dW with exact finite-step moments",
            "coarse_path": "one independently sampled KDA call at dt=h",
            "fine_path": "two independently sampled KDA calls at dt=h/2; second noise is independent",
            "analytic_composition": "A_half @ Q_half @ A_half.T + Q_half; direct coarse Q is calculated separately",
            "monte_carlo_covariance": "population-normalized covariance of centered final states",
            "non_gaussian_control": "Rademacher innovations replacing Gaussian innovations; fourth standardized moment should be 1 instead of 3",
            "reused_noise_control": "the identical noise vector is supplied to both fine steps; correct composition uses independent vectors",
            "nonlinear_control": (
                "one coarse local-frozen nonlinear drift step and composed "
                "refinements are compared with an independent RK4 reference"),
        },
        "kernel": {
            "decay": _DECAY.tolist(),
            "sigma": _SIGMA.tolist(),
            "initial_state": _INITIAL_STATE.tolist(),
            "h": _H,
            "half_h": _HALF_H,
        },
        "tolerances": {
            "analytic_atol": analytic_atol,
            "analytic_rtol": analytic_rtol,
            "monte_carlo_mean_max_abs": mean_tolerance,
            "monte_carlo_covariance_relative": covariance_tolerance,
            "rademacher_fourth_moment_deviation": rademacher_tolerance,
            "reused_noise_covariance_relative": reused_tolerance,
            "nonlinear_refinement_absolute_error": (
                nonlinear_report["absolute_error_tolerance"]),
        },
        "analytic": {
            "direct_coarse_mean": coarse_mean.tolist(),
            "direct_coarse_covariance": coarse_cov.tolist(),
            "half_step_mean": half_mean.tolist(),
            "half_step_covariance": half_cov.tolist(),
            "composed_fine_mean": composed_mean.tolist(),
            "composed_fine_covariance": composed_cov.tolist(),
        },
        "positive_control": {
            "passed": positive_passed,
            "direct_kernel_mean_max_abs_error": direct_kernel_mean_error,
            "direct_kernel_covariance_relative_error": direct_kernel_covariance_error,
            "composed_vs_direct_mean_max_abs_error": composed_analytic_mean_error,
            "composed_vs_direct_covariance_relative_error": composed_analytic_covariance_error,
            "monte_carlo_direct_mean": coarse_empirical_mean.tolist(),
            "monte_carlo_fine_mean": fine_empirical_mean.tolist(),
            "monte_carlo_direct_covariance": coarse_empirical_cov.tolist(),
            "monte_carlo_fine_covariance": fine_empirical_cov.tolist(),
            "monte_carlo_direct_vs_fine_mean_max_abs_error": monte_carlo_mean_error,
            "monte_carlo_direct_vs_fine_covariance_relative_error": monte_carlo_covariance_error,
            "monte_carlo_direct_mean_vs_analytic_max_abs_error": coarse_mean_mc_error,
            "monte_carlo_fine_mean_vs_analytic_max_abs_error": fine_mean_mc_error,
            "monte_carlo_direct_covariance_vs_analytic_relative_error": coarse_cov_mc_error,
            "monte_carlo_fine_covariance_vs_analytic_relative_error": fine_cov_mc_error,
        },
        "nonlinear_local_frozen_control": nonlinear_report,
        "negative_controls": {
            "passed": negative_passed,
            "non_gaussian_rademacher": {
                "detected": rademacher_detected,
                "statistic": "fourth_standardized_moment",
                "observed": rademacher_fourth,
                "gaussian_reference": gaussian_fourth,
                "absolute_deviation": rademacher_deviation,
                "threshold": rademacher_tolerance,
            },
            "reused_noise": {
                "detected": reused_detected,
                "statistic": "final_covariance_relative_error_vs_independent_composition",
                "observed": reused_covariance_error,
                "trace_ratio_reused_to_correct": reused_trace_ratio,
                "threshold": reused_tolerance,
                "reused_covariance": reused_cov.tolist(),
            },
        },
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--sample-count", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=None,
                        help="also write the exact JSON report to PATH")
    args = parser.parse_args(argv)
    try:
        report = run_audit(args.seed, args.sample_count)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    text = json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised by CLI users
    raise SystemExit(main())

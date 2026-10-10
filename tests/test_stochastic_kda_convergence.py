"""State-dependent KDA convergence and full-latent covariance contracts."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from brain_moe_pinn import BrainMoEPINN


_KDA_MODULE = Path(__file__).resolve().parents[1] / "core" / "stochastic_kda.py"
_KDA_SPEC = importlib.util.spec_from_file_location(
    "spectral_stochastic_kda", _KDA_MODULE)
_KDA_MODULE_OBJECT = importlib.util.module_from_spec(_KDA_SPEC)
_KDA_SPEC.loader.exec_module(_KDA_MODULE_OBJECT)
SpectralStochasticKDA = _KDA_MODULE_OBJECT.SpectralStochasticKDA


def _simulate_state_dependent_kda(paths: int, reference_steps: int):
    decay = 0.7
    horizon = 1.0
    transform_scale = 0.3
    fine_dt = horizon / reference_steps
    levels = (8, 16, 32, 64)
    generator = torch.Generator(device="cpu").manual_seed(20260604)
    brownian = torch.randn(
        paths, reference_steps, generator=generator, dtype=torch.float64
    ) * math.sqrt(fine_dt)
    exact_brownian = brownian.sum(dim=1)
    exact_terminal = (
        exact_brownian
        + transform_scale * torch.sin(exact_brownian)
    )
    hermite_nodes, hermite_weights = np.polynomial.hermite.hermgauss(80)
    exact_normal = math.sqrt(2.0 * horizon) * hermite_nodes
    exact_nodes = exact_normal + transform_scale * np.sin(exact_normal)
    observables_np = {
        "mean": lambda value: value,
        "second_moment": np.square,
        "sin_mean": np.sin,
    }
    exact_expectations = {
        name: float(np.dot(
            hermite_weights / math.sqrt(math.pi), observable(exact_nodes)))
        for name, observable in observables_np.items()
    }
    layer = SpectralStochasticKDA([decay]).double()

    def simulate(steps: int) -> torch.Tensor:
        block = reference_steps // steps
        dt = horizon / steps
        centers = (torch.arange(block, dtype=torch.float64) + 0.5) * fine_dt
        weights = torch.exp(-decay * (dt - centers))
        discrete_variance = fine_dt * weights.square().sum()
        state = torch.zeros((paths, 1), dtype=torch.float64)
        for step_index in range(steps):
            increments = brownian[
                :, step_index * block:(step_index + 1) * block]
            weighted_increment = (increments * weights).sum(dim=1)
            standard_noise = weighted_increment / discrete_variance.sqrt()
            inverse = state.clone()
            for _ in range(8):
                inverse = inverse - (
                    inverse + transform_scale * torch.sin(inverse) - state
                ) / (1.0 + transform_scale * torch.cos(inverse))
            drift = -0.5 * transform_scale * torch.sin(inverse)
            diffusion = 1.0 + transform_scale * torch.cos(inverse)
            state = layer(
                state,
                dt,
                drift=drift,
                diag_std=diffusion,
                sample=True,
                noise=standard_noise[:, None],
            )["z_next"]
        return state[:, 0]

    trajectories = {steps: simulate(steps) for steps in levels}
    return trajectories, exact_terminal, levels, exact_expectations


def test_state_dependent_sde_kda_weak_and_strong_convergence():
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trajectories, reference, levels, exact_expectations = (
            _simulate_state_dependent_kda(paths=4096, reference_steps=512))
    finally:
        torch.set_num_threads(original_threads)

    observables = {
        "mean": lambda value: value,
        "second_moment": lambda value: value.square(),
        "sin_mean": torch.sin,
    }
    weak_report = {}
    strong_report = {}
    for steps in levels:
        coarse = trajectories[steps]
        weak_report[str(steps)] = {}
        for name, observable in observables.items():
            paired_difference = observable(coarse) - observable(reference)
            mean_difference = paired_difference.mean()
            mc_se = paired_difference.std(unbiased=True) / math.sqrt(len(coarse))
            weak_report[str(steps)][name] = {
                "mean_difference": float(mean_difference),
                "exact_reference_moment": exact_expectations[name],
                "paired_mc_se": float(mc_se),
                "paired_95pct_ci": [
                    float(mean_difference - 1.96 * mc_se),
                    float(mean_difference + 1.96 * mc_se),
                ],
            }

        squared_error = (coarse - reference).square()
        rms_error = squared_error.mean().sqrt()
        rms_se = (
            squared_error.std(unbiased=True)
            / (2 * math.sqrt(len(coarse)) * rms_error)
        )
        strong_report[str(steps)] = {
            "paired_rms_strong_error": float(rms_error),
            "paired_mc_se": float(rms_se),
            "paired_95pct_ci": [
                float((rms_error - 1.96 * rms_se).clamp_min(0)),
                float(rms_error + 1.96 * rms_se),
            ],
        }

    step_sizes = np.asarray([1.0 / steps for steps in levels])
    weak_fit_levels = levels[:4]
    weak_fit_metrics = [
        weak_report[str(steps)]["second_moment"]
        for steps in weak_fit_levels
    ]
    weak_biases = np.asarray([
        abs(metric["mean_difference"]) for metric in weak_fit_metrics
    ])
    weak_bias_mc_se = np.asarray([
        metric["paired_mc_se"] for metric in weak_fit_metrics
    ])
    weak_bias_ci_lower = np.maximum(
        weak_biases - 1.96 * weak_bias_mc_se, 0.0)
    weak_bias_ci_upper = weak_biases + 1.96 * weak_bias_mc_se
    weak_fit_ci_excludes_zero = bool(np.all(weak_bias_ci_lower > 0.0))
    weak_fit_cis_separated = bool(
        np.all(weak_bias_ci_lower[:-1] > weak_bias_ci_upper[1:]))
    assert weak_fit_ci_excludes_zero
    assert weak_fit_cis_separated

    strong_intervals = np.asarray([
        strong_report[str(steps)]["paired_95pct_ci"] for steps in levels
    ])
    strong_cis_separated = bool(
        np.all(strong_intervals[:-1, 0] > strong_intervals[1:, 1]))
    assert strong_cis_separated
    strong_errors = np.asarray([
        strong_report[str(steps)]["paired_rms_strong_error"]
        for steps in levels
    ])
    weak_order = float(np.polyfit(
        np.log(step_sizes[:len(weak_fit_levels)]),
        np.log(np.maximum(weak_biases, 1e-12)), 1)[0])
    strong_order = float(np.polyfit(
        np.log(step_sizes), np.log(strong_errors), 1)[0])
    report = {
        "sde": {
            "transform": "z=x+0.3*sin(x), x=W",
            "drift": "-0.15*sin(x(z))",
            "diffusion": "1+0.3*cos(x(z))",
            "horizon": 1.0,
        },
        "paths": 4096,
        "brownian_reference_steps": 512,
        "exact_weak_reference_moments": exact_expectations,
        "weak_paired_errors": weak_report,
        "strong_paired_errors": strong_report,
        "weak_order_fit_evidence": {
            "absolute_second_moment_bias_over_mc_se": {
                str(steps): float(bias / se)
                for steps, bias, se in zip(
                    weak_fit_levels, weak_biases, weak_bias_mc_se)
            },
            "absolute_bias_95pct_ci_by_steps": {
                str(steps): [float(lower), float(upper)]
                for steps, lower, upper in zip(
                    weak_fit_levels, weak_bias_ci_lower, weak_bias_ci_upper)
            },
            "fit_ci_excludes_zero": weak_fit_ci_excludes_zero,
            "successive_fit_cis_are_separated": weak_fit_cis_separated,
        },
        "strong_endpoint_error_refinement_cis_are_separated": (
            strong_cis_separated),
        "observed_orders": {
            "weak_second_moment": weak_order,
            "strong_rms": strong_order,
        },
    }
    if os.environ.get("KDA_CONVERGENCE_REPORT") == "1":
        print("KDA_CONVERGENCE_REPORT=" + json.dumps(report, sort_keys=True))

    assert strong_errors[-1] < strong_errors[0]
    assert 0.30 < strong_order < 0.80
    assert weak_biases[-1] < weak_biases[0]
    assert 0.45 < weak_order < 1.55
    assert all(
        np.isfinite(value)
        for split in weak_report.values()
        for metric in split.values()
        for value in (metric["mean_difference"], metric["paired_mc_se"])
    )


def test_state_dependent_diffusion_recovers_left_endpoint_covariance_rate():
    decay = 0.7
    dt = 0.37
    state = torch.tensor([[-0.7], [0.2], [1.1]], dtype=torch.float64)
    drift = -decay * state + 0.4 * torch.sin(state)
    diffusion = 0.5 + 0.2 * torch.tanh(state)
    layer = SpectralStochasticKDA([decay]).double()
    result = layer(state, dt, drift=drift, diag_std=diffusion)
    ou_kernel = -torch.expm1(torch.tensor(
        -2.0 * decay * dt, dtype=state.dtype)) / (2.0 * decay)
    recovered_rate = result["transition_covariance"][:, 0, 0] / ou_kernel

    assert torch.allclose(
        recovered_rate, diffusion[:, 0].square(), rtol=1e-13, atol=1e-14)


def test_spectral_kda_matches_projected_covariance_and_omits_complement_noise():
    """Check the sampled bridge covariance and its deterministic complement."""
    torch.manual_seed(20260605)
    sample_count = 1024
    decay = 0.7
    dt = 0.4
    model = BrainMoEPINN(
        latent_dim=8,
        use_neurostorm=False,
        use_kda_decoder=False,
        use_active_inference=False,
        use_species_conditioning=False,
        use_moe=False,
        generic_observation_only=True,
        perturbation_dim=1,
        transition_mode="sde",
        diffusion_rank=2,
        diffusion_floor=1e-6,
        diffusion_scale=1.0,
        spectral_transition_mode="stochastic_kda",
        spectral_dim=4,
        spectral_decay=decay,
    ).double().eval()

    with torch.no_grad():
        model.spectral_bridge.raw_basis.zero_()
        model.spectral_bridge.raw_basis[:4, :4].copy_(
            torch.eye(4, dtype=torch.float64))
        head = model.transition_diffusion
        head.factor_basis.zero_()
        head.factor_basis[0, 0] = 1.0 / math.sqrt(2.0)
        head.factor_basis[4, 0] = 1.0 / math.sqrt(2.0)
        head.factor_basis[1, 1] = 1.0 / math.sqrt(2.0)
        head.factor_basis[5, 1] = 1.0 / math.sqrt(2.0)
        head.rank_scale[-1].weight.zero_()
        head.rank_scale[-1].bias.fill_(math.log(math.expm1(1.0)))
        head.diag_std_raw.fill_(-100.0)

    state = torch.zeros(sample_count, 8, dtype=torch.float64)
    drift = torch.linspace(-0.4, 0.6, 8, dtype=torch.float64).expand_as(state)
    with torch.no_grad():
        advance = model._advance_latent(
            state, drift, dt, sample_transition=True)
        base_mean = state + dt * drift
        innovation = advance["z_next"] - advance["transition_mean"]
        basis = model.spectral_bridge.orthonormal_basis()
        complement = torch.eye(8, dtype=torch.float64) - (
            basis.transpose(0, 1) @ basis)
        spectral_innovation = innovation @ basis.transpose(0, 1)
        complement_innovation = innovation @ complement
        spectral_centered = (
            spectral_innovation - spectral_innovation.mean(dim=0))
        complement_centered = (
            complement_innovation - complement_innovation.mean(dim=0))
        empirical_spectral_covariance = (
            spectral_centered.transpose(0, 1) @ spectral_centered
            / (sample_count - 1)
        )
        empirical_cross = (
            spectral_centered.transpose(0, 1) @ complement_centered
            / (sample_count - 1)
        )

        factor, diagonal_std = model.transition_diffusion(state[:1])
        covariance_rate = (
            factor[0] @ factor[0].transpose(0, 1)
            + torch.diag(diagonal_std[0].square())
        )
        ou_kernel = (1.0 - math.exp(-2.0 * decay * dt)) / (2.0 * decay)
        full_sde_spectral_covariance = (
            ou_kernel * basis @ covariance_rate @ basis.transpose(0, 1)
        )
        reported_spectral_covariance = advance["spectral_covariance"][0]
        spectral_covariance_relative_error = (
            torch.linalg.norm(
                empirical_spectral_covariance - full_sde_spectral_covariance)
            / torch.linalg.norm(full_sde_spectral_covariance)
        )
        full_sde_cross = (
            ou_kernel * basis @ covariance_rate @ complement
        )
        full_sde_complement_covariance = (
            ou_kernel * complement @ covariance_rate @ complement
        )
        generated_complement_covariance = (
            complement_centered.transpose(0, 1) @ complement_centered
            / (sample_count - 1)
        )

    assert torch.linalg.norm(full_sde_cross) > 0.1
    assert torch.linalg.norm(full_sde_complement_covariance) > 0.1
    assert torch.allclose(
        reported_spectral_covariance,
        full_sde_spectral_covariance,
        rtol=1e-12,
        atol=1e-12,
    )
    assert spectral_covariance_relative_error < 0.15
    assert torch.linalg.norm(empirical_cross) < 1e-10
    assert torch.linalg.norm(generated_complement_covariance) < 1e-10
    assert torch.linalg.norm((advance["z_next"] - base_mean) @ complement) < 1e-10
    assert torch.linalg.norm(base_mean @ complement) > 0.1

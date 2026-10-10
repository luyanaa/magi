"""Tests for the finite-sample Gaussian VAR(1) channel null."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from scipy.linalg import solve_discrete_lyapunov
ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gfn = _load("finite_sample_gaussian", "diagnostics/finite_sample_gaussian.py")


def _training_data(channels=3, frames=80):
    rng = np.random.default_rng(41)
    calcium = rng.normal(size=(channels, frames))
    stimulus = np.linspace(-1.0, 1.0, frames)
    return calcium, stimulus


def test_fit_has_finite_shapes_and_parameter_only_semantics():
    calcium, stimulus = _training_data()
    spec = gfn.fit_gaussian_var1(calcium, stimulus)

    assert spec["mean"].shape == (3,)
    assert spec["transition_matrix"].shape == (3, 3)
    assert spec["stimulus_coefficient"].shape == (3,)
    assert spec["intercept"].shape == (3,)
    assert spec["innovation_covariance"].shape == (3, 3)
    assert spec["stationary_covariance"].shape == (3, 3)
    assert spec["fit_count"] == stimulus.size - 1
    assert spec["equation_semantics"]["null_scope"].startswith(
        "first-order Gaussian channel null"
    )
    # Training observations are intentionally not retained in the reusable spec.
    assert not any(np.shares_memory(value, calcium) for value in spec.values()
                   if isinstance(value, np.ndarray))


def test_fit_excludes_transitions_across_training_trial_boundaries():
    calcium, stimulus = _training_data(channels=2, frames=20)
    spec = gfn.fit_gaussian_var1(
        calcium, stimulus, trial_intervals=[(0, 8), (12, 20)])

    assert spec["fit_count"] == 14
    assert spec["fit_trial_count"] == 2
    with pytest.raises(ValueError, match="sorted valid"):
        gfn.fit_gaussian_var1(
            calcium, stimulus, trial_intervals=[(0, 12), (10, 20)])

def test_conditional_mean_matches_centered_and_raw_equations():
    calcium, stimulus = _training_data(channels=2, frames=30)
    spec = gfn.fit_gaussian_var1(calcium, stimulus, ridge=1e-4)
    previous = np.array([0.25, -0.75])
    current_stimulus = 0.6
    raw_mean = (
        spec["intercept"]
        + spec["transition_matrix"] @ previous
        + spec["stimulus_coefficient"] * current_stimulus
    )
    centered_mean = (
        spec["mean"]
        + spec["transition_matrix"] @ (previous - spec["mean"])
        + spec["stimulus_coefficient"]
        * (current_stimulus - spec["stimulus_mean"])
    )
    np.testing.assert_allclose(raw_mean, centered_mean)



def test_conditional_mean_resets_each_trial_and_follows_exact_control():
    calcium, stimulus = _training_data(channels=2, frames=30)
    spec = gfn.fit_gaussian_var1(calcium, stimulus)
    controls = np.linspace(-0.8, 0.9, 30)
    intervals = [(3, 17), (20, 30)]
    result = gfn.gaussian_var1_conditional_mean(spec, controls, intervals)

    np.testing.assert_array_equal(
        result[:, :3],
        np.broadcast_to(spec["mean"][:, None], result[:, :3].shape))
    np.testing.assert_array_equal(result[:, 3], spec["mean"])
    np.testing.assert_array_equal(result[:, 20], spec["mean"])
    for start, stop in intervals:
        for frame in range(start + 1, stop):
            expected = (
                spec["intercept"]
                + spec["transition_matrix"] @ result[:, frame - 1]
                + spec["stimulus_coefficient"] * controls[frame]
            )
            np.testing.assert_allclose(result[:, frame], expected)


def test_covariances_are_positive_and_transition_is_stable():
    calcium, stimulus = _training_data(channels=4, frames=60)
    spec = gfn.fit_gaussian_var1(calcium, stimulus, stability_radius=0.9)
    for key in ("innovation_covariance", "stationary_covariance"):
        eigenvalues = np.linalg.eigvalsh(spec[key])
        assert eigenvalues.min() > 0.0
    assert spec["post_stabilization_spectral_radius"] < 1.0
    assert spec["pre_stabilization_spectral_radius"] >= 0.0
    assert 0.0 < spec["stability_shrink_factor"] <= 1.0
    assert spec["innovation_eigenvalue_floor"] > 0.0
    assert spec["stationary_eigenvalue_floor"] > 0.0


def test_simulation_is_deterministic_for_an_explicit_seed():
    calcium, stimulus = _training_data(channels=2, frames=24)
    spec = gfn.fit_gaussian_var1(calcium, stimulus)
    intervals = [(0, 8), (8, 24)]
    first = gfn.simulate_gaussian_var1(spec, stimulus, intervals, seed=17)
    second = gfn.simulate_gaussian_var1(spec, stimulus, intervals, seed=17)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(
        first, gfn.simulate_gaussian_var1(spec, stimulus, intervals, seed=18)
    )


def test_trial_start_isolated_from_previous_trial():
    calcium, stimulus = _training_data(channels=2, frames=20)
    spec = gfn.fit_gaussian_var1(calcium, stimulus)
    intervals = [(0, 10), (10, 20)]
    changed = stimulus.copy()
    changed[:10] += 10_000.0
    original = gfn.simulate_gaussian_var1(spec, stimulus, intervals, seed=9)
    changed_result = gfn.simulate_gaussian_var1(spec, changed, intervals, seed=9)
    # Trial two consumes the same independent RNG draws and has no transition
    # from frame 9, so its entire path is unchanged by trial-one stimulus.
    np.testing.assert_array_equal(original[:, 10:], changed_result[:, 10:])
    assert not np.array_equal(original[:, :10], changed_result[:, :10])





def test_projected_var1_lag_covariance_matches_block_covariance_oracle():
    transition = np.asarray([[0.4, 0.12], [0.0, 0.25]])
    innovation = np.asarray([[0.7, 0.1], [0.1, 0.5]])
    stationary = solve_discrete_lyapunov(transition, innovation)
    spec = {
        "mean": np.zeros(2),
        "transition_matrix": transition,
        "stimulus_coefficient": np.zeros(2),
        "intercept": np.zeros(2),
        "innovation_covariance": innovation,
        "stationary_covariance": stationary,
    }
    width = 3
    projection = np.random.default_rng(62).normal(size=(width * 2, 2))
    actual = gfn.projected_var1_covariances(spec, projection, width, (0, 1))

    block_cross_covariance = np.zeros((width * 2, width * 2))
    for future_delay in range(width):
        for present_delay in range(width):
            offset = 1 + future_delay - present_delay
            power = np.linalg.matrix_power(transition, abs(offset))
            raw_covariance = (
                power @ stationary if offset >= 0 else stationary @ power.T)
            future_slice = slice(future_delay * 2, (future_delay + 1) * 2)
            present_slice = slice(present_delay * 2, (present_delay + 1) * 2)
            block_cross_covariance[future_slice, present_slice] = raw_covariance
    expected = projection.T @ block_cross_covariance @ projection

    np.testing.assert_allclose(actual[1], expected, rtol=1e-12, atol=1e-12)


def test_delay_projected_gaussian_covariances_match_long_independent_path():
    calcium, stimulus = _training_data(channels=3, frames=80)
    spec = gfn.fit_gaussian_var1(calcium, stimulus)
    width = 3
    projection = np.random.default_rng(6).standard_normal((width * 3, 2))
    analytic = gfn.projected_var1_covariances(spec, projection, width, (0, 1))
    length = 30_000
    raw = gfn.simulate_gaussian_var1(
        spec, np.full(length, spec["stimulus_mean"]), [(0, length)], seed=71
    )
    windows = np.lib.stride_tricks.sliding_window_view(raw.T, width, axis=0)
    projected = windows.transpose(0, 2, 1).reshape(len(windows), -1) @ projection
    centered = projected - projected.mean(axis=0)
    for lag in (0, 1):
        expected = (
            centered[lag:].T @ centered[: len(centered) - lag]
            / (len(centered) - lag)
        )
        relative = np.linalg.norm(expected - analytic[lag]) / np.linalg.norm(analytic[lag])
        tolerance = 0.04 if lag == 0 else 0.12
        assert relative < tolerance, (lag, relative, tolerance)


def test_overlapping_trials_are_rejected():
    calcium, stimulus = _training_data(channels=2, frames=12)
    spec = gfn.fit_gaussian_var1(calcium, stimulus)
    with pytest.raises(ValueError, match="non-overlapping"):
        gfn.simulate_gaussian_var1(spec, stimulus, [(0, 4), (3, 12)], seed=2)

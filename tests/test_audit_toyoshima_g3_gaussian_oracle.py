"""Focused tests for the synthetic delay-projected Gaussian oracle audit."""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "audit_toyoshima_g3_gaussian_oracle",
    ROOT / "tools/audit_toyoshima_g3_gaussian_oracle.py",
)
_oracle = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_oracle)


def test_exact_kernel_uses_cross_covariance_orientation_and_schur_covariance():
    spec = _oracle.make_raw_spec()
    projection = _oracle.make_delay_projection()
    kernel = _oracle.exact_projected_kernel(spec, projection, 5)
    expected_mean = kernel["gamma_h"] @ np.linalg.inv(kernel["gamma_0"])
    expected_covariance = kernel["gamma_0"] - expected_mean @ kernel["gamma_h"].T

    np.testing.assert_allclose(kernel["mean_matrix"], expected_mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(kernel["covariance"], expected_covariance, rtol=1e-12, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(kernel["covariance"])) > 0.0


def test_affine_estimator_keeps_intercept_when_residual_covariance_is_singular():
    rng = np.random.default_rng(904)
    x = rng.normal(size=(32, 2))
    matrix = np.asarray([[0.4, -0.2], [0.1, 0.7]])
    intercept = np.asarray([1.25, -0.8])
    y = x @ matrix.T + intercept

    fitted = _oracle.fit_affine_gaussian(x, y)

    np.testing.assert_allclose(fitted["mean_matrix"], matrix, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fitted["intercept"], intercept, rtol=1e-12, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(fitted["covariance"]) > 0.0)
    np.testing.assert_allclose(
        x @ fitted["mean_matrix"].T + fitted["intercept"], y, rtol=1e-12, atol=1e-12
    )



def test_restricted_m1_weights_horizons_equally_with_unequal_pair_counts():
    rng = np.random.default_rng(1102)
    rate = _oracle.DRIFT_RATE
    dt = _oracle.DT_SECONDS
    offset = np.asarray([0.7, -0.4])
    noise_factor = np.asarray([[1.0, 0.0], [0.25, 0.8]])
    pairs = {}
    raw_residuals = []
    alphas = []
    factors = []
    for steps, count in ((4, 32), (20, 128)):
        tau = steps * dt
        alpha = np.exp(-rate * tau)
        factor = (1.0 - np.exp(-2.0 * rate * tau)) / (2.0 * rate)
        x = rng.normal(size=(count, 2))
        noise = rng.normal(size=(count, 2)) @ noise_factor.T
        y = alpha * x + (1.0 - alpha) * offset + np.sqrt(factor) * noise
        pairs[steps] = (x, y)
        raw_residuals.append(y - alpha * x)
        alphas.append(alpha)
        factors.append(factor)

    expected_offset = sum(
        (1.0 - alpha) * residual.mean(axis=0)
        for alpha, residual in zip(alphas, raw_residuals)
    ) / sum((1.0 - alpha) ** 2 for alpha in alphas)
    expected_diffusions = [
        ((residual - (1.0 - alpha) * expected_offset).T
         @ (residual - (1.0 - alpha) * expected_offset))
        / (len(residual) * factor)
        for alpha, residual, factor in zip(alphas, raw_residuals, factors)
    ]
    expected_diffusion = np.mean(expected_diffusions, axis=0)

    fitted = _oracle.fit_restricted_m1(pairs)

    np.testing.assert_allclose(fitted["offset"], expected_offset, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        fitted["diffusion"], expected_diffusion, rtol=1e-12, atol=1e-12)
    assert fitted["horizon_weighting"] == "equal total training weight per horizon"

def test_audit_sweeps_known_projected_kernel_without_claiming_markov_closure():
    report = _oracle.run_audit(seed=904)

    assert report["synthetic_only"] is True
    assert report["real_data_inputs_read"] == []
    assert report["projection"]["non_markov_assertion"] is True
    assert report["projection"]["non_markov_residual_frobenius_norm"] > 1e-8
    assert [
        report["exact_kernels"][key]["horizon_seconds"]
        for key in ("4", "10", "20")
    ] == [2.0, 5.0, 10.0]
    assert len(report["training_sweep"]["aggregates"]) == 3
    assert report["training_sweep"]["training_replicates"] == 16
    assert report["training_sweep"]["training_trials_per_replicate"] == 4
    for replicate in report["training_sweep"]["replicates"]:
        counts = replicate["training_projected_pair_counts_by_horizon"]
        assert set(counts) == {"4", "10", "20"}
        assert counts["4"] > counts["10"] > counts["20"]
        assert replicate["training_trial_count"] == 4
        assert replicate["training_length_frames"] == (
            replicate["training_trial_count"] * replicate["training_frames_per_trial"])
    for item in report["training_sweep"]["aggregates"]:
        for horizon in ("4", "10", "20"):
            comparison = item["by_horizon"][horizon]
            assert "m0_finite_sample_gap_vs_oracle" in comparison
            assert "m1_restricted_excess_gap_over_m0" in comparison

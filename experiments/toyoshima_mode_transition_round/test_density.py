"""Behavioral oracles for conditional-density numerical boundaries."""

import json

import numpy as np
from scipy.special import ndtri

from density import ConditionalGMM, WeightedScaler, fit_prepared, prepare_joint



def _manual_model(output_covariance: np.ndarray, *, output_mean=(10.0, -3.0), output_scale=(2.0, 4.0)) -> ConditionalGMM:
    input_scaler = WeightedScaler(mean=np.array([0.0]), scale=np.array([1.0]))
    output_scaler = WeightedScaler(mean=np.asarray(output_mean, dtype=np.float64), scale=np.asarray(output_scale, dtype=np.float64))
    lower = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.6, 1.0, 0.0],
            [-0.3, 0.4, 0.8],
        ],
        dtype=np.float64,
    )
    covariance0 = lower @ lower.T
    covariance1 = np.array(output_covariance, dtype=np.float64)
    covariance = np.stack((covariance0, covariance1))
    means = np.array([[0.2, 0.5, -0.4], [-0.7, -0.2, 0.8]], dtype=np.float64)
    return ConditionalGMM(
        mixture_weights=np.array([0.3, 0.7], dtype=np.float64),
        joint_means=means,
        joint_covariances=covariance,
        input_scaler=input_scaler,
        output_scaler=output_scaler,
        eta=0.25,
        diagnostics={"status": "test_oracle"},
    )


def test_analytic_conditioning_uses_full_cross_covariance_and_raw_jacobian() -> None:
    model = _manual_model(np.diag([1.0, 1.0, 1.0]))
    x = np.array([[0.4]], dtype=np.float64)
    conditional = model.conditional(x)

    covariance = model.joint_covariances[0]
    expected_covariance_z = covariance[1:, 1:] - covariance[1:, :1] @ np.linalg.solve(covariance[:1, :1], covariance[:1, 1:])
    expected_mean_z = model.joint_means[0, 1:] + (x[0] - model.joint_means[0, :1]) @ np.linalg.solve(covariance[:1, :1], covariance[:1, 1:])
    np.testing.assert_allclose(conditional.covariances[0], expected_covariance_z * np.array([2.0, 4.0])[:, None] * np.array([2.0, 4.0])[None, :], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(conditional.means[0, 0], expected_mean_z * np.array([2.0, 4.0]) + np.array([10.0, -3.0]), rtol=1e-13, atol=1e-13)
    assert not np.isclose(conditional.covariances[0, 0, 1], 0.0)

    # Component 0's marginal density is evaluated in standardized Y and then
    # converted to raw Y with exactly one output-coordinate Jacobian.
    y = np.array([[11.2, 1.0]], dtype=np.float64)
    y_scaled = (y[0] - model.output_scaler.mean) / model.output_scaler.scale
    mean_z = expected_mean_z
    residual = y_scaled - mean_z
    logdet = 2.0 * np.log(np.diag(np.linalg.cholesky(expected_covariance_z))).sum()
    component0_logpdf_z = -0.5 * (2.0 * np.log(2.0 * np.pi) + logdet + residual @ np.linalg.solve(expected_covariance_z, residual))
    # Compute both component terms directly so the expected value is the full mixture.
    input_log_terms = []

    component_logs = []
    for component in range(2):
        sigma = model.joint_covariances[component]
        beta = np.linalg.solve(sigma[:1, :1], sigma[:1, 1:])
        mu = model.joint_means[component, 1:] + (x[0] - model.joint_means[component, :1]) @ beta
        cond = sigma[1:, 1:] - sigma[1:, :1] @ beta
        resid = y_scaled - mu
        sign, logdet_component = np.linalg.slogdet(cond)
        assert sign > 0.0
        logpdf_z = -0.5 * (2.0 * np.log(2.0 * np.pi) + logdet_component + resid @ np.linalg.solve(cond, resid))
        log_x = -0.5 * (np.log(2.0 * np.pi * sigma[0, 0]) + (x[0, 0] - model.joint_means[component, 0]) ** 2 / sigma[0, 0])
        component_logs.append(np.log(model.mixture_weights[component]) + log_x + logpdf_z)
        input_log_terms.append(np.log(model.mixture_weights[component]) + log_x)
    expected_raw = np.logaddexp(component_logs[0], component_logs[1]) - np.logaddexp(input_log_terms[0], input_log_terms[1]) - np.log(2.0) - np.log(4.0)
    assert np.isfinite(component0_logpdf_z)
    np.testing.assert_allclose(conditional.logpdf(y)[0], expected_raw, rtol=1e-12, atol=1e-12)


def test_zero_source_variance_keeps_coordinate_with_unit_scale() -> None:
    values = np.array([[5.0, 1.0], [5.0, 3.0]], dtype=np.float64)
    scaler = WeightedScaler.fit(values, np.array([0.25, 0.75]))
    np.testing.assert_array_equal(scaler.mean, np.array([5.0, 2.5]))
    np.testing.assert_array_equal(scaler.scale[:1], np.array([1.0]))
    assert scaler.scale[1] > 0.0
    np.testing.assert_array_equal(scaler.transform(values)[:, 0], np.zeros(2))


def test_equal_conditional_means_do_not_make_variance_scores_equal() -> None:
    input_scaler = WeightedScaler(mean=np.zeros(1), scale=np.ones(1))
    output_scaler = WeightedScaler(mean=np.zeros(2), scale=np.ones(2))
    means = np.zeros((2, 3), dtype=np.float64)
    narrow_covariances = np.stack((np.diag([1.0, 0.4, 0.4]), np.diag([1.0, 0.4, 0.4])))
    wide_covariances = np.stack((np.diag([1.0, 4.0, 4.0]), np.diag([1.0, 4.0, 4.0])))
    narrow = ConditionalGMM(
        mixture_weights=np.array([0.5, 0.5]),
        joint_means=means.copy(),
        joint_covariances=narrow_covariances,
        input_scaler=input_scaler,
        output_scaler=output_scaler,
        eta=0.25,
        diagnostics={"status": "test_oracle"},
    )
    wide = ConditionalGMM(
        mixture_weights=np.array([0.5, 0.5]),
        joint_means=means.copy(),
        joint_covariances=wide_covariances,
        input_scaler=input_scaler,
        output_scaler=output_scaler,
        eta=0.25,
        diagnostics={"status": "test_oracle"},
    )
    x = np.array([[0.0]], dtype=np.float64)
    target = np.array([[1.0, -0.5]], dtype=np.float64)
    narrow_distribution = narrow.conditional(x)
    wide_distribution = wide.conditional(x)
    np.testing.assert_allclose(narrow_distribution.mean, wide_distribution.mean, rtol=0.0, atol=0.0)
    narrow_mse = np.mean((target - narrow_distribution.mean) ** 2)
    wide_mse = np.mean((target - wide_distribution.mean) ** 2)
    assert narrow_mse == wide_mse
    assert not np.isclose(narrow_distribution.logpdf(target)[0], wide_distribution.logpdf(target)[0])


def test_logpdf_remains_finite_when_density_underflows_as_pdf() -> None:
    covariance = np.stack((np.eye(3), np.eye(3)))
    model = ConditionalGMM(
        mixture_weights=np.array([0.5, 0.5]),
        joint_means=np.zeros((2, 3)),
        joint_covariances=covariance,
        input_scaler=WeightedScaler(mean=np.zeros(1), scale=np.ones(1)),
        output_scaler=WeightedScaler(mean=np.zeros(2), scale=np.ones(2)),
        eta=1.0,
        diagnostics={"status": "test_oracle"},
    )
    log_density = model.conditional(np.array([[0.0]])).logpdf(np.array([[1000.0, -1000.0]]))[0]
    assert np.isfinite(log_density)
    assert np.exp(log_density) == 0.0

def test_underflowed_posterior_weight_can_still_dominate_y_log_density() -> None:
    covariance = np.stack((np.diag([1.0, 0.01, 0.01]), np.diag([1.0, 0.01, 0.01])))
    model = ConditionalGMM(
        mixture_weights=np.array([0.5, 0.5]),
        joint_means=np.array([[0.0, 0.0, 0.0], [100.0, 100.0, 0.0]]),
        joint_covariances=covariance,
        input_scaler=WeightedScaler(mean=np.zeros(1), scale=np.ones(1)),
        output_scaler=WeightedScaler(mean=np.zeros(2), scale=np.ones(2)),
        eta=0.25,
        diagnostics={"status": "test_oracle"},
    )
    x = np.array([[0.0]])
    y = np.array([[100.0, 0.0]])
    conditional = model.conditional(x)
    assert conditional.weights[0, 1] == 0.0

    log_x = np.array(
        [
            np.log(0.5) - 0.5 * np.log(2.0 * np.pi),
            np.log(0.5) - 0.5 * (np.log(2.0 * np.pi) + 100.0**2),
        ]
    )
    log_omega = log_x - np.logaddexp(log_x[0], log_x[1])
    log_y_at_component_means = -0.5 * (2.0 * np.log(2.0 * np.pi) + 2.0 * np.log(0.01))
    component_y_logs = np.array([log_y_at_component_means - 100.0**2 / (2.0 * 0.01), log_y_at_component_means])
    expected = np.logaddexp(log_omega[0] + component_y_logs[0], log_omega[1] + component_y_logs[1])
    observed = conditional.logpdf(y)[0]
    assert np.isfinite(observed)
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-10)

    # A finite negative joint NLL/2 is valid when the raw-coordinate density exceeds one.
    centered_conditional = model.conditional(np.array([[100.0]]))
    negative_nll = -centered_conditional.logpdf(y)[0] / 2.0
    assert np.isfinite(negative_nll)
    assert negative_nll < 0.0

def test_vectorized_interval_matches_standard_normal_quantile() -> None:
    model = ConditionalGMM(
        mixture_weights=np.array([0.4, 0.6]),
        joint_means=np.zeros((2, 3)),
        joint_covariances=np.stack((np.eye(3), np.eye(3))),
        input_scaler=WeightedScaler(mean=np.zeros(1), scale=np.ones(1)),
        output_scaler=WeightedScaler(mean=np.zeros(2), scale=np.ones(2)),
        eta=0.25,
        diagnostics={"status": "test_oracle"},
    )
    intervals = model.conditional(np.array([[0.0]])).marginal_interval(0.90)
    expected = np.array([-ndtri(0.95), ndtri(0.95)])
    np.testing.assert_allclose(intervals[0, 0], expected, rtol=0.0, atol=2e-14)
    np.testing.assert_allclose(intervals[0, 1], expected, rtol=0.0, atol=2e-14)


def test_fitted_model_json_roundtrip_preserves_forecast_consumers() -> None:
    rng = np.random.Generator(np.random.PCG64(712))
    mode = np.repeat([0.0, 1.0], 32)
    x1 = 3.0 * mode + rng.normal(0.0, 0.35, size=mode.size)
    x2 = -mode + rng.normal(0.0, 0.45, size=mode.size)
    X = np.column_stack((x1, x2))
    Y = np.column_stack((0.7 * x1 + mode + rng.normal(0.0, 0.4, size=mode.size), -0.2 * x1 + 1.5 * mode + rng.normal(0.0, 0.5, size=mode.size)))
    weights = np.full(mode.size, 1.0 / mode.size)
    y_scaler = WeightedScaler.fit(Y, weights)
    model = fit_prepared(prepare_joint(X, Y, weights, y_scaler=y_scaler), eta=0.25)
    serialized = json.loads(json.dumps(model.to_json_dict(), allow_nan=False))
    restored = ConditionalGMM.from_json_dict(serialized)

    forecast_x = np.array([[-0.2, 0.1], [3.2, -0.8]])
    forecast_y = np.array([[0.0, 0.2], [2.4, 1.1]])
    original = model.conditional(forecast_x)
    cached = restored.conditional(forecast_x)
    np.testing.assert_allclose(cached.logpdf(forecast_y), original.logpdf(forecast_y), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(cached.mean, original.mean, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(cached.marginal_interval(0.90), original.marginal_interval(0.90), rtol=0.0, atol=1e-14)

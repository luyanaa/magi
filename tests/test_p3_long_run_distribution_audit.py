import numpy as np

from tools.p3_synthetic_dynamics import HistoryModel
from tools.p3_long_run_distribution_audit import (
    _analytic_diagonal_psd,
    _cluster_jackknife_standard_error,
    _full_history_ck,
    _projected_ck,
    _lagged_metrics,
    _spectrum_metrics,
    _welch_diagonal_psd,
)


def _hidden_state_model():
    transition = np.array([[0.5, 0.3], [0.3, 0.5]])
    stationary = np.eye(2)
    innovation = stationary - transition @ transition.T
    model = HistoryModel(
        transition=transition,
        control=np.zeros((2, 2)),
        offset=np.zeros(2),
        innovation_covariance=innovation,
        projection=np.array([[1.0, 0.0]]),
    )
    return model, stationary


def test_analytic_spectrum_matches_scalar_ar1_closed_form():
    phi = 0.5
    innovation_variance = 0.75
    model = HistoryModel(
        transition=np.array([[phi]]),
        control=np.zeros((1, 1)),
        offset=np.zeros(1),
        innovation_covariance=np.array([[innovation_variance]]),
        projection=np.array([[1.0]]),
    )
    frequencies = np.array([0.0, 0.125, 0.5])

    spectrum = _analytic_diagonal_psd(model, np.array([[1.0]]), frequencies)[:, 0]
    expected = innovation_variance / (
        1.0 + phi**2 - 2.0 * phi * np.cos(2.0 * np.pi * frequencies)
    )

    assert np.allclose(spectrum, expected, rtol=1e-12, atol=1e-12)


def test_full_history_kernels_obey_chapman_kolmogorov():
    model, stationary = _hidden_state_model()

    result = _full_history_ck(
        model, stationary, np.zeros(2), np.random.default_rng(20261104),
        start=0, horizons=[1, 2, 4], contexts=8,
    )

    assert max(row["mean_l2_error_max_over_contexts"] for row in result.values()) < 1e-12
    assert max(row["covariance_frobenius_relative_error"] for row in result.values()) < 1e-12


def test_projected_kernels_fail_semigroup_after_hidden_state_loss():
    model, stationary = _hidden_state_model()

    result = _projected_ck(
        model, stationary, np.random.default_rng(20261105),
        start=0, horizons=[1, 2, 4], contexts=16,
    )

    assert result["1"]["covariance_frobenius_relative_error"] < 1e-12
    assert result["2"]["covariance_frobenius_relative_error"] > 1e-4
    assert result["4"]["mean_l2_error_mean_over_contexts"] > 0.0


def test_trajectory_jackknife_se_matches_mean_standard_error():
    clusters = np.array([[1.0], [5.0]])

    standard_error = _cluster_jackknife_standard_error(
        (clusters,), lambda mean: np.asarray(mean[0])
    )

    assert np.isclose(float(standard_error), 2.0)


def test_spectrum_uncertainty_jackknifes_trajectory_level_spectra():
    phi = 0.25
    model = HistoryModel(
        transition=np.array([[phi]]),
        control=np.zeros((1, 1)),
        offset=np.zeros(1),
        innovation_covariance=np.array([[1.0 - phi**2]]),
        projection=np.array([[1.0]]),
    )
    signal = np.random.default_rng(20261106).normal(size=(4, 32, 1))

    result = _spectrum_metrics(signal, model, np.array([[1.0]]), 16, 8)
    empirical, _ = _welch_diagonal_psd(signal, 16, 8)
    frequencies = np.fft.rfftfreq(16, d=1.0)
    analytic = _analytic_diagonal_psd(model, np.array([[1.0]]), frequencies)
    leave_one_out_means = np.stack([
        (empirical.sum(axis=0) - empirical[index]) / (empirical.shape[0] - 1)
        for index in range(empirical.shape[0])
    ])
    norms = np.linalg.norm(analytic, axis=0)
    leave_one_out_errors = (
        np.linalg.norm(leave_one_out_means - analytic, axis=1) / norms
    )
    expected = np.sqrt(
        (empirical.shape[0] - 1) / empirical.shape[0]
        * np.sum(
            (leave_one_out_errors - leave_one_out_errors.mean(axis=0)) ** 2,
            axis=0,
        )
    )

    assert np.allclose(
        result[
            "trajectory_cluster_jackknife_se_of_relative_l2_error_of_mean_spectrum_by_coordinate"
        ],
        expected,
    )


def test_acf_error_uncertainty_jackknifes_trajectory_clusters():
    model, stationary = _hidden_state_model()
    signal = np.random.default_rng(20261107).normal(size=(4, 64, 2))

    result = _lagged_metrics(signal, model, stationary, np.eye(2), [1])["1"]
    gamma_zero = np.einsum("nti,ntj->nij", signal, signal) / signal.shape[1]
    lag_products = np.einsum(
        "nti,ntj->nij", signal[:, 1:], signal[:, :-1]
    ) / (signal.shape[1] - 1)
    analytic_acf = np.diag(model.transition @ stationary) / np.diag(stationary)
    leave_one_out = []
    for index in range(signal.shape[0]):
        mean_lag = (lag_products.sum(axis=0) - lag_products[index]) / (
            signal.shape[0] - 1
        )
        mean_zero = (gamma_zero.sum(axis=0) - gamma_zero[index]) / (
            signal.shape[0] - 1
        )
        leave_one_out.append(
            np.mean(np.abs(np.diag(mean_lag) / np.diag(mean_zero) - analytic_acf))
        )
    leave_one_out = np.asarray(leave_one_out)
    expected = np.sqrt(
        (signal.shape[0] - 1) / signal.shape[0]
        * np.sum((leave_one_out - leave_one_out.mean()) ** 2)
    )

    assert np.isclose(
        result["trajectory_cluster_jackknife_se_of_mean_absolute_acf_error"],
        expected,
    )

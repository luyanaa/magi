import numpy as np

from tools import p2_covariance_closure as p2


def test_gaussian_moment_match_preserves_linear_quadratic_risk():
    rng = np.random.default_rng(20261012)
    z = rng.normal(size=(73, 14))
    shifted = z @ rng.normal(size=(14, 14)) + rng.normal(size=(73, 14))
    matrix = rng.normal(size=(14, 14))

    summary = p2._gaussian_moment_score(z, shifted, matrix)

    assert summary["absolute_identity_error"] < 1e-10
    assert np.isclose(
        summary["gaussian_expected_target_trace"],
        p2._trace_cov(shifted),
        rtol=1e-12,
        atol=1e-12,
    )


def test_global_scalar_covariance_change_preserves_normalized_defect():
    train = {
        "trace_covariance_residual": 0.5,
        "trace_covariance_shift_target": 2.0,
        "normalized_weighted_defect": 0.25,
    }
    calibration = {
        "trace_covariance_residual": 0.3,
        "trace_covariance_shift_target": 0.2,
        "normalized_weighted_defect": 1.5,
    }

    null = p2._scalar_scale_null(train, calibration)

    assert np.isclose(null["target_covariance_scale_factor"], 0.1)
    assert np.isclose(null["scaled_train_residual_trace"], 0.05)
    assert np.isclose(null["scaled_train_target_trace"], 0.2)
    assert np.isclose(null["scaled_train_normalized_defect"], 0.25)
    assert null["normalized_defect_scale_invariance_error"] < 1e-15
    assert not np.isclose(
        null["scaled_train_normalized_defect"],
        null["calibration_validation_normalized_defect"],
    )


def test_calibration_fit_and_validation_windows_are_source_disjoint():
    fit_origins = np.arange(0, 80)
    validation_origins = np.arange(380, 430)
    overlapping_origins = np.arange(378, 428)

    assert p2._support_disjoint(fit_origins, validation_origins, 300)
    assert not p2._support_disjoint(fit_origins, overlapping_origins, 300)

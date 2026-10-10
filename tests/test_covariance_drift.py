"""Tests for the pure covariance diagnostics helpers."""

import numpy as np
import pytest

from diagnostics.covariance_drift import (
    decompose_covariance_drift,
    empirical_lag_covariances,
    right_edge_trial_intervals,
)


def test_right_edge_intervals_allow_past_context_without_cross_trial_pairs():
    intervals = right_edge_trial_intervals(
        [(0, 121), (121, 243), (243, 364), (364, 485)],
        embed_width=300,
        occurrence_count=186,
    )

    assert intervals == [(0, 65), (65, 186)]
    series = np.arange(186, dtype=np.float64)[:, None]
    assert empirical_lag_covariances(series, intervals, [80])[80].shape == (1, 1)


def test_empirical_lag_covariance_has_future_by_present_orientation():
    series = np.asarray(
        [[0.0, 1.0], [1.0, 3.0], [4.0, 2.0], [2.0, 5.0]]
    )
    mean = series.mean(axis=0)
    future = series[1:] - mean
    present = series[:-1] - mean
    expected = future.T @ present / 3.0

    result = empirical_lag_covariances(series, [(0, 4)], [1])

    np.testing.assert_allclose(result[1], expected)
    assert not np.allclose(result[1], expected.T)


def test_empirical_lag_covariance_never_pairs_across_trial_edges():
    series = np.asarray([[0.0], [1.0], [2.0], [100.0], [101.0], [102.0]])
    mean = series.mean(axis=0)
    future = np.concatenate((series[1:3], series[4:6])) - mean
    present = np.concatenate((series[:2], series[3:5])) - mean
    expected = (future.T @ present) / 4.0

    result = empirical_lag_covariances(series, [(0, 3), (3, 6)], [0, 1])

    np.testing.assert_allclose(result[1], expected)
    # Lag zero still pools all frames, using one segment-wide mean.
    expected_zero = ((series - mean).T @ (series - mean)) / 6.0
    np.testing.assert_allclose(result[0], expected_zero)


def test_empirical_lag_covariance_rejects_unavailable_requested_lag():
    series = np.zeros((5, 2))
    with pytest.raises(ValueError, match="no valid within-trial pairs"):
        empirical_lag_covariances(series, [(0, 2), (2, 5)], [0, 3])


def test_empirical_lag_covariance_shape_and_input_errors():
    with pytest.raises(ValueError, match="shape"):
        empirical_lag_covariances(np.zeros(5), [(0, 5)], [0])
    with pytest.raises(ValueError, match="finite"):
        empirical_lag_covariances(
            np.asarray([[0.0], [np.nan]]), [(0, 2)], [0]
        )
    with pytest.raises(ValueError, match="half-open"):
        empirical_lag_covariances(np.zeros((4, 1)), [(0, 5)], [0])
    with pytest.raises(ValueError, match="non-negative"):
        empirical_lag_covariances(np.zeros((4, 1)), [(0, 4)], [-1])


def test_covariance_drift_identity_for_reinforcing_cross_term():
    train = np.zeros((2, 2))
    generated = np.diag([2.0, 0.0])
    test = np.diag([-1.0, 0.0])

    result = decompose_covariance_drift(generated, train, test)

    np.testing.assert_array_equal(result["U"], generated - train)
    np.testing.assert_array_equal(result["V"], train - test)
    assert result["U_norm_squared"] == pytest.approx(4.0)
    assert result["V_norm_squared"] == pytest.approx(1.0)
    assert result["cross_term"] == pytest.approx(4.0)
    assert result["total_norm_squared"] == pytest.approx(9.0)
    assert result["reconstruction_error"] == pytest.approx(0.0)
    assert result["reconstruction_relative_error"] == pytest.approx(0.0)
    assert result["cross_sign"] == "reinforcing"


def test_covariance_drift_identity_for_cancelling_cross_term():
    train = np.zeros((2, 2))
    generated = np.diag([2.0, 0.0])
    test = np.diag([1.0, 0.0])

    result = decompose_covariance_drift(generated, train, test)

    assert result["cross_term"] == pytest.approx(-4.0)
    assert result["total_norm_squared"] == pytest.approx(1.0)
    assert result["U_norm_squared"] + result["V_norm_squared"] + result[
        "cross_term"
    ] == pytest.approx(result["total_norm_squared"])
    assert result["cross_sign"] == "cancelling"


@pytest.mark.parametrize(
    "inputs",
    [
        (np.zeros((2, 2)), np.zeros((2, 3)), np.zeros((2, 2))),
        (np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3))),
        (np.zeros(2), np.zeros(2), np.zeros(2)),
        (np.asarray([[np.inf]]), np.zeros((1, 1)), np.zeros((1, 1))),
    ],
)
def test_covariance_drift_rejects_shape_and_finiteness_errors(inputs):
    with pytest.raises(ValueError):
        decompose_covariance_drift(*inputs)

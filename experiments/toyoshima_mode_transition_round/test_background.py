"""Behavioral oracles for the fixed 2D source background observer."""

import json

import numpy as np
import pytest

from background import BackgroundError, BackgroundNuisance, fit_background, prefix_background




def _rank_one_source() -> tuple[list[np.ndarray], np.ndarray]:
    records = [
        np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]]),
        np.array([[2.0, 5.0], [3.0, 5.0], [4.0, 5.0]]),
    ]
    return records, np.array([0.5, 0.5])


def test_zero_between_variance_is_a_valid_background_observer() -> None:
    source = [np.full((4, 2), [2.0, -1.0]), np.full((5, 2), [2.0, -1.0])]
    nuisance = fit_background(source, [0.5, 0.5])
    np.testing.assert_array_equal(nuisance.B, np.zeros((2, 2)))
    target = np.array([[90.0, -12.0], [-4.0, 22.0]])
    observed = prefix_background(nuisance, target, [1, 2])
    np.testing.assert_array_equal(observed, np.repeat(nuisance.mu[None, :], 2, axis=0))


def test_rank_null_covariance_uses_symmetric_pseudoinverse_without_jitter() -> None:
    records, weights = _rank_one_source()
    nuisance = fit_background(records, weights)
    assert np.linalg.matrix_rank(nuisance.B, tol=1e-12) == 1
    assert np.linalg.matrix_rank(nuisance.W, tol=1e-12) == 1
    target = np.array([[0.0, 99.0], [1.0, -99.0]])
    observed = prefix_background(nuisance, target, [2])
    assert observed.shape == (1, 2)
    # The null coordinate has no between-record variance and stays at source mu.
    np.testing.assert_allclose(observed[0, 1], nuisance.mu[1], rtol=0.0, atol=1e-14)
    n = 2
    C = nuisance.B + nuisance.W / n
    C_eigenvalues, C_eigenvectors = np.linalg.eigh(C)
    kept = C_eigenvalues > 3.0 * np.finfo(np.float64).eps * np.max(C_eigenvalues)
    inverse = (C_eigenvectors[:, kept] * (1.0 / C_eigenvalues[kept])) @ C_eigenvectors[:, kept].T
    expected = nuisance.mu + nuisance.B @ inverse @ (np.mean(target[:n], axis=0) - nuisance.mu)
    np.testing.assert_allclose(observed[0], expected, rtol=1e-13, atol=1e-13)


def test_future_suffix_changes_do_not_change_earlier_prefix_observations() -> None:
    records, weights = _rank_one_source()
    nuisance = fit_background(records, weights)
    target = np.array([[0.5, 5.0], [1.5, 5.0], [2.5, 5.0], [3.5, 5.0]])
    changed = target.copy()
    changed[2:] = np.array([[-500.0, 300.0], [900.0, -700.0]])
    original = prefix_background(nuisance, target, [1, 2])
    altered = prefix_background(nuisance, changed, [1, 2])
    np.testing.assert_array_equal(altered, original)

def test_unconsumed_nonfinite_suffix_is_not_evaluated() -> None:
    records, weights = _rank_one_source()
    nuisance = fit_background(records, weights)
    target = np.array([[0.5, 5.0], [np.nan, np.inf], [np.inf, np.nan]])
    with np.errstate(invalid="raise", over="raise"):
        observed = prefix_background(nuisance, target, [1])
    expected = prefix_background(nuisance, target[:1], [1])
    np.testing.assert_array_equal(observed, expected)


def test_nonfinite_consumed_state_reports_its_first_origin_row() -> None:
    records, weights = _rank_one_source()
    nuisance = fit_background(records, weights)
    target = np.array([[0.5, 5.0], [np.nan, 5.0]])
    with pytest.raises(BackgroundError) as error:
        prefix_background(nuisance, target, [1, 2])
    assert error.value.status == "g_background_failure"
    assert error.value.context == {"origin_index": 1, "prefix_count": 2, "state_index": 1}

def test_background_json_roundtrip_preserves_prefix_forecast() -> None:
    records, weights = _rank_one_source()
    nuisance = fit_background(records, weights)
    serialized = json.loads(json.dumps(nuisance.to_json_dict(), allow_nan=False))
    restored = BackgroundNuisance.from_json_dict(serialized)
    target = np.array([[0.2, 5.0], [1.2, 5.0], [2.2, 5.0]])
    np.testing.assert_array_equal(
        prefix_background(restored, target, [1, 2, 3]),
        prefix_background(nuisance, target, [1, 2, 3]),
    )

"""Permanent numerical regressions for the fixed weighted ridge correction.

The reference solution is an independent augmented least-squares problem, so the
tests do not compare the implementation with itself: they check the penalized
normal equations (unpenalized intercept, non-uniform weights, literal-constant
coordinates, real small variances, lambda not scaled by the row count).
"""

from __future__ import annotations

import sys
import unittest

sys.dont_write_bytecode = True

import numpy as np

from experiments.toyoshima_residual_cards.mean import model as ridge


def _standardize(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Independent reference implementing the frozen standardization rule.

    Only a literal constant column (all stored values identical) takes center
    ``x0`` and scale 1; every non-zero variance keeps its true standard
    deviation, however small.
    """
    weights = weights / weights.sum()
    constant = np.all(values == values[0:1, :], axis=0)
    mean = np.sum(values * weights[:, None], axis=0)
    mean = np.where(constant, values[0, :], mean)
    centered = values - mean
    variance = np.sum((centered * centered) * weights[:, None], axis=0)
    variance = np.where(constant, 0.0, variance)
    scale = np.where(constant, 1.0, np.sqrt(variance))
    return (values - mean) / scale


def _augmented_solution(design: np.ndarray, targets: np.ndarray,
                        weights: np.ndarray, lam: float,
                        penalized: np.ndarray) -> np.ndarray:
    """Independent reference: weighted rows plus explicit penalty rows."""
    weights = weights / weights.sum()
    rows = [np.sqrt(weights)[:, None] * design,
            np.sqrt(weights)[:, None] * targets]
    penalty_rows = []
    for column in range(design.shape[1]):
        if penalized[column]:
            pad = np.zeros((1, design.shape[1]), dtype=np.float64)
            pad[0, column] = np.sqrt(lam)
            penalty_rows.append(pad)
    if penalty_rows:
        rows[0] = np.vstack([rows[0], *penalty_rows])
        rows[1] = np.vstack([
            rows[1], np.zeros((len(penalty_rows), targets.shape[1]), dtype=np.float64),
        ])
    solution, *_ = np.linalg.lstsq(rows[0], rows[1], rcond=None)
    return solution


class PenalizedSolverTest(unittest.TestCase):
    def test_solver_matches_augmented_least_squares(self) -> None:
        rng = np.random.default_rng(7)
        n, p = 11, 3
        design = np.concatenate([np.ones((n, 1)), rng.normal(size=(n, p))], axis=1)
        targets = rng.normal(size=(n, 2)) * 2.0 + 0.4
        weights = rng.uniform(0.2, 3.0, size=n)
        lam = 0.1
        penalized = np.array([False, True, True, True])
        solved = ridge.solve_penalized_least_squares(
            design, targets, weights, lam, penalized)
        expected = _augmented_solution(design, targets, weights, lam, penalized)
        np.testing.assert_allclose(solved["coefficients"], expected,
                                   rtol=0.0, atol=1e-10)
        # The intercept is genuinely unpenalized: a fully penalized reference
        # would produce a materially different intercept.
        penalized_intercept = np.array([True, True, True, True])
        heavy = ridge.solve_penalized_least_squares(
            design, targets, weights, 1.0e3, penalized_intercept)
        reference_heavy = _augmented_solution(
            design, targets, weights, 1.0e3, penalized_intercept)
        np.testing.assert_allclose(heavy["coefficients"], reference_heavy,
                                   rtol=0.0, atol=1e-8)
        self.assertGreater(abs(float(solved["coefficients"][0, 0])
                               - float(heavy["coefficients"][0, 0])), 1e-3)


class RidgeModelTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        self.n = 23
        self.features = rng.normal(size=(self.n, 3))
        self.targets = rng.normal(size=(self.n, 2))
        self.weights = rng.uniform(0.5, 2.0, size=self.n)

    def test_fit_matches_independent_augmented_solution(self) -> None:
        fitted = ridge.fit_weighted_ridge(
            self.features, self.targets, self.weights, ridge.LAMBDA)
        x_z = _standardize(self.features, self.weights)
        u_z = _standardize(self.targets, self.weights)
        design = np.concatenate([np.ones((self.n, 1)), x_z], axis=1)
        penalized = np.array([False, True, True, True])
        expected = _augmented_solution(
            design, u_z, self.weights, ridge.LAMBDA, penalized)
        np.testing.assert_allclose(fitted.coefficients, expected,
                                   rtol=0.0, atol=1e-10)
        self.assertAlmostEqual(fitted.lam, ridge.LAMBDA)
        self.assertEqual(fitted.diagnostics["intercept_penalized"], False)
        # The reported objective is the independent one.
        weights = self.weights / self.weights.sum()
        residual = u_z - design @ expected
        objective = float(np.sum(weights * np.sum(residual * residual, axis=1))
                          + ridge.LAMBDA * float(np.sum(expected[1:] ** 2)))
        self.assertAlmostEqual(float(fitted.diagnostics["objective"]),
                               objective, places=10)

    def test_prediction_matches_independent_solution(self) -> None:
        fitted = ridge.fit_weighted_ridge(
            self.features, self.targets, self.weights, ridge.LAMBDA)
        x_z = _standardize(self.features, self.weights)
        u_z = _standardize(self.targets, self.weights)
        design = np.concatenate([np.ones((self.n, 1)), x_z], axis=1)
        coefficients = _augmented_solution(
            design, u_z, self.weights, ridge.LAMBDA,
            np.array([False, True, True, True]))
        u_mean = np.sum(self.targets * (self.weights / self.weights.sum())[:, None],
                        axis=0)
        centered_u = self.targets - u_mean
        u_variance = np.sum(
            (centered_u * centered_u) * (self.weights / self.weights.sum())[:, None],
            axis=0)
        u_scale = np.sqrt(u_variance)
        expected = ((coefficients[0] + x_z @ coefficients[1:]) * u_scale[None, :]
                    + u_mean[None, :])
        np.testing.assert_allclose(fitted.predict_raw(self.features), expected,
                                   rtol=0.0, atol=1e-10)

    def test_literal_constant_column_keeps_scale_one_and_no_correction(self) -> None:
        features = self.features.copy()
        features[:, 1] = 3.25
        targets = self.targets.copy()
        targets[:, 1] = 0.5
        fitted = ridge.fit_weighted_ridge(features, targets, self.weights)
        self.assertEqual(float(fitted.feature.mean[1]), 3.25)
        self.assertEqual(float(fitted.feature.scale[1]), 1.0)
        self.assertEqual(float(fitted.output.mean[1]), 0.5)
        self.assertEqual(float(fitted.output.scale[1]), 1.0)
        prediction = fitted.predict_raw(features)
        np.testing.assert_allclose(prediction[:, 1], 0.5, rtol=0.0, atol=1e-12)
        moved = features.copy()
        moved[:, 1] = -9.0
        np.testing.assert_allclose(fitted.predict_raw(moved), prediction,
                                   rtol=0.0, atol=1e-12)

    def test_small_nonzero_variance_keeps_its_true_scale(self) -> None:
        features = self.features.copy()
        pattern = np.linspace(-1.0, 1.0, self.n)
        features[:, 2] = 1.0e-10 * pattern
        fitted = ridge.fit_weighted_ridge(features, self.targets, self.weights)
        weights = self.weights / self.weights.sum()
        mean = float(np.sum(features[:, 2] * weights))
        variance = float(np.sum((features[:, 2] - mean) ** 2 * weights))
        self.assertGreater(variance, 0.0)
        self.assertLess(variance, 1.0e-18)
        self.assertAlmostEqual(float(fitted.feature.scale[2]), np.sqrt(variance),
                               places=20)
        standardized = (features[:, 2] - mean) / np.sqrt(variance)
        unit_variance = float(np.sum((standardized - np.sum(standardized * weights)) ** 2
                                     * weights))
        self.assertAlmostEqual(unit_variance, 1.0, delta=1.0e-9)
        self.assertNotEqual(float(fitted.feature.scale[2]), 1.0)

    def test_lambda_is_not_scaled_by_the_row_count(self) -> None:
        doubled = np.concatenate([self.features, self.features], axis=0)
        doubled_targets = np.concatenate([self.targets, self.targets], axis=0)
        doubled_weights = np.concatenate([self.weights, self.weights], axis=0)
        single = ridge.fit_weighted_ridge(
            self.features, self.targets, self.weights, ridge.LAMBDA)
        pair = ridge.fit_weighted_ridge(
            doubled, doubled_targets, doubled_weights, ridge.LAMBDA)
        np.testing.assert_allclose(pair.coefficients, single.coefficients,
                                   rtol=0.0, atol=1e-12)

    def test_nonuniform_weights_change_the_fit(self) -> None:
        uniform = np.ones_like(self.weights)
        weighted = ridge.fit_weighted_ridge(
            self.features, self.targets, self.weights)
        plain = ridge.fit_weighted_ridge(
            self.features, self.targets, uniform)
        self.assertFalse(np.allclose(weighted.coefficients, plain.coefficients))

    def test_invalid_inputs_raise_typed_errors(self) -> None:
        with self.assertRaises(ridge.RidgeError) as raised:
            ridge.fit_weighted_ridge(
                self.features, self.targets, -np.ones_like(self.weights))
        self.assertEqual(raised.exception.status, "invalid_weights")
        bad = self.features.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ridge.RidgeError) as raised:
            ridge.fit_weighted_ridge(bad, self.targets, self.weights)
        self.assertEqual(raised.exception.status, "nonfinite_input")


if __name__ == "__main__":
    unittest.main()

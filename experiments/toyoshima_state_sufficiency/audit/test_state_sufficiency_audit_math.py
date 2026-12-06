"""Synthetic tests for independent exact measurements and weighted OLS."""

import math
import unittest
from fractions import Fraction

import numpy as np

from experiments.toyoshima_state_sufficiency.audit.independent_math import (
    BlockReason,
    BlockStatus,
    WeightedOLSReason,
    WeightedOLSStatus,
    fit_weighted_ols,
    measure_three_cycle_block,
)


class ThreeCycleBlockMathTests(unittest.TestCase):
    def test_exact_measurement_signature_and_float64_psi(self):
        trace = np.array([0] * 4 + [1] * 4 + [0] * 4, dtype=np.float32)
        measured = measure_three_cycle_block(trace, ((0, 4), (4, 8), (8, 12)))

        self.assertEqual(measured.status, BlockStatus.SUPPORTED)
        self.assertIsNone(measured.reason)
        self.assertEqual(measured.cycle_means, (Fraction(0), Fraction(1), Fraction(0)))
        self.assertEqual(
            measured.cycle_centers,
            (Fraction(3, 2), Fraction(11, 2), Fraction(19, 2)),
        )
        self.assertEqual(measured.U_tilde, Fraction(-1, 2))
        self.assertEqual(measured.s2, Fraction(2, 9))
        self.assertEqual(measured.sign, -1)
        self.assertEqual(measured.signature, (-1, Fraction(9, 8)))
        self.assertIsInstance(measured.psi, np.float64)
        self.assertEqual(
            measured.psi,
            np.float64(float(Fraction(-1, 2)) / math.sqrt(float(Fraction(2, 9)))),
        )

    def test_affine_offset_trend_and_positive_scale_are_invariant(self):
        base = np.array(
            [-1, 1, -1, 1, 0, 2, 0, 2, -1, 1, -1, 1],
            dtype=np.float32,
        )
        frames = np.arange(base.size, dtype=np.float32)
        transformed = (
            np.float32(4.0)
            + np.float32(0.5) * frames
            + np.float32(2.0) * base
        ).astype(np.float32)
        bounds = ((0, 4), (4, 8), (8, 12))

        original_state = measure_three_cycle_block(base, bounds)
        transformed_state = measure_three_cycle_block(transformed, bounds)

        self.assertTrue(original_state.supported)
        self.assertTrue(transformed_state.supported)
        self.assertEqual(
            transformed_state.U_tilde,
            2 * original_state.U_tilde,
        )
        self.assertEqual(
            transformed_state.s2,
            4 * original_state.s2,
        )
        self.assertEqual(transformed_state.sign, original_state.sign)
        self.assertEqual(transformed_state.signature, original_state.signature)
        self.assertAlmostEqual(
            float(transformed_state.psi), float(original_state.psi), places=15
        )

    def test_zero_exact_scale_is_unsupported(self):
        frames = np.arange(12, dtype=np.float32)
        affine_trace = np.float32(2.0) + np.float32(3.0) * frames
        measured = measure_three_cycle_block(
            affine_trace, ((0, 4), (4, 8), (8, 12))
        )

        self.assertEqual(measured.status, BlockStatus.UNSUPPORTED)
        self.assertEqual(measured.reason, BlockReason.ZERO_SCALE)
        self.assertEqual(measured.s2, Fraction(0))
        self.assertEqual(measured.sign, 0)
        self.assertIsNone(measured.signature)
        self.assertIsNone(measured.psi)

    def test_float32_sample_is_converted_to_its_exact_binary_rational(self):
        stored = np.float32(0.1)
        trace = np.array([stored] * 4 + [0.25] * 4 + [stored] * 4, dtype=np.float32)
        measured = measure_three_cycle_block(trace, ((0, 4), (4, 8), (8, 12)))

        self.assertTrue(measured.supported)
        self.assertEqual(
            measured.cycle_means[0], Fraction.from_float(float(stored))
        )

    def test_incomplete_frame_support_is_explicitly_unsupported(self):
        trace = np.zeros(12, dtype=np.float32)
        measured = measure_three_cycle_block(
            trace, ((0, 4), (4, 8), (8, 13))
        )
        self.assertEqual(measured.status, BlockStatus.UNSUPPORTED)
        self.assertEqual(measured.reason, BlockReason.INCOMPLETE_BLOCK_SUPPORT)

    def test_nonfinite_block_frame_is_unsupported_without_subset_fallback(self):
        trace = np.zeros(12, dtype=np.float32)
        trace[5] = np.float32(np.nan)
        measured = measure_three_cycle_block(
            trace, ((0, 4), (4, 8), (8, 12))
        )

        self.assertEqual(measured.status, BlockStatus.UNSUPPORTED)
        self.assertEqual(measured.reason, BlockReason.NONFINITE_BLOCK_FRAME)
        self.assertIsNone(measured.cycle_means)
        self.assertIsNone(measured.U_tilde)
        self.assertIsNone(measured.s2)
        self.assertIsNone(measured.signature)
        self.assertIsNone(measured.psi)



class WeightedOLSMathTests(unittest.TestCase):
    def test_full_rank_weighted_fit_predictions_and_query_leverage(self):
        source_X = np.array(
            [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float32
        )
        source_y = np.array([1.0, 3.0, 5.0], dtype=np.float32)
        weights = np.array([1.0, 2.0, 1.0], dtype=np.float32)
        query_X = np.array([[1.0, 3.0], [1.0, 4.0]], dtype=np.float32)

        fit = fit_weighted_ols(source_X, source_y, weights, query_X)

        self.assertEqual(fit.status, WeightedOLSStatus.FULL_RANK)
        self.assertIsNone(fit.reason)
        self.assertEqual(fit.rank, 2)
        self.assertEqual(fit.nominal_df, 1)
        np.testing.assert_allclose(fit.column_scales, [2.0, math.sqrt(6.0)])
        np.testing.assert_allclose(fit.coefficients, [1.0, 2.0], atol=1e-14)
        np.testing.assert_allclose(fit.predictions, [7.0, 9.0], atol=1e-14)
        np.testing.assert_allclose(fit.leverage, [2.25, 4.75], atol=1e-14)

    def test_rank_deficient_fit_has_no_fallback_outputs(self):
        source_X = np.array(
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32
        )
        source_y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        weights = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        query_X = np.array([[1.0, 1.0]], dtype=np.float32)

        fit = fit_weighted_ols(source_X, source_y, weights, query_X)

        self.assertEqual(fit.status, WeightedOLSStatus.UNDEFINED)
        self.assertEqual(fit.reason, WeightedOLSReason.RANK_DEFICIENT)
        self.assertEqual(fit.rank, 1)
        self.assertEqual(fit.nominal_df, 2)
        self.assertIsNotNone(fit.tau)
        self.assertIsNone(fit.coefficients)
        self.assertIsNone(fit.predictions)
        self.assertIsNone(fit.leverage)

    def test_source_zero_norm_is_undefined_without_fallback_outputs(self):
        source_X = np.array(
            [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32
        )
        source_y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        weights = np.ones(3, dtype=np.float32)
        query_X = np.array([[1.0, 0.0]], dtype=np.float32)

        fit = fit_weighted_ols(source_X, source_y, weights, query_X)

        self.assertEqual(fit.status, WeightedOLSStatus.SOURCE_ZERO_NORM)
        self.assertEqual(fit.reason, WeightedOLSReason.SOURCE_ZERO_NORM)
        self.assertEqual(fit.rank, 1)
        self.assertEqual(fit.nominal_df, 2)
        self.assertGreater(fit.tau, 0.0)
        np.testing.assert_allclose(fit.singular_values, [1.0, 0.0])
        self.assertEqual(fit.column_scales[1], 0.0)
        self.assertIsNone(fit.coefficients)
        self.assertIsNone(fit.predictions)
        self.assertIsNone(fit.leverage)



if __name__ == "__main__":
    unittest.main()

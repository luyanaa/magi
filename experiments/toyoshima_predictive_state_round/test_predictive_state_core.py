"""Targeted tests for the predictive-state round primitives.

Only plausible consumer bugs and uncertain edges are covered: ridge penalty
coordinate, category treatment, zero-norm column, missing category, hierarchy
weights, and undefined-loss handling.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import numpy as np

from experiments.toyoshima_predictive_state_round import core


def _rows(features):
    return [{"sign_C": sign, "psi_C": psi_c, "psi_H": psi_h, "psi_F": psi_f} for sign, psi_c, psi_h, psi_f in features]


class RidgeTest(unittest.TestCase):
    def test_penalty_is_scaled_coordinate_and_raw_coeff_inverse(self):
        rows = _rows([(-1, -0.4, 0.2, 0.1), (-1, 0.3, -0.1, -0.2), (1, 0.8, 0.4, 0.3), (1, -0.2, 0.6, 0.5)])
        weights = [Fraction(1, 4)] * 4
        fit = core.fit_ridge("BH", rows, (-1, 1), weights, 0.1)
        self.assertEqual(fit.status, "ok")
        x = np.array([[1, 0, -0.4, 0.2], [1, 0, 0.3, -0.1], [0, 1, 0.8, 0.4], [0, 1, -0.2, 0.6]])
        y = np.array([0.1, -0.2, 0.3, 0.5])
        w = np.array([0.25] * 4)
        # Independent fixture-side scaling: category columns use 1, continuous
        # columns use their own source weighted L2 norm.
        column_norms = np.sqrt(np.sum(w[:, None] * x * x, axis=0))
        expected_scale = np.ones(x.shape[1])
        expected_scale[2:] = column_norms[2:]
        xs = x / expected_scale
        penalty = np.diag([0.0, 0.0, 1.0, 1.0])
        expected = np.linalg.solve(xs.T @ (w[:, None] * xs) + 0.1 * penalty, xs.T @ (w * y))
        np.testing.assert_allclose(np.array(fit.column_norms), column_norms, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(np.array(fit.scale), expected_scale, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(np.array(fit.beta_scaled), expected, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.array(fit.beta_raw), expected / expected_scale, rtol=1e-10, atol=1e-12)
        target_row = np.array([0.0, 1.0, 0.8, 0.4])
        expected_prediction = float(target_row @ (expected / expected_scale))
        predicted = core.predict_row(fit, 1, {"psi_C": 0.8, "psi_H": 0.4})
        self.assertAlmostEqual(predicted["prediction"], expected_prediction, places=12)

    def test_category_coefficients_unpenalized_and_limit_is_B0(self):
        rows = _rows([(-1, -0.4, 0.2, 0.1), (-1, 0.3, -0.1, -0.2), (1, 0.8, 0.4, 0.3), (1, -0.2, 0.6, 0.5), (1, 0.1, 0.1, 0.4)])
        weights = [Fraction(1, 5)] * 5
        limit = core.fit_ridge("B1", rows, (-1, 1), weights, 1e8)
        group_means = {
            -1: sum(row["psi_F"] for row in rows if row["sign_C"] == -1) / 2,
            1: sum(row["psi_F"] for row in rows if row["sign_C"] == 1) / 3,
        }
        self.assertAlmostEqual(limit.beta_raw[0], group_means[-1], places=5)
        self.assertAlmostEqual(limit.beta_raw[1], group_means[1], places=5)

    def test_zero_norm_continuous_column_gets_scale_one_and_zero_coefficient(self):
        rows = _rows([(-1, 0.0, 0.2, 0.1), (1, 0.0, -0.1, -0.2), (1, 0.0, 0.4, 0.3)])
        weights = [Fraction(1, 3)] * 3
        fit = core.fit_ridge("B1", rows, (-1, 1), weights, 0.01)
        self.assertEqual(fit.status, "ok")
        index = fit.column_names.index("psi_C")
        self.assertEqual(fit.scale[index], 1.0)
        self.assertEqual(fit.beta_scaled[index], 0.0)
        predicted = core.predict_row(fit, -1, {"psi_C": 5.0, "psi_H": 0.0})
        self.assertEqual(predicted["status"], "supported")
        self.assertEqual(predicted["contributions"]["psi_C"], 0.0)

    def test_unseen_category_is_unsupported_not_zero(self):
        rows = _rows([(-1, -0.4, 0.2, 0.1), (-1, 0.3, -0.1, -0.2)])
        fit = core.fit_ridge("B1", rows, (-1,), [Fraction(1, 2)] * 2, 0.01)
        predicted = core.predict_row(fit, 1, {"psi_C": 0.2, "psi_H": 0.0})
        self.assertEqual(predicted["status"], "unseen_source_category")
        self.assertIsNone(predicted["prediction"])


class CShapeTest(unittest.TestCase):
    BOUNDS = ((10, 30), (30, 50), (50, 70))

    @staticmethod
    def _series():
        t = np.arange(200, dtype=np.float64)
        return 0.3 * np.sin(2.0 * math.pi * t / 17.0) + 0.002 * t + 0.01 * np.cos(2.0 * math.pi * t / 7.0)

    @staticmethod
    def _s2_text(series):
        state = core.frozen_core.block_state(series, CShapeTest.BOUNDS)
        if state.status != "supported":
            raise AssertionError(state.status)
        return f"{state.s2.numerator}/{state.s2.denominator}"

    def test_local_affine_and_positive_scale_invariance(self):
        series = self._series()
        t = np.arange(200, dtype=np.float64)
        base = core.c_shape_state(series, self.BOUNDS, self._s2_text(series))
        transformed = 3.5 - 0.4 * t + 2.0 * series
        changed = core.c_shape_state(transformed, self.BOUNDS, self._s2_text(transformed))
        self.assertEqual(base["status"], "supported")
        self.assertEqual(changed["status"], "supported")
        self.assertAlmostEqual(base["z_cos"], changed["z_cos"], places=12)
        self.assertAlmostEqual(base["z_sin"], changed["z_sin"], places=12)

    def test_does_not_read_outside_c_bounds(self):
        series = self._series()
        base = core.c_shape_state(series, self.BOUNDS, self._s2_text(series))
        poisoned = series.copy()
        poisoned[: self.BOUNDS[0][0]] = np.nan
        poisoned[self.BOUNDS[-1][1] :] = np.nan
        changed = core.c_shape_state(poisoned, self.BOUNDS, self._s2_text(series))
        self.assertEqual(changed["status"], "supported")
        self.assertEqual(base["z_cos"], changed["z_cos"])
        self.assertEqual(base["z_sin"], changed["z_sin"])

    def test_undefined_rms_and_malformed_geometry_are_unsupported(self):
        series = self._series()
        zero = core.c_shape_state(series, self.BOUNDS, "0/1")
        self.assertEqual(zero["status"], "zero_or_invalid_s2")
        self.assertIsNone(zero["z_cos"])
        malformed = core.c_shape_state(series, ((10, 30), (30, 50)), self._s2_text(series))
        self.assertEqual(malformed["status"], "invalid_geometry")
        self.assertIsNone(malformed["z_sin"])


class Card3MathTest(unittest.TestCase):
    def test_distinct_block_record_equal_normalization_and_ddof0(self):
        from experiments.toyoshima_predictive_state_round import run

        raw_by_trace = {
            ("1", "ASEL"): [(0.2, 0.1, -0.3), (0.4, 0.5, -0.1), (0.6, 0.2, 0.3)],
            ("2", "ASEL"): [(0.1, -0.2, 0.4), (0.3, 0.0, 0.2), (0.5, 0.7, 0.0), (0.7, 0.4, -0.5)],
            ("3", "ASEL"): [(-0.4, 0.6, 0.2), (-0.2, 0.1, 0.5), (0.0, 0.3, -0.1)],
        }
        states = {
            trace: [{"j": j, "raw": list(raw), "status": "ready"} for j, raw in enumerate(values)]
            for trace, values in raw_by_trace.items()
        }
        pairs = {}
        for trace, trace_states in states.items():
            h1 = [
                {"input_index": j, "target_index": j + 1, "input_raw": trace_states[j]["raw"], "target_raw": trace_states[j + 1]["raw"]}
                for j in range(len(trace_states) - 1)
            ]
            h2 = [
                {"input_index": j, "target_index": j + 2, "input_raw": trace_states[j]["raw"], "target_raw": trace_states[j + 2]["raw"]}
                for j in range(len(trace_states) - 2)
            ]
            pairs[trace] = {1: h1, 2: h2}
        components = run._source_components({"1": ["1", "2"], "2": ["3"]}, pairs, states, "ASEL")

        expected_raw = (
            list(raw_by_trace[("1", "ASEL")])
            + list(raw_by_trace[("2", "ASEL")])
            + list(raw_by_trace[("3", "ASEL")])
        )
        expected_weights = np.array([1.0 / 12.0] * 3 + [1.0 / 16.0] * 4 + [1.0 / 6.0] * 3)
        moments = core.weighted_state_moments(components["norm_samples"], components["norm_weights"])
        self.assertEqual(moments["status"], "ok")
        expected_mean = np.sum(np.asarray(expected_raw) * expected_weights[:, None], axis=0) / expected_weights.sum()
        centered = np.asarray(expected_raw) - expected_mean
        expected_variance = np.sum(expected_weights[:, None] * centered * centered, axis=0) / expected_weights.sum()
        np.testing.assert_allclose(moments["mean"], expected_mean, rtol=0, atol=1e-15)
        np.testing.assert_allclose(moments["scale"], np.sqrt(expected_variance), rtol=0, atol=1e-15)

    def test_constant_nonzero_source_component_is_unsupported(self):
        moments = core.weighted_state_moments(
            [[0.1, 0.2, -0.3], [0.1, 0.2, -0.3], [0.1, 0.2, -0.3]],
            [0.2, 0.3, 0.5],
        )
        self.assertEqual(moments["status"], "zero_or_invalid_scale")
        self.assertIsNone(moments["scale"])

    def test_affine_fit_orientation_and_rollout_without_renormalization(self):
        variance = np.array([2.0, 3.0, 4.0])
        scale = np.sqrt(3.0 * variance)
        x = np.zeros((6, 3))
        for j in range(3):
            x[2 * j, j] = scale[j]
            x[2 * j + 1, j] = -scale[j]
        weights = np.full(6, 1.0 / 6.0)
        b0 = np.array([0.3, -0.2, 0.5])
        a0 = np.array([[0.5, -0.2, 0.1], [0.3, 0.4, -0.2], [-0.1, 0.2, 0.6]])
        lam = 0.5
        y = b0 + x @ a0.T
        fit = core.fit_affine_ridge(x, y, weights, lam)
        self.assertEqual(fit["status"], "ok")
        expected_a = a0 @ np.diag(variance / (variance + lam))
        np.testing.assert_allclose(np.asarray(fit["b"]), b0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(np.asarray(fit["A"]), expected_a, rtol=0, atol=1e-10)
        z = np.array([0.4, -0.3, 0.8])
        np.testing.assert_allclose(core.affine_predict(fit, z), b0 + expected_a @ z, rtol=0, atol=1e-10)
        expected_rollout = b0 + expected_a @ b0 + expected_a @ expected_a @ z
        np.testing.assert_allclose(core.affine_rollout(fit, z), expected_rollout, rtol=0, atol=1e-10)


class AggregationTest(unittest.TestCase):
    def test_source_hierarchy_sums_to_one_and_is_record_anchor_equal(self):
        rows = [
            core.SourceRow("record=1|anchor=0|neuron=ASEL", "1", "1", 0, Fraction(0)),
            core.SourceRow("record=1|anchor=1|neuron=ASEL", "1", "1", 1, Fraction(0)),
            core.SourceRow("record=2|anchor=0|neuron=ASEL", "1", "2", 0, Fraction(0)),
            core.SourceRow("record=3|anchor=0|neuron=ASEL", "2", "3", 0, Fraction(0)),
        ]
        weights = core._weights_for(rows, {"1": 2, "2": 1, "3": 1})
        self.assertEqual(sum(weights, Fraction(0)), Fraction(1))
        self.assertEqual(weights[0], weights[1])
        self.assertEqual(weights[0], Fraction(1, 2 * 2 * 2))
        self.assertEqual(weights[3], Fraction(1, 2))

    def test_missing_episode_is_undefined_not_zero(self):
        parts = [("a", Fraction(1, 2)), ("b", Fraction(1, 2))]
        result = core.weighted_loss(parts, {"a": 0.25, "b": None})
        self.assertEqual(result["status"], "undefined_episode")
        self.assertIsNone(result["loss"])

    def test_animal_summary_weights_an_equally(self):
        units = [
            {"animal": "1", "AN": 0, "value": 1.0},
            {"animal": "1", "AN": 0, "value": 3.0},
            {"animal": "1", "AN": 1, "value": 10.0},
            {"animal": "2", "AN": 0, "value": 2.0},
        ]
        values = core.unit_animal_summary([{"animal": row["animal"], "AN": row["AN"], "value": row["value"]} for row in units], "value")
        self.assertEqual(values["1"], 6.0)
        self.assertEqual(values["2"], 2.0)

    def test_lambda_tie_chooses_larger(self):
        keys = {repr(lam): 0.5 for lam in core.LAMBDA_GRID}
        keys[repr(1e-3)] = 0.4
        keys[repr(1e-2)] = 0.4
        selected, best = core.choose_lambda(keys)
        self.assertEqual(selected, 1e-2)
        self.assertEqual(best, 0.4)


if __name__ == "__main__":
    unittest.main()

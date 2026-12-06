"""Synthetic mathematical controls for the Card 2 background BLUP."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.toyoshima_operator_transport_round import background


class GainControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.b = np.asarray([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [1.0, 2.0, 3.0]])
        self.w = np.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 2.0]])
        self.nuisance = {
            "status": "ok",
            "mu": [0.3, -0.4, 0.8],
            "B": self.b.tolist(),
            "W": self.w.tolist(),
        }

    def test_full_rank_gain_and_prediction(self) -> None:
        gain = background.gain_matrix(self.b, self.w, 2)
        k = np.asarray(gain["K"])
        cn = self.b + self.w / 2.0
        self.assertTrue(np.allclose(k @ cn, self.b, atol=1e-12, rtol=0.0))
        prefix = np.asarray([[0.1, 0.2, 0.3], [0.4, -0.2, 0.5]])
        result = background.predict_g(self.nuisance, prefix)
        expected = np.asarray(self.nuisance["mu"]) + k @ (np.mean(prefix, axis=0) - np.asarray(self.nuisance["mu"]))
        self.assertEqual(result["status"], "ok")
        self.assertTrue(np.allclose(result["G"], expected, atol=1e-12, rtol=0.0))

    def test_zero_and_singular_boundaries_predict_prior_mean_in_null_space(self) -> None:
        zero_b = np.zeros((3, 3))
        zero_result = background.predict_g({**self.nuisance, "B": zero_b.tolist()}, [[0.1, 0.2, 0.3]])
        self.assertEqual(zero_result["G"], self.nuisance["mu"])
        both_zero = background.predict_g({"status": "ok", "mu": self.nuisance["mu"], "B": zero_b.tolist(), "W": zero_b.tolist()}, [[0.1, 0.2, 0.3]])
        self.assertEqual(both_zero["G"], self.nuisance["mu"])
        singular_b = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        singular = background.predict_g({"status": "ok", "mu": self.nuisance["mu"], "B": singular_b.tolist(), "W": zero_b.tolist()}, [[0.5, -0.5, 9.0]])
        self.assertEqual(singular["status"], "ok")
        self.assertAlmostEqual(float(singular["G"][2]), self.nuisance["mu"][2], places=14)

    def test_w_zero_uses_prefix_mean_in_b_support(self) -> None:
        zero_w = np.zeros((3, 3))
        gain = background.gain_matrix(self.b, zero_w, 3)
        k = np.asarray(gain["K"])
        self.assertTrue(np.allclose(k @ self.b, self.b, atol=1e-12, rtol=0.0))

    def test_noncommuting_product_order_hand_oracle(self) -> None:
        gain = background.gain_matrix(self.b, self.w, 2)
        k = np.asarray(gain["K"])
        expected = np.asarray([[26.0, 10.0, -4.0], [4.0, 28.0, 6.0], [-10.0, 16.0, 28.0]]) / 43.0
        self.assertTrue(np.allclose(k, expected, atol=1e-14, rtol=0.0))
        self.assertGreater(float(np.max(np.abs(k - k.T))), 1e-3)
        reverse = np.linalg.inv(self.b + self.w / 2.0) @ self.b
        self.assertFalse(np.allclose(reverse, expected, atol=1e-8, rtol=0.0))

    def test_true_second_moment_residual_orthogonality_full_and_singular(self) -> None:
        singular_b = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
        for b in (self.b, singular_b):
            gain = background.gain_matrix(b, self.w, 4)
            k = np.asarray(gain["K"])
            cn = b + self.w / 4.0
            residual_covariance = b - k @ cn
            self.assertTrue(np.allclose(residual_covariance, 0.0, atol=1e-12, rtol=0.0))

    def test_weighted_moment_oracle_with_unequal_lengths(self) -> None:
        records = [
            {"record_id": "A", "animal": "1", "weight": 0.5, "states_z": [[0.0] * 3, [1.0] * 3, [2.0] * 3]},
            {"record_id": "B", "animal": "2", "weight": 0.25, "states_z": [[10.0] * 3, [11.0] * 3, [12.0] * 3]},
            {"record_id": "C", "animal": "2", "weight": 0.25, "states_z": [[20.0] * 3, [21.0] * 3, [22.0] * 3, [23.0] * 3]},
        ]
        moments = background.background_moments(records)
        expected = {
            "mu": 69.0 / 8.0,
            "W": 7.0 / 6.0,
            "q": 5.0 / 16.0,
            "V": 4603.0 / 64.0,
            "B_raw": 13739.0 / 192.0,
        }
        for component in range(3):
            self.assertAlmostEqual(moments["mu"][component], expected["mu"], places=14)
            self.assertAlmostEqual(moments["W"][component][component], expected["W"], places=14)
            self.assertAlmostEqual(moments["V"][component][component], expected["V"], places=14)
            self.assertAlmostEqual(moments["B_raw"][component][component], expected["B_raw"], places=14)
        self.assertAlmostEqual(moments["q"], expected["q"], places=14)


if __name__ == "__main__":
    unittest.main()

"""Synthetic direction/validation tests for Card 2. No cohort data are loaded."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.toyoshima_predictive_state_round import core, run as old_run
from experiments.toyoshima_temporal_order_round import card1, card2


def _traces() -> dict[tuple[str, str], tuple[dict, ...]]:
    matrices = {
        "2": (np.array([[0.50, 0.10, 0.00], [0.00, 0.40, -0.10], [0.10, 0.00, 0.30]]), np.array([1.0, 0.5, -0.5])),
        "3": (np.array([[-0.20, 0.30, 0.00], [0.10, -0.10, 0.20], [0.00, 0.20, 0.10]]), np.array([2.0, -1.0, 0.5])),
        "4": (np.array([[0.80, 0.00, 0.10], [-0.20, 0.60, 0.00], [0.00, 0.10, 0.50]]), np.array([-1.0, 2.0, 0.0])),
    }
    traces: dict[tuple[str, str], tuple[dict, ...]] = {}
    for donor, (matrix, intercept) in matrices.items():
        record = f"{donor}0"
        value = np.array([0.3 * int(donor), -0.2 * int(donor), 0.1 * int(donor)])
        states = []
        for j in range(5):
            states.append({"raw": tuple(float(v) for v in value), "j": j})
            value = matrix @ value + intercept + np.array([0.02 * j, -0.01 * j, 0.03 * j])
        traces[(record, "ASEL")] = tuple(states)
    return traces


def _normalized(raw, moments):
    return old_run._normalize(raw, moments["mean"], moments["scale"])


class ForwardValidationDirection(unittest.TestCase):
    def test_lambda_selection_uses_forward_not_reverse_validation_risk(self) -> None:
        traces = _traces()
        donors = {"2": ("20",), "3": ("30",), "4": ("40",)}
        cv = card2.inner_cv_reverse(donors, "ASEL", traces)
        self.assertEqual(cv["status"], "selected")

        forward_risks: dict[str, dict[float, float]] = {}
        reverse_risks: dict[str, dict[float, float]] = {}
        for validation in donors:
            training = {donor: records for donor, records in donors.items() if donor != validation}
            population = card2.build_reverse_population(training, "ASEL", traces)
            moments = population["moments"]
            forward_rows = card1.forward_pairs(donors[validation], "ASEL", traces)
            reverse_rows = card2.build_reverse_population({validation: donors[validation]}, "ASEL", traces)["rows"]
            forward_risks[validation] = {}
            reverse_risks[validation] = {}
            for lam in card1.LAMBDA_GRID:
                fit = card2.fit_reverse(population, moments, lam)
                forward_total = 0.0
                for row in forward_rows:
                    prediction = core.affine_predict(fit, _normalized(row["input_raw"], moments))
                    forward_total += float(row["weight"]) * old_run._component_mse(prediction, _normalized(row["target_raw"], moments))
                reverse_total = 0.0
                for row in reverse_rows:
                    prediction = core.affine_predict(fit, _normalized(row["input_raw"], moments))
                    reverse_total += float(row["weight"]) * old_run._component_mse(prediction, _normalized(row["target_raw"], moments))
                forward_risks[validation][float(lam)] = forward_total
                reverse_risks[validation][float(lam)] = reverse_total
                self.assertAlmostEqual(cv["animal_losses"][validation][repr(float(lam))], forward_total, places=12)

        mean_forward = {
            float(lam): sum(forward_risks[validation][float(lam)] for validation in donors) / len(donors)
            for lam in card1.LAMBDA_GRID
        }
        expected = max(mean_forward, key=lambda lam: (-mean_forward[lam], lam))
        self.assertEqual(float(cv["selected_lambda"]), expected)
        largest_difference = max(
            abs(forward_risks[validation][float(lam)] - reverse_risks[validation][float(lam)])
            for validation in donors
            for lam in card1.LAMBDA_GRID
        )
        self.assertGreater(largest_difference, 1e-6)


if __name__ == "__main__":
    unittest.main()

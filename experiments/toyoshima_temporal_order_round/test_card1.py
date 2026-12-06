"""Synthetic mathematics tests for Card 1. No cohort data are loaded."""

from __future__ import annotations

import itertools
import unittest
from typing import Sequence

import numpy as np

from experiments.toyoshima_temporal_order_round import card1


def _state(value: tuple[float, float, float], j: int) -> dict:
    return {"raw": tuple(float(v) for v in value), "j": j}


def _traces() -> dict[tuple[str, str], tuple[dict, ...]]:
    return {
        ("10", "ASEL"): (_state((0.1, 0.2, 0.3), 0), _state((0.4, -0.1, 0.2), 1), _state((0.0, 0.5, -0.2), 2)),
        ("11", "ASEL"): (_state((1.0, 0.0, 0.1), 0), _state((0.9, 0.2, 0.3), 1), _state((0.7, 0.1, 0.4), 2), _state((0.5, 0.4, 0.0), 3)),
        ("12", "ASEL"): (_state((-0.2, 0.3, 0.6), 0), _state((-0.1, 0.1, 0.4), 1), _state((0.2, 0.0, 0.2), 2)),
        ("13", "ASEL"): (_state((2.0, 2.0, 2.0), 0), _state((2.1, 1.9, 2.2), 1), _state((1.8, 2.2, 1.9), 2)),
    }


class PopulationWeightsAndMoments(unittest.TestCase):
    def test_exhaustive_pair_weights_and_oracle_moments(self) -> None:
        traces = _traces()
        donors = {"2": ("10", "11"), "3": ("12",)}
        population = card1.build_population(donors, "ASEL", traces)
        self.assertEqual(population["status"], "ok")
        self.assertEqual(population["D"], 2)
        self.assertEqual(population["R"], {"2": 2, "3": 1})
        self.assertEqual(population["pair_row_count"], 3 * 2 + 4 * 3 + 3 * 2)
        self.assertAlmostEqual(population["pair_weight_sum"], 1.0, places=14)
        self.assertAlmostEqual(population["block_weight_sum"], 1.0, places=14)
        self.assertNotIn("13", {row["record_id"] for row in population["records"]})

        by_record = {}
        for row in population["rows"]:
            self.assertNotEqual(row["i"], row["k"])
            by_record.setdefault((row["donor"], row["record_id"]), []).append(row)
        for (donor, record_id), rows in by_record.items():
            length = len(traces[(record_id, "ASEL")])
            self.assertEqual(len(rows), length * (length - 1))
            self.assertAlmostEqual(sum(row["weight"] for row in rows), 1.0 / (2 * len(donors[donor])), places=14)

        samples = []
        weights = []
        for donor, records in donors.items():
            for record_id in records:
                values = traces[(record_id, "ASEL")]
                block_weight = 1.0 / (2 * len(records) * len(values))
                samples.extend(np.asarray(row["raw"], dtype=float) for row in values)
                weights.extend([block_weight] * len(values))
        matrix = np.asarray(samples)
        weight = np.asarray(weights)
        mean = np.sum(matrix * weight[:, None], axis=0) / weight.sum()
        variance = np.sum(weight[:, None] * (matrix - mean) ** 2, axis=0) / weight.sum()
        self.assertTrue(np.allclose(population["moments"]["mean"], mean, atol=1e-14))
        self.assertTrue(np.allclose(population["moments"]["scale"], np.sqrt(variance), atol=1e-14))

    def test_target_animal_is_not_a_donor(self) -> None:
        traces = _traces()
        context = card1.Context(
            protocol={},
            cache={},
            card3={},
            plan={},
            traces=traces,
            cohort_records={("1", 0): ("13",), ("2", 0): ("10", "11"), ("3", 0): ("12",)},
            old_folds={},
        )
        donors = card1.donor_records(context, {"animal": "1", "AN": 0, "neuron": "ASEL"})
        self.assertEqual(donors, {"2": ("10", "11"), "3": ("12",)})

    def test_forward_validation_weighted_risk_matches_record_equal_oracle(self) -> None:
        traces = _traces()
        rows = card1.forward_pairs(("10", "11"), "ASEL", traces)
        matrix_a = np.array([[0.2, -0.1, 0.0], [0.1, 0.3, -0.2], [0.0, 0.2, 0.4]])
        intercept = np.array([0.01, -0.02, 0.03])

        def mse(left: Sequence[float], right: Sequence[float]) -> float:
            difference = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
            return float(np.sum(difference**2) / 3.0)

        production_risk = sum(
            float(row["weight"])
            * mse(intercept + matrix_a @ np.asarray(row["input_raw"], dtype=float), row["target_raw"])
            for row in rows
        )
        oracle_records = []
        for record_id in ("10", "11"):
            states = traces[(record_id, "ASEL")]
            adjacent = [
                mse(intercept + matrix_a @ np.asarray(states[j]["raw"], dtype=float), states[j + 1]["raw"])
                for j in range(len(states) - 1)
            ]
            oracle_records.append(sum(adjacent) / len(adjacent))
        oracle_risk = sum(oracle_records) / len(oracle_records)
        self.assertAlmostEqual(production_risk, oracle_risk, places=12)
        self.assertAlmostEqual(sum(float(row["weight"]) for row in rows), 1.0, places=14)


class PermutationObjective(unittest.TestCase):
    def test_all_pairs_objective_equals_exhaustive_permutation_expectation(self) -> None:
        matrix_a = np.array([[0.5, -0.2, 0.1], [0.3, 0.4, -0.1], [-0.2, 0.1, 0.7]])
        intercept = np.array([0.05, -0.02, 0.01])

        def predictor(value: Sequence[float]) -> np.ndarray:
            return intercept + matrix_a @ np.asarray(value, dtype=float)

        def mse(left: np.ndarray, right: np.ndarray) -> float:
            return float(np.sum((left - right) ** 2) / 3.0)

        traces = _traces()
        donors = {"2": ("10", "11"), "3": ("12",)}
        population = card1.build_population(donors, "ASEL", traces)
        production_risk = sum(
            float(row["weight"]) * mse(predictor(row["input_raw"]), np.asarray(row["target_raw"], dtype=float))
            for row in population["rows"]
        )
        oracle_risk = 0.0
        donor_count = len(donors)
        for donor, donor_records in donors.items():
            record_weight = 1.0 / (donor_count * len(donor_records))
            for record_id in donor_records:
                states = [np.asarray(value["raw"], dtype=float) for value in traces[(record_id, "ASEL")]]
                permutation_means = []
                for permutation in itertools.permutations(range(len(states))):
                    adjacent = [mse(predictor(states[permutation[t]]), states[permutation[t + 1]]) for t in range(len(states) - 1)]
                    permutation_means.append(sum(adjacent) / len(adjacent))
                oracle_risk += record_weight * (sum(permutation_means) / len(permutation_means))
        self.assertAlmostEqual(production_risk, oracle_risk, places=12)
        self.assertEqual(len(population["rows"]), 3 * 2 + 4 * 3 + 3 * 2)


if __name__ == "__main__":
    unittest.main()

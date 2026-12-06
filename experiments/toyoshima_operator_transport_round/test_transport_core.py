"""Synthetic consumer regressions for the shared Card 1 row/weight primitives."""

from __future__ import annotations

import math
import unittest
from typing import Any

from experiments.toyoshima_operator_transport_round import card1
from experiments.toyoshima_operator_transport_round import transport_core as tc


def _state(record_id: str, neuron: str, animal: str, anesthesia: int, j: int, raw: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "neuron": neuron,
        "animal": animal,
        "AN": anesthesia,
        "j": j,
        "raw": raw,
        "status": "ready",
        "trace_id": f"record={record_id}|neuron={neuron}",
    }


def _trace(record_id: str, animal: str, anesthesia: int, raws: list[tuple[float, float, float]], neuron: str = "ASER") -> tuple[dict[str, Any], ...]:
    return tuple(_state(record_id, neuron, animal, anesthesia, j, raw) for j, raw in enumerate(raws))


def _context(traces: dict[tuple[str, str], tuple[dict[str, Any], ...]], cohort: dict[tuple[str, int], tuple[str, ...]], units: list[dict[str, Any]]) -> tc.Context:
    return tc.Context(
        protocol={},
        cache={},
        card3={"unit_rows": units},
        plan={"records": []},
        traces=traces,
        cohort_records=cohort,
        record_by_id={},
        unit_rows=tuple(units),
    )


class RowGeometryTests(unittest.TestCase):
    def test_l3_l4_l6_early_and_final_indices(self) -> None:
        cases = {
            3: (1, 2),
            4: (2, 3),
            6: (4, 5),
        }
        for length, (final_input, final_target) in cases.items():
            raws = [(float(j), float(10 + j), float(20 + j)) for j in range(length)]
            traces = {("r", "ASER"): _trace("r", "1", 0, raws)}
            early = tc.trace_row("r", "ASER", traces, "early")
            final = tc.trace_row("r", "ASER", traces, "final")
            self.assertEqual((early["input_index"], early["target_index"]), (0, 1))
            self.assertEqual((final["input_index"], final["target_index"]), (final_input, final_target))
            self.assertEqual(final["target_raw"], raws[-1])
            if length == 3:
                self.assertEqual(final["input_raw"], early["target_raw"])
                self.assertEqual(final["input_index"], early["target_index"])

    def test_source_rows_and_early_moment_weights(self) -> None:
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, [(1.0, 2.0, 3.0), (2.0, 3.0, 4.0), (9.0, 9.0, 9.0)]),
            ("102", "ASER"): _trace("102", "2", 0, [(3.0, 4.0, 5.0), (4.0, 5.0, 6.0), (8.0, 8.0, 8.0)]),
            ("103", "ASER"): _trace("103", "2", 0, [(5.0, 6.0, 7.0), (6.0, 7.0, 8.0), (7.0, 8.0, 9.0)]),
        }
        donors = {"1": ("101",), "2": ("102", "103")}
        rows = tc.source_rows(donors, "ASER", traces, "early")
        weights = {(row["donor"], row["record_id"]): row["weight"] for row in rows}
        self.assertAlmostEqual(weights[("1", "101")], 0.5, places=15)
        self.assertAlmostEqual(weights[("2", "102")], 0.25, places=15)
        self.assertAlmostEqual(weights[("2", "103")], 0.25, places=15)
        self.assertAlmostEqual(sum(row["weight"] for row in rows), 1.0, places=15)

        moments = tc.source_early_moments(donors, "ASER", traces)
        self.assertEqual(moments["status"], "ok")
        self.assertAlmostEqual(moments["state_weight_sum"], 1.0, places=15)
        samples = []
        sample_weights = []
        for donor, records in donors.items():
            record_weight = 1.0 / (len(donors) * len(records))
            for record in records:
                values = traces[(record, "ASER")]
                samples.extend([values[0]["raw"], values[1]["raw"]])
                sample_weights.extend([record_weight / 2.0, record_weight / 2.0])
        for component in range(3):
            mean = sum(weight * sample[component] for sample, weight in zip(samples, sample_weights))
            variance = sum(weight * (sample[component] - mean) ** 2 for sample, weight in zip(samples, sample_weights))
            self.assertAlmostEqual(moments["mean"][component], mean, places=13)
            self.assertAlmostEqual(moments["scale"][component], math.sqrt(variance), places=13)

    def test_donor_pool_excludes_every_record_of_target_animal(self) -> None:
        traces = {
            ("1", "ASER"): _trace("1", "1", 0, [(0.1, 0.2, 0.3), (0.2, 0.3, 0.4), (0.3, 0.4, 0.5)]),
            ("4", "ASER"): _trace("4", "1", 1, [(0.4, 0.5, 0.6), (0.5, 0.6, 0.7), (0.6, 0.7, 0.8)]),
            ("2", "ASER"): _trace("2", "2", 0, [(0.7, 0.8, 0.9), (0.8, 0.9, 1.0), (0.9, 1.0, 1.1)]),
            ("3", "ASER"): _trace("3", "3", 0, [(1.0, 1.1, 1.2), (1.1, 1.2, 1.3), (1.2, 1.3, 1.4)]),
        }
        cohort = {(animal, anesthesia): (record,) for animal, anesthesia, record in (("1", 0, "1"), ("1", 1, "4"), ("2", 0, "2"), ("3", 0, "3"))}
        unit = {"target_unit_id": "animal=1|AN=0|neuron=ASER", "animal": "1", "AN": 0, "neuron": "ASER", "status": "scored"}
        context = _context(traces, cohort, [unit])
        donors = tc.donor_records(context, unit)
        self.assertEqual(list(donors), ["2", "3"])

    def test_zero_variance_moments_fail_without_fallback(self) -> None:
        same = [(0.5, -0.2, 1.1), (0.5, -0.2, 1.1), (0.5, -0.2, 1.1)]
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, same),
            ("102", "ASER"): _trace("102", "2", 0, same),
            ("103", "ASER"): _trace("103", "3", 0, same),
        }
        donors = {"1": ("101",), "2": ("102",), "3": ("103",)}
        moments = tc.source_early_moments(donors, "ASER", traces)
        self.assertEqual(moments["status"], "zero_or_invalid_scale")
        cv = tc.inner_cv(donors, "ASER", traces, "early")
        self.assertEqual(cv["status"], "tuning_unsupported")
        self.assertTrue(all(value is None for value in cv["mean_loss"].values()))

    def test_constant_mean_uses_heldout_source_only(self) -> None:
        traces = {
            ("901", "ASER"): _trace("901", "9", 0, [(0.1, 0.1, 0.1), (9.0, 9.0, 9.0), (10.0, 10.0, 10.0)]),
            ("101", "ASER"): _trace("101", "1", 0, [(0.2, 0.3, 0.4), (0.4, 0.5, 0.6), (0.6, 0.7, 0.8)]),
            ("102", "ASER"): _trace("102", "2", 0, [(0.8, 0.9, 1.0), (1.0, 1.1, 1.2), (1.2, 1.3, 1.4)]),
        }
        donors = {"1": ("101",), "2": ("102",)}
        moments = tc.source_early_moments(donors, "ASER", traces)
        first = tc.source_constant_mean(donors, "ASER", traces, "early", moments)
        expected = math.sqrt(0.1)
        for value in first["mean"]:
            self.assertAlmostEqual(value, expected, places=14)
        traces[("901", "ASER")] = _trace("901", "9", 0, [(-99.0, 5.0, 7.0), (-98.0, 6.0, 8.0), (-97.0, 7.0, 9.0)])
        second = tc.source_constant_mean(donors, "ASER", traces, "early", moments)
        self.assertEqual(first["mean"], second["mean"])
        for value in second["mean"]:
            self.assertAlmostEqual(value, expected, places=14)


class PipelineFailureTests(unittest.TestCase):
    def test_nonfinite_validation_target_cell_is_none(self) -> None:
        valid = [(0.2, -0.1, 0.3), (0.4, 0.1, 0.5), (0.6, 0.3, 0.7)]
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, valid),
            ("102", "ASER"): _trace("102", "2", 0, valid),
            ("103", "ASER"): _trace("103", "3", 0, list(valid)),
        }
        traces[("103", "ASER")][-1]["raw"] = (float("nan"), 0.0, 0.0)
        donors = {"1": ("101",), "2": ("102",), "3": ("103",)}
        cv = tc.inner_cv(donors, "ASER", traces, "final")
        bad_cells = cv["animal_losses"]["3"]
        self.assertTrue(all(value is None for value in bad_cells.values()))
        self.assertFalse(any(isinstance(value, float) and math.isnan(value) for value in bad_cells.values()))
        self.assertEqual(cv["status"], "tuning_unsupported")
        self.assertTrue(all(value is None for value in cv["mean_loss"].values()))

    def test_run_unit_retains_unsupported_moments(self) -> None:
        same = [(0.5, -0.2, 1.1), (0.5, -0.2, 1.1), (0.5, -0.2, 1.1)]
        traces = {
            ("901", "ASER"): _trace("901", "9", 0, [(0.0, 0.1, 0.2), (0.1, 0.2, 0.3), (0.2, 0.3, 0.4)]),
            ("101", "ASER"): _trace("101", "1", 0, same),
            ("102", "ASER"): _trace("102", "2", 0, same),
        }
        cohort = {("9", 0): ("901",), ("1", 0): ("101",), ("2", 0): ("102",)}
        unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "animal": "9", "AN": 0, "neuron": "ASER", "status": "scored"}
        context = _context(traces, cohort, [unit])
        fold = card1.run_unit(unit, context)
        self.assertEqual(fold["status"], "unsupported_moments")
        self.assertEqual(fold["reason"], "early_moments_zero_or_invalid_scale")
        self.assertEqual(fold["target_rows"], [])


if __name__ == "__main__":
    unittest.main()

"""Synthetic consumer regressions for the Card 1 pipeline."""

from __future__ import annotations

import copy
import math
import unittest
from typing import Any

from experiments.toyoshima_operator_transport_round import card1
from experiments.toyoshima_operator_transport_round import transport_core as tc


def _state(record_id: str, animal: str, anesthesia: int, j: int, raw: tuple[float, float, float]) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "neuron": "ASER",
        "animal": animal,
        "AN": anesthesia,
        "j": j,
        "raw": raw,
        "status": "ready",
        "trace_id": f"record={record_id}|neuron=ASER",
    }


def _raws(seed: float, length: int = 6) -> list[tuple[float, float, float]]:
    return [
        (
            0.2 + seed * 0.11 + j * 0.07,
            -0.3 + seed * 0.07 - j * 0.09,
            0.4 - seed * 0.05 + j * 0.04,
        )
        for j in range(length)
    ]


def _trace(record_id: str, animal: str, anesthesia: int, seed: float, length: int = 6) -> tuple[dict[str, Any], ...]:
    return tuple(_state(record_id, animal, anesthesia, j, raw) for j, raw in enumerate(_raws(seed, length)))


def _context(traces: dict[tuple[str, str], tuple[dict[str, Any], ...]], target_length: int = 6) -> tuple[tc.Context, dict[str, Any]]:
    target_raw = _raws(4.0, target_length)
    if ("901", "ASER") not in traces:
        traces[("901", "ASER")] = tuple(_state("901", "9", 0, j, raw) for j, raw in enumerate(target_raw))
    cohort = {
        ("9", 0): ("901",),
        ("1", 0): ("101",),
        ("2", 0): ("102",),
        ("3", 0): ("103",),
    }
    unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "animal": "9", "AN": 0, "neuron": "ASER", "status": "scored"}
    context = tc.Context(
        protocol={},
        cache={},
        card3={"unit_rows": [unit]},
        plan={"records": []},
        traces=traces,
        cohort_records=cohort,
        record_by_id={},
        unit_rows=(unit,),
    )
    return context, unit


class PerturbationTests(unittest.TestCase):
    def test_source_late_perturbation_preserves_early_model_only(self) -> None:
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, 1.0),
            ("102", "ASER"): _trace("102", "2", 0, 2.0),
            ("103", "ASER"): _trace("103", "3", 0, 3.0),
        }
        context, unit = _context(traces)
        baseline = card1.run_unit(unit, context)
        self.assertEqual(baseline["status"], "scored")
        perturbed_traces = copy.deepcopy(traces)
        for key, values in perturbed_traces.items():
            if key[0] == "901":
                continue
            for state in values:
                if int(state["j"]) >= 2:
                    raw = state["raw"]
                    state["raw"] = (raw[0] + 0.13, raw[1] - 0.21, raw[2] + 0.17)
        perturbed_context, perturbed_unit = _context(perturbed_traces)
        perturbed = card1.run_unit(perturbed_unit, perturbed_context)
        self.assertEqual(perturbed["status"], "scored")

        before_moments = baseline["source"]["moments"]
        after_moments = perturbed["source"]["moments"]
        self.assertEqual(before_moments["mean"], after_moments["mean"])
        self.assertEqual(before_moments["scale"], after_moments["scale"])
        self.assertEqual(baseline["source"]["cv_early"], perturbed["source"]["cv_early"])
        self.assertEqual(baseline["source"]["outer_fit_early"], perturbed["source"]["outer_fit_early"])
        self.assertEqual(baseline["source"]["early_rows"], perturbed["source"]["early_rows"])
        for left, right in zip(baseline["target_rows"], perturbed["target_rows"]):
            self.assertEqual(left["target_z"], right["target_z"])
            if left["phase"] == "early":
                self.assertEqual(left["predictions"], right["predictions"])
                self.assertEqual(left["losses"], right["losses"])
            else:
                for field in ("TE_final", "P_final", "ME_final"):
                    self.assertEqual(left["predictions"][field], right["predictions"][field])
                    self.assertEqual(left["losses"][field], right["losses"][field])

        self.assertNotEqual(baseline["source"]["outer_fit_final"], perturbed["source"]["outer_fit_final"])
        self.assertNotEqual(
            baseline["source"]["constant_means"]["ML"]["mean"],
            perturbed["source"]["constant_means"]["ML"]["mean"],
        )

    def test_target_states_do_not_enter_source_fit(self) -> None:
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, 1.0),
            ("102", "ASER"): _trace("102", "2", 0, 2.0),
            ("103", "ASER"): _trace("103", "3", 0, 3.0),
        }
        context, unit = _context(traces)
        baseline = card1.run_unit(unit, context)
        changed = copy.deepcopy(traces)
        changed[("901", "ASER")] = tuple(
            _state("901", "9", 0, j, (raw[0] + 5.0, raw[1] - 4.0, raw[2] + 3.0))
            for j, raw in enumerate(_raws(4.0))
        )
        changed_context, changed_unit = _context(changed)
        after = card1.run_unit(changed_unit, changed_context)
        self.assertEqual(baseline["source"]["moments"], after["source"]["moments"])
        self.assertEqual(baseline["source"]["outer_fit_early"], after["source"]["outer_fit_early"])
        self.assertEqual(baseline["source"]["cv_early"], after["source"]["cv_early"])
        self.assertNotEqual(baseline["target_rows"][0]["target_z"], after["target_rows"][0]["target_z"])


class GeometryAndBoundaryTests(unittest.TestCase):
    def test_l3_target_final_input_is_early_target(self) -> None:
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, 1.0),
            ("102", "ASER"): _trace("102", "2", 0, 2.0),
            ("103", "ASER"): _trace("103", "3", 0, 3.0),
        }
        context, unit = _context(traces, target_length=3)
        fold = card1.run_unit(unit, context)
        self.assertEqual(fold["status"], "scored")
        early, final = fold["target_rows"]
        self.assertEqual(early["target_z"], final["input_z"])
        self.assertEqual((final["input_index"], final["target_index"]), (1, 2))

    def test_constant_heldout_target_is_scorable_with_zero_persistence(self) -> None:
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, 1.0),
            ("102", "ASER"): _trace("102", "2", 0, 2.0),
            ("103", "ASER"): _trace("103", "3", 0, 3.0),
        }
        context, unit = _context(traces)
        constant = (0.25, -0.75, 1.25)
        traces[("901", "ASER")] = tuple(_state("901", "9", 0, j, constant) for j in range(6))
        fold = card1.run_unit(unit, context)
        self.assertEqual(fold["status"], "scored")
        self.assertEqual(fold["unit_values"]["P_early"], 0.0)
        self.assertEqual(fold["unit_values"]["P_final"], 0.0)
        self.assertEqual([row["target_raw"] for row in fold["target_rows"]], [constant, constant])
        for row in fold["target_rows"]:
            for value in row["losses"].values():
                self.assertTrue(math.isfinite(value))

    def test_nonfinite_target_is_retained_unsupported(self) -> None:
        traces = {
            ("101", "ASER"): _trace("101", "1", 0, 1.0),
            ("102", "ASER"): _trace("102", "2", 0, 2.0),
            ("103", "ASER"): _trace("103", "3", 0, 3.0),
        }
        context, unit = _context(traces)
        traces[("901", "ASER")][-1]["raw"] = (float("nan"), 0.0, 0.0)
        fold = card1.run_unit(unit, context)
        self.assertEqual(fold["status"], "unsupported_target_scoring")
        self.assertIn("nonfinite", fold["reason"])
        self.assertEqual(fold["target_rows"], [])

    def test_single_donor_tuning_boundary(self) -> None:
        traces = {("101", "ASER"): _trace("101", "1", 0, 1.0)}
        donors = {"1": ("101",)}
        cv = tc.inner_cv(donors, "ASER", traces, "early")
        self.assertEqual(cv["status"], "tuning_unsupported")
        self.assertEqual(cv["reason"], "fewer_than_two_validation_animals")
        self.assertTrue(all(value is None for value in cv["mean_loss"].values()))


if __name__ == "__main__":
    unittest.main()

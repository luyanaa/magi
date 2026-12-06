"""Synthetic structural controls for Card 2 cross-fit and target replay."""

from __future__ import annotations

import copy
import unittest
from typing import Any

import numpy as np

from experiments.toyoshima_operator_transport_round import card2
from experiments.toyoshima_operator_transport_round import transport_core as tc


def _state(record_id: str, animal: str, j: int, raw: tuple[float, float, float], neuron: str = "ASER") -> dict[str, Any]:
    return {
        "record_id": record_id,
        "neuron": neuron,
        "animal": animal,
        "AN": 0,
        "j": j,
        "raw": raw,
        "status": "ready",
        "trace_id": f"record={record_id}|neuron={neuron}",
    }


def _trace(record_id: str, animal: str, length: int, seed: float, constant: tuple[float, float, float] | None = None) -> tuple[dict[str, Any], ...]:
    if constant is not None:
        return tuple(_state(record_id, animal, j, constant) for j in range(length))
    return tuple(
        _state(record_id, animal, j, (0.2 + seed * 0.13 + j * 0.05, -0.4 + seed * 0.07 - j * 0.03, 0.6 - seed * 0.05 + j * 0.02))
        for j in range(length)
    )


def _donor_traces() -> dict[tuple[str, str], tuple[dict[str, Any], ...]]:
    return {
        ("101", "ASER"): _trace("101", "1", 4, 1.0),
        ("102", "ASER"): _trace("102", "1", 4, 1.4),
        ("201", "ASER"): _trace("201", "2", 4, 2.0),
        ("301", "ASER"): _trace("301", "3", 5, 3.0),
        ("401", "ASER"): _trace("401", "4", 4, 4.0),
    }


def _donors() -> dict[str, tuple[str, ...]]:
    return {"1": ("101", "102"), "2": ("201",), "3": ("301",), "4": ("401",)}


def _context(traces: dict[tuple[str, str], tuple[dict[str, Any], ...]]) -> tc.Context:
    records_by_animal: dict[str, list[str]] = {}
    for (record_id, _neuron), values in traces.items():
        animal = str(values[0]["animal"])
        records_by_animal.setdefault(animal, [])
        if record_id not in records_by_animal[animal]:
            records_by_animal[animal].append(record_id)
    cohort = {(animal, 0): tuple(sorted(records, key=int)) for animal, records in records_by_animal.items()}
    unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "animal": "9", "AN": 0, "neuron": "ASER", "status": "scored"}
    return tc.Context(
        protocol={},
        cache={},
        card3={"unit_rows": [unit]},
        plan={"records": []},
        traces=traces,
        cohort_records=cohort,
        record_by_id={},
        unit_rows=(unit,),
    )


def _zero_fit() -> dict[str, Any]:
    return {
        "status": "ok",
        "lambda": 1e-4,
        "n_rows": 1,
        "b": [0.0, 0.0, 0.0],
        "A": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "B": [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        "rank": 4,
        "input_dimension": 3,
    }


class CrossfitTests(unittest.TestCase):
    def test_source_crossfit_excludes_whole_animal_and_replays_differences(self) -> None:
        traces = _donor_traces()
        donors = _donors()
        common = card2._weighted_moments_from_donors(donors, "ASER", traces)
        result = card2._source_residual_rows(donors, "ASER", traces, common)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["crossfit"]["1"]["other_animals"], ["2", "3", "4"])
        self.assertNotIn("1", result["crossfit"]["1"]["other_animals"])
        common_mean = np.asarray(common["mean"])
        common_scale = np.asarray(common["scale"])
        for row in result["rows"]:
            expected_weight = 1.0 / (len(donors) * len(donors[row["donor"]]) * (row["L"] - 2))
            self.assertAlmostEqual(row["weight"], expected_weight, places=15)
            prefix = np.asarray(row["prefix_raw"])
            target = np.asarray(row["target_raw"])
            g_raw = np.asarray(row["G_raw"])
            expected_d_s = (np.mean(prefix, axis=0) - g_raw) / common_scale
            expected_d_r = (prefix[-1] - g_raw) / common_scale
            expected_u = (target - g_raw) / common_scale
            expected_g = (g_raw - common_mean) / common_scale
            self.assertTrue(np.allclose(row["d_S"], expected_d_s, atol=1e-14, rtol=0.0))
            self.assertTrue(np.allclose(row["d_R"], expected_d_r, atol=1e-14, rtol=0.0))
            self.assertTrue(np.allclose(row["u"], expected_u, atol=1e-14, rtol=0.0))
            self.assertTrue(np.allclose(row["g_c"], expected_g, atol=1e-14, rtol=0.0))

    def test_own_animal_other_record_and_future_do_not_change_crossfit_G(self) -> None:
        traces = _donor_traces()
        donors = _donors()
        common = card2._weighted_moments_from_donors(donors, "ASER", traces)
        baseline = card2._source_residual_rows(donors, "ASER", traces, common)
        self.assertEqual(baseline["status"], "ok")
        baseline_row = next(row for row in baseline["rows"] if row["donor"] == "1" and row["record_id"] == "101" and row["j"] == 1)
        changed = copy.deepcopy(traces)
        for state in changed[("102", "ASER")]:
            raw = state["raw"]
            state["raw"] = (raw[0] + 4.0, raw[1] - 3.0, raw[2] + 2.0)
        for state in changed[("101", "ASER")]:
            if int(state["j"]) >= 2:
                raw = state["raw"]
                state["raw"] = (raw[0] - 2.0, raw[1] + 5.0, raw[2] - 1.0)
        changed_common = card2._weighted_moments_from_donors(donors, "ASER", changed)
        after = card2._source_residual_rows(donors, "ASER", changed, changed_common)
        self.assertEqual(after["status"], "ok")
        after_row = next(row for row in after["rows"] if row["donor"] == "1" and row["record_id"] == "101" and row["j"] == 1)
        self.assertEqual(baseline["crossfit"]["1"], after["crossfit"]["1"])
        self.assertEqual(baseline_row["G_raw"], after_row["G_raw"])
        self.assertNotEqual(common["mean"], changed_common["mean"])

    def test_target_future_perturbation_preserves_same_row_prefix_prediction(self) -> None:
        traces = _donor_traces()
        constant = (0.1, -0.2, 0.3)
        traces[("901", "ASER")] = _trace("901", "9", 5, 0.0, constant=constant)
        context = _context(traces)
        donors = _donors()
        common = {
            "status": "ok",
            "mean": [constant[0], constant[1], constant[2]],
            "scale": [1.0, 1.0, 1.0],
            "n_blocks": 0,
        }
        nuisance = card2._build_nuisance(donors, "ASER", traces, common)
        self.assertEqual(nuisance["status"], "ok")
        c_rows = []
        for j in range(1, 4):
            c_rows.append(
                {
                    "record_id": "901",
                    "j": j,
                    "target_z": [0.0, 0.0, 0.0],
                    "predictions": {"C": [0.0, 0.0, 0.0], "persistence": [0.0, 0.0, 0.0], "source_mean": [0.0, 0.0, 0.0]},
                    "losses": {"C": 0.0, "persistence": 0.0, "source_mean": 0.0},
                }
            )
        c_unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "target_triples": c_rows, "status": "scored"}
        unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "animal": "9", "AN": 0, "neuron": "ASER", "status": "scored", "present_record_ids": ["901"]}
        baseline = card2._target_rows(unit, c_unit, context, nuisance, common, _zero_fit(), _zero_fit())
        first = baseline[0]
        changed_context = copy.deepcopy(context)
        changed_traces = dict(changed_context.traces)
        changed = list(changed_traces[("901", "ASER")])
        changed[2]["raw"] = (changed[2]["raw"][0] + 9.0, changed[2]["raw"][1] - 8.0, changed[2]["raw"][2] + 7.0)
        changed_traces[("901", "ASER")] = tuple(changed)
        changed_context = tc.Context(**{**changed_context.__dict__, "traces": changed_traces})
        changed_c_rows = copy.deepcopy(c_rows)
        changed_c_rows[0]["target_z"] = list(card2._standardize(changed[2]["raw"], common))
        changed_unit = dict(c_unit)
        changed_unit["target_triples"] = changed_c_rows
        after = card2._target_rows(unit, changed_unit, changed_context, nuisance, common, _zero_fit(), _zero_fit())
        self.assertEqual(first["G_raw"], after[0]["G_raw"])
        self.assertEqual(first["d_S"], after[0]["d_S"])
        self.assertEqual(first["d_R"], after[0]["d_R"])
        self.assertNotEqual(baseline[1]["d_R"], after[1]["d_R"])

    def test_constant_target_hand_replays_G_S_R_predictions(self) -> None:
        traces = _donor_traces()
        constant = (0.25, -0.75, 1.25)
        traces[("901", "ASER")] = _trace("901", "9", 4, 0.0, constant=constant)
        context = _context(traces)
        common = {"status": "ok", "mean": [0.1, -0.2, 0.3], "scale": [0.5, 0.7, 1.1], "n_blocks": 0}
        nuisance = {
            "status": "ok",
            "mu": [0.1, -0.2, 0.3],
            "B": [[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [1.0, 2.0, 3.0]],
            "W": [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 2.0]],
            "moments": common,
        }
        mu_c = np.asarray(common["mean"])
        sigma_c = np.asarray(common["scale"])
        mu_n = np.asarray(nuisance["mu"])
        b_matrix = np.asarray(nuisance["B"])
        w_matrix = np.asarray(nuisance["W"])
        target_z = (np.asarray(constant) - mu_c) / sigma_c
        b_s = np.asarray([0.05, -0.02, 0.03])
        b_r = np.asarray([-0.01, 0.04, -0.02])
        a_s = np.diag([0.1, 0.2, 0.3])
        a_r = np.diag([-0.05, 0.04, 0.02])
        c_rows = [
            {
                "record_id": "901",
                "j": j,
                "target_z": [float(value) for value in target_z],
                "predictions": {"C": [0.2, -0.1, 0.05], "persistence": [0.0, 0.0, 0.0], "source_mean": [0.0, 0.0, 0.0]},
                "losses": {"C": 0.0, "persistence": 0.0, "source_mean": 0.0},
            }
            for j in range(1, 3)
        ]
        c_unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "target_triples": c_rows, "status": "scored"}
        unit = {"target_unit_id": "animal=9|AN=0|neuron=ASER", "animal": "9", "AN": 0, "neuron": "ASER", "status": "scored", "present_record_ids": ["901"]}
        fit_s = {"status": "ok", "lambda": 1e-4, "n_rows": 1, "b": b_s.tolist(), "A": a_s.tolist(), "B": [[0.0] * 4] * 3, "rank": 4, "input_dimension": 3}
        fit_r = {"status": "ok", "lambda": 1e-4, "n_rows": 1, "b": b_r.tolist(), "A": a_r.tolist(), "B": [[0.0] * 4] * 3, "rank": 4, "input_dimension": 3}
        rows = card2._target_rows(unit, c_unit, context, nuisance, common, fit_s, fit_r)
        self.assertEqual(len(rows), 2)
        for j, row in enumerate(rows, start=1):
            prefix_z = np.tile((np.asarray(constant) - mu_c) / sigma_c, (j + 1, 1))
            cn = b_matrix + w_matrix / float(j + 1)
            k = b_matrix @ np.linalg.inv(cn)
            g_cf = mu_n + k @ (np.mean(prefix_z, axis=0) - mu_n)
            g_raw = np.asarray(nuisance["moments"]["mean"]) + np.asarray(nuisance["moments"]["scale"]) * g_cf
            g_c = (g_raw - mu_c) / sigma_c
            d = (np.asarray(constant) - g_raw) / sigma_c
            s_z = g_c + b_s + a_s @ d
            r_z = g_c + b_r + a_r @ d
            expected_s_loss = float(np.mean((s_z - target_z) ** 2))
            expected_r_loss = float(np.mean((r_z - target_z) ** 2))
            self.assertTrue(np.allclose(row["predictions_z"]["S"], s_z, atol=1e-14, rtol=0.0))
            self.assertTrue(np.allclose(row["predictions_z"]["R"], r_z, atol=1e-14, rtol=0.0))
            self.assertAlmostEqual(row["losses"]["S"], expected_s_loss, places=14)
            self.assertAlmostEqual(row["losses"]["R"], expected_r_loss, places=14)


if __name__ == "__main__":
    unittest.main()

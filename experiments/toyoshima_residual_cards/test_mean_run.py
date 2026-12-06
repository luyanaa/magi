"""Permanent regressions for the H_mean orchestration.

Only observable consumer behaviour is asserted: the three point models per
registered row, the fixed animal/record/window source weighting, independence of
forecasts from future labels, retention of baseline forecasts when a later window
is unusable, per-arm and per-contrast failure isolation, strict JSON output for
unavailable labels, and the fixed-support refusal without renormalisation.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

from experiments.toyoshima_residual_cards import baseline, synthetic
from experiments.toyoshima_residual_cards.mean import model as ridge
from experiments.toyoshima_residual_cards.mean import run as mean_run

_TMP: tempfile.TemporaryDirectory | None = None
_CACHE: baseline.CompositeCache | None = None


def setUpModule() -> None:
    global _TMP, _CACHE
    _TMP = tempfile.TemporaryDirectory(prefix="residual_cards_mean_")
    _CACHE = baseline.CompositeCache(
        root=Path(_TMP.name) / "fits", legacy_root=Path(_TMP.name) / "legacy")


def tearDownModule() -> None:
    if _TMP is not None:
        _TMP.cleanup()


def _rows(results: dict) -> list[dict]:
    return results["rows"]


class MeanOrchestrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cache = _CACHE
        cls.dataset = synthetic.dataset(per_an=6, windows=10, strata=("0",))
        cls.outcome = mean_run.run(
            cls.dataset, cls.cache,
            baseline_provider=synthetic.mean_outer_baseline)
        cls.results = cls.outcome["results"]

    def test_every_requested_row_has_the_three_point_models(self) -> None:
        rows = _rows(self.results)
        self.assertEqual(len(rows), len(self.dataset["rows"]))
        scored = [row for row in rows if row["status"] == "scored"]
        self.assertEqual(len(scored), len(rows))
        for row in scored:
            for field in ("m_P", "m_B", "m_Bd"):
                self.assertEqual(len(row[field]), 2)
                self.assertTrue(all(math.isfinite(value) for value in row[field]))
            for field in ("mse_P", "mse_B", "mse_Bd"):
                self.assertTrue(math.isfinite(float(row[field])))
            self.assertAlmostEqual(
                float(row["mse_P"]),
                0.5 * float(np.sum((np.asarray(row["Y"]) - np.asarray(row["m_P"])) ** 2)),
                places=12,
            )

    def test_both_ridge_arms_are_fitted_with_the_expected_shapes(self) -> None:
        for unit, entry in self.results["unit_status"].items():
            self.assertEqual(entry["status"], "scored")
            self.assertEqual(entry["model_status"],
                             {"P": "ok", "B": "ok", "Bd": "ok"})
            ridge_b = entry["ridge"]["B"]
            ridge_bd = entry["ridge"]["Bd"]
            self.assertEqual(ridge_b["lambda"], 0.1)
            self.assertEqual(ridge_bd["lambda"], 0.1)
            self.assertEqual(len(ridge_b["coefficients"]), 1 + 5)
            self.assertEqual(len(ridge_bd["coefficients"]), 1 + 7)
            self.assertEqual(len(ridge_b["coefficients"][0]), 2)

    def test_source_weights_give_each_source_animal_equal_mass(self) -> None:
        for entry in self.results["unit_status"].values():
            totals = entry["stack"]["per_animal_weight_totals"]
            self.assertTrue(totals)
            values = [float(bucket["weight"]) for bucket in totals.values()]
            self.assertLessEqual(max(values) - min(values), 1e-9)
            self.assertAlmostEqual(float(entry["stack"]["weight_sum"]), 1.0,
                                   places=12)
            self.assertAlmostEqual(
                float(entry["stack"]["unnormalized_weight_sum"]), 1.0, places=12)

    def test_contrasts_match_an_independent_fixed_weight_recompute(self) -> None:
        rows = _rows(self.results)
        weights = [float(self.dataset["target_row_weight"][row["record_id"]])
                   for row in rows]
        manual = {
            "delta_mean_vs_P": math.fsum(
                w * (row["mse_Bd"] - row["mse_P"]) for w, row in zip(weights, rows)),
            "delta_mean_d_vs_B": math.fsum(
                w * (row["mse_Bd"] - row["mse_B"]) for w, row in zip(weights, rows)),
            "delta_mean_B_vs_P": math.fsum(
                w * (row["mse_B"] - row["mse_P"]) for w, row in zip(weights, rows)),
        }
        contrasts = self.results["contrasts"]
        self.assertEqual(contrasts["status"], "available")
        for name, value in manual.items():
            self.assertEqual(contrasts[name]["status"], "available")
            self.assertAlmostEqual(float(contrasts[name]["value"]), value, places=12)
            self.assertEqual(contrasts[name]["missing_rows"], 0)

    def test_animal_summary_is_full_support_per_model(self) -> None:
        summary = self.results["animal_summary"]
        rows = _rows(self.results)
        by_animal: dict[str, list[dict]] = {}
        for row in rows:
            by_animal.setdefault(row["animal"], []).append(row)
        self.assertEqual(sorted(summary), sorted(by_animal))
        for animal, items in by_animal.items():
            entry = summary[animal]
            for model_name, field in (("P", "mse_P"), ("B", "mse_B"), ("Bd", "mse_Bd")):
                self.assertEqual(entry["models"][model_name]["status"], "full_support")
                self.assertEqual(entry["models"][model_name]["missing_rows"], 0)
                weights = [float(self.dataset["target_row_weight"][row["record_id"]])
                           for row in items]
                expected = math.fsum(float(row[field]) * w
                                     for row, w in zip(items, weights)) / math.fsum(weights)
                self.assertAlmostEqual(float(entry["models"][model_name]["mean"]),
                                       expected, places=12)

    def test_future_labels_do_not_change_any_prediction(self) -> None:
        dataset = synthetic.dataset(per_an=6, windows=10, strata=("0",))
        target = synthetic.animals(dataset, "0")[0]
        before = mean_run.run(
            dataset, self.cache, units=[("0", target)],
            baseline_provider=synthetic.mean_outer_baseline)
        synthetic.set_animal_targets(dataset, target, 1.0e6)
        after = mean_run.run(
            dataset, self.cache, units=[("0", target)],
            baseline_provider=synthetic.mean_outer_baseline)
        rows_before = [row for row in before["results"]["rows"]
                       if row["status"] == "scored"]
        rows_after = [row for row in after["results"]["rows"]
                      if row["status"] == "scored"]
        self.assertEqual(len(rows_before), len(rows_after))
        for first, second in zip(rows_before, rows_after):
            for field in ("m_P", "m_B", "m_Bd"):
                np.testing.assert_array_equal(first[field], second[field])
            self.assertGreater(abs(float(first["mse_Bd"]) - float(second["mse_Bd"])),
                               0.0)

    def test_cached_rerun_reproduces_the_same_predictions(self) -> None:
        stats_before = dict(self.cache.stats)
        repeat = mean_run.run(
            self.dataset, self.cache,
            baseline_provider=synthetic.mean_outer_baseline)
        self.assertGreater(self.cache.stats["new"] - stats_before["new"], 0)
        first_rows = _rows(self.results)
        second_rows = _rows(repeat["results"])
        self.assertEqual(len(first_rows), len(second_rows))
        for first, second in zip(first_rows, second_rows):
            self.assertEqual(first["status"], second["status"])
            for field in ("m_P", "m_B", "m_Bd"):
                np.testing.assert_array_equal(first[field], second[field])
        self.assertEqual(self.results["contrasts"]["delta_mean_vs_P"]["value"],
                         repeat["results"]["contrasts"]["delta_mean_vs_P"]["value"])


class PartialWindowTest(unittest.TestCase):
    """A genuinely unusable later window must not erase earlier forecasts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = synthetic.dataset(per_an=6, windows=10, strata=("0",))
        cls.target = synthetic.animals(cls.dataset, "0")[0]
        cls.before = mean_run.run(
            cls.dataset, _CACHE, units=[("0", cls.target)],
            baseline_provider=synthetic.mean_outer_baseline)
        synthetic.corrupt_window(cls.dataset, cls.target, 7)
        cls.after = mean_run.run(
            cls.dataset, _CACHE, units=[("0", cls.target)],
            baseline_provider=synthetic.mean_outer_baseline)

    def _by_target(self, result: dict) -> dict[int, dict]:
        return {int(row["target"]): row
                for row in result["results"]["rows"]
                if row.get("m_P") is not None or row["status"] != "unit_not_computed"}

    def test_earlier_forecasts_are_retained_and_later_origins_invalid(self) -> None:
        before = self._by_target(self.before)
        after = self._by_target(self.after)
        self.assertEqual(sorted(before), [6, 7, 8, 9])
        for target in (6, 7):
            self.assertIsNotNone(after[target].get("m_P"), f"target {target}")
            for field in ("m_P", "m_B", "m_Bd"):
                np.testing.assert_array_equal(before[target][field],
                                              after[target][field])
        for target in (8, 9):
            self.assertIsNone(after[target].get("m_P"))
            self.assertEqual(after[target]["status"],
                             baseline.old_data.STATUS_NONFINITE_WINDOW)

    def test_unavailable_label_keeps_predictions_but_no_score(self) -> None:
        after = self._by_target(self.after)
        row = after[7]
        self.assertEqual(row["status"], "target_label_unavailable")
        self.assertIn(None, row["Y"])
        self.assertIsNotNone(row["m_P"])
        self.assertIsNotNone(row["m_B"])
        self.assertIsNotNone(row["m_Bd"])
        self.assertIsNone(row["mse_P"])
        self.assertIsNone(row["mse_B"])
        self.assertIsNone(row["mse_Bd"])
        self.assertEqual(after[6]["status"], "scored")

    def test_strict_json_output_succeeds_with_unavailable_label(self) -> None:
        payload = self.after["results"]
        text = json.dumps(payload, sort_keys=True, allow_nan=False)
        self.assertIn('"target_label_unavailable"', text)
        self.assertIn(payload["status"], {"partial", "incomplete"})


class FailureIsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = synthetic.dataset(per_an=6, windows=10, strata=("0",))
        cls.target = synthetic.animals(cls.dataset, "0")[0]
        cls.memo = mean_run.PolicyMemo(cls.dataset, _CACHE)

    def _unit(self, **kwargs) -> dict:
        options = {"baseline_provider": synthetic.mean_outer_baseline}
        options.update(kwargs)
        return mean_run.compute_unit(
            self.dataset, "0", self.target, {}, self.memo, **options)

    def test_one_arm_failure_keeps_the_other_predictions_and_primary_contrast(self) -> None:
        def broken_b_arm(features, targets, weights, lam):
            if features.shape[1] == 5:
                raise ridge.RidgeError("forced B-arm numeric failure",
                                       status="ridge_not_positive_definite")
            return ridge.fit_weighted_ridge(features, targets, weights, lam)

        outcome = mean_run.run(
            self.dataset, _CACHE,
            baseline_provider=synthetic.mean_outer_baseline,
            fitter=broken_b_arm)
        results = outcome["results"]
        contrasts = results["contrasts"]
        self.assertEqual(results["status"], "partial")
        self.assertEqual(contrasts["delta_mean_vs_P"]["status"], "available")
        self.assertEqual(contrasts["delta_mean_d_vs_B"]["status"], "unavailable")
        self.assertEqual(contrasts["delta_mean_B_vs_P"]["status"], "unavailable")
        rows = results["rows"]
        for row in rows:
            self.assertIsNotNone(row["m_P"])
            self.assertIsNotNone(row["m_Bd"])
            self.assertIsNone(row["m_B"])
            self.assertIsNotNone(row["mse_P"])
            self.assertIsNotNone(row["mse_Bd"])
            self.assertIsNone(row["mse_B"])
        weights = [float(self.dataset["target_row_weight"][row["record_id"]])
                   for row in rows]
        expected = math.fsum(
            w * (row["mse_Bd"] - row["mse_P"]) for w, row in zip(weights, rows))
        self.assertAlmostEqual(float(contrasts["delta_mean_vs_P"]["value"]),
                               expected, places=12)
        for entry in results["unit_status"].values():
            self.assertEqual(entry["model_status"]["P"], "ok")
            self.assertEqual(entry["model_status"]["Bd"], "ok")
            self.assertNotEqual(entry["model_status"]["B"], "ok")
            self.assertEqual(entry["status"], "partial_scoring")
            # Per-model descriptive summaries never renormalise a partial set.
            self.assertIsNotNone(entry["mse"]["P"])
            self.assertIsNotNone(entry["mse"]["Bd"])
            self.assertIsNone(entry["mse"]["B"])
            self.assertEqual(entry["mse"]["P_support"]["status"], "full_support")
            self.assertEqual(entry["mse"]["Bd_support"]["status"], "full_support")
            self.assertEqual(entry["mse"]["B_support"]["status"],
                             "incomplete_support")
            self.assertEqual(entry["mse"]["B_support"]["valid_rows"], 0)
            self.assertEqual(entry["mse"]["B_support"]["missing_rows"],
                             entry["mse"]["B_support"]["required_rows"])
        summary = results["animal_summary"]
        self.assertTrue(summary)
        for animal, entry in summary.items():
            self.assertIsNotNone(entry["models"]["P"]["mean"], animal)
            self.assertIsNotNone(entry["models"]["Bd"]["mean"], animal)
            self.assertIsNone(entry["models"]["B"]["mean"], animal)
            self.assertEqual(entry["models"]["B"]["status"], "incomplete_support")
            self.assertGreater(entry["models"]["B"]["required_rows"], 0)
            self.assertEqual(entry["models"]["P"]["status"], "full_support")

    def test_anchor_failure_is_a_unit_failure_not_a_crash(self) -> None:
        def missing_anchor(dataset, anesthesia, target, prior):
            raise mean_run.MeanError("prior selected model absent",
                                     status="prior_selected_model_missing")

        unit = self._unit(baseline_provider=missing_anchor)
        self.assertEqual(unit["status"], "unavailable_prior_selected_model_missing")
        self.assertEqual(unit["model_status"]["P"], "missing")
        self.assertEqual(unit["reasons"][0]["stage"], "outer_baseline")
        # Every registered slot is still reported with its weight and reason.
        self.assertTrue(unit["rows"])
        self.assertTrue(all(row["status"] ==
                            "unavailable_prior_selected_model_missing"
                            for row in unit["rows"]))
        self.assertTrue(all(row["weight"] > 0.0 for row in unit["rows"]))

    def test_programming_errors_still_propagate(self) -> None:
        def broken_provider(dataset, anesthesia, target, prior):
            raise KeyError("programming error must escape")

        with self.assertRaises(KeyError):
            self._unit(baseline_provider=broken_provider)


class MissingSupportTest(unittest.TestCase):
    def test_missing_label_makes_the_contrast_unavailable_without_renormalising(self) -> None:
        dataset = synthetic.dataset(per_an=6, windows=10, strata=("0",))
        animals = synthetic.animals(dataset, "0")
        synthetic.mark_missing_target(dataset, animals[1])
        outcome = mean_run.run(
            dataset, _CACHE,
            baseline_provider=synthetic.mean_outer_baseline)
        contrasts = outcome["results"]["contrasts"]
        self.assertEqual(contrasts["delta_mean_vs_P"]["status"], "unavailable")
        self.assertIsNone(contrasts["delta_mean_vs_P"]["value"])
        self.assertGreater(contrasts["delta_mean_vs_P"]["missing_rows"], 0)
        self.assertAlmostEqual(float(contrasts["weight_sum"]), 1.0, places=12)
        self.assertTrue(contrasts["reasons"])
        self.assertIn(outcome["results"]["status"], {"partial", "incomplete"})


if __name__ == "__main__":
    unittest.main()

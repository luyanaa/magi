"""Permanent end-to-end tests for the BQ production path on a controlled fixture."""

from __future__ import annotations

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from experiments.toyoshima_current_quadratic import current_quadratic_core as core
from experiments.toyoshima_current_quadratic.synthetic_fixture import build_fixture
from experiments.toyoshima_state_sufficiency.state_core import fit_weighted_ols, predict_and_leverage


class BQAnalyticOracleTest(unittest.TestCase):
    def test_single_category_beta_prediction_leverage_loss(self) -> None:
        c_values = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
        rows = [(1.0, float(c), float(c) * float(c)) for c in c_values]
        labels = [1 / 8 + (1 / 2) * float(c) - (1 / 4) * float(c) ** 2 for c in c_values]
        weights = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
        fit = fit_weighted_ols(rows, labels, weights, core.bq_columns([1]))
        self.assertEqual(fit.status, "full_rank")
        for actual, expected in zip(fit.beta, (1 / 8, 1 / 2, -1 / 4)):
            self.assertAlmostEqual(actual, expected, places=13)
        query = (1.0, 3 / 8, (3 / 8) ** 2)
        prediction = core._canonical_prediction(fit, query)
        self.assertAlmostEqual(prediction, 71 / 256, places=13)
        helper_prediction, leverage, status = predict_and_leverage(fit, query)
        self.assertEqual(status, "supported")
        self.assertAlmostEqual(helper_prediction, 71 / 256, places=13)
        self.assertAlmostEqual(leverage, 83 / 32, delta=1e-12)
        self.assertAlmostEqual((1 / 4 - prediction) ** 2, 49 / 65536, places=14)


class BQPipelineFixtureTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.paths = build_fixture(self.tmp / "fixture")
        self.out = self.tmp / "out"
        core.run_pipeline(self.paths["manifest"], "full", out_dir=self.out)
        self.results = json.loads((self.out / "results.json").read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_quadratic_fit_and_nested_target_loss(self) -> None:
        unit = next(u for u in self.results["unit_rows"] if u["target_unit_id"] == "animal=1|AN=0|neuron=ASEL")
        self.assertEqual(unit["status"], "scored")
        self.assertAlmostEqual(unit["losses"]["BQ"], 7 / 256, places=13)
        fold = next(f for f in self.results["source_fold_rows"] if f["target_unit_id"] == "animal=1|AN=0|neuron=ASEL")
        self.assertEqual(fold["status"], "fits_estimable")
        for actual, expected in zip(fold["fits"]["BQ"]["beta"], (1 / 8, 1 / 4, 1 / 2, -1 / 4)):
            self.assertAlmostEqual(actual, expected, places=13)
        predictions = sorted(e["models"]["BQ"]["prediction"] for e in self.results["episode_rows"] if e["target_unit_id"] == "animal=1|AN=0|neuron=ASEL")
        for actual, expected in zip(predictions, sorted([-1 / 64, 23 / 64, 7 / 16])):
            self.assertAlmostEqual(actual, expected, places=13)
        records = [r for r in self.results["record_rows"] if r["target_unit_id"] == "animal=1|AN=0|neuron=ASEL"]
        self.assertAlmostEqual(sum(r["losses"]["BQ"] for r in records) / 2, 7 / 256, places=13)

    def test_rank_deficient_bq_nulls_matched_estimates_but_keeps_ranges(self) -> None:
        fold = next(f for f in self.results["source_fold_rows"] if f["target_unit_id"] == "animal=3|AN=0|neuron=ASEL")
        self.assertEqual(fold["fits"]["BQ"]["status"], "rank_deficient")
        self.assertEqual(fold["fits"]["BQ"]["rank"], 3)
        self.assertEqual(fold["status"], "source_fit_undefined")
        self.assertEqual(fold["fits"]["BH"]["status"], "full_rank")
        self.assertIsNotNone(fold["target_ranges"])
        self.assertIsNotNone(fold["target_ranges"]["psi_C_squared"])
        self.assertIsNotNone(fold["target_extrapolation"])
        unit = next(u for u in self.results["unit_rows"] if u["target_unit_id"] == "animal=3|AN=0|neuron=ASEL")
        self.assertEqual(unit["status"], "undefined_source_fit")
        self.assertIsNone(unit["losses"])
        self.assertIsNone(unit["contrasts"])
        self.assertIsNotNone(unit["snapshot_losses"])
        for episode in (e for e in self.results["episode_rows"] if e["target_unit_id"] == "animal=3|AN=0|neuron=ASEL"):
            self.assertIsNone(episode["models"]["BQ"]["loss"])
            self.assertEqual(episode["target_status"], "unsupported_target_unit")

    def test_empty_consumer_uses_scope_counts_not_null_zero(self) -> None:
        stratum = {"stratum_id": "empty", "AN": 0, "neuron": "ASEL", "expected_units": 2}
        units = [
            {"target_unit_id": "a", "requested": True, "status": "undefined_source_fit"},
            {"target_unit_id": "b", "requested": False, "status": "not_requested_smoke"},
        ]
        summary = core._summarize_stratum(stratum, units, {}, {"records": [], "cohort": {"expected_record_repeats_by_animal_an": {}}})
        self.assertEqual(summary["status"], "empty_common_domain")
        self.assertEqual(summary["requested_units"], 1)
        self.assertEqual(summary["unrequested_units"], 1)
        self.assertEqual(summary["undefined_units"], 1)
        for key in ("primary_mean_contrast", "secondary_median_contrast", "secondary_range_contrast", "contrast_sign_counts", "mean_loss", "secondary_mean_contrast", "psi_C_range", "psi_C_squared_range", "psi_F_range", "psi_F_target_weighted_population_variance", "exact_constant_psi_F"):
            self.assertIsNone(summary[key])

    def test_create_only_refuses_overwrite_and_preserves_bytes(self) -> None:
        results_path = self.out / "results.json"
        receipt_path = self.out / "run_receipt.json"
        before = (results_path.read_bytes(), receipt_path.read_bytes())
        with self.assertRaises(core.PipelineError):
            core.run_pipeline(self.paths["manifest"], "full", out_dir=self.out)
        self.assertEqual(before, (results_path.read_bytes(), receipt_path.read_bytes()))


if __name__ == "__main__":
    unittest.main()

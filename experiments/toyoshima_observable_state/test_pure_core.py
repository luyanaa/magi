"""Small synthetic boundary tests; these never open study data or produce study scores."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import unittest

import numpy as np

import pure_core as core


class ObservableSignalCoreTests(unittest.TestCase):
    def test_window_mean_uses_exact_slice_and_finite_100_frame_floor(self) -> None:
        values = np.arange(150, dtype=np.float64)
        values[:24] = np.nan
        values[24] = np.inf
        short = core.window_mean(values, 0, 124)
        self.assertEqual(short["status"], "insufficient_finite_frames")
        self.assertEqual(short["n_valid"], 99)
        enough = core.window_mean(values, 0, 125)
        self.assertEqual(enough["status"], "ok")
        self.assertEqual(enough["n_valid"], 100)
        self.assertEqual(enough["mean"], float(np.mean(np.arange(25, 125))))
        invalid = core.window_mean(values, 75, 75)
        self.assertEqual(invalid["status"], "invalid_window")

    def test_strict_source_support_excludes_all_repeats_of_incomplete_donor(self) -> None:
        rows = [
            {"record_id": "1", "animal": "1", "anesthesia": 0,
             "status": "ok", "x": 1.0, "y": 2.0},
            {"record_id": "2", "animal": "1", "anesthesia": 0,
             "status": "insufficient_finite_frames", "x": None, "y": 4.0},
            {"record_id": "3", "animal": "2", "anesthesia": 0,
             "status": "ok", "x": 3.0, "y": 6.0},
            {"record_id": "4", "animal": "9", "anesthesia": 1,
             "status": "ok", "x": 4.0, "y": 8.0},
            {"record_id": "5", "animal": "3", "anesthesia": 0,
             "status": "ok", "x": 5.0, "y": 10.0},
            {"record_id": "6", "animal": "3", "anesthesia": 1,
             "status": "ok", "x": 6.0, "y": 12.0},
        ]
        pool = core.strict_source_pool(rows, target_animal="3", anesthesia=0)
        self.assertEqual(pool["included_animals"], ["2"])
        self.assertEqual(pool["pairs"], [{"record_id": "3", "animal": "2", "x": 3.0, "y": 6.0}])
        self.assertEqual(pool["excluded_animals"][0]["animal"], "1")
        self.assertEqual(pool["excluded_animals"][0]["record_ids"], ["1", "2"])

    def test_equal_total_animal_weights_and_weighted_affine_fit(self) -> None:
        pairs = [
            {"record_id": "1", "animal": "1", "x": 0.0, "y": 0.0},
            {"record_id": "2", "animal": "1", "x": 1.0, "y": 2.0},
            {"record_id": "3", "animal": "2", "x": 2.0, "y": 2.0},
        ]
        fit = core.fit_weighted_affine(pairs)
        self.assertEqual(fit["status"], "fitted")
        weights = [row["weight"] for row in fit["weights"]]
        self.assertEqual(weights, [0.25, 0.25, 0.5])
        self.assertAlmostEqual(fit["slope"], 10.0 / 11.0)
        self.assertAlmostEqual(fit["intercept"], 4.0 / 11.0)
        self.assertAlmostEqual(fit["donor_mean"], 1.5)
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertAlmostEqual(sum(weights[:2]), 0.5)
        self.assertAlmostEqual(weights[2], 0.5)
        design_trace = sum(weight * (pair["x"] ** 2 + 1.0)
                           for weight, pair in zip(weights, pairs))
        singular_trace = sum(value ** 2 for value in fit["singular_values"])
        self.assertAlmostEqual(design_trace, 13.0 / 4.0)
        self.assertAlmostEqual(singular_trace, design_trace, places=12)
        self.assertNotAlmostEqual(fit["slope"], 1.0)

    def test_rank_failure_has_no_affine_fallback(self) -> None:
        fit = core.fit_weighted_affine([
            {"record_id": "1", "animal": "1", "x": 2.0, "y": 1.0},
            {"record_id": "2", "animal": "2", "x": 2.0, "y": 3.0},
        ])
        self.assertEqual(fit["status"], "source_rank_or_x_variance_failure")
        self.assertIsNone(fit["slope"])
        self.assertIsNone(fit["intercept"])
        self.assertEqual(fit["rank"], 1)

    def test_signed_baseline_minus_affine_window_mean_contrasts(self) -> None:
        fit = {"status": "fitted", "slope": 2.0, "intercept": 1.0,
               "donor_mean": 4.0}
        scored = core.score_channel(x=2.0, y=5.0, fit=fit)
        self.assertTrue(scored["common_support"])
        self.assertEqual(scored["losses"]["affine_window_mean"], 0.0)
        self.assertEqual(scored["contrasts"], {"D_persistence": 9.0, "D_donor_mean": 1.0})
        rank_failed = core.score_channel(x=2.0, y=5.0,
                                         fit={"status": "source_rank_or_x_variance_failure",
                                              "donor_mean": 4.0})
        self.assertFalse(rank_failed["common_support"])
        self.assertEqual(rank_failed["status"], "no_common_model_support")

    def test_record_common_channel_and_equal_record_aggregation(self) -> None:
        rows = [
            {"channel": "ASEL", "common_support": True,
             "losses": {"affine_window_mean": 1.0, "persistence": 5.0, "donor_weighted_mean": 3.0}},
            {"channel": "ASER", "common_support": True,
             "losses": {"affine_window_mean": 3.0, "persistence": 7.0, "donor_weighted_mean": 5.0}},
            {"channel": "BAGL", "common_support": False, "losses": {}},
        ]
        record = core.aggregate_record(rows)
        self.assertEqual(record["channels"], ["ASEL", "ASER"])
        self.assertEqual(record["n_channels"], 2)
        self.assertEqual(record["losses"],
                         {"affine_window_mean": 2.0, "persistence": 6.0,
                          "donor_weighted_mean": 4.0})
        repeat = core.aggregate_record([{
            "channel": "BAGR", "common_support": True,
            "losses": {"affine_window_mean": 10.0, "persistence": 14.0,
                       "donor_weighted_mean": 12.0},
        }])
        animal = core.aggregate_animal(["23", "24"], {"23": record, "24": repeat})
        self.assertEqual(animal["status"], "scored")
        self.assertEqual(animal["losses"],
                         {"affine_window_mean": 6.0, "persistence": 10.0,
                          "donor_weighted_mean": 8.0})
        self.assertEqual(animal["contrasts"], {"D_persistence": 4.0, "D_donor_mean": 2.0})
        missing_repeat = core.aggregate_animal(["23", "24"], {"23": record})
        self.assertEqual(missing_repeat["status"], "undefined_incomplete_repeats")
        self.assertEqual(missing_repeat["missing_record_ids"], ["24"])

    def test_fixed_denominator_and_signed_direction_summary(self) -> None:
        rows = [
            {"animal": "1", "anesthesia": 0, "lag": 1, "status": "scored",
             "contrasts": {"D_persistence": 2.0, "D_donor_mean": -1.0}},
            {"animal": "2", "anesthesia": 0, "lag": 1, "status": "scored",
             "contrasts": {"D_persistence": -2.0, "D_donor_mean": 0.0}},
            {"animal": "3", "anesthesia": 0, "lag": 1,
             "status": "undefined_incomplete_repeats", "contrasts": {}},
        ]
        summary = core.summarize_stratum(rows, ["1", "2", "3"], anesthesia=0, lag=1)
        self.assertEqual(summary["eligible_n"], 3)
        self.assertEqual(summary["defined_n"], 2)
        self.assertEqual(summary["contrasts"]["D_persistence"]["positive"], 1)
        self.assertEqual(summary["contrasts"]["D_persistence"]["negative"], 1)
        self.assertEqual(summary["contrasts"]["D_donor_mean"]["zero"], 1)
        self.assertEqual(summary["undefined_status_counts"], {"undefined_incomplete_repeats": 1})


if __name__ == "__main__":
    unittest.main()

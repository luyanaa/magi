"""Synthetic boundary tests; these never open study data or emit study scores."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import unittest

import numpy as np

import pure_core as core


class PastTrajectoryCoreTests(unittest.TestCase):
    def test_unequal_repeat_weighted_svd_and_normalized_trace_invariant(self) -> None:
        rows = [
            {"record_id": "1", "animal": "1", "m": 0.0, "z": 0.0, "r": 0.0, "y": 0.0, "weight": 1.0 / 6.0},
            {"record_id": "2", "animal": "1", "m": 1.0, "z": 0.0, "r": 1.0, "y": 1.0, "weight": 1.0 / 6.0},
            {"record_id": "3", "animal": "1", "m": 0.0, "z": 1.0, "r": 1.0, "y": 2.0, "weight": 1.0 / 6.0},
            {"record_id": "4", "animal": "2", "m": 2.0, "z": 2.0, "r": 4.0, "y": 10.0, "weight": 0.5},
        ]
        fit = core.fit_weighted_model(rows, "history_affine")
        self.assertEqual(fit["status"], "fitted")
        weights = np.asarray([row["weight"] for row in rows])
        self.assertEqual(weights.tolist(), [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5])
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        design = np.asarray([[row["m"], row["z"], 1.0] for row in rows])
        response = np.asarray([row["y"] for row in rows])
        covariance_solution = np.linalg.solve(
            design.T @ (weights[:, None] * design),
            design.T @ (weights * response),
        )
        reported = np.asarray([fit["coefficients"][name] for name in ("m", "z", "intercept")])
        np.testing.assert_allclose(reported, covariance_solution, rtol=1e-12, atol=1e-12)
        unweighted = np.linalg.lstsq(design, response, rcond=None)[0]
        self.assertGreater(float(np.max(np.abs(reported - unweighted))), 1e-3)
        direct_trace = sum(row["weight"] * (row["m"] ** 2 + row["z"] ** 2 + 1.0) for row in rows)
        singular_trace = float(np.sum(np.square(fit["singular_values"])))
        self.assertAlmostEqual(fit["weighted_design_trace"], direct_trace, places=12)
        self.assertAlmostEqual(singular_trace, direct_trace, places=12)

    def test_last_cycle_split_uses_boundary_and_excludes_gap_and_target(self) -> None:
        first_frame = 0.7
        half_period_frames = 100.35
        calibration_frames = [201, 602]
        target_frames = [803, 1204]
        first_cycle_frames, last_cycle_frames = core.split_calibration_frames(
            calibration_frames, first_frame, half_period_frames, calibration_cycle_start=1
        )
        self.assertEqual(first_cycle_frames, [201, 402])
        self.assertEqual(last_cycle_frames, [402, 602])
        self.assertEqual(first_cycle_frames[1], last_cycle_frames[0])
        self.assertLess(calibration_frames[1], target_frames[0])
        series = np.zeros(1300, dtype=np.float64)
        series[first_cycle_frames[0]:first_cycle_frames[1]] = 1.0
        series[last_cycle_frames[0]:last_cycle_frames[1]] = 3.0
        series[calibration_frames[1]:target_frames[0]] = 99.0
        series[target_frames[0]:target_frames[1]] = 5.0
        row = core.feature_row(
            "1", "1", 0, "ASEL", 1,
            {"calibration_frames": calibration_frames,
             "first_cycle_frames": first_cycle_frames,
             "last_cycle_frames": last_cycle_frames,
             "target_frames": target_frames},
            series,
        )
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["first_cycle_n_valid"], 201)
        self.assertEqual(row["last_cycle_n_valid"], 200)
        self.assertAlmostEqual(row["m"], (201.0 + 3.0 * 200.0) / 401.0)
        self.assertEqual(row["r"], 3.0)
        self.assertAlmostEqual(row["z"], 3.0 - row["m"])
        self.assertEqual(row["y"], 5.0)
        self.assertNotEqual(row["m"], 2.0)  # not an unweighted mean of cycle means

    def test_record_channels_then_equal_repeat_loss_and_fixed_denominator(self) -> None:
        models = core.MODELS
        def channel_row(score_id: str, channel: str, values: dict[str, float]) -> dict[str, object]:
            return {"score_id": score_id, "channel": channel, "common_support": True,
                    "squared_errors": {model: values[model] for model in models}}
        record_23 = core.aggregate_record([
            channel_row("23-A", "ASEL", {"history_affine": 1.0, "level_affine": 2.0,
                       "recent_only_affine": 3.0, "donor_target_mean": 4.0, "persistence": 5.0}),
            channel_row("23-B", "ASER", {"history_affine": 3.0, "level_affine": 4.0,
                       "recent_only_affine": 5.0, "donor_target_mean": 6.0, "persistence": 7.0}),
        ])
        record_24 = core.aggregate_record([
            channel_row("24-A", "BAGL", {"history_affine": 10.0, "level_affine": 20.0,
                       "recent_only_affine": 30.0, "donor_target_mean": 40.0, "persistence": 50.0}),
        ])
        self.assertEqual(record_23["losses"]["history_affine"], 2.0)
        animal = core.aggregate_animal("23", 0, 1, ["23", "24"], ["23", "24"],
                                       {"23": record_23, "24": record_24})
        self.assertEqual(animal["status"], "scored")
        self.assertEqual(animal["losses"]["history_affine"], 6.0)
        self.assertEqual(animal["contrasts"]["level_minus_history"], 5.5)
        missing_repeat = core.aggregate_animal("23", 0, 1, ["23", "24"], ["23", "24"],
                                               {"23": record_23})
        self.assertEqual(missing_repeat["status"], "unsupported_expected_repeat")
        self.assertEqual(missing_repeat["unsupported_record_ids"], ["24"])
        self.assertTrue(all(value is None for value in missing_repeat["losses"].values()))

    def test_strict_source_pool_requires_every_repeat_and_uses_normalized_weights(self) -> None:
        def feature(record_id: str, animal: str, **overrides: object) -> dict[str, object]:
            row = {
                "record_id": record_id, "animal": animal, "feature_row_id": f"{record_id}|ASEL|lag_cycles=1",
                "status": "ok", "first_cycle_n_valid": 120, "last_cycle_n_valid": 121,
                "target_n_valid": 122, "m": float(record_id), "r": float(record_id) + 1.0,
                "z": 1.0, "y": float(record_id) + 2.0,
            }
            row.update(overrides)
            return row

        features = {
            (record_id, "ASEL", 1): feature(record_id, animal)
            for record_id, animal in (("1", "1"), ("2", "1"), ("3", "2"))
        }
        expected = {("1", 0): ["1", "2"], ("2", 0): ["3"], ("9", 0): ["9"]}
        pool = core.strict_source_pool(features, expected, "9", 0, "ASEL", 1)
        self.assertEqual(pool["eligible_source_animals"], ["1", "2"])
        self.assertEqual([row["weight"] for row in pool["source_records"]],
                         [0.25, 0.25, 0.5])
        self.assertAlmostEqual(sum(row["weight"] for row in pool["source_records"]), 1.0)
        self.assertNotIn("weight", features[("1", "ASEL", 1)])
        features[("2", "ASEL", 1)]["status"] = "insufficient_last_cycle_finite_frames"
        features[("2", "ASEL", 1)]["last_cycle_n_valid"] = 99
        incomplete = core.strict_source_pool(features, expected, "9", 0, "ASEL", 1)
        self.assertEqual(incomplete["eligible_source_animals"], ["2"])
        self.assertEqual(incomplete["excluded_source_animals"][0]["record_ids"], ["1", "2"])
        self.assertEqual(incomplete["excluded_source_animals"][0]["failures"],
                         [{"record_id": "2", "reasons": ["insufficient_last_cycle_finite_frames"]}])
        self.assertEqual(incomplete["source_records"][0]["weight"], 1.0)


if __name__ == "__main__":
    unittest.main()

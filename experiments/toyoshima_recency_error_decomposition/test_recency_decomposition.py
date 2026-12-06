"""Pure contract fixtures only; these are not Toyoshima data or scientific results."""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"

import unittest

import numpy as np

from run_recency_decomposition import DecompositionError, account_pair, aggregate_records_for_animal


class AccountingContractTests(unittest.TestCase):
    def test_nonfinite_prediction_on_valid_target_is_not_dropped(self) -> None:
        truth = np.array([0.2, 0.4, 0.6], dtype=np.float64)
        pred5 = np.array([0.1, np.nan, 0.5], dtype=np.float64)
        pred1 = np.array([0.1, 0.3, 0.5], dtype=np.float64)
        valid = np.array([True, True, True])
        with self.assertRaisesRegex(DecompositionError, "nonfinite fitted prediction"):
            account_pair(truth, pred5, pred1, valid)

    def test_zero_old_loss_keeps_ratios_undefined(self) -> None:
        metric = {"status": "scored", "L5": 0.0, "L1": 0.0, "DeltaL": 0.0, "Cmean": 0.0, "Ccenter": 0.0}
        row = {"target": {"arms": {"gain": metric}, "mask_sha256": "0" * 64}}
        result = aggregate_records_for_animal([row], "target", "gain", include_m=True, include_ratios=True)
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["ratio_status"], "undefined_zero_loss_denominator")
        self.assertIsNone(result["R"])
        self.assertIsNone(result["Cmean_over_L5"])
        self.assertIsNone(result["Ccenter_over_L5"])

    def test_repeated_record_losses_are_averaged_before_ratio(self) -> None:
        first = {"status": "scored", "L5": 2.0, "L1": 1.0, "DeltaL": 1.0, "Cmean": 0.5, "Ccenter": 0.5}
        second = {"status": "scored", "L5": 4.0, "L1": 3.5, "DeltaL": 0.5, "Cmean": 0.5, "Ccenter": 0.0}
        rows = [
            {"target": {"arms": {"gain": first}, "mask_sha256": "1" * 64}},
            {"target": {"arms": {"gain": second}, "mask_sha256": "2" * 64}},
        ]
        result = aggregate_records_for_animal(rows, "target", "gain", include_m=True, include_ratios=True)
        record_ratio_mean = ((first["L5"] - first["L1"]) / first["L5"]
                             + (second["L5"] - second["L1"]) / second["L5"]) / 2
        self.assertEqual(result["record_count"], 2)
        self.assertAlmostEqual(result["L5"], 3.0)
        self.assertAlmostEqual(result["L1"], 2.25)
        self.assertAlmostEqual(result["R"], 0.25)
        self.assertNotAlmostEqual(result["R"], record_ratio_mean)


if __name__ == "__main__":
    unittest.main()

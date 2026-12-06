"""Permanent regressions for future-origin isolation in the shared layer.

A later unusable window must invalidate only the origins whose own prefix
consumes it, an unavailable future label must only mark that row unscorable, and
a source training stack must be refused entirely when any registered row or
label is missing.  These are the real consumers, not echoed records.
"""

from __future__ import annotations

import sys
import unittest

sys.dont_write_bytecode = True

import numpy as np

from experiments.toyoshima_residual_cards import baseline, synthetic


class PartialOriginTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = synthetic.dataset(per_an=5, windows=10)
        self.animals = synthetic.animals(self.dataset, "0")
        self.pool = self.animals[:4]
        self.target = self.animals[4]
        self.policy = baseline.select(self.dataset, "0", self.pool)
        self.base = baseline.predict_rows(
            self.dataset, "0", self.target, self.policy)

    def _targets(self, entry: dict, dataset: dict) -> list[int]:
        return [int(dataset["rows"][int(index)]["target"]) for index in entry["indices"]]

    def test_later_invalid_window_keeps_earlier_origins_unchanged(self) -> None:
        rows = self.dataset["rows"]
        base_targets = self._targets(self.base, self.dataset)
        self.assertEqual(sorted(base_targets), [6, 7, 8, 9])
        synthetic.corrupt_window(self.dataset, self.target, 7)
        after = baseline.predict_rows(self.dataset, "0", self.target, self.policy)

        self.assertEqual(int(after["required_rows"]), 4)
        self.assertEqual(int(after["missing_rows"]), 2)
        self.assertEqual(sorted(int(row["target"]) for row in after["invalid_rows"]),
                         [8, 9])
        for row in after["invalid_rows"]:
            self.assertEqual(row["reason"], baseline.old_data.STATUS_NONFINITE_WINDOW)
            self.assertEqual(row["record_id"], self.base["record_ids"][0])

        after_targets = self._targets(after, self.dataset)
        self.assertEqual(sorted(after_targets), [6, 7])
        for target in (6, 7):
            before_position = base_targets.index(target)
            after_position = after_targets.index(target)
            for name in ("X_b", "d", "g", "full_mean"):
                np.testing.assert_array_equal(
                    self.base[name][before_position],
                    after[name][after_position],
                )
            self.assertEqual(int(rows[int(after["indices"][after_position])]["target"]),
                             target)

    def test_unavailable_label_marks_the_row_unscorable_only(self) -> None:
        synthetic.corrupt_window(self.dataset, self.target, 7)
        after = baseline.predict_rows(self.dataset, "0", self.target, self.policy)
        targets = self._targets(after, self.dataset)
        available = {
            target: bool(flag)
            for target, flag in zip(targets, after["target_available"])
        }
        # Origin q=6 uses windows 0..5 and its label is window 6, so it stays
        # fully usable; origin q=7 keeps usable features but its label is the
        # corrupted window, so only its score is unavailable.
        self.assertTrue(available[6])
        self.assertFalse(available[7])
        self.assertTrue(np.isfinite(after["full_mean"]).all())


class IncompleteTrainingStackTest(unittest.TestCase):
    def test_missing_label_refuses_the_whole_source_stack(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=10)
        animals = synthetic.animals(dataset, "0")
        broken = animals[1]
        synthetic.mark_missing_target(dataset, broken)
        oof = baseline.oof_baseline(dataset, "0", animals)
        self.assertFalse(oof["complete"])
        self.assertFalse(oof["usable_for_training"])
        self.assertIsNone(oof["rows"])
        self.assertTrue(oof["failures"])
        own = [failure for failure in oof["failures"]
               if failure["animal"] == broken]
        self.assertTrue(own)
        self.assertIn(oof["failures"][0]["stage"], {"baseline_policy", "source_rows"})
        self.assertTrue(all(
            "status" in failure for failure in oof["failures"]))


if __name__ == "__main__":
    unittest.main()

"""Source, forecast, support and error-boundary regressions for H_shape."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments.toyoshima_residual_cards import synthetic
from experiments.toyoshima_residual_cards.mean.run import MeanError, PolicyMemo
from experiments.toyoshima_residual_cards.shape import model as shape_model
from experiments.toyoshima_residual_cards.shape import run as shape_run


class ShapeRunBoundaryTests(unittest.TestCase):
    def test_prefix_features_ignore_every_future_suffix_window(self):
        dataset = synthetic.dataset(per_an=1, windows=10, strata=("0",))
        row_index = 0
        row = dataset["rows"][row_index]
        record_id = str(row["record_id"])
        current = int(row["current"])
        x_b = np.array([[1.0, 2.0, 0.25, -0.75, 0.5]])
        d = np.array([[0.1, -0.2]])
        before = shape_run.row_features(
            dataset, np.array([row_index]), x_b, d)
        dataset["states"][record_id]["Z"][current + 1:] = 1e100
        after = shape_run.row_features(
            dataset, np.array([row_index]), x_b, d)
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])

    def test_expected_cell_error_isolated_but_programming_error_propagates(self):
        class OneCellFails:
            def nll(self, features, errors):
                if float(features[0, 0]) < 0.0:
                    raise shape_model.ShapeError(
                        "cell numeric failure", status="synthetic_numeric_failure")
                return np.array([0.75])

        values, statuses, failures = shape_run._score_rows(
            OneCellFails(), np.array([[-1.0], [1.0]]),
            np.zeros((2, 2)), np.array([4, 5]), {})
        self.assertEqual(values, [None, 0.75])
        self.assertEqual(statuses, ["synthetic_numeric_failure", "scored"])
        self.assertEqual(failures[0]["index"], 4)

        class ProgrammingError:
            def nll(self, features, errors):
                raise TypeError("unexpected programmer error")

        with self.assertRaises(TypeError):
            shape_run._score_rows(
                ProgrammingError(), np.ones((1, 1)), np.zeros((1, 2)),
                np.array([0]), {})

    def test_one_missing_registered_cell_makes_full_contrast_unavailable(self):
        rows = [
            {"index": 0, "record_id": "r0", "nll_X0": 2.0, "nll_X1": 1.0},
            {"index": 1, "record_id": "r1", "nll_X0": 4.0, "nll_X1": 3.0},
        ]
        weights = {"r0": 0.25, "r1": 0.75}
        complete = shape_run.compute_contrast(rows, weights)
        self.assertEqual(complete["value"], -1.0)
        rows[1]["nll_X1"] = None
        incomplete = shape_run.compute_contrast(rows, weights)
        self.assertIsNone(incomplete["value"])
        self.assertEqual(incomplete["status"], "unavailable")
        self.assertEqual(incomplete["weight_sum"], 1.0)
        self.assertEqual(incomplete["missing_rows"], 1)
        self.assertIsNone(shape_run.per_arm_summary(rows, "X1", weights)["mean"])

    def test_only_typed_outer_provider_failures_are_converted_to_status(self):
        dataset = synthetic.dataset(per_an=7, windows=10, strata=("0",))
        target = synthetic.animals(dataset, "0")[0]
        memo = PolicyMemo(dataset)
        prior = {"results": {"selected_models": []}}

        def typed_provider(*args):
            raise MeanError("synthetic anchor failure", status="anchor_unavailable")

        cells = [{
            "outer_target_animal": target,
            "validation_animal": synthetic.animals(dataset, "0")[1],
            "arm": "X0", "eta": 0.05, "score_status": "scored",
        }]
        selection = {
            "selected": {"X0": {"eta": 0.05}, "X1": {"eta": 0.05}},
            "validations": {}, "scores": {}, "directed_score_cells": cells,
            "failures": [],
        }
        with patch.object(shape_run, "select_eta", return_value=selection) as select:
            result = shape_run.compute_unit(
                dataset, "0", target, prior, memo, {},
                baseline_provider=typed_provider)
        select.assert_called_once()
        self.assertEqual(result["directed_score_cells"], cells)
        self.assertEqual(result["status"], "unavailable_anchor_unavailable")
        self.assertTrue(all(row["m_P"] is None for row in result["rows"]))
        json.dumps(result, allow_nan=False)

        def unexpected_provider(*args):
            raise KeyError("unexpected provider bug")

        with patch.object(shape_run, "select_eta", return_value=selection):
            with self.assertRaises(KeyError):
                shape_run.compute_unit(
                    dataset, "0", target, prior, memo, {},
                    baseline_provider=unexpected_provider)


if __name__ == "__main__":
    unittest.main()

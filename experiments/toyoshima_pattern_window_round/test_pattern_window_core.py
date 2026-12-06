import unittest

import numpy as np

import pattern_window_core as core


class PatternWindowEdgeTests(unittest.TestCase):
    def test_future_window_excludes_origin_includes_last_frame_and_preserves_zero_sd(self):
        scores = np.array(
            [
                [0.0, 7.0, 0.0],
                [100.0, 7.0, 1.0],
                [2.0, 7.0, 2.0],
                [3.0, 7.0, 3.0],
                [4.0, 7.0, 4.0],
                [10.0, 7.0, 5.0],
            ],
            dtype=np.float64,
        )
        target = core.window_summary_targets(scores, np.array([1]), horizon=3)[0]
        self.assertEqual(target[0], 3.0)
        self.assertAlmostEqual(target[3], np.sqrt(2.0 / 3.0), places=15)
        self.assertEqual(target[1], 7.0)
        self.assertEqual(target[4], 0.0)
        self.assertEqual(target[2], 3.0)

    def test_stage_origins_are_contained_and_cycle_attribution_is_half_open(self):
        edges = np.array([10, 20, 30, 40], dtype=np.int64)
        origins = core.legal_origins(edges, cycle_start=1, cycle_stop=2, horizon=3, lag_max=25)
        np.testing.assert_array_equal(origins, np.array([25, 26], dtype=np.int64))
        self.assertTrue(np.all(origins >= max(edges[1], 25)))
        self.assertTrue(np.all(origins >= edges[1]))
        self.assertTrue(np.all(origins < edges[2]))
        self.assertTrue(np.all(origins + 3 < edges[2]))
        self.assertNotIn(19, origins)
        np.testing.assert_array_equal(
            core.origin_cycle_ids(np.array([19, 20, 29, 30]), edges),
            np.array([0, 1, 1, 2], dtype=np.int64),
        )

    def test_feature_scaler_is_invariant_to_later_rows(self):
        features = np.array(
            [[1.0, 10.0], [3.0, 20.0], [100.0, -300.0], [200.0, 900.0]],
            dtype=np.float64,
        )
        fit_rows = np.array([0, 1], dtype=np.int64)
        mean_before, scale_before = core.fit_feature_transform(features, fit_rows)
        perturbed = features.copy()
        perturbed[2:] = np.array([[-1e12, 1e15], [1e12, -1e15]])
        mean_after, scale_after = core.fit_feature_transform(perturbed, fit_rows)
        np.testing.assert_array_equal(mean_before, mean_after)
        np.testing.assert_array_equal(scale_before, scale_after)


if __name__ == "__main__":
    unittest.main()

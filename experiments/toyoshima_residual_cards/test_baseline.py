"""Permanent regressions for the shared baseline P-policy layer.

Only real consumer behaviour is asserted: source animal isolation in the inner
cross-fit, the out-of-fold guarantee that a target animal's own labels never
enter its baseline, cache-vs-recompute numeric identity, the exact full-P
conditional mean against independent hand mathematics, and the minimal donor
bounds.  No source pins, live counts or mock echoes.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

from experiments.toyoshima_residual_cards import baseline, synthetic
from experiments.toyoshima_mode_transition_round import density as old_density


def _pool(dataset: dict, size: int) -> list[str]:
    return synthetic.animals(dataset, "0")[:size]


class SourceIsolationTest(unittest.TestCase):
    def test_policy_fit_ignores_labels_of_an_excluded_animal(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=8)
        pool = _pool(dataset, 4)
        excluded = synthetic.animals(dataset, "0")[4]
        before = baseline.select(dataset, "0", pool)
        self.assertEqual(before["status"], "ok")
        synthetic.set_animal_targets(dataset, excluded, 1.0e6)
        after = baseline.select(dataset, "0", pool)
        self.assertEqual(after["status"], "ok")
        self.assertEqual(before["selected"], after["selected"])
        self.assertEqual(
            before["model"].to_json_dict(), after["model"].to_json_dict())

    def test_oof_baseline_for_an_animal_ignores_its_own_labels(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=8)
        animals = synthetic.animals(dataset, "0")
        target = animals[2]
        before = baseline.oof_baseline(dataset, "0", animals)
        self.assertTrue(before["complete"], before["failures"])
        synthetic.set_animal_targets(dataset, target, 1.0e6)
        after = baseline.oof_baseline(dataset, "0", animals)
        self.assertTrue(after["complete"], after["failures"])
        own_before = before["animals"][target]
        own_after = after["animals"][target]
        np.testing.assert_array_equal(own_before["indices"], own_after["indices"])
        np.testing.assert_array_equal(own_before["X_b"], own_after["X_b"])
        np.testing.assert_array_equal(own_before["full_mean"], own_after["full_mean"])
        other_changed = any(
            not np.array_equal(before["animals"][animal]["full_mean"],
                               after["animals"][animal]["full_mean"])
            for animal in animals if animal != target
        )
        self.assertTrue(other_changed)


class FullConditionalMeanTest(unittest.TestCase):
    """Independent hand mathematics for ``full_mean`` with a non-zero shift."""

    def _hand_model(self) -> old_density.ConditionalGMM:
        input_scaler = old_density.WeightedScaler(mean=np.zeros(5), scale=np.ones(5))
        output_scaler = old_density.WeightedScaler(mean=np.zeros(2), scale=np.ones(2))
        means = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -3.0],
        ])
        covariances = np.stack([
            np.diag(np.array([0.5] * 5 + [1.0, 1.0])),
            np.diag(np.array([2.0] * 5 + [1.0, 1.0])),
        ])
        return old_density.ConditionalGMM(
            mixture_weights=np.array([0.5, 0.5]),
            joint_means=means,
            joint_covariances=covariances,
            input_scaler=input_scaler,
            output_scaler=output_scaler,
            eta=0.25,
            diagnostics={},
        )

    def test_full_mean_adds_the_raw_shift_and_the_model_mean(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=8)
        tables = dataset["tables"]
        pool = _pool(dataset, 4)
        records = baseline.old_data.pool_records(tables, "0", pool)
        weights = baseline.old_data.source_weights(tables, records)
        record_weights = np.array(
            [weights["record_weight"][record] for record in records], dtype=np.float64)
        record_weights = record_weights / record_weights.sum()
        nuisance = baseline.old_background.fit_background(
            [dataset["states"][record]["Z"] for record in records], record_weights)
        rho, eta = 0.5, 0.25
        policy = {"model": self._hand_model(), "nuisance": nuisance,
                  "selected": (rho, eta)}
        outside = synthetic.animals(dataset, "0")[4]
        entry = baseline.predict_rows(dataset, "0", outside, policy)

        X = entry["X_b"]
        # Two components share an isotropic X covariance per component and have
        # zero X-Y cross covariance, so the responsibilities depend on ||X||
        # alone and E[Y|X] = r0 * [1, 2] + r1 * [-1, -3] exactly.
        squared = np.sum(X * X, axis=1)
        logs = np.stack([
            np.log(0.5) - 0.5 * (5.0 * np.log(2.0 * np.pi * 0.5) + squared / 0.5),
            np.log(0.5) - 0.5 * (5.0 * np.log(2.0 * np.pi * 2.0) + squared / 2.0),
        ], axis=1)
        logs -= logs.max(axis=1, keepdims=True)
        weights_rows = np.exp(logs)
        weights_rows /= weights_rows.sum(axis=1, keepdims=True)
        component_means = np.array([[1.0, 2.0], [-1.0, -3.0]])
        model_mean = weights_rows @ component_means
        expected = entry["g"] + rho * entry["d"] + model_mean
        np.testing.assert_allclose(entry["full_mean"], expected,
                                   rtol=0.0, atol=1e-10)


class CacheNumericTest(unittest.TestCase):
    def test_cached_forecast_is_identical_to_the_recomputed_one(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=8)
        pool = _pool(dataset, 4)
        outside = synthetic.animals(dataset, "0")[4]
        with tempfile.TemporaryDirectory(prefix="residual_cards_forecast_") as tmp:
            base = Path(tmp)
            cache = baseline.CompositeCache(
                root=base / "fits", legacy_root=base / "legacy")
            first_policy = baseline.select(dataset, "0", pool, cache)
            first = baseline.predict_rows(dataset, "0", outside, first_policy)
            second_policy = baseline.select(dataset, "0", pool, cache)
            second = baseline.predict_rows(dataset, "0", outside, second_policy)
            hits = cache.stats["new"]
        self.assertGreater(hits, 0)
        self.assertEqual(first_policy["selected"], second_policy["selected"])
        for name in ("indices", "X_b", "Y", "d", "g", "rho", "full_mean",
                     "target_available"):
            np.testing.assert_array_equal(first[name], second[name])


class MinimalSupportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dataset = synthetic.dataset(per_an=5, windows=8)

    def test_policy_needs_four_source_animals(self) -> None:
        with self.assertRaises(baseline.BaselineError) as raised:
            baseline.select(self.dataset, "0", _pool(self.dataset, 3))
        self.assertEqual(raised.exception.status, "baseline_pool_too_small")

    def test_oof_needs_five_pool_animals(self) -> None:
        with self.assertRaises(baseline.BaselineError) as raised:
            baseline.oof_baseline(self.dataset, "0", _pool(self.dataset, 4))
        self.assertEqual(raised.exception.status, "oof_pool_too_small")

    def test_inner_fit_needs_three_animals_for_two_g_donors(self) -> None:
        with self.assertRaises(baseline.BaselineError) as raised:
            baseline.fit_pool(self.dataset, "0", _pool(self.dataset, 2))
        self.assertEqual(raised.exception.status, "inner_fit_pool_too_small")

    def test_missing_label_makes_selection_unavailable(self) -> None:
        pool = _pool(self.dataset, 4)
        synthetic.mark_missing_target(self.dataset, pool[0])
        record = baseline.select(self.dataset, "0", pool)
        self.assertEqual(record["status"], baseline.old_data.STATUS_INNER_CV_FAILURE)
        self.assertIsNone(record["model"])
        self.assertEqual(record["selection"]["candidates"], {})


class ErrorDisciplineTest(unittest.TestCase):
    def test_programming_errors_are_not_converted_to_statuses(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=8)
        outside = synthetic.animals(dataset, "0")[4]
        with self.assertRaises(KeyError):
            baseline.predict_rows(dataset, "0", outside, {"model": None})

    def test_expected_numeric_failures_keep_their_own_type(self) -> None:
        dataset = synthetic.dataset(per_an=5, windows=8)
        outside = synthetic.animals(dataset, "0")[4]
        policy = {"model": None, "nuisance": None, "selected": (0.0, 0.25)}
        with self.assertRaises(baseline.old_background.BackgroundError):
            baseline.predict_rows(dataset, "0", outside, policy)


if __name__ == "__main__":
    unittest.main()

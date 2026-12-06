"""Synthetic analytic/geometry tests for Card 3. No cohort data are loaded."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.toyoshima_temporal_order_round import card1, card3


def _state(value, j: int) -> dict:
    return {"raw": tuple(float(v) for v in value), "j": j}


def _triple_traces() -> dict[tuple[str, str], tuple[dict, ...]]:
    return {
        ("10", "ASEL"): tuple(_state((0.1 * j, -0.2 * j, 0.3 * j), j) for j in range(3)),
        ("11", "ASEL"): tuple(_state((0.2 * j, 0.1 * j, -0.1 * j), j) for j in range(5)),
        ("12", "ASEL"): tuple(_state((-0.1 * j, 0.3 * j, 0.2 * j), j) for j in range(4)),
        ("13", "ASEL"): tuple(_state((0.4 * j, -0.1 * j, 0.2 * j), j) for j in range(5)),
    }


class GenericRidgeAnalytic(unittest.TestCase):
    def test_six_input_weighted_ridge_matches_normal_equations_and_shrinks(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(size=(24, 6))
        coefficients = np.array(
            [
                [0.8, -0.3, 0.2, 0.1, 0.0, -0.4],
                [0.1, 0.5, -0.2, 0.3, 0.4, 0.0],
                [-0.2, 0.1, 0.6, -0.1, 0.2, 0.3],
            ]
        )
        intercept = np.array([0.05, -0.02, 0.01])
        response = intercept + x @ coefficients.T
        weights = rng.uniform(0.2, 1.0, size=24)
        weights = weights / weights.sum()
        lam = 0.5

        design = np.column_stack([np.ones(24), x])
        penalty = np.zeros((7, 7))
        penalty[1:, 1:] = np.eye(6)
        weighted = design.T @ (weights[:, None] * design)
        oracle = np.linalg.solve(weighted + lam * penalty, design.T @ (weights[:, None] * response))

        fit = card3.fit_generic_ridge(x, response, weights, lam)
        self.assertEqual(fit["status"], "ok")
        self.assertEqual(fit["input_dimension"], 6)
        self.assertTrue(np.allclose(np.asarray(fit["B"]), oracle, atol=1e-12))
        self.assertFalse(np.allclose(np.asarray(fit["A"]), coefficients, atol=1e-3))

        unpenalized = card3.fit_generic_ridge(x, response, weights, 0.0)
        self.assertTrue(np.allclose(np.asarray(unpenalized["A"]), coefficients, atol=1e-10))
        self.assertGreater(np.max(np.abs(np.asarray(fit["A"]) - np.asarray(unpenalized["A"]))), 1e-3)

        prediction = np.asarray(card3.predict_generic(fit, x[0]))
        expected = oracle[0] + oracle[1:].T @ x[0]
        self.assertTrue(np.allclose(prediction, expected, atol=1e-12))


class TripleWeightsAndUnion(unittest.TestCase):
    def test_triple_weights_union_and_animal_exclusion(self) -> None:
        traces = _triple_traces()
        donors = {"2": ("10", "11"), "3": ("12",)}
        catalog = card3.triple_catalog(donors, "ASEL", traces)
        self.assertEqual(catalog["status"], "ok")
        self.assertEqual(catalog["D"], 2)
        self.assertEqual(catalog["R"], {"2": 2, "3": 1})
        self.assertEqual(catalog["triple_row_count"], (3 - 2) + (5 - 2) + (4 - 2))
        donor_count = len(donors)
        for donor, records in donors.items():
            record_weight = 1.0 / (donor_count * len(records))
            for record_id in records:
                length = len(traces[(record_id, "ASEL")])
                record = next(row for row in catalog["records"] if row["record_id"] == record_id)
                self.assertEqual(record["triple_count"], length - 2)
                self.assertAlmostEqual(record["record_weight"], record_weight, places=15)
                self.assertAlmostEqual(record["triple_weight"], record_weight / (length - 2), places=15)

        rows = catalog["rows"]
        self.assertAlmostEqual(sum(row["weight"] for row in rows), 1.0, places=14)
        for record_id in ("10", "11", "12"):
            states = traces[(record_id, "ASEL")]
            first_rows = [row for row in rows if row["record_id"] == record_id and row["j"] == 1]
            self.assertEqual(len(first_rows), 1)
            self.assertEqual(first_rows[0]["previous_raw"], tuple(states[0]["raw"]))

        source = card3.triple_source(donors, "ASEL", traces)
        self.assertEqual(source["status"], "ok")
        self.assertEqual(source["moments"]["status"], "ok")
        self.assertAlmostEqual(source["block_weight_sum"], 1.0, places=14)
        samples = []
        sample_weights = []
        for donor, records in donors.items():
            record_weight = 1.0 / (donor_count * len(records))
            for record_id in records:
                values = traces[(record_id, "ASEL")]
                block_weight = record_weight / len(values)
                samples.extend(np.asarray(row["raw"], dtype=float) for row in values)
                sample_weights.extend([block_weight] * len(values))
        matrix = np.asarray(samples)
        weight = np.asarray(sample_weights)
        expected_mean = np.sum(matrix * weight[:, None], axis=0) / weight.sum()
        expected_variance = np.sum(weight[:, None] * (matrix - expected_mean) ** 2, axis=0) / weight.sum()
        self.assertTrue(np.allclose(source["moments"]["mean"], expected_mean, atol=1e-14))
        self.assertTrue(np.allclose(source["moments"]["scale"], np.sqrt(expected_variance), atol=1e-14))

        context = card1.Context(
            protocol={},
            cache={},
            card3={},
            plan={},
            traces=traces,
            cohort_records={("1", 0): ("13",), ("2", 0): ("10", "11"), ("3", 0): ("12",)},
            old_folds={},
        )
        donors_from_context = card1.donor_records(context, {"animal": "1", "AN": 0, "neuron": "ASEL"})
        self.assertEqual(donors_from_context, {"2": ("10", "11"), "3": ("12",)})


class SymmetricAndOrthogonalGeometry(unittest.TestCase):
    def test_mean_is_swap_invariant_and_ordered_transform_is_orthogonal(self) -> None:
        rng = np.random.default_rng(12)
        previous = rng.normal(size=3)
        current = rng.normal(size=3)
        moments = {"status": "ok", "mean": (0.0, 0.0, 0.0), "scale": (1.0, 1.0, 1.0)}
        forward_row = {"previous_raw": tuple(previous), "current_raw": tuple(current), "target_raw": (0.0, 0.0, 0.0)}
        swap_row = {"previous_raw": tuple(current), "current_raw": tuple(previous), "target_raw": (0.0, 0.0, 0.0)}
        self.assertTrue(np.allclose(card3.features(forward_row, moments, "M"), card3.features(swap_row, moments, "M"), atol=1e-14))

        ordered = np.asarray(card3.features(forward_row, moments, "O"))
        raw = np.concatenate([current, previous])
        self.assertAlmostEqual(float(np.linalg.norm(ordered)), float(np.linalg.norm(raw)), places=13)

        other_previous = rng.normal(size=3)
        other_current = rng.normal(size=3)
        other_row = {"previous_raw": tuple(other_previous), "current_raw": tuple(other_current), "target_raw": (0.0, 0.0, 0.0)}
        other_ordered = np.asarray(card3.features(other_row, moments, "O"))
        other_raw = np.concatenate([other_current, other_previous])
        self.assertAlmostEqual(float(ordered @ other_ordered), float(raw @ other_raw), places=13)


class DeclarativeCoordinates(unittest.TestCase):
    def test_model_rows_are_in_declared_standardized_coordinates(self) -> None:
        mean = np.array([2.0, -1.0, 0.5])
        scale = np.array([0.5, 2.0, 1.0])
        moments = {"status": "ok", "mean": tuple(mean), "scale": tuple(scale), "n_blocks": 9}
        traces = {}
        for donor in (2, 3, 4):
            record = f"{donor}0"
            states = []
            for j in range(5):
                states.append({"raw": tuple(mean + np.array([0.1 * j + 0.03 * donor, -0.07 * j + 0.02 * donor, 0.05 * j - 0.01 * donor])), "j": j})
            traces[(record, "ASEL")] = tuple(states)
        donors = {"2": ("20",), "3": ("30",), "4": ("40",)}
        catalog = card3.triple_catalog(donors, "ASEL", traces)
        self.assertEqual(catalog["status"], "ok")

        def oracle(features, targets, weights, lam=0.5):
            design = np.column_stack([np.ones(len(features)), np.asarray(features)])
            penalty = np.zeros((design.shape[1], design.shape[1]))
            penalty[1:, 1:] = np.eye(design.shape[1] - 1)
            weighted = design.T @ (weights[:, None] * design)
            return np.linalg.solve(weighted + lam * penalty, design.T @ (weights[:, None] * np.asarray(targets)))

        differences = {}
        for model in ("C", "M", "O"):
            rows = catalog["rows"]
            weights = np.array([row["weight"] for row in rows])
            true_features = []
            targets = []
            for row in rows:
                states = traces[(row["record_id"], "ASEL")]
                previous = np.asarray(states[row["j"] - 1]["raw"])
                current = np.asarray(states[row["j"]]["raw"])
                target = np.asarray(states[row["j"] + 1]["raw"])
                previous_z = (previous - mean) / scale
                current_z = (current - mean) / scale
                target_z = (target - mean) / scale
                mean_z = (current_z + previous_z) / np.sqrt(2.0)
                difference_z = (current_z - previous_z) / np.sqrt(2.0)
                if model == "C":
                    true_features.append(current_z)
                elif model == "M":
                    true_features.append(mean_z)
                else:
                    true_features.append(np.concatenate([mean_z, difference_z]))
                targets.append(target_z)
            coefficients = oracle(true_features, targets, weights)
            fit = card3.fit_model(rows, moments, model, 0.5)
            self.assertEqual(fit["status"], "ok")
            max_difference = 0.0
            for feature in true_features:
                expected = coefficients[0] + coefficients[1:].T @ np.asarray(feature)
                prediction = np.asarray(card3.predict_generic(fit, feature))
                max_difference = max(max_difference, float(np.max(np.abs(prediction - expected))))
            differences[model] = max_difference
        self.assertLess(differences["C"], 1e-10, f"C positive control should use declared coordinates: {differences}")
        self.assertLess(differences["M"], 1e-10, f"M must be centered at sqrt(2)*mu: {differences}")
        self.assertLess(differences["O"], 1e-10, f"O mean/difference must use declared coordinates: {differences}")


class ConstantValidationSupport(unittest.TestCase):
    def test_constant_validation_trace_keeps_full_risk_grid(self) -> None:
        traces = {}
        for animal, record in (("2", "20"), ("3", "30"), ("4", "40")):
            traces[(record, "ASEL")] = tuple(
                {"raw": (0.2 * j + 0.1 * int(animal), -0.1 * j + 0.05 * int(animal), 0.3 * j - 0.02 * int(animal)), "j": j}
                for j in range(3)
            )
        traces[("50", "ASEL")] = tuple({"raw": (0.25, -0.15, 0.35), "j": j} for j in range(3))
        donors = {"2": ("20",), "3": ("30",), "4": ("40",), "5": ("50",)}
        training = {donor: records for donor, records in donors.items() if donor != "5"}
        training_source = card3.triple_source(training, "ASEL", traces)
        self.assertEqual(training_source["status"], "ok")
        self.assertEqual(training_source["moments"]["status"], "ok")
        constant_catalog = card3.triple_catalog({"5": ("50",)}, "ASEL", traces)
        self.assertEqual(constant_catalog["status"], "ok")
        self.assertEqual(len(constant_catalog["rows"]), 1)
        moments = training_source["moments"]

        for model in ("C", "M", "O"):
            with self.subTest(model=model):
                cv = card3.inner_cv_model(donors, "ASEL", traces, model)
                self.assertEqual(cv["status"], "selected", cv)
                self.assertEqual(len(cv["mean_loss"]), 6)
                self.assertTrue(all(value is not None and np.isfinite(value) for value in cv["mean_loss"].values()))
                self.assertTrue(all(cv["animal_losses"]["5"][key] is not None and np.isfinite(cv["animal_losses"]["5"][key]) for key in cv["mean_loss"]))

                fit = card3.fit_model(training_source["rows"], moments, model, 1.0)
                row = constant_catalog["rows"][0]
                previous = (np.asarray(row["previous_raw"]) - np.asarray(moments["mean"])) / np.asarray(moments["scale"])
                current = (np.asarray(row["current_raw"]) - np.asarray(moments["mean"])) / np.asarray(moments["scale"])
                target = (np.asarray(row["target_raw"]) - np.asarray(moments["mean"])) / np.asarray(moments["scale"])
                mean_z = (current + previous) / np.sqrt(2.0)
                difference_z = (current - previous) / np.sqrt(2.0)
                if model == "C":
                    oracle_features = current
                elif model == "M":
                    oracle_features = mean_z
                else:
                    oracle_features = np.concatenate([mean_z, difference_z])
                prediction = np.asarray(card3.predict_generic(fit, oracle_features))
                oracle_risk = float(np.sum((prediction - target) ** 2) / 3.0)
                self.assertAlmostEqual(cv["animal_losses"]["5"]["1.0"], oracle_risk, places=12)


if __name__ == "__main__":
    unittest.main()

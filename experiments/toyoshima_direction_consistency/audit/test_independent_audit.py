import sys
sys.dont_write_bytecode = True

import unittest
from fractions import Fraction

from experiments.toyoshima_direction_consistency.audit import independent_audit as audit


class IndependentMathEdgeTests(unittest.TestCase):
    def test_exact_zero_path_skips_undefined_successor(self):
        left = audit.Matrix([(Fraction(1), Fraction(0), Fraction(0)), None, None])
        right = audit.Matrix([(Fraction(1), Fraction(0), Fraction(0)), None, None])
        product = audit.compose(left, right)
        self.assertEqual(product.statuses[0], "defined")
        self.assertEqual(product.rows[0], (Fraction(1), Fraction(0), Fraction(0)))

    def test_positive_path_to_undefined_successor_invalidates_whole_row(self):
        left = audit.Matrix([(Fraction(1, 2), Fraction(1, 2), Fraction(0)), None, None])
        right = audit.Matrix([(Fraction(1), Fraction(0), Fraction(0)), None, None])
        product = audit.compose(left, right)
        self.assertEqual(product.statuses[0], "undefined_path")
        self.assertIsNone(product.rows[0])
        self.assertEqual(len(product.reasons[0]), 1)

    def test_noncommuting_kernels_keep_chronological_order(self):
        early = audit.Matrix([
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(1, 2), Fraction(1, 2), Fraction(0)),
            None,
        ])
        late = audit.Matrix([
            (Fraction(1, 2), Fraction(1, 2), Fraction(0)),
            (Fraction(0), Fraction(1), Fraction(0)),
            None,
        ])
        early_then_late = audit.compose(early, late)
        late_then_early = audit.compose(late, early)
        self.assertNotEqual(early_then_late.rows[0], late_then_early.rows[0])
        self.assertEqual(early_then_late.rows[0], (Fraction(1, 2), Fraction(1, 2), Fraction(0)))
        self.assertEqual(late_then_early.rows[0], (Fraction(3, 4), Fraction(1, 4), Fraction(0)))

    def test_two_unsupported_tv_rows_are_undefined_not_equal(self):
        left = audit.Matrix([None, None, None], ["undefined_zero_conditioning_mass"] * 3)
        right = audit.Matrix([None, None, None], ["undefined_zero_conditioning_mass"] * 3)
        result = audit.source_query_tv(left, right, 0)
        self.assertEqual(result["status"], "undefined_forecast_row")
        self.assertIsNone(result["tv"])
        self.assertIsNone(audit.total_variation(None, None))

    def test_integer_lcm_weights_equal_animals_not_records(self):
        donor_records = [
            ("A", [(-1, -1, -1)]),
            ("B", [(-1, 1, 1), (1, -1, -1)]),
        ]
        scale = audit.integer_lcm([len(records) for _, records in donor_records])
        denominator = len(donor_records) * scale
        joint = [[[Fraction(0) for _ in audit.CLASSES] for _ in audit.CLASSES] for _ in audit.CLASSES]
        for _animal, records in donor_records:
            integer_weight = scale // len(records)
            for s0, s1, s2 in records:
                i, j, k = map(audit.cindex, (s0, s1, s2))
                joint[i][j][k] += Fraction(integer_weight, denominator)
        k01, _k12, _k02 = audit.kernels_from_joint(joint)
        self.assertEqual(k01.rows[audit.cindex(-1)][audit.cindex(-1)], Fraction(2, 3))
        self.assertEqual(k01.rows[audit.cindex(-1)][audit.cindex(1)], Fraction(1, 3))

    def test_target_animal_is_held_out_across_an(self):
        target = {"record_id": "1", "animal": "A", "anesthesia": 0, "neuron": "ASEL",
                  "status": "supported", "reasons": [], "states": {"S0": -1, "S1": 0, "S2": 1}}
        target_other_an = {"record_id": "2", "animal": "A", "anesthesia": 1, "neuron": "ASEL",
                           "status": "supported", "reasons": [], "states": {"S0": 1, "S1": 0, "S2": -1}}
        donor = {"record_id": "3", "animal": "B", "anesthesia": 0, "neuron": "ASEL",
                 "status": "supported", "reasons": [], "states": {"S0": -1, "S1": 1, "S2": 1}}
        unit = {"unit_id": "A:AN0:ASEL", "animal": "A", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["1"]}
        fold, _matrices, _marginals = audit.build_fold(
            unit, True, {("1", "ASEL"): target, ("3", "ASEL"): donor},
            {("A", 0): ["1"], ("A", 1): ["2"], ("B", 0): ["3"]},
            {0: ["A", "B"], 1: ["A"]}, {"A": ["1", "2"], "B": ["3"]},
        )
        self.assertEqual(fold["heldout_record_ids_across_AN"], ["1", "2"])
        self.assertNotIn("A", fold["eligible_source_animals"])
        self.assertTrue(all(row["animal"] != "A" for row in fold["source_contributions"]))

    def test_unit_contrast_does_not_partially_renormalize_repeats(self):
        def forecast(value):
            return {"brier": None if value is None else audit.rational(Fraction(value))}
        rows = {}
        for rid, left in (("1", 1), ("2", None)):
            forecasts = {name: forecast(1) for name in audit.FORECASTS}
            forecasts["early_on_late"] = forecast(left)
            forecasts["late_direct"] = forecast(2)
            tv = audit.rational(Fraction(1)) if left is not None else None
            rows[(rid, "ASEL")] = {
                "target_status": "supported", "forecasts": forecasts,
                "target_query_tv": {
                    "time_transport": {"tv": tv},
                    "stage_composition": {"tv": audit.rational(Fraction(1))},
                    "late_square": {"tv": audit.rational(Fraction(1))},
                },
            }
        unit = {"unit_id": "A:AN0:ASEL", "animal": "A", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["1", "2"]}
        result = audit.summarize_unit(unit, rows, True)
        self.assertEqual(result["contrasts"]["time_transport"]["status"], "undefined_forecast")
        self.assertIsNone(result["contrasts"]["time_transport"]["delta_mean"])
        self.assertEqual(result["forecast_scores"]["late_direct"]["status"], "defined")

    def test_source_singleton_is_distinct_from_rare_target_brier_two(self):
        target = {"triple_id": "r1:ASEL", "record_id": "r1", "animal": "A",
                  "anesthesia": 0, "neuron": "ASEL", "status": "supported",
                  "reasons": [], "states": {"S0": -1, "S1": 0, "S2": -1}}
        donor = {"triple_id": "r2:ASEL", "record_id": "r2", "animal": "B",
                 "anesthesia": 0, "neuron": "ASEL", "status": "supported",
                 "reasons": [], "states": {"S0": -1, "S1": 1, "S2": 1}}
        unit = {"unit_id": "A:AN0:ASEL", "animal": "A", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["r1"]}
        fold, matrices, marginals = audit.build_fold(
            unit, True, {("r1", "ASEL"): target, ("r2", "ASEL"): donor},
            {("A", 0): ["r1"], ("B", 0): ["r2"]}, {0: ["A", "B"], 1: []},
            {"A": ["r1"], "B": ["r2"]},
        )
        self.assertEqual(fold["source_future_supported_classes"], [1])
        self.assertTrue(fold["source_future_singleton"])
        forecasts = audit.build_forecasts(target, matrices, marginals, True)
        self.assertEqual(forecasts["future_prior"]["brier"]["exact"], "2")
        unit_summary = {
            **unit, "requested": True, "status": "supported",
            "forecast_scores": {"future_prior": {
                "status": "defined", "score_mean": forecasts["future_prior"]["brier"],
            }},
        }
        assessment = audit.target_endpoint_assessment(0, "ASEL", [unit_summary], [target])
        self.assertFalse(assessment["observed_late_ceiling"])
        self.assertEqual(assessment["classification_status"], "not_zero_prior_loss")

    def test_nonempty_complete_observed_domain_can_be_ceiling_without_fixed_n_coverage(self):
        targets = {f"u{i}": [1, 1] for i in range(7)}
        losses = {f"u{i}": Fraction(0) for i in range(7)}
        self.assertTrue(audit.observed_endpoint_zero_prior_ceiling(targets, losses))
        self.assertFalse(audit.observed_endpoint_zero_prior_ceiling({}, {}))
        self.assertFalse(audit.observed_endpoint_zero_prior_ceiling(
            {"u1": [1]}, {"u1": None}
        ))
        self.assertFalse(audit.observed_endpoint_zero_prior_ceiling(
            {"u1": [1, None]}, {"u1": Fraction(0)}
        ))


    def test_composed_and_squared_s2_forecasts_ignore_target_s1(self):
        early = audit.Matrix([
            (Fraction(0), Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0)),
        ])
        late = audit.Matrix([
            (Fraction(0), Fraction(0), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(1), Fraction(0)),
        ])
        matrices = {
            "K01": early, "K12": late, "K02": audit.compose(early, late),
            "stage_composed": audit.compose(early, late),
            "late_squared": audit.compose(late, late),
        }
        marginals = (
            (Fraction(1, 3),) * 3,
            (Fraction(1, 3),) * 3,
            (Fraction(1, 3),) * 3,
        )
        triple = {"status": "supported", "states": {"S0": -1, "S1": 0, "S2": 1}}
        original = audit.build_forecasts(triple, matrices, marginals, True)
        triple["states"]["S1"] = 1
        changed_intermediate = audit.build_forecasts(triple, matrices, marginals, True)
        for forecast in ("stage_composed", "late_squared", "long_direct"):
            self.assertEqual(original[forecast], changed_intermediate[forecast])

    def test_target_query_tv_is_record_first_not_tv_of_average_vectors(self):
        left = [(Fraction(1), Fraction(0), Fraction(0)), (Fraction(0), Fraction(1), Fraction(0))]
        right = [(Fraction(0), Fraction(1), Fraction(0)), (Fraction(1), Fraction(0), Fraction(0))]
        per_record_mean = sum(audit.total_variation(a, b) for a, b in zip(left, right)) / 2
        average_left = tuple(sum(row[i] for row in left) / 2 for i in range(3))
        average_right = tuple(sum(row[i] for row in right) / 2 for i in range(3))
        self.assertEqual(per_record_mean, Fraction(1))
        self.assertEqual(audit.total_variation(average_left, average_right), Fraction(0))

        records = {}
        for record_id in ("r1", "r2"):
            forecasts = {
                name: {"brier": audit.rational(Fraction(1, 2))}
                for name in audit.FORECASTS
            }
            tv = audit.rational(Fraction(1))
            records[(record_id, "ASEL")] = {
                "target_status": "supported", "forecasts": forecasts,
                "target_query_tv": {
                    name: {"tv": tv}
                    for name in ("time_transport", "stage_composition", "late_square")
                },
            }
        unit = {"unit_id": "A:AN0:ASEL", "animal": "A", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["r1", "r2"]}
        summary = audit.summarize_unit(unit, records, True)
        self.assertEqual(summary["contrasts"]["time_transport"]["tv_mean"]["exact"], "1")


if __name__ == "__main__":
    unittest.main()

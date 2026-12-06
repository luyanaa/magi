import unittest
from fractions import Fraction

import run_experiment as exp


def as_matrix(rows, statuses=None):
    if statuses is None:
        statuses = ["defined" if row is not None else "undefined_zero_conditioning_mass" for row in rows]
    reasons = [[] if row is not None else [status] for row, status in zip(rows, statuses)]
    return exp.Matrix(rows, statuses, reasons)


def zero_joint():
    return [[[Fraction(0) for _ in exp.CLASSES] for _ in exp.CLASSES] for _ in exp.CLASSES]


def triple(record_id, animal, anesthesia, states, status="supported", reasons=None):
    return {
        "triple_id": f"{record_id}:ASEL", "record_id": record_id, "animal": animal,
        "anesthesia": anesthesia, "neuron": "ASEL", "status": status,
        "reasons": reasons or [], "states": states,
    }


def fake_record(record_id, query_state, left_score, right_score, right_defined=True):
    forecasts = {
        name: {"status": "defined", "brier": exp.rational(Fraction(0))}
        for name in exp.FORECAST_NAMES
    }
    forecasts["early_on_late"]["brier"] = exp.rational(Fraction(left_score))
    forecasts["late_direct"]["brier"] = (
        exp.rational(Fraction(right_score)) if right_defined else None
    )
    if not right_defined:
        forecasts["late_direct"]["status"] = "undefined_path"
    return {
        "triple_id": f"{record_id}:ASEL", "record_id": record_id, "animal": "1",
        "anesthesia": 0, "neuron": "ASEL", "requested": True,
        "target_status": "supported", "states": {"S0": -1, "S1": query_state, "S2": 1},
        "forecasts": forecasts,
        "target_query_tv": {
            "time_transport": exp.tv_row(
                as_matrix([
                    (Fraction(1), Fraction(0), Fraction(0)), None,
                    (Fraction(0), Fraction(1), Fraction(0)),
                ], ["defined", "undefined_zero_conditioning_mass", "defined"]),
                as_matrix([
                    (Fraction(0), Fraction(1), Fraction(0)), None,
                    (Fraction(1), Fraction(0), Fraction(0)),
                ], ["defined", "undefined_zero_conditioning_mass", "defined"]),
                query_state,
            ),
            "stage_composition": {"query_state": -1, "status": "defined", "reasons": [], "tv": exp.rational(Fraction(0))},
            "late_square": {"query_state": -1, "status": "defined", "reasons": [], "tv": exp.rational(Fraction(0))},
        },
    }


class KernelAndScoringEdges(unittest.TestCase):
    def test_row_composition_is_chronological_and_noncommutative(self):
        a = as_matrix([
            (Fraction(0), Fraction(1), Fraction(0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            None,
        ], ["defined", "defined", "undefined_zero_conditioning_mass"])
        b = as_matrix([
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(1)),
            None,
        ], ["defined", "defined", "undefined_zero_conditioning_mass"])
        ab = exp.compose(a, b)
        ba = exp.compose(b, a)
        self.assertEqual(ab.rows[0], (Fraction(0), Fraction(0), Fraction(1)))
        self.assertEqual(ba.rows[0], (Fraction(0), Fraction(1), Fraction(0)))
        self.assertNotEqual(ab.rows[0], ba.rows[0])

    def test_zero_and_positive_paths_to_undefined_rows_differ(self):
        right = as_matrix([
            (Fraction(1), Fraction(0), Fraction(0)), None, None,
        ], ["defined", "undefined_zero_conditioning_mass", "undefined_zero_conditioning_mass"])
        zero_path = as_matrix([
            (Fraction(1), Fraction(0), Fraction(0)), None, None,
        ], ["defined", "undefined_zero_conditioning_mass", "undefined_zero_conditioning_mass"])
        positive_path = as_matrix([
            (Fraction(1, 2), Fraction(1, 2), Fraction(0)), None, None,
        ], ["defined", "undefined_zero_conditioning_mass", "undefined_zero_conditioning_mass"])
        self.assertEqual(exp.compose(zero_path, right).rows[0], (Fraction(1), Fraction(0), Fraction(0)))
        path_result = exp.compose(positive_path, right)
        self.assertIsNone(path_result.rows[0])
        self.assertEqual(path_result.statuses[0], "undefined_path")
        self.assertTrue(path_result.reasons[0])
        self.assertEqual(exp.distribution_for(path_result, -1)[0], "undefined_path")
        unsupported_input = exp.compose(
            as_matrix([None, None, None], ["undefined_zero_conditioning_mass"] * 3), right,
        )
        self.assertEqual(unsupported_input.statuses[0], "undefined_input_row")
        self.assertEqual(exp.distribution_for(unsupported_input, -1)[0], "undefined_source_category")
        self.assertEqual(exp.distribution_for(right, 0)[0], "undefined_source_category")

    def test_unsupported_rows_never_become_zero_tv(self):
        undefined = as_matrix([None, None, None], ["undefined_zero_conditioning_mass"] * 3)
        diagnostics = exp.source_tv_json(
            {"K01": undefined, "K12": undefined, "K02": undefined,
             "stage_composed": undefined, "late_squared": undefined}, True,
        )
        for comparison in diagnostics.values():
            self.assertEqual(comparison[1]["state"], 0)
            self.assertEqual(comparison[1]["status"], "undefined_row")
            self.assertIsNone(comparison[1]["tv"])
        query = exp.tv_row(undefined, undefined, 0)
        self.assertEqual(query["status"], "undefined_forecast_row")
        self.assertIsNone(query["tv"])

    def test_unequal_repeat_donors_and_cross_an_heldout_exclusion(self):
        donor_two = {"S0": -1, "S1": 1, "S2": 1}
        donor_four = {"S0": 1, "S1": -1, "S2": -1}
        triples = {
            ("2a", "ASEL"): triple("2a", "2", 0, donor_two),
            ("2b", "ASEL"): triple("2b", "2", 0, donor_two),
            ("3a", "ASEL"): triple("3a", "3", 0, donor_two),
            ("3b", "ASEL"): triple("3b", "3", 0, {"S0": None, "S1": 1, "S2": 1}, "unsupported", ["S0_missing_label"]),
            ("4a", "ASEL"): triple("4a", "4", 0, donor_four),
        }
        unit = {"unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["1a"]}
        records_by_unit = {
            ("1", 0): ["1a"], ("1", 1): ["1b"],
            ("2", 0): ["2a", "2b"], ("3", 0): ["3a", "3b"], ("4", 0): ["4a"],
        }
        animals_by_an = {0: ["1", "2", "3", "4"], 1: ["1"]}
        all_records = {"1": ["1a", "1b"], "2": ["2a", "2b"], "3": ["3a", "3b"], "4": ["4a"]}
        fold, kernels, marginals = exp.build_source_fold(
            unit, True, triples, records_by_unit, animals_by_an, all_records,
        )
        self.assertEqual(fold["heldout_record_ids_across_AN"], ["1a", "1b"])
        self.assertEqual(fold["candidate_source_animals"], ["2", "3", "4"])
        self.assertEqual(fold["eligible_source_animals"], ["2", "4"])
        self.assertEqual(fold["excluded_source_animals"][0]["animal"], "3")
        self.assertEqual([row["weight"]["exact"] for row in fold["source_contributions"]], ["1/4", "1/4", "1/2"])
        self.assertEqual(marginals[2], (Fraction(1, 2), Fraction(0), Fraction(1, 2)))
        self.assertEqual(kernels["K12"].rows[0], (Fraction(1), Fraction(0), Fraction(0)))
        self.assertEqual(kernels["K12"].rows[2], (Fraction(0), Fraction(0), Fraction(1)))
        self.assertEqual(fold["n_source_records"], 3)
        self.assertEqual(fold["source_future_supported_class_count"], 2)
        self.assertFalse(fold["source_future_singleton"])

    def test_repeat_scores_and_tv_are_computed_before_unit_averaging(self):
        unit = {"unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["r1", "r2"]}
        records = [fake_record("r1", -1, 0, 2), fake_record("r2", 1, 2, 0)]
        result = exp.summarize_unit(unit, {(row["record_id"], "ASEL"): row for row in records}, True)
        contrast = result["contrasts"]["time_transport"]
        self.assertEqual(contrast["left_score_mean"]["exact"], "1")
        self.assertEqual(contrast["right_score_mean"]["exact"], "1")
        self.assertEqual(contrast["delta_mean"]["exact"], "0")
        self.assertEqual(contrast["tv_mean"]["exact"], "1")
        left = [(Fraction(1), Fraction(0), Fraction(0)), (Fraction(0), Fraction(1), Fraction(0))]
        right = [(Fraction(0), Fraction(1), Fraction(0)), (Fraction(1), Fraction(0), Fraction(0))]
        mean_left = tuple(sum(row[i] for row in left) / 2 for i in range(3))
        mean_right = tuple(sum(row[i] for row in right) / 2 for i in range(3))
        self.assertEqual(exp.total_variation(mean_left, mean_right), 0)
        self.assertEqual(contrast["tv_mean"]["exact"], "1")

    def test_contrast_requires_complete_pair_but_prior_score_can_survive(self):
        unit = {"unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
                "neuron": "ASEL", "expected_record_ids": ["r1", "r2"]}
        first = fake_record("r1", -1, 0, 2)
        second = fake_record("r2", 1, 2, 0, right_defined=False)
        result = exp.summarize_unit(unit, {("r1", "ASEL"): first, ("r2", "ASEL"): second}, True)
        self.assertEqual(result["contrasts"]["time_transport"]["status"], "undefined_forecast")
        self.assertEqual(result["forecast_scores"]["future_prior"]["status"], "defined")

    def test_constant_future_can_make_composition_and_square_match_nonhomogeneous_early_kernel(self):
        joint = zero_joint()
        joint[0][0][2] = Fraction(1, 2)
        joint[2][2][2] = Fraction(1, 2)
        q0, _q1, q2 = exp.marginal_from_joint(joint)
        k01, k12, k02 = exp.kernels_from_joint(joint)
        stage = exp.compose(k01, k12)
        square = exp.compose(k12, k12)
        self.assertNotEqual(k01.rows[0], k12.rows[0])
        self.assertEqual(sum(value > 0 for value in q2), 1)
        for state_index in (0, 2):
            self.assertEqual(stage.rows[state_index], k02.rows[state_index])
            self.assertEqual(square.rows[state_index], k02.rows[state_index])
            self.assertEqual(exp.score_brier(stage.rows[state_index], 1), 0)
            self.assertEqual(exp.score_brier(square.rows[state_index], 1), 0)

    def test_composed_target_forecasts_do_not_leak_intermediate_state(self):
        joint = zero_joint()
        joint[0][0][0] = Fraction(1, 2)
        joint[0][2][2] = Fraction(1, 2)
        q0, q1, q2 = exp.marginal_from_joint(joint)
        k01, k12, k02 = exp.kernels_from_joint(joint)
        named = {"K01": k01, "K12": k12, "K02": k02,
                 "stage_composed": exp.compose(k01, k12), "late_squared": exp.compose(k12, k12)}
        early = triple("a", "8", 0, {"S0": -1, "S1": -1, "S2": -1})
        late = triple("b", "8", 0, {"S0": -1, "S1": 1, "S2": 1})
        predictions_a = exp.record_forecasts(early, named, (q0, q1, q2), True)
        predictions_b = exp.record_forecasts(late, named, (q0, q1, q2), True)
        for name in ("stage_composed", "late_squared", "long_direct"):
            self.assertEqual(predictions_a[name]["probabilities"], predictions_b[name]["probabilities"])
        self.assertNotEqual(predictions_a["late_direct"]["probabilities"], predictions_b["late_direct"]["probabilities"])

    def test_source_singleton_is_not_multiclass_target_zero_loss_ceiling(self):
        joint = zero_joint()
        joint[0][0][2] = Fraction(1)
        _q0, _q1, source_future = exp.marginal_from_joint(joint)
        self.assertEqual(sum(value > 0 for value in source_future), 1)
        self.assertEqual(exp.score_brier(source_future, -1), 2)
        units = [{
            "unit_id": "1:AN0:ASEL", "animal": "1", "requested": True,
            "expected_record_ids": ["r1", "r2"], "status": "supported",
            "forecast_scores": {"future_prior": {"status": "defined", "score_mean": exp.rational(Fraction(1))}},
        }]
        rows = [triple("r1", "1", 0, {"S0": -1, "S1": -1, "S2": -1}),
                triple("r2", "1", 0, {"S0": -1, "S1": 1, "S2": 1})]
        diagnostic = exp.target_endpoint_assessment(0, "ASEL", units, rows)
        self.assertEqual(diagnostic["requested_target_s2_class_counts"], {"-1": 1, "0": 0, "1": 1})
        self.assertFalse(diagnostic["observed_late_ceiling"])
        self.assertEqual(diagnostic["classification_status"], "not_constant_endpoint")

    def test_supported_domain_can_have_ceiling_while_missing_fixed_slot_stays_unknown(self):
        units, rows = [], []
        for index in range(1, 8):
            record_id = f"r{index}"
            unit_id = f"{index}:AN1:ASEL"
            units.append({
                "unit_id": unit_id, "animal": str(index), "requested": True,
                "expected_record_ids": [record_id], "status": "supported",
                "forecast_scores": {"future_prior": {"status": "defined", "score_mean": exp.rational(Fraction(0))}},
            })
            rows.append(triple(record_id, str(index), 1, {"S0": 1, "S1": 1, "S2": 1}))
        units.append({
            "unit_id": "8:AN1:ASEL", "animal": "8", "requested": True,
            "expected_record_ids": ["r8"], "status": "unsupported_expected_repeat",
            "forecast_scores": {"future_prior": {"status": "unsupported_target_repeat", "score_mean": None}},
        })
        rows.append(triple("r8", "8", 1, {"S0": None, "S1": None, "S2": None},
                           "unsupported", ["S0_missing_label", "S1_missing_label", "S2_missing_label"]))
        diagnostic = exp.target_endpoint_assessment(1, "ASEL", units, rows)
        self.assertEqual(diagnostic["fixed_expected_unit_n"], 8)
        self.assertEqual(diagnostic["complete_supported_target_unit_n"], 7)
        self.assertEqual(diagnostic["complete_supported_target_unit_ids"], [f"{i}:AN1:ASEL" for i in range(1, 8)])
        self.assertEqual(diagnostic["unsupported_target_unit_ids"], ["8:AN1:ASEL"])
        self.assertFalse(diagnostic["requested_target_s2_coverage_complete"])
        self.assertEqual(diagnostic["diagnostic_domain_record_n"], 7)
        self.assertTrue(diagnostic["observed_late_ceiling"])
        self.assertTrue(diagnostic["all_domain_future_prior_losses_defined"])
        self.assertTrue(diagnostic["all_defined_future_prior_losses_zero"])

    def test_empty_future_prior_group_is_not_zero_loss(self):
        units = [{
            "unit_id": "1:AN1:ASEL", "animal": "1", "requested": True,
            "expected_record_ids": ["r1"], "status": "supported",
            "forecast_scores": {"future_prior": {"status": "undefined_forecast", "score_mean": None}},
        }]
        rows = [triple("r1", "1", 1, {"S0": 1, "S1": 1, "S2": 1})]
        diagnostic = exp.target_endpoint_assessment(1, "ASEL", units, rows)
        self.assertEqual(diagnostic["future_prior_defined_unit_n"], 0)
        self.assertFalse(diagnostic["all_defined_future_prior_losses_zero"])
        self.assertFalse(diagnostic["observed_late_ceiling"])
        self.assertEqual(diagnostic["classification_status"], "unknown_future_prior_undefined_within_domain")


if __name__ == "__main__":
    unittest.main()

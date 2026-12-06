import importlib.util
import sys
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
MODULE_NAME = "brain_moe_pinn.experiments.toyoshima_conditional_history.revision_2.run_experiment"
MODULE_PATH = Path(__file__).resolve().with_name("run_experiment.py")
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load the fully qualified conditional-history producer")
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


def joint_from_rows(rows):
    joint = {key: Fraction() for key in product(experiment.CLASSES, repeat=3)}
    for s0, s1, s2, mass in rows:
        joint[(s0, s1, s2)] += Fraction(mass)
    return joint


def forecast_record(record_id, neuron, probabilities, target):
    return {
        "record_id": record_id,
        "neuron": neuron,
        "forecasts": {
            "current": experiment.make_forecast("defined", probabilities, target)
        },
    }


class ConditionalHistoryPureTests(unittest.TestCase):
    def test_xor_history_beats_current_by_half_on_synthetic_law(self):
        joint = joint_from_rows([
            (s0, s1, s0 * s1, Fraction(1, 4))
            for s0 in (-1, 1) for s1 in (-1, 1)
        ])
        conditionals = experiment.derive_conditionals(joint)
        for s0 in (-1, 1):
            for s1 in (-1, 1):
                target = s0 * s1
                history = conditionals["history"][(s0, s1)]
                current = conditionals["current"][s1]
                self.assertEqual(experiment.brier(history, target), Fraction(0))
                self.assertEqual(experiment.brier(current, target), Fraction(1, 2))

    def test_asymmetric_s2_equals_s1_keeps_pair_axes_ordered(self):
        joint = joint_from_rows([
            (-1, 1, 1, Fraction(1, 4)),
            (1, -1, -1, Fraction(1, 4)),
            (1, 1, 1, Fraction(1, 4)),
            (-1, -1, -1, Fraction(1, 4)),
        ])
        conditionals = experiment.derive_conditionals(joint)
        self.assertEqual(conditionals["history"][(-1, 1)][1], 1)
        self.assertEqual(conditionals["history"][(1, -1)][-1], 1)
        self.assertEqual(conditionals["current"][1][1], 1)
        self.assertEqual(conditionals["current"][-1][-1], 1)

    def test_unseen_pair_is_undefined_without_baseline_fallback(self):
        joint = joint_from_rows([
            (-1, -1, -1, Fraction(1, 2)),
            (1, 1, 1, Fraction(1, 2)),
        ])
        conditionals = experiment.derive_conditionals(joint)
        triple = {
            "triple_id": "1:ASEL", "record_id": "1", "animal": "1",
            "anesthesia": 0, "neuron": "ASEL", "status": "supported",
            "reasons": [], "states": {"S0": -1, "S1": 1, "S2": 1},
        }
        record = experiment.make_record_row(triple, True, conditionals)
        self.assertEqual(record["query"]["pair_mass"]["exact"], "0")
        self.assertEqual(record["forecasts"]["history"]["status"], "undefined_source_pair")
        self.assertIsNone(record["forecasts"]["history"]["probabilities"])
        self.assertEqual(record["forecasts"]["current"]["status"], "defined")
        self.assertEqual(record["forecasts"]["current"]["probabilities"]["1"]["exact"], "1")
        self.assertIsNone(record["query"]["tv"])
        self.assertEqual(record["query"]["tv_status"], "undefined_source_pair")

    def test_unequal_pair_masses_preserve_record_contribution_weights(self):
        joint = joint_from_rows([
            (-1, -1, -1, Fraction(3, 4)),
            (1, 1, 1, Fraction(1, 4)),
        ])
        contributions = [
            {"record_id": "2", "animal": "2", "weight": {"exact": "1/4"}, "states": [-1, -1, -1]},
            {"record_id": "4", "animal": "2", "weight": {"exact": "1/2"}, "states": [-1, -1, -1]},
            {"record_id": "5", "animal": "5", "weight": {"exact": "1/4"}, "states": [1, 1, 1]},
        ]
        fold = {"status": "computed", "source_contributions": contributions}
        rows = experiment.pair_coverage_rows(fold, experiment.derive_conditionals(joint))
        pair_by_key = {(row["S0"], row["S1"]): row for row in rows}
        low = pair_by_key[(-1, -1)]
        high = pair_by_key[(1, 1)]
        self.assertEqual(low["pair_mass"]["exact"], "3/4")
        self.assertEqual(low["source_matching_record_count"], 2)
        self.assertEqual(low["source_matching_animal_count"], 1)
        self.assertEqual(low["source_matching_record_mass"]["exact"], "3/4")
        self.assertEqual([row["contribution_mass"]["exact"] for row in low["source_matching_records"]], ["1/4", "1/2"])
        self.assertEqual(high["pair_mass"]["exact"], "1/4")
        self.assertEqual(high["source_matching_record_count"], 1)
        self.assertEqual(high["source_matching_record_mass"]["exact"], "1/4")
        self.assertEqual(len(rows), 9)

    def test_forecast_query_does_not_read_target_s2(self):
        joint = joint_from_rows([
            (s0, s1, s0 * s1, Fraction(1, 4))
            for s0 in (-1, 1) for s1 in (-1, 1)
        ])
        conditionals = experiment.derive_conditionals(joint)
        left = experiment.make_target_query({"S0": -1, "S1": 1, "S2": -1}, conditionals)
        right = experiment.make_target_query({"S0": -1, "S1": 1, "S2": 1}, conditionals)
        self.assertEqual(left, right)
        probabilities = {
            state: Fraction(left["history_probabilities"][str(state)]["exact"])
            for state in experiment.CLASSES
        }
        self.assertNotEqual(experiment.brier(probabilities, -1), experiment.brier(probabilities, 1))

    def test_repeat_scores_are_record_first_and_complete_mask_is_strict(self):
        minus = {-1: Fraction(1), 0: Fraction(), 1: Fraction()}
        plus = {-1: Fraction(), 0: Fraction(), 1: Fraction(1)}
        complete = [
            forecast_record("1", "ASEL", minus, -1),
            forecast_record("2", "ASEL", plus, 1),
        ]
        unit = experiment.score_set(complete, "current")
        self.assertEqual(unit["status"], "defined")
        self.assertEqual(unit["score_mean"]["exact"], "0")
        averaged_forecast = {state: (minus[state] + plus[state]) / 2 for state in experiment.CLASSES}
        self.assertEqual(experiment.brier(averaged_forecast, -1), Fraction(1, 2))

        missing = forecast_record("2", "ASEL", plus, None)
        incomplete = experiment.score_set([complete[0], missing], "current")
        self.assertEqual(incomplete["status"], "missing_expected_repeat")
        self.assertIsNone(incomplete["score_mean"])

    def test_empty_source_and_endpoint_domains_never_claim_zero_loss_ceiling(self):
        conditionals = experiment.derive_conditionals({})
        self.assertEqual(conditionals["source_status"], "no_source")
        self.assertIsNone(conditionals["prior"])
        fold = {"status": "no_source_donors", "source_contributions": []}
        pairs = experiment.pair_coverage_rows(fold, conditionals)
        self.assertEqual(len(pairs), 9)
        self.assertTrue(all(row["history_status"] == "undefined_source_prior" for row in pairs))
        self.assertTrue(all(row["current_status"] == "undefined_source_prior" for row in pairs))
        self.assertTrue(all(row["tv"] is None for row in pairs))

        empty = experiment.endpoint_domain("current_baseline_complete", [], [], {})
        self.assertEqual(empty["classification_status"], "unknown_empty_domain")
        self.assertFalse(empty["observed_zero_prior_loss_ceiling"])

        unit = {
            "unit_id": "1:AN0:ASEL", "neuron": "ASEL", "expected_record_ids": ["1"],
            "future_prior": {"status": "undefined_source_prior"}, "requested": True,
        }
        row = {"record_id": "1", "neuron": "ASEL", "states": {"S2": -1}}
        undefined_prior = experiment.endpoint_domain(
            "current_baseline_complete", [unit], [unit], {("1", "ASEL"): row}
        )
        self.assertEqual(undefined_prior["classification_status"], "unknown_prior_loss_undefined")
        self.assertFalse(undefined_prior["observed_zero_prior_loss_ceiling"])
        self.assertEqual(undefined_prior["future_prior_undefined_unit_ids"], [unit["unit_id"]])

    def test_empty_source_known_past_propagates_undefined_through_unit(self):
        record_ids = [str(record_id) for record_id in range(1, 10)]
        unit_meta = {
            "unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0,
            "neuron": "ASEL", "expected_record_ids": record_ids,
        }
        old_fold = {
            "status": "no_source_donors", "source_joint_cells": [],
            "source_contributions": [], "fold_id": "1:AN0:ASEL",
            "heldout_record_ids_across_AN": [],
            "candidate_source_animals": [], "eligible_source_animals": [],
            "excluded_source_animals": [], "n_source_records": 0,
            "n_eligible_source_animals": 0,
        }
        fold_row, conditionals = experiment.source_fold_output(
            unit_meta, old_fold, True
        )
        self.assertEqual(fold_row["status"], "no_source")
        self.assertEqual(conditionals["source_status"], "no_source")
        self.assertEqual(len(fold_row["pair_coverage"]), 9)
        self.assertEqual(
            {(row["S0"], row["S1"]) for row in fold_row["pair_coverage"]},
            set(product(experiment.CLASSES, repeat=2)),
        )
        for pair in fold_row["pair_coverage"]:
            self.assertEqual(pair["history_status"], "undefined_source_prior")
            self.assertEqual(pair["current_status"], "undefined_source_prior")
            self.assertIsNone(pair["probabilities"])
            self.assertIsNone(pair["current_probabilities"])
            self.assertIsNone(pair["tv"])

        record_rows_by_key = {}
        for record_id, (s0, s1) in zip(
            record_ids, product(experiment.CLASSES, repeat=2)
        ):
            triple = {
                "triple_id": f"{record_id}:ASEL", "record_id": record_id,
                "animal": "1", "anesthesia": 0, "neuron": "ASEL",
                "status": "supported", "reasons": [],
                "states": {"S0": s0, "S1": s1, "S2": 0},
            }
            row = experiment.make_record_row(triple, True, conditionals)
            record_rows_by_key[(record_id, "ASEL")] = row
            query = row["query"]
            self.assertEqual(query["pair_mass"]["exact"], "0")
            self.assertEqual(query["history_status"], "undefined_source_prior")
            self.assertEqual(query["current_status"], "undefined_source_prior")
            self.assertEqual(query["tv_status"], "undefined_source_prior")
            self.assertIsNone(query["history_probabilities"])
            self.assertIsNone(query["current_probabilities"])
            self.assertIsNone(query["tv"])
            for forecast in row["forecasts"].values():
                self.assertEqual(forecast["status"], "undefined_source_prior")
                self.assertEqual(forecast["score_status"], "forecast_undefined")
                self.assertIsNone(forecast["probabilities"])
                self.assertIsNone(forecast["brier"])

        unit = experiment.summarize_unit(unit_meta, record_rows_by_key, True)
        self.assertEqual(unit["status"], "supported")
        for model in ("history", "current", "future_prior"):
            self.assertEqual(unit[model]["status"], "undefined_source_prior")
            self.assertIsNone(unit[model]["score_mean"])
        self.assertEqual(unit["primary"]["status"], "undefined_source_prior")
        for key in (
            "history_brier_mean", "current_brier_mean", "delta_brier_mean",
            "tv_mean",
        ):
            self.assertIsNone(unit["primary"][key])
        self.assertEqual(unit["primary"]["missing_target_pair_repeat_count"], 0)
        self.assertEqual(unit["primary"]["missing_target_s2_repeat_count"], 0)

    def test_current_baseline_survives_missing_s0_and_records_pair_exclusion(self):
        joint = joint_from_rows([
            (-1, -1, -1, Fraction(1, 2)),
            (1, 1, 1, Fraction(1, 2)),
        ])
        conditionals = experiment.derive_conditionals(joint)
        triple = {
            "triple_id": "1:ASEL", "record_id": "1", "animal": "1",
            "anesthesia": 0, "neuron": "ASEL", "status": "unsupported",
            "reasons": ["S0_missing_label"], "states": {"S0": None, "S1": 1, "S2": 1},
        }
        row = experiment.make_record_row(triple, True, conditionals)
        unit_meta = {"unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0, "neuron": "ASEL", "expected_record_ids": ["1"]}
        unit = experiment.summarize_unit(unit_meta, {("1", "ASEL"): row}, True)
        self.assertEqual(unit["current"]["status"], "defined")
        self.assertEqual(unit["history"]["status"], "missing_expected_repeat")
        self.assertEqual(unit["primary"]["missing_target_pair_repeat_count"], 1)
        self.assertEqual(unit["primary"]["undefined_source_pair_repeat_count"], 0)
        summary = experiment.summarize_stratum(
            0, "ASEL", [unit], {("1", "ASEL"): row}, 11
        )
        self.assertEqual(summary["baseline_defined_n"], 1)
        self.assertEqual(summary["primary_paired_n"], 0)
        self.assertEqual(summary["baseline_defined_excluded_from_pair"][0]["unit_id"], unit["unit_id"])
        self.assertEqual(summary["future_prior_defined_n"], 1)
        self.assertEqual(summary["future_prior_alone"]["score_summary"]["n"], 1)


    def test_future_prior_has_its_own_mask_when_pair_inputs_are_missing(self):
        conditionals = experiment.derive_conditionals(joint_from_rows([(-1, -1, -1, Fraction(1))]))
        triple = {
            "triple_id": "1:ASEL", "record_id": "1", "animal": "1",
            "anesthesia": 0, "neuron": "ASEL", "status": "unsupported",
            "reasons": ["S0_missing_label", "S1_missing_label"],
            "states": {"S0": None, "S1": None, "S2": -1},
        }
        row = experiment.make_record_row(triple, True, conditionals)
        unit_meta = {"unit_id": "1:AN0:ASEL", "animal": "1", "anesthesia": 0, "neuron": "ASEL", "expected_record_ids": ["1"]}
        unit = experiment.summarize_unit(unit_meta, {("1", "ASEL"): row}, True)
        summary = experiment.summarize_stratum(
            0, "ASEL", [unit], {("1", "ASEL"): row}, 11
        )
        self.assertEqual(unit["current"]["status"], "missing_expected_repeat")
        self.assertEqual(unit["future_prior"]["status"], "defined")
        self.assertEqual(summary["baseline_defined_n"], 0)
        self.assertEqual(summary["future_prior_defined_n"], 1)
        self.assertEqual(summary["future_prior_alone"]["score_summary"]["n"], 1)

    def test_direct_probability_record_brier_and_unit_loss_parity_are_exact(self):
        probabilities = {-1: Fraction(1, 3), 0: Fraction(1, 3), 1: Fraction(1, 3)}
        score = experiment.brier(probabilities, -1)
        new_record = {
            "triple_id": "1:ASEL",
            "forecasts": {
                "current": experiment.make_forecast("defined", probabilities, -1),
                "future_prior": experiment.make_forecast("defined", probabilities, -1),
            },
        }
        old_forecast = {
            "status": "defined", "probabilities": experiment.class_map(probabilities),
            "brier": experiment.rational(score),
        }
        old_record = {"forecasts": {"late_direct": old_forecast, "future_prior": old_forecast}}
        counts = {
            "current_record_probability_n": 0, "current_record_brier_n": 0,
            "current_unit_loss_n": 0, "future_prior_record_probability_n": 0,
            "future_prior_record_brier_n": 0, "future_prior_unit_loss_n": 0,
        }
        experiment.verify_direct_record_parity(new_record, old_record, counts)
        self.assertEqual(counts["current_record_probability_n"], 1)
        self.assertEqual(counts["current_record_brier_n"], 1)
        self.assertEqual(counts["future_prior_record_brier_n"], 1)

        exact_score = experiment.rational(score)
        new_unit = {
            "unit_id": "1:AN0:ASEL", "animal": "1", "neuron": "ASEL",
            "expected_record_ids": ["1"],
            "current": {"status": "defined", "score_mean": exact_score},
            "future_prior": {"status": "defined", "score_mean": exact_score},
        }
        old_unit = {
            "unit_id": "1:AN0:ASEL", "expected_record_ids": ["1"],
            "forecast_scores": {
                "late_direct": {"status": "defined", "score_mean": exact_score},
                "future_prior": {"status": "defined", "score_mean": exact_score},
            },
        }
        experiment.verify_direct_unit_loss_parity(
            [new_unit], [old_unit], {("1", "ASEL"): {"status": "supported"}},
            ["1"], counts,
        )
        self.assertEqual(counts["current_unit_loss_n"], 1)
        self.assertEqual(counts["future_prior_unit_loss_n"], 1)
if __name__ == "__main__":
    unittest.main()

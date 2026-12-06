import json
import unittest
from fractions import Fraction
from pathlib import Path

import importlib.util
import sys

PRODUCER_SPEC = importlib.util.spec_from_file_location(
    "experiments.toyoshima_source_sensitivity.source_sensitivity_producer",
    Path(__file__).with_name("run_experiment.py"),
)
if PRODUCER_SPEC is None or PRODUCER_SPEC.loader is None:
    raise ImportError("cannot load source-sensitivity producer")
experiment = importlib.util.module_from_spec(PRODUCER_SPEC)
sys.modules[PRODUCER_SPEC.name] = experiment
PRODUCER_SPEC.loader.exec_module(experiment)


HELPERS = experiment.load_helpers(experiment.load_protocol())


def contribution(record_id, animal, states, weight):
    weight = Fraction(weight)
    return {
        "record_id": str(record_id),
        "animal": str(animal),
        "states": list(states),
        "weight": HELPERS.rational(weight),
    }


def joint_from_rows(rows):
    joint = {
        (s0, s1, s2): Fraction()
        for s0 in experiment.CLASSES
        for s1 in experiment.CLASSES
        for s2 in experiment.CLASSES
    }
    for row in rows:
        key = tuple(row["states"])
        joint[key] += Fraction(row["weight"]["exact"])
    return joint


def full_joint(nonzero_cells):
    joint = {
        (s0, s1, s2): Fraction()
        for s0 in experiment.CLASSES
        for s1 in experiment.CLASSES
        for s2 in experiment.CLASSES
    }
    joint.update(nonzero_cells)
    return joint


def toy_fold(rows, eligible, target="T"):
    return {
        "animal": target,
        "eligible_source_animals": list(eligible),
        "n_eligible_source_animals": len(eligible),
        "source_contributions": list(rows),
        "status": "computed",
    }


def target_triple(record_id, states, animal="T"):
    return {
        "triple_id": f"{record_id}:ASEL",
        "record_id": str(record_id),
        "animal": animal,
        "anesthesia": 0,
        "neuron": "ASEL",
        "status": "supported" if all(value is not None for value in states.values()) else "unsupported",
        "reasons": [],
        "states": dict(states),
    }


def toy_unit(record_ids):
    return {
        "unit_id": "T:AN0:ASEL",
        "animal": "T",
        "anesthesia": 0,
        "neuron": "ASEL",
        "expected_record_ids": list(map(str, record_ids)),
    }


def supported_unit(history, current, prior):
    return {
        "history": {"status": "defined", "score_mean": {"exact": str(Fraction(history))}},
        "current": {"status": "defined", "score_mean": {"exact": str(Fraction(current))}},
        "future_prior": {"status": "defined", "score_mean": {"exact": str(Fraction(prior))}},
    }


def resolve_local_pointer(document, pointer):
    if not pointer.startswith("#/"):
        raise AssertionError(f"not a local JSON Pointer: {pointer}")
    target = document
    for token in pointer[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        target = target[int(token)] if isinstance(target, list) else target[token]
    return target


def local_refs(value):
    if isinstance(value, dict):
        if "$ref" in value:
            yield value["$ref"]
        for child in value.values():
            yield from local_refs(child)
    elif isinstance(value, list):
        for child in value:
            yield from local_refs(child)


class SourceSensitivitySemantics(unittest.TestCase):
    def test_deletes_every_repeat_of_one_animal_and_reweights_survivors_equally(self):
        rows = [
            contribution("a1", "A", (-1, -1, -1), Fraction(1, 4)),
            contribution("a2", "A", (-1, -1, 1), Fraction(1, 4)),
            contribution("b1", "B", (1, 1, -1), Fraction(1, 6)),
            contribution("b2", "B", (1, 1, 0), Fraction(1, 6)),
            contribution("b3", "B", (1, 1, 1), Fraction(1, 6)),
        ]
        joint = joint_from_rows(rows)
        after, removed, removed_mass = experiment.delete_source_animal(joint, rows, "A", 2)
        self.assertEqual({row["record_id"] for row in removed}, {"a1", "a2"})
        self.assertEqual(removed_mass, Fraction(1, 2))
        self.assertEqual(sum(after.values(), Fraction()), 1)
        nonzero_after = {key: value for key, value in after.items() if value}
        self.assertEqual(nonzero_after, {
            (1, 1, -1): Fraction(1, 3),
            (1, 1, 0): Fraction(1, 3),
            (1, 1, 1): Fraction(1, 3),
        })

    def test_deleted_pair_coverage_uses_normalized_survivor_mass(self):
        rows = [
            contribution("1", "1", (-1, -1, -1), Fraction(1, 4)),
            contribution("2", "1", (-1, -1, 1), Fraction(1, 4)),
            contribution("3", "2", (1, 1, -1), Fraction(1, 6)),
            contribution("4", "2", (1, 1, 0), Fraction(1, 6)),
            contribution("5", "2", (1, 1, 1), Fraction(1, 6)),
        ]
        fold = toy_fold(rows, ["1", "2"])
        joint = joint_from_rows(rows)
        original_conditionals = HELPERS.derive_conditionals(joint)
        unit = {"unit_id": "T:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL"}
        source_row, conditionals = experiment.source_scenario_row(
            HELPERS, unit, fold, joint, original_conditionals, "1", True
        )
        self.assertEqual(source_row["source_action"], "deleted")
        self.assertEqual(source_row["removed_source_record_ids"], ["1", "2"])
        self.assertEqual(source_row["removed_contribution_mass"]["exact"], "1/2")
        self.assertEqual(source_row["source_joint_mass_after"]["exact"], "1")
        self.assertEqual(conditionals["source_status"], "computed")
        removed_pair = next(
            row for row in source_row["pair_source_dependence"]
            if row["S0"] == -1 and row["S1"] == -1
        )
        surviving_pair = next(
            row for row in source_row["pair_source_dependence"]
            if row["S0"] == 1 and row["S1"] == 1
        )
        self.assertEqual(removed_pair["scenario_rho_ijq"]["exact"], "1")
        self.assertEqual(removed_pair["rho_max_iq"]["exact"], "1")
        self.assertEqual(removed_pair["post_delete_pair_mass"]["exact"], "0")
        self.assertEqual(surviving_pair["post_delete_pair_mass"]["exact"], "1")
        after = next(
            row for row in source_row["pair_coverage_after"]
            if row["S0"] == 1 and row["S1"] == 1
        )
        self.assertEqual(after["pair_mass"]["exact"], "1")
        self.assertEqual(after["source_matching_record_mass"]["exact"], "1")
        self.assertEqual(joint[(1, 1, -1)], Fraction(1, 6))
    def test_pair_rho_max_is_over_donors_per_query(self):
        rows = [
            contribution("1", "1", (-1, -1, -1), Fraction(1, 6)),
            contribution("2", "1", (1, 1, 1), Fraction(1, 6)),
            contribution("3", "2", (-1, -1, 0), Fraction(1, 3)),
            contribution("4", "3", (1, 1, 0), Fraction(1, 3)),
        ]
        fold = toy_fold(rows, ["1", "2", "3"])
        fold.update({"fold_id": "T:AN0:ASEL", "anesthesia": 0, "neuron": "ASEL"})
        joint = joint_from_rows(rows)
        conditionals = HELPERS.derive_conditionals(joint)
        unit = {"unit_id": "T:AN0:ASEL", "animal": "T", "anesthesia": 0, "neuron": "ASEL"}
        scenario, _ = experiment.source_scenario_row(
            HELPERS, unit, fold, joint, conditionals, "1", True
        )
        inventory = experiment.source_inventory_row(HELPERS, fold, joint, conditionals)
        pairs = {(row["S0"], row["S1"]): row for row in scenario["pair_source_dependence"]}
        inventory_pairs = {(row["S0"], row["S1"]): row for row in inventory["pair_source_dependence"]}
        for pair_key, tie_donor in (((-1, -1), "2"), ((1, 1), "3")):
            self.assertEqual(pairs[pair_key]["scenario_rho_ijq"]["exact"], "1/3")
            self.assertEqual(pairs[pair_key]["rho_max_iq"]["exact"], "2/3")
            self.assertEqual(pairs[pair_key]["rho_max_source_animal_ids"], [tie_donor])
        self.assertEqual(
            [row["rho_ijq"]["exact"] for row in inventory_pairs[(-1, -1)]["rho_by_source_animal"]],
            ["1/3", "2/3", "0"],
        )
        zero_pair = pairs[(-1, 1)]
        self.assertIsNone(zero_pair["rho_max_iq"])
        self.assertEqual(zero_pair["rho_max_source_animal_ids"], [])
        self.assertNotIn("rho_max", scenario)

    def test_each_scenario_starts_from_untouched_original_joint(self):
        rows = [
            contribution("a", "A", (-1, -1, -1), Fraction(1, 3)),
            contribution("b", "B", (0, 0, 0), Fraction(1, 3)),
            contribution("c", "C", (1, 1, 1), Fraction(1, 3)),
        ]
        fold = toy_fold(rows, ["A", "B", "C"])
        original_joint = joint_from_rows(rows)
        original_snapshot = dict(original_joint)
        original_conditionals = HELPERS.derive_conditionals(original_joint)
        first_a = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, original_conditionals, "A", True
        )
        first_b = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, original_conditionals, "B", True
        )
        second_b = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, original_conditionals, "B", True
        )
        second_a = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, original_conditionals, "A", True
        )
        self.assertEqual(original_joint, original_snapshot)
        self.assertEqual(first_a["joint"], second_a["joint"])
        self.assertEqual(first_b["joint"], second_b["joint"])
        self.assertEqual(sum(first_a["joint"].values(), Fraction()), 1)
        self.assertEqual(sum(first_b["joint"].values(), Fraction()), 1)

    def test_h_c_prior_are_derived_from_the_same_deleted_joint(self):
        rows = [
            contribution("a1", "A", (-1, -1, -1), Fraction(1, 4)),
            contribution("a2", "A", (-1, -1, 1), Fraction(1, 4)),
            contribution("b1", "B", (1, -1, 0), Fraction(1, 4)),
            contribution("b2", "B", (1, -1, 1), Fraction(1, 4)),
        ]
        fold = toy_fold(rows, ["A", "B"])
        original_joint = joint_from_rows(rows)
        deleted = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, HELPERS.derive_conditionals(original_joint), "A", True
        )
        self.assertIsNone(deleted["conditionals"]["history"][(-1, -1)])
        expected = {-1: Fraction(), 0: Fraction(1, 2), 1: Fraction(1, 2)}
        self.assertEqual(deleted["conditionals"]["history"][(1, -1)], expected)
        self.assertEqual(deleted["conditionals"]["current"][-1], expected)
        self.assertEqual(deleted["conditionals"]["prior"], { -1: Fraction(), 0: Fraction(1, 2), 1: Fraction(1, 2)})

    def test_deleting_only_support_for_one_query_makes_h_undefined_without_fallback(self):
        rows = [
            contribution("a1", "A", (-1, -1, -1), Fraction(1, 4)),
            contribution("a2", "A", (-1, -1, 1), Fraction(1, 4)),
            contribution("b1", "B", (1, -1, -1), Fraction(1, 4)),
            contribution("b2", "B", (1, -1, 1), Fraction(1, 4)),
        ]
        fold = toy_fold(rows, ["A", "B"])
        original_joint = joint_from_rows(rows)
        deleted = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, HELPERS.derive_conditionals(original_joint), "A", True
        )
        conditionals = deleted["conditionals"]
        self.assertIsNone(conditionals["history"][(-1, -1)])
        self.assertEqual(conditionals["history_status"][(-1, -1)], "undefined_source_pair")
        self.assertIsNotNone(conditionals["current"][-1])
        self.assertIsNotNone(conditionals["prior"])
        forecast = HELPERS.make_record_row(
            target_triple("target", {"S0": -1, "S1": -1, "S2": 1}), True, conditionals
        )
        self.assertEqual(forecast["forecasts"]["history"]["status"], "undefined_source_pair")
        self.assertIsNone(forecast["forecasts"]["history"]["probabilities"])
        self.assertEqual(forecast["forecasts"]["current"]["status"], "defined")
        self.assertEqual(forecast["forecasts"]["future_prior"]["status"], "defined")

    def test_singleton_deletion_is_empty_and_all_models_undefined(self):
        rows = [
            contribution("only1", "A", (-1, -1, -1), Fraction(1, 2)),
            contribution("only2", "A", (-1, -1, 1), Fraction(1, 2)),
        ]
        fold = toy_fold(rows, ["A"])
        original_joint = joint_from_rows(rows)
        deleted = experiment.apply_scenario_source(
            HELPERS, fold, original_joint, HELPERS.derive_conditionals(original_joint), "A", True
        )
        self.assertEqual(deleted["joint"], {})
        self.assertEqual(deleted["conditionals"]["source_status"], "no_source")
        triple = target_triple("target", {"S0": -1, "S1": -1, "S2": 1})
        row = HELPERS.make_record_row(triple, True, deleted["conditionals"])
        for model in ("history", "current", "future_prior"):
            self.assertEqual(row["forecasts"][model]["status"], "undefined_source_prior")
            self.assertIsNone(row["forecasts"][model]["probabilities"])

    def test_one_failed_repeat_makes_whole_unit_model_loss_undefined(self):
        joint = full_joint({
            (-1, -1, -1): Fraction(4, 5),
            (-1, -1, 0): Fraction(1, 10),
            (-1, -1, 1): Fraction(1, 10),
        })
        conditionals = HELPERS.derive_conditionals(joint)
        triples = [
            target_triple("r1", {"S0": -1, "S1": -1, "S2": -1}),
            target_triple("r2", {"S0": -1, "S1": -1, "S2": None}),
        ]
        records = [HELPERS.make_record_row(triple, True, conditionals) for triple in triples]
        record_map = {(row["record_id"], row["neuron"]): row for row in records}
        unit = HELPERS.summarize_unit(toy_unit(["r1", "r2"]), record_map, True)
        for model in ("history", "current", "future_prior"):
            self.assertEqual(unit[model]["status"], "missing_expected_repeat")
            self.assertIsNone(unit[model]["score_mean"])
        self.assertEqual(unit["primary"]["status"], "missing_expected_repeat")

    def test_record_first_equal_repeat_scoring(self):
        joint = full_joint({
            (-1, -1, -1): Fraction(4, 5),
            (-1, -1, 0): Fraction(1, 10),
            (-1, -1, 1): Fraction(1, 10),
        })
        conditionals = HELPERS.derive_conditionals(joint)
        triples = [
            target_triple("r1", {"S0": -1, "S1": -1, "S2": -1}),
            target_triple("r2", {"S0": -1, "S1": -1, "S2": 1}),
        ]
        records = [HELPERS.make_record_row(triple, True, conditionals) for triple in triples]
        record_map = {(row["record_id"], row["neuron"]): row for row in records}
        unit = HELPERS.summarize_unit(toy_unit(["r1", "r2"]), record_map, True)
        record_scores = [Fraction(row["forecasts"]["history"]["brier"]["exact"]) for row in records]
        self.assertEqual(record_scores, [Fraction(3, 50), Fraction(73, 50)])
        self.assertEqual(unit["history"]["score_mean"]["exact"], "19/25")
        self.assertNotEqual(Fraction(unit["history"]["score_mean"]["exact"]), Fraction(13, 50))

    def test_noop_preserves_nonzero_raw_delta_while_change_tv_is_zero(self):
        rows = []
        # Ten equal-weight repeats per donor produce exact 4/5, 1/10, 1/10 rows.
        for animal, s0, counts in (("A", -1, (8, 1, 1)), ("B", 1, (1, 1, 8))):
            record_n = 0
            for s2, count in zip(experiment.CLASSES, counts):
                for _ in range(count):
                    record_n += 1
                    rows.append(contribution(
                        f"{animal}{record_n}", animal, (s0, -1, s2), Fraction(1, 20)
                    ))
        fold = toy_fold(rows, ["A", "B"])
        joint = joint_from_rows(rows)
        original_conditionals = HELPERS.derive_conditionals(joint)
        base_record = HELPERS.make_record_row(
            target_triple("target", {"S0": -1, "S1": -1, "S2": -1}), True, original_conditionals
        )
        baseline_unit = HELPERS.summarize_unit(
            toy_unit(["target"]), {("target", "ASEL"): base_record}, True
        )
        self.assertEqual(baseline_unit["primary"]["delta_brier_mean"]["exact"], "-91/200")
        for scenario_animal, expected_action in (("T", "already_target_held_out"), ("X", "not_eligible")):
            result = experiment.apply_scenario_source(
                HELPERS, fold, joint, original_conditionals, scenario_animal, True
            )
            self.assertEqual(result["action"], expected_action)
            scenario_record = HELPERS.make_record_row(
                target_triple("target", {"S0": -1, "S1": -1, "S2": -1}), True,
                result["conditionals"]
            )
            scenario_unit = HELPERS.summarize_unit(
                toy_unit(["target"]), {("target", "ASEL"): scenario_record}, True
            )
            self.assertEqual(scenario_unit["primary"]["delta_brier_mean"]["exact"], "-91/200")
            for model in ("history", "current", "future_prior"):
                tv = experiment.forecast_tv_row(
                    HELPERS, base_record["forecasts"][model], scenario_record["forecasts"][model], True
                )
                self.assertEqual(tv["status"], "defined")
                self.assertEqual(tv["tv"]["exact"], "0")

    def test_mstar_uses_support_only_and_recomputes_baseline_on_its_domain(self):
        baseline = {
            "u1": supported_unit(0, 2, 0),
            "u2": supported_unit(2, 1, 1),
        }
        scenario_one = {
            "u1": {**supported_unit(0, 2, 0), "history": {"status": "undefined_source_pair", "score_mean": None}},
            "u2": supported_unit(2, 1, 1),
        }
        scenario_two = {
            "u1": supported_unit(0, 2, 0),
            "u2": supported_unit(2, 1, 1),
        }
        m0 = ["u1", "u2"]
        mstar = experiment.fixed_common_domain(m0, baseline, [scenario_one, scenario_two])
        self.assertEqual(mstar, ["u2"])
        m0_risk = experiment.risk_summary(HELPERS, m0, baseline)
        mstar_baseline_risk = experiment.risk_summary(HELPERS, mstar, baseline)
        self.assertEqual(m0_risk["delta"]["mean"]["exact"], "-1/2")
        self.assertEqual(mstar_baseline_risk["delta"]["mean"]["exact"], "1")

    def test_empty_and_constant_endpoint_guards_are_not_mechanism_evidence(self):
        empty = experiment.endpoint_domain(HELPERS, "Mstar", [], {}, {}, {})
        self.assertEqual(empty["zero_prior_loss_guard"]["status"], "unknown_empty_domain")
        self.assertIsNone(empty["s2_constant"])
        self.assertFalse(empty["zero_prior_loss_guard"]["observed_zero_prior_loss_ceiling"])

        unit_metadata = {"u": {"expected_record_ids": ["r"], "neuron": "ASEL"}}
        record_map = {("r", "ASEL"): {"record_id": "r", "states": {"S2": 1}}}
        unit_map = {"u": {"future_prior": {"status": "defined", "score_mean": {"exact": "0"}}}}
        constant = experiment.endpoint_domain(HELPERS, "M0", ["u"], unit_map, record_map, unit_metadata)
        self.assertEqual(constant["s2_class_counts"], {"-1": 0, "0": 0, "1": 1})
        self.assertTrue(constant["s2_constant"])
        self.assertEqual(constant["zero_prior_loss_guard"]["status"], "observed_zero_prior_loss_ceiling")

        unknown_prior = experiment.endpoint_domain(
            HELPERS, "M0", ["u"],
            {"u": {"future_prior": {"status": "undefined_source_prior", "score_mean": None}}},
            record_map, unit_metadata,
        )
        self.assertTrue(unknown_prior["s2_constant"])
        self.assertEqual(unknown_prior["zero_prior_loss_guard"]["status"], "unknown_prior_loss_undefined")

    def test_every_schema_local_json_pointer_resolves(self):
        schema_path = Path(__file__).with_name("result_schema.json")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        refs = list(local_refs(schema))
        self.assertTrue(refs)
        for pointer in refs:
            with self.subTest(pointer=pointer):
                self.assertIsNotNone(resolve_local_pointer(schema, pointer))


if __name__ == "__main__":
    unittest.main()

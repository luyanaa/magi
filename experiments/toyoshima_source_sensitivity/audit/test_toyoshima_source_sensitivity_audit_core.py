import unittest
from fractions import Fraction

from experiments.toyoshima_source_sensitivity.audit.toyoshima_source_sensitivity_audit_core import (
    CLASSES,
    active_scenarios,
    classify_source_deletion,
    derive_conditionals,
    delta_change_from_baseline,
    endpoint_domain,
    negative_to_nonnegative_flip,
    pair_donor_contributions,
    rebuild_joint_from_animal_repeats,
    record_forecasts,
    scenario_donors,
    same_mask_risk_summary,
    shared_complete_mask,
    unit_deletion_tvs,
    unit_losses,
)


def row(record_id, s0, s1, s2):
    return {"record_id": record_id, "states": {"S0": s0, "S1": s1, "S2": s2}}


class IndependentSourceDeletionTests(unittest.TestCase):
    def test_three_class_joint_and_conditionals_are_exact(self):
        rebuilt = rebuild_joint_from_animal_repeats({
            "A": [row("a", -1, -1, 1)],
            "B": [row("b", 1, 1, -1)],
        })
        self.assertEqual(rebuilt["denominator"], 2)
        self.assertEqual(rebuilt["joint"][(-1, -1, 1)], Fraction(1, 2))
        self.assertEqual(rebuilt["joint"][(1, 1, -1)], Fraction(1, 2))
        self.assertEqual(sum(rebuilt["joint"].values()), 1)

        forecast = derive_conditionals(rebuilt["joint"])
        self.assertEqual(forecast["history"][(-1, -1)], (Fraction(0), Fraction(0), Fraction(1)))
        self.assertEqual(forecast["current"][-1], (Fraction(0), Fraction(0), Fraction(1)))
        self.assertEqual(forecast["prior"], (Fraction(1, 2), Fraction(0), Fraction(1, 2)))

    def test_deletion_removes_whole_animal_not_one_movie_repeat(self):
        donors = {
            "animal_A": [row("a1", -1, 0, -1), row("a2", -1, 0, -1)],
            "animal_B": [row("b1", 1, 0, 1)],
        }
        original = rebuild_joint_from_animal_repeats(donors)
        self.assertEqual(original["denominator"], 4)
        self.assertEqual(original["record_weights"], {
            "a1": Fraction(1, 4), "a2": Fraction(1, 4), "b1": Fraction(1, 2)
        })

        action, retained = scenario_donors("animal_A", donors)
        deleted = rebuild_joint_from_animal_repeats(retained)
        self.assertEqual(action, "affected")
        self.assertEqual(set(retained), {"animal_B"})
        self.assertEqual(deleted["joint"][(1, 0, 1)], 1)
        self.assertIsNone(derive_conditionals(rebuild_joint_from_animal_repeats({})["joint"])["prior"])

        # Incorrect repeat-only deletion would keep animal_A with one record;
        # animal equality then produces a different distribution from deleting A.
        repeat_only_wrong = rebuild_joint_from_animal_repeats({
            "animal_A": [row("a2", -1, 0, -1)],
            "animal_B": donors["animal_B"],
        })
        self.assertEqual(repeat_only_wrong["joint"][(-1, 0, -1)], Fraction(1, 2))
        self.assertEqual(repeat_only_wrong["joint"][(1, 0, 1)], Fraction(1, 2))
        self.assertNotEqual(repeat_only_wrong["joint"], deleted["joint"])

    def test_source_order_does_not_change_lcm_counts_or_joint(self):
        first = {
            "A": [row("a1", -1, 1, 0), row("a2", 1, 1, 1)],
            "B": [row("b1", 0, -1, -1)],
            "C": [row("c1", 1, 0, -1), row("c2", 1, 0, 0), row("c3", -1, 0, 1)],
        }
        reverse = {animal: list(reversed(records)) for animal, records in reversed(list(first.items()))}
        left = rebuild_joint_from_animal_repeats(first)
        right = rebuild_joint_from_animal_repeats(reverse)
        self.assertEqual(left["denominator"], right["denominator"])
        self.assertEqual(left["integer_counts"], right["integer_counts"])
        self.assertEqual(left["joint"], right["joint"])
        self.assertEqual(left["record_weights"], right["record_weights"])


    def test_global_animal_scenario_removes_same_physical_id_across_an_folds(self):
        anesthesia_zero = {
            "15": [row("r15_an0", -1, 0, 1)],
            "donor_an0": [row("r0", 1, 0, -1)],
        }
        anesthesia_one = {
            "15": [row("r15_an1", 1, 1, -1)],
            "donor_an1": [row("r1", -1, 1, 1)],
        }
        action0, retained0 = scenario_donors("15", anesthesia_zero)
        action1, retained1 = scenario_donors("15", anesthesia_one)
        self.assertEqual(action0, "affected")
        self.assertEqual(action1, "affected")
        self.assertNotIn("15", retained0)
        self.assertNotIn("15", retained1)
        self.assertEqual(set(retained0), {"donor_an0"})
        self.assertEqual(set(retained1), {"donor_an1"})

    def test_noop_keeps_nonzero_delta_and_only_eligibility_controls_applicability(self):
        donors = {
            "donor_A": [row("dA", -1, 0, -1)],
            "donor_B": [row("dB", 1, 0, 1)],
        }
        original = rebuild_joint_from_animal_repeats(donors)
        old_conditionals = derive_conditionals(original["joint"])
        target = {"target": {"states": {"S0": -1, "S1": 0, "S2": 1}}}
        old_score = unit_losses(target, ["target"], old_conditionals)
        self.assertEqual(old_score["delta"], Fraction(3, 2))

        heldout_action, heldout_pool = scenario_donors("target", donors, ("target",))
        not_eligible_action, not_eligible_pool = scenario_donors("animal_X", donors, ("target",))
        self.assertEqual(heldout_action, "already_target_held_out")
        self.assertEqual(not_eligible_action, "not_eligible")
        for pool in (heldout_pool, not_eligible_pool):
            no_op = unit_losses(target, ["target"], derive_conditionals(
                rebuild_joint_from_animal_repeats(pool)["joint"]
            ))
            self.assertEqual(no_op["delta"], old_score["delta"])
            self.assertNotEqual(no_op["delta"], 0)
            self.assertEqual(delta_change_from_baseline(old_score["delta"], no_op["delta"]), 0)
            tvs = unit_deletion_tvs(
                old_score["record_scores"], no_op["record_scores"], ["target"]
            )
            self.assertEqual(tvs["models"]["history"]["tv_mean"], 0)
            self.assertEqual(tvs["models"]["current"]["tv_mean"], 0)
            self.assertEqual(tvs["models"]["prior"]["tv_mean"], 0)
        self.assertEqual(classify_source_deletion("donor_A", donors), "affected")

    def test_empty_after_last_donor_has_null_forecasts_not_zero_vector(self):
        singleton = {"only": [row("only_record", -1, 0, 1)]}
        action, empty_pool = scenario_donors("only", singleton)
        self.assertEqual(action, "affected")
        rebuilt = rebuild_joint_from_animal_repeats(empty_pool)
        conditional = derive_conditionals(rebuilt["joint"])
        self.assertEqual(conditional["source_status"], "no_source")
        self.assertIsNone(conditional["prior"])
        self.assertTrue(all(value is None for value in conditional["history"].values()))
        self.assertTrue(all(value is None for value in conditional["current"].values()))
        target = {"t": {"states": {"S0": -1, "S1": 0, "S2": 1}}}
        losses = unit_losses(target, ["t"], conditional)
        self.assertIsNone(losses["history"])
        self.assertIsNone(losses["current"])
        self.assertIsNone(losses["prior"])
        self.assertIsNone(losses["delta"])

    def test_m0_to_mstar_recomputes_baseline_on_shared_ids(self):
        u0_donors = {
            "a0": [row("a0r", -1, 0, -1)],
            "b0": [row("b0r", 1, 0, 1)],
            "c0": [row("c0r", 1, 0, 1)],
            "d0": [row("d0r", 1, 0, 1)],
        }
        u1_donors = {
            "a1": [row("a1r", -1, 0, 1)],
            "b1": [row("b1r", 1, 0, 0)],
        }
        target_u0 = {"r0": {"states": {"S0": -1, "S1": 0, "S2": -1}}}
        target_u1 = {"r1": {"states": {"S0": -1, "S1": 0, "S2": -1}}}
        u0 = unit_losses(
            target_u0, ["r0"],
            derive_conditionals(rebuild_joint_from_animal_repeats(u0_donors)["joint"]),
        )
        u1_baseline = unit_losses(
            target_u1, ["r1"],
            derive_conditionals(rebuild_joint_from_animal_repeats(u1_donors)["joint"]),
        )
        action, retained_u1 = scenario_donors("b1", u1_donors)
        self.assertEqual(action, "affected")
        u1_scenario = unit_losses(
            target_u1, ["r1"],
            derive_conditionals(rebuild_joint_from_animal_repeats(retained_u1)["joint"]),
        )

        m0 = {"u0", "u1"}
        mstar = shared_complete_mask(m0, [{"u1"}])
        baseline = {"u0": u0, "u1": u1_baseline}
        scenario = {"u1": u1_scenario}
        baseline_m0 = same_mask_risk_summary(baseline, m0)
        baseline_mstar = same_mask_risk_summary(baseline, mstar)
        scenario_mstar = same_mask_risk_summary(scenario, mstar)
        self.assertEqual(baseline_m0["delta"]["mean"], Fraction(-5, 16))
        self.assertEqual(baseline_mstar["delta"]["mean"], Fraction(1, 2))
        self.assertEqual(scenario_mstar["delta"]["mean"], Fraction(0))
        self.assertFalse(negative_to_nonnegative_flip(
            baseline_mstar["delta"]["mean"], scenario_mstar["delta"]["mean"]
        ))
        empty = same_mask_risk_summary(baseline, set())
        self.assertEqual(empty["delta"]["n"], 0)
        self.assertIsNone(empty["delta"]["mean"])

    def test_all_expected_repeats_and_record_first_brier_are_required(self):
        donors = {
            "dA": [row("source_a", -1, 0, -1)],
            "dB": [row("source_b", 1, 0, 1)],
        }
        conditional = derive_conditionals(rebuild_joint_from_animal_repeats(donors)["joint"])
        targets = {
            "r1": {"states": {"S0": -1, "S1": 0, "S2": -1}},
            "r2": {"states": {"S0": 1, "S1": 0, "S2": -1}},
        }
        incomplete = unit_losses(targets, ["r1", "r2", "r3"], conditional)
        self.assertEqual(incomplete["status"], "missing_expected_repeat")
        self.assertIsNone(incomplete["history"])

        complete = unit_losses(targets, ["r1", "r2"], conditional)
        self.assertEqual(complete["history"], Fraction(1))
        self.assertEqual(complete["current"], Fraction(1, 2))
        self.assertEqual(complete["delta"], Fraction(1, 2))
        self.assertEqual(complete["tv"], Fraction(1, 2))
        per_record_mean = sum(
            complete["record_scores"][record_id]["history"]["brier"]
            for record_id in ("r1", "r2")
        ) / 2
        self.assertEqual(complete["history"], per_record_mean)
        mean_forecast = tuple(Fraction(1, 2) if state in (-1, 1) else Fraction(0)
                              for state in CLASSES)
        brier_after_illegal_vector_average = sum(
            (mean_forecast[index] - int(state == -1)) ** 2
            for index, state in enumerate(CLASSES)
        )
        self.assertEqual(brier_after_illegal_vector_average, Fraction(1, 2))
        self.assertNotEqual(complete["history"], brier_after_illegal_vector_average)

    def test_deletion_tv_is_record_first_and_uses_only_both_defined_repeats(self):
        donors = {
            "animal_a": [row("a", -1, 0, -1)],
            "animal_b": [row("b", -1, 0, 1)],
            "animal_c": [row("c", 1, 1, 1)],
        }
        original = rebuild_joint_from_animal_repeats(donors)
        action, retained = scenario_donors("animal_b", donors)
        deleted = rebuild_joint_from_animal_repeats(retained)
        self.assertEqual(action, "affected")

        targets = {
            "r1": {"states": {"S0": -1, "S1": 0, "S2": 1}},
            "r2": {"states": {"S0": 1, "S1": 1, "S2": -1}},
        }
        baseline_conditionals = derive_conditionals(original["joint"])
        deleted_conditionals = derive_conditionals(deleted["joint"])
        baseline_records = {
            record_id: record_forecasts(record["states"], baseline_conditionals)
            for record_id, record in targets.items()
        }
        deleted_records = {
            record_id: record_forecasts(record["states"], deleted_conditionals)
            for record_id, record in targets.items()
        }
        tv = unit_deletion_tvs(baseline_records, deleted_records, ["r1", "r2"])
        self.assertEqual(tv["status"], "defined")
        self.assertEqual(tv["record_tvs"]["history"]["r1"], Fraction(1, 2))
        self.assertEqual(tv["record_tvs"]["history"]["r2"], Fraction(0))
        self.assertEqual(tv["models"]["history"]["tv_mean"], Fraction(1, 4))
        self.assertEqual(tv["models"]["current"]["tv_mean"], Fraction(1, 4))
        self.assertEqual(tv["models"]["prior"]["tv_mean"], Fraction(1, 6))
        missing = unit_deletion_tvs(baseline_records, deleted_records, ["r1", "r2", "r3"])
        self.assertEqual(missing["status"], "missing_expected_repeat")
        self.assertIsNone(missing["models"]["history"]["tv_mean"])

    def test_active_scenario_uses_original_eligibility_even_when_rebuilt_J_and_risk_do_not_change(self):
        donors = {
            "animal_j": [row("j1", -1, 0, 1)],
            "animal_k": [row("k1", -1, 0, 1)],
        }
        original = rebuild_joint_from_animal_repeats(donors)
        action, retained = scenario_donors("animal_j", donors)
        deleted = rebuild_joint_from_animal_repeats(retained)
        self.assertEqual(action, "affected")
        self.assertEqual(original["joint"], deleted["joint"])
        target = {"target": {"states": {"S0": -1, "S1": 0, "S2": -1}}}
        baseline_losses = unit_losses(
            target, ["target"], derive_conditionals(original["joint"])
        )
        deleted_losses = unit_losses(
            target, ["target"], derive_conditionals(deleted["joint"])
        )
        self.assertEqual(baseline_losses["history"], Fraction(2))
        self.assertEqual(baseline_losses["current"], Fraction(2))
        self.assertEqual(baseline_losses["prior"], Fraction(2))
        self.assertEqual(baseline_losses["delta"], deleted_losses["delta"])
        self.assertEqual(active_scenarios(
            {"unit"}, {"unit": {"animal_j": {"animal_j", "animal_k"}}}
        ), {"animal_j"})

    def test_pair_rho_uses_whole_donor_mass_and_preserves_ties(self):
        donors = {
            "animal_A": [row("a1", -1, 0, 1), row("a2", -1, 0, -1)],
            "animal_B": [row("b1", -1, 0, 1)],
            "animal_C": [row("c1", 1, 0, 1)],
        }
        rebuilt = rebuild_joint_from_animal_repeats(donors)
        pair = pair_donor_contributions(donors, rebuilt["record_weights"], (-1, 0), rebuilt["joint"])
        self.assertEqual(pair["pair_mass"], Fraction(2, 3))
        self.assertEqual(pair["donor_contributions"], {
            "animal_A": Fraction(1, 3), "animal_B": Fraction(1, 3)
        })
        self.assertEqual(pair["rho"], {"animal_A": Fraction(1, 2), "animal_B": Fraction(1, 2)})
        self.assertEqual(pair["max_rho"], Fraction(1, 2))
        self.assertEqual(pair["max_animal_ids"], ["animal_A", "animal_B"])

        empty_pair = pair_donor_contributions(donors, rebuilt["record_weights"], (0, 0), rebuilt["joint"])
        self.assertEqual(empty_pair["pair_mass"], 0)
        self.assertIsNone(empty_pair["rho"])
        self.assertIsNone(empty_pair["max_rho"])
        self.assertEqual(empty_pair["max_animal_ids"], [])

    def test_endpoint_empty_and_constant_domains_are_explicit(self):
        records = {"u": {"r1": {"states": {"S0": 1, "S1": 1, "S2": 1}},
                          "r2": {"states": {"S0": -1, "S1": 1, "S2": 1}}}}
        expected = {"u": ["r1", "r2"]}
        empty = endpoint_domain([], records, expected, {})
        self.assertEqual(empty["status"], "unknown_empty_domain")
        self.assertIsNone(empty["zero_prior_loss_ceiling"])
        self.assertEqual(empty["zero_prior_loss_ceiling_status"], "unknown_empty_domain")

        constant = endpoint_domain(["u"], records, expected, {"u": Fraction(0)})
        self.assertEqual(constant["status"], "observed")
        self.assertEqual(constant["class_counts"], {"-1": 0, "0": 0, "1": 2})
        self.assertTrue(constant["constant"])
        self.assertTrue(constant["zero_prior_loss_ceiling"])
        self.assertEqual(constant["zero_prior_loss_ceiling_status"], "observed_zero_loss_ceiling")

        nonzero = endpoint_domain(["u"], records, expected, {"u": Fraction(1, 4)})
        self.assertTrue(nonzero["constant"])
        self.assertFalse(nonzero["zero_prior_loss_ceiling"])
        self.assertEqual(nonzero["zero_prior_loss_ceiling_status"], "not_zero_prior_loss_ceiling")

        undefined_prior = endpoint_domain(["u"], records, expected, {"u": None})
        self.assertEqual(undefined_prior["zero_prior_loss_ceiling_status"], "unknown_prior_loss")
        self.assertIsNone(undefined_prior["zero_prior_loss_ceiling"])


if __name__ == "__main__":
    unittest.main()

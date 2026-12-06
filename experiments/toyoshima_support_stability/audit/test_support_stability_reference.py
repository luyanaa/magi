from __future__ import annotations

import math
import unittest
from fractions import Fraction

from experiments.toyoshima_support_stability.audit.support_stability_reference import (
    AuditInputError,
    AuditMismatchError,
    Risk,
    _validate_pinned_snapshot_counts,
    aggregate_stored_leverage,
    analyze_snapshot,
    compare_producer_payload,
    outside_source_interval_mass,
    spearman_rho,
    summarize_association,
    summarize_contrast,
)


def _small_snapshot() -> dict[str, object]:
    unit_specs = (
        ("u1", "a1", "scored", ("r1a", "r1b"), 4, -3.0, 1.0),
        ("u2", "a2", "scored", ("r2",), 1, 1.0, 2.0),
        ("u3", "a3", "scored", ("r3",), 1, -2.0, 3.0),
        ("u4", "a4", "unsupported_target_unit", ("r4",), 0, None, None),
    )
    episode_specs = (
        ("e1a", "u1", "a1", "r1a", 0, "1/2", -3.0, 2.0),
        ("e1b0", "u1", "a1", "r1b", 0, "1/6", -2.0, 8.0),
        ("e1b1", "u1", "a1", "r1b", 1, "1/6", -1.0, 8.0),
        ("e1b2", "u1", "a1", "r1b", 2, "1/6", 0.0, 8.0),
        ("e2", "u2", "a2", "r2", 0, "1", 1.0, 2.0),
        ("e3", "u3", "a3", "r3", 0, "1", 2.0, 3.0),
        ("e4", "u4", "a4", "r4", 0, "1", 3.0, None),
    )
    units_by_id = {spec[0]: spec for spec in unit_specs}
    unit_rows = []
    for unit_id, animal, status, record_ids, scored_count, h_no_p, h_vs_q in unit_specs:
        scored = status == "scored"
        bh_loss = None if not scored else 5.0 + h_no_p
        unit_rows.append({
            "target_unit_id": unit_id,
            "animal": animal,
            "AN": 0,
            "neuron": "ASEL",
            "status": status,
            "scored_episode_count": scored_count,
            "expected_record_ids": list(record_ids),
            "losses": (
                {"B0": 8.0, "B1": 5.0, "BH": bh_loss, "BQ": bh_loss - h_vs_q}
                if scored else {"B0": None, "B1": None, "BH": None, "BQ": None}
            ),
            "contrasts": {"H_noP": h_no_p, "H_vs_Q": h_vs_q} if scored else None,
        })

    episode_rows = []
    block_rows = []
    record_rows_by_id: dict[str, dict[str, object]] = {}
    for episode_id, unit_id, animal, record_id, anchor, weight, psi, leverage in episode_specs:
        status = units_by_id[unit_id][2]
        episode_rows.append({
            "episode_id": episode_id,
            "target_unit_id": unit_id,
            "animal": animal,
            "AN": 0,
            "neuron": "ASEL",
            "record_id": record_id,
            "anchor_index": anchor,
            "target_weight_exact": weight,
            "target_status": status,
            "block_refs": {"C": f"c-{episode_id}"},
            "models": (
                {
                    "B1": {"weighted_leverage": leverage},
                    "BQ": {"weighted_leverage": leverage},
                }
                if leverage is not None else {}
            ),
        })
        block_rows.append({
            "block_id": f"c-{episode_id}",
            "status": "supported",
            "sign": 1,
            "psi": psi,
        })
        record_rows_by_id[record_id] = {
            "record_neuron_id": f"rn-{record_id}",
            "record_id": record_id,
            "AN": 0,
            "neuron": "ASEL",
            "status": status,
        }

    source_fold_rows = [
        {
            "target_unit_id": "u1",
            "source_episode_weights": [
                {"episode_id": "e2", "weight_exact": "1/2"},
                {"episode_id": "e3", "weight_exact": "1/2"},
            ],
        },
        {
            "target_unit_id": "u2",
            "source_episode_weights": [
                {"episode_id": "e1a", "weight_exact": "1/4"},
                {"episode_id": "e1b0", "weight_exact": "1/12"},
                {"episode_id": "e1b1", "weight_exact": "1/12"},
                {"episode_id": "e1b2", "weight_exact": "1/12"},
                {"episode_id": "e3", "weight_exact": "1/2"},
            ],
        },
        {
            "target_unit_id": "u3",
            "source_episode_weights": [
                {"episode_id": "e1a", "weight_exact": "1/4"},
                {"episode_id": "e1b0", "weight_exact": "1/12"},
                {"episode_id": "e1b1", "weight_exact": "1/12"},
                {"episode_id": "e1b2", "weight_exact": "1/12"},
                {"episode_id": "e2", "weight_exact": "1/2"},
            ],
        },
        {
            "target_unit_id": "u4",
            "source_episode_weights": [
                {"episode_id": "e1a", "weight_exact": "1/4"},
                {"episode_id": "e1b0", "weight_exact": "1/12"},
                {"episode_id": "e1b1", "weight_exact": "1/12"},
                {"episode_id": "e1b2", "weight_exact": "1/12"},
                {"episode_id": "e2", "weight_exact": "1/2"},
            ],
        },
    ]
    return {
        "schema": "toyoshima_current_quadratic_results_v1",
        "phase": "full",
        "block_rows": block_rows,
        "episode_rows": episode_rows,
        "source_fold_rows": source_fold_rows,
        "record_rows": list(record_rows_by_id.values()),
        "unit_rows": unit_rows,
        "stratum_rows": [{
            "stratum_id": "AN=0|neuron=ASEL",
            "AN": 0,
            "neuron": "ASEL",
            "expected_units": 4,
            "mean_loss": 1.0,
            "secondary_mean_contrast": {"BH_minus_B0": -2.0},
        }],
    }


class SupportStabilityReferenceTests(unittest.TestCase):
    def test_nested_target_weights_not_naive_episode_average(self) -> None:
        episodes = [
            {"episode_id": "a0", "record_id": "a", "anchor_index": 0, "target_weight_exact": "1/2", "models": {"B1": {"weighted_leverage": 2.0}}},
            {"episode_id": "b0", "record_id": "b", "anchor_index": 0, "target_weight_exact": "1/6", "models": {"B1": {"weighted_leverage": 8.0}}},
            {"episode_id": "b1", "record_id": "b", "anchor_index": 1, "target_weight_exact": "1/6", "models": {"B1": {"weighted_leverage": 8.0}}},
            {"episode_id": "b2", "record_id": "b", "anchor_index": 2, "target_weight_exact": "1/6", "models": {"B1": {"weighted_leverage": 8.0}}},
        ]
        risk = aggregate_stored_leverage(episodes, "B1")

        self.assertEqual(risk.exact, Fraction(5))
        self.assertEqual(risk.value, 5.0)
        self.assertEqual(math.fsum(row["models"]["B1"]["weighted_leverage"] for row in episodes) / 4, 6.5)
        missing = aggregate_stored_leverage(
            [
                {"episode_id": "a0", "record_id": "a", "anchor_index": 0, "target_weight_exact": "1/2", "models": {"B1": {"weighted_leverage": 2.0}}},
                {"episode_id": "a1", "record_id": "a", "anchor_index": 1, "target_weight_exact": "1/2", "models": {"B1": {"weighted_leverage": None}}},
            ],
            "B1",
        )
        self.assertIsNone(missing.exact)
        self.assertEqual(missing.reason, "missing_B1_leverage")

    def test_same_sign_interval_mass_includes_endpoints_and_uses_nested_weights(self) -> None:
        risk = outside_source_interval_mass(
            {1: [1.0, 3.0]},
            [
                ("a", 0, 1, 3.0, "1/2"),
                ("b", 0, 1, 0.0, "1/6"),
                ("b", 1, 1, 2.0, "1/6"),
                ("b", 2, 1, 4.0, "1/6"),
            ],
        )
        self.assertEqual(risk.exact, Fraction(1, 3))

        singleton = outside_source_interval_mass(
            {1: [2.0, 2.0]},
            [
                ("a", 0, 1, 2.0, "1/2"),
                ("b", 0, 1, math.nextafter(2.0, math.inf), "1/2"),
            ],
        )
        self.assertEqual(singleton.exact, Fraction(1, 2))
        self.assertEqual(singleton.reason, None)

    def test_missing_sign_interval_is_not_zero_support_risk(self) -> None:
        risk = outside_source_interval_mass(
            {1: [1.0, 3.0]},
            [
                ("a", 0, 1, 2.0, "1/2"),
                ("a", 1, -1, 0.0, "1/2"),
            ],
        )
        self.assertIsNone(risk.exact)
        self.assertEqual(risk.reason, "missing_same_sign_source_interval")

    def test_tied_average_ranks_and_prespecified_null_reasons(self) -> None:
        rho, reasons = spearman_rho(
            [Fraction(1), Fraction(1), Fraction(0)],
            [-3.0, -2.0, 1.0],
        )
        self.assertEqual(reasons, [])
        self.assertAlmostEqual(rho, -math.sqrt(3) / 2, places=15)
        rho, reasons = spearman_rho(
            [Fraction(0), Fraction(1), Fraction(2), Fraction(3)],
            [2.0, 4.0, 1.0, 3.0],
        )
        self.assertEqual(rho, 0.0)
        self.assertEqual(reasons, [])

        rho, reasons = spearman_rho([Fraction(0), Fraction(1)], [-1.0, 1.0])
        self.assertIsNone(rho)
        self.assertEqual(reasons, ["prespecified_min_pairs_n_lt_3"])

        rho, reasons = spearman_rho([Fraction(1)] * 3, [-1.0, 0.0, 1.0])
        self.assertIsNone(rho)
        self.assertEqual(reasons, ["constant_risk"])

        rho, reasons = spearman_rho([Fraction(0), Fraction(1), Fraction(2)], [1.0] * 3)
        self.assertIsNone(rho)
        self.assertEqual(reasons, ["constant_contrast"])

    def test_missing_risk_does_not_change_score_or_leave_one_domain(self) -> None:
        units = [
            {"target_unit_id": "u1", "animal": "1", "status": "scored", "contrasts": {"H_noP": -3.0}},
            {"target_unit_id": "u2", "animal": "2", "status": "scored", "contrasts": {"H_noP": -2.0}},
            {"target_unit_id": "u3", "animal": "3", "status": "scored", "contrasts": {"H_noP": 1.0}},
            {"target_unit_id": "u4", "animal": "4", "status": "unsupported_target_unit", "contrasts": None},
        ]
        risks = {
            "u1": {"B1_target_leverage": Risk(Fraction(1))},
            "u2": {"B1_target_leverage": Risk(None, "missing_B1_leverage")},
            "u3": {"B1_target_leverage": Risk(Fraction(0))},
            "u4": {"B1_target_leverage": Risk(None, "unsupported_target_unit")},
        }

        score_summary = summarize_contrast(units, "H_noP")
        association = summarize_association(units, risks, "H_noP", "B1_target_leverage")

        self.assertEqual(score_summary["scored_units"], 3)
        self.assertEqual(score_summary["unsupported_units"], 1)
        self.assertAlmostEqual(score_summary["full_mean"], -4.0 / 3.0)
        self.assertEqual(association["n_pairs"], 2)
        self.assertIsNone(association["rho"])
        self.assertEqual(association["null_reasons"], ["prespecified_min_pairs_n_lt_3"])
        loo = {row["target_unit_id"]: row for row in score_summary["loo_by_omitted_unit"]}
        self.assertEqual([loo[key]["mean"] for key in ("u1", "u2", "u3")], [-0.5, -1.0, -2.5])
        self.assertIsNone(loo["u4"]["mean"])
        self.assertEqual(loo["u4"]["reason"], "unsupported_target_unit")

    def test_single_scored_unit_has_null_leave_one_mean(self) -> None:
        summary = summarize_contrast(
            [{"target_unit_id": "u1", "animal": "1", "status": "scored", "contrasts": {"H_vs_Q": 0.0}}],
            "H_vs_Q",
        )
        self.assertEqual(summary["full_mean"], 0.0)
        self.assertIsNone(summary["loo_mean_range"])
        self.assertEqual(summary["loo_reason"], "fewer_than_two_scored_units")
        self.assertIsNone(summary["loo_by_omitted_unit"][0]["mean"])

    def test_complete_small_snapshot_consumer_path(self) -> None:
        payload = _small_snapshot()
        expected = {
            "row_counts": {
                "block_rows": 7,
                "episode_rows": 7,
                "source_fold_rows": 4,
                "record_rows": 5,
                "unit_rows": 4,
                "stratum_rows": 1,
            },
            "units": {"scored": 3, "unsupported": 1, "total": 4},
            "records": {"scored": 4, "unsupported": 1, "total": 5},
            "episodes": {"scored": 6, "unsupported": 1, "total": 7},
            "strata": {
                "count": 1,
                "expected_units": {"AN=0|neuron=ASEL": 4},
            },
        }
        _validate_pinned_snapshot_counts(payload, expected)
        result = analyze_snapshot(payload)

        risks = {row["target_unit_id"]: row["risks"] for row in result["unit_risks"]}
        self.assertEqual(
            [risks[f"u{index}"]["B1_target_leverage"]["exact"] for index in (1, 2, 3)],
            ["5", "2", "3"],
        )
        self.assertEqual(
            [risks[f"u{index}"]["BQ_target_leverage"]["exact"] for index in (1, 2, 3)],
            ["5", "2", "3"],
        )
        self.assertEqual(
            [risks[f"u{index}"]["same_sign_C_outside_mass"]["exact"] for index in (1, 2, 3)],
            ["1", "0", "1"],
        )
        for risk in risks["u4"].values():
            self.assertIsNone(risk["exact"])
            self.assertEqual(risk["reason"], "unsupported_target_unit")

        stratum = result["strata"][0]
        correlations = {
            (row["contrast"], row["risk"]): row
            for row in stratum["correlations"]
        }
        self.assertEqual(correlations[("H_noP", "B1_target_leverage")]["rho"], -1.0)
        self.assertAlmostEqual(
            correlations[("H_noP", "same_sign_C_outside_mass")]["rho"],
            -math.sqrt(3) / 2,
            places=15,
        )
        self.assertEqual(correlations[("H_vs_Q", "BQ_target_leverage")]["rho"], -0.5)
        self.assertEqual(correlations[("H_vs_Q", "same_sign_C_outside_mass")]["rho"], 0.0)
        self.assertTrue(all(row["n_pairs"] == 3 for row in correlations.values()))
        for row in correlations.values():
            self.assertEqual(row["null_reasons"], [])

        h_no_p = stratum["contrasts"]["H_noP"]
        self.assertAlmostEqual(h_no_p["full_mean"], -4.0 / 3.0)
        self.assertEqual(h_no_p["median"], -2.0)
        self.assertEqual(h_no_p["sign_counts"], {"negative": 2, "zero": 0, "positive": 1})
        loo = {row["target_unit_id"]: row for row in h_no_p["loo_by_omitted_unit"]}
        self.assertEqual([loo[key]["mean"] for key in ("u1", "u2", "u3")], [-0.5, -2.5, -1.0])
        self.assertEqual(h_no_p["loo_mean_range"], {"min": -2.5, "max": -0.5})
        self.assertEqual(h_no_p["loo_mean_sign_counts"], {"negative": 3, "zero": 0, "positive": 0})
        self.assertIsNone(loo["u4"]["mean"])
        self.assertEqual(loo["u4"]["reason"], "unsupported_target_unit")

        interval_rows = {
            (row["target_unit_id"], row["sign"]): row
            for row in result["source_interval_rows"]
        }
        self.assertEqual(
            interval_rows[("u1", 1)],
            {
                "target_unit_id": "u1",
                "sign": 1,
                "min": 1.0,
                "max": 2.0,
                "source_episode_count": 2,
                "source_weight_mass_exact": "1",
                "source_episode_ids": ["e2", "e3"],
            },
        )
        self.assertEqual(interval_rows[("u2", 1)]["min"], -3.0)
        self.assertEqual(interval_rows[("u2", 1)]["max"], 2.0)
        episode_details = {row["episode_id"]: row for row in result["episode_risk_rows"]}
        self.assertTrue(all(episode_details[episode_id]["outside_source_interval"] for episode_id in ("e1a", "e1b0", "e1b1", "e1b2")))
        self.assertFalse(episode_details["e2"]["outside_source_interval"])
        self.assertTrue(episode_details["e3"]["outside_source_interval"])
        self.assertIsNone(episode_details["e4"]["outside_source_interval"])
        self.assertEqual(episode_details["e1a"]["exact_contribution"]["B1"], "1")
        self.assertEqual(episode_details["e1b0"]["exact_contribution"]["B1"], "4/3")
        self.assertEqual(episode_details["e1a"]["c_block_id"], "c-e1a")

        producer_like = {
            **result,
            "schema": "producer_result_with_a_different_root_schema",
            "provenance": {"producer": "fast"},
        }
        first_unit = producer_like["unit_risks"][0]
        near_risks = dict(first_unit["risks"])
        near_risks["B1_target_leverage"] = {
            **near_risks["B1_target_leverage"],
            "value": near_risks["B1_target_leverage"]["value"] + 5e-13,
        }
        near_unit = {**first_unit, "risks": near_risks}
        producer_like = {
            **producer_like,
            "unit_risks": [near_unit, *producer_like["unit_risks"][1:]],
        }
        compare_producer_payload(result, producer_like)

        first_unit = producer_like["unit_risks"][0]
        altered_risks = dict(first_unit["risks"])
        altered_risks["B1_target_leverage"] = {
            **altered_risks["B1_target_leverage"],
            "exact": "999",
        }
        altered_unit = {**first_unit, "risks": altered_risks}
        altered_producer = {
            **producer_like,
            "unit_risks": [altered_unit, *producer_like["unit_risks"][1:]],
        }
        with self.assertRaisesRegex(AuditMismatchError, "unit_risks"):
            compare_producer_payload(result, altered_producer)

        first_stratum = producer_like["strata"][0]
        altered_stratum = {**first_stratum, "mean_loss": 999.0}
        altered_producer = {**producer_like, "strata": [altered_stratum]}
        with self.assertRaisesRegex(AuditMismatchError, "strata"):
            compare_producer_payload(result, altered_producer)

        with self.assertRaises(AuditInputError):
            _validate_pinned_snapshot_counts(
                payload,
                {**expected, "row_counts": {**expected["row_counts"], "unit_rows": 860}},
            )


if __name__ == "__main__":
    unittest.main()

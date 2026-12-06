"""Synthetic end-to-end producer API proof; independent math is the oracle."""

from fractions import Fraction
import math
import unittest

from experiments.toyoshima_state_sufficiency import runner, state_core
from experiments.toyoshima_state_sufficiency.audit.independent_math import fit_weighted_ols as reference_fit


MODELS = ("B0", "B1", "B2", "B3")
UNIT_ID = "animal=1|AN=0|neuron=ASEL"


def _episode_id(record_id: str, anchor_index: int) -> str:
    return f"record={record_id}|anchor={anchor_index}|neuron=ASEL"


def _close(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError(f"{actual!r} != {expected!r} within 1e-10")


class ProducerInterfaceTests(unittest.TestCase):
    def test_scores_nested_target_and_summarizes_target_unit_id(self):
        # Four source rows: two donors, one expected record each, two anchors each.
        source_metadata = [
            {"animal": "d1", "record_id": "s1", "anchor_index": 0},
            {"animal": "d1", "record_id": "s1", "anchor_index": 1},
            {"animal": "d2", "record_id": "s2", "anchor_index": 0},
            {"animal": "d2", "record_id": "s2", "anchor_index": 1},
        ]
        source_weights = state_core.hierarchical_source_weights(
            source_metadata,
            ("d1", "d2"),
            {"d1": ("s1",), "d2": ("s2",)},
            {"s1": 2, "s2": 2},
        )
        expected_source_weights = (Fraction(1, 4),) * 4
        self.assertEqual(source_weights, expected_source_weights)

        source_context = (
            (1.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (2.0, 1.0, 1.0),
        )
        source_y = (7.0, 9.0, 10.0, 16.0)  # 5 + 2*psi_C + 3*psi_P + 4*psi_H
        categories = (1,)
        producer_fits = {}
        for model in MODELS:
            rows = []
            for psi_c, psi_p, psi_h in source_context:
                row, _, status = state_core.predictor_row(
                    model, 1, psi_c, psi_p, psi_h, categories
                )
                self.assertEqual(status, "supported")
                rows.append(row)
            producer_fit = state_core.fit_weighted_ols(
                rows, source_y, source_weights, state_core.model_columns(model, categories)
            )
            self.assertEqual(producer_fit.status, "full_rank")
            producer_fits[model] = producer_fit

        record_meta = {"r1": {"anchor_count": 2}, "r2": {"anchor_count": 1}}
        slots = {
            "record_meta": record_meta,
            "anchor_counts": {"r1": 2, "r2": 1},
            "anchor_ids_by_record": {"r1": ("0", "1"), "r2": ("0",)},
        }
        target_values = {
            ("r1", 0): (1.5, 0.25, 0.2, 9.0, Fraction(81)),
            ("r1", 1): (1.8, 0.75, 0.4, 10.0, Fraction(100)),
            ("r2", 0): (1.2, 0.5, 0.75, 9.8, Fraction(2401, 25)),
        }
        target_weights = {
            ("r1", 0): Fraction(1, 4),
            ("r1", 1): Fraction(1, 4),
            ("r2", 0): Fraction(1, 2),
        }
        episode_data = {}
        episode_output_by_id = {}
        for (record_id, anchor_index), (psi_c, psi_p, psi_h, psi_f, psi_f_squared) in target_values.items():
            key = _episode_id(record_id, anchor_index)
            episode_data[key] = {
                "status": "supported",
                "record_id": record_id,
                "sign_C": 1,
                "psi_C": psi_c,
                "psi_P": psi_p,
                "psi_H": psi_h,
                "psi_F": psi_f,
                "exact_pair_F": (1, psi_f_squared),
            }
            target_weight = target_weights[(record_id, anchor_index)]
            episode_output_by_id[key] = {
                "record_id": record_id,
                "anchor_index": anchor_index,
                "target_weight_exact": state_core.fraction_text(target_weight),
                "target_status": "not_processed",
                "models": {
                    model: {
                        "status": "not_run",
                        "prediction": None,
                        "loss": None,
                        "weighted_leverage": None,
                    }
                    for model in MODELS
                },
            }

        unit = {
            "target_unit_id": UNIT_ID,
            "animal": "1",
            "AN": 0,
            "neuron": "ASEL",
            "expected_record_ids": ("r1", "r2"),
        }
        source_ranges = {
            "psi_C": {"min": 1.0, "max": 2.0},
            "psi_P": {"min": 0.0, "max": 1.0},
            "psi_H": {"min": 0.0, "max": 1.0},
            "psi_F": {"min": 7.0, "max": 16.0},
        }

        status, aggregate, target_summary_rows = runner._score_requested_unit(
            unit,
            slots,
            episode_data,
            episode_output_by_id,
            producer_fits,
            categories,
            source_ranges,
        )
        self.assertEqual(status, "scored")
        self.assertIsNotNone(aggregate)
        self.assertEqual(
            [row["weight"] for row in target_summary_rows],
            [Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)],
        )
        self.assertEqual({row["target_unit_id"] for row in target_summary_rows}, {UNIT_ID})

        # Rebuild the four model designs and query predictions independently.
        query_context = [target_values[key][:3] for key in (("r1", 0), ("r1", 1), ("r2", 0))]
        query_y = [target_values[key][3] for key in (("r1", 0), ("r1", 1), ("r2", 0))]
        independent = {}
        independent_losses = {}
        for model, context_count in zip(MODELS, (0, 1, 2, 3)):
            source_X = [
                [1.0, *context[:context_count]] for context in source_context
            ]
            query_X = [
                [1.0, *context[:context_count]] for context in query_context
            ]
            fit = reference_fit(
                source_X,
                source_y,
                expected_source_weights,
                query_X,
            )
            self.assertEqual(fit.status.value, "full_rank")
            independent[model] = fit
            independent_losses[model] = [
                (target - prediction) ** 2
                for target, prediction in zip(query_y, fit.predictions)
            ]
            for index, key in enumerate(("r1", "r1", "r2")):
                anchor = (0, 1, 0)[index]
                output = episode_output_by_id[_episode_id(key, anchor)]["models"][model]
                _close(output["prediction"], float(fit.predictions[index]))
                _close(output["loss"], float(independent_losses[model][index]))
                _close(output["weighted_leverage"], float(fit.leverage[index]))
                self.assertEqual(output["status"], "scored")

        expected_record_losses = {
            model: (
                sum(independent_losses[model][:2]) / 2,
                independent_losses[model][2],
            )
            for model in MODELS
        }
        expected_unit_losses = {
            model: (expected_record_losses[model][0] + expected_record_losses[model][1]) / 2
            for model in MODELS
        }
        for model in MODELS:
            _close(aggregate["record_losses"][0][model], expected_record_losses[model][0])
            _close(aggregate["record_losses"][1][model], expected_record_losses[model][1])
            _close(aggregate["losses"][model], expected_unit_losses[model])

        unit_row = {
            "target_unit_id": UNIT_ID,
            "animal": "1",
            "AN": 0,
            "neuron": "ASEL",
            "expected_record_ids": ["r1", "r2"],
            "requested": True,
            "status": "scored",
            "complete_estimable": True,
            "scored_episode_count": 3,
            "losses": aggregate["losses"],
            "deltas": state_core.unit_deltas(aggregate["losses"]),
        }
        # The real target_unit_id consumer receives no obsolete `unit_id` alias.
        stratum_rows = runner.summarize_result_strata(
            [unit_row], target_summary_rows, phase="full"
        )
        self.assertEqual(len(stratum_rows), 8)
        summary = next(row for row in stratum_rows if row["AN"] == 0 and row["neuron"] == "ASEL")
        self.assertEqual(summary["status"], "complete_domain")
        self.assertEqual(summary["complete_estimable_units"], 1)
        self.assertEqual(summary["psi_F_range"], {"min": 9.0, "max": 10.0})
        self.assertFalse(summary["exact_constant_psi_F"])
        expected_mean = sum(float(target_weights[key]) * target_values[key][3] for key in target_values)
        expected_variance = sum(
            float(target_weights[key]) * (target_values[key][3] - expected_mean) ** 2
            for key in target_values
        )
        _close(summary["psi_F_weighted_population_variance"], expected_variance)
        expected_deltas = state_core.unit_deltas(expected_unit_losses)
        for name, expected in expected_deltas.items():
            _close(summary["primary_mean_delta"][name], expected)
        self.assertEqual(
            summary["delta_sign_counts"],
            {
                name: {
                    "negative": int(unit_row["deltas"][name] < 0),
                    "zero": int(unit_row["deltas"][name] == 0),
                    "positive": int(unit_row["deltas"][name] > 0),
                }
                for name in ("delta_C", "delta_P", "delta_H")
            },
        )


if __name__ == "__main__":
    unittest.main()

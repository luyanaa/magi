from __future__ import annotations

from fractions import Fraction
import math
import unittest

import numpy as np

from experiments.toyoshima_state_sufficiency import runner as study_runner
from experiments.toyoshima_state_sufficiency import state_core as core


class ExactStateTests(unittest.TestCase):
    def test_affine_positive_scale_invariance_with_nonuniform_cycle_centers(self) -> None:
        bounds = ((0, 2), (2, 5), (5, 9))
        values = np.asarray([0, 4, 1, 3, 2, 7, 1, 5, 2], dtype=np.float32)
        transformed = np.asarray([8 + 2 * frame + 4 * int(value) for frame, value in enumerate(values)], dtype=np.float32)
        original = core.block_state(values, bounds)
        changed = core.block_state(transformed, bounds)

        self.assertEqual(original.status, "supported")
        self.assertEqual(changed.status, "supported")
        self.assertEqual(original.sign, changed.sign)
        self.assertEqual(original.exact_constant_pair, changed.exact_constant_pair)
        self.assertTrue(math.isclose(original.psi, changed.psi, rel_tol=0.0, abs_tol=1e-15))
        self.assertEqual(original.cycle_centers, (Fraction(1, 2), Fraction(3, 1), Fraction(13, 2)))
        self.assertEqual(original.coefficients, (Fraction(7, 2), Fraction(-6, 1), Fraction(5, 2)))
        self.assertEqual(sum(original.coefficients), 0)
        self.assertEqual(sum(coefficient * center for coefficient, center in zip(original.coefficients, original.cycle_centers)), 0)

    def test_exact_zero_scale_is_unsupported_without_epsilon(self) -> None:
        state = core.block_state(np.full(9, 12, dtype=np.float32), ((0, 2), (2, 5), (5, 9)))
        self.assertEqual(state.status, "zero_scale")
        self.assertEqual(state.u_tilde, Fraction(0))
        self.assertEqual(state.s2, Fraction(0))
        self.assertIsNone(state.psi)
        self.assertEqual(state.sign, 0)
        self.assertIsNone(state.exact_constant_pair)

    def test_future_block_perturbation_cannot_change_same_anchor_predictors(self) -> None:
        bounds = ((0, 2), (2, 5), (5, 9))
        p = core.block_state(np.asarray([0, 1, 2, 3, 2, 5, 6, 4, 8], dtype=np.float32), bounds)
        h = core.block_state(np.asarray([1, 2, 3, 4, 6, 5, 7, 9, 8], dtype=np.float32), bounds)
        c = core.block_state(np.asarray([4, 1, 3, 7, 5, 8, 2, 9, 6], dtype=np.float32), bounds)
        f1 = core.block_state(np.asarray([0, 1, 3, 6, 10, 15, 21, 28, 36], dtype=np.float32), bounds)
        f2 = core.block_state(np.asarray([0, 0, 0, 0, 0, 0, 0, 0, 10], dtype=np.float32), bounds)
        categories = tuple(sorted({int(c.sign)}))

        episode1 = {"sign_C": int(c.sign), "psi_C": c.psi, "psi_P": p.psi, "psi_H": h.psi, "psi_F": f1.psi}
        episode2 = {"sign_C": int(c.sign), "psi_C": c.psi, "psi_P": p.psi, "psi_H": h.psi, "psi_F": f2.psi}
        rows1 = {model: core.predictor_row(model, episode1["sign_C"], episode1["psi_C"], episode1["psi_P"], episode1["psi_H"], categories) for model in core.MODEL_NAMES}
        rows2 = {model: core.predictor_row(model, episode2["sign_C"], episode2["psi_C"], episode2["psi_P"], episode2["psi_H"], categories) for model in core.MODEL_NAMES}
        self.assertEqual(rows1, rows2)
        self.assertNotEqual(episode1["psi_F"], episode2["psi_F"])
        self.assertEqual(set(rows1), set(core.MODEL_NAMES))

    def test_target_animal_holdout_removes_all_an_records(self) -> None:
        records = [
            {"sample_id": "15", "animal": "15", "anesthesia": 1},
            {"sample_id": "18", "animal": "15", "anesthesia": 0},
            {"sample_id": "17", "animal": "17", "anesthesia": 1},
            {"sample_id": "19", "animal": "17", "anesthesia": 0},
        ]
        self.assertEqual(core.holdout_record_ids(records, "15"), ("15", "18"))

    def test_hierarchical_weights_equalize_donors_records_and_anchors(self) -> None:
        source_episodes = [
            {"animal": "A", "record_id": "a1", "anchor_index": index} for index in range(2)
        ] + [
            {"animal": "A", "record_id": "a2", "anchor_index": index} for index in range(4)
        ] + [
            {"animal": "B", "record_id": "b1", "anchor_index": index} for index in range(4)
        ]
        source_weights = core.hierarchical_source_weights(
            source_episodes,
            ("A", "B"),
            {"A": ("a1", "a2"), "B": ("b1",)},
            {"a1": 2, "a2": 4, "b1": 4},
        )
        self.assertEqual(sum(source_weights, Fraction(0)), 1)
        animal_mass = {animal: Fraction(0) for animal in ("A", "B")}
        record_mass: dict[str, Fraction] = {}
        for episode, weight in zip(source_episodes, source_weights):
            animal_mass[episode["animal"]] += weight
            record_mass[episode["record_id"]] = record_mass.get(episode["record_id"], Fraction(0)) + weight
        self.assertEqual(animal_mass, {"A": Fraction(1, 2), "B": Fraction(1, 2)})
        self.assertEqual(record_mass, {"a1": Fraction(1, 4), "a2": Fraction(1, 4), "b1": Fraction(1, 2)})
        self.assertEqual(source_weights[:2], (Fraction(1, 8), Fraction(1, 8)))
        self.assertEqual(source_weights[2:6], (Fraction(1, 16),) * 4)

        target_episodes = [
            {"record_id": "t1", "anchor_index": index} for index in range(2)
        ] + [
            {"record_id": "t2", "anchor_index": index} for index in range(4)
        ]
        target_weights = core.hierarchical_target_weights(target_episodes, ("t1", "t2"), {"t1": 2, "t2": 4})
        self.assertEqual(target_weights, (Fraction(1, 4),) * 2 + (Fraction(1, 8),) * 4)
        self.assertEqual(sum(target_weights, Fraction(0)), 1)
        self.assertEqual(Fraction(1, 4) * 2, Fraction(1, 2))
        self.assertEqual(Fraction(1, 8) * 4, Fraction(1, 2))

        target_loss_rows = {
            ("t1", "a0"): {model: 1.0 for model in core.MODEL_NAMES},
            ("t1", "a1"): {model: 3.0 for model in core.MODEL_NAMES},
            **{("t2", f"b{index}"): {model: 10.0 for model in core.MODEL_NAMES} for index in range(4)},
        }
        target_mse = core.aggregate_target_unit_losses(
            ("t1", "t2"),
            {"t1": ("a0", "a1"), "t2": ("b0", "b1", "b2", "b3")},
            target_loss_rows,
            target_weights,
        )
        self.assertEqual(target_mse["status"], "complete")
        self.assertEqual(target_mse["record_losses"][0]["B0"], 2.0)
        self.assertEqual(target_mse["record_losses"][1]["B0"], 10.0)
        self.assertEqual(target_mse["losses"]["B0"], 6.0)
        with self.assertRaisesRegex(ValueError, "exact Fractions"):
            core.aggregate_target_unit_losses(
                ("t1", "t2"),
                {"t1": ("a0", "a1"), "t2": ("b0", "b1", "b2", "b3")},
                target_loss_rows,
                tuple(float(weight) for weight in target_weights),
            )

    def test_original_units_beta_matches_svd_scaled_prediction(self) -> None:
        x_rows = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, -1.0))
        y_values = tuple(2.0 * row[0] - 3.0 * row[1] for row in x_rows)
        fit = core.fit_weighted_ols(
            x_rows,
            y_values,
            (Fraction(1, 4),) * 4,
            ("x1", "x2"),
        )
        self.assertEqual(fit.status, "full_rank")
        self.assertTrue(math.isclose(fit.beta[0], 2.0, rel_tol=1e-14, abs_tol=1e-14))
        self.assertTrue(math.isclose(fit.beta[1], -3.0, rel_tol=1e-14, abs_tol=1e-14))
        prediction, leverage, status = core.predict_and_leverage(fit, (0.5, 2.0))
        self.assertEqual(status, "supported")
        self.assertTrue(math.isclose(prediction, -5.0, rel_tol=1e-14, abs_tol=1e-14))
        self.assertTrue(math.isfinite(leverage))

    def test_unseen_category_and_rank_failure_do_not_create_predictions(self) -> None:
        row, _, status = core.predictor_row("B0", 1, 0.0, 0.0, 0.0, (-1, 0))
        self.assertIsNone(row)
        self.assertEqual(status, "undefined_source_sign_category")

        weights = (Fraction(1, 3),) * 3
        fit = core.fit_weighted_ols(
            ((1.0, 1.0), (2.0, 2.0), (3.0, 3.0)),
            (1.0, 2.0, 4.0),
            weights,
            ("x1", "x2"),
        )
        self.assertEqual(fit.status, "rank_deficient")
        self.assertEqual(fit.rank, 1)
        self.assertIsNone(fit.beta)
        prediction, leverage, prediction_status = core.predict_and_leverage(fit, (2.0, 2.0))
        self.assertIsNone(prediction)
        self.assertIsNone(leverage)
        self.assertEqual(prediction_status, "rank_deficient")

        zero_norm = core.fit_weighted_ols(
            ((1.0, 0.0), (2.0, 0.0)),
            (1.0, 3.0),
            (Fraction(1, 2), Fraction(1, 2)),
            ("observed", "zero"),
        )
        self.assertEqual(zero_norm.rank, 1)
        self.assertEqual(zero_norm.nominal_df, 1)
        self.assertIsNone(zero_norm.beta)

    def test_missing_expected_anchor_or_repeat_makes_unit_incomplete(self) -> None:
        expected_records = ("r1", "r2")
        expected_anchors = {"r1": ("a0", "a1"), "r2": ("b0",)}
        complete_losses = {
            ("r1", "a0"): {model: 1.0 for model in core.MODEL_NAMES},
            ("r1", "a1"): {model: 3.0 for model in core.MODEL_NAMES},
            ("r2", "b0"): {model: 10.0 for model in core.MODEL_NAMES},
        }
        target_weights = (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2))
        complete = core.aggregate_target_unit_losses(expected_records, expected_anchors, complete_losses, target_weights)
        self.assertEqual(complete["status"], "complete")
        self.assertEqual(complete["losses"]["B0"], 6.0)
        missing_anchor = dict(complete_losses)
        missing_anchor.pop(("r1", "a1"))
        incomplete_anchor = core.aggregate_target_unit_losses(expected_records, expected_anchors, missing_anchor, target_weights)
        self.assertEqual(incomplete_anchor["status"], "incomplete_expected_anchors")
        self.assertIsNone(incomplete_anchor["losses"])
        missing_repeat = {key: value for key, value in complete_losses.items() if key[0] != "r2"}
        incomplete_repeat = core.aggregate_target_unit_losses(expected_records, expected_anchors, missing_repeat, target_weights)
        self.assertEqual(incomplete_repeat["status"], "incomplete_expected_anchors")
        self.assertIsNone(incomplete_repeat["losses"])

    def test_common_domain_primary_mean_exact_constant_and_empty(self) -> None:
        unit_rows = [
            {"target_unit_id": "u1", "status": "scored", "losses": {"B0": 2.0, "B1": 1.0, "B2": 4.0, "B3": 3.0}},
            {"target_unit_id": "u2", "status": "scored", "losses": {"B0": 1.0, "B1": 3.0, "B2": 2.0, "B3": 8.0}},
            {"target_unit_id": "u3", "status": "undefined_rank_deficient", "losses": None},
        ]
        episodes = [
            {"target_unit_id": "u1", "psi_F": 1.0, "exact_pair": (1, Fraction(1)), "weight": Fraction(1)},
            {"target_unit_id": "u2", "psi_F": 1.0, "exact_pair": (1, Fraction(1)), "weight": Fraction(1, 2)},
            {"target_unit_id": "u2", "psi_F": 1.000000001, "exact_pair": (1, Fraction(1000000001, 1000000000)), "weight": Fraction(1, 2)},
        ]
        summary = core.summarize_stratum(unit_rows, episodes)
        self.assertEqual(summary["complete_estimable_units"], 2)
        self.assertAlmostEqual(summary["primary_mean_delta"]["delta_C"], 0.5)
        self.assertEqual(summary["delta_range"]["delta_C"], {"min": -1.0, "max": 2.0})
        self.assertEqual(summary["delta_sign_counts"]["delta_C"], {"negative": 1, "zero": 0, "positive": 1})
        self.assertFalse(summary["exact_constant_psi_F"])

        exact_constant = core.summarize_stratum(
            [{"target_unit_id": "u1", "status": "scored", "losses": {"B0": 0.0, "B1": 0.0, "B2": 0.0, "B3": 0.0}}],
            [{"target_unit_id": "u1", "psi_F": 1.0, "exact_pair": (1, Fraction(1)), "weight": Fraction(1)}],
        )
        self.assertTrue(exact_constant["exact_constant_psi_F"])
        empty = core.summarize_stratum([], [])
        self.assertEqual(empty["complete_estimable_units"], 0)
        self.assertIsNone(empty["primary_mean_delta"])
        self.assertIsNone(empty["delta_median"])
        self.assertIsNone(empty["delta_range"])
        self.assertIsNone(empty["delta_sign_counts"])
        self.assertIsNone(empty["psi_F_range"])
        self.assertIsNone(empty["psi_F_weighted_population_variance"])
        self.assertIsNone(empty["exact_constant_psi_F"])
        self.assertIsNone(core.exact_constant_flag([]))
        self.assertIsNone(core.exact_constant_flag([None]))

    def test_runner_consumer_chain_uses_canonical_metadata_and_nested_equal_unit_stratum(self) -> None:
        categories = (-1, 1)
        contexts = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        source_rows = [(sign, *context) for sign in categories for context in contexts]
        source_y = [0.2 * sign + 0.31 * c - 0.23 * p + 0.43 * h for sign, c, p, h in source_rows]
        source_weights = [Fraction(1, len(source_rows))] * len(source_rows)
        fits = {}
        for model in core.MODEL_NAMES:
            design = []
            names = None
            for sign, c, p, h in source_rows:
                row, row_names, status = core.predictor_row(model, sign, c, p, h, categories)
                self.assertEqual(status, "supported")
                self.assertIsNotNone(row)
                design.append(row)
                names = row_names
            fit = core.fit_weighted_ols(design, source_y, source_weights, names)
            self.assertEqual(fit.status, "full_rank")
            fits[model] = fit

        cycle_bounds = ((0, 2), (2, 5), (5, 9))

        def block(means: tuple[int, int, int]) -> core.ExactBlockState:
            frames = np.asarray([means[0]] * 2 + [means[1]] * 3 + [means[2]] * 4, dtype=np.float32)
            result = core.block_state(frames, cycle_bounds)
            self.assertEqual(result.status, "supported")
            return result

        states_by_pattern = {
            pattern: block(pattern)
            for pattern in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1))
        }
        units = [
            {"target_unit_id": "u1", "animal": "101", "AN": 0, "neuron": "ASEL", "expected_record_ids": ["r1", "r2"]},
            {"target_unit_id": "u2", "animal": "102", "AN": 0, "neuron": "ASEL", "expected_record_ids": ["r3"]},
        ]
        record_patterns = (
            ("u1", "r1", 0, (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)),
            ("u1", "r1", 1, (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 1, 1)),
            ("u1", "r2", 0, (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 0, 1)),
            ("u2", "r3", 0, (1, 0, 0), (0, 0, 1), (0, 0, 1), (1, 0, 0)),
        )
        record_meta = {"r1": {"anchor_count": 2}, "r2": {"anchor_count": 1}, "r3": {"anchor_count": 1}}
        slots = {
            "record_meta": record_meta,
            "anchor_counts": {record_id: int(metadata["anchor_count"]) for record_id, metadata in record_meta.items()},
            "anchor_ids_by_record": {record_id: tuple(str(i) for i in range(int(metadata["anchor_count"]))) for record_id, metadata in record_meta.items()},
        }
        episode_data = {}
        episode_output_by_id = {}
        for unit_id, record_id, anchor_index, p_pattern, h_pattern, c_pattern, f_pattern in record_patterns:
            episode_id = study_runner._episode_id(record_id, anchor_index, "ASEL")
            block_refs = {}
            block_states = {}
            for name, pattern in zip(("P", "H", "C", "F"), (p_pattern, h_pattern, c_pattern, f_pattern)):
                block_id = f"{episode_id}|{name}"
                block_refs[name] = block_id
                block_states[block_id] = states_by_pattern[pattern]
            feature = study_runner._episode_state({"block_refs": block_refs}, block_states)
            self.assertEqual(feature["status"], "supported")
            episode_data[episode_id] = feature
            record_count = len(next(unit["expected_record_ids"] for unit in units if unit["target_unit_id"] == unit_id))
            exact_weight = Fraction(1, record_count * slots["anchor_counts"][record_id])
            episode_output_by_id[episode_id] = {
                "target_unit_id": unit_id,
                "record_id": record_id,
                "anchor_index": anchor_index,
                "target_weight_exact": core.fraction_text(exact_weight),
                "target_status": "not_processed",
                "target_extrapolation_diagnostics": None,
                "psi_F_exact_constant_pair": None,
                "models": {
                    model: {"status": "not_run", "prediction": None, "loss": None, "weighted_leverage": None}
                    for model in core.MODEL_NAMES
                },
            }

        source_ranges = {
            "psi_C": {"min": 0.0, "max": 1.0},
            "psi_P": {"min": 0.0, "max": 1.0},
            "psi_H": {"min": 0.0, "max": 1.0},
            "psi_F": {"min": min(source_y), "max": max(source_y)},
        }
        unit_rows = []
        target_episode_rows = []
        aggregate_by_unit = {}
        losses_by_episode = {}
        for unit in units:
            status, aggregate, target_rows = study_runner._score_requested_unit(
                unit, slots, episode_data, episode_output_by_id, fits, categories, source_ranges
            )
            self.assertEqual(status, "scored")
            self.assertIsNotNone(aggregate)
            aggregate_by_unit[unit["target_unit_id"]] = aggregate
            target_episode_rows.extend(target_rows)
            unit_rows.append({
                **unit,
                "requested": True,
                "status": status,
                "complete_estimable": True,
                "scored_episode_count": sum(1 for row in episode_output_by_id.values() if row["target_unit_id"] == unit["target_unit_id"]),
                "losses": aggregate["losses"],
                "deltas": core.unit_deltas(aggregate["losses"]),
            })

        for unit_id, record_id, anchor_index, *_ in record_patterns:
            episode_id = study_runner._episode_id(record_id, anchor_index, "ASEL")
            feature = episode_data[episode_id]
            sign, c, p, h = feature["sign_C"], feature["psi_C"], feature["psi_P"], feature["psi_H"]
            expected = {
                "B0": 0.2 * sign + 0.1275,
                "B1": 0.2 * sign + (1.0 / 15.0) + (0.31 - 1.0 / 15.0) * c,
                "B2": 0.2 * sign + 0.215 + 0.095 * c - 0.445 * p,
                "B3": 0.2 * sign + 0.31 * c - 0.23 * p + 0.43 * h,
            }
            episode_loss = {}
            for model, prediction in expected.items():
                model_output = episode_output_by_id[episode_id]["models"][model]
                self.assertEqual(model_output["status"], "scored")
                self.assertTrue(
                    math.isclose(model_output["prediction"], prediction, rel_tol=1e-10, abs_tol=1e-10),
                    f"{episode_id} {model}: prediction mismatch",
                )
                episode_loss[model] = (feature["psi_F"] - prediction) ** 2
                self.assertTrue(math.isclose(model_output["loss"], episode_loss[model], rel_tol=1e-10, abs_tol=1e-10))
            losses_by_episode[(unit_id, record_id, str(anchor_index))] = episode_loss

        for unit in units:
            expected_record_losses = []
            for record_id in unit["expected_record_ids"]:
                anchor_ids = slots["anchor_ids_by_record"][record_id]
                expected_record_losses.append({
                    model: sum(losses_by_episode[(unit["target_unit_id"], record_id, anchor_id)][model] for anchor_id in anchor_ids) / len(anchor_ids)
                    for model in core.MODEL_NAMES
                })
            expected_unit_losses = {
                model: sum(row[model] for row in expected_record_losses) / len(expected_record_losses)
                for model in core.MODEL_NAMES
            }
            aggregate = aggregate_by_unit[unit["target_unit_id"]]
            for observed, expected_record in zip(aggregate["record_losses"], expected_record_losses):
                for model in core.MODEL_NAMES:
                    self.assertTrue(math.isclose(observed[model], expected_record[model], rel_tol=1e-12, abs_tol=1e-12))
            for model in core.MODEL_NAMES:
                self.assertTrue(math.isclose(aggregate["losses"][model], expected_unit_losses[model], rel_tol=1e-12, abs_tol=1e-12))

        strata = study_runner.summarize_result_strata(unit_rows, target_episode_rows, "full")
        selected = next(row for row in strata if row["stratum_id"] == "AN=0|neuron=ASEL")
        self.assertEqual(selected["expected_units"], 2)
        self.assertEqual(selected["complete_estimable_units"], 2)
        expected_equal_unit_delta = sum(row["deltas"]["delta_C"] for row in unit_rows) / len(unit_rows)
        self.assertTrue(math.isclose(selected["primary_mean_delta"]["delta_C"], expected_equal_unit_delta, rel_tol=1e-12, abs_tol=1e-12))
        episode_delta_mean = sum(
            losses["B1"] - losses["B0"] for losses in losses_by_episode.values()
        ) / len(losses_by_episode)
        self.assertFalse(math.isclose(selected["primary_mean_delta"]["delta_C"], episode_delta_mean, rel_tol=1e-10, abs_tol=1e-10))
        self.assertEqual(len(strata), 8)

if __name__ == "__main__":
    unittest.main()

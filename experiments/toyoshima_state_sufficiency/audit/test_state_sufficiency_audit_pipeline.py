"""Synthetic-only integration tests for the independent reference pipeline."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import unittest

import numpy as np

from experiments.toyoshima_state_sufficiency.audit.independent_metadata import build_record_geometry
from experiments.toyoshima_state_sufficiency.audit.independent_math import WeightedOLSStatus
from experiments.toyoshima_state_sufficiency.audit.reference_pipeline import (
    MODEL_NAMES,
    RecordSpec,
    run_reference_pipeline,
)


SYNTHETIC_LABELS = ("ASEL", "ASER", "BAGL", "BAGR")


def _source_plan_records() -> list[RecordSpec]:
    """Use only the pinned plan's record geometry and grouping metadata."""
    source_plan_path = Path(__file__).parents[1] / "source_plan.json"
    source_plan = json.loads(source_plan_path.read_text(encoding="utf-8"))
    return [
        RecordSpec(
            record_id=str(row["sample_id"]),
            animal=str(row["animal"]),
            an=row["anesthesia"],
            frames=row["frames"],
            first_frame=row["first_frame"],
            half_period_frames=row["half_period_frames"],
        )
        for row in source_plan["records"]
    ]


def _full_synthetic_inputs() -> tuple[
    list[RecordSpec], dict[str, np.ndarray], dict[str, dict[str, int]]
]:
    records = _source_plan_records()
    rng = np.random.default_rng(0x5A17)
    traces: dict[str, np.ndarray] = {}
    label_rows: dict[str, dict[str, int]] = {}
    for record in records:
        rows = []
        for _label in SYNTHETIC_LABELS:
            # Fixed-seed binary-rational synthetic values only; no statistical meaning.
            noise = rng.integers(-32, 33, size=record.frames).astype(np.float32)
            rows.append(noise / np.float32(32))
        traces[record.record_id] = np.stack(rows, axis=0)
        label_rows[record.record_id] = {
            label: row_index for row_index, label in enumerate(SYNTHETIC_LABELS)
        }
    return records, traces, label_rows


def _controlled_trace(current_sign: int, *, nonfinite_history: bool = False) -> np.ndarray:
    """One-anchor 26-frame signal with exact, controlled C-block sign."""
    cycle_means = [0.01 * (cycle + 1) ** 2 for cycle in range(13)]
    if current_sign == 0:
        cycle_means[7:10] = [0.0, 1.0, 2.0]
    elif current_sign == 1:
        cycle_means[7:10] = [0.0, 0.0, 1.0]
    else:
        raise ValueError("the focused fixture uses zero and positive C signs")

    trace = np.empty(26, dtype=np.float32)
    for cycle, mean in enumerate(cycle_means):
        trace[2 * cycle] = np.float32(mean + 0.25)
        trace[2 * cycle + 1] = np.float32(mean - 0.25)
    if nonfinite_history:
        # With h=1, frame 8 lies in the sole H block.
        trace[8] = np.float32(np.nan)
    return trace


def _focused_inputs() -> tuple[list[RecordSpec], dict[str, np.ndarray], dict[str, dict[str, int]]]:
    assignments = (
        ("donor-a", 0, False),
        ("donor-b", 0, False),
        ("donor-c", 0, False),
        ("unseen", 1, False),
        ("unsupported", 0, True),
    )
    records = [
        RecordSpec(
            record_id=record_id,
            animal=record_id,
            an=0,
            frames=26,
            first_frame=0.0,
            half_period_frames=1.0,
        )
        for record_id, _sign, _bad in assignments
    ]
    traces = {
        record_id: _controlled_trace(sign, nonfinite_history=bad)[None, :]
        for record_id, sign, bad in assignments
    }
    label_rows = {record.record_id: {"TOY": 0} for record in records}
    return records, traces, label_rows


class ReferencePipelineTests(unittest.TestCase):
    def test_full_synthetic_source_plan_cohort_and_nested_estimands(self) -> None:
        records, traces, label_rows = _full_synthetic_inputs()
        result = run_reference_pipeline(records, traces, label_rows, SYNTHETIC_LABELS)

        geometries = {
            record.record_id: build_record_geometry(
                record.frames, record.first_frame, record.half_period_frames
            )
            for record in records
        }
        self.assertEqual(len(records), 20)
        self.assertEqual(len({record.animal for record in records}), 17)
        self.assertEqual(len({(record.animal, record.an) for record in records}), 19)
        self.assertEqual(sum(geometry.anchor_count for geometry in geometries.values()), 65)
        self.assertEqual(len(result.block_rows), 860)
        self.assertEqual(len(result.episode_rows), 260)
        self.assertEqual(len(result.source_fold_rows), 76)
        self.assertEqual(len(result.record_rows), 80)
        self.assertEqual(len(result.unit_rows), 76)
        self.assertEqual(len(result.stratum_rows), 8)

        p_rows = [row for row in result.block_rows if row.block == "P"]
        rolling_rows = [row for row in result.block_rows if row.block in ("H", "C", "F")]
        self.assertEqual(len(p_rows), 80)
        self.assertTrue(all(row.anchor_index is None for row in p_rows))
        self.assertEqual(len(rolling_rows), 3 * 65 * len(SYNTHETIC_LABELS))
        self.assertTrue(all(row.supported for row in result.block_rows))
        self.assertTrue(all(
            row.finite_counts_by_cycle == tuple(
                stop - start for start, stop in row.cycle_frame_bounds
            )
            for row in result.block_rows
        ))

        record_by_id = {record.record_id: record for record in records}
        record_counts: dict[tuple[str, int, str], int] = defaultdict(int)
        records_by_animal_an: dict[tuple[str, int], list[RecordSpec]] = defaultdict(list)
        for record in records:
            records_by_animal_an[(record.animal, int(record.an))].append(record)
        for row in result.record_rows:
            record_counts[(row.animal, int(row.an), row.literal_label)] += 1
        expected_unit_keys = {
            (animal, anesthesia, label)
            for animal, anesthesia in records_by_animal_an
            for label in SYNTHETIC_LABELS
        }
        self.assertEqual(set(record_counts), expected_unit_keys)
        for key, count in record_counts.items():
            self.assertEqual(count, len(records_by_animal_an[key[:2]]))

        episode_by_key = {
            (episode.record_id, episode.anchor_index, episode.literal_label): episode
            for episode in result.episode_rows
        }
        episodes_by_unit: dict[tuple[str, int, str], list[object]] = defaultdict(list)
        for episode in result.episode_rows:
            unit_key = (episode.animal, int(episode.an), episode.literal_label)
            episodes_by_unit[unit_key].append(episode)
            geometry = geometries[episode.record_id]
            expected_record_count = len(records_by_animal_an[(episode.animal, int(episode.an))])
            self.assertEqual(
                episode.target_weight_exact,
                Fraction(1, expected_record_count * geometry.anchor_count),
            )
            self.assertTrue(episode.common_domain)
            self.assertEqual(set(episode.predictions), set(MODEL_NAMES))
            self.assertEqual(set(episode.losses), set(MODEL_NAMES))
            self.assertTrue(all(episode.prediction_statuses[name] == "predicted" for name in MODEL_NAMES))
            self.assertTrue(all(episode.predictions[name] is not None for name in MODEL_NAMES))
            self.assertTrue(all(episode.losses[name] is not None for name in MODEL_NAMES))
            self.assertTrue(all(
                episode.weighted_leverage[name] is not None
                and np.isfinite(episode.weighted_leverage[name])
                for name in MODEL_NAMES
            ))
        for episodes in episodes_by_unit.values():
            self.assertEqual(sum((episode.target_weight_exact for episode in episodes), Fraction()), Fraction(1))

        fold_by_unit = {
            (fold.target_animal, int(fold.an), fold.literal_label): fold
            for fold in result.source_fold_rows
        }
        self.assertEqual(len(fold_by_unit), 76)
        self.assertTrue(all(fold.common_domain for fold in result.source_fold_rows))
        for fold in result.source_fold_rows:
            self.assertEqual(fold.source_weight_sum, Fraction(1))
            self.assertEqual(len(fold.source_episode_keys), len(fold.source_weight_exact))
            self.assertEqual(len(fold.source_episode_keys), len(fold.source_weight_numerators))
            self.assertEqual(len(fold.source_episode_keys), len(fold.source_weight_denominators))
            self.assertEqual(
                fold.source_weight_numerators,
                tuple(weight.numerator for weight in fold.source_weight_exact),
            )
            self.assertEqual(
                fold.source_weight_denominators,
                tuple(weight.denominator for weight in fold.source_weight_exact),
            )
            self.assertGreater(len(fold.eligible_donor_animals), 0)
            expected_categories = tuple(sign for sign in (-1, 0, 1) if sign in fold.source_categories)
            self.assertEqual(fold.source_categories, expected_categories)
            self.assertEqual(
                set(fold.target_range_diagnostics),
                {"psi_C", "psi_P", "psi_H", "psi_F"},
            )
            self.assertTrue(all(
                diagnostic.target_extrapolation is not None
                for diagnostic in fold.target_range_diagnostics.values()
            ))

            for (record_id, _anchor), weight in zip(fold.source_episode_keys, fold.source_weight_exact):
                record = record_by_id[record_id]
                donor_record_count = len(records_by_animal_an[(record.animal, int(record.an))])
                anchor_count = geometries[record_id].anchor_count
                self.assertEqual(
                    weight,
                    Fraction(
                        1,
                        len(fold.eligible_donor_animals) * donor_record_count * anchor_count,
                    ),
                )

            for category in fold.category_support:
                self.assertGreater(category.episode_count, 0)
                self.assertEqual(category.donor_count, len(category.donor_animals))
                self.assertTrue(set(category.donor_animals).issubset(fold.eligible_donor_animals))
                matching_source = []
                for key, source_weight in zip(fold.source_episode_keys, fold.source_weight_exact):
                    source_episode = episode_by_key[(key[0], key[1], fold.literal_label)]
                    if source_episode.current_sign == category.sign:
                        matching_source.append((source_episode, source_weight))
                self.assertEqual(category.episode_count, len(matching_source))
                self.assertEqual(
                    category.exact_weight,
                    sum((weight for _, weight in matching_source), Fraction()),
                )
                self.assertEqual(
                    category.donor_count,
                    len({episode.animal for episode, _ in matching_source}),
                )
            self.assertEqual(
                sum((category.exact_weight for category in fold.category_support), Fraction()),
                fold.source_weight_sum,
            )

            for model_name in MODEL_NAMES:
                fit = fold.models[model_name]
                self.assertEqual(fit.status, WeightedOLSStatus.FULL_RANK.value)
                self.assertEqual(fit.rank, len(fit.columns))
                self.assertIsNotNone(fit.weighted_leverage)
                self.assertEqual(len(fit.weighted_leverage), fit.target_query_count)
                self.assertTrue(all(np.isfinite(value) for value in fit.weighted_leverage))
                self.assertEqual(
                    fit.columns[: len(fold.source_categories)],
                    tuple(f"onehot_s_C={sign:+d}" for sign in fold.source_categories),
                )

        record_rows_by_key = {
            (row.record_id, row.literal_label): row for row in result.record_rows
        }
        for row in result.record_rows:
            matching_episodes = [
                episode
                for episode in result.episode_rows
                if episode.record_id == row.record_id and episode.literal_label == row.literal_label
            ]
            self.assertEqual(row.expected_anchors, len(matching_episodes))
            self.assertEqual(row.supported_anchors, row.expected_anchors)
            for model_name in MODEL_NAMES:
                expected_loss = sum(float(episode.losses[model_name]) for episode in matching_episodes) / len(matching_episodes)
                self.assertAlmostEqual(row.losses[model_name], expected_loss, places=12)

        unit_rows_by_key = {
            (row.animal, int(row.an), row.literal_label): row for row in result.unit_rows
        }
        for unit in result.unit_rows:
            matching_records = [
                row
                for row in result.record_rows
                if row.animal == unit.animal and int(row.an) == int(unit.an) and row.literal_label == unit.literal_label
            ]
            self.assertEqual(len(matching_records), unit.expected_records)
            self.assertEqual(sum((row.record_weight for row in matching_records), Fraction()), Fraction(1))
            for model_name in MODEL_NAMES:
                expected_loss = sum(float(row.losses[model_name]) for row in matching_records) / len(matching_records)
                self.assertAlmostEqual(unit.losses[model_name], expected_loss, places=12)
            self.assertAlmostEqual(
                unit.paired_deltas["C"], unit.losses["B1"] - unit.losses["B0"], places=12
            )
            self.assertAlmostEqual(
                unit.paired_deltas["P"], unit.losses["B2"] - unit.losses["B1"], places=12
            )
            self.assertAlmostEqual(
                unit.paired_deltas["H"], unit.losses["B3"] - unit.losses["B2"], places=12
            )

        self.assertEqual(len(record_rows_by_key), 80)
        self.assertEqual(len(unit_rows_by_key), 76)
        for stratum in result.stratum_rows:
            matching_units = [
                row for row in result.unit_rows
                if int(row.an) == int(stratum.an) and row.literal_label == stratum.literal_label
            ]
            self.assertEqual(stratum.expected_units, len(matching_units))
            self.assertEqual(stratum.defined_units, stratum.expected_units)
            self.assertEqual(stratum.unsupported_units, 0)
            self.assertEqual(stratum.coverage, 1.0)
            common_episodes = [
                episode
                for episode in result.episode_rows
                if episode.an == stratum.an
                and episode.literal_label == stratum.literal_label
                and episode.common_domain
            ]
            exact_weights = tuple(
                Fraction(1, len(matching_units)) * episode.target_weight_exact
                for episode in common_episodes
            )
            float_weights = np.asarray([float(weight) for weight in exact_weights], dtype=np.float64)
            psi_f_values = np.asarray(
                [float(episode.psi_F) for episode in common_episodes], dtype=np.float64
            )
            weight_total = float(np.sum(float_weights))
            weighted_mean = float(np.dot(float_weights, psi_f_values) / weight_total)
            expected_variance = float(
                np.dot(float_weights, np.square(psi_f_values - weighted_mean)) / weight_total
            )
            self.assertEqual(
                stratum.psi_F_range,
                (float(np.min(psi_f_values)), float(np.max(psi_f_values))),
            )
            self.assertAlmostEqual(
                stratum.psi_F_target_weighted_population_variance,
                expected_variance,
                places=12,
            )
            signatures = {episode.response_signature for episode in common_episodes}
            self.assertEqual(stratum.exact_constant_psi_F, len(signatures) == 1)
            for model_name in MODEL_NAMES:
                expected_loss = sum(row.losses[model_name] for row in matching_units) / len(matching_units)
                self.assertAlmostEqual(stratum.losses[model_name], expected_loss, places=12)
            for delta_name in ("C", "P", "H"):
                values = [row.paired_deltas[delta_name] for row in matching_units]
                summary = stratum.paired_deltas[delta_name]
                self.assertAlmostEqual(summary.mean, sum(values) / len(values), places=12)
                self.assertAlmostEqual(summary.median, float(np.median(values)), places=12)
                self.assertEqual(summary.value_range, (min(values), max(values)))
                self.assertEqual(summary.positive_count, sum(value > 0 for value in values))
                self.assertEqual(summary.zero_count, sum(value == 0 for value in values))
                self.assertEqual(summary.negative_count, sum(value < 0 for value in values))

    def test_unseen_single_category_and_rank_deficiency_never_fall_back(self) -> None:
        records, traces, label_rows = _focused_inputs()
        result = run_reference_pipeline(records, traces, label_rows, ("TOY",))
        folds = {fold.target_animal: fold for fold in result.source_fold_rows}
        episodes = {
            episode.animal: episode
            for episode in result.episode_rows
        }

        unseen_fold = folds["unseen"]
        unseen_episode = episodes["unseen"]
        self.assertEqual(unseen_fold.source_categories, (0,))
        self.assertTrue(unseen_fold.models["B0"].full_rank)
        self.assertEqual(unseen_fold.models["B1"].reason, "source_zero_norm")
        self.assertIn("unsupported", unseen_fold.excluded_donor_reasons)
        self.assertTrue(any(
            "H:nonfinite_block_frame" in reason
            for reason in unseen_fold.excluded_donor_reasons["unsupported"]
        ))
        self.assertTrue(all(
            diagnostic.target_range is not None
            for diagnostic in unseen_fold.target_range_diagnostics.values()
        ))
        for feature in ("psi_C", "psi_P", "psi_H", "psi_F"):
            value = float(getattr(unseen_episode, feature))
            self.assertEqual(
                unseen_fold.target_range_diagnostics[feature].target_range,
                (value, value),
            )

        self.assertEqual(unseen_episode.current_sign, 1)
        self.assertFalse(unseen_fold.common_domain)
        self.assertIn("unseen_source_sign_category", unseen_fold.common_domain_reasons)
        self.assertTrue(all(
            unseen_episode.prediction_statuses[name] == "undefined_source_sign_category"
            for name in MODEL_NAMES
        ))
        self.assertTrue(all(unseen_episode.predictions[name] is None for name in MODEL_NAMES))
        self.assertTrue(all(unseen_episode.weighted_leverage[name] is None for name in MODEL_NAMES))
        self.assertTrue(all(unseen_episode.losses[name] is None for name in MODEL_NAMES))

        rank_fold = folds["donor-a"]
        rank_episode = episodes["donor-a"]
        self.assertEqual(rank_fold.source_categories, (0, 1))
        self.assertTrue(rank_fold.models["B0"].full_rank)
        self.assertEqual(rank_fold.models["B1"].reason, "rank_deficient")
        self.assertFalse(rank_fold.models["B1"].full_rank)
        self.assertFalse(rank_fold.common_domain)
        self.assertIn("B1:rank_deficient", rank_fold.common_domain_reasons)
        self.assertTrue(all(rank_episode.predictions[name] is None for name in MODEL_NAMES))
        self.assertEqual(rank_episode.prediction_statuses["B0"], "undefined_common_domain")
        self.assertEqual(rank_episode.prediction_statuses["B1"], "undefined_rank_deficient")
        self.assertTrue(all(rank_episode.weighted_leverage[name] is None for name in MODEL_NAMES))
        self.assertTrue(all(rank_episode.losses[name] is None for name in MODEL_NAMES))
        self.assertTrue(all(summary.defined_units == 0 for summary in result.stratum_rows))
        self.assertTrue(all(summary.psi_F_range is None for summary in result.stratum_rows))
        self.assertTrue(all(
            summary.psi_F_target_weighted_population_variance is None
            for summary in result.stratum_rows
        ))
        self.assertTrue(all(summary.exact_constant_psi_F is None for summary in result.stratum_rows))

    def test_unsupported_target_is_retained_outside_common_mask(self) -> None:
        records, traces, label_rows = _focused_inputs()
        result = run_reference_pipeline(records, traces, label_rows, ("TOY",))
        fold = next(row for row in result.source_fold_rows if row.target_animal == "unsupported")
        episode = next(row for row in result.episode_rows if row.animal == "unsupported")

        self.assertFalse(fold.target_supported)
        self.assertFalse(fold.common_domain)
        self.assertIn("unsupported:anchor=0:H:nonfinite_block_frame", fold.target_support_reasons)
        self.assertTrue(all(
            diagnostic.target_range is None
            for diagnostic in fold.target_range_diagnostics.values()
        ))
        self.assertEqual(episode.target_weight_exact, Fraction(1))
        history_row = next(
            row for row in result.block_rows
            if row.record_id == "unsupported" and row.block == "H"
        )
        self.assertEqual(history_row.finite_counts_by_cycle, (1, 2, 2))
        self.assertEqual(episode.block_statuses["H"], "unsupported")
        self.assertEqual(episode.status, "unsupported")
        self.assertTrue(all(episode.predictions[name] is None for name in MODEL_NAMES))
        self.assertTrue(all(
            episode.prediction_statuses[name] == "undefined_support" for name in MODEL_NAMES
        ))
        self.assertTrue(all(episode.losses[name] is None for name in MODEL_NAMES))
        self.assertTrue(all(episode.weighted_leverage[name] is None for name in MODEL_NAMES))


    def test_partial_expected_repeat_suppresses_whole_unit_target_ranges(self) -> None:
        source = RecordSpec("source", "source", 0, 28, 0.0, 1.0)
        target_complete = RecordSpec("target-complete", "target", 0, 28, 0.0, 1.0)
        target_partial = RecordSpec("target-partial", "target", 0, 28, 0.0, 1.0)
        frames = np.arange(28, dtype=np.float32)
        trace = np.sin(frames) + frames * np.float32(0.01)
        partial_trace = trace.copy()
        partial_trace[8] = np.float32(np.nan)
        records = [source, target_complete, target_partial]
        traces = {
            "source": trace.reshape(1, -1),
            "target-complete": trace.reshape(1, -1),
            "target-partial": partial_trace.reshape(1, -1),
        }
        labels = {
            "source": {"TOY": 0},
            "target-complete": {"TOY": 0},
            "target-partial": {"TOY": 0},
        }

        result = run_reference_pipeline(records, traces, labels, ("TOY",))
        target_episodes = [row for row in result.episode_rows if row.animal == "target"]
        target_statuses = {
            (row.record_id, row.anchor_index): row.status for row in target_episodes
        }
        self.assertEqual(
            target_statuses,
            {
                ("target-complete", 0): "supported",
                ("target-complete", 1): "supported",
                ("target-partial", 0): "unsupported",
                ("target-partial", 1): "supported",
            },
        )
        fold = next(
            row for row in result.source_fold_rows if row.target_animal == "target"
        )
        self.assertFalse(fold.target_supported)
        self.assertTrue(any(
            reason.startswith("target-partial:anchor=0:")
            for reason in fold.target_support_reasons
        ))
        self.assertTrue(all(
            diagnostic.target_range is None
            for diagnostic in fold.target_range_diagnostics.values()
        ))
    def test_missing_literal_label_has_no_finite_counts(self) -> None:
        record = RecordSpec(
            record_id="missing",
            animal="missing",
            an=0,
            frames=26,
            first_frame=0.0,
            half_period_frames=1.0,
        )
        traces = {"missing": np.empty((0, 26), dtype=np.float32)}
        label_rows = {"missing": {}}
        result = run_reference_pipeline([record], traces, label_rows, ("TOY",))
        self.assertTrue(all(row.status == "missing_label" for row in result.block_rows))
        self.assertTrue(all(row.finite_counts_by_cycle is None for row in result.block_rows))


if __name__ == "__main__":
    unittest.main()

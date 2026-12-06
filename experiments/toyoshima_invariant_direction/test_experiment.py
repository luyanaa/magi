#!/usr/bin/env python3
"""Consumer-visible deterministic tests for the frozen direction estimator."""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True

import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_experiment as exp
import numpy as np


class ExactDirectionTests(unittest.TestCase):
    def test_unequal_centers_define_exact_coefficients_and_direction(self) -> None:
        bounds = [[0, 2], [3, 6], [7, 11]]
        centers = tuple(exp._center(interval) for interval in bounds)
        coefficients = exp._coefficients(centers)  # type: ignore[arg-type]
        self.assertEqual(centers, (Fraction(1, 2), Fraction(4), Fraction(17, 2)))
        self.assertEqual(coefficients, (Fraction(9, 2), Fraction(-8), Fraction(7, 2)))
        series = np.asarray([0, 0, 0, 1, 1, 1, 0, 4, 4, 4, 4], dtype=np.float32)
        counts, value = exp._block_direction(series, bounds, coefficients)
        self.assertEqual(counts, [2, 3, 4])
        self.assertEqual(value, Fraction(6))
        self.assertEqual(exp._sign(value), 1)

    def test_affine_cancellation_and_positive_scale_on_exact_stored_values(self) -> None:
        bounds = [[0, 2], [3, 6], [7, 11]]
        centers = tuple(exp._center(interval) for interval in bounds)
        coefficients = exp._coefficients(centers)  # type: ignore[arg-type]
        series = np.asarray([0, 0, 0, 1, 1, 1, 0, 4, 4, 4, 4], dtype=np.float32)
        _, original = exp._block_direction(series, bounds, coefficients)
        _, translated = exp._block_direction(series + np.float32(10), bounds, coefficients)
        _, positively_scaled = exp._block_direction(series * np.float32(2), bounds, coefficients)
        self.assertEqual(original, Fraction(6))
        self.assertEqual(translated, original)
        self.assertEqual(positively_scaled, 2 * original)
        self.assertEqual(exp._sign(positively_scaled), exp._sign(original))

        affine = np.asarray([3 + 2 * index for index in range(11)], dtype=np.float32)
        _, affine_value = exp._block_direction(affine, bounds, coefficients)
        self.assertEqual(affine_value, Fraction(0))

    def test_exact_zero_is_distinct_from_nonzero_subnormal_contrast(self) -> None:
        bounds = [[0, 2], [3, 6], [7, 11]]
        centers = tuple(exp._center(interval) for interval in bounds)
        coefficients = exp._coefficients(centers)  # type: ignore[arg-type]
        exact_zero = np.asarray([0] * 11, dtype=np.float32)
        _, zero_value = exp._block_direction(exact_zero, bounds, coefficients)
        tiny = np.nextafter(np.float32(0), np.float32(1))
        subnormal = np.asarray([0, 0, 0, 0, 0, 0, 0, tiny, tiny, tiny, tiny], dtype=np.float32)
        _, tiny_value = exp._block_direction(subnormal, bounds, coefficients)
        self.assertEqual(zero_value, Fraction(0))
        self.assertEqual(exp._sign(zero_value), 0)
        self.assertEqual(tiny_value, Fraction(7, 2) * Fraction.from_float(float(tiny)))
        self.assertGreater(tiny_value, 0)
        self.assertEqual(exp._sign(tiny_value), 1)


class FoldAndScoreTests(unittest.TestCase):
    @staticmethod
    def _feature(record_id: str, animal: str, anesthesia: int, *, past: int = 0,
                 future: int = 0, status: str = "ok") -> dict[str, Any]:
        return {
            "feature_row_id": f"{record_id}|ASEL|gap=1",
            "record_id": record_id,
            "animal": animal,
            "anesthesia": anesthesia,
            "neuron": "ASEL",
            "gap_cycles": 1,
            "status": status,
            "past_sign": past if status == "ok" else None,
            "future_sign": future if status == "ok" else None,
        }

    @classmethod
    def _small_context(cls) -> tuple[dict[str, Any], dict[tuple[str, str, int], dict[str, Any]]]:
        expected = {
            ("1", 0): ["10", "11"],
            ("2", 0): ["20", "21"],
            ("3", 0): ["30", "31"],
            ("4", 0): ["40"],
            ("1", 1): ["12"],
            ("5", 1): ["50"],
        }
        feature_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
        metadata: dict[str, dict[str, Any]] = {}
        values = {
            "10": ("1", 0, 1, -1, "ok"),
            "11": ("1", 0, 1, 1, "ok"),
            "12": ("1", 1, 0, 0, "ok"),
            "20": ("2", 0, 0, -1, "ok"),
            "21": ("2", 0, 0, 1, "ok"),
            "30": ("3", 0, 0, 1, "ok"),
            "31": ("3", 0, 0, 1, "missing_label"),
            "40": ("4", 0, 0, 1, "ok"),
            "50": ("5", 1, 0, 1, "ok"),
        }
        for record_id, (animal, anesthesia, past, future, status) in values.items():
            metadata[record_id] = {"animal": animal, "anesthesia": anesthesia}
            feature_by_key[(record_id, "ASEL", 1)] = cls._feature(
                record_id, animal, anesthesia, past=past, future=future, status=status
            )
        context = {
            "record_ids": tuple(sorted(values, key=int)),
            "metadata": metadata,
            "expected_by_unit": expected,
        }
        return context, feature_by_key

    def test_complete_repeat_weights_incomplete_exclusion_and_cross_an_holdout(self) -> None:
        context, feature_by_key = self._small_context()
        fold = exp.build_source_fold("1", 0, "ASEL", 1, context, feature_by_key, True)
        self.assertEqual(fold["candidate_source_animals"], ["2", "3", "4"])
        self.assertEqual(fold["eligible_source_animals"], ["2", "4"])
        self.assertEqual(fold["excluded_source_animals"][0]["animal"], "3")
        self.assertEqual(fold["excluded_source_animals"][0]["failures"], [
            {"record_id": "31", "reasons": ["missing_label"]}
        ])
        self.assertEqual(fold["heldout_record_ids_across_AN"], ["10", "11", "12"])
        self.assertTrue(all(row["animal"] != "1" for row in fold["source_records"]))
        self.assertNotIn("5", fold["candidate_source_animals"])
        weights_by_animal: dict[str, list[Fraction]] = {}
        for row in fold["source_records"]:
            weights_by_animal.setdefault(row["animal"], []).append(Fraction(row["weight"]["exact"]))
        self.assertEqual(weights_by_animal["2"], [Fraction(1, 4), Fraction(1, 4)])
        self.assertEqual(sum(weights_by_animal["2"], Fraction(0)), Fraction(1, 2))
        self.assertEqual(weights_by_animal["4"], [Fraction(1, 2)])
        self.assertEqual(sum((Fraction(row["weight"]["exact"]) for row in fold["source_records"]), Fraction(0)), Fraction(1))

    def test_conditional_uses_restricted_weighted_joint_mass(self) -> None:
        expected = {
            ("1", 0): ["10"],
            ("2", 0): ["20", "21", "22", "23"],
            ("4", 0): ["40", "41"],
        }
        values = {
            "10": ("1", 0, 0, 0),
            "20": ("2", 0, 0, -1),
            "21": ("2", 0, -1, 0),
            "22": ("2", 0, -1, 0),
            "23": ("2", 0, -1, 0),
            "40": ("4", 0, 0, 1),
            "41": ("4", 0, 0, 1),
        }
        metadata = {
            record_id: {"animal": animal, "anesthesia": anesthesia}
            for record_id, (animal, anesthesia, _, _) in values.items()
        }
        context = {
            "record_ids": tuple(sorted(values, key=int)),
            "metadata": metadata,
            "expected_by_unit": expected,
        }
        feature_by_key = {
            (record_id, "ASEL", 1): self._feature(
                record_id, animal, anesthesia, past=past, future=future
            )
            for record_id, (animal, anesthesia, past, future) in values.items()
        }
        fold = exp.build_source_fold("1", 0, "ASEL", 1, context, feature_by_key, True)
        conditional = fold["p1_future_probability_given_past"]["0"]
        self.assertIsNotNone(conditional)
        self.assertEqual(Fraction(conditional["-1"]["exact"]), Fraction(1, 5))
        self.assertEqual(Fraction(conditional["1"]["exact"]), Fraction(4, 5))
        self.assertNotEqual(Fraction(conditional["-1"]["exact"]), Fraction(1, 2))

    def test_unseen_past_category_has_no_prior_fallback(self) -> None:
        context, feature_by_key = self._small_context()
        fold = exp.build_source_fold("1", 0, "ASEL", 1, context, feature_by_key, True)
        self.assertIsNotNone(fold["p0_future_probability"])
        self.assertIsNone(fold["p1_future_probability_given_past"]["1"])
        self.assertNotEqual(
            fold["p0_future_probability"],
            fold["p1_future_probability_given_past"]["1"],
        )

        feature_by_key[("11", "ASEL", 1)] = self._feature(
            "11", "1", 0, past=1, future=1, status="ok"
        )
        rows = [
            exp.score_target_record(feature_by_key[(record_id, "ASEL", 1)], fold)
            for record_id in ("10", "11")
        ]
        self.assertEqual([row["conditional_status"] for row in rows], [
            "undefined_source_category", "undefined_source_category"
        ])
        self.assertTrue(all(row["prior_brier_exact"] is not None for row in rows))
        self.assertTrue(all(row["conditional_brier_exact"] is None for row in rows))
        unit = exp.aggregate_target_unit(
            "1", 0, "ASEL", 1, ["10", "11"], True, feature_by_key,
            {(row["record_id"], row["neuron"], row["gap_cycles"]): row for row in rows},
            fold,
        )
        self.assertEqual(unit["status"], "undefined_source_category")
        self.assertIsNotNone(unit["prior_brier_exact"])
        self.assertIsNone(unit["conditional_brier_exact"])
        self.assertIsNone(unit["paired_delta_exact"])

    def test_incomplete_target_repeat_excludes_whole_unit_score(self) -> None:
        context, feature_by_key = self._small_context()
        fold = exp.build_source_fold("1", 0, "ASEL", 1, context, feature_by_key, True)
        feature_by_key[("11", "ASEL", 1)] = self._feature(
            "11", "1", 0, past=1, future=1, status="nonfinite_future_support"
        )
        rows = [
            exp.score_target_record(feature_by_key[(record_id, "ASEL", 1)], fold)
            for record_id in ("10", "11")
        ]
        unit = exp.aggregate_target_unit(
            "1", 0, "ASEL", 1, ["10", "11"], True, feature_by_key,
            {(row["record_id"], row["neuron"], row["gap_cycles"]): row for row in rows},
            fold,
        )
        self.assertEqual(unit["status"], "unsupported_expected_repeat")
        self.assertEqual(unit["defined_target_records"], 1)
        self.assertIsNone(unit["prior_brier_exact"])
        self.assertIsNone(unit["conditional_brier_exact"])
        self.assertIsNone(unit["paired_delta_exact"])

    def test_record_scores_are_averaged_before_repeat_unit(self) -> None:
        context, feature_by_key = self._small_context()
        feature_by_key[("10", "ASEL", 1)] = self._feature("10", "1", 0, past=-1, future=-1)
        feature_by_key[("11", "ASEL", 1)] = self._feature("11", "1", 0, past=1, future=1)
        one_hot_negative = {"-1": Fraction(1), "0": Fraction(0), "1": Fraction(0)}
        split_ends = {"-1": Fraction(1, 2), "0": Fraction(0), "1": Fraction(1, 2)}
        fold = {
            "fold_id": "animal=1|AN=0|neuron=ASEL|gap=1",
            "p0_future_probability": {key: exp.rational_object(value) for key, value in one_hot_negative.items()},
            "p1_future_probability_given_past": {
                "-1": {key: exp.rational_object(value) for key, value in one_hot_negative.items()},
                "0": {key: exp.rational_object(value) for key, value in one_hot_negative.items()},
                "1": {key: exp.rational_object(value) for key, value in split_ends.items()},
            },
        }
        record_rows = [
            exp.score_target_record(feature_by_key[(record_id, "ASEL", 1)], fold)
            for record_id in ("10", "11")
        ]
        unit = exp.aggregate_target_unit(
            "1", 0, "ASEL", 1, ["10", "11"], True, feature_by_key,
            {(row["record_id"], row["neuron"], row["gap_cycles"]): row for row in record_rows},
            fold,
        )
        self.assertEqual(Fraction(record_rows[0]["conditional_brier_exact"]), Fraction(0))
        self.assertEqual(Fraction(record_rows[1]["conditional_brier_exact"]), Fraction(1, 2))
        self.assertEqual(Fraction(unit["conditional_brier_exact"]), Fraction(1, 4))
        mean_probabilities = {"-1": Fraction(3, 4), "0": Fraction(0), "1": Fraction(1, 4)}
        score_after_probability_average = (
            exp.brier_score(mean_probabilities, -1) + exp.brier_score(mean_probabilities, 1)
        ) / 2
        self.assertEqual(score_after_probability_average, Fraction(5, 8))
        self.assertNotEqual(Fraction(unit["conditional_brier_exact"]), score_after_probability_average)


class SourceReceiptBindingTests(unittest.TestCase):
    @staticmethod
    def _fixture() -> tuple[dict[str, Any], dict[str, Any]]:
        signal_hash = "c" * 64
        labels_hash = "d" * 64
        context = {
            "record_ids": ("1",),
            "metadata": {"1": {"animal": "7", "anesthesia": 0}},
            "geometry_rows": [{"record_id": "1", "gap_cycles": 1}],
            "provenance_hashes": {
                exp.SOURCE_REL: "a" * 64,
                exp.PLAN_REL: "b" * 64,
            },
            "static_paths": {
                relative: exp.repo_path(relative)
                for relative in (
                    exp.PROTOCOL_REL,
                    exp.SCHEMA_REL,
                    exp.RUN_CARD_REL,
                    exp.PRODUCER_REL,
                    exp.TEST_REL,
                    exp.CARD_REL,
                )
            },
            "protocol": {"cohort": {"fixed_animal_unit_denominators": {"AN0": 1, "AN1": 0}}},
            "source": {
                "records": [{
                    "sample_id": "1",
                    "channels": 2,
                    "signal_sha256": signal_hash,
                    "labels_sha256": labels_hash,
                }],
                "processed_signal_contract": {
                    "signal_path_template": "signals/{sample_id}.npy",
                    "labels_path_template": "labels/{sample_id}.txt",
                },
            },
        }
        frozen_files = exp._frozen_code_hashes(context)
        protocol_hash = frozen_files[exp.PROTOCOL_REL]
        schema_hash = frozen_files[exp.SCHEMA_REL]
        card_hash = frozen_files[exp.CARD_REL]
        receipt = {
            "source_manifest_path": exp.SOURCE_REL,
            "source_manifest_sha256": "a" * 64,
            "window_plan_path": exp.PLAN_REL,
            "window_plan_sha256": "b" * 64,
            "protocol_path": exp.PROTOCOL_REL,
            "protocol_sha256": protocol_hash,
            "result_schema_path": exp.SCHEMA_REL,
            "result_schema_sha256": schema_hash,
            "historical_card_path": exp.CARD_REL,
            "historical_card_sha256": card_hash,
            "frozen_files": frozen_files,
            "record_ids_in_order": ["1"],
            "record_receipts": [{
                "sample_id": "1",
                "animal": "7",
                "anesthesia": 0,
                "signal_path": "signals/1.npy",
                "signal_sha256": signal_hash,
                "labels_path": "labels/1.txt",
                "labels_sha256": labels_hash,
                "literal_labels_in_file_order": ["ASEL", "ASER"],
                "npy_header": {
                    "dtype": "float32",
                    "shape": [2, 6000],
                    "nbytes": 48000,
                },
            }],
            "geometry_rows": [{"record_id": "1", "gap_cycles": 1}],
            "geometry_row_count": 1,
            "fixed_animal_an_denominators": {"AN0": 1, "AN1": 0},
        }
        return context, receipt

    def test_receipt_source_and_record_hashes_must_match_manifest(self) -> None:
        context, receipt = self._fixture()
        self.assertIn("1", exp._validate_source_identity_bindings(context, receipt))
        mismatched_code = dict(receipt)
        mismatched_code["frozen_files"] = dict(receipt["frozen_files"])
        mismatched_code["frozen_files"][exp.PRODUCER_REL] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen file hashes differ"):
            exp._validate_source_identity_bindings(context, mismatched_code)

        mismatched_manifest = dict(receipt)
        mismatched_manifest["source_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source manifest path/hash mismatch"):
            exp._validate_source_identity_bindings(context, mismatched_manifest)

        mismatched_window_plan = dict(receipt)
        mismatched_window_plan["window_plan_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "window plan path/hash mismatch"):
            exp._validate_source_identity_bindings(context, mismatched_window_plan)

        mismatched_record = dict(receipt)
        mismatched_record["record_receipts"] = [dict(receipt["record_receipts"][0])]
        mismatched_record["record_receipts"][0]["signal_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "record path/hash differs from manifest"):
            exp._validate_source_identity_bindings(context, mismatched_record)

        mismatched_labels = dict(receipt)
        mismatched_labels["record_receipts"] = [dict(receipt["record_receipts"][0])]
        mismatched_labels["record_receipts"][0]["labels_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "record path/hash differs from manifest"):
            exp._validate_source_identity_bindings(context, mismatched_labels)


if __name__ == "__main__":
    unittest.main()

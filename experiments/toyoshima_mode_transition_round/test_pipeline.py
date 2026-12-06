"""Permanent synthetic regressions for the mode-transition execution pipeline.

Each test targets a real failure mode of this round: causal-prefix containment,
animal-level exclusion across records and ANs, nested cross-fit partitions,
fixed-support aggregation, animal-equal weights, retention of finite extremes,
and independence of the primary contrast from a failed secondary comparator.

No test pins real dataset counts or echoes source-plan fields.
"""

from __future__ import annotations

import math
import sys
import unittest

sys.dont_write_bytecode = True

import numpy as np

from experiments.toyoshima_mode_transition_round import data, runner


def _geometry(predictions: int, warmup: int = 6) -> dict:
    return {
        "predictions": [
            {"current": warmup - 1 + index, "prefix_count": warmup + index,
             "target": warmup + index}
            for index in range(predictions)
        ],
    }


def _tables(records: dict[str, tuple[str, str]], predictions: int = 4) -> dict:
    supported = list(records)
    return {
        "cohort": supported,
        "supported": supported,
        "animals": {rid: animal for rid, (animal, _) in records.items()},
        "anesthesia": {rid: an for rid, (_, an) in records.items()},
        "unit_of": {rid: f"{animal}|{an}" for rid, (animal, an) in records.items()},
        "geometry": {rid: _geometry(predictions) for rid in supported},
    }


def _rows(animal: str, unit: str, record: str, target: int = 6, phase: int = 0) -> dict:
    return {
        "animal": animal,
        "unit": unit,
        "record_id": record,
        "target": target,
        "phase": phase,
        "Y": np.zeros(2),
        "current_value": np.zeros(2),
        "prefix_mean": np.zeros(2),
    }


class CausalPrefixTest(unittest.TestCase):
    def test_future_frames_do_not_change_earlier_window_means(self) -> None:
        rng = np.random.default_rng(0)
        series = {label: rng.normal(size=40) for label in data.PANEL_LABELS}
        boundaries = [0, 5, 10, 15, 20, 25, 30, 35]
        original, original_status = data.window_means(series, boundaries)
        changed = {label: values.copy() for label, values in series.items()}
        for label in changed:
            changed[label][20:] += 100.0
        updated, updated_status = data.window_means(changed, boundaries)
        np.testing.assert_array_equal(original[:4], updated[:4])
        self.assertEqual(original_status[:4], updated_status[:4])
        self.assertFalse(np.allclose(original[4:], updated[4:]))

    def test_future_windows_do_not_change_earlier_prediction_rows(self) -> None:
        rng = np.random.default_rng(1)
        Z = rng.normal(size=(12, 2))
        tables = _tables({"r": ("A", "0")}, predictions=6)
        states = {"r": {"Z": Z, "window_status": [data.STATUS_OBSERVED] * 12}}
        rows_before = data.build_design_rows(tables, states)

        modified = Z.copy()
        modified[8:] += 100.0
        states_after = {"r": {"Z": modified,
                              "window_status": [data.STATUS_OBSERVED] * 12}}
        rows_after = data.build_design_rows(tables, states_after)

        for before, after in zip(rows_before, rows_after):
            if before["target"] <= 7:
                np.testing.assert_array_equal(before["Y"], after["Y"])
                np.testing.assert_array_equal(before["current_value"], after["current_value"])
                np.testing.assert_array_equal(before["prefix_mean"], after["prefix_mean"])
                self.assertEqual(before["target"], after["target"])
        self.assertGreater(rows_before[-1]["target"], 7)
        self.assertFalse(np.allclose(rows_before[-1]["Y"], rows_after[-1]["Y"]))

    def test_nonfinite_window_is_flagged_not_imputed(self) -> None:
        bad = np.array([1.0, 2.0, np.nan, 4.0])
        good = np.array([1.0, 2.0, 3.0, 4.0])
        values, statuses = data.window_means(
            {data.PANEL_LABELS[0]: bad, data.PANEL_LABELS[1]: good},
            [0, 2, 4],
        )
        self.assertEqual(statuses[0], data.STATUS_OBSERVED)
        self.assertEqual(statuses[1], data.STATUS_NONFINITE_WINDOW)
        self.assertTrue(np.isnan(values[1]).all())

    def test_extraction_requires_prior_hash_verification(self) -> None:
        with self.assertRaises(data.PipelineError):
            data.extract_states({}, inputs_verified=False)


class AnimalExclusionTest(unittest.TestCase):
    def test_target_animal_excluded_in_both_ans_and_all_records(self) -> None:
        animals = {
            "a0": "A", "a1": "A",
            "b0": "B", "c0": "C", "d0": "D",
            "b1": "B", "c1": "C", "d1": "D",
        }
        anesthesia = {
            "a0": "0", "a1": "1",
            "b0": "0", "c0": "0", "d0": "0",
            "b1": "1", "c1": "1", "d1": "1",
        }
        unit_of = {rid: f"{animals[rid]}|{anesthesia[rid]}" for rid in animals}
        counts = {rid: 4 for rid in animals}
        rosters = data.frozen_preflight().build_target_rosters(
            list(animals), animals, unit_of, anesthesia, counts)

        for unit, roster in rosters["rosters"].items():
            target_animal = roster["target_animal"]
            target_an = roster["target_anesthesia"]
            self.assertTrue(roster["target_g_source_records"])
            for rid in roster["target_g_source_records"]:
                self.assertNotEqual(animals[rid], target_animal)
                self.assertEqual(anesthesia[rid], target_an)
            for fold in roster["inner_folds"]:
                self.assertNotEqual(fold["validation_animal"], target_animal)
                self.assertNotIn(target_animal, fold["validation_g_source_animals"])
                self.assertFalse(
                    any(animals[rid] == target_animal
                        for rid in fold["validation_g_source_records"]))
                for entry in fold["inner_training_g_crossfit"]:
                    self.assertNotIn(target_animal, entry["donor_g_source_animals"])
                    self.assertNotIn(fold["validation_animal"],
                                     entry["donor_g_source_animals"])
                    self.assertNotIn(entry["training_animal"],
                                     entry["donor_g_source_animals"])
                    training = set(entry["training_records"])
                    donor = set(entry["donor_g_source_records"])
                    self.assertTrue(training.isdisjoint(donor))
                    self.assertEqual(training | donor,
                                     set(fold["validation_g_source_records"]))

    def test_pool_records_never_borrows_the_held_animal_from_the_other_an(self) -> None:
        tables = _tables({
            "a0": ("A", "0"), "b0": ("B", "0"), "c0": ("C", "0"),
            "a1": ("A", "1"), "b1": ("B", "1"), "c1": ("C", "1"),
        })
        pool = data.pool_records(tables, "0", ["B", "C"])
        self.assertEqual(pool, ["b0", "c0"])
        self.assertNotIn("a0", pool)
        self.assertNotIn("a1", pool)

    def test_unique_two_held_out_pools_exclude_both_held_animals(self) -> None:
        tables = _tables({
            "a0": ("A", "0"), "b0": ("B", "0"), "c0": ("C", "0"),
            "d0": ("D", "0"), "e0": ("E", "0"),
            "a1": ("A", "1"), "b1": ("B", "1"), "c1": ("C", "1"),
            "d1": ("D", "1"), "e1": ("E", "1"),
        })
        pools = data.two_held_out_pools(tables)
        self.assertEqual(len(pools), 20)
        for pool in pools:
            self.assertEqual(len(pool["held_out"]), 2)
            self.assertFalse(set(pool["held_out"]) & set(pool["pool_animals"]))
            expected = set(data.animal_an_groups(tables)[pool["anesthesia"]])
            self.assertEqual(set(pool["pool_animals"]) | set(pool["held_out"]), expected)


class AggregationSupportTest(unittest.TestCase):
    def _fixture(self):
        rows = [
            _rows("A", "A|0", "r1", target=6),
            _rows("A", "A|0", "r1", target=7),
            _rows("A", "A|1", "r2", target=6),
            _rows("B", "B|0", "r3", target=6),
            _rows("B", "B|0", "r3", target=7),
        ]
        weights = {"r1": 1.0 / (2 * 2 * 2), "r2": 1.0 / (2 * 2 * 1),
                   "r3": 1.0 / (2 * 1 * 2)}
        keys = [(row["animal"], row["unit"], row["record_id"], row["target"]) for row in rows]
        return rows, weights, keys

    def test_missing_row_makes_full_support_unavailable(self) -> None:
        rows, weights, keys = self._fixture()
        values_a = [1.0, 1.0, 1.0, 1.0, 1.0]
        values_b = [0.0, 0.0, 0.0, 0.0, 0.0]
        expected = keys + [("C", "C|0", "r4", 6)]
        result = data.paired_difference(
            rows, values_a, values_b, expected_keys=expected,
            row_weight_by_record=weights)
        self.assertEqual(result["status"], "unavailable_full_support")
        self.assertIsNone(result["value"])
        self.assertEqual(result["support"]["support_a"]["missing_rows"], 1)

    def test_nonfinite_pair_also_makes_full_support_unavailable(self) -> None:
        rows, weights, keys = self._fixture()
        values_a = [1.0, float("nan"), 1.0, 1.0, 1.0]
        values_b = [0.0, 0.0, 0.0, 0.0, 0.0]
        result = data.paired_difference(
            rows, values_a, values_b, expected_keys=keys,
            row_weight_by_record=weights)
        self.assertEqual(result["status"], "unavailable_full_support")
        self.assertIsNone(result["value"])

    def test_animals_are_equal_weighted_not_rows(self) -> None:
        rows, weights, keys = self._fixture()
        # Animal A has three rows with delta 1; animal B two rows with delta 3.
        values_a = [1.0, 1.0, 1.0, 3.0, 3.0]
        values_b = [0.0, 0.0, 0.0, 0.0, 0.0]
        result = data.paired_difference(
            rows, values_a, values_b, expected_keys=keys,
            row_weight_by_record=weights)
        self.assertEqual(result["status"], "defined")
        self.assertAlmostEqual(result["value"], 2.0, places=12)
        self.assertAlmostEqual(result["animal_means"]["A"], 1.0, places=12)
        self.assertAlmostEqual(result["animal_means"]["B"], 3.0, places=12)
        self.assertAlmostEqual(sum(result["animal_weight_sums"].values()), 1.0, places=12)

    def test_finite_extreme_pair_is_retained(self) -> None:
        rows, weights, keys = self._fixture()
        values_a = [1.0, 1.0, 1.0, 1e9, 1e9]
        values_b = [0.0, 0.0, 0.0, 0.0, 0.0]
        result = data.paired_difference(
            rows, values_a, values_b, expected_keys=keys,
            row_weight_by_record=weights)
        self.assertTrue(math.isfinite(result["value"]))
        self.assertAlmostEqual(result["value"], 0.5 * (1.0 + 1e9), delta=1e-3)

    def test_failed_secondary_does_not_shrink_primary(self) -> None:
        rows, weights, keys = self._fixture()
        mt = [0.5, 0.5, 0.5, 2.0, 2.0]
        mb = [1.0, 1.0, 1.0, 1.0, 1.0]
        primary = data.paired_difference(
            rows, mt, mb, expected_keys=keys, row_weight_by_record=weights)
        persistence = [0.5, float("inf"), 0.5, 2.0, 2.0]
        secondary = data.paired_difference(
            rows, persistence, mb, expected_keys=keys, row_weight_by_record=weights)
        primary_again = data.paired_difference(
            rows, mt, mb, expected_keys=keys, row_weight_by_record=weights)
        self.assertEqual(primary["status"], "defined")
        self.assertEqual(secondary["status"], "unavailable_full_support")
        self.assertIsNone(secondary["value"])
        self.assertEqual(primary["value"], primary_again["value"])
        self.assertEqual(primary["animal_count"], 2)

    def test_phase_diagnostic_is_animal_equal_within_phase(self) -> None:
        rows = [
            _rows("A", "A|0", "r1", target=6, phase=0),
            _rows("A", "A|0", "r1", target=7, phase=0),
            _rows("B", "B|0", "r2", target=6, phase=0),
            _rows("B", "B|0", "r2", target=6, phase=1),
        ]
        weights = {"r1": 1.0 / (2 * 2), "r2": 1.0 / (2 * 2)}
        result = data.phase_differences(
            rows, [1.0, 1.0, 3.0, 5.0], [0.0, 0.0, 0.0, 0.0],
            row_weight_by_record=weights)
        self.assertAlmostEqual(result["0"]["value"], 2.0, places=12)
        self.assertAlmostEqual(result["1"]["value"], 5.0, places=12)
        self.assertEqual(result["1"]["animal_count"], 1)

    def test_incomplete_support_returns_no_renormalised_weight_map(self) -> None:
        tables = {
            "supported": ["r1", "r2"],
            "animals": {"r1": "A", "r2": "B"},
            "unit_of": {"r1": "A|0", "r2": "B|0"},
            "transition_counts": {"r1": 4, "r2": 4},
            "cohort": ["r1", "r2", "r3"],
            "protocol": {
                "cohort_and_panel": {
                    "animal_an_unit_record_ids": {
                        "A|0": ["r1"], "B|0": ["r2"], "C|0": ["r3"],
                    },
                },
                "observable_and_time_geometry": {
                    "record_geometry_expected_from_frozen_contract": [
                        {"record_id": "r1", "panel_status": "present"},
                        {"record_id": "r2", "panel_status": "present"},
                        {"record_id": "r3", "panel_status": "present"},
                    ],
                },
            },
        }
        weights = data.target_weights(tables)
        self.assertFalse(weights["complete"])
        self.assertIsNone(weights["target_row_weight"])
        self.assertEqual(weights["missing_expected_units"], ["C|0"])
        self.assertEqual(weights["missing_expected_records"], ["r3"])


class ReportingCompletenessTest(unittest.TestCase):
    def test_record_ledger_keeps_unsupported_slot_and_true_unit_denominator(self) -> None:
        tables = {
            "cohort": ["r1", "r2", "r3", "r4"],
            "supported": ["r1", "r2", "r3"],
            "animals": {"r1": "A", "r2": "A", "r3": "B", "r4": "B"},
            "anesthesia": {"r1": "0", "r2": "0", "r3": "0", "r4": "0"},
            "unit_of": {"r1": "A|0", "r2": "A|0", "r3": "B|0", "r4": "B|0"},
            "support": {
                "r1": {"supported": True, "missing_labels": []},
                "r2": {"supported": True, "missing_labels": []},
                "r3": {"supported": True, "missing_labels": []},
                "r4": {"supported": False, "missing_labels": ["RIMR"]},
            },
            "geometry": {
                rid: {"N": 14, "L": 60, "T": 54} for rid in ("r1", "r2", "r3", "r4")
            },
            "transition_counts": {"r1": 54, "r2": 54, "r3": 54},
            "protocol": {
                "cohort_and_panel": {
                    "animal_an_unit_record_ids": {
                        "A|0": ["r1", "r2"], "B|0": ["r3", "r4"],
                    },
                },
                "observable_and_time_geometry": {
                    "record_geometry_expected_from_frozen_contract": [
                        {"record_id": "r1", "panel_status": "present"},
                        {"record_id": "r2", "panel_status": "present"},
                        {"record_id": "r3", "panel_status": "present"},
                        {"record_id": "r4", "panel_status": "unsupported_joint_panel_missing_RIMR"},
                    ],
                },
            },
        }
        rows_by_record = {"r1": [0], "r2": [1], "r3": [2], "r4": []}
        ledger = data.record_ledger(tables, rows_by_record)
        self.assertEqual(len(ledger), 4)
        by_id = {entry["record_id"]: entry for entry in ledger}
        self.assertIsNone(by_id["r4"]["target_row_weight"])
        self.assertEqual(by_id["r4"]["prediction_rows"], 0)
        self.assertEqual(by_id["r4"]["missing_reason"],
                         "unsupported_joint_panel_missing_RIMR")
        self.assertEqual(by_id["r3"]["records_in_unit_R_u"], 1)
        self.assertEqual(by_id["r3"]["weight_denominator"]["records_in_unit"], 1)
        self.assertEqual(by_id["r3"]["weight_denominator"]["units_of_animal"], 1)
        self.assertAlmostEqual(
            by_id["r3"]["target_row_weight"],
            1.0 / (2 * 1 * 1 * 54))

    def test_coverage_counts_are_per_animal_and_unit(self) -> None:
        rows = [
            _rows("A", "A|0", "r1", target=6),
            _rows("A", "A|0", "r1", target=7),
            _rows("B", "B|0", "r2", target=6),
        ]
        keys = [(row["animal"], row["unit"], row["record_id"], row["target"])
                for row in rows]
        weights = {"r1": 0.25, "r2": 0.5}
        result = data.pooled_indicator(
            rows, [True, False, None], expected_keys=keys,
            row_weight_by_record=weights, unknown_reason="interval_failed")
        self.assertEqual(result["status"], "unavailable_full_support")
        self.assertIsNone(result["value"])
        self.assertEqual(result["by_animal"]["A"]["required_count"], 2)
        self.assertEqual(result["by_animal"]["A"]["valid_count"], 2)
        self.assertEqual(result["by_animal"]["A"]["covered_count"], 1)
        self.assertEqual(result["by_animal"]["A"]["missing_count"], 0)
        self.assertEqual(result["by_animal"]["B"]["missing_count"], 1)
        self.assertEqual(result["by_animal"]["B"]["missing_rows"][0]["reason"],
                         "interval_failed")
        unit = result["by_unit"]["A|0"]
        self.assertEqual((unit["required_count"], unit["valid_count"],
                          unit["covered_count"]), (2, 2, 1))

    def test_outer_job_metadata_exposes_cache_key_and_pool(self) -> None:
        dataset = {"input_identity": "identity", "tables": {
            "supported": ["r1", "r2"], "anesthesia": {"r1": "0", "r2": "0"},
            "animals": {"r1": "A", "r2": "B"}}}
        key = ("Mb", None, 0.25)
        job = runner._fit_job(dataset, "outer", "0", ["A", "B"], key)
        self.assertEqual(job["key"], data.job_key(job))
        self.assertEqual(job["kind"], "outer")
        cache_path = data.FitCache().path(job)
        self.assertIn("cache/fits", str(cache_path.relative_to(data.HERE)))


class SelectionRuleTest(unittest.TestCase):
    def test_exact_tie_prefers_larger_eta(self) -> None:
        selection = runner._select_candidate(
            {0.25: [2.0, 2.0], 1.0: [2.0, 2.0]}, "Mb", expected_cells=2)
        self.assertEqual(selection["status"], "selected")
        self.assertEqual(selection["selected"], 1.0)

    def test_p_tie_prefers_larger_eta_then_larger_rho(self) -> None:
        selection = runner._select_candidate(
            {(0.75, 0.25): [1.0], (0.0, 1.0): [1.0], (0.5, 1.0): [1.0]}, "P",
            expected_cells=1)
        self.assertEqual(selection["selected"], (0.5, 1.0))

    def test_missing_validation_animal_invalidates_candidate(self) -> None:
        selection = runner._select_candidate(
            {0.25: [1.0], 0.5: [1.2, 1.3]}, "Mb", expected_cells=2)
        self.assertEqual(selection["selected"], 0.5)
        self.assertIsNone(selection["candidates"][0.25])

    def test_any_failed_validation_cell_invalidates_candidate(self) -> None:
        selection = runner._select_candidate(
            {0.25: [1.0, None], 0.5: [1.2, 1.3]}, "Mt", expected_cells=2)
        self.assertEqual(selection["selected"], 0.5)
        self.assertIsNone(selection["candidates"][0.25])
        all_bad = runner._select_candidate({0.25: [None, None]}, "Mb", expected_cells=2)
        self.assertEqual(all_bad["status"], data.STATUS_INNER_CV_FAILURE)
        self.assertIsNone(all_bad["selected"])

    def test_selection_summary_is_json_safe(self) -> None:
        import json

        selection = runner._select_candidate({(0.5, 0.25): [1.0]}, "P", expected_cells=1)
        summary = runner._selection_summary("P", selection)
        json.dumps(summary, allow_nan=False)
        self.assertEqual(summary["selected"], "rho=0.5|eta=0.25")
        self.assertIn("rho=0.5|eta=0.25", summary["candidates"])


def _synthetic_dataset(per_an: int = 5, L: int = 8) -> dict:
    rng = np.random.default_rng(3)
    T = L - 6
    animals, anesthesia, unit_of, geometry, records, states = {}, {}, {}, {}, {}, {}
    for an in ("0", "1"):
        for index in range(per_an):
            animal = f"a{an}_{index}"
            rid = f"r{animal}"
            records[rid] = animal
            animals[rid] = animal
            anesthesia[rid] = an
            unit_of[rid] = f"{animal}|{an}"
            geometry[rid] = {"predictions": [
                {"current": 5 + k, "prefix_count": 6 + k, "target": 6 + k}
                for k in range(T)]}
            Z = rng.normal(size=(L, 2))
            states[rid] = {"record_id": rid, "animal": animal, "unit": unit_of[rid],
                           "status": data.STATUS_OBSERVED, "Z": Z,
                           "window_status": [data.STATUS_OBSERVED] * L,
                           "boundaries": list(range(L + 1))}
    cohort = list(records)
    table = {"cohort": cohort, "supported": cohort, "animals": animals,
             "anesthesia": anesthesia, "unit_of": unit_of, "geometry": geometry,
             "transition_counts": {rid: T for rid in cohort},
             "records": {rid: {"sample_id": rid} for rid in cohort}}
    rows = data.build_design_rows(table, states)
    by_record: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        by_record.setdefault(row["record_id"], []).append(index)
    weight = 1.0 / (len(cohort) * T)
    return {"protocol": {}, "design": {"protocol_sha256": "x", "design_sha256": "y"},
            "receipt": {}, "tables": table, "states": states, "rows": rows,
            "rows_by_record": by_record,
            "target_row_weight": {rid: weight for rid in cohort},
            "input_identity": "synthetic"}


class ObservationStatusTest(unittest.TestCase):
    def test_missing_future_label_does_not_remove_or_change_the_origin(self) -> None:
        rng = np.random.default_rng(4)
        Z = rng.normal(size=(10, 2))
        tables = _tables({"r": ("A", "0")}, predictions=4)
        states = {"r": {"Z": Z, "window_status": [data.STATUS_OBSERVED] * 10}}
        baseline = data.build_design_rows(tables, states)

        Z_broken = Z.copy()
        Z_broken[9, 0] = np.nan
        states_broken = {"r": {"Z": Z_broken,
                               "window_status": [data.STATUS_OBSERVED] * 9 + [data.STATUS_NONFINITE_WINDOW]}}
        broken = data.build_design_rows(tables, states_broken)

        self.assertEqual(len(baseline), len(broken))
        for before, after in zip(baseline, broken):
            self.assertEqual(before["prefix_status"], data.STATUS_OBSERVED)
            np.testing.assert_array_equal(before["prefix_mean"], after["prefix_mean"])
            np.testing.assert_array_equal(before["current_value"], after["current_value"])
            if before["target"] != 9:
                self.assertEqual(after["status"], data.STATUS_OBSERVED)
                self.assertEqual(after["target_status"], data.STATUS_OBSERVED)
        last_before, last_after = baseline[-1], broken[-1]
        self.assertEqual(last_after["target_status"], data.STATUS_NONFINITE_WINDOW)
        self.assertEqual(last_after["status"], data.STATUS_NONFINITE_WINDOW)
        self.assertEqual(last_after["prefix_status"], data.STATUS_OBSERVED)

    def test_training_pool_with_missing_target_fails_without_fitting_subset(self) -> None:
        dataset = _synthetic_dataset(per_an=4)
        records = data.pool_records(dataset["tables"], "0", ["a0_0", "a0_1", "a0_2"])
        # Keep every input/prefix window finite but mark one training future
        # label unavailable: the pool must fail explicitly, never fit a subset.
        target_index = dataset["rows_by_record"][records[0]][-1]
        dataset["rows"][target_index]["target_status"] = data.STATUS_NONFINITE_WINDOW
        dataset["rows"][target_index]["status"] = data.STATUS_NONFINITE_WINDOW
        backend = runner._backend_modules()
        pool = runner._fit_pool(dataset, "0", ["a0_0", "a0_1", "a0_2"], backend,
                                cells=[("Mb", None, 0.05)])
        self.assertEqual(pool["status"], data.STATUS_NONFINITE_WINDOW)
        self.assertEqual(pool["models"], {})
        self.assertNotIn("training_rows", pool)

    def test_code_identity_covers_runner_and_data(self) -> None:
        identity = data.code_identity()
        self.assertIn("data.py", identity)
        self.assertIn("runner.py", identity)
        self.assertIn("background.py", identity)
        self.assertIn("density.py", identity)


class CoverageSupportTest(unittest.TestCase):
    def test_unknown_indicator_makes_coverage_unavailable(self) -> None:
        rows = [
            _rows("A", "A|0", "r1", target=6),
            _rows("B", "B|0", "r2", target=6),
        ]
        weights = {"r1": 0.5, "r2": 0.5}
        keys = [(row["animal"], row["unit"], row["record_id"], row["target"])
                for row in rows]
        for unknown in (None, float("nan")):
            result = data.pooled_indicator(
                rows, [True, unknown], expected_keys=keys,
                row_weight_by_record=weights)
            self.assertEqual(result["status"], "unavailable_full_support")
            self.assertIsNone(result["value"])
            self.assertEqual(result["support"]["unknown_rows"], 1)
        defined = data.pooled_indicator(
            rows, [True, False], expected_keys=keys,
            row_weight_by_record=weights)
        self.assertEqual(defined["status"], "defined")
        self.assertAlmostEqual(defined["value"], 0.5)

    def test_coverage_failure_does_not_erase_valid_nlpd(self) -> None:
        from experiments.toyoshima_mode_transition_round import density

        class _Distribution:
            def __init__(self, n_rows: int):
                self.mean = np.zeros((n_rows, 2))
                self.weights = np.full((n_rows, 2), 0.5)

            def logpdf(self, Y):
                return -0.5 * np.sum(np.asarray(Y, dtype=float) ** 2, axis=1)

            def marginal_interval(self, level):
                raise density.DensityError("interval failed",
                                           status=data.STATUS_NONFINITE_LOG_DENSITY)

        class _Model:
            def conditional(self, X, shift=None):
                return _Distribution(len(X))

        n = 3
        X_b = np.zeros((n, 5))
        X_t = np.zeros((n, 7))
        Y = np.ones((n, 2))
        g = np.zeros((n, 2))
        d = np.zeros((n, 2))
        models = {("Mb", None, 0.5): {"status": "ok", "model": _Model()}}
        output = runner._score_rows(
            density, models, [("Mb", None, 0.5)], X_b, X_t, Y, g, d)
        entry = output[("Mb", None, 0.5)]
        self.assertEqual(entry["score_status"], data.STATUS_SCORED)
        self.assertIsNotNone(entry["nll"])
        self.assertTrue(np.isfinite(entry["nll"]).all())
        self.assertEqual(entry["diagnostics_status"],
                         data.STATUS_NONFINITE_LOG_DENSITY)
        self.assertIsNone(entry["mse"])
        self.assertIsNone(entry["coverage_50"])


class ErrorPropagationTest(unittest.TestCase):
    def test_programming_error_is_not_swallowed_as_a_failed_cell(self) -> None:
        from experiments.toyoshima_mode_transition_round import density

        rng = np.random.default_rng(5)
        n = 12
        X_b = rng.normal(size=(n, 5))
        X_t = rng.normal(size=(n, 7))
        Y = rng.normal(size=(n, 2))
        g = rng.normal(size=(n, 2))
        d = rng.normal(size=(n, 2))
        weights = np.full(n, 1.0 / n)
        original = density.fit_prepared

        def broken(*args, **kwargs):
            raise TypeError("programming bug")

        density.fit_prepared = broken
        try:
            with self.assertRaises(TypeError):
                runner._fit_cells(
                    density, X_b, X_t, Y, g, d, weights, [("Mb", None, 0.25)])
        finally:
            density.fit_prepared = original


class PerOriginBlockTest(unittest.TestCase):
    def _dataset(self, *, broken: bool) -> tuple[dict, str, list[str]]:
        dataset = _synthetic_dataset(per_an=5, L=10)
        records = data.pool_records(dataset["tables"], "0", ["a0_0", "a0_1", "a0_2"])
        bad_record = records[0]
        if broken:
            state = dataset["states"][bad_record]
            state["Z"][7, 0] = np.nan
            state["window_status"][7] = data.STATUS_NONFINITE_WINDOW
            dataset["states"][bad_record] = state
            dataset["rows"] = data.build_design_rows(dataset["tables"], dataset["states"])
            dataset["rows_by_record"] = {}
            for index, row in enumerate(dataset["rows"]):
                dataset["rows_by_record"].setdefault(row["record_id"], []).append(index)
        return dataset, bad_record, records[1:]

    def test_bad_later_prefix_keeps_earlier_forecastable_origins(self) -> None:
        dataset_bad, bad_record, donor_records = self._dataset(broken=True)
        dataset_base, _, _ = self._dataset(broken=False)
        background, density = runner._backend_modules()
        nuisance, _ = runner._fit_nuisance(background, dataset_base, donor_records)

        block_bad = runner._block(dataset_bad, [bad_record], nuisance, background)
        block_base = runner._block(dataset_base, [bad_record], nuisance, background)
        bad_targets = [int(dataset_bad["rows"][index]["target"]) for index in block_bad["indices"]]
        base_targets = [int(dataset_base["rows"][index]["target"]) for index in block_base["indices"]]
        self.assertEqual(bad_targets, [6, 7])
        self.assertEqual(base_targets, [6, 7, 8, 9])
        self.assertEqual([row["target"] for row in block_bad["invalid_rows"]], [8, 9])
        self.assertTrue(all(row["reason"] == data.STATUS_NONFINITE_WINDOW
                            for row in block_bad["invalid_rows"]))

        for field in ("X_b", "X_t", "g", "d"):
            np.testing.assert_array_equal(block_bad[field], block_base[field][:2])
        np.testing.assert_array_equal(block_bad["Y"][0], block_base["Y"][0])
        self.assertTrue(np.isnan(block_bad["Y"][1]).any())
        self.assertEqual(list(block_bad["target_available"]), [True, False])

        pool = runner._fit_pool(dataset_base, "0", ["a0_1", "a0_2", "a0_3"], runner._backend_modules(),
                                cells=[("Mb", None, 0.25)])
        key = ("Mb", None, 0.25)
        self.assertEqual(pool["models"][key]["status"], "ok")
        scores = runner._score_rows(
            density, pool["models"], [key],
            block_bad["X_b"], block_bad["X_t"], block_bad["Y"],
            block_bad["g"], block_bad["d"],
            target_available=block_bad["target_available"],
        )
        baseline = runner._score_rows(
            density, pool["models"], [key],
            block_base["X_b"], block_base["X_t"], block_base["Y"],
            block_base["g"], block_base["d"],
        )
        self.assertAlmostEqual(float(scores[key]["nll"][0]),
                               float(baseline[key]["nll"][0]), places=12)
        self.assertTrue(np.isnan(scores[key]["nll"][1]))

        full_nll = np.full(len(dataset_bad["rows"]), np.nan)
        full_nll[block_bad["indices"]] = scores[key]["nll"]
        keys = data.registered_row_keys(dataset_bad["tables"])
        weights = dataset_bad["target_row_weight"]
        contrast = data.paired_difference(
            dataset_bad["rows"], full_nll, np.zeros(len(dataset_bad["rows"])),
            expected_keys=keys, row_weight_by_record=weights)
        self.assertEqual(contrast["status"], "unavailable_full_support")
        self.assertIsNone(contrast["value"])

    def test_training_pool_rejects_a_partially_invalid_prefix_record(self) -> None:
        dataset_bad, bad_record, _ = self._dataset(broken=True)
        animals = sorted({dataset_bad["tables"]["animals"][rid]
                          for rid in dataset_bad["tables"]["supported"]
                          if dataset_bad["tables"]["anesthesia"][rid] == "0"})
        pool = runner._fit_pool(dataset_bad, "0", animals[:3], runner._backend_modules(),
                                cells=[("Mb", None, 0.25)])
        self.assertEqual(pool["models"], {})
        self.assertIn(pool["status"], {data.STATUS_NONFINITE_WINDOW,
                                       "g_background_failure"})


class CacheKeyTest(unittest.TestCase):
    def _job(self, **overrides):
        job = {
            "kind": "inner",
            "anesthesia": "0",
            "pool_animals": ["A", "B"],
            "held_out_animals": ["C", "D"],
            "source_records": ["a", "b"],
            "model": "Mb",
            "rho": None,
            "eta": 0.25,
            "input_identity": "id",
            "code_identity": {"data.py": "h", "background.py": "h", "density.py": "h"},
        }
        job.update(overrides)
        job["key"] = data.job_key(job)
        return job

    def test_key_is_order_invariant_and_grid_sensitive(self) -> None:
        first = self._job()
        reordered = self._job(pool_animals=["B", "A"])
        self.assertEqual(first["key"], reordered["key"])
        reordered_records = self._job(source_records=["b", "a"])
        self.assertNotEqual(first["key"], reordered_records["key"])
        self.assertNotEqual(first["key"], self._job(eta=0.5)["key"])
        self.assertNotEqual(first["key"], self._job(model="Mt")["key"])
        self.assertNotEqual(first["key"], self._job(input_identity="other")["key"])
        self.assertNotEqual(first["key"], self._job(code_identity={"data.py": "x"})["key"])

    def test_fit_cache_misses_for_a_different_source_record_order(self) -> None:
        import tempfile

        cache = data.FitCache(tempfile.mkdtemp())
        job = self._job()
        self.assertIsNone(cache.load(job))
        cache.store(job, {"status": "invalid", "model": None})
        loaded = cache.load(job)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["key"], job["key"])
        self.assertEqual(loaded["source_records"], ["a", "b"])
        other = self._job(source_records=["b", "a"])
        self.assertIsNone(cache.load(other))
        self.assertNotEqual(cache.path(job), cache.path(other))



if __name__ == "__main__":
    unittest.main()

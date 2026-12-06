"""Synthetic, metadata-only tests for the independent Gate1 audit."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any

from experiments.toyoshima_state_sufficiency.audit.independent_metadata import (
    MetadataAuditError,
    audit_source_plan,
    build_record_geometry,
    metadata_census,
)


PRIMARY_LABELS = ("ASEL", "ASER", "BAGL", "BAGR")


def _manual_block(start: int, stop: int) -> dict[str, object]:
    """Independent fixture for half-period=0.5, first-frame=0 boundaries b(k)=k."""
    cycles = [[cycle, cycle + 1] for cycle in range(start, stop)]
    return {
        "cycle_interval": [start, stop],
        "cycle_frame_bounds": cycles,
        "frame_bounds": [start, stop],
    }


def _record(
    sample_id: str,
    animal: str,
    anesthesia: int,
    n_cycles: int,
    label_text: str,
    expected_rows: dict[str, tuple[str, int | None]],
    expected_repeats: tuple[str, ...],
) -> dict[str, Any]:
    anchor_count = n_cycles - 12
    anchors = []
    for j in range(anchor_count):
        anchors.append(
            {
                "anchor_index": j,
                "H": _manual_block(4 + j, 7 + j),
                "C": _manual_block(7 + j, 10 + j),
                "F": _manual_block(10 + j, 13 + j),
            }
        )
    label_bytes = label_text.encode("utf-8")
    literal_primary_rows = {
        label: {"status": status, "line_1based": line}
        for label, (status, line) in expected_rows.items()
    }
    return {
        "sample_id": sample_id,
        "animal": animal,
        "anesthesia": anesthesia,
        "animal_an_unit_id": f"animal={animal}|AN={anesthesia}",
        "expected_repeats_record_ids": list(expected_repeats),
        "frames": n_cycles,
        "N": n_cycles,
        "first_frame": 0.0,
        "half_period_frames": 0.5,
        "anchor_count": anchor_count,
        "P": _manual_block(0, 3),
        "guard": _manual_block(3, 4),
        "anchors": anchors,
        "signal": {
            "path": f"../data_ladder/c_elegans_salt/calcium/{sample_id}.npy",
            "dtype": "float32",
            "shape": [len(label_text.splitlines()), n_cycles],
            "array_nbytes": len(label_text.splitlines()) * n_cycles * 4,
        },
        "labels": {
            "path": f"../data_ladder/c_elegans_salt/calcium_ids/{sample_id}.txt",
            "sha256": hashlib.sha256(label_bytes).hexdigest(),
            "line_count": len(label_text.splitlines()),
            "literal_primary_rows": literal_primary_rows,
        },
    }


def _synthetic_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    labels = {
        "min13": "ASEL\nASER\nBAGL\nBAGR\n",
        "many": "BAGL\nBAGR\n",
        "short12": "ASER\nASEL\nBAGL\nBAGR\n",
    }
    expected = {
        "min13": {
            "ASEL": ("present", 1),
            "ASER": ("present", 2),
            "BAGL": ("present", 3),
            "BAGR": ("present", 4),
        },
        "many": {
            "ASEL": ("missing_label", None),
            "ASER": ("missing_label", None),
            "BAGL": ("present", 1),
            "BAGR": ("present", 2),
        },
        "short12": {
            "ASEL": ("present", 2),
            "ASER": ("present", 1),
            "BAGL": ("present", 3),
            "BAGR": ("present", 4),
        },
    }
    records = [
        _record("min13", "1", 0, 13, labels["min13"], expected["min13"], ("min13", "many")),
        _record("many", "1", 0, 19, labels["many"], expected["many"], ("min13", "many")),
        _record("short12", "2", 1, 12, labels["short12"], expected["short12"], ("short12",)),
    ]
    source_plan = {
        "source_contract": {
            "signal_path_template": "../data_ladder/c_elegans_salt/calcium/{sample_id}.npy",
            "labels_path_template": "../data_ladder/c_elegans_salt/calcium_ids/{sample_id}.txt",
            "dtype": "float32",
        },
        "cohort": {
            "record_ids": ["min13", "many", "short12"],
            "record_count": 3,
            "distinct_animals": 2,
            "animal_an_units": 2,
            "expected_record_repeats_by_animal_an": {
                "1|0": ["min13", "many"],
                "2|1": ["short12"],
            },
            "literal_primary_order": list(PRIMARY_LABELS),
            "record_neuron_slots": 12,
            "record_anchor_count": 8,
            "record_anchors_by_anesthesia": {"0": 8, "1": 0},
            "episode_neuron_slots": 32,
            "animal_an_neuron_units": 8,
            "anesthesia_neuron_strata": 8,
            "record_label_counts": {"ASEL": 2, "ASER": 2, "BAGL": 3, "BAGR": 3},
        },
        "geometry": {
            "cycle_count_formula": "N=floor((frames-first_frame)/(2*half_period_frames))",
            "boundary_formula": "b(k)=floor(first_frame+2*k*half_period_frames)",
            "blocks": {
                "P": "[0,3)",
                "guard": "[3,4)",
                "H": "[4+j,7+j)",
                "C": "[7+j,10+j)",
                "F": "[10+j,13+j)",
                "anchor_j": "0..N-13 inclusive",
            },
        },
        "records": records,
    }
    window_plan = {
        "records": [
            {
                "sample_id": record["sample_id"],
                "animal": record["animal"],
                "anesthesia": record["anesthesia"],
                "frames": record["frames"],
                "N": record["N"],
                "first_frame": record["first_frame"],
                "half_period_frames": record["half_period_frames"],
            }
            for record in records
        ]
    }
    protocol = {
        "geometry": {
            "cycle_count_formula": (
                "N=floor((frames-first_frame)/(2*half_period_frames)) using IEEE-754 binary64 values"
            ),
            "boundary_formula": (
                "b(k)=floor(first_frame+2*k*half_period_frames) using IEEE-754 binary64 values"
            ),
            "blocks": {
                "P": "[0,3)",
                "unused_guard": "[3,4)",
                "H_j": "[4+j,7+j)",
                "C_j": "[7+j,10+j)",
                "F_j": "[10+j,13+j)",
                "anchor_j": "j=0,...,N-13 inclusive",
            },
        },
        "data_and_unit_contract": {
            "source_plan_record_count": 3,
            "distinct_animals": 2,
            "animal_an_units": 2,
            "record_anchor_count": 8,
            "record_anchor_count_by_an": {"AN0": 8, "AN1": 0},
            "fixed_record_neuron_slots": 12,
            "fixed_episode_neuron_slots": 32,
            "fixed_animal_an_neuron_units": 8,
            "fixed_an_neuron_strata": 8,
            "primary_literal_labels": list(PRIMARY_LABELS),
        },
    }
    return source_plan, window_plan, protocol, labels


class BuildRecordGeometryTests(unittest.TestCase):
    def test_minimum_n_has_one_anchor_and_exact_blocks(self) -> None:
        geometry = build_record_geometry(frames=13, first_frame=0.0, half_period_frames=0.5)

        self.assertEqual(geometry.N, 13)
        self.assertEqual(geometry.cycle_bounds, tuple((i, i + 1) for i in range(13)))
        self.assertEqual(geometry.anchor_count, geometry.N - 12)
        self.assertEqual(geometry.P.cycle_interval, (0, 3))
        self.assertEqual(geometry.P.frame_bounds, (0, 3))
        self.assertEqual(geometry.guard.cycle_interval, (3, 4))
        self.assertEqual(geometry.guard.frame_bounds, (3, 4))
        self.assertEqual(geometry.anchors[0].H_bounds, (4, 7))
        self.assertEqual(geometry.anchors[0].C_bounds, (7, 10))
        self.assertEqual(geometry.anchors[0].F_bounds, (10, 13))

    def test_short_record_n12_has_no_anchors_but_valid_p_and_guard(self) -> None:
        geometry = build_record_geometry(frames=12, first_frame=0.0, half_period_frames=0.5)

        self.assertEqual(geometry.N, 12)
        self.assertEqual(geometry.anchor_count, 0)
        self.assertEqual(geometry.N - 12, 0)
        self.assertEqual(geometry.P.frame_bounds, (0, 3))
        self.assertEqual(geometry.guard.frame_bounds, (3, 4))
        self.assertEqual(geometry.last_cycle_boundary, 12)

    def test_full_precision_binary64_boundary_order(self) -> None:
        geometry = build_record_geometry(
            frames=6000,
            first_frame=123.64418569227263,
            half_period_frames=123.64418569227263,
        )

        self.assertEqual(geometry.N, 23)
        self.assertEqual(
            geometry.cycle_bounds[:3],
            ((123, 370), (370, 618), (618, 865)),
        )
        self.assertEqual(geometry.P.frame_bounds, (123, 865))
        self.assertEqual(geometry.last_cycle_boundary, 5811)

    def test_cross_anchor_relations_hold_for_available_lags(self) -> None:
        geometry = build_record_geometry(frames=19, first_frame=0.0, half_period_frames=0.5)
        by_index = {anchor.anchor_index: anchor for anchor in geometry.anchors}

        self.assertEqual(len(by_index), 7)
        self.assertEqual(geometry.N - 12, 7)
        self.assertEqual(by_index[0].F, by_index[3].C)
        self.assertEqual(by_index[0].F, by_index[6].H)
        self.assertEqual(by_index[3].F, by_index[6].C)

    def test_rejects_invalid_frames_clock_and_unusable_short_geometry(self) -> None:
        invalid_cases = (
            (0, 0.0, 0.5),
            (13.0, 0.0, 0.5),
            (13, -0.1, 0.5),
            (13, float("nan"), 0.5),
            (13, 0.0, 0.0),
            (13, 0.0, float("inf")),
            (11, 0.0, 0.5),
            (13, 0.0, 0.4),
        )
        for frames, first_frame, half_period in invalid_cases:
            with self.subTest(frames=frames, first_frame=first_frame, half_period=half_period):
                with self.assertRaises(MetadataAuditError):
                    build_record_geometry(frames, first_frame, half_period)


class AuditSourcePlanTests(unittest.TestCase):
    def _run_synthetic_audit(self, source_plan, window_plan, protocol, labels):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for sample_id, content in labels.items():
            (root / f"{sample_id}.txt").write_text(content, encoding="utf-8")
        return audit_source_plan(source_plan, window_plan, protocol, root)

    def test_synthetic_audit_reports_metadata_census_and_actual_label_rows(self) -> None:
        source_plan, window_plan, protocol, labels = _synthetic_inputs()
        report = self._run_synthetic_audit(source_plan, window_plan, protocol, labels)
        census = metadata_census(report)

        self.assertEqual(report.status, "METADATA_ONLY_PASS")
        self.assertEqual(report.scope, "metadata_only_no_signal_arrays_no_features_no_outcomes")
        self.assertEqual(report.total_anchors, 8)
        self.assertEqual(census["fixed_record_neuron_slots"], 12)
        self.assertEqual(census["fixed_episode_neuron_slots"], 32)
        self.assertEqual(census["fixed_animal_an_neuron_units"], 8)
        self.assertEqual(census["fixed_an_neuron_strata"], 8)
        self.assertEqual(
            census["record_label_counts"],
            {"ASEL": 2, "ASER": 2, "BAGL": 3, "BAGR": 3},
        )
        self.assertEqual(census["record_count"], 3)
        self.assertEqual(census["record_count_by_AN"], {"AN0": 2, "AN1": 1})
        self.assertEqual(census["anchor_count_by_AN"], {"AN0": 8, "AN1": 0})
        anchors_by_sample = {
            record["sample_id"]: record["anchor_indices"]
            for record in census["records_by_AN"]["AN0"]
        }
        self.assertEqual(anchors_by_sample["min13"], [0])
        self.assertEqual(anchors_by_sample["many"], list(range(7)))

        results = {record.sample_id: record for record in report.records}
        self.assertEqual(results["min13"].geometry.N, 13)
        self.assertEqual(results["short12"].geometry.anchor_count, 0)
        self.assertEqual(results["many"].F_equals_C_checks, 4)
        self.assertEqual(results["many"].F_equals_H_checks, 1)
        row_positions = {
            item.label: item.line_1based for item in results["short12"].primary_label_rows
        }
        self.assertEqual(row_positions, {"ASEL": 2, "ASER": 1, "BAGL": 3, "BAGR": 4})
        missing_status = {
            item.label: item.status for item in results["many"].primary_label_rows
        }
        self.assertEqual(missing_status["ASEL"], "missing_label")

    def test_detects_plan_frame_bounds_and_nested_identity_mismatch(self) -> None:
        source_plan, window_plan, protocol, labels = _synthetic_inputs()
        source_plan["records"][1]["anchors"][3]["C"]["frame_bounds"] = [50, 53]
        with self.assertRaises(MetadataAuditError) as raised:
            self._run_synthetic_audit(source_plan, window_plan, protocol, labels)

        message = str(raised.exception)
        self.assertIn("sample many.anchors[3].C.frame_bounds mismatch", message)
        self.assertIn("sample many cross-anchor identity F_0=C_3 failed", message)

    def test_detects_primary_label_row_position_mismatch(self) -> None:
        source_plan, window_plan, protocol, labels = _synthetic_inputs()
        source_plan["records"][0]["labels"]["literal_primary_rows"]["ASEL"]["line_1based"] = 4
        with self.assertRaises(MetadataAuditError) as raised:
            self._run_synthetic_audit(source_plan, window_plan, protocol, labels)

        self.assertIn("literal primary row 'ASEL' disagrees with source_plan", str(raised.exception))

    def test_detects_cohort_and_record_repeat_membership_mismatch(self) -> None:
        source_plan, window_plan, protocol, labels = _synthetic_inputs()
        cohort = source_plan["cohort"]
        cohort["record_ids"] = ["many", "min13", "short12"]
        cohort["expected_record_repeats_by_animal_an"]["1|0"] = ["min13"]
        source_plan["records"][0]["expected_repeats_record_ids"] = ["min13"]

        with self.assertRaises(MetadataAuditError) as raised:
            self._run_synthetic_audit(source_plan, window_plan, protocol, labels)

        message = str(raised.exception)
        self.assertIn("source_plan.cohort.record_ids=", message)
        self.assertIn("source_plan.cohort.expected_record_repeats_by_animal_an", message)
        self.assertIn("min13.expected_repeats_record_ids", message)

    def test_detects_fixed_slot_and_actual_label_count_mismatch(self) -> None:
        source_plan, window_plan, protocol, labels = _synthetic_inputs()
        protocol["data_and_unit_contract"]["fixed_episode_neuron_slots"] = 31
        source_plan["cohort"]["record_label_counts"]["ASEL"] = 1

        with self.assertRaises(MetadataAuditError) as raised:
            self._run_synthetic_audit(source_plan, window_plan, protocol, labels)

        message = str(raised.exception)
        self.assertIn("protocol.data_and_unit_contract.fixed_episode_neuron_slots=31, recomputed=32", message)
        self.assertIn("record_label_counts", message)



    def test_detects_signal_metadata_shape_dtype_bytes_and_path_mismatches(self) -> None:
        source_plan, window_plan, protocol, labels = _synthetic_inputs()
        signal = source_plan["records"][0]["signal"]
        signal["shape"] = [5, 13]
        signal["dtype"] = "float64"
        signal["array_nbytes"] = 260
        signal["path"] = "../data_ladder/c_elegans_salt/calcium/other.npy"
        source_plan["records"][0]["labels"]["path"] = (
            "../data_ladder/c_elegans_salt/calcium_ids/other.txt"
        )

        with self.assertRaises(MetadataAuditError) as raised:
            self._run_synthetic_audit(source_plan, window_plan, protocol, labels)

        message = str(raised.exception)
        self.assertIn("signal.shape=", message)
        self.assertIn("signal.dtype='float64'", message)
        self.assertIn("signal.array_nbytes=260", message)
        self.assertIn("signal.path=", message)
        self.assertIn("labels.path=", message)
if __name__ == "__main__":
    unittest.main()

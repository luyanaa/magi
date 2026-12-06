"""Consumer regressions for the mode-transition metadata inventory and rosters."""

from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from experiments.toyoshima_mode_transition_design import preflight


def _write_npy(path: Path, shape: tuple[int, ...], major: int, fortran: bool) -> int:
    header = repr({"descr": "<f4", "fortran_order": fortran, "shape": shape}) + " " * 7 + "\n"
    header_bytes = header.encode("latin1")
    length_format = "<H" if major == 1 else "<I"
    payload = b"\x00" * (preflight._ITEMSIZE["f4"] * shape[0] * shape[1])
    offset = 6 + 2 + struct.calcsize(length_format) + len(header_bytes)
    path.write_bytes(b"\x93NUMPY" + bytes((major, 0))
                     + struct.pack(length_format, len(header_bytes)) + header_bytes + payload)
    return offset


def _record(sample_id: str, animal: str, anesthesia: int) -> dict[str, str]:
    return {
        "sample_id": sample_id,
        "animal": animal,
        "anesthesia": str(anesthesia),
        "unit": f"{animal}|{anesthesia}",
    }


class PanelSemanticsTest(unittest.TestCase):
    def test_animal_union_keeps_animals_but_not_record_common(self) -> None:
        labels = {"r1": {"X", "Y"}, "r2": {"Y", "Z"}, "r3": {"X", "Z"}}
        records = ["r1", "r2", "r3"]
        animals = {"A": ["r1", "r2"], "B": ["r3"]}

        self.assertEqual(preflight.record_common_panel(labels, records), [])
        self.assertEqual(preflight.any_record_common_panel(labels, animals), ["X", "Z"])

    def test_animal_and_an_units_do_not_merge_sessions(self) -> None:
        labels = {"r15": {"Q", "S"}, "r18": {"S"}}
        animals = {"15": ["r15", "r18"]}
        units = {"15|1": ["r15"], "15|0": ["r18"]}

        self.assertEqual(preflight.any_record_common_panel(labels, animals), ["Q", "S"])
        self.assertEqual(preflight.any_record_common_panel(labels, units), ["S"])

        coverage = preflight.label_coverage("Q", labels, ["r15", "r18"], units)
        self.assertEqual(coverage["group_count"], 1)
        self.assertEqual(coverage["missing_groups"], ["15|0"])
        self.assertEqual(coverage["missing_records"], ["r18"])


class JointSupportBoundaryTest(unittest.TestCase):
    def test_marginal_group_union_does_not_imply_joint_record_support(self) -> None:
        labels = {"rec1": {"A"}, "rec2": {"B"}}
        records = ["rec1", "rec2"]
        animals = {"animal1": records}

        # Marginal: each label is visible somewhere for the same animal.
        self.assertEqual(preflight.any_record_common_panel(labels, animals), ["A", "B"])
        # Joint: production helper reports every record unsupported; no record
        # carries both labels, so nothing may be padded or concatenated.
        support = preflight.joint_support(labels, records, panel=("A", "B"))
        self.assertEqual(support["rec1"],
                         {"supported": False, "present_labels": ["A"], "missing_labels": ["B"]})
        self.assertEqual(support["rec2"],
                         {"supported": False, "present_labels": ["B"], "missing_labels": ["A"]})
        self.assertEqual(preflight.joint_supported_records(labels, records, panel=("A", "B")), [])

    def test_partial_panel_is_unsupported_not_padded(self) -> None:
        labels = {"r1": {"RIMR"}, "r2": {"RIMR", "RMED"}}

        support = preflight.joint_support(labels, ["r1", "r2"])
        self.assertFalse(support["r1"]["supported"])
        self.assertEqual(support["r1"]["present_labels"], ["RIMR"])
        self.assertEqual(support["r1"]["missing_labels"], ["RMED"])
        self.assertTrue(support["r2"]["supported"])
        self.assertEqual(preflight.joint_supported_records(labels, ["r1", "r2"]), ["r2"])


class CanonicalGeometryTest(unittest.TestCase):
    def test_fractional_first_and_period_floors_are_exact(self) -> None:
        geometry = preflight.canonical_geometry(
            first_frame=171.409164646197,
            half_period_frames=171.409164646197,
            frames=6000,
            N=17,
        )

        self.assertEqual(geometry["L"], 78)
        self.assertEqual(geometry["T"], 72)
        self.assertEqual(geometry["boundaries"][:3], [1542, 1599, 1656])
        # At j=17 the exact fractional period floors to 2514; rounded 171.409 would give 2513.
        self.assertEqual(geometry["boundaries"][17], 2514)
        self.assertEqual(geometry["boundaries"][-1], 5999)

    def test_windows_are_adjacent_and_predictions_isolate_future(self) -> None:
        geometry = preflight.canonical_geometry(
            first_frame=123.64418569227263,
            half_period_frames=123.64418569227263,
            frames=6000,
            N=23,
        )
        windows = geometry["windows"]
        predictions = geometry["predictions"]

        self.assertEqual(len(windows), geometry["L"])
        for left, right in zip(windows, windows[1:]):
            self.assertEqual(left["stop"], right["start"])
            self.assertLess(left["start"], left["stop"])
        self.assertEqual(windows[-1]["stop"], geometry["boundaries"][-1])

        self.assertEqual(predictions[0], {"current": 5, "prefix_count": 6, "target": 6})
        self.assertEqual(predictions[-1]["current"], geometry["L"] - 2)
        self.assertEqual(predictions[-1]["target"], geometry["L"] - 1)
        self.assertEqual(len(predictions), geometry["T"])
        self.assertEqual(geometry["T"], geometry["L"] - 6)
        self.assertEqual(min(p["current"] for p in predictions), 5)
        self.assertFalse({p["target"] for p in predictions}
                         & set(range(preflight.WARMUP_WINDOWS)))
        for prediction in predictions:
            self.assertEqual(prediction["target"], prediction["current"] + 1)
            self.assertEqual(prediction["prefix_count"], prediction["current"] + 1)
            self.assertLess(prediction["current"], prediction["target"])

    def test_independent_N_disagreement_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            preflight.canonical_geometry(123.64418569227263, 123.64418569227263, 6000, 22)

    def test_geometry_table_is_keyed_once_per_record(self) -> None:
        record = {"sample_id": "r1", "first_frame": 0.0, "half_period_frames": 1.0,
                  "frames": 10, "N": 5}
        table = preflight.build_geometry_table([record])
        self.assertEqual(list(table), ["r1"])
        with self.assertRaises(ValueError):
            preflight.build_geometry_table([record, dict(record)])


class RosterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.records = [
            _record("a0", "A", 0), _record("a1", "A", 1),
            _record("b0", "B", 0), _record("b1", "B", 1),
            _record("c0", "C", 0), _record("c1", "C", 1),
            _record("d0", "D", 0),
        ]
        self.scorable = [record["sample_id"] for record in self.records]
        self.animal_of = {record["sample_id"]: record["animal"] for record in self.records}
        self.unit_of = {record["sample_id"]: record["unit"] for record in self.records}
        self.anesthesia_of = {
            record["sample_id"]: record["anesthesia"] for record in self.records
        }
        self.transitions = {"a0": 1, "a1": 2, "b0": 3, "b1": 4, "c0": 5, "c1": 6, "d0": 7}

    def _build(self) -> dict:
        return preflight.build_target_rosters(
            self.scorable, self.animal_of, self.unit_of,
            self.anesthesia_of, self.transitions,
        )

    def test_source_is_same_an_and_excludes_target_animal_everywhere(self) -> None:
        rosters = self._build()

        a0 = rosters["rosters"]["A|0"]
        self.assertEqual(a0["target_anesthesia"], "0")
        self.assertEqual(a0["target_g_source_records"], ["b0", "c0", "d0"])
        self.assertEqual(a0["target_g_source_animals"], ["B", "C", "D"])
        self.assertTrue(all(self.anesthesia_of[r] == "0"
                            for r in a0["target_g_source_records"]))
        self.assertNotIn("a0", a0["target_g_source_records"])
        self.assertNotIn("a1", a0["target_g_source_records"])

        a1 = rosters["rosters"]["A|1"]
        self.assertEqual(a1["target_anesthesia"], "1")
        self.assertEqual(a1["target_g_source_records"], ["b1", "c1"])
        self.assertTrue(all(self.anesthesia_of[r] == "1"
                            for r in a1["target_g_source_records"]))
        self.assertNotIn("a0", a1["target_g_source_records"])
        self.assertNotIn("a1", a1["target_g_source_records"])

        # Same-AN separation holds for another animal with records in both AN.
        b0 = rosters["rosters"]["B|0"]
        self.assertEqual(b0["target_g_source_records"], ["a0", "c0", "d0"])
        self.assertNotIn("b0", b0["target_g_source_records"])
        self.assertNotIn("b1", b0["target_g_source_records"])
        b1 = rosters["rosters"]["B|1"]
        self.assertEqual(b1["target_g_source_records"], ["a1", "c1"])
        self.assertNotIn("b0", b1["target_g_source_records"])
        self.assertNotIn("b1", b1["target_g_source_records"])

        for unit, roster in rosters["rosters"].items():
            self.assertTrue(all(
                self.anesthesia_of[r] == roster["target_anesthesia"]
                for r in roster["target_g_source_records"]
            ), unit)
            self.assertNotIn(roster["target_animal"], roster["target_g_source_animals"])

    def test_crossfit_donor_g_excludes_validation_and_current_donor(self) -> None:
        rosters = self._build()

        roster_a0 = rosters["rosters"]["A|0"]
        self.assertEqual(roster_a0["target_g_source_records"], ["b0", "c0", "d0"])
        outer = {entry["training_animal"]: entry
                 for entry in roster_a0["outer_training_g_crossfit"]}
        self.assertEqual(outer["B"]["training_records"], ["b0"])
        self.assertEqual(outer["B"]["donor_g_source_animals"], ["C", "D"])
        self.assertEqual(outer["B"]["donor_g_source_records"], ["c0", "d0"])
        for entry in outer.values():
            self.assertFalse(entry["training_animal_in_donor_source"])
            self.assertFalse(entry["target_animal_in_donor_source"])

        fold_b = next(fold for fold in roster_a0["inner_folds"]
                      if fold["validation_animal"] == "B")
        self.assertEqual(fold_b["validation_records"], ["b0"])
        self.assertEqual(fold_b["validation_g_source_animals"], ["C", "D"])
        self.assertEqual(fold_b["validation_g_source_records"], ["c0", "d0"])
        self.assertEqual(fold_b["validation_overlap_validation_g"], 0)
        self.assertEqual(fold_b["crossfit_count"], 2)

        crossfit = {entry["training_animal"]: entry
                    for entry in fold_b["inner_training_g_crossfit"]}
        self.assertEqual(crossfit["C"]["training_records"], ["c0"])
        self.assertEqual(crossfit["C"]["donor_g_source_animals"], ["D"])
        self.assertEqual(crossfit["C"]["donor_g_source_records"], ["d0"])
        self.assertEqual(crossfit["D"]["training_records"], ["d0"])
        self.assertEqual(crossfit["D"]["donor_g_source_animals"], ["C"])
        self.assertEqual(crossfit["D"]["donor_g_source_records"], ["c0"])
        for entry in crossfit.values():
            self.assertFalse(entry["training_animal_in_donor_source"])
            self.assertFalse(entry["validation_animal_in_donor_source"])
            self.assertFalse(entry["target_animal_in_donor_source"])

        # AN1 roster: S={B,C}; for v=B, donor C gets an empty cross-fit source.
        fold_b1 = next(fold for fold in rosters["rosters"]["A|1"]["inner_folds"]
                       if fold["validation_animal"] == "B")
        self.assertEqual(fold_b1["validation_records"], ["b1"])
        self.assertEqual(fold_b1["validation_g_source_records"], ["c1"])
        self.assertEqual(fold_b1["crossfit_count"], 1)
        self.assertEqual(fold_b1["inner_training_g_crossfit"][0]["training_animal"], "C")
        self.assertEqual(fold_b1["inner_training_g_crossfit"][0]["training_records"], ["c1"])
        self.assertEqual(fold_b1["inner_training_g_crossfit"][0]["donor_g_source_records"], [])

        for roster in rosters["rosters"].values():
            target = roster["target_animal"]
            for entry in roster["outer_training_g_crossfit"]:
                self.assertNotIn(entry["training_animal"], entry["donor_g_source_animals"])
                self.assertNotIn(target, entry["donor_g_source_animals"])
                self.assertFalse(
                    set(entry["training_records"]) & set(entry["donor_g_source_records"])
                )
            for fold in roster["inner_folds"]:
                for entry in fold["inner_training_g_crossfit"]:
                    self.assertNotIn(entry["training_animal"], entry["donor_g_source_animals"])
                    self.assertNotIn(fold["validation_animal"], entry["donor_g_source_animals"])
                    self.assertNotIn(target, entry["donor_g_source_animals"])
                    self.assertFalse(
                        set(entry["training_records"]) & set(entry["donor_g_source_records"])
                    )
                    self.assertFalse(
                        set(entry["donor_g_source_records"]) & set(fold["validation_records"])
                    )


class WeightMetadataTest(unittest.TestCase):
    def test_source_weights_split_animal_record_transition(self) -> None:
        records = ["b1", "b2", "c1"]
        animal_of = {"b1": "B", "b2": "B", "c1": "C"}
        counts = {"b1": 2, "b2": 3, "c1": 4}

        weights = preflight.source_transition_weights(records, animal_of, counts)

        self.assertEqual(weights["animal_weight"], {"B": 0.5, "C": 0.5})
        self.assertEqual(weights["record_weight"], {"b1": 0.25, "b2": 0.25, "c1": 0.5})
        self.assertAlmostEqual(weights["sum_animal_weight"], 1.0)
        self.assertAlmostEqual(weights["sum_record_weight"], 1.0)
        self.assertAlmostEqual(weights["sum_transition_weight"], 1.0)
        self.assertAlmostEqual(weights["transition_weight"]["b1"] * 2, 0.25)

    def test_target_weights_require_full_expected_roster(self) -> None:
        records = ["a1", "b1", "b2", "c1"]
        animal_of = {"a1": "A", "b1": "B", "b2": "B", "c1": "C"}
        unit_of = {"a1": "A|0", "b1": "B|0", "b2": "B|1", "c1": "C|0"}
        counts = {"a1": 1, "b1": 2, "b2": 3, "c1": 4}
        kwargs = {
            "expected_animals": ("A", "B", "C"),
            "expected_units": ("A|0", "B|0", "B|1", "C|0"),
            "expected_records": ("a1", "b1", "b2", "c1"),
            "expected_transition_counts": counts,
        }

        complete = preflight.target_aggregation_weights(
            records, animal_of, unit_of, counts, **kwargs
        )
        self.assertTrue(complete["complete"])
        self.assertEqual(complete["missing_expected_animals"], [])
        self.assertEqual(complete["animal_weight"], {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
        self.assertAlmostEqual(complete["unit_weight"]["B|0"], 1 / 6)
        self.assertAlmostEqual(complete["record_weight"]["b1"], 1 / 6)
        self.assertAlmostEqual(complete["target_row_weight"]["b1"], 1 / 12)
        self.assertAlmostEqual(complete["sum_animal_weight"], 1.0)
        self.assertAlmostEqual(complete["sum_unit_weight"], 1.0)
        self.assertAlmostEqual(complete["sum_record_weight"], 1.0)
        self.assertAlmostEqual(complete["sum_target_row_weight"], 1.0)
        self.assertEqual(complete["target_transition_count"], 10)

        subset = preflight.target_aggregation_weights(
            records, animal_of, unit_of, counts,
            **{**kwargs, "expected_animals": ("A", "B", "C", "D")},
        )
        self.assertFalse(subset["complete"])
        self.assertEqual(subset["missing_expected_animals"], ["D"])
        for key in ("animal_weight", "unit_weight", "record_weight", "target_row_weight",
                    "sum_animal_weight", "sum_unit_weight", "sum_record_weight",
                    "sum_target_row_weight"):
            self.assertIsNone(subset[key])

        # Animal A is present but its A|1 unit is missing: weights must be
        # unavailable, otherwise A|0 would silently absorb the whole animal weight.
        missing_unit = preflight.target_aggregation_weights(
            records, animal_of, unit_of, counts,
            **{**kwargs, "expected_units": ("A|0", "A|1", "B|0", "B|1", "C|0")},
        )
        self.assertFalse(missing_unit["complete"])
        self.assertEqual(missing_unit["missing_expected_units"], ["A|1"])
        self.assertIsNone(missing_unit["animal_weight"])
        self.assertIsNone(missing_unit["unit_weight"])
        self.assertIsNone(missing_unit["record_weight"])
        self.assertIsNone(missing_unit["target_row_weight"])

        # A changed frozen T_r must invalidate the row weights.
        wrong_counts = {**counts, "b1": 99}
        mismatch = preflight.target_aggregation_weights(
            records, animal_of, unit_of, counts,
            **{**kwargs, "expected_transition_counts": wrong_counts},
        )
        self.assertFalse(mismatch["complete"])
        self.assertEqual(mismatch["transition_count_mismatches"],
                         {"b1": {"actual": 2, "expected": 99}})
        self.assertIsNone(mismatch["target_row_weight"])


class ShaPinValidationTest(unittest.TestCase):
    def test_missing_pin_fails_cleanly(self) -> None:
        actual = {
            key: hashlib.sha256(key.encode("utf-8")).hexdigest()
            for key in preflight.PIN_KEYS
        }
        complete = preflight.validate_sha256_pins(dict(actual), actual)
        self.assertTrue(complete["ok"])

        missing = dict(actual)
        missing.pop(preflight.PIN_KEYS[0])
        result = preflight.validate_sha256_pins(missing, actual)
        self.assertFalse(result["ok"])
        self.assertEqual(result["missing"], [preflight.PIN_KEYS[0]])
        self.assertIsNone(result["rows"][preflight.PIN_KEYS[0]]["declared"])
        self.assertFalse(result["rows"][preflight.PIN_KEYS[0]]["matches"])


class NpyHeaderTest(unittest.TestCase):
    def test_v1_and_v2_offsets_and_fortran_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v1 = Path(tmp) / "v1.npy"
            v2 = Path(tmp) / "v2.npy"
            v1_offset = _write_npy(v1, (2, 3), major=1, fortran=True)
            v2_offset = _write_npy(v2, (4, 5), major=2, fortran=False)

            header1 = preflight.read_npy_header(v1)
            header2 = preflight.read_npy_header(v2)

        self.assertEqual(header1["data_offset"], v1_offset)
        self.assertEqual(header1["shape"], [2, 3])
        self.assertEqual(header1["dtype"], "float32")
        self.assertTrue(header1["fortran_order"])
        self.assertEqual(header1["file_bytes"], v1_offset + 2 * 3 * 4)

        self.assertEqual(header2["data_offset"], v2_offset)
        self.assertEqual(header2["shape"], [4, 5])
        self.assertFalse(header2["fortran_order"])
        self.assertEqual(header2["file_bytes"], v2_offset + 4 * 5 * 4)

    def test_malformed_and_truncated_headers_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_magic = Path(tmp) / "bad_magic.npy"
            bad_magic.write_bytes(b"NOTNPY\x01\x00" + struct.pack("<H", 2) + b"{}")
            truncated = Path(tmp) / "truncated.npy"
            truncated.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", 100) + b"{'descr'")
            unsupported = Path(tmp) / "unsupported.npy"
            unsupported.write_bytes(b"\x93NUMPY\x04\x00" + struct.pack("<I", 2) + b"{}")
            for path in (bad_magic, truncated, unsupported):
                with self.assertRaises(ValueError):
                    preflight.read_npy_header(path)


if __name__ == "__main__":
    unittest.main()

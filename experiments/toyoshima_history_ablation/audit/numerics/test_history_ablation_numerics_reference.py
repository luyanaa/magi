"""Minimal consumer/numeric tests for the independent BH audit reference."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from experiments.toyoshima_history_ablation.audit.numerics import cli
from experiments.toyoshima_history_ablation.audit.numerics import reference as ref


def _text(value: Fraction | None) -> str | None:
    return None if value is None else f"{value.numerator}/{value.denominator}"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _block(record_id: str, animal: str, neuron: str, anchor: int | None, kind: str, psi: Fraction | None, status: str = "supported") -> dict:
    anchor_path = "" if anchor is None else f"anchor={anchor}|"
    identifier = f"record={record_id}|{anchor_path}neuron={neuron}|block={kind}"
    row = {
        "block_id": identifier,
        "record_id": record_id,
        "animal": animal,
        "AN": 0,
        "neuron": neuron,
        "block": kind,
        "anchor_index": anchor,
        "cycle_interval": [0, 3],
        "cycle_frame_bounds": [[0, 1], [1, 2], [2, 3]],
        "frame_bounds": [0, 3],
        "cycle_centers_exact": ["1/1", "2/1", "3/1"],
        "contrast_coefficients_exact": ["1/1", "-2/1", "1/1"],
        "cycle_means_exact": None,
        "U_tilde_exact": None,
        "s2_exact": None,
        "psi": None,
        "sign": None,
        "finite_counts_by_cycle": None,
        "exact_constant_pair": None,
        "status": status,
    }
    if status == "supported" and psi is not None:
        row.update({
            "U_tilde_exact": _text(psi),
            "s2_exact": "1/1",
            "psi": float(psi),
            "sign": 1 if psi > 0 else (-1 if psi < 0 else 0),
            "finite_counts_by_cycle": [1, 1, 1],
            "exact_constant_pair": [1 if psi > 0 else (-1 if psi < 0 else 0), _text(psi * psi)],
        })
    return row


def _episode(record_id: str, animal: str, neuron: str, anchor: int, target_unit: str, f_value: Fraction | None, weight: Fraction | None, models: dict | None) -> dict:
    return {
        "episode_id": f"record={record_id}|anchor={anchor}|neuron={neuron}",
        "target_unit_id": target_unit,
        "record_id": record_id,
        "animal": animal,
        "AN": 0,
        "neuron": neuron,
        "anchor_index": anchor,
        "block_refs": {
            "P": f"record={record_id}|neuron={neuron}|block=P",
            "H": f"record={record_id}|anchor={anchor}|neuron={neuron}|block=H",
            "C": f"record={record_id}|anchor={anchor}|neuron={neuron}|block=C",
            "F": f"record={record_id}|anchor={anchor}|neuron={neuron}|block=F",
        },
        "target_weight_exact": _text(weight),
        "target_status": "scored" if models else "source_only_not_scored",
        "models": models or {model: {"status": "source_only_not_scored", "prediction": None, "loss": None, "weighted_leverage": None} for model in ("B0", "B1", "B2", "B3")},
    }


def _fit(model: str, p: int) -> dict:
    return {
        "status": "full_rank", "K": 1, "n_rows": 3, "p_columns": p, "rank": p,
        "nominal_df": 3 - p, "tau": 1e-15, "sigma_max": 1.0,
        "column_names": ["onehot_s_C=+1"] + ["psi_C", "psi_P", "psi_H"][:p - 1],
        "source_column_norms": [1.0] * p, "singular_values": [1.0] * p,
        "beta_basis": "original_unscaled_declared_columns", "beta": [0.0] * p,
    }


def _fixture(directory: Path) -> dict[str, Path]:
    neuron = "ASEL"
    source = {
        "2": [(Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)), (Fraction(1, 2), Fraction(1), Fraction(0))],
        "3": [(Fraction(3, 4), Fraction(-1, 2), Fraction(11, 4))],
    }
    target = [(Fraction(1, 2), Fraction(1, 4), Fraction(1)), (Fraction(3, 4), Fraction(-1, 4), Fraction(2))]
    blocks = []
    episodes = []
    for record_id, values in source.items():
        animal = record_id
        blocks.append(_block(record_id, animal, neuron, None, "P", Fraction(1, 2)))
        for anchor, (c_value, h_value, f_value) in enumerate(values):
            blocks.append(_block(record_id, animal, neuron, anchor, "H", h_value))
            blocks.append(_block(record_id, animal, neuron, anchor, "C", c_value))
            blocks.append(_block(record_id, animal, neuron, anchor, "F", f_value))
            episodes.append(_episode(record_id, animal, neuron, anchor, f"animal={animal}|AN=0|neuron={neuron}", f_value, None, None))
    blocks.append(_block("1", "1", neuron, None, "P", Fraction(1, 2)))
    target_models = []
    for anchor, (c_value, h_value, f_value) in enumerate(target):
        blocks.append(_block("1", "1", neuron, anchor, "H", h_value))
        blocks.append(_block("1", "1", neuron, anchor, "C", c_value))
        blocks.append(_block("1", "1", neuron, anchor, "F", f_value))
        loss_map = {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}
        models = {model: {"status": "scored", "prediction": float(f_value) + math.sqrt(loss), "loss": loss, "weighted_leverage": 0.5} for model, loss in loss_map.items()}
        target_models.append(models)
        episodes.append(_episode("1", "1", neuron, anchor, "animal=1|AN=0|neuron=ASEL", f_value, Fraction(1, 2), models))
    fits = {model: _fit(model, 1 + index) for index, model in enumerate(("B0", "B1", "B2", "B3"))}
    fold = {
        "target_unit_id": "animal=1|AN=0|neuron=ASEL", "target_animal": "1", "AN": 0, "neuron": neuron,
        "requested": True, "status": "fits_estimable", "source_pool_record_ids": ["1", "2", "3"],
        "heldout_record_ids_all_AN": ["1"], "eligible_donor_animals": ["2", "3"], "excluded_donors": [],
        "eligible_source_episode_count": 3, "eligible_donor_count": 2,
        "source_episode_weights": [
            {"episode_id": f"record=2|anchor={anchor}|neuron={neuron}", "record_id": "2", "anchor_index": anchor, "animal": "2", "weight_exact": "1/4"}
            for anchor in (0, 1)
        ] + [{"episode_id": f"record=3|anchor=0|neuron={neuron}", "record_id": "3", "anchor_index": 0, "animal": "3", "weight_exact": "1/2"}],
        "category_support": [{"s_C": 1, "episode_rows": 3, "exact_weight_mass": "1/1", "contributing_donor_animals": ["2", "3"], "distinct_donor_animal_count": 2}],
        "fits": fits, "source_ranges": {"psi_C": {"min": 0.25, "max": 0.75}, "psi_H": {"min": -0.5, "max": 1.0}, "psi_P": {"min": 0.5, "max": 0.5}, "psi_F": {"min": 0.0, "max": 2.75}},
        "target_ranges": {"psi_C": {"min": 0.5, "max": 0.75}, "psi_H": {"min": -0.25, "max": 0.25}, "psi_P": {"min": 0.5, "max": 0.5}, "psi_F": {"min": 1.0, "max": 2.0}},
    }
    snapshot = {
        "schema": "synthetic", "phase": "synthetic",
        "block_rows": blocks, "episode_rows": episodes, "source_fold_rows": [fold],
        "record_rows": [{"record_neuron_id": f"record=1|neuron={neuron}", "target_unit_id": "animal=1|AN=0|neuron=ASEL", "record_id": "1", "animal": "1", "AN": 0, "neuron": neuron, "expected_anchor_ids": ["0", "1"], "losses": {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}, "status": "scored"}],
        "unit_rows": [{"target_unit_id": "animal=1|AN=0|neuron=ASEL", "animal": "1", "AN": 0, "neuron": neuron, "expected_record_ids": ["1"], "requested": True, "losses": {"B0": 0.01, "B1": 0.02, "B2": 0.03, "B3": 0.04}, "status": "scored"}],
        "stratum_rows": [{"stratum_id": "AN=0|neuron=ASEL", "AN": 0, "neuron": neuron, "expected_units": 1}],
    }
    plan = {
        "schema": "synthetic_plan", "status": "SYNTHETIC",
        "records": [
            {"sample_id": "1", "animal": "1", "anesthesia": 0, "anchor_count": 2},
            {"sample_id": "2", "animal": "2", "anesthesia": 0, "anchor_count": 2},
            {"sample_id": "3", "animal": "3", "anesthesia": 0, "anchor_count": 1},
        ],
        "cohort": {"expected_record_repeats_by_animal_an": {"1|0": ["1"], "2|0": ["2"], "3|0": ["3"]}},
    }
    results_path = directory / "results.json"
    plan_path = directory / "source_plan.json"
    results_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    manifest = {"schema": "synthetic_input", "frozen_inputs": [
        {"role": "authoritative_frozen_result_snapshot", "path": str(results_path), "sha256": _sha(results_path)},
        {"role": "canonical_metadata_source_plan", "path": str(plan_path), "sha256": _sha(plan_path)},
    ]}
    manifest_path = directory / "input_plan.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest_path, "results": results_path, "plan": plan_path, "snapshot": snapshot}


def _producer_document(snapshot: dict, reference: dict) -> dict:
    episodes = []
    by_id = {row["episode_id"]: row for row in snapshot["episode_rows"]}
    for identifier, row in by_id.items():
        expected = reference["episodes"].get(identifier)
        episodes.append({
            **{key: row[key] for key in ("episode_id", "target_unit_id", "record_id", "animal", "AN", "neuron", "anchor_index", "block_refs", "target_weight_exact")},
            "target_status": expected["target_status"] if expected else "source_only_not_scored",
            "models": expected["models"] if expected else {model: {"status": "source_only_not_scored", "prediction": None, "loss": None, "weighted_leverage": None} for model in ref.MODEL_IDS},
            "snapshot_models": row["models"],
        })
    fold = reference["folds"]["animal=1|AN=0|neuron=ASEL"]
    fold_out = {
        "target_unit_id": fold["unit_id"], "target_animal": fold["animal"], "AN": fold["AN"], "neuron": fold["neuron"],
        "requested": fold["requested"], "status": fold["status"],
        "source_pool_record_ids": snapshot["source_fold_rows"][0]["source_pool_record_ids"],
        "heldout_record_ids_all_AN": snapshot["source_fold_rows"][0]["heldout_record_ids_all_AN"],
        "eligible_donor_animals": fold["donors"], "excluded_donors": fold["excluded_donors"],
        "eligible_source_episode_count": len(fold["source_episode_weights"]), "eligible_donor_count": len(fold["donors"]),
        "source_episode_weights": fold["source_episode_weights"], "category_support": fold["category_support"],
        "source_ranges": fold["source_ranges"], "target_ranges": fold["target_ranges"],
        "fits": {**fold["fits"], "BH": fold["diagnostics"]},
    }
    unit = reference["units"]["animal=1|AN=0|neuron=ASEL"]
    record = reference["records"]["record=1|neuron=ASEL"]
    return {
        "schema": "synthetic_result", "phase": "smoke", "provenance": {},
        "block_rows": snapshot["block_rows"], "episode_rows": episodes,
        "source_fold_rows": [fold_out],
        "record_rows": [{**record, "snapshot_losses": snapshot["record_rows"][0]["losses"]}],
        "unit_rows": [{**unit, "snapshot_losses": snapshot["unit_rows"][0]["losses"]}],
        "stratum_rows": [reference["strata"]["AN=0|neuron=ASEL"]],
    }


class ControlledTest(unittest.TestCase):
    def test_qr_fit_and_prediction_known(self):
        rows = [[1.0, 0.25, 0.5], [1.0, 0.5, 1.0], [1.0, 0.75, -0.5]]
        labels = [0.5 + 2 * row[1] - 1.5 * row[2] for row in rows]
        fit = ref.fit_bh(rows, labels, [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)], ["onehot_s_C=+1", "psi_C", "psi_H"])
        self.assertEqual(fit.status, "full_rank")
        for actual, expected in zip(fit.beta, (0.5, 2.0, -1.5)):
            self.assertTrue(abs(actual - expected) <= 1e-10)
        prediction, leverage, status = ref.predict_and_leverage(fit, [1.0, 0.5, 0.25])
        self.assertEqual(status, "supported")
        self.assertTrue(abs(prediction - 1.125) <= 1e-10)
        self.assertTrue(abs(leverage - 1.09375) <= 1e-10)

    def test_zero_norm_is_rank_deficient_without_prediction(self):
        rows = [[1.0, 0.0, 0.5], [1.0, 0.0, 1.0], [1.0, 0.0, -0.5]]
        labels = [0.5, 1.0, -0.5]
        fit = ref.fit_bh(rows, labels, [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)], ["onehot_s_C=+1", "psi_C", "psi_H"])
        self.assertEqual(fit.status, "source_zero_norm")
        self.assertIsNone(fit.beta)
        prediction, leverage, status = ref.predict_and_leverage(fit, [1.0, 0.0, 0.5])
        self.assertIsNone(prediction)
        self.assertIsNone(leverage)
        self.assertEqual(status, "source_zero_norm")

    def test_missing_target_block_is_safe_and_empty_stratum(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            paths = _fixture(directory)
            snapshot_doc = json.loads(paths["results"].read_text())
            for block in snapshot_doc["block_rows"]:
                if block["block_id"] == "record=1|anchor=0|neuron=ASEL|block=F":
                    block.update({"status": "missing_label", "U_tilde_exact": None, "s2_exact": None, "psi": None, "sign": None})
            snapshot = ref.Snapshot(snapshot_doc, json.loads(paths["plan"].read_text()))
            reference = ref.build_reference(snapshot, "smoke")
            self.assertEqual(reference["units"]["animal=1|AN=0|neuron=ASEL"]["status"], "unsupported_target_unit")
            stratum = reference["strata"]["AN=0|neuron=ASEL"]
            self.assertEqual(stratum["status"], "empty_common_domain")
            self.assertIsNone(stratum["primary_mean_contrast"])
            self.assertEqual(stratum["complete_estimable_units"], 0)
            self.assertEqual(stratum["undefined_units"], 1)
            self.assertEqual(stratum["coverage"], {"n": 0, "expected": 1})


class CliSyntheticTest(unittest.TestCase):
    def test_cli_match_then_tampered_bh_mismatch(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            paths = _fixture(directory)
            snapshot = ref.Snapshot(paths["snapshot"], json.loads(paths["plan"].read_text()))
            reference = ref.build_reference(snapshot, "smoke")
            self.assertEqual(reference["units"]["animal=1|AN=0|neuron=ASEL"]["status"], "scored")
            document = _producer_document(paths["snapshot"], reference)
            result_path = directory / "producer_result.json"
            result_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            args = ["--phase", "smoke", "--go", "--expected-input-sha", _sha(paths["manifest"]), "--input-plan", str(paths["manifest"]), "--result", str(result_path)]
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = cli.main(args)
            self.assertEqual(code, 0, output.getvalue())
            parsed = json.loads(output.getvalue())
            self.assertEqual(parsed["status"], "INDEPENDENT_REFERENCE_MATCH")
            document["unit_rows"][0]["losses"]["BH"] += 1.0
            tampered = directory / "tampered_result.json"
            tampered.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = cli.main(["--phase", "smoke", "--go", "--expected-input-sha", _sha(paths["manifest"]), "--input-plan", str(paths["manifest"]), "--result", str(tampered)])
            self.assertNotEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue())["status"], "INDEPENDENT_REFERENCE_MISMATCH")

    def test_lineage_disagreement_fails_even_when_producer_matches(self):
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            paths = _fixture(directory)
            snapshot_doc = json.loads(paths["results"].read_text())
            snapshot_doc["source_fold_rows"][0]["source_episode_weights"][0]["weight_exact"] = "1/5"
            results_path = directory / "mutated_results.json"
            results_path.write_text(json.dumps(snapshot_doc, indent=2) + "\n", encoding="utf-8")
            manifest = json.loads(paths["manifest"].read_text())
            for entry in manifest["frozen_inputs"]:
                if entry["role"] == "authoritative_frozen_result_snapshot":
                    entry["path"] = str(results_path)
                    entry["sha256"] = _sha(results_path)
            manifest_path = directory / "mutated_input_plan.json"
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            original = ref.Snapshot(paths["snapshot"], json.loads(paths["plan"].read_text()))
            original_reference = ref.build_reference(original, "smoke")
            document = _producer_document(paths["snapshot"], original_reference)
            result_path = directory / "producer_result.json"
            result_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as output:
                code = cli.main(["--phase", "smoke", "--go", "--expected-input-sha", _sha(manifest_path), "--input-plan", str(manifest_path), "--result", str(result_path)])
            self.assertNotEqual(code, 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["status"], "LINEAGE_MISMATCH")
            self.assertTrue(payload["lineage_findings"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

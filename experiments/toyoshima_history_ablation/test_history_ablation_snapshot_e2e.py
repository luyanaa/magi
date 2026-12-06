"""End-to-end regression for the history-ablation production pipeline.

The fixture is serialized synthetic JSON in a temporary directory. It flows
through the same loader, canonical metadata resolver, block-ref resolver, BH
fit, prediction, loss and aggregation code used by the production CLI.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

from experiments.toyoshima_history_ablation import history_core as core
from experiments.toyoshima_history_ablation import synthetic_fixture


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close(actual: float, expected: float, tol: float = 1e-10) -> bool:
    return abs(float(actual) - float(expected)) <= tol * max(1.0, abs(float(expected)))


class SyntheticPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.paths = synthetic_fixture.build_fixture(cls.temp.name)
        cls.output = Path(cls.temp.name) / "synthetic_results.json"
        cls.receipt = Path(cls.temp.name) / "synthetic_receipt.json"
        cls.payload = core.run_pipeline(cls.paths["manifest"], cls.output, cls.receipt, "synthetic")
        cls.result = cls.payload["result"]
        cls.units = {row["target_unit_id"]: row for row in cls.result["unit_rows"]}
        cls.folds = {row["target_unit_id"]: row for row in cls.result["source_fold_rows"]}
        cls.records = {row["record_neuron_id"]: row for row in cls.result["record_rows"]}
        cls.strata = {row["stratum_id"]: row for row in cls.result["stratum_rows"]}
        cls.episodes = {row["episode_id"]: row for row in cls.result["episode_rows"]}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_known_bh_fit_predictions_and_nested_mse(self) -> None:
        fold = self.folds["animal=1|AN=0|neuron=ASEL"]
        bh = fold["fits"]["BH"]
        self.assertEqual(bh["status"], "full_rank")
        self.assertEqual(bh["column_names"], ["onehot_s_C=+1", "psi_C", "psi_H"])
        for actual, expected in zip(bh["beta"], (0.5, 2.0, -1.5)):
            self.assertTrue(_close(actual, expected), (actual, expected))
        expected_predictions = {
            "record=1|anchor=0|neuron=ASEL": 1.125,
            "record=1|anchor=1|neuron=ASEL": 0.25,
            "record=2|anchor=0|neuron=ASEL": 2.375,
        }
        expected_losses = {
            "record=1|anchor=0|neuron=ASEL": 0.015625,
            "record=1|anchor=1|neuron=ASEL": 0.5625,
            "record=2|anchor=0|neuron=ASEL": 0.140625,
        }
        for episode_id, prediction in expected_predictions.items():
            model = self.episodes[episode_id]["models"]["BH"]
            self.assertTrue(_close(model["prediction"], prediction), (episode_id, model["prediction"]))
            self.assertTrue(_close(model["loss"], expected_losses[episode_id]), (episode_id, model["loss"]))
        unit = self.units["animal=1|AN=0|neuron=ASEL"]
        self.assertEqual(unit["status"], "scored")
        self.assertTrue(_close(unit["losses"]["BH"], 0.21484375))
        for model, value in (("B0", 0.01), ("B1", 0.02), ("B2", 0.03), ("B3", 0.04)):
            self.assertTrue(_close(unit["losses"][model], value))
        expected_contrasts = {
            "H_noP": 0.19484375,
            "H_withP": 0.01,
            "P_noH": 0.01,
            "P_withH": -0.17484375,
            "DiD_H": -0.18484375,
            "BH_minus_B0": 0.20484375,
        }
        for key, value in expected_contrasts.items():
            self.assertTrue(_close(unit["contrasts"][key], value), (key, unit["contrasts"][key]))
        self.assertTrue(_close(self.records["record=1|neuron=ASEL"]["losses"]["BH"], 0.2890625))
        self.assertTrue(_close(self.records["record=2|neuron=ASEL"]["losses"]["BH"], 0.140625))

    def test_exact_weights_and_whole_animal_holdout(self) -> None:
        fold = self.folds["animal=1|AN=0|neuron=ASEL"]
        weights = {
            entry["episode_id"]: Fraction(entry["weight_exact"])
            for entry in fold["source_episode_weights"]
        }
        self.assertEqual(len(weights), 5)
        self.assertEqual(weights["record=3|anchor=0|neuron=ASEL"], Fraction(1, 8))
        self.assertEqual(weights["record=3|anchor=1|neuron=ASEL"], Fraction(1, 8))
        self.assertEqual(weights["record=4|anchor=0|neuron=ASEL"], Fraction(1, 4))
        self.assertEqual(weights["record=5|anchor=0|neuron=ASEL"], Fraction(1, 4))
        self.assertEqual(weights["record=5|anchor=1|neuron=ASEL"], Fraction(1, 4))
        self.assertEqual(sum(weights.values(), Fraction(0)), 1)
        self.assertEqual(set(fold["heldout_record_ids_all_AN"]), {"1", "2", "6"})
        self.assertEqual(fold["excluded_donors"][0]["animal"], "5")
        target_weights = {
            episode_id: Fraction(self.episodes[episode_id]["target_weight_exact"])
            for episode_id in ("record=1|anchor=0|neuron=ASEL", "record=1|anchor=1|neuron=ASEL", "record=2|anchor=0|neuron=ASEL")
        }
        self.assertEqual(target_weights, {
            "record=1|anchor=0|neuron=ASEL": Fraction(1, 4),
            "record=1|anchor=1|neuron=ASEL": Fraction(1, 4),
            "record=2|anchor=0|neuron=ASEL": Fraction(1, 2),
        })
        stratum = self.strata["AN=0|neuron=ASEL"]
        self.assertEqual(stratum["coverage"], {"n": 1, "expected": 1})
        self.assertTrue(_close(stratum["primary_mean_contrast"]["H_noP"], 0.19484375))

    def test_multi_unit_stratum_population_variance(self) -> None:
        plan = {"records": [{"sample_id": "1", "anchor_count": 3}, {"sample_id": "2", "anchor_count": 1}]}
        losses = {model: 0.0 for model in ("B0", "B1", "B2", "BH", "B3")}
        contrasts = {key: 0.0 for key in ("H_noP", "H_withP", "P_noH", "P_withH", "DiD_H", "BH_minus_B0")}
        units = [
            {"target_unit_id": "u1", "AN": 0, "neuron": "ASEL", "expected_record_ids": ["1"], "status": "scored", "losses": losses, "contrasts": contrasts},
            {"target_unit_id": "u2", "AN": 0, "neuron": "ASEL", "expected_record_ids": ["2"], "status": "scored", "losses": losses, "contrasts": contrasts},
        ]
        features = {
            "record=1|anchor=0|neuron=ASEL": {"psi_F": 0.0, "target_weight_exact": "1/4", "psi_F_exact_constant_pair": [0, "0/1"]},
            "record=1|anchor=1|neuron=ASEL": {"psi_F": 0.5, "target_weight_exact": "1/4", "psi_F_exact_constant_pair": [1, "1/4"]},
            "record=1|anchor=2|neuron=ASEL": {"psi_F": 1.0, "target_weight_exact": "1/2", "psi_F_exact_constant_pair": [1, "1/1"]},
            "record=2|anchor=0|neuron=ASEL": {"psi_F": -0.5, "target_weight_exact": "1/1", "psi_F_exact_constant_pair": [-1, "1/4"]},
        }
        summary = core.summarize_stratum({"stratum_id": "AN=0|neuron=ASEL", "AN": 0, "neuron": "ASEL", "expected_units": 2}, units, features, plan)
        self.assertTrue(_close(summary["primary_mean_contrast"]["H_noP"], 0.0))
        self.assertEqual(summary["coverage"], {"n": 2, "expected": 2})
        self.assertTrue(_close(summary["psi_F_range"]["min"], -0.5))
        self.assertTrue(_close(summary["psi_F_range"]["max"], 1.0))
        self.assertTrue(_close(summary["psi_F_target_weighted_population_variance"], 0.40234375))
        self.assertFalse(summary["exact_constant_psi_F"])
        same_features = {
            "record=1|anchor=0|neuron=ASEL": {"psi_F": 0.25, "target_weight_exact": "1/4", "psi_F_exact_constant_pair": [1, "1/16"]},
            "record=1|anchor=1|neuron=ASEL": {"psi_F": 0.25, "target_weight_exact": "1/4", "psi_F_exact_constant_pair": [1, "1/16"]},
            "record=1|anchor=2|neuron=ASEL": {"psi_F": 0.25, "target_weight_exact": "1/2", "psi_F_exact_constant_pair": [1, "1/16"]},
            "record=2|anchor=0|neuron=ASEL": {"psi_F": 0.25, "target_weight_exact": "1/1", "psi_F_exact_constant_pair": [1, "1/16"]},
        }
        same = core.summarize_stratum({"stratum_id": "AN=0|neuron=ASEL", "AN": 0, "neuron": "ASEL", "expected_units": 2}, units, same_features, plan)
        self.assertTrue(same["exact_constant_psi_F"])
        self.assertTrue(_close(same["psi_F_target_weighted_population_variance"], 0.0))

    def test_create_only_consumer_rejects_overwrite(self) -> None:
        before_result = self.output.read_bytes()
        before_receipt = self.receipt.read_bytes()
        with self.assertRaises(core.PipelineError):
            core.run_pipeline(self.paths["manifest"], self.output, Path(self.temp.name) / "again_receipt.json", "synthetic")
        self.assertEqual(self.output.read_bytes(), before_result)
        self.assertEqual(self.receipt.read_bytes(), before_receipt)

    def test_smoke_notrequested_and_no_donor_status_propagation(self) -> None:
        smoke_output = Path(self.temp.name) / "smoke_results.json"
        smoke_receipt = Path(self.temp.name) / "smoke_receipt.json"
        smoke = core.run_pipeline(self.paths["manifest"], smoke_output, smoke_receipt, "smoke")["result"]
        smoke_units = {row["target_unit_id"]: row for row in smoke["unit_rows"]}
        smoke_records = {row["record_neuron_id"]: row for row in smoke["record_rows"]}
        smoke_episodes = {row["episode_id"]: row for row in smoke["episode_rows"]}
        self.assertEqual(smoke_units["animal=1|AN=0|neuron=ASEL"]["status"], "scored")
        for unit_id, neuron, record_id in (
            ("animal=4|AN=0|neuron=ASER", "ASER", "9"),
            ("animal=6|AN=0|neuron=BAGL", "BAGL", "10"),
            ("animal=8|AN=0|neuron=BAGR", "BAGR", "12"),
        ):
            self.assertEqual(smoke_units[unit_id]["status"], "not_requested_smoke")
            self.assertEqual(smoke_records[f"record={record_id}|neuron={neuron}"]["status"], "not_requested_smoke")
            self.assertEqual(smoke_episodes[f"record={record_id}|anchor=0|neuron={neuron}"]["target_status"], "not_requested_smoke")
        donor_dir = Path(self.temp.name) / "no_donor"
        donor_paths = synthetic_fixture.build_fixture(donor_dir)
        snapshot = json.loads(donor_paths["results"].read_text(encoding="utf-8"))
        for fold in snapshot["source_fold_rows"]:
            if fold["target_unit_id"] == "animal=4|AN=0|neuron=ASER":
                fold["eligible_donor_animals"] = []
                fold["eligible_donor_count"] = 0
                fold["eligible_source_episode_count"] = 0
                fold["source_episode_weights"] = []
        donor_results = donor_dir / "results_no_donor.json"
        donor_results.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest = json.loads(donor_paths["manifest"].read_text(encoding="utf-8"))
        for entry in manifest["frozen_inputs"]:
            if entry["role"] == "authoritative_frozen_result_snapshot":
                entry["path"] = str(donor_results)
                entry["sha256"] = _sha(donor_results)
        donor_manifest = donor_dir / "input_manifest_no_donor.json"
        donor_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        donor = core.run_pipeline(donor_manifest, donor_dir / "out.json", donor_dir / "receipt.json", "synthetic")["result"]
        donor_units = {row["target_unit_id"]: row for row in donor["unit_rows"]}
        donor_folds = {row["target_unit_id"]: row for row in donor["source_fold_rows"]}
        donor_episodes = {row["episode_id"]: row for row in donor["episode_rows"]}
        self.assertEqual(donor_folds["animal=4|AN=0|neuron=ASER"]["status"], "unsupported_no_eligible_donor")
        self.assertEqual(donor_units["animal=4|AN=0|neuron=ASER"]["status"], "undefined_source_fit")
        self.assertEqual(donor_episodes["record=9|anchor=0|neuron=ASER"]["target_status"], "undefined_source_fit")

    def test_unseen_category_rankdef_and_empty_domains(self) -> None:
        self.assertEqual(self.units["animal=4|AN=0|neuron=ASER"]["status"], "undefined_source_sign_category")
        self.assertEqual(self.units["animal=6|AN=0|neuron=BAGL"]["status"], "undefined_source_fit")
        self.assertEqual(self.folds["animal=6|AN=0|neuron=BAGL"]["fits"]["BH"]["status"], "rank_deficient")
        self.assertIsNone(self.folds["animal=6|AN=0|neuron=BAGL"]["fits"]["BH"]["beta"])
        self.assertEqual(self.units["animal=8|AN=0|neuron=BAGR"]["status"], "unsupported_target_unit")
        for neuron in ("ASER", "BAGL", "BAGR"):
            stratum = self.strata[f"AN=0|neuron={neuron}"]
            self.assertEqual(stratum["status"], "empty_common_domain")
            self.assertEqual(stratum["complete_estimable_units"], 0)
            self.assertEqual(stratum["coverage"], {"n": 0, "expected": 1})
            self.assertIsNone(stratum["primary_mean_contrast"])
            self.assertIsNone(stratum["contrast_sign_counts"])
            self.assertIsNone(stratum["psi_F_target_weighted_population_variance"])

    def test_target_psi_f_is_not_a_predictor(self) -> None:
        shifted_dir = Path(self.temp.name) / "shifted"
        shifted_paths = synthetic_fixture.build_fixture(shifted_dir)
        snapshot = json.loads(shifted_paths["results"].read_text(encoding="utf-8"))
        for block in snapshot["block_rows"]:
            if block["neuron"] == "ASEL" and block["block"] == "F" and block["record_id"] in ("1", "2") and block["status"] == "supported":
                block["psi"] = float(block["psi"]) + 0.5
        shifted_results = shifted_dir / "results_shifted.json"
        shifted_results.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest = json.loads(shifted_paths["manifest"].read_text(encoding="utf-8"))
        for entry in manifest["frozen_inputs"]:
            if entry["role"] == "authoritative_frozen_result_snapshot":
                entry["path"] = str(shifted_results)
                entry["sha256"] = _sha(shifted_results)
        shifted_manifest = shifted_dir / "input_manifest_shifted.json"
        shifted_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        shifted_output = shifted_dir / "shifted_results.json"
        shifted_receipt = shifted_dir / "shifted_receipt.json"
        shifted = core.run_pipeline(shifted_manifest, shifted_output, shifted_receipt, "synthetic")["result"]
        shifted_episodes = {row["episode_id"]: row for row in shifted["episode_rows"]}
        for episode_id in ("record=1|anchor=0|neuron=ASEL", "record=1|anchor=1|neuron=ASEL", "record=2|anchor=0|neuron=ASEL"):
            base = self.episodes[episode_id]["models"]["BH"]
            changed = shifted_episodes[episode_id]["models"]["BH"]
            self.assertTrue(_close(base["prediction"], changed["prediction"]))
            self.assertFalse(_close(base["loss"], changed["loss"]))



if __name__ == "__main__":
    unittest.main(verbosity=2)

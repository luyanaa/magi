from __future__ import annotations

import json
import math
import numpy as np
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.toyoshima_shape_generalization_round.transport import synthetic, transport


class TransportContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = synthetic.synthetic_dataset(seed=13, windows=10)
        cls.groups = transport._unit_groups(cls.dataset)
        cls.support = transport._validate_cohort(cls.dataset, synthetic=True)

    def test_source_pool_excludes_physical_animal_not_record_id(self) -> None:
        unit = self.groups["15|0"]
        source_an, pool, overlap = transport._source_pool(
            self.dataset, unit["anesthesia"], unit["animal"])
        self.assertEqual(source_an, "1")
        self.assertTrue(overlap)
        self.assertNotIn("15", pool)
        self.assertTrue(all(record_id != "15" for record_id in unit["records"]))
        self.assertTrue(all(
            self.dataset["tables"]["anesthesia"][record_id] == "1"
            for record_id in transport.baseline.old_data.pool_records(
                self.dataset["tables"], source_an, list(pool))
        ))

    def test_source_policy_failure_preserves_every_target_row_slot(self) -> None:
        unit = "15|0"
        unit_info = self.groups[unit]
        source_an, pool, _overlap = transport._source_pool(
            self.dataset, unit_info["anesthesia"], unit_info["animal"])
        context = {
            "source_anesthesia": source_an,
            "pool_animals": list(pool),
            "policy": {"status": "source_policy_unavailable", "selected": None,
                       "policy_identity": "typed-failure-fixture"},
            "eta_shape": None,
        }
        rows = transport._target_unit_prediction(
            self.dataset, unit, unit_info, context)
        expected_indices = transport._target_rows_by_unit(self.dataset)[unit]
        self.assertEqual([row["row_index"] for row in rows], expected_indices)
        self.assertTrue(all(row["forecast_status"] == "source_policy_unavailable" for row in rows))
        self.assertTrue(all(row["nll2_X0"] is None and row["nll2_X1"] is None for row in rows))
        self.assertTrue(all(row["unit"] == unit and row["source_anesthesia"] == source_an for row in rows))
        expected_mass = math.fsum(float(row["weight"]) for row in rows)
        actual_mass = math.fsum(
            float(self.dataset["target_row_weight"][str(self.dataset["rows"][index]["record_id"])])
            for index in expected_indices
        )
        self.assertAlmostEqual(expected_mass, actual_mass, places=15)
        result = transport._build_results(self.dataset, rows, {"row_count": len(rows)}, {}, [])
        self.assertEqual(result["status"], "support_unavailable")
        self.assertEqual(result["primary_delta_X1_minus_X0"]["value"], None)
        self.assertAlmostEqual(result["primary_delta_X1_minus_X0"]["weight_sum"], expected_mass, places=15)

    def _card_a_shape_fixture(self):
        anesthesia = "1"
        pool = ["15"]
        eta = 0.25
        features = np.asarray([
            [-1.0, 0.5], [-0.5, -0.5], [0.0, 1.0], [0.5, -1.0],
            [1.0, 0.0], [1.5, 0.5],
        ], dtype=np.float64)
        errors = np.asarray([
            [0.2, -0.3], [-0.4, 0.1], [0.1, 0.5],
            [0.3, 0.2], [-0.2, -0.1], [0.4, -0.5],
        ], dtype=np.float64)
        weights = np.asarray([0.1, 0.15, 0.2, 0.2, 0.15, 0.2], dtype=np.float64)
        rms = transport.shape_model.zero_centered_rms(errors, weights)
        source_records = transport.baseline.old_data.pool_records(
            self.dataset["tables"], anesthesia, pool)
        stack = {
            "X1": features,
            "e": errors,
            "w": weights,
            "rms": rms,
            "identity": "synthetic-card-a-source-stack",
            "animals": {
                "15": {
                    "source_records": source_records,
                    "policy_identity": "synthetic-card-a-source-policy",
                },
            },
        }
        feature_scaler = transport.shape_model.WeightedStandardizer.fit(features, weights)
        model = transport.shape_model.ShapeMixture(
            pi=np.asarray([0.4, 0.6], dtype=np.float64),
            mu_x=np.asarray([[-0.5, 0.1], [0.5, -0.1]], dtype=np.float64),
            cov_xx=np.asarray([
                [[1.0, 0.1], [0.1, 1.0]],
                [[0.8, 0.0], [0.0, 1.2]],
            ], dtype=np.float64),
            cov_ee=np.asarray([
                [[1.0, 0.1], [0.1, 1.0]],
                [[1.2, 0.0], [0.0, 0.8]],
            ], dtype=np.float64),
            feature=feature_scaler,
            output_scale=rms,
            eta=eta,
            seed=0,
            diagnostics={"fixture": "card_a_fit_schema"},
        )
        identity, identity_payload = transport.shape_run._shape_fit_identity(
            self.dataset, anesthesia, pool, "X1", eta, stack)
        record = {
            "fit_identity": identity,
            "identity_payload": identity_payload,
            "origin": "fit_new_eta0",
            "failure": None,
            "parameters": model.to_json_dict(),
        }
        matched_fits = {
            "units": {
                "15|0": {
                    "models": {"X1_matched_eta0": record},
                },
            },
        }
        return anesthesia, pool, eta, stack, record, matched_fits

    def test_card_a_shape_record_without_status_is_rehydrated_and_scored(self) -> None:
        anesthesia, pool, eta, stack, _record, matched_fits = self._card_a_shape_fixture()
        with tempfile.TemporaryDirectory(prefix="transport_card_a_reuse_") as temp_dir:
            memo = transport.ShapeFitMemo(
                self.dataset, mode="real_run", cache_root=Path(temp_dir),
                old_selection={"shape_fits": []}, matched_fits=matched_fits)
            fit, access = memo.get(
                anesthesia, pool, "X1", eta, stack, purpose="reduced_final")
        self.assertIsNotNone(fit)
        self.assertEqual(access["status"], "ok")
        self.assertEqual(access["origin"], "matched_eta_X1_matched_eta0")
        self.assertEqual(memo.reused_a_fit_count, 1)
        scores = fit.nll(stack["X1"], stack["e"])
        self.assertTrue(np.isfinite(scores).all())
        self.assertEqual(memo.fresh_fits_this_process, 0)

    def test_card_a_shape_invalid_metadata_fails_closed_without_refit(self) -> None:
        anesthesia, pool, eta, stack, record, _matched_fits = self._card_a_shape_fixture()
        invalid_records = (
            {**record, "parameters": None},
            {**record, "failure": {"status": "fixture_fit_failure"}},
            {**record, "parameters": {"schema": "invalid"}},
        )
        for invalid_record in invalid_records:
            with self.subTest(invalid_record=invalid_record):
                matched_fits = {
                    "units": {
                        "15|0": {
                            "models": {"X1_matched_eta0": invalid_record},
                        },
                    },
                }
                with tempfile.TemporaryDirectory(prefix="transport_card_a_invalid_") as temp_dir:
                    memo = transport.ShapeFitMemo(
                        self.dataset, mode="real_run", cache_root=Path(temp_dir),
                        old_selection={"shape_fits": []}, matched_fits=matched_fits)
                    fit, access = memo.get(
                        anesthesia, pool, "X1", eta, stack,
                        purpose="reduced_final")
                self.assertIsNone(fit)
                self.assertEqual(access["status"], "matched_eta_shape_fit_unavailable")
                self.assertEqual(memo.fresh_fits_this_process, 0)

    def test_pinned_old_selection_uses_frozen_lineage_path_and_checks_identity(self) -> None:
        protocol = transport.matched.read_json(transport.PROTOCOL_PATH)
        lineage = protocol["lineage_and_frozen_contract"]
        selection_path = transport.REPO_ROOT / lineage["prior_shape_selection"]
        expected = transport.matched.read_json(selection_path)
        loaded = transport._read_pinned_old_selection(
            {"input_identity": expected["input_identity"]})
        self.assertEqual(loaded, expected)

        with self.assertRaises(transport.TransportError) as mismatch:
            transport._read_pinned_old_selection(
                {"input_identity": "different-frozen-input-identity"})
        self.assertEqual(mismatch.exception.status, "old_selection_input_mismatch")

        changed_protocol = dict(protocol)
        changed_lineage = dict(lineage)
        changed_lineage["prior_shape_selection_sha256"] = "0" * 64
        changed_protocol["lineage_and_frozen_contract"] = changed_lineage
        with tempfile.TemporaryDirectory(prefix="transport_pin_test_") as temp_dir:
            protocol_path = Path(temp_dir) / "protocol.json"
            protocol_path.write_text(json.dumps(changed_protocol), encoding="utf-8")
            with patch.object(transport, "PROTOCOL_PATH", protocol_path):
                with self.assertRaises(transport.TransportError) as mismatch:
                    transport._read_pinned_old_selection(
                        {"input_identity": expected["input_identity"]})
        self.assertEqual(mismatch.exception.status, "old_selection_pin_mismatch")

    def test_subset_mean_and_original_mass_contribution_are_distinct(self) -> None:
        rows = [
            {"row_index": 0, "unit": "a|1", "animal": "a", "target_anesthesia": "1", "source_anesthesia": "0", "weight": 0.2, "forecast_status": "forecasted", "nll2_X0": 1.0, "nll2_X1": 2.0, "Y": [0.0, 0.0], "mP_source": [0.0, 0.0]},
            {"row_index": 1, "unit": "a|1", "animal": "a", "target_anesthesia": "1", "source_anesthesia": "0", "weight": 0.3, "forecast_status": "forecasted", "nll2_X0": 3.0, "nll2_X1": 5.0, "Y": [0.0, 0.0], "mP_source": [0.0, 0.0]},
            {"row_index": 2, "unit": "b|0", "animal": "b", "target_anesthesia": "0", "source_anesthesia": "1", "weight": 0.5, "forecast_status": "forecasted", "nll2_X0": 4.0, "nll2_X1": 3.0, "Y": [0.0, 0.0], "mP_source": [0.0, 0.0]},
        ]
        result = transport._build_results(self.dataset, rows, {"row_count": 3}, {}, [])
        direction = result["directions_source_to_target"]["0->1"]
        delta = direction["delta_X1_minus_X0"]
        self.assertAlmostEqual(direction["registered_original_weight_mass"], 0.5, places=15)
        self.assertAlmostEqual(delta["original_weight_contribution"], 0.8, places=15)
        self.assertAlmostEqual(delta["within_subset_original_weighted_mean"], 1.6, places=15)
        self.assertAlmostEqual(result["primary_delta_X1_minus_X0"]["value"], 0.3, places=15)


if __name__ == "__main__":
    unittest.main()

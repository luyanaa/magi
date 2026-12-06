import importlib.util
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
PRODUCER_PATH = ROOT / "experiments/toyoshima_conditional_history/revision_2/run_experiment.py"
MODULE_NAME = "brain_moe_pinn.experiments.toyoshima_conditional_history.revision_2.run_experiment"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, PRODUCER_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load revision_2 producer")
producer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(producer)


class IndependentEmptySourceAudit(unittest.TestCase):
    def test_known_past_record_is_undefined_not_missing_or_fallback(self):
        unit = {
            "unit_id": "5:AN0:ASEL",
            "animal": "5",
            "anesthesia": 0,
            "neuron": "ASEL",
            "expected_record_ids": ["201"],
        }
        cached_fold = {
            "status": "no_source_donors",
            "fold_id": unit["unit_id"],
            "heldout_record_ids_across_AN": [],
            "candidate_source_animals": [],
            "eligible_source_animals": [],
            "excluded_source_animals": [],
            "n_source_records": 0,
            "n_eligible_source_animals": 0,
            "source_joint_cells": [],
            "source_contributions": [],
        }
        fold_row, conditionals = producer.source_fold_output(unit, cached_fold, True)
        self.assertEqual(fold_row["status"], "no_source")
        self.assertEqual(conditionals["source_status"], "no_source")

        triple = {
            "triple_id": "201:ASEL",
            "record_id": "201",
            "animal": "5",
            "anesthesia": 0,
            "neuron": "ASEL",
            "status": "supported",
            "reasons": [],
            "states": {"S0": 1, "S1": 0, "S2": -1},
        }
        record = producer.make_record_row(triple, True, conditionals)
        query = record["query"]
        self.assertEqual(query["pair_mass"]["exact"], "0")
        self.assertEqual(query["history_status"], "undefined_source_prior")
        self.assertEqual(query["current_status"], "undefined_source_prior")
        self.assertEqual(query["tv_status"], "undefined_source_prior")
        self.assertIsNone(query["history_probabilities"])
        self.assertIsNone(query["current_probabilities"])
        self.assertIsNone(query["tv"])

        self.assertEqual(set(record["forecasts"]), {"history", "current", "future_prior"})
        for forecast in record["forecasts"].values():
            self.assertEqual(forecast["status"], "undefined_source_prior")
            self.assertEqual(forecast["score_status"], "forecast_undefined")
            self.assertIsNone(forecast["probabilities"])
            self.assertIsNone(forecast["brier"])

        unit_summary = producer.summarize_unit(
            unit, {(triple["record_id"], triple["neuron"]): record}, True
        )
        self.assertEqual(unit_summary["status"], "supported")
        self.assertEqual(unit_summary["primary"]["status"], "undefined_source_prior")
        self.assertEqual(unit_summary["primary"]["missing_target_pair_repeat_count"], 0)
        self.assertEqual(unit_summary["primary"]["missing_target_s2_repeat_count"], 0)
        for model in ("history", "current", "future_prior"):
            self.assertEqual(unit_summary[model]["status"], "undefined_source_prior")
            self.assertIsNone(unit_summary[model]["score_mean"])


if __name__ == "__main__":
    unittest.main()

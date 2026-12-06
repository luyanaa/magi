"""Focused safety tests for the matched-eta real-output boundary."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.toyoshima_shape_generalization_round.matched_eta import matched_eta as producer


class RealPathBoundaryTests(unittest.TestCase):
    def _patched_roots(self, temporary: str):
        repo = Path(temporary) / "repo"
        new_root = repo / "experiments" / "toyoshima_shape_generalization_round"
        card_dir = new_root / "matched_eta"
        return patch.multiple(
            producer, REPO_ROOT=repo, NEW_ROOT=new_root, CARD_DIR=card_dir,
        ), repo, new_root, card_dir

    def test_old_experiment_root_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root_patch, repo, _new_root, card_dir = self._patched_roots(temporary)
            with root_patch:
                output = repo / "experiments" / "toyoshima_residual_cards" / "must-not-be-created"
                with self.assertRaises(producer.ProducerError) as raised:
                    producer._validate_real_paths(output, card_dir / "unused-test-cache")
                self.assertEqual(raised.exception.status, "read_only_old_root")
                self.assertFalse(output.exists())

    def test_external_real_output_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root_patch, _repo, _new_root, card_dir = self._patched_roots(temporary)
            with root_patch:
                output = Path(temporary) / "outside" / "must-not-be-created"
                with self.assertRaises(producer.ProducerError) as raised:
                    producer._validate_real_paths(output, card_dir / "unused-test-cache")
                self.assertEqual(raised.exception.status, "real_write_path_outside_new_root")
                self.assertFalse(output.exists())

    def test_existing_final_output_is_refused_before_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root_patch, _repo, _new_root, card_dir = self._patched_roots(temporary)
            output = card_dir / "real_run"
            output.mkdir(parents=True)
            with root_patch:
                with self.assertRaises(producer.ProducerError) as raised:
                    producer._validate_real_paths(output, card_dir / "cache")
                self.assertEqual(raised.exception.status, "real_output_exists")

    def test_output_and_cache_must_not_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root_patch, _repo, _new_root, card_dir = self._patched_roots(temporary)
            card_dir.mkdir(parents=True)
            output = card_dir / "nested-output"
            with root_patch:
                with self.assertRaises(producer.ProducerError) as raised:
                    producer._validate_real_paths(output, card_dir)
                self.assertEqual(raised.exception.status, "real_output_cache_overlap")
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

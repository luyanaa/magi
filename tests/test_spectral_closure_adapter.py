"""Manifest-to-occurrence contract for the closure audit CLI."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools" / "audit_tderica_closure.py"
spec = importlib.util.spec_from_file_location("audit_tderica_closure", CLI)
cli = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cli
spec.loader.exec_module(cli)


def test_manifest_projection_uses_shared_named_channels_and_masks(tmp_path):
    root = tmp_path
    (root / "calcium").mkdir()
    (root / "calcium_ids").mkdir()
    (root / "calcium_mask").mkdir()
    frames = 50
    rng = np.random.default_rng(31)
    train_a = rng.normal(size=frames).astype(np.float32)
    train_b = rng.normal(size=frames).astype(np.float32)
    test_a = rng.normal(size=frames).astype(np.float32)
    test_b = rng.normal(size=frames).astype(np.float32)
    train_calcium = np.stack((
        np.full(frames, 1e6, dtype=np.float32), train_b, train_a))
    test_calcium = np.stack((
        np.full(frames, 1e6, dtype=np.float32), test_a, test_b))
    train_mask = np.ones_like(train_calcium, dtype=bool)
    train_mask[0] = False
    test_mask = np.ones_like(test_calcium, dtype=bool)
    test_mask[0] = False
    test_mask[2] = False
    np.save(root / "calcium" / "train.npy", train_calcium)
    np.save(root / "calcium" / "test.npy", test_calcium)
    np.save(root / "calcium_mask" / "train.npy", train_mask)
    np.save(root / "calcium_mask" / "test.npy", test_mask)
    (root / "calcium_ids" / "train.txt").write_text("UNKNOWN\nB\nA\n")
    (root / "calcium_ids" / "test.txt").write_text("UNKNOWN\nA\nB\n")

    columns = [
        "sample_id", "subject", "origin", "source_dataset", "rate_hz",
        "dt_s", "calcium_frame_count", "calcium_file",
        "calcium_ids_file", "calcium_mask_file",
    ]
    rows = [
        {
            "sample_id": sample_id,
            "subject": f"worm-{sample_id}",
            "origin": "independent-study",
            "source_dataset": "test",
            "rate_hz": "4",
            "dt_s": "0.25",
            "calcium_frame_count": str(frames),
            "calcium_file": f"calcium/{sample_id}.npy",
            "calcium_ids_file": f"calcium_ids/{sample_id}.txt",
            "calcium_mask_file": f"calcium_mask/{sample_id}.npy",
        }
        for sample_id in ("train", "test")
    ]
    with (root / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    coeff = np.zeros((1, 2, 2), dtype=np.float64)
    coeff[0, 0, :] = 1.0
    train_row = cli._manifest_row(root, "train")
    test_row = cli._manifest_row(root, "test")
    train_signal, train_channel_mask, train_metadata = (
        cli._load_ladder_recording(root, train_row, ["A", "B"], coeff))
    test_signal, test_channel_mask, test_metadata = (
        cli._load_ladder_recording(root, test_row, ["A", "B"], coeff))
    train, test, common_names, rank = cli._project_ladder_pair(
        train_signal,
        train_channel_mask,
        test_signal,
        test_channel_mask,
        ["A", "B"],
        coeff,
        cli._fixed_component_projector(coeff),
    )

    assert np.allclose(train[:, 0], train_a[:-1], atol=1e-6)
    assert np.allclose(test[:, 0], test_a[:-1], atol=1e-6)
    assert train_metadata["dt_s"] == pytest.approx(0.25)
    assert train_metadata["observed_channels"] == 2
    assert test_metadata["observed_channels"] == 1
    assert common_names == ["A"]
    assert rank == 1

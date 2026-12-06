"""Contract tests for the Batch 3 data manifest and split helpers (no scoring)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROUND_DIR = Path(__file__).resolve().parents[1] / "experiments" / "decoder_realization_round"
sys.path.insert(0, str(ROUND_DIR))

import batch3_data as b3
import d2_orthogonal_coupled_residual as d2


def test_frozen_source_check_detects_content_change_even_at_same_size(tmp_path, monkeypatch):
    monkeypatch.setattr(b3, "DRIVE_ROOT", tmp_path)
    source = tmp_path / "calcium.npy"
    source.write_bytes(b"locked")
    files = [b3._source_file(source, "calcium", include_hashes=True)]
    row = {
        "record_key": "hf_activity::example", "sample_id": "example", "cohort": "test",
        "tier": "external", "cluster_id": "hf_activity::example",
        "source_group": "hf_activity::file", "source_accession": "c_elegans_hf", "source_origin": "test",
        "standard": False, "compact": True, "observed_180": False, "source_files": files,
    }
    manifest = {"schema": b3.SCHEMA, "records": [row]}
    manifest["manifest_sha256"] = b3.canonical_sha256(manifest)
    assert b3.verify_manifest(manifest)["files_hash_checked"] == 1
    source.write_bytes(b"edited")
    with pytest.raises(b3.ManifestIdentityError, match="sha256 mismatch"):
        b3.verify_manifest(manifest)


def test_unsupported_track_combinations_fail_loudly():
    rec = {"record_key": "synthetic::record", "standard": False, "compact": True,
           "H_step": 20, "standard_n_units": 0, "compact_n_units": 50,
           "y_standard": None, "edges_standard": None,
           "edges_compact": np.arange(51) * 20, "y_compact": np.zeros((1020, 2)),
           "cycle_frames_standard": None, "cycle_frames_compact": 20}
    with pytest.raises(b3.ManifestSupportError):
        b3.fold_record(rec, "standard", 0)
    with pytest.raises(ValueError):
        b3.fold_record(rec, "not-a-track", 0)
    with pytest.raises(ValueError):
        b3.fold_record(rec, "compact", 3)


def test_fold_specs_match_d2_and_split_units():
    rng = np.random.default_rng(7)
    standard_edges = np.arange(21, dtype=np.int64) * 240
    compact_edges = np.arange(51, dtype=np.int64) * 20
    rec = {
        "record_key": "synthetic::record", "sample_id": "record", "cohort": "synthetic",
        "tier": "development", "cluster_id": "synthetic::cluster", "source_group": "synthetic",
        "rate_hz": 4.0, "H_step": 20,
        "standard": True, "compact": True, "observed_180": True,
        "standard_n_units": 20, "compact_n_units": 50,
        "y_standard": rng.normal(size=(21 * 240, 4)),
        "y_compact": rng.normal(size=(51 * 20, 4)),
        "edges_standard": standard_edges, "edges_compact": compact_edges,
        "cycle_frames_standard": 240, "cycle_frames_compact": 240,
        "support": {
            "standard": {"folds": {str(f): {"supported": True} for f in b3.FOLDS}},
            "compact": {"folds": {str(f): {"supported": True} for f in b3.FOLDS}},
        },
    }
    expected = {
        "standard": {
            0: ([0, 6], [6, 8], [8, 10]),
            1: ([0, 8], [8, 10], [10, 12]),
            2: ([0, 10], [10, 12], [12, 20]),
        },
        "compact": {
            0: ([1, 12], [12, 22], [22, 30]),
            1: ([1, 20], [20, 30], [30, 38]),
            2: ([1, 28], [28, 38], [38, 46]),
        },
    }
    for track, folds in expected.items():
        edges = rec[f"edges_{track}"]
        for fold, (fit, cal, test) in folds.items():
            view, spec = b3.fold_record(rec, track, fold)
            final = spec["final"]
            assert final["fit_cycles"] == list(fit)
            assert final["calibration_cycles"] == list(cal)
            assert final["test_cycles"] == list(test)
            assert view["H_step"] == 20
            assert view["cycle_frames"] == 240
            prepared = d2._prepare_record(view, spec)
            assert prepared["fit_start"] == int(edges[fit[0]])
            assert prepared["fit_end"] == int(edges[fit[1]])
            assert prepared["cal_start"] == int(edges[cal[0]])
            assert prepared["cal_end"] == int(edges[cal[1]])
            assert prepared["test_start"] == int(edges[test[0]])
            assert prepared["test_end"] == int(edges[test[1]])

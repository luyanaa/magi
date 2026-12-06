#!/usr/bin/env python3
"""Metadata and finite-mask probe for the existing Toyoshima signal arrays.

Run from the repository root with the documented thread limits. This reads
only the primary-cohort processed .npy files via read-only mmap, checks headers,
labels, manifest linkage, and finite-value counts, and writes only to stdout.
"""
import sys
sys.dont_write_bytecode = True

import csv
import json
from pathlib import Path

import numpy as np

COHORT = (
    "1", "2", "4", "5", "6", "7", "9", "10", "11", "12",
    "13", "14", "15", "17", "18", "19", "20", "22", "23", "24",
)
CHUNK_FRAMES = 256


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    profile_path = repo / "configs/data/c_elegans_salt.json"
    profile = json.loads(profile_path.read_text())
    root = Path(profile["root"])
    if not root.is_absolute():
        root = profile_path.parent / root
    root = root.resolve()

    with (root / "manifest.csv").open(newline="") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}

    for sample_id in COHORT:
        row = rows[sample_id]
        array = np.load(
            root / "calcium" / f"{sample_id}.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        labels = [
            line.strip()
            for line in (root / "calcium_ids" / f"{sample_id}.txt")
            .read_text()
            .splitlines()
            if line.strip()
        ]
        nonfinite = 0
        for start in range(0, array.shape[1], CHUNK_FRAMES):
            nonfinite += int(
                (~np.isfinite(array[:, start:start + CHUNK_FRAMES])).sum()
            )
        result = {
            "sample_id": sample_id,
            "animal": row["animal"],
            "anesthesia": int(row["anesthesia"]),
            "fps": float(row["fps"]),
            "stimulus_first_frame": float(row["stimulus_first_frame"]),
            "stimulus_period_frames": float(row["stimulus_period_frames"]),
            "frames_manifest": int(row["frames"]),
            "array_shape": list(array.shape),
            "array_dtype": str(array.dtype),
            "label_count": len(labels),
            "unique_label_count": len(set(labels)),
            "labels_match_channel_axis": len(labels) == array.shape[0],
            "nonfinite_cells": nonfinite,
            "explicit_mask_file_present": (
                root / "calcium_mask" / f"{sample_id}.npy"
            ).is_file(),
        }
        print(json.dumps(result, separators=(",", ":")), flush=True)
        del array

    print(json.dumps({
        "calcium_mask_dir_present": (root / "calcium_mask").is_dir(),
        "graphs_dir_present": (root / "graphs").is_dir(),
        "stimulus_trials_dir_present": (root / "stimulus_trials").is_dir(),
    }, separators=(",", ":")))


if __name__ == "__main__":
    main()

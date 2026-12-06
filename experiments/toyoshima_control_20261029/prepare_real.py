"""Freeze supplied REAL Toyoshima ratio traces without fitting or ACF selection.

Reads only explicit supplied CSV/name/timing roots. Preserves source row order,
nonfinite measurements and literal unique canonical labels. No model fitting,
normalization, synthetic trajectories or original pipeline execution occurs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import stat
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SOURCE = ROOT.parent / "cleandata_smoothened2"
REFERENCE = ROOT.parent / "gKDR-GMM"
LIMIT = 32 * 1024 * 1024


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked(path: Path) -> dict:
    info = path.stat(follow_symlinks=False)
    blocks = getattr(info, "st_blocks", None)
    flags = int(getattr(info, "st_flags", 0))
    if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
        raise ValueError(f"unaccepted file type/size: {path.name}")
    if flags & 0x40000000 or (info.st_size and (blocks is None or blocks == 0)):
        raise ValueError(f"payload residency unconfirmed: {path.name}")
    return {"path": str(path.relative_to(ROOT.parent)), "bytes": int(info.st_size),
            "allocated_blocks": blocks, "raw_flags": flags, "sha256": digest(path)}


def labels(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if any(len(row) > 1 for row in rows):
        raise ValueError(f"expected one label per CSV row: {path.name}")
    return [row[0].strip() if row else "" for row in rows]


def timings(path: Path) -> list[dict]:
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)
    try:
        rows = list(workbook[workbook.sheetnames[0]].iter_rows(values_only=True))
    finally:
        workbook.close()
    header = next(i for i, row in enumerate(rows)
                  if any(str(value or "").strip().lower().startswith("#sample") for value in row))
    out = []
    for row in rows[header + 1:]:
        if row[0] is None:
            continue
        out.append({"sample_id": str(int(row[0])), "animal": str(int(row[1])),
                    "anesthesia": int(row[3]), "fps": float(row[4]),
                    "first_frame": float(row[5]), "half_period_frames": float(row[6]),
                    "cycles_table": float(row[7]), "sheet_duration_s": float(row[8])})
    if sorted(int(row["sample_id"]) for row in out) != list(range(1, 25)):
        raise ValueError("expected the supplied 24-record timing cohort")
    for row in out:
        if not np.isfinite([row["fps"], row["first_frame"], row["half_period_frames"]]).all():
            raise ValueError("nonfinite timing information")
        if row["fps"] <= 0 or row["first_frame"] < 0 or row["half_period_frames"] <= 0:
            raise ValueError("invalid timing information")
    return out


def main() -> None:
    target = BASE / "dataset"
    if target.exists():
        raise FileExistsError("immutable dataset snapshot already exists")
    timing_path = SOURCE / "stimulation_timing.xlsx"
    pool_path = REFERENCE / "metadata" / "conneurons.csv"
    timing_source, pool_source = checked(timing_path), checked(pool_path)
    pool = set(labels(pool_path)) - {""}
    records = timings(timing_path)
    target.mkdir(parents=True)
    entries = []
    for record in sorted(records, key=lambda row: int(row["sample_id"])):
        sample = record["sample_id"]
        ratio_path = SOURCE / f"{sample}_ratio.csv"
        name_path = SOURCE / f"{sample}_uniqNames.csv"
        ratio_source, name_source = checked(ratio_path), checked(name_path)
        names = labels(name_path)
        values = np.genfromtxt(ratio_path, delimiter=",", dtype=np.float64, missing_values="", ndmin=2)
        if values.ndim != 2 or values.shape[1] != len(names):
            raise ValueError(f"source names/columns do not align: sample{sample}")
        if values.shape[0] > 20000 or values.shape[1] > 1000:
            raise ValueError("source dimensions exceed the bounded real-data audit")
        counts = Counter(names)
        selected = np.asarray([i for i, name in enumerate(names)
                               if name in pool and counts[name] == 1], dtype=np.int64)
        selected_names = [names[i] for i in selected]
        selected_values = values[:, selected]
        mask = np.isfinite(selected_values)
        frames = int(values.shape[0])
        snapshot = target / f"record_{sample}.npz"
        np.savez_compressed(snapshot, calcium=selected_values, valid=mask,
                            names=np.asarray(selected_names, dtype="U32"), source_column_indices=selected)
        elapsed = frames / record["fps"]
        post_frames = max(0.0, frames - record["first_frame"])
        finite_values = values[np.isfinite(values)]
        entries.append({
            **record, "dt_s": 1.0 / record["fps"], "frames": frames,
            "raw_channels": int(values.shape[1]), "canonical_unique_channels": int(selected.size),
            "unknown_or_noncanonical_channels": sum(name not in pool for name in names),
            "duplicate_canonical_columns_excluded": sum(name in pool and counts[name] > 1 for name in names),
            "raw_nonfinite_cells": int(np.size(values) - finite_values.size),
            "selected_nonfinite_cells": int(mask.size - mask.sum()),
            "finite_source_min": float(finite_values.min()) if finite_values.size else None,
            "finite_source_max": float(finite_values.max()) if finite_values.size else None,
            "actual_row_clock_duration_s": elapsed,
            "row_vs_sheet_duration_difference_s": elapsed - record["sheet_duration_s"],
            "first_change_s": record["first_frame"] / record["fps"],
            "half_period_s": record["half_period_frames"] / record["fps"],
            "complete_post_onset_cycles": int(np.floor(post_frames / (2.0 * record["half_period_frames"]))),
            "source_ratio": ratio_source, "source_names": name_source,
            "snapshot": str(snapshot.relative_to(BASE)), "snapshot_sha256": digest(snapshot),
        })
    manifest = {
        "schema": "toyoshima_real_control_dataset_v1",
        "source_kind": "REAL supplied YC2.60 ratio time series, not simulations",
        "publication_doi": "10.1371/journal.pcbi.1011848",
        "timing_source": timing_source, "canonical_pool_source": pool_source,
        "selection": "Literal unique canonical names only; no numeric-ID inference, ACF QC, response-based selection, imputation or fitted preprocessing",
        "calcium_units": "Supplied scaled YFP/CFP ratio; not voltage or calibrated neural activity",
        "clock_assumption": "Retain source row order and infer regular sample clock from the supplied per-recording fps; no independent per-frame timestamp vector is used",
        "stimulus_status": "Supplied protocol timing, not measured nose-tip concentration; 25/50mM levels are publication nominal conditions",
        "preprocessing_limit": "Source is cleandata_smoothened2; upstream smoothing causality and support require separate provenance review",
        "source_snapshot_sha256": digest(Path(__file__)),
        "versions": {"numpy": np.__version__, "openpyxl": openpyxl.__version__},
        "records": entries,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "manifest": "dataset/manifest.json", "real_records_read": len(entries),
        "animals": len({row["animal"] for row in entries}),
        "real_source_frames_read": sum(row["frames"] for row in entries),
        "raw_channel_occurrences": sum(row["raw_channels"] for row in entries),
        "selected_channel_occurrences": sum(row["canonical_unique_channels"] for row in entries),
        "selected_nonfinite_cells": sum(row["selected_nonfinite_cells"] for row in entries),
        "frame_count_range": [min(row["frames"] for row in entries), max(row["frames"] for row in entries)],
        "complete_stimulus_cycle_range": [min(row["complete_post_onset_cycles"] for row in entries), max(row["complete_post_onset_cycles"] for row in entries)],
        "duration_mismatch_records": [row["sample_id"] for row in entries if abs(row["row_vs_sheet_duration_difference_s"]) > row["dt_s"]],
        "new_random_draws_or_model_fits": False,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

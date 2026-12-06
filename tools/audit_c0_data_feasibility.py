#!/usr/bin/env python3
"""Audit Toyoshima C0 fold, channel, trial, and preprocessing feasibility."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import posixpath
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from toyoshima_transfer import InsufficientSplitError, split_raw_time

DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_salt"
DEFAULT_OUTPUT = ROOT / "results" / "closure" / "c0" / "c0_data_feasibility.json"
WIDTHS = (30, 60, 120, 300)
HORIZONS = (8, 21, 30, 41)
N_COMPONENTS = 14
SEED = 42
N_SAMPLES_SELECT = 10
MIN_SHARED_CHANNELS = 32
MIN_TARGET_COVERAGE = 0.50
MAX_GRAM_CONDITION = 1e8
MAX_NORMAL_EQUATION_RESIDUAL = 1e-8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _numeric_key(value: str) -> tuple[int, str]:
    return (int(value), value) if value.isdigit() else (2**63 - 1, value)


def _protocol_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    def clock(field: str) -> str:
        value = row.get(field, "")
        return f"{float(value):.3f}" if value else "unknown"

    return (
        row.get("condition", "").strip(),
        row.get("anesthesia", "unknown").strip() or "unknown",
        clock("stimulus_first_s"),
        clock("stimulus_period_s"),
    )


def _read_trials(path: Path, frame_count: int) -> dict[str, Any]:
    intervals = json.loads(path.read_text(encoding="utf-8"))
    parsed = [(int(lo), int(hi)) for lo, hi in intervals]
    valid = all(0 <= lo < hi <= frame_count for lo, hi in parsed)
    ordered = parsed == sorted(parsed)
    nonoverlap = all(left[1] <= right[0] for left, right in zip(parsed, parsed[1:]))
    contiguous = bool(parsed) and all(
        left[1] == right[0] for left, right in zip(parsed, parsed[1:])
    )
    return {
        "intervals": parsed,
        "count": len(parsed),
        "all_valid": valid,
        "ordered": ordered,
        "nonoverlapping": nonoverlap,
        "contiguous": contiguous,
        "first": list(parsed[0]) if parsed else None,
        "last": list(parsed[-1]) if parsed else None,
        "min_interval_frames": min((hi - lo for lo, hi in parsed), default=0),
        "max_interval_frames": max((hi - lo for lo, hi in parsed), default=0),
    }


def _split_bounds(frame_count: int, intervals: list[tuple[int, int]],
                  train_fraction: float, calibration_fraction: float) -> dict[str, Any]:
    # split_raw_time selects only trial edges; the placeholder arrays supply shapes,
    # so no calcium or stimulus outcome values influence the split.
    split = split_raw_time(
        np.zeros((1, frame_count), dtype=np.float32),
        np.zeros(frame_count, dtype=np.float32),
        intervals,
        train_fraction=train_fraction,
        calibration_fraction=calibration_fraction,
    )
    fit_end = int(split.calibration_boundary_frame)
    test_start = int(split.boundary_frame)
    return {
        "fit": [0, fit_end],
        "calibration": [fit_end, test_start],
        "test": [test_start, frame_count],
        "requested_test_boundary_fraction": train_fraction,
        "calibration_fraction_of_pretest_prefix": calibration_fraction,
        "boundary_rule": "nearest valid stimulus-trial edge; deterministic tie to earlier frame",
    }


def _window_counts(bounds: list[int], width: int,
                   horizons: Iterable[int],
                   intervals: list[tuple[int, int]]) -> dict[str, Any]:
    start, stop = bounds
    n_frames = max(0, stop - start)
    result: dict[str, Any] = {
        "frames": n_frames,
        "windows_ending_inside_segment": max(0, n_frames - width + 1),
        "windows_fully_inside_one_trial": sum(
            max(0, min(hi, stop) - max(lo, start) - width + 1)
            for lo, hi in intervals
            if min(hi, stop) > max(lo, start)
        ),
    }
    if bounds[0] == 0:
        result["test_origins_by_horizon"] = {}
    for horizon in horizons:
        result.setdefault("test_origins_by_horizon", {})[str(horizon)] = max(
            0, n_frames - width - int(horizon) + 1
        )
        result.setdefault("within_trial_test_origins_by_horizon", {})[
            str(horizon)
        ] = sum(
            max(0, min(hi, stop) - max(lo, start) - width - int(horizon) + 1)
            for lo, hi in intervals
            if min(hi, stop) > max(lo, start)
        )
    return result


def _greedy_clean_subset(records: list[dict[str, Any]],
                         n_samples_select: int) -> tuple[list[dict[str, Any]], set[str]]:
    """Mirror TDE-RICA select_subset using training-prefix channel availability."""
    if not records:
        return [], set()
    selected: list[dict[str, Any]] = []
    remaining = list(records)
    universe = set().union(*(set(record["fit_valid_channels"]) for record in records))
    common = set(universe)
    for _ in range(min(n_samples_select, len(records))):
        scores = [
            len(common & set(record["fit_valid_channels"]))
            for record in remaining
        ]
        best_index = max(range(len(scores)), key=lambda index: scores[index])
        chosen = remaining.pop(best_index)
        selected.append(chosen)
        common.intersection_update(set(chosen["fit_valid_channels"]))
    return selected, common


def _npy_record(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    return array, {
        "path": str(path),
        "sha256": _sha256(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "fortran_order": bool(array.flags.f_contiguous and not array.flags.c_contiguous),
    }


def _numeric_comparison(actual: str, expected: float,
                        tolerance: float) -> dict[str, Any]:
    try:
        actual_value = float(actual)
    except (TypeError, ValueError):
        actual_value = float("nan")
    difference = abs(actual_value - float(expected))
    return {
        "manifest_value": actual,
        "workbook_value": float(expected),
        "absolute_difference": difference if np.isfinite(difference) else None,
        "tolerance": tolerance,
        "matches": bool(np.isfinite(difference) and difference <= tolerance),
    }


def _read_xlsx_rows(path: Path) -> list[list[Any]]:
    main_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package_rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    with zipfile.ZipFile(path) as workbook:
        names = set(workbook.namelist())
        workbook_root = ET.fromstring(workbook.read("xl/workbook.xml"))
        sheet = workbook_root.find(f".//{main_ns}sheet")
        if sheet is None:
            raise ValueError(f"{path}: workbook has no worksheets")
        relationships = ET.fromstring(
            workbook.read("xl/_rels/workbook.xml.rels")
        )
        targets = {
            relationship.attrib["Id"]: relationship.attrib["Target"]
            for relationship in relationships.findall(
                f"{package_rel_ns}Relationship"
            )
        }
        relationship_id = sheet.attrib.get(f"{rel_ns}id")
        target = targets.get(relationship_id or "")
        if target is None:
            raise ValueError(f"{path}: first worksheet relationship is missing")
        if target.startswith("/"):
            sheet_path = target.lstrip("/")
        elif target.startswith("xl/"):
            sheet_path = target
        else:
            sheet_path = posixpath.normpath(posixpath.join("xl", target))

        shared_strings = []
        if "xl/sharedStrings.xml" in names:
            shared_root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            shared_strings = [
                "".join(node.text or "" for node in item.iter(f"{main_ns}t"))
                for item in shared_root.findall(f"{main_ns}si")
            ]
        worksheet = ET.fromstring(workbook.read(sheet_path))
        table = []
        for row in worksheet.findall(f".//{main_ns}row"):
            cells = {}
            for cell in row.findall(f"{main_ns}c"):
                column = 0
                for character in cell.attrib.get("r", ""):
                    if not character.isalpha():
                        break
                    column = column * 26 + ord(character.upper()) - ord("A") + 1
                if column == 0:
                    continue
                cell_type = cell.attrib.get("t")
                value_node = cell.find(f"{main_ns}v")
                if cell_type == "inlineStr":
                    value = "".join(
                        node.text or "" for node in cell.iter(f"{main_ns}t")
                    )
                elif cell_type == "s" and value_node is not None:
                    value = shared_strings[int(value_node.text)]
                elif value_node is None:
                    value = None
                else:
                    value = value_node.text
                cells[column - 1] = value
            values = [None] * (max(cells, default=-1) + 1)
            for column, value in cells.items():
                values[column] = value
            table.append(values)
    return table


def _timing_source_audit(
    path: Path, rows: list[dict[str, str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if not path.is_file():
        return {}, {
            "status": "missing",
            "path": str(path),
            "sha256": None,
            "workbook_sample_count": 0,
            "manifest_samples_matched": 0,
            "mismatches": [],
        }

    table = _read_xlsx_rows(path)
    header_idx = next(
        (
            index for index, row in enumerate(table)
            if any(
                cell.startswith("#sample") or cell == "sample"
                for cell in (
                    str(value).strip().lower() if value is not None else ""
                    for value in row
                )
            )
        ),
        None,
    )
    if header_idx is None:
        raise ValueError(f"{path}: no '#sample' header row found")
    header = [
        str(value).strip().lower() if value is not None else ""
        for value in table[header_idx]
    ]

    def find(*prefixes: str) -> int:
        for index, cell in enumerate(header):
            if any(cell.startswith(prefix) for prefix in prefixes):
                return index
        raise ValueError(f"{path}: missing timing column {prefixes[0]!r}")

    indices = {
        "sample": find("#sample", "sample"),
        "animal": find("#animal", "animal"),
        "name": find("name"),
        "anesthesia": find("anesth"),
        "fps": find("frames/sec", "frame/sec", "fps"),
        "first": find("frame number of first", "first stimuli", "first stimulus"),
        "period": find("every n frames", "every"),
        "cycles": find("number of stimulation cycles", "cycles"),
        "duration": find("total duration", "duration"),
    }
    timings = {}
    for row in table[header_idx + 1:]:
        if len(row) <= indices["sample"] or row[indices["sample"]] in (None, ""):
            continue
        sample = int(float(row[indices["sample"]]))
        if sample in timings:
            raise ValueError(f"{path}: duplicate timing row for sample {sample}")
        timing = SimpleNamespace(
            animal=int(float(row[indices["animal"]])),
            name=str(row[indices["name"]]).strip(),
            anesthesia=int(float(row[indices["anesthesia"]])),
            fps=float(row[indices["fps"]]),
            first_stimulus_frame=float(row[indices["first"]]),
            switch_period_frames=float(row[indices["period"]]),
            cycles=float(row[indices["cycles"]]),
            total_duration_s=float(row[indices["duration"]]),
        )
        timing.dt_s = 1.0 / timing.fps
        timing.first_stimulus_s = timing.first_stimulus_frame / timing.fps
        timing.switch_period_s = timing.switch_period_frames / timing.fps
        timings[sample] = timing
    if not timings:
        raise ValueError(f"{path}: no timing rows parsed")
    by_sample: dict[str, dict[str, Any]] = {}
    mismatches = []
    for row in rows:
        sample_id = row["sample_id"]
        timing = timings.get(int(sample_id)) if sample_id.isdigit() else None
        if timing is None:
            audit = {"status": "sample_missing_from_workbook"}
        else:
            checks = {
                "animal": str(row.get("animal", "")).strip() == str(timing.animal),
                "subject": str(row.get("subject", "")).strip() == str(timing.animal),
                "sample_name": str(row.get("sample_name", "")).strip() == timing.name,
                "anesthesia": str(row.get("anesthesia", "")).strip() == str(timing.anesthesia),
                "rate_hz": _numeric_comparison(row.get("rate_hz", ""), timing.fps, 1e-12),
                "dt_s": _numeric_comparison(row.get("dt_s", ""), timing.dt_s, 1e-12),
                "fps_column": _numeric_comparison(row.get("fps", ""), timing.fps, 5.1e-7),
                "stimulus_first_frame": _numeric_comparison(
                    row.get("stimulus_first_frame", ""),
                    timing.first_stimulus_frame, 5.1e-4),
                "stimulus_first_s": _numeric_comparison(
                    row.get("stimulus_first_s", ""),
                    timing.first_stimulus_s, 5.1e-4),
                "stimulus_period_frames": _numeric_comparison(
                    row.get("stimulus_period_frames", ""),
                    timing.switch_period_frames, 5.1e-4),
                "stimulus_period_s": _numeric_comparison(
                    row.get("stimulus_period_s", ""),
                    timing.switch_period_s, 5.1e-4),
                "stimulus_cycles": _numeric_comparison(
                    row.get("stimulus_cycles", ""), timing.cycles, 5.1e-4),
                "duration_s": _numeric_comparison(
                    row.get("duration_s", ""), timing.total_duration_s, 5.1e-4),
            }
            checks["animal"] = {
                "manifest_value": row.get("animal", ""),
                "workbook_value": timing.animal,
                "matches": checks["animal"],
            }
            checks["subject"] = {
                "manifest_value": row.get("subject", ""),
                "workbook_value": timing.animal,
                "matches": checks["subject"],
            }
            checks["sample_name"] = {
                "manifest_value": row.get("sample_name", ""),
                "workbook_value": timing.name,
                "matches": checks["sample_name"],
            }
            checks["anesthesia"] = {
                "manifest_value": row.get("anesthesia", ""),
                "workbook_value": timing.anesthesia,
                "matches": checks["anesthesia"],
            }
            matches = all(check["matches"] for check in checks.values())
            audit = {
                "status": "matched" if matches else "mismatch",
                "checks": checks,
            }
        by_sample[sample_id] = audit
        if audit["status"] != "matched":
            mismatches.append(sample_id)

    matched_count = len(rows) - len(mismatches)
    return by_sample, {
        "status": "all_manifest_samples_match" if not mismatches else "mismatch",
        "path": str(path),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "workbook_sample_count": len(timings),
        "manifest_sample_count": len(rows),
        "manifest_samples_matched": matched_count,
        "mismatched_sample_ids": mismatches,
        "workbook_only_sample_ids": sorted(
            set(timings) - {int(row["sample_id"]) for row in rows if row["sample_id"].isdigit()}
        ),
    }


def _source_file_record(path: Path) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "path": str(path),
        "present": exists,
        "bytes": path.stat().st_size if exists else None,
        "sha256": _sha256(path) if exists else None,
    }


def _lag_autocorrelation(matrix: np.ndarray, lag: int) -> np.ndarray:
    """Match the reference ingestion autocorrelation QC."""
    if matrix.shape[1] <= lag + 1:
        return np.full(matrix.shape[0], np.nan)
    a, b = matrix[:, lag:], matrix[:, :-lag]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    numerator = (a * b).sum(axis=1)
    denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _source_ratio_audit(
    sample_id: str,
    raw_source: Path,
    calcium: np.ndarray,
    channel_names: list[str],
    canonical_mask: np.ndarray | None,
    known_names: set[str],
) -> dict[str, Any]:
    """Replay the ratio-to-ladder transform and compare exact outputs."""
    ratio_path = raw_source / f"{sample_id}_ratio.csv"
    names_path = raw_source / f"{sample_id}_uniqNames.csv"
    result: dict[str, Any] = {
        "ratio_csv": _source_file_record(ratio_path),
        "channel_names_csv": _source_file_record(names_path),
    }
    if not ratio_path.is_file() or not names_path.is_file():
        result["reingest"] = {
            "status": "missing_source_file",
            "ratio_csv_present": ratio_path.is_file(),
            "channel_names_csv_present": names_path.is_file(),
        }
        return result

    data = np.genfromtxt(
        ratio_path, delimiter=",", dtype=np.float64, missing_values="",
    )
    if data.ndim != 2:
        raise ValueError(f"{ratio_path} is not a 2-D (frames, channels) matrix")
    raw_ids = [
        value.strip()
        for value in names_path.read_text(encoding="utf-8").splitlines()
        if value.strip()
    ]
    if not raw_ids:
        result["reingest"] = {"status": "missing_channel_names"}
        return result
    matrix = np.ascontiguousarray(data.T, dtype=np.float32)
    input_mask = np.isfinite(matrix)
    clean = np.nan_to_num(matrix, nan=0.0)
    if len(raw_ids) != matrix.shape[0]:
        result["ratio_csv"]["shape_frames_channels"] = list(data.shape)
        result["reingest"] = {
            "status": "source_channel_name_count_mismatch",
            "source_ratio_channels": int(matrix.shape[0]),
            "source_channel_name_count": len(raw_ids),
        }
        return result

    known = np.array([token in known_names for token in raw_ids], dtype=bool)
    dropped_unknown = int((~known).sum())
    acf = _lag_autocorrelation(clean, 20)
    selected_flags = known & np.isfinite(acf) & (acf > 0.3)
    dropped_noisy = int((known & ~selected_flags).sum())
    if not selected_flags.any():
        raise ValueError(
            f"sample {sample_id!r}: source replay kept 0 of {len(raw_ids)} channels")
    selected_indices = np.flatnonzero(selected_flags)
    selected_ids = [raw_ids[index] for index in selected_indices]
    selected = clean[selected_indices]
    selected_mask = input_mask[selected_indices]
    dropped = {
        "dropped_unknown": dropped_unknown,
        "dropped_noisy": dropped_noisy,
    }
    shape_matches = selected.shape == calcium.shape
    names_match = selected_ids == channel_names
    values_match = bool(shape_matches and np.array_equal(selected, calcium))
    if shape_matches:
        difference = np.abs(selected - calcium)
        max_absolute_difference = float(difference.max(initial=0.0))
        unequal_value_count = int(np.count_nonzero(difference))
    else:
        max_absolute_difference = None
        unequal_value_count = None
    mask_presence_matches = bool(input_mask.all()) == (canonical_mask is None)
    mask_values_match = bool(input_mask.all()) if canonical_mask is None else bool(
        np.array_equal(selected_mask, np.asarray(canonical_mask, dtype=bool))
    )
    exact_match = (
        shape_matches and names_match and values_match
        and mask_presence_matches and mask_values_match
    )
    result["ratio_csv"].update({
        "shape_frames_channels": list(data.shape),
        "nonfinite_entry_count": int(data.size - np.count_nonzero(np.isfinite(data))),
    })
    result["channel_names_csv"]["count"] = len(raw_ids)
    result["reingest"] = {
        "status": "exact_ladder_match" if exact_match else "ladder_mismatch",
        "ingestion_flags": {
            "apply_names": False,
            "filter_known": True,
            "qc_autocorr": 0.3,
            "qc_lag": 20,
        },
        "raw_channel_count": len(raw_ids),
        "selected_channel_count": len(selected_ids),
        "dropped_unknown": dropped["dropped_unknown"],
        "dropped_noisy": dropped["dropped_noisy"],
        "shape_matches_ladder": shape_matches,
        "ordered_channel_ids_match_ladder": names_match,
        "calcium_values_match_ladder_exactly": values_match,
        "calcium_max_absolute_difference": max_absolute_difference,
        "calcium_unequal_entry_count": unequal_value_count,
        "mask_presence_matches_ladder": mask_presence_matches,
        "mask_values_match_ladder": mask_values_match,
    }
    return result


def _code_provenance() -> dict[str, Any]:
    paths = {
        "ingest_script": ROOT / "data" / "ingest_c_elegans.py",
        "sample_writer": ROOT / "data" / "readers.py",
        "trial_split": ROOT / "diagnostics" / "toyoshima_transfer.py",
        "tderica_tde": ROOT.parent / "TDE-RICA" / "tderica" / "_tde.py",
        "tderica_decompose": ROOT.parent / "TDE-RICA" / "tderica" / "_decompose.py",
        "tderica_rica": ROOT.parent / "TDE-RICA" / "tderica" / "_rica.py",
        "tderica_select_subset": ROOT.parent / "TDE-RICA" / "tderica" / "_select_subset.py",
        "tderica_project": ROOT.parent / "TDE-RICA" / "tderica" / "_project.py",
        "c0_audit_script": Path(__file__),
    }
    return {
        key: {"path": str(path), "exists": path.is_file(),
              "sha256": _sha256(path) if path.is_file() else None}
        for key, path in paths.items()
    }


def build_report(data_root: Path, output: Path, train_fraction: float,
                 calibration_fraction: float) -> dict[str, Any]:
    data_root = data_root.resolve()
    manifest_path = data_root / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Toyoshima manifest is missing: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Toyoshima manifest has no sample rows")
    rows.sort(key=lambda row: _numeric_key(row["sample_id"]))
    sample_ids = [row["sample_id"] for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("manifest sample_id values are not unique")

    source_root = data_root.parent.parent
    raw_source = source_root / "cleandata_smoothened2"
    timing_xlsx = raw_source / "stimulation_timing.xlsx"
    original_mat = source_root / "test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat"
    metadata_dir = source_root / "gKDR-GMM" / "metadata"
    known_name_files = [metadata_dir / "globalNames.csv", metadata_dir / "conneurons.csv"]
    known_names: set[str] = set()
    for path in known_name_files:
        if path.is_file():
            known_names.update(
                value.strip() for value in path.read_text(encoding="utf-8").splitlines()
                if value.strip()
            )
    timing_source_by_sample, timing_source_summary = _timing_source_audit(
        timing_xlsx, rows,
    )
    ratio_source_paths = sorted(
        raw_source.glob("*_ratio.csv") if raw_source.is_dir() else [],
        key=lambda path: _numeric_key(path.name.split("_")[0]),
    )
    channel_name_source_paths = sorted(
        raw_source.glob("*_uniqNames.csv") if raw_source.is_dir() else [],
        key=lambda path: _numeric_key(path.name.split("_")[0]),
    )
    ratio_source_ids = [
        path.name[:-len("_ratio.csv")] for path in ratio_source_paths
    ]
    channel_name_source_ids = [
        path.name[:-len("_uniqNames.csv")] for path in channel_name_source_paths
    ]

    records: list[dict[str, Any]] = []
    for row in rows:
        sample_id = row["sample_id"]
        required_paths = {
            "calcium": data_root / "calcium" / f"{sample_id}.npy",
            "channel_ids": data_root / "calcium_ids" / f"{sample_id}.txt",
            "stimulus": data_root / "stimulus" / f"{sample_id}.npy",
            "trials": data_root / "stimulus_trials" / f"{sample_id}.json",
        }
        absent = [key for key, path in required_paths.items() if not path.is_file()]
        if absent:
            records.append({
                "sample_id": sample_id,
                "subject": row.get("subject", ""),
                "condition": row.get("condition", ""),
                "anesthesia": row.get("anesthesia", ""),
                "animal": row.get("animal", ""),
                "sample_name": row.get("sample_name", ""),
                "rate_hz": row.get("rate_hz", ""),
                "protocol_key": list(_protocol_key(row)),
                "status": "missing_required_files",
                "missing": absent,
            })
            continue

        calcium, calcium_info = _npy_record(required_paths["calcium"])
        stimulus, stimulus_info = _npy_record(required_paths["stimulus"])
        if calcium.ndim != 2:
            raise ValueError(f"{sample_id}: calcium must have shape (channels, frames)")
        frame_count = int(calcium.shape[1])
        channel_names = [
            value.strip()
            for value in required_paths["channel_ids"].read_text(encoding="utf-8").splitlines()
            if value.strip()
        ]
        if len(channel_names) != int(calcium.shape[0]):
            raise ValueError(f"{sample_id}: channel ID count differs from calcium channel count")
        if len(channel_names) != len(set(channel_names)):
            raise ValueError(f"{sample_id}: duplicate channel names")

        mask_path = data_root / "calcium_mask" / f"{sample_id}.npy"
        mask_sha = _sha256(mask_path) if mask_path.is_file() else None
        canonical_mask = None
        if mask_path.is_file():
            canonical_mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
            if canonical_mask.shape != calcium.shape:
                raise ValueError(f"{sample_id}: calcium mask shape differs from calcium")
            observed = np.asarray(canonical_mask, dtype=bool) & np.isfinite(calcium)
        else:
            observed = np.isfinite(calcium)
        source_data = _source_ratio_audit(
            sample_id, raw_source, calcium, channel_names, canonical_mask,
            known_names,
        )
        source_data["stimulation_timing"] = timing_source_by_sample.get(
            sample_id, {"status": "sample_missing_from_workbook"},
        )
        finite_channels = np.all(observed, axis=1)
        fit_end = None
        calibration_start = None
        test_start = None
        trial_record = _read_trials(required_paths["trials"], frame_count)
        split_error = None
        split = None
        if trial_record["all_valid"] and trial_record["ordered"] and trial_record["nonoverlapping"]:
            try:
                split = _split_bounds(
                    frame_count, trial_record["intervals"],
                    train_fraction, calibration_fraction,
                )
            except (ValueError, InsufficientSplitError) as error:
                split_error = str(error)
        else:
            split_error = "stimulus trial intervals are invalid, unordered, or overlapping"
        if split is not None:
            fit_end = split["fit"][1]
            calibration_start = split["calibration"][0]
            test_start = split["test"][0]
            fit_valid = np.all(observed[:, :fit_end], axis=1)
            calibration_valid = np.all(observed[:, calibration_start:test_start], axis=1)
            test_valid = np.all(observed[:, test_start:], axis=1)
        else:
            fit_valid = np.zeros(len(channel_names), dtype=bool)
            calibration_valid = np.zeros(len(channel_names), dtype=bool)
            test_valid = np.zeros(len(channel_names), dtype=bool)

        rates = float(row["rate_hz"])
        dt_s = float(row["dt_s"])
        if abs(rates * dt_s - 1.0) > 1e-6:
            raise ValueError(f"{sample_id}: rate_hz and dt_s disagree")
        stimulus_info["all_values_finite"] = bool(np.isfinite(stimulus).all())
        manifest_first_frame = int(float(row.get("stimulus_first_frame", "0")))
        manifest_first_s = float(row.get("stimulus_first_s", "0"))
        frame_derived_first_s = manifest_first_frame / rates
        stimulus_alignment = {
            "manifest_first_frame": manifest_first_frame,
            "first_trial_start_frame": (
                trial_record["intervals"][0][0] if trial_record["intervals"] else None
            ),
            "first_trial_matches_manifest_frame": (
                bool(trial_record["intervals"])
                and trial_record["intervals"][0][0] == manifest_first_frame
            ),
            "manifest_first_s": manifest_first_s,
            "frame_derived_first_s": frame_derived_first_s,
            "within_one_frame": abs(frame_derived_first_s - manifest_first_s) <= dt_s,
        }
        if stimulus.shape not in ((frame_count,), (1, frame_count)):
            raise ValueError(f"{sample_id}: stimulus shape is not one value per frame")
        if row.get("frames") and int(float(row["frames"])) != frame_count:
            raise ValueError(f"{sample_id}: manifest frame count differs from calcium shape")

        widths = {}
        if split is not None:
            for width in WIDTHS:
                widths[str(width)] = {
                    "fit": _window_counts(split["fit"], width, (), trial_record["intervals"]),
                    "calibration": _window_counts(split["calibration"], width, (), trial_record["intervals"]),
                    "test": _window_counts(split["test"], width, HORIZONS, trial_record["intervals"]),
                    "physical_window_seconds": width * dt_s,
                }
        channel_file_sha = _sha256(required_paths["channel_ids"])
        record = {
            "sample_id": sample_id,
            "subject": row.get("subject", ""),
            "session": row.get("session", ""),
            "origin": row.get("origin", ""),
            "condition": row.get("condition", ""),
            "animal": row.get("animal", ""),
            "sample_name": row.get("sample_name", ""),
            "anesthesia": row.get("anesthesia", ""),
            "rate_hz": rates,
            "dt_s": dt_s,
            "frame_count": frame_count,
            "stimulus_first_frame": manifest_first_frame,
            "stimulus_first_s": manifest_first_s,
            "stimulus_period_frames": float(row["stimulus_period_frames"]),
            "stimulus_period_s": float(row["stimulus_period_s"]),
            "stimulus_cycles": float(row["stimulus_cycles"]),
            "duration_s": float(row["duration_s"]),
            "stimulus_time_alignment": stimulus_alignment,
            "protocol_key": list(_protocol_key(row)),
            "source_data": source_data,
            "calcium": calcium_info,
            "channel_ids": {
                "path": str(required_paths["channel_ids"]),
                "sha256": channel_file_sha,
                "count": len(channel_names),
                "ordered_names_sha256": hashlib.sha256(
                    "\0".join(channel_names).encode("utf-8")
                ).hexdigest(),
                "canonical_name_count": sum(name in known_names for name in channel_names),
                "unknown_name_count": sum(name not in known_names for name in channel_names),
                "ordered_names": channel_names,
            },
            "calcium_mask": {
                "path": str(mask_path),
                "present": mask_path.is_file(),
                "sha256": mask_sha,
                "all_values_finite_and_observed": bool(finite_channels.all()),
                "fit_valid_channel_count": int(fit_valid.sum()),
                "calibration_valid_channel_count": int(calibration_valid.sum()),
                "test_valid_channel_count": int(test_valid.sum()),
                "entry_count": int(observed.size),
                "invalid_or_unobserved_entry_count": int(observed.size - np.count_nonzero(observed)),
                "mask_semantics": "True means observed; supplied by ingest_c_elegans.py; absent mask means values are tested for finiteness",
            },
            "stimulus": stimulus_info,
            "stimulus_trials": {
                "path": str(required_paths["trials"]),
                "sha256": _sha256(required_paths["trials"]),
                **{key: value for key, value in trial_record.items() if key != "intervals"},
                "intervals": [list(interval) for interval in trial_record["intervals"]],
            },
            "split": split,
            "split_error": split_error,
            "window_support_by_width": widths,
            "fit_valid_channels": [
                name for name, valid in zip(channel_names, fit_valid) if valid
            ],
            "calibration_valid_channels": [
                name for name, valid in zip(channel_names, calibration_valid) if valid
            ],
            "test_valid_channels": [
                name for name, valid in zip(channel_names, test_valid) if valid
            ],
            "file_sha256": {
                "calcium": calcium_info["sha256"],
                "channel_ids": channel_file_sha,
                "stimulus": stimulus_info["sha256"],
                "stimulus_trials": _sha256(required_paths["trials"]),
                "calcium_mask": mask_sha,
            },
        }
        records.append(record)

    valid_records = [record for record in records if record.get("status") != "missing_required_files"]
    by_subject: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_subject.setdefault(record["subject"], []).append(record)
    subjects = sorted(by_subject, key=_numeric_key)
    repeated = {
        subject: [record["sample_id"] for record in sorted(
            group, key=lambda item: _numeric_key(item["sample_id"]))]
        for subject, group in by_subject.items() if len(group) > 1
    }

    folds: list[dict[str, Any]] = []
    for subject in subjects:
        subject_records = by_subject[subject]
        keys = sorted({tuple(record["protocol_key"]) for record in subject_records})
        for protocol_key in keys:
            target_manifest_records = [
                record for record in subject_records
                if tuple(record["protocol_key"]) == protocol_key
            ]
            target_records = [
                record for record in target_manifest_records
                if record.get("status") != "missing_required_files"
                and record.get("split") is not None
            ]
            candidate_manifest_sources = [
                record for record in records
                if record["subject"] != subject
                and tuple(record["protocol_key"]) == protocol_key
            ]
            candidate_sources = [
                record for record in valid_records
                if record["subject"] != subject
                and tuple(record["protocol_key"]) == protocol_key
                and record.get("split") is not None
            ]
            excluded_source_recordings = [
                {
                    "sample_id": record["sample_id"],
                    "reason": (
                        "missing_required_files"
                        if record.get("status") == "missing_required_files"
                        else "invalid_or_unavailable_trial_split"
                    ),
                }
                for record in candidate_manifest_sources
                if record.get("status") == "missing_required_files"
                or record.get("split") is None
            ]
            selected_sources, source_common = _greedy_clean_subset(
                candidate_sources, N_SAMPLES_SELECT
            )
            target_common = set.intersection(*[
                set(record["fit_valid_channels"]) for record in target_records
            ]) if target_records else set()
            matched = sorted(target_common & source_common)
            target_coverage = len(matched) / len(target_common) if target_common else 0.0
            source_coverage = len(matched) / len(source_common) if source_common else 0.0
            target_ids = [
                record["sample_id"] for record in target_manifest_records
            ]
            all_excluded_ids = sorted(
                (record["sample_id"] for record in subject_records),
                key=_numeric_key,
            )
            selected_ids = [record["sample_id"] for record in selected_sources]
            source_subjects = sorted(
                {record["subject"] for record in selected_sources}, key=_numeric_key
            )
            common_prefix_fit = min(
                (record["split"]["fit"][1] for record in selected_sources),
                default=0,
            )
            target_fit = min(
                (record["split"]["fit"][1] for record in target_records),
                default=0,
            )
            source_channel_indices = {
                record["sample_id"]: [
                    record["channel_ids"]["ordered_names"].index(name)
                    for name in matched
                ]
                for record in selected_sources
            }
            target_channel_indices = {
                record["sample_id"]: [
                    record["channel_ids"]["ordered_names"].index(name)
                    for name in matched
                ]
                for record in target_records
            }
            required_width = 120
            required_history = 41
            test_support = all(
                record.get("window_support_by_width", {})
                .get(str(required_width), {})
                .get("test", {})
                .get("test_origins_by_horizon", {})
                .get(str(required_history), 0) > 0
                for record in target_records
            )
            train_support = (
                target_fit >= required_width
                and common_prefix_fit >= required_width
                and all(record.get("split") is not None for record in target_records + selected_sources)
            )
            no_duplicate_selected_channels = len(matched) == len(set(matched))
            reasons = []
            if len(target_records) != len(target_manifest_records):
                reasons.append("target_repeat_missing_required_files_or_invalid_split")
            if not candidate_sources:
                reasons.append("no_same_protocol_non_target_source_records")
            if len(source_subjects) < 2:
                reasons.append("fewer_than_two_non_target_source_animals")
            if len(matched) < MIN_SHARED_CHANNELS:
                reasons.append("shared_channel_count_below_32")
            if target_coverage < MIN_TARGET_COVERAGE:
                reasons.append("target_channel_coverage_below_0.50")
            if not train_support:
                reasons.append("insufficient_width_120_fit_prefix_or_split")
            if not no_duplicate_selected_channels:
                reasons.append("duplicate_matched_channel_names")
            folds.append({
                "target_subject": subject,
                "protocol_key": list(protocol_key),
                "target_recording_ids": target_ids,
                "excluded_subjects": [subject],
                "excluded_recording_ids_all_protocols": all_excluded_ids,
                "individual_training_recording_ids": [
                    record["sample_id"] for record in target_records
                ],
                "excluded_target_recordings": [
                    {
                        "sample_id": record["sample_id"],
                        "reason": (
                            "missing_required_files"
                            if record.get("status") == "missing_required_files"
                            else "invalid_or_unavailable_trial_split"
                        ),
                    }
                    for record in target_manifest_records
                    if record.get("status") == "missing_required_files"
                    or record.get("split") is None
                ],
                "allowed_same_protocol_source_recording_ids": [
                    record["sample_id"] for record in candidate_sources
                ],
                "excluded_same_protocol_source_recordings": excluded_source_recordings,
                "selected_loao_training_recording_ids": selected_ids,
                "selected_loao_training_subjects": source_subjects,
                "loao_source_selection": "TDE-RICA greedy complete-channel coverage rule restricted to fit-prefix availability; up to 10 training recordings, deterministic numeric sample-ID tie order; target calcium amplitudes are not used in the LOAO basis objective; target channel names and fit-prefix validity flags are used only to freeze matched channels",
                "matched_ordered_channel_names": matched,
                "matched_channel_count": len(matched),
                "target_fit_channel_count": len(target_common),
                "loao_selected_source_channel_count": len(source_common),
                "target_channel_coverage_fraction": target_coverage,
                "loao_selected_source_channel_coverage_fraction": source_coverage,
                "target_channel_indices_by_recording": target_channel_indices,
                "loao_channel_indices_by_recording": source_channel_indices,
                "individual_common_fit_prefix_frames": target_fit,
                "loao_common_fit_prefix_frames": common_prefix_fit,
                "fit_window_counts_by_width": {
                    str(width): {
                        "individual_total": sum(
                            max(0, record["split"]["fit"][1] - width + 1)
                            for record in target_records if record.get("split") is not None
                        ),
                        "loao_total": sum(
                            max(0, record["split"]["fit"][1] - width + 1)
                            for record in selected_sources if record.get("split") is not None
                        ),
                    }
                    for width in WIDTHS
                },
                "c0_prediction_support_eligible_width_120_horizon_41": test_support,
                "prefit_basis_smoke_eligible": not reasons,
                "prefit_ineligibility_reasons": reasons,
                "basis_rank_status": "not_measured; no basis was fitted in C0.0",
                "gram_condition_status": "not_measured; no basis was fitted in C0.0",
                "postfit_required_gates": {
                    "rank": N_COMPONENTS,
                    "maximum_gram_condition_number": MAX_GRAM_CONDITION,
                    "maximum_normal_equation_relative_residual": MAX_NORMAL_EQUATION_RESIDUAL,
                },
            })

    primary_subject = subjects[0] if subjects else None
    primary_key = None
    if primary_subject is not None:
        primary_key = tuple(sorted(
            (tuple(record["protocol_key"]) for record in by_subject[primary_subject]),
        )[0])
    primary_candidates = [
        fold for fold in folds
        if tuple(fold["protocol_key"]) == primary_key
        and fold["prefit_basis_smoke_eligible"]
    ]
    primary_candidates.sort(key=lambda fold: _numeric_key(fold["target_subject"]))
    pilot_subjects = [fold["target_subject"] for fold in primary_candidates[:2]]
    pipeline_paths = _code_provenance()
    timing_present = timing_xlsx.is_file()
    expected_source_ids = set(sample_ids)
    ratio_source_id_set = set(ratio_source_ids)
    channel_name_source_id_set = set(channel_name_source_ids)
    source_reingest_exact_ids = [
        record["sample_id"] for record in records
        if record.get("source_data", {}).get("reingest", {}).get("status")
        == "exact_ladder_match"
    ]
    source_reingest_mismatch_ids = [
        record["sample_id"] for record in records
        if record.get("source_data", {}).get("reingest", {}).get("status")
        not in ("exact_ladder_match", "missing_source_file")
    ]
    source_preprocessing_identity = (
        "Every source ratio CSV reproduces its canonical calcium values, "
        "ordered channel IDs, and mask exactly after the documented ingestion "
        "steps; upstream cleaning/smoothing remains unidentified."
        if len(source_reingest_exact_ids) == len(rows)
        else
        f"{len(source_reingest_exact_ids)} of {len(rows)} source ratio CSVs "
        "reproduce canonical calcium exactly after the documented ingestion "
        "steps; upstream cleaning/smoothing remains unidentified."
    )
    original_mat_present = original_mat.is_file()
    corpus_plan_path = ROOT / "docs" / "data_corpus_plan.md"
    corpus_plan_text = corpus_plan_path.read_text(encoding="utf-8") if corpus_plan_path.is_file() else ""
    subject23_records = [
        record for record in records if record.get("subject") == "23"
    ]
    subject23_anesthesia = sorted({
        record.get("anesthesia", "") for record in subject23_records
    })
    docs_claim_subject23_anesthesia_differs = (
        "different anaesthesia state" in corpus_plan_text.lower()
    )
    subject23_metadata_conflict = (
        docs_claim_subject23_anesthesia_differs
        and len(subject23_records) > 1
        and len(subject23_anesthesia) == 1
    )
    full_source_archive = source_root / "c_elegans_salt.tgz"
    archive_info = {
        "path": str(full_source_archive),
        "exists": full_source_archive.is_file(),
        "sha256": _sha256(full_source_archive) if full_source_archive.is_file() else None,
        "contains_original_ratio_csvs": False,
        "note": "archive inventory previously showed only the canonical data_ladder tree",
    }
    overall = (
        "ready_for_processed_calcium_basis_smoke_online_claim_blocked"
        if len(pilot_subjects) == 2 and not any(record.get("status") == "missing_required_files" for record in records)
        else "blocked_no_two_prefit_eligible_same_protocol_subjects"
    )
    channel_counts = [
        record["channel_ids"]["count"]
        for record in valid_records if record.get("channel_ids")
    ]

    return {
        "schema": "magi_c0_data_feasibility_v1",
        "status": overall,
        "analysis_scope": "C0.0 metadata, file-identity, trial-support, and channel-feasibility audit only; no basis fitting, optimizer run, prediction scoring, Monte Carlo, or test-based selection.",
        "frozen_protocol": {
            "subject_key": "manifest.subject (animal identity); every recording for the target subject is excluded from LOAO fitting",
            "subject_sort": "numeric subject ID ascending, then string",
            "same_protocol_key_fields": ["condition", "anesthesia", "stimulus_first_s", "stimulus_period_s"],
            "same_protocol_policy": "salt condition, anesthesia state, stimulus onset delay, and half-period must match; cross-protocol comparisons deferred",
            "split": {
                "implementation": "diagnostics.toyoshima_transfer.split_raw_time",
                "train_fraction": train_fraction,
                "calibration_fraction_of_pretest_prefix": calibration_fraction,
                "fit_range": "[0, calibration_boundary_frame)",
                "calibration_range": "[calibration_boundary_frame, test_boundary_frame)",
                "test_range": "[test_boundary_frame, frame_count)",
                "boundaries": "nearest stimulus-trial edges; no window shuffling",
            },
            "tde_window_convention": {
                "embedding": "forward E[i,p,n]=X[i+p,n]",
                "component_timestamp": "right edge t=i+L-1",
                "raw_input_for_Z_t": "X[t-L+1:t+1]",
                "future_target": "X[t+h], h>0; no input frame is later than prediction origin t",
            },
            "basis_grid": {"width_frames": list(WIDTHS), "components": N_COMPONENTS, "seeds_for_smoke": [SEED]},
            "representations": ["Individual target training prefixes only", "LOAO same-protocol non-target training prefixes only"],
            "normalization": "Use supplied cleandata_smoothened2 ratios unchanged; no additional normalization in the smoke. Any later learned normalization must be fit only on allowed training prefixes.",
            "missing_value_rule": "Use only channels finite/observed throughout the fit prefix; freeze the same ordered channel names in paired Individual/LOAO fits; calibration/test missingness makes that channel unavailable rather than triggering post-test reselection.",
            "loao_source_selection": {
                "algorithm": "TDE-RICA greedy complete-channel coverage rule restricted to fit prefixes",
                "maximum_recordings": N_SAMPLES_SELECT,
                "tie_order": "numeric sample ID ascending",
                "channel_set": "intersection of target training-prefix-valid names and selected non-target training-prefix-valid names, lexically ordered",
                "target_data_use": "Target calcium amplitudes do not enter LOAO basis training or source selection; only target channel names and fit-prefix finite/observed availability are used to freeze the common ordered channel set.",
            },
            "screening_thresholds": {
                "minimum_shared_channels": MIN_SHARED_CHANNELS,
                "minimum_target_channel_coverage_fraction": MIN_TARGET_COVERAGE,
                "minimum_component_rank": N_COMPONENTS,
                "maximum_gram_condition_number": MAX_GRAM_CONDITION,
                "maximum_normal_equation_relative_residual": MAX_NORMAL_EQUATION_RESIDUAL,
                "relative_singular_value_tolerance": 1e-10,
                "normal_equation_residual_definition": "||Z(CC^T)-X C^T||_F / max(||X C^T||_F, 1e-12), using direct least-squares projection on training-prefix embeddings",
                "coverage_threshold_basis": "32 is the existing Toyoshima coverage-sweep anchor and exceeds previously observed 11-channel low-support fits; screening only, not an established scientific optimum",
                "condition_threshold_basis": "engineering precision gate; report actual values and retain failed fits, no post-hoc threshold changes",
            },
            "optimizer_failure_policy": "Record every attempted fit including unsuccessful OptimizeResult and exceptions; never restart selectively or replace an animal.",
            "strict_online_claim_allowed": False,
            "processed_calcium_claim": "allowed only as processed-calcium forecasting until upstream smoothing provenance and causality are established",
        },
        "data_inventory": {
            "data_root": str(data_root),
            "manifest_path": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "recording_count": len(rows),
            "unique_subject_count": len(subjects),
            "channel_count_range": [
                min(channel_counts) if channel_counts else 0,
                max(channel_counts) if channel_counts else 0,
            ],
            "subjects_numeric_sorted": subjects,
            "repeated_recording_groups": repeated,
            "missing_required_file_records": [
                {"sample_id": record["sample_id"], "missing": record["missing"]}
                for record in records if record.get("status") == "missing_required_files"
            ],
            "source_document_consistency": {
                "path": str(corpus_plan_path),
                "sha256": _sha256(corpus_plan_path) if corpus_plan_path.is_file() else None,
                "docs_claim_subject23_different_anesthesia": docs_claim_subject23_anesthesia_differs,
                "manifest_subject23_sample_ids": [
                    record["sample_id"] for record in subject23_records
                ],
                "manifest_subject23_anesthesia_values": subject23_anesthesia,
                "subject23_identity_metadata_conflict": subject23_metadata_conflict,
            },
            "condition_counts": dict(sorted(_counts(record.get("condition", "") for record in records).items())),
            "anesthesia_counts": dict(sorted(_counts(str(record.get("anesthesia", "")) for record in records).items())),
            "rate_hz_range": [min(float(row["rate_hz"]) for row in rows), max(float(row["rate_hz"]) for row in rows)],
            "frame_count_range": [min(int(float(row["frames"])) for row in rows), max(int(float(row["frames"])) for row in rows)],
            "protocol_strata": _protocol_counts(records),
            "raw_source": {
                "documented_input_dir": str(raw_source),
                "source_directory_present": raw_source.is_dir(),
                "ratio_csv_source_present": expected_source_ids.issubset(ratio_source_id_set),
                "ratio_csv_count": len(ratio_source_paths),
                "ratio_csv_sample_ids": ratio_source_ids,
                "missing_ratio_csv_sample_ids": sorted(
                    expected_source_ids - ratio_source_id_set, key=_numeric_key,
                ),
                "extra_ratio_csv_sample_ids": sorted(
                    ratio_source_id_set - expected_source_ids, key=_numeric_key,
                ),
                "channel_names_csv_count": len(channel_name_source_paths),
                "channel_names_csv_sample_ids": channel_name_source_ids,
                "missing_channel_names_sample_ids": sorted(
                    expected_source_ids - channel_name_source_id_set, key=_numeric_key,
                ),
                "timing_workbook_path": str(timing_xlsx),
                "timing_workbook_present": timing_present,
                "timing_workbook_sha256": timing_source_summary.get("sha256"),
                "timing_workbook_bytes": timing_source_summary.get("bytes"),
                "timing_workbook_reconciliation": timing_source_summary,
                "source_reingest_exact_match_count": len(source_reingest_exact_ids),
                "source_reingest_exact_match_sample_ids": source_reingest_exact_ids,
                "source_reingest_mismatch_sample_ids": source_reingest_mismatch_ids,
                "upstream_smoothing_method": (
                    "unknown; cleandata_smoothened2 source ratios are available, "
                    "but the upstream smoothing implementation and filter timing "
                    "are not present"
                ),
                "causal_smoothing_verified": False,
                "source_preprocessing_identity": source_preprocessing_identity,
                "raw_source_archive": archive_info,
            },
            "ingestion_behavior": {
                "script": pipeline_paths["ingest_script"],
                "sample_writer": pipeline_paths["sample_writer"],
                "documented_steps": [
                    "read <sample>_ratio.csv as (frames, channels)",
                    "transpose to contiguous float32 (channels, frames)",
                    "preserve finite mask; replace non-finite entries with zero and write a sibling mask when needed",
                    "apply canonical-name filtering and lag-20 autocorrelation QC when the recorded ingestion flags are used",
                    "write per-sample rates, animal IDs, stimulus metadata, scalar salt waveform, and trial intervals",
                ],
                "additional_normalization_in_ingest": False,
            },
            "original_mat": {
                "path": str(original_mat),
                "exists": original_mat_present,
                "sha256": _sha256(original_mat) if original_mat_present else None,
                "role": "historical alignment only; excluded from all C0 basis training",
            },
            "source_code_sha256": pipeline_paths,
            "recordings": records,
        },
        "folds": folds,
        "pilot_selection": {
            "primary_protocol_key": list(primary_key) if primary_key is not None else None,
            "selection_rule": "first two prefit-eligible numeric subject IDs in the primary protocol stratum (the stratum of the smallest subject ID)",
            "subjects": pilot_subjects,
            "requested_basis_fit_count": 8 if len(pilot_subjects) == 2 else 0,
            "widths": [30, 120],
            "seed": SEED,
            "fit_count_status": "not run in C0.0",
            "upstream_smoothing_caveat": "any resulting metric is processed-calcium forecasting, not strict online prediction",
        },
        "acceptance_contracts": {
            "target_subject_and_duplicate_recordings_excluded_from_loao": "explicitly enumerated for every fold",
            "projection_convention": "frozen for smoke; must pass direct TDE-RICA API comparison before any metric",
            "same_channels_and_targets": "matched ordered target channel set is explicit per fold; prediction comparisons remain deferred",
            "failure_retention": "frozen; no selective retries or fold replacement",
            "training_only_selection": "frozen; no test metric may select channels, seeds, widths, or representation",
            "interpretation": "processed-calcium predictions only until smoothing causality is verified; predictive gains are not biological closure or causal generalization",
        },
        "not_run": ["C0.1/C0.2 basis fitting", "C0.3 geometry", "C0.4 prediction", "C0.5 Gaussian null/closure", "C0.6 stochastic realization", "real assimilation"],
    }


def _counts(values: Iterable[str]) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        result[value] = result.get(value, 0) + 1
    return result


def _protocol_counts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[tuple[str, ...], dict[str, Any]] = {}
    for record in records:
        key = tuple(record.get("protocol_key", []))
        group = counts.setdefault(key, {"recording_ids": [], "subjects": set()})
        group["recording_ids"].append(record["sample_id"])
        group["subjects"].add(record["subject"])
    return [
        {"key": list(key), "recording_ids": sorted(value["recording_ids"], key=_numeric_key),
         "subject_ids": sorted(value["subjects"], key=_numeric_key),
         "recording_count": len(value["recording_ids"]),
         "subject_count": len(value["subjects"])}
        for key, value in sorted(counts.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    args = parser.parse_args()
    report = build_report(
        args.data_root, args.output, args.train_fraction, args.calibration_fraction
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    eligible = [fold for fold in report["folds"] if fold["prefit_basis_smoke_eligible"]]
    print(f"C0.0 report: {args.output}")
    print(f"status={report['status']} recordings={report['data_inventory']['recording_count']} subjects={report['data_inventory']['unique_subject_count']}")
    print(f"prefit-eligible protocol folds={len(eligible)} first smoke subjects={report['pilot_selection']['subjects']}")
    print(f"upstream smoothing verified={report['data_inventory']['raw_source']['causal_smoothing_verified']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Independent, streaming numerical audit of a completed E5 run.

This module imports only NumPy and the adjacent independent numerical primitive
module. It does not import the producer, legacy model, or legacy audit helpers.
Full-audit mode requires all frozen 20 records and 220 unique score cells;
the optional partial mode is explicitly labeled and cannot claim full coverage.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import tarfile
from contextlib import ExitStack
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping
import sys
sys.dont_write_bytecode = True


import numpy as np

from independent_audit import (
    AuditError,
    apply_standardized_correction,
    compare_numeric,
    standardized_ridge_lstsq,
)

HERE = Path(__file__).resolve().parent
EXECUTION_ROOT = HERE.parent
REPO_ROOT = EXECUTION_ROOT.parent.parent
DESIGN_ROOT = REPO_ROOT / "experiments" / "toyoshima_state_recency_design"
LEGACY_ROOT = REPO_ROOT / "experiments" / "toyoshima_gain_kernel_20261030"
DATASET_MANIFEST = REPO_ROOT / "experiments" / "toyoshima_control_20261029" / "dataset" / "manifest.json"
PLAN_PATH = HERE / "audit_plan.json"
SOURCE_PLAN_PATH = EXECUTION_ROOT / "source_plan.json"
CONTRACT_PATH = EXECUTION_ROOT / "execution_contract.json"
PROTOCOL_PATH = DESIGN_ROOT / "protocol.json"
WINDOW_PLAN_PATH = DESIGN_ROOT / "window_plan.json"
EVIDENCE_ARCHIVE = LEGACY_ROOT / "evidence_v2.tar"
INPUT_ARCHIVE = LEGACY_ROOT / "inputs_v2.tar"
EVIDENCE_RUN_MANIFEST = LEGACY_ROOT / "run_manifest.json"
INPUT_INDEX_PATH = LEGACY_ROOT / "input_archive_manifest_v2.json"
CASE_INDEX_PATH = LEGACY_ROOT / "reports" / "case_index.json"

FIT_ARMS = (
    "offset_only",
    "input_gain_primary",
    "drift_nuisance_control",
    "phase_template_control",
    "five_coefficient_flexibility_reference",
)
OLD_ARM_NAMES = ("shared_input_only",) + FIT_ARMS
GROUPS = {
    "all_named": (None, None),
    "prespecified_sensory": ({"ASEL", "ASER", "BAGL", "BAGR"}, 4),
    "ASEL_only": ({"ASEL"}, 1),
    "ASER_only": ({"ASER"}, 1),
}
PAIRS = {
    "gain_vs_offset": ("input_gain_primary", "offset_only"),
    "gain_vs_drift": ("input_gain_primary", "drift_nuisance_control"),
    "gain_vs_phase": ("input_gain_primary", "phase_template_control"),
    "gain_vs_five": ("input_gain_primary", "five_coefficient_flexibility_reference"),
}
EXPECTED_PROTOCOL_SHA = "de522bf34ec96bbb7fb19a2b5f066a4779add8cf227fa474507ba515ffc249bf"
EXPECTED_AUDIT_PLAN_SHA = "8fc703c0e96b71abbd9482aea1db02419b8d14311efbdd61814bb389c17cf3a7"
TOLERANCES = {
    "known_truth": (1e-12, 0.0),
    "parameters_predictions": (1e-8, 1e-10),
    "losses_rollups": (1e-9, 1e-12),
}


class AuditFailure(RuntimeError):
    pass


class AuditLog:
    def __init__(self) -> None:
        self.check_count = 0
        self.failures: list[dict[str, Any]] = []
        self.maxima: dict[str, dict[str, Any]] = {}
        self.nan_counts: Counter[str] = Counter()

    def check(self, name: str, condition: bool, detail: Any = None) -> None:
        self.check_count += 1
        if not condition:
            self.failures.append({"check": name, "detail": jsonable(detail)})

    def exact(self, name: str, actual: Any, expected: Any) -> None:
        self.check(name, actual == expected,
                   None if actual == expected else {"actual": actual, "expected": expected})

    def numeric(self, name: str, actual: Any, expected: Any, *,
                category: str, allow_all_nan: bool = True) -> dict[str, Any]:
        atol, rtol = TOLERANCES[category]
        comparison = compare_numeric(np.asarray(actual), np.asarray(expected),
                                     absolute_tolerance=atol,
                                     relative_tolerance=rtol)
        self.check_count += 1
        if comparison.status == "unsupported_all_nan" and allow_all_nan:
            self.nan_counts[category] += comparison.matched_nan_pairs
            outcome = True
        else:
            outcome = comparison.within_tolerance
            self.nan_counts[category] += comparison.matched_nan_pairs
        entry = self.maxima.setdefault(category, {
            "absolute_tolerance": atol, "relative_tolerance": rtol,
            "max_absolute_difference": 0.0, "max_scaled_difference": 0.0,
            "finite_pairs": 0, "matching_nan_pairs": 0,
            "unsupported_all_nan_arrays": 0,
        })
        entry["finite_pairs"] += comparison.finite_pairs
        entry["matching_nan_pairs"] += comparison.matched_nan_pairs
        if comparison.status == "unsupported_all_nan":
            entry["unsupported_all_nan_arrays"] += 1
        if comparison.max_absolute_difference is not None:
            entry["max_absolute_difference"] = max(
                entry["max_absolute_difference"], comparison.max_absolute_difference)
        if comparison.max_scaled_difference is not None:
            entry["max_scaled_difference"] = max(
                entry["max_scaled_difference"], comparison.max_scaled_difference)
        if not outcome:
            self.failures.append({
                "check": name,
                "detail": {
                    "status": comparison.status,
                    "finite_pairs": comparison.finite_pairs,
                    "matching_nan_pairs": comparison.matched_nan_pairs,
                    "max_absolute_difference": comparison.max_absolute_difference,
                    "max_scaled_difference": comparison.max_scaled_difference,
                    "within_tolerance": comparison.within_tolerance,
                    "category": category,
                },
            })
        return {
            "status": comparison.status,
            "finite_pairs": comparison.finite_pairs,
            "matching_nan_pairs": comparison.matched_nan_pairs,
            "max_absolute_difference": comparison.max_absolute_difference,
            "max_scaled_difference": comparison.max_scaled_difference,
            "within_tolerance": outcome,
        }

    def tree(self, name: str, actual: Any, expected: Any,
             category: str = "losses_rollups") -> None:
        if isinstance(actual, dict) and isinstance(expected, dict):
            self.exact(name + ".keys", sorted(actual), sorted(expected))
            for key in sorted(set(actual) & set(expected), key=str):
                self.tree(f"{name}.{key}", actual[key], expected[key], category)
            return
        if isinstance(actual, list) and isinstance(expected, list):
            self.exact(name + ".length", len(actual), len(expected))
            for index, (left, right) in enumerate(zip(actual, expected)):
                self.tree(f"{name}[{index}]", left, right, category)
            return
        if actual is None or expected is None:
            self.exact(name, actual, expected)
            return
        if isinstance(actual, bool) or isinstance(expected, bool):
            self.exact(name, actual, expected)
            return
        if isinstance(actual, int) and isinstance(expected, int):
            self.exact(name, actual, expected)
            return
        if isinstance(actual, (int, float, np.number)) and isinstance(expected, (int, float, np.number)):
            self.numeric(name, actual, expected, category=category)
            return
        self.exact(name, actual, expected)

    def summary(self) -> dict[str, Any]:
        return {
            "checks": self.check_count,
            "failed": len(self.failures),
            "failures": self.failures[:200],
            "additional_failures_omitted": max(0, len(self.failures) - 200),
            "numeric_maxima": self.maxima,
            "matching_unsupported_nan_pairs_by_category": dict(self.nan_counts),
        }


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    return value


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any] | list[Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_npz(payload: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


class ReadOnlyTar:
    """Read only named members from a frozen tar without extraction or writes."""
    def __init__(self, path: Path) -> None:
        self.path = path
        self.tar: tarfile.TarFile | None = None

    def __enter__(self) -> "ReadOnlyTar":
        self.tar = tarfile.open(self.path, mode="r:*")
        return self

    def __exit__(self, *_: Any) -> None:
        if self.tar is not None:
            self.tar.close()
            self.tar = None

    def bytes(self, member: str) -> bytes:
        if self.tar is None:
            raise AuditFailure("archive is not open")
        try:
            item = self.tar.getmember(member)
        except KeyError as error:
            raise AuditFailure(f"frozen archive member is missing: {member}") from error
        stream = self.tar.extractfile(item)
        if stream is None:
            raise AuditFailure(f"archive member is not a regular file: {member}")
        with stream:
            payload = stream.read()
        return payload

    def json(self, member: str) -> Any:
        return json.loads(self.bytes(member).decode("utf-8"))

    def npz(self, member: str) -> dict[str, np.ndarray]:
        return load_npz(self.bytes(member))



class RecordArchiveReader:
    """Read producer outputs from an explicit hash-indexed portable tar."""
    def __init__(self, archive: ReadOnlyTar, index: Mapping[str, Any],
                 index_sha256: str | None = None) -> None:
        self.archive = archive
        archive_index = index.get("archive", {})
        if not isinstance(archive_index, dict):
            archive_index = {}
        raw_members = index.get("members", archive_index.get("member_digests"))
        if isinstance(raw_members, dict):
            items = [
                {"path": path, **(item if isinstance(item, dict) else {})}
                for path, item in raw_members.items()
            ]
        elif isinstance(raw_members, list):
            items = raw_members
        else:
            raise AuditFailure("record archive index must contain indexed member digests")
        self.members: dict[str, dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                raise AuditFailure("record archive index member must be an object")
            logical = item.get("path", item.get("logical_path", item.get("name")))
            member = item.get("member_path", item.get("member", item.get("name", logical)))
            if not isinstance(logical, str) or not isinstance(member, str):
                raise AuditFailure("record archive index member lacks a path")
            rel = PurePosixPath(member)
            if rel.is_absolute() or ".." in rel.parts:
                raise AuditFailure(f"unsafe record archive member path: {member}")
            if logical in self.members:
                raise AuditFailure(f"duplicate record archive index path: {logical}")
            self.members[logical] = {
                "member": member,
                "bytes": item.get("bytes"),
                "sha256": item.get("sha256"),
            }
        self.index_archive_sha256 = (
            index.get("archive_sha256") or archive_index.get("sha256")
        )
        self.index_archive_bytes = archive_index.get("bytes")
        self.index_member_count = archive_index.get("member_count")
        self.archive_sha256 = sha256_file(archive.path)
        self.archive_bytes = archive.path.stat().st_size
        self.index_sha256 = index_sha256

    def verify_manifest_paths(self, record_entries: list[Mapping[str, Any]],
                              audit: AuditLog) -> None:
        expected_record_paths = sorted({
            str(entry[field])
            for entry in record_entries
            for field in ("arrays_path", "metadata_path")
        })
        indexed_record_paths = sorted(
            path for path in self.members if PurePosixPath(path).parts[:1] == ("records",)
        )
        audit.exact("record_archive.indexed_manifest_paths",
                    indexed_record_paths, expected_record_paths)
        if self.archive.tar is None:
            raise AuditFailure("portable record archive is not open")
        actual_members = sorted(
            item.name for item in self.archive.tar.getmembers() if item.isfile()
        )
        audit.exact("record_archive.member_names", actual_members, sorted(self.members))
        audit.exact("record_archive.actual_member_count",
                    len(actual_members), len(self.members))
        if self.index_member_count is not None:
            audit.exact("record_archive.index_member_count",
                        self.index_member_count, len(actual_members))
        if self.index_archive_sha256 is not None:
            audit.exact("record_archive.archive_sha256",
                        self.archive_sha256, self.index_archive_sha256)
        if self.index_archive_bytes is not None:
            audit.exact("record_archive.archive_bytes",
                        self.archive_bytes, self.index_archive_bytes)

    def indexed_bytes(self, path: str, audit: AuditLog, label: str) -> bytes:
        info = self.members.get(path)
        audit.check(label + ".indexed", isinstance(info, dict),
                    None if isinstance(info, dict) else {"path": path})
        if info is None:
            raise AuditFailure(f"record archive index lacks manifest path {path}")
        payload = self.archive.bytes(str(info["member"]))
        audit.exact(label + ".index_bytes", len(payload), info.get("bytes"))
        audit.exact(label + ".index_sha256", sha256_bytes(payload), info.get("sha256"))
        return payload

    def bytes(self, path: str, expected_bytes: Any, expected_sha256: Any,
              audit: AuditLog, label: str) -> bytes:
        info = self.members.get(path)
        audit.check(label + ".indexed", isinstance(info, dict),
                    None if isinstance(info, dict) else {"path": path})
        if info is None:
            raise AuditFailure(f"record archive index lacks manifest path {path}")
        payload = self.archive.bytes(str(info["member"]))
        actual_sha = sha256_bytes(payload)
        audit.exact(label + ".index_bytes", info.get("bytes"), expected_bytes)
        audit.exact(label + ".index_sha256", info.get("sha256"), expected_sha256)
        audit.exact(label + ".manifest_bytes", len(payload), expected_bytes)
        audit.exact(label + ".manifest_sha256", actual_sha, expected_sha256)
        return payload

def safe_run_file(run_root: Path, relative: str) -> Path:
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise AuditFailure(f"unsafe run-manifest path: {relative}")
    path = run_root.joinpath(*rel.parts)
    if not path.resolve().is_relative_to(run_root.resolve()):
        raise AuditFailure(f"run-manifest path escapes run root: {relative}")
    return path


def source_reference_map(source_plan: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["path"]): item for item in source_plan["frozen_real_data_inputs"]}


def read_archive_member_checked(archive: ReadOnlyTar, member: str,
                                member_index: Mapping[str, Any],
                                audit: AuditLog, label: str) -> bytes:
    payload = archive.bytes(member)
    info = member_index.get(member)
    audit.check(label + ".indexed", isinstance(info, dict),
                None if isinstance(info, dict) else {"member": member})
    if isinstance(info, dict):
        expected_sha = info.get("sha256")
        expected_bytes = info.get("bytes")
        audit.exact(label + ".bytes", len(payload), expected_bytes)
        audit.exact(label + ".sha256", sha256_bytes(payload), expected_sha)
    return payload


def native_features(row: Mapping[str, Any], source_protocol: Mapping[str, Any]) -> np.ndarray:
    """Rebuild the 17 legacy row-clock features without importing old code."""
    frames_count = int(row["frames"])
    fps = float(row["fps"])
    first_frame = float(row["first_frame"])
    half_period = float(row["half_period_frames"])
    frame = np.arange(frames_count, dtype=np.float64)
    phase = (frame + 1.0 - first_frame) / half_period * np.pi
    first = int(math.floor(first_frame))
    shaped = np.sign(np.sin(phase)) * np.abs(np.sin(phase)) ** 0.25
    shaped[:first] = 0.0

    level = np.zeros(frames_count, dtype=np.float64)
    half_count = int(math.ceil((frames_count - first_frame) / half_period)) + 1
    boundaries = [int(math.floor(first_frame + k * half_period)) for k in range(half_count)]
    for half, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if half % 2 == 0:
            level[max(0, lo):min(frames_count, hi)] = -1.0

    input_states = [level]
    for tau in source_protocol["inputs"]["filter_time_constants_seconds"]:
        pole = math.exp(-1.0 / (fps * float(tau)))
        output = np.zeros(frames_count, dtype=np.float64)
        for index in range(frames_count):
            prior = output[index - 1] if index else 0.0
            output[index] = (1.0 - pole) * level[index] + pole * prior
        input_states.append(output)
    filtered_input = np.column_stack(input_states)
    shaped_states = [shaped]
    for tau in source_protocol["inputs"]["filter_time_constants_seconds"]:
        pole = math.exp(-1.0 / (fps * float(tau)))
        output = np.zeros(frames_count, dtype=np.float64)
        for index in range(frames_count):
            prior = output[index - 1] if index else 0.0
            output[index] = (1.0 - pole) * shaped[index] + pole * prior
        shaped_states.append(output)
    filtered_shaped = np.column_stack(shaped_states)
    clock = np.column_stack([
        function(harmonic * phase)
        for harmonic in (1, 3, 5)
        for function in (np.sin, np.cos)
    ])
    clock[:first] = 0.0
    drift = ((frame + 1.0 - first_frame) / fps / 60.0)[:, None]
    return np.column_stack((drift, filtered_input, filtered_shaped, clock))


def cycle_count(row: Mapping[str, Any]) -> int:
    return int(math.floor((int(row["frames"]) - float(row["first_frame"]))
                          / (2.0 * float(row["half_period_frames"]))))


def cycle_boundary(row: Mapping[str, Any], cycle: int) -> int:
    return int(math.floor(float(row["first_frame"])
                          + cycle * 2.0 * float(row["half_period_frames"])))


def record_geometry(row: Mapping[str, Any]) -> dict[str, Any]:
    n = cycle_count(row)
    anchors = {"early": 7, "mid": (n + 5) // 2, "late": n - 2}
    cells: list[dict[str, Any]] = []
    targets = []
    aliases = []
    for anchor, j in anchors.items():
        assessment_cycles = (j, j + 2)
        assessment_frames = (cycle_boundary(row, j), cycle_boundary(row, j + 2))
        target_key = f"{row['sample_id']}|{anchor}"
        onset = {
            "cell_id": f"{row['sample_id']}|{anchor}|onset_bridge",
            "anchor": anchor, "calibration_name": "onset_bridge", "ell": None,
            "calibration_cycles": (0, 2), "assessment_cycles": assessment_cycles,
            "calibration_frames": (cycle_boundary(row, 0), cycle_boundary(row, 2)),
            "assessment_frames": assessment_frames,
        }
        target_cells = [onset["cell_id"]]
        cells.append(onset)
        aliases_for_target = []
        for ell in (1, 3, 5):
            calibration_cycles = (j - ell - 2, j - ell)
            if anchor == "early" and ell == 5:
                if calibration_cycles != (0, 2):
                    raise AuditFailure("frozen early ell5 alias geometry no longer resolves to onset bridge")
                alias = {"logical_key": ["early", "ell5"],
                         "alias_cell_id": f"{row['sample_id']}|early|ell5",
                         "canonical_cell_id": onset["cell_id"]}
                aliases.append(alias)
                aliases_for_target.append(alias)
                continue
            cell = {
                "cell_id": f"{row['sample_id']}|{anchor}|ell{ell}",
                "anchor": anchor, "calibration_name": f"ell{ell}", "ell": ell,
                "calibration_cycles": calibration_cycles,
                "assessment_cycles": assessment_cycles,
                "calibration_frames": (cycle_boundary(row, calibration_cycles[0]),
                                       cycle_boundary(row, calibration_cycles[1])),
                "assessment_frames": assessment_frames,
            }
            cells.append(cell)
            target_cells.append(cell["cell_id"])
        targets.append({
            "target_key": target_key, "anchor": anchor, "anchor_cycle": j,
            "assessment_cycles": assessment_cycles, "assessment_frames": assessment_frames,
            "cell_ids": target_cells, "aliases": aliases_for_target,
        })
    unique_calibrations = sorted({tuple(cell["calibration_cycles"]) for cell in cells})
    return {"N": n, "anchors": anchors, "cells": cells, "targets": targets,
            "aliases": aliases, "unique_calibrations": unique_calibrations}


def prefix_normalization(calcium: np.ndarray, row: Mapping[str, Any],
                         source_protocol: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    normalization = source_protocol["normalization"]
    stop = min(int(math.floor(float(row["first_frame"])))
               - int(normalization["end_before_first_stimulation_frames"]),
               int(math.floor(float(normalization["prefix_max_seconds"]) * float(row["fps"]))))
    minimum_frames = int(normalization["minimum_prefix_frames"])
    minimum_std = float(normalization["minimum_std"])
    means = np.full(calcium.shape[1], np.nan, dtype=np.float64)
    scales = np.full(calcium.shape[1], np.nan, dtype=np.float64)
    for channel in range(calcium.shape[1]):
        values = calcium[:stop, channel]
        finite = values[np.isfinite(values)]
        if finite.size < minimum_frames:
            continue
        mean = float(np.mean(finite))
        scale = float(np.std(finite, ddof=0))
        if not np.isfinite(scale) or scale <= minimum_std:
            continue
        means[channel] = mean
        scales[channel] = scale
    return means, scales, stop


def normalize_calcium(calcium: np.ndarray, means: np.ndarray, scales: np.ndarray) -> np.ndarray:
    normalized = np.full(calcium.shape, np.nan, dtype=np.float64)
    valid_scale = np.isfinite(means) & np.isfinite(scales) & (scales > 0)
    normalized[:, valid_scale] = (calcium[:, valid_scale] - means[valid_scale]) / scales[valid_scale]
    normalized[~np.isfinite(calcium)] = np.nan
    return normalized


def source_models(source_arrays: Mapping[str, np.ndarray], channel: int,
                  known: np.ndarray) -> dict[str, Any]:
    beta = np.asarray(source_arrays["src_input_beta"][channel], dtype=np.float64)
    intercept = float(source_arrays["src_input_intercept"][channel])
    phase_beta = np.asarray(source_arrays["src_phase_beta"][channel], dtype=np.float64)
    phase_intercept = float(source_arrays["src_phase_intercept"][channel])
    input_valid = beta.shape == (6,) and np.isfinite(beta).all() and np.isfinite(intercept)
    phase_valid = phase_beta.shape == (7,) and np.isfinite(phase_beta).all() and np.isfinite(phase_intercept)
    drift = known[:, 0]
    u = known[:, 1:6]
    phase_features = known[:, 11:17]
    result: dict[str, Any] = {
        "input_valid": bool(input_valid), "phase_valid": bool(phase_valid),
        "input_beta": beta, "input_intercept": intercept,
        "phase_beta": phase_beta, "phase_intercept": phase_intercept,
    }
    if input_valid:
        component = u @ beta[1:6]
        result["input_component"] = component
        result["input_base"] = intercept + drift * beta[0] + component
    else:
        result["input_component"] = None
        result["input_base"] = None
    if phase_valid:
        phase_component = phase_features @ phase_beta[1:]
        result["phase_component"] = phase_component
        result["phase_base"] = phase_intercept + drift * phase_beta[0] + phase_component
    else:
        result["phase_component"] = None
        result["phase_base"] = None
    return result


def public_fit_status(fit: Mapping[str, Any]) -> tuple[str, str]:
    if fit.get("status") == "fitted":
        return "fitted", ""
    reason = str(fit.get("reason", "unestimable"))
    if reason in ("unsupported_source", "input_source_unavailable", "phase_source_unavailable",
                  "joint_source_unavailable", "unsupported_donors"):
        return "unsupported_source", reason
    if reason == "below_minimum_calibration_support":
        return "insufficient_calibration", reason
    if reason == "centered_component_population_sd_at_or_below_numeric_threshold":
        return "zero_variance", reason
    if reason == "rank_deficient_calibration_design":
        return "rank_failure", reason
    if reason in ("nonfinite_calibration_solution", "linear_algebra_failure",
                  "source_fit_failed", "nonfinite_source_parameters"):
        return "numerical_failure", reason
    return "unestimable", reason


def expected_score(prediction: np.ndarray, truth: np.ndarray, fit: Mapping[str, Any],
                   minimum_assessment: int = 100) -> dict[str, Any]:
    valid = np.isfinite(truth)
    n_valid = int(np.count_nonzero(valid))
    fit_status, reason = public_fit_status(fit)
    if fit_status != "fitted":
        return {"status": fit_status, "reason": reason, "valid_frames": n_valid,
                "mse": None, "mae": None}
    if not np.isfinite(prediction[valid]).all():
        return {"status": "numerical_failure",
                "reason": "nonfinite_fitted_prediction_on_valid_truth_frames",
                "valid_frames": n_valid, "mse": None, "mae": None}
    if n_valid < minimum_assessment:
        return {"status": "insufficient_assessment",
                "reason": "valid_target_frames_below_minimum",
                "valid_frames": n_valid, "mse": None, "mae": None}
    residual = prediction[valid] - truth[valid]
    return {"status": "scored", "reason": "", "valid_frames": n_valid,
            "mse": float(np.mean(residual * residual)),
            "mae": float(np.mean(np.abs(residual)))}


def apply_saved_fit(base: np.ndarray, columns: np.ndarray | None,
                    fit: Mapping[str, Any]) -> np.ndarray:
    if fit.get("status") != "fitted":
        return np.full(np.asarray(base).shape, np.nan, dtype=np.float64)
    if columns is None:
        return np.asarray(base, dtype=np.float64) + float(fit["intercept_centered"])
    return apply_standardized_correction(base, columns, fit)
def channel_group_scores(names: list[str], channel_scores: Mapping[str, Mapping[str, Any]],
                         arms: Iterable[str]) -> dict[str, Any]:
    arm_names = tuple(arms)
    result: dict[str, Any] = {}
    for group, (specified, expected) in GROUPS.items():
        members = set(names) if specified is None else specified
        present = [name for name in names if name in members]
        expected_count = len(names) if expected is None else expected
        output = {
            "expected_channels": expected_count,
            "observed_channels": len(present),
            "observed_channel_names": present,
            "arms": {},
            "paired": {},
        }
        for arm in arm_names:
            supported = [
                name for name in present
                if channel_scores.get(name, {}).get(arm, {}).get("status") == "scored"
            ]
            output["arms"][arm] = {
                "status": "scored" if supported else ("absent_label" if not present else "insufficient_support"),
                "reason": "" if supported else ("no_group_channel_present" if not present else "no_scored_channel"),
                "matched_channels": len(supported),
                "coverage_fraction_of_expected": len(supported) / expected_count if expected_count else None,
                "mse": (float(np.mean([channel_scores[name][arm]["mse"] for name in supported]))
                        if supported else None),
                "mae": (float(np.mean([channel_scores[name][arm]["mae"] for name in supported]))
                        if supported else None),
                "channel_names": supported,
            }
        for pair_name, (left, right) in PAIRS.items():
            if left not in arm_names or right not in arm_names:
                continue
            matched = [
                name for name in present
                if channel_scores.get(name, {}).get(left, {}).get("status") == "scored"
                and channel_scores.get(name, {}).get(right, {}).get("status") == "scored"
            ]
            output["paired"][pair_name] = {
                "status": "scored" if matched else ("absent_label" if not present else "insufficient_support"),
                "reason": "" if matched else ("no_group_channel_present" if not present else "no_joint_arm_support"),
                "matched_channels": len(matched),
                "coverage_fraction_of_expected": len(matched) / expected_count if expected_count else None,
                "channel_names": matched,
                "arm_losses": ({
                    left: {
                        "mse": float(np.mean([channel_scores[name][left]["mse"] for name in matched])),
                        "mae": float(np.mean([channel_scores[name][left]["mae"] for name in matched])),
                    },
                    right: {
                        "mse": float(np.mean([channel_scores[name][right]["mse"] for name in matched])),
                        "mae": float(np.mean([channel_scores[name][right]["mae"] for name in matched])),
                    },
                } if matched else {left: {"mse": None, "mae": None},
                                   right: {"mse": None, "mae": None}}),
            }
        result[group] = output
    return result


def loss_on_mask(truth: np.ndarray, prediction: np.ndarray,
                 mask: np.ndarray) -> dict[str, float] | None:
    if not np.any(mask):
        return None
    residual = prediction[mask] - truth[mask]
    if not np.isfinite(residual).all():
        return None
    return {"mse": float(np.mean(residual * residual)),
            "mae": float(np.mean(np.abs(residual)))}


def support_for_group(names: list[str], group: str,
                      cells: Mapping[str, dict[str, Any]],
                      cell_ids: list[str], arms_by_cell: list[tuple[str, ...]]) -> dict[str, Any]:
    specified, expected = GROUPS[group]
    members = set(names) if specified is None else specified
    expected_count = len(names) if expected is None else expected
    present = [name for name in names if name in members]
    index = {name: i for i, name in enumerate(names)}
    matched: list[str] = []
    per_channel: dict[str, Any] = {}
    causes = []
    for name in present:
        channel = index[name]
        channel_losses: list[tuple[str, dict[str, float]]] = []
        counts = []
        ok = True
        for cell_id, arms in zip(cell_ids, arms_by_cell):
            cell = cells[cell_id]
            score = cell["scores"][name]
            numerical = [arm for arm in arms
                         if score.get(arm, {}).get("status") == "numerical_failure"]
            if numerical:
                for arm in numerical:
                    causes.append({
                        "channel": name, "cell_id": cell_id, "arm": arm,
                        "status": "numerical_failure",
                        "reason": score[arm].get("reason", "numerical_failure"),
                    })
                ok = False
                break
            valid = cell["valid_truth"][:, channel]
            n_valid = int(valid.sum())
            counts.append(n_valid)
            if n_valid < 100:
                ok = False
                break
            for arm in arms:
                if cell["fit_statuses"][name][arm]["status"] != "fitted":
                    ok = False
                    break
                prediction = cell["predictions"][FIT_ARMS.index(arm), :, channel]
                if not np.isfinite(prediction[valid]).all():
                    ok = False
                    break
                loss = loss_on_mask(cell["truth"][:, channel], prediction, valid)
                if loss is None:
                    ok = False
                    break
                channel_losses.append((arm, loss))
            if not ok:
                break
        if not ok:
            continue
        by_arm: dict[str, list[dict[str, float]]] = defaultdict(list)
        for arm, loss in channel_losses:
            by_arm[arm].append(loss)
        per_channel[name] = {
            arm: {
                "mse": float(np.mean([value["mse"] for value in values])),
                "mae": float(np.mean([value["mae"] for value in values])),
            }
            for arm, values in by_arm.items()
        }
        per_channel[name]["valid_frames"] = min(counts) if counts else 0
        matched.append(name)
    arm_losses: dict[str, dict[str, float | None]] = {}
    if matched:
        used_arms = {arm for arms in arms_by_cell for arm in arms}
        for arm in used_arms:
            arm_losses[arm] = {
                metric: float(np.mean([per_channel[name][arm][metric] for name in matched]))
                for metric in ("mse", "mae")
            }
    else:
        for arms in arms_by_cell:
            for arm in arms:
                arm_losses[arm] = {"mse": None, "mae": None}
    return {
        "status": "scored" if matched else ("absent_label" if not present else "insufficient_support"),
        "reason": "" if matched else ("no_group_channel_present" if not present else "no_joint_common_support"),
        "expected_channels": expected_count,
        "observed_channels": len(present),
        "matched_channels": len(matched),
        "coverage_fraction_of_expected": len(matched) / expected_count if expected_count else None,
        "channel_names": matched,
        "per_channel_losses": per_channel,
        "arm_losses": arm_losses,
        "failure_causes": causes,
    }


def age_losses(support: Mapping[str, Any], cells: Mapping[str, dict[str, Any]],
               specs: list[tuple[int, str, tuple[str, ...]]],
               names: list[str]) -> dict[int, dict[str, dict[str, float]]]:
    if support.get("status") != "scored":
        return {}
    result: dict[int, dict[str, dict[str, float]]] = {}
    for ell, cell_id, arms in specs:
        cell = cells[cell_id]
        by_arm: dict[str, dict[str, float]] = {}
        for arm in arms:
            mses, maes = [], []
            for name in support["channel_names"]:
                channel = names.index(name)
                valid = cell["valid_truth"][:, channel]
                loss = loss_on_mask(
                    cell["truth"][:, channel],
                    cell["predictions"][FIT_ARMS.index(arm), :, channel],
                    valid,
                )
                if loss is None:
                    raise AuditFailure(f"nonfinite declared support in {cell_id}/{name}/{arm}")
                mses.append(loss["mse"])
                maes.append(loss["mae"])
            by_arm[arm] = {"mse": float(np.mean(mses)), "mae": float(np.mean(maes))}
        result[ell] = by_arm
    return result
def ratio_result(numerator: float | None, denominator: float | None,
                 operation: str, support: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if support is not None and support.get("status") != "scored":
        numeric_causes = [cause for cause in support.get("failure_causes", [])
                          if cause.get("status") == "numerical_failure"]
        if numeric_causes:
            return {
                "status": "numerical_failure",
                "reason": "nonfinite_fitted_prediction_on_valid_truth_frames",
                "support_status": support.get("status"),
                "causes": numeric_causes,
                "value": None,
            }
        reason = support.get("reason") or "loss_support_undefined"
        return {
            "status": "undefined_support", "reason": reason,
            "support_status": support.get("status"),
            "causes": [{"status": "undefined_support", "reason": reason,
                        "support_status": support.get("status")}],
            "value": None,
        }
    if numerator is None or denominator is None:
        reason = ((support.get("reason") if support is not None else None)
                  or "loss_support_undefined")
        return {
            "status": "undefined_support", "reason": reason,
            "support_status": support.get("status") if support is not None else None,
            "causes": [{
                "status": "undefined_support", "reason": reason,
                "support_status": support.get("status") if support is not None else None,
            }],
            "value": None,
        }
    if not math.isfinite(float(numerator)) or not math.isfinite(float(denominator)):
        return {
            "status": "numerical_failure", "reason": "nonfinite_loss_input",
            "causes": [{"status": "numerical_failure", "reason": "nonfinite_loss_input"}],
            "value": None,
        }
    if denominator == 0:
        return {
            "status": "undefined_zero_loss_denominator", "reason": "zero_loss_denominator",
            "causes": [{"status": "undefined_zero_loss_denominator",
                        "reason": "zero_loss_denominator"}],
            "value": None,
        }
    value = ((denominator - numerator) / denominator
             if operation == "freshness" else 1.0 - numerator / denominator)
    if not math.isfinite(value):
        return {
            "status": "numerical_failure", "reason": "nonfinite_contrast",
            "causes": [{"status": "numerical_failure", "reason": "nonfinite_contrast"}],
            "value": None,
        }
    return {"status": "defined", "reason": "", "value": float(value)}


def difference_metric(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    if left.get("status") == right.get("status") == "defined":
        return {"status": "defined", "reason": "",
                "value": float(left["value"] - right["value"])}
    causes = []
    for component in (left, right):
        if component.get("status") == "defined":
            continue
        causes.extend(component.get("causes") or [{
            "status": component.get("status", "undefined_support"),
            "reason": component.get("reason", "loss_support_undefined"),
        }])
    if any(cause.get("status") == "numerical_failure" for cause in causes):
        status = "numerical_failure"
    elif any(cause.get("status") == "undefined_support" for cause in causes):
        status = "undefined_support"
    else:
        status = "undefined_zero_loss_denominator"
    return {"status": status, "reason": "one_or_more_components_undefined",
            "causes": causes, "value": None}


def compute_record_contrasts(names: list[str], cells: Mapping[str, dict[str, Any]],
                             cell_geometry: list[dict[str, Any]]) -> dict[str, Any]:
    cell_by_key = {(cell["anchor"], cell["calibration_name"]): cell["cell_id"]
                   for cell in cell_geometry}
    # The frozen early ell5 logical key resolves to the one physical onset cell.
    cell_by_key[("early", "ell5")] = cell_by_key[("early", "onset_bridge")]
    result: dict[str, Any] = {}
    for group in GROUPS:
        group_result: dict[str, Any] = {}
        for ell in (1, 3, 5):
            per_anchor = {}
            for anchor in ("early", "mid", "late"):
                cell_id = cell_by_key[(anchor, f"ell{ell}")]
                per_anchor[anchor] = channel_group_scores(
                    names, cells[cell_id]["channel_scores"], FIT_ARMS)[group]
            group_result[f"ell{ell}"] = per_anchor
        group_result["onset_bridge"] = {
            anchor: channel_group_scores(
                names, cells[cell_by_key[(anchor, "onset_bridge")]]["channel_scores"],
                FIT_ARMS)[group]
            for anchor in ("early", "mid", "late")
        }
        contrast: dict[str, Any] = {}
        late1 = cell_by_key[("late", "ell1")]
        late3 = cell_by_key[("late", "ell3")]
        late5 = cell_by_key[("late", "ell5")]

        r_support = support_for_group(
            names, group, cells, [late1, late5],
            [("input_gain_primary",), ("input_gain_primary",)],
        )
        r_age = age_losses(r_support, cells, [
            (1, late1, ("input_gain_primary",)),
            (5, late5, ("input_gain_primary",)),
        ], names)
        r_l1 = r_age.get(1, {}).get("input_gain_primary", {}).get("mse")
        r_l5 = r_age.get(5, {}).get("input_gain_primary", {}).get("mse")
        r_support["age_arm_losses"] = r_age
        contrast["R_late_5vs1"] = {
            **r_support,
            "arm_losses": {
                "gain_ell1": r_age.get(1, {}).get("input_gain_primary", {}),
                "gain_ell5": r_age.get(5, {}).get("input_gain_primary", {}),
            },
            "contrast": ratio_result(r_l1, r_l5, "freshness", r_support),
        }

        u_arms = ("input_gain_primary", "offset_only")
        u_support = support_for_group(
            names, group, cells, [late1, late3, late5], [u_arms, u_arms, u_arms],
        )
        u_age = age_losses(u_support, cells, [
            (ell, cell_id, u_arms)
            for ell, cell_id in zip((1, 3, 5), (late1, late3, late5))
        ], names)
        u_support["age_arm_losses"] = u_age
        p_arms = ("phase_template_control", "offset_only")
        p_support = support_for_group(
            names, group, cells, [late1, late3, late5], [p_arms, p_arms, p_arms],
        )
        p_age = age_losses(p_support, cells, [
            (ell, cell_id, p_arms)
            for ell, cell_id in zip((1, 3, 5), (late1, late3, late5))
        ], names)
        p_support["age_arm_losses"] = p_age
        u_by_ell, p_by_ell = {}, {}
        for ell in (1, 3, 5):
            ul = u_age.get(ell, {})
            pl = p_age.get(ell, {})
            gain = ul.get("input_gain_primary", {}).get("mse")
            offset = ul.get("offset_only", {}).get("mse")
            phase = pl.get("phase_template_control", {}).get("mse")
            phase_offset = pl.get("offset_only", {}).get("mse")
            u_by_ell[ell] = {
                "support": u_support, "gain_loss": gain, "offset_loss": offset,
                "contrast": ratio_result(gain, offset, "utility", u_support),
            }
            p_by_ell[ell] = {
                "support": p_support, "phase_loss": phase, "offset_loss": phase_offset,
                "contrast": ratio_result(phase, phase_offset, "utility", p_support),
            }
        contrast["U_late_by_ell"] = u_by_ell
        contrast["P_late_by_ell"] = p_by_ell

        u_joint = support_for_group(
            names, group, cells, [late1, late5],
            [("input_gain_primary", "offset_only"),
             ("input_gain_primary", "offset_only")],
        )
        u_joint_age = age_losses(u_joint, cells, [
            (1, late1, ("input_gain_primary", "offset_only")),
            (5, late5, ("input_gain_primary", "offset_only")),
        ], names)
        u1 = ratio_result(
            u_joint_age.get(1, {}).get("input_gain_primary", {}).get("mse"),
            u_joint_age.get(1, {}).get("offset_only", {}).get("mse"),
            "utility", u_joint,
        )
        u5 = ratio_result(
            u_joint_age.get(5, {}).get("input_gain_primary", {}).get("mse"),
            u_joint_age.get(5, {}).get("offset_only", {}).get("mse"),
            "utility", u_joint,
        )
        u_joint["age_arm_losses"] = u_joint_age
        contrast["U1_minus_U5"] = {
            "support": u_joint,
            "arm_losses": {
                "gain_ell1": u_joint_age.get(1, {}).get("input_gain_primary", {}),
                "offset_ell1": u_joint_age.get(1, {}).get("offset_only", {}),
                "gain_ell5": u_joint_age.get(5, {}).get("input_gain_primary", {}),
                "offset_ell5": u_joint_age.get(5, {}).get("offset_only", {}),
            },
            "U_ell1": u1, "U_ell5": u5,
            "contrast": difference_metric(u1, u5),
        }

        p_joint = support_for_group(
            names, group, cells, [late1, late5],
            [("phase_template_control", "offset_only"),
             ("phase_template_control", "offset_only")],
        )
        p_joint_age = age_losses(p_joint, cells, [
            (1, late1, ("phase_template_control", "offset_only")),
            (5, late5, ("phase_template_control", "offset_only")),
        ], names)
        p1 = ratio_result(
            p_joint_age.get(1, {}).get("phase_template_control", {}).get("mse"),
            p_joint_age.get(1, {}).get("offset_only", {}).get("mse"),
            "utility", p_joint,
        )
        p5 = ratio_result(
            p_joint_age.get(5, {}).get("phase_template_control", {}).get("mse"),
            p_joint_age.get(5, {}).get("offset_only", {}).get("mse"),
            "utility", p_joint,
        )
        p_joint["age_arm_losses"] = p_joint_age
        contrast["P1_minus_P5"] = {
            "support": p_joint,
            "arm_losses": {
                "phase_ell1": p_joint_age.get(1, {}).get("phase_template_control", {}),
                "offset_ell1": p_joint_age.get(1, {}).get("offset_only", {}),
                "phase_ell5": p_joint_age.get(5, {}).get("phase_template_control", {}),
                "offset_ell5": p_joint_age.get(5, {}).get("offset_only", {}),
            },
            "P_ell1": p1, "P_ell5": p5,
            "contrast": difference_metric(p1, p5),
        }

        d_arms = ("input_gain_primary", "offset_only", "phase_template_control")
        d_support = support_for_group(names, group, cells, [late1, late5], [d_arms, d_arms])
        d_age = age_losses(d_support, cells, [
            (1, late1, d_arms), (5, late5, d_arms),
        ], names)
        du1 = ratio_result(
            d_age.get(1, {}).get("input_gain_primary", {}).get("mse"),
            d_age.get(1, {}).get("offset_only", {}).get("mse"), "utility", d_support,
        )
        du5 = ratio_result(
            d_age.get(5, {}).get("input_gain_primary", {}).get("mse"),
            d_age.get(5, {}).get("offset_only", {}).get("mse"), "utility", d_support,
        )
        dp1 = ratio_result(
            d_age.get(1, {}).get("phase_template_control", {}).get("mse"),
            d_age.get(1, {}).get("offset_only", {}).get("mse"), "utility", d_support,
        )
        dp5 = ratio_result(
            d_age.get(5, {}).get("phase_template_control", {}).get("mse"),
            d_age.get(5, {}).get("offset_only", {}).get("mse"), "utility", d_support,
        )
        d_support["age_arm_losses"] = d_age
        d_support["U_ell1"], d_support["U_ell5"] = du1, du5
        d_support["P_ell1"], d_support["P_ell5"] = dp1, dp5
        contrast["D_late"] = {
            "support": d_support,
            "arm_losses": {
                "gain_ell1": d_age.get(1, {}).get("input_gain_primary", {}),
                "offset_ell1": d_age.get(1, {}).get("offset_only", {}),
                "phase_ell1": d_age.get(1, {}).get("phase_template_control", {}),
                "gain_ell5": d_age.get(5, {}).get("input_gain_primary", {}),
                "offset_ell5": d_age.get(5, {}).get("offset_only", {}),
                "phase_ell5": d_age.get(5, {}).get("phase_template_control", {}),
            },
            "contrast": difference_metric(difference_metric(du1, du5),
                                          difference_metric(dp1, dp5)),
        }
        group_result["contrasts"] = contrast

        curves = {}
        for anchor in ("early", "mid", "late"):
            ids = [cell_by_key[(anchor, f"ell{ell}")] for ell in (1, 3, 5)]
            curves[anchor] = {}
            for arm in FIT_ARMS:
                curve_support = support_for_group(
                    names, group, cells, ids, [(arm,), (arm,), (arm,)],
                )
                curve_age = age_losses(curve_support, cells, [
                    (ell, cell_id, (arm,)) for ell, cell_id in zip((1, 3, 5), ids)
                ], names)
                curves[anchor][arm] = {
                    "support": curve_support,
                    "losses_by_ell": {
                        str(ell): curve_age.get(ell, {}).get(arm, {}).get("mse")
                        for ell in (1, 3, 5)
                    },
                }
        group_result["three_age_curves"] = curves
        result[group] = group_result
    return result
def count_undefined(rows: list[Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        if row["status"] != "defined":
            reason = str(row.get("reason") or "undefined")
            counts[reason] += 1
    return dict(counts)


def aggregate_loss_records(items: list[dict[str, Any]], arms: list[str],
                           contrast_name: str, eligible_animals: list[str],
                           group: str) -> dict[str, Any]:
    by_animal: dict[str, list[dict[str, Any]]] = {animal: [] for animal in eligible_animals}
    for item in items:
        by_animal.setdefault(str(item["animal"]), []).append(item)
    animal_rows = []
    for animal in eligible_animals:
        record_rows = by_animal.get(animal, [])
        missing = [row.get("sample_id") for row in record_rows if not row.get("defined")]
        aggregate_losses: dict[str, dict[str, float | None]] = {}
        if not record_rows or missing:
            animal_rows.append({
                "animal": animal, "status": "undefined", "reason": "missing_record_support",
                "records": [row.get("sample_id") for row in record_rows],
                "missing_record_support": missing, "value": None, "arm_losses": {},
            })
            continue
        nonfinite_arms = []
        for arm in arms:
            values_mse = [row["arm_losses"][arm]["mse"] for row in record_rows]
            values_mae = [row["arm_losses"][arm].get("mae") for row in record_rows]
            if any(value is None or not math.isfinite(float(value)) for value in values_mse):
                missing.append(arm)
                if any(value is not None and not math.isfinite(float(value)) for value in values_mse):
                    nonfinite_arms.append(arm)
                continue
            mean_mae = (
                float(np.mean(values_mae))
                if all(value is not None and math.isfinite(float(value)) for value in values_mae)
                else None
            )
            aggregate_losses[arm] = {
                "mse": float(np.mean(values_mse)), "mae": mean_mae,
            }
        if missing or not aggregate_losses:
            causes = [{
                "status": "numerical_failure",
                "reason": "nonfinite_aggregate_arm_loss",
                "arm": arm,
            } for arm in nonfinite_arms]
            animal_rows.append({
                "animal": animal,
                "status": "numerical_failure" if causes else "undefined",
                "reason": "nonfinite_aggregate_arm_loss" if causes else "missing_arm_loss",
                "causes": causes,
                "records": [row.get("sample_id") for row in record_rows],
                "missing_record_support": missing,
                "value": None,
                "arm_losses": aggregate_losses,
            })
            continue
        if contrast_name == "R_late_5vs1":
            calc = ratio_result(aggregate_losses["gain_ell1"]["mse"],
                                aggregate_losses["gain_ell5"]["mse"], "freshness")
        elif contrast_name.startswith("U_") or contrast_name.startswith("P_"):
            calc = ratio_result(aggregate_losses[arms[0]]["mse"],
                                aggregate_losses[arms[1]]["mse"], "utility")
        elif contrast_name == "U1_minus_U5":
            u1 = ratio_result(aggregate_losses["gain_ell1"]["mse"],
                              aggregate_losses["offset_ell1"]["mse"], "utility")
            u5 = ratio_result(aggregate_losses["gain_ell5"]["mse"],
                              aggregate_losses["offset_ell5"]["mse"], "utility")
            calc = difference_metric(u1, u5)
        elif contrast_name == "P1_minus_P5":
            p1 = ratio_result(aggregate_losses["phase_ell1"]["mse"],
                              aggregate_losses["offset_ell1"]["mse"], "utility")
            p5 = ratio_result(aggregate_losses["phase_ell5"]["mse"],
                              aggregate_losses["offset_ell5"]["mse"], "utility")
            calc = difference_metric(p1, p5)
        elif contrast_name == "D_late":
            u1 = ratio_result(aggregate_losses["gain_ell1"]["mse"],
                              aggregate_losses["offset_ell1"]["mse"], "utility")
            u5 = ratio_result(aggregate_losses["gain_ell5"]["mse"],
                              aggregate_losses["offset_ell5"]["mse"], "utility")
            p1 = ratio_result(aggregate_losses["phase_ell1"]["mse"],
                              aggregate_losses["offset_ell1"]["mse"], "utility")
            p5 = ratio_result(aggregate_losses["phase_ell5"]["mse"],
                              aggregate_losses["offset_ell5"]["mse"], "utility")
            calc = difference_metric(difference_metric(u1, u5), difference_metric(p1, p5))
        else:
            raise AuditFailure(f"unknown animal rollup contrast: {contrast_name}")
        value = calc.get("value") if calc.get("status") == "defined" else None
        animal_rows.append({
            "animal": animal,
            "status": calc["status"],
            "reason": calc.get("reason", ""),
            "causes": calc.get("causes", []),
            "records": [row.get("sample_id") for row in record_rows],
            "value": value,
            "arm_losses": aggregate_losses,
        })
    defined = [float(row["value"]) for row in animal_rows if row["status"] == "defined"]
    positive_count = sum(value > 0 for value in defined)
    return {
        "group": group,
        "contrast": contrast_name,
        "eligible_animal_denominator": len(eligible_animals),
        "defined_n": len(defined),
        "positive_n": positive_count,
        "positive_fraction_of_fixed_eligible_denominator": (
            positive_count / len(eligible_animals) if eligible_animals else None
        ),
        "median": float(np.median(defined)) if defined else None,
        "range": [float(min(defined)), float(max(defined))] if defined else None,
        "undefined_causes": count_undefined(animal_rows),
        "animals": animal_rows,
    }


def animal_loss_curve(records: list[dict[str, Any]], eligible_animals: list[str],
                      anchor: str, arm: str, group: str) -> dict[str, Any]:
    per_animal = []
    for animal in eligible_animals:
        animal_records = [record for record in records if str(record["animal"]) == animal]
        losses = []
        reasons = []
        for record in animal_records:
            curve = record["record_contrasts"][group]["three_age_curves"][anchor][arm]
            if (curve["support"]["status"] != "scored"
                    or not all(curve["losses_by_ell"].get(str(ell)) is not None
                               for ell in (1, 3, 5))):
                reasons.append(curve["support"].get("reason", "insufficient_support"))
            else:
                losses.append(curve["losses_by_ell"])
        if not animal_records or reasons or len(losses) != len(animal_records):
            per_animal.append({
                "animal": animal,
                "status": "undefined",
                "reason": ";".join(sorted(set(reasons))) or "missing_record_support",
                "records": [record["sample_id"] for record in animal_records],
                "losses_by_ell": None,
            })
        else:
            per_animal.append({
                "animal": animal, "status": "defined", "reason": "",
                "records": [record["sample_id"] for record in animal_records],
                "losses_by_ell": {
                    str(ell): float(np.mean([item[str(ell)] for item in losses]))
                    for ell in (1, 3, 5)
                },
            })
    return {
        "group": group, "anchor": anchor, "arm": arm,
        "eligible_animal_denominator": len(eligible_animals),
        "defined_n": sum(row["status"] == "defined" for row in per_animal),
        "undefined_causes": count_undefined(per_animal),
        "animals": per_animal,
    }


def build_animal_rollups(record_summaries: list[dict[str, Any]],
                         cohort_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_anesthesia: dict[str, Any] = {}
    for anesthesia in (0, 1):
        stratum = f"AN{anesthesia}"
        eligible = sorted({
            str(row["animal"]) for row in cohort_rows
            if int(row["anesthesia"]) == anesthesia
        }, key=int)
        records = [item for item in record_summaries
                   if int(item["anesthesia"]) == anesthesia]
        group_rollups = {}
        for group in GROUPS:
            values_by_contrast: dict[str, list[dict[str, Any]]] = {}
            for record in records:
                group_data = record["record_contrasts"][group]
                contrasts = group_data["contrasts"]
                r = contrasts["R_late_5vs1"]
                r_losses = r.get("arm_losses", {})
                r_defined = (
                    r.get("status") == "scored"
                    and r_losses.get("gain_ell1", {}).get("mse") is not None
                    and r_losses.get("gain_ell5", {}).get("mse") is not None
                )
                values_by_contrast.setdefault("R_late_5vs1", []).append({
                    "sample_id": record["sample_id"], "animal": record["animal"],
                    "defined": r_defined,
                    "arm_losses": {
                        "gain_ell1": r_losses.get("gain_ell1", {"mse": None, "mae": None}),
                        "gain_ell5": r_losses.get("gain_ell5", {"mse": None, "mae": None}),
                    },
                    "reason": r.get("reason") or r.get("status"),
                })
                for ell in (1, 3, 5):
                    udata = contrasts["U_late_by_ell"][ell]
                    us = udata["support"]
                    u_defined = (us.get("status") == "scored"
                                 and udata.get("gain_loss") is not None
                                 and udata.get("offset_loss") is not None)
                    values_by_contrast.setdefault(f"U_ell{ell}", []).append({
                        "sample_id": record["sample_id"], "animal": record["animal"],
                        "defined": u_defined,
                        "arm_losses": {
                            f"gain_ell{ell}": {"mse": udata.get("gain_loss"), "mae": None},
                            f"offset_ell{ell}": {"mse": udata.get("offset_loss"), "mae": None},
                        },
                        "reason": udata.get("contrast", {}).get("reason") or us.get("reason"),
                    })
                    pdata = contrasts["P_late_by_ell"][ell]
                    ps = pdata["support"]
                    p_defined = (ps.get("status") == "scored"
                                 and pdata.get("phase_loss") is not None
                                 and pdata.get("offset_loss") is not None)
                    values_by_contrast.setdefault(f"P_ell{ell}", []).append({
                        "sample_id": record["sample_id"], "animal": record["animal"],
                        "defined": p_defined,
                        "arm_losses": {
                            f"phase_ell{ell}": {"mse": pdata.get("phase_loss"), "mae": None},
                            f"offset_ell{ell}": {"mse": pdata.get("offset_loss"), "mae": None},
                        },
                        "reason": pdata.get("contrast", {}).get("reason") or ps.get("reason"),
                    })
                for diff_name in ("U1_minus_U5", "P1_minus_P5"):
                    diff = contrasts[diff_name]
                    support = diff["support"]
                    losses = diff["arm_losses"]
                    defined = (
                        support.get("status") == "scored" and bool(losses)
                        and all(loss.get("mse") is not None for loss in losses.values())
                    )
                    values_by_contrast.setdefault(diff_name, []).append({
                        "sample_id": record["sample_id"], "animal": record["animal"],
                        "defined": defined, "arm_losses": losses,
                        "reason": diff.get("contrast", {}).get("reason") or support.get("reason"),
                    })
                ddata = contrasts["D_late"]
                ds = ddata["support"]
                d_losses = ddata["arm_losses"]
                d_defined = (
                    ds.get("status") == "scored" and bool(d_losses)
                    and all(loss.get("mse") is not None for loss in d_losses.values())
                )
                values_by_contrast.setdefault("D_late", []).append({
                    "sample_id": record["sample_id"], "animal": record["animal"],
                    "defined": d_defined, "arm_losses": d_losses,
                    "reason": ddata.get("contrast", {}).get("reason") or ds.get("reason"),
                })
            aggregate = {}
            for name, items in values_by_contrast.items():
                if name == "R_late_5vs1":
                    arms = ["gain_ell1", "gain_ell5"]
                elif name.startswith("U_") or name.startswith("P_"):
                    arms = list(items[0]["arm_losses"]) if items else []
                elif name in ("U1_minus_U5", "P1_minus_P5"):
                    arms = list(items[0]["arm_losses"]) if items else []
                elif name == "D_late":
                    arms = [
                        "gain_ell1", "offset_ell1", "phase_ell1",
                        "gain_ell5", "offset_ell5", "phase_ell5",
                    ]
                else:
                    continue
                aggregate[name] = aggregate_loss_records(items, arms, name, eligible, group)
            derived = {name: aggregate[name] for name in
                       ("U1_minus_U5", "P1_minus_P5", "D_late") if name in aggregate}
            curves = {}
            for anchor in ("early", "mid", "late"):
                curves[anchor] = {
                    arm: animal_loss_curve(records, eligible, anchor, arm, group)
                    for arm in FIT_ARMS
                }
            status_counts: Counter[str] = Counter()
            for record in records:
                for cell in record["cells"].values():
                    for score in cell["group_scores"].get(group, {}).get("arms", {}).values():
                        status_counts[str(score.get("status", "unknown"))] += 1
                for contrast in record["record_contrasts"].get(group, {}).get("contrasts", {}).values():
                    if isinstance(contrast, dict) and "status" in contrast:
                        status_counts[str(contrast["status"])] += 1
            group_rollups[group] = {
                "eligible_animals": eligible,
                "fixed_eligible_animal_denominator": len(eligible),
                "record_count": len(records),
                "loss_first_contrasts": aggregate,
                "within_animal_age_differences": derived,
                "three_age_curves": curves,
                "diagnostic_arms": [
                    "drift_nuisance_control",
                    "five_coefficient_flexibility_reference",
                ],
                "status_counts": dict(status_counts),
            }
        by_anesthesia[stratum] = {
            "eligible_animals": eligible,
            "eligible_animal_denominator": len(eligible),
            "record_count": len(records),
            "groups": group_rollups,
        }
    return {
        "schema": "toyoshima_e5_animal_rollup_v1",
        "aggregation_order": "record/channel losses -> repeated-record animal mean on loss scale -> ratio/contrast -> descriptive distribution",
        "by_anesthesia": by_anesthesia,
        "population_inference": "No p-values, biological confidence intervals, population equivalence, or global acceptance.",
        "anesthesia_key_overwrite_avoided": True,
        "cohort_scope": {
            "label": "primary20_full_cohort",
            "sample_ids": [str(row["sample_id"]) for row in cohort_rows],
            "record_count": len(cohort_rows),
            "cell_count": len(cohort_rows) * 11,
            "not_for_cohort_inference": False,
        },
    }
def fit_design_for_arm(arm: str, models: Mapping[str, Any],
                       known: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    if arm == "phase_template_control":
        if not models["phase_valid"]:
            return None, None
        return models["phase_base"], models["phase_component"][:, None]
    if not models["input_valid"]:
        return None, None
    if arm == "offset_only":
        return models["input_base"], None
    if arm == "input_gain_primary":
        return models["input_base"], models["input_component"][:, None]
    if arm == "drift_nuisance_control":
        return models["input_base"], known[:, 0:1]
    if arm == "five_coefficient_flexibility_reference":
        return models["input_base"], known[:, 1:6]
    raise AuditFailure(f"unknown calibration arm {arm}")


def independent_refit(y: np.ndarray, known: np.ndarray, models: Mapping[str, Any],
                      frames: np.ndarray, arm: str) -> dict[str, Any]:
    base_full, columns_full = fit_design_for_arm(arm, models, known)
    if base_full is None:
        return {
            "status": "unsupported_source",
            "reason": "unsupported_source",
            "n_calibration": 0,
            "source_supported": False,
        }
    y_cal = y[frames]
    base = base_full[frames]
    columns = None if columns_full is None else columns_full[frames]
    valid = np.isfinite(y_cal) & np.isfinite(base)
    if columns is not None:
        valid &= np.isfinite(columns).all(axis=1)
        columns = columns[valid]
    residual = y_cal[valid] - base[valid]
    fit = standardized_ridge_lstsq(
        residual,
        np.empty((int(valid.sum()), 0), dtype=np.float64) if columns is None else columns,
        alpha=0.001,
        minimum_rows=100,
        row_weights=np.ones(int(valid.sum()), dtype=np.float64),
    )
    fit["source_supported"] = True
    fit["valid_mask"] = valid
    fit["base_valid"] = base[valid]
    fit["columns_valid"] = columns
    return fit


def expected_raw_fit_status(independent: Mapping[str, Any]) -> tuple[str, str]:
    status = independent.get("status")
    if status == "fitted":
        return "fitted", ""
    if status == "unsupported_source":
        return "unestimable", "unsupported_source"
    reason_map = {
        "insufficient_calibration": "below_minimum_calibration_support",
        "zero_variance": "centered_component_population_sd_at_or_below_numeric_threshold",
        "rank_failure": "rank_deficient_calibration_design",
        "numerical_failure": "nonfinite_calibration_solution",
    }
    return "unestimable", reason_map.get(str(status), str(independent.get("reason", "unestimable")))


def fit_parameter_prediction(base: np.ndarray, columns: np.ndarray | None,
                             fit: Mapping[str, Any]) -> np.ndarray:
    if fit.get("status") != "fitted":
        return np.full(np.asarray(base).shape, np.nan, dtype=np.float64)
    intercept = float(fit["intercept_centered"])
    prediction = np.asarray(base, dtype=np.float64) + intercept
    if columns is not None and fit.get("theta_standardized"):
        x = np.asarray(columns, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        means = np.asarray(fit["mean_x"], dtype=np.float64)
        scales = np.asarray(fit["sd_x"], dtype=np.float64)
        theta = np.asarray(fit["theta_standardized"], dtype=np.float64)
        prediction = prediction + ((x - means) / scales) @ theta
    return prediction


def compare_selected_fit(audit: AuditLog, label: str,
                         saved: Mapping[str, Any], independent: Mapping[str, Any],
                         arm: str, input_beta: np.ndarray | None,
                         cal_y: np.ndarray, cal_known: np.ndarray,
                         models: Mapping[str, Any]) -> tuple[str, bool]:
    if independent.get("status") == "unsupported_source":
        expected_status, expected_reason = "unestimable", "unsupported_source"
    else:
        expected_status, expected_reason = expected_raw_fit_status(independent)
    audit.exact(label + ".raw_status", saved.get("status"), expected_status)
    if expected_reason != "unsupported_source":
        audit.exact(label + ".reason", saved.get("reason", ""), expected_reason)
    audit.exact(label + ".n_calibration",
                int(saved.get("n_calibration", -1)),
                int(independent.get("n_calibration", 0)))
    if expected_status != "fitted":
        for field in ("mean_x", "sd_x", "sd_threshold", "rank", "rank_tolerance",
                      "condition_standardized"):
            if field in independent and field in saved:
                audit.numeric(label + "." + field, saved[field], independent[field],
                              category="parameters_predictions")
        return str(independent.get("status")), False

    labels = {
        "offset_only": "offset",
        "input_gain_primary": "input_component_gain",
        "drift_nuisance_control": "drift_correction",
        "phase_template_control": "phase_template_gain",
        "five_coefficient_flexibility_reference": "full_input_shape_correction",
    }
    audit.exact(label + ".estimand_component", saved.get("estimand_component"), labels[arm])
    audit.numeric(label + ".alpha", saved.get("alpha"), 0.001,
                  category="parameters_predictions")
    audit.exact(label + ".rank", saved.get("rank"), independent.get("rank"))
    if arm == "offset_only":
        # The producer's intercept-only schema omits slope-only diagnostics;
        # its three explicitly empty feature vectors remain exact invariants.
        for field in ("mean_x", "sd_x", "theta_standardized"):
            audit.exact(label + "." + field, saved.get(field), [])
        for field in ("sd_threshold", "raw_correction", "rank_tolerance"):
            audit.exact(label + "." + field + "_absent", field in saved, False)
        numeric_fields = (
            "intercept_centered", "intercept_original", "condition_standardized",
        )
    else:
        numeric_fields = (
            "mean_x", "sd_x", "sd_threshold", "theta_standardized",
            "raw_correction", "intercept_centered", "intercept_original",
            "rank_tolerance", "condition_standardized",
        )
    for field in numeric_fields:
        if field in independent:
            audit.numeric(label + "." + field, saved.get(field), independent[field],
                          category="parameters_predictions")
    raw = np.asarray(independent.get("raw_correction", []), dtype=np.float64)
    if arm == "input_gain_primary" and raw.size == 1:
        audit.numeric(label + ".delta_g", saved.get("delta_g"), float(raw[0]),
                      category="parameters_predictions")
        audit.numeric(label + ".effective_gain_g", saved.get("effective_gain_g"),
                      float(1.0 + raw[0]), category="parameters_predictions")
    elif arm == "phase_template_control" and raw.size == 1:
        audit.numeric(label + ".delta_p", saved.get("delta_p"), float(raw[0]),
                      category="parameters_predictions")
        audit.numeric(label + ".effective_gain_p", saved.get("effective_gain_p"),
                      float(1.0 + raw[0]), category="parameters_predictions")
    elif arm == "drift_nuisance_control" and raw.size == 1:
        audit.numeric(label + ".delta_d", saved.get("delta_d"), float(raw[0]),
                      category="parameters_predictions")
    elif arm == "five_coefficient_flexibility_reference" and input_beta is not None:
        audit.numeric(label + ".delta_beta", saved.get("delta_beta"), raw,
                      category="parameters_predictions")
        audit.numeric(label + ".beta_target", saved.get("beta_target"),
                      input_beta[1:6] + raw, category="parameters_predictions")

    # Compare independent and serialized-parameter calibration predictions on the
    # actual nonzero-mean calibration rows; no synthetic response is introduced.
    base_valid = np.asarray(independent["base_valid"], dtype=np.float64)
    columns_valid = independent.get("columns_valid")
    if columns_valid is not None:
        columns_valid = np.asarray(columns_valid, dtype=np.float64)
    saved_prediction = fit_parameter_prediction(base_valid, columns_valid, saved)
    independent_prediction = apply_standardized_correction(
        base_valid,
        np.empty((len(base_valid), 0)) if columns_valid is None else columns_valid,
        independent,
    )
    audit.numeric(label + ".calibration_predictions",
                  saved_prediction, independent_prediction,
                  category="parameters_predictions")
    return "fitted", True


def audit_selected_refits(audit: AuditLog, plan: Mapping[str, Any],
                          meta: Mapping[str, Any], row: Mapping[str, Any],
                          names: list[str], normalized: np.ndarray, known: np.ndarray,
                          source_arrays: Mapping[str, np.ndarray],
                          geometry: Mapping[str, Any]) -> dict[str, Any]:
    sid = str(row["sample_id"])
    selected = [case for case in plan["independent_refit_cases"]
                if str(case["sample_id"]) == sid]
    if not selected:
        return {"selected_channels": [], "attempts": 0, "successful_fits": 0,
                "unsupported": 0, "absent_labels": 0, "fit_results": []}
    result = {"selected_channels": [], "attempts": 0, "successful_fits": 0,
              "unsupported": 0, "absent_labels": 0, "fit_results": []}
    fit_map = meta.get("calibration_fits", {})
    for case in selected:
        for neuron in case["literal_neurons"]:
            present = neuron in names
            expected_presence = case.get("expected_literal_label_presence", {}).get(neuron)
            if expected_presence:
                audit.exact(f"selected.{sid}.{neuron}.metadata_presence",
                            present, expected_presence == "present")
            state = {"neuron": neuron, "label_present": present, "blocks": []}
            if not present:
                state["status"] = "absent_label"
                result["absent_labels"] += 1
                result["fit_results"].append(state)
                result["selected_channels"].append(neuron)
                continue
            channel = names.index(neuron)
            state["status"] = "selected_present"
            models = source_models(source_arrays, channel, known)
            for cycles in geometry["unique_calibrations"]:
                key = f"{cycles[0]}:{cycles[1]}"
                block = fit_map.get(key)
                if not isinstance(block, dict):
                    audit.check(f"selected.{sid}.{neuron}.{key}.block_present", False)
                    continue
                channel_block = block.get("channels", {}).get(neuron)
                audit.check(f"selected.{sid}.{neuron}.{key}.channel_fit_present",
                            isinstance(channel_block, dict))
                if not isinstance(channel_block, dict):
                    continue
                frames = np.arange(cycle_boundary(row, cycles[0]),
                                   cycle_boundary(row, cycles[1]), dtype=np.int64)
                arm_states = {}
                for arm in FIT_ARMS:
                    saved = channel_block.get(arm, {})
                    independent = independent_refit(
                        normalized[:, channel], known, models, frames, arm,
                    )
                    fit_label = f"selected.{sid}.{neuron}.{key}.{arm}"
                    state_name, fitted = compare_selected_fit(
                        audit, fit_label, saved, independent, arm,
                        models["input_beta"] if models["input_valid"] else None,
                        normalized[frames, channel], known[frames], models,
                    )
                    arm_states[arm] = state_name
                    result["attempts"] += 1
                    if fitted:
                        result["successful_fits"] += 1
                    elif independent.get("status") == "unsupported_source":
                        result["unsupported"] += 1
                state["blocks"].append({
                    "calibration_key": key,
                    "provenance": block.get("provenance"),
                    "arm_statuses": arm_states,
                })
            result["fit_results"].append(state)
            result["selected_channels"].append(neuron)
    return result
def audit_target(audit: AuditLog, sid: str, target_index: int,
                 target_geometry: Mapping[str, Any], meta: Mapping[str, Any],
                 arrays: Mapping[str, np.ndarray], names: list[str],
                 normalized: np.ndarray, known: np.ndarray,
                 source_arrays: Mapping[str, np.ndarray],
                 legacy_arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    anchor = str(target_geometry["anchor"])
    prefix = f"target_{target_index:02d}_"
    frames = np.arange(*target_geometry["assessment_frames"], dtype=np.int64)
    truth = normalized[frames]
    valid_truth = np.isfinite(truth)
    features = known[frames]
    expected_prediction = np.full((len(frames), len(names)), np.nan, dtype=np.float64)
    origin = "computed_from_frozen_source"
    legacy_key = None
    if anchor == "late":
        origin = "legacy_exact_far_baseline"
        legacy_key = "pred_early_far"
        old = np.asarray(legacy_arrays[legacy_key], dtype=np.float64)
        if old.ndim != 3 or old.shape[0] != 6 or old.shape[1:] != expected_prediction.shape:
            audit.check(f"{sid}.{anchor}.legacy_baseline_shape", False,
                        {"shape": old.shape, "expected": expected_prediction.shape})
        else:
            expected_prediction = old[0].copy()
    else:
        for channel in range(len(names)):
            model = source_models(source_arrays, channel, known)
            if model["input_valid"]:
                expected_prediction[:, channel] = model["input_base"][frames]

    actual_frames = np.asarray(arrays[prefix + "frames"])
    actual_truth = np.asarray(arrays[prefix + "truth"], dtype=np.float64)
    actual_valid = np.asarray(arrays[prefix + "valid_truth"], dtype=bool)
    actual_known = np.asarray(arrays[prefix + "known"], dtype=np.float64)
    actual_prediction = np.asarray(arrays[prefix + "shared_input_only_prediction"], dtype=np.float64)
    actual_finite = np.asarray(arrays[prefix + "prediction_finite"], dtype=bool)
    audit.numeric(f"{sid}.{anchor}.frames", actual_frames, frames, category="known_truth")
    audit.numeric(f"{sid}.{anchor}.truth", actual_truth, truth, category="known_truth")
    audit.check(f"{sid}.{anchor}.valid_truth_mask",
                np.array_equal(actual_valid, valid_truth))
    audit.numeric(f"{sid}.{anchor}.known", actual_known, features, category="known_truth")
    audit.numeric(f"{sid}.{anchor}.shared_prediction",
                  actual_prediction, expected_prediction, category="parameters_predictions")
    audit.check(f"{sid}.{anchor}.prediction_finite_mask",
                np.array_equal(actual_finite, np.isfinite(actual_prediction)))
    if legacy_key is not None:
        audit.numeric(f"{sid}.{anchor}.legacy_old_prediction",
                      actual_prediction, np.asarray(legacy_arrays[legacy_key])[0],
                      category="parameters_predictions")

    channel_summary = {}
    channel_scores = {}
    for channel, name in enumerate(names):
        source_fit = {
            "status": "fitted" if np.isfinite(source_arrays["src_input_beta"][channel]).all()
                      and np.isfinite(source_arrays["src_input_intercept"][channel]) else "unestimable",
            "reason": "" if np.isfinite(source_arrays["src_input_beta"][channel]).all()
                      and np.isfinite(source_arrays["src_input_intercept"][channel]) else "unsupported_source",
        }
        score = expected_score(expected_prediction[:, channel], truth[:, channel], source_fit)
        channel_summary[name] = {
            "status": score["status"], "reason": score["reason"],
            "valid_frames": score["valid_frames"],
            "mse": score["mse"], "mae": score["mae"],
        }
        channel_scores[name] = {"shared_input_only": score}
    group_scores = channel_group_scores(names, channel_scores, ("shared_input_only",))
    summary = {
        "target_key": target_geometry["target_key"],
        "anchor": anchor,
        "assessment_cycles": list(target_geometry["assessment_cycles"]),
        "assessment_frames": list(target_geometry["assessment_frames"]),
        "prediction_origin": origin,
        "legacy_prediction_key": legacy_key,
        "per_channel": channel_summary,
        "group_scores": group_scores,
        "valid_truth_frame_counts": {
            name: int(valid_truth[:, channel].sum()) for channel, name in enumerate(names)
        },
        "unsupported_expected_nan_predictions": int(np.isnan(expected_prediction).sum()),
    }
    stored = meta["targets"][anchor]
    audit.tree(f"{sid}.{anchor}.target_metadata", stored, jsonable(summary))
    return summary


def audit_cell(audit: AuditLog, sid: str, cell_index: int,
               geometry_cell: Mapping[str, Any], meta: Mapping[str, Any],
               arrays: Mapping[str, np.ndarray], names: list[str],
               normalized: np.ndarray, known: np.ndarray,
               source_arrays: Mapping[str, np.ndarray],
               legacy_arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    prefix = f"cell_{cell_index:02d}_"
    frames = np.arange(*geometry_cell["assessment_frames"], dtype=np.int64)
    truth = normalized[frames]
    valid_truth = np.isfinite(truth)
    features = known[frames]
    expected_predictions = np.full((len(FIT_ARMS), len(frames), len(names)),
                                   np.nan, dtype=np.float64)
    expected_fit_statuses: dict[str, dict[str, Any]] = {}
    expected_scores: dict[str, dict[str, Any]] = {}
    fit_map = meta.get("calibration_fits", {})
    cycles = geometry_cell["calibration_cycles"]
    key = f"{cycles[0]}:{cycles[1]}"
    block = fit_map.get(key)
    audit.check(f"{sid}.{geometry_cell['cell_id']}.calibration_block_present",
                isinstance(block, dict))
    if not isinstance(block, dict):
        block = {"channels": {}}
    audit.exact(f"{sid}.{geometry_cell['cell_id']}.calibration_cycles",
                block.get("calibration_cycles"), list(cycles))
    audit.exact(f"{sid}.{geometry_cell['cell_id']}.calibration_frames",
                block.get("calibration_frames"), list(geometry_cell["calibration_frames"]))
    channel_reports = {}
    channel_scores = {}
    for channel, name in enumerate(names):
        fit_set = block.get("channels", {}).get(name, {})
        model = source_models(source_arrays, channel, known)
        fit_statuses: dict[str, Any] = {}
        scores: dict[str, Any] = {}
        for arm_index, arm in enumerate(FIT_ARMS):
            fit = fit_set.get(arm, {"status": "unestimable", "reason": "unsupported_source",
                                    "n_calibration": 0})
            public_status, reason = public_fit_status(fit)
            fit_statuses[arm] = {
                "status": public_status,
                "reason": reason,
                "legacy_fit_status": fit.get("status"),
                "calibration_frames": int(fit.get("n_calibration", 0)),
            }
            base, columns = fit_design_for_arm(arm, model, known)
            if fit.get("status") == "fitted" and base is not None:
                columns_at_frames = None if columns is None else columns[frames]
                expected_predictions[arm_index, :, channel] = fit_parameter_prediction(
                    base[frames], columns_at_frames, fit,
                )
            elif fit.get("status") == "fitted" and base is None:
                audit.check(f"{sid}.{geometry_cell['cell_id']}.{name}.{arm}.source_for_fitted_arm",
                            False, "serialized fitted arm has no finite source component")
            scores[arm] = expected_score(
                expected_predictions[arm_index, :, channel], truth[:, channel], fit,
            )
        expected_fit_statuses[name] = fit_statuses
        expected_scores[name] = scores
        channel_reports[name] = {"fit_statuses": fit_statuses, "scores": scores}
        channel_scores[name] = scores

    actual_frames = np.asarray(arrays[prefix + "frames"])
    actual_truth = np.asarray(arrays[prefix + "truth"], dtype=np.float64)
    actual_valid = np.asarray(arrays[prefix + "valid_truth"], dtype=bool)
    actual_known = np.asarray(arrays[prefix + "known"], dtype=np.float64)
    actual_predictions = np.asarray(arrays[prefix + "predictions"], dtype=np.float64)
    actual_prediction_finite = np.asarray(arrays[prefix + "prediction_finite"], dtype=bool)
    actual_scorable = np.asarray(arrays[prefix + "scorable_mask"], dtype=bool)
    expected_scorable = np.broadcast_to(valid_truth[None, :, :], expected_predictions.shape)
    audit.numeric(f"{sid}.{geometry_cell['cell_id']}.frames",
                  actual_frames, frames, category="known_truth")
    audit.numeric(f"{sid}.{geometry_cell['cell_id']}.truth",
                  actual_truth, truth, category="known_truth")
    audit.check(f"{sid}.{geometry_cell['cell_id']}.valid_truth_mask",
                np.array_equal(actual_valid, valid_truth))
    audit.numeric(f"{sid}.{geometry_cell['cell_id']}.known",
                  actual_known, features, category="known_truth")
    audit.numeric(f"{sid}.{geometry_cell['cell_id']}.predictions",
                  actual_predictions, expected_predictions,
                  category="parameters_predictions")
    audit.check(f"{sid}.{geometry_cell['cell_id']}.prediction_finite_mask",
                np.array_equal(actual_prediction_finite, np.isfinite(actual_predictions)))
    audit.check(f"{sid}.{geometry_cell['cell_id']}.scorable_mask",
                np.array_equal(actual_scorable, expected_scorable))

    expected_origin = "computed_after_freeze"
    expected_legacy_key = None
    if geometry_cell["anchor"] == "late" and geometry_cell["calibration_name"] in ("onset_bridge", "ell1"):
        expected_origin = "legacy_exact_far_bridge"
        expected_legacy_key = (
            "pred_early_far" if geometry_cell["calibration_name"] == "onset_bridge"
            else "pred_recent_far"
        )
        old_bridge = np.asarray(legacy_arrays[expected_legacy_key], dtype=np.float64)
        if old_bridge.shape == (6, len(frames), len(names)):
            audit.numeric(f"{sid}.{geometry_cell['cell_id']}.old_bridge_exact",
                          actual_predictions, old_bridge[1:],
                          category="parameters_predictions")
        else:
            audit.check(f"{sid}.{geometry_cell['cell_id']}.old_bridge_shape",
                        False, {"shape": old_bridge.shape, "expected": [6, len(frames), len(names)]})
    stored_cell = meta["cells"][cell_index]
    audit.exact(f"{sid}.{geometry_cell['cell_id']}.prediction_origin",
                stored_cell.get("prediction_origin"), expected_origin)
    audit.exact(f"{sid}.{geometry_cell['cell_id']}.legacy_prediction_key",
                stored_cell.get("legacy_prediction_key"), expected_legacy_key)
    audit.tree(f"{sid}.{geometry_cell['cell_id']}.per_channel",
               stored_cell.get("per_channel"), jsonable(channel_reports))
    audit.tree(f"{sid}.{geometry_cell['cell_id']}.channel_scores",
               stored_cell.get("channel_scores"), jsonable(channel_scores))
    group_scores = channel_group_scores(names, channel_scores, FIT_ARMS)
    audit.tree(f"{sid}.{geometry_cell['cell_id']}.group_scores",
               stored_cell.get("group_scores"), jsonable(group_scores))
    valid_counts = {name: int(valid_truth[:, channel].sum())
                    for channel, name in enumerate(names)}
    audit.tree(f"{sid}.{geometry_cell['cell_id']}.valid_truth_frame_counts",
               stored_cell.get("valid_truth_frame_counts"), valid_counts)
    audit.exact(f"{sid}.{geometry_cell['cell_id']}.unsupported_nan_count",
                stored_cell.get("unsupported_expected_nan_predictions"),
                int(np.isnan(expected_predictions).sum()))
    return {
        "report": stored_cell,
        "cell_id": geometry_cell["cell_id"],
        "anchor": geometry_cell["anchor"],
        "calibration_name": geometry_cell["calibration_name"],
        "calibration_cycles": list(geometry_cell["calibration_cycles"]),
        "assessment_cycles": list(geometry_cell["assessment_cycles"]),
        "prediction_origin": expected_origin,
        "group_scores": group_scores,
        "scores": expected_scores,
        "fit_statuses": expected_fit_statuses,
        "channel_scores": channel_scores,
        "frames": frames,
        "truth": truth,
        "valid_truth": valid_truth,
        "known": features,
        "predictions": expected_predictions,
    }
def legacy_bridge_report(audit: AuditLog, sid: str, old_arrays: Mapping[str, np.ndarray],
                         normalized: np.ndarray, known: np.ndarray,
                         late_frames: np.ndarray, names: list[str]) -> dict[str, Any]:
    expected_truth = normalized[late_frames]
    expected_known = known[late_frames]
    old_truth = np.asarray(old_arrays["truth_far"], dtype=np.float64)
    old_known = np.asarray(old_arrays["known_far"], dtype=np.float64)
    audit.numeric(f"{sid}.legacy_far.truth_reconstruction", old_truth, expected_truth,
                  category="known_truth")
    audit.numeric(f"{sid}.legacy_far.known_reconstruction", old_known, expected_known,
                  category="known_truth")
    audit.check(f"{sid}.legacy_far.frame_indices",
                np.array_equal(np.asarray(old_arrays["far_frames"]), late_frames))
    valid_truth = np.asarray(old_arrays["valid_far"], dtype=bool)
    valid_known = np.asarray(old_arrays["valid_known_far"], dtype=bool)
    if valid_truth.ndim != 2 or valid_truth.shape != expected_truth.shape:
        audit.check(f"{sid}.legacy_far.valid_truth_shape", False,
                    {"actual": valid_truth.shape, "expected": expected_truth.shape})
        return {"status": "unavailable_invalid_old_mask_shape"}
    if valid_known.ndim == 1 and valid_known.shape[0] == len(late_frames):
        known_mask = np.broadcast_to(valid_known[:, None], valid_truth.shape)
    elif valid_known.ndim == 2 and valid_known.shape == valid_truth.shape:
        known_mask = valid_known
    else:
        audit.check(f"{sid}.legacy_far.valid_known_shape", False,
                    {"actual": valid_known.shape, "truth_shape": valid_truth.shape})
        return {"status": "unavailable_invalid_old_mask_shape"}
    old_base_mask = valid_truth & known_mask
    early = np.asarray(old_arrays["pred_early_far"], dtype=np.float64)
    recent = np.asarray(old_arrays["pred_recent_far"], dtype=np.float64)
    if early.shape != (6, len(late_frames), len(names)) or recent.shape != early.shape:
        audit.check(f"{sid}.legacy_far.bridge_shapes", False,
                    {"early": early.shape, "recent": recent.shape})
        return {"status": "unavailable_invalid_old_prediction_shape"}
    contrasts = {
        "R_late_5vs1": ([2], [2]),
        "U1_minus_U5": ([1, 2], [1, 2]),
        "P1_minus_P5": ([1, 4], [1, 4]),
        "D_late": ([1, 2, 4], [1, 2, 4]),
    }
    metric_results: dict[str, Any] = {}
    mask_counts: dict[str, dict[str, int]] = {}
    for metric, (early_indices, recent_indices) in contrasts.items():
        mask = old_base_mask.copy()
        for arm_index in early_indices:
            mask &= np.isfinite(early[arm_index])
        for arm_index in recent_indices:
            mask &= np.isfinite(recent[arm_index])
        mask_counts[metric] = {
            name: int(mask[:, channel].sum()) for channel, name in enumerate(names)
        }
        channel_losses: dict[str, Any] = {}
        for channel, name in enumerate(names):
            if not mask[:, channel].any():
                channel_losses[name] = {"status": "undefined_support", "n_frames": 0}
                continue
            truth = expected_truth[:, channel]
            early_losses = {
                index: loss_on_mask(truth, early[index, :, channel], mask[:, channel])
                for index in early_indices
            }
            recent_losses = {
                index: loss_on_mask(truth, recent[index, :, channel], mask[:, channel])
                for index in recent_indices
            }
            channel_losses[name] = {
                "status": "scored",
                "n_frames": int(mask[:, channel].sum()),
                "early_arm_losses": early_losses,
                "recent_arm_losses": recent_losses,
            }
        metric_results[metric] = channel_losses
    return {
        "status": "reconstructed",
        "mask_definition": "old valid_far AND old valid_known_far AND all members of the named old paired comparison finite, independently per channel",
        "new_metrics_are_not_compared_to_these_values": True,
        "old_g2_base_mask_frames_by_channel": {
            name: int(old_base_mask[:, channel].sum()) for channel, name in enumerate(names)
        },
        "paired_mask_frames_by_channel": mask_counts,
        "per_channel_old_bridge_losses": metric_results,
    }


def compare_source_status(audit: AuditLog, sid: str, names: list[str],
                          old_meta: Mapping[str, Any], new_meta: Mapping[str, Any]) -> None:
    channels = old_meta.get("channels", [])
    old_by_name = {str(item.get("literal_neuron")): item for item in channels}
    stored = new_meta.get("source_support", {})
    for name in names:
        old_channel = old_by_name.get(name, {})
        source = old_channel.get("source", {})
        expected = {
            key: source.get(key)
            for key in (
                "input_source_status", "input_source_reason",
                "phase_source_status", "phase_source_reason",
                "joint_source_status", "joint_source_reason", "donors",
            )
        }
        audit.tree(f"{sid}.source_status.{name}", stored.get(name), expected)
def compare_archived_source_array(audit: AuditLog, sid: str, name: str,
                                  actual: np.ndarray, expected: np.ndarray) -> None:
    exact = np.array_equal(np.asarray(actual), np.asarray(expected), equal_nan=True)
    audit.check(f"{sid}.source_arrays.{name}.unchanged_exactly", exact,
                None if exact else {"actual_shape": np.shape(actual),
                                    "expected_shape": np.shape(expected)})


def verify_window_record(audit: AuditLog, sid: str, geometry: Mapping[str, Any],
                         planned: Mapping[str, Any]) -> None:
    audit.exact(f"{sid}.window.N", geometry["N"], int(planned["N"]))
    audit.tree(f"{sid}.window.anchors", geometry["anchors"], planned["anchors"])
    planned_cells = {str(item["cell_id"]): item for item in planned.get("cells", [])}
    actual_cells = {str(item["cell_id"]): item for item in geometry["cells"]}
    audit.exact(f"{sid}.window.cell_ids", sorted(actual_cells), sorted(planned_cells))
    for cell_id, cell in actual_cells.items():
        reference = planned_cells.get(cell_id)
        if reference is None:
            continue
        for field in ("calibration_cycles", "assessment_cycles",
                      "calibration_frames", "assessment_frames"):
            audit.exact(f"{sid}.window.{cell_id}.{field}",
                        list(cell[field]), reference.get(field))
    audit.exact(f"{sid}.window.unique_cells", len(geometry["cells"]), 11)
    audit.exact(f"{sid}.window.unique_calibrations",
                len(geometry["unique_calibrations"]),
                len({tuple(cell["calibration_cycles"]) for cell in geometry["cells"]}))
    expected_alias = [{
        "alias_cell_id": f"{sid}|early|ell5",
        "canonical_cell_id": f"{sid}|early|onset_bridge",
    }]
    actual_alias = [{
        "alias_cell_id": item["alias_cell_id"],
        "canonical_cell_id": item["canonical_cell_id"],
    } for item in geometry["aliases"]]
    audit.tree(f"{sid}.window.logical_alias", actual_alias, expected_alias)


def audit_record(audit: AuditLog, run_root: Path, record_entry: Mapping[str, Any],
                 row: Mapping[str, Any], planned: Mapping[str, Any],
                 window_record: Mapping[str, Any], source_protocol: Mapping[str, Any],
                 input_members: Mapping[str, Any], case_by_id: Mapping[str, Any],
                 input_archive: ReadOnlyTar, evidence_archive: ReadOnlyTar,
                 independent_plan: Mapping[str, Any],
                 record_reader: RecordArchiveReader | None = None) -> dict[str, Any]:
    sid = str(row["sample_id"])
    base = f"record_{sid}"
    if record_reader is None:
        arrays_path = safe_run_file(run_root, str(record_entry["arrays_path"]))
        metadata_path = safe_run_file(run_root, str(record_entry["metadata_path"]))
        arrays_bytes = arrays_path.read_bytes()
        metadata_bytes = metadata_path.read_bytes()
    else:
        arrays_bytes = record_reader.bytes(
            str(record_entry["arrays_path"]), record_entry.get("arrays_bytes"),
            record_entry.get("arrays_sha256"), audit, base + ".arrays_archive",
        )
        metadata_bytes = record_reader.bytes(
            str(record_entry["metadata_path"]), record_entry.get("metadata_bytes"),
            record_entry.get("metadata_sha256"), audit, base + ".metadata_archive",
        )
    audit.exact(base + ".arrays_bytes", len(arrays_bytes), record_entry.get("arrays_bytes"))
    audit.exact(base + ".arrays_sha256", sha256_bytes(arrays_bytes), record_entry.get("arrays_sha256"))
    audit.exact(base + ".metadata_bytes", len(metadata_bytes), record_entry.get("metadata_bytes"))
    audit.exact(base + ".metadata_sha256", sha256_bytes(metadata_bytes), record_entry.get("metadata_sha256"))
    meta = json.loads(metadata_bytes.decode("utf-8"))
    arrays = load_npz(arrays_bytes)
    audit.exact(base + ".schema", meta.get("schema"), "toyoshima_e5_record_evidence_v1")
    audit.exact(base + ".sample_id", str(meta.get("sample_id")), sid)
    audit.exact(base + ".animal", str(meta.get("animal")), str(row["animal"]))
    audit.exact(base + ".anesthesia", int(meta.get("anesthesia", -1)), int(row["anesthesia"]))
    audit.exact(base + ".frames", int(meta.get("frames", -1)), int(row["frames"]))
    audit.exact(base + ".N", int(meta.get("N", -1)), cycle_count(row))
    for field in ("fps", "first_frame", "half_period_frames"):
        audit.numeric(base + "." + field, meta.get(field), float(row[field]),
                      category="known_truth")

    input_snapshot_member = f"source/dataset/record_{sid}.npz"
    cache_member = f"source/training_cache/record_{sid}.npz"
    snapshot_bytes = read_archive_member_checked(
        input_archive, input_snapshot_member, input_members, audit,
        base + ".source_snapshot",
    )
    cache_bytes = read_archive_member_checked(
        input_archive, cache_member, input_members, audit,
        base + ".training_cache",
    )
    snapshot = load_npz(snapshot_bytes)
    cache = load_npz(cache_bytes)
    calcium = np.asarray(snapshot["calcium"], dtype=np.float64)
    snapshot_names = snapshot["names"].astype(str).tolist()
    cache_names = cache["names"].astype(str).tolist()
    names = arrays["names"].astype(str).tolist()
    audit.check(base + ".literal_names_equal",
                names == snapshot_names == cache_names)
    audit.exact(base + ".unique_literal_names", len(names), len(set(names)))
    audit.check(base + ".snapshot_shape",
                calcium.shape == (int(row["frames"]), len(names)),
                {"shape": calcium.shape, "expected": [int(row["frames"]), len(names)]})
    audit.tree(base + ".metadata_names", meta.get("names"), names)
    expected_means, expected_scales, prefix_stop = prefix_normalization(
        calcium, row, source_protocol,
    )
    cache_means = np.asarray(cache["calibration_mean"], dtype=np.float64)
    cache_scales = np.asarray(cache["calibration_scale"], dtype=np.float64)
    audit.numeric(base + ".prefix_mean", cache_means, expected_means, category="known_truth")
    audit.numeric(base + ".prefix_scale", cache_scales, expected_scales, category="known_truth")
    output_means = np.asarray(arrays["calibration_mean"], dtype=np.float64)
    output_scales = np.asarray(arrays["calibration_scale"], dtype=np.float64)
    compare_archived_source_array(audit, sid, "calibration_mean", output_means, cache_means)
    compare_archived_source_array(audit, sid, "calibration_scale", output_scales, cache_scales)
    normalized = normalize_calcium(calcium, cache_means, cache_scales)
    known = native_features(row, source_protocol)
    audit.check(base + ".native_feature_shape", known.shape == (int(row["frames"]), 17))
    audit.exact(base + ".prefix_stop", prefix_stop,
                min(int(math.floor(float(row["first_frame"]))) - 1,
                    int(math.floor(60.0 * float(row["fps"])))) )

    case = case_by_id.get(sid)
    audit.check(base + ".old_case_index_present", isinstance(case, dict))
    if not isinstance(case, dict):
        raise AuditFailure(f"legacy primary20 source case missing for sample {sid}")
    old_npz_bytes = evidence_archive.bytes(str(case["arrays_path"]))
    old_meta_bytes = evidence_archive.bytes(str(case["metadata_path"]))
    audit.exact(base + ".old_npz_bytes", len(old_npz_bytes), case["arrays_bytes"])
    audit.exact(base + ".old_npz_sha256", sha256_bytes(old_npz_bytes), case["arrays_sha256"])
    audit.exact(base + ".old_json_bytes", len(old_meta_bytes), case["metadata_bytes"])
    audit.exact(base + ".old_json_sha256", sha256_bytes(old_meta_bytes), case["metadata_sha256"])
    old_arrays = load_npz(old_npz_bytes)
    old_meta = json.loads(old_meta_bytes.decode("utf-8"))
    source_keys = (
        "src_input_beta", "src_input_scale", "src_input_intercept",
        "src_phase_beta", "src_phase_scale", "src_phase_intercept",
        "src_joint_beta", "src_joint_scale", "src_joint_intercept",
    )
    source_arrays = {}
    for key in source_keys:
        source_arrays[key] = np.asarray(old_arrays[key], dtype=np.float64)
        compare_archived_source_array(audit, sid, key, arrays[key], source_arrays[key])
    audit.exact(base + ".source_input_beta_shape",
                source_arrays["src_input_beta"].shape, (len(names), 6))
    audit.exact(base + ".source_phase_beta_shape",
                source_arrays["src_phase_beta"].shape, (len(names), 7))
    audit.exact(base + ".source_joint_beta_shape",
                source_arrays["src_joint_beta"].shape, (len(names), 12))
    compare_source_status(audit, sid, names, old_meta, meta)

    geometry = record_geometry(row)
    verify_window_record(audit, sid, geometry, window_record)
    calibration_status_counts = audit_all_calibration_statuses(
        audit, sid, meta, names, normalized, known, source_arrays, row, geometry,
    )
    expected_cell_ids = [cell["cell_id"] for cell in geometry["cells"]]
    actual_cell_ids = [str(cell.get("cell_id")) for cell in meta.get("cells", [])]
    audit.exact(base + ".cell_count", len(actual_cell_ids), 11)
    audit.exact(base + ".cell_ids_and_order", actual_cell_ids, expected_cell_ids)
    expected_fit_keys = {f"{cal[0]}:{cal[1]}" for cal in geometry["unique_calibrations"]}
    audit.exact(base + ".calibration_fit_keys",
                sorted(meta.get("calibration_fits", {})), sorted(expected_fit_keys))
    audit.exact(base + ".target_anchors",
                sorted(meta.get("targets", {})), ["early", "late", "mid"])
    audit.exact(base + ".metadata_coverage_cells",
                meta.get("coverage", {}).get("unique_cells"), 11)
    audit.exact(base + ".metadata_coverage_calibrations",
                meta.get("coverage", {}).get("unique_calibration_blocks"),
                len(geometry["unique_calibrations"]))
    audit.exact(base + ".metadata_coverage_targets",
                meta.get("coverage", {}).get("unique_targets"), 3)

    expected_array_names = {"names", "calibration_mean", "calibration_scale", *source_keys}
    for index in range(len(geometry["cells"])):
        expected_array_names.update({
            f"cell_{index:02d}_{suffix}"
            for suffix in ("frames", "truth", "valid_truth", "known",
                           "predictions", "prediction_finite", "scorable_mask")
        })
    for index in range(3):
        expected_array_names.update({
            f"target_{index:02d}_{suffix}"
            for suffix in ("frames", "truth", "valid_truth", "known",
                           "shared_input_only_prediction", "prediction_finite")
        })
    audit.exact(base + ".npz_key_set", sorted(arrays), sorted(expected_array_names))

    target_summaries = {}
    for index, target in enumerate(geometry["targets"]):
        target_summaries[target["anchor"]] = audit_target(
            audit, sid, index, target, meta, arrays, names,
            normalized, known, source_arrays, old_arrays,
        )
    cell_data = {}
    for index, cell in enumerate(geometry["cells"]):
        cell_data[cell["cell_id"]] = audit_cell(
            audit, sid, index, cell, meta, arrays, names,
            normalized, known, source_arrays, old_arrays,
        )
    aliases = geometry["aliases"]
    audit.tree(base + ".logical_aliases",
               meta.get("record_summary", {}).get("logical_cell_aliases"),
               jsonable(aliases))
    record_contrasts = compute_record_contrasts(names, cell_data, geometry["cells"])
    audit.tree(base + ".record_contrasts",
               meta.get("record_summary", {}).get("record_contrasts"),
               jsonable(record_contrasts))
    diagnostic_cells = {
        cell_id: {
            "group_scores": item["group_scores"],
            "calibration_cycles": item["calibration_cycles"],
            "assessment_cycles": item["assessment_cycles"],
            "prediction_origin": item["prediction_origin"],
        }
        for cell_id, item in cell_data.items()
    }
    expected_record_summary = {
        "sample_id": sid,
        "animal": str(row["animal"]),
        "anesthesia": int(row["anesthesia"]),
        "N": geometry["N"],
        "group_names": list(GROUPS),
        "target_windows": target_summaries,
        "cells": diagnostic_cells,
        "logical_cell_aliases": aliases,
        "record_contrasts": record_contrasts,
        "aggregation_order": "record/channel means -> repeated-record animal mean on loss scale -> animal ratios/contrasts",
    }
    audit.tree(base + ".record_summary",
               meta.get("record_summary"), jsonable(expected_record_summary))

    bridge = legacy_bridge_report(
        audit, sid, old_arrays, normalized, known,
        np.arange(*geometry["targets"][2]["assessment_frames"], dtype=np.int64), names,
    )
    selected_refits = audit_selected_refits(
        audit, independent_plan, meta, row, names, normalized, known,
        source_arrays, geometry,
    )
    coverage = meta.get("coverage", {})
    expected_legacy_blocks = sum(
        value.get("provenance") == "legacy_cached"
        for value in meta.get("calibration_fits", {}).values()
    )
    expected_new_blocks = sum(
        value.get("provenance") == "new_target_calibration"
        for value in meta.get("calibration_fits", {}).values()
    )
    expected_legacy_far = sum(
        cell["prediction_origin"] == "legacy_exact_far_bridge"
        for cell in cell_data.values()
    )
    expected_new_predictions = len(cell_data) - expected_legacy_far
    for field, expected in (
        ("legacy_calibration_blocks_reused", expected_legacy_blocks),
        ("new_calibration_blocks_fitted", expected_new_blocks),
        ("legacy_far_cells_reused", expected_legacy_far),
        ("new_prediction_cells", expected_new_predictions),
    ):
        audit.exact(f"{base}.coverage.{field}", coverage.get(field), expected)
    audit.exact(base + ".coverage_unique_cells", coverage.get("unique_cells"), 11)
    audit.exact(base + ".coverage_unique_calibrations",
                coverage.get("unique_calibration_blocks"), len(geometry["unique_calibrations"]))
    audit.exact(base + ".coverage_unique_targets", coverage.get("unique_targets"), 3)

    return {
        "sample_id": sid, "animal": str(row["animal"]),
        "anesthesia": int(row["anesthesia"]), "N": int(geometry["N"]),
        "names": names,
        "record_contrasts": record_contrasts,
        "cells": diagnostic_cells,
        "selected_refits": selected_refits,
        "coverage": dict(coverage),
        "legacy_bridge": bridge,
        "calibration_status_counts": calibration_status_counts,
        "cell_status_counts": {
            arm: dict(Counter(
                cell["fit_statuses"][name][arm]["status"]
                for cell in cell_data.values() for name in names
            ))
            for arm in FIT_ARMS
        },
    }
def status_from_calibration_rows(n_valid: int, columns: np.ndarray | None,
                                saved: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    if n_valid < 100:
        return "insufficient_calibration", "below_minimum_calibration_support", {}
    if columns is None or columns.shape[1] == 0:
        if saved.get("status") == "fitted":
            return "fitted", "", {"rank": 1, "condition_standardized": 1.0}
        status, reason = public_fit_status(saved)
        return status, reason, {}
    x = np.asarray(columns, dtype=np.float64)
    means = np.mean(x, axis=0)
    centered = x - means
    scales = np.sqrt(np.mean(centered * centered, axis=0))
    thresholds = 1e-12 * np.maximum(1.0, np.max(np.abs(x), axis=0))
    stats = {"mean_x": means, "sd_x": scales, "sd_threshold": thresholds}
    if np.any(~np.isfinite(scales)):
        return "numerical_failure", "nonfinite_calibration_solution", stats
    if np.any(scales <= thresholds):
        return "zero_variance", "centered_component_population_sd_at_or_below_numeric_threshold", stats
    design = np.column_stack((np.ones(n_valid), centered / scales))
    try:
        singular = np.linalg.svd(design, compute_uv=False)
    except np.linalg.LinAlgError:
        return "numerical_failure", "nonfinite_calibration_solution", stats
    rank_tolerance = max(design.shape) * np.finfo(np.float64).eps * singular[0]
    rank = int(np.count_nonzero(singular > rank_tolerance))
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")
    stats.update({"rank": rank, "rank_tolerance": float(rank_tolerance),
                  "condition_standardized": condition})
    if rank < design.shape[1]:
        return "rank_failure", "rank_deficient_calibration_design", stats
    if saved.get("status") == "fitted":
        return "fitted", "", stats
    return public_fit_status(saved)[0], str(saved.get("reason", "unestimable")), stats


def audit_all_calibration_statuses(audit: AuditLog, sid: str,
                                  meta: Mapping[str, Any], names: list[str],
                                  normalized: np.ndarray, known: np.ndarray,
                                  source_arrays: Mapping[str, np.ndarray],
                                  row: Mapping[str, Any],
                                  geometry: Mapping[str, Any]) -> dict[str, int]:
    fit_map = meta.get("calibration_fits", {})
    counts: Counter[str] = Counter()
    for cycles in geometry["unique_calibrations"]:
        key = f"{cycles[0]}:{cycles[1]}"
        block = fit_map.get(key, {})
        frames = np.arange(cycle_boundary(row, cycles[0]),
                           cycle_boundary(row, cycles[1]), dtype=np.int64)
        for channel, name in enumerate(names):
            model = source_models(source_arrays, channel, known)
            fits = block.get("channels", {}).get(name, {})
            for arm in FIT_ARMS:
                fit = fits.get(arm, {})
                base_full, columns_full = fit_design_for_arm(arm, model, known)
                label = f"{sid}.fit_status.{key}.{name}.{arm}"
                if base_full is None:
                    expected_status = public_fit_status(fit)[0]
                    audit.exact(label + ".unsupported_source_status",
                                expected_status, "unsupported_source")
                    audit.exact(label + ".unsupported_n_calibration",
                                int(fit.get("n_calibration", -1)), 0)
                    counts[expected_status] += 1
                    continue
                y = normalized[frames, channel]
                base = base_full[frames]
                columns = None if columns_full is None else columns_full[frames]
                valid = np.isfinite(y) & np.isfinite(base)
                if columns is not None:
                    valid &= np.isfinite(columns).all(axis=1)
                n_valid = int(valid.sum())
                columns_valid = None if columns is None else columns[valid]
                expected_status, expected_reason, stats = status_from_calibration_rows(
                    n_valid, columns_valid, fit,
                )
                audit.exact(label + ".n_calibration",
                            int(fit.get("n_calibration", -1)), n_valid)
                actual_public = public_fit_status(fit)[0]
                if expected_status == "fitted" and actual_public != "fitted":
                    # A full-rank, finite design may still fail at the numeric solve;
                    # keep that outcome distinct rather than converting it to support.
                    audit.exact(label + ".numeric_failure_only_after_estimability",
                                actual_public, "numerical_failure")
                else:
                    audit.exact(label + ".public_status", actual_public, expected_status)
                if expected_reason and expected_status != "fitted":
                    if actual_public == expected_status:
                        audit.exact(label + ".reason", fit.get("reason"), expected_reason)
                for field in ("mean_x", "sd_x", "sd_threshold"):
                    if field in stats and field in fit:
                        audit.numeric(label + "." + field, fit[field], stats[field],
                                      category="parameters_predictions")
                for field in ("rank",):
                    if field in stats and field in fit:
                        audit.exact(label + "." + field, fit[field], stats[field])
                for field in ("rank_tolerance", "condition_standardized"):
                    if field in stats and field in fit:
                        audit.numeric(label + "." + field, fit[field], stats[field],
                                      category="parameters_predictions")
                counts[actual_public] += 1
    return dict(counts)
EXPECTED_REVISION_2_FREEZE_SHA = "87549f38089e153ff0b0e4671ec90e8ac0d1418052505f545abaa12690302972"
EXPECTED_V1_FREEZE_SHA = "5abbec5ea7847b7f17e215bdef122d631a5c13872a2b40674735963637b2c41c"


def resolve_bound_file(expected_sha: str, candidates: Iterable[Path], label: str) -> Path:
    for candidate in candidates:
        if candidate.is_file() and sha256_file(candidate) == expected_sha:
            return candidate
    raise AuditFailure(f"no current {label} file matches the revision freeze hash {expected_sha}")


def runtime_hygiene() -> dict[str, Any]:
    required = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    observed = {key: os.environ.get(key) for key in required}
    if any(observed[key] != value for key, value in required.items()):
        raise AuditFailure(f"runtime environment does not meet frozen hygiene contract: {observed}")
    return {
        "environment": observed,
        "sys_dont_write_bytecode": bool(sys.dont_write_bytecode),
        "numpy_version": np.__version__,
    }


def verify_revision_freeze(audit: AuditLog, freeze_path: Path,
                           plan_sha: str) -> tuple[dict[str, Any], str, Path, Path]:
    actual_freeze_sha = sha256_file(freeze_path)
    audit.exact("revision_2.freeze_sha256", actual_freeze_sha, EXPECTED_REVISION_2_FREEZE_SHA)
    freeze = read_json(freeze_path)
    audit.exact("revision_2.freeze_state", freeze.get("state"), "FROZEN_BEFORE_REVISION_2_E5_RUN")
    audit.exact("revision_2.implementation_revision",
                freeze.get("implementation_revision"), "revision_2_alias_registry")
    audit.exact("revision_2.parent_go_before_freeze",
                freeze.get("parent_go_received_before_revision_2_freeze"), True)
    audit.exact("revision_2.scientific_contract_unchanged",
                freeze.get("scientific_contract_unchanged"), True)
    audit.exact("revision_2.audit_plan_digest",
                freeze.get("independent_audit_plan_sha256"), plan_sha)
    audit.exact("revision_2.audit_plan_binding",
                freeze.get("sha256", {}).get("independent_audit_plan"), plan_sha)
    audit.exact("revision_2.protocol_digest",
                freeze.get("sha256", {}).get("e5_protocol"), EXPECTED_PROTOCOL_SHA)
    v1_freeze = EXECUTION_ROOT / "freeze_manifest.json"
    v1_digest = sha256_file(v1_freeze)
    audit.exact("revision_2.ancestral_v1_freeze_sha256",
                freeze.get("ancestry", {}).get("v1_freeze_sha256"), v1_digest)
    audit.exact("revision_2.ancestral_v1_freeze_expected",
                v1_digest, EXPECTED_V1_FREEZE_SHA)

    hashes = freeze.get("sha256", {})
    revision_root = EXECUTION_ROOT / "revision_2"
    candidates = {
        "source_plan": [revision_root / "source_plan.json", SOURCE_PLAN_PATH],
        "execution_contract": [revision_root / "execution_contract.json", CONTRACT_PATH],
        "driver": [revision_root / "e5_experiment.py", EXECUTION_ROOT / "e5_experiment.py"],
        "pure_core": [revision_root / "pure_core.py", EXECUTION_ROOT / "pure_core.py"],
    }
    bound_paths = {}
    for name, files in candidates.items():
        expected = hashes.get(name)
        if not expected:
            raise AuditFailure(f"revision freeze is missing {name} hash")
        bound_paths[name] = resolve_bound_file(expected, files, name)
    return freeze, actual_freeze_sha, bound_paths["source_plan"], bound_paths["execution_contract"]


def run_full_audit(run_root: Path, freeze_path: Path, output_path: Path,
                   partial_record_ids: list[str] | None = None,
                   record_reader: RecordArchiveReader | None = None) -> dict[str, Any]:
    audit = AuditLog()
    runtime = runtime_hygiene()
    plan_bytes = PLAN_PATH.read_bytes()
    plan_sha = sha256_bytes(plan_bytes)
    audit.exact("independent.audit_plan_sha256", plan_sha, EXPECTED_AUDIT_PLAN_SHA)
    independent_plan = json.loads(plan_bytes.decode("utf-8"))
    audit.exact("independent.audit_plan_state",
                independent_plan.get("state"), "FROZEN_PREFIT_NO_NEW_E5_OUTCOMES_OPENED")
    audit.exact("independent.audit_plan_cases", independent_plan.get("selection_arithmetic", {}).get(
        "record_literal_neuron_cases"), 10)
    audit.exact("independent.audit_plan_tolerances",
                independent_plan.get("frozen_numeric_contract"), {
                    "known_features_and_truth": {"absolute_tolerance": 1e-12, "relative_tolerance": 0.0},
                    "fit_parameters": {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-10,
                                       "note": "Compare raw parameters with this mixed tolerance; do not use a scale-insensitive exact equality rule. Raw gain may be large when the frozen K component is small."},
                    "predictions": {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-10},
                    "losses_and_rollups": {"absolute_tolerance": 1e-9, "relative_tolerance": 1e-12},
                    "scaled_difference": "For each finite pair, abs(a-b)/(abs_tol+rel_tol*max(abs(a),abs(b))); report both maximum absolute and maximum scaled differences. Do not loosen tolerances after seeing a failure.",
                    "status_and_mask_comparison": "Exact equality for IDs, status categories, integer counts, frame bounds, aliases, fit-cache keys, masks and fixed denominators; no numeric tolerance. NaN topology must match exactly.",
                })
    freeze, freeze_sha, source_plan_path, contract_path = verify_revision_freeze(
        audit, freeze_path, plan_sha,
    )
    source_plan_bytes = source_plan_path.read_bytes()
    source_plan = json.loads(source_plan_bytes.decode("utf-8"))
    contract = read_json(contract_path)
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol_sha = sha256_bytes(protocol_bytes)
    audit.exact("design.protocol_sha256", protocol_sha, EXPECTED_PROTOCOL_SHA)
    protocol = json.loads(protocol_bytes.decode("utf-8"))
    if not isinstance(contract, dict):
        raise AuditFailure("bound execution contract is not a JSON object")

    run_manifest_path = run_root / "run_manifest.json"
    if record_reader is None:
        if not run_manifest_path.is_file():
            raise AuditFailure("full run manifest is absent; partial evidence cannot be called complete")
        run_manifest_bytes = run_manifest_path.read_bytes()
    else:
        run_manifest_bytes = record_reader.indexed_bytes(
            "run_manifest.json", audit, "run_manifest.portable_archive",
        )
    run_manifest_sha = sha256_bytes(run_manifest_bytes)
    run_manifest = json.loads(run_manifest_bytes.decode("utf-8"))
    if run_manifest.get("status") != "COMPLETE":
        raise AuditFailure("the supplied run root lacks a COMPLETE run manifest")
    audit.exact("run_manifest.schema", run_manifest.get("schema"), "toyoshima_e5_run_manifest_v1")
    audit.exact("run_manifest.freeze_binding",
                run_manifest.get("freeze_manifest_sha256"), freeze_sha)
    freeze_hashes = freeze.get("sha256", {})
    for manifest_field, freeze_key in (
        ("protocol_sha256", "e5_protocol"),
        ("source_plan_sha256", "source_plan"),
        ("execution_contract_sha256", "execution_contract"),
        ("driver_sha256", "driver"),
        ("pure_core_sha256", "pure_core"),
        ("input_archive_sha256", "input_archive"),
        ("evidence_archive_sha256", "evidence_archive"),
    ):
        audit.exact("run_manifest." + manifest_field,
                    run_manifest.get(manifest_field), freeze_hashes.get(freeze_key))
    audit.exact("run_manifest.records_expected", run_manifest.get("records_expected"), 20)
    audit.exact("run_manifest.records_completed", run_manifest.get("records_completed"), 20)
    audit.exact("run_manifest.cells_expected", run_manifest.get("cells_expected"), 220)
    audit.exact("run_manifest.cells_completed", run_manifest.get("cells_completed"), 220)

    state_path = run_root / "run_state.json"
    if record_reader is None:
        state = read_json(state_path)
    else:
        state_bytes = record_reader.indexed_bytes(
            "run_state.json", audit, "run_state.portable_archive",
        )
        state = json.loads(state_bytes.decode("utf-8"))
    audit.exact("run_state.status", state.get("status"), "COMPLETE")
    audit.exact("run_state.kind", state.get("kind"), "full")
    audit.exact("run_state.run_manifest_sha256",
                state.get("run_manifest_sha256"), run_manifest_sha)
    audit.exact("run_state.completed_records",
                len(state.get("completed_records", [])), 20)
    audit.exact("run_state.completed_cells", state.get("completed_cells"), 220)
    audit.exact("run_state.freeze_binding",
                state.get("freeze_manifest_sha256"), freeze_sha)

    source_refs = source_reference_map(source_plan)
    input_ref = source_refs.get("experiments/toyoshima_gain_kernel_20261030/inputs_v2.tar")
    evidence_ref = source_refs.get("experiments/toyoshima_gain_kernel_20261030/evidence_v2.tar")
    if input_ref is None or evidence_ref is None:
        # The frozen source plan uses archive basenames; accept only those exact,
        # hash-bound entries when repository-relative labels differ.
        input_ref = next((item for key, item in source_refs.items()
                          if key.endswith("/inputs_v2.tar")), None)
        evidence_ref = next((item for key, item in source_refs.items()
                            if key.endswith("/evidence_v2.tar")), None)
    if input_ref is None or evidence_ref is None:
        raise AuditFailure("bound source plan does not declare both frozen source archives")
    audit.exact("source.inputs_archive_hash", sha256_file(INPUT_ARCHIVE), input_ref["sha256"])
    audit.exact("source.evidence_archive_hash", sha256_file(EVIDENCE_ARCHIVE), evidence_ref["sha256"])
    audit.exact("source.input_archive_freeze_hash",
                freeze_hashes.get("input_archive"), input_ref["sha256"])
    audit.exact("source.evidence_archive_freeze_hash",
                freeze_hashes.get("evidence_archive"), evidence_ref["sha256"])

    input_index_bytes = INPUT_INDEX_PATH.read_bytes()
    case_index_bytes = CASE_INDEX_PATH.read_bytes()
    evidence_manifest_bytes = EVIDENCE_RUN_MANIFEST.read_bytes()
    dataset_bytes = DATASET_MANIFEST.read_bytes()
    for label, payload, freeze_key in (
        ("input_archive_index", input_index_bytes, "input_archive_index"),
        ("case_index", case_index_bytes, "case_index"),
        ("run_manifest", evidence_manifest_bytes, "run_manifest"),
        ("dataset_manifest", dataset_bytes, "dataset_manifest"),
    ):
        expected = freeze_hashes.get(freeze_key)
        if expected:
            audit.exact("source." + label + "_sha256", sha256_bytes(payload), expected)
    input_index = json.loads(input_index_bytes.decode("utf-8"))
    external_case_index = json.loads(case_index_bytes.decode("utf-8"))
    old_run_manifest = json.loads(evidence_manifest_bytes.decode("utf-8"))
    dataset = json.loads(dataset_bytes.decode("utf-8"))
    audit.exact("source.dataset_manifest_sha256",
                sha256_bytes(dataset_bytes), source_refs.get(
                    "experiments/toyoshima_control_20261029/dataset/manifest.json", {}
                ).get("sha256", sha256_bytes(dataset_bytes)))
    input_members = {str(item["path"]): item for item in input_index["members"]}
    if not isinstance(external_case_index, list):
        raise AuditFailure("external legacy case index is not a list")

    expected_ids = sorted(
        [str(item["sample_id"]) for item in read_json(WINDOW_PLAN_PATH)["records"]],
        key=int,
    )
    rows_by_id = {str(item["sample_id"]): item for item in dataset["records"]}
    window_by_id = {str(item["sample_id"]): item for item in read_json(WINDOW_PLAN_PATH)["records"]}
    primary_rows = [rows_by_id[sid] for sid in expected_ids]
    record_entries = run_manifest.get("records", [])
    actual_ids = [str(item.get("sample_id")) for item in record_entries]
    audit.exact("run_manifest.record_ids_exact", actual_ids, expected_ids)
    audit.exact("run_manifest.record_manifest_count", len(record_entries), 20)
    if record_reader is not None:
        record_reader.verify_manifest_paths(record_entries, audit)


    record_entries_by_id = {str(item.get("sample_id")): item for item in record_entries}
    if partial_record_ids is None:
        audit_record_ids = expected_ids
    else:
        requested_ids = [str(value) for value in partial_record_ids]
        if not requested_ids or len(set(requested_ids)) != len(requested_ids):
            raise AuditFailure("partial record audit IDs must be nonempty and unique")
        if not set(requested_ids).issubset(set(expected_ids)):
            raise AuditFailure("partial record audit cannot alter the frozen record cohort")
        planned_ids = {
            str(case["sample_id"]) for case in independent_plan["independent_refit_cases"]
        }
        if not set(requested_ids).issubset(planned_ids):
            raise AuditFailure("partial records must be drawn from frozen literal-case records")
        audit_record_ids = sorted(requested_ids, key=int)

    case_by_id = {
        str(item["case_key"].split("/")[-1]).removeprefix("sample_"): item
        for item in external_case_index
        if str(item.get("case_key", "")).startswith("primary20/")
    }

    source_protocol_member = "source/protocol.json"
    with ExitStack() as stack:
        input_archive = stack.enter_context(ReadOnlyTar(INPUT_ARCHIVE))
        evidence_archive = stack.enter_context(ReadOnlyTar(EVIDENCE_ARCHIVE))
        embedded_index_bytes = evidence_archive.bytes("reports/case_index.json")
        embedded_index = json.loads(embedded_index_bytes.decode("utf-8"))
        audit.tree("source.embedded_case_index", embedded_index, external_case_index)
        source_protocol_bytes = read_archive_member_checked(
            input_archive, source_protocol_member, input_members, audit,
            "source.source_protocol",
        )
        source_protocol = json.loads(source_protocol_bytes.decode("utf-8"))
        source_protocol_ref = source_plan.get("legacy_input_source_protocol_reference", {})
        audit.exact("source.source_protocol_sha256",
                    sha256_bytes(source_protocol_bytes), source_protocol_ref.get("sha256"))
        archived_dataset = read_archive_member_checked(
            input_archive, "source/dataset/manifest.json", input_members,
            audit, "source.embedded_dataset_manifest",
        )
        audit.exact("source.embedded_dataset_manifest_bytes",
                    archived_dataset, dataset_bytes)
        record_results = []
        for sid in audit_record_ids:
            row = rows_by_id[sid]
            planned_record = window_by_id[sid]
            record_entry = record_entries_by_id[sid]
            result = audit_record(
                audit, run_root, record_entry, row, planned_record,
                window_by_id[sid], source_protocol, input_members, case_by_id,
                input_archive, evidence_archive, independent_plan, record_reader,
            )
            record_results.append(result)

    if partial_record_ids is not None:
        records_dir = run_root / "records"
        present_paths = (
            set(record_reader.members)
            if record_reader is not None
            else {f"records/{path.name}" for path in records_dir.iterdir()}
        )
        metadata_only: list[dict[str, Any]] = []
        for entry in record_entries:
            sid = str(entry["sample_id"])
            metadata_path = str(entry["metadata_path"])
            arrays_path = str(entry["arrays_path"])
            if metadata_path not in present_paths or arrays_path in present_paths:
                continue
            metadata_bytes = safe_run_file(run_root, metadata_path).read_bytes()
            audit.exact(f"record_{sid}.metadata_only.bytes",
                        len(metadata_bytes), entry.get("metadata_bytes"))
            audit.exact(f"record_{sid}.metadata_only.sha256",
                        sha256_bytes(metadata_bytes), entry.get("metadata_sha256"))
            metadata = json.loads(metadata_bytes.decode("utf-8"))
            audit.exact(f"record_{sid}.metadata_only.schema",
                        metadata.get("schema"), "toyoshima_e5_record_evidence_v1")
            audit.exact(f"record_{sid}.metadata_only.sample_id",
                        str(metadata.get("sample_id")), sid)
            metadata_only.append({
                "sample_id": sid,
                "metadata_path": metadata_path,
                "metadata_sha256": sha256_bytes(metadata_bytes),
                "arrays_path": arrays_path,
                "arrays_available": False,
                "scientific_metrics_recomputed": False,
            })

        available_record_ids = {
            str(entry["sample_id"])
            for entry in record_entries
            if str(entry["arrays_path"]) in present_paths
            and str(entry["metadata_path"]) in present_paths
        }
        missing_artifact_ids = [
            sid for sid in expected_ids if sid not in available_record_ids
        ]
        cells_completed = sum(
            int(record.get("coverage", {}).get("unique_cells", 0))
            for record in record_results
        )
        selected_results = [
            {
                "sample_id": record["sample_id"],
                "fixed_case_results": record["selected_refits"],
            }
            for record in record_results
        ]
        return {
            "schema": "toyoshima_e5_independent_numeric_audit_v1",
            "status": (
                "PARTIAL_NUMERICAL_AUDIT"
                if not audit.failures else "PARTIAL_NUMERICAL_AUDIT_WITH_FAILURES"
            ),
            "scientific_acceptance": False,
            "scope": (
                "Additional partial artifact audit of only the explicitly named "
                "frozen-plan record IDs; this is not the preregistered complete "
                "20-record/220-cell audit."
            ),
            "outcome_exposure": {
                "original_v1_freeze_sha256": freeze.get("ancestry", {}).get("v1_freeze_sha256"),
                "revision_2_freeze_sha256": freeze_sha,
                "failed_v1_smoke_new_fit_was_computed_in_memory_before_alias_error": True,
                "revision_2_outcome_scope": (
                    "revision_2 full run occurred after its own freeze and GO; "
                    "v1 partial computation and prior exposed cohort remain disclosed."
                ),
            },
            "bindings": {
                "run_root": run_root.relative_to(EXECUTION_ROOT).as_posix(),
                "run_manifest_sha256": run_manifest_sha,
                "freeze_path": freeze_path.relative_to(EXECUTION_ROOT).as_posix(),
                "freeze_manifest_sha256": freeze_sha,
                "protocol_sha256": protocol_sha,
                "independent_audit_plan_sha256": plan_sha,
                "source_plan_sha256": sha256_bytes(source_plan_bytes),
                "execution_contract_sha256": sha256_file(contract_path),
                "driver_sha256": freeze_hashes.get("driver"),
                "source_archives_sha256": {
                    "inputs_v2.tar": input_ref["sha256"],
                    "evidence_v2.tar": evidence_ref["sha256"],
                },
                "record_archive": (
                    None if record_reader is None else {
                        "path": record_reader.archive.path.relative_to(EXECUTION_ROOT).as_posix(),
                        "sha256": record_reader.archive_sha256,
                        "bytes": record_reader.archive_bytes,
                        "index_sha256": record_reader.index_sha256,
                    }
                ),
            },
            "runtime": runtime,
            "partial_scope": {
                "manifest_claimed_records": int(run_manifest.get("records_expected", 0)),
                "manifest_claimed_cells": int(run_manifest.get("cells_expected", 0)),
                "audited_record_ids": audit_record_ids,
                "audited_records": len(record_results),
                "audited_unique_cells": cells_completed,
                "unaudited_frozen_record_ids": [
                    sid for sid in expected_ids if sid not in audit_record_ids
                ],
                "currently_available_complete_record_ids": sorted(
                    available_record_ids, key=int
                ),
                "currently_missing_complete_record_ids": missing_artifact_ids,
                "currently_available_metadata_only": metadata_only,
                "present_record_artifact_paths": sorted(present_paths),
                "selected_refits": selected_results,
                "per_record": [
                    {
                        "sample_id": record["sample_id"],
                        "animal": record["animal"],
                        "anesthesia": record["anesthesia"],
                        "coverage": record["coverage"],
                        "record_contrasts": record["record_contrasts"],
                        "calibration_fit_status_counts":
                            record["calibration_status_counts"],
                        "cell_fit_status_counts": record["cell_status_counts"],
                        "legacy_bridge_old_mask_replay": record["legacy_bridge"],
                    }
                    for record in record_results
                ],
                "full_animal_rollups_recomputed": False,
                "reason_full_rollups_not_claimed": (
                    "The requested scope is a strict subset; repeated-record "
                    "animal means and fixed AN denominators are not recomputed."
                ),
            },
            "numerical_contract": {
                name: {"absolute_tolerance": values[0], "relative_tolerance": values[1]}
                for name, values in TOLERANCES.items()
            },
            "audit": audit.summary(),
            "interpretation_ceiling": (
                "No p-values, biological confidence intervals, causal/mechanistic/"
                "physical-gain claims, or unified scientific acceptance. This "
                "partial artifact audit is machine-level evidence only."
            ),
        }

    # The record loop releases every large calcium/source/prediction array before
    # moving to the next record; only compact score and status evidence remains.
    independent_rollup = build_animal_rollups(record_results, primary_rows)
    rollup_relative = str(run_manifest.get("rollup_path", ""))
    if record_reader is None:
        rollup_path = safe_run_file(run_root, rollup_relative)
        stored_rollup = read_json(rollup_path)
    else:
        rollup_bytes = record_reader.indexed_bytes(
            rollup_relative, audit, "animal_rollups.portable_archive",
        )
        stored_rollup = json.loads(rollup_bytes.decode("utf-8"))
    audit.tree("animal_rollups", stored_rollup, independent_rollup)
    audit.tree("run_manifest.rollup_cohort_scope",
               run_manifest.get("rollup_cohort_scope"),
               stored_rollup.get("cohort_scope"))
    cells_completed = sum(int(record.get("coverage", {}).get("unique_cells", 0))
                          for record in record_results)
    audit.exact("independent.completed_records", len(record_results), 20)
    audit.exact("independent.completed_cells", cells_completed, 220)
    for field, expected in (
        ("legacy_calibration_blocks_referenced",
         sum(int(record["coverage"].get("legacy_calibration_blocks_reused", 0))
             for record in record_results)),
        ("new_unique_calibration_blocks_fitted",
         sum(int(record["coverage"].get("new_calibration_blocks_fitted", 0))
             for record in record_results)),
        ("legacy_far_cells_reused",
         sum(int(record["coverage"].get("legacy_far_cells_reused", 0))
             for record in record_results)),
        ("new_prediction_cells",
         sum(int(record["coverage"].get("new_prediction_cells", 0))
             for record in record_results)),
    ):
        audit.exact("run_manifest." + field, run_manifest.get(field), expected)

    selected_summaries = []
    for record in record_results:
        selected = record["selected_refits"]
        if selected["selected_channels"]:
            selected_summaries.append({
                "sample_id": record["sample_id"],
                "channels": selected["fit_results"],
                "attempts": selected["attempts"],
                "successful_fits": selected["successful_fits"],
                "unsupported": selected["unsupported"],
                "absent_labels": selected["absent_labels"],
            })
    selected_case_count = sum(
        len(case["literal_neurons"]) for case in independent_plan["independent_refit_cases"]
    )
    present_selected_count = sum(
        item["label_present"]
        for record in selected_summaries for item in record["channels"]
    )
    absent_selected_count = sum(
        item["status"] == "absent_label"
        for record in selected_summaries for item in record["channels"]
    )
    successful_fit_count = sum(item["successful_fits"] for item in selected_summaries)
    status_counts = {
        arm: dict(Counter({
            status: sum(record["cell_status_counts"][arm].get(status, 0)
                        for record in record_results)
            for record in record_results
            for status in record["cell_status_counts"][arm]
        }))
        for arm in FIT_ARMS
    }
    return {
        "schema": "toyoshima_e5_independent_numeric_audit_v1",
        "status": "PASS_NUMERICAL_AUDIT" if not audit.failures else "FAIL_NUMERICAL_AUDIT",
        "scientific_acceptance": False,
        "scope": "Independent numerical/source-support/metric/rollup audit of the actual complete primary20 E5 run; exploratory same-target predictive utility only.",
        "outcome_exposure": {
            "original_v1_freeze_sha256": freeze.get("ancestry", {}).get("v1_freeze_sha256"),
            "revision_2_freeze_sha256": freeze_sha,
            "failed_v1_smoke_new_fit_was_computed_in_memory_before_alias_error": True,
            "revision_2_outcome_scope": "revision_2 full run occurred after its own freeze and GO; the v1 partial run and prior exposed cohort are not erased or described as outcome-blind.",
        },
        "bindings": {
            "run_root": run_root.relative_to(EXECUTION_ROOT).as_posix(),
            "run_manifest_sha256": run_manifest_sha,
            "freeze_path": freeze_path.relative_to(EXECUTION_ROOT).as_posix(),
            "freeze_manifest_sha256": freeze_sha,
            "protocol_sha256": protocol_sha,
            "independent_audit_plan_sha256": plan_sha,
            "source_plan_sha256": sha256_bytes(source_plan_bytes),
            "execution_contract_sha256": sha256_file(contract_path),
            "driver_sha256": freeze_hashes.get("driver"),
            "source_archives_sha256": {
                "inputs_v2.tar": input_ref["sha256"],
                "evidence_v2.tar": evidence_ref["sha256"],
            },
            "record_archive": (
                None if record_reader is None else {
                    "path": record_reader.archive.path.relative_to(EXECUTION_ROOT).as_posix(),
                    "sha256": record_reader.archive_sha256,
                    "bytes": record_reader.archive_bytes,
                    "member_count": len(record_reader.members),
                    "index_path_sha256": record_reader.index_sha256,
                }
            ),
        },
        "runtime": runtime,
        "full_cohort": {
            "records": len(record_results),
            "unique_cells": cells_completed,
            "selected_literal_neuron_cases_frozen": selected_case_count,
            "selected_labels_present": int(present_selected_count),
            "selected_absent_labels": int(absent_selected_count),
            "selected_independent_fit_attempts": sum(item["attempts"] for item in selected_summaries),
            "selected_successful_independent_refits": successful_fit_count,
            "selected_unsupported_fit_states": sum(item["unsupported"] for item in selected_summaries),
            "per_arm_prediction_status_counts": status_counts,
            "AN0_fixed_eligible_animal_denominator": independent_rollup["by_anesthesia"]["AN0"]["eligible_animal_denominator"],
            "AN1_fixed_eligible_animal_denominator": independent_rollup["by_anesthesia"]["AN1"]["eligible_animal_denominator"],
        },
        "selected_refits": selected_summaries,
        "record_coverage": [
            {"sample_id": item["sample_id"], "coverage": item["coverage"],
             "calibration_fit_status_counts": item["calibration_status_counts"],
             "cell_fit_status_counts": item["cell_status_counts"],
             "legacy_bridge_old_mask_replay": item["legacy_bridge"]}
            for item in record_results
        ],
        "numerical_contract": {
            name: {"absolute_tolerance": values[0], "relative_tolerance": values[1]}
            for name, values in TOLERANCES.items()
        },
        "audit": audit.summary(),
        "interpretation_ceiling": "No p-values, biological confidence intervals, causal/mechanistic/physical-gain claims, or unified scientific acceptance. Finite loss/mask/refit agreement is machine-level numerical evidence only.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True,
                        help="actual COMPLETE full run directory under experiments/toyoshima_e5_execution")
    parser.add_argument("--freeze", type=Path, required=True,
                        help="revision-specific freeze manifest bound by the run")
    parser.add_argument("--record-archive", type=Path,
                        help="explicit portable run-output tar archive")
    parser.add_argument("--record-index", type=Path,
                        help="portable archive receipt/index with member SHA-256 digests")
    parser.add_argument("--partial-record-id", action="append",
                        help="optional frozen-plan record ID for an explicitly partial audit")
    parser.add_argument("--output", type=Path, default=HERE / "audit_receipt.json",
                        help="receipt path; must remain inside independent/")
    parser.add_argument("--go", action="store_true",
                        help="explicit parent-authorized outcome audit gate")
    args = parser.parse_args()
    if not args.go:
        parser.error("--go is required; no outcome audit is started without explicit authorization")
    run_root = args.run_root.resolve()
    freeze_path = args.freeze.resolve()
    output_path = args.output.resolve()
    archive_path = None if args.record_archive is None else args.record_archive.resolve()
    index_path = None if args.record_index is None else args.record_index.resolve()
    if (archive_path is None) != (index_path is None):
        parser.error("--record-archive and --record-index must be supplied together")
    for path, label in ((archive_path, "record archive"), (index_path, "record index")):
        if path is not None and not path.is_relative_to(EXECUTION_ROOT.resolve()):
            parser.error(f"{label} must remain inside the isolated E5 execution tree")
    if not run_root.is_relative_to(EXECUTION_ROOT.resolve()):
        parser.error("run root must remain within the isolated E5 execution tree")
    if not output_path.is_relative_to(HERE.resolve()):
        parser.error("audit output must remain within the owned independent/ directory")
    try:
        with ExitStack() as stack:
            record_reader = None
            if archive_path is not None and index_path is not None:
                index_bytes = index_path.read_bytes()
                index = json.loads(index_bytes.decode("utf-8"))
                if not isinstance(index, dict):
                    raise AuditFailure("portable record index must be a JSON object")
                archive = stack.enter_context(ReadOnlyTar(archive_path))
                record_reader = RecordArchiveReader(
                    archive, index, sha256_bytes(index_bytes),
                )
            receipt = run_full_audit(
                run_root, freeze_path, output_path,
                partial_record_ids=args.partial_record_id,
                record_reader=record_reader,
            )
        output_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")
        scope = receipt.get("full_cohort", receipt.get("partial_scope", {}))
        print(json.dumps({
            "status": receipt["status"],
            "receipt": output_path.relative_to(EXECUTION_ROOT).as_posix(),
            "records": scope.get("records", scope.get("audited_records")),
            "cells": scope.get("unique_cells", scope.get("audited_unique_cells")),
            "selected_successful_independent_refits":
                scope.get("selected_successful_independent_refits"),
            "numeric_maxima": receipt["audit"]["numeric_maxima"],
            "failed_checks": receipt["audit"]["failed"],
        }, ensure_ascii=False, sort_keys=True))
        return 0 if receipt["audit"]["failed"] == 0 else 1
    except Exception as error:
        failure = {
            "schema": "toyoshima_e5_independent_numeric_audit_v1",
            "status": "AUDIT_ABORTED",
            "scientific_acceptance": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "run_root": str(run_root),
            "freeze_path": str(freeze_path),
            "note": "No complete numerical-audit claim is made because the reader did not finish.",
        }
        output_path.write_text(json.dumps(failure, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")
        print(json.dumps(failure, ensure_ascii=False, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

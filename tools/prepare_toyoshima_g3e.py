#!/usr/bin/env python3
"""Fit the frozen G3-E fold bases and M0-M3 using fit/calibration data only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import subprocess
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    DIMENSION,
    MODEL_NAMES,
    SpectralTransitionModel,
    batch_from_segment,
    canonical_sha256,
    fit_calibration_scale,
    sha256_file,
    write_json,
)
from brain_moe_pinn.diagnostics.toyoshima_transfer import (
    project_delay_windows,
    shared_basis_projection,
    split_raw_time,
)

DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_unified"
DEFAULT_DESIGN = ROOT / "results" / "blocker_b" / "g3_d" / "confirmation_design.json"
DEFAULT_G3_PROTOCOL = ROOT / "results" / "blocker_b" / "g3" / "protocol.json"
DEFAULT_PROFILE = ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "g3_e"
MODELS = (
    "M0_affine_gaussian",
    "M1_ou_kda",
    "M2_nonlinear_kda",
    "M3_history_kda",
)
SEEDS = (42, 542, 1042)
HORIZONS = (2.0, 5.0, 10.0, 20.0)


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def _segment_sha256(segment: Mapping[str, Any]) -> str:
    return canonical_sha256({
        key: _array_sha256(np.asarray(value))
        for key, value in sorted(segment.items())
    })

def _path_from_row(root: Path, value: str, field: str) -> Path:
    if not value:
        raise ValueError(f"Toyoshima manifest row has no {field}")
    path = (root / value).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"manifest {field} is missing: {path}")
    return path


def _manifest_rows(root: Path) -> dict[str, dict[str, str]]:
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("source_dataset") == "toyoshima"]
    grouped = {row["sample_id"]: row for row in rows}
    if len(grouped) != len(rows):
        raise ValueError("Toyoshima manifest sample IDs must be unique")
    return grouped


def _tderica_provenance(repo_root: Path) -> dict[str, Any]:
    source_files = (
        "__init__.py", "_analysis.py", "_compare.py", "_decompose.py",
        "_matrix_factorize.py", "_project.py", "_rica.py",
        "_select_subset.py", "_similarity.py", "_sort_cluster.py",
        "_tde.py", "_validate.py", "_visualize.py",
    )
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=15,
        )
        revision = completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "source_path": "../TDE-RICA",
        "revision": revision,
        "source_files_sha256": {
            f"tderica/{name}": sha256_file(repo_root / "tderica" / name)
            for name in source_files
        },
    }


def _basis_digest(coefficients: np.ndarray, names: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(coefficients).view(np.uint8))
    for name in names:
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

def _clip_trials(trials: list[tuple[int, int]], start: int,
                 stop: int) -> list[tuple[int, int]]:
    return [
        (max(lo, start) - start, min(hi, stop) - start)
        for lo, hi in trials if min(hi, stop) > max(lo, start)
    ]


def _load_metadata(data_root: Path, design_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    design = json.loads(design_path.read_text(encoding="utf-8"))
    if design.get("status") != "design_frozen_not_run":
        raise ValueError("G3-E design must still be frozen and unrun before E0/E1")
    selection = design["selection"]
    if selection.get("calcium_or_stimulus_payloads_read") is not False:
        raise ValueError("confirmation design does not attest metadata-only selection")
    if design.get("guardrails", {}).get("confirmation_outcomes_accessed") is not False:
        raise ValueError("confirmation outcomes were already accessed")
    expected_ids = [str(value) for value in selection["source_sample_ids"]]
    if expected_ids != ["1", "9", "13", "17", "19", "20", "22", "23", "24"]:
        raise ValueError("confirmation sample set differs from the frozen nine-recording cohort")
    records = {str(record["source_sample_id"]): dict(record)
               for record in selection["recordings"]}
    if set(records) != set(expected_ids) or len(records) != len(expected_ids):
        raise ValueError("frozen design does not contain each selected recording exactly once")
    if len(selection["heldout_animals"]) != 7:
        raise ValueError("G3-E requires exactly the seven frozen biological units")

    rows = _manifest_rows(data_root)
    by_source: dict[str, dict[str, str]] = {}
    for row in rows.values():
        source_id = str(row.get("source_sample_id", ""))
        if source_id in records:
            if source_id in by_source:
                raise ValueError(f"duplicate Toyoshima source sample ID: {source_id}")
            by_source[source_id] = row
    if set(by_source) != set(expected_ids):
        raise ValueError("unified manifest does not contain the exact frozen confirmation cohort")

    metadata: dict[str, dict[str, Any]] = {}
    for source_id in expected_ids:
        record = records[source_id]
        row = by_source[source_id]
        if str(row["subject"]) != str(record["subject"]):
            raise ValueError(f"sample {source_id} subject differs from the frozen design")
        if int(row["calcium_frame_count"]) != int(record["frames"]):
            raise ValueError(f"sample {source_id} frame count differs from the frozen design")
        if int(row["calcium_channel_count"]) != int(record["channels"]):
            raise ValueError(f"sample {source_id} channel count differs from the frozen design")
        dt_s = float(row.get("dt_s") or 1.0 / float(row["rate_hz"]))
        if not math.isclose(dt_s, float(record["dt_s"]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"sample {source_id} clock differs from the frozen design")
        split = record["split_raw_frames"]
        fit_end = int(split["fit_end"])
        test_start = int(split["test_start"])
        frames = int(record["frames"])
        if not (0 < fit_end < test_start < frames):
            raise ValueError(f"sample {source_id} has invalid frozen raw-frame boundaries")
        metadata[source_id] = {
            "source_sample_id": source_id,
            "sample_id": str(row["sample_id"]),
            "subject": str(row["subject"]),
            "row": row,
            "record": record,
            "frames": frames,
            "dt_s": dt_s,
            "fit_end": fit_end,
            "test_start": test_start,
            "calcium_path": _path_from_row(data_root, row.get("calcium_file", ""), "calcium_file"),
            "channel_ids_path": _path_from_row(data_root, row.get("calcium_ids_file", ""), "calcium_ids_file"),
            "stimulus_path": _path_from_row(data_root, row.get("stimulus_file", ""), "stimulus_file"),
            "trials_path": _path_from_row(data_root, row.get("stimulus_trials_file", ""), "stimulus_trials_file"),
        }
        names = tuple(
            value.strip() for value in metadata[source_id]["channel_ids_path"]
            .read_text(encoding="utf-8").splitlines() if value.strip()
        )
        if len(names) != int(row["calcium_channel_count"]) or len(set(names)) != len(names):
            raise ValueError(f"sample {source_id} channel IDs are missing or duplicated")
        metadata[source_id]["channel_names"] = names
        trials_raw = json.loads(metadata[source_id]["trials_path"].read_text(encoding="utf-8"))
        trials = [(int(lo), int(hi)) for lo, hi in trials_raw]
        metadata[source_id]["trial_intervals"] = trials
        expected_splits = selection["frozen_evaluability_criteria"]
        split_result = split_raw_time(
            np.zeros((1, frames), dtype=np.float64),
            np.zeros(frames, dtype=np.float64),
            trials,
            train_fraction=float(expected_splits["train_fraction"]),
            calibration_fraction=float(expected_splits["calibration_fraction_of_pretest_prefix"]),
            min_train_frames=int(expected_splits["minimum_train_calibration_test_frames_each"]),
            min_calibration_frames=int(expected_splits["minimum_train_calibration_test_frames_each"]),
            min_test_frames=int(expected_splits["minimum_train_calibration_test_frames_each"]),
        )
        if (split_result.calibration_boundary_frame != fit_end
                or split_result.boundary_frame != test_start):
            raise ValueError(f"sample {source_id} metadata-derived split differs from frozen boundaries")
        if len(trials) != int(record["test_interval_count"]):
            # The design count is the test interval count; raw metadata includes earlier intervals.
            test_intervals = _clip_trials(trials, test_start, frames)
            if len(test_intervals) != int(record["test_interval_count"]):
                raise ValueError(f"sample {source_id} test interval count differs from frozen metadata")
    return design, metadata


def _read_calcium_slice(meta: Mapping[str, Any], start: int, stop: int,
                        role: str, access_log: list[dict[str, Any]]) -> np.ndarray:
    fit_end = int(meta["fit_end"])
    test_start = int(meta["test_start"])
    if role in {"basis_fit_prefix", "target_fit"}:
        allowed = start == 0 and 0 < stop <= fit_end
    elif role == "target_calibration":
        allowed = start == fit_end and fit_end < stop <= test_start
    else:
        allowed = False
    if not allowed:
        raise RuntimeError(f"pre-E2 calcium access is outside the frozen fit/calibration ranges: {role}")
    calcium_map = np.load(meta["calcium_path"], mmap_mode="r", allow_pickle=False)
    if calcium_map.ndim != 2 or calcium_map.shape != (len(meta["channel_names"]), int(meta["frames"])):
        raise ValueError(f"sample {meta['source_sample_id']} calcium shape differs from metadata")
    values = np.array(calcium_map[:, start:stop], dtype=np.float64, copy=True)
    mask_value = str(meta["row"].get("calcium_mask_file", ""))
    if mask_value:
        mask_path = _path_from_row(meta["data_root"], mask_value, "calcium_mask_file")
        mask_map = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if mask_map.shape != calcium_map.shape:
            raise ValueError(f"sample {meta['source_sample_id']} calcium mask shape differs")
        valid = np.array(mask_map[:, start:stop], dtype=bool, copy=True)
        values[~valid] = np.nan
    access_log.append({
        "source_sample_id": str(meta["source_sample_id"]),
        "role": role,
        "raw_frame_interval_half_open": [int(start), int(stop)],
        "test_frames_accessed": False,
    })
    return values


def _read_stimulus_slice(meta: Mapping[str, Any], start: int, stop: int,
                         role: str, access_log: list[dict[str, Any]]) -> np.ndarray:
    fit_end = int(meta["fit_end"])
    test_start = int(meta["test_start"])
    allowed = ((role == "target_fit" and start == 0 and stop == fit_end)
               or (role == "target_calibration" and start == fit_end and stop == test_start))
    if not allowed:
        raise RuntimeError(f"pre-E2 stimulus access is outside fit/calibration ranges: {role}")
    control_map = np.load(meta["stimulus_path"], mmap_mode="r", allow_pickle=False)
    if control_map.shape == (1, int(meta["frames"])):
        values = np.array(control_map[0, start:stop], dtype=np.float64, copy=True)
    elif control_map.shape == (int(meta["frames"]),):
        values = np.array(control_map[start:stop], dtype=np.float64, copy=True)
    else:
        raise ValueError(f"sample {meta['source_sample_id']} stimulus shape differs from metadata")
    if not np.isfinite(values).all():
        raise ValueError(f"sample {meta['source_sample_id']} fit/calibration stimulus is not finite")
    access_log.append({
        "source_sample_id": str(meta["source_sample_id"]),
        "role": f"{role}_stimulus",
        "raw_frame_interval_half_open": [int(start), int(stop)],
        "test_frames_accessed": False,
    })
    return values


def _fit_fold_basis(target_subject: str, selected_ids: list[str],
                    metadata: Mapping[str, Mapping[str, Any]], profile: Mapping[str, Any],
                    data_root: Path, basis_root: Path,
                    access_log: list[dict[str, Any]]) -> dict[str, Any]:
    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import decompose, select_subset
    tderica_provenance = _tderica_provenance(tderica_root)

    ordered_ids = sorted(
        (source_id for source_id in selected_ids
         if metadata[source_id]["subject"] != target_subject),
        key=lambda source_id: str(metadata[source_id]["sample_id"]),
    )
    if any(metadata[source_id]["subject"] == target_subject for source_id in ordered_ids):
        raise RuntimeError("target animal leaked into the non-target basis source set")
    if len(ordered_ids) not in (7, 8):
        raise ValueError(f"target {target_subject} has {len(ordered_ids)} non-target basis recordings")
    boundaries = {source_id: int(metadata[source_id]["fit_end"]) for source_id in ordered_ids}
    common_prefix = min(boundaries.values())
    embed_width = int(profile["embed_width"])
    components = int(profile["components"])
    if common_prefix < embed_width + 1:
        raise ValueError("non-target training prefixes are too short for the TDE basis")

    recordings = []
    all_names: set[str] = set()
    prefix_sha256 = {}
    for source_id in ordered_ids:
        meta = dict(metadata[source_id])
        meta["data_root"] = data_root
        prefix = _read_calcium_slice(meta, 0, common_prefix, "basis_fit_prefix", access_log)
        prefix_sha256[source_id] = _array_sha256(prefix)
        channel_valid = np.isfinite(prefix).all(axis=1)
        if not np.any(channel_valid):
            raise ValueError(f"basis donor {source_id} has no fully finite fit-prefix channels")
        names = tuple(name for name, keep in zip(meta["channel_names"], channel_valid) if keep)
        clean_prefix = prefix[channel_valid]
        recordings.append((source_id, meta, names, clean_prefix))
        all_names.update(names)
    channel_names = tuple(sorted(all_names))
    channel_index = {name: index for index, name in enumerate(channel_names)}
    data = np.full((common_prefix, len(channel_names), len(recordings)), np.nan, dtype=np.float64)
    for sample_index, (source_id, _meta, names, prefix) in enumerate(recordings):
        destination = np.fromiter((channel_index[name] for name in names), dtype=np.int64)
        data[:, destination, sample_index] = prefix.T
    training_tensor_sha256 = _array_sha256(data)
    selected_samples, selected_cells = select_subset(data, n_samples_select=10)
    selected_samples = np.sort(selected_samples)
    if len(selected_samples) != len(recordings) or not len(selected_cells):
        raise ValueError("TDE-RICA subset selection did not retain every selected basis donor")
    clean_data = data[:, selected_cells, :][:, :, selected_samples]
    if not np.isfinite(clean_data).all():
        raise ValueError("TDE-RICA clean basis tensor contains non-finite values")
    _, coefficients, _ = decompose(
        clean_data,
        dim_embed=embed_width,
        n_components=components,
        subsample=1,
        cache_dir=None,
        lambda_=0.001,
        max_iter=2000,
        tol=1e-6,
        whiten=False,
        random_state=42,
    )
    coefficients = np.asarray(coefficients, dtype=np.float64)
    basis_names = tuple(channel_names[index] for index in selected_cells)
    basis_digest = _basis_digest(coefficients, basis_names)
    clean_sample_ids = [ordered_ids[int(index)] for index in selected_samples]
    target_record_ids = [
        source_id for source_id in selected_ids
        if metadata[source_id]["subject"] == target_subject
    ]
    channel_sets = [metadata[source_id]["channel_names"] for source_id in target_record_ids]
    shared_names, projection, rank, condition, diagnostics = shared_basis_projection(
        coefficients, basis_names, channel_sets,
    )
    support = {}
    for source_id in target_record_ids:
        present = set(basis_names).intersection(metadata[source_id]["channel_names"])
        support[source_id] = {
            "target_subject": target_subject,
            "target_channel_count": len(metadata[source_id]["channel_names"]),
            "basis_channel_count": len(basis_names),
            "basis_channels_present": len(present),
            "fraction_of_basis_channels_present": len(present) / max(len(basis_names), 1),
            "shared_projection_channel_count": len(shared_names),
            "shared_projection_channel_names": list(shared_names),
        }
    projection_sha256 = _array_sha256(projection)
    basis_id = canonical_sha256({
        "target_subject": target_subject,
        "coefficient_basis_sha256": basis_digest,
        "shared_channel_names": list(shared_names),
        "projection_sha256": projection_sha256,
    })
    basis_path = basis_root / f"{target_record_ids[0]}.npz"
    basis_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        basis_path,
        coefficients=coefficients,
        basis_names=np.asarray(basis_names, dtype="U"),
        shared_channel_names=np.asarray(shared_names, dtype="U"),
        projection=projection,
    )
    status = "scorable" if rank == DIMENSION and math.isfinite(float(condition)) else "unscorable_rank_below_14"
    return {
        "status": status,
        "target_subject": target_subject,
        "target_recording_ids": target_record_ids,
        "excluded_target_recording_ids": [source_id for source_id in selected_ids
                                           if metadata[source_id]["subject"] == target_subject],
        "basis_source_recording_ids": ordered_ids,
        "basis_source_subjects": sorted({metadata[source_id]["subject"] for source_id in ordered_ids}),
        "training_prefix_frames_by_sample": boundaries,
        "common_training_prefix_frames": int(common_prefix),
        "training_prefix_array_sha256_by_sample": prefix_sha256,
        "training_source_paths": {
            source_id: {
                "calcium_file": metadata[source_id]["row"].get("calcium_file", ""),
                "channel_ids_file": metadata[source_id]["row"].get("calcium_ids_file", ""),
            }
            for source_id in ordered_ids
        },
        "tderica_source_path": tderica_provenance["source_path"],
        "tderica_revision": tderica_provenance["revision"],
        "tderica_source_files_sha256": tderica_provenance["source_files_sha256"],
        "training_tensor_sha256": training_tensor_sha256,
        "selected_clean_sample_ids": clean_sample_ids,
        "basis_channel_names": list(basis_names),
        "basis_channel_count": int(len(basis_names)),
        "coefficient_tensor_shape": list(coefficients.shape),
        "coefficient_basis_sha256": basis_digest,
        "basis_file": basis_path.relative_to(basis_root.parent).as_posix(),
        "basis_file_sha256": sha256_file(basis_path),
        "basis_id": basis_id,
        "shared_projection_channel_names": list(shared_names),
        "shared_projection_channel_count": int(len(shared_names)),
        "target_channel_support": support,
        "projection_rank": int(rank),
        "projection_condition_number": float(condition) if math.isfinite(float(condition)) else None,
        "projection_conditioning_policy": "record only; the frozen design sets no condition-number cutoff",
        "projection_diagnostics": diagnostics,
        "projection_sha256": projection_sha256,
        "projection_file": basis_path.relative_to(basis_root.parent).as_posix(),
        "basis_fitted_on_target_animals": False,
        "rank_failure_policy": "unscorable; no lower-rank fallback and no replacement animal",
        "tderica_source_path": tderica_provenance["source_path"],
        "tderica_revision": tderica_provenance["revision"],
        "tderica_source_files_sha256": tderica_provenance["source_files_sha256"],
        "tderica_configuration": {
            "dimension": components,
            "embed_width_frames": embed_width,
            "seed": 42,
            "subsample": 1,
            "select_subset_n_samples_select": 10,
            "lambda": 0.001,
            "max_iter": 2000,
            "tolerance": 1e-6,
            "whiten": False,
        },
    }


def _project_segment(calcium: np.ndarray, stimulus: np.ndarray,
                     trials: list[tuple[int, int]], raw_start: int, raw_end: int,
                     dt_s: float, channel_names: tuple[str, ...], shared_names: tuple[str, ...],
                     projection: np.ndarray, embed_width: int) -> dict[str, np.ndarray]:
    z = project_delay_windows(
        calcium, channel_names, shared_names, projection, embed_width=embed_width,
    )
    clipped_trials = _clip_trials(trials, raw_start, raw_end)
    segment = {
        "z": np.asarray(z, dtype=np.float64),
        "stimulus": np.asarray(stimulus, dtype=np.float64),
        "trial_intervals": np.asarray(clipped_trials, dtype=np.int64).reshape(-1, 2),
        "dt_s": np.asarray(dt_s, dtype=np.float64),
        "embed_width_frames": np.asarray(embed_width, dtype=np.int64),
        "raw_start_frame": np.asarray(raw_start, dtype=np.int64),
        "raw_end_frame": np.asarray(raw_end, dtype=np.int64),
    }
    if len(segment["stimulus"]) != len(segment["z"]) + embed_width - 1:
        raise ValueError("split-local projection does not align with its control segment")
    return segment


def _batch_sha256(batch: Any) -> str:
    arrays = {
        key: _array_sha256(np.asarray(getattr(batch, key)))
        for key in (
            "current", "delta", "history", "control_path", "tau_s", "trial_ids",
            "start_frame_indices", "start_occurrence_indices",
        )
    }
    return canonical_sha256(arrays)


def _support_summary(batch: Any) -> dict[str, Any]:
    assigned = np.asarray(batch.trial_ids, dtype=np.int64)
    trial_ids = sorted(int(value) for value in np.unique(assigned) if value >= 0)
    return {
        "transition_count": int(batch.size),
        "assigned_trial_block_count": len(trial_ids),
        "assigned_trial_ids": trial_ids,
        "unassigned_transition_count": int(np.count_nonzero(assigned < 0)),
    }


def _static_analysis_plan(design: Mapping[str, Any],
                          design_sha256: str) -> dict[str, Any]:
    return {
        "schema": "toyoshima_g3e_analysis_plan_v1",
        "status": "frozen_before_test_unlock",
        "evaluation_unit": "animal; seven independent biological units",
        "primary_metric": "32-draw predictive energy score",
        "secondary_proper_score": "Gaussian-moment conditional NLL, reported separately",
        "paired_contrast": "candidate model energy score minus M0 energy score; negative favors candidate",
        "within_animal_aggregation": (
            "Average interval-block scores within each recording and horizon; then average "
            "the repeated recordings within an animal and average the three model seeds; "
            "form M1-M0, M2-M0, and M3-M0 contrasts separately at each horizon."),
        "confirmatory_rule": {
            "test": "one-sided exact sign test on the seven animal-level energy-score contrasts at each horizon",
            "null": "the probability of an animal-level improvement is at most 0.5",
            "success": "candidate energy score strictly lower than M0; ties count as non-improvements",
            "horizons_s": [float(value) for value in HORIZONS],
            "no_horizon_shopping": True,
            "candidate_level_intersection_union_p": "maximum of the four horizon-specific exact sign-test p-values; every prespecified horizon must favor the candidate",
            "multiplicity": "Holm family-wise adjustment at alpha=0.05 across the three candidate models M1, M2, M3",
            "inferential_gate": "confirmatory p-values are computed only if all seven frozen animals have scorable results at all four horizons; no animal replacement",
            "cross_fold_magnitude_pooling": False,
            "only_cross_animal_inference": "sign indicators at the animal unit; report all seven numeric paired deltas separately and do not average/median coordinate-dependent deltas across folds",
        },
        "secondary_endpoints": {
            "scale_consistency": "report all levels 1/2/4/8/16/32 and Monte Carlo errors separately; descriptive only; no combined score",
            "free_run_wasserstein1": "within-interval W1 at 2/5/10 seconds; descriptive only",
            "20_second_free_run": "not estimable by frozen metadata and must not be computed",
            "no_composite_pass_score": True,
        },
        "paired_test_contract": {
            "same_animal_start_basis_projection_and_test_transitions_for_all_models": True,
            "test_neural_values_read_only_after_freeze_manifest": True,
            "fit_or_calibration_refit_after_test_unlock": False,
        },
        "claim_scope": (
            "Within-animal temporal generalization under a cross-animal TDE-RICA basis; "
            "not zero-shot dynamics migration. Claims are limited to the supplied "
            "cleandata_smoothened2 preprocessed arrays; upstream preprocessing provenance remains unverified."),
        "design_sha256": design_sha256,
    }


def prepare_and_fit(data_root: Path, design_path: Path, g3_protocol_path: Path,
                    profile_path: Path, output_dir: Path) -> dict[str, Any]:
    data_root = data_root.resolve()
    design_path = design_path.resolve()
    g3_protocol_path = g3_protocol_path.resolve()
    profile_path = profile_path.resolve()
    output_dir = output_dir.resolve()
    design, metadata = _load_metadata(data_root, design_path)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    source_g3_protocol = json.loads(g3_protocol_path.read_text(encoding="utf-8"))
    g3_protocol_sha = str(source_g3_protocol.get("protocol_sha256", ""))
    source_g3_protocol_body = {
        key: value for key, value in source_g3_protocol.items()
        if key != "protocol_sha256"
    }
    if canonical_sha256(source_g3_protocol_body) != g3_protocol_sha:
        raise ValueError("source G3 protocol embedded hash does not match its contents")
    g3_protocol_file_sha = sha256_file(g3_protocol_path)
    frozen_settings = design["paired_scoring"]["frozen_fit_settings"]
    if g3_protocol_sha != frozen_settings["protocol_sha256"]:
        raise ValueError("source G3 protocol hash differs from the frozen confirmation design")
    if int(profile["components"]) != DIMENSION or int(profile["embed_width"]) != 300:
        raise ValueError("fixed Toyoshima profile differs from the frozen 14D/300-frame basis")
    if tuple(float(value) for value in design["selection"]["frozen_evaluability_criteria"]["requested_horizons_s"]) != HORIZONS:
        raise ValueError("frozen confirmation horizon grid differs from the G3-E runner")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"G3-E output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bases").mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)

    design_sha256 = sha256_file(design_path)
    analysis_plan = _static_analysis_plan(design, design_sha256)
    analysis_sha = canonical_sha256(analysis_plan)
    analysis_plan["analysis_plan_sha256"] = analysis_sha
    write_json(output_dir / "analysis_plan.json", analysis_plan)
    protocol = {
        "schema": "toyoshima_g3e_fit_protocol_v1",
        "status": "frozen_before_test_unlock",
        "design_sha256": sha256_file(design_path),
        "source_g3_protocol_sha256": g3_protocol_sha,
        "source_g3_protocol_file_sha256": g3_protocol_file_sha,
        "manifest_sha256": sha256_file(data_root / "manifest.csv"),
        "profile_sha256": sha256_file(profile_path),
        "analysis_plan_sha256": analysis_sha,
        "selection": {
            "source_sample_ids": [str(value) for value in design["selection"]["source_sample_ids"]],
            "heldout_subjects": [str(value) for value in design["selection"]["heldout_animals"]],
            "grouping_key": "manifest.subject",
            "biological_n": 7,
            "no_replacement": True,
        },
        "fold_basis": {
            "source_sample_ids": [str(value) for value in design["selection"]["source_sample_ids"]],
            "fit_scope": "TDE-RICA on all other selected recordings' training prefixes; exclude every recording for the target manifest.subject",
            "normalization": "frozen_preprocessed; no added normalization",
            "seed": 42,
            "embed_width_frames": 300,
            "components": 14,
            "minimum_rank": 14,
            "rank_failure": "unscorable fold; no lower-rank fallback and no replacement animal",
            "common_projection": "one shared projection over basis channels present in every target recording for that animal",
            "coordinate_comparability": "within-animal paired contrasts only; no cross-fold coordinate or magnitude pooling",
        },
        "split": {
            "train_fraction": 0.6,
            "calibration_fraction_of_pretest_prefix": 0.2,
            "minimum_train_calibration_test_frames_each": 820,
            "history_count": 3,
            "control_knots": 5,
            "recording_clock": "record dt_s and derived frame_rate_hz for each target recording and checkpoint",
            "fit_range": "[0, fit_end)",
            "calibration_range": "[fit_end, test_start)",
            "test_range": "sealed until one-time E2 unlock",
        },
        "models": list(MODELS),
        "fit_mode": "finite_h",
        "horizons_s": list(HORIZONS),
        "seeds": list(SEEDS),
        "random_features": {
            "count": 48,
            "ridge": 5.0,
            "covariance_shrinkage": dict(frozen_settings["covariance_shrinkage"]),
            "fixed_ou_decay_s_inv": 0.7,
        },
        "evaluation": {
            "proper_score": "32-draw energy score; Gaussian-moment NLL separate",
            "scale_levels": [1, 2, 4, 8, 16, 32],
            "scale_path_count": 32,
            "scale_initial_context_count": 4,
            "scale_reference_steps": 32,
            "scale_bootstrap_draws": 100,
            "free_run_horizons_s": [2.0, 5.0, 10.0],
            "free_run_path_count": 24,
            "free_run_max_steps": 10,
            "20_second_free_run": "not estimable; do not compute",
            "composite_score": False,
        },
        "data_access": {
            "before_freeze_test_calcium_values_read": False,
            "before_freeze_test_stimulus_values_read": False,
            "full_source_calcium_file_hashes_computed": False,
            "fit_and_calibration_arrays_saved": False,
            "test_payload_paths_in_fit_protocol": False,
        },
        "claim_scope": analysis_plan["claim_scope"],
    }
    protocol_sha = canonical_sha256(protocol)
    protocol["protocol_sha256"] = protocol_sha
    write_json(output_dir / "protocol.json", protocol)

    access_log: list[dict[str, Any]] = []
    stimulus_access_log: list[dict[str, Any]] = []
    fold_manifest: dict[str, Any] = {}
    support_manifest: dict[str, Any] = {}
    model_entries: list[dict[str, Any]] = []
    selected_ids = [str(value) for value in design["selection"]["source_sample_ids"]]
    target_subjects = [str(value) for value in design["selection"]["heldout_animals"]]
    subject_to_ids: dict[str, list[str]] = {}
    for source_id in selected_ids:
        subject_to_ids.setdefault(metadata[source_id]["subject"], []).append(source_id)
    if set(subject_to_ids) != set(target_subjects) or any(
            source_id not in selected_ids for ids in subject_to_ids.values() for source_id in ids):
        raise ValueError("manifest subject grouping differs from the frozen seven-animal design")

    for target_subject in target_subjects:
        target_ids = subject_to_ids[target_subject]
        fold = _fit_fold_basis(
            target_subject, selected_ids, metadata, profile, data_root,
            output_dir / "bases", access_log,
        )
        fold_manifest[target_subject] = fold
        if fold["status"] != "scorable":
            continue
        basis_path = output_dir / fold["basis_file"]
        with np.load(basis_path, allow_pickle=False) as basis_values:
            projection = basis_values["projection"].copy()
            shared_names = tuple(map(str, basis_values["shared_channel_names"].tolist()))
        if projection.shape != (int(profile["embed_width"]) * len(shared_names), DIMENSION):
            raise ValueError(f"target {target_subject} projection has an invalid shape")

        fold_support = {}
        for source_id in target_ids:
            meta = dict(metadata[source_id])
            meta["data_root"] = data_root
            fit_end = int(meta["fit_end"])
            test_start = int(meta["test_start"])
            fit_calcium = _read_calcium_slice(meta, 0, fit_end, "target_fit", access_log)
            calibration_calcium = _read_calcium_slice(
                meta, fit_end, test_start, "target_calibration", access_log)
            fit_stimulus = _read_stimulus_slice(
                meta, 0, fit_end, "target_fit", stimulus_access_log)
            calibration_stimulus = _read_stimulus_slice(
                meta, fit_end, test_start, "target_calibration", stimulus_access_log)
            names = tuple(meta["channel_names"])
            fit_segment = _project_segment(
                fit_calcium, fit_stimulus, meta["trial_intervals"], 0, fit_end,
                float(meta["dt_s"]), names, shared_names, projection,
                int(profile["embed_width"]),
            )
            calibration_segment = _project_segment(
                calibration_calcium, calibration_stimulus, meta["trial_intervals"],
                fit_end, test_start, float(meta["dt_s"]), names, shared_names,
                projection, int(profile["embed_width"]),
            )
            fit_hash = _segment_sha256(fit_segment)
            calibration_hash = _segment_sha256(calibration_segment)
            training_batches = {}
            calibration_batches = {}
            native_lags = {}
            for horizon in HORIZONS:
                key = f"{horizon:g}"
                frozen_native = meta["record"]["native_lags"][key]
                lag_frames = int(frozen_native["frames"])
                actual_horizon = float(lag_frames * meta["dt_s"])
                relative_error = abs(actual_horizon - horizon) / horizon
                if relative_error > 0.03 or not math.isclose(
                        actual_horizon, float(frozen_native["actual_s"]), abs_tol=1e-8):
                    raise ValueError(f"sample {source_id} {horizon:g}s native lag differs from frozen metadata")
                native = {
                    "requested_horizon_s": horizon,
                    "native_lag_frames": lag_frames,
                    "actual_horizon_s": actual_horizon,
                    "relative_error": relative_error,
                }
                native_lags[key] = native
                batch_args = {
                    "lag_frames": lag_frames,
                    "history_count": int(protocol["split"]["history_count"]),
                    "control_knots": int(protocol["split"]["control_knots"]),
                    "recording_id": int(source_id),
                }
                train_batch = batch_from_segment(fit_segment, **batch_args)
                calibration_batch = batch_from_segment(calibration_segment, **batch_args)
                if train_batch.size < 2 or calibration_batch.size < 2:
                    raise ValueError(f"sample {source_id} {horizon:g}s has insufficient fit/calibration transitions")
                training_batches[key] = train_batch
                calibration_batches[key] = calibration_batch
            horizon_support = {}
            for key in native_lags:
                horizon_support[key] = {
                    "native_lag": native_lags[key],
                    "training": _support_summary(training_batches[key]),
                    "calibration": _support_summary(calibration_batches[key]),
                    "training_transition_sha256": _batch_sha256(training_batches[key]),
                    "calibration_transition_sha256": _batch_sha256(calibration_batches[key]),
                }
            fold_support[source_id] = {
                "subject_id": target_subject,
                "basis_id": fold["basis_id"],
                "dt_s": float(meta["dt_s"]),
                "frame_rate_hz": float(1.0 / meta["dt_s"]),
                "fit_segment_sha256": fit_hash,
                "calibration_segment_sha256": calibration_hash,
                "fit_raw_frames": [0, fit_end],
                "calibration_raw_frames": [fit_end, test_start],
                "horizons": horizon_support,
            }

            for seed in SEEDS:
                for horizon in HORIZONS:
                    key = f"{horizon:g}"
                    native = native_lags[key]
                    for kind in MODELS:
                        model = SpectralTransitionModel(
                            kind=kind,
                            seed=int(seed),
                            n_features=int(protocol["random_features"]["count"]),
                            ridge=float(protocol["random_features"]["ridge"]),
                            fit_mode="finite_h",
                        )
                        model.fit(training_batches[key])
                        calibration = fit_calibration_scale(model, calibration_batches[key])
                        directory = (output_dir / "models" / source_id / str(seed)
                                     / f"{horizon:g}s")
                        directory.mkdir(parents=True, exist_ok=True)
                        checkpoint_path = directory / f"{kind}.npz"
                        metadata_path = directory / f"{kind}.json"
                        np.savez_compressed(checkpoint_path, **model.checkpoint_arrays())
                        checkpoint_sha = sha256_file(checkpoint_path)
                        model_metadata = {
                            "schema": "toyoshima_g3e_checkpoint_v1",
                            "benchmark": "finite_h",
                            "fit_mode": "finite_h",
                            "model": kind,
                            "model_name": MODEL_NAMES[kind],
                            "sample_id": source_id,
                            "subject_id": target_subject,
                            "seed": int(seed),
                            "requested_horizon_s": horizon,
                            "actual_horizon_s": native["actual_horizon_s"],
                            "native_lag_frames": native["native_lag_frames"],
                            "dt_s": float(meta["dt_s"]),
                            "frame_rate_hz": float(1.0 / meta["dt_s"]),
                            "covariance_shrinkage": float(
                                frozen_settings["covariance_shrinkage"][kind]),
                            "fixed_ou_decay_s_inv": (
                                0.7 if kind in {
                                    "M1_ou_kda", "M2_nonlinear_kda",
                                    "M3_history_kda",
                                } else None
                            ),
                            "dimension": DIMENSION,
                            "random_feature_count": int(protocol["random_features"]["count"]),
                            "ridge": float(protocol["random_features"]["ridge"]),
                            "protocol_sha256": protocol_sha,
                            "analysis_plan_sha256": analysis_sha,
                            "basis_id": fold["basis_id"],
                            "basis_sha256": fold["coefficient_basis_sha256"],
                            "fit_segment_sha256": fit_hash,
                            "calibration_segment_sha256": calibration_hash,
                            "training_transition_sha256": horizon_support[key]["training_transition_sha256"],
                            "calibration_transition_sha256": horizon_support[key]["calibration_transition_sha256"],
                            "training_transition_count": int(training_batches[key].size),
                            "calibration_transition_count": int(calibration_batches[key].size),
                            "training_trial_block_count": horizon_support[key]["training"]["assigned_trial_block_count"],
                            "calibration_trial_block_count": horizon_support[key]["calibration"]["assigned_trial_block_count"],
                            "calibration": dict(calibration),
                            "fit_diagnostics": model.fit_diagnostics,
                            "test_data_used": False,
                            "checkpoint_file": checkpoint_path.relative_to(output_dir).as_posix(),
                            "checkpoint_sha256": checkpoint_sha,
                        }
                        write_json(metadata_path, model_metadata)
                        model_entries.append({
                            "benchmark": "finite_h",
                            "fit_mode": "finite_h",
                            "model": kind,
                            "sample_id": source_id,
                            "subject_id": target_subject,
                            "seed": int(seed),
                            "requested_horizon_s": horizon,
                            "checkpoint": checkpoint_path.relative_to(output_dir).as_posix(),
                            "checkpoint_sha256": checkpoint_sha,
                            "metadata": metadata_path.relative_to(output_dir).as_posix(),
                            "metadata_sha256": sha256_file(metadata_path),
                            "basis_id": fold["basis_id"],
                        })
        support_manifest[target_subject] = fold_support

    expected_checkpoint_count = sum(
        len(fold["target_recording_ids"])
        for fold in fold_manifest.values()
        if fold["status"] == "scorable"
    ) * len(MODELS) * len(SEEDS) * len(HORIZONS)
    checkpoint_keys = {
        (entry["sample_id"], entry["seed"], entry["requested_horizon_s"], entry["model"])
        for entry in model_entries
    }
    if len(model_entries) != expected_checkpoint_count or len(checkpoint_keys) != len(model_entries):
        raise RuntimeError("G3-E checkpoint grid is incomplete or contains duplicates")
    basis_manifest = {
        "schema": "toyoshima_g3e_basis_manifest_v1",
        "protocol_sha256": protocol_sha,
        "fold_count": len(fold_manifest),
        "scorable_fold_count": sum(fold["status"] == "scorable" for fold in fold_manifest.values()),
        "folds": fold_manifest,
        "pre_e2_access": {
            "calcium_test_values_read": False,
            "stimulus_test_values_read": False,
            "full_source_calcium_hashes_computed": False,
            "trial_interval_metadata_read": True,
            "test_outcome_arrays_written": False,
            "access_log": access_log,
            "stimulus_access_log": stimulus_access_log,
        },
    }
    write_json(output_dir / "basis_manifest.json", basis_manifest)
    support_report = {
        "schema": "toyoshima_g3e_training_support_v1",
        "protocol_sha256": protocol_sha,
        "subjects": support_manifest,
        "calibration_fitted_only_on_calibration_ranges": True,
        "test_signal_values_read": False,
    }
    write_json(output_dir / "training_support.json", support_report)
    model_manifest = {
        "schema": "toyoshima_g3e_model_manifest_v1",
        "protocol_sha256": protocol_sha,
        "analysis_plan_sha256": analysis_sha,
        "checkpoint_count": len(model_entries),
        "models": model_entries,
        "training_uses_test_data": False,
        "calibration_uses_only_target_calibration_segment": True,
        "non_diagonal_ou_fitted": False,
        "test_outcomes_unlocked": False,
    }
    write_json(output_dir / "models" / "manifest.json", model_manifest)
    freeze_manifest = {
        "schema": "toyoshima_g3e_freeze_manifest_v1",
        "status": "frozen_before_test_unlock",
        "protocol_sha256": protocol_sha,
        "analysis_plan_sha256": analysis_sha,
        "basis_manifest_sha256": sha256_file(output_dir / "basis_manifest.json"),
        "training_support_sha256": sha256_file(output_dir / "training_support.json"),
        "model_manifest_sha256": sha256_file(output_dir / "models" / "manifest.json"),
        "basis_fold_count": int(basis_manifest["fold_count"]),
        "scorable_fold_count": int(basis_manifest["scorable_fold_count"]),
        "checkpoint_count": len(model_entries),
        "expected_checkpoint_count_if_all_folds_scorable": 9 * len(MODELS) * len(SEEDS) * len(HORIZONS),
        "unscorable_folds": [subject for subject, fold in fold_manifest.items()
                              if fold["status"] != "scorable"],
        "test_neural_values_accessed": False,
        "test_stimulus_values_accessed": False,
        "test_signal_files_hashed": False,
        "checkpoint_grid_complete_for_scorable_folds": (
            len(model_entries) == expected_checkpoint_count),
        "no_replacement_animal": True,
    }
    write_json(output_dir / "freeze_manifest.json", freeze_manifest)
    return {
        "status": freeze_manifest["status"],
        "output_dir": str(output_dir),
        "protocol_sha256": protocol_sha,
        "analysis_plan_sha256": analysis_sha,
        "scorable_fold_count": freeze_manifest["scorable_fold_count"],
        "checkpoint_count": len(model_entries),
        "test_neural_values_accessed": False,
        "freeze_manifest": "freeze_manifest.json",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--g3-protocol", type=Path, default=DEFAULT_G3_PROTOCOL)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = prepare_and_fit(args.data_root, args.design, args.g3_protocol,
                             args.profile, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

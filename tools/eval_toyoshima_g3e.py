#!/usr/bin/env python3
"""Unlock G3-E test segments once, then score the frozen M0-M3 models."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    SpectralTransitionModel,
    batch_from_segment,
    canonical_sha256,
    free_run_report,
    load_npz,
    report_test_metrics,
    scale_consistency_report,
    sha256_file,
    write_json,
)
from brain_moe_pinn.diagnostics.toyoshima_transfer import (
    project_delay_windows,
    transition_frame_envelope,
)
from brain_moe_pinn.tools.prepare_toyoshima_g3e import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DESIGN,
    DEFAULT_G3_PROTOCOL,
    DEFAULT_OUTPUT,
    DEFAULT_PROFILE,
    HORIZONS,
    MODELS,
    SEEDS,
    _array_sha256,
    _basis_digest,
    _path_from_row,
    _clip_trials,
    _load_metadata,
    _segment_sha256,
)


def _verify_frozen_artifacts(output_dir: Path, data_root: Path,
                             design_path: Path) -> tuple[dict[str, Any], dict[str, Any],
                                                        dict[str, Any], dict[str, Any],
                                                        dict[str, dict[str, Any]]]:
    protocol_path = output_dir / "protocol.json"
    analysis_path = output_dir / "analysis_plan.json"
    freeze_path = output_dir / "freeze_manifest.json"
    basis_path = output_dir / "basis_manifest.json"
    support_path = output_dir / "training_support.json"
    models_path = output_dir / "models" / "manifest.json"
    for path in (protocol_path, analysis_path, freeze_path, basis_path, support_path, models_path):
        if not path.is_file():
            raise FileNotFoundError(f"G3-E freeze artifact is missing: {path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    basis_manifest = json.loads(basis_path.read_text(encoding="utf-8"))
    support = json.loads(support_path.read_text(encoding="utf-8"))
    model_manifest = json.loads(models_path.read_text(encoding="utf-8"))
    protocol_sha = str(protocol.get("protocol_sha256", ""))
    protocol_body = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    analysis_sha = str(analysis.get("analysis_plan_sha256", ""))
    analysis_body = {key: value for key, value in analysis.items()
                     if key != "analysis_plan_sha256"}
    if canonical_sha256(protocol_body) != protocol_sha:
        raise ValueError("G3-E protocol hash mismatch")
    if canonical_sha256(analysis_body) != analysis_sha:
        raise ValueError("G3-E analysis-plan hash mismatch")
    if (freeze.get("status") != "frozen_before_test_unlock"
            or freeze.get("protocol_sha256") != protocol_sha
            or freeze.get("analysis_plan_sha256") != analysis_sha
            or protocol.get("status") != "frozen_before_test_unlock"
            or analysis.get("status") != "frozen_before_test_unlock"):
        raise ValueError("G3-E artifacts are not frozen before the E2 test unlock")
    if (freeze.get("test_neural_values_accessed") is not False
            or freeze.get("test_stimulus_values_accessed") is not False
            or freeze.get("checkpoint_grid_complete_for_scorable_folds") is not True
            or freeze.get("no_replacement_animal") is not True
            or model_manifest.get("training_uses_test_data") is not False
            or model_manifest.get("test_outcomes_unlocked") is not False
            or model_manifest.get("non_diagonal_ou_fitted") is not False
            or protocol.get("data_access", {}).get(
                "before_freeze_test_calcium_values_read") is not False
            or protocol.get("data_access", {}).get(
                "before_freeze_test_stimulus_values_read") is not False):
        raise ValueError("freeze manifest does not attest sealed-test M0-M3 fitting")
    if (sha256_file(basis_path) != freeze.get("basis_manifest_sha256")
            or sha256_file(support_path) != freeze.get("training_support_sha256")
            or sha256_file(models_path) != freeze.get("model_manifest_sha256")):
        raise ValueError("G3-E freeze manifest hash mismatch")
    if (basis_manifest.get("protocol_sha256") != protocol_sha
            or support.get("protocol_sha256") != protocol_sha
            or model_manifest.get("protocol_sha256") != protocol_sha
            or model_manifest.get("analysis_plan_sha256") != analysis_sha):
        raise ValueError("G3-E phase artifacts disagree on the frozen protocol")
    if sha256_file(DEFAULT_PROFILE) != protocol.get("profile_sha256"):
        raise ValueError("fixed-basis profile changed after E1 freeze")
    source_protocol = json.loads(DEFAULT_G3_PROTOCOL.read_text(encoding="utf-8"))
    source_protocol_sha = str(source_protocol.get("protocol_sha256", ""))
    source_protocol_body = {
        key: value for key, value in source_protocol.items()
        if key != "protocol_sha256"
    }
    if (canonical_sha256(source_protocol_body) != source_protocol_sha
            or source_protocol_sha != protocol.get("source_g3_protocol_sha256")
            or sha256_file(DEFAULT_G3_PROTOCOL)
            != protocol.get("source_g3_protocol_file_sha256")):
        raise ValueError("source G3 protocol changed or failed its embedded hash after E1 freeze")

    design, metadata = _load_metadata(data_root.resolve(), design_path.resolve())
    if sha256_file(design_path) != protocol.get("design_sha256"):
        raise ValueError("confirmation design changed after E1 freeze")
    if sha256_file(data_root / "manifest.csv") != protocol.get("manifest_sha256"):
        raise ValueError("source manifest changed after E1 freeze")
    if len(basis_manifest.get("folds", {})) != 7:
        raise ValueError("G3-E freeze does not contain all seven target folds")

    expected_keys = set()
    fold_by_subject = basis_manifest["folds"]
    for subject, fold in fold_by_subject.items():
        if fold.get("status") == "scorable":
            if int(fold.get("projection_rank", 0)) != 14:
                raise ValueError(f"scorable fold {subject} does not have rank 14")
            basis_file = output_dir / str(fold["basis_file"])
            if not basis_file.is_file() or sha256_file(basis_file) != fold.get("basis_file_sha256"):
                raise ValueError(f"G3-E basis artifact hash mismatch for {subject}")
            with np.load(basis_file, allow_pickle=False) as values:
                coefficients = values["coefficients"]
                basis_names = tuple(map(str, values["basis_names"].tolist()))
                shared_names = tuple(map(str, values["shared_channel_names"].tolist()))
                projection = values["projection"]
            if _basis_digest(coefficients, basis_names) != fold.get("coefficient_basis_sha256"):
                raise ValueError(f"G3-E coefficient basis digest mismatch for {subject}")
            if _array_sha256(projection) != fold.get("projection_sha256"):
                raise ValueError(f"G3-E projection digest mismatch for {subject}")
            expected_basis_id = canonical_sha256({
                "target_subject": subject,
                "coefficient_basis_sha256": fold["coefficient_basis_sha256"],
                "shared_channel_names": list(shared_names),
                "projection_sha256": fold["projection_sha256"],
            })
            if expected_basis_id != fold.get("basis_id"):
                raise ValueError(f"G3-E basis ID mismatch for {subject}")
            for sample_id in fold["target_recording_ids"]:
                for seed in protocol["seeds"]:
                    for horizon in protocol["horizons_s"]:
                        for kind in protocol["models"]:
                            expected_keys.add((str(sample_id), int(seed), float(horizon), str(kind)))
        elif int(fold.get("projection_rank", 0)) >= 14:
            raise ValueError(f"unscorable fold {subject} has an inconsistent reported rank")
    entries = model_manifest.get("models", [])
    entries_by_key = {}
    for entry in entries:
        key = (str(entry["sample_id"]), int(entry["seed"]),
               float(entry["requested_horizon_s"]), str(entry["model"]))
        if key in entries_by_key:
            raise ValueError(f"duplicate G3-E checkpoint entry: {key}")
        entries_by_key[key] = entry
        if entry.get("benchmark") != "finite_h" or entry.get("fit_mode") != "finite_h":
            raise ValueError("G3-E model manifest contains a non-finite-horizon fit")
    if set(entries_by_key) != expected_keys or len(entries) != int(model_manifest["checkpoint_count"]):
        raise ValueError("G3-E checkpoint grid does not match every scorable fold")
    if int(freeze.get("checkpoint_count", -1)) != len(entries):
        raise ValueError("G3-E freeze checkpoint count differs from the model manifest")
    for entry in entries:
        checkpoint = output_dir / str(entry["checkpoint"])
        metadata_path = output_dir / str(entry["metadata"])
        if (not checkpoint.is_file() or sha256_file(checkpoint) != entry["checkpoint_sha256"]
                or not metadata_path.is_file()
                or sha256_file(metadata_path) != entry["metadata_sha256"]):
            raise ValueError(f"G3-E checkpoint or metadata hash mismatch: {entry['checkpoint']}")
        checkpoint_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (checkpoint_metadata.get("protocol_sha256") != protocol_sha
                or checkpoint_metadata.get("analysis_plan_sha256") != analysis_sha
                or checkpoint_metadata.get("basis_id") != entry.get("basis_id")
                or checkpoint_metadata.get("test_data_used") is not False):
            raise ValueError(f"G3-E checkpoint was not frozen on fit/calibration data: {entry['checkpoint']}")
    return protocol, analysis, freeze, basis_manifest, {
        "design": design,
        "metadata": metadata,
        "model_manifest": model_manifest,
        "entries_by_key": entries_by_key,
    }


def _read_test_segment(meta: Mapping[str, Any], basis_file: Path,
                       access_log: list[dict[str, Any]]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    test_start = int(meta["test_start"])
    frames = int(meta["frames"])
    if not test_start < frames:
        raise ValueError(f"sample {meta['source_sample_id']} has an empty test segment")
    calcium_map = np.load(meta["calcium_path"], mmap_mode="r", allow_pickle=False)
    expected_shape = (len(meta["channel_names"]), frames)
    if calcium_map.shape != expected_shape:
        raise ValueError(f"sample {meta['source_sample_id']} calcium shape differs from metadata")
    calcium = np.array(calcium_map[:, test_start:frames], dtype=np.float64, copy=True)
    mask_value = str(meta["row"].get("calcium_mask_file", ""))
    if mask_value:
        mask_path = _path_from_row(meta["data_root"], mask_value, "calcium_mask_file")
        mask_map = np.load(mask_path, mmap_mode="r", allow_pickle=False)
        if mask_map.shape != expected_shape:
            raise ValueError(f"sample {meta['source_sample_id']} calcium mask shape differs")
        valid = np.array(mask_map[:, test_start:frames], dtype=bool, copy=True)
        calcium[~valid] = np.nan
    access_entry = {
        "source_sample_id": str(meta["source_sample_id"]),
        "raw_frame_interval_half_open": [test_start, frames],
        "test_calcium_values_read": True,
        "test_stimulus_values_read": False,
        "test_calcium_slice_sha256": _array_sha256(calcium),
    }
    access_log.append(access_entry)
    control_map = np.load(meta["stimulus_path"], mmap_mode="r", allow_pickle=False)
    if control_map.shape == (1, frames):
        stimulus = np.array(control_map[0, test_start:frames], dtype=np.float64, copy=True)
    elif control_map.shape == (frames,):
        stimulus = np.array(control_map[test_start:frames], dtype=np.float64, copy=True)
    else:
        raise ValueError(f"sample {meta['source_sample_id']} stimulus shape differs from metadata")
    access_entry["test_stimulus_values_read"] = True
    access_entry["test_stimulus_slice_sha256"] = _array_sha256(stimulus)
    if not np.isfinite(stimulus).all():
        raise ValueError(f"sample {meta['source_sample_id']} test stimulus is not finite")
    basis = load_npz(basis_file)
    shared_names = tuple(map(str, basis["shared_channel_names"].tolist()))
    projection = np.asarray(basis["projection"], dtype=np.float64)
    z = project_delay_windows(
        calcium, tuple(meta["channel_names"]), shared_names, projection,
        embed_width=int(np.asarray(meta["profile"]["embed_width"])),
    )
    test_trials = _clip_trials(
        list(meta["trial_intervals"]), test_start, frames,
    )
    segment = {
        "z": np.asarray(z, dtype=np.float64),
        "stimulus": stimulus,
        "trial_intervals": np.asarray(test_trials, dtype=np.int64).reshape(-1, 2),
        "dt_s": np.asarray(meta["dt_s"], dtype=np.float64),
        "embed_width_frames": np.asarray(meta["profile"]["embed_width"], dtype=np.int64),
        "raw_start_frame": np.asarray(test_start, dtype=np.int64),
        "raw_end_frame": np.asarray(frames, dtype=np.int64),
    }
    if len(stimulus) != len(segment["z"]) + int(meta["profile"]["embed_width"]) - 1:
        raise ValueError("test projection does not align with the test control segment")
    return segment, {
        "status": "projected",
        "test_segment_sha256": _segment_sha256(segment),
        "test_calcium_slice_sha256": access_entry["test_calcium_slice_sha256"],
        "test_stimulus_slice_sha256": access_entry["test_stimulus_slice_sha256"],
        "test_raw_frame_interval_half_open": [test_start, frames],
    }


def unlock_test_data(data_root: Path, design_path: Path,
                     output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    data_root = data_root.resolve()
    design_path = design_path.resolve()
    protocol, analysis, freeze, basis_manifest, verified = _verify_frozen_artifacts(
        output_dir, data_root, design_path,
    )
    unlock_path = output_dir / "test_unlock.json"
    test_root = output_dir / "data" / "test"
    evaluation_outputs = [
        output_dir / "per_recording_metrics.json",
        output_dir / "scale_audit.json",
        output_dir / "animal_contrasts.json",
        output_dir / "g3e_decision.json",
    ]
    if unlock_path.exists() or any(path.exists() for path in evaluation_outputs):
        raise FileExistsError("G3-E test data or evaluation outputs were already unlocked")
    test_root.mkdir(parents=True, exist_ok=False)
    design = verified["design"]
    metadata = verified["metadata"]
    access_log = []
    sample_results = {}
    unlock = {
        "schema": "toyoshima_g3e_test_unlock_v1",
        "status": "unlock_started",
        "freeze_manifest_sha256": sha256_file(output_dir / "freeze_manifest.json"),
        "protocol_sha256": protocol["protocol_sha256"],
        "analysis_plan_sha256": analysis["analysis_plan_sha256"],
        "test_signal_values_loaded_after_freeze_only": True,
        "train_or_calibration_values_loaded": False,
        "samples": {},
    }
    write_json(unlock_path, unlock)
    for subject, fold in basis_manifest["folds"].items():
        for source_id in fold.get("target_recording_ids", []):
            if fold.get("status") != "scorable":
                sample_results[str(source_id)] = {
                    "status": "skipped_unscorable_basis",
                    "subject_id": subject,
                    "basis_rank": int(fold.get("projection_rank", 0)),
                    "test_neural_values_read": False,
                }
                continue
            meta = dict(metadata[str(source_id)])
            meta["data_root"] = data_root
            meta["profile"] = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
            basis_file = output_dir / str(fold["basis_file"])
            if not basis_file.is_file() or sha256_file(basis_file) != fold["basis_file_sha256"]:
                raise ValueError(f"frozen basis changed before test unlock: {subject}")
            try:
                segment, result = _read_test_segment(meta, basis_file, access_log)
                destination = test_root / f"{source_id}.npz"
                np.savez_compressed(destination, **segment)
                result["test_segment_file"] = destination.relative_to(output_dir).as_posix()
                result["test_segment_file_sha256"] = sha256_file(destination)
                result["subject_id"] = subject
                sample_results[str(source_id)] = result
            except (ValueError, OSError) as error:
                sample_results[str(source_id)] = {
                    "status": "unscorable_test_projection",
                    "subject_id": subject,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "test_neural_values_read": True,
                }
            unlock["samples"] = sample_results
            unlock["access_log"] = access_log
            unlock["status"] = "unlock_in_progress"
            write_json(unlock_path, unlock)
    unlock["status"] = "test_unlocked_once"
    unlock["samples"] = sample_results
    unlock["access_log"] = access_log
    unlock["test_segment_count"] = sum(
        result.get("status") == "projected" for result in sample_results.values())
    unlock["unscorable_test_projection_count"] = sum(
        result.get("status") == "unscorable_test_projection" for result in sample_results.values())
    unlock["skipped_unscorable_basis_count"] = sum(
        result.get("status") == "skipped_unscorable_basis" for result in sample_results.values())
    write_json(unlock_path, unlock)
    return {
        "status": unlock["status"],
        "freeze_manifest_sha256": unlock["freeze_manifest_sha256"],
        "test_segment_count": unlock["test_segment_count"],
        "unscorable_test_projection_count": unlock["unscorable_test_projection_count"],
        "skipped_unscorable_basis_count": unlock["skipped_unscorable_basis_count"],
        "test_payload_access_log_entries": len(access_log),
    }


def _load_frozen_model(output_dir: Path, entry: Mapping[str, Any],
                       protocol_sha: str) -> tuple[SpectralTransitionModel, dict[str, Any]]:
    checkpoint = output_dir / str(entry["checkpoint"])
    metadata_path = output_dir / str(entry["metadata"])
    if sha256_file(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"checkpoint hash mismatch: {entry['checkpoint']}")
    if sha256_file(metadata_path) != entry["metadata_sha256"]:
        raise ValueError(f"checkpoint metadata hash mismatch: {entry['metadata']}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("protocol_sha256") != protocol_sha or metadata.get("test_data_used") is not False:
        raise ValueError("checkpoint is not frozen on fit/calibration only")
    with np.load(checkpoint, allow_pickle=False) as values:
        arrays = {name: values[name].copy() for name in values.files}
    model = SpectralTransitionModel.from_checkpoint(
        kind=str(metadata["model"]),
        seed=int(metadata["seed"]),
        n_features=int(metadata["random_feature_count"]),
        ridge=float(metadata["ridge"]),
        arrays=arrays,
        diagnostics=metadata.get("fit_diagnostics", {}),
        fit_mode="finite_h",
    )
    return model, metadata


def _assigned_batch(batch: Any) -> Any:
    keep = np.asarray(batch.trial_ids, dtype=np.int64) >= 0
    if not np.any(keep):
        return None
    replacements = {
        name: np.asarray(getattr(batch, name))[keep]
        for name in (
            "current", "delta", "history", "control_path", "tau_s",
            "start_occurrence_indices", "start_frame_indices", "trial_ids",
        )
    }
    if batch.recording_ids is not None:
        replacements["recording_ids"] = np.asarray(batch.recording_ids)[keep]
    return replace(batch, **replacements)


def _load_projected_test_segment(output_dir: Path, unlock_entry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    path = output_dir / str(unlock_entry["test_segment_file"])
    if not path.is_file() or sha256_file(path) != unlock_entry.get("test_segment_file_sha256"):
        raise ValueError(f"unlocked test segment hash mismatch: {path.name}")
    segment = load_npz(path)
    expected_keys = {
        "z", "stimulus", "trial_intervals", "dt_s", "embed_width_frames",
        "raw_start_frame", "raw_end_frame",
    }
    if set(segment) != expected_keys:
        raise ValueError("unlocked test NPZ contains unexpected or raw-calcium data")
    z = np.asarray(segment["z"], dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 14 or not np.isfinite(z).all():
        raise ValueError("unlocked test coordinates are not finite 14D projections")
    return segment


def _metric_block_mean(result: Mapping[str, Any], metric: str) -> float | None:
    values = [float(block[metric]) for block in result.get("trial_block_scores", {}).values()
              if block.get(metric) is not None and math.isfinite(float(block[metric]))]
    return float(np.mean(values)) if values else None


def _exact_sign_p(improvements: int, n: int = 7) -> float:
    return float(sum(math.comb(n, count) for count in range(improvements, n + 1)) / (2 ** n))


def _holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * float(p_value)))
        adjusted[name] = running
    return adjusted


def _animal_summaries(design: Mapping[str, Any],
                      per_recording: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    samples_by_subject: dict[str, list[str]] = {}
    for sample_id, body in per_recording["subjects"].items():
        samples_by_subject.setdefault(str(body["subject_id"]), []).append(str(sample_id))
    frozen_animals = [str(value) for value in design["selection"]["heldout_animals"]]
    animals = {}
    all_deltas: dict[str, dict[str, dict[str, float]]] = {
        kind: {} for kind in MODELS if kind != "M0_affine_gaussian"
    }
    for subject in frozen_animals:
        sample_ids = sorted(samples_by_subject.get(subject, []))
        animal = {"subject_id": subject, "recording_ids": sample_ids, "horizons": {}}
        for horizon in HORIZONS:
            horizon_key = f"{horizon:g}"
            model_means: dict[str, dict[str, Any]] = {}
            paired_scores: dict[str, dict[tuple[str, int], dict[str, float]]] = {}
            for kind in MODELS:
                pairs: dict[tuple[str, int], dict[str, float]] = {}
                for sample_id in sample_ids:
                    record = per_recording["subjects"][sample_id]["horizons"].get(horizon_key, {})
                    if record.get("status") != "scored" or record.get("support_matches_design") is not True:
                        continue
                    for seed_key, seed_results in record.get("seed_results", {}).items():
                        result = seed_results.get(kind)
                        if not result or result.get("status") != "scored":
                            continue
                        energy = _metric_block_mean(result["proper_score"], "energy_score")
                        nll = _metric_block_mean(result["proper_score"], "nll")
                        if energy is None or nll is None:
                            continue
                        pairs[(sample_id, int(seed_key))] = {
                            "energy_score": energy,
                            "gaussian_moment_nll": nll,
                        }
                paired_scores[kind] = pairs
                energy_values = [value["energy_score"] for value in pairs.values()]
                nll_values = [value["gaussian_moment_nll"] for value in pairs.values()]
                model_means[kind] = {
                    "status": "scored" if energy_values else "unscorable",
                    "recording_seed_pair_count": len(pairs),
                    "recording_seed_energy_score_mean": (
                        float(np.mean(energy_values)) if energy_values else None),
                    "recording_seed_gaussian_moment_nll_mean": (
                        float(np.mean(nll_values)) if nll_values else None),
                    "aggregation": "mean interval-block score within each recording/seed, then equal-weight mean over recordings and seeds within this animal",
                }
            model_contrasts = {}
            baseline_pairs = paired_scores["M0_affine_gaussian"]
            for kind in MODELS:
                if kind == "M0_affine_gaussian":
                    continue
                candidate_pairs = paired_scores[kind]
                common_keys = sorted(set(baseline_pairs).intersection(candidate_pairs))
                energy_deltas = [candidate_pairs[key]["energy_score"]
                                 - baseline_pairs[key]["energy_score"] for key in common_keys]
                nll_deltas = [candidate_pairs[key]["gaussian_moment_nll"]
                              - baseline_pairs[key]["gaussian_moment_nll"] for key in common_keys]
                complete = len(common_keys) == len(sample_ids) * len(SEEDS) and bool(sample_ids)
                contrast = {
                    "status": "paired" if complete else "incomplete_support",
                    "paired_recording_seed_count": len(common_keys),
                    "expected_recording_seed_count": len(sample_ids) * len(SEEDS),
                    "energy_score_delta_candidate_minus_M0": (
                        float(np.mean(energy_deltas)) if complete else None),
                    "gaussian_moment_nll_delta_candidate_minus_M0": (
                        float(np.mean(nll_deltas)) if complete else None),
                    "per_recording_seed_energy_deltas": [
                        {"sample_id": key[0], "seed": key[1], "delta": value}
                        for key, value in zip(common_keys, energy_deltas)
                    ],
                }
                model_contrasts[kind] = contrast
                if complete:
                    all_deltas[kind].setdefault(horizon_key, {})[subject] = float(np.mean(energy_deltas))
            animal["horizons"][horizon_key] = {
                "models": model_means,
                "paired_contrasts": model_contrasts,
                "free_run_w1_by_model": {},
            }
            for kind in MODELS:
                free_values = []
                for sample_id in sample_ids:
                    record = per_recording["subjects"][sample_id]["horizons"].get(horizon_key, {})
                    for seed_results in record.get("seed_results", {}).values():
                        free = seed_results.get(kind, {}).get("free_run")
                        if free and free.get("status") == "scored":
                            values = [float(block["wasserstein_distance_mean_over_components"])
                                      for block in free.get("trial_block_values", [])
                                      if block.get("wasserstein_distance_mean_over_components") is not None]
                            if values:
                                free_values.append(float(np.mean(values)))
                animal["horizons"][horizon_key]["free_run_w1_by_model"][kind] = {
                    "recording_seed_mean": float(np.mean(free_values)) if free_values else None,
                    "recording_seed_count": len(free_values),
                    "inference": "descriptive only; no cross-animal magnitude pooling",
                }
        animals[subject] = animal

    complete_all = all(
        len(all_deltas[kind].get(f"{horizon:g}", {})) == 7
        for kind in all_deltas for horizon in HORIZONS
    )
    test_results = {}
    if complete_all:
        model_p_values = {}
        for kind in all_deltas:
            by_horizon = {}
            for horizon in HORIZONS:
                horizon_key = f"{horizon:g}"
                values = all_deltas[kind][horizon_key]
                ordered_deltas = [values[subject] for subject in frozen_animals]
                improvements = sum(value < 0.0 for value in ordered_deltas)
                by_horizon[horizon_key] = {
                    "animal_level_energy_score_deltas": {
                        subject: values[subject] for subject in frozen_animals
                    },
                    "improved_animals": int(improvements),
                    "biological_n": 7,
                    "one_sided_exact_sign_p": _exact_sign_p(improvements),
                }
            model_p_values[kind] = max(
                value["one_sided_exact_sign_p"] for value in by_horizon.values())
            test_results[kind] = {
                "horizons": by_horizon,
                "candidate_level_intersection_union_p": model_p_values[kind],
            }
        adjusted = _holm_adjust(model_p_values)
        for kind, result in test_results.items():
            result["holm_adjusted_p_across_three_candidate_models"] = adjusted[kind]
            result["benefit_established"] = adjusted[kind] < 0.05
        decision_status = (
            "benefit_established_for_at_least_one_candidate"
            if any(item["benefit_established"] for item in test_results.values())
            else "no_confirmatory_benefit_established"
        )
    else:
        decision_status = "descriptive_only_incomplete_seven_animal_grid"
        for kind in all_deltas:
            test_results[kind] = {
                "status": "not_tested",
                "reason": "all seven animals must be scorable at all four horizons",
            }
    animal_report = {
        "schema": "toyoshima_g3e_animal_contrasts_v1",
        "status": "complete" if complete_all else "incomplete",
        "evaluation_unit": "animal; seven independent biological units",
        "horizons_s": list(HORIZONS),
        "models": list(MODELS),
        "aggregation_contract": (
            "Average interval blocks within each recording and seed, then average repeated "
            "recordings and seeds within animal before paired contrasts. Numeric contrasts "
            "remain per animal; no cross-fold magnitude pooling."),
        "coordinate_dependent_score_deltas_pooled_across_folds": False,
        "animals": animals,
    }
    decision = {
        "schema": "toyoshima_g3e_decision_v1",
        "status": decision_status,
        "analysis_plan_sha256": None,
        "primary_metric": "32-draw predictive energy score",
        "no_horizon_shopping": True,
        "candidate_results": test_results,
        "interpretation": (
            "A non-significant or incomplete result does not establish equivalence or absence of benefit. "
            "Any positive finding is limited to within-animal temporal generalization under the "
            "cross-animal basis and the supplied preprocessed arrays."),
        "no_composite_score": True,
    }
    return animal_report, decision


def score_unlocked_test_data(data_root: Path, design_path: Path,
                             output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    data_root = data_root.resolve()
    design_path = design_path.resolve()
    protocol, analysis, freeze, basis_manifest, verified = _verify_frozen_artifacts(
        output_dir, data_root, design_path,
    )
    unlock_path = output_dir / "test_unlock.json"
    if not unlock_path.is_file():
        raise FileNotFoundError("G3-E test data have not been unlocked")
    unlock = json.loads(unlock_path.read_text(encoding="utf-8"))
    if (unlock.get("status") != "test_unlocked_once"
            or unlock.get("freeze_manifest_sha256") != sha256_file(output_dir / "freeze_manifest.json")
            or unlock.get("protocol_sha256") != protocol["protocol_sha256"]
            or unlock.get("analysis_plan_sha256") != analysis["analysis_plan_sha256"]):
        raise ValueError("G3-E test unlock does not match the frozen protocol")
    evaluation_outputs = [
        output_dir / "per_recording_metrics.json",
        output_dir / "scale_audit.json",
        output_dir / "animal_contrasts.json",
        output_dir / "g3e_decision.json",
    ]
    if any(path.exists() for path in evaluation_outputs):
        raise FileExistsError("G3-E scoring outputs already exist; the one-time evaluation is complete")
    design = verified["design"]
    metadata = verified["metadata"]
    entries_by_key = verified["entries_by_key"]
    per_recording: dict[str, Any] = {
        "schema": "toyoshima_g3e_per_recording_metrics_v1",
        "protocol_sha256": protocol["protocol_sha256"],
        "analysis_plan_sha256": analysis["analysis_plan_sha256"],
        "test_unlock_sha256": sha256_file(unlock_path),
        "evaluation_contract": {
            "test_segments_only": True,
            "train_arrays_loaded": False,
            "calibration_arrays_loaded": False,
            "raw_source_reads_during_scoring": False,
            "basis_refit_or_calibration_refit": False,
            "same_test_batch_for_all_models": True,
            "proper_score_uses_only_trial_assigned_transitions": True,
            "no_composite_score": True,
        },
        "subjects": {},
    }
    scale_audit: dict[str, Any] = {
        "schema": "toyoshima_g3e_scale_audit_v1",
        "protocol_sha256": protocol["protocol_sha256"],
        "analysis_plan_sha256": analysis["analysis_plan_sha256"],
        "levels": [1, 2, 4, 8, 16, 32],
        "path_count": 32,
        "initial_context_count": 4,
        "reference_steps": 32,
        "bootstrap_draws": 100,
        "entries": {},
    }
    design_records = {str(row["source_sample_id"]): row
                      for row in design["selection"]["recordings"]}
    for subject, fold in basis_manifest["folds"].items():
        for sample_id in fold.get("target_recording_ids", []):
            sample_id = str(sample_id)
            unlock_entry = unlock.get("samples", {}).get(sample_id, {})
            body = {
                "subject_id": subject,
                "status": unlock_entry.get("status", "missing_test_unlock"),
                "test_data_sha256": unlock_entry.get("test_segment_sha256"),
                "horizons": {},
            }
            per_recording["subjects"][sample_id] = body
            if fold.get("status") != "scorable" or unlock_entry.get("status") != "projected":
                continue
            segment = _load_projected_test_segment(output_dir, unlock_entry)
            body["status"] = "projected"
            body["test_segment_file"] = unlock_entry["test_segment_file"]
            sample_meta = metadata[sample_id]
            design_record = design_records[sample_id]
            body["recording_clock"] = {
                "dt_s": float(sample_meta["dt_s"]),
                "frame_rate_hz": float(1.0 / sample_meta["dt_s"]),
            }
            for horizon in HORIZONS:
                horizon_key = f"{horizon:g}"
                native = sample_meta["record"]["native_lags"][horizon_key]
                lag_frames = int(native["frames"])
                actual_horizon = float(lag_frames * sample_meta["dt_s"])
                full_batch = batch_from_segment(
                    segment,
                    lag_frames=lag_frames,
                    history_count=int(protocol["split"]["history_count"]),
                    control_knots=int(protocol["split"]["control_knots"]),
                    recording_id=int(sample_id),
                )
                test_start = int(np.asarray(segment["raw_start_frame"]).item())
                test_end = int(np.asarray(segment["raw_end_frame"]).item())
                envelope = transition_frame_envelope(full_batch, test_start, test_end)
                if (full_batch.size < 1 or envelope.get("status") != "contained"
                        or not envelope.get("no_future_calcium_leakage")
                        or not envelope.get("control_path_within_segment")):
                    body["horizons"][horizon_key] = {
                        "status": "unscorable_transition_envelope",
                        "requested_horizon_s": horizon,
                        "raw_frame_envelope": envelope,
                    }
                    continue
                batch = _assigned_batch(full_batch)
                if batch is None:
                    body["horizons"][horizon_key] = {
                        "status": "unscorable_no_trial_assigned_transitions",
                        "requested_horizon_s": horizon,
                        "raw_frame_envelope": envelope,
                    }
                    continue
                expected_blocks = int(
                    design_record["proper_score_blocks_by_horizon_s"][horizon_key])
                actual_blocks = len(np.unique(batch.trial_ids))
                support_matches = actual_blocks == expected_blocks
                horizon_result = {
                    "status": "scored",
                    "dt_s": float(sample_meta["dt_s"]),
                    "frame_rate_hz": float(1.0 / sample_meta["dt_s"]),
                    "requested_horizon_s": horizon,
                    "actual_horizon_s": actual_horizon,
                    "native_lag_frames": lag_frames,
                    "test_transition_count": int(batch.size),
                    "assigned_trial_block_count": int(actual_blocks),
                    "expected_trial_block_count_from_frozen_metadata": expected_blocks,
                    "support_matches_design": bool(support_matches),
                    "raw_frame_envelope": envelope,
                    "seed_results": {},
                }
                for seed in protocol["seeds"]:
                    seed_key = str(seed)
                    seed_results = {}
                    for kind in protocol["models"]:
                        key = (sample_id, int(seed), float(horizon), str(kind))
                        entry = entries_by_key[key]
                        model, checkpoint_metadata = _load_frozen_model(
                            output_dir, entry, protocol["protocol_sha256"],
                        )
                        if (checkpoint_metadata.get("basis_id") != fold.get("basis_id")
                                or int(checkpoint_metadata.get("native_lag_frames", -1)) != lag_frames
                                or checkpoint_metadata.get("sample_id") != sample_id
                                or checkpoint_metadata.get("subject_id") != subject):
                            raise ValueError(f"checkpoint differs from the paired test fold: {key}")
                        proper = report_test_metrics(
                            model, batch, subject_id=subject, seed=int(seed),
                            horizon_s=actual_horizon,
                            energy_draws=32,
                            bootstrap_draws=1000,
                        )
                        scale = scale_consistency_report(
                            model, batch, actual_horizon,
                            seed=int(seed) + 20011,
                            initial_count=4,
                            path_count=32,
                            reference_steps=32,
                            bootstrap_draws=100,
                        )
                        scale_key = f"{sample_id}|{seed}|{horizon_key}|{kind}"
                        scale_audit["entries"][scale_key] = scale
                        if horizon < 20.0:
                            free = free_run_report(
                                model, segment,
                                lag_frames=lag_frames,
                                horizon_s=horizon,
                                history_count=int(protocol["split"]["history_count"]),
                                control_knots=int(protocol["split"]["control_knots"]),
                                seed=int(seed) + 30011,
                                path_count=24,
                                rollout_steps=10,
                            )
                            expected_free_blocks = int(
                                design_record["free_run_by_horizon_s"][horizon_key]["usable_blocks"])
                            actual_free_blocks = len(free.get("trial_block_values", []))
                            free["expected_usable_blocks_from_frozen_metadata"] = expected_free_blocks
                            free["actual_usable_blocks"] = actual_free_blocks
                            free["support_matches_design"] = actual_free_blocks == expected_free_blocks
                            free.pop("covariance_drift", None)
                        else:
                            free = {
                                "status": "not_estimable_frozen_design",
                                "reason": "no 20-second test interval supports two within-interval rollout steps",
                                "computed": False,
                            }
                        seed_results[str(kind)] = {
                            "status": "scored",
                            "checkpoint_sha256": entry["checkpoint_sha256"],
                            "basis_id": fold["basis_id"],
                            "proper_score": proper,
                            "scale_consistency_key": scale_key,
                            "free_run": free,
                        }
                    horizon_result["seed_results"][seed_key] = seed_results
                body["horizons"][horizon_key] = horizon_result
    per_recording["subjects"] = dict(sorted(per_recording["subjects"].items()))
    write_json(output_dir / "per_recording_metrics.json", per_recording)
    write_json(output_dir / "scale_audit.json", scale_audit)
    animal_report, decision = _animal_summaries(design, per_recording)
    decision["analysis_plan_sha256"] = analysis["analysis_plan_sha256"]
    write_json(output_dir / "animal_contrasts.json", animal_report)
    write_json(output_dir / "g3e_decision.json", decision)
    return {
        "status": decision["status"],
        "recording_count": len(per_recording["subjects"]),
        "scale_audit_entry_count": len(scale_audit["entries"]),
        "outputs": [
            "per_recording_metrics.json", "scale_audit.json",
            "animal_contrasts.json", "g3e_decision.json",
        ],
        "loaded_train_or_calibration_arrays": False,
        "loaded_raw_sources_during_scoring": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("unlock", "score"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.stage == "unlock":
        result = unlock_test_data(args.data_root, args.design, args.output_dir)
    else:
        result = score_unlocked_test_data(args.data_root, args.design, args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

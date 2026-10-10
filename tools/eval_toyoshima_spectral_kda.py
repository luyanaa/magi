#!/usr/bin/env python3
"""Evaluate frozen direct Toyoshima spectral KDA checkpoints on test-only arrays."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from brain_moe_pinn.diagnostics.toyoshima_spectral_kda import (
    MODEL_NAMES,
    SpectralTransitionModel,
    batch_from_segment,
    hierarchical_block_summary,
    load_npz,
    report_test_metrics,
    scale_consistency_report,
    sha256_file,
    verify_protocol,
    write_json,
    free_run_report,
)
from brain_moe_pinn.diagnostics.toyoshima_transfer import transition_frame_envelope




def _finite_checkpoint_key(entry: Mapping[str, Any]) -> tuple[str, int, float, str]:
    return (str(entry["sample_id"]), int(entry["seed"]),
            float(entry["requested_horizon_s"]), str(entry["model"]))


def _shared_checkpoint_key(entry: Mapping[str, Any]) -> tuple[str, int, str]:
    return (str(entry["sample_id"]), int(entry["seed"]), str(entry["model"]))


def _load_frozen_model(output_dir: Path, entry: Mapping[str, Any],
                       protocol_sha: str, *, benchmark: str,
                       fit_mode: str) -> tuple[SpectralTransitionModel, dict[str, Any]]:
    if entry.get("benchmark") != benchmark or entry.get("fit_mode") != fit_mode:
        raise ValueError("model manifest benchmark/fit mode mismatch")
    checkpoint = output_dir / str(entry["checkpoint"])
    metadata_path = output_dir / str(entry["metadata"])
    if not checkpoint.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("model manifest references a missing checkpoint")
    if sha256_file(checkpoint) != entry["checkpoint_sha256"]:
        raise ValueError(f"checkpoint hash mismatch: {entry['checkpoint']}")
    if sha256_file(metadata_path) != entry["metadata_sha256"]:
        raise ValueError(f"checkpoint metadata hash mismatch: {entry['metadata']}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("protocol_sha256") != protocol_sha:
        raise ValueError("checkpoint was not trained against the frozen evaluation protocol")
    if metadata.get("checkpoint_sha256") != entry["checkpoint_sha256"]:
        raise ValueError("checkpoint metadata and model manifest disagree")
    for name in ("benchmark", "fit_mode", "sample_id", "seed", "model"):
        if metadata.get(name) != entry.get(name):
            raise ValueError(f"checkpoint metadata and manifest disagree on {name}")
    if benchmark == "finite_h":
        if metadata.get("requested_horizon_s") != entry.get("requested_horizon_s"):
            raise ValueError("checkpoint metadata and manifest disagree on requested horizon")
    elif (metadata.get("requested_horizon_s") is not None
          or entry.get("requested_horizon_s") is not None
          or metadata.get("fit_horizons_s") != entry.get("fit_horizons_s")):
        raise ValueError("shared-generator checkpoint horizon metadata mismatch")
    with np.load(checkpoint, allow_pickle=False) as values:
        arrays = {name: values[name].copy() for name in values.files}
    model = SpectralTransitionModel.from_checkpoint(
        kind=str(metadata["model"]),
        seed=int(metadata["seed"]),
        n_features=int(metadata["random_feature_count"]),
        ridge=float(metadata["ridge"]),
        arrays=arrays,
        diagnostics=metadata.get("fit_diagnostics", {}),
        fit_mode=fit_mode,
    )
    return model, metadata


def _load_test_segment(path: Path, expected_hash: str) -> dict[str, np.ndarray]:
    if not path.is_file() or sha256_file(path) != expected_hash:
        raise ValueError(f"test-only projected data hash mismatch: {path.name}")
    segment = load_npz(path)
    required = {"z", "stimulus", "trial_intervals", "dt_s", "embed_width_frames",
                "raw_start_frame", "raw_end_frame"}
    if set(segment) != required:
        raise ValueError("test NPZ has unexpected content; evaluator accepts test-only projected arrays")
    z = np.asarray(segment["z"], dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 14 or not np.isfinite(z).all():
        raise ValueError("test occurrences must be finite 14D projected TDE-RICA coordinates")
    if "calcium" in segment or "basis" in segment:
        raise ValueError("test NPZ must not contain raw calcium or a basis")
    return segment


def _aggregate_metric(per_subject: Mapping[str, Any], model_kind: str,
                      horizon_key: str, metric: str,
                      *, coverage_level: str | None = None,
                      draws: int = 1000, seed: int = 42) -> dict[str, Any]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    subject_ids = {sample_id: body["subject_id"]
                   for sample_id, body in per_subject["subjects"].items()}
    for sample_id, subject in subject_ids.items():
        for seed_key, horizons in per_subject["subjects"][sample_id]["results"].items():
            record = horizons.get(horizon_key, {}).get(model_kind)
            if not record:
                continue
            for trial_id, block in record.get("trial_block_scores", {}).items():
                value = (block.get("interval_coverage", {}).get(coverage_level)
                         if coverage_level is not None else block.get(metric))
                if value is not None and np.isfinite(value):
                    grouped[(sample_id, int(trial_id))].append(float(value))
    values, animals, trials = [], [], []
    for (sample_id, trial_id), per_seed_values in sorted(grouped.items()):
        values.append(float(np.mean(per_seed_values)))
        animals.append(str(subject_ids[sample_id]))
        trials.append(trial_id)
    return hierarchical_block_summary(values, animals, trials,
                                     draws=draws, seed=seed)


def _aggregate_free_run(per_subject: Mapping[str, Any], model_kind: str,
                        horizon_key: str, metric: str,
                        *, draws: int = 1000, seed: int = 42) -> dict[str, Any]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    subject_ids = {sample_id: body["subject_id"]
                   for sample_id, body in per_subject["subjects"].items()}
    for sample_id, body in per_subject["subjects"].items():
        for horizons in body["results"].values():
            record = horizons.get(horizon_key, {}).get(model_kind)
            if not record:
                continue
            for block in record.get("free_run", {}).get("trial_block_values", []):
                value = block.get(metric)
                if value is not None and np.isfinite(value):
                    grouped[(sample_id, int(block["trial_id"]))].append(float(value))
    values, animals, trials = [], [], []
    for (sample_id, trial_id), per_seed_values in sorted(grouped.items()):
        values.append(float(np.mean(per_seed_values)))
        animals.append(str(subject_ids[sample_id]))
        trials.append(trial_id)
    return hierarchical_block_summary(values, animals, trials,
                                     draws=draws, seed=seed)


def _aggregate_scale(scale_audit: Mapping[str, Any], model_kind: str,
                     horizon_key: str, benchmark: str, *,
                     draws: int, seed: int) -> dict[str, Any]:
    grouped: dict[tuple[str, int, int, str], list[float]] = defaultdict(list)
    normalized: dict[tuple[str, int, int, str], list[float]] = defaultdict(list)
    for key, report in scale_audit["entries"].items():
        key_benchmark, sample_id, _, horizon_text, kind = key.split("|")
        if (key_benchmark != benchmark or kind != model_kind
                or horizon_text != horizon_key):
            continue
        for level, level_report in report.get("levels", {}).items():
            for name, observable in level_report.get("observables", {}).items():
                if name.startswith("sin("):
                    family = "sin(s_i)"
                elif name.startswith("exp("):
                    family = "exp(-||s||^2/c)"
                elif "*" in name:
                    family = "s_i*s_j"
                else:
                    family = "s_i"
                for trial_text, block in observable.get("trial_block_values", {}).items():
                    group_key = (sample_id, int(trial_text), int(level), family)
                    grouped[group_key].append(float(block["absolute_error"]))
                    normalized[group_key].append(abs(float(block["normalized_error"])))
    cohort = scale_audit.get("cohort_subject_ids", {})
    families = sorted({key[3] for key in grouped})
    levels = sorted({key[2] for key in grouped})
    result: dict[str, Any] = {}
    for level in levels:
        result[str(level)] = {}
        for family in families:
            rows = [(sample_id, trial_id) for sample_id, trial_id, item_level, item_family
                    in grouped if item_level == level and item_family == family]
            unique_rows = sorted(set(rows))
            absolute_values = [float(np.mean(grouped[(sample, trial, level, family)]))
                               for sample, trial in unique_rows]
            normalized_values = [float(np.mean(normalized[(sample, trial, level, family)]))
                                 for sample, trial in unique_rows]
            animals = [str(cohort[sample]) for sample, _ in unique_rows]
            trials = [trial for _, trial in unique_rows]
            result[str(level)][family] = {
                "mean_absolute_error": hierarchical_block_summary(
                    absolute_values, animals, trials, draws=draws, seed=seed + level),
                "mean_absolute_normalized_error": hierarchical_block_summary(
                    normalized_values, animals, trials, draws=draws,
                    seed=seed + level + 1),
            }
    return result




def _aggregate_covariance_drift(
    per_subject: Mapping[str, Any],
    model_kind: str,
    horizon_key: str,
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    subject_ids = {
        sample_id: body["subject_id"]
        for sample_id, body in per_subject["subjects"].items()
    }
    grouped: dict[tuple[str, int, int, str], list[float]] = defaultdict(list)
    for sample_id, body in per_subject["subjects"].items():
        for horizons in body["results"].values():
            record = horizons.get(horizon_key, {}).get(model_kind)
            if not record:
                continue
            drift = record.get("free_run", {}).get("covariance_drift", {})
            for trial in drift.get("trial_blocks", []):
                trial_id = int(trial["trial_id"])
                for step, covariance in trial.get("lag_covariances", {}).items():
                    if covariance.get("status") != "scored":
                        continue
                    for metric in (
                        "U_norm_squared", "V_norm_squared", "cross_term",
                        "total_norm_squared",
                    ):
                        grouped[(sample_id, trial_id, int(step), metric)].append(
                            float(covariance[metric]))
    lag_steps = sorted({key[2] for key in grouped})
    result: dict[str, Any] = {
        "status": "scored" if grouped else "no_scored_covariance_lags",
        "uncertainty_unit": "animals, then within-trial blocks; seeds averaged per block",
        "trial_condition_status": "not_identifiable_from_interval_only_annotations",
        "lag_steps": {},
    }
    for step in lag_steps:
        result["lag_steps"][str(step)] = {}
        for metric in ("U_norm_squared", "V_norm_squared", "cross_term",
                       "total_norm_squared"):
            rows = sorted({
                (sample_id, trial_id)
                for sample_id, trial_id, item_step, item_metric in grouped
                if item_step == step and item_metric == metric
            })
            values = [
                float(np.mean(grouped[(sample_id, trial_id, step, metric)]))
                for sample_id, trial_id in rows
            ]
            animals = [str(subject_ids[sample_id]) for sample_id, _ in rows]
            trials = [trial_id for _, trial_id in rows]
            result["lag_steps"][str(step)][metric] = hierarchical_block_summary(
                values, animals, trials, draws=draws,
                seed=seed + step + len(metric))
    return result


def _aggregate_report(per_subject: Mapping[str, Any], scale_audit: Mapping[str, Any],
                      protocol_sha: str, *, bootstrap_draws: int,
                      benchmark: str) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "toyoshima_spectral_kda_aggregate_report_v1",
        "protocol_sha256": protocol_sha,
        "benchmark": benchmark,
        "animal_count": len(per_subject["subjects"]),
        "seed_count": len(per_subject["protocol"]["seeds"]),
        "no_composite_score": True,
        "uncertainty_unit": "animals, then whole trial blocks; seeds are averaged within animal/trial",
        "results": {},
    }
    if benchmark == "finite_h":
        model_kinds = per_subject["protocol"]["benchmarks"]["finite_h"]["models"]
    else:
        model_kinds = per_subject["protocol"]["benchmarks"]["shared_generator"]["models"]
    for requested in per_subject["protocol"]["horizons_s"]:
        horizon_key = str(requested)
        for model_kind in model_kinds:
            fidelity = {
                metric: _aggregate_metric(
                    per_subject, model_kind, horizon_key, metric,
                    draws=bootstrap_draws,
                    seed=42 + int(requested * 100) + len(metric))
                for metric in ("nll", "energy_score", "conditional_mean_error")
            }
            coverage = {
                level: _aggregate_metric(
                    per_subject, model_kind, horizon_key, "",
                    coverage_level=level, draws=bootstrap_draws,
                    seed=42 + int(requested * 100) + int(float(level) * 1000))
                for level in ("0.5", "0.8", "0.95")
            }
            free_run = {
                metric: _aggregate_free_run(
                    per_subject, model_kind, horizon_key, metric,
                    draws=bootstrap_draws, seed=61 + int(requested * 100))
                for metric in ("acf_profile_mse",
                               "wasserstein_distance_mean_over_components",
                               "distribution_mean_abs_difference",
                               "distribution_std_abs_difference")
            }
            scale = _aggregate_scale(
                scale_audit, model_kind, horizon_key, benchmark,
                draws=bootstrap_draws, seed=73 + int(requested * 100))
            scales = []
            for body in per_subject["subjects"].values():
                for seed_results in body["results"].values():
                    record = seed_results.get(horizon_key, {}).get(model_kind)
                    if record:
                        scales.append(float(record["calibration"][
                            "covariance_scale_fit_on_calibration_only"]))
            covariance_drift = _aggregate_covariance_drift(
                per_subject, model_kind, horizon_key,
                draws=bootstrap_draws, seed=89 + int(requested * 100))
            report["results"].setdefault(horizon_key, {})[model_kind] = {
                "data_fidelity": fidelity,
                "interval_coverage": coverage,
                "scale_consistency": scale,
                "free_run": free_run,
                "covariance_drift": covariance_drift,
                "calibration": {
                    "mean_covariance_scale_over_animal_seed_fits": (
                        float(np.mean(scales)) if scales else None),
                    "covariance_scale_range": (
                        [float(np.min(scales)), float(np.max(scales))] if scales else None),
                    "test_coverage_reported_separately": True,
                },
            }
    return report


def evaluate(protocol_path: Path, *, output_dir: Path | None = None,
             bootstrap_draws: int = 1000, overwrite: bool = False) -> dict[str, Any]:
    protocol_path = Path(protocol_path).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else protocol_path.parent
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = verify_protocol(protocol)
    if protocol.get("gate_status") != "passed" or not protocol.get("evaluation", {}).get(
            "eval_must_not_load_train_calibration_or_raw_sources"):
        raise ValueError("evaluation protocol is missing its passed frozen-data gate")
    evaluation_outputs = [
        output_dir / "per_subject_metrics.json",
        output_dir / "scale_audit.json",
        output_dir / "aggregate_report.json",
    ]
    if not overwrite and any(
            path.exists() or path.is_symlink() for path in evaluation_outputs):
        raise FileExistsError(
            "G3 evaluation reports already exist; pass --overwrite to replace them")
    provenance_path = output_dir / protocol["data"]["provenance_file"]
    if (not provenance_path.is_file()
            or sha256_file(provenance_path) != protocol["data"]["provenance_sha256"]):
        raise ValueError("frozen data provenance hash mismatch")
    data_provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if data_provenance.get("schema") != "toyoshima_projected_occurrence_data_provenance_v1":
        raise ValueError("frozen data provenance schema mismatch")
    model_manifest_path = output_dir / "models" / "manifest.json"
    model_manifest = json.loads(model_manifest_path.read_text(encoding="utf-8"))
    if model_manifest.get("protocol_sha256") != protocol_sha:
        raise ValueError("model manifest protocol hash differs from frozen protocol")
    if model_manifest.get("training_uses_test_data") is not False:
        raise ValueError("model manifest does not attest train/calibration-only fitting")

    expected_finite = {
        (sample, int(seed), float(horizon), model)
        for sample in protocol["cohort"]["sample_ids"]
        for seed in protocol["seeds"]
        for horizon in protocol["horizons_s"]
        for model in protocol["models"]
    }
    expected_shared = {
        (sample, int(seed), model)
        for sample in protocol["cohort"]["sample_ids"]
        for seed in protocol["seeds"]
        for model in protocol["benchmarks"]["shared_generator"]["models"]
    }
    finite_entries: dict[tuple[str, int, float, str], Mapping[str, Any]] = {}
    shared_entries: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for entry in model_manifest["models"]:
        benchmark = entry.get("benchmark")
        if benchmark == "finite_h" and entry.get("fit_mode") == "finite_h":
            key = _finite_checkpoint_key(entry)
            finite_entries[key] = entry
        elif benchmark == "shared_generator" and entry.get("fit_mode") == "shared_generator":
            if entry.get("requested_horizon_s") is not None:
                raise ValueError("shared-generator manifest entry must not select a single horizon")
            horizons = [float(value) for value in entry.get("fit_horizons_s", [])]
            if horizons != [float(value) for value in
                            protocol["benchmarks"]["shared_generator"]["training_horizons_s"]]:
                raise ValueError("shared-generator manifest entry has unexpected fit horizons")
            expected_path = (Path("models") / "shared_generator" /
                             str(entry["sample_id"]) / str(entry["seed"]) /
                             "all" / f"{entry['model']}.npz")
            if Path(str(entry["checkpoint"])) != expected_path:
                raise ValueError("shared-generator checkpoint is outside its canonical path")
            key = _shared_checkpoint_key(entry)
            shared_entries[key] = entry
        else:
            raise ValueError("model manifest entry has inconsistent benchmark and fit mode")
    if (set(finite_entries) != expected_finite or set(shared_entries) != expected_shared
            or len(finite_entries) + len(shared_entries)
            != int(model_manifest["checkpoint_count"])
            or len(model_manifest["models"]) != len(finite_entries) + len(shared_entries)):
        raise ValueError("model manifest does not contain complete finite and shared grids")

    per_subject: dict[str, Any] = {
        "schema": "toyoshima_spectral_kda_per_subject_metrics_v1",
        "protocol_sha256": protocol_sha,
        "protocol": protocol,
        "subjects": {},
        "evaluation_contract": {
            "loaded_sources": [
                "protocol.json", "data_provenance.json", "models/", "data/test/*.npz"],
            "train_arrays_loaded": False,
            "calibration_arrays_loaded": False,
            "raw_calcium_loaded": False,
            "basis_refit_or_loaded": False,
            "training_covariance_summary_loaded": True,
            "predictive_fidelity_scale_calibration_metrics_use_test_split_only": True,
            "covariance_drift_uses_frozen_train_summary": True,
            "no_composite_score": True,
        },
    }
    scale_audit: dict[str, Any] = {
        "schema": "toyoshima_spectral_kda_scale_audit_v1",
        "protocol_sha256": protocol_sha,
        "cohort_subject_ids": dict(zip(
            protocol["cohort"]["sample_ids"], protocol["cohort"]["subject_ids"])),
        "entries": {},
        "scale_refinement_levels": protocol["evaluation"]["scale_levels"],
        "reference_grid_steps": protocol["evaluation"]["scale_reference_grid_steps"],
        "fixed_test_functions": ["s_i", "s_i*s_j for i<=j", "sin(s_i)",
                                  "exp(-||s||^2/c)"],
    }

    test_segments = {}
    for sample_id in protocol["cohort"]["sample_ids"]:
        test_path = output_dir / protocol["data"]["test_files"][sample_id]
        test_hash = protocol["data"]["sha256"]["test"][sample_id]
        test_segment = _load_test_segment(test_path, test_hash)
        test_segments[sample_id] = test_segment
        subject_id = protocol["cohort"]["subject_ids"][
            protocol["cohort"]["sample_ids"].index(sample_id)]
        per_subject["subjects"][sample_id] = {
            "subject_id": subject_id,
            "test_data_sha256": test_hash,
            "results": {},
            "shared_generator_results": {},
        }
        for seed in protocol["seeds"]:
            seed_key = str(seed)
            per_subject["subjects"][sample_id]["results"][seed_key] = {}
            per_subject["subjects"][sample_id]["shared_generator_results"][seed_key] = {}
            shared_models: dict[str, tuple[SpectralTransitionModel, Mapping[str, Any],
                                           Mapping[str, Any]]] = {}
            for requested_horizon in protocol["horizons_s"]:
                horizon_key = str(requested_horizon)
                native = protocol["native_lags"][sample_id][horizon_key]
                lag_frames = int(native["native_lag_frames"])
                actual_horizon_s = float(native["actual_horizon_s"])
                train_lag_covariances = data_provenance["subjects"][sample_id][
                    "c5_train_lag_covariances"][horizon_key]
                batch = batch_from_segment(
                    test_segment, lag_frames=lag_frames,
                    history_count=protocol["split"]["history_count"],
                    control_knots=protocol["split"]["control_knots"],
                )
                raw_start = int(np.asarray(test_segment["raw_start_frame"]).item())
                raw_end = int(np.asarray(test_segment["raw_end_frame"]).item())
                envelope = transition_frame_envelope(batch, raw_start, raw_end)
                if (batch.size < 1 or envelope.get("status") != "contained"
                        or not envelope.get("no_future_calcium_leakage")
                        or not envelope.get("control_path_within_segment")):
                    raise ValueError("test-only transition batch violates frozen split envelope")
                per_subject["subjects"][sample_id]["results"][seed_key][horizon_key] = {
                    "requested_horizon_s": float(requested_horizon),
                    "actual_horizon_s": actual_horizon_s,
                    "native_lag_frames": lag_frames,
                    "test_transition_count": int(batch.size),
                    "raw_frame_envelope": envelope,
                }
                for model_kind in protocol["models"]:
                    entry = finite_entries[
                        (sample_id, int(seed), float(requested_horizon), model_kind)]
                    model, metadata = _load_frozen_model(
                        output_dir, entry, protocol_sha,
                        benchmark="finite_h", fit_mode="finite_h")
                    if (metadata["sample_id"] != sample_id
                            or int(metadata["seed"]) != int(seed)
                            or int(metadata["native_lag_frames"]) != lag_frames
                            or int(metadata["dimension"]) != 14):
                        raise ValueError("checkpoint metadata differs from the frozen cohort grid")
                    result = report_test_metrics(
                        model, batch, subject_id=subject_id, seed=int(seed),
                        horizon_s=actual_horizon_s,
                        energy_draws=int(protocol["evaluation"]["energy_score_draws"]),
                        bootstrap_draws=bootstrap_draws,
                    )
                    scale = scale_consistency_report(
                        model, batch, actual_horizon_s,
                        seed=int(seed) + 20011,
                        initial_count=int(protocol["evaluation"]["scale_initial_contexts"]),
                        path_count=int(protocol["evaluation"]["scale_path_count"]),
                        reference_steps=int(protocol["evaluation"]["scale_reference_grid_steps"]),
                        bootstrap_draws=int(protocol["evaluation"]["scale_bootstrap_draws"]),
                    )
                    free = free_run_report(
                        model, test_segment, lag_frames=lag_frames,
                        horizon_s=float(requested_horizon),
                        history_count=protocol["split"]["history_count"],
                        control_knots=protocol["split"]["control_knots"],
                        seed=int(seed) + 30011,
                        train_lag_covariances=train_lag_covariances,
                    )
                    result["scale_consistency"] = {
                        "status": "computed",
                        "scale_audit_key": (
                            f"finite_h|{sample_id}|{seed}|{horizon_key}|{model_kind}"),
                        "refinement_trends": scale["refinement_trends"],
                        "reference": scale["reference"],
                    }
                    result["free_run"] = free
                    result["calibration"].update({
                        "calibration_transition_count": metadata["calibration"][
                            "calibration_transition_count"],
                        "calibration_mean_mahalanobis_before": metadata["calibration"][
                            "mean_mahalanobis_before"],
                        "interval_coverage_test_only": True,
                    })
                    result["checkpoint_sha256"] = entry["checkpoint_sha256"]
                    per_subject["subjects"][sample_id]["results"][seed_key][
                        horizon_key][model_kind] = result
                    scale_audit["entries"][result["scale_consistency"][
                        "scale_audit_key"]] = scale
                for model_kind in protocol["benchmarks"]["shared_generator"]["models"]:
                    if model_kind not in shared_models:
                        entry = shared_entries[(sample_id, int(seed), model_kind)]
                        model, metadata = _load_frozen_model(
                            output_dir, entry, protocol_sha,
                            benchmark="shared_generator", fit_mode="shared_generator")
                        if (metadata["sample_id"] != sample_id
                                or int(metadata["seed"]) != int(seed)
                                or int(metadata["dimension"]) != 14
                                or [float(value) for value in metadata["fit_horizons_s"]]
                                != [float(value) for value in
                                    protocol["benchmarks"]["shared_generator"][
                                        "training_horizons_s"]]):
                            raise ValueError(
                                "shared-generator metadata differs from the frozen cohort grid")
                        shared_models[model_kind] = (model, metadata, entry)
                    model, metadata, entry = shared_models[model_kind]
                    result = report_test_metrics(
                        model, batch, subject_id=subject_id, seed=int(seed),
                        horizon_s=actual_horizon_s,
                        energy_draws=int(protocol["evaluation"]["energy_score_draws"]),
                        bootstrap_draws=bootstrap_draws,
                    )
                    scale = scale_consistency_report(
                        model, batch, actual_horizon_s,
                        seed=int(seed) + 20011,
                        initial_count=int(protocol["evaluation"]["scale_initial_contexts"]),
                        path_count=int(protocol["evaluation"]["scale_path_count"]),
                        reference_steps=int(
                            protocol["evaluation"]["scale_reference_grid_steps"]),
                        bootstrap_draws=int(protocol["evaluation"]["scale_bootstrap_draws"]),
                    )
                    free = free_run_report(
                        model, test_segment, lag_frames=lag_frames,
                        horizon_s=float(requested_horizon),
                        history_count=protocol["split"]["history_count"],
                        control_knots=protocol["split"]["control_knots"],
                        seed=int(seed) + 30011,
                        train_lag_covariances=train_lag_covariances,
                    )
                    result["scale_consistency"] = {
                        "status": "computed",
                        "scale_audit_key": (
                            f"shared_generator|{sample_id}|{seed}|{horizon_key}|{model_kind}"),
                        "refinement_trends": scale["refinement_trends"],
                        "reference": scale["reference"],
                    }
                    result["free_run"] = free
                    result["calibration"].update({
                        "calibration_transition_count": metadata["calibration"][
                            "calibration_transition_count"],
                        "calibration_mean_mahalanobis_before": metadata["calibration"][
                            "mean_mahalanobis_before"],
                        "interval_coverage_test_only": True,
                    })
                    result["checkpoint_sha256"] = entry["checkpoint_sha256"]
                    per_subject["subjects"][sample_id]["shared_generator_results"][
                        seed_key].setdefault(horizon_key, {})[model_kind] = result
                    scale_audit["entries"][result["scale_consistency"][
                        "scale_audit_key"]] = scale

    finite_aggregate = _aggregate_report(
        per_subject, scale_audit, protocol_sha,
        bootstrap_draws=bootstrap_draws, benchmark="finite_h")
    shared_subjects = {
        sample_id: {
            **body,
            "results": body["shared_generator_results"],
        }
        for sample_id, body in per_subject["subjects"].items()
    }
    shared_per_subject = {**per_subject, "subjects": shared_subjects}
    shared_aggregate = _aggregate_report(
        shared_per_subject, scale_audit, protocol_sha,
        bootstrap_draws=bootstrap_draws, benchmark="shared_generator")
    aggregate = {
        **finite_aggregate,
        "benchmark": "both",
        "results": finite_aggregate["results"],
        "finite_h": finite_aggregate["results"],
        "shared_generator": shared_aggregate["results"],
    }
    write_json(output_dir / "per_subject_metrics.json", per_subject)
    write_json(output_dir / "scale_audit.json", scale_audit)
    write_json(output_dir / "aggregate_report.json", aggregate)
    return {
        "protocol_sha256": protocol_sha,
        "subject_count": len(per_subject["subjects"]),
        "checkpoint_count_evaluated": len(finite_entries) + len(shared_entries),
        "scale_audit_entry_count": len(scale_audit["entries"]),
        "outputs": ["per_subject_metrics.json", "scale_audit.json",
                    "aggregate_report.json"],
        "loaded_train_or_calibration_arrays": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path,
                        default=ROOT / "results" / "blocker_b" / "g3" / "protocol.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap_draws < 100:
        parser.error("--bootstrap-draws must be at least 100")
    result = evaluate(args.protocol, output_dir=args.output_dir,
                      bootstrap_draws=args.bootstrap_draws, overwrite=args.overwrite)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

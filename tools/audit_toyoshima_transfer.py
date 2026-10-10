#!/usr/bin/env python3
"""Audit within/cross-worm conditional transition NLL on Toyoshima recordings.

The command splits the supplied raw-time arrays before TDE windows are built.
Its all-cohort frozen-basis result is descriptive because the reference basis
was fitted on the Toyoshima cohort, including the selected evaluation worms.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from spectral_closure_audit import ClosureAuditConfig, audit_occurrences
from toyoshima_transfer import (
    StateConditionalGaussian,
    LinearConditionalGaussian,
    delay_window_reconstruction_metrics,
    make_transition_batch,
    nearest_native_lag,
    native_lag_error_fraction,
    physical_lags_match_requested,
    transition_frame_envelope,
    project_delay_windows,
    projection_coverage_sweep,
    shared_basis_projection,
    split_raw_time,
    InsufficientSplitError,
    state_covariance_diagnostics,
    summarize_history_contrast,
    summarize_nll_terms,
    summarize_nll_term_contrast,
    block_bootstrap_ci,
    recording_block_bootstrap_ci,
    summarize_scores,
    summarize_transfer_cell,
    summarize_transfer_contrast,
    train_only_channel_zscore,
    apply_train_only_channel_zscore,
    cross_fitted_mean_probe,
    summarize_energy_contrast,
    summarize_energy_scores,
    assess_closure_stability,
    subset_training_batch_by_trial_blocks,
    summarize_full_factorial_effects,
)
from tderica_free_run import _load_fixed_basis


@dataclass(frozen=True)
class Recording:
    row: dict[str, str]
    calcium: np.ndarray
    channel_names: tuple[str, ...]
    stimulus: np.ndarray
    trial_intervals: tuple[tuple[int, int], ...]
    dt_s: float

    @property
    def sample_id(self) -> str:
        return self.row["sample_id"]

    @property
    def subject(self) -> str:
        return self.row["subject"]



def _path_from_row(root: Path, value: str, field: str) -> Path:
    if not value:
        raise ValueError(f"Toyoshima manifest row has no {field}")
    path = (root / value).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"manifest {field} is missing: {path}")
    return path


def _load_recording(root: Path, row: dict[str, str]) -> Recording:
    calcium = np.asarray(
        np.load(_path_from_row(root, row.get("calcium_file", ""), "calcium_file"),
                allow_pickle=False),
        dtype=np.float64,
    )
    names = tuple(
        value.strip()
        for value in _path_from_row(root, row.get("calcium_ids_file", ""), "calcium_ids_file")
        .read_text(encoding="utf-8").splitlines()
        if value.strip()
    )
    if calcium.ndim != 2 or calcium.shape[0] != len(names):
        raise ValueError(f"{row['sample_id']} calcium and channel IDs do not align")
    expected_frames = int(row.get("calcium_frame_count") or calcium.shape[1])
    if calcium.shape[1] != expected_frames:
        raise ValueError(f"{row['sample_id']} frame count differs from the manifest")
    if len(set(names)) != len(names):
        raise ValueError(f"{row['sample_id']} contains duplicate channel IDs")

    mask_path_value = row.get("calcium_mask_file", "")
    valid = np.isfinite(calcium)
    if mask_path_value:
        mask_path = (root / mask_path_value).resolve()
        if not mask_path.is_file():
            raise FileNotFoundError(f"manifest calcium mask is missing: {mask_path}")
        mask = np.asarray(np.load(mask_path, allow_pickle=False), dtype=bool)
        if mask.shape != calcium.shape:
            raise ValueError(f"{row['sample_id']} calcium mask shape does not match")
        valid &= mask
    fully_observed = valid.all(axis=1)
    calcium = calcium[fully_observed]
    names = tuple(name for name, keep in zip(names, fully_observed) if keep)
    if not names:
        raise ValueError(f"{row['sample_id']} has no fully observed calcium channels")

    stimulus = np.asarray(
        np.load(_path_from_row(root, row.get("stimulus_file", ""), "stimulus_file"),
                allow_pickle=False),
        dtype=np.float64,
    )
    if stimulus.shape == (1, expected_frames):
        stimulus = stimulus[0]
    if stimulus.shape != (expected_frames,) or not np.isfinite(stimulus).all():
        raise ValueError(f"{row['sample_id']} stimulus must be finite with one value per frame")
    trials_path = _path_from_row(
        root, row.get("stimulus_trials_file", ""), "stimulus_trials_file")
    intervals = tuple(
        (int(lo), int(hi)) for lo, hi in json.loads(trials_path.read_text(encoding="utf-8")))
    dt_s = float(row.get("dt_s") or 1.0 / float(row["rate_hz"]))
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError(f"{row['sample_id']} has invalid dt_s")
    return Recording(row, calcium, names, stimulus, intervals, dt_s)


def _manifest_rows(root: Path) -> dict[str, dict[str, str]]:
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("source_dataset") == "toyoshima"]
    grouped = {row["sample_id"]: row for row in rows}
    if len(grouped) != len(rows):
        raise ValueError("Toyoshima manifest sample IDs must be unique")
    return grouped


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tderica_provenance(repo_root: Path) -> dict[str, Any]:
    source_files = (
        "__init__.py",
        "_analysis.py",
        "_compare.py",
        "_decompose.py",
        "_matrix_factorize.py",
        "_project.py",
        "_rica.py",
        "_select_subset.py",
        "_similarity.py",
        "_sort_cluster.py",
        "_tde.py",
        "_validate.py",
        "_visualize.py",
    )
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        revision = completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "source_path": "../TDE-RICA",
        "revision": revision,
        "source_files_sha256": {
            f"tderica/{name}": _sha256_file(repo_root / "tderica" / name)
            for name in source_files
        },
    }


def _window_digest(batch) -> str:
    indices = np.asarray(batch.start_frame_indices, dtype=np.int64)
    return hashlib.sha256(indices.tobytes()).hexdigest()


def _transition_batch_digest(batch: Any) -> str:
    digest = hashlib.sha256()
    recording_ids = batch.recording_ids
    if recording_ids is None:
        recording_ids = np.zeros(batch.size, dtype=np.int64)
    for name, values in (
        ("recording_ids", recording_ids),
        ("trial_ids", batch.trial_ids),
        ("start_frame_indices", batch.start_frame_indices),
        ("start_occurrence_indices", batch.start_occurrence_indices),
    ):
        digest.update(name.encode("utf-8"))
        digest.update(np.asarray(values, dtype=np.int64).tobytes())
    return digest.hexdigest()



def _source_file_provenance(row: dict[str, str], data_root: Path) -> dict[str, Any]:
    result = {}
    for field in (
        "calcium_file",
        "calcium_ids_file",
        "calcium_mask_file",
        "stimulus_file",
        "stimulus_trials_file",
    ):
        value = row.get(field, "")
        if value:
            result[field] = {
                "manifest_path": value,
                "sha256": _sha256_file(_path_from_row(data_root, value, field)),
            }
    return result


def _raw_time_split_evidence(split) -> dict[str, Any]:
    intervals = {
        "train": [0, int(split.calibration_boundary_frame)],
        "calibration": [
            int(split.calibration_boundary_frame), int(split.boundary_frame)
        ],
        "test": [int(split.boundary_frame), int(split.total_frames)],
    }
    ordered = [intervals[name] for name in ("train", "calibration", "test")]
    disjoint = all(
        left[1] <= right[0] for left, right in zip(ordered, ordered[1:])
    )
    covers_recording = (
        ordered[0][0] == 0
        and ordered[-1][1] == int(split.total_frames)
        and sum(end - start for start, end in ordered) == int(split.total_frames)
    )
    return {
        "frame_intervals_half_open": intervals,
        "segments_disjoint": bool(disjoint),
        "covers_recording": bool(covers_recording),
    }


def _split_metadata(
    recording: Recording,
    split,
    data_root: Path,
    embed_width: int,
    *,
    normalization_mode: str = "frozen_preprocessed",
    normalization_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = recording.row
    source_files = _source_file_provenance(row, data_root)
    frame_evidence = _raw_time_split_evidence(split)
    channel_id_file = row.get("calcium_ids_file", "")
    raw_channel_count = None
    if channel_id_file:
        with _path_from_row(
            data_root, channel_id_file, "calcium_ids_file"
        ).open(encoding="utf-8") as stream:
            raw_channel_count = sum(bool(line.strip()) for line in stream)
    boundary_edges = {
        edge for interval in recording.trial_intervals for edge in interval
    }
    return {
        "sample_id": recording.sample_id,
        "subject": recording.subject,
        "frames": int(recording.calcium.shape[1]),
        "dt_s": float(recording.dt_s),
        "rate_hz": float(1.0 / recording.dt_s),
        "embedding_duration_s": float(embed_width * recording.dt_s),
        "timebase": {
            "origin": "recording start",
            "recording_duration_s": float(recording.calcium.shape[1] * recording.dt_s),
            "train_duration_s": float(
                split.calibration_boundary_frame * recording.dt_s),
            "calibration_duration_s": float(
                (split.boundary_frame - split.calibration_boundary_frame)
                * recording.dt_s),
            "calibration_start_s": float(
                split.calibration_boundary_frame * recording.dt_s),
            "test_start_s": float(split.boundary_frame * recording.dt_s),
            "train_frame_interval_half_open": [
                0, int(split.calibration_boundary_frame)
            ],
            "calibration_frame_interval_half_open": [
                int(split.calibration_boundary_frame), int(split.boundary_frame)
            ],
            "test_frame_interval_half_open": [
                int(split.boundary_frame), int(split.total_frames)
            ],
        },
        "split_boundary_frame": int(split.boundary_frame),
        "calibration_boundary_frame": int(split.calibration_boundary_frame),
        "split_boundary_is_trial_edge": split.boundary_frame in boundary_edges,
        "calibration_boundary_is_trial_edge": (
            split.calibration_boundary_frame in boundary_edges),
        "requested_train_fraction": float(split.requested_fraction),
        "realized_train_fraction": float(split.realized_fraction),
        "requested_calibration_fraction_of_pretest_prefix": float(
            split.requested_calibration_fraction),
        "realized_calibration_fraction_of_pretest_prefix": float(
            split.realized_calibration_fraction),
        "train_raw_frames": int(split.train_calcium.shape[1]),
        "calibration_raw_frames": int(split.calibration_calcium.shape[1]),
        "test_raw_frames": int(split.test_calcium.shape[1]),
        "train_delay_window_count": max(
            0, int(split.train_calcium.shape[1]) - embed_width + 1),
        "calibration_delay_window_count": max(
            0, int(split.calibration_calcium.shape[1]) - embed_width + 1),
        "test_delay_window_count": max(
            0, int(split.test_calcium.shape[1]) - embed_width + 1),
        "occurrence_timestamp_convention": "right edge of each TDE delay window",
        "delay_window_frame_interval_convention": (
            "[right_edge - embed_width + 1, right_edge + 1)"
        ),
        "raw_time_segments": frame_evidence["frame_intervals_half_open"],
        "raw_fit_calibration_test_frames_disjoint": (
            frame_evidence["segments_disjoint"]
        ),
        "raw_fit_calibration_test_frames_cover_recording": (
            frame_evidence["covers_recording"]
        ),
        "channel_observation": {
            "mask_file_present": bool(row.get("calcium_mask_file")),
            "mask_file_manifest_path": row.get("calcium_mask_file") or None,
            "mask_file_sha256": source_files.get(
                "calcium_mask_file", {}).get("sha256"),
            "raw_channel_count": raw_channel_count,
            "retained_fully_observed_channel_count": len(recording.channel_names),
            "dropped_channel_count": (
                raw_channel_count - len(recording.channel_names)
                if raw_channel_count is not None else None
            ),
            "retention_rule": (
                "apply optional calcium mask, then retain channels finite for every frame"
            ),
        },
        "input_normalization": (
            normalization_stats
            if normalization_mode == "train_only_normalized" and normalization_stats is not None
            else {
                "mode": "frozen_preprocessed",
                "method": "supplied calcium array used unchanged",
                "upstream_preprocessing_verified": False,
                "interpretation_limit": (
                    "The available merge stage references/copies calcium arrays; "
                    "upstream cleaned-data transformations are not fully recorded."
                ),
            }
        ),
        "stimulus": {
            "control_kind": row.get("control_kind"),
            "sample_count": int(len(recording.stimulus)),
            "trial_interval_convention": "half-open [start, end)",
            "trial_count": int(len(recording.trial_intervals)),
            "path_provenance_field": "stimulus_file",
            "trial_identifier_provenance": (
                "stimulus_trials_file contains interval pairs only; trial_index is "
                "the zero-based list position, not a native trial ID"
            ),
            "trials": [
                {
                    "trial_index": int(trial_index),
                    "frame_interval_half_open": [int(start), int(end)],
                }
                for trial_index, (start, end) in enumerate(recording.trial_intervals)
            ],
        },
        "source_provenance": {
            key: row.get(key)
            for key in (
                "source_dataset",
                "source_sample_id",
                "source_origin",
                "source_source_path",
            )
            if row.get(key)
        },
        "source_files": source_files,
    }


def _fit_pair_models(
    train_batches: dict[int, Any],
    calibration_batches: dict[int, Any],
    *,
    n_features: int,
    ridge: float,
    seed: int,
    variance_floor_scale: float = 1.0,
    covariance_mode: str = "conditional_variance",
    calibration_seed: int | None = None,
) -> tuple[dict[int, StateConditionalGaussian], dict[int, StateConditionalGaussian]]:
    state_models = {}
    history_models = {}
    diagnostic_seed = seed if calibration_seed is None else calibration_seed
    for source in sorted(train_batches):
        state_models[source] = StateConditionalGaussian(
            n_features=n_features,
            ridge=ridge,
            seed=seed + 1009 * source,
            include_history=False,
            variance_floor_scale=variance_floor_scale,
            covariance_mode=covariance_mode,
        ).fit(train_batches[source])
        history_models[source] = StateConditionalGaussian(
            n_features=n_features,
            ridge=ridge,
            seed=seed + 1009 * source,
            include_history=True,
            variance_floor_scale=variance_floor_scale,
            covariance_mode=covariance_mode,
        ).fit(train_batches[source])
        state_models[source].calibrate(
            calibration_batches[source], seed=diagnostic_seed + 3011 * source)
        history_models[source].calibrate(
            calibration_batches[source], seed=diagnostic_seed + 4001 * source)
    return state_models, history_models

def _factorial_sensitivity_analysis(
    configuration_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    factors = (
        "n_features",
        "ridge",
        "seed",
        "variance_floor_scale",
        "training_subset_fraction",
    )
    scored = [
        result for result in configuration_results
        if result.get("status") == "scored"
    ]
    configurations = [
        {factor: result[factor] for factor in factors}
        for result in scored
    ]
    targets = {}
    for target_index in ("0", "1"):
        target_result = {}
        for metric, extract in (
            (
                "paired_nll_closure_gain",
                lambda result: result["delta_closure"][target_index][
                    "delta_closure"]["mean_nats_per_transition"],
            ),
            (
                "energy_closure_gain",
                lambda result: result["delta_closure"][target_index][
                    "delta_closure_energy_score"][
                        "mean_state_only_minus_state_plus_history"],
            ),
        ):
            target_result[metric] = summarize_full_factorial_effects(
                configurations,
                [extract(result) for result in scored],
                factors,
            )
        targets[target_index] = target_result
    complete = (
        len(scored) == 2 ** len(factors)
        and all(
            result["status"] == "complete_saturated_design"
            for target_result in targets.values()
            for metric, result in target_result.items()
        )
    )
    return {
        "status": "complete" if complete else "incomplete",
        "design": "balanced two-level 2^5 full factorial",
        "configuration_count": len(scored),
        "factor_names": list(factors),
        "shared_held_out_transitions_across_configurations": True,
        "independent_biological_replicates": 0,
        "training_subset_contrast_note": (
            "The 0.5 fraction uses one fixed deterministic whole-trial subset; "
            "its contrast includes that selected subset, not subset-sampling variance."
        ),
        "inferential_tests_performed": False,
        "interpretation": (
            "Descriptive orthogonal contrasts of repeated fits on the same "
            "held-out data; not biological replication or causal effects."
        ),
        "per_target": targets,
    }


def _test_calibration_with_block_intervals(
    model: Any,
    batch: Any,
    terms: dict[str, Any],
    *,
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any]:
    diagnostics = model.calibration_diagnostics(batch, seed=seed)
    coverage = {}
    for level in (0.90, 0.95, 0.99):
        covered = (
            terms["mahalanobis_squared"] <= chi2.ppf(
                level, batch.delta.shape[1])
        ).astype(np.float64)
        block_ci = block_bootstrap_ci(
            covered, batch.trial_ids, draws=bootstrap_draws, seed=seed)
        if batch.recording_ids is None:
            recording_ci = block_ci
        else:
            recording_ci = recording_block_bootstrap_ci(
                covered,
                batch.trial_ids,
                batch.recording_ids,
                draws=bootstrap_draws,
                seed=seed,
            )
        coverage[str(level)] = {
            "nominal_probability": level,
            "observed_coverage": float(covered.mean()),
            "trial_block_bootstrap_95pct_ci": (
                None if block_ci is None else list(block_ci)),
            "recording_trial_block_bootstrap_95pct_ci": (
                None if recording_ci is None else list(recording_ci)),
        }
    return {
        **diagnostics,
        "calibration_split_used_to_fit_scale": False,
        "tail_coverage_with_block_intervals": coverage,
    }


def _estimator_comparison(
    train_batches: dict[int, Any],
    calibration_batches: dict[int, Any],
    test_batches: dict[int, Any],
    *,
    sample_ids: tuple[str, str],
    n_features: int,
    ridge: float,
    seed: int,
    variance_floor_scale: float,
    bootstrap_draws: int,
    lag_index: int,
) -> dict[str, Any]:
    estimator_specs = (
        ("linear_gaussian_shared_shrinkage", "linear", None),
        ("rff_shared_shrinkage", "rff", "shared_shrinkage"),
        ("rff_conditional_variance", "rff", "conditional_variance"),
    )
    per_target = {}
    for target_index in (0, 1):
        target_train = train_batches[target_index]
        target_calibration = calibration_batches[target_index]
        target_test = test_batches[target_index]
        model_seed = seed + 1009 * target_index
        models_by_estimator = {}
        for name, mean_kind, covariance_mode in estimator_specs:
            model_pair = {}
            terms_by_history = {}
            energy_by_history = {}
            for include_history in (False, True):
                key = "state_plus_history" if include_history else "state_only"
                if mean_kind == "linear":
                    model = LinearConditionalGaussian(
                        ridge=ridge,
                        shrinkage=0.10,
                        include_history=include_history,
                        variance_floor_scale=variance_floor_scale,
                    )
                else:
                    model = StateConditionalGaussian(
                        n_features=n_features,
                        ridge=ridge,
                        seed=model_seed,
                        include_history=include_history,
                        variance_floor_scale=variance_floor_scale,
                        covariance_mode=covariance_mode,
                    )
                model.fit(target_train)
                calibration_fit = model.calibrate(
                    target_calibration,
                    seed=seed + 6007 * lag_index + target_index,
                )
                terms = model.score_nll_terms(
                    target_test, covariance_spectrum_sample_count=256)
                energy_seed = seed + 5003 * lag_index + target_index
                energy = model.score_energy(
                    target_test, draws=32, seed=energy_seed)
                terms_by_history[key] = terms
                energy_by_history[key] = energy
                model_pair[key] = {
                    "fit_diagnostics": model.fit_diagnostics(),
                    "calibration_scale_fit_segment_resubstitution_diagnostics": (
                        calibration_fit),
                    "held_out_test_calibration": (
                        _test_calibration_with_block_intervals(
                            model,
                            target_test,
                            terms,
                            bootstrap_draws=bootstrap_draws,
                            seed=seed + 8009 * lag_index + target_index,
                        )
                    ),
                    "held_out_test_nll": summarize_scores(
                        terms["nll_per_transition"],
                        target_test.trial_ids,
                        draws=bootstrap_draws,
                        seed=seed + 9011 * lag_index + target_index,
                        output_dimension=int(target_test.delta.shape[1]),
                        recording_ids=target_test.recording_ids,
                    ),
                    "held_out_test_nll_decomposition": summarize_nll_terms(
                        terms, int(target_test.delta.shape[1])),
                    "held_out_test_score_diagnostics": model.score_diagnostics(
                        target_test, terms=terms),
                    "held_out_test_energy_score": summarize_energy_scores(
                        energy,
                        target_test.trial_ids,
                        draws=bootstrap_draws,
                        seed=energy_seed + 1,
                        output_dimension=int(target_test.delta.shape[1]),
                        recording_ids=target_test.recording_ids,
                    ),
                }
            state_terms = terms_by_history["state_only"]
            history_terms = terms_by_history["state_plus_history"]
            model_pair["paired_history_gain"] = {
                "definition": (
                    "state-only NLL minus state-plus-history NLL on identical "
                    "held-out target transitions"
                ),
                "nll": summarize_history_contrast(
                    state_terms["nll_per_transition"],
                    history_terms["nll_per_transition"],
                    target_test,
                    bootstrap_draws=bootstrap_draws,
                    seed=seed + 10037 * lag_index + target_index,
                ),
                "nll_decomposition": summarize_nll_term_contrast(
                    state_terms,
                    history_terms,
                    int(target_test.delta.shape[1]),
                ),
                "energy_score": summarize_energy_contrast(
                    energy_by_history["state_only"],
                    energy_by_history["state_plus_history"],
                    target_test,
                    bootstrap_draws=bootstrap_draws,
                    seed=seed + 11003 * lag_index + target_index,
                ),
                "energy_monte_carlo_draws": 32,
                "energy_monte_carlo_seed": int(
                    seed + 5003 * lag_index + target_index),
                "raw_nll_zero_is_a_decision_boundary": False,
            }
            models_by_estimator[name] = model_pair
        per_target[str(target_index)] = {
            "sample_id": sample_ids[target_index],
            "rff_seed": int(model_seed),
            "train_transition_count": target_train.size,
            "calibration_transition_count": target_calibration.size,
            "test_transition_count": target_test.size,
            "train_transition_index_sha256": _window_digest(target_train),
            "calibration_transition_index_sha256": _window_digest(
                target_calibration),
            "test_transition_index_sha256": _window_digest(target_test),
            "estimators": models_by_estimator,
        }
    return {
        "status": "scored",
        "scope": "within-subject closure only; no cross-subject transfer refits",
        "same_projection_and_train_calibration_test_transitions_across_estimators": True,
        "state_only_and_history_models_share_controls_and_test_transitions": True,
        "state_only_inputs": [
            "current projected state",
            "known continuous stimulus path",
            "physical transition lag",
        ],
        "history_model_addition": "same configured number of previous projected states",
        "linear_model": (
            "affine conditional mean with the same controls and lag, "
            "shared residual covariance shrunk toward its diagonal"
        ),
        "rff_shared_shrinkage_model": (
            "RFF conditional mean with the same shared residual covariance rule"
        ),
        "existing_rff_model": (
            "RFF conditional mean with state-dependent marginal variances "
            "and shrunken residual correlation"
        ),
        "fixed_model_configuration": {
            "rff_features": int(n_features),
            "ridge": float(ridge),
            "rff_seed_base": int(seed),
            "rff_seed_stride_by_target": 1009,
            "variance_floor_scale": float(variance_floor_scale),
            "covariance_shrinkage": 0.10,
            "calibration_scale_fit_on_calibration_only": True,
        },
        "raw_nll_zero_is_a_decision_boundary": False,
        "paired_nll_contrast_is_directional": True,
        "per_target": per_target,
    }


def _score_pair_configuration(
    train_batches: dict[int, Any],
    calibration_batches: dict[int, Any],
    test_batches: dict[int, Any],
    *,
    n_features: int,
    ridge: float,
    seed: int,
    variance_floor_scale: float,
    bootstrap_draws: int,
    lag_index: int,
    covariance_mode: str = "conditional_variance",
    run_mean_probe: bool = False,
    calibration_seed: int | None = None,
    energy_seed_base: int | None = None,
    bootstrap_seed_base: int | None = None,
) -> dict[str, Any]:
    models, history_models = _fit_pair_models(
        train_batches,
        calibration_batches,
        n_features=n_features,
        ridge=ridge,
        seed=seed + 10007 * lag_index,
        variance_floor_scale=variance_floor_scale,
        covariance_mode=covariance_mode,
        calibration_seed=calibration_seed,
    )
    bootstrap_seed = seed if bootstrap_seed_base is None else bootstrap_seed_base
    matrix = {}
    score_vectors = {}
    for target_index in (0, 1):
        for source_index in (0, 1):
            cell, scores = summarize_transfer_cell(
                models[source_index],
                train_batches[source_index],
                test_batches[target_index],
                bootstrap_draws=bootstrap_draws,
                seed=bootstrap_seed + 101 * lag_index + 17 * source_index + target_index,
            )
            matrix[f"{source_index}->{target_index}"] = cell
            score_vectors[(source_index, target_index)] = scores

    transfer_gaps = {}
    transfer_decompositions = {}
    for target_index in (0, 1):
        within = score_vectors[(target_index, target_index)]
        for source_index in (0, 1):
            if source_index == target_index:
                continue
            cell_key = f"{source_index}->{target_index}"
            transfer_gaps[cell_key] = summarize_transfer_contrast(
                score_vectors[(source_index, target_index)],
                within,
                test_batches[target_index],
                bootstrap_draws=bootstrap_draws,
                seed=bootstrap_seed + 1009 * lag_index + 31 * source_index + target_index,
            )
            transfer_decompositions[cell_key] = summarize_nll_term_contrast(
                models[source_index].score_nll_terms(test_batches[target_index]),
                models[target_index].score_nll_terms(test_batches[target_index]),
                int(test_batches[target_index].delta.shape[1]),
            )

    closure_results = {}
    for index in (0, 1):
        target_test = test_batches[index]
        state_terms = models[index].score_nll_terms(
            target_test, covariance_spectrum_sample_count=256)
        history_terms = history_models[index].score_nll_terms(
            target_test, covariance_spectrum_sample_count=256)
        state_scores = state_terms["nll_per_transition"]
        history_scores = history_terms["nll_per_transition"]
        output_dimension = int(target_test.delta.shape[1])
        energy_seed = (
            seed + 5003 * lag_index
            if energy_seed_base is None else energy_seed_base
        ) + index
        state_energy_scores = models[index].score_energy(
            target_test, draws=32, seed=energy_seed)
        history_energy_scores = history_models[index].score_energy(
            target_test, draws=32, seed=energy_seed)
        closure_results[str(index)] = {
            "state_only_nll": summarize_scores(
                state_scores,
                target_test.trial_ids,
                draws=bootstrap_draws,
                seed=bootstrap_seed + 2003 * lag_index + index,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "state_plus_history_nll": summarize_scores(
                history_scores,
                target_test.trial_ids,
                draws=bootstrap_draws,
                seed=bootstrap_seed + 3001 * lag_index + index,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "delta_closure": summarize_history_contrast(
                state_scores,
                history_scores,
                target_test,
                bootstrap_draws=bootstrap_draws,
                seed=bootstrap_seed + 4001 * lag_index + index,
            ),
            "delta_closure_nll_decomposition": summarize_nll_term_contrast(
                state_terms, history_terms, output_dimension),
            "state_only_energy_score": summarize_energy_scores(
                state_energy_scores,
                target_test.trial_ids,
                draws=bootstrap_draws,
                seed=energy_seed + 1,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "state_plus_history_energy_score": summarize_energy_scores(
                history_energy_scores,
                target_test.trial_ids,
                draws=bootstrap_draws,
                seed=energy_seed + 2,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "delta_closure_energy_score": summarize_energy_contrast(
                state_energy_scores,
                history_energy_scores,
                target_test,
                bootstrap_draws=bootstrap_draws,
                seed=energy_seed + 3,
            ),
            "energy_score_protocol": {
                "monte_carlo_draws_per_transition": 32,
                "seed": int(energy_seed),
                "uses_covariance_inverse_or_determinant": False,
                "covariance_scale_fit_on_calibration_segment": True,
            },
            "same_test_transition_index_sha256": _window_digest(target_test),
            "state_only_model_fit_diagnostics": models[index].fit_diagnostics(),
            "history_model_fit_diagnostics": history_models[index].fit_diagnostics(),
            "state_only_score_diagnostics": models[index].score_diagnostics(
                target_test, terms=state_terms),
            "history_score_diagnostics": history_models[index].score_diagnostics(
                target_test, terms=history_terms),
            "calibration_diagnostics": {
                "state_only": models[index].calibration_diagnostics_,
                "state_plus_history": history_models[index].calibration_diagnostics_,
            },
        }
    mean_probe_results = {}
    if run_mean_probe:
        mean_probe_results = {
            str(index): cross_fitted_mean_probe(
                train_batches[index],
                n_features=n_features,
                ridge=ridge,
                seed=seed + 7001 * lag_index + index,
                bootstrap_draws=bootstrap_draws,
            )
            for index in (0, 1)
        }
    return {
        "nll_matrix_nats_per_transition": matrix,
        "delta_transfer": transfer_gaps,
        "delta_transfer_nll_decomposition": transfer_decompositions,
        "delta_closure": closure_results,
        "cross_fitted_mean_probe": (
            mean_probe_results if run_mean_probe else {"status": "not_requested"}
        ),
        "calibration_diagnostics": {
            str(index): {
                "state_only": models[index].calibration_diagnostics_,
                "state_plus_history": history_models[index].calibration_diagnostics_,
            }
            for index in (0, 1)
        },
        "target_test_transition_index_sha256": {
            str(index): _window_digest(test_batches[index]) for index in (0, 1)
        },
        "calibration_transition_index_sha256": {
            str(index): _window_digest(calibration_batches[index])
            for index in (0, 1)
        },
    }


def _mean_error_metrics(
    model: StateConditionalGaussian,
    batch: Any,
    huber_delta_by_state: np.ndarray,
) -> dict[str, Any]:
    residual = batch.delta - model.predict_mean(batch)
    absolute = np.abs(residual)
    delta = np.asarray(huber_delta_by_state, dtype=np.float64)[None, :]
    huber = np.where(
        absolute <= delta,
        0.5 * residual * residual,
        delta * (absolute - 0.5 * delta),
    )
    return {
        "transition_count": batch.size,
        "mean_squared_error_per_state": np.mean(residual * residual, axis=0).tolist(),
        "root_mean_squared_error_per_state": np.sqrt(
            np.mean(residual * residual, axis=0)).tolist(),
        "mean_huber_loss_per_state": np.mean(huber, axis=0).tolist(),
        "huber_delta_by_state": np.asarray(huber_delta_by_state).tolist(),
    }


def _capacity_audit(
    train_batches: dict[int, Any],
    calibration_batches: dict[int, Any],
    test_batches: dict[int, Any],
    *,
    feature_counts: Sequence[int],
    ridge_values: Sequence[float],
    covariance_modes: Sequence[str],
    seed: int,
    variance_floor_scale: float,
) -> dict[str, Any]:
    results = {}
    for subject_index in sorted(train_batches):
        train = train_batches[subject_index]
        test = test_batches[subject_index]
        calibration = calibration_batches[subject_index]
        scale = np.sqrt(np.mean((train.delta - train.delta.mean(axis=0)) ** 2, axis=0))
        huber_delta = np.maximum(1.345 * scale, 1e-8)
        runs = []
        for covariance_mode in covariance_modes:
            for n_features in feature_counts:
                for ridge in ridge_values:
                    if n_features > train.size:
                        runs.append({
                            "status": "unavailable_too_few_training_transitions",
                            "n_features": int(n_features),
                            "ridge": float(ridge),
                            "covariance_mode": covariance_mode,
                            "training_transition_count": train.size,
                            "heldout_transition_index_sha256": _window_digest(test),
                        })
                        continue
                    for include_history in (False, True):
                        model = StateConditionalGaussian(
                            n_features=int(n_features),
                            ridge=float(ridge),
                            seed=seed + 1009 * subject_index,
                            include_history=include_history,
                            variance_floor_scale=variance_floor_scale,
                            covariance_mode=covariance_mode,
                        ).fit(train)
                        calibration_report = model.calibrate(
                            calibration,
                            seed=seed + 5003 * subject_index + int(include_history),
                        )
                        calibration_terms = model.score_nll_terms(
                            calibration, covariance_spectrum_sample_count=256)
                        train_terms = model.score_nll_terms(train)
                        test_terms = model.score_nll_terms(
                            test, covariance_spectrum_sample_count=256)
                        runs.append({
                            "status": "scored",
                            "subject_index": subject_index,
                            "include_history": include_history,
                            "n_features": int(n_features),
                            "ridge": float(ridge),
                            "covariance_mode": covariance_mode,
                            "model_fit_diagnostics": model.fit_diagnostics(),
                            "calibration_diagnostics": calibration_report,
                            "training_mean_error_in_sample": _mean_error_metrics(
                                model, train, huber_delta),
                            "calibration_mean_error": _mean_error_metrics(
                                model, calibration, huber_delta),
                            "heldout_mean_error": _mean_error_metrics(
                                model, test, huber_delta),
                            "training_nll_decomposition_in_sample": summarize_nll_terms(
                                train_terms, train.delta.shape[1]),
                            "calibration_nll_decomposition": summarize_nll_terms(
                                calibration_terms, calibration.delta.shape[1]),
                            "calibration_score_diagnostics": model.score_diagnostics(
                                calibration, terms=calibration_terms),
                            "heldout_nll_decomposition": summarize_nll_terms(
                                test_terms, test.delta.shape[1]),
                            "heldout_score_diagnostics": model.score_diagnostics(
                                test, terms=test_terms),
                            "heldout_transition_index_sha256": _window_digest(test),
                            "calibration_transition_index_sha256": _window_digest(
                                calibration),
                        })
        results[str(subject_index)] = {
            "status": "scored",
            "training_transition_index_sha256": _window_digest(train),
            "heldout_transition_index_sha256": _window_digest(test),
            "calibration_transition_index_sha256": _window_digest(calibration),
            "runs": runs,
        }
    return {
        "protocol": {
            "fixed_projection_and_transition_batches": True,
            "feature_counts": sorted(set(map(int, feature_counts))),
            "ridge_values": sorted(set(map(float, ridge_values))),
            "covariance_modes": list(covariance_modes),
            "effective_degrees_of_freedom_from_rff_gram": True,
            "training_mean_error_is_in_sample": True,
            "covariance_scale_fit_on_independent_calibration_batches": True,
            "heldout_mean_error_is_disjoint": True,
            "huber_delta": "1.345 times training target standard deviation, per projected dimension",
        },
        "subjects": results,
    }


def _basis_digest(coefficients: np.ndarray, names: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(coefficients).view(np.uint8))
    for name in names:
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()

def _minimum_split_frames(
    args: argparse.Namespace,
    profile: dict[str, Any],
    recordings: Sequence[Recording],
) -> int:
    stability_features = getattr(args, "stability_feature_counts", None) or ()
    maximum_features = max([args.n_features, *stability_features])
    maximum_lag_frames = max(
        nearest_native_lag(recording.dt_s, tau)[0]
        for recording in recordings for tau in args.lags_s
    )
    return int(
        int(profile["embed_width"]) + maximum_features + 4 * maximum_lag_frames
    )




def _split_train_only_basis_recordings(
    recordings: Sequence[Recording],
    *,
    train_fraction: float,
    calibration_fraction: float,
    minimum_frames: int,
) -> tuple[list[Recording], dict[str, Any], dict[str, str]]:
    eligible = []
    splits = {}
    excluded = {}
    for recording in recordings:
        try:
            split = split_raw_time(
                recording.calcium,
                recording.stimulus,
                recording.trial_intervals,
                train_fraction=train_fraction,
                calibration_fraction=calibration_fraction,
                min_train_frames=minimum_frames,
                min_calibration_frames=minimum_frames,
                min_test_frames=minimum_frames,
            )
        except InsufficientSplitError as error:
            excluded[recording.sample_id] = str(error)
        else:
            eligible.append(recording)
            splits[recording.sample_id] = split

    if len(eligible) < 2:
        reasons = "; ".join(
            f"{sample_id}: {reason}"
            for sample_id, reason in sorted(excluded.items())
        )
        detail = f"; excluded recordings: {reasons}" if reasons else ""
        raise ValueError(
            "train-only basis requires at least two non-target recordings "
            f"with eligible trial-aligned splits; found {len(eligible)}{detail}"
        )
    return eligible, splits, excluded


def _fit_train_only_basis(
    data_root: Path,
    rows: dict[str, dict[str, str]],
    profile: dict[str, Any],
    *,
    excluded_subjects: set[str],
    train_fraction: float,
    calibration_fraction: float,
    minimum_frames: int,
    seed: int,
    normalization_mode: str = "frozen_preprocessed",
) -> dict[str, Any]:
    tderica_root = ROOT.parent / "TDE-RICA"
    if not tderica_root.is_dir():
        raise FileNotFoundError(f"TDE-RICA source is missing: {tderica_root}")
    if str(tderica_root) not in sys.path:
        sys.path.insert(0, str(tderica_root))
    from tderica import decompose, select_subset
    tderica_provenance = _tderica_provenance(tderica_root)

    training_rows = [
        row for _, row in sorted(rows.items())
        if row["subject"] not in excluded_subjects
    ]
    if not training_rows:
        raise ValueError("no non-target Toyoshima recordings remain for basis fitting")
    candidate_recordings = [_load_recording(data_root, row) for row in training_rows]
    recordings, basis_splits, split_exclusions = (
        _split_train_only_basis_recordings(
            candidate_recordings,
            train_fraction=train_fraction,
            calibration_fraction=calibration_fraction,
            minimum_frames=minimum_frames,
        )
    )
    boundaries = {
        sample_id: split.calibration_boundary_frame
        for sample_id, split in basis_splits.items()
    }
    common_prefix = min(boundaries.values())
    embed_width = int(profile["embed_width"])
    components = int(profile["components"])
    if common_prefix < embed_width + 1:
        raise ValueError("non-target training prefixes are too short for the TDE basis")

    if normalization_mode not in ("frozen_preprocessed", "train_only_normalized"):
        raise ValueError("unknown calcium normalization mode")
    normalized_training_by_sample = {}
    training_normalization_stats = {}
    if normalization_mode == "train_only_normalized":
        for recording in recordings:
            split = basis_splits[recording.sample_id]
            normalized_train, _, stats = train_only_channel_zscore(
                split.train_calcium, split.calibration_calcium)
            stats["channel_names"] = list(recording.channel_names)
            normalized_training_by_sample[recording.sample_id] = normalized_train
            training_normalization_stats[recording.sample_id] = stats

    channel_names = tuple(sorted({
        name for recording in recordings for name in recording.channel_names
    }))
    channel_index = {name: index for index, name in enumerate(channel_names)}
    data = np.full(
        (common_prefix, len(channel_names), len(recordings)),
        np.nan,
        dtype=np.float64,
    )
    for sample_index, recording in enumerate(recordings):
        destination = np.fromiter(
            (channel_index[name] for name in recording.channel_names),
            dtype=np.int64,
        )
        basis_calcium = normalized_training_by_sample.get(
            recording.sample_id, recording.calcium)
        data[:, destination, sample_index] = basis_calcium[:, :common_prefix].T

    selected_samples, selected_cells = select_subset(
        data, n_samples_select=10)
    selected_samples = np.sort(selected_samples)
    if not len(selected_samples) or not len(selected_cells):
        raise ValueError("TDE-RICA found no clean train-only sample/channel subset")
    clean_data = data[:, selected_cells, :][:, :, selected_samples]
    if not np.isfinite(clean_data).all():
        raise ValueError("TDE-RICA clean subset unexpectedly contains non-finite values")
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
        random_state=seed,
    )
    basis_names = [channel_names[index] for index in selected_cells]
    digest = _basis_digest(coefficients, basis_names)
    selected_ids = [recordings[index].sample_id for index in selected_samples]
    training_source_provenance = [
        {
            "sample_id": recording.sample_id,
            "subject": recording.subject,
            "train_prefix_frames": int(boundaries[recording.sample_id]),
            "source_files": _source_file_provenance(recording.row, data_root),
        }
        for recording in recordings
    ]
    return {
        "coefficients": coefficients,
        "names": basis_names,
        "metadata": {
            "mode": "non_target_training_prefix_clean_cell_tderica",
            "tderica_source_path": tderica_provenance["source_path"],
            "path": None,
            "sha256": digest,
            "tderica_revision": tderica_provenance["revision"],
            "tderica_source_files_sha256": (
                tderica_provenance["source_files_sha256"]),
            "excluded_subjects": sorted(excluded_subjects),
            "training_recording_count": len(recordings),
            "candidate_training_recording_count": len(candidate_recordings),
            "candidate_training_sample_ids": [
                recording.sample_id for recording in candidate_recordings
            ],
            "minimum_eligible_training_recordings": 2,
            "split_excluded_recordings": [
                {"sample_id": sample_id, "reason": reason}
                for sample_id, reason in sorted(split_exclusions.items())
            ],
            "training_subject_count": len({
                recording.subject for recording in recordings
            }),
            "training_sample_ids": [recording.sample_id for recording in recordings],
            "training_source_provenance": training_source_provenance,
            "input_normalization_mode": normalization_mode,
            "training_normalization_stats": training_normalization_stats,
            "calibration_fraction_of_pretest_prefix": float(calibration_fraction),
            "minimum_split_frames": int(minimum_frames),
            "training_prefix_frames_by_sample": boundaries,
            "sample_factorization": (
                "not run; TDE-RICA decompose fits the basis on the selected clean "
                "training recordings, and expanding occurrence factors/reconstruction "
                "does not change these selected-cell motifs"
            ),
            "cell_expansion": False,
            "common_training_prefix_frames": int(common_prefix),
            "selected_clean_sample_ids": selected_ids,
            "selected_clean_subjects": sorted({
                recordings[index].subject for index in selected_samples
            }),
            "channel_selection": (
                "TDE-RICA greedy complete-sample/shared-channel subset; "
                "coefficients retain only selected clean channels"
            ),
            "fit": {
                "implementation": "TDE-RICA decompose",
                "subsample": 1,
                "select_subset_parameters": {"n_samples_select": 10},
                "lambda": 0.001,
                "whiten": False,
                "max_iter": 2000,
                "tolerance": 1e-6,
                "random_state": int(seed),
            },
        },
    }


def _run_pair(
    args: argparse.Namespace,
    basis_spec: dict[str, Any] | None = None,
    *,
    shared_channel_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    data_root = args.data_root.resolve()
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    rows = _manifest_rows(data_root)
    if args.source_sample_id not in rows or args.target_sample_id not in rows:
        raise ValueError("source/target sample ID is absent from the Toyoshima manifest")
    source = _load_recording(data_root, rows[args.source_sample_id])
    target = _load_recording(data_root, rows[args.target_sample_id])
    if source.subject == target.subject:
        raise ValueError("cross-worm audit requires distinct manifest subjects")

    if basis_spec is None:
        basis_path = (
            args.basis.resolve()
            if args.basis
            else (ROOT / profile["basis_mat"]).resolve()
        )
        coefficients, basis_names = _load_fixed_basis(basis_path)
        basis_info = {
            "mode": "all_cohort_frozen_reference",
            "path": str(basis_path),
            "sha256": _sha256_file(basis_path),
            "basis_source_samples": int(profile.get("source_samples", 0)),
            "basis_source_frames": int(profile.get("source_frames", 0)),
            "independent_basis_generalization": False,
        }
        is_reference_basis = True
    else:
        coefficients = np.asarray(basis_spec["coefficients"], dtype=np.float64)
        basis_names = list(basis_spec["names"])
        basis_info = dict(basis_spec["metadata"])
        excluded = set(basis_info.get("excluded_subjects", ()))
        if not {source.subject, target.subject}.issubset(excluded):
            raise ValueError("train-only basis must exclude both pair subjects")
        is_reference_basis = False

    if coefficients.shape[:2] != (
        int(profile["components"]), int(profile["embed_width"])
    ):
        raise ValueError("loaded basis shape differs from the Toyoshima profile")
    if is_reference_basis and coefficients.shape[2] != int(profile["channels"]):
        raise ValueError("loaded basis channel count differs from the Toyoshima profile")
    if coefficients.shape[2] != len(basis_names):
        raise ValueError("basis channel names differ from the coefficient tensor")

    embed_width = int(profile["embed_width"])
    minimum_frames = _minimum_split_frames(args, profile, (source, target))
    splits = {
        0: split_raw_time(
            source.calcium, source.stimulus, source.trial_intervals,
            train_fraction=args.train_fraction,
            calibration_fraction=args.calibration_fraction,
            min_train_frames=minimum_frames,
            min_calibration_frames=minimum_frames,
            min_test_frames=minimum_frames,
        ),
        1: split_raw_time(
            target.calcium, target.stimulus, target.trial_intervals,
            train_fraction=args.train_fraction,
            calibration_fraction=args.calibration_fraction,
            min_train_frames=minimum_frames,
            min_calibration_frames=minimum_frames,
            min_test_frames=minimum_frames,
        ),
    }
    recordings = {0: source, 1: target}
    normalization_mode = getattr(args, "normalization_mode", "frozen_preprocessed")
    if normalization_mode not in ("frozen_preprocessed", "train_only_normalized"):
        raise ValueError("unknown calcium normalization mode")
    if normalization_mode == "train_only_normalized" and is_reference_basis:
        raise ValueError(
            "train_only_normalized requires a train-only basis; the frozen reference "
            "basis was fitted in the supplied preprocessing coordinates"
        )
    normalization_stats = {}
    if normalization_mode == "train_only_normalized":
        for index, recording in recordings.items():
            split = splits[index]
            train_calcium, calibration_calcium, stats = train_only_channel_zscore(
                split.train_calcium, split.calibration_calcium)
            test_calcium = apply_train_only_channel_zscore(
                split.test_calcium, stats)
            stats["channel_names"] = list(recording.channel_names)
            normalization_stats[str(index)] = stats
            splits[index] = replace(
                split,
                train_calcium=train_calcium,
                calibration_calcium=calibration_calcium,
                test_calcium=test_calcium,
            )
    raw_observed_shared_names = tuple(
        name for name in source.channel_names if name in set(target.channel_names)
    )
    basis_observed_shared_names = tuple(
        name for name in basis_names
        if name in set(source.channel_names) and name in set(target.channel_names)
    )
    shared_names, projection, projection_rank, condition, projection_spectrum = (
        shared_basis_projection(
            coefficients,
            basis_names,
            (source.channel_names, target.channel_names),
            shared_channel_names=shared_channel_names,
        )
    )
    coverage_sweep = projection_coverage_sweep(
        coefficients,
        basis_names,
        (source.channel_names, target.channel_names),
        getattr(args, "coverage_counts", (9, 32, 64, 96)),
    )
    basis_record = dict(basis_info)
    basis_record.update({
        "independent_basis_generalization": not is_reference_basis,
        "components": int(coefficients.shape[0]),
        "embed_width_frames": int(coefficients.shape[1]),
        "basis_channels": int(coefficients.shape[2]),
        "basis_channel_names": list(basis_names),
        "basis_channel_scope": (
            "all-profile-channels"
            if is_reference_basis
            else "TDE-RICA-selected-clean-subset"
        ),
        "profile_path": str(profile_path),
        "profile_sha256": _sha256_file(profile_path),
    })
    if projection_rank != coefficients.shape[0]:
        return {
            "schema": "toyoshima_cross_worm_conditional_nll_v7",
            "status": "projection_rank_deficient",
            "pair_members": {
                "0": {"sample_id": source.sample_id, "subject": source.subject},
                "1": {"sample_id": target.sample_id, "subject": target.subject},
            },
            "analysis_contract": {
                "within_vs_cross_use_identical_target_transitions_and_control_paths": True,
                "delta_transfer_separate_from_delta_closure": True,
                "information_retention_separate_from_predictive_nll": True,
                "shared_projection_channel_order_fixed_for_basis_comparison": (
                    shared_channel_names is not None
                ),
                "basis_representation_transfer_separate_from_operator_transfer": True,
            },
            "basis": basis_record,
            "recordings": {
                str(index): _split_metadata(
                    recordings[index],
                    splits[index],
                    data_root,
                    embed_width,
                    normalization_mode=normalization_mode,
                    normalization_stats=normalization_stats.get(str(index)),
                )
                for index in (0, 1)
            },
            "projection": {
                "method": "pairwise_shared_observed_channel_least_squares",
                "raw_recording_intersection_names": list(raw_observed_shared_names),
                "raw_recording_intersection_count": len(raw_observed_shared_names),
                "basis_observed_shared_channel_names": list(basis_observed_shared_names),
                "basis_observed_shared_channel_count": len(basis_observed_shared_names),
                "shared_channel_names": list(shared_names),
                "shared_channel_count": len(shared_names),
                "rank": int(projection_rank),
                "condition_number": float(condition) if np.isfinite(condition) else None,
                "spectrum": projection_spectrum,
                "channel_coverage_sweep": coverage_sweep,
            },
            "normalization_mode": normalization_mode,
            "information_retention": {
                "status": "not_evaluated_projection_rank_deficient",
                "behavior_prediction": {
                    "status": "unavailable",
                    "reason": "Toyoshima manifest inputs include calcium and salt stimulus, not measured behavior outcomes.",
                },
            },
            "lags": {
                str(tau): {
                    "requested_tau_s": float(tau),
                    "status": "projection_rank_deficient",
                }
                for tau in args.lags_s
            },
            "affine_closure_diagnostic": {
                "status": "not_evaluated_projection_rank_deficient"
            },
            "warnings": [
                "The shared-channel projection is rank deficient; conditional NLL and affine closure were not evaluated.",
                (
                    "The frozen reference basis was fitted on the all-24 Toyoshima cohort, including these subjects; results are descriptive only."
                    if is_reference_basis
                    else "The train-only basis excludes both pair subjects and uses non-target training prefixes only."
                ),
            ],
        }

    occurrences: dict[int, dict[str, np.ndarray]] = {0: {}, 1: {}}
    for index, recording in recordings.items():
        split = splits[index]
        occurrences[index]["train"] = project_delay_windows(
            split.train_calcium, recording.channel_names, shared_names, projection,
            embed_width=embed_width)
        occurrences[index]["calibration"] = project_delay_windows(
            split.calibration_calcium, recording.channel_names, shared_names,
            projection, embed_width=embed_width)
        occurrences[index]["test"] = project_delay_windows(
            split.test_calcium, recording.channel_names, shared_names, projection,
            embed_width=embed_width)

    information_retention = {
        str(index): {
            "projected_train_state_covariance": state_covariance_diagnostics(
                occurrences[index]["train"]),
            "projected_test_state_covariance": state_covariance_diagnostics(
                occurrences[index]["test"]),
            "projected_calibration_state_covariance": state_covariance_diagnostics(
                occurrences[index]["calibration"]),
            "delay_window_reconstruction": delay_window_reconstruction_metrics(
                splits[index].train_calcium,
                splits[index].test_calcium,
                recordings[index].channel_names,
                shared_names,
                occurrences[index]["train"],
                occurrences[index]["test"],
                embed_width=embed_width,
            ),
        }
        for index in (0, 1)
    }

    lag_results: dict[str, Any] = {}
    for lag_index, requested_tau in enumerate(args.lags_s):
        frame_lags = {
            index: nearest_native_lag(recordings[index].dt_s, requested_tau)
            for index in (0, 1)
        }
        source_tau, target_tau = frame_lags[0][1], frame_lags[1][1]
        source_lag_error = native_lag_error_fraction(source_tau, requested_tau)
        target_lag_error = native_lag_error_fraction(target_tau, requested_tau)
        lag_entry: dict[str, Any] = {
            "requested_tau_s": float(requested_tau),
            "source": {
                "frames": frame_lags[0][0],
                "actual_tau_s": source_tau,
                "requested_tau_error_fraction": source_lag_error,
            },
            "target": {
                "frames": frame_lags[1][0],
                "actual_tau_s": target_tau,
                "requested_tau_error_fraction": target_lag_error,
            },
            "actual_tau_difference_fraction": float(
                abs(source_tau - target_tau) / requested_tau),
            "comparison_tolerance_fraction": float(args.lag_tolerance_fraction),
        }
        if not physical_lags_match_requested(
            source_tau, target_tau, requested_tau, args.lag_tolerance_fraction):
            failures = []
            if source_lag_error > args.lag_tolerance_fraction:
                failures.append("source_native_lag_outside_requested_tolerance")
            if target_lag_error > args.lag_tolerance_fraction:
                failures.append("target_native_lag_outside_requested_tolerance")
            if lag_entry["actual_tau_difference_fraction"] > (
                args.lag_tolerance_fraction
            ):
                failures.append("source_target_native_lag_mismatch")
            lag_entry["status"] = "native_lag_mismatch"
            lag_entry["failure_reasons"] = failures
            lag_results[str(requested_tau)] = lag_entry
            continue

        train_batches = {}
        calibration_batches = {}
        test_batches = {}
        for index in (0, 1):
            recording = recordings[index]
            split = splits[index]
            k = frame_lags[index][0]
            common = {
                "dt_s": recording.dt_s,
                "lag_frames": k,
                "embed_width": embed_width,
                "history_count": args.history_count,
                "control_knots": args.control_knots,
                "recording_id": index,
            }
            train_batches[index] = make_transition_batch(
                occurrences[index]["train"], split.train_stimulus,
                split.train_trials, **common)
            calibration_batches[index] = make_transition_batch(
                occurrences[index]["calibration"],
                split.calibration_stimulus,
                split.calibration_trials,
                raw_frame_offset=split.calibration_boundary_frame,
                **common)
            test_batches[index] = make_transition_batch(
                occurrences[index]["test"], split.test_stimulus,
                split.test_trials, raw_frame_offset=split.boundary_frame, **common)

        transition_frame_envelopes = {}
        for index in (0, 1):
            split = splits[index]
            batches = {
                "train": train_batches[index],
                "calibration": calibration_batches[index],
                "test": test_batches[index],
            }
            intervals = _raw_time_split_evidence(split)[
                "frame_intervals_half_open"]
            transition_frame_envelopes[str(index)] = {
                label: transition_frame_envelope(batch, *intervals[label])
                for label, batch in batches.items()
            }
        if any(
            not report["no_future_calcium_leakage"]
            for split_envelopes in transition_frame_envelopes.values()
            for report in split_envelopes.values()
        ):
            lag_entry.update({
                "status": "raw_split_frame_containment_failed",
                "transition_frame_envelopes": transition_frame_envelopes,
            })
            lag_results[str(requested_tau)] = lag_entry
            continue

        feature_grid = (
            getattr(args, "stability_feature_counts", None) or [args.n_features])
        ridge_grid = (
            getattr(args, "stability_ridge_values", None) or [args.ridge])
        seed_grid = getattr(args, "stability_seeds", None) or [args.seed]
        floor_grid = (
            getattr(args, "stability_variance_floor_scales", None)
            or [args.variance_floor_scale]
        )
        training_fraction_grid = (
            getattr(args, "stability_training_fractions", None) or [1.0])
        baseline_config = (
            int(args.n_features),
            float(args.ridge),
            int(args.seed),
            float(args.variance_floor_scale),
            1.0,
        )
        configs = [baseline_config]
        seen_configs = {baseline_config}
        for values in product(
            feature_grid,
            ridge_grid,
            seed_grid,
            floor_grid,
            training_fraction_grid,
        ):
            configuration = (
                int(values[0]),
                float(values[1]),
                int(values[2]),
                float(values[3]),
                float(values[4]),
            )
            if configuration not in seen_configs:
                configs.append(configuration)
                seen_configs.add(configuration)

        train_batches_by_fraction = {}
        subset_metadata_by_fraction = {}
        for training_fraction in sorted({entry[4] for entry in configs}):
            subset_batches = {}
            subset_metadata = {}
            hashes_by_recording = {}
            combined_digest = hashlib.sha256()
            for index in (0, 1):
                subset_batch, metadata = subset_training_batch_by_trial_blocks(
                    train_batches[index],
                    training_fraction,
                    seed=args.seed + 100003 * lag_index + 1009 * index,
                )
                subset_batches[index] = subset_batch
                subset_metadata[str(index)] = metadata
                batch_digest = _transition_batch_digest(subset_batch)
                hashes_by_recording[str(index)] = batch_digest
                combined_digest.update(str(index).encode("utf-8"))
                combined_digest.update(bytes.fromhex(batch_digest))
            train_batches_by_fraction[training_fraction] = subset_batches
            subset_metadata_by_fraction[str(training_fraction)] = {
                "sha256": combined_digest.hexdigest(),
                "sha256_by_recording": hashes_by_recording,
                "recordings": subset_metadata,
            }

        configuration_results = []
        baseline = None
        expected_hashes = None
        expected_calibration_hashes = None
        for (
            n_features,
            ridge,
            model_seed,
            floor_scale,
            training_fraction,
        ) in configs:
            is_baseline = (
                n_features,
                ridge,
                model_seed,
                floor_scale,
                training_fraction,
            ) == baseline_config
            subset_hash = subset_metadata_by_fraction[
                str(training_fraction)]["sha256"]
            try:
                scored = _score_pair_configuration(
                    train_batches_by_fraction[training_fraction],
                    calibration_batches,
                    test_batches,
                    n_features=n_features,
                    ridge=ridge,
                    seed=model_seed,
                    variance_floor_scale=floor_scale,
                    bootstrap_draws=args.bootstrap_draws,
                    lag_index=lag_index,
                    covariance_mode=args.covariance_mode,
                    run_mean_probe=is_baseline,
                    calibration_seed=args.seed + 6007 * lag_index,
                    energy_seed_base=args.seed + 5003 * lag_index,
                    bootstrap_seed_base=args.seed + 8009 * lag_index,
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                configuration_results.append({
                    "status": "model_fit_failed",
                    "n_features": n_features,
                    "ridge": ridge,
                    "seed": model_seed,
                    "variance_floor_scale": floor_scale,
                    "training_subset_fraction": training_fraction,
                    "training_subset_sha256": subset_hash,
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
                if is_baseline:
                    raise RuntimeError(
                        "base conditional model configuration failed") from error
                continue
            hashes = scored["target_test_transition_index_sha256"]
            if expected_hashes is None:
                expected_hashes = hashes
            elif hashes != expected_hashes:
                raise RuntimeError(
                    "model configurations do not share identical held-out transitions")
            calibration_hashes = scored["calibration_transition_index_sha256"]
            if expected_calibration_hashes is None:
                expected_calibration_hashes = calibration_hashes
            elif calibration_hashes != expected_calibration_hashes:
                raise RuntimeError(
                    "model configurations do not share identical calibration transitions")
            configuration_results.append({
                "status": "scored",
                "n_features": n_features,
                "ridge": ridge,
                "seed": model_seed,
                "variance_floor_scale": floor_scale,
                "training_subset_fraction": training_fraction,
                "training_subset_sha256": subset_hash,
                "delta_transfer": scored["delta_transfer"],
                "delta_transfer_nll_decomposition": (
                    scored["delta_transfer_nll_decomposition"]),
                "delta_closure": scored["delta_closure"],
                "calibration_diagnostics": scored["calibration_diagnostics"],
                "calibration_transition_index_sha256": calibration_hashes,
                "target_test_transition_index_sha256": hashes,
                "cross_fitted_mean_probe": scored["cross_fitted_mean_probe"],
            })
            if is_baseline:
                baseline = scored
        if baseline is None:
            raise RuntimeError("base conditional model configuration is missing")

        stability_scores = {
            str(index): {"nll": [], "energy": []}
            for index in (0, 1)
        }
        for configuration in configuration_results:
            if configuration["status"] != "scored":
                continue
            for index in (0, 1):
                closure = configuration["delta_closure"][str(index)]
                nll = closure["delta_closure"]
                energy = closure["delta_closure_energy_score"]
                stability_scores[str(index)]["nll"].append({
                    "mean": nll["mean_nats_per_transition"],
                    "ci": nll.get(
                        "recording_trial_block_bootstrap_95pct_ci_nats_per_transition"),
                })
                stability_scores[str(index)]["energy"].append({
                    "mean": energy["mean_state_only_minus_state_plus_history"],
                    "ci": energy.get("recording_trial_block_bootstrap_95pct_ci"),
                })
        stability_axes = {
            "feature_counts": sorted({entry[0] for entry in configs}),
            "ridge_values": sorted({entry[1] for entry in configs}),
            "random_seeds": sorted({entry[2] for entry in configs}),
            "variance_floor_scales": sorted({entry[3] for entry in configs}),
            "training_subset_hashes": sorted({
                metadata["sha256"]
                for metadata in subset_metadata_by_fraction.values()
            }),
        }
        stability_gate = assess_closure_stability(
            stability_scores,
            stability_axes,
            expected_configuration_count=len(configs),
        )

        lag_entry.update({
            "status": "scored",
            "comparison_tolerance_fraction": float(args.lag_tolerance_fraction),
            "nll_matrix_nats_per_transition": baseline["nll_matrix_nats_per_transition"],
            "delta_transfer": baseline["delta_transfer"],
            "delta_transfer_nll_decomposition": (
                baseline["delta_transfer_nll_decomposition"]),
            "delta_closure": baseline["delta_closure"],
            "calibration_diagnostics": baseline["calibration_diagnostics"],
            "cross_fitted_mean_probe": baseline["cross_fitted_mean_probe"],
            "calibration_transition_index_sha256": (
                baseline["calibration_transition_index_sha256"]),
            "test_transition_index_sha256": (
                baseline["target_test_transition_index_sha256"]),
            "transition_frame_envelopes": transition_frame_envelopes,
            "parameter_stability_runs": configuration_results,
            "parameter_stability_gate": stability_gate,
            "parameter_stability_factorial_sensitivity": (
                _factorial_sensitivity_analysis(configuration_results)
            ),
            "estimator_comparison": (
                _estimator_comparison(
                    train_batches,
                    calibration_batches,
                    test_batches,
                    sample_ids=(source.sample_id, target.sample_id),
                    n_features=args.n_features,
                    ridge=args.ridge,
                    seed=args.seed,
                    variance_floor_scale=args.variance_floor_scale,
                    bootstrap_draws=args.bootstrap_draws,
                    lag_index=lag_index,
                )
                if args.estimator_comparison
                else {"status": "not_requested"}
            ),
            "paired_score_interpretation": {
                "raw_continuous_density_nll_zero_is_a_decision_boundary": False,
                "paired_same_transition_nll_contrast_is_directional": True,
                "closure_contrast_definition": (
                    "state-only NLL minus state-plus-history NLL on identical "
                    "held-out target transitions"
                ),
            },
            "parameter_stability_protocol": {
                "feature_counts": stability_axes["feature_counts"],
                "ridge_values": stability_axes["ridge_values"],
                "random_seeds": stability_axes["random_seeds"],
                "variance_floor_scales": stability_axes["variance_floor_scales"],
                "training_fractions": sorted({entry[4] for entry in configs}),
                "training_subset_sha256_by_fraction": subset_metadata_by_fraction,
                "training_subset_selection": (
                    "deterministic random sampling of whole trial blocks, "
                    "independently within each recording"
                ),
                "same_projection_calibration_and_test_batches_across_configurations": True,
                "basis_fit_fixed_across_model_seeds": True,
                "bootstrap_seed_fixed_across_configurations": True,
                "energy_monte_carlo_seed_fixed_across_configurations": True,
                "state_only_uses_nonlinear_rff_transition_kernel": True,
                "state_only_and_history_models_match_rff_feature_count_and_output_dimension": True,
            },
            "full_matrix_launch_gate": {
                "status": "withheld",
                "reason": (
                    "A two-subject pair gate does not assess every subject's "
                    "projection and cannot authorize the full matrix."
                ),
            },
            "covariance_mode": args.covariance_mode,
            "target_test_transition_index_sha256": baseline[
                "target_test_transition_index_sha256"
            ],
            "model_capacity": {
                "random_fourier_features": int(args.n_features),
                "ridge": float(args.ridge),
                "seed": int(args.seed),
                "covariance_mode": args.covariance_mode,
                "variance_floor_scale": float(args.variance_floor_scale),
                "prediction_mode": "teacher-forced one-step conditional NLL on held-out target increments",
                "state_only_inputs": [
                    "current projected state",
                    "known continuous stimulus path",
                    "physical transition lag",
                ],
                "history_model_addition": (
                    f"{args.history_count} lagged projected states at native physical-lag multiples"
                ),
                "state_only_uses_nonlinear_rff_transition_kernel": True,
                "state_and_history_output_dimensions_equal": True,
                "state_only_and_history_model_rff_feature_count_equal": True,
                "history_state_count": int(args.history_count),
                "conditional_covariance": (
                    "state-dependent marginal scales times fixed shrunken full residual correlation"
                    if args.covariance_mode == "conditional_variance"
                    else "shared training-residual covariance shrunk toward its diagonal plus trace-scaled jitter"
                ),
                "covariance_scale_calibration_split": "calibration",
            },
            "capacity_audit": (
                _capacity_audit(
                    train_batches,
                    calibration_batches,
                    test_batches,
                    feature_counts=args.capacity_feature_counts,
                    ridge_values=args.capacity_ridge_values,
                    covariance_modes=args.capacity_covariance_modes,
                    seed=args.seed + 7001 * lag_index,
                    variance_floor_scale=args.variance_floor_scale,
                )
                if args.capacity_audit
                else {"status": "not_requested"}
            ),
        })
        lag_results[str(requested_tau)] = lag_entry

    affine: dict[str, Any] = {}
    for index, recording in recordings.items():
        occurrence_dt = recording.dt_s
        median_trial_frames = int(np.median(
            [hi - lo for lo, hi in recording.trial_intervals]))
        affine[str(index)] = audit_occurrences(
            occurrences[index]["train"],
            occurrences[index]["test"],
            ClosureAuditConfig(
                dt_s=occurrence_dt,
                lags=(1, 2, 4),
                history=3,
                ridge=1.0,
                bootstrap_block=max(1, median_trial_frames),
                bootstrap_draws=args.bootstrap_draws,
                seed=args.seed + index,
            ),
        )
    warnings = [
        (
            "The supplied calcium array is used unchanged; the merge stage references/copies it, but upstream cleaned-data transformations are not fully recorded."
            if normalization_mode == "frozen_preprocessed"
            else "Train-prefix channel z-scoring is applied to the supplied array; upstream filtering, detrending, interpolation, clipping, and nonlinear preprocessing remain unverified."
        ),
        "Cross-worm NLL transfer gaps include state/control support shift; inspect the included nearest-neighbor overlap diagnostics.",
        "The conditional model is a Gaussian RFF approximation; variance-floor and covariance conditioning diagnostics are reported per fit.",
        "Occurrence rows overlap in raw context; confidence intervals resample stimulus-trial blocks, not individual transitions.",
        "An independent trial-aligned calibration prefix fits one global covariance scale; the adjacent calibration and fit blocks remain time-dependent and are not assumed iid.",
        "Energy scores use paired seeded Monte Carlo draws and avoid covariance inverses/determinants; their units are projected-state units, not nats.",
        "Do not interpret raw NLL or closure gaps as comparable across different projections or projected dimensions.",
        "No infinitesimal diffusion tensor, formal Markov test, or causal salt effect is claimed.",
    ]
    if is_reference_basis:
        warnings.insert(
            0,
            "The frozen reference basis was fitted on the all-24 Toyoshima cohort, including these subjects; results are descriptive only.",
        )
    else:
        warnings.insert(
            0,
            "The train-only basis excludes both pair subjects and uses non-target training prefixes only; coefficients are fit on TDE-RICA's selected clean-cell subset.",
        )
    recording_metadata = {
        str(index): _split_metadata(
            recordings[index],
            splits[index],
            data_root,
            embed_width,
            normalization_mode=normalization_mode,
            normalization_stats=normalization_stats.get(str(index)),
        )
        for index in (0, 1)
    }
    return {
        "schema": "toyoshima_cross_worm_conditional_nll_v7",
        "status": "descriptive_observational_audit",
        "pair_members": {
            "0": {"sample_id": source.sample_id, "subject": source.subject},
            "1": {"sample_id": target.sample_id, "subject": target.subject},
        },
        "analysis_contract": {
            "within_vs_cross_use_identical_target_transitions_and_control_paths": True,
            "delta_transfer_separate_from_delta_closure": True,
            "information_retention_separate_from_predictive_nll": True,
            "shared_projection_channel_order_fixed_for_basis_comparison": (
                shared_channel_names is not None
            ),
            "basis_representation_transfer_separate_from_operator_transfer": True,
            "fit_calibration_test_raw_frame_segments_disjoint": all(
                metadata["raw_fit_calibration_test_frames_disjoint"]
                for metadata in recording_metadata.values()
            ),
            "fit_calibration_test_raw_frame_segments_cover_recording": all(
                metadata["raw_fit_calibration_test_frames_cover_recording"]
                for metadata in recording_metadata.values()
            ),
        },
        "basis": basis_record,
        "normalization_mode": normalization_mode,
        "calibration_fraction_of_pretest_prefix": float(args.calibration_fraction),
        "recordings": recording_metadata,
        "projection": {
            "method": "pairwise_shared_observed_channel_least_squares",
            "raw_recording_intersection_names": list(raw_observed_shared_names),
            "raw_recording_intersection_count": len(raw_observed_shared_names),
            "basis_observed_shared_channel_names": list(basis_observed_shared_names),
            "basis_observed_shared_channel_count": len(basis_observed_shared_names),
            "shared_channel_names": list(shared_names),
            "shared_channel_count": len(shared_names),
            "rank": int(projection_rank),
            "condition_number": float(condition) if np.isfinite(condition) else None,
            "spectrum": projection_spectrum,
            "channel_coverage_sweep": coverage_sweep,
        },
        "information_retention": {
            "per_recording": information_retention,
            "behavior_prediction": {
                "status": "unavailable",
                "reason": "Toyoshima manifest inputs include calcium and salt stimulus, not measured behavior outcomes.",
            },
        },
        "lags": lag_results,
        "affine_closure_diagnostic": affine,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=ROOT.parent / "data_ladder" / "c_elegans_unified")
    parser.add_argument("--profile", type=Path,
                        default=ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json")
    parser.add_argument("--basis", type=Path,
                        help="frozen TDE-RICA MAT/NPZ basis; defaults to the profile path")
    parser.add_argument("--basis-mode", choices=("reference", "train-only", "both"),
                        default="both")
    parser.add_argument("--source-sample-id", default="toyoshima_salt__1")
    parser.add_argument("--target-sample-id", default="toyoshima_salt__2")
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument(
        "--calibration-fraction", type=float, default=0.20,
        help="fraction of the pre-test prefix reserved for independent calibration",
    )
    parser.add_argument("--lags-s", type=float, nargs="+", default=[2.0, 5.0, 10.0, 20.0])
    parser.add_argument("--lag-tolerance-fraction", type=float, default=0.03)
    parser.add_argument("--history-count", type=int, default=3)
    parser.add_argument("--control-knots", type=int, default=5)
    parser.add_argument("--n-features", type=int, default=64)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument(
        "--covariance-mode",
        choices=StateConditionalGaussian.COVARIANCE_MODES,
        default="conditional_variance",
    )
    parser.add_argument("--capacity-audit", action="store_true")
    parser.add_argument(
        "--estimator-comparison",
        action="store_true",
        help=(
            "compare affine Gaussian, RFF shared-shrinkage, and existing "
            "RFF conditional-variance models on identical pair splits"
        ),
    )
    parser.add_argument(
        "--capacity-feature-counts",
        type=int,
        nargs="+",
        default=[16, 32, 64, 128],
    )
    parser.add_argument(
        "--capacity-ridge-values",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0, 10.0],
    )
    parser.add_argument(
        "--capacity-covariance-modes",
        choices=StateConditionalGaussian.COVARIANCE_MODES,
        nargs="+",
        default=list(StateConditionalGaussian.COVARIANCE_MODES),
    )
    parser.add_argument("--bootstrap-draws", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variance-floor-scale", type=float, default=1.0)
    parser.add_argument("--stability-feature-counts", type=int, nargs="+")
    parser.add_argument("--stability-seeds", type=int, nargs="+")
    parser.add_argument("--stability-variance-floor-scales", type=float, nargs="+")
    parser.add_argument("--stability-ridge-values", type=float, nargs="+")
    parser.add_argument("--stability-training-fractions", type=float, nargs="+")
    parser.add_argument("--normalization-mode",
                        choices=("frozen_preprocessed", "train_only_normalized"),
                        default="frozen_preprocessed")
    parser.add_argument("--coverage-counts", type=int, nargs="+", default=[9, 32, 64, 96],
                        help="projection-conditioning levels; these do not refit transition models")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "toyoshima_cross_worm_audit.json")
    args = parser.parse_args()
    if not args.lags_s or any(not np.isfinite(value) or value <= 0 for value in args.lags_s):
        parser.error("--lags-s values must be finite and positive")
    if not np.isfinite(args.lag_tolerance_fraction) or args.lag_tolerance_fraction < 0:
        parser.error("--lag-tolerance-fraction must be finite and nonnegative")
    if not 0.0 < args.train_fraction < 1.0:
        parser.error("--train-fraction must be between zero and one")
    if not 0.0 < args.calibration_fraction < 1.0:
        parser.error("--calibration-fraction must be between zero and one")
    if args.history_count < 1 or args.control_knots < 2 or args.n_features < 4:
        parser.error("history/control sizes and feature count are invalid")
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive")
    if args.bootstrap_draws < 0:
        parser.error("--bootstrap-draws must be nonnegative")
    if not args.capacity_feature_counts or any(
        value < 4 for value in args.capacity_feature_counts
    ):
        parser.error("--capacity-feature-counts must contain integers >= 4")
    if len(set(args.capacity_feature_counts)) != len(args.capacity_feature_counts):
        parser.error("--capacity-feature-counts must be unique")
    if (
        not args.capacity_ridge_values
        or any(not np.isfinite(value) or value <= 0 for value in args.capacity_ridge_values)
    ):
        parser.error("--capacity-ridge-values must be finite and positive")
    if len(set(args.capacity_ridge_values)) != len(args.capacity_ridge_values):
        parser.error("--capacity-ridge-values must be unique")
    if args.stability_feature_counts and any(value < 4 for value in args.stability_feature_counts):
        parser.error("all stability feature counts must be at least four")
    if args.stability_seeds and len(set(args.stability_seeds)) != len(args.stability_seeds):
        parser.error("--stability-seeds must be unique")
    if args.stability_feature_counts and len(set(args.stability_feature_counts)) != len(args.stability_feature_counts):
        parser.error("--stability-feature-counts must be unique")
    ridge_values = args.stability_ridge_values or [args.ridge]
    if any(not np.isfinite(value) or value <= 0 for value in ridge_values):
        parser.error("--stability-ridge-values must be finite and positive")
    if len(set(ridge_values)) != len(ridge_values):
        parser.error("--stability-ridge-values must be unique")
    training_fractions = args.stability_training_fractions or [1.0]
    if any(
        not np.isfinite(value) or not 0.0 < value <= 1.0
        for value in training_fractions
    ):
        parser.error("--stability-training-fractions must be in (0, 1]")
    if len(set(training_fractions)) != len(training_fractions):
        parser.error("--stability-training-fractions must be unique")
    floor_scales = args.stability_variance_floor_scales or [args.variance_floor_scale]
    if (
        not np.isfinite(args.variance_floor_scale) or args.variance_floor_scale <= 0
        or any(not np.isfinite(value) or value <= 0 for value in floor_scales)
    ):
        parser.error("variance floor scales must be finite and positive")
    if args.stability_variance_floor_scales and len(
        set(args.stability_variance_floor_scales)
    ) != len(args.stability_variance_floor_scales):
        parser.error("--stability-variance-floor-scales must be unique")
    if not args.coverage_counts or any(value < 1 for value in args.coverage_counts):
        parser.error("--coverage-counts must contain positive integers")
    if len(set(args.coverage_counts)) != len(args.coverage_counts):
        parser.error("--coverage-counts must be unique")
    if args.normalization_mode == "train_only_normalized" and args.basis_mode != "train-only":
        parser.error("train_only_normalized requires --basis-mode train-only")
    if args.basis_mode == "train-only" and args.basis:
        parser.error("--basis is only used with the reference basis mode")

    basis_runs = {}
    excluded_subjects = None
    shared_channels = None
    data_root = args.data_root.resolve()
    if args.basis_mode == "both":
        rows = _manifest_rows(data_root)
        if args.source_sample_id not in rows or args.target_sample_id not in rows:
            parser.error("source/target sample ID is absent from the Toyoshima manifest")
        if rows[args.source_sample_id]["subject"] == rows[args.target_sample_id]["subject"]:
            parser.error("cross-worm audit requires distinct manifest subjects")
        excluded_subjects = {
            rows[args.source_sample_id]["subject"],
            rows[args.target_sample_id]["subject"],
        }
        profile_path = args.profile.resolve()
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        source = _load_recording(data_root, rows[args.source_sample_id])
        target = _load_recording(data_root, rows[args.target_sample_id])
        minimum_frames = _minimum_split_frames(args, profile, (source, target))
        train_basis = _fit_train_only_basis(
            data_root,
            rows,
            profile,
            excluded_subjects=excluded_subjects,
            train_fraction=args.train_fraction,
            calibration_fraction=args.calibration_fraction,
            minimum_frames=minimum_frames,
            seed=args.seed,
            normalization_mode=args.normalization_mode,
        )
        reference_path = (
            args.basis.resolve()
            if args.basis
            else (ROOT / profile["basis_mat"]).resolve()
        )
        _, reference_names = _load_fixed_basis(reference_path)
        source = _load_recording(data_root, rows[args.source_sample_id])
        target = _load_recording(data_root, rows[args.target_sample_id])
        common = (
            set(reference_names)
            & set(train_basis["names"])
            & set(source.channel_names)
            & set(target.channel_names)
        )
        shared_channels = tuple(name for name in reference_names if name in common)
        basis_runs["all_cohort_reference"] = _run_pair(
            args, shared_channel_names=shared_channels)
        basis_runs["train_only_non_target"] = _run_pair(
            args, train_basis, shared_channel_names=shared_channels)
    elif args.basis_mode == "reference":
        basis_runs["all_cohort_reference"] = _run_pair(args)
    else:
        rows = _manifest_rows(data_root)
        if args.source_sample_id not in rows or args.target_sample_id not in rows:
            parser.error("source/target sample ID is absent from the Toyoshima manifest")
        if rows[args.source_sample_id]["subject"] == rows[args.target_sample_id]["subject"]:
            parser.error("cross-worm audit requires distinct manifest subjects")
        excluded_subjects = {
            rows[args.source_sample_id]["subject"],
            rows[args.target_sample_id]["subject"],
        }
        profile_path = args.profile.resolve()
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        source = _load_recording(data_root, rows[args.source_sample_id])
        target = _load_recording(data_root, rows[args.target_sample_id])
        minimum_frames = _minimum_split_frames(args, profile, (source, target))
        train_basis = _fit_train_only_basis(
            data_root,
            rows,
            profile,
            excluded_subjects=excluded_subjects,
            train_fraction=args.train_fraction,
            calibration_fraction=args.calibration_fraction,
            minimum_frames=minimum_frames,
            seed=args.seed,
            normalization_mode=args.normalization_mode,
        )
        basis_runs["train_only_non_target"] = _run_pair(args, train_basis)

    run_configuration = {
        "source_sample_id": args.source_sample_id,
        "target_sample_id": args.target_sample_id,
        "basis_mode": args.basis_mode,
        "normalization_mode": args.normalization_mode,
        "lags_s": [float(value) for value in args.lags_s],
        "lag_tolerance_fraction": float(args.lag_tolerance_fraction),
        "train_fraction": float(args.train_fraction),
        "calibration_fraction": float(args.calibration_fraction),
        "history_count": int(args.history_count),
        "control_knots": int(args.control_knots),
        "n_features": int(args.n_features),
        "ridge": float(args.ridge),
        "covariance_mode": args.covariance_mode,
        "variance_floor_scale": float(args.variance_floor_scale),
        "seed": int(args.seed),
        "bootstrap_draws": int(args.bootstrap_draws),
        "estimator_comparison": bool(args.estimator_comparison),
        "capacity_audit": bool(args.capacity_audit),
        "capacity_feature_counts": [
            int(value) for value in args.capacity_feature_counts
        ],
        "capacity_ridge_values": [
            float(value) for value in args.capacity_ridge_values
        ],
        "capacity_covariance_modes": list(args.capacity_covariance_modes),
        "coverage_counts": [int(value) for value in args.coverage_counts],
        "stability_feature_counts": [
            int(value) for value in (
                args.stability_feature_counts or [args.n_features])
        ],
        "stability_ridge_values": [
            float(value) for value in (args.stability_ridge_values or ridge_values)
        ],
        "stability_seeds": [
            int(value) for value in (args.stability_seeds or [args.seed])
        ],
        "stability_variance_floor_scales": [
            float(value) for value in (
                args.stability_variance_floor_scales or floor_scales)
        ],
        "stability_training_fractions": [
            float(value) for value in (
                args.stability_training_fractions or [1.0])
        ],
        "dataset_manifest_sha256": _sha256_file(data_root / "manifest.csv"),
        "profile_sha256": _sha256_file(args.profile.resolve()),
    }
    run_configuration_sha256 = hashlib.sha256(
        json.dumps(run_configuration, sort_keys=True).encode("utf-8")
    ).hexdigest()
    scored_lags = [
        entry
        for run in basis_runs.values()
        for entry in run.get("lags", {}).values()
        if entry.get("status") == "scored"
    ]
    all_scored_lags_pass_frame_gate = bool(scored_lags) and all(
        all(
            report["no_future_calcium_leakage"]
            for split_reports in entry["transition_frame_envelopes"].values()
            for report in split_reports.values()
        )
        for entry in scored_lags
    )
    result = {
        "schema": "toyoshima_cross_worm_basis_comparison_v6",
        "status": "descriptive_observational_audit",
        "normalization_mode": args.normalization_mode,
        "run_configuration": run_configuration,
        "comparison_contract": {
            "basis_modes": list(basis_runs),
            "run_configuration_sha256": run_configuration_sha256,
            "scored_lag_count": len(scored_lags),
            "all_scored_lags_pass_raw_frame_envelopes": (
                all_scored_lags_pass_frame_gate),
            "within_vs_cross_comparison_uses_same_target_transitions_per_basis": True,
            "delta_transfer_separate_from_delta_closure": True,
            "information_retention_separate_from_predictive_nll": True,
            "shared_projection_channel_names_match_across_basis_modes": (
                shared_channels is not None
            ),
            "representation_basis_comparison_separate_from_operator_transfer": True,
            "train_only_excluded_subjects": (
                sorted(excluded_subjects) if excluded_subjects is not None else None
            ),
        },
        "parameter_stability_grid": {
            "feature_counts": args.stability_feature_counts or [args.n_features],
            "ridge_values": ridge_values,
            "random_seeds": args.stability_seeds or [args.seed],
            "variance_floor_scales": floor_scales,
            "training_fractions": training_fractions,
            "basis_fit_fixed_across_model_seeds": True,
        },
        "full_matrix_launch_gate": {
            "status": "withheld",
            "reason": (
                "Pair-level stability is scoped to two subjects and one projection; "
                "the full matrix requires a passing per-subject gate for every target."
            ),
        },
        "projection_coverage_counts": args.coverage_counts,
        "basis_runs": basis_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Toyoshima cross-worm audit: {args.output}")
    for basis_mode, run in basis_runs.items():
        print(f"basis={basis_mode}")
        for tau_s, entry in run["lags"].items():
            if entry["status"] != "scored":
                print(f"  tau={tau_s}s: {entry['status']}")
                continue
            print(f"  tau={tau_s}s: {entry['delta_transfer']}")
            closure = {
                key: value["delta_closure"]["mean_nats_per_transition"]
                for key, value in entry["delta_closure"].items()
            }
            print(f"    delta_closure={closure}")

if __name__ == "__main__":
    main()

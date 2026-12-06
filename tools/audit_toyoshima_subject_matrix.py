#!/usr/bin/env python3
"""Grouped Toyoshima subject-level within/cross conditional-NLL matrices."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from dataclasses import replace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import audit_toyoshima_transfer as pilot
from tderica_free_run import _load_fixed_basis
from toyoshima_transfer import (
    StateConditionalGaussian,
    _max_subject_group_lag_difference,
    concatenate_transition_batches,
    make_transition_batch,
    nearest_native_lag,
    delay_window_reconstruction_metrics,
    project_delay_windows,
    projection_coverage_sweep,
    shared_basis_projection,
    split_raw_time,
    state_covariance_diagnostics,
    summarize_history_contrast,
    summarize_nll_terms,
    summarize_nll_term_contrast,
    summarize_scores,
    summarize_transfer_contrast,
    support_overlap,
    train_only_channel_zscore,
    apply_train_only_channel_zscore,
    cross_fitted_mean_probe,
    summarize_energy_contrast,
    summarize_energy_scores,
)


def _stable_seed(seed: int, *labels: str) -> int:
    digest = hashlib.sha256("\0".join(labels).encode("utf-8")).digest()
    return int(seed + int.from_bytes(digest[:4], "little")) % (2**31 - 1)


def _target_digest(
    recording_batches: dict[str, Any],
    sample_ids: list[str],
    split_key: str = "test",
) -> str:
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        digest.update(sample_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(
            np.asarray(
                recording_batches[sample_id][split_key].start_frame_indices,
                dtype=np.int64,
            ).tobytes()
        )
    return digest.hexdigest()


def _basis_metadata(
    metadata: dict[str, Any],
    coefficients: np.ndarray,
    basis_names: list[str],
    profile_path: Path,
) -> dict[str, Any]:
    result = dict(metadata)
    result.update({
        "components": int(coefficients.shape[0]),
        "embed_width_frames": int(coefficients.shape[1]),
        "basis_channels": int(coefficients.shape[2]),
        "basis_channel_names": list(basis_names),
        "profile_path": str(profile_path),
        "profile_sha256": pilot._sha256_file(profile_path),
    })
    return result


def _make_recording_batches(
    recordings: list[Any],
    splits: dict[str, Any],
    occurrences: dict[str, dict[str, np.ndarray]],
    *,
    lag_by_sample: dict[str, tuple[int, float]],
    embed_width: int,
    history_count: int,
    control_knots: int,
) -> dict[str, dict[str, Any]]:
    result = {}
    for recording_id, recording in enumerate(recordings):
        sample_id = recording.sample_id
        split = splits[sample_id]
        lag_frames = lag_by_sample[sample_id][0]
        common = {
            "dt_s": recording.dt_s,
            "lag_frames": lag_frames,
            "embed_width": embed_width,
            "history_count": history_count,
            "control_knots": control_knots,
            "recording_id": recording_id,
        }
        result[sample_id] = {
            "train": make_transition_batch(
                occurrences[sample_id]["train"],
                split.train_stimulus,
                split.train_trials,
                **common,
            ),
            "calibration": make_transition_batch(
                occurrences[sample_id]["calibration"],
                split.calibration_stimulus,
                split.calibration_trials,
                raw_frame_offset=split.calibration_boundary_frame,
                **common,
            ),
            "test": make_transition_batch(
                occurrences[sample_id]["test"],
                split.test_stimulus,
                split.test_trials,
                raw_frame_offset=split.boundary_frame,
                **common,
            ),
        }
    return result


def _fit_score_cell(
    args: argparse.Namespace,
    source_subject: str,
    target_subject: str,
    source_train: Any,
    source_calibration: Any,
    target_train: Any,
    target_calibration: Any,
    target_test: Any,
    *,
    requested_tau: float,
    lag_index: int,
    run_mean_probe: bool = False,
) -> dict[str, Any]:
    variance_floor_scale = getattr(args, "variance_floor_scale", 1.0)
    covariance_mode = getattr(args, "covariance_mode", "conditional_variance")
    target_model = StateConditionalGaussian(
        n_features=args.n_features,
        ridge=args.ridge,
        seed=_stable_seed(args.seed, target_subject, str(requested_tau), "state"),
        include_history=False,
        variance_floor_scale=variance_floor_scale,
        covariance_mode=covariance_mode,
    ).fit(target_train)
    if source_subject == target_subject:
        source_model = target_model
    else:
        source_model = StateConditionalGaussian(
            n_features=args.n_features,
            ridge=args.ridge,
            seed=_stable_seed(args.seed, source_subject, str(requested_tau), "state"),
            include_history=False,
            variance_floor_scale=variance_floor_scale,
            covariance_mode=covariance_mode,
        ).fit(source_train)
    target_calibration_diagnostics = target_model.calibrate(
        target_calibration,
        seed=_stable_seed(args.seed, target_subject, str(requested_tau), "calibration"),
    )
    if source_model is target_model:
        source_calibration_diagnostics = target_calibration_diagnostics
    else:
        source_calibration_diagnostics = source_model.calibrate(
            source_calibration,
            seed=_stable_seed(args.seed, source_subject, str(requested_tau), "calibration"),
        )

    output_dimension = int(target_test.delta.shape[1])
    within_terms = target_model.score_nll_terms(
        target_test, covariance_spectrum_sample_count=256)
    cross_terms = (
        within_terms
        if source_model is target_model
        else source_model.score_nll_terms(
            target_test, covariance_spectrum_sample_count=256)
    )
    history_model = StateConditionalGaussian(
        n_features=args.n_features,
        ridge=args.ridge,
        seed=_stable_seed(args.seed, target_subject, str(requested_tau), "history"),
        include_history=True,
        variance_floor_scale=variance_floor_scale,
        covariance_mode=covariance_mode,
    ).fit(target_train)
    history_calibration_diagnostics = history_model.calibrate(
        target_calibration,
        seed=_stable_seed(args.seed, target_subject, str(requested_tau), "history-calibration"),
    )
    history_terms = history_model.score_nll_terms(
        target_test, covariance_spectrum_sample_count=256)
    energy_seed = _stable_seed(
        args.seed, target_subject, str(requested_tau), "energy-score")
    within_energy_scores = target_model.score_energy(
        target_test, draws=32, seed=energy_seed)
    history_energy_scores = history_model.score_energy(
        target_test, draws=32, seed=energy_seed)
    mean_probe = (
        cross_fitted_mean_probe(
            target_train,
            n_features=args.n_features,
            ridge=args.ridge,
            seed=_stable_seed(
                args.seed, target_subject, str(requested_tau), "mean-probe"),
            bootstrap_draws=args.bootstrap_draws,
        )
        if run_mean_probe else {"status": "not_requested"}
    )
    within_scores = within_terms["nll_per_transition"]
    cross_scores = cross_terms["nll_per_transition"]
    history_scores = history_terms["nll_per_transition"]
    return {
        "status": "scored",
        "cross_operator_nll": summarize_scores(
            cross_scores,
            target_test.trial_ids,
            draws=args.bootstrap_draws,
            seed=args.seed + 2003 * lag_index,
            output_dimension=output_dimension,
            recording_ids=target_test.recording_ids,
        ),
        "cross_operator_nll_decomposition": summarize_nll_terms(
            cross_terms, output_dimension),
        "within_operator_nll": summarize_scores(
            within_scores,
            target_test.trial_ids,
            draws=args.bootstrap_draws,
            seed=args.seed + 3001 * lag_index,
            output_dimension=output_dimension,
            recording_ids=target_test.recording_ids,
        ),
        "within_operator_nll_decomposition": summarize_nll_terms(
            within_terms, output_dimension),
        "delta_transfer": summarize_transfer_contrast(
            cross_scores,
            within_scores,
            target_test,
            bootstrap_draws=args.bootstrap_draws,
            seed=args.seed + 4001 * lag_index,
        ),
        "delta_transfer_nll_decomposition": summarize_nll_term_contrast(
            cross_terms, within_terms, output_dimension),
        "within_subject_closure": {
            "state_only_nll": summarize_scores(
                within_scores,
                target_test.trial_ids,
                draws=args.bootstrap_draws,
                seed=args.seed + 3001 * lag_index,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "state_only_nll_decomposition": summarize_nll_terms(
                within_terms, output_dimension),
            "state_plus_history_nll": summarize_scores(
                history_scores,
                target_test.trial_ids,
                draws=args.bootstrap_draws,
                seed=args.seed + 5003 * lag_index,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "state_plus_history_nll_decomposition": summarize_nll_terms(
                history_terms, output_dimension),
            "delta_closure": summarize_history_contrast(
                within_scores,
                history_scores,
                target_test,
                bootstrap_draws=args.bootstrap_draws,
                seed=args.seed + 6007 * lag_index,
            ),
            "delta_closure_nll_decomposition": summarize_nll_term_contrast(
                within_terms, history_terms, output_dimension),
            "state_only_energy_score": summarize_energy_scores(
                within_energy_scores,
                target_test.trial_ids,
                draws=args.bootstrap_draws,
                seed=energy_seed + 1,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "state_plus_history_energy_score": summarize_energy_scores(
                history_energy_scores,
                target_test.trial_ids,
                draws=args.bootstrap_draws,
                seed=energy_seed + 2,
                output_dimension=output_dimension,
                recording_ids=target_test.recording_ids,
            ),
            "delta_closure_energy_score": summarize_energy_contrast(
                within_energy_scores,
                history_energy_scores,
                target_test,
                bootstrap_draws=args.bootstrap_draws,
                seed=energy_seed + 3,
            ),
            "energy_score_protocol": {
                "monte_carlo_draws_per_transition": 32,
                "seed": int(energy_seed),
                "uses_covariance_inverse_or_determinant": False,
                "covariance_scale_fit_on_calibration_segment": True,
            },
        },
        "model_fit_diagnostics": {
            "source_state_only": source_model.fit_diagnostics(),
            "target_state_only": target_model.fit_diagnostics(),
            "target_state_plus_history": history_model.fit_diagnostics(),
        },
        "calibration_diagnostics": {
            "source_state_only": source_calibration_diagnostics,
            "target_state_only": target_calibration_diagnostics,
            "target_state_plus_history": history_calibration_diagnostics,
        },
        "target_calibration_transition_count": int(target_calibration.size),
        "target_calibration_transition_index_sha256": pilot._window_digest(
            target_calibration),
        "cross_fitted_mean_probe": mean_probe,
        "score_diagnostics": {
            "source_state_only": source_model.score_diagnostics(
                target_test, terms=cross_terms),
            "target_state_only": target_model.score_diagnostics(
                target_test, terms=within_terms),
            "target_state_plus_history": history_model.score_diagnostics(
                target_test, terms=history_terms),
        },
        "support_overlap": support_overlap(source_train, target_test),
        "actual_tau_s_source_range": [
            float(source_train.tau_s.min()), float(source_train.tau_s.max())
        ],
        "actual_tau_s_target_range": [
            float(target_test.tau_s.min()), float(target_test.tau_s.max())
        ],
        "target_test_transition_count": int(target_test.size),
        "output_dimension": output_dimension,
    }

def _evaluate_target_fold(
    args: argparse.Namespace,
    profile: dict[str, Any],
    profile_path: Path,
    recordings_by_subject: dict[str, list[Any]],
    splits: dict[str, Any],
    basis_spec: dict[str, Any],
    target_subject: str,
    subjects: list[str],
    shared_channels_by_source: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    coefficients = np.asarray(basis_spec["coefficients"], dtype=np.float64)
    basis_names = list(basis_spec["names"])
    basis_info = _basis_metadata(
        basis_spec["metadata"], coefficients, basis_names, profile_path
    )
    if coefficients.shape[:2] != (
        int(profile["components"]), int(profile["embed_width"])
    ):
        raise ValueError("basis shape differs from the Toyoshima profile")

    target_recordings = recordings_by_subject[target_subject]
    cells: dict[str, Any] = {}
    for source_subject in subjects:
        source_recordings = recordings_by_subject[source_subject]
        pair_recordings = {
            recording.sample_id: recording
            for recording in source_recordings + target_recordings
        }
        pair_list = list(pair_recordings.values())
        name_sets = [recording.channel_names for recording in pair_list]
        try:
            shared_names, projection, rank, condition, spectrum = shared_basis_projection(
                coefficients,
                basis_names,
                name_sets,
                shared_channel_names=(
                    None
                    if shared_channels_by_source is None
                    else shared_channels_by_source[source_subject]
                ),
            )
        except ValueError as error:
            cells[source_subject] = {
                "status": "projection_unavailable",
                "reason": str(error),
            }
            continue
        observed_intersection = set(name_sets[0])
        for values in name_sets[1:]:
            observed_intersection.intersection_update(values)
        basis_observed_names = tuple(
            name for name in basis_names if name in observed_intersection)
        projection_info = {
            "method": "pairwise_shared_observed_channel_least_squares",
            "raw_recording_intersection_count": len(observed_intersection),
            "basis_observed_shared_channel_names": list(basis_observed_names),
            "basis_observed_shared_channel_count": len(basis_observed_names),
            "shared_channel_names": list(shared_names),
            "shared_channel_count": len(shared_names),
            "rank": int(rank),
            "condition_number": float(condition) if np.isfinite(condition) else None,
            "spectrum": spectrum,
            "channel_coverage_sweep": projection_coverage_sweep(
                coefficients,
                basis_names,
                name_sets,
                getattr(args, "coverage_counts", (9, 32, 64, 96)),
            ),
        }
        if rank != coefficients.shape[0]:
            cells[source_subject] = {
                "status": "projection_rank_deficient",
                "projection": projection_info,
            }
            continue

        occurrences: dict[str, dict[str, np.ndarray]] = {}
        projection_failed = None
        for recording in pair_list:
            split = splits.get(recording.sample_id)
            if split is None:
                projection_failed = "raw_time_split_unavailable"
                break
            occurrences[recording.sample_id] = {
                "train": project_delay_windows(
                    split.train_calcium,
                    recording.channel_names,
                    shared_names,
                    projection,
                    embed_width=int(profile["embed_width"]),
                ),
                "calibration": project_delay_windows(
                    split.calibration_calcium,
                    recording.channel_names,
                    shared_names,
                    projection,
                    embed_width=int(profile["embed_width"]),
                ),
                "test": project_delay_windows(
                    split.test_calcium,
                    recording.channel_names,
                    shared_names,
                    projection,
                    embed_width=int(profile["embed_width"]),
                ),
            }
        if projection_failed:
            cells[source_subject] = {
                "status": projection_failed,
                "projection": projection_info,
            }
            continue
        information_retention = {
            recording.sample_id: {
                "projected_train_state_covariance": state_covariance_diagnostics(
                    occurrences[recording.sample_id]["train"]),
                "projected_test_state_covariance": state_covariance_diagnostics(
                    occurrences[recording.sample_id]["test"]),
                "projected_calibration_state_covariance": state_covariance_diagnostics(
                    occurrences[recording.sample_id]["calibration"]),
                "delay_window_reconstruction": delay_window_reconstruction_metrics(
                    splits[recording.sample_id].train_calcium,
                    splits[recording.sample_id].test_calcium,
                    recording.channel_names,
                    shared_names,
                    occurrences[recording.sample_id]["train"],
                    occurrences[recording.sample_id]["test"],
                    embed_width=int(profile["embed_width"]),
                ),
            }
            for recording in pair_list
        }


        lag_results = {}
        for lag_index, requested_tau in enumerate(args.lags_s):
            lag_by_sample = {
                recording.sample_id: nearest_native_lag(recording.dt_s, requested_tau)
                for recording in pair_list
            }
            source_taus = [
                lag_by_sample[recording.sample_id][1]
                for recording in source_recordings
            ]
            target_taus = [
                lag_by_sample[recording.sample_id][1]
                for recording in target_recordings
            ]
            max_difference = _max_subject_group_lag_difference(
                source_subject,
                target_subject,
                source_taus,
                target_taus,
            )
            if max_difference > args.lag_tolerance_fraction * requested_tau:
                lag_results[str(requested_tau)] = {
                    "status": "native_lag_mismatch",
                    "requested_tau_s": float(requested_tau),
                    "source_tau_s_range": [min(source_taus), max(source_taus)],
                    "target_tau_s_range": [min(target_taus), max(target_taus)],
                    "native_lag_match_scope": (
                        "same_subject_diagonal"
                        if source_subject == target_subject
                        else "all_source_target_recording_pairs"
                    ),
                    "max_source_target_tau_difference_s": float(max_difference),
                    "comparison_tolerance_fraction": float(args.lag_tolerance_fraction),
                }
                continue

            try:
                recording_batches = _make_recording_batches(
                    pair_list,
                    splits,
                    occurrences,
                    lag_by_sample=lag_by_sample,
                    embed_width=int(profile["embed_width"]),
                    history_count=args.history_count,
                    control_knots=args.control_knots,
                )
                source_train = concatenate_transition_batches([
                    recording_batches[recording.sample_id]["train"]
                    for recording in source_recordings
                ])
                target_train = concatenate_transition_batches([
                    recording_batches[recording.sample_id]["train"]
                    for recording in target_recordings
                ])
                source_calibration = concatenate_transition_batches([
                    recording_batches[recording.sample_id]["calibration"]
                    for recording in source_recordings
                ])
                target_calibration = concatenate_transition_batches([
                    recording_batches[recording.sample_id]["calibration"]
                    for recording in target_recordings
                ])
                target_test = concatenate_transition_batches([
                    recording_batches[recording.sample_id]["test"]
                    for recording in target_recordings
                ])
            except ValueError as error:
                lag_results[str(requested_tau)] = {
                    "status": "insufficient_transitions",
                    "reason": str(error),
                    "requested_tau_s": float(requested_tau),
                }
                continue

            try:
                cell = _fit_score_cell(
                    args,
                    source_subject,
                    target_subject,
                    source_train,
                    source_calibration,
                    target_train,
                    target_calibration,
                    target_test,
                    requested_tau=requested_tau,
                    lag_index=lag_index,
                    run_mean_probe=(source_subject == target_subject),
                )
            except (ValueError, np.linalg.LinAlgError) as error:
                lag_results[str(requested_tau)] = {
                    "status": "model_fit_failed",
                    "reason": str(error),
                    "requested_tau_s": float(requested_tau),
                }
                continue
            cell.update({
                "requested_tau_s": float(requested_tau),
                "source_recording_count": len(source_recordings),
                "target_recording_count": len(target_recordings),
                "source_train_transition_count": int(source_train.size),
                "target_train_transition_count": int(target_train.size),
                "source_calibration_transition_count": int(
                    source_calibration.size),
                "target_calibration_transition_count": int(
                    target_calibration.size),
                "native_lag_match_scope": (
                    "same_subject_diagonal"
                    if source_subject == target_subject
                    else "all_source_target_recording_pairs"
                ),
                "source_target_tau_max_difference_s": float(max_difference),
                "same_target_test_transition_index_sha256": _target_digest(
                    recording_batches,
                    [recording.sample_id for recording in target_recordings],
                ),
                "same_target_calibration_transition_index_sha256": _target_digest(
                    recording_batches,
                    [recording.sample_id for recording in target_recordings],
                    "calibration",
                ),
            })
            lag_results[str(requested_tau)] = cell

        cells[source_subject] = {
            "status": "scored" if any(
                value.get("status") == "scored" for value in lag_results.values()
            ) else "no_scored_lags",
            "projection": projection_info,
            "lags": lag_results,
            "information_retention": information_retention,
        }

    return {
        "target_subject": target_subject,
        "target_sample_ids": [r.sample_id for r in target_recordings],
        "basis": basis_info,
        "source_to_target_cells": cells,
    }


def _run_basis_matrix(
    args: argparse.Namespace,
    profile: dict[str, Any],
    profile_path: Path,
    rows: dict[str, dict[str, str]],
    recordings_by_subject: dict[str, list[Any]],
    splits: dict[str, Any],
    subjects: list[str],
    *,
    reference_spec: dict[str, Any] | None,
    train_only: bool,
    target_basis_specs: dict[str, dict[str, Any]] | None = None,
    shared_channels_by_target: dict[str, dict[str, tuple[str, ...]]] | None = None,
) -> dict[str, Any]:
    target_folds = {}
    data_root = args.data_root.resolve()
    for target_subject in subjects:
        basis_spec = reference_spec
        if train_only:
            if target_basis_specs is None:
                minimum_frames = pilot._minimum_split_frames(
                    args,
                    profile,
                    [
                        recording
                        for group in recordings_by_subject.values()
                        for recording in group
                    ],
                )
                basis_spec = pilot._fit_train_only_basis(
                    data_root,
                    rows,
                    profile,
                    excluded_subjects={target_subject},
                    train_fraction=args.train_fraction,
                    calibration_fraction=args.calibration_fraction,
                    minimum_frames=minimum_frames,
                    seed=args.seed,
                    normalization_mode=getattr(
                        args, "normalization_mode", "frozen_preprocessed"),
                )
            else:
                basis_spec = target_basis_specs[target_subject]
        if basis_spec is None:
            raise RuntimeError("basis specification was not created")
        shared_by_source = (
            None
            if shared_channels_by_target is None
            else shared_channels_by_target[target_subject]
        )
        target_folds[target_subject] = _evaluate_target_fold(
            args,
            profile,
            profile_path,
            recordings_by_subject,
            splits,
            basis_spec,
            target_subject,
            subjects,
            shared_channels_by_source=shared_by_source,
        )
    return {
        "basis_mode": (
            "target_subject_held_out_train_only" if train_only
            else "all_cohort_frozen_reference"
        ),
        "matrix_scope": (
            "target-specific basis per column; compare transfer cells within a target column"
            if train_only
            else "all-cohort descriptive reference basis"
        ),
        "target_folds": target_folds,
    }


def _run_subject_matrix(args: argparse.Namespace) -> dict[str, Any]:
    data_root = args.data_root.resolve()
    profile_path = args.profile.resolve()
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    rows = pilot._manifest_rows(data_root)
    recordings = [pilot._load_recording(data_root, row) for _, row in sorted(rows.items())]
    recordings_by_subject: dict[str, list[Any]] = {}
    for recording in recordings:
        recordings_by_subject.setdefault(recording.subject, []).append(recording)
    all_subjects = sorted(recordings_by_subject)
    subjects = all_subjects[:args.max_subjects] if args.max_subjects else all_subjects
    if len(subjects) < 2:
        raise ValueError("subject matrix requires at least two distinct subjects")
    normalization_mode = getattr(args, "normalization_mode", "frozen_preprocessed")
    if normalization_mode not in ("frozen_preprocessed", "train_only_normalized"):
        raise ValueError("unknown calcium normalization mode")
    if normalization_mode == "train_only_normalized" and args.basis_mode != "train-only":
        raise ValueError(
            "train_only_normalized requires --basis-mode train-only; the frozen "
            "reference basis uses supplied preprocessing coordinates"
        )

    embed_width = int(profile["embed_width"])
    maximum_lag_frames = max(
        nearest_native_lag(recording.dt_s, tau)[0]
        for recording in recordings for tau in args.lags_s
    )
    minimum_frames = embed_width + args.n_features + 4 * maximum_lag_frames
    splits = {}
    split_errors = {}
    for recording in recordings:
        try:
            splits[recording.sample_id] = split_raw_time(
                recording.calcium,
                recording.stimulus,
                recording.trial_intervals,
                train_fraction=args.train_fraction,
                calibration_fraction=args.calibration_fraction,
                min_train_frames=minimum_frames,
                min_calibration_frames=minimum_frames,
                min_test_frames=minimum_frames,
            )
        except ValueError as error:
            splits[recording.sample_id] = None
            split_errors[recording.sample_id] = str(error)

    normalization_stats = {}
    if normalization_mode == "train_only_normalized":
        for recording in recordings:
            split = splits[recording.sample_id]
            if split is None:
                continue
            train_calcium, calibration_calcium, stats = train_only_channel_zscore(
                split.train_calcium, split.calibration_calcium)
            test_calcium = apply_train_only_channel_zscore(
                split.test_calcium, stats)
            stats["channel_names"] = list(recording.channel_names)
            normalization_stats[recording.sample_id] = stats
            splits[recording.sample_id] = replace(
                split,
                train_calcium=train_calcium,
                calibration_calcium=calibration_calcium,
                test_calcium=test_calcium,
            )
    reference_spec = None
    if args.basis_mode in ("reference", "both"):
        basis_path = (
            args.basis.resolve()
            if args.basis
            else (ROOT / profile["basis_mat"]).resolve()
        )
        coefficients, basis_names = _load_fixed_basis(basis_path)
        if coefficients.shape[2] != int(profile["channels"]):
            raise ValueError("reference basis channel count differs from the Toyoshima profile")
        reference_spec = {
            "coefficients": coefficients,
            "names": basis_names,
            "metadata": {
                "mode": "all_cohort_frozen_reference",
                "path": str(basis_path),
                "sha256": pilot._sha256_file(basis_path),
                "basis_source_samples": int(profile.get("source_samples", 0)),
                "basis_source_frames": int(profile.get("source_frames", 0)),
                "independent_basis_generalization": False,
            },
        }
    if args.basis_mode == "train-only" and args.basis:
        raise ValueError("--basis is only used with the reference basis mode")

    target_basis_specs = None
    shared_channels_by_target = None
    if args.basis_mode == "both":
        if reference_spec is None:
            raise RuntimeError("reference basis was not created")
        reference_names = list(reference_spec["names"])
        target_basis_specs = {}
        shared_channels_by_target = {}
        for target_subject in subjects:
            train_spec = pilot._fit_train_only_basis(
                data_root,
                rows,
                profile,
                excluded_subjects={target_subject},
                train_fraction=args.train_fraction,
                calibration_fraction=args.calibration_fraction,
                minimum_frames=minimum_frames,
                seed=args.seed,
                normalization_mode=getattr(
                    args, "normalization_mode", "frozen_preprocessed"),
            )
            target_basis_specs[target_subject] = train_spec
            train_names = set(train_spec["names"])
            shared_by_source = {}
            for source_subject in subjects:
                pair_recordings = {
                    recording.sample_id: recording
                    for recording in (
                        recordings_by_subject[source_subject]
                        + recordings_by_subject[target_subject]
                    )
                }
                common = set(reference_names) & train_names
                for recording in pair_recordings.values():
                    common.intersection_update(recording.channel_names)
                shared_by_source[source_subject] = tuple(
                    name for name in reference_names if name in common
                )
            shared_channels_by_target[target_subject] = shared_by_source

    basis_runs = {}
    if args.basis_mode in ("reference", "both"):
        basis_runs["all_cohort_reference"] = _run_basis_matrix(
            args,
            profile,
            profile_path,
            rows,
            recordings_by_subject,
            splits,
            subjects,
            reference_spec=reference_spec,
            train_only=False,
            shared_channels_by_target=shared_channels_by_target,
        )
    if args.basis_mode in ("train-only", "both"):
        basis_runs["target_held_out_train_only"] = _run_basis_matrix(
            args,
            profile,
            profile_path,
            rows,
            recordings_by_subject,
            splits,
            subjects,
            reference_spec=None,
            train_only=True,
            target_basis_specs=target_basis_specs,
            shared_channels_by_target=shared_channels_by_target,
        )
    recording_metadata = {}
    for recording in recordings:
        split = splits[recording.sample_id]
        if split is None:
            recording_metadata[recording.sample_id] = {
                "sample_id": recording.sample_id,
                "subject": recording.subject,
                "split_status": "unavailable",
                "split_error": split_errors[recording.sample_id],
                "dt_s": float(recording.dt_s),
                "embedding_duration_s": float(embed_width * recording.dt_s),
                "frames": int(recording.calcium.shape[1]),
                "normalization_mode": normalization_mode,
                "normalization_stats": normalization_stats.get(recording.sample_id),
            }
        else:
            recording_metadata[recording.sample_id] = pilot._split_metadata(
                recording,
                split,
                data_root,
                embed_width,
                normalization_mode=normalization_mode,
                normalization_stats=normalization_stats.get(recording.sample_id),
            )

    return {
        "schema": "toyoshima_grouped_subject_transfer_matrix_v5",
        "status": "descriptive_observational_audit",
        "analysis_subjects": subjects,
        "normalization_mode": normalization_mode,
        "calibration_fraction_of_pretest_prefix": float(args.calibration_fraction),
        "model_capacity": {
            "random_fourier_features": int(args.n_features),
            "ridge": float(args.ridge),
            "variance_floor_scale": float(args.variance_floor_scale),
            "seed": int(args.seed),
            "covariance_mode": args.covariance_mode,
            "prediction_mode": "teacher-forced one-step conditional NLL on held-out target increments",
            "state_only_inputs": [
                "current projected state",
                "known continuous stimulus path",
                "physical transition lag",
            ],
            "history_model_addition": (
                f"{args.history_count} lagged projected states at native physical-lag multiples"
            ),
            "conditional_covariance": (
                "state-dependent marginal scales times fixed shrunken full residual correlation"
                if args.covariance_mode == "conditional_variance"
                else "shared training-residual covariance shrunk toward its diagonal plus trace-scaled jitter"
            ),
            "covariance_scale_fit_only_on_independent_calibration_prefix": True,
        },
        "behavior_prediction": {
            "status": "unavailable",
            "reason": (
                "Toyoshima manifest and loaded arrays contain calcium and stimulus/trial "
                "controls, not measured behavior outcomes."
            ),
        },
        "subjects": {
            subject: {
                "sample_ids": [r.sample_id for r in recordings_by_subject[subject]],
                "recording_count": len(recordings_by_subject[subject]),
            }
            for subject in subjects
        },
        "recordings": recording_metadata,
        "comparison_contract": {
            "recordings_grouped_by_manifest_subject": True,
            "within_vs_cross_use_same_target_subject_test_transitions_and_controls": True,
            "delta_transfer_is_interpreted_within_each_pairwise_projection": True,
            "pairwise_projection_channel_sets_may_differ_within_target_column": True,
            "delta_transfer_is_cross_operator_minus_within_operator": True,
            "delta_closure_is_state_only_minus_state_plus_history_nll": True,
            "information_retention_is_separate_from_predictive_nll": True,
            "raw_time_splits_and_recorded_control_paths_identical_across_basis_runs": True,
            "target_held_out_basis_excludes_every_recording_of_target_subject": True,
            "train_only_basis_fit_uses_non_target_train_prefixes_and_clean_channels": True,
            "pairwise_projection_provenance_spectrum_and_coverage_retained": True,
            "shared_projection_channel_names_fixed_across_basis_modes": (
                args.basis_mode == "both"
            ),
            "basis_coordinates_may_differ_between_target_columns": True,
            "uncertainty_bootstraps_trials_not_subjects": True,
            "fit_calibration_test_raw_frame_segments_disjoint": True,
            "covariance_scale_fit_only_on_calibration_segment": True,
        },
        "basis_runs": basis_runs,
        "warnings": [
            "The all-cohort reference basis includes evaluated subjects and is descriptive only.",
            "Train-only folds exclude all recordings for the target subject; source subjects may contribute training-prefix data to that target fold's basis.",
            "Train-only bases use TDE-RICA RICA decomposition on selected non-target training recordings; sample-factor expansion and all-cell expansion are omitted.",
            "Pairwise shared-channel projections can be ill-conditioned or rank-deficient; such entries remain explicitly unscored.",
            "Pairwise channel subsets can differ across source rows even within one target column; each delta_transfer is a within-cell cross-minus-within contrast. Do not compare raw NLLs across cells with different projections.",
            "frozen_preprocessed uses the supplied calcium arrays unchanged; upstream transformations are unverified. train_only_normalized only applies channelwise training-prefix z-scores and cannot reverse unknown upstream processing.",
            "The independent trial-aligned calibration prefix fits a single covariance scale; chronological fit/calibration blocks are not assumed iid.",
            "Energy scores are multivariate state-unit proper scores estimated with paired seeded Monte Carlo draws and no covariance inverse/determinant.",
            "These are observational finite-lag conditional-NLL comparisons, not causal or formal Markov tests.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=ROOT.parent / "data_ladder" / "c_elegans_unified")
    parser.add_argument("--profile", type=Path,
                        default=ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json")
    parser.add_argument("--basis", type=Path,
                        help="frozen reference basis override; only used for reference/both modes")
    parser.add_argument("--basis-mode", choices=("reference", "train-only", "both"),
                        default="both")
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
    parser.add_argument("--variance-floor-scale", type=float, default=1.0)
    parser.add_argument(
        "--normalization-mode",
        choices=("frozen_preprocessed", "train_only_normalized"),
        default="frozen_preprocessed",
    )
    parser.add_argument("--coverage-counts", type=int, nargs="+", default=[9, 32, 64, 96])
    parser.add_argument("--bootstrap-draws", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-subjects", type=int,
                        help="optional subject subset; train-only folds still use all non-target training data")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "toyoshima_subject_transfer_matrix.json")
    args = parser.parse_args()
    if not args.lags_s or any(not np.isfinite(value) or value <= 0 for value in args.lags_s):
        parser.error("--lags-s values must be finite and positive")
    if not np.isfinite(args.lag_tolerance_fraction) or args.lag_tolerance_fraction < 0:
        parser.error("--lag-tolerance-fraction must be finite and nonnegative")
    if not 0.0 < args.train_fraction < 1.0:
        parser.error("--train-fraction must be between zero and one")
    if not 0.0 < args.calibration_fraction < 1.0:
        parser.error("--calibration-fraction must be between zero and one")
    if args.max_subjects is not None and args.max_subjects < 2:
        parser.error("--max-subjects must be at least two")
    if args.history_count < 1 or args.control_knots < 2 or args.n_features < 4:
        parser.error("history/control sizes and feature count are invalid")
    if not np.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive")
    if args.bootstrap_draws < 0:
        parser.error("--bootstrap-draws must be nonnegative")
    if not np.isfinite(args.variance_floor_scale) or args.variance_floor_scale <= 0:
        parser.error("--variance-floor-scale must be finite and positive")
    if any(value < 1 for value in args.coverage_counts):
        parser.error("--coverage-counts must all be positive")
    if args.normalization_mode == "train_only_normalized" and args.basis_mode != "train-only":
        parser.error("train_only_normalized requires --basis-mode train-only")
    if args.basis_mode == "train-only" and args.basis:
        parser.error("--basis is only used with the reference basis mode")

    result = _run_subject_matrix(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Toyoshima grouped subject matrix: {args.output}")
    print(f"subjects={len(result['analysis_subjects'])}, basis_runs={list(result['basis_runs'])}")
    for basis_mode, run in result["basis_runs"].items():
        scored = sum(
            lag.get("status") == "scored"
            for fold in run["target_folds"].values()
            for cell in fold["source_to_target_cells"].values()
            for lag in cell.get("lags", {}).values()
        )
        print(f"  {basis_mode}: scored subject-pair-lag cells={scored}")


if __name__ == "__main__":
    main()

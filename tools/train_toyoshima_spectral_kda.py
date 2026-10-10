#!/usr/bin/env python3
"""Prepare the frozen Toyoshima cohort or fit direct 14D spectral KDA models."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    verify_protocol,
    write_json,
)
from brain_moe_pinn.diagnostics.finite_sample_gaussian import (
    fit_gaussian_var1,
    projected_var1_covariances,
    simulate_gaussian_var1,
)
from brain_moe_pinn.diagnostics.covariance_drift import (
    right_edge_trial_intervals,
    empirical_lag_covariances,
)
from brain_moe_pinn.diagnostics.toyoshima_transfer import (
    InsufficientSplitError,
    nearest_native_lag,
    project_delay_windows,
    shared_basis_projection,
    split_raw_time,
    transition_frame_envelope,
)
from brain_moe_pinn.tools import audit_toyoshima_transfer as audit

DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_unified"
DEFAULT_PROFILE = ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"
DEFAULT_AUDIT = ROOT / "results" / "blocker_b" / "g3" / "alternate_pair_gate_audit.json"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "g3"
DEFAULT_SEEDS = (42, 542, 1042)
DEFAULT_HORIZONS = (2.0, 5.0, 10.0)
DEFAULT_MODELS = tuple(MODEL_NAMES)
SHARED_GENERATOR_MODELS = (
    "M1_ou_kda", "M2_nonlinear_kda", "OU_nondiagonal_A")
L1_GAUSSIAN_REPLICATES = 12
L1_BASE_SEED = 20260517
C5_FREE_RUN_STEPS = 10


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    digest.update(value.view(np.uint8))
    return digest.hexdigest()


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _write_npz(path: Path, arrays: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = {str(key): np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype == object for value in normalized.values()):
        raise TypeError("frozen NPZ arrays must not contain Python objects")
    np.savez_compressed(path, **normalized)
    return sha256_file(path)


def _gate_alternate_audit(report: Mapping[str, Any], expected_samples: tuple[str, str]
                          ) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    config = report.get("run_configuration", {})
    if (config.get("source_sample_id"), config.get("target_sample_id")) != expected_samples:
        raise ValueError("G3.0 audit is not the reviewed sample 14/15 cohort")
    pair = report.get("comparison_contract", {})
    if pair.get("scored_lag_count") != 6 or not pair.get("all_scored_lags_pass_raw_frame_envelopes"):
        raise ValueError("G3.0 pair-level lag or raw-frame gate did not pass")
    basis_run = report.get("basis_runs", {}).get("train_only_non_target")
    if not isinstance(basis_run, dict) or basis_run.get("status") != "descriptive_observational_audit":
        raise ValueError("G3.0 train-only basis audit is absent or not scored")
    basis = basis_run.get("basis", {})
    projection = basis_run.get("projection", {})
    members = basis_run.get("pair_members", {})
    sample_subject = {
        str(value.get("sample_id")): str(value.get("subject"))
        for value in members.values()
    }
    if set(sample_subject) != set(expected_samples) or len(set(sample_subject.values())) != 2:
        raise ValueError("G3.0 gate requires exactly two distinct animals")
    excluded = set(basis.get("excluded_subjects", ()))
    if not set(sample_subject.values()).issubset(excluded):
        raise ValueError("train-only basis did not exclude both target animals")
    rank = int(projection.get("rank", 0))
    shared_names = tuple(map(str, projection.get("shared_channel_names", ())))
    condition = projection.get("condition_number")
    if rank != DIMENSION or len(shared_names) < 9 or not condition or not np.isfinite(condition):
        raise ValueError("G3.0 common-neuron support or full-rank 14D projection failed")
    if not basis_run.get("analysis_contract", {}).get(
            "fit_calibration_test_raw_frame_segments_disjoint"):
        raise ValueError("G3.0 raw train/calibration/test blocks are not disjoint")
    if not basis_run.get("analysis_contract", {}).get(
            "fit_calibration_test_raw_frame_segments_cover_recording"):
        raise ValueError("G3.0 raw split does not cover the recordings")
    lags = basis_run.get("lags", {})
    for horizon in DEFAULT_HORIZONS:
        entry = lags.get(str(horizon))
        if not entry or entry.get("status") != "scored":
            raise ValueError(f"G3.0 native lag gate failed at {horizon:g} seconds")
        if max(float(entry[part]["requested_tau_error_fraction"])
               for part in ("source", "target")) > 0.03:
            raise ValueError(f"G3.0 per-recording lag error exceeds 3% at {horizon:g} seconds")
    return basis, projection, sample_subject


def _minimum_basis_split_frames(profile: Mapping[str, Any], config: Mapping[str, Any],
                                recordings: list[Any]) -> int:
    maximum_features = max(int(config.get("n_features", 16)), 16)
    maximum_lag_frames = max(
        nearest_native_lag(recording.dt_s, tau)[0]
        for recording in recordings for tau in DEFAULT_HORIZONS
    )
    return int(profile["embed_width"] + maximum_features + 4 * maximum_lag_frames)


def _segment_arrays(recording: Any, split: Any, projection: np.ndarray,
                    shared_names: tuple[str, ...], embed_width: int,
                    normalization_mode: str = "frozen_preprocessed") -> dict[str, dict[str, Any]]:
    if normalization_mode != "frozen_preprocessed":
        raise ValueError("G3 cohort uses the audited frozen_preprocessed input coordinates")
    ranges = {
        "train": (0, int(split.calibration_boundary_frame),
                  split.train_calcium, split.train_stimulus, split.train_trials),
        "calibration": (int(split.calibration_boundary_frame), int(split.boundary_frame),
                        split.calibration_calcium, split.calibration_stimulus,
                        split.calibration_trials),
        "test": (int(split.boundary_frame), int(split.total_frames),
                 split.test_calcium, split.test_stimulus, split.test_trials),
    }
    segments = {}
    for name, (start, end, calcium, stimulus, trials) in ranges.items():
        # Each raw split is embedded independently; no delay window spans a boundary.
        z = project_delay_windows(
            calcium, recording.channel_names, shared_names, projection,
            embed_width=embed_width)
        segments[name] = {
            "z": np.asarray(z, dtype=np.float64),
            "stimulus": np.asarray(stimulus, dtype=np.float64),
            "trial_intervals": np.asarray(trials, dtype=np.int64).reshape(-1, 2),
            "dt_s": np.asarray(recording.dt_s, dtype=np.float64),
            "embed_width_frames": np.asarray(embed_width, dtype=np.int64),
            "raw_start_frame": np.asarray(start, dtype=np.int64),
            "raw_end_frame": np.asarray(end, dtype=np.int64),
        }
        if len(segments[name]["stimulus"]) != len(segments[name]["z"]) + embed_width - 1:
            raise ValueError("split-local TDE projection does not match its raw control segment")
    return segments


def _occurrence_intervals(segment: Mapping[str, Any]) -> list[tuple[int, int]]:
    return right_edge_trial_intervals(
        np.asarray(segment["trial_intervals"], dtype=np.int64).reshape(-1, 2),
        int(np.asarray(segment["embed_width_frames"]).item()),
        len(np.asarray(segment["z"])),
    )


def _pair_count(intervals: list[tuple[int, int]], lag: int) -> int:
    return int(sum(max(hi - lo - int(lag), 0) for lo, hi in intervals))


def _segment_lag_covariances(
    segment: Mapping[str, Any], lags: list[int],
) -> dict[int, dict[str, Any]]:
    intervals = _occurrence_intervals(segment)
    available = [lag for lag in lags if _pair_count(intervals, lag) > 0]
    measured = empirical_lag_covariances(segment["z"], intervals, available) if available else {}
    return {
        int(lag): {
            "status": "scored" if lag in measured else "no_within_trial_pairs",
            "pair_count": _pair_count(intervals, lag),
            **({"covariance": measured[lag]} if lag in measured else {}),
        }
        for lag in lags
    }


def prepare_only(data_root: Path, profile_path: Path, gate_audit_path: Path,
                 output_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
    data_root = Path(data_root).resolve()
    profile_path = Path(profile_path).resolve()
    gate_audit_path = Path(gate_audit_path).resolve()
    output_dir = Path(output_dir).resolve()
    for path in (data_root / "manifest.csv", profile_path, gate_audit_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    expected_samples = ("toyoshima_salt__14", "toyoshima_salt__15")
    prepared_artifacts = [
        output_dir / name for name in
        ("protocol.json", "data_provenance.json", "basis_provenance.json")
    ]
    prepared_artifacts.append(output_dir / "basis_tderica_train_only.npz")
    prepared_artifacts.extend(
        output_dir / "data" / split / f"{sample_id}.npz"
        for split in ("train", "calibration", "test")
        for sample_id in expected_samples
    )
    if not overwrite and any(
            path.exists() or path.is_symlink() for path in prepared_artifacts):
        raise FileExistsError("prepared G3 artifacts already exist; pass --overwrite to replace them")

    audit_report = json.loads(gate_audit_path.read_text(encoding="utf-8"))
    config = audit_report.get("run_configuration", {})
    audited_basis, audited_projection, sample_subject = _gate_alternate_audit(
        audit_report, expected_samples)
    if tuple(map(float, config.get("lags_s", ()))) != DEFAULT_HORIZONS:
        raise ValueError("G3.0 audit horizons differ from the frozen 2/5/10-second protocol")
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if int(profile.get("components", 0)) != DIMENSION or int(profile.get("embed_width", 0)) != 300:
        raise ValueError("frozen Toyoshima profile must define 14 components and 300-frame TDE")
    rows = audit._manifest_rows(data_root)
    if any(sample_id not in rows for sample_id in expected_samples):
        raise ValueError("sample 14/15 is missing from the Toyoshima manifest")
    recordings = [audit._load_recording(data_root, rows[sample_id])
                  for sample_id in expected_samples]
    if {recording.subject for recording in recordings} != set(sample_subject.values()):
        raise ValueError("manifest subject IDs differ from the reviewed G3.0 pair")
    if len({recording.subject for recording in recordings}) != 2:
        raise ValueError("the first G3 cohort must contain two animals")

    minimum_frames = _minimum_basis_split_frames(profile, config, recordings)
    target_subjects = {recording.subject for recording in recordings}
    basis_spec = audit._fit_train_only_basis(
        data_root, rows, profile, excluded_subjects=target_subjects,
        train_fraction=float(config["train_fraction"]),
        calibration_fraction=float(config["calibration_fraction"]),
        minimum_frames=minimum_frames,
        seed=int(config.get("seed", 42)),
        normalization_mode="frozen_preprocessed",
    )
    coefficients = np.asarray(basis_spec["coefficients"], dtype=np.float64)
    basis_names = tuple(map(str, basis_spec["names"]))
    basis_metadata = dict(basis_spec["metadata"])
    if basis_metadata.get("sha256") != audited_basis.get("sha256"):
        raise ValueError("recomputed train-only basis differs from the reviewed G3.0 basis hash")
    if basis_metadata.get("sha256") != audit._basis_digest(coefficients, basis_names):
        raise ValueError("train-only basis coefficient digest failed")
    if not target_subjects.issubset(set(basis_metadata.get("excluded_subjects", ()))):
        raise ValueError("target animals entered the TDE-RICA basis fit")
    channel_sets = tuple(recording.channel_names for recording in recordings)
    shared_names, projection, rank, condition, projection_diagnostics = shared_basis_projection(
        coefficients, basis_names, channel_sets,
        shared_channel_names=tuple(map(str, audited_projection["shared_channel_names"])),
    )
    if (rank != DIMENSION or shared_names != tuple(audited_projection["shared_channel_names"])
            or not np.isfinite(condition)):
        raise ValueError("reconstructed shared projection differs from the audited rank-14 map")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    basis_path = output_dir / "basis_tderica_train_only.npz"
    basis_hash_file = _write_npz(basis_path, {
        "coefficients": coefficients,
        "basis_names": np.asarray(basis_names, dtype="U"),
        "shared_channel_names": np.asarray(shared_names, dtype="U"),
        "projection": projection,
    })
    basis_digest = audit._basis_digest(coefficients, basis_names)
    basis_provenance = {
        "schema": "toyoshima_train_only_tderica_basis_provenance_v1",
        "mode": "non_target_training_prefix_clean_cell_tderica",
        "basis_file": _relative(basis_path, output_dir),
        "basis_file_sha256": basis_hash_file,
        "coefficient_tensor_sha256": basis_digest,
        "audit_basis_sha256": audited_basis["sha256"],
        "dimension": int(coefficients.shape[0]),
        "embed_width_frames": int(coefficients.shape[1]),
        "basis_channel_count": int(coefficients.shape[2]),
        "basis_channel_names": list(basis_names),
        "shared_projection_channel_names": list(shared_names),
        "projection_rank": int(rank),
        "projection_condition_number": float(condition),
        "projection_diagnostics": projection_diagnostics,
        "excluded_subjects": sorted(target_subjects),
        "fit_training_sample_ids": basis_metadata["training_sample_ids"],
        "selected_clean_sample_ids": basis_metadata["selected_clean_sample_ids"],
        "fit_configuration": basis_metadata["fit"],
        "training_prefix_frames_by_sample": basis_metadata["training_prefix_frames_by_sample"],
        "training_source_provenance": basis_metadata["training_source_provenance"],
        "tderica_revision": basis_metadata["tderica_revision"],
        "tderica_source_files_sha256": basis_metadata["tderica_source_files_sha256"],
        "normalization_mode": "frozen_preprocessed",
        "basis_fitted_on_target_animals": False,
        "evaluation_basis_refit": False,
    }
    write_json(output_dir / "basis_provenance.json", basis_provenance)

    data_hashes: dict[str, dict[str, str]] = {split_name: {} for split_name in
                                              ("train", "calibration", "test")}
    subject_provenance = {}
    strict_lags = {}
    gaussian_nulls = {}
    for recording in recordings:
        try:
            split = split_raw_time(
                recording.calcium, recording.stimulus, recording.trial_intervals,
                train_fraction=float(config["train_fraction"]),
                calibration_fraction=float(config["calibration_fraction"]),
                min_train_frames=minimum_frames,
                min_calibration_frames=minimum_frames,
                min_test_frames=minimum_frames,
            )
        except InsufficientSplitError as error:
            raise ValueError(f"{recording.sample_id} cannot meet the frozen split gate: {error}") from error
        segments = _segment_arrays(recording, split, projection, shared_names,
                                   int(profile["embed_width"]))
        subject_id = recording.sample_id
        frames_by_split = {
            "train": [0, split.calibration_boundary_frame],
            "calibration": [split.calibration_boundary_frame, split.boundary_frame],
            "test": [split.boundary_frame, split.total_frames],
        }
        shared_channel_indices = [
            recording.channel_names.index(name) for name in shared_names]
        gaussian_spec = fit_gaussian_var1(
            split.train_calcium[shared_channel_indices], split.train_stimulus,
            trial_intervals=split.train_trials)
        analytic_covariances = {}
        training_covariances = {}
        embed_width = int(profile["embed_width"])
        for requested_horizon in DEFAULT_HORIZONS:
            lag_frames, actual_horizon = nearest_native_lag(
                recording.dt_s, requested_horizon)
            horizon_lags = {
                step: step * lag_frames for step in range(C5_FREE_RUN_STEPS + 1)}
            analytic_by_lag = projected_var1_covariances(
                gaussian_spec, projection, embed_width,
                tuple(sorted(set(horizon_lags.values()))))
            empirical_by_lag = _segment_lag_covariances(
                segments["train"], sorted(set(horizon_lags.values())))
            analytic_covariances[str(requested_horizon)] = {
                str(step): {
                    "lag_frames": int(lag),
                    "lag_s": float(lag * recording.dt_s),
                    "covariance": analytic_by_lag[lag],
                }
                for step, lag in horizon_lags.items()
            }
            training_covariances[str(requested_horizon)] = {
                str(step): {
                    "lag_frames": int(lag),
                    "lag_s": float(lag * recording.dt_s),
                    **empirical_by_lag[lag],
                }
                for step, lag in horizon_lags.items()
            }
        gaussian_nulls[subject_id] = {
            "fit_source_split": "train",
            "raw_channel_names": list(shared_names),
            "replicate_count": L1_GAUSSIAN_REPLICATES,
            "seed_base": L1_BASE_SEED,
            "spec": gaussian_spec,
            "analytic_projected_covariances": analytic_covariances,
            "scope": (
                "first-order channel-Gaussian VAR(1) control fitted on training calcium; "
                "not a biological null or a projected Markov-closure claim"),
        }
        c5_train_lag_covariances = training_covariances
        trial_condition_status = "not_identifiable_from_interval_only_annotations"
        envelopes = {}
        transitions_per_split = {}
        lag_records = {}
        for split_name, segment in segments.items():
            data_path = output_dir / "data" / split_name / f"{subject_id}.npz"
            data_hashes[split_name][subject_id] = _write_npz(data_path, segment)
            envelope_records = {}
            transition_counts = {}
            raw_start, raw_end = frames_by_split[split_name]
            for requested_horizon in DEFAULT_HORIZONS:
                lag_frames, actual_horizon = nearest_native_lag(
                    recording.dt_s, requested_horizon)
                error = abs(actual_horizon - requested_horizon) / requested_horizon
                if error > 0.03:
                    raise ValueError(
                        f"{subject_id} native lag at {requested_horizon:g}s exceeds 3%")
                batch = batch_from_segment(
                    segment, lag_frames=lag_frames,
                    history_count=int(config.get("history_count", 3)),
                    control_knots=int(config.get("control_knots", 5)),
                )
                envelope = transition_frame_envelope(batch, raw_start, raw_end)
                if (batch.size < 2 or envelope.get("status") != "contained"
                        or not envelope.get("no_future_calcium_leakage")
                        or not envelope.get("control_path_within_segment")):
                    raise ValueError(
                        f"{subject_id} {split_name} split fails raw-frame leakage gate at "
                        f"{requested_horizon:g}s")
                envelope_records[str(requested_horizon)] = envelope
                transition_counts[str(requested_horizon)] = int(batch.size)
                if split_name == "train":
                    lag_records[str(requested_horizon)] = {
                        "requested_horizon_s": float(requested_horizon),
                        "native_lag_frames": int(lag_frames),
                        "actual_horizon_s": float(actual_horizon),
                        "relative_error": float(error),
                    }
            envelopes[split_name] = envelope_records
            transitions_per_split[split_name] = transition_counts
        # Raw blocks are disjoint and cover all frames; embeddings were made only afterward.
        intervals = [frames_by_split[name] for name in ("train", "calibration", "test")]
        if (intervals[0][0] != 0 or intervals[-1][1] != recording.calcium.shape[1]
                or any(left[1] != right[0] for left, right in zip(intervals, intervals[1:]))):
            raise ValueError(f"{subject_id} raw-time split does not partition the recording")
        source_files = audit._source_file_provenance(recording.row, data_root)
        subject_provenance[subject_id] = {
            "subject_id": recording.subject,
            "sample_id": subject_id,
            "dt_s": float(recording.dt_s),
            "rate_hz": float(1.0 / recording.dt_s),
            "raw_frame_count": int(recording.calcium.shape[1]),
            "retained_fully_finite_channel_count": int(recording.calcium.shape[0]),
            "retained_channel_names": list(recording.channel_names),
            "mask_file_present": bool(recording.row.get("calcium_mask_file", "")),
            "trial_interval_count": int(len(recording.trial_intervals)),
            "trial_id_semantics": "zero-based position in source interval list; not a native trial identifier",
            "split_raw_frame_intervals_half_open": frames_by_split,
            "split_frame_counts": {key: int(value[1] - value[0])
                                    for key, value in frames_by_split.items()},
            "projected_occurrence_counts": {key: int(len(value["z"]))
                                             for key, value in segments.items()},
            "projected_occurrence_sha256": {
                key: _array_sha256(value["z"]) for key, value in segments.items()},
            "transition_counts": transitions_per_split,
            "raw_frame_envelopes": envelopes,
            "c5_train_lag_covariances": c5_train_lag_covariances,
            "trial_condition_status": trial_condition_status,
            "native_lags": lag_records,
            "source_files": source_files,
            "upstream_preprocessing_verified": False,
            "upstream_preprocessing_interpretation_limit": (
                "Manifest arrays are supplied preprocessed; raw acquisition and any ")
                + "pre-split upstream transforms are not independently verified.",
        }
        strict_lags[subject_id] = lag_records

    data_provenance = {
        "schema": "toyoshima_projected_occurrence_data_provenance_v1",
        "cohort_sample_ids": list(expected_samples),
        "cohort_subject_ids": [sample_subject[sample_id] for sample_id in expected_samples],
        "projection_dimension": DIMENSION,
        "embed_width_frames": int(profile["embed_width"]),
        "projection_is_tderica_train_only": True,
        "input_arrays_are_direct_projected_tderica_occurrences": True,
        "raw_calcium_saved_in_training_artifacts": False,
        "split_before_embedding": True,
        "split_frames_disjoint_and_cover_recording": True,
        "c3_gaussian_nulls": gaussian_nulls,
        "history_target_control_context_contained_in_split": True,
        "native_lag_tolerance_fraction": 0.03,
        "subjects": subject_provenance,
        "projected_data_file_sha256": data_hashes,
        "dataset_manifest_sha256": sha256_file(data_root / "manifest.csv"),
        "profile_sha256": sha256_file(profile_path),
        "audit_sha256": sha256_file(gate_audit_path),
        "upstream_preprocessing_verified": False,
        "trial_ids_are_source_interval_positions": True,
    }
    write_json(output_dir / "data_provenance.json", data_provenance)
    data_provenance_sha256 = sha256_file(output_dir / "data_provenance.json")

    audit_relative = _relative(gate_audit_path, ROOT)
    profile_relative = _relative(profile_path, ROOT)
    protocol = {
        "schema": "toyoshima_spectral_kda_protocol_v1",
        "status": "prepared_only_complete",
        "gate_status": "passed",
        "g3_0_independent_review": {
            "status": "passed",
            "evidence_record": ".slim/deepwork/blocker-b-g3.md",
        },
        "cohort": {
            "sample_ids": list(expected_samples),
            "subject_ids": [sample_subject[sample_id] for sample_id in expected_samples],
            "basis_mode": "train_only_non_target",
            "all_cohort_reference_basis_used_for_dynamics": False,
        },
        "claim_lanes": {
            "B-G_generation": {
                "status": "measured_in_G3",
                "includes": [
                    "conditional distribution fits",
                    "scale consistency",
                    "test-block free-run distribution",
                ],
                "does_not_imply": [
                    "B-P projected Markov closure",
                    "B-C causal recoverability",
                ],
            },
            "B-P_projected_closure": {
                "status": "not_estimated_in_G3",
                "limit": (
                    "Good finite-h generation, Gaussian/OU exactness, or free-run "
                    "agreement does not establish Markov closure after projection."),
            },
            "B-C_causal_recoverability": {
                "status": "separate_deferred_gate",
                "online_adaptation_claims_allowed": False,
                "gate": "C1 innovation-channel stability and held-out whiteness",
            },
            "B-D_distribution_shift": {
                "status": "descriptive_covariance_drift",
                "trial_condition_status": (
                    "not_identifiable_from_interval_only_annotations"),
            },
        },
        "diagnostic_gates": {
            "C1_online_adaptation": {
                "status": "deferred_separate_gate",
                "required_before_claim": [
                    "rho(A)",
                    "rho(A-KC)",
                    "causal_gain",
                    "hinfinity_gain",
                    "held_out_innovation_whiteness",
                    "held_out_innovation_calibration",
                ],
                "existing_source": "tools/audit_innovations_realization.py",
                "existing_test_scope": (
                    "tests/test_observation_update_contract.py checks the observation-update "
                    "identity only, not stability or held-out whiteness."),
                "user_reported_counterexample": {
                    "scope": "SSI q=48 counterexample only",
                    "rho_A_minus_KC": 1.0079,
                    "observation_update_identity_residual": 2.2e-16,
                    "not_a_general_result": True,
                },
                "terminology_guard": (
                    "KDA transition delta is not the innovations gain K."),
            },
            "C2_linear_reference": {
                "status": "deferred_separate_gate",
                "horizons": [1, 8, 21, 41],
                "required_comparison": [
                    "analytical post-observation Sigma_h risk",
                    "independent empirical prediction risk",
                    "finite-past oracle gap",
                ],
                "nonlinear_rule": (
                    "Use conditional Monte Carlo for nonlinear KDA; do not apply the "
                    "linear Sigma_h formula."),
            },
            "C4_state_dimension": {
                "status": "defined_but_not_estimated_in_G3",
                "orders": {
                    "r_predictive_star": (
                        "minimal predictive state rank for the specified forecast target"),
                    "n_generative": (
                        "minimal internal state dimension realizing the matched generator"),
                    "n_causal": (
                        "minimal state dimension recoverable from observations under a causal update"),
                },
                "measured_status": {
                    "r_predictive_star": "not_estimated",
                    "n_generative": "not_estimated",
                    "n_causal": "not_estimated",
                },
                "prohibition": (
                    "Do not infer KDA memory size from predictive order or surrogate "
                    "realization degree."),
            },
        },
        "projection": {
            "coordinate_system": "14D TDE-RICA projected occurrences",
            "basis_provenance": "basis_provenance.json",
            "basis_file": _relative(basis_path, output_dir),
            "basis_hash": basis_digest,
            "shared_channel_names": list(shared_names),
            "shared_channel_count": len(shared_names),
            "rank": int(rank),
            "embed_width_frames": int(profile["embed_width"]),
            "occurrence_timestamp": "right edge of the 300-frame delay window",
        },
        "data": {
            "provenance_file": "data_provenance.json",
            "provenance_sha256": data_provenance_sha256,
            "train_files": {sid: f"data/train/{sid}.npz" for sid in expected_samples},
            "calibration_files": {sid: f"data/calibration/{sid}.npz" for sid in expected_samples},
            "test_files": {sid: f"data/test/{sid}.npz" for sid in expected_samples},
            "sha256": data_hashes,
        },
        "sources": {
            "data_root_recorded_as": "manifest-relative source files only",
            "manifest_sha256": data_provenance["dataset_manifest_sha256"],
            "profile_path": profile_relative,
            "profile_sha256": data_provenance["profile_sha256"],
            "g3_0_audit_path": audit_relative,
            "g3_0_audit_sha256": data_provenance["audit_sha256"],
        },
        "split": {
            "train_fraction_of_recording": float(config["train_fraction"]),
            "calibration_fraction_of_pretest_prefix": float(config["calibration_fraction"]),
            "split_boundaries": "trial-aligned raw-frame boundaries; each split embedded independently",
            "history_count": int(config.get("history_count", 3)),
            "control_knots": int(config.get("control_knots", 5)),
        },
        "horizons_s": list(DEFAULT_HORIZONS),
        "native_lags": strict_lags,
        "lag_tolerance_fraction": 0.03,
        "seeds": list(DEFAULT_SEEDS),
        "seed_semantics": (
            "RFF initialization for nonlinear models; deterministic baselines retain the same "
            "seed grid; all seeds independently drive stochastic evaluation."
        ),
        "models": list(DEFAULT_MODELS),
        "benchmarks": {
            "finite_h": {
                "fit_mode": "finite_h",
                "models": list(DEFAULT_MODELS),
                "fit_scope": "one independent fit per animal, seed, and horizon",
                "interpretation": (
                    "Finite-h transition-kernel benchmark; not evidence for one shared SDE generator."),
            },
            "shared_generator": {
                "fit_mode": "shared_generator",
                "models": list(SHARED_GENERATOR_MODELS),
                "training_horizons_s": list(DEFAULT_HORIZONS),
                "fit_scope": "one fit per animal and seed, shared across all horizons",
                "horizon_weighting": "equal total training weight per horizon",
                "integrated_at_each_horizon": True,
                "history_model_exclusion": (
                    "M3 remains a finite-h history/closure diagnostic because its history "
                    "samples change physical-time meaning across horizons."),
                "generator_contracts": {
                    "M1_ou_kda": "b(s,u)=-0.7*s+g_theta(u), constant full D",
                    "M2_nonlinear_kda": (
                        "b(s,u)=-0.7*s+g_theta(s,u), state/control-dependent full D_theta(s,u)"),
                    "OU_nondiagonal_A": (
                        "b(s,u)=c+A*s+B*u, full constant diffusion covariance"),
                },
            },
        },
        "model_definitions": {
            "M0_affine_gaussian": (
                "finite-h affine conditional mean and full Gaussian covariance"),
            "M1_ou_kda": (
                "finite-h OU-KDA transition fit with fixed lambda=0.7 s^-1; "
                "shared-generator definition is specified separately"),
            "M2_nonlinear_kda": (
                "finite-h RFF transition fit with state/control drift and state-dependent "
                "full diffusion; shared-generator definition is specified separately"),
            "M3_history_kda": (
                "finite-h M2 feature map augmented with three lagged projected states; "
                "not used as a shared generator"),
            "OU_nondiagonal_A": (
                "full non-diagonal continuous-time A and full Gaussian diffusion control; "
                "finite-h or shared-generator mode"),
        },
        "random_features": {
            "count": 48,
            "ridge": 5.0,
            "covariance_shrinkage": {
                "M0_affine_gaussian": 0.10,
                "M1_ou_kda": 0.10,
                "M2_nonlinear_kda": 0.15,
                "M3_history_kda": 0.15,
                "OU_nondiagonal_A": 0.10,
            },
        },
        "evaluation": {
            "metrics": [
                "data_fidelity", "scale_consistency", "free_run", "calibration",
                "covariance_drift",
            ],
            "benchmarks_scored": ["finite_h", "shared_generator"],
            "predictive_fidelity_scale_calibration_metrics_use_test_split_only": True,
            "C5_covariance_drift_uses_frozen_train_summary": True,
            "eval_must_not_load_train_calibration_or_raw_sources": True,
            "eval_must_not_refit_basis_or_calibration": True,
            "C3_covariance_controls": {
                "status": "configured_for_fit_and_evaluation",
                "L0": (
                    "analytic lag covariances of the train-fitted Gaussian VAR(1), "
                    "after the frozen delay projection"),
                "L1": {
                    "replicates": L1_GAUSSIAN_REPLICATES,
                    "independent_seed_base": L1_BASE_SEED,
                    "matched": [
                        "raw train/calibration/test segment lengths",
                        "sampling clock and native lag grid",
                        "stimulus paths and interval annotations",
                        "shared channel selection and frozen 300-frame projection",
                        "finite-h/shared-generator fit and calibration procedures",
                    ],
                    "test_outcomes_accessed": False,
                    "test_outcome_loading": (
                        "test stimulus and trial metadata only for synthetic controls; "
                        "observed projected test occurrences are not loaded"),
                    "reported_interval": (
                        "empirical 2.5th-97.5th percentile across independent replicates"),
                },
                "L2": "actual Toyoshima cohort reports; not a synthetic null",
                "scope_limit": (
                    "A first-order Gaussian channel null; projected delay coordinates may "
                    "remain non-Markov."),
            },
            "C5_covariance_drift": {
                "status": "specified_for_test_evaluation",
                "lag_grid": "macro free-run lags 0 through 10 at each requested horizon",
                "within_trial_pairs_only": True,
                "occurrence_interval_semantics": (
                    "assign each projected occurrence by its TDE right-edge timestamp; "
                    "the historical window may include earlier interval frames, while "
                    "covariance-pair endpoints remain within one interval"),
                "decomposition": {
                    "U": "R_gen - R_train",
                    "V": "R_train - R_test",
                    "cross_term": "2 * <U,V>_F",
                    "identity": (
                        "||R_gen-R_test||_F^2 = ||U||_F^2 + ||V||_F^2 + 2<U,V>_F"),
                    "scope": "covariance matrices only; never NLL or Energy Score",
                },
                "trial_condition_status": (
                    "not_identifiable_from_interval_only_annotations"),
                "trial_id_semantics": (
                    "zero-based interval-list position; not a native trial identifier"),
                "training_covariance_source": (
                    "frozen train summary in data_provenance.json"),
            },
            "uncertainty_unit": "animal then whole trial blocks",
            "composite_score": False,
            "scale_levels": [1, 2, 4, 8, 16, 32],
            "scale_noise_coupling": (
                "coarse levels share reference-grid latent innovations and the same control path; "
                "the 32-step reference uses an independent replicate."
            ),
            "scale_reference_grid_steps": 32,
            "scale_initial_contexts": 4,
            "scale_path_count": 32,
            "scale_bootstrap_draws": 100,
            "scale_test_c": DIMENSION,
            "energy_score_draws": 32,
            "interval_coverage_levels": [0.5, 0.8, 0.95],
        },
        "artifact_paths": {
            "models": "models/",
            "per_subject_metrics": "per_subject_metrics.json",
            "scale_audit": "scale_audit.json",
            "c3_covariance_controls": "c3_covariance_controls.json",
            "aggregate_report": "aggregate_report.json",
        },
        "dynamics_fitted_during_prepare_only": False,
        "deep_speed_required_for_g3": False,
    }
    protocol["protocol_sha256"] = canonical_sha256(protocol)
    write_json(output_dir / "protocol.json", protocol)
    return {
        "protocol_sha256": protocol["protocol_sha256"],
        "basis_sha256": basis_digest,
        "data_hashes": data_hashes,
        "gate_status": "passed",
        "dynamics_fitted": False,
    }


def _validate_prepared(output_dir: Path) -> tuple[dict[str, Any], str]:
    output_dir = Path(output_dir)
    protocol = json.loads((output_dir / "protocol.json").read_text(encoding="utf-8"))
    protocol_sha = verify_protocol(protocol)
    if protocol.get("gate_status") != "passed" or protocol.get("status") != "prepared_only_complete":
        raise ValueError("training requires a frozen, passing prepare-only protocol")
    basis = json.loads((output_dir / "basis_provenance.json").read_text(encoding="utf-8"))
    data = json.loads((output_dir / "data_provenance.json").read_text(encoding="utf-8"))
    if sha256_file(output_dir / protocol["data"]["provenance_file"]) != (
            protocol["data"]["provenance_sha256"]):
        raise ValueError("frozen data provenance hash mismatch")
    if (basis.get("basis_fitted_on_target_animals") is not False
            or data.get("split_before_embedding") is not True
            or data.get("history_target_control_context_contained_in_split") is not True):
        raise ValueError("prepared provenance does not satisfy the train gate")
    for split_name in ("train", "calibration"):
        for sample_id, expected in protocol["data"]["sha256"][split_name].items():
            path = output_dir / protocol["data"][f"{split_name}_files"][sample_id]
            if not path.is_file() or sha256_file(path) != expected:
                raise ValueError(f"frozen {split_name} data hash mismatch for {sample_id}")
    for sample_id in protocol["cohort"]["sample_ids"]:
        test_path = output_dir / protocol["data"]["test_files"][sample_id]
        if not test_path.is_file():
            raise FileNotFoundError(f"frozen test split is missing for {sample_id}")
    if sha256_file(output_dir / basis["basis_file"]) != basis["basis_file_sha256"]:
        raise ValueError("frozen train-only basis file hash mismatch")
    return protocol, protocol_sha

def _load_l1_segment_context(path: Path) -> dict[str, np.ndarray]:
    required = {
        "stimulus", "trial_intervals", "dt_s", "embed_width_frames",
        "raw_start_frame", "raw_end_frame",
    }
    with np.load(path, allow_pickle=False) as values:
        missing = required.difference(values.files)
        if missing:
            raise ValueError(f"L1 segment lacks simulation context: {sorted(missing)}")
        return {name: values[name].copy() for name in required}


def _simulate_l1_projected_segment(
    spec: Mapping[str, Any],
    context: Mapping[str, np.ndarray],
    projection: np.ndarray,
    shared_names: tuple[str, ...],
    seed: int,
) -> dict[str, np.ndarray]:
    stimulus = np.asarray(context["stimulus"], dtype=np.float64)
    raw = simulate_gaussian_var1(
        spec, stimulus,
        np.asarray(context["trial_intervals"], dtype=np.int64).reshape(-1, 2),
        seed=seed,
    )
    width = int(np.asarray(context["embed_width_frames"]).item())
    projected = project_delay_windows(
        raw, shared_names, shared_names, projection, embed_width=width)
    expected = len(stimulus) - width + 1
    if len(projected) != expected:
        raise ValueError("L1 simulated projection does not match the frozen occurrence count")
    return {**context, "z": np.asarray(projected, dtype=np.float64)}


def _l1_covariance_error(model: SpectralTransitionModel, batch: Any) -> dict[str, float]:
    prediction = model.predict(batch)
    residual = batch.current + batch.delta - prediction["mean"]
    centered = residual - residual.mean(axis=0, keepdims=True)
    empirical = centered.T @ centered / float(batch.size)
    fitted = np.mean(prediction["covariance"], axis=0)
    error = float(np.linalg.norm(fitted - empirical, ord="fro"))
    reference_norm = float(np.linalg.norm(empirical, ord="fro"))
    return {
        "covariance_error_frobenius": error,
        "relative_covariance_error_frobenius": (
            error / max(reference_norm, np.finfo(float).eps)),
        "calibration_covariance_scale": float(model.calibration_scale),
        "test_transition_count": int(batch.size),
    }


def _run_l1_covariance_controls(
    output_dir: Path,
    protocol: Mapping[str, Any],
    data_provenance: Mapping[str, Any],
    *,
    n_features: int,
    ridge: float,
) -> dict[str, Any]:
    basis_arrays = load_npz_local(
        output_dir / protocol["projection"]["basis_file"])
    projection = np.asarray(basis_arrays["projection"], dtype=np.float64)
    shared_names = tuple(map(str, basis_arrays["shared_channel_names"].tolist()))
    embed_width = int(protocol["projection"]["embed_width_frames"])
    config = protocol["evaluation"]["C3_covariance_controls"]["L1"]
    replicate_count = int(config["replicates"])
    if replicate_count < 2:
        raise ValueError("C3 L1 requires at least two independent Gaussian replicates")
    subjects: dict[str, Any] = {}

    for sample_index, sample_id in enumerate(protocol["cohort"]["sample_ids"]):
        spec = data_provenance["c3_gaussian_nulls"][sample_id]["spec"]
        contexts = {}
        for split_name in ("train", "calibration", "test"):
            path = output_dir / protocol["data"][f"{split_name}_files"][sample_id]
            expected_hash = protocol["data"]["sha256"][split_name][sample_id]
            if not path.is_file() or sha256_file(path) != expected_hash:
                raise ValueError(f"L1 frozen {split_name} controls hash mismatch for {sample_id}")
            context = _load_l1_segment_context(path)
            if (len(context["stimulus"])
                    != int(np.asarray(context["raw_end_frame"]).item())
                    - int(np.asarray(context["raw_start_frame"]).item())
                    or int(np.asarray(context["embed_width_frames"]).item()) != embed_width):
                raise ValueError("L1 simulation context differs from frozen split dimensions")
            contexts[split_name] = context

        replicate_rows: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
            "finite_h": {}, "shared_generator": {},
        }
        for replicate in range(replicate_count):
            replicate_seed = (
                int(config["independent_seed_base"]) + replicate * 100003
                + sample_index * 1009)
            model_seed = int(protocol["seeds"][replicate % len(protocol["seeds"])])
            simulated = {
                split_name: _simulate_l1_projected_segment(
                    spec, contexts[split_name], projection, shared_names,
                    replicate_seed + split_index * 17)
                for split_index, split_name in enumerate(
                    ("train", "calibration", "test"))
            }
            train_batches = {}
            calibration_batches = {}
            test_batches = {}
            for requested_horizon in protocol["horizons_s"]:
                horizon_key = str(requested_horizon)
                lag_frames = int(
                    protocol["native_lags"][sample_id][horizon_key]["native_lag_frames"])
                kwargs = {
                    "lag_frames": lag_frames,
                    "history_count": protocol["split"]["history_count"],
                    "control_knots": protocol["split"]["control_knots"],
                }
                train_batches[horizon_key] = batch_from_segment(
                    simulated["train"], **kwargs)
                calibration_batches[horizon_key] = batch_from_segment(
                    simulated["calibration"], **kwargs)
                test_batches[horizon_key] = batch_from_segment(
                    simulated["test"], **kwargs)

            def record_error(benchmark: str, horizon_key: str, kind: str,
                             model: SpectralTransitionModel) -> None:
                row = {
                    "replicate": int(replicate),
                    "simulation_seed": int(replicate_seed),
                    "model_seed": model_seed,
                    **_l1_covariance_error(model, test_batches[horizon_key]),
                }
                replicate_rows[benchmark].setdefault(horizon_key, {}).setdefault(
                    kind, []).append(row)

            for horizon_key in train_batches:
                for kind in protocol["benchmarks"]["finite_h"]["models"]:
                    model = SpectralTransitionModel(
                        kind=kind, seed=model_seed,
                        n_features=n_features, ridge=ridge)
                    model.fit(train_batches[horizon_key])
                    fit_calibration_scale(model, calibration_batches[horizon_key])
                    record_error("finite_h", horizon_key, kind, model)

            ordered_horizons = [str(value) for value in protocol["horizons_s"]]
            for kind in protocol["benchmarks"]["shared_generator"]["models"]:
                model = SpectralTransitionModel(
                    kind=kind, seed=model_seed, n_features=n_features,
                    ridge=ridge, fit_mode="shared_generator")
                model.fit_shared_generator(
                    [train_batches[key] for key in ordered_horizons])
                model.calibrate_batches(
                    [calibration_batches[key] for key in ordered_horizons])
                for horizon_key in ordered_horizons:
                    record_error("shared_generator", horizon_key, kind, model)

        summarized: dict[str, Any] = {}
        for benchmark, by_horizon in replicate_rows.items():
            summarized[benchmark] = {}
            for horizon_key, by_model in by_horizon.items():
                summarized[benchmark][horizon_key] = {}
                for kind, rows in by_model.items():
                    absolute = np.asarray(
                        [row["covariance_error_frobenius"] for row in rows],
                        dtype=np.float64)
                    relative = np.asarray(
                        [row["relative_covariance_error_frobenius"] for row in rows],
                        dtype=np.float64)
                    summarized[benchmark][horizon_key][kind] = {
                        "replicate_count": len(rows),
                        "covariance_error_frobenius_mean": float(absolute.mean()),
                        "covariance_error_frobenius_percentile_interval_95": (
                            np.quantile(absolute, [0.025, 0.975]).tolist()),
                        "relative_covariance_error_frobenius_mean": float(relative.mean()),
                        "relative_covariance_error_frobenius_percentile_interval_95": (
                            np.quantile(relative, [0.025, 0.975]).tolist()),
                        "replicates": rows,
                    }
        subjects[sample_id] = {
            "subject_id": protocol["cohort"]["subject_ids"][sample_index],
            "matched": {
                "raw_frame_counts_by_split": {
                    split: int(len(context["stimulus"]))
                    for split, context in contexts.items()
                },
                "projected_occurrence_counts_by_split": {
                    split: int(len(context["stimulus"]) - embed_width + 1)
                    for split, context in contexts.items()
                },
                "sampling_interval_s": float(
                    np.asarray(contexts["train"]["dt_s"]).item()),
                "trial_intervals_by_split": {
                    split: np.asarray(context["trial_intervals"], dtype=np.int64).tolist()
                    for split, context in contexts.items()
                },
                "common_channel_names": list(shared_names),
                "common_channel_count": len(shared_names),
                "frozen_projection_sha256": sha256_file(
                    output_dir / protocol["projection"]["basis_file"]),
                "mask_semantics": (
                    "simulated only on the frozen common fully-observed channels; "
                    "no split-specific missingness is reintroduced"),
                "observed_test_occurrences_loaded": False,
            },
            "model_results": summarized,
        }
    return {
        "schema": "toyoshima_g3_c3_covariance_controls_v1",
        "protocol_sha256": protocol["protocol_sha256"],
        "L0": {
            "status": "analytic_projected_covariances_in_data_provenance",
            "source": "data_provenance.json:c3_gaussian_nulls",
        },
        "L1": {
            "status": "scored",
            "independent_replicate_count": replicate_count,
            "seed_base": int(config["independent_seed_base"]),
            "covariance_error_definition": (
                "Frobenius difference between mean calibrated predicted innovation "
                "covariance and centered empirical held-out Gaussian innovation covariance"),
            "percentile_interval": "2.5th-97.5th across independent replicates",
            "test_outcome_arrays_loaded": False,
            "subjects": subjects,
        },
        "L2": {
            "status": "actual_cohort_test_reports",
            "source": "per_subject_metrics.json",
            "synthetic_null_is_not_substituted_for_biology": True,
        },
        "scope_limit": (
            "First-order Gaussian channel null after frozen linear projection; "
            "not a biological model or a projected Markov-closure claim."),
    }



def fit_models(output_dir: Path, *, overwrite: bool = False,
               n_features: int = 48, ridge: float = 5.0) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    protocol, protocol_sha = _validate_prepared(output_dir)
    if n_features < 4 or ridge <= 0:
        raise ValueError("n_features must be >=4 and ridge must be positive")
    frozen = protocol["random_features"]
    if n_features != int(frozen["count"]) or not np.isclose(ridge, float(frozen["ridge"])):
        raise ValueError("fit hyperparameters differ from the frozen protocol")

    entries = []
    model_root = output_dir / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    manifest_path = model_root / "manifest.json"
    c3_path = output_dir / protocol["artifact_paths"]["c3_covariance_controls"]
    if not overwrite:
        model_outputs = [manifest_path, c3_path]
        for sample_id in protocol["cohort"]["sample_ids"]:
            for seed in protocol["seeds"]:
                for horizon in protocol["horizons_s"]:
                    directory = (
                        model_root / sample_id / str(seed) / f"{float(horizon):g}s")
                    model_outputs.extend(
                        directory / f"{kind}.{suffix}"
                        for kind in protocol["benchmarks"]["finite_h"]["models"]
                        for suffix in ("npz", "json"))
                directory = (
                    model_root / "shared_generator" / sample_id / str(seed) / "all")
                model_outputs.extend(
                    directory / f"{kind}.{suffix}"
                    for kind in protocol["benchmarks"]["shared_generator"]["models"]
                    for suffix in ("npz", "json"))
        if any(path.exists() or path.is_symlink() for path in model_outputs):
            raise FileExistsError(
                "G3 model or C3 artifacts already exist; pass --overwrite")

    def save_model(
        model: SpectralTransitionModel,
        *,
        sample_id: str,
        subject_id: str,
        seed: int,
        benchmark: str,
        requested_horizon: float | None,
        native: Mapping[str, Any] | None,
        train_batches: Mapping[str, Any],
        calibration: Mapping[str, Any],
    ) -> None:
        fit_mode = benchmark
        if benchmark == "finite_h":
            model_directory = (
                model_root / sample_id / str(seed) / f"{requested_horizon:g}s")
            horizon_key = str(requested_horizon)
            metadata_horizons = [float(requested_horizon)]
            training_hashes = {
                horizon_key: protocol["data"]["sha256"]["train"][sample_id]}
            calibration_hashes = {
                horizon_key: protocol["data"]["sha256"]["calibration"][sample_id]}
            training_count = int(train_batches[horizon_key].size)
            native_lag_frames = int(native["native_lag_frames"])
            actual_horizon_s = float(native["actual_horizon_s"])
        else:
            model_directory = (
                model_root / "shared_generator" / sample_id / str(seed) / "all")
            metadata_horizons = [float(value) for value in
                                 protocol["benchmarks"]["shared_generator"][
                                     "training_horizons_s"]]
            training_hashes = {
                str(horizon): protocol["data"]["sha256"]["train"][sample_id]
                for horizon in metadata_horizons}
            calibration_hashes = {
                str(horizon): protocol["data"]["sha256"]["calibration"][sample_id]
                for horizon in metadata_horizons}
            training_count = int(sum(batch.size for batch in train_batches.values()))
            native_lag_frames = None
            actual_horizon_s = None
        model_directory.mkdir(parents=True, exist_ok=True)
        checkpoint_path = model_directory / f"{model.kind}.npz"
        metadata_path = model_directory / f"{model.kind}.json"
        if not overwrite and (checkpoint_path.exists() or metadata_path.exists()):
            raise FileExistsError(
                f"checkpoint exists: {checkpoint_path}; pass --overwrite to replace")
        np.savez_compressed(checkpoint_path, **model.checkpoint_arrays())
        metadata = {
            "schema": "toyoshima_spectral_kda_checkpoint_v1",
            "benchmark": benchmark,
            "fit_mode": fit_mode,
            "model": model.kind,
            "model_name": MODEL_NAMES[model.kind],
            "sample_id": sample_id,
            "subject_id": subject_id,
            "seed": int(seed),
            "requested_horizon_s": (
                float(requested_horizon) if requested_horizon is not None else None),
            "fit_horizons_s": metadata_horizons,
            "actual_horizon_s": actual_horizon_s,
            "native_lag_frames": native_lag_frames,
            "dimension": DIMENSION,
            "random_feature_count": int(n_features),
            "ridge": float(ridge),
            "fixed_ou_decay_s_inv": 0.7 if model.kind in {
                "M1_ou_kda", "M2_nonlinear_kda", "M3_history_kda"} else None,
            "protocol_sha256": protocol_sha,
            "train_data_sha256": training_hashes,
            "calibration_data_sha256": calibration_hashes,
            "training_transition_count": training_count,
            "calibration": dict(calibration),
            "fit_diagnostics": model.fit_diagnostics,
            "checkpoint_file": checkpoint_path.relative_to(output_dir).as_posix(),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        }
        write_json(metadata_path, metadata)
        entry = {
            "benchmark": benchmark,
            "fit_mode": fit_mode,
            "model": model.kind,
            "sample_id": sample_id,
            "subject_id": subject_id,
            "seed": int(seed),
            "requested_horizon_s": (
                float(requested_horizon) if requested_horizon is not None else None),
            "fit_horizons_s": (
                metadata_horizons if benchmark == "shared_generator" else None),
            "checkpoint": checkpoint_path.relative_to(output_dir).as_posix(),
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "metadata": metadata_path.relative_to(output_dir).as_posix(),
            "metadata_sha256": sha256_file(metadata_path),
        }
        entries.append(entry)

    for subject_index, sample_id in enumerate(protocol["cohort"]["sample_ids"]):
        subject_id = protocol["cohort"]["subject_ids"][subject_index]
        train_segment = load_npz_local(
            output_dir / protocol["data"]["train_files"][sample_id])
        calibration_segment = load_npz_local(
            output_dir / protocol["data"]["calibration_files"][sample_id])
        train_batches = {}
        calibration_batches = {}
        natives = {}
        for requested_horizon in protocol["horizons_s"]:
            horizon_key = str(requested_horizon)
            native = protocol["native_lags"][sample_id][horizon_key]
            natives[horizon_key] = native
            batch_args = {
                "lag_frames": int(native["native_lag_frames"]),
                "history_count": protocol["split"]["history_count"],
                "control_knots": protocol["split"]["control_knots"],
            }
            train_batches[horizon_key] = batch_from_segment(
                train_segment, **batch_args)
            calibration_batches[horizon_key] = batch_from_segment(
                calibration_segment, **batch_args)

        for seed in protocol["seeds"]:
            for requested_horizon in protocol["horizons_s"]:
                horizon_key = str(requested_horizon)
                for kind in protocol["benchmarks"]["finite_h"]["models"]:
                    model = SpectralTransitionModel(
                        kind=kind, seed=int(seed),
                        n_features=int(n_features), ridge=float(ridge))
                    model.fit(train_batches[horizon_key])
                    calibration = fit_calibration_scale(
                        model, calibration_batches[horizon_key])
                    save_model(
                        model, sample_id=sample_id, subject_id=subject_id,
                        seed=int(seed), benchmark="finite_h",
                        requested_horizon=float(requested_horizon),
                        native=natives[horizon_key], train_batches=train_batches,
                        calibration=calibration)

            ordered_horizons = [
                str(value) for value in
                protocol["benchmarks"]["shared_generator"]["training_horizons_s"]]
            shared_train = [train_batches[key] for key in ordered_horizons]
            shared_calibration = [calibration_batches[key] for key in ordered_horizons]
            for kind in protocol["benchmarks"]["shared_generator"]["models"]:
                model = SpectralTransitionModel(
                    kind=kind, seed=int(seed), n_features=int(n_features),
                    ridge=float(ridge), fit_mode="shared_generator")
                model.fit_shared_generator(shared_train)
                calibration = fit_calibration_scale(model, shared_calibration)
                save_model(
                    model, sample_id=sample_id, subject_id=subject_id,
                    seed=int(seed), benchmark="shared_generator",
                    requested_horizon=None, native=None,
                    train_batches={
                        key: train_batches[key] for key in ordered_horizons},
                    calibration=calibration)

    data_provenance = json.loads(
        (output_dir / protocol["data"]["provenance_file"]).read_text(encoding="utf-8"))
    c3_report = _run_l1_covariance_controls(
        output_dir, protocol, data_provenance,
        n_features=int(n_features), ridge=float(ridge))
    write_json(c3_path, c3_report)
    manifest = {
        "schema": "toyoshima_spectral_kda_model_manifest_v1",
        "protocol_sha256": protocol_sha,
        "checkpoint_count": len(entries),
        "models": entries,
        "training_uses_test_data": False,
        "calibration_fitted_only_on_calibration_split": True,
        "L1_loads_observed_test_occurrences": False,
        "deep_speed_required_for_g3": False,
    }
    write_json(manifest_path, manifest)
    return {
        "checkpoint_count": len(entries),
        "model_manifest": str(manifest_path.relative_to(output_dir)),
        "c3_covariance_controls": str(c3_path.relative_to(output_dir)),
        "protocol_sha256": protocol_sha,
    }


def load_npz_local(path: Path) -> dict[str, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare-only", "fit"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--gate-audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-features", type=int, default=48)
    parser.add_argument("--ridge", type=float, default=5.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare-only":
        result = prepare_only(args.data_root, args.profile, args.gate_audit,
                              args.output_dir, overwrite=args.overwrite)
    else:
        result = fit_models(args.output_dir, overwrite=args.overwrite,
                            n_features=args.n_features, ridge=args.ridge)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

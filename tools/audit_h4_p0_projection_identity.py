#!/usr/bin/env python3
"""Audit frozen TDE-RICA row order against legacy channel-major applications.

This script performs no RICA fit, optimizer run, spectrum estimate, sampling,
or bootstrap. It reconstructs the S=1 TDE-RICA training input and applies the
already-frozen matrix in both row conventions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import _load_recording_local  # noqa: E402
from audit_g3_phase_matched import stratum_labels  # noqa: E402
from n2_0_gaussian_prediction_oracle import projected_covariance  # noqa: E402
from toyoshima_transfer import split_raw_time  # noqa: E402

DEFAULT_DATA_ROOT = Path(
    "/Users/yanlu/Google Drive/マイドライブ/data_ladder/c_elegans_unified")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    canonical = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _path_label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _embed(calcium: np.ndarray, width: int, delayembed_batch: Any) -> np.ndarray:
    embedded = delayembed_batch(
        np.asarray(calcium, dtype=np.float64).T[:, :, None], width, n_jobs=1)
    if embedded.ndim != 4 or embedded.shape[-1] != 1:
        raise ValueError(f"unexpected S=1 embedding shape: {embedded.shape}")
    return np.ascontiguousarray(embedded.reshape(embedded.shape[0], -1))


def _covariance(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    return centered.T @ centered / (values.shape[0] - 1)


def _cross_covariance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_centered = left - left.mean(axis=0, keepdims=True)
    right_centered = right - right.mean(axis=0, keepdims=True)
    return left_centered.T @ right_centered / (left.shape[0] - 1)


def _matrix_comparison(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    return {
        "left_trace": float(np.trace(left)),
        "right_trace": float(np.trace(right)),
        "trace_difference_left_minus_right": float(
            np.trace(left) - np.trace(right)),
        "max_abs_difference": float(np.max(np.abs(left - right))),
        "frobenius_relative_difference": float(
            np.linalg.norm(left - right)
            / max(np.linalg.norm(left), np.linalg.norm(right), 1e-300)),
    }


def _principal_angles(left: np.ndarray, right: np.ndarray) -> list[float]:
    left_u, left_s, _ = np.linalg.svd(left, full_matrices=False)
    right_u, right_s, _ = np.linalg.svd(right, full_matrices=False)
    left_rank = int(np.count_nonzero(left_s > left_s[0] * 1e-12))
    right_rank = int(np.count_nonzero(right_s > right_s[0] * 1e-12))
    if left_rank != right_rank:
        raise ValueError(f"subspace rank mismatch: {left_rank} vs {right_rank}")
    singular = np.linalg.svd(
        left_u[:, :left_rank].T @ right_u[:, :right_rank],
        compute_uv=False)
    return np.degrees(np.arccos(np.clip(singular, -1.0, 1.0))).tolist()


def _eigenspace_angles(left_cov: np.ndarray, right_cov: np.ndarray) -> dict[str, list[float]]:
    left_values, left_vectors = np.linalg.eigh((left_cov + left_cov.T) * 0.5)
    right_values, right_vectors = np.linalg.eigh((right_cov + right_cov.T) * 0.5)
    left_vectors = left_vectors[:, ::-1]
    right_vectors = right_vectors[:, ::-1]
    output = {}
    for rank in (1, 3, 5, 10, left_cov.shape[0]):
        output[str(rank)] = _principal_angles(
            left_vectors[:, :rank], right_vectors[:, :rank])
    return output


def _component_alignment(canonical: np.ndarray, legacy: np.ndarray) -> tuple[dict, np.ndarray]:
    can_centered = canonical - canonical.mean(axis=0, keepdims=True)
    leg_centered = legacy - legacy.mean(axis=0, keepdims=True)
    can_norm = np.linalg.norm(can_centered, axis=0)
    leg_norm = np.linalg.norm(leg_centered, axis=0)
    if np.any(can_norm == 0.0) or np.any(leg_norm == 0.0):
        raise ValueError("zero-variance projected component in alignment")
    correlation = (can_centered.T @ leg_centered) / np.outer(can_norm, leg_norm)
    can_idx, leg_idx = linear_sum_assignment(-np.abs(correlation))
    pairs = []
    for i, j in sorted(zip(can_idx.tolist(), leg_idx.tolist())):
        slope = float(np.dot(leg_centered[:, j], can_centered[:, i])
                      / np.dot(leg_centered[:, j], leg_centered[:, j]))
        offset = float(canonical[:, i].mean() - slope * legacy[:, j].mean())
        residual = canonical[:, i] - (slope * legacy[:, j] + offset)
        pairs.append({
            "canonical_component": int(i),
            "legacy_component": int(j),
            "correlation": float(correlation[i, j]),
            "sign": int(np.sign(slope)),
            "legacy_to_canonical_scale": slope,
            "legacy_to_canonical_offset": offset,
            "relative_aligned_residual": float(
                np.linalg.norm(residual) / max(can_norm[i], 1e-300)),
        })
    return {"matches": pairs}, correlation


def _cycle_pairs(label: str, segments: dict[str, tuple[int, int]],
                 trials: tuple[tuple[int, int], ...], complete: np.ndarray) -> list[tuple[int, int, int]]:
    start, stop = segments[label]
    pairs = []
    for i, (lo, _) in enumerate(trials):
        if i % 2 or i + 1 >= len(trials):
            continue
        next_hi = trials[i + 1][1]
        if complete[i] and complete[i + 1] and lo >= start and next_hi <= stop:
            pairs.append((i, lo, next_hi))
    return pairs


def _same_end(data_raw: np.ndarray, label: str, z: np.ndarray, start: int,
              width: int, segments: dict[str, tuple[int, int]],
              trials: tuple[tuple[int, int], ...], complete: np.ndarray,
              cycle_ids: np.ndarray, bins: int = 10, min_count: int = 8) -> dict:
    u = np.arange(start + width - 1, start + width - 1 + z.shape[0])
    index, sign, phase = stratum_labels(u, trials, bins)
    within = np.array([
        index[i] >= 0 and u[i] >= trials[index[i]][0] + width - 1
        for i in range(u.size)], dtype=bool)
    pairs = _cycle_pairs(label, segments, trials, complete)
    on_cycles = np.zeros(u.size, dtype=bool)
    for _, lo, hi in pairs:
        on_cycles |= (u >= lo) & (u < hi)
    keep = within & on_cycles
    end_frames = np.zeros(data_raw.shape[1], dtype=bool)
    end_frames[u[keep]] = True
    raw_sign, raw_phase = stratum_labels(
        np.arange(data_raw.shape[1]), trials, bins)[1:]
    output = {}
    for kind, data, sign_, phase_, mask, ids in (
        ("raw", data_raw.T, raw_sign, raw_phase, end_frames, cycle_ids),
        ("occurrence", z, sign, phase, keep, cycle_ids[u]),
    ):
        within_sum = between_sum = 0.0
        strata = 0
        for value in (1, -1):
            for phase_bin in range(bins):
                stratum = mask & (sign_ == value) & (phase_ == phase_bin)
                count = int(stratum.sum())
                if count < min_count:
                    continue
                block = data[stratum]
                block_ids = ids[stratum]
                mean = block.mean(axis=0)
                within_value = between_value = 0.0
                for cycle_index, _, _ in pairs:
                    member = block_ids == cycle_index
                    n_cycle = int(member.sum())
                    if n_cycle < 2:
                        continue
                    cycle_block = block[member]
                    cycle_mean = cycle_block.mean(axis=0)
                    weight = n_cycle / count
                    within_value += weight * float(np.sum(
                        (cycle_block - cycle_mean) ** 2)) / n_cycle
                    between_value += weight * float(np.sum(
                        (cycle_mean - mean) ** 2))
                bessel = count / (count - 1)
                within_sum += within_value * bessel
                between_sum += between_value * bessel
                strata += 1
        output[kind] = {
            "within_bessel": within_sum / max(strata, 1),
            "between_bessel": between_sum / max(strata, 1),
            "support": int(mask.sum()),
            "strata_used": strata,
        }
    return output


def _e4_statistic(real: dict[str, dict]) -> float:
    train = real["train"]
    test = real["test"]
    return float(
        np.log(train["occurrence"]["between_bessel"]
               / test["occurrence"]["between_bessel"])
        - np.log(train["raw"]["between_bessel"]
                 / test["raw"]["between_bessel"])
        - np.log(train["occurrence"]["within_bessel"]
                 / test["occurrence"]["within_bessel"])
        + np.log(train["raw"]["within_bessel"]
                 / test["raw"]["within_bessel"]))


def _h2_normalization_values(path: Path) -> dict[str, float]:
    report = json.loads(path.read_text(encoding="utf-8"))
    bin10 = report["bins"]["10"]
    train, test = bin10["train"], bin10["test"]
    bessel = float(
        np.log(train["occurrence"]["between_bessel_scaled"]
               / test["occurrence"]["between_bessel_scaled"])
        - np.log(train["raw"]["between_bessel_scaled"]
                 / test["raw"]["between_bessel_scaled"])
        - np.log(train["occurrence"]["within_bessel_scaled"]
                 / test["occurrence"]["within_bessel_scaled"])
        + np.log(train["raw"]["within_bessel_scaled"]
                 / test["raw"]["within_bessel_scaled"]))
    return {
        "h2_reported_ml_normalized_D": float(np.log(
            bin10["paired_between"] / bin10["paired_within"])),
        "h2_per_stratum_bessel_reconstruction_D": bessel,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--projector-npz", type=Path, default=(
        ROOT / "results/closure/n2/n2_0_h3a_gaussian_prediction_oracle_arrays.npz"))
    parser.add_argument("--h3g2-json", type=Path, default=(
        ROOT / "results/closure/h3/h3_g2_s_p2_p3.json"))
    parser.add_argument("--h3a-json", type=Path, default=(
        ROOT / "results/closure/h3/h3a_b500_calibration.json"))
    parser.add_argument("--h3b-json", type=Path, default=(
        ROOT / "results/closure/h3/h3b_b500_calibration.json"))
    parser.add_argument("--h2-json", type=Path, default=(
        ROOT / "results/closure/h2/e4_same_end_within_between.json"))
    parser.add_argument("--tderica-root", type=Path, default=ROOT.parent / "TDE-RICA")
    parser.add_argument("--out-json", type=Path, default=(
        ROOT / "results/closure/h4/h4_p0_projection_identity.json"))
    parser.add_argument("--out-npz", type=Path, default=(
        ROOT / "results/closure/h4/h4_p0_projection_identity_arrays.npz"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    sys.path.insert(0, str(args.tderica_root.resolve()))
    from tderica._tde import delayembed_batch  # noqa: PLC0415

    data_root = args.data_root.resolve()
    manifest_path = data_root / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    row = rows[args.sample_id]
    recording = _load_recording_local(data_root, row)
    raw = recording["calcium"]
    trials = tuple(recording["trials"])
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    split = split_raw_time(
        raw, recording["stimulus"], trials,
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=args.width + 200,
        min_calibration_frames=args.width + 200,
        min_test_frames=args.width + 200)
    if (split.train_calcium.shape[1], split.calibration_calcium.shape[1],
            split.test_calcium.shape[1]) != (2843, 742, 2415):
        raise ValueError("split differs from the frozen H3/E1 split")

    with np.load(args.projector_npz, allow_pickle=False) as archive:
        required = {"lags", "gamma_x", "projector_taps"}
        if not required.issubset(archive.files):
            raise ValueError(f"N2 archive is missing {sorted(required - set(archive.files))}")
        lags = np.asarray(archive["lags"], dtype=np.int64)
        gamma_x = np.asarray(archive["gamma_x"], dtype=np.float64)
        taps_legacy = np.asarray(archive["projector_taps"], dtype=np.float64)
        n2_array_keys = list(archive.files)
    width, components, channels = taps_legacy.shape
    if width != args.width or channels != raw.shape[0]:
        raise ValueError("frozen projector tap dimensions do not match recording")
    projector = taps_legacy.transpose(2, 0, 1).reshape(channels * width, components)
    expected_projector_sha = json.loads(
        args.h3a_json.read_text(encoding="utf-8"))["frozen_versions"]["projector_sha256"]
    projector_sha = _sha256_array(projector)
    if projector_sha != expected_projector_sha:
        raise ValueError("reconstructed projector bytes do not match frozen H3a SHA")

    permutation = np.arange(channels * width).reshape(channels, width).T.reshape(-1)
    inverse_permutation = np.argsort(permutation)
    projector_channel_order = projector[inverse_permutation]
    taps_canonical = projector.reshape(width, channels, components).transpose(0, 2, 1)
    taps_from_legacy = projector.reshape(channels, width, components).transpose(1, 2, 0)
    tap_reconstruction_error = float(np.max(np.abs(taps_from_legacy - taps_legacy)))

    train_delay = _embed(split.train_calcium, width, delayembed_batch)
    test_delay = _embed(split.test_calcium, width, delayembed_batch)
    train_channel = train_delay[:, inverse_permutation]
    test_channel = test_delay[:, inverse_permutation]
    train_canonical = train_delay @ projector
    test_canonical = test_delay @ projector
    train_canonical_equiv = train_channel @ projector_channel_order
    test_canonical_equiv = test_channel @ projector_channel_order
    train_legacy = train_channel @ projector
    test_legacy = test_channel @ projector
    identity_train_error = float(np.max(np.abs(train_canonical - train_canonical_equiv)))
    identity_test_error = float(np.max(np.abs(test_canonical - test_canonical_equiv)))
    identity_scale = max(1.0, float(np.max(np.abs(train_canonical))),
                         float(np.max(np.abs(test_canonical))))
    identity_tolerance = 5e-12 * identity_scale
    if max(identity_train_error, identity_test_error) > identity_tolerance:
        raise AssertionError("permutation identity failed numerical tolerance")

    cov_train_can = _covariance(train_canonical)
    cov_train_legacy = _covariance(train_legacy)
    cov_test_can = _covariance(test_canonical)
    cov_test_legacy = _covariance(test_legacy)
    cross_train = _cross_covariance(train_canonical, train_legacy)
    cross_test = _cross_covariance(test_canonical, test_legacy)
    indices = np.arange(width)
    gamma = {int(lag): gamma_x[i] for i, lag in enumerate(lags)}
    spectral_cov_can = projected_covariance(
        taps_canonical, indices, taps_canonical, indices, 0, gamma)
    spectral_cov_legacy = projected_covariance(
        taps_from_legacy, indices, taps_from_legacy, indices, 0, gamma)
    spectral_cross = projected_covariance(
        taps_canonical, indices, taps_from_legacy, indices, 0, gamma)

    align_train, corr_train = _component_alignment(train_canonical, train_legacy)
    align_test, corr_test = _component_alignment(test_canonical, test_legacy)

    segments = {
        "train": (0, split.train_calcium.shape[1]),
        "calibration": (split.train_calcium.shape[1],
                        split.train_calcium.shape[1] + split.calibration_calcium.shape[1]),
        "test": (split.train_calcium.shape[1] + split.calibration_calcium.shape[1],
                 raw.shape[1]),
    }
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.abs(lengths - typical) <= 2
    e4_maps = {}
    for map_name, z_train, z_test in (
        ("canonical_delay_major", train_canonical, test_canonical),
        ("legacy_channel_major_application", train_legacy, test_legacy),
    ):
        real = {}
        for label, z in (("train", z_train), ("test", z_test)):
            cycle_ids = np.full(raw.shape[1], -1, dtype=int)
            for cycle_index, lo, hi in _cycle_pairs(label, segments, trials, complete):
                cycle_ids[lo:hi] = cycle_index
            start = segments[label][0]
            real[label] = _same_end(
                raw, label, z, start, width, segments, trials, complete,
                cycle_ids)
        e4_maps[map_name] = {"D": _e4_statistic(real), "train": real["train"],
                             "test": real["test"]}

    h3g2 = json.loads(args.h3g2_json.read_text(encoding="utf-8"))
    h3a = json.loads(args.h3a_json.read_text(encoding="utf-8"))
    h3b = json.loads(args.h3b_json.read_text(encoding="utf-8"))
    h2_normalization = _h2_normalization_values(args.h2_json)
    h3_g2_real_d = float(h3g2["h3_p2"]["real_D"])
    h3a_real_d = float(h3a["D_statistic"]["D_real"])
    h3b_real_d = float(h3b["D_statistic"]["D_real"])

    def matrix_hash(path: Path) -> str:
        return _sha256_file(path.resolve())

    source_paths = {
        "manifest": manifest_path,
        "raw_calcium": data_root / row["calcium_file"],
        "stimulus_trials": data_root / row["stimulus_trials_file"],
        "profile": args.profile,
        "tderica_tde_source": args.tderica_root / "tderica" / "_tde.py",
        "tderica_decompose_source": args.tderica_root / "tderica" / "_decompose.py",
        "tderica_project_source": args.tderica_root / "tderica" / "_project.py",
        "shared_projection_source": ROOT / "diagnostics" / "toyoshima_transfer.py",
        "e1_application_source": ROOT / "tools" / "audit_e1_component_decomposition.py",
        "h3_g2_source": ROOT / "tools" / "h3_g2_s_p2_p3.py",
        "projector_npz": args.projector_npz,
        "h3g2_report": args.h3g2_json,
        "h3a_report": args.h3a_json,
        "h3b_report": args.h3b_json,
        "h2_report": args.h2_json,
    }
    source_hashes = {
        name: {"path": _path_label(path), "sha256": matrix_hash(path)}
        for name, path in source_paths.items()
    }
    archive_names = {}
    for name, path in (("h3a_per_trajectory", ROOT / "results/closure/h3/h3a_b500_per_trajectory.npz"),
                       ("h3b_per_trajectory", ROOT / "results/closure/h3/h3b_b500_per_trajectory.npz")):
        with np.load(path, allow_pickle=False) as archive:
            archive_names[name] = list(archive.files)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        permutation_delay_to_channel=permutation,
        projector_delay_major=projector,
        projector_channel_order_for_canonical=projector_channel_order,
        train_canonical=train_canonical,
        train_legacy=train_legacy,
        test_canonical=test_canonical,
        test_legacy=test_legacy,
        train_covariance_canonical=cov_train_can,
        train_covariance_legacy=cov_train_legacy,
        train_cross_covariance_canonical_legacy=cross_train,
        test_covariance_canonical=cov_test_can,
        test_covariance_legacy=cov_test_legacy,
        test_cross_covariance_canonical_legacy=cross_test,
        spectral_covariance_canonical=spectral_cov_can,
        spectral_covariance_legacy=spectral_cov_legacy,
        spectral_cross_covariance_canonical_legacy=spectral_cross,
        train_alignment_correlation=corr_train,
        test_alignment_correlation=corr_test,
    )

    report = {
        "schema": "h4_p0_projection_identity_audit_v1",
        "scope": "Deterministic audit of the separate legacy 50x30 frozen-projector control; no refit, optimizer run, spectrum estimate, sampling, or bootstrap. This report is not an audit of the original 300-frame coeffEmbed2 basis.",
        "representation_role": "independent legacy 50x30 train-only RICA method control",
        "paper_alignment_reference": "../test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat::coeffEmbed2",
        "sample_id": args.sample_id,
        "projection_contract": {
            "channels": channels,
            "width": width,
            "components": components,
            "fit_batch_samples": 1,
            "frozen_matrix_row_order": "delay-major: row = delay * channels + channel",
            "current_e1_h2_h3_application_order": "channel-major: row = channel * width + delay",
            "legacy_is_canonical": False,
            "permutation_formula": "p = arange(channels*width).reshape(channels,width).T.reshape(-1); W_D = W_C[:,p]; B_C = B[argsort(p)]",
            "projector_sha256": projector_sha,
            "projector_sha_matches_h3a_frozen_bytes": projector_sha == expected_projector_sha,
            "tap_reconstruction_max_abs_error": tap_reconstruction_error,
            "training_original_optimizer_occurrences_archived": False,
            "training_original_output_evidence": "_fit_single_recording_basis discards decompose's occurrence return and uses cache_dir=None; inspected N2/H3 archives contain no optimizer occurrence matrix. The materialized input and frozen-matrix projections below are not the discarded optimizer output.",
            "training_input_matrix": {
                "shape": list(train_delay.shape),
                "axis_order": "(occurrence, delay, channel), flattened in C order; S=1",
                "sha256_float64_little_endian_c_order": _sha256_array(train_delay),
                "source_split_frames": [0, 2843],
            },
            "identity": {
                "max_abs_WD_B_vs_WC_BC_train": identity_train_error,
                "max_abs_WD_B_vs_WC_BC_test": identity_test_error,
                "tolerance": identity_tolerance,
                "passes": max(identity_train_error, identity_test_error) <= identity_tolerance,
                "legacy_vs_canonical_train_max_abs": float(np.max(np.abs(train_legacy - train_canonical))),
                "legacy_vs_canonical_test_max_abs": float(np.max(np.abs(test_legacy - test_canonical))),
                "legacy_vs_canonical_train_rms": float(np.sqrt(np.mean((train_legacy - train_canonical) ** 2))),
                "legacy_vs_canonical_test_rms": float(np.sqrt(np.mean((test_legacy - test_canonical) ** 2))),
            },
        },
        "splits": {
            "train_frames": [0, 2843],
            "calibration_frames": [2843, 3585],
            "test_frames": [3585, 6000],
            "train_occurrences": int(train_delay.shape[0]),
            "test_occurrences": int(test_delay.shape[0]),
        },
        "covariance_comparisons": {
            "empirical_train": _matrix_comparison(cov_train_can, cov_train_legacy),
            "empirical_test": _matrix_comparison(cov_test_can, cov_test_legacy),
            "spectral_from_frozen_n2_gamma": _matrix_comparison(
                spectral_cov_can, spectral_cov_legacy),
            "empirical_cross_covariance_train_frobenius": float(np.linalg.norm(cross_train)),
            "empirical_cross_covariance_test_frobenius": float(np.linalg.norm(cross_test)),
            "spectral_cross_covariance_frobenius": float(np.linalg.norm(spectral_cross)),
            "arrays_npz": _path_label(args.out_npz),
        },
        "principal_angles_degrees": {
            "input_feature_subspaces_frozen_B_vs_channel_permuted_B": _principal_angles(
                projector, projector_channel_order),
            "train_projected_covariance_top_eigenspaces": _eigenspace_angles(
                cov_train_can, cov_train_legacy),
            "test_projected_covariance_top_eigenspaces": _eigenspace_angles(
                cov_test_can, cov_test_legacy),
        },
        "ica_component_alignment_diagnostic_only": {
            "method": "Hungarian assignment maximizing absolute centered train/test component correlation; report sign, linear scale and intercept; no rescaling is applied to E4 scores",
            "train": align_train,
            "test": align_test,
        },
        "e4_same_end_bessel_statistics": {
            "scorer": "H3-G2 same-end stratified equal-weight within/between estimator, bins=10, min_count=8, Bessel n/(n-1)",
            "maps": e4_maps,
            "supports": {
                name: {label: {kind: values["support"] for kind, values in data[label].items()}
                       for label in ("train", "test")}
                for name, data in e4_maps.items()
            },
            "h3_g2_archived_real_D": h3_g2_real_d,
            "h3a_h3b_archived_D_real": {"h3a": h3a_real_d, "h3b": h3b_real_d},
            "legacy_D_minus_h3_g2": e4_maps["legacy_channel_major_application"]["D"] - h3_g2_real_d,
            "canonical_D_minus_h3_g2": e4_maps["canonical_delay_major"]["D"] - h3_g2_real_d,
            "h2_normalization_reconciliation": h2_normalization,
            "h3a_h3b_monte_carlo_values_preserved_legacy_map_scope": {
                "h3a_p_hat_plus_one": float(h3a["D_statistic"]["p_hat_plus_one"]),
                "h3a_tail_count": int(h3a["D_statistic"]["tail_count"]),
                "h3b_p_hat_plus_one": float(h3b["D_statistic"]["p_hat_plus_one"]),
                "h3b_tail_count": int(h3b["D_statistic"]["tail_count"]),
                "canonical_interpretation": "withheld; those trajectories used the legacy channel-major application map",
            },
        },
        "future_h4_refit_gate": {
            "status": "HOLD; no refit performed",
            "required_optimizer_log_fields": [
                "success", "status", "message", "nit", "final_objective",
                "gradient_norm", "random_seed", "input_matrix_sha256",
            ],
        },
        "source_hashes": source_hashes,
        "archived_array_keys": {"n2_0": n2_array_keys, **archive_names},
        "output_npz_sha256": _sha256_file(args.out_npz),
    }
    args.out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "json": _path_label(args.out_json),
        "arrays": _path_label(args.out_npz),
        "projector_sha256": projector_sha,
        "train_identity_max_abs": identity_train_error,
        "test_identity_max_abs": identity_test_error,
        "legacy_D": e4_maps["legacy_channel_major_application"]["D"],
        "canonical_D": e4_maps["canonical_delay_major"]["D"],
        "h3_g2_D": h3_g2_real_d,
        "train_supports": e4_maps["legacy_channel_major_application"]["train"]["occurrence"]["support"],
        "test_supports": e4_maps["legacy_channel_major_application"]["test"]["occurrence"]["support"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

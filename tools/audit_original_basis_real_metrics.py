#!/usr/bin/env python3
"""Deterministic real E1 and Gaussian-oracle metrics for the original MAT basis.

This applies the archived 300-frame coefficients to the current Toyoshima
sample with one ordered neuron mask. It runs no basis refit, bootstrap,
Monte Carlo, or trajectory generation. E4 cycle support is reported without
changing its within-trial occurrence definition.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import next_fast_len
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
TDE_RICA_ROOT = ROOT.parent / "TDE-RICA"
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics", TDE_RICA_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import _load_recording_local  # noqa: E402
from audit_g3_phase_matched import stratum_labels  # noqa: E402
from audit_original_tderica_mat_basis import (  # noqa: E402
    EXPECTED_MAT_SHA256,
    WIDTH,
    _decode_cell_names,
    _forward_cross_product,
    _lstsq_factors,
    _sha256_array,
    _sha256_file,
)
from audit_real_ssi import ridge_solve  # noqa: E402
from h3a_b500_calibration import psd_project  # noqa: E402
from n2_0_gaussian_prediction_oracle import (  # noqa: E402
    COVARIANCE_JITTER,
    PRIMARY_PINV_RTOL,
    _assemble_future_blocks,
    _conditional_with_inverse,
    _history_context,
    effective_lag_covariances,
    psd_pseudoinverse,
)
from toyoshima_transfer import split_raw_time  # noqa: E402
from tderica._project import project as tderica_project  # noqa: E402
from tderica._tde import delayembed  # noqa: E402

HISTORY = 32
HORIZONS = (8, 21, 30, 41)
BURN_IN = 50
RIDGE = 1e-6


def _load_original_coefficients(mat_path: Path) -> tuple[np.ndarray, list[str]]:
    if _sha256_file(mat_path) != EXPECTED_MAT_SHA256:
        raise ValueError("original MAT file SHA-256 does not match the reviewed source")
    loaded = loadmat(
        mat_path,
        variable_names=["coeffEmbed2", "strNamesOrdered"],
        squeeze_me=False,
        struct_as_record=True,
        chars_as_strings=True,
        verify_compressed_data_integrity=True,
    )
    coefficients = np.asarray(loaded["coeffEmbed2"], dtype=np.float64)
    names = _decode_cell_names(loaded["strNamesOrdered"])
    if coefficients.shape != (14, WIDTH, len(names)) or len(names) != 177:
        raise ValueError("original coefficient or ordered-name dimensions changed")
    if not np.isfinite(coefficients).all():
        raise ValueError("original coefficients contain nonfinite values")
    return coefficients, names


def _load_recording(data_root: Path, sample_id: str) -> dict[str, Any]:
    manifest = data_root / "c_elegans_unified" / "manifest.csv"
    rows = {row["sample_id"]: row for row in csv.DictReader(
        manifest.open(newline="", encoding="utf-8"))}
    if sample_id not in rows:
        raise KeyError(f"sample_id not found in unified manifest: {sample_id}")
    row = rows[sample_id]
    recording = _load_recording_local(data_root / "c_elegans_unified", row)
    if recording["calcium"].shape[1] != recording["stimulus"].size:
        raise ValueError("calcium and stimulus frame counts differ")
    if recording["calcium"].shape[0] != len(recording["names"]):
        raise ValueError("calcium and ordered channel names differ")
    if np.isinf(recording["calcium"]).any():
        raise ValueError("current calcium contains infinity")
    return recording


def _project_segment(calcium: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    embedded = delayembed(calcium.T, WIDTH)
    return tderica_project(embedded, coefficients)


def _target_component_split(
    raw_time_major: np.ndarray,
    projected: np.ndarray,
    coefficients: np.ndarray,
    gram_pinv: np.ndarray,
    rows: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    full = projected[rows + horizon]
    if horizon >= WIDTH:
        return np.zeros_like(full), full.copy()
    observed_width = WIDTH - horizon
    partial_coefficients = coefficients[:, :observed_width, :]
    nfft = next_fast_len(raw_time_major.shape[0] + observed_width - 1)
    cross, _ = _forward_cross_product(
        raw_time_major,
        partial_coefficients,
        np.ones(raw_time_major.shape[1], dtype=bool),
        nfft,
        None,
    )
    observed = cross[rows + horizon] @ gram_pinv
    return observed, full - observed


def _e1_metrics(
    train_z: np.ndarray,
    test_z: np.ndarray,
    train_x: np.ndarray,
    test_x: np.ndarray,
    coefficients: np.ndarray,
    gram_pinv: np.ndarray,
) -> dict[str, Any]:
    max_horizon = max(HORIZONS)
    train_rows = np.arange(HISTORY, train_z.shape[0] - max_horizon)
    origins = np.arange(HISTORY + BURN_IN, test_z.shape[0] - max_horizon)
    if train_rows.size == 0 or origins.size == 0:
        raise ValueError("original-width E1 split has no common scoring support")

    train_current = train_z[train_rows]
    train_history = np.stack([
        train_z[t - HISTORY:t][::-1].reshape(-1) for t in train_rows
    ])
    test_current = test_z[origins]
    test_history = np.stack([
        test_z[t - HISTORY:t][::-1].reshape(-1) for t in origins
    ])
    train_raw = train_x.T
    test_raw = test_x.T
    per_horizon: dict[str, Any] = {}

    for horizon in HORIZONS:
        obs_train, fut_train = _target_component_split(
            train_raw, train_z, coefficients, gram_pinv, train_rows, horizon)
        obs_test, fut_test = _target_component_split(
            test_raw, test_z, coefficients, gram_pinv, origins, horizon)
        full_train = train_z[train_rows + horizon]
        full_test = test_z[origins + horizon]
        if not np.allclose(full_train, obs_train + fut_train, atol=1e-10):
            raise AssertionError(f"training E1 target split failed at h={horizon}")
        if not np.allclose(full_test, obs_test + fut_test, atol=1e-10):
            raise AssertionError(f"test E1 target split failed at h={horizon}")

        train_targets = {"full": full_train, "observed": obs_train,
                         "future": fut_train}
        test_targets = {"full": full_test, "observed": obs_test,
                        "future": fut_test}
        losses: dict[str, dict[str, np.ndarray]] = {}
        errors: dict[str, dict[str, np.ndarray]] = {}
        for task, target_train in train_targets.items():
            losses[task] = {}
            errors[task] = {}
            target_test = test_targets[task]
            for design, train_features, test_features in (
                ("current", train_current, test_current),
                ("history", train_history, test_history),
            ):
                weights = ridge_solve(train_features, target_train, RIDGE)
                error = test_features @ weights - target_test
                errors[task][design] = error
                losses[task][design] = np.sum(error * error, axis=1)

        risks = {
            task: {
                design: float(losses[task][design].mean())
                for design in ("current", "history")
            }
            for task in ("full", "observed", "future")
        }
        delta_r = {
            task: risks[task]["current"] - risks[task]["history"]
            for task in risks
        }
        cross = {
            design: float(np.mean(np.sum(
                errors["observed"][design] * errors["future"][design], axis=1
            )))
            for design in ("current", "history")
        }
        delta_c = cross["current"] - cross["history"]
        identity_residual = delta_r["full"] - (
            delta_r["observed"] + delta_r["future"] + 2.0 * delta_c)
        per_horizon[str(horizon)] = {
            "risks": risks,
            "delta_R_current_minus_history": delta_r,
            "cross_mean_observed_future_error": cross,
            "delta_C": delta_c,
            "additivity_identity_residual": identity_residual,
            "relative_gain": {
                task: 1.0 - risks[task]["history"] /
                max(risks[task]["current"], 1e-300)
                for task in risks
            },
            "test_origins": int(origins.size),
            "max_abs_target_additivity_error": max(
                float(np.max(np.abs(full_train - obs_train - fut_train))),
                float(np.max(np.abs(full_test - obs_test - fut_test))),
            ),
        }

    return {
        "contract": {
            "width": WIDTH,
            "components": int(train_z.shape[1]),
            "history": HISTORY,
            "horizons": list(HORIZONS),
            "burn_in": BURN_IN,
            "ridge_alpha": RIDGE,
            "intercept": False,
            "training_rows_half_open": [int(train_rows[0]), int(train_rows[-1] + 1)],
            "training_row_count": int(train_rows.size),
            "test_origins_half_open": [int(origins[0]), int(origins[-1] + 1)],
            "test_origin_count": int(origins.size),
            "current_design": "{Z_t}",
            "history_design": "{Z_{t-1},...,Z_{t-32}} in reverse-time block order; excludes Z_t",
            "target_split": "For target Z_{t+h}, a tap is observed iff raw frame t+h+d <= t+width-1; remaining taps form the future-only target.",
            "inputs": "occurrence features only; raw calcium is used only to construct target components",
            "bootstrap": "not run",
        },
        "per_horizon": per_horizon,
    }


def _e4_cycle_support(
    train_z: np.ndarray,
    test_z: np.ndarray,
    trials: tuple[tuple[int, int], ...],
    train_frames: int,
    calibration_frames: int,
    total_frames: int,
) -> dict[str, Any]:
    segments = {
        "train": (0, train_frames),
        "calibration": (train_frames, train_frames + calibration_frames),
        "test": (train_frames + calibration_frames, total_frames),
    }
    trial_lengths = np.asarray([hi - lo for lo, hi in trials], dtype=np.int64)
    typical = int(np.median(trial_lengths))
    complete = np.abs(trial_lengths - typical) <= 2
    cycles: dict[str, list[tuple[int, int, int]]] = {}
    for label, (start, stop) in segments.items():
        pairs = []
        for index, (lo, _) in enumerate(trials):
            if index % 2 or index + 1 >= len(trials):
                continue
            next_lo, next_hi = trials[index + 1]
            if complete[index] and complete[index + 1] and lo >= start and next_hi <= stop:
                pairs.append((index, lo, next_hi))
        cycles[label] = pairs

    results = {}
    for label, z in (("train", train_z), ("test", test_z)):
        start, _ = segments[label]
        ends = np.arange(start + WIDTH - 1, start + WIDTH - 1 + z.shape[0])
        trial_index, _, _ = stratum_labels(ends, trials, bins=10)
        within_trial = np.asarray([
            index >= 0 and ends[row] >= trials[int(index)][0] + WIDTH - 1
            for row, index in enumerate(trial_index)
        ], dtype=bool)
        cycle_ids = np.full(total_frames, -1, dtype=np.int64)
        on_cycles = np.zeros(ends.size, dtype=bool)
        for cycle_index, lo, hi in cycles[label]:
            cycle_ids[lo:hi] = cycle_index
            on_cycles |= (ends >= lo) & (ends < hi)
        results[label] = {
            "occurrence_windows": int(z.shape[0]),
            "complete_cycles": int(len(cycles[label])),
            "within_trial_occurrences": int(within_trial.sum()),
            "within_trial_occurrences_on_complete_cycles": int(
                (within_trial & on_cycles).sum()),
            "max_trial_interval_frames_in_segment": int(max(
                (hi - lo for lo, hi in trials if lo >= segments[label][0]
                 and hi <= segments[label][1]), default=0)),
            "complete_cycle_lengths_frames": [int(hi - lo) for _, lo, hi in cycles[label]],
            "cycle_ids_assigned_to_occurrence_ends": int(
                np.count_nonzero(cycle_ids[ends] >= 0)),
        }
    max_trial = int(trial_lengths.max()) if trial_lengths.size else 0
    return {
        "status": (
            "insufficient_within_trial_occurrence_support"
            if not any(value["within_trial_occurrences_on_complete_cycles"]
                       for value in results.values())
            else "support_available"
        ),
        "definition": "Existing E4 occurrence mask: the entire width-frame embedding must lie within one stimulus trial, and its end must lie in a complete two-trial cycle.",
        "width": WIDTH,
        "bins": 10,
        "max_trial_interval_frames": max_trial,
        "trial_interval_count": int(trial_lengths.size),
        "segments": results,
        "interpretation": (
            "No original-basis E4 occurrence statistic is estimable under the frozen within-trial support: every trial is shorter than the 300-frame embedding. No cycle/bin or window definition was changed."
            if max_trial < WIDTH else
            "Report only the support count; the frozen E4 estimator has not been run."
        ),
        "bootstrap": "not run",
    }


def _exact_gaussian_risks(
    raw_train: np.ndarray,
    total_frames: int,
    coefficients: np.ndarray,
    gram_pinv: np.ndarray,
    projection_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    channels = raw_train.shape[0]
    train_frames = raw_train.shape[1]
    centered = raw_train - raw_train.mean(axis=1, keepdims=True)
    padded = np.pad(centered, ((0, 0), (0, total_frames - train_frames)))
    fft_values = np.fft.rfft(padded, axis=1)
    raw_spectrum = psd_project(np.einsum(
        "cf,df->fcd", fft_values, np.conj(fft_values), optimize=True
    ) / train_frames)
    basis = coefficients.reshape(coefficients.shape[0], -1, order="C")
    gram = basis @ basis.T
    if not np.allclose(gram @ gram_pinv @ gram, gram, rtol=1e-10, atol=1e-10):
        raise AssertionError("projection Gram pseudoinverse is inconsistent")
    taps = np.einsum(
        "kdn,kj->djn", coefficients, gram_pinv, optimize=True
    )
    max_lag = max(HORIZONS) + HISTORY + WIDTH - 1
    gamma, effective_spectrum = effective_lag_covariances(
        raw_spectrum, total_frames, max_lag, jitter=COVARIANCE_JITTER)
    context = _history_context(taps, gamma, HISTORY, PRIMARY_PINV_RTOL)
    components = int(taps.shape[1])
    sigma_hh = context["sigma_ff"][components:, components:]
    inv_hh, _, inv_hh_info = psd_pseudoinverse(
        sigma_hh, PRIMARY_PINV_RTOL)
    results = {}
    all_checks_pass = True
    for horizon in HORIZONS:
        sigma_yy, sigma_yf = _assemble_future_blocks(
            taps, gamma, horizon, HISTORY)
        sigma_yc = sigma_yf[:, :components]
        sigma_yh = sigma_yf[:, components:]
        covariances = {
            "R_C_current_only": _conditional_with_inverse(
                sigma_yy, sigma_yc, context["inv00"]),
            "R_H_history_only": _conditional_with_inverse(
                sigma_yy, sigma_yh, inv_hh),
            "R_CH_current_plus_history": _conditional_with_inverse(
                sigma_yy, sigma_yf, context["invff"]),
        }
        risks = {name: float(np.trace(value)) for name, value in covariances.items()}
        delta_e1 = risks["R_C_current_only"] - risks["R_H_history_only"]
        delta_nested = risks["R_C_current_only"] - risks["R_CH_current_plus_history"]
        delta_history_given_current = (
            risks["R_H_history_only"] - risks["R_CH_current_plus_history"])
        residual = delta_e1 - (delta_nested - delta_history_given_current)
        tolerance = 1e-10 * max(1.0, *(abs(value) for value in risks.values()))
        min_eigenvalues = {
            name: float(np.linalg.eigvalsh(value)[0])
            for name, value in covariances.items()
        }
        checks = {
            "decomposition_identity": abs(residual) <= tolerance,
            "nested_gain_nonnegative": delta_nested >= -tolerance,
            "history_given_current_gain_nonnegative": (
                delta_history_given_current >= -tolerance),
            "risk_ordering": (
                risks["R_CH_current_plus_history"]
                <= min(risks["R_C_current_only"], risks["R_H_history_only"])
                + tolerance
            ),
            "conditional_covariances_psd": min(min_eigenvalues.values())
            >= -1e-8 * max(1.0, risks["R_C_current_only"]),
        }
        all_checks_pass &= all(checks.values())
        results[str(horizon)] = {
            "conditioning_sets": {
                "R_C": "{Z_t}",
                "R_H": "{Z_{t-1},...,Z_{t-32}}",
                "R_CH": "{Z_t,Z_{t-1},...,Z_{t-32}}",
                "target": f"future-only Y_{{t,{horizon}}} under the original 300-frame TDE-RICA basis",
            },
            "risks": risks,
            "gains": {
                "delta_E1_compatible_R_C_minus_R_H": delta_e1,
                "delta_nested_R_C_minus_R_CH": delta_nested,
                "delta_history_given_current_R_H_minus_R_CH": delta_history_given_current,
                "decomposition_identity_residual": residual,
            },
            "conditional_covariance_min_eigenvalues": min_eigenvalues,
            "checks": checks,
        }
    return {
        "model": "H3a-style finite-circulant zero-mean Gaussian model with deterministic raw training-prefix periodogram; not a Monte Carlo experiment",
        "raw_spectrum_estimator": "demean the selected raw training prefix, zero-pad to the full 6000-frame cycle, form the one-sided cross-periodogram divided by training frame count, then apply the existing PSD projection",
        "raw_spectrum_sha256_f_order_little_endian_float64": _sha256_array(raw_spectrum),
        "effective_spectrum_sha256_f_order_little_endian_float64": _sha256_array(effective_spectrum),
        "raw_training_frames": int(train_frames),
        "cycle_frames": int(total_frames),
        "channels": int(channels),
        "history": HISTORY,
        "horizons": list(HORIZONS),
        "maximum_covariance_lag": int(max_lag),
        "synthesis_jitter": COVARIANCE_JITTER,
        "pseudoinverse_rtol": PRIMARY_PINV_RTOL,
        "projection_basis_rank": projection_diagnostics["rank"],
        "projection_basis_condition": projection_diagnostics["condition_basis"],
        "history_only_pseudoinverse": inv_hh_info,
        "per_horizon": results,
        "all_checks_pass": all_checks_pass,
        "not_run": ["Monte Carlo", "bootstrap", "trajectory generation", "basis refit", "real assimilation"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mat", type=Path, default=(
        ROOT.parent / "test20220308_tderica_expansion_visualize_results_2_captured_comp_and_coeff.mat"))
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "data_ladder")
    parser.add_argument("--identity-report", type=Path, default=(
        ROOT / "results/closure/toyoshima_original_basis_identity.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--output", type=Path, default=(
        ROOT / "results/closure/toyoshima_original_basis_real_metrics.json"))
    args = parser.parse_args()

    identity = json.loads(args.identity_report.read_text(encoding="utf-8"))
    if identity["source"]["file_sha256"] != EXPECTED_MAT_SHA256:
        raise ValueError("identity report refers to a different original MAT file")
    identity_sample_id = identity["current_e1_sample_mapping"]["sample_id"]
    if identity_sample_id != args.sample_id:
        raise ValueError(
            f"identity report is for {identity_sample_id}, not {args.sample_id}"
        )
    coefficients, original_names = _load_original_coefficients(args.mat)
    recording = _load_recording(args.data_root, args.sample_id)
    calcium = recording["calcium"]
    channel_names = list(recording["names"])
    original_position = {name: index for index, name in enumerate(original_names)}
    missing_names = [name for name in channel_names if name not in original_position]
    if missing_names:
        raise ValueError(f"current calcium IDs absent from original basis: {missing_names}")

    valid_channels = ~np.isnan(calcium).any(axis=1)
    selected_names = [name for name, keep in zip(channel_names, valid_channels) if keep]
    selected_original_indices = np.asarray(
        [original_position[name] for name in selected_names], dtype=np.int64)
    if not selected_names:
        raise ValueError("current sample has no fully observed neuron channels")
    selected_calcium = calcium[valid_channels]
    selected_coefficients = coefficients[:, :, selected_original_indices]
    if np.isnan(selected_calcium).any() or not np.isfinite(selected_coefficients).all():
        raise ValueError("common ordered neuron mask still contains nonfinite values")

    split = split_raw_time(
        selected_calcium,
        recording["stimulus"],
        recording["trials"],
        train_fraction=0.60,
        calibration_fraction=0.20,
        min_train_frames=WIDTH + 200,
        min_calibration_frames=WIDTH + 200,
        min_test_frames=WIDTH + 200,
    )
    train_z = _project_segment(split.train_calcium, selected_coefficients)
    test_z = _project_segment(split.test_calcium, selected_coefficients)
    _, gram_pinv, projection_diagnostics = _lstsq_factors(
        selected_coefficients, np.ones(selected_calcium.shape[0], dtype=bool))

    # Validate the tap layout against the production TDE-RICA project API.
    taps = np.einsum(
        "kdn,kj->djn", selected_coefficients, gram_pinv, optimize=True)
    raw_time_major = selected_calcium.T
    check_starts = sorted(set((
        0,
        max((raw_time_major.shape[0] - WIDTH - 24) // 2, 0),
        max(raw_time_major.shape[0] - WIDTH - 24, 0),
    )))
    tap_errors = []
    for start in check_starts:
        embedded = delayembed(raw_time_major[start:start + 24 + WIDTH - 1], WIDTH)
        api_values = tderica_project(embedded, selected_coefficients)
        tap_values = np.einsum("tpn,pjn->tj", embedded, taps, optimize=True)
        tap_errors.append(float(np.max(np.abs(api_values - tap_values))))
    if max(tap_errors) > 1e-10:
        raise AssertionError("original-basis tap map disagrees with TDE-RICA project")

    e1 = _e1_metrics(
        train_z,
        test_z,
        split.train_calcium,
        split.test_calcium,
        selected_coefficients,
        gram_pinv,
    )
    e4 = _e4_cycle_support(
        train_z,
        test_z,
        tuple(recording["trials"]),
        split.train_calcium.shape[1],
        split.calibration_calcium.shape[1],
        selected_calcium.shape[1],
    )
    gaussian = _exact_gaussian_risks(
        split.train_calcium,
        selected_calcium.shape[1],
        selected_coefficients,
        gram_pinv,
        projection_diagnostics,
    )
    report = {
        "schema": "original_tderica_basis_real_e1_e4_gaussian_v1",
        "scope": "Original MAT basis on the current deterministic Toyoshima sample; no basis refit, bootstrap, Monte Carlo, or generated trajectory.",
        "source": {
            "mat_path": str(args.mat.resolve()),
            "mat_sha256": _sha256_file(args.mat),
            "coeffEmbed2_sha256_f_order_little_endian_float64": _sha256_array(coefficients),
            "identity_report": str(args.identity_report.resolve()),
            "identity_report_sha256": _sha256_file(args.identity_report),
            "current_sample_id": args.sample_id,
            "current_raw_match_status": identity["current_e1_sample_mapping"][
                "original_177_neuron_name_mapping_and_raw_match"]["status"],
            "closest_archived_raw_sample": identity["current_e1_sample_mapping"][
                "original_177_neuron_name_mapping_and_raw_match"]["best_match"],
            "exact_raw_sample_identity_established": False,
        },
        "ordered_channel_mask": {
            "current_channel_count": len(channel_names),
            "selected_channel_count": len(selected_names),
            "selected_names_in_current_order": selected_names,
            "original_coeff_channel_indices_zero_based": selected_original_indices.tolist(),
            "mask_rule": "Drop only channels with any NaN over the full current recording; apply the same ordered selection to raw X, coeffEmbed2, Gram matrix, and projection taps.",
        },
        "time_split": {
            "train_frames": int(split.train_calcium.shape[1]),
            "calibration_frames": int(split.calibration_calcium.shape[1]),
            "test_frames": int(split.test_calcium.shape[1]),
            "train_boundary_frame": int(split.calibration_boundary_frame),
            "test_boundary_frame": int(split.boundary_frame),
            "rate_hz": float(recording["dt_s"] ** -1),
            "dt_s": float(recording["dt_s"]),
            "train_occurrences": int(train_z.shape[0]),
            "test_occurrences": int(test_z.shape[0]),
        },
        "projection": {
            "implementation": "tderica._tde.delayembed + tderica._project.project",
            "window_rule": "forward E[t,p,n]=X[t+p,n]",
            "flatten_rule": "C-order delay-major (delay,channel)",
            "rank": projection_diagnostics["rank"],
            "condition_basis": projection_diagnostics["condition_basis"],
            "tap_map_tderica_api_max_abs_errors": tap_errors,
            "projected_train_sha256_f_order_little_endian_float64": _sha256_array(train_z),
            "projected_test_sha256_f_order_little_endian_float64": _sha256_array(test_z),
        },
        "real_e1": e1,
        "e4_cycle_support": e4,
        "exact_gaussian_risks": gaussian,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "report": str(args.output),
        "raw_match_status": report["source"]["current_raw_match_status"],
        "e1_future_gains": {
            horizon: values["relative_gain"]["future"]
            for horizon, values in e1["per_horizon"].items()
        },
        "e4_status": e4["status"],
        "gaussian_checks_pass": gaussian["all_checks_pass"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

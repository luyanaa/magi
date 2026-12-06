#!/usr/bin/env python3
"""A4 P1: delay-window overlap, shift closure, and finite-past risk.

This run uses only the legacy G3 train/calibration raw-frame intervals for
subjects 14/15 and the frozen non-target TDE-RICA projection. The G3-E unlocked
confirmation set is not an input. Source arrays are memory-mapped and only the
permitted raw-frame slices are materialized.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_unified"
DEFAULT_PROTOCOL = ROOT / "results" / "blocker_b" / "a4_p1_protocol.json"
DEFAULT_BASIS = ROOT / "results" / "blocker_b" / "g3" / "basis_tderica_train_only.npz"
DEFAULT_G3_DATA = ROOT / "results" / "blocker_b" / "g3" / "data"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "a4_p1_overlap_closure.json"
SAMPLES = ("toyoshima_salt__14", "toyoshima_salt__15")
HORIZONS = ((2.0, 8), (5.0, 20), (10.0, 41), (20.0, 81))
HISTORY_DEPTHS = (0, 1, 8, 32, 80)
WIDTHS = (75, 150, 300)
RIDGE_GRID = (1e-6, 1e-4, 1e-2, 1e-1, 1.0)


def _load_transfer_module():
    """Load the pure transfer module without importing diagnostics.__init__ (torch)."""
    module_name = "_magi_a4_toyoshima_transfer"
    if module_name in sys.modules:
        return sys.modules[module_name]
    source = ROOT / "diagnostics" / "toyoshima_transfer.py"
    spec = importlib.util.spec_from_file_location(module_name, source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load transfer primitives from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _window_view(calcium: np.ndarray, width: int) -> np.ndarray:
    """(occurrence, delay-major, channel) view matching project_delay_windows."""
    selected = np.asarray(calcium, dtype=np.float64).T
    if selected.ndim != 2 or selected.shape[0] < width:
        raise ValueError("calcium segment is too short for embedding width")
    return np.lib.stride_tricks.sliding_window_view(
        selected, width, axis=0
    ).transpose(0, 2, 1)


def _project_width(transfer: Any, calcium: np.ndarray, shared_names: tuple[str, ...],
                   projection: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray,
                                                               np.ndarray]:
    """Project a tap-truncated width on endpoints aligned to the 300-frame state."""
    full_width = int(projection.shape[0] // len(shared_names))
    if width < 1 or width > full_width:
        raise ValueError("tap-support width must be within the frozen projection width")
    blocks = projection.reshape(full_width, len(shared_names), projection.shape[1])
    width_projection = np.ascontiguousarray(blocks[-width:]).reshape(
        width * len(shared_names), projection.shape[1]
    )
    # Cropping the oldest raw frames preserves the right edge of every 300-frame
    # occurrence, so all tap ablations share exactly the same occurrence times.
    aligned_calcium = calcium[:, full_width - width:]
    z = transfer.project_delay_windows(
        aligned_calcium, shared_names, shared_names, width_projection,
        embed_width=width,
    )
    windows = _window_view(aligned_calcium, width)
    if z.shape[0] != windows.shape[0]:
        raise RuntimeError("projected states and aligned raw windows disagree")
    return z, windows, blocks[-width:]


def _components(windows: np.ndarray, blocks: np.ndarray, origins: np.ndarray,
                horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Split target projection taps at the current window's right edge."""
    width = int(blocks.shape[0])
    target_windows = windows[origins + horizon]
    known_taps = max(width - horizon, 0)
    output_dim = int(blocks.shape[2])
    known = np.zeros((len(origins), output_dim), dtype=np.float64)
    future = np.zeros_like(known)
    if known_taps:
        known = np.einsum(
            "ndc,dck->nk", target_windows[:, :known_taps], blocks[:known_taps],
            optimize=True,
        )
    if known_taps < width:
        future = np.einsum(
            "ndc,dck->nk", target_windows[:, known_taps:], blocks[known_taps:],
            optimize=True,
        )
    return known, future


def _covariance_summary(known: np.ndarray, new: np.ndarray,
                        target: np.ndarray, include_matrices: bool) -> dict[str, Any]:
    if len(known) < 2:
        raise ValueError("at least two origins are required for covariance summaries")
    kc = known - known.mean(axis=0)
    nc = new - new.mean(axis=0)
    tc = target - target.mean(axis=0)
    denominator = len(known) - 1
    cov_k = kc.T @ kc / denominator
    cov_n = nc.T @ nc / denominator
    cov_kn = kc.T @ nc / denominator
    cov_target = tc.T @ tc / denominator
    reconstructed = cov_k + cov_n + cov_kn + cov_kn.T
    result: dict[str, Any] = {
        "n_origins": int(len(known)),
        "known_mean": known.mean(axis=0).tolist(),
        "new_mean": new.mean(axis=0).tolist(),
        "trace_cov_known": float(np.trace(cov_k)),
        "trace_cov_new": float(np.trace(cov_n)),
        "twice_trace_cross_covariance": float(2.0 * np.trace(cov_kn)),
        "trace_cov_total": float(np.trace(cov_target)),
        "known_trace_over_total_trace_not_additive_share": float(
            np.trace(cov_k) / max(float(np.trace(cov_target)), np.finfo(float).tiny)
        ),
        "max_abs_covariance_additivity_error": float(
            np.max(np.abs(reconstructed - cov_target))
        ),
        "per_component_variance_known": np.diag(cov_k).tolist(),
        "per_component_variance_new": np.diag(cov_n).tolist(),
        "per_component_twice_cross_covariance": (2.0 * np.diag(cov_kn)).tolist(),
    }
    if include_matrices:
        result["covariance_known"] = cov_k.tolist()
        result["covariance_new"] = cov_n.tolist()
        result["cross_covariance_known_new"] = cov_kn.tolist()
        result["covariance_total"] = cov_target.tolist()
    return result


def _shifted_projection(windows: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Compute B S H: drop the oldest sample and append a zero, before new input."""
    if blocks.shape[0] < 2:
        return np.zeros((len(windows), blocks.shape[2]), dtype=np.float64)
    return np.einsum(
        "ndc,dck->nk", windows[:, 1:], blocks[:-1], optimize=True
    )


def _trace_cov(value: np.ndarray) -> float:
    if len(value) < 2:
        return 0.0
    centered = value - value.mean(axis=0)
    return float(np.sum(centered * centered) / (len(value) - 1))


def _fit_shift_map(train: dict[str, dict[str, Any]], width: int) -> dict[str, Any]:
    x_parts = []
    y_parts = []
    training_means = {}
    for sample_id in SAMPLES:
        item = train[sample_id][width]
        z = item["z"]
        shifted = item["shifted"]
        mean_z = z.mean(axis=0)
        mean_shifted = shifted.mean(axis=0)
        training_means[sample_id] = (mean_z, mean_shifted)
        x_parts.append(z - mean_z)
        y_parts.append(shifted - mean_shifted)
    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    coefficients, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    a_matrix = coefficients.T
    diagnostics = {
        "A": a_matrix.tolist(),
        "training_design_rank": int(rank),
        "training_design_condition_number": (
            float(singular[0] / singular[-1])
            if singular.size and singular[-1] > 0 else None
        ),
        "centering": "per-subject training means; one common A fitted to both subjects",
        "per_subject": {},
    }
    for sample_id in SAMPLES:
        item = train[sample_id][width]
        mean_z, mean_shifted = training_means[sample_id]
        residual = (item["shifted"] - mean_shifted) - (
            item["z"] - mean_z
        ) @ a_matrix.T
        shifted_centered = item["shifted"] - mean_shifted
        trace_residual = _trace_cov(residual)
        trace_shifted = _trace_cov(shifted_centered)
        diagnostics["per_subject"][sample_id] = {
            "train": {
                "n_windows": int(len(residual)),
                "trace_covariance_residual": trace_residual,
                "trace_covariance_shift_target": trace_shifted,
                "normalized_weighted_defect": float(
                    trace_residual / max(trace_shifted, np.finfo(float).tiny)
                ),
            }
        }
    return {"matrix": a_matrix, "means": training_means, "report": diagnostics}


def _add_calibration_shift_report(fit: dict[str, Any],
                                  calibration: dict[str, dict[str, Any]],
                                  width: int) -> None:
    a_matrix = fit["matrix"]
    for sample_id in SAMPLES:
        item = calibration[sample_id][width]
        mean_z, mean_shifted = fit["means"][sample_id]
        residual = (item["shifted"] - mean_shifted) - (
            item["z"] - mean_z
        ) @ a_matrix.T
        shifted_centered = item["shifted"] - mean_shifted
        trace_residual = _trace_cov(residual)
        trace_shifted = _trace_cov(shifted_centered)
        fit["report"]["per_subject"][sample_id]["calibration"] = {
            "n_windows": int(len(residual)),
            "trace_covariance_residual": trace_residual,
            "trace_covariance_shift_target": trace_shifted,
            "normalized_weighted_defect": float(
                trace_residual / max(trace_shifted, np.finfo(float).tiny)
            ),
        }


def _design(z: np.ndarray, stimulus: np.ndarray, origins: np.ndarray,
            horizon: int, history_depth: int, width: int,
            transfer: Any) -> tuple[np.ndarray, np.ndarray]:
    parts = [z[origins]]
    if history_depth:
        history = np.stack(
            [z[origins - back] for back in range(1, history_depth + 1)], axis=1
        ).reshape(len(origins), -1)
        parts.append(history)
    endpoint = origins + width - 1
    controls = transfer._sample_control_path(
        stimulus, endpoint, horizon, 5
    )
    parts.append(controls)
    return np.concatenate(parts, axis=1), controls


def _standardize(x: np.ndarray, mean: np.ndarray | None = None,
                 scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mean is None:
        mean = x.mean(axis=0)
    if scale is None:
        scale = x.std(axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    return (x - mean) / scale, mean, scale


def _ridge_predict(x_train: np.ndarray, y_train: np.ndarray,
                   x_target: np.ndarray, alpha: float) -> tuple[np.ndarray, dict[str, Any]]:
    x_scaled, x_mean, x_scale = _standardize(x_train)
    y_mean = y_train.mean(axis=0)
    y_centered = y_train - y_mean
    gram = x_scaled.T @ x_scaled / len(x_scaled)
    cross = x_scaled.T @ y_centered / len(x_scaled)
    gram.flat[:: gram.shape[0] + 1] += alpha
    beta = np.linalg.solve(gram, cross)
    x_target_scaled, _, _ = _standardize(x_target, x_mean, x_scale)
    prediction = x_target_scaled @ beta + y_mean
    return prediction, {"x_mean": x_mean, "x_scale": x_scale, "y_mean": y_mean,
                        "beta": beta}


def _select_alpha(x: np.ndarray, y: np.ndarray, fit_count: int,
                  embargo: int) -> tuple[float, dict[str, float]]:
    if fit_count < 100 or fit_count + embargo >= len(x) - 30:
        raise ValueError("insufficient purged train-validation rows")
    x_fit = x[:fit_count]
    x_validation = x[fit_count + embargo:]
    y_fit = y[:fit_count]
    y_validation = y[fit_count + embargo:]
    x_scaled, x_mean, x_scale = _standardize(x_fit)
    x_validation_scaled, _, _ = _standardize(x_validation, x_mean, x_scale)
    y_mean = y_fit.mean(axis=0)
    y_centered = y_fit - y_mean
    y_scale = np.maximum(y_fit.std(axis=0), np.finfo(float).eps)
    gram = x_scaled.T @ x_scaled / len(x_scaled)
    cross = x_scaled.T @ y_centered / len(x_scaled)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    projected_cross = eigenvectors.T @ cross
    scores = {}
    for alpha in RIDGE_GRID:
        beta = eigenvectors @ (
            projected_cross / (eigenvalues[:, None] + alpha)
        )
        prediction = x_validation_scaled @ beta + y_mean
        scores[str(alpha)] = float(
            np.mean(((prediction - y_validation) / y_scale) ** 2)
        )
    best_alpha = min(RIDGE_GRID, key=lambda alpha: (scores[str(alpha)], alpha))
    return float(best_alpha), scores


def _tune_alpha(z: np.ndarray, stimulus: np.ndarray, horizon: int,
                history_depth: int, width: int,
                transfer: Any) -> tuple[float, dict[str, float]]:
    # Use a common origin set for all p so the calibration-risk contrasts are paired.
    origins = np.arange(max(HISTORY_DEPTHS), len(z) - horizon, dtype=np.int64)
    x, _ = _design(z, stimulus, origins, horizon, history_depth, width, transfer)
    y = z[origins + horizon]
    fit_count = int(0.60 * len(origins))
    embargo = width + history_depth + horizon
    return _select_alpha(x, y, fit_count, embargo)

def _prediction_risk(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.sum((prediction - target) ** 2, axis=1)))


def _per_trial_risk(errors: np.ndarray, trial_ids: np.ndarray) -> dict[str, float]:
    result = {}
    for trial_id in np.unique(trial_ids):
        selected = trial_ids == trial_id
        result[str(int(trial_id))] = float(
            np.mean(np.sum(errors[selected] ** 2, axis=1))
        )
    return result


def _fit_finite_past(train_item: dict[str, Any], calibration_item: dict[str, Any],
                     width: int, horizons: tuple[tuple[float, int], ...],
                     transfer: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    common_origin_start = max(HISTORY_DEPTHS)
    for requested_s, horizon in horizons:
        horizon_result = {"lag_frames": horizon, "history_depths": {},
                          "known_plus_control_only": None}
        components_by_split = {}
        for split_name, item in (("train", train_item),
                                 ("calibration", calibration_item)):
            origins = np.arange(
                common_origin_start, len(item["z"]) - horizon, dtype=np.int64
            )
            known, new = _components(
                item["width_data"][width]["windows"],
                item["width_data"][width]["blocks"], origins, horizon
            )
            target = item["width_data"][width]["z"][origins + horizon]
            if not np.allclose(target, known + new, rtol=1e-11, atol=1e-11):
                raise AssertionError("primary component targets do not reconstruct Z")
            components_by_split[split_name] = (origins, known, new, target)

        for history_depth in HISTORY_DEPTHS:
            split_data = {}
            for split_name, item in (("train", train_item),
                                     ("calibration", calibration_item)):
                origins, known, new, target = components_by_split[split_name]
                x, _ = _design(
                    item["width_data"][width]["z"], item["stimulus"], origins, horizon,
                    history_depth, width, transfer,
                )
                split_data[split_name] = (origins, x, known, new, target)
            train_origins, x_train, known_train, new_train, target_train = (
                split_data["train"]
            )
            cal_origins, x_cal, known_cal, new_cal, target_cal = (
                split_data["calibration"]
            )
            alpha, validation_scores = _tune_alpha(
                train_item["width_data"][width]["z"], train_item["stimulus"], horizon,
                history_depth, width, transfer,
            )
            train_targets = np.concatenate(
                [target_train, known_train, new_train], axis=1
            )
            prediction, _ = _ridge_predict(x_train, train_targets, x_cal, alpha)
            output_dim = target_train.shape[1]
            pred_full = prediction[:, :output_dim]
            pred_known = prediction[:, output_dim:2 * output_dim]
            pred_new = prediction[:, 2 * output_dim:]
            if not np.allclose(
                pred_full, pred_known + pred_new, rtol=1e-9, atol=1e-10
            ):
                raise AssertionError("linear fitted component predictions lost additivity")
            err_full = pred_full - target_cal
            err_known = pred_known - known_cal
            err_new = pred_new - new_cal
            risk_full = _prediction_risk(pred_full, target_cal)
            risk_known = _prediction_risk(pred_known, known_cal)
            risk_new = _prediction_risk(pred_new, new_cal)
            cross = float(np.mean(np.sum(err_known * err_new, axis=1)))
            risk_error = abs(risk_full - (risk_known + risk_new + 2.0 * cross))
            trial_ids = transfer._trial_ids_for_frames(
                cal_origins + width - 1, calibration_item["trials"]
            )
            horizon_result["history_depths"][str(history_depth)] = {
                "alpha": alpha,
                "train_rows": int(len(train_origins)),
                "calibration_rows": int(len(cal_origins)),
                "purged_validation_normalized_mse_by_alpha": validation_scores,
                "calibration_squared_risk_total": risk_full,
                "calibration_squared_risk_known_component": risk_known,
                "calibration_squared_risk_new_component": risk_new,
                "twice_error_cross_term": 2.0 * cross,
                "risk_additivity_error": risk_error,
                "calibration_risk_by_trial_total": _per_trial_risk(
                    err_full, trial_ids
                ),
                "calibration_risk_by_trial_new_component": _per_trial_risk(
                    err_new, trial_ids
                ),
                "calibration_risk_gain_vs_current_only_total": None,
                "calibration_risk_gain_vs_current_only_new_component": None,
            }

        baseline = horizon_result["history_depths"]["0"]
        for history_depth in HISTORY_DEPTHS[1:]:
            entry = horizon_result["history_depths"][str(history_depth)]
            entry["calibration_risk_gain_vs_current_only_total"] = (
                baseline["calibration_squared_risk_total"]
                - entry["calibration_squared_risk_total"]
            )
            entry["calibration_risk_gain_vs_current_only_new_component"] = (
                baseline["calibration_squared_risk_new_component"]
                - entry["calibration_squared_risk_new_component"]
            )

        # Exact observed history plus a train-fitted stimulus-only estimate of
        # the future contribution; this is an availability reference, not a
        # state-only predictor comparison.
        origins_train, known_train, new_train, _ = components_by_split["train"]
        origins_cal, known_cal, new_cal, _ = components_by_split["calibration"]
        controls_train = transfer._sample_control_path(
            train_item["stimulus"], origins_train + width - 1, horizon, 5
        )
        controls_cal = transfer._sample_control_path(
            calibration_item["stimulus"], origins_cal + width - 1, horizon, 5
        )
        alpha_u, validation_scores_u = _select_alpha(
            controls_train, new_train, int(0.60 * len(new_train)), width + horizon
        )
        pred_new_u, _ = _ridge_predict(
            controls_train, new_train, controls_cal, alpha_u
        )
        known_reference_prediction = known_cal + pred_new_u
        risk_reference = _prediction_risk(
            known_reference_prediction, known_cal + new_cal
        )
        horizon_result["known_plus_control_only"] = {
            "alpha": alpha_u,
            "train_rows": int(len(origins_train)),
            "calibration_rows": int(len(origins_cal)),
            "purged_validation_normalized_mse_by_alpha": validation_scores_u,
            "calibration_squared_risk_total": risk_reference,
            "interpretation": (
                "exact known delay contribution plus stimulus-only new-component "
                "conditional mean; not a fair state-only generator"
            ),
        }
        result[str(requested_s)] = horizon_result
    return result


def _load_split(transfer: Any, data_root: Path, rows: dict[str, dict[str, str]],
                sample_id: str, split_name: str, basis: dict[str, Any]) -> dict[str, Any]:
    archive_path = DEFAULT_G3_DATA / split_name / f"{sample_id}.npz"
    with np.load(archive_path, allow_pickle=False) as saved:
        start = int(saved["raw_start_frame"])
        end = int(saved["raw_end_frame"])
        expected_z = np.asarray(saved["z"], dtype=np.float64)
        expected_stimulus = np.asarray(saved["stimulus"], dtype=np.float64).reshape(-1)
        trials = tuple(tuple(map(int, pair)) for pair in saved["trial_intervals"])
        dt_s = float(saved["dt_s"])
        if int(saved["embed_width_frames"]) != 300:
            raise ValueError("legacy G3 split embedding width changed")

    if split_name == "train" and (start, end) != (0, 2916):
        raise ValueError(f"unexpected train slice for {sample_id}: {(start, end)}")
    if split_name == "calibration" and (start, end) != (2916, 3645):
        raise ValueError(f"unexpected calibration slice for {sample_id}: {(start, end)}")
    if end > 3645:
        raise RuntimeError("refusing to materialize any test neural frames")

    row = rows[sample_id]
    expected_subject = {
        "toyoshima_salt__14": "toyoshima_salt::14",
        "toyoshima_salt__15": "toyoshima_salt::15",
    }[sample_id]
    if row.get("subject") != expected_subject:
        raise ValueError(f"unexpected biological subject for {sample_id}")
    names = tuple(
        line.strip() for line in (data_root / row["calcium_ids_file"]).resolve()
        .read_text(encoding="utf-8").splitlines() if line.strip()
    )
    raw_map = np.load(
        (data_root / row["calcium_file"]).resolve(), mmap_mode="r", allow_pickle=False
    )
    if raw_map.ndim != 2 or raw_map.shape[0] != len(names) or end > raw_map.shape[1]:
        raise ValueError(f"unexpected source calcium layout or bounds for {sample_id}")
    shared = basis["shared_names"]
    if not set(shared).issubset(names):
        raise ValueError(f"frozen projection channels missing from {sample_id}")
    channel_indices = np.fromiter((names.index(name) for name in shared), dtype=np.int64)
    calcium = np.asarray(raw_map[channel_indices, start:end], dtype=np.float64)

    stimulus_map = np.load(
        (data_root / row["stimulus_file"]).resolve(), mmap_mode="r", allow_pickle=False
    )
    if stimulus_map.ndim == 2 and stimulus_map.shape[0] == 1:
        stimulus = np.asarray(stimulus_map[0, start:end], dtype=np.float64)
    elif stimulus_map.ndim == 1:
        stimulus = np.asarray(stimulus_map[start:end], dtype=np.float64)
    else:
        raise ValueError(f"unexpected scalar stimulus layout for {sample_id}")
    if not np.array_equal(stimulus, expected_stimulus):
        raise ValueError(f"source stimulus slice differs from frozen {split_name} slice")

    z = transfer.project_delay_windows(
        calcium, shared, shared, basis["projection"], embed_width=300
    )
    if z.shape != expected_z.shape or not np.allclose(z, expected_z, rtol=0.0, atol=1e-12):
        raise ValueError(f"frozen projection does not reconstruct saved {split_name} states")

    width_data = {}
    for width in WIDTHS:
        z_width, windows, blocks = _project_width(
            transfer, calcium, shared, basis["projection"], width
        )
        if z_width.shape != z.shape:
            raise RuntimeError("tap-support ablation changed right-edge alignment")
        shifted = _shifted_projection(windows, blocks)
        width_data[width] = {"z": z_width, "windows": windows,
                             "blocks": blocks, "shifted": shifted}
    return {
        "sample_id": sample_id,
        "subject": row["subject"],
        "split": split_name,
        "raw_frame_interval_half_open": [start, end],
        "dt_s": dt_s,
        "calcium": calcium,
        "stimulus": stimulus,
        "trials": trials,
        "z": z,
        "width_data": width_data,
        "saved_projection_max_abs_error": float(np.max(np.abs(z - expected_z))),
        "source_calcium_path": row["calcium_file"],
        "materialized_source_frames": int(end - start),
    }


def run_analysis(data_root: Path, protocol_path: Path, basis_path: Path,
                 output_path: Path) -> dict[str, Any]:
    transfer = _load_transfer_module()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_before_run":
        raise ValueError("A4 protocol must remain frozen_before_run")
    if tuple(protocol["data_scope"]["sample_ids"]) != SAMPLES:
        raise ValueError("frozen sample scope differs from the runner")
    if tuple(protocol["frozen_projection"]["projection_shape"]) != (3300, 14):
        raise ValueError("frozen projection contract changed")

    if _sha256_file(basis_path) != protocol["frozen_projection"]["archive_sha256"]:
        raise ValueError("frozen basis archive SHA-256 mismatch")
    with np.load(basis_path, allow_pickle=False) as archive:
        projection = np.asarray(archive["projection"], dtype=np.float64)
        shared_names = tuple(map(str, archive["shared_channel_names"]))
        basis_names = tuple(map(str, archive["basis_names"]))
        coefficients = np.asarray(archive["coefficients"], dtype=np.float64)
    if projection.shape != (3300, 14) or len(shared_names) != 11:
        raise ValueError("unexpected frozen projection dimensions")
    if _sha256_array(projection) != protocol["frozen_projection"]["projection_sha256"]:
        raise ValueError("frozen projection array SHA-256 mismatch")
    basis_provenance = json.loads(
        (ROOT / "results" / "blocker_b" / "g3" / "basis_provenance.json")
        .read_text(encoding="utf-8")
    )
    if basis_provenance["excluded_subjects"] != ["toyoshima_salt::14", "toyoshima_salt::15"]:
        raise ValueError("frozen basis no longer excludes both analysis subjects")
    if tuple(basis_provenance["shared_projection_channel_names"]) != shared_names:
        raise ValueError("basis channel names differ from frozen provenance")

    data_root = data_root.resolve()
    with (data_root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    if any(sample_id not in rows for sample_id in SAMPLES):
        raise ValueError("development sample missing from source manifest")

    datasets: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "calibration": {}}
    access_log = []
    for sample_id in SAMPLES:
        for split_name in ("train", "calibration"):
            item = _load_split(transfer, data_root, rows, sample_id, split_name,
                               {"projection": projection, "shared_names": shared_names})
            datasets[split_name][sample_id] = item
            access_log.append({
                "sample_id": sample_id,
                "split": split_name,
                "source_calcium_path": item["source_calcium_path"],
                "materialized_raw_frame_interval_half_open": item["raw_frame_interval_half_open"],
                "materialized_shared_channels": len(shared_names),
                "materialized_frame_count": item["materialized_source_frames"],
                "test_frames_materialized": False,
                "projection_reconstruction_max_abs_error": item["saved_projection_max_abs_error"],
            })

    # Analyze the same set of target origins for variance/covariance summaries
    # at each tap-support width; no future values are predictors.
    overlap_results: dict[str, Any] = {}
    for split_name in ("train", "calibration"):
        overlap_results[split_name] = {}
        for sample_id in SAMPLES:
            item = datasets[split_name][sample_id]
            by_width = {}
            for width in WIDTHS:
                z = item["width_data"][width]["z"]
                width_report = {}
                for requested_s, horizon in HORIZONS:
                    origins = np.arange(max(HISTORY_DEPTHS), len(z) - horizon,
                                        dtype=np.int64)
                    known, new = _components(
                        item["width_data"][width]["windows"],
                        item["width_data"][width]["blocks"], origins, horizon
                    )
                    target = z[origins + horizon]
                    reconstructed = known + new
                    max_error = float(np.max(np.abs(target - reconstructed)))
                    if max_error > 1e-10:
                        raise AssertionError(
                            f"component split failed at width={width}, h={horizon}"
                        )
                    summary = _covariance_summary(
                        known, new, target, include_matrices=(width == 300)
                    )
                    summary.update({
                        "requested_horizon_seconds": requested_s,
                        "actual_horizon_seconds": horizon * item["dt_s"],
                        "lag_frames": horizon,
                        "embedding_width_frames": width,
                        "overlap_frames": max(width - horizon, 0),
                        "overlap_fraction": max(width - horizon, 0) / width,
                        "max_abs_target_reconstruction_error": max_error,
                    })
                    width_report[str(requested_s)] = summary
                by_width[str(width)] = width_report
            overlap_results[split_name][sample_id] = by_width

    # One common shift map per tap width, fit on training windows and evaluated
    # on calibration windows. Subject-specific centering preserves the common
    # coordinate axes while avoiding a between-subject mean term in Sigma_H.
    shift_reports = {}
    train_width_data = {
        sample_id: datasets["train"][sample_id]["width_data"] for sample_id in SAMPLES
    }
    calibration_width_data = {
        sample_id: datasets["calibration"][sample_id]["width_data"] for sample_id in SAMPLES
    }
    for width in WIDTHS:
        fitted = _fit_shift_map(train_width_data, width)
        _add_calibration_shift_report(fitted, calibration_width_data, width)
        shift_reports[str(width)] = fitted["report"]

    # Gaussian-linear finite-past risk for the primary frozen 300-frame state.
    finite_past = {}
    for sample_id in SAMPLES:
        finite_past[sample_id] = _fit_finite_past(
            datasets["train"][sample_id], datasets["calibration"][sample_id],
            300, HORIZONS, transfer,
        )

    tap_blocks = projection.reshape(300, len(shared_names), 14)
    tap_energy_by_age = np.sum(tap_blocks[::-1] ** 2, axis=(1, 2))
    report = {
        "schema": "magi_a4_delay_overlap_result_v1",
        "status": "completed_development_only",
        "protocol_sha256": _sha256_file(protocol_path),
        "frozen_basis_archive_sha256": _sha256_file(basis_path),
        "frozen_projection_array_sha256": _sha256_array(projection),
        "basis_coefficient_tensor_shape": list(coefficients.shape),
        "basis_names": list(basis_names),
        "shared_projection_channel_names": list(shared_names),
        "source_manifest_sha256": _sha256_file(data_root / "manifest.csv"),
        "g3_protocol_sha256": _sha256_file(ROOT / "results" / "blocker_b" / "g3" / "protocol.json"),
        "biological_n": 2,
        "sample_ids": list(SAMPLES),
        "inferential_scope": "Exploratory train/calibration development analysis only; no confirmatory or population inference at biological n=2.",
        "data_access": {
            "source_origin": "cleandata_smoothened2 supplied preprocessed values; upstream acquisition preprocessing unresolved",
            "access_log": access_log,
            "test_neural_frames_materialized": False,
            "g3_e_confirmation_arrays_loaded": False,
            "g3_e_confirmation_metrics_used": False,
            "g3_test_npz_loaded": False,
            "only_train_and_calibration_raw_slices_loaded": True,
        },
        "horizons": [
            {"requested_seconds": requested_s,
             "lag_frames": horizon,
             "actual_seconds_by_sample": {
                 sid: horizon * datasets["train"][sid]["dt_s"] for sid in SAMPLES
             },
             "full_width_overlap_frames": 300 - horizon,
             "full_width_overlap_fraction": (300 - horizon) / 300}
            for requested_s, horizon in HORIZONS
        ],
        "coefficient_tap_energy": {
            "lag_age_frames_zero_is_newest": tap_energy_by_age.tolist(),
            "fraction_by_lag_age": (tap_energy_by_age / tap_energy_by_age.sum()).tolist(),
            "warning": "Coefficient energy is not an empirical variance or prediction-risk share; use the data-weighted component covariance results.",
        },
        "component_covariance": overlap_results,
        "weighted_shift_closure": shift_reports,
        "finite_past_gaussian_linear_risk": finite_past,
        "estimator_limits": {
            "conditional_mean": "Ridge-regularized Gaussian-linear conditional-mean reference; not a known-distribution population oracle.",
            "regularization": {
                "grid": list(RIDGE_GRID),
                "selection": "per subject, horizon, and history depth using only a purged chronological train-validation block; input standardization fitted within train; final risk evaluated on calibration.",
                "purge_frames": "embedding width + history depth + forecast horizon",
            },
            "risk": "Sum of squared errors across 14 coordinates, averaged over calibration origins; per-trial descriptive breakdown also reported.",
            "uncertainty": "No p-values; origins overlap heavily and biological n is two.",
            "width_sensitivity": "75/150/300 are nested newest-tap truncations of the frozen 300-frame projector, not refitted TDE-RICA bases.",
        },
        "decision_guardrail": "Descriptive evidence about delay overlap and projected shift closure only; does not reopen G3-E confirmatory endpoints or authorize G4.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--basis", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_analysis(args.data_root, args.protocol, args.basis, args.output)
    print(json.dumps({
        "status": report["status"],
        "biological_n": report["biological_n"],
        "sample_ids": report["sample_ids"],
        "test_neural_frames_materialized": report["data_access"]["test_neural_frames_materialized"],
        "output": str(args.output),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

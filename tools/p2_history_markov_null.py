#!/usr/bin/env python3
"""P2-B: finite-past risk versus a projected raw-space Markov null."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import a4_delay_overlap as a4  # noqa: E402

DEFAULT_DATA_ROOT = ROOT.parent / "data_ladder" / "c_elegans_unified"
DEFAULT_PROTOCOL = ROOT / "results" / "blocker_b" / "p2_b_protocol.json"
DEFAULT_BASIS = ROOT / "results" / "blocker_b" / "g3" / "basis_tderica_train_only.npz"
DEFAULT_OUTPUT = ROOT / "results" / "blocker_b" / "p2_b_history_markov_null.json"
SAMPLES = ("toyoshima_salt__14", "toyoshima_salt__15")
WIDTH = 300
DIMENSION = 14
FROZEN_BASIS_ARCHIVE_SHA256 = "51127d8735b5552526b79bc7eb876f8a43b352a752c3279724292d0ea1852db1"
FROZEN_PROJECTION_ARRAY_SHA256 = "9bc85a7dd5b3927a4c34afe0f3e0f3ac89f433659e47ed93b5ca5e7f3856e1b3"

HISTORY_ORDERS = (0, 1, 4, 8, 16, 32)
HORIZONS = ((2.0, 8), (5.0, 20), (10.0, 41), (20.0, 81))


def _validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("status") != "frozen_before_new_fit":
        raise ValueError("P2-B protocol must be frozen before new fits")
    source = protocol["source_and_projection"]
    if tuple(source["sample_ids"]) != SAMPLES:
        raise ValueError("P2-B sample scope differs from the runner")
    if tuple(source["train_frames_half_open"]) != (0, 2916):
        raise ValueError("P2-B train interval differs from the frozen scope")
    if tuple(source["calibration_frames_half_open"]) != (2916, 3645):
        raise ValueError("P2-B calibration interval differs from the frozen scope")
    if tuple(source["forbidden_test_frames_half_open"]) != (3645, 6000):
        raise ValueError("P2-B test boundary differs from the frozen scope")
    if (int(source["embedding_width_frames"]) != WIDTH
            or int(source["shared_channels"]) != 11
            or source["projection_refit"] is not False
            or source["basis_archive_sha256"] != FROZEN_BASIS_ARCHIVE_SHA256
            or source["projection_array_sha256"] != FROZEN_PROJECTION_ARRAY_SHA256):
        raise ValueError("P2-B projection contract changed")

    estimands = protocol["prediction_estimands"]
    orders = tuple(map(int, estimands["history_orders_occurrences"]))
    horizons = tuple(
        (float(entry["requested_seconds"]), int(entry["lag_frames"]))
        for entry in estimands["horizons"]
    )
    ridge_grid = tuple(map(float, estimands["regularization"]["ridge_grid"]))
    if orders != HISTORY_ORDERS:
        raise ValueError("P2-B history order contract changed")
    if horizons != HORIZONS:
        raise ValueError("P2-B horizon contract changed")
    if ridge_grid != tuple(a4.RIDGE_GRID):
        raise ValueError("P2-B ridge grid differs from A4 reference")
    if int(estimands["common_origin_start"]) != max(HISTORY_ORDERS):
        raise ValueError("P2-B common-origin start must equal maximum history order")

    null_config = protocol["projected_markov_null"]
    expected_null = {
        "ridge_scale": 0.000001,
        "stability_radius_ceiling": 0.999,
        "burn_in_frames": 5000,
        "draws": 32,
        "seed_base": 20261012,
        "seed_stride": 7919,
        "subject_seed_stride": 104729,
        "simulated_frames": 3645,
    }
    if any(null_config.get(key) != value for key, value in expected_null.items()):
        raise ValueError("P2-B projected-Markov null configuration changed")


def _fit_var1(calcium: np.ndarray, ridge_scale: float,
              stability_ceiling: float) -> dict[str, Any]:
    """Fit a centered affine raw-space VAR(1) to one permitted train segment."""
    if calcium.ndim != 2 or calcium.shape[1] < 3:
        raise ValueError("VAR(1) fit requires channels by at least three frames")
    if not 0.0 < stability_ceiling < 1.0:
        raise ValueError("stability ceiling must lie strictly inside the unit circle")
    mean = calcium.mean(axis=1, keepdims=True)
    x0 = calcium[:, :-1] - mean
    x1 = calcium[:, 1:] - mean
    n = x0.shape[1]
    channels = x0.shape[0]
    c0 = x0 @ x0.T / n
    c1 = x1 @ x0.T / n
    scale = float(np.trace(c0)) / channels
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("VAR(1) train covariance has no positive scale")
    operator = c1 @ np.linalg.solve(c0 + ridge_scale * scale * np.eye(channels),
                                    np.eye(channels))
    rho_before = float(np.max(np.abs(np.linalg.eigvals(operator))))
    shrink = stability_ceiling / rho_before if rho_before >= 1.0 else 1.0
    if shrink < 1.0:
        operator = operator * shrink
    residual = x1 - operator @ x0
    covariance = residual @ residual.T / n
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tolerance = 1e-10 * max(float(np.trace(covariance)), 1.0)
    if float(eigenvalues.min()) < -tolerance:
        raise ValueError("VAR(1) innovation covariance is not positive semidefinite")
    covariance = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
    return {
        "mean": mean[:, 0],
        "operator": operator,
        "innovation_covariance": covariance,
        "spectral_radius_before_stabilization": rho_before,
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(operator)))),
        "stability_shrink_factor": float(shrink),
        "innovation_trace": float(np.trace(covariance)),
        "fit_transition_count": int(n),
    }

def _var1_summary(model: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in model.items()
        if key not in ("operator", "innovation_covariance")
    }


def _simulate_var1(model: dict[str, Any], frames: int, seed: int,
                   burn_in: int) -> np.ndarray:
    """Draw an affine Gaussian VAR(1) trajectory after a fixed burn-in."""
    operator = model["operator"]
    covariance = model["innovation_covariance"]
    mean = model["mean"]
    channels = len(mean)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    rng = np.random.default_rng(seed)
    state = rng.standard_normal(channels)
    result = np.empty((channels, frames), dtype=np.float64)
    for step in range(frames + burn_in):
        state = operator @ state + factor @ rng.standard_normal(channels)
        if step >= burn_in:
            result[:, step - burn_in] = mean + state
    return result


def _mean_lag1_autocorrelation(calcium: np.ndarray) -> float:
    centered = calcium - calcium.mean(axis=1, keepdims=True)
    denominator = np.sum(centered * centered, axis=1)
    values = np.sum(centered[:, 1:] * centered[:, :-1], axis=1) / np.maximum(
        denominator, np.finfo(np.float64).tiny
    )
    return float(values.mean())


def _project_segment(transfer: Any, calcium: np.ndarray, stimulus: np.ndarray,
                     trials: tuple[tuple[int, int], ...], projection: np.ndarray,
                     shared_names: tuple[str, ...], dt_s: float) -> dict[str, Any]:
    z, windows, blocks = a4._project_width(
        transfer, calcium, shared_names, projection, WIDTH
    )
    return {
        "calcium": calcium,
        "stimulus": stimulus,
        "trials": trials,
        "dt_s": float(dt_s),
        "width_data": {
            WIDTH: {"z": z, "windows": windows, "blocks": blocks}
        },
    }


def _targets(item: dict[str, Any], horizon: int,
             max_order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    z = item["width_data"][WIDTH]["z"]
    origins = np.arange(max_order, len(z) - horizon, dtype=np.int64)
    known, new = a4._components(
        item["width_data"][WIDTH]["windows"],
        item["width_data"][WIDTH]["blocks"], origins, horizon
    )
    total = z[origins + horizon]
    error = float(np.max(np.abs(total - known - new)))
    if error > 1e-10:
        raise AssertionError("frozen delay-tap components do not reconstruct Z target")
    return origins, total, new, error


def _design(item: dict[str, Any], origins: np.ndarray, horizon: int,
            history_order: int, transfer: Any) -> np.ndarray:
    x, _controls = a4._design(
        item["width_data"][WIDTH]["z"], item["stimulus"], origins,
        horizon, history_order, WIDTH, transfer
    )
    return x


def _tune_alpha_pair(x: np.ndarray, targets: dict[str, np.ndarray],
                     fit_count: int, embargo: int,
                     ridge_grid: tuple[float, ...]) -> dict[str, Any]:
    if fit_count < 100 or fit_count + embargo >= len(x) - 30:
        raise ValueError("insufficient purged chronological train-validation rows")
    x_fit = x[:fit_count]
    x_val = x[fit_count + embargo:]
    x_scaled, x_mean, x_scale = a4._standardize(x_fit)
    x_val_scaled, _, _ = a4._standardize(x_val, x_mean, x_scale)
    gram = x_scaled.T @ x_scaled / len(x_scaled)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    result = {}
    for name, y in targets.items():
        y_fit = y[:fit_count]
        y_val = y[fit_count + embargo:]
        y_mean = y_fit.mean(axis=0)
        y_centered = y_fit - y_mean
        y_scale = np.maximum(y_fit.std(axis=0), np.finfo(np.float64).eps)
        cross = x_scaled.T @ y_centered / len(x_scaled)
        projected_cross = eigenvectors.T @ cross
        scores = {}
        for alpha in ridge_grid:
            beta = eigenvectors @ (
                projected_cross / (eigenvalues[:, None] + alpha)
            )
            prediction = x_val_scaled @ beta + y_mean
            scores[str(alpha)] = float(
                np.mean(((prediction - y_val) / y_scale) ** 2)
            )
        selected = min(ridge_grid, key=lambda alpha: (scores[str(alpha)], alpha))
        result[name] = {"alpha": float(selected), "scores": scores}
    result["fit_rows"] = int(fit_count)
    result["purged_rows"] = int(embargo)
    result["validation_rows"] = int(len(x_val))
    return result


def _predict_pair(x_train: np.ndarray, targets: dict[str, np.ndarray],
                  x_calibration: np.ndarray, alpha_by_target: dict[str, float]
                  ) -> dict[str, np.ndarray]:
    x_scaled, x_mean, x_scale = a4._standardize(x_train)
    x_cal_scaled, _, _ = a4._standardize(x_calibration, x_mean, x_scale)
    y_means = {name: y.mean(axis=0) for name, y in targets.items()}
    y_centered = np.concatenate(
        [targets[name] - y_means[name] for name in targets], axis=1
    )
    gram = x_scaled.T @ x_scaled / len(x_scaled)
    cross = x_scaled.T @ y_centered / len(x_scaled)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    projected_cross = eigenvectors.T @ cross
    predictions = {}
    column_start = 0
    for name, target in targets.items():
        column_end = column_start + target.shape[1]
        beta = eigenvectors @ (
            projected_cross[:, column_start:column_end] /
            (eigenvalues[:, None] + alpha_by_target[name])
        )
        predictions[name] = x_cal_scaled @ beta + y_means[name]
        column_start = column_end
    return predictions


def _risk(prediction: np.ndarray, target: np.ndarray,
          trial_ids: np.ndarray) -> dict[str, Any]:
    error = prediction - target
    return {
        "calibration_squared_risk": a4._prediction_risk(prediction, target),
        "risk_by_trial_descriptive": a4._per_trial_risk(error, trial_ids),
    }


def _analyze_source(train_item: dict[str, Any], calibration_item: dict[str, Any],
                    horizons: tuple[tuple[float, int], ...],
                    history_orders: tuple[int, ...], max_order: int,
                    ridge_grid: tuple[float, ...], transfer: Any
                    ) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for requested_seconds, horizon in horizons:
        train_origins, train_total, train_new, train_reconstruction_error = _targets(
            train_item, horizon, max_order
        )
        cal_origins, cal_total, cal_new, cal_reconstruction_error = _targets(
            calibration_item, horizon, max_order
        )
        fit_count = int(0.60 * len(train_origins))
        embargo = WIDTH + max_order + horizon
        trial_ids = transfer._trial_ids_for_frames(
            cal_origins + WIDTH - 1, calibration_item["trials"]
        )
        cells: dict[str, Any] = {}
        for order in history_orders:
            x_train = _design(train_item, train_origins, horizon, order, transfer)
            x_cal = _design(calibration_item, cal_origins, horizon, order, transfer)
            tuned = _tune_alpha_pair(
                x_train,
                {"total": train_total, "new": train_new},
                fit_count, embargo, ridge_grid,
            )
            alpha_by_target = {
                name: tuned[name]["alpha"] for name in ("total", "new")
            }
            predictions = _predict_pair(
                x_train,
                {"total": train_total, "new": train_new},
                x_cal, alpha_by_target,
            )
            cells[str(order)] = {
                "feature_count": int(x_train.shape[1]),
                "train_rows": int(len(train_origins)),
                "calibration_rows": int(len(cal_origins)),
                "alpha_tuning": tuned,
                "selected_alpha": alpha_by_target,
                "total_target": _risk(predictions["total"], cal_total, trial_ids),
                "new_component_target": _risk(predictions["new"], cal_new, trial_ids),
            }
        baseline = cells["0"]
        for order in history_orders[1:]:
            cell = cells[str(order)]
            cell["delta_total_vs_p0"] = (
                baseline["total_target"]["calibration_squared_risk"] -
                cell["total_target"]["calibration_squared_risk"]
            )
            cell["delta_new_vs_p0"] = (
                baseline["new_component_target"]["calibration_squared_risk"] -
                cell["new_component_target"]["calibration_squared_risk"]
            )
        result[f"{requested_seconds:g}"] = {
            "requested_horizon_seconds": requested_seconds,
            "lag_frames": horizon,
            "actual_horizon_seconds": horizon * train_item["dt_s"],
            "common_train_origins": int(len(train_origins)),
            "common_calibration_origins": int(len(cal_origins)),
            "alpha_fit_rows": fit_count,
            "alpha_purge_rows": embargo,
            "alpha_validation_rows": int(
                len(train_origins) - fit_count - embargo
            ),
            "target_decomposition_max_abs_error": max(
                train_reconstruction_error, cal_reconstruction_error
            ),
            "history_orders": cells,
        }
    return result


def _load_inputs(data_root: Path, protocol_path: Path,
                 basis_path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]],
                                             dict[str, dict[str, Any]], dict[str, Any]]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    _validate_protocol(protocol)
    source_config = protocol["source_and_projection"]
    train_interval = tuple(map(int, source_config["train_frames_half_open"]))
    calibration_interval = tuple(map(int, source_config["calibration_frames_half_open"]))
    expected_intervals = {
        "train": train_interval,
        "calibration": calibration_interval,
    }
    if a4._sha256_file(basis_path) != protocol["source_and_projection"]["basis_archive_sha256"]:
        raise ValueError("frozen basis archive SHA-256 mismatch")
    with np.load(basis_path, allow_pickle=False) as archive:
        projection = np.asarray(archive["projection"], dtype=np.float64)
        shared_names = tuple(map(str, archive["shared_channel_names"]))
        basis_names = tuple(map(str, archive["basis_names"]))
        coefficients = np.asarray(archive["coefficients"], dtype=np.float64)
    if projection.shape != (WIDTH * len(shared_names), DIMENSION):
        raise ValueError("frozen projection dimensions changed")
    if a4._sha256_array(projection) != protocol["source_and_projection"]["projection_array_sha256"]:
        raise ValueError("frozen projection array SHA-256 mismatch")
    if len(shared_names) != int(protocol["source_and_projection"]["shared_channels"]):
        raise ValueError("frozen shared-channel count changed")

    provenance_path = ROOT / "results" / "blocker_b" / "g3" / "basis_provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance["excluded_subjects"] != ["toyoshima_salt::14", "toyoshima_salt::15"]:
        raise ValueError("frozen basis no longer excludes both analysis subjects")
    if tuple(provenance["shared_projection_channel_names"]) != shared_names:
        raise ValueError("frozen basis channel order changed")

    data_root = data_root.resolve()
    with (data_root / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    transfer = a4._load_transfer_module()
    basis = {"projection": projection, "shared_names": shared_names}
    train: dict[str, dict[str, Any]] = {}
    calibration: dict[str, dict[str, Any]] = {}
    access_log = []
    for sample_id in SAMPLES:
        if sample_id not in rows:
            raise ValueError(f"P2-B sample {sample_id} missing from manifest")
        for split_name, destination in (("train", train), ("calibration", calibration)):
            item = a4._load_split(transfer, data_root, rows, sample_id, split_name, basis)
            expected_interval = expected_intervals[split_name]
            if tuple(item["raw_frame_interval_half_open"]) != expected_interval:
                raise ValueError(f"unexpected materialized interval for {sample_id}/{split_name}")
            if item["materialized_source_frames"] != expected_interval[1] - expected_interval[0]:
                raise ValueError(f"unexpected materialized frame count for {sample_id}/{split_name}")
            destination[sample_id] = item
            access_log.append({
                "sample_id": sample_id,
                "split": split_name,
                "raw_frame_interval_half_open": item["raw_frame_interval_half_open"],
                "source_calcium_path": item["source_calcium_path"],
                "materialized_frames": item["materialized_source_frames"],
                "shared_channels": len(shared_names),
                "test_frames_materialized": False,
                "projection_reconstruction_max_abs_error": item["saved_projection_max_abs_error"],
            })
    assets = {
        "transfer": transfer,
        "projection": projection,
        "shared_names": shared_names,
        "basis_names": basis_names,
        "coefficients_shape": list(coefficients.shape),
        "manifest_sha256": a4._sha256_file(data_root / "manifest.csv"),
        "basis_provenance_sha256": a4._sha256_file(provenance_path),
        "access_log": access_log,
    }
    return protocol, train, calibration, assets


def _null_summary(real: dict[str, Any], draws: list[dict[str, Any]],
                  history_orders: tuple[int, ...]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for horizon_key, real_horizon in real.items():
        summary[horizon_key] = {}
        for order in history_orders:
            if order == 0:
                continue
            key = str(order)
            total_values = np.asarray([
                draw[horizon_key]["history_orders"][key]["delta_total_vs_p0"]
                for draw in draws
            ], dtype=np.float64)
            new_values = np.asarray([
                draw[horizon_key]["history_orders"][key]["delta_new_vs_p0"]
                for draw in draws
            ], dtype=np.float64)
            real_total = float(real_horizon["history_orders"][key]["delta_total_vs_p0"])
            real_new = float(real_horizon["history_orders"][key]["delta_new_vs_p0"])
            summary[horizon_key][key] = {
                "real_delta_total": real_total,
                "real_delta_new": real_new,
                "null_delta_total_mean": float(total_values.mean()),
                "null_delta_total_median": float(np.median(total_values)),
                "null_delta_total_q10_q90": np.quantile(total_values, [0.1, 0.9]).tolist(),
                "fraction_null_total_gain_le_real": float(np.mean(total_values <= real_total)),
                "null_delta_new_mean": float(new_values.mean()),
                "null_delta_new_median": float(np.median(new_values)),
                "null_delta_new_q10_q90": np.quantile(new_values, [0.1, 0.9]).tolist(),
                "fraction_null_new_gain_le_real": float(np.mean(new_values <= real_new)),
                "null_draw_delta_total": total_values.tolist(),
                "null_draw_delta_new": new_values.tolist(),
                "interpretation": "Descriptive null-draw rank, not an animal-level p-value.",
            }
    return summary


def run_analysis(data_root: Path, protocol_path: Path, basis_path: Path,
                 output_path: Path) -> dict[str, Any]:
    protocol, train, calibration, assets = _load_inputs(
        data_root, protocol_path, basis_path
    )
    history_orders = tuple(map(int, protocol["prediction_estimands"]["history_orders_occurrences"]))
    max_order = max(history_orders)
    horizons = tuple(
        (float(entry["requested_seconds"]), int(entry["lag_frames"]))
        for entry in protocol["prediction_estimands"]["horizons"]
    )
    ridge_grid = tuple(map(float, protocol["prediction_estimands"]["regularization"]["ridge_grid"]))

    real_results = {}
    null_results = {}
    var1_reports = {}
    acf_checks = {}
    null_config = protocol["projected_markov_null"]
    draws_count = int(null_config["draws"])
    seed_base = int(null_config["seed_base"])
    seed_stride = int(null_config["seed_stride"])
    sample_stride = int(null_config["subject_seed_stride"])
    burn_in = int(null_config["burn_in_frames"])
    stability_ceiling = float(null_config["stability_radius_ceiling"])
    train_frames = int(protocol["source_and_projection"]["train_frames_half_open"][1])
    calibration_end = int(protocol["source_and_projection"]["calibration_frames_half_open"][1])
    total_frames = train_frames + (calibration_end - train_frames)

    for sample_index, sample_id in enumerate(SAMPLES):
        train_item = train[sample_id]
        calibration_item = calibration[sample_id]
        if train_item["calcium"].shape[1] != train_frames:
            raise ValueError(f"unexpected train frame count for {sample_id}")
        if calibration_item["calcium"].shape[1] != calibration_end - train_frames:
            raise ValueError(f"unexpected calibration frame count for {sample_id}")
        real_results[sample_id] = _analyze_source(
            train_item, calibration_item, horizons, history_orders, max_order,
            ridge_grid, assets["transfer"],
        )
        model = _fit_var1(
            train_item["calcium"],
            float(null_config["ridge_scale"]),
            stability_ceiling,
        )
        var1_reports[sample_id] = _var1_summary(model)
        acf_checks[sample_id] = {
            "real_train_lag1_autocorrelation_mean": _mean_lag1_autocorrelation(
                train_item["calcium"]
            ),
            "null_train_lag1_autocorrelation_mean": [],
        }
        null_draw_results = []
        subject_seed_base = seed_base + sample_stride * sample_index
        for draw_index in range(draws_count):
            seed = subject_seed_base + seed_stride * (draw_index + 1)
            synthetic = _simulate_var1(
                model, total_frames, seed, burn_in
            )
            acf_checks[sample_id]["null_train_lag1_autocorrelation_mean"].append(
                _mean_lag1_autocorrelation(synthetic[:, :train_frames])
            )
            synthetic_train = _project_segment(
                assets["transfer"], synthetic[:, :train_frames],
                train_item["stimulus"], train_item["trials"],
                assets["projection"], assets["shared_names"], train_item["dt_s"],
            )
            synthetic_calibration = _project_segment(
                assets["transfer"], synthetic[:, train_frames:total_frames],
                calibration_item["stimulus"], calibration_item["trials"],
                assets["projection"], assets["shared_names"], calibration_item["dt_s"],
            )
            draw_result = _analyze_source(
                synthetic_train, synthetic_calibration, horizons,
                history_orders, max_order, ridge_grid, assets["transfer"],
            )
            null_draw_results.append({"seed": seed, "metrics": draw_result})
        null_results[sample_id] = null_draw_results

    null_summaries = {}
    for sample_id in SAMPLES:
        metrics = [entry["metrics"] for entry in null_results[sample_id]]
        null_summaries[sample_id] = _null_summary(
            real_results[sample_id], metrics, history_orders
        )

    report = {
        "schema": "magi_p2b_history_markov_null_result_v1",
        "status": "completed_development_only",
        "protocol_sha256": a4._sha256_file(protocol_path),
        "p1_protocol_sha256": a4._sha256_file(ROOT / "results" / "blocker_b" / "a4_p1_protocol.json"),
        "p2a_protocol_sha256": a4._sha256_file(ROOT / "results" / "blocker_b" / "p2_a_protocol.json"),
        "frozen_basis_archive_sha256": a4._sha256_file(basis_path),
        "frozen_projection_array_sha256": a4._sha256_array(assets["projection"]),
        "basis_coefficient_tensor_shape": assets["coefficients_shape"],
        "basis_names": list(assets["basis_names"]),
        "shared_projection_channel_names": list(assets["shared_names"]),
        "source_manifest_sha256": assets["manifest_sha256"],
        "basis_provenance_sha256": assets["basis_provenance_sha256"],
        "biological_n": 2,
        "sample_ids": list(SAMPLES),
        "data_access": {
            "source_origin": "cleandata_smoothened2 supplied preprocessed values; upstream acquisition preprocessing unresolved",
            "access_log": assets["access_log"],
            "test_neural_frames_materialized": False,
            "g3_e_confirmation_arrays_loaded": False,
            "g3_e_confirmation_metrics_used": False,
            "g3_test_npz_loaded": False,
        },
        "projected_markov_null_fit": var1_reports,
        "lag1_autocorrelation_check": acf_checks,
        "real_development_risk": real_results,
        "projected_markov_null_draws": null_results,
        "real_vs_null_gain_comparison": null_summaries,
        "estimator_limits": {
            "feature_sets": "p=0 uses current 14D Z plus five future stimulus knots; p>0 adds p previous adjacent projected occurrences. Total and new-component targets are fit separately.",
            "overlap": "Train alpha tuning uses the same 60% chronological fit origins and the same 300+32+h purge/validation origins for every p. This prevents direct train/validation frame reuse but does not make origin rows independent.",
            "calibration": "Calibration is the outer held-out segment; its overlapping windows are descriptive and no iid-origin uncertainty is reported.",
            "null": "Each subject-specific Gaussian VAR(1) is fit on train calcium only; the process is raw-space Markov by construction. Projected null seeds are model draws, not biological replicates.",
            "new_component": "The new-component model predicts only the future-only tap contribution, using the same information inputs; it is not an online generator and does not observe the exact known component.",
        },
        "decision_guardrail": "Exploratory P2-B comparison only; no G3-E endpoint change, MAGI integration, G4 unblocking, or 192D training.",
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
        "output": str(args.output),
        "biological_n": report["biological_n"],
        "null_draws_per_subject": len(report["projected_markov_null_draws"][SAMPLES[0]]),
        "test_neural_frames_materialized": report["data_access"]["test_neural_frames_materialized"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

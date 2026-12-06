"""Shared evidence primitives for the frozen REAL Toyoshima analysis.

Time-major supplied traces; pre-stimulus calibration only; direct conditional
forecasts, never recursive teacher forcing or synthetic biological responses.
The saved processed data do not establish strict-online raw-signal validity.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import lfilter

BASE = Path(__file__).resolve().parent
MODELS = ("AR", "AR_level", "AR_shape", "AR_clock")
COLUMNS = {
    "AR": np.arange(7),
    "AR_level": np.arange(12),
    "AR_shape": np.r_[np.arange(7), np.arange(12, 17)],
    "AR_clock": np.r_[np.arange(7), np.arange(17, 23)],
}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def context() -> tuple[dict, dict]:
    protocol = json.loads((BASE / "protocol.json").read_text())
    manifest_path = BASE / "dataset/manifest.json"
    if sha256(manifest_path) != protocol["dataset_manifest_sha256"]:
        raise ValueError("frozen real-data manifest changed")
    if protocol["models"] != list(MODELS):
        raise ValueError("source feature layout differs from frozen protocol")
    return protocol, json.loads(manifest_path.read_text())


def scenario_records(manifest: dict, protocol: dict, scenario: str) -> list[dict]:
    if scenario not in protocol["scenarios"]:
        raise ValueError("unknown frozen scenario")
    excluded = set(protocol["scenarios"][scenario].get("excluded_samples", []))
    return [row for row in manifest["records"] if row["sample_id"] not in excluded]


def load_record(row: dict) -> dict[str, np.ndarray]:
    path = BASE / row["snapshot"]
    if sha256(path) != row["snapshot_sha256"]:
        raise ValueError("real-data snapshot changed")
    with np.load(path, allow_pickle=False) as archive:
        result = {name: archive[name] for name in archive.files}
    if result["calcium"].shape != (row["frames"], len(result["names"])):
        raise ValueError("time-major data/name shape mismatch")
    return result


def split_bounds(row: dict, protocol: dict) -> dict:
    period = 2.0 * row["half_period_frames"]
    complete = int(np.floor((row["frames"] - row["first_frame"]) / period))
    if complete < protocol["split"]["minimum_complete_cycles"]:
        raise ValueError("not enough complete supplied stimulus cycles")
    training = int(np.floor(complete * protocol["split"]["train_cycle_fraction"]))
    guard = int(protocol["split"]["guard_cycles"])
    first = int(np.floor(row["first_frame"]))
    train_end = int(np.floor(row["first_frame"] + training * period))
    test_start = int(np.floor(row["first_frame"] + (training + guard) * period))
    test_end = int(np.floor(row["first_frame"] + complete * period))
    calibration_end = min(
        first - int(protocol["normalization"]["end_before_first_stimulation_frames"]),
        int(np.floor(protocol["normalization"]["prefix_max_seconds"] * row["fps"])),
    )
    if calibration_end < protocol["normalization"]["minimum_prefix_frames"]:
        raise ValueError("insufficient pre-stimulus calibration prefix")
    if not 0 <= first < train_end < test_start < test_end <= row["frames"]:
        raise ValueError("invalid chronological whole-cycle split")
    return {"calibration": [0, calibration_end], "train": [first, train_end],
            "test": [test_start, test_end], "complete_cycles": complete,
            "train_cycles": training, "guard_cycles": guard,
            "test_cycles": complete - training - guard}


def prefix_normalization(row: dict, values: np.ndarray, protocol: dict) -> tuple[np.ndarray, np.ndarray]:
    stop = split_bounds(row, protocol)["calibration"][1]
    means = np.full(values.shape[1], np.nan)
    scales = np.full(values.shape[1], np.nan)
    for channel in range(values.shape[1]):
        prefix = values[:stop, channel]
        prefix = prefix[np.isfinite(prefix)]
        if prefix.size >= protocol["normalization"]["minimum_prefix_frames"]:
            mean, scale = float(prefix.mean()), float(prefix.std())
            if scale > protocol["normalization"]["minimum_std"]:
                means[channel], scales[channel] = mean, scale
    return means, scales


def known_series(row: dict, protocol: dict) -> np.ndarray:
    """23-feature design =6 channel-specific history +17 common known features."""
    frames, fps = row["frames"], row["fps"]
    frame = np.arange(frames, dtype=np.float64)
    phase = (frame + 1.0 - row["first_frame"]) / row["half_period_frames"] * np.pi
    shaped = np.sign(np.sin(phase)) * np.abs(np.sin(phase)) ** 0.25
    first = int(np.floor(row["first_frame"]))
    shaped[:first] = 0.0
    level = np.zeros(frames)
    # The nominal command first changes50mM ->25mM; baseline/high is0, low is-1.
    boundaries = [int(np.floor(row["first_frame"] + k * row["half_period_frames"]))
                  for k in range(int(np.ceil((frames - row["first_frame"]) / row["half_period_frames"])) + 1)]
    for half, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if half % 2 == 0:
            level[max(0, lo):min(frames, hi)] = -1.0
    def filtered(drive: np.ndarray) -> np.ndarray:
        states = [drive]
        for tau in protocol["inputs"]["filter_time_constants_seconds"]:
            pole = np.exp(-1.0 / (fps * tau))
            states.append(lfilter([1.0 - pole], [1.0, -pole], drive))
        return np.column_stack(states)
    clock = np.column_stack([function(harmonic * phase)
                             for harmonic in (1, 3, 5) for function in (np.sin, np.cos)])
    clock[:first] = 0.0
    drift = ((frame + 1.0 - row["first_frame"]) / fps / 60.0)[:, None]
    return np.column_stack((drift, filtered(level), filtered(shaped), clock))


def prepared_record(row: dict, data: dict, cache: dict, protocol: dict) -> dict:
    normalized = (data["calcium"] - cache["calibration_mean"]) / cache["calibration_scale"]
    return {"normalized": normalized, "known": known_series(row, protocol)}


def examples(row: dict, prepared: dict, horizon: int, partition: str, protocol: dict) -> dict:
    bounds = split_bounds(row, protocol)[partition]
    lags = np.rint(np.asarray(protocol["prediction"]["history_lags_seconds"]) * row["fps"]).astype(int)
    ahead = max(1, int(np.rint(horizon * row["fps"])))
    origins = np.arange(bounds[0] + int(lags.max()), bounds[1] - ahead, dtype=np.int64)
    targets = origins + ahead
    if origins.size and (origins.min() - lags.max() < bounds[0] or targets.max() >= bounds[1]):
        raise ValueError("history or future target crosses its partition boundary")
    history = prepared["normalized"][origins[:, None] - lags[None, :]].transpose(0, 2, 1)
    truth = prepared["normalized"][targets]
    return {"origins": origins, "targets": targets, "history": history,
            "truth": truth, "common": prepared["known"][targets],
            "realized_horizon_seconds": ahead / row["fps"]}


def channel_examples(batch: dict, channel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.column_stack((batch["history"][:, channel, :], batch["common"]))
    truth = batch["truth"][:, channel]
    valid = np.isfinite(features).all(axis=1) & np.isfinite(truth)
    return features, truth, valid


def ensure_training_cache(protocol: dict, manifest: dict) -> dict[str, dict]:
    target = BASE / "training_cache"
    protocol_sha, core_sha = sha256(BASE / "protocol.json"), sha256(Path(__file__))
    if target.exists():
        header = json.loads((target / "manifest.json").read_text())
        if header["protocol_sha256"] != protocol_sha or header["core_sha256"] != core_sha:
            raise ValueError("training cache was built with different frozen definitions")
    else:
        target.mkdir()
        entries = []
        for row in manifest["records"]:
            data = load_record(row)
            means, scales = prefix_normalization(row, data["calcium"], protocol)
            cache = {"names": data["names"], "calibration_mean": means, "calibration_scale": scales}
            prepared = prepared_record(row, data, cache, protocol)
            for horizon in protocol["prediction"]["horizons_seconds"]:
                batch = examples(row, prepared, horizon, "train", protocol)
                channels = data["calcium"].shape[1]
                mx, my = np.full((channels, 23), np.nan), np.full(channels, np.nan)
                covariance, cross = np.full((channels, 23, 23), np.nan), np.full((channels, 23), np.nan)
                count = np.zeros(channels, dtype=np.int64)
                for channel in range(channels):
                    features, truth, valid = channel_examples(batch, channel)
                    if valid.sum() < protocol["split"]["minimum_train_examples"]:
                        continue
                    x, y = features[valid], truth[valid]
                    mean_x, mean_y = x.mean(axis=0), float(y.mean())
                    centered_x, centered_y = x - mean_x, y - mean_y
                    mx[channel], my[channel] = mean_x, mean_y
                    covariance[channel] = centered_x.T @ centered_x / y.size
                    cross[channel] = centered_x.T @ centered_y / y.size
                    count[channel] = y.size
                cache.update({f"mx_{horizon}": mx, f"my_{horizon}": my,
                              f"cov_{horizon}": covariance, f"cross_{horizon}": cross,
                              f"count_{horizon}": count})
            file = target / f"record_{row['sample_id']}.npz"
            np.savez_compressed(file, **cache)
            entries.append({"sample_id": row["sample_id"], "file": file.name, "sha256": sha256(file)})
        header = {"protocol_sha256": protocol_sha, "core_sha256": core_sha, "entries": entries,
                  "scope": "Training/calibration sufficient statistics only; no test-loss or model selection"}
        write_json(target / "manifest.json", header)
    result = {}
    for entry in header["entries"]:
        file = target / entry["file"]
        if sha256(file) != entry["sha256"]:
            raise ValueError("training sufficient statistics changed")
        with np.load(file, allow_pickle=False) as archive:
            result[entry["sample_id"]] = {name: archive[name] for name in archive.files}
    return result


def moment(cache: dict, channel: int, horizon: int) -> dict | None:
    count = int(cache[f"count_{horizon}"][channel])
    if count == 0:
        return None
    return {"mean_x": cache[f"mx_{horizon}"][channel], "mean_y": float(cache[f"my_{horizon}"][channel]),
            "cov_x": cache[f"cov_{horizon}"][channel], "cov_xy": cache[f"cross_{horizon}"][channel], "count": count}


def combine_moments(items: list[dict]) -> dict:
    if not items:
        raise ValueError("cannot combine an empty source population")
    mean_x = np.mean([item["mean_x"] for item in items], axis=0)
    mean_y = float(np.mean([item["mean_y"] for item in items]))
    covariance, cross = np.zeros((23, 23)), np.zeros(23)
    for item in items:
        dx, dy = item["mean_x"] - mean_x, item["mean_y"] - mean_y
        covariance += item["cov_x"] + np.outer(dx, dx)
        cross += item["cov_xy"] + dx * dy
    return {"mean_x": mean_x, "mean_y": mean_y, "cov_x": covariance / len(items),
            "cov_xy": cross / len(items), "count": sum(item["count"] for item in items)}


def fit_ridge(stats: dict, model: str, protocol: dict) -> dict:
    columns = COLUMNS[model]
    covariance = stats["cov_x"][np.ix_(columns, columns)]
    scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = covariance / np.outer(scale, scale)
    standardized = (standardized + standardized.T) * 0.5
    rhs = stats["cov_xy"][columns] / scale
    coefficient = np.linalg.solve(standardized + protocol["estimation"]["alpha"] * np.eye(columns.size), rhs) / scale
    intercept = float(stats["mean_y"] - stats["mean_x"][columns] @ coefficient)
    full_coefficient = np.zeros(23)
    full_coefficient[columns] = coefficient
    if not np.isfinite(full_coefficient).all() or not np.isfinite(intercept):
        raise ValueError("nonfinite trained prediction model")
    return {"coefficient": full_coefficient, "intercept": intercept}


def predict(fit: dict, features: np.ndarray) -> np.ndarray:
    prediction = features @ fit["coefficient"] + fit["intercept"]
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite prediction; do not suppress failed models")
    return prediction


def losses(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if truth.shape != prediction.shape or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("invalid paired heldout observation/prediction")
    error = prediction - truth
    return {"mse": float(np.mean(error * error)), "mae": float(np.mean(np.abs(error)))}


def safe_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None:
        return None
    return float(numerator / denominator) if denominator > 1e-12 else None


def summarize_records(rows: list[dict]) -> dict:
    """Input: one matched channel-mean loss row per sample/model/horizon/group.

    Required keys: scenario,anesthesia,horizon_seconds,group,model,sample_id,animal,
    mse,mae,ar_mse,ar_mae,coverage. Optional within_mse/within_mae enable transfer
    comparison. Average repeated records' losses BEFORE forming animal ratios.
    """
    keys = ("scenario", "anesthesia", "horizon_seconds", "group", "model")
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys) + (row["animal"],)].append(row)
    animal_rows = []
    for key, records in sorted(grouped.items()):
        out = {name: value for name, value in zip(keys, key[:-1], strict=True)}
        out.update(animal=key[-1], records=len(records))
        for field in ("mse", "mae", "ar_mse", "ar_mae", "coverage", "within_mse", "within_mae"):
            out[field] = float(np.mean([record[field] for record in records])) if all(record.get(field) is not None for record in records) else None
        ratio = safe_ratio(out["mse"], out["ar_mse"])
        absolute_ratio = safe_ratio(out["mae"], out["ar_mae"])
        out["mse_skill"] = None if ratio is None else 1.0 - ratio
        out["mae_skill"] = None if absolute_ratio is None else 1.0 - absolute_ratio
        out["transfer_mse_ratio"] = safe_ratio(out["mse"], out["within_mse"]) if out["within_mse"] is not None else None
        animal_rows.append(out)
    cells = defaultdict(list)
    for row in animal_rows:
        cells[tuple(row[key] for key in keys)].append(row)
    summary = []
    for key, animals in sorted(cells.items()):
        out = {name: value for name, value in zip(keys, key, strict=True)}
        out["animals"] = len(animals)
        for field in ("mse", "mae", "mse_skill", "mae_skill", "transfer_mse_ratio", "coverage"):
            values = [row[field] for row in animals if row[field] is not None]
            out[field] = {"valid_animals": len(values), "undefined_animals": len(animals) - len(values),
                          "mean": float(np.mean(values)) if values else None,
                          "median": float(np.median(values)) if values else None,
                          "min": min(values) if values else None, "max": max(values) if values else None,
                          "positive_fraction": sum(value > 0 for value in values) / len(animals)}
        summary.append(out)
    return {"record_rows": rows, "animal_rows": animal_rows, "summary_cells": summary}


def new_output(name: str, source: Path) -> Path:
    target = BASE / "outputs" / name
    target.mkdir(parents=True, exist_ok=False)
    for original, filename in ((source, "source_snapshot.py"), (Path(__file__), "analysis_core_snapshot.py"),
                               (BASE / "protocol.json", "protocol.json")):
        (target / filename).write_bytes(original.read_bytes())
    return target


def result_provenance(source: Path) -> dict:
    return {"source_sha256": sha256(source), "core_sha256": sha256(Path(__file__)),
            "protocol_sha256": sha256(BASE / "protocol.json"),
            "dataset_manifest_sha256": sha256(BASE / "dataset/manifest.json"),
            "training_cache_manifest_sha256": sha256(BASE / "training_cache/manifest.json"),
            "numpy": np.__version__, "no_synthetic_biological_data": True}


def assert_close(saved: Any, actual: Any) -> None:
    if isinstance(saved, dict):
        if not isinstance(actual, dict) or saved.keys() != actual.keys():
            raise ValueError("recomputed result structure differs")
        for key in saved:
            assert_close(saved[key], actual[key])
    elif isinstance(saved, list):
        if not isinstance(actual, list) or len(saved) != len(actual):
            raise ValueError("recomputed result length differs")
        for left, right in zip(saved, actual, strict=True):
            assert_close(left, right)
    elif isinstance(saved, (int, float)) and not isinstance(saved, bool):
        if not np.isclose(saved, actual, rtol=1e-9, atol=1e-11):
            raise ValueError("recomputed numerical result differs")
    elif saved != actual:
        raise ValueError("recomputed result differs")

"""Local pure-feature/moment reference subset copied from the frozen source core.

No file-writing, cache-building, or output-directory APIs are included. The
reference source is experiments/toyoshima_control_20261029/analysis_core.py
(SHA-256 ead733aef42f92530e20a573a3c800dd2bf99bff70b9cab15130abd189ab2531).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

SOURCE_CORE_SHA256 = "ead733aef42f92530e20a573a3c800dd2bf99bff70b9cab15130abd189ab2531"
INPUT_COLUMNS = np.arange(7, 12, dtype=np.int64)
PHASE_COLUMNS = np.arange(17, 23, dtype=np.int64)
DRIFT_COLUMN = 6


def known_series(row: dict, protocol: dict) -> np.ndarray:
    """Return the exact 17 common features from frozen analysis_core.py."""
    frames, fps = row["frames"], row["fps"]
    frame = np.arange(frames, dtype=np.float64)
    phase = (frame + 1.0 - row["first_frame"]) / row["half_period_frames"] * np.pi
    shaped = np.sign(np.sin(phase)) * np.abs(np.sin(phase)) ** 0.25
    first = int(np.floor(row["first_frame"]))
    shaped[:first] = 0.0
    level = np.zeros(frames)
    # The nominal command first changes 50mM ->25mM; baseline/high is 0, low is -1.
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


def cycle_count(row: dict) -> int:
    return int(np.floor((row["frames"] - row["first_frame"])
                        / (2.0 * row["half_period_frames"])))


def cycle_boundary(row: dict, cycle: int) -> int:
    return int(np.floor(row["first_frame"] + cycle * 2.0 * row["half_period_frames"]))


def segment_examples(row: dict, normalized: np.ndarray, known: np.ndarray,
                     bounds: tuple[int, int], horizon_seconds: float,
                     history_lags_seconds: list[float]) -> dict:
    """Old direct-origin feature construction, scoped to a supplied half-open block."""
    lo, hi = bounds
    lags = np.rint(np.asarray(history_lags_seconds, dtype=np.float64) * row["fps"]).astype(int)
    ahead = max(1, int(np.rint(horizon_seconds * row["fps"])))
    origins = np.arange(lo + int(lags.max()), hi - ahead, dtype=np.int64)
    targets = origins + ahead
    if origins.size and (origins.min() - lags.max() < lo or targets.max() >= hi):
        raise ValueError("history or future target crosses its partition boundary")
    history = normalized[origins[:, None] - lags[None, :]].transpose(0, 2, 1)
    truth = normalized[targets]
    common = known[targets]
    return {"origins": origins, "targets": targets, "history": history,
            "truth": truth, "common": common, "realized_horizon_seconds": ahead / row["fps"]}


def channel_examples(batch: dict, channel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = np.column_stack((batch["history"][:, channel, :], batch["common"]))
    truth = batch["truth"][:, channel]
    valid = np.isfinite(features).all(axis=1) & np.isfinite(truth)
    return features, truth, valid


def moment(cache: dict, channel: int, horizon: int = 10) -> dict | None:
    count = int(cache[f"count_{horizon}"][channel])
    if count == 0:
        return None
    return {"mean_x": cache[f"mx_{horizon}"][channel],
            "mean_y": float(cache[f"my_{horizon}"][channel]),
            "cov_x": cache[f"cov_{horizon}"][channel],
            "cov_xy": cache[f"cross_{horizon}"][channel], "count": count}


def combine_moments(items: list[dict]) -> dict:
    """Exact old core equal-item moment combination; caller controls hierarchy."""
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


def fit_ridge(stats: dict, columns: np.ndarray, alpha: float) -> dict:
    """Exact old core centered-covariance ridge over a declared column subset."""
    columns = np.asarray(columns, dtype=np.int64)
    covariance = stats["cov_x"][np.ix_(columns, columns)]
    scale = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = covariance / np.outer(scale, scale)
    standardized = (standardized + standardized.T) * 0.5
    rhs = stats["cov_xy"][columns] / scale
    coefficient = np.linalg.solve(standardized + alpha * np.eye(columns.size), rhs) / scale
    intercept = float(stats["mean_y"] - stats["mean_x"][columns] @ coefficient)
    full_coefficient = np.zeros(23)
    full_coefficient[columns] = coefficient
    if not np.isfinite(full_coefficient).all() or not np.isfinite(intercept):
        raise ValueError("nonfinite trained prediction model")
    return {"coefficient": full_coefficient, "intercept": intercept, "scale": scale}


def predict(fit: dict, features: np.ndarray) -> np.ndarray:
    prediction = features @ fit["coefficient"] + fit["intercept"]
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite prediction; do not suppress failed models")
    return prediction


def losses(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if truth.shape != prediction.shape or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("invalid paired observed target/prediction")
    error = prediction - truth
    return {"mse": float(np.mean(error * error)), "mae": float(np.mean(np.abs(error)))}

"""Exchangeable random-intercept background BLUP primitives for Card 2.

The functions here implement the frozen finite-second-moment plug-in:
record means, within-record W, between-record V, B_raw=V-qW with one PSD
projection, and G_n = mu + K_n (mean_prefix-mu), K_n = B @ (B+W/n)^+.
No model fit outside these algebra helpers and no target moments are used.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

EPS = float(np.finfo(np.float64).eps)


class BackgroundError(RuntimeError):
    pass


def symmetrize(matrix: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise BackgroundError("matrix is not a finite 3x3")
    return (value + value.T) / 2.0


def spectral_norm(matrix: np.ndarray) -> float:
    symmetric = symmetrize(matrix)
    eigenvalues = np.linalg.eigvalsh(symmetric)
    return float(np.max(np.abs(eigenvalues)))


def psd_tolerance(matrix: np.ndarray) -> float:
    return float(64.0 * EPS * max(1.0, spectral_norm(matrix)))


def _clip_symmetric(matrix: np.ndarray, tolerance: float, allow_any_negative: bool) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    smallest = float(eigenvalues[0])
    if not allow_any_negative and smallest < -tolerance:
        raise BackgroundError(f"matrix violates PSD tolerance: {smallest} < {-tolerance}")
    clipped = np.where(eigenvalues < 0.0, 0.0, eigenvalues)
    projected = (eigenvectors * clipped) @ eigenvectors.T
    projected = symmetrize(projected)
    return projected, {
        "eigenvalues_before": [float(value) for value in eigenvalues],
        "eigenvalues_after": [float(value) for value in clipped],
        "negative_clipped": int(np.sum(eigenvalues < 0.0)),
        "tolerance": float(tolerance),
    }


def project_b_raw(b_raw: Sequence[Sequence[float]]) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = symmetrize(b_raw)
    return _clip_symmetric(symmetric, psd_tolerance(symmetric), allow_any_negative=True)


def check_w(w: Sequence[Sequence[float]]) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = symmetrize(w)
    return _clip_symmetric(symmetric, psd_tolerance(symmetric), allow_any_negative=False)


def check_cn(cn: Sequence[Sequence[float]]) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = symmetrize(cn)
    return _clip_symmetric(symmetric, psd_tolerance(symmetric), allow_any_negative=False)


def symmetric_pinv(matrix: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    symmetric = symmetrize(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    largest = float(np.max(eigenvalues))
    if largest <= 0.0:
        return np.zeros((3, 3), dtype=np.float64), {
            "rank": 0,
            "lambda_max": largest,
            "threshold": 0.0,
            "eigenvalues": [float(value) for value in eigenvalues],
        }
    threshold = float(3.0 * EPS * largest)
    keep = eigenvalues > threshold
    inverse = np.zeros((3, 3), dtype=np.float64)
    if np.any(keep):
        inverse = (eigenvectors[:, keep] * (1.0 / eigenvalues[keep])) @ eigenvectors[:, keep].T
    inverse = symmetrize(inverse)
    return inverse, {
        "rank": int(np.sum(keep)),
        "lambda_max": largest,
        "threshold": threshold,
        "eigenvalues": [float(value) for value in eigenvalues],
    }


def gain_matrix(b: np.ndarray, w: np.ndarray, n: int) -> dict[str, Any]:
    if int(n) < 1:
        raise BackgroundError("prefix length must be positive")
    cn_raw = symmetrize(np.asarray(b, dtype=np.float64) + np.asarray(w, dtype=np.float64) / float(n))
    cn, cn_info = check_cn(cn_raw)
    cn_pinv, pinv_info = symmetric_pinv(cn)
    k = np.asarray(b, dtype=np.float64) @ cn_pinv
    if not np.isfinite(k).all():
        raise BackgroundError("nonfinite gain")
    return {
        "n": int(n),
        "C_n": [[float(value) for value in row] for row in cn],
        "C_n_eigen": cn_info,
        "C_n_pinv": [[float(value) for value in row] for row in cn_pinv],
        "pinv": pinv_info,
        "K": [[float(value) for value in row] for row in k],
        "K_symmetric_deviation": float(np.max(np.abs(k - k.T))),
    }


def background_moments(
    records: Sequence[Mapping[str, Any]],
    weight_sum_tolerance: float = 1e-12,
) -> dict[str, Any]:
    """records: record_id, animal, states_z, weight. Weights must sum to one."""
    if not records:
        return {"status": "no_source_records", "mu": None, "B": None, "W": None, "V": None, "q": None, "B_raw": None}
    total_weight = 0.0
    means = []
    within = []
    weights = []
    lengths = []
    for record in records:
        states = np.asarray(record["states_z"], dtype=np.float64)
        weight = float(record["weight"])
        if states.ndim != 2 or states.shape[1] != 3 or states.shape[0] < 3:
            raise BackgroundError("source record states are not (L>=3, 3)")
        if not np.isfinite(states).all() or not math.isfinite(weight) or weight <= 0:
            raise BackgroundError("nonfinite source states or weight")
        length = int(states.shape[0])
        mean = np.mean(states, axis=0)
        centered = states - mean
        scatter = (centered.T @ centered) / float(length - 1)
        means.append(mean)
        within.append(scatter)
        weights.append(weight)
        lengths.append(length)
        total_weight += weight
    if abs(total_weight - 1.0) > weight_sum_tolerance:
        raise BackgroundError(f"source record weights sum to {total_weight}, not one")
    weights_array = np.asarray(weights, dtype=np.float64)
    means_array = np.asarray(means, dtype=np.float64)
    mu = np.sum(means_array * weights_array[:, None], axis=0)
    w_matrix = np.sum(np.asarray(within) * weights_array[:, None, None], axis=0)
    centered_means = means_array - mu
    v_matrix = np.sum((centered_means[:, :, None] * centered_means[:, None, :]) * weights_array[:, None, None], axis=0)
    q = float(np.sum(weights_array / np.asarray(lengths, dtype=np.float64)))
    b_raw = symmetrize(v_matrix - q * w_matrix)
    b_projected, b_info = project_b_raw(b_raw)
    w_checked, w_info = check_w(w_matrix)
    values = (mu, b_raw, b_projected, w_checked, v_matrix, q)
    if not all(np.isfinite(np.asarray(value)).all() for value in values):
        return {"status": "nonfinite_background", "mu": None, "B": None, "W": None, "V": None, "q": None, "B_raw": None}
    return {
        "status": "ok",
        "mu": [float(value) for value in mu],
        "B_raw": [[float(value) for value in row] for row in b_raw],
        "B": [[float(value) for value in row] for row in b_projected],
        "W": [[float(value) for value in row] for row in w_checked],
        "V": [[float(value) for value in row] for row in v_matrix],
        "q": float(q),
        "record_weight_sum": float(total_weight),
        "B_projection": b_info,
        "W_check": w_info,
        "records": len(records),
        "record_lengths": lengths,
    }


def predict_g(nuisance: Mapping[str, Any], prefix_z: Sequence[Sequence[float]]) -> dict[str, Any]:
    if nuisance.get("status") != "ok":
        return {"status": "nuisance_invalid", "G": None, "gain": None}
    prefix = np.asarray(prefix_z, dtype=np.float64)
    if prefix.ndim != 2 or prefix.shape[1] != 3 or prefix.shape[0] < 1 or not np.isfinite(prefix).all():
        return {"status": "invalid_prefix", "G": None, "gain": None}
    mu = np.asarray(nuisance["mu"], dtype=np.float64)
    b = np.asarray(nuisance["B"], dtype=np.float64)
    w = np.asarray(nuisance["W"], dtype=np.float64)
    prefix_mean = np.mean(prefix, axis=0)
    if np.allclose(b, 0.0, atol=0.0, rtol=0.0):
        return {
            "status": "ok",
            "G": [float(value) for value in mu],
            "prefix_mean": [float(value) for value in prefix_mean],
            "gain": None,
            "branch": "B_zero" if not np.allclose(w, 0.0, atol=0.0, rtol=0.0) else "both_zero",
        }
    gain = gain_matrix(b, w, int(prefix.shape[0]))
    k = np.asarray(gain["K"], dtype=np.float64)
    prediction = mu + k @ (prefix_mean - mu)
    if not np.isfinite(prediction).all():
        return {"status": "nonfinite_G", "G": None, "gain": gain}
    return {
        "status": "ok",
        "G": [float(value) for value in prediction],
        "prefix_mean": [float(value) for value in prefix_mean],
        "gain": gain,
        "branch": "W_zero" if np.allclose(w, 0.0, atol=0.0, rtol=0.0) else "general",
    }

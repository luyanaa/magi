"""Batch 3 scores on explicitly paired paths, with no temporal joins across origins."""
from __future__ import annotations

import numpy as np

from decoder.autonomous_realization import _norm_es
from d5_path_scoring import sampled_origin_scores


def select_origins(lo: int, hi: int, step: int, cap: int) -> np.ndarray:
    candidates = np.arange(max(lo, step), hi - 6 * step, step, dtype=np.int64)
    if len(candidates) < 2:
        raise ValueError(f"Fewer than two W_46 origins in [{lo},{hi}) with H={step}")
    return candidates[::max(1, (len(candidates) + cap - 1) // cap)]


def energy_path(paths: np.ndarray, target: np.ndarray) -> float:
    """Energy score for a whole time×channel path, normalized by sqrt(dimension)."""
    delta = (paths - target).reshape(len(paths), -1)
    square = np.einsum("md,md->m", delta, delta)
    distances = square[:, None] + square[None, :] - 2.0 * (delta @ delta.T)
    i, j = np.triu_indices(len(paths), k=1)
    second = np.mean(np.sqrt(np.maximum(distances[i, j], 0.0))) if i.size else 0.0
    return float((np.mean(np.sqrt(square)) - 0.5 * second) / np.sqrt(delta.shape[1]))


def _joint_coverage(paths: np.ndarray, target: np.ndarray, chart) -> float:
    n, m, k, c = paths.shape
    q = chart.project_std(paths.reshape(-1, c)).reshape(n, m, k * chart.dim)
    t = chart.project_std(target.reshape(-1, c)).reshape(n, k * chart.dim)
    center = q.mean(axis=1)
    d = q - center[:, None, :]
    cov = d.transpose(0, 2, 1) @ d / (m - 1) + 1e-4 * np.eye(d.shape[-1])
    inv = np.linalg.inv(cov)
    r = t - center
    ds = np.einsum("nmi,nij,nmj->nm", d, inv, d, optimize=True)
    dt = np.einsum("ni,nij,nj->n", r, inv, r, optimize=True)
    return float(np.mean(dt <= np.percentile(ds, 90, axis=1)))


def _variance_drift(paths: np.ndarray) -> float:
    split = paths.shape[1] // 2
    early = float(np.var(paths[:, :split], axis=1).mean())
    late = float(np.var(paths[:, split:], axis=1).mean())
    return late / max(early, 1e-8)


def frame_metrics(paths: np.ndarray, target: np.ndarray) -> dict[str, float]:
    # The diagnostic ensemble is fixed to the first eight members; scoring ES and coverage uses all draws.
    y = np.concatenate((target[None, :, :], paths[:8]), axis=0)
    y -= y.mean(axis=1, keepdims=True)
    ss = np.einsum("mtc,mtc->mc", y, y)
    sd = np.sqrt(ss / y.shape[1])
    d = np.maximum(np.sqrt(ss), 1e-6)
    corr = (y.transpose(0, 2, 1) @ y) / (d[:, :, None] * d[:, None, :])
    offdiag = ~np.eye(y.shape[-1], dtype=bool)
    acf = np.stack([
        np.einsum("mtc,mtc->mc", y[:, lag:], y[:, :-lag]) / np.maximum(ss, 1e-8)
        for lag in range(1, min(10, y.shape[1] - 2) + 1)
    ])
    return {
        "corr_mse": float(np.mean((corr[1:, offdiag] - corr[:1, offdiag]) ** 2)) if offdiag.any() else 0.0,
        "acf_mse": float(np.mean((acf[:, 1:] - acf[:, :1]) ** 2)),
        "std_ratio": float(np.mean(np.median(sd[1:] / np.maximum(sd[0], 1e-6), axis=1))),
    }


def score_w46(paths, y, origins, step, chart, *, diagnostics: bool) -> dict:
    offsets = step * np.arange(4, 7)
    target = y[origins[:, None] + offsets]
    endpoint = paths[:, :, offsets - 1]
    if not np.isfinite(paths).all():
        return {"finite": False}
    out = {
        "finite": True,
        "es_path": float(np.mean([energy_path(endpoint[:, i], target[i]) for i in range(len(origins))])),
    }
    if not diagnostics:
        return out
    rows = list(sampled_origin_scores(paths, y, origins, frame_metrics))
    mean_err = endpoint.mean(axis=0) - target
    mse = float(np.mean(mean_err ** 2))
    flat_y = target.reshape(-1, y.shape[1])
    flat_s = endpoint.reshape(len(paths), -1, y.shape[1])
    q05, q95 = np.percentile(flat_s, (5, 95), axis=0)
    out.update({key: float(np.mean([r[key] for r in rows])) for key in rows[0]})
    out.update(
        mse=mse,
        r2=1.0 - mse / max(float(np.var(flat_y, axis=0).mean()), 1e-12),
        es_norm=_norm_es(flat_s, flat_y),
        marginal_cov90=float(np.mean((flat_y >= q05) & (flat_y <= q95))),
        joint_9d_cov90=_joint_coverage(endpoint.transpose(1, 0, 2, 3), target, chart),
    )
    return out


def score_free(paths: np.ndarray, truth: np.ndarray) -> dict:
    if paths.shape[1:] != truth.shape:
        raise ValueError("Observed free-run target and scored horizon must be identical")
    if not np.isfinite(paths).all():
        return {"finite": False}
    return {
        "finite": True,
        "es_path": energy_path(paths, truth),
        "vdr": _variance_drift(paths),
        "excess_extreme_rate": float(np.mean(np.abs(paths) > 5.0) - np.mean(np.abs(truth) > 5.0)),
        **frame_metrics(paths, truth),
    }


def stability(paths: np.ndarray) -> dict:
    if not np.isfinite(paths).all():
        return {"finite": False}
    return {"finite": True, "vdr": _variance_drift(paths), "extreme_rate": float(np.mean(np.abs(paths) > 5.0))}

"""Real ZAPBench Z1.1–2: a fixed fluorescence-only factor-model scan.

Ranks are nested PCA prefixes. Dynamic models fit only within-condition
training transitions. Validation selects dimensions; the development test
scores selected ranks. No stimulus inputs, taxis outcomes, or intervention
rank. This is a conditional open-loop generation test, not free-running
stationarity or a leaderboard evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.distance import pdist

if __package__:
    from . import zapbench_z1_data as data
else:
    import zapbench_z1_data as data

RISK_TOL = data.RISK_TOL
GEN_LIMITS = data.GEN_LIMITS
LAGS = data.GEN_LAGS
PATH_STEPS = max(data.HORIZON_FRAMES)
N_DRAWS = 8
MAX_ORIGINS = 8
N_SPATIAL = 16  # fixed prefix of the interleaved channel sample at every tier
STABILITY_LIMIT = 0.995


def _basis(standardized_train: np.ndarray, rank: int, rng: np.random.Generator) -> np.ndarray:
    if standardized_train.shape[1] <= 256:
        return np.linalg.svd(standardized_train, full_matrices=False)[2][:rank].T.copy()
    # Only O(C * rank) right basis storage; no dense C × C covariance.
    Y = standardized_train @ rng.standard_normal((standardized_train.shape[1], rank + 24))
    for _ in range(2):
        Q = np.linalg.qr(Y, mode="reduced")[0]
        Z = np.linalg.qr(standardized_train.T @ Q, mode="reduced")[0]
        Y = standardized_train @ Z
    Q = np.linalg.qr(Y, mode="reduced")[0]
    return np.linalg.svd(Q.T @ standardized_train, full_matrices=False)[2][:rank].T.copy()


def _fit_dynamics(train: list[np.ndarray], rank: int) -> tuple[np.ndarray, np.ndarray]:
    gram = np.zeros((rank, rank))
    moment = np.zeros_like(gram)
    n = 0
    for x in train:
        a, b = x[:-1, :rank], x[1:, :rank]
        gram += a.T @ a
        moment += a.T @ b
        n += a.shape[0]
    A = np.linalg.solve(gram + np.eye(rank) * (1e-6 * np.trace(gram) / rank), moment)
    radius = float(np.max(np.abs(np.linalg.eigvals(A))))
    if radius > STABILITY_LIMIT:
        A *= STABILITY_LIMIT / radius
    Q = np.zeros_like(gram)
    for x in train:
        residual = x[1:, :rank] - x[:-1, :rank] @ A
        Q += residual.T @ residual
    return A, np.linalg.cholesky(Q / n + np.eye(rank) * 1e-10)


def _origins(seq: np.ndarray) -> np.ndarray:
    stop = len(seq) - PATH_STEPS - 1
    if stop < 0:
        raise ValueError("Split does not contain a full evaluation path")
    return np.linspace(0, stop, min(MAX_ORIGINS, stop + 1), dtype=int)


def _prediction(seq: np.ndarray, basis: np.ndarray | None, A: np.ndarray | None) -> np.ndarray:
    idx = _origins(seq)
    y0 = seq[idx]
    if basis is None:
        means = [y0] * len(data.HORIZON_FRAMES)
    else:
        z0 = y0 @ basis
        means = [z0 @ np.linalg.matrix_power(A, h) @ basis.T for h in data.HORIZON_FRAMES]
    return np.array([np.mean((mean - seq[idx + h]) ** 2)
                     for mean, h in zip(means, data.HORIZON_FRAMES)])


def _path_statistics(paths: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # paths: independent rollouts, time, observed cells in fit-SD units.
    levels = np.mean(paths ** 2, axis=(0, 1))
    centered = paths - paths.mean(axis=1, keepdims=True)
    spatial = centered[:, :, :N_SPATIAL]
    cov = np.einsum("nti,ntj->ij", spatial, spatial) / (paths.shape[0] * (PATH_STEPS - 1))
    autos = np.stack([np.mean(centered[:, lag:] * centered[:, :-lag], axis=(0, 1)) for lag in LAGS])
    return levels, cov, autos


def _generation(seq: np.ndarray, basis: np.ndarray, A: np.ndarray, chol: np.ndarray,
                seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    err = []
    dim = basis.shape[1]
    for i in _origins(seq):
        z = np.broadcast_to(seq[i] @ basis, (N_DRAWS, dim))
        latents = np.empty((N_DRAWS, PATH_STEPS, dim))
        for t in range(PATH_STEPS):
            z = z @ A + rng.standard_normal(z.shape) @ chol.T
            latents[:, t] = z
        paths = latents @ basis.T
        truth = seq[i + 1:i + 1 + PATH_STEPS]
        # Unbiased sample estimate of E||Y-y|| - E||Y-Y'||/2.
        flat = paths.reshape(N_DRAWS, -1)
        es = (np.linalg.norm(flat - truth.ravel(), axis=1).mean() - 0.5 * pdist(flat).mean())
        p_amp2, p_space, p_time = _path_statistics(paths)
        y_amp2, y_space, y_time = _path_statistics(truth[None, :, :])
        err.append((es / np.sqrt(truth.size),
                    np.sqrt(np.mean((np.sqrt(p_amp2) - np.sqrt(y_amp2)) ** 2)),
                    np.sqrt(np.mean((p_space - y_space) ** 2)),
                    np.sqrt(np.mean((p_time - y_time) ** 2))))
    return dict(zip(("path_es", *GEN_LIMITS), np.mean(err, axis=0).tolist()))


def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _scan_tier(records: list[data.DevelopmentCondition], C: int) -> dict:
    train = np.concatenate([rec.train[:, :C] for rec in records], dtype=np.float64)
    mu, sd = train.mean(axis=0), np.maximum(train.std(axis=0), 1e-6)
    train -= mu
    train /= sd
    V = _basis(train, max(data.RANKS), np.random.default_rng(data.SEED + C))
    z_train = np.split(train @ V, np.cumsum([len(rec.train) for rec in records[:-1]]))
    del train

    def standardized(split: str) -> list[np.ndarray]:
        return [(getattr(rec, split)[:, :C] - mu) / sd for rec in records]

    def prediction(split: list[np.ndarray], d: int | None = None) -> dict:
        Vd, A = (V[:, :d], models[d][0]) if d is not None else (None, None)
        per_condition = [_prediction(seq, Vd, A) for seq in split]
        mean = np.mean(per_condition, axis=0)
        return {"mse": float(mean.mean()), "by_lead_mse": mean.tolist(),
                "by_condition_mse": dict(zip(names, np.mean(per_condition, axis=1).tolist()))}

    def generation(split: list[np.ndarray], d: int) -> dict:
        A, Q_chol = models[d]
        rows = [_generation(seq, V[:, :d], A, Q_chol, data.SEED + j) for j, seq in enumerate(split)]
        return {**_mean_dict(rows), "by_condition": dict(zip(names, rows))}

    names = [rec.name for rec in records]
    models = {d: _fit_dynamics(z_train, d) for d in data.RANKS}
    val = standardized("validation")
    curve = [{"d": d, "prediction": prediction(val, d), "generation": generation(val, d)}
             for d in data.RANKS]
    pred_ref = min(row["prediction"]["mse"] for row in curve)
    gen_ref = min(row["generation"]["path_es"] for row in curve)
    pred = next(row["d"] for row in curve if row["prediction"]["mse"] <= (1 + RISK_TOL) * pred_ref)
    gen = next((row["d"] for row in curve if row["generation"]["path_es"] <= (1 + RISK_TOL) * gen_ref
                and all(row["generation"][k] <= limit for k, limit in GEN_LIMITS.items())), None)
    val_baseline = prediction(val)
    del val
    dev = standardized("dev_test")
    return {"channels": C, "d_predict": pred, "d_generate": gen, "d_intervene": None,
            "validation_curve": curve, "validation_reference": {"mse": pred_ref, "path_es": gen_ref},
            "validation_persistence": val_baseline, "dev_prediction": prediction(dev, pred),
            "dev_persistence": prediction(dev), "dev_generation": generation(dev, gen) if gen is not None else None,
            "origin_counts": {rec.name: {"validation": len(_origins(rec.validation)),
                                          "dev_test": len(_origins(rec.dev_test))} for rec in records}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    records = data.load_development(args.root)
    digest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))["contract_sha256"]
    results = []
    for C in data.TIERS:
        row = _scan_tier(records, C)
        results.append(row)
        print(f"[Z1] C={C} d_predict={row['d_predict']} d_generate={row['d_generate']}", flush=True)
    payload = {"schema": "magi_v2.z1_dimension_scan.v1", "n_animals": 1, "contract_sha256": digest,
               "scope": "ZAPBench released fluorescence, within-condition development splits only",
               "dt_s_nominal": data.DT_S, "horizons_s": [h * data.DT_S for h in data.HORIZON_FRAMES],
               "ranks": data.RANKS, "seed": data.SEED, "risk_relative_tolerance": RISK_TOL,
               "generation_discrepancy_limits": GEN_LIMITS, "generation_lags_frames": LAGS,
               "generation_draws": N_DRAWS, "generation_spatial_cells": N_SPATIAL,
               "information_at_origin": "one fluorescence vector; no future covariates or assimilation",
               "generation_observation_model": "rank-d decode; no independent full-rank residual",
               "tiers": results, "elapsed_s": time.perf_counter() - start}
    args.output.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

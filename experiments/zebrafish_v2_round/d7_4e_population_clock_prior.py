"""D7.4e development-only LOAO: share covariance, not point forecasts.

Toyoshima 24 recordings / 21 animals, one 10H prefix regime. Use a causal
4 Hz grid for the exact same 20/25/30 s forecast horizons for every animal.
All six arms calibrate and score the same 9D persistence residuals. Atlas
and unlabeled temporal axes are comparison arms; neither is used by the
invariant donors. No external or Virgin-93 evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import nnls

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
for directory in (REPO_ROOT, REPO_ROOT / "experiments" / "decoder_realization_round"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decoder import MultiAnimalChartAtlas, block_diag_orth  # noqa: E402
from decoder.continuous_time_prior import causal_resample_sequence  # noqa: E402
from d7_1_2_toyoshima_transfer import _load_toyoshima_all_24, _prepare_regime_view  # noqa: E402

SEED = 20261207
HORIZONS_S = np.array([20, 25, 30])
OFFSETS = HORIZONS_S * 4
GAMMA = 0.5
D = 3
N = 9
LENGTHSCALES_S = (2.5, 10.0, 30.0)
ARMS = ("local", "population_isotropic", "population_temporal", "population_spectral",
        "label_anchored", "label_free_alignment")
REFERENCES = ("local", "population_isotropic", "label_anchored")


def _errors(x: np.ndarray, lo: int, hi: int) -> np.ndarray:
    idx = np.arange(lo, hi - OFFSETS[-1], 20)  # common physical 5 s origin stride
    if idx.size < 2:
        raise ValueError(f"Insufficient origins on physical interval [{lo / 4:g}, {hi / 4:g}) s")
    return (x[idx[:, None] + OFFSETS] - x[idx, None]).reshape(-1, N)


def _moment(e: np.ndarray) -> np.ndarray:
    # Forecast mean is fixed to persistence, not retrospectively recentered.
    return (e.T @ e) / len(e)


def _axes(x_fit: np.ndarray) -> tuple[np.ndarray, bool]:
    centered = x_fit - x_fit.mean(axis=0)
    lag = centered[:-20].T @ centered[20:]
    eig, axes = np.linalg.eigh((lag + lag.T) * 0.5)
    projected = centered @ axes
    skew = np.mean(projected ** 3, axis=0) / np.maximum(np.mean(projected ** 2, axis=0), 1e-12) ** 1.5
    # Deterministic fit-only sign rule, not a claim of identifiable axes.
    axes *= np.where(skew < 0, -1.0, 1.0)
    ambiguous = np.any(np.diff(eig) < 1e-3 * max(np.max(np.abs(eig)), 1e-12)) or np.any(np.abs(skew) < 0.1)
    return axes, bool(ambiguous)


def _record(rec: dict) -> dict:
    p = _prepare_regime_view(rec, "10H")
    fs, fe, cs, ce, ts, te = (p[k] for k in ("fs", "fe", "cs", "ce", "ts", "te"))
    hz = rec["rate_hz"]
    x = causal_resample_sequence(p["x"][fs:te], hz, 4.0)
    # At grid index j the latest source sample is floor(j * hz / 4).
    def on_grid(t: int) -> int:
        return min(len(x), int(np.ceil((t - fs) * 4.0 / hz - 1e-12)))
    fit_end = on_grid(fe)
    cal = _errors(x, on_grid(cs), on_grid(ce))
    test = _errors(x, on_grid(ts), on_grid(te))
    L = _moment(_errors(x, 0, fit_end))
    L += np.eye(N) * max(1e-8, 1e-3 * np.trace(L) / N)
    axes, ambiguous = _axes(x[:fit_end])
    return {"animal": rec["animal_id"], "record": rec["record_id"],
            "V": p["chart"].components_, "labels": rec["labels"],
            "local": L, "cal": cal, "test": test, "axes": axes, "ambiguous": ambiguous,
            "donor_cov": _moment(cal), "grid_spans": [[0, fit_end], [on_grid(cs), on_grid(ce)],
                                                         [on_grid(ts), on_grid(te)]]}


def _animal_mean(values: list[np.ndarray], animals: list[str]) -> np.ndarray:
    return np.mean([np.mean([v for v, a in zip(values, animals) if a == aid], axis=0)
                    for aid in sorted(set(animals))], axis=0)


def _invariants(cov: np.ndarray) -> list[np.ndarray]:
    K = np.einsum("iaja->ij", cov.reshape(D, D, D, D)) / D
    sd = np.sqrt(np.maximum(np.diag(K), 1e-12))
    dist = np.abs(HORIZONS_S[:, None] - HORIZONS_S)
    bank = np.stack([np.exp(-dist / tau) for tau in LENGTHSCALES_S])
    weights, _ = nnls(bank.reshape(len(bank), -1).T, (K / np.outer(sd, sd)).ravel())
    smooth = np.einsum("k,kij->ij", weights / weights.sum(), bank) * np.outer(sd, sd)
    return [np.eye(N) * np.trace(cov) / N, np.kron(K, np.eye(D)), np.kron(smooth, np.eye(D))]


def _rotate(cov: np.ndarray, axes: np.ndarray) -> np.ndarray:
    B = block_diag_orth(axes, n_blocks=3)
    return B.T @ cov @ B


def _score(cov: np.ndarray, cal: np.ndarray, test: np.ndarray) -> dict:
    L = np.linalg.cholesky(cov)
    cal_m = np.sum(np.linalg.solve(L, cal.T) ** 2, axis=0)
    # Same target-calibration rule for all arms, no held-out scores in scale/q90.
    scale = max(1e-8, float(cal_m.mean()) / N)
    q_index = min(len(cal), int(np.ceil(0.90 * (len(cal) + 1)))) - 1
    q = max(1e-8, float(np.partition(cal_m, q_index)[q_index]) / scale)
    d2 = np.sum(np.linalg.solve(L, test.T) ** 2, axis=0) / scale
    logdet = float(2 * np.sum(np.log(np.diag(L))) + N * np.log(scale))
    return {"nll_9d": float(0.5 * (N * np.log(2 * np.pi) + logdet + d2.mean())),
            "coverage90": float(np.mean(d2 <= q)), "log_radius_per_dim": float(0.5 * (logdet / N + np.log(q))),
            "cal_scale": scale, "q90": q}


def run() -> dict:
    t0 = time.perf_counter()
    records = [_record(rec) for rec in _load_toyoshima_all_24()]
    ids = sorted({rec["animal"] for rec in records})
    rng = np.random.default_rng(SEED)
    rows, max_invariant_error = [], 0.0
    for aid in ids:
        donors = [rec for rec in records if rec["animal"] != aid]
        animals = [rec["animal"] for rec in donors]
        atlas = MultiAnimalChartAtlas(dim=D, n_gpa_iters=6).fit(donors)
        def anchored(rec: dict) -> np.ndarray:
            return atlas.align_animal(rec["V"], rec["labels"], mode="label_procrustes")["R"]
        covs = [rec["donor_cov"] for rec in donors]
        invariant = _invariants(_animal_mean(covs, animals))
        rotated = [_rotate(c, np.linalg.qr(rng.standard_normal((D, D)))[0]) for c in covs]
        invariance = _invariants(_animal_mean(rotated, animals))
        max_invariant_error = max(max_invariant_error, *(float(np.max(np.abs(a - b)))
                                                        for a, b in zip(invariant, invariance)))
        label = _animal_mean([_rotate(c, anchored(rec)) for c, rec in zip(covs, donors)], animals)
        free = _animal_mean([_rotate(c, rec["axes"]) for c, rec in zip(covs, donors)], animals)
        for rec in records:
            if rec["animal"] != aid:
                continue
            local = rec["local"]
            candidates = [local, *((1 - GAMMA) * local + GAMMA * prior for prior in (
                *invariant, _rotate(label, anchored(rec).T), _rotate(free, rec["axes"].T),
            ))]
            rows.append({"animal": aid, "record": rec["record"], "grid_spans": rec["grid_spans"],
                         "cal_origins": len(rec["cal"]), "test_origins": len(rec["test"]),
                         "label_free_ambiguous": rec["ambiguous"],
                         "scores": {arm: _score(K, rec["cal"], rec["test"]) for arm, K in zip(ARMS, candidates)}})
    if max_invariant_error >= 1e-9:
        raise RuntimeError(f"Invariant population prior rotated by {max_invariant_error:.3g}")
    metrics = ("nll_9d", "coverage90", "log_radius_per_dim")
    animal_scores = {arm: np.array([[np.mean([r["scores"][arm][metric] for r in rows if r["animal"] == aid])
                                    for metric in metrics] for aid in ids]) for arm in ARMS}
    aggregate = {arm: dict(zip(metrics, values.mean(axis=0).tolist())) for arm, values in animal_scores.items()}
    indices = rng.integers(len(ids), size=(2000, len(ids)))
    paired = {}
    for ref in REFERENCES:
        paired[ref] = {}
        for arm in ARMS:
            diff = animal_scores[arm][:, 0] - animal_scores[ref][:, 0]
            lo, hi = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
            paired[ref][arm] = {"mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}
    return {"schema": "magi_v2.d7_4e_population.v1", "scope": "Toyoshima development-only, no external evidence",
            "n_recordings": len(records), "n_animals": len(ids), "n_donors_per_fold": len(ids) - 1,
            "regime": "10H", "grid_hz": 4, "horizons_s": HORIZONS_S.tolist(), "origin_stride_s": 5,
            "mean": "shared persistence", "population_weight": GAMMA, "spectral_kernel_scales_s": LENGTHSCALES_S,
            "paired_estimand": "NLL arm minus reference, equally weighted animal bootstrap (descriptive)",
            "invariant_max_rotation_error": max_invariant_error,
            "aggregate": aggregate, "paired_nll": paired, "rows": rows,
            "elapsed_s": time.perf_counter() - t0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[D7.4e] {result['n_recordings']} records / {result['n_animals']} animals, "
          f"max rotation error={result['invariant_max_rotation_error']:.3g}")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()

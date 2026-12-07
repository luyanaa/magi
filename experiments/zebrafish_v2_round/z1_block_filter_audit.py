"""Synthetic Z1.3–5 audit: dense reference and bounded-state observation stress."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder.zebrafish_observation_filter import (  # noqa: E402
    position_velocity_calcium_step, update_latent_blocks,
)

SEED = 20261207
D_GLOBAL = 8
D_REGIONAL = 8
D = D_GLOBAL + D_REGIONAL
N_REGIONS = 294
TAU_S = 2.4
BLOCK_ROWS = 1024
TOL = 1e-9


def _geometry(C: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    region = np.arange(C) % N_REGIONS
    V = np.zeros((C, D))
    V[:, :D_GLOBAL] = rng.normal(scale=0.3, size=(C, D_GLOBAL))
    # Eight super-regional states, not one state for each atlas label.
    V[np.arange(C), D_GLOBAL + region % D_REGIONAL] = rng.normal(scale=0.5, size=C)
    return V, region


def _transition(dt: float, optical: bool) -> tuple[np.ndarray, np.ndarray]:
    return position_velocity_calcium_step(np.diag(np.linspace(0.15, 0.45, D)), np.eye(D) * 0.8,
                                          np.eye(D) * 0.12, dt, TAU_S if optical else None)


def _blocks(V: np.ndarray, y: np.ndarray, r: np.ndarray, available: np.ndarray, optical: bool):
    for lo in range(0, len(V), BLOCK_ROWS):
        sl = slice(lo, min(lo + BLOCK_ROWS, len(V)))
        H = np.zeros((sl.stop - sl.start, D * (3 if optical else 2)))
        field = slice(2 * D, 3 * D) if optical else slice(0, D)
        H[:, field] = V[sl]
        yield H, y[sl], r[sl], available[sl]


def _dense(mean: np.ndarray, P: np.ndarray, H: np.ndarray, y: np.ndarray,
           r: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    if len(y) == 0:
        return mean, P, 0.0
    ph = P @ H.T
    v = y - H @ mean
    F = cho_factor(np.diag(r) + H @ ph, lower=True)
    gain_T = cho_solve(F, ph.T)
    # Joseph covariance form, independent of the latent precision update.
    L = np.eye(mean.size) - gain_T.T @ H
    return (mean + gain_T.T @ v, L @ P @ L.T + (gain_T.T * r) @ gain_T,
            float(v @ cho_solve(F, v)))


def _small(optical: bool) -> dict:
    rng = np.random.default_rng(SEED)
    V, region = _geometry(N_REGIONS, rng)
    r = np.linspace(0.015, 0.06, len(V))
    m = D * (3 if optical else 2)
    emit = slice(2 * D, 3 * D) if optical else slice(0, D)
    estimates = [np.zeros(m), np.zeros(m)]
    covs = [np.eye(m), np.eye(m)]
    state = np.zeros(3 * D)
    errors, phase = [], []
    hidden_rmse, predictive_rmse, nis_per_observation = [], [], []
    hidden_invariant = True
    for t in range(32):
        dt = (0.9141, 1.8282, 0.45705)[t % 3]
        A_true, Q_true = _transition(dt, optical=True)
        state = A_true @ state + rng.multivariate_normal(np.zeros(3 * D), Q_true)
        fluorescence = V @ state[2 * D:]
        y = fluorescence + np.sqrt(r) * rng.standard_normal(len(V))
        observed = (region + t) % 3 != 0
        if 8 <= t < 15:
            phase.append("region_blackout")
            observed &= region >= N_REGIONS // 3
        elif 15 <= t < 19:
            phase.append("all_missing")
            observed[:] = False
        else:
            phase.append("recovery" if t >= 19 else "intermittent")
        A, Q = _transition(dt, optical)
        means = [A @ x for x in estimates]
        Ps = [A @ P @ A.T + Q for P in covs]
        predictive_rmse.append(float(np.sqrt(np.mean((V @ means[0][emit] - fluorescence)**2))))
        mu, P, nis, n = update_latent_blocks(means[0], Ps[0], _blocks(V, y, r, observed, optical))
        H = next(_blocks(V, y, r, observed, optical))[0]
        dm, dp, dn = _dense(means[1], Ps[1], H[observed], y[observed], r[observed])
        errors.append([np.max(np.abs(means[0] - means[1])), np.max(np.abs(Ps[0] - Ps[1])),
                       np.max(np.abs(mu - dm)), np.max(np.abs(P - dp)), abs(nis - dn) / max(1, abs(dn))])
        corrupted = np.where(observed, y, np.nan)
        cm, cp, cn, cc = update_latent_blocks(means[0], Ps[0], _blocks(V, corrupted, r, observed, optical))
        hidden_invariant &= (np.array_equal(mu, cm) and np.array_equal(P, cp) and (nis, n) == (cn, cc))
        if not observed.any():
            hidden_invariant &= (np.array_equal(mu, means[0]) and np.array_equal(P, Ps[0]) and nis == n == 0)
        else:
            nis_per_observation.append(nis / n)
        hidden_rmse.append(float(np.sqrt(np.mean((V[~observed] @ mu[emit] - fluorescence[~observed])**2))))
        estimates, covs = [mu, dm], [P, dp]
    return {"state_dim": m, "max_dense_error": np.max(errors, axis=0).tolist(),
            "masked_input_invariance_and_empty_update": bool(hidden_invariant),
            "predictive_fluorescence_rmse_mean": float(np.mean(predictive_rmse)),
            "hidden_fluorescence_rmse_by_phase": {
                p: float(np.mean([value for pp, value in zip(phase, hidden_rmse) if pp == p]))
                for p in ("intermittent", "region_blackout", "all_missing", "recovery")},
            "mean_nis_per_observation": float(np.mean(nis_per_observation))}


def _stress() -> dict:
    C = 71721
    rng = np.random.default_rng(SEED)
    V, _ = _geometry(C, rng)
    y = rng.standard_normal(C) * 0.2
    r, mask = np.full(C, 0.04), np.ones(C, dtype=bool)
    m = 3 * D
    A, Q = _transition(0.9141, optical=True)
    t0 = time.perf_counter()
    mu, P, nis, n = update_latent_blocks(np.zeros(m), A @ A.T + Q, _blocks(V, y, r, mask, optical=True))
    return {"channels": C, "state_dim": m, "observed": n, "elapsed_s": time.perf_counter() - t0,
            "cell_position_loadings_bytes": V.nbytes, "max_dense_block_loading_bytes": BLOCK_ROWS * m * 8,
            "hypothetical_dense_innovation_bytes": C * C * 8, "nis_per_observation": nis / n,
            "finite": bool(np.isfinite(mu).all() and np.isfinite(P).all() and np.isfinite(nis)),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    small = {"direct": _small(False), "explicit_calcium": _small(True)}
    stress = _stress()
    passed = all(max(x["max_dense_error"]) < TOL and x["masked_input_invariance_and_empty_update"]
                 for x in small.values()) and stress["finite"] and stress["observed"] == stress["channels"]
    payload = {"schema": "magi_v2.z1_block_filter_audit.v1", "scope": "synthetic engineering audit only",
               "seed": SEED, "state_ledger": {"observation_labels": N_REGIONS, "global_positions": D_GLOBAL,
               "regional_positions": D_REGIONAL, "velocity": D, "shared_optical": D, "anchors": 0},
               "dense_channels": N_REGIONS, "error_order": ["pred_mean", "pred_cov", "post_mean", "post_cov", "nis_rel"],
               "dense_reference": small, "stress": stress, "passed": passed}
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Z1 filter] C={N_REGIONS} max error={max(max(x['max_dense_error']) for x in small.values()):.3g}; "
          f"C={stress['channels']} m={stress['state_dim']} {stress['elapsed_s']:.3f}s; pass={passed}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

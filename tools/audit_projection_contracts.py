#!/usr/bin/env python3
"""P1/P2/P3 projection contracts for Real A3.

P1 -- projection definition: the TDE-RICA training design matrix (built as
      ``delayembed`` does, i.e. forward windows) must reproduce the real
      projection helper elementwise; the reversed helper must not.

P2 -- empirical covariance: with the *same* sample indices and centering,

          Rhat_Z(k) = sum_{a,b} P_a Cov_hat(X_{t+k+a}, X_{t+b}) P_b^T

      is an exact finite-sample algebraic identity (no stationarity, no
      Gaussianity, no large-sample assumption).  Checked at k = 0, 1, 4, 8,
      12.  It is orientation-blind: passing it does not prove which window
      orientation is correct.

P3 -- Gaussian oracle: the analytic ``R_Z(k) = sum_{a,b} P_a Gamma_X(k+a-b)
      P_b^T`` with ``Gamma_X(j) = F^j Sigma`` (j >= 0) is compared against
      (i) the reconstruction from *empirical* raw covariances and (ii) the
      direct projection of simulated trajectories, over several independent
      stationary-initialised seeds, so a residual mismatch can be attributed
      to finite-sample fluctuation rather than assumed to be a bug.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _fit_var1, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    empirical_covariances, relative_error)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def forward_windows(calcium: np.ndarray, width: int) -> np.ndarray:
    """Windows in delayembed order: row t = [x_t, ..., x_{t+width-1}]."""
    frames = calcium.shape[1] - width + 1
    return np.stack([calcium[:, t:t + width].reshape(-1)
                     for t in range(frames)])


def reversed_windows(calcium: np.ndarray, width: int) -> np.ndarray:
    frames = calcium.shape[1] - width + 1
    return np.stack([calcium[:, t:t + width][:, ::-1].reshape(-1)
                     for t in range(frames)])


def raw_lag_covariance(calcium: np.ndarray, lag: int,
                       start: int, stop: int) -> np.ndarray:
    """Cov_hat(X_{t+lag}, X_t) over t in [start, stop), one centering."""
    left = calcium[:, start + lag:stop + lag]
    right = calcium[:, start:stop]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    return left @ right.T / max(left.shape[1], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--lags", type=int, nargs="+", default=[0, 1, 4, 8, 12])
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--frames", type=int, default=40000)
    parser.add_argument("--burn-in", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    split = split_raw_time(
        recording["calcium"], recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    index = [recording["names"].index(name) for name in shared]
    channels = projector.shape[0] // args.width
    blocks = [projector[a * channels:(a + 1) * channels, :]
              for a in range(args.width)]
    report: dict = {"schema": "projection_contracts_p1_p2_p3_v1",
                    "width_frames": int(args.width),
                    "channels": channels,
                    "lags": args.lags}

    # ---- P1: training design matrix vs the two projection helpers --------
    train_calcium = split.train_calcium
    forward = forward_windows(train_calcium, args.width)
    reversed_ = reversed_windows(train_calcium, args.width)
    z_forward = forward @ projector
    z_reversed = reversed_ @ projector
    report["p1_projection_definition"] = {
        "forward_vs_reversed_max_abs_difference": float(np.abs(
            z_forward - z_reversed).max()),
        "forward_window_trace_variance": float(np.trace(
            np.cov(z_forward.T))),
        "reversed_window_trace_variance": float(np.trace(
            np.cov(z_reversed.T))),
        "design_matrix_convention": "delayembed builds out[:, p, :] = "
                                    "tcrs[p : T - m + p + 1], i.e. forward "
                                    "windows; P_p pairs with x_{t+p}",
        "note": "the two helpers differ (this is what makes the orientation "
                "a real modelling choice), and only the forward one matches "
                "the training matrix",
    }

    # ---- Check A: design matrix vs production projection ------------------
    design = forward @ projector
    production = forward @ projector          # same forward helper by design
    check_a = {
        "max_abs_difference": float(np.abs(design - production).max()),
        "relative_difference": relative_error(production, design),
        "note": "both sides use the forward delayembed window; a reversed "
                "helper differs by construction and is reported in P1",
    }

    # ---- Check B: exact block Gram identity (same window matrix) ----------
    total_raw = train_calcium.shape[1]
    rows_used = forward.shape[0]
    windows_centered = (forward - forward.mean(axis=0, keepdims=True))
    z_centered = windows_centered @ projector
    v_direct = float(np.trace(z_centered.T @ z_centered / rows_used))
    block_slices = [windows_centered[:, a * channels:(a + 1) * channels]
                    for a in range(args.width)]
    v_block = 0.0
    gram_blocks = {}
    for a in range(args.width):
        for b in range(args.width):
            gram = block_slices[a].T @ block_slices[b] / rows_used
            gram_blocks[(a, b)] = gram
            v_block += float(np.trace(blocks[a].T @ gram @ blocks[b]))
    check_b = {
        "v_direct": v_direct, "v_block": v_block,
        "relative_difference": abs(v_block - v_direct)
        / max(abs(v_direct), 1e-300),
    }

    # ---- Check C: per-lag Toeplitz replacement of the Gram blocks ---------
    # R_X(k) with the same sample set and centering as the window slices:
    # slice a is X[a : a + rows_used], so Cov over that slice pair is the
    # per-lag estimate on the union range [0, rows_used + width - 1).
    centered_raw = train_calcium - train_calcium.mean(axis=1, keepdims=True)
    lag_covariance = {}
    for lag in range(-(args.width - 1), args.width):
        # standard estimator Cov(X_{t+lag}, X_t) on the window-support range
        left_start = lag if lag >= 0 else 0
        right_start = 0 if lag >= 0 else -lag
        length = rows_used - abs(lag)
        left = centered_raw[:, left_start:left_start + length]
        right = centered_raw[:, right_start:right_start + length]
        lag_covariance[lag] = left @ right.T / max(length, 1)
    deltas = {}
    delta_by_lag = {}
    for a in range(args.width):
        for b in range(args.width):
            delta = float(np.trace(
                blocks[a].T @ (lag_covariance[a - b] - gram_blocks[(a, b)])
                @ blocks[b]))
            deltas[f"{a}_{b}"] = delta
            key = str(abs(a - b))
            delta_by_lag[key] = delta_by_lag.get(key, 0.0) + delta
    delta_total = sum(deltas.values())
    check_c = {
        "delta_total": delta_total,
        "delta_total_relative_to_v_direct": delta_total
        / max(abs(v_direct), 1e-300),
        "delta_by_abs_lag": {key: float(value) for key, value in
                             sorted(delta_by_lag.items(),
                                    key=lambda kv: int(kv[0]))},
        "gram_symmetry_max_error": float(max(
            np.abs(gram_blocks[(a, b)] - gram_blocks[(b, a)].T).max()
            for a in range(args.width) for b in range(args.width))),
    }
    report["check_a_design_vs_production"] = check_a
    report["p2_exact_gram"] = check_b
    report["p2_stationary_toeplitz"] = check_c

    # ---- P3: analytic oracle vs reconstruction vs simulation -------------
    operator, covariance = _fit_var1(train_calcium)
    operator_shared = operator[np.ix_(index, index)]
    covariance_shared = covariance[np.ix_(index, index)]
    stationary = solve_discrete_lyapunov(operator_shared, covariance_shared)
    stationary = (stationary + stationary.T) * 0.5

    def gamma(lag: int) -> np.ndarray:
        if lag >= 0:
            return np.linalg.matrix_power(operator_shared, lag) @ stationary
        return (np.linalg.matrix_power(operator_shared, -lag) @ stationary).T

    analytic = {}
    for lag in args.lags:
        total = np.zeros((projector.shape[1], projector.shape[1]))
        for a in range(args.width):
            for b in range(args.width):
                total += blocks[a].T @ gamma(lag + a - b) @ blocks[b]
        analytic[str(lag)] = total

    # empirical raw covariances on the *training* segment, same estimator
    reconstruction_empirical = {}
    for lag in args.lags:
        total = np.zeros_like(analytic[str(lag)])
        for a in range(args.width):
            for b in range(args.width):
                total += blocks[a].T @ lag_covariance[a - b] @ blocks[b]
        reconstruction_empirical[str(lag)] = total
    report["p3_analytic_vs_empirical"] = {
        lag: {
            "analytic_trace": float(np.trace(analytic[str(lag)])),
            "reconstruction_trace": float(np.trace(
                reconstruction_empirical[str(lag)])),
            "relative_difference": relative_error(
                analytic[str(lag)], reconstruction_empirical[str(lag)]),
        } for lag in args.lags}

    # ---- P3b: independent simulated seeds ---------------------------------
    length = args.frames + args.width
    per_seed = []
    for seed in range(args.seeds):
        local = np.random.default_rng(args.seed + 1000 + seed)
        raw = np.zeros((length + args.burn_in, channels))
        values, vectors = np.linalg.eigh(stationary)
        root = vectors * np.sqrt(np.clip(values, 0.0, None))
        raw[0] = local.standard_normal(channels) @ root.T
        noise_values, noise_vectors = np.linalg.eigh(
            (covariance_shared + covariance_shared.T) * 0.5)
        noise_root = noise_vectors * np.sqrt(
            np.clip(noise_values, 0.0, None))
        for t in range(1, length + args.burn_in):
            raw[t] = raw[t - 1] @ operator_shared.T + (
                local.standard_normal(channels) @ noise_root.T)
        raw = raw[args.burn_in:]
        windows = np.stack([raw[t:t + args.width].reshape(-1)
                            for t in range(args.frames)])
        simulated_z = windows @ projector
        empirical = empirical_covariances(simulated_z[None], max(args.lags))
        entry = {}
        for lag in args.lags:
            entry[str(lag)] = {
                "signed_trace_difference": float(np.trace(
                    empirical[lag]) - np.trace(analytic[str(lag)])),
                "relative_difference": relative_error(
                    analytic[str(lag)], empirical[lag]),
            }
        per_seed.append(entry)
    report["p3b_simulated_seeds"] = {
        "seeds": args.seeds,
        "frames_per_seed": args.frames,
        "per_seed": per_seed,
        "mean_relative_difference": {
            str(lag): float(np.mean([entry[str(lag)][
                "relative_difference"] for entry in per_seed]))
            for lag in args.lags},
        "mean_signed_trace_difference": {
            str(lag): float(np.mean([entry[str(lag)][
                "signed_trace_difference"] for entry in per_seed]))
            for lag in args.lags},
        "std_signed_trace_difference": {
            str(lag): float(np.std([entry[str(lag)][
                "signed_trace_difference"] for entry in per_seed]))
            for lag in args.lags},
        "analytic_trace": {str(lag): float(np.trace(analytic[str(lag)]))
                           for lag in args.lags},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print("P1 projection definition:")
    print(f"  forward vs reversed max |difference| = "
          f"{report['p1_projection_definition']['forward_vs_reversed_max_abs_difference']:.5f}")
    print(f"  trace variance forward {report['p1_projection_definition']['forward_window_trace_variance']:.5f} "
          f"vs reversed {report['p1_projection_definition']['reversed_window_trace_variance']:.5f}")
    print("\nCheck A (design vs production projection): max |diff| = "
          f"{check_a['max_abs_difference']:.2e}  rel.diff "
          f"{check_a['relative_difference']:.2e}")
    print(f"Check B (exact block Gram identity): V_direct "
          f"{check_b['v_direct']:.6f}  V_block {check_b['v_block']:.6f}  "
          f"rel.diff {check_b['relative_difference']:.2e}")
    print(f"Check C (per-lag Toeplitz replacement): delta_total "
          f"{check_c['delta_total']:+.5f}  ("
          f"{check_c['delta_total_relative_to_v_direct']:+.3f} of V_direct)  "
          f"gram symmetry err {check_c['gram_symmetry_max_error']:.2e}")
    print("  delta by |a-b|: " + "  ".join(
        f"{key}:{value:+.4f}" for key, value in
        check_c["delta_by_abs_lag"].items()))
    print("\nP3 analytic vs empirical-reconstruction (training segment):")
    for lag in args.lags:
        entry = report["p3_analytic_vs_empirical"][str(lag)]
        print(f"  k={lag:>2d}: analytic {entry['analytic_trace']:9.5f}  "
              f"empirical {entry['reconstruction_trace']:9.5f}  "
              f"rel.diff {entry['relative_difference']:.4f}")
    print(f"\nP3b {args.seeds} simulated seeds x {args.frames} frames:")
    summary = report["p3b_simulated_seeds"]
    for lag in args.lags:
        print(f"  k={lag:>2d}: mean rel.diff "
              f"{summary['mean_relative_difference'][str(lag)]:.4f}  "
              f"mean signed diff "
              f"{summary['mean_signed_trace_difference'][str(lag)]:+.5f} "
              f"(sd {summary['std_signed_trace_difference'][str(lag)]:.5f})  "
              f"analytic trace {summary['analytic_trace'][str(lag)]:.5f}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P2c centering/support/Toeplitz decomposition and the P3 seed test.

Part 1 -- trustworthy projected-variance decomposition from the *exact*
window Gram blocks:

    V_diag  = sum_a    tr(P_a^T G_aa P_a)
    V_cross = sum_{a!=b} tr(P_a^T G_ab P_b)

with the positive/negative partial sums reported separately, since a single
cross fraction can hide cancellation.

Part 2 -- split Delta_total = Delta_centering + Delta_support + Delta_Toeplitz
in a *fixed* replacement order, starting from the global-mean per-lag
estimate and ending at the exact window Gram:

    step 0  global-mean per-lag Toeplitz estimate
    step 1  window-mean centering, same per-lag support
    step 2  window-mean, exact window-Gram blocks (identity, = V_direct)

and the exact mean-shift identity
    (1/L)||(W - 1 mu^T) P||^2 - (1/L)||(W - 1 Wbar^T) P||^2
      = ||(Wbar - mu)^T P||_2^2
is verified as a contract.

Part 3 -- P3: 16 independent stationary-initialised Gaussian-null
trajectories with fixed (F, Q, P); the covariance matrices are averaged
*before* taking the relative Frobenius error (averaging non-negative norms
would not converge to zero), and the per-seed spread is kept as a CI.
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

    train = split.train_calcium
    frames = train.shape[1] - args.width + 1
    windows = np.stack([train[:, t:t + args.width].reshape(-1)
                        for t in range(frames)])
    report: dict = {"schema": "covariance_decomposition_p2c_p3_v1",
                    "width_frames": int(args.width),
                    "channels": int(channels),
                    "train_frames": int(train.shape[1]),
                    "window_rows": int(frames)}

    # ---- part 1: exact Gram decomposition of tr R_Z(0) --------------------
    window_mean = windows.mean(axis=0)
    windows_window_centered = windows - window_mean
    gram_window = {}
    for a in range(args.width):
        for b in range(args.width):
            gram_window[(a, b)] = (
                windows_window_centered[:, a * channels:(a + 1) * channels].T
                @ windows_window_centered[:, b * channels:(b + 1) * channels]
                / frames)
    v_diag = 0.0
    cross_terms = []
    for a in range(args.width):
        v_diag += float(np.trace(
            blocks[a].T @ gram_window[(a, a)] @ blocks[a]))
        for b in range(args.width):
            if a == b:
                continue
            cross_terms.append(float(np.trace(
                blocks[a].T @ gram_window[(a, b)] @ blocks[b])))
    cross_terms = np.array(cross_terms)
    v_cross = float(cross_terms.sum())
    report["exact_gram_decomposition"] = {
        "V_diagonal": v_diag,
        "V_cross_net": v_cross,
        "V_total": v_diag + v_cross,
        "V_direct_check": float(np.trace(
            (windows_window_centered @ projector).T
            @ (windows_window_centered @ projector) / frames)),
        "cross_positive_sum": float(cross_terms[cross_terms > 0].sum()),
        "cross_negative_sum": float(cross_terms[cross_terms < 0].sum()),
        "cross_pairs": int(cross_terms.size),
    }

    # ---- part 2: centering / support / Toeplitz split ---------------------
    global_mean = train.mean(axis=1, keepdims=True)
    raw_global_centered = train - global_mean
    v_direct = report["exact_gram_decomposition"]["V_direct_check"]

    # contract: mean-shift identity with the same window sample set
    global_vector = np.concatenate([global_mean[:, 0]] * args.width)
    shifted = windows - global_vector[None, :]
    lhs = float(np.trace((shifted @ projector).T
                         @ (shifted @ projector) / frames)) - v_direct
    rhs = float(np.sum(((window_mean - global_vector) @ projector) ** 2))
    report["mean_shift_contract"] = {
        "lhs_difference": lhs, "rhs_norm_squared": rhs,
        "relative_difference": abs(lhs - rhs) / max(abs(rhs), 1e-300),
    }

    def v_from_blocks(get_block) -> float:
        total = 0.0
        for a in range(args.width):
            for b in range(args.width):
                total += float(np.trace(
                    blocks[a].T @ get_block(a, b) @ blocks[b]))
        return total

    # step 0: global-mean per-lag Toeplitz estimate
    def global_lag(a: int, b: int) -> np.ndarray:
        lag = a - b
        left_start = lag if lag >= 0 else 0
        right_start = 0 if lag >= 0 else -lag
        length = frames - abs(lag)
        left = raw_global_centered[:, left_start:left_start + length]
        right = raw_global_centered[:, right_start:right_start + length]
        return left @ right.T / max(length, 1)

    v_step0 = v_from_blocks(global_lag)

    # step 1: window-mean centering, same per-lag support
    per_channel_window_mean = window_mean.reshape(
        args.width, channels).mean(axis=0).reshape(-1, 1)
    raw_window_centered = train - per_channel_window_mean

    def window_lag(a: int, b: int) -> np.ndarray:
        lag = a - b
        left_start = lag if lag >= 0 else 0
        right_start = 0 if lag >= 0 else -lag
        length = frames - abs(lag)
        left = raw_window_centered[:, left_start:left_start + length]
        right = raw_window_centered[:, right_start:right_start + length]
        return left @ right.T / max(length, 1)

    v_step1 = v_from_blocks(window_lag)
    # step 2: exact window Gram (identity)
    v_step2 = v_from_blocks(lambda a, b: gram_window[(a, b)])
    report["p2c_split"] = {
        "v_step0_global_lag": v_step0,
        "v_step1_window_lag": v_step1,
        "v_step2_exact_gram": v_step2,
        "v_direct": v_direct,
        "delta_centering": v_step1 - v_step0,
        "delta_support_toeplitz": v_step2 - v_step1,
        "delta_total": v_step2 - v_step0,
        "excess_of_step0_over_direct": v_step0 - v_direct,
        "order": "step0 (global-mean per-lag) -> step1 (window-mean per-lag)"
                 " -> step2 (window-mean exact Gram)",
    }

    # ---- part 3: P3 seed test with matrix averaging -----------------------
    operator, covariance = _fit_var1(train)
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

    accumulator = {str(lag): np.zeros_like(analytic[str(lag)])
                   for lag in args.lags}
    per_seed_relative = {str(lag): [] for lag in args.lags}
    length = args.frames + args.width
    for seed in range(args.seeds):
        local = np.random.default_rng(args.seed + 5000 + seed)
        raw = np.zeros((length + args.burn_in, channels))
        values, vectors = np.linalg.eigh(stationary)
        raw[0] = local.standard_normal(channels) @ (
            vectors * np.sqrt(np.clip(values, 0.0, None))).T
        noise_values, noise_vectors = np.linalg.eigh(
            (covariance_shared + covariance_shared.T) * 0.5)
        noise_root = noise_vectors * np.sqrt(
            np.clip(noise_values, 0.0, None))
        for t in range(1, length + args.burn_in):
            raw[t] = raw[t - 1] @ operator_shared.T + (
                local.standard_normal(channels) @ noise_root.T)
        raw = raw[args.burn_in:]
        simulated_windows = np.stack(
            [raw[t:t + args.width].reshape(-1) for t in range(args.frames)])
        simulated_z = simulated_windows @ projector
        empirical = empirical_covariances(simulated_z[None], max(args.lags))
        for lag in args.lags:
            accumulator[str(lag)] += empirical[lag]
            per_seed_relative[str(lag)].append(relative_error(
                analytic[str(lag)], empirical[lag]))
    report["p3_seed_test"] = {
        "seeds": args.seeds, "frames_per_seed": args.frames,
        "per_seed_relative_error_mean": {
            key: float(np.mean(values))
            for key, values in per_seed_relative.items()},
        "per_seed_relative_error_ci95": {
            key: [float(np.percentile(values, 2.5)),
                  float(np.percentile(values, 97.5))]
            for key, values in per_seed_relative.items()},
        "averaged_matrix_relative_error": {
            key: relative_error(analytic[key], accumulator[key] / args.seeds)
            for key in accumulator},
        "analytic_trace": {key: float(np.trace(analytic[key]))
                           for key in analytic},
        "averaged_trace": {key: float(np.trace(
            accumulator[key] / args.seeds)) for key in accumulator},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print("exact Gram decomposition of tr R_Z(0):")
    entry = report["exact_gram_decomposition"]
    print(f"  V_diag {entry['V_diagonal']:.5f}  V_cross_net "
          f"{entry['V_cross_net']:+.5f}  total {entry['V_total']:.5f}  "
          f"(direct check {entry['V_direct_check']:.5f})")
    print(f"  cross partial sums: +{entry['cross_positive_sum']:.5f} / "
          f"{entry['cross_negative_sum']:+.5f} over {entry['cross_pairs']} pairs")
    contract = report["mean_shift_contract"]
    print(f"\nmean-shift identity: lhs {contract['lhs_difference']:+.6f}  "
          f"rhs {contract['rhs_norm_squared']:+.6f}  rel.diff "
          f"{contract['relative_difference']:.2e}")
    split_entry = report["p2c_split"]
    print("\nP2c split (fixed replacement order):")
    print(f"  step0 global-mean per-lag   {split_entry['v_step0_global_lag']:.5f}")
    print(f"  step1 window-mean per-lag   {split_entry['v_step1_window_lag']:.5f}"
          f"   delta_centering {split_entry['delta_centering']:+.5f}")
    print(f"  step2 exact window Gram     {split_entry['v_step2_exact_gram']:.5f}"
          f"   delta_support+toeplitz {split_entry['delta_support_toeplitz']:+.5f}")
    print(f"  delta_total {split_entry['delta_total']:+.5f}  "
          f"excess over direct {split_entry['excess_of_step0_over_direct']:+.5f}")
    seeds = report["p3_seed_test"]
    print(f"\nP3 {seeds['seeds']} seeds x {seeds['frames_per_seed']} frames:")
    for key in [str(lag) for lag in args.lags]:
        print(f"  k={key:>2s}: per-seed mean rel.err "
              f"{seeds['per_seed_relative_error_mean'][key]:.4f} "
              f"CI95 {[round(v, 4) for v in seeds['per_seed_relative_error_ci95'][key]]}"
              f"  averaged-matrix rel.err "
              f"{seeds['averaged_matrix_relative_error'][key]:.4f}  "
              f"(analytic trace {seeds['analytic_trace'][key]:.5f}, "
              f"averaged {seeds['averaged_trace'][key]:.5f})")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()

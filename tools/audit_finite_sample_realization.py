#!/usr/bin/env python3
"""Level 2 of the three-level covariance comparison, plus the null variance
mismatch audit.

Level 1 (exact analytic covariance) succeeded; Level 3 (real empirical
covariance) failed with ``rho(A) = 1.63 - 2.45``.  This tool supplies the
missing middle level: ``n_seeds`` independent Gaussian-null trajectories of
the *same* length as the real training segment (2814 frames), pushed through
the *same* empirical covariance estimator, Hankel window and realization
constructor, with the same order / ridge grid.  It reports
``P_null(rho(A) > 1)``, the rho distribution, the numerical rank and the
Hankel conditioning.

Two empirical covariance constructions are compared:

* ``per_lag``  -- per-lag estimates assembled into a block-Toeplitz matrix
  (the construction used so far; not PSD in general);
* ``gram``     -- the Gram matrix of aligned history windows, PSD by
  construction (the history covariance only; the shifted cross blocks still
  come from the lag estimates).

The variance audit checks whether the null reproduces the raw calcium and
projected occurrence variance: the fitted VAR's stationary covariance
``Gamma = F Gamma F^T + Q``, the analytic projected variance
``tr Cov(sum_d B_d X_{t-d})``, the real training occurrence variance and the
null's simulated occurrence variance.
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
    _block_matrix, projected_autocovariance)
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def per_lag_covariance(series: np.ndarray, max_lag: int) -> np.ndarray:
    centered = series - series.mean(axis=0, keepdims=True)
    frames, components = series.shape
    out = np.zeros((max_lag + 1, components, components))
    for k in range(max_lag + 1):
        out[k] = centered[k:].T @ centered[:frames - k] / (frames - k)
    return out


def gram_history_covariance(series: np.ndarray, past: int, future: int
                            ) -> dict[str, np.ndarray]:
    """Blocks of the (p+f)-window Gram matrix (PSD by construction)."""
    centered = series - series.mean(axis=0, keepdims=True)
    frames, components = series.shape
    length = past + future
    rows = frames - length + 1
    windows = np.zeros((rows, length * components))
    for index in range(rows):
        # window = [Z_{t-1} ... Z_{t-p}, Z_t ... Z_{t+f-1}]
        block = np.concatenate([
            centered[index + past - 1::-1][:past] if index + past - 1 >= 0
            else np.zeros((past, components)),
            centered[index + past:index + past + future]], axis=0)
        windows[index] = block.reshape(-1)
    gram = windows.T @ windows / max(rows, 1)
    size = components
    sigma_pp = gram[:past * size, :past * size]
    sigma_pf = gram[:past * size, past * size:]
    sigma_ff = gram[past * size:, past * size:]
    return {"sigma_pp": sigma_pp, "sigma_pf": sigma_pf,
            "sigma_ff": sigma_ff, "rows": rows}


def realization_from_blocks(sigma_pp: np.ndarray, sigma_pf: np.ndarray,
                            sigma_z_past: np.ndarray,
                            sigma_next_past: np.ndarray,
                            sigma_next_z: np.ndarray,
                            sigma_z0: np.ndarray, order: int,
                            jitter_scale: float) -> dict:
    """Predictor-state realization from supplied blocks."""
    components = sigma_z0.shape[0]
    jitter = jitter_scale * max(
        float(np.trace(sigma_pp)) / sigma_pp.shape[0], 1e-300)
    sigma_pp = sigma_pp + jitter * np.eye(sigma_pp.shape[0])
    prediction = np.linalg.solve(sigma_pp, sigma_pf).T
    sigma_aa = prediction @ sigma_pp @ prediction.T
    sigma_aa = (sigma_aa + sigma_aa.T) * 0.5
    values, vectors = np.linalg.eigh(sigma_aa)
    order_full = np.argsort(values)[::-1]
    values, vectors = values[order_full], vectors[:, order_full]
    rank_numeric = int(np.sum(values > 1e-10 * max(values[0], 1e-300)))
    order_effective = int(min(order, rank_numeric))
    if order_effective < 1:
        return {"order": 0, "rho_A": float("nan"),
                "rank_numeric": rank_numeric}
    values = np.maximum(values[:order_effective],
                        1e-12 * max(values[0], 1e-300))
    whitening = vectors[:, :order_effective] / np.sqrt(values)
    sigma_aa_next = prediction @ sigma_next_past @ prediction.T
    a_matrix = whitening.T @ sigma_aa_next @ whitening
    c_matrix = sigma_z_past @ prediction.T @ whitening
    omega = sigma_z0 - c_matrix @ c_matrix.T
    omega = (omega + omega.T) * 0.5
    covariance_next = whitening.T @ (prediction @ sigma_next_z) \
        - a_matrix @ c_matrix.T
    spectrum, vectors_omega = np.linalg.eigh(omega)
    inverse_omega = (vectors_omega / np.maximum(spectrum, 1e-300)) \
        @ vectors_omega.T
    gain = covariance_next @ inverse_omega
    closed_loop = a_matrix - gain @ c_matrix
    return {
        "order": order_effective, "rank_numeric": rank_numeric,
        "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
        "rho_A_minus_KC": float(max(abs(np.linalg.eigvals(closed_loop)))),
        "hankel_condition": float(values[0] / values[-1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--past", type=int, default=32)
    parser.add_argument("--future", type=int, default=32)
    parser.add_argument("--orders", type=int, nargs="+",
                        default=[4, 16, 32, 64])
    parser.add_argument("--jitter-scales", type=float, nargs="+",
                        default=[1e-9, 1e-6])
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--burn-in", type=int, default=500)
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
    train_calcium = split.train_calcium
    coefficients, names, _ = _fit_single_recording_basis(
        train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    index = [recording["names"].index(name) for name in shared]
    components = projector.shape[1]

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1)
            for t in range(frames)])
        return windows @ projector

    train_z = project(train_calcium)
    frames_train = train_z.shape[0]
    max_lag = args.past + args.future + 8

    # ---- variance audit ---------------------------------------------------
    operator_full, covariance_full = _fit_var1(recording["calcium"])
    operator_train, covariance_train = _fit_var1(train_calcium)
    operator_shared = operator_train[np.ix_(index, index)]
    covariance_shared = covariance_train[np.ix_(index, index)]
    stationary_shared = solve_discrete_lyapunov(operator_shared,
                                                covariance_shared)
    stationary_shared = (stationary_shared + stationary_shared.T) * 0.5
    null_covariance = projected_autocovariance(
        operator_shared, stationary_shared, projector, int(args.width),
        max_lag)
    raw_variances = {
        "raw_calcium_train_trace_variance": float(np.trace(
            np.cov(train_calcium))),
        "var1_stationary_trace_full": float(np.trace(
            solve_discrete_lyapunov(operator_full, covariance_full))),
        "var1_stationary_trace_shared": float(np.trace(stationary_shared)),
        "var1_noise_trace_shared": float(np.trace(covariance_shared)),
        "projected_analytic_trace_RZ0_null": float(np.trace(
            null_covariance[0])),
        "real_train_trace_RZ0": float(np.trace(
            per_lag_covariance(train_z, 0)[0])),
        "var1_spectral_radius_full": float(max(abs(np.linalg.eigvals(
            operator_full)))),
        "var1_spectral_radius_shared": float(max(abs(np.linalg.eigvals(
            operator_shared)))),
    }

    # ---- finite-sample realization audit ---------------------------------
    rng = np.random.default_rng(args.seed + 11)
    length = frames_train + args.width - 1
    seeds_report: dict = {}
    counts = {("per_lag", order, jitter): 0
              for order in args.orders for jitter in args.jitter_scales}
    counts.update({("gram", order, jitter): 0
                   for order in args.orders for jitter in args.jitter_scales})
    for seed in range(args.seeds):
        local = np.random.default_rng(args.seed + 100 + seed)
        raw = np.zeros((length + args.burn_in, len(index)))
        values, vectors = np.linalg.eigh(stationary_shared)
        root = vectors * np.sqrt(np.clip(values, 0.0, None))
        raw[0] = local.standard_normal(len(index)) @ root.T
        noise_covariance = covariance_shared
        noise_values, noise_vectors = np.linalg.eigh(
            (noise_covariance + noise_covariance.T) * 0.5)
        noise_root = noise_vectors * np.sqrt(
            np.clip(noise_values, 0.0, None))
        for t in range(1, length + args.burn_in):
            raw[t] = raw[t - 1] @ operator_shared.T + (
                local.standard_normal(len(index)) @ noise_root.T)
        calcium_like = np.zeros((len(index), length + args.burn_in))
        # project exactly as the real pipeline does, on a fake (channels,
        # frames) array
        frames = raw.shape[0] - args.width + 1
        windows = np.stack([raw[t:t + args.width].reshape(-1)
                            for t in range(frames)])
        simulated_z = windows @ projector
        simulated_z = simulated_z[-frames_train:]
        entry = {}
        lagged = per_lag_covariance(simulated_z, max_lag)
        gram = gram_history_covariance(simulated_z, args.past, args.future)
        rows_past = [0] + [-1 - i for i in range(args.past - 1)]
        rows_next = [-1 - i for i in range(args.past)]
        for construction in ("per_lag", "gram"):
            if construction == "per_lag":
                sigma_pp = _block_matrix(rows_past, rows_past, lagged)
                sigma_pf = _block_matrix(rows_past, [0], lagged)
                sigma_ff = lagged[0]
            else:
                sigma_pp = gram["sigma_pp"]
                sigma_pf = gram["sigma_pf"]
                sigma_ff = gram["sigma_ff"]
            sigma_z_past = _block_matrix([0], rows_past, lagged)
            sigma_next_past = _block_matrix(rows_next, rows_past, lagged)
            sigma_next_z = _block_matrix(rows_next, [0], lagged)
            for order in args.orders:
                for jitter in args.jitter_scales:
                    result = realization_from_blocks(
                        sigma_pp, sigma_pf, sigma_z_past, sigma_next_past,
                        sigma_next_z, lagged[0], order, jitter)
                    unstable = bool(
                        not np.isfinite(result["rho_A"])
                        or result["rho_A"] > 1.0)
                    counts[(construction, order, jitter)] += int(unstable)
                    entry[f"{construction}_{order}_{jitter:g}"] = {
                        "rho_A": result["rho_A"],
                        "rank_numeric": result.get("rank_numeric"),
                    }
        seeds_report[str(seed)] = entry
    summary = {}
    for (construction, order, jitter), unstable in counts.items():
        rho_values = [entry[f"{construction}_{order}_{jitter:g}"]["rho_A"]
                      for entry in seeds_report.values()]
        finite = [value for value in rho_values if np.isfinite(value)]
        summary[f"{construction}_{order}_{jitter:g}"] = {
            "p_unstable": unstable / max(args.seeds, 1),
            "rho_median": float(np.median(finite)) if finite else None,
            "rho_max": float(max(finite)) if finite else None,
            "rho_min": float(min(finite)) if finite else None,
        }
    report = {
        "schema": "finite_sample_realization_audit_v1",
        "protocol": {"past": args.past, "future": args.future,
                     "orders": args.orders,
                     "jitter_scales": args.jitter_scales,
                     "seeds": args.seeds, "burn_in": args.burn_in,
                     "train_frames": int(frames_train),
                     "width": int(args.width),
                     "components": int(components)},
        "variance_audit": raw_variances,
        "null_simulation": {
            "per_seed_rho_A": seeds_report,
        },
        "summary": summary,
        "note": "Level 2 of the three-level covariance comparison: the "
                "real-data failure of the covariance-driven realization is "
                "compared against the same estimator on Gaussian-null "
                "trajectories of identical length.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))

    print("variance audit:")
    for key, value in raw_variances.items():
        print(f"  {key:38s} {value:.4f}")
    print(f"\nfinite-sample realization audit "
          f"({args.seeds} seeds, {frames_train} frames each):")
    print("  construction  order  jitter   P(rho>1)   rho median   rho max")
    for key, entry in summary.items():
        construction, order, jitter = key.split("_", 2)
        print(f"  {construction:12s} {order:>5s}  {jitter:>7s}   "
              f"{entry['p_unstable']:8.3f}   "
              f"{entry['rho_median'] if entry['rho_median'] is not None else float('nan'):10.3f}   "
              f"{entry['rho_max'] if entry['rho_max'] is not None else float('nan'):8.3f}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()

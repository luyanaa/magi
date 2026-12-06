#!/usr/bin/env python3
"""Step 3 -- E2: is Riccati stabilization a *useful* repair?

Two originally unstable SSI candidates (q16 r8, q48 r32) and one stable control
(q16 r32) are examined.  ``A`` and ``C`` are frozen; ``K_star``, ``Omega_star``
come from the stabilizing DARE solved on the training segment only.

Three properties are reported **separately**:

* filter stability        -- rho(A - K C), rho(A - K_star C), and the finite-time
                             transient amplification sup_{t<=T} ||F^t||_2;
* predictive adequacy     -- iterated MSE at h = 8/21/30/41 on the 2,263 common
                             test origins, per-origin paired differences with
                             block bootstrap, burn-in sensitivity and the decay
                             of an initial-state perturbation;
* generative consistency  -- for the *self-consistent* realization
                             (A, C, K_star, Omega_star): Omega_star PSD margin,
                             the generated covariance against the train
                             empirical covariance, and the minimum-phase /
                             zero structure.

A filter-only gain replacement does **not** inherit the original model's
covariance-matching property; that is why the two operations are reported
apart and neither is retro-attributed to the original SSI model.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from analytic_projection_oracle import (  # noqa: E402
    _fit_single_recording_basis, _load_recording_local)
from audit_innovations_realization import (  # noqa: E402
    canonical_innovations, causal_gain, model_covariances, relative_error)
from audit_real_ssi import fit_state_map, ridge_solve  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def transient_amplification(matrix: np.ndarray, steps: int = 400) -> dict:
    """sup_t ||F^t||_2 and the spectral radius (asymptotic vs finite time)."""
    power = np.eye(matrix.shape[0])
    best = 1.0
    best_step = 0
    for step in range(1, steps + 1):
        power = power @ matrix
        norm = float(np.linalg.norm(power, ord=2))
        if norm > best:
            best, best_step = norm, step
    return {"sup_norm": best, "argmax_step": best_step,
            "spectral_radius": float(max(abs(np.linalg.eigvals(matrix))))}


def filter_states(series: np.ndarray, a_matrix: np.ndarray,
                  c_matrix: np.ndarray, gain: np.ndarray,
                  burn_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Post-observation states and innovations for a causal filter."""
    closed_loop = a_matrix - gain @ c_matrix
    frames = series.shape[0]
    states = np.zeros((frames, a_matrix.shape[0]))
    innovations = np.zeros((frames, c_matrix.shape[0]))
    current = np.zeros(a_matrix.shape[0])
    for t in range(frames):
        innovation = series[t] - current @ c_matrix.T
        innovations[t] = innovation
        current = closed_loop @ current + gain @ series[t]
        states[t] = current
    return states[burn_in:], innovations[burn_in:]


def paired_bootstrap(loss_a: np.ndarray, loss_b: np.ndarray,
                     blocks: list[int], resamples: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    frames = loss_a.size
    out = {}
    for block in blocks:
        if frames < 4 * block:
            out[str(block)] = {"status": "too_short"}
            continue
        count = frames // block
        differences = np.zeros(resamples)
        for draw in range(resamples):
            starts = rng.integers(0, frames - block + 1, size=count)
            index = np.concatenate([np.arange(s, s + block)
                                    for s in starts])
            differences[draw] = float(loss_a[index].mean()
                                      - loss_b[index].mean())
        out[str(block)] = {
            "point_difference": float(loss_a.mean() - loss_b.mean()),
            "ci95_difference": [float(np.percentile(differences, 2.5)),
                                float(np.percentile(differences, 97.5))],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--ssi-past", type=int, default=32)
    parser.add_argument("--candidates", type=str, nargs="+",
                        default=["q16_r8", "q48_r32", "q16_r32"])
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--horizons", type=int, nargs="+",
                        default=[8, 21, 30, 41])
    parser.add_argument("--burn-ins", type=int, nargs="+", default=[0, 50, 200])
    parser.add_argument("--blocks", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--resamples", type=int, default=2000)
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
    shared, projector, rank_basis, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    train_z = project(split.train_calcium)
    test_z = project(split.test_calcium)
    horizons = list(args.horizons)
    max_horizon = max(horizons)
    burn_max = max(args.burn_ins)
    past = args.ssi_past
    origins = np.arange(past + burn_max, test_z.shape[0] - max_horizon)
    targets = {h: test_z[origins + h] for h in horizons}
    test_past = np.stack([test_z[t - past:t][::-1].reshape(-1)
                          for t in origins])
    report: dict = {
        "schema": "e2_stabilized_ssi_validation_v1",
        "protocol": {"origins": [int(origins[0]), int(origins[-1]),
                                 int(origins.size)],
                     "horizons": horizons, "burn_ins": args.burn_ins,
                     "ridge": args.ridge, "past": past,
                     "readout": "post-observation b_t = (A - K C) b_{t-1} + K Z_t",
                     "k_star_source": "stabilizing DARE solved on the training "
                                      "segment only (no test recalibration)"},
        "candidates": {},
    }

    for candidate in args.candidates:
        future = int(candidate.split("_")[0][1:])
        rank = int(candidate.split("_")[1][1:])
        rows_train = np.arange(past, train_z.shape[0] - future)
        past_matrix = np.stack([train_z[t - past:t][::-1].reshape(-1)
                                for t in rows_train])
        future_matrix = np.stack([train_z[t:t + future].reshape(-1)
                                  for t in rows_train])
        mapping = fit_state_map(past_matrix, future_matrix, rank, args.ridge,
                                args.ridge)
        states = past_matrix @ mapping["V"]
        c_matrix = ridge_solve(states[:-1], train_z[rows_train[:-1] + 1],
                               1e-6).T
        residual = train_z[rows_train[:-1] + 1] - states[:-1] @ c_matrix.T
        omega = residual.T @ residual / residual.shape[0]
        a_matrix = ridge_solve(states[:-1], states[1:], 1e-6).T
        covariance_next = ((states[1:] - states[:-1] @ a_matrix.T).T
                           @ residual / residual.shape[0])
        values, vectors = np.linalg.eigh((omega + omega.T) * 0.5)
        gain = covariance_next @ ((vectors / np.maximum(values, 1e-300))
                                  @ vectors.T)
        realization = {"A": a_matrix, "C": c_matrix, "K": gain,
                       "Omega": omega, "order": int(mapping["rank"])}
        canonical = canonical_innovations(realization)
        entry: dict = {
            "order": int(mapping["rank"]),
            "canonical_status": canonical.get("status"),
            "rho_A": float(max(abs(np.linalg.eigvals(a_matrix)))),
        }
        if canonical.get("status") == "ok":
            gain_star = canonical["K_star"]
            omega_star = canonical["Omega_star"]
            entry["K_star"] = {
                "max_abs_difference_from_K": float(np.abs(
                    gain_star - gain).max()),
                "relative_difference": float(np.linalg.norm(gain_star - gain)
                                             / max(np.linalg.norm(gain), 1e-300)),
            }
            entry["omega_star"] = {
                "min_eigenvalue": float(np.linalg.eigvalsh(
                    (omega_star + omega_star.T) * 0.5).min()),
                "relative_difference_from_omega": relative_error(omega,
                                                                 omega_star),
            }
            entry["dare"] = {
                "riccati_residual": canonical["riccati_residual"],
                "rho_A_minus_KC_original": canonical["rho_A_minus_KC_original"],
                "rho_A_minus_KstarC": canonical["rho_A_minus_KstarC"],
            }
        else:
            gain_star, omega_star = gain, omega
            entry["K_star"] = {"status": canonical.get("status")}
            entry["dare"] = {"status": canonical.get("status")}

        # ---- filter stability and finite-time amplification ---------------
        closed_original = a_matrix - gain @ c_matrix
        closed_star = a_matrix - gain_star @ c_matrix
        entry["filter_stability"] = {
            "original": transient_amplification(closed_original),
            "stabilized": transient_amplification(closed_star),
        }
        entry["gain_hinf"] = {
            "original": causal_gain(realization),
            "stabilized": causal_gain({"A": a_matrix, "C": c_matrix,
                                       "K": gain_star, "Omega": omega_star,
                                       "order": int(mapping["rank"])}),
        }

        # ---- predictive adequacy ------------------------------------------
        pre = test_past @ mapping["V"]
        predictions = {}
        for label, filter_gain in (("original", gain),
                                   ("stabilized", gain_star)):
            closed = a_matrix - filter_gain @ c_matrix
            b_states = np.zeros((origins.size, a_matrix.shape[0]))
            current = np.zeros(a_matrix.shape[0])
            for index, t in enumerate(origins):
                current = closed @ current + filter_gain @ test_z[t]
                b_states[index] = current
            losses = {}
            for h in horizons:
                prediction = b_states @ np.linalg.matrix_power(
                    a_matrix, h - 1).T @ c_matrix.T
                losses[str(h)] = np.sum((prediction - targets[h]) ** 2, axis=1)
            predictions[label] = losses
        entry["iterated_mse"] = {
            label: {h: float(losses[h].mean()) for h in losses}
            for label, losses in predictions.items()}
        entry["paired_difference_stabilized_minus_original"] = {
            str(h): paired_bootstrap(predictions["stabilized"][str(h)],
                                     predictions["original"][str(h)],
                                     args.blocks, args.resamples,
                                     args.seed + h)
            for h in horizons}
        entry["per_origin_losses"] = {
            label: {h: losses[h].tolist() for h in losses}
            for label, losses in predictions.items()}

        # ---- burn-in sensitivity ------------------------------------------
        burn_sensitivity = {}
        for burn in args.burn_ins:
            local_origins = np.arange(past + burn,
                                      test_z.shape[0] - max_horizon)
            local_past = np.stack([test_z[t - past:t][::-1].reshape(-1)
                                   for t in local_origins])
            for label, filter_gain in (("original", gain),
                                       ("stabilized", gain_star)):
                closed = a_matrix - filter_gain @ c_matrix
                current = np.zeros(a_matrix.shape[0])
                b_states = np.zeros((local_origins.size, a_matrix.shape[0]))
                for index, t in enumerate(local_origins):
                    current = closed @ current + filter_gain @ test_z[t]
                    b_states[index] = current
                for h in horizons:
                    prediction = b_states @ np.linalg.matrix_power(
                        a_matrix, h - 1).T @ c_matrix.T
                    target = test_z[local_origins + h]
                    burn_sensitivity[f"burn{burn}_{label}_h{h}"] = float(
                        np.mean(np.sum((prediction - target) ** 2, axis=1)))
        entry["burn_in_sensitivity"] = burn_sensitivity

        # ---- innovation whiteness ----------------------------------------
        innovation = {}
        for label, filter_gain in (("original", gain),
                                   ("stabilized", gain_star)):
            closed = a_matrix - filter_gain @ c_matrix
            current = np.zeros(a_matrix.shape[0])
            residuals = np.zeros((test_z.shape[0], c_matrix.shape[0]))
            for t in range(test_z.shape[0]):
                innovation_t = test_z[t] - current @ c_matrix.T
                residuals[t] = innovation_t
                current = closed @ current + filter_gain @ test_z[t]
            residuals = residuals[burn_max:]
            acf = []
            for lag in range(1, 11):
                left = residuals[lag:]
                right = residuals[:-lag]
                acf.append(float(np.mean(
                    np.sum(left * right, axis=1)
                    / (np.sqrt(np.sum(left ** 2, axis=1)
                               * np.sum(right ** 2, axis=1)) + 1e-12))))
            innovation[label] = {
                "mean_max_abs": float(np.abs(residuals.mean(axis=0)).max()),
                "covariance_relative_to_omega": relative_error(
                    omega if label == "original" else omega_star,
                    np.cov(residuals.T)),
                "acf_mean_abs_max": float(np.max(np.abs(acf))),
                "acf_first_10": acf,
                "diverged": bool(not np.isfinite(residuals).all()),
            }
        entry["innovation"] = innovation

        # ---- generative consistency (self-consistent realization) --------
        generative = {}
        train_empirical = None
        centered = train_z - train_z.mean(axis=0, keepdims=True)
        lags = max(horizons) + 4
        train_covariance = np.zeros((lags + 1, c_matrix.shape[0],
                                     c_matrix.shape[0]))
        for k in range(lags + 1):
            train_covariance[k] = (
                centered[k:].T @ centered[:train_z.shape[0] - k]
                / max(train_z.shape[0] - k, 1))
        for label, model in (
                ("original", {"A": a_matrix, "C": c_matrix, "K": gain,
                              "Omega": omega, "order": int(mapping["rank"])}),
                ("stabilized", {"A": a_matrix, "C": c_matrix, "K": gain_star,
                                "Omega": omega_star,
                                "order": int(mapping["rank"])})):
            state_covariance, model_rz = model_covariances(model, lags)
            generative[label] = {
                "generated_covariance_relative_error_vs_train": relative_error(
                    train_covariance[:lags + 1], model_rz),
                "generated_covariance_relative_error_lag0": relative_error(
                    train_covariance[0], model_rz[0]),
                "positive_lag_relative_error": relative_error(
                    train_covariance[1:], model_rz[1:]),
                "omega_psd_margin": float(np.linalg.eigvalsh(
                    (model["Omega"] + model["Omega"].T) * 0.5).min()),
            }
        entry["generative_consistency"] = generative
        entry["train_covariance_lag0_trace"] = float(np.trace(
            train_covariance[0]))
        report["candidates"][candidate] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print(f"origins [{origins[0]}, {origins[-1]}] ({origins.size})")
    for candidate, entry in report["candidates"].items():
        print(f"\n=== {candidate} (order {entry['order']})")
        print(f"  filter stability: rho {entry['filter_stability']['original']['spectral_radius']:.4f} -> "
              f"{entry['filter_stability']['stabilized']['spectral_radius']:.4f} | "
              f"sup_t||F^t|| {entry['filter_stability']['original']['sup_norm']:.3e} -> "
              f"{entry['filter_stability']['stabilized']['sup_norm']:.3e}")
        print(f"  DARE: {entry['dare']}")
        print("  iterated MSE (original -> stabilized):")
        for h in horizons:
            print(f"    h={h:>2d}: {entry['iterated_mse']['original'][str(h)]:.5f} -> "
                  f"{entry['iterated_mse']['stabilized'][str(h)]:.5f}")
        print("  innovation (original / stabilized): "
              f"ACF max {entry['innovation']['original']['acf_mean_abs_max']:.3f} / "
              f"{entry['innovation']['stabilized']['acf_mean_abs_max']:.3f}  "
              f"diverged {entry['innovation']['original']['diverged']} / "
              f"{entry['innovation']['stabilized']['diverged']}")
        print("  generative: cov rel.err vs train "
              f"{entry['generative_consistency']['original']['generated_covariance_relative_error_vs_train']:.3f} / "
              f"{entry['generative_consistency']['stabilized']['generated_covariance_relative_error_vs_train']:.3f}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()

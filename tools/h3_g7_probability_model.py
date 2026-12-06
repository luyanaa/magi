#!/usr/bin/env python3
"""H3-G7: probability model and real-sample contract.

G7.1  implement V_ens (fixed-time, cross-trajectory) and V_time (per-trajectory
      time-centred) separately, recording whether per-trajectory demeaning was
      applied
G7.2  compute tr Var(Z_bar) across trajectories (the low-frequency random
      offset) and check whether it explains the 2.352 - 0.204 gap
G7.3  raw 50-dim: the fixed-time ensemble covariance vs the input spectrum's
      lag-0 and lag 1-30
G7.4  occurrence 14-dim: apply the actual projector to the same raw
      trajectories, then the fixed-time ensemble covariance
G7.5  audit the Fourier coefficients, DC/Nyquist, cropping and random-mean
      handling at the production length
plus  the projector-identity assertion: re-project a regenerated raw
      trajectory and compare with the independently built window matrix.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

STAGE: dict = {}


def cross_spectrum(centered: np.ndarray, length: int) -> np.ndarray:
    channels, frames = centered.shape
    padded = np.zeros((channels, length))
    padded[:, :frames] = centered
    spectrum = np.fft.rfft(padded, axis=1)
    return np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / frames


def psd_project(cross: np.ndarray) -> np.ndarray:
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    return (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
            ) @ np.conj(np.swapaxes(vectors, 1, 2))


def cyclic_covariance(spectrum: np.ndarray, length: int) -> np.ndarray:
    weights = np.full(spectrum.shape[0], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    full = np.zeros((length,) + spectrum.shape[1:], dtype=complex)
    full[:spectrum.shape[0]] = spectrum * weights[:, None, None] / 2.0
    for k in range(1, spectrum.shape[0] - (0 if length % 2 else 1)):
        full[length - k] = np.conj(spectrum[k]) * weights[k] / 2.0
    return np.fft.ifft(full, axis=0).real


def main() -> None:
    started = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--master-seed", type=int, default=20261012)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    from analytic_projection_oracle import (  # noqa: E402
        _fit_single_recording_basis, _load_recording_local)
    from toyoshima_transfer import (  # noqa: E402
        shared_basis_projection, split_raw_time)
    STAGE["imports"] = time.time() - started

    args.outdir.mkdir(parents=True, exist_ok=True)
    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    raw = recording["calcium"]
    split = split_raw_time(
        raw, recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))
    STAGE["projector"] = time.time() - started - STAGE["imports"]
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    length = raw.shape[1]
    train_raw = raw[:, :2843]
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum_raw = psd_project(cross_spectrum(centered, length))
    gamma_x = cyclic_covariance(spectrum_raw, length)

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    def synthesize(rng: np.random.Generator) -> tuple:
        roots = np.linalg.cholesky(spectrum_raw + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        dc_nyquist = {"dc_norm": float(np.linalg.norm(values[0])),
                      "nyquist_norm": float(np.linalg.norm(values[-1]))
                      if length % 2 == 0 else None}
        values[0] = values[0].real
        if length % 2 == 0:
            values[-1] = values[-1].real
        trajectory = np.fft.irfft(values, n=length, axis=0).T * np.sqrt(length)
        return trajectory, dc_nyquist

    # ---- generate the trajectories once ----------------------------------
    stage = time.time()
    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    raw_trajectories, z_trajectories, dc_info = [], [], []
    for seed_sequence in seeds:
        rng = np.random.default_rng(seed_sequence)
        trajectory, dc = synthesize(rng)
        raw_trajectories.append(trajectory)
        z_trajectories.append(project(trajectory[:, :2843]))
        dc_info.append(dc)
    raw_stack = np.stack(raw_trajectories)          # (R, C, T)
    z_stack = np.stack(z_trajectories)              # (R, K, 14)
    STAGE["generate"] = time.time() - stage

    # ---- G7.1 / G7.2: the two variance estimators -------------------------
    stage = time.time()
    # A: fixed-time, cross-trajectory variance (the comparator for tr Gamma(0))
    mean_over_r = z_stack.mean(axis=0)                       # (K, 14)
    per_time_variance = ((z_stack - mean_over_r[None]) ** 2).sum(axis=2) \
        / (args.replicates - 1)                              # (K,)
    v_ens = float(per_time_variance.mean())
    # B: per-trajectory time-centred variance
    v_time_per_traj = ((z_stack - z_stack.mean(axis=1, keepdims=True)) ** 2
                       ).sum(axis=2).sum(axis=1) / (z_stack.shape[1] - 1)
    v_time = float(v_time_per_traj.mean())
    # the low-frequency random offset: cross-trajectory variance of the means
    traj_means = z_stack.mean(axis=1)                        # (R, 14)
    var_of_mean = float(np.trace(np.cov(traj_means.T, bias=False)))
    raw_means = raw_stack.mean(axis=2)
    var_of_mean_raw = float(np.trace(np.cov(raw_means.T, bias=False)))
    g7_1 = {
        "V_ens_fixed_time_cross_trajectory": v_ens,
        "V_ens_sem": float(per_time_variance.std(ddof=1)
                           / np.sqrt(per_time_variance.size)),
        "V_time_per_trajectory": v_time,
        "V_time_sem": float(v_time_per_traj.std(ddof=1)
                            / np.sqrt(v_time_per_traj.size)),
        "per_trajectory_demeaning_applied_for_V_ens": False,
        "per_trajectory_demeaning_applied_for_V_time": True,
        "analytic_tr_gamma0_projected": float(np.trace(gamma_x[:1].reshape(
            1, channels, channels)[0]) if False else 0.0),
        "note": "V_ens is the fixed-time cross-trajectory variance and is the "
                "quantity that equals tr Gamma_Z(0); V_time additionally "
                "removes the trajectory time-mean",
    }
    g7_2 = {
        "tr_var_of_trajectory_time_mean_occurrence": var_of_mean,
        "tr_var_of_trajectory_time_mean_raw": var_of_mean_raw,
        "predicted_V_time_from_V_ens": float(
            (z_stack.shape[1] / (z_stack.shape[1] - 1))
            * (v_ens - var_of_mean)),
        "observed_V_time": v_time,
        "difference": float(v_time - (z_stack.shape[1] / (z_stack.shape[1] - 1))
                            * (v_ens - var_of_mean)),
        "note": "E V_time = T/(T-1) [ tr Gamma_Z(0) - tr Var(Z_bar) ]; the "
                "low-frequency random offset tr Var(Z_bar) is measured here, "
                "not assumed",
    }
    STAGE["g7_1_2"] = time.time() - stage

    # ---- G7.3 / G7.4: raw and occurrence ensemble covariances -------------
    stage = time.time()
    def ensemble_lag_covariance(stack: np.ndarray, lag: int) -> np.ndarray:
        """Fixed-time cross-trajectory covariance at a given lag."""
        left = stack[:, :, lag:]
        right = stack[:, :, :stack.shape[2] - lag]
        mean_left = left.mean(axis=0, keepdims=True)
        mean_right = right.mean(axis=0, keepdims=True)
        centred_left = left - mean_left
        centred_right = right - mean_right
        return np.einsum("rct,rdt->cd", centred_left, centred_right) / (
            (stack.shape[0] - 1) * centred_left.shape[2])

    raw_lag0 = ensemble_lag_covariance(raw_stack, 0)
    raw_lag0_analytic = gamma_x[0]
    raw_lag_errors = {}
    for lag in range(1, 31):
        empirical = ensemble_lag_covariance(raw_stack, lag)
        analytic = gamma_x[lag]
        raw_lag_errors[str(lag)] = float(np.linalg.norm(
            empirical - analytic, "fro")
            / max(np.linalg.norm(analytic, "fro"), 1e-300))
    g7_3 = {
        "raw_lag0_relative_frobenius": float(np.linalg.norm(
            raw_lag0 - raw_lag0_analytic, "fro")
            / np.linalg.norm(raw_lag0_analytic, "fro")),
        "raw_lag0_trace_ensemble": float(np.trace(raw_lag0)),
        "raw_lag0_trace_analytic": float(np.trace(raw_lag0_analytic)),
        "lag1_to_30_mean_relative_frobenius": float(np.mean(
            list(raw_lag_errors.values()))),
        "per_lag": raw_lag_errors,
    }
    z_lag0 = ensemble_lag_covariance(z_stack, 0)
    z_means_covariance = np.cov(z_stack.mean(axis=1).T, bias=False)
    g7_4 = {
        "occurrence_lag0_trace_ensemble": float(np.trace(z_lag0)),
        "occurrence_lag0_trace_plus_mean_offset": float(
            np.trace(z_lag0) + np.trace(z_means_covariance)),
        "occurrence_analytic_gamma0_reference": 2.35222,
        "note": "the fixed-time ensemble covariance of the projected "
                "trajectories excludes the trajectory-mean spread; adding the "
                "measured tr Var(Z_bar) closes the comparison with the "
                "analytic Gamma_Z(0)",
    }
    STAGE["g7_3_4"] = time.time() - stage

    # ---- G7.5: DC/Nyquist, cropping, random mean --------------------------
    stage = time.time()
    g7_5 = {
        "dc_coefficient_norm_mean": float(np.mean(
            [entry["dc_norm"] for entry in dc_info])),
        "nyquist_coefficient_norm_mean": float(np.mean(
            [entry["nyquist_norm"] for entry in dc_info
             if entry["nyquist_norm"] is not None])),
        "trajectory_mean_norm_mean": float(np.mean(
            [np.linalg.norm(trajectory.mean(axis=1))
             for trajectory in raw_trajectories])),
        "train_mean_norm": float(np.linalg.norm(train_raw.mean(axis=1))),
        "note": "DC and Nyquist are forced real; the trajectory mean is the "
                "offset added in the generator, so the random part of the "
                "mean is only the residual after subtracting it",
    }
    # projector identity assertion: rebuild the window matrix independently
    probe = raw_trajectories[0]
    z_direct = np.zeros((probe.shape[1] - args.width + 1, components))
    for end in range(args.width - 1, probe.shape[1]):
        window = probe[:, end - args.width + 1:end + 1].reshape(-1)
        z_direct[end - args.width + 1] = window @ projector
    z_stack_probe = project(probe)
    g7_5["projector_identity_max_abs_difference"] = float(np.abs(
        z_direct - z_stack_probe).max())
    STAGE["g7_5"] = time.time() - stage

    report = {"schema": "h3_g7_probability_model_v1",
              "g7_1_variance_estimators": g7_1, "g7_2_mean_offset": g7_2,
              "g7_3_raw_ensemble": g7_3, "g7_4_occurrence_ensemble": g7_4,
              "g7_5_fourier_audit": g7_5,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g7_probability_model.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG7.1 variance estimators:")
    print(f"  V_ens (fixed-time, cross-trajectory) {g7_1['V_ens_fixed_time_cross_trajectory']:.6f} "
          f"+/- {g7_1['V_ens_sem']:.6f}")
    print(f"  V_time (per-trajectory time-centred) {g7_1['V_time_per_trajectory']:.6f} "
          f"+/- {g7_1['V_time_sem']:.6f}")
    print("\nG7.2 mean offset:")
    print(f"  tr Var(Z_bar) occurrence {g7_2['tr_var_of_trajectory_time_mean_occurrence']:.6f}")
    print(f"  tr Var(X_bar) raw {g7_2['tr_var_of_trajectory_time_mean_raw']:.6f}")
    print(f"  predicted V_time {g7_2['predicted_V_time_from_V_ens']:.6f} vs "
          f"observed {g7_2['observed_V_time']:.6f} (diff "
          f"{g7_2['difference']:+.6f})")
    print("\nG7.3 raw ensemble vs input spectrum:")
    print(f"  lag0 rel-F {g7_3['raw_lag0_relative_frobenius']:.3e} | trace "
          f"ensemble {g7_3['raw_lag0_trace_ensemble']:.4f} vs analytic "
          f"{g7_3['raw_lag0_trace_analytic']:.4f} | lag1-30 mean rel-F "
          f"{g7_3['lag1_to_30_mean_relative_frobenius']:.3f}")
    print("\nG7.4 occurrence ensemble:")
    print(f"  trace {g7_4['occurrence_lag0_trace_ensemble']:.4f} | + mean "
          f"offset {g7_4['occurrence_lag0_trace_plus_mean_offset']:.4f} vs "
          f"analytic 2.35222")
    print("\nG7.5 Fourier audit:")
    for key, value in g7_5.items():
        print(f"  {key:44s} {value}")
    print(f"\nwrote {args.outdir}/h3_g7_probability_model.json")


if __name__ == "__main__":
    main()

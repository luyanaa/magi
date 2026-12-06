#!/usr/bin/env python3
"""H3-G8: minimal algebraic cross-audit.

G8.0  unit test on a small synthetic array with a known covariance, verifying
      V_ens, V_time and V_mean against their closed-form expectations
G8.1  fixed-time cross-trajectory variance on the (R, K, 14) occurrence array
      using the minimal implementation (no extra division by the dimension or
      by R)
G8.2  the expectation relations, with Monte Carlo uncertainty estimated at the
      trajectory level
G8.3  the empirical raw-window contraction: the same raw trajectories, window
      positions a and b, the cross-trajectory Bessel covariance of the window
      entries, contracted with the projector blocks -- must agree with the
      directly projected ensemble variance to machine precision
G8.4  compare the empirical contraction with the spectral prediction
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

    # ---- G8.0: unit test on a small array with a known covariance ---------
    stage = time.time()
    rng = np.random.default_rng(12345)
    R, K, D = 20, 30, 3
    truth_covariance = np.array([[2.0, 0.4, 0.1],
                                 [0.4, 1.5, 0.2],
                                 [0.1, 0.2, 1.0]])
    sample = rng.multivariate_normal(np.zeros(D), truth_covariance,
                                     size=(R, K))
    mean_at_t = sample.mean(axis=0, keepdims=True)
    v_ens_unit = float(((sample - mean_at_t) ** 2).sum() / (K * (R - 1)))
    mean_in_r = sample.mean(axis=1, keepdims=True)
    v_time_unit = float(((sample - mean_in_r) ** 2).sum() / (R * (K - 1)))
    trajectory_means = sample.mean(axis=1)
    v_mean_unit = float(((trajectory_means
                          - trajectory_means.mean(axis=0)) ** 2).sum()
                        / (R - 1))
    g8_0 = {
        "target_trace": float(np.trace(truth_covariance)),
        "V_ens": v_ens_unit,
        "V_ens_relative_error": float(abs(v_ens_unit
                                          - np.trace(truth_covariance))
                                      / np.trace(truth_covariance)),
        "V_time": v_time_unit,
        "V_mean": v_mean_unit,
        "identity_check": float(abs(
            v_ens_unit * K - (v_time_unit * (K - 1) + v_mean_unit * 1.0))),
        "note": "the identity V_ens*K = V_time*(K-1) + V_mean holds because "
                "the total sum of squares decomposes into the within-trajectory "
                "and between-trajectory parts",
    }
    STAGE["g8_0"] = time.time() - stage

    # ---- load data and regenerate the same trajectories -------------------
    stage = time.time()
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
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    length = raw.shape[1]
    train_raw = raw[:, :2843]
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum_raw = psd_project(cross_spectrum(centered, length))

    def synthesize(rng: np.random.Generator) -> np.ndarray:
        roots = np.linalg.cholesky(spectrum_raw + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        values[0] = values[0].real
        if length % 2 == 0:
            values[-1] = values[-1].real
        return np.fft.irfft(values, n=length, axis=0).T * np.sqrt(length)

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    raw_stack, z_stack = [], []
    for seed_sequence in seeds:
        rng = np.random.default_rng(seed_sequence)
        trajectory = synthesize(rng)
        raw_stack.append(trajectory[:, :2843])
        windows = np.stack([trajectory[:, t:t + args.width].reshape(-1)
                            for t in range(2843 - args.width + 1)])
        z_stack.append(windows @ projector)
    raw_stack = np.stack(raw_stack)          # (R, C, T)
    z_stack = np.stack(z_stack)              # (R, K, 14)
    STAGE["generate"] = time.time() - stage

    # ---- G8.1 / G8.2: minimal estimators ---------------------------------
    stage = time.time()
    R, K, D = z_stack.shape
    assert D == components and R > 1 and K > 1
    mean_at_t = z_stack.mean(axis=0, keepdims=True)
    v_ens = float(((z_stack - mean_at_t) ** 2).sum() / (K * (R - 1)))
    mean_in_r = z_stack.mean(axis=1, keepdims=True)
    v_time = float(((z_stack - mean_in_r) ** 2).sum() / (R * (K - 1)))
    trajectory_means = z_stack.mean(axis=1)
    v_mean = float(((trajectory_means
                     - trajectory_means.mean(axis=0)) ** 2).sum() / (R - 1))
    # trajectory-level Monte Carlo uncertainty for V_ens
    per_trajectory_ens = ((z_stack - mean_at_t) ** 2).sum(axis=2) / (R - 1)
    v_ens_sem = float(per_trajectory_ens.mean(axis=1).std(ddof=1)
                      / np.sqrt(R))
    g8_1 = {
        "shape": [int(R), int(K), int(D)],
        "V_ens": v_ens, "V_ens_sem_trajectory_level": v_ens_sem,
        "V_time": v_time, "V_mean": v_mean,
        "analytic_tr_gamma0_spectral": 2.35222,
        "ratio_V_ens_to_spectral": float(v_ens / 2.35222),
        "identity_residual": float(abs(v_ens * K - (v_time * (K - 1)
                                                    + v_mean))),
        "note": "V_ens sums over the 14 components; no additional division by "
                "the dimension or by R is applied",
    }
    predicted_v_time = (K / (K - 1)) * (2.35222 - v_mean)
    g8_2 = {
        "predicted_V_time_from_spectral": float(predicted_v_time),
        "observed_V_time": v_time,
        "difference": float(v_time - predicted_v_time),
        "predicted_V_time_from_V_ens": float((K / (K - 1)) * (v_ens - v_mean)),
        "note": "E V_time = T/(T-1) [ tr Gamma_Z(0) - tr Var(Z_bar) ]; "
                "trajectories are the independent sampling unit",
    }
    STAGE["g8_1_2"] = time.time() - stage

    # ---- G8.3: empirical raw-window contraction ---------------------------
    stage = time.time()
    window_count = 2843 - args.width + 1
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(args.width)]
    contraction = 0.0
    # cross-trajectory Bessel covariance between window positions a and b at
    # each window time t, contracted with the projector blocks
    for t in range(window_count):
        window_stack = raw_stack[:, :, t:t + args.width]     # (R, C, width)
        flattened = np.transpose(window_stack, (0, 2, 1)).reshape(
            R, args.width * channels)
        mean_w = flattened.mean(axis=0, keepdims=True)
        centred = flattened - mean_w
        # Gamma_t of shape (width*C, width*C) as the cross-trajectory Bessel
        gamma_t = centred.T @ centred / (R - 1)
        for a in range(args.width):
            for b in range(args.width):
                block = gamma_t[a * channels:(a + 1) * channels,
                                b * channels:(b + 1) * channels]
                contraction += float(np.trace(blocks[a] @ block @ blocks[b].T))
    contraction /= window_count
    g8_3 = {
        "empirical_contraction": float(contraction),
        "direct_projected_V_ens": v_ens,
        "absolute_difference": float(abs(contraction - v_ens)),
        "relative_difference": float(abs(contraction - v_ens)
                                     / max(abs(v_ens), 1e-300)),
        "identity_status": "PASS" if abs(contraction - v_ens) <= 1e-9 * max(
            abs(v_ens), 1.0) else "FAIL",
        "note": "this identity needs neither Gaussianity nor stationarity; it "
                "only uses the same raw trajectories and the same projector",
    }
    STAGE["g8_3"] = time.time() - stage

    # ---- G8.4: compare with the spectral prediction ----------------------
    stage = time.time()
    g8_4 = {
        "empirical_contraction": float(contraction),
        "spectral_prediction": 2.35222,
        "ratio": float(contraction / 2.35222),
        "absolute_difference": float(contraction - 2.35222),
        "note": "a mismatch here means the generated raw window covariance "
                "differs from the input spectrum in the projector-sensitive "
                "directions, even though the raw marginal calibration passed",
    }
    STAGE["g8_4"] = time.time() - stage

    report = {"schema": "h3_g8_algebraic_cross_audit_v1",
              "g8_0_unit_test": g8_0, "g8_1_estimators": g8_1,
              "g8_2_expectations": g8_2, "g8_3_contraction": g8_3,
              "g8_4_spectral_comparison": g8_4,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g8_algebraic_cross_audit.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG8.0 unit test (known covariance):")
    for key, value in g8_0.items():
        print(f"  {key:24s} {value}")
    print("\nG8.1 minimal estimators on the occurrence stack:")
    for key, value in g8_1.items():
        print(f"  {key:30s} {value}")
    print("\nG8.2 expectation relations:")
    for key, value in g8_2.items():
        print(f"  {key:34s} {value}")
    print("\nG8.3 empirical raw-window contraction:")
    for key, value in g8_3.items():
        print(f"  {key:26s} {value}")
    print("\nG8.4 spectral comparison:")
    for key, value in g8_4.items():
        print(f"  {key:24s} {value}")
    print(f"\nwrote {args.outdir}/h3_g8_algebraic_cross_audit.json")


if __name__ == "__main__":
    main()

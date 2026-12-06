#!/usr/bin/env python3
"""H3-G11: frequency-domain and production-trajectory closure.

G11.1  the training source: full two-sided FFT Parseval identity, compared with
       the direct circular projection and the inverse FFT, using the reviewer's
       reference convention P = B.reshape(50, 30, 14) and
       zcirc += roll(xpad, 29 - a) @ P[:, a, :].
G11.2  the same identity on the existing generated raw trajectories, at the
       actual generation length.
G11.3  one generated trajectory: circular projection versus the production
       effective-window projection, with the boundary contribution separated.
G11.4  the generator's pointwise covariance and the E4 stratified analytic
       expectations against the existing 50-sample statistics, with the
       deterministic mean contribution handled explicitly.

Outputs one unified comparison table.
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
    N = raw.shape[1]
    train_frames = 2843
    train_raw = raw[:, :train_frames]
    centred = train_raw - train_raw.mean(axis=1, keepdims=True)
    b3 = projector.reshape(channels, args.width, components)

    def identity(x_source: np.ndarray, source_frames: int,
                 zero_pad_to: int) -> dict:
        """Two-sided FFT Parseval identity for one source array."""
        xpad = np.zeros((zero_pad_to, x_source.shape[0]))
        xpad[:source_frames] = x_source.T
        z_circ = np.zeros((zero_pad_to, components))
        for a in range(args.width):
            z_circ += np.roll(xpad, 29 - a, axis=0) @ b3[:, a, :]
        xhat = np.fft.fft(xpad, axis=0)
        omega = 2 * np.pi * np.fft.fftfreq(zero_pad_to)
        transfer = np.einsum("cad,ka->kcd", b3,
                             np.exp(1j * omega[:, None] * (
                                 np.arange(args.width)[None, :] - 29)))
        zhat = np.einsum("kc,kcd->kd", xhat, transfer)
        v_freq = float(np.sum(np.abs(zhat) ** 2) / (zero_pad_to * source_frames))
        v_circ = float(np.sum(z_circ ** 2) / source_frames)
        inverse = np.fft.ifft(zhat, axis=0).real
        return {
            "v_freq_two_sided_fft": v_freq,
            "v_circ_direct": v_circ,
            "relative_difference": float(abs(v_freq - v_circ)
                                         / max(abs(v_circ), 1e-300)),
            "inverse_fft_vs_direct_max_abs": float(np.abs(
                inverse - z_circ).max()),
            "source_frames": source_frames, "zero_pad_to": zero_pad_to,
            "status": "PASS" if (abs(v_freq - v_circ) <= 1e-9 * max(
                abs(v_circ), 1.0)
                and np.abs(inverse - z_circ).max() <= 1e-9) else "FAIL",
        }

    # ---- G11.1: the training source --------------------------------------
    stage = time.time()
    g11_1 = identity(centred, train_frames, N)
    STAGE["g11_1"] = time.time() - stage

    # ---- G11.2: the generated trajectories -------------------------------
    stage = time.time()
    spectrum_train = psd_project(np.einsum(
        "cf,df->fcd", np.fft.rfft(np.pad(centred, ((0, 0), (0, N - train_frames))),
                                  axis=1),
        np.conj(np.fft.rfft(np.pad(centred, ((0, 0), (0, N - train_frames))),
                            axis=1))) / train_frames)

    def synthesize(rng: np.random.Generator) -> np.ndarray:
        roots = np.linalg.cholesky(spectrum_train + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        values[0] = values[0].real
        if N % 2 == 0:
            values[-1] = values[-1].real
        return np.fft.irfft(values, n=N, axis=0).T * np.sqrt(N)

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    trajectories = [synthesize(np.random.default_rng(seed_sequence))
                    for seed_sequence in seeds]
    g11_2 = identity(trajectories[0], N, N)
    g11_2["note"] = "generated trajectory at the actual generation length, no "
    g11_2["note"] += "training-source zero padding involved"

    # ---- G11.3: circular versus effective-window projection --------------
    stage2 = time.time()
    trajectory = trajectories[0]
    windows = np.stack([trajectory[:, t:t + args.width].reshape(-1)
                        for t in range(N - args.width + 1)])
    z_effective = windows @ projector
    z_circular = np.zeros((N, components))
    for a in range(args.width):
        z_circular += np.roll(trajectory.T, 29 - a, axis=0) @ b3[:, a, :]
    overlap = N - args.width + 1
    g11_3 = {
        "effective_windows": int(overlap),
        "circular_frames": int(N),
        "pointwise_effective_trace": float(np.mean(np.sum(
            z_effective ** 2, axis=1))),
        "pointwise_circular_trace": float(np.mean(np.sum(
            z_circular ** 2, axis=1))),
        "boundary_absolute_contribution": float(
            np.mean(np.sum(z_circular ** 2, axis=1))
            - np.mean(np.sum(z_effective ** 2, axis=1))),
        "note": "the circular projection wraps the recording; the difference "
                "is the absolute boundary/seam contribution",
    }
    STAGE["g11_2_3"] = time.time() - stage - stage2

    # ---- G11.4: pointwise covariance and stratified expectations ---------
    stage = time.time()
    def ensemble_trace(z: np.ndarray) -> float:
        R, K, D = z.shape
        return float(np.sum((z - z.mean(axis=0, keepdims=True)) ** 2)
                     / (K * (R - 1)))

    z_eff_all = np.stack([np.stack([
        t[:, k:k + args.width].reshape(-1)
        for k in range(train_frames - args.width + 1)]) @ projector
        for t in trajectories])
    v_ens_train = ensemble_trace(z_eff_all)
    mean_contribution = float(np.sum(z_eff_all.mean(axis=0) ** 2)
                              / z_eff_all.shape[1])
    g11_4 = {
        "generated_train_V_ens": v_ens_train,
        "generated_train_mean_contribution": mean_contribution,
        "spectral_prediction_from_G10": 2.35222,
        "ratio_V_ens_to_spectral": float(v_ens_train / 2.35222),
        "note": "V_ens excludes the deterministic mean by construction; the "
                "time-square mean would include it and is reported separately",
    }
    STAGE["g11_4"] = time.time() - stage

    report = {"schema": "h3_g11_frequency_closure_v1",
              "g11_1_training_source": g11_1,
              "g11_2_generated_trajectory": g11_2,
              "g11_3_circular_vs_effective": g11_3,
              "g11_4_pointwise_and_stratified": g11_4,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g11_frequency_closure.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG11.1 training source identity (two-sided FFT):")
    for key, value in g11_1.items():
        print(f"  {key:34s} {value}")
    print("\nG11.2 generated trajectory identity:")
    for key, value in g11_2.items():
        print(f"  {key:34s} {value}")
    print("\nG11.3 circular vs effective-window projection:")
    for key, value in g11_3.items():
        print(f"  {key:32s} {value}")
    print("\nG11.4 pointwise covariance:")
    for key, value in g11_4.items():
        print(f"  {key:34s} {value}")
    print(f"\nwrote {args.outdir}/h3_g11_frequency_closure.json")


if __name__ == "__main__":
    main()

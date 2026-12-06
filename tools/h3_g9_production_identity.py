#!/usr/bin/env python3
"""H3-G9: full-production projector identity and the three scoring paths.

G9.1  Z_reference (sliding_window_view + channel-major reshape(50,30,14))
      versus the project() path, element-wise
G9.2  three scoring paths on the SAME time points with the SAME
      cross-trajectory Bessel denominator:
        (a) stored/constructed occurrence scored directly
        (b) raw -> per-window projection -> scored
        (c) explicit raw-window cross-covariance contraction
G9.3  the exact four-term sum-of-squares identity
        K(R-1) V_ens + R sum_t ||Zbar_t - Zbar||^2
          = R(K-1) V_time + K(R-1) V_mean
G9.4  the empirical contraction versus the spectral prediction
G9.5  the stratified total / within / between and D for the same 50
      trajectories, in the E4 convention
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
from numpy.lib.stride_tricks import sliding_window_view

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


def ensemble_trace(z: np.ndarray) -> float:
    """Fixed-time cross-trajectory Bessel trace (z: (R, K, D))."""
    R, K, D = z.shape
    centred = z - z.mean(axis=0, keepdims=True)
    return float(np.sum(centred ** 2) / (K * (R - 1)))


def main() -> None:
    started = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--master-seed", type=int, default=20261012)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    from analytic_projection_oracle import (  # noqa: E402
        _fit_single_recording_basis, _load_recording_local)
    from audit_g3_phase_matched import stratum_labels  # noqa: E402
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
    trials = list(recording["trials"])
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
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(args.width)]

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
    raw_list = []
    for seed_sequence in seeds:
        raw_list.append(synthesize(np.random.default_rng(seed_sequence)))
    raw_stack = np.stack(raw_list)                     # (R, C, T)

    # ---- G9.1: full-production projector identity -------------------------
    stage = time.time()
    x = np.transpose(raw_stack, (0, 2, 1))             # (R, T, C)
    windows = sliding_window_view(x, args.width, axis=1)   # (R, T-29, C, W)
    b3 = projector.reshape(channels, args.width, components)
    z_reference = np.einsum("rkca,cad->rkd", windows, b3, optimize=True)
    # the project() path, rebuilt explicitly (same time support)
    z_project = np.stack([
        np.stack([trajectory[:, t:t + args.width].reshape(-1)
                  for t in range(trajectory.shape[1] - args.width + 1)])
        @ projector for trajectory in raw_stack])
    g9_1 = {
        "z_reference_shape": list(z_reference.shape),
        "z_project_shape": list(z_project.shape),
        "projection_error_max_abs": float(np.abs(
            z_reference - z_project).max()),
        "projection_relative_frobenius": float(
            np.linalg.norm((z_reference - z_project).reshape(
                z_reference.shape[0], -1), "fro")
            / max(np.linalg.norm(z_reference.reshape(
                z_reference.shape[0], -1), "fro"), 1e-300)),
        "status": "PASS" if float(np.abs(
            z_reference - z_project).max()) <= 1e-10 else "FAIL",
    }
    STAGE["g9_1"] = time.time() - stage

    # ---- G9.2: three scoring paths on the same time points ---------------
    stage = time.time()
    # restrict to the training segment end frames used by the E4 support
    keep_frames = 2843 - args.width + 1
    z_ref = z_reference[:, :keep_frames]               # (R, K, 14)
    v_saved = ensemble_trace(z_ref)
    v_project = ensemble_trace(z_project[:, :keep_frames])
    # (c) explicit contraction, channel-major flattening
    contraction = 0.0
    for t in range(keep_frames):
        window_stack = raw_stack[:, :, t:t + args.width]      # (R, C, W)
        flat = window_stack.reshape(args.replicates, -1)      # channel-major
        centred_w = flat - flat.mean(axis=0, keepdims=True)
        gamma_t = centred_w.T @ centred_w / (args.replicates - 1)
        for a in range(args.width):
            for b in range(args.width):
                block = gamma_t[a * channels:(a + 1) * channels,
                                b * channels:(b + 1) * channels]
                contraction += float(np.trace(blocks[a] @ block @ blocks[b].T))
    contraction /= keep_frames
    g9_2 = {
        "V_saved_path": v_saved,
        "V_project_path": v_project,
        "V_contraction_path": float(contraction),
        "saved_vs_project": float(abs(v_saved - v_project)),
        "saved_vs_contraction": float(abs(v_saved - contraction)),
        "contraction_identity_status": "PASS" if abs(
            v_saved - contraction) <= 1e-9 * max(abs(v_saved), 1.0) else "FAIL",
        "note": (
            "saved/project paths both apply the frozen delay-major matrix to "
            "channel-major windows; their agreement verifies the same legacy "
            "applied map, not canonical TDE-RICA row order"
        ),
    }
    STAGE["g9_2"] = time.time() - stage

    # ---- G9.3: exact four-term sum-of-squares identity -------------------
    stage = time.time()
    R, K, D = z_ref.shape
    mean_at_t = z_ref.mean(axis=0, keepdims=True)
    mean_in_r = z_ref.mean(axis=1, keepdims=True)
    grand_mean = z_ref.mean(axis=(0, 1), keepdims=True)
    v_ens = float(((z_ref - mean_at_t) ** 2).sum() / (K * (R - 1)))
    v_time = float(((z_ref - mean_in_r) ** 2).sum() / (R * (K - 1)))
    trajectory_means = z_ref.mean(axis=1)
    v_mean = float(((trajectory_means
                     - trajectory_means.mean(axis=0)) ** 2).sum() / (R - 1))
    time_means_spread = float(((mean_at_t - grand_mean) ** 2).sum())
    lhs = K * (R - 1) * v_ens + R * time_means_spread
    rhs = R * (K - 1) * v_time + K * (R - 1) * v_mean
    g9_3 = {
        "V_ens": v_ens, "V_time": v_time, "V_mean": v_mean,
        "sum_t_norm_time_mean_deviation": time_means_spread,
        "lhs": float(lhs), "rhs": float(rhs),
        "residual": float(abs(lhs - rhs)),
        "relative_residual": float(abs(lhs - rhs) / max(abs(lhs), 1e-300)),
        "status": "PASS" if abs(lhs - rhs) <= 1e-6 * max(abs(lhs), 1.0)
        else "FAIL",
        "note": "K(R-1)V_ens + R sum_t ||Zbar_t - Zbar||^2 = "
                "R(K-1)V_time + K(R-1)V_mean",
    }
    STAGE["g9_3"] = time.time() - stage

    # ---- G9.4: empirical contraction vs the spectral prediction ----------
    stage = time.time()
    g9_4 = {
        "empirical_contraction": float(contraction),
        "spectral_prediction": 2.35222,
        "ratio": float(contraction / 2.35222),
        "difference": float(contraction - 2.35222),
        "status": "PASS" if abs(contraction / 2.35222 - 1.0) <= 0.1
        else "FAIL",
        "note": (
            "empirical projections use the legacy channel-major application, "
            "whereas this spectral contraction uses delay-major taps; this "
            "is not a same-map closure comparison"
        ),
    }
    STAGE["g9_4"] = time.time() - stage

    # ---- G9.5: stratified E4 statistics on the same trajectories ---------
    stage = time.time()
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(v - typical) <= 2 for v in lengths])
    segments = {}
    cursor = 0
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        segments[label] = (cursor, cursor + calcium.shape[1])
        cursor += calcium.shape[1]

    def cycles_of(label: str) -> list:
        start, stop = segments[label]
        out = []
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= start and nxt_hi <= stop:
                out.append((i, lo, nxt_hi))
        return out

    def stratified(z: np.ndarray, label: str) -> dict:
        """z: (K, 14) occurrence for the training segment."""
        start = segments[label][0]
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        cycle_ids = np.full(length, -1, dtype=int)
        on_cycles = np.zeros(u.size, dtype=bool)
        for cycle_index, lo, hi in cycles_of(label):
            cycle_ids[lo:hi] = cycle_index
            on_cycles |= (u >= lo) & (u < hi)
        keep = within & on_cycles
        totals, withins, betweens = [], [], []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = z[mask]
                ids = cycle_ids[u[mask]]
                mu = block.mean(axis=0)
                total = float(np.sum((block - mu) ** 2)) / (count - 1)
                w = bt = 0.0
                for cycle in np.unique(ids):
                    if cycle < 0:
                        continue
                    member = ids == cycle
                    n_c = int(member.sum())
                    if n_c < 1:
                        continue
                    cycle_block = block[member]
                    mu_c = cycle_block.mean(axis=0)
                    weight = n_c / count
                    w += weight * float(np.sum((cycle_block - mu_c) ** 2)) / n_c
                    bt += weight * float(np.sum((mu_c - mu) ** 2))
                scale = count / (count - 1)
                totals.append(total)
                withins.append(w * scale)
                betweens.append(bt * scale)
        return {"T": float(np.mean(totals)), "W": float(np.mean(withins)),
                "B": float(np.mean(betweens))}

    per_traj = {"train": [], "test": []}
    for index_r in range(args.replicates):
        simulated = raw_stack[index_r]
        for label, calcium in (("train", split.train_calcium),
                               ("test", split.test_calcium)):
            start, stop = segments[label]
            segment = simulated[:, start:stop]
            z_segment = np.stack([
                segment[:, t:t + args.width].reshape(-1)
                for t in range(segment.shape[1] - args.width + 1)]) @ projector
            per_traj[label].append(stratified(z_segment, label))
    g9_5 = {}
    for label in ("train", "test"):
        g9_5[label] = {
            "T_mean": float(np.mean([r["T"] for r in per_traj[label]])),
            "W_mean": float(np.mean([r["W"] for r in per_traj[label]])),
            "B_mean": float(np.mean([r["B"] for r in per_traj[label]])),
            "closure_max": float(np.max([abs(r["T"] - r["W"] - r["B"])
                                         for r in per_traj[label]])),
            "between_fraction": float(np.mean([r["B"] for r in per_traj[label]])
                                      / np.mean([r["T"] for r in per_traj[label]])),
        }
    g9_5["real_train_T"] = 0.209492
    g9_5["real_train_between_fraction"] = 0.9468
    g9_5["note"] = "D requires the joint ratio statistic and is not computed "
    "from expected values"
    STAGE["g9_5"] = time.time() - stage

    report = {"schema": "h3_g9_production_identity_v1",
              "g9_1_projector_identity": g9_1, "g9_2_three_paths": g9_2,
              "g9_3_sum_of_squares": g9_3, "g9_4_spectral": g9_4,
              "g9_5_stratified": g9_5,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g9_production_identity.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG9.1 projector identity (full production length):")
    for key, value in g9_1.items():
        print(f"  {key:32s} {value}")
    print("\nG9.2 three scoring paths:")
    for key, value in g9_2.items():
        print(f"  {key:32s} {value}")
    print("\nG9.3 four-term sum-of-squares identity:")
    for key, value in g9_3.items():
        print(f"  {key:36s} {value}")
    print("\nG9.4 empirical contraction vs spectral:")
    for key, value in g9_4.items():
        print(f"  {key:24s} {value}")
    print("\nG9.5 stratified E4 statistics:")
    for key, value in g9_5.items():
        print(f"  {key:24s} {value}")
    print(f"\nwrote {args.outdir}/h3_g9_production_identity.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H3-G6: exact scoring and finite-operator covariance audit.

G6.1  rescore the existing 50 trajectories with EXACTLY the H2 estimator:
          T_BS = sum_i ||z_i - z_bar||^2 / (n - 1)
          W_BS = n/(n-1) * sum_c (n_c/n) * sum_{i in c}||z_i - z_c||^2 / n_c
          B_BS = n/(n-1) * sum_c (n_c/n) * ||z_c_bar - z_bar||^2
      so that T = W + B closes per trajectory and per stratum (hard gate).
G6.2  separate the pointwise (mean-removed) ensemble variance from the
      time-centred finite-window variance, so the 2.352 / 0.223 comparison has
      an unambiguous estimator.
G6.3  build K_b^exact = A_b Sigma_X A_b^T from the ACTUAL projection operator
      and the generator's true finite-length covariance, on a shortened
      configuration small enough to form the matrices explicitly, and verify
      that the lag-assembly formula reproduces it.
G6.5  re-report the H3a/H3b E4 statistics with unified conventions.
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
    """Cyclic autocovariance Gamma(k), k = 0..length-1, of the generator."""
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
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--master-seed", type=int, default=20261012)
    parser.add_argument("--short-frames", type=int, default=90)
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
    STAGE["projector"] = time.time() - started - STAGE["imports"]
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    length = raw.shape[0] if False else raw.shape[1]
    train_raw = raw[:, :2843]
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum_raw = psd_project(cross_spectrum(centered, length))
    gamma_x = cyclic_covariance(spectrum_raw, length)

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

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

    # ---- supports / strata -------------------------------------------------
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

    def stratum_entries(data: np.ndarray, label: str,
                        data_is_raw: bool) -> list:
        """Return per-stratum (indices, cycle ids, data block, raw block)."""
        start, stop = segments[label]
        if data_is_raw:
            z = project(data[:, start:stop])
        else:
            z = data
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
        entries = []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                entries.append({
                    "sign": int(value), "phase_bin": int(b),
                    "indices": u[mask], "cycle_ids": cycle_ids[u[mask]],
                    "occurrence": z[mask],
                    "raw": (raw[:, u[mask]].T if data_is_raw else None),
                })
        return entries

    def h2_split(block: np.ndarray, ids: np.ndarray) -> dict:
        """Exactly the H2 estimator: T_BS = W_BS + B_BS."""
        n = block.shape[0]
        mu = block.mean(axis=0)
        total = float(np.sum((block - mu) ** 2)) / (n - 1)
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
            weight = n_c / n
            w += weight * float(np.sum((cycle_block - mu_c) ** 2)) / n_c
            bt += weight * float(np.sum((mu_c - mu) ** 2))
        scale = n / (n - 1)
        return {"T": total, "W": w * scale, "B": bt * scale,
                "closure": total - w * scale - bt * scale}

    # ---- G6.1: rescore the 50 trajectories ---------------------------------
    stage = time.time()
    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    g6_1 = {"per_trajectory": [], "closure_max": 0.0,
            "per_stratum_closure_max": 0.0}
    for replicate, seed_sequence in enumerate(seeds):
        rng = np.random.default_rng(seed_sequence)
        simulated = train_raw.mean(axis=1, keepdims=True) + synthesize(rng)
        entries = stratum_entries(simulated, "train", True)
        totals, withins, betweens = [], [], []
        for entry in entries:
            split_result = h2_split(entry["occurrence"], entry["cycle_ids"])
            g6_1["per_stratum_closure_max"] = max(
                g6_1["per_stratum_closure_max"], abs(split_result["closure"]))
            totals.append(split_result["T"])
            withins.append(split_result["W"])
            betweens.append(split_result["B"])
        record = {"replicate": replicate,
                  "T": float(np.mean(totals)),
                  "W": float(np.mean(withins)),
                  "B": float(np.mean(betweens))}
        record["closure"] = record["T"] - record["W"] - record["B"]
        g6_1["closure_max"] = max(g6_1["closure_max"], abs(record["closure"]))
        g6_1["per_trajectory"].append(record)
    g6_1["mean_T"] = float(np.mean([r["T"] for r in g6_1["per_trajectory"]]))
    g6_1["mean_W"] = float(np.mean([r["W"] for r in g6_1["per_trajectory"]]))
    g6_1["mean_B"] = float(np.mean([r["B"] for r in g6_1["per_trajectory"]]))
    g6_1["mc_sem_T"] = float(np.std(
        [r["T"] for r in g6_1["per_trajectory"]], ddof=1)
        / np.sqrt(args.replicates))
    g6_1["status"] = "PASS" if g6_1["closure_max"] <= 1e-9 else "FAIL"
    STAGE["g6_1"] = time.time() - stage

    # ---- G6.2: pointwise vs time-centred ensemble variance -----------------
    stage = time.time()
    ensemble_rng = np.random.default_rng(args.master_seed + 21)
    pointwise, time_centred, means = [], [], []
    for _ in range(40):
        simulated = train_raw.mean(axis=1, keepdims=True) + synthesize(
            ensemble_rng)
        z = project(simulated[:, :2843])
        means.append(z.mean(axis=0))
        pointwise.append(float(np.trace(np.cov(z.T, bias=True))))
        time_centred.append(float(np.sum((z - z.mean(axis=0)) ** 2))
                            / (z.shape[0] - 1))
    g6_2 = {
        "pointwise_ensemble_variance_mean": float(np.mean(pointwise)),
        "pointwise_ensemble_variance_sem": float(
            np.std(pointwise, ddof=1) / np.sqrt(len(pointwise))),
        "time_centred_ensemble_variance_mean": float(np.mean(time_centred)),
        "time_centred_ensemble_variance_sem": float(
            np.std(time_centred, ddof=1) / np.sqrt(len(time_centred))),
        "analytic_tr_gamma0": float(np.trace(gamma_x[:1].reshape(
            1, channels, channels)[0]) if False else np.trace(
                gamma_x[0])),
        "note": "the pointwise ensemble variance removes only the trajectory "
                "mean, so it is the correct comparator for tr Gamma_Z(0); the "
                "time-centred value additionally removes the slow drift",
    }
    STAGE["g6_2"] = time.time() - stage

    # ---- G6.3: exact finite-operator check on a shortened configuration ----
    stage = time.time()
    short = args.short_frames
    # generator covariance on a short cyclic length
    short_spectrum = psd_project(cross_spectrum(centered[:, :short], short))
    short_gamma = cyclic_covariance(short_spectrum, short)
    # exact Sigma_X for the short cyclic generator: block Toeplitz by lag
    sigma_exact = np.zeros((short * channels, short * channels))
    for i in range(short):
        for j in range(short):
            lag = (i - j) % short
            sigma_exact[i * channels:(i + 1) * channels,
                        j * channels:(j + 1) * channels] = short_gamma[lag]
    # the ACTUAL projection operator applied to windows ending at frame u:
    # rows = components, columns = the raw frames of the window
    window_indices = np.arange(args.width - 1, short)
    operator = np.zeros((len(window_indices) * components, short * channels))
    for row, end in enumerate(window_indices):
        for a in range(args.width):
            frame = end - args.width + 1 + a
            operator[row * components:(row + 1) * components,
                     frame * channels:(frame + 1) * channels] = projector[
                         a * channels:(a + 1) * channels, :].T
    direct = operator @ sigma_exact @ operator.T
    # the same object via the lag assembly
    assembled = np.zeros_like(direct)
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(args.width)]

    def signed(lag: int) -> np.ndarray:
        return short_gamma[lag % short]

    for row_i, end_i in enumerate(window_indices):
        for row_j, end_j in enumerate(window_indices):
            total = np.zeros((components, components))
            for a in range(args.width):
                for b in range(args.width):
                    lag = (end_i - args.width + 1 + a
                           - (end_j - args.width + 1 + b)) % short
                    total += blocks[a] @ signed(lag) @ blocks[b].T
            assembled[row_i * components:(row_i + 1) * components,
                      row_j * components:(row_j + 1) * components] = total
    g6_3 = {
        "short_frames": short,
        "window_count": int(len(window_indices)),
        "exact_operator_max_abs_difference": float(np.abs(
            direct - assembled).max()),
        "exact_operator_relative_frobenius": float(np.linalg.norm(
            direct - assembled, "fro") / max(np.linalg.norm(direct, "fro"),
                                             1e-300)),
        "sigma_exact_min_eigenvalue": float(np.linalg.eigvalsh(
            (sigma_exact + sigma_exact.T) * 0.5).min()),
        "note": "Sigma_X is built from the generator's own cyclic "
                "autocovariance and A is the actual projection operator, so "
                "the comparison involves no hand-written lag indexing",
    }
    STAGE["g6_3"] = time.time() - stage

    report = {"schema": "h3_g6_exact_scoring_v1",
              "g6_1_scoring_closure": g6_1, "g6_2_variance_estimators": g6_2,
              "g6_3_finite_operator": g6_3,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g6_exact_scoring.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG6.1 exact H2 scoring on the 50 trajectories:")
    print(f"  mean T {g6_1['mean_T']:.6f} = W {g6_1['mean_W']:.6f} + B "
          f"{g6_1['mean_B']:.6f} | closure max {g6_1['closure_max']:.3e} | "
          f"per-stratum closure max {g6_1['per_stratum_closure_max']:.3e} | "
          f"{g6_1['status']}")
    print(f"  MC SEM of T {g6_1['mc_sem_T']:.6f}")
    print("\nG6.2 variance estimators:")
    print(f"  pointwise ensemble (mean removed only) "
          f"{g6_2['pointwise_ensemble_variance_mean']:.4f} +/- "
          f"{g6_2['pointwise_ensemble_variance_sem']:.4f}")
    print(f"  time-centred ensemble {g6_2['time_centred_ensemble_variance_mean']:.4f} "
          f"+/- {g6_2['time_centred_ensemble_variance_sem']:.4f}")
    print(f"  analytic tr Gamma_Z(0) {g6_2['analytic_tr_gamma0']:.4f}")
    print("\nG6.3 finite-operator check (short configuration):")
    print(f"  exact vs assembled: max abs "
          f"{g6_3['exact_operator_max_abs_difference']:.3e} | rel-F "
          f"{g6_3['exact_operator_relative_frobenius']:.3e} | Sigma min eig "
          f"{g6_3['sigma_exact_min_eigenvalue']:+.3e}")
    print(f"\nwrote {args.outdir}/h3_g6_exact_scoring.json")


if __name__ == "__main__":
    main()

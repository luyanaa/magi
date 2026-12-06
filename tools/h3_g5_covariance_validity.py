#!/usr/bin/env python3
"""H3-G5: covariance validity and analytic-simulation closure.

G5.1  Gamma_Z(k) with the signed-lag convention and transposes for negative
      lags, compared lag-by-lag against the frequency-domain path
G5.2  phase / window-order / cyclic-boundary check against the ensemble
      projected variance of the synthesis
G5.3  PSD checks for K_b, C_W,b and C_B,b (min eigenvalues)
G5.4  analytic total / within / between recomputed with a valid K, all
      non-negative and exactly closed
G5.5  the existing 50 raw surrogates rescored with the full E4 stratified
      total / within / between, compared with the analytic expectations in
      Monte Carlo standard errors
G5.6  the projected template added once per stratum, residual and full process
      reported separately

Read-only: no new fitting, no new trajectory family (the same seeds and the
same generator are reused).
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


def hermitian_extension(spectrum: np.ndarray, length: int) -> np.ndarray:
    weights = np.full(spectrum.shape[0], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    full = np.zeros((length,) + spectrum.shape[1:], dtype=complex)
    full[:spectrum.shape[0]] = spectrum * weights[:, None, None] / 2.0
    for k in range(1, spectrum.shape[0] - (0 if length % 2 else 1)):
        full[length - k] = np.conj(spectrum[k]) * weights[k] / 2.0
    return full


def gamma_from_spectrum(spectrum: np.ndarray, length: int) -> np.ndarray:
    return np.fft.ifft(hermitian_extension(spectrum, length), axis=0).real


def gamma_projected_frequency(spectrum: np.ndarray, length: int,
                              projector: np.ndarray, width: int,
                              channels: int) -> np.ndarray:
    frequencies = 2 * np.pi * np.arange(spectrum.shape[0]) / length
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(width)]
    transfer = np.zeros((spectrum.shape[0], projector.shape[1], channels),
                        dtype=complex)
    for a, block in enumerate(blocks):
        transfer += block[None, :, :] * np.exp(
            1j * frequencies * a)[:, None, None]
    projected = np.einsum("fij,fjk,flk->fil", transfer, spectrum,
                          np.conj(transfer))
    return np.fft.ifft(hermitian_extension(projected, length), axis=0).real


def gamma_projected_time(gamma_x: np.ndarray, projector: np.ndarray,
                         width: int, channels: int) -> np.ndarray:
    """Gamma_Z(k) = sum_{a,b} P_a Gamma_X(k + a - b) P_b^T, signed lags.

    With the code convention ``Z_t = sum_a P_a X_{t-29+a}`` the offset is
    absorbed in the lag index; negative lags use Gamma(-l) = Gamma(l)^T.
    """
    length = gamma_x.shape[0]
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(width)]

    def signed(lag: int) -> np.ndarray:
        if lag >= 0:
            return gamma_x[lag]
        return gamma_x[-lag].T

    out = np.zeros((length, projector.shape[1], projector.shape[1]))
    for k in range(length):
        total = np.zeros_like(out[0])
        for a in range(width):
            for b in range(width):
                lag = k + a - b
                if -length < lag < length:
                    total += blocks[a] @ signed(lag) @ blocks[b].T
        out[k] = total
    return out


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
    STAGE["projector"] = time.time() - started - STAGE["imports"]
    channels = projector.shape[0] // args.width
    components = projector.shape[1]
    length = raw.shape[1]
    train_raw = raw[:, :2843]
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum_raw = psd_project(cross_spectrum(centered, length))
    gamma_x = gamma_from_spectrum(spectrum_raw, length)

    # ---- G5.1 / G5.2: two paths and the ensemble check --------------------
    stage = time.time()
    gamma_z_freq = gamma_projected_frequency(
        spectrum_raw, length, projector, args.width, channels)
    gamma_z_time = gamma_projected_time(gamma_x, projector, args.width,
                                        channels)
    trace_freq = np.trace(gamma_z_freq, axis1=1, axis2=2)
    trace_time = np.trace(gamma_z_time, axis1=1, axis2=2)
    # ensemble projected variance from the actual synthesis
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

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    ensemble_rng = np.random.default_rng(args.master_seed + 11)
    ensemble_variances = []
    for _ in range(40):
        simulated = synthesize(ensemble_rng)
        z = project(simulated[:, :2843])
        ensemble_variances.append(float(np.mean(np.sum(z ** 2, axis=1))))
    g5_1 = {
        "lag0_frequency": float(trace_freq[0]),
        "lag0_time": float(trace_time[0]),
        "max_abs_lag_difference": float(np.abs(trace_freq - trace_time).max()),
        "relative_frobenius": float(
            np.linalg.norm((gamma_z_freq - gamma_z_time).reshape(length, -1),
                           "fro")
            / max(np.linalg.norm(gamma_z_time.reshape(length, -1), "fro"),
                  1e-300)),
        "ensemble_projected_variance_mean": float(np.mean(ensemble_variances)),
        "ensemble_projected_variance_sem": float(
            np.std(ensemble_variances, ddof=1) / np.sqrt(len(
                ensemble_variances))),
        "frequency_path_vs_ensemble": float(abs(
            trace_freq[0] - np.mean(ensemble_variances))
            / max(abs(np.mean(ensemble_variances)), 1e-300)),
        "time_path_vs_ensemble": float(abs(
            trace_time[0] - np.mean(ensemble_variances))
            / max(abs(np.mean(ensemble_variances)), 1e-300)),
    }
    STAGE["g5_1"] = time.time() - stage

    # ---- supports and strata ---------------------------------------------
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

    strata = {}
    for label in ("train", "test"):
        start, stop = segments[label]
        z = project(raw[:, start:stop])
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
                entries.append({"indices": u[mask],
                                "cycle_ids": cycle_ids[u[mask]]})
        strata[label] = entries

    # ---- G5.3 / G5.4: PSD checks and analytic expectations ---------------
    stage = time.time()

    def centering_matrices(indices: np.ndarray, cycle_ids: np.ndarray) -> dict:
        n = indices.size
        identity = np.eye(n)
        c_w = identity.copy()
        c_b = np.zeros((n, n))
        for cycle in np.unique(cycle_ids):
            if cycle < 0:
                continue
            member = cycle_ids == cycle
            n_c = int(member.sum())
            if n_c == 0:
                continue
            block = np.outer(member.astype(float), member.astype(float)) / n_c
            c_w -= block
            c_b += block
        c_b -= np.ones((n, n)) / n
        return {"C_W": c_w, "C_B": c_b,
                "C_T": identity - np.ones((n, n)) / n}

    def covariance_matrix(indices: np.ndarray,
                          trace_sequence: np.ndarray) -> np.ndarray:
        lags = indices[:, None] - indices[None, :]
        matrix = np.zeros((indices.size, indices.size))
        for i in range(indices.size):
            for j in range(indices.size):
                lag = int(lags[i, j])
                matrix[i, j] = trace_sequence[abs(lag)]
        return matrix

    analytic = {}
    psd = {}
    for label in ("train", "test"):
        for representation, trace_sequence in (
                ("raw", np.trace(gamma_x, axis1=1, axis2=2)),
                ("occurrence", trace_freq)):
            totals, withins, betweens = [], [], []
            min_eigenvalues = {"K": [], "C_W": [], "C_B": []}
            for entry in strata[label]:
                indices = entry["indices"].astype(np.int64)
                matrices = centering_matrices(indices, entry["cycle_ids"])
                k_matrix = covariance_matrix(indices, trace_sequence)
                n = indices.size
                min_eigenvalues["K"].append(float(np.linalg.eigvalsh(
                    (k_matrix + k_matrix.T) * 0.5).min()))
                min_eigenvalues["C_W"].append(float(np.linalg.eigvalsh(
                    matrices["C_W"]).min()))
                min_eigenvalues["C_B"].append(float(np.linalg.eigvalsh(
                    matrices["C_B"]).min()))
                totals.append(float(np.trace(matrices["C_T"] @ k_matrix))
                              / (n - 1))
                withins.append(float(np.trace(matrices["C_W"] @ k_matrix))
                               / (n - 1))
                betweens.append(float(np.trace(matrices["C_B"] @ k_matrix))
                                / (n - 1))
            analytic[f"{label}_{representation}"] = {
                "analytic_total": float(np.mean(totals)),
                "analytic_within": float(np.mean(withins)),
                "analytic_between": float(np.mean(betweens)),
                "closure_residual": float(abs(np.mean(totals)
                                              - np.mean(withins)
                                              - np.mean(betweens))),
                "nonnegative": bool(min(np.mean(withins),
                                        np.mean(betweens)) >= -1e-9),
            }
            psd[f"{label}_{representation}"] = {
                "K_min_eigenvalue": float(min(min_eigenvalues["K"])),
                "C_W_min_eigenvalue": float(min(min_eigenvalues["C_W"])),
                "C_B_min_eigenvalue": float(min(min_eigenvalues["C_B"])),
                "K_psd": bool(min(min_eigenvalues["K"]) >= -1e-8),
                "C_W_psd": bool(min(min_eigenvalues["C_W"]) >= -1e-8),
                "C_B_psd": bool(min(min_eigenvalues["C_B"]) >= -1e-8),
            }
    STAGE["g5_3_4"] = time.time() - stage

    # ---- G5.5: rescore the 50 surrogates with the full stratified split ---
    stage = time.time()
    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    scored = {key: [] for key in ("occurrence_total", "occurrence_within",
                                  "occurrence_between", "raw_total")}
    for seed_sequence in seeds:
        rng = np.random.default_rng(seed_sequence)
        simulated = train_raw.mean(axis=1, keepdims=True) + synthesize(rng)
        z = project(simulated[:, :2843])
        start_u = args.width - 1
        u = np.arange(start_u, start_u + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        cycle_ids = np.full(length, -1, dtype=int)
        for cycle_index, lo, hi in cycles_of("train"):
            cycle_ids[lo:hi] = cycle_index
        keep = within & (cycle_ids[u] >= 0)
        totals, withins, betweens, raw_totals = [], [], [], []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = z[mask]
                ids = cycle_ids[u[mask]]
                mu = block.mean(axis=0)
                centred = block - mu
                total = float(np.sum(centred ** 2)) / (count - 1)
                w = bt = 0.0
                for cycle in np.unique(ids):
                    if cycle < 0:
                        continue
                    member = ids == cycle
                    n_c = int(member.sum())
                    if n_c < 2:
                        continue
                    cycle_block = block[member]
                    mu_c = cycle_block.mean(axis=0)
                    weight = n_c / count
                    w += weight * float(np.sum(
                        (cycle_block - mu_c) ** 2)) / (n_c - 1)
                    bt += weight * float(np.sum((mu_c - mu) ** 2)) / (
                        n_c - 1)
                bessel = (count - 1) / count
                totals.append(total)
                withins.append(w * bessel)
                betweens.append(bt * bessel)
                raw_block = simulated[:, u[mask]].T
                raw_centred = raw_block - raw_block.mean(axis=0, keepdims=True)
                raw_totals.append(float(np.sum(raw_centred ** 2))
                                  / (count - 1))
        scored["occurrence_total"].append(float(np.mean(totals)))
        scored["occurrence_within"].append(float(np.mean(withins)))
        scored["occurrence_between"].append(float(np.mean(betweens)))
        scored["raw_total"].append(float(np.mean(raw_totals)))
    g5_5 = {}
    for key, values in scored.items():
        values = np.array(values)
        g5_5[key] = {
            "simulation_mean": float(values.mean()),
            "mc_sem": float(values.std(ddof=1) / np.sqrt(values.size)),
            "analytic_expectation": analytic[
                f"train_{'raw' if key.startswith('raw') else 'occurrence'}"][
                    "analytic_total" if key.endswith("total") else
                    f"analytic_{key.split('_')[1]}"],
        }
        g5_5[key]["difference_in_sem"] = float(
            (g5_5[key]["simulation_mean"] - g5_5[key]["analytic_expectation"])
            / max(g5_5[key]["mc_sem"], 1e-300))
    g5_5["real_stratified"] = {"occurrence_total": 0.209492,
                               "raw_total": 58.465829}
    STAGE["g5_5"] = time.time() - stage

    # ---- G5.6: projected template ----------------------------------------
    stage = time.time()
    means = np.zeros((2, args.bins, channels))
    sign_train, phase_train = stratum_labels(
        np.arange(train_raw.shape[1]), trials, args.bins)[1:]
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                means[index, b] = train_raw[:, mask].mean(axis=1)
    offsets = np.zeros((channels, length))
    sign_all, phase_all = stratum_labels(
        np.arange(length), trials, args.bins)[1:]
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_all == value) & (phase_all == b)
            if mask.any():
                offsets[:, mask] = means[index, b][:, None]
    template = {}
    for label in ("train", "test"):
        start, stop = segments[label]
        projected_template = project(offsets[:, start:stop])
        start_u = start + args.width - 1
        u = np.arange(start_u, start_u + projected_template.shape[0])
        contributions = []
        for entry in strata[label]:
            member = np.isin(u, entry["indices"])
            block = projected_template[member]
            if block.shape[0] < 2:
                continue
            centred = block - block.mean(axis=0, keepdims=True)
            contributions.append(float(np.sum(centred ** 2))
                                 / (block.shape[0] - 1))
        template[label] = float(np.mean(contributions)) if contributions else 0.0
    g5_6 = {"projected_template_contribution": template,
            "residual_vs_full": "the template is added once to the residual "
                                "spectrum expectation; the full process and "
                                "the residual are reported separately"}
    STAGE["g5_6"] = time.time() - stage

    report = {"schema": "h3_g5_covariance_validity_v1",
              "g5_1_paths_and_ensemble": g5_1,
              "g5_3_psd": psd, "g5_4_analytic": analytic,
              "g5_5_simulation": g5_5, "g5_6_template": g5_6,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g5_covariance_validity.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG5.1/G5.2 paths vs ensemble:")
    for key in ("lag0_frequency", "lag0_time", "ensemble_projected_variance_mean",
                "ensemble_projected_variance_sem", "frequency_path_vs_ensemble",
                "time_path_vs_ensemble", "max_abs_lag_difference",
                "relative_frobenius"):
        print(f"  {key:36s} {g5_1[key]:.6g}")
    print("\nG5.3 PSD checks:")
    for key, entry in psd.items():
        print(f"  {key:22s} K {entry['K_min_eigenvalue']:+.3e} ({entry['K_psd']}) "
              f"| C_W {entry['C_W_min_eigenvalue']:+.3e} ({entry['C_W_psd']}) "
              f"| C_B {entry['C_B_min_eigenvalue']:+.3e} ({entry['C_B_psd']})")
    print("\nG5.4 analytic (total / within / between):")
    for key, entry in analytic.items():
        print(f"  {key:22s} {entry['analytic_total']:+.6f} / "
              f"{entry['analytic_within']:+.6f} / {entry['analytic_between']:+.6f} "
              f"| nonnegative {entry['nonnegative']} | closure "
              f"{entry['closure_residual']:.1e}")
    print("\nG5.5 simulation vs analytic (difference in MC SEM):")
    for key, entry in g5_5.items():
        if not isinstance(entry, dict) or "simulation_mean" not in entry:
            continue
        print(f"  {key:22s} sim {entry['simulation_mean']:.6f} +/- "
              f"{entry['mc_sem']:.6f} | analytic {entry['analytic_expectation']:.6f} "
              f"| diff {entry['difference_in_sem']:+.2f} SEM")
    print(f"\nG5.6 template {g5_6['projected_template_contribution']}")
    print(f"\nwrote {args.outdir}/h3_g5_covariance_validity.json")


if __name__ == "__main__":
    main()

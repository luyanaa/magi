#!/usr/bin/env python3
"""H3-G4: estimator-consistency audit (analytic + rescoring of the 50 sims).

G4.1  what estimator the H3-P2 ``projected_trace`` used (pooled or stratified)
G4.2  the 16-strata equal-weight analytic E4 total for raw and occurrence,
      train and test:
          E T_E4 = (1/B) sum_b [ n_b tr Gamma(0)
                                 - (1/n_b) sum_{s,t in U_b} tr Gamma(t-s) ]
                   / (n_b - 1)
G4.3  analytic within/between via cycle-grouped centering operators with
      C_T = C_W + C_B and the decomposition closure checked
G4.4  two independent computations of Gamma_Z(k): the frequency-domain
      transfer function and the time-domain delay-block summation, plus the
      generator ensemble second moments
G4.5  the H3b template contribution computed from the PROJECTED template, per
      stratum, added once
G4.6  comparison with the existing 50 trajectories, rescored with the strict
      stratified estimator, with differences in Monte Carlo standard errors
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


def gamma_from_spectrum(spectrum: np.ndarray, length: int) -> np.ndarray:
    """Full two-sided autocovariance sequence of a one-sided spectrum."""
    weights = np.full(spectrum.shape[0], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    full = np.zeros((length,) + spectrum.shape[1:], dtype=complex)
    full[:spectrum.shape[0]] = spectrum * weights[:, None, None] / 2.0
    for k in range(1, spectrum.shape[0] - (0 if length % 2 else 1)):
        full[length - k] = np.conj(spectrum[k]) * weights[k] / 2.0
    return np.fft.ifft(full, axis=0).real


def gamma_projected_frequency(spectrum: np.ndarray, length: int,
                              projector: np.ndarray, width: int,
                              channels: int) -> np.ndarray:
    """Gamma_Z(k) via the projected transfer function."""
    frequencies = 2 * np.pi * np.arange(spectrum.shape[0]) / length
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(width)]
    transfer = np.zeros((spectrum.shape[0], projector.shape[1], channels),
                        dtype=complex)
    for a, block in enumerate(blocks):
        transfer += block[None, :, :] * np.exp(
            -1j * frequencies * a)[:, None, None]
    projected = np.einsum("fij,fjk,flk->fil", transfer, spectrum,
                          np.conj(transfer))
    weights = np.full(projected.shape[0], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    full = np.zeros((length,) + projected.shape[1:], dtype=complex)
    full[:projected.shape[0]] = projected * weights[:, None, None] / 2.0
    for k in range(1, projected.shape[0] - (0 if length % 2 else 1)):
        full[length - k] = np.conj(projected[k]) * weights[k] / 2.0
    return np.fft.ifft(full, axis=0).real


def gamma_projected_time(gamma_x: np.ndarray, projector: np.ndarray,
                         width: int, channels: int) -> np.ndarray:
    """Gamma_Z(k) via the time-domain delay-block summation."""
    length = gamma_x.shape[0]
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(width)]
    out = np.zeros((length, projector.shape[1], projector.shape[1]))
    for k in range(length):
        total = np.zeros_like(out[0])
        for a in range(width):
            for b in range(width):
                lag = k + a - b
                if 0 <= lag < length:
                    total += blocks[a] @ gamma_x[lag] @ blocks[b].T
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

    # ---- supports: strata and cycles on the strict same-end set -----------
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

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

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
        on_cycles = np.zeros(u.size, dtype=bool)
        cycle_ids = np.full(length, -1, dtype=int)
        for cycle_index, lo, hi in cycles_of(label):
            on_cycles |= (u >= lo) & (u < hi)
            cycle_ids[lo:hi] = cycle_index
        keep = within & on_cycles
        entries = []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                indices = u[mask]
                entries.append({
                    "sign": int(value), "phase_bin": int(b),
                    "indices": indices,
                    "cycle_ids": cycle_ids[indices],
                    "occurrence": z[mask],
                    "raw": raw[:, indices].T,
                })
        strata[label] = entries
    STAGE["supports"] = time.time() - started - STAGE["projector"] \
        - STAGE["imports"]

    # ---- G4.4: two independent Gamma_Z paths ------------------------------
    stage = time.time()
    spectrum_raw = psd_project(cross_spectrum(centered, length))
    gamma_x = gamma_from_spectrum(spectrum_raw, length)
    gamma_z_frequency = gamma_projected_frequency(
        spectrum_raw, length, projector, args.width, channels)
    gamma_z_time = gamma_projected_time(gamma_x, projector, args.width,
                                        channels)
    trace_frequency = np.trace(gamma_z_frequency, axis1=1, axis2=2)
    trace_time = np.trace(gamma_z_time, axis1=1, axis2=2)
    g4_4 = {
        "gamma_z_max_abs_difference": float(np.abs(
            gamma_z_frequency - gamma_z_time).max()),
        "gamma_z_relative_frobenius": float(
            np.linalg.norm((gamma_z_frequency - gamma_z_time).reshape(
                length, -1), "fro")
            / max(np.linalg.norm(gamma_z_time.reshape(length, -1), "fro"),
                  1e-300)),
        "trace_gamma0_frequency": float(trace_frequency[0]),
        "trace_gamma0_time": float(trace_time[0]),
        "trace_sequence_max_abs_difference": float(np.abs(
            trace_frequency - trace_time).max()),
        "uncentered_empirical_projected_variance": float(np.trace(
            (project(raw[:, :2843]) - project(raw[:, :2843]).mean(axis=0))
            .T @ (project(raw[:, :2843]) - project(raw[:, :2843]).mean(axis=0))
            / (project(raw[:, :2843]).shape[0] - 1))),
    }
    STAGE["g4_4"] = time.time() - stage

    # ---- G4.2 / G4.3: stratified analytic expectations --------------------
    stage = time.time()

    def analytic_stratum(trace_sequence: np.ndarray,
                         indices: np.ndarray) -> dict:
        n = indices.size
        lag_counts = np.bincount(
            np.abs(indices[:, None] - indices[None, :]).ravel(),
            minlength=trace_sequence.size)[:trace_sequence.size]
        double_sum = float(np.sum(lag_counts * trace_sequence))
        gamma0 = float(trace_sequence[0])
        return {"n": int(n),
                "expectation": float((n * gamma0 - double_sum / n)
                                     / (n - 1))}

    def analytic_within_between(trace_sequence: np.ndarray,
                                indices: np.ndarray,
                                cycle_ids: np.ndarray) -> dict:
        """Within/between via the centering operators (Bessel convention).

        K_ij = tr Gamma(t_i - t_j); C_T = I - 11^T/n is the total centering,
        C_W the block-diagonal (per-cycle) centering and C_B = C_T - C_W, so
        the decomposition closes exactly by construction.
        """
        n = indices.size
        lags = np.abs(indices[:, None] - indices[None, :])
        matrix = np.where(lags < trace_sequence.size,
                          trace_sequence[np.clip(lags, 0,
                                                 trace_sequence.size - 1)],
                          0.0)
        ones = np.ones(n)
        total_trace = float(np.trace(matrix)
                            - ones @ matrix @ ones / n)
        within_trace = 0.0
        for cycle in np.unique(cycle_ids):
            if cycle < 0:
                continue
            member = cycle_ids == cycle
            n_c = int(member.sum())
            if n_c < 2:
                continue
            block = matrix[np.ix_(member, member)]
            block_ones = np.ones(n_c)
            within_trace += float(np.trace(block)
                                  - block_ones @ block @ block_ones / n_c)
        between_trace = total_trace - within_trace
        return {"total_scaled": total_trace / (n - 1),
                "within_scaled": within_trace / (n - 1),
                "between_scaled": between_trace / (n - 1)}

    g4_2, g4_3 = {}, {}
    for label in ("train", "test"):
        for representation in ("raw", "occurrence"):
            trace_sequence = (trace_time if representation == "occurrence"
                              else gamma_from_spectrum(spectrum_raw, length)
                              .trace(axis1=1, axis2=2))
            totals, within_list, between_list = [], [], []
            for entry in strata[label]:
                indices = entry["indices"].astype(np.int64)
                totals.append(analytic_stratum(trace_sequence, indices))
                split_result = analytic_within_between(
                    trace_sequence, indices, entry["cycle_ids"])
                within_list.append(split_result["within_scaled"])
                between_list.append(split_result["between_scaled"])
            g4_2[f"{label}_{representation}"] = {
                "strata": len(totals),
                "analytic_total": float(np.mean([t["expectation"]
                                                 for t in totals])),
                "mean_n": float(np.mean([t["n"] for t in totals])),
            }
            g4_3[f"{label}_{representation}"] = {
                "analytic_within": float(np.mean(within_list)),
                "analytic_between": float(np.mean(between_list)),
                "closure_residual": float(abs(
                    np.mean(within_list) + np.mean(between_list)
                    - np.mean([t["expectation"] for t in totals]))),
            }
    STAGE["g4_2_3"] = time.time() - stage

    # ---- G4.5: template contribution from the projected template ----------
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
            centered_block = block - block.mean(axis=0, keepdims=True)
            contributions.append(float(np.sum(centered_block ** 2))
                                 / (block.shape[0] - 1))
        template[label] = float(np.mean(contributions)) if contributions else 0.0
    g4_5 = {"projected_template_contribution": template,
            "note": "the template is projected through the frozen projector "
                    "and its per-stratum contribution is computed once"}
    STAGE["g4_5"] = time.time() - stage

    # ---- G4.6: rescore the 50 trajectories with the stratified estimator --
    stage = time.time()
    def synthesize(spectrum: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        roots = np.linalg.cholesky(spectrum + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        values[0] = values[0].real
        if length % 2 == 0:
            values[-1] = values[-1].real
        return np.fft.irfft(values, n=length, axis=0).T * np.sqrt(length)

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    scored = {"train_occurrence": [], "train_raw": [],
              "pooled_train_occurrence": []}
    for seed_sequence in seeds:
        rng = np.random.default_rng(seed_sequence)
        simulated = train_raw.mean(axis=1, keepdims=True) \
            + synthesize(spectrum_raw, rng)
        z_all = project(simulated[:, :2843])
        start_u = args.width - 1
        u = np.arange(start_u, start_u + z_all.shape[0])
        _, sign, phase = stratum_labels(u, trials, args.bins)
        index_all = stratum_labels(u, trials, args.bins)[0]
        within = np.array([
            index_all[i] >= 0
            and u[i] >= trials[index_all[i]][0] + args.width - 1
            for i in range(u.size)])
        cycle_ids = np.full(length, -1, dtype=int)
        for cycle_index, lo, hi in cycles_of("train"):
            cycle_ids[lo:hi] = cycle_index
        keep = within & (cycle_ids[u] >= 0)
        # stratified occurrence trace
        totals = []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = z_all[mask]
                centered_block = block - block.mean(axis=0, keepdims=True)
                totals.append(float(np.sum(centered_block ** 2)) / (count - 1))
        scored["train_occurrence"].append(float(np.mean(totals)))
        # stratified raw trace
        raw_totals = []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = simulated[:, u[mask]].T
                centered_block = block - block.mean(axis=0, keepdims=True)
                raw_totals.append(float(np.sum(centered_block ** 2))
                                  / (count - 1))
        scored["train_raw"].append(float(np.mean(raw_totals)))
        pooled = z_all[keep]
        pooled = pooled - pooled.mean(axis=0, keepdims=True)
        scored["pooled_train_occurrence"].append(float(np.sum(pooled ** 2))
                                                 / (pooled.shape[0] - 1))
    g4_6 = {
        "simulation_stratified_occurrence_mean": float(np.mean(
            scored["train_occurrence"])),
        "simulation_stratified_occurrence_mc_sem": float(np.std(
            scored["train_occurrence"], ddof=1) / np.sqrt(args.replicates)),
        "simulation_stratified_raw_mean": float(np.mean(scored["train_raw"])),
        "simulation_stratified_raw_mc_sem": float(np.std(
            scored["train_raw"], ddof=1) / np.sqrt(args.replicates)),
        "simulation_pooled_occurrence_mean": float(np.mean(
            scored["pooled_train_occurrence"])),
        "real_stratified_occurrence": 0.209492,
        "real_stratified_raw": 58.465829,
        "analytic_stratified_occurrence": g4_2["train_occurrence"][
            "analytic_total"],
        "analytic_stratified_raw": g4_2["train_raw"]["analytic_total"],
        "h3_p2_used_pooled_estimator": True,
    }
    STAGE["g4_6"] = time.time() - stage

    report = {
        "schema": "h3_g4_estimator_consistency_v1",
        "g4_1": {
            "h3_p2_projected_trace_estimator": "POOLED (single centering over "
                                               "the whole window set), not the "
                                               "E4 stratified equal-weight "
                                               "total",
            "evidence": "tools/h3_g2_s_p2_p3.py computes windows -> centered "
                        "-> trace = sum of squared centered values / n, with a "
                        "single centering operator",
        },
        "g4_2_analytic_stratified": g4_2,
        "g4_3_within_between": g4_3,
        "g4_4_gamma_z_paths": g4_4,
        "g4_5_template": g4_5,
        "g4_6_comparison": g4_6,
        "stage_seconds": STAGE,
        "total_seconds": time.time() - started,
    }
    (args.outdir / "h3_g4_estimator_consistency.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG4.4 Gamma_Z paths:")
    print(f"  max abs diff {g4_4['gamma_z_max_abs_difference']:.3e} | rel-F "
          f"{g4_4['gamma_z_relative_frobenius']:.3e} | tr Gamma(0) freq "
          f"{g4_4['trace_gamma0_frequency']:.4f} vs time "
          f"{g4_4['trace_gamma0_time']:.4f}")
    print(f"  uncentered empirical projected variance "
          f"{g4_4['uncentered_empirical_projected_variance']:.4f}")
    print("\nG4.2 stratified analytic totals:")
    for key, entry in g4_2.items():
        print(f"  {key:22s} strata {entry['strata']} mean n "
              f"{entry['mean_n']:.1f} | analytic total "
              f"{entry['analytic_total']:.6f}")
    print("\nG4.3 within/between (Bessel-scaled):")
    for key, entry in g4_3.items():
        print(f"  {key:22s} within {entry['analytic_within']:.6f} between "
              f"{entry['analytic_between']:.6f} closure "
              f"{entry['closure_residual']:.2e}")
    print(f"\nG4.5 projected-template contribution: {g4_5['projected_template_contribution']}")
    print("\nG4.6 comparison:")
    for key in ("analytic_stratified_occurrence", "simulation_stratified_occurrence_mean",
                "real_stratified_occurrence", "analytic_stratified_raw",
                "simulation_stratified_raw_mean", "real_stratified_raw",
                "simulation_pooled_occurrence_mean"):
        print(f"  {key:42s} {g4_6[key]:.6f}")
    print(f"  MC SEMs: occurrence {g4_6['simulation_stratified_occurrence_mc_sem']:.6f} "
          f"| raw {g4_6['simulation_stratified_raw_mc_sem']:.6f}")
    print(f"\nwrote {args.outdir}/h3_g4_estimator_consistency.json")


if __name__ == "__main__":
    main()

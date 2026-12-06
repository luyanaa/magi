#!/usr/bin/env python3
"""P4 -- H3: stationary Gaussian reference for the E4 between/within drift.

Two clearly distinct references, both train-only:

* **H3a** strictly stationary: ``X_t = mu + eps_t`` with ``eps`` a stationary
  Gaussian process whose cross-spectrum is the training segment's estimated
  cross-spectrum (frequency-domain synthesis, PSD-projected).
* **H3b** periodic conditional mean plus stationary residual:
  ``X_t = m(b_t) + eps_t`` where ``b_t`` is the recorded stimulus sign/phase
  label and ``m`` is fitted on the training segment only and shared across all
  cycles.

Both are pushed through the same frozen 1500x14 projector, with the same cycle
boundaries, sign x phase bins, within-stage end frames and stratified
estimator, and the frozen statistic

    D = log(r_occ,between / r_raw,between) - log(r_occ,within / r_raw,within)

is evaluated per replicate (real recording: D = 0.5628, CI [-0.0157, 1.1244]).

The pilot only validates the generator and the matching quality against
predeclared train-only gates; if the gates fail the tool reports
``H3_NULL_MISMATCH`` and no formal Monte Carlo is run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from audit_g3_phase_matched import stratum_labels  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)

GATES = {
    "raw_lag0_relative_frobenius": 1e-3,
    "acf_lag1_to_30_mean_relative": 0.20,
    "cross_lag1_to_30_mean_relative": 0.35,
    "projected_trace_relative": 0.10,
    "same_end_identity_residual": 1e-9,
    "predeclared": True,
    "note": "frozen before the pilot; engineering starting points derived from "
            "the N1 experience that low-order raw matching is insufficient",
}


def synthesize(train_raw: np.ndarray, length: int, rng: np.random.Generator,
               seed_scale: float = 2.0) -> np.ndarray:
    """Frequency-domain stationary Gaussian synthesis from the train spectrum.

    One-sided cross-spectrum estimate ``S(omega) = X X^H / T`` with
    ``X = rfft(centered)``; the trajectory is rebuilt from coefficients drawn
    as ``CN(0, T S(omega))`` and PSD-projected per frequency (vectorised over
    frequencies with stacked linear algebra).
    """
    channels, frames = train_raw.shape
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, axis=1)
    cross = np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / frames
    total = int(length * seed_scale)
    source_frequencies = np.fft.rfftfreq(frames) * frames
    target_frequencies = np.fft.rfftfreq(total) * total
    interpolated = np.empty((target_frequencies.size, channels, channels),
                            dtype=complex)
    for i in range(channels):
        for j in range(channels):
            interpolated[:, i, j] = np.interp(
                target_frequencies, source_frequencies, cross[:, i, j].real) \
                + 1j * np.interp(target_frequencies, source_frequencies,
                                 cross[:, i, j].imag)
    interpolated = (interpolated + np.conj(np.swapaxes(interpolated, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(interpolated)          # stacked
    projected = (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
                 ) @ np.conj(np.swapaxes(vectors, 1, 2))
    roots = np.linalg.cholesky(projected + 1e-12 * np.eye(channels)[None])
    noise = (rng.standard_normal((target_frequencies.size, channels))
             + 1j * rng.standard_normal((target_frequencies.size, channels))
             ) / np.sqrt(2)
    values = np.einsum("fij,fj->fi", roots, noise)
    values[0] = values[0].real                     # DC must be real
    if total % 2 == 0:
        values[-1] = values[-1].real               # Nyquist must be real
    trajectory = np.fft.irfft(values, n=total, axis=0).T * np.sqrt(total)
    return trajectory[:, :length]


def conditional_means(train_raw: np.ndarray, trials, bins: int) -> np.ndarray:
    """Train-only per-(sign, phase bin) channel means, shared across cycles."""
    sign, phase = stratum_labels(np.arange(train_raw.shape[1]), trials, bins)[1:]
    means = np.zeros((2, bins, train_raw.shape[0]))
    for index, value in enumerate((1, -1)):
        for b in range(bins):
            mask = (sign == value) & (phase == b)
            if mask.any():
                means[index, b] = train_raw[:, mask].mean(axis=1)
    return means


def main() -> None:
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
    parser.add_argument("--references", nargs="+", default=["h3a", "h3b"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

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

    train_raw = raw[:, :2843]
    means = conditional_means(train_raw, trials, args.bins)
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(length - typical) <= 2 for length in lengths])

    # train-only reference statistics for the matching table
    def lag_covariance(data: np.ndarray, lag: int) -> np.ndarray:
        centered = data - data.mean(axis=1, keepdims=True)
        left = centered[:, lag:]
        right = centered[:, :centered.shape[1] - lag]
        return left @ right.T / left.shape[1]

    reference_lag0 = lag_covariance(train_raw, 0)
    reference_acf = {lag: float(np.mean(
        np.diag(lag_covariance(train_raw, lag))
        / np.clip(np.diag(reference_lag0), 1e-12, None)))
        for lag in range(1, 31)}
    reference_cross = {lag: lag_covariance(train_raw, lag) for lag in range(1, 31)}

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    def segment_slices() -> dict:
        cursor = 0
        out = {}
        for label, calcium in (("train", split.train_calcium),
                               ("calibration", split.calibration_calcium),
                               ("test", split.test_calcium)):
            out[label] = (cursor, cursor + calcium.shape[1])
            cursor += calcium.shape[1]
        return out

    segments = segment_slices()

    def cycles_of(label: str) -> list:
        start, stop = segments[label]
        pairs = []
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= start and nxt_hi <= stop:
                pairs.append((i, lo, nxt_hi))
        return pairs

    def same_end_decomposition(data_raw: np.ndarray, label: str,
                               cycle_ids: np.ndarray) -> dict:
        """Bessel-normalised within/between split on the strict same-end set."""
        start, _ = segments[label]
        calcium = (data_raw[:, segments[label][0]:segments[label][1]])
        z = project(calcium)
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        pairs = cycles_of(label)
        on_cycles = np.zeros(u.size, dtype=bool)
        for _, lo, hi in pairs:
            on_cycles |= (u >= lo) & (u < hi)
        keep = within & on_cycles
        end_frames = np.zeros(data_raw.shape[1], dtype=bool)
        end_frames[u[keep]] = True
        result = {}
        for kind, data, sign_, phase_, mask, ids in (
                ("raw", data_raw.T, *stratum_labels(
                    np.arange(data_raw.shape[1]), trials, args.bins)[1:],
                 end_frames, cycle_ids),
                ("occurrence", z, sign, phase, keep, cycle_ids[u])):
            within_bs = between_bs = 0.0
            strata = 0
            residual = 0.0
            for value in (1, -1):
                for b in range(args.bins):
                    stratum = mask & (sign_ == value) & (phase_ == b)
                    count = int(stratum.sum())
                    if count < args.min_count:
                        continue
                    block = data[stratum]
                    block_ids = ids[stratum]
                    mu = block.mean(axis=0)
                    w = 0.0
                    bt = 0.0
                    for cycle_index, _, _ in pairs:
                        member = block_ids == cycle_index
                        n_c = int(member.sum())
                        if n_c < 2:
                            continue
                        cycle_block = block[member]
                        mu_c = cycle_block.mean(axis=0)
                        weight = n_c / count
                        w += weight * float(np.sum(
                            (cycle_block - mu_c) ** 2)) / n_c
                        bt += weight * float(np.sum((mu_c - mu) ** 2))
                    bessel = count / (count - 1)
                    within_bs += w * bessel
                    between_bs += bt * bessel
                    strata += 1
                    residual = max(residual, abs(
                        w * bessel + bt * bessel
                        - float(np.sum((block - mu) ** 2)) / (count - 1)))
            result[kind] = {
                "within_bessel": within_bs / max(strata, 1),
                "between_bessel": between_bs / max(strata, 1),
                "total_bessel": (within_bs + between_bs) / max(strata, 1),
                "strata": strata,
                "recombination_residual": residual,
                "support": int(mask.sum()),
            }
        result["ratios"] = {}
        return result

    # real-data reference (frozen)
    real = {}
    for label in ("train", "test"):
        cycle_ids = np.full(raw.shape[1], -1, dtype=int)
        for cycle_index, lo, hi in cycles_of(label):
            cycle_ids[lo:hi] = cycle_index
        real[label] = same_end_decomposition(raw, label, cycle_ids)
    real_d = (np.log(real["train"]["occurrence"]["between_bessel"]
                     / real["test"]["occurrence"]["between_bessel"])
              - np.log(real["train"]["raw"]["between_bessel"]
                       / real["test"]["raw"]["between_bessel"])
              - (np.log(real["train"]["occurrence"]["within_bessel"]
                        / real["test"]["occurrence"]["within_bessel"])
                 - np.log(real["train"]["raw"]["within_bessel"]
                          / real["test"]["raw"]["within_bessel"])))

    report: dict = {
        "schema": "h3_stationary_reference_pilot_v1",
        "provenance": {
            "sample_id": args.sample_id, "bins": args.bins,
            "replicates": args.replicates, "master_seed": args.master_seed,
            "projector_condition": float(condition),
            "projector_sha256": hashlib.sha256(
                np.ascontiguousarray(projector).tobytes()).hexdigest(),
            "generator": "frequency-domain stationary Gaussian synthesis from "
                         "the training-segment cross-spectrum (PSD-projected "
                         "per frequency)",
            "h3a": "X_t = mu + eps_t",
            "h3b": "X_t = m(sign, phase bin) + eps_t, m fitted on the "
                   "training segment only and shared across cycles",
            "statistic": "D = log(r_occ,between / r_raw,between) - "
                         "log(r_occ,within / r_raw,within)",
            "real_reference": {"D": float(real_d),
                               "ci95": [-0.015726, 1.124402]},
            "gates": GATES,
        },
        "matching": {}, "null_distribution": {}, "assertions": {},
    }

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    for reference in args.references:
        match_rows, ds, residuals = [], [], []
        for replicate, seed_sequence in enumerate(seeds):
            rng = np.random.default_rng(seed_sequence)
            residual_process = synthesize(train_raw, raw.shape[1], rng)
            if reference == "h3a":
                simulated = train_raw.mean(axis=1, keepdims=True) \
                    + residual_process
            else:
                sign, phase = stratum_labels(
                    np.arange(raw.shape[1]), trials, args.bins)[1:]
                offset = np.zeros_like(residual_process)
                for value_index, value in enumerate((1, -1)):
                    for b in range(args.bins):
                        mask = (sign == value) & (phase == b)
                        if mask.any():
                            offset[:, mask] = means[value_index, b][:, None]
                simulated = offset + residual_process
            simulated = simulated + 0.0
            lag0 = lag_covariance(simulated[:, :2843], 0)
            acf = {lag: float(np.mean(
                np.diag(lag_covariance(simulated[:, :2843], lag))
                / np.clip(np.diag(lag0), 1e-12, None)))
                for lag in range(1, 31)}
            cross_error = float(np.mean([
                np.linalg.norm(lag_covariance(simulated[:, :2843], lag)
                               - reference_cross[lag], "fro")
                / max(np.linalg.norm(reference_cross[lag], "fro"), 1e-300)
                for lag in range(1, 31)]))
            windows = np.stack([simulated[:, t - args.width + 1:t + 1]
                                .reshape(-1) for t in range(
                                    args.width - 1, 2843)])
            centered = windows - windows.mean(axis=0)
            projected = centered @ projector
            projected_trace = float(np.trace(
                projected.T @ projected / windows.shape[0]))
            entry = {
                "replicate": replicate,
                "raw_lag0_relative_frobenius": float(
                    np.linalg.norm(lag0 - reference_lag0, "fro")
                    / np.linalg.norm(reference_lag0, "fro")),
                "acf_lag1_to_30_mean_relative": float(np.mean([
                    abs(acf[lag] - reference_acf[lag])
                    / max(abs(reference_acf[lag]), 1e-12)
                    for lag in range(1, 31)])),
                "cross_lag1_to_30_mean_relative": cross_error,
                "projected_trace": projected_trace,
                "projected_trace_relative": float(abs(
                    projected_trace - 0.221456) / 0.221456),
            }
            # same-end decomposition on the simulated recording
            decomposition = {}
            for label in ("train", "test"):
                cycle_ids = np.full(raw.shape[1], -1, dtype=int)
                for cycle_index, lo, hi in cycles_of(label):
                    cycle_ids[lo:hi] = cycle_index
                decomposition[label] = same_end_decomposition(
                    simulated, label, cycle_ids)
            d_value = (
                np.log(decomposition["train"]["occurrence"]["between_bessel"]
                       / decomposition["test"]["occurrence"]["between_bessel"])
                - np.log(decomposition["train"]["raw"]["between_bessel"]
                         / decomposition["test"]["raw"]["between_bessel"])
                - (np.log(decomposition["train"]["occurrence"]["within_bessel"]
                          / decomposition["test"]["occurrence"]["within_bessel"])
                   - np.log(decomposition["train"]["raw"]["within_bessel"]
                            / decomposition["test"]["raw"]["within_bessel"])))
            entry["D"] = float(d_value)
            entry["supports"] = {
                label: {"raw": decomposition[label]["raw"]["support"],
                        "occurrence": decomposition[label]["occurrence"]["support"]}
                for label in ("train", "test")}
            residuals.append(max(
                decomposition[label][kind]["recombination_residual"]
                for label in ("train", "test")
                for kind in ("raw", "occurrence")))
            entry["same_end_identity_residual"] = residuals[-1]
            match_rows.append(entry)
            ds.append(float(d_value))
        gates = {
            "raw_lag0_relative_frobenius": float(np.mean(
                [row["raw_lag0_relative_frobenius"] for row in match_rows])),
            "acf_lag1_to_30_mean_relative": float(np.mean(
                [row["acf_lag1_to_30_mean_relative"] for row in match_rows])),
            "cross_lag1_to_30_mean_relative": float(np.mean(
                [row["cross_lag1_to_30_mean_relative"] for row in match_rows])),
            "projected_trace_relative": float(np.mean(
                [row["projected_trace_relative"] for row in match_rows])),
            "same_end_identity_residual": float(np.max(residuals)),
        }
        verdict = {key: ("PASS" if gates[key] <= GATES[key] else "FAIL")
                   for key in gates}
        report["matching"][reference] = {"gates_observed": gates,
                                         "verdict": verdict,
                                         "per_replicate": match_rows}
        report["null_distribution"][reference] = {
            "D_mean": float(np.mean(ds)),
            "D_percentiles": {str(p): float(np.percentile(ds, p))
                              for p in (2.5, 50, 97.5)},
            "D_values": ds,
            "real_D": float(real_d),
            "descriptive_fraction_above_real": float(
                (1 + int(np.sum(np.array(ds) >= real_d))) / (len(ds) + 1)),
            "note": "the null distribution and the real-data cycle bootstrap "
                    "interval are different objects and are stored separately",
        }
        report["assertions"][reference] = {
            "all_replicates_pass_identity": bool(
                gates["same_end_identity_residual"] <= GATES[
                    "same_end_identity_residual"]),
            "support_counts_match_real": bool(all(
                row["supports"] == report["matching"][reference]
                ["per_replicate"][0]["supports"] for row in match_rows)),
            "status": "PASS" if all(v == "PASS" for v in verdict.values())
            else "H3_NULL_MISMATCH",
        }

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "h3_stationary_reference_pilot.json").write_text(
        json.dumps(report, indent=2, default=str))
    print(f"real D = {real_d:.6f}")
    for reference in args.references:
        gates = report["matching"][reference]["gates_observed"]
        verdict = report["matching"][reference]["verdict"]
        print(f"\n=== {reference} matching (gates) ===")
        for key, value in gates.items():
            print(f"  {key:34s} {value:.6e}  gate {GATES[key]:.1e}  "
                  f"{verdict[key]}")
        null = report["null_distribution"][reference]
        print(f"  D null: mean {null['D_mean']:+.4f} | 2.5/50/97.5% "
              f"{null['D_percentiles']['2.5']:+.4f}/"
              f"{null['D_percentiles']['50.0']:+.4f}/"
              f"{null['D_percentiles']['97.5']:+.4f} | real {null['real_D']:+.4f}"
              f" | frac above real {null['descriptive_fraction_above_real']:.4f}")
        print(f"  assertions: {report['assertions'][reference]}")
    print(f"\nwrote {args.outdir}/h3_stationary_reference_pilot.json")


if __name__ == "__main__":
    main()

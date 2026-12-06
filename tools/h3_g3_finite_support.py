#!/usr/bin/env python3
"""H3-G3: finite-support covariance contract + generator traceability audit.

Part 1 -- the closed-form expectation of the Bessel-normalised finite-support
occurrence covariance.  For a support ``U`` with ``n`` time indices and a
stationary ``Z`` with autocovariance ``Gamma_Z``:

    E tr S_U = [ n tr Gamma_Z(0) - (1/n) sum_{s,t in U} tr Gamma_Z(t-s) ] / (n-1)

The sum uses the ACTUAL time indices, so discontinuous supports are handled
exactly.  The projected trace sequence is obtained from the projected spectrum
``S_Z(w) = H(w) S_X(w) H(w)^*`` with ``H(w) = sum_a P_a exp(-i w a)``, which is
exact and fast.

The analytic expectation is compared with (i) the simulation mean from the 50
trajectories and (ii) the real training statistic on the strict same-end
support.  For H3b the deterministic phase-template contribution is added and
the residual spectrum is estimated from the training residual ``X_t - m(b_t)``.

Part 2 -- traceability: per replicate the generator script hash, the RNG seed,
the SHA-256 of the generated raw array and an explicit regeneration flag are
recorded.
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


def trace_autocovariance(spectrum: np.ndarray, length: int,
                         projector: np.ndarray, width: int,
                         channels: int,
                         project: bool = True) -> np.ndarray:
    """tr Gamma(k) for k = 0..length-1, projected or raw."""
    if not project:
        trace_spectrum = np.trace(spectrum, axis1=1, axis2=2)
        weights = np.full(trace_spectrum.shape[0], 2.0)
        weights[0] = 1.0
        if length % 2 == 0:
            weights[-1] = 1.0
        full = np.zeros(length, dtype=complex)
        full[:trace_spectrum.shape[0]] = trace_spectrum * weights / 2.0
        for k in range(1, trace_spectrum.shape[0] - (0 if length % 2 else 1)):
            full[length - k] = np.conj(trace_spectrum[k]) * weights[k] / 2.0
        return np.fft.ifft(full).real
    frequencies = 2 * np.pi * np.arange(spectrum.shape[0]) / length
    blocks = [projector[a * channels:(a + 1) * channels, :].T
              for a in range(width)]
    transfer = np.zeros((spectrum.shape[0], projector.shape[1], channels),
                        dtype=complex)
    for a, block in enumerate(blocks):
        transfer += block[None, :, :] * np.exp(-1j * frequencies * a)[:, None,
                                                                      None]
    projected = np.einsum("fij,fjk,flk->fil", transfer, spectrum,
                          np.conj(transfer))
    trace_spectrum = np.trace(projected, axis1=1, axis2=2)
    weights = np.full(trace_spectrum.shape[0], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    full = np.zeros(length, dtype=complex)
    full[:trace_spectrum.shape[0]] = trace_spectrum * weights / 2.0
    for k in range(1, trace_spectrum.shape[0] - (0 if length % 2 else 1)):
        full[length - k] = np.conj(trace_spectrum[k]) * weights[k] / 2.0
    return np.fft.ifft(full).real


def expected_support_trace(trace_sequence: np.ndarray,
                           indices: np.ndarray) -> dict:
    """Closed-form E tr S_U for the Bessel-normalised support covariance."""
    n = indices.size
    lag_counts = np.bincount(
        np.abs(indices[:, None] - indices[None, :]).ravel(),
        minlength=trace_sequence.size)
    lag_counts = lag_counts[:trace_sequence.size]
    double_sum = float(np.sum(lag_counts * trace_sequence))
    gamma0 = float(trace_sequence[0])
    expectation = (n * gamma0 - double_sum / n) / (n - 1)
    return {"n": int(n), "gamma0": gamma0, "double_sum": double_sum,
            "expectation": float(expectation),
            "mean_only_term": float(double_sum / n)}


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
    length = raw.shape[1]
    train_raw = raw[:, :2843]
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    # supports: the strict same-end occurrence end frames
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

    supports = {}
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
        for _, lo, hi in cycles_of(label):
            on_cycles |= (u >= lo) & (u < hi)
        keep = within & on_cycles
        supports[label] = {"u": u[keep], "z": z[keep],
                           "raw_indices": u[keep]}

    # real training statistic on the strict same-end support
    def stratified_trace(values: np.ndarray, indices: np.ndarray,
                         data: np.ndarray) -> float:
        """Equal-weight mean of the Bessel-normalised stratum traces."""
        sign, phase = stratum_labels(indices, trials, args.bins)[1:]
        totals = []
        for value in (1, -1):
            for b in range(args.bins):
                mask = (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = data[mask]
                centered_block = block - block.mean(axis=0, keepdims=True)
                totals.append(float(np.sum(centered_block ** 2))
                              / (count - 1))
        return float(np.mean(totals))

    real_occurrence_trace = stratified_trace(
        supports["train"]["z"], supports["train"]["u"], supports["train"]["z"])
    raw_end = supports["train"]["raw_indices"]
    real_raw_trace = stratified_trace(
        None, raw_end, raw[:, raw_end].T)
    STAGE["supports"] = time.time() - started - STAGE["projector"] \
        - STAGE["imports"]

    # ---------------- H3-G3 part 1 ----------------------------------------
    stage = time.time()
    spectrum_raw = psd_project(cross_spectrum(centered, length))
    # H3b: residual spectrum from the training residual X - m(b)
    means = np.zeros((2, args.bins, channels))
    sign_train, phase_train = stratum_labels(
        np.arange(train_raw.shape[1]), trials, args.bins)[1:]
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                means[index, b] = train_raw[:, mask].mean(axis=1)
    offset_train = np.zeros_like(train_raw)
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                offset_train[:, mask] = means[index, b][:, None]
    residual_train = train_raw - offset_train
    residual_centered = residual_train - residual_train.mean(axis=1,
                                                             keepdims=True)
    spectrum_residual = psd_project(cross_spectrum(residual_centered, length))

    trace_raw_spectrum = trace_autocovariance(
        spectrum_raw, length, projector, args.width, channels)
    trace_residual_spectrum = trace_autocovariance(
        spectrum_residual, length, projector, args.width, channels)
    # raw (unprojected) trace sequences for the 50-dimensional representation
    trace_raw_50 = trace_autocovariance(
        spectrum_raw, length, projector, args.width, channels, project=False)
    trace_residual_50 = trace_autocovariance(
        spectrum_residual, length, projector, args.width, channels,
        project=False)

    g3: dict = {"supports": {
        "train_end_frames": int(supports["train"]["u"].size),
        "test_end_frames": int(supports["test"]["u"].size),
        "real_occurrence_trace": real_occurrence_trace,
        "real_raw_trace": real_raw_trace,
        "note": "the strict same-end supports use exactly the occurrence end "
                "frames and the Bessel (n-1) denominator, matching E4/H2"},
    }
    for name, trace_sequence in (("h3a_raw_spectrum", trace_raw_spectrum),
                                 ("h3b_residual_spectrum",
                                  trace_residual_spectrum)):
        entry = {}
        for label in ("train", "test"):
            indices = supports[label]["u"].astype(np.int64)
            expectation = expected_support_trace(trace_sequence, indices)
            entry[label] = expectation
        g3[name] = entry

    # H3b deterministic offset contribution to the centered statistic
    offsets_full = np.zeros((channels, length))
    sign_all, phase_all = stratum_labels(
        np.arange(length), trials, args.bins)[1:]
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_all == value) & (phase_all == b)
            if mask.any():
                offsets_full[:, mask] = means[index, b][:, None]
    offset_indices = supports["train"]["raw_indices"]
    offset_block = offsets_full[:, offset_indices]
    offset_centered = offset_block - offset_block.mean(axis=1, keepdims=True)
    offset_term = float(np.trace(
        offset_centered @ offset_centered.T) / max(offset_indices.size - 1, 1))
    g3["h3b_offset_contribution_train"] = {
        "deterministic_offset_term": offset_term,
        "analytic_expectation_with_offset": float(
            g3["h3b_residual_spectrum"]["train"]["expectation"] + offset_term),
        "note": "the residual spectrum is estimated from X_t - m(b_t); the "
                "phase-template contribution is added once, never twice",
    }
    STAGE["h3_g3"] = time.time() - stage

    # ---------------- H3-G3 part 2: simulation mean + traceability ---------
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

    generator_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    traceability, simulated_traces = [], []
    for replicate, seed_sequence in enumerate(seeds):
        rng = np.random.default_rng(seed_sequence)
        residual_process = synthesize(spectrum_raw, rng)
        simulated = train_raw.mean(axis=1, keepdims=True) + residual_process
        traceability.append({
            "replicate": replicate,
            "seed_entropy": int(seed_sequence.entropy),
            "seed_spawn_key": [int(v) for v in seed_sequence.spawn_key],
            "generator_script_sha256": generator_hash,
            "raw_series_sha256": hashlib.sha256(np.ascontiguousarray(
                simulated).tobytes()).hexdigest(),
            "regenerated_from_scratch": True,
            "spectrum_source": "empirical periodogram of the training segment",
        })
        simulated_traces.append(float(np.trace(np.cov(
            simulated[:, supports["train"]["raw_indices"]], bias=False))))
    g3["traceability"] = {
        "records": traceability,
        "generator_script_sha256": generator_hash,
        "note": "every trajectory is regenerated from scratch in this run; the "
                "raw series hashes differ from any earlier run because the "
                "synthesis amplitude was corrected, while D is invariant to a "
                "global amplitude because it is a ratio of ratios",
    }
    for name, trace_sequence in (("h3a_raw_spectrum_50d", trace_raw_50),
                                 ("h3b_residual_spectrum_50d",
                                  trace_residual_50)):
        entry = {}
        for label in ("train", "test"):
            indices = supports[label]["u"].astype(np.int64)
            entry[label] = expected_support_trace(trace_sequence, indices)
        g3[name] = entry
    g3["simulation_mean_raw_trace"] = {
        "mean": float(np.mean(simulated_traces)),
        "mc_std": float(np.std(simulated_traces, ddof=1)),
        "analytic_expectation": g3["h3a_raw_spectrum_50d"]["train"][
            "expectation"],
        "difference_from_analytic": float(np.mean(simulated_traces)
                                          - g3["h3a_raw_spectrum_50d"]["train"]
                                          ["expectation"]),
        "real_statistic": real_raw_trace,
    }
    STAGE["h3_g3_sim"] = time.time() - stage
    g3["contract_summary"] = {
        "analytic_gamma0_trace": float(trace_raw_spectrum[0]),
        "empirical_global_mean_toeplitz_reference": 2.35948,
        "finite_window_reference": 0.221456,
        "strict_same_end_occurrence_reference": 0.209492,
        "reading": "the analytic Gamma_Z(0) trace is a global-mean quantity; "
                   "the finite-support expectation above is the correct "
                   "comparator for the same-end statistic",
    }
    report = {"schema": "h3_g3_finite_support_contract_v1", "h3_g3": g3,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g3_finite_support_contract.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print(f"\nreal strict same-end: occurrence trace {real_occurrence_trace:.6f} "
          f"| raw trace {real_raw_trace:.6f}")
    print(f"support sizes: train {g3['supports']['train_end_frames']} | test "
          f"{g3['supports']['test_end_frames']}")
    for name in ("h3a_raw_spectrum", "h3b_residual_spectrum",
                 "h3a_raw_spectrum_50d", "h3b_residual_spectrum_50d"):
        for label in ("train", "test"):
            entry = g3[name][label]
            print(f"  {name:22s} {label:5s} n={entry['n']:5d} "
                  f"gamma0 {entry['gamma0']:.4f} | E tr S_U "
                  f"{entry['expectation']:.6f} (mean-only term "
                  f"{entry['mean_only_term']:.4f})")
    print(f"  H3b offset term {offset_term:.6f} -> expectation with offset "
          f"{g3['h3b_offset_contribution_train']['analytic_expectation_with_offset']:.6f}")
    print(f"\nsimulation mean raw trace {g3['simulation_mean_raw_trace']['mean']:.6f} "
          f"+/- {g3['simulation_mean_raw_trace']['mc_std']:.6f} vs analytic "
          f"{g3['simulation_mean_raw_trace']['analytic_expectation']:.6f} "
          f"(diff {g3['simulation_mean_raw_trace']['difference_from_analytic']:+.6f})")
    print(f"  real statistic {g3['simulation_mean_raw_trace']['real_statistic']:.6f}")
    print(f"\ntraceability: {len(traceability)} records, generator "
          f"{generator_hash[:16]}, first raw hash "
          f"{traceability[0]['raw_series_sha256'][:16]}")
    print(f"\nwrote {args.outdir}/h3_g3_finite_support_contract.json")


if __name__ == "__main__":
    main()

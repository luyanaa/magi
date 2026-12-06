#!/usr/bin/env python3
"""H3-G2 + H3-S + H3-P2 + H3-P3 in one process.

H3-G2  analytic identities for the spectral generator:
       (1) the unsmoothed periodogram satisfies the Parseval identity
           ``mean_k S_k = (1/T) sum_t x_t x_t^T`` for the zero-padded DFT;
       (2) the covariance deviation introduced by PSD projection, by
           multitaper smoothing and by detrending is recorded term by term;
       (3) random Fourier coefficients reproduce the input spectrum's
           ensemble covariance, with DC and Nyquist handled explicitly;
       (4) the per-lag reconstruction errors and the analytic projected-trace
           error close against the frozen projector.

H3-S   train-only matrix-valued multitaper cross-spectrum (DPSS tapers, the
       taper count frozen here) with PSD projection; the same lag-0, lag 1..30
       and projected-trace diagnostics as above.

H3-P2  the frozen 50-replicate H3a/H3b pilot with the gate structure
       reorganised: the 1e-3 covariance gate applies to the generator's
       ANALYTIC covariance, while the finite-sample statistics are judged
       against Monte Carlo prediction bands derived from the same generator.

H3-P3  a pre-frozen detrending sensitivity (per-channel 300-frame moving
       average removed from the training segment before the spectrum is
       estimated); reported separately, never merged into the main null.

No formal B=500 run is launched.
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

ANALYTIC_TOLERANCE = 1e-9
STAGE: dict = {}


def dpss_tapers(length: int, count: int) -> np.ndarray:
    """Sine-taper approximation of the DPSS basis (deterministic, frozen)."""
    tapers = np.empty((count, length))
    time = np.arange(length)
    for k in range(count):
        tapers[k] = np.sin(np.pi * (k + 1) * (time + 0.5) / length)
        tapers[k] /= np.linalg.norm(tapers[k])
    return tapers


def cross_spectrum(centered: np.ndarray, length: int,
                   tapers: np.ndarray | None = None) -> np.ndarray:
    """One-sided cross-spectrum estimate on the ``length``-point grid."""
    channels, frames = centered.shape
    if tapers is None:
        padded = np.zeros((channels, length))
        padded[:, :frames] = centered
        spectrum = np.fft.rfft(padded, axis=1)
        return np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / frames
    total = np.zeros((length // 2 + 1, channels, channels), dtype=complex)
    for taper in tapers:
        tapered = centered * taper[None, :]
        padded = np.zeros((channels, length))
        padded[:, :frames] = tapered
        spectrum = np.fft.rfft(padded, axis=1)
        energy = float(np.mean(taper ** 2))
        total += np.einsum("cf,df->fcd", spectrum, spectrum.conj()) \
            / (energy * frames)
    return total / tapers.shape[0]


def psd_project(cross: np.ndarray) -> np.ndarray:
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    return (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
            ) @ np.conj(np.swapaxes(vectors, 1, 2))


def reconstruct_covariance(cross: np.ndarray, length: int,
                           lags: int = 31) -> np.ndarray:
    """Inverse DFT of the two-sided spectrum, normalised to covariance units."""
    channels = cross.shape[1]
    full = np.empty((length, channels, channels), dtype=complex)
    full[:cross.shape[0]] = cross
    for k in range(1, cross.shape[0] - (0 if length % 2 else 1)):
        full[length - k] = np.conj(cross[k])
    covariance = np.fft.ifft(full, axis=0).real * length / length
    return covariance[:lags]


def synthesize(cross: np.ndarray, length: int,
               rng: np.random.Generator) -> np.ndarray:
    """Draw a trajectory whose ensemble covariance follows the spectrum."""
    channels = cross.shape[1]
    roots = np.linalg.cholesky(cross + 1e-12 * np.eye(channels)[None])
    noise = (rng.standard_normal((roots.shape[0], channels))
             + 1j * rng.standard_normal((roots.shape[0], channels))) / np.sqrt(2)
    values = np.einsum("fij,fj->fi", roots, noise)
    values[0] = values[0].real
    if length % 2 == 0:
        values[-1] = values[-1].real
    return np.fft.irfft(values, n=length, axis=0).T * np.sqrt(length)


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
    parser.add_argument("--tapers", type=int, default=7)
    parser.add_argument("--detrend-window", type=int, default=300,
                        help="pre-frozen moving-average window for H3-P3")
    parser.add_argument("--replicates", type=int, default=50)
    parser.add_argument("--master-seed", type=int, default=20261012)
    parser.add_argument("--ensemble", type=int, default=200)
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
    empirical_lag0 = centered @ centered.T / centered.shape[1]

    def lag_cov(data: np.ndarray, lag: int) -> np.ndarray:
        c = data - data.mean(axis=1, keepdims=True)
        return c[:, lag:] @ c[:, :c.shape[1] - lag].T / (c.shape[1] - lag)

    def projected_trace(covariance: np.ndarray) -> float:
        """Analytic tr(sum_{a,b} P_a Gamma(a-b) P_b^T) from a lag stack."""
        total = 0.0
        for a in range(args.width):
            for b in range(args.width):
                lag = a - b
                matrix = covariance[abs(lag)]
                if lag < 0:
                    matrix = matrix.T
                block_a = projector[a * channels:(a + 1) * channels, :].T
                block_b = projector[b * channels:(b + 1) * channels, :].T
                total += float(np.trace(block_a @ matrix @ block_b.T))
        return total

    report: dict = {"schema": "h3_g2_s_p2_p3_v1"}

    # ---------------- H3-G2 ------------------------------------------------
    stage = time.time()
    raw_spectrum = cross_spectrum(centered, length)
    # (1) Parseval identity on the zero-padded DFT
    parseval_lhs = reconstruct_covariance(raw_spectrum, length)[0]
    g2: dict = {
        "parseval_identity": {
            "max_abs_difference": float(np.abs(
                parseval_lhs - empirical_lag0).max()),
            "relative_frobenius": float(np.linalg.norm(
                parseval_lhs - empirical_lag0, "fro")
                / np.linalg.norm(empirical_lag0, "fro")),
            "status": "PASS" if float(np.linalg.norm(
                parseval_lhs - empirical_lag0, "fro")
                / np.linalg.norm(empirical_lag0, "fro")) <= 1e-12 else "FAIL",
        },
    }
    # (2) deviation introduced by each processing step
    projected_spectrum = psd_project(raw_spectrum)
    tapers = dpss_tapers(centered.shape[1], args.tapers)
    tapered_spectrum = cross_spectrum(centered, length, tapers)
    projected_tapered = psd_project(tapered_spectrum)
    steps = {}
    for name, spectrum in (("unsmoothed_periodogram", raw_spectrum),
                           ("psd_projected", projected_spectrum),
                           ("multitaper", tapered_spectrum),
                           ("multitaper_psd_projected", projected_tapered)):
        covariance = reconstruct_covariance(spectrum, length)
        steps[name] = {
            "lag0_relative_frobenius": float(np.linalg.norm(
                covariance[0] - empirical_lag0, "fro")
                / np.linalg.norm(empirical_lag0, "fro")),
            "lag1_to_30_mean_relative_frobenius": float(np.mean([
                np.linalg.norm(covariance[lag] - lag_cov(train_raw, lag), "fro")
                / max(np.linalg.norm(lag_cov(train_raw, lag), "fro"), 1e-300)
                for lag in range(1, 31)])),
            "projected_trace": projected_trace(covariance),
        }
    g2["processing_steps"] = steps
    # two distinct estimands: the analytic stationary covariance is
    # assembled with GLOBAL-mean lag covariances, while 0.221456 is the
    # finite-window (window-mean) statistic; they must not be conflated
    global_lag = {}
    global_centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    for lag in range(-(args.width - 1), args.width):
        if lag >= 0:
            left = global_centered[:, lag:]
            right = global_centered[:, :global_centered.shape[1] - lag]
        else:
            left = global_centered[:, :global_centered.shape[1] + lag]
            right = global_centered[:, -lag:]
        n = min(left.shape[1], right.shape[1])
        global_lag[lag] = left[:, :n] @ right[:, :n].T / n
    def assemble(table: dict) -> float:
        total = 0.0
        for a in range(args.width):
            for b in range(args.width):
                total += float(np.trace(
                    projector[a * channels:(a + 1) * channels, :].T
                    @ table[a - b]
                    @ projector[b * channels:(b + 1) * channels, :]))
        return total
    g2["global_mean_toeplitz_trace_empirical"] = assemble(global_lag)
    g2["finite_window_trace_empirical"] = 0.221456
    g2["projected_trace_reference"] = 0.221456
    # (3) ensemble covariance of the Fourier synthesis
    ensemble_rng = np.random.default_rng(args.master_seed + 7)
    ensemble = np.array([synthesize(projected_spectrum, length, ensemble_rng)
                         for _ in range(args.ensemble)])
    ensemble_lag0 = np.mean([sample @ sample.T / length for sample in ensemble],
                            axis=0)
    g2["ensemble_check"] = {
        "draws": args.ensemble,
        "lag0_relative_frobenius_vs_input_spectrum": float(np.linalg.norm(
            ensemble_lag0 - reconstruct_covariance(projected_spectrum,
                                                   length)[0], "fro")
            / np.linalg.norm(reconstruct_covariance(projected_spectrum,
                                                    length)[0], "fro")),
        "lag0_relative_frobenius_vs_empirical": float(np.linalg.norm(
            ensemble_lag0 - empirical_lag0, "fro")
            / np.linalg.norm(empirical_lag0, "fro")),
        "dc_real": bool(np.allclose(
            np.fft.rfft(ensemble[0], axis=1)[:, 0].imag, 0.0, atol=1e-8)),
        "nyquist_real": bool(np.allclose(
            np.fft.rfft(ensemble[0], axis=1)[:, -1].imag, 0.0, atol=1e-8)),
    }
    g2["status"] = "PASS" if (g2["parseval_identity"]["status"] == "PASS"
                              and steps["unsmoothed_periodogram"][
                                  "lag0_relative_frobenius"] <= 1e-9) else "FAIL"
    report["h3_g2"] = g2
    STAGE["h3_g2"] = time.time() - stage

    # ---------------- H3-S -------------------------------------------------
    stage = time.time()
    smooth_covariance = reconstruct_covariance(projected_tapered, length)
    report["h3_s"] = {
        "estimator": f"matrix-valued multitaper cross-spectrum with "
                     f"{args.tapers} sine tapers, PSD-projected",
        "lag0_relative_frobenius": float(np.linalg.norm(
            smooth_covariance[0] - empirical_lag0, "fro")
            / np.linalg.norm(empirical_lag0, "fro")),
        "lag1_to_30_mean_relative_frobenius": float(np.mean([
            np.linalg.norm(smooth_covariance[lag] - lag_cov(train_raw, lag),
                           "fro")
            / max(np.linalg.norm(lag_cov(train_raw, lag), "fro"), 1e-300)
            for lag in range(1, 31)])),
        "projected_trace": projected_trace(smooth_covariance),
        "projected_trace_relative": float(abs(
            projected_trace(smooth_covariance) - 0.221456) / 0.221456),
        "min_spectral_eigenvalue": float(np.linalg.eigvalsh(
            projected_tapered).min()),
    }
    STAGE["h3_s"] = time.time() - stage

    # ---------------- H3-P2 / H3-P3 ---------------------------------------
    stage = time.time()

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(v - typical) <= 2 for v in lengths])
    means = np.zeros((2, args.bins, channels))
    sign_train, phase_train = stratum_labels(
        np.arange(train_raw.shape[1]), trials, args.bins)[1:]
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                means[index, b] = train_raw[:, mask].mean(axis=1)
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

    def same_end(data_raw: np.ndarray, label: str,
                 cycle_ids: np.ndarray) -> dict:
        start, stop = segments[label]
        z = project(data_raw[:, start:stop])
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
        raw_sign, raw_phase = stratum_labels(
            np.arange(data_raw.shape[1]), trials, args.bins)[1:]
        out = {}
        for kind, data, sign_, phase_, mask, ids in (
                ("raw", data_raw.T, raw_sign, raw_phase, end_frames, cycle_ids),
                ("occurrence", z, sign, phase, keep, cycle_ids[u])):
            within_bs = between_bs = 0.0
            strata = 0
            residual_max = 0.0
            for value in (1, -1):
                for b in range(args.bins):
                    stratum = mask & (sign_ == value) & (phase_ == b)
                    count = int(stratum.sum())
                    if count < args.min_count:
                        continue
                    block = data[stratum]
                    block_ids = ids[stratum]
                    mu = block.mean(axis=0)
                    w = bt = 0.0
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
                    residual_max = max(residual_max, abs(
                        w * bessel + bt * bessel
                        - float(np.sum((block - mu) ** 2)) / (count - 1)))
            out[kind] = {"within_bessel": within_bs / max(strata, 1),
                         "between_bessel": between_bs / max(strata, 1),
                         "total_bessel": (within_bs + between_bs)
                         / max(strata, 1),
                         "support": int(mask.sum()),
                         "recombination_residual": residual_max}
        return out

    def statistic(decomposition: dict) -> float:
        return (np.log(decomposition["train"]["occurrence"]["between_bessel"]
                       / decomposition["test"]["occurrence"]["between_bessel"])
                - np.log(decomposition["train"]["raw"]["between_bessel"]
                         / decomposition["test"]["raw"]["between_bessel"])
                - (np.log(
                    decomposition["train"]["occurrence"]["within_bessel"]
                    / decomposition["test"]["occurrence"]["within_bessel"])
                   - np.log(decomposition["train"]["raw"]["within_bessel"]
                            / decomposition["test"]["raw"]["within_bessel"])))

    real = {}
    for label in ("train", "test"):
        cycle_ids = np.full(raw.shape[1], -1, dtype=int)
        for cycle_index, lo, hi in cycles_of(label):
            cycle_ids[lo:hi] = cycle_index
        real[label] = same_end(raw, label, cycle_ids)
    real_d = statistic(real)
    real_supports = {label: {"raw": real[label]["raw"]["support"],
                             "occurrence": real[label]["occurrence"]["support"]}
                     for label in ("train", "test")}

    # H3-P3: pre-frozen detrending sensitivity
    window = args.detrend_window
    kernel = np.ones(window) / window
    trend = np.stack([np.convolve(row, kernel, mode="same")
                      for row in train_raw])
    detrended = train_raw - trend
    detrended_spectrum = psd_project(cross_spectrum(
        detrended - detrended.mean(axis=1, keepdims=True), length))
    detrended_covariance = reconstruct_covariance(detrended_spectrum, length)
    report["h3_p3"] = {
        "detrending": f"per-channel moving average with a {window}-frame "
                      f"window removed from the training segment (frozen "
                      f"before any null statistic was computed)",
        "lag0_relative_frobenius_vs_detrended_empirical": float(
            np.linalg.norm(detrended_covariance[0] - (
                (detrended - detrended.mean(axis=1, keepdims=True))
                @ (detrended - detrended.mean(axis=1, keepdims=True)).T
                / detrended.shape[1]), "fro")
            / np.linalg.norm(
                (detrended - detrended.mean(axis=1, keepdims=True))
                @ (detrended - detrended.mean(axis=1, keepdims=True)).T
                / detrended.shape[1], "fro")),
        "projected_trace": projected_trace(detrended_covariance),
        "role": "sensitivity only: tests whether conclusions depend on the "
                "low-frequency modelling choice; never merged into the main "
                "null",
    }

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    p2 = {"real_D": float(real_d), "real_supports": real_supports,
          "gate_structure": {
              "analytic_covariance_gate": 1e-3,
              "note": "the 1e-3 gate applies to the generator's ANALYTIC "
                      "covariance; finite-sample statistics are judged "
                      "against Monte Carlo prediction bands from the same "
                      "generator"},
          "references": {}}
    for reference, spectrum in (("h3a", projected_spectrum),
                                ("h3b", projected_spectrum)):
        per_trajectory, ds = [], []
        for replicate, seed_sequence in enumerate(seeds):
            rng = np.random.default_rng(seed_sequence)
            residual_process = synthesize(spectrum, length, rng)
            if reference == "h3a":
                simulated = train_raw.mean(axis=1, keepdims=True) \
                    + residual_process
            else:
                sign, phase = stratum_labels(
                    np.arange(length), trials, args.bins)[1:]
                offset = np.zeros_like(residual_process)
                for value_index, value in enumerate((1, -1)):
                    for b in range(args.bins):
                        mask = (sign == value) & (phase == b)
                        if mask.any():
                            offset[:, mask] = means[value_index, b][:, None]
                simulated = offset + residual_process
            lag0 = lag_cov(simulated[:, :2843], 0)
            windows = np.stack([simulated[:, t - args.width + 1:t + 1]
                                .reshape(-1)
                                for t in range(args.width - 1, 2843)])
            windows = windows - windows.mean(axis=0)
            projected_data = windows @ projector
            trace = float(np.trace(
                projected_data.T @ projected_data / windows.shape[0]))
            decomposition = {}
            for label in ("train", "test"):
                cycle_ids = np.full(length, -1, dtype=int)
                for cycle_index, lo, hi in cycles_of(label):
                    cycle_ids[lo:hi] = cycle_index
                decomposition[label] = same_end(simulated, label, cycle_ids)
            per_trajectory.append({
                "replicate": replicate,
                "raw_lag0_relative_frobenius": float(np.linalg.norm(
                    lag0 - empirical_lag0, "fro")
                    / np.linalg.norm(empirical_lag0, "fro")),
                "projected_trace": trace,
                "D": float(statistic(decomposition)),
                "supports": {label: {
                    "raw": decomposition[label]["raw"]["support"],
                    "occurrence": decomposition[label]["occurrence"]["support"]}
                    for label in ("train", "test")},
                "identity_residual": max(
                    decomposition[label][kind]["recombination_residual"]
                    for label in ("train", "test")
                    for kind in ("raw", "occurrence")),
            })
            ds.append(per_trajectory[-1]["D"])
        values = np.array([row["raw_lag0_relative_frobenius"]
                           for row in per_trajectory])
        traces = np.array([row["projected_trace"] for row in per_trajectory])
        analytic_trace = projected_trace(reconstruct_covariance(
            spectrum, length))
        analytic_global_reference = g2["global_mean_toeplitz_trace_empirical"]
        p2["references"][reference] = {
            "analytic_lag0_relative_frobenius": float(np.linalg.norm(
                reconstruct_covariance(spectrum, length)[0] - empirical_lag0,
                "fro") / np.linalg.norm(empirical_lag0, "fro")),
            "analytic_projected_trace": analytic_trace,
            "analytic_projected_trace_relative_vs_global_mean_toeplitz": float(
                abs(analytic_trace - analytic_global_reference)
                / analytic_global_reference),
            "analytic_projected_trace_relative_vs_finite_window": float(abs(
                analytic_trace - 0.221456) / 0.221456),
            "finite_window_reference": 0.221456,
            "global_mean_toeplitz_reference": analytic_global_reference,
            "finite_sample_lag0_relative_frobenius": {
                "mean": float(values.mean()),
                "mc_std": float(values.std(ddof=1)),
                "mc_band_2p5_97p5": [float(np.percentile(values, 2.5)),
                                     float(np.percentile(values, 97.5))],
            },
            "finite_sample_projected_trace": {
                "mean": float(traces.mean()),
                "mc_std": float(traces.std(ddof=1)),
                "mc_band_2p5_97p5": [float(np.percentile(traces, 2.5)),
                                     float(np.percentile(traces, 97.5))],
            },
            "identity_residual_max": float(np.max(
                [row["identity_residual"] for row in per_trajectory])),
            "support_match_real": bool(all(
                row["supports"] == real_supports for row in per_trajectory)),
            "D": {
                "mean": float(np.mean(ds)),
                "percentiles": {str(p): float(np.percentile(ds, p))
                                for p in (2.5, 50.0, 97.5)},
                "empirical_tail_fraction_above_real": float(
                    (1 + int(np.sum(np.array(ds) >= real_d)))
                    / (len(ds) + 1)),
                "real_quantile_position": float(np.mean(
                    np.array(ds) <= real_d)),
                "label": "descriptive only: the H3 generator has not passed "
                         "the matching gates, so these tail positions are not "
                         "an empirical test",
            },
            "per_trajectory": per_trajectory,
        }
    report["h3_p2"] = p2
    STAGE["h3_p2_p3"] = time.time() - stage
    report["stage_seconds"] = STAGE
    report["total_seconds"] = time.time() - started
    report["generator_script_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()

    (args.outdir / "h3_g2_s_p2_p3.json").write_text(
        json.dumps(report, indent=2, default=str))
    print(f"stage seconds: {STAGE}")
    print("\n=== H3-G2 analytic identities ===")
    print(f"  Parseval: max abs {g2['parseval_identity']['max_abs_difference']:.3e} "
          f"rel {g2['parseval_identity']['relative_frobenius']:.3e} "
          f"-> {g2['parseval_identity']['status']}")
    for name, entry in steps.items():
        print(f"  {name:26s} lag0 rel-F {entry['lag0_relative_frobenius']:.3e} "
              f"| lag1-30 {entry['lag1_to_30_mean_relative_frobenius']:.3f} "
              f"| proj trace {entry['projected_trace']:.5f}")
    ens = g2["ensemble_check"]
    print(f"  ensemble({ens['draws']}): lag0 rel-F vs input spectrum "
          f"{ens['lag0_relative_frobenius_vs_input_spectrum']:.3e} | vs "
          f"empirical {ens['lag0_relative_frobenius_vs_empirical']:.3f} | "
          f"DC real {ens['dc_real']} | Nyquist real {ens['nyquist_real']}")
    print(f"  H3-G2 status {g2['status']}")
    print("\n=== H3-S multitaper ===")
    s = report["h3_s"]
    print(f"  lag0 rel-F {s['lag0_relative_frobenius']:.3e} | lag1-30 "
          f"{s['lag1_to_30_mean_relative_frobenius']:.3f} | proj trace "
          f"{s['projected_trace']:.5f} (rel {s['projected_trace_relative']:.3f})")
    print("\n=== H3-P2 finite-sample (50) ===")
    for reference, entry in p2["references"].items():
        print(f"  {reference}: analytic lag0 rel-F "
              f"{entry['analytic_lag0_relative_frobenius']:.3e} | analytic "
              f"proj trace {entry['analytic_projected_trace']:.5f} (vs "
              f"global-mean {entry['analytic_projected_trace_relative_vs_global_mean_toeplitz']:.3f}, "
              f"vs finite-window {entry['analytic_projected_trace_relative_vs_finite_window']:.3f})")
        print(f"     finite-sample lag0 {entry['finite_sample_lag0_relative_frobenius']['mean']:.3f} "
              f"+/- {entry['finite_sample_lag0_relative_frobenius']['mc_std']:.3f} "
              f"| trace {entry['finite_sample_projected_trace']['mean']:.4f} "
              f"+/- {entry['finite_sample_projected_trace']['mc_std']:.4f}")
        print(f"     identity {entry['identity_residual_max']:.1e} | support "
              f"match {entry['support_match_real']} | D mean "
              f"{entry['D']['mean']:+.4f} | tail fraction "
              f"{entry['D']['empirical_tail_fraction_above_real']:.3f} | "
              f"quantile position {entry['D']['real_quantile_position']:.3f}")
    print(f"\n  H3-P3 detrended: lag0 rel-F "
          f"{report['h3_p3']['lag0_relative_frobenius_vs_detrended_empirical']:.3e}"
          f" | proj trace {report['h3_p3']['projected_trace']:.5f}")
    print(f"\nwrote {args.outdir}/h3_g2_s_p2_p3.json")


if __name__ == "__main__":
    main()

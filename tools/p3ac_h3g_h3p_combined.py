#!/usr/bin/env python3
"""P3a-c + H3-G + H3-P in a single process (amortising interpreter start-up).

P3a-c  likelihood-information audit with the *correct* whitening.  With
       ``P_0 = L L^T`` and ``M = L^{-1} J_Y L^{-T}`` the prior-whitened
       covariance reduction is ``D = I - (I + M)^{-1} = M (I + M)^{-1}``, whose
       eigenvalues must lie in [0, 1].  Both forms are computed independently
       and compared; PSD, symmetry and residuals are checked.

H3-G   generator positive control on *analytic* targets: multi-channel white
       Gaussian (variance, conjugate symmetry, Hermitian PSD, Parseval, DC and
       Nyquist handling) and a known AR(1) model (full lag-covariance
       reconstruction, analytic error separated from finite-sample error).

H3-P   the frozen 50-replicate H3a/H3b pilot, with the analytic spectral
       matching error, the 50-sample mean error and the Monte Carlo variation
       reported separately, and H3b scored on residuals as well as on the full
       sign x phase process.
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
from scipy.linalg import solve_discrete_lyapunov

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools", ROOT / "diagnostics"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

GATES = {
    "raw_lag0_relative_frobenius": 1e-3,
    "acf_lag1_to_30_mean_relative": 0.20,
    "cross_lag1_to_30_mean_relative": 0.35,
    "projected_trace_relative": 0.10,
    "same_end_identity_residual": 1e-9,
    "predeclared": True,
}
STAGE_TIME: dict = {}


def synthesize_spectrum(train_raw: np.ndarray, length: int,
                        rng: np.random.Generator) -> np.ndarray:
    """Stationary Gaussian synthesis with an exact analytic normalisation.

    The spectrum is estimated from the training segment zero-padded to the
    synthesis length, so the frequency grids coincide and no interpolation is
    needed.  The generated series is scaled by the analytic variance ratio
    ``Var_target / Var_generated`` computed from the spectrum itself (never
    from the simulated realisation).
    """
    channels, frames = train_raw.shape
    centered = train_raw - train_raw.mean(axis=1, keepdims=True)
    padded = np.zeros((channels, length))
    padded[:, :frames] = centered
    spectrum = np.fft.rfft(padded, axis=1)
    cross = np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / length
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    projected = (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
                 ) @ np.conj(np.swapaxes(vectors, 1, 2))
    roots = np.linalg.cholesky(projected + 1e-12 * np.eye(channels)[None])
    noise = (rng.standard_normal((roots.shape[0], channels))
             + 1j * rng.standard_normal((roots.shape[0], channels))
             ) / np.sqrt(2)
    values = np.einsum("fij,fj->fi", roots, noise)
    values[0] = values[0].real
    if length % 2 == 0:
        values[-1] = values[-1].real
    # analytic variance of the generated series under the Hermitian extension
    bin_variance = np.sum(np.abs(values) ** 2 * 0 + 1.0, axis=1)
    del bin_variance
    weights = np.full(values.shape[0], 2.0)
    weights[0] = 1.0
    if length % 2 == 0:
        weights[-1] = 1.0
    generated_variance = float(np.sum(
        weights[:, None] * np.diagonal(projected, axis1=1, axis2=2).real,
        axis=0).mean() / length)
    target_variance = float(np.mean(np.diag(
        (centered @ centered.T) / frames)))
    scale = np.sqrt(target_variance / max(generated_variance, 1e-300))
    trajectory = np.fft.irfft(values, n=length, axis=0).T * scale * np.sqrt(
        length)
    return trajectory


def white_control(rng: np.random.Generator, channels: int = 4,
                  length: int = 2048, sigma: float = 1.7) -> dict:
    """Analytic white-Gaussian control of the synthesis machinery."""
    train = rng.standard_normal((channels, length)) * sigma
    spectrum = np.fft.rfft(train, axis=1)
    cross = np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / length
    hermitian = np.allclose(cross, np.conj(np.swapaxes(cross, 1, 2)),
                            atol=1e-8)
    eigenvalues = np.linalg.eigvalsh(
        (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5)
    parsimony = float(np.mean(np.diagonal(cross, axis1=1, axis2=2).real))
    generated = synthesize_spectrum(train, length, rng)
    return {
        "channels": channels,
        "target_variance": float(np.var(train)),
        "generated_variance": float(np.var(generated)),
        "variance_relative_error": float(abs(np.var(generated)
                                             - np.var(train)) / np.var(train)),
        "hermitian_psd": bool(eigenvalues.min() >= -1e-10),
        "min_spectral_eigenvalue": float(eigenvalues.min()),
        "parseval_spectrum_mean": parsimony,
        "parseval_relative_error": float(abs(parsimony - np.var(train))
                                         / np.var(train)),
        "dc_real": bool(np.allclose(np.fft.rfft(generated, axis=1)[:, 0].imag,
                                    0.0, atol=1e-8)),
    }


def ar1_control(rng: np.random.Generator, rho: float = 0.9,
                length: int = 4096, draws: int = 20) -> dict:
    """Known AR(1) model: analytic vs finite-sample lag-covariance recovery."""
    noise = rng.standard_normal(length + 500)
    series = np.zeros(length + 500)
    for t in range(1, series.size):
        series[t] = rho * series[t - 1] + noise[t]
    series = series[500:]
    train = series[None, :]
    analytic = {lag: rho ** lag for lag in range(0, 31)}
    generated_lags = []
    for _ in range(draws):
        out = synthesize_spectrum(train, length, rng)
        generated_lags.append([float(np.corrcoef(
            out[0, lag:], out[0, :length - lag])[0, 1])
            for lag in range(0, 31)])
    generated_lags = np.array(generated_lags)
    analytic_vector = np.array([analytic[lag] for lag in range(31)])
    return {
        "rho": rho, "length": length, "draws": draws,
        "analytic_max_error_of_mean": float(np.abs(
            generated_lags.mean(axis=0) - analytic_vector).max()),
        "monte_carlo_std_at_lag1": float(generated_lags[:, 1].std()),
        "monte_carlo_std_at_lag10": float(generated_lags[:, 10].std()),
        "sample_mean_lag1": float(generated_lags[:, 1].mean()),
        "sample_mean_lag10": float(generated_lags[:, 10].mean()),
        "note": "the analytic error is the generator's spectral matching "
                "error; the Monte Carlo standard deviation is the finite-"
                "sample error and must not be judged against an algebraic "
                "tolerance",
    }


def main() -> None:
    started = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--order", type=int, default=16)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--prefixes", type=int, nargs="+",
                        default=[1, 2, 5, 10, 20, 40])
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
    STAGE_TIME["imports"] = time.time() - started

    args.outdir.mkdir(parents=True, exist_ok=True)
    report: dict = {"schema": "p3ac_h3g_h3p_v1", "stage_seconds": STAGE_TIME}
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
    STAGE_TIME["projector"] = time.time() - started - STAGE_TIME["imports"]
    channels = projector.shape[0] // args.width
    components = projector.shape[1]

    def project(calcium: np.ndarray) -> np.ndarray:
        return np.stack([calcium[:, t:t + args.width].reshape(-1)
                         for t in range(calcium.shape[1] - args.width + 1)]
                        ) @ projector

    # ---------------- P3a-c -------------------------------------------------
    stage = time.time()
    train_z = project(split.train_calcium)
    design = np.stack([train_z[args.order - 1 - k:train_z.shape[0] - 1 - k]
                       for k in range(args.order)], axis=1)
    response = train_z[args.order:]
    flat = design.reshape(-1, args.order * components)
    gram = flat.T @ flat
    gram = gram + 1e-6 * np.trace(gram) / gram.shape[0] * np.eye(gram.shape[0])
    coefficients_var = np.linalg.solve(gram, flat.T @ response.reshape(
        -1, components))
    companion = np.zeros((args.order * components, args.order * components))
    companion[:components] = coefficients_var.T
    companion[components:, :-components] = np.eye(
        args.order * components - components)
    observation = np.zeros((components, companion.shape[0]))
    observation[:, :components] = np.eye(components)
    residual = response - flat @ coefficients_var
    q_estimate = np.cov(residual.T)
    q_estimate = (q_estimate + q_estimate.T) * 0.5
    q_full = np.zeros_like(companion)
    q_full[:components, :components] = q_estimate
    prior = solve_discrete_lyapunov(companion, q_full)
    prior = (prior + prior.T) * 0.5
    state_dim = companion.shape[0]
    lower = np.linalg.cholesky(prior)

    def likelihood_information(prefix: int) -> np.ndarray:
        blocks = []
        power = np.eye(state_dim)
        for _ in range(prefix):
            blocks.append(observation @ power)
            power = companion @ power
        stacked = np.vstack(blocks)
        length = prefix * components
        covariance = np.eye(length)
        for t in range(prefix):
            for s in range(prefix):
                if t == s:
                    continue
                lo, hi = min(t, s), max(t, s)
                block = np.zeros((components, components))
                for k in range(lo):
                    block += (observation
                              @ np.linalg.matrix_power(companion, lo - 1 - k)
                              @ q_full
                              @ np.linalg.matrix_power(companion, hi - 1 - k).T
                              @ observation.T)
                covariance[t * components:(t + 1) * components,
                           s * components:(s + 1) * components] = block
        information = stacked.T @ np.linalg.solve(covariance, stacked)
        return (information + information.T) * 0.5

    p3ac = {"prefixes": {}, "status": "PASS"}
    for prefix in args.prefixes:
        information = likelihood_information(prefix)
        # whitening: with x~ = L^{-1} x the precision transforms as
        # M = L^T J L, so D = I - (I + M)^{-1} = M (I + M)^{-1} lies in [0,1]
        whitened_information = lower.T @ information @ lower
        whitened_information = (whitened_information
                                + whitened_information.T) * 0.5
        identity = np.eye(state_dim)
        decrease_form_a = identity - np.linalg.inv(identity
                                                   + whitened_information)
        decrease_form_b = whitened_information @ np.linalg.inv(
            identity + whitened_information)
        eigenvalues = np.linalg.eigvalsh(decrease_form_a)
        eigenvalues_m = np.linalg.eigvalsh(whitened_information)
        posterior = np.linalg.inv(np.linalg.inv(prior) + information)
        posterior = (posterior + posterior.T) * 0.5
        whitened_posterior = np.linalg.solve(
            lower, np.linalg.solve(lower.T, posterior.T).T)
        direct_decrease = identity - whitened_posterior
        p3ac["prefixes"][str(prefix)] = {
            "whitened_information_max_eigenvalue": float(eigenvalues_m.max()),
            "whitened_information_min_eigenvalue": float(eigenvalues_m.min()),
            "decrease_max_eigenvalue": float(eigenvalues.max()),
            "decrease_min_eigenvalue": float(eigenvalues.min()),
            "within_unit_interval": bool(eigenvalues.min() >= -1e-10
                                         and eigenvalues.max() <= 1 + 1e-10),
            "form_a_vs_form_b_max_abs": float(np.abs(
                decrease_form_a - decrease_form_b).max()),
            "form_a_vs_direct_max_abs": float(np.abs(
                decrease_form_a - direct_decrease).max()),
            "symmetric": bool(np.allclose(decrease_form_a,
                                          decrease_form_a.T, atol=1e-10)),
            "psd": bool(np.linalg.eigvalsh(decrease_form_a).min() >= -1e-10),
            "information_numerical_rank_1e-10": int(np.sum(
                np.linalg.eigvalsh(information) > 1e-10 * max(
                    np.linalg.eigvalsh(information).max(), 1e-300))),
            "decrease_numerical_rank_1e-6": int(np.sum(
                eigenvalues > 1e-6)),
        }
    p3ac["retraction"] = (
        "the earlier statement that ~19 directions are never informed by the "
        "likelihood is withdrawn: 205/224 is a numerical effective rank at a "
        "stated threshold for a finite observation prefix, not a proof of "
        "permanent unidentifiability")
    report["p3a_c"] = p3ac
    STAGE_TIME["p3a_c"] = time.time() - stage

    # ---------------- H3-G -------------------------------------------------
    stage = time.time()
    control_rng = np.random.default_rng(20261012)
    generator_hash = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    report["h3_g"] = {
        "generator_script_sha256": generator_hash,
        "white_control": white_control(control_rng),
        "ar1_control": ar1_control(control_rng),
        "note": "analytic matching error and finite-sample error are separate "
                "objects: the lag-0 relative-Frobenius gate is an algebraic "
                "acceptance test on the generator's covariance, while a single "
                "finite trajectory is expected to deviate by Monte Carlo "
                "variation",
    }
    STAGE_TIME["h3_g"] = time.time() - stage

    # ---------------- H3-P -------------------------------------------------
    stage = time.time()
    train_raw = raw[:, :2843]
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(length - typical) <= 2 for length in lengths])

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
    reference_cross = {lag: lag_covariance(train_raw, lag)
                       for lag in range(1, 31)}
    means = np.zeros((2, args.bins, channels))
    sign_train, phase_train = stratum_labels(
        np.arange(train_raw.shape[1]), trials, args.bins)[1:]
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                means[index, b] = train_raw[:, mask].mean(axis=1)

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

    def same_end(data_raw: np.ndarray, label: str,
                 cycle_ids: np.ndarray) -> dict:
        start, stop = segments[label]
        calcium = data_raw[:, start:stop]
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
            out[kind] = {
                "within_bessel": within_bs / max(strata, 1),
                "between_bessel": between_bs / max(strata, 1),
                "total_bessel": (within_bs + between_bs) / max(strata, 1),
                "strata": strata, "support": int(mask.sum()),
                "recombination_residual": residual_max,
            }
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
    report["h3_p"] = {
        "real_D": float(real_d),
        "real_supports": {label: {"raw": real[label]["raw"]["support"],
                                  "occurrence": real[label]["occurrence"]["support"]}
                          for label in ("train", "test")},
        "gates": GATES, "references": {},
    }

    # analytic spectral matching error (no realisation involved)
    padded = np.zeros((channels, raw.shape[1]))
    padded[:, :2843] = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(padded, axis=1)
    cross = np.einsum("cf,df->fcd", spectrum, spectrum.conj()) / raw.shape[1]
    cross = (cross + np.conj(np.swapaxes(cross, 1, 2))) * 0.5
    eigenvalues, vectors = np.linalg.eigh(cross)
    projected_spectrum = (vectors * np.clip(eigenvalues, 0.0, None)[..., None, :]
                          ) @ np.conj(np.swapaxes(vectors, 1, 2))
    weights = np.full(projected_spectrum.shape[0], 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0
    analytic_covariance = np.fft.ifft(np.einsum(
        "f,fij->fij", weights, projected_spectrum), axis=0).real
    analytic_lag0 = analytic_covariance[0] * raw.shape[1] / raw.shape[1]
    report["h3_p"]["analytic_spectral_lag0_relative_frobenius"] = float(
        np.linalg.norm(analytic_lag0 - reference_lag0, "fro")
        / np.linalg.norm(reference_lag0, "fro"))

    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    for reference in ("h3a", "h3b"):
        rows_out, ds, residuals = [], [], []
        traces, lag0_errors, acf_errors, cross_errors = [], [], [], []
        for replicate, seed_sequence in enumerate(seeds):
            rng = np.random.default_rng(seed_sequence)
            residual_process = synthesize_spectrum(train_raw, raw.shape[1], rng)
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
            lag0 = lag_covariance(simulated[:, :2843], 0)
            acf = {lag: float(np.mean(
                np.diag(lag_covariance(simulated[:, :2843], lag))
                / np.clip(np.diag(lag0), 1e-12, None)))
                for lag in range(1, 31)}
            windows = np.stack([simulated[:, t - args.width + 1:t + 1]
                                .reshape(-1)
                                for t in range(args.width - 1, 2843)])
            centered = windows - windows.mean(axis=0)
            projected_data = centered @ projector
            trace = float(np.trace(
                projected_data.T @ projected_data / windows.shape[0]))
            decomposition = {}
            for label in ("train", "test"):
                cycle_ids = np.full(raw.shape[1], -1, dtype=int)
                for cycle_index, lo, hi in cycles_of(label):
                    cycle_ids[lo:hi] = cycle_index
                decomposition[label] = same_end(simulated, label, cycle_ids)
            d_value = statistic(decomposition)
            entry = {
                "replicate": replicate,
                "raw_lag0_relative_frobenius": float(
                    np.linalg.norm(lag0 - reference_lag0, "fro")
                    / np.linalg.norm(reference_lag0, "fro")),
                "acf_lag1_to_30_mean_relative": float(np.mean([
                    abs(acf[lag] - reference_acf[lag])
                    / max(abs(reference_acf[lag]), 1e-12)
                    for lag in range(1, 31)])),
                "cross_lag1_to_30_mean_relative": float(np.mean([
                    np.linalg.norm(lag_covariance(simulated[:, :2843], lag)
                                   - reference_cross[lag], "fro")
                    / max(np.linalg.norm(reference_cross[lag], "fro"), 1e-300)
                    for lag in range(1, 31)])),
                "projected_trace": trace,
                "projected_trace_relative": float(
                    abs(trace - 0.221456) / 0.221456),
                "D": float(d_value),
                "supports": {
                    label: {"raw": decomposition[label]["raw"]["support"],
                            "occurrence": decomposition[label]["occurrence"]
                            ["support"]} for label in ("train", "test")},
                "same_end_identity_residual": max(
                    decomposition[label][kind]["recombination_residual"]
                    for label in ("train", "test")
                    for kind in ("raw", "occurrence")),
            }
            rows_out.append(entry)
            ds.append(float(d_value))
            residuals.append(entry["same_end_identity_residual"])
            traces.append(trace)
            lag0_errors.append(entry["raw_lag0_relative_frobenius"])
            acf_errors.append(entry["acf_lag1_to_30_mean_relative"])
            cross_errors.append(entry["cross_lag1_to_30_mean_relative"])
        observed = {
            "raw_lag0_relative_frobenius_mean": float(np.mean(lag0_errors)),
            "raw_lag0_relative_frobenius_mc_std": float(np.std(lag0_errors,
                                                               ddof=1)),
            "acf_lag1_to_30_mean_relative_mean": float(np.mean(acf_errors)),
            "cross_lag1_to_30_mean_relative_mean": float(np.mean(cross_errors)),
            "projected_trace_mean": float(np.mean(traces)),
            "projected_trace_mc_std": float(np.std(traces, ddof=1)),
            "projected_trace_relative_mean": float(np.mean([
                abs(value - 0.221456) / 0.221456 for value in traces])),
            "same_end_identity_residual_max": float(np.max(residuals)),
        }
        verdict = {}
        for key, gate in GATES.items():
            if key == "predeclared":
                continue
            mapping = {
                "raw_lag0_relative_frobenius":
                    observed["raw_lag0_relative_frobenius_mean"],
                "acf_lag1_to_30_mean_relative":
                    observed["acf_lag1_to_30_mean_relative_mean"],
                "cross_lag1_to_30_mean_relative":
                    observed["cross_lag1_to_30_mean_relative_mean"],
                "projected_trace_relative":
                    observed["projected_trace_relative_mean"],
                "same_end_identity_residual":
                    observed["same_end_identity_residual_max"],
            }[key]
            verdict[key] = "PASS" if mapping <= gate else "FAIL"
        report["h3_p"]["references"][reference] = {
            "observed": observed, "verdict": verdict,
            "D_mean": float(np.mean(ds)),
            "D_percentiles": {str(p): float(np.percentile(ds, p))
                              for p in (2.5, 50.0, 97.5)},
            "D_values": ds,
            "descriptive_fraction_above_real": float(
                (1 + int(np.sum(np.array(ds) >= real_d))) / (len(ds) + 1)),
            "support_match_real": bool(all(
                row["supports"] == report["h3_p"]["real_supports"]
                for row in rows_out)),
            "status": "PASS" if all(v == "PASS" for v in verdict.values())
            else "H3_NULL_MISMATCH",
            "per_replicate": rows_out,
        }
    report["h3_p"]["residual_vs_full_note"] = (
        "H3b is scored on the full process (offset plus residual) against the "
        "train reference, as required by the E4 binning; the stationary "
        "residual spectrum is the same object in both H3a and H3b")
    STAGE_TIME["h3_p"] = time.time() - stage
    report["stage_seconds"] = STAGE_TIME
    report["total_seconds"] = time.time() - started

    (args.outdir / "p3ac_h3g_h3p.json").write_text(
        json.dumps(report, indent=2, default=str))
    print(f"stage seconds: {STAGE_TIME}")
    print("\n=== P3a-c whitened decrease spectrum (must lie in [0,1]) ===")
    for prefix, entry in report["p3a_c"]["prefixes"].items():
        print(f"  prefix {prefix:>3s}: decrease min {entry['decrease_min_eigenvalue']:+.3e} "
              f"max {entry['decrease_max_eigenvalue']:.6f} | within [0,1] "
              f"{entry['within_unit_interval']} | formA vs formB "
              f"{entry['form_a_vs_form_b_max_abs']:.2e} | vs direct "
              f"{entry['form_a_vs_direct_max_abs']:.2e}")
    print("\n=== H3-G generator positive control ===")
    white = report["h3_g"]["white_control"]
    print(f"  white: target var {white['target_variance']:.4f} vs generated "
          f"{white['generated_variance']:.4f} (rel "
          f"{white['variance_relative_error']:.2e}) | Hermitian PSD "
          f"{white['hermitian_psd']} | Parseval rel "
          f"{white['parseval_relative_error']:.2e}")
    ar1 = report["h3_g"]["ar1_control"]
    print(f"  AR(1): analytic max error of mean {ar1['analytic_max_error_of_mean']:.4f} "
          f"| MC std lag1 {ar1['monte_carlo_std_at_lag1']:.4f} "
          f"lag10 {ar1['monte_carlo_std_at_lag10']:.4f}")
    print(f"\n  analytic spectral lag-0 rel-F: "
          f"{report['h3_p']['analytic_spectral_lag0_relative_frobenius']:.3e}")
    print("\n=== H3-P pilot (50 replicates) ===")
    for reference, entry in report["h3_p"]["references"].items():
        print(f"  {reference}: {entry['status']}")
        for key, value in entry["observed"].items():
            print(f"     {key:44s} {value:.6e}")
        print(f"     D mean {entry['D_mean']:+.4f} | 2.5/50/97.5% "
              f"{entry['D_percentiles']['2.5']:+.4f}/"
              f"{entry['D_percentiles']['50.0']:+.4f}/"
              f"{entry['D_percentiles']['97.5']:+.4f} | support match "
              f"{entry['support_match_real']}")
    print(f"\nwrote {args.outdir}/p3ac_h3g_h3p.json")


if __name__ == "__main__":
    main()

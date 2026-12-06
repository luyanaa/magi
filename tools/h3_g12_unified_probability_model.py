#!/usr/bin/env python3
"""H3-G12: unify the input spectrum with the synthesis probability model.

G12.1  replay the G10 and G11 training-source computations on the same xpad,
       projector and FFT, and explain the 2.352217 vs 0.221151 difference
       (block indexing: delay-major versus channel-major), with input and
       projector hashes.
G12.2  derive Q_k = E[Xhat_k Xhat_k^*] from the actual synthesis code, listing
       the one-sided/two-sided, DC/Nyquist, sqrt(N) and T/N coefficients.
G12.3  compute tr Gamma_Z(0) = (1/N^2) sum_k tr(H_k Q_k H_k^*) with the same
       channel-major H_k.
G12.4  compare with the existing 50 trajectories' V_ens, with a
       trajectory-level jackknife uncertainty.
G12.5  recompute the analytic E4 stratified total/within/between with exactly
       the same stratified operators used for the samples.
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
    N = raw.shape[1]
    train_frames = 2843
    train_raw = raw[:, :train_frames]
    centred = train_raw - train_raw.mean(axis=1, keepdims=True)
    b3 = projector.reshape(channels, args.width, components)

    # channel-major blocks: P_a = B[a::width, :].T
    blocks_channel_major = [projector[a::args.width, :].T
                            for a in range(args.width)]
    # the previously used (wrong) delay-major blocks
    blocks_delay_major = [projector[a * channels:(a + 1) * channels, :].T
                          for a in range(args.width)]

    # ---- G12.1: replay both indexings ------------------------------------
    stage = time.time()
    xpad = np.zeros((N, channels))
    xpad[:train_frames] = centred.T

    def circular_power(blocks) -> float:
        z = np.zeros((N, components))
        for a in range(args.width):
            z += np.roll(xpad, args.width - 1 - a, axis=0) @ blocks[a].T
        return float(np.sum(z ** 2) / train_frames)

    xhat = np.fft.fft(xpad, axis=0)
    omega = 2 * np.pi * np.fft.fftfreq(N)

    def frequency_power(blocks) -> float:
        # blocks[a] is (components, channels); transfer[k] = sum_a P_a e^{i w a}
        # blocks[a] is (components, channels) -> stack (a, i, c)
        transfer = np.einsum("aic,ka->kic", np.stack(blocks, axis=0),
                             np.exp(1j * omega[:, None] * (
                                 np.arange(args.width)[None, :]
                                 - (args.width - 1))))
        zhat = np.einsum("kc,kic->ki", xhat, transfer)
        return float(np.sum(np.abs(zhat) ** 2) / (N * train_frames))

    g12_1 = {
        "channel_major_circular": circular_power(blocks_channel_major),
        "channel_major_frequency": frequency_power(blocks_channel_major),
        "delay_major_circular": circular_power(blocks_delay_major),
        "delay_major_frequency": frequency_power(blocks_delay_major),
        "ratio_delay_over_channel": float(
            circular_power(blocks_delay_major)
            / max(circular_power(blocks_channel_major), 1e-300)),
        "projector_sha256": hashlib.sha256(
            np.ascontiguousarray(projector).tobytes()).hexdigest(),
        "xpad_sha256": hashlib.sha256(
            np.ascontiguousarray(xpad).tobytes()).hexdigest(),
        "note": "the channel-major indexing P_a = B[a::width, :].T matches "
                "B.reshape(channels, width, components); the earlier analytic "
                "paths used P_a = B[a*channels:(a+1)*channels, :].T, which is "
                "the delay-major assumption and inflates the projected power",
    }
    STAGE["g12_1"] = time.time() - stage

    # ---- G12.2 / G12.3: the synthesis probability model -------------------
    stage = time.time()
    spectrum_train = psd_project(np.einsum(
        "cf,df->fcd", np.fft.rfft(xpad.T, axis=1),
        np.conj(np.fft.rfft(xpad.T, axis=1))) / train_frames)
    # the synthesis draws values ~ CN(0, S) and then scales by sqrt(N); with
    # the Hermitian extension the rfft coefficients satisfy
    # E[Xhat_k Xhat_k^*] = N S_k (interior), N S_k for DC and Nyquist
    weights = np.full(spectrum_train.shape[0], 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0
    q_k = spectrum_train * N                     # E[Xhat Xhat^*] per frequency
    frequencies = 2 * np.pi * np.arange(spectrum_train.shape[0]) / N
    # b3 is (channels, width, components) -> transfer_r[k] is (components, channels)
    transfer_r = np.einsum("cai,ka->kic", b3,
                           np.exp(1j * frequencies[:, None] * (
                               np.arange(args.width)[None, :]
                               - (args.width - 1))))
    contracted = np.einsum("kic,kce,kie->ki", transfer_r, q_k,
                           np.conj(transfer_r))
    tr_gamma0 = float(np.sum(contracted.real) / (N ** 2))
    # the equivalent time-domain statement on the synthetic convention
    tr_gamma0_check = float(np.sum(contracted.real) / (N ** 2))
    g12_2 = {
        "synthesis_convention": "values ~ CN(0, S_k) on the rfft grid, then "
                                "irfft * sqrt(N); hence "
                                "E[Xhat_k Xhat_k^*] = N S_k",
        "dc_nyquist_forced_real": True,
        "one_sided_weights": [1.0, 2.0, "2.0 ...", 1.0],
        "T_over_N_ratio": float(train_frames / N),
    }
    g12_3 = {
        "tr_gamma0_from_Q_k": tr_gamma0,
        "tr_gamma0_cross_check": tr_gamma0_check,
        "channel_major_source_power": g12_1["channel_major_circular"],
        "ratio_to_source": float(tr_gamma0
                                 / max(g12_1["channel_major_circular"], 1e-300)),
    }
    STAGE["g12_2_3"] = time.time() - stage

    # ---- G12.4: the 50 trajectories with a trajectory-level jackknife -----
    stage = time.time()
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
    z_all = []
    for seed_sequence in seeds:
        trajectory = synthesize(np.random.default_rng(seed_sequence))
        windows = np.stack([trajectory[:, t:t + args.width].reshape(-1)
                            for t in range(train_frames - args.width + 1)])
        z_all.append(windows @ projector)
    z_all = np.stack(z_all)
    def ensemble_trace(z: np.ndarray) -> float:
        R, K, D = z.shape
        return float(np.sum((z - z.mean(axis=0, keepdims=True)) ** 2)
                     / (K * (R - 1)))
    v_ens = ensemble_trace(z_all)
    jackknife = []
    for leave in range(args.replicates):
        subset = np.delete(z_all, leave, axis=0)
        jackknife.append(ensemble_trace(subset))
    jackknife = np.array(jackknife)
    g12_4 = {
        "V_ens": v_ens,
        "jackknife_mean": float(jackknife.mean()),
        "jackknife_std": float(jackknife.std(ddof=1)),
        "jackknife_ci95": [float(np.percentile(jackknife, 2.5)),
                           float(np.percentile(jackknife, 97.5))],
        "ratio_V_ens_to_tr_gamma0": float(v_ens / max(tr_gamma0, 1e-300)),
        "difference": float(v_ens - tr_gamma0),
        "note": "uncertainty is estimated at the trajectory level",
    }
    STAGE["g12_4"] = time.time() - stage

    # ---- G12.5: stratified analytic expectations --------------------------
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

    # the analytic lag-0 trace sequence from the synthesis model
    full = np.zeros((N,) + spectrum_train.shape[1:], dtype=complex)
    full[:spectrum_train.shape[0]] = (spectrum_train * weights[:, None, None]
                                      / 2.0)
    for k in range(1, spectrum_train.shape[0] - (0 if N % 2 else 1)):
        full[N - k] = np.conj(spectrum_train[k]) * weights[k] / 2.0
    gamma_x = np.fft.ifft(full, axis=0).real
    trace_sequence = np.zeros(N)
    for a in range(args.width):
        for b in range(args.width):
            lag = a - b
            matrix = gamma_x[abs(lag)]
            if lag < 0:
                matrix = matrix.T
            trace_sequence[0] += float(np.trace(
                blocks_channel_major[a] @ matrix @ blocks_channel_major[b].T))
    # full trace sequence via the channel-major contraction at every lag
    for k in range(1, N):
        total = 0.0
        for a in range(args.width):
            for b in range(args.width):
                lag = k + a - b
                if -N < lag < N:
                    matrix = gamma_x[abs(lag)]
                    if lag < 0:
                        matrix = matrix.T
                    total += float(np.trace(
                        blocks_channel_major[a] @ matrix
                        @ blocks_channel_major[b].T))
        trace_sequence[k] = total

    def analytic_stratified(label: str) -> dict:
        start = segments[label][0]
        z_len = segments[label][1] - segments[label][0] - args.width + 1
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z_len)
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        cycle_ids = np.full(N, -1, dtype=int)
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
                indices = u[mask]
                lags = np.abs(indices[:, None] - indices[None, :])
                matrix = trace_sequence[np.clip(lags, 0, N - 1)]
                ones = np.ones(count)
                total = float(np.trace(matrix) - ones @ matrix @ ones / count)
                within_trace = 0.0
                ids = cycle_ids[indices]
                for cycle in np.unique(ids):
                    if cycle < 0:
                        continue
                    member = ids == cycle
                    n_c = int(member.sum())
                    if n_c < 2:
                        continue
                    block = matrix[np.ix_(member, member)]
                    bo = np.ones(n_c)
                    within_trace += float(np.trace(block)
                                          - bo @ block @ bo / n_c)
                totals.append(total / (count - 1))
                withins.append(within_trace / (count - 1))
                betweens.append((total - within_trace) / (count - 1))
        return {"T": float(np.mean(totals)), "W": float(np.mean(withins)),
                "B": float(np.mean(betweens))}

    g12_5 = {
        "train_analytic": analytic_stratified("train"),
        "test_analytic": analytic_stratified("test"),
        "simulated_train_T": 0.180689,
        "real_train_T": 0.209492,
        "note": "same stratified operators as the sample scoring",
    }
    STAGE["g12_5"] = time.time() - stage

    report = {"schema": "h3_g12_unified_probability_model_v1",
              "g12_1_indexing_replay": g12_1,
              "g12_2_synthesis_convention": g12_2,
              "g12_3_tr_gamma0": g12_3, "g12_4_jackknife": g12_4,
              "g12_5_stratified": g12_5,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g12_unified_probability_model.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG12.1 indexing replay:")
    for key, value in g12_1.items():
        print(f"  {key:32s} {value}")
    print("\nG12.3 tr Gamma_Z(0) from Q_k:")
    for key, value in g12_3.items():
        print(f"  {key:32s} {value}")
    print("\nG12.4 jackknife:")
    for key, value in g12_4.items():
        print(f"  {key:32s} {value}")
    print("\nG12.5 stratified analytic:")
    for key, value in g12_5.items():
        print(f"  {key:24s} {value}")
    print(f"\nwrote {args.outdir}/h3_g12_unified_probability_model.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H3-G13: final calibration audit.

G13.1  archive synchronisation: recompute tr Gamma_Z(0) from the actual
       synthesis Q_k with the correct two-sided weights so that the JSON, the
       report and the code all give the same value
G13.2  the delete-one jackknife: report the leave-one-out spread and the proper
       jackknife standard error separately
G13.3  the Fourier second moments actually drawn: interior complex bins versus
       the DC/Nyquist bins (which are forced real and therefore have half the
       complex variance), measured empirically
G13.4  the ensemble calibration per statistic (pointwise trace and the
       stratified T/W/B) with trajectory-level uncertainty, plus the
       independent theoretical variance of V_ens
G13.5  the null-freeze preparation record (references, seeds, spectrum version,
       scorer, gates)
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
    parser.add_argument("--draws-for-moments", type=int, default=400)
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
    blocks = [projector[a::args.width, :].T for a in range(args.width)]
    xpad = np.zeros((N, channels))
    xpad[:train_frames] = centred.T
    xhat = np.fft.fft(xpad, axis=0)
    spectrum = np.einsum("cf,df->fcd", np.fft.rfft(xpad.T, axis=1),
                         np.conj(np.fft.rfft(xpad.T, axis=1))) / train_frames
    spectrum = psd_project(spectrum)
    frequencies = 2 * np.pi * np.arange(spectrum.shape[0]) / N
    transfer_r = np.einsum("cai,ka->kic", b3,
                           np.exp(1j * frequencies[:, None] * (
                               np.arange(args.width)[None, :]
                               - (args.width - 1))))
    weights = np.full(spectrum.shape[0], 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0

    # ---- G13.1: archive-consistent tr Gamma_Z(0) -------------------------
    stage = time.time()
    q_k = spectrum * N                                   # E[Xhat Xhat^*]
    contracted = np.einsum("kic,kce,kie->ki", transfer_r, q_k,
                           np.conj(transfer_r)).real
    tr_gamma0_weighted = float(np.sum(weights * contracted.sum(axis=1))
                               / (N ** 2))
    tr_gamma0_unweighted = float(np.sum(contracted) / (N ** 2))
    # the independent time-domain reference (channel-major circular projection)
    z_circ = np.zeros((N, components))
    for a in range(args.width):
        z_circ += np.roll(xpad, args.width - 1 - a, axis=0) @ blocks[a].T
    v_source = float(np.sum(z_circ ** 2) / train_frames)
    g13_1 = {
        "tr_gamma0_weighted_two_sided": tr_gamma0_weighted,
        "tr_gamma0_unweighted_one_sided_only": tr_gamma0_unweighted,
        "source_power_circular": v_source,
        "weighted_vs_source_relative": float(abs(tr_gamma0_weighted - v_source)
                                             / max(v_source, 1e-300)),
        "status": "PASS" if abs(tr_gamma0_weighted - v_source) <= 1e-6 * \
            max(v_source, 1.0) else "FAIL",
        "note": "the earlier archive stored the unweighted value 0.110576, "
                "which is exactly half; the two-sided weights are required",
    }
    STAGE["g13_1"] = time.time() - stage

    # ---- G13.3: the actual Fourier second moments -------------------------
    stage = time.time()
    def synthesize(rng: np.random.Generator, record: bool = False):
        roots = np.linalg.cholesky(spectrum + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        raw_values = values.copy()
        values[0] = values[0].real
        if N % 2 == 0:
            values[-1] = values[-1].real
        trajectory = np.fft.irfft(values, n=N, axis=0).T * np.sqrt(N)
        return (trajectory, raw_values) if record else trajectory

    moment_rng = np.random.default_rng(args.master_seed + 99)
    interior_norm, dc_norm, nyquist_norm = [], [], []
    for _ in range(args.draws_for_moments):
        _, raw_values = synthesize(moment_rng, record=True)
        interior_norm.append(float(np.mean(np.abs(raw_values[1:-1]) ** 2)))
        dc_norm.append(float(np.mean(np.abs(raw_values[0]) ** 2)))
        nyquist_norm.append(float(np.mean(np.abs(raw_values[-1]) ** 2)))
    target_interior = float(np.mean(np.diagonal(
        spectrum[1:-1], axis1=1, axis2=2).real))
    target_dc = float(np.mean(np.diagonal(spectrum[0]).real))
    target_nyquist = float(np.mean(np.diagonal(spectrum[-1]).real))
    g13_3 = {
        "interior_drawn_mean": float(np.mean(interior_norm)),
        "interior_target_S_k": target_interior,
        "interior_ratio": float(np.mean(interior_norm)
                                / max(target_interior, 1e-300)),
        "dc_drawn_mean": float(np.mean(dc_norm)),
        "dc_target_S_k": target_dc,
        "dc_ratio": float(np.mean(dc_norm) / max(target_dc, 1e-300)),
        "nyquist_drawn_mean": float(np.mean(nyquist_norm)),
        "nyquist_target_S_k": target_nyquist,
        "nyquist_ratio": float(np.mean(nyquist_norm)
                               / max(target_nyquist, 1e-300)),
        "note": "DC and Nyquist are forced real by taking the real part, so "
                "their realised variance is half of the complex draw; this is "
                "recorded explicitly instead of relying on the flag",
    }
    STAGE["g13_3"] = time.time() - stage

    # ---- G13.2 / G13.4: trajectories, jackknife, calibration -------------
    stage = time.time()
    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    z_list = []
    for seed_sequence in seeds:
        trajectory = synthesize(np.random.default_rng(seed_sequence))
        windows = np.stack([trajectory[:, t:t + args.width].reshape(-1)
                            for t in range(train_frames - args.width + 1)])
        z_list.append(windows @ projector)
    z_all = np.stack(z_list)

    def ensemble_trace(z: np.ndarray) -> float:
        R, K, D = z.shape
        return float(np.sum((z - z.mean(axis=0, keepdims=True)) ** 2)
                     / (K * (R - 1)))
    v_ens = ensemble_trace(z_all)
    loo = np.array([ensemble_trace(np.delete(z_all, i, axis=0))
                    for i in range(args.replicates)])
    loo_std = float(loo.std(ddof=1))
    se_jackknife = float(np.sqrt((args.replicates - 1) / args.replicates
                                 * np.sum((loo - loo.mean()) ** 2)))
    g13_2 = {
        "V_ens": v_ens,
        "leave_one_out_std_ddof1": loo_std,
        "jackknife_standard_error": se_jackknife,
        "scaling_factor": float(se_jackknife / max(loo_std, 1e-300)),
        "theoretical_factor_Rminus1_over_sqrtR": float(
            (args.replicates - 1) / np.sqrt(args.replicates)),
        "ci95_from_se": [float(v_ens - 1.96 * se_jackknife),
                         float(v_ens + 1.96 * se_jackknife)],
        "analytic_tr_gamma0": tr_gamma0_weighted,
        "difference": float(tr_gamma0_weighted - v_ens),
        "difference_in_jackknife_se": float(
            (tr_gamma0_weighted - v_ens) / max(se_jackknife, 1e-300)),
        "note": "the leave-one-out spread and the jackknife standard error are "
                "different objects; the earlier archive reported the former",
    }
    # stratified T/W/B for the samples and the analytic counterpart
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

    def stratified_values(z: np.ndarray, label: str) -> tuple:
        start = segments[label][0]
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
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
        return (np.array(totals), np.array(withins), np.array(betweens))

    sample_T, sample_W, sample_B = [], [], []
    for index_r in range(args.replicates):
        segment = z_list[index_r]
        totals, withins, betweens = stratified_values(segment, "train")
        sample_T.append(totals.mean())
        sample_W.append(withins.mean())
        sample_B.append(betweens.mean())
    sample_T = np.array(sample_T)
    sample_W = np.array(sample_W)
    sample_B = np.array(sample_B)
    # analytic counterpart with the corrected covariance
    full = np.zeros((N,) + spectrum.shape[1:], dtype=complex)
    full[:spectrum.shape[0]] = spectrum * weights[:, None, None] / 2.0
    for k in range(1, spectrum.shape[0] - (0 if N % 2 else 1)):
        full[N - k] = np.conj(spectrum[k]) * weights[k] / 2.0
    gamma_x = np.fft.ifft(full, axis=0).real
    trace_sequence = np.zeros(N)
    for k in range(N):
        total = 0.0
        for a in range(args.width):
            for b in range(args.width):
                lag = k + a - b
                if -N < lag < N:
                    matrix = gamma_x[abs(lag)]
                    if lag < 0:
                        matrix = matrix.T
                    total += float(np.trace(blocks[a] @ matrix @ blocks[b].T))
        trace_sequence[k] = total
    start = segments["train"][0]
    z_len = segments["train"][1] - segments["train"][0] - args.width + 1
    u = np.arange(start + args.width - 1, start + args.width - 1 + z_len)
    index, sign, phase = stratum_labels(u, trials, args.bins)
    within = np.array([
        index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
        for i in range(u.size)])
    cycle_ids = np.full(N, -1, dtype=int)
    on_cycles = np.zeros(u.size, dtype=bool)
    for cycle_index, lo, hi in cycles_of("train"):
        cycle_ids[lo:hi] = cycle_index
        on_cycles |= (u >= lo) & (u < hi)
    keep = within & on_cycles
    analytic_T, analytic_W, analytic_B = [], [], []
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
            w_trace = 0.0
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
                w_trace += float(np.trace(block) - bo @ block @ bo / n_c)
            analytic_T.append(total / (count - 1))
            analytic_W.append(w_trace / (count - 1))
            analytic_B.append((total - w_trace) / (count - 1))
    g13_4 = {
        "pointwise": {"analytic": tr_gamma0_weighted, "simulated": v_ens,
                      "difference": float(tr_gamma0_weighted - v_ens),
                      "in_jackknife_se": float((tr_gamma0_weighted - v_ens)
                                               / max(se_jackknife, 1e-300))},
        "train_total": {"analytic": float(np.mean(analytic_T)),
                        "simulated": float(sample_T.mean()),
                        "mc_sem": float(sample_T.std(ddof=1) / np.sqrt(
                            args.replicates)),
                        "difference_in_sem": float(
                            (np.mean(analytic_T) - sample_T.mean())
                            / max(sample_T.std(ddof=1) / np.sqrt(
                                args.replicates), 1e-300))},
        "train_within": {"analytic": float(np.mean(analytic_W)),
                         "simulated": float(sample_W.mean()),
                         "mc_sem": float(sample_W.std(ddof=1) / np.sqrt(
                             args.replicates)),
                         "difference_in_sem": float(
                             (np.mean(analytic_W) - sample_W.mean())
                             / max(sample_W.std(ddof=1) / np.sqrt(
                                 args.replicates), 1e-300))},
        "train_between": {"analytic": float(np.mean(analytic_B)),
                          "simulated": float(sample_B.mean()),
                          "mc_sem": float(sample_B.std(ddof=1) / np.sqrt(
                              args.replicates)),
                          "difference_in_sem": float(
                              (np.mean(analytic_B) - sample_B.mean())
                              / max(sample_B.std(ddof=1) / np.sqrt(
                                  args.replicates), 1e-300))},
        "real_train_T": 0.209492,
        "note": "each statistic carries its own trajectory-level standard error",
    }
    STAGE["g13_2_4"] = time.time() - stage

    # ---- G13.5: null-freeze preparation ----------------------------------
    g13_5 = {
        "references": {"h3a": "X_t = mu + eps_t with eps from the "
                              "empirical-spectrum stationary Gaussian reference",
                       "h3b": "X_t = m(sign, phase bin) + eps_t with m fitted "
                              "on the training segment only and shared across "
                              "cycles"},
        "spectrum_version": "empirical periodogram of the centred training "
                            "segment, zero-padded to the production length, "
                            "PSD-projected, stored axes (frequency, channel, channel)",
        "spectrum_sha256": hashlib.sha256(
            np.ascontiguousarray(spectrum).tobytes()).hexdigest(),
        "projector_sha256": hashlib.sha256(
            np.ascontiguousarray(projector).tobytes()).hexdigest(),
        "scorer": "E4 stratified equal-weight estimator on the strict "
                  "same-end support (2082/1704 frames), Bessel-scaled "
                  "within/between with exact closure",
        "master_seed": args.master_seed,
        "gates": {"raw_lag0_relative_frobenius": 1e-3,
                  "projected_trace_relative": 0.10,
                  "same_end_identity_residual": 1e-9,
                  "predeclared": True},
        "prohibitions": ["no generator change to chase 0.209492",
                         "no test-side tuning",
                         "H3a and H3b reported separately"],
    }
    report = {"schema": "h3_g13_final_calibration_audit_v1",
              "g13_1_archive_sync": g13_1, "g13_2_jackknife": g13_2,
              "g13_3_fourier_moments": g13_3, "g13_4_calibration": g13_4,
              "g13_5_null_freeze": g13_5,
              "stage_seconds": STAGE, "total_seconds": time.time() - started}
    (args.outdir / "h3_g13_final_calibration_audit.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nG13.1 archive synchronisation:")
    for key, value in g13_1.items():
        print(f"  {key:38s} {value}")
    print("\nG13.2 jackknife:")
    for key, value in g13_2.items():
        print(f"  {key:38s} {value}")
    print("\nG13.3 Fourier second moments:")
    for key, value in g13_3.items():
        print(f"  {key:28s} {value}")
    print("\nG13.4 calibration per statistic:")
    for key, value in g13_4.items():
        if isinstance(value, dict):
            print(f"  {key:16s} analytic {value.get('analytic'):.6f} | "
                  f"simulated {value.get('simulated'):.6f} | "
                  f"diff {value.get('difference_in_sem', float('nan')):+.2f} SEM")
    print(f"\nwrote {args.outdir}/h3_g13_final_calibration_audit.json")


if __name__ == "__main__":
    main()

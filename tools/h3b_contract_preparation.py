#!/usr/bin/env python3
"""H3b contract preparation (no Monte Carlo).

Freezes, on the training segment only:
  * the sign x phase template m(s, phi): the bin definition, the training
    support, the bin weights, the 50-dim template values and their SHA-256;
  * the residual spectrum of eps_t = X_t - m(b_t): independently estimated,
    PSD-projected, with its SHA-256 and its DC/Nyquist values;
  * the synthesis convention: the residual Fourier coefficient covariance, the
    DC/Nyquist handling, the sqrt(N) scaling and the seed policy;
  * the analytic calibration: the template contribution and the residual
    covariance contribution computed SEPARATELY under the real E4 stratified
    operators, with the total expectation and its within/between split;
  * the frozen D definition, identical to H3a, with an explicit no-selection
    rule between the two references.

Status: CONTRACT PREPARED, NOT LAUNCHED.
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
    parser.add_argument("--master-seed", type=int, default=20261014,
                        help="distinct from the H3a seed 20261013")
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
    N = raw.shape[1]
    train_frames = 2843
    train_raw = raw[:, :train_frames]

    # ---- template estimation (training segment only) ----------------------
    stage = time.time()
    sign_train, phase_train = stratum_labels(
        np.arange(train_frames), trials, args.bins)[1:]
    template = np.zeros((2, args.bins, channels))
    counts = np.zeros((2, args.bins), dtype=int)
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            counts[index, b] = int(mask.sum())
            if mask.any():
                template[index, b] = train_raw[:, mask].mean(axis=1)
    residual_train = train_raw.copy()
    for index, value in enumerate((1, -1)):
        for b in range(args.bins):
            mask = (sign_train == value) & (phase_train == b)
            if mask.any():
                residual_train[:, mask] -= template[index, b][:, None]
    STAGE["template"] = time.time() - stage

    # ---- residual spectrum (independent estimate) -------------------------
    stage = time.time()
    residual_centred = residual_train - residual_train.mean(axis=1,
                                                            keepdims=True)
    padded = np.zeros((channels, N))
    padded[:, :train_frames] = residual_centred
    residual_spectrum = psd_project(np.einsum(
        "cf,df->fcd", np.fft.rfft(padded, axis=1),
        np.conj(np.fft.rfft(padded, axis=1))) / train_frames)
    weights = np.full(residual_spectrum.shape[0], 2.0)
    weights[0] = 1.0
    weights[-1] = 1.0
    # the same construction for the full signal, for the residual-vs-full
    # distinction required by the contract
    full_centred = train_raw - train_raw.mean(axis=1, keepdims=True)
    padded_full = np.zeros((channels, N))
    padded_full[:, :train_frames] = full_centred
    full_spectrum = psd_project(np.einsum(
        "cf,df->fcd", np.fft.rfft(padded_full, axis=1),
        np.conj(np.fft.rfft(padded_full, axis=1))) / train_frames)
    STAGE["residual_spectrum"] = time.time() - stage

    # ---- analytic calibration under the real E4 operators -----------------
    stage = time.time()
    blocks = [projector[a::args.width, :].T for a in range(args.width)]
    # the residual covariance: trace sequence via the channel-major assembly
    full = np.zeros((N,) + residual_spectrum.shape[1:], dtype=complex)
    full[:residual_spectrum.shape[0]] = (residual_spectrum
                                         * weights[:, None, None] / 2.0)
    for k in range(1, residual_spectrum.shape[0] - (0 if N % 2 else 1)):
        full[N - k] = np.conj(residual_spectrum[k]) * weights[k] / 2.0
    gamma_res = np.fft.ifft(full, axis=0).real
    trace_sequence = np.zeros(N)
    for k in range(N):
        total = 0.0
        for a in range(args.width):
            for b in range(args.width):
                lag = k + a - b
                if -N < lag < N:
                    matrix = gamma_res[abs(lag)]
                    if lag < 0:
                        matrix = matrix.T
                    total += float(np.trace(blocks[a] @ matrix @ blocks[b].T))
        trace_sequence[k] = total

    def stratified_analytic(label: str) -> dict:
        """Analytic E4 expectation with the template and residual separated."""
        seg_start, seg_end = ((0, train_frames) if label == "train"
                              else (3585, N))
        end_frames = np.arange(seg_start + args.width - 1, seg_end)
        u = end_frames
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        lengths = np.array([hi - lo for lo, hi in trials])
        typical = int(np.median(lengths))
        complete = np.array([abs(v - typical) <= 2 for v in lengths])
        cycle_ids = np.full(N, -1, dtype=int)
        on_cycles = np.zeros(u.size, dtype=bool)
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= seg_start and nxt_hi <= seg_end:
                # a complete cycle spans BOTH trials
                cycle_ids[lo:nxt_hi] = i
                on_cycles |= (u >= lo) & (u < nxt_hi)
        keep = within & on_cycles
        # the template, projected through the frozen projector, end-frame
        # convention: the window ending at frame t is offsets[:, t-29:t+1]
        offsets = np.zeros((channels, N))
        sign_all, phase_all = stratum_labels(
            np.arange(N), trials, args.bins)[1:]
        for index_v, value in enumerate((1, -1)):
            for b in range(args.bins):
                mask = (sign_all == value) & (phase_all == b)
                if mask.any():
                    offsets[:, mask] = template[index_v, b][:, None]
        projected_template = np.stack([
            offsets[:, t - args.width + 1:t + 1].reshape(-1)
            for t in end_frames]) @ projector
        totals, withins, betweens = [], [], []
        template_withins, template_betweens = [], []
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
                totals.append(total / (count - 1))
                withins.append(w_trace / (count - 1))
                betweens.append((total - w_trace) / (count - 1))
                # the template's own contribution, Bessel-scaled like the rest
                tmpl = projected_template[mask]
                mu_t = tmpl.mean(axis=0)
                t_w = 0.0
                for cycle in np.unique(ids):
                    if cycle < 0:
                        continue
                    member = ids == cycle
                    n_c = int(member.sum())
                    if n_c < 1:
                        continue
                    cb = tmpl[member]
                    t_w += (n_c / count) * float(np.sum(
                        (cb - cb.mean(axis=0)) ** 2)) / n_c
                scale = count / (count - 1)
                template_withins.append(t_w * scale)
                template_betweens.append(float(np.sum(
                    (mu_t - mu_t) ** 2)) * scale)
        # the between part of the template: its cycle-mean deviations
        template_between_values = []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                tmpl = projected_template[mask]
                mu_t = tmpl.mean(axis=0)
                ids = cycle_ids[u[mask]]
                bt = 0.0
                for cycle in np.unique(ids):
                    if cycle < 0:
                        continue
                    member = ids == cycle
                    n_c = int(member.sum())
                    if n_c < 1:
                        continue
                    mu_c = tmpl[member].mean(axis=0)
                    bt += (n_c / count) * float(np.sum((mu_c - mu_t) ** 2))
                template_between_values.append(bt * count / (count - 1))
        return {
            "residual": {"T": float(np.mean(totals)),
                         "W": float(np.mean(withins)),
                         "B": float(np.mean(betweens))},
            "template": {"W": float(np.mean(template_withins)),
                         "B": float(np.mean(template_between_values))},
            "total_expectation": {
                "T": float(np.mean(totals) + np.mean(template_withins)
                           + np.mean(template_between_values)),
                "W": float(np.mean(withins) + np.mean(template_withins)),
                "B": float(np.mean(betweens)
                           + np.mean(template_between_values))},
            "strata": int(len(totals)),
            "per_sign_strata": {
                "+1": sum(1 for value in (1,) for b in range(args.bins)
                          if (keep & (sign == value)
                              & (phase == b)).sum() >= args.min_count),
                "-1": sum(1 for value in (-1,) for b in range(args.bins)
                          if (keep & (sign == value)
                              & (phase == b)).sum() >= args.min_count)},
            "support_end_frames": int(keep.sum()),
        }

    analytic = {"train": stratified_analytic("train"),
                "test": stratified_analytic("test")}
    STAGE["analytic"] = time.time() - stage

    report = {
        "schema": "h3b_contract_v1",
        "status": "CONTRACT_PREPARED_NOT_LAUNCHED",
        "scientific_question": "after preserving the reproducible sign x phase "
                               "mean structure, can a stationary Gaussian "
                               "residual still explain the observed "
                               "cycle-to-cycle differences?",
        "model": "X_t = m(s_t, phi_t) + eps_t",
        "template": {
            "definition": "m(sign, phase bin) with bins = %d" % args.bins,
            "training_support": [0, train_frames],
            "bin_weights": "equal weight per stratum in the E4 estimator; the "
                           "template uses the within-bin sample mean",
            "counts": counts.tolist(),
            "values_sha256": hashlib.sha256(
                np.ascontiguousarray(template).tobytes()).hexdigest(),
            "values_shape": list(template.shape),
        },
        "residual_spectrum": {
            "definition": "empirical periodogram of the training residual "
                          "eps_t = X_t - m(b_t), centred, zero-padded to the "
                          "production length, PSD-projected, channel-major",
            "sha256": hashlib.sha256(
                np.ascontiguousarray(residual_spectrum).tobytes()).hexdigest(),
            "full_signal_spectrum_sha256": hashlib.sha256(
                np.ascontiguousarray(full_spectrum).tobytes()).hexdigest(),
            "dc_value": float(np.trace(residual_spectrum[0]).real),
            "nyquist_value": float(np.trace(residual_spectrum[-1]).real),
            "min_eigenvalue": float(np.linalg.eigvalsh(residual_spectrum).min()),
        },
        "synthesis_convention": {
            "coefficients": "values ~ CN(0, S_k) on the rfft grid",
            "dc_nyquist": "forced real (imaginary part discarded) and reported "
                          "post real-part, as in the G13.3 audit",
            "scaling": "irfft(values) * sqrt(N)",
            "seed_policy": "SeedSequence(master_seed).spawn(B) with "
                           "master_seed = %d, distinct from the H3a seed "
                           "20261013" % args.master_seed,
            "residual_mean": "the residual process is zero-mean by "
                             "construction; the template supplies the mean",
        },
        "analytic_calibration": analytic,
        "statistics": {
            "D_definition": "log(r_occ,between / r_raw,between) - "
                            "log(r_occ,within / r_raw,within), identical to "
                            "the frozen H3a definition",
            "tail_rule": "p_hat = (1 + #{D_b >= D_real}) / (B + 1)",
            "D_real": 0.5628503587997193,
            "no_selection_rule": "H3a and H3b answer different questions and "
                                 "must be reported separately; the reference "
                                 "must not be chosen after seeing which gives "
                                 "the smaller p",
        },
        "prohibitions": ["no test-side tuning", "no generator change to chase "
                         "0.209492", "no merging with the H3a trajectories"],
        "stage_seconds": STAGE,
        "total_seconds": time.time() - started,
    }
    (args.outdir / "h3b_contract.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print(f"\ntemplate SHA-256 {report['template']['values_sha256'][:32]}")
    print(f"residual spectrum SHA-256 "
          f"{report['residual_spectrum']['sha256'][:32]}")
    print(f"residual spectrum min eigenvalue "
          f"{report['residual_spectrum']['min_eigenvalue']:+.3e}")
    for label in ("train", "test"):
        entry = analytic[label]
        print(f"\n{label}: residual T/W/B "
              f"{entry['residual']['T']:.6f} / {entry['residual']['W']:.6f} / "
              f"{entry['residual']['B']:.6f}")
        print(f"      template W/B {entry['template']['W']:.6f} / "
              f"{entry['template']['B']:.6f}")
        print(f"      total expectation T/W/B "
              f"{entry['total_expectation']['T']:.6f} / "
              f"{entry['total_expectation']['W']:.6f} / "
              f"{entry['total_expectation']['B']:.6f}")
    print(f"\nstatus {report['status']}")
    print(f"\nwrote {args.outdir}/h3b_contract.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""H3a B=500 controlled calibration run (frozen generator).

Pre-launch clarifications recorded in the output:
  1. the 1e-3 covariance gate is an ANALYTIC covariance identity gate, not a
     threshold for a single finite ensemble's Frobenius error;
  2. H3b is NOT launched: its contract requires the residual spectrum of
     eps_t = X_t - m(b_t) with m fitted on the training segment only, which
     must be versioned and analytically checked before the run;
  3. the DC/Nyquist moments are reported for the realised (post real-part)
     coefficients, and the target is the same object, so the comparison is
     like-for-like.

Per trajectory the full E4 statistic is computed:
    T_train, W_train, B_train, T_test, W_test, B_test, D
with D_real = 0.5628503587997193 frozen, and the Monte Carlo tail position
    p_hat = (1 + #{D_b >= D_real}) / 501
with a binomial uncertainty interval.  Internal calibration is assessed against
the analytic covariance with trajectory-level uncertainty; a persistent
significant deviation must be reported as an internal calibration failure and
must not be interpreted as a scientific effect.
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
D_REAL = 0.5628503587997193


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
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--master-seed", type=int, default=20261013,
                        help="distinct from the pilot master seed 20261012")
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
    centred = train_raw - train_raw.mean(axis=1, keepdims=True)
    spectrum = psd_project(np.einsum(
        "cf,df->fcd", np.fft.rfft(np.pad(centred,
                                         ((0, 0), (0, N - train_frames))),
                                  axis=1),
        np.conj(np.fft.rfft(np.pad(centred, ((0, 0), (0, N - train_frames))),
                            axis=1))) / train_frames)

    segments = {}
    cursor = 0
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        segments[label] = (cursor, cursor + calcium.shape[1])
        cursor += calcium.shape[1]
    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(v - typical) <= 2 for v in lengths])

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

    def stratified(z: np.ndarray, label: str,
                   raw_frames: np.ndarray | None = None) -> dict:
        """E4 stratified T/W/B for the occurrence (z) and, when raw_frames is
        given, the same statistic on the raw 50-dim frames at the same end
        frames."""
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
        raw_totals, raw_withins, raw_betweens = [], [], []
        for value in (1, -1):
            for b in range(args.bins):
                mask = keep & (sign == value) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = z[mask]
                if raw_frames is not None:
                    raw_block = raw_frames[:, u[mask]].T
                    raw_mu = raw_block.mean(axis=0)
                    raw_total = float(np.sum((raw_block - raw_mu) ** 2)) / (
                        count - 1)
                    raw_w = raw_bt = 0.0
                    for cycle in np.unique(cycle_ids[u[mask]]):
                        if cycle < 0:
                            continue
                        member = cycle_ids[u[mask]] == cycle
                        n_c = int(member.sum())
                        if n_c < 1:
                            continue
                        cb = raw_block[member]
                        cm = cb.mean(axis=0)
                        weight = n_c / count
                        raw_w += weight * float(np.sum((cb - cm) ** 2)) / n_c
                        raw_bt += weight * float(np.sum((cm - raw_mu) ** 2))
                    raw_scale = count / (count - 1)
                    raw_totals.append(raw_total)
                    raw_withins.append(raw_w * raw_scale)
                    raw_betweens.append(raw_bt * raw_scale)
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
        result = {"T": float(np.mean(totals)), "W": float(np.mean(withins)),
                  "B": float(np.mean(betweens)),
                  "closure": float(abs(np.mean(totals) - np.mean(withins)
                                       - np.mean(betweens))),
                  "support": int(keep.sum()), "strata": len(totals),
                  "per_sign_strata": {
                      "+1": sum(1 for value in (1,) for b in range(args.bins)
                                if (keep & (sign == value)
                                    & (phase == b)).sum() >= args.min_count),
                      "-1": sum(1 for value in (-1,) for b in range(args.bins)
                                if (keep & (sign == value)
                                    & (phase == b)).sum() >= args.min_count)}}
        if raw_frames is not None:
            result["raw_T"] = float(np.mean(raw_totals))
            result["raw_W"] = float(np.mean(raw_withins))
            result["raw_B"] = float(np.mean(raw_betweens))
            result["raw_closure"] = float(abs(
                np.mean(raw_totals) - np.mean(raw_withins)
                - np.mean(raw_betweens)))
        return result

    def synthesize(rng: np.random.Generator) -> np.ndarray:
        roots = np.linalg.cholesky(spectrum + 1e-12 * np.eye(channels)[None])
        noise = (rng.standard_normal((roots.shape[0], channels))
                 + 1j * rng.standard_normal((roots.shape[0], channels))
                 ) / np.sqrt(2)
        values = np.einsum("fij,fj->fi", roots, noise)
        values[0] = values[0].real
        if N % 2 == 0:
            values[-1] = values[-1].real
        return np.fft.irfft(values, n=N, axis=0).T * np.sqrt(N)

    # ---- the B=500 run ----------------------------------------------------
    stage = time.time()
    seeds = np.random.SeedSequence(args.master_seed).spawn(args.replicates)
    records = []
    for replicate, seed_sequence in enumerate(seeds):
        trajectory = synthesize(np.random.default_rng(seed_sequence))
        stats = {}
        pointwise = None
        for label in ("train", "test"):
            start, stop = segments[label]
            segment = trajectory[:, start:stop]
            z_segment = np.stack([segment[:, t:t + args.width].reshape(-1)
                                  for t in range(segment.shape[1]
                                                 - args.width + 1)]) @ projector
            stats[label] = stratified(z_segment, label,
                                      raw_frames=trajectory)
            if label == "train":
                pointwise = float(np.mean(np.sum(z_segment ** 2, axis=1)))
        # D in the frozen E4 convention: the occurrence-versus-raw contrast of
        # the between ratio over the within ratio
        d_value = (np.log(stats["train"]["B"] / stats["test"]["B"])
                   - np.log(stats["train"]["raw_B"] / stats["test"]["raw_B"])
                   - (np.log(stats["train"]["W"] / stats["test"]["W"])
                      - np.log(stats["train"]["raw_W"]
                               / stats["test"]["raw_W"])))
        records.append({
            "replicate": replicate,
            "seed_entropy": int(seed_sequence.entropy),
            "seed_spawn_key": [int(v) for v in seed_sequence.spawn_key],
            "train": stats["train"], "test": stats["test"],
            "pointwise_trace": pointwise,
            "D": float(d_value),
            "raw_series_sha256": hashlib.sha256(
                np.ascontiguousarray(trajectory).tobytes()).hexdigest(),
        })
        if (replicate + 1) % 100 == 0:
            print(f"  replicate {replicate + 1}/{args.replicates} "
                  f"({time.time() - stage:.1f}s)", flush=True)
    STAGE["b500"] = time.time() - stage

    def summarise(key: str, label: str) -> dict:
        values = np.array([record[label][key] for record in records])
        return {"mean": float(values.mean()),
                "mc_sem": float(values.std(ddof=1) / np.sqrt(values.size)),
                "sd": float(values.std(ddof=1))}

    summary = {
        f"{label}_{key}": summarise(key, label)
        for label in ("train", "test")
        for key in ("T", "W", "B", "raw_T", "raw_W", "raw_B")}
    summary["pointwise_trace"] = {
        "mean": float(np.mean([r["pointwise_trace"] for r in records])),
        "mc_sem": float(np.std([r["pointwise_trace"] for r in records],
                               ddof=1) / np.sqrt(args.replicates))}
    summary["closure_max"] = float(np.max(
        [max(r["train"]["closure"], r["test"]["closure"],
             r["train"]["raw_closure"], r["test"]["raw_closure"])
         for r in records]))

    # the between/within ratio statistic in the E4 convention
    d_values = np.array([
        (np.log(r["train"]["B"] / r["test"]["B"])
         - np.log(r["train"]["raw_B"] / r["test"]["raw_B"])
         - (np.log(r["train"]["W"] / r["test"]["W"])
            - np.log(r["train"]["raw_W"] / r["test"]["raw_W"])))
        for r in records])
    tail = float((1 + int(np.sum(d_values >= D_REAL)))
                 / (args.replicates + 1))
    try:
        from scipy.stats import beta
        low = beta.ppf(0.025, int(np.sum(d_values >= D_REAL)), 
                       args.replicates - int(np.sum(d_values >= D_REAL)) + 1)
        high = beta.ppf(0.975, int(np.sum(d_values >= D_REAL)) + 1,
                        args.replicates - int(np.sum(d_values >= D_REAL)))
        binomial_interval = [float(low), float(high)]
    except Exception:
        binomial_interval = None

    report = {
        "schema": "h3a_b500_calibration_v1",
        "pre_launch_clarifications": {
            "covariance_gate_meaning": "raw_lag0_relative_frobenius = 1e-3 is "
                                       "an ANALYTIC covariance identity gate "
                                       "(applied to the generator's analytic "
                                       "covariance); it is not a threshold for "
                                       "a single finite ensemble's Frobenius "
                                       "error",
            "h3b_status": "HOLD: H3b requires the residual spectrum of "
                          "eps_t = X_t - m(b_t) with m fitted on the training "
                          "segment only, versioned and analytically checked; "
                          "not launched in this run",
            "dc_nyquist_moments": "the reported moments are those of the "
                                  "realised (post real-part) coefficients and "
                                  "the target is the same object; the interior "
                                  "ratio was 0.9949 and the Nyquist 1.0308 in "
                                  "G13.3",
            "predeclared_terminology": "prospectively frozen before this B=500 "
                                       "run; not an independent pre-registration "
                                       "made before the pilot inspection",
        },
        "frozen_versions": {
            "spectrum_sha256": hashlib.sha256(
                np.ascontiguousarray(spectrum).tobytes()).hexdigest(),
            "projector_sha256": hashlib.sha256(
                np.ascontiguousarray(projector).tobytes()).hexdigest(),
            "master_seed": args.master_seed,
            "replicates": args.replicates,
            "scorer": "E4 stratified equal-weight estimator, Bessel-scaled "
                      "within/between, strict same-end support",
            "projector_condition": float(condition),
        },
        "statistics": summary,
        "representation_scope": "Replayed B=500 calibration for the legacy 50x30 channel-major application only; retained as an independent method control. Canonical TDE-RICA and original 300-frame MAT interpretation are withheld pending identity audit; numeric results unchanged.",
        "D_statistic": {
            "definition": "log(r_occ,between/r_raw,between) - "
                      "log(r_occ,within/r_raw,within), exactly the frozen E4 "
                      "convention; the generator supplies both the raw 50-dim "
                      "and the projected occurrence statistics on the same "
                      "end frames",
            "mean": float(d_values.mean()),
            "sd": float(d_values.std(ddof=1)),
            "percentiles": {str(p): float(np.percentile(d_values, p))
                            for p in (2.5, 50.0, 97.5)},
            "D_real": D_REAL,
            "tail_count": int(np.sum(d_values >= D_REAL)),
            "p_hat_plus_one": tail,
            "binomial_ci95": binomial_interval,
        },
        "internal_calibration": {
            "analytic_tr_gamma0": 0.22115088038122097,
            "pointwise_mean": summary["pointwise_trace"]["mean"],
            "pointwise_mc_sem": summary["pointwise_trace"]["mc_sem"],
            "pointwise_difference_in_sem": float(
                (0.22115088038122097 - summary["pointwise_trace"]["mean"])
                / max(summary["pointwise_trace"]["mc_sem"], 1e-300)),
            "analytic_train_T": 0.197435,
            "analytic_train_W": 0.011295,
            "analytic_train_B": 0.186140,
            "train_T_difference_in_sem": float(
                (0.197435 - summary["train_T"]["mean"])
                / max(summary["train_T"]["mc_sem"], 1e-300)),
            "train_W_difference_in_sem": float(
                (0.011295 - summary["train_W"]["mean"])
                / max(summary["train_W"]["mc_sem"], 1e-300)),
            "train_B_difference_in_sem": float(
                (0.186140 - summary["train_B"]["mean"])
                / max(summary["train_B"]["mc_sem"], 1e-300)),
            "status_rule": "a persistent significant deviation must be reported "
                           "as an internal calibration failure and must not be "
                           "interpreted as a scientific effect",
        },
        "per_trajectory_manifest": [
            {"replicate": r["replicate"], "seed_entropy": r["seed_entropy"],
             "seed_spawn_key": r["seed_spawn_key"],
             "raw_series_sha256": r["raw_series_sha256"], "D": r["D"]}
            for r in records],
        "stage_seconds": STAGE,
        "total_seconds": time.time() - started,
    }
    scorer_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    np.savez(
        args.outdir / "h3a_b500_per_trajectory.npz",
        d_values=d_values,
        pointwise=np.array([r["pointwise_trace"] for r in records]),
        train_T=np.array([r["train"]["T"] for r in records]),
        train_W=np.array([r["train"]["W"] for r in records]),
        train_B=np.array([r["train"]["B"] for r in records]),
        train_raw_T=np.array([r["train"]["raw_T"] for r in records]),
        train_raw_W=np.array([r["train"]["raw_W"] for r in records]),
        train_raw_B=np.array([r["train"]["raw_B"] for r in records]),
        test_T=np.array([r["test"]["T"] for r in records]),
        test_W=np.array([r["test"]["W"] for r in records]),
        test_B=np.array([r["test"]["B"] for r in records]),
        test_raw_T=np.array([r["test"]["raw_T"] for r in records]),
        test_raw_W=np.array([r["test"]["raw_W"] for r in records]),
        test_raw_B=np.array([r["test"]["raw_B"] for r in records]),
        seed_entropy=np.array([r["seed_entropy"] for r in records]),
        spawn_key=np.array([r["seed_spawn_key"] for r in records]),
    )
    # third-party recomputation self-check from the archived arrays alone
    train_T = np.array([r["train"]["T"] for r in records])
    train_W = np.array([r["train"]["W"] for r in records])
    train_B = np.array([r["train"]["B"] for r in records])
    train_raw_T = np.array([r["train"]["raw_T"] for r in records])
    train_raw_W = np.array([r["train"]["raw_W"] for r in records])
    train_raw_B = np.array([r["train"]["raw_B"] for r in records])
    test_T = np.array([r["test"]["T"] for r in records])
    test_W = np.array([r["test"]["W"] for r in records])
    test_B = np.array([r["test"]["B"] for r in records])
    test_raw_T = np.array([r["test"]["raw_T"] for r in records])
    test_raw_W = np.array([r["test"]["raw_W"] for r in records])
    test_raw_B = np.array([r["test"]["raw_B"] for r in records])
    recomputed = (np.log(train_B / test_B) - np.log(train_raw_B / test_raw_B)
                  - (np.log(train_W / test_W)
                     - np.log(train_raw_W / test_raw_W)))
    per_trajectory_closure = np.maximum.reduce([
        np.abs(train_T - train_W - train_B),
        np.abs(train_raw_T - train_raw_W - train_raw_B),
        np.abs(test_T - test_W - test_B),
        np.abs(test_raw_T - test_raw_W - test_raw_B)])
    recomputation = {
        "scorer_sha256": scorer_sha,
        "max_abs_D_difference": float(np.abs(recomputed - d_values).max()),
        "max_per_trajectory_closure_residual": float(
            per_trajectory_closure.max()),
        "tail_count_recomputed": int(np.sum(recomputed >= D_REAL)),
        "p_hat_recomputed": float((1 + int(np.sum(recomputed >= D_REAL)))
                                  / (args.replicates + 1)),
        "archived_arrays": ["d_values", "pointwise", "train_T", "train_W",
                            "train_B", "train_raw_T", "train_raw_W",
                            "train_raw_B", "test_T", "test_W", "test_B",
                            "test_raw_T", "test_raw_W", "test_raw_B",
                            "seed_entropy", "spawn_key"],
        "note": "a third party can recompute D, the closure residuals and the "
                "tail probability from these arrays alone",
    }
    report["recomputation_self_check"] = recomputation
    (args.outdir / "h3a_b500_calibration.json").write_text(
        json.dumps(report, indent=2, default=str))

    print(f"stage seconds: {STAGE}")
    print("\nH3a B=500 statistics:")
    for key, value in summary.items():
        if isinstance(value, dict):
            print(f"  {key:16s} {value['mean']:.6f} +/- {value['mc_sem']:.6f}")
        else:
            print(f"  {key:16s} {value:.3e}")
    print("\nD statistic:")
    for key in ("mean", "sd", "D_real", "tail_count", "p_hat_plus_one",
                "binomial_ci95"):
        print(f"  {key:16s} {report['D_statistic'][key]}")
    print("\nInternal calibration (difference in MC SEM):")
    cal = report["internal_calibration"]
    for key in ("pointwise_difference_in_sem", "train_T_difference_in_sem",
                "train_W_difference_in_sem", "train_B_difference_in_sem"):
        print(f"  {key:32s} {cal[key]:+.2f}")
    print("\nRecomputation self-check:")
    for key, value in recomputation.items():
        print(f"  {key:38s} {value}")
    print(f"\nwrote {args.outdir}/h3a_b500_calibration.json")


if __name__ == "__main__":
    main()

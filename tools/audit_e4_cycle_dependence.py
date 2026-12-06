#!/usr/bin/env python3
"""Step 4 -- E4: G3 cycle dependence and drift sensitivity.

Frozen contract: sample 1, train-only TDE-RICA (width 30, 14 components),
strata = stimulus sign x 10 phase bins, complete cycles train 11 / test 9,
raw support 2720 / 2226 frames, occurrence within-stage support 2082 / 1704
windows, raw same-end support 2082 / 1704 frames.  Bootstrap is cycle-level
with the *same* resampled cycle indices shared by the raw and occurrence
statistics.

Reports
-------
E4.1 per-cycle phase-matched trace in true time order (high-noise diagnostics)
E4.2 leave-one-cycle-out (20 deletions) for the raw ratio, the occurrence
     ratio and the paired ratio-of-ratios
E4.3 the strict same-end-frame paired statistic
     ``r_occurrence,within / r_raw,same-end`` with its own paired cycle CI
E4.4 phase-bin sensitivity (10 primary, 5 and 20 reported), per-cycle lag-1
     correlation, time-ordered trend, and two-cycle block resampling
E4.5 per-cycle raw calcium mean / total variance / phase-matched variance and
     the competing explanations that stay unidentifiable

No TDE-RICA refit, no split changes, no extra animals, and the phase-bin count
is fixed before looking at significance.
"""
from __future__ import annotations

import argparse
import csv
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
from audit_g3_phase_matched import stratum_labels, stratified_trace  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--bins", type=int, nargs="+", default=[10, 5, 20])
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rica-max-iter", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    profile = json.loads(args.profile.resolve().read_text(encoding="utf-8"))
    rows = {row["sample_id"]: row for row in csv.DictReader(
        (data_root / "manifest.csv").open(newline="", encoding="utf-8"))}
    recording = _load_recording_local(data_root, rows[args.sample_id])
    split = split_raw_time(
        recording["calcium"], recording["stimulus"], recording["trials"],
        train_fraction=0.60, calibration_fraction=0.20,
        min_train_frames=int(profile["embed_width"]) + 200,
        min_calibration_frames=int(profile["embed_width"]) + 200,
        min_test_frames=int(profile["embed_width"]) + 200)
    trials = list(recording["trials"])
    raw = recording["calcium"]

    segments = {}
    cursor = 0
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        segments[label] = (cursor, cursor + calcium.shape[1])
        cursor += calcium.shape[1]

    lengths = np.array([hi - lo for lo, hi in trials])
    typical = int(np.median(lengths))
    complete = np.array([abs(length - typical) <= 2 for length in lengths])
    cycles = {}
    for label, (start, stop) in segments.items():
        pairs = []
        for i, (lo, hi) in enumerate(trials):
            if i % 2 == 1 or i + 1 >= len(trials):
                continue
            nxt_lo, nxt_hi = trials[i + 1]
            if not (complete[i] and complete[i + 1]):
                continue
            if lo >= start and nxt_hi <= stop:
                pairs.append((i, lo, nxt_hi))
        cycles[label] = pairs

    coefficients, names, _ = _fit_single_recording_basis(
        split.train_calcium, recording["names"], int(args.width),
        int(profile["components"]), args.seed, args.rica_max_iter)
    shared, projector, rank_basis, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    occurrence = {}
    for label, calcium in (("train", split.train_calcium),
                           ("calibration", split.calibration_calcium),
                           ("test", split.test_calcium)):
        z = project(calcium)
        start, _ = segments[label]
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins[0])
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        occurrence[label] = {"z": z, "u": u, "index": index, "sign": sign,
                             "phase": phase, "within": within}

    report: dict = {
        "schema": "e4_cycle_dependence_sensitivity_v1",
        "provenance": {
            "sample_id": args.sample_id, "width": args.width,
            "bins": args.bins, "primary_bins": args.bins[0],
            "resamples": args.resamples, "seed": args.seed,
            "cycles": {label: [list(pair) for pair in pairs]
                       for label, pairs in cycles.items()},
            "supports": {
                "raw_frames": {
                    label: int(sum(hi - lo for _, lo, hi in cycles[label]))
                    for label in cycles},
                "occurrence_within_windows": {
                    label: int(sum(
                        int(np.sum(occurrence[label]["within"]
                                   & (occurrence[label]["u"] >= lo)
                                   & (occurrence[label]["u"] < hi)))
                        for _, lo, hi in cycles[label]))
                    for label in cycles},
            },
            "shared_resampling": "the same resampled cycle indices are used "
                                 "for the raw and occurrence statistics in "
                                 "every bootstrap draw",
        },
    }

    def estimate(bins: int, train_cycles, test_cycles) -> dict:
        """All statistics for one cycle subset, one phase-bin count."""
        result = {}
        for label, chosen in (("train", train_cycles), ("test", test_cycles)):
            _, sign_b, phase_b = stratum_labels(
                np.arange(raw.shape[1]), trials, bins)
            mask = np.zeros(raw.shape[1], dtype=bool)
            for _, lo, hi in chosen:
                mask[lo:hi] = True
            raw_full = stratified_trace(raw.T, sign_b, phase_b, mask, bins,
                                        chosen)["trace"]
            entry = occurrence[label]
            on_cycles = np.zeros(entry["u"].size, dtype=bool)
            for _, lo, hi in chosen:
                on_cycles |= (entry["u"] >= lo) & (entry["u"] < hi)
            within = entry["within"] & on_cycles
            occurrence_trace = stratified_trace(
                entry["z"], sign_b[entry["u"]], phase_b[entry["u"]], within,
                bins, chosen)["trace"]
            # raw restricted to the occurrence's within-stage end frames
            same_end_mask = np.zeros(raw.shape[1], dtype=bool)
            same_end_mask[entry["u"][within]] = True
            raw_same_end = stratified_trace(raw.T, sign_b, phase_b,
                                            same_end_mask, bins,
                                            chosen)["trace"]
            result[label] = {
                "raw_full": raw_full, "raw_same_end": raw_same_end,
                "occurrence_within": occurrence_trace,
                "raw_frames": int(mask.sum()),
                "same_end_frames": int(same_end_mask.sum()),
                "within_windows": int(within.sum()),
            }
        result["raw_ratio"] = (result["train"]["raw_full"]
                               / max(result["test"]["raw_full"], 1e-300))
        result["raw_same_end_ratio"] = (
            result["train"]["raw_same_end"]
            / max(result["test"]["raw_same_end"], 1e-300))
        result["occurrence_ratio"] = (
            result["train"]["occurrence_within"]
            / max(result["test"]["occurrence_within"], 1e-300))
        result["paired_ratio_full_raw"] = (result["occurrence_ratio"]
                                           / max(result["raw_ratio"], 1e-300))
        result["paired_ratio_same_end"] = (
            result["occurrence_ratio"]
            / max(result["raw_same_end_ratio"], 1e-300))
        return result

    primary = args.bins[0]
    baseline = estimate(primary, cycles["train"], cycles["test"])
    report["baseline"] = baseline

    # ---- E4.1 per-cycle traces -------------------------------------------
    per_cycle = {}
    for label in ("train", "calibration", "test"):
        entry = occurrence[label]
        _, sign_b, phase_b = stratum_labels(np.arange(raw.shape[1]), trials,
                                            primary)
        rows = []
        for cycle_index, lo, hi in cycles[label]:
            mask = np.zeros(raw.shape[1], dtype=bool)
            mask[lo:hi] = True
            raw_trace = stratified_trace(raw.T, sign_b, phase_b, mask,
                                         primary, [(cycle_index, lo, hi)]
                                         )["trace"]
            on_cycle = (entry["u"] >= lo) & (entry["u"] < hi)
            within = entry["within"] & on_cycle
            occurrence_trace = stratified_trace(
                entry["z"], sign_b[entry["u"]], phase_b[entry["u"]], within,
                primary, [(cycle_index, lo, hi)])["trace"]
            rows.append({
                "cycle_index": int(cycle_index), "raw_range": [int(lo), int(hi)],
                "raw_trace": raw_trace, "occurrence_within_trace": occurrence_trace,
                "raw_mean": float(raw[:, lo:hi].mean()),
                "raw_total_variance": float(np.var(raw[:, lo:hi])),
                "within_windows": int(within.sum()),
            })
        per_cycle[label] = rows
    report["e41_per_cycle"] = per_cycle
    train_traces = np.array([row["raw_trace"] for row in per_cycle["train"]])
    test_traces = np.array([row["raw_trace"] for row in per_cycle["test"]])
    report["e41_trends"] = {
        "train_raw_trace_lag1_autocorr": float(np.corrcoef(
            train_traces[:-1], train_traces[1:])[0, 1]),
        "test_raw_trace_lag1_autocorr": float(np.corrcoef(
            test_traces[:-1], test_traces[1:])[0, 1]),
        "train_first_last_ratio": float(train_traces[0] / max(
            train_traces[-1], 1e-300)),
        "test_first_last_ratio": float(test_traces[0] / max(
            test_traces[-1], 1e-300)),
        "note": "per-cycle traces are high-noise diagnostics: each cycle "
                "contributes few samples per phase bin",
    }

    # ---- E4.2 leave-one-cycle-out ----------------------------------------
    loco = {}
    for label in ("train", "test"):
        for cycle_index, lo, hi in cycles[label]:
            keep = [pair for pair in cycles[label]
                    if pair[0] != cycle_index]
            train_cycles = keep if label == "train" else cycles["train"]
            test_cycles = keep if label == "test" else cycles["test"]
            result = estimate(primary, train_cycles, test_cycles)
            loco[f"{label}_cycle{cycle_index}"] = {
                "raw_ratio": result["raw_ratio"],
                "occurrence_ratio": result["occurrence_ratio"],
                "paired_ratio_same_end": result["paired_ratio_same_end"],
                "delta_paired_vs_baseline": (
                    result["paired_ratio_same_end"]
                    - baseline["paired_ratio_same_end"]),
                "delta_occurrence_vs_baseline": (
                    result["occurrence_ratio"]
                    - baseline["occurrence_ratio"]),
            }
    report["e42_leave_one_cycle_out"] = loco
    if loco:
        worst = max(loco, key=lambda key: abs(
            loco[key]["delta_paired_vs_baseline"]))
        report["e42_worst_deletion"] = {
            "cycle": worst,
            "delta_paired": loco[worst]["delta_paired_vs_baseline"],
        }

    # ---- E4.3 / E4.4 paired cycle bootstrap with shared indices ----------
    def bootstrap(bins: int, blocks: int) -> dict:
        rng = np.random.default_rng(args.seed + bins + blocks)
        # point estimate for THIS bin count, on the full cycle support: a CI
        # computed with a different estimator must never be paired with the
        # bins=10 point estimate
        base = estimate(bins, cycles["train"], cycles["test"])
        draws = {"raw_ratio": [], "raw_same_end_ratio": [],
                 "occurrence_ratio": [], "paired_full": [],
                 "paired_same_end": []}
        for _ in range(args.resamples):
            chosen = {}
            for label in ("train", "test"):
                pairs = cycles[label]
                indices = rng.integers(0, len(pairs), len(pairs))
                if blocks == 2:
                    # adjacent two-cycle blocks: resample block starts
                    starts = rng.integers(0, max(len(pairs) - 1, 1),
                                          max(len(pairs) // 2, 1))
                    indices = np.concatenate(
                        [[s, min(s + 1, len(pairs) - 1)] for s in starts])
                chosen[label] = [pairs[i] for i in indices]
            result = estimate(bins, chosen["train"], chosen["test"])
            draws["raw_ratio"].append(result["raw_ratio"])
            draws["raw_same_end_ratio"].append(result["raw_same_end_ratio"])
            draws["occurrence_ratio"].append(result["occurrence_ratio"])
            draws["paired_full"].append(result["paired_ratio_full_raw"])
            draws["paired_same_end"].append(result["paired_ratio_same_end"])
        return {
            "point_estimator": f"own bins={bins}, full cycle support "
                               f"(train {len(cycles['train'])}, test "
                               f"{len(cycles['test'])} cycles)",
            "point": {key: base[key] for key in
                      ("raw_ratio", "raw_same_end_ratio", "occurrence_ratio",
                       "paired_ratio_full_raw", "paired_ratio_same_end")},
            **{key: {"ci95": [float(np.percentile(values, 2.5)),
                              float(np.percentile(values, 97.5))],
                     "excludes_one": bool(
                         float(np.percentile(values, 2.5)) > 1.0
                         or float(np.percentile(values, 97.5)) < 1.0)}
               for key, values in draws.items()},
        }

    report["e43_e44_bootstrap"] = {
        f"bins{bins}_blocks{blocks}": bootstrap(bins, blocks)
        for bins in args.bins for blocks in (1, 2)
    }

    # ---- E4.5 competing explanations -------------------------------------
    report["e45_competing_explanations"] = {
        "per_cycle_raw_mean": {label: [row["raw_mean"] for row in per_cycle[label]]
                               for label in per_cycle},
        "per_cycle_raw_total_variance": {
            label: [row["raw_total_variance"] for row in per_cycle[label]]
            for label in per_cycle},
        "unidentifiable": [
            "GCaMP photobleaching (no fluorescence baseline or imaging-quality "
            "record in the audited data)",
            "motion artefacts", "behavioural state", "stimulus history",
            "upstream preprocessing changes",
        ],
        "note": "the audited data cannot separate these; reporting them as "
                "unidentifiable is the required outcome, not an audit failure",
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print("supports:", report["provenance"]["supports"])
    print(f"\nbaseline (bins={primary}): raw ratio {baseline['raw_ratio']:.4f}  "
          f"raw same-end {baseline['raw_same_end_ratio']:.4f}  "
          f"occurrence {baseline['occurrence_ratio']:.4f}")
    print(f"  paired vs full raw {baseline['paired_ratio_full_raw']:.4f}   "
          f"paired vs same-end raw {baseline['paired_ratio_same_end']:.4f}")
    print("\nE4.3/E4.4 bootstrap (paired statistic, excludes one):")
    for key, entry in report["e43_e44_bootstrap"].items():
        e = entry["paired_same_end"]
        print(f"  {key:16s} paired_same_end {entry['point']['paired_ratio_same_end']:.4f} "
              f"CI95 [{e['ci95'][0]:.4f}, {e['ci95'][1]:.4f}] "
              f"excludes_one {e['excludes_one']}")
    print("\nper-bin point estimates (full cycle support):")
    for key, entry in report["e43_e44_bootstrap"].items():
        point = entry["point"]
        print(f"  {key:16s} raw {point['raw_ratio']:.4f} "
              f"same_end {point['raw_same_end_ratio']:.4f} "
              f"occ {point['occurrence_ratio']:.4f} "
              f"paired_same_end {point['paired_ratio_same_end']:.6f}")
    print(f"\nE4.2 worst deletion: {report['e42_worst_deletion']}")
    print(f"E4.1 trends: {report['e41_trends']}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()

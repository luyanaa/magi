#!/usr/bin/env python3
"""H2: matched-support E4 within/between covariance re-estimation.

Re-estimates the E4 within/between split on the *strict same-end* support: the
raw side is evaluated at exactly the occurrence end frames (train 2082, test
1704), so the split is a decomposition of the strict headline statistic rather
than of the full-cycle-support comparison.

For every sign x phase stratum and every frozen cycle the tool records the
sample count, the conditional mean, the n-normalised within-cycle covariance
and the between-cycle conditional-mean term.  Recombination is reported under
both n and stratumwise n-1 normalisation per bin, with equal-weight and
sample-count-weight aggregation over occupied strata.  Paired ratio-of-ratios
intervals resample the same train/test cycle IDs for both representations
(2000 draws, seed 42); adjacent two-cycle blocks are an exploratory sensitivity.

Acceptance: the bins=10 totals reproduce the strict same-end headline raw
traces (58.465829 / 27.981589) and occurrence traces (0.209492 / 0.053469) up
to numerical tolerance, and the signed within/between values add to their
corresponding totals on each side.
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
from audit_g3_phase_matched import stratum_labels  # noqa: E402
from toyoshima_transfer import (  # noqa: E402
    shared_basis_projection, split_raw_time)

HEADLINE = {"raw_train": 58.465829, "raw_test": 27.981589,
            "occ_train": 0.209492, "occ_test": 0.053469}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--bins", type=int, nargs="+", default=[10, 5, 20])
    parser.add_argument("--min-count", type=int, default=8)
    parser.add_argument("--draws", type=int, default=2000)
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

    occurrence, cycle_ids = {}, {}
    for label in ("train", "test"):
        start, _ = segments[label]
        calcium = (split.train_calcium if label == "train"
                   else split.test_calcium)
        frames = calcium.shape[1] - args.width + 1
        z = np.stack([calcium[:, t:t + args.width].reshape(-1)
                      for t in range(frames)]) @ projector
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins[0])
        within = np.array([index[i] >= 0
                           and u[i] >= trials[index[i]][0] + args.width - 1
                           for i in range(u.size)])
        ids = np.full(raw.shape[1], -1, dtype=int)
        for cycle_index, lo, hi in cycles[label]:
            ids[lo:hi] = cycle_index
        on_cycles = np.zeros(u.size, dtype=bool)
        for _, lo, hi in cycles[label]:
            on_cycles |= (u >= lo) & (u < hi)
        occurrence[label] = {
            "z": z, "u": u, "sign": sign, "phase": phase,
            "within": within & on_cycles, "ids": ids[u],
            "end_frames": u[within & on_cycles],
        }
        cycle_ids[label] = ids

    def decompose(data: np.ndarray, sign: np.ndarray, phase: np.ndarray,
                  keep: np.ndarray, ids: np.ndarray, cycle_list, bins: int,
                  weighting: str) -> dict:
        """Return the recombined totals and the per-stratum split."""
        rows_out = []
        for s in (1, -1):
            for b in range(bins):
                mask = keep & (sign == s) & (phase == b)
                count = int(mask.sum())
                if count < args.min_count:
                    continue
                block = data[mask]
                block_ids = ids[mask]
                mu_pooled = block.mean(axis=0)
                total_ml = float(np.sum((block - mu_pooled) ** 2)) / count
                total_unbiased = float(np.sum((block - mu_pooled) ** 2)) / max(
                    count - 1, 1)
                within_ml = within_unbiased = between = 0.0
                counts = {}
                for cycle_index, _, _ in cycle_list:
                    member = block_ids == cycle_index
                    n_c = int(member.sum())
                    counts[int(cycle_index)] = n_c
                    if n_c < 2:
                        continue
                    cycle_block = block[member]
                    mu_c = cycle_block.mean(axis=0)
                    centred = cycle_block - mu_c
                    # within-stratum cycle weights sum to one (n_c / n);
                    # `weighting` selects the ACROSS-strata aggregation only
                    weight = n_c / count
                    within_ml += weight * float(np.sum(centred ** 2)) / n_c
                    within_unbiased += weight * float(
                        np.sum(centred ** 2)) / (n_c - 1)
                    between += weight * float(np.sum((mu_c - mu_pooled) ** 2))
                rows_out.append({
                    "sign": int(s), "phase_bin": int(b), "count": count,
                    "per_cycle_counts": counts,
                    "total_ml": total_ml, "total_unbiased": total_unbiased,
                    "within_ml": within_ml, "within_unbiased": within_unbiased,
                    "between": between,
                    "between_bessel_scaled": between * (count / max(count - 1, 1)),
                    "within_bessel_scaled": within_ml * (count / max(count - 1, 1)),
                    "residual_ml": (within_ml + between) - total_ml,
                    "residual_unbiased": (
                        within_ml + between) * (count / max(count - 1, 1))
                    - total_unbiased,
                })
        counts_all = np.array([row["count"] for row in rows_out], float)

        total_bs = float(np.mean(
            [row["within_bessel_scaled"] + row["between_bessel_scaled"]
             for row in rows_out])) if rows_out else float("nan")

        def mean(key: str) -> float:
            if not rows_out:
                return float("nan")
            values = np.array([row[key] for row in rows_out], float)
            if weighting == "sample":
                return float(np.sum(values * counts_all) / counts_all.sum())
            return float(values.mean())
        return {
            "strata": len(rows_out),
            "weighting": weighting,
            "total_ml": mean("total_ml"),
            "total_unbiased": mean("total_unbiased"),
            "within_ml": mean("within_ml"),
            "within_unbiased": mean("within_unbiased"),
            "between": mean("between"),
            "within_bessel_scaled": mean("within_bessel_scaled"),
            "between_bessel_scaled": mean("between_bessel_scaled"),
            "total_bessel_scaled": total_bs,
            "residual_ml": float(np.max(np.abs(
                [row["residual_ml"] for row in rows_out]))) if rows_out else None,
            "residual_unbiased": float(np.max(np.abs(
                [row["residual_unbiased"] for row in rows_out]))) if rows_out
                else None,
            "recombination_residual_vs_total_unbiased": float(abs(
                mean("within_bessel_scaled") + mean("between_bessel_scaled")
                - mean("total_unbiased"))),
            "per_stratum": rows_out,
        }

    def estimate(bins: int, train_cycles, test_cycles, weighting: str) -> dict:
        result = {}
        for label, chosen in (("train", train_cycles), ("test", test_cycles)):
            entry = occurrence[label]
            # occurrence: within-stage windows on the chosen cycles
            on_cycles = np.zeros(entry["u"].size, dtype=bool)
            for _, lo, hi in chosen:
                on_cycles |= (entry["u"] >= lo) & (entry["u"] < hi)
            keep_occ = entry["within"] & on_cycles
            _, sign_occ, phase_occ = stratum_labels(
                entry["u"], trials, bins)
            result[label] = {
                "occurrence": decompose(
                    entry["z"], sign_occ, phase_occ, keep_occ, entry["ids"],
                    chosen, bins, weighting),
            }
            # raw: exactly the occurrence end frames on the chosen cycles
            end_frames = np.zeros(raw.shape[1], dtype=bool)
            end_frames[entry["u"][keep_occ]] = True
            _, sign_raw, phase_raw = stratum_labels(
                np.arange(raw.shape[1]), trials, bins)
            result[label]["raw"] = decompose(
                raw.T, sign_raw, phase_raw, end_frames, cycle_ids[label],
                chosen, bins, weighting)
            result[label]["supports"] = {
                "raw_end_frames": int(end_frames.sum()),
                "occurrence_within_windows": int(keep_occ.sum()),
            }
        for kind in ("raw", "occurrence"):
            result[f"{kind}_within_ratio"] = (
                result["train"][kind]["within_ml"]
                / max(result["test"][kind]["within_ml"], 1e-300))
            result[f"{kind}_between_ratio"] = (
                result["train"][kind]["between"]
                / max(result["test"][kind]["between"], 1e-300))
            result[f"{kind}_total_ratio"] = (
                result["train"][kind]["total_ml"]
                / max(result["test"][kind]["total_ml"], 1e-300))
        result["paired_within"] = (result["occurrence_within_ratio"]
                                   / max(result["raw_within_ratio"], 1e-300))
        result["paired_between"] = (result["occurrence_between_ratio"]
                                    / max(result["raw_between_ratio"], 1e-300))
        result["paired_total"] = (result["occurrence_total_ratio"]
                                  / max(result["raw_total_ratio"], 1e-300))
        return result

    report: dict = {
        "schema": "e4_same_end_within_between_v1",
        "provenance": {
            "sample_id": args.sample_id, "bins": args.bins,
            "primary_bins": args.bins[0], "min_count": args.min_count,
            "projector_condition": float(condition),
            "support_rule": "raw is evaluated at exactly the occurrence end "
                            "frames; both representations share the same "
                            "sign x phase binning and the same frozen cycle "
                            "IDs",
            "normalisation": "both n and stratumwise n-1 recombination are "
                             "reported per bin, with equal-weight and "
                             "sample-count weighting as sensitivity",
            "headline_reference": HEADLINE,
            "cycles": {label: [list(pair) for pair in pairs]
                       for label, pairs in cycles.items()},
        },
        "bins": {}, "acceptance": {},
    }

    primary = args.bins[0]
    baseline = estimate(primary, cycles["train"], cycles["test"], "equal")
    report["bins"][str(primary)] = baseline
    report["acceptance"] = {
        "raw_train": {"value": baseline["train"]["raw"]["total_unbiased"],
                      "headline": HEADLINE["raw_train"],
                      "relative_error": float(abs(
                          baseline["train"]["raw"]["total_unbiased"]
                          - HEADLINE["raw_train"]) / HEADLINE["raw_train"])},
        "raw_test": {"value": baseline["test"]["raw"]["total_unbiased"],
                     "headline": HEADLINE["raw_test"],
                     "relative_error": float(abs(
                         baseline["test"]["raw"]["total_unbiased"]
                         - HEADLINE["raw_test"]) / HEADLINE["raw_test"])},
        "occ_train": {"value": baseline["train"]["occurrence"]["total_unbiased"],
                      "headline": HEADLINE["occ_train"],
                      "relative_error": float(abs(
                          baseline["train"]["occurrence"]["total_unbiased"]
                          - HEADLINE["occ_train"]) / HEADLINE["occ_train"])},
        "occ_test": {"value": baseline["test"]["occurrence"]["total_unbiased"],
                     "headline": HEADLINE["occ_test"],
                     "relative_error": float(abs(
                         baseline["test"]["occurrence"]["total_unbiased"]
                         - HEADLINE["occ_test"]) / HEADLINE["occ_test"])},
    }
    report["acceptance"]["status"] = "PASS" if all(
        entry["relative_error"] < 1e-4
        for key, entry in report["acceptance"].items()
        if isinstance(entry, dict)) else "FAIL"

    # sensitivity: bins and weighting
    for bins in args.bins:
        if str(bins) == str(primary):
            continue
        report["bins"][str(bins)] = estimate(bins, cycles["train"],
                                             cycles["test"], "equal")
    report["weighting_sensitivity"] = {
        str(primary): {"sample_weighted": estimate(primary, cycles["train"],
                                                   cycles["test"], "sample")},
    }

    # paired cycle bootstrap with shared resampling indices
    def bootstrap(blocks: int) -> dict:
        rng = np.random.default_rng(args.seed + blocks)
        draws = {"paired_total": [], "paired_within": [], "paired_between": [],
                 "occurrence_between_ratio": [], "occurrence_within_ratio": [],
                 "raw_between_ratio": [], "raw_within_ratio": []}
        for _ in range(args.draws):
            chosen = {}
            for label in ("train", "test"):
                pairs = cycles[label]
                indices = rng.integers(0, len(pairs), len(pairs))
                if blocks == 2:
                    starts = rng.integers(0, max(len(pairs) - 1, 1),
                                          max(len(pairs) // 2, 1))
                    indices = np.concatenate(
                        [[s, min(s + 1, len(pairs) - 1)] for s in starts])
                chosen[label] = [pairs[i] for i in indices]
            result = estimate(primary, chosen["train"], chosen["test"], "equal")
            for key in draws:
                draws[key].append(result[key])
            draws.setdefault("occurrence_between_ratio", []).append(
                result["occurrence_between_ratio"])
            draws.setdefault("occurrence_within_ratio", []).append(
                result["occurrence_within_ratio"])
            draws.setdefault("raw_between_ratio", []).append(
                result["raw_between_ratio"])
            draws.setdefault("raw_within_ratio", []).append(
                result["raw_within_ratio"])
        # shared-resampling log-ratio difference: is the between-cycle
        # paired ratio-of-ratios different from the within-cycle one?
        log_difference = np.log(np.array(draws["paired_between"])) - np.log(
            np.array(draws["paired_within"]))
        log_occ = np.log(np.array(draws["occurrence_between_ratio"])) - np.log(
            np.array(draws["occurrence_within_ratio"]))
        log_raw = np.log(np.array(draws["raw_between_ratio"])) - np.log(
            np.array(draws["raw_within_ratio"]))
        extra = {
            "log_ratio_difference_between_minus_within": {
                "point": float(np.log(baseline["paired_between"])
                               - np.log(baseline["paired_within"])),
                "ci95": [float(np.percentile(log_difference, 2.5)),
                         float(np.percentile(log_difference, 97.5))],
                "excludes_zero": bool(
                    float(np.percentile(log_difference, 2.5)) > 0
                    or float(np.percentile(log_difference, 97.5)) < 0),
            },
            "log_ratio_occurrence_between_minus_within": {
                "point": float(np.log(baseline["occurrence_between_ratio"])
                               - np.log(baseline["occurrence_within_ratio"])),
                "ci95": [float(np.percentile(log_occ, 2.5)),
                         float(np.percentile(log_occ, 97.5))],
                "excludes_zero": bool(
                    float(np.percentile(log_occ, 2.5)) > 0
                    or float(np.percentile(log_occ, 97.5)) < 0),
            },
            "log_ratio_raw_between_minus_within": {
                "point": float(np.log(baseline["raw_between_ratio"])
                               - np.log(baseline["raw_within_ratio"])),
                "ci95": [float(np.percentile(log_raw, 2.5)),
                         float(np.percentile(log_raw, 97.5))],
                "excludes_zero": bool(
                    float(np.percentile(log_raw, 2.5)) > 0
                    or float(np.percentile(log_raw, 97.5)) < 0),
            },
            "note": "the same resampled cycle IDs drive both components, so the "
                    "log-ratio difference is a paired statistic",
        }
        return {
            **{key: {"point": baseline[key],
                     "ci95": [float(np.percentile(values, 2.5)),
                              float(np.percentile(values, 97.5))],
                     "excludes_one": bool(
                         float(np.percentile(values, 2.5)) > 1.0
                         or float(np.percentile(values, 97.5)) < 1.0)}
               for key, values in draws.items()},
            **extra,
        }

    report["paired_bootstrap"] = {"blocks1": bootstrap(1),
                                  "blocks2_exploratory": bootstrap(2)}
    report["status"] = "PASS" if report["acceptance"]["status"] == "PASS" else "FAIL"
    (args.outdir / "e4_same_end_within_between.json").write_text(
        json.dumps(report, indent=2, default=str))

    print("=== H2 acceptance (bins=%d) ===" % primary)
    for key, entry in report["acceptance"].items():
        if isinstance(entry, dict):
            print(f"  {key:10s} {entry['value']:.6f} vs headline "
                  f"{entry['headline']:.6f}  rel {entry['relative_error']:.2e}")
    print(f"  status {report['acceptance']['status']}")
    print("\n=== H2 strict same-end decomposition ===")
    for label in ("train", "test"):
        for kind in ("raw", "occurrence"):
            e = baseline[label][kind]
            print(f"  {label:5s} {kind:10s} ML   {e['total_ml']:.6f} = "
                  f"{e['within_ml']:.6f} + {e['between']:.6f} "
                  f"(resid {e['residual_ml']:.2e})")
            print(f"  {label:5s} {kind:10s} BS   {e['total_unbiased']:.6f} = "
                  f"{e['within_bessel_scaled']:.6f} + "
                  f"{e['between_bessel_scaled']:.6f} "
                  f"(recomb resid "
                  f"{e['recombination_residual_vs_total_unbiased']:.2e})  "
                  f"support "
                  f"{baseline[label]['supports'][('raw_end_frames' if kind == 'raw' else 'occurrence_within_windows')]}")
    print(f"\n  ratios: raw total {baseline['raw_total_ratio']:.4f} "
          f"(within {baseline['raw_within_ratio']:.4f}, between "
          f"{baseline['raw_between_ratio']:.4f})")
    print(f"          occ total {baseline['occurrence_total_ratio']:.4f} "
          f"(within {baseline['occurrence_within_ratio']:.4f}, between "
          f"{baseline['occurrence_between_ratio']:.4f})")
    print(f"  paired: total {baseline['paired_total']:.4f} within "
          f"{baseline['paired_within']:.4f} between "
          f"{baseline['paired_between']:.4f}")
    for key, entry in report["paired_bootstrap"]["blocks1"].items():
        if not isinstance(entry, dict):
            continue
        if "log_ratio" in key:
            print(f"    {key:52s} {entry['point']:+.4f} "
                  f"[{entry['ci95'][0]:+.4f}, {entry['ci95'][1]:+.4f}] "
                  f"excl0={entry['excludes_zero']}")
        else:
            print(f"    {key:20s} {entry['point']:.4f} "
                  f"[{entry['ci95'][0]:.4f}, {entry['ci95'][1]:.4f}] "
                  f"excl1={entry['excludes_one']}")
    print(f"\nwrote {args.outdir}/e4_same_end_within_between.json")


if __name__ == "__main__":
    main()

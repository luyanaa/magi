#!/usr/bin/env python3
"""E4 supplement: exact within-cycle / between-cycle covariance decomposition.

For every stimulus stratum ``b`` (sign x phase bin, bins = 10) the pooled
trace covariance is split with the law of total covariance using *exactly*
the weights and denominators of the frozen stratified estimator:

    tr Cov(Z | b) = sum_c (n_c / n) tr Cov_ML(Z | b, c)
                    + sum_c (n_c / n) || mu_{b,c} - mu_b ||^2

The first term is the within-cycle variation, the second the between-cycle
mean shift.  Per-cycle covariances use the maximum-likelihood denominator
``n_c`` so the identity holds exactly; the unbiased variant (``n_c - 1``) is
reported as a sensitivity.  Strata are averaged with the same equal weights
used by ``stratified_trace``, and strata with fewer than 8 samples are
dropped exactly as in the frozen estimator.

Deliverable: ``e4_covariance_decomposition.json`` (raw and occurrence,
train and test), including the per-stratum shares and the exact identity
residual.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--profile", type=Path, default=(
        ROOT / "configs" / "data" / "c_elegans_toyoshima_fixed_basis.json"))
    parser.add_argument("--sample-id", default="toyoshima_salt__1")
    parser.add_argument("--width", type=int, default=30)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--min-count", type=int, default=8)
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
    shared, projector, _, condition, _ = shared_basis_projection(
        coefficients, names, (recording["names"],))

    def project(calcium: np.ndarray) -> np.ndarray:
        frames = calcium.shape[1] - args.width + 1
        windows = np.stack([
            calcium[:, t:t + args.width].reshape(-1) for t in range(frames)])
        return windows @ projector

    occurrence = {}
    for label, calcium in (("train", split.train_calcium),
                           ("test", split.test_calcium)):
        z = project(calcium)
        start, _ = segments[label]
        u = np.arange(start + args.width - 1,
                      start + args.width - 1 + z.shape[0])
        index, sign, phase = stratum_labels(u, trials, args.bins)
        within = np.array([
            index[i] >= 0 and u[i] >= trials[index[i]][0] + args.width - 1
            for i in range(u.size)])
        occurrence[label] = {"z": z, "u": u, "sign": sign, "phase": phase,
                             "within": within}

    # cycle membership: build an explicit cycle-id array over frame indices
    def decompose_stratum(data: np.ndarray, sign: np.ndarray, phase: np.ndarray,
                          keep: np.ndarray, cycle_ids: np.ndarray,
                          cycle_list) -> list:
        out = []
        for s in (1, -1):
            for b in range(args.bins):
                stratum_mask = keep & (sign == s) & (phase == b)
                count = int(stratum_mask.sum())
                if count < args.min_count:
                    continue
                block = data[stratum_mask]
                ids = cycle_ids[stratum_mask]
                mu_pooled = block.mean(axis=0)
                pooled_trace = float(np.sum((block - mu_pooled) ** 2)
                                     / max(count - 1, 1))
                within_ml = between = within_unbiased = 0.0
                counts = {}
                for cycle_index, _, _ in cycle_list:
                    member = ids == cycle_index
                    n_c = int(member.sum())
                    counts[cycle_index] = n_c
                    if n_c < 2:
                        continue
                    cycle_block = block[member]
                    mu_c = cycle_block.mean(axis=0)
                    centred = cycle_block - mu_c
                    weight = n_c / count
                    within_ml += weight * float(np.sum(centred ** 2) / n_c)
                    within_unbiased += weight * float(
                        np.sum(centred ** 2) / (n_c - 1))
                    between += weight * float(np.sum((mu_c - mu_pooled) ** 2))
                total = within_ml + between
                bessel = count / max(count - 1, 1)
                out.append({
                    "sign": int(s), "phase_bin": int(b), "count": count,
                    "per_cycle_counts": counts,
                    "bessel_factor_n_over_n_minus_1": bessel,
                    # frozen estimator normalisation (denominator n-1)
                    "pooled_trace_unbiased": pooled_trace,
                    # ML normalisation (denominator n); the exact identity
                    # within_ml + between = pooled_ml holds in THIS column
                    "pooled_trace_ml": float(
                        np.sum((block - mu_pooled) ** 2)) / count,
                    "within_cycle_trace_ml": within_ml,
                    "within_cycle_trace_unbiased": within_unbiased,
                    "between_cycle_trace_ml": between,
                    "between_cycle_trace_unbiased_scaled": between * bessel,
                    "identity_residual_ml": total - (
                        float(np.sum((block - mu_pooled) ** 2)) / count),
                    "identity_residual_vs_unbiased": (
                        total * bessel - pooled_trace),
                    "between_share_ml": between / max(total, 1e-300),
                })
        return out

    def summarise(per_stratum: list) -> dict:
        if not per_stratum:
            return {}
        pooled_unbiased = float(np.mean([row["pooled_trace_unbiased"]
                                         for row in per_stratum]))
        pooled_ml = float(np.mean([row["pooled_trace_ml"]
                                   for row in per_stratum]))
        within_ml = float(np.mean([row["within_cycle_trace_ml"]
                                   for row in per_stratum]))
        within_unbiased = float(np.mean([row["within_cycle_trace_unbiased"]
                                         for row in per_stratum]))
        between_ml = float(np.mean([row["between_cycle_trace_ml"]
                                    for row in per_stratum]))
        between_unbiased = float(np.mean(
            [row["between_cycle_trace_unbiased_scaled"] for row in per_stratum]))
        within_bessel = float(np.mean(
            [row["within_cycle_trace_ml"]
             * row["bessel_factor_n_over_n_minus_1"] for row in per_stratum]))
        bessel = float(np.mean([row["bessel_factor_n_over_n_minus_1"]
                                for row in per_stratum]))
        return {
            "strata": len(per_stratum),
            # frozen estimator (denominator n-1 per stratum) -- this is the
            # number the E4 main table reports
            "pooled_trace_unbiased_equal_weight": pooled_unbiased,
            # ML normalisation (denominator n) -- the exact-identity column
            "pooled_trace_ml_equal_weight": pooled_ml,
            "within_cycle_trace_ml_equal_weight": within_ml,
            "between_cycle_trace_ml_equal_weight": between_ml,
            "within_cycle_trace_unbiased_equal_weight": within_unbiased,
            "bessel_factor_mean": bessel,
            # Bessel-rescaled split: this is the split of the FROZEN pooled
            # statistic, term by term
            "within_cycle_trace_bessel_scaled": within_bessel,
            "between_cycle_trace_bessel_scaled": between_unbiased,
            "between_share_bessel_scaled": between_unbiased / max(
                within_bessel + between_unbiased, 1e-300),
            "between_share_ml": between_ml / max(within_ml + between_ml, 1e-300),
            "between_share_median_over_strata": float(np.median(
                [row["between_share_ml"] for row in per_stratum])),
            "max_abs_identity_residual_ml": float(np.max(np.abs(
                [row["identity_residual_ml"] for row in per_stratum]))),
            "max_abs_identity_residual_vs_unbiased": float(np.max(np.abs(
                [row["identity_residual_vs_unbiased"] for row in per_stratum]))),
        }

    report: dict = {
        "schema": "e4_covariance_decomposition_v1",
        "provenance": {
            "sample_id": args.sample_id, "bins": args.bins,
            "min_count": args.min_count, "width": args.width,
            "projector_condition": float(condition),
            "estimator": "equal-weight-over-strata mean of the exact "
                         "law-of-total-covariance split; per-cycle "
                         "covariances use the ML denominator n_c so the "
                         "identity is exact; the unbiased n_c-1 variant is a "
                         "sensitivity",
            "decomposition": "tr Cov(Z|b) = sum_c (n_c/n) tr Cov_ML(Z|b,c) "
                             "+ sum_c (n_c/n) ||mu_{b,c} - mu_b||^2",
        },
        "segments": {},
    }

    for label in ("train", "test"):
        cycle_ids = np.full(raw.shape[1], -1, dtype=int)
        for cycle_index, lo, hi in cycles[label]:
            cycle_ids[lo:hi] = cycle_index
        entry = occurrence[label]
        occ_cycle_ids = cycle_ids[entry["u"]]
        sign_b, phase_b = entry["sign"], entry["phase"]
        raw_sign, raw_phase = stratum_labels(np.arange(raw.shape[1]), trials,
                                             args.bins)[1:]
        raw_mask = np.zeros(raw.shape[1], dtype=bool)
        on_cycles = np.zeros(entry["u"].size, dtype=bool)
        for _, lo, hi in cycles[label]:
            raw_mask[lo:hi] = True
            on_cycles |= (entry["u"] >= lo) & (entry["u"] < hi)
        report["segments"][label] = {
            "raw": summarise(decompose_stratum(raw.T, raw_sign, raw_phase,
                                               raw_mask, cycle_ids,
                                               cycles[label])),
            "occurrence": summarise(decompose_stratum(
                entry["z"], sign_b, phase_b,
                entry["within"] & on_cycles, occ_cycle_ids, cycles[label])),
        }
        report["segments"][label]["support_check"] = {
            "raw_frames_in_cycles": int(raw_mask.sum()),
            "occurrence_within_in_cycles": int(
                (entry["within"] & on_cycles).sum()),
        }
        print(f"{label}:")
        for kind in ("raw", "occurrence"):
            s = report["segments"][label][kind]
            print(f"  {kind:10s} frozen pooled (n-1) "
                  f"{s['pooled_trace_unbiased_equal_weight']:.5f} | "
                  f"ML pooled {s['pooled_trace_ml_equal_weight']:.5f} = within "
                  f"{s['within_cycle_trace_ml_equal_weight']:.5f} + between "
                  f"{s['between_cycle_trace_ml_equal_weight']:.5f} "
                  f"(residual {s['max_abs_identity_residual_ml']:.2e}) | "
                  f"Bessel-scaled split {s['within_cycle_trace_bessel_scaled']:.5f} + "
                  f"{s['between_cycle_trace_bessel_scaled']:.5f} "
                  f"(residual {s['max_abs_identity_residual_vs_unbiased']:.2e}) | "
                  f"between share {s['between_share_bessel_scaled']:.3f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    drift = {}
    for kind in ("raw", "occurrence"):
        tr = report["segments"]["train"][kind]
        te = report["segments"]["test"][kind]
        variants = {}
        for tag, within_key, between_key, total_key in (
                ("bessel_scaled_frozen_estimator",
                 "within_cycle_trace_bessel_scaled",
                 "between_cycle_trace_bessel_scaled",
                 "pooled_trace_unbiased_equal_weight"),
                ("ml_normalisation",
                 "within_cycle_trace_ml_equal_weight",
                 "between_cycle_trace_ml_equal_weight",
                 "pooled_trace_ml_equal_weight")):
            within_ratio = tr[within_key] / max(te[within_key], 1e-300)
            between_ratio = tr[between_key] / max(te[between_key], 1e-300)
            total_ratio = tr[total_key] / max(te[total_key], 1e-300)
            variants[tag] = {
                "within_cycle_ratio": within_ratio,
                "between_cycle_ratio": between_ratio,
                "total_ratio": total_ratio,
                "between_share_of_train_plus_test": (
                    tr[between_key] + te[between_key]) / max(
                    tr[total_key] + te[total_key], 1e-300),
            }
        drift[kind] = variants
    frozen = "bessel_scaled_frozen_estimator"
    report["drift_decomposition"] = {
        "components_by_normalisation": drift,
        "normalisation_note": "the frozen pooled statistic uses the "
                              "denominator n-1 per stratum; the exact "
                              "law-of-total-covariance identity holds in the "
                              "ML column (denominator n). The Bessel-scaled "
                              "column rescales each stratum's split by "
                              "n/(n-1), which is the term-by-term split of "
                              "the frozen pooled statistic.",
        "paired_ratio_of_total": (drift["occurrence"][frozen]["total_ratio"]
                                  / max(drift["raw"][frozen]["total_ratio"], 1e-300)),
        "paired_ratio_of_within": (
            drift["occurrence"][frozen]["within_cycle_ratio"]
            / max(drift["raw"][frozen]["within_cycle_ratio"], 1e-300)),
        "paired_ratio_of_between": (
            drift["occurrence"][frozen]["between_cycle_ratio"]
            / max(drift["raw"][frozen]["between_cycle_ratio"], 1e-300)),
        "paired_ratio_of_total_ml": (
            drift["occurrence"]["ml_normalisation"]["total_ratio"]
            / max(drift["raw"]["ml_normalisation"]["total_ratio"], 1e-300)),
        "paired_ratio_of_within_ml": (
            drift["occurrence"]["ml_normalisation"]["within_cycle_ratio"]
            / max(drift["raw"]["ml_normalisation"]["within_cycle_ratio"], 1e-300)),
        "paired_ratio_of_between_ml": (
            drift["occurrence"]["ml_normalisation"]["between_cycle_ratio"]
            / max(drift["raw"]["ml_normalisation"]["between_cycle_ratio"], 1e-300)),
        "reading": "if the paired ratio of the between-cycle component is far "
                   "from 1 while the within-cycle one is near 1, the relative "
                   "drift of the frozen representation is a between-cycle "
                   "(state / conditional-mean) shift, not a change of "
                   "single-cycle fluctuation amplitude; both normalisations "
                   "must agree for this reading to be reported",
    }
    args.output.write_text(json.dumps(report, indent=2, default=str))
    print("\ndrift decomposition (Bessel-scaled / frozen estimator):")
    for kind, entry in drift.items():
        e = entry[frozen]
        print(f"  {kind:10s} total {e['total_ratio']:.4f} = within "
              f"{e['within_cycle_ratio']:.4f} x between "
              f"{e['between_cycle_ratio']:.4f} "
              f"(between share {e['between_share_of_train_plus_test']:.3f})")
    print(f"  paired ratio-of-ratios: total "
          f"{report['drift_decomposition']['paired_ratio_of_total']:.4f}, "
          f"within {report['drift_decomposition']['paired_ratio_of_within']:.4f}, "
          f"between {report['drift_decomposition']['paired_ratio_of_between']:.4f}")
    print(f"  same, ML normalisation: total "
          f"{report['drift_decomposition']['paired_ratio_of_total_ml']:.4f}, "
          f"within {report['drift_decomposition']['paired_ratio_of_within_ml']:.4f}, "
          f"between {report['drift_decomposition']['paired_ratio_of_between_ml']:.4f}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()

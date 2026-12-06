#!/usr/bin/env python3
"""P1: pin the N0 500-replicate run and emit the audit record.

Reads ``b1_white_gaussian_null.json`` (the B=500 run), writes the pinned copy
``b1_white_gaussian_null_B500.json`` with the 2.5/50/97.5 percent null
predictive quantiles and Monte-Carlo standard errors of the summary estimates,
and emits ``N0_B500_AUDIT.md`` with the code, matrix and seed hashes and the
validation checklist required by the v0.5.8 sequence.

No simulation is re-run and no parameter is changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("delta_full", "delta_observed", "delta_future", "two_cross", "G_future")
PERCENTILES = (2.5, 50.0, 97.5)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pinned", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--real-past", type=float, nargs="+",
                        default=[0.08392516, -0.0357, -0.0565, -0.0983],
                        help="real G_fut (past-only) for h=8,21,30,41")
    parser.add_argument("--real-nested", type=float, nargs="+",
                        default=[0.1348, 0.0080, -0.0203, -0.0870],
                        help="real G_fut (nested32) for h=8,21,30,41")
    args = parser.parse_args()

    report = json.loads(args.source.read_text())
    mc = report["monte_carlo"]
    records = mc["per_replicate"]
    replicates = mc["replicates"]

    summary = {}
    for horizon in report["horizons"] if "horizons" in report else [
            "8", "21", "30", "41"]:
        for design in ("past32", "nested32"):
            key = f"{design}_h{horizon}"
            if key not in records[0]:
                continue
            entry = {}
            for field in FIELDS:
                values = np.array([record[key][field] for record in records])
                entry[field] = {
                    "mean": float(values.mean()),
                    "mc_standard_error": float(values.std(ddof=1)
                                               / np.sqrt(values.size)),
                    "percentiles": {str(p): float(np.percentile(values, p))
                                    for p in PERCENTILES},
                    "min": float(values.min()), "max": float(values.max()),
                    "ci95_of_mean": [float(values.mean() - 1.96 * values.std(
                        ddof=1) / np.sqrt(values.size)),
                        float(values.mean() + 1.96 * values.std(ddof=1)
                              / np.sqrt(values.size))],
                }
            entry["identity_residual_max"] = float(np.max(
                [record[key]["identity_residual"] for record in records]))
            summary[key] = entry
    report["monte_carlo"]["pinned_summary"] = summary
    report["monte_carlo"]["pinned_summary_note"] = (
        "mean/mc_standard_error quantify Monte-Carlo sampling confidence on the "
        "summary estimate; percentiles are the null predictive quantiles across "
        "trajectories. They are different objects.")

    # descriptive tail proportions (white N0 is not temporally matched)
    tails = {}
    horizons = ("8", "21", "30", "41")
    for index, horizon in enumerate(horizons):
        for design, values in (("past32", args.real_past),
                               ("nested32", args.real_nested)):
            real = values[index]
            key = f"{design}_h{horizon}"
            if key not in records[0]:
                continue
            gains = np.array([record[key]["G_future"] for record in records])
            tails[key] = {
                "real_g_future": real,
                "real_g_future_source": "frozen E1-N signed decomposition "
                                        "(per-horizon, not a single h=8 "
                                        "value reused)", 
                "null_mean": float(gains.mean()),
                "null_percentiles": {str(p): float(np.percentile(gains, p))
                                     for p in PERCENTILES},
                "null_max": float(gains.max()),
                "descriptive_tail_fraction": float(
                    (1 + int(np.sum(gains >= real))) / (replicates + 1)),
                "interpretation": "descriptive only: the white N0 generator is "
                                  "not temporally matched to the recording",
            }
    report["monte_carlo"]["descriptive_tails"] = tails
    args.pinned.write_text(json.dumps(report, indent=2, default=str))

    # audit record
    provenance = report["provenance"]
    oracle_checks = report["oracle_checks"]
    lines = [
        "# N0 B=500 audit",
        "",
        f"- pinned output: `{args.pinned.name}`",
        f"- pinned sha256: `{sha256_file(args.pinned)}`",
        f"- source run sha256: `{sha256_file(args.source)}`",
        f"- tool sha256: `{sha256_file(ROOT / 'tools' / 'n0_gaussian_oracle.py')}`",
        f"- replicates: {replicates}",
        f"- master seed: {provenance['master_seed']} (SeedSequence.spawn)",
        f"- projector fit seed: 42; rica_max_iter 2000; width 30; "
        f"history 32; burn-in 50",
        f"- generator: {provenance['generator']}",
        f"- estimator scope: {provenance['estimator_scope']}",
        f"- mu_X sha256: `{provenance['mu_sha256']}`",
        f"- Sigma_X sha256: `{provenance['sigma_sha256']}`",
        f"- projector condition: {provenance['projector_condition']:.6f}",
        "",
        "## Validation checklist",
        "",
        "- full signed decomposition per replicate: residual max "
        f"{max(entry['identity_residual_max'] for entry in summary.values()):.2e}",
        "- model refit on simulated train only: yes (each replicate refits the "
        "scaled ridge on its own simulated training rows; the projector is "
        "never refit)",
        "- test support: frozen contract (origins 82..2344 local, 2263 origins)",
        "- projected basis refitting: none",
        "- oracle future gain: "
        + ", ".join(f"h={h}: {abs(v['future_gain_zero_current_to_past']):.1e}/"
                    f"{abs(v['future_gain_zero_current_to_nested']):.1e}"
                    for h, v in oracle_checks.items()),
        "",
        "## Summary (mean +/- MC standard error, and null predictive percentiles)",
        "",
        "| key | delta_future mean | delta_future 2.5/50/97.5% | "
        "G_future mean | G_future 2.5/50/97.5% | delta_observed mean |",
        "|---|---|---|---|---|---|",
    ]
    for key, entry in summary.items():
        future = entry["delta_future"]
        gain = entry["G_future"]
        lines.append(
            f"| {key} | {future['mean']:+.5f} +/- {future['mc_standard_error']:.5f} | "
            f"{future['percentiles']['2.5']:+.5f} / "
            f"{future['percentiles']['50.0']:+.5f} / "
            f"{future['percentiles']['97.5']:+.5f} | "
            f"{gain['mean']:+.4f} +/- {gain['mc_standard_error']:.4f} | "
            f"{gain['percentiles']['2.5']:+.4f} / "
            f"{gain['percentiles']['50.0']:+.4f} / "
            f"{gain['percentiles']['97.5']:+.4f} | "
            f"{entry['delta_observed']['mean']:+.5f} |")
    lines += ["", "## Descriptive tails (not a matched-null test)", "",
              "| key | real G_fut | null max | descriptive fraction |", "|---|---|---|---|"]
    for key, entry in tails.items():
        lines.append(f"| {key} | {entry['real_g_future']:+.5f} | "
                     f"{entry['null_max']:+.4f} | "
                     f"{entry['descriptive_tail_fraction']:.4f} |")
    lines += ["",
              "The white N0 generator preserves the raw same-time covariance only; "
              "it is a geometric positive control, not a temporally matched null. "
              "The tail fractions are descriptive and must not be presented as a "
              "matched-null significance test. The B=50 pilot was superseded by "
              "this B=500 run (its seeds come from `SeedSequence(master_seed).spawn` "
              "and therefore differ from the 500-run seeds); the pilot summary "
              "values are preserved in the artifact ledger.",
              ""]
    args.audit.write_text("\n".join(lines))

    print(f"pinned {args.pinned} (sha256 {sha256_file(args.pinned)[:32]})")
    print(f"wrote {args.audit}")
    print("\n2.5/50/97.5% null predictive quantiles of G_future:")
    for key, entry in summary.items():
        gain = entry["G_future"]
        print(f"  {key:14s} {gain['percentiles']['2.5']:+.4f} / "
              f"{gain['percentiles']['50.0']:+.4f} / "
              f"{gain['percentiles']['97.5']:+.4f}  (mean "
              f"{gain['mean']:+.4f} +/- {gain['mc_standard_error']:.4f})")


if __name__ == "__main__":
    main()

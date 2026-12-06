#!/usr/bin/env python3
"""E4 figures: per-cycle trend, LOCO influence, strict same-end paired CIs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    d = json.loads(args.json.read_text())
    args.outdir.mkdir(parents=True, exist_ok=True)

    # 1) per-cycle trend
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    for ax, key, title in ((axes[0], "raw_trace", "raw covariance trace"),
                           (axes[1], "occurrence_within_trace",
                            "occurrence within-stage trace")):
        for label, colour in (("train", "tab:blue"),
                              ("calibration", "tab:gray"),
                              ("test", "tab:red")):
            rows = d["e41_per_cycle"][label]
            ax.plot(range(len(rows)), [r[key] for r in rows], "o-", ms=3,
                    color=colour, label=label)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("cycle order within segment")
        ax.legend(fontsize=7)
    fig.suptitle("E4.1 per-cycle phase-matched trace (high-noise diagnostics)",
                 fontsize=10)
    fig.savefig(args.outdir / "e4_cycle_trend.png", dpi=140)

    # 2) LOCO influence
    loco = d["e42_leave_one_cycle_out"]
    base = d["baseline"]["paired_ratio_same_end"]
    keys = sorted(loco, key=lambda k: loco[k]["delta_paired_vs_baseline"])
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    colours = ["tab:blue" if k.startswith("train") else "tab:red" for k in keys]
    ax.bar(range(len(keys)),
           [loco[k]["delta_paired_vs_baseline"] for k in keys], color=colours)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([k.replace("_cycle", " c") for k in keys], rotation=70,
                       fontsize=6)
    ax.set_ylabel(f"paired same-end ratio - {base:.4f}")
    ax.set_title("E4.2 leave-one-cycle-out influence (blue train, red test)",
                 fontsize=10)
    fig.savefig(args.outdir / "e4_loco_influence.png", dpi=140)

    # 3) strict same-end paired CIs
    boot = d["e43_e44_bootstrap"]
    names = sorted(boot)
    fig, ax = plt.subplots(figsize=(9, 3.6), constrained_layout=True)
    for i, name in enumerate(names):
        e = boot[name]["paired_same_end"]
        ax.errorbar(e["point"], i,
                    xerr=[[e["point"] - e["ci95"][0]], [e["ci95"][1] - e["point"]]],
                    fmt="o", color="tab:purple", capsize=3, ms=4)
    ax.axvline(1.0, color="k", ls="--", lw=0.9, label="no relative drift (1.0)")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel(r"$r_{\rm occurrence,within}\,/\,r_{\rm raw,same\ end}$")
    ax.set_title("E4.3 strict same-end-frame paired statistic (95% cycle CI)",
                 fontsize=10)
    ax.legend(fontsize=7)
    fig.savefig(args.outdir / "e4_paired_same_end.png", dpi=140)
    print(f"wrote 3 figures to {args.outdir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""E5 figures: pole map, frequency response vs sigma_min(G), nonnormality."""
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
    colours = {"full_segment": "tab:blue", "train_segment": "tab:red"}

    # 1) pole map
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), constrained_layout=True)
    circle = np.exp(1j * np.linspace(0, 2 * np.pi, 400))
    for ax, kind in zip(axes, ("full_segment", "train_segment")):
        poles = np.array([[a, b] for a, b, _ in
                          d["realizations"][kind]["e52_poles"]["top_poles_abs"]])
        all_poles = d["realizations"][kind]["e52_poles"].get("all_poles_complex")
        ax.plot(circle.real, circle.imag, "k--", lw=0.7)
        if all_poles:
            arr = np.array(all_poles)
            ax.plot(arr[:, 0], arr[:, 1], ".", ms=2, color=colours[kind],
                    alpha=0.5, label="eigenvalues of $F_c$")
        ax.plot(poles[:, 0], poles[:, 1], "o", ms=4, color="k",
                label="top-|lambda| poles")
        peak = d["realizations"][kind]["e52_poles"]["peak_point"]
        ax.plot(peak[0], peak[1], "x", ms=9, color="tab:green",
                label=r"peak point $e^{i\omega_*}$")
        ax.set_aspect("equal")
        ax.set_title(f"{kind}: rho={d['realizations'][kind]['e52_poles']['rho_F_c']:.5f}, "
                     f"closest {d['realizations'][kind]['e52_poles']['closest_approach_of_any_pole_to_circle']:.4f}",
                     fontsize=8)
        ax.legend(fontsize=6, loc="upper left")
    fig.suptitle("E5.2 pole spectrum of $F_c$ (unit circle dashed)", fontsize=10)
    fig.savefig(args.outdir / "e5_pole_map.png", dpi=140)

    # 2) frequency response and sigma_min(G)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for kind in ("full_segment", "train_segment"):
        e = d["realizations"][kind]
        peak = e["e55_frequency"]
        ax = axes[0]
        ax.axvline(peak["peak_omega_rad_per_frame"], color=colours[kind],
                   ls=":", lw=0.9)
        ax.axhline(peak["peak_sigma_max"], color=colours[kind], ls=":", lw=0.9)
        ax.plot([peak["peak_omega_rad_per_frame"]],
                [peak["peak_sigma_max"]], "o", ms=5, color=colours[kind],
                label=f"{kind}: {peak['peak_sigma_max']:.2f}")
        ax.set_xlabel(r"$\omega$ (rad/frame)")
        ax.set_ylabel(r"$\sigma_{\max}(H_\nu(e^{i\omega}))$")
        ax.set_title("E5.5 Nyquist-region gain peak", fontsize=9)
        ax.legend(fontsize=7)
    axes[1].bar([0, 1],
                [d["realizations"]["full_segment"]["e53_zeros"]["min_sigma_G_at_peak"],
                 d["realizations"]["train_segment"]["e53_zeros"]["min_sigma_G_at_peak"]],
                color=[colours["full_segment"], colours["train_segment"]])
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["full_segment", "train_segment"], fontsize=7)
    axes[1].set_ylabel(r"$\sigma_{\min}(G(e^{i\omega_*}))$")
    axes[1].set_title("E5.3 same algebraic fact as the inverse gain:\n"
                      r"$\|H_\nu\|_2 = 1/\sigma_{\min}(G)$ exactly"
                      "\n(nearest zero is 0.12 away from the peak point)",
                      fontsize=8)
    fig.savefig(args.outdir / "e5_frequency_sigma_min.png", dpi=140)

    # 3) nonnormality diagnostics
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    labels, cond_v, henrici, transient = [], [], [], []
    for kind in ("full_segment", "train_segment"):
        e = d["realizations"][kind]["e54_nonnormality"]
        labels.append(kind)
        cond_v.append(e["eigenvector_condition_number"])
        henrici.append(e["henrici_normalised"])
        transient.append(e["transient_envelope_at_k0_k100_k200"])
    x = np.arange(2)
    axes[0].bar(x, cond_v, color=[colours[k] for k in labels])
    axes[0].set_yscale("log")
    axes[0].set_title(r"$\kappa(V)$ eigenvector condition", fontsize=9)
    axes[1].bar(x, henrici, color=[colours[k] for k in labels])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Henrici departure (normalised)", fontsize=9)
    for i, values in enumerate(transient):
        axes[2].plot([0, 100, 200], values, "o-", color=colours[labels[i]],
                     label=labels[i])
    axes[2].set_yscale("log")
    axes[2].set_xlabel("k")
    axes[2].set_ylabel(r"$\|F_c^k\|_2$")
    axes[2].set_title("transient amplification envelope", fontsize=9)
    axes[2].legend(fontsize=7)
    for ax in axes[:2]:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
    fig.suptitle("E5.4 nonnormality diagnostics", fontsize=10)
    fig.savefig(args.outdir / "e5_nonnormality.png", dpi=140)
    print(f"wrote 3 figures to {args.outdir}")


if __name__ == "__main__":
    main()

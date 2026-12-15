"""Quantify drift: sequential-extraction summary means vs the original parallel C2 archive.

Consistency evidence (not pass/fail): greedy-order sensitivity to sub-ulp fit noise means
order-flipping policies can drift; std_riccati (frozen order) should be closest.

Usage: .venv/bin/python scripts/magi_hg_z_deviation_report.py \
    --extraction /tmp/z_c2_bits_a_22.json \
    --archive results/magi_hg/z_p0_c2_mismatch_selection_v1_results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BACKBONE = "B1_a3_prefix_diag_r"
MAIN_SLICE = "primary_b180_m16"
METRIC_KEYS = ("online_r_real", "gap30_r_real")
K = "24"
POLICIES = ("fixed_random", "std_riccati", "joint_est_sync", "mis_diag_lam1", "mis_full_lam1", "mis_full_cv", "mis_full_drop", "sched_mis_switch")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    args = ap.parse_args()

    extr = json.loads(args.extraction.read_text())["analysis"]
    arch = json.loads(args.archive.read_text())["analysis"]

    print(f"{'policy':<22s} {'metric':<18s} {'archive_mean':>13s} {'extract_mean':>12s} {'drift':>10s}")
    for pol in POLICIES:
        for mk in METRIC_KEYS:
            try:
                va = arch["summary_policies"][MAIN_SLICE][BACKBONE][pol][K][mk]["mean"]
                ve = extr["summary_policies"][MAIN_SLICE][BACKBONE][pol][K][mk]["mean"]
            except KeyError as e:
                print(f"{pol:<22s} {mk:<18s} MISSING {e}")
                continue
            print(f"{pol:<22s} {mk:<18s} {va:>13.5f} {ve:>12.5f} {ve - va:>+10.4f}")

    # order-agreement statistics: greedy orders identical across contexts?
    rows_a, rows_e = arch["rows"], extr["rows"]
    n_order_same = {pol: 0 for pol in POLICIES if pol != "fixed_random"}
    n_fish = 0
    for fish in rows_a:
        if fish not in rows_e:
            continue
        n_fish += 1
        oa = rows_a[fish]["slices"][MAIN_SLICE][BACKBONE]["orders"]
        oe = rows_e[fish]["slices"][MAIN_SLICE][BACKBONE]["orders"]
        for pol in n_order_same:
            if oa.get(pol) == oe.get(pol):
                n_order_same[pol] += 1
    print(f"\norder agreement over {n_fish} fish:")
    for pol, n in n_order_same.items():
        print(f"  {pol:<22s} {n}/{n_fish}")


if __name__ == "__main__":
    main()

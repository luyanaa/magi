"""Quantify the pre-registered factorial interaction for Z-P0-C3.

Factors (2x2): calibration level x inference law.
  M     = C3-0  raw r*I          x Gaussian
  M+i   = C3-1  frozen r_a3      x Gaussian
  M+j   = C3-2  raw r*I          x StudentT5-VB
  M+i+j = C3-3  frozen r_a3      x StudentT5-VB

Per-fish interaction (raw metric units):
  I = R(M+i+j) - R(M+i) - R(M+j) + R(M)

Sign convention for interpretation (Compositional Complexity, adverse direction):
  error metrics (lower better):  I > 0  -> adverse interference
  coverage metrics (higher better): use -R so that I > 0 -> adverse interference
The artifact stores `interaction_signed` under this convention plus the raw per-fish
values in original metric units.

Usage:
    .venv/bin/python scripts/magi_hg_z_c3_interaction.py \
        --results results/magi_hg/z_p0_c3_unified_prob_v1_results.json \
        --out results/magi_hg/z_p0_c3_interaction_v1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA = "magi_hg_z_p0_c3_interaction/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")

METRICS = {
    "online_r_real": "lower",
    "gap30_r_real": "lower",
    "spon_joint_nll": "lower",
    "spon_cov90": "higher",
    "spon_cov95": "higher",
    "log_psd_rmse": "lower",
    "acf_rmse": "lower",
    "spatial_cov_rmse": "lower",
}
GUARD_METRICS = ("spon_joint_nll", "spon_cov90", "spon_cov95")
GEN_METRICS = ("log_psd_rmse", "acf_rmse", "spatial_cov_rmse")
K_GRID = (4, 8, 16, 24, 32, 38)

# arm roles in the 2x2 factorial
ARM_M = "C3-0"
ARM_I = "C3-1"
ARM_J = "C3-2"
ARM_IJ = "C3-3"


def _wilcoxon_p(diffs: list[float]) -> float:
    ds = [d for d in diffs if d != 0.0]
    if len(ds) < 8:
        return float("nan")
    try:
        from scipy import stats as sst

        return float(sst.wilcoxon(ds, method="auto", zero_method="wilcox").pvalue)
    except Exception:
        return float("nan")


def _sign_test_p(wins: int, n_nz: int) -> float:
    if n_nz == 0:
        return float("nan")
    k = min(wins, n_nz - wins)
    cdf = sum(math.comb(n_nz, i) for i in range(0, k + 1)) / (2.0 ** n_nz)
    return float(min(1.0, 2.0 * cdf))


def _row(vals: dict[str, float], k: int, metric: str) -> float | None:
    try:
        v = float(vals[str(k)][metric])
    except (KeyError, TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _interactions(rows: dict, skey: str, k: int, metric: str) -> list[float]:
    out: list[float] = []
    for row in rows.values():
        try:
            arms = row["slices"][skey]["arms"]
        except (KeyError, TypeError):
            continue
        v_m = _row(arms[ARM_M], k, metric)
        v_i = _row(arms[ARM_I], k, metric)
        v_j = _row(arms[ARM_J], k, metric)
        v_ij = _row(arms[ARM_IJ], k, metric)
        if None in (v_m, v_i, v_j, v_ij):
            continue
        out.append(v_ij - v_i - v_j + v_m)
    return out


def _summarize(is_raw: list[float], direction: str, k: int, metric: str, skey: str) -> dict | None:
    n = len(is_raw)
    if n == 0:
        return None
    sgn = 1.0 if direction == "lower" else -1.0
    is_dir = [sgn * x for x in is_raw]
    mean_raw = sum(is_raw) / n
    mean_dir = sum(is_dir) / n
    sd = math.sqrt(sum((x - mean_dir) ** 2 for x in is_dir) / (n - 1)) if n > 1 else 0.0
    cohen = mean_dir / sd if sd > 0.0 else float("nan")
    n_nz = sum(1 for x in is_dir if x != 0.0)
    adverse = sum(1 for x in is_dir if x > 0.0)
    return {
        "slice": skey,
        "k": int(k),
        "metric": metric,
        "direction": direction,
        "n": n,
        "n_nz": n_nz,
        "n_ties": n - n_nz,
        "mean_interaction_raw": float(mean_raw),
        "mean_interaction_signed": float(mean_dir),
        "median_interaction_signed": float(sorted(is_dir)[n // 2] if n % 2 else 0.5 * (sorted(is_dir)[n // 2 - 1] + sorted(is_dir)[n // 2])),
        "cohen_dz": float(cohen),
        "frac_adverse": adverse / n,
        "p_sign_adverse": _sign_test_p(adverse, n_nz) if n_nz > 0 else float("nan"),
        "p_wilcoxon": _wilcoxon_p(is_dir),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    raw = args.results.read_bytes()
    arch = json.loads(raw)
    rows = arch["analysis"]["rows"]

    entries: list[dict] = []
    for skey in SLICES:
        for metric, direction in METRICS.items():
            for k in K_GRID:
                if metric in GUARD_METRICS and k not in (24, 38):
                    continue
                if metric in GEN_METRICS and k != 38:
                    continue
                if k == 38 and metric in ("online_r_real", "gap30_r_real"):
                    # order-independent at the full set -> interaction degenerates to all ties
                    continue
                is_raw = _interactions(rows, skey, k, metric)
                summ = _summarize(is_raw, direction, k, metric, skey)
                if summ is not None:
                    entries.append(summ)

    artifact = {
        "schema": SCHEMA,
        "source_results_sha256": hashlib.sha256(raw).hexdigest(),
        "n_fish": len(rows),
        "factors": {
            "i": "observation calibration: frozen r_a3 (C3-1/C3-3) vs raw r*I (C3-0/C3-2)",
            "j": "inference law: StudentT5-VB (C3-2/C3-3) vs Gaussian (C3-0/C3-1)",
            "cells": {"M": ARM_M, "M+i": ARM_I, "M+j": ARM_J, "M+i+j": ARM_IJ},
        },
        "definition": "I = R(M+i+j) - R(M+i) - R(M+j) + R(M); signed so I>0 = adverse interference "
        "(error metrics as-is, coverage metrics negated)",
        "note": "generation metrics: Gaussian generation paths (C3-0/C3-1) are bitwise identical, so the "
        "interaction reduces to the calibration-induced change within the T5 law. online/gap rows at k=38 "
        "dropped (order-independent degenerate ties). sign/wilcoxon on non-zero diffs only.",
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=1, ensure_ascii=False) + "\n")
    print(f"[Z-P0-C3-interaction] {len(entries)} entries -> {args.out}")
    main_rows = [e for e in entries if e["slice"] == SLICES[0] and e["metric"] in ("online_r_real", "spon_joint_nll", "spon_cov90")]
    for e in main_rows:
        print(
            f"  {e['metric']:16s} k{e['k']:>2d} meanI(signed)={e['mean_interaction_signed']:+.4f} "
            f"frac_adverse={e['frac_adverse']:.2f} pW={e['p_wilcoxon'] if math.isnan(e['p_wilcoxon']) else round(e['p_wilcoxon'], 4)}"
        )


if __name__ == "__main__":
    main()

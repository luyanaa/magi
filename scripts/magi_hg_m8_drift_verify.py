"""Independent verification for M8-Drift results.

Recomputes per-arm per-animal raw eval NLL slopes vs log2(T) directly from
results/magi_hg/m8_drift_cells/*.json and checks the frozen primary and
secondary criteria WITHOUT trusting m8_drift_score.json.

Usage: .venv/bin/python scripts/magi_hg_m8_drift_verify.py
"""
import glob
import json
import math
from pathlib import Path

import numpy as np

CELLS = sorted(glob.glob("results/magi_hg/m8_drift_cells/*.json"))
T_LATTICE = [110, 220, 440, 880, 1760]
ARMS = ["D0", "D-RW", "D-EWMA-10", "D-EWMA-60"]
CEILING_P = 0.05


def exact_wilcoxon_signed_rank(diffs):
    """One-sided exact Wilcoxon signed-rank test, H1: diffs > 0 (arm better)."""
    d = np.asarray([x for x in diffs if x != 0.0], dtype=float)
    n = len(d)
    if n == 0:
        return {"n": 0, "Wplus": 0.0, "p_greater": 1.0}
    ranks = np.argsort(np.argsort(np.abs(d))) + 1.0
    # average ties
    absd = np.abs(d)
    i = 0
    order = np.argsort(absd)
    tied = np.empty(n)
    for k in range(n):
        tied[order[k]] = ranks[order[k]]
    # simple tie correction: average ranks within equal-abs groups
    vals = {}
    for idx in range(n):
        vals.setdefault(absd[idx], []).append(idx)
    for group in vals.values():
        if len(group) > 1:
            m = float(np.mean([tied[g] for g in group]))
            for g in group:
                tied[g] = m
    Wplus = float(sum(tied[i] for i in range(n) if d[i] > 0))
    total = n * (n + 1) / 2.0
    # exact enumeration over sign assignments
    from itertools import product
    count = 0
    extreme = 0
    for signs in product([0, 1], repeat=n):
        w = sum(tied[i] for i in range(n) if signs[i] == 1)
        count += 1
        if w >= Wplus - 1e-9:
            extreme += 1
    p = extreme / count
    return {"n": n, "Wplus": Wplus, "p_greater": p}


def load_cells():
    rows = []
    for f in CELLS:
        if "/glm_" not in f and not f.startswith("results/magi_hg/m8_drift_cells/glm_"):
            continue
        d = json.loads(Path(f).read_text())
        stem = Path(f).stem  # glm_<animal>_T<T>_Nall
        if stem.startswith("glm_") and "_T" in stem:
            d.setdefault("animal", stem[len("glm_"):].rsplit("_T", 1)[0])
        rows.append(d)
    return rows


def extract_u1_slopes(rows):
    """Return {arm: {animal: {T: raw_nll_u1}}}.

    Cell schema magi_hg.m8_drift.cell.v1: file glm_<animal>_T<T>_Nall.json;
    raw U1 eval NLL at score_by_arm.by_arm[arm].R.U1.
    """
    out = {a: {} for a in ARMS}
    for d in rows:
        animal = None
        for cand in (d.get("animal"), d.get("session")):
            if cand:
                animal = cand
                break
        if animal is None:
            # recover from schema: units count is animal-specific; use fit window + T as key fallback
            raise ValueError("animal key missing in cell JSON")
        T = int(d["T_s"])
        arms = d["score_by_arm"]["by_arm"]
        for arm in ARMS:
            blk = arms.get(arm)
            if blk is None:
                continue
            u1 = blk.get("R", {}).get("U1")
            if u1 is None:
                continue
            out[arm].setdefault(animal, {})[T] = float(u1)
    return out


def slope(xs, ys):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    xm = xs.mean()
    ym = ys.mean()
    denom = float(((xs - xm) ** 2).sum())
    if denom == 0:
        return float("nan")
    return float(((xs - xm) * (ys - ym)).sum() / denom)


def main():
    rows = load_cells()
    print(f"cells loaded: {len(rows)}")
    if not rows:
        return
    data = extract_u1_slopes(rows)
    summary = {}
    for arm in ARMS:
        per_animal = {}
        for animal, byt in sorted(data[arm].items()):
            ts = sorted(byt)
            if len(ts) < 2:
                continue
            xs = [math.log2(t) for t in ts]
            ys = [byt[t] for t in ts]
            per_animal[animal] = {
                "slope": slope(xs, ys),
                "raw_by_T": {str(t): byt[t] for t in ts},
            }
        slopes = [v["slope"] for v in per_animal.values()]
        if not slopes:
            continue
        n_neg = sum(1 for s in slopes if s < 0)
        med110 = None
        med1760 = None
        v110 = [v["raw_by_T"].get("110") for v in per_animal.values()]
        v1760 = [v["raw_by_T"].get("1760") for v in per_animal.values()]
        v110 = [x for x in v110 if x is not None]
        v1760 = [x for x in v1760 if x is not None]
        if v110:
            med110 = float(np.median(v110))
        if v1760:
            med1760 = float(np.median(v1760))
        summary[arm] = {
            "n_animals": len(slopes),
            "n_negative": n_neg,
            "median_slope": float(np.median(slopes)),
            "median_raw_T110": med110,
            "median_raw_T1760": med1760,
            "primary_pass": bool(n_neg >= 6 and med1760 is not None and med110 is not None and med1760 < med110),
            "per_animal": per_animal,
        }
    # secondary: arm slope below D0 per animal, one-sided exact wilcoxon on D0-arm
    secondary = {}
    if "D0" in summary:
        d0 = summary["D0"]["per_animal"]
        for arm in ARMS:
            if arm == "D0" or arm not in summary:
                continue
            diffs = []
            for animal, v in summary[arm]["per_animal"].items():
                if animal in d0:
                    diffs.append(d0[animal]["slope"] - v["slope"])
            if diffs:
                w = exact_wilcoxon_signed_rank(diffs)
                secondary[arm] = {
                    "diffs_D0_minus_arm": diffs,
                    **w,
                    "pass": bool(w["p_greater"] <= CEILING_P),
                }
    print(json.dumps({"primary": {a: {k: v for k, v in s.items() if k != "per_animal"}
                                   for a, s in summary.items()},
                      "secondary": secondary,
                      "per_animal_slopes": {a: {an: round(v["slope"], 6)
                                                for an, v in s.get("per_animal", {}).items()}
                                            for a, s in summary.items()}}, indent=1))


if __name__ == "__main__":
    main()

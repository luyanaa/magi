#!/usr/bin/env python3
"""M6-1 latent-decomposition significance stage (post-archive, scored=false).

Implements the frozen decision rule of
``results/magi_hg/m6_1_decomposition_v1_protocol.json``:

- Primaries (P family): E1 SL-H0 (two-sided report, no directional verdict),
  E2 P-FH (negative-support), E3 P-PI (negative-support).  Supported iff
  one-sided exact Wilcoxon p <= 0.05 in the preregistered direction AND at
  least ceil(5/6 * n) of the n cohort animals show the directional sign.
  Mirror directions reported but never promoted.
- Secondaries: same three endpoints in the NB family, plus carried-forward
  P-G, NB-P, P-H0.

Negative results archived with equal evidentiary weight.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy.stats as sst

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "results/magi_hg/m6_1_decomposition_v1_results.json"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/m6_1_decomposition_v1_protocol.json"
DEFAULT_OUT = ROOT / "results/magi_hg/m6_1_decomposition_v1_analysis.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilcoxon_one_sided(deltas, alternative):
    d = np.asarray([x for x in deltas if x != 0.0 and np.isfinite(x)], dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"n": 0, "p_exact": float("nan"), "mean": float("nan")}
    alt = "less" if alternative == "negative" else "greater"
    try:
        p_exact = float(sst.wilcoxon(d, alternative=alt, method="exact").pvalue)
    except Exception:
        p_exact = float("nan")
    return {"n": int(n), "p_exact": p_exact, "mean": float(np.mean(d)),
            "median": float(np.median(d)), "min": float(np.min(d)), "max": float(np.max(d))}


def evaluate(key, deltas, direction, n_cohort):
    """direction: 'negative-support' | 'positive-support' | 'two-sided-report'."""
    wn = wilcoxon_one_sided(deltas, "negative")
    wp = wilcoxon_one_sided(deltas, "positive")
    neg_share = sum(1 for x in deltas if x < 0) / len(deltas)
    pos_share = sum(1 for x in deltas if x > 0) / len(deltas)
    need = math.ceil(5 / 6 * n_cohort)
    out = {"deltas": deltas, "wilcoxon_negative": wn, "wilcoxon_positive": wp,
           "negative_count": sum(1 for x in deltas if x < 0),
           "positive_count": sum(1 for x in deltas if x > 0),
           "negative_share": neg_share, "positive_share": pos_share,
           "share_threshold_count": need, "direction": direction}
    if direction == "two-sided-report":
        out["verdict"] = "descriptive-only (E1 preregistered two-sided)"
        return out
    if direction == "negative-support":
        sign_ok = out["negative_count"] >= need
        verdict = ("supported-negative" if (wn["p_exact"] <= 0.05 and sign_ok)
                   else "not-supported")
        if wn["n"] < 5:
            verdict = "indecisive-by-construction (n<5: minimum exact p unreachable)"
        out["verdict"] = verdict
    else:
        sign_ok = out["positive_count"] >= need
        verdict = ("supported-positive" if (wp["p_exact"] <= 0.05 and sign_ok)
                   else "not-supported")
        if wn["n"] < 5:
            verdict = "indecisive-by-construction (n<5: minimum exact p unreachable)"
        out["verdict"] = verdict
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    results = json.loads(DEFAULT_RESULTS.read_text(encoding="utf-8"))
    animals = results["animals"]
    n_cohort = len(animals)
    subjects = [a["subject"] for a in animals]

    endpoints = {}
    keys = ["SL_P_minus_H0", "P_minus_FH_P", "P_minus_PI_P",
            "SL_NB_minus_H0", "NB_minus_FH_NB", "NB_minus_PI_NB",
            "P_minus_G", "NB_minus_P", "P_minus_H0"]
    directions = {"SL_P_minus_H0": "two-sided-report",
                  "P_minus_FH_P": "negative-support",
                  "P_minus_PI_P": "negative-support",
                  "SL_NB_minus_H0": "two-sided-report",
                  "NB_minus_FH_NB": "negative-support",
                  "NB_minus_PI_NB": "negative-support",
                  "P_minus_G": "negative-support",
                  "NB_minus_P": "descriptive",
                  "P_minus_H0": "negative-support"}
    for key in keys:
        deltas = [float(a["delta_nll"][key]) for a in animals]
        direction = directions[key]
        if direction == "descriptive":
            wn = wilcoxon_one_sided(deltas, "negative")
            wp = wilcoxon_one_sided(deltas, "positive")
            endpoints[key] = {"deltas": deltas, "wilcoxon_negative": wn, "wilcoxon_positive": wp,
                              "negative_count": sum(1 for x in deltas if x < 0),
                              "positive_count": sum(1 for x in deltas if x > 0),
                              "verdict": "descriptive-only"}
        else:
            endpoints[key] = evaluate(key, deltas, direction, n_cohort)

    analysis = {"schema": "magi_hg.m6_1.analysis.v1",
                "n_cohort": n_cohort, "subjects": subjects,
                "inputs": {"results": {"path": str(DEFAULT_RESULTS.relative_to(ROOT)), "sha256": _sha(DEFAULT_RESULTS)},
                           "protocol": {"path": str(DEFAULT_PROTOCOL.relative_to(ROOT)), "sha256": _sha(DEFAULT_PROTOCOL)}},
                "endpoints": endpoints,
                "minimum_exact_p": 1.0 / (2 ** n_cohort),
                "promotion": "no_promotion", "scored": False}
    for key in keys[:3]:
        e = endpoints[key]
        print(f"[M6-1] {key}: {e['verdict']} (p_neg={e['wilcoxon_negative']['p_exact']}, neg {e['negative_count']}/{n_cohort})")
    if args.write:
        DEFAULT_OUT.write_text(json.dumps(analysis, indent=1), encoding="utf-8")
        print(f"[M6-1] wrote {DEFAULT_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

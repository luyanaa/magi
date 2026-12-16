#!/usr/bin/env python3
"""M6-0 count-observation-law significance stage (post-archive, scored=false).

Implements the frozen decision rule verbatim from
``results/magi_hg/m6_count_lds_v1_protocol.json`` (``decision``):

- Primary endpoint: per-animal mean delta NLL (P minus G), averaged over the
  frozen origins, units and horizon bins.  Poisson observation law supported
  iff one-sided Wilcoxon signed-rank p <= 0.05 across animals on negative
  deltas AND at least 5 of 6 animals have negative mean delta; Gaussian
  supported by the mirror image; otherwise indecisive, archived as-is.
- Secondary endpoints (descriptive, same Wilcoxon template): NB minus P
  (overdispersion necessity) and P minus H0 (latent dynamical value).

Negative results are archived with the same evidentiary weight; voided cells
are never imputed.

Usage:
  .venv/bin/python scripts/magi_hg_m6_significance.py            # dry run
  .venv/bin/python scripts/magi_hg_m6_significance.py --write    # writes analysis json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.stats as sst

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "results/magi_hg/m6_count_lds_v1_results.json"
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/m6_count_lds_v1_protocol.json"
DEFAULT_OUT = ROOT / "results/magi_hg/m6_count_lds_v1_analysis.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilcoxon_one_sided(deltas: list[float], alternative: str) -> dict:
    """One-sided Wilcoxon signed-rank test on nonzero deltas.

    alternative='negative' tests the median delta being below zero (Poisson
    arm better); 'positive' the mirror image.  Zero deltas are dropped per
    Pratt-free zero handling; ties use scipy default (normal approximation
    with continuity correction disabled for exactness at small n we report
    both the exact permutation p when computable and the normal one).
    """
    d = np.asarray([x for x in deltas if x != 0.0 and np.isfinite(x)], dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"n": 0, "p": float("nan"), "note": "no nonzero finite deltas"}
    alt = "less" if alternative == "negative" else "greater"
    try:
        res = sst.wilcoxon(d, alternative=alt, method="exact")
        p_exact = float(res.pvalue)
    except Exception:
        p_exact = float("nan")
    res = sst.wilcoxon(d, alternative=alt)
    return {"n": n, "p": float(res.pvalue), "p_exact": p_exact,
            "median": float(np.median(d)), "mean": float(np.mean(d))}


def analyze(results: dict) -> dict:
    animals = results["animals"]
    out = {"schema": "magi_hg.m6_count_lds.analysis.v1", "scored": False, "promotion": "none",
           "n_animals": len(animals)}
    endpoints = {}
    for key in ("P_minus_G", "NB_minus_P", "P_minus_H0"):
        deltas = [a["delta_nll"][key] for a in animals]
        share_neg = sum(1 for v in deltas if v < 0) / max(len(deltas), 1)
        endpoints[key] = {"per_animal": dict(zip([a["subject"] for a in animals], deltas)),
                          "negative_share": share_neg,
                          "wilcoxon_negative": wilcoxon_one_sided(deltas, "negative"),
                          "wilcoxon_positive": wilcoxon_one_sided(deltas, "positive")}
    # primary decision per frozen rule (verbatim literal): fixed counts "at least 5 of 6
    # animals" — the frozen text does not rescale with cohort size, so the literal integer
    # 5 is used; cohorts smaller than 5 cannot satisfy either support branch by construction
    # and fall through to indecisive (archived as-is).
    pg = endpoints["P_minus_G"]
    neg_animals = sum(1 for v in pg["per_animal"].values() if v < 0)
    pos_animals = sum(1 for v in pg["per_animal"].values() if v > 0)
    poisson_supported = (pg["wilcoxon_negative"]["p"] <= 0.05 and neg_animals >= 5)
    gaussian_supported = (pg["wilcoxon_positive"]["p"] <= 0.05 and pos_animals >= 5)
    if poisson_supported and not gaussian_supported:
        verdict = "poisson_observation_law_supported"
    elif gaussian_supported and not poisson_supported:
        verdict = "gaussian_observation_law_supported"
    else:
        verdict = "indecisive"
    out["primary"] = {"endpoint": "P_minus_G", "verdict": verdict,
                      "negative_animals": neg_animals, "positive_animals": pos_animals,
                      "wilcoxon_negative_p": pg["wilcoxon_negative"]["p"],
                      "wilcoxon_positive_p": pg["wilcoxon_positive"]["p"],
                      "rule_source": "protocol decision.rule (frozen verbatim)"}
    out["endpoints"] = endpoints
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    results = json.loads(DEFAULT_RESULTS.read_text(encoding="utf-8"))
    analysis = analyze(results)
    analysis["inputs"] = {"results": {"path": str(DEFAULT_RESULTS.relative_to(ROOT)), "sha256": _sha(DEFAULT_RESULTS)},
                          "protocol": {"path": str(DEFAULT_PROTOCOL.relative_to(ROOT)), "sha256": _sha(DEFAULT_PROTOCOL)}}
    payload = json.dumps(analysis, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    print(f"[M6-significance] verdict: {analysis['primary']['verdict']} "
          f"(wilcoxon-neg p={analysis['primary']['wilcoxon_negative_p']:.4g}, "
          f"neg animals {analysis['primary']['negative_animals']}/{analysis['n_animals']})")
    if args.write:
        if DEFAULT_OUT.exists():
            raise FileExistsError(f"analysis already exists: {DEFAULT_OUT}")
        DEFAULT_OUT.write_text(payload, encoding="utf-8")
        print(f"[M6-significance] wrote {DEFAULT_OUT.relative_to(ROOT)}")
    else:
        print("[M6-significance] dry run: nothing written")


if __name__ == "__main__":
    main()

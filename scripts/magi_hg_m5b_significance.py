"""MAGI-HG M5-B switching-necessity confirmatory analysis (frozen protocol).

Measurements are inherited BITWISE from the frozen M5-A archive
(results/magi_hg/m5a_coarse_graining_v1_results.json, sha pinned in
m5b_switching_necessity_v1_protocol.json). This script fits nothing.

Frozen decision rules (verbatim intent):
  - resolution 1000 ms only; ladder S0=C0, S1=C1_mean, S2=C1_cov, S3=C2
  - gain g(arm) = (MSE_S0 - MSE_arm)/MSE_S0 per window; animal value = mean over 3 windows
  - comparison exclusion: animal dropped from comparison X if either arm void in ANY window
  - uninformative-void if fewer than 4 of 6 animals remain in a comparison
  - HB_close iff ALL THREE comparisons (delta_mean, delta_cov, delta_full) either have
    cross-animal mean gain < 1% or are uninformative-void, at K=2 primary
  - delta_full: per animal per window, baseline = min(MSE_S1, MSE_S2) among non-void arms
    (window void only if BOTH of S1,S2 void or S3 void); gain over that baseline
  - K=3 sensitivity, descriptive only, never affects closure
"""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "results/magi_hg/m5b_switching_necessity_v1_protocol.json"
DEFAULT_RESULTS = ROOT / "results/magi_hg/m5a_coarse_graining_v1_results.json"
DEFAULT_OUT = ROOT / "results/magi_hg/m5b_switching_necessity_v1_analysis.json"

ARMS = {"S0": "C0", "S1": "C1_mean", "S2": "C1_cov", "S3": "C2"}
RES = "1000"
GAIN_THRESHOLD = 0.01
MIN_ANIMALS = 4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_parents(protocol: dict) -> None:
    for name, spec in protocol["parents"].items():
        path = ROOT / spec["path"]
        if not spec["path"].endswith(".json") and not spec["path"].endswith(".md"):
            continue
        actual = sha256(path)
        if actual != spec["sha256"]:
            raise SystemExit(f"[M5-B] parent hash mismatch for {name}: {spec['path']}")


def window_gain(arms: dict, arm: str) -> float:
    """Window-level gain of arm over S0; NaN if either side void/missing."""
    c0 = arms["C0"]
    a = arms.get(arm, {})
    if a.get("void") or "mse_mean" not in a or "mse_mean" not in c0:
        return float("nan")
    return (c0["mse_mean"] - a["mse_mean"]) / c0["mse_mean"]


def window_full_gain(arms: dict, s1: str, s2: str) -> float:
    """Window-level gain of S3 over the better of S1/S2 (per window).
    Void if S3 void or BOTH of S1/S2 void."""
    c0 = arms["C0"]
    a3 = arms.get("C2", {})
    if a3.get("void") or "mse_mean" not in a3:
        return float("nan")
    cand = []
    for arm in (s1, s2):
        a = arms.get(arm, {})
        if not a.get("void") and "mse_mean" in a:
            cand.append(a["mse_mean"])
    if not cand:
        return float("nan")
    base = min(cand)
    return (base - a3["mse_mean"]) / base


def animal_comparisons(animals: list, k: int) -> dict:
    """Per-animal comparison gains. Returns dict of comparison -> {subject: gain or nan}."""
    s1, s2 = f"C1_mean_K{k}", f"C1_cov_K{k}"
    comps = {"delta_mean": {}, "delta_cov": {}, "delta_full": {}}
    for a in animals:
        subj = a["subject"]
        vals = {"delta_mean": [], "delta_cov": [], "delta_full": []}
        ok = {"delta_mean": True, "delta_cov": True, "delta_full": True}
        for w in a["windows"]:
            arms = w["resolutions"][RES]["arms"]
            gm = window_gain(arms, s1)
            gc = window_gain(arms, s2)
            gf = window_full_gain(arms, s1, s2)
            if gm != gm:
                ok["delta_mean"] = False
            else:
                vals["delta_mean"].append(gm)
            if gc != gc:
                ok["delta_cov"] = False
            else:
                vals["delta_cov"].append(gc)
            if gf != gf:
                ok["delta_full"] = False
            else:
                vals["delta_full"].append(gf)
        for comp in comps:
            comps[comp][subj] = float(np.mean(vals[comp])) if ok[comp] and vals[comp] else float("nan")
    return comps


def judge_comparison(comp_vals: dict) -> dict:
    valid = {s: v for s, v in comp_vals.items() if v == v}
    n = len(valid)
    mean_gain = float(np.mean(list(valid.values()))) if valid else float("nan")
    if n >= 2 and all(v == list(valid.values())[0] for v in valid.values()) and len(set(valid.values())) == 1:
        w_stat, w_p = float("nan"), float("nan")
    elif n >= 2:
        try:
            res = wilcoxon(list(valid.values()), alternative="greater", zero_method="zsplit")
            w_stat, w_p = float(res.statistic), float(res.pvalue)
        except ValueError:
            w_stat, w_p = float("nan"), float("nan")
    else:
        w_stat, w_p = float("nan"), float("nan")
    uninformative = n < MIN_ANIMALS
    survives = (not uninformative) and mean_gain == mean_gain and mean_gain >= GAIN_THRESHOLD
    return {
        "n_valid_animals": n,
        "valid_animals": sorted(valid.keys()),
        "per_animal_gain": {s: round(v, 6) for s, v in sorted(valid.items())},
        "mean_gain": mean_gain,
        "uninformative_void": uninformative,
        "survives": survives,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p_one_sided": w_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    verify_parents(protocol)
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    animals = payload["analysis"]["animals"]

    k2 = {comp: judge_comparison(vals) for comp, vals in animal_comparisons(animals, 2).items()}
    k3 = {comp: judge_comparison(vals) for comp, vals in animal_comparisons(animals, 3).items()}

    close = all((not v["survives"]) for v in k2.values())
    decision = "HB_close" if close else "HB_open"
    survivors = [comp for comp, v in k2.items() if v["survives"]]

    out = {
        "schema": "magi-hg/m5b-analysis@1",
        "scored": False,
        "promotion": "none",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(args.protocol),
        "m5a_results_sha256": sha256(args.results),
        "decision": decision,
        "surviving_components": survivors,
        "K2_primary": k2,
        "K3_sensitivity": k3,
        "closure_rule": "HB_close iff no K2 comparison survives (mean gain >= 1% with >= 4 valid animals); uninformative-void counts toward closure",
    }
    text = json.dumps(out, indent=1, allow_nan=True)
    if args.write:
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"[M5-B] wrote {args.out} decision={decision}")
    else:
        print(text[:4000])
        print("[M5-B] dry run")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""M5-A coarse-graining x complexity significance stage (post-archive, scored=false).

Reads the frozen results archive and implements the pre-registered decision rules
verbatim from the protocol (`evaluation.hypotheses`):

- HM1: interaction main test. Spearman trend of gain_C1combined(R) and gain_C2(R)
  against the resolution order 100->250->500->1000 ms. H-A1 supported iff at least
  one family shows significant positive trend (Holm-adjusted p < 0.05 across the
  six animals) AND its gain at 100 ms exceeds 1%; H-A2 supported iff both families
  gain <= 1% or negative at 100 ms; otherwise undecided.
- HM2: resolution main effect within the linear family; descriptive.
- HM3: nested consistency K=3 minus K=2; reported as-is.

Implementation notes (analysis-stage interpretations, declared, not frozen):
- C1combined(R) per animal = max(gain_C1_mean_K2(R), gain_C1_cov_K2(R)) — the
  K=2 primary row, per prereg "K=2 main, K=3 sensitivity". The same combine at
  K=3 is reported separately as sensitivity.
- gain_C(R) = 1 - MSE_C(R) / MSE_C0(R) with MSE averaged over windows per animal
  (mean over the animal's 3 windows of window-level means; window-level means
  average per-origin MSE over origins).
- Spearman: per-animal rho across the four ordered resolutions, then a one-sided
  Wilcoxon signed-rank test (alternative: positive) across animals; Holm across
  the two families (C1combined, C2). Animals with a voided cell at any of the
  four resolutions cannot carry a complete trend: their rho is NaN and they drop
  out of the test (zero-tolerance quarantine downstream consequence).
- Voided cells are never imputed; gains involving them are NaN.

Usage:
  .venv/bin/python scripts/magi_hg_m5a_significance.py            # dry run
  .venv/bin/python scripts/magi_hg_m5a_significance.py --write    # writes analysis json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.stats as sst

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS = ROOT / "results/magi_hg/m5a_coarse_graining_v1_results.json"
DEFAULT_OUT = ROOT / "results/magi_hg/m5a_coarse_graining_v1_analysis.json"

RESOLUTIONS = [100, 250, 500, 1000]
ORDER_RANKS = np.asarray([1.0, 2.0, 3.0, 4.0])  # resolution order 100->250->500->1000


def _holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def _window_mse_mean(arm_row: dict) -> float:
    if arm_row.get("void") or "mse_mean" not in arm_row:
        return float("nan")
    return float(arm_row["mse_mean"])
    return float(arm_row["mse_mean"])

def animal_gains(animal: dict) -> dict:
    """Per (animal, resolution, arm-key) gain values, mean over windows.

    returns dict: gains[arm][res_idx] with NaN where any window is void.
    """
    arm_keys: set[str] = set()
    for w in animal["windows"]:
        for res in RESOLUTIONS:
            arm_keys.update(w["resolutions"][str(res)]["arms"].keys())
    gains: dict[str, list[float]] = {}
    mse0 = {}
    for res in RESOLUTIONS:
        means0 = [w["resolutions"][str(res)]["arms"]["C0"].get("mse_mean", float("nan"))
                  for w in animal["windows"]]
        mse0[res] = float(np.nanmean(means0)) if not any(np.isnan(means0)) else float("nan")
    for arm in sorted(arm_keys):
        vals = []
        for res in RESOLUTIONS:
            means = []
            for w in animal["windows"]:
                row = w["resolutions"][str(res)]["arms"].get(arm, {})
                means.append(_window_mse_mean(row))
            if any(np.isnan(means)) or np.isnan(mse0[res]) or mse0[res] <= 0:
                vals.append(float("nan"))
            else:
                vals.append(1.0 - float(np.mean(means)) / mse0[res])
        gains[arm] = vals
    return gains, mse0


def analyze(results: dict, results_path: Path = DEFAULT_RESULTS) -> dict:
    animals = results["animals"]
    n_animals = len(animals)
    per_animal: dict[str, dict] = {}
    for animal in animals:
        gains, mse0 = animal_gains(animal)
        per_animal[animal["subject"]] = {
            "gains": gains,
            "mse_c0_by_res": {str(r): mse0[r] for r in RESOLUTIONS},
        }

    # C1combined per animal: max over {C1_mean, C1_cov} at K2 (primary) and K3 (sensitivity)
    def combined(subject: str, K: int) -> list[float]:
        g = per_animal[subject]["gains"]
        vals = []
        for ri in range(4):
            cands = [g.get(f"C1_mean_K{K}", [float("nan")] * 4)[ri],
                     g.get(f"C1_cov_K{K}", [float("nan")] * 4)[ri]]
            vals.append(max(cands) if not all(np.isnan(cands)) else float("nan"))
        return vals

    def spearman_by_animal(family_vals: dict[str, list[float]]) -> tuple[list, float, float, float, int]:
        """returns (rhos, z_spearman_stat=None placeholder, wilcoxon stat, p_one_sided, n_used)"""
        rhos = []
        valid = []
        for subject, vals in family_vals.items():
            if any(np.isnan(vals)):
                rhos.append(None)
                continue
            rho, _ = sst.spearmanr(ORDER_RANKS, np.asarray(vals))
            rhos.append(float(rho))
            valid.append(float(rho))
        valid_arr = np.asarray(valid)
        n_used = int((valid_arr != 0).sum())
        if len(valid_arr) >= 2 and n_used >= 1 and not np.all(valid_arr == 0):
            try:
                stat, p = sst.wilcoxon(valid_arr, alternative="greater", zero_method="zsplit")
                return rhos, float(stat), float(p), len(valid_arr)
            except ValueError:
                return rhos, float("nan"), float("nan"), len(valid_arr)
        return rhos, float("nan"), float("nan"), len(valid_arr)

    subjects = [a["subject"] for a in animals]
    fam_k2 = {s: combined(s, 2) for s in subjects}
    fam_k3 = {s: combined(s, 3) for s in subjects}
    fam_c2 = {s: per_animal[s]["gains"].get("C2", [float("nan")] * 4) for s in subjects}

    rhos_c1k2, w_c1k2, p_c1k2, n_c1k2 = spearman_by_animal(fam_k2)
    rhos_c2, w_c2, p_c2, n_c2 = spearman_by_animal(fam_c2)

    raw_p = [p for p in (p_c1k2, p_c2) if not np.isnan(p)]
    if len(raw_p) == 2:
        holm = _holm(raw_p)
        holm_map = dict(zip(["C1combined_K2", "C2"], holm))
    elif len(raw_p) == 1:
        holm_map = {["C1combined_K2", "C2"][int(np.isnan(p_c1k2))]: raw_p[0]}
    else:
        holm_map = {}

    def gain100(family_vals):
        vals = [v[0] for v in family_vals.values() if not np.isnan(v[0])]
        return float(np.mean(vals)) if vals else float("nan")

    hm1 = {
        "C1combined_K2": {"rhos": dict(zip(subjects, rhos_c1k2)), "wilcoxon_stat": w_c1k2,
                          "p_one_sided": p_c1k2, "n_animals_used": n_c1k2,
                          "gain_100ms_mean": gain100(fam_k2),
                          "gain100_per_animal": {s: fam_k2[s][0] for s in subjects}},
        "C2": {"rhos": dict(zip(subjects, rhos_c2)), "wilcoxon_stat": w_c2,
               "p_one_sided": p_c2, "n_animals_used": n_c2,
               "gain_100ms_mean": gain100(fam_c2),
               "gain100_per_animal": {s: fam_c2[s][0] for s in subjects}},
        "holm_adjusted": holm_map,
    }
    # decision per frozen rule
    def supported_A1(fam_key):
        p_adj = holm_map.get(fam_key, float("nan"))
        g100 = hm1[fam_key]["gain_100ms_mean"]
        return bool(not np.isnan(p_adj) and p_adj < 0.05 and g100 > 0.01)

    a1 = supported_A1("C1combined_K2") or supported_A1("C2")
    g100s = [hm1["C1combined_K2"]["gain_100ms_mean"], hm1["C2"]["gain_100ms_mean"]]
    a2 = all((not np.isnan(g)) and g <= 0.01 for g in g100s) and len(g100s) == 2
    hm1["decision"] = "H-A1" if a1 else ("H-A2" if a2 else "undecided")

    # HM2: C0 gain of 100/250/500 over 1000 — descriptive
    hm2 = {}
    for subject in subjects:
        m0 = per_animal[subject]["mse_c0_by_res"]
        row = {}
        for r in (100, 250, 500):
            a, b = m0[str(r)], m0["1000"]
            row[str(r)] = (1.0 - a / b) if (a > 0 and b > 0) else float("nan")
        hm2[subject] = row

    # HM3: K3-K2 nested consistency for C1_mean/C1_cov
    hm3 = {}
    for subject in subjects:
        g = per_animal[subject]["gains"]
        row = {}
        for fam in ("C1_mean", "C1_cov"):
            d = [g.get(f"{fam}_K3", [float("nan")] * 4)[ri] - g.get(f"{fam}_K2", [float("nan")] * 4)[ri]
                 for ri in range(4)]
            row[fam] = d
        hm3[subject] = row

    # noise-matched control: C0 gain vs C0_noise_matched gain per resolution
    noise = {}
    for subject in subjects:
        row = {}
        animals_obj = [a for a in animals if a["subject"] == subject][0]
        for res in RESOLUTIONS:
            means0, means_nm = [], []
            for w in animals_obj["windows"]:
                a0 = w["resolutions"][str(res)]["arms"].get("C0", {})
                anm = w["resolutions"][str(res)]["arms"].get("C0_noise_matched", {})
                means0.append(_window_mse_mean(a0))
                means_nm.append(_window_mse_mean(anm) if anm else float("nan"))
            m0 = float(np.mean(means0)) if not any(np.isnan(means0)) else float("nan")
            mnm = float(np.mean(means_nm)) if not any(np.isnan(means_nm)) else float("nan")
            row[str(res)] = {"mse_c0": m0, "mse_c0_noise_matched": (mnm if res > 100 else None),
                             "ratio_nm_over_c0": (mnm / m0 if res > 100 and m0 > 0 and mnm == mnm else None)}
        noise[subject] = row

    # void census
    voids = []
    for a in animals:
        for w_idx, w in enumerate(a["windows"]):
            for res in RESOLUTIONS:
                for arm, row in w["resolutions"][str(res)]["arms"].items():
                    if row.get("void"):
                        voids.append({"subject": a["subject"], "window": w_idx, "resolution": res,
                                      "arm": arm, "reason": row["void_reason"]})

    # sensitivity: C1combined at K3
    rhos_c1k3, w_c1k3, p_c1k3, n_c1k3 = spearman_by_animal(fam_k3)

    return {
        "schema": "magi-hg/m5a-analysis@1",
        "scored": False,
        "promotion": "none",
        "results_sha256": hashlib.sha256(results_path.read_bytes()).hexdigest(),
        "n_animals": n_animals,
        "per_animal": per_animal,
        "HM1": hm1,
        "HM1_sensitivity_K3": {"rhos": dict(zip(subjects, rhos_c1k3)), "wilcoxon_stat": w_c1k3,
                               "p_one_sided": p_c1k3, "n_animals_used": n_c1k3,
                               "gain_100ms_mean": gain100(fam_k3)},
        "HM2_resolution_main_effect_linear": hm2,
        "HM3_nested_consistency_K3_minus_K2": hm3,
        "noise_matched_control": noise,
        "voided_cells": voids,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    out = analyze({"animals": payload["analysis"]["animals"]}, args.results)
    text = json.dumps(out, indent=1, allow_nan=True)
    if args.write:
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"[M5-A-significance] wrote {args.out}")
    else:
        print(text[:4000])
        print("[M5-A-significance] dry run")


if __name__ == "__main__":
    main()

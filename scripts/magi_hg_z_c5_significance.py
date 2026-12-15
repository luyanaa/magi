"""Generate the Z-P0-C5 paired significance artifact from the frozen results archive.

Contrasts are per-fish paired diffs inside one run archive. User-adjudicated execution
amendment (2026-12-16): om_med falls back to positive-entry median when the literal
38-channel median is 0 (44/44 fish-slices); HC2 reported under both the pre-registered
full-22-fish unit AND a positive-mismatch-slice sensitivity unit. Holm correction within
hypothesis family x slice.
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

SCHEMA = "magi_hg_z_p0_c5_significance/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
MAIN_SLICE = "primary_b180_m16"
DEFAULT_RESULTS = ROOT / "results/magi_hg/z_p0_c5_stable_routing_v1_results.json"
DEFAULT_OUT = ROOT / "results/magi_hg/z_p0_c5_significance_v1.json"


def _sign_test_p(wins: int, n_nz: int) -> float:
    if n_nz == 0:
        return float("nan")
    k = min(wins, n_nz - wins)
    cdf = sum(math.comb(n_nz, i) for i in range(0, k + 1)) / (2.0 ** n_nz)
    return float(min(1.0, 2.0 * cdf))


def _wilcoxon_p(diffs: list[float]) -> float:
    nz = [d for d in diffs if d != 0.0]
    if len(nz) < 2:
        return float("nan")
    try:
        from scipy import stats as sst

        return float(sst.wilcoxon(nz).pvalue)
    except Exception:
        return float("nan")


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (pvals[i] if pvals[i] == pvals[i] else 1.0))
    out = [float("nan")] * m
    running = 0.0
    for rank, i in enumerate(order):
        p = pvals[i]
        if p != p:
            continue
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[i] = float(running)
    return out


def _spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    try:
        from scipy import stats as sst

        r = sst.spearmanr(x, y)
        return float(r.statistic), float(r.pvalue)
    except Exception:
        return float("nan"), float("nan")


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return float(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


def _arm(rows: dict, fname: str, skey: str, arm: str, k: int, metric: str) -> float:
    return float(rows[fname]["slices"][skey]["arms"][arm][str(k)][metric])


def _arm_pt(rows: dict, fname: str, skey: str, arm: str, metric: str) -> float:
    """B-arm single-point metric (stored under key '38' — full-set configuration)."""
    return float(rows[fname]["slices"][skey]["arms"][arm]["38"][metric])


def _contrast(diffs: list[float], direction: str) -> dict:
    n = len(diffs)
    nz = [d for d in diffs if d != 0.0]
    if direction == "lower":
        wins = sum(1 for d in diffs if d < 0)
    else:
        wins = sum(1 for d in diffs if d > 0)
    return {
        "n": n,
        "n_nonzero": len(nz),
        "wins": wins,
        "median_diff": _median(diffs),
        "mean_diff": float(sum(diffs) / n) if n else float("nan"),
        "sign_p": _sign_test_p(wins, len(nz)),
        "wilcoxon_p": _wilcoxon_p(diffs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = payload["analysis"]["rows"]
    fnames = sorted(rows.keys(), key=lambda s: int(s.replace("fish", "")))
    nfish = len(fnames)

    out = {
        "schema": SCHEMA,
        "created_utc": payload.get("created_utc"),
        "source_results": str(args.results.relative_to(ROOT)),
        "source_results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
        "scored": False,
        "no_promotion": True,
        "n_fish": nfish,
        "execution_amendments": {
            "om_med_zero_fallback": "user-adjudicated 2026-12-16: om_med = positive-entry median when literal 38ch median == 0 (44/44 degenerate)",
            "hc2_dual_unit": "user-adjudicated: HC2 reported on full-22-fish (pre-registered) AND positive-mismatch-slice sensitivity unit",
        },
        "slices": {},
    }

    for skey in SLICES:
        sl: dict = {"contrasts": {}, "families": {}}

        # ---- HC1: A1 vs A0 non-inferiority (diff = A1 - A0; lower better)
        for metric, k, direction, tag in (
            ("online_r_real", 24, "lower", "online_k24"),
            ("gap30_r_real", 24, "lower", "gap30_k24"),
        ):
            diffs = [_arm(rows, f, skey, "C5-A1", k, metric) - _arm(rows, f, skey, "C5-A0", k, metric) for f in fnames]
            sl["contrasts"][f"HC1_A1_vs_A0_{tag}"] = _contrast(diffs, direction)

        # ---- HC2: B1 vs B0, T-Utilize single point; dual unit
        for unit, tag in (("full22", "full22"), ("positive", "posmismatch")):
            fish_sel = fnames
            if unit == "positive":
                fish_sel = [f for f in fnames if any(v > 0 for v in rows[f]["slices"][skey]["weights"]["om_diag_pos"])]
            for metric, direction in (("online_r_real", "lower"), ("spon_joint_nll", "lower")):
                diffs = [_arm_pt(rows, f, skey, "C5-B1", metric) - _arm_pt(rows, f, skey, "C5-B0", metric) for f in fish_sel]
                c = _contrast(diffs, direction)
                c["unit"] = unit
                c["n_unit"] = len(fish_sel)
                sl["contrasts"][f"HC2_B1_vs_B0_{metric}_{tag}"] = c

        # ---- HC3: consensus stability vs single-shot + risk non-inferiority
        stab_pairs = []
        for f in fnames:
            stab = rows[f]["slices"][skey]["stability"]
            stab_pairs.append((float(stab["stab_jaccard_consensus_loo"]), float(stab["stab_jaccard_mis_full_lam1"])))
        sd = [c - g for c, g in stab_pairs]
        sl["contrasts"]["HC3_stability_consensus_vs_greedy"] = _contrast(sd, "higher")
        sl["contrasts"]["HC3_stability_consensus_vs_greedy"]["degenerate_ceiling"] = all(g == 1.0 for _, g in stab_pairs)
        diffs = [_arm(rows, f, skey, "C5-C1", 24, "online_r_real") - _arm(rows, f, skey, "C5-A0", 24, "online_r_real") for f in fnames]
        sl["contrasts"]["HC3_risk_C1_vs_A0_online_k24"] = _contrast(diffs, "lower")

        # ---- HC4: Spearman stability vs risk across fish
        xs = [g for _, g in stab_pairs]
        ys = [_arm(rows, f, skey, "C5-C1", 24, "online_r_real") for f in fnames]
        rho, p = _spearman(xs, ys)
        sl["contrasts"]["HC4_spearman_stab_vs_risk"] = {
            "rho": rho, "p": p, "n": nfish, "two_tailed": True,
            "zero_variance_note": "greedy stab_jaccard is constant 1.0 across fish — Spearman undefined/degenerate",
        }

        # ---- descriptive: validation behavior, A2 candidate value, HC5 B1 vs B2, k_eff
        a1_choices = [rows[f]["slices"][skey]["validation"]["A1"]["chosen"] for f in fnames]
        a1_fb = [bool(rows[f]["slices"][skey]["validation"]["A1"]["fallback_triggered"]) for f in fnames]
        c2_choices = [rows[f]["slices"][skey]["validation"]["C2"]["chosen"] for f in fnames]
        keff1 = [float(rows[f]["slices"][skey]["k_eff"]["B1"]) for f in fnames]
        sl["descriptive"] = {
            "A1_choice_counts": {c: a1_choices.count(c) for c in sorted(set(a1_choices))},
            "A1_fallback_rate": float(sum(a1_fb) / len(a1_fb)),
            "C2_choice_counts": {c: c2_choices.count(c) for c in sorted(set(c2_choices))},
            "k_eff_B1_mean": float(sum(keff1) / len(keff1)),
            "k_eff_B1_min": float(min(keff1)),
            "k_eff_B1_max": float(max(keff1)),
        }
        diffs = [_arm(rows, f, skey, "C5-A2", 24, "online_r_real") - _arm(rows, f, skey, "C5-A0", 24, "online_r_real") for f in fnames]
        sl["descriptive"]["A2_vs_A0_online_k24"] = _contrast(diffs, "lower")
        diffs = [_arm_pt(rows, f, skey, "C5-B2", "online_r_real") - _arm_pt(rows, f, skey, "C5-B1", "online_r_real") for f in fnames]
        sl["descriptive"]["HC5_B2_vs_B1_online"] = _contrast(diffs, "lower")
        diffs = [_arm(rows, f, skey, "C5-C2", 24, "online_r_real") - _arm(rows, f, skey, "C5-A0", 24, "online_r_real") for f in fnames]
        sl["descriptive"]["C2_vs_A0_online_k24"] = _contrast(diffs, "lower")

        # ---- Holm within hypothesis families
        fam: dict[str, list[str]] = {}
        for cname in sl["contrasts"]:
            fam.setdefault(cname.split("_")[0], []).append(cname)
        for fcode, cnames in fam.items():
            ps = [sl["contrasts"][c].get("wilcoxon_p", float("nan")) for c in cnames]
            adj = _holm(ps)
            for c, a in zip(cnames, adj):
                sl["contrasts"][c]["wilcoxon_holm_p"] = a
        sl["families"] = {k: v for k, v in fam.items()}
        out["slices"][skey] = sl

    text = json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    print(f"[C5-significance] sha256 = {hashlib.sha256(text.encode()).hexdigest()}")
    if args.write:
        if args.out.exists():
            raise FileExistsError(f"significance artifact exists: {args.out}")
        args.out.write_text(text, encoding="utf-8")
        print(f"[C5-significance] wrote {args.out}")
    else:
        print("[C5-significance] dry run")


if __name__ == "__main__":
    main()

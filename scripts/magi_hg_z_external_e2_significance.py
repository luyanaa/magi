"""Generate the Z-External-E2 timeshift-validation significance artifact from the frozen results archive.

Implements the frozen prereg criteria verbatim (docs/MAGI_HG_Z_EXTERNAL_E2_TIMESHIFT.zh-CN.md section 4):
  HE1: tail paired mean diff of (A1 - A0) must have the SAME SIGN as the original (+0.0132, positive).
  HE2: tail win-rate direction: share of negative nonzero diffs (B1 - B0) >= 50%.
  HE3: descriptive only, never enters the verdict.
  Verdict: HE1 and HE2 both reproduce -> "time-shift reproduction (bounded)"; either fails ->
  "bounded extrapolation". Direction criteria primary over significance; Wilcoxon/sign tests
  Holm-corrected within family reported as supporting evidence only.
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

SCHEMA = "magi_hg_z_external_e2_significance/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
MAIN_SLICE = "primary_b180_m16"
DEFAULT_RESULTS = ROOT / "results/magi_hg/z_external_e2_timeshift_v1_results.json"
DEFAULT_C5_RESULTS = ROOT / "results/magi_hg/z_p0_c5_stable_routing_v1_results.json"
DEFAULT_OUT = ROOT / "results/magi_hg/z_external_e2_significance_v1.json"

# frozen original conclusions (C5 archive) — reference values.
# NOTE: HE1's original sign is SLICE-DEPENDENT (primary +0.0132 / sensitivity negative);
# the reference sign is recomputed per-slice from the C5 archive, not hardcoded.
C5_ORIGINAL = {
    "HE1_mean_diff_A1_minus_A0_primary": +0.0132,
    "HE2_sensitive_unit_negative_share": 12.0 / 13.0,
    "HE3_mean_diff_primary": +0.0237,
    "HE3_mean_diff_sensitivity": -0.039,
}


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


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return float(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)


def _arm(rows: dict, fname: str, skey: str, arm: str, k: int, metric: str) -> float:
    return float(rows[fname]["slices"][skey]["arms"][arm][str(k)][metric])


def _arm_pt(rows: dict, fname: str, skey: str, arm: str, metric: str) -> float:
    return float(rows[fname]["slices"][skey]["arms"][arm]["38"][metric])


def _contrast(diffs: list[float], direction: str) -> dict:
    n = len(diffs)
    nz = [d for d in diffs if d != 0.0]
    if direction == "lower":
        wins = sum(1 for d in diffs if d < 0)
    else:
        wins = sum(1 for d in diffs if d > 0)
    neg_share_nz = (sum(1 for d in nz if d < 0) / len(nz)) if nz else float("nan")
    return {
        "n": n,
        "n_nonzero": len(nz),
        "wins": wins,
        "median_diff": _median(diffs),
        "mean_diff": float(sum(diffs) / n) if n else float("nan"),
        "negative_share_nonzero": neg_share_nz,
        "sign_p": _sign_test_p(wins, len(nz)),
        "wilcoxon_p": _wilcoxon_p(diffs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--c5-results", type=Path, default=DEFAULT_C5_RESULTS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    rows = payload["analysis"]["rows"]
    fnames = sorted(rows.keys(), key=lambda s: int(s.replace("fish", "")))
    nfish = len(fnames)
    c5_payload = json.loads(args.c5_results.read_text(encoding="utf-8"))
    c5_rows = c5_payload["analysis"]["rows"]

    out = {
        "schema": SCHEMA,
        "created_utc": payload.get("created_utc"),
        "source_results": str(args.results.relative_to(ROOT)),
        "source_results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
        "c5_reference_results_sha256": hashlib.sha256(args.c5_results.read_bytes()).hexdigest(),
        "scored": False,
        "no_promotion": True,
        "n_fish": nfish,
        "c5_original_reference": dict(C5_ORIGINAL),
        "slices": {},
    }

    verdicts: dict[str, dict] = {}
    for skey in SLICES:
        sl: dict = {"contrasts": {}, "he4": {}, "descriptive": {}}

        # ---- HE1: A1 - A0, online_r_real @ k24 and gap30_r_real @ k24
        # per-slice original mean recomputed from the frozen C5 archive (sign is the reference)
        orig_diffs_online = [
            float(c5_rows[f]["slices"][skey]["arms"]["C5-A1"]["24"]["online_r_real"]) - float(c5_rows[f]["slices"][skey]["arms"]["C5-A0"]["24"]["online_r_real"])
            for f in fnames if f in c5_rows
        ]
        orig_mean_online = float(sum(orig_diffs_online) / len(orig_diffs_online)) if orig_diffs_online else float("nan")
        orig_sign = bool(orig_mean_online > 0)
        for metric, tag in (("online_r_real", "online_k24"), ("gap30_r_real", "gap30_k24")):
            diffs = [_arm(rows, f, skey, "C5-A1", 24, metric) - _arm(rows, f, skey, "C5-A0", 24, metric) for f in fnames]
            c = _contrast(diffs, "lower")
            c["original_mean_diff"] = orig_mean_online
            c["same_sign_as_original"] = bool((c["mean_diff"] > 0) == orig_sign)
            sl["contrasts"][f"HE1_A1_minus_A0_{tag}"] = c

        # ---- HE2: B1 - B0 single point; full22 + positive-mismatch sensitive unit
        for unit, tag in (("full22", "full22"), ("positive", "posmismatch")):
            fish_sel = fnames
            if unit == "positive":
                fish_sel = [f for f in fnames if any(v > 0 for v in rows[f]["slices"][skey]["weights"]["om_diag_pos"])]
            for metric in ("online_r_real", "spon_joint_nll"):
                diffs = [_arm_pt(rows, f, skey, "C5-B1", metric) - _arm_pt(rows, f, skey, "C5-B0", metric) for f in fish_sel]
                c = _contrast(diffs, "lower")
                c["unit"] = unit
                c["n_unit"] = len(fish_sel)
                c["reproduced_direction"] = bool(c["negative_share_nonzero"] >= 0.5) if c["negative_share_nonzero"] == c["negative_share_nonzero"] else None
                sl["contrasts"][f"HE2_B1_minus_B0_{metric}_{tag}"] = c

        # ---- HE3: C1 - A0 descriptive
        for metric, tag in (("online_r_real", "online_k24"), ("gap30_r_real", "gap30_k24")):
            diffs = [_arm(rows, f, skey, "C5-C1", 24, metric) - _arm(rows, f, skey, "C5-A0", 24, metric) for f in fnames]
            c = _contrast(diffs, "lower")
            c["descriptive_only"] = True
            sl["contrasts"][f"HE3_C1_minus_A0_{tag}"] = c

        # ---- HE4: validation-selection mechanism revalidation agreement
        agree_a1 = sum(1 for f in fnames if rows[f]["slices"][skey]["he4"]["agree_A1"])
        agree_c2 = sum(1 for f in fnames if rows[f]["slices"][skey]["he4"]["agree_C2"])
        sl["he4"] = {
            "validation_window_block_rows": [80, 120],
            "agree_A1_rate": float(agree_a1 / nfish),
            "agree_C2_rate": float(agree_c2 / nfish),
            "n_fish": nfish,
            "per_fish": {f: {"A1": rows[f]["slices"][skey]["he4"]["chosen_A1_tail"], "A1_orig": rows[f]["slices"][skey]["he4"]["chosen_A1_orig"], "C2": rows[f]["slices"][skey]["he4"]["chosen_C2_tail"], "C2_orig": rows[f]["slices"][skey]["he4"]["chosen_C2_orig"]} for f in fnames},
        }

        # ---- descriptive: regime-shift evidence (absolute A0 level vs C5 archive), arm means
        a0_tail = [_arm(rows, f, skey, "C5-A0", 24, "online_r_real") for f in fnames]
        a0_orig = []
        a1_orig = []
        b1b0_orig = []
        for f in fnames:
            if f in c5_rows:
                a0_orig.append(float(c5_rows[f]["slices"][skey]["arms"]["C5-A0"]["24"]["online_r_real"]))
                a1_orig.append(float(c5_rows[f]["slices"][skey]["arms"]["C5-A1"]["24"]["online_r_real"]))
                b1b0_orig.append(float(c5_rows[f]["slices"][skey]["arms"]["C5-B1"]["38"]["online_r_real"]) - float(c5_rows[f]["slices"][skey]["arms"]["C5-B0"]["38"]["online_r_real"]))
        a0_tail_mean = float(sum(a0_tail) / len(a0_tail))
        a0_orig_mean = float(sum(a0_orig) / len(a0_orig)) if a0_orig else float("nan")
        sl["descriptive"] = {
            "A0_online_k24_tail_mean": a0_tail_mean,
            "A0_online_k24_orig_mean": a0_orig_mean,
            "A0_regime_shift_delta": float(a0_tail_mean - a0_orig_mean) if a0_orig == a0_orig else float("nan"),
            "A1_minus_A0_orig_mean_recomputed": float(sum(a1_orig) / len(a1_orig) - a0_orig_mean) if a0_orig else float("nan"),
            "B1_minus_B0_orig_mean_recomputed": float(sum(b1b0_orig) / len(b1b0_orig)) if b1b0_orig else float("nan"),
        }

        # ---- Holm within HE families (supporting evidence only)
        fam: dict[str, list[str]] = {}
        for cname in sl["contrasts"]:
            fam.setdefault(cname.split("_")[0], []).append(cname)
        for fcode, cnames in fam.items():
            ps = [sl["contrasts"][c].get("wilcoxon_p", float("nan")) for c in cnames]
            adj = _holm(ps)
            for c, a in zip(cnames, adj):
                sl["contrasts"][c]["wilcoxon_holm_p"] = a
        out["slices"][skey] = sl

        # ---- verdict logic (frozen prereg): primary uses online_k24 for HE1,
        # positive-mismatch sensitive unit online_r_real for HE2 (mirrors original verdict basis)
        he1 = sl["contrasts"]["HE1_A1_minus_A0_online_k24"]
        he2 = sl["contrasts"]["HE2_B1_minus_B0_online_r_real_posmismatch"]
        he1_rep = bool(he1["same_sign_as_original"])
        he2_rep = bool(he2["reproduced_direction"])
        verdicts[skey] = {
            "HE1_reproduced": he1_rep,
            "HE1_evidence": {"tail_mean_diff": he1["mean_diff"], "original_mean_diff": he1["original_mean_diff"], "tail_wilcoxon_holm_p": he1.get("wilcoxon_holm_p")},
            "HE2_reproduced": he2_rep,
            "HE2_evidence": {"tail_negative_share_nonzero": he2["negative_share_nonzero"], "n_nonzero": he2["n_nonzero"], "n_unit": he2["n_unit"], "original_negative_share": C5_ORIGINAL["HE2_sensitive_unit_negative_share"], "tail_median_diff": he2["median_diff"], "tail_wilcoxon_holm_p": he2.get("wilcoxon_holm_p")},
            "verdict": ("time-shift reproduction (bounded)" if (he1_rep and he2_rep) else "bounded extrapolation"),
        }
    out["verdicts"] = verdicts
    out["verdict_primary_slice"] = verdicts[MAIN_SLICE]["verdict"]

    text = json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    print(f"[E2-significance] sha256 = {hashlib.sha256(text.encode()).hexdigest()}")
    if args.write:
        if args.out.exists():
            raise FileExistsError(f"significance artifact exists: {args.out}")
        args.out.write_text(text, encoding="utf-8")
        print(f"[E2-significance] wrote {args.out}")
    else:
        print("[E2-significance] dry run")


if __name__ == "__main__":
    main()

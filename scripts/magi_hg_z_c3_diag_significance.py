"""Generate the Z-P0-C3-Diagnostic paired significance artifact from the frozen results archive.

Contrasts are per-fish paired diffs inside one run archive (columns x CD modes x k grid).
Coverage contrasts are operationalized as distance-to-nominal (|cov - nominal|): positive diff
= candidate coverage closer to nominal than reference (= "回拢" as pre-registered in
docs/MAGI_HG_Z_P0_C3_DIAGNOSTIC.zh-CN.md HD1/HD2/HD3). Risk/NLL contrasts use the usual
direction convention. Holm correction within hypothesis family x slice.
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

SCHEMA = "magi_hg_z_p0_c3_diag_significance/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
MAIN_SLICE = "primary_b180_m16"
COLUMNS = ("raw", "r_a3")
NOMINAL = {"spon_cov90": 0.90, "spon_cov95": 0.95}

# metric -> direction: "lower" error-like, "higher" coverage-like
METRICS = {
    "online_r_real": "lower",
    "gap30_r_real": "lower",
    "spon_joint_nll": "lower",
}
COV_METRICS = ("spon_cov90", "spon_cov95")
DECOMP_METRICS = (
    "spon_nll_decomp_pred_mean_bias",
    "spon_nll_decomp_post_state_cov",
    "spon_nll_decomp_process_noise",
    "spon_nll_decomp_probe_obs_noise",
    "spon_nll_decomp_total",
)

# (label, cand, ref) — hypothesis family prefix drives Holm grouping
CONTRASTS = (
    ("HD1_scale_cd1_vs_cd0", "CD-1", "CD-0"),
    ("HD2_decouple_cd2_vs_cd0", "CD-2", "CD-0"),
    ("HDX_filter_vs_score_cd1_vs_cd2", "CD-1", "CD-2"),
)


def _sign_test_p(wins: int, n_nz: int) -> float:
    """Exact two-sided sign test p-value (binomial, p=0.5) on non-zero diffs only."""
    if n_nz == 0:
        return float("nan")
    k = min(wins, n_nz - wins)
    cdf = sum(math.comb(n_nz, i) for i in range(0, k + 1)) / (2.0 ** n_nz)
    return float(min(1.0, 2.0 * cdf))


def _wilcoxon_p(diffs: list[float]) -> float:
    """Wilcoxon signed-rank via scipy (exact for small n, normal approx otherwise)."""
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
        if p != p:  # nan
            continue
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[i] = float(running)
    return out


def _get(rows: dict, fname: str, skey: str, col: str, mode: str, k: int, metric: str) -> float:
    return float(rows[fname]["slices"][skey]["columns"][col][mode][str(k)][metric])


def _contrast(rows: dict, cand: str, ref: str, skey: str, col: str, k: int, metric: str,
              label: str, covdist_mode: bool = False) -> dict | None:
    diffs: list[float] = []
    wins = 0
    n = 0
    n_nz = 0
    for fname in rows:
        try:
            vc = _get(rows, fname, skey, col, cand, k, metric)
            vr = _get(rows, fname, skey, col, ref, k, metric)
        except (KeyError, TypeError, ValueError):
            continue
        if math.isnan(vc) or math.isnan(vr):
            continue
        if covdist_mode:
            # distance-to-nominal: positive diff = candidate closer to nominal (回拢)
            nom = NOMINAL[metric]
            vc, vr = abs(vc - nom), abs(vr - nom)
            direction = "lower"
        else:
            direction = METRICS.get(metric, "lower")
        d = (vr - vc) if direction == "lower" else (vc - vr)  # positive = cand better
        diffs.append(d)
        n += 1
        if d != 0.0:
            n_nz += 1
        if d > 0.0:
            wins += 1
    if n == 0:
        return None
    mean_d = sum(diffs) / n
    sd = math.sqrt(sum((d - mean_d) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    dsor = sorted(diffs)
    med = dsor[n // 2] if n % 2 else 0.5 * (dsor[n // 2 - 1] + dsor[n // 2])
    cohen = mean_d / sd if sd > 0.0 else float("nan")
    t_stat = (mean_d / (sd / math.sqrt(n))) if sd > 0.0 else float("nan")
    try:
        from scipy import stats as sst

        p_t = float(2.0 * sst.t.sf(abs(t_stat), df=n - 1)) if not math.isnan(t_stat) else float("nan")
    except Exception:
        p_t = float("nan")
    return {
        "label": label,
        "slice": skey,
        "column": col,
        "k": int(k),
        "cand": cand,
        "ref": ref,
        "metric": metric,
        "direction": "toward_nominal" if covdist_mode else direction,
        "n": n,
        "wins": wins,
        "mean_diff": float(mean_d),
        "median_diff": float(med),
        "cohen_dz": float(cohen),
        "n_nz": n_nz,
        "n_ties": n - n_nz,
        "p_sign": _sign_test_p(wins, n_nz) if n_nz > 0 else float("nan"),
        "p_wilcoxon": _wilcoxon_p(diffs),
        "p_t": p_t,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    raw = args.results.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    rows = data["analysis"]["rows"]
    fish = list(rows.keys())
    k_grid = [4, 8, 16, 24, 32, 38]

    contrasts: list[dict] = []
    for label, cand, ref in CONTRASTS:
        for skey in SLICES:
            sens = skey != MAIN_SLICE
            for col in COLUMNS:
                for k in k_grid:
                    for metric in METRICS:
                        # online/gap rows at k=38 are order-independent degenerate ties -> drop
                        if metric in ("online_r_real", "gap30_r_real") and k == 38:
                            continue
                        tag = f"{label}{' sens' if sens else ''} {col} k{k} {metric.replace('spon_joint_', '').replace('_r_real', '')}"
                        c = _contrast(rows, cand, ref, skey, col, k, metric, tag)
                        if c is not None:
                            contrasts.append(c)
                    # coverage contrasts exist only at k in {24, 38}; distance-to-nominal mode
                    if k not in (24, 38):
                        continue
                    for metric in COV_METRICS:
                        tag = f"{label}{' sens' if sens else ''} {col} k{k} {metric}_covdist"
                        c = _contrast(rows, cand, ref, skey, col, k, metric, tag, covdist_mode=True)
                        if c is not None:
                            contrasts.append(c)
                    # NLL decomposition attribution at k in {24, 38}
                    for metric in DECOMP_METRICS:
                        tag = f"{label}{' sens' if sens else ''} {col} k{k} {metric.replace('spon_nll_decomp_', 'dec_')}"
                        c = _contrast(rows, cand, ref, skey, col, k, metric, tag)
                        if c is not None:
                            contrasts.append(c)

    # Holm within each hypothesis family x slice x column
    families: dict[str, list[int]] = {}
    for i, c in enumerate(contrasts):
        fam = c["label"].split(" ")[0] + "|" + c["slice"] + "|" + c["column"]
        families.setdefault(fam, []).append(i)
    for fam, idxs in families.items():
        pv = [contrasts[i]["p_wilcoxon"] for i in idxs]
        adj = _holm(pv)
        for j, i in enumerate(idxs):
            contrasts[i]["p_wilcoxon_holm"] = adj[j]

    artifact = {
        "schema": SCHEMA,
        "source_results_sha256": hashlib.sha256(raw).hexdigest(),
        "n_fish": len(fish),
        "diff_convention": "positive = cand better; coverage contrasts are distance-to-nominal "
        "(positive = candidate closer to nominal coverage, i.e. 回拢 as pre-registered)",
        "correction": "holm_within_hypothesis_family_x_slice_x_column",
        "note": "sign test and Wilcoxon computed on non-zero diffs only (n_nz); ties reported as n_ties; "
        "online/gap rows at k=38 dropped (order-independent degenerate ties); "
        "coverage and decomposition contrasts only at k in {24,38}; "
        "HDX_filter_vs_score_cd1_vs_cd2 separates filter-side (CD-1) from scoring-side (CD-2) attribution",
        "contrasts": contrasts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=1, ensure_ascii=False) + "\n")
    print(f"[Z-P0-C3-Diag-sig] {len(contrasts)} contrasts -> {args.out}")
    keys = [
        ("HD1_scale_cd1_vs_cd0", "r_a3", 24, "spon_cov90_covdist"),
        ("HD2_decouple_cd2_vs_cd0", "r_a3", 24, "spon_cov90_covdist"),
        ("HD1_scale_cd1_vs_cd0", "r_a3", 24, "joint_nll"),
        ("HD2_decouple_cd2_vs_cd0", "raw", 24, "joint_nll"),
    ]
    for c in contrasts:
        if (c["label"].split(" ")[0], c["column"], c["k"]) and c["slice"] == MAIN_SLICE:
            for lab, col, k, met in keys:
                if c["label"].startswith(lab) and c["column"] == col and c["k"] == k and c["metric"] in met:
                    print(f"  {c['label']:52s} mean={c['mean_diff']:+.4f} wins={c['wins']}/{c['n']} "
                          f"pS={c['p_sign']:.4f} pW={c['p_wilcoxon']:.4f} pWH={c.get('p_wilcoxon_holm', float('nan')):.4f}")


if __name__ == "__main__":
    main()

"""Generate the Z-P0-C3 paired significance artifact from the frozen results archive.

Contrasts follow the pre-registered hypotheses H1-H5 (docs/MAGI_HG_Z_P0_C3_UNIFIED_PROB.zh-CN.md):
  H1: C3-3 vs C3-1 (joint advantage, online + NLL + coverage)
  H3: C3-3 vs C3-2 (calibration x probability-law interaction)
  H4: C3-3 vs C3-4 (VB approximation distortion vs RBPF reference)
  H5: C3-3 vs C3-5 (heavy-tail necessity vs operational assimilator)
  H0-mech: C3-0 vs C3-1 (sanity: pure calibration delta) reported descriptively.

diff_convention: positive = first-listed candidate better. For error metrics (r_real, nll,
rmse family) better = smaller; for coverage better = larger. Wins counted accordingly.
k=38 rows are order-independent for online metrics but NLL/coverage guardrails remain
meaningful at k=38 (same k full set); we keep k=38 only for probabilistic/generation metrics
and drop degenerate online rows at k=38.

Usage:
    .venv/bin/python scripts/magi_hg_z_c3_significance.py \
        --results results/magi_hg/z_p0_c3_unified_prob_v1_results.json \
        --out results/magi_hg/z_p0_c3_significance_v1.json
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

SCHEMA = "magi_hg_z_p0_c4_significance/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
MAIN_SLICE = "primary_b180_m16"

# metric -> direction: "lower" error-like, "higher" coverage-like
METRICS = {
    "online_r_real": "lower",
    "gap30_r_real": "lower",
    "spon_joint_nll": "lower",
    "spon_cov90": "higher",
    "spon_cov95": "higher",
    "log_psd_rmse": "lower",
    "acf_rmse": "lower",
    "spatial_cov_rmse": "lower",
    "preq_nll": "lower",
}
# whitening metrics use absolute-ACF: positive diff = candidate whiter (|acf| smaller)
WHITEN_METRICS = ("innov_acf1", "innov_acf3", "innov_acf6", "innov_xcov1_off")
GUARD_METRICS = ("spon_joint_nll", "spon_cov90", "spon_cov95")
GEN_METRICS = ("log_psd_rmse", "acf_rmse", "spatial_cov_rmse")

CONTRASTS = (
    ("H2_transfer_c41_vs_c40", "C4-1", "C4-0"),
    ("H4_structure_c42_vs_c41", "C4-2", "C4-1"),
    ("H4_structure_c42_vs_c40", "C4-2", "C4-0"),
    ("H6_problaw_c43_vs_c41", "C4-3", "C4-1"),
)
WHITEN_CONTRASTS = (
    ("H1_whiten_c41_vs_c40", "C4-1", "C4-0"),
    ("H4_whiten_c42_vs_c41", "C4-2", "C4-1"),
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
    ds = [d for d in diffs if d != 0.0]
    n = len(ds)
    if n < 8:
        return float("nan")
    try:
        from scipy import stats as sst

        return float(sst.wilcoxon(ds, method="auto", zero_method="wilcox").pvalue)
    except Exception:
        return float("nan")


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: (math.inf if math.isnan(pvals[i]) else pvals[i]))
    out = [float("nan")] * m
    running = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if math.isnan(p):
            out[idx] = float("nan")
            continue
        adj = min(1.0, (m - rank) * p)
        running = max(running, adj)
        out[idx] = float(running)
    return out


def _contrast(rows: dict, cand: str, ref: str, skey: str, k: int, metric: str, label: str, abs_mode: bool = False) -> dict | None:
    direction = "lower" if abs_mode else METRICS[metric]
    diffs: list[float] = []
    wins = 0
    n = 0
    n_nz = 0
    for fname, row in rows.items():
        try:
            vc = float(row["slices"][skey]["arms"][cand][str(k)][metric])
            vr = float(row["slices"][skey]["arms"][ref][str(k)][metric])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isnan(vc) or math.isnan(vr):
            continue
        if abs_mode:
            vc, vr = abs(vc), abs(vr)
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
    var_d = sd * sd
    cohen = mean_d / sd if sd > 0.0 else float("nan")
    t_stat = (mean_d / (sd / math.sqrt(n))) if sd > 0.0 else float("nan")
    # normal approx two-sided p for t (large-n); scipy used when available
    try:
        from scipy import stats as sst

        p_t = float(2.0 * sst.t.sf(abs(t_stat), df=n - 1)) if not math.isnan(t_stat) else float("nan")
    except Exception:
        p_t = float("nan")
    return {
        "label": label,
        "slice": skey,
        "k": int(k),
        "cand": cand,
        "ref": ref,
        "metric": metric,
        "direction": direction,
        "n": n,
        "wins": wins,
        "mean_diff": float(mean_d),
        "median_diff": float(med),
        "var_diff": float(var_d),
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
    for label, cand, ref in WHITEN_CONTRASTS:
        for skey in SLICES:
            sens = skey != MAIN_SLICE
            for k in k_grid:
                for metric in WHITEN_METRICS:
                    if metric == "innov_xcov1_off" and not label.startswith("H4"):
                        continue  # cross-channel whitening is an H4 (lowrank) readout
                    if metric != "innov_xcov1_off" and label.startswith("H4"):
                        pass  # keep per-channel acf in H4 too
                    tag = f"{label}{' sens' if sens else ''} k{k} {metric}"
                    c = _contrast(rows, cand, ref, skey, k, metric, tag, abs_mode=True)
                    if c is not None:
                        contrasts.append(c)
    for label, cand, ref in CONTRASTS:
        for skey in SLICES:
            sens = skey != MAIN_SLICE
            for k in k_grid:
                for metric, _dir in METRICS.items():
                    # guardrail metrics exist only at k in {24, 38}; generation only at k=38
                    if metric in GUARD_METRICS and k not in (24, 38):
                        continue
                    if metric == "preq_nll":
                        pass  # available at all k
                    if metric in GEN_METRICS and k != 38:
                        continue
                    # online rows at k=38 are order-independent: degenerate ties -> drop
                    if metric in ("online_r_real", "gap30_r_real") and k == 38:
                        continue
                    tag = f"{label}{' sens' if sens else ''} k{k} {metric.replace('spon_', '').replace('_r_real', '')}"
                    c = _contrast(rows, cand, ref, skey, k, metric, tag)
                    if c is not None:
                        contrasts.append(c)

    # Holm within each hypothesis family x slice (main slice family reported separately)
    families: dict[str, list[int]] = {}
    for i, c in enumerate(contrasts):
        fam = c["label"].split(" k")[0]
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
        "diff_convention": "positive = cand better (lower for error metrics, higher for coverage)",
        "correction": "holm_within_hypothesis_family_and_slice",
        "note": "sign test and Wilcoxon computed on non-zero diffs only (n_nz); ties reported as n_ties; "
        "all-tie rows yield p_sign=p_wilcoxon=null. online/gap rows at k=38 dropped (order-independent degenerate ties); "
        "guardrails only at k in {24,38}; generation only at k=38; k38 NLL/coverage retained "
        "(probabilistic law differs across arms even at full set)",
        "contrasts": contrasts,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=1, ensure_ascii=False) + "\n")
    print(f"[Z-P0-C4-sig] {len(contrasts)} contrasts -> {args.out}")
    main_rows = [c for c in contrasts if c["slice"] == MAIN_SLICE and c["metric"] in ("online_r_real", "spon_joint_nll") and c["k"] == 24]
    for c in main_rows:
        print(f"  {c['label']:44s} mean={c['mean_diff']:+.4f} wins={c['wins']}/{c['n']} pW={c['p_wilcoxon']:.4f}")


if __name__ == "__main__":
    main()

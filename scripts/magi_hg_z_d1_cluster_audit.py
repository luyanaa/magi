"""Fish-level cluster audit for the archived Z-P0-D1 scaling significance.

The pre-registered significance artifact treated the 528 cross-replicate-median
rows per slice (22 fish x 6 n x 4 |S|, |S|=1 excluded) as independent OLS /
Spearman observations.  This audit does NOT modify the pre-registered result;
it quantifies how fish-level clustering changes the precision and direction of
the HD1/HD2 conclusions using only the archived results JSON:

  * cluster-robust (CR1, clustered by fish) 95% CIs for the OLS slopes;
  * fish-cluster bootstrap percentile CIs (resample 22 fish with replacement);
  * fish-level per-animal slopes and per-animal Spearman trends (t / Wilcoxon);
  * within-fish demeaned OLS slopes with CR1 CIs;
  * cluster-bootstrap CIs for the pooled Spearman correlations.

CLI: python scripts/magi_hg_z_d1_cluster_audit.py --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sst

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA = "magi_hg.z_p0_d1_cluster_audit/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
WINDOWS_N = (20, 30, 60, 120, 180, 420)
BANK_SIZES = (1, 16, 256, 1024, 4096)
DEFAULT_RESULTS = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_results.json"
DEFAULT_SIG = ROOT / "results/magi_hg/z_p0_d1_scaling_significance_v1.json"
DEFAULT_OUT = ROOT / "results/magi_hg/z_p0_d1_scaling_cluster_audit_v1.json"
BOOT_SEED = 20261217
N_BOOT = 5000
N_BOOT_SPEARMAN = 2000


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ols(X: np.ndarray, y: np.ndarray) -> dict:
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    sigma2 = float(resid @ resid) / max(dof, 1)
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    tcrit = float(sst.t.ppf(0.975, max(dof, 1)))
    return {
        "beta": beta,
        "se": se,
        "ci95": np.stack([beta - tcrit * se, beta + tcrit * se], axis=1),
        "resid": resid,
        "dof": dof,
        "n": n,
    }


def _cluster_robust(X: np.ndarray, y: np.ndarray, clusters: np.ndarray) -> dict:
    """CR1 cluster-robust covariance with small-sample and df corrections."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    uniq = np.unique(clusters)
    G = len(uniq)
    meat = np.zeros((k, k), dtype=float)
    for g in uniq:
        mask = clusters == g
        score = X[mask].T @ u[mask]
        meat += np.outer(score, score)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    cov = bread @ meat @ bread * scale
    se = np.sqrt(np.diag(cov))
    tcrit = float(sst.t.ppf(0.975, max(G - 1, 1)))
    return {
        "beta": beta,
        "se_cr1": se,
        "ci95_cr1": np.stack([beta - tcrit * se, beta + tcrit * se], axis=1),
        "n_clusters": G,
        "df_t": G - 1,
        "tcrit": tcrit,
        "cov_cr1": cov.tolist(),
    }


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    r = sst.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def _percentile_ci(samples: np.ndarray) -> list[float]:
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--significance", type=Path, default=DEFAULT_SIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    sig = json.loads(args.significance.read_text(encoding="utf-8"))
    rows = payload["analysis"]["rows"]
    fnames = sorted(rows.keys(), key=lambda s: int(s.replace("fish", "")))
    nfish = len(fnames)
    rng = np.random.default_rng(BOOT_SEED)

    out_slices: dict = {}
    for skey in SLICES:
        eps0 = float(sig["slices"][skey]["eps0"])
        # cross-replicate medians per fish x n x bank, matching significance script
        med = np.full((nfish, len(WINDOWS_N), len(BANK_SIZES)), np.nan)
        for fi, fname in enumerate(fnames):
            exc = np.asarray(rows[fname]["slices"][skey]["excess"], dtype=float)  # (rep, n, bank)
            med[fi] = np.median(exc, axis=0)

        # regression rows: exclude bank_idx 0 (|S|=1)
        y_list, n_list, logS_list, fish_list = [], [], [], []
        for fi in range(nfish):
            for ni in range(len(WINDOWS_N)):
                for bi in range(1, len(BANK_SIZES)):
                    y_list.append(med[fi, ni, bi])
                    n_list.append(float(WINDOWS_N[ni]))
                    logS_list.append(float(np.log(BANK_SIZES[bi])))
                    fish_list.append(fi)
        y_med = np.array(y_list)
        n_arr = np.array(n_list)
        logS_arr = np.array(logS_list)
        fish_arr = np.array(fish_list)
        y = np.log(y_med + eps0)
        X = np.column_stack([np.ones_like(n_arr), np.log(n_arr), np.log(logS_arr)])

        base = _ols(X, y)
        cr = _cluster_robust(X, y, fish_arr)
        # verify point estimates against archived significance artifact
        archived = sig["slices"][skey]["HD2"]
        point_match = {
            "beta_n_diff_vs_archived": float(base["beta"][1] - archived["beta_n"]),
            "beta_S_diff_vs_archived": float(base["beta"][2] - archived["beta_S"]),
        }

        # fish-cluster bootstrap for OLS slopes (resample fish with replacement)
        boot_beta = np.empty((N_BOOT, 2), dtype=float)
        boot_w = np.empty((N_BOOT, 2), dtype=float)  # within-fish demeaned slopes
        # Demean the two slopes (drop the constant column, which becomes zero).
        Xslope = X[:, 1:3].copy()
        yd_full = y.copy()
        Xd_full = Xslope.copy()
        for fi in range(nfish):
            mask = fish_arr == fi
            Xd_full[mask] = Xslope[mask] - Xslope[mask].mean(axis=0)
            yd_full[mask] = y[mask] - y[mask].mean()
        for b in range(N_BOOT):
            pick = rng.integers(0, nfish, size=nfish)
            # stack selected fish rows
            idx = np.concatenate([np.where(fish_arr == fi)[0] for fi in pick])
            Xb = X[idx]
            yb = y[idx]
            bb, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
            boot_beta[b] = bb[1:3]
            Xdb = Xd_full[idx]
            ydb = yd_full[idx]
            wb, *_ = np.linalg.lstsq(Xdb, ydb, rcond=None)
            boot_w[b] = wb[0:2]

        # within-fish demeaned OLS (fish fixed effects) + CR1
        within = _ols(Xd_full, yd_full)
        within_cr = _cluster_robust(Xd_full, yd_full, fish_arr)

        # per-fish slopes and per-fish Spearman trends
        per_fish_beta = []
        per_fish_rho_n = []
        per_fish_rho_S = []
        for fi in range(nfish):
            mask = fish_arr == fi
            bfi, *_ = np.linalg.lstsq(X[mask], y[mask], rcond=None)
            per_fish_beta.append([float(bfi[1]), float(bfi[2])])
            rn, _ = _spearman(n_arr[mask], y[mask])
            rS, _ = _spearman(logS_arr[mask], y[mask])
            per_fish_rho_n.append(rn)
            per_fish_rho_S.append(rS)
        per_fish_beta = np.array(per_fish_beta)
        rho_n_fish = np.array(per_fish_rho_n)
        rho_S_fish = np.array(per_fish_rho_S)

        def fish_level_summary(vals: np.ndarray) -> dict:
            n = len(vals)
            mean = float(vals.mean())
            sd = float(vals.std(ddof=1))
            se_mean = sd / math.sqrt(n)
            tcrit = float(sst.t.ppf(0.95, n - 1))  # 90% two-sided for descriptive? also report 95
            tcrit95 = float(sst.t.ppf(0.975, n - 1))
            try:
                w_two = sst.wilcoxon(vals, alternative="two-sided")
                wp_two = float(w_two.pvalue)
            except ValueError:
                wp_two = float("nan")
            try:
                w_pos = sst.wilcoxon(vals, alternative="greater")
                wp_pos = float(w_pos.pvalue)
            except ValueError:
                wp_pos = float("nan")
            try:
                w_neg = sst.wilcoxon(vals, alternative="less")
                wp_neg = float(w_neg.pvalue)
            except ValueError:
                wp_neg = float("nan")
            return {
                "n_fish": int(n),
                "mean": mean,
                "median": float(np.median(vals)),
                "sd": sd,
                "se_mean": float(se_mean),
                "ci95_mean_t": [float(mean - tcrit95 * se_mean), float(mean + tcrit95 * se_mean)],
                "min": float(vals.min()),
                "max": float(vals.max()),
                "n_negative": int((vals < 0).sum()),
                "n_positive": int((vals > 0).sum()),
                "wilcoxon_p_two_sided": wp_two,
                "wilcoxon_p_greater": wp_pos,
                "wilcoxon_p_less": wp_neg,
                "_tcrit90": tcrit,
            }

        # pooled Spearman and fish-cluster bootstrap CI
        sp_n = _spearman(n_arr, y)
        sp_S = _spearman(logS_arr, y)
        # Fast rank-based Spearman with fixed design: resampling fish changes pooled
        # rank of y, so recompute per bootstrap (only N_BOOT_SPEARMAN draws).
        boot_rho_n = np.empty(N_BOOT_SPEARMAN)
        boot_rho_S = np.empty(N_BOOT_SPEARMAN)
        for b in range(N_BOOT_SPEARMAN):
            pick = rng.integers(0, nfish, size=nfish)
            idx = np.concatenate([np.where(fish_arr == fi)[0] for fi in pick])
            boot_rho_n[b] = sst.spearmanr(n_arr[idx], y[idx]).statistic
            boot_rho_S[b] = sst.spearmanr(logS_arr[idx], y[idx]).statistic

        # Compare CR1 CI coverage of theoretical half-exponents
        def _covers(ci, val):
            return bool(ci[0] <= val <= ci[1])

        cr_n = cr["ci95_cr1"][1].tolist()
        cr_S = cr["ci95_cr1"][2].tolist()
        boot_n_ci = _percentile_ci(boot_beta[:, 0])
        boot_S_ci = _percentile_ci(boot_beta[:, 1])
        audit_hd2 = {
            "cr1_ci_beta_n": cr_n,
            "cr1_ci_beta_S": cr_S,
            "cr1_covers_minus_half": _covers(cr_n, -0.5),
            "cr1_covers_plus_half": _covers(cr_S, 0.5),
            "boot_ci95_beta_n": boot_n_ci,
            "boot_ci95_beta_S": boot_S_ci,
            "boot_covers_minus_half": _covers(boot_n_ci, -0.5),
            "boot_covers_plus_half": _covers(boot_S_ci, 0.5),
            "cr1_pass": bool(_covers(cr_n, -0.5) and _covers(cr_S, 0.5)),
            "boot_pass": bool(_covers(boot_n_ci, -0.5) and _covers(boot_S_ci, 0.5)),
        }
        audit_hd1 = {
            "pooled_spearman_excess_vs_n": {"rho": sp_n[0], "p_asymptotic": sp_n[1],
                                             "cluster_boot_ci95": _percentile_ci(boot_rho_n)},
            "pooled_spearman_excess_vs_logS": {"rho": sp_S[0], "p_asymptotic": sp_S[1],
                                                "cluster_boot_ci95": _percentile_ci(boot_rho_S)},
            "fish_level_rho_vs_n": fish_level_summary(rho_n_fish),
            "fish_level_rho_vs_logS": fish_level_summary(rho_S_fish),
            "direction_robust": bool(
                np.all(rho_n_fish < 0) and np.all(rho_S_fish > 0)
                and _percentile_ci(boot_rho_n)[1] < 0
                and _percentile_ci(boot_rho_S)[0] > 0
            ),
        }
        # remove internal helper key
        audit_hd1["fish_level_rho_vs_n"].pop("_tcrit90", None)
        audit_hd1["fish_level_rho_vs_logS"].pop("_tcrit90", None)

        out_slices[skey] = {
            "eps0": eps0,
            "n_rows": int(len(y)),
            "n_clusters": nfish,
            "rows_per_fish": int(len(y) // nfish),
            "baseline_ols": {
                "beta": [float(x) for x in base["beta"]],
                "se": [float(x) for x in base["se"]],
                "ci95": base["ci95"].tolist(),
                "beta_n": float(base["beta"][1]),
                "beta_S": float(base["beta"][2]),
                "ci95_beta_n": base["ci95"][1].tolist(),
                "ci95_beta_S": base["ci95"][2].tolist(),
                "archived_point_match": point_match,
            },
            "cluster_robust_cr1": {
                "se": [float(x) for x in cr["se_cr1"]],
                "ci95_beta_n": cr_n,
                "ci95_beta_S": cr_S,
                "df_t": cr["df_t"],
                "tcrit": cr["tcrit"],
                "se_inflation_vs_ols": [float(cr["se_cr1"][i] / base["se"][i]) for i in range(3)],
            },
            "cluster_bootstrap": {
                "n_boot": N_BOOT,
                "seed": BOOT_SEED,
                "beta_n_boot_se": float(boot_beta[:, 0].std(ddof=1)),
                "beta_S_boot_se": float(boot_beta[:, 1].std(ddof=1)),
                "ci95_beta_n": boot_n_ci,
                "ci95_beta_S": boot_S_ci,
            },
            "within_fish_demeaned_ols": {
                "beta_n": float(within["beta"][0]),
                "beta_S": float(within["beta"][1]),
                "se_cr1": [float(within_cr["se_cr1"][0]), float(within_cr["se_cr1"][1])],
                "ci95_cr1_beta_n": within_cr["ci95_cr1"][0].tolist(),
                "ci95_cr1_beta_S": within_cr["ci95_cr1"][1].tolist(),
                "boot_ci95_beta_n": _percentile_ci(boot_w[:, 0]),
                "boot_ci95_beta_S": _percentile_ci(boot_w[:, 1]),
            },
            "fish_level_slopes": {
                "beta_n": fish_level_summary(per_fish_beta[:, 0]),
                "beta_S": fish_level_summary(per_fish_beta[:, 1]),
            },
            "hd1_cluster_audit": audit_hd1,
            "hd2_cluster_audit": audit_hd2,
            "per_fish": {
                fnames[fi]: {
                    "beta_n": float(per_fish_beta[fi, 0]),
                    "beta_S": float(per_fish_beta[fi, 1]),
                    "rho_n": float(rho_n_fish[fi]),
                    "rho_logS": float(rho_S_fish[fi]),
                } for fi in range(nfish)
            },
        }
        out_slices[skey]["fish_level_slopes"]["beta_n"].pop("_tcrit90", None)
        out_slices[skey]["fish_level_slopes"]["beta_S"].pop("_tcrit90", None)

    out = {
        "schema": SCHEMA,
        "created_utc": sig.get("created_utc"),
        "source_results": str(args.results),
        "source_results_sha256": _sha(args.results),
        "source_significance": str(args.significance),
        "source_significance_sha256": _sha(args.significance),
        "settings": {
            "cluster_unit": "fish (22 clusters, 24 rows per fish per slice)",
            "bootstrap": "resample fish clusters with replacement (nonparametric percentile)",
            "n_boot": N_BOOT,
            "n_boot_spearman": N_BOOT_SPEARMAN,
            "seed": BOOT_SEED,
            "note": ("Audit only; does not alter the pre-registered HD1-HD4 verdicts. "
                     "CR1 uses finite-sample correction G/(G-1)*(N-1)/(N-K) and t(G-1) critical values."),
        },
        "slices": out_slices,
    }
    text = json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    print(text[:5000])
    if args.write:
        args.out.write_text(text, encoding="utf-8")
        print(f"[Z-D1-cluster-audit] wrote {args.out}")


if __name__ == "__main__":
    main()

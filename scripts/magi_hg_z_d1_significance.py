"""Generate the Z-P0-D1 scaling significance artifact from the frozen results archive.

Implements the pre-registered HD1-HD4 evaluation:
- HD1: monotone trends (Spearman) of excess in n and |S| at the cross-replicate-median level,
  Holm-corrected within the hypothesis family, per slice.
- HD2: OLS regression log(excess+eps0) = c + beta_n log n + beta_S log log|S| with 95% CIs;
  theory passes iff CI(beta_n) covers -0.5 AND CI(beta_S) covers +0.5.
- HD3: form discrimination by leave-one-fish-out R2 vs alternatives
  (a) no-bank term: log excess = c' + beta'_n log n;
  (b) inverse form: excess = c'' + gamma/n (linear in 1/n, no log).
- HD4: descriptive sigma calibration — regression intercept-implied noise scale vs
  measured single-policy MC std at n=420.
eps0 = half the global minimum positive excess (computed before regression, per frozen protocol).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA = "magi_hg_z_p0_d1_significance/v1"
SLICES = ("primary_b180_m16", "sensitivity_b120_m16")
WINDOWS_N = (20, 30, 60, 120, 180, 420)
BANK_SIZES = (1, 16, 256, 1024, 4096)
DEFAULT_RESULTS = ROOT / "results/magi_hg/z_p0_d1_scaling_v1_results.json"
DEFAULT_OUT = ROOT / "results/magi_hg/z_p0_d1_scaling_significance_v1.json"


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


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scipy import stats as sst

    r = sst.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def _ols(X: np.ndarray, y: np.ndarray) -> dict:
    """OLS with coefficient covariance; returns beta, se, ci95 per column."""
    n, k = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = n - k
    sigma2 = float(resid @ resid) / max(dof, 1)
    XtX_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    from scipy import stats as sst

    tcrit = float(sst.t.ppf(0.975, max(dof, 1)))
    ci = np.stack([beta - tcrit * se, beta + tcrit * se], axis=1)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
    return {"beta": beta, "se": se, "ci95": ci, "resid": resid, "r2_insample": r2, "dof": dof, "n": n}


def build_design(excess_med: np.ndarray, n_vec: np.ndarray, logS_vec: np.ndarray, eps0: float) -> tuple[np.ndarray, np.ndarray]:
    """Main regression design: rows (n x |S| excluding |S|=1), columns [1, log n, log log|S|]."""
    y = np.log(excess_med + eps0)
    X = np.column_stack([np.ones_like(n_vec), np.log(n_vec), np.log(logS_vec)])
    return X, y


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
    nw = len(WINDOWS_N)
    nb = len(BANK_SIZES)

    out_slices: dict[str, dict] = {}
    for skey in SLICES:
        # collect cross-replicate-median excess per (fish, n_idx, bank_idx)
        # archive layout: rows[fish]["slices"][skey]["excess"][rep][n_idx][bank_idx]
        med = np.full((nfish, nw, nb), np.nan)  # cross-rep medians
        n_zero_samples = 0
        n_samples = 0
        for fi, fname in enumerate(fnames):
            sl = rows[fname]["slices"][skey]
            exc = np.asarray(sl["excess"], dtype=float)  # (rep, nw, nb)
            med[fi] = np.median(exc, axis=0)
            n_zero_samples += int((exc == 0.0).sum())
            n_samples += exc.size
        # eps0: half of global min positive excess across ALL samples in this slice
        all_pos = []
        for fname in fnames:
            exc = np.asarray(rows[fname]["slices"][skey]["excess"], dtype=float).ravel()
            pos = exc[exc > 0]
            if pos.size:
                all_pos.append(pos.min())
        eps0 = 0.5 * min(all_pos) if all_pos else 1e-12

        # regression rows: exclude bank_idx 0 (|S|=1, mechanical zero)
        rows_x, rows_y, rows_fish, rows_n, rows_logS = [], [], [], [], []
        for fi in range(nfish):
            for ni in range(nw):
                for bi in range(1, nb):
                    rows_x.append(fi)
                    rows_y.append(med[fi, ni, bi])
                    rows_fish.append(fi)
                    rows_n.append(float(WINDOWS_N[ni]))
                    rows_logS.append(float(np.log(BANK_SIZES[bi])))
        y_arr = np.array(rows_y)
        n_arr = np.array(rows_n)
        logS_arr = np.array(rows_logS)
        fish_arr = np.array(rows_fish)

        X, y = build_design(y_arr, n_arr, logS_arr, eps0)
        fit = _ols(X, y)

        # HD1: spearman trends at fish x (n,|S|) median level — direction tests
        # trend in n: for each (bank), spearman(excess, n) pooled over fish; pool all rows
        sp_n = _spearman(n_arr, y_arr)
        sp_S = _spearman(logS_arr, y_arr)
        pvals = [sp_n[1], sp_S[1]]
        holm = _holm(pvals)

        # HD2
        beta_n, beta_S = float(fit["beta"][1]), float(fit["beta"][2])
        ci_n = fit["ci95"][1].tolist()
        ci_S = fit["ci95"][2].tolist()
        hd2_pass = bool(ci_n[0] <= -0.5 <= ci_n[1] and ci_S[0] <= 0.5 <= ci_S[1])

        # HD3: alternatives — all comparisons on the COMMON linear excess scale:
        # leave-one-fish-out predictions are back-transformed to excess units before scoring,
        # since R2 is not comparable across different target transforms.
        def lofo_common_scale(Xd, yd, fish, transform):
            preds_lin = np.full_like(yd, np.nan, dtype=float)
            for f in np.unique(fish):
                tr = fish != f
                te = fish == f
                beta, *_ = np.linalg.lstsq(Xd[tr], yd[tr], rcond=None)
                preds_lin[te] = transform(Xd[te] @ beta)
            resid = y_arr - preds_lin  # scored against TRUE linear-scale medians
            ss_tot = float(((y_arr - y_arr.mean()) ** 2).sum())
            r2 = 1.0 - float(resid @ resid) / ss_tot if ss_tot > 0 else float("nan")
            return {"r2_lofo_common_scale": r2, "mse_lofo_common_scale": float((resid**2).mean())}

        Xa = np.column_stack([np.ones_like(n_arr), np.log(n_arr)])
        # full and no-bank-term models: fit in log scale, back-transform exp(pred) - eps0
        lofo_full = lofo_common_scale(X, y, fish_arr, lambda p: np.exp(p) - eps0)
        lofo_alt_a = lofo_common_scale(Xa, y, fish_arr, lambda p: np.exp(p) - eps0)
        # inverse form: excess ~ c + gamma/n, fit directly in linear scale
        inv_x = np.column_stack([np.ones_like(n_arr), 1.0 / n_arr])
        if float((y_arr > 0).sum()) > X.shape[1] + 2:
            lofo_inv = lofo_common_scale(inv_x, y_arr, fish_arr, lambda p: p)
        else:
            lofo_inv = {"r2_lofo_common_scale": float("nan"), "mse_lofo_common_scale": float("nan")}

        # HD4: sigma calibration — intercept c at reference point; report implied scale ratio vs measured MC std
        # measured per-fish-slice mc std at n=420 archived in device selfcheck if present
        mc_stds = []
        for fname in fnames:
            sc = rows[fname]["slices"][skey].get("device_selfcheck", {})
            v = sc.get("mc_rep_std_n420")
            if v is not None:
                mc_stds.append(float(v))
        hd4 = {
            "intercept": float(fit["beta"][0]),
            "mc_rep_std_n420_median": float(np.median(mc_stds)) if mc_stds else float("nan"),
            "note": "descriptive only; no pass criterion",
        }

        hd1_pass = bool(sp_n[0] < 0 and sp_S[0] > 0 and all(h < 0.05 for h in holm))
        out_slices[skey] = {
            "eps0": eps0,
            "zero_sample_fraction": n_zero_samples / max(n_samples, 1),
            "HD1": {
                "spearman_excess_vs_n": {"rho": sp_n[0], "p": sp_n[1], "holm_p": holm[0], "expected_direction": "negative"},
                "spearman_excess_vs_logS": {"rho": sp_S[0], "p": sp_S[1], "holm_p": holm[1], "expected_direction": "positive"},
                "pass": hd1_pass,
            },
            "HD2": {
                "beta_n": beta_n, "ci95_beta_n": ci_n, "covers_minus_half": bool(ci_n[0] <= -0.5 <= ci_n[1]),
                "beta_S": beta_S, "ci95_beta_S": ci_S, "covers_plus_half": bool(ci_S[0] <= 0.5 <= ci_S[1]),
                "pass": hd2_pass,
            },
            "HD3": {
                "r2_insample_full": fit["r2_insample"],
                "lofo_r2_full": lofo_full,
                "lofo_r2_no_bank_term": lofo_alt_a,
                "lofo_r2_inverse_form": lofo_inv,
                "note": "no pass criterion — theory allowed to lose",
            },
            "HD4": hd4,
            "regression_n_rows": int(len(y_arr)),
        }

    out = {
        "schema": SCHEMA,
        "created_utc": payload.get("created_utc"),
        "source_results": str(args.results),
        "source_results_sha256": hashlib.sha256(args.results.read_bytes()).hexdigest(),
        "n_fish": nfish,
        "windows_n": list(WINDOWS_N),
        "bank_sizes": list(BANK_SIZES),
        "regression_level": "cross-replicate median per (fish x slice x n x |S|); |S|=1 excluded",
        "slices": out_slices,
    }
    text = json.dumps(out, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    print(text[:4000])
    if args.write:
        args.out.write_text(text, encoding="utf-8")
        print(f"[Z-P0-D1-significance] wrote {args.out}")
    else:
        print("[Z-P0-D1-significance] dry run")


if __name__ == "__main__":
    main()

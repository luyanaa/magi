"""Zero-download in-archive QC-4 statistical reanalysis for H1-Cov-Dist-Rep.

Reads the frozen `results/magi_hg/h1_cov_dist_rep_v1_results.json` archive
(verifying its SHA-256), replaces naive centered-intercept / iid-SE inference
with subject-equal, cluster-robust (CR1, G=7), between/within FD decomposed,
fixed low-motion reference, and recipient/donor dyadic diagnostics, and writes
`results/magi_hg/h1_cov_qc4_reanalysis_v1_results.json` without modifying any
frozen artifact.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import fmean, median

import numpy as np
from scipy.stats import binomtest, t as student_t, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_RESULTS_PATH = REPO_ROOT / "results/magi_hg/h1_cov_dist_rep_v1_results.json"
FROZEN_RESULTS_SHA256 = "926c716ed8ad066a8d042904e1f0a6b7037503080fbba274c0e1df88407d514c"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results/magi_hg/h1_cov_qc4_reanalysis_v1_results.json"

TARGET_SESSIONS = [
    "ses-func05",
    "ses-func06",
    "ses-func07",
    "ses-func08",
    "ses-func09",
    "ses-func10",
]

CONTRAST_SPECS: list[tuple[str, str, bool]] = [
    ("corr_own__gauss_raw", "corr_swap__gauss_raw", True),
    ("corr_own__dir_spec_cov90", "corr_swap__dir_spec_cov90", True),
    ("corr_own__dir_spec_wide_cov90", "corr_swap__dir_spec_wide_cov90", True),
    ("corr_own__student_t_cov90", "corr_swap__student_t_cov90", True),
    ("corr_own__frozen_dir_spec_cov90", "corr_swap__frozen_dir_spec_cov90", True),
    ("corr_own__frozen_student_t_cov90", "corr_swap__frozen_student_t_cov90", False),
    ("corr_own__dir_spec_cov90", "corr_own__gauss_raw", True),
    ("corr_own__dir_spec_wide_cov90", "corr_own__gauss_raw", True),
    ("corr_own__student_t_cov90", "corr_own__gauss_raw", True),
    ("corr_own__frozen_student_t_cov90", "corr_own__gauss_raw", False),
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _t_ci_and_p(est: float, se: float, df: int) -> tuple[float | None, float | None, list[float] | None]:
    if not np.isfinite(se) or se <= 1e-18 or df < 1:
        return None, None, None
    t_val = float(est / se)
    p_val = float(2.0 * student_t.sf(abs(t_val), df=df))
    crit = float(student_t.ppf(0.975, df=df))
    return t_val, p_val, [float(est - crit * se), float(est + crit * se)]


def fit_ols_with_cr1(
    y: np.ndarray,
    x_mat: np.ndarray,
    clusters: list[str] | np.ndarray,
    col_names: list[str] | None = None,
    n_absorbed_fe: int = 0,
) -> dict:
    """Fit OLS and compute naive iid and Liang-Zeger CR1 cluster-robust SEs.

    CR1 small-sample adjustment:
      V_cr1 = (G / (G - 1)) * ((N - 1) / (N - K_eff))
              * (X'X)^-1 * sum_g (X_g' e_g)(e_g' X_g) * (X'X)^-1
    where K_eff = K + n_absorbed_fe.
    """
    y = np.asarray(y, dtype=float)
    x_mat = np.asarray(x_mat, dtype=float)
    n, k = x_mat.shape
    _require(y.shape == (n,), f"y shape {y.shape} incompatible with x_mat {x_mat.shape}")
    _require(len(clusters) == n, f"clusters len {len(clusters)} != {n}")

    uniq_clusters = list(dict.fromkeys(clusters))
    g_cnt = len(uniq_clusters)
    _require(g_cnt >= 2, "need at least 2 clusters for CR1")

    k_eff = k + int(n_absorbed_fe)
    dof_naive = max(n - k_eff, 1)
    beta, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    resid = y - x_mat @ beta
    rss = float(np.sum(resid * resid))
    tss = float(np.sum((y - np.mean(y)) ** 2)) if n_absorbed_fe == 0 else float(np.sum(y * y))
    r2 = float(1.0 - rss / tss) if tss > 1e-18 else 0.0

    xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
    sigma2 = rss / dof_naive
    cov_naive = sigma2 * xtx_inv

    meat = np.zeros((k, k), dtype=float)
    for cl in uniq_clusters:
        mask = np.asarray([c == cl for c in clusters], dtype=bool)
        xg_e = x_mat[mask].T @ resid[mask]
        meat += np.outer(xg_e, xg_e)
    cr1_scale = (g_cnt / (g_cnt - 1)) * ((n - 1) / dof_naive)
    cov_cr1 = cr1_scale * (xtx_inv @ meat @ xtx_inv)

    se_naive = np.sqrt(np.maximum(np.diag(cov_naive), 0.0))
    se_cr1 = np.sqrt(np.maximum(np.diag(cov_cr1), 0.0))

    names = col_names if col_names is not None else [f"x{j}" for j in range(k)]
    _require(len(names) == k, "col_names length mismatch")

    coef_table = {}
    for j, name in enumerate(names):
        b = float(beta[j])
        sn = float(se_naive[j])
        sc = float(se_cr1[j])
        tn, pn, cin = _t_ci_and_p(b, sn, dof_naive)
        tc, pc, cic = _t_ci_and_p(b, sc, g_cnt - 1)
        coef_table[name] = {
            "estimate": b,
            "se_naive": sn,
            "t_naive": tn,
            "p_naive": pn,
            "ci95_naive": cin,
            "se_cr1": sc,
            "t_cr1": tc,
            "p_cr1_df_g_minus_1": pc,
            "ci95_cr1_df_g_minus_1": cic,
        }

    return {
        "n": int(n),
        "k": int(k),
        "n_clusters": int(g_cnt),
        "n_absorbed_fe": int(n_absorbed_fe),
        "dof_naive": int(dof_naive),
        "dof_cr1": int(g_cnt - 1),
        "r2": r2,
        "coefficients": coef_table,
        "cov_naive": cov_naive.tolist(),
        "cov_cr1": cov_cr1.tolist(),
        "_beta_vec": beta,
        "_cov_naive_mat": cov_naive,
        "_cov_cr1_mat": cov_cr1,
    }


def _strip_private(fit_res: dict) -> dict:
    return {k: v for k, v in fit_res.items() if not k.startswith("_")}


def predict_at_reference(fit_res: dict, x_ref: np.ndarray) -> dict:
    """Evaluate linear contrast x_ref^T beta with naive and CR1 SEs."""
    x_ref = np.asarray(x_ref, dtype=float)
    beta = fit_res["_beta_vec"]
    cov_naive = fit_res["_cov_naive_mat"]
    cov_cr1 = fit_res["_cov_cr1_mat"]
    est = float(x_ref @ beta)
    se_naive = float(np.sqrt(max(float(x_ref @ cov_naive @ x_ref), 0.0)))
    se_cr1 = float(np.sqrt(max(float(x_ref @ cov_cr1 @ x_ref), 0.0)))
    tn, pn, cin = _t_ci_and_p(est, se_naive, int(fit_res["dof_naive"]))
    tc, pc, cic = _t_ci_and_p(est, se_cr1, int(fit_res["dof_cr1"]))
    return {
        "predicted": est,
        "se_naive": se_naive,
        "t_naive": tn,
        "p_naive": pn,
        "ci95_naive": cin,
        "se_cr1": se_cr1,
        "t_cr1": tc,
        "p_cr1_df_g_minus_1": pc,
        "ci95_cr1_df_g_minus_1": cic,
    }


def _summary_stats(arr: np.ndarray) -> dict:
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "sd": float(np.std(arr, ddof=1)),
    }


def compute_subject_paired_and_loso(
    days: list[dict],
    subjects: list[str],
    targets: list[str],
    cand: str,
    ref: str,
) -> dict:
    """Compute subject-equal paired difference, exact nonparametric tests, and strict LOSO."""
    by_key = {(d["subject"], d["session"]): d for d in days}
    subj_means: dict[str, float] = {}
    subj_medians: dict[str, float] = {}
    all_vals: list[float] = []
    for s in subjects:
        vals = [float(by_key[s, t]["scores"][cand]["joint_nll"] - by_key[s, t]["scores"][ref]["joint_nll"]) for t in targets]
        subj_means[s] = float(fmean(vals))
        subj_medians[s] = float(median(vals))
        all_vals.extend(vals)

    vec = np.array([subj_means[s] for s in subjects], dtype=float)
    med_vec = np.array([subj_medians[s] for s in subjects], dtype=float)
    g_cnt = len(subjects)
    mean_subj = float(np.mean(vec))
    sd_subj = float(np.std(vec, ddof=1))
    se_subj = float(sd_subj / np.sqrt(g_cnt))
    t_subj, p_subj, ci_subj = _t_ci_and_p(mean_subj, se_subj, g_cnt - 1)

    k_neg_subj = int(np.sum(vec < 0.0))
    sign_p = float(binomtest(k_neg_subj, g_cnt, 0.5, alternative="two-sided").pvalue)
    wilcoxon_p = float(wilcoxon(vec, alternative="two-sided", method="exact").pvalue)

    # Strict 7-fold LOSO (for corr_own vs corr_swap, exclude dropped donor too)
    is_swap = ref.startswith("corr_swap__")
    fam = ref.split("__", 1)[1] if is_swap else None
    loso_mean_by_drop: dict[str, float] = {}
    loso_median_by_drop: dict[str, float] = {}
    for s_drop in subjects:
        rem = [s for s in subjects if s != s_drop]
        rem_means = []
        rem_medians = []
        for s in rem:
            s_vals = []
            for t in targets:
                day_row = by_key[s, t]
                c_val = float(day_row["scores"][cand]["joint_nll"])
                if is_swap:
                    r_val = float(fmean([day_row["scores"][f"corr_swap__{don}__{fam}"]["joint_nll"] for don in rem if don != s]))
                else:
                    r_val = float(day_row["scores"][ref]["joint_nll"])
                s_vals.append(c_val - r_val)
            rem_means.append(float(fmean(s_vals)))
            rem_medians.append(float(median(s_vals)))
        loso_mean_by_drop[s_drop] = float(fmean(rem_means))
        loso_median_by_drop[s_drop] = float(fmean(rem_medians))

    loso_vals = list(loso_mean_by_drop.values())
    return {
        "n_subjects": g_cnt,
        "n_days": len(all_vals),
        "subject_6day_means": subj_means,
        "subject_6day_medians": subj_medians,
        "equal_subject_mean": mean_subj,
        "equal_subject_median": float(np.mean(med_vec)),
        "subject_sd": sd_subj,
        "subject_se": se_subj,
        "paired_t_df6": t_subj,
        "paired_p_df6": p_subj,
        "paired_ci95_df6": ci_subj,
        "subject_wins_lt0": k_neg_subj,
        "day_wins_lt0": int(sum(v < 0.0 for v in all_vals)),
        "all_subjects_negative": bool(k_neg_subj == g_cnt),
        "exact_sign_p": sign_p,
        "exact_wilcoxon_p": wilcoxon_p,
        "strict_dyadic_loso": is_swap,
        "loso_equal_mean_by_dropped": loso_mean_by_drop,
        "loso_equal_median_by_dropped": loso_median_by_drop,
        "loso_min_mean": float(min(loso_vals)),
        "loso_max_mean": float(max(loso_vals)),
        "loso_all_negative": bool(all(v < 0.0 for v in loso_vals)),
        "drop_sub-MSC08_mean": loso_mean_by_drop.get("sub-MSC08"),
        "drop_sub-MSC08_median": loso_median_by_drop.get("sub-MSC08"),
    }


def compute_dyadic_diagnostics(
    days: list[dict],
    subjects: list[str],
    targets: list[str],
    cand: str,
    ref: str,
) -> dict:
    """Compute recipient x donor matrix decomposition and dyadic jackknife SE."""
    fam = ref.split("__", 1)[1]
    by_key = {(d["subject"], d["session"]): d for d in days}
    g_cnt = len(subjects)
    sub_idx = {s: i for i, s in enumerate(subjects)}

    rows_rec: list[int] = []
    rows_don: list[int] = []
    pair_vals: list[float] = []
    pair_matrix: dict[str, dict[str, float | None]] = {s: {} for s in subjects}
    all_day_donor_vals: list[float] = []

    for i, rec in enumerate(subjects):
        for j, don in enumerate(subjects):
            if rec == don:
                pair_matrix[rec][don] = None
                continue
            d_vals = [
                float(by_key[rec, t]["scores"][cand]["joint_nll"] - by_key[rec, t]["scores"][f"corr_swap__{don}__{fam}"]["joint_nll"])
                for t in targets
            ]
            all_day_donor_vals.extend(d_vals)
            m_ij = float(fmean(d_vals))
            pair_matrix[rec][don] = m_ij
            rows_rec.append(i)
            rows_don.append(j)
            pair_vals.append(m_ij)

    y_pair = np.asarray(pair_vals, dtype=float)
    n_pairs = len(y_pair)
    _require(n_pairs == g_cnt * (g_cnt - 1), f"expected {g_cnt * (g_cnt - 1)} pairs, got {n_pairs}")
    tss = float(np.sum((y_pair - np.mean(y_pair)) ** 2))

    # Constrained effects encoding: effect_G = -sum_{k=0}^{G-2} effect_k (sum = 0)
    def _effect_cols(indices: list[int]) -> np.ndarray:
        mat = np.zeros((n_pairs, g_cnt - 1), dtype=float)
        for r_i, grp in enumerate(indices):
            if grp < g_cnt - 1:
                mat[r_i, grp] = 1.0
            else:
                mat[r_i, :] = -1.0
        return mat

    rec_cols = _effect_cols(rows_rec)
    don_cols = _effect_cols(rows_don)

    def _fit_r2(cols: np.ndarray) -> tuple[float, np.ndarray]:
        x_m = np.column_stack([np.ones(n_pairs, dtype=float), cols]) if cols.size else np.ones((n_pairs, 1), dtype=float)
        beta, _, _, _ = np.linalg.lstsq(x_m, y_pair, rcond=None)
        rss = float(np.sum((y_pair - x_m @ beta) ** 2))
        r2 = float(1.0 - rss / tss) if tss > 1e-18 else 0.0
        return r2, beta

    r2_rec, _ = _fit_r2(rec_cols)
    r2_don, _ = _fit_r2(don_cols)
    r2_both, beta_both = _fit_r2(np.hstack([rec_cols, don_cols]))
    alpha_free = beta_both[1:g_cnt]
    gamma_free = beta_both[g_cnt : 2 * g_cnt - 1]
    alpha = np.append(alpha_free, -np.sum(alpha_free))
    gamma = np.append(gamma_free, -np.sum(gamma_free))
    _require(abs(float(np.sum(alpha))) <= 1e-12 and abs(float(np.sum(gamma))) <= 1e-12, "zero-sum failed")

    # Dyadic leave-one-subject-out jackknife (drop subject as BOTH recipient & donor)
    theta_minus_k: dict[str, float] = {}
    for k_idx, k_sub in enumerate(subjects):
        kept = [v for r_i, d_i, v in zip(rows_rec, rows_don, pair_vals) if r_i != k_idx and d_i != k_idx]
        _require(len(kept) == (g_cnt - 1) * (g_cnt - 2), "unexpected pair count after dyadic drop")
        theta_minus_k[k_sub] = float(fmean(kept))
    jk_vec = np.array([theta_minus_k[s] for s in subjects], dtype=float)
    jk_se = float(np.sqrt(((g_cnt - 1) / g_cnt) * np.sum((jk_vec - np.mean(jk_vec)) ** 2)))
    pair_mean = float(np.mean(y_pair))
    t_jk, p_jk, ci_jk = _t_ci_and_p(pair_mean, jk_se, g_cnt - 1)

    rec_means = {s: float(fmean([pair_matrix[s][d] for d in subjects if d != s])) for s in subjects}
    don_means = {d: float(fmean([pair_matrix[s][d] for s in subjects if s != d])) for d in subjects}

    return {
        "n_directed_pairs": int(n_pairs),
        "n_day_donor_observations": int(len(all_day_donor_vals)),
        "directed_pair_mean": pair_mean,
        "directed_pair_wins_lt0": int(np.sum(y_pair < 0.0)),
        "day_donor_wins_lt0": int(sum(v < 0.0 for v in all_day_donor_vals)),
        "recipient_means": rec_means,
        "donor_means": don_means,
        "additive_decomposition": {
            "mu": float(beta_both[0]),
            "recipient_effects": {subjects[i]: float(alpha[i]) for i in range(g_cnt)},
            "donor_effects": {subjects[j]: float(gamma[j]) for j in range(g_cnt)},
            "sd_recipient_effect": float(np.sqrt(np.mean(alpha * alpha))),
            "sd_donor_effect": float(np.sqrt(np.mean(gamma * gamma))),
            "r2_recipient_only": r2_rec,
            "r2_donor_only": r2_don,
            "r2_additive_both": r2_both,
            "residual_variance_share": float(max(0.0, 1.0 - r2_both)),
        },
        "dyadic_jackknife": {
            "pairs_per_drop": int((g_cnt - 1) * (g_cnt - 2)),
            "theta_minus_subject": theta_minus_k,
            "jackknife_se": jk_se,
            "t_dyadic_jackknife": t_jk,
            "p_dyadic_jackknife_df6": p_jk,
            "ci95_dyadic_jackknife_df6": ci_jk,
        },
        "pair_matrix": pair_matrix,
        "_rec_idx": sub_idx,
    }


def run_reanalysis(results_path: Path = FROZEN_RESULTS_PATH, output_path: Path | None = DEFAULT_OUTPUT_PATH) -> dict:
    raw_bytes = results_path.read_bytes()
    actual_sha = _sha256_bytes(raw_bytes)
    _require(
        actual_sha == FROZEN_RESULTS_SHA256,
        f"frozen results SHA-256 mismatch: {actual_sha} != {FROZEN_RESULTS_SHA256}",
    )
    archived = json.loads(raw_bytes.decode("utf-8"))
    subjects = list(archived["eligible_subjects"])
    days = list(archived["days"])
    scan_meta = archived["scan_meta"]
    targets = [t for t in TARGET_SESSIONS if any(d["session"] == t for d in days)]
    _require(len(targets) == 6 and len(days) == len(subjects) * len(targets), "unexpected MSC 7x6 layout")

    row_subjects = [d["subject"] for d in days]
    qc_rows = [(d, scan_meta[f"{d['subject']}_{d['session']}"]["qc"], float(targets.index(d["session"]))) for d in days]
    fd_vec = np.array([q["fd_mean_mm"] for _, q, _ in qc_rows], dtype=float)
    sdv_vec = np.array([q["std_dvars_mean"] if q["std_dvars_mean"] is not None else np.nan for _, q, _ in qc_rows], dtype=float)
    if np.isnan(sdv_vec).any():
        sdv_vec = np.where(np.isnan(sdv_vec), np.nanmean(sdv_vec) if np.isfinite(sdv_vec).any() else 1.0, sdv_vec)
    tsnr_vec = np.array([q["tsnr_median"] for _, q, _ in qc_rows], dtype=float)
    ses_vec = np.array([si for _, _, si in qc_rows], dtype=float)

    # Between-subject and within-subject FD decomposition
    fd_subj_means = {s: float(np.mean([fd_vec[idx] for idx, subj in enumerate(row_subjects) if subj == s])) for s in subjects}
    fd_between = np.array([fd_subj_means[s] for s in row_subjects], dtype=float)
    fd_within = fd_vec - fd_between
    ortho_dot = float(abs(np.dot(fd_between - np.mean(fd_between), fd_within)))
    _require(ortho_dot <= 1e-12, f"FD between/within orthogonality failed: {ortho_dot}")

    # Demeaned covariates for subject fixed-effects models
    def _demean_by_subject(arr: np.ndarray) -> np.ndarray:
        means = {s: float(np.mean([arr[idx] for idx, subj in enumerate(row_subjects) if subj == s])) for s in subjects}
        return arr - np.array([means[s] for s in row_subjects], dtype=float)

    sdv_within = _demean_by_subject(sdv_vec)
    tsnr_within = _demean_by_subject(tsnr_vec)
    ses_within = _demean_by_subject(ses_vec)

    # Design matrices
    x_intercept_only = np.ones((len(days), 1), dtype=float)
    x_centered_4cov = np.column_stack(
        [
            np.ones(len(days), dtype=float),
            fd_vec - np.mean(fd_vec),
            sdv_vec - np.mean(sdv_vec),
            tsnr_vec - np.mean(tsnr_vec),
            ses_vec - np.mean(ses_vec),
        ]
    )
    x_raw_4cov = np.column_stack([np.ones(len(days), dtype=float), fd_vec, sdv_vec, tsnr_vec, ses_vec])
    x_fd_bw = np.column_stack([np.ones(len(days), dtype=float), fd_between, fd_within])
    x_fd_b_only = np.column_stack([np.ones(len(days), dtype=float), fd_between])
    x_fd_w_only = np.column_stack([np.ones(len(days), dtype=float), fd_within])
    x_decomp_5cov = np.column_stack([np.ones(len(days), dtype=float), fd_between, fd_within, sdv_vec, tsnr_vec, ses_vec])
    x_fe_fd_only = fd_within[:, None]
    x_fe_4cov = np.column_stack([fd_within, sdv_within, tsnr_within, ses_within])

    ref_points = {
        "fd_0p10_median_qc": {
            "fd_mm": 0.10,
            "std_dvars": float(np.median(sdv_vec)),
            "tsnr": float(np.median(tsnr_vec)),
            "session_idx": 2.5,
        },
        "fd_0p10_tsnr200": {
            "fd_mm": 0.10,
            "std_dvars": float(np.median(sdv_vec)),
            "tsnr": 200.0,
            "session_idx": 2.5,
        },
        "fd_0p15_median_qc": {
            "fd_mm": 0.15,
            "std_dvars": float(np.median(sdv_vec)),
            "tsnr": float(np.median(tsnr_vec)),
            "session_idx": 2.5,
        },
    }

    archived_qc4 = archived["summary"]["qc_audit"]["qc4_confound_regression_and_drift"]
    max_archived_parity_diff = 0.0
    max_intercept_identity_diff = 0.0

    contrasts_out: dict[str, dict] = {}
    for cand, ref, in_archived_qc4 in CONTRAST_SPECS:
        ckey = f"{cand}__vs__{ref}"
        y = np.array([float(d["scores"][cand]["joint_nll"] - d["scores"][ref]["joint_nll"]) for d in days], dtype=float)
        y_within = _demean_by_subject(y)
        y_between = y - y_within
        between_var_share = float(np.var(y_between) / np.var(y)) if np.var(y) > 1e-18 else 0.0

        fit_int = fit_ols_with_cr1(y, x_intercept_only, row_subjects, ["intercept"])
        fit_cent = fit_ols_with_cr1(y, x_centered_4cov, row_subjects, ["intercept", "fd_c", "std_dvars_c", "tsnr_c", "ses_c"])
        fit_raw4 = fit_ols_with_cr1(y, x_raw_4cov, row_subjects, ["intercept", "fd", "std_dvars", "tsnr", "ses"])
        fit_fd_bw = fit_ols_with_cr1(y, x_fd_bw, row_subjects, ["intercept", "fd_between", "fd_within"])
        fit_fd_b = fit_ols_with_cr1(y, x_fd_b_only, row_subjects, ["intercept", "fd_between"])
        fit_fd_w = fit_ols_with_cr1(y, x_fd_w_only, row_subjects, ["intercept", "fd_within"])
        fit_decomp5 = fit_ols_with_cr1(y, x_decomp_5cov, row_subjects, ["intercept", "fd_between", "fd_within", "std_dvars", "tsnr", "ses"])
        fit_fe_fd = fit_ols_with_cr1(y_within, x_fe_fd_only, row_subjects, ["fd_within"], n_absorbed_fe=len(subjects))
        fit_fe_4cov = fit_ols_with_cr1(
            y_within,
            x_fe_4cov,
            row_subjects,
            ["fd_within", "std_dvars_within", "tsnr_within", "ses_within"],
            n_absorbed_fe=len(subjects),
        )

        # Verify centered intercept == arithmetic mean identity
        id_diff = abs(float(fit_cent["coefficients"]["intercept"]["estimate"]) - float(np.mean(y)))
        max_intercept_identity_diff = max(max_intercept_identity_diff, id_diff)
        _require(id_diff <= 1e-14, f"centered intercept identity violated: {id_diff}")

        parity_diff = None
        if in_archived_qc4:
            arch_ols = archived_qc4[ckey]["ols_adjusted"]
            diffs = [
                abs(float(fit_cent["coefficients"]["intercept"]["estimate"]) - float(arch_ols["intercept"])),
                abs(float(fit_cent["coefficients"]["intercept"]["se_naive"]) - float(arch_ols["intercept_se"])),
                abs(float(fit_cent["coefficients"]["intercept"]["t_naive"]) - float(arch_ols["intercept_t"])),
                abs(float(fit_cent["r2"]) - float(arch_ols["r2"])),
            ]
            for j_i, col in enumerate(("fd_c", "std_dvars_c", "tsnr_c", "ses_c")):
                diffs.append(abs(float(fit_cent["coefficients"][col]["estimate"]) - float(arch_ols["slopes"][j_i])))
            parity_diff = float(max(diffs))
            max_archived_parity_diff = max(max_archived_parity_diff, parity_diff)
            _require(parity_diff <= 1e-12, f"archived QC-4 OLS parity failed for {ckey}: {parity_diff}")

        pred_low_motion = {}
        for rname, rp in ref_points.items():
            x_r4 = np.array([1.0, rp["fd_mm"], rp["std_dvars"], rp["tsnr"], rp["session_idx"]], dtype=float)
            x_r5 = np.array([1.0, rp["fd_mm"], 0.0, rp["std_dvars"], rp["tsnr"], rp["session_idx"]], dtype=float)
            pred_low_motion[rname] = {
                "pooled_4cov_model": predict_at_reference(fit_raw4, x_r4),
                "fd_between_within_5cov_model": predict_at_reference(fit_decomp5, x_r5),
            }

        dyadic = None
        if ref.startswith("corr_swap__"):
            dyadic = compute_dyadic_diagnostics(days, subjects, targets, cand, ref)
            dyadic.pop("_rec_idx", None)

        subj_stats = compute_subject_paired_and_loso(days, subjects, targets, cand, ref)
        se_comparison = {
            "mean_effect": float(np.mean(y)),
            "naive_42day_iid_se": float(fit_int["coefficients"]["intercept"]["se_naive"]),
            "naive_42day_centered_ols_se": float(fit_cent["coefficients"]["intercept"]["se_naive"]),
            "cr1_7cluster_se": float(fit_int["coefficients"]["intercept"]["se_cr1"]),
            "cr1_7cluster_centered_ols_se": float(fit_cent["coefficients"]["intercept"]["se_cr1"]),
            "subject_paired_df6_se": float(subj_stats["subject_se"]),
            "dyadic_jackknife_se": float(dyadic["dyadic_jackknife"]["jackknife_se"]) if dyadic is not None else None,
        }

        contrasts_out[ckey] = {
            "cand": cand,
            "ref": ref,
            "in_archived_qc4": in_archived_qc4,
            "archived_ols_parity_max_abs_diff": parity_diff,
            "centered_intercept_minus_mean_abs_diff": id_diff,
            "subject_paired_and_loso": subj_stats,
            "se_comparison": se_comparison,
            "intercept_only": _strip_private(fit_int),
            "centered_4cov_ols": _strip_private(fit_cent),
            "between_within_fd_decomposition": {
                "target_day_between_subject_variance_share": between_var_share,
                "fd_only_bw": _strip_private(fit_fd_bw),
                "fd_between_only_r2": float(fit_fd_b["r2"]),
                "fd_within_only_r2": float(fit_fd_w["r2"]),
                "full_5cov_bw": _strip_private(fit_decomp5),
                "subject_fe_fd_only": _strip_private(fit_fe_fd),
                "subject_fe_4cov": _strip_private(fit_fe_4cov),
                "r2_interpretation_note": (
                    "R^2 is the proportion of variance across the 42 day-level effect sizes explained by the regression covariates, "
                    "NOT the proportion of the calibration/personalization gain caused by head motion."
                ),
            },
            "low_motion_reference_predictions": pred_low_motion,
            "dyadic_dependence": dyadic,
        }

    out = {
        "schema": "magi_hg.h1_cov_qc4_reanalysis.results.v1",
        "source_archive": {
            "path": str(results_path.relative_to(REPO_ROOT)),
            "sha256": actual_sha,
            "n_subjects": len(subjects),
            "n_target_days": len(days),
            "subjects": subjects,
            "target_sessions": targets,
        },
        "methodological_notes": {
            "cluster_robust_note": (
                "Liang-Zeger CR1 cluster-robust SEs account for within-subject correlation across the 6 target days per subject, "
                "but with only G=7 clusters CR1 asymptotic inference with df=G-1=6 remains a small-cluster descriptive diagnostic."
            ),
            "centered_ols_note": (
                "Because covariates in y ~ 1 + sum_j beta_j (x_j - mean(x_j)) are sample-mean-centered, OLS forces intercept == mean(y) identically."
            ),
            "dyadic_dependence_note": (
                "In corr_own vs corr_swap contrasts, recipient days and swap donors form a cross-classified 7x6 dyadic design; "
                "dyadic LOSO jackknife drops each subject simultaneously as both recipient and donor (30 directed pairs remaining)."
            ),
        },
        "covariate_support": {
            "fd_mean_mm": _summary_stats(fd_vec),
            "std_dvars_mean": _summary_stats(sdv_vec),
            "tsnr_median": _summary_stats(tsnr_vec),
            "session_idx": _summary_stats(ses_vec),
            "subject_target_fd_mean_mm": fd_subj_means,
            "fd_between_within_orthogonality_abs_dot": ortho_dot,
            "reference_points": ref_points,
        },
        "verification": {
            "max_archived_ols_parity_abs_diff": float(max_archived_parity_diff),
            "max_centered_intercept_identity_abs_diff": float(max_intercept_identity_diff),
            "all_checks_passed": True,
        },
        "contrasts": contrasts_out,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> None:
    out = run_reanalysis()
    print(f"Wrote {DEFAULT_OUTPUT_PATH.relative_to(REPO_ROOT)} (archived parity max diff={out['verification']['max_archived_ols_parity_abs_diff']:.3e})")
    for ckey, c in out["contrasts"].items():
        sp = c["subject_paired_and_loso"]
        sc = c["se_comparison"]
        pred = c["low_motion_reference_predictions"]["fd_0p10_median_qc"]["pooled_4cov_model"]
        jk = c["dyadic_dependence"]["dyadic_jackknife"] if c["dyadic_dependence"] else None
        jk_str = f"jk_se={jk['jackknife_se']:.6f} t_jk={jk['t_dyadic_jackknife']:.2f}" if jk else "jk=n/a"
        print(
            f"- {ckey}: subj_mean={sp['equal_subject_mean']:.6f} (t_df6={sp['paired_t_df6']:.2f}, p={sp['paired_p_df6']:.4g}, "
            f"sign_p={sp['exact_sign_p']:.4g}, loso=[{sp['loso_min_mean']:.6f},{sp['loso_max_mean']:.6f}]), "
            f"cr1_se={sc['cr1_7cluster_se']:.6f}, {jk_str}, pred@FD0.10={pred['predicted']:.6f} (t_cr1={pred['t_cr1']:.2f})"
        )


if __name__ == "__main__":
    main()

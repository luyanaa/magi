"""Offline unit tests for H1-Cov-QC4 in-archive statistical reanalysis."""
from __future__ import annotations

import json
import math

import numpy as np

from experiments.magi_hg_round import h1_cov_qc4_reanalysis as qc4


def test_cr1_explicit_loop_and_positive_icc_inflation() -> None:
    rng = np.random.default_rng(101)
    g_cnt, m_cnt = 8, 6
    n = g_cnt * m_cnt
    clusters = [f"s{g}" for g in range(g_cnt) for _ in range(m_cnt)]
    x1 = rng.normal(size=n)
    x_mat = np.column_stack([np.ones(n), x1])
    cluster_eff = np.repeat(rng.normal(scale=1.5, size=g_cnt), m_cnt)
    y = -0.25 + 0.4 * x1 + cluster_eff + rng.normal(scale=0.1, size=n)

    fit = qc4.fit_ols_with_cr1(y, x_mat, clusters, ["intercept", "x1"])

    # Independent explicit CR1 calculation
    beta = np.linalg.solve(x_mat.T @ x_mat, x_mat.T @ y)
    resid = y - x_mat @ beta
    bread = np.linalg.inv(x_mat.T @ x_mat)
    meat = np.zeros((2, 2))
    for g in range(g_cnt):
        sl = slice(g * m_cnt, (g + 1) * m_cnt)
        xg_e = x_mat[sl].T @ resid[sl]
        meat += np.outer(xg_e, xg_e)
    v_cr1_ref = (g_cnt / (g_cnt - 1)) * ((n - 1) / (n - 2)) * (bread @ meat @ bread)

    assert np.allclose(fit["_cov_cr1_mat"], v_cr1_ref, atol=1e-12)
    assert fit["coefficients"]["intercept"]["se_cr1"] > 2.0 * fit["coefficients"]["intercept"]["se_naive"]


def test_algebraic_identities_centering_recentering_and_within_fe() -> None:
    rng = np.random.default_rng(202)
    g_cnt, m_cnt = 7, 6
    n = g_cnt * m_cnt
    subjects = [f"sub-{g}" for g in range(g_cnt)]
    clusters = [s for s in subjects for _ in range(m_cnt)]

    fd_subj = rng.uniform(0.10, 0.35, size=g_cnt)
    fd_between = np.repeat(fd_subj, m_cnt)
    fd_raw = fd_between + rng.normal(scale=0.05, size=n)
    # Recompute exact within-subject centering
    subj_means = {s: float(np.mean([fd_raw[i] for i, c in enumerate(clusters) if c == s])) for s in subjects}
    fd_between = np.array([subj_means[c] for c in clusters])
    fd_within = fd_raw - fd_between
    sdv = rng.normal(loc=1.2, scale=0.15, size=n)
    y = -0.02 - 0.15 * fd_between - 0.04 * fd_within + 0.01 * sdv + np.repeat(rng.normal(scale=0.02, size=g_cnt), m_cnt) + rng.normal(scale=0.005, size=n)

    # 1. Centered OLS intercept == mean(y)
    x_cent = np.column_stack([np.ones(n), fd_raw - np.mean(fd_raw), sdv - np.mean(sdv)])
    fit_cent = qc4.fit_ols_with_cr1(y, x_cent, clusters, ["intercept", "fd_c", "sdv_c"])
    assert abs(fit_cent["coefficients"]["intercept"]["estimate"] - float(np.mean(y))) < 1e-14

    # 2. Fixed-reference prediction x_ref' beta and CR1 SE == recentered intercept & CR1 SE
    fd_ref, sdv_ref = 0.10, 1.15
    x_raw = np.column_stack([np.ones(n), fd_raw, sdv])
    fit_raw = qc4.fit_ols_with_cr1(y, x_raw, clusters, ["intercept", "fd", "sdv"])
    pred = qc4.predict_at_reference(fit_raw, np.array([1.0, fd_ref, sdv_ref]))

    x_recentered = np.column_stack([np.ones(n), fd_raw - fd_ref, sdv - sdv_ref])
    fit_recentered = qc4.fit_ols_with_cr1(y, x_recentered, clusters, ["intercept", "fd_r", "sdv_r"])
    assert abs(pred["predicted"] - fit_recentered["coefficients"]["intercept"]["estimate"]) < 1e-12
    assert abs(pred["se_cr1"] - fit_recentered["coefficients"]["intercept"]["se_cr1"]) < 1e-12
    assert abs(pred["se_naive"] - fit_recentered["coefficients"]["intercept"]["se_naive"]) < 1e-12

    # 3. Between/within FD orthogonality & exact within slope equality vs demeaned subject-FE
    assert abs(float(np.dot(fd_between - np.mean(fd_between), fd_within))) < 1e-12
    fit_bw = qc4.fit_ols_with_cr1(y, np.column_stack([np.ones(n), fd_between, fd_within]), clusters, ["intercept", "fd_b", "fd_w"])
    y_subj = {s: float(np.mean([y[i] for i, c in enumerate(clusters) if c == s])) for s in subjects}
    y_within = y - np.array([y_subj[c] for c in clusters])
    fit_fe = qc4.fit_ols_with_cr1(y_within, fd_within[:, None], clusters, ["fd_w"], n_absorbed_fe=g_cnt)
    assert abs(fit_bw["coefficients"]["fd_w"]["estimate"] - fit_fe["coefficients"]["fd_w"]["estimate"]) < 1e-12


def test_dyadic_decomposition_and_jackknife_pair_count() -> None:
    subjects = [f"S{i}" for i in range(7)]
    targets = ["d0", "d1"]
    alpha = np.array([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03])
    gamma = np.array([0.015, -0.005, -0.01, 0.005, -0.01, 0.01, -0.005])
    mu = -0.04
    assert abs(alpha.sum()) < 1e-12 and abs(gamma.sum()) < 1e-12

    days = []
    for i, rec in enumerate(subjects):
        for t in targets:
            scores = {"corr_own__gauss_raw": {"joint_nll": 1.0}}
            for j, don in enumerate(subjects):
                if don == rec:
                    continue
                diff_ij = mu + alpha[i] + gamma[j]
                scores[f"corr_swap__{don}__gauss_raw"] = {"joint_nll": 1.0 - diff_ij}
            days.append({"subject": rec, "session": t, "scores": scores})

    dy = qc4.compute_dyadic_diagnostics(days, subjects, targets, "corr_own__gauss_raw", "corr_swap__gauss_raw")
    assert dy["n_directed_pairs"] == 42
    assert dy["n_day_donor_observations"] == 84
    assert dy["dyadic_jackknife"]["pairs_per_drop"] == 30
    decomp = dy["additive_decomposition"]
    assert abs(decomp["mu"] - mu) < 1e-12
    assert decomp["r2_additive_both"] > 1.0 - 1e-12
    assert decomp["residual_variance_share"] < 1e-12
    for i, s in enumerate(subjects):
        assert abs(decomp["recipient_effects"][s] - alpha[i]) < 1e-12
        assert abs(decomp["donor_effects"][s] - gamma[i]) < 1e-12


def test_archived_qc4_reanalysis_output_integrity() -> None:
    out_path = qc4.DEFAULT_OUTPUT_PATH
    assert out_path.exists(), f"missing {out_path}"
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema"] == "magi_hg.h1_cov_qc4_reanalysis.results.v1"
    assert data["source_archive"]["sha256"] == qc4.FROZEN_RESULTS_SHA256
    assert data["verification"]["all_checks_passed"] is True
    assert data["verification"]["max_archived_ols_parity_abs_diff"] <= 1e-12
    assert data["verification"]["max_centered_intercept_identity_abs_diff"] <= 1e-14
    assert len(data["contrasts"]) == 10

    for ckey, c in data["contrasts"].items():
        sp = c["subject_paired_and_loso"]
        assert sp["n_subjects"] == 7 and sp["n_days"] == 42
        assert math.isfinite(sp["equal_subject_mean"])
        assert math.isfinite(sp["exact_sign_p"])
        assert math.isfinite(sp["exact_wilcoxon_p"])
        for rname, rvals in c["low_motion_reference_predictions"].items():
            for mname, mvals in rvals.items():
                assert math.isfinite(mvals["predicted"]) and math.isfinite(mvals["se_cr1"]), f"{ckey}.{rname}.{mname}"
        if c["ref"].startswith("corr_swap__"):
            dy = c["dyadic_dependence"]
            assert dy is not None
            assert dy["n_directed_pairs"] == 42
            assert dy["n_day_donor_observations"] == 252
            assert dy["dyadic_jackknife"]["pairs_per_drop"] == 30
        else:
            assert c["dyadic_dependence"] is None

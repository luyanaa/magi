"""Unit tests for H1-Cov-Dist exact mathematical identities and baseline isolation."""
from __future__ import annotations

import json

import numpy as np
from scipy.integrate import quad
from scipy.stats import t as student_t_dist

from experiments.magi_hg_round import h1_cov_dist as dist
from experiments.magi_hg_round import h1_multivariate as h1


def test_student_t_folded_variogram_matches_quad() -> None:
    for mu in (0.0, -0.45, 0.8):
        for var in (0.3, 1.7):
            for nu in (3.5, 8.0, 25.0):
                sd = np.sqrt(var)
                ana = float(dist._absolute_student_t(np.array([mu]), np.array([var]), nu)[0])
                kink = -mu / sd
                f = lambda x: abs(mu + sd * x) * student_t_dist.pdf(x, df=nu)
                num = quad(f, -np.inf, kink, epsabs=1e-12, epsrel=1e-12)[0] + quad(f, kink, np.inf, epsabs=1e-12, epsrel=1e-12)[0]
                assert abs(ana - num) <= 1e-10


def test_student_t_gaussian_limit_and_dense_cholesky() -> None:
    rng = np.random.default_rng(701)
    h_len, p_len = 4, 25
    d = np.clip(0.6 + 0.2 * rng.random(p_len), 0.1, 0.95)
    a_tmp = rng.normal(scale=0.15, size=(p_len, 40))
    q = (a_tmp @ a_tmp.T) / 40.0 + 0.05 * np.eye(p_len)
    mean = rng.normal(scale=0.3, size=(h_len, p_len))
    truth = mean + rng.normal(scale=0.5, size=(h_len, p_len))
    normals = rng.standard_normal((2, 32, h_len, p_len))

    # 1. Nu -> inf matches Gaussian path_scores
    sc_g, gap_g = h1.path_scores(truth, mean, d, q, normals)
    nu_big = 1e8
    chi_ones = np.ones((2, 32))
    sc_t_inf, gap_t_inf = dist.path_scores_student_t(truth, mean, d, q, nu_big, 1.0, normals, chi_ones)
    for k in ("joint_nll", "energy", "coverage_90", "variogram_space", "variogram_time"):
        assert abs(sc_g[k] - sc_t_inf[k]) <= 1e-5
    assert float(np.max(np.abs(gap_g - gap_t_inf))) <= 1e-5

    # 2. Finite nu factorized NLL matches dense 4*25 Cholesky NLL
    nll_fact = dist._path_nll_student_t(truth, mean, d, q, nu=6.5, scale=1.35)
    nll_dense = dist._dense_path_nll_student_t(truth, mean, d, 1.35 * q, nu=6.5)
    assert abs(nll_fact - nll_dense) <= 1e-10


def test_spectral_cov_identity_and_symmetric_baseline_calibration() -> None:
    rng = np.random.default_rng(702)
    m = rng.normal(size=(10, 20))
    q = (m @ m.T) / 20.0 + 0.05 * np.eye(10)
    assert float(np.max(np.abs(dist.spectral_cov(q, gamma=1.0, scale=1.0) - q))) <= 1e-12

    # Check causal baseline calibration bounds and output keys on synthetic 4x8 blocks
    ctx = rng.normal(size=(4, 8, h1.WINDOW, 100))
    tru = rng.normal(size=(4, 8, h1.H, 100))
    bounds = {
        "alpha_q90": [0.5, 4.0],
        "nu_bounds": [3.0, 200.0],
        "scale_bounds": [0.25, 4.0],
        "gamma_bounds": [0.4, 1.6],
        "hetero_a0_bounds": [-1.2, 1.2],
        "hetero_a1_bounds": [-1.5, 1.5],
        "hetero_recent_pairs": 6,
    }
    cal = dist.fit_dist_calibration_from_baseline(ctx, tru, bounds, recent_pairs=6)
    assert set(cal.keys()) == {"local", "corr_own"}
    assert 3.0 <= cal["corr_own"]["student_t_mle"]["nu"] <= 200.0
    assert 0.4 <= cal["corr_own"]["dir_spec_mle"]["gamma"] <= 1.6

    # Also verify zero target-session leakage and symmetric own/swap calibration via score_target_day_dist
    day = rng.normal(size=(818, 100))
    own_pairs = (rng.normal(size=(100, 100)), rng.normal(size=(100, 100)))
    other_pairs = (rng.normal(size=(100, 100)), rng.normal(size=(100, 100)))
    cal_before = json.loads(json.dumps(cal))
    row = dist.score_target_day_dist(day, "sub-MSC01", "ses-func05", 0, own_pairs, other_pairs, cal, bounds, 20261213, 16)
    assert cal == cal_before
    assert len(row["arms"]) == 21
    assert row["dense_audit_max_abs_diff"]["gauss"] <= 1e-9
    assert row["dense_audit_max_abs_diff"]["student_t"] <= 1e-9

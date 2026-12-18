"""Synthetic-only checks on the row-9 diagnostic's oracle calculations."""
from math import erf, exp, pi, sqrt

import numpy as np
import pytest

from experiments.magi_hg_round import nl3_row9_synthetic as diag
from experiments.magi_hg_round.launch_contract import pinned_json
from experiments.magi_hg_round.nl2_statespace import augmented_system, build_m1, kalman_filter
from experiments.magi_hg_round.nl3_statespace import simulate_m3


def test_white_null_is_observationally_equivalent():
    cfg = pinned_json(diag.PROTOCOL)
    p1, p3 = diag._parameters(cfg, rho=0.0)
    m1, m3 = build_m1(p1, 1e-6), augmented_system(p3, 1e-6)
    x = simulate_m3(p3, 60, 0, np.random.default_rng(11))
    a, b = kalman_filter(x, m1), kalman_filter(x, m3)
    np.testing.assert_allclose(a.frame_nll, b.frame_nll, atol=1e-12, rtol=0.0)
    q, p = diag._path_law(m1, a, 7, 10), diag._path_law(m3, b, 7, 10)
    np.testing.assert_allclose(p.mean, q.mean, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(p.cov, q.cov, atol=1e-12, rtol=0.0)
    assert diag._expected_es_gain(p, q) == pytest.approx(0.0, abs=1e-12)


def test_colored_joint_path_log_score_matches_causal_chain():
    cfg = pinned_json(diag.PROTOCOL)
    _, p3 = diag._parameters(cfg, rho=0.8)
    model = augmented_system(p3, 1e-6)
    x = simulate_m3(p3, 60, 0, np.random.default_rng(12))
    filt = kalman_filter(x, model)
    origin, frames = 13, 21
    law = diag._path_law(model, filt, origin, frames)
    actual = diag._log_score(law, x[origin+1:origin+1+frames].ravel())
    assert actual == pytest.approx(filt.frame_nll[origin:origin+frames].mean() / x.shape[1], abs=1e-12)


def test_gaussian_norm_quadrature_includes_mean_and_scale():
    mu, sigma = 1.3, 0.7
    expected = sigma * sqrt(2/pi) * exp(-mu**2 / (2*sigma**2)) + mu * erf(mu / (sqrt(2)*sigma))
    assert diag._gaussian_expected_norm(np.array([[sigma**2]]), np.array([mu])) == pytest.approx(
        expected, rel=1e-12)
    assert diag._gaussian_expected_norm(np.array([[sigma**2]])) == pytest.approx(sigma*sqrt(2/pi), rel=1e-12)

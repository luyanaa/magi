"""Unit tests for Z2 label-free zebrafish population invariants pilot."""
from __future__ import annotations

import numpy as np

from decoder import block_diag_orth
from experiments.zebrafish_v2_round import z2_zebrafish_invariants_pilot as z2


def test_kron_priors_exact_orthogonal_rotation_invariance() -> None:
    rng = np.random.default_rng(101)
    A = rng.normal(size=(24, 300))
    cov = (A @ A.T) / 300.0
    Q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    B = block_diag_orth(Q, n_blocks=3)
    cov_rot = B.T @ cov @ B

    p0 = z2.invariant_priors_kron(cov, d=8)
    p1 = z2.invariant_priors_kron(cov_rot, d=8)
    for k in ("population_isotropic", "population_temporal", "population_spectral"):
        np.testing.assert_allclose(p0[k], p1[k], atol=1e-12, rtol=1e-12)


def test_calibrated_gaussian_zero_test_leakage() -> None:
    rng = np.random.default_rng(55)
    cov = np.eye(12) * 2.0
    cal = rng.normal(size=(80, 12))
    test_a = rng.normal(size=(60, 12))
    test_b = test_a * 5.0 + 10.0

    sa = z2.score_calibrated_gaussian(cov, cal, test_a)
    sb = z2.score_calibrated_gaussian(cov, cal, test_b)
    assert sa["cal_scale"] == sb["cal_scale"]
    assert sa["q90"] == sb["q90"]
    assert sb["nll_nd"] > sa["nll_nd"]


def test_shrink_decay_spectrum_preserves_order_and_reduces_error() -> None:
    rng = np.random.default_rng(9)
    true_rates = np.geomspace(1.0 / 64.0, 1.0 / 1.0, 16)
    noisy_tgt = true_rates * np.exp(rng.normal(0.0, 0.35, size=16))
    donor_rates = true_rates * np.exp(rng.normal(0.0, 0.05, size=16))

    blended = z2.shrink_decay_spectrum(noisy_tgt, donor_rates, gamma=0.5)
    assert np.all(blended > 0.0)
    assert np.array_equal(np.argsort(noisy_tgt), np.argsort(blended))
    err_raw = np.mean(np.abs(np.log(noisy_tgt) - np.log(true_rates)))
    err_shrunk = np.mean(np.abs(np.log(blended) - np.log(true_rates)))
    assert err_shrunk < err_raw


def test_normalized_contraction_summary_exact_exponential() -> None:
    dt_s = 0.5
    lam_true = 0.35
    t = np.arange(37) * dt_s
    curve = 2.5 * np.exp(-lam_true * t)
    res = z2.normalized_contraction_summary(curve, dt_s=dt_s, early_frames=10)
    assert res["norm_curve"][0] == 1.0
    np.testing.assert_allclose(res["lambda_sync_early_per_s"], lam_true, atol=1e-12)
    np.testing.assert_allclose(res["lambda_sync_full_per_s"], lam_true, atol=1e-12)

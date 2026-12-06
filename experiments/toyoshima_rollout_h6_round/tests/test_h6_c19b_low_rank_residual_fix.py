from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROUND_DIR = Path(__file__).resolve().parents[1]
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c19_low_rank_residual_card as c19
import h6_c19b_low_rank_residual_fix_card as c19b


def test_c19b_safe_scaling_prevents_tiny_cal_sd_alpha_explosion() -> None:
    rng = np.random.default_rng(1909)
    n_fit, n_eval = 180, 100
    d_x, d_z, d_y = 25, 20, 9
    x_fit = rng.normal(size=(n_fit, d_x))
    x_eval = rng.normal(size=(n_eval, d_x))
    # Simulate C19 worm37 pathology: col 21 (alpha_u) pinned near 1.0 with sd=1e-4 in cal, shifts to 0.76 in test.
    x_fit[:, c19b.ALPHA_COL_IDX] = 1.0 - np.linspace(0.0, 4e-4, n_fit)
    x_eval[:, c19b.ALPHA_COL_IDX] = 0.76
    # Also simulate near-flat baseline column 20 with sd=5e-4 in cal, shifts by 0.1 in test.
    x_fit[:, 20] = np.linspace(-1e-3, 1e-3, n_fit)
    x_eval[:, 20] = 0.15
    z_fit = rng.normal(size=(n_fit, d_z))
    z_eval = rng.normal(size=(n_eval, d_z))
    w = np.ones(n_fit, dtype=np.float64) / n_fit
    y_fit = 0.3 * x_fit[:, :1] + 0.05 * rng.normal(size=(n_fit, d_y))

    pred_old = c19._ridge_family_predict(x_fit, z_fit, y_fit, w, x_eval, z_eval, (10.0,), (2,))[10.0]["BaseRidge"]
    pred_new, diag = c19b._ridge_family_predict_safe(x_fit, z_fit, y_fit, w, x_eval, z_eval, (10.0,), (2,))

    # Old C19 blows up on the tiny cal SD of col 21; C19b bounds col 21 to <= 0.25 and stays well-behaved.
    assert diag["alpha_col_eval_max_abs"] < 0.30
    assert diag["max_abs_eval_x_scaled"] < 10.0
    assert float(np.max(np.abs(pred_new[10.0]["BaseRidge"]))) < 2.0
    assert float(np.max(np.abs(pred_old))) > 10.0 * float(np.max(np.abs(pred_new[10.0]["BaseRidge"])))


def test_c19b_z_only_ridge_and_rrr2_match_exact_primal_and_rank() -> None:
    rng = np.random.default_rng(1910)
    n_fit, n_eval, d_x, d_z, d_y = 64, 15, 24, 16, 9
    x_fit = rng.normal(size=(n_fit, d_x))
    z_fit = rng.normal(size=(n_fit, d_z))
    x_eval = rng.normal(size=(n_eval, d_x))
    z_eval = rng.normal(size=(n_eval, d_z))
    w = rng.uniform(0.3, 1.8, size=n_fit)
    w /= w.sum()
    c_true = rng.normal(size=(d_z, 2)) @ rng.normal(size=(2, d_y))
    y_fit = -0.7 + z_fit @ c_true + 0.05 * rng.normal(size=(n_fit, d_y))
    lam = 100.0

    pred, _ = c19b._ridge_family_predict_safe(
        x_fit, z_fit, y_fit, w, x_eval, z_eval, (lam,), ranks=(2, 4),
    )
    zm, zs = c19b._weighted_mean_scale_safe(z_fit, w, sd_floor=c19b.SD_FLOOR, unscaled_cols=())
    ym = np.sum(w[:, None] * y_fit, axis=0)
    zf = (z_fit - zm) / zs
    ze = (z_eval - zm) / zs
    zw = np.sqrt(w)[:, None] * zf
    yw = np.sqrt(w)[:, None] * (y_fit - ym)

    c_primal = np.linalg.solve(zw.T @ zw + lam * np.eye(d_z), zw.T @ yw)
    z_only_primal = ym + ze @ c_primal
    np.testing.assert_allclose(pred[lam]["ZOnlyRidge"], z_only_primal, rtol=1e-10, atol=1e-10)
    # Zero-intercept primal on raw uncentered y_fit must match ZOnlyNoIntRidge exactly (weighted-centered Z is orthogonal to 1).
    yw_raw = np.sqrt(w)[:, None] * y_fit
    c_noint_primal = np.linalg.solve(zw.T @ zw + lam * np.eye(d_z), zw.T @ yw_raw)
    np.testing.assert_allclose(pred[lam]["ZOnlyNoIntRidge"], ze @ c_noint_primal, rtol=1e-10, atol=1e-10)

    # Exact rank-2 optimality check: RRR2 achieves strictly lower penalized training objective than random rank-2 perturbation.
    proj2, c_rrr2 = c19._rank_reduced_projection(zw.T @ yw, c_primal, 2)
    assert np.linalg.matrix_rank(c_rrr2, tol=1e-9) <= 2
    np.testing.assert_allclose(pred[lam]["ZOnlyRRR2"], ym + ze @ c_rrr2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pred[lam]["ZOnlyNoIntRRR2"], ze @ c_rrr2, rtol=1e-10, atol=1e-10)
    opt_obj = float(np.sum((yw - zw @ c_rrr2) ** 2) + lam * np.sum(c_rrr2 ** 2))
    q_rand, _ = np.linalg.qr(rng.normal(size=(d_y, 2)))
    c_alt = c_primal @ (q_rand @ q_rand.T)
    alt_obj = float(np.sum((yw - zw @ c_alt) ** 2) + lam * np.sum(c_alt ** 2))
    assert opt_obj <= alt_obj + 1e-12


def test_c19b_future_fluorescence_invariance() -> None:
    rng = np.random.default_rng(1911)
    n_fit, n_eval, d_x, d_z, d_y = 40, 12, 24, 10, 9
    x_fit = rng.normal(size=(n_fit, d_x))
    z_fit = rng.normal(size=(n_fit, d_z))
    y_fit = rng.normal(size=(n_fit, d_y))
    x_eval = rng.normal(size=(n_eval, d_x))
    z_eval = rng.normal(size=(n_eval, d_z))
    w = np.ones(n_fit, dtype=np.float64) / n_fit

    # Changing later eval rows cannot alter earlier eval predictions (strictly fit-only scaling & linear head).
    p_base, _ = c19b._ridge_family_predict_safe(x_fit, z_fit, y_fit, w, x_eval, z_eval, (10.0, 1000.0))
    x_eval_mod = x_eval.copy()
    z_eval_mod = z_eval.copy()
    x_eval_mod[5:] += 50.0
    z_eval_mod[5:] -= 50.0
    p_mod, _ = c19b._ridge_family_predict_safe(x_fit, z_fit, y_fit, w, x_eval_mod, z_eval_mod, (10.0, 1000.0))
    for lam in (10.0, 1000.0):
        for arm in c19b.ARM_NAMES:
            np.testing.assert_array_equal(p_base[lam][arm][:5], p_mod[lam][arm][:5])

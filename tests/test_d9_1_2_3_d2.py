"""Unit tests for Phase D Batch D2 (PopulationCovariancePrior & causal cal posterior)."""
from __future__ import annotations

import numpy as np

from decoder import PopulationCovariancePrior, block_diag_orth
from decoder.population_covariance import CHI2_9_90
from tests.test_d9_pre_d8_6_d7_3_d1 import _build_synthetic_population_and_target, _random_orth


def test_population_covariance_prior_od_invariance_and_shrinkage():
    rng = np.random.default_rng(101)
    # Construct correlated 9D canonical errors across 6 training animals
    B = rng.standard_normal((9, 9)) * 0.35
    Sigma_true = B @ B.T + np.eye(9) * 0.05
    L_true = np.linalg.cholesky(Sigma_true)

    train_recs = []
    for k in range(6):
        N_u = 10
        E = rng.standard_normal((N_u, 9)) @ L_true.T
        emp_covs = np.stack([Sigma_true * 0.65 + np.eye(9) * 0.02 for _ in range(N_u)], axis=0)
        train_recs.append({"animal_id": f"A_{k}", "errors_canon": E, "emp_covs_canon": emp_covs})

    pop = PopulationCovariancePrior(dim=3, n_horizons=3, min_eig=1e-4, conformal_tau=6.0).fit_from_aligned_errors(train_recs)
    assert pop.cov_canon_ is not None and pop.cov_canon_.shape == (9, 9)
    assert float(np.min(np.linalg.eigvalsh(pop.cov_canon_))) >= 1e-4 - 1e-12

    R = _random_orth(3, seed=42)
    Q = _random_orth(3, seed=77)
    R_rot = Q.T @ R  # rotated chart x_rot = x @ Q -> alignment R_rot satisfies x_rot @ R_rot == x @ R

    C_nat = pop.transport_covariance(R)
    C_rot = pop.transport_covariance(R_rot)
    Q_blk = block_diag_orth(Q, n_blocks=3)
    assert np.allclose(Q_blk.T @ C_nat @ Q_blk, C_rot, atol=1e-12)

    # Exact O(3) invariance of NLL, Mahalanobis distance, and shrunk covariance
    E_nat = rng.standard_normal((8, 9))
    E_rot = E_nat @ Q_blk
    S_loc = np.stack([np.eye(9) * 0.3 for _ in range(8)], axis=0)
    S_loc_rot = np.einsum("ij,njk,kl->nil", Q_blk.T, S_loc, Q_blk)

    sh_nat = np.stack([pop.shrink_covariance(S_loc[i], R, gamma=0.5) for i in range(8)], axis=0)
    sh_rot = np.stack([pop.shrink_covariance(S_loc_rot[i], R_rot, gamma=0.5) for i in range(8)], axis=0)
    assert np.allclose(Q_blk.T @ sh_nat[0] @ Q_blk, sh_rot[0], atol=1e-12)

    s1 = pop.score_9d_predictions(E_nat, sh_nat, threshold=CHI2_9_90)
    s2 = pop.score_9d_predictions(E_rot, sh_rot, threshold=CHI2_9_90)
    assert abs(s1["nll_9d"] - s2["nll_9d"]) < 1e-12
    assert abs(s1["mean_mahal_sq"] - s2["mean_mahal_sq"]) < 1e-12
    assert abs(s1["joint_9d_cov90"] - s2["joint_9d_cov90"]) == 0.0

    # Conformal shrinkage stays convexly bounded between local_q90 and q_pop
    q_pop = pop._interp_q_pop(0.5)
    q_mix = pop.hierarchical_conformal_threshold(local_q90=28.0, n_cal_origins=6, gamma=0.5)
    assert min(28.0, q_pop) - 1e-12 <= q_mix <= max(28.0, q_pop) + 1e-12
    assert pop.hierarchical_conformal_threshold(local_q90=28.0, n_cal_origins=1, gamma=0.5) == q_pop

    # Causal scale calibration is O(3)-invariant and bounded >= 1.0
    sc_nat = pop.causal_scale_from_cal(E_nat, sh_nat)
    sc_rot = pop.causal_scale_from_cal(E_rot, sh_rot)
    assert sc_nat >= 1.0 and abs(sc_nat - sc_rot) < 1e-12


def test_hierarchical_twin_causal_cal_posterior_and_blackout_invariance():
    htwin, _, _, _, y_std, x, s, o, ce, H = _build_synthetic_population_and_target(seed=23)
    fe = 14 * H

    # Strict causality: corrupting future frames >= ce by +1e6 cannot alter cal posterior
    y_cor = y_std.copy()
    x_cor = x.copy()
    y_cor[ce:] += 1e6
    x_cor[ce:] += 1e6

    prior_w = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=fe // H)
    w_clean, info_clean = htwin.calibrate_lambda_posterior_on_cal(
        y_std[:ce], x[:ce], s[:ce], o[:ce], fit_end=fe, cal_end=ce, prior_lambda_weights=prior_w
    )
    w_cor, info_cor = htwin.calibrate_lambda_posterior_on_cal(
        y_cor, x_cor, s, o, fit_end=fe, cal_end=ce, prior_lambda_weights=prior_w
    )
    assert np.array_equal(w_clean, w_cor)
    assert info_clean["n_cal_blocks"] == info_cor["n_cal_blocks"] > 0
    assert np.isclose(np.sum(w_clean), 1.0, atol=1e-6)

    # Short prefix prior assigns higher weight to larger lambda than long prefix prior
    w_p_short = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=5)
    w_p_long = htwin.prefix_prior_weights(htwin.lambda_grid, n_fit_steps=80)
    assert w_p_short[-1] > w_p_long[-1]

    # Multi-block blackout invariance
    hb = htwin.initial_belief_at(ce, y_std[: ce + 1], x[: ce + 1], s[: ce + 1], o[: ce + 1], prior_lambda_weights=w_clean)
    hb_b = hb.copy()
    for _ in range(5):
        hb_b, inf_b = htwin.assimilate_block(hb_b, y_obs_block=None)
        assert not inf_b["assimilated"]
    assert np.array_equal(hb_b.lambda_weights, hb.lambda_weights)
    assert hb_b.n_assimilated_blocks == 0

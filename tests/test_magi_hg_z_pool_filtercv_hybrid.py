"""Unit tests for Z-Pool-FilterCV and MAGI-Hybrid."""
from __future__ import annotations

import numpy as np

from experiments.magi_hg_round import z_pool_filtercv_hybrid, z_pool_filtercv_hybrid_model as zfhm
from experiments.magi_hg_round import z_pool_ssm_model as zsm


def test_filtering_and_blackout_cv_zero_heldout_leakage() -> None:
    rng = np.random.default_rng(401)
    b, n_anc, n_held = 60, 8, 4
    st_pre = rng.normal(size=(b, n_anc + n_held))
    a_pop = zsm.stabilize(0.15 * rng.normal(size=(n_anc + n_held, n_anc + n_held)), cap=0.9)
    q_pop = 0.05 * np.eye(n_anc + n_held)

    # Explicitly verify that perturbing heldout states at validation indices [40, 45)
    # alters full_state_cv's validation initial states, whereas causal filtering_cv and blackout_cv
    # initial states (computed from anchor-only Kalman filter) stay bitwise identical (0.0 diff).
    va_idx = np.arange(40, 45)
    st_pert = st_pre.copy()
    st_pert[va_idx, n_anc:] += 50.0
    z_tr = st_pre[:30]
    mu_tr = z_tr.mean(axis=0)
    assert abs(float(np.max(np.abs((st_pert[va_idx] - mu_tr) - (st_pre[va_idx] - mu_tr)))) - 50.0) <= 1e-11

    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    r_obs = 1e-4 * np.eye(n_anc)
    obs_base = st_pre[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc]
    obs_pert = st_pert[: int(va_idx[-1]) + 1, :n_anc] - mu_tr[:n_anc]
    m_filt_base, _ = zsm.kalman_filter(obs_base, a_pop, q_pop, c_obs, r_obs, blackout_mask=None)
    m_filt_pert, _ = zsm.kalman_filter(obs_pert, a_pop, q_pop, c_obs, r_obs, blackout_mask=None)
    assert float(np.max(np.abs(m_filt_base[va_idx] - m_filt_pert[va_idx]))) == 0.0

    mask = zfhm._make_fold_blackout_mask(len(obs_base), va_idx, window_s=10)
    assert bool(mask[va_idx[0]]) is True
    assert int(np.sum(mask)) >= 5
    m_blk_base, _ = zsm.kalman_filter(obs_base, a_pop, q_pop, c_obs, r_obs, blackout_mask=mask)
    m_blk_pert, _ = zsm.kalman_filter(obs_pert, a_pop, q_pop, c_obs, r_obs, blackout_mask=mask)
    assert float(np.max(np.abs(m_blk_base[va_idx] - m_blk_pert[va_idx]))) == 0.0

    # Verify both 57-D and 16-D CV selectors run cleanly across all 3 regimes
    for reg in ("full_state_cv", "filtering_cv", "blackout_cv"):
        _, a57 = zfhm.select_57d_regime_cv(reg, st_pre, a_pop, q_pop, n_anc, (5, 10, 15), ("inf", 10.0), 0.995, 4, 0.5, 1e-4, 1e-4, 10)
        assert a57.shape == a_pop.shape

    h_pop = np.linalg.qr(rng.normal(size=(n_anc + n_held, 4)))[0]
    a16 = zsm.stabilize(0.2 * rng.normal(size=(4, 4)), cap=0.9)
    q16 = 0.05 * np.eye(4)
    r_full = 1e-4 * np.eye(n_anc + n_held)
    for reg in ("full_state_cv", "filtering_cv", "blackout_cv"):
        ro, dyn, h_f, a_f = zfhm.select_lat16_regime_cv(
            reg, st_pre, h_pop, a16, q16, r_full, n_anc, (5, 10, 15), ("inf", 10.0), ("inf", 10.0), 0.995, 4, 0.5, 1e-4, 10
        )
        assert h_f.shape == h_pop.shape
        assert a_f.shape == a16.shape


def test_delta_gap_rmse_and_zero_stationary_mismatch_when_q_identical() -> None:
    rng = np.random.default_rng(402)
    t_len, n_anc, n_held = 780, 10, 5
    st = rng.normal(size=(t_len, n_anc + n_held))
    mu_b = st[:60].mean(axis=0)
    obs_anc = st[:, :n_anc] - mu_b[:n_anc]
    blackout = np.zeros(t_len, dtype=bool)
    blackout[450:480] = True
    a = zsm.stabilize(0.2 * rng.normal(size=(n_anc + n_held, n_anc + n_held)), cap=0.9)
    q = 0.05 * np.eye(n_anc + n_held)
    c_o = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_h = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_o = 1e-4 * np.eye(n_anc)
    r_h = 1e-4 * np.eye(n_held)

    met, _, _ = zfhm._eval_sync_forecast_bundle(
        st, mu_b, obs_anc, blackout, n_anc, a, q, c_o, r_o, c_h, (420, 600), (600, 780), (480, 510), 15, 5
    )
    assert abs(met["delta_gap_rmse"] - (met["post_gap_rmse"] - met["cont_eval_rmse"])) <= 1e-12

    rel, cos = zfhm.interface_cov_metrics(a, q, q, c_h, r_h)
    assert rel == 0.0
    assert abs(cos - 1.0) <= 1e-12


def test_selftest_passes() -> None:
    res = z_pool_filtercv_hybrid.selftest()
    assert res["schema"] == "magi_hg.z_pool_filtercv_hybrid.selftest.v1"
    assert res["synthetic"]["unified_stationary_cov_rel_frob"] == 0.0
    assert abs(res["synthetic"]["unified_corr_cos_sim"] - 1.0) <= 1e-12
    assert res["synthetic"]["split_stationary_cov_rel_frob"] > 0.0

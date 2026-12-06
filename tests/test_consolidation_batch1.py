"""Unit & contract tests for Consolidation Round Batch 1 (D5.1, D5.2, D4.1)."""
from __future__ import annotations

import inspect
import numpy as np

from decoder import (
    CausalPCAChart,
    DynamicFactorModelBaseline,
    FunctionalVarianceCalibrator,
    LowRankDynamicalResidual,
    StochasticPCAVAR2Baseline,
    StochasticPersistenceBaseline,
    epistemic_dynamical_observation_anova,
    evaluate_path_calibration,
)


def _synthetic_multichannel_series(T: int = 900, C: int = 18, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = 3
    f = np.zeros((T, k), dtype=np.float64)
    A = np.diag([0.92, 0.85, 0.78])
    for t in range(1, T):
        f[t] = f[t - 1] @ A.T + rng.normal(0.0, 0.35, size=k)
    W = rng.normal(0.0, 0.6, size=(k, C))
    e = np.zeros((T, C), dtype=np.float64)
    phi = rng.uniform(0.5, 0.85, size=C)
    for t in range(1, T):
        e[t] = phi * e[t - 1] + rng.normal(0.0, 0.25, size=C)
    return f @ W + e


def test_strong_baselines_causality_shapes_and_stability() -> None:
    y = _synthetic_multichannel_series(T=800, C=18, seed=11)
    y_fit, y_cal, y_test = y[:400], y[400:600], y[600:]
    H = 10
    T_roll = 360  # 180s at 2 Hz

    sp = StochasticPersistenceBaseline().fit(y_fit, y_cal, step_frames=H, seed=11)
    s_sp = sp.rollout_simulate(y_test[10], T_roll, rng=np.random.default_rng(1))
    s_sp_m = sp.rollout_simulate(np.repeat(y_test[10:11], 16, axis=0), T_roll, rng=np.random.default_rng(2))
    assert s_sp_m.shape == (16, T_roll, 18)
    assert np.isfinite(s_sp_m).all() and np.isfinite(s_sp).all()

    for dim in (3, 6):
        pv = StochasticPCAVAR2Baseline(dim=dim).fit(y_fit, y_cal, step_frames=H, seed=12)
        x_t = pv.project_x(y_test)
        x0 = np.repeat(x_t[15:16], 16, axis=0)
        xp = np.repeat(x_t[15 - H : 16 - H], 16, axis=0)
        e0 = np.repeat(pv.initial_e(x_t[15], y_test[15])[None, :], 16, axis=0)
        s_pv = pv.rollout_simulate(x0, xp, e0, n_macro_steps=36, rng=np.random.default_rng(3))
        assert s_pv.shape == (16, 360, 18)
        assert np.isfinite(s_pv).all()

    for rk in (3, 6, 12):
        dfm = DynamicFactorModelBaseline(rank=rk).fit(y_fit, y_cal, step_frames=H, seed=13)
        s_dfm = dfm.rollout_simulate(np.repeat(y_test[10:11], 16, axis=0), T_roll, rng=np.random.default_rng(4))
        assert s_dfm.shape == (16, T_roll, 18)
        assert np.isfinite(s_dfm).all()

    # Causality check: perturbing future cal/test entries does not change fit statistics
    y_cal_pert = y_cal.copy()
    y_cal_pert[:] += 50.0
    dfm_a = DynamicFactorModelBaseline(rank=6).fit(y_fit, y_cal, step_frames=H, seed=13)
    dfm_b = DynamicFactorModelBaseline(rank=6).fit(y_fit, y_cal_pert, step_frames=H, seed=13)
    assert np.allclose(dfm_a.C_load_, dfm_b.C_load_)
    assert np.allclose(dfm_a.A_f_, dfm_b.A_f_)


def test_path_calibration_metrics_sensitivity() -> None:
    rng = np.random.default_rng(29)
    T, C, M = 60, 12, 64
    base = _synthetic_multichannel_series(T=T + 20, C=C, seed=29)
    # Generate draws from an AR(1) spatial Gaussian process around a shared smooth trajectory
    W = rng.normal(0.0, 0.7, size=(3, C))
    z_all = rng.normal(0.0, 1.0, size=(M + 1, T, 3))
    for t in range(1, T):
        z_all[:, t, :] = 0.88 * z_all[:, t - 1, :] + 0.45 * z_all[:, t, :]
    traj_all = z_all @ W + rng.normal(0.0, 0.25, size=(M + 1, T, C))
    y_true = traj_all[0]
    samp_good = traj_all[1:]
    samp_over = samp_good * 3.0
    samp_shuf = samp_good[:, rng.permutation(T), :]

    chart = CausalPCAChart(dim=3).fit(base[:80])
    # Construct synthetic W_46 chunks (N_u=8, M, 3, C)
    idx_3 = np.array([19, 24, 29], dtype=np.int64)
    y_chunks = np.stack([y_true[idx_3 + k] for k in range(8)], axis=0)
    w_good = np.stack([samp_good[:, idx_3 + k, :] for k in range(8)], axis=0)
    w_over = np.stack([samp_over[:, idx_3 + k, :] for k in range(8)], axis=0)

    c_good = evaluate_path_calibration(samp_good, y_true, chart=chart, w46_chunks=w_good, y_chunks=y_chunks)
    c_over = evaluate_path_calibration(samp_over, y_true, chart=chart, w46_chunks=w_over, y_chunks=y_chunks)
    c_shuf = evaluate_path_calibration(samp_shuf, y_true)

    assert c_good["vs_05"] < c_over["vs_05"]
    assert c_good["lag1_cov_mse"] < c_shuf["lag1_cov_mse"]
    assert abs(c_good["marginal_cov90"] - 0.90) < abs(c_over["marginal_cov90"] - 0.90)
    assert c_good["joint_9d_cov90"] >= 0.50


def test_low_rank_dynamical_and_epistemic_variance_recovery() -> None:
    rng = np.random.default_rng(47)
    M, K, T, C = 4, 4, 150, 24
    # Heteroscedastic spatially coupled AR(1) teacher dynamical residuals
    B_true = rng.normal(0.0, 0.35, size=(C, 4))
    B_true[:6] *= 2.5
    phi_true = np.linspace(0.4, 0.85, C)
    d_true = np.linspace(0.05, 0.30, C)
    dyn_true = np.zeros((M, K, T, C), dtype=np.float64)
    for t in range(1, T):
        inn = rng.normal(0.0, 1.0, size=(M, K, 4)) @ B_true.T + rng.normal(0.0, 1.0, size=(M, K, C)) * d_true[None, None, :]
        dyn_true[:, :, t, :] = phi_true[None, None, :] * dyn_true[:, :, t - 1, :] + inn

    lr = LowRankDynamicalResidual(rank=6).fit(dyn_true[:, :, :80, :])
    dyn_samp = lr.sample(M=4, K=8, T=70, rng=np.random.default_rng(48))
    assert dyn_samp.shape == (4, 8, 70, C)
    var_ratio = float(np.var(dyn_samp) / max(float(np.var(dyn_true[:, :, 80:, :])), 1e-12))
    assert 0.65 <= var_ratio <= 1.50
    # Per-channel heteroscedasticity & spatial correlation recovered
    assert float(np.corrcoef(np.var(dyn_samp, axis=(0, 1, 2)), np.var(dyn_true[:, :, 80:, :], axis=(0, 1, 2)))[0, 1]) > 0.85

    # FunctionalVarianceCalibrator preserves exact ANOVA identity and recovers 1-hop + off-1-hop spread
    stim = np.zeros((60, C), dtype=np.float64)
    stim[10:14, 0] = 2.0
    m1 = np.zeros((60, C), dtype=bool)
    m1[11:25, 1:4] = True
    dm = np.zeros((60, C), dtype=bool)
    dm[11:25, 0] = True
    tea = rng.normal(0.0, 0.1, size=(4, 60, C))
    tea[:, 11:25, 1:4] *= 3.0
    tea[:, 11:25, 5:10] += rng.normal(0.0, 0.5, size=(4, 1, 5))
    stu = tea * 0.4
    stu[:, :, 5:] = 0.0
    cal = FunctionalVarianceCalibrator().fit(stu, tea, stim, m1, dt=0.5, direct_mask=dm)
    assert cal.c_epi_ > 1.5
    out = cal.apply_ensemble(stu, stim, dt=0.5, direct_and_1hop_mask=(m1 | dm))
    assert np.var(out[:, 11:25, 5:10]) > 1e-3

    nested = out[:, None, :, :] + dyn_samp[:, :4, :60, :]
    anova = epistemic_dynamical_observation_anova(nested)
    assert anova["anova_residual_abs"] < 1e-10

    import decoder.bayesian_distillation as bd

    src = inspect.getsource(bd)
    for forbidden in ("J_rest_mean", "J_high_mean", "E_rev_mean", "g_max_mean", "predicted_kernel_auc_mean"):
        assert forbidden not in src

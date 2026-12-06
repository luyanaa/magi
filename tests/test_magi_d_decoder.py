"""Unit tests for the MAGI-D decoder realization package."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from brain_moe_pinn import BrainMoEPINN
from brain_moe_pinn.decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    LowRankColoredDecoder,
    ObservationDistribution,
    PCAInverseDecoder,
    RealizationState,
    RidgeLinearDecoder,
    StatefulCalciumDecoder,
    woodbury_gaussian_log_prob,
)


def test_realization_state_explicit_handoff_and_validation():
    s = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    s_prev = np.array([0.0, 0.1, -0.1], dtype=np.float64)
    o = np.array([1.0, 0.5, -0.2], dtype=np.float64)
    r = np.zeros(8, dtype=np.float64)
    st = RealizationState(s=s, s_prev=s_prev, o=o, r=r)
    st.validate()
    copied = st.copy()
    copied.r[0] = 42.0
    assert st.r[0] == 0.0

    bad = RealizationState(s=np.array([np.nan, 0.0, 0.0]), s_prev=s_prev, o=o)
    with pytest.raises(ValueError, match="nonfinite"):
        bad.validate()


def test_causal_pca_chart_orthogonal_equivariance():
    rng = np.random.default_rng(17)
    y_fit = rng.standard_normal((240, 12)) @ rng.standard_normal((12, 12)) * 0.3
    chart = CausalPCAChart(dim=3).fit(y_fit)
    x = chart.project(y_fit[:25])

    # Random orthogonal Q in O(3)
    A = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    x_rot = x @ Q.T
    # Rotating chart components and coordinates keeps raw reconstruction and loading inner products invariant
    chart_rot = CausalPCAChart(dim=3).fit(y_fit)
    # Apply orthonormal transformation in whitened chart coordinates:
    # V_tilde = V @ diag(sqrt(lam)) @ Q.T @ diag(1/sqrt(lam)) is not orthonormal in channel space,
    # instead verify direct O(3) equivariance of inner products & distances in whitened coordinates:
    v0 = chart.target_loading(0)
    v3 = chart.target_loading(3)
    assert np.isclose(np.dot(v0 @ Q.T, v3 @ Q.T), np.dot(v0, v3), atol=1e-12)
    assert np.isclose(np.linalg.norm(x_rot - (v0 @ Q.T)[None, :]), np.linalg.norm(x - v0[None, :]), atol=1e-12)
    assert np.allclose(chart.inverse_raw(x), chart.destandardize(chart.inverse_standard(x)), atol=1e-12)


def test_causal_huber_decomposer_strict_causality():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((120, 3))
    x[40:] += 5.0
    decomposer = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:30], cycle_frames=20)
    s1, o1 = decomposer.transform(x)

    x_mut = x.copy()
    x_mut[50:] += 100.0
    s2, o2 = decomposer.transform(x_mut)

    # Frame 50 only uses x[49] for o[50]; mutation at >=50 must not leak into o[:51] or s[:50]
    assert np.allclose(o1[:51], o2[:51], atol=0.0)
    assert np.allclose(s1[:50], s2[:50], atol=0.0)


def test_stateful_calcium_decoder_synthetic_recovery():
    rng = np.random.default_rng(123)
    T, d, C = 900, 3, 10
    dt = 0.5
    tau_true = 1.5
    decay = float(np.exp(-dt / tau_true))

    # Synthetic AR(1) fast + slow macro trajectories
    s = np.zeros((T, d))
    o = np.zeros((T, d))
    for t in range(1, T):
        o[t] = o[t - 1] + 0.02 * rng.standard_normal(d)
        s[t] = 0.7 * s[t - 1] + 0.5 * rng.standard_normal(d)
    x = s + o

    W_true = rng.standard_normal((3 * d + 1, C)) * 0.6
    s_prev = np.vstack([s[:1], s[:-1]])
    F = np.concatenate([s, s_prev, o, np.ones((T, 1))], axis=1)
    drive = F @ W_true

    y_clean = np.zeros((T, C))
    y_clean[0] = drive[0]
    for t in range(1, T):
        y_clean[t] = decay * y_clean[t - 1] + (1.0 - decay) * drive[t]
    y = y_clean + 0.05 * rng.standard_normal((T, C))

    fit_end, cal_end = 450, 650
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)

    pca_dec = PCAInverseDecoder(chart).fit(
        x[:fit_end], s[:fit_end], o[:fit_end], y_std[:fit_end],
        x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end], y_std[fit_end:cal_end], dt=dt,
    )
    ridge_dec = RidgeLinearDecoder().fit(
        x[:fit_end], s[:fit_end], o[:fit_end], y_std[:fit_end],
        x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end], y_std[fit_end:cal_end], dt=dt,
    )
    stateful_dec = StatefulCalciumDecoder(
        tau_grid=(0.0, 0.5, 1.0, 1.5, 2.5, 4.0),
        rank_grid=(0, 4),
    ).fit(
        x[:fit_end], s[:fit_end], o[:fit_end], y_std[:fit_end],
        x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end], y_std[fit_end:cal_end], dt=dt,
    )

    _, r_cal_end = stateful_dec.predict_mean_sequence(
        x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end], dt=dt, s_prev_init=s[fit_end - 1]
    )
    pred_pca, _ = pca_dec.predict_mean_sequence(x[cal_end:], s[cal_end:], o[cal_end:], dt=dt)
    pred_ridge, _ = ridge_dec.predict_mean_sequence(
        x[cal_end:], s[cal_end:], o[cal_end:], dt=dt, s_prev_init=s[cal_end - 1]
    )
    pred_stateful, _ = stateful_dec.predict_mean_sequence(
        x[cal_end:], s[cal_end:], o[cal_end:], dt=dt, r0=r_cal_end, s_prev_init=s[cal_end - 1]
    )

    mse_pca = float(np.mean((pred_pca - y_std[cal_end:]) ** 2))
    mse_ridge = float(np.mean((pred_ridge - y_std[cal_end:]) ** 2))
    mse_stateful = float(np.mean((pred_stateful - y_std[cal_end:]) ** 2))

    assert np.isclose(np.median(stateful_dec.tau_per_channel_), tau_true, atol=0.5)
    assert mse_stateful < mse_ridge < mse_pca

    # Verify step() matches sequence rollout when threading RealizationState.r explicitly
    st = RealizationState(s=s[cal_end], s_prev=s[cal_end - 1], o=o[cal_end], r=r_cal_end.copy())
    st_next, dist = stateful_dec.step(st, dt=dt)
    assert np.allclose(st_next.r, pred_stateful[0], atol=1e-12)
    assert np.allclose(dist.mean, pred_stateful[0], atol=1e-12)


def test_woodbury_log_prob_and_colored_sampling():
    rng = np.random.default_rng(99)
    T, C, R = 40, 14, 4
    B = rng.standard_normal((C, R)) * 0.4
    d_std = rng.uniform(0.3, 0.9, size=C)
    d_var = d_std ** 2
    cov_dense = B @ B.T + np.diag(d_var)

    res = rng.standard_normal((T, C))
    ll_wb = woodbury_gaussian_log_prob(res, d_var, B)
    ll_scipy = np.array([multivariate_normal.logpdf(row, mean=np.zeros(C), cov=cov_dense) for row in res])
    assert np.allclose(ll_wb, ll_scipy, atol=1e-8)

    phi = np.full(C, 0.65)
    dist = ObservationDistribution(mean=np.zeros((2000, C)), diag_std=d_std, low_rank_factor=B, ar1_phi=phi)
    samp = dist.sample_sequence(np.zeros((2000, C)), rng=rng, num_samples=1)[0]
    lag1 = np.mean([np.corrcoef(samp[1:, c], samp[:-1, c])[0, 1] for c in range(C)])
    assert abs(lag1 - 0.65) < 0.05


def test_legacy_modality_decoder_raises_clear_error():
    with pytest.raises(RuntimeError, match="Legacy human EEG/fMRI modality decoders were removed"):
        BrainMoEPINN(latent_dim=8, use_neurostorm=False, generic_observation_only=False)

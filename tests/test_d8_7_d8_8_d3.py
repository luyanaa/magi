"""Unit tests for Phase D Batch D3 (D8.7 partial observation selection & D8.8 intervention feedback)."""
from __future__ import annotations

import numpy as np

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    MacroFeedbackTwinWrapper,
    compute_observability_diagnostics,
    select_channels_by_strategy,
    static_matched_filter_predict,
)
from decoder.functional_graph import FunctionalGraphDecoder, causal_lag_basis


def _synthetic_twin_with_evoked(seed: int = 31):
    rng = np.random.default_rng(seed)
    T, C, H, dt = 240, 24, 4, 0.5
    latent = np.zeros((T, 3), dtype=np.float64)
    A = np.diag([0.88, 0.84, 0.80])
    for t in range(1, T):
        latent[t] = latent[t - 1] @ A.T + rng.standard_normal(3) * 0.25
    V_true, _ = np.linalg.qr(rng.standard_normal((C, 3)))
    y = latent @ V_true.T + rng.standard_normal((T, C)) * 0.08

    fit_end, cal_end = 120, 180
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = hub.transform(x)

    gen = IntegratedMAGIDGenerator(
        macro_cov_scale_grid=(1.0,), anchor_budget_grid=(1.0,), res_budget_grid=(0.5,),
    ).fit(chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end], y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end], dt=dt, step_frames=H, seed=seed)

    B = len(gen.tau_bins_s)
    fg = FunctionalGraphDecoder(tau_bins_s=gen.tau_bins_s).fit(
        np.zeros((fit_end, C)), y_std[:fit_end], np.zeros((cal_end - fit_end, C)), y_std[fit_end:cal_end], dt=dt
    )
    fg.theta_self_shared_ = np.full(B, 0.5, dtype=np.float64)
    fg.W_self_delta_ = np.zeros((C, B), dtype=np.float64)
    fg.theta_shared_graph_ = np.zeros(2 * B, dtype=np.float64)
    fg.A_gap_norm_ = np.zeros((C, C), dtype=np.float64)
    fg.A_chem_norm_ = np.zeros((C, C), dtype=np.float64)
    gen.evoked_shared = fg
    return MAGIDDigitalTwin(gen), y_std, x, s, o, cal_end, H, dt


def test_d8_7_channel_selection_and_static_matched_filter():
    twin, y_std, x, s, o, cal_end, H, _ = _synthetic_twin_with_evoked(seed=31)
    k = 6
    m_rand = select_channels_by_strategy(twin, k, "random", seed=5)
    m_pca = select_channels_by_strategy(twin, k, "pca_loading")
    m_gram = select_channels_by_strategy(twin, k, "gramian_greedy", horizon_blocks=6)
    assert int(np.sum(m_rand)) == k and int(np.sum(m_pca)) == k and int(np.sum(m_gram)) == k
    assert np.array_equal(m_gram, select_channels_by_strategy(twin, k, "gramian_greedy", horizon_blocks=6))

    d_gram = compute_observability_diagnostics(twin, obs_channel_mask=m_gram, horizon_blocks=6)
    d_rand = compute_observability_diagnostics(twin, obs_channel_mask=m_rand, horizon_blocks=6)
    assert d_gram["logdet_Wo_x"] >= d_rand["logdet_Wo_x"] - 1e-9

    # Zero hidden-channel leakage on static matched filter & KF
    y_seg = y_std[cal_end + 1 : cal_end + 1 + 4 * H].copy()
    y_cor = y_seg.copy()
    y_cor[:, ~m_gram] += 1e6
    yh1, xh1 = static_matched_filter_predict(twin.V, y_seg, m_gram)
    yh2, xh2 = static_matched_filter_predict(twin.V, y_cor, m_gram)
    assert yh1.shape == y_seg.shape and xh1.shape == (4 * H, 3)
    assert np.allclose(yh1, yh2, atol=1e-10)
    assert np.allclose(xh1, xh2, atol=1e-10)


def test_d8_8_macro_feedback_wrapper_invariance_and_specificity():
    twin, y_std, x, s, o, cal_end, H, dt = _synthetic_twin_with_evoked(seed=37)
    wrap = MacroFeedbackTwinWrapper(twin)
    b0 = twin.initial_belief_at(cal_end, y_std[: cal_end + 1], x[: cal_end + 1], s[: cal_end + 1], o[: cal_end + 1])

    # 1. Zero stimulus yields bit-exact identity
    u_zero = np.zeros((6 * H, twin.C), dtype=np.float64)
    wrap.B_macro_ = np.eye(3, dtype=np.float64) * 0.4
    cf0 = wrap.simulate_counterfactual(b0, u_zero, n_macro_steps=6, num_samples=4, seed=11, stochastic=False)
    assert float(np.max(np.abs(cf0["delta_y"]))) == 0.0

    # 2. B_macro == 0 has zero latent macro state transition shift
    u_p = np.zeros((6 * H, twin.C), dtype=np.float64)
    u_p[0:H, 0] = 3.0
    wrap.B_macro_ = np.zeros((3, 3), dtype=np.float64)
    cf_null = wrap.simulate_counterfactual(b0, u_p, n_macro_steps=6, num_samples=4, seed=11, stochastic=False)
    assert float(np.max(np.abs(cf_null["delta_latent_x"]))) == 0.0

    # 3. Nonzero B_macro produces persistent post-pulse latent macro shift after pulse ends
    wrap.B_macro_ = np.eye(3, dtype=np.float64) * 0.5
    cf_pos = wrap.simulate_counterfactual(b0, u_p, n_macro_steps=6, num_samples=4, seed=11, stochastic=False)
    assert float(np.mean(np.abs(cf_pos["delta_latent_x"][:, -2:, :]))) > 1e-4

    # 4. Null data (beta=0) yields tiny or zero fitted B_macro without hallucination
    wrap2 = MacroFeedbackTwinWrapper(twin)
    u_fit = np.zeros((120, twin.C), dtype=np.float64)
    u_fit[20:24, 0] = 3.0
    u_cal = np.zeros((60, twin.C), dtype=np.float64)
    u_cal[12:16, 0] = 3.0
    wrap2.fit_macro_feedback(y_std[:120], x[:120], u_fit, y_std[120:180], x[120:180], u_cal)
    assert float(np.max(np.abs(wrap2.B_macro_))) < 0.25

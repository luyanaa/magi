"""Behavioral tests for the N2-0 future-only Gaussian oracle contracts."""

import numpy as np

from tools import n2_0_gaussian_prediction_oracle as n2


def test_channel_major_taps_and_future_only_split_match_direct_projection():
    rng = np.random.default_rng(20261012)
    channels, width, components, frames = 3, 7, 2, 40
    raw = rng.normal(size=(channels, frames))
    projector = rng.normal(size=(channels * width, components))
    taps = n2.channel_major_taps(projector, channels, width)

    windows = np.stack([
        raw[:, start:start + width].reshape(-1)
        for start in range(frames - width + 1)
    ])
    direct = windows @ projector
    by_tap = np.zeros_like(direct)
    for a in range(width):
        by_tap += raw[:, a:a + len(direct)].T @ taps[a].T
    np.testing.assert_allclose(by_tap, direct, rtol=1e-13, atol=1e-13)

    for horizon in (2, width, width + 3):
        ends = np.arange(width - 1, frames - horizon)
        known, future = n2.split_future_only_components(raw, taps, horizon, ends)
        target = direct[ends + horizon - (width - 1)]
        np.testing.assert_allclose(known + future, target, rtol=1e-13, atol=1e-13)
        if horizon >= width:
            np.testing.assert_array_equal(known, np.zeros_like(known))
            np.testing.assert_allclose(future, target, rtol=1e-13, atol=1e-13)


def test_realified_rfft_endpoints_define_half_second_moments():
    n_frames, channels = 8, 2
    spectrum = np.broadcast_to(
        np.eye(channels, dtype=np.complex128),
        (n_frames // 2 + 1, channels, channels),
    ).copy()
    gamma, effective = n2.effective_lag_covariances(
        spectrum, n_frames, max_abs_lag=3, jitter=0.0)

    # Two real endpoints contribute half each; three interior positive bins
    # contribute twice: (1/2 + 2*3 + 1/2) / 8 = 7/8.
    np.testing.assert_allclose(gamma[0], 0.875 * np.eye(channels), atol=1e-15)
    np.testing.assert_allclose(effective[0], 0.5 * np.eye(channels), atol=0.0)
    np.testing.assert_allclose(effective[-1], 0.5 * np.eye(channels), atol=0.0)
    for lag in range(1, 4):
        np.testing.assert_allclose(gamma[-lag], gamma[lag].T, atol=1e-15)


def test_iid_raw_gaussian_has_zero_future_only_history_gain():
    rng = np.random.default_rng(20261013)
    channels, width, components, history = 3, 5, 2, 3
    projector = rng.normal(size=(channels * width, components))
    taps = n2.channel_major_taps(projector, channels, width)
    max_lag = width + 2 + history + (width - 1)
    gamma = {
        lag: np.zeros((channels, channels), dtype=np.float64)
        for lag in range(-max_lag, max_lag + 1)
    }
    gamma[0] = np.diag([0.5, 1.25, 2.0])
    context = n2._history_context(taps, gamma, history, rtol=1e-12)

    for horizon in (1, width, width + 2):
        result = n2._history_oracle(
            taps, gamma, horizon, history, rtol=1e-12, context=context)
        assert abs(result["delta_oracle_direct"]) < 1e-11
        assert abs(result["delta_oracle_fwl"]) < 1e-11

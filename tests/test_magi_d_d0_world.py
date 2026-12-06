"""Unit tests for the D0 synthetic worlds (no SVI/pyro dependency)."""
from __future__ import annotations

import numpy as np

from brain_moe_pinn.decoder import CausalPCAChart
from brain_moe_pinn.decoder.c22_event_calibration import EventHeteroscedasticScale


def test_spontaneous_world_generator_is_finite_and_deterministic():
    from brain_moe_pinn.experiments.decoder_realization_round.d0_spontaneous_world import (  # type: ignore
        SpontaneousWorldConfig,
        sample_theta,
        simulate_trajectory,
    )

    cfg = SpontaneousWorldConfig(C=8, d=2, T=160, r_perp=2, r_obs=2, macro_step_frames=5)
    rng = np.random.default_rng(3)
    theta = sample_theta(rng, cfg)
    a = simulate_trajectory(theta, cfg, process_seed=11)
    b = simulate_trajectory(theta, cfg, process_seed=11)
    for key in ("y", "s", "o", "a", "r", "o_perp"):
        assert np.isfinite(a[key]).all()
        assert a[key].shape[0] == cfg.T
    assert np.array_equal(a["y"], b["y"])
    assert np.array_equal(a["s"], b["s"])


def test_clean_tau_profile_recovery():
    from brain_moe_pinn.experiments.decoder_realization_round.d0_spontaneous_world import (  # type: ignore
        _filter_features,
        estimate_reporter_tau,
    )

    rng = np.random.default_rng(9)
    T, d, C = 600, 2, 5
    dt = 0.5
    s = np.zeros((T, d))
    o = np.zeros((T, d))
    for t in range(1, T):
        s[t] = 0.5 * s[t - 1] + rng.standard_normal(d)
        o[t] = 0.98 * o[t - 1] + 0.02 * rng.standard_normal(d)
    W = rng.standard_normal((2 * d, C))
    drive = np.concatenate([s, o], axis=1) @ W
    tau_true = np.array([0.5, 1.0, 1.5, 2.0, 3.0])
    decay = np.exp(-dt / tau_true)
    r = np.zeros((T, C))
    r[0] = drive[0]
    for t in range(1, T):
        r[t] = decay * r[t - 1] + (1.0 - decay) * drive[t]
    y = r + 0.03 * rng.standard_normal((T, C))
    chart = CausalPCAChart(dim=2).fit(y[:300])
    y_std = chart.standardize(y)
    grid = tuple(float(v) for v in np.geomspace(0.2, 5.0, 25))
    tau_hat, _, _ = estimate_reporter_tau(
        chart,
        y_std[:300], s[:300], s[:300], o[:300],
        y_std[300:450], s[300:450], s[300:450], o[300:450],
        dt=dt, tau_grid=grid, use_anchor=False,
    )
    rel = np.abs(tau_hat - tau_true) / tau_true
    assert np.median(rel) < 0.20


def test_variance_decomposition_run_is_finite():
    from brain_moe_pinn.experiments.decoder_realization_round.d0_spontaneous_world import (  # type: ignore
        SpontaneousWorldConfig,
        variance_decomposition_run,
    )

    cfg = SpontaneousWorldConfig(C=6, d=2, T=80, r_perp=2, r_obs=2, macro_step_frames=5)
    out = variance_decomposition_run(cfg, obs_scale=1.0, dyn_scale=1.0, epi_scale=1.0, seed=5, M=3, P=2, O=2)
    for key in ("obs_var", "dyn_var", "epi_var", "total_var"):
        assert np.isfinite(out[key])
        assert out[key] >= 0.0
    assert abs(out["obs_frac"] + out["dyn_frac"] + out["epi_frac"] - 1.0) < 1e-9


def test_response_kernel_shapes():
    from brain_moe_pinn.experiments.decoder_realization_round.d0_evoked_world import (  # type: ignore
        _response_kernels,
        _single_target_stim,
    )

    T, C = 260, 30
    targets = np.array([5, 12, 20])
    stim = _single_target_stim(C, T, targets, width=5, spacing=52, amp=1.0)
    y = np.random.default_rng(2).standard_normal((T, C))
    kernels, used = _response_kernels(y, stim, targets, width=5, spacing=52, n_lags=5, baseline=3)
    assert kernels.shape == (3, C, 5)
    assert np.array_equal(used, targets)


def test_variance_decomposition_cross_invariance():
    from brain_moe_pinn.experiments.decoder_realization_round.d0_spontaneous_world import (  # type: ignore
        SpontaneousWorldConfig,
        variance_decomposition_run,
    )

    cfg = SpontaneousWorldConfig(C=6, d=2, T=80, r_perp=2, r_obs=2, macro_step_frames=5)
    base = variance_decomposition_run(cfg, obs_scale=1.0, dyn_scale=1.0, epi_scale=1.0, seed=5, M=6, P=4, O=3)
    obs_hi = variance_decomposition_run(cfg, obs_scale=2.0, dyn_scale=1.0, epi_scale=1.0, seed=5, M=6, P=4, O=3)
    dyn_hi = variance_decomposition_run(cfg, obs_scale=1.0, dyn_scale=2.0, epi_scale=1.0, seed=5, M=6, P=4, O=3)
    epi_hi = variance_decomposition_run(cfg, obs_scale=1.0, dyn_scale=1.0, epi_scale=2.0, seed=5, M=6, P=4, O=3)

    assert obs_hi["obs_var"] > base["obs_var"]
    assert abs(obs_hi["dyn_var"] - base["dyn_var"]) < 1e-12
    assert abs(obs_hi["epi_var"] - base["epi_var"]) < 1e-12

    assert dyn_hi["dyn_var"] > base["dyn_var"]
    assert abs(dyn_hi["obs_var"] - base["obs_var"]) < 1e-12

    assert epi_hi["epi_var"] > base["epi_var"]


def test_multi_target_stim_covers_test_window():
    from brain_moe_pinn.experiments.decoder_realization_round.d0_evoked_world import (  # type: ignore
        _multi_target_stim,
    )

    targets = np.linspace(10, 290, 10, dtype=int)
    stim = _multi_target_stim(300, 600, targets)
    assert stim[420:].sum() > 0.0

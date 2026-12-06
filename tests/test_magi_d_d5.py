"""Unit tests for MAGI-D D5 stochastic autonomous slow-fast realization."""
from __future__ import annotations

import numpy as np

from brain_moe_pinn.decoder import (
    AdaptiveOrthogonalAnchor,
    AutonomousRealizationGenerator,
    CausalHuberDecomposer,
    CausalPCAChart,
)


def _synthetic_d5_world(seed: int = 11, T: int = 400, C: int = 10, d: int = 3, rw_perp: bool = False):
    rng = np.random.default_rng(seed)
    dt = 0.5
    s = np.zeros((T, d))
    o = np.zeros((T, d))
    for t in range(1, T):
        s[t] = 0.6 * s[t - 1] + 0.4 * rng.standard_normal(d)
        o[t] = 0.96 * o[t - 1] + 0.08 * rng.standard_normal(d)
    W = rng.standard_normal((2 * d, C)) * 0.4
    drive = np.concatenate([s, o], axis=1) @ W
    tau = np.linspace(0.6, 2.0, C)
    decay = np.exp(-dt / tau)
    r = np.zeros((T, C))
    r[0] = drive[0]
    for t in range(1, T):
        r[t] = decay * r[t - 1] + (1.0 - decay) * drive[t]
    perp = np.zeros((T, C))
    phi_p = 0.999 if rw_perp else 0.70
    sig_p = 0.08 if rw_perp else 0.15
    for t in range(1, T):
        perp[t] = phi_p * perp[t - 1] + sig_p * rng.standard_normal(C)
    y = r + perp + 0.08 * rng.standard_normal((T, C))
    return y, dt


def _fit_gen(y: np.ndarray, dt: float = 0.5, step_frames: int = 10) -> tuple[AutonomousRealizationGenerator, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fit_end, cal_end = int(0.5 * y.shape[0]), int(0.75 * y.shape[0])
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=step_frames)
    s, o = huber.transform(x)
    gen = AutonomousRealizationGenerator().fit(
        chart,
        y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=dt,
        step_frames=step_frames,
    )
    return gen, y_std, x, s, o


def test_autonomous_deterministic_semigroup_exact():
    y, dt = _synthetic_d5_world(seed=17, T=400)
    gen, y_std, x, s, o = _fit_gen(y, dt=dt, step_frames=10)
    u = 300
    st0 = gen.initial_state_at(u, y_std[: u + 1], x[: u + 1], s[: u + 1], o[: u + 1])

    y_direct, st_direct = gen.rollout_simulate(
        st0, n_macro_steps=12, num_samples=1, stochastic=False, substep_bridge=False
    )
    y_1, st_1 = gen.rollout_simulate(
        st0, n_macro_steps=6, num_samples=1, stochastic=False, substep_bridge=False
    )
    y_2, st_2 = gen.rollout_simulate(
        st_1, n_macro_steps=6, num_samples=1, stochastic=False, substep_bridge=False
    )
    y_chained = np.concatenate([y_1, y_2], axis=1)
    assert np.allclose(y_direct, y_chained, atol=1e-10, rtol=1e-10)
    assert np.allclose(st_direct.r, st_2.r, atol=1e-10)
    assert np.allclose(st_direct.o_perp, st_2.o_perp, atol=1e-10)


def test_autonomous_stochastic_moment_semigroup():
    y, dt = _synthetic_d5_world(seed=23, T=400)
    gen, y_std, x, s, o = _fit_gen(y, dt=dt, step_frames=10)
    u = 300
    st0 = gen.initial_state_at(u, y_std[: u + 1], x[: u + 1], s[: u + 1], o[: u + 1])

    M = 256
    y_direct, _ = gen.rollout_simulate(
        st0, n_macro_steps=8, num_samples=M, rng=np.random.default_rng(101), stochastic=True, substep_bridge=True
    )
    _, st_1 = gen.rollout_simulate(
        st0, n_macro_steps=4, num_samples=M, rng=np.random.default_rng(202), stochastic=True, substep_bridge=True
    )
    y_2, _ = gen.rollout_simulate(
        st_1, n_macro_steps=4, num_samples=M, rng=np.random.default_rng(303), stochastic=True, substep_bridge=True
    )

    # Compare 1st & 2nd moments over frames 40..79 (steps 5..8).
    d_tail = y_direct[:, 40:, :]
    c_tail = y_2
    std_d = np.std(d_tail, axis=0)
    std_c = np.std(c_tail, axis=0)
    mean_z_diff = float(np.mean(np.abs(np.mean(c_tail, axis=0) - np.mean(d_tail, axis=0)) / np.maximum(std_d, 1e-2)))
    std_rel = float(np.mean(np.abs(std_c - std_d) / np.maximum(std_d, 1e-3)))
    assert mean_z_diff < 0.30
    assert std_rel < 0.15


def test_adaptive_anchor_selects_persist_on_rw_and_ou_on_stationary():
    rng = np.random.default_rng(31)
    T, C, d, dt = 600, 8, 2, 0.5
    t = np.arange(T)[:, None]
    y_drift = 0.015 * t * np.linspace(1.0, -1.0, C)[None, :] + 0.08 * rng.standard_normal((T, C))
    y_st = np.zeros((T, C))
    for k in range(1, T):
        y_st[k] = 0.75 * y_st[k - 1] + 0.25 * rng.standard_normal(C)

    def _fit_anch(y: np.ndarray) -> AdaptiveOrthogonalAnchor:
        chart = CausalPCAChart(dim=d).fit(y[:300])
        ys = chart.standardize(y)
        return AdaptiveOrthogonalAnchor().fit(chart, ys[:300], ys[300:450], dt=dt, step_frames=10)

    anch_drift = _fit_anch(y_drift)
    anch_st = _fit_anch(y_st)
    assert anch_drift.lambda_shrink_ <= 0.25
    assert anch_st.lambda_shrink_ >= 0.50
    assert float(np.median(anch_drift.phi_eff_)) > float(np.median(anch_st.phi_eff_))


def test_autonomous_freerun_is_finite_over_180s():
    y, dt = _synthetic_d5_world(seed=41, T=400)
    gen, y_std, x, s, o = _fit_gen(y, dt=dt, step_frames=10)
    u = 300
    st0 = gen.initial_state_at(u, y_std[: u + 1], x[: u + 1], s[: u + 1], o[: u + 1])
    # 36 macro steps * 10 frames * 0.5s = 180s pure Simulate rollout
    y_sim, end_st = gen.rollout_simulate(
        st0, n_macro_steps=36, num_samples=8, rng=np.random.default_rng(7), stochastic=True, substep_bridge=True
    )
    assert y_sim.shape == (8, 360, y.shape[1])
    assert np.isfinite(y_sim).all()
    assert np.isfinite(end_st.r).all() and np.isfinite(end_st.o_perp).all()

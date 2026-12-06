"""Unit & contract tests for Consolidation Batch 2 (D5.3 IntegratedMAGIDGenerator)."""
from __future__ import annotations

import numpy as np

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    IntegratedMAGIDGenerator,
)


def _synthetic_integrated_data(T: int = 800, C: int = 16, seed: int = 99):
    rng = np.random.default_rng(seed)
    k = 3
    f = np.zeros((T, k), dtype=np.float64)
    for t in range(1, T):
        f[t] = 0.90 * f[t - 1] + rng.normal(0.0, 0.35, size=k)
    W = rng.normal(0.0, 0.65, size=(k, C))
    e = np.zeros((T, C), dtype=np.float64)
    phi_e = rng.uniform(0.55, 0.80, size=C)
    for t in range(1, T):
        e[t] = phi_e * e[t - 1] + rng.normal(0.0, 0.25, size=C)
    nu = rng.normal(0.0, 0.12, size=(T, C))
    y = f @ W + e + nu
    A = np.zeros((C, C), dtype=bool)
    for i in range(C):
        A[(i + 1) % C, i] = True
    return y, A


def _fit_integrated(T: int = 720, C: int = 16, seed: int = 99):
    y, A = _synthetic_integrated_data(T=T, C=C, seed=seed)
    fit_end, cal_end = int(0.5 * T), int(0.75 * T)
    H = 8
    dt = 0.5
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)

    gen = IntegratedMAGIDGenerator().fit(
        chart,
        y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=dt, step_frames=H, seed=seed,
    )
    return gen, chart, y_std, x, s, o, A, fit_end, cal_end, dt, H


def test_zero_u_exact_invariance_and_subspace_orthogonality() -> None:
    gen, chart, y_std, x, s, o, A, fit_end, cal_end, dt, H = _fit_integrated(seed=101)
    u = fit_end + 16
    st = gen.initial_state_at(u, y_std[: u + 1], x[: u + 1], s[: u + 1], o[: u + 1])

    y_no_kc, _ = gen.rollout_simulate(st, 6, num_samples=8, rng=np.random.default_rng(7), stochastic=True)

    # Fit evoked operator with synthetic pulses
    C = y_std.shape[1]
    u_all = np.zeros_like(y_std)
    for t0 in range(12, fit_end - 8, 30):
        u_all[t0 : t0 + 4, (t0 // 30) % C] = 2.0
    for t0 in range(fit_end + 10, cal_end - 8, 30):
        u_all[t0 : t0 + 4, (t0 // 30) % C] = 2.0
    res_f = np.random.default_rng(8).normal(0.0, 0.1, size=u_all[:fit_end].shape)
    res_c = np.random.default_rng(9).normal(0.0, 0.1, size=u_all[fit_end:cal_end].shape)
    gen.fit_evoked_operator(u_all[:fit_end], res_f, u_all[fit_end:cal_end], res_c, A, A, A)

    u_zero = np.zeros((6 * H, C), dtype=np.float64)
    out_with_zero_u = gen.rollout_simulate(
        st, 6, num_samples=8, rng=np.random.default_rng(7), stochastic=True, u_seq=u_zero, return_components=True
    )
    assert np.max(np.abs(out_with_zero_u["y"] - y_no_kc)) == 0.0
    assert out_with_zero_u["budget"]["macro_orthogonality_leak"] < 1e-12


def test_evoked_drive_injection_algebraic_equivalence() -> None:
    gen, chart, y_std, x, s, o, A, fit_end, cal_end, dt, H = _fit_integrated(seed=202)
    C = y_std.shape[1]
    u_all = np.zeros_like(y_std)
    for t0 in range(12, cal_end - 8, 28):
        u_all[t0 : t0 + 4, (t0 // 28) % C] = 2.0
    res_f = np.zeros((fit_end, C), dtype=np.float64)
    res_c = np.zeros((cal_end - fit_end, C), dtype=np.float64)
    # Plant clean direct & 1-hop signal
    from decoder.functional_graph import _reporter_filter_basis, causal_lag_basis

    dec_vec = gen.decoder.stateful.decay_per_channel_
    psi_f = causal_lag_basis(u_all[:fit_end], dt=dt)
    psi_c = causal_lag_basis(u_all[fit_end:cal_end], dt=dt, psi0=psi_f[-1])
    for seg_p, res_seg in ((psi_f, res_f), (psi_c, res_c)):
        for c in range(C):
            rc = _reporter_filter_basis(seg_p, float(dec_vec[c]))
            res_seg[:, c] = 0.8 * rc[:, c, 0] + 0.35 * rc[:, (c - 1) % C, 0]

    gen.fit_evoked_operator(u_all[:fit_end], res_f, u_all[fit_end:cal_end], res_c, A, A, A)
    st = gen.initial_state_at(fit_end + 16, y_std[: fit_end + 17], x[: fit_end + 17], s[: fit_end + 17], o[: fit_end + 17])

    u_test = np.zeros((4 * H, C), dtype=np.float64)
    u_test[4:8, 0] = 2.0
    u_test[16:20, 3] = 2.0
    y_no_u, _ = gen.rollout_simulate(st, 4, num_samples=1, stochastic=False, u_seq=None, ablate="no_e")
    y_with_u, _ = gen.rollout_simulate(st, 4, num_samples=1, stochastic=False, u_seq=u_test, ablate="no_e")
    diff_unified = y_with_u[0] - y_no_u[0]
    delta_standalone = gen.evoked_shared.predict_delta(u_test, dt=dt, decay_per_channel=dec_vec)
    assert np.allclose(diff_unified, delta_standalone, atol=1e-10, rtol=1e-10)


def test_variance_budget_accounting_and_ablations() -> None:
    gen, _, y_std, x, s, o, A, fit_end, cal_end, dt, H = _fit_integrated(seed=303)
    C = y_std.shape[1]
    u_all = np.zeros((cal_end, C), dtype=np.float64)
    u_all[10:14, 0] = 2.0
    gen.fit_evoked_operator(
        u_all[:fit_end],
        np.random.default_rng(1).normal(0, 0.2, size=(fit_end, C)),
        u_all[fit_end:cal_end],
        np.random.default_rng(2).normal(0, 0.2, size=(cal_end - fit_end, C)),
        A, A, A,
    )
    gen.res_budget_scale_ = max(gen.res_budget_scale_, 0.5)
    gen.anchor_budget_scale_ = max(gen.anchor_budget_scale_, 0.5)

    st = gen.initial_state_at(fit_end + 16, y_std[: fit_end + 17], x[: fit_end + 17], s[: fit_end + 17], o[: fit_end + 17])
    u_pulse = np.zeros((8 * H, C), dtype=np.float64)
    u_pulse[6:10, 0] = 2.0

    full = gen.rollout_simulate(st, 8, num_samples=32, rng=np.random.default_rng(5), stochastic=True, u_seq=u_pulse, return_components=True)
    b = full["budget"]
    assert abs((b["mc_sum_component_vars"] + b["mc_cross_term_var"]) - b["mc_var_y_total"]) < 1e-12
    assert abs((b["temp_sum_component_vars"] + b["temp_cross_term_var"]) - b["temp_var_y_total"]) < 1e-12

    # Colored e_t should be temporally correlated, white nu_t near zero lag-1 ACF
    e0 = full["e"]
    nu0 = full["nu"]
    def _acf1(arr):
        ac = arr - np.mean(arr, axis=1, keepdims=True)
        d = np.sum(ac * ac, axis=1)
        m = d > 1e-10
        num = np.sum(ac[:, 1:] * ac[:, :-1], axis=1)
        return float(np.mean(num[m] / d[m])) if np.any(m) else 0.0

    assert _acf1(e0) > 0.25
    assert abs(_acf1(nu0)) < 0.15

    # Exact leave-one-out ablations
    b_nxi = gen.rollout_simulate(st, 8, num_samples=16, rng=np.random.default_rng(5), stochastic=True, u_seq=u_pulse, return_components=True, ablate="no_xi")["budget"]
    assert b_nxi["mc_var_r"] < 1e-24
    b_nze = gen.rollout_simulate(st, 8, num_samples=16, rng=np.random.default_rng(5), stochastic=True, u_seq=u_pulse, return_components=True, ablate="no_zeta")["budget"]
    assert b_nze["mc_var_o_perp"] < 1e-24
    o_ne = gen.rollout_simulate(st, 8, num_samples=16, rng=np.random.default_rng(5), stochastic=True, u_seq=u_pulse, return_components=True, ablate="no_e")
    assert np.allclose(o_ne["e"], 0.0) and o_ne["budget"]["mc_var_e"] == 0.0
    o_nnu = gen.rollout_simulate(st, 8, num_samples=16, rng=np.random.default_rng(5), stochastic=True, u_seq=u_pulse, return_components=True, ablate="no_nu")
    assert np.allclose(o_nnu["nu"], 0.0) and o_nnu["budget"]["mc_var_nu"] == 0.0
    y_nkc, _ = gen.rollout_simulate(st, 8, num_samples=16, rng=np.random.default_rng(5), stochastic=True, u_seq=u_pulse, ablate="no_Kc")
    y_zerou, _ = gen.rollout_simulate(st, 8, num_samples=16, rng=np.random.default_rng(5), stochastic=True, u_seq=None)
    assert np.allclose(y_nkc, y_zerou)


def test_pulsed_180s_autonomous_freerun_finite() -> None:
    gen, _, y_std, x, s, o, A, fit_end, cal_end, dt, H = _fit_integrated(T=900, seed=404)
    C = y_std.shape[1]
    u_all = np.zeros((cal_end, C), dtype=np.float64)
    u_all[20:24, 1] = 2.0
    gen.fit_evoked_operator(
        u_all[:fit_end],
        np.random.default_rng(3).normal(0, 0.1, size=(fit_end, C)),
        u_all[fit_end:cal_end],
        np.random.default_rng(4).normal(0, 0.1, size=(cal_end - fit_end, C)),
        A, A, A,
    )
    st = gen.initial_state_at(cal_end - 1, y_std[:cal_end], x[:cal_end], s[:cal_end], o[:cal_end])
    n_steps_180 = int(round(180.0 / (H * dt)))
    u_fr = np.zeros((n_steps_180 * H, C), dtype=np.float64)
    for k in range(8):
        t0 = 15 + k * 40
        u_fr[t0 : t0 + 4, k % C] = 2.0
    y_fr, _ = gen.rollout_simulate(st, n_steps_180, num_samples=8, rng=np.random.default_rng(6), stochastic=True, u_seq=u_fr)
    assert np.isfinite(y_fr).all()
    half = y_fr.shape[1] // 2
    vdr = float(np.mean(np.var(y_fr[:, half:, :], axis=1)) / max(float(np.mean(np.var(y_fr[:, :half, :], axis=1))), 1e-8))
    assert 0.3 <= vdr <= 3.0

"""Unit tests for Phase C Batch C1 (D8.4 counterfactuals & D8.5 twin diagnostics + decoupling)."""
from __future__ import annotations

import numpy as np

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    DecoupledFilterAssimilator,
    DistilledFunctionalEnsemble,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    NonlinearBiophysicalCounterfactualWorld,
    StateConditionedEvokedOperator,
    compute_controllability_diagnostics,
    compute_double_pulse_superposition,
    compute_observability_diagnostics,
    compute_synchronizability_diagnostics,
    extract_evoked_coupling_matrix,
    run_paired_counterfactual,
)


def _fit_synthetic_twin(seed: int = 11, C: int = 16, T: int = 240, H: int = 6, with_evoked: bool = False):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64) * 0.5
    latent = np.column_stack([np.sin(0.25 * t), np.cos(0.19 * t), np.sin(0.11 * t + 0.4)])
    loadings = rng.standard_normal((C, 3)) * 0.65
    y = latent @ loadings.T + rng.standard_normal((T, C)) * 0.15

    fit_end, cal_end = 120, 180
    chart = CausalPCAChart(dim=3).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)

    gen = IntegratedMAGIDGenerator(
        macro_cov_scale_grid=(1.0,),
        anchor_budget_grid=(0.40,),
        res_budget_grid=(0.50,),
    ).fit(
        chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=0.5, step_frames=H, seed=seed,
    )
    if with_evoked:
        u = np.zeros((T, C), dtype=np.float64)
        u[20:24, 0] = 2.0
        u[60:64, 1] = 2.0
        u[135:139, 0] = 2.0
        res = np.zeros((T, C), dtype=np.float64)
        res[21:28, 0] = 0.8
        res[61:68, 1] = 0.8
        res[136:143, 0] = 0.8
        A = rng.random((C, C)) < 0.2
        np.fill_diagonal(A, False)
        gen.fit_evoked_operator(u[:fit_end], res[:fit_end], u[fit_end:cal_end], res[fit_end:cal_end], A, A, A)

    twin = MAGIDDigitalTwin(gen)
    return twin, y_std, x, s, o, cal_end, H


def _tiny_distilled_ensemble(C: int = 12, M: int = 4, B: int = 4, seed: int = 7) -> DistilledFunctionalEnsemble:
    rng = np.random.default_rng(seed)
    names = tuple(f"N{i:03d}" for i in range(C))
    src, dst = [], []
    d_src, d_dst = [], []
    for i in range(C):
        for j in range(C):
            if i != j and (i + j) % 3 == 0:
                src.append(j)
                dst.append(i)
            elif i != j and (i + j) % 3 == 1:
                d_src.append(j)
                d_dst.append(i)
    E = len(src)
    d_src = d_src[:E]
    d_dst = d_dst[:E]
    W_self_m = rng.uniform(0.6, 1.4, size=(M, C, B))
    W_edge_m = rng.normal(0.15, 0.08, size=(M, E, B))
    W_disj_m = rng.normal(0.0, 0.05, size=(M, len(d_src), B))
    G_m = rng.normal(0.0, 0.1, size=(M, C, C))
    return DistilledFunctionalEnsemble(
        neuron_names=names,
        tau_bins_s=(0.5, 1.5, 3.5, 7.5),
        dt_distill=0.5,
        tau_ca_canon=1.0,
        edge_dst=np.asarray(dst, dtype=np.int64),
        edge_src=np.asarray(src, dtype=np.int64),
        W_self_members=W_self_m,
        W_edge_members=W_edge_m,
        W_self_median=np.median(W_self_m, axis=0),
        W_edge_median=np.median(W_edge_m, axis=0),
        disjoint_dst=np.asarray(d_dst, dtype=np.int64),
        disjoint_src=np.asarray(d_src, dtype=np.int64),
        W_edge_disjoint_members=W_disj_m,
        G_coupling_members=G_m,
        G_coupling_disjoint_members=G_m * 0.5,
    )


def test_partial_channel_assimilation_zero_leak():
    twin, y_std, x, s, o, u0, H = _fit_synthetic_twin(seed=11)
    b0 = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    y_blk = y_std[u0 + 1 : u0 + 1 + H]
    C = twin.C

    # All-True mask matches obs_channel_mask=None bit-for-bit
    b_none, info_none = twin.assimilate_block(b0, y_blk, obs_channel_mask=None)
    b_true, info_true = twin.assimilate_block(b0, y_blk, obs_channel_mask=np.ones(C, dtype=bool))
    assert np.allclose(b_none.macro_mean, b_true.macro_mean, atol=1e-12)
    assert np.allclose(b_none.o_perp_mean, b_true.o_perp_mean, atol=1e-12)
    assert info_none["nis_macro"] == info_true["nis_macro"]

    # All-False mask matches pure prior prediction (y_obs_block=None)
    b_skip, info_skip = twin.assimilate_block(b0, None)
    b_false, info_false = twin.assimilate_block(b0, y_blk + 1e6, obs_channel_mask=np.zeros(C, dtype=bool))
    assert not info_false["assimilated"]
    assert np.allclose(b_skip.macro_mean, b_false.macro_mean, atol=1e-12)
    assert np.allclose(b_skip.e_mean, b_false.e_mean, atol=1e-12)

    # 50% mask has strict zero leak from +1e6 corruption on hidden channels
    mask_half = np.zeros(C, dtype=bool)
    mask_half[: C // 2] = True
    y_corrupt = y_blk.copy()
    y_corrupt[:, ~mask_half] += 1e6
    b_clean, info_clean = twin.assimilate_block(b0, y_blk, obs_channel_mask=mask_half)
    b_corr, info_corr = twin.assimilate_block(b0, y_corrupt, obs_channel_mask=mask_half)
    assert np.allclose(b_clean.macro_mean, b_corr.macro_mean, atol=1e-12)
    assert np.allclose(b_clean.macro_cov, b_corr.macro_cov, atol=1e-12)
    assert np.allclose(b_clean.o_perp_mean, b_corr.o_perp_mean, atol=1e-12)
    assert np.allclose(b_clean.e_mean, b_corr.e_mean, atol=1e-12)
    assert np.isclose(info_clean["nis_macro"], info_corr["nis_macro"], atol=1e-12)
    assert np.isclose(info_clean["nis_channel"], info_corr["nis_channel"], atol=1e-12)


def test_decoupled_filter_assimilator_preserves_open_loop():
    twin, y_std, x, s, o, u0, H = _fit_synthetic_twin(seed=17)
    q_snap = twin.Q_macro.copy()
    dz_snap = twin.d_zeta.copy()
    ep_snap = twin.eps_var_tot.copy()

    eng = DecoupledFilterAssimilator(twin, beta_macro=0.8, beta_ch=0.7)
    assert np.allclose(twin.Q_macro, q_snap)
    assert eng._base_d_zeta.mean() > dz_snap.mean()  # floor restoration when ab=0.40

    b = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    for k in range(4):
        y_anom = y_std[u0 + 1 + k * H : u0 + 1 + (k + 1) * H] + 4.5
        b, info = eng.assimilate_block(b, y_anom)
        assert np.allclose(twin.Q_macro, q_snap)
        assert np.allclose(twin.d_zeta, dz_snap)
        assert np.allclose(twin.eps_var_tot, ep_snap)

    assert info["q_macro_scale_next"] > 1.0
    assert info["q_ch_scale_next"] > 1.0


def test_linear_superposition_and_nonlinear_state_conditioned_counterfactual():
    twin, y_std, x, s, o, u0, H = _fit_synthetic_twin(seed=23, with_evoked=True)
    b0 = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    T_out = 4 * H
    u1 = np.zeros((T_out, twin.C), dtype=np.float64)
    u2 = np.zeros((T_out, twin.C), dtype=np.float64)
    u1[2:5, 0] = 2.0
    u2[10:13, 1] = 2.0

    paired = run_paired_counterfactual(twin, b0, u1, n_macro_steps=4, num_samples=8, seed=101)
    assert paired["delta_y"].shape == (8, T_out, twin.C)
    assert np.max(np.abs(paired["delta_y"][:, :2, :])) == 0.0

    sup = compute_double_pulse_superposition(twin, b0, u1, u2, n_macro_steps=4, num_samples=8, seed=101)
    assert sup["gamma_max_abs"] < 1e-10
    assert float(np.linalg.norm(sup["delta_12"])) > 1e-3

    # Nonlinear biophysical world produces IPI-decaying Gamma and improves with StateConditionedEvokedOperator
    ens = _tiny_distilled_ensemble(C=12, M=4, B=4, seed=7)
    world = NonlinearBiophysicalCounterfactualWorld(ens, sub_idx=np.arange(12), seed=7)
    rng = np.random.default_rng(7)
    xf, rbf = world.generate_spontaneous_macro(240, rng=rng)
    xc, rbc = world.generate_spontaneous_macro(160, rng=rng)
    xt, rbt = world.generate_spontaneous_macro(120, rng=rng)

    def _pulse_seq(T_len: int, starts: Sequence[int]) -> np.ndarray:
        u = np.zeros((T_len, 12), dtype=np.float64)
        for st_t in starts:
            u[st_t : st_t + 3, 0] = 2.5
        return u

    uf = _pulse_seq(240, (20, 25, 65, 110, 118, 175))
    uc = _pulse_seq(160, (20, 26, 80, 120))
    ut_1 = _pulse_seq(120, (20,))
    ut_2_short = _pulse_seq(120, (24,))
    ut_2_long = _pulse_seq(120, (56,))

    sf = world.simulate(uf, xf, rbf, member_idx=0, obs_noise_std=0.0)
    sc = world.simulate(uc, xc, rbc, member_idx=0, obs_noise_std=0.0)
    op = StateConditionedEvokedOperator().fit(
        sf["a_lin"], rbf, xf, sf["r_evoked"],
        sc["a_lin"], rbc, xc, sc["r_evoked"],
        dt=world.dt, decay_per_channel=world.decay,
    )

    # Zero stimulus invariance
    z_out = op.predict_delta(np.zeros((20, 12)), rbt[:20], xt[:20], dt=world.dt, decay_per_channel=world.decay)
    assert np.all(z_out == 0.0)

    # Short-IPI true world has larger |Gamma| than long-IPI true world
    y1 = world.simulate(ut_1, xt, rbt, member_idx=0, obs_noise_std=0.0)["r_evoked"]
    y2_s = world.simulate(ut_2_short, xt, rbt, member_idx=0, obs_noise_std=0.0)["r_evoked"]
    y12_s = world.simulate(ut_1 + ut_2_short, xt, rbt, member_idx=0, obs_noise_std=0.0)["r_evoked"]
    y2_l = world.simulate(ut_2_long, xt, rbt, member_idx=0, obs_noise_std=0.0)["r_evoked"]
    y12_l = world.simulate(ut_1 + ut_2_long, xt, rbt, member_idx=0, obs_noise_std=0.0)["r_evoked"]
    g_short = float(np.linalg.norm(y12_s - y1 - y2_s))
    g_long = float(np.linalg.norm(y12_l - y1 - y2_l))
    assert g_short > g_long

    # StateConditionedEvokedOperator beats linear SharedGraph on nonlinear short-IPI double pulse
    a_12_s = world.linear_pre_drive(ut_1 + ut_2_short, member_idx=0)
    pred_lin = StateConditionedEvokedOperator()
    r_lin_12s = pred_lin.predict_delta(a_12_s, rbt, xt, dt=world.dt, decay_per_channel=world.decay)
    r_cond_12s = op.predict_delta(a_12_s, rbt, xt, dt=world.dt, decay_per_channel=world.decay)
    assert float(np.mean((r_cond_12s - y12_s) ** 2)) < float(np.mean((r_lin_12s - y12_s) ** 2))


def test_d85_observability_synchronizability_controllability_contracts():
    twin, _, _, _, _, _, _ = _fit_synthetic_twin(seed=31, with_evoked=True)
    obs_full = compute_observability_diagnostics(twin, obs_channel_mask=None)
    mask_half = np.zeros(twin.C, dtype=bool)
    mask_half[::2] = True
    obs_half = compute_observability_diagnostics(twin, obs_channel_mask=mask_half)
    obs_zero = compute_observability_diagnostics(twin, obs_channel_mask=np.zeros(twin.C, dtype=bool))
    assert obs_full["observable"] and obs_half["observable"] and not obs_zero["observable"]
    assert obs_full["trace_Wo_x"] > obs_half["trace_Wo_x"] > 0.0

    sync = compute_synchronizability_diagnostics(twin)
    assert sync["is_contractive"]
    assert 0.0 < sync["spectral_radius_F_minus_KH"] < 1.0

    B_stim, _ = extract_evoked_coupling_matrix(twin.gen)
    ctrl = compute_controllability_diagnostics(twin, B_stim, top_k_list=(1, 3, 5))
    assert 0.0 <= ctrl["orth_leakage_fraction"] <= 1.0
    for k_str, row in ctrl["driver_curve"].items():
        assert row["greedy_logdet_Wc"] >= row["random_mean_logdet_Wc"] - 1e-9

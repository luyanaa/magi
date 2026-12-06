"""Unit tests for Phase D Batch D1 (D9-pre Hierarchical Twin contract & D8.6 filter consistency)."""
from __future__ import annotations

import numpy as np

from decoder import (
    CausalHuberDecomposer,
    CausalPCAChart,
    ConsistentMismatchAssimilator,
    HierarchicalBeliefState,
    HierarchicalMultiAnimalTwin,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    MultiAnimalChartAtlas,
    PopulationPriorBundle,
    SharedMacroDynamicsPrior,
)


def _random_orth(d: int, seed: int) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((d, d)))
    return Q


def _build_synthetic_population_and_target(seed: int = 19, shift_dyn: bool = False):
    rng = np.random.default_rng(seed)
    master = [f"N{i:03d}" for i in range(48)]
    V_canon, _ = np.linalg.qr(rng.standard_normal((48, 3)))
    H = 4
    A1_pop = np.array([[0.82, -0.15, 0.0], [0.18, 0.78, 0.04], [0.0, -0.04, 0.88]], dtype=np.float64)
    A2_pop = np.array([[-0.10, 0.0, 0.0], [0.0, -0.08, 0.0], [0.0, 0.0, -0.05]], dtype=np.float64)

    def _sim_lat(T_steps: int, A1: np.ndarray, A2: np.ndarray, sd: int) -> np.ndarray:
        r_l = np.random.default_rng(sd)
        z_m = np.zeros((T_steps, 3), dtype=np.float64)
        for t in range(2, T_steps):
            z_m[t] = z_m[t - 1] @ A1.T + z_m[t - 2] @ A2.T + r_l.standard_normal(3) * 0.25
        return np.repeat(z_m, H, axis=0)

    train_atlas, train_dyn = [], []
    for k in range(6):
        idx = sorted(rng.choice(48, size=32, replace=False).tolist())
        lbls = [master[i] for i in idx]
        Qk = _random_orth(3, seed=100 + k)
        Vk, _ = np.linalg.qr(V_canon[idx] @ Qk)
        xk = _sim_lat(80, A1_pop, A2_pop, seed + 50 + k) @ Qk
        hk = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(xk, cycle_frames=H)
        sk, ok = hk.transform(xk)
        train_atlas.append({"V": Vk, "labels": lbls})
        train_dyn.append({"V": Vk, "labels": lbls, "x": xk, "s": sk, "o": ok, "animal_id": f"A{k}"})

    atlas = MultiAnimalChartAtlas(dim=3, n_gpa_iters=6).fit(train_atlas)
    aligned_dyn = []
    for td in train_dyn:
        al = atlas.align_animal(td["V"], td["labels"], mode="label_procrustes")
        R = al["R"]
        aligned_dyn.append({
            "animal_id": td["animal_id"],
            "z_x_fit": atlas.rotate_macro_sequence(td["x"], R),
            "z_s_fit": atlas.rotate_macro_sequence(td["s"], R),
            "z_o_fit": atlas.rotate_macro_sequence(td["o"], R),
        })
    dyn_prior = SharedMacroDynamicsPrior().fit_from_aligned_trajectories(aligned_dyn, step_frames=H)
    bundle = PopulationPriorBundle(
        atlas=atlas,
        dynamics_prior=dyn_prior,
        lambda_grid=(0.0, 25.0, float("inf")),
    )

    # Target animal
    idx_t = sorted(rng.choice(48, size=32, replace=False).tolist())
    lbl_t = [master[i] for i in idx_t]
    Qt = _random_orth(3, seed=909)
    Vt, _ = np.linalg.qr(V_canon[idx_t] @ Qt)
    A1_t = np.array([[0.35, 0.30, 0.0], [-0.30, 0.35, 0.0], [0.0, 0.0, 0.45]]) if shift_dyn else A1_pop
    z_raw = _sim_lat(70, A1_t, A2_pop, seed + 999)
    # Build observed y from canonical V_canon[idx_t] directly
    y_t = z_raw @ V_canon[idx_t].T + rng.standard_normal((70 * H, 32)) * 0.08
    fs, fe, cs, ce = 0, 14 * H, 14 * H, 28 * H
    chart = CausalPCAChart(dim=3).fit(y_t[fs:fe])
    y_std = chart.standardize(y_t)
    x_t = chart.project_std(y_std)
    ht = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_t[fs:fe], cycle_frames=H)
    s_t, o_t = ht.transform(x_t)

    twin = HierarchicalMultiAnimalTwin(
        bundle, chart, lbl_t,
        y_std[fs:fe], x_t[fs:fe], s_t[fs:fe], o_t[fs:fe],
        y_std[cs:ce], x_t[cs:ce], s_t[cs:ce], o_t[cs:ce],
        dt=0.5, step_frames=H, seed=seed,
    )
    return twin, bundle, chart, lbl_t, y_std, x_t, s_t, o_t, ce, H


def test_d9_pre_hierarchical_belief_state_contracts():
    htwin, bundle, chart, lbls, y_std, x, s, o, u0, H = _build_synthetic_population_and_target(seed=19)
    hb0 = htwin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])

    # 1. Serialization roundtrip
    rt = HierarchicalBeliefState.from_dict(hb0.to_dict())
    assert rt.lambda_grid == hb0.lambda_grid
    assert np.allclose(rt.lambda_weights, hb0.lambda_weights)
    assert np.allclose(rt.R_align, hb0.R_align)
    assert np.allclose(rt.expected_macro_mean(), hb0.expected_macro_mean())

    # 2. Zero-observation invariance of lambda_weights
    hb_unobs, info_unobs = htwin.assimilate_block(hb0, y_obs_block=None)
    assert not info_unobs["assimilated"]
    assert np.array_equal(hb_unobs.lambda_weights, hb0.lambda_weights)

    # 3. Law of total variance decomposition in predict_block
    _, mom = htwin.predict_block(hb0)
    assert np.allclose(mom["y_var_diag"], mom["y_var_aleatoric"] + mom["y_var_epistemic_lambda"], atol=1e-12)

    # 4. Segmented semigroup bit-exactness across two simulate segments
    sim_full = htwin.simulate(hb0, n_macro_steps=4, num_samples=12, rng=np.random.default_rng(55))
    rng_seg = np.random.default_rng(55)
    sim_1 = htwin.simulate(hb0, n_macro_steps=2, num_samples=12, rng=rng_seg)
    sim_2 = htwin.simulate(
        hb0, n_macro_steps=2, num_samples=12, rng=rng_seg,
        init_states=sim_1["end_state"],
        lambda_indices=sim_1["lambda_indices"],
        epistemic_ens_indices=sim_1["epistemic_ens_indices"],
    )
    y_seg = np.concatenate([sim_1["y"], sim_2["y"]], axis=1)
    assert np.max(np.abs(sim_full["y"] - y_seg)) == 0.0

    # 5. Online Bayesian update shifts lambda_weights upon observations
    hb_cur = hb0.copy()
    for k in range(6):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        hb_cur, inf_k = htwin.assimilate_block(hb_cur, y_obs_block=y_std[sl])
    assert hb_cur.n_assimilated_blocks == 6
    assert not np.allclose(hb_cur.lambda_weights, hb0.lambda_weights)

    # 6. O(3) gauge equivariance under orthogonal rotation Q of target PCA chart
    Q = _random_orth(3, seed=777)
    chart_rot = CausalPCAChart(dim=3)
    chart_rot.mean_ = chart.mean_.copy()
    chart_rot.std_ = chart.std_.copy()
    chart_rot.components_ = chart.components_ @ Q
    chart_rot.eigenvalues_ = chart.eigenvalues_.copy()
    htwin_rot = HierarchicalMultiAnimalTwin(
        bundle, chart_rot, lbls,
        y_std[: 14 * H], x[: 14 * H] @ Q, s[: 14 * H] @ Q, o[: 14 * H] @ Q,
        y_std[14 * H : 28 * H], x[14 * H : 28 * H] @ Q, s[14 * H : 28 * H] @ Q, o[14 * H : 28 * H] @ Q,
        dt=0.5, step_frames=H, seed=19, noise_temp_override=1.0,
    )
    hb_r = htwin_rot.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1] @ Q, s[: u0 + 1] @ Q, o[: u0 + 1] @ Q)
    assert np.allclose(x[:20] @ htwin.R_align, (x[:20] @ Q) @ hb_r.R_align, atol=1e-10)
    assert np.allclose(Q.T @ htwin.member_twins[-1].gen.macro.raw_params_[0] @ Q, htwin_rot.member_twins[-1].gen.macro.raw_params_[0], atol=1e-10)


def test_d8_6_consistent_mismatch_assimilator_contracts():
    htwin, _, _, _, y_std, x, s, o, u0, H = _build_synthetic_population_and_target(seed=29)
    twin_gen = htwin.member_twins[0]
    q_snap = twin_gen.Q_macro.copy()
    dz_snap = twin_gen.d_zeta.copy()
    ep_snap = twin_gen.eps_var_tot.copy()
    nu_snap = twin_gen.nu_var.copy()

    eng = ConsistentMismatchAssimilator(twin_gen)
    # 1. Zero mismatch -> exact parameter degeneracy (Delta Q == 0)
    assert eng.alpha_macro == 0.0 and eng.alpha_ch == 0.0
    b0 = twin_gen.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    y_blk = y_std[u0 + 1 : u0 + 1 + H]
    b_raw, _ = twin_gen.assimilate_block(b0, y_blk)
    b_con, inf_0 = eng.assimilate_block(b0, y_blk)
    assert inf_0["alpha_macro_used"] == 0.0 and inf_0["alpha_ch_used"] == 0.0
    assert inf_0["mismatch_trace_ratio_macro"] == 0.0 and inf_0["mismatch_trace_ratio_ch"] == 0.0
    assert np.allclose(b_raw.macro_mean, b_con.macro_mean, atol=1e-12)
    assert np.allclose(b_raw.macro_cov, b_con.macro_cov, atol=1e-12)

    # 2. Misspecified high-amplitude stream activates strictly additive PSD mismatch & preserves twin_gen
    eng.reset()
    bc = b0.copy()
    for k in range(5):
        y_anom = y_std[u0 + 1 + k * H : u0 + 1 + (k + 1) * H] + 4.0 * ((-1.0) ** k) * twin_gen.V[:, 0][None, :] + 3.0
        bc, inf_a = eng.assimilate_block(bc, y_anom)
        assert np.allclose(twin_gen.Q_macro, q_snap)
        assert np.allclose(twin_gen.d_zeta, dz_snap)
        assert np.allclose(twin_gen.eps_var_tot, ep_snap)
        assert np.allclose(twin_gen.nu_var, nu_snap)
    assert inf_a["alpha_macro"] > 0.0 and inf_a["alpha_ch"] > 0.0
    assert inf_a["delta_Q_macro_psd"] and inf_a["delta_Q_ch_psd"]
    assert inf_a["mismatch_trace_ratio_macro"] > 0.0 and inf_a["mismatch_trace_ratio_ch"] > 0.0

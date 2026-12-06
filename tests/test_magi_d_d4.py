"""Unit & contract tests for MAGI-D D4 Bayesian functional distillation."""
from __future__ import annotations

from pathlib import Path
import inspect
import numpy as np

from decoder import (
    BayesianFunctionalGraphDecoder,
    CrossProtocolCouplingAdapter,
    DistilledFunctionalEnsemble,
    FunctionalGraphDecoder,
    causal_lag_basis,
    distill_member_from_impulse_responses,
    epistemic_dynamical_observation_anova,
    estimate_positive_self_scale,
    map_recording_distilled_prior,
)
from decoder.functional_graph import _reporter_filter_basis


def _synthetic_toy_ensemble(seed: int = 7) -> tuple[DistilledFunctionalEnsemble, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    N, T_win, B = 6, 24, 4
    dt = 0.5
    names = tuple(f"N{i}" for i in range(N))
    A_union = np.zeros((N, N), dtype=bool)
    A_union[1, 0] = True
    A_union[2, 0] = True
    A_union[3, 1] = True
    A_union[4, 2] = True
    A_union[5, 3] = True
    A_disjoint = np.zeros((N, N), dtype=bool)
    A_disjoint[4, 0] = True
    A_disjoint[5, 0] = True
    A_disjoint[2, 1] = True
    A_disjoint[0, 3] = True
    A_disjoint[1, 4] = True

    u_pulse = np.zeros(T_win, dtype=np.float64)
    u_pulse[2:6] = 2.0
    psi_1 = causal_lag_basis(u_pulse[:, None], dt=dt)
    R = _reporter_filter_basis(psi_1, np.exp(-dt / 1.0))[:, 0, :]  # (T_win, B)

    M = 4
    W_self_m = []
    W_edge_m = []
    W_disj_m = []
    G_m = []
    Gd_m = []
    true_w_edge_base = np.asarray(
        [
            [1.2, 0.3, 0.0, 0.0],
            [-0.9, -0.2, 0.0, 0.0],
            [0.8, 0.1, 0.0, 0.0],
            [-0.6, -0.1, 0.0, 0.0],
            [1.0, 0.2, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    e_dst, e_src = np.nonzero(A_union)
    d_dst, d_src = np.nonzero(A_disjoint)

    for m in range(M):
        dy = np.zeros((N, T_win, N), dtype=np.float64)
        w_s_true = rng.uniform(0.7, 1.3, size=(N, B))
        w_s_true[:, 2:] *= 0.1
        for j in range(N):
            dy[j, :, j] = R @ w_s_true[j]
        noise = rng.normal(0.0, 0.15, size=true_w_edge_base.shape)
        for idx, (di, si) in enumerate(zip(e_dst.tolist(), e_src.tolist())):
            dy[si, :, di] = R @ (true_w_edge_base[idx] + noise[idx])
        ws, we, wed, g, gd = distill_member_from_impulse_responses(dy, u_pulse, dt, A_union, A_disjoint, lam_distill=1e-6)
        W_self_m.append(ws)
        W_edge_m.append(we)
        W_disj_m.append(wed)
        G_m.append(g)
        Gd_m.append(gd)

    ens = DistilledFunctionalEnsemble(
        neuron_names=names,
        tau_bins_s=(0.5, 1.5, 3.5, 7.5),
        dt_distill=dt,
        tau_ca_canon=1.0,
        edge_dst=e_dst,
        edge_src=e_src,
        W_self_members=np.stack(W_self_m, axis=0),
        W_edge_members=np.stack(W_edge_m, axis=0),
        W_self_median=np.median(np.stack(W_self_m, axis=0), axis=0),
        W_edge_median=np.median(np.stack(W_edge_m, axis=0), axis=0),
        disjoint_dst=d_dst,
        disjoint_src=d_src,
        W_edge_disjoint_members=np.stack(W_disj_m, axis=0),
        G_coupling_members=np.stack(G_m, axis=0),
        G_coupling_disjoint_members=np.stack(Gd_m, axis=0),
        metadata={"source": "unit_test"},
    )
    return ens, A_union, true_w_edge_base


def test_distill_member_exact_recovery_and_functional_only(tmp_path: Path) -> None:
    ens, _, true_w_edge = _synthetic_toy_ensemble(seed=11)
    corr = float(np.corrcoef(np.mean(ens.W_edge_members, axis=0).reshape(-1), true_w_edge.reshape(-1))[0, 1])
    assert corr > 0.98

    p = tmp_path / "toy_ens.npz"
    ens.save_npz(p)
    reloaded = DistilledFunctionalEnsemble.load_npz(p)
    assert reloaded.neuron_names == ens.neuron_names
    assert np.allclose(reloaded.W_edge_members, ens.W_edge_members)
    assert np.allclose(reloaded.G_coupling_members, ens.G_coupling_members)

    import decoder.bayesian_distillation as bd

    src_text = inspect.getsource(bd)
    for forbidden in ("J_rest_mean", "J_high_mean", "E_rev_mean", "g_max_mean", "predicted_kernel_auc_mean"):
        assert forbidden not in src_text


def test_lambda_svi_zero_matches_d3_c1_exact() -> None:
    ens, A_union, _ = _synthetic_toy_ensemble(seed=13)
    rng = np.random.default_rng(13)
    C, dt = 6, 0.5
    T_fit, T_cal, T_test = 180, 90, 90
    u_all = np.zeros((T_fit + T_cal + T_test, C), dtype=np.float64)
    for t0 in range(10, T_fit + T_cal + T_test - 6, 20):
        tgt = (t0 // 20) % C
        u_all[t0 : t0 + 4, tgt] = 2.0
    decay = np.full(C, np.exp(-dt / 1.0), dtype=np.float64)
    psi_all = causal_lag_basis(u_all, dt=dt)
    res_all = rng.normal(0.0, 0.05, size=u_all.shape)
    for i in range(C):
        r_i = _reporter_filter_basis(psi_all, float(decay[i]))
        res_all[:, i] += r_i[:, i, :2] @ np.array([1.1, 0.2])
        nbrs = np.flatnonzero(A_union[i])
        for s in nbrs:
            res_all[:, i] += 0.6 * r_i[:, s, 0]

    prior = map_recording_distilled_prior(ens.neuron_names, np.ones(C, dtype=bool), ens, control_mode="Intact")
    d3 = FunctionalGraphDecoder(mode="signed_graph").fit(
        u_all[:T_fit],
        res_all[:T_fit],
        u_all[T_fit : T_fit + T_cal],
        res_all[T_fit : T_fit + T_cal],
        dt=dt,
        decay_per_channel=decay,
        A_mask=prior.A_mask,
    )
    d4 = BayesianFunctionalGraphDecoder(lam_svi_grid=(0.0,)).fit(
        u_all[:T_fit],
        res_all[:T_fit],
        u_all[T_fit : T_fit + T_cal],
        res_all[T_fit : T_fit + T_cal],
        dt=dt,
        prior=prior,
        decay_per_channel=decay,
    )
    assert d4.lam_svi_ == 0.0
    delta_d3 = d3.predict_delta(u_all[-T_test:], dt=dt, decay_per_channel=decay)
    delta_d4 = d4.predict_delta_mean(u_all[-T_test:], dt=dt, decay_per_channel=decay)
    assert np.allclose(delta_d3, delta_d4, atol=1e-10, rtol=1e-10)


def test_lambda_svi_inf_matches_zeroshot_teacher_ensemble() -> None:
    ens, _, _ = _synthetic_toy_ensemble(seed=17)
    C, dt = 6, 0.5
    prior = map_recording_distilled_prior(ens.neuron_names, np.ones(C, dtype=bool), ens, control_mode="Intact")
    u_zero = np.zeros((20, C), dtype=np.float64)
    res_zero = np.zeros((20, C), dtype=np.float64)
    d4_inf = BayesianFunctionalGraphDecoder(
        self_prior_mode="svi_ensemble",
        lam_svi_grid=(float("inf"),),
    ).fit(u_zero, res_zero, u_zero, res_zero, dt=dt, prior=prior, g_scale_override=1.0)

    u_test = np.zeros((30, C), dtype=np.float64)
    u_test[4:8, 0] = 2.0
    ens_pred = d4_inf.predict_delta_ensemble(u_test, dt=dt)
    assert ens_pred.shape == (ens.n_members, 30, C)
    assert float(np.var(ens_pred[:, 6:14, 1])) > 1e-4

    # Identical members yield zero epistemic variance
    ens_coll = DistilledFunctionalEnsemble(
        neuron_names=ens.neuron_names,
        tau_bins_s=ens.tau_bins_s,
        dt_distill=dt,
        tau_ca_canon=1.0,
        edge_dst=ens.edge_dst,
        edge_src=ens.edge_src,
        W_self_members=np.repeat(ens.W_self_median[None, :, :], 3, axis=0),
        W_edge_members=np.repeat(ens.W_edge_median[None, :, :], 3, axis=0),
        W_self_median=ens.W_self_median,
        W_edge_median=ens.W_edge_median,
        disjoint_dst=ens.disjoint_dst,
        disjoint_src=ens.disjoint_src,
        W_edge_disjoint_members=ens.W_edge_disjoint_members[:3],
        G_coupling_members=ens.G_coupling_members[:3],
        G_coupling_disjoint_members=ens.G_coupling_disjoint_members[:3],
    )
    prior_coll = map_recording_distilled_prior(ens_coll.neuron_names, np.ones(C, dtype=bool), ens_coll)
    d4_coll = BayesianFunctionalGraphDecoder(self_prior_mode="svi_ensemble", lam_svi_grid=(float("inf"),)).fit(
        u_zero, res_zero, u_zero, res_zero, dt=dt, prior=prior_coll, g_scale_override=1.0
    )
    coll_pred = d4_coll.predict_delta_ensemble(u_test, dt=dt)
    assert np.allclose(np.var(coll_pred, axis=0), 0.0)


def test_per_step_resample_degrades_temporal_autocorrelation() -> None:
    ens, _, _ = _synthetic_toy_ensemble(seed=23)
    # Increase spread across members so resampling creates high-frequency jitter
    ens.W_edge_members = ens.W_edge_members * np.asarray([0.2, 0.7, 1.4, 2.2])[:, None, None]
    ens.W_self_members = ens.W_self_members * np.asarray([0.2, 0.7, 1.4, 2.2])[:, None, None]
    C, dt = 6, 0.5
    prior = map_recording_distilled_prior(ens.neuron_names, np.ones(C, dtype=bool), ens, control_mode="Intact")
    u_zero = np.zeros((10, C), dtype=np.float64)
    d4 = BayesianFunctionalGraphDecoder(self_prior_mode="svi_ensemble", lam_svi_grid=(float("inf"),)).fit(
        u_zero, u_zero, u_zero, u_zero, dt=dt, prior=prior, g_scale_override=1.0
    )
    u_test = np.zeros((120, C), dtype=np.float64)
    for t0 in (5, 35, 65, 95):
        u_test[t0 : t0 + 8, 0] = 2.0

    frozen = d4.predict_delta_ensemble(u_test, dt=dt, per_step_resample_rng=None)
    resamp = d4.predict_delta_ensemble(u_test, dt=dt, per_step_resample_rng=np.random.default_rng(99))

    def _lag1(sig: np.ndarray) -> float:
        xc = sig - np.mean(sig, axis=1, keepdims=True)
        return float(np.mean(np.sum(xc[:, 1:] * xc[:, :-1], axis=1) / np.maximum(np.sum(xc * xc, axis=1), 1e-12)))

    assert _lag1(frozen[:, :, 1]) > _lag1(resamp[:, :, 1])

    # Nested ANOVA identity check
    nested = np.stack([frozen + 0.01 * k for k in range(3)], axis=1)
    anova = epistemic_dynamical_observation_anova(nested)
    assert anova["anova_residual_abs"] < 1e-12


def test_controls_signflip_shuffled_disjoint_and_positive_scale() -> None:
    ens, _, _ = _synthetic_toy_ensemble(seed=31)
    labels = ["N0", "N1", "N1", "", "UNKNOWN", "N3", "N2"]
    kept = np.ones(len(labels), dtype=bool)
    p_int = map_recording_distilled_prior(labels, kept, ens, control_mode="Intact")
    p_flip = map_recording_distilled_prior(labels, kept, ens, control_mode="SignFlip")
    p_shuf = map_recording_distilled_prior(labels, kept, ens, control_mode="Shuffled", seed=5)
    p_disj = map_recording_distilled_prior(labels, kept, ens, control_mode="Disjoint", seed=5)

    # Duplicate 'N1', blank '', and 'UNKNOWN' must receive zero edges
    for p in (p_int, p_flip, p_shuf, p_disj):
        for bad in (1, 2, 3, 4):
            assert not p.uniq_mask[bad]
            assert not np.any(p.A_mask[bad, :])
            assert not np.any(p.A_mask[:, bad])

    assert p_int.n_prior_edges > 0
    assert p_flip.n_prior_edges == p_int.n_prior_edges
    # SignFlip negates 1-hop weights while keeping 0-hop W_self positive
    assert np.allclose(p_flip.W_self_members, p_int.W_self_members)
    assert np.allclose(p_flip.G_coupling_members, -p_int.G_coupling_members)
    for ch in range(len(labels)):
        assert np.allclose(p_flip.W_edge_members_by_ch[ch], -p_int.W_edge_members_by_ch[ch])

    g = estimate_positive_self_scale(
        W_self_real=-2.5 * np.ones((7, 4)),
        W_self_prior_mean=np.ones((7, 4)),
        active_mask=p_int.uniq_mask,
    )
    assert g > 0.0


def test_cross_protocol_coupling_adapter_causality_and_no_harm() -> None:
    ens, _, _ = _synthetic_toy_ensemble(seed=41)
    C = 6
    prior = map_recording_distilled_prior(ens.neuron_names, np.ones(C, dtype=bool), ens, control_mode="Intact")
    rng = np.random.default_rng(41)
    res_fit = rng.normal(0.0, 1.0, size=(100, C))
    res_cal = rng.normal(0.0, 1.0, size=(80, C))
    res_test = rng.normal(0.0, 1.0, size=(60, C))

    forced = CrossProtocolCouplingAdapter(mode="forced").fit(res_fit, res_cal, prior)
    assert forced.alpha_ >= 0.02
    d_orig = forced.predict_one_step_delta(res_test)
    res_pert = res_test.copy()
    res_pert[25:] += 50.0
    d_pert = forced.predict_one_step_delta(res_pert)
    # Perturbing t>=25 must not alter delta at t<=25 (since t=25 uses res[24])
    assert np.allclose(d_orig[:26], d_pert[:26])

    gated = CrossProtocolCouplingAdapter(mode="gated").fit(res_fit, res_cal, prior)
    assert gated.alpha_ == 0.0
    assert np.allclose(gated.predict_one_step_delta(res_test), 0.0)

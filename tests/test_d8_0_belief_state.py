"""D8.0 contract tests: Unified Belief State b_t(X, theta) for Predict, Simulate, and Assimilate."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder import (  # noqa: E402
    BeliefState,
    CausalHuberDecomposer,
    CausalPCAChart,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    RecordingDistilledPrior,
)


def _build_synthetic_twin(seed: int = 123, with_bayes_opto: bool = False):
    rng = np.random.default_rng(seed)
    T, C, d, H = 260, 8, 3, 5
    dt = 0.5
    t_grid = np.arange(T, dtype=np.float64) * dt
    latent = np.column_stack([
        np.sin(0.25 * t_grid),
        np.cos(0.18 * t_grid + 0.4),
        0.5 * np.sin(0.09 * t_grid - 0.3),
    ])
    W_true = rng.normal(0.0, 0.7, size=(d, C))
    drift = 0.08 * np.sin(0.03 * t_grid)[:, None] * rng.normal(0.0, 1.0, size=(1, C))
    y = latent @ W_true + drift + rng.normal(0.0, 0.25, size=(T, C))

    fit_end, cal_end = 130, 200
    chart = CausalPCAChart(dim=d).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)

    gen = IntegratedMAGIDGenerator(
        macro_cov_scale_grid=(1.0,),
        anchor_budget_grid=(1.0,),
        res_budget_grid=(1.0,),
    ).fit(
        chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=dt, step_frames=H, seed=seed,
    )

    if with_bayes_opto:
        A_gap = np.eye(C, k=1, dtype=bool) | np.eye(C, k=-1, dtype=bool)
        A_chem = np.eye(C, k=2, dtype=bool)
        A_intact = A_gap | A_chem
        # Build 4 distinct ensemble priors over edges so member choice strongly separates output
        W_self_m = np.zeros((C, gen.B, 4), dtype=np.float64)
        W_self_m[0, 0, :] = np.array([0.5, 1.0, 2.0, 4.0])
        W_edge_by_ch = []
        edge_scales = np.array([0.05, 0.35, 1.1, 4.0], dtype=np.float64)
        for i in range(C):
            nbrs = np.flatnonzero(A_intact[i])
            if nbrs.size == 0:
                W_edge_by_ch.append(np.zeros((0, 4), dtype=np.float64))
            else:
                sign = 1.0 if (i % 2 == 1) else -1.0
                mat = np.ones((nbrs.size * gen.B, 4), dtype=np.float64) * (sign * edge_scales)[None, :]
                W_edge_by_ch.append(mat)
        prior = RecordingDistilledPrior(
            control_mode="Intact",
            C=C,
            uniq_mask=np.ones(C, dtype=bool),
            A_mask=A_intact,
            W_self_members=W_self_m,
            W_self_median=np.median(W_self_m, axis=2),
            W_edge_members_by_ch=W_edge_by_ch,
            W_edge_median_by_ch=[np.median(m, axis=1) if m.size else np.zeros(0, dtype=np.float64) for m in W_edge_by_ch],
            G_coupling_members=np.zeros((4, C, C), dtype=np.float64),
            G_coupling_mean=np.zeros((C, C), dtype=np.float64),
            n_prior_edges=int(np.sum(A_intact)),
        )
        u_fit = np.zeros((fit_end, C), dtype=np.float64)
        u_cal = np.zeros((cal_end - fit_end, C), dtype=np.float64)
        # Fit pulses ch 0 only; Cal pulses unseen target ch 4 so SVI prior variance is retained
        u_fit[20:25, 0] = 2.0
        u_cal[10:15, 4] = 2.0
        from decoder import causal_lag_basis
        from decoder.functional_graph import _reporter_filter_basis
        decay_vec = gen.decoder.stateful.decay_per_channel_
        psi_f = causal_lag_basis(u_fit, dt=dt, tau_bins_s=gen.tau_bins_s)
        psi_c = causal_lag_basis(u_cal, dt=dt, tau_bins_s=gen.tau_bins_s)
        res_fit = np.zeros_like(u_fit)
        res_cal = np.zeros_like(u_cal)
        for i in range(C):
            nbrs = np.flatnonzero(A_intact[i])
            if nbrs.size > 0:
                rf = _reporter_filter_basis(psi_f, float(decay_vec[i]))[:, nbrs, :].reshape(fit_end, -1)
                rc = _reporter_filter_basis(psi_c, float(decay_vec[i]))[:, nbrs, :].reshape(cal_end - fit_end, -1)
                w_mean = np.mean(W_edge_by_ch[i], axis=1)
                res_fit[:, i] = rf @ w_mean
                res_cal[:, i] = rc @ w_mean
        gen.fit_evoked_operator(
            u_fit, res_fit,
            u_cal, res_cal,
            A_gap=A_gap, A_chem=A_chem, A_intact=A_intact,
            distilled_prior=prior, use_svi_epistemic=True, g_scale_override=1.0,
        )

    twin = MAGIDDigitalTwin(gen)
    u0 = cal_end
    belief = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    return twin, belief, y_std, u0, C, H


def test_d8_0_gate1_assimilate_none_matches_predict_bit_for_bit():
    twin, belief, _, _, _, _ = _build_synthetic_twin(seed=101, with_bayes_opto=True)
    b_pred, mom_pred = twin.predict_block(belief)
    b_assim, info = twin.assimilate_block(belief, y_obs_block=None)
    assert info["assimilated"] is False
    assert info["log_lik"] == 0.0
    assert np.array_equal(b_pred.macro_mean, b_assim.macro_mean)
    assert np.array_equal(b_pred.macro_cov, b_assim.macro_cov)
    assert np.array_equal(b_pred.o_perp_mean, b_assim.o_perp_mean)
    assert np.array_equal(b_pred.e_mean, b_assim.e_mean)
    assert np.array_equal(b_pred.channel_cov, b_assim.channel_cov)
    assert np.array_equal(b_pred.r_mean, b_assim.r_mean)
    assert np.array_equal(b_pred.psi, b_assim.psi)
    assert np.array_equal(b_pred.theta_weights, b_assim.theta_weights)
    assert np.isfinite(mom_pred["y_mean"]).all()


def test_d8_0_gate2_simulate_converges_to_predict_distribution():
    twin, belief, _, _, _, H = _build_synthetic_twin(seed=102, with_bayes_opto=False)
    n_steps = 4
    n_draws = 2400
    _, pred = twin.predict(belief, n_macro_steps=n_steps)
    sim = twin.simulate(
        belief, n_macro_steps=n_steps, num_samples=n_draws,
        rng=np.random.default_rng(77), stochastic=True, substep_bridge=False,
    )
    y_emp_mean = np.mean(sim["y"], axis=0)
    y_emp_var = np.var(sim["y"], axis=0, ddof=1)
    y_pred_mean = pred["y_mean"]
    y_pred_var = pred["y_var_diag"]

    mean_rel_err = float(np.linalg.norm(y_emp_mean - y_pred_mean) / max(np.linalg.norm(y_pred_mean), 1e-8))
    var_rel_err = float(np.median(np.abs(y_emp_var[-1] - y_pred_var[-1]) / np.maximum(y_pred_var[-1], 1e-6)))
    assert mean_rel_err < 0.05
    assert var_rel_err < 0.12

    # Check exact end macro 5d state mean & 3d endpoint covariance convergence
    end_x_samples = sim["end_state"].x  # (n_draws, d)
    emp_x_mean = np.mean(end_x_samples, axis=0)
    emp_x_cov = np.cov(end_x_samples, rowvar=False, ddof=1)
    pred_x_mean = pred["x_macro_mean"][-1]
    pred_x_cov = pred["x_macro_cov"][-1]
    assert np.linalg.norm(emp_x_mean - pred_x_mean) < 0.12
    cov_rel = float(np.linalg.norm(emp_x_cov - pred_x_cov) / max(np.linalg.norm(pred_x_cov), 1e-8))
    assert cov_rel < 0.12


def test_d8_0_gate3_segmented_vs_oneshot_exact_equivalence():
    twin, belief, _, _, C, H = _build_synthetic_twin(seed=103, with_bayes_opto=True)
    u_full = np.zeros((5 * H, C), dtype=np.float64)
    u_full[2:7, 0] = 2.5
    u_full[11:14, 1] = 1.5

    # Predict equivalence
    b_one, pred_one = twin.predict(belief, n_macro_steps=5, u_seq=u_full)
    b_2, p1 = twin.predict(belief, n_macro_steps=2, u_seq=u_full[: 2 * H])
    b_5, p2 = twin.predict(b_2, n_macro_steps=3, u_seq=u_full[2 * H :])
    assert np.max(np.abs(pred_one["y_mean"] - np.concatenate([p1["y_mean"], p2["y_mean"]], axis=0))) < 1e-12
    assert np.max(np.abs(b_one.macro_cov - b_5.macro_cov)) < 1e-12
    assert np.max(np.abs(b_one.psi - b_5.psi)) < 1e-12

    # Simulate bit-for-bit equivalence with continuous RNG stream
    for u_arg in (None, u_full):
        rng_one = np.random.default_rng(999)
        sim_one = twin.simulate(belief, n_macro_steps=5, num_samples=12, rng=rng_one, u_seq=u_arg)

        rng_seg = np.random.default_rng(999)
        sim_a = twin.simulate(
            belief, n_macro_steps=2, num_samples=12, rng=rng_seg,
            u_seq=(None if u_arg is None else u_arg[: 2 * H]),
        )
        sim_b = twin.simulate(
            belief, n_macro_steps=3, num_samples=12, rng=rng_seg,
            u_seq=(None if u_arg is None else u_arg[2 * H :]),
            init_states=sim_a["end_state"],
            epistemic_ens_indices=sim_a["epistemic_ens_indices"],
        )
        y_concat = np.concatenate([sim_a["y"], sim_b["y"]], axis=1)
        assert float(np.max(np.abs(sim_one["y"] - y_concat))) == 0.0
        assert float(np.max(np.abs(sim_one["end_state"].r - sim_b["end_state"].r))) == 0.0
        assert np.array_equal(sim_one["epistemic_ens_indices"], sim_b["epistemic_ens_indices"])


def test_d8_0_gate4_zero_u_invariance():
    twin, belief, _, _, C, H = _build_synthetic_twin(seed=104, with_bayes_opto=True)
    u_zero = np.zeros((4 * H, C), dtype=np.float64)

    b_none, p_none = twin.predict(belief, n_macro_steps=4, u_seq=None)
    b_zero, p_zero = twin.predict(belief, n_macro_steps=4, u_seq=u_zero)
    assert float(np.max(np.abs(p_none["y_mean"] - p_zero["y_mean"]))) == 0.0
    assert float(np.max(np.abs(b_none.macro_mean - b_zero.macro_mean))) == 0.0

    sim_none = twin.simulate(belief, n_macro_steps=4, num_samples=16, rng=np.random.default_rng(42), u_seq=None)
    sim_zero = twin.simulate(belief, n_macro_steps=4, num_samples=16, rng=np.random.default_rng(42), u_seq=u_zero)
    assert float(np.max(np.abs(sim_none["y"] - sim_zero["y"]))) == 0.0


def test_d8_0_gate5_json_serialization_round_trip():
    twin, belief, y_std, u0, _, H = _build_synthetic_twin(seed=105, with_bayes_opto=True)
    b_assimilated, _ = twin.assimilate_block(belief, y_obs_block=y_std[u0 + 1 : u0 + 1 + H])
    raw_json = json.dumps(b_assimilated.to_dict())
    restored = BeliefState.from_dict(json.loads(raw_json))
    restored.validate(twin.V)

    _, p_orig = twin.predict(b_assimilated, n_macro_steps=3)
    _, p_rest = twin.predict(restored, n_macro_steps=3)
    assert float(np.max(np.abs(p_orig["y_mean"] - p_rest["y_mean"]))) == 0.0

    s_orig = twin.simulate(b_assimilated, n_macro_steps=3, num_samples=8, rng=np.random.default_rng(11))
    s_rest = twin.simulate(restored, n_macro_steps=3, num_samples=8, rng=np.random.default_rng(11))
    assert float(np.max(np.abs(s_orig["y"] - s_rest["y"]))) == 0.0


def test_d8_0_gate6_trajectory_frozen_parameter_posterior_and_assimilation():
    twin, belief, _, _, C, H = _build_synthetic_twin(seed=106, with_bayes_opto=True)
    assert belief.theta_weights.shape == (4,)

    # Force degenerate posterior strictly onto member 3 and verify exact trajectory freeze
    b_deg = belief.copy()
    b_deg.theta_weights = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    u_stim = np.zeros((3 * H, C), dtype=np.float64)
    u_stim[0:5, 4] = 4.0
    sim_deg = twin.simulate(b_deg, n_macro_steps=3, num_samples=8, rng=np.random.default_rng(5), stochastic=False, u_seq=u_stim)
    assert np.all(sim_deg["epistemic_ens_indices"] == 3)

    # Generate synthetic observation strictly from member 3 and verify Bayesian update concentrates weight on member 3
    obs_y = sim_deg["y"][0, :H, :]
    b_post, info = twin.assimilate_block(belief, y_obs_block=obs_y, u_block=u_stim[:H])
    assert info["assimilated"] is True
    assert float(b_post.theta_weights[3]) > 0.25
    assert int(np.argmax(b_post.theta_weights)) == 3


def test_d8_0_assimilation_contraction_psd_and_orthogonality():
    twin, belief, y_std, u0, _, H = _build_synthetic_twin(seed=107, with_bayes_opto=False)
    b_prior, _ = twin.predict_block(belief)
    b_post, info = twin.assimilate_block(belief, y_obs_block=y_std[u0 + 1 : u0 + 1 + H])
    b_post.validate(twin.V)

    assert info["assimilated"] is True
    assert np.isfinite(info["nis_macro"]) and info["nis_macro"] > 0.0
    assert np.isfinite(info["nis_channel"]) and info["nis_channel"] > 0.0
    assert np.isfinite(info["log_lik"])
    assert float(np.trace(b_post.macro_cov)) < float(np.trace(b_prior.macro_cov))
    assert float(np.trace(np.sum(b_post.channel_cov, axis=0))) < float(np.trace(np.sum(b_prior.channel_cov, axis=0)))
    assert float(np.max(np.abs(b_post.o_perp_mean @ twin.V))) < 1e-10

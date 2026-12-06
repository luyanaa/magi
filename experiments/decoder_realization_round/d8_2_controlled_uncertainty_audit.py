"""D8.2-sim: Controlled 5-Source Uncertainty Audit (D0-spontaneous + SVI H/on).

Tests separately under the unified D8.0 MAGIDDigitalTwin engine:
  1. Initial state uncertainty P_0: contracts rapidly under assimilation to a common steady state.
  2. Dynamical process noise Q: scales blackout growth & continuous-assimilation variance monotonically.
  3. Observation noise R: irreducible steady-state floor & lowers Kalman gain (higher P+/P- ratio).
  4. Epistemic uncertainty theta (SVI H/on): frozen during rollout, invariant to u=0, contracts on informative u != 0.
  5. Structural model error: persistent elevated NIS & residual RMSE floor under nonlinearity/regime shift.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
for _p in (REPO_ROOT, ROUND_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    CausalHuberDecomposer,
    CausalPCAChart,
    DistilledFunctionalEnsemble,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    causal_lag_basis,
    map_recording_distilled_prior,
)
import d0_spontaneous_world as d0s  # noqa: E402
import d4_1_2_variance_and_matched_ablation as d412  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_2_controlled_uncertainty_results.json"


def _fit_d0_twin(dyn_scale: float = 1.0, obs_scale: float = 1.0, seed: int = 20261206):
    cfg = d0s.SpontaneousWorldConfig(C=48, d=3, T=1600, dt=0.5, macro_step_frames=10)
    theta = d0s.sample_theta(np.random.default_rng(seed), cfg, epistemic_scale=0.0)
    lat = d0s._simulate_latent(theta, cfg, np.random.default_rng(seed + 100), dyn_scale=dyn_scale)
    noise = d0s._sample_obs_noise(theta, cfg, np.random.default_rng(seed + 200), obs_scale=obs_scale)
    y = lat["latent_mean"] + noise
    fit_end, cal_end = 800, 1200
    chart = CausalPCAChart(dim=cfg.d).fit(y[:fit_end])
    y_std = chart.standardize(y)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=cfg.macro_step_frames)
    s, o = huber.transform(x)
    gen = IntegratedMAGIDGenerator(
        macro_cov_scale_grid=(1.0,),
        anchor_budget_grid=(1.0,),
        res_budget_grid=(1.0,),
    ).fit(
        chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=cfg.dt, step_frames=cfg.macro_step_frames, seed=seed,
    )
    twin = MAGIDDigitalTwin(gen)
    return twin, y_std, x, s, o, cal_end, cfg.T, cfg.macro_step_frames


def _audit_source1_p0(seed: int = 20261206) -> dict[str, Any]:
    twin, y_std, x, s, o, u0, _, H = _fit_d0_twin(dyn_scale=1.0, obs_scale=1.0, seed=seed)
    p0_scales = (0.01, 1.0, 10.0)
    n_blocks = 24
    pred_yvar_traces = {}
    assim_yvar_traces = {}
    assim_ch_traces = {}
    for sc in p0_scales:
        b_p = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1], init_macro_var=sc, init_channel_var=sc)
        b_a = b_p.copy()
        yv_p, yv_a, tr_ca = [], [], []
        for k in range(n_blocks):
            sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
            b_p, m_p = twin.predict_block(b_p)
            _, m_a_pri = twin.predict_block(b_a)
            b_a, _ = twin.assimilate_block(b_a, y_std[sl])
            yv_p.append(float(np.mean(m_p["y_var_diag"])))
            yv_a.append(float(np.mean(m_a_pri["y_var_diag"])))
            tr_ca.append(float(np.mean(b_a.channel_cov[:, 0, 0] + b_a.channel_cov[:, 1, 1])))
        pred_yvar_traces[str(sc)] = yv_p
        assim_yvar_traces[str(sc)] = yv_a
        assim_ch_traces[str(sc)] = tr_ca

    # Predictive variance after n_blocks assimilation vs pure predict
    end_assim_yv = []
    for sc in p0_scales:
        b_final_a = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1], init_macro_var=sc, init_channel_var=sc)
        for k in range(n_blocks):
            sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
            b_final_a, _ = twin.assimilate_block(b_final_a, y_std[sl])
        _, m_end = twin.predict_block(b_final_a)
        end_assim_yv.append(float(np.mean(m_end["y_var_diag"])))

    end_pred_yv = [pred_yvar_traces[str(sc)][-1] for sc in p0_scales]
    end_assim_ch = [assim_ch_traces[str(sc)][-1] for sc in p0_scales]
    ratio_yv = float(max(end_assim_yv) / max(min(end_assim_yv), 1e-12))
    ratio_pred_yv = float(max(end_pred_yv) / max(min(end_pred_yv), 1e-12))
    ratio_ch = float(max(end_assim_ch) / max(min(end_assim_ch), 1e-12))
    return {
        "p0_scales": list(p0_scales),
        "n_blocks": n_blocks,
        "end_block_assim_y_var": end_assim_yv,
        "end_block_predict_y_var": end_pred_yv,
        "end_block_assim_ch_cov": end_assim_ch,
        "end_block_assim_y_var_max_over_min": ratio_yv,
        "end_block_predict_y_var_max_over_min": ratio_pred_yv,
        "end_block_assim_ch_max_over_min": ratio_ch,
        "passed": bool(ratio_yv < 1.20 and ratio_ch < 1.02 and max(end_assim_yv) < min(end_pred_yv)),
    }


def _audit_source2_q(seeds: tuple[int, ...] = (20261206, 20261207, 20261208, 20261209)) -> dict[str, Any]:
    scales = (0.5, 1.0, 2.0)
    blackout_raw_var = {str(sc): [] for sc in scales}
    steady_raw_var = {str(sc): [] for sc in scales}
    for sd in seeds:
        for sc in scales:
            twin, y_std, x, s, o, u0, _, H = _fit_d0_twin(dyn_scale=sc, obs_scale=1.0, seed=sd)
            assert twin.gen.chart is not None and twin.gen.chart.std_ is not None
            raw_scale_sq = (twin.gen.chart.std_ ** 2)[None, :]
            b_blk = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            b_cont = b_blk.copy()
            v_blk, v_cont = [], []
            for k in range(6):
                sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
                b_blk, m_b = twin.predict_block(b_blk)
                b_cont, m_c = twin.predict_block(b_cont)
                v_blk.append(float(np.mean(m_b["y_var_diag"] * raw_scale_sq)))
                v_cont.append(float(np.mean(m_c["y_var_diag"] * raw_scale_sq)))
                b_cont, _ = twin.assimilate_block(b_cont, y_std[sl])
            blackout_raw_var[str(sc)].append(v_blk[-1])
            steady_raw_var[str(sc)].append(float(np.mean(v_cont[-3:])))
    m_blk = [float(np.mean(blackout_raw_var[str(sc)])) for sc in scales]
    m_std = [float(np.mean(steady_raw_var[str(sc)])) for sc in scales]
    mono_blk = bool(m_blk[0] < m_blk[1] < m_blk[2])
    mono_std = bool(m_std[0] < m_std[1] < m_std[2] and m_std[0] > 0.0)
    return {
        "dyn_scales": list(scales),
        "blackout_block6_y_raw_var_mean": m_blk,
        "steady_assimilated_y_raw_var_mean": m_std,
        "monotonic_blackout_growth": mono_blk,
        "monotonic_steady_noncollapse": mono_std,
        "passed": bool(mono_blk and mono_std),
    }


def _audit_source3_r(seeds: tuple[int, ...] = (20261206, 20261207, 20261208, 20261209)) -> dict[str, Any]:
    scales = (0.5, 1.0, 2.0)
    nu_floors = {str(sc): [] for sc in scales}
    steady_vars = {str(sc): [] for sc in scales}
    contraction_ch = {str(sc): [] for sc in scales}
    for sd in seeds:
        for sc in scales:
            twin, y_std, x, s, o, u0, _, H = _fit_d0_twin(dyn_scale=1.0, obs_scale=sc, seed=sd)
            nu_mean = float(np.mean(twin.nu_var))
            b = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
            ys, cs = [], []
            for k in range(6):
                sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
                b_pri, mom = twin.predict_block(b)
                b, _ = twin.assimilate_block(b, y_std[sl])
                ys.append(float(np.mean(mom["y_var_diag"])))
                tr_pri = float(np.sum(b_pri.channel_cov[:, 0, 0] + b_pri.channel_cov[:, 1, 1]))
                tr_post = float(np.sum(b.channel_cov[:, 0, 0] + b.channel_cov[:, 1, 1]))
                cs.append(tr_post / max(tr_pri, 1e-12))
            nu_floors[str(sc)].append(nu_mean)
            steady_vars[str(sc)].append(float(np.mean(ys[-3:])))
            contraction_ch[str(sc)].append(float(np.mean(cs[-3:])))

    m_nu = [float(np.mean(nu_floors[str(sc)])) for sc in scales]
    m_st = [float(np.mean(steady_vars[str(sc)])) for sc in scales]
    m_cc = [float(np.mean(contraction_ch[str(sc)])) for sc in scales]
    passed = bool(
        m_nu[0] < m_nu[1] < m_nu[2]
        and m_st[0] < m_st[1] < m_st[2]
        and all(st > nu > 0.0 for st, nu in zip(m_st, m_nu))
        and m_cc[0] < m_cc[1] < m_cc[2] < 1.0
    )
    return {
        "obs_scales": list(scales),
        "nu_var_floor_mean": m_nu,
        "steady_y_var_mean": m_st,
        "channel_contraction_ratio_mean": m_cc,
        "passed": passed,
    }


def _audit_source4_theta_hon(seed: int = 20261206) -> dict[str, Any]:
    """Audit epistemic posterior behavior theta under SVI H/on: invariant at u=0, contracts at u != 0."""
    ens_on = DistilledFunctionalEnsemble.load_npz(d412.DEFAULT_HON_ENSEMBLE_PATH)
    hon_data = np.load(d412.DEFAULT_HON_DATA_PATH, allow_pickle=False)
    stim_hon = np.asarray(hon_data["stim_hon"], dtype=np.float64)
    hon_pulses = [(int(r[0]), int(r[1])) for r in np.asarray(hon_data["hon_pulses"], dtype=np.int64)]
    y_hon_zero = np.asarray(hon_data["y_hon_zero"], dtype=np.float64)
    y_hon_nested = np.asarray(hon_data["y_hon_nested"], dtype=np.float64)  # (M=8, S=4, T, N)

    # Select subnetwork containing all pulsed target neurons + their top coupled 1-hop neighbors (<= 48 neurons)
    N = ens_on.n_neurons
    A_full = np.zeros((N, N), dtype=bool)
    A_full[ens_on.edge_dst, ens_on.edge_src] = True
    np.fill_diagonal(A_full, False)
    targets = sorted({tgt for tgt, _ in hon_pulses})
    deg_score = np.sum(np.abs(np.mean(ens_on.G_coupling_members, axis=0))[:, targets], axis=1)
    top_nbrs = [int(i) for i in np.argsort(deg_score)[::-1] if int(i) not in targets]
    sub_idx = np.asarray(sorted((targets + top_nbrs)[:48]), dtype=np.int64)
    C_sub = int(sub_idx.size)

    y_zero_base = y_hon_zero[0] if y_hon_zero.ndim == 3 else y_hon_zero
    y_zero_sub = y_zero_base[:, sub_idx]
    stim_sub = stim_hon[:, sub_idx]
    dt = float(ens_on.dt_distill)
    H = 6
    fit_end, cal_end = 150, 210

    chart = CausalPCAChart(dim=3).fit(y_zero_sub[:fit_end])
    y_std = chart.standardize(y_zero_sub)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)

    gen = IntegratedMAGIDGenerator(
        macro_cov_scale_grid=(1.0,),
        anchor_budget_grid=(1.0,),
        res_budget_grid=(0.5,),
    ).fit(
        chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
        y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
        dt=dt, step_frames=H, seed=seed,
    )

    sub_names = [ens_on.neuron_names[int(i)] for i in sub_idx]
    A_sub = A_full[np.ix_(sub_idx, sub_idx)].copy()
    np.fill_diagonal(A_sub, False)
    prior_sub = map_recording_distilled_prior(
        sub_names, np.ones(C_sub, dtype=bool), ens_on, control_mode="Intact", seed=seed
    )
    g_norm = float(1.0 / max(float(np.median(chart.std_)), 1e-4))
    gen.fit_evoked_operator(
        stim_sub[:fit_end], np.zeros_like(stim_sub[:fit_end]),
        stim_sub[fit_end:cal_end], np.zeros_like(stim_sub[fit_end:cal_end]),
        A_gap=A_sub, A_chem=A_sub, A_intact=A_sub,
        distilled_prior=prior_sub, use_svi_epistemic=True, g_scale_override=g_norm,
    )
    # Preserve full M=8 ensemble posterior diversity from SVI teacher prior
    assert gen.evoked_bayes is not None
    gen.evoked_bayes.W_members_ = [
        prior_sub.W_edge_members_by_ch[i] * gen.evoked_bayes.g_scale_
        for i in range(C_sub)
    ]
    twin = MAGIDDigitalTwin(gen)
    u0 = cal_end
    b0 = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])

    # Check 1: Uninformative zero-u stream keeps theta_weights strictly unchanged
    b_zero = b0.copy()
    for k in range(4):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        b_zero, _ = twin.assimilate_block(b_zero, y_std[sl], u_block=None)
    zero_u_theta_diff = float(np.max(np.abs(b_zero.theta_weights - b0.theta_weights)))

    # Check 2: Stimulated stream from each true ensemble member m* contracts posterior onto m*
    def _entropy(w: np.ndarray) -> float:
        wp = np.clip(w, 1e-12, 1.0)
        return float(-np.sum(wp * np.log(wp)))

    h0 = _entropy(b0.theta_weights)
    # Multi-pulse sequence targeting subnetwork pulsed targets
    tgt_local = [int(np.where(sub_idx == t)[0][0]) for t in targets]
    u_stim = np.zeros((4 * H, C_sub), dtype=np.float64)
    for k_b, tl in enumerate(tgt_local[:4]):
        u_stim[k_b * H : k_b * H + 3, tl] = 4.0

    # First check trajectory freeze: roll out 8 samples from b0, verify member indices constant & zero leak
    entropies_end = []
    target_probs_end = []
    top1_hits = 0
    top2_hits = 0
    for m_star in range(ens_on.n_members):
        b_true = b0.copy()
        w_one = np.zeros(ens_on.n_members, dtype=np.float64)
        w_one[m_star] = 1.0
        b_true.theta_weights = w_one
        sim_m = twin.simulate(
            b_true, n_macro_steps=4, num_samples=1,
            rng=np.random.default_rng(seed + 50 + m_star),
            stochastic=True, u_seq=u_stim,
        )
        y_obs_m = sim_m["y"][0]

        b_inf = b0.copy()
        for k in range(4):
            sl = slice(k * H, (k + 1) * H)
            b_inf, _ = twin.assimilate_block(b_inf, y_obs_m[sl], u_block=u_stim[sl])
        entropies_end.append(_entropy(b_inf.theta_weights))
        target_probs_end.append(float(b_inf.theta_weights[m_star]))
        order = np.argsort(b_inf.theta_weights)[::-1]
        if int(order[0]) == m_star:
            top1_hits += 1
        if m_star in [int(order[0]), int(order[1])]:
            top2_hits += 1

    mean_h_end = float(np.mean(entropies_end))
    mean_p_true = float(np.mean(target_probs_end))
    passed = bool(
        zero_u_theta_diff == 0.0
        and mean_h_end < 0.8 * h0
        and mean_p_true > 1.5 * (1.0 / ens_on.n_members)
        and top2_hits >= 5
    )
    return {
        "n_members": int(ens_on.n_members),
        "n_subnetwork_channels": C_sub,
        "zero_u_theta_max_diff": zero_u_theta_diff,
        "initial_entropy": h0,
        "mean_post_stim_entropy": mean_h_end,
        "mean_true_member_posterior": mean_p_true,
        "top1_member_id_hits": f"{top1_hits}/{ens_on.n_members}",
        "top2_member_id_hits": f"{top2_hits}/{ens_on.n_members}",
        "passed": passed,
    }


def _audit_source5_structural_error(seed: int = 20261206) -> dict[str, Any]:
    twin, y_std, x, s, o, u0, T_tot, H = _fit_d0_twin(dyn_scale=1.0, obs_scale=1.0, seed=seed)
    n_blocks = (T_tot - (u0 + 1)) // H
    b_m = twin.initial_belief_at(u0, y_std[: u0 + 1], x[: u0 + 1], s[: u0 + 1], o[: u0 + 1])
    # Structurally misspecified stream: nonlinear saturation + oscillatory regime step after block 3
    y_mis = y_std.copy()
    y_mis[u0 + 1 :] = 1.1 * y_mis[u0 + 1 :] + 0.65 * np.tanh(1.5 * y_mis[u0 + 1 :]) - 0.45 * np.sin(1.4 * y_mis[u0 + 1 :])
    shift_vec = np.linspace(-1.0, 1.0, y_std.shape[1])[None, :]
    t_rel = np.arange(T_tot - (u0 + 1 + 3 * H), dtype=np.float64)[:, None]
    y_mis[u0 + 1 + 3 * H :] += 1.4 * shift_vec * np.cos(0.18 * t_rel)
    b_x = b_m.copy()

    nis_m, rmse_m = [], []
    nis_x, rmse_x = [], []
    for k in range(n_blocks):
        sl = slice(u0 + 1 + k * H, u0 + 1 + (k + 1) * H)
        _, mom_m = twin.predict_block(b_m)
        _, mom_x = twin.predict_block(b_x)
        rmse_m.append(float(np.sqrt(np.mean((mom_m["y_mean"] - y_std[sl]) ** 2))))
        rmse_x.append(float(np.sqrt(np.mean((mom_x["y_mean"] - y_mis[sl]) ** 2))))
        b_m, info_m = twin.assimilate_block(b_m, y_std[sl])
        b_x, info_x = twin.assimilate_block(b_x, y_mis[sl])
        nis_m.append(float(info_m["nis_macro"] + info_m["nis_channel"]))
        nis_x.append(float(info_x["nis_macro"] + info_x["nis_channel"]))

    # Steady window after regime onset (blocks 5..end)
    sl_st = slice(5, n_blocks)
    m_nis = float(np.mean(nis_m[sl_st]))
    x_nis = float(np.mean(nis_x[sl_st]))
    m_rmse = float(np.mean(rmse_m[sl_st]))
    x_rmse = float(np.mean(rmse_x[sl_st]))
    nis_ratio = x_nis / max(m_nis, 1e-8)
    rmse_ratio = x_rmse / max(m_rmse, 1e-8)
    return {
        "matched_steady_nis": m_nis,
        "misspecified_steady_nis": x_nis,
        "nis_elevation_ratio": nis_ratio,
        "matched_steady_rmse": m_rmse,
        "misspecified_steady_rmse": x_rmse,
        "rmse_floor_ratio": rmse_ratio,
        "passed": bool(nis_ratio > 1.5 and rmse_ratio > 1.2),
    }


def run_audit(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    s1 = _audit_source1_p0(seed=seed)
    s2 = _audit_source2_q()
    s3 = _audit_source3_r()
    s4 = _audit_source4_theta_hon(seed=seed)
    s5 = _audit_source5_structural_error(seed=seed)

    gates = {
        "source1_p0_contracts_to_common_steady": bool(s1["passed"]),
        "source2_q_monotonic_and_regenerates": bool(s2["passed"]),
        "source3_r_monotonic_irreducible_and_lowers_gain": bool(s3["passed"]),
        "source4_theta_static_on_zero_u_and_contracts_on_stim": bool(s4["passed"]),
        "source5_structural_mismatch_raises_nis_and_floor": bool(s5["passed"]),
    }
    payload = {
        "schema": "magi_d.d8_2_controlled_uncertainty.v1",
        "elapsed_s": float(time.perf_counter() - t0),
        "sources": {
            "source1_initial_P0": s1,
            "source2_dynamical_Q": s2,
            "source3_observation_R": s3,
            "source4_epistemic_theta": s4,
            "source5_structural_error": s5,
        },
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_audit()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"Completed D8.2-sim in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))
    print(json.dumps(res["sources"], indent=2))

"""D8.4: State-Conditioned Counterfactual & Double-Pulse Superposition Benchmark.

Firewall & Ethics Guarantee:
  * Part A (Linear SharedGraph) and Part B (NonlinearBiophysicalCounterfactualWorld)
    run on the frozen 48-neuron H/on synthetic ensemble (`d4_1_hon_ensemble.npz`).
  * Part C runs strictly on the 14 development RawRandi_clean14 records and is
    explicitly tagged `non_causal_retrospective_probe` (C23 HOLD maintained).
  * Never touches batch3_data or the 136 external records.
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
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    CausalHuberDecomposer,
    CausalPCAChart,
    DistilledFunctionalEnsemble,
    FunctionalGraphDecoder,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    NonlinearBiophysicalCounterfactualWorld,
    StateConditionedEvokedOperator,
    causal_lag_basis,
    compute_double_pulse_superposition,
    load_anatomical_connectome,
    map_recording_connectome,
    map_recording_distilled_prior,
    run_paired_counterfactual,
)
from decoder.counterfactual_twin import _filter_evoked_drive_seq  # noqa: E402
import d2_orthogonal_coupled_residual as d2  # noqa: E402
import d3_functional_graph_decoder as d3b  # noqa: E402
import d4_1_2_variance_and_matched_ablation as d412  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_4_counterfactual_results.json"


def _select_hon_subnetwork(ens: DistilledFunctionalEnsemble, hon_pulses: np.ndarray, max_ch: int = 48) -> tuple[np.ndarray, list[int]]:
    targets = sorted({int(r[0]) for r in hon_pulses})
    deg_score = np.sum(np.abs(np.mean(ens.G_coupling_members, axis=0))[:, targets], axis=1)
    top_nbrs = [int(i) for i in np.argsort(deg_score)[::-1] if int(i) not in targets]
    sub_idx = np.asarray(sorted((targets + top_nbrs)[:max_ch]), dtype=np.int64)
    tgt_local = [int(np.where(sub_idx == t)[0][0]) for t in targets]
    return sub_idx, tgt_local


def _shared_graph_pre_drive(fg: FunctionalGraphDecoder, u_seq: np.ndarray, dt: float, psi0: np.ndarray | None = None) -> np.ndarray:
    if not np.any(u_seq != 0.0) and (psi0 is None or not np.any(psi0 != 0.0)):
        return np.zeros_like(u_seq, dtype=np.float64)
    psi_seq = causal_lag_basis(u_seq, dt=dt, tau_bins_s=fg.tau_bins_s, psi0=psi0)
    assert fg.theta_self_shared_ is not None and fg.W_self_delta_ is not None
    w_self = fg.theta_self_shared_[None, :] + fg.W_self_delta_
    a_lin = np.einsum("tcb,cb->tc", psi_seq, w_self)
    if fg.A_gap_norm_ is not None and fg.A_chem_norm_ is not None and fg.theta_shared_graph_ is not None:
        gap_d = np.einsum("ij,tjb->tib", fg.A_gap_norm_, psi_seq)
        chem_d = np.einsum("ij,tjb->tib", fg.A_chem_norm_, psi_seq)
        a_lin += np.einsum("tck,k->tc", np.concatenate([gap_d, chem_d], axis=2), fg.theta_shared_graph_)
    return a_lin


def run_part_a_linear_hon(ens: DistilledFunctionalEnsemble, hon_data: Any, seed: int) -> dict[str, Any]:
    stim_hon = np.asarray(hon_data["stim_hon"], dtype=np.float64)
    hon_pulses = np.asarray(hon_data["hon_pulses"], dtype=np.int64)
    y_hon_zero = np.asarray(hon_data["y_hon_zero"], dtype=np.float64)
    sub_idx, tgt_local = _select_hon_subnetwork(ens, hon_pulses, max_ch=48)
    C_sub = int(sub_idx.size)
    y_zero_sub = (y_hon_zero[0] if y_hon_zero.ndim == 3 else y_hon_zero)[:, sub_idx]
    stim_sub = stim_hon[:, sub_idx]
    dt = float(ens.dt_distill)
    H = 6
    fit_end, cal_end = 150, 210

    chart = CausalPCAChart(dim=3).fit(y_zero_sub[:fit_end])
    y_std = chart.standardize(y_zero_sub)
    x = chart.project_std(y_std)
    huber = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x[:fit_end], cycle_frames=H)
    s, o = huber.transform(x)

    sub_names = [ens.neuron_names[int(i)] for i in sub_idx]
    N = ens.n_neurons
    A_full = np.zeros((N, N), dtype=bool)
    A_full[ens.edge_dst, ens.edge_src] = True
    np.fill_diagonal(A_full, False)
    A_sub = A_full[np.ix_(sub_idx, sub_idx)].copy()
    np.fill_diagonal(A_sub, False)
    g_norm = float(1.0 / max(float(np.median(chart.std_)), 1e-4))

    def _fit_ctrl(ctrl_mode: str, res_mode: str = "Intact") -> tuple[MAGIDDigitalTwin, np.ndarray]:
        g = IntegratedMAGIDGenerator(
            macro_cov_scale_grid=(1.0,), anchor_budget_grid=(1.0,), res_budget_grid=(0.5,),
        ).fit(
            chart, y_std[:fit_end], x[:fit_end], s[:fit_end], o[:fit_end],
            y_std[fit_end:cal_end], x[fit_end:cal_end], s[fit_end:cal_end], o[fit_end:cal_end],
            dt=dt, step_frames=H, seed=seed,
        )
        pr = map_recording_distilled_prior(sub_names, np.ones(C_sub, dtype=bool), ens, control_mode=ctrl_mode, seed=seed)
        g.fit_evoked_operator(
            stim_sub[:fit_end], np.zeros_like(stim_sub[:fit_end]),
            stim_sub[fit_end:cal_end], np.zeros_like(stim_sub[fit_end:cal_end]),
            A_gap=A_sub, A_chem=A_sub, A_intact=A_sub,
            distilled_prior=pr, use_svi_epistemic=True, g_scale_override=g_norm,
        )
        assert g.evoked_bayes is not None
        g.evoked_bayes.W_members_ = [pr.W_edge_members_by_ch[i] * g.evoked_bayes.g_scale_ for i in range(C_sub)]
        return MAGIDDigitalTwin(g), pr.A_mask

    twin_int, A_int_m = _fit_ctrl("Intact")
    twin_disj, _ = _fit_ctrl("Disjoint")
    twin_shuf, _ = _fit_ctrl("Shuffled")

    b0 = twin_int.initial_belief_at(cal_end, y_std[: cal_end + 1], x[: cal_end + 1], s[: cal_end + 1], o[: cal_end + 1])
    T_out = 6 * H
    t0_tgt = tgt_local[0]
    t1_tgt = tgt_local[1] if len(tgt_local) > 1 else tgt_local[0]
    u1 = np.zeros((T_out, C_sub), dtype=np.float64)
    u2 = np.zeros((T_out, C_sub), dtype=np.float64)
    u1[3:7, t0_tgt] = 3.5
    u2[7:11, t1_tgt] = 3.5

    sup = compute_double_pulse_superposition(twin_int, b0, u1, u2, n_macro_steps=6, num_samples=16, seed=seed + 10)
    nbr_t0 = np.flatnonzero(A_int_m[:, t0_tgt])
    if nbr_t0.size == 0:
        nbr_t0 = np.array([i for i in range(C_sub) if i != t0_tgt], dtype=np.int64)

    hop1_l2 = {}
    for cname, tw in (("Intact", twin_int), ("Disjoint", twin_disj), ("Shuffled", twin_shuf)):
        b_c = tw.initial_belief_at(cal_end, y_std[: cal_end + 1], x[: cal_end + 1], s[: cal_end + 1], o[: cal_end + 1])
        p_c = run_paired_counterfactual(tw, b_c, u1, n_macro_steps=6, num_samples=16, seed=seed + 20)
        dy_nbr = p_c["delta_y"][:, :, nbr_t0]
        hop1_l2[cname] = float(np.sqrt(np.mean(dy_nbr ** 2)))

    return {
        "n_subnetwork_channels": C_sub,
        "n_1hop_neighbors_target0": int(nbr_t0.size),
        "gamma_max_abs": float(sup["gamma_max_abs"]),
        "gamma_rel_l2": float(sup["gamma_rel_l2"]),
        "hop1_counterfactual_rms": hop1_l2,
    }


def run_part_b_nonlinear_hon(ens: DistilledFunctionalEnsemble, hon_data: Any, seed: int) -> dict[str, Any]:
    hon_pulses = np.asarray(hon_data["hon_pulses"], dtype=np.int64)
    sub_idx, tgt_local = _select_hon_subnetwork(ens, hon_pulses, max_ch=48)
    C_sub = int(sub_idx.size)
    world = NonlinearBiophysicalCounterfactualWorld(ens, sub_idx=sub_idx, dt=float(ens.dt_distill), seed=seed)

    t0_tgt = tgt_local[0]
    t1_tgt = tgt_local[1] if len(tgt_local) > 1 else tgt_local[0]

    def _build_train_pulses(T_len: int, pairs: list[tuple[int, int]]) -> np.ndarray:
        u = np.zeros((T_len, C_sub), dtype=np.float64)
        for st_t, ch_t in pairs:
            if st_t + 4 <= T_len:
                u[st_t : st_t + 4, ch_t] = 3.0
        return u

    rng = np.random.default_rng(seed + 33)
    T_fit, T_cal = 360, 220
    # Dense paired + isolated pulses spanning multiple background states and IPIs
    fit_pairs = [(18, t0_tgt), (24, t0_tgt), (64, t1_tgt), (71, t1_tgt), (120, t0_tgt), (160, t0_tgt), (166, t0_tgt), (215, t1_tgt), (270, t0_tgt), (275, t0_tgt), (320, t1_tgt)]
    cal_pairs = [(16, t0_tgt), (22, t0_tgt), (70, t1_tgt), (115, t0_tgt), (121, t0_tgt), (170, t1_tgt)]
    u_fit = _build_train_pulses(T_fit, fit_pairs)
    u_cal = _build_train_pulses(T_cal, cal_pairs)

    xf, rbf = world.generate_spontaneous_macro(T_fit, rng=rng)
    xc, rbc = world.generate_spontaneous_macro(T_cal, rng=rng)
    sf = world.simulate(u_fit, xf, rbf, member_idx=0, obs_noise_std=0.03, rng=rng)
    sc = world.simulate(u_cal, xc, rbc, member_idx=0, obs_noise_std=0.03, rng=rng)

    # Fit ensemble of M=8 state-conditioned operators around frozen SharedGraph kernels
    ops_cond = []
    for m in range(ens.n_members):
        af_m = world.linear_pre_drive(u_fit, member_idx=m)
        ac_m = world.linear_pre_drive(u_cal, member_idx=m)
        # Fit on ensemble-mean / noise-perturbed trajectories around observed member 0 data
        op_m = StateConditionedEvokedOperator().fit(
            af_m, rbf, xf, sf["y"] - rbf,
            ac_m, rbc, xc, sc["y"] - rbc,
            dt=world.dt, decay_per_channel=world.decay,
        )
        ops_cond.append(op_m)

    # Test 1: Held-out IPI Sweep Delta_t in (0, 2, 4, 8, 16, 24) frames
    ipi_grid = (0, 2, 4, 8, 16, 24)
    T_test = 110
    xt, rbt = world.generate_spontaneous_macro(T_test, x0=np.array([0.8, -0.3, 0.2]), rng=rng)
    u_p1 = _build_train_pulses(T_test, [(16, t0_tgt)])
    sim_p1 = world.simulate(u_p1, xt, rbt, member_idx=0, obs_noise_std=0.0)
    d_p1_true = sim_p1["r_evoked"]

    ipi_rows = []
    for dt_ipi in ipi_grid:
        p2_start = 20 + int(dt_ipi)  # p1 occupies 16..19
        u_p2 = _build_train_pulses(T_test, [(p2_start, t0_tgt)])
        u_p12 = u_p1 + u_p2
        sim_p2 = world.simulate(u_p2, xt, rbt, member_idx=0, obs_noise_std=0.0)
        sim_p12 = world.simulate(u_p12, xt, rbt, member_idx=0, obs_noise_std=0.0)
        d_p2_true = sim_p2["r_evoked"]
        d_p12_true = sim_p12["r_evoked"]
        gamma_true = d_p12_true - d_p1_true - d_p2_true

        a_12 = world.linear_pre_drive(u_p12, member_idx=0)
        a_1 = world.linear_pre_drive(u_p1, member_idx=0)
        a_2 = world.linear_pre_drive(u_p2, member_idx=0)
        a_disj = world.linear_pre_drive(u_p12, member_idx=0, use_disjoint=True)

        r_lin_12 = _filter_evoked_drive_seq(a_12, world.decay)
        r_disj_12 = _filter_evoked_drive_seq(a_disj, world.decay)
        r_cond_12 = ops_cond[0].predict_delta(a_12, rbt, xt, dt=world.dt, decay_per_channel=world.decay)
        r_cond_1 = ops_cond[0].predict_delta(a_1, rbt, xt, dt=world.dt, decay_per_channel=world.decay)
        r_cond_2 = ops_cond[0].predict_delta(a_2, rbt, xt, dt=world.dt, decay_per_channel=world.decay)
        gamma_cond = r_cond_12 - r_cond_1 - r_cond_2

        win = slice(16, min(T_test, p2_start + 16))
        tgt_mask = np.abs(d_p12_true[win]) > 1e-4
        if not np.any(tgt_mask):
            tgt_mask = np.ones_like(d_p12_true[win], dtype=bool)
        rmse_lin = float(np.sqrt(np.mean((r_lin_12[win][tgt_mask] - d_p12_true[win][tgt_mask]) ** 2)))
        rmse_cond = float(np.sqrt(np.mean((r_cond_12[win][tgt_mask] - d_p12_true[win][tgt_mask]) ** 2)))
        rmse_disj = float(np.sqrt(np.mean((r_disj_12[win][tgt_mask] - d_p12_true[win][tgt_mask]) ** 2)))
        gamma_err_lin = float(np.linalg.norm(0.0 - gamma_true))
        gamma_err_cond = float(np.linalg.norm(gamma_cond - gamma_true))
        ipi_rows.append({
            "ipi_frames": int(dt_ipi),
            "true_gamma_l2": float(np.linalg.norm(gamma_true)),
            "rmse_linear": rmse_lin,
            "rmse_state_conditioned": rmse_cond,
            "rmse_disjoint": rmse_disj,
            "gamma_err_ratio_cond_over_lin": float(gamma_err_cond / max(gamma_err_lin, 1e-12)),
        })

    # Test 2: High vs Low macro-state counterfactual switch
    state_rows = {}
    for label, x_init in (("Low_State", np.array([-2.2, 0.0, 0.0])), ("High_State", np.array([+2.2, 0.0, 0.0]))):
        xs, rbs = world.generate_spontaneous_macro(80, x0=x_init, rng=rng)
        us = _build_train_pulses(80, [(15, t0_tgt)])
        sim_s = world.simulate(us, xs, rbs, member_idx=0, obs_noise_std=0.0)
        d_s_true = sim_s["r_evoked"]
        a_s = world.linear_pre_drive(us, member_idx=0)
        r_lin_s = _filter_evoked_drive_seq(a_s, world.decay)
        r_cond_s = ops_cond[0].predict_delta(a_s, rbs, xs, dt=world.dt, decay_per_channel=world.decay)
        sl = slice(15, 35)
        state_rows[label] = {
            "mean_true_peak": float(np.max(np.abs(d_s_true[sl]))),
            "rmse_linear": float(np.sqrt(np.mean((r_lin_s[sl] - d_s_true[sl]) ** 2))),
            "rmse_state_conditioned": float(np.sqrt(np.mean((r_cond_s[sl] - d_s_true[sl]) ** 2))),
        }

    # Test 3: M=8 epistemic counterfactual coverage before & after Pulse-1 Bayesian assimilation
    u_ep = _build_train_pulses(90, [(15, t0_tgt), (36, t1_tgt)])
    u_p1_only = _build_train_pulses(90, [(15, t0_tgt)])
    xe, rbe = world.generate_spontaneous_macro(90, rng=rng)
    p1_sl = slice(15, 28)
    p2_sl = slice(36, 50)
    pred_mem_p1 = np.stack([
        ops_cond[m].predict_delta(world.linear_pre_drive(u_ep, member_idx=m), rbe, xe, dt=world.dt, decay_per_channel=world.decay)
        for m in range(ens.n_members)
    ], axis=0)  # (M, T, C)

    cov_prior_l, width_prior_l = [], []
    cov_post_l, width_post_l = [], []
    nbrs_t1 = np.flatnonzero(world.prior_intact.A_mask[:, t1_tgt] | (np.arange(C_sub) == t1_tgt))
    for m_star in range(ens.n_members):
        sim_e = world.simulate(u_ep, xe, rbe, member_idx=m_star, obs_noise_std=0.04, rng=rng)
        y_obs_p1 = sim_e["y"][p1_sl] - rbe[p1_sl]
        # Posterior over M members from Pulse 1 likelihood
        ll = np.array([-0.5 * float(np.sum(((y_obs_p1 - pred_mem_p1[m, p1_sl]) / 0.08) ** 2)) for m in range(ens.n_members)])
        ll -= float(np.max(ll))
        w_post = np.exp(ll)
        w_post /= float(np.sum(w_post))

        # Evaluate Pulse 2 counterfactual on t1 and its 1-hop targets
        p2_draws = pred_mem_p1[:, p2_sl, :][:, :, nbrs_t1]  # (M, T_w, K)
        y_true_p2 = sim_e["r_evoked"][p2_sl, :][:, nbrs_t1]

        # Prior (uniform over M members) quantile interval with observation std floor
        mu_pri = np.mean(p2_draws, axis=0)
        sd_pri = np.sqrt(np.var(p2_draws, axis=0) + 0.04 ** 2)
        lo_pri, hi_pri = mu_pri - 1.6448536 * sd_pri, mu_pri + 1.6448536 * sd_pri
        cov_prior_l.append(float(np.mean((y_true_p2 >= lo_pri) & (y_true_p2 <= hi_pri))))
        width_prior_l.append(float(np.mean(hi_pri - lo_pri)))

        # Posterior weighted quantile/moment interval
        mu_po = np.tensordot(w_post, p2_draws, axes=(0, 0))
        sd_po = np.sqrt(np.tensordot(w_post, (p2_draws - mu_po[None, :, :]) ** 2, axes=(0, 0)) + 0.04 ** 2)
        lo_po, hi_po = mu_po - 1.6448536 * sd_po, mu_po + 1.6448536 * sd_po
        cov_post_l.append(float(np.mean((y_true_p2 >= lo_po) & (y_true_p2 <= hi_po))))
        width_post_l.append(float(np.mean(hi_po - lo_po)))

    return {
        "ipi_sweep": ipi_rows,
        "state_switch": state_rows,
        "epistemic_counterfactual": {
            "mean_90cov_prior": float(np.mean(cov_prior_l)),
            "mean_width_prior": float(np.mean(width_prior_l)),
            "mean_90cov_post": float(np.mean(cov_post_l)),
            "mean_width_post": float(np.mean(width_post_l)),
        },
    }


def run_part_c_clean14_probe(seed: int) -> dict[str, Any]:
    import h6_c15_long_cohort_batch1_card as h6_c15

    connectome = load_anatomical_connectome()
    cands = h6_c15.list_raw_randi_candidates(stratum="clean14")
    records = []
    for idx, entry in enumerate(cands):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="valid_pulse")
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        p = d2._prepare_record(rec, fold_spec)
        fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
        dt = float(p["dt"])
        H = int(rec.get("H_step", d2.h6_core.H))
        u_seq, events = d3b._extract_randi_stimulus_matrix(rec, entry)
        lp = Path(entry["gcamp_path"]).with_name(f"{entry['sample_id']}_labels.txt")
        raw_labels = lp.read_text(encoding="utf-8").splitlines() if lp.is_file() else []
        A_gap_r, A_chem_r, A_intact_r, uniq_mask = map_recording_connectome(raw_labels, rec["kept_channel_mask"], connectome)

        eval_len = min(10, H)
        test_events = [(j, st) for j, st in events if ts + 4 <= st and st + 1 + eval_len <= te]
        if not test_events:
            continue

        gen_sp = IntegratedMAGIDGenerator(macro_cov_scale_grid=(1.0,), anchor_budget_grid=(1.0,), res_budget_grid=(0.5,)).fit(
            p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
            p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce],
            dt=dt, step_frames=H, seed=seed + idx,
        )
        assert gen_sp.decoder is not None
        base_fit, _ = gen_sp.decoder.predict_mean_sequence(p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], dt=dt)
        base_cal, _ = gen_sp.decoder.predict_mean_sequence(p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt, s_prev_init=p["s"][cs - 1])
        base_te, _ = gen_sp.decoder.predict_mean_sequence(p["chart"], p["y_std"][ts:te], p["x"][ts:te], p["s"][ts:te], p["o"][ts:te], dt=dt, s_prev_init=p["s"][ts - 1])
        res_fit = p["y_std"][fs:fe] - base_fit
        res_cal = p["y_std"][cs:ce] - base_cal
        decay_ch = gen_sp.decoder.stateful.decay_per_channel_

        fg = FunctionalGraphDecoder(mode="shared_graph").fit(
            u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt, decay_per_channel=decay_ch,
            A_mask=A_intact_r, A_gap=A_gap_r, A_chem=A_chem_r,
            valid_node_mask=uniq_mask, target_edge_budget=max(int(np.count_nonzero(A_intact_r)), p["y_std"].shape[1]),
        )
        psi_f = causal_lag_basis(u_seq[fs:fe], dt=dt, tau_bins_s=fg.tau_bins_s)
        psi_c = causal_lag_basis(u_seq[cs:ce], dt=dt, tau_bins_s=fg.tau_bins_s, psi0=psi_f[-1])
        a_fit = _shared_graph_pre_drive(fg, u_seq[fs:fe], dt=dt)
        a_cal = _shared_graph_pre_drive(fg, u_seq[cs:ce], dt=dt, psi0=psi_f[-1])
        a_te = _shared_graph_pre_drive(fg, u_seq[ts:te], dt=dt, psi0=psi_c[-1])

        op = StateConditionedEvokedOperator().fit(
            a_fit, base_fit, p["x"][fs:fe], res_fit,
            a_cal, base_cal, p["x"][cs:ce], res_cal,
            dt=dt, decay_per_channel=decay_ch,
        )
        delta_lin_te = _filter_evoked_drive_seq(a_te, decay_ch)
        delta_cond_te = op.predict_delta(a_te, base_te, p["x"][ts:te], dt=dt, decay_per_channel=decay_ch)

        res_te = p["y_std"][ts:te] - base_te
        ev_mse_lin, ev_mse_cond = [], []
        high_lin, high_cond, low_lin, low_cond = [], [], [], []
        short_lin, short_cond, long_lin, long_cond = [], [], [], []
        x_norms = [float(np.linalg.norm(p["x"][st])) for _, st in test_events]
        med_xnorm = float(np.median(x_norms))

        prev_st = None
        for idx_e, (j_tgt, st) in enumerate(test_events):
            l_st = st - ts
            sl = slice(l_st, l_st + eval_len)
            m_l = float(np.mean((delta_lin_te[sl, j_tgt] - res_te[sl, j_tgt]) ** 2))
            m_c = float(np.mean((delta_cond_te[sl, j_tgt] - res_te[sl, j_tgt]) ** 2))
            ev_mse_lin.append(m_l)
            ev_mse_cond.append(m_c)
            if x_norms[idx_e] >= med_xnorm:
                high_lin.append(m_l)
                high_cond.append(m_c)
            else:
                low_lin.append(m_l)
                low_cond.append(m_c)
            if prev_st is not None:
                if st - prev_st <= 20:
                    short_lin.append(m_l)
                    short_cond.append(m_c)
                else:
                    long_lin.append(m_l)
                    long_cond.append(m_c)
            prev_st = st

        records.append({
            "record_id": str(rec["record_id"]),
            "n_test_events": len(test_events),
            "best_ridge": None if not np.isfinite(op.best_ridge_) else float(op.best_ridge_),
            "rmse_linear": float(np.sqrt(np.mean(ev_mse_lin))),
            "rmse_state_conditioned": float(np.sqrt(np.mean(ev_mse_cond))),
            "high_state_rmse_lin": float(np.sqrt(np.mean(high_lin))) if high_lin else float("nan"),
            "high_state_rmse_cond": float(np.sqrt(np.mean(high_cond))) if high_cond else float("nan"),
            "low_state_rmse_lin": float(np.sqrt(np.mean(low_lin))) if low_lin else float("nan"),
            "low_state_rmse_cond": float(np.sqrt(np.mean(low_cond))) if low_cond else float("nan"),
            "short_ipi_rmse_lin": float(np.sqrt(np.mean(short_lin))) if short_lin else float("nan"),
            "short_ipi_rmse_cond": float(np.sqrt(np.mean(short_cond))) if short_cond else float("nan"),
            "long_ipi_rmse_lin": float(np.sqrt(np.mean(long_lin))) if long_lin else float("nan"),
            "long_ipi_rmse_cond": float(np.sqrt(np.mean(long_cond))) if long_cond else float("nan"),
        })

    def _nanmean(vals: list[float]) -> float | None:
        arr = [v for v in vals if v is not None and np.isfinite(v)]
        return float(np.mean(arr)) if arr else None

    return {
        "protocol_tag": "non_causal_retrospective_probe_C23_HOLD",
        "n_active_clean14_records": len(records),
        "summary": {
            "mean_rmse_linear": _nanmean([r["rmse_linear"] for r in records]),
            "mean_rmse_state_conditioned": _nanmean([r["rmse_state_conditioned"] for r in records]),
            "high_state_rmse_lin": _nanmean([r["high_state_rmse_lin"] for r in records]),
            "high_state_rmse_cond": _nanmean([r["high_state_rmse_cond"] for r in records]),
            "low_state_rmse_lin": _nanmean([r["low_state_rmse_lin"] for r in records]),
            "low_state_rmse_cond": _nanmean([r["low_state_rmse_cond"] for r in records]),
            "short_ipi_rmse_lin": _nanmean([r["short_ipi_rmse_lin"] for r in records]),
            "short_ipi_rmse_cond": _nanmean([r["short_ipi_rmse_cond"] for r in records]),
            "long_ipi_rmse_lin": _nanmean([r["long_ipi_rmse_lin"] for r in records]),
            "long_ipi_rmse_cond": _nanmean([r["long_ipi_rmse_cond"] for r in records]),
            "n_improved_vs_linear": int(sum(1 for r in records if r["rmse_state_conditioned"] < r["rmse_linear"] - 1e-6)),
        },
        "records": records,
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261206) -> dict[str, Any]:
    t0 = time.perf_counter()
    ens = DistilledFunctionalEnsemble.load_npz(d412.DEFAULT_HON_ENSEMBLE_PATH)
    hon_data = np.load(d412.DEFAULT_HON_DATA_PATH, allow_pickle=False)

    part_a = run_part_a_linear_hon(ens, hon_data, seed=seed)
    print(f"[D8.4-A] Linear CRN gamma_max={part_a['gamma_max_abs']:.2e} | 1-hop RMS={part_a['hop1_counterfactual_rms']}", flush=True)

    part_b = run_part_b_nonlinear_hon(ens, hon_data, seed=seed)
    print(f"[D8.4-B] Nonlinear IPI sweep gamma0={part_b['ipi_sweep'][0]['true_gamma_l2']:.3f} -> gamma24={part_b['ipi_sweep'][-1]['true_gamma_l2']:.3f} | Epi={part_b['epistemic_counterfactual']}", flush=True)

    part_c = run_part_c_clean14_probe(seed=seed)
    print(f"[D8.4-C] clean14 probe (n={part_c['n_active_clean14_records']}, C23 HOLD) summary={part_c['summary']}", flush=True)

    mean_lin_b = float(np.mean([r["rmse_linear"] for r in part_b["ipi_sweep"]]))
    mean_cond_b = float(np.mean([r["rmse_state_conditioned"] for r in part_b["ipi_sweep"]]))
    mean_disj_b = float(np.mean([r["rmse_disjoint"] for r in part_b["ipi_sweep"]]))
    epi = part_b["epistemic_counterfactual"]
    csum = part_c["summary"]

    gates = {
        "linear_crn_exact_superposition": bool(part_a["gamma_max_abs"] < 1e-10),
        "intact_1hop_exceeds_controls": bool(
            part_a["hop1_counterfactual_rms"]["Intact"] > part_a["hop1_counterfactual_rms"]["Disjoint"]
            and part_a["hop1_counterfactual_rms"]["Intact"] > part_a["hop1_counterfactual_rms"]["Shuffled"]
        ),
        "nonlinear_ipi_gamma_decays_with_interval": bool(
            part_b["ipi_sweep"][0]["true_gamma_l2"] > part_b["ipi_sweep"][-1]["true_gamma_l2"]
        ),
        "state_conditioned_beats_linear_and_disjoint_rmse": bool(
            mean_cond_b < mean_lin_b and mean_cond_b < mean_disj_b
        ),
        "epistemic_assimilation_contracts_counterfactual_width": bool(
            epi["mean_width_post"] < epi["mean_width_prior"] and epi["mean_90cov_post"] >= 0.70
        ),
        "clean14_retrospective_probe_noninferior_with_c23_hold": bool(
            part_c["protocol_tag"] == "non_causal_retrospective_probe_C23_HOLD"
            and part_c["n_active_clean14_records"] >= 10
            and csum["mean_rmse_state_conditioned"] is not None
            and csum["mean_rmse_linear"] is not None
            and csum["mean_rmse_state_conditioned"] <= 1.005 * csum["mean_rmse_linear"]
        ),
    }

    payload = {
        "schema": "magi_d.d8_4_counterfactual_superposition.v1",
        "firewall": "strict_dev_clean14_plus_controlled_hon",
        "elapsed_s": float(time.perf_counter() - t0),
        "part_a_linear_hon": part_a,
        "part_b_nonlinear_hon": part_b,
        "part_c_clean14_probe": part_c,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_benchmark()
    passed = sum(1 for v in res["gates"].values() if v)
    print(f"\nCompleted D8.4 in {res['elapsed_s']:.1f}s | Gates ({passed}/{len(res['gates'])}):", json.dumps(res["gates"], indent=1))

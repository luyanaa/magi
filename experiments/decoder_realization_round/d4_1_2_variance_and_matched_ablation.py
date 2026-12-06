"""Consolidation Batch 1 (D4.1 + D4.2): Variance recovery & matched SharedGraph SVI ablation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
DRIVE_ROOT = REPO_ROOT.parent
GLOWING_REPO = DRIVE_ROOT / "glowing-journey"
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for p in (REPO_ROOT, ROUND_DIR, H6_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from decoder import (
    BayesianFunctionalGraphDecoder,
    DistilledFunctionalEnsemble,
    FunctionalGraphDecoder,
    FunctionalVarianceCalibrator,
    LowRankDynamicalResidual,
    OrthogonalStatefulDecoder,
    build_graph_controls,
    causal_lag_basis,
    distill_member_from_impulse_responses,
    epistemic_dynamical_observation_anova,
    estimate_positive_self_scale,
    load_anatomical_connectome,
    map_recording_connectome,
    map_recording_distilled_prior,
)
import d4_bayesian_distillation as d4b

DEFAULT_HON_ENSEMBLE_PATH = ROUND_DIR / "d4_1_hon_ensemble.npz"
DEFAULT_HON_DATA_PATH = ROUND_DIR / "d4_1_hon_nested_data.npz"
DEFAULT_D4_1_OUT = ROUND_DIR / "d4_1_results.json"
DEFAULT_D4_2_OUT = ROUND_DIR / "d4_2_results.json"
DEFAULT_OUT_PATH = ROUND_DIR / "d4_1_2_results.json"


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "magi_d.consolidation_d4_1_2.v1",
        "d4_1_arms": [
            "D4_v1_Baseline",
            "D4.1_MatchedTeacher_IsotropicDyn",
            "D4.1_MatchedTeacher_LowRankDyn",
            "D4.1_FullVarianceRecovered",
        ],
        "d4_1_lowrank_dyn_rank": 16,
        "d4_2_arms": [
            "D4.2_SharedOnly_Ref",
            "D4.2_Shared_Plus_ZeroSVI",
            "D4.2_Shared_Plus_IntactSVI",
            "D4.2_Shared_Plus_DisjointSVI",
            "D4.2_Shared_Plus_ShuffledSVI",
            "D4.2_Shared_Plus_SignFlipSVI",
        ],
        "seed": 20261206,
    }
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"spec": spec, "protocol_sha256": hashlib.sha256(raw).hexdigest()}


def run_teacher_hon_track(
    ens_path: Path = DEFAULT_HON_ENSEMBLE_PATH,
    data_path: Path = DEFAULT_HON_DATA_PATH,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Run in glowing-journey venv: distill matched H/on ensemble + 8x4 nested rollouts."""
    if str(GLOWING_REPO) not in sys.path:
        sys.path.insert(0, str(GLOWING_REPO))
    import d0_evoked_world as d0e
    from tools.audit_5fold_mechanisms import _extract_posterior_median_sample

    t0_start = time.perf_counter()
    connectome = load_anatomical_connectome()
    A_union = connectome.A_union
    A_disjoint = build_graph_controls(A_union, seed=seed)["Disjoint"]
    e_dst, e_src = np.nonzero(A_union)
    d_dst, d_src = np.nonzero(A_disjoint)
    N = len(connectome.neuron_names)
    out_deg = np.sum(A_union, axis=0)
    top_targets = np.argsort(out_deg)[::-1]

    prev_cwd = os.getcwd()
    os.chdir(GLOWING_REPO)
    try:
        hon = d0e._load_model(d4b.SEED42_HON_TGZ, d4b._find_tgz_member(d4b.SEED42_HON_TGZ))
        med_hon = _extract_posterior_median_sample(hon)
        M = 8
        train_draws = d4b._draw_posterior_samples(hon, n_draws=M, seed=seed + 11)

        T_win, dt, batch_sz = 24, 0.5, 50
        u_pulse = np.zeros(T_win, dtype=np.float64)
        u_pulse[2:6] = 2.0
        zero_stim_1 = np.zeros((1, T_win, N), dtype=np.float32)

        W_self_l, W_edge_l, W_disj_l, G_l, Gd_l = [], [], [], [], []
        all_m = list(train_draws) + [med_hon]
        print(f"[D4.1-teacher-hon] Probing 300 neurons x {len(all_m)} H/on teacher draws...", flush=True)
        for ps in all_m:
            y_zero = d4b._batched_svi_rollout(hon, ps, zero_stim_1, use_ssm_eps=False)[0]
            dy_all = np.zeros((N, T_win, N), dtype=np.float64)
            for s0 in range(0, N, batch_sz):
                s1 = min(N, s0 + batch_sz)
                sb = np.zeros((s1 - s0, T_win, N), dtype=np.float32)
                for lk, j in enumerate(range(s0, s1)):
                    sb[lk, 2:6, j] = 2.0
                yb = d4b._batched_svi_rollout(hon, ps, sb, use_ssm_eps=False)
                dy_all[s0:s1] = yb - y_zero[None, :, :]
            ws, we, wed, g, gd = distill_member_from_impulse_responses(
                dy_all, u_pulse, dt, A_union, A_disjoint, tau_bins_s=(0.5, 1.5, 3.5, 7.5), tau_ca_canon=1.0
            )
            W_self_l.append(ws)
            W_edge_l.append(we)
            W_disj_l.append(wed)
            G_l.append(g)
            Gd_l.append(gd)

        ensemble = DistilledFunctionalEnsemble(
            neuron_names=connectome.neuron_names,
            tau_bins_s=(0.5, 1.5, 3.5, 7.5),
            dt_distill=dt,
            tau_ca_canon=1.0,
            edge_dst=e_dst,
            edge_src=e_src,
            W_self_members=np.stack(W_self_l[:M], axis=0),
            W_edge_members=np.stack(W_edge_l[:M], axis=0),
            W_self_median=W_self_l[M],
            W_edge_median=W_edge_l[M],
            disjoint_dst=d_dst,
            disjoint_src=d_src,
            W_edge_disjoint_members=np.stack(W_disj_l[:M], axis=0),
            G_coupling_members=np.stack(G_l[:M], axis=0),
            G_coupling_disjoint_members=np.stack(Gd_l[:M], axis=0),
            metadata={"source_model": "seed42_heterogeneous_on", "seed": seed},
        )
        ensemble.save_npz(ens_path)

        # Held-out nested 8 (new theta draws) x 4 (ssm_eps) over 10 pulses (0..4 fit/cal, 5..9 test)
        held_draws = d4b._draw_posterior_samples(hon, n_draws=8, seed=seed + 7001)
        T_hon = 400
        stim_hon = np.zeros((T_hon, N), dtype=np.float32)
        hon_pulses: list[list[int]] = []
        for k in range(10):
            t0_p = 20 + k * 36
            tgt = int(top_targets[k])
            stim_hon[t0_p : t0_p + 4, tgt] = 2.0
            hon_pulses.append([tgt, t0_p])

        print("[D4.1-teacher-hon] Rolling out 8x4 held-out H/on nested trajectories...", flush=True)
        y_hon_det, _, _ = d0e._rollout(hon, stim_hon, held_draws, use_ssm_eps=False, seed=seed + 710)
        y_hon_zero, _, _ = d0e._rollout(hon, np.zeros_like(stim_hon), held_draws, use_ssm_eps=False, seed=seed + 711)
        y_hon_nested = np.empty((8, 4, T_hon, N), dtype=np.float64)
        for mi in range(8):
            for ki in range(4):
                yk, _, _ = d0e._rollout(hon, stim_hon, [held_draws[mi]], use_ssm_eps=True, seed=seed + 8000 + 10 * mi + ki)
                y_hon_nested[mi, ki] = yk[0]

        np.savez_compressed(
            data_path,
            stim_hon=stim_hon.astype(np.float32),
            hon_pulses=np.asarray(hon_pulses, dtype=np.int64),
            y_hon_det=y_hon_det.astype(np.float32),
            y_hon_zero=y_hon_zero.astype(np.float32),
            y_hon_nested=y_hon_nested.astype(np.float32),
        )
    finally:
        os.chdir(prev_cwd)

    el = float(time.perf_counter() - t0_start)
    print(f"[D4.1-teacher-hon] Done in {el:.1f}s", flush=True)
    return {"elapsed_s": el, "ens_path": str(ens_path), "data_path": str(data_path)}


def _mask_anova_and_metrics(
    pred_nested: np.ndarray,  # (M, K, T_win, N_ev_all)
    true_nested: np.ndarray,  # (M, K, T_win, N_ev_all)
    mask_2d: np.ndarray,      # (T_win, N_ev_all) bool
    obs_floor: float,
) -> dict[str, float]:
    """Compute epistemic / dynamical ANOVA variance recovery strictly over masked support entries."""
    M_p, K_p, T_w, C = pred_nested.shape
    M_t, K_t, _, _ = true_nested.shape
    m_flat = np.asarray(mask_2d, dtype=bool).reshape(-1)
    p_m = pred_nested.reshape(M_p, K_p, -1)[:, :, m_flat]
    t_m = true_nested.reshape(M_t, K_t, -1)[:, :, m_flat]

    if p_m.shape[2] == 0:
        return {"n_entries": 0}

    p_th = np.mean(p_m, axis=1)
    t_th = np.mean(t_m, axis=1)
    p_epi = float(np.mean(np.var(p_th, axis=0)))
    t_epi = float(np.mean(np.var(t_th, axis=0)))
    p_dyn = float(np.mean(np.var(p_m, axis=1)))
    t_dyn = float(np.mean(np.var(t_m, axis=1)))
    p_tot = float(np.mean(np.var(p_m, axis=(0, 1))))
    t_tot = float(np.mean(np.var(t_m, axis=(0, 1))))

    # Probabilistic calibration against all M_t*K_t true draws
    mu_p = np.mean(p_m, axis=(0, 1))
    var_p = np.var(p_m, axis=(0, 1)) + float(obs_floor)
    p_draws = p_m.reshape(M_p * K_p, -1)
    t_draws = t_m.reshape(M_t * K_t, -1)
    nll = float(np.mean(0.5 * (np.log(2.0 * np.pi * var_p[None, :]) + ((t_draws - mu_p[None, :]) ** 2) / var_p[None, :])))
    q05 = np.percentile(p_draws, 5.0, axis=0) - 1.645 * np.sqrt(obs_floor)
    q95 = np.percentile(p_draws, 95.0, axis=0) + 1.645 * np.sqrt(obs_floor)
    cov90 = float(np.mean((t_draws >= q05[None, :]) & (t_draws <= q95[None, :])))

    # Lag-1 ACF across masked (T_w, C_active) block
    def _acf1(arr4):
        m_ch = np.any(mask_2d, axis=0)
        sub = arr4[:, :, :, m_ch]
        vals = [float(d4b._lag_acf_vec(sub[mi, ki], max_lag=1)[0]) for mi in range(sub.shape[0]) for ki in range(sub.shape[1])]
        return float(np.mean(vals))

    return {
        "n_entries": int(np.count_nonzero(m_flat)),
        "true_epistemic_var": t_epi,
        "pred_epistemic_var": p_epi,
        "epistemic_var_ratio": float(p_epi / max(t_epi, 1e-12)),
        "true_dynamical_var": t_dyn,
        "pred_dynamical_var": p_dyn,
        "dynamical_var_ratio": float(p_dyn / max(t_dyn, 1e-12)),
        "true_total_mc_var": t_tot,
        "pred_total_mc_var": p_tot,
        "total_mc_var_ratio": float(p_tot / max(t_tot, 1e-12)),
        "anova_residual_abs": float(abs(p_tot - (p_epi + p_dyn))),
        "nll": nll,
        "cov90": cov90,
        "true_lag1_acf": _acf1(true_nested),
        "pred_lag1_acf": _acf1(pred_nested),
    }


def run_d4_1_track(
    hoff_ens_path: Path = d4b.DEFAULT_TEACHER_ENSEMBLE_PATH,
    sim_data_path: Path = d4b.DEFAULT_SIM_TEACHER_DATA_PATH,
    hon_ens_path: Path = DEFAULT_HON_ENSEMBLE_PATH,
    hon_data_path: Path = DEFAULT_HON_DATA_PATH,
    output_path: Path = DEFAULT_D4_1_OUT,
    seed: int = 20261206,
) -> dict[str, Any]:
    ens_off = DistilledFunctionalEnsemble.load_npz(hoff_ens_path)
    ens_on = DistilledFunctionalEnsemble.load_npz(hon_ens_path)
    hon_data = np.load(hon_data_path, allow_pickle=False)
    off_data = np.load(sim_data_path, allow_pickle=False)

    N = ens_on.n_neurons
    dt = float(ens_on.dt_distill)
    decay_canon = np.full(N, float(np.exp(-dt / ens_on.tau_ca_canon)), dtype=np.float64)
    A_intact = np.zeros((N, N), dtype=bool)
    A_intact[ens_on.edge_dst, ens_on.edge_src] = True
    np.fill_diagonal(A_intact, False)

    all_ones = np.ones(N, dtype=bool)
    prior_off = map_recording_distilled_prior(ens_off.neuron_names, all_ones, ens_off, control_mode="Intact", seed=seed)
    prior_on = map_recording_distilled_prior(ens_on.neuron_names, all_ones, ens_on, control_mode="Intact", seed=seed)
    u_dum = np.zeros((10, N), dtype=np.float64)

    dec_off = BayesianFunctionalGraphDecoder(self_prior_mode="svi_ensemble", lam_svi_grid=(float("inf"),)).fit(
        u_dum, u_dum, u_dum, u_dum, dt=dt, prior=prior_off, decay_per_channel=decay_canon, g_scale_override=1.0
    )
    dec_on = BayesianFunctionalGraphDecoder(self_prior_mode="svi_ensemble", lam_svi_grid=(float("inf"),)).fit(
        u_dum, u_dum, u_dum, u_dum, dt=dt, prior=prior_on, decay_per_channel=decay_canon, g_scale_override=1.0
    )

    # --- 1. H/on -> H/on Variance Decomposition & Recovery (train pulses 0..4 -> test pulses 5..9) ---
    stim_hon = np.asarray(hon_data["stim_hon"], dtype=np.float64)
    hon_pulses = [(int(r[0]), int(r[1])) for r in np.asarray(hon_data["hon_pulses"], dtype=np.int64)]
    y_hon_zero = np.asarray(hon_data["y_hon_zero"], dtype=np.float64)
    y_hon_det = np.asarray(hon_data["y_hon_det"], dtype=np.float64)
    y_hon_nested = np.asarray(hon_data["y_hon_nested"], dtype=np.float64)

    # Evoked response above deterministic resting trajectory + pulse-baseline-subtracted evoked isolation.
    dy_hon_det = y_hon_det - y_hon_zero
    dy_hon_nested = y_hon_nested - y_hon_zero[:, None, :, :]
    dyn_res_true = y_hon_nested - y_hon_det[:, None, :, :]

    # Also build pre-pulse [t0-4:t0] baseline-subtracted evoked tensor on held-out pulses 5..9
    # so we cleanly isolate synaptic/evoked variance vs spontaneous H/on random-walk drift!
    def _prepulse_subtract(arr4: np.ndarray) -> np.ndarray:
        out_p = arr4.copy()
        for _, t0_p in hon_pulses:
            b = np.mean(arr4[:, :, t0_p - 4 : t0_p, :], axis=2, keepdims=True)
            sl_p = slice(t0_p + 1, min(t0_p + 11, arr4.shape[2]))
            out_p[:, :, sl_p, :] = arr4[:, :, sl_p, :] - b
        return out_p

    dy_hon_pre_true = _prepulse_subtract(y_hon_nested)
    dy_hon_pre_det = _prepulse_subtract(y_hon_det[:, None, :, :])[:, 0, :, :]

    # Split at frame 198 (pulses 0..4 strictly train; pulses 5..9 strictly held-out test)
    split_t = 198
    pred_off_hon = dec_off.predict_delta_ensemble(stim_hon, dt=dt, decay_per_channel=decay_canon)  # (8, T, N)
    pred_on_hon = dec_on.predict_delta_ensemble(stim_hon, dt=dt, decay_per_channel=decay_canon)    # (8, T, N)

    # Build support masks (T, N) separately for direct_0hop, active_1hop, off_multihop
    direct_m = np.zeros((stim_hon.shape[0], N), dtype=bool)
    hop1_m = np.zeros((stim_hon.shape[0], N), dtype=bool)
    win_m = np.zeros((stim_hon.shape[0], N), dtype=bool)
    for tgt, t0 in hon_pulses:
        sl = slice(t0 + 1, min(t0 + 11, stim_hon.shape[0]))
        win_m[sl, :] = True
        direct_m[sl, tgt] = True
        nbrs = np.flatnonzero(A_intact[:, tgt])
        nbrs = nbrs[nbrs != tgt]
        if nbrs.size > 0:
            hop1_m[sl, nbrs] = True
    off_m = win_m & (~direct_m) & (~hop1_m)

    # Fit global isotropic AR(1) vs LowRankDynamicalResidual(rank=16) STRICTLY on train prefix [:split_t]
    dyn_tr = dyn_res_true[:, :, :split_t, :]
    dyn_phi_glob = float(np.clip(np.sum(dyn_tr[:, :, 1:, :] * dyn_tr[:, :, :-1, :]) / max(float(np.sum(dyn_tr[:, :, :-1, :] ** 2)), 1e-12), 0.0, 0.98))
    dyn_std_glob = float(np.std(dyn_tr[:, :, 1:, :] - dyn_phi_glob * dyn_tr[:, :, :-1, :]))

    rng_iso = np.random.default_rng(seed + 101)
    ar1_iso = np.zeros((8, 4, stim_hon.shape[0], N), dtype=np.float64)
    for t in range(1, stim_hon.shape[0]):
        ar1_iso[:, :, t, :] = dyn_phi_glob * ar1_iso[:, :, t - 1, :] + rng_iso.normal(0.0, dyn_std_glob, size=(8, 4, N))

    lr_dyn = LowRankDynamicalResidual(rank=16).fit(dyn_tr)
    ar1_lr = lr_dyn.sample(8, 4, stim_hon.shape[0], rng=np.random.default_rng(seed + 102))

    # Fit FunctionalVarianceCalibrator STRICTLY on train prefix [:split_t]
    cal_hon = FunctionalVarianceCalibrator().fit(
        pred_on_hon[:, :split_t, :],
        dy_hon_det[:, :split_t, :],
        stim_hon[:split_t],
        hop1_m[:split_t],
        dt=dt,
        direct_mask=direct_m[:split_t],
    )
    pred_on_cal = cal_hon.apply_ensemble(
        pred_on_hon, stim_hon, dt=dt, direct_and_1hop_mask=(direct_m | hop1_m)
    )

    # Evaluate ONLY on held-out test slice [split_t:]
    test_sl = slice(split_t, stim_hon.shape[0])
    true_te = dy_hon_nested[:, :, test_sl, :]
    obs_floor = 1e-4

    arms_hon = {
        "D4_v1_Baseline": pred_off_hon[:, None, test_sl, :] + ar1_iso[:, :, test_sl, :],
        "D4.1_MatchedTeacher_IsotropicDyn": pred_on_hon[:, None, test_sl, :] + ar1_iso[:, :, test_sl, :],
        "D4.1_MatchedTeacher_LowRankDyn": pred_on_hon[:, None, test_sl, :] + ar1_lr[:, :, test_sl, :],
        "D4.1_FullVarianceRecovered": pred_on_cal[:, None, test_sl, :] + ar1_lr[:, :, test_sl, :],
    }

    supports = {
        "active_1hop": hop1_m[test_sl],
        "direct_0hop": direct_m[test_sl],
        "off_multihop": off_m[test_sl],
        "full_300ch_evoked": win_m[test_sl],
    }
    hon_report: dict[str, Any] = {"c_epi_fitted": float(cal_hon.c_epi_), "by_support": {}, "prepulse_isolated_evoked": {}}
    for s_name, s_mask in supports.items():
        hon_report["by_support"][s_name] = {
            arm_k: _mask_anova_and_metrics(arm_arr, true_te, s_mask, obs_floor)
            for arm_k, arm_arr in arms_hon.items()
        }

    # Pre-pulse baseline-subtracted isolation (isolating pure evoked uncertainty from spontaneous H/on drift)
    cal_pre = FunctionalVarianceCalibrator().fit(
        pred_on_hon[:, :split_t, :],
        dy_hon_pre_det[:, :split_t, :],
        stim_hon[:split_t],
        hop1_m[:split_t],
        dt=dt,
        direct_mask=direct_m[:split_t],
    )
    pred_pre_cal = cal_pre.apply_ensemble(
        pred_on_hon, stim_hon, dt=dt, direct_and_1hop_mask=(direct_m | hop1_m)
    )
    lr_pre_dyn = LowRankDynamicalResidual(rank=16).fit(_prepulse_subtract(dyn_tr))
    ar1_pre_lr = _prepulse_subtract(lr_pre_dyn.sample(8, 4, stim_hon.shape[0], rng=np.random.default_rng(seed + 103)))
    true_pre_te = dy_hon_pre_true[:, :, test_sl, :]
    hon_report["prepulse_c_epi_fitted"] = float(cal_pre.c_epi_)
    for s_name, s_mask in supports.items():
        hon_report["prepulse_isolated_evoked"][s_name] = {
            "D4_v1_Baseline": _mask_anova_and_metrics(_prepulse_subtract(pred_off_hon[:, None, :, :] + ar1_iso)[:, :, test_sl, :], true_pre_te, s_mask, obs_floor),
            "D4.1_PrePulse_Recovered": _mask_anova_and_metrics((pred_pre_cal[:, None, :, :] + ar1_pre_lr)[:, :, test_sl, :], true_pre_te, s_mask, obs_floor),
        }

    # --- 2. H/off -> H/off support-stratified epistemic recovery check ---
    stim_uns = np.asarray(off_data["stim_uns"], dtype=np.float64)
    pulses_uns = [([int(r[1])] + ([int(r[2])] if int(r[2]) >= 0 else []), int(r[0])) for r in np.asarray(off_data["pulses_uns"], dtype=np.int64)]
    dy_uns_42 = np.asarray(off_data["y_uns_42"], dtype=np.float64) - np.asarray(off_data["y_uns_zero_42"], dtype=np.float64)
    dy_uns_43 = np.asarray(off_data["y_uns_43"], dtype=np.float64) - np.asarray(off_data["y_uns_zero_43"], dtype=np.float64)
    pred_uns_raw = dec_off.predict_delta_ensemble(stim_uns, dt=dt, decay_per_channel=decay_canon)

    # Build train split on first 8 pulses of unseen_and_superposition, evaluate on last 8 pulses (incl. 2-target superpositions)
    split_u = 280
    dm_u = np.zeros((stim_uns.shape[0], N), dtype=bool)
    hm_u = np.zeros((stim_uns.shape[0], N), dtype=bool)
    wm_u = np.zeros((stim_uns.shape[0], N), dtype=bool)
    for tgts, t0 in pulses_uns:
        sl = slice(t0 + 1, min(t0 + 11, stim_uns.shape[0]))
        wm_u[sl, :] = True
        t_bool = np.zeros(N, dtype=bool)
        for ti in tgts:
            if ti >= 0:
                t_bool[ti] = True
        dm_u[sl, t_bool] = True
        nbr_mask = np.any(A_intact[:, t_bool], axis=1) & (~t_bool)
        hm_u[sl, nbr_mask] = True
    om_u = wm_u & (~dm_u) & (~hm_u)

    cal_off = FunctionalVarianceCalibrator().fit(
        pred_uns_raw[:, :split_u, :], dy_uns_42[:, :split_u, :], stim_uns[:split_u], hm_u[:split_u], dt=dt, direct_mask=dm_u[:split_u]
    )
    pred_uns_cal = cal_off.apply_ensemble(pred_uns_raw, stim_uns, dt=dt, direct_and_1hop_mask=(dm_u | hm_u))

    sl_u = slice(split_u, stim_uns.shape[0])
    hoff_report: dict[str, Any] = {"c_epi_fitted": float(cal_off.c_epi_)}
    for grp_name, dy_true_g in (("seed42_heldout", dy_uns_42), ("seed43_cross_seed", dy_uns_43)):
        hoff_report[grp_name] = {}
        for s_name, s_mask in (("active_1hop", hm_u[sl_u]), ("off_multihop", om_u[sl_u]), ("full_300ch_evoked", wm_u[sl_u])):
            hoff_report[grp_name][s_name] = {
                "D4_v1_Raw": _mask_anova_and_metrics(pred_uns_raw[:, None, sl_u, :], dy_true_g[:, None, sl_u, :], s_mask, obs_floor),
                "D4.1_Calibrated": _mask_anova_and_metrics(pred_uns_cal[:, None, sl_u, :], dy_true_g[:, None, sl_u, :], s_mask, obs_floor),
            }

    payload = {
        "schema": "magi_d.consolidation_d4_1_results.v1",
        "hon_matched": hon_report,
        "hoff_matched": hoff_report,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_d4_2_track(
    ensemble_path: Path = d4b.DEFAULT_TEACHER_ENSEMBLE_PATH,
    fold0_map_path: Path = d4b.DEFAULT_FOLD0_MAP_PATH,
    output_path: Path = DEFAULT_D4_2_OUT,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Matched SharedGraph ablation across Zero / Intact / Disjoint / Shuffled / SignFlip SVI priors."""
    import h6_c15_long_cohort_batch1_card as h6_c15
    import d2_orthogonal_coupled_residual as d2
    import d3_functional_graph_decoder as d3b

    ens = DistilledFunctionalEnsemble.load_npz(ensemble_path)
    connectome = load_anatomical_connectome()
    fold0_map = json.loads(fold0_map_path.read_text(encoding="utf-8"))
    fold0_train_set = set(fold0_map["train_rec_ids"])

    cands = h6_c15.list_raw_randi_candidates(stratum="top26")
    records_out: list[dict[str, Any]] = []
    lam_grid = (0.0, 1.0, 5.0, 25.0, 100.0, 500.0, float("inf"))

    for idx, entry in enumerate(cands):
        rec = h6_c15.load_raw_randi_record_from_entry(entry, opto_mode="valid_pulse")
        fold_spec = h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
        p = d2._prepare_record(rec, fold_spec)
        fs, fe, cs, ce, ts, te = p["fit_start"], p["fit_end"], p["cal_start"], p["cal_end"], p["test_start"], p["test_end"]
        dt = float(p["dt"])
        u_seq, events = d3b._extract_randi_stimulus_matrix(rec, entry)
        lp = Path(entry["gcamp_path"]).with_name(f"{entry['sample_id']}_labels.txt")
        raw_labels = lp.read_text(encoding="utf-8").splitlines() if lp.is_file() else []
        A_gap_r, A_chem_r, A_intact_r, uniq_mask = map_recording_connectome(
            raw_labels, rec["kept_channel_mask"], connectome
        )

        eval_len = min(10, int(rec.get("H_step", 10)))
        test_events = [(j, st) for j, st in events if ts + 4 <= st and st + 1 + eval_len <= te]
        iso_events = [
            (j, st)
            for ie, (j, st) in enumerate(test_events)
            if all(ie == io or abs(st - st_o) >= 12 for io, (_, st_o) in enumerate(test_events))
        ]
        used_events = iso_events if len(iso_events) >= 2 else test_events
        if not used_events:
            continue

        dec_a = OrthogonalStatefulDecoder().fit(
            p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe],
            p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt,
        )
        base_fit, _ = dec_a.predict_mean_sequence(p["chart"], p["y_std"][fs:fe], p["x"][fs:fe], p["s"][fs:fe], p["o"][fs:fe], dt=dt)
        base_cal, _ = dec_a.predict_mean_sequence(
            p["chart"], p["y_std"][cs:ce], p["x"][cs:ce], p["s"][cs:ce], p["o"][cs:ce], dt=dt, s_prev_init=p["s"][cs - 1]
        )
        base_full = d3b._open_loop_pulse_base_predictions(
            dec_a, p["chart"], p["y_std"], p["x"], p["s"], p["o"], dt,
            used_events, test_start=ts, test_end=te, eval_len=eval_len,
        )
        res_fit = p["y_std"][fs:fe] - base_fit
        res_cal = p["y_std"][cs:ce] - base_cal
        decay_ch = dec_a.stateful.decay_per_channel_
        psi_fit = causal_lag_basis(u_seq[fs:fe], dt=dt)
        psi_cal = causal_lag_basis(u_seq[cs:ce], dt=dt, psi0=psi_fit[-1])
        obs_floor = float(np.mean(np.var(res_fit, axis=0))) + 1e-4

        priors = {
            cm: map_recording_distilled_prior(raw_labels, rec["kept_channel_mask"], ens, control_mode=cm, seed=seed + idx)
            for cm in ("Intact", "Disjoint", "Shuffled", "SignFlip")
        }
        d3_zero = FunctionalGraphDecoder(mode="zero_graph").fit(
            u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt, decay_per_channel=decay_ch
        )
        W_self_real = d3_zero.theta_self_shared_[None, :] + d3_zero.W_self_delta_
        stim_fit_mask = np.any(u_seq[fs:fe] != 0.0, axis=0)
        g_scale_rec = estimate_positive_self_scale(
            W_self_real, np.mean(priors["Intact"].W_self_members, axis=2), stim_fit_mask & uniq_mask
        )

        test_pulses_local = [([j], st - ts) for j, st in used_events]
        arms_res: dict[str, Any] = {}

        # 1. Pure D3-B SharedGraph reference
        fg_sh = FunctionalGraphDecoder(mode="shared_graph").fit(
            u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt,
            decay_per_channel=decay_ch, A_mask=A_intact_r, A_gap=A_gap_r, A_chem=A_chem_r,
        )
        d_sh = fg_sh.predict_delta(u_seq[ts:te], dt=dt, decay_per_channel=decay_ch, psi0=psi_cal[-1])
        arms_res["D4.2_SharedOnly_Ref"] = d4b._eval_ensemble_pulse_windows(
            (base_full[ts:te] + d_sh)[None, :, :], p["y_std"][ts:te][None, :, :], test_pulses_local, A_intact_r, obs_floor, eval_len=eval_len
        )

        # 2. Five strictly matched arms sharing EXACT D3-B SharedGraph(Intact) base & positive g_scale_rec
        sel_lam = {}
        for arm_k, pr, lg in [
            ("D4.2_Shared_Plus_ZeroSVI", priors["Intact"], (0.0,)),
            ("D4.2_Shared_Plus_IntactSVI", priors["Intact"], lam_grid),
            ("D4.2_Shared_Plus_DisjointSVI", priors["Disjoint"], lam_grid),
            ("D4.2_Shared_Plus_ShuffledSVI", priors["Shuffled"], lam_grid),
            ("D4.2_Shared_Plus_SignFlipSVI", priors["SignFlip"], lam_grid),
        ]:
            dec = BayesianFunctionalGraphDecoder(
                self_prior_mode="d3_ridge", lam_svi_grid=lg, include_shared_base=True
            ).fit(
                u_seq[fs:fe], res_fit, u_seq[cs:ce], res_cal, dt=dt, prior=pr,
                decay_per_channel=decay_ch, A_gap=A_gap_r, A_chem=A_chem_r, g_scale_override=g_scale_rec,
            )
            sel_lam[arm_k] = float(dec.lam_svi_) if np.isfinite(dec.lam_svi_) else -1.0
            de = dec.predict_delta_ensemble(u_seq[ts:te], dt=dt, decay_per_channel=decay_ch, psi0=psi_cal[-1])
            arms_res[arm_k] = d4b._eval_ensemble_pulse_windows(
                base_full[ts:te][None, :, :] + de,
                p["y_std"][ts:te][None, :, :],
                test_pulses_local,
                A_intact_r,
                obs_floor,
                eval_len=eval_len,
            )

        sid = str(entry["sample_id"])
        records_out.append(
            {
                "record_id": str(rec["record_id"]),
                "sample_id": sid,
                "in_fold0_train": bool(sid in fold0_train_set),
                "selected_lam_svi": sel_lam,
                "arms": arms_res,
            }
        )
        print(
            f"[D4.2] sid={sid:3s} ShOnly={arms_res['D4.2_SharedOnly_Ref']['hop1_mse']:.4f} "
            f"Zero={arms_res['D4.2_Shared_Plus_ZeroSVI']['hop1_mse']:.4f} "
            f"Int={arms_res['D4.2_Shared_Plus_IntactSVI']['hop1_mse']:.4f} "
            f"Disj={arms_res['D4.2_Shared_Plus_DisjointSVI']['hop1_mse']:.4f} "
            f"Shuf={arms_res['D4.2_Shared_Plus_ShuffledSVI']['hop1_mse']:.4f}",
            flush=True,
        )

    def _agg(sub: list[dict[str, Any]], b_seed: int) -> dict[str, Any]:
        keys = list(sub[0]["arms"].keys())
        sum_d = {}
        for k in keys:
            sum_d[k] = {
                mk: float(np.mean([r["arms"][k][mk] for r in sub if r["arms"][k][mk] is not None]))
                for mk in ("hop1_mse", "hop1_kernel_corr", "hop1_nll", "hop1_es", "direct_mse")
            }
        # Paired deltas and 2000-sample bootstrap 95% CIs of Intact - baseline
        rng_b = np.random.default_rng(b_seed)
        paired = {}
        for ref in ("D4.2_SharedOnly_Ref", "D4.2_Shared_Plus_ZeroSVI", "D4.2_Shared_Plus_DisjointSVI", "D4.2_Shared_Plus_ShuffledSVI", "D4.2_Shared_Plus_SignFlipSVI"):
            diffs = np.array([r["arms"]["D4.2_Shared_Plus_IntactSVI"]["hop1_mse"] - r["arms"][ref]["hop1_mse"] for r in sub], dtype=np.float64)
            es_diffs = np.array([r["arms"]["D4.2_Shared_Plus_IntactSVI"]["hop1_es"] - r["arms"][ref]["hop1_es"] for r in sub], dtype=np.float64)
            idx_b = rng_b.integers(0, len(diffs), size=(2000, len(diffs)))
            bm = np.mean(diffs[idx_b], axis=1)
            paired[ref] = {
                "hop1_mse_mean_diff": float(np.mean(diffs)),
                "hop1_mse_ci95_lo": float(np.percentile(bm, 2.5)),
                "hop1_mse_ci95_hi": float(np.percentile(bm, 97.5)),
                "wins_lt0": int(np.sum(diffs < -1e-12)),
                "ties": int(np.sum(np.abs(diffs) <= 1e-12)),
                "n": int(len(diffs)),
                "hop1_es_mean_diff": float(np.mean(es_diffs)),
            }
        return {"n_records": len(sub), "summary": sum_d, "paired_intact_minus_ref": paired}

    payload = {
        "schema": "magi_d.consolidation_d4_2_results.v1",
        "all_26": _agg(records_out, seed + 1),
        "conservative_unseen_subset": _agg([r for r in records_out if not r["in_fold0_train"]], seed + 2),
        "potentially_seen_subset": _agg([r for r in records_out if r["in_fold0_train"]], seed + 3),
        "records": records_out,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def merge_and_save(
    d4_1_path: Path = DEFAULT_D4_1_OUT,
    d4_2_path: Path = DEFAULT_D4_2_OUT,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    proto = frozen_protocol_descriptor()
    r1 = json.loads(d4_1_path.read_text(encoding="utf-8"))
    r2 = json.loads(d4_2_path.read_text(encoding="utf-8"))
    payload = {"schema": "magi_d.consolidation_d4_1_2_results.v1", "protocol": proto, "d4_1": r1, "d4_2": r2}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Consolidation Batch 1 D4.1 + D4.2.")
    parser.add_argument("--track", choices=("teacher_hon", "d4_1", "d4_2", "merge"), required=True)
    args = parser.parse_args()
    if args.track == "teacher_hon":
        print(json.dumps(run_teacher_hon_track(), indent=1))
    elif args.track == "d4_1":
        res = run_d4_1_track()
        print("\n=== D4.1 H/on -> H/on (active_1hop / full_300ch_evoked) ===")
        for sp in ("active_1hop", "off_multihop", "full_300ch_evoked"):
            print(" --", sp)
            for arm, v in res["hon_matched"]["by_support"][sp].items():
                print(
                    f"   {arm:34s} epiR={v['epistemic_var_ratio']:.4f} dynR={v['dynamical_var_ratio']:.4f} "
                    f"totR={v['total_mc_var_ratio']:.4f} nll={v['nll']:.4f} cov90={v['cov90']:.4f} acf1={v['pred_lag1_acf']:.4f}(t={v['true_lag1_acf']:.4f})"
                )
    elif args.track == "d4_2":
        res = run_d4_2_track()
        print("\n=== D4.2 ALL_26 MATCHED SHAREDGRAPH ABLATION ===")
        for arm, v in res["all_26"]["summary"].items():
            print(f"  {arm:30s} hop1MSE={v['hop1_mse']:.5f} h1Corr={v['hop1_kernel_corr']:.4f} ES={v['hop1_es']:.4f}")
        print("Paired Intact - Ref:", json.dumps(res["all_26"]["paired_intact_minus_ref"], indent=1))
    else:
        res = merge_and_save()
        print("Merged D4.1 + D4.2 into", DEFAULT_OUT_PATH)


if __name__ == "__main__":
    main()

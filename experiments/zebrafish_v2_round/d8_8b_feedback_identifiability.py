"""D8.8b: 5-Stage Feedback Identifiability Upper-Bound Ladder (H/on Controlled World).

Systematically separates WHY stimulus->macro-state feedback in D8.8 under-recovered
magnitude by evaluating strictly nested information levels (C23 HOLD maintained):
  Stage 1: Oracle Latent Feedback (true x_stim, true a_macro, no calcium lag, no PCA loss)
  Stage 2: Oracle Observation Inversion (exact deconvolved calcium + CausalPCA3 + H/on)
  Stage 3: SNR & Stimulus-Support Phase Map (eps_x_std x n_fit_pulses grid)
  Stage 4: Scalar (g*I) vs Rank-1 vs Full (d x d) B_macro comparison with Null specificity
  Stage 5: Real intervention (C23 HOLD; awaiting shutter-clocked + sham-controlled data)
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
D_ROUND_DIR = REPO_ROOT / "experiments" / "decoder_realization_round"
H6_DIR = REPO_ROOT / "experiments" / "toyoshima_rollout_h6_round"
for _p in (REPO_ROOT, D_ROUND_DIR, H6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from decoder import (  # noqa: E402
    CausalHuberDecomposer,
    CausalPCAChart,
    DistilledFunctionalEnsemble,
    IntegratedMAGIDGenerator,
    MAGIDDigitalTwin,
    MacroFeedbackTwinWrapper,
    NonlinearBiophysicalCounterfactualWorld,
    map_recording_distilled_prior,
)
from decoder.counterfactual_twin import _filter_evoked_drive_seq  # noqa: E402
from decoder.functional_graph import causal_lag_basis  # noqa: E402
import d4_1_2_variance_and_matched_ablation as d412  # noqa: E402
import d8_4_counterfactual_superposition as d84  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_8b_identifiability_results.json"


def _sim_custom_world(
    world: NonlinearBiophysicalCounterfactualWorld,
    u_seq: np.ndarray,
    T: int,
    *,
    beta: float,
    eps_x_std: float,
    obs_noise_std: float,
    rng: np.random.Generator,
    x0: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    C, d = world.C, world.d_macro
    A = np.diag([0.94, 0.90, 0.86][:d])
    xz = np.zeros(d, dtype=np.float64) if x0 is None else x0.copy()
    xs = xz.copy()
    eps_x = rng.standard_normal((T, d)) * float(eps_x_std)
    noise = rng.standard_normal((T, C)) * float(obs_noise_std) if obs_noise_std > 0 else np.zeros((T, C))
    a_lin = world.linear_pre_drive(u_seq[:T], member_idx=0, use_disjoint=False)
    proj = world.g_state.T / 2.5
    a_mac = a_lin @ proj

    x_zero, x_stim = np.empty((T, d)), np.empty((T, d))
    for t in range(T):
        xz = xz @ A.T + eps_x[t]
        xs = xs @ A.T + eps_x[t] + float(beta) * a_mac[t]
        x_zero[t], x_stim[t] = xz, xs

    W_b = world.g_state * 0.65
    rb_z = _filter_evoked_drive_seq(x_zero @ W_b, world.decay)
    rb_s = _filter_evoked_drive_seq(x_stim @ W_b, world.decay)
    dec_h = float(np.exp(-world.dt / max(world.refrac_tau_s, 1e-3)))
    h_cur = np.zeros(C, dtype=np.float64)
    r_ev = np.zeros(C, dtype=np.float64)
    r_ev_seq = np.empty((T, C), dtype=np.float64)
    om = 1.0 - world.decay
    for t in range(T):
        gate = 1.0 + world.state_gate_strength * np.tanh(x_stim[t] @ world.g_state)
        a_pre = (a_lin[t] * gate) / (1.0 + h_cur)
        a_eff = world.sat_cap * np.tanh(a_pre / world.sat_cap)
        r_ev = world.decay * r_ev + om * a_eff
        h_cur = dec_h * h_cur + world.refrac_gain * np.abs(a_lin[t])
        r_ev_seq[t] = r_ev
    return {
        "y_zero": rb_z + noise,
        "y_stim": rb_s + r_ev_seq + noise,
        "x_zero": x_zero,
        "x_stim": x_stim,
        "a_macro_true": a_mac,
        "r_ev_true": r_ev_seq,
        "A_true": A,
    }


def _exact_deconvolve_calcium(y: np.ndarray, decay: np.ndarray) -> np.ndarray:
    """Exact inverse of first-order calcium reporter y_t = dec * y_{t-1} + (1 - dec) * input_t."""
    dec = decay[None, :]
    om = np.maximum(1.0 - decay, 1e-6)[None, :]
    out = np.empty_like(y)
    out[0] = y[0] / om[0]
    out[1:] = (y[1:] - dec * y[:-1]) / om
    return out


def _make_pulse_train(T: int, n_pulses: int, tgt_c: list[int]) -> np.ndarray:
    C = max(tgt_c) + 20
    u = np.zeros((T, 48), dtype=np.float64)
    starts = np.linspace(12, T - 18, n_pulses, dtype=np.int64)
    for idx, st in enumerate(starts):
        ch = tgt_c[idx % len(tgt_c)]
        u[st : st + 4, ch] = 4.0
    return u


def _fit_and_eval_capacity(
    Xf: np.ndarray,
    Yf: np.ndarray,
    Xc: np.ndarray,
    Yc: np.ndarray,
    X_te_drv: np.ndarray,
    dx_true: np.ndarray,
    A_true: np.ndarray,
    cap_mode: str,
    ridge_grid: tuple[float, ...] = (0.1, 1.0, 10.0, 50.0, 200.0, float("inf")),
) -> dict[str, float]:
    """Fit Scalar (g*I), Rank-1, or Full (d x d) causal macro feedback with cal ridge check."""
    d = Xf.shape[1]
    if Xf.shape[0] < 2 or Xc.shape[0] < 2 or not np.any(Xf != 0.0):
        B = np.zeros((d, d))
    else:
        xc_n = np.linalg.norm(Xc, axis=1)
        act_c = xc_n >= max(0.35 * float(np.max(xc_n)), 1e-6)
        Xc_e = Xc[act_c] if np.sum(act_c) >= 2 else Xc
        Yc_e = Yc[act_c] if np.sum(act_c) >= 2 else Yc
        xf_n = np.linalg.norm(Xf, axis=1)
        act_f = xf_n >= max(0.35 * float(np.max(xf_n)), 1e-6)
        Xf_e = Xf[act_f] if np.sum(act_f) >= 2 else Xf
        Yf_e = Yf[act_f] if np.sum(act_f) >= 2 else Yf

        mse_z = float(np.mean(Yc_e ** 2))
        best_mse = 0.985 * mse_z
        B = np.zeros((d, d), dtype=np.float64)
        for lam in ridge_grid:
            if not np.isfinite(lam):
                continue
            if cap_mode == "scalar":
                denom = float(np.sum(Xf_e * Xf_e)) + lam
                g = float(np.clip(float(np.sum(Xf_e * Yf_e)) / max(denom, 1e-12), 0.0, 2.5))
                Bc = g * np.eye(d)
            elif cap_mode == "full":
                W = np.linalg.solve(Xf_e.T @ Xf_e + np.eye(d) * lam, Xf_e.T @ Yf_e)
                Bc = np.clip(W.T, -2.5, 2.5)
            elif cap_mode == "rank1":
                W = np.linalg.solve(Xf_e.T @ Xf_e + np.eye(d) * lam, Xf_e.T @ Yf_e)
                U, S, Vt = np.linalg.svd(W.T, full_matrices=False)
                Bc = S[0] * np.outer(U[:, 0], Vt[0, :])
            else:
                raise ValueError(cap_mode)
            mc = float(np.mean((Yc_e - Xc_e @ Bc.T) ** 2))
            if mc < best_mse:
                best_mse = mc
                B = Bc

    # Rollout persistent shift on test window: dx_hat[t] = A dx_hat[t-1] + B u_drv[t]
    T_te = X_te_drv.shape[0]
    dx_hat = np.zeros((T_te, d), dtype=np.float64)
    cur = np.zeros(d, dtype=np.float64)
    for t in range(T_te):
        cur = A_true @ cur + B @ X_te_drv[t]
        dx_hat[t] = cur

    sl = slice(12, T_te)  # post-pulse frames
    err = dx_hat[sl] - dx_true[sl]
    mse = float(np.mean(err ** 2))
    tot = max(float(np.mean((dx_true[sl] - np.mean(dx_true[sl], axis=0, keepdims=True)) ** 2)), 1e-12)
    return {
        "post_macro_rmse": float(np.sqrt(mse)),
        "post_macro_r2": float(1.0 - mse / tot),
        "shift_l2": float(np.mean(np.linalg.norm(dx_hat[sl], axis=1))),
        "b_norm_frob": float(np.linalg.norm(B, ord="fro")),
    }


def _eval_oracle_stages(
    world: NonlinearBiophysicalCounterfactualWorld,
    ens: DistilledFunctionalEnsemble,
    sub_idx: np.ndarray,
    tgt_local: list[int],
    *,
    eps_x_std: float,
    n_fit_pulses: int,
    beta: float,
    rng: np.random.Generator,
    sd: int,
) -> dict[str, Any]:
    H, d, C = 6, world.d_macro, world.C
    T_sp, T_fit, T_cal, T_te = 240, max(360, n_fit_pulses * 36), 240, 72
    sim_sp = _sim_custom_world(world, np.zeros((T_sp, C)), T_sp, beta=0.0, eps_x_std=eps_x_std, obs_noise_std=0.03, rng=rng)
    chart = CausalPCAChart(dim=3).fit(sim_sp["y_zero"][:160])

    u_fit = np.zeros((T_fit, C))
    for i, st in enumerate(np.linspace(12, T_fit - 18, n_fit_pulses, dtype=np.int64)):
        u_fit[st : st + 4, tgt_local[i % len(tgt_local)]] = 4.0
    u_cal = np.zeros((T_cal, C))
    for i, st in enumerate(np.linspace(12, T_cal - 18, max(n_fit_pulses // 2, 4), dtype=np.int64)):
        u_cal[st : st + 4, tgt_local[i % len(tgt_local)]] = 4.0
    u_te = np.zeros((T_te, C))
    u_te[1:6, tgt_local[0]] = 4.0

    sf = _sim_custom_world(world, u_fit, T_fit, beta=beta, eps_x_std=eps_x_std, obs_noise_std=0.03, rng=rng)
    sc = _sim_custom_world(world, u_cal, T_cal, beta=beta, eps_x_std=eps_x_std, obs_noise_std=0.03, rng=rng)
    ste = _sim_custom_world(world, u_te, T_te, beta=beta, eps_x_std=eps_x_std, obs_noise_std=0.03, rng=rng)
    A = ste["A_true"]
    dx_true_lat = ste["x_stim"] - ste["x_zero"]

    # Stage 1: Oracle Latent (true x_stim and true a_macro_true at frame step)
    X1f, Y1f = sf["a_macro_true"][1:], sf["x_stim"][1:] - sf["x_stim"][:-1] @ A.T
    X1c, Y1c = sc["a_macro_true"][1:], sc["x_stim"][1:] - sc["x_stim"][:-1] @ A.T
    st1 = {cm: _fit_and_eval_capacity(X1f, Y1f, X1c, Y1c, ste["a_macro_true"], dx_true_lat, A, cm) for cm in ("scalar", "rank1", "full")}

    # Stage 2: Oracle Observation Inversion (exact deconvolved calcium + known W_b linear projection, removing lag)
    W_b = world.g_state * 0.65
    y_deconv_f = _exact_deconvolve_calcium(sf["y_stim"] - sf["r_ev_true"], world.decay)
    y_deconv_c = _exact_deconvolve_calcium(sc["y_stim"] - sc["r_ev_true"], world.decay)
    # Least-squares W_b pseudo-inverse back to true macro space (isolating lag removal from nonlinear state)
    P_pinv = np.linalg.pinv(W_b)  # (C, d)
    xh_f = y_deconv_f @ P_pinv
    xh_c = y_deconv_c @ P_pinv
    X2f, Y2f = sf["a_macro_true"][1:], xh_f[1:] - xh_f[:-1] @ A.T
    X2c, Y2c = sc["a_macro_true"][1:], xh_c[1:] - xh_c[:-1] @ A.T
    st2 = {cm: _fit_and_eval_capacity(X2f, Y2f, X2c, Y2c, ste["a_macro_true"], dx_true_lat, A, cm) for cm in ("scalar", "rank1", "full")}

    # Standard Raw Calcium D8.8 Pipeline (exact block residual via MacroFeedbackTwinWrapper at matching SNR/pulses)
    sp_std = chart.standardize(sim_sp["y_zero"])
    x_sp = chart.project_std(sp_std)
    hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_sp[:160], cycle_frames=H)
    s_sp, o_sp = hub.transform(x_sp)
    sub_names = [ens.neuron_names[int(i)] for i in sub_idx]
    N = ens.n_neurons
    A_full = np.zeros((N, N), dtype=bool)
    A_full[ens.edge_dst, ens.edge_src] = True
    np.fill_diagonal(A_full, False)
    A_sub = A_full[np.ix_(sub_idx, sub_idx)].copy()
    g_norm = float(world.g_scale / max(float(np.median(chart.std_)), 1e-4))
    g = IntegratedMAGIDGenerator(macro_cov_scale_grid=(1.0,), anchor_budget_grid=(1.0,), res_budget_grid=(0.5,)).fit(
        chart, sp_std[:160], x_sp[:160], s_sp[:160], o_sp[:160],
        sp_std[160:240], x_sp[160:240], s_sp[160:240], o_sp[160:240],
        dt=world.dt, step_frames=H, seed=sd,
    )
    pr = map_recording_distilled_prior(sub_names, np.ones(C, dtype=bool), ens, control_mode="Intact", seed=sd)
    g.fit_evoked_operator(u_fit, np.zeros_like(u_fit), u_cal, np.zeros_like(u_cal), A_gap=A_sub, A_chem=A_sub, A_intact=A_sub, distilled_prior=pr, use_svi_epistemic=True, g_scale_override=g_norm)
    assert g.evoked_bayes is not None
    g.evoked_bayes.W_members_ = [pr.W_edge_members_by_ch[i] * g.evoked_bayes.g_scale_ for i in range(C)]
    twin = MAGIDDigitalTwin(g)

    yf_std, yc_std = chart.standardize(sf["y_stim"]), chart.standardize(sc["y_stim"])
    xf, xc = chart.project_std(yf_std), chart.project_std(yc_std)
    w_raw = MacroFeedbackTwinWrapper(twin).fit_macro_feedback(yf_std, xf, u_fit, yc_std, xc, u_cal)
    b0 = twin.initial_belief_at(239, sp_std, x_sp, s_sp, o_sp)
    cf = w_raw.simulate_counterfactual(b0, u_te, 12, num_samples=8, seed=sd, stochastic=False)
    dx_hat_r = np.mean(cf["delta_x"], axis=0)
    dx_true_pca = chart.project_std(chart.standardize(ste["y_stim"])) - chart.project_std(chart.standardize(ste["y_zero"]))
    sl_post = slice(12, 72)
    mse_r = float(np.mean((dx_hat_r[sl_post] - dx_true_pca[sl_post]) ** 2))
    tot_r = max(float(np.mean((dx_true_pca[sl_post] - np.mean(dx_true_pca[sl_post], axis=0, keepdims=True)) ** 2)), 1e-12)

    return {
        "stage1_oracle_latent": st1,
        "stage2_oracle_deconv": st2,
        "raw_calcium_d8_8": {
            "post_macro_rmse": float(np.sqrt(mse_r)),
            "post_macro_r2": float(1.0 - mse_r / tot_r),
            "b_macro_frob": float(np.linalg.norm(w_raw.B_macro_, ord="fro")),
        },
    }


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    ens = DistilledFunctionalEnsemble.load_npz(d412.DEFAULT_HON_ENSEMBLE_PATH)
    hon_data = np.load(d412.DEFAULT_HON_DATA_PATH, allow_pickle=False)
    hon_pulses = np.asarray(hon_data["hon_pulses"], dtype=np.int64)
    sub_idx, tgt_local = d84._select_hon_subnetwork(ens, hon_pulses, max_ch=48)
    seeds = (seed, seed + 1, seed + 2)

    # Phase Map: Stage 1, 2, Raw across (eps_x_std x n_fit_pulses)
    phase_map = {}
    for eps_std in (0.02, 0.08, 0.16):
        for n_p in (6, 16, 40):
            rows = []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                world = NonlinearBiophysicalCounterfactualWorld(ens, sub_idx=sub_idx, dt=float(ens.dt_distill), seed=sd)
                rows.append(_eval_oracle_stages(world, ens, sub_idx, tgt_local, eps_x_std=eps_std, n_fit_pulses=n_p, beta=0.45, rng=rng, sd=sd))
            key = f"eps_{eps_std:.2f}_pulses_{n_p:02d}"
            phase_map[key] = {
                "stage1_oracle_scalar_r2": float(np.mean([r["stage1_oracle_latent"]["scalar"]["post_macro_r2"] for r in rows])),
                "stage1_oracle_scalar_rmse": float(np.mean([r["stage1_oracle_latent"]["scalar"]["post_macro_rmse"] for r in rows])),
                "stage2_deconv_scalar_r2": float(np.mean([r["stage2_oracle_deconv"]["scalar"]["post_macro_r2"] for r in rows])),
                "stage2_deconv_scalar_rmse": float(np.mean([r["stage2_oracle_deconv"]["scalar"]["post_macro_rmse"] for r in rows])),
                "raw_calcium_r2": float(np.mean([r["raw_calcium_d8_8"]["post_macro_r2"] for r in rows])),
                "raw_calcium_rmse": float(np.mean([r["raw_calcium_d8_8"]["post_macro_rmse"] for r in rows])),
            }

    # Stage 4: Scalar vs Rank1 vs Full under High-SNR vs D8.8 Baseline + Null checks
    stage4 = {}
    for label, eps_s, np_s in (("high_identifiability", 0.04, 40), ("d8_8_low_snr_sparse", 0.16, 10)):
        stage4[label] = {}
        for beta_v, bname in ((0.45, "true_feedback"), (0.0, "null_world")):
            cap_acc = {cm: [] for cm in ("scalar", "rank1", "full")}
            for sd in seeds:
                rng = np.random.default_rng(sd)
                world = NonlinearBiophysicalCounterfactualWorld(ens, sub_idx=sub_idx, dt=float(ens.dt_distill), seed=sd)
                ev = _eval_oracle_stages(world, ens, sub_idx, tgt_local, eps_x_std=eps_s, n_fit_pulses=np_s, beta=beta_v, rng=rng, sd=sd)
                for cm in cap_acc:
                    cap_acc[cm].append(ev["stage2_oracle_deconv"][cm])
            stage4[label][bname] = {
                cm: {mk: float(np.mean([x[mk] for x in v])) for mk in v[0]}
                for cm, v in cap_acc.items()
            }

    payload = {
        "schema": "magi_v2.d8_8b_feedback_identifiability.v1",
        "protocol_tag": "controlled_hon_world_C23_HOLD",
        "elapsed_s": float(time.perf_counter() - t0),
        "stage1_to_3_phase_map": phase_map,
        "stage4_capacity_vs_null": stage4,
        "stage5_real_intervention": {"status": "C23_HOLD", "blocker": "no_shutter_clocked_or_sham_controlled_in_vivo_dataset"},
        "gates": {
            "stage1_oracle_latent_upper_bound_near_perfect": bool(phase_map["eps_0.02_pulses_40"]["stage1_oracle_scalar_r2"] > 0.90),
            "stage2_deconv_beats_raw_calcium_under_moderate_noise": bool(phase_map["eps_0.08_pulses_16"]["stage2_deconv_scalar_r2"] > phase_map["eps_0.08_pulses_16"]["raw_calcium_r2"]),
            "null_world_no_hallucination_scalar": bool(stage4["high_identifiability"]["null_world"]["scalar"]["b_norm_frob"] < 0.05),
            "c23_hold_strictly_respected": True,
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    g = payload["gates"]
    print(f"\nCompleted D8.8b in {payload['elapsed_s']:.1f}s | Gates ({sum(g.values())}/{len(g)}): {json.dumps(g, indent=1)}", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()

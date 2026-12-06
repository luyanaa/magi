"""D8.8: Controlled H/on Intervention -> Macroscopic State Transition Feedback Benchmark (C23 HOLD).

Tests whether counterfactual stimulation alters *subsequent autonomous macroscopic state
transitions* beyond direct calcium reporter decay, comparing `DecoderOnly` (`B_macro == 0`),
`MacroFeedback (Intact)`, and `MacroFeedback (Disjoint)` in both a coupled macro-feedback
world (beta=0.35) and a null decoder-only world (beta=0.0).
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
    MacroFeedbackTwinWrapper,
    NonlinearBiophysicalCounterfactualWorld,
    map_recording_distilled_prior,
)
import d4_1_2_variance_and_matched_ablation as d412  # noqa: E402
import d8_4_counterfactual_superposition as d84  # noqa: E402

DEFAULT_OUT_PATH = ROUND_DIR / "d8_8_intervention_feedback_results.json"


def _build_sparse_pulses(T_len: int, starts: list[int], target_ch: int, amp: float = 4.0, width: int = 5) -> np.ndarray:
    u = np.zeros((int(T_len), 48), dtype=np.float64)
    for st in starts:
        if st + width <= T_len:
            u[st : st + width, target_ch] = float(amp)
    return u


def _evaluate_world(
    ens: DistilledFunctionalEnsemble,
    sub_idx: np.ndarray,
    tgt_local: list[int],
    beta_true: float,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    C_sub = int(sub_idx.size)
    sub_names = [ens.neuron_names[int(i)] for i in sub_idx]
    N = ens.n_neurons
    A_full = np.zeros((N, N), dtype=bool)
    A_full[ens.edge_dst, ens.edge_src] = True
    np.fill_diagonal(A_full, False)
    A_sub = A_full[np.ix_(sub_idx, sub_idx)].copy()
    np.fill_diagonal(A_sub, False)

    rows = []
    max_zero_stim_diff = 0.0
    max_dec_only_latent_shift = 0.0

    for sd in seeds:
        rng = np.random.default_rng(sd)
        world = NonlinearBiophysicalCounterfactualWorld(ens, sub_idx=sub_idx, dt=float(ens.dt_distill), seed=sd)
        dt = world.dt
        H = 6

        # 1. Spontaneous baseline segment to fit PCA chart + autonomous twin backbone
        T_sp = 240
        sim_sp = world.simulate_macro_coupled(
            np.zeros((T_sp, C_sub), dtype=np.float64), T_sp, beta_macro_feedback=0.0, obs_noise_std=0.03, rng=rng,
        )
        y_sp = sim_sp["y_zero"]
        chart = CausalPCAChart(dim=3).fit(y_sp[:160])
        y_sp_std = chart.standardize(y_sp)
        x_sp = chart.project_std(y_sp_std)
        hub = CausalHuberDecomposer(tau_cycles=1.0, clip_sigma=1.5).fit(x_sp[:160], cycle_frames=H)
        s_sp, o_sp = hub.transform(x_sp)

        # 2. Causal fit & cal coupled pulse streams
        T_fit, T_cal = 420, 240
        t0_c = tgt_local[0]
        t1_c = tgt_local[1] if len(tgt_local) > 1 else tgt_local[0]
        u_fit = _build_sparse_pulses(T_fit, [18, 72, 132, 192, 252, 312, 372], t0_c) + _build_sparse_pulses(T_fit, [42, 162, 282], t1_c)
        u_cal = _build_sparse_pulses(T_cal, [18, 78, 138, 198], t0_c) + _build_sparse_pulses(T_cal, [48, 168], t1_c)
        sim_fit = world.simulate_macro_coupled(u_fit, T_fit, beta_macro_feedback=beta_true, obs_noise_std=0.03, rng=rng)
        sim_cal = world.simulate_macro_coupled(u_cal, T_cal, beta_macro_feedback=beta_true, obs_noise_std=0.03, rng=rng)

        yf_std = chart.standardize(sim_fit["y_stim"])
        yc_std = chart.standardize(sim_cal["y_stim"])
        xf = chart.project_std(yf_std)
        xc = chart.project_std(yc_std)

        g_norm = float(world.g_scale / max(float(np.median(chart.std_)), 1e-4))

        def _fit_twin(ctrl_mode: str) -> MAGIDDigitalTwin:
            g = IntegratedMAGIDGenerator(
                macro_cov_scale_grid=(1.0,), anchor_budget_grid=(1.0,), res_budget_grid=(0.5,),
            ).fit(
                chart, y_sp_std[:160], x_sp[:160], s_sp[:160], o_sp[:160],
                y_sp_std[160:240], x_sp[160:240], s_sp[160:240], o_sp[160:240],
                dt=dt, step_frames=H, seed=sd,
            )
            pr = map_recording_distilled_prior(sub_names, np.ones(C_sub, dtype=bool), ens, control_mode=ctrl_mode, seed=sd)
            g.fit_evoked_operator(
                u_fit, np.zeros_like(u_fit), u_cal, np.zeros_like(u_cal),
                A_gap=A_sub, A_chem=A_sub, A_intact=A_sub,
                distilled_prior=pr, use_svi_epistemic=True, g_scale_override=g_norm,
            )
            assert g.evoked_bayes is not None
            g.evoked_bayes.W_members_ = [pr.W_edge_members_by_ch[i] * g.evoked_bayes.g_scale_ for i in range(C_sub)]
            return MAGIDDigitalTwin(g)

        twin_int = _fit_twin("Intact")
        twin_disj = _fit_twin("Disjoint")

        w_dec = MacroFeedbackTwinWrapper(twin_int)  # B_macro_ = 0
        w_int = MacroFeedbackTwinWrapper(twin_int).fit_macro_feedback(yf_std, xf, u_fit, yc_std, xc, u_cal)
        w_disj = MacroFeedbackTwinWrapper(twin_disj).fit_macro_feedback(yf_std, xf, u_fit, yc_std, xc, u_cal)

        # 3. Evaluate single-pulse test counterfactual over 12 blocks (72 frames=36s), post-pulse blocks +2..+11, late blocks +8..+11
        n_te_blocks = 12
        T_test = n_te_blocks * H
        u_te = np.zeros((T_test, C_sub), dtype=np.float64)
        u_te[1:6, t0_c] = 4.0
        sim_te = world.simulate_macro_coupled(u_te, T_test, x0=np.array([0.4, -0.2, 0.1]), beta_macro_feedback=beta_true, obs_noise_std=0.0, rng=rng)
        yz_std = chart.standardize(sim_te["y_zero"])
        ys_std = chart.standardize(sim_te["y_stim"])
        dx_true = chart.project_std(ys_std) - chart.project_std(yz_std)  # (T_test, 3)

        # Initial causal belief anchored on spontaneous prefix end
        b0 = twin_int.initial_belief_at(239, y_sp_std, x_sp, s_sp, o_sp)
        b0_d = twin_disj.initial_belief_at(239, y_sp_std, x_sp, s_sp, o_sp)

        cf0 = w_int.simulate_counterfactual(b0, np.zeros_like(u_te), n_te_blocks, num_samples=8, seed=sd, stochastic=False)
        max_zero_stim_diff = max(max_zero_stim_diff, float(np.max(np.abs(cf0["delta_y"]))))

        cf_dec = w_dec.simulate_counterfactual(b0, u_te, n_te_blocks, num_samples=8, seed=sd, stochastic=False)
        cf_int = w_int.simulate_counterfactual(b0, u_te, n_te_blocks, num_samples=8, seed=sd, stochastic=False)
        cf_disj = w_disj.simulate_counterfactual(b0_d, u_te, n_te_blocks, num_samples=8, seed=sd, stochastic=False)
        max_dec_only_latent_shift = max(max_dec_only_latent_shift, float(np.max(np.abs(cf_dec["delta_latent_x"]))))

        post_sl = slice(2 * H, n_te_blocks * H)  # blocks +2..+11
        late_sl = slice(9 * H, n_te_blocks * H)  # blocks +9..+11 (t=54..72 frames, reporter < 5% peak)
        r_ev_peak = max(float(np.max(np.abs(sim_te["r_evoked"]))), 1e-8)
        late_rep_ratio = float(np.max(np.abs(sim_te["r_evoked"][late_sl]))) / r_ev_peak

        def _score_cf(cf: dict[str, Any]) -> dict[str, float]:
            dx_hat = np.mean(cf["delta_x"], axis=0)
            err_post = dx_hat[post_sl] - dx_true[post_sl]
            mse_post = float(np.mean(err_post ** 2))
            tot_post = max(float(np.mean((dx_true[post_sl] - np.mean(dx_true[post_sl], axis=0, keepdims=True)) ** 2)), 1e-12)
            dy_hat = np.mean(cf["delta_y"], axis=0)
            dy_true = ys_std - yz_std
            y_rmse = float(np.sqrt(np.mean((dy_hat[post_sl] - dy_true[post_sl]) ** 2)))
            return {
                "post_macro_rmse": float(np.sqrt(mse_post)),
                "post_macro_r2": float(1.0 - mse_post / tot_post),
                "post_macro_shift_l2": float(np.mean(np.linalg.norm(dx_hat[post_sl], axis=1))),
                "post_full_y_rmse": y_rmse,
            }

        rows.append({
            "true_post_macro_l2": float(np.mean(np.linalg.norm(dx_true[post_sl], axis=1))),
            "true_late_macro_l2": float(np.mean(np.linalg.norm(dx_true[late_sl], axis=1))),
            "late_reporter_peak_ratio": late_rep_ratio,
            "DecoderOnly": _score_cf(cf_dec),
            "MacroFeedback_Intact": _score_cf(cf_int),
            "MacroFeedback_Disjoint": _score_cf(cf_disj),
        })

    agg = {
        "true_post_macro_l2": float(np.mean([r["true_post_macro_l2"] for r in rows])),
        "true_late_macro_l2": float(np.mean([r["true_late_macro_l2"] for r in rows])),
        "late_reporter_peak_ratio": float(np.mean([r["late_reporter_peak_ratio"] for r in rows])),
        "max_zero_stim_diff": max_zero_stim_diff,
        "max_dec_only_latent_shift": max_dec_only_latent_shift,
        "arms": {
            aname: {
                mk: float(np.mean([r[aname][mk] for r in rows]))
                for mk in ("post_macro_rmse", "post_macro_r2", "post_macro_shift_l2", "post_full_y_rmse")
            }
            for aname in ("DecoderOnly", "MacroFeedback_Intact", "MacroFeedback_Disjoint")
        },
    }
    return agg


def run_benchmark(output_path: Path = DEFAULT_OUT_PATH, seed: int = 20261207) -> dict[str, Any]:
    t0 = time.perf_counter()
    ens = DistilledFunctionalEnsemble.load_npz(d412.DEFAULT_HON_ENSEMBLE_PATH)
    hon_data = np.load(d412.DEFAULT_HON_DATA_PATH, allow_pickle=False)
    hon_pulses = np.asarray(hon_data["hon_pulses"], dtype=np.int64)
    sub_idx, tgt_local = d84._select_hon_subnetwork(ens, hon_pulses, max_ch=48)

    seeds = (seed, seed + 1, seed + 2, seed + 3)
    part_a = _evaluate_world(ens, sub_idx, tgt_local, beta_true=0.45, seeds=seeds)
    part_b = _evaluate_world(ens, sub_idx, tgt_local, beta_true=0.0, seeds=seeds)

    a_arms = part_a["arms"]
    b_arms = part_b["arms"]
    print(
        f"[D8.8-Feedback beta=0.45] DecOnly RMSE={a_arms['DecoderOnly']['post_macro_rmse']:.3f} R2={a_arms['DecoderOnly']['post_macro_r2']:.2f} | "
        f"Intact RMSE={a_arms['MacroFeedback_Intact']['post_macro_rmse']:.3f} R2={a_arms['MacroFeedback_Intact']['post_macro_r2']:.2f} | "
        f"Disjoint RMSE={a_arms['MacroFeedback_Disjoint']['post_macro_rmse']:.3f}",
        flush=True,
    )
    print(
        f"[D8.8-Null beta=0.0]      DecOnly RMSE={b_arms['DecoderOnly']['post_macro_rmse']:.4f} | "
        f"Intact RMSE={b_arms['MacroFeedback_Intact']['post_macro_rmse']:.4f} shift_l2={b_arms['MacroFeedback_Intact']['post_macro_shift_l2']:.4f}",
        flush=True,
    )

    gates = {
        "zero_stimulus_bit_exact_invariance": bool(
            part_a["max_zero_stim_diff"] == 0.0 and part_b["max_zero_stim_diff"] == 0.0
        ),
        "decoder_only_zero_persistent_macro_shift": bool(
            part_a["max_dec_only_latent_shift"] < 1e-12
        ),
        "macro_feedback_recovers_persistent_transition_intact": bool(
            a_arms["MacroFeedback_Intact"]["post_macro_rmse"] <= 0.65 * a_arms["DecoderOnly"]["post_macro_rmse"]
            and a_arms["MacroFeedback_Intact"]["post_macro_r2"] > 0.50
        ),
        "intact_connectome_beats_disjoint_feedback": bool(
            a_arms["MacroFeedback_Intact"]["post_macro_rmse"] < a_arms["MacroFeedback_Disjoint"]["post_macro_rmse"]
            and a_arms["MacroFeedback_Intact"]["post_macro_r2"] > a_arms["MacroFeedback_Disjoint"]["post_macro_r2"]
        ),
        "null_world_specificity_no_hallucinated_feedback": bool(
            b_arms["MacroFeedback_Intact"]["post_macro_rmse"] <= 1.02 * b_arms["DecoderOnly"]["post_macro_rmse"]
            and b_arms["MacroFeedback_Intact"]["post_macro_shift_l2"] < 0.08
        ),
        "post_stimulus_persistence_exceeds_reporter_decay": bool(
            part_a["true_late_macro_l2"] > 0.15 and part_a["late_reporter_peak_ratio"] < 0.05
        ),
    }

    payload = {
        "schema": "magi_d.d8_8_intervention_state_feedback.v1",
        "protocol_tag": "controlled_hon_world_C23_HOLD",
        "elapsed_s": float(time.perf_counter() - t0),
        "part_a_macro_feedback_world": part_a,
        "part_b_null_decoder_world": part_b,
        "gates": gates,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nCompleted D8.8 in {payload['elapsed_s']:.1f}s | Gates ({sum(gates.values())}/{len(gates)}): {json.dumps(gates, indent=1)}")
    return payload


if __name__ == "__main__":
    run_benchmark()

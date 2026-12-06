"""Minimal Control Ablation C8: Zero-Noise Deterministic Blend vs Original Stochastic Blend under Frozen C4/C5 Operators.

Zero retraining, zero hyperparameter tuning, and zero NLL forced onto deterministic zero-noise forecasts.
Compares:
  - C8_Det_Raw / C8_Det_Huber / C8_Det_Gated_Blend (Q = 0, q_o = 0)
  - C8_Sto_Gated_Mean_k1 & C8_Sto_Gated_Mean_c6k (particle mean with process & anchor noise turned on)
against frozen strong original-space references on identical common_test_origins:
  - Arm1_C1, Arm3_C1, C5_VAR2_h29_orig (reconstructed to x_t), Arm4_fullY_lagXZ_Ridge, Arm4_fullY_lagY_Ridge.
Reporting unit: per animal (2, 4, 5, 6, 7) and per task (fold 1, fold 2); primary window W_46, stress check W_68.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c5_ito_consistent_state_card as h6_c5
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_late_path_replication_card as h6_late

DEFAULT_C8_RESULTS = ROUND_DIR / "c8_zero_noise_blend_results.json"
WINDOWS = h6_late.WINDOWS


def rollout_deterministic_macro_ode(
    *,
    sde: h6_c4.ControlledSDE,
    state_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    steps: int,
    eval_dim: int = 3,
    origin_chunk_size: int = 128,
    dtype: torch.dtype = torch.float32,
) -> np.ndarray:
    """Propagate strictly zero-noise deterministic ODE mean via ControlledSDE.drift_fn matching rollout_macro_controlled_sde_particles."""
    n_orig = int(origins.size)
    drv_steps = np.stack(
        [
            h6_core.b1_pipeline.driver_features(u_nom, origins + j * h6_core.H, h6_core.H, first_frame, half_period)
            for j in range(steps)
        ],
        axis=0,
    )
    ode_mean = np.empty((n_orig, steps * int(eval_dim)), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n_orig, max(1, int(origin_chunk_size))):
            end = min(n_orig, start + max(1, int(origin_chunk_size)))
            orig_c = origins[start:end]
            s_ode = torch.as_tensor(state_all[orig_c], dtype=dtype)
            s_prev = torch.as_tensor(state_all[orig_c - h6_core.H], dtype=dtype)
            ode_c = torch.empty((end - start, steps, int(eval_dim)), dtype=dtype)
            for step_j in range(steps):
                drv_j = torch.as_tensor(drv_steps[step_j, start:end], dtype=dtype)
                ctrl = torch.cat((s_prev, drv_j), dim=-1)
                s_next = s_ode + sde.contract.dt * sde.drift_fn(s_ode, ctrl)
                s_prev = s_ode
                s_ode = s_next
                ode_c[:, step_j, :] = s_ode[:, : int(eval_dim)]
            ode_mean[start:end] = ode_c.reshape(end - start, steps * int(eval_dim)).cpu().numpy().astype(np.float64)
    return ode_mean


def score_deterministic_windows(
    *,
    pred_24: np.ndarray,
    tgt_24: np.ndarray,
    cids: np.ndarray,
    cycle_range: Sequence[int],
    win_names: Sequence[str] = ("W_46", "W_68"),
) -> dict[str, Any]:
    """Exact cycle-equal mean error decomposition (trace_S_E = trace_D_mean + trace_centered) with zero NLL/calibration overlay."""
    c_start, c_stop = int(cycle_range[0]), int(cycle_range[1])
    out: dict[str, Any] = {}
    for w in win_names:
        s0, s1 = WINDOWS[w]
        err = tgt_24[:, s0:s1] - pred_24[:, s0:s1]
        per_c: dict[str, Any] = {}
        se_l, dm_l, cen_l = [], [], []
        for c in range(c_start, c_stop):
            mask = cids == c
            ec = err[mask]
            mu_e = np.mean(ec, axis=0)
            cen_e = ec - mu_e[None, :]
            dm = float(np.sum(mu_e * mu_e))
            ce = float(np.mean(np.sum(cen_e * cen_e, axis=1)))
            se = float(np.mean(np.sum(ec * ec, axis=1)))
            per_c[str(c)] = {
                "origin_count": int(np.sum(mask)),
                "trace_S_E": se,
                "trace_D_mean": dm,
                "trace_centered": ce,
            }
            se_l.append(se)
            dm_l.append(dm)
            cen_l.append(ce)
        out[w] = {
            "cycle_equal_summary": {
                "trace_S_E": float(np.mean(se_l)),
                "trace_D_mean": float(np.mean(dm_l)),
                "trace_centered": float(np.mean(cen_l)),
            },
            "per_cycle": per_c,
        }
    return out


def _paired_det_diff(cand_win: Mapping[str, Any], base_win: Mapping[str, Any], cycle_keys: Sequence[str]) -> dict[str, Any]:
    d_se, d_dm, d_ce = [], [], []
    per_c = {}
    for c in cycle_keys:
        rc = cand_win["per_cycle"][c]
        rb = base_win["per_cycle"][c]
        rc_me = rc["mean_error"] if "mean_error" in rc else rc
        rb_me = rb["mean_error"] if "mean_error" in rb else rb
        v_se = float(rc_me["trace_S_E"]) - float(rb_me["trace_S_E"])
        v_dm = float(rc_me["trace_D_mean"]) - float(rb_me["trace_D_mean"])
        v_ce = float(rc_me["trace_centered"]) - float(rb_me["trace_centered"])
        per_c[c] = {"delta_trace_S_E": v_se, "delta_trace_D_mean": v_dm, "delta_trace_centered": v_ce}
        d_se.append(v_se)
        d_dm.append(v_dm)
        d_ce.append(v_ce)
    return {
        "cycle_equal_delta_trace_S_E": float(np.mean(d_se)),
        "cycle_equal_delta_trace_D_mean": float(np.mean(d_dm)),
        "cycle_equal_delta_trace_centered": float(np.mean(d_ce)),
        "se_neg_cycles": int(sum(v < 0.0 for v in d_se)),
        "valid_cycles": int(len(cycle_keys)),
        "per_cycle": per_c,
    }


def _extract_saved_win_det(win_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize saved window dicts (windows / windows_c1) to score_deterministic_windows schema for paired diffs."""
    sm = win_dict["cycle_equal_summary"]
    me = sm["mean_error"]
    per_c = {}
    for c, cv in win_dict["per_cycle"].items():
        cme = cv["mean_error"]
        per_c[c] = {
            "origin_count": int(cv["origin_count"]),
            "trace_S_E": float(cme["trace_S_E"]),
            "trace_D_mean": float(cme["trace_D_mean"]),
            "trace_centered": float(cme["trace_centered"]),
        }
    return {
        "cycle_equal_summary": {
            "trace_S_E": float(me["trace_S_E"]),
            "trace_D_mean": float(me["trace_D_mean"]),
            "trace_centered": float(me["trace_centered"]),
        },
        "per_cycle": per_c,
    }


def evaluate_c8_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c4_task: Mapping[str, Any],
    c5_task: Mapping[str, Any],
    c6_task: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    """Run zero-noise vs stochastic blend ablation under completely frozen C4/C5 parameters and C6 inner-selected alpha."""
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + h6_core.H

    with np.load(h6_core.ROOT / c4_task["operator_archive"]["path"], allow_pickle=False) as z4_f:
        z4 = {k: z4_f[k] for k in z4_f.files}
    with np.load(h6_core.ROOT / c5_task["operator_archive"]["path"], allow_pickle=False) as z5_f:
        z5 = {k: z5_f[k] for k in z5_f.files}

    fs = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    fin_fit_rng = list(fs["final"]["fit_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    chart_fin = h6_core.b1_core.PCAChart(z5["pca_mean"], z5["pca_scale"], z5["pca_components"], z5["pca_eigenvalues"], int(rec["channels"]))
    x_fin = chart_fin.transform(y)
    fin_fit_slice = slice(int(edges[0]), int(edges[fin_fit_rng[1]]))
    huber_fin = h6_c5.compute_causal_huber_decomposition(x_fin, fin_fit_slice, cycle_frames)
    s_fin, o_fin = huber_fin["s"], huber_fin["o"]

    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    test_origins = z5["common_test_origins"]
    test_cids = z5["common_test_cycle_ids"]
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)

    _, cov_o24 = h6_c5.fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"], orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_late.STRESS_STEPS,
    )

    c4_op = h6_c6._load_c4_semi_from_npz(z4)
    c5_op = h6_c6._load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29")
    alpha_3d = float(c6_task["inner_selection"]["alpha_3d"])
    kappa_c6 = float(c6_task["original_space_arms"]["C6_Gated_SlowFast_Ito"]["config"]["kappa"])

    # 1) Frozen deterministic ODE trajectories (Q = 0, q_o = 0)
    sde_raw_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
        rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    sde_hub_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c5_op["A"], B_lin=c5_op["B"], G_lin=c5_op["G"], b_lin=c5_op["b"],
        rbf_model=c5_op["rbf"], diff_model=c5_op["diff"], Q_1step=c5_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    det_raw = rollout_deterministic_macro_ode(
        sde=sde_raw_k1, state_all=x_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
        steps=h6_late.STRESS_STEPS,
    )
    det_s_hub = rollout_deterministic_macro_ode(
        sde=sde_hub_k1, state_all=s_fin, u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period,
        steps=h6_late.STRESS_STEPS,
    )
    det_o_hub = h6_c5.predict_coupled_huber_paths(
        o0=o_fin[test_origins], s0=s_fin[test_origins], s_traj=det_s_hub, thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        steps=h6_late.STRESS_STEPS,
    )
    det_hub = det_s_hub + det_o_hub
    det_blend = (1.0 - alpha_3d) * det_raw + alpha_3d * det_hub

    arms: dict[str, Any] = {
        "C8_Det_Raw": score_deterministic_windows(pred_24=det_raw, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C8_Det_Huber": score_deterministic_windows(pred_24=det_hub, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C8_Det_Gated_Blend": score_deterministic_windows(pred_24=det_blend, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
    }

    # 2) Frozen stochastic particle means at kappa=1.0 and C6-calibrated kappa (exact paired antithetic propagation)
    sto_streams: dict[str, np.ndarray] = {}
    for arm_tag, kap_val in (("C8_Sto_Gated_Mean_k1", 1.0), ("C8_Sto_Gated_Mean_c6k", kappa_c6)):
        sde_r, _ = h6_c4.build_macro_controlled_sde(
            A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
            rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=kap_val,
        )
        sde_h, _ = h6_c4.build_macro_controlled_sde(
            A_lin=c5_op["A"], B_lin=c5_op["B"], G_lin=c5_op["G"], b_lin=c5_op["b"],
            rbf_model=c5_op["rbf"], diff_model=c5_op["diff"], Q_1step=c5_op["Q_1step"], dt=1.0, kappa=kap_val,
        )
        # Use exact seed naming matching C6_Gated_SlowFast_Ito for kappa_c6 reproducibility check
        mtag = "C6_Gated_SlowFast_Ito" if arm_tag == "C8_Sto_Gated_Mean_c6k" else "C7_gated"
        roll = h6_c6._correlated_blend_rollout(
            sde_raw=sde_r, x_fin=x_fin, sde_hub=sde_h, hub_state_arr=s_fin, o0=o_fin[test_origins], s0=s_fin[test_origins],
            thr=huber_fin["thr"], alpha_hub=huber_fin["alpha"], cov_o_full=cov_o24, kappa_blend=kap_val, alpha_blend=alpha_3d,
            u_nom=u_nom, origins=test_origins, first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
            draws_per_block=h6_c6.MACRO_ANTI_DRAWS, record_id=record_id, fold=fold, model_tag=mtag, seed_stream="tst", antithetic=True,
        )
        # Verify internal ode_mean matches standalone deterministic blend identically
        assert np.max(np.abs(roll["ode_mean"] - det_blend)) <= 1e-6
        sto_mean = np.mean(np.asarray(roll["pooled"], dtype=np.float64), axis=1)
        sto_streams[arm_tag] = sto_mean
        arms[arm_tag] = score_deterministic_windows(pred_24=sto_mean, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng)
        del roll
        gc.collect()

    # Check exact agreement between C8_Sto_Gated_Mean_c6k and saved C6_Gated_SlowFast_Ito SE
    c6_saved_se = float(c6_task["original_space_arms"]["C6_Gated_SlowFast_Ito"]["windows_c1"]["W_46"]["cycle_equal_summary"]["mean_error"]["trace_S_E"])
    sto_recomputed_se = float(arms["C8_Sto_Gated_Mean_c6k"]["W_46"]["cycle_equal_summary"]["trace_S_E"])

    # 3) Strong frozen reference arms on identical common_test_origins
    refs: dict[str, Any] = {
        "Arm1_C1": {w: _extract_saved_win_det(c1_task["arms_C1"]["Arm1_state_h"]["windows"][w]) for w in ("W_46", "W_68")},
        "Arm3_C1": {w: _extract_saved_win_det(c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"][w]) for w in ("W_46", "W_68")},
        "C5_VAR2_h29_orig": {w: _extract_saved_win_det(c5_task["part_b_models"]["VAR2_h29"]["reconstructed_original_space"]["windows_c1"][w]) for w in ("W_46", "W_68")},
        "Arm4_fullY_lagXZ_Ridge": {"W_46": _extract_saved_win_det(prev_task["arms"]["Arm4_direct_W46"]["Arm4_fullY_lagXZ_Ridge"]["W_46"])},
        "Arm4_fullY_lagY_Ridge": {"W_46": _extract_saved_win_det(prev_task["arms"]["Arm4_direct_W46"]["Arm4_fullY_lagY_Ridge"]["W_46"])},
    }

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    contrasts: dict[str, Any] = {"W_46": {}, "W_68": {}}
    for w in ("W_46", "W_68"):
        det_w = arms["C8_Det_Gated_Blend"][w]
        for sto_name in ("C8_Sto_Gated_Mean_k1", "C8_Sto_Gated_Mean_c6k"):
            contrasts[w][f"{sto_name}__minus__C8_Det_Gated_Blend"] = _paired_det_diff(arms[sto_name][w], det_w, cycle_keys)
            # Direct RMS difference between stochastic particle mean and deterministic trajectory
            s0, s1 = WINDOWS[w]
            contrasts[w][f"{sto_name}_mean_l2_rms_to_Det"] = float(np.sqrt(np.mean(np.sum((sto_streams[sto_name][:, s0:s1] - det_blend[:, s0:s1]) ** 2, axis=1))))
        for ref_name in ("Arm1_C1", "Arm3_C1", "C5_VAR2_h29_orig"):
            contrasts[w][f"C8_Det_Gated_Blend__minus__{ref_name}"] = _paired_det_diff(det_w, refs[ref_name][w], cycle_keys)
            contrasts[w][f"C8_Sto_Gated_Mean_c6k__minus__{ref_name}"] = _paired_det_diff(arms["C8_Sto_Gated_Mean_c6k"][w], refs[ref_name][w], cycle_keys)
        if w == "W_46":
            for dir_name in ("Arm4_fullY_lagXZ_Ridge", "Arm4_fullY_lagY_Ridge"):
                contrasts[w][f"C8_Det_Gated_Blend__minus__{dir_name}"] = _paired_det_diff(det_w, refs[dir_name][w], cycle_keys)
                contrasts[w][f"C8_Sto_Gated_Mean_c6k__minus__{dir_name}"] = _paired_det_diff(arms["C8_Sto_Gated_Mean_c6k"][w], refs[dir_name][w], cycle_keys)

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": fin_tst_rng,
        "frozen_alpha_3d": alpha_3d,
        "frozen_kappa_c6": kappa_c6,
        "repro_check_abs_diff_vs_saved_c6_SE": abs(sto_recomputed_se - c6_saved_se),
        "arms": arms,
        "strong_references": refs,
        "contrasts": contrasts,
    }


def _per_animal_summary(tasks: Mapping[str, Any]) -> dict[str, Any]:
    animals = sorted({t["record_id"] for t in tasks.values()})
    out: dict[str, Any] = {}
    for rid in animals:
        r_keys = sorted(k for k, v in tasks.items() if v["record_id"] == rid)
        role = tasks[r_keys[0]]["cohort_role"]
        def _win_table(win: str, klist: Sequence[str]) -> dict[str, Any]:
            det_se = float(np.mean([tasks[k]["arms"]["C8_Det_Gated_Blend"][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            sto_k1_se = float(np.mean([tasks[k]["arms"]["C8_Sto_Gated_Mean_k1"][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            sto_c6_se = float(np.mean([tasks[k]["arms"]["C8_Sto_Gated_Mean_c6k"][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            row: dict[str, Any] = {
                "alpha_3d_list": [float(tasks[k]["frozen_alpha_3d"]) for k in klist],
                "det_SE": det_se,
                "sto_k1_SE": sto_k1_se,
                "sto_c6k_SE": sto_c6_se,
                "sto_c6k_minus_det_SE": float(np.mean([tasks[k]["contrasts"][win]["C8_Sto_Gated_Mean_c6k__minus__C8_Det_Gated_Blend"]["cycle_equal_delta_trace_S_E"] for k in klist])),
                "sto_k1_minus_det_SE": float(np.mean([tasks[k]["contrasts"][win]["C8_Sto_Gated_Mean_k1__minus__C8_Det_Gated_Blend"]["cycle_equal_delta_trace_S_E"] for k in klist])),
                "det_minus_Arm1_SE": float(np.mean([tasks[k]["contrasts"][win]["C8_Det_Gated_Blend__minus__Arm1_C1"]["cycle_equal_delta_trace_S_E"] for k in klist])),
                "det_minus_Arm3_SE": float(np.mean([tasks[k]["contrasts"][win]["C8_Det_Gated_Blend__minus__Arm3_C1"]["cycle_equal_delta_trace_S_E"] for k in klist])),
                "det_minus_VAR2_rec_SE": float(np.mean([tasks[k]["contrasts"][win]["C8_Det_Gated_Blend__minus__C5_VAR2_h29_orig"]["cycle_equal_delta_trace_S_E"] for k in klist])),
            }
            if win == "W_46":
                row["det_minus_fullY_lagXZ_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C8_Det_Gated_Blend__minus__Arm4_fullY_lagXZ_Ridge"]["cycle_equal_delta_trace_S_E"] for k in klist]))
                row["det_minus_fullY_lagY_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C8_Det_Gated_Blend__minus__Arm4_fullY_lagY_Ridge"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            return row
        f2 = [f"{rid}_fold_2"] if f"{rid}_fold_2" in tasks else []
        out[rid] = {
            "cohort_role": role,
            "W_46_fold_mean": _win_table("W_46", r_keys),
            "W_46_fold_2": _win_table("W_46", f2) if f2 else None,
            "W_68_fold_mean": _win_table("W_68", r_keys),
        }
    return out


def run_c8_zero_noise_blend(output_path: Path = DEFAULT_C8_RESULTS) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c1_results = h6_core.strict_json_load(h6_c2.DEFAULT_C1_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C8] Running {key}...", flush=True)
            tasks[key] = evaluate_c8_task(
                rec=rec, b1_proto=b1_proto, prev_task=prev_results["tasks"][key], c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key], c5_task=c5_results["tasks"][key], c6_task=c6_results["tasks"][key], fold=fold,
            )
            gc.collect()
        del rec
        gc.collect()

    max_repro_diff = float(max(t["repro_check_abs_diff_vs_saved_c6_SE"] for t in tasks.values()))
    payload = {
        "schema": "omp.toyoshima.rollout_h6_c8_zero_noise_blend.v1",
        "status": "ok",
        "proposition": "Does the gated slow-fast prediction gain require stochastic diffusion propagation, or are frozen deterministic drift + Huber slow-fast decomposition already sufficient?",
        "max_repro_abs_diff_vs_saved_c6_SE": max_repro_diff,
        "per_animal_summary": _per_animal_summary(tasks),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = run_c8_zero_noise_blend()
    print(f"repro_max_abs_diff_vs_saved_c6_SE = {p['max_repro_abs_diff_vs_saved_c6_SE']:.3e}")
    print("=== Per-Animal W_46 (fold mean) ===")
    for rid, row in p["per_animal_summary"].items():
        w = row["W_46_fold_mean"]
        print(
            f"  Animal {rid} ({row['cohort_role']:23s}, alpha={w['alpha_3d_list']}): "
            f"Det={w['det_SE']:.4f}, Sto_c6={w['sto_c6k_SE']:.4f} ({w['sto_c6k_minus_det_SE']:+.4f}), "
            f"Sto_k1={w['sto_k1_SE']:.4f} ({w['sto_k1_minus_det_SE']:+.4f}) | "
            f"dA1={w['det_minus_Arm1_SE']:+.4f}, dA3={w['det_minus_Arm3_SE']:+.4f}, "
            f"dVAR2={w['det_minus_VAR2_rec_SE']:+.4f}, dfullY_Y={w['det_minus_fullY_lagY_SE']:+.4f}"
        )


if __name__ == "__main__":
    main()

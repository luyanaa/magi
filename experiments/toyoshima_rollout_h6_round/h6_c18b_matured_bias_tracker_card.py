"""C18b: Strictly causal matured-error online bias trackers (6H W46 & 1H total-x) on frozen C17 Linear_PlainEWMA."""
from __future__ import annotations

import argparse
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_core
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_c17_linear_slow_fast_card as h6_c17
import h6_c18_anchor_observer_card as h6_c18


OUTPUT_DIR = ROUND_DIR / "c18b_fold2_results"
INDEX_PATH = OUTPUT_DIR / "c18b_matured_bias_tracker_results.json"
GROUPS = h6_c18.GROUPS
WINDOWS = ("W_46", "W_68")
ARM_NAMES = ("NoAdapt", "Bias6H_Direct", "Bias1H_TotalX")
TAU_BIAS_GRID = (1.0, 2.0)
GAIN_GRID = (0.0, 0.5, 1.0)
KAPPA_BETA_GRID = (4.0, 1.0, 0.25)
KAPPA_INIT_CYCLES = 0.5
CLIP_FIT_MULT = 3.0
NORM_CAP_FIT_MULT = 1.5
NOADAPT_REPLAY_ATOL = 5e-6


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c18b_matured_bias_tracker.v1",
        "backbone": "Frozen C17 Fold-2 Linear_PlainEWMA replayed without refitting final affine coefficients",
        "motivation": "Replace C18 intra-step discretization residual r_o (tiny amplitude, negative/zero lag-H ACF, anti-aligned on 6/8 Toy AN) with matured forecast errors and fit-scaled norm cap (removing 0.08 hard ceiling)",
        "arms": {
            "NoAdapt": "C17 Linear_PlainEWMA exact replay",
            "Bias6H_Direct": "Causal EWMA of matured 6H W46 mean 3D forecast error (v+6H<=u), added uniformly to steps 1..8 with zero-trust causal 6H beta gate",
            "Bias1H_TotalX": "Causal EWMA of matured 1H total-x 3D forecast error (v+H<=u), added uniformly to steps 1..8 with zero-trust causal 6H beta gate",
        },
        "hyperparam_grid": {
            "tau_bias_cycles": list(TAU_BIAS_GRID),
            "gain": list(GAIN_GRID),
            "kappa_beta": list(KAPPA_BETA_GRID),
            "kappa_init_cycles": KAPPA_INIT_CYCLES,
            "residual_clip_fit_mult": CLIP_FIT_MULT,
            "bias_norm_cap_fit_mult": NORM_CAP_FIT_MULT,
        },
        "selection": "inner.val W46 cycle-equal MSE; ties within 1e-12 prefer gain=0.0, then larger tau_bias, then larger kappa_beta",
        "fold": 2,
        "windows": list(WINDOWS),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def compute_causal_ewma_bias_stream(
    *,
    completion_frames: np.ndarray,
    residuals_3d: np.ndarray,
    eval_origins: np.ndarray,
    cycle_frames: int,
    tau_bias_cycles: float,
    kappa_init_cycles: float = KAPPA_INIT_CYCLES,
    clip_vec: np.ndarray | None = None,
    norm_cap: float | None = None,
) -> np.ndarray:
    """Strictly causal zero-prior EWMA bias stream b_u in R^3 using only completion_frames <= u."""
    comp = np.asarray(completion_frames, dtype=np.int64)
    res = np.asarray(residuals_3d, dtype=np.float64)
    eval_u = np.asarray(eval_origins, dtype=np.int64)
    n_eval = int(eval_u.size)
    out = np.zeros((n_eval, 3), dtype=np.float64)
    if n_eval == 0 or comp.size == 0:
        return out
    if res.ndim != 2 or res.shape[0] != comp.size or res.shape[1] != 3:
        raise h6_core.H6Failure("bias residual tape shape mismatch", "invalid_shape")
    if clip_vec is not None:
        c = np.asarray(clip_vec, dtype=np.float64).reshape(1, 3)
        res = np.clip(res, -c, c)

    rho = 0.5 ** (1.0 / (float(tau_bias_cycles) * float(cycle_frames)))
    prior_m = float(kappa_init_cycles) * float(cycle_frames)
    c_min = int(np.min(comp))
    c_max = int(np.max(comp))
    u_max = int(np.max(eval_u))

    comp_map: dict[int, int] = {}
    for idx, frame in enumerate(comp.tolist()):
        comp_map[int(frame)] = idx

    eval_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_u.tolist()):
        if int(u_val) >= c_min:
            eval_lookup.setdefault(int(u_val), []).append(pos)
    if not eval_lookup:
        return out

    m_acc = 0.0
    s_acc = np.zeros(3, dtype=np.float64)
    cap_sq = None if (norm_cap is None or not math.isfinite(float(norm_cap))) else float(norm_cap) ** 2

    for tau in range(c_min, u_max + 1):
        if tau <= c_max and tau in comp_map:
            idx = comp_map[tau]
            m_acc = rho * m_acc + 1.0
            s_acc = rho * s_acc + res[idx]
        if tau in eval_lookup:
            if m_acc > 0.0:
                b_val = s_acc / (m_acc + prior_m)
                if cap_sq is not None:
                    n2 = float(np.dot(b_val, b_val))
                    if n2 > cap_sq and n2 > 0.0:
                        b_val = b_val * (float(norm_cap) / math.sqrt(n2))
            else:
                b_val = np.zeros(3, dtype=np.float64)
            for pos in eval_lookup[tau]:
                out[pos] = b_val
    return out


def apply_uniform_3d_bias(pred_24: np.ndarray, bias_3d: np.ndarray, gain: float) -> np.ndarray:
    """Add gain * bias_3d uniformly to all predicted macro steps (steps 1..steps)."""
    pred = np.asarray(pred_24, dtype=np.float64).copy()
    if abs(float(gain)) == 0.0 or pred.shape[0] == 0:
        return pred
    b = float(gain) * np.asarray(bias_3d, dtype=np.float64)
    steps = pred.shape[1] // 3
    for j in range(steps):
        pred[:, 3 * j : 3 * (j + 1)] += b
    return pred


def _build_base_and_tapes(
    *,
    rec: Mapping[str, Any],
    state: Mapping[str, Any],
    raw_branch: Mapping[str, Any],
    hub_branch: Mapping[str, Any],
    fit_cycles: Sequence[int],
    eval_origins: np.ndarray,
    alpha_prior: float,
    d_scale_alpha: float,
    kappa_prior: float,
    cycle_frames: int,
    H_step: int,
    steps: int,
) -> dict[str, Any]:
    """Replay C17 Linear_PlainEWMA on eval + stream_6h + stream_1h and extract matured error tapes."""
    Hs = int(H_step)
    edges = np.asarray(rec["edges"], dtype=np.int64)
    x = np.asarray(state["x"], dtype=np.float64)
    n_frames = int(x.shape[0])
    eval_u = np.asarray(eval_origins, dtype=np.int64)
    adapt_start = max(int(edges[int(fit_cycles[1])]), 2 * Hs)
    u_max = int(np.max(eval_u)) if eval_u.size > 0 else adapt_start

    stop_6h = min(u_max - 6 * Hs + 1, n_frames - 6 * Hs)
    stream_6h = np.arange(adapt_start, stop_6h, dtype=np.int64) if stop_6h > adapt_start else np.empty(0, dtype=np.int64)
    stop_1h = min(u_max - Hs + 1, n_frames - Hs)
    stream_1h = np.arange(adapt_start, stop_1h, dtype=np.int64) if stop_1h > adapt_start else np.empty(0, dtype=np.int64)

    all_u = np.unique(np.concatenate((stream_1h, stream_6h, eval_u)))
    # Build raw & hub predictions on all_u (note: _prediction_cache builds its own stream_origins up to max(all_u)-6H)
    cache = h6_c18._prediction_cache(
        state=state, rec=rec, raw_branch=raw_branch, hub_branch=hub_branch,
        fit_cycles=fit_cycles, eval_origins=all_u, H_step=Hs, steps=steps,
    )
    res_cache = h6_c18._residual_cache(cache, cache["hub_all"], x, Hs)
    # Evaluate causal PlainEWMA alpha gate at all_u (strictly uses stream_origins with v+6H <= u)
    dual_all = h6_c18._dual_gate(
        residual=res_cache, eval_origins=all_u, alpha_pre=alpha_prior,
        d_scale_alpha=d_scale_alpha, kappa_prior=kappa_prior,
        cycle_frames=cycle_frames, H_step=Hs,
    )
    pred_all = np.asarray(dual_all["pred_blend"], dtype=np.float64)

    idx_eval = np.searchsorted(all_u, eval_u)
    idx_s6 = np.searchsorted(all_u, stream_6h)
    idx_s1 = np.searchsorted(all_u, stream_1h)

    # Matured 6H W46 9D and mean-3D errors on stream_6h (complete at stream_6h + 6H)
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    if stream_6h.size > 0:
        tgt_s6_w46 = np.concatenate([x[stream_6h + j * Hs] for j in (4, 5, 6)], axis=1)
        e_s6_w46 = tgt_s6_w46 - pred_all[idx_s6, s0:s1]
        e_s6_3d = (e_s6_w46[:, 0:3] + e_s6_w46[:, 3:6] + e_s6_w46[:, 6:9]) / 3.0
    else:
        e_s6_w46 = np.empty((0, 9), dtype=np.float64)
        e_s6_3d = np.empty((0, 3), dtype=np.float64)

    # Matured 1H 3D total-x errors on stream_1h (complete at stream_1h + H)
    if stream_1h.size > 0:
        e_s1_3d = x[stream_1h + Hs] - pred_all[idx_s1, 0:3]
    else:
        e_s1_3d = np.empty((0, 3), dtype=np.float64)

    # Fit-only error scales for strictly causal clipping & norm cap (zero leakage!)
    fit_u_start = max(int(edges[int(fit_cycles[0])]), 2 * Hs)
    fit_u_stop = int(edges[int(fit_cycles[1])]) - 6 * Hs
    if fit_u_stop <= fit_u_start:
        raise h6_core.H6Failure("empty fit-only error scale support in C18b", "support_failure")
    fit_o6 = np.arange(fit_u_start, fit_u_stop, dtype=np.int64)
    fit_raw6 = h6_c18._roll_macro(branch=raw_branch, state=x, rec=rec, origins=fit_o6, H_step=Hs, steps=6)
    fit_s6 = h6_c18._roll_macro(branch=hub_branch, state=np.asarray(state["s"]), rec=rec, origins=fit_o6, H_step=Hs, steps=6)
    fit_o_hub6 = h6_c18._huber_anchor_path(
        s0=np.asarray(state["s"])[fit_o6], o0=np.asarray(state["o"])[fit_o6],
        s_trajectory=fit_s6, threshold=np.asarray(state["huber"]["thr"]),
        alpha=float(state["huber"]["alpha"]), H_step=Hs,
    )
    fit_blend6 = (1.0 - float(alpha_prior)) * fit_raw6 + float(alpha_prior) * (fit_s6 + fit_o_hub6)
    fit_e_w46 = np.concatenate([x[fit_o6 + j * Hs] for j in (4, 5, 6)], axis=1) - fit_blend6[:, s0:s1]
    fit_e_w46_3d = (fit_e_w46[:, 0:3] + fit_e_w46[:, 3:6] + fit_e_w46[:, 6:9]) / 3.0
    fit_e_1h_3d = x[fit_o6 + Hs] - fit_blend6[:, 0:3]

    sd_fit_6h = np.maximum(np.sqrt(np.mean(fit_e_w46_3d ** 2, axis=0)), 0.05)
    rms_fit_6h = float(np.sqrt(np.mean(np.sum(fit_e_w46_3d ** 2, axis=1))))
    sd_fit_1h = np.maximum(np.sqrt(np.mean(fit_e_1h_3d ** 2, axis=0)), 0.05)

    return {
        "eval_origins": eval_u,
        "stream_6h": stream_6h,
        "stream_1h": stream_1h,
        "pred_eval": pred_all[idx_eval],
        "pred_s6": pred_all[idx_s6],
        "e_s6_w46": e_s6_w46,
        "e_s6_3d": e_s6_3d,
        "e_s1_3d": e_s1_3d,
        "clip_6h": CLIP_FIT_MULT * sd_fit_6h,
        "clip_1h": CLIP_FIT_MULT * sd_fit_1h,
        "norm_cap_6h": max(NORM_CAP_FIT_MULT * rms_fit_6h, 0.25),
        "adapt_start_frame": adapt_start,
    }


def _apply_gated_bias_tracker(
    *,
    ctx: Mapping[str, Any],
    mode: str,
    tau_bias_cycles: float,
    gain: float,
    kappa_beta: float,
    cycle_frames: int,
    H_step: int,
) -> dict[str, Any]:
    """Compute causal bias stream on stream_6h + eval_origins and apply common zero-trust 6H beta gate."""
    eval_u = ctx["eval_origins"]
    stream_6h = ctx["stream_6h"]
    pred_eval_base = ctx["pred_eval"]
    if abs(float(gain)) == 0.0:
        return {
            "pred_blend": pred_eval_base.copy(),
            "beta_ttt_u": np.zeros(eval_u.size, dtype=np.float64),
            "bias_eval": np.zeros((eval_u.size, 3), dtype=np.float64),
        }

    Hs = int(H_step)
    if mode == "Bias6H_Direct":
        comp_frames = stream_6h + 6 * Hs
        res_tape = ctx["e_s6_3d"]
        clip_vec = ctx["clip_6h"]
    elif mode == "Bias1H_TotalX":
        comp_frames = ctx["stream_1h"] + Hs
        res_tape = ctx["e_s1_3d"]
        clip_vec = ctx["clip_1h"]
    else:
        raise ValueError(f"Unsupported C18b mode: {mode}")

    need_u = np.unique(np.concatenate((stream_6h, eval_u)))
    b_all = compute_causal_ewma_bias_stream(
        completion_frames=comp_frames,
        residuals_3d=res_tape,
        eval_origins=need_u,
        cycle_frames=cycle_frames,
        tau_bias_cycles=tau_bias_cycles,
        kappa_init_cycles=KAPPA_INIT_CYCLES,
        clip_vec=clip_vec,
        norm_cap=float(ctx["norm_cap_6h"]),
    )
    b_s6 = b_all[np.searchsorted(need_u, stream_6h)] if stream_6h.size > 0 else np.empty((0, 3), dtype=np.float64)
    b_eval = b_all[np.searchsorted(need_u, eval_u)]

    # Adapted error on stream_6h W46 = e_base - gain * [b_s6, b_s6, b_s6]
    e_base_s6 = ctx["e_s6_w46"]
    if stream_6h.size > 0:
        b_s6_9 = np.concatenate((b_s6, b_s6, b_s6), axis=1)
        e_adapt_s6 = e_base_s6 - float(gain) * b_s6_9
    else:
        e_adapt_s6 = np.empty((0, 9), dtype=np.float64)

    pred_eval_adapt = apply_uniform_3d_bias(pred_eval_base, b_eval, gain)
    gated = h6_c13.apply_common_causal_beta_gate_step(
        dual_noW={"pred_blend": pred_eval_base, "e_dual_stream": e_base_s6},
        dual_withW={"pred_blend": pred_eval_adapt, "e_dual_stream": e_adapt_s6},
        stream_origins=stream_6h,
        eval_origins=eval_u,
        cycle_frames=cycle_frames,
        H_step=Hs,
        kappa_beta=float(kappa_beta),
        d_scale_beta_floor=0.05,
    )
    return {
        "pred_blend": gated["pred_blend"],
        "beta_ttt_u": gated["beta_ttt_u"],
        "bias_eval": float(gain) * b_eval,
    }


def _select_inner_trackers(
    *,
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    in_state: Mapping[str, Any],
    in_raw: Mapping[str, Any],
    in_hub: Mapping[str, Any],
    archived_task: Mapping[str, Any],
    H_step: int,
    cycle_frames: int,
    min_origin: int,
) -> dict[str, Any]:
    in_fit = list(fold_spec["inner"]["fit_cycles"])
    in_val = list(fold_spec["inner"]["validation_cycles"])
    edges = np.asarray(rec["edges"], dtype=np.int64)
    val_o, val_cids, _ = h6_c2.enumerate_guarded_origins(edges, in_val, future_offset=6 * int(H_step), min_origin=min_origin)
    sel = archived_task["selection"]
    alpha_pre = float(sel["alpha_inner_cal"])
    kappa_prior = float(sel["kappa_prior_plain_ewma"])
    d_scale = h6_c17._fit_branch_disagreement_scale(in_raw, in_hub, in_state, rec, in_fit, H_step, min_origin, alpha_pre)

    ctx = _build_base_and_tapes(
        rec=rec, state=in_state, raw_branch=in_raw, hub_branch=in_hub,
        fit_cycles=in_fit, eval_origins=val_o, alpha_prior=alpha_pre,
        d_scale_alpha=d_scale, kappa_prior=kappa_prior,
        cycle_frames=cycle_frames, H_step=H_step, steps=6,
    )
    target_val = np.concatenate([np.asarray(in_state["x"])[val_o + j * int(H_step)] for j in (4, 5, 6)], axis=1)
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    base_mse = float(h6_c4._cycle_equal_mse(target_val, ctx["pred_eval"][:, s0:s1], val_cids, in_val))

    selected: dict[str, Any] = {}
    for mode in ("Bias6H_Direct", "Bias1H_TotalX"):
        best_cfg = {"tau_bias_cycles": 2.0, "gain": 0.0, "kappa_beta": 4.0, "inner_val_w46_mse": base_mse}
        for tau_b in sorted(TAU_BIAS_GRID, reverse=True):
            for gain in GAIN_GRID:
                if gain == 0.0:
                    continue
                for kb in KAPPA_BETA_GRID:
                    out = _apply_gated_bias_tracker(
                        ctx=ctx, mode=mode, tau_bias_cycles=tau_b, gain=gain,
                        kappa_beta=kb, cycle_frames=cycle_frames, H_step=H_step,
                    )
                    mse = float(h6_c4._cycle_equal_mse(target_val, out["pred_blend"][:, s0:s1], val_cids, in_val))
                    if mse < float(best_cfg["inner_val_w46_mse"]) - 1e-12:
                        best_cfg = {
                            "tau_bias_cycles": float(tau_b),
                            "gain": float(gain),
                            "kappa_beta": float(kb),
                            "inner_val_w46_mse": mse,
                        }
        selected[mode] = best_cfg
    return {"base_inner_val_w46_mse": base_mse, "selected": selected}


def _evaluate_record_fold(
    *,
    rec: Mapping[str, Any],
    archived_task: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    group_id: str,
    cohort: str,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    Hs = int(rec.get("H_step", h6_c11b.physical_step_frames(float(rec["rate_hz"]))))
    cycle_frames = int(rec.get("cycle_frames", h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))))
    min_origin = cycle_frames + Hs
    edges = np.asarray(rec["edges"], dtype=np.int64)
    test_cycles = [int(v) for v in fold_spec["final"]["test_cycles"]]
    fit_final = list(fold_spec["final"]["fit_cycles"])
    test_origins, test_cids, test_per_cycle = h6_c11b.enumerate_common_8h_origins_step(edges, test_cycles, Hs)

    saved_sel = archived_task["selection"]
    in_state = h6_c17._fit_chart_and_huber(rec, fold_spec["inner"]["fit_cycles"], cycle_frames)
    in_raw, in_hub = h6_c18._inner_fit_models(
        rec=rec, state=in_state, fit_cycles=fold_spec["inner"]["fit_cycles"], H_step=Hs, min_origin=min_origin,
        eta_raw=float(saved_sel["eta_raw"]["selected_eta"]),
        eta_huber=float(saved_sel["eta_huber_reconstructed_x"]["selected_eta"]),
    )
    inner_sel = _select_inner_trackers(
        rec=rec, fold_spec=fold_spec, in_state=in_state, in_raw=in_raw, in_hub=in_hub,
        archived_task=archived_task, H_step=Hs, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    del in_state, in_raw, in_hub

    fin_state = h6_c17._fit_chart_and_huber(rec, fit_final, cycle_frames)
    coeff = archived_task["linear_coefficients"]
    ctx_fin = _build_base_and_tapes(
        rec=rec, state=fin_state, raw_branch=coeff["raw"], hub_branch=coeff["huber_s"],
        fit_cycles=fit_final, eval_origins=test_origins,
        alpha_prior=float(saved_sel["alpha_final"]),
        d_scale_alpha=float(saved_sel["d_scale_alpha_final"]),
        kappa_prior=float(saved_sel["kappa_prior_plain_ewma"]),
        cycle_frames=cycle_frames, H_step=Hs, steps=8,
    )
    arm_preds: dict[str, np.ndarray] = {"NoAdapt": ctx_fin["pred_eval"]}
    activity: dict[str, Any] = {}
    for mode in ("Bias6H_Direct", "Bias1H_TotalX"):
        cfg = inner_sel["selected"][mode]
        out = _apply_gated_bias_tracker(
            ctx=ctx_fin, mode=mode,
            tau_bias_cycles=float(cfg["tau_bias_cycles"]),
            gain=float(cfg["gain"]),
            kappa_beta=float(cfg["kappa_beta"]),
            cycle_frames=cycle_frames, H_step=Hs,
        )
        arm_preds[mode] = out["pred_blend"]
        b_norms = np.linalg.norm(out["bias_eval"], axis=1) if out["bias_eval"].size else np.zeros(1)
        activity[mode] = {
            **cfg,
            "active": bool(float(cfg["gain"]) > 0.0),
            "beta_mean": float(np.mean(out["beta_ttt_u"])) if out["beta_ttt_u"].size else 0.0,
            "beta_max": float(np.max(out["beta_ttt_u"])) if out["beta_ttt_u"].size else 0.0,
            "bias_norm_mean": float(np.mean(b_norms)),
            "bias_norm_max": float(np.max(b_norms)),
            "norm_cap_6h": float(ctx_fin["norm_cap_6h"]),
        }

    targets = np.concatenate([np.asarray(fin_state["x"])[test_origins + (j + 1) * Hs] for j in range(8)], axis=1)
    arms = {
        name: h6_c8.score_deterministic_windows(
            pred_24=arm_preds[name], tgt_24=targets, cids=test_cids, cycle_range=test_cycles,
        )
        for name in ARM_NAMES
    }
    replay_diff = h6_c18._validate_noadapt_replay(arms["NoAdapt"], archived_task["arms"]["Linear_PlainEWMA"])
    ordttt = h6_c18._ordttt_reconstructed(archived_task)
    refs = {
        "C17_Linear_PlainEWMA": archived_task["arms"]["Linear_PlainEWMA"],
        "C17_Linear_PlainBias": archived_task["arms"]["Linear_PlainBias"],
        "C17_OrdTTT_reconstructed": ordttt,
    }
    comparisons: dict[str, Any] = {}
    for arm_name in ("Bias6H_Direct", "Bias1H_TotalX"):
        for ref_name, ref_score in refs.items():
            comparisons[f"{arm_name}__minus__{ref_name}"] = h6_c18._score_pair(arms[arm_name], ref_score, test_cycles)
        comparisons[f"{arm_name}__minus__NoAdapt"] = h6_c18._score_pair(arms[arm_name], arms["NoAdapt"], test_cycles)
    comparisons["Bias6H_Direct__minus__Bias1H_TotalX"] = h6_c18._score_pair(arms["Bias6H_Direct"], arms["Bias1H_TotalX"], test_cycles)

    task: dict[str, Any] = {
        "status": "ok",
        "record_id": str(rec["record_id"]),
        "fold": 2,
        "group": str(group_id),
        "cohort": str(cohort),
        "H_step": Hs,
        "test_cycles": test_cycles,
        "n_test_origins": int(test_origins.size),
        "noadapt_replay_max_abs_diff": float(max(replay_diff.values())),
        "online_activity": activity,
        "arms": arms,
        "paired_contrasts": comparisons,
    }
    if extra_meta:
        task.update(dict(extra_meta))
    del fin_state, ctx_fin, arm_preds
    gc.collect()
    return task


def _summarize_subset(tasks: Mapping[str, Mapping[str, Any]], unit_key: str) -> dict[str, Any]:
    ok = [t for t in tasks.values() if t.get("status") == "ok"]
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for t in ok:
        grouped.setdefault(str(t[unit_key]), []).append(t)
    comp_keys = sorted(ok[0]["paired_contrasts"].keys()) if ok else []
    summary_comps: dict[str, Any] = {}
    for ck in comp_keys:
        summary_comps[ck] = {}
        for win in WINDOWS:
            d_se, d_dm, d_cn, rel = [], [], [], []
            for uid, ulist in sorted(grouped.items()):
                d_se.append(float(np.mean([t["paired_contrasts"][ck][win]["delta_trace_S_E"] for t in ulist])))
                d_dm.append(float(np.mean([t["paired_contrasts"][ck][win]["delta_trace_D_mean"] for t in ulist])))
                d_cn.append(float(np.mean([t["paired_contrasts"][ck][win]["delta_trace_centered"] for t in ulist])))
                rel.append(float(np.mean([t["paired_contrasts"][ck][win]["relative_delta_pct"] for t in ulist])))
            a = np.asarray(d_se, dtype=np.float64)
            r = np.asarray(rel, dtype=np.float64)
            summary_comps[ck][win] = {
                "n_units": int(a.size),
                "mean_delta_S_E": float(np.mean(a)),
                "median_delta_S_E": float(np.median(a)),
                "mean_delta_D_mean": float(np.mean(d_dm)),
                "mean_delta_centered": float(np.mean(d_cn)),
                "mean_rel_pct": float(np.mean(r)),
                "median_rel_pct": float(np.median(r)),
                "wins": int(np.count_nonzero(a < -1e-8)),
                "ties": int(np.count_nonzero(np.abs(a) <= 1e-8)),
                "losses": int(np.count_nonzero(a > 1e-8)),
                "worst_delta_S_E": float(np.max(a)),
                "best_delta_S_E": float(np.min(a)),
            }
    active_counts = {
        mode: int(sum(1 for t in ok if t["online_activity"][mode]["active"]))
        for mode in ("Bias6H_Direct", "Bias1H_TotalX")
    }
    return {
        "n_units": len(grouped),
        "n_records": len(ok),
        "active_record_counts": active_counts,
        "paired_contrasts": summary_comps,
    }


def _run_group(group_id: str) -> dict[str, Any]:
    _, c17_payload, _, _, _ = h6_c18._load_c17_sources(group_id)
    record_ids = h6_c17._sort_ids([str(t["record_id"]) for t in c17_payload["tasks"].values() if int(t.get("fold", -1)) == 2])
    manifest_rows = h6_c17.h6_late.load_manifest_records() if group_id == h6_c17.TOY_GROUP_KEY else None
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json") if group_id == h6_c17.TOY_GROUP_KEY else None
    tasks: dict[str, Any] = {}
    for rid in record_ids:
        key = f"{rid}_fold_2"
        old_t = c17_payload["tasks"][key]
        if group_id == h6_c17.TOY_GROUP_KEY:
            rec, meta = h6_c17._load_toy_record(rid, manifest_rows, b1_proto)
            fs = h6_c17._toy_fold_spec(b1_proto, 2, int(rec["n_cycles"]))
            extra = {**meta, "unit_id": str(meta["animal_id"])}
            cohort = "Toyoshima"
        else:
            cfg = h6_c17.STAGEIII_GROUPS[group_id]
            rec = h6_c17._load_stage_record(group_id, rid, cfg)
            fs = h6_c17.h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
            extra = {"unit_id": str(rid)}
            cohort = str(cfg["cohort"])
        tasks[key] = _evaluate_record_fold(rec=rec, archived_task=old_t, fold_spec=fs, group_id=group_id, cohort=cohort, extra_meta=extra)
        del rec
        gc.collect()

    unit_key = "animal_id" if group_id == h6_c17.TOY_GROUP_KEY else "record_id"
    summary = _summarize_subset(tasks, unit_key)
    if group_id == h6_c17.TOY_GROUP_KEY:
        summary["by_anesthesia"] = {
            lbl: _summarize_subset({k: v for k, v in tasks.items() if int(v["anesthesia"]) == an}, "animal_id")
            for lbl, an in (("awake_anesthesia_0", 0), ("anesthesia_1", 1))
        }
    return {
        "schema": "omp.toyoshima.rollout_h6_c18b_matured_bias_tracker_group.v1",
        "status": "complete",
        "group": group_id,
        "fold": 2,
        "protocol_lock": frozen_protocol_descriptor(),
        "summary": summary,
        "tasks": tasks,
    }


def _run(groups: Sequence[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index_groups: dict[str, Any] = {}
    if INDEX_PATH.is_file():
        prior = h6_core.strict_json_load(INDEX_PATH)
        if prior.get("protocol_lock", {}).get("protocol_sha256") == frozen_protocol_descriptor()["protocol_sha256"]:
            index_groups.update(prior.get("groups", {}))
    for group_id in groups:
        t0 = time.time()
        print(f"[C18b] running group={group_id} ...", flush=True)
        payload = _run_group(group_id)
        out_path = OUTPUT_DIR / f"c18b_matured_bias_tracker_{group_id}.json"
        h6_c18._write_json_atomic(out_path, payload)
        index_groups[group_id] = {
            "status": payload["status"],
            "output_path": str(out_path.relative_to(ROUND_DIR)),
            "sha256": h6_core.sha256_file(out_path),
            "summary": payload["summary"],
        }
        h6_c18._write_json_atomic(INDEX_PATH, {
            "schema": "omp.toyoshima.rollout_h6_c18b_matured_bias_tracker_index.v1",
            "status": "complete" if set(index_groups) == set(GROUPS) else "partial",
            "protocol_lock": frozen_protocol_descriptor(),
            "groups": index_groups,
        })
        print(f"[C18b] done group={group_id} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", choices=("all", *GROUPS), default=("all",))
    args = parser.parse_args()
    groups = GROUPS if "all" in args.group else tuple(g for g in GROUPS if g in set(args.group))
    _run(groups)


if __name__ == "__main__":
    main()

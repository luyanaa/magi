"""C18: causal held-Huber-anchor observer vs offset, drift, and bias controls."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

ROUND_DIR = Path(__file__).resolve().parent
REPO_ROOT = ROUND_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ROUND_DIR) not in sys.path:
    sys.path.insert(0, str(ROUND_DIR))

import h6_c17_linear_slow_fast_card as h6_c17
import h6_c9_self_contained_kimi_ttt_card as h6_c9
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_c13_gate_ttt_factorial_card as h6_c13
import h6_c2_late_target_baseline_card as h6_c2
import h6_core
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_c8_zero_noise_blend_card as h6_c8

SCHEMA = "omp.toyoshima.rollout_h6_c18_anchor_observer.v2"
INDEX_SCHEMA = "omp.toyoshima.rollout_h6_c18_anchor_observer_index.v2"
DEFAULT_INDEX = ROUND_DIR / "c18_anchor_observer_results.json"
DEFAULT_OUT_DIR = ROUND_DIR / "c18_fold2_results"
GROUPS = tuple(h6_c17.STAGEIII_GROUPS) + (h6_c17.TOY_GROUP_KEY,)
ARM_NAMES = ("NoAdapt", "AnchorOffset", "AnchorDrift")
WINDOWS = ("W_46", "W_68")
ETA_GRID = (0.0, 0.05, 0.15)
KAPPA_BETA_GRID = (0.25, 1.0, 4.0)
RHO_DRIFT = 0.90
EXPECTED_TOTAL_TASKS = 140
NOADAPT_REPLAY_ATOL = 5e-6


def frozen_protocol_descriptor() -> dict[str, Any]:
    spec = {
        "schema": SCHEMA,
        "cohort_membership": "the five frozen C17 StageIII groups plus the 15 exposed Toyoshima external records",
        "fold": 2,
        "prediction_support": "the full C17 Fold-2 8H test-origin set; original PCA3 coordinates",
        "outer_models": "reuse archived C17 raw and Huber-s VAR2 affine coefficients without refitting",
        "inner_models": "refit the two operators once on C17 inner.fit at their archived selected eta; no eta scan",
        "anchor_residual": "r_o[tau] = o[tau] - (o[tau-H] + H*alpha_Huber*clip(s[tau-H],-thr,+thr)); mature observation only",
        "observer_update": {
            "k": [1.0],
            "eta_grid": list(ETA_GRID),
            "forget_per_H": 0.92,
            "residual_clip": "paired 3*sig_fit",
            "weight_norm_cap": 0.08,
            "initialization": "zero",
            "inner_adapt_start": "max(edges[inner.fit_end],2*H)",
            "outer_adapt_start": "max(edges[final.fit_end],2*H)",
        },
        "observer_paths": {
            "AnchorOffset": "g_k=1 for k=1..8; delta_0=0",
            "AnchorDrift": "g_k=sum(rho**j,j=0..k-1), rho=0.90; delta_0=0",
            "interpretation": "model error of the held-s Huber anchor, not physiological drift",
        },
        "gate": {
            "policy": "C13 PlainEWMA, gamma=0, frozen C17 alpha prior, d_scale and kappa_prior; common causal beta gate, zero prior, scale floor 0.05",
            "eta_grid": list(ETA_GRID),
            "kappa_beta_grid": list(KAPPA_BETA_GRID),
            "selection": "AnchorOffset and AnchorDrift independently select eta and kappa_beta on inner.val cycle-equal W46; exact ties prefer eta=0 then larger kappa_beta",
        },
        "saved_control": "C17 Linear_PlainBias is an archived comparison reference only; no new Bias arm is fitted or replayed",
        "score": "C8 cycle-equal trace_S_E with exact trace_D_mean + trace_centered decomposition; W46 primary, W68 stress",
        "persistence": "per-task scores, support hashes/counts, paired summaries, selections and online activity; no frame/origin prediction arrays",
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


def _coefficient_arrays(branch: Mapping[str, Any]) -> tuple[torch.Tensor, ...]:
    """Return affine coefficients in the exact float32 dtype used by C17's drift."""
    if "A_current" in branch:
        names = ("A_current", "B_lag", "G_driver", "intercept")
    else:
        names = ("A", "B", "G", "b")
    return tuple(torch.as_tensor(np.asarray(branch[name]), dtype=torch.float32) for name in names)


def _zero_noise_step(
    branch: Mapping[str, Any], current: torch.Tensor, previous: torch.Tensor, driver: torch.Tensor,
    coeffs: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """C4's zero-diffusion ControlledSDE drift followed by its state + drift step."""
    a, b, g, intercept = coeffs or _coefficient_arrays(branch)
    mu = current @ a.T + previous @ b.T + driver @ g.T + intercept
    drift = mu - current
    return current + drift


def _roll_macro(
    *,
    branch: Mapping[str, Any],
    state: np.ndarray,
    rec: Mapping[str, Any],
    origins: np.ndarray,
    H_step: int,
    steps: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Replay archived affine means with C17 float32 arithmetic and true zero noise."""
    origins = np.asarray(origins, dtype=np.int64)
    if origins.size == 0:
        return np.empty((0, int(steps) * 3), dtype=np.float64)
    Hs = int(H_step)
    drivers = [
        h6_c11b.driver_features_step(
            np.asarray(rec["u_nom"], dtype=np.float64), origins + step * Hs, Hs,
            float(rec["first_frame"]), float(rec["half_period"]),
        )
        for step in range(int(steps))
    ]
    cur = torch.as_tensor(np.asarray(state)[origins], dtype=torch.float32)
    prev = torch.as_tensor(np.asarray(state)[origins - Hs], dtype=torch.float32)
    coeffs = _coefficient_arrays(branch)
    w = None if weights is None else torch.as_tensor(np.asarray(weights), dtype=torch.float32).reshape(origins.size, 3, 1)
    ones = torch.ones((origins.size, 1), dtype=torch.float32) if w is not None else None
    out = np.empty((origins.size, int(steps) * 3), dtype=np.float64)
    with torch.no_grad():
        for step, driver in enumerate(drivers):
            drv = torch.as_tensor(driver, dtype=torch.float32)
            nxt = _zero_noise_step(branch, cur, prev, drv, coeffs)
            if w is not None and ones is not None:
                correction = torch.bmm(w, ones.unsqueeze(-1)).squeeze(-1)
                nxt = nxt + (float(h6_c9.GAMMA_ROLL_TTT) ** step) * correction
            out[:, 3 * step : 3 * (step + 1)] = nxt.cpu().numpy().astype(np.float64)
            prev, cur = cur, nxt
    return out


def _huber_anchor_path(
    *,
    s0: np.ndarray,
    o0: np.ndarray,
    s_trajectory: np.ndarray,
    threshold: np.ndarray,
    alpha: float,
    H_step: int,
) -> np.ndarray:
    """Propagate the frozen Huber slow anchor, optionally without any observer correction."""
    n_origins, width = s_trajectory.shape
    steps = width // 3
    out = np.empty((n_origins, width), dtype=np.float64)
    o_curr = np.asarray(o0, dtype=np.float64).copy()
    s_start = np.asarray(s0, dtype=np.float64)
    thr = np.asarray(threshold, dtype=np.float64)
    for step in range(steps):
        s_prev = s_start if step == 0 else s_trajectory[:, 3 * (step - 1) : 3 * step]
        o_curr = o_curr + float(H_step) * float(alpha) * np.clip(s_prev, -thr[None, :], thr[None, :])
        out[:, 3 * step : 3 * (step + 1)] = o_curr
    return out


def anchor_gains(mode: str, steps: int, rho: float = RHO_DRIFT) -> np.ndarray:
    if mode == "offset":
        return np.ones(int(steps), dtype=np.float64)
    if mode != "drift":
        raise ValueError(f"unknown anchor correction mode: {mode}")
    gains = np.empty(int(steps), dtype=np.float64)
    gain = 0.0
    for step in range(int(steps)):
        gain += float(rho) ** step
        gains[step] = gain
    return gains


def apply_anchor_correction(hub_path: np.ndarray, b_u: np.ndarray, mode: str, rho: float = RHO_DRIFT) -> np.ndarray:
    """Add the same causal b_u to only the Huber-anchor path; no correction at horizon 0."""
    out = np.asarray(hub_path, dtype=np.float64).copy()
    delta = np.asarray(b_u, dtype=np.float64)
    gains = anchor_gains(mode, out.shape[1] // 3, rho)
    for step, gain in enumerate(gains):
        out[:, 3 * step : 3 * (step + 1)] += gain * delta
    return out


def anchor_residual_tape(
    o: np.ndarray, s: np.ndarray, H_step: int, alpha_huber: float, threshold: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build matured held-anchor innovations from observed o and s only."""
    Hs = int(H_step)
    taus = np.arange(Hs, len(o), dtype=np.int64)
    previous_s = np.asarray(s, dtype=np.float64)[taus - Hs]
    anchor = np.asarray(o, dtype=np.float64)[taus - Hs] + Hs * float(alpha_huber) * np.clip(
        previous_s, -np.asarray(threshold, dtype=np.float64), np.asarray(threshold, dtype=np.float64)
    )
    return taus, np.asarray(o, dtype=np.float64)[taus] - anchor


def _weight_stream_from_tape(
    *,
    tape_origins: np.ndarray,
    residuals: np.ndarray,
    eval_origins: np.ndarray,
    adapt_start_frame: int,
    H_step: int,
    eta: float,
    clip_limit: np.ndarray,
) -> np.ndarray:
    """Apply the existing causal C11b constant-feature Kimi-Delta update to a mature tape."""
    tau = np.asarray(tape_origins, dtype=np.int64)
    eval_u = np.asarray(eval_origins, dtype=np.int64)
    clipped = np.clip(np.asarray(residuals, dtype=np.float64), -np.asarray(clip_limit), np.asarray(clip_limit))
    k_feat = np.ones((tau.size, 1), dtype=np.float64)
    w_eval = h6_c11b._update_kimi_delta_stream_step(
        origins=tau,
        k_feat=k_feat,
        r_err=clipped,
        adapt_start_frame=int(adapt_start_frame),
        eval_origins=eval_u,
        H_step=int(H_step),
        d_out=3,
        d_phi=1,
        eta_ttt=float(eta),
        lambda_forget=float(h6_c9.LAMBDA_FORGET_TTT),
        w_clip_norm=float(h6_c9.DELTA_MAX_TTT),
    )
    return w_eval[:, :, 0]


def observer_weights_from_arrays(
    *,
    o: np.ndarray,
    s: np.ndarray,
    H_step: int,
    alpha_huber: float,
    threshold: np.ndarray,
    clip_limit: np.ndarray,
    adapt_start_frame: int,
    eval_origins: np.ndarray,
    eta: float,
) -> np.ndarray:
    taus, residuals = anchor_residual_tape(o, s, H_step, alpha_huber, threshold)
    return _weight_stream_from_tape(
        tape_origins=taus,
        residuals=residuals,
        eval_origins=eval_origins,
        adapt_start_frame=adapt_start_frame,
        H_step=H_step,
        eta=eta,
        clip_limit=clip_limit,
    )




def _stream_origins(
    *,
    edges: np.ndarray,
    fit_cycles: Sequence[int],
    eval_origins: np.ndarray,
    n_frames: int,
    H_step: int,
) -> np.ndarray:
    Hs = int(H_step)
    adapt_start = max(int(edges[int(fit_cycles[1])]), 2 * Hs)
    if np.asarray(eval_origins).size == 0:
        return np.empty(0, dtype=np.int64)
    u_max = int(np.max(eval_origins))
    stop = min(u_max - 6 * Hs + 1, int(n_frames) - 6 * Hs)
    return np.arange(adapt_start, stop, dtype=np.int64) if stop > adapt_start else np.empty(0, dtype=np.int64)


def _prediction_cache(
    *,
    state: Mapping[str, Any],
    rec: Mapping[str, Any],
    raw_branch: Mapping[str, Any],
    hub_branch: Mapping[str, Any],
    fit_cycles: Sequence[int],
    eval_origins: np.ndarray,
    H_step: int,
    steps: int,
) -> dict[str, Any]:
    edges = np.asarray(rec["edges"], dtype=np.int64)
    stream = _stream_origins(
        edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        n_frames=np.asarray(state["x"]).shape[0], H_step=H_step,
    )
    all_origins = np.unique(np.concatenate((stream, np.asarray(eval_origins, dtype=np.int64))))
    raw = _roll_macro(
        branch=raw_branch, state=np.asarray(state["x"]), rec=rec, origins=all_origins,
        H_step=H_step, steps=steps,
    )
    s_pred = _roll_macro(
        branch=hub_branch, state=np.asarray(state["s"]), rec=rec, origins=all_origins,
        H_step=H_step, steps=steps,
    )
    o_pred = _huber_anchor_path(
        s0=np.asarray(state["s"])[all_origins], o0=np.asarray(state["o"])[all_origins],
        s_trajectory=s_pred, threshold=np.asarray(state["huber"]["thr"]),
        alpha=float(state["huber"]["alpha"]), H_step=H_step,
    )
    hub = s_pred + o_pred
    return {
        "all_origins": all_origins,
        "stream_origins": stream,
        "eval_origins": np.asarray(eval_origins, dtype=np.int64),
        "stream_idx": np.searchsorted(all_origins, stream),
        "eval_idx": np.searchsorted(all_origins, eval_origins),
        "raw_all": raw,
        "hub_all": hub,
    }


def _residual_cache(cache: Mapping[str, Any], hub_all: np.ndarray, target_x: np.ndarray, H_step: int) -> dict[str, Any]:
    stream_idx = np.asarray(cache["stream_idx"], dtype=np.int64)
    eval_idx = np.asarray(cache["eval_idx"], dtype=np.int64)
    stream = np.asarray(cache["stream_origins"], dtype=np.int64)
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    target_stream = np.concatenate([target_x[stream + j * int(H_step)] for j in (4, 5, 6)], axis=1)
    e_raw = target_stream - np.asarray(cache["raw_all"])[stream_idx, s0:s1]
    e_hub = target_stream - np.asarray(hub_all)[stream_idx, s0:s1]
    return {
        "pred_raw": np.asarray(cache["raw_all"])[eval_idx],
        "pred_hub": np.asarray(hub_all)[eval_idx],
        "stream_context": {
            "stream_origins": stream,
            "e_raw_stream": e_raw,
            "e_hub_stream": e_hub,
            "err_raw_sq": np.sum(e_raw * e_raw, axis=1),
            "err_hub_sq": np.sum(e_hub * e_hub, axis=1),
            "err_cross": np.sum(e_raw * e_hub, axis=1),
        },
    }


def _dual_gate(
    *,
    residual: Mapping[str, Any],
    eval_origins: np.ndarray,
    alpha_pre: float,
    d_scale_alpha: float,
    kappa_prior: float,
    cycle_frames: int,
    H_step: int,
) -> dict[str, Any]:
    return h6_c13.evaluate_decoupled_dual_gate_step(
        alpha_mode="plain_ewma",
        zeta_mode="plain_ewma",
        res_3d=residual,
        res_z=residual,
        eval_origins=np.asarray(eval_origins, dtype=np.int64),
        d_scale_alpha=float(d_scale_alpha),
        d_scale_zeta=0.0,
        alpha_pre=float(alpha_pre),
        zeta_pre=0.0,
        cycle_frames=int(cycle_frames),
        H_step=int(H_step),
        kappa_prior=float(kappa_prior),
        gamma_surp_alpha=0.0,
        kappa_zeta=float(h6_c13.h6_c12.KAPPA_ZETA_GRID_C12[-1]),
    )


def _beta_gate(
    *,
    noadapt: Mapping[str, Any],
    adapted: Mapping[str, Any],
    stream_origins: np.ndarray,
    eval_origins: np.ndarray,
    cycle_frames: int,
    H_step: int,
    kappa_beta: float,
) -> dict[str, Any]:
    return h6_c13.apply_common_causal_beta_gate_step(
        dual_noW=noadapt,
        dual_withW=adapted,
        stream_origins=np.asarray(stream_origins, dtype=np.int64),
        eval_origins=np.asarray(eval_origins, dtype=np.int64),
        cycle_frames=int(cycle_frames),
        H_step=int(H_step),
        kappa_beta=float(kappa_beta),
        d_scale_beta_floor=0.05,
    )


def _inner_fit_models(
    *,
    rec: Mapping[str, Any],
    state: Mapping[str, Any],
    fit_cycles: Sequence[int],
    H_step: int,
    min_origin: int,
    eta_raw: float,
    eta_huber: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    edges = np.asarray(rec["edges"], dtype=np.int64)
    fit_origins, _, fit_weights = h6_c2.enumerate_guarded_origins(
        edges, fit_cycles, future_offset=2 * int(H_step), min_origin=int(min_origin),
    )
    drivers = h6_c11b.driver_features_step(
        np.asarray(rec["u_nom"], dtype=np.float64), fit_origins, int(H_step),
        float(rec["first_frame"]), float(rec["half_period"]),
    )
    raw = h6_c17._fit_linear_branch(
        np.asarray(state["x"]), drivers, fit_origins, fit_weights, int(H_step), float(eta_raw),
    )
    hub = h6_c17._fit_linear_branch(
        np.asarray(state["s"]), drivers, fit_origins, fit_weights, int(H_step), float(eta_huber),
    )
    return raw, hub


def _select_inner_adapters(
    *,
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    state: Mapping[str, Any],
    raw_branch: Mapping[str, Any],
    hub_branch: Mapping[str, Any],
    archived_task: Mapping[str, Any],
    H_step: int,
    cycle_frames: int,
    min_origin: int,
) -> dict[str, Any]:
    fit_rng = list(fold_spec["inner"]["fit_cycles"])
    val_rng = list(fold_spec["inner"]["validation_cycles"])
    edges = np.asarray(rec["edges"], dtype=np.int64)
    val_origins, val_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, val_rng, future_offset=6 * int(H_step), min_origin=int(min_origin),
    )
    saved_sel = archived_task["selection"]
    alpha_pre = float(saved_sel["alpha_inner_cal"])
    kappa_prior = float(saved_sel["kappa_prior_plain_ewma"])
    d_scale = h6_c17._fit_branch_disagreement_scale(
        raw_branch, hub_branch, state, rec, fit_rng, int(H_step), int(min_origin), alpha_pre,
    )
    cache = _prediction_cache(
        state=state, rec=rec, raw_branch=raw_branch, hub_branch=hub_branch,
        fit_cycles=fit_rng, eval_origins=val_origins, H_step=H_step, steps=6,
    )
    base_res = _residual_cache(cache, cache["hub_all"], np.asarray(state["x"]), H_step)
    base_dual = _dual_gate(
        residual=base_res, eval_origins=val_origins, alpha_pre=alpha_pre,
        d_scale_alpha=d_scale, kappa_prior=kappa_prior, cycle_frames=cycle_frames, H_step=H_step,
    )
    target_val = np.concatenate([np.asarray(state["x"])[val_origins + j * int(H_step)] for j in (4, 5, 6)], axis=1)
    s0, s1 = h6_c11b.WINDOWS["W_46"]
    adapt_start = max(int(edges[int(fit_rng[1])]), 2 * int(H_step))
    clip_limit = 3.0 * np.asarray(state["huber"]["sig_fit"], dtype=np.float64)
    o_tape, o_residuals = anchor_residual_tape(
        state["o"], state["s"], H_step, float(state["huber"]["alpha"]), state["huber"]["thr"],
    )
    weights_by_eta = {
        float(eta): _weight_stream_from_tape(
            tape_origins=o_tape, residuals=o_residuals, eval_origins=cache["all_origins"],
            adapt_start_frame=adapt_start, H_step=H_step, eta=eta, clip_limit=clip_limit,
        )
        for eta in ETA_GRID
    }

    best: dict[str, tuple[float, float, float]] = {}
    for kind, mode in (("AnchorOffset", "offset"), ("AnchorDrift", "drift")):
        best_key: tuple[float, float, float] | None = None
        selected: tuple[float, float, float] | None = None
        for eta in ETA_GRID:
            hub_adapted = apply_anchor_correction(cache["hub_all"], weights_by_eta[float(eta)], mode)
            res_adapted = _residual_cache(cache, hub_adapted, np.asarray(state["x"]), H_step)
            dual_adapted = _dual_gate(
                residual=res_adapted, eval_origins=val_origins, alpha_pre=alpha_pre,
                d_scale_alpha=d_scale, kappa_prior=kappa_prior, cycle_frames=cycle_frames, H_step=H_step,
            )
            for kappa_beta in (4.0, 1.0, 0.25):
                gated = _beta_gate(
                    noadapt=base_dual, adapted=dual_adapted,
                    stream_origins=cache["stream_origins"], eval_origins=val_origins,
                    cycle_frames=cycle_frames, H_step=H_step, kappa_beta=kappa_beta,
                )
                mse = float(h6_c4._cycle_equal_mse(
                    target_val, gated["pred_blend"][:, s0:s1], val_cids, val_rng,
                ))
                if best_key is None or mse < best_key[0] - 1e-12:
                    best_key, selected = (mse, float(eta), -float(kappa_beta)), (float(eta), float(kappa_beta), mse)
        if selected is None:
            raise h6_core.H6Failure(f"no C18 {kind} inner candidate", "selection_failure")
        best[kind] = selected

    return {
        "adapt_start_frame": adapt_start,
        "alpha_pre": alpha_pre,
        "kappa_prior": kappa_prior,
        "d_scale_alpha_in": float(d_scale),
        "selected": {
            name: {"eta": value[0], "kappa_beta": value[1], "inner_val_w46_mse": value[2], "candidates": len(ETA_GRID) * len(KAPPA_BETA_GRID)}
            for name, value in best.items()
        },
    }


def _score_pair(
    candidate: Mapping[str, Any], reference: Mapping[str, Any], test_cycles: Sequence[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for win in WINDOWS:
        cand = candidate[win]
        ref = reference[win]
        per_cycle: dict[str, Any] = {}
        for cycle in range(int(test_cycles[0]), int(test_cycles[1])):
            key = str(cycle)
            c_row, r_row = cand["per_cycle"][key], ref["per_cycle"][key]
            per_cycle[key] = {
                "origin_count": int(c_row["origin_count"]),
                "delta_trace_S_E": float(c_row["trace_S_E"] - r_row["trace_S_E"]),
                "delta_trace_D_mean": float(c_row["trace_D_mean"] - r_row["trace_D_mean"]),
                "delta_trace_centered": float(c_row["trace_centered"] - r_row["trace_centered"]),
            }
        cand_summary, ref_summary = cand["cycle_equal_summary"], ref["cycle_equal_summary"]
        delta_se = float(cand_summary["trace_S_E"] - ref_summary["trace_S_E"])
        out[win] = {
            "n_origins": int(sum(v["origin_count"] for v in cand["per_cycle"].values())),
            "delta_trace_S_E": delta_se,
            "delta_trace_D_mean": float(cand_summary["trace_D_mean"] - ref_summary["trace_D_mean"]),
            "delta_trace_centered": float(cand_summary["trace_centered"] - ref_summary["trace_centered"]),
            "relative_delta_pct": float(100.0 * delta_se / max(abs(float(ref_summary["trace_S_E"])), 1e-12)),
            "per_cycle": per_cycle,
        }
    return out


def _ordttt_reconstructed(archived_task: Mapping[str, Any]) -> dict[str, Any]:
    bias_score = archived_task["arms"]["Linear_PlainBias"]
    delta = archived_task["paired_contrasts"]["Linear_PlainBias__minus__OrdTTT"]
    out: dict[str, Any] = {}
    for win in WINDOWS:
        base, paired = bias_score[win], delta[win]
        per_cycle: dict[str, Any] = {}
        for cycle, row in base["per_cycle"].items():
            drow = paired["per_cycle"][str(cycle)]
            per_cycle[str(cycle)] = {
                "origin_count": int(row["origin_count"]),
                "trace_S_E": float(row["trace_S_E"] - drow["delta_trace_S_E"]),
                "trace_D_mean": float(row["trace_D_mean"] - drow["delta_trace_D_mean"]),
                "trace_centered": float(row["trace_centered"] - drow["delta_trace_centered"]),
            }
        summary = {
            metric: float(base["cycle_equal_summary"][metric] - paired["delta_" + metric])
            for metric in ("trace_S_E", "trace_D_mean", "trace_centered")
        }
        out[win] = {"cycle_equal_summary": summary, "per_cycle": per_cycle}
    return out


def _validate_noadapt_replay(replayed: Mapping[str, Any], archived: Mapping[str, Any]) -> dict[str, float]:
    max_diff: dict[str, float] = {}
    for win in WINDOWS:
        for metric in ("trace_S_E", "trace_D_mean", "trace_centered"):
            left = float(replayed[win]["cycle_equal_summary"][metric])
            right = float(archived[win]["cycle_equal_summary"][metric])
            diff = abs(left - right)
            max_diff[f"{win}.{metric}"] = diff
            if not np.isclose(left, right, atol=NOADAPT_REPLAY_ATOL, rtol=5e-6):
                raise h6_core.H6Failure(
                    f"C18 no-adapt replay differs from archived C17 PlainEWMA ({win}/{metric}: {diff:.3g})",
                    "replay_mismatch",
                )
    return max_diff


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
    if test_origins.size == 0:
        raise h6_core.H6Failure("empty C18 common test origin set", "support_failure")

    support_sha = hashlib.sha256(np.ascontiguousarray(test_origins, dtype=np.int64).tobytes()).hexdigest()
    saved_support = {
        "H_step": int(archived_task["H_step"]),
        "cycle_frames": int(archived_task["cycle_frames"]),
        "test_cycles": [int(v) for v in archived_task["test_cycles"]],
        "n_test_origins": int(archived_task["n_test_origins"]),
        "test_origin_sha256": str(archived_task["test_origin_sha256"]),
        "test_origin_count_by_cycle": {str(k): int(v) for k, v in archived_task["test_origin_count_by_cycle"].items()},
    }
    current_support = {
        "H_step": Hs,
        "cycle_frames": cycle_frames,
        "test_cycles": test_cycles,
        "n_test_origins": int(test_origins.size),
        "test_origin_sha256": support_sha,
        "test_origin_count_by_cycle": {str(k): int(v) for k, v in test_per_cycle.items()},
    }
    if current_support != saved_support:
        raise h6_core.H6Failure("C18 Fold-2 test support differs from archived C17", "support_mismatch")
    if int(rec["channels"]) != int(archived_task["channels"]):
        raise h6_core.H6Failure("C18 channel count differs from archived C17", "reference_mismatch")

    # This is the unchanged final fit-only chart/decomposition; the archived final operators are replayed.
    final_state = h6_c17._fit_chart_and_huber(rec, fit_final, cycle_frames)
    coeff = archived_task["linear_coefficients"]
    raw_branch = coeff["raw"]
    hub_branch = coeff["huber_s"]
    saved_selection = archived_task["selection"]
    inner_state = h6_c17._fit_chart_and_huber(rec, fold_spec["inner"]["fit_cycles"], cycle_frames)
    inner_raw, inner_hub = _inner_fit_models(
        rec=rec,
        state=inner_state,
        fit_cycles=fold_spec["inner"]["fit_cycles"],
        H_step=Hs,
        min_origin=min_origin,
        eta_raw=float(saved_selection["eta_raw"]["selected_eta"]),
        eta_huber=float(saved_selection["eta_huber_reconstructed_x"]["selected_eta"]),
    )
    selection = _select_inner_adapters(
        rec=rec,
        fold_spec=fold_spec,
        state=inner_state,
        raw_branch=inner_raw,
        hub_branch=inner_hub,
        archived_task=archived_task,
        H_step=Hs,
        cycle_frames=cycle_frames,
        min_origin=min_origin,
    )
    del inner_state, inner_raw, inner_hub

    final_cache = _prediction_cache(
        state=final_state,
        rec=rec,
        raw_branch=raw_branch,
        hub_branch=hub_branch,
        fit_cycles=fit_final,
        eval_origins=test_origins,
        H_step=Hs,
        steps=8,
    )
    alpha_pre = float(saved_selection["alpha_final"])
    d_scale = float(saved_selection["d_scale_alpha_final"])
    kappa_prior = float(saved_selection["kappa_prior_plain_ewma"])
    base_res = _residual_cache(final_cache, final_cache["hub_all"], np.asarray(final_state["x"]), Hs)
    noadapt_dual = _dual_gate(
        residual=base_res,
        eval_origins=test_origins,
        alpha_pre=alpha_pre,
        d_scale_alpha=d_scale,
        kappa_prior=kappa_prior,
        cycle_frames=cycle_frames,
        H_step=Hs,
    )
    arm_predictions: dict[str, np.ndarray] = {"NoAdapt": noadapt_dual["pred_blend"]}
    beta_values: dict[str, np.ndarray] = {"NoAdapt": np.zeros(test_origins.size, dtype=np.float64)}
    alpha_values: dict[str, np.ndarray] = {"NoAdapt": np.asarray(noadapt_dual["alpha_3d_eval"], dtype=np.float64)}
    weights_used: dict[str, np.ndarray] = {}
    fit_final_end = int(edges[int(fit_final[1])])
    adapt_start = max(fit_final_end, 2 * Hs)
    clip_limit = 3.0 * np.asarray(final_state["huber"]["sig_fit"], dtype=np.float64)
    observer_tape, observer_residuals = anchor_residual_tape(
        final_state["o"], final_state["s"], Hs,
        float(final_state["huber"]["alpha"]), final_state["huber"]["thr"],
    )
    chosen_etas = {
        "AnchorOffset": float(selection["selected"]["AnchorOffset"]["eta"]),
        "AnchorDrift": float(selection["selected"]["AnchorDrift"]["eta"]),
    }
    weight_cache: dict[float, np.ndarray] = {}
    for kind, eta in chosen_etas.items():
        if eta not in weight_cache:
            weight_cache[eta] = _weight_stream_from_tape(
                tape_origins=observer_tape,
                residuals=observer_residuals,
                eval_origins=final_cache["all_origins"],
                adapt_start_frame=adapt_start,
                H_step=Hs,
                eta=eta,
                clip_limit=clip_limit,
            )
        weights_used[kind] = weight_cache[eta]
        mode = "offset" if kind == "AnchorOffset" else "drift"
        hub_adapted = apply_anchor_correction(final_cache["hub_all"], weights_used[kind], mode)
        adapted_res = _residual_cache(final_cache, hub_adapted, np.asarray(final_state["x"]), Hs)
        dual_adapted = _dual_gate(
            residual=adapted_res,
            eval_origins=test_origins,
            alpha_pre=alpha_pre,
            d_scale_alpha=d_scale,
            kappa_prior=kappa_prior,
            cycle_frames=cycle_frames,
            H_step=Hs,
        )
        alpha_values[kind] = np.asarray(dual_adapted["alpha_3d_eval"], dtype=np.float64)
        gate = _beta_gate(
            noadapt=noadapt_dual,
            adapted=dual_adapted,
            stream_origins=final_cache["stream_origins"],
            eval_origins=test_origins,
            cycle_frames=cycle_frames,
            H_step=Hs,
            kappa_beta=float(selection["selected"][kind]["kappa_beta"]),
        )
        arm_predictions[kind] = gate["pred_blend"]
        beta_values[kind] = np.asarray(gate["beta_ttt_u"], dtype=np.float64)

    targets = np.concatenate([np.asarray(final_state["x"])[test_origins + (j + 1) * Hs] for j in range(8)], axis=1)
    arms = {
        name: h6_c8.score_deterministic_windows(
            pred_24=arm_predictions[name], tgt_24=targets, cids=test_cids, cycle_range=test_cycles,
        )
        for name in ARM_NAMES
    }
    for name, score in arms.items():
        for win in WINDOWS:
            observed = {str(k): int(v["origin_count"]) for k, v in score[win]["per_cycle"].items()}
            if observed != current_support["test_origin_count_by_cycle"]:
                raise h6_core.H6Failure(f"C18 {name}/{win} support differs from archived C17", "support_mismatch")

    archived_noadapt = archived_task["arms"]["Linear_PlainEWMA"]
    replay_diff = _validate_noadapt_replay(arms["NoAdapt"], archived_noadapt)
    archived_bias = archived_task["arms"]["Linear_PlainBias"]
    ordttt = _ordttt_reconstructed(archived_task)
    references = {
        "C17_Linear_PlainEWMA": archived_noadapt,
        "C17_Linear_PlainBias": archived_bias,
        "C17_OrdTTT_reconstructed": ordttt,
    }
    comparisons: dict[str, Any] = {}
    for arm_name, score in arms.items():
        for ref_name, reference in references.items():
            comparisons[f"{arm_name}__minus__{ref_name}"] = _score_pair(score, reference, test_cycles)
    for lhs, rhs in (
        ("AnchorDrift", "NoAdapt"),
        ("AnchorDrift", "AnchorOffset"),
        ("AnchorOffset", "NoAdapt"),
    ):
        comparisons[f"{lhs}__minus__{rhs}"] = _score_pair(arms[lhs], arms[rhs], test_cycles)

    selected = selection["selected"]
    active = {
        name: {
            "eta": float(chosen_etas[name]),
            "eta_nonzero": bool(chosen_etas[name] > 0.0),
            "kappa_beta": float(selected[name]["kappa_beta"]),
            "beta_active_count": int(np.count_nonzero(beta_values[name] > 0.0)),
            "beta_positive_count": int(np.count_nonzero(beta_values[name] > 0.0)),
            "beta_mean": float(np.mean(beta_values[name])) if beta_values[name].size else 0.0,
            "beta_max": float(np.max(beta_values[name])) if beta_values[name].size else 0.0,
            "weight_active_origin_count": int(np.count_nonzero(np.linalg.norm(weights_used[name], axis=1) > 0.0)),
            "weight_norm_max": float(np.max(np.linalg.norm(weights_used[name], axis=1))) if weights_used[name].size else 0.0,
        }
        for name in chosen_etas
    }
    active["NoAdapt"] = {
        "eta": 0.0,
        "eta_nonzero": False,
        "kappa_beta": None,
        "beta_active_count": 0,
        "beta_positive_count": 0,
        "beta_mean": 0.0,
        "beta_max": 0.0,
        "weight_active_origin_count": 0,
        "weight_norm_max": 0.0,
    }
    start_idx = int(np.searchsorted(final_cache["all_origins"], adapt_start))
    if start_idx < len(final_cache["all_origins"]) and int(final_cache["all_origins"][start_idx]) == adapt_start:
        start_weight_norms = {
            name: float(np.linalg.norm(weights_used[name][start_idx])) for name in chosen_etas
        }
    else:
        start_weight_norms = {name: 0.0 for name in chosen_etas}
    warmup_receipt = {
        "inner_adapt_start_frame": int(selection["adapt_start_frame"]),
        "final_fit_end_frame": fit_final_end,
        "guard_frames": 2 * Hs,
        "outer_adapt_start_frame": adapt_start,
        "matches_final_fit_clock": adapt_start == max(fit_final_end, 2 * Hs),
        "first_observer_weight_norm_at_outer_start": start_weight_norms,
        "first_test_origin": int(test_origins[0]),
        "first_test_alpha": {name: float(values[0]) for name, values in alpha_values.items()},
        "first_test_beta": {name: float(values[0]) for name, values in beta_values.items()},
        "first_test_gated_prediction_sha256": {
            name: hashlib.sha256(np.ascontiguousarray(pred[0], dtype=np.float64).tobytes()).hexdigest()
            for name, pred in arm_predictions.items()
        },
    }
    task = {
        "status": "ok",
        "record_id": str(rec["record_id"]),
        "fold": 2,
        "group": str(group_id),
        "cohort": str(cohort),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": Hs,
        "cycle_frames": cycle_frames,
        "n_blocks_total": int(rec["n_cycles"]),
        "channels": int(rec["channels"]),
        "final_fit_cycles": [int(v) for v in fit_final],
        "adapt_start_frame": adapt_start,
        "fit_final_end_frame": fit_final_end,
        "adapt_start_receipt": warmup_receipt,
        "test_cycles": test_cycles,
        "n_test_origins": int(test_origins.size),
        "test_origin_sha256": support_sha,
        "test_origin_count_by_cycle": current_support["test_origin_count_by_cycle"],
        "reference_support_check": {
            "archived_c17_task_key": f"{rec['record_id']}_fold_2",
            "exact_fold2_support_match": True,
            "noadapt_replay_max_abs_metric_difference": replay_diff,
            "noadapt_replay_tolerance": NOADAPT_REPLAY_ATOL,
            "ordttt_comparison": "reconstructed from archived C17 Linear_PlainBias score minus archived paired delta; not asserted byte-identical",
        },
        "selection": {
            "archived_eta_raw": float(saved_selection["eta_raw"]["selected_eta"]),
            "archived_eta_huber": float(saved_selection["eta_huber_reconstructed_x"]["selected_eta"]),
            "alpha_prior": alpha_pre,
            "d_scale_alpha_final": d_scale,
            "kappa_prior_plain_ewma": kappa_prior,
            "inner_adapt_start_frame": int(selection["adapt_start_frame"]),
            "inner": selection["selected"],
            "inner_d_scale_alpha_reconstructed": float(selection["d_scale_alpha_in"]),
        },
        "online_activity": active,
        "arms": arms,
        "paired_contrasts": comparisons,
    }
    if extra_meta:
        task.update(dict(extra_meta))
    del final_state, final_cache, noadapt_dual, base_res, arm_predictions, weights_used, weight_cache
    gc.collect()
    return task


def _empty_group_payload(group_id: str, c17_payload: Mapping[str, Any], c17_path: Path, c17_sha: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "status": "partial",
        "group": str(group_id),
        "fold": 2,
        "cohort": str(c17_payload.get("cohort", "Toyoshima_exposed_external" if group_id == h6_c17.TOY_GROUP_KEY else "unknown")),
        "protocol_lock": frozen_protocol_descriptor(),
        "source_reference": {"path": c17_path.name, "sha256": c17_sha},
        "membership": {"record_ids": [], "n_records_expected": 0},
        "task_coverage": {"expected": 0, "completed": 0, "failed_or_partial": 0},
        "tasks": {},
        "summary": {},
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _summarize_units(tasks: Mapping[str, Any], unit_key: str) -> dict[str, Any]:
    ok = [task for task in tasks.values() if task.get("status") == "ok"]
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for task in ok:
        uid = str(task.get(unit_key, task["record_id"]))
        grouped.setdefault(uid, []).append(task)
    per_unit: dict[str, Any] = {}
    comparison_names = sorted({name for task in ok for name in task["paired_contrasts"]})
    for uid, picks in sorted(grouped.items()):
        arm_metrics: dict[str, Any] = {}
        for arm in ARM_NAMES:
            arm_metrics[arm] = {}
            for win in WINDOWS:
                arm_metrics[arm][win] = {
                    metric: float(np.mean([
                        task["arms"][arm][win]["cycle_equal_summary"][metric] for task in picks
                    ]))
                    for metric in ("trace_S_E", "trace_D_mean", "trace_centered")
                }
        paired: dict[str, Any] = {}
        for name in comparison_names:
            paired[name] = {}
            for win in WINDOWS:
                vals = [task["paired_contrasts"][name][win] for task in picks]
                paired[name][win] = {
                    metric: float(np.mean([val[metric] for val in vals]))
                    for metric in ("delta_trace_S_E", "delta_trace_D_mean", "delta_trace_centered")
                }
        per_unit[uid] = {
            "n_record_tasks": len(picks),
            "arms": arm_metrics,
            "paired_contrasts": paired,
        }

    comparisons: dict[str, Any] = {}
    for name in comparison_names:
        comparisons[name] = {}
        for win in WINDOWS:
            vals = [row["paired_contrasts"][name][win] for row in per_unit.values()]
            delta = np.asarray([v["delta_trace_S_E"] for v in vals], dtype=np.float64)
            positive = delta[delta > 0.0]
            n = int(delta.size)
            comparisons[name][win] = {
                "n_units": n,
                "wins": int(np.count_nonzero(delta < 0.0)),
                "zeros": int(np.count_nonzero(delta == 0.0)),
                "losses": int(np.count_nonzero(delta > 0.0)),
                "mean_delta_trace_S_E": float(np.mean(delta)) if n else 0.0,
                "mean_delta_trace_D_mean": float(np.mean([v["delta_trace_D_mean"] for v in vals])) if n else 0.0,
                "mean_delta_trace_centered": float(np.mean([v["delta_trace_centered"] for v in vals])) if n else 0.0,
                "positive_delta_count": int(positive.size),
                "positive_delta_mean": float(np.mean(positive)) if positive.size else 0.0,
                "positive_delta_max": float(np.max(positive)) if positive.size else 0.0,
            }
    activity: dict[str, Any] = {}
    for policy in ("AnchorOffset", "AnchorDrift"):
        selected = [task["online_activity"][policy] for task in ok]
        activity[policy] = {
            "n_tasks": len(selected),
            "eta_nonzero_task_count": int(sum(row["eta_nonzero"] for row in selected)),
            "beta_active_task_count": int(sum(row["beta_active_count"] > 0 for row in selected)),
            "beta_active_origin_total": int(sum(row["beta_active_count"] for row in selected)),
            "beta_positive_origin_total": int(sum(row["beta_positive_count"] for row in selected)),
            "weight_active_task_count": int(sum(row["weight_active_origin_count"] > 0 for row in selected)),
            "weight_active_origin_total": int(sum(row["weight_active_origin_count"] for row in selected)),
        }
    return {
        "unit_key": unit_key,
        "n_units": len(per_unit),
        "n_record_tasks": len(ok),
        "per_unit": per_unit,
        "mean_arm_scores": {
            arm: {
                win: {
                    metric: float(np.mean([row["arms"][arm][win][metric] for row in per_unit.values()])) if per_unit else 0.0
                    for metric in ("trace_S_E", "trace_D_mean", "trace_centered")
                }
                for win in WINDOWS
            }
            for arm in ARM_NAMES
        },
        "paired_unit_equal": comparisons,
        "selection_and_activity_counts": activity,
    }


def _refresh_group_payload(payload: dict[str, Any], record_ids: Sequence[str]) -> None:
    tasks = payload["tasks"]
    completed = sum(task.get("status") == "ok" for task in tasks.values())
    expected = int(len(record_ids))
    payload["membership"]["record_ids"] = [str(v) for v in record_ids]
    payload["membership"]["n_records_expected"] = expected
    payload["task_coverage"] = {"expected": expected, "completed": int(completed), "failed_or_partial": expected - int(completed)}
    payload["status"] = "complete" if completed == expected and all(f"{rid}_fold_2" in tasks and tasks[f"{rid}_fold_2"].get("status") == "ok" for rid in record_ids) else "partial"
    if payload["group"] == h6_c17.TOY_GROUP_KEY:
        strata: dict[str, Any] = {}
        for anesthesia, label in ((0, "awake_anesthesia_0"), (1, "anesthesia_1")):
            picks = {key: task for key, task in tasks.items() if task.get("status") == "ok" and int(task.get("anesthesia", -1)) == anesthesia}
            strata[label] = {
                "record_equal": _summarize_units(picks, "record_id"),
                "animal_equal": _summarize_units(picks, "animal_id"),
            }
        payload["summary_by_anesthesia"] = strata
        ok = [task for task in tasks.values() if task.get("status") == "ok"]
        payload["membership"].update({
            "awake_record_count_expected": 7,
            "awake_animal_count_expected": 6,
            "anesthesia_record_count_expected": 8,
            "anesthesia_animal_count_expected": 8,
            "awake_record_count_observed": sum(int(t.get("anesthesia", -1)) == 0 for t in ok),
            "awake_animal_count_observed": len({str(t.get("animal_id")) for t in ok if int(t.get("anesthesia", -1)) == 0}),
            "anesthesia_record_count_observed": sum(int(t.get("anesthesia", -1)) == 1 for t in ok),
            "anesthesia_animal_count_observed": len({str(t.get("animal_id")) for t in ok if int(t.get("anesthesia", -1)) == 1}),
        })
    else:
        payload["summary"] = _summarize_units(tasks, "record_id")


def _load_c17_sources(group_id: str) -> tuple[dict[str, Any], dict[str, Any], Path, str, dict[str, Any] | None]:
    index = h6_core.strict_json_load(h6_c17.DEFAULT_INDEX)
    meta = index.get("groups", {}).get(group_id)
    if not isinstance(meta, Mapping) or meta.get("status") != "complete":
        raise h6_core.H6Failure(f"C17 group index is not complete: {group_id}", "missing_reference_artifact")
    path = ROUND_DIR / str(meta["output_path"])
    digest = h6_core.sha256_file(path)
    if digest != str(meta["sha256"]):
        raise h6_core.H6Failure(f"C17 group hash mismatch: {group_id}", "reference_hash_mismatch")
    payload = h6_core.strict_json_load(path)
    if payload.get("status") != "complete":
        raise h6_core.H6Failure(f"C17 group output is not complete: {group_id}", "missing_reference_artifact")
    refs = h6_c17._toy_references() if group_id == h6_c17.TOY_GROUP_KEY else None
    return index, payload, path, digest, refs


def _run_group(group_id: str, out_dir: Path, limit_new_records: int | None = None) -> dict[str, Any]:
    c17_index, c17_payload, c17_path, c17_digest, toy_refs = _load_c17_sources(group_id)
    record_ids = h6_c17._sort_ids([str(task["record_id"]) for task in c17_payload["tasks"].values() if int(task.get("fold", -1)) == 2])
    if len(record_ids) != int(c17_index["groups"][group_id]["expected_tasks"]) // 2:
        raise h6_core.H6Failure(f"C17 Fold-2 membership count mismatch: {group_id}", "reference_mismatch")
    output = out_dir / f"c18_anchor_observer_{group_id}.json"
    if output.is_file():
        payload = h6_core.strict_json_load(output)
        if payload.get("schema") != SCHEMA or payload.get("protocol_lock", {}).get("protocol_sha256") != frozen_protocol_descriptor()["protocol_sha256"]:
            raise h6_core.H6Failure(f"existing C18 output has a different protocol: {group_id}", "protocol_mismatch")
        if payload.get("source_reference", {}).get("sha256") != c17_digest:
            raise h6_core.H6Failure(f"existing C18 output has a different C17 source: {group_id}", "reference_hash_mismatch")
    else:
        payload = _empty_group_payload(group_id, c17_payload, c17_path, c17_digest)
    payload["source_reference"] = {"path": c17_path.name, "sha256": c17_digest}
    payload["c17_index_sha256"] = h6_core.sha256_file(h6_c17.DEFAULT_INDEX)
    payload["membership"]["record_ids"] = record_ids
    payload["membership"]["n_records_expected"] = len(record_ids)
    refs_tasks = c17_payload["tasks"]
    manifest_rows = h6_c17.h6_late.load_manifest_records() if group_id == h6_c17.TOY_GROUP_KEY else None
    b1_proto = None
    if group_id == h6_c17.TOY_GROUP_KEY:
        b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
        if toy_refs is None:
            raise h6_core.H6Failure("missing C13/C14 Toy references", "missing_reference_artifact")
        if record_ids != toy_refs["record_ids"]:
            raise h6_core.H6Failure("C18 Toy record membership differs from saved C13/C14 set", "reference_mismatch")

    processed = 0
    total = len(record_ids)
    for index_no, rid in enumerate(record_ids, 1):
        key = f"{rid}_fold_2"
        previous = payload["tasks"].get(key)
        if isinstance(previous, Mapping) and previous.get("status") == "ok":
            continue
        if limit_new_records is not None and processed >= int(limit_new_records):
            break
        processed += 1
        old_task = refs_tasks.get(key)
        if not isinstance(old_task, Mapping) or old_task.get("status") != "ok":
            reason = "archived C17 Fold-2 task missing or failed"
            payload["tasks"][key] = {"status": "failed", "record_id": rid, "fold": 2, "failure_class": "ReferenceFailure", "failure_reason": reason}
            print(f"[C18 {group_id} {index_no}/{total}] record={rid} failed: {reason}", flush=True)
        else:
            try:
                if group_id == h6_c17.TOY_GROUP_KEY:
                    rec, extra = h6_c17._load_toy_record(rid, manifest_rows, b1_proto)
                    fold_spec = h6_c17._toy_fold_spec(b1_proto, 2, int(rec["n_cycles"]))
                    cohort = "Toyoshima"
                    metadata = {**extra, "unit_id": str(extra["animal_id"])}
                else:
                    config = h6_c17.STAGEIII_GROUPS[group_id]
                    rec = h6_c17._load_stage_record(group_id, rid, config)
                    fold_spec = h6_c17.h6_c15.build_fold_spec(2, int(rec["n_cycles"]))
                    cohort = str(config["cohort"])
                    metadata = {"unit_id": str(rid)}
                print(f"[C18 {group_id} {index_no}/{total}] record={rid} fold=2", flush=True)
                task = _evaluate_record_fold(
                    rec=rec,
                    archived_task=old_task,
                    fold_spec=fold_spec,
                    group_id=group_id,
                    cohort=cohort,
                    extra_meta=metadata,
                )
                payload["tasks"][key] = task
                primary = task["arms"]["AnchorDrift"]["W_46"]["cycle_equal_summary"]["trace_S_E"]
                print(f"   n={task['n_test_origins']} AnchorDrift.W46={primary:.6f}", flush=True)
                del rec, task
            except Exception as exc:
                reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
                payload["tasks"][key] = {
                    "status": "failed",
                    "record_id": rid,
                    "fold": 2,
                    "failure_class": type(exc).__name__,
                    "failure_reason": reason,
                }
                print(f"   failed ({type(exc).__name__}): {reason}", flush=True)
        _refresh_group_payload(payload, record_ids)
        _write_json_atomic(output, payload)
        gc.collect()
    _refresh_group_payload(payload, record_ids)
    _write_json_atomic(output, payload)
    return payload


def _index_entry(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": str(payload["status"]),
        "output_path": path.name,
        "sha256": h6_core.sha256_file(path),
        "expected_tasks": int(payload["task_coverage"]["expected"]),
        "completed_tasks": int(payload["task_coverage"]["completed"]),
        "failed_or_partial": int(payload["task_coverage"]["failed_or_partial"]),
    }


def run_all(group_ids: Sequence[str], out_dir: Path = DEFAULT_OUT_DIR, limit_new_records: int | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol = frozen_protocol_descriptor()
    if (out_dir / DEFAULT_INDEX.name).is_file():
        index = h6_core.strict_json_load(out_dir / DEFAULT_INDEX.name)
        if index.get("schema") != INDEX_SCHEMA or index.get("protocol_lock", {}).get("protocol_sha256") != protocol["protocol_sha256"]:
            index = {"schema": INDEX_SCHEMA, "status": "running", "protocol_lock": protocol, "groups": {}}
    else:
        index = {"schema": INDEX_SCHEMA, "status": "running", "protocol_lock": protocol, "groups": {}}
    index["status"] = "running"
    index["expected_total_tasks"] = EXPECTED_TOTAL_TASKS
    _write_json_atomic(out_dir / DEFAULT_INDEX.name, index)
    for group_id in group_ids:
        start = time.perf_counter()
        try:
            payload = _run_group(group_id, out_dir, limit_new_records)
            payload["elapsed_s_last_invocation"] = float(time.perf_counter() - start)
            result_path = out_dir / f"c18_anchor_observer_{group_id}.json"
            _write_json_atomic(result_path, payload)
            index["groups"][group_id] = _index_entry(result_path, payload)
        except Exception as exc:
            reason = str(exc).splitlines()[0][:240] if str(exc) else type(exc).__name__
            index["groups"][group_id] = {"status": "blocked", "failure_class": type(exc).__name__, "failure_reason": reason}
            print(f"[C18 {group_id}] blocked ({type(exc).__name__}): {reason}", flush=True)
        index["status"] = "complete" if all(
            group in index["groups"] and index["groups"][group].get("status") == "complete" for group in GROUPS
        ) else "partial"
        _write_json_atomic(out_dir / DEFAULT_INDEX.name, index)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="C18 causal held-Huber-anchor observer experiment")
    parser.add_argument("--group", choices=GROUPS + ("all",), default="all")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit-new-records", type=int, default=None, help="process at most N not-yet-successful Fold-2 records per group")
    args = parser.parse_args()
    group_ids = list(GROUPS) if args.group == "all" else [args.group]
    index = run_all(group_ids, args.out_dir, args.limit_new_records)
    print(json.dumps(h6_core.json_safe(index), sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

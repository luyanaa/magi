"""Control Card C12: Working-Point (D_mean) vs Centered Burst (V_cen) Decomposed Gate + Blind Validation.

Resolves the structural bottlenecks exposed by C11b and the 15-record blind external validation
without adding state dimensions or generator complexity:
  1. Orthogonal Online Decomposition (Working-Point Drift D_mean vs Centered Burst Variance V_cen):
     Tracks causal 9D vector error EWMA e_bar_a, e_bar_b in R^9 to split online MSE into
     D_mean = ||e_bar||^2 and V_cen = max(L - D_mean, 0). When centered burst ratio
     b_cen = 0.5 * (V_cen_a + V_cen_b) / d_scale exceeds B_CEN_THRESH_C12 = 3.2, effective
     prior noise scale inflates cubically (scale_eff = d_scale * (b_cen / 3.2)^3) to prevent
     high-energy within-cycle AC bursts (e.g., Animal 6, Awake Animal 17 19_fold_1 Cycle 12) from
     unlocking a 6H out-of-phase gate flip.
  2. Prior-Regret Filtering & Expanded Drift Surprise Relaxation Grid:
     Suppresses surprise if |w* - w0| < 0.05 or relative prior regret < 0.03 (so benign fluctuations
     around an already near-optimal prior never trigger unlocking), lowers surprise dead zone on
     non-burst regimes to SURP_THRESH_C12 = 0.45 with GAMMA_SURP_GRID_C12 = (0.0, 16.0, 64.0, 512.0),
     and keeps coupling/fast-weight gates (w_zeta_u, beta_ttt_u) on their residual scale (0.50).

Supports two strictly separated execution stages:
  --stage c12   : Benchmark cohort (records 2, 4, 5, 6, 7; H=29) anchored to saved C4/C5/C6/C8/C10/C11/C11b.
  --stage blind : Single-shot frozen-protocol blind external validation across all 15 unexposed
                  Toyoshima recordings, stratified by anesthesia and independent animal unit.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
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
import h6_c5_ito_consistent_state_card as h6_c5
import h6_c6_gated_multiscale_ito_card as h6_c6
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c9_self_contained_kimi_ttt_card as h6_c9
import h6_c10_closed_loop_fullz_ttt_card as h6_c10
import h6_c11_closed_loop_surprise_ttt_card as h6_c11
import h6_c11b_surprise_prior_blind_card as h6_c11b
import h6_late_path_replication_card as h6_late

from h6_c11b_surprise_prior_blind_card import (
    BLIND_ANESTHESIA_RECORDS,
    BLIND_AWAKE_RECORDS,
    WINDOWS,
    _fit_from_scratch_backbones_and_refs,
    _run_c11b_branch_stream_step,
    compute_surprise_adaptive_gate_step,
    fit_c11b_z_operator_step,
    physical_step_frames,
    rollout_c11b_macro_ode_step,
)

DEFAULT_C12_RESULTS = ROUND_DIR / "c12_inphase_structural_results.json"
DEFAULT_C12_BLIND_RESULTS = ROUND_DIR / "c12_blind_external_results.json"

# Frozen C12 Structural Gate & Anti-Overfit Protocol
TAU_GATE_C12 = 2.0
SURP_THRESH_C12 = 0.45
B_CEN_THRESH_C12 = 3.2
PRIOR_REGRET_MIN_DELTA_W_C12 = 0.05
PRIOR_REGRET_MIN_REL_C12 = 0.03
ZETA_BETA_SURP_THRESH_C12 = 0.50

KAPPA_PRIOR_GRID_C12 = (4.0, 16.0)
GAMMA_SURP_GRID_C12 = (0.0, 16.0, 64.0, 512.0)
KAPPA_ZETA_GRID_C12 = (0.25, 1.0, 4.0)
ETA_S_GRID_C12 = (0.0, 0.05, 0.15)
ETA_H_GRID_C12 = (0.0, 0.05, 0.15)
KAPPA_BETA_GRID_C12 = (0.25, 1.0, 4.0)
BETA_PRIOR_WEIGHT_C12 = 0.0
C_SH_MODES_C12 = ("step1",)
LAM_SH_GRID_C12 = (0.05, 0.25, 1.0, 5.0, 25.0)
ZETA_GRID_C12 = (0.0, 0.25, 0.50, 0.75, 1.0)

ARM_ORDER_C12 = (
    "C12_Arm1_3D_Frozen",
    "C12_Arm2_AntiOverfitCL_SelfZ_Frozen",
    "C12_Arm3_Decomposed_StructuralGate",
    "C12_Arm4_Full_Structural_SelfVal_KimiTTT",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return deterministic JSON descriptor + SHA256 lock of the frozen C12 protocol."""
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c12_protocol_lock.v1",
        "macro_step_rule": "round(5.0 * rate_hz) == 29 at 5.71 Hz",
        "tau_gate_cycles": TAU_GATE_C12,
        "surp_thresh": SURP_THRESH_C12,
        "b_cen_thresh": B_CEN_THRESH_C12,
        "prior_regret_filter": {
            "min_delta_w": PRIOR_REGRET_MIN_DELTA_W_C12,
            "min_rel_regret": PRIOR_REGRET_MIN_REL_C12,
        },
        "zeta_beta_surp_thresh": ZETA_BETA_SURP_THRESH_C12,
        "kappa_prior_grid": list(KAPPA_PRIOR_GRID_C12),
        "gamma_surp_grid": list(GAMMA_SURP_GRID_C12),
        "kappa_zeta_grid": list(KAPPA_ZETA_GRID_C12),
        "eta_s_grid": list(ETA_S_GRID_C12),
        "eta_h_grid": list(ETA_H_GRID_C12),
        "kappa_beta_grid": list(KAPPA_BETA_GRID_C12),
        "beta_prior_weight": BETA_PRIOR_WEIGHT_C12,
        "d_scale_beta_mode": "causal_running_prefix_mean",
        "c_sh_modes": list(C_SH_MODES_C12),
        "lam_sh_grid": list(LAM_SH_GRID_C12),
        "zeta_grid": list(ZETA_GRID_C12),
        "eta_backbone_grid": [float(v) for v in h6_core.b1_core.ETA_GRID],
        "nl_lambda_grid": [float(v) if math.isfinite(float(v)) else "inf" for v in h6_c4.NL_LAMBDA_GRID],
        "gate_alpha_grid": [float(v) for v in h6_c6.GATE_ALPHA_GRID],
        "blind_awake_records": list(BLIND_AWAKE_RECORDS),
        "blind_anesthesia_records": list(BLIND_ANESTHESIA_RECORDS),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


# --------------------------------------------------------------------------------------
# 1. Working-Point vs Centered-Burst Structural Gate + Dual/Beta TTT
# --------------------------------------------------------------------------------------
def compute_c12_structural_gate_step(
    *,
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    e_a_stream: np.ndarray,
    e_b_stream: np.ndarray,
    err_a_sq: np.ndarray,
    err_b_sq: np.ndarray,
    err_cross: np.ndarray,
    d_scale: float,
    prior_weight_val: float,
    cycle_frames: int,
    H_step: int,
    kappa_prior: float,
    gamma_surp: float,
    cal_end_frame: int = 0,
    tau_gate_cycles: float = TAU_GATE_C12,
    surp_thresh: float = SURP_THRESH_C12,
    b_cen_thresh: float = B_CEN_THRESH_C12,
) -> np.ndarray:
    """Strictly causal convex gate w in [0,1] separating D_mean drift from V_cen AC bursts."""
    del cal_end_frame  # Unneeded without Tier 2 jump; kept for API symmetry
    Hs = int(H_step)
    n_eval = int(eval_origins.size)
    w0 = float(prior_weight_val)
    w_out = np.full(n_eval, w0, dtype=np.float64)
    if stream_origins.size == 0 or n_eval == 0:
        return w_out

    rho_gate = 0.5 ** (1.0 / (float(tau_gate_cycles) * float(cycle_frames)))
    completion_frames = stream_origins + 6 * Hs
    c_min = int(completion_frames[0])
    c_max = int(completion_frames[-1])
    comp_map = {int(completion_frames[i]): i for i in range(stream_origins.size)}

    u_max = int(np.max(eval_origins))
    eval_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_origins):
        u_int = int(u_val)
        if u_int < c_min:
            w_out[pos] = w0
        else:
            eval_lookup.setdefault(u_int, []).append(pos)

    m_acc = s_a = s_b = s_cross = 0.0
    d_vec = int(e_a_stream.shape[1]) if e_a_stream.ndim == 2 and e_a_stream.shape[0] > 0 else 9
    va = np.zeros(d_vec, dtype=np.float64)
    vb = np.zeros(d_vec, dtype=np.float64)
    scale_safe = max(float(d_scale), 1e-4)

    for tau in range(c_min, u_max + 1):
        if tau <= c_max and tau in comp_map:
            idx = comp_map[tau]
            m_acc = rho_gate * m_acc + 1.0
            s_a = rho_gate * s_a + float(err_a_sq[idx])
            s_b = rho_gate * s_b + float(err_b_sq[idx])
            s_cross = rho_gate * s_cross + float(err_cross[idx])
            va = rho_gate * va + e_a_stream[idx]
            vb = rho_gate * vb + e_b_stream[idx]

        if tau in eval_lookup:
            if m_acc <= 0.0:
                w_val = w0
            else:
                n_cyc = m_acc / float(cycle_frames)
                L_a = s_a / m_acc
                L_b = s_b / m_acc
                C_ab = s_cross / m_acc
                ea_bar = va / m_acc
                eb_bar = vb / m_acc
                Dma = float(np.dot(ea_bar, ea_bar))
                Dmb = float(np.dot(eb_bar, eb_bar))
                V_cen_mean = 0.5 * (max(L_a - Dma, 0.0) + max(L_b - Dmb, 0.0))
                b_cen = V_cen_mean / scale_safe
                burst_guard = max(1.0, b_cen / float(b_cen_thresh)) ** 3
                scale_eff = scale_safe * burst_guard

                delta_u = max(L_a + L_b - 2.0 * C_ab, 0.0)
                w_star = float(np.clip((L_a - C_ab) / max(delta_u, 1e-8), 0.0, 1.0)) if delta_u > 1e-8 else w0
                Lw0 = (1.0 - w0) ** 2 * L_a + (w0 ** 2) * L_b + 2.0 * w0 * (1.0 - w0) * C_ab
                Ls = (1.0 - w_star) ** 2 * L_a + (w_star ** 2) * L_b + 2.0 * w_star * (1.0 - w_star) * C_ab
                rel_regret = max(Lw0 - Ls, 0.0) / max(Lw0, scale_safe)

                if abs(w_star - w0) < PRIOR_REGRET_MIN_DELTA_W_C12 or rel_regret < PRIOR_REGRET_MIN_REL_C12:
                    surprise = 0.0
                else:
                    surprise = abs(L_a - L_b) / scale_eff

                ex = max(surprise - float(surp_thresh), 0.0)
                relax = float(gamma_surp) * (ex * ex)
                kappa_eff = float(kappa_prior) / (1.0 + relax)
                prior_term = kappa_eff * scale_eff
                num = n_cyc * (L_a - C_ab) + prior_term * w0
                den = n_cyc * delta_u + prior_term + 1e-8
                w_val = float(np.clip(num / den, 0.0, 1.0))
            for pos in eval_lookup[tau]:
                w_out[pos] = w_val
    return w_out


def _compute_dual_gate_c12_step(
    *,
    res_3d: Mapping[str, Any],
    res_z: Mapping[str, Any],
    eval_origins: np.ndarray,
    d_scale_alpha: float,
    d_scale_zeta: float,
    alpha_pre: float,
    zeta_pre: float,
    cycle_frames: int,
    H_step: int,
    kappa_prior: float,
    gamma_surp: float,
    kappa_zeta: float,
    cal_end_frame: int,
) -> dict[str, Any]:
    """Dual gate (alpha_u, w_zeta_u) using C12 D_mean vs V_cen structural decomposition."""
    sc3, scz = res_3d["stream_context"], res_z["stream_context"]
    st_orig = sc3["stream_origins"]

    alpha_3d_eval = compute_c12_structural_gate_step(
        eval_origins=eval_origins, stream_origins=st_orig,
        e_a_stream=sc3["e_raw_stream"], e_b_stream=sc3["e_hub_stream"],
        err_a_sq=sc3["err_raw_sq"], err_b_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
        d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_prior, gamma_surp=gamma_surp, cal_end_frame=cal_end_frame,
    )
    blend_3d_eval = (1.0 - alpha_3d_eval[:, None]) * res_3d["pred_raw"] + alpha_3d_eval[:, None] * res_3d["pred_hub"]

    alpha_z_eval = compute_c12_structural_gate_step(
        eval_origins=eval_origins, stream_origins=scz["stream_origins"],
        e_a_stream=scz["e_raw_stream"], e_b_stream=scz["e_hub_stream"],
        err_a_sq=scz["err_raw_sq"], err_b_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
        d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_prior, gamma_surp=gamma_surp, cal_end_frame=cal_end_frame,
    )
    blend_z_eval = (1.0 - alpha_z_eval[:, None]) * res_z["pred_raw"] + alpha_z_eval[:, None] * res_z["pred_hub"]

    if st_orig.size > 0:
        alpha_3d_st = compute_c12_structural_gate_step(
            eval_origins=st_orig, stream_origins=st_orig,
            e_a_stream=sc3["e_raw_stream"], e_b_stream=sc3["e_hub_stream"],
            err_a_sq=sc3["err_raw_sq"], err_b_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
            kappa_prior=kappa_prior, gamma_surp=gamma_surp, cal_end_frame=cal_end_frame,
        )
        e_3d = (1.0 - alpha_3d_st[:, None]) * sc3["e_raw_stream"] + alpha_3d_st[:, None] * sc3["e_hub_stream"]
    else:
        e_3d = np.empty((0, 9), dtype=np.float64)

    if abs(float(zeta_pre)) <= 0.0:
        return {
            "pred_blend": blend_3d_eval,
            "alpha_3d_eval": alpha_3d_eval,
            "alpha_z_eval": alpha_z_eval,
            "w_zeta_u": np.zeros(eval_origins.size, dtype=np.float64),
            "zeta_u": np.zeros(eval_origins.size, dtype=np.float64),
            "e_dual_stream": e_3d,
        }

    if st_orig.size > 0:
        alpha_z_st = compute_c12_structural_gate_step(
            eval_origins=st_orig, stream_origins=scz["stream_origins"],
            e_a_stream=scz["e_raw_stream"], e_b_stream=scz["e_hub_stream"],
            err_a_sq=scz["err_raw_sq"], err_b_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
            kappa_prior=kappa_prior, gamma_surp=gamma_surp, cal_end_frame=cal_end_frame,
        )
        e_z = (1.0 - alpha_z_st[:, None]) * scz["e_raw_stream"] + alpha_z_st[:, None] * scz["e_hub_stream"]
        err_3d_sq = np.sum(e_3d * e_3d, axis=1)
        err_z_sq = np.sum(e_z * e_z, axis=1)
        err_cross_z = np.sum(e_3d * e_z, axis=1)
    else:
        e_z = np.empty((0, 9), dtype=np.float64)
        err_3d_sq = np.empty(0, dtype=np.float64)
        err_z_sq = np.empty(0, dtype=np.float64)
        err_cross_z = np.empty(0, dtype=np.float64)

    gamma_zb = min(float(gamma_surp), 64.0)
    w_zeta_u = compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=st_orig,
        err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
        d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_zeta, gamma_surp=gamma_zb, tau_gate_cycles=TAU_GATE_C12, surp_thresh=ZETA_BETA_SURP_THRESH_C12,
    )
    pred_blend = (1.0 - w_zeta_u[:, None]) * blend_3d_eval + w_zeta_u[:, None] * blend_z_eval

    if st_orig.size > 0:
        w_zeta_st = compute_surprise_adaptive_gate_step(
            eval_origins=st_orig, stream_origins=st_orig,
            err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
            d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames, H_step=H_step,
            kappa_prior=kappa_zeta, gamma_surp=gamma_zb, tau_gate_cycles=TAU_GATE_C12, surp_thresh=ZETA_BETA_SURP_THRESH_C12,
        )
        e_dual_stream = (1.0 - w_zeta_st[:, None]) * e_3d + w_zeta_st[:, None] * e_z
    else:
        e_dual_stream = np.empty((0, 9), dtype=np.float64)

    return {
        "pred_blend": pred_blend,
        "alpha_3d_eval": alpha_3d_eval,
        "alpha_z_eval": alpha_z_eval,
        "w_zeta_u": w_zeta_u,
        "zeta_u": w_zeta_u * float(zeta_pre),
        "e_dual_stream": e_dual_stream,
    }


def _apply_selfval_beta_gate_c12(
    *,
    dual_noW: Mapping[str, Any],
    dual_withW: Mapping[str, Any],
    stream_origins: np.ndarray,
    eval_origins: np.ndarray,
    cycle_frames: int,
    H_step: int,
    kappa_beta: float,
    gamma_surp: float,
    d_scale_beta_floor: float = 0.05,
) -> dict[str, Any]:
    """Zero-prior-trust (prior_weight_val=0.0) strictly causal 6H self-validation beta_ttt_u gate."""
    if stream_origins.size > 0:
        e_pre, e_ttt = dual_noW["e_dual_stream"], dual_withW["e_dual_stream"]
        err_pre_sq = np.sum(e_pre * e_pre, axis=1)
        err_ttt_sq = np.sum(e_ttt * e_ttt, axis=1)
        err_cross = np.sum(e_pre * e_ttt, axis=1)
        d_scale_stream = np.sum((e_ttt - e_pre) ** 2, axis=1)
    else:
        err_pre_sq = np.empty(0, dtype=np.float64)
        err_ttt_sq = np.empty(0, dtype=np.float64)
        err_cross = np.empty(0, dtype=np.float64)
        d_scale_stream = np.empty(0, dtype=np.float64)

    beta_u = compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_pre_sq, err_b_sq=err_ttt_sq, err_cross=err_cross,
        d_scale=float(d_scale_beta_floor), prior_weight_val=BETA_PRIOR_WEIGHT_C12, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_beta, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C12, surp_thresh=ZETA_BETA_SURP_THRESH_C12,
        d_scale_stream=d_scale_stream, scale_floor=float(d_scale_beta_floor),
    )
    pred_final = (1.0 - beta_u[:, None]) * dual_noW["pred_blend"] + beta_u[:, None] * dual_withW["pred_blend"]
    return {"pred_blend": pred_final, "beta_ttt_u": beta_u}


def run_c12_structural_selfval_ttt_step(
    *,
    sde_raw: h6_c4.ControlledSDE,
    sde_hub: h6_c4.ControlledSDE,
    x_all: np.ndarray,
    s_all: np.ndarray,
    o_all: np.ndarray,
    thr_x: np.ndarray,
    c_clip_s: np.ndarray,
    alpha_hub_scalar: float,
    alpha_pre: float,
    u_nom: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    eval_origins: np.ndarray,
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    H_step: int,
    steps: int,
    eta_s: float,
    eta_h: float,
    kappa_prior: float,
    gamma_surp: float,
    kappa_zeta: float,
    kappa_beta: float,
    d_scale_alpha: float,
    d_scale_zeta: float,
    cal_end_frame: int,
    op_h: Mapping[str, Any],
    h_obs_all: np.ndarray,
    h_filt_all: np.ndarray,
    C_sh_s: np.ndarray,
    C_sh_x: np.ndarray,
    zeta_pre: float,
) -> dict[str, Any]:
    """Run C12 Arm3 (Decomposed Structural Gate, W=0) and Arm4 (Self-Validated KimiTTT)."""
    res_3d_noW = _run_c11b_branch_stream_step(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
        u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=H_step,
        steps=steps, eta_s=0.0, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
    )
    if abs(float(zeta_pre)) > 0.0:
        res_z_noW = _run_c11b_branch_stream_step(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
            u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=H_step,
            steps=steps, eta_s=0.0, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all,
            C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta_pre, eta_h=0.0,
        )
    else:
        res_z_noW = res_3d_noW

    dual_noW = _compute_dual_gate_c12_step(
        res_3d=res_3d_noW, res_z=res_z_noW, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta, alpha_pre=alpha_pre, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp,
        kappa_zeta=kappa_zeta, cal_end_frame=cal_end_frame,
    )

    if float(eta_s) <= 0.0 and float(eta_h) <= 0.0:
        return {
            "arm3": dual_noW,
            "arm4": {**dual_noW, "beta_ttt_u": np.zeros(eval_origins.size, dtype=np.float64)},
            "Ws_eval": np.zeros((eval_origins.size, 3, 7), dtype=np.float64),
            "Wh_eval": None,
        }

    res_3d_W = _run_c11b_branch_stream_step(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
        u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=H_step,
        steps=steps, eta_s=eta_s, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
    )
    if abs(float(zeta_pre)) > 0.0:
        res_z_W = _run_c11b_branch_stream_step(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
            u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=H_step,
            steps=steps, eta_s=eta_s, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all,
            C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta_pre, eta_h=eta_h,
        )
    else:
        res_z_W = res_3d_W

    dual_withW = _compute_dual_gate_c12_step(
        res_3d=res_3d_W, res_z=res_z_W, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta, alpha_pre=alpha_pre, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp,
        kappa_zeta=kappa_zeta, cal_end_frame=cal_end_frame,
    )
    st_orig = res_3d_noW["stream_context"]["stream_origins"]
    arm4_gated = _apply_selfval_beta_gate_c12(
        dual_noW=dual_noW, dual_withW=dual_withW, stream_origins=st_orig, eval_origins=eval_origins,
        cycle_frames=cycle_frames, H_step=H_step,
        kappa_beta=kappa_beta, gamma_surp=gamma_surp,
    )
    return {
        "arm3": dual_noW,
        "arm4": {
            "pred_blend": arm4_gated["pred_blend"],
            "beta_ttt_u": arm4_gated["beta_ttt_u"],
            "alpha_z_eval": dual_withW["alpha_z_eval"],
            "alpha_3d_eval": dual_withW["alpha_3d_eval"],
            "w_zeta_u": dual_withW["w_zeta_u"],
            "zeta_u": dual_withW["zeta_u"],
        },
        "Ws_eval": res_z_W["Ws_eval"],
        "Wh_eval": res_z_W["Wh_eval"],
    }


# --------------------------------------------------------------------------------------
# 2. Inner Hyperparameter Selection & Shared Task Evaluator
# --------------------------------------------------------------------------------------
def select_c12_inner_hyperparams(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    in_b: Mapping[str, Any],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    H_step: int,
    min_origin: int,
    alpha_pre_final: float,
) -> dict[str, Any]:
    """Select SelfZ (lam_sh, zeta_pre), C12 structural dual gate, and zero-prior beta TTT on inner."""
    Hs = int(H_step)
    csf_in = in_b["csf"]
    x_in, s_in, o_in = csf_in["x"], csf_in["s"], csf_in["o"]
    huber_x_in = csf_in["huber_x"]
    sde_raw_in, sde_hub_in = in_b["sde_raw"], in_b["sde_hub"]
    A_raw_in, B_raw_in = in_b["raw_ABGbQ"][:2]
    A_hub_in, B_hub_in = in_b["hub_ABGbQ"][:2]

    io6, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=6 * Hs, min_origin=min_origin)
    ic6, icc6, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=6 * Hs, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=6 * Hs, min_origin=min_origin)
    tgt_x_cal = np.concatenate([x_in[ic6 + j * Hs] for j in (4, 5, 6)], axis=1)
    tgt_x_val = np.concatenate([x_in[iv6 + j * Hs] for j in (4, 5, 6)], axis=1)
    s0, s1 = WINDOWS["W_46"]
    cal_end_in = int(edges[int(in_cal_rng[1])])

    cal_roll = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=ic6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=0.0,
    )
    best_al_cal = (1e18, 0.0)
    for al_cand in h6_c6.GATE_ALPHA_GRID:
        pred_al = (1.0 - float(al_cand)) * cal_roll["pred_raw"][:, s0:s1] + float(al_cand) * cal_roll["pred_hub"][:, s0:s1]
        m_cal = h6_c4._cycle_equal_mse(tgt_x_cal, pred_al, icc6, in_cal_rng)
        if m_cal < best_al_cal[0] - 1e-12:
            best_al_cal = (m_cal, float(al_cand))
    alpha_in_cal = float(best_al_cal[1])

    fit_ref_3d = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
    )
    d_scale_alpha_in = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    # 1) Fit inner SelfZ and select (c_sh_mode, lam_sh, zeta_pre) on inner.val
    z_fit_in = fit_c11b_z_operator_step(
        y=y, u_nom=u_nom, chart=in_b["chart"], s_arr=s_in, x_arr=x_in, o_arr=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_perp=csf_in["u_perp"],
        sde_hub=sde_hub_in, sde_raw=sde_raw_in, A_raw=A_raw_in, B_raw=B_raw_in, A_hub=A_hub_in, B_hub=B_hub_in,
        edges=edges, fit_cycles=in_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, lam_sh_grid=LAM_SH_GRID_C12,
    )
    op_h_in, h_obs_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_obs_all"], z_fit_in["h_filt_all"]
    c_sh_modes = z_fit_in["c_sh_by_mode"]

    best_selfz: tuple[tuple[float, float, int, float], dict[str, Any]] | None = None
    for m_idx, mode in enumerate(C_SH_MODES_C12):
        c_map = c_sh_modes[mode]
        for lam_sh in LAM_SH_GRID_C12:
            C_s, C_x = c_map[float(lam_sh)]["C_sh_s"], c_map[float(lam_sh)]["C_sh_x"]
            for zeta in ZETA_GRID_C12:
                if float(zeta) == 0.0 and (m_idx > 0 or lam_sh != LAM_SH_GRID_C12[-1]):
                    continue
                roll_v = rollout_c11b_macro_ode_step(
                    sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                    thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
                    origins=iv6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6,
                    alpha_blend=alpha_pre_final, op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s, C_sh_x=C_x, zeta=float(zeta),
                )
                mse_v = h6_c4._cycle_equal_mse(tgt_x_val, roll_v["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                key = (mse_v, float(zeta), m_idx, -float(lam_sh))
                if best_selfz is None or key < (best_selfz[0][0] - 1e-12, best_selfz[0][1], best_selfz[0][2], best_selfz[0][3]):
                    best_selfz = (key, {"c_sh_mode": mode, "lam_sh": float(lam_sh), "zeta_pre": float(zeta), "val_mse": float(mse_v)})
    assert best_selfz is not None
    mode_sel = str(best_selfz[1]["c_sh_mode"])
    lam_sel = float(best_selfz[1]["lam_sh"])
    zeta_pre = float(best_selfz[1]["zeta_pre"])
    C_s_sel = c_sh_modes[mode_sel][lam_sel]["C_sh_s"]
    C_x_sel = c_sh_modes[mode_sel][lam_sel]["C_sh_x"]

    fit_ref_z = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_in_cal,
        op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_in = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_x_in["sig_fit"]

    # 2) Precompute streams and select Arm3 structural dual gate
    cache_3d = {
        float(es): _run_c11b_branch_stream_step(
            sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
            u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
            steps=6, eta_s=float(es), kappa_prior=KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha_in,
        )
        for es in ETA_S_GRID_C12
    }
    cache_z: dict[tuple[float, float], dict[str, Any]] = {}
    for eh in ETA_H_GRID_C12:
        for es in ETA_S_GRID_C12:
            if abs(zeta_pre) <= 0.0:
                cache_z[(float(es), float(eh))] = cache_3d[float(es)]
            else:
                cache_z[(float(es), float(eh))] = _run_c11b_branch_stream_step(
                    sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                    thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
                    u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
                    first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                    steps=6, eta_s=float(es), kappa_prior=KAPPA_PRIOR_GRID_C12[0], d_scale_alpha=d_scale_alpha_in,
                    op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
                    C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre, eta_h=float(eh),
                )

    r3_0, rz_0 = cache_3d[0.0], cache_z[(0.0, 0.0)]
    best_a3: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    kz_opts = KAPPA_ZETA_GRID_C12 if abs(zeta_pre) > 0.0 else (KAPPA_ZETA_GRID_C12[-1],)
    for kp in KAPPA_PRIOR_GRID_C12:
        for gs in GAMMA_SURP_GRID_C12:
            for kz in kz_opts:
                d_cand = _compute_dual_gate_c12_step(
                    res_3d=r3_0, res_z=rz_0, eval_origins=iv6,
                    d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                    alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
                    kappa_prior=float(kp), gamma_surp=float(gs), kappa_zeta=float(kz), cal_end_frame=cal_end_in,
                )
                mv = h6_c4._cycle_equal_mse(tgt_x_val, d_cand["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                k_a3 = (mv, float(gs), -float(kp), -float(kz))
                if best_a3 is None or k_a3 < (best_a3[0][0] - 1e-12, best_a3[0][1], best_a3[0][2], best_a3[0][3]):
                    best_a3 = (k_a3, {"kappa_prior": float(kp), "gamma_surp": float(gs), "kappa_zeta": float(kz), "val_mse": float(mv), "dual_noW": d_cand})
    assert best_a3 is not None
    sel_a3 = best_a3[1]
    kp_sel, gs_sel, kz_sel = sel_a3["kappa_prior"], sel_a3["gamma_surp"], sel_a3["kappa_zeta"]
    dual_noW_sel = sel_a3["dual_noW"]

    # 3) Select Arm4 (eta_s, eta_h, kappa_beta) on in_val with zero-prior beta gating
    stream_orig_in = r3_0["stream_context"]["stream_origins"]
    best_a4: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    for es in ETA_S_GRID_C12:
        for eh in (ETA_H_GRID_C12 if abs(zeta_pre) > 0.0 else (0.0,)):
            if float(es) == 0.0 and float(eh) == 0.0:
                mv0 = float(sel_a3["val_mse"])
                k0 = (mv0, -KAPPA_BETA_GRID_C12[-1], 0.0, 0.0)
                if best_a4 is None or k0 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k0, {"eta_s": 0.0, "eta_h": 0.0, "kappa_beta": float(KAPPA_BETA_GRID_C12[-1]), "val_mse": mv0})
                continue
            r3_w, rz_w = cache_3d[float(es)], cache_z[(float(es), float(eh))]
            dual_w = _compute_dual_gate_c12_step(
                res_3d=r3_w, res_z=rz_w, eval_origins=iv6,
                d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
                kappa_prior=kp_sel, gamma_surp=gs_sel, kappa_zeta=kz_sel, cal_end_frame=cal_end_in,
            )
            for kb in KAPPA_BETA_GRID_C12:
                g4 = _apply_selfval_beta_gate_c12(
                    dual_noW=dual_noW_sel, dual_withW=dual_w, stream_origins=stream_orig_in, eval_origins=iv6,
                    cycle_frames=cycle_frames, H_step=Hs,
                    kappa_beta=float(kb), gamma_surp=gs_sel,
                )
                mv4 = h6_c4._cycle_equal_mse(tgt_x_val, g4["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                k4 = (mv4, -float(kb), float(es), float(eh))
                if best_a4 is None or k4 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k4, {"eta_s": float(es), "eta_h": float(eh), "kappa_beta": float(kb), "val_mse": float(mv4)})
    assert best_a4 is not None

    return {
        "alpha_in_cal": float(alpha_in_cal),
        "c_sh_mode": mode_sel,
        "lam_sh": lam_sel,
        "zeta_pre": zeta_pre,
        "val_mse_selfz": float(best_selfz[1]["val_mse"]),
        "arm3_surprise_gate": {"kappa_prior": kp_sel, "gamma_surp": gs_sel, "kappa_zeta": kz_sel, "val_mse": float(sel_a3["val_mse"])},
        "arm4_selfval_ttt": best_a4[1],
        "in_csh_audit": z_fit_in["c_sh_closed_audit"],
    }


def _evaluate_c12_from_prepared_backbones(
    *,
    rec: Mapping[str, Any],
    fold: int,
    cohort_role: str,
    in_b: Mapping[str, Any],
    fin_b: Mapping[str, Any],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    fin_fit_rng: Sequence[int],
    fin_cal_rng: Sequence[int],
    fin_tst_rng: Sequence[int],
    alpha_3d: float,
    test_origins: np.ndarray,
    test_cids: np.ndarray,
    refs: Mapping[str, Any],
    H_step: int,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared C12 final evaluation for both benchmark (--stage c12) and blind (--stage blind)."""
    Hs = int(H_step)
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + Hs
    cal_end_fin = int(edges[int(fin_cal_rng[1])])

    inner_sel = select_c12_inner_hyperparams(
        y=y, u_nom=u_nom, edges=edges, in_b=in_b,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        H_step=Hs, min_origin=min_origin, alpha_pre_final=alpha_3d,
    )

    csf_fin = fin_b["csf"]
    x_fin, s_fin, o_fin = csf_fin["x"], csf_fin["s"], csf_fin["o"]
    huber_fin = csf_fin["huber_x"]
    sde_raw_k1, sde_hub_k1 = fin_b["sde_raw"], fin_b["sde_hub"]
    A_raw_f, B_raw_f = fin_b["raw_ABGbQ"][:2]
    A_hub_f, B_hub_f = fin_b["hub_ABGbQ"][:2]

    z_op_fin = fit_c11b_z_operator_step(
        y=y, u_nom=u_nom, chart=fin_b["chart"], s_arr=s_fin, x_arr=x_fin, o_arr=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_perp=csf_fin["u_perp"],
        sde_hub=sde_hub_k1, sde_raw=sde_raw_k1, A_raw=A_raw_f, B_raw=B_raw_f, A_hub=A_hub_f, B_hub=B_hub_f,
        edges=edges, fit_cycles=fin_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin, lam_sh_grid=LAM_SH_GRID_C12,
    )
    mode_sel = str(inner_sel["c_sh_mode"])
    lam_sh_sel = float(inner_sel["lam_sh"])
    zeta_pre = float(inner_sel["zeta_pre"])
    C_sh_s_sel = z_op_fin["c_sh_by_mode"][mode_sel][lam_sh_sel]["C_sh_s"]
    C_sh_x_sel = z_op_fin["c_sh_by_mode"][mode_sel][lam_sh_sel]["C_sh_x"]

    orig_fin6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=6 * Hs, min_origin=min_origin)
    s0, s1 = WINDOWS["W_46"]
    fit_ref_3d = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_3d,
    )
    d_scale_alpha_fin = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))
    fit_ref_z = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_fin = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_fin["sig_fit"]

    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * Hs] for j in range(h6_late.STRESS_STEPS)], axis=1)

    roll_arm1 = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
    )
    roll_arm2 = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre,
    )
    a3_cfg, a4_cfg = inner_sel["arm3_surprise_gate"], inner_sel["arm4_selfval_ttt"]
    roll_ttt = run_c12_structural_selfval_ttt_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
        steps=h6_late.STRESS_STEPS, eta_s=a4_cfg["eta_s"], eta_h=a4_cfg["eta_h"],
        kappa_prior=a3_cfg["kappa_prior"], gamma_surp=a3_cfg["gamma_surp"],
        kappa_zeta=a3_cfg["kappa_zeta"], kappa_beta=a4_cfg["kappa_beta"],
        d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin, cal_end_frame=cal_end_fin,
        op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta_pre=zeta_pre,
    )

    arms = {
        "C12_Arm1_3D_Frozen": h6_c8.score_deterministic_windows(pred_24=roll_arm1["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C12_Arm2_AntiOverfitCL_SelfZ_Frozen": h6_c8.score_deterministic_windows(pred_24=roll_arm2["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C12_Arm3_Decomposed_StructuralGate": h6_c8.score_deterministic_windows(pred_24=roll_ttt["arm3"]["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C12_Arm4_Full_Structural_SelfVal_KimiTTT": h6_c8.score_deterministic_windows(pred_24=roll_ttt["arm4"]["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
    }

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    contrasts: dict[str, Any] = {"W_46": {}, "W_68": {}}
    for w in ("W_46", "W_68"):
        a1_w = arms["C12_Arm1_3D_Frozen"][w]
        for aname in ARM_ORDER_C12[1:]:
            contrasts[w][f"{aname}__minus__C12_Arm1_3D_Frozen"] = h6_c8._paired_det_diff(arms[aname][w], a1_w, cycle_keys)
        for rname, rval in refs.items():
            if w in rval:
                for aname in ARM_ORDER_C12:
                    contrasts[w][f"{aname}__minus__{rname}"] = h6_c8._paired_det_diff(arms[aname][w], rval[w], cycle_keys)

    return {
        "record_id": str(rec["record_id"]),
        "fold": int(fold),
        "rate_hz": float(rec["rate_hz"]),
        "H_step": int(Hs),
        "cycle_frames": int(cycle_frames),
        "n_test_origins": int(test_origins.size),
        "cohort_role": cohort_role,
        "test_cycles": list(fin_tst_rng),
        "frozen_alpha_3d": float(alpha_3d),
        "inner_selection": inner_sel,
        "final_csh_audit": z_op_fin["c_sh_closed_audit"],
        "online_gate_stats": {
            "arm3_alpha_z_mean": float(np.mean(roll_ttt["arm3"]["alpha_z_eval"])),
            "arm3_alpha_3d_mean": float(np.mean(roll_ttt["arm3"]["alpha_3d_eval"])),
            "arm3_w_zeta_u_mean": float(np.mean(roll_ttt["arm3"]["w_zeta_u"])),
            "arm4_alpha_z_mean": float(np.mean(roll_ttt["arm4"]["alpha_z_eval"])),
            "arm4_w_zeta_u_mean": float(np.mean(roll_ttt["arm4"]["w_zeta_u"])),
            "arm4_beta_ttt_u_mean": float(np.mean(roll_ttt["arm4"]["beta_ttt_u"])),
        },
        "arms": arms,
        "strong_references": dict(refs),
        "contrasts": contrasts,
        **dict(extra_meta or {}),
    }


def _summarize_c12_units(tasks: Mapping[str, Any], unit_key: str = "record_id") -> dict[str, Any]:
    """Summarize task outcomes grouped by unit_key, including explicit tr(D_mean) vs tr(centered) decomposition."""
    units = sorted({str(t[unit_key]) for t in tasks.values()}, key=lambda x: (int(x) if x.isdigit() else 999, x))
    out: dict[str, Any] = {}
    for uid in units:
        u_keys = sorted(k for k, v in tasks.items() if str(v[unit_key]) == uid)
        role = tasks[u_keys[0]]["cohort_role"]

        def _win_row(win: str, klist: Sequence[str]) -> dict[str, Any]:
            row: dict[str, Any] = {
                "task_keys": list(klist),
                "alpha_3d_list": [float(tasks[k]["frozen_alpha_3d"]) for k in klist],
                "c_sh_mode_list": [str(tasks[k]["inner_selection"]["c_sh_mode"]) for k in klist],
                "zeta_pre_list": [float(tasks[k]["inner_selection"]["zeta_pre"]) for k in klist],
                "kappa_prior_list": [float(tasks[k]["inner_selection"]["arm3_surprise_gate"]["kappa_prior"]) for k in klist],
                "gamma_surp_list": [float(tasks[k]["inner_selection"]["arm3_surprise_gate"]["gamma_surp"]) for k in klist],
                "arm4_alpha_z_mean": [float(tasks[k]["online_gate_stats"]["arm4_alpha_z_mean"]) for k in klist],
                "arm4_beta_ttt_mean": [float(tasks[k]["online_gate_stats"]["arm4_beta_ttt_u_mean"]) for k in klist],
            }
            for aname in ARM_ORDER_C12:
                row[f"{aname}_SE"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
                row[f"{aname}_D_mean"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_D_mean"] for k in klist]))
                row[f"{aname}_centered"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_centered"] for k in klist]))
            for aname in ARM_ORDER_C12[1:]:
                ck = f"{aname}__minus__C12_Arm1_3D_Frozen"
                row[f"{aname}_minus_Arm1_SE"] = float(np.mean([tasks[k]["contrasts"][win][ck]["cycle_equal_delta_trace_S_E"] for k in klist]))
                row[f"{aname}_minus_Arm1_D_mean"] = float(np.mean([tasks[k]["contrasts"][win][ck]["cycle_equal_delta_trace_D_mean"] for k in klist]))
                row[f"{aname}_minus_Arm1_centered"] = float(np.mean([tasks[k]["contrasts"][win][ck]["cycle_equal_delta_trace_centered"] for k in klist]))
            for ref_name in ("C11b_Arm4", "C11_Arm4", "C10_Arm4", "C10_Arm2", "C9_Arm3", "C5_VAR2_h29_orig", "Ref_VAR2_raw_3D", "Arm4_fullY_lagY_Ridge"):
                ck = f"C12_Arm4_Full_Structural_SelfVal_KimiTTT__minus__{ref_name}"
                if all(ck in tasks[k]["contrasts"][win] for k in klist):
                    row[f"C12_Arm4_minus_{ref_name}_SE"] = float(np.mean([tasks[k]["contrasts"][win][ck]["cycle_equal_delta_trace_S_E"] for k in klist]))
            return row

        f2 = [k for k in u_keys if k.endswith("_fold_2")]
        out[uid] = {
            "cohort_role": role,
            "record_ids": sorted({str(tasks[k]["record_id"]) for k in u_keys}),
            "W_46_mean": _win_row("W_46", u_keys),
            "W_46_fold_2": _win_row("W_46", f2) if f2 else None,
            "W_68_mean": _win_row("W_68", u_keys),
        }
    return out


# --------------------------------------------------------------------------------------
# 3. Stage 1: C12 on Benchmark Cohort (2, 4, 5, 6, 7)
# --------------------------------------------------------------------------------------
def run_stage_c12(output_path: Path = DEFAULT_C12_RESULTS) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c8_results = h6_core.strict_json_load(h6_c8.DEFAULT_C8_RESULTS)
    c9_results = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    c10_results = h6_core.strict_json_load(h6_c10.DEFAULT_C10_RESULTS)
    c11_results = h6_core.strict_json_load(h6_c11.DEFAULT_C11_RESULTS)
    c11b_results = h6_core.strict_json_load(h6_c11b.DEFAULT_C11B_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    max_c8_diff = 0.0
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        Hs = physical_step_frames(float(rec["rate_hz"]))
        assert Hs == h6_core.H
        cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
        min_origin = cycle_frames + Hs
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C12] Running {key}...", flush=True)
            prev_t, c4_t, c5_t, c6_t = prev_results["tasks"][key], c4_results["tasks"][key], c5_results["tasks"][key], c6_results["tasks"][key]
            with np.load(h6_core.ROOT / c4_t["operator_archive"]["path"], allow_pickle=False) as z4f:
                z4 = {k: z4f[k] for k in z4f.files}
            with np.load(h6_core.ROOT / c5_t["operator_archive"]["path"], allow_pickle=False) as z5f:
                z5 = {k: z5f[k] for k in z5f.files}

            fs = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
            in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
            fin_fit, fin_cal, fin_tst = list(fs["final"]["fit_cycles"]), list(fs["final"]["calibration_cycles"]), list(prev_t["test_cycles"])

            chart_fin = h6_core.b1_core.PCAChart(z5["pca_mean"], z5["pca_scale"], z5["pca_components"], z5["pca_eigenvalues"], int(rec["channels"]))
            fin_sl = slice(int(rec["edges"][0]), int(rec["edges"][int(fin_fit[1])]))
            csf_fin = h6_c9.extract_causal_slow_fast_perp(rec["y"], chart_fin, fin_sl, cycle_frames)
            c4_op = h6_c6._load_c4_semi_from_npz(z4)
            c5_op = h6_c6._load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29")
            sde_raw_k1, _ = h6_c4.build_macro_controlled_sde(A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"], rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=1.0)
            sde_hub_k1, _ = h6_c4.build_macro_controlled_sde(A_lin=c5_op["A"], B_lin=c5_op["B"], G_lin=c5_op["G"], b_lin=c5_op["b"], rbf_model=c5_op["rbf"], diff_model=c5_op["diff"], Q_1step=c5_op["Q_1step"], dt=1.0, kappa=1.0)
            fin_b = {
                "chart": chart_fin, "csf": csf_fin, "sde_raw": sde_raw_k1, "sde_hub": sde_hub_k1,
                "raw_ABGbQ": (c4_op["A"], c4_op["B"], c4_op["G"], c4_op["b"], c4_op["Q_1step"]),
                "hub_ABGbQ": (c5_op["A"], c5_op["B"], c5_op["G"], c5_op["b"], c5_op["Q_1step"]),
            }

            in_b_raw = h6_c9._fit_inner_3d_backbones(
                y=rec["y"], u_nom=rec["u_nom"], edges=rec["edges"], in_fit_rng=in_fit, in_cal_rng=in_cal,
                first_frame=rec["first_frame"], half_period=rec["half_period"], cycle_frames=cycle_frames, min_origin=min_origin,
                eta_arm1=float(prev_t["arms"]["Arm1_state_h"]["config"].get("eta", 1e-2)),
                lam_nl_raw=float(c4_op["rbf"]["lam_nl"]), lam_nl_hub=float(c5_op["rbf"]["lam_nl"]),
            )
            in_b = {
                "chart": in_b_raw["chart_in"], "csf": in_b_raw["csf_in"],
                "sde_raw": in_b_raw["sde_raw_in"], "sde_hub": in_b_raw["sde_hub_in"],
                "raw_ABGbQ": (in_b_raw["raw_AB"][0], in_b_raw["raw_AB"][1], None, None, None),
                "hub_ABGbQ": (in_b_raw["hub_AB"][0], in_b_raw["hub_AB"][1], None, None, None),
            }
            refs = {
                "C11b_Arm4": c11b_results["tasks"][key]["arms"]["C11b_Arm4_Full_Surprise_SelfVal_KimiTTT"],
                "C11_Arm4": c11_results["tasks"][key]["arms"]["C11_Arm4_Full_Surprise_SelfVal_KimiTTT"],
                "C10_Arm4": c10_results["tasks"][key]["arms"]["C10_Arm4_FullZ_DualGate_KimiTTT"],
                "C10_Arm2": c10_results["tasks"][key]["arms"]["C10_Arm2_ClosedLoop_SelfZ_Frozen"],
                "C9_Arm3": c9_results["tasks"][key]["arms"]["C9_Arm3_3D_KimiTTT"],
                "C5_VAR2_h29_orig": c9_results["tasks"][key]["strong_references"]["C5_VAR2_h29_orig"],
                "Arm4_fullY_lagY_Ridge": c9_results["tasks"][key]["strong_references"]["Arm4_fullY_lagY_Ridge"],
            }
            role = "exploratory_replication" if rid in h6_late.REPLICATION_RECORDS else "reference_baseline"
            t_res = _evaluate_c12_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=role, in_b=in_b, fin_b=fin_b,
                in_fit_rng=in_fit, in_cal_rng=in_cal, in_val_rng=in_val,
                fin_fit_rng=fin_fit, fin_cal_rng=fin_cal, fin_tst_rng=fin_tst,
                alpha_3d=float(c6_t["inner_selection"]["alpha_3d"]),
                test_origins=z5["common_test_origins"], test_cids=z5["common_test_cycle_ids"],
                refs=refs, H_step=Hs, extra_meta={"animal_id": str(manifest_rows[rid]["animal"])},
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                c12_se = float(t_res["arms"]["C12_Arm1_3D_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                c8_se = float(c8_results["tasks"][key]["arms"]["C8_Det_Gated_Blend"][w]["cycle_equal_summary"]["trace_S_E"])
                max_c8_diff = max(max_c8_diff, abs(c12_se - c8_se))
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c12_inphase_structural.v1",
        "status": "ok",
        "protocol_lock": frozen_protocol_descriptor(),
        "max_arm1_abs_diff_vs_saved_c8_det_SE": float(max_c8_diff),
        "per_animal_summary": _summarize_c12_units(tasks, unit_key="record_id"),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


# --------------------------------------------------------------------------------------
# 4. Stage 2: Single-Shot Frozen Blind External Validation (Unexposed Records)
# --------------------------------------------------------------------------------------
def run_stage_blind(output_path: Path = DEFAULT_C12_BLIND_RESULTS) -> dict[str, Any]:
    """Run strictly frozen C12 once across all 15 unexposed full-length Toyoshima records, stratified by anesthesia & animal."""
    lock = frozen_protocol_descriptor()
    print(f"[H6-C12-BLIND] Protocol SHA256 lock = {lock['protocol_sha256']}", flush=True)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    all_blind = [(rid, "blind_awake_unexposed") for rid in BLIND_AWAKE_RECORDS] + [
        (rid, "blind_anesthesia_exploration") for rid in BLIND_ANESTHESIA_RECORDS
    ]
    tasks_awake: dict[str, Any] = {}
    tasks_anes: dict[str, Any] = {}

    for rid, cohort_role in all_blind:
        mrow = manifest_rows[rid]
        rec = h6_late.load_verified_record(rid, mrow, b1_proto)
        Hs = physical_step_frames(float(rec["rate_hz"]))
        animal_id = str(mrow["animal"])
        anesthesia = int(mrow["anesthesia"])
        n_cyc = int(rec["n_cycles"])
        for fold in h6_late.OUTER_FOLDS:
            fs_base = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
            fold_spec = {
                "inner": dict(fs_base["inner"]),
                "final": {
                    "fit_cycles": list(fs_base["final"]["fit_cycles"]),
                    "calibration_cycles": list(fs_base["final"]["calibration_cycles"]),
                    "test_cycles": [int(fs_base["final"]["test_cycles"][0]), n_cyc],
                },
            }
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C12-BLIND] Running {key} (animal={animal_id}, anes={anesthesia}, rate={rec['rate_hz']:.2f}, H={Hs}, test={fold_spec['final']['test_cycles']})...", flush=True)
            fit_res = _fit_from_scratch_backbones_and_refs(rec=rec, fold_spec=fold_spec, H_step=Hs)
            t_res = _evaluate_c12_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=cohort_role,
                in_b=fit_res["in_b"], fin_b=fit_res["fin_b"],
                in_fit_rng=fold_spec["inner"]["fit_cycles"], in_cal_rng=fold_spec["inner"]["calibration_cycles"], in_val_rng=fold_spec["inner"]["validation_cycles"],
                fin_fit_rng=fold_spec["final"]["fit_cycles"], fin_cal_rng=fold_spec["final"]["calibration_cycles"], fin_tst_rng=fold_spec["final"]["test_cycles"],
                alpha_3d=fit_res["alpha_3d"], test_origins=fit_res["test_origins"], test_cids=fit_res["test_cids"],
                refs=fit_res["refs"], H_step=Hs,
                extra_meta={"animal_id": animal_id, "anesthesia": anesthesia, "backbone_cfg": fit_res["backbone_cfg"]},
            )
            if anesthesia == 0:
                tasks_awake[key] = t_res
            else:
                tasks_anes[key] = t_res
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c12_blind_external.v1",
        "status": "ok",
        "protocol_lock": lock,
        "independence_note": "Strictly stratified by anesthesia (0 vs 1). Within anesthesia=0, records 23 & 24 belong to repeated animal 23 and are grouped under animal_id=23 (6 independent awake animals total). Records 18/19 share animal IDs 15/17 with anesthetized records 15/17 and are never pooled across regimes.",
        "cohort_awake_anesthesia0": {
            "n_records": len(BLIND_AWAKE_RECORDS),
            "n_independent_animals": 6,
            "per_record_summary": _summarize_c12_units(tasks_awake, unit_key="record_id"),
            "per_animal_summary": _summarize_c12_units(tasks_awake, unit_key="animal_id"),
            "tasks": tasks_awake,
        },
        "cohort_anesthesia1": {
            "n_records": len(BLIND_ANESTHESIA_RECORDS),
            "per_record_summary": _summarize_c12_units(tasks_anes, unit_key="record_id"),
            "per_animal_summary": _summarize_c12_units(tasks_anes, unit_key="animal_id"),
            "tasks": tasks_anes,
        },
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def _print_summary_block(title: str, unit_summary: Mapping[str, Any]) -> None:
    print(f"=== {title} ===")
    for uid, row in unit_summary.items():
        w = row["W_46_mean"]
        print(
            f"  Unit {uid:>2} ({row['cohort_role']}, recs={row['record_ids']}, csh={w['c_sh_mode_list']}, "
            f"kp={w['kappa_prior_list']}, gs={w['gamma_surp_list']}, beta4={[round(x, 2) for x in w['arm4_beta_ttt_mean']]}): "
            f"Arm1={w['C12_Arm1_3D_Frozen_SE']:.4f}, "
            f"Arm2={w['C12_Arm2_AntiOverfitCL_SelfZ_Frozen_SE']:.4f} ({w['C12_Arm2_AntiOverfitCL_SelfZ_Frozen_minus_Arm1_SE']:+.4f}), "
            f"Arm3={w['C12_Arm3_Decomposed_StructuralGate_SE']:.4f} ({w['C12_Arm3_Decomposed_StructuralGate_minus_Arm1_SE']:+.4f}), "
            f"Arm4={w['C12_Arm4_Full_Structural_SelfVal_KimiTTT_SE']:.4f} ({w['C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_SE']:+.4f}) "
            f"[dDm={w['C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_D_mean']:+.4f}, "
            f"dCen={w['C12_Arm4_Full_Structural_SelfVal_KimiTTT_minus_Arm1_centered']:+.4f}] | "
            f"vsVAR2={w.get('C12_Arm4_minus_C5_VAR2_h29_orig_SE', 0.0):+.4f}, vsFullY={w.get('C12_Arm4_minus_Arm4_fullY_lagY_Ridge_SE', 0.0):+.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="H6 C12 Working-Point vs Centered-Burst Structural Gate & Blind External Card")
    parser.add_argument("--stage", choices=("c12", "blind"), required=True, help="Stage to run: 'c12' (2,4,5,6,7) or 'blind' (15 unexposed records)")
    args = parser.parse_args()
    if args.stage == "c12":
        p = run_stage_c12()
        print(f"protocol_sha256 = {p['protocol_lock']['protocol_sha256']}")
        print(f"max_arm1_abs_diff_vs_saved_c8_det_SE = {p['max_arm1_abs_diff_vs_saved_c8_det_SE']:.3e}")
        _print_summary_block("C12 Per-Animal W_46 Mean (Benchmark 2,4,5,6,7)", p["per_animal_summary"])
    else:
        p = run_stage_blind()
        print(f"protocol_sha256 = {p['protocol_lock']['protocol_sha256']}")
        _print_summary_block("C12 Blind External Awake (anesthesia=0, by Animal ID)", p["cohort_awake_anesthesia0"]["per_animal_summary"])
        _print_summary_block("C12 Blind External Anesthetized (anesthesia=1, by Animal ID)", p["cohort_anesthesia1"]["per_animal_summary"])


if __name__ == "__main__":
    main()

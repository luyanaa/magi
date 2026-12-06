"""Control Card C11: Exact 6-Step Closed-Loop SelfZ Readout + Surprise-Adaptive Dual Gate + 6H Self-Validated Kimi-Delta TTT.

Convergence refinement closing the final three empirical bottlenecks identified after C10:
  1. Exact 6-Step Trajectory Closed-Loop Readout C_sh: analytical Cholesky ridge solving for
     C_sh_s and C_sh_x directly through the 6-step closed-loop linear Jacobian cascade sum_j A^{k-j} C_sh
     on orig_fit6, verified against the true nonlinear rollout (eliminating multi-step overshoot on Animals 4_fold_2 and 5).
  2. Kimi Data-Dependent Surprise-Gated Prior Relaxation (alpha_u, zeta_u): relaxes prior anchor kappa_eff(u) =
     kappa_prior / (1 + gamma_surp * max(S_u - surp_thresh, 0)^2) when causal realized 6H branch discrepancy S_u
     exceeds the dead-zone threshold, indicating regime drift (releasing Animal 5 while ignoring noise on Animal 6).
  3. Causal 6H Self-Validation Gate beta_ttt(u) on Fast Weights (W_s, W_h): zero-prior-trust (prior_weight_val=0.0)
     comparison of post-fit W_{4:6} errors with vs without fast-weight updates over completed horizons v + 6H <= u,
     shrinking strictly to Arm3 unless empirical W_{4:6} predictions strictly outperform W=0.

Arms evaluated per animal (2, 4, 5, 6, 7) and per task (fold 1, fold 2):
  - C11_Arm1_3D_Frozen                    : Frozen 3D baseline (exact C8_Det_Gated_Blend)
  - C11_Arm2_ExactCL_SelfZ_Frozen         : SNR-band SelfZ + exact 6-step closed-loop C_sh, frozen at test
  - C11_Arm3_ExactCL_SurpriseGate         : Arm2 + causal surprise-adaptive online dual gate (alpha_u, zeta_u), W=0
  - C11_Arm4_Full_Surprise_SelfVal_KimiTTT: Arm3 + full-state (W_s, W_h) Kimi-Delta TTT gated by 6H self-validation beta_u
"""
from __future__ import annotations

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
import h6_late_path_replication_card as h6_late

DEFAULT_C11_RESULTS = ROUND_DIR / "c11_closed_loop_surprise_ttt_results.json"
WINDOWS = h6_late.WINDOWS

CSH_STEP_WEIGHTS = (0.25, 0.25, 0.50, 1.00, 1.00, 1.00)
LAM_SH_GRID_C11 = (0.05, 0.25, 1.0, 5.0, 25.0)
ZETA_GRID_C11 = (0.0, 0.25, 0.50, 0.75, 1.0)

TAU_GATE_C11 = 1.25
SURP_THRESH_C11 = 0.25
KAPPA_PRIOR_GRID_C11 = (1.0, 4.0)
GAMMA_SURP_GRID_C11 = (0.0, 4.0, 16.0, 64.0)
KAPPA_ZETA_GRID_C11 = (0.25, 1.0, 4.0)
ETA_S_GRID_C11 = (0.0, 0.05, 0.15)
ETA_H_GRID_C11 = (0.0, 0.05, 0.15)
KAPPA_BETA_GRID_C11 = (0.25, 1.0, 4.0)

ARM_ORDER_C11 = (
    "C11_Arm1_3D_Frozen",
    "C11_Arm2_ExactCL_SelfZ_Frozen",
    "C11_Arm3_ExactCL_SurpriseGate",
    "C11_Arm4_Full_Surprise_SelfVal_KimiTTT",
)


# --------------------------------------------------------------------------------------
# 1. Exact 6-Step Closed-Loop Trajectory Readout C_sh
# --------------------------------------------------------------------------------------
def fit_exact_closed_loop_c_sh(
    *,
    sde_raw: h6_c4.ControlledSDE,
    sde_hub: h6_c4.ControlledSDE,
    A_raw: np.ndarray,
    B_raw: np.ndarray,
    A_hub: np.ndarray,
    B_hub: np.ndarray,
    op_h: Mapping[str, Any],
    h_filt_all: np.ndarray,
    x_arr: np.ndarray,
    s_arr: np.ndarray,
    o_arr: np.ndarray,
    thr_x: np.ndarray,
    alpha_hub_scalar: float,
    u_nom: np.ndarray,
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    first_frame: float,
    half_period: float,
    lam_sh_grid: Sequence[float] = LAM_SH_GRID_C11,
) -> tuple[dict[float, dict[str, np.ndarray]], dict[str, float]]:
    """Solve exact analytical Cholesky ridge for C_sh accounting for the full 6-step linear Jacobian cascade."""
    H = h6_core.H
    d_h = int(op_h["d_h"])
    d_hf = 2 * d_h
    d_p = 3 * d_hf
    n_f = int(orig_fit6.size)

    # Roll out uncoupled 6-step baseline ODE (C_sh = 0) to get nonlinear base residuals & coupled h trajectory
    base_roll = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_arr, s_all=s_arr, o_all=o_arr,
        thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=orig_fit6,
        first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=0.0,
        op_h=op_h, h_filt_all=h_filt_all, C_sh_s=None, C_sh_x=None, zeta=0.0,
    )
    h_traj = base_roll["h_traj"]  # (N_fit, 6, d_h)
    pred_s = base_roll["pred_s_hub"].reshape(n_f, 6, 3)
    pred_x = base_roll["pred_raw"].reshape(n_f, 6, 3)
    s_tgt = np.stack([s_arr[orig_fit6 + (j + 1) * H] for j in range(6)], axis=1)
    x_tgt = np.stack([x_arr[orig_fit6 + (j + 1) * H] for j in range(6)], axis=1)
    res_s = s_tgt - pred_s
    res_x = x_tgt - pred_x

    # Closed-loop input features [h_{j}, dh_{j}] at each step j = 0..5
    h_feats = np.empty((n_f, 6, d_hf), dtype=np.float64)
    h_feats[:, 0, :] = np.column_stack((h_filt_all[orig_fit6], h_filt_all[orig_fit6] - h_filt_all[orig_fit6 - H]))
    h_feats[:, 1, :] = np.column_stack((h_traj[:, 0, :], h_traj[:, 0, :] - h_filt_all[orig_fit6]))
    for j in range(2, 6):
        h_feats[:, j, :] = np.column_stack((h_traj[:, j - 1, :], h_traj[:, j - 1, :] - h_traj[:, j - 2, :]))

    def _solve_cascade(A_lin: np.ndarray, B_lin: np.ndarray, res_branch: np.ndarray) -> tuple[dict[float, np.ndarray], float]:
        G = np.zeros((d_p, d_p), dtype=np.float64)
        rhs = np.zeros(d_p, dtype=np.float64)
        S_cur = np.zeros((n_f, 3, d_p), dtype=np.float64)
        S_prv = np.zeros((n_f, 3, d_p), dtype=np.float64)
        w_sum_sw = float(sum(CSH_STEP_WEIGHTS))
        zero_mse = float(sum(float(CSH_STEP_WEIGHTS[j]) * float(np.sum(w_norm6 * np.sum(res_branch[:, j, :] ** 2, axis=1))) for j in range(6)) / w_sum_sw)

        for j in range(6):
            S_nxt = np.einsum("ab,nbc->nac", A_lin, S_cur) + np.einsum("ab,nbc->nac", B_lin, S_prv)
            hf_j = h_feats[:, j, :]
            for r in range(3):
                S_nxt[:, r, r * d_hf : (r + 1) * d_hf] += hf_j
            wj_rep = np.repeat((float(CSH_STEP_WEIGHTS[j]) / w_sum_sw) * w_norm6, 3)
            S_flat = S_nxt.reshape(n_f * 3, d_p)
            r_flat = res_branch[:, j, :].reshape(n_f * 3)
            G += S_flat.T @ (wj_rep[:, None] * S_flat)
            rhs += S_flat.T @ (wj_rep * r_flat)
            S_prv, S_cur = S_cur, S_nxt

        sols: dict[float, np.ndarray] = {}
        G_sym = 0.5 * (G + G.T)
        eye_p = np.eye(d_p, dtype=np.float64)
        for lam_sh in lam_sh_grid:
            chol = np.linalg.cholesky(G_sym + float(lam_sh) * eye_p)
            c_vec = h6_core.b1_core._chol_solve(chol, rhs[:, None]).reshape(-1)
            sols[float(lam_sh)] = c_vec.reshape(3, d_hf).copy()
        return sols, zero_mse

    sols_s, zero_mse_s = _solve_cascade(A_hub, B_hub, res_s)
    sols_x, zero_mse_x = _solve_cascade(A_raw, B_raw, res_x)

    out_map: dict[float, dict[str, np.ndarray]] = {}
    best_mse = zero_mse_s + zero_mse_x
    for lam_sh in lam_sh_grid:
        cs_cand = sols_s[float(lam_sh)]
        cx_cand = sols_x[float(lam_sh)]
        # Verify true nonlinear 6-step rollout on orig_fit6 never worsens uncoupled zero baseline
        chk_roll = h6_c10.rollout_c10_macro_ode(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_arr, s_all=s_arr, o_all=o_arr,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=orig_fit6,
            first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=0.0,
            op_h=op_h, h_filt_all=h_filt_all, C_sh_s=cs_cand, C_sh_x=cx_cand, zeta=1.0,
        )
        chk_ps = chk_roll["pred_s_hub"].reshape(n_f, 6, 3)
        chk_px = chk_roll["pred_raw"].reshape(n_f, 6, 3)
        w_sum = float(sum(CSH_STEP_WEIGHTS))
        mse_s = float(sum(float(CSH_STEP_WEIGHTS[j]) * float(np.sum(w_norm6 * np.sum((s_tgt[:, j, :] - chk_ps[:, j, :]) ** 2, axis=1))) for j in range(6)) / w_sum)
        mse_x = float(sum(float(CSH_STEP_WEIGHTS[j]) * float(np.sum(w_norm6 * np.sum((x_tgt[:, j, :] - chk_px[:, j, :]) ** 2, axis=1))) for j in range(6)) / w_sum)
        if mse_s > zero_mse_s:
            cs_cand = np.zeros((3, d_hf), dtype=np.float64)
            mse_s = zero_mse_s
        if mse_x > zero_mse_x:
            cx_cand = np.zeros((3, d_hf), dtype=np.float64)
            mse_x = zero_mse_x
        out_map[float(lam_sh)] = {"C_sh_s": cs_cand, "C_sh_x": cx_cand}
        best_mse = min(best_mse, mse_s + mse_x)

    return out_map, {"zero_closed_loss": float(zero_mse_s + zero_mse_x), "best_closed_reg_loss": float(best_mse)}


def fit_c11_exact_closed_loop_z_operator(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    chart: h6_core.b1_core.PCAChart,
    s_arr: np.ndarray,
    x_arr: np.ndarray,
    o_arr: np.ndarray,
    thr_x: np.ndarray,
    alpha_hub_scalar: float,
    u_perp: np.ndarray,
    sde_hub: h6_c4.ControlledSDE,
    sde_raw: h6_c4.ControlledSDE,
    A_raw: np.ndarray,
    B_raw: np.ndarray,
    A_hub: np.ndarray,
    B_hub: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    min_origin: int,
    d_h: int = h6_c10.D_H_DEFAULT,
    beta_obs: float = h6_c10.BETA_OBS_C10,
    lam_sh_grid: Sequence[float] = LAM_SH_GRID_C11,
) -> dict[str, Any]:
    """Fit C10 SNR-band closed-loop h_t operator plus exact analytical 6-step cascade C_sh readout strictly on fit."""
    base_c10 = h6_c10.fit_closed_loop_self_contained_z_operator(
        y=y, u_nom=u_nom, chart=chart, s_arr=s_arr, x_arr=x_arr, u_perp=u_perp,
        sde_hub=sde_hub, sde_raw=sde_raw, edges=edges, fit_cycles=fit_cycles,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        min_origin=min_origin, d_h=d_h, beta_obs=beta_obs, lam_sh_grid=lam_sh_grid,
    )
    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(
        edges, fit_cycles, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin,
    )
    c_sh_map, audit = fit_exact_closed_loop_c_sh(
        sde_raw=sde_raw, sde_hub=sde_hub, A_raw=A_raw, B_raw=B_raw, A_hub=A_hub, B_hub=B_hub,
        op_h=base_c10["op_h"], h_filt_all=base_c10["h_filt_all"],
        x_arr=x_arr, s_arr=s_arr, o_arr=o_arr, thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar,
        u_nom=u_nom, orig_fit6=orig_fit6, w_norm6=w_norm6,
        first_frame=first_frame, half_period=half_period, lam_sh_grid=lam_sh_grid,
    )
    return {
        "op_h": base_c10["op_h"],
        "h_obs_all": base_c10["h_obs_all"],
        "h_filt_all": base_c10["h_filt_all"],
        "c_sh_by_lam": c_sh_map,
        "c_sh_closed_audit": audit,
    }


# --------------------------------------------------------------------------------------
# 2. Kimi Surprise-Adaptive Causal Gate & 6H Self-Validation Gate
# --------------------------------------------------------------------------------------
def compute_surprise_adaptive_gate(
    *,
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    err_a_sq: np.ndarray,
    err_b_sq: np.ndarray,
    err_cross: np.ndarray,
    d_scale: float,
    prior_weight_val: float,
    cycle_frames: int,
    kappa_prior: float,
    gamma_surp: float,
    tau_gate_cycles: float = TAU_GATE_C11,
    surp_thresh: float = SURP_THRESH_C11,
    d_scale_stream: np.ndarray | None = None,
    scale_floor: float = 1e-4,
) -> np.ndarray:
    """Convex gate w in [0,1] between branches A and B with thresholded surprise-relaxed Bayesian prior kappa_eff(u).

    At completed forecast horizon v + 6H <= u, normalized drift surprise S_u = |L_a - L_b| / max(d_scale_cur, scale_floor)
    triggers prior relaxation only above the dead-zone threshold surp_thresh:
      excess_s = max(S_u - surp_thresh, 0.0)
      kappa_eff = kappa_prior / (1 + gamma_surp * excess_s^2).
    When d_scale_stream is provided, d_scale_cur uses strictly causal prefix mean over matured completions v + 6H <= u.
    When gamma_surp == 0.0 or S_u <= surp_thresh, reduces to fixed kappa_prior (C9 compute_causal_online_gate).
    """
    H = h6_core.H
    n_eval = int(eval_origins.size)
    w_out = np.full(n_eval, float(prior_weight_val), dtype=np.float64)
    if stream_origins.size == 0 or n_eval == 0:
        return w_out

    rho_gate = 0.5 ** (1.0 / (float(tau_gate_cycles) * float(cycle_frames)))
    completion_frames = stream_origins + 6 * H
    c_min = int(completion_frames[0])
    c_max = int(completion_frames[-1])
    comp_map = {int(completion_frames[i]): i for i in range(stream_origins.size)}

    u_max = int(np.max(eval_origins))
    eval_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_origins):
        u_int = int(u_val)
        if u_int < c_min:
            w_out[pos] = float(prior_weight_val)
        else:
            eval_lookup.setdefault(u_int, []).append(pos)

    m_acc = 0.0
    s_a = 0.0
    s_b = 0.0
    s_cross = 0.0
    cum_scale_sum = 0.0
    cum_scale_cnt = 0.0
    scale_floor_safe = float(scale_floor)
    scale_safe = max(float(d_scale), scale_floor_safe)
    use_causal_stream_scale = d_scale_stream is not None

    for tau in range(c_min, u_max + 1):
        if tau <= c_max and tau in comp_map:
            idx = comp_map[tau]
            m_acc = rho_gate * m_acc + 1.0
            s_a = rho_gate * s_a + float(err_a_sq[idx])
            s_b = rho_gate * s_b + float(err_b_sq[idx])
            s_cross = rho_gate * s_cross + float(err_cross[idx])
            if use_causal_stream_scale:
                cum_scale_sum += float(d_scale_stream[idx])
                cum_scale_cnt += 1.0
        if tau in eval_lookup:
            if m_acc <= 0.0:
                w_val = float(prior_weight_val)
            else:
                n_cyc = m_acc / float(cycle_frames)
                L_a = s_a / m_acc
                L_b = s_b / m_acc
                C_ab = s_cross / m_acc
                scale_cur = max(cum_scale_sum / cum_scale_cnt, scale_floor_safe) if (use_causal_stream_scale and cum_scale_cnt > 0.0) else scale_safe
                surprise = abs(L_a - L_b) / scale_cur
                excess_s = max(surprise - float(surp_thresh), 0.0)
                kappa_eff = float(kappa_prior) / (1.0 + float(gamma_surp) * (excess_s * excess_s))
                prior_term = kappa_eff * scale_cur
                delta_u = max(L_a + L_b - 2.0 * C_ab, 0.0)
                num = n_cyc * (L_a - C_ab) + prior_term * float(prior_weight_val)
                den = n_cyc * delta_u + prior_term + 1e-8
                w_val = float(np.clip(num / den, 0.0, 1.0))
            for pos in eval_lookup[tau]:
                w_out[pos] = w_val
    return w_out


def _compute_dual_gate_surprise_from_streams(
    *,
    res_3d: Mapping[str, Any],
    res_z: Mapping[str, Any],
    eval_origins: np.ndarray,
    d_scale_alpha: float,
    d_scale_zeta: float,
    alpha_pre: float,
    zeta_pre: float,
    cycle_frames: int,
    kappa_prior: float,
    gamma_surp: float,
    kappa_zeta: float,
    gamma_surp_zeta: float | None = None,
) -> dict[str, Any]:
    """Compute surprise-adaptive causal dual gate (alpha_u, w_zeta_u) from cached 3D and SelfZ streams."""
    gz = float(gamma_surp if gamma_surp_zeta is None else gamma_surp_zeta)
    sc3 = res_3d["stream_context"]
    scz = res_z["stream_context"]
    stream_origins = sc3["stream_origins"]

    alpha_3d_eval = compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=sc3["err_raw_sq"], err_b_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
        d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames,
        kappa_prior=kappa_prior, gamma_surp=gamma_surp,
    )
    blend_3d_eval = (1.0 - alpha_3d_eval[:, None]) * res_3d["pred_raw"] + alpha_3d_eval[:, None] * res_3d["pred_hub"]

    alpha_z_eval = compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=scz["stream_origins"],
        err_a_sq=scz["err_raw_sq"], err_b_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
        d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames,
        kappa_prior=kappa_prior, gamma_surp=gamma_surp,
    )
    blend_z_eval = (1.0 - alpha_z_eval[:, None]) * res_z["pred_raw"] + alpha_z_eval[:, None] * res_z["pred_hub"]

    if stream_origins.size > 0:
        alpha_3d_st = compute_surprise_adaptive_gate(
            eval_origins=stream_origins, stream_origins=stream_origins,
            err_a_sq=sc3["err_raw_sq"], err_b_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames,
            kappa_prior=kappa_prior, gamma_surp=gamma_surp,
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

    if stream_origins.size > 0:
        alpha_z_st = compute_surprise_adaptive_gate(
            eval_origins=stream_origins, stream_origins=scz["stream_origins"],
            err_a_sq=scz["err_raw_sq"], err_b_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames,
            kappa_prior=kappa_prior, gamma_surp=gamma_surp,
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

    w_zeta_u = compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
        d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames,
        kappa_prior=kappa_zeta, gamma_surp=gz,
    )
    pred_blend = (1.0 - w_zeta_u[:, None]) * blend_3d_eval + w_zeta_u[:, None] * blend_z_eval

    if stream_origins.size > 0:
        w_zeta_st = compute_surprise_adaptive_gate(
            eval_origins=stream_origins, stream_origins=stream_origins,
            err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
            d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames,
            kappa_prior=kappa_zeta, gamma_surp=gz,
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


def _apply_self_validation_beta_gate(
    *,
    dual_noW: Mapping[str, Any],
    dual_withW: Mapping[str, Any],
    stream_origins: np.ndarray,
    eval_origins: np.ndarray,
    cycle_frames: int,
    kappa_beta: float,
    gamma_surp: float,
    surp_thresh: float = SURP_THRESH_C11,
    d_scale_beta_floor: float = 0.05,
) -> dict[str, Any]:
    """Gate fast-weight prediction against W=0 surprise dual-gate prediction via strictly causal 6H realized errors."""
    if stream_origins.size > 0:
        e_pre = dual_noW["e_dual_stream"]
        e_ttt = dual_withW["e_dual_stream"]
        err_pre_sq = np.sum(e_pre * e_pre, axis=1)
        err_ttt_sq = np.sum(e_ttt * e_ttt, axis=1)
        err_cross = np.sum(e_pre * e_ttt, axis=1)
        d_scale_stream = np.sum((e_ttt - e_pre) ** 2, axis=1)
    else:
        err_pre_sq = np.empty(0, dtype=np.float64)
        err_ttt_sq = np.empty(0, dtype=np.float64)
        err_cross = np.empty(0, dtype=np.float64)
        d_scale_stream = np.empty(0, dtype=np.float64)

    beta_u = compute_surprise_adaptive_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_a_sq=err_pre_sq, err_b_sq=err_ttt_sq, err_cross=err_cross,
        d_scale=float(d_scale_beta_floor), prior_weight_val=0.0, cycle_frames=cycle_frames,
        kappa_prior=kappa_beta, gamma_surp=gamma_surp, surp_thresh=surp_thresh,
        d_scale_stream=d_scale_stream, scale_floor=float(d_scale_beta_floor),
    )
    pred_final = (1.0 - beta_u[:, None]) * dual_noW["pred_blend"] + beta_u[:, None] * dual_withW["pred_blend"]
    return {
        "pred_blend": pred_final,
        "beta_ttt_u": beta_u,
    }


def run_c11_surprise_selfval_ttt(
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
    steps: int,
    eta_s: float,
    eta_h: float,
    kappa_prior: float,
    gamma_surp: float,
    kappa_zeta: float,
    kappa_beta: float,
    d_scale_alpha: float,
    d_scale_zeta: float,
    op_h: Mapping[str, Any],
    h_obs_all: np.ndarray,
    h_filt_all: np.ndarray,
    C_sh_s: np.ndarray,
    C_sh_x: np.ndarray,
    zeta_pre: float,
) -> dict[str, Any]:
    """Run C11 Arm3 (Surprise Dual Gate, W=0) and Arm4 (Full-State Fast Weights + 6H Self-Validation Beta Gate)."""
    res_3d_noW = h6_c10.run_c10_branch_stream_and_eval(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
        u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=steps, eta_s=0.0, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
    )
    if abs(float(zeta_pre)) > 0.0:
        res_z_noW = h6_c10.run_c10_branch_stream_and_eval(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
            u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
            steps=steps, eta_s=0.0, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all,
            C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta_pre, eta_h=0.0,
        )
    else:
        res_z_noW = res_3d_noW

    dual_noW = _compute_dual_gate_surprise_from_streams(
        res_3d=res_3d_noW, res_z=res_z_noW, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta, alpha_pre=alpha_pre, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, kappa_prior=kappa_prior, gamma_surp=gamma_surp, kappa_zeta=kappa_zeta,
    )

    if float(eta_s) <= 0.0 and float(eta_h) <= 0.0:
        return {
            "arm3": dual_noW,
            "arm4": {**dual_noW, "beta_ttt_u": np.zeros(eval_origins.size, dtype=np.float64), "alpha_z_eval": dual_noW["alpha_z_eval"]},
            "Ws_eval": np.zeros((eval_origins.size, 3, 6), dtype=np.float64),
            "Wh_eval": None,
        }

    res_3d_W = h6_c10.run_c10_branch_stream_and_eval(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
        u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=steps, eta_s=eta_s, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
    )
    if abs(float(zeta_pre)) > 0.0:
        res_z_W = h6_c10.run_c10_branch_stream_and_eval(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
            u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
            steps=steps, eta_s=eta_s, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all,
            C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta_pre, eta_h=eta_h,
        )
    else:
        res_z_W = res_3d_W

    dual_withW = _compute_dual_gate_surprise_from_streams(
        res_3d=res_3d_W, res_z=res_z_W, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta, alpha_pre=alpha_pre, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, kappa_prior=kappa_prior, gamma_surp=gamma_surp, kappa_zeta=kappa_zeta,
    )

    stream_origins = res_3d_noW["stream_context"]["stream_origins"]

    arm4_gated = _apply_self_validation_beta_gate(
        dual_noW=dual_noW, dual_withW=dual_withW, stream_origins=stream_origins, eval_origins=eval_origins,
        cycle_frames=cycle_frames, kappa_beta=kappa_beta, gamma_surp=gamma_surp,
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
# 3. Inner Out-of-Sample Selection (in_fit -> in_cal -> in_val, Zero Outer Leakage)
# --------------------------------------------------------------------------------------
def select_c11_inner_hyperparams(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    min_origin: int,
    eta_arm1: float,
    lam_nl_raw: float,
    lam_nl_hub: float,
    alpha_pre_final: float,
) -> dict[str, Any]:
    """Select C11 closed-loop SelfZ & Surprise+SelfVal TTT hyperparameters faithfully simulating cal -> val shift."""
    H = h6_core.H
    in_b = h6_c9._fit_inner_3d_backbones(
        y=y, u_nom=u_nom, edges=edges, in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        min_origin=min_origin, eta_arm1=eta_arm1, lam_nl_raw=lam_nl_raw, lam_nl_hub=lam_nl_hub,
    )
    csf_in = in_b["csf_in"]
    x_in, s_in, o_in = csf_in["x"], csf_in["s"], csf_in["o"]
    huber_x_in = csf_in["huber_x"]
    sde_raw_in, sde_hub_in = in_b["sde_raw_in"], in_b["sde_hub_in"]

    io6, _, _ = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    ic6, icc6, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    tgt_x_cal = np.concatenate([x_in[ic6 + j * H] for j in (4, 5, 6)], axis=1)
    tgt_x_val = np.concatenate([x_in[iv6 + j * H] for j in (4, 5, 6)], axis=1)
    s0, s1 = WINDOWS["W_46"]

    # Out-of-fit alpha anchor computed strictly on in_cal (emulating final.cal anchor before test)
    cal_roll_3d = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=ic6, first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=0.0,
    )
    best_al_cal = (1e18, 0.0)
    for al_cand in h6_c6.GATE_ALPHA_GRID:
        pred_al = (1.0 - float(al_cand)) * cal_roll_3d["pred_raw"][:, s0:s1] + float(al_cand) * cal_roll_3d["pred_hub"][:, s0:s1]
        m_cal = h6_c4._cycle_equal_mse(tgt_x_cal, pred_al, icc6, in_cal_rng)
        if m_cal < best_al_cal[0] - 1e-12:
            best_al_cal = (m_cal, float(al_cand))
    alpha_in_cal = float(best_al_cal[1])

    fit_ref_3d = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_in_cal,
    )
    d_scale_alpha_in = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    # 1) Fit inner C11 exact closed-loop SelfZ and select (lam_sh, zeta_pre) using alpha_pre_final on inner.val
    A_raw_in, B_raw_in = in_b["raw_AB"]
    A_hub_in, B_hub_in = in_b["hub_AB"]
    z_fit_in = fit_c11_exact_closed_loop_z_operator(
        y=y, u_nom=u_nom, chart=in_b["chart_in"], s_arr=s_in, x_arr=x_in, o_arr=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"],
        u_perp=csf_in["u_perp"], sde_hub=sde_hub_in, sde_raw=sde_raw_in,
        A_raw=A_raw_in, B_raw=B_raw_in, A_hub=A_hub_in, B_hub=B_hub_in,
        edges=edges, fit_cycles=in_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, min_origin=min_origin,
    )
    op_h_in, h_obs_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_obs_all"], z_fit_in["h_filt_all"]
    c_sh_map = z_fit_in["c_sh_by_lam"]

    best_selfz: tuple[tuple[float, float, float], dict[str, Any]] | None = None
    for lam_sh in LAM_SH_GRID_C11:
        C_s = c_sh_map[float(lam_sh)]["C_sh_s"]
        C_x = c_sh_map[float(lam_sh)]["C_sh_x"]
        for zeta in ZETA_GRID_C11:
            if float(zeta) == 0.0 and lam_sh != LAM_SH_GRID_C11[-1]:
                continue
            roll_v = h6_c10.rollout_c10_macro_ode(
                sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
                origins=iv6, first_frame=first_frame, half_period=half_period, steps=6,
                alpha_blend=alpha_pre_final, op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s, C_sh_x=C_x, zeta=float(zeta),
            )
            mse_v = h6_c4._cycle_equal_mse(tgt_x_val, roll_v["pred_blend"][:, s0:s1], ivc6, in_val_rng)
            key = (mse_v, float(zeta), -float(lam_sh))
            if best_selfz is None or key < (best_selfz[0][0] - 1e-12, best_selfz[0][1], best_selfz[0][2]):
                best_selfz = (key, {"lam_sh": float(lam_sh), "zeta_pre": float(zeta), "val_mse": float(mse_v)})
    assert best_selfz is not None
    lam_sel = float(best_selfz[1]["lam_sh"])
    zeta_pre = float(best_selfz[1]["zeta_pre"])
    C_s_sel = c_sh_map[lam_sel]["C_sh_s"]
    C_x_sel = c_sh_map[lam_sel]["C_sh_x"]

    fit_ref_z = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_in_cal,
        op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_in = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_x_in["sig_fit"]

    # 2) Precompute W=0 streams and surprise dual-gate selection using genuine out-of-sample prior alpha_in_cal on in_val
    cache_3d: dict[float, dict[str, Any]] = {}
    for eta_s in ETA_S_GRID_C11:
        cache_3d[float(eta_s)] = h6_c10.run_c10_branch_stream_and_eval(
            sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
            u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
            steps=6, eta_s=float(eta_s), kappa_prior=KAPPA_PRIOR_GRID_C11[0], d_scale_alpha=d_scale_alpha_in,
        )

    cache_z: dict[tuple[float, float], dict[str, Any]] = {}
    for eta_h in ETA_H_GRID_C11:
        for eta_s in ETA_S_GRID_C11:
            if abs(zeta_pre) <= 0.0:
                cache_z[(float(eta_s), float(eta_h))] = cache_3d[float(eta_s)]
            else:
                cache_z[(float(eta_s), float(eta_h))] = h6_c10.run_c10_branch_stream_and_eval(
                    sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                    thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
                    u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
                    first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
                    steps=6, eta_s=float(eta_s), kappa_prior=KAPPA_PRIOR_GRID_C11[0], d_scale_alpha=d_scale_alpha_in,
                    op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
                    C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre, eta_h=float(eta_h),
                )

    # Select (kappa_prior, gamma_surp, kappa_zeta) for Arm3 (W=0) on in_val using anchor alpha_in_cal
    r3_0 = cache_3d[0.0]
    rz_0 = cache_z[(0.0, 0.0)]
    best_a3: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    kz_opts = KAPPA_ZETA_GRID_C11 if abs(zeta_pre) > 0.0 else (KAPPA_ZETA_GRID_C11[-1],)
    for kp in KAPPA_PRIOR_GRID_C11:
        for gs in GAMMA_SURP_GRID_C11:
            for kz in kz_opts:
                d_cand = _compute_dual_gate_surprise_from_streams(
                    res_3d=r3_0, res_z=rz_0, eval_origins=iv6,
                    d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                    alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames,
                    kappa_prior=float(kp), gamma_surp=float(gs), kappa_zeta=float(kz),
                )
                mv = h6_c4._cycle_equal_mse(tgt_x_val, d_cand["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                k_a3 = (mv, float(gs), -float(kp), -float(kz))
                if best_a3 is None or k_a3 < (best_a3[0][0] - 1e-12, best_a3[0][1], best_a3[0][2], best_a3[0][3]):
                    best_a3 = (k_a3, {"kappa_prior": float(kp), "gamma_surp": float(gs), "kappa_zeta": float(kz), "val_mse": float(mv), "dual_noW": d_cand})
    assert best_a3 is not None
    sel_a3 = best_a3[1]
    kp_sel, gs_sel, kz_sel = sel_a3["kappa_prior"], sel_a3["gamma_surp"], sel_a3["kappa_zeta"]
    dual_noW_sel = sel_a3["dual_noW"]

    # 3) Select (eta_s, eta_h, kappa_beta) for Arm4 (Self-Validated Kimi-Delta) on top of (kp_sel, gs_sel, kz_sel)
    stream_orig_in = r3_0["stream_context"]["stream_origins"]
    best_a4: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    for eta_s in ETA_S_GRID_C11:
        for eta_h in (ETA_H_GRID_C11 if abs(zeta_pre) > 0.0 else (0.0,)):
            if float(eta_s) == 0.0 and float(eta_h) == 0.0:
                mv0 = float(sel_a3["val_mse"])
                k0 = (mv0, -KAPPA_BETA_GRID_C11[-1], 0.0, 0.0)
                if best_a4 is None or k0 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k0, {"eta_s": 0.0, "eta_h": 0.0, "kappa_beta": float(KAPPA_BETA_GRID_C11[-1]), "val_mse": mv0})
                continue
            r3_w = cache_3d[float(eta_s)]
            rz_w = cache_z[(float(eta_s), float(eta_h))]
            dual_w = _compute_dual_gate_surprise_from_streams(
                res_3d=r3_w, res_z=rz_w, eval_origins=iv6,
                d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames,
                kappa_prior=kp_sel, gamma_surp=gs_sel, kappa_zeta=kz_sel,
            )
            for kb in KAPPA_BETA_GRID_C11:
                g4 = _apply_self_validation_beta_gate(
                    dual_noW=dual_noW_sel, dual_withW=dual_w, stream_origins=stream_orig_in, eval_origins=iv6,
                    cycle_frames=cycle_frames, kappa_beta=float(kb), gamma_surp=gs_sel,
                )
                mv4 = h6_c4._cycle_equal_mse(tgt_x_val, g4["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                k4 = (mv4, -float(kb), float(eta_s), float(eta_h))
                if best_a4 is None or k4 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k4, {"eta_s": float(eta_s), "eta_h": float(eta_h), "kappa_beta": float(kb), "val_mse": float(mv4)})
    assert best_a4 is not None

    return {
        "alpha_in_cal": float(alpha_in_cal),
        "lam_sh": lam_sel,
        "zeta_pre": zeta_pre,
        "val_mse_selfz": float(best_selfz[1]["val_mse"]),
        "arm3_surprise_gate": {"kappa_prior": kp_sel, "gamma_surp": gs_sel, "kappa_zeta": kz_sel, "val_mse": float(sel_a3["val_mse"])},
        "arm4_selfval_ttt": best_a4[1],
        "in_csh_audit": z_fit_in["c_sh_closed_audit"],
    }


# --------------------------------------------------------------------------------------
# 4. Task & Cohort Evaluation
# --------------------------------------------------------------------------------------
def evaluate_c11_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c4_task: Mapping[str, Any],
    c5_task: Mapping[str, Any],
    c6_task: Mapping[str, Any],
    c9_task: Mapping[str, Any],
    c10_task: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    """Run C11 exact closed-loop SelfZ + surprise dual-gate + 6H self-validated KimiTTT evaluation."""
    H = h6_core.H
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + H

    with np.load(h6_core.ROOT / c4_task["operator_archive"]["path"], allow_pickle=False) as z4_f:
        z4 = {k: z4_f[k] for k in z4_f.files}
    with np.load(h6_core.ROOT / c5_task["operator_archive"]["path"], allow_pickle=False) as z5_f:
        z5 = {k: z5_f[k] for k in z5_f.files}

    fs = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    in_fit_rng = list(fs["inner"]["fit_cycles"])
    in_cal_rng = list(fs["inner"]["calibration_cycles"])
    in_val_rng = list(fs["inner"]["validation_cycles"])
    fin_fit_rng = list(fs["final"]["fit_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    chart_fin = h6_core.b1_core.PCAChart(z5["pca_mean"], z5["pca_scale"], z5["pca_components"], z5["pca_eigenvalues"], int(rec["channels"]))
    fin_fit_slice = slice(int(edges[0]), int(edges[int(fin_fit_rng[1])]))
    csf_fin = h6_c9.extract_causal_slow_fast_perp(y, chart_fin, fin_fit_slice, cycle_frames)
    x_fin, s_fin, o_fin, u_perp_fin = csf_fin["x"], csf_fin["s"], csf_fin["o"], csf_fin["u_perp"]
    huber_fin = csf_fin["huber_x"]

    c4_op = h6_c6._load_c4_semi_from_npz(z4)
    c5_op = h6_c6._load_named_macro_sde_from_c5_npz(z5, "ItoSDE_Macro_h29")
    sde_raw_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c4_op["A"], B_lin=c4_op["B"], G_lin=c4_op["G"], b_lin=c4_op["b"],
        rbf_model=c4_op["rbf"], diff_model=c4_op["diff"], Q_1step=c4_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    sde_hub_k1, _ = h6_c4.build_macro_controlled_sde(
        A_lin=c5_op["A"], B_lin=c5_op["B"], G_lin=c5_op["G"], b_lin=c5_op["b"],
        rbf_model=c5_op["rbf"], diff_model=c5_op["diff"], Q_1step=c5_op["Q_1step"], dt=1.0, kappa=1.0,
    )
    alpha_3d = float(c6_task["inner_selection"]["alpha_3d"])
    arm1_eta = float(prev_task["arms"]["Arm1_state_h"]["config"].get("eta", 1e-2))

    # 1) Inner selection (strictly inside inner split with zero outer test exposure)
    inner_sel = select_c11_inner_hyperparams(
        y=y, u_nom=u_nom, edges=edges,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
        eta_arm1=arm1_eta, lam_nl_raw=float(c4_op["rbf"]["lam_nl"]), lam_nl_hub=float(c5_op["rbf"]["lam_nl"]),
        alpha_pre_final=alpha_3d,
    )

    # 2) Fit final exact closed-loop SelfZ operator strictly on final.fit
    z_op_fin = fit_c11_exact_closed_loop_z_operator(
        y=y, u_nom=u_nom, chart=chart_fin, s_arr=s_fin, x_arr=x_fin, o_arr=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"],
        u_perp=u_perp_fin, sde_hub=sde_hub_k1, sde_raw=sde_raw_k1,
        A_raw=c4_op["A"], B_raw=c4_op["B"], A_hub=c5_op["A"], B_hub=c5_op["B"],
        edges=edges, fit_cycles=fin_fit_rng, first_frame=first_frame, half_period=half_period,
        cycle_frames=cycle_frames, min_origin=min_origin,
    )
    lam_sh_sel = float(inner_sel["lam_sh"])
    zeta_pre = float(inner_sel["zeta_pre"])
    C_sh_s_sel = z_op_fin["c_sh_by_lam"][lam_sh_sel]["C_sh_s"]
    C_sh_x_sel = z_op_fin["c_sh_by_lam"][lam_sh_sel]["C_sh_x"]

    orig_fin6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    s0, s1 = WINDOWS["W_46"]
    fit_ref_3d = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_3d,
    )
    d_scale_alpha_fin = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    fit_ref_z = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_fin = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_fin["sig_fit"]

    test_origins = z5["common_test_origins"]
    test_cids = z5["common_test_cycle_ids"]
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * H] for j in range(h6_late.STRESS_STEPS)], axis=1)

    # 3) Evaluate 4 C11 arms on common_test_origins
    roll_arm1 = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
    )
    roll_arm2 = h6_c10.rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre,
    )
    a3_cfg = inner_sel["arm3_surprise_gate"]
    a4_cfg = inner_sel["arm4_selfval_ttt"]
    roll_ttt = run_c11_surprise_selfval_ttt(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=h6_late.STRESS_STEPS, eta_s=a4_cfg["eta_s"], eta_h=a4_cfg["eta_h"],
        kappa_prior=a3_cfg["kappa_prior"], gamma_surp=a3_cfg["gamma_surp"],
        kappa_zeta=a3_cfg["kappa_zeta"], kappa_beta=a4_cfg["kappa_beta"],
        d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
        op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta_pre=zeta_pre,
    )

    arms = {
        "C11_Arm1_3D_Frozen": h6_c8.score_deterministic_windows(
            pred_24=roll_arm1["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C11_Arm2_ExactCL_SelfZ_Frozen": h6_c8.score_deterministic_windows(
            pred_24=roll_arm2["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C11_Arm3_ExactCL_SurpriseGate": h6_c8.score_deterministic_windows(
            pred_24=roll_ttt["arm3"]["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C11_Arm4_Full_Surprise_SelfVal_KimiTTT": h6_c8.score_deterministic_windows(
            pred_24=roll_ttt["arm4"]["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
    }

    refs = {
        "C10_Arm2": c10_task["arms"]["C10_Arm2_ClosedLoop_SelfZ_Frozen"],
        "C10_Arm4": c10_task["arms"]["C10_Arm4_FullZ_DualGate_KimiTTT"],
        "C9_Arm3": c9_task["arms"]["C9_Arm3_3D_KimiTTT"],
        "C5_VAR2_h29_orig": c9_task["strong_references"]["C5_VAR2_h29_orig"],
        "Arm4_fullY_lagY_Ridge": c9_task["strong_references"]["Arm4_fullY_lagY_Ridge"],
    }

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    contrasts: dict[str, Any] = {"W_46": {}, "W_68": {}}
    for w in ("W_46", "W_68"):
        a1_w = arms["C11_Arm1_3D_Frozen"][w]
        for aname in ARM_ORDER_C11[1:]:
            contrasts[w][f"{aname}__minus__C11_Arm1_3D_Frozen"] = h6_c8._paired_det_diff(arms[aname][w], a1_w, cycle_keys)
        contrasts[w]["C11_Arm2__minus__C10_Arm2"] = h6_c8._paired_det_diff(arms["C11_Arm2_ExactCL_SelfZ_Frozen"][w], refs["C10_Arm2"][w], cycle_keys)
        contrasts[w]["C11_Arm4__minus__C10_Arm4"] = h6_c8._paired_det_diff(arms["C11_Arm4_Full_Surprise_SelfVal_KimiTTT"][w], refs["C10_Arm4"][w], cycle_keys)
        contrasts[w]["C11_Arm4__minus__C9_Arm3"] = h6_c8._paired_det_diff(arms["C11_Arm4_Full_Surprise_SelfVal_KimiTTT"][w], refs["C9_Arm3"][w], cycle_keys)
        for aname in ARM_ORDER_C11:
            contrasts[w][f"{aname}__minus__C5_VAR2_h29_orig"] = h6_c8._paired_det_diff(arms[aname][w], refs["C5_VAR2_h29_orig"][w], cycle_keys)
            if w == "W_46":
                contrasts[w][f"{aname}__minus__Arm4_fullY_lagY_Ridge"] = h6_c8._paired_det_diff(arms[aname][w], refs["Arm4_fullY_lagY_Ridge"][w], cycle_keys)

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": fin_tst_rng,
        "frozen_alpha_3d": alpha_3d,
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
            row: dict[str, Any] = {
                "alpha_3d_list": [float(tasks[k]["frozen_alpha_3d"]) for k in klist],
                "zeta_pre_list": [float(tasks[k]["inner_selection"]["zeta_pre"]) for k in klist],
                "gamma_surp_list": [float(tasks[k]["inner_selection"]["arm3_surprise_gate"]["gamma_surp"]) for k in klist],
                "arm4_alpha_z_mean": [float(tasks[k]["online_gate_stats"]["arm4_alpha_z_mean"]) for k in klist],
                "arm4_w_zeta_mean": [float(tasks[k]["online_gate_stats"]["arm4_w_zeta_u_mean"]) for k in klist],
                "arm4_beta_ttt_mean": [float(tasks[k]["online_gate_stats"]["arm4_beta_ttt_u_mean"]) for k in klist],
            }
            for aname in ARM_ORDER_C11:
                row[f"{aname}_SE"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            for aname in ARM_ORDER_C11[1:]:
                row[f"{aname}_minus_Arm1_SE"] = float(np.mean([tasks[k]["contrasts"][win][f"{aname}__minus__C11_Arm1_3D_Frozen"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C11_Arm2_minus_C10_Arm2_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C11_Arm2__minus__C10_Arm2"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C11_Arm4_minus_C10_Arm4_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C11_Arm4__minus__C10_Arm4"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C11_Arm4_minus_C9_Arm3_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C11_Arm4__minus__C9_Arm3"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C11_Arm4_minus_VAR2_rec_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C11_Arm4_Full_Surprise_SelfVal_KimiTTT__minus__C5_VAR2_h29_orig"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            if win == "W_46":
                row["C11_Arm4_minus_fullY_lagY_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C11_Arm4_Full_Surprise_SelfVal_KimiTTT__minus__Arm4_fullY_lagY_Ridge"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            return row

        f2 = [f"{rid}_fold_2"] if f"{rid}_fold_2" in tasks else []
        out[rid] = {
            "cohort_role": role,
            "W_46_fold_mean": _win_table("W_46", r_keys),
            "W_46_fold_2": _win_table("W_46", f2) if f2 else None,
            "W_68_fold_mean": _win_table("W_68", r_keys),
        }
    return out


def run_c11_closed_loop_surprise_ttt(output_path: Path = DEFAULT_C11_RESULTS) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c1_results = h6_core.strict_json_load(h6_c2.DEFAULT_C1_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c8_results = h6_core.strict_json_load(h6_c8.DEFAULT_C8_RESULTS)
    c9_results = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    c10_results = h6_core.strict_json_load(h6_c10.DEFAULT_C10_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    max_c8_repro_diff = 0.0
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C11] Running {key}...", flush=True)
            t_res = evaluate_c11_task(
                rec=rec, b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key], c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key], c5_task=c5_results["tasks"][key],
                c6_task=c6_results["tasks"][key], c9_task=c9_results["tasks"][key],
                c10_task=c10_results["tasks"][key], fold=fold,
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                c11_se = float(t_res["arms"]["C11_Arm1_3D_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                c8_se = float(c8_results["tasks"][key]["arms"]["C8_Det_Gated_Blend"][w]["cycle_equal_summary"]["trace_S_E"])
                max_c8_repro_diff = max(max_c8_repro_diff, abs(c11_se - c8_se))
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c11_closed_loop_surprise_ttt.v1",
        "status": "ok",
        "proposition": "Do exact 6-step trajectory C_sh optimization, surprise-adaptive prior relaxation, and 6H self-validated fast weights resolve overshoot on 4_fold_2, prior lock on Animal 5, and burst drag on Animal 6?",
        "max_arm1_abs_diff_vs_saved_c8_det_SE": float(max_c8_repro_diff),
        "per_animal_summary": _per_animal_summary(tasks),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = run_c11_closed_loop_surprise_ttt()
    print(f"max_arm1_abs_diff_vs_saved_c8_det_SE = {p['max_arm1_abs_diff_vs_saved_c8_det_SE']:.3e}")
    print("=== Per-Animal W_46 (fold mean) ===")
    for rid, row in p["per_animal_summary"].items():
        w = row["W_46_fold_mean"]
        print(
            f"  Animal {rid} ({row['cohort_role']:23s}, gs={w['gamma_surp_list']}, au4={[round(x,2) for x in w['arm4_alpha_z_mean']]}, beta4={[round(x,2) for x in w['arm4_beta_ttt_mean']]}): "
            f"Arm1={w['C11_Arm1_3D_Frozen_SE']:.4f}, "
            f"Arm2(ExCL-Z)={w['C11_Arm2_ExactCL_SelfZ_Frozen_SE']:.4f} ({w['C11_Arm2_ExactCL_SelfZ_Frozen_minus_Arm1_SE']:+.4f}), "
            f"Arm3(Surp)={w['C11_Arm3_ExactCL_SurpriseGate_SE']:.4f} ({w['C11_Arm3_ExactCL_SurpriseGate_minus_Arm1_SE']:+.4f}), "
            f"Arm4(Full)={w['C11_Arm4_Full_Surprise_SelfVal_KimiTTT_SE']:.4f} ({w['C11_Arm4_Full_Surprise_SelfVal_KimiTTT_minus_Arm1_SE']:+.4f}) | "
            f"vsC10_A4={w['C11_Arm4_minus_C10_Arm4_SE']:+.4f}, vsC9_A3={w['C11_Arm4_minus_C9_Arm3_SE']:+.4f}, vsVAR2={w['C11_Arm4_minus_VAR2_rec_SE']:+.4f}"
        )


if __name__ == "__main__":
    main()

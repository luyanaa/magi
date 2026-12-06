"""Control Card C10: Multi-Step Closed-Loop Self-Contained z_t (SNR Spectral Band) + Full-State Dual-Gate Kimi-Delta TTT.

Addresses the two empirical bottlenecks diagnosed in C9:
  1. SNR-Gated Spectral Band + 6-Step Closed-Loop Alignment: prevents post-hoc SVD floor clamping from
     inflating low-SNR noise modes (R^2_6 < 0 on Animals 4/5) and aligns h_t and C_sh end-to-end across 6-step
     closed-loop rollouts on fit_cycles.
  2. Full-State (W_u^(s), W_u^(h)) Kimi-Delta TTT + Causal Online Dual Gate (alpha_u, zeta_u): updates both
     3D fast-state and latent hidden-state fast weights causally (<= u) while online-gating SelfZ coupling
     from realized 6H forecasts (v + 6H <= u) so drifting animals (Animal 5) do not suffer static coupling drag.

Arms evaluated per animal (2, 4, 5, 6, 7) and per task (fold 1, fold 2):
  - C10_Arm1_3D_Frozen                    : Frozen 3D slow-fast blend (matches C8_Det_Gated_Blend / C9_Arm1_3D_Frozen)
  - C10_Arm2_ClosedLoop_SelfZ_Frozen      : SNR-band + 6-step closed-loop SelfZ z_t = [s_t, h_t], frozen at test
  - C10_Arm3_ClosedLoop_SelfZ_DualGateTTT : Closed-loop SelfZ + 3D W_u^(s) + causal dual gate (alpha_u, zeta_u)
  - C10_Arm4_FullZ_DualGate_KimiTTT       : Closed-loop SelfZ + full-state (W_u^(s), W_u^(h)) + causal dual gate
"""
from __future__ import annotations

import gc
import json
import math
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
import h6_c8_zero_noise_blend_card as h6_c8
import h6_c9_self_contained_kimi_ttt_card as h6_c9
import h6_late_path_replication_card as h6_late

DEFAULT_C10_RESULTS = ROUND_DIR / "c10_closed_loop_fullz_ttt_results.json"
WINDOWS = h6_late.WINDOWS

D_H_DEFAULT = h6_c9.D_H_DEFAULT
GAMMA_MIN_C10 = 0.78
GAMMA_MAX_C10 = 0.94
SIGMA_NOISE_C10 = 0.25
SIGMA_FULL_C10 = 0.55
BETA_OBS_C10 = h6_c9.BETA_OBS_DEFAULT

STEP_LOSS_WEIGHTS = (0.5, 0.5, 0.75, 1.0, 1.0, 1.0)
N_H_ALIGN_STEPS = 25
H_ALIGN_LR = 2e-3
H_ALIGN_REG = 0.05

LAM_SH_GRID = h6_c9.LAM_SH_GRID
ZETA_GRID = h6_c9.ZETA_GRID

ETA_S_GRID = h6_c9.ETA_TTT_GRID
ETA_H_GRID = (0.0, 0.05, 0.15)
KAPPA_PRIOR_GRID = h6_c9.KAPPA_PRIOR_GRID
KAPPA_ZETA_GRID = (0.0, 0.25, 1.0, 4.0)
C_CLIP_H = 3.0

ARM_ORDER_C10 = (
    "C10_Arm1_3D_Frozen",
    "C10_Arm2_ClosedLoop_SelfZ_Frozen",
    "C10_Arm3_ClosedLoop_SelfZ_DualGateTTT",
    "C10_Arm4_FullZ_DualGate_KimiTTT",
)


# --------------------------------------------------------------------------------------
# 1. SNR-Gated Spectral Band & 6-Step Closed-Loop Alignment
# --------------------------------------------------------------------------------------
def project_to_snr_spectral_band(
    A_raw: np.ndarray,
    A_hs_raw: np.ndarray,
    B_hs_raw: np.ndarray,
    G_h_raw: np.ndarray,
    b_h_raw: np.ndarray,
    *,
    gamma_min: float = GAMMA_MIN_C10,
    gamma_max: float = GAMMA_MAX_C10,
    sigma_noise: float = SIGMA_NOISE_C10,
    sigma_full: float = SIGMA_FULL_C10,
    sigma_snr_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    """Apply mode-wise SNR-gated spectral bounds [gamma_min_i, gamma_max] and drive damping."""
    u_a, s_raw, vt_a = np.linalg.svd(np.asarray(A_raw, dtype=np.float64), full_matrices=True)
    ref = s_raw if sigma_snr_ref is None else np.asarray(sigma_snr_ref, dtype=np.float64)
    g = np.clip((ref - float(sigma_noise)) / max(float(sigma_full) - float(sigma_noise), 1e-8), 0.0, 1.0)
    gamma_floor = g * float(gamma_min) + (1.0 - g) * np.minimum(s_raw, float(gamma_max))
    gamma = np.clip(s_raw, gamma_floor, float(gamma_max))
    A_proj = (u_a * gamma[None, :]) @ vt_a

    # Scale state/exogenous driving blocks in left singular basis so low-SNR modes are not amplified
    drive_diag = np.sqrt(0.20 + 0.80 * g)
    S_drive = (u_a * drive_diag[None, :]) @ u_a.T

    A_hs = h6_c9.clip_spectral_norm(S_drive @ np.asarray(A_hs_raw, dtype=np.float64), 0.25)
    B_hs = h6_c9.clip_spectral_norm(S_drive @ np.asarray(B_hs_raw, dtype=np.float64), 0.10)
    G_h = S_drive @ np.asarray(G_h_raw, dtype=np.float64)
    b_h = S_drive @ np.asarray(b_h_raw, dtype=np.float64)

    return {
        "A_hh": A_proj,
        "A_hs": A_hs,
        "B_hs": B_hs,
        "G_h": G_h,
        "b_h": b_h,
        "snr_gates": g,
        "sv_raw": s_raw,
        "sv_proj": np.linalg.svd(A_proj, compute_uv=False),
    }


def align_h_operator_closed_loop(
    *,
    op_h_init: Mapping[str, Any],
    h_obs_all: np.ndarray,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    orig_fit6: np.ndarray,
    w_norm6: np.ndarray,
    first_frame: float,
    half_period: float,
    n_h_align_steps: int = N_H_ALIGN_STEPS,
    lr: float = H_ALIGN_LR,
    reg_weight: float = H_ALIGN_REG,
    beta_obs: float = BETA_OBS_C10,
) -> dict[str, Any]:
    """Align h_t transition (A_hh, B_hh, A_hs, B_hs, G_h, b_h) over 6-step closed-loop fit rollouts."""
    H = h6_core.H
    d_h = int(op_h_init["d_h"])
    h_filt_init = h6_c9.assimilate_causal_h_state(
        h_obs=h_obs_all, s_arr=s_arr, u_nom=u_nom, op_h=op_h_init,
        first_frame=first_frame, half_period=half_period, beta_obs=beta_obs,
    )

    drv_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, orig_fit6 + j * H, H, first_frame, half_period) for j in range(6)],
        axis=0,
    )
    s_steps = np.stack([s_arr[orig_fit6 + j * H] for j in range(6)], axis=0)
    ds_steps = np.stack([s_arr[orig_fit6 + j * H] - s_arr[orig_fit6 + (j - 1) * H] for j in range(6)], axis=0)
    h_tgt_steps = np.stack([h_obs_all[orig_fit6 + (j + 1) * H] for j in range(6)], axis=0)

    t_w = torch.as_tensor(w_norm6, dtype=torch.float32)
    t_drv = torch.as_tensor(drv_steps, dtype=torch.float32)
    t_s = torch.as_tensor(s_steps, dtype=torch.float32)
    t_ds = torch.as_tensor(ds_steps, dtype=torch.float32)
    t_tgt = torch.as_tensor(h_tgt_steps, dtype=torch.float32)
    t_h0 = torch.as_tensor(h_filt_init[orig_fit6], dtype=torch.float32)
    t_hm1 = torch.as_tensor(h_filt_init[orig_fit6 - H], dtype=torch.float32)
    t_step_w = torch.as_tensor(STEP_LOSS_WEIGHTS, dtype=torch.float32)

    A0 = torch.as_tensor(op_h_init["A_hh"], dtype=torch.float32)
    B0 = torch.as_tensor(op_h_init["B_hh"], dtype=torch.float32)
    Ahs0 = torch.as_tensor(op_h_init["A_hs"], dtype=torch.float32)
    Bhs0 = torch.as_tensor(op_h_init["B_hs"], dtype=torch.float32)
    G0 = torch.as_tensor(op_h_init["G_h"], dtype=torch.float32)
    b0 = torch.as_tensor(op_h_init["b_h"], dtype=torch.float32)

    t_A = torch.nn.Parameter(A0.clone())
    t_B = torch.nn.Parameter(B0.clone())
    t_Ahs = torch.nn.Parameter(Ahs0.clone())
    t_Bhs = torch.nn.Parameter(Bhs0.clone())
    t_G = torch.nn.Parameter(G0.clone())
    t_b = torch.nn.Parameter(b0.clone())
    params = [t_A, t_B, t_Ahs, t_Bhs, t_G, t_b]

    def _eval_closed_loss() -> torch.Tensor:
        h_cur, h_prv = t_h0, t_hm1
        tot = torch.tensor(0.0, dtype=torch.float32)
        for j in range(6):
            h_nxt = (
                h_cur @ t_A.T
                + (h_cur - h_prv) @ t_B.T
                + t_s[j] @ t_Ahs.T
                + t_ds[j] @ t_Bhs.T
                + t_drv[j] @ t_G.T
                + t_b
            )
            step_mse = (t_w[:, None] * (h_nxt - t_tgt[j]) ** 2).sum()
            tot = tot + t_step_w[j] * step_mse
            h_prv, h_cur = h_cur, h_nxt
        return tot

    with torch.no_grad():
        init_roll_loss = float(_eval_closed_loss().item())

    if int(n_h_align_steps) > 0:
        opt = torch.optim.Adam(params, lr=float(lr))
        for _ in range(int(n_h_align_steps)):
            opt.zero_grad()
            roll_loss = _eval_closed_loss()
            reg = float(reg_weight) * (
                ((t_A - A0) ** 2).sum()
                + ((t_B - B0) ** 2).sum()
                + ((t_Ahs - Ahs0) ** 2).sum()
                + ((t_Bhs - Bhs0) ** 2).sum()
                + ((t_G - G0) ** 2).sum()
                + ((t_b - b0) ** 2).sum()
            )
            (roll_loss + reg).backward()
            opt.step()

    with torch.no_grad():
        final_unclipped_loss = float(_eval_closed_loss().item())
        A_opt = t_A.cpu().numpy().astype(np.float64)
        B_opt = t_B.cpu().numpy().astype(np.float64)
        Ahs_opt = t_Ahs.cpu().numpy().astype(np.float64)
        Bhs_opt = t_Bhs.cpu().numpy().astype(np.float64)
        G_opt = t_G.cpu().numpy().astype(np.float64)
        b_opt = t_b.cpu().numpy().astype(np.float64)

    snr_ref = op_h_init.get("sv_A_hh_raw")
    proj = project_to_snr_spectral_band(
        A_opt, Ahs_opt, Bhs_opt, G_opt, b_opt,
        gamma_min=float(op_h_init.get("gamma_min", GAMMA_MIN_C10)),
        gamma_max=float(op_h_init.get("gamma_max", GAMMA_MAX_C10)),
        sigma_snr_ref=np.asarray(snr_ref, dtype=np.float64) if snr_ref is not None else None,
    )
    B_proj = h6_c9.clip_spectral_norm(B_opt, 0.10)
    B_proj = h6_c9._stabilize_companion_b_hh(proj["A_hh"], B_proj, max_rho=0.96)

    out_op = dict(op_h_init)
    out_op.update(
        {
            "A_hh": proj["A_hh"],
            "B_hh": B_proj,
            "A_hs": proj["A_hs"],
            "B_hs": proj["B_hs"],
            "G_h": proj["G_h"],
            "b_h": proj["b_h"],
            "sv_A_hh": proj["sv_proj"],
            "snr_gates": proj["snr_gates"],
            "align_init_roll_loss": init_roll_loss,
            "align_final_unclipped_loss": final_unclipped_loss,
            "n_h_align_steps": int(n_h_align_steps),
        }
    )
    return out_op


def fit_closed_loop_self_contained_z_operator(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    chart: h6_core.b1_core.PCAChart,
    s_arr: np.ndarray,
    x_arr: np.ndarray,
    u_perp: np.ndarray,
    sde_hub: h6_c4.ControlledSDE,
    sde_raw: h6_c4.ControlledSDE,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    min_origin: int,
    d_h: int = D_H_DEFAULT,
    beta_obs: float = BETA_OBS_C10,
    lam_sh_grid: Sequence[float] = LAM_SH_GRID,
) -> dict[str, Any]:
    """Fit SNR-band closed-loop h_t operator and multi-step closed-loop coupled readout C_sh strictly on fit."""
    H = h6_core.H
    # 1) Base encoder + 1-step raw blocks from C9 helper
    base_fit = h6_c9.fit_self_contained_z_operator(
        y=y, u_nom=u_nom, chart=chart, s_arr=s_arr, x_arr=x_arr, u_perp=u_perp,
        sde_hub=sde_hub, sde_raw=sde_raw, edges=edges, fit_cycles=fit_cycles,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        min_origin=min_origin, d_h=d_h, beta_obs=beta_obs, lam_sh_grid=lam_sh_grid,
    )
    op_raw = dict(base_fit["op_h"])
    h_obs_all = base_fit["h_obs_all"]

    # Retrieve unclipped 1-step drive blocks on orig_fit1 to apply SNR-gated drive damping properly
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edges, fit_cycles, future_offset=2 * H, min_origin=min_origin)
    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(edges, fit_cycles, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    drv_fit1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, H, first_frame, half_period)
    feat_h = np.column_stack((
        h_obs_all[orig_fit1],
        h_obs_all[orig_fit1] - h_obs_all[orig_fit1 - H],
        s_arr[orig_fit1],
        s_arr[orig_fit1] - s_arr[orig_fit1 - H],
        drv_fit1,
    ))
    d_state_in = 2 * int(d_h) + 6
    d_feat = int(feat_h.shape[1])
    w_mx = w_norm1 @ feat_h
    w_my = w_norm1 @ h_obs_all[orig_fit1 + H]
    xc = feat_h - w_mx[None, :]
    yc = h_obs_all[orig_fit1 + H] - w_my[None, :]
    pen = np.concatenate((np.full(d_state_in, h6_c9.LAM_H_STATE_RIDGE), np.full(d_feat - d_state_in, h6_c9.LAM_H_DRV_RIDGE)))
    gram_h = xc.T @ (w_norm1[:, None] * xc) + np.diag(pen)
    W_h = h6_core.b1_core._chol_solve(np.linalg.cholesky(0.5 * (gram_h + gram_h.T)), xc.T @ (w_norm1[:, None] * yc))
    b_raw = w_my - w_mx @ W_h
    W_T = W_h.T

    # Step 1a: SNR-gated spectral band initialization
    snr_init = project_to_snr_spectral_band(
        W_T[:, :d_h],
        W_T[:, 2 * d_h : 2 * d_h + 3],
        W_T[:, 2 * d_h + 3 : 2 * d_h + 6],
        W_T[:, 2 * d_h + 6 :],
        b_raw,
    )
    B_init = h6_c9.clip_spectral_norm(W_T[:, d_h : 2 * d_h], 0.10)
    B_init = h6_c9._stabilize_companion_b_hh(snr_init["A_hh"], B_init, max_rho=0.96)
    op_h_init = dict(op_raw)
    op_h_init.update(
        {
            "gamma_min": float(GAMMA_MIN_C10),
            "gamma_max": float(GAMMA_MAX_C10),
            "A_hh_raw": W_T[:, :d_h],
            "B_hh_raw": W_T[:, d_h : 2 * d_h],
            "A_hh": snr_init["A_hh"],
            "B_hh": B_init,
            "A_hs": snr_init["A_hs"],
            "B_hs": snr_init["B_hs"],
            "G_h": snr_init["G_h"],
            "b_h": snr_init["b_h"],
            "sv_A_hh_raw": snr_init["sv_raw"],
            "sv_A_hh": snr_init["sv_proj"],
            "snr_gates": snr_init["snr_gates"],
        }
    )

    # Step 1b: 6-step closed-loop rollout alignment on orig_fit6
    op_h = align_h_operator_closed_loop(
        op_h_init=op_h_init, h_obs_all=h_obs_all, s_arr=s_arr, u_nom=u_nom,
        orig_fit6=orig_fit6, w_norm6=w_norm6, first_frame=first_frame, half_period=half_period,
        beta_obs=beta_obs,
    )
    h_filt_all = h6_c9.assimilate_causal_h_state(
        h_obs=h_obs_all, s_arr=s_arr, u_nom=u_nom, op_h=op_h,
        first_frame=first_frame, half_period=half_period, beta_obs=beta_obs,
    )

    # Step 1c: Stack closed-loop 6-step h_hat trajectory and fit multi-step coupled C_sh_s, C_sh_x
    n_f6 = int(orig_fit6.size)
    h_cur = h_filt_all[orig_fit6].copy()
    h_prv = h_filt_all[orig_fit6 - H].copy()
    h_feat_blocks = []
    t_blocks = []
    w_blocks = []
    A_hh_T, B_hh_T = op_h["A_hh"].T, op_h["B_hh"].T
    A_hs_T, B_hs_T = op_h["A_hs"].T, op_h["B_hs"].T
    G_h_T, b_h = op_h["G_h"].T, op_h["b_h"]

    for j in range(6):
        t_j = orig_fit6 + j * H
        t_blocks.append(t_j)
        w_blocks.append(float(STEP_LOSS_WEIGHTS[j]) * w_norm6)
        h_feat_blocks.append(np.column_stack((h_cur, h_cur - h_prv)))
        drv_j = h6_core.b1_pipeline.driver_features(u_nom, t_j, H, first_frame, half_period)
        h_nxt = (
            h_cur @ A_hh_T
            + (h_cur - h_prv) @ B_hh_T
            + s_arr[t_j] @ A_hs_T
            + (s_arr[t_j] - s_arr[t_j - H]) @ B_hs_T
            + drv_j @ G_h_T
            + b_h[None, :]
        )
        h_prv, h_cur = h_cur, h_nxt

    h_feat_flat = np.concatenate(h_feat_blocks, axis=0)
    t_flat = np.concatenate(t_blocks, axis=0)
    w_flat = np.concatenate(w_blocks, axis=0)
    w_flat /= float(np.sum(w_flat))

    mu_s_flat = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_hub, state_all=s_arr, u_nom=u_nom, origins=t_flat,
        first_frame=first_frame, half_period=half_period, steps=1, eval_dim=3,
    )
    res_s_flat = s_arr[t_flat + H] - mu_s_flat

    mu_x_flat = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_raw, state_all=x_arr, u_nom=u_nom, origins=t_flat,
        first_frame=first_frame, half_period=half_period, steps=1, eval_dim=3,
    )
    res_x_flat = x_arr[t_flat + H] - mu_x_flat

    c_sh_by_lam: dict[float, dict[str, np.ndarray]] = {}
    for lam_sh in lam_sh_grid:
        Ws_s, _ = h6_c4.fit_weighted_ridge(h_feat_flat, res_s_flat, w_flat, float(lam_sh), intercept=False)
        Ws_x, _ = h6_c4.fit_weighted_ridge(h_feat_flat, res_x_flat, w_flat, float(lam_sh), intercept=False)
        c_sh_by_lam[float(lam_sh)] = {"C_sh_s": Ws_s.T.copy(), "C_sh_x": Ws_x.T.copy()}

    return {
        "op_h": op_h,
        "h_obs_all": h_obs_all,
        "h_filt_all": h_filt_all,
        "c_sh_by_lam": c_sh_by_lam,
    }


# --------------------------------------------------------------------------------------
# 2. Generalized Kimi-Delta Fast Weights (W_s, W_h) & Full-State Coupled Rollout
# --------------------------------------------------------------------------------------
def compute_kimi_delta_fast_weights_generic(
    *,
    k_seq: np.ndarray,
    r_seq: np.ndarray,
    eval_origins: np.ndarray,
    adapt_start_frame: int,
    eta_ttt: float,
    lambda_forget: float = h6_c9.LAMBDA_FORGET_TTT,
    delta_max: float = h6_c9.DELTA_MAX_TTT,
) -> np.ndarray:
    """Strictly causal Kimi-Delta erase-and-write matrix W_u for arbitrary state dim (3 or d_h)."""
    H = h6_core.H
    d_phi = int(k_seq.shape[1])
    d_out = int(r_seq.shape[1])
    n_eval = int(eval_origins.size)
    W_eval = np.zeros((n_eval, d_out, d_phi), dtype=np.float64)
    if float(eta_ttt) <= 0.0 or n_eval == 0:
        return W_eval

    t_start = max(int(adapt_start_frame), 2 * H)
    t_max = int(np.max(eval_origins))
    if t_max < t_start:
        return W_eval

    forget_step = float(lambda_forget) ** (1.0 / float(H))
    lr_step = float(eta_ttt) / float(H)
    dmax_sq = float(delta_max) ** 2

    origin_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_origins):
        origin_lookup.setdefault(int(u_val), []).append(pos)

    W = np.zeros((d_out, d_phi), dtype=np.float64)
    for tau in range(t_start, t_max + 1):
        idx = tau - 2 * H
        k = k_seq[idx]
        r = r_seq[idx]
        wk = W @ k
        W = forget_step * (W - lr_step * np.outer(wk, k)) + lr_step * np.outer(r, k)
        if float(np.sum(W * W)) > dmax_sq:
            u_w, s_w, vt_w = np.linalg.svd(W, full_matrices=False)
            if float(s_w[0]) > float(delta_max):
                s_w = np.minimum(s_w, float(delta_max))
                W = (u_w * s_w[None, :]) @ vt_w
        if tau in origin_lookup:
            for pos in origin_lookup[tau]:
                W_eval[pos] = W
    return W_eval


def _precompute_h_pretrained_res(
    *,
    op_h: Mapping[str, Any],
    h_obs_all: np.ndarray,
    h_filt_all: np.ndarray,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    first_frame: float,
    half_period: float,
    c_clip_h: float = C_CLIP_H,
) -> np.ndarray:
    """Compute clipped 1-step latent residual h_obs[tau] - h_hat_{tau|tau-H}^pre for tau in [2H, T)."""
    H = h6_core.H
    T = s_arr.shape[0]
    tmh = np.arange(H, T - H, dtype=np.int64)
    drv = h6_core.b1_pipeline.driver_features(u_nom, tmh, H, first_frame, half_period)
    h_hat = (
        h_filt_all[tmh] @ op_h["A_hh"].T
        + (h_filt_all[tmh] - h_filt_all[tmh - H]) @ op_h["B_hh"].T
        + s_arr[tmh] @ op_h["A_hs"].T
        + (s_arr[tmh] - s_arr[tmh - H]) @ op_h["B_hs"].T
        + drv @ op_h["G_h"].T
        + op_h["b_h"][None, :]
    )
    r_h = h_obs_all[tmh + H] - h_hat
    return np.clip(r_h, -float(c_clip_h), float(c_clip_h))


def rollout_c10_macro_ode(
    *,
    sde_raw: h6_c4.ControlledSDE,
    sde_hub: h6_c4.ControlledSDE,
    x_all: np.ndarray,
    s_all: np.ndarray,
    o_all: np.ndarray,
    thr_x: np.ndarray,
    alpha_hub_scalar: float,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    steps: int,
    alpha_blend: float | np.ndarray,
    op_h: Mapping[str, Any] | None = None,
    h_filt_all: np.ndarray | None = None,
    C_sh_s: np.ndarray | None = None,
    C_sh_x: np.ndarray | None = None,
    zeta: float = 0.0,
    W_s_arr: np.ndarray | None = None,
    W_h_arr: np.ndarray | None = None,
    gamma_roll: float = h6_c9.GAMMA_ROLL_TTT,
    use_h_in_phi: bool = False,
    origin_chunk_size: int = 256,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Closed-loop rollout supporting both W_s_arr and latent W_h_arr fast weights; identical to C9/C8 when uncoupled."""
    if W_h_arr is None:
        return h6_c9.rollout_coupled_macro_ode(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=origins,
            first_frame=first_frame, half_period=half_period, steps=steps, alpha_blend=alpha_blend,
            op_h=op_h, h_filt_all=h_filt_all, C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta,
            W_arr=W_s_arr, gamma_roll=gamma_roll, use_h_in_phi=use_h_in_phi,
            origin_chunk_size=origin_chunk_size, dtype=dtype,
        )

    assert op_h is not None and h_filt_all is not None
    H = h6_core.H
    n_orig = int(origins.size)
    alpha_vec = np.full(n_orig, float(alpha_blend), dtype=np.float64) if np.ndim(alpha_blend) == 0 else np.asarray(alpha_blend, dtype=np.float64)
    drv_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, origins + j * H, H, first_frame, half_period) for j in range(steps)],
        axis=0,
    )
    d_h = int(op_h["d_h"])
    has_coup = C_sh_s is not None and C_sh_x is not None and abs(float(zeta)) > 0.0
    has_ws = W_s_arr is not None

    pred_raw = np.empty((n_orig, steps * 3), dtype=np.float64)
    pred_s_hub = np.empty((n_orig, steps * 3), dtype=np.float64)
    h_traj_out = np.empty((n_orig, steps, d_h), dtype=np.float64)

    t_A_hh = torch.as_tensor(op_h["A_hh"], dtype=dtype)
    t_B_hh = torch.as_tensor(op_h["B_hh"], dtype=dtype)
    t_A_hs = torch.as_tensor(op_h["A_hs"], dtype=dtype)
    t_B_hs = torch.as_tensor(op_h["B_hs"], dtype=dtype)
    t_G_h = torch.as_tensor(op_h["G_h"], dtype=dtype)
    t_b_h = torch.as_tensor(op_h["b_h"], dtype=dtype)
    if has_coup:
        z_f = float(zeta)
        t_Csh_s = torch.as_tensor(C_sh_s, dtype=dtype)
        t_Csh_x = torch.as_tensor(C_sh_x, dtype=dtype)

    chunk = max(1, int(origin_chunk_size))
    with torch.no_grad():
        for start in range(0, n_orig, chunk):
            end = min(n_orig, start + chunk)
            orig_c = origins[start:end]
            bsz = end - start

            x_cur = torch.as_tensor(x_all[orig_c], dtype=dtype)
            x_prv = torch.as_tensor(x_all[orig_c - H], dtype=dtype)
            s_cur = torch.as_tensor(s_all[orig_c], dtype=dtype)
            s_prv = torch.as_tensor(s_all[orig_c - H], dtype=dtype)
            h_cur = torch.as_tensor(h_filt_all[orig_c], dtype=dtype)
            h_prv = torch.as_tensor(h_filt_all[orig_c - H], dtype=dtype)

            t_Wh = torch.as_tensor(W_h_arr[start:end], dtype=dtype)
            t_Ws = torch.as_tensor(W_s_arr[start:end], dtype=dtype) if has_ws else None

            r_c = torch.empty((bsz, steps, 3), dtype=dtype)
            s_c = torch.empty((bsz, steps, 3), dtype=dtype)
            h_c = torch.empty((bsz, steps, d_h), dtype=dtype)
            ones_c = torch.ones((bsz, 1), dtype=dtype)

            for step_j in range(steps):
                drv_j = torch.as_tensor(drv_steps[step_j, start:end], dtype=dtype)
                ctrl_r = torch.cat((x_prv, drv_j), dim=-1)
                ctrl_s = torch.cat((s_prv, drv_j), dim=-1)

                x_nxt = x_cur + sde_raw.contract.dt * sde_raw.drift_fn(x_cur, ctrl_r)
                s_nxt = s_cur + sde_hub.contract.dt * sde_hub.drift_fn(s_cur, ctrl_s)

                dh = h_cur - h_prv
                h_feat = torch.cat((h_cur, dh), dim=-1)
                if has_coup:
                    x_nxt = x_nxt + z_f * (h_feat @ t_Csh_x.T)
                    s_nxt = s_nxt + z_f * (h_feat @ t_Csh_s.T)

                ds = s_cur - s_prv
                phi = torch.cat((ones_c, s_cur, ds, h_cur), dim=-1) if use_h_in_phi else torch.cat((ones_c, s_cur, ds), dim=-1)
                k_norm = phi / (torch.linalg.norm(phi, dim=-1, keepdim=True) + 1e-6)
                decay_j = float(gamma_roll) ** step_j

                h_nxt = h_cur @ t_A_hh.T + dh @ t_B_hh.T + s_cur @ t_A_hs.T + ds @ t_B_hs.T + drv_j @ t_G_h.T + t_b_h
                h_nxt = h_nxt + decay_j * torch.bmm(t_Wh, k_norm.unsqueeze(-1)).squeeze(-1)
                if has_ws and t_Ws is not None:
                    s_nxt = s_nxt + decay_j * torch.bmm(t_Ws, k_norm.unsqueeze(-1)).squeeze(-1)

                x_prv, x_cur = x_cur, x_nxt
                s_prv, s_cur = s_cur, s_nxt
                h_prv, h_cur = h_cur, h_nxt
                r_c[:, step_j, :] = x_cur
                s_c[:, step_j, :] = s_cur
                h_c[:, step_j, :] = h_cur

            pred_raw[start:end] = r_c.reshape(bsz, steps * 3).cpu().numpy().astype(np.float64)
            pred_s_hub[start:end] = s_c.reshape(bsz, steps * 3).cpu().numpy().astype(np.float64)
            h_traj_out[start:end] = h_c.cpu().numpy().astype(np.float64)

    pred_o_hub = h6_c5.predict_coupled_huber_paths(
        o0=o_all[origins], s0=s_all[origins], s_traj=pred_s_hub,
        thr=thr_x, alpha=alpha_hub_scalar, steps=steps,
    )
    pred_hub = pred_s_hub + pred_o_hub
    pred_blend = (1.0 - alpha_vec[:, None]) * pred_raw + alpha_vec[:, None] * pred_hub
    return {
        "pred_raw": pred_raw,
        "pred_s_hub": pred_s_hub,
        "pred_hub": pred_hub,
        "pred_blend": pred_blend,
        "h_traj": h_traj_out,
    }


def run_c10_branch_stream_and_eval(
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
    kappa_prior: float,
    d_scale_alpha: float,
    op_h: Mapping[str, Any] | None = None,
    h_obs_all: np.ndarray | None = None,
    h_filt_all: np.ndarray | None = None,
    C_sh_s: np.ndarray | None = None,
    C_sh_x: np.ndarray | None = None,
    zeta: float = 0.0,
    eta_h: float = 0.0,
) -> dict[str, Any]:
    """Run one branch (3D or SelfZ with optional W_s and W_h) causally over stream_origins and eval_origins."""
    H = h6_core.H
    fit_end = int(fit_cycles[1])
    adapt_start_frame = max(int(edges[fit_end]), 2 * H)
    use_h = op_h is not None and h_filt_all is not None and abs(float(zeta)) > 0.0

    k_seq, r_s_seq = h6_c9._precompute_phi_and_pretrained_res(
        sde_hub=sde_hub, s_arr=s_all, u_nom=u_nom, first_frame=first_frame, half_period=half_period,
        c_clip=c_clip_s, op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
        C_sh_s=C_sh_s if use_h else None, zeta=zeta if use_h else 0.0,
    )
    if use_h and h_obs_all is not None and float(eta_h) > 0.0:
        r_h_seq = _precompute_h_pretrained_res(
            op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all, s_arr=s_all,
            u_nom=u_nom, first_frame=first_frame, half_period=half_period, c_clip_h=C_CLIP_H,
        )
    else:
        r_h_seq = None

    u_max = int(np.max(eval_origins))
    v_stop = min(u_max - 6 * H + 1, x_all.shape[0] - 6 * H)
    if v_stop > adapt_start_frame:
        stream_origins = np.arange(adapt_start_frame, v_stop, dtype=np.int64)
        Ws_stream = compute_kimi_delta_fast_weights_generic(
            k_seq=k_seq, r_seq=r_s_seq, eval_origins=stream_origins,
            adapt_start_frame=adapt_start_frame, eta_ttt=eta_s,
        ) if float(eta_s) > 0.0 else None
        Wh_stream = compute_kimi_delta_fast_weights_generic(
            k_seq=k_seq, r_seq=r_h_seq, eval_origins=stream_origins,
            adapt_start_frame=adapt_start_frame, eta_ttt=eta_h,
        ) if (r_h_seq is not None and float(eta_h) > 0.0) else None

        roll_stream = rollout_c10_macro_ode(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=stream_origins,
            first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_pre,
            op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
            C_sh_s=C_sh_s if use_h else None, C_sh_x=C_sh_x if use_h else None, zeta=zeta if use_h else 0.0,
            W_s_arr=Ws_stream, W_h_arr=Wh_stream, use_h_in_phi=use_h,
        )
        tgt_stream_w46 = np.concatenate([x_all[stream_origins + j * H] for j in (4, 5, 6)], axis=1)
        s0, s1 = WINDOWS["W_46"]
        e_raw_stream = tgt_stream_w46 - roll_stream["pred_raw"][:, s0:s1]
        e_hub_stream = tgt_stream_w46 - roll_stream["pred_hub"][:, s0:s1]
        err_raw_sq = np.sum(e_raw_stream * e_raw_stream, axis=1)
        err_hub_sq = np.sum(e_hub_stream * e_hub_stream, axis=1)
        err_cross = np.sum(e_raw_stream * e_hub_stream, axis=1)
    else:
        stream_origins = np.empty(0, dtype=np.int64)
        e_raw_stream = np.empty((0, 9), dtype=np.float64)
        e_hub_stream = np.empty((0, 9), dtype=np.float64)
        err_raw_sq = np.empty(0, dtype=np.float64)
        err_hub_sq = np.empty(0, dtype=np.float64)
        err_cross = np.empty(0, dtype=np.float64)

    alpha_eval = h6_c9.compute_causal_online_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_raw_sq=err_raw_sq, err_hub_sq=err_hub_sq, err_cross=err_cross,
        d_scale=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
    )
    Ws_eval = compute_kimi_delta_fast_weights_generic(
        k_seq=k_seq, r_seq=r_s_seq, eval_origins=eval_origins,
        adapt_start_frame=adapt_start_frame, eta_ttt=eta_s,
    )
    Wh_eval = compute_kimi_delta_fast_weights_generic(
        k_seq=k_seq, r_seq=r_h_seq, eval_origins=eval_origins,
        adapt_start_frame=adapt_start_frame, eta_ttt=eta_h,
    ) if (r_h_seq is not None and float(eta_h) > 0.0) else None

    roll_eval = rollout_c10_macro_ode(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=eval_origins,
        first_frame=first_frame, half_period=half_period, steps=steps, alpha_blend=alpha_eval,
        op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
        C_sh_s=C_sh_s if use_h else None, C_sh_x=C_sh_x if use_h else None, zeta=zeta if use_h else 0.0,
        W_s_arr=Ws_eval if float(eta_s) > 0.0 else None, W_h_arr=Wh_eval, use_h_in_phi=use_h,
    )
    return {
        **roll_eval,
        "alpha_u": alpha_eval,
        "Ws_eval": Ws_eval,
        "Wh_eval": Wh_eval,
        "stream_context": {
            "stream_origins": stream_origins,
            "e_raw_stream": e_raw_stream,
            "e_hub_stream": e_hub_stream,
            "err_raw_sq": err_raw_sq,
            "err_hub_sq": err_hub_sq,
            "err_cross": err_cross,
        },
    }


def _combine_dual_gate_from_cached(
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
    kappa_zeta: float,
) -> dict[str, Any]:
    """Compute causal dual gate (alpha_u, w_zeta_u) and final blended predictions cleanly from cached streams."""
    sc3 = res_3d["stream_context"]
    scz = res_z["stream_context"]
    stream_origins = sc3["stream_origins"]

    blend_3d_eval, alpha_3d_eval = h6_c9._recompute_online_gate_sweep(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_raw_sq=sc3["err_raw_sq"], err_hub_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
        pred_raw_eval=res_3d["pred_raw"], pred_hub_eval=res_3d["pred_hub"],
        d_scale=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
    )
    blend_z_eval, alpha_z_eval = h6_c9._recompute_online_gate_sweep(
        eval_origins=eval_origins, stream_origins=scz["stream_origins"],
        err_raw_sq=scz["err_raw_sq"], err_hub_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
        pred_raw_eval=res_z["pred_raw"], pred_hub_eval=res_z["pred_hub"],
        d_scale=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
    )

    if abs(float(zeta_pre)) <= 0.0:
        return {
            "pred_blend": blend_3d_eval,
            "alpha_3d_eval": alpha_3d_eval,
            "alpha_z_eval": alpha_z_eval,
            "w_zeta_u": np.zeros(eval_origins.size, dtype=np.float64),
            "zeta_u": np.zeros(eval_origins.size, dtype=np.float64),
        }

    if stream_origins.size > 0:
        alpha_3d_stream = h6_c9.compute_causal_online_gate(
            eval_origins=stream_origins, stream_origins=stream_origins,
            err_raw_sq=sc3["err_raw_sq"], err_hub_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
            d_scale=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
        )
        alpha_z_stream = h6_c9.compute_causal_online_gate(
            eval_origins=stream_origins, stream_origins=scz["stream_origins"],
            err_raw_sq=scz["err_raw_sq"], err_hub_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
            d_scale=d_scale_alpha, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
        )
        e_3d = (1.0 - alpha_3d_stream[:, None]) * sc3["e_raw_stream"] + alpha_3d_stream[:, None] * sc3["e_hub_stream"]
        e_z = (1.0 - alpha_z_stream[:, None]) * scz["e_raw_stream"] + alpha_z_stream[:, None] * scz["e_hub_stream"]
        err_3d_sq = np.sum(e_3d * e_3d, axis=1)
        err_z_sq = np.sum(e_z * e_z, axis=1)
        err_cross_z = np.sum(e_3d * e_z, axis=1)
    else:
        err_3d_sq = np.empty(0, dtype=np.float64)
        err_z_sq = np.empty(0, dtype=np.float64)
        err_cross_z = np.empty(0, dtype=np.float64)

    w_zeta_u = h6_c9.compute_causal_online_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_raw_sq=err_3d_sq, err_hub_sq=err_z_sq, err_cross=err_cross_z,
        d_scale=d_scale_zeta, alpha_pre=1.0, cycle_frames=cycle_frames, kappa_prior=kappa_zeta,
    )
    pred_blend = (1.0 - w_zeta_u[:, None]) * blend_3d_eval + w_zeta_u[:, None] * blend_z_eval
    return {
        "pred_blend": pred_blend,
        "alpha_3d_eval": alpha_3d_eval,
        "alpha_z_eval": alpha_z_eval,
        "w_zeta_u": w_zeta_u,
        "zeta_u": w_zeta_u * float(zeta_pre),
    }


def run_c10_fullz_dual_gate_ttt(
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
    kappa_zeta: float,
    d_scale_alpha: float,
    d_scale_zeta: float,
    op_h: Mapping[str, Any],
    h_obs_all: np.ndarray,
    h_filt_all: np.ndarray,
    C_sh_s: np.ndarray,
    C_sh_x: np.ndarray,
    zeta_pre: float,
) -> dict[str, Any]:
    """Run strictly causal full-state Kimi-Delta (W_s, W_h) + causal dual gate (alpha_u, zeta_u)."""
    res_3d = run_c10_branch_stream_and_eval(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
        u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=steps, eta_s=eta_s, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
    )
    if abs(float(zeta_pre)) <= 0.0:
        out_empty = _combine_dual_gate_from_cached(
            res_3d=res_3d, res_z=res_3d, eval_origins=eval_origins,
            d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta,
            alpha_pre=alpha_pre, zeta_pre=0.0, cycle_frames=cycle_frames,
            kappa_prior=kappa_prior, kappa_zeta=kappa_zeta,
        )
        return {**res_3d, **out_empty, "res_3d": res_3d, "res_z": res_3d}

    res_z = run_c10_branch_stream_and_eval(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, c_clip_s=c_clip_s, alpha_hub_scalar=alpha_hub_scalar, alpha_pre=alpha_pre,
        u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, eval_origins=eval_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=steps, eta_s=eta_s, kappa_prior=kappa_prior, d_scale_alpha=d_scale_alpha,
        op_h=op_h, h_obs_all=h_obs_all, h_filt_all=h_filt_all,
        C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta_pre, eta_h=eta_h,
    )
    comb = _combine_dual_gate_from_cached(
        res_3d=res_3d, res_z=res_z, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta,
        alpha_pre=alpha_pre, zeta_pre=zeta_pre, cycle_frames=cycle_frames,
        kappa_prior=kappa_prior, kappa_zeta=kappa_zeta,
    )
    return {**res_z, **comb, "res_3d": res_3d, "res_z": res_z}


# --------------------------------------------------------------------------------------
# 3. Inner Selection (Strict inner.fit -> inner.val, Zero Outer Test Exposure)
# --------------------------------------------------------------------------------------
def select_c10_inner_hyperparams(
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
    alpha_pre: float,
) -> dict[str, Any]:
    """Select closed-loop SelfZ (lam_sh, zeta_pre) and DualGate/FullZ TTT hyperparams strictly on inner.val."""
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
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    tgt_x_val = np.concatenate([x_in[iv6 + j * H] for j in (4, 5, 6)], axis=1)
    s0, s1 = WINDOWS["W_46"]

    fit_ref_3d = rollout_c10_macro_ode(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_pre,
    )
    d_scale_alpha_in = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    # 1) Select (lam_sh, zeta_pre) for ClosedLoop SelfZ on inner.val
    z_fit_in = fit_closed_loop_self_contained_z_operator(
        y=y, u_nom=u_nom, chart=in_b["chart_in"], s_arr=s_in, x_arr=x_in, u_perp=csf_in["u_perp"],
        sde_hub=sde_hub_in, sde_raw=sde_raw_in, edges=edges, fit_cycles=in_fit_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    op_h_in, h_obs_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_obs_all"], z_fit_in["h_filt_all"]
    c_sh_map = z_fit_in["c_sh_by_lam"]

    best_selfz: tuple[tuple[float, float, float], dict[str, Any]] | None = None
    for lam_sh in LAM_SH_GRID:
        C_s = c_sh_map[float(lam_sh)]["C_sh_s"]
        C_x = c_sh_map[float(lam_sh)]["C_sh_x"]
        for zeta in ZETA_GRID:
            if float(zeta) == 0.0 and lam_sh != LAM_SH_GRID[-1]:
                continue
            roll_v = rollout_c10_macro_ode(
                sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
                origins=iv6, first_frame=first_frame, half_period=half_period, steps=6,
                alpha_blend=alpha_pre, op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s, C_sh_x=C_x, zeta=float(zeta),
            )
            mse_v = h6_c4._cycle_equal_mse(tgt_x_val, roll_v["pred_blend"][:, s0:s1], ivc6, in_val_rng)
            key = (mse_v, float(zeta), -float(lam_sh))
            if best_selfz is None or key < (best_selfz[0][0] - 1e-12, best_selfz[0][1], best_selfz[0][2]):
                best_selfz = (key, {"lam_sh": float(lam_sh), "zeta_pre": float(zeta), "val_mse": float(mse_v)})
    assert best_selfz is not None
    sel_selfz = best_selfz[1]
    lam_sel = float(sel_selfz["lam_sh"])
    zeta_pre = float(sel_selfz["zeta_pre"])
    C_s_sel = c_sh_map[lam_sel]["C_sh_s"]
    C_x_sel = c_sh_map[lam_sel]["C_sh_x"]

    fit_ref_z = rollout_c10_macro_ode(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_pre,
        op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_in = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_x_in["sig_fit"]

    # 2) Cache 3D and SelfZ inner streams across (eta_s, eta_h) once, then sweep (kappa_prior, kappa_zeta)
    cache_3d = {}
    for eta_s in ETA_S_GRID:
        cache_3d[float(eta_s)] = run_c10_branch_stream_and_eval(
            sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_pre,
            u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
            steps=6, eta_s=float(eta_s), kappa_prior=KAPPA_PRIOR_GRID[0], d_scale_alpha=d_scale_alpha_in,
        )

    def _select_dual_gate(eta_h_vals: Sequence[float]) -> dict[str, Any]:
        best: tuple[tuple[float, float, float, float, float], dict[str, Any]] | None = None
        for eta_h in eta_h_vals:
            for eta_s in ETA_S_GRID:
                r3 = cache_3d[float(eta_s)]
                if abs(zeta_pre) > 0.0:
                    rz = run_c10_branch_stream_and_eval(
                        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                        thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_pre,
                        u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
                        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
                        steps=6, eta_s=float(eta_s), kappa_prior=KAPPA_PRIOR_GRID[0], d_scale_alpha=d_scale_alpha_in,
                        op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
                        C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre, eta_h=float(eta_h),
                    )
                else:
                    rz = r3
                for kp in KAPPA_PRIOR_GRID:
                    kz_opts = KAPPA_ZETA_GRID if abs(zeta_pre) > 0.0 else (KAPPA_ZETA_GRID[-1],)
                    for kz in kz_opts:
                        comb = _combine_dual_gate_from_cached(
                            res_3d=r3, res_z=rz, eval_origins=iv6,
                            d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                            alpha_pre=alpha_pre, zeta_pre=zeta_pre, cycle_frames=cycle_frames,
                            kappa_prior=float(kp), kappa_zeta=float(kz),
                        )
                        mse_v = h6_c4._cycle_equal_mse(tgt_x_val, comb["pred_blend"][:, s0:s1], ivc6, in_val_rng)
                        key = (mse_v, -float(kp), -float(kz), float(eta_s), float(eta_h))
                        if best is None or key < (best[0][0] - 1e-12, best[0][1], best[0][2], best[0][3], best[0][4]):
                            best = (key, {
                                "eta_s": float(eta_s), "eta_h": float(eta_h),
                                "kappa_prior": float(kp), "kappa_zeta": float(kz), "val_mse": float(mse_v),
                            })
        assert best is not None
        return best[1]

    return {
        "lam_sh": lam_sel,
        "zeta_pre": zeta_pre,
        "val_mse_selfz": float(sel_selfz["val_mse"]),
        "arm3_dual_gate": _select_dual_gate((0.0,)),
        "arm4_fullz_ttt": _select_dual_gate(ETA_H_GRID),
        "in_align_init_loss": float(op_h_in["align_init_roll_loss"]),
        "in_align_final_unclipped_loss": float(op_h_in["align_final_unclipped_loss"]),
        "in_sv_A_hh_raw": [float(v) for v in op_h_in["sv_A_hh_raw"]],
        "in_sv_A_hh_proj": [float(v) for v in op_h_in["sv_A_hh"]],
        "in_snr_gates": [float(v) for v in op_h_in["snr_gates"]],
    }


# --------------------------------------------------------------------------------------
# 4. Task & Cohort Evaluation
# --------------------------------------------------------------------------------------
def evaluate_c10_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c4_task: Mapping[str, Any],
    c5_task: Mapping[str, Any],
    c6_task: Mapping[str, Any],
    c9_task: Mapping[str, Any],
    fold: int,
) -> dict[str, Any]:
    """Run C10 closed-loop SNR SelfZ + FullZ Dual-Gate KimiTTT evaluation on one (record, fold) task."""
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

    # 1) Inner selection (strictly on inner.fit -> inner.val)
    inner_sel = select_c10_inner_hyperparams(
        y=y, u_nom=u_nom, edges=edges,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
        eta_arm1=arm1_eta, lam_nl_raw=float(c4_op["rbf"]["lam_nl"]), lam_nl_hub=float(c5_op["rbf"]["lam_nl"]),
        alpha_pre=alpha_3d,
    )

    # 2) Fit final closed-loop SelfZ operator strictly on final.fit
    z_op_fin = fit_closed_loop_self_contained_z_operator(
        y=y, u_nom=u_nom, chart=chart_fin, s_arr=s_fin, x_arr=x_fin, u_perp=u_perp_fin,
        sde_hub=sde_hub_k1, sde_raw=sde_raw_k1, edges=edges, fit_cycles=fin_fit_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    lam_sh_sel = float(inner_sel["lam_sh"])
    zeta_pre = float(inner_sel["zeta_pre"])
    C_sh_s_sel = z_op_fin["c_sh_by_lam"][lam_sh_sel]["C_sh_s"]
    C_sh_x_sel = z_op_fin["c_sh_by_lam"][lam_sh_sel]["C_sh_x"]

    orig_fin6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    s0, s1 = WINDOWS["W_46"]
    fit_ref_3d = rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_3d,
    )
    d_scale_alpha_fin = float(np.mean(np.sum((fit_ref_3d["pred_raw"][:, s0:s1] - fit_ref_3d["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    fit_ref_z = rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre,
    )
    d_scale_zeta_fin = float(np.mean(np.sum((fit_ref_z["pred_blend"][:, s0:s1] - fit_ref_3d["pred_blend"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_fin["sig_fit"]

    test_origins = z5["common_test_origins"]
    test_cids = z5["common_test_cycle_ids"]
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * H] for j in range(h6_late.STRESS_STEPS)], axis=1)

    # 3) Evaluate 4 C10 arms on common_test_origins
    roll_arm1 = rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
    )
    roll_arm2 = rollout_c10_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre,
    )
    a3_cfg = inner_sel["arm3_dual_gate"]
    roll_arm3 = run_c10_fullz_dual_gate_ttt(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=h6_late.STRESS_STEPS, eta_s=a3_cfg["eta_s"], eta_h=0.0,
        kappa_prior=a3_cfg["kappa_prior"], kappa_zeta=a3_cfg["kappa_zeta"],
        d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
        op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta_pre=zeta_pre,
    )
    a4_cfg = inner_sel["arm4_fullz_ttt"]
    roll_arm4 = run_c10_fullz_dual_gate_ttt(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=h6_late.STRESS_STEPS, eta_s=a4_cfg["eta_s"], eta_h=a4_cfg["eta_h"],
        kappa_prior=a4_cfg["kappa_prior"], kappa_zeta=a4_cfg["kappa_zeta"],
        d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
        op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta_pre=zeta_pre,
    )

    arms = {
        "C10_Arm1_3D_Frozen": h6_c8.score_deterministic_windows(
            pred_24=roll_arm1["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C10_Arm2_ClosedLoop_SelfZ_Frozen": h6_c8.score_deterministic_windows(
            pred_24=roll_arm2["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C10_Arm3_ClosedLoop_SelfZ_DualGateTTT": h6_c8.score_deterministic_windows(
            pred_24=roll_arm3["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C10_Arm4_FullZ_DualGate_KimiTTT": h6_c8.score_deterministic_windows(
            pred_24=roll_arm4["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
    }

    # Include C9 & prior strong references on identical common_test_origins
    refs = {
        "C9_Arm2_SelfZ_Frozen": c9_task["arms"]["C9_Arm2_SelfZ_Frozen"],
        "C9_Arm3_3D_KimiTTT": c9_task["arms"]["C9_Arm3_3D_KimiTTT"],
        "C9_Arm4_SelfZ_KimiTTT": c9_task["arms"]["C9_Arm4_SelfZ_KimiTTT"],
        "C5_VAR2_h29_orig": c9_task["strong_references"]["C5_VAR2_h29_orig"],
        "Arm4_fullY_lagY_Ridge": c9_task["strong_references"]["Arm4_fullY_lagY_Ridge"],
    }

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    contrasts: dict[str, Any] = {"W_46": {}, "W_68": {}}
    for w in ("W_46", "W_68"):
        a1_w = arms["C10_Arm1_3D_Frozen"][w]
        for aname in ARM_ORDER_C10[1:]:
            contrasts[w][f"{aname}__minus__C10_Arm1_3D_Frozen"] = h6_c8._paired_det_diff(arms[aname][w], a1_w, cycle_keys)
        contrasts[w]["C10_Arm2__minus__C9_Arm2"] = h6_c8._paired_det_diff(
            arms["C10_Arm2_ClosedLoop_SelfZ_Frozen"][w], refs["C9_Arm2_SelfZ_Frozen"][w], cycle_keys,
        )
        contrasts[w]["C10_Arm3__minus__C9_Arm3"] = h6_c8._paired_det_diff(
            arms["C10_Arm3_ClosedLoop_SelfZ_DualGateTTT"][w], refs["C9_Arm3_3D_KimiTTT"][w], cycle_keys,
        )
        contrasts[w]["C10_Arm4__minus__C9_Arm4"] = h6_c8._paired_det_diff(
            arms["C10_Arm4_FullZ_DualGate_KimiTTT"][w], refs["C9_Arm4_SelfZ_KimiTTT"][w], cycle_keys,
        )
        for aname in ARM_ORDER_C10:
            contrasts[w][f"{aname}__minus__C5_VAR2_h29_orig"] = h6_c8._paired_det_diff(arms[aname][w], refs["C5_VAR2_h29_orig"][w], cycle_keys)
            if w == "W_46":
                contrasts[w][f"{aname}__minus__Arm4_fullY_lagY_Ridge"] = h6_c8._paired_det_diff(arms[aname][w], refs["Arm4_fullY_lagY_Ridge"][w], cycle_keys)

    # 4) Latent state self-containment diagnostics for C10 ClosedLoop vs C9 SelfZ
    hidden_c10 = h6_c9.compute_hidden_state_diagnostics(
        y=y, u_nom=u_nom, chart_fin=chart_fin, s_fin=s_fin, o_fin=o_fin, huber_fin=huber_fin,
        sde_raw_k1=sde_raw_k1, sde_hub_k1=sde_hub_k1, z_op_fin=z_op_fin,
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_pre, alpha_3d=alpha_3d,
        prev_task=prev_task, test_origins=test_origins, first_frame=first_frame, half_period=half_period,
        roll_selfz_frozen=roll_arm2,
    )
    # Also compute C10 FullZ TTT latent step-1..8 recovery when eta_h > 0
    h_obs_seq = np.stack([z_op_fin["h_obs_all"][test_origins + (j + 1) * H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    h_ttt_pred = roll_arm4["res_z"]["h_traj"] if roll_arm4["res_z"]["h_traj"] is not None else roll_arm2["h_traj"]
    h_ttt_r2 = []
    for k in range(h6_late.STRESS_STEPS):
        tk = h_obs_seq[:, k, :]
        qk = h_ttt_pred[:, k, :]
        tc = tk - np.mean(tk, axis=0, keepdims=True)
        h_ttt_r2.append(float(1.0 - np.sum((tk - qk) ** 2) / max(float(np.sum(tc * tc)), 1e-12)))

    c9_selfz = c9_task["hidden_state_diagnostics"]["C9_SelfZ"]
    c10_selfz = hidden_c10["C9_SelfZ"]

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": fin_tst_rng,
        "frozen_alpha_3d": alpha_3d,
        "d_scale_alpha_fin": d_scale_alpha_fin,
        "d_scale_zeta_fin": d_scale_zeta_fin,
        "inner_selection": inner_sel,
        "online_gate_stats": {
            "arm3_alpha_u_mean": float(np.mean(roll_arm3["alpha_z_eval"])),
            "arm3_w_zeta_u_mean": float(np.mean(roll_arm3["w_zeta_u"])),
            "arm3_zeta_u_mean": float(np.mean(roll_arm3["zeta_u"])),
            "arm4_alpha_u_mean": float(np.mean(roll_arm4["alpha_z_eval"])),
            "arm4_w_zeta_u_mean": float(np.mean(roll_arm4["w_zeta_u"])),
            "arm4_zeta_u_mean": float(np.mean(roll_arm4["zeta_u"])),
            "arm4_Wh_norm_mean": float(np.mean([np.linalg.norm(w, ord=2) for w in roll_arm4["Wh_eval"]])) if roll_arm4["Wh_eval"] is not None else 0.0,
            "arm4_Ws_norm_mean": float(np.mean([np.linalg.norm(w, ord=2) for w in roll_arm4["Ws_eval"]])),
        },
        "hidden_state_diagnostics": {
            "C10_ClosedLoop_SelfZ": c10_selfz,
            "C10_FullZ_TTT_r2_steps_1to8": h_ttt_r2,
            "C9_SelfZ_ref": {
                "E_step6": float(c9_selfz["E_step6"]),
                "E_step8": float(c9_selfz["E_step8"]),
                "cos6": float(c9_selfz["cos_sim_steps_1to8"][5]),
                "r2_6": float(c9_selfz["r2_steps_1to8"][5]),
            },
            "delta_r2_step6_C10_minus_C9": float(c10_selfz["r2_steps_1to8"][5] - c9_selfz["r2_steps_1to8"][5]),
            "delta_cos_step6_C10_minus_C9": float(c10_selfz["cos_sim_steps_1to8"][5] - c9_selfz["cos_sim_steps_1to8"][5]),
            "Arm3_unconstrained_q": hidden_c10["Arm3_unconstrained_q"],
            "Unbounded_divergent_q": hidden_c10["Unbounded_divergent_q"],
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
                "zeta_pre_list": [float(tasks[k]["inner_selection"]["zeta_pre"]) for k in klist],
                "arm3_w_zeta_u_mean": [float(tasks[k]["online_gate_stats"]["arm3_w_zeta_u_mean"]) for k in klist],
                "arm4_eta_s_list": [float(tasks[k]["inner_selection"]["arm4_fullz_ttt"]["eta_s"]) for k in klist],
                "arm4_eta_h_list": [float(tasks[k]["inner_selection"]["arm4_fullz_ttt"]["eta_h"]) for k in klist],
                "arm4_w_zeta_u_mean": [float(tasks[k]["online_gate_stats"]["arm4_w_zeta_u_mean"]) for k in klist],
            }
            for aname in ARM_ORDER_C10:
                row[f"{aname}_SE"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            for aname in ARM_ORDER_C10[1:]:
                row[f"{aname}_minus_Arm1_SE"] = float(np.mean([tasks[k]["contrasts"][win][f"{aname}__minus__C10_Arm1_3D_Frozen"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C10_Arm2_minus_C9_Arm2_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C10_Arm2__minus__C9_Arm2"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C10_Arm3_minus_C9_Arm3_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C10_Arm3__minus__C9_Arm3"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["C10_Arm4_minus_C9_Arm4_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C10_Arm4__minus__C9_Arm4"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            if win == "W_46":
                row["C10_Arm4_minus_fullY_lagY_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C10_Arm4_FullZ_DualGate_KimiTTT__minus__Arm4_fullY_lagY_Ridge"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            return row

        f2 = [f"{rid}_fold_2"] if f"{rid}_fold_2" in tasks else []
        out[rid] = {
            "cohort_role": role,
            "W_46_fold_mean": _win_table("W_46", r_keys),
            "W_46_fold_2": _win_table("W_46", f2) if f2 else None,
            "W_68_fold_mean": _win_table("W_68", r_keys),
            "latent_recovery_fold_mean": {
                "C10_E_step6": float(np.mean([tasks[k]["hidden_state_diagnostics"]["C10_ClosedLoop_SelfZ"]["E_step6"] for k in r_keys])),
                "C10_E_step8": float(np.mean([tasks[k]["hidden_state_diagnostics"]["C10_ClosedLoop_SelfZ"]["E_step8"] for k in r_keys])),
                "C10_cos6": float(np.mean([tasks[k]["hidden_state_diagnostics"]["C10_ClosedLoop_SelfZ"]["cos_sim_steps_1to8"][5] for k in r_keys])),
                "C10_r2_6": float(np.mean([tasks[k]["hidden_state_diagnostics"]["C10_ClosedLoop_SelfZ"]["r2_steps_1to8"][5] for k in r_keys])),
                "C10_FullZ_TTT_r2_6": float(np.mean([tasks[k]["hidden_state_diagnostics"]["C10_FullZ_TTT_r2_steps_1to8"][5] for k in r_keys])),
                "C9_r2_6": float(np.mean([tasks[k]["hidden_state_diagnostics"]["C9_SelfZ_ref"]["r2_6"] for k in r_keys])),
                "delta_r2_6_C10_minus_C9": float(np.mean([tasks[k]["hidden_state_diagnostics"]["delta_r2_step6_C10_minus_C9"] for k in r_keys])),
            },
        }
    return out


def run_c10_closed_loop_fullz_ttt(output_path: Path = DEFAULT_C10_RESULTS) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c1_results = h6_core.strict_json_load(h6_c2.DEFAULT_C1_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c8_results = h6_core.strict_json_load(h6_c8.DEFAULT_C8_RESULTS)
    c9_results = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    max_c8_repro_diff = 0.0
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C10] Running {key}...", flush=True)
            t_res = evaluate_c10_task(
                rec=rec, b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key], c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key], c5_task=c5_results["tasks"][key],
                c6_task=c6_results["tasks"][key], c9_task=c9_results["tasks"][key], fold=fold,
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                c10_se = float(t_res["arms"]["C10_Arm1_3D_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                c8_se = float(c8_results["tasks"][key]["arms"]["C8_Det_Gated_Blend"][w]["cycle_equal_summary"]["trace_S_E"])
                max_c8_repro_diff = max(max_c8_repro_diff, abs(c10_se - c8_se))
            gc.collect()
        del rec
        gc.collect()

    mean_r2_6_c10 = float(np.mean([t["hidden_state_diagnostics"]["C10_ClosedLoop_SelfZ"]["r2_steps_1to8"][5] for t in tasks.values()]))
    mean_r2_6_c9 = float(np.mean([t["hidden_state_diagnostics"]["C9_SelfZ_ref"]["r2_6"] for t in tasks.values()]))

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c10_closed_loop_fullz_ttt.v1",
        "status": "ok",
        "proposition": "Do SNR-gated spectral bounds + 6-step closed-loop alignment of z_t and full-state (W_s, W_h) dual-gate (alpha_u, zeta_u) Kimi-Delta TTT improve latent recovery and resolve Animal 5 vs Animal 7 trade-offs?",
        "max_arm1_abs_diff_vs_saved_c8_det_SE": float(max_c8_repro_diff),
        "all10_mean_r2_step6_C10": mean_r2_6_c10,
        "all10_mean_r2_step6_C9": mean_r2_6_c9,
        "per_animal_summary": _per_animal_summary(tasks),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = run_c10_closed_loop_fullz_ttt()
    print(f"max_arm1_abs_diff_vs_saved_c8_det_SE = {p['max_arm1_abs_diff_vs_saved_c8_det_SE']:.3e}")
    print(f"all10_mean_r2_step6: C9={p['all10_mean_r2_step6_C9']:+.4f} -> C10={p['all10_mean_r2_step6_C10']:+.4f}")
    print("=== Per-Animal W_46 (fold mean) ===")
    for rid, row in p["per_animal_summary"].items():
        w = row["W_46_fold_mean"]
        lr = row["latent_recovery_fold_mean"]
        print(
            f"  Animal {rid} ({row['cohort_role']:23s}, zpre={w['zeta_pre_list']}, wz3={[round(x,2) for x in w['arm3_w_zeta_u_mean']]}): "
            f"Arm1={w['C10_Arm1_3D_Frozen_SE']:.4f}, "
            f"Arm2(CL-SelfZ)={w['C10_Arm2_ClosedLoop_SelfZ_Frozen_SE']:.4f} ({w['C10_Arm2_ClosedLoop_SelfZ_Frozen_minus_Arm1_SE']:+.4f}), "
            f"Arm3(DualTTT)={w['C10_Arm3_ClosedLoop_SelfZ_DualGateTTT_SE']:.4f} ({w['C10_Arm3_ClosedLoop_SelfZ_DualGateTTT_minus_Arm1_SE']:+.4f}), "
            f"Arm4(FullZ-TTT)={w['C10_Arm4_FullZ_DualGate_KimiTTT_SE']:.4f} ({w['C10_Arm4_FullZ_DualGate_KimiTTT_minus_Arm1_SE']:+.4f}) | "
            f"E6={lr['C10_E_step6']:.3f}, r2_6: {lr['C9_r2_6']:+.3f}->{lr['C10_r2_6']:+.3f}"
        )


if __name__ == "__main__":
    main()

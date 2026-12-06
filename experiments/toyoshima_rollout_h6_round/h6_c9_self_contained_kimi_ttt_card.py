"""Control Card C9: Causal Slow-Fast Decomposition + Self-Contained Hidden State z_t + Kimi-Delta Online TTT.

Clean 2x2 factorial experiment evaluating two orthogonal additions over C8 zero-noise frozen deterministic blend:
  1. Dynamically Self-Contained Hidden State z_t = [s_t, h_t] (recovered partially from fast orthogonal signal u_perp
     with Spectral-Band Dissipative-Orthogonal bounds [gamma_min, gamma_max] preventing collapse and explosion).
  2. Causal Kimi-Delta Online Test-Time Training (erase-and-write fast weights W_u on transition residuals + online
     causal gate adaptation alpha_u, strictly observing transitions completed <= test origin u).

Arms evaluated per animal (2, 4, 5, 6, 7) and per task (fold 1, fold 2):
  - C9_Arm1_3D_Frozen   : d_h = 0, frozen pretrained backbone (exact C8_Det_Gated_Blend baseline)
  - C9_Arm2_SelfZ_Frozen: d_h = 3 self-contained z_t = [s_t, h_t], frozen pretrained backbone
  - C9_Arm3_3D_KimiTTT  : d_h = 0, frozen 3D backbone + causal Kimi-Delta TTT (W_u + online alpha_u)
  - C9_Arm4_SelfZ_KimiTTT: d_h = 3 self-contained z_t + causal Kimi-Delta TTT (W_u + online alpha_u)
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
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow

DEFAULT_C9_RESULTS = ROUND_DIR / "c9_self_contained_kimi_ttt_results.json"
WINDOWS = h6_late.WINDOWS

D_H_DEFAULT = 3
GAMMA_MIN = 0.78
GAMMA_MAX = 0.96
BETA_OBS_DEFAULT = 0.65
LAM_PERS_DEFAULT = 0.50
LAM_H_STATE_RIDGE = 0.05
LAM_H_DRV_RIDGE = 1.0

LAM_SH_GRID = (0.05, 0.25, 1.0, 5.0, 25.0)
ZETA_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)

LAMBDA_FORGET_TTT = 0.92
DELTA_MAX_TTT = 0.08
GAMMA_ROLL_TTT = 0.90
TAU_GATE_CYCLES = 1.5
ETA_TTT_GRID = (0.0, 0.02, 0.05, 0.10, 0.20)
KAPPA_PRIOR_GRID = (0.0, 0.25, 1.0, 4.0)

ARM_ORDER = (
    "C9_Arm1_3D_Frozen",
    "C9_Arm2_SelfZ_Frozen",
    "C9_Arm3_3D_KimiTTT",
    "C9_Arm4_SelfZ_KimiTTT",
)


# --------------------------------------------------------------------------------------
# 1. Causal Slow-Fast Layer & Spectral-Band Linear Operators
# --------------------------------------------------------------------------------------
def extract_causal_slow_fast_perp(
    y: np.ndarray,
    chart: h6_core.b1_core.PCAChart,
    fit_frame_slice: slice,
    cycle_frames: int,
) -> dict[str, Any]:
    """Apply causal Huber slow-fast decomposition uniformly to PCA 3D state x and orthogonal complement y_perp."""
    x = chart.transform(y)
    huber_x = h6_c5.compute_causal_huber_decomposition(x, fit_frame_slice, cycle_frames)
    y_perp = h6_slow.compute_orthogonal_complement(y, chart)
    huber_perp = h6_c5.compute_causal_huber_decomposition(y_perp, fit_frame_slice, cycle_frames)
    return {
        "x": x,
        "s": huber_x["s"],
        "o": huber_x["o"],
        "huber_x": huber_x,
        "y_perp": y_perp,
        "u_perp": huber_perp["s"],
        "o_perp": huber_perp["o"],
        "huber_perp": huber_perp,
    }


def clip_spectral_norm(mat: np.ndarray, max_norm: float) -> np.ndarray:
    """Clip singular values of mat cleanly at max_norm while preserving singular subspaces."""
    arr = np.asarray(mat, dtype=np.float64)
    u_m, s_m, vt_m = np.linalg.svd(arr, full_matrices=False)
    if s_m.size == 0 or float(s_m[0]) <= float(max_norm):
        return arr.copy()
    s_clipped = np.minimum(s_m, float(max_norm))
    return (u_m * s_clipped[None, :]) @ vt_m


def project_to_spectral_band(
    A_raw: np.ndarray,
    *,
    gamma_min: float = GAMMA_MIN,
    gamma_max: float = GAMMA_MAX,
) -> np.ndarray:
    """Project A_raw onto matrices whose singular values strictly lie in [gamma_min, gamma_max]."""
    arr = np.asarray(A_raw, dtype=np.float64)
    u_m, s_m, vt_m = np.linalg.svd(arr, full_matrices=True)
    gamma = np.clip(s_m, float(gamma_min), float(gamma_max))
    return (u_m * gamma[None, :]) @ vt_m


def _stabilize_companion_b_hh(A_hh: np.ndarray, B_hh: np.ndarray, max_rho: float) -> np.ndarray:
    """Scale difference term B_hh only if companion matrix spectral radius exceeds max_rho (< 1)."""
    d_h = int(A_hh.shape[0])
    b_curr = B_hh.copy()
    for _ in range(16):
        F_h = np.block(
            [
                [A_hh + b_curr, -b_curr],
                [np.eye(d_h, dtype=np.float64), np.zeros((d_h, d_h), dtype=np.float64)],
            ]
        )
        rho = float(np.max(np.abs(np.linalg.eigvals(F_h))))
        if rho <= float(max_rho):
            return b_curr
        b_curr *= 0.75
    return np.zeros_like(B_hh)


# --------------------------------------------------------------------------------------
# 2. Dynamically Self-Contained Hidden State z_t = [s_t, h_t]
# --------------------------------------------------------------------------------------
def assimilate_causal_h_state(
    *,
    h_obs: np.ndarray,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    op_h: Mapping[str, Any],
    first_frame: float,
    half_period: float,
    beta_obs: float = BETA_OBS_DEFAULT,
) -> np.ndarray:
    """Strictly causal observer recursion h_t = (1 - beta) * h_hat_{t|t-H} + beta * h_obs_t for t >= 2H."""
    T, d_h = h_obs.shape
    H = h6_core.H
    A_hh = op_h["A_hh"]
    B_hh = op_h["B_hh"]
    A_hs = op_h["A_hs"]
    B_hs = op_h["B_hs"]
    G_h = op_h["G_h"]
    b_h = op_h["b_h"]

    h_filt = np.empty_like(h_obs, dtype=np.float64)
    init_stop = min(2 * H, T)
    h_filt[:init_stop] = h_obs[:init_stop]
    if T <= 2 * H:
        return h_filt

    # Precompute strictly past exogenous+s drive terms for frame indices tmh = t - H in [H, T - H)
    tmh = np.arange(H, T - H, dtype=np.int64)
    drv_tmh = h6_core.b1_pipeline.driver_features(u_nom, tmh, H, first_frame, half_period)
    s_drive = (
        s_arr[tmh] @ A_hs.T
        + (s_arr[tmh] - s_arr[tmh - H]) @ B_hs.T
        + drv_tmh @ G_h.T
        + b_h[None, :]
    )

    one_m_b = 1.0 - float(beta_obs)
    b_o = float(beta_obs)
    A_T = A_hh.T.copy()
    B_T = B_hh.T.copy()
    for t in range(2 * H, T):
        h_prev = h_filt[t - H]
        dh_prev = h_prev - h_filt[t - 2 * H]
        h_hat = h_prev @ A_T + dh_prev @ B_T + s_drive[t - 2 * H]
        h_filt[t] = one_m_b * h_hat + b_o * h_obs[t]
    return h_filt


def fit_self_contained_z_operator(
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
    gamma_min: float = GAMMA_MIN,
    gamma_max: float = GAMMA_MAX,
    beta_obs: float = BETA_OBS_DEFAULT,
    lam_pers: float = LAM_PERS_DEFAULT,
    lam_sh_grid: Sequence[float] = LAM_SH_GRID,
) -> dict[str, Any]:
    """Fit orthonormal self-contained encoder E, spectral-band h transition, and ridge couplings C_sh strictly on fit."""
    H = h6_core.H
    fit_frame_slice = slice(int(edges[0]), int(edges[int(fit_cycles[1])]))
    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(
        edges, fit_cycles, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin,
    )
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(
        edges, fit_cycles, future_offset=2 * H, min_origin=min_origin,
    )

    scaler_u = h6_core.b1_core.WeightedScaler.fit(u_perp[orig_fit6], w_norm6, "variance")
    u_std = scaler_u.transform(u_perp)

    # Step 2a: Joint predictive cross-covariance + multi-step temporal persistence within orthogonal complement
    pred_s18 = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_hub, state_all=s_arr, u_nom=u_nom, origins=orig_fit6,
        first_frame=first_frame, half_period=half_period, steps=6, eval_dim=3,
    )
    tgt_s18 = np.concatenate([s_arr[orig_fit6 + (j + 1) * H] for j in range(6)], axis=1)
    R_s = tgt_s18 - pred_s18

    U_0 = u_std[orig_fit6]
    U_0_c = U_0 - (w_norm6 @ U_0)[None, :]
    R_s_c = R_s - (w_norm6 @ R_s)[None, :]
    C_ur = U_0_c.T @ (w_norm6[:, None] * R_s_c)
    M_pred = C_ur @ C_ur.T
    M_pred /= max(float(np.trace(M_pred)), 1e-12)

    C = int(u_perp.shape[1])
    M_persist = np.zeros((C, C), dtype=np.float64)
    for k in range(1, 7):
        nu_k = 0.85 ** (k - 1)
        U_k = u_std[orig_fit6 + k * H]
        U_k_c = U_k - (w_norm6 @ U_k)[None, :]
        C_uk = U_0_c.T @ (w_norm6[:, None] * U_k_c)
        M_persist += nu_k * (C_uk @ C_uk.T)
    M_persist /= max(float(np.trace(M_persist)), 1e-12)

    M_comb = (1.0 - float(lam_pers)) * M_pred + float(lam_pers) * M_persist
    V3 = np.asarray(chart.components, dtype=np.float64)
    P_perp = np.eye(C, dtype=np.float64) - V3 @ V3.T
    evals_p, evecs_p = np.linalg.eigh(0.5 * (P_perp + P_perp.T))
    Q_perp = evecs_p[:, np.argsort(evals_p, kind="stable")[3:]]  # (C, C - 3), orthonormal in null(V3^T)

    M_sub = Q_perp.T @ M_comb @ Q_perp
    M_sub = 0.5 * (M_sub + M_sub.T)
    sub_vals, sub_vecs = np.linalg.eigh(M_sub)
    order = np.argsort(-sub_vals, kind="stable")[: int(d_h)]
    E = h6_slow._pivot_sign(Q_perp @ sub_vecs[:, order])
    explained_comb_frac = float(np.sum(np.maximum(sub_vals[order], 0.0)) / max(float(np.sum(np.maximum(sub_vals, 0.0))), 1e-12))

    raw_h = u_std @ E
    h_obs_all, h_mean, h_sd = h6_slow._standardize_by_fit_slice(raw_h, fit_frame_slice)

    # Step 2b: Spectral-band dissipative-orthogonal transition on h_t
    drv_fit1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, H, first_frame, half_period)
    h_cur = h_obs_all[orig_fit1]
    dh_cur = h_obs_all[orig_fit1] - h_obs_all[orig_fit1 - H]
    s_cur = s_arr[orig_fit1]
    ds_cur = s_arr[orig_fit1] - s_arr[orig_fit1 - H]
    feat_h = np.column_stack((h_cur, dh_cur, s_cur, ds_cur, drv_fit1))
    # w_norm1 sums to 1.0, so state covariance diagonal is O(1); apply light state ridge and moderate collinear-driver ridge.
    d_state_in = 2 * int(d_h) + 6
    d_feat = int(feat_h.shape[1])
    w_mean_x = w_norm1 @ feat_h
    w_mean_y = w_norm1 @ h_obs_all[orig_fit1 + H]
    xc = feat_h - w_mean_x[None, :]
    yc = h_obs_all[orig_fit1 + H] - w_mean_y[None, :]
    pen_diag = np.concatenate((
        np.full(d_state_in, LAM_H_STATE_RIDGE, dtype=np.float64),
        np.full(d_feat - d_state_in, LAM_H_DRV_RIDGE, dtype=np.float64),
    ))
    gram_h = xc.T @ (w_norm1[:, None] * xc) + np.diag(pen_diag)
    lower_h = np.linalg.cholesky(0.5 * (gram_h + gram_h.T))
    W_h = h6_core.b1_core._chol_solve(lower_h, xc.T @ (w_norm1[:, None] * yc))
    b_h = w_mean_y - w_mean_x @ W_h

    W_T = W_h.T
    A_hh_raw = W_T[:, :d_h]
    B_hh_raw = W_T[:, d_h : 2 * d_h]
    A_hs_raw = W_T[:, 2 * d_h : 2 * d_h + 3]
    B_hs_raw = W_T[:, 2 * d_h + 3 : 2 * d_h + 6]
    G_h = W_T[:, 2 * d_h + 6 :]

    A_hh = project_to_spectral_band(A_hh_raw, gamma_min=gamma_min, gamma_max=gamma_max)
    B_hh = clip_spectral_norm(B_hh_raw, 0.10)
    B_hh = _stabilize_companion_b_hh(A_hh, B_hh, max_rho=min(float(gamma_max) + 0.015, 0.975))
    A_hs = clip_spectral_norm(A_hs_raw, 0.25)
    B_hs = clip_spectral_norm(B_hs_raw, 0.10)

    op_h = {
        "d_h": int(d_h),
        "gamma_min": float(gamma_min),
        "gamma_max": float(gamma_max),
        "beta_obs": float(beta_obs),
        "E": E,
        "scaler_u_mean": scaler_u.mean,
        "scaler_u_scale": scaler_u.scale,
        "h_mean": h_mean,
        "h_sd": h_sd,
        "A_hh_raw": A_hh_raw,
        "B_hh_raw": B_hh_raw,
        "A_hh": A_hh,
        "B_hh": B_hh,
        "A_hs": A_hs,
        "B_hs": B_hs,
        "G_h": G_h,
        "b_h": b_h,
        "explained_comb_frac": explained_comb_frac,
        "sv_A_hh_raw": np.linalg.svd(A_hh_raw, compute_uv=False),
        "sv_A_hh": np.linalg.svd(A_hh, compute_uv=False),
    }

    # Step 2c: Causal observer assimilation + 1-step coupled readout C_sh_s and C_sh_x
    h_filt_all = assimilate_causal_h_state(
        h_obs=h_obs_all, s_arr=s_arr, u_nom=u_nom, op_h=op_h,
        first_frame=first_frame, half_period=half_period, beta_obs=beta_obs,
    )
    mu_s_1_fit = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_hub, state_all=s_arr, u_nom=u_nom, origins=orig_fit1,
        first_frame=first_frame, half_period=half_period, steps=1, eval_dim=3,
    )
    res_s_1 = s_arr[orig_fit1 + H] - mu_s_1_fit

    mu_x_1_fit = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_raw, state_all=x_arr, u_nom=u_nom, origins=orig_fit1,
        first_frame=first_frame, half_period=half_period, steps=1, eval_dim=3,
    )
    res_x_1 = x_arr[orig_fit1 + H] - mu_x_1_fit

    h_feat_fit = np.column_stack((h_filt_all[orig_fit1], h_filt_all[orig_fit1] - h_filt_all[orig_fit1 - H]))
    c_sh_by_lam: dict[float, dict[str, np.ndarray]] = {}
    for lam_sh in lam_sh_grid:
        W_sh_s, _ = h6_c4.fit_weighted_ridge(h_feat_fit, res_s_1, w_norm1, float(lam_sh), intercept=False)
        W_sh_x, _ = h6_c4.fit_weighted_ridge(h_feat_fit, res_x_1, w_norm1, float(lam_sh), intercept=False)
        c_sh_by_lam[float(lam_sh)] = {
            "C_sh_s": W_sh_s.T.copy(),  # (3, 2 * d_h)
            "C_sh_x": W_sh_x.T.copy(),  # (3, 2 * d_h)
        }

    return {
        "op_h": op_h,
        "h_obs_all": h_obs_all,
        "h_filt_all": h_filt_all,
        "c_sh_by_lam": c_sh_by_lam,
    }


# --------------------------------------------------------------------------------------
# 3. Closed-Loop Macro Rollout (Pretrained / Self-Z / Frozen Fast Weights W_u)
# --------------------------------------------------------------------------------------
def rollout_coupled_macro_ode(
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
    W_arr: np.ndarray | None = None,
    gamma_roll: float = GAMMA_ROLL_TTT,
    use_h_in_phi: bool = False,
    origin_chunk_size: int = 256,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Unified vectorized chunked deterministic macro rollout matching C8 ODE arithmetic identically when uncoupled."""
    H = h6_core.H
    n_orig = int(origins.size)
    if np.ndim(alpha_blend) == 0:
        alpha_vec = np.full(n_orig, float(alpha_blend), dtype=np.float64)
    else:
        alpha_vec = np.asarray(alpha_blend, dtype=np.float64)

    drv_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, origins + j * H, H, first_frame, half_period) for j in range(steps)],
        axis=0,
    )

    has_h = op_h is not None and h_filt_all is not None
    d_h = int(op_h["d_h"]) if has_h else 0
    has_coup = has_h and C_sh_s is not None and C_sh_x is not None and abs(float(zeta)) > 0.0
    has_ttt = W_arr is not None

    pred_raw = np.empty((n_orig, steps * 3), dtype=np.float64)
    pred_s_hub = np.empty((n_orig, steps * 3), dtype=np.float64)
    h_traj_out = np.empty((n_orig, steps, d_h), dtype=np.float64) if has_h else None

    if has_h:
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

            if has_h:
                h_cur = torch.as_tensor(h_filt_all[orig_c], dtype=dtype)
                h_prv = torch.as_tensor(h_filt_all[orig_c - H], dtype=dtype)
                h_c = torch.empty((bsz, steps, d_h), dtype=dtype)
            if has_ttt:
                t_W = torch.as_tensor(W_arr[start:end], dtype=dtype)

            r_c = torch.empty((bsz, steps, 3), dtype=dtype)
            s_c = torch.empty((bsz, steps, 3), dtype=dtype)
            ones_c = torch.ones((bsz, 1), dtype=dtype)

            for step_j in range(steps):
                drv_j = torch.as_tensor(drv_steps[step_j, start:end], dtype=dtype)
                ctrl_r = torch.cat((x_prv, drv_j), dim=-1)
                ctrl_s = torch.cat((s_prv, drv_j), dim=-1)

                x_nxt = x_cur + sde_raw.contract.dt * sde_raw.drift_fn(x_cur, ctrl_r)
                s_nxt = s_cur + sde_hub.contract.dt * sde_hub.drift_fn(s_cur, ctrl_s)

                if has_h:
                    dh = h_cur - h_prv
                    h_feat = torch.cat((h_cur, dh), dim=-1)
                    if has_coup:
                        x_nxt = x_nxt + z_f * (h_feat @ t_Csh_x.T)
                        s_nxt = s_nxt + z_f * (h_feat @ t_Csh_s.T)
                    h_nxt = (
                        h_cur @ t_A_hh.T
                        + dh @ t_B_hh.T
                        + s_cur @ t_A_hs.T
                        + (s_cur - s_prv) @ t_B_hs.T
                        + drv_j @ t_G_h.T
                        + t_b_h
                    )

                if has_ttt:
                    ds = s_cur - s_prv
                    if use_h_in_phi and has_h:
                        phi = torch.cat((ones_c, s_cur, ds, h_cur), dim=-1)
                    else:
                        phi = torch.cat((ones_c, s_cur, ds), dim=-1)
                    k_norm = phi / (torch.linalg.norm(phi, dim=-1, keepdim=True) + 1e-6)
                    delta_ttt = torch.bmm(t_W, k_norm.unsqueeze(-1)).squeeze(-1)
                    s_nxt = s_nxt + (float(gamma_roll) ** step_j) * delta_ttt

                x_prv, x_cur = x_cur, x_nxt
                s_prv, s_cur = s_cur, s_nxt
                r_c[:, step_j, :] = x_cur
                s_c[:, step_j, :] = s_cur
                if has_h:
                    h_prv, h_cur = h_cur, h_nxt
                    h_c[:, step_j, :] = h_cur

            pred_raw[start:end] = r_c.reshape(bsz, steps * 3).cpu().numpy().astype(np.float64)
            pred_s_hub[start:end] = s_c.reshape(bsz, steps * 3).cpu().numpy().astype(np.float64)
            if has_h and h_traj_out is not None:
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


# --------------------------------------------------------------------------------------
# 4. Causal Kimi-Delta Test-Time Training (Fast Weights W_u + Online Gate alpha_u)
# --------------------------------------------------------------------------------------
def _precompute_phi_and_pretrained_res(
    *,
    sde_hub: h6_c4.ControlledSDE,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    first_frame: float,
    half_period: float,
    c_clip: np.ndarray,
    op_h: Mapping[str, Any] | None = None,
    h_filt_all: np.ndarray | None = None,
    C_sh_s: np.ndarray | None = None,
    zeta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute key matrix k_all[t] (t in [H, T-H)) and clipped residual r_obs[tau] at target frame tau = t+H."""
    H = h6_core.H
    T = s_arr.shape[0]
    tmh = np.arange(H, T - H, dtype=np.int64)  # transition origin t_prev = tau - H, tau = tmh + H in [2H, T)
    mu1 = h6_c8.rollout_deterministic_macro_ode(
        sde=sde_hub, state_all=s_arr, u_nom=u_nom, origins=tmh,
        first_frame=first_frame, half_period=half_period, steps=1, eval_dim=3,
    )
    if op_h is not None and h_filt_all is not None and C_sh_s is not None and abs(float(zeta)) > 0.0:
        h_feat = np.column_stack((h_filt_all[tmh], h_filt_all[tmh] - h_filt_all[tmh - H]))
        mu1 = mu1 + float(zeta) * (h_feat @ C_sh_s.T)

    s_tgt = s_arr[tmh + H]
    r_seq = np.clip(s_tgt - mu1, -c_clip[None, :], c_clip[None, :])

    ones = np.ones((tmh.size, 1), dtype=np.float64)
    s_cur = s_arr[tmh]
    ds_cur = s_cur - s_arr[tmh - H]
    if op_h is not None and h_filt_all is not None:
        phi = np.column_stack((ones, s_cur, ds_cur, h_filt_all[tmh]))
    else:
        phi = np.column_stack((ones, s_cur, ds_cur))
    norms = np.linalg.norm(phi, axis=1, keepdims=True) + 1e-6
    k_seq = phi / norms
    return k_seq, r_seq


def compute_kimi_delta_fast_weights(
    *,
    k_seq: np.ndarray,
    r_seq: np.ndarray,
    eval_origins: np.ndarray,
    adapt_start_frame: int,
    eta_ttt: float,
    lambda_forget: float = LAMBDA_FORGET_TTT,
    delta_max: float = DELTA_MAX_TTT,
) -> np.ndarray:
    """Propagate strictly causal Kimi-Delta erase-and-write matrix W_u for u in eval_origins.

    At frame tau >= max(adapt_start_frame, 2H), transition (tau - H -> tau) uses k_seq[tau - 2H] and r_seq[tau - 2H].
    W_tau depends ONLY on frames <= tau, guaranteeing zero future leakage for predictions launched at u = tau.
    """
    H = h6_core.H
    d_phi = int(k_seq.shape[1])
    n_eval = int(eval_origins.size)
    W_eval = np.zeros((n_eval, 3, d_phi), dtype=np.float64)
    if float(eta_ttt) <= 0.0 or n_eval == 0:
        return W_eval

    t_start = max(int(adapt_start_frame), 2 * H)
    t_max = int(np.max(eval_origins))
    if t_max < t_start:
        return W_eval

    forget_step = float(lambda_forget) ** (1.0 / float(H))
    lr_step = float(eta_ttt) / float(H)
    dmax_sq = float(delta_max) ** 2

    # Map eval_origins to lookup position (eval_origins can be contiguous or arbitrary sorted indices)
    origin_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_origins):
        origin_lookup.setdefault(int(u_val), []).append(pos)

    W = np.zeros((3, d_phi), dtype=np.float64)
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


def compute_causal_online_gate(
    *,
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    err_raw_sq: np.ndarray,
    err_hub_sq: np.ndarray,
    err_cross: np.ndarray,
    d_scale: float,
    alpha_pre: float,
    cycle_frames: int,
    kappa_prior: float,
    tau_gate_cycles: float = TAU_GATE_CYCLES,
) -> np.ndarray:
    """Update optimal blend gate alpha_u causally using only completed 6-step W_{4:6} errors with v + 6H <= u."""
    H = h6_core.H
    n_eval = int(eval_origins.size)
    alpha_out = np.full(n_eval, float(alpha_pre), dtype=np.float64)
    if stream_origins.size == 0 or n_eval == 0:
        return alpha_out

    rho_gate = 0.5 ** (1.0 / (float(tau_gate_cycles) * float(cycle_frames)))
    completion_frames = stream_origins + 6 * H  # frame when W_{4:6} (steps 4,5,6) has completely arrived
    c_min = int(completion_frames[0])
    c_max = int(completion_frames[-1])
    comp_map = {int(completion_frames[i]): i for i in range(stream_origins.size)}

    u_max = int(np.max(eval_origins))
    eval_lookup: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_origins):
        u_int = int(u_val)
        if u_int < c_min:
            alpha_out[pos] = float(alpha_pre)
        else:
            eval_lookup.setdefault(u_int, []).append(pos)

    m_acc = 0.0
    s_raw = 0.0
    s_hub = 0.0
    s_cross = 0.0
    prior_term = float(kappa_prior) * max(float(d_scale), 1e-4)

    for tau in range(c_min, u_max + 1):
        if tau <= c_max and tau in comp_map:
            idx = comp_map[tau]
            m_acc = rho_gate * m_acc + 1.0
            s_raw = rho_gate * s_raw + float(err_raw_sq[idx])
            s_hub = rho_gate * s_hub + float(err_hub_sq[idx])
            s_cross = rho_gate * s_cross + float(err_cross[idx])
        if tau in eval_lookup:
            if m_acc <= 0.0:
                al_val = float(alpha_pre)
            else:
                n_cyc = m_acc / float(cycle_frames)
                L_r = s_raw / m_acc
                L_h = s_hub / m_acc
                C_rh = s_cross / m_acc
                delta_u = max(L_r + L_h - 2.0 * C_rh, 0.0)
                num = n_cyc * (L_r - C_rh) + prior_term * float(alpha_pre)
                den = n_cyc * delta_u + prior_term + 1e-8
                al_val = float(np.clip(num / den, 0.0, 1.0))
            for pos in eval_lookup[tau]:
                alpha_out[pos] = al_val
    return alpha_out


def run_kimi_delta_ttt_rollout(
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
    eta_ttt: float,
    kappa_prior: float,
    d_scale: float,
    op_h: Mapping[str, Any] | None = None,
    h_filt_all: np.ndarray | None = None,
    C_sh_s: np.ndarray | None = None,
    C_sh_x: np.ndarray | None = None,
    zeta: float = 0.0,
) -> dict[str, Any]:
    """Run strictly causal Kimi-Delta online TTT (W_u + online alpha_u) ending in frozen-W_u rollout on eval_origins."""
    H = h6_core.H
    fit_end = int(fit_cycles[1])
    adapt_start_frame = max(int(edges[fit_end]), 2 * H)
    use_h = op_h is not None and h_filt_all is not None

    # 1) Precompute causal keys and pretrained 1-step residuals for W_u updates
    k_seq, r_seq = _precompute_phi_and_pretrained_res(
        sde_hub=sde_hub, s_arr=s_all, u_nom=u_nom, first_frame=first_frame, half_period=half_period,
        c_clip=c_clip_s, op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
        C_sh_s=C_sh_s if use_h else None, zeta=zeta if use_h else 0.0,
    )

    # 2) Post-fit completed 6-step forecast stream v -> v + 6H <= max(eval_origins) for causal online gate alpha_u
    u_max = int(np.max(eval_origins))
    v_stop = min(u_max - 6 * H + 1, x_all.shape[0] - 6 * H)
    if v_stop > adapt_start_frame:
        stream_origins = np.arange(adapt_start_frame, v_stop, dtype=np.int64)
        W_stream = compute_kimi_delta_fast_weights(
            k_seq=k_seq, r_seq=r_seq, eval_origins=stream_origins,
            adapt_start_frame=adapt_start_frame, eta_ttt=eta_ttt,
        )
        roll_stream = rollout_coupled_macro_ode(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=stream_origins,
            first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_pre,
            op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
            C_sh_s=C_sh_s if use_h else None, C_sh_x=C_sh_x if use_h else None, zeta=zeta if use_h else 0.0,
            W_arr=W_stream if float(eta_ttt) > 0.0 else None, use_h_in_phi=use_h,
        )
        tgt_stream_w46 = np.concatenate([x_all[stream_origins + j * H] for j in (4, 5, 6)], axis=1)
        s0, s1 = WINDOWS["W_46"]
        e_raw = tgt_stream_w46 - roll_stream["pred_raw"][:, s0:s1]
        e_hub = tgt_stream_w46 - roll_stream["pred_hub"][:, s0:s1]
        err_raw_sq = np.sum(e_raw * e_raw, axis=1)
        err_hub_sq = np.sum(e_hub * e_hub, axis=1)
        err_cross = np.sum(e_raw * e_hub, axis=1)
    else:
        stream_origins = np.empty(0, dtype=np.int64)
        err_raw_sq = np.empty(0, dtype=np.float64)
        err_hub_sq = np.empty(0, dtype=np.float64)
        err_cross = np.empty(0, dtype=np.float64)

    alpha_u = compute_causal_online_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_raw_sq=err_raw_sq, err_hub_sq=err_hub_sq, err_cross=err_cross,
        d_scale=d_scale, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
    )

    # 3) Final frozen-W_u multi-step rollout on eval_origins
    W_eval = compute_kimi_delta_fast_weights(
        k_seq=k_seq, r_seq=r_seq, eval_origins=eval_origins,
        adapt_start_frame=adapt_start_frame, eta_ttt=eta_ttt,
    )
    roll_eval = rollout_coupled_macro_ode(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=eval_origins,
        first_frame=first_frame, half_period=half_period, steps=steps, alpha_blend=alpha_u,
        op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
        C_sh_s=C_sh_s if use_h else None, C_sh_x=C_sh_x if use_h else None, zeta=zeta if use_h else 0.0,
        W_arr=W_eval if float(eta_ttt) > 0.0 else None, use_h_in_phi=use_h,
    )
    return {
        **roll_eval,
        "alpha_u": alpha_u,
        "W_eval": W_eval,
        "stream_context": {
            "stream_origins": stream_origins,
            "err_raw_sq": err_raw_sq,
            "err_hub_sq": err_hub_sq,
            "err_cross": err_cross,
        },
    }


def _recompute_online_gate_sweep(
    *,
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    err_raw_sq: np.ndarray,
    err_hub_sq: np.ndarray,
    err_cross: np.ndarray,
    pred_raw_eval: np.ndarray,
    pred_hub_eval: np.ndarray,
    d_scale: float,
    alpha_pre: float,
    cycle_frames: int,
    kappa_prior: float,
) -> tuple[np.ndarray, np.ndarray]:
    alpha_u = compute_causal_online_gate(
        eval_origins=eval_origins, stream_origins=stream_origins,
        err_raw_sq=err_raw_sq, err_hub_sq=err_hub_sq, err_cross=err_cross,
        d_scale=d_scale, alpha_pre=alpha_pre, cycle_frames=cycle_frames, kappa_prior=kappa_prior,
    )
    return (1.0 - alpha_u[:, None]) * pred_raw_eval + alpha_u[:, None] * pred_hub_eval, alpha_u


# --------------------------------------------------------------------------------------
# 5. Inner Selection (Strict inner.fit -> inner.val, Zero Outer Test Exposure)
# --------------------------------------------------------------------------------------
def _fit_inner_3d_backbones(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    min_origin: int,
    eta_arm1: float,
    lam_nl_raw: float,
    lam_nl_hub: float,
) -> dict[str, Any]:
    H = h6_core.H
    in_sl = slice(int(edges[0]), int(edges[int(in_fit_rng[1])]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_sl])
    csf_in = extract_causal_slow_fast_perp(y, chart_in, in_sl, cycle_frames)
    x_in, s_in = csf_in["x"], csf_in["s"]

    io1, _, iw1 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=2 * H, min_origin=min_origin)
    drv_i1 = h6_core.b1_pipeline.driver_features(u_nom, io1, H, first_frame, half_period)

    # Raw 3D ControlledSDE
    a1_in = h6_c4._fit_inner_arm1_backbone(
        x_in=x_in, u_nom=u_nom, edges=edges, in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng,
        first_frame=first_frame, half_period=half_period, eta_sel=eta_arm1, min_origin=min_origin,
    )
    inp_raw = np.column_stack((x_in[io1], x_in[io1 - H], drv_i1))
    mu_raw_f = a1_in["b"][None, :] + x_in[io1] @ a1_in["A"].T + x_in[io1 - H] @ a1_in["B"].T + drv_i1 @ a1_in["G"].T
    rbf_raw = h6_c4.fit_zero_mean_bounded_rbf(inp_raw, iw1, x_in[io1 + H] - mu_raw_f, float(lam_nl_raw))
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0, "state_dim": 3,
    }
    sde_raw_in, _ = h6_c4.build_macro_controlled_sde(
        A_lin=a1_in["A"], B_lin=a1_in["B"], G_lin=a1_in["G"], b_lin=a1_in["b"],
        rbf_model=rbf_raw, diff_model=diff_none, Q_1step=np.eye(3) * 0.05, dt=1.0, kappa=1.0,
    )

    # Huber 3D ControlledSDE
    m_si = h6_core.b1_core.fit_conditional_gmm(
        np.column_stack((s_in[io1], s_in[io1 - H], drv_i1)), s_in[io1 + H], iw1, components=1, eta=eta_arm1,
    )
    As_i, Bs_i, Gs_i, bs_i, Qs_i, _ = h6_slow.extract_k1_generic_affine(m_si, 3, 1.0)
    inp_hub = np.column_stack((s_in[io1], s_in[io1 - H], drv_i1))
    mu_hub_f = bs_i[None, :] + s_in[io1] @ As_i.T + s_in[io1 - H] @ Bs_i.T + drv_i1 @ Gs_i.T
    rbf_hub = h6_c4.fit_zero_mean_bounded_rbf(inp_hub, iw1, s_in[io1 + H] - mu_hub_f, float(lam_nl_hub))
    sde_hub_in, _ = h6_c4.build_macro_controlled_sde(
        A_lin=As_i, B_lin=Bs_i, G_lin=Gs_i, b_lin=bs_i,
        rbf_model=rbf_hub, diff_model=diff_none, Q_1step=Qs_i, dt=1.0, kappa=1.0,
    )
    return {
        "chart_in": chart_in,
        "csf_in": csf_in,
        "sde_raw_in": sde_raw_in,
        "sde_hub_in": sde_hub_in,
        "raw_AB": (a1_in["A"], a1_in["B"]),
        "hub_AB": (As_i, Bs_i),
    }


def select_c9_inner_hyperparams(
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
    """Select (lam_sh, zeta) for SelfZ and (eta_ttt, kappa_prior) for KimiTTT strictly on inner validation."""
    H = h6_core.H
    in_b = _fit_inner_3d_backbones(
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

    # Reference d_scale computed strictly on inner.fit for scale-invariant Bayesian prior in alpha_u
    fit_ref = rollout_coupled_macro_ode(
        sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
        thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
        origins=io6, first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_pre,
    )
    d_scale_in = float(np.mean(np.sum((fit_ref["pred_raw"][:, s0:s1] - fit_ref["pred_hub"][:, s0:s1]) ** 2, axis=1)))

    # 1) Select (lam_sh, zeta) for Self-Contained z_t on inner.val W_46 MSE
    z_fit_in = fit_self_contained_z_operator(
        y=y, u_nom=u_nom, chart=in_b["chart_in"], s_arr=s_in, x_arr=x_in, u_perp=csf_in["u_perp"],
        sde_hub=sde_hub_in, sde_raw=sde_raw_in, edges=edges, fit_cycles=in_fit_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    op_h_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_filt_all"]
    c_sh_map = z_fit_in["c_sh_by_lam"]

    best_selfz: tuple[tuple[float, float, float], dict[str, Any]] | None = None
    for lam_sh in LAM_SH_GRID:
        C_s = c_sh_map[float(lam_sh)]["C_sh_s"]
        C_x = c_sh_map[float(lam_sh)]["C_sh_x"]
        for zeta in ZETA_GRID:
            if float(zeta) == 0.0 and lam_sh != LAM_SH_GRID[-1]:
                continue
            roll_v = rollout_coupled_macro_ode(
                sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                thr_x=huber_x_in["thr"], alpha_hub_scalar=huber_x_in["alpha"], u_nom=u_nom,
                origins=iv6, first_frame=first_frame, half_period=half_period, steps=6,
                alpha_blend=alpha_pre, op_h=op_h_in, h_filt_all=h_filt_in, C_sh_s=C_s, C_sh_x=C_x, zeta=float(zeta),
            )
            mse_v = h6_c4._cycle_equal_mse(tgt_x_val, roll_v["pred_blend"][:, s0:s1], ivc6, in_val_rng)
            key = (mse_v, float(zeta), -float(lam_sh))
            if best_selfz is None or key < (best_selfz[0][0] - 1e-12, best_selfz[0][1], best_selfz[0][2]):
                best_selfz = (key, {"lam_sh": float(lam_sh), "zeta": float(zeta), "val_mse": float(mse_v)})
    assert best_selfz is not None
    sel_selfz = best_selfz[1]

    # 2) Select (eta_ttt, kappa_prior) independently for Arm3_3D_KimiTTT and Arm4_SelfZ_KimiTTT on inner.val
    c_clip_s = 3.0 * huber_x_in["sig_fit"]

    def _select_ttt_for_mode(use_selfz: bool) -> dict[str, Any]:
        lam_s = sel_selfz["lam_sh"]
        C_s_use = c_sh_map[lam_s]["C_sh_s"] if use_selfz else None
        C_x_use = c_sh_map[lam_s]["C_sh_x"] if use_selfz else None
        z_use = sel_selfz["zeta"] if use_selfz else 0.0

        best_ttt: tuple[tuple[float, float, float], dict[str, Any]] | None = None
        for eta_t in ETA_TTT_GRID:
            res0 = run_kimi_delta_ttt_rollout(
                sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_pre,
                u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
                first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
                steps=6, eta_ttt=float(eta_t), kappa_prior=KAPPA_PRIOR_GRID[0], d_scale=d_scale_in,
                op_h=op_h_in if use_selfz else None, h_filt_all=h_filt_in if use_selfz else None,
                C_sh_s=C_s_use, C_sh_x=C_x_use, zeta=z_use,
            )
            sc = res0["stream_context"]
            for kap_p in KAPPA_PRIOR_GRID:
                blend_k, _ = _recompute_online_gate_sweep(
                    eval_origins=iv6,
                    stream_origins=sc["stream_origins"],
                    err_raw_sq=sc["err_raw_sq"],
                    err_hub_sq=sc["err_hub_sq"],
                    err_cross=sc["err_cross"],
                    pred_raw_eval=res0["pred_raw"],
                    pred_hub_eval=res0["pred_hub"],
                    d_scale=d_scale_in,
                    alpha_pre=alpha_pre,
                    cycle_frames=cycle_frames,
                    kappa_prior=float(kap_p),
                )
                mse_v = h6_c4._cycle_equal_mse(tgt_x_val, blend_k[:, s0:s1], ivc6, in_val_rng)
                cand_k = (mse_v, -float(kap_p), float(eta_t))
                if best_ttt is None or cand_k < (best_ttt[0][0] - 1e-12, best_ttt[0][1], best_ttt[0][2]):
                    best_ttt = (cand_k, {"eta_ttt": float(eta_t), "kappa_prior": float(kap_p), "val_mse": float(mse_v)})
        assert best_ttt is not None
        return best_ttt[1]

    return {
        "lam_sh": float(sel_selfz["lam_sh"]),
        "zeta": float(sel_selfz["zeta"]),
        "val_mse_selfz": float(sel_selfz["val_mse"]),
        "arm3_3d_ttt": _select_ttt_for_mode(False),
        "arm4_selfz_ttt": _select_ttt_for_mode(True),
        "in_sv_A_hh_raw": [float(v) for v in op_h_in["sv_A_hh_raw"]],
        "in_sv_A_hh": [float(v) for v in op_h_in["sv_A_hh"]],
    }


# --------------------------------------------------------------------------------------
# 6. Hidden-State Self-Containment Diagnostics (No Collapse & No Explosion)
# --------------------------------------------------------------------------------------
def compute_hidden_state_diagnostics(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    chart_fin: h6_core.b1_core.PCAChart,
    s_fin: np.ndarray,
    o_fin: np.ndarray,
    huber_fin: Mapping[str, Any],
    sde_raw_k1: h6_c4.ControlledSDE,
    sde_hub_k1: h6_c4.ControlledSDE,
    z_op_fin: Mapping[str, Any],
    C_sh_s: np.ndarray,
    C_sh_x: np.ndarray,
    zeta: float,
    alpha_3d: float,
    prev_task: Mapping[str, Any],
    test_origins: np.ndarray,
    first_frame: float,
    half_period: float,
    roll_selfz_frozen: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare step-1..8 hidden energy ratios E_k across C9_SelfZ, Arm3_unconstrained_q, and Unbounded_divergent_q."""
    H = h6_core.H
    steps = h6_late.STRESS_STEPS
    op_h = z_op_fin["op_h"]
    h_filt_all = z_op_fin["h_filt_all"]
    h_obs_all = z_op_fin["h_obs_all"]

    def _summarize_latent_traj(q0: np.ndarray, q_pred: np.ndarray, q_tgt_seq: np.ndarray | None) -> dict[str, Any]:
        e0 = max(float(np.mean(np.linalg.norm(q0, axis=1))), 1e-12)
        energy_ratio = []
        cos_sim = []
        r2_vals = []
        for k in range(steps):
            qk = q_pred[:, k, :]
            ek = float(np.mean(np.linalg.norm(qk, axis=1))) / e0
            energy_ratio.append(ek)
            if q_tgt_seq is not None:
                tk = q_tgt_seq[:, k, :]
                dot = np.sum(qk * tk, axis=1)
                denom = np.maximum(np.linalg.norm(qk, axis=1) * np.linalg.norm(tk, axis=1), 1e-12)
                cos_sim.append(float(np.mean(dot / denom)))
                tc = tk - np.mean(tk, axis=0, keepdims=True)
                ss_tot = max(float(np.sum(tc * tc)), 1e-12)
                ss_res = float(np.sum((tk - qk) ** 2))
                r2_vals.append(float(1.0 - ss_res / ss_tot))
        out: dict[str, Any] = {
            "E_steps_1to8": energy_ratio,
            "E_min": float(min(energy_ratio)),
            "E_max": float(max(energy_ratio)),
            "E_step6": float(energy_ratio[5]),
            "E_step8": float(energy_ratio[7]),
        }
        if q_tgt_seq is not None:
            out["cos_sim_steps_1to8"] = cos_sim
            out["r2_steps_1to8"] = r2_vals
        return out

    def _autonomous_energy_ratios(
        q_cur0: np.ndarray,
        q_prv0: np.ndarray,
        A_sub: np.ndarray,
        B_sub: np.ndarray,
        *,
        is_diff_lag: bool,
    ) -> list[float]:
        e0 = max(float(np.mean(np.linalg.norm(q_cur0, axis=1))), 1e-12)
        cur = q_cur0.copy()
        prv = q_prv0.copy()
        ratios = []
        for _ in range(steps):
            lag_term = (cur - prv) if is_diff_lag else prv
            nxt = cur @ A_sub.T + lag_term @ B_sub.T
            ratios.append(float(np.mean(np.linalg.norm(nxt, axis=1))) / e0)
            prv, cur = cur, nxt
        return ratios

    # 1) C9_SelfZ (d_h = 3, spectral-band [gamma_min, gamma_max])
    h_tgt_seq = np.stack([h_obs_all[test_origins + (j + 1) * H] for j in range(steps)], axis=1)
    c9_diag = _summarize_latent_traj(h_filt_all[test_origins], roll_selfz_frozen["h_traj"], h_tgt_seq)
    e_auto_c9 = _autonomous_energy_ratios(
        h_filt_all[test_origins], h_filt_all[test_origins - H], op_h["A_hh"], op_h["B_hh"], is_diff_lag=True,
    )
    c9_diag["E_auto_steps_1to8"] = e_auto_c9
    c9_diag["E_auto_step6"] = float(e_auto_c9[5])
    c9_diag["E_auto_step8"] = float(e_auto_c9[7])
    c9_diag["sv_A_hh_raw"] = [float(v) for v in op_h["sv_A_hh_raw"]]
    c9_diag["sv_A_hh_proj"] = [float(v) for v in op_h["sv_A_hh"]]
    c9_diag["explained_subspace_comb_frac"] = float(op_h["explained_comb_frac"])

    # 2) Arm3_unconstrained_q from saved late_path_models/*.npz
    with np.load(h6_core.ROOT / prev_task["operator_archive"]["path"], allow_pickle=False) as zp:
        z3 = {k: zp[k] for k in zp.files}
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)
    u_arm3 = (y_perp_fin - z3["rrr_scaler_mean"][None, :]) / z3["rrr_scaler_scale"][None, :]
    q_arm3 = ((u_arm3 @ z3["rrr_W_proj"]) - z3["rrr_z_fit_mean"][None, :]) / z3["rrr_z_fit_sd"][None, :]
    state_arm3 = np.column_stack((chart_fin.transform(y), q_arm3))
    A3, B3, G3, b3 = z3["rrr_var2_A"], z3["rrr_var2_B"], z3["rrr_var2_G"], z3["rrr_var2_b"]
    d_h_a3 = int(q_arm3.shape[1])
    A3_qq_sv = [float(v) for v in np.linalg.svd(A3[3:, 3:], compute_uv=False)]

    cur3 = state_arm3[test_origins].copy()
    prv3 = state_arm3[test_origins - H].copy()
    q3_pred = np.empty((test_origins.size, steps, d_h_a3), dtype=np.float64)
    for j in range(steps):
        dj = h6_core.b1_pipeline.driver_features(u_nom, test_origins + j * H, H, first_frame, half_period)
        nxt3 = b3[None, :] + cur3 @ A3.T + prv3 @ B3.T + dj @ G3.T
        q3_pred[:, j, :] = nxt3[:, 3:]
        prv3, cur3 = cur3, nxt3
    q3_tgt = np.stack([q_arm3[test_origins + (j + 1) * H] for j in range(steps)], axis=1)
    arm3_diag = _summarize_latent_traj(q_arm3[test_origins], q3_pred, q3_tgt)
    e_auto_a3 = _autonomous_energy_ratios(
        q_arm3[test_origins], q_arm3[test_origins - H], A3[3:, 3:], B3[3:, 3:], is_diff_lag=False,
    )
    arm3_diag["E_auto_steps_1to8"] = e_auto_a3
    arm3_diag["E_auto_step6"] = float(e_auto_a3[5])
    arm3_diag["E_auto_step8"] = float(e_auto_a3[7])
    arm3_diag["sv_A_qq"] = A3_qq_sv

    # 3) Unbounded_divergent_q (unclipped operator with top singular value scaled to 1.15)
    u_r, s_r, vt_r = np.linalg.svd(op_h["A_hh_raw"], full_matrices=True)
    top_sv = max(float(s_r[0]), 1e-6)
    A_div = op_h["A_hh_raw"] * (1.15 / top_sv)
    op_div = dict(op_h)
    op_div["A_hh"] = A_div
    op_div["B_hh"] = op_h["B_hh_raw"]
    roll_div = rollout_coupled_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=chart_fin.transform(y), s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=steps, alpha_blend=alpha_3d,
        op_h=op_div, h_filt_all=h_filt_all, C_sh_s=C_sh_s, C_sh_x=C_sh_x, zeta=zeta,
    )
    div_diag = _summarize_latent_traj(h_filt_all[test_origins], roll_div["h_traj"], None)
    e_auto_div = _autonomous_energy_ratios(
        h_filt_all[test_origins], h_filt_all[test_origins - H], A_div, op_h["B_hh_raw"], is_diff_lag=True,
    )
    div_diag["E_auto_steps_1to8"] = e_auto_div
    div_diag["E_auto_step6"] = float(e_auto_div[5])
    div_diag["E_auto_step8"] = float(e_auto_div[7])
    div_diag["sv_A_hh_div"] = [float(v) for v in np.linalg.svd(A_div, compute_uv=False)]

    return {
        "C9_SelfZ": c9_diag,
        "Arm3_unconstrained_q": arm3_diag,
        "Unbounded_divergent_q": div_diag,
    }


# --------------------------------------------------------------------------------------
# 7. Task & Cohort Evaluation
# --------------------------------------------------------------------------------------
def evaluate_c9_task(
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
    """Run C9 2x2 factorial evaluation on one (record, fold) task using strictly zero outer test leakage."""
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
    csf_fin = extract_causal_slow_fast_perp(y, chart_fin, fin_fit_slice, cycle_frames)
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
    inner_sel = select_c9_inner_hyperparams(
        y=y, u_nom=u_nom, edges=edges,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
        eta_arm1=arm1_eta, lam_nl_raw=float(c4_op["rbf"]["lam_nl"]), lam_nl_hub=float(c5_op["rbf"]["lam_nl"]),
        alpha_pre=alpha_3d,
    )

    # 2) Fit final self-contained z_t operator strictly on final.fit
    z_op_fin = fit_self_contained_z_operator(
        y=y, u_nom=u_nom, chart=chart_fin, s_arr=s_fin, x_arr=x_fin, u_perp=u_perp_fin,
        sde_hub=sde_hub_k1, sde_raw=sde_raw_k1, edges=edges, fit_cycles=fin_fit_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, min_origin=min_origin,
    )
    lam_sh_sel = float(inner_sel["lam_sh"])
    zeta_sel = float(inner_sel["zeta"])
    C_sh_s_sel = z_op_fin["c_sh_by_lam"][lam_sh_sel]["C_sh_s"]
    C_sh_x_sel = z_op_fin["c_sh_by_lam"][lam_sh_sel]["C_sh_x"]

    orig_fin6, _, _ = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    s0, s1 = WINDOWS["W_46"]
    fit_ref_fin = rollout_coupled_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=orig_fin6,
        first_frame=first_frame, half_period=half_period, steps=6, alpha_blend=alpha_3d,
    )
    d_scale_fin = float(np.mean(np.sum((fit_ref_fin["pred_raw"][:, s0:s1] - fit_ref_fin["pred_hub"][:, s0:s1]) ** 2, axis=1)))
    c_clip_s = 3.0 * huber_fin["sig_fit"]

    test_origins = z5["common_test_origins"]
    test_cids = z5["common_test_cycle_ids"]
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * H] for j in range(h6_late.STRESS_STEPS)], axis=1)

    # 3) Evaluate 2x2 factorial arms on common_test_origins
    roll_arm1 = rollout_coupled_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
    )
    roll_arm2 = rollout_coupled_macro_ode(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS, alpha_blend=alpha_3d,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"], C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_sel,
    )
    arm3_cfg = inner_sel["arm3_3d_ttt"]
    roll_arm3 = run_kimi_delta_ttt_rollout(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=h6_late.STRESS_STEPS, eta_ttt=arm3_cfg["eta_ttt"], kappa_prior=arm3_cfg["kappa_prior"],
        d_scale=d_scale_fin,
    )
    arm4_cfg = inner_sel["arm4_selfz_ttt"]
    roll_arm4 = run_kimi_delta_ttt_rollout(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        steps=h6_late.STRESS_STEPS, eta_ttt=arm4_cfg["eta_ttt"], kappa_prior=arm4_cfg["kappa_prior"],
        d_scale=d_scale_fin,
        op_h=z_op_fin["op_h"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_sel,
    )

    arms = {
        "C9_Arm1_3D_Frozen": h6_c8.score_deterministic_windows(
            pred_24=roll_arm1["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C9_Arm2_SelfZ_Frozen": h6_c8.score_deterministic_windows(
            pred_24=roll_arm2["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C9_Arm3_3D_KimiTTT": h6_c8.score_deterministic_windows(
            pred_24=roll_arm3["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
        "C9_Arm4_SelfZ_KimiTTT": h6_c8.score_deterministic_windows(
            pred_24=roll_arm4["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng,
        ),
    }

    # Exact baseline references on identical common_test_origins
    refs = {
        "Arm1_C1": {w: h6_c8._extract_saved_win_det(c1_task["arms_C1"]["Arm1_state_h"]["windows"][w]) for w in ("W_46", "W_68")},
        "Arm3_C1": {w: h6_c8._extract_saved_win_det(c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"][w]) for w in ("W_46", "W_68")},
        "C5_VAR2_h29_orig": {w: h6_c8._extract_saved_win_det(c5_task["part_b_models"]["VAR2_h29"]["reconstructed_original_space"]["windows_c1"][w]) for w in ("W_46", "W_68")},
        "Arm4_fullY_lagXZ_Ridge": {"W_46": h6_c8._extract_saved_win_det(prev_task["arms"]["Arm4_direct_W46"]["Arm4_fullY_lagXZ_Ridge"]["W_46"])},
        "Arm4_fullY_lagY_Ridge": {"W_46": h6_c8._extract_saved_win_det(prev_task["arms"]["Arm4_direct_W46"]["Arm4_fullY_lagY_Ridge"]["W_46"])},
    }

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    contrasts: dict[str, Any] = {"W_46": {}, "W_68": {}}
    for w in ("W_46", "W_68"):
        a1_w = arms["C9_Arm1_3D_Frozen"][w]
        for aname in ("C9_Arm2_SelfZ_Frozen", "C9_Arm3_3D_KimiTTT", "C9_Arm4_SelfZ_KimiTTT"):
            contrasts[w][f"{aname}__minus__C9_Arm1_3D_Frozen"] = h6_c8._paired_det_diff(arms[aname][w], a1_w, cycle_keys)
        for aname in ARM_ORDER:
            for ref_name in ("Arm1_C1", "C5_VAR2_h29_orig"):
                contrasts[w][f"{aname}__minus__{ref_name}"] = h6_c8._paired_det_diff(arms[aname][w], refs[ref_name][w], cycle_keys)
            if w == "W_46":
                contrasts[w][f"{aname}__minus__Arm4_fullY_lagY_Ridge"] = h6_c8._paired_det_diff(arms[aname][w], refs["Arm4_fullY_lagY_Ridge"][w], cycle_keys)

    hidden_diag = compute_hidden_state_diagnostics(
        y=y, u_nom=u_nom, chart_fin=chart_fin, s_fin=s_fin, o_fin=o_fin, huber_fin=huber_fin,
        sde_raw_k1=sde_raw_k1, sde_hub_k1=sde_hub_k1, z_op_fin=z_op_fin,
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta=zeta_sel, alpha_3d=alpha_3d,
        prev_task=prev_task, test_origins=test_origins, first_frame=first_frame, half_period=half_period,
        roll_selfz_frozen=roll_arm2,
    )

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": fin_tst_rng,
        "frozen_alpha_3d": alpha_3d,
        "d_scale_fin": d_scale_fin,
        "inner_selection": inner_sel,
        "online_gate_stats": {
            "arm3_alpha_u_mean": float(np.mean(roll_arm3["alpha_u"])),
            "arm3_alpha_u_min": float(np.min(roll_arm3["alpha_u"])),
            "arm3_alpha_u_max": float(np.max(roll_arm3["alpha_u"])),
            "arm3_W_norm_mean": float(np.mean([np.linalg.norm(w, ord=2) for w in roll_arm3["W_eval"]])),
            "arm4_alpha_u_mean": float(np.mean(roll_arm4["alpha_u"])),
            "arm4_alpha_u_min": float(np.min(roll_arm4["alpha_u"])),
            "arm4_alpha_u_max": float(np.max(roll_arm4["alpha_u"])),
            "arm4_W_norm_mean": float(np.mean([np.linalg.norm(w, ord=2) for w in roll_arm4["W_eval"]])),
        },
        "hidden_state_diagnostics": hidden_diag,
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
                "zeta_list": [float(tasks[k]["inner_selection"]["zeta"]) for k in klist],
                "arm3_eta_list": [float(tasks[k]["inner_selection"]["arm3_3d_ttt"]["eta_ttt"]) for k in klist],
                "arm3_kappa_list": [float(tasks[k]["inner_selection"]["arm3_3d_ttt"]["kappa_prior"]) for k in klist],
                "arm3_alpha_u_mean": [float(tasks[k]["online_gate_stats"]["arm3_alpha_u_mean"]) for k in klist],
                "arm4_eta_list": [float(tasks[k]["inner_selection"]["arm4_selfz_ttt"]["eta_ttt"]) for k in klist],
                "arm4_kappa_list": [float(tasks[k]["inner_selection"]["arm4_selfz_ttt"]["kappa_prior"]) for k in klist],
                "arm4_alpha_u_mean": [float(tasks[k]["online_gate_stats"]["arm4_alpha_u_mean"]) for k in klist],
            }
            for aname in ARM_ORDER:
                row[f"{aname}_SE"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            for aname in ("C9_Arm2_SelfZ_Frozen", "C9_Arm3_3D_KimiTTT", "C9_Arm4_SelfZ_KimiTTT"):
                row[f"{aname}_minus_Arm1_SE"] = float(np.mean([tasks[k]["contrasts"][win][f"{aname}__minus__C9_Arm1_3D_Frozen"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            row["Arm4_C9_minus_VAR2_rec_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C9_Arm4_SelfZ_KimiTTT__minus__C5_VAR2_h29_orig"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            if win == "W_46":
                row["Arm4_C9_minus_fullY_lagY_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C9_Arm4_SelfZ_KimiTTT__minus__Arm4_fullY_lagY_Ridge"]["cycle_equal_delta_trace_S_E"] for k in klist]))
                row["Arm2_C9_minus_fullY_lagY_SE"] = float(np.mean([tasks[k]["contrasts"][win]["C9_Arm2_SelfZ_Frozen__minus__Arm4_fullY_lagY_Ridge"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            return row

        f2 = [f"{rid}_fold_2"] if f"{rid}_fold_2" in tasks else []
        out[rid] = {
            "cohort_role": role,
            "W_46_fold_mean": _win_table("W_46", r_keys),
            "W_46_fold_2": _win_table("W_46", f2) if f2 else None,
            "W_68_fold_mean": _win_table("W_68", r_keys),
            "hidden_state_energy_fold_mean": {
                m: {
                    "E_step1": float(np.mean([tasks[k]["hidden_state_diagnostics"][m]["E_steps_1to8"][0] for k in r_keys])),
                    "E_step6": float(np.mean([tasks[k]["hidden_state_diagnostics"][m]["E_step6"] for k in r_keys])),
                    "E_step8": float(np.mean([tasks[k]["hidden_state_diagnostics"][m]["E_step8"] for k in r_keys])),
                    "E_auto_step6": float(np.mean([tasks[k]["hidden_state_diagnostics"][m]["E_auto_step6"] for k in r_keys])),
                    "E_auto_step8": float(np.mean([tasks[k]["hidden_state_diagnostics"][m]["E_auto_step8"] for k in r_keys])),
                }
                for m in ("C9_SelfZ", "Arm3_unconstrained_q", "Unbounded_divergent_q")
            },
        }
    return out


def run_c9_self_contained_kimi_ttt(output_path: Path = DEFAULT_C9_RESULTS) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c1_results = h6_core.strict_json_load(h6_c2.DEFAULT_C1_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c8_results = h6_core.strict_json_load(h6_c8.DEFAULT_C8_RESULTS)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()

    tasks: dict[str, Any] = {}
    max_c8_repro_diff = 0.0
    for rid in h6_late.ALL_RECORDS:
        rec = h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto)
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C9] Running {key}...", flush=True)
            t_res = evaluate_c9_task(
                rec=rec, b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key], c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key], c5_task=c5_results["tasks"][key],
                c6_task=c6_results["tasks"][key], fold=fold,
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                c9_se = float(t_res["arms"]["C9_Arm1_3D_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                c8_se = float(c8_results["tasks"][key]["arms"]["C8_Det_Gated_Blend"][w]["cycle_equal_summary"]["trace_S_E"])
                max_c8_repro_diff = max(max_c8_repro_diff, abs(c9_se - c8_se))
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c9_self_contained_kimi_ttt.v1",
        "status": "ok",
        "proposition": "Do a spectrally self-contained hidden state z_t=[s_t, h_t] and causal Kimi-Delta online TTT close orthogonal-signal and nonstationary-drift gaps over the frozen 3D slow-fast blend?",
        "max_arm1_abs_diff_vs_saved_c8_det_SE": float(max_c8_repro_diff),
        "per_animal_summary": _per_animal_summary(tasks),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    p = run_c9_self_contained_kimi_ttt()
    print(f"max_arm1_abs_diff_vs_saved_c8_det_SE = {p['max_arm1_abs_diff_vs_saved_c8_det_SE']:.3e}")
    print("=== Per-Animal W_46 (fold mean) ===")
    for rid, row in p["per_animal_summary"].items():
        w = row["W_46_fold_mean"]
        en = row["hidden_state_energy_fold_mean"]
        print(
            f"  Animal {rid} ({row['cohort_role']:23s}, alpha={w['alpha_3d_list']}, zeta={w['zeta_list']}): "
            f"Arm1={w['C9_Arm1_3D_Frozen_SE']:.4f}, "
            f"Arm2(SelfZ)={w['C9_Arm2_SelfZ_Frozen_SE']:.4f} ({w['C9_Arm2_SelfZ_Frozen_minus_Arm1_SE']:+.4f}), "
            f"Arm3(TTT)={w['C9_Arm3_3D_KimiTTT_SE']:.4f} ({w['C9_Arm3_3D_KimiTTT_minus_Arm1_SE']:+.4f}), "
            f"Arm4(Both)={w['C9_Arm4_SelfZ_KimiTTT_SE']:.4f} ({w['C9_Arm4_SelfZ_KimiTTT_minus_Arm1_SE']:+.4f}) | "
            f"E6(C9)={en['C9_SelfZ']['E_step6']:.3f}/auto={en['C9_SelfZ']['E_auto_step6']:.3f}, "
            f"E6(Arm3)={en['Arm3_unconstrained_q']['E_step6']:.3f}/auto={en['Arm3_unconstrained_q']['E_auto_step6']:.3f}, "
            f"E8(Div)={en['Unbounded_divergent_q']['E_step8']:.3f}/auto={en['Unbounded_divergent_q']['E_auto_step8']:.3f}"
        )


if __name__ == "__main__":
    main()

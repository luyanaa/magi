"""Control Card C11b & Strict Blind External Validation: Anti-Overfit C_sh + High-Cap Surprise Prior + Physical-Step Generalization.

Addresses the two residual bounds found in C11:
  1. High Static Prior Upper Bound + Dead-Zone Surprise Unlock:
     Restores TAU_GATE = 2.0 cycles and KAPPA_PRIOR_GRID = (1.0, 4.0, 16.0) alongside SURP_THRESH = 0.25,
     so stationary/bursty animals (e.g. Animal 6) preserve strong static prior locking when branch discrepancy
     stays within the dead zone, while drifting regimes (e.g. Animal 5, 7_fold_2) unlock sharply via gamma_surp.
  2. Anti-Overfit Closed-Loop C_sh Mode Selection on inner.val:
     Allows inner.val to select between multi-rollout 1-step C_sh ("step1", C10-style high shrinkage) and exact
     6-step Jacobian-cascade Cholesky C_sh ("cascade6", C11-style) without touching outer test cycles.

Supports two strictly separated execution stages:
  --stage c11b  : Runs on the benchmark cohort (records 2, 4, 5, 6, 7; H=29) anchored to saved C4/C5/C6/C8
                  artifacts, verifying C11b improvements and freezing all protocol settings BEFORE unexposed inspection.
  --stage blind : Single-shot frozen-protocol blind external validation across all 15 unexposed full-length
                  Toyoshima recordings, strictly stratified by anesthesia (Cohort A: anesthesia=0, records
                  1, 18, 19, 20, 22, 23, 24 covering 6 independent animals; Cohort B: anesthesia=1, records
                  9, 10, 11, 12, 13, 14, 15, 17) using physical 5s macro step H_step = round(5.0 * rate_hz).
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
import h6_c10_closed_loop_fullz_ttt_card as h6_c10
import h6_c11_closed_loop_surprise_ttt_card as h6_c11
import h6_direct_6h_card as h6_dir
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow
import h6_tonic_slow_baseline_card as h6_ton

DEFAULT_C11B_RESULTS = ROUND_DIR / "c11b_surprise_prior_results.json"
DEFAULT_BLIND_RESULTS = ROUND_DIR / "c11b_blind_external_results.json"
WINDOWS = h6_late.WINDOWS

# Frozen C11b / Blind Hyperparameter Protocol
TAU_GATE_C11B = 2.0
SURP_THRESH_C11B = 0.50
KAPPA_PRIOR_GRID_C11B = (4.0, 16.0)
GAMMA_SURP_GRID_C11B = (0.0, 4.0, 16.0, 64.0)
KAPPA_ZETA_GRID_C11B = (0.25, 1.0, 4.0)
ETA_S_GRID_C11B = (0.0, 0.05, 0.15)
ETA_H_GRID_C11B = (0.0, 0.05, 0.15)
KAPPA_BETA_GRID_C11B = (0.25, 1.0, 4.0)
BETA_PRIOR_WEIGHT_C11B = 0.0
C_SH_MODES_C11B = ("step1",)
LAM_SH_GRID_C11B = (0.05, 0.25, 1.0, 5.0, 25.0)
ZETA_GRID_C11B = (0.0, 0.25, 0.50, 0.75, 1.0)

BLIND_AWAKE_RECORDS = ("1", "18", "19", "20", "22", "23", "24")
BLIND_ANESTHESIA_RECORDS = ("9", "10", "11", "12", "13", "14", "15", "17")

ARM_ORDER_C11B = (
    "C11b_Arm1_3D_Frozen",
    "C11b_Arm2_AntiOverfitCL_SelfZ_Frozen",
    "C11b_Arm3_SurpriseGate_HighCap",
    "C11b_Arm4_Full_Surprise_SelfVal_KimiTTT",
)


def frozen_protocol_descriptor() -> dict[str, Any]:
    """Return deterministic JSON descriptor + SHA256 lock of the frozen C11b protocol."""
    spec = {
        "schema": "omp.toyoshima.rollout_h6_c11b_protocol_lock.v1",
        "macro_step_rule": "round(5.0 * rate_hz) == 29 at 5.71 Hz",
        "tau_gate_cycles": TAU_GATE_C11B,
        "surp_thresh": SURP_THRESH_C11B,
        "kappa_prior_grid": list(KAPPA_PRIOR_GRID_C11B),
        "gamma_surp_grid": list(GAMMA_SURP_GRID_C11B),
        "kappa_zeta_grid": list(KAPPA_ZETA_GRID_C11B),
        "eta_s_grid": list(ETA_S_GRID_C11B),
        "eta_h_grid": list(ETA_H_GRID_C11B),
        "kappa_beta_grid": list(KAPPA_BETA_GRID_C11B),
        "beta_prior_weight": BETA_PRIOR_WEIGHT_C11B,
        "d_scale_beta_mode": "causal_running_prefix_mean",
        "c_sh_modes": list(C_SH_MODES_C11B),
        "lam_sh_grid": list(LAM_SH_GRID_C11B),
        "zeta_grid": list(ZETA_GRID_C11B),
        "eta_backbone_grid": [float(v) for v in h6_core.b1_core.ETA_GRID],
        "nl_lambda_grid": [float(v) if math.isfinite(float(v)) else "inf" for v in h6_c4.NL_LAMBDA_GRID],
        "gate_alpha_grid": [float(v) for v in h6_c6.GATE_ALPHA_GRID],
        "ridge_lambda_grid": [float(v) for v in h6_dir.RIDGE_LAMBDA_GRID],
        "blind_awake_records": list(BLIND_AWAKE_RECORDS),
        "blind_anesthesia_records": list(BLIND_ANESTHESIA_RECORDS),
    }
    return {"spec": spec, "protocol_sha256": h6_core.canonical_sha256(spec)}


# --------------------------------------------------------------------------------------
# 1. Explicit H_step Rate-Aware Primitives (Zero Global H Side-Effects)
# --------------------------------------------------------------------------------------
def physical_step_frames(rate_hz: float) -> int:
    """Physical 5.0-second macro step in frames (matches H=29 exactly at ~5.71 Hz)."""
    return int(round(5.0 * float(rate_hz)))


def driver_features_step(
    u_nom: np.ndarray,
    origins: np.ndarray,
    step_frames: int,
    first_frame: float,
    half_period_frames: float,
) -> np.ndarray:
    """Rate-aware driver features matching b1_pipeline.driver_features identically when periodic."""
    sf = int(step_frames)
    hp = float(half_period_frames)
    periodic = math.isfinite(hp) and hp > 0.0
    if periodic and sf in (h6_core.H, 2 * h6_core.H):
        return h6_core.b1_pipeline.driver_features(u_nom, origins, sf, first_frame, half_period_frames)
    driver = np.asarray(u_nom, dtype=np.float64)
    rows = np.asarray(origins, dtype=np.int64)
    if rows.size == 0:
        return np.empty((0, sf + 8), dtype=np.float64)
    if np.any(rows < 0) or np.any(rows + sf > driver.size):
        raise h6_core.H6Failure("nominal driver path exceeds stored rows", "support_failure")
    idx = rows[:, None] + np.arange(sf, dtype=np.int64)[None, :]
    path = driver[idx]
    if periodic:
        period = 2.0 * hp
        phase = 2.0 * math.pi * np.mod((rows.astype(np.float64) - float(first_frame)) / period, 1.0)
        harmonics = []
        for k in range(1, 5):
            harmonics.extend((np.sin(k * phase), np.cos(k * phase)))
        out = np.column_stack((path, *harmonics))
    else:
        out = np.column_stack((path, np.zeros((rows.size, 8), dtype=np.float64)))
    if not np.isfinite(out).all():
        raise h6_core.H6Failure("encoded driver path is nonfinite", "nonfinite_data")
    return out


def build_driver_path6_step(
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    H_step: int,
) -> np.ndarray:
    """Rate-aware D_path6 matching h6_late.build_driver_path6 identically when H_step=29."""
    if int(H_step) == h6_core.H:
        return h6_late.build_driver_path6(u_nom, origins, first_frame, half_period)
    n = int(origins.size)
    Hs = int(H_step)
    early_means = np.empty((n, 3), dtype=np.float64)
    late_raw = np.empty((n, 3 * Hs), dtype=np.float64)
    for i, u_val in enumerate(origins):
        u = int(u_val)
        for j in range(3):
            early_means[i, j] = float(np.mean(u_nom[u + j * Hs : u + (j + 1) * Hs]))
        late_raw[i] = u_nom[u + 3 * Hs : u + 6 * Hs]
    d1 = driver_features_step(u_nom, origins, Hs, first_frame, half_period)
    phase_8 = d1[:, Hs:]
    return np.column_stack((early_means, late_raw, phase_8))


def enumerate_common_8h_origins_step(
    edges: Sequence[int],
    test_cycles: Sequence[int],
    H_step: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Enumerate origins u in [max(a, 2*H_step), b - 8*H_step) supporting W_{4:6} and W_{6:8}."""
    edge_arr = np.asarray(edges, dtype=np.int64)
    c_start, c_stop = int(test_cycles[0]), int(test_cycles[1])
    if c_start < 0 or c_stop > edge_arr.size - 1 or c_stop <= c_start:
        raise h6_core.H6Failure("invalid test_cycles range for 8h origins", "support_failure")
    Hs = int(H_step)
    u_start = max(int(edge_arr[c_start]), 2 * Hs)
    u_stop = int(edge_arr[c_stop]) - 8 * Hs
    if u_stop <= u_start:
        raise h6_core.H6Failure("empty 8h common origin set", "support_failure")
    origins = np.arange(u_start, u_stop, dtype=np.int64)
    cids = np.searchsorted(edge_arr, origins, side="right").astype(np.int64) - 1
    if np.any(cids < c_start) or np.any(cids >= c_stop):
        raise h6_core.H6Failure("8h origin fell outside test_cycles", "support_failure")
    per_cycle = {str(c): int(np.count_nonzero(cids == c)) for c in range(c_start, c_stop)}
    return origins, cids, per_cycle


def predict_coupled_huber_paths_step(
    *,
    o0: np.ndarray,
    s0: np.ndarray,
    s_traj: np.ndarray,
    thr: np.ndarray,
    alpha: float,
    steps: int,
    H_step: int,
) -> np.ndarray:
    """Propagate o_k = o_{k-1} + H_step * alpha * clip(s_{k-1}, -thr, thr)."""
    step_gain = float(H_step) * float(alpha)
    out = np.empty_like(s_traj, dtype=np.float64)
    o_curr = np.asarray(o0, dtype=np.float64).copy()
    for k in range(steps):
        s_prev = np.asarray(s0, dtype=np.float64) if k == 0 else s_traj[:, 3 * (k - 1) : 3 * k]
        o_curr = o_curr + step_gain * np.clip(s_prev, -thr[None, :], thr[None, :])
        out[:, 3 * k : 3 * (k + 1)] = o_curr
    return out


def rollout_macro_sde_det_step(
    *,
    sde: h6_c4.ControlledSDE,
    state_all: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    H_step: int,
    steps: int,
    eval_dim: int = 3,
    origin_chunk_size: int = 256,
    dtype: torch.dtype = torch.float32,
) -> np.ndarray:
    """Deterministic zero-noise ControlledSDE macro rollout parameterized by explicit H_step."""
    n_orig = int(origins.size)
    Hs = int(H_step)
    drv_steps = np.stack(
        [driver_features_step(u_nom, origins + j * Hs, Hs, first_frame, half_period) for j in range(steps)],
        axis=0,
    )
    ode_mean = np.empty((n_orig, steps * eval_dim), dtype=np.float64)
    chunk = max(1, int(origin_chunk_size))
    with torch.no_grad():
        for start in range(0, n_orig, chunk):
            end = min(n_orig, start + chunk)
            orig_c = origins[start:end]
            bsz = end - start
            s_cur = torch.as_tensor(state_all[orig_c], dtype=dtype)
            s_prv = torch.as_tensor(state_all[orig_c - Hs], dtype=dtype)
            traj = torch.empty((bsz, steps, eval_dim), dtype=dtype)
            for j in range(steps):
                drv_j = torch.as_tensor(drv_steps[j, start:end], dtype=dtype)
                ctrl = torch.cat((s_prv, drv_j), dim=-1)
                s_nxt = s_cur + sde.contract.dt * sde.drift_fn(s_cur, ctrl)
                s_prv, s_cur = s_cur, s_nxt
                traj[:, j, :] = s_cur[:, :eval_dim]
            ode_mean[start:end] = traj.reshape(bsz, steps * eval_dim).cpu().numpy().astype(np.float64)
    return ode_mean


def assimilate_causal_h_state_step(
    *,
    h_obs: np.ndarray,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    op_h: Mapping[str, Any],
    first_frame: float,
    half_period: float,
    H_step: int,
    beta_obs: float = h6_c10.BETA_OBS_C10,
) -> np.ndarray:
    """Strictly causal observer recursion h_t = (1 - beta) * h_hat_{t|t-H} + beta * h_obs_t for t >= 2H."""
    T, d_h = h_obs.shape
    Hs = int(H_step)
    A_hh_T, B_hh_T = op_h["A_hh"].T, op_h["B_hh"].T
    A_hs_T, B_hs_T = op_h["A_hs"].T, op_h["B_hs"].T
    G_h_T, b_h = op_h["G_h"].T, op_h["b_h"]
    drv_all = driver_features_step(u_nom, np.arange(0, max(T - Hs, 0), dtype=np.int64), Hs, first_frame, half_period)
    h_filt = h_obs.copy()
    beta = float(beta_obs)
    one_m_b = 1.0 - beta
    for t in range(2 * Hs, T):
        tm = t - Hs
        h_pred = (
            h_filt[tm] @ A_hh_T
            + (h_filt[tm] - h_filt[tm - Hs]) @ B_hh_T
            + s_arr[tm] @ A_hs_T
            + (s_arr[tm] - s_arr[tm - Hs]) @ B_hs_T
            + drv_all[tm] @ G_h_T
            + b_h
        )
        h_filt[t] = one_m_b * h_pred + beta * h_obs[t]
    return h_filt


def rollout_c11b_macro_ode_step(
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
    H_step: int,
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
    bias_only: bool = False,
    origin_chunk_size: int = 256,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Rate-aware coupled ODE rollout supporting W_s, W_h, C_sh, and explicit H_step."""
    n_orig = int(origins.size)
    Hs = int(H_step)
    alpha_vec = np.full(n_orig, float(alpha_blend), dtype=np.float64) if np.ndim(alpha_blend) == 0 else np.asarray(alpha_blend, dtype=np.float64)

    has_latent = op_h is not None and h_filt_all is not None
    has_coup = has_latent and C_sh_s is not None and C_sh_x is not None and abs(float(zeta)) > 0.0
    has_ws = W_s_arr is not None
    has_wh = has_latent and W_h_arr is not None
    d_h = int(op_h["d_h"]) if has_latent else 0

    # Fast pure-3D frozen path matches C8 bit-for-bit when uncoupled and no fast weights
    if not has_latent and not has_ws:
        pred_raw = rollout_macro_sde_det_step(
            sde=sde_raw, state_all=x_all, u_nom=u_nom, origins=origins,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=steps,
            eval_dim=3, origin_chunk_size=origin_chunk_size, dtype=dtype,
        )
        pred_s_hub = rollout_macro_sde_det_step(
            sde=sde_hub, state_all=s_all, u_nom=u_nom, origins=origins,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=steps,
            eval_dim=3, origin_chunk_size=origin_chunk_size, dtype=dtype,
        )
        pred_o_hub = predict_coupled_huber_paths_step(
            o0=o_all[origins], s0=s_all[origins], s_traj=pred_s_hub,
            thr=thr_x, alpha=alpha_hub_scalar, steps=steps, H_step=Hs,
        )
        pred_hub = pred_s_hub + pred_o_hub
        pred_blend = (1.0 - alpha_vec[:, None]) * pred_raw + alpha_vec[:, None] * pred_hub
        return {"pred_raw": pred_raw, "pred_s_hub": pred_s_hub, "pred_hub": pred_hub, "pred_blend": pred_blend, "h_traj": None}

    drv_steps = np.stack(
        [driver_features_step(u_nom, origins + j * Hs, Hs, first_frame, half_period) for j in range(steps)],
        axis=0,
    )
    pred_raw = np.empty((n_orig, steps * 3), dtype=np.float64)
    pred_s_hub = np.empty((n_orig, steps * 3), dtype=np.float64)
    h_traj_out = np.empty((n_orig, steps, d_h), dtype=np.float64) if has_latent else None

    if has_latent:
        assert op_h is not None and h_filt_all is not None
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
            x_prv = torch.as_tensor(x_all[orig_c - Hs], dtype=dtype)
            s_cur = torch.as_tensor(s_all[orig_c], dtype=dtype)
            s_prv = torch.as_tensor(s_all[orig_c - Hs], dtype=dtype)
            h_cur = torch.as_tensor(h_filt_all[orig_c], dtype=dtype) if has_latent else None
            h_prv = torch.as_tensor(h_filt_all[orig_c - Hs], dtype=dtype) if has_latent else None

            t_Ws = torch.as_tensor(W_s_arr[start:end], dtype=dtype) if has_ws else None
            t_Wh = torch.as_tensor(W_h_arr[start:end], dtype=dtype) if has_wh else None

            r_c = torch.empty((bsz, steps, 3), dtype=dtype)
            s_c = torch.empty((bsz, steps, 3), dtype=dtype)
            h_c = torch.empty((bsz, steps, d_h), dtype=dtype) if has_latent else None
            ones_c = torch.ones((bsz, 1), dtype=dtype)

            for step_j in range(steps):
                drv_j = torch.as_tensor(drv_steps[step_j, start:end], dtype=dtype)
                x_nxt = x_cur + sde_raw.contract.dt * sde_raw.drift_fn(x_cur, torch.cat((x_prv, drv_j), dim=-1))
                s_nxt = s_cur + sde_hub.contract.dt * sde_hub.drift_fn(s_cur, torch.cat((s_prv, drv_j), dim=-1))

                if has_latent:
                    assert h_cur is not None and h_prv is not None and h_c is not None
                    dh = h_cur - h_prv
                    if has_coup:
                        h_feat = torch.cat((h_cur, dh), dim=-1)
                        x_nxt = x_nxt + z_f * (h_feat @ t_Csh_x.T)
                        s_nxt = s_nxt + z_f * (h_feat @ t_Csh_s.T)

                ds = s_cur - s_prv
                if has_ws or has_wh:
                    if bias_only:
                        k_norm = ones_c
                    else:
                        phi = torch.cat((ones_c, s_cur, ds, h_cur), dim=-1) if (use_h_in_phi and has_latent and h_cur is not None) else torch.cat((ones_c, s_cur, ds), dim=-1)
                        k_norm = phi / (torch.linalg.norm(phi, dim=-1, keepdim=True) + 1e-6)
                    decay_j = float(gamma_roll) ** step_j
                    if has_ws and t_Ws is not None:
                        s_nxt = s_nxt + decay_j * torch.bmm(t_Ws, k_norm.unsqueeze(-1)).squeeze(-1)
                if has_latent:
                    assert h_cur is not None and h_c is not None
                    h_nxt = h_cur @ t_A_hh.T + dh @ t_B_hh.T + s_cur @ t_A_hs.T + ds @ t_B_hs.T + drv_j @ t_G_h.T + t_b_h
                    if has_wh and t_Wh is not None:
                        h_nxt = h_nxt + decay_j * torch.bmm(t_Wh, k_norm.unsqueeze(-1)).squeeze(-1)
                    h_prv, h_cur = h_cur, h_nxt
                    h_c[:, step_j, :] = h_cur

                x_prv, x_cur = x_cur, x_nxt
                s_prv, s_cur = s_cur, s_nxt
                r_c[:, step_j, :] = x_cur
                s_c[:, step_j, :] = s_cur

            pred_raw[start:end] = r_c.reshape(bsz, steps * 3).cpu().numpy().astype(np.float64)
            pred_s_hub[start:end] = s_c.reshape(bsz, steps * 3).cpu().numpy().astype(np.float64)
            if has_latent and h_traj_out is not None and h_c is not None:
                h_traj_out[start:end] = h_c.cpu().numpy().astype(np.float64)

    pred_o_hub = predict_coupled_huber_paths_step(
        o0=o_all[origins], s0=s_all[origins], s_traj=pred_s_hub,
        thr=thr_x, alpha=alpha_hub_scalar, steps=steps, H_step=Hs,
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


def compute_surprise_adaptive_gate_step(
    *,
    eval_origins: np.ndarray,
    stream_origins: np.ndarray,
    err_a_sq: np.ndarray,
    err_b_sq: np.ndarray,
    err_cross: np.ndarray,
    d_scale: float,
    prior_weight_val: float,
    cycle_frames: int,
    H_step: int,
    kappa_prior: float,
    gamma_surp: float,
    tau_gate_cycles: float = TAU_GATE_C11B,
    surp_thresh: float = SURP_THRESH_C11B,
    d_scale_stream: np.ndarray | None = None,
    scale_floor: float = 1e-4,
) -> np.ndarray:
    """Convex gate w in [0,1] with high-cap prior + dead-zone surprise relaxation and explicit H_step."""
    Hs = int(H_step)
    n_eval = int(eval_origins.size)
    w_out = np.full(n_eval, float(prior_weight_val), dtype=np.float64)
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


# --------------------------------------------------------------------------------------
# 2. Dual C_sh Operator Fitter ("step1" & "cascade6") + Kimi-Delta Stream
# --------------------------------------------------------------------------------------
def _fit_exact_closed_loop_c_sh_step(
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
    H_step: int,
    lam_sh_grid: Sequence[float] = LAM_SH_GRID_C11B,
) -> tuple[dict[float, dict[str, np.ndarray]], dict[str, float]]:
    """Analytical 18x18 Jacobian-cascade Cholesky C_sh solver at explicit H_step with nonlinear monotonicity check."""
    Hs = int(H_step)
    d_h = int(op_h["d_h"])
    d_hf = 2 * d_h
    d_p = 3 * d_hf
    n_f = int(orig_fit6.size)
    sw = h6_c11.CSH_STEP_WEIGHTS
    w_sum_sw = float(sum(sw))

    base_roll = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_arr, s_all=s_arr, o_all=o_arr,
        thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=orig_fit6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=0.0,
        op_h=op_h, h_filt_all=h_filt_all, C_sh_s=None, C_sh_x=None, zeta=0.0,
    )
    h_traj = base_roll["h_traj"]
    assert h_traj is not None
    pred_s = base_roll["pred_s_hub"].reshape(n_f, 6, 3)
    pred_x = base_roll["pred_raw"].reshape(n_f, 6, 3)
    s_tgt = np.stack([s_arr[orig_fit6 + (j + 1) * Hs] for j in range(6)], axis=1)
    x_tgt = np.stack([x_arr[orig_fit6 + (j + 1) * Hs] for j in range(6)], axis=1)
    res_s = s_tgt - pred_s
    res_x = x_tgt - pred_x

    h_feats = np.empty((n_f, 6, d_hf), dtype=np.float64)
    h_feats[:, 0, :] = np.column_stack((h_filt_all[orig_fit6], h_filt_all[orig_fit6] - h_filt_all[orig_fit6 - Hs]))
    h_feats[:, 1, :] = np.column_stack((h_traj[:, 0, :], h_traj[:, 0, :] - h_filt_all[orig_fit6]))
    for j in range(2, 6):
        h_feats[:, j, :] = np.column_stack((h_traj[:, j - 1, :], h_traj[:, j - 1, :] - h_traj[:, j - 2, :]))

    def _solve_cascade(A_lin: np.ndarray, B_lin: np.ndarray, res_branch: np.ndarray) -> tuple[dict[float, np.ndarray], float]:
        G = np.zeros((d_p, d_p), dtype=np.float64)
        rhs = np.zeros(d_p, dtype=np.float64)
        S_cur = np.zeros((n_f, 3, d_p), dtype=np.float64)
        S_prv = np.zeros((n_f, 3, d_p), dtype=np.float64)
        zero_mse = float(sum(float(sw[j]) * float(np.sum(w_norm6 * np.sum(res_branch[:, j, :] ** 2, axis=1))) for j in range(6)) / w_sum_sw)

        for j in range(6):
            S_nxt = np.einsum("ab,nbc->nac", A_lin, S_cur) + np.einsum("ab,nbc->nac", B_lin, S_prv)
            hf_j = h_feats[:, j, :]
            for r in range(3):
                S_nxt[:, r, r * d_hf : (r + 1) * d_hf] += hf_j
            wj_rep = np.repeat((float(sw[j]) / w_sum_sw) * w_norm6, 3)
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
        chk_roll = rollout_c11b_macro_ode_step(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_arr, s_all=s_arr, o_all=o_arr,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=orig_fit6,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=0.0,
            op_h=op_h, h_filt_all=h_filt_all, C_sh_s=cs_cand, C_sh_x=cx_cand, zeta=1.0,
        )
        chk_ps = chk_roll["pred_s_hub"].reshape(n_f, 6, 3)
        chk_px = chk_roll["pred_raw"].reshape(n_f, 6, 3)
        mse_s = float(sum(float(sw[j]) * float(np.sum(w_norm6 * np.sum((s_tgt[:, j, :] - chk_ps[:, j, :]) ** 2, axis=1))) for j in range(6)) / w_sum_sw)
        mse_x = float(sum(float(sw[j]) * float(np.sum(w_norm6 * np.sum((x_tgt[:, j, :] - chk_px[:, j, :]) ** 2, axis=1))) for j in range(6)) / w_sum_sw)
        if mse_s > zero_mse_s:
            cs_cand = np.zeros((3, d_hf), dtype=np.float64)
            mse_s = zero_mse_s
        if mse_x > zero_mse_x:
            cx_cand = np.zeros((3, d_hf), dtype=np.float64)
            mse_x = zero_mse_x
        out_map[float(lam_sh)] = {"C_sh_s": cs_cand, "C_sh_x": cx_cand}
        best_mse = min(best_mse, mse_s + mse_x)

    return out_map, {"zero_closed_loss": float(zero_mse_s + zero_mse_x), "best_closed_reg_loss": float(best_mse)}


def fit_c11b_z_operator_step(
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
    H_step: int,
    min_origin: int,
    d_h: int = h6_c10.D_H_DEFAULT,
    beta_obs: float = h6_c10.BETA_OBS_C10,
    lam_sh_grid: Sequence[float] = LAM_SH_GRID_C11B,
) -> dict[str, Any]:
    """Fit SNR-band 6-step closed-loop SelfZ operator plus BOTH step1 and cascade6 C_sh readouts at explicit H_step."""
    Hs = int(H_step)
    edge_arr = np.asarray(edges, dtype=np.int64)
    fit_sl = slice(int(edge_arr[int(fit_cycles[0])]), int(edge_arr[int(fit_cycles[1])]))
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edge_arr, fit_cycles, future_offset=2 * Hs, min_origin=min_origin)
    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(edge_arr, fit_cycles, future_offset=6 * Hs, min_origin=min_origin)

    # 1) Encoder E from joint 6-step s-residual + 6-lag u_perp persistence projected to null(V3^T) (exact C9/C10 match at H=29)
    scaler_u = h6_core.b1_core.WeightedScaler.fit(u_perp[orig_fit6], w_norm6, "variance")
    u_std = scaler_u.transform(u_perp)
    sc_mean = np.asarray(scaler_u.mean, dtype=np.float64)
    sc_sd = np.asarray(scaler_u.scale, dtype=np.float64)

    pred_s18 = rollout_macro_sde_det_step(
        sde=sde_hub, state_all=s_arr, u_nom=u_nom, origins=orig_fit6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, eval_dim=3,
    )
    tgt_s18 = np.concatenate([s_arr[orig_fit6 + (j + 1) * Hs] for j in range(6)], axis=1)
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
        U_k = u_std[orig_fit6 + k * Hs]
        U_k_c = U_k - (w_norm6 @ U_k)[None, :]
        C_uk = U_0_c.T @ (w_norm6[:, None] * U_k_c)
        M_persist += nu_k * (C_uk @ C_uk.T)
    M_persist /= max(float(np.trace(M_persist)), 1e-12)

    lam_p = float(h6_c9.LAM_PERS_DEFAULT)
    M_comb = (1.0 - lam_p) * M_pred + lam_p * M_persist
    V3 = np.asarray(chart.components, dtype=np.float64)
    P_perp = np.eye(C, dtype=np.float64) - V3 @ V3.T
    evals_p, evecs_p = np.linalg.eigh(0.5 * (P_perp + P_perp.T))
    Q_perp = evecs_p[:, np.argsort(evals_p, kind="stable")[3:]]

    M_sub = Q_perp.T @ M_comb @ Q_perp
    M_sub = 0.5 * (M_sub + M_sub.T)
    sub_vals, sub_vecs = np.linalg.eigh(M_sub)
    order = np.argsort(-sub_vals, kind="stable")[: int(d_h)]
    E = h6_slow._pivot_sign(Q_perp @ sub_vecs[:, order])

    raw_h = u_std @ E
    h_obs_all, h_mean, h_sd = h6_slow._standardize_by_fit_slice(raw_h, fit_sl)

    # 2) Unclipped 1-step ridge -> SNR-band spectral projection -> 6-step PyTorch alignment
    drv_fit1 = driver_features_step(u_nom, orig_fit1, Hs, first_frame, half_period)
    feat_h = np.column_stack((
        h_obs_all[orig_fit1],
        h_obs_all[orig_fit1] - h_obs_all[orig_fit1 - Hs],
        s_arr[orig_fit1],
        s_arr[orig_fit1] - s_arr[orig_fit1 - Hs],
        drv_fit1,
    ))
    d_state_in = 2 * int(d_h) + 6
    d_feat = int(feat_h.shape[1])
    w_mx = w_norm1 @ feat_h
    w_my = w_norm1 @ h_obs_all[orig_fit1 + Hs]
    xc = feat_h - w_mx[None, :]
    yc = h_obs_all[orig_fit1 + Hs] - w_my[None, :]
    pen = np.concatenate((np.full(d_state_in, h6_c9.LAM_H_STATE_RIDGE), np.full(d_feat - d_state_in, h6_c9.LAM_H_DRV_RIDGE)))
    gram_h = xc.T @ (w_norm1[:, None] * xc) + np.diag(pen)
    W_h = h6_core.b1_core._chol_solve(np.linalg.cholesky(0.5 * (gram_h + gram_h.T)), xc.T @ (w_norm1[:, None] * yc))
    b_raw = w_my - w_mx @ W_h
    W_T = W_h.T

    snr_init = h6_c10.project_to_snr_spectral_band(
        W_T[:, :d_h],
        W_T[:, 2 * d_h : 2 * d_h + 3],
        W_T[:, 2 * d_h + 3 : 2 * d_h + 6],
        W_T[:, 2 * d_h + 6 :],
        b_raw,
    )
    B_init = h6_c9.clip_spectral_norm(W_T[:, d_h : 2 * d_h], 0.10)
    B_init = h6_c9._stabilize_companion_b_hh(snr_init["A_hh"], B_init, max_rho=0.96)
    op_h_init = {
        "d_h": int(d_h),
        "scaler_u_mean": sc_mean,
        "scaler_u_scale": sc_sd,
        "E": E,
        "h_mean": h_mean,
        "h_sd": h_sd,
        "gamma_min": float(h6_c10.GAMMA_MIN_C10),
        "gamma_max": float(h6_c10.GAMMA_MAX_C10),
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
        "fit_state": "closed_loop_c11b",
    }

    # 2b) 25-step 6-step closed-loop PyTorch alignment (exact C10 align_h_operator_closed_loop generalized to H_step)
    h_filt_init = assimilate_causal_h_state_step(
        h_obs=h_obs_all, s_arr=s_arr, u_nom=u_nom, op_h=op_h_init,
        first_frame=first_frame, half_period=half_period, H_step=Hs, beta_obs=beta_obs,
    )
    t_drv = torch.as_tensor(
        np.stack([driver_features_step(u_nom, orig_fit6 + j * Hs, Hs, first_frame, half_period) for j in range(6)], axis=0),
        dtype=torch.float32,
    )
    t_s = torch.as_tensor(np.stack([s_arr[orig_fit6 + j * Hs] for j in range(6)], axis=0), dtype=torch.float32)
    t_ds = torch.as_tensor(np.stack([s_arr[orig_fit6 + j * Hs] - s_arr[orig_fit6 + (j - 1) * Hs] for j in range(6)], axis=0), dtype=torch.float32)
    t_tgt = torch.as_tensor(np.stack([h_obs_all[orig_fit6 + (j + 1) * Hs] for j in range(6)], axis=0), dtype=torch.float32)
    t_w = torch.as_tensor(w_norm6, dtype=torch.float32)
    t_h0 = torch.as_tensor(h_filt_init[orig_fit6], dtype=torch.float32)
    t_hm1 = torch.as_tensor(h_filt_init[orig_fit6 - Hs], dtype=torch.float32)
    t_step_w = torch.as_tensor(h6_c10.STEP_LOSS_WEIGHTS, dtype=torch.float32)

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
            h_nxt = h_cur @ t_A.T + (h_cur - h_prv) @ t_B.T + t_s[j] @ t_Ahs.T + t_ds[j] @ t_Bhs.T + t_drv[j] @ t_G.T + t_b
            step_mse = (t_w[:, None] * (h_nxt - t_tgt[j]) ** 2).sum()
            tot = tot + t_step_w[j] * step_mse
            h_prv, h_cur = h_cur, h_nxt
        return tot

    if int(h6_c10.N_H_ALIGN_STEPS) > 0:
        opt = torch.optim.Adam(params, lr=float(h6_c10.H_ALIGN_LR))
        for _ in range(int(h6_c10.N_H_ALIGN_STEPS)):
            opt.zero_grad()
            roll_loss = _eval_closed_loss()
            reg = float(h6_c10.H_ALIGN_REG) * (
                ((t_A - A0) ** 2).sum() + ((t_B - B0) ** 2).sum() + ((t_Ahs - Ahs0) ** 2).sum()
                + ((t_Bhs - Bhs0) ** 2).sum() + ((t_G - G0) ** 2).sum() + ((t_b - b0) ** 2).sum()
            )
            (roll_loss + reg).backward()
            opt.step()

    with torch.no_grad():
        A_opt = t_A.cpu().numpy().astype(np.float64)
        B_opt = t_B.cpu().numpy().astype(np.float64)
        Ahs_opt = t_Ahs.cpu().numpy().astype(np.float64)
        Bhs_opt = t_Bhs.cpu().numpy().astype(np.float64)
        G_opt = t_G.cpu().numpy().astype(np.float64)
        b_opt = t_b.cpu().numpy().astype(np.float64)

    proj = h6_c10.project_to_snr_spectral_band(
        A_opt, Ahs_opt, Bhs_opt, G_opt, b_opt,
        gamma_min=float(op_h_init["gamma_min"]), gamma_max=float(op_h_init["gamma_max"]),
        sigma_snr_ref=np.asarray(op_h_init["sv_A_hh_raw"], dtype=np.float64),
    )
    B_proj = h6_c9.clip_spectral_norm(B_opt, 0.10)
    B_proj = h6_c9._stabilize_companion_b_hh(proj["A_hh"], B_proj, max_rho=0.96)
    op_h = dict(op_h_init)
    op_h.update({
        "A_hh": proj["A_hh"], "B_hh": B_proj, "A_hs": proj["A_hs"],
        "B_hs": proj["B_hs"], "G_h": proj["G_h"], "b_h": proj["b_h"],
        "sv_A_hh": proj["sv_proj"], "snr_gates": proj["snr_gates"],
    })
    h_filt_all = assimilate_causal_h_state_step(
        h_obs=h_obs_all, s_arr=s_arr, u_nom=u_nom, op_h=op_h,
        first_frame=first_frame, half_period=half_period, H_step=Hs, beta_obs=beta_obs,
    )

    # 3a) "step1" C_sh (C10-style closed-loop 1-step ridge along rolled h trajectory)
    h_cur = h_filt_all[orig_fit6].copy()
    h_prv = h_filt_all[orig_fit6 - Hs].copy()
    h_feat_blocks, t_blocks, w_blocks = [], [], []
    A_hh_T, B_hh_T = op_h["A_hh"].T, op_h["B_hh"].T
    A_hs_T, B_hs_T = op_h["A_hs"].T, op_h["B_hs"].T
    G_h_T, b_h = op_h["G_h"].T, op_h["b_h"]
    for j in range(6):
        t_j = orig_fit6 + j * Hs
        t_blocks.append(t_j)
        w_blocks.append(float(h6_c10.STEP_LOSS_WEIGHTS[j]) * w_norm6)
        h_feat_blocks.append(np.column_stack((h_cur, h_cur - h_prv)))
        drv_j = driver_features_step(u_nom, t_j, Hs, first_frame, half_period)
        h_nxt = (
            h_cur @ A_hh_T + (h_cur - h_prv) @ B_hh_T
            + s_arr[t_j] @ A_hs_T + (s_arr[t_j] - s_arr[t_j - Hs]) @ B_hs_T
            + drv_j @ G_h_T + b_h[None, :]
        )
        h_prv, h_cur = h_cur, h_nxt

    h_feat_flat = np.concatenate(h_feat_blocks, axis=0)
    t_flat = np.concatenate(t_blocks, axis=0)
    w_flat = np.concatenate(w_blocks, axis=0)
    w_flat /= float(np.sum(w_flat))
    res_s_flat = s_arr[t_flat + Hs] - rollout_macro_sde_det_step(
        sde=sde_hub, state_all=s_arr, u_nom=u_nom, origins=t_flat,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=1, eval_dim=3,
    )
    res_x_flat = x_arr[t_flat + Hs] - rollout_macro_sde_det_step(
        sde=sde_raw, state_all=x_arr, u_nom=u_nom, origins=t_flat,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=1, eval_dim=3,
    )
    c_sh_step1: dict[float, dict[str, np.ndarray]] = {}
    for lam_sh in lam_sh_grid:
        Ws_s, _ = h6_c4.fit_weighted_ridge(h_feat_flat, res_s_flat, w_flat, float(lam_sh), intercept=False)
        Ws_x, _ = h6_c4.fit_weighted_ridge(h_feat_flat, res_x_flat, w_flat, float(lam_sh), intercept=False)
        c_sh_step1[float(lam_sh)] = {"C_sh_s": Ws_s.T.copy(), "C_sh_x": Ws_x.T.copy()}

    # 3b) Optional "cascade6" audit (only run when requested by C_SH_MODES_C11B)
    if "cascade6" in C_SH_MODES_C11B:
        c_sh_cascade6, audit_cas = _fit_exact_closed_loop_c_sh_step(
            sde_raw=sde_raw, sde_hub=sde_hub, A_raw=A_raw, B_raw=B_raw, A_hub=A_hub, B_hub=B_hub,
            op_h=op_h, h_filt_all=h_filt_all, x_arr=x_arr, s_arr=s_arr, o_arr=o_arr,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom,
            orig_fit6=orig_fit6, w_norm6=w_norm6, first_frame=first_frame, half_period=half_period,
            H_step=Hs, lam_sh_grid=lam_sh_grid,
        )
    else:
        c_sh_cascade6, audit_cas = c_sh_step1, {"mode": "step1_only_anti_overfit"}

    return {
        "op_h": op_h,
        "h_obs_all": h_obs_all,
        "h_filt_all": h_filt_all,
        "c_sh_by_mode": {"step1": c_sh_step1, "cascade6": c_sh_cascade6},
        "c_sh_closed_audit": audit_cas,
    }


def _update_kimi_delta_stream_step(
    *,
    origins: np.ndarray,
    k_feat: np.ndarray,
    r_err: np.ndarray,
    adapt_start_frame: int,
    eval_origins: np.ndarray,
    H_step: int,
    d_out: int,
    d_phi: int,
    eta_ttt: float,
    lambda_forget: float,
    w_clip_norm: float,
) -> np.ndarray:
    """Strictly causal Kimi-Delta W_u readout using explicit H_step."""
    Hs = int(H_step)
    n_eval = int(eval_origins.size)
    W_eval = np.zeros((n_eval, d_out, d_phi), dtype=np.float64)
    if float(eta_ttt) <= 0.0 or n_eval == 0:
        return W_eval
    T_max = int(np.max(eval_origins))
    t_start = max(int(adapt_start_frame), 2 * Hs)
    W = np.zeros((d_out, d_phi), dtype=np.float64)
    eval_map: dict[int, list[int]] = {}
    for pos, u_val in enumerate(eval_origins):
        eval_map.setdefault(int(u_val), []).append(pos)
    forget_step = float(lambda_forget) ** (1.0 / float(Hs))
    lr_step = float(eta_ttt) / float(Hs)
    min_frame = int(origins[0])
    dmax_sq = float(w_clip_norm) ** 2
    for tau in range(t_start, T_max + 1):
        idx = tau - min_frame
        if 0 <= idx < k_feat.shape[0]:
            k_v = k_feat[idx]
            r_v = r_err[idx]
            kw = W @ k_v
            W = forget_step * (W - lr_step * np.outer(kw, k_v)) + lr_step * np.outer(r_v, k_v)
            if float(np.sum(W * W)) > dmax_sq:
                W = h6_c9.clip_spectral_norm(W, float(w_clip_norm))
        if tau in eval_map:
            W_copy = W.copy()
            for pos in eval_map[tau]:
                W_eval[pos] = W_copy
    return W_eval


def _run_c11b_branch_stream_step(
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
    kappa_prior: float,
    d_scale_alpha: float,
    op_h: Mapping[str, Any] | None = None,
    h_obs_all: np.ndarray | None = None,
    h_filt_all: np.ndarray | None = None,
    C_sh_s: np.ndarray | None = None,
    C_sh_x: np.ndarray | None = None,
    zeta: float = 0.0,
    eta_h: float = 0.0,
    bias_only: bool = False,
) -> dict[str, Any]:
    """Rate-aware fast-weight Kimi-Delta stream + W_{4:6} causal error telemetry."""
    Hs = int(H_step)
    fit_end = int(fit_cycles[1])
    adapt_start_frame = max(int(edges[fit_end]), 2 * Hs)
    T = int(x_all.shape[0])
    use_h = op_h is not None and h_filt_all is not None and abs(float(zeta)) > 0.0
    tmh = np.arange(Hs, T - Hs, dtype=np.int64)
    drv = driver_features_step(u_nom, tmh, Hs, first_frame, half_period)

    # 1-step pre-TTT residuals in s (including closed-loop C_sh_s contribution when coupled)
    s_cur = s_all[tmh]
    s_prv = s_all[tmh - Hs]
    ds = s_cur - s_prv
    with torch.no_grad():
        s_hat = s_cur + sde_hub.contract.dt * sde_hub.drift_fn(
            torch.as_tensor(s_cur, dtype=torch.float32),
            torch.as_tensor(np.column_stack((s_prv, drv)), dtype=torch.float32),
        ).cpu().numpy().astype(np.float64)
    if use_h and C_sh_s is not None:
        assert h_filt_all is not None
        h_feat = np.column_stack((h_filt_all[tmh], h_filt_all[tmh] - h_filt_all[tmh - Hs]))
        s_hat = s_hat + float(zeta) * (h_feat @ C_sh_s.T)
    r_s = np.clip(s_all[tmh + Hs] - s_hat, -c_clip_s[None, :], c_clip_s[None, :])
    ones = np.ones((tmh.size, 1), dtype=np.float64)
    if bias_only:
        k_feat = ones
    else:
        phi = np.column_stack((ones, s_cur, ds, h_filt_all[tmh])) if (use_h and h_filt_all is not None) else np.column_stack((ones, s_cur, ds))
        k_feat = phi / (np.linalg.norm(phi, axis=1, keepdims=True) + 1e-6)

    u_max = int(np.max(eval_origins)) if eval_origins.size > 0 else adapt_start_frame
    v_stop = min(u_max - 6 * Hs + 1, x_all.shape[0] - 6 * Hs)
    stream_origins = np.arange(adapt_start_frame, v_stop, dtype=np.int64) if v_stop > adapt_start_frame else np.empty(0, dtype=np.int64)
    all_roll_origins = np.concatenate((stream_origins, eval_origins)) if stream_origins.size > 0 else eval_origins

    Ws_all = _update_kimi_delta_stream_step(
        origins=tmh + Hs, k_feat=k_feat, r_err=r_s,
        adapt_start_frame=adapt_start_frame, eval_origins=all_roll_origins, H_step=Hs,
        d_out=3, d_phi=k_feat.shape[1], eta_ttt=float(eta_s),
        lambda_forget=h6_c9.LAMBDA_FORGET_TTT, w_clip_norm=h6_c9.DELTA_MAX_TTT,
    )
    Ws_stream = Ws_all[: stream_origins.size]
    Ws_eval = Ws_all[stream_origins.size :]

    Wh_eval = None
    Wh_stream = None
    if use_h and op_h is not None and h_obs_all is not None and h_filt_all is not None and float(eta_h) > 0.0:
        h_hat = (
            h_filt_all[tmh] @ op_h["A_hh"].T
            + (h_filt_all[tmh] - h_filt_all[tmh - Hs]) @ op_h["B_hh"].T
            + s_cur @ op_h["A_hs"].T
            + ds @ op_h["B_hs"].T
            + drv @ op_h["G_h"].T
            + op_h["b_h"][None, :]
        )
        r_h = np.clip(h_obs_all[tmh + Hs] - h_hat, -h6_c10.C_CLIP_H, h6_c10.C_CLIP_H)
        Wh_all = _update_kimi_delta_stream_step(
            origins=tmh + Hs, k_feat=k_feat, r_err=r_h,
            adapt_start_frame=adapt_start_frame, eval_origins=all_roll_origins, H_step=Hs,
            d_out=int(op_h["d_h"]), d_phi=k_feat.shape[1], eta_ttt=float(eta_h),
            lambda_forget=h6_c9.LAMBDA_FORGET_TTT, w_clip_norm=h6_c9.DELTA_MAX_TTT,
        )
        Wh_stream = Wh_all[: stream_origins.size]
        Wh_eval = Wh_all[stream_origins.size :]

    s0, s1 = WINDOWS["W_46"]
    if stream_origins.size > 0:
        stream_roll = rollout_c11b_macro_ode_step(
            sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
            thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=stream_origins,
            first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=alpha_pre,
            op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
            C_sh_s=C_sh_s if use_h else None, C_sh_x=C_sh_x if use_h else None, zeta=zeta if use_h else 0.0,
            W_s_arr=Ws_stream if float(eta_s) > 0.0 else None, W_h_arr=Wh_stream, use_h_in_phi=use_h,
            bias_only=bias_only,
        )
        tgt_st = np.concatenate([x_all[stream_origins + j * Hs] for j in (4, 5, 6)], axis=1)
        e_raw_st = tgt_st - stream_roll["pred_raw"][:, s0:s1]
        e_hub_st = tgt_st - stream_roll["pred_hub"][:, s0:s1]
        err_raw_sq = np.sum(e_raw_st * e_raw_st, axis=1)
        err_hub_sq = np.sum(e_hub_st * e_hub_st, axis=1)
        err_cross = np.sum(e_raw_st * e_hub_st, axis=1)
    else:
        e_raw_st = np.empty((0, 9), dtype=np.float64)
        e_hub_st = np.empty((0, 9), dtype=np.float64)
        err_raw_sq = np.empty(0, dtype=np.float64)
        err_hub_sq = np.empty(0, dtype=np.float64)
        err_cross = np.empty(0, dtype=np.float64)

    eval_roll = rollout_c11b_macro_ode_step(
        sde_raw=sde_raw, sde_hub=sde_hub, x_all=x_all, s_all=s_all, o_all=o_all,
        thr_x=thr_x, alpha_hub_scalar=alpha_hub_scalar, u_nom=u_nom, origins=eval_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=steps, alpha_blend=alpha_pre,
        op_h=op_h if use_h else None, h_filt_all=h_filt_all if use_h else None,
        C_sh_s=C_sh_s if use_h else None, C_sh_x=C_sh_x if use_h else None, zeta=zeta if use_h else 0.0,
        W_s_arr=Ws_eval if float(eta_s) > 0.0 else None, W_h_arr=Wh_eval, use_h_in_phi=use_h,
        bias_only=bias_only,
    )
    return {
        "pred_raw": eval_roll["pred_raw"],
        "pred_hub": eval_roll["pred_hub"],
        "Ws_eval": Ws_eval,
        "Wh_eval": Wh_eval,
        "stream_context": {
            "stream_origins": stream_origins,
            "e_raw_stream": e_raw_st,
            "e_hub_stream": e_hub_st,
            "err_raw_sq": err_raw_sq,
            "err_hub_sq": err_hub_sq,
            "err_cross": err_cross,
        },
    }


def _compute_dual_gate_surprise_step(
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
) -> dict[str, Any]:
    """Dual gate (alpha_u, w_zeta_u) using TAU_GATE=2.0, SURP_THRESH=0.25, and explicit H_step."""
    sc3, scz = res_3d["stream_context"], res_z["stream_context"]
    st_orig = sc3["stream_origins"]

    alpha_3d_eval = compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=st_orig,
        err_a_sq=sc3["err_raw_sq"], err_b_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
        d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_prior, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
    )
    blend_3d_eval = (1.0 - alpha_3d_eval[:, None]) * res_3d["pred_raw"] + alpha_3d_eval[:, None] * res_3d["pred_hub"]

    alpha_z_eval = compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=scz["stream_origins"],
        err_a_sq=scz["err_raw_sq"], err_b_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
        d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_prior, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
    )
    blend_z_eval = (1.0 - alpha_z_eval[:, None]) * res_z["pred_raw"] + alpha_z_eval[:, None] * res_z["pred_hub"]

    if st_orig.size > 0:
        alpha_3d_st = compute_surprise_adaptive_gate_step(
            eval_origins=st_orig, stream_origins=st_orig,
            err_a_sq=sc3["err_raw_sq"], err_b_sq=sc3["err_hub_sq"], err_cross=sc3["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
            kappa_prior=kappa_prior, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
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
        alpha_z_st = compute_surprise_adaptive_gate_step(
            eval_origins=st_orig, stream_origins=scz["stream_origins"],
            err_a_sq=scz["err_raw_sq"], err_b_sq=scz["err_hub_sq"], err_cross=scz["err_cross"],
            d_scale=d_scale_alpha, prior_weight_val=alpha_pre, cycle_frames=cycle_frames, H_step=H_step,
            kappa_prior=kappa_prior, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
        )
        e_z = (1.0 - alpha_z_st[:, None]) * scz["e_raw_stream"] + alpha_z_st[:, None] * scz["e_hub_stream"]
        err_3d_sq = np.sum(e_3d * e_3d, axis=1)
        err_z_sq = np.sum(e_z * e_z, axis=1)
        err_cross_z = np.sum(e_3d * e_z, axis=1)
    else:
        err_3d_sq = np.empty(0, dtype=np.float64)
        err_z_sq = np.empty(0, dtype=np.float64)
        err_cross_z = np.empty(0, dtype=np.float64)

    w_zeta_u = compute_surprise_adaptive_gate_step(
        eval_origins=eval_origins, stream_origins=st_orig,
        err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
        d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_zeta, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
    )
    pred_blend = (1.0 - w_zeta_u[:, None]) * blend_3d_eval + w_zeta_u[:, None] * blend_z_eval

    if st_orig.size > 0:
        w_zeta_st = compute_surprise_adaptive_gate_step(
            eval_origins=st_orig, stream_origins=st_orig,
            err_a_sq=err_3d_sq, err_b_sq=err_z_sq, err_cross=err_cross_z,
            d_scale=d_scale_zeta, prior_weight_val=1.0, cycle_frames=cycle_frames, H_step=H_step,
            kappa_prior=kappa_zeta, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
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


def _apply_selfval_beta_gate_step(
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
        d_scale=float(d_scale_beta_floor), prior_weight_val=BETA_PRIOR_WEIGHT_C11B, cycle_frames=cycle_frames, H_step=H_step,
        kappa_prior=kappa_beta, gamma_surp=gamma_surp, tau_gate_cycles=TAU_GATE_C11B, surp_thresh=SURP_THRESH_C11B,
        d_scale_stream=d_scale_stream, scale_floor=float(d_scale_beta_floor),
    )
    pred_final = (1.0 - beta_u[:, None]) * dual_noW["pred_blend"] + beta_u[:, None] * dual_withW["pred_blend"]
    return {"pred_blend": pred_final, "beta_ttt_u": beta_u}


def run_c11b_surprise_selfval_ttt_step(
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
    op_h: Mapping[str, Any],
    h_obs_all: np.ndarray,
    h_filt_all: np.ndarray,
    C_sh_s: np.ndarray,
    C_sh_x: np.ndarray,
    zeta_pre: float,
) -> dict[str, Any]:
    """Run C11b Arm3 (HighCap Surprise Gate, W=0) and Arm4 (Self-Validated Full-State KimiTTT)."""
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

    dual_noW = _compute_dual_gate_surprise_step(
        res_3d=res_3d_noW, res_z=res_z_noW, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta, alpha_pre=alpha_pre, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp, kappa_zeta=kappa_zeta,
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

    dual_withW = _compute_dual_gate_surprise_step(
        res_3d=res_3d_W, res_z=res_z_W, eval_origins=eval_origins,
        d_scale_alpha=d_scale_alpha, d_scale_zeta=d_scale_zeta, alpha_pre=alpha_pre, zeta_pre=zeta_pre,
        cycle_frames=cycle_frames, H_step=H_step, kappa_prior=kappa_prior, gamma_surp=gamma_surp, kappa_zeta=kappa_zeta,
    )
    st_orig = res_3d_noW["stream_context"]["stream_origins"]
    arm4_gated = _apply_selfval_beta_gate_step(
        dual_noW=dual_noW, dual_withW=dual_withW, stream_origins=st_orig, eval_origins=eval_origins,
        cycle_frames=cycle_frames, H_step=H_step, kappa_beta=kappa_beta, gamma_surp=gamma_surp,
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
# 3. Backbone Fitters (Inner-Only & Full-From-Scratch) at Explicit H_step
# --------------------------------------------------------------------------------------
def _extract_k1_generic_affine_step(
    model: h6_core.b1_core.ConditionalGMM,
    d: int,
    H_step: int,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Rate-aware K=1 Gaussian affine parameter extraction matching h6_slow when H_step=29."""
    if int(H_step) == h6_core.H:
        return h6_slow.extract_k1_generic_affine(model, d, temperature)
    expected_in = 2 * d + int(H_step) + 8
    if model.components != 1 or model.input_dimension != expected_in or model.output_dimension != d:
        raise h6_core.H6Failure(
            f"generic K=1 model shape mismatch: expected ({expected_in}->{d}), got ({model.input_dimension}->{model.output_dimension})",
            "model_contract_error",
        )
    joint_mean = np.asarray(model.joint_means[0], dtype=np.float64)
    joint_cov = np.asarray(model.joint_covariances[0], dtype=np.float64)
    mu_x, mu_z = joint_mean[:expected_in], joint_mean[expected_in:]
    sigma_xx = h6_core.b1_core._require_spd(joint_cov[:expected_in, :expected_in], "generic sigma_xx")
    lower_x = np.linalg.cholesky(sigma_xx)
    sigma_xz = joint_cov[:expected_in, expected_in:]
    sigma_zz = joint_cov[expected_in:, expected_in:]
    h_mat = h6_core.b1_core._chol_solve(lower_x, sigma_xz).T

    input_scale = np.asarray(model.input_scaler.scale, dtype=np.float64)
    input_mean = np.asarray(model.input_scaler.mean, dtype=np.float64)
    beta_raw = h_mat / input_scale[None, :]
    b_d = mu_z - h_mat @ (mu_x + input_mean / input_scale)
    A_d = beta_raw[:, :d].copy()
    B_d = beta_raw[:, d : 2 * d].copy()
    G_d = beta_raw[:, 2 * d :].copy()
    cond_cov = h6_core.b1_core._require_spd(sigma_zz - sigma_xz.T @ h6_core.b1_core._chol_solve(lower_x, sigma_xz), "generic cond_cov")
    Q_d = h6_core.b1_core._require_spd(float(temperature) * cond_cov, "generic scaled Q_d")
    F_d = np.block([[A_d, B_d], [np.eye(d, dtype=np.float64), np.zeros((d, d), dtype=np.float64)]])
    rho_d = float(np.max(np.abs(np.linalg.eigvals(F_d))))
    return A_d, B_d, G_d, b_d, Q_d, rho_d


def _fit_sde_pair_on_slice(
    *,
    y: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    fit_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    cycle_frames: int,
    H_step: int,
    min_origin: int,
    eta_raw: float,
    lam_nl_raw: float,
    eta_hub: float,
    lam_nl_hub: float,
) -> dict[str, Any]:
    """Fit PCA chart, causal Huber decomposition, raw ControlledSDE, and hub ControlledSDE on fit_rng."""
    Hs = int(H_step)
    fit_sl = slice(int(edges[int(fit_rng[0])]), int(edges[int(fit_rng[1])]))
    chart = h6_core.b1_core.PCAChart.fit(y[fit_sl])
    csf = h6_c9.extract_causal_slow_fast_perp(y, chart, fit_sl, cycle_frames)
    x_arr, s_arr = csf["x"], csf["s"]

    orig1, _, w1 = h6_c2.enumerate_guarded_origins(edges, fit_rng, future_offset=2 * Hs, min_origin=min_origin)
    drv1 = driver_features_step(u_nom, orig1, Hs, first_frame, half_period)
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0, "state_dim": 3,
    }

    def _fit_one(state_arr: np.ndarray, eta: float, lam_nl: float) -> tuple[h6_c4.ControlledSDE, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        inp = np.column_stack((state_arr[orig1], state_arr[orig1 - Hs], drv1))
        mdl = h6_core.b1_core.fit_conditional_gmm(inp, state_arr[orig1 + Hs], w1, components=1, eta=float(eta))
        A_m, B_m, G_m, b_m, Q_m, _ = _extract_k1_generic_affine_step(mdl, 3, Hs, 1.0)
        mu_m = b_m[None, :] + state_arr[orig1] @ A_m.T + state_arr[orig1 - Hs] @ B_m.T + drv1 @ G_m.T
        rbf_m = h6_c4.fit_zero_mean_bounded_rbf(inp, w1, state_arr[orig1 + Hs] - mu_m, float(lam_nl))
        sde_m, _ = h6_c4.build_macro_controlled_sde(
            A_lin=A_m, B_lin=B_m, G_lin=G_m, b_lin=b_m,
            rbf_model=rbf_m, diff_model=diff_none, Q_1step=Q_m, dt=1.0, kappa=1.0,
        )
        return sde_m, A_m, B_m, G_m, b_m, Q_m

    sde_raw, A_raw, B_raw, G_raw, b_raw, Q_raw = _fit_one(x_arr, eta_raw, lam_nl_raw)
    sde_hub, A_hub, B_hub, G_hub, b_hub, Q_hub = _fit_one(s_arr, eta_hub, lam_nl_hub)
    return {
        "chart": chart,
        "csf": csf,
        "sde_raw": sde_raw,
        "sde_hub": sde_hub,
        "raw_ABGbQ": (A_raw, B_raw, G_raw, b_raw, Q_raw),
        "hub_ABGbQ": (A_hub, B_hub, G_hub, b_hub, Q_hub),
    }


def _select_var_eta_and_nl_inner(
    *,
    state_arr: np.ndarray,
    u_nom: np.ndarray,
    edges: np.ndarray,
    in_fit_rng: Sequence[int],
    in_cal_rng: Sequence[int],
    in_val_rng: Sequence[int],
    first_frame: float,
    half_period: float,
    H_step: int,
    min_origin: int,
) -> tuple[float, float]:
    """Select 1-step Gaussian VAR2 eta (NLL) and zero-DC RBF lam_nl (W_{4:6} MSE) strictly on inner."""
    Hs = int(H_step)
    io1, _, iw1 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=2 * Hs, min_origin=min_origin)
    ic1, icc1, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=2 * Hs, min_origin=min_origin)
    iv1, ivc1, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=2 * Hs, min_origin=min_origin)
    iv6, ivc6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=6 * Hs, min_origin=min_origin)

    drv_f = driver_features_step(u_nom, io1, Hs, first_frame, half_period)
    drv_c = driver_features_step(u_nom, ic1, Hs, first_frame, half_period)
    drv_v = driver_features_step(u_nom, iv1, Hs, first_frame, half_period)
    inp_f = np.column_stack((state_arr[io1], state_arr[io1 - Hs], drv_f))
    inp_c = np.column_stack((state_arr[ic1], state_arr[ic1 - Hs], drv_c))
    inp_v = np.column_stack((state_arr[iv1], state_arr[iv1 - Hs], drv_v))

    best_eta: tuple[float, float, dict[str, Any]] | None = None
    for eta in h6_core.b1_core.ETA_GRID:
        try:
            m_var = h6_core.b1_core.fit_conditional_gmm(inp_f, state_arr[io1 + Hs], iw1, components=1, eta=float(eta))
            t_c, _ = h6_ton._select_temp_3d(m_var, inp_c, state_arr[ic1 + Hs], icc1, in_cal_rng)
            v_nll = float(h6_core.b1_pipeline._cycle_equal_mean(-m_var.logpdf(inp_v, state_arr[iv1 + Hs], t_c), ivc1, in_val_rng))
            cand = (v_nll, -float(eta))
            if best_eta is None or cand < best_eta[:2]:
                A_v, B_v, G_v, b_v, _, _ = _extract_k1_generic_affine_step(m_var, 3, Hs, 1.0)
                best_eta = (v_nll, -float(eta), {"eta": float(eta), "A": A_v, "B": B_v, "G": G_v, "b": b_v})
        except h6_core.b1_core.NumericalFailure:
            continue
    assert best_eta is not None
    vc = best_eta[2]

    mu1 = vc["b"][None, :] + state_arr[io1] @ vc["A"].T + state_arr[io1 - Hs] @ vc["B"].T + drv_f @ vc["G"].T
    res1 = state_arr[io1 + Hs] - mu1
    drv_iv_steps = np.stack([driver_features_step(u_nom, iv6 + j * Hs, Hs, first_frame, half_period) for j in range(6)], axis=0)
    tgt_v_w46 = np.concatenate([state_arr[iv6 + j * Hs] for j in (4, 5, 6)], axis=1)

    best_nl: tuple[float, int, float] | None = None
    sel_lam_nl = math.inf
    for lam_nl in h6_c4.NL_LAMBDA_GRID:
        rbf_c = h6_c4.fit_zero_mean_bounded_rbf(inp_f, iw1, res1, float(lam_nl))
        cur, prv = state_arr[iv6].copy(), state_arr[iv6 - Hs].copy()
        p6 = np.empty((iv6.size, 18), dtype=np.float64)
        for j in range(6):
            dj = drv_iv_steps[j]
            nxt = vc["b"][None, :] + cur @ vc["A"].T + prv @ vc["B"].T + dj @ vc["G"].T + h6_c4.eval_bounded_rbf_np(rbf_c, np.column_stack((cur, prv, dj)))
            p6[:, 3 * j : 3 * (j + 1)] = nxt
            prv, cur = cur, nxt
        mse_v = h6_c4._cycle_equal_mse(tgt_v_w46, p6[:, 9:18], ivc6, in_val_rng)
        cnd = (mse_v, 1 if np.isinf(float(lam_nl)) else 0, -float(lam_nl) if np.isfinite(float(lam_nl)) else 0.0)
        if best_nl is None or cnd < best_nl:
            best_nl = cnd
            sel_lam_nl = float(lam_nl)
    return float(vc["eta"]), float(sel_lam_nl)


def _fit_from_scratch_backbones_and_refs(
    *,
    rec: Mapping[str, Any],
    fold_spec: Mapping[str, Any],
    H_step: int,
) -> dict[str, Any]:
    """Fit full C4+C5+C6 backbones and VAR2 / fullY_lagY references strictly without test exposure."""
    Hs = int(H_step)
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + Hs

    in_fit_rng = list(fold_spec["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])
    fin_tst_rng = list(fold_spec["final"]["test_cycles"])

    in_sl = slice(int(edges[int(in_fit_rng[0])]), int(edges[int(in_fit_rng[1])]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_sl])
    csf_in = h6_c9.extract_causal_slow_fast_perp(y, chart_in, in_sl, cycle_frames)

    eta_raw, lam_nl_raw = _select_var_eta_and_nl_inner(
        state_arr=csf_in["x"], u_nom=u_nom, edges=edges,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, H_step=Hs, min_origin=min_origin,
    )
    eta_hub, lam_nl_hub = _select_var_eta_and_nl_inner(
        state_arr=csf_in["s"], u_nom=u_nom, edges=edges,
        in_fit_rng=in_fit_rng, in_cal_rng=in_cal_rng, in_val_rng=in_val_rng,
        first_frame=first_frame, half_period=half_period, H_step=Hs, min_origin=min_origin,
    )

    in_b = _fit_sde_pair_on_slice(
        y=y, u_nom=u_nom, edges=edges, fit_rng=in_fit_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        H_step=Hs, min_origin=min_origin,
        eta_raw=eta_raw, lam_nl_raw=lam_nl_raw, eta_hub=eta_hub, lam_nl_hub=lam_nl_hub,
    )
    fin_b = _fit_sde_pair_on_slice(
        y=y, u_nom=u_nom, edges=edges, fit_rng=fin_fit_rng,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames,
        H_step=Hs, min_origin=min_origin,
        eta_raw=eta_raw, lam_nl_raw=lam_nl_raw, eta_hub=eta_hub, lam_nl_hub=lam_nl_hub,
    )

    # Final alpha_3d selected strictly on fin_cal_rng (exact C6 protocol)
    fc6, fcc6, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=6 * Hs, min_origin=min_origin)
    x_fin, s_fin, o_fin = fin_b["csf"]["x"], fin_b["csf"]["s"], fin_b["csf"]["o"]
    huber_fin = fin_b["csf"]["huber_x"]
    tgt_fin_cal = np.concatenate([x_fin[fc6 + j * Hs] for j in (4, 5, 6)], axis=1)
    cal_roll_fin = rollout_c11b_macro_ode_step(
        sde_raw=fin_b["sde_raw"], sde_hub=fin_b["sde_hub"], x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], alpha_hub_scalar=huber_fin["alpha"], u_nom=u_nom, origins=fc6,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=6, alpha_blend=0.0,
    )
    s0, s1 = WINDOWS["W_46"]
    best_al_fin = (1e18, 0.0)
    for al_cand in h6_c6.GATE_ALPHA_GRID:
        pred_al = (1.0 - float(al_cand)) * cal_roll_fin["pred_raw"][:, s0:s1] + float(al_cand) * cal_roll_fin["pred_hub"][:, s0:s1]
        m_cal = h6_c4._cycle_equal_mse(tgt_fin_cal, pred_al, fcc6, fin_cal_rng)
        if m_cal < best_al_fin[0] - 1e-12:
            best_al_fin = (m_cal, float(al_cand))
    alpha_3d = float(best_al_fin[1])

    # Common test origins & strong references on test
    test_origins, test_cids, _ = enumerate_common_8h_origins_step(edges, fin_tst_rng, Hs)

    # Ref 1: VAR2_raw_3D (linear VAR2 in x) + Ref 2: C5_VAR2_h29_orig (linear VAR2 in s + OU(o))
    orig_fin1, _, w_fin1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * Hs, min_origin=min_origin)
    diff_none = {
        "lam_diff": math.inf, "phi_mean": np.zeros(1), "phi_scale": np.ones(1),
        "w_diff": np.zeros(1), "log_bound": math.log(2.0), "log_norm_shift": 0.0, "state_dim": 3,
    }
    drv_fin1 = driver_features_step(u_nom, orig_fin1, Hs, first_frame, half_period)
    rbf_none = h6_c4.fit_zero_mean_bounded_rbf(np.column_stack((x_fin[orig_fin1], x_fin[orig_fin1 - Hs], drv_fin1)), w_fin1, np.zeros((orig_fin1.size, 3)), math.inf)

    A_r, B_r, G_r, b_r, Q_r = fin_b["raw_ABGbQ"]
    sde_var_raw, _ = h6_c4.build_macro_controlled_sde(A_lin=A_r, B_lin=B_r, G_lin=G_r, b_lin=b_r, rbf_model=rbf_none, diff_model=diff_none, Q_1step=Q_r, dt=1.0, kappa=1.0)
    pred_var_raw = rollout_macro_sde_det_step(
        sde=sde_var_raw, state_all=x_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, eval_dim=3,
    )

    A_h, B_h, G_h, b_h, Q_h = fin_b["hub_ABGbQ"]
    sde_var_hub, _ = h6_c4.build_macro_controlled_sde(A_lin=A_h, B_lin=B_h, G_lin=G_h, b_lin=b_h, rbf_model=rbf_none, diff_model=diff_none, Q_1step=Q_h, dt=1.0, kappa=1.0)
    pred_s_var = rollout_macro_sde_det_step(
        sde=sde_var_hub, state_all=s_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, H_step=Hs, steps=h6_late.STRESS_STEPS, eval_dim=3,
    )
    pred_o_coupled = predict_coupled_huber_paths_step(
        o0=o_fin[test_origins], s0=s_fin[test_origins], s_traj=pred_s_var,
        thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_late.STRESS_STEPS, H_step=Hs,
    )
    pred_var_huber_rec = pred_s_var + pred_o_coupled

    # Ref 3: Arm4_fullY_lagY_Ridge (direct W_46 reference)
    def _direct_w46_stage(x_arr: np.ndarray, ranges: Sequence[Sequence[int]]) -> dict[str, Any]:
        pcs = [h6_c2.enumerate_guarded_origins(edges, cr, future_offset=6 * Hs, min_origin=2 * Hs) for cr in ranges]
        orig = np.concatenate([p[0] for p in pcs])
        cids = np.concatenate([p[1] for p in pcs])
        cnts = [int(p[0].size) for p in pcs]
        offs = np.cumsum([0] + cnts)
        sls = [slice(int(offs[i]), int(offs[i + 1])) for i in range(len(cnts))]
        dp6 = build_driver_path6_step(u_nom, orig, first_frame, half_period, Hs)
        tgt_w46 = np.concatenate([x_arr[orig + j * Hs] for j in (4, 5, 6)], axis=1)
        return {"cycle_ids": cids, "slices": sls, "target": tgt_w46, "X": np.column_stack((y[orig], y[orig - Hs], dp6))}

    st_in = _direct_w46_stage(in_b["csf"]["x"], (in_fit_rng, in_cal_rng, in_val_rng))
    st_fin = _direct_w46_stage(x_fin, (fin_fit_rng, fin_cal_rng))
    in_fsl, in_csl, in_vsl = st_in["slices"]
    w_in_d = h6_core.b1_pipeline.cycle_balanced_weights(st_in["cycle_ids"][in_fsl], in_fit_rng)
    best_r: tuple[tuple[float, float], float] | None = None
    for reg in h6_dir.RIDGE_LAMBDA_GRID:
        try:
            m_d = h6_core.b1_core.fit_gaussian_ridge(st_in["X"][in_fsl], st_in["target"][in_fsl], w_in_d, float(reg))
            t_in, _ = h6_slow._select_temp_cov(st_in["target"][in_csl], m_d.predict(st_in["X"][in_csl]), m_d.covariance, st_in["cycle_ids"][in_csl], in_cal_rng, "fullY_in_T")
            v_nll = float(h6_core.b1_pipeline._cycle_equal_mean(-m_d.logpdf(st_in["X"][in_vsl], st_in["target"][in_vsl], t_in), st_in["cycle_ids"][in_vsl], in_val_rng))
            cand_r = (v_nll, -float(reg))
            if best_r is None or cand_r < best_r[0]:
                best_r = (cand_r, float(reg))
        except h6_core.b1_core.NumericalFailure:
            continue
    assert best_r is not None
    fin_fsl, fin_csl = st_fin["slices"]
    w_fin_d = h6_core.b1_pipeline.cycle_balanced_weights(st_fin["cycle_ids"][fin_fsl], fin_fit_rng)
    m_fy = h6_core.b1_core.fit_gaussian_ridge(st_fin["X"][fin_fsl], st_fin["target"][fin_fsl], w_fin_d, best_r[1])
    dp6_tst = build_driver_path6_step(u_nom, test_origins, first_frame, half_period, Hs)
    pred_fy_w46 = m_fy.predict(np.column_stack((y[test_origins], y[test_origins - Hs], dp6_tst)))

    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * Hs] for j in range(h6_late.STRESS_STEPS)], axis=1)
    # Build padded 24-column tensor for fullY (W_46 is [9:18])
    pred_fy_24 = np.zeros_like(tgt_x_24)
    pred_fy_24[:, s0:s1] = pred_fy_w46

    refs = {
        "Ref_VAR2_raw_3D": h6_c8.score_deterministic_windows(pred_24=pred_var_raw, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C5_VAR2_h29_orig": h6_c8.score_deterministic_windows(pred_24=pred_var_huber_rec, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "Arm4_fullY_lagY_Ridge": {"W_46": h6_c8.score_deterministic_windows(pred_24=pred_fy_24, tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng)["W_46"]},
    }

    return {
        "in_b": in_b,
        "fin_b": fin_b,
        "alpha_3d": alpha_3d,
        "test_origins": test_origins,
        "test_cids": test_cids,
        "refs": refs,
        "backbone_cfg": {
            "eta_raw": eta_raw,
            "lam_nl_raw": lam_nl_raw if math.isfinite(lam_nl_raw) else "inf",
            "eta_hub": eta_hub,
            "lam_nl_hub": lam_nl_hub if math.isfinite(lam_nl_hub) else "inf",
            "fullY_lam": best_r[1],
        },
    }


# --------------------------------------------------------------------------------------
# 4. Inner Selection & Shared Task Evaluator
# --------------------------------------------------------------------------------------
def select_c11b_inner_hyperparams(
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
    """Select (c_sh_mode, lam_sh, zeta_pre), high-cap surprise dual gate, and zero-prior beta TTT strictly on inner."""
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

    # Out-of-fit alpha anchor computed strictly on in_cal (faithful cal -> val shift simulation)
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
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin,
    )
    op_h_in, h_obs_in, h_filt_in = z_fit_in["op_h"], z_fit_in["h_obs_all"], z_fit_in["h_filt_all"]
    c_sh_modes = z_fit_in["c_sh_by_mode"]

    best_selfz: tuple[tuple[float, float, int, float], dict[str, Any]] | None = None
    for m_idx, mode in enumerate(C_SH_MODES_C11B):
        c_map = c_sh_modes[mode]
        for lam_sh in LAM_SH_GRID_C11B:
            C_s, C_x = c_map[float(lam_sh)]["C_sh_s"], c_map[float(lam_sh)]["C_sh_x"]
            for zeta in ZETA_GRID_C11B:
                if float(zeta) == 0.0 and (m_idx > 0 or lam_sh != LAM_SH_GRID_C11B[-1]):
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

    # 2) Precompute streams and select Arm3 surprise dual gate (with kappa_prior=16.0 restored!)
    cache_3d = {
        float(es): _run_c11b_branch_stream_step(
            sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
            thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
            u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
            first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
            steps=6, eta_s=float(es), kappa_prior=KAPPA_PRIOR_GRID_C11B[0], d_scale_alpha=d_scale_alpha_in,
        )
        for es in ETA_S_GRID_C11B
    }
    cache_z: dict[tuple[float, float], dict[str, Any]] = {}
    for eh in ETA_H_GRID_C11B:
        for es in ETA_S_GRID_C11B:
            if abs(zeta_pre) <= 0.0:
                cache_z[(float(es), float(eh))] = cache_3d[float(es)]
            else:
                cache_z[(float(es), float(eh))] = _run_c11b_branch_stream_step(
                    sde_raw=sde_raw_in, sde_hub=sde_hub_in, x_all=x_in, s_all=s_in, o_all=o_in,
                    thr_x=huber_x_in["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_x_in["alpha"], alpha_pre=alpha_in_cal,
                    u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, eval_origins=iv6,
                    first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
                    steps=6, eta_s=float(es), kappa_prior=KAPPA_PRIOR_GRID_C11B[0], d_scale_alpha=d_scale_alpha_in,
                    op_h=op_h_in, h_obs_all=h_obs_in, h_filt_all=h_filt_in,
                    C_sh_s=C_s_sel, C_sh_x=C_x_sel, zeta=zeta_pre, eta_h=float(eh),
                )

    r3_0, rz_0 = cache_3d[0.0], cache_z[(0.0, 0.0)]
    best_a3: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    kz_opts = KAPPA_ZETA_GRID_C11B if abs(zeta_pre) > 0.0 else (KAPPA_ZETA_GRID_C11B[-1],)
    for kp in KAPPA_PRIOR_GRID_C11B:
        for gs in GAMMA_SURP_GRID_C11B:
            for kz in kz_opts:
                d_cand = _compute_dual_gate_surprise_step(
                    res_3d=r3_0, res_z=rz_0, eval_origins=iv6,
                    d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                    alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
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

    # 3) Select Arm4 (eta_s, eta_h, kappa_beta) on in_val with zero-prior beta gating
    stream_orig_in = r3_0["stream_context"]["stream_origins"]
    best_a4: tuple[tuple[float, float, float, float], dict[str, Any]] | None = None
    for es in ETA_S_GRID_C11B:
        for eh in (ETA_H_GRID_C11B if abs(zeta_pre) > 0.0 else (0.0,)):
            if float(es) == 0.0 and float(eh) == 0.0:
                mv0 = float(sel_a3["val_mse"])
                k0 = (mv0, -KAPPA_BETA_GRID_C11B[-1], 0.0, 0.0)
                if best_a4 is None or k0 < (best_a4[0][0] - 1e-12, best_a4[0][1], best_a4[0][2], best_a4[0][3]):
                    best_a4 = (k0, {"eta_s": 0.0, "eta_h": 0.0, "kappa_beta": float(KAPPA_BETA_GRID_C11B[-1]), "val_mse": mv0})
                continue
            r3_w, rz_w = cache_3d[float(es)], cache_z[(float(es), float(eh))]
            dual_w = _compute_dual_gate_surprise_step(
                res_3d=r3_w, res_z=rz_w, eval_origins=iv6,
                d_scale_alpha=d_scale_alpha_in, d_scale_zeta=d_scale_zeta_in,
                alpha_pre=alpha_in_cal, zeta_pre=zeta_pre, cycle_frames=cycle_frames, H_step=Hs,
                kappa_prior=kp_sel, gamma_surp=gs_sel, kappa_zeta=kz_sel,
            )
            for kb in KAPPA_BETA_GRID_C11B:
                g4 = _apply_selfval_beta_gate_step(
                    dual_noW=dual_noW_sel, dual_withW=dual_w, stream_origins=stream_orig_in, eval_origins=iv6,
                    cycle_frames=cycle_frames, H_step=Hs, kappa_beta=float(kb), gamma_surp=gs_sel,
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


def _evaluate_c11b_from_prepared_backbones(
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
    fin_tst_rng: Sequence[int],
    alpha_3d: float,
    test_origins: np.ndarray,
    test_cids: np.ndarray,
    refs: Mapping[str, Any],
    H_step: int,
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared C11b final evaluation for both benchmark (--stage c11b) and blind (--stage blind)."""
    Hs = int(H_step)
    y, u_nom, edges = rec["y"], rec["u_nom"], np.asarray(rec["edges"], dtype=np.int64)
    first_frame, half_period = float(rec["first_frame"]), float(rec["half_period"])
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + Hs

    inner_sel = select_c11b_inner_hyperparams(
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
        cycle_frames=cycle_frames, H_step=Hs, min_origin=min_origin,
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
    roll_ttt = run_c11b_surprise_selfval_ttt_step(
        sde_raw=sde_raw_k1, sde_hub=sde_hub_k1, x_all=x_fin, s_all=s_fin, o_all=o_fin,
        thr_x=huber_fin["thr"], c_clip_s=c_clip_s, alpha_hub_scalar=huber_fin["alpha"], alpha_pre=alpha_3d,
        u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, eval_origins=test_origins,
        first_frame=first_frame, half_period=half_period, cycle_frames=cycle_frames, H_step=Hs,
        steps=h6_late.STRESS_STEPS, eta_s=a4_cfg["eta_s"], eta_h=a4_cfg["eta_h"],
        kappa_prior=a3_cfg["kappa_prior"], gamma_surp=a3_cfg["gamma_surp"],
        kappa_zeta=a3_cfg["kappa_zeta"], kappa_beta=a4_cfg["kappa_beta"],
        d_scale_alpha=d_scale_alpha_fin, d_scale_zeta=d_scale_zeta_fin,
        op_h=z_op_fin["op_h"], h_obs_all=z_op_fin["h_obs_all"], h_filt_all=z_op_fin["h_filt_all"],
        C_sh_s=C_sh_s_sel, C_sh_x=C_sh_x_sel, zeta_pre=zeta_pre,
    )

    arms = {
        "C11b_Arm1_3D_Frozen": h6_c8.score_deterministic_windows(pred_24=roll_arm1["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C11b_Arm2_AntiOverfitCL_SelfZ_Frozen": h6_c8.score_deterministic_windows(pred_24=roll_arm2["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C11b_Arm3_SurpriseGate_HighCap": h6_c8.score_deterministic_windows(pred_24=roll_ttt["arm3"]["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
        "C11b_Arm4_Full_Surprise_SelfVal_KimiTTT": h6_c8.score_deterministic_windows(pred_24=roll_ttt["arm4"]["pred_blend"], tgt_24=tgt_x_24, cids=test_cids, cycle_range=fin_tst_rng),
    }

    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    contrasts: dict[str, Any] = {"W_46": {}, "W_68": {}}
    for w in ("W_46", "W_68"):
        a1_w = arms["C11b_Arm1_3D_Frozen"][w]
        for aname in ARM_ORDER_C11B[1:]:
            contrasts[w][f"{aname}__minus__C11b_Arm1_3D_Frozen"] = h6_c8._paired_det_diff(arms[aname][w], a1_w, cycle_keys)
        for rname, rval in refs.items():
            if w in rval:
                for aname in ARM_ORDER_C11B:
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


def _summarize_c11b_units(tasks: Mapping[str, Any], unit_key: str = "record_id") -> dict[str, Any]:
    """Summarize task outcomes grouped strictly by unit_key ('record_id' or 'animal_id'), never pooling cohorts."""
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
            for aname in ARM_ORDER_C11B:
                row[f"{aname}_SE"] = float(np.mean([tasks[k]["arms"][aname][win]["cycle_equal_summary"]["trace_S_E"] for k in klist]))
            for aname in ARM_ORDER_C11B[1:]:
                row[f"{aname}_minus_Arm1_SE"] = float(np.mean([tasks[k]["contrasts"][win][f"{aname}__minus__C11b_Arm1_3D_Frozen"]["cycle_equal_delta_trace_S_E"] for k in klist]))
            for ref_name in ("C10_Arm2", "C10_Arm4", "C11_Arm4", "C9_Arm3", "C5_VAR2_h29_orig", "Ref_VAR2_raw_3D", "Arm4_fullY_lagY_Ridge"):
                ck = f"C11b_Arm4_Full_Surprise_SelfVal_KimiTTT__minus__{ref_name}"
                if all(ck in tasks[k]["contrasts"][win] for k in klist):
                    row[f"C11b_Arm4_minus_{ref_name}_SE"] = float(np.mean([tasks[k]["contrasts"][win][ck]["cycle_equal_delta_trace_S_E"] for k in klist]))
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
# 5. Stage 1: C11b on Benchmark Cohort (2, 4, 5, 6, 7)
# --------------------------------------------------------------------------------------
def run_stage_c11b(output_path: Path = DEFAULT_C11B_RESULTS) -> dict[str, Any]:
    prev_results = h6_core.strict_json_load(h6_c2.DEFAULT_REPLICATION_RESULTS)
    c4_results = h6_core.strict_json_load(h6_c4.DEFAULT_C4_RESULTS)
    c5_results = h6_core.strict_json_load(h6_c5.DEFAULT_C5_RESULTS)
    c6_results = h6_core.strict_json_load(h6_c6.DEFAULT_C6_RESULTS)
    c8_results = h6_core.strict_json_load(h6_c8.DEFAULT_C8_RESULTS)
    c9_results = h6_core.strict_json_load(h6_c9.DEFAULT_C9_RESULTS)
    c10_results = h6_core.strict_json_load(h6_c10.DEFAULT_C10_RESULTS)
    c11_results = h6_core.strict_json_load(h6_c11.DEFAULT_C11_RESULTS)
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
            print(f"[H6-C11b] Running {key}...", flush=True)
            prev_t, c4_t, c5_t, c6_t = prev_results["tasks"][key], c4_results["tasks"][key], c5_results["tasks"][key], c6_results["tasks"][key]
            with np.load(h6_core.ROOT / c4_t["operator_archive"]["path"], allow_pickle=False) as z4f:
                z4 = {k: z4f[k] for k in z4f.files}
            with np.load(h6_core.ROOT / c5_t["operator_archive"]["path"], allow_pickle=False) as z5f:
                z5 = {k: z5f[k] for k in z5f.files}

            fs = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
            in_fit, in_cal, in_val = list(fs["inner"]["fit_cycles"]), list(fs["inner"]["calibration_cycles"]), list(fs["inner"]["validation_cycles"])
            fin_fit, fin_tst = list(fs["final"]["fit_cycles"]), list(prev_t["test_cycles"])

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
                "C10_Arm2": c10_results["tasks"][key]["arms"]["C10_Arm2_ClosedLoop_SelfZ_Frozen"],
                "C10_Arm4": c10_results["tasks"][key]["arms"]["C10_Arm4_FullZ_DualGate_KimiTTT"],
                "C11_Arm4": c11_results["tasks"][key]["arms"]["C11_Arm4_Full_Surprise_SelfVal_KimiTTT"],
                "C9_Arm3": c9_results["tasks"][key]["arms"]["C9_Arm3_3D_KimiTTT"],
                "C5_VAR2_h29_orig": c9_results["tasks"][key]["strong_references"]["C5_VAR2_h29_orig"],
                "Arm4_fullY_lagY_Ridge": c9_results["tasks"][key]["strong_references"]["Arm4_fullY_lagY_Ridge"],
            }
            role = "exploratory_replication" if rid in h6_late.REPLICATION_RECORDS else "reference_baseline"
            t_res = _evaluate_c11b_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=role, in_b=in_b, fin_b=fin_b,
                in_fit_rng=in_fit, in_cal_rng=in_cal, in_val_rng=in_val, fin_fit_rng=fin_fit, fin_tst_rng=fin_tst,
                alpha_3d=float(c6_t["inner_selection"]["alpha_3d"]),
                test_origins=z5["common_test_origins"], test_cids=z5["common_test_cycle_ids"],
                refs=refs, H_step=Hs, extra_meta={"animal_id": str(manifest_rows[rid]["animal"])},
            )
            tasks[key] = t_res
            for w in ("W_46", "W_68"):
                c11b_se = float(t_res["arms"]["C11b_Arm1_3D_Frozen"][w]["cycle_equal_summary"]["trace_S_E"])
                c8_se = float(c8_results["tasks"][key]["arms"]["C8_Det_Gated_Blend"][w]["cycle_equal_summary"]["trace_S_E"])
                max_c8_diff = max(max_c8_diff, abs(c11b_se - c8_se))
            gc.collect()
        del rec
        gc.collect()

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c11b_surprise_prior.v1",
        "status": "ok",
        "protocol_lock": frozen_protocol_descriptor(),
        "max_arm1_abs_diff_vs_saved_c8_det_SE": float(max_c8_diff),
        "per_animal_summary": _summarize_c11b_units(tasks, unit_key="record_id"),
        "tasks": tasks,
    }
    output_path.write_text(json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


# --------------------------------------------------------------------------------------
# 6. Stage 2: Single-Shot Frozen Blind External Validation (Unexposed Records)
# --------------------------------------------------------------------------------------
def run_stage_blind(output_path: Path = DEFAULT_BLIND_RESULTS) -> dict[str, Any]:
    """Run strictly frozen C11b once across all 15 unexposed full-length Toyoshima records, stratified by anesthesia & animal."""
    lock = frozen_protocol_descriptor()
    print(f"[H6-BLIND] Protocol SHA256 lock = {lock['protocol_sha256']}", flush=True)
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
            print(f"[H6-BLIND] Running {key} (animal={animal_id}, anes={anesthesia}, rate={rec['rate_hz']:.2f}, H={Hs}, test={fold_spec['final']['test_cycles']})...", flush=True)
            fit_res = _fit_from_scratch_backbones_and_refs(rec=rec, fold_spec=fold_spec, H_step=Hs)
            t_res = _evaluate_c11b_from_prepared_backbones(
                rec=rec, fold=fold, cohort_role=cohort_role,
                in_b=fit_res["in_b"], fin_b=fit_res["fin_b"],
                in_fit_rng=fold_spec["inner"]["fit_cycles"], in_cal_rng=fold_spec["inner"]["calibration_cycles"], in_val_rng=fold_spec["inner"]["validation_cycles"],
                fin_fit_rng=fold_spec["final"]["fit_cycles"], fin_tst_rng=fold_spec["final"]["test_cycles"],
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
        "schema": "omp.toyoshima.rollout_h6_c11b_blind_external.v1",
        "status": "ok",
        "protocol_lock": lock,
        "independence_note": "Strictly stratified by anesthesia (0 vs 1). Within anesthesia=0, records 23 & 24 belong to repeated animal 23 and are grouped under animal_id=23 (6 independent awake animals total). Records 18/19 share animal IDs 15/17 with anesthetized records 15/17 and are never pooled across regimes.",
        "cohort_awake_anesthesia0": {
            "n_records": len(BLIND_AWAKE_RECORDS),
            "n_independent_animals": 6,
            "per_record_summary": _summarize_c11b_units(tasks_awake, unit_key="record_id"),
            "per_animal_summary": _summarize_c11b_units(tasks_awake, unit_key="animal_id"),
            "tasks": tasks_awake,
        },
        "cohort_anesthesia1": {
            "n_records": len(BLIND_ANESTHESIA_RECORDS),
            "per_record_summary": _summarize_c11b_units(tasks_anes, unit_key="record_id"),
            "per_animal_summary": _summarize_c11b_units(tasks_anes, unit_key="animal_id"),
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
            f"kp={w['kappa_prior_list']}, gs={w['gamma_surp_list']}, beta4={[round(x,2) for x in w['arm4_beta_ttt_mean']]}): "
            f"Arm1={w['C11b_Arm1_3D_Frozen_SE']:.4f}, "
            f"Arm2={w['C11b_Arm2_AntiOverfitCL_SelfZ_Frozen_SE']:.4f} ({w['C11b_Arm2_AntiOverfitCL_SelfZ_Frozen_minus_Arm1_SE']:+.4f}), "
            f"Arm3={w['C11b_Arm3_SurpriseGate_HighCap_SE']:.4f} ({w['C11b_Arm3_SurpriseGate_HighCap_minus_Arm1_SE']:+.4f}), "
            f"Arm4={w['C11b_Arm4_Full_Surprise_SelfVal_KimiTTT_SE']:.4f} ({w['C11b_Arm4_Full_Surprise_SelfVal_KimiTTT_minus_Arm1_SE']:+.4f}) | "
            f"vsVAR2={w.get('C11b_Arm4_minus_C5_VAR2_h29_orig_SE', 0.0):+.4f}, vsFullY={w.get('C11b_Arm4_minus_Arm4_fullY_lagY_Ridge_SE', 0.0):+.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="H6 C11b Refinement & Blind External Validation Card")
    parser.add_argument("--stage", choices=("c11b", "blind"), required=True, help="Stage to run: 'c11b' (2,4,5,6,7) or 'blind' (unexposed records)")
    args = parser.parse_args()
    if args.stage == "c11b":
        p = run_stage_c11b()
        print(f"protocol_sha256 = {p['protocol_lock']['protocol_sha256']}")
        print(f"max_arm1_abs_diff_vs_saved_c8_det_SE = {p['max_arm1_abs_diff_vs_saved_c8_det_SE']:.3e}")
        _print_summary_block("C11b Per-Animal W_46 Mean (Benchmark 2,4,5,6,7)", p["per_animal_summary"])
    else:
        p = run_stage_blind()
        print(f"protocol_sha256 = {p['protocol_lock']['protocol_sha256']}")
        _print_summary_block("Blind External Awake (anesthesia=0, by Animal ID)", p["cohort_awake_anesthesia0"]["per_animal_summary"])
        _print_summary_block("Blind External Anesthetized (anesthesia=1, by Animal ID)", p["cohort_anesthesia1"]["per_animal_summary"])


if __name__ == "__main__":
    main()

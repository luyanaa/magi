"""Path 2 Control Card (H6-C5): Causal Huber Consistent Fast State & VAR(2) vs Multi-Scale Ito SDE Evolution."""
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

from physics.stochastic_process import ControlledSDE, ControlledSDEContract
import h6_core
import h6_c1_multistep_calibration_card as h6_c1
import h6_c2_late_target_baseline_card as h6_c2
import h6_c4_zero_dc_exogenous_card as h6_c4
import h6_late_path_replication_card as h6_late
import h6_slow_subspace_card as h6_slow
import h6_tonic_slow_baseline_card as h6_ton

DEFAULT_C5_RESULTS = ROUND_DIR / "c5_ito_consistent_state_results.json"
C5_MODELS_DIR = ROUND_DIR / "c5_models"
WINDOWS = h6_late.WINDOWS

STATE_AUDIT_MODES = ("raw", "boxcar", "robust_huber", "robust_huber_with_qhp")
PART_B_MODELS = (
    "VAR2_h29",
    "ItoSDE_Macro_h29",
    "ItoSDE_Fine_dt5",
    "ItoSDE_Fine_dt1",
    "ItoSDE_Macro_h29_with_qhp",
)
MACRO_DRAWS_PER_BLOCK = 128                       # 128 A + 128 B = 256 draws/origin
FINE_DT5_DRAWS_PER_BLOCK = 64                     # 64 A + 64 B = 128 draws/origin
FINE_DT1_DRAWS_PER_BLOCK = 64                     # 64 A + 64 B = 128 draws/origin
FINE_SUBSTEPS_DT5 = (5, 5, 5, 5, 5, 4)            # sums strictly to H=29
FINE_TEMP_GRID = tuple(10.0 ** (-1.0 + 0.025 * j) for j in range(121))  # 0.1 .. 100.0
FINE_LIN_RIDGE = 0.01


def compute_causal_huber_decomposition(
    x_arr: np.ndarray,
    fit_slice: slice,
    cycle_frames: int,
    *,
    tau_cycles: float = 1.0,
    clip_sigma: float = 1.5,
) -> dict[str, Any]:
    """Decompose x_t = s_t + o_t with a strictly causal past-only Huber-clipped slow tracker o_t.

    At every frame t >= 1, o[t] depends ONLY on x[0..t-1] and scalar MAD statistics from fit_slice,
    ensuring zero future leakage and immunity to outlier burst excursions.
    """
    x = np.asarray(x_arr, dtype=np.float64)
    x_fit = x[fit_slice]
    med = np.median(x_fit, axis=0)
    mad = np.median(np.abs(x_fit - med[None, :]), axis=0)
    sig_fit = np.maximum(1.4826 * mad, 1e-4)
    thr = float(clip_sigma) * sig_fit
    alpha = 2.0 / (float(cycle_frames) * float(tau_cycles) + 1.0)

    o = np.empty_like(x)
    o_curr = x[0].copy()
    o[0] = o_curr
    for t in range(1, x.shape[0]):
        delta = np.clip(x[t - 1] - o_curr, -thr, thr)
        o_curr = o_curr + alpha * delta
        o[t] = o_curr
    s = x - o
    return {
        "s": s,
        "o": o,
        "sig_fit": sig_fit,
        "thr": thr,
        "alpha": float(alpha),
        "tau_cycles": float(tau_cycles),
        "clip_sigma": float(clip_sigma),
    }


def fit_ou_anchor_model(
    o_arr: np.ndarray,
    orig_fit1: np.ndarray,
    w_norm1: np.ndarray,
) -> dict[str, Any]:
    """Fit diagonal Ornstein-Uhlenbeck anchor dynamics o_{u+H} on orig_fit1 for macro x-space reconstruction."""
    w = np.asarray(w_norm1, dtype=np.float64)
    w = w / float(np.sum(w))
    o_u = o_arr[orig_fit1]
    o_nxt = o_arr[orig_fit1 + h6_core.H]
    mu_o = w @ o_u
    c_u = o_u - mu_o[None, :]
    c_n = o_nxt - mu_o[None, :]
    var_u = np.maximum(w @ (c_u * c_u), 1e-8)
    cov_un = w @ (c_u * c_n)
    rho_o = np.clip(cov_un / var_u, 0.0, 0.998)
    res_o = c_n - c_u * rho_o[None, :]
    q_o = h6_core.b1_core._require_spd((res_o.T @ (w[:, None] * res_o)) + 1e-7 * np.eye(3), "OU anchor q_o")
    return {"mu_o": mu_o, "rho_o": rho_o, "q_o": q_o}


def predict_ou_anchor_paths(
    ou_model: Mapping[str, Any],
    o_arr: np.ndarray,
    origins: np.ndarray,
    *,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return OU anchor deterministic multi-step mean (N, 3*steps) and full 3*steps innovation covariance."""
    mu_o = ou_model["mu_o"]
    rho = ou_model["rho_o"]
    q_o = ou_model["q_o"]
    d = int(mu_o.shape[0])

    o0_cen = o_arr[origins] - mu_o[None, :]
    mean_steps = np.empty((origins.size, steps * d), dtype=np.float64)
    for k in range(1, steps + 1):
        rk = rho ** float(k)
        mean_steps[:, (k - 1) * d : k * d] = mu_o[None, :] + o0_cen * rk[None, :]

    cov_full = np.zeros((steps * d, steps * d), dtype=np.float64)
    for k1 in range(1, steps + 1):
        for k2 in range(1, steps + 1):
            acc = np.zeros((d, d), dtype=np.float64)
            m_max = min(k1, k2)
            for m in range(m_max):
                r1 = np.diag(rho ** float(k1 - 1 - m))
                r2 = np.diag(rho ** float(k2 - 1 - m))
                acc += r1 @ q_o @ r2
            cov_full[(k1 - 1) * d : k1 * d, (k2 - 1) * d : k2 * d] = acc
    cov_full = h6_core.b1_core._require_spd(cov_full + 1e-7 * np.eye(steps * d), "OU anchor cov_full")
    return mean_steps, cov_full


def fit_coupled_huber_anchor_cov(
    *,
    o_arr: np.ndarray,
    s_arr: np.ndarray,
    thr: np.ndarray,
    alpha: float,
    orig_fit1: np.ndarray,
    w_norm1: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 1-step macro Huber anchor residual covariance Q_o and random-walk multi-step covariance on orig_fit1."""
    w = np.asarray(w_norm1, dtype=np.float64)
    w = w / float(np.sum(w))
    o_pred1 = o_arr[orig_fit1] + float(h6_core.H) * float(alpha) * np.clip(s_arr[orig_fit1], -thr[None, :], thr[None, :])
    e_o = o_arr[orig_fit1 + h6_core.H] - o_pred1
    q_o = h6_core.b1_core._require_spd((e_o.T @ (w[:, None] * e_o)) + 1e-7 * np.eye(3), "Huber coupled Q_o")
    cov_full = np.zeros((3 * steps, 3 * steps), dtype=np.float64)
    for k1 in range(1, steps + 1):
        for k2 in range(1, steps + 1):
            cov_full[3 * (k1 - 1) : 3 * k1, 3 * (k2 - 1) : 3 * k2] = float(min(k1, k2)) * q_o
    cov_full = h6_core.b1_core._require_spd(cov_full + 1e-7 * np.eye(3 * steps), "Huber coupled cov_full")
    return q_o, cov_full


def predict_coupled_huber_paths(
    *,
    o0: np.ndarray,
    s0: np.ndarray,
    s_traj: np.ndarray,
    thr: np.ndarray,
    alpha: float,
    steps: int,
) -> np.ndarray:
    """Propagate o_{k} = o_{k-1} + H * alpha * clip(s_{k-1}, -thr, thr) along deterministic (N, 3*steps) or particle (N, K, 3*steps) s paths."""
    step_gain = float(h6_core.H) * float(alpha)
    if s_traj.ndim == 2:
        out = np.empty_like(s_traj, dtype=np.float64)
        o_curr = np.asarray(o0, dtype=np.float64).copy()
        for k in range(steps):
            s_prev = np.asarray(s0, dtype=np.float64) if k == 0 else s_traj[:, 3 * (k - 1) : 3 * k]
            o_curr = o_curr + step_gain * np.clip(s_prev, -thr[None, :], thr[None, :])
            out[:, 3 * k : 3 * (k + 1)] = o_curr
        return out
    out_p = np.empty_like(s_traj, dtype=np.float32)
    thr_f32 = thr.astype(np.float32)[None, None, :]
    o_curr_p = np.broadcast_to(o0.astype(np.float32)[:, None, :], (s_traj.shape[0], s_traj.shape[1], 3)).copy()
    for k in range(steps):
        s_prev_p = (
            np.broadcast_to(s0.astype(np.float32)[:, None, :], o_curr_p.shape)
            if k == 0
            else s_traj[:, :, 3 * (k - 1) : 3 * k]
        )
        o_curr_p = o_curr_p + np.float32(step_gain) * np.clip(s_prev_p, -thr_f32, thr_f32)
        out_p[:, :, 3 * k : 3 * (k + 1)] = o_curr_p
    return out_p


def fine_driver_features(
    u_nom: np.ndarray,
    times: np.ndarray,
    first_frame: float,
    half_period_frames: float,
) -> np.ndarray:
    """Instantaneous 10D exogenous stimulus features [u_t, du_t, 4 phase harmonics] at frame array times."""
    drv = np.asarray(u_nom, dtype=np.float64)
    ts = np.asarray(times, dtype=np.int64)
    u_t = drv[ts]
    du_t = np.where(ts > 0, drv[ts] - drv[np.maximum(ts - 1, 0)], drv[1] - drv[0])
    period = 2.0 * float(half_period_frames)
    phase = 2.0 * math.pi * np.mod((ts.astype(np.float64) - float(first_frame)) / period, 1.0)
    cols = [u_t, du_t]
    for h in range(1, 5):
        cols.extend((np.sin(h * phase), np.cos(h * phase)))
    return np.column_stack(cols)


def _balanced_frame_indices_and_weights(
    edges: Sequence[int],
    cycle_range: Sequence[int],
    *,
    min_frame: int,
    max_frame_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all valid frames t in [max(edges[c], min_frame), edges[c+1]) for t + offset < edges[end], with cycle-equal weights."""
    c_start, c_stop = int(cycle_range[0]), int(cycle_range[1])
    upper_bound = int(edges[c_stop]) - int(max_frame_offset)
    ts_list, cs_list = [], []
    for c in range(c_start, c_stop):
        lo = max(int(edges[c]), int(min_frame))
        hi = min(int(edges[c + 1]), upper_bound)
        if hi > lo:
            arr = np.arange(lo, hi, dtype=np.int64)
            ts_list.append(arr)
            cs_list.append(np.full(arr.size, c, dtype=np.int64))
    if not ts_list:
        raise h6_core.H6Failure(f"empty fine-step support for cycle_range {cycle_range}", "support_failure")
    ts = np.concatenate(ts_list)
    cs = np.concatenate(cs_list)
    n_active = float(len(set(cs.tolist())))
    w = np.zeros(ts.size, dtype=np.float64)
    for c in range(c_start, c_stop):
        m = cs == c
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            w[m] = 1.0 / (n_active * float(cnt))
    w /= float(np.sum(w))
    return ts, cs, w


def fit_fine_step_rate_sde(
    *,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    cal_cycles: Sequence[int],
    first_frame: float,
    half_period: float,
    min_origin: int,
    dt_train: int,
    lam_nl: float,
    lam_diff: float,
    lam_lin: float = FINE_LIN_RIDGE,
) -> dict[str, Any]:
    """Fit continuous-time per-frame rate Itô SDE: ds = (f_lin(s, v, D) + g_nl(s, v, D)) dt + sqrt(m * Q_rate) dW.

    Velocity state is smooth causal finite difference v_t = (s_t - s_{t-5}) / 5.0.
    """
    t_fit, _, w_fit = _balanced_frame_indices_and_weights(
        edges, fit_cycles, min_frame=min_origin, max_frame_offset=dt_train
    )
    t_cal, cids_cal, _ = _balanced_frame_indices_and_weights(
        edges, cal_cycles, min_frame=min_origin, max_frame_offset=dt_train
    )

    v_all = np.zeros_like(s_arr)
    v_all[5:] = (s_arr[5:] - s_arr[:-5]) / 5.0

    drv_fit = fine_driver_features(u_nom, t_fit, first_frame, half_period)
    z_fit = np.column_stack((s_arr[t_fit], v_all[t_fit], drv_fit))  # (N, 3+3+10=16)
    y_rate_fit = (s_arr[t_fit + dt_train] - s_arr[t_fit]) / float(dt_train)

    z_lin_scaler = h6_core.b1_core.WeightedScaler.fit(z_fit, w_fit, "variance")
    z_lin_s = z_lin_scaler.transform(z_fit)
    w_lin_s, b_lin = h6_c4.fit_weighted_ridge(z_lin_s, y_rate_fit, w_fit, float(lam_lin), intercept=True)
    # Map linear weights back cleanly to unscaled z: rate = b_raw + z @ A_raw.T
    inv_scale = 1.0 / z_lin_scaler.scale[:, None]
    w_lin_raw = w_lin_s * inv_scale
    b_lin_raw = b_lin - (z_lin_scaler.mean / z_lin_scaler.scale) @ w_lin_s
    mu_lin_fit = b_lin_raw[None, :] + z_fit @ w_lin_raw

    r_rate_fit = y_rate_fit - mu_lin_fit
    rbf_model = h6_c4.fit_zero_mean_bounded_rbf(z_fit, w_fit, r_rate_fit, float(lam_nl))
    e_step_fit = (s_arr[t_fit + dt_train] - s_arr[t_fit]) - float(dt_train) * (mu_lin_fit + h6_c4.eval_bounded_rbf_np(rbf_model, z_fit))
    q_rate_fit = h6_core.b1_core._require_spd(
        ((e_step_fit.T @ (w_fit[:, None] * e_step_fit)) / float(dt_train)) + 1e-6 * np.eye(3),
        f"dt{dt_train}_q_rate_fit",
    )
    diff_model = h6_c4.fit_bounded_heteroskedastic_diff(
        z_fit, w_fit, e_step_fit, float(dt_train) * q_rate_fit, float(lam_diff), rbf_model, state_dim=3
    )

    # Calibrate 1-step temperature T_1step on cal frames for exact single-substep likelihood match
    drv_cal = fine_driver_features(u_nom, t_cal, first_frame, half_period)
    z_cal = np.column_stack((s_arr[t_cal], v_all[t_cal], drv_cal))
    mu_rate_cal = b_lin_raw[None, :] + z_cal @ w_lin_raw + h6_c4.eval_bounded_rbf_np(rbf_model, z_cal)
    res_step_cal = (s_arr[t_cal + dt_train] - s_arr[t_cal]) - float(dt_train) * mu_rate_cal
    m_cal = h6_c4.eval_diff_mult_np(diff_model, z_cal, rbf_model)
    chol_qstep = np.linalg.cholesky(float(dt_train) * q_rate_fit)
    white_c = np.linalg.solve(chol_qstep, res_step_cal.T).T
    quad_c = np.einsum("ij,ij->i", white_c, white_c) / m_cal
    ldet_c = 2.0 * float(np.sum(np.log(np.diag(chol_qstep)))) + 3.0 * np.log(m_cal)

    best_t: tuple[float, float, float] | None = None
    for temp in h6_late.TEMPERATURE_GRID:
        nll_t = 0.5 * (3.0 * math.log(2.0 * math.pi) + ldet_c + 3.0 * math.log(float(temp)) + quad_c / float(temp))
        sc = float(h6_core.b1_pipeline._cycle_equal_mean(nll_t, cids_cal, cal_cycles))
        cand = (sc, abs(math.log(float(temp))), float(temp))
        if best_t is None or cand < best_t:
            best_t = cand
    assert best_t is not None
    t_1step = float(best_t[2])
    q_rate_1step = h6_core.b1_core._require_spd(t_1step * q_rate_fit, f"dt{dt_train}_q_rate_1step")

    return {
        "dt_train": int(dt_train),
        "A_lin_rate": w_lin_raw[:3, :].T.copy(),   # (3, 3) acting on s_t
        "B_vel_rate": w_lin_raw[3:6, :].T.copy(),  # (3, 3) acting on v_t
        "G_drv_rate": w_lin_raw[6:, :].T.copy(),   # (3, 10) acting on D_inst
        "b_lin_rate": b_lin_raw.copy(),
        "rbf_model": rbf_model,
        "diff_model": diff_model,
        "q_rate_fit": q_rate_fit,
        "q_rate_1step": q_rate_1step,
        "t_1step": t_1step,
        "lam_nl": float(lam_nl),
        "lam_diff": float(lam_diff),
    }


def _build_fine_rate_controlled_sde(
    model: Mapping[str, Any],
    *,
    dt_step: float,
    kappa: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> ControlledSDE:
    """Build physics.stochastic_process.ControlledSDE with dt = dt_step using rate matrices (drift per frame, cov per frame)."""
    A_s = model["A_lin_rate"]
    B_v = model["B_vel_rate"]
    G_d = model["G_drv_rate"]
    b_r = model["b_lin_rate"]
    q_rate_kappa = h6_core.b1_core._require_spd(float(kappa) * model["q_rate_1step"], "fine_q_rate_kappa")
    # Convert rate to ControlledSDE with include_drift_x_minus_state=False cleanly!
    return h6_c4.build_macro_controlled_sde(
        A_lin=A_s,
        B_lin=B_v,
        G_lin=G_d,
        b_lin=b_r,
        rbf_model=model["rbf_model"],
        diff_model=model["diff_model"],
        Q_1step=float(dt_step) * q_rate_kappa,  # divided by dt_step inside helper -> recovers exact q_rate_kappa!
        dt=float(dt_step),
        kappa=1.0,
        include_drift_x_minus_state=False,
        dtype=dtype,
    )[0]


def _rollout_fine_sde_substeps(
    *,
    model: Mapping[str, Any],
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    origins: np.ndarray,
    first_frame: float,
    half_period: float,
    macro_steps: int,
    mode: str,  # "dt5" or "dt1"
    draws_per_block: int,
    kappa: float,
    record_id: str,
    fold: int,
    seed_stream: str,
    deterministic_only: bool = False,
    origin_chunk_size: int = 64,
    antithetic: bool = False,
    dtype: torch.dtype = torch.float32,
) -> dict[str, np.ndarray]:
    """Roll out fine-step Ito SDE across macro_steps * H frames, saving ONLY the macro checkpoints (k*29)."""
    substeps = FINE_SUBSTEPS_DT5 if mode == "dt5" else (1,) * h6_core.H
    total_substeps = int(macro_steps * len(substeps))
    total_frames = int(macro_steps * h6_core.H)
    n_orig = int(origins.size)
    max_t = int(np.max(origins)) + total_frames
    # Precompute all instantaneous driver features over active frames once (tiny matrix: ~6000 x 10)
    all_times = np.arange(0, max_t + 1, dtype=np.int64)
    drv_all = fine_driver_features(u_nom, all_times, first_frame, half_period)
    drv_all_t = torch.as_tensor(drv_all, dtype=dtype)

    if mode == "dt5":
        sde_main = _build_fine_rate_controlled_sde(model, dt_step=5.0, kappa=kappa, dtype=dtype)
        sde_tail = _build_fine_rate_controlled_sde(model, dt_step=4.0, kappa=kappa, dtype=dtype)
        sde_by_dt = {5: sde_main, 4: sde_tail}
    else:
        sde_by_dt = {1: _build_fine_rate_controlled_sde(model, dt_step=1.0, kappa=kappa, dtype=dtype)}

    ode_mean = np.empty((n_orig, macro_steps * 3), dtype=np.float64)
    if deterministic_only:
        with torch.no_grad():
            s_ode = torch.as_tensor(s_arr[origins], dtype=dtype)
            if mode == "dt5":
                v_ode = torch.as_tensor((s_arr[origins] - s_arr[origins - 5]) / 5.0, dtype=dtype)
            else:
                # Ring buffer stored chronologically modulo 6; write_slot advances each frame cleanly with zero torch.cat
                ring_ode = torch.as_tensor(np.stack([s_arr[origins - lag] for lag in range(6)], axis=1), dtype=dtype)
                head_ode = 0
            t_cur = origins.copy()
            for macro_j in range(macro_steps):
                for dt_i in substeps:
                    drv_t = drv_all_t[torch.as_tensor(t_cur, dtype=torch.long)]
                    if mode == "dt5":
                        v_use = v_ode
                    else:
                        tail_ode = (head_ode + 5) % 6
                        v_use = (ring_ode[:, head_ode, :] - ring_ode[:, tail_ode, :]) / 5.0
                    ctrl = torch.cat((v_use, drv_t), dim=-1)
                    sde_u = sde_by_dt[dt_i]
                    s_nxt = s_ode + float(dt_i) * sde_u.drift_fn(s_ode, ctrl)
                    if mode == "dt5":
                        v_ode = (s_nxt - s_ode) / float(dt_i)
                    else:
                        head_ode = (head_ode - 1) % 6
                        ring_ode[:, head_ode, :] = s_nxt
                    s_ode = s_nxt
                    t_cur += int(dt_i)
                ode_mean[:, 3 * macro_j : 3 * (macro_j + 1)] = s_ode.cpu().numpy().astype(np.float64)
        return {"ode_mean": ode_mean}

    k_tot = 2 * int(draws_per_block)
    pooled_out = np.empty((n_orig, k_tot, macro_steps * 3), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n_orig, max(1, int(origin_chunk_size))):
            end = min(n_orig, start + max(1, int(origin_chunk_size)))
            c_n = end - start
            orig_c = origins[start:end]

            noises_c = h6_c4._draw_paired_block_noise(
                steps=total_substeps, orig_c=orig_c, draws_per_block=draws_per_block, d_state=3,
                record_id=record_id, fold=fold, model_tag=f"C5_{mode}", seed_stream=seed_stream, antithetic=antithetic,
            )

            s_ode = torch.as_tensor(s_arr[orig_c], dtype=dtype)
            s_cur = s_ode.unsqueeze(1).expand(c_n, k_tot, 3).reshape(c_n * k_tot, 3).clone()
            if mode == "dt5":
                v_ode = torch.as_tensor((s_arr[orig_c] - s_arr[orig_c - 5]) / 5.0, dtype=dtype)
                v_cur = v_ode.unsqueeze(1).expand(c_n, k_tot, 3).reshape(c_n * k_tot, 3).clone()
            else:
                ring_ode = torch.as_tensor(np.stack([s_arr[orig_c - lag] for lag in range(6)], axis=1), dtype=dtype)
                ring_cur = ring_ode.unsqueeze(1).expand(c_n, k_tot, 6, 3).reshape(c_n * k_tot, 6, 3).clone()
                head = 0

            paths_c = torch.empty((c_n, k_tot, macro_steps, 3), dtype=dtype)
            ode_c = torch.empty((c_n, macro_steps, 3), dtype=dtype)

            t_cur = orig_c.copy()
            sub_idx = 0
            for macro_j in range(macro_steps):
                for dt_i in substeps:
                    drv_t = drv_all_t[torch.as_tensor(t_cur, dtype=torch.long)]
                    if mode == "dt5":
                        v_use_ode = v_ode
                        v_use_cur = v_cur
                    else:
                        tail = (head + 5) % 6
                        v_use_ode = (ring_ode[:, head, :] - ring_ode[:, tail, :]) / 5.0
                        v_use_cur = (ring_cur[:, head, :] - ring_cur[:, tail, :]) / 5.0
                    sde_u = sde_by_dt[dt_i]
                    s_nxt_ode = s_ode + float(dt_i) * sde_u.drift_fn(s_ode, torch.cat((v_use_ode, drv_t), dim=-1))

                    drv_flat = drv_t.unsqueeze(1).expand(c_n, k_tot, 10).reshape(c_n * k_tot, 10)
                    ctrl_flat = torch.cat((v_use_cur, drv_flat), dim=-1)
                    eps_flat = torch.as_tensor(noises_c[sub_idx].reshape(c_n * k_tot, 3), dtype=dtype)
                    s_nxt = sde_u.step(s_cur, control=ctrl_flat, noise=eps_flat)

                    if mode == "dt5":
                        v_ode = (s_nxt_ode - s_ode) / float(dt_i)
                        v_cur = (s_nxt - s_cur) / float(dt_i)
                    else:
                        head = (head - 1) % 6
                        ring_ode[:, head, :] = s_nxt_ode
                        ring_cur[:, head, :] = s_nxt
                    s_ode = s_nxt_ode
                    s_cur = s_nxt
                    t_cur += int(dt_i)
                    sub_idx += 1

                ode_c[:, macro_j, :] = s_ode
                paths_c[:, :, macro_j, :] = s_cur.reshape(c_n, k_tot, 3)

            pooled_out[start:end] = paths_c.reshape(c_n, k_tot, macro_steps * 3).cpu().numpy()
            ode_mean[start:end] = ode_c.reshape(c_n, macro_steps * 3).cpu().numpy().astype(np.float64)

    return {
        "draws_a": pooled_out[:, :draws_per_block, :],
        "draws_b": pooled_out[:, draws_per_block:, :],
        "pooled": pooled_out,
        "ode_mean": ode_mean,
    }


def _select_extended_kappa_from_particles(
    *,
    cal_targets_w46: np.ndarray,
    cal_pooled_w46: np.ndarray,
    cids_cal6: np.ndarray,
    fin_cal_rng: Sequence[int],
    label: str,
) -> tuple[float, float, float]:
    """Select C1-matched scalar kappa on extended FINE_TEMP_GRID [0.1 .. 100.0] from cal particle covariance."""
    n, _, dim = cal_pooled_w46.shape
    k_tot = float(cal_pooled_w46.shape[1])
    mu_cal = np.empty((n, dim), dtype=np.float64)
    cov_sum = np.zeros((dim, dim), dtype=np.float64)
    for start in range(0, n, 128):
        end = min(n, start + 128)
        blk = np.asarray(cal_pooled_w46[start:end], dtype=np.float64)
        mu_blk = np.mean(blk, axis=1)
        mu_cal[start:end] = mu_blk
        cen = blk - mu_blk[:, None, :]
        cov_sum += np.sum(np.einsum("nki,nkj->nij", cen, cen) / max(k_tot - 1.0, 1.0), axis=0)
    cov_mean = h6_core.b1_core._require_spd(cov_sum / max(float(n), 1.0) + 1e-6 * np.eye(dim), label)
    nll_k1 = h6_c1._eval_cal_nll(cal_targets_w46, mu_cal, cov_mean, cids_cal6, fin_cal_rng)
    chol = np.linalg.cholesky(cov_mean)
    res = cal_targets_w46 - mu_cal
    wh = np.linalg.solve(chol, res.T).T
    quad = np.einsum("ij,ij->i", wh, wh)
    ldet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log2pi = float(dim) * math.log(2.0 * math.pi)
    best: tuple[float, float, float] | None = None
    for temp in FINE_TEMP_GRID:
        nll = 0.5 * (log2pi + ldet + float(dim) * math.log(float(temp)) + quad / float(temp))
        sc = float(h6_core.b1_pipeline._cycle_equal_mean(nll, cids_cal6, fin_cal_rng))
        cand = (sc, abs(math.log(float(temp))), float(temp))
        if best is None or cand < best:
            best = cand
    assert best is not None
    return float(best[2]), float(nll_k1), float(best[0])


def _reconstruct_x_from_consistent_particles(
    *,
    s_pooled: np.ndarray,
    s_ode_mean: np.ndarray,
    o0: np.ndarray,
    s0: np.ndarray,
    thr: np.ndarray,
    alpha: float,
    steps: int,
    cov_o_full: np.ndarray,
    record_id: str,
    fold: int,
    model_tag: str,
    seed_stream: str,
    kappa_o_scale: float = 1.0,
    in_place: bool = False,
) -> dict[str, np.ndarray]:
    """Reconstruct x_draws = s_draws + o_coupled(s_draws) + residual_anchor_noise for Track 2 evaluation."""
    n_orig, k_tot, dim_tot = s_pooled.shape
    half_k = k_tot // 2
    chol_o = np.linalg.cholesky(h6_core.b1_core._require_spd(float(kappa_o_scale) * cov_o_full, f"{model_tag}_o_cov"))
    o_p = predict_coupled_huber_paths(o0=o0, s0=s0, s_traj=s_pooled, thr=thr, alpha=alpha, steps=steps)
    o_det = predict_coupled_huber_paths(o0=o0, s0=s0, s_traj=s_ode_mean, thr=thr, alpha=alpha, steps=steps)
    pooled_x = s_pooled if in_place else s_pooled.copy()
    pooled_x += o_p

    for idx in range(n_orig):
        rng = np.random.Generator(
            np.random.PCG64(h6_core.derive_seed("TOYOSHIMA-H6-C45", record_id, fold, idx, model_tag, f"{seed_stream}_HC"))
        )
        eta_o = (rng.standard_normal((k_tot, dim_tot)) @ chol_o.T).astype(np.float32)
        pooled_x[idx] += eta_o

    return {
        "draws_a": pooled_x[:, :half_k, :],
        "draws_b": pooled_x[:, half_k:, :],
        "pooled": pooled_x,
        "ode_mean": s_ode_mean + o_det,
    }


def _evaluate_gaussian_track(
    *,
    targets_by_win: Mapping[str, np.ndarray],
    means_24: np.ndarray,
    cov_24: np.ndarray,
    origins: np.ndarray,
    cycle_ids: np.ndarray,
    cycle_range: Sequence[int],
    record_id: str,
    fold: int,
    model_tag: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for w, (s0, s1) in WINDOWS.items():
        res_w, _ = h6_late._evaluate_window_gaussian(
            targets=targets_by_win[w],
            means=means_24[:, s0:s1],
            cov=h6_core.b1_core._require_spd(cov_24[s0:s1, s0:s1], f"{model_tag} {w}"),
            origins=origins,
            cycle_ids=cycle_ids,
            cycle_range=cycle_range,
            record_id=record_id,
            fold=fold,
            model_tag=model_tag,
            window_tag=w,
        )
        out[w] = res_w
    return out


def _part_a_state_consistency_audit(
    *,
    state_dict: Mapping[str, np.ndarray],
    u_nom: np.ndarray,
    edges: Sequence[int],
    fin_fit_rng: Sequence[int],
    fin_cal_rng: Sequence[int],
    test_origins: np.ndarray,
    first_frame: float,
    half_period: float,
    min_origin: int,
    dt1_ode_pred_cal_raw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit marginal shift, fit->cal drift-field gap, non-Gaussianity, and h=29 semigroup consistency."""
    orig_fit1, _, w_fit1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal1, _, w_cal1 = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    drv_fit1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, h6_core.H, first_frame, half_period)
    drv_cal1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal1, h6_core.H, first_frame, half_period)
    drv_tst = h6_core.b1_pipeline.driver_features(u_nom, test_origins, h6_core.H, first_frame, half_period)

    audit: dict[str, Any] = {}
    cached_huber_semi: np.ndarray | None = None
    for mode, st_full in state_dict.items():
        d_s = int(st_full.shape[1])
        s3 = st_full[:, :3]  # marginal shift & semigroup metrics track 3D state coordinates (+ full stats separately)

        # 1) Marginal distribution shift between fit and cal / test (normalized by fit SD)
        sd_fit = np.maximum(np.std(st_full[orig_fit1], axis=0, ddof=0), 1e-8)
        mu_fit = np.mean(st_full[orig_fit1], axis=0)
        shift_cal_z = np.abs(np.mean(st_full[orig_cal1], axis=0) - mu_fit) / sd_fit
        shift_tst_z = np.abs(np.mean(st_full[test_origins], axis=0) - mu_fit) / sd_fit

        # 2) Cross-period 1-step (h=29) drift-field discrepancy: local ridge fit vs cal evaluated on shared fit+cal support
        inp_f = np.column_stack((st_full[orig_fit1], st_full[orig_fit1 - h6_core.H], drv_fit1))
        inp_c = np.column_stack((st_full[orig_cal1], st_full[orig_cal1 - h6_core.H], drv_cal1))
        inp_t = np.column_stack((st_full[test_origins], st_full[test_origins - h6_core.H], drv_tst))
        scaler = h6_core.b1_core.WeightedScaler.fit(inp_f, w_fit1, "variance")
        phi_f, phi_c, phi_t = scaler.transform(inp_f), scaler.transform(inp_c), scaler.transform(inp_t)
        tgt_f = st_full[orig_fit1 + h6_core.H] - st_full[orig_fit1]
        tgt_c = st_full[orig_cal1 + h6_core.H] - st_full[orig_cal1]
        tgt_t = st_full[test_origins + h6_core.H] - st_full[test_origins]

        wf, bf = h6_c4.fit_weighted_ridge(phi_f, tgt_f, w_fit1, lam=20.0, intercept=True)
        wc, bc = h6_c4.fit_weighted_ridge(phi_c, tgt_c, w_cal1, lam=20.0, intercept=True)
        w_tst_eq = np.full(test_origins.size, 1.0 / float(test_origins.size), dtype=np.float64)
        wt, bt = h6_c4.fit_weighted_ridge(phi_t, tgt_t, w_tst_eq, lam=20.0, intercept=True)

        pred_f_on_c = bf[None, :] + phi_c @ wf
        pred_c_on_c = bc[None, :] + phi_c @ wc
        rms_step = float(np.sqrt(np.mean(np.sum(tgt_f[:, :3] ** 2, axis=1)) + 1e-12))
        gap_fit_cal = float(np.sqrt(np.mean(np.sum((pred_f_on_c[:, :3] - pred_c_on_c[:, :3]) ** 2, axis=1)))) / rms_step

        # Retrospective diagnostic only (never used for tuning)
        pred_f_on_t = bf[None, :] + phi_t @ wf
        pred_t_on_t = bt[None, :] + phi_t @ wt
        gap_fit_tst = float(np.sqrt(np.mean(np.sum((pred_f_on_t[:, :3] - pred_t_on_t[:, :3]) ** 2, axis=1)))) / rms_step

        # 3) Non-Gaussianity of 1-step (h=29) linear residuals on fit and test
        res_f = tgt_f[:, :3] - (bf[None, :] + phi_f @ wf)[:, :3]
        res_t = tgt_t[:, :3] - pred_f_on_t[:, :3]
        sk_f, ek_f = h6_c4._sample_moments_1d(res_f)
        sk_t, ek_t = h6_c4._sample_moments_1d(res_t)

        # 4) Fine-step dt=1 -> macro h=29 semigroup comparison inside 3D coordinates (reused when s3 matches robust_huber)
        if mode == "robust_huber_with_qhp" and cached_huber_semi is not None:
            fine_ode_s_h29 = cached_huber_semi
        else:
            fine_ode_s_h29 = _rollout_fine_dt1_single_step_mean(
                s_arr=s3, u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, cal_cycles=fin_cal_rng,
                eval_origins=orig_cal1, first_frame=first_frame, half_period=half_period, min_origin=min_origin,
            )
            if mode == "robust_huber":
                cached_huber_semi = fine_ode_s_h29
        macro_pred_s_h29 = s3[orig_cal1] + pred_f_on_c[:, :3]
        semigroup_rms = float(np.sqrt(np.mean(np.sum((fine_ode_s_h29 - macro_pred_s_h29) ** 2, axis=1))))
        semigroup_norm = semigroup_rms / max(float(np.sqrt(np.mean(np.sum(s3[orig_cal1] ** 2, axis=1)))), 1e-8)

        audit[mode] = {
            "state_dim": d_s,
            "cal_marginal_shift_mean_z": float(np.mean(shift_cal_z)),
            "test_marginal_shift_mean_z": float(np.mean(shift_tst_z)),
            "test_marginal_shift_max_z": float(np.max(shift_tst_z)),
            "drift_field_gap_fit_cal_rel_rms": gap_fit_cal,
            "drift_field_gap_fit_test_rel_rms_diag": gap_fit_tst,
            "h29_fit_residual_skewness": sk_f,
            "h29_fit_residual_excess_kurtosis": ek_f,
            "h29_test_residual_skewness": sk_t,
            "h29_test_residual_excess_kurtosis": ek_t,
            "semigroup_h29_dt1_vs_macro_rms": semigroup_rms,
            "semigroup_h29_dt1_vs_macro_rel_rms": semigroup_norm,
        }
    return audit


def _rollout_fine_dt1_single_step_mean(
    *,
    s_arr: np.ndarray,
    u_nom: np.ndarray,
    edges: Sequence[int],
    fit_cycles: Sequence[int],
    cal_cycles: Sequence[int],
    eval_origins: np.ndarray,
    first_frame: float,
    half_period: float,
    min_origin: int,
) -> np.ndarray:
    """Fast 1-block (h=29) deterministic dt=1 semigroup prediction s_hat(u+29) for Part A audit."""
    mdl = fit_fine_step_rate_sde(
        s_arr=s_arr, u_nom=u_nom, edges=edges, fit_cycles=fit_cycles, cal_cycles=cal_cycles,
        first_frame=first_frame, half_period=half_period, min_origin=min_origin,
        dt_train=1, lam_nl=50.0, lam_diff=math.inf,
    )
    out = _rollout_fine_sde_substeps(
        model=mdl, s_arr=s_arr, u_nom=u_nom, origins=eval_origins,
        first_frame=first_frame, half_period=half_period, macro_steps=1, mode="dt1",
        draws_per_block=1, kappa=1.0, record_id="audit", fold=0, seed_stream="audit",
        deterministic_only=True,
    )
    return out["ode_mean"]


def evaluate_c5_task(
    *,
    rec: Mapping[str, Any],
    b1_proto: Mapping[str, Any],
    prev_task: Mapping[str, Any],
    c1_task: Mapping[str, Any],
    c4_task: Mapping[str, Any],
    fold: int,
    models_dir: Path = C5_MODELS_DIR,
) -> dict[str, Any]:
    """Execute Part A (State Consistency Audit) and Part B (VAR2 vs ItoSDE across h29/dt5/dt1) for one task."""
    record_id = rec["record_id"]
    y, u_nom, edges = rec["y"], rec["u_nom"], rec["edges"]
    first_frame, half_period = rec["first_frame"], rec["half_period"]
    cycle_frames = h6_c2.compute_nominal_cycle_frames(float(rec["rate_hz"]))
    min_origin = cycle_frames + h6_core.H

    archive_meta = prev_task["operator_archive"]
    npz_path = h6_core.ROOT / archive_meta["path"]
    if h6_core.sha256_file(npz_path) != archive_meta["sha256"]:
        raise h6_core.H6Failure(f"frozen archive sha mismatch in {record_id}_fold_{fold}", "archive_sha_mismatch")
    with np.load(npz_path, allow_pickle=False) as z_file:
        z_arc = {k: z_file[k] for k in z_file.files}

    fold_spec = [f for f in b1_proto["common_support_and_splits"]["outer_folds"] if int(f["fold"]) == int(fold)][0]
    in_fit_rng = list(fold_spec["inner"]["fit_cycles"])
    in_cal_rng = list(fold_spec["inner"]["calibration_cycles"])
    in_val_rng = list(fold_spec["inner"]["validation_cycles"])
    fin_fit_rng = list(fold_spec["final"]["fit_cycles"])
    fin_cal_rng = list(fold_spec["final"]["calibration_cycles"])
    fin_tst_rng = list(prev_task["test_cycles"])

    # Inner chart & inner causal Huber fast state (strictly zero outer leakage)
    in_fit_slice = slice(int(edges[0]), int(edges[in_fit_rng[1]]))
    chart_in = h6_core.b1_core.PCAChart.fit(y[in_fit_slice])
    x_in = chart_in.transform(y)
    y_perp_in = h6_slow.compute_orthogonal_complement(y, chart_in)
    huber_in = compute_causal_huber_decomposition(x_in, in_fit_slice, cycle_frames)
    s_in = huber_in["s"]

    in_orig1, _, in_w1 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    in_orig6, _, in_w6 = h6_c2.enumerate_guarded_origins(edges, in_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    in_cal1, in_ccids1, _ = h6_c2.enumerate_guarded_origins(edges, in_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    in_val1, in_vcids1, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    in_val6, in_vcids6, _ = h6_c2.enumerate_guarded_origins(edges, in_val_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    tgt_in_val_s_w46 = np.concatenate([s_in[in_val6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)

    # Select eta for VAR2_h29 on consistent state s_in strictly on inner.val 1-step NLL
    drv_in1 = h6_core.b1_pipeline.driver_features(u_nom, in_orig1, h6_core.H, first_frame, half_period)
    drv_inc1 = h6_core.b1_pipeline.driver_features(u_nom, in_cal1, h6_core.H, first_frame, half_period)
    drv_inv1 = h6_core.b1_pipeline.driver_features(u_nom, in_val1, h6_core.H, first_frame, half_period)
    inp_s_in1 = np.column_stack((s_in[in_orig1], s_in[in_orig1 - h6_core.H], drv_in1))
    inp_s_cal1 = np.column_stack((s_in[in_cal1], s_in[in_cal1 - h6_core.H], drv_inc1))
    inp_s_val1 = np.column_stack((s_in[in_val1], s_in[in_val1 - h6_core.H], drv_inv1))

    best_eta_cand: tuple[float, float, dict[str, Any]] | None = None
    for eta in h6_core.b1_core.ETA_GRID:
        try:
            m_var = h6_core.b1_core.fit_conditional_gmm(inp_s_in1, s_in[in_orig1 + h6_core.H], in_w1, components=1, eta=float(eta))
            t_v, _ = h6_ton._select_temp_3d(m_var, inp_s_cal1, s_in[in_cal1 + h6_core.H], in_ccids1, in_cal_rng)
            v_nll = float(h6_core.b1_pipeline._cycle_equal_mean(
                -m_var.logpdf(inp_s_val1, s_in[in_val1 + h6_core.H], t_v), in_vcids1, in_val_rng
            ))
            cnd = (v_nll, -float(eta))
            if best_eta_cand is None or cnd[:2] < best_eta_cand[:2]:
                A_v, B_v, G_v, b_v, Qu_v, _ = h6_slow.extract_k1_generic_affine(m_var, 3, 1.0)
                best_eta_cand = (v_nll, -float(eta), {"eta": float(eta), "A": A_v, "B": B_v, "G": G_v, "b": b_v, "Q": h6_core.b1_core._require_spd(t_v * Qu_v, "in_var_Q")})
        except h6_core.b1_core.NumericalFailure:
            continue
    assert best_eta_cand is not None
    var_in_cfg = best_eta_cand[2]
    sel_var_eta = float(var_in_cfg["eta"])

    # Select lam_nl & lam_diff for ItoSDE_Macro_h29 on s_in strictly on inner.val
    mu_var_in1 = (
        var_in_cfg["b"][None, :] + s_in[in_orig1] @ var_in_cfg["A"].T
        + s_in[in_orig1 - h6_core.H] @ var_in_cfg["B"].T + drv_in1 @ var_in_cfg["G"].T
    )
    r_s_in1 = s_in[in_orig1 + h6_core.H] - mu_var_in1
    drv_inv_steps = np.stack(
        [h6_core.b1_pipeline.driver_features(u_nom, in_val6 + j * h6_core.H, h6_core.H, first_frame, half_period) for j in range(h6_core.MACRO_STEPS)],
        axis=0,
    )
    best_h29_nl: tuple[float, int, float] | None = None
    best_h29_rbf_in: dict[str, Any] = {}
    for lam_nl in h6_c4.NL_LAMBDA_GRID:
        rbf_c = h6_c4.fit_zero_mean_bounded_rbf(inp_s_in1, in_w1, r_s_in1, float(lam_nl))
        cur, prv = s_in[in_val6].copy(), s_in[in_val6 - h6_core.H].copy()
        p6 = np.empty((in_val6.size, 18), dtype=np.float64)
        for j in range(h6_core.MACRO_STEPS):
            dj = drv_inv_steps[j]
            nxt = (
                var_in_cfg["b"][None, :] + cur @ var_in_cfg["A"].T + prv @ var_in_cfg["B"].T + dj @ var_in_cfg["G"].T
                + h6_c4.eval_bounded_rbf_np(rbf_c, np.column_stack((cur, prv, dj)))
            )
            p6[:, 3 * j : 3 * (j + 1)] = nxt
            prv, cur = cur, nxt
        mse_v = h6_c4._cycle_equal_mse(tgt_in_val_s_w46, p6[:, 9:18], in_vcids6, in_val_rng)
        cnd = (mse_v, 1 if np.isinf(float(lam_nl)) else 0, -float(lam_nl) if np.isfinite(float(lam_nl)) else 0.0)
        if best_h29_nl is None or cnd < best_h29_nl:
            best_h29_nl = cnd
            sel_h29_lam_nl = float(lam_nl)
            best_h29_rbf_in = rbf_c

    e_h29_in1 = s_in[in_orig1 + h6_core.H] - (mu_var_in1 + h6_c4.eval_bounded_rbf_np(best_h29_rbf_in, inp_s_in1))
    q_h29_in_raw = h6_core.b1_core._require_spd((e_h29_in1.T @ (in_w1[:, None] * e_h29_in1)) + 1e-6 * np.eye(3), "in_h29_q")
    st_v1 = torch.as_tensor(s_in[in_val1], dtype=torch.float64)
    nxt_v1 = torch.as_tensor(s_in[in_val1 + h6_core.H], dtype=torch.float64)
    ctrl_v1 = torch.as_tensor(np.column_stack((s_in[in_val1 - h6_core.H], drv_inv1)), dtype=torch.float64)
    best_h29_df: tuple[float, int] | None = None
    sel_h29_lam_diff = math.inf
    for lam_df in h6_c4.DIFF_LAMBDA_GRID:
        df_c = h6_c4.fit_bounded_heteroskedastic_diff(inp_s_in1, in_w1, e_h29_in1, q_h29_in_raw, float(lam_df), best_h29_rbf_in, state_dim=3)
        sde_chk, _ = h6_c4.build_macro_controlled_sde(
            A_lin=var_in_cfg["A"], B_lin=var_in_cfg["B"], G_lin=var_in_cfg["G"], b_lin=var_in_cfg["b"],
            rbf_model=best_h29_rbf_in, diff_model=df_c, Q_1step=q_h29_in_raw, dt=1.0, kappa=1.0, dtype=torch.float64,
        )
        with torch.no_grad():
            nll_v = -sde_chk.transition_log_prob(nxt_v1, st_v1, ctrl_v1).cpu().numpy()
        sc = float(h6_core.b1_pipeline._cycle_equal_mean(nll_v, in_vcids1, in_val_rng))
        cnd_df = (sc, 0 if np.isinf(float(lam_df)) else 1)
        if best_h29_df is None or cnd_df < best_h29_df:
            best_h29_df = cnd_df
            sel_h29_lam_diff = float(lam_df)

    # Inner selection for dt=5 and dt=1 lam_nl & lam_diff on in_val W_46 MSE & transition NLL
    fine_in_v = np.zeros_like(s_in)
    fine_in_v[5:] = (s_in[5:] - s_in[:-5]) / 5.0
    sel_fine_cfg: dict[str, dict[str, float]] = {}
    for mode, dt_train in (("dt5", 5), ("dt1", 1)):
        best_f_nl: tuple[float, int, float] | None = None
        best_f_mdl: dict[str, Any] = {}
        for lam_nl in h6_c4.NL_LAMBDA_GRID:
            mdl_c = fit_fine_step_rate_sde(
                s_arr=s_in, u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, cal_cycles=in_cal_rng,
                first_frame=first_frame, half_period=half_period, min_origin=min_origin,
                dt_train=dt_train, lam_nl=float(lam_nl), lam_diff=math.inf,
            )
            det_out = _rollout_fine_sde_substeps(
                model=mdl_c, s_arr=s_in, u_nom=u_nom, origins=in_val6,
                first_frame=first_frame, half_period=half_period, macro_steps=h6_core.MACRO_STEPS, mode=mode,
                draws_per_block=1, kappa=1.0, record_id=record_id, fold=fold, seed_stream="in_sel", deterministic_only=True,
            )
            mse_f = h6_c4._cycle_equal_mse(tgt_in_val_s_w46, det_out["ode_mean"][:, 9:18], in_vcids6, in_val_rng)
            cnd_f = (mse_f, 1 if np.isinf(float(lam_nl)) else 0, -float(lam_nl) if np.isfinite(float(lam_nl)) else 0.0)
            if best_f_nl is None or cnd_f < best_f_nl:
                best_f_nl = cnd_f
                best_f_mdl = {"lam_nl": float(lam_nl), "inner_val_w46_mse": float(mse_f)}
        # Select heteroskedastic diffusion gate on in_val dt_train single-step transition_log_prob
        best_f_df: tuple[float, int] | None = None
        sel_f_diff = math.inf
        t_val_f, c_val_f, _ = _balanced_frame_indices_and_weights(edges, in_val_rng, min_frame=min_origin, max_frame_offset=dt_train)
        sub_idx = np.linspace(0, t_val_f.size - 1, min(600, t_val_f.size), dtype=int)
        tv_sub, cv_sub = t_val_f[sub_idx], c_val_f[sub_idx]
        ctrl_tv = torch.as_tensor(np.column_stack((fine_in_v[tv_sub], fine_driver_features(u_nom, tv_sub, first_frame, half_period))), dtype=torch.float64)
        st_tv = torch.as_tensor(s_in[tv_sub], dtype=torch.float64)
        nxt_tv = torch.as_tensor(s_in[tv_sub + dt_train], dtype=torch.float64)
        for lam_df in h6_c4.DIFF_LAMBDA_GRID:
            mdl_df = fit_fine_step_rate_sde(
                s_arr=s_in, u_nom=u_nom, edges=edges, fit_cycles=in_fit_rng, cal_cycles=in_cal_rng,
                first_frame=first_frame, half_period=half_period, min_origin=min_origin,
                dt_train=dt_train, lam_nl=best_f_mdl["lam_nl"], lam_diff=float(lam_df),
            )
            sde_chk = _build_fine_rate_controlled_sde(mdl_df, dt_step=float(dt_train), kappa=1.0, dtype=torch.float64)
            with torch.no_grad():
                nll_tv = -sde_chk.transition_log_prob(nxt_tv, st_tv, ctrl_tv).cpu().numpy()
            sc_df = float(h6_core.b1_pipeline._cycle_equal_mean(nll_tv, cv_sub, in_val_rng))
            cnd_df = (sc_df, 0 if np.isinf(float(lam_df)) else 1)
            if best_f_df is None or cnd_df < best_f_df:
                best_f_df = cnd_df
                sel_f_diff = float(lam_df)
        sel_fine_cfg[mode] = {"lam_nl": best_f_mdl["lam_nl"], "lam_diff": sel_f_diff, "inner_val_w46_mse": best_f_mdl["inner_val_w46_mse"]}

    # Inner selection of lam_nl for ItoSDE_Macro_h29_with_qhp
    arm3_cfg = prev_task["arms"]["Arm3_rrr_var2"]["config"]
    ds_sel = int(arm3_cfg["ds"])
    lam_sub = float(arm3_cfg["lambda_sub"])

    scaler_u_in = h6_core.b1_core.WeightedScaler.fit(y_perp_in[in_orig6], in_w6, "variance")
    u_all_in = scaler_u_in.transform(y_perp_in)
    u_hp_in_raw = u_all_in - h6_c2.compute_strictly_past_cycle_baseline(u_all_in, cycle_frames)
    u_hp_in = u_hp_in_raw - (in_w6 @ u_hp_in_raw[in_orig6])[None, :]
    r_qhp_in_tgt = np.concatenate([s_in[in_orig6 + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    # Fit W_hp against consistent VAR2 residual on in_orig6
    mu_var_in6 = h6_c1._propagate_k_step_x_means(
        A_d=var_in_cfg["A"], B_d=var_in_cfg["B"], G_d=var_in_cfg["G"], b_d=var_in_cfg["b"],
        state_all=s_in, u_nom=u_nom, origins=in_orig6, first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    w_hp_in_raw, _, _ = h6_slow._weighted_rrr_projection(u_hp_in[in_orig6], r_qhp_in_tgt - mu_var_in6, in_w6, lam_sub, ds_sel)
    w_hp_in = w_hp_in_raw / np.maximum(np.std(u_hp_in[in_orig6] @ w_hp_in_raw, axis=0, ddof=0), 1e-8)[None, :]
    q_hp_in = u_hp_in @ w_hp_in
    sq_in = np.column_stack((s_in, q_hp_in))
    d_sq = int(sq_in.shape[1])
    inp_sq_in1 = np.column_stack((sq_in[in_orig1], sq_in[in_orig1 - h6_core.H], drv_in1))
    m_sq_in = h6_core.b1_core.fit_conditional_gmm(inp_sq_in1, sq_in[in_orig1 + h6_core.H], in_w1, components=1, eta=float(arm3_cfg["eta"]))
    A_sq_in, B_sq_in, G_sq_in, b_sq_in, _, _ = h6_slow.extract_k1_generic_affine(m_sq_in, d_sq, 1.0)
    mu_sq_in1 = b_sq_in[None, :] + sq_in[in_orig1] @ A_sq_in.T + sq_in[in_orig1 - h6_core.H] @ B_sq_in.T + drv_in1 @ G_sq_in.T
    r_sq_in1 = sq_in[in_orig1 + h6_core.H] - mu_sq_in1
    best_qhp_nl: tuple[float, int, float] | None = None
    for lam_nl in h6_c4.NL_LAMBDA_GRID:
        rbf_sq = h6_c4.fit_zero_mean_bounded_rbf(inp_sq_in1, in_w1, r_sq_in1, float(lam_nl))
        cur, prv = sq_in[in_val6].copy(), sq_in[in_val6 - h6_core.H].copy()
        p6 = np.empty((in_val6.size, 18), dtype=np.float64)
        for j in range(h6_core.MACRO_STEPS):
            dj = drv_inv_steps[j]
            nxt = (
                b_sq_in[None, :] + cur @ A_sq_in.T + prv @ B_sq_in.T + dj @ G_sq_in.T
                + h6_c4.eval_bounded_rbf_np(rbf_sq, np.column_stack((cur, prv, dj)))
            )
            p6[:, 3 * j : 3 * (j + 1)] = nxt[:, :3]
            prv, cur = cur, nxt
        mse_v = h6_c4._cycle_equal_mse(tgt_in_val_s_w46, p6[:, 9:18], in_vcids6, in_val_rng)
        cnd = (mse_v, 1 if np.isinf(float(lam_nl)) else 0, -float(lam_nl) if np.isfinite(float(lam_nl)) else 0.0)
        if best_qhp_nl is None or cnd < best_qhp_nl:
            best_qhp_nl = cnd
            sel_qhp_lam_nl = float(lam_nl)

    # -------------------------------------------------------------------------
    # FINAL EVALUATION ON FROZEN PCA CHART & EXACT COMMON SUPPORT
    # -------------------------------------------------------------------------
    fin_fit_slice = slice(int(edges[0]), int(edges[fin_fit_rng[1]]))
    chart_fin = h6_core.b1_core.PCAChart(
        z_arc["pca_mean"], z_arc["pca_scale"], z_arc["pca_components"], z_arc["pca_eigenvalues"], int(rec["channels"])
    )
    x_fin = chart_fin.transform(y)
    y_perp_fin = h6_slow.compute_orthogonal_complement(y, chart_fin)

    orig_fit6, _, w_norm6 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    orig_fit1, _, w_norm1 = h6_c2.enumerate_guarded_origins(edges, fin_fit_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal1, cids_cal1, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=2 * h6_core.H, min_origin=min_origin)
    orig_cal6, cids_cal6, _ = h6_c2.enumerate_guarded_origins(edges, fin_cal_rng, future_offset=h6_core.FUTURE_FRAMES, min_origin=min_origin)
    test_origins, test_cids, _ = h6_c2.enumerate_guarded_origins(
        edges, fin_tst_rng, future_offset=h6_late.STRESS_FUTURE_FRAMES, min_origin=min_origin
    )
    if not np.array_equal(test_origins, z_arc["common_test_origins"]) or not np.array_equal(test_cids, z_arc["common_test_cycle_ids"]):
        raise h6_core.H6Failure(f"guarded test origins mismatch frozen archive in {record_id}_fold_{fold}", "support_failure")

    huber_fin = compute_causal_huber_decomposition(x_fin, fin_fit_slice, cycle_frames)
    s_fin = huber_fin["s"]
    o_fin = huber_fin["o"]
    b_x_fin = h6_c2.compute_strictly_past_cycle_baseline(x_fin, cycle_frames)

    # Consistent target & Raw PCA target on orig_cal6 and test_origins
    tgt_s_cal_w46 = np.concatenate([s_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_x_cal_w46 = np.concatenate([x_fin[orig_cal6 + j * h6_core.H] for j in (4, 5, 6)], axis=1)
    tgt_s_24 = np.concatenate([s_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    tgt_x_24 = np.concatenate([x_fin[test_origins + (j + 1) * h6_core.H] for j in range(h6_late.STRESS_STEPS)], axis=1)
    s_targets_by_win = {w: tgt_s_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}
    x_targets_by_win = {w: tgt_x_24[:, s0:s1] for w, (s0, s1) in WINDOWS.items()}

    # Coupled Huber anchor model & OU baseline anchor (both strictly fitted on fin_fit orig_fit1)
    ou_model = fit_ou_anchor_model(o_fin, orig_fit1, w_norm1)
    q_o_coup, cov_o_coup18 = fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_core.MACRO_STEPS,
    )
    _, cov_o_coup24 = fit_coupled_huber_anchor_cov(
        o_arr=o_fin, s_arr=s_fin, thr=huber_fin["thr"], alpha=huber_fin["alpha"],
        orig_fit1=orig_fit1, w_norm1=w_norm1, steps=h6_late.STRESS_STEPS,
    )

    # Fit joint consistent state (s, q_hp) for Part A + Part B 5th arm
    scaler_u_fin = h6_core.b1_core.WeightedScaler.fit(y_perp_fin[orig_fit6], w_norm6, "variance")
    u_all_fin = scaler_u_fin.transform(y_perp_fin)
    u_hp_fin_raw = u_all_fin - h6_c2.compute_strictly_past_cycle_baseline(u_all_fin, cycle_frames)
    u_hp_fin_mean = w_norm6 @ u_hp_fin_raw[orig_fit6]
    u_hp_fin = u_hp_fin_raw - u_hp_fin_mean[None, :]

    # Model 1: VAR2_h29 on consistent s_fin
    drv_fin1 = h6_core.b1_pipeline.driver_features(u_nom, orig_fit1, h6_core.H, first_frame, half_period)
    drv_cal1 = h6_core.b1_pipeline.driver_features(u_nom, orig_cal1, h6_core.H, first_frame, half_period)
    inp_s_fin1 = np.column_stack((s_fin[orig_fit1], s_fin[orig_fit1 - h6_core.H], drv_fin1))
    m_var_s = h6_core.b1_core.fit_conditional_gmm(inp_s_fin1, s_fin[orig_fit1 + h6_core.H], w_norm1, components=1, eta=sel_var_eta)
    A_s, B_s, G_s, b_s, Qu_s, rho_s = h6_slow.extract_k1_generic_affine(m_var_s, 3, 1.0)
    mu_var_cal1 = b_s[None, :] + s_fin[orig_cal1] @ A_s.T + s_fin[orig_cal1 - h6_core.H] @ B_s.T + drv_cal1 @ G_s.T
    t_var_1step, _ = h6_slow._select_temp_cov(s_fin[orig_cal1 + h6_core.H], mu_var_cal1, Qu_s, cids_cal1, fin_cal_rng, "C5_VAR_T1")
    q_var_s_1step = h6_core.b1_core._require_spd(float(t_var_1step) * Qu_s, "C5_VAR q_1step")
    _, cov24_s_1step = h6_late.propagate_var2_k_step_generic(
        A_s, B_s, q_var_s_1step, np.zeros(3), np.zeros(3), np.zeros((h6_late.STRESS_STEPS, 3)), h6_late.STRESS_STEPS
    )
    mu_var_s_cal18 = h6_c1._propagate_k_step_x_means(
        A_d=A_s, B_d=B_s, G_d=G_s, b_d=b_s, state_all=s_fin, u_nom=u_nom, origins=orig_cal6,
        first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    kappa_var_s, _ = h6_slow._select_temp_cov(
        tgt_s_cal_w46, mu_var_s_cal18[:, 9:18], cov24_s_1step[9:18, 9:18], cids_cal6, fin_cal_rng, "C5_VAR_kappa_s"
    )
    cov24_s_c1 = h6_core.b1_core._require_spd(float(kappa_var_s) * cov24_s_1step, "C5_VAR cov24_s_c1")

    mu_var_s_tst24 = h6_c1._propagate_k_step_x_means(
        A_d=A_s, B_d=B_s, G_d=G_s, b_d=b_s, state_all=s_fin, u_nom=u_nom, origins=test_origins,
        first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
    )
    # Coupled Huber anchor covariance & mean rollout for Gaussian VAR2_h29 Track 2 reconstruction
    o_hat_var_cal18 = predict_coupled_huber_paths(
        o0=o_fin[orig_cal6], s0=s_fin[orig_cal6], s_traj=mu_var_s_cal18,
        thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_core.MACRO_STEPS,
    )
    o_hat_var_tst24 = predict_coupled_huber_paths(
        o0=o_fin[test_origins], s0=s_fin[test_origins], s_traj=mu_var_s_tst24,
        thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_late.STRESS_STEPS,
    )
    cov18_x_base_var = cov24_s_1step[:18, :18] + cov_o_coup18
    kappa_var_x, _ = h6_slow._select_temp_cov(
        tgt_x_cal_w46, mu_var_s_cal18[:, 9:18] + o_hat_var_cal18[:, 9:18], cov18_x_base_var[9:18, 9:18],
        cids_cal6, fin_cal_rng, "C5_VAR_kappa_x"
    )
    cov24_x_var = h6_core.b1_core._require_spd(float(kappa_var_x) * (cov24_s_1step + cov_o_coup24), "C5_VAR cov24_x")

    models_out: dict[str, Any] = {}
    models_out["VAR2_h29"] = {
        "config": {"eta": sel_var_eta, "rho": float(rho_s), "T_1step": float(t_var_1step), "kappa_s": float(kappa_var_s), "kappa_x": float(kappa_var_x), "anchor_mode": "coupled_huber"},
        "consistent_space": {
            "windows_c1": _evaluate_gaussian_track(
                targets_by_win=s_targets_by_win, means_24=mu_var_s_tst24, cov_24=cov24_s_c1,
                origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
                record_id=record_id, fold=fold, model_tag="C5_VAR2_h29_s",
            ),
        },
        "reconstructed_original_space": {
            "windows_c1": _evaluate_gaussian_track(
                targets_by_win=x_targets_by_win, means_24=mu_var_s_tst24 + o_hat_var_tst24, cov_24=cov24_x_var,
                origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
                record_id=record_id, fold=fold, model_tag="C5_VAR2_h29_x",
            ),
        },
    }

    # Build W_hp on consistent s_fin residuals for q_hp arm & Part A audit
    mu_var_s_fit18 = h6_c1._propagate_k_step_x_means(
        A_d=A_s, B_d=B_s, G_d=G_s, b_d=b_s, state_all=s_fin, u_nom=u_nom, origins=orig_fit6,
        first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
    )
    tgt_s_fit18 = np.concatenate([s_fin[orig_fit6 + (j + 1) * h6_core.H] for j in range(h6_core.MACRO_STEPS)], axis=1)
    w_hp_raw, _, _ = h6_slow._weighted_rrr_projection(u_hp_fin[orig_fit6], tgt_s_fit18 - mu_var_s_fit18, w_norm6, lam_sub, ds_sel)
    w_hp_fin = w_hp_raw / np.maximum(np.std(u_hp_fin[orig_fit6] @ w_hp_raw, axis=0, ddof=0), 1e-8)[None, :]
    q_hp_fin = u_hp_fin @ w_hp_fin
    sq_fin = np.column_stack((s_fin, q_hp_fin))

    # Part A: State Consistency Audit across raw, boxcar, robust_huber, robust_huber_with_qhp
    part_a_audit = _part_a_state_consistency_audit(
        state_dict={
            "raw": x_fin,
            "boxcar": x_fin - b_x_fin,
            "robust_huber": s_fin,
            "robust_huber_with_qhp": sq_fin,
        },
        u_nom=u_nom, edges=edges, fin_fit_rng=fin_fit_rng, fin_cal_rng=fin_cal_rng,
        test_origins=test_origins, first_frame=first_frame, half_period=half_period, min_origin=min_origin,
    )

    # Helper for particle model calibration + consistent & reconstructed evaluation (strict memory release!)
    def _calibrate_and_score_macro_sde(
        *,
        name: str,
        state_arr: np.ndarray,
        A_l: np.ndarray,
        B_l: np.ndarray,
        G_l: np.ndarray,
        b_l: np.ndarray,
        lam_nl: float,
        lam_diff: float,
        eval_dim: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        d_st = int(state_arr.shape[1])
        inp_f = np.column_stack((state_arr[orig_fit1], state_arr[orig_fit1 - h6_core.H], drv_fin1))
        mu_f = b_l[None, :] + state_arr[orig_fit1] @ A_l.T + state_arr[orig_fit1 - h6_core.H] @ B_l.T + drv_fin1 @ G_l.T
        rbf_m = h6_c4.fit_zero_mean_bounded_rbf(inp_f, w_norm1, state_arr[orig_fit1 + h6_core.H] - mu_f, float(lam_nl))
        e_f = state_arr[orig_fit1 + h6_core.H] - (mu_f + h6_c4.eval_bounded_rbf_np(rbf_m, inp_f))
        q_f = h6_core.b1_core._require_spd((e_f.T @ (w_norm1[:, None] * e_f)) + 1e-6 * np.eye(d_st), f"{name}_qf")
        diff_m = h6_c4.fit_bounded_heteroskedastic_diff(inp_f, w_norm1, e_f, q_f, float(lam_diff), rbf_m, state_dim=d_st)

        # 1-step temperature calibrated on 3D consistent state marginal s_fin
        inp_c = np.column_stack((state_arr[orig_cal1], state_arr[orig_cal1 - h6_core.H], drv_cal1))
        mu_c3 = (b_l[None, :] + state_arr[orig_cal1] @ A_l.T + state_arr[orig_cal1 - h6_core.H] @ B_l.T + drv_cal1 @ G_l.T + h6_c4.eval_bounded_rbf_np(rbf_m, inp_c))[:, :3]
        t_1s, _ = h6_slow._select_temp_cov(s_fin[orig_cal1 + h6_core.H], mu_c3, q_f[:3, :3], cids_cal1, fin_cal_rng, f"{name}_T1")
        q_1s = h6_core.b1_core._require_spd(float(t_1s) * q_f, f"{name}_q1s")

        sde_k1, _ = h6_c4.build_macro_controlled_sde(
            A_lin=A_l, B_lin=B_l, G_lin=G_l, b_lin=b_l, rbf_model=rbf_m, diff_model=diff_m, Q_1step=q_1s, dt=1.0, kappa=1.0
        )
        cal_r = h6_c4.rollout_macro_controlled_sde_particles(
            sde=sde_k1, state_all=state_arr, u_nom=u_nom, origins=orig_cal6,
            first_frame=first_frame, half_period=half_period, steps=h6_core.MACRO_STEPS,
            draws_per_block=MACRO_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
            model_tag=name, seed_stream="cal_k1", eval_dim=eval_dim,
        )
        kappa_s, nll_s_k1, nll_s_c1 = h6_c4.select_c1_kappa_from_particles(
            cal_targets_w46=tgt_s_cal_w46, cal_pooled_w46=cal_r["pooled"][:, :, 9:18],
            cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label=f"{name}_kappa_s",
        )
        # Estimate scalar kappa_x on orig_cal6 raw x targets via path-coupled Huber anchor reconstruction
        cal_x = _reconstruct_x_from_consistent_particles(
            s_pooled=cal_r["pooled"], s_ode_mean=cal_r["ode_mean"],
            o0=o_fin[orig_cal6], s0=s_fin[orig_cal6],
            thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_core.MACRO_STEPS,
            cov_o_full=cov_o_coup18, record_id=record_id, fold=fold, model_tag=name, seed_stream="cal_x",
        )
        kappa_x, nll_x_k1, nll_x_c1 = h6_c4.select_c1_kappa_from_particles(
            cal_targets_w46=tgt_x_cal_w46, cal_pooled_w46=cal_x["pooled"][:, :, 9:18],
            cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label=f"{name}_kappa_x",
        )
        del cal_r, cal_x
        gc.collect()

        sde_cs, _ = h6_c4.build_macro_controlled_sde(
            A_lin=A_l, B_lin=B_l, G_lin=G_l, b_lin=b_l, rbf_model=rbf_m, diff_model=diff_m, Q_1step=q_1s, dt=1.0, kappa=kappa_s
        )
        tst_s = h6_c4.rollout_macro_controlled_sde_particles(
            sde=sde_cs, state_all=state_arr, u_nom=u_nom, origins=test_origins,
            first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
            draws_per_block=MACRO_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
            model_tag=name, seed_stream="tst_s", eval_dim=eval_dim,
        )
        win_s = h6_c4.evaluate_particle_windows(
            draws_a=tst_s["draws_a"], draws_b=tst_s["draws_b"], ode_mean=tst_s["ode_mean"],
            targets_by_win=s_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
        )
        del tst_s
        gc.collect()

        sde_cx, _ = h6_c4.build_macro_controlled_sde(
            A_lin=A_l, B_lin=B_l, G_lin=G_l, b_lin=b_l, rbf_model=rbf_m, diff_model=diff_m, Q_1step=q_1s, dt=1.0, kappa=kappa_x
        )
        tst_sx = h6_c4.rollout_macro_controlled_sde_particles(
            sde=sde_cx, state_all=state_arr, u_nom=u_nom, origins=test_origins,
            first_frame=first_frame, half_period=half_period, steps=h6_late.STRESS_STEPS,
            draws_per_block=MACRO_DRAWS_PER_BLOCK, record_id=record_id, fold=fold,
            model_tag=name, seed_stream="tst_x", eval_dim=eval_dim,
        )
        tst_x = _reconstruct_x_from_consistent_particles(
            s_pooled=tst_sx["pooled"], s_ode_mean=tst_sx["ode_mean"],
            o0=o_fin[test_origins], s0=s_fin[test_origins],
            thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_late.STRESS_STEPS,
            cov_o_full=cov_o_coup24, record_id=record_id, fold=fold, model_tag=name, seed_stream="tst_x",
            kappa_o_scale=kappa_x, in_place=True,
        )
        del tst_sx
        win_x = h6_c4.evaluate_particle_windows(
            draws_a=tst_x["draws_a"], draws_b=tst_x["draws_b"], ode_mean=tst_x["ode_mean"],
            targets_by_win=x_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
        )
        del tst_x
        gc.collect()

        summary = {
            "config": {
                "state_dim": d_st,
                "lambda_nl": h6_c4._finite_or_none(lam_nl),
                "nl_active": bool(np.isfinite(lam_nl)),
                "lambda_diff": h6_c4._finite_or_none(lam_diff),
                "hetero_diff_active": bool(np.isfinite(lam_diff)),
                "T_1step": float(t_1s), "kappa_s": float(kappa_s), "kappa_x": float(kappa_x),
                "cal_s_nll_k1": float(nll_s_k1), "cal_s_nll_c1": float(nll_s_c1),
                "cal_x_nll_k1": float(nll_x_k1), "cal_x_nll_c1": float(nll_x_c1),
                "sde_contract": {"state_dim": d_st, "control_dim": d_st + int(G_l.shape[1]), "dt": 1.0, "diffusion_kind": "covariance_rate"},
            },
            "consistent_space": {"windows_c1": win_s},
            "reconstructed_original_space": {"windows_c1": win_x},
        }
        ops = {
            f"{name}_A": A_l, f"{name}_B": B_l, f"{name}_G": G_l, f"{name}_b": b_l,
            f"{name}_Q_1step": q_1s, f"{name}_kappa_s": np.array([kappa_s]), f"{name}_kappa_x": np.array([kappa_x]),
            f"{name}_rbf_z_mean": rbf_m["z_mean"], f"{name}_rbf_z_scale": rbf_m["z_scale"],
            f"{name}_rbf_centers": rbf_m["centers"], f"{name}_rbf_ell": np.array([rbf_m["ell"]]),
            f"{name}_rbf_phi_mean": rbf_m["phi_mean"], f"{name}_rbf_w_nl": rbf_m["w_nl"],
            f"{name}_rbf_clip_scale": rbf_m["clip_scale"], f"{name}_rbf_lam": np.array([lam_nl]),
            f"{name}_diff_phi_mean": diff_m["phi_mean"], f"{name}_diff_phi_scale": diff_m["phi_scale"],
            f"{name}_diff_w": diff_m["w_diff"], f"{name}_diff_log_norm_shift": np.array([diff_m["log_norm_shift"]]),
            f"{name}_diff_lam": np.array([lam_diff]),
        }
        return summary, ops

    # Model 2: ItoSDE_Macro_h29
    models_out["ItoSDE_Macro_h29"], h29_ops = _calibrate_and_score_macro_sde(
        name="ItoSDE_Macro_h29", state_arr=s_fin, A_l=A_s, B_l=B_s, G_l=G_s, b_l=b_s,
        lam_nl=sel_h29_lam_nl, lam_diff=sel_h29_lam_diff, eval_dim=3,
    )

    # Models 3 & 4: ItoSDE_Fine_dt5 & ItoSDE_Fine_dt1 via ControlledSDE continuous rate generator
    fine_ops: dict[str, Any] = {}
    for arm_name, mode, dt_tr, draws_k in (
        ("ItoSDE_Fine_dt5", "dt5", 5, FINE_DT5_DRAWS_PER_BLOCK),
        ("ItoSDE_Fine_dt1", "dt1", 1, FINE_DT1_DRAWS_PER_BLOCK),
    ):
        cfg_f = sel_fine_cfg[mode]
        mdl_f = fit_fine_step_rate_sde(
            s_arr=s_fin, u_nom=u_nom, edges=edges, fit_cycles=fin_fit_rng, cal_cycles=fin_cal_rng,
            first_frame=first_frame, half_period=half_period, min_origin=min_origin,
            dt_train=dt_tr, lam_nl=cfg_f["lam_nl"], lam_diff=cfg_f["lam_diff"],
        )
        cal_rf = _rollout_fine_sde_substeps(
            model=mdl_f, s_arr=s_fin, u_nom=u_nom, origins=orig_cal6,
            first_frame=first_frame, half_period=half_period, macro_steps=h6_core.MACRO_STEPS, mode=mode,
            draws_per_block=draws_k, kappa=1.0, record_id=record_id, fold=fold, seed_stream="cal_k1",
        )
        kappa_fs, nll_fs_k1, nll_fs_c1 = _select_extended_kappa_from_particles(
            cal_targets_w46=tgt_s_cal_w46, cal_pooled_w46=cal_rf["pooled"][:, :, 9:18],
            cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label=f"{arm_name}_kappa_s",
        )
        cal_fx = _reconstruct_x_from_consistent_particles(
            s_pooled=cal_rf["pooled"], s_ode_mean=cal_rf["ode_mean"],
            o0=o_fin[orig_cal6], s0=s_fin[orig_cal6],
            thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_core.MACRO_STEPS,
            cov_o_full=cov_o_coup18, record_id=record_id, fold=fold, model_tag=arm_name, seed_stream="cal_x",
            in_place=True,
        )
        kappa_fx, nll_fx_k1, nll_fx_c1 = _select_extended_kappa_from_particles(
            cal_targets_w46=tgt_x_cal_w46, cal_pooled_w46=cal_fx["pooled"][:, :, 9:18],
            cids_cal6=cids_cal6, fin_cal_rng=fin_cal_rng, label=f"{arm_name}_kappa_x",
        )
        del cal_rf, cal_fx
        gc.collect()

        tst_fs = _rollout_fine_sde_substeps(
            model=mdl_f, s_arr=s_fin, u_nom=u_nom, origins=test_origins,
            first_frame=first_frame, half_period=half_period, macro_steps=h6_late.STRESS_STEPS, mode=mode,
            draws_per_block=draws_k, kappa=kappa_fs, record_id=record_id, fold=fold, seed_stream="tst_s",
        )
        win_fs = h6_c4.evaluate_particle_windows(
            draws_a=tst_fs["draws_a"], draws_b=tst_fs["draws_b"], ode_mean=tst_fs["ode_mean"],
            targets_by_win=s_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
        )
        del tst_fs
        gc.collect()

        tst_fsx = _rollout_fine_sde_substeps(
            model=mdl_f, s_arr=s_fin, u_nom=u_nom, origins=test_origins,
            first_frame=first_frame, half_period=half_period, macro_steps=h6_late.STRESS_STEPS, mode=mode,
            draws_per_block=draws_k, kappa=kappa_fx, record_id=record_id, fold=fold, seed_stream="tst_x",
        )
        tst_fx = _reconstruct_x_from_consistent_particles(
            s_pooled=tst_fsx["pooled"], s_ode_mean=tst_fsx["ode_mean"],
            o0=o_fin[test_origins], s0=s_fin[test_origins],
            thr=huber_fin["thr"], alpha=huber_fin["alpha"], steps=h6_late.STRESS_STEPS,
            cov_o_full=cov_o_coup24, record_id=record_id, fold=fold, model_tag=arm_name, seed_stream="tst_x",
            kappa_o_scale=kappa_fx, in_place=True,
        )
        del tst_fsx
        win_fx = h6_c4.evaluate_particle_windows(
            draws_a=tst_fx["draws_a"], draws_b=tst_fx["draws_b"], ode_mean=tst_fx["ode_mean"],
            targets_by_win=x_targets_by_win, origins=test_origins, cycle_ids=test_cids, cycle_range=fin_tst_rng,
        )
        del tst_fx
        gc.collect()

        models_out[arm_name] = {
            "config": {
                "dt_train": dt_tr, "substeps_per_macro_block": list(FINE_SUBSTEPS_DT5) if mode == "dt5" else [1] * h6_core.H,
                "total_steps_W46": 36 if mode == "dt5" else 174, "total_steps_W68": 48 if mode == "dt5" else 232,
                "lambda_nl": h6_c4._finite_or_none(cfg_f["lam_nl"]),
                "nl_active": bool(np.isfinite(cfg_f["lam_nl"])),
                "lambda_diff": h6_c4._finite_or_none(cfg_f["lam_diff"]),
                "hetero_diff_active": bool(np.isfinite(cfg_f["lam_diff"])),
                "T_1step": float(mdl_f["t_1step"]), "kappa_s": float(kappa_fs), "kappa_x": float(kappa_fx),
                "cal_s_nll_k1": float(nll_fs_k1), "cal_s_nll_c1": float(nll_fs_c1),
                "cal_x_nll_k1": float(nll_fx_k1), "cal_x_nll_c1": float(nll_fx_c1),
                "draws_per_block": draws_k,
                "sde_contract": {"state_dim": 3, "control_dim": 13, "dt": float(dt_tr), "diffusion_kind": "covariance_rate"},
            },
            "consistent_space": {"windows_c1": win_fs},
            "reconstructed_original_space": {"windows_c1": win_fx},
        }
        rbf_f = mdl_f["rbf_model"]
        diff_f = mdl_f["diff_model"]
        fine_ops[f"{arm_name}_A_rate"] = mdl_f["A_lin_rate"]
        fine_ops[f"{arm_name}_B_vel_rate"] = mdl_f["B_vel_rate"]
        fine_ops[f"{arm_name}_G_drv_rate"] = mdl_f["G_drv_rate"]
        fine_ops[f"{arm_name}_b_rate"] = mdl_f["b_lin_rate"]
        fine_ops[f"{arm_name}_Q_rate_1step"] = mdl_f["q_rate_1step"]
        fine_ops[f"{arm_name}_kappa_s"] = np.array([kappa_fs])
        fine_ops[f"{arm_name}_kappa_x"] = np.array([kappa_fx])
        fine_ops[f"{arm_name}_rbf_z_mean"] = rbf_f["z_mean"]
        fine_ops[f"{arm_name}_rbf_z_scale"] = rbf_f["z_scale"]
        fine_ops[f"{arm_name}_rbf_centers"] = rbf_f["centers"]
        fine_ops[f"{arm_name}_rbf_ell"] = np.array([rbf_f["ell"]])
        fine_ops[f"{arm_name}_rbf_phi_mean"] = rbf_f["phi_mean"]
        fine_ops[f"{arm_name}_rbf_w_nl"] = rbf_f["w_nl"]
        fine_ops[f"{arm_name}_rbf_clip_scale"] = rbf_f["clip_scale"]
        fine_ops[f"{arm_name}_rbf_lam"] = np.array([cfg_f["lam_nl"]])
        fine_ops[f"{arm_name}_diff_phi_mean"] = diff_f["phi_mean"]
        fine_ops[f"{arm_name}_diff_phi_scale"] = diff_f["phi_scale"]
        fine_ops[f"{arm_name}_diff_w"] = diff_f["w_diff"]
        fine_ops[f"{arm_name}_diff_log_norm_shift"] = np.array([diff_f["log_norm_shift"]])
        fine_ops[f"{arm_name}_diff_lam"] = np.array([cfg_f["lam_diff"]])

    # Model 5: ItoSDE_Macro_h29_with_qhp on consistent (s_fin, q_hp_fin)
    inp_sq_fin1 = np.column_stack((sq_fin[orig_fit1], sq_fin[orig_fit1 - h6_core.H], drv_fin1))
    m_sq_fin = h6_core.b1_core.fit_conditional_gmm(inp_sq_fin1, sq_fin[orig_fit1 + h6_core.H], w_norm1, components=1, eta=float(arm3_cfg["eta"]))
    A_sq, B_sq, G_sq, b_sq, _, _ = h6_slow.extract_k1_generic_affine(m_sq_fin, d_sq, 1.0)
    models_out["ItoSDE_Macro_h29_with_qhp"], qhp_ops = _calibrate_and_score_macro_sde(
        name="ItoSDE_Macro_h29_with_qhp", state_arr=sq_fin, A_l=A_sq, B_l=B_sq, G_l=G_sq, b_l=b_sq,
        lam_nl=sel_qhp_lam_nl, lam_diff=sel_h29_lam_diff, eval_dim=3,
    )

    # Paired contrasts in BOTH consistent space and reconstructed original PCA space
    c_start, c_stop = int(fin_tst_rng[0]), int(fin_tst_rng[1])
    cycle_keys = [str(c) for c in range(c_start, c_stop)]
    arm1_c1 = c1_task["arms_C1"]["Arm1_state_h"]["windows"]
    arm3_c1 = c1_task["arms_C1"]["Arm3_rrr_var2"]["windows"]
    c4_semi_c1 = c4_task["arms"]["C4_semiparam_ito_3d"]["windows_c1"]

    contrasts_s: dict[str, Any] = {}
    contrasts_x: dict[str, Any] = {}
    var_s = models_out["VAR2_h29"]["consistent_space"]["windows_c1"]
    macro_s = models_out["ItoSDE_Macro_h29"]["consistent_space"]["windows_c1"]
    for w in ("W_46", "W_68"):
        cs_w: dict[str, Any] = {}
        cx_w: dict[str, Any] = {}
        for m in ("ItoSDE_Macro_h29", "ItoSDE_Fine_dt5", "ItoSDE_Fine_dt1", "ItoSDE_Macro_h29_with_qhp"):
            cs_w[f"{m}__minus__VAR2_h29"] = h6_late._paired_diff(
                models_out[m]["consistent_space"]["windows_c1"][w], var_s[w], cycle_keys
            )
        cs_w["ItoSDE_Fine_dt1__minus__ItoSDE_Macro_h29"] = h6_late._paired_diff(
            models_out["ItoSDE_Fine_dt1"]["consistent_space"]["windows_c1"][w], macro_s[w], cycle_keys
        )
        cs_w["ItoSDE_Fine_dt5__minus__ItoSDE_Macro_h29"] = h6_late._paired_diff(
            models_out["ItoSDE_Fine_dt5"]["consistent_space"]["windows_c1"][w], macro_s[w], cycle_keys
        )
        cs_w["ItoSDE_Macro_h29_with_qhp__minus__ItoSDE_Macro_h29"] = h6_late._paired_diff(
            models_out["ItoSDE_Macro_h29_with_qhp"]["consistent_space"]["windows_c1"][w], macro_s[w], cycle_keys
        )
        for m in PART_B_MODELS:
            mw_x = models_out[m]["reconstructed_original_space"]["windows_c1"][w]
            cx_w[f"{m}__minus__Arm1_C1"] = h6_late._paired_diff(mw_x, arm1_c1[w], cycle_keys)
            cx_w[f"{m}__minus__Arm3_C1"] = h6_late._paired_diff(mw_x, arm3_c1[w], cycle_keys)
            cx_w[f"{m}__minus__C4_semiparam_ito_3d"] = h6_late._paired_diff(mw_x, c4_semi_c1[w], cycle_keys)
        cx_w["ItoSDE_Fine_dt1__minus__VAR2_h29_recon"] = h6_late._paired_diff(
            models_out["ItoSDE_Fine_dt1"]["reconstructed_original_space"]["windows_c1"][w],
            models_out["VAR2_h29"]["reconstructed_original_space"]["windows_c1"][w],
            cycle_keys,
        )
        contrasts_s[w] = cs_w
        contrasts_x[w] = cx_w

    # Save complete C5 operator archive
    models_dir.mkdir(parents=True, exist_ok=True)
    out_npz = models_dir / f"record_{record_id}_fold_{fold}_c5_operators.npz"
    npz_payload: dict[str, Any] = {
        "pca_mean": np.asarray(z_arc["pca_mean"], dtype=np.float64),
        "pca_scale": np.asarray(z_arc["pca_scale"], dtype=np.float64),
        "pca_components": np.asarray(z_arc["pca_components"], dtype=np.float64),
        "pca_eigenvalues": np.asarray(z_arc["pca_eigenvalues"], dtype=np.float64),
        "huber_sig_fit": huber_fin["sig_fit"],
        "huber_thr": huber_fin["thr"],
        "huber_alpha": np.array([huber_fin["alpha"]], dtype=np.float64),
        "ou_mu_o": ou_model["mu_o"],
        "ou_rho_o": ou_model["rho_o"],
        "ou_q_o": ou_model["q_o"],
        "coupled_q_o": q_o_coup,
        "var_s_A": A_s, "var_s_B": B_s, "var_s_G": G_s, "var_s_b": b_s,
        "var_s_Q_1step": q_var_s_1step,
        "var_s_kappa_s": np.array([kappa_var_s], dtype=np.float64),
        "var_s_kappa_x": np.array([kappa_var_x], dtype=np.float64),
        "qhp_W_hp": w_hp_fin,
        "qhp_scaler_u_mean": np.asarray(scaler_u_fin.mean, dtype=np.float64),
        "qhp_scaler_u_scale": np.asarray(scaler_u_fin.scale, dtype=np.float64),
        "qhp_u_hp_mean": u_hp_fin_mean,
        "cycle_frames_L_r": np.array([int(cycle_frames)], dtype=np.int64),
        "common_test_origins": test_origins,
        "common_test_cycle_ids": test_cids,
    }
    npz_payload.update(h29_ops)
    npz_payload.update(fine_ops)
    npz_payload.update(qhp_ops)
    np.savez_compressed(out_npz, **npz_payload)

    return {
        "record_id": record_id,
        "fold": int(fold),
        "cohort_role": "exploratory_replication" if record_id in h6_late.REPLICATION_RECORDS else "reference_baseline",
        "test_cycles": list(fin_tst_rng),
        "common_test_origin_count": int(test_origins.size),
        "operator_archive": {
            "path": out_npz.relative_to(h6_core.ROOT).as_posix(),
            "sha256": h6_core.sha256_file(out_npz),
            "bytes": int(out_npz.stat().st_size),
        },
        "huber_config": {"alpha": float(huber_fin["alpha"]), "tau_cycles": 1.0, "clip_sigma": 1.5},
        "part_a_consistency_audit": part_a_audit,
        "part_b_models": models_out,
        "contrasts_consistent_space": contrasts_s,
        "contrasts_reconstructed_space": contrasts_x,
    }


def _summarize_c5_cohort(tasks: Mapping[str, Any], role: str) -> dict[str, Any]:
    keys = [k for k, v in tasks.items() if v["cohort_role"] == role]
    n_t = len(keys)

    part_a_sum: dict[str, Any] = {}
    for mode in STATE_AUDIT_MODES:
        rows = [tasks[k]["part_a_consistency_audit"][mode] for k in keys]
        part_a_sum[mode] = {
            metric: float(np.mean([r[metric] for r in rows]))
            for metric in rows[0] if isinstance(rows[0][metric], (int, float)) and metric != "state_dim"
        }

    def _agg_models(track_key: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m in PART_B_MODELS:
            out[m] = {"windows": {}}
            for w in WINDOWS:
                eqs = [tasks[k]["part_b_models"][m][track_key]["windows_c1"][w]["cycle_equal_summary"] for k in keys]
                out[m]["windows"][w] = {
                    "mean_trace_S_E": float(np.mean([e["mean_error"]["trace_S_E"] for e in eqs])),
                    "mean_trace_D_mean": float(np.mean([e["mean_error"]["trace_D_mean"] for e in eqs])),
                    "mean_trace_centered": float(np.mean([e["mean_error"]["trace_centered"] for e in eqs])),
                    "mean_es_c1": float(np.mean([e["es_mean"] for e in eqs])),
                    "mean_nll_c1": float(np.mean([e["calibration"]["nll_mean"] for e in eqs])),
                    "mean_cov90_c1": float(np.mean([e["calibration"]["coverage_90"] for e in eqs])),
                }
        return out

    def _agg_contrasts(contrast_key: str) -> dict[str, Any]:
        sample_c = tasks[keys[0]][contrast_key]
        out: dict[str, Any] = {}
        for w in ("W_46", "W_68"):
            out[w] = {}
            for cname in sample_c[w]:
                dse = [float(tasks[k][contrast_key][w][cname]["cycle_equal_delta_trace_S_E"]) for k in keys]
                des = [float(tasks[k][contrast_key][w][cname]["cycle_equal_delta_es_mean"]) for k in keys]
                dnll = [float(tasks[k][contrast_key][w][cname]["cycle_equal_delta_nll_mean"]) for k in keys]
                out[w][cname] = {
                    "se_neg_tasks": int(sum(1 for x in dse if x < 0.0)),
                    "es_neg_tasks": int(sum(1 for x in des if x < 0.0)),
                    "nll_neg_tasks": int(sum(1 for x in dnll if x < 0.0)),
                    "mean_delta_trace_S_E": float(np.mean(dse)),
                    "mean_delta_es": float(np.mean(des)),
                    "mean_delta_nll": float(np.mean(dnll)),
                    "per_task_delta_trace_S_E": {k: float(tasks[k][contrast_key][w][cname]["cycle_equal_delta_trace_S_E"]) for k in keys},
                    "per_task_delta_es": {k: float(tasks[k][contrast_key][w][cname]["cycle_equal_delta_es_mean"]) for k in keys},
                }
        return out

    return {
        "task_keys": keys,
        "n_tasks": n_t,
        "part_a_consistency_audit": part_a_sum,
        "consistent_space_models": _agg_models("consistent_space"),
        "reconstructed_space_models": _agg_models("reconstructed_original_space"),
        "contrasts_consistent_space": _agg_contrasts("contrasts_consistent_space"),
        "contrasts_reconstructed_space": _agg_contrasts("contrasts_reconstructed_space"),
    }


def run_c5_ito_consistent_state(
    replication_path: Path = h6_c2.DEFAULT_REPLICATION_RESULTS,
    c1_path: Path = h6_c2.DEFAULT_C1_RESULTS,
    c4_path: Path = h6_c4.DEFAULT_C4_RESULTS,
    output_path: Path = DEFAULT_C5_RESULTS,
    models_dir: Path = C5_MODELS_DIR,
) -> dict[str, Any]:
    """Run C5 Path 2 consistent-state audit & multi-scale Ito SDE experiment across all 10 tasks."""
    prev_results = h6_core.strict_json_load(replication_path)
    c1_results = h6_core.strict_json_load(c1_path)
    c4_results = h6_core.strict_json_load(c4_path)
    b1_proto = h6_core.strict_json_load(h6_core.ROOT / "experiments" / "toyoshima_state_kernel_b1_design" / "model_protocol.json")
    manifest_rows = h6_late.load_manifest_records()
    records_loaded = {rid: h6_late.load_verified_record(rid, manifest_rows[rid], b1_proto) for rid in h6_late.ALL_RECORDS}

    tasks: dict[str, Any] = {}
    for rid in h6_late.ALL_RECORDS:
        for fold in h6_late.OUTER_FOLDS:
            key = f"{rid}_fold_{fold}"
            print(f"[H6-C5] Running {key}...", flush=True)
            tasks[key] = evaluate_c5_task(
                rec=records_loaded[rid],
                b1_proto=b1_proto,
                prev_task=prev_results["tasks"][key],
                c1_task=c1_results["tasks"][key],
                c4_task=c4_results["tasks"][key],
                fold=fold,
                models_dir=models_dir,
            )

    payload = {
        "schema": "omp.toyoshima.rollout_h6_c5_ito_consistent_state.v1",
        "status": "ok",
        "path_role": "Path 2: Causal Huber consistent fast state s_t = x_t - o_t + VAR(2) vs multi-scale Ito SDE (h=29, dt=5/4, dt=1)",
        "primary_mean_criterion": "W_46 total MSE tr(S_E) in both consistent fast space s_t and reconstructed original PCA space x_t",
        "stress_test_window": "W_68 (H8 extrapolation)",
        "operator_archives_dir": models_dir.relative_to(h6_core.ROOT).as_posix(),
        "exploratory_replication_records": list(h6_late.REPLICATION_RECORDS),
        "reference_records": list(h6_late.REFERENCE_RECORDS),
        "cohort_summaries": {
            "exploratory_replication": _summarize_c5_cohort(tasks, "exploratory_replication"),
            "reference_baseline": _summarize_c5_cohort(tasks, "reference_baseline"),
        },
        "tasks": tasks,
    }
    output_path.write_text(
        json.dumps(h6_core.json_safe(payload), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    payload = run_c5_ito_consistent_state()
    for role in ("exploratory_replication", "reference_baseline"):
        cs = payload["cohort_summaries"][role]
        print(f"=== C5 {role} (n={cs['n_tasks']}) ===")
        print("-- Part A Consistency Audit --")
        for mode in STATE_AUDIT_MODES:
            pa = cs["part_a_consistency_audit"][mode]
            print(
                f"  {mode:22s}: tst_shift_z={pa['test_marginal_shift_mean_z']:.3f}, "
                f"field_gap_fc={pa['drift_field_gap_fit_cal_rel_rms']:.4f}, "
                f"semigroup_h29={pa['semigroup_h29_dt1_vs_macro_rel_rms']:.4f}, "
                f"test_kurt={pa['h29_test_residual_excess_kurtosis']:.2f}"
            )
        print("-- Part B Consistent Space (s_t) --")
        for m in PART_B_MODELS:
            w46 = cs["consistent_space_models"][m]["windows"]["W_46"]
            w68 = cs["consistent_space_models"][m]["windows"]["W_68"]
            print(f"  {m:25s}: W46 SE={w46['mean_trace_S_E']:.4f}, ES={w46['mean_es_c1']:.4f}, NLL={w46['mean_nll_c1']:.4f} | W68 SE={w68['mean_trace_S_E']:.4f}, ES={w68['mean_es_c1']:.4f}")
        print("-- Part B Reconstructed Original Space (x_t) vs Arm1_C1 / Arm3_C1 --")
        for m in PART_B_MODELS:
            w46 = cs["reconstructed_space_models"][m]["windows"]["W_46"]
            c1d = cs["contrasts_reconstructed_space"]["W_46"][f"{m}__minus__Arm1_C1"]
            c3d = cs["contrasts_reconstructed_space"]["W_46"][f"{m}__minus__Arm3_C1"]
            print(
                f"  {m:25s}: W46 SE={w46['mean_trace_S_E']:.4f}, ES={w46['mean_es_c1']:.4f} | "
                f"vs Arm1 dSE={c1d['mean_delta_trace_S_E']:+.4f} ({c1d['se_neg_tasks']}/{cs['n_tasks']}), "
                f"vs Arm3 dSE={c3d['mean_delta_trace_S_E']:+.4f} ({c3d['se_neg_tasks']}/{cs['n_tasks']})"
            )


if __name__ == "__main__":
    main()

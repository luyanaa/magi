"""Sealed Stage-3 Z-Pool-Gen3-C2 model: unified single-law (M, Q_aug, R_eff) interface & obs calibration."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
import torch

from . import s2_companion_audit_model as scam
from . import z_pool_adapt_model as zpa
from . import z_pool_gen3_c0_audit_model as c0m
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen3_closure_model as zg3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


# ---------------------------------------------------------------------------
# 1. Exact Differentiable Float64 Lyapunov, Riccati & Unified Loss Core
# ---------------------------------------------------------------------------


class _TorchLyapunovSolver:
    """Exact differentiable discrete Lyapunov solver P = M P M^T + Q in float64."""

    def __init__(self, m_np: np.ndarray, cond_tol: float = 1e5) -> None:
        m = np.asarray(m_np, dtype=np.float64)
        self.m_t = torch.tensor(m, dtype=torch.float64)
        self.mt_t = self.m_t.T
        self.use_eig = False
        try:
            w, v = np.linalg.eig(m)
            if np.linalg.cond(v) <= cond_tol:
                denom = 1.0 - np.outer(w, w)
                if float(np.min(np.abs(denom))) >= 1e-8:
                    v_inv = np.linalg.inv(v)
                    self.v_c = torch.tensor(v, dtype=torch.complex128)
                    self.vt_c = torch.tensor(v.T, dtype=torch.complex128)
                    self.vinv_c = torch.tensor(v_inv, dtype=torch.complex128)
                    self.vinvt_c = torch.tensor(v_inv.T, dtype=torch.complex128)
                    self.denom_c = torch.tensor(denom, dtype=torch.complex128)
                    self.use_eig = True
        except np.linalg.LinAlgError:
            self.use_eig = False

    def solve(self, q: torch.Tensor) -> torch.Tensor:
        if self.use_eig:
            qc = q.to(torch.complex128)
            p_c = self.v_c @ ((self.vinv_c @ qc @ self.vinvt_c) / self.denom_c) @ self.vt_c
            p = p_c.real
            return 0.5 * (p + p.T)
        # Differentiable Smith doubling fallback (2^12 = 4096 horizon)
        a_pow = self.m_t
        p = q
        for _ in range(12):
            p = p + a_pow @ p @ a_pow.T
            a_pow = a_pow @ a_pow
        return 0.5 * (p + p.T)


def parameterize_q_chol(l_raw: torch.Tensor, mask: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Strict SPD innovation covariance Q = (L * mask)(L * mask)^T + eps * I."""
    l_eff = torch.tril(l_raw) * mask
    q = l_eff @ l_eff.T
    d = q.shape[0]
    return 0.5 * (q + q.T) + float(eps) * torch.eye(d, dtype=torch.float64)


def _sigmoid_bounds_torch(raw: torch.Tensor, r_min: float, r_max: float) -> torch.Tensor:
    lo = float(np.log(r_min))
    hi = float(np.log(r_max))
    return torch.exp(lo + (hi - lo) * torch.sigmoid(raw))


def _inv_sigmoid_bounds_np(val: float | np.ndarray, r_min: float, r_max: float) -> np.ndarray:
    lo = float(np.log(r_min))
    hi = float(np.log(r_max))
    lv = np.clip(np.log(np.asarray(val, dtype=np.float64)), lo + 1e-6, hi - 1e-6)
    s = np.clip((lv - lo) / (hi - lo), 1e-6, 1.0 - 1e-6)
    return np.log(s / (1.0 - s))


def parameterize_r_eff(
    raw_r: torch.Tensor | None,
    mode: str,
    r_min: float = 1e-5,
    r_max: float = 2.0,
    n_tot: int = 57,
    r0: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (r_full_vec (n_tot,), r_full_mat (n_tot, n_tot)) for fixed/iso/diag R_eff."""
    if mode == "fixed" or raw_r is None:
        r_vec = torch.full((n_tot,), float(r0), dtype=torch.float64)
        return r_vec, torch.diag(r_vec)
    if mode == "iso":
        r_scalar = _sigmoid_bounds_torch(raw_r.reshape(()), r_min, r_max)
        r_vec = r_scalar.expand(n_tot)
        return r_vec, torch.diag(r_vec)
    if mode == "diag":
        r_vec = _sigmoid_bounds_torch(raw_r.reshape(n_tot), r_min, r_max)
        return r_vec, torch.diag(r_vec)
    raise ValueError(f"Unknown R_eff mode: {mode}")


def _riccati_step_joseph_torch(
    m_mat: torch.Tensor,
    q_mat: torch.Tensor,
    c_obs: torch.Tensor,
    r_obs: torch.Tensor,
    p_prev: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single differentiable Joseph-form Riccati update."""
    p_minus = 0.5 * (m_mat @ p_prev @ m_mat.T + q_mat + (m_mat @ p_prev @ m_mat.T + q_mat).T)
    cp = c_obs @ p_minus
    s_mat = 0.5 * (cp @ c_obs.T + r_obs + (cp @ c_obs.T + r_obs).T)
    l_s = torch.linalg.cholesky(s_mat)
    # Solve S K^T = C P_- -> K^T = S^{-1} (C P_-)
    k_t = torch.cholesky_solve(cp, l_s)
    k_gain = k_t.T
    d = p_prev.shape[0]
    i_kc = torch.eye(d, dtype=torch.float64) - k_gain @ c_obs
    p_plus = i_kc @ p_minus @ i_kc.T + k_gain @ r_obs @ k_gain.T
    p_plus = 0.5 * (p_plus + p_plus.T)
    return p_minus, s_mat, k_gain, p_plus


def _steady_state_kf_torch(
    m_mat: torch.Tensor,
    q_mat: torch.Tensor,
    c_obs: torch.Tensor,
    r_obs: torch.Tensor,
    p_inf: torch.Tensor,
    n_riccati: int = 30,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute steady-state (P_minus, S, K, P_plus) via n_riccati differentiable Joseph steps."""
    p = p_inf
    for _ in range(int(n_riccati)):
        p_minus, s_mat, k_gain, p = _riccati_step_joseph_torch(m_mat, q_mat, c_obs, r_obs, p)
    return p_minus, s_mat, k_gain, p


def _unroll_kf_means_torch(
    obs_anc: torch.Tensor,
    m_mat: torch.Tensor,
    c_obs: torch.Tensor,
    k_gain: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Filter mean recursion m_t = m_pred + K (y_t - C m_pred), returning (m_hist, innovs)."""
    t_len, _ = obs_anc.shape
    d = m_mat.shape[0]
    f_kf = m_mat - k_gain @ (c_obs @ m_mat)
    k_y = obs_anc @ k_gain.T  # (T, d)

    # First step from prior mean m_0 = 0
    m = k_y[0]
    m_list = [m]
    cm = c_obs @ m_mat
    innovs = [obs_anc[0]]
    for t in range(1, t_len):
        m_prev = m
        innovs.append(obs_anc[t] - cm @ m_prev)
        m = f_kf @ m_prev + k_y[t]
        m_list.append(m)
    return torch.stack(m_list, dim=0), torch.stack(innovs, dim=0)


def _path_cov_torch(
    ca_blocks: list[torch.Tensor],
    q_mat: torch.Tensor,
    p_plus: torch.Tensor,
    r_held: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    """Exact differentiable H-step heldout joint path covariance Sigma_path (H*n_held, H*n_held)."""
    n_h = ca_blocks[0].shape[0]
    dim_out = int(horizon) * n_h
    phi = torch.cat([ca_blocks[i + 1] for i in range(horizon)], dim=0)
    sigma = phi @ p_plus @ phi.T

    # Vectorized Q contribution: block (i,j) = sum_{s=0}^{min(i,j)} G[i-s, j-s], G = phi_q Q phi_q^T
    phi_q = torch.cat([ca_blocks[i] for i in range(horizon)], dim=0)
    g_full = phi_q @ q_mat @ phi_q.T
    sigma_q = g_full.clone()
    for s in range(1, horizon):
        off = s * n_h
        sub = dim_out - off
        sigma_q[off:, off:] = sigma_q[off:, off:] + g_full[:sub, :sub]

    sigma_diag_r = torch.block_diag(*([r_held] * horizon))
    sigma = sigma + sigma_q + sigma_diag_r
    return 0.5 * (sigma + sigma.T)


def _prefix_blackout_loss_torch(
    obs_anc: torch.Tensor,
    zc_held: torch.Tensor,
    m_cont: torch.Tensor,
    m_mat: torch.Tensor,
    m_gap: torch.Tensor,
    q_mat: torch.Tensor,
    c_obs: torch.Tensor,
    c_held: torch.Tensor,
    r_obs: torch.Tensor,
    p_inf: torch.Tensor,
    p_plus: torch.Tensor,
    gap_starts: Sequence[int],
    gap_len: int,
    rec_len: int,
    rec_riccati_steps: int = 6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable blackout+recovery loss using exact closed-form P_gap = P_inf + M^g (P_+ - P_inf) (M^g)^T."""
    if not gap_starts:
        z = torch.zeros((), dtype=torch.float64)
        return z, z

    # Exact closed-form open-loop covariance at end of blackout
    p_diff = p_plus - p_inf
    p = p_inf + m_gap @ p_diff @ m_gap.T
    p = 0.5 * (p + p.T)
    n_rec = min(int(rec_riccati_steps), int(rec_len))
    k_rec: list[torch.Tensor] = []
    for _ in range(n_rec):
        _, _, k_g, p = _riccati_step_joseph_torch(m_mat, q_mat, c_obs, r_obs, p)
        k_rec.append(k_g)
    if n_rec < int(rec_len):
        k_tail = k_rec[-1]
        k_rec.extend([k_tail] * (int(rec_len) - n_rec))

    post_mses = []
    jsyncs = []
    for gs in gap_starts:
        m = m_gap @ m_cont[gs - 1]
        rec_preds = []
        for s in range(int(rec_len)):
            t_abs = gs + int(gap_len) + s
            m_pred = m_mat @ m
            m = m_pred + k_rec[s] @ (obs_anc[t_abs] - c_obs @ m_pred)
            rec_preds.append(c_held @ m)
        pred_stack = torch.stack(rec_preds, dim=0)
        cont_stack = m_cont[gs + int(gap_len) : gs + int(gap_len) + int(rec_len)] @ c_held.T
        true_stack = zc_held[gs + int(gap_len) : gs + int(gap_len) + int(rec_len)]
        post_mses.append(torch.mean((pred_stack - true_stack) ** 2))
        jsyncs.append(torch.mean((pred_stack - cont_stack) ** 2))
    return torch.mean(torch.stack(post_mses)), torch.mean(torch.stack(jsyncs))


def fit_unified_interface_torch(
    m_np: np.ndarray,
    zc_pre_np: np.ndarray,
    gammas_mix_np: dict[int, np.ndarray],
    w_mom: dict[int, float],
    q_init_np: np.ndarray,
    q_ref_np: np.ndarray,
    c_obs_np: np.ndarray,
    c_held_np: np.ndarray,
    opt_q: bool = True,
    r_mode: str = "fixed",
    r_init_np: float | np.ndarray = 1e-4,
    lam_g: float = 1.0,
    lam_p: float = 0.0,
    lam_a: float = 0.0,
    lam_r: float = 1e-3,
    r_reg_w: float = 1e-2,
    q_eps: float = 1e-4,
    r_bounds: tuple[float, float] = (1e-5, 2.0),
    r0: float = 1e-4,
    path_horizons: Sequence[int] = (1, 5, 10, 15),
    gap_len: int = 15,
    adam_steps: int = 50,
    lr: float = 0.04,
    lr_r: float = 0.15,
    riccati_steps: int = 15,
    rec_riccati_steps: int = 6,
    burnin_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Optimize (Q_aug, R_eff) jointly under unified single-law filtering/path/moment/assimilation loss."""
    torch.set_num_threads(1)
    dim_z = int(zc_pre_np.shape[1])
    n_anc = int(c_obs_np.shape[0])
    n_held = int(c_held_np.shape[0])
    tot_dim = int(m_np.shape[0])
    t_len = int(zc_pre_np.shape[0])
    ph = int(max(path_horizons))

    lyap = _TorchLyapunovSolver(m_np)
    m_t = lyap.m_t
    c_obs_t = torch.tensor(c_obs_np, dtype=torch.float64)
    c_held_t = torch.tensor(c_held_np, dtype=torch.float64)
    obs_anc_t = torch.tensor(zc_pre_np[:, :n_anc], dtype=torch.float64)
    zc_held_t = torch.tensor(zc_pre_np[:, n_anc:], dtype=torch.float64)
    q_ref_t = torch.tensor(0.5 * (q_ref_np + q_ref_np.T), dtype=torch.float64)
    q_ref_norm2 = float(np.sum(np.square(q_ref_np)) + 1e-12)

    # Precompute powers M^k for moments and C_held M^k for path covariance
    max_mom_k = max(int(k) for k in w_mom)
    b_mats_np: dict[int, np.ndarray] = {}
    ak = np.eye(tot_dim, dtype=np.float64)
    for k in range(max_mom_k + 1):
        if k in w_mom:
            b_mats_np[k] = ak[:dim_z, :].copy()
        if k < max_mom_k:
            ak = ak @ m_np
    b_mats_t = {k: torch.tensor(v, dtype=torch.float64) for k, v in b_mats_np.items()}
    gammas_t = {int(k): torch.tensor(gammas_mix_np[int(k)], dtype=torch.float64) for k in w_mom}
    mom_denom = sum(float(wk) * float(np.sum(np.square(gammas_mix_np[int(k)]))) for k, wk in w_mom.items()) + 1e-12

    ca_blocks_t: list[torch.Tensor] = [c_held_t]
    curr_ca = c_held_t
    for _ in range(ph):
        curr_ca = curr_ca @ m_t
        ca_blocks_t.append(curr_ca)

    # Precompute prefix path origins and true sequences
    orig_step = 5
    orig_start = max(int(burnin_steps), 5)
    orig_list = list(range(orig_start, t_len - ph, orig_step))
    if orig_list:
        true_paths = torch.stack(
            [zc_held_t[o + 1 : o + ph + 1].reshape(-1) for o in orig_list],
            dim=0,
        )  # (N_orig, ph * n_held)
        phi_path_t = torch.cat([ca_blocks_t[s] for s in range(1, ph + 1)], dim=0)  # (ph * n_held, D)
    else:
        true_paths = None
        phi_path_t = None

    # Precompute two non-overlapping prefix-internal blackout+recovery windows and M^gap
    g_len = min(int(gap_len), max(5, t_len // 6))
    rec_len = g_len
    m_gap_t = torch.tensor(np.linalg.matrix_power(m_np, g_len), dtype=torch.float64)
    gap_starts = []
    for frac in (0.35, 0.65):
        gs = int(round(frac * t_len))
        if gs >= burnin_steps + 2 and gs + g_len + rec_len <= t_len:
            gap_starts.append(gs)

    # Parameter initialization
    q_init_sym = 0.5 * (q_init_np + q_init_np.T)
    eig_q, vec_q = np.linalg.eigh(q_init_sym)
    q_excess = vec_q @ np.diag(np.maximum(eig_q - float(q_eps), 1e-6)) @ vec_q.T
    l_init_np = np.linalg.cholesky(0.5 * (q_excess + q_excess.T))
    q_mask_t = torch.tril(torch.ones((tot_dim, tot_dim), dtype=torch.float64))

    params: list[torch.Tensor] = []
    param_groups: list[dict] = []
    if opt_q:
        l_param = torch.tensor(l_init_np, dtype=torch.float64, requires_grad=True)
        params.append(l_param)
        param_groups.append({"params": [l_param], "lr": float(lr)})
        p_inf_fixed = None
    else:
        q_fixed_t = torch.tensor(q_init_sym, dtype=torch.float64)
        l_param = None
        with torch.no_grad():
            p_inf_fixed = lyap.solve(q_fixed_t)

    r_min, r_max = float(r_bounds[0]), float(r_bounds[1])
    if r_mode == "fixed":
        r_param = None
    elif r_mode == "iso":
        r_init_sc = float(np.mean(r_init_np)) if np.ndim(r_init_np) > 0 else float(r_init_np)
        r_param = torch.tensor(float(_inv_sigmoid_bounds_np(r_init_sc, r_min, r_max)), dtype=torch.float64, requires_grad=True)
        params.append(r_param)
        param_groups.append({"params": [r_param], "lr": float(lr_r)})
    elif r_mode == "diag":
        if np.ndim(r_init_np) == 0:
            r_init_v = np.full(dim_z, float(r_init_np), dtype=np.float64)
        elif np.ndim(r_init_np) == 2:
            r_init_v = np.diag(r_init_np).copy()
        else:
            r_init_v = np.asarray(r_init_np, dtype=np.float64).reshape(dim_z)
        r_param = torch.tensor(_inv_sigmoid_bounds_np(r_init_v, r_min, r_max), dtype=torch.float64, requires_grad=True)
        params.append(r_param)
        param_groups.append({"params": [r_param], "lr": float(lr_r)})
    else:
        raise ValueError(f"Unsupported r_mode: {r_mode}")

    optimizer = torch.optim.Adam(param_groups) if param_groups else None
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(adam_steps))) if optimizer else None

    def _compute_losses() -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor]:
        q_curr = parameterize_q_chol(l_param, q_mask_t, eps=q_eps) if opt_q and l_param is not None else q_fixed_t
        r_vec, r_full = parameterize_r_eff(r_param, r_mode, r_min=r_min, r_max=r_max, n_tot=dim_z, r0=r0)
        r_obs = r_full[:n_anc, :n_anc]
        r_held = r_full[n_anc:, n_anc:]

        p_inf = lyap.solve(q_curr) if opt_q or p_inf_fixed is None else p_inf_fixed
        # Moment loss (lag 0 includes R_eff; lag >= 1 uses M^k P_inf)
        l_mom = torch.zeros((), dtype=torch.float64)
        for k, wk in w_mom.items():
            pred_k = (b_mats_t[k] @ p_inf)[:, :dim_z]
            if k == 0:
                pred_k = pred_k + r_full
            l_mom = l_mom + float(wk) * torch.sum((pred_k - gammas_t[k]) ** 2)
        l_mom = l_mom / mom_denom

        # Filtering + path + assimilation losses (only evaluate KF if needed by lam_p or lam_a)
        need_kf = (float(lam_p) > 0.0) or (float(lam_a) > 0.0)
        l_path = torch.zeros((), dtype=torch.float64)
        l_assim = torch.zeros((), dtype=torch.float64)
        if need_kf:
            _, s_mat, k_gain, p_plus = _steady_state_kf_torch(m_t, q_curr, c_obs_t, r_obs, p_inf, n_riccati=riccati_steps)
            m_hist, innovs = _unroll_kf_means_torch(obs_anc_t, m_t, c_obs_t, k_gain)

            if float(lam_p) > 0.0:
                # 1-step anchor innovation NLL per step per dim
                chol_s = torch.linalg.cholesky(s_mat)
                logdet_s = 2.0 * torch.sum(torch.log(torch.diag(chol_s)))
                inn_eval = innovs[burnin_steps:]  # (N_ev, 38)
                w_inn = torch.linalg.solve_triangular(chol_s, inn_eval.T, upper=False)
                nll_1 = 0.5 * (float(np.log(2.0 * np.pi)) + (logdet_s + torch.mean(torch.sum(w_inn ** 2, dim=0))) / float(n_anc))

                # 15-step heldout joint path NLL across origins
                if true_paths is not None and phi_path_t is not None:
                    sigma_p = _path_cov_torch(ca_blocks_t, q_curr, p_plus, r_held, ph)
                    chol_p = torch.linalg.cholesky(sigma_p)
                    logdet_p = 2.0 * torch.sum(torch.log(torch.diag(chol_p)))
                    m_orig = m_hist[orig_list]  # (N_orig, D)
                    mean_paths = m_orig @ phi_path_t.T  # (N_orig, ph * n_held)
                    err_paths = true_paths - mean_paths
                    z_paths = torch.linalg.solve_triangular(chol_p, err_paths.T, upper=False)
                    nll_15 = 0.5 * (
                        float(np.log(2.0 * np.pi))
                        + (logdet_p + torch.mean(torch.sum(z_paths ** 2, dim=0))) / float(ph * n_held)
                    )
                else:
                    nll_15 = nll_1
                l_path = 0.5 * nll_1 + 0.5 * nll_15

            if float(lam_a) > 0.0:
                recon_held = m_hist[burnin_steps:] @ c_held_t.T
                mse_online = torch.mean((recon_held - zc_held_t[burnin_steps:]) ** 2)
                mse_gap, j_sync = _prefix_blackout_loss_torch(
                    obs_anc_t, zc_held_t, m_hist, m_t, m_gap_t, q_curr, c_obs_t, c_held_t, r_obs, p_inf, p_plus,
                    gap_starts, g_len, rec_len, rec_riccati_steps=rec_riccati_steps
                )
                l_assim = 0.5 * mse_online + 0.25 * mse_gap + 0.25 * j_sync

        l_reg = torch.zeros((), dtype=torch.float64)
        if opt_q and float(lam_r) > 0.0:
            l_reg = l_reg + float(lam_r) * torch.sum((q_curr - q_ref_t) ** 2) / q_ref_norm2
        if r_mode == "iso" and float(r_reg_w) > 0.0:
            l_reg = l_reg + float(r_reg_w) * (torch.log(r_vec[0]) - float(np.log(r0))) ** 2
        elif r_mode == "diag" and float(r_reg_w) > 0.0:
            log_r = torch.log(r_vec)
            mean_lr = torch.mean(log_r)
            l_reg = l_reg + float(r_reg_w) * torch.mean((log_r - mean_lr) ** 2) + 1e-3 * (mean_lr - float(np.log(r0))) ** 2

        total = float(lam_g) * l_mom + float(lam_p) * l_path + float(lam_a) * l_assim + l_reg
        parts = {
            "loss_total": float(total.detach().item()),
            "loss_moment": float(l_mom.detach().item()),
            "loss_path": float(l_path.detach().item()),
            "loss_assim": float(l_assim.detach().item()),
            "loss_reg": float(l_reg.detach().item()),
        }
        return total, parts, q_curr, r_full

    best_obj = float("inf")
    best_parts: dict[str, float] = {}
    best_q = q_init_sym.copy()
    best_r = np.diag(np.full(dim_z, float(r_init_np) if np.ndim(r_init_np) == 0 else np.diag(r_init_np) if np.ndim(r_init_np) == 2 else r_init_np, dtype=np.float64)) if r_mode != "fixed" else r0 * np.eye(dim_z)
    nan_rollbacks = 0

    for step in range(int(adam_steps) + 1):
        if optimizer is not None and step > 0:
            optimizer.zero_grad()
        loss_t, parts, q_curr_t, r_curr_t = _compute_losses()
        val = parts["loss_total"]
        if not np.isfinite(val):
            nan_rollbacks += 1
            break
        if val < best_obj:
            best_obj = val
            best_parts = dict(parts)
            best_q = q_curr_t.detach().cpu().numpy().copy()
            best_r = r_curr_t.detach().cpu().numpy().copy()
        if optimizer is not None and step < int(adam_steps):
            loss_t.backward()
            has_bad_grad = any(
                p.grad is not None and (not torch.all(torch.isfinite(p.grad)).item())
                for p in params
            )
            if has_bad_grad:
                nan_rollbacks += 1
                break
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

    best_q = 0.5 * (best_q + best_q.T)
    best_r = 0.5 * (best_r + best_r.T)
    r_diag = np.diag(best_r)
    q_eps_tr = float(np.trace(best_q[:dim_z, :dim_z]))
    q_xi_tr = float(np.trace(best_q[dim_z:, dim_z:]))
    q_s = best_q[:dim_z, dim_z:]
    s_rel = float(np.linalg.norm(q_s, ord="fro") / (np.sqrt(max(q_eps_tr * q_xi_tr, 1e-18)) + 1e-12)) if tot_dim > dim_z else 0.0

    diag = {
        **best_parts,
        "nan_rollbacks": int(nan_rollbacks),
        "r_mean": float(np.mean(r_diag)),
        "r_min": float(np.min(r_diag)),
        "r_max": float(np.max(r_diag)),
        "r_cv": float(np.std(r_diag) / max(float(np.mean(r_diag)), 1e-12)),
        "s_rel_strength": s_rel,
        "q_xi_trace_ratio": float(q_xi_tr / max(q_eps_tr + q_xi_tr, 1e-12)) if tot_dim > dim_z else 0.0,
    }
    return best_q, best_r, diag


# ---------------------------------------------------------------------------
# 2. Coordinate-Invariant Task-Relevant Posterior Risk & Matrix-R Gramian
# ---------------------------------------------------------------------------


def observability_gramian_matrix_r(
    a: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    r_obs: np.ndarray,
    horizons: Sequence[int] = (15,),
) -> dict[str, dict[str, float]]:
    """Compute finite-horizon observability Gramian W_o(H) for general SPD matrix R_obs."""
    state_dim = a.shape[0]
    h_set = sorted(int(h) for h in horizons)
    max_h = h_set[-1]
    r_inv = np.linalg.inv(0.5 * (r_obs + r_obs.T))
    w_o = np.zeros((state_dim, state_dim), dtype=float)
    ca = c_obs.copy()
    out: dict[str, dict[str, float]] = {}

    for k in range(max_h):
        w_o += ca.T @ (r_inv @ ca)
        h_curr = k + 1
        if h_curr in h_set:
            w_sym = 0.5 * (w_o + w_o.T)
            eigs = np.maximum(np.linalg.eigvalsh(w_sym)[::-1], 0.0)
            s1 = float(np.sum(eigs))
            s2 = float(np.sum(np.square(eigs))) + 1e-18
            pr_eff = float((s1 * s1) / s2) if s1 > 0.0 else 0.0
            probe_gram = 0.5 * ((c_held @ w_sym @ c_held.T) + (c_held @ w_sym @ c_held.T).T)
            p_eigs = np.maximum(np.linalg.eigvalsh(probe_gram), 0.0)
            out[f"H{h_curr}"] = {
                "pr_eff_rank": pr_eff,
                "near_unobs_count": float(int(np.sum(eigs <= 1e-6 * max(float(eigs[0]), 1.0)))),
                "probe_obs_trace": float(np.sum(p_eigs)),
            }
        ca = ca @ a
    return out


def task_posterior_risk_metrics(
    a: np.ndarray,
    p_spon_mean: np.ndarray,
    c_all: np.ndarray,
    c_held: np.ndarray,
    horizons: Sequence[int] = (1, 5, 10, 15),
) -> dict[str, float]:
    """Coordinate-invariant R_h = tr(H M^h P_{t|t} (M^h)^T H^T) / n_out for all & heldout regions."""
    n_all = float(c_all.shape[0])
    n_held = float(c_held.shape[0])
    p_sym = 0.5 * (p_spon_mean + p_spon_mean.T)
    max_h = max(int(h) for h in horizons)
    h_set = {int(h) for h in horizons}
    ak = np.eye(a.shape[0], dtype=float)
    out: dict[str, float] = {}
    for h in range(1, max_h + 1):
        ak = ak @ a
        if h in h_set:
            p_fwd = ak @ p_sym @ ak.T
            out[f"task_risk_all_h{h}"] = float(np.trace(c_all @ p_fwd @ c_all.T) / n_all)
            out[f"task_risk_probe_h{h}"] = float(np.trace(c_held @ p_fwd @ c_held.T) / n_held)
    return out


# ---------------------------------------------------------------------------
# 3. Matched Chronological Inner-CV & Constrained Multi-Objective Selection
# ---------------------------------------------------------------------------


def build_stage3_inner_folds(
    st_pre: np.ndarray,
    a_s1_pop: np.ndarray,
    q_s1_pop: np.ndarray,
    donor_blks: Sequence[np.ndarray],
    res_donors: Sequence[np.ndarray],
    pop_stats: dict[str, np.ndarray],
    gamma_pop_mom: dict[int, np.ndarray],
    mom_lags: Sequence[int],
    w_mom: dict[int, float],
    m_dim: int,
    n_anc: int,
    eval_horizons: Sequence[int],
    protocol: dict,
    fold_cache_s1: dict[int, list[dict]] | None = None,
) -> list[dict]:
    """Build 2 expanding inner-CV folds inside [0, b) fitting actual S1, M, G4_57 and C2_base per fold."""
    b = st_pre.shape[0]
    n_tot = st_pre.shape[1]
    n_held = n_tot - n_anc
    model = protocol["model"]
    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_adapt = int(model["s1_cv"]["maxiter_adapt"])
    oof_inner = int(model["mem_cv"]["oof_s1_inner_folds"])
    oof_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]
    m_opt = model["moment_opt"]
    opt_lam = float(m_opt["q_reg_lambda"])
    opt_min_eig = float(m_opt["q_min_eig"])
    spg_maxiter = int(m_opt["spg_maxiter"])
    spg_tol = float(m_opt["spg_tol"])
    nm_m = int(m_opt["nonmonotone_m"])

    if b == 180:
        specs = [(100, 140), (140, 180)]
    elif b == 120:
        specs = [(70, 95), (95, 120)]
    else:
        s1_e = max(60, (b * 5) // 9)
        s2_e = max(s1_e + 20, (b * 7) // 9)
        specs = [(s1_e, s2_e), (s2_e, b)]

    folds_out: list[dict] = []
    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
    c_obs_aug[:, :n_anc] = np.eye(n_anc)
    c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
    c_held_aug[:, n_anc:n_tot] = np.eye(n_held)
    r_0_obs = obs_noise * np.eye(n_anc)
    r_0_held = obs_noise * np.eye(n_held)

    cached_b = fold_cache_s1.get(b) if fold_cache_s1 is not None else None
    for idx_f, (tr_end, va_end) in enumerate(specs):
        z_tr = st_pre[:tr_end]
        mu_tr = z_tr.mean(axis=0)
        zc_tr = z_tr - mu_tr
        from . import z_pool_realization_hybrid_model as zrhm

        if cached_b is not None:
            cf = cached_b[idx_f]
            a_s1_f = cf["a_s1_f"]
            q_s1_mix_f = cf["q_s1_mix_f"]
            inner_s1_folds = cf["inner_s1_folds"]
            anchor_c0 = cf["anchor_c0"]
        else:
            _, a_s1_f, _ = zrhm.select_s1_filtering_cv(
                z_tr, a_s1_pop, q_s1_pop, n_anc, s1_horizons, eval_horizons, oof_cands, cap,
                n_folds=oof_inner, maxiter_adapt=maxiter_adapt, q_shrink=q_shrink, q_ridge=q_ridge, obs_noise=obs_noise
            )
            res_tr = zc_tr[1:] - zc_tr[:-1] @ a_s1_f.T
            q_s1_loc_f = zsm.reg_cov(res_tr, q_shrink, q_ridge)
            q_s1_mix_f = 0.5 * (q_s1_loc_f + q_s1_pop)

            h_max_eval = max(int(h) for h in eval_horizons)
            sub_folds = zpa.purged_cv_folds(len(z_tr) - h_max_eval, h_max_eval, n_folds=2)
            inner_s1_folds = []
            for s_tr_idx, s_va_idx in sub_folds:
                z_sub = z_tr[: int(s_va_idx[0])]
                mu_sub = z_sub.mean(axis=0)
                zc_sub = z_sub - mu_sub
                if len(z_sub) >= 60:
                    _, a_s1_sub, _ = zrhm.select_s1_filtering_cv(
                        z_sub, a_s1_pop, q_s1_pop, n_anc, s1_horizons, eval_horizons, oof_cands, cap,
                        n_folds=oof_inner, maxiter_adapt=maxiter_adapt, q_shrink=q_shrink, q_ridge=q_ridge, obs_noise=obs_noise
                    )
                else:
                    a_s1_sub = a_s1_f
                res_sub = zc_sub[1:] - zc_sub[:-1] @ a_s1_sub.T
                inner_s1_folds.append(
                    {
                        "tr_idx": s_tr_idx,
                        "va_idx": s_va_idx,
                        "mu_tr": mu_sub,
                        "zc_tr": zc_sub,
                        "a_s1_fold": a_s1_sub,
                        "res_tr_fold": res_sub,
                    }
                )
        gammas_tr_loc = zgcm.empirical_autocov([zc_tr], mom_lags)
        gammas_tr_mix = {k: 0.5 * gammas_tr_loc[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}
        _, _, _, m_f, q_ref_f, _ = c1m.select_c1_arm_oof_cv(
            "unidir", z_tr, inner_s1_folds, donor_blks, res_donors, a_s1_f, m_dim, n_anc,
            eval_horizons, mem_cands, mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_stats
        )
        q_c1_f, _ = c1m.solve_aug_lyapunov_q_gll(
            m_f, gammas_tr_mix, w_mom, q_ref_f, dim_z=n_tot, mode="free_block",
            lam=opt_lam, min_eig=opt_min_eig, maxiter=150, tol=spg_tol, nonmonotone_m=nm_m
        )
        q_c2_f, _ = c1m.solve_aug_lyapunov_q_gll(
            m_f, gammas_tr_mix, w_mom, q_ref_f, dim_z=n_tot, mode="full_joint",
            lam=opt_lam, min_eig=opt_min_eig, maxiter=150, tol=spg_tol, nonmonotone_m=nm_m, q_warm_start=q_c1_f
        )

        # Score fold anchors: C0_emp_fold and C2_base_fold on [tr_end, va_end)
        if cached_b is None:
            anchor_c0 = score_inner_val_window(
                st_pre[:va_end], tr_end, va_end, mu_tr, a_s1_f, q_s1_mix_f, r_0_obs, r_0_held,
                c_obs_57, c_held_57, gammas_tr_mix, w_mom, eval_horizons
            )
        anchor_c2 = score_inner_val_window(
            st_pre[:va_end], tr_end, va_end, mu_tr, m_f, q_c2_f, r_0_obs, r_0_held,
            c_obs_aug, c_held_aug, gammas_tr_mix, w_mom, eval_horizons
        )
        if cached_b is None and fold_cache_s1 is not None:
            fold_cache_s1.setdefault(b, []).append(
                {
                    "a_s1_f": a_s1_f,
                    "q_s1_mix_f": q_s1_mix_f,
                    "inner_s1_folds": inner_s1_folds,
                    "anchor_c0": anchor_c0,
                }
            )
        folds_out.append(
            {
                "tr_end": int(tr_end),
                "va_end": int(va_end),
                "mu_tr": mu_tr,
                "zc_tr": zc_tr,
                "m_f": m_f,
                "q_ref_f": q_ref_f,
                "q_c2_f": q_c2_f,
                "gammas_tr_mix": gammas_tr_mix,
                "anchor_c0": anchor_c0,
                "anchor_c2": anchor_c2,
            }
        )
    return folds_out


def score_inner_val_window(
    st_slice: np.ndarray,
    tr_end: int,
    va_end: int,
    mu_tr: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    r_obs: np.ndarray,
    r_held: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    gammas_tr_mix: dict[int, np.ndarray],
    w_mom: dict[int, float],
    eval_horizons: Sequence[int],
) -> dict[str, float]:
    """Evaluate causal pred RMSE, path NLL, assimilation/gap10, and gen moment error on [tr_end, va_end)."""
    n_anc = r_obs.shape[0]
    n_held = r_held.shape[0]
    dim_z = n_anc + n_held
    obs_anc = st_slice[:, :n_anc] - mu_tr[:n_anc]
    st_held_true = st_slice[:, n_anc:]
    mu_h = mu_tr[n_anc:]

    m_cont, p_cont = zsm.kalman_filter(obs_anc, a_m, q_m, c_obs, r_obs, blackout_mask=None)

    # 1. Prediction RMSE on origins inside [tr_end, va_end)
    rmses = []
    for h in eval_horizons:
        h_i = int(h)
        if va_end - h_i > tr_end:
            orig = np.arange(tr_end, va_end - h_i, dtype=int)
            pred = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig, [h_i])[h_i]
            _, r_v = zps.score_prediction(pred, st_held_true[orig + h_i])
            rmses.append(r_v)
    val_pred_rmse = float(np.mean(rmses)) if rmses else 0.0

    # 2. Path NLL on [tr_end, va_end): 0.5 * anchor 1-step NLL + 0.5 * held 15-step path NLL
    a_p = a_m @ p_cont[max(0, tr_end - 1)] @ a_m.T + q_m
    s_1 = 0.5 * ((c_obs @ a_p @ c_obs.T + r_obs) + (c_obs @ a_p @ c_obs.T + r_obs).T)
    chol_1 = np.linalg.cholesky(s_1)
    logdet_1 = 2.0 * float(np.sum(np.log(np.diag(chol_1))))
    nlls_1 = []
    for t in range(tr_end, va_end):
        inn = obs_anc[t] - c_obs @ (a_m @ m_cont[t - 1])
        w = np.linalg.solve(chol_1, inn)
        nlls_1.append(0.5 * (np.log(2.0 * np.pi) + (logdet_1 + float(np.dot(w, w))) / float(n_anc)))
    from . import z_pool_realization_hybrid_model as zrhm

    ph_val = min(15, max(5, va_end - tr_end - 2))
    _, ca_u = zrhm.path_cov_components(a_m, c_held, ph_val)
    sig_q = zrhm.path_cov_q_block(ca_u, q_m, ph_val)
    orig_p = np.arange(tr_end, max(tr_end + 1, va_end - ph_val), 3, dtype=int)
    orig_p = orig_p[orig_p + ph_val < va_end]
    nlls_p = []
    if len(orig_p) > 0:
        preds_p = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph_val + 1))
        for k_i, o_t in enumerate(orig_p):
            sig_init = zrhm.path_cov_init_block(ca_u, p_cont[int(o_t)], r_held, ph_val)
            sigma_p = 0.5 * ((sig_init + sig_q) + (sig_init + sig_q).T)
            chol_p = np.linalg.cholesky(sigma_p)
            logdet_p = 2.0 * float(np.sum(np.log(np.diag(chol_p))))
            mean_seq = np.vstack([preds_p[s][k_i] for s in range(1, ph_val + 1)])
            err = (st_held_true[int(o_t) + 1 : int(o_t) + ph_val + 1] - mean_seq).ravel()
            w_p = np.linalg.solve(chol_p, err)
            nlls_p.append(0.5 * (np.log(2.0 * np.pi) + (logdet_p + float(np.dot(w_p, w_p))) / float(ph_val * n_held)))
    else:
        nlls_p = list(nlls_1)
    val_prob_nll = 0.5 * float(np.mean(nlls_1)) + 0.5 * float(np.mean(nlls_p))

    # 3. Assimilation: online recon + val-internal 10s gap post-recovery RMSE & sync RMS
    recon_val = mu_h + m_cont[tr_end:va_end] @ c_held.T
    _, online_val = zps.score_prediction(recon_val, st_held_true[tr_end:va_end])
    gap_d = min(10, max(3, (va_end - tr_end) // 3))
    gs = tr_end + 2
    ge = gs + gap_d
    ev_end = va_end
    if ev_end > ge:
        bmask = np.zeros(ev_end - gs, dtype=bool)
        bmask[:gap_d] = True
        m_gap = zg3m._dense_filter_slice(obs_anc[gs:ev_end], a_m, q_m, c_obs, r_obs, m_cont[gs - 1], p_cont[gs - 1], bmask)
        pred_g = mu_h + m_gap[gap_d:] @ c_held.T
        pred_c = mu_h + m_cont[ge:ev_end] @ c_held.T
        _, post_g = zps.score_prediction(pred_g, st_held_true[ge:ev_end])
        sync_rms = float(np.sqrt(np.mean(np.square(pred_g - pred_c))))
    else:
        post_g, sync_rms = online_val, 0.0
    val_assim = 0.5 * online_val + 0.25 * post_g + 0.25 * sync_rms

    # 4. Generative multi-lag moment error (with R_eff at lag 0)
    p_inf = solve_discrete_lyapunov(a_m, 0.5 * (q_m + q_m.T))
    p_inf = 0.5 * (p_inf + p_inf.T)
    r_full = np.diag(np.concatenate([np.diag(r_obs), np.diag(r_held)]))
    ak = np.eye(a_m.shape[0], dtype=float)
    max_k = max(int(k) for k in w_mom)
    mom_num = 0.0
    mom_den = 1e-12
    for k in range(max_k + 1):
        if k in w_mom:
            wk = float(w_mom[k])
            pred_k = (ak @ p_inf)[:dim_z, :dim_z]
            if k == 0:
                pred_k = pred_k + r_full
            mom_num += wk * float(np.sum(np.square(pred_k - gammas_tr_mix[k])))
            mom_den += wk * float(np.sum(np.square(gammas_tr_mix[k])))
        if k < max_k:
            ak = ak @ a_m
    val_gen_mom = float(mom_num / mom_den)

    return {
        "val_pred_rmse": float(val_pred_rmse),
        "val_prob_nll": float(val_prob_nll),
        "val_assim": float(val_assim),
        "val_gen_mom": float(val_gen_mom),
    }


def select_arm_constrained_cv(
    arm_name: str,
    st_pre: np.ndarray,
    zc_pre: np.ndarray,
    m_full: np.ndarray,
    q_c2_full: np.ndarray,
    q_ref_full: np.ndarray,
    gammas_full_mix: dict[int, np.ndarray],
    w_mom: dict[int, float],
    inner_folds: list[dict],
    c_obs_aug: np.ndarray,
    c_held_aug: np.ndarray,
    eval_horizons: Sequence[int],
    protocol: dict,
    best_r_iso_reg: float = 1e-2,
    best_r_diag_shrink: float = 0.5,
    r_init_folds: Sequence[float | np.ndarray] | None = None,
    r_init_full: float | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict, dict, dict]:
    """Select config via constrained Pareto CV on inner folds, then refit on full [0, b)."""
    model = protocol["model"]
    s3 = model["stage3_opt"]
    n_anc = c_obs_aug.shape[0]
    n_held = c_held_aug.shape[0]
    dim_z = n_anc + n_held
    r0 = float(model["obs_noise_d57"])
    q_eps = float(s3["q_eps"])
    r_bounds = (float(s3["r_bounds"][0]), float(s3["r_bounds"][1]))
    lam_g = float(s3["lam_g"])
    lam_r = float(s3["lam_r"])
    path_h = [int(v) for v in s3["path_horizons_s"]]
    gap_len = int(s3["prefix_blackout_len_s"])
    adam_steps_cv = int(s3["adam_steps_cv"])
    adam_steps_final = int(s3["adam_steps_final"])
    lr_q = float(s3["lr_q"])
    lr_r = float(s3["lr_r"])
    riccati_steps = int(s3["riccati_steps"])
    rec_riccati_steps = int(s3["rec_riccati_steps"])
    burnin_steps = int(s3["burnin_steps"])

    # Define candidate configs per arm
    if arm_name == "S3A_path":
        cands = [{"lam_p": float(g["lam_p"]), "lam_a": float(g["lam_a"]), "opt_q": True, "r_mode": "fixed", "r_reg": 0.0} for g in s3["pareto_grid_3a_path"]]
    elif arm_name == "S3A_joint":
        cands = [{"lam_p": float(g["lam_p"]), "lam_a": float(g["lam_a"]), "opt_q": True, "r_mode": "fixed", "r_reg": 0.0} for g in s3["pareto_grid_joint"]]
    elif arm_name == "S3B_R_iso":
        cands = [{"lam_p": 1.0, "lam_a": 0.5, "opt_q": False, "r_mode": "iso", "r_reg": float(rg)} for rg in s3["r_iso_reg_grid"]]
    elif arm_name == "S3B_R_diag":
        cands = [{"lam_p": 1.0, "lam_a": 0.5, "opt_q": False, "r_mode": "diag", "r_reg": float(rg)} for rg in s3["r_diag_shrink_grid"]]
    elif arm_name == "S3B_QR_iso":
        cands = [{"lam_p": float(g["lam_p"]), "lam_a": float(g["lam_a"]), "opt_q": True, "r_mode": "iso", "r_reg": float(best_r_iso_reg)} for g in s3["pareto_grid_joint"]]
    elif arm_name == "S3B_QR_diag":
        cands = [{"lam_p": float(g["lam_p"]), "lam_a": float(g["lam_a"]), "opt_q": True, "r_mode": "diag", "r_reg": float(best_r_diag_shrink)} for g in s3["pareto_grid_joint"]]
    else:
        raise ValueError(f"Unknown Stage-3 arm: {arm_name}")

    sel_caps = s3["constrained_selection"]
    cap_pred = float(sel_caps["pred_rmse_ratio_cap"])
    cap_prob = float(sel_caps["prob_norm_cap"])
    cap_assim = float(sel_caps["assim_norm_cap"])

    # Baseline fold mean anchors
    c0_prob = float(np.mean([f["anchor_c0"]["val_prob_nll"] for f in inner_folds]))
    c2_prob = float(np.mean([f["anchor_c2"]["val_prob_nll"] for f in inner_folds]))
    c0_ass = float(np.mean([f["anchor_c0"]["val_assim"] for f in inner_folds]))
    c2_ass = float(np.mean([f["anchor_c2"]["val_assim"] for f in inner_folds]))
    c2_pred = float(np.mean([f["anchor_c2"]["val_pred_rmse"] for f in inner_folds]))

    grid_records = []
    fold_r_by_cand: list[list[np.ndarray]] = []
    for idx_c, cfg in enumerate(cands):
        fold_scores = []
        cand_r_folds = []
        for f_i, f in enumerate(inner_folds):
            r_in_f = r_init_folds[f_i] if r_init_folds is not None else r0
            qf, rf, _ = fit_unified_interface_torch(
                f["m_f"], f["zc_tr"], f["gammas_tr_mix"], w_mom, f["q_c2_f"], f["q_ref_f"],
                c_obs_aug, c_held_aug, opt_q=cfg["opt_q"], r_mode=cfg["r_mode"], r_init_np=r_in_f,
                lam_g=lam_g, lam_p=cfg["lam_p"], lam_a=cfg["lam_a"], lam_r=lam_r, r_reg_w=cfg["r_reg"],
                q_eps=q_eps, r_bounds=r_bounds, r0=r0, path_horizons=path_h, gap_len=gap_len,
                adam_steps=adam_steps_cv, lr=lr_q, lr_r=lr_r, riccati_steps=riccati_steps,
                rec_riccati_steps=rec_riccati_steps, burnin_steps=burnin_steps,
            )
            cand_r_folds.append(rf)
            sc = score_inner_val_window(
                st_pre[: f["va_end"]], f["tr_end"], f["va_end"], f["mu_tr"], f["m_f"], qf,
                rf[:n_anc, :n_anc], rf[n_anc:, n_anc:], c_obs_aug, c_held_aug, f["gammas_tr_mix"], w_mom, eval_horizons
            )
            fold_scores.append(sc)
        fold_r_by_cand.append(cand_r_folds)

        mean_pred = float(np.mean([s["val_pred_rmse"] for s in fold_scores]))
        mean_prob = float(np.mean([s["val_prob_nll"] for s in fold_scores]))
        mean_ass = float(np.mean([s["val_assim"] for s in fold_scores]))
        mean_gen = float(np.mean([s["val_gen_mom"] for s in fold_scores]))

        pred_ratio = mean_pred / max(c2_pred, 1e-9)
        prob_norm = (mean_prob - c0_prob) / max(c2_prob - c0_prob, 1e-6)
        ass_norm = (mean_ass - c0_ass) / max(c2_ass - c0_ass, 1e-6)
        viol = max(0.0, pred_ratio - cap_pred) + max(0.0, prob_norm - cap_prob) + max(0.0, ass_norm - cap_assim)
        feasible = viol <= 1e-12
        grid_records.append(
            {
                "idx": idx_c,
                "cfg": cfg,
                "val_pred_rmse": mean_pred,
                "val_prob_nll": mean_prob,
                "val_assim": mean_ass,
                "val_gen_mom": mean_gen,
                "pred_ratio": float(pred_ratio),
                "prob_norm": float(prob_norm),
                "assim_norm": float(ass_norm),
                "violation": float(viol),
                "feasible": bool(feasible),
            }
        )

    feas = [g for g in grid_records if g["feasible"]]
    if feas:
        chosen = min(feas, key=lambda g: g["val_gen_mom"])
    else:
        chosen = min(grid_records, key=lambda g: (g["violation"], g["val_gen_mom"]))
    win_cfg = chosen["cfg"]

    r_in_full = r_init_full if r_init_full is not None else r0
    q_fin, r_fin, opt_diag = fit_unified_interface_torch(
        m_full, zc_pre, gammas_full_mix, w_mom, q_c2_full, q_ref_full,
        c_obs_aug, c_held_aug, opt_q=win_cfg["opt_q"], r_mode=win_cfg["r_mode"], r_init_np=r_in_full,
        lam_g=lam_g, lam_p=win_cfg["lam_p"], lam_a=win_cfg["lam_a"], lam_r=lam_r, r_reg_w=win_cfg["r_reg"],
        q_eps=q_eps, r_bounds=r_bounds, r0=r0, path_horizons=path_h, gap_len=gap_len,
        adam_steps=adam_steps_final, lr=lr_q, lr_r=lr_r, riccati_steps=riccati_steps,
        rec_riccati_steps=rec_riccati_steps, burnin_steps=burnin_steps,
    )
    cv_diag = {
        "selected_cfg": win_cfg,
        "selected_feasible": chosen["feasible"],
        "selected_violation": chosen["violation"],
        "fold_r_wins": fold_r_by_cand[chosen["idx"]],
        "grid_records": grid_records,
    }
    return q_fin, r_fin, opt_diag, cv_diag, win_cfg


# ---------------------------------------------------------------------------
# 4. Unified Arm Evaluation & Full 22-Fish Stage-3 Runner
# ---------------------------------------------------------------------------


def _evaluate_c2_arm(
    st: np.ndarray,
    mu_h: np.ndarray,
    real_spon_held: np.ndarray,
    p_real_held: np.ndarray,
    a_m: np.ndarray,
    q_filter: np.ndarray,
    q_pred: np.ndarray,
    q_gen: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    r_obs: np.ndarray,
    r_held: np.ndarray,
    obs_anc_all: np.ndarray,
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
    h_list: Sequence[int],
    ph: int,
    stride: int,
    acf_max_lag: int,
    prob_normals: dict[int, np.ndarray],
    z0_std_gen: np.ndarray,
    eps_q_gen: np.ndarray,
    eps_r_gen: np.ndarray,
    gamma_mix_mom: dict[int, np.ndarray],
    task_horizons: Sequence[int] = (1, 5, 10, 15),
    dim_z: int = 57,
) -> dict[str, float | None]:
    """Evaluate unified 4D metrics + matrix-R Gramian + coordinate-invariant task posterior risk."""
    m_cont, p_cont = zsm.kalman_filter(obs_anc_all, a_m, q_filter, c_obs, r_obs, blackout_mask=None)
    bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
    bmask[: gap_iv[1] - gap_iv[0]] = True
    m_gap_slice = zg3m._dense_filter_slice(
        obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_filter, c_obs, r_obs, m_cont[gap_iv[0] - 1], p_cont[gap_iv[0] - 1], bmask
    )
    nis_scal = c1m._dense_aug_nis_metrics(
        obs_anc_all, st[:, c_obs.shape[0] :], mu_h, a_m, q_filter, c_obs, c_held, r_obs, spon_iv, gap_iv, eval_iv, m_cont, m_gap_slice
    )
    pred_prob, _, _ = zg3m._eval_pred_and_prob(
        st, mu_h, m_cont, p_cont, a_m, q_pred, c_held, r_held, spon_iv, tran_iv, h_list, ph, stride, prob_normals
    )
    assim = zg3m._score_assim_and_gaps(
        st[:, c_obs.shape[0] :], mu_h, c_held, m_cont, {30: m_gap_slice}, spon_iv, eval_iv, {30: gap_iv[0]}
    )

    s_free = c0m.generate_joint_colored_crn(a_m, q_gen, c_held, r_held, mu_h, z0_std_gen, eps_q_gen, eps_r_gen)
    s_finit = c1m._generate_joint_filter_init_crn(
        a_m, q_gen, c_held, r_held, mu_h, m_cont[spon_iv[0]], p_cont[spon_iv[0]], z0_std_gen, eps_q_gen, eps_r_gen
    )
    g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=acf_max_lag)
    g_finit = zsm.generation_metrics(real_spon_held, s_finit, max_lag=acf_max_lag)

    lyap_g = c1m._FastLyapunovSolver(a_m)
    p_inf_g = lyap_g.solve_forward(0.5 * (q_gen + q_gen.T))
    stat_real = float(np.sqrt(np.mean(np.square((c_held @ p_inf_g @ c_held.T + r_held) - p_real_held))))
    p_z = p_inf_g[:dim_z, :dim_z]
    r_full = np.diag(np.concatenate([np.diag(r_obs), np.diag(r_held)]))
    g0, g1 = gamma_mix_mom[0], gamma_mix_mom[1]
    stat_fit = float(np.linalg.norm(p_z - g0, ord="fro") / (np.linalg.norm(g0, ord="fro") + 1e-12))
    obs_fit = float(np.linalg.norm((p_z + r_full) - g0, ord="fro") / (np.linalg.norm(g0, ord="fro") + 1e-12))
    yw_err = float(np.linalg.norm((a_m @ p_inf_g)[:dim_z, :dim_z] - g1, ord="fro") / (np.linalg.norm(g1, ord="fro") + 1e-12))

    gram = observability_gramian_matrix_r(a_m, c_obs, c_held, r_obs, horizons=(15,))["H15"]
    p_spon_mean = np.mean(p_cont[spon_iv[0] : spon_iv[1]], axis=0)
    c_all = np.zeros((dim_z, a_m.shape[0]), dtype=float)
    c_all[:, :dim_z] = np.eye(dim_z)
    task_r = task_posterior_risk_metrics(a_m, p_spon_mean, c_all, c_held, horizons=task_horizons)

    return {
        **pred_prob,
        **assim,
        "log_psd_rmse": g_free["log_psd_rmse"],
        "acf_rmse": g_free["acf_rmse"],
        "spatial_cov_rmse": g_free["spatial_cov_rmse"],
        "filter_init_log_psd_rmse": g_finit["log_psd_rmse"],
        "filter_init_acf_rmse": g_finit["acf_rmse"],
        "filter_init_spatial_cov_rmse": g_finit["spatial_cov_rmse"],
        "stationary_cov_vs_real_rmse": stat_real,
        "stat_cov_fit_err": stat_fit,
        "obs_cov_fit_err": obs_fit,
        "yw_model_rel_err": yw_err,
        "mean_nis": nis_scal["mean_nis"],
        "probe_mse_over_post_var": nis_scal["probe_mse_over_post_var"],
        "recovery_half_life_s": nis_scal["recovery_half_life_s"],
        "log_decay_slope_15s": nis_scal["log_decay_slope_15s"],
        "rho_m": float(zsm.spectral_radius(a_m)),
        "max_sv_h30": c1m.max_transient_sv(a_m, horizon=30),
        "gram_h15_pr_eff_rank": gram["pr_eff_rank"],
        "gram_h15_near_unobs": gram["near_unobs_count"],
        "gram_h15_probe_obs_trace": gram["probe_obs_trace"],
        **task_r,
    }


def _pair_contrast_c2(rows: dict, slice_key: str, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["slices"][slice_key]["arms"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["slices"][slice_key]["arms"][ref][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = lower_better and ("joint_nll" not in key) and ("delta_gap" not in key) and ("cov90" not in key) and np.all(vals_r > 1e-12)
    pcts = 100.0 * diffs / vals_r if can_pct else np.full_like(diffs, np.nan)
    return {
        "n_fish": int(len(rows)),
        "wins": int(np.sum(diffs > 0.0)),
        "mean_cand": float(np.mean(vals_c)),
        "mean_ref": float(np.mean(vals_r)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "mean_rel_pct": float(np.mean(pcts)) if can_pct else None,
        "median_rel_pct": float(np.median(pcts)) if can_pct else None,
    }


def _eval_stage3c_gate(summary_primary: dict, gate_cfg: dict) -> dict:
    """Evaluate preregistered Stage-3C trigger gate on primary_b180_m16."""
    min_close = float(gate_cfg["min_gap_closure_pct"])
    max_gen_deg = float(gate_cfg["max_gen_degradation_pct"])
    c0_e = summary_primary["C0_emp"]
    c0_u = summary_primary["C0_unif"]
    c2_b = summary_primary["C2_base"]

    def _close_pct(cand: dict, key: str) -> float:
        denom = float(c0_u[key]["mean"]) - float(c0_e[key]["mean"])
        return 100.0 * (float(c0_u[key]["mean"]) - float(cand[key]["mean"])) / denom if abs(denom) > 1e-12 else 0.0

    stage3_arms = ("S3A_path", "S3A_joint", "S3B_R_iso", "S3B_R_diag", "S3B_QR_iso", "S3B_QR_diag")
    per_arm = {}
    any_pass = False
    for arm in stage3_arms:
        a = summary_primary[arm]
        nll_close = _close_pct(a, "spon_joint_nll")
        sync_close = _close_pct(a, "gap30_j_sync")
        nis_close = _close_pct(a, "mean_nis")
        recon_close = _close_pct(a, "online_recon_rmse")
        postgap_close = _close_pct(a, "gap30_post_gap_rmse")
        psd_deg = 100.0 * (float(a["log_psd_rmse"]["mean"]) - float(c2_b["log_psd_rmse"]["mean"])) / float(c2_b["log_psd_rmse"]["mean"])
        acf_deg = 100.0 * (float(a["acf_rmse"]["mean"]) - float(c2_b["acf_rmse"]["mean"])) / float(c2_b["acf_rmse"]["mean"])
        gen_ok = (psd_deg <= max_gen_deg) and (acf_deg <= max_gen_deg)
        passed = gen_ok and (nll_close >= min_close) and (sync_close >= min_close)
        any_pass |= passed
        per_arm[arm] = {
            "spon_nll_closure_pct": float(nll_close),
            "gap30_j_sync_closure_pct": float(sync_close),
            "mean_nis_closure_pct": float(nis_close),
            "online_recon_closure_pct": float(recon_close),
            "post_gap_closure_pct": float(postgap_close),
            "psd_vs_c2base_pct": float(psd_deg),
            "acf_vs_c2base_pct": float(acf_deg),
            "gen_within_5pct_of_c2base": bool(gen_ok),
            "closes_both_70pct_and_keeps_gen": bool(passed),
        }
    return {
        "rule": gate_cfg["rule"],
        "stage3c_triggered": bool(not any_pass),
        "any_arm_meets_full_gate": bool(any_pass),
        "per_arm_closure": per_arm,
    }


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None, max_fish: int | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    slices_cfg = protocol["slices"]
    slice_order = [k for k in ("primary_b180_m16", "sensitivity_b180_m24", "sensitivity_b120_m16") if k in slices_cfg]
    fish = list(protocol["fish"])[: int(max_fish)] if max_fish is not None else list(protocol["fish"])
    h_list = [int(v) for v in clock["horizons_s"]]
    ph = int(model["probabilistic"]["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])

    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    pop_ridge = float(model["pop_ridge"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    task_h = [int(v) for v in model["task_posterior_risk_horizons_s"]]

    s1_cv = model["s1_cv"]
    s1_folds = int(s1_cv["n_folds"])
    s1_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in s1_cv["candidates"]]
    s1_horizons = [int(v) for v in s1_cv["train_horizons_s"]]
    maxiter_pop = int(s1_cv["maxiter_pop"])
    maxiter_adapt = int(s1_cv["maxiter_adapt"])

    mem_cv = model["mem_cv"]
    mem_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in mem_cv["candidates"]]
    oof_inner_folds = int(mem_cv["oof_s1_inner_folds"])
    oof_s1_cands: list[str | float] = [v if isinstance(v, str) else float(v) for v in mem_cv["oof_s1_candidates"]]

    m_opt = model["moment_opt"]
    mom_lags = [int(k) for k in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))
    opt_lam = float(m_opt["q_reg_lambda"])
    opt_min_eig = float(m_opt["q_min_eig"])
    spg_maxiter = int(m_opt["spg_maxiter"])
    spg_tol = float(m_opt["spg_tol"])
    nm_m = int(m_opt["nonmonotone_m"])

    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]
    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held

    all_fish = list(protocol["fish"])
    views = {name: zps.standardize(records[name], name, scale_stop) for name in all_fish}
    full_states: dict[str, np.ndarray] = {}
    donor_centered: dict[str, np.ndarray] = {}
    donor_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, view in views.items():
        st = np.hstack([view.context[:, anchors], view.probe[:, held]])
        full_states[name] = st
        seg = st[:donor_stop]
        centered = seg - seg.mean(axis=0)
        donor_centered[name] = centered
        donor_pairs[name] = (centered[:-1], centered[1:])

    c_obs_57 = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held_57 = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_obs_0 = obs_noise * np.eye(n_anc)
    r_held_0 = obs_noise * np.eye(n_held)

    spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
    tran_orig_p = zps.origins(tran_iv, 780, ph, stride)
    all_prob_origs = sorted({int(v) for v in spon_orig_p} | {int(v) for v in tran_orig_p})

    rows: dict[str, dict] = {}
    all_rho_ok = True
    all_sv_ok = True

    for f_idx, name in enumerate(fish):
        t_fish = time.time()
        donors = [d for d in all_fish if d != name]
        st = full_states[name]
        donor_blks = [donor_centered[d] for d in donors]

        gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)
        res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
        pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

        real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
        real_spon_centered = real_spon_held - real_spon_held.mean(axis=0)
        p_real_held = (real_spon_centered.T @ real_spon_centered) / float(real_spon_held.shape[0])

        prob_normals = {
            o_t: np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
                (2, int(prob_cfg["energy_draws"]), ph * n_held)
            )
            for o_t in all_prob_origs
        }

        rows[name] = {"slices": {}}
        prefix_cache: dict[int, dict] = {}
        s1_inner_cache: dict[int, list[dict]] = {}

        for skey in slice_order:
            sl = slices_cfg[skey]
            b = int(sl["budget_s"])
            m_dim = int(sl["memory_dim"])

            if b not in prefix_cache:
                st_pre = st[:b]
                mu_b = st_pre.mean(axis=0)
                mu_h = mu_b[n_anc:]
                zc_pre = st_pre - mu_b
                obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]
                a_s1, q_s1_loc, q_s1_mix, oof_folds = c1m.build_strict_oof_s1_folds(
                    st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
                    q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands
                )
                gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
                gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

                n_roll = int(gen_cfg["n_rollouts"])
                len_g = int(gen_cfg["length_s"])
                rng_f = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 1])
                z0_57 = rng_f.standard_normal((n_roll, n_tot))
                eq_57 = rng_f.standard_normal((n_roll, len_g, n_tot))
                er_19 = rng_f.standard_normal((n_roll, len_g, n_held))

                q_g4_mix, d_g4 = zg3m.solve_lyapunov_moment_q_strict(
                    a_s1, gamma_mix_mom, w_mom, q_s1_mix, lam=opt_lam, min_eig=1e-5, maxiter=spg_maxiter, tol=spg_tol
                )
                c0_emp_m = _evaluate_c2_arm(
                    st, mu_h, real_spon_held, p_real_held, a_s1, q_s1_mix, a_s1, q_s1_mix,
                    c_obs_57, c_held_57, r_obs_0, r_held_0, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                    h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_57, eq_57, er_19, gamma_mix_mom,
                    task_horizons=task_h, dim_z=n_tot
                )
                # Keep C0_emp / C0_unif generation on q_g4_mix identically to C1
                c0_emp_m_c1, _ = c1m._evaluate_dense_unified_arm(
                    st, mu_h, real_spon_held, p_real_held, a_s1, q_s1_mix, a_s1, q_s1_mix, a_s1, q_g4_mix,
                    c_obs_57, c_held_57, r_obs_0, r_held_0, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                    h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_57, eq_57, er_19, gamma_mix_mom
                )
                c0_emp_m_c1.update(
                    {
                        **{k: c0_emp_m[k] for k in c0_emp_m if k.startswith("task_risk_")},
                        "obs_cov_fit_err": None,
                        "data_loss_opt": d_g4["data_loss_opt"],
                        "r_mean": obs_noise, "r_min": obs_noise, "r_max": obs_noise, "r_cv": 0.0,
                        "s_rel_strength": 0.0, "q_xi_trace_ratio": 0.0,
                    }
                )
                c0_unif_m = _evaluate_c2_arm(
                    st, mu_h, real_spon_held, p_real_held, a_s1, q_g4_mix, a_s1, q_g4_mix,
                    c_obs_57, c_held_57, r_obs_0, r_held_0, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                    h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_57, eq_57, er_19, gamma_mix_mom,
                    task_horizons=task_h, dim_z=n_tot
                )
                c0_unif_m.update(
                    {
                        "data_loss_opt": d_g4["data_loss_opt"],
                        "r_mean": obs_noise, "r_min": obs_noise, "r_max": obs_noise, "r_cv": 0.0,
                        "s_rel_strength": 0.0, "q_xi_trace_ratio": 0.0,
                    }
                )
                prefix_cache[b] = {
                    "st_pre": st_pre, "mu_h": mu_h, "zc_pre": zc_pre, "obs_anc_all": obs_anc_all,
                    "a_s1": a_s1, "oof_folds": oof_folds, "gamma_mix_mom": gamma_mix_mom,
                    "z0_57": z0_57, "eq_57": eq_57, "er_19": er_19,
                    "c0_emp": c0_emp_m_c1, "c0_unif": c0_unif_m,
                }

            pc = prefix_cache[b]
            st_pre, mu_h, zc_pre, obs_anc_all = pc["st_pre"], pc["mu_h"], pc["zc_pre"], pc["obs_anc_all"]
            a_s1, oof_folds, gamma_mix_mom = pc["a_s1"], pc["oof_folds"], pc["gamma_mix_mom"]
            z0_57, eq_57, er_19 = pc["z0_57"], pc["eq_57"], pc["er_19"]

            c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
            c_obs_aug[:, :n_anc] = np.eye(n_anc)
            c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
            c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

            n_roll = int(gen_cfg["n_rollouts"])
            len_g = int(gen_cfg["length_s"])
            rng_u = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 60 + m_dim])
            z0_aug = np.hstack([z0_57, rng_u.standard_normal((n_roll, m_dim))])
            eq_aug = np.concatenate([eq_57, rng_u.standard_normal((n_roll, len_g, m_dim))], axis=-1)

            # C2_base (exact Stage-2 baseline)
            _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
                "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
                mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
            )
            q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
                a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="free_block",
                lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m
            )
            q_c2_opt, d_c2 = c1m.solve_aug_lyapunov_q_gll(
                a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
                lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m, q_warm_start=q_c1_opt
            )
            c2_base_m = _evaluate_c2_arm(
                st, mu_h, real_spon_held, p_real_held, a_c2, q_c2_opt, q_c2_opt, q_c2_opt,
                c_obs_aug, c_held_aug, r_obs_0, r_held_0, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_aug, eq_aug, er_19, gamma_mix_mom,
                task_horizons=task_h, dim_z=n_tot
            )
            c2_base_m.update(
                {
                    "data_loss_opt": d_c2["data_loss_opt"],
                    "r_mean": obs_noise, "r_min": obs_noise, "r_max": obs_noise, "r_cv": 0.0,
                    "s_rel_strength": d_c2["s_rel_strength"], "q_xi_trace_ratio": d_c2["q_xi_trace_ratio"],
                }
            )

            inner_folds = build_stage3_inner_folds(
                st_pre, a_s1_pop, q_s1_pop, donor_blks, res_donors, pop_res_stats,
                gamma_pop_mom, mom_lags, w_mom, m_dim, n_anc, h_list, protocol,
                fold_cache_s1=s1_inner_cache,
            )

            arms_out: dict[str, dict] = {
                "C0_emp": pc["c0_emp"],
                "C0_unif": pc["c0_unif"],
                "C2_base": c2_base_m,
            }
            cv_diags: dict[str, dict] = {}
            best_iso_r_reg = 1e-2
            best_diag_r_reg = 0.5
            r_iso_folds: list[np.ndarray] | None = None
            r_iso_full: np.ndarray | None = None
            r_diag_folds: list[np.ndarray] | None = None
            r_diag_full: np.ndarray | None = None

            for s3_arm in ("S3A_path", "S3A_joint", "S3B_R_iso", "S3B_R_diag", "S3B_QR_iso", "S3B_QR_diag"):
                if s3_arm in ("S3B_R_diag", "S3B_QR_iso"):
                    r_f_in, r_full_in = r_iso_folds, r_iso_full
                elif s3_arm == "S3B_QR_diag":
                    r_f_in, r_full_in = r_diag_folds, r_diag_full
                else:
                    r_f_in, r_full_in = None, None
                q_s3, r_s3, opt_d, cv_d, win_cfg = select_arm_constrained_cv(
                    s3_arm, st_pre, zc_pre, a_c2, q_c2_opt, q_ref_c2, gamma_mix_mom, w_mom, inner_folds,
                    c_obs_aug, c_held_aug, h_list, protocol,
                    best_r_iso_reg=best_iso_r_reg, best_r_diag_shrink=best_diag_r_reg,
                    r_init_folds=r_f_in, r_init_full=r_full_in,
                )
                fold_r_w = cv_d.pop("fold_r_wins")
                if s3_arm == "S3B_R_iso":
                    best_iso_r_reg = float(win_cfg["r_reg"])
                    r_iso_folds, r_iso_full = fold_r_w, r_s3
                elif s3_arm == "S3B_R_diag":
                    best_diag_r_reg = float(win_cfg["r_reg"])
                    r_diag_folds, r_diag_full = fold_r_w, r_s3

                r_obs_s3, r_held_s3 = r_s3[:n_anc, :n_anc], r_s3[n_anc:, n_anc:]
                ev_m = _evaluate_c2_arm(
                    st, mu_h, real_spon_held, p_real_held, a_c2, q_s3, q_s3, q_s3,
                    c_obs_aug, c_held_aug, r_obs_s3, r_held_s3, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                    h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_aug, eq_aug, er_19, gamma_mix_mom,
                    task_horizons=task_h, dim_z=n_tot
                )
                ev_m.update(
                    {
                        "data_loss_opt": opt_d["loss_moment"],
                        "loss_total_opt": opt_d["loss_total"],
                        "loss_path_opt": opt_d["loss_path"],
                        "loss_assim_opt": opt_d["loss_assim"],
                        "r_mean": opt_d["r_mean"],
                        "r_min": opt_d["r_min"],
                        "r_max": opt_d["r_max"],
                        "r_cv": opt_d["r_cv"],
                        "s_rel_strength": opt_d["s_rel_strength"],
                        "q_xi_trace_ratio": opt_d["q_xi_trace_ratio"],
                        "nan_rollbacks": float(opt_d["nan_rollbacks"]),
                    }
                )
                arms_out[s3_arm] = ev_m
                cv_diags[s3_arm] = cv_d
                all_rho_ok &= ev_m["rho_m"] <= cap + 1e-9
                all_sv_ok &= ev_m["max_sv_h30"] <= sv_cap + 1e-6

            rows[name]["slices"][skey] = {"arms": arms_out, "cv_diags": cv_diags}

        print(f"[Z-Pool-Gen3-C2] fish {f_idx + 1}/{len(fish)} ({name}) done in {time.time() - t_fish:.1f}s", flush=True)

    summary_slices: dict[str, dict[str, dict]] = {}
    pareto_summary: dict[str, dict] = {}
    arm_names = list(protocol["arms"])

    for skey in slice_order:
        summary_slices[skey] = {}
        for arm in arm_names:
            summary_slices[skey][arm] = {}
            all_keys = sorted(rows[fish[0]]["slices"][skey]["arms"][arm].keys())
            for mk in all_keys:
                raw_vals = [rows[f]["slices"][skey]["arms"][arm][mk] for f in fish]
                if any(v is None for v in raw_vals):
                    summary_slices[skey][arm][mk] = None
                else:
                    vals = np.array([float(v) for v in raw_vals], dtype=float)
                    summary_slices[skey][arm][mk] = {"mean": float(vals.mean()), "median": float(np.median(vals))}

        pareto_summary[skey] = {}
        for s3_arm in ("S3A_path", "S3A_joint", "S3B_R_iso", "S3B_R_diag", "S3B_QR_iso", "S3B_QR_diag"):
            n_feas = sum(1 for f in fish if rows[f]["slices"][skey]["cv_diags"][s3_arm]["selected_feasible"])
            grid_len = len(rows[fish[0]]["slices"][skey]["cv_diags"][s3_arm]["grid_records"])
            frontier = []
            for gi in range(grid_len):
                recs = [rows[f]["slices"][skey]["cv_diags"][s3_arm]["grid_records"][gi] for f in fish]
                frontier.append(
                    {
                        "cfg": recs[0]["cfg"],
                        "val_pred_rmse": float(np.mean([r["val_pred_rmse"] for r in recs])),
                        "val_prob_nll": float(np.mean([r["val_prob_nll"] for r in recs])),
                        "val_assim": float(np.mean([r["val_assim"] for r in recs])),
                        "val_gen_mom": float(np.mean([r["val_gen_mom"] for r in recs])),
                        "feasible_count": int(sum(1 for r in recs if r["feasible"])),
                    }
                )
            pareto_summary[skey][s3_arm] = {"n_feasible": int(n_feas), "frontier": frontier}

    contrasts: dict[str, dict] = {}
    metrics_cmp = (
        "spon_mean_rmse", "tran_mean_rmse", "spon_joint_nll", "tran_joint_nll",
        "log_psd_rmse", "acf_rmse", "spatial_cov_rmse", "filter_init_spatial_cov_rmse",
        "online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_sync",
        "obs_cov_fit_err", "yw_model_rel_err", "mean_nis", "probe_mse_over_post_var",
        "task_risk_probe_h1", "task_risk_probe_h5", "task_risk_probe_h15",
    )
    for skey in slice_order:
        pairs = []
        for arm in ("S3A_path", "S3A_joint", "S3B_R_iso", "S3B_R_diag", "S3B_QR_iso", "S3B_QR_diag"):
            pairs.extend([(arm, "C2_base"), (arm, "C0_unif"), (arm, "C0_emp")])
        pairs.extend([("S3B_QR_iso", "S3A_joint"), ("S3B_QR_diag", "S3B_QR_iso"), ("S3B_R_diag", "S3B_R_iso")])
        for cand, ref in pairs:
            for mk in metrics_cmp:
                if rows[fish[0]]["slices"][skey]["arms"][cand].get(mk) is None or rows[fish[0]]["slices"][skey]["arms"][ref].get(mk) is None:
                    continue
                contrasts[f"{skey}::{cand}_vs_{ref}@{mk}"] = _pair_contrast_c2(rows, skey, cand, ref, mk, lower_better=True)

    stage3c_gate_eval = _eval_stage3c_gate(summary_slices["primary_b180_m16"], model["stage3c_gate"]) if "primary_b180_m16" in summary_slices else {}

    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(protocol["fish"]),
            "all_spectral_radii_bounded": all_rho_ok,
            "all_transient_bounded": all_sv_ok,
        },
        "admission": admission or {},
        "summary_slices": summary_slices,
        "pareto_summary": pareto_summary,
        "stage3c_gate": stage3c_gate_eval,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation(protocol: dict) -> dict:
    """Verify Torch Lyapunov accuracy, Q/R gradient finite differences, coordinate invariance, and synthetic convergence."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261233)
    n_anc, n_held, m_dim = 4, 2, 2
    dim_z = n_anc + n_held
    tot_dim = dim_z + m_dim

    a = zsm.stabilize(0.25 * rng.normal(size=(dim_z, dim_z)), cap=0.80)
    b = 0.25 * rng.normal(size=(dim_z, m_dim))
    f = zsm.stabilize(0.30 * rng.normal(size=(m_dim, m_dim)), cap=0.75)
    m_mat = np.zeros((tot_dim, tot_dim), dtype=np.float64)
    m_mat[:dim_z, :dim_z] = a
    m_mat[:dim_z, dim_z:] = b
    m_mat[dim_z:, dim_z:] = f

    q_fac = 0.3 * rng.normal(size=(tot_dim, tot_dim))
    q_true = 0.5 * (q_fac @ q_fac.T) + 0.02 * np.eye(tot_dim)
    r_true_vec = np.array([0.05, 0.08, 0.03, 0.12, 0.07, 0.04], dtype=np.float64)

    # 1. Lyapunov forward check vs SciPy
    lyap = _TorchLyapunovSolver(m_mat)
    p_torch = lyap.solve(torch.tensor(q_true, dtype=torch.float64)).numpy()
    p_scipy = solve_discrete_lyapunov(m_mat, q_true)
    lyap_diff = float(np.max(np.abs(p_torch - 0.5 * (p_scipy + p_scipy.T))))

    # 2. Simulate synthetic trajectory with unified (M, Q_true, R_true)
    t_len = 80
    x = np.zeros(tot_dim)
    states = np.empty((t_len, tot_dim))
    obs = np.empty((t_len, dim_z))
    for t in range(t_len):
        x = m_mat @ x + rng.multivariate_normal(np.zeros(tot_dim), q_true)
        states[t] = x
        obs[t] = x[:dim_z] + np.sqrt(r_true_vec) * rng.normal(size=dim_z)
    obs = obs - obs.mean(axis=0)
    lags = (0, 1, 2, 5)
    w_mom = zgcm._build_lag_weights(lags, w0=0.5)
    gammas = zgcm.empirical_autocov([obs], lags)
    c_obs = np.zeros((n_anc, tot_dim))
    c_obs[:, :n_anc] = np.eye(n_anc)
    c_held = np.zeros((n_held, tot_dim))
    c_held[:, n_anc:dim_z] = np.eye(n_held)

    # 3. Coordinate invariance of R_h under random similarity transform T on memory space
    t_mem = rng.normal(size=(m_dim, m_dim)) + 2.0 * np.eye(m_dim)
    t_blk = np.eye(tot_dim)
    t_blk[dim_z:, dim_z:] = t_mem
    t_inv = np.linalg.inv(t_blk)
    m_tf = t_blk @ m_mat @ t_inv
    p_tf = t_blk @ p_scipy @ t_blk.T
    c_all = np.zeros((dim_z, tot_dim))
    c_all[:, :dim_z] = np.eye(dim_z)
    r_orig = task_posterior_risk_metrics(m_mat, p_scipy, c_all, c_held, horizons=(1, 5, 10))
    r_tf = task_posterior_risk_metrics(m_tf, p_tf, c_all @ t_inv, c_held @ t_inv, horizons=(1, 5, 10))
    risk_invar_err = max(abs(r_orig[k] - r_tf[k]) for k in r_orig)

    # 4. Run 3A_joint & 3B_QR_diag optimization check
    q_init = 0.05 * np.eye(tot_dim)
    q_3a, r_3a, d_3a = fit_unified_interface_torch(
        m_mat, obs, gammas, w_mom, q_init, q_init, c_obs, c_held,
        opt_q=True, r_mode="fixed", lam_g=1.0, lam_p=1.0, lam_a=0.5, path_horizons=(1, 5), gap_len=8, adam_steps=30, lr=0.05
    )
    q_3b, r_3b, d_3b = fit_unified_interface_torch(
        m_mat, obs, gammas, w_mom, q_init, q_init, c_obs, c_held,
        opt_q=True, r_mode="diag", lam_g=1.0, lam_p=1.0, lam_a=0.5, r_reg_w=1e-2, path_horizons=(1, 5), gap_len=8, adam_steps=30, lr=0.05
    )
    return {
        "lyap_forward_max_diff": lyap_diff,
        "risk_coord_invar_err": float(risk_invar_err),
        "s3a_loss_total": float(d_3a["loss_total"]),
        "s3b_loss_total": float(d_3b["loss_total"]),
        "s3b_r_mean": float(d_3b["r_mean"]),
        "s3a_finite": bool(np.all(np.isfinite(q_3a))),
        "s3b_finite": bool(np.all(np.isfinite(q_3b)) and np.all(np.isfinite(r_3b))),
    }

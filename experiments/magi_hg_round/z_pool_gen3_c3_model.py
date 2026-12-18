"""Stage-3 Z-Pool-Gen3-C3 model: low-param Q/R, progressive unidir dynamics (B, F), closed-loop recovery Gramian & gated CV."""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
import torch

from . import s2_companion_audit_model as scam
from . import z_pool_adapt_model as zpa
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen3_c2_model as c2m
from . import z_pool_gen3_closure_model as zg3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm


# ---------------------------------------------------------------------------
# 1. Differentiable Lyapunov, Low-Param SPD Q, Unidir M & Closed-Loop Recovery
# ---------------------------------------------------------------------------


def solve_discrete_lyapunov_torch(
    m_t: torch.Tensor,
    q_t: torch.Tensor,
    n_doubling: int = 14,
) -> torch.Tensor:
    """Differentiable discrete Lyapunov solver P = M P M^T + Q via Smith doubling (2^14 = 16384 horizon)."""
    a = m_t
    p = 0.5 * (q_t + q_t.T)
    for _ in range(int(n_doubling)):
        p = p + a @ p @ a.T
        a = a @ a
    return 0.5 * (p + p.T)


def _sigmoid_bounds_torch(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return float(lo) + (float(hi) - float(lo)) * torch.sigmoid(raw)


def _inv_sigmoid_linear_np(val: float | np.ndarray, lo: float, hi: float) -> np.ndarray:
    s = np.clip((np.asarray(val, dtype=np.float64) - float(lo)) / max(float(hi) - float(lo), 1e-12), 1e-6, 1.0 - 1e-6)
    return np.log(s / (1.0 - s))


def _exp_sigmoid_bounds_torch(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    ln_lo = float(np.log(lo))
    ln_hi = float(np.log(hi))
    return torch.exp(ln_lo + (ln_hi - ln_lo) * torch.sigmoid(raw))


def _inv_exp_sigmoid_np(val: float | np.ndarray, lo: float, hi: float) -> np.ndarray:
    ln_lo = float(np.log(lo))
    ln_hi = float(np.log(hi))
    lv = np.clip(np.log(np.asarray(val, dtype=np.float64)), ln_lo + 1e-6, ln_hi - 1e-6)
    s = np.clip((lv - ln_lo) / max(ln_hi - ln_lo, 1e-12), 1e-6, 1.0 - 1e-6)
    return np.log(s / (1.0 - s))


def lowparam_q_from_scalars_torch(
    q_joint_t: torch.Tensor,
    q_block_t: torch.Tensor,
    alpha_z: torch.Tensor,
    alpha_u: torch.Tensor,
    gamma: torch.Tensor,
    delta: torch.Tensor,
    dim_z: int = 57,
) -> torch.Tensor:
    """Construct strict SPD Q = D [(1-gamma) Q_block + gamma Q_joint] D^T + delta * I."""
    tot = q_joint_t.shape[0]
    m_dim = tot - int(dim_z)
    q_g = (1.0 - gamma) * q_block_t + gamma * q_joint_t
    q_g = 0.5 * (q_g + q_g.T)
    sz = torch.sqrt(alpha_z)
    su = torch.sqrt(alpha_u)
    d_vec = torch.cat([sz.expand(int(dim_z)), su.expand(m_dim)])
    q_scaled = d_vec[:, None] * q_g * d_vec[None, :]
    q_out = 0.5 * (q_scaled + q_scaled.T) + delta * torch.eye(tot, dtype=torch.float64)
    return 0.5 * (q_out + q_out.T)


def parameterize_lowparam_q_torch(
    raw_params: dict[str, torch.Tensor] | None,
    q_joint_t: torch.Tensor,
    q_block_t: torch.Tensor,
    q_mode: str,
    dim_z: int = 57,
    alpha_bounds: tuple[float, float] = (0.2, 5.0),
    delta_bounds: tuple[float, float] = (1e-6, 0.2),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return SPD Q_aug and scalar diagnostics for q_mode in ('fixed', 'lowparam')."""
    if q_mode == "fixed" or raw_params is None:
        one = torch.tensor(1.0, dtype=torch.float64)
        zero = torch.tensor(0.0, dtype=torch.float64)
        return q_joint_t, {"alpha_z": one, "alpha_u": one, "gamma": one, "delta": zero}
    if q_mode == "lowparam":
        az = _exp_sigmoid_bounds_torch(raw_params["raw_az"], alpha_bounds[0], alpha_bounds[1])
        au = _exp_sigmoid_bounds_torch(raw_params["raw_au"], alpha_bounds[0], alpha_bounds[1])
        gam = torch.sigmoid(raw_params["raw_gamma"])
        delt = _exp_sigmoid_bounds_torch(raw_params["raw_delta"], delta_bounds[0], delta_bounds[1])
        q_out = lowparam_q_from_scalars_torch(q_joint_t, q_block_t, az, au, gam, delt, dim_z=dim_z)
        return q_out, {"alpha_z": az, "alpha_u": au, "gamma": gam, "delta": delt}
    raise ValueError(f"Unknown q_mode: {q_mode}")


def parameterize_unidir_m_torch(
    raw_dyn: dict[str, torch.Tensor] | None,
    a_fixed_t: torch.Tensor,
    b0_t: torch.Tensor,
    f0_t: torch.Tensor,
    dyn_mode: str,
    s_f_max: float,
    b_bounds: tuple[float, float] = (0.25, 2.5),
    s_f_min: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Construct upper-block-triangular M' preserving A_S1 and guaranteed rho(F') <= 0.98."""
    dim_z, m_dim = b0_t.shape
    zeros_uz = torch.zeros((m_dim, dim_z), dtype=torch.float64)
    one = torch.tensor(1.0, dtype=torch.float64)
    ones_b = torch.ones((m_dim,), dtype=torch.float64)

    if dyn_mode == "none" or raw_dyn is None:
        b_scale = ones_b
        s_f = one
        b_curr = b0_t
        f_curr = f0_t
    elif dyn_mode == "scalar_b":
        beta = _exp_sigmoid_bounds_torch(raw_dyn["raw_beta"], b_bounds[0], b_bounds[1])
        b_scale = beta.expand(m_dim)
        s_f = one
        b_curr = b0_t * beta
        f_curr = f0_t
    elif dyn_mode == "scalar_f":
        s_f = _sigmoid_bounds_torch(raw_dyn["raw_sf"], s_f_min, s_f_max)
        b_scale = ones_b
        b_curr = b0_t
        f_curr = f0_t * s_f
    elif dyn_mode == "scalar_bf":
        beta = _exp_sigmoid_bounds_torch(raw_dyn["raw_beta"], b_bounds[0], b_bounds[1])
        s_f = _sigmoid_bounds_torch(raw_dyn["raw_sf"], s_f_min, s_f_max)
        b_scale = beta.expand(m_dim)
        b_curr = b0_t * beta
        f_curr = f0_t * s_f
    elif dyn_mode == "diag_b_scalar_f":
        b_scale = _exp_sigmoid_bounds_torch(raw_dyn["raw_b_vec"], b_bounds[0], b_bounds[1])
        s_f = _sigmoid_bounds_torch(raw_dyn["raw_sf"], s_f_min, s_f_max)
        b_curr = b0_t * b_scale[None, :]
        f_curr = f0_t * s_f
    else:
        raise ValueError(f"Unknown dyn_mode: {dyn_mode}")

    top = torch.cat([a_fixed_t, b_curr], dim=1)
    bot = torch.cat([zeros_uz, f_curr], dim=1)
    m_curr = torch.cat([top, bot], dim=0)
    return m_curr, {"b_scale": b_scale, "beta_mean": torch.mean(b_scale), "s_f": s_f, "kappa": 1.0 - s_f}


def closed_loop_recovery_gramian_torch(
    m_t: torch.Tensor,
    k_gain: torch.Tensor,
    c_obs_t: torch.Tensor,
    c_held_t: torch.Tensor,
    p_inf_t: torch.Tensor,
    p_plus_t: torch.Tensor,
    gap_len: int = 30,
    rec_horizon: int = 30,
    p_d_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute steady-state Phi=(I-KC)M, G_rec(H)=sum_{h=0}^{H-1} (Phi^h)^T H_p^T H_p Phi^h, exact P_d, and tr(G_rec P_d)/n_p."""
    d = m_t.shape[0]
    n_held = float(c_held_t.shape[0])
    phi = (torch.eye(d, dtype=torch.float64) - k_gain @ c_obs_t) @ m_t

    hp = c_held_t
    g_rec = hp.T @ hp
    for _ in range(1, int(rec_horizon)):
        hp = hp @ phi
        g_rec = g_rec + hp.T @ hp
    g_rec = 0.5 * (g_rec + g_rec.T)

    if p_d_override is not None:
        p_d = p_d_override
    else:
        # Exact blackout initial mismatch under F_pre_gap subset F_end_gap: P_d = P_gap - P_+ >= 0
        m_gap = torch.linalg.matrix_power(m_t, int(gap_len))
        p_diff = p_inf_t - p_plus_t
        p_d = p_diff - m_gap @ p_diff @ m_gap.T
        p_d = 0.5 * (p_d + p_d.T)

    tr_val = torch.sum(g_rec * p_d) / n_held
    return phi, g_rec, p_d, tr_val


def closed_loop_recovery_gramian_np(
    m_np: np.ndarray,
    k_gain: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    p_inf: np.ndarray,
    p_plus: np.ndarray,
    gap_len: int = 30,
    rec_horizon: int = 30,
) -> dict[str, object]:
    """NumPy closed-loop Phi=(I-KC)M, finite-horizon G_rec(H), exact P_d, rho(Phi), max_sv, and tr(G_rec P_d)/n_held."""
    d = m_np.shape[0]
    n_held = float(c_held.shape[0])
    phi = (np.eye(d, dtype=float) - k_gain @ c_obs) @ m_np
    hp = c_held.copy()
    g_rec = hp.T @ hp
    max_sv = float(np.linalg.norm(hp, ord=2))
    for _ in range(1, int(rec_horizon)):
        hp = hp @ phi
        g_rec = g_rec + hp.T @ hp
        sv = float(np.linalg.norm(hp, ord=2))
        if sv > max_sv:
            max_sv = sv
    g_rec = 0.5 * (g_rec + g_rec.T)
    m_gap = np.linalg.matrix_power(m_np, int(gap_len))
    p_diff = p_inf - p_plus
    p_d = 0.5 * ((p_diff - m_gap @ p_diff @ m_gap.T) + (p_diff - m_gap @ p_diff @ m_gap.T).T)
    return {
        "phi": phi,
        "g_rec": g_rec,
        "p_d": p_d,
        "phi_ss_rho": float(zsm.spectral_radius(phi)),
        "phi_ss_max_probe_sv": max_sv,
        "g_rec_tr_pd": float(np.sum(g_rec * p_d) / n_held),
    }


def _exact_tvkf_unroll_torch(
    obs_anc: torch.Tensor,
    m_t: torch.Tensor,
    q_t: torch.Tensor,
    c_obs: torch.Tensor,
    r_obs: torch.Tensor,
    p_inf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable time-varying Kalman filter over [0, T): returns m_hist, innovs, nll_1_steps, p_last, k_last, s_last."""
    t_len, n_anc = obs_anc.shape
    d = m_t.shape[0]
    eye_d = torch.eye(d, dtype=torch.float64)
    p = 0.5 * (p_inf + p_inf.T)
    m = torch.zeros((d,), dtype=torch.float64)
    m_list: list[torch.Tensor] = []
    nll1_list: list[torch.Tensor] = []
    ln_2pi = float(np.log(2.0 * np.pi))

    for t in range(t_len):
        if t > 0:
            m = m_t @ m
            mp = m_t @ p @ m_t.T + q_t
            p = 0.5 * (mp + mp.T)
        cp = c_obs @ p
        s_mat = 0.5 * (cp @ c_obs.T + r_obs + (cp @ c_obs.T + r_obs).T)
        chol_s = torch.linalg.cholesky(s_mat)
        logdet_s = 2.0 * torch.sum(torch.log(torch.diag(chol_s)))
        innov = obs_anc[t] - c_obs @ m
        w = torch.linalg.solve_triangular(chol_s, innov.unsqueeze(1), upper=False).squeeze(1)
        nll1_list.append(0.5 * (ln_2pi + (logdet_s + torch.sum(w * w)) / float(n_anc)))
        k_gain = torch.cholesky_solve(cp, chol_s).T
        m = m + k_gain @ innov
        ikc = eye_d - k_gain @ c_obs
        p_up = ikc @ p @ ikc.T + k_gain @ r_obs @ k_gain.T
        p = 0.5 * (p_up + p_up.T)
        m_list.append(m)

    return torch.stack(m_list, dim=0), torch.stack(nll1_list, dim=0), p, k_gain, s_mat


def _build_loss_context(
    m_base_np: np.ndarray,
    zc_pre_np: np.ndarray,
    gammas_mix_np: dict[int, np.ndarray],
    w_mom: dict[int, float],
    q_joint_np: np.ndarray,
    c_obs_np: np.ndarray,
    c_held_np: np.ndarray,
    dim_z: int,
    path_horizons: Sequence[int] = (1, 5, 10, 15),
    burnin_steps: int = 10,
    r0: float = 1e-4,
    gap_len: int = 30,
) -> dict:
    tot_dim = int(m_base_np.shape[0])
    n_anc = int(c_obs_np.shape[0])
    n_held = int(c_held_np.shape[0])
    t_len = int(zc_pre_np.shape[0])
    ph = int(max(path_horizons))

    a_fixed = m_base_np[:dim_z, :dim_z].copy()
    b0 = m_base_np[:dim_z, dim_z:].copy()
    f0 = m_base_np[dim_z:, dim_z:].copy()
    rho_f0 = float(zsm.spectral_radius(f0))
    s_f_max = max(0.26, min(1.25, 0.98 / max(rho_f0, 1e-6)))

    q_joint_sym = 0.5 * (q_joint_np + q_joint_np.T)
    q_block_sym = np.zeros_like(q_joint_sym)
    q_block_sym[:dim_z, :dim_z] = q_joint_sym[:dim_z, :dim_z]
    q_block_sym[dim_z:, dim_z:] = q_joint_sym[dim_z:, dim_z:]

    # Fixed baseline blackout mismatch covariance C_0 = P_{d,base} (prevents cheating L_sync by collapsing Q)
    p_inf_0 = solve_discrete_lyapunov(m_base_np, q_joint_sym)
    p_inf_0 = 0.5 * (p_inf_0 + p_inf_0.T)
    with torch.no_grad():
        _, _, _, p_plus_0_t = c2m._steady_state_kf_torch(
            torch.tensor(m_base_np, dtype=torch.float64),
            torch.tensor(q_joint_sym, dtype=torch.float64),
            torch.tensor(c_obs_np, dtype=torch.float64),
            float(r0) * torch.eye(n_anc, dtype=torch.float64),
            torch.tensor(p_inf_0, dtype=torch.float64),
            n_riccati=30,
        )
    p_plus_0 = p_plus_0_t.numpy()
    m_gap_0 = np.linalg.matrix_power(m_base_np, int(gap_len))
    p_diff_0 = p_inf_0 - p_plus_0
    p_d_ref = 0.5 * ((p_diff_0 - m_gap_0 @ p_diff_0 @ m_gap_0.T) + (p_diff_0 - m_gap_0 @ p_diff_0 @ m_gap_0.T).T)
    eig_d, vec_d = np.linalg.eigh(p_d_ref)
    p_d_ref = vec_d @ np.diag(np.maximum(eig_d, 0.0)) @ vec_d.T
    p_d_ref = 0.5 * (p_d_ref + p_d_ref.T)

    zc_held_t = torch.tensor(zc_pre_np[:, n_anc:], dtype=torch.float64)
    orig_step = 5
    orig_start = max(int(burnin_steps), 5)
    orig_list = list(range(orig_start, t_len - ph, orig_step))
    true_paths = (
        torch.stack([zc_held_t[o + 1 : o + ph + 1].reshape(-1) for o in orig_list], dim=0)
        if orig_list
        else None
    )

    return {
        "dim_z": int(dim_z),
        "n_anc": n_anc,
        "n_held": n_held,
        "tot_dim": tot_dim,
        "m_dim": tot_dim - int(dim_z),
        "ph": ph,
        "burnin_steps": int(burnin_steps),
        "orig_list": orig_list,
        "true_paths": true_paths,
        "a_fixed_t": torch.tensor(a_fixed, dtype=torch.float64),
        "b0_t": torch.tensor(b0, dtype=torch.float64),
        "f0_t": torch.tensor(f0, dtype=torch.float64),
        "s_f_max": s_f_max,
        "q_joint_t": torch.tensor(q_joint_sym, dtype=torch.float64),
        "q_block_t": torch.tensor(q_block_sym, dtype=torch.float64),
        "p_d_ref_t": torch.tensor(p_d_ref, dtype=torch.float64),
        "c_obs_t": torch.tensor(c_obs_np, dtype=torch.float64),
        "c_held_t": torch.tensor(c_held_np, dtype=torch.float64),
        "obs_anc_t": torch.tensor(zc_pre_np[:, :n_anc], dtype=torch.float64),
        "zc_held_t": zc_held_t,
        "gammas_t": {int(k): torch.tensor(gammas_mix_np[int(k)], dtype=torch.float64) for k in w_mom},
        "w_mom": {int(k): float(v) for k, v in w_mom.items()},
        "mom_denom": sum(float(wk) * float(np.sum(np.square(gammas_mix_np[int(k)]))) for k, wk in w_mom.items()) + 1e-12,
        "max_mom_k": max(int(k) for k in w_mom),
    }


def _evaluate_c3_loss_torch(
    ctx: dict,
    raw_q: dict[str, torch.Tensor] | None,
    raw_r: torch.Tensor | None,
    raw_dyn: dict[str, torch.Tensor] | None,
    q_mode: str,
    r_mode: str,
    dyn_mode: str,
    filter_engine: str,
    weights: dict[str, float],
    r_bounds: tuple[float, float] = (1e-5, 2.0),
    r0: float = 1e-4,
    rec_horizon: int = 30,
    gap_len: int = 30,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Compute composite C3 loss under exact TVKF or approx Riccati filtering."""
    dim_z = ctx["dim_z"]
    n_anc = ctx["n_anc"]
    n_held = ctx["n_held"]
    ph = ctx["ph"]
    burnin = ctx["burnin_steps"]

    m_t, dyn_info = parameterize_unidir_m_torch(
        raw_dyn, ctx["a_fixed_t"], ctx["b0_t"], ctx["f0_t"], dyn_mode, s_f_max=ctx["s_f_max"]
    )
    q_t, q_info = parameterize_lowparam_q_torch(raw_q, ctx["q_joint_t"], ctx["q_block_t"], q_mode, dim_z=dim_z)
    r_vec, r_full = c2m.parameterize_r_eff(raw_r, r_mode, r_min=r_bounds[0], r_max=r_bounds[1], n_tot=dim_z, r0=r0)
    r_obs = r_full[:n_anc, :n_anc]
    r_held = r_full[n_anc:, n_anc:]

    p_inf = solve_discrete_lyapunov_torch(m_t, q_t, n_doubling=14)

    # Multi-lag moment loss (differentiable w.r.t. both M and Q and R_eff)
    max_mom_k = ctx["max_mom_k"]
    w_mom = ctx["w_mom"]
    gammas_t = ctx["gammas_t"]
    l_mom = torch.zeros((), dtype=torch.float64)
    ak = torch.eye(ctx["tot_dim"], dtype=torch.float64)
    for k in range(max_mom_k + 1):
        if k in w_mom:
            pred_k = (ak @ p_inf)[:dim_z, :dim_z]
            if k == 0:
                pred_k = pred_k + r_full
            l_mom = l_mom + float(w_mom[k]) * torch.sum((pred_k - gammas_t[k]) ** 2)
        if k < max_mom_k:
            ak = ak @ m_t
    l_mom = l_mom / ctx["mom_denom"]

    # Filtering, path NLL, online estimation MSE, and analytical closed-loop sync risk
    if filter_engine == "exact_tvkf":
        m_hist, nll1_steps, p_plus, k_gain, _ = _exact_tvkf_unroll_torch(
            ctx["obs_anc_t"], m_t, q_t, ctx["c_obs_t"], r_obs, p_inf
        )
        nll_1 = torch.mean(nll1_steps[burnin:])
    elif filter_engine.startswith("approx_riccati"):
        n_ric = int(filter_engine.split("_")[-1]) if filter_engine.split("_")[-1].isdigit() else 15
        _, s_mat, k_gain, p_plus = c2m._steady_state_kf_torch(
            m_t, q_t, ctx["c_obs_t"], r_obs, p_inf, n_riccati=n_ric
        )
        m_hist, innovs = c2m._unroll_kf_means_torch(ctx["obs_anc_t"], m_t, ctx["c_obs_t"], k_gain)
        chol_s = torch.linalg.cholesky(s_mat)
        logdet_s = 2.0 * torch.sum(torch.log(torch.diag(chol_s)))
        inn_ev = innovs[burnin:]
        w_inn = torch.linalg.solve_triangular(chol_s, inn_ev.T, upper=False)
        nll_1 = 0.5 * (float(np.log(2.0 * np.pi)) + (logdet_s + torch.mean(torch.sum(w_inn * w_inn, dim=0))) / float(n_anc))
    else:
        raise ValueError(f"Unknown filter_engine: {filter_engine}")

    if ctx["true_paths"] is not None:
        ca_blocks_t: list[torch.Tensor] = [ctx["c_held_t"]]
        curr_ca = ctx["c_held_t"]
        for _ in range(ph):
            curr_ca = curr_ca @ m_t
            ca_blocks_t.append(curr_ca)
        sigma_p = c2m._path_cov_torch(ca_blocks_t, q_t, p_plus, r_held, ph)
        chol_p = torch.linalg.cholesky(sigma_p)
        logdet_p = 2.0 * torch.sum(torch.log(torch.diag(chol_p)))
        phi_path = torch.cat(ca_blocks_t[1:], dim=0)
        mean_paths = m_hist[ctx["orig_list"]] @ phi_path.T
        err_paths = ctx["true_paths"] - mean_paths
        z_paths = torch.linalg.solve_triangular(chol_p, err_paths.T, upper=False)
        nll_15 = 0.5 * (float(np.log(2.0 * np.pi)) + (logdet_p + torch.mean(torch.sum(z_paths * z_paths, dim=0))) / float(ph * n_held))
    else:
        nll_15 = nll_1
    l_path = 0.5 * nll_1 + 0.5 * nll_15

    recon_held = m_hist[burnin:] @ ctx["c_held_t"].T
    l_est = torch.mean((recon_held - ctx["zc_held_t"][burnin:]) ** 2)

    _, _, _, g_rec_tr_pd = closed_loop_recovery_gramian_torch(
        m_t, k_gain, ctx["c_obs_t"], ctx["c_held_t"], p_inf, p_plus,
        gap_len=gap_len, rec_horizon=rec_horizon, p_d_override=ctx["p_d_ref_t"]
    )
    l_sync = g_rec_tr_pd / float(rec_horizon)

    # Regularization toward C2_base / R_0 / identity dynamics
    l_reg = torch.zeros((), dtype=torch.float64)
    lam_q_reg = float(weights.get("lam_q_reg", 1e-3))
    r_reg_w = float(weights.get("r_reg", 0.0))
    lam_dyn = float(weights.get("lam_dyn", 1e-2))
    lam_dyn_dir = float(weights.get("lam_dyn_dir", 5e-2))

    if q_mode == "lowparam" and lam_q_reg > 0.0:
        l_reg = l_reg + lam_q_reg * (
            torch.log(q_info["alpha_z"]) ** 2
            + torch.log(q_info["alpha_u"]) ** 2
            + (1.0 - q_info["gamma"]) ** 2
            + 0.1 * torch.log(q_info["delta"] / 1e-5) ** 2
        )
    if r_mode == "iso" and r_reg_w > 0.0:
        l_reg = l_reg + r_reg_w * (torch.log(r_vec[0]) - float(np.log(r0))) ** 2
    if dyn_mode != "none":
        l_reg = l_reg + lam_dyn * (torch.log(dyn_info["beta_mean"]) ** 2 + torch.log(dyn_info["s_f"]) ** 2)
        if dyn_mode == "diag_b_scalar_f":
            lb = torch.log(dyn_info["b_scale"])
            l_reg = l_reg + lam_dyn_dir * torch.mean((lb - torch.mean(lb)) ** 2)

    total = (
        float(weights["lam_g"]) * l_mom
        + float(weights["lam_p"]) * l_path
        + float(weights["lam_a_est"]) * l_est
        + float(weights["lam_a_sync"]) * l_sync
        + l_reg
    )
    parts = {
        "loss_total": float(total.detach().item()),
        "loss_moment": float(l_mom.detach().item()),
        "loss_path": float(l_path.detach().item()),
        "loss_est": float(l_est.detach().item()),
        "loss_sync": float(l_sync.detach().item()),
        "loss_reg": float(l_reg.detach().item()),
        "g_rec_tr_pd_train": float(g_rec_tr_pd.detach().item()),
        "alpha_z": float(q_info["alpha_z"].detach().item()),
        "alpha_u": float(q_info["alpha_u"].detach().item()),
        "gamma": float(q_info["gamma"].detach().item()),
        "delta": float(q_info["delta"].detach().item()),
        "beta_mean": float(dyn_info["beta_mean"].detach().item()),
        "s_f": float(dyn_info["s_f"].detach().item()),
        "b_cv": float(torch.std(dyn_info["b_scale"]).detach().item() / max(float(dyn_info["beta_mean"].detach().item()), 1e-12)),
    }
    return total, parts, m_t, q_t, r_full, {"q_info": q_info, "dyn_info": dyn_info}


def _init_c3_params(
    ctx: dict,
    q_mode: str,
    r_mode: str,
    dyn_mode: str,
    r_init_val: float = 1e-4,
    r_bounds: tuple[float, float] = (1e-5, 2.0),
    alpha_bounds: tuple[float, float] = (0.2, 5.0),
    delta_bounds: tuple[float, float] = (1e-6, 0.2),
    b_bounds: tuple[float, float] = (0.25, 2.5),
    s_f_min: float = 0.25,
    lr_q: float = 0.06,
    lr_r: float = 0.15,
    lr_dyn: float = 0.04,
) -> tuple[dict | None, torch.Tensor | None, dict | None, list[torch.Tensor], list[dict]]:
    params: list[torch.Tensor] = []
    param_groups: list[dict] = []

    raw_q = None
    if q_mode == "lowparam":
        raw_q = {
            "raw_az": torch.tensor(float(_inv_exp_sigmoid_np(1.0, alpha_bounds[0], alpha_bounds[1])), dtype=torch.float64, requires_grad=True),
            "raw_au": torch.tensor(float(_inv_exp_sigmoid_np(1.0, alpha_bounds[0], alpha_bounds[1])), dtype=torch.float64, requires_grad=True),
            "raw_gamma": torch.tensor(5.0, dtype=torch.float64, requires_grad=True),
            "raw_delta": torch.tensor(float(_inv_exp_sigmoid_np(1e-5, delta_bounds[0], delta_bounds[1])), dtype=torch.float64, requires_grad=True),
        }
        q_list = list(raw_q.values())
        params.extend(q_list)
        param_groups.append({"params": q_list, "lr": float(lr_q)})

    raw_r = None
    if r_mode == "iso":
        raw_r = torch.tensor(float(_inv_exp_sigmoid_np(r_init_val, r_bounds[0], r_bounds[1])), dtype=torch.float64, requires_grad=True)
        params.append(raw_r)
        param_groups.append({"params": [raw_r], "lr": float(lr_r)})

    raw_dyn = None
    s_f_max = float(ctx["s_f_max"])
    m_dim = int(ctx["m_dim"])
    if dyn_mode != "none":
        raw_dyn = {}
        dyn_list: list[torch.Tensor] = []
        if dyn_mode in ("scalar_b", "scalar_bf"):
            tb = torch.tensor(float(_inv_exp_sigmoid_np(1.0, b_bounds[0], b_bounds[1])), dtype=torch.float64, requires_grad=True)
            raw_dyn["raw_beta"] = tb
            dyn_list.append(tb)
        elif dyn_mode == "diag_b_scalar_f":
            tv = torch.tensor(_inv_exp_sigmoid_np(np.ones(m_dim), b_bounds[0], b_bounds[1]), dtype=torch.float64, requires_grad=True)
            raw_dyn["raw_b_vec"] = tv
            dyn_list.append(tv)
        if dyn_mode in ("scalar_f", "scalar_bf", "diag_b_scalar_f"):
            init_sf = min(1.0, s_f_max - 1e-4)
            ts = torch.tensor(float(_inv_sigmoid_linear_np(init_sf, s_f_min, s_f_max)), dtype=torch.float64, requires_grad=True)
            raw_dyn["raw_sf"] = ts
            dyn_list.append(ts)
        params.extend(dyn_list)
        param_groups.append({"params": dyn_list, "lr": float(lr_dyn)})

    return raw_q, raw_r, raw_dyn, params, param_groups


def fit_c3_arm_torch(
    m_base_np: np.ndarray,
    zc_pre_np: np.ndarray,
    gammas_mix_np: dict[int, np.ndarray],
    w_mom: dict[int, float],
    q_joint_np: np.ndarray,
    c_obs_np: np.ndarray,
    c_held_np: np.ndarray,
    q_mode: str,
    r_mode: str,
    dyn_mode: str,
    weights: dict[str, float],
    filter_engine: str = "exact_tvkf",
    r_init_val: float = 1e-4,
    r_bounds: tuple[float, float] = (1e-5, 2.0),
    r0: float = 1e-4,
    path_horizons: Sequence[int] = (1, 5, 10, 15),
    burnin_steps: int = 10,
    adam_steps: int = 40,
    lr_q: float = 0.06,
    lr_r: float = 0.15,
    lr_dyn: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Optimize (M', Q', R_eff) for low-param Stage-3C interface."""
    torch.set_num_threads(1)
    dim_z = int(zc_pre_np.shape[1])
    ctx = _build_loss_context(
        m_base_np, zc_pre_np, gammas_mix_np, w_mom, q_joint_np, c_obs_np, c_held_np,
        dim_z=dim_z, path_horizons=path_horizons, burnin_steps=burnin_steps
    )
    raw_q, raw_r, raw_dyn, params, param_groups = _init_c3_params(
        ctx, q_mode, r_mode, dyn_mode, r_init_val=r_init_val, r_bounds=r_bounds,
        lr_q=lr_q, lr_r=lr_r, lr_dyn=lr_dyn
    )

    optimizer = torch.optim.Adam(param_groups) if param_groups else None
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(adam_steps))) if optimizer else None

    best_obj = float("inf")
    best_parts: dict[str, float] = {}
    best_m = m_base_np.copy()
    best_q = 0.5 * (q_joint_np + q_joint_np.T)
    best_r = float(r0) * np.eye(dim_z, dtype=np.float64)
    nan_rollbacks = 0

    for step in range(int(adam_steps) + 1):
        if optimizer is not None and step > 0:
            optimizer.zero_grad()
        loss_t, parts, m_t, q_t, r_t, _ = _evaluate_c3_loss_torch(
            ctx, raw_q, raw_r, raw_dyn, q_mode, r_mode, dyn_mode, filter_engine, weights, r_bounds=r_bounds, r0=r0
        )
        val = parts["loss_total"]
        if not np.isfinite(val):
            nan_rollbacks += 1
            break
        if val < best_obj:
            best_obj = val
            best_parts = dict(parts)
            best_m = m_t.detach().cpu().numpy().copy()
            best_q = q_t.detach().cpu().numpy().copy()
            best_r = r_t.detach().cpu().numpy().copy()
        if optimizer is not None and step < int(adam_steps):
            loss_t.backward()
            has_bad = any(p.grad is not None and (not torch.all(torch.isfinite(p.grad)).item()) for p in params)
            if has_bad:
                nan_rollbacks += 1
                break
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

    best_q = 0.5 * (best_q + best_q.T)
    best_r = 0.5 * (best_r + best_r.T)
    r_diag = np.diag(best_r)
    q_eps_f = best_q[:dim_z, :dim_z]
    s_mat = best_q[:dim_z, dim_z:]
    q_xi_f = best_q[dim_z:, dim_z:]
    s_rel = float(
        np.linalg.norm(s_mat, ord="fro")
        / np.sqrt(max(float(np.linalg.norm(q_eps_f, ord="fro") * np.linalg.norm(q_xi_f, ord="fro")), 1e-12))
    )
    q_xi_tr_ratio = float(np.trace(q_xi_f) / (float(np.trace(q_joint_np[dim_z:, dim_z:])) + 1e-12))

    diag = {
        **best_parts,
        "nan_rollbacks": int(nan_rollbacks),
        "r_mean": float(np.mean(r_diag)),
        "s_rel_strength": s_rel,
        "q_xi_trace_ratio": q_xi_tr_ratio,
    }
    return best_m, best_q, best_r, diag


# ---------------------------------------------------------------------------
# 2. Step-0 Exact TVKF vs Approx Riccati Gradient Audit
# ---------------------------------------------------------------------------


def _cosine_and_rel(g_a: np.ndarray, g_b: np.ndarray) -> tuple[float, float]:
    na = float(np.linalg.norm(g_a))
    nb = float(np.linalg.norm(g_b))
    if na < 1e-18 and nb < 1e-18:
        return 1.0, 0.0
    if na < 1e-18 or nb < 1e-18:
        return 0.0, 1.0
    cos = float(np.dot(g_a, g_b) / (na * nb))
    rel = float(np.linalg.norm(g_a - g_b) / max(nb, 1e-12))
    return cos, rel


def audit_gradients_exact_vs_approx(
    records: dict,
    panel: dict,
    base_protocol: dict,
    audit_fish: Sequence[str] = ("fish1", "fish10", "fish20"),
    budget_s: int = 180,
    memory_dim: int = 16,
) -> dict:
    """Measure per-step wall time & autograd alignment of approx_riccati_{15,30} vs exact_tvkf on 3 fish."""
    torch.set_num_threads(1)
    clock, model = base_protocol["clock"], base_protocol["model"]
    anchors, held = zps.split_indices(panel, base_protocol)
    n_anc, n_held = len(anchors), len(held)
    n_tot = n_anc + n_held
    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    pop_ridge = float(model["pop_ridge"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    h_list = [int(v) for v in clock["horizons_s"]]
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    s1_cands = [v if isinstance(v, str) else float(v) for v in model["s1_cv"]["candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]
    oof_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    m_opt = model["moment_opt"]
    mom_lags = [int(k) for k in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))

    all_fish = list(base_protocol["fish"])
    views = {name: zps.standardize(records[name], name, scale_stop) for name in all_fish}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    c_obs_aug = np.zeros((n_anc, n_tot + memory_dim), dtype=float)
    c_obs_aug[:, :n_anc] = np.eye(n_anc)
    c_held_aug = np.zeros((n_held, n_tot + memory_dim), dtype=float)
    c_held_aug[:, n_anc:n_tot] = np.eye(n_held)
    weights = {"lam_g": 1.0, "lam_p": 1.0, "lam_a_est": 0.5, "lam_a_sync": 0.25, "lam_q_reg": 1e-3, "r_reg": 0.0, "lam_dyn": 1e-2, "lam_dyn_dir": 5e-2}

    per_fish_rows: list[dict] = []
    for name in audit_fish:
        donors = [d for d in all_fish if d != name]
        st_pre = full_states[name][:budget_s]
        zc_pre = st_pre - st_pre.mean(axis=0)
        donor_blks = [donor_centered[d] for d in donors]
        gamma_pop = zgcm.empirical_autocov(donor_blks, mom_lags)
        a_s0_pop = zsm.stabilize(zsm.fit_var1_col([donor_pairs[d] for d in donors], pop_ridge), cap)
        s_xx, s_yx, y_e = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
        a_s1_pop, _ = scam.fit_s1_with_diagnostics(
            s_xx, s_yx, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=int(model["s1_cv"]["maxiter_pop"]), cap=cap, y_energy=y_e
        )
        q_s1_pop = zsm.reg_cov(np.vstack([donor_pairs[d][1] - donor_pairs[d][0] @ a_s1_pop.T for d in donors]), q_shrink, q_ridge)
        res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
        pop_res = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)
        a_s1, _, _, oof_folds = c1m.build_strict_oof_s1_folds(
            st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap,
            int(model["s1_cv"]["n_folds"]), int(model["s1_cv"]["maxiter_adapt"]), q_shrink, q_ridge, obs_noise,
            oof_inner_folds=int(model["mem_cv"]["oof_s1_inner_folds"]), oof_s1_cands=oof_cands
        )
        _, _, _, m_base, q_ref, _ = c1m.select_c1_arm_oof_cv(
            "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, memory_dim, n_anc, h_list, mem_cands,
            mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res
        )
        gamma_loc = zgcm.empirical_autocov([zc_pre], mom_lags)
        gamma_mix = {k: 0.5 * gamma_loc[k] + 0.5 * gamma_pop[k] for k in mom_lags}
        q_c1, _ = c1m.solve_aug_lyapunov_q_gll(
            m_base, gamma_mix, w_mom, q_ref, dim_z=n_tot, mode="free_block", lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]), maxiter=200
        )
        q_c2, _ = c1m.solve_aug_lyapunov_q_gll(
            m_base, gamma_mix, w_mom, q_ref, dim_z=n_tot, mode="full_joint", lam=float(m_opt["q_reg_lambda"]), min_eig=float(m_opt["q_min_eig"]), maxiter=200, q_warm_start=q_c1
        )
        ctx = _build_loss_context(m_base, zc_pre, gamma_mix, w_mom, q_c2, c_obs_aug, c_held_aug, dim_z=n_tot)

        for pt_name, az_v, au_v, gam_v, d_v, r_v, beta_v, sf_v in (
            ("init_d0", 1.0, 1.0, 0.99, 1e-4, 1e-4, 1.0, 1.0),
            ("perturbed_d5", 1.15, 0.85, 0.70, 5e-3, 0.03, 1.25, 0.85),
        ):
            def _grad_for_engine(engine: str) -> tuple[dict[str, np.ndarray], float]:
                raw_q = {
                    "raw_az": torch.tensor(float(_inv_exp_sigmoid_np(az_v, 0.2, 5.0)), dtype=torch.float64, requires_grad=True),
                    "raw_au": torch.tensor(float(_inv_exp_sigmoid_np(au_v, 0.2, 5.0)), dtype=torch.float64, requires_grad=True),
                    "raw_gamma": torch.tensor(float(np.log(gam_v / (1.0 - gam_v))), dtype=torch.float64, requires_grad=True),
                    "raw_delta": torch.tensor(float(_inv_exp_sigmoid_np(d_v, 1e-6, 0.2)), dtype=torch.float64, requires_grad=True),
                }
                raw_r = torch.tensor(float(_inv_exp_sigmoid_np(r_v, 1e-5, 2.0)), dtype=torch.float64, requires_grad=True)
                sf_clamped = min(sf_v, ctx["s_f_max"] - 1e-4)
                raw_dyn = {
                    "raw_beta": torch.tensor(float(_inv_exp_sigmoid_np(beta_v, 0.25, 2.5)), dtype=torch.float64, requires_grad=True),
                    "raw_sf": torch.tensor(float(_inv_sigmoid_linear_np(sf_clamped, 0.25, ctx["s_f_max"])), dtype=torch.float64, requires_grad=True),
                }
                t0 = time.perf_counter()
                loss_t, _, _, _, _, _ = _evaluate_c3_loss_torch(
                    ctx, raw_q, raw_r, raw_dyn, "lowparam", "iso", "scalar_bf", engine, weights
                )
                loss_t.backward()
                ms = (time.perf_counter() - t0) * 1000.0
                grads = {
                    "q": np.array([raw_q[k].grad.item() for k in ("raw_az", "raw_au", "raw_gamma", "raw_delta")], dtype=float),
                    "r": np.array([raw_r.grad.item()], dtype=float),
                    "dyn": np.array([raw_dyn["raw_beta"].grad.item(), raw_dyn["raw_sf"].grad.item()], dtype=float),
                }
                grads["all"] = np.concatenate([grads["q"], grads["r"], grads["dyn"]])
                return grads, ms

            g_ex, ms_ex = _grad_for_engine("exact_tvkf")
            row = {"fish": name, "point": pt_name, "ms_exact_tvkf": float(ms_ex)}
            for approx_eng in ("approx_riccati_15", "approx_riccati_30"):
                g_ap, ms_ap = _grad_for_engine(approx_eng)
                row[f"ms_{approx_eng}"] = float(ms_ap)
                for grp in ("all", "q", "r", "dyn"):
                    cos, rel = _cosine_and_rel(g_ap[grp], g_ex[grp])
                    row[f"{approx_eng}_cos_{grp}"] = cos
                    row[f"{approx_eng}_rel_{grp}"] = rel
            per_fish_rows.append(row)

    summary = {
        "n_checks": len(per_fish_rows),
        "mean_ms_exact_tvkf": float(np.mean([r["ms_exact_tvkf"] for r in per_fish_rows])),
        "max_ms_exact_tvkf": float(np.max([r["ms_exact_tvkf"] for r in per_fish_rows])),
        "mean_ms_approx_riccati_15": float(np.mean([r["ms_approx_riccati_15"] for r in per_fish_rows])),
        "mean_ms_approx_riccati_30": float(np.mean([r["ms_approx_riccati_30"] for r in per_fish_rows])),
    }
    for eng in ("approx_riccati_15", "approx_riccati_30"):
        for grp in ("all", "q", "r", "dyn"):
            summary[f"{eng}_min_cos_{grp}"] = float(np.min([r[f"{eng}_cos_{grp}"] for r in per_fish_rows]))
            summary[f"{eng}_mean_cos_{grp}"] = float(np.mean([r[f"{eng}_cos_{grp}"] for r in per_fish_rows]))
            summary[f"{eng}_max_rel_{grp}"] = float(np.max([r[f"{eng}_rel_{grp}"] for r in per_fish_rows]))
    return {"summary": summary, "rows": per_fish_rows}


# ---------------------------------------------------------------------------
# 3. Exact C3 Evaluation (Decomposition, Dual Probe Cal, Closed-Loop Recovery)
# ---------------------------------------------------------------------------


def _kf_post_gap_and_tv_split(
    obs_anc_all: np.ndarray,
    st_held: np.ndarray,
    mu_h: np.ndarray,
    a_m: np.ndarray,
    q_filter: np.ndarray,
    c_obs: np.ndarray,
    c_held: np.ndarray,
    r_obs: np.ndarray,
    r_held: np.ndarray,
    spon_iv: tuple[int, int],
    gap_iv: tuple[int, int],
    eval_iv: tuple[int, int],
) -> dict[str, float]:
    """Compute exact J_est = J_cont + J_sync + J_cross, dual latent/obs probe calibration, and hom/inj recovery split."""
    n_steps = len(obs_anc_all)
    d = a_m.shape[0]
    n_anc = c_obs.shape[0]
    n_held = c_held.shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    ct, ch_t = c_obs.T, c_held.T

    p_inf = solve_discrete_lyapunov(a_m, 0.5 * (q_filter + q_filter.T))
    p_inf = 0.5 * (p_inf + p_inf.T)
    m = np.zeros(d, dtype=np.float64)
    p = p_inf.copy()

    m_cont = np.empty((n_steps, d), dtype=np.float64)
    k_cont = np.empty((n_steps, d, n_anc), dtype=np.float64)
    innov_cont = np.empty((n_steps, n_anc), dtype=np.float64)
    pvars_lat = []
    pmses = []

    p_pre_gap = p_inf.copy()
    m_pre_gap = np.zeros(d, dtype=np.float64)

    for t in range(n_steps):
        if t > 0:
            m = a_m @ m
            p = 0.5 * ((a_m @ p @ a_m.T + q_filter) + (a_m @ p @ a_m.T + q_filter).T)
        cp = c_obs @ p
        s = 0.5 * ((cp @ ct + r_obs) + (cp @ ct + r_obs).T)
        k = np.linalg.solve(s, cp).T
        innov = obs_anc_all[t] - c_obs @ m
        m = m + k @ innov
        ikc = eye_d - k @ c_obs
        p = ikc @ p @ ikc.T + k @ r_obs @ k.T
        p = 0.5 * (p + p.T)
        m_cont[t] = m
        k_cont[t] = k
        innov_cont[t] = innov
        if t == gap_iv[0] - 1:
            m_pre_gap = m.copy()
            p_pre_gap = p.copy()
        if spon_iv[0] <= t < spon_iv[1]:
            pvars_lat.append(float(np.trace(c_held @ p @ ch_t) / float(n_held)))
            pmses.append(float(np.mean(np.square((mu_h + c_held @ m) - st_held[t]))))

    # Propagate gap filter over [gap_iv[0], eval_iv[1]) tracking gains
    m_g = m_pre_gap.copy()
    p_g = p_pre_gap.copy()
    gap_len = gap_iv[1] - gap_iv[0]
    ev_len = eval_iv[1] - eval_iv[0]
    m_gap_ev = np.empty((ev_len, d), dtype=np.float64)
    d_hom_ev = np.empty((ev_len, d), dtype=np.float64)
    d_inj_ev = np.empty((ev_len, d), dtype=np.float64)

    for t in range(gap_iv[0], gap_iv[1]):
        m_g = a_m @ m_g
        p_g = 0.5 * ((a_m @ p_g @ a_m.T + q_filter) + (a_m @ p_g @ a_m.T + q_filter).T)

    # Initial state difference at t = gap_iv[1] - 1 (end of blackout before first recovery obs)
    dm_hom = m_g - m_cont[gap_iv[1] - 1]
    dm_inj = np.zeros(d, dtype=np.float64)

    for idx, t in enumerate(range(eval_iv[0], eval_iv[1])):
        m_g = a_m @ m_g
        p_g = 0.5 * ((a_m @ p_g @ a_m.T + q_filter) + (a_m @ p_g @ a_m.T + q_filter).T)
        cp = c_obs @ p_g
        s = 0.5 * ((cp @ ct + r_obs) + (cp @ ct + r_obs).T)
        k_g = np.linalg.solve(s, cp).T
        m_g = m_g + k_g @ (obs_anc_all[t] - c_obs @ m_g)
        ikc = eye_d - k_g @ c_obs
        p_g = ikc @ p_g @ ikc.T + k_g @ r_obs @ k_g.T
        p_g = 0.5 * (p_g + p_g.T)
        m_gap_ev[idx] = m_g

        phi_t = ikc @ a_m
        dm_hom = phi_t @ dm_hom
        dm_inj = phi_t @ dm_inj + (k_g - k_cont[t]) @ innov_cont[t]
        d_hom_ev[idx] = dm_hom
        d_inj_ev[idx] = dm_inj

    # Exact post-gap error identity: e^g = e^c - delta => J_est^g = J_est^c + J_sync + J_cross
    true_ev = st_held[eval_iv[0] : eval_iv[1]]
    cont_pred = mu_h[None, :] + m_cont[eval_iv[0] : eval_iv[1]] @ ch_t
    gap_pred = mu_h[None, :] + m_gap_ev @ ch_t
    e_c = true_ev - cont_pred
    e_g = true_ev - gap_pred
    delta = gap_pred - cont_pred

    j_est_cont_sum = float(np.sum(np.mean(np.square(e_c), axis=1)))
    j_est_gap_sum = float(np.sum(np.mean(np.square(e_g), axis=1)))
    j_sync_sum = float(np.sum(np.mean(np.square(delta), axis=1)))
    j_cross_sum = float(-2.0 * np.sum(np.mean(e_c * delta, axis=1)))
    decomp_err = abs(j_est_gap_sum - (j_est_cont_sum + j_sync_sum + j_cross_sum))
    if decomp_err > 1e-10:
        raise ValueError(f"Post-gap decomposition mismatch: {decomp_err}")

    delta_hom = d_hom_ev @ ch_t
    delta_inj = d_inj_ev @ ch_t
    tv_split_err = float(np.max(np.abs(delta - (delta_hom + delta_inj))))
    if tv_split_err > 1e-9:
        raise ValueError(f"TV hom+inj split mismatch: {tv_split_err}")
    j_hom = float(np.sum(np.mean(np.square(delta_hom), axis=1)))
    j_inj = float(np.sum(np.mean(np.square(delta_inj), axis=1)))

    m_pvar_lat = float(np.mean(pvars_lat))
    r_held_mean = float(np.trace(r_held) / float(n_held))
    m_pvar_obs = m_pvar_lat + r_held_mean
    m_pmse = float(np.mean(pmses))

    # Closed-loop recovery Gramian at steady state (t = spon_iv[1] - 1)
    k_ss = k_cont[spon_iv[1] - 1]
    p_plus_ss = p_g  # Note: use steady state from cont loop; compute directly on last step!
    # Recompute exact p_plus_ss from last cont step (or run quick step from steady state)
    p_ss = p_inf.copy()
    for t in range(spon_iv[1]):
        if t > 0:
            p_ss = 0.5 * ((a_m @ p_ss @ a_m.T + q_filter) + (a_m @ p_ss @ a_m.T + q_filter).T)
        cp = c_obs @ p_ss
        s = 0.5 * ((cp @ ct + r_obs) + (cp @ ct + r_obs).T)
        k_s = np.linalg.solve(s, cp).T
        ikc = eye_d - k_s @ c_obs
        p_ss = ikc @ p_ss @ ikc.T + k_s @ r_obs @ k_s.T
        p_ss = 0.5 * (p_ss + p_ss.T)
    gram_cl = closed_loop_recovery_gramian_np(a_m, k_s, c_obs, c_held, p_inf, p_ss, gap_len=gap_len, rec_horizon=ev_len)

    return {
        "gap30_j_est_gap_sum": j_est_gap_sum,
        "gap30_j_est_cont_sum": j_est_cont_sum,
        "gap30_j_cross_sum": j_cross_sum,
        "gap30_j_sync_check": j_sync_sum,
        "gap30_decomp_err": float(decomp_err),
        "gap30_j_sync_hom": j_hom,
        "gap30_j_sync_inj": j_inj,
        "gap30_gain_inj_ratio": float(j_inj / max(j_hom + j_inj, 1e-12)),
        "gap30_tv_split_max_err": tv_split_err,
        "probe_mse_over_post_var_latent": float(m_pmse / max(m_pvar_lat, 1e-12)),
        "probe_mse_over_post_var_obs": float(m_pmse / max(m_pvar_obs, 1e-12)),
        "phi_ss_rho": gram_cl["phi_ss_rho"],
        "phi_ss_max_probe_sv": gram_cl["phi_ss_max_probe_sv"],
        "g_rec_tr_pd": gram_cl["g_rec_tr_pd"],
    }


def _evaluate_c3_arm(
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
    """Evaluate C2 baseline metrics + exact J_est/J_sync/J_cross, dual probe cal, and closed-loop Gramian."""
    base_m = c2m._evaluate_c2_arm(
        st, mu_h, real_spon_held, p_real_held, a_m, q_filter, q_pred, q_gen,
        c_obs, c_held, r_obs, r_held, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
        h_list, ph, stride, acf_max_lag, prob_normals, z0_std_gen, eps_q_gen, eps_r_gen, gamma_mix_mom,
        task_horizons=task_horizons, dim_z=dim_z,
    )
    extra = _kf_post_gap_and_tv_split(
        obs_anc_all, st[:, c_obs.shape[0] :], mu_h, a_m, q_filter, c_obs, c_held, r_obs, r_held,
        spon_iv, gap_iv, eval_iv,
    )
    return {**base_m, **extra}


# ---------------------------------------------------------------------------
# 4. Strict Rejection-Gated Inner CV with Explicit no-update Fallback
# ---------------------------------------------------------------------------


def _score_inner_val_c3(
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
    """Extend C2 inner val scorer with heldout validation-window lag-0/1 covariance error & post-gap MSE."""
    sc = c2m.score_inner_val_window(
        st_slice, tr_end, va_end, mu_tr, a_m, q_m, r_obs, r_held, c_obs, c_held,
        gammas_tr_mix, w_mom, eval_horizons
    )
    # Extract exact post-gap MSE and j_sync separately on the inner gap window
    n_anc = r_obs.shape[0]
    n_held = r_held.shape[0]
    dim_z = n_anc + n_held
    obs_anc = st_slice[:, :n_anc] - mu_tr[:n_anc]
    st_held_true = st_slice[:, n_anc:]
    mu_h = mu_tr[n_anc:]
    m_cont, p_cont = zsm.kalman_filter(obs_anc, a_m, q_m, c_obs, r_obs, blackout_mask=None)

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
        val_est_gap = float(np.mean(np.square(pred_g - st_held_true[ge:ev_end])))
        val_j_sync = float(np.mean(np.square(pred_g - pred_c)))
    else:
        val_est_gap = float(np.mean(np.square((mu_h + m_cont[tr_end:va_end] @ c_held.T) - st_held_true[tr_end:va_end])))
        val_j_sync = 0.0

    # Validation-window lag-0/1 empirical covariance error (avoiding train-window-only echo)
    zc_va = st_slice[tr_end:va_end] - mu_tr
    gam_va = zgcm.empirical_autocov([zc_va], (0, 1))
    p_inf = solve_discrete_lyapunov(a_m, 0.5 * (q_m + q_m.T))
    p_inf = 0.5 * (p_inf + p_inf.T)
    r_full = np.diag(np.concatenate([np.diag(r_obs), np.diag(r_held)]))
    e0 = np.sum(np.square((p_inf[:dim_z, :dim_z] + r_full) - gam_va[0]))
    e1 = np.sum(np.square((a_m @ p_inf)[:dim_z, :dim_z] - gam_va[1]))
    denom = float(np.sum(np.square(gam_va[0])) + np.sum(np.square(gam_va[1])) + 1e-12)
    val_cov01_err = float((e0 + e1) / denom)

    return {
        "val_pred_rmse": sc["val_pred_rmse"],
        "val_prob_nll": sc["val_prob_nll"],
        "val_est_gap": val_est_gap,
        "val_j_sync": val_j_sync,
        "val_gen_mom_tr": sc["val_gen_mom"],
        "val_cov01_err": val_cov01_err,
    }


def _check_rejection_gate(cand_mean: dict[str, float], base_mean: dict[str, float], max_sv_ok: bool, rho_ok: bool, gate_cfg: dict) -> tuple[bool, dict[str, bool]]:
    """Verify strict 5-condition rejection gate against no-update base."""
    c_pred = cand_mean["val_pred_rmse"] <= float(gate_cfg["pred_rmse_ratio_cap"]) * base_mean["val_pred_rmse"]
    c_prob = cand_mean["val_prob_nll"] <= base_mean["val_prob_nll"] + float(gate_cfg["prob_nll_tol"])
    c_est = cand_mean["val_est_gap"] <= float(gate_cfg["est_gap_ratio_cap"]) * base_mean["val_est_gap"]
    mom_cap = max(
        float(gate_cfg["gen_mom_tr_ratio_cap"]) * base_mean["val_gen_mom_tr"],
        base_mean["val_gen_mom_tr"] + float(gate_cfg["gen_mom_tr_abs_tol"]),
    )
    c_mom = cand_mean["val_gen_mom_tr"] <= mom_cap
    c_cov01 = cand_mean["val_cov01_err"] <= float(gate_cfg["val_cov01_ratio_cap"]) * base_mean["val_cov01_err"]

    nll_gain = (base_mean["val_prob_nll"] - cand_mean["val_prob_nll"]) >= float(gate_cfg["min_nll_gain"])
    sync_rel = (base_mean["val_j_sync"] - cand_mean["val_j_sync"]) / max(base_mean["val_j_sync"], 1e-6)
    sync_gain = (sync_rel >= float(gate_cfg["min_sync_rel_gain"])) and (cand_mean["val_prob_nll"] <= base_mean["val_prob_nll"])
    c_net = bool(nll_gain or sync_gain)
    c_stab = bool(max_sv_ok and rho_ok)

    flags = {
        "pred_ok": bool(c_pred),
        "prob_ok": bool(c_prob),
        "est_gap_ok": bool(c_est),
        "gen_mom_tr_ok": bool(c_mom),
        "val_cov01_ok": bool(c_cov01),
        "net_gain_ok": bool(c_net),
        "stability_ok": bool(c_stab),
    }
    return all(flags.values()), flags


def select_c3_arm_gated_cv(
    arm_name: str,
    st_pre: np.ndarray,
    zc_pre: np.ndarray,
    m_base: np.ndarray,
    q_c2_full: np.ndarray,
    gammas_full_mix: dict[int, np.ndarray],
    w_mom: dict[int, float],
    inner_folds: list[dict],
    c_obs_aug: np.ndarray,
    c_held_aug: np.ndarray,
    eval_horizons: Sequence[int],
    protocol: dict,
    r_init_folds: Sequence[float] | None = None,
    r_init_full: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """Select config on inner folds with explicit no-update candidate and hard rejection fallback."""
    model = protocol["model"]
    s3 = model["stage3c_opt"]
    gate_cfg = s3["rejection_gate"]
    n_anc = c_obs_aug.shape[0]
    n_held = c_held_aug.shape[0]
    dim_z = n_anc + n_held
    r0 = float(model["obs_noise_d57"])
    r0_obs = r0 * np.eye(n_anc, dtype=float)
    r0_held = r0 * np.eye(n_held, dtype=float)
    r_bounds = (float(s3["r_bounds"][0]), float(s3["r_bounds"][1]))
    cap = float(model["spectral_radius_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])

    # Compute exact C3 base scores on inner folds once
    base_scores = [
        _score_inner_val_c3(
            st_pre[: f["va_end"]], f["tr_end"], f["va_end"], f["mu_tr"],
            f["m_f"], f["q_c2_f"], r0_obs, r0_held, c_obs_aug, c_held_aug, f["gammas_tr_mix"], w_mom, eval_horizons
        )
        for f in inner_folds
    ]
    base_mean = {k: float(np.mean([s[k] for s in base_scores])) for k in base_scores[0]}

    # Arm -> (q_mode, r_mode, dyn_mode, candidate_list)
    if arm_name == "D1":
        q_mode, r_mode, dyn_mode = "fixed", "iso", "none"
        cands = [
            {"lam_g": 1.0, "lam_p": 1.0, "lam_a_est": 0.5, "lam_a_sync": 0.0, "r_reg": float(rg), "lam_q_reg": 0.0, "lam_dyn": 0.0, "lam_dyn_dir": 0.0}
            for rg in s3["d1_r_reg_grid"]
        ]
    else:
        mode_map = {
            "D2": ("lowparam", "iso", "none"),
            "D3": ("lowparam", "iso", "scalar_b"),
            "D4": ("lowparam", "iso", "scalar_f"),
            "D5": ("lowparam", "iso", "scalar_bf"),
            "D6": ("lowparam", "iso", "diag_b_scalar_f"),
        }
        q_mode, r_mode, dyn_mode = mode_map[arm_name]
        cands = [
            {
                "lam_g": 1.0,
                "lam_p": float(g["lam_p"]),
                "lam_a_est": float(g["lam_a_est"]),
                "lam_a_sync": float(g["lam_a_sync"]),
                "r_reg": float(s3["default_r_reg"]),
                "lam_q_reg": float(s3["lam_q_reg"]),
                "lam_dyn": float(s3["lam_dyn"]),
                "lam_dyn_dir": float(s3["lam_dyn_dir"]),
            }
            for g in s3["pareto_weight_grid"]
        ]

    filter_engine = str(s3["filter_engine"])
    adam_cv = int(s3["adam_steps_cv"])
    adam_fin = int(s3["adam_steps_final"])
    lr_q = float(s3["lr_q"])
    lr_r = float(s3["lr_r"])
    lr_dyn = float(s3["lr_dyn"])
    burnin = int(s3["burnin_steps"])

    feas_cands: list[dict] = []
    all_records: list[dict] = []
    fold_r_by_cand: list[list[float]] = []
    for idx_c, cfg in enumerate(cands):
        fold_sc = []
        cand_r_f: list[float] = []
        fold_sv_ok = True
        fold_rho_ok = True
        for f_i, f in enumerate(inner_folds):
            r_in_f = float(r_init_folds[f_i]) if r_init_folds is not None else r0
            mf, qf, rf, opt_f = fit_c3_arm_torch(
                f["m_f"], f["zc_tr"], f["gammas_tr_mix"], w_mom, f["q_c2_f"],
                c_obs_aug, c_held_aug, q_mode, r_mode, dyn_mode, cfg, filter_engine=filter_engine,
                r_init_val=r_in_f, r_bounds=r_bounds, r0=r0, path_horizons=eval_horizons,
                burnin_steps=burnin, adam_steps=adam_cv, lr_q=lr_q, lr_r=lr_r, lr_dyn=lr_dyn,
            )
            cand_r_f.append(float(opt_f["r_mean"]))
            fold_rho_ok &= zsm.spectral_radius(mf) <= cap + 1e-9
            fold_sv_ok &= c1m.max_transient_sv(mf, horizon=30) <= sv_cap + 1e-6
            sc = _score_inner_val_c3(
                st_pre[: f["va_end"]], f["tr_end"], f["va_end"], f["mu_tr"],
                mf, qf, rf[:n_anc, :n_anc], rf[n_anc:, n_anc:], c_obs_aug, c_held_aug,
                f["gammas_tr_mix"], w_mom, eval_horizons
            )
            fold_sc.append(sc)
        fold_r_by_cand.append(cand_r_f)
        cand_mean = {k: float(np.mean([s[k] for s in fold_sc])) for k in fold_sc[0]}
        passed, flags = _check_rejection_gate(cand_mean, base_mean, fold_sv_ok, fold_rho_ok, gate_cfg)
        score_obj = cand_mean["val_prob_nll"] + 0.25 * cand_mean["val_est_gap"] + 0.15 * cand_mean["val_j_sync"]
        rec = {
            "idx": idx_c,
            "cfg": cfg,
            "mean_scores": cand_mean,
            "gate_passed": bool(passed),
            "gate_flags": flags,
            "selection_obj": float(score_obj),
        }
        all_records.append(rec)
        if passed:
            feas_cands.append(rec)

    if feas_cands:
        chosen = min(feas_cands, key=lambda r: r["selection_obj"])
        win_cfg = chosen["cfg"]
        r_in_full = float(r_init_full) if r_init_full is not None else r0
        m_fin, q_fin, r_fin, opt_diag = fit_c3_arm_torch(
            m_base, zc_pre, gammas_full_mix, w_mom, q_c2_full,
            c_obs_aug, c_held_aug, q_mode, r_mode, dyn_mode, win_cfg, filter_engine=filter_engine,
            r_init_val=r_in_full, r_bounds=r_bounds, r0=r0, path_horizons=eval_horizons,
            burnin_steps=burnin, adam_steps=adam_fin, lr_q=lr_q, lr_r=lr_r, lr_dyn=lr_dyn,
        )
        # Hard safety check on final refit
        if zsm.spectral_radius(m_fin) > cap + 1e-9 or c1m.max_transient_sv(m_fin, horizon=30) > sv_cap + 1e-6:
            accepted = False
        else:
            accepted = True
    else:
        accepted = False

    if not accepted:
        m_fin = m_base.copy()
        q_fin = 0.5 * (q_c2_full + q_c2_full.T)
        r_fin = float(r0) * np.eye(dim_z, dtype=float)
        q_eps_f = q_fin[:dim_z, :dim_z]
        s_mat = q_fin[:dim_z, dim_z:]
        q_xi_f = q_fin[dim_z:, dim_z:]
        s_rel = float(
            np.linalg.norm(s_mat, ord="fro")
            / np.sqrt(max(float(np.linalg.norm(q_eps_f, ord="fro") * np.linalg.norm(q_xi_f, ord="fro")), 1e-12))
        )
        opt_diag = {
            "loss_total": 0.0, "loss_moment": 0.0, "loss_path": 0.0, "loss_est": 0.0, "loss_sync": 0.0,
            "loss_reg": 0.0, "nan_rollbacks": 0,
            "alpha_z": 1.0, "alpha_u": 1.0, "gamma": 1.0, "delta": 0.0,
            "r_mean": float(r0), "beta_mean": 1.0, "s_f": 1.0, "b_cv": 0.0,
            "s_rel_strength": s_rel, "q_xi_trace_ratio": 1.0,
        }
        chosen_cfg = {"action": "no_update"}
        fold_r_wins = [float(r0)] * len(inner_folds)
    else:
        chosen_cfg = chosen["cfg"]
        fold_r_wins = list(fold_r_by_cand[chosen["idx"]])

    cv_diag = {
        "accepted": bool(accepted),
        "fallback_to_base": bool(not accepted),
        "n_feasible_cands": int(len(feas_cands)),
        "base_mean": base_mean,
        "selected_cfg": chosen_cfg,
        "fold_r_wins": fold_r_wins,
        "cand_records": all_records,
    }
    return m_fin, q_fin, r_fin, opt_diag, cv_diag


# ---------------------------------------------------------------------------
# 5. Full 22-Fish Stage-3C Runner & Verdict
# ---------------------------------------------------------------------------


def _pair_contrast_c3(rows: dict, slice_key: str, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["slices"][slice_key]["arms"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["slices"][slice_key]["arms"][ref][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = (
        lower_better
        and ("joint_nll" not in key)
        and ("delta_gap" not in key)
        and ("cov90" not in key)
        and ("cross" not in key)
        and np.all(vals_r > 1e-12)
    )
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


def _eval_c3_verdict(summary_primary: dict, accept_rates: dict[str, dict]) -> dict:
    ref = summary_primary["REF"]
    d0 = summary_primary["D0"]

    def _close_pct(cand: dict, key: str) -> float:
        denom = float(d0[key]["mean"]) - float(ref[key]["mean"])
        return 100.0 * (float(d0[key]["mean"]) - float(cand[key]["mean"])) / denom if abs(denom) > 1e-12 else 0.0

    per_arm = {}
    for arm in ("D1", "D2", "D3", "D4", "D5", "D6"):
        a = summary_primary[arm]
        per_arm[arm] = {
            "accepted_count": int(accept_rates[arm]["accepted_count"]),
            "accepted_rate": float(accept_rates[arm]["accepted_rate"]),
            "spon_nll_closure_vs_d0_pct": float(_close_pct(a, "spon_joint_nll")),
            "gap30_j_sync_closure_vs_d0_pct": float(_close_pct(a, "gap30_j_sync")),
            "gap30_j_est_gap_closure_vs_d0_pct": float(_close_pct(a, "gap30_j_est_gap_sum")),
            "mean_nis_closure_vs_d0_pct": float(_close_pct(a, "mean_nis")),
            "psd_vs_d0_pct": float(100.0 * (float(a["log_psd_rmse"]["mean"]) - float(d0["log_psd_rmse"]["mean"])) / float(d0["log_psd_rmse"]["mean"])),
            "acf_vs_d0_pct": float(100.0 * (float(a["acf_rmse"]["mean"]) - float(d0["acf_rmse"]["mean"])) / float(d0["acf_rmse"]["mean"])),
        }
    return {"per_arm_primary": per_arm}


def run_analysis(records: dict, panel: dict, protocol: dict, admission: dict | None = None, max_fish: int | None = None) -> dict:
    clock, model = protocol["clock"], protocol["model"]
    slices_cfg = protocol["slices"]
    slice_order = [k for k in ("primary_b180_m16", "sensitivity_b120_m16") if k in slices_cfg]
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
    s1_cands = [v if isinstance(v, str) else float(v) for v in s1_cv["candidates"]]
    s1_horizons = [int(v) for v in s1_cv["train_horizons_s"]]
    maxiter_pop = int(s1_cv["maxiter_pop"])
    maxiter_adapt = int(s1_cv["maxiter_adapt"])

    mem_cv = model["mem_cv"]
    mem_cands = [v if isinstance(v, str) else float(v) for v in mem_cv["candidates"]]
    oof_inner_folds = int(mem_cv["oof_s1_inner_folds"])
    oof_s1_cands = [v if isinstance(v, str) else float(v) for v in mem_cv["oof_s1_candidates"]]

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
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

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
        for skey in slice_order:
            sl = slices_cfg[skey]
            b = int(sl["budget_s"])
            m_dim = int(sl["memory_dim"])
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
            ref_m = _evaluate_c3_arm(
                st, mu_h, real_spon_held, p_real_held, a_s1, q_s1_mix, q_s1_mix, q_g4_mix,
                c_obs_57, c_held_57, r_obs_0, r_held_0, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_57, eq_57, er_19, gamma_mix_mom,
                task_horizons=task_h, dim_z=n_tot
            )
            ref_m.update(
                {
                    "data_loss_opt": d_g4["data_loss_opt"], "r_mean": obs_noise,
                    "alpha_z": 1.0, "alpha_u": 1.0, "gamma": 1.0, "delta": 0.0,
                    "beta_mean": 1.0, "s_f": 1.0, "b_cv": 0.0, "s_rel_strength": 0.0, "q_xi_trace_ratio": 0.0,
                    "nan_rollbacks": 0.0, "accepted": 1.0, "fallback_to_base": 0.0,
                }
            )

            c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
            c_obs_aug[:, :n_anc] = np.eye(n_anc)
            c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
            c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

            rng_u = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 60 + m_dim])
            z0_aug = np.hstack([z0_57, rng_u.standard_normal((n_roll, m_dim))])
            eq_aug = np.concatenate([eq_57, rng_u.standard_normal((n_roll, len_g, m_dim))], axis=-1)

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
            d0_m = _evaluate_c3_arm(
                st, mu_h, real_spon_held, p_real_held, a_c2, q_c2_opt, q_c2_opt, q_c2_opt,
                c_obs_aug, c_held_aug, r_obs_0, r_held_0, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_aug, eq_aug, er_19, gamma_mix_mom,
                task_horizons=task_h, dim_z=n_tot
            )
            d0_m.update(
                {
                    "data_loss_opt": d_c2["data_loss_opt"], "r_mean": obs_noise,
                    "alpha_z": 1.0, "alpha_u": 1.0, "gamma": 1.0, "delta": 0.0,
                    "beta_mean": 1.0, "s_f": 1.0, "b_cv": 0.0,
                    "s_rel_strength": d_c2["s_rel_strength"], "q_xi_trace_ratio": d_c2["q_xi_trace_ratio"],
                    "nan_rollbacks": 0.0, "accepted": 1.0, "fallback_to_base": 0.0,
                }
            )

            inner_folds = c2m.build_stage3_inner_folds(
                st_pre, a_s1_pop, q_s1_pop, donor_blks, res_donors, pop_res_stats,
                gamma_pop_mom, mom_lags, w_mom, m_dim, n_anc, h_list, protocol,
            )

            arms_out: dict[str, dict] = {"REF": ref_m, "D0": d0_m}
            cv_diags: dict[str, dict] = {}
            d1_r_folds: list[float] | None = None
            d1_r_full: float | None = None
            for arm in ("D1", "D2", "D3", "D4", "D5", "D6"):
                r_in_f = d1_r_folds if arm != "D1" else None
                r_in_full = d1_r_full if arm != "D1" else None
                m_c3, q_c3, r_c3, opt_d, cv_d = select_c3_arm_gated_cv(
                    arm, st_pre, zc_pre, a_c2, q_c2_opt, gamma_mix_mom, w_mom, inner_folds,
                    c_obs_aug, c_held_aug, h_list, protocol,
                    r_init_folds=r_in_f, r_init_full=r_in_full,
                )
                fold_r_w = cv_d.pop("fold_r_wins")
                if arm == "D1":
                    d1_r_folds = fold_r_w
                    d1_r_full = float(np.mean(np.diag(r_c3)))
                r_obs_c3, r_held_c3 = r_c3[:n_anc, :n_anc], r_c3[n_anc:, n_anc:]
                ev_m = _evaluate_c3_arm(
                    st, mu_h, real_spon_held, p_real_held, m_c3, q_c3, q_c3, q_c3,
                    c_obs_aug, c_held_aug, r_obs_c3, r_held_c3, obs_anc_all, spon_iv, tran_iv, gap_iv, eval_iv,
                    h_list, ph, stride, int(gen_cfg["acf_max_lag"]), prob_normals, z0_aug, eq_aug, er_19, gamma_mix_mom,
                    task_horizons=task_h, dim_z=n_tot
                )
                ev_m.update(
                    {
                        "data_loss_opt": opt_d["loss_moment"],
                        "loss_total_opt": opt_d["loss_total"],
                        "loss_path_opt": opt_d["loss_path"],
                        "loss_est_opt": opt_d["loss_est"],
                        "loss_sync_opt": opt_d["loss_sync"],
                        "r_mean": opt_d["r_mean"],
                        "alpha_z": opt_d["alpha_z"],
                        "alpha_u": opt_d["alpha_u"],
                        "gamma": opt_d["gamma"],
                        "delta": opt_d["delta"],
                        "beta_mean": opt_d["beta_mean"],
                        "s_f": opt_d["s_f"],
                        "b_cv": opt_d["b_cv"],
                        "s_rel_strength": opt_d["s_rel_strength"],
                        "q_xi_trace_ratio": opt_d["q_xi_trace_ratio"],
                        "nan_rollbacks": float(opt_d["nan_rollbacks"]),
                        "accepted": 1.0 if cv_d["accepted"] else 0.0,
                        "fallback_to_base": 1.0 if cv_d["fallback_to_base"] else 0.0,
                    }
                )
                arms_out[arm] = ev_m
                cv_diags[arm] = cv_d
                all_rho_ok &= ev_m["rho_m"] <= cap + 1e-9
                all_sv_ok &= ev_m["max_sv_h30"] <= sv_cap + 1e-6

            rows[name]["slices"][skey] = {"arms": arms_out, "cv_diags": cv_diags}
        print(f"[Z-Pool-Gen3-C3] fish {f_idx + 1}/{len(fish)} ({name}) done in {time.time() - t_fish:.1f}s", flush=True)

    summary_slices: dict[str, dict[str, dict]] = {}
    accept_summary: dict[str, dict] = {}
    arm_names = list(protocol["arms"])
    for skey in slice_order:
        summary_slices[skey] = {}
        accept_summary[skey] = {}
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
        for arm in ("D1", "D2", "D3", "D4", "D5", "D6"):
            acc_n = sum(1 for f in fish if rows[f]["slices"][skey]["cv_diags"][arm]["accepted"])
            fb_n = sum(1 for f in fish if rows[f]["slices"][skey]["cv_diags"][arm]["fallback_to_base"])
            accept_summary[skey][arm] = {
                "accepted_count": int(acc_n),
                "fallback_count": int(fb_n),
                "accepted_rate": float(acc_n / float(len(fish))),
                "fallback_rate": float(fb_n / float(len(fish))),
            }

    contrasts: dict[str, dict] = {}
    metrics_cmp = (
        "spon_mean_rmse", "tran_mean_rmse", "spon_joint_nll", "tran_joint_nll",
        "log_psd_rmse", "acf_rmse", "spatial_cov_rmse",
        "online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_est_gap_sum", "gap30_j_sync",
        "gap30_j_cross_sum", "gap30_j_sync_hom", "gap30_j_sync_inj",
        "mean_nis", "probe_mse_over_post_var_latent", "probe_mse_over_post_var_obs",
        "phi_ss_rho", "g_rec_tr_pd", "task_risk_probe_h1", "task_risk_probe_h15",
    )
    for skey in slice_order:
        pairs = []
        for arm in ("D1", "D2", "D3", "D4", "D5", "D6"):
            pairs.extend([(arm, "D0"), (arm, "REF")])
        pairs.extend([("D2", "D1"), ("D3", "D2"), ("D4", "D2"), ("D5", "D2"), ("D5", "D3"), ("D5", "D4"), ("D6", "D5")])
        for cand, ref in pairs:
            for mk in metrics_cmp:
                contrasts[f"{skey}::{cand}_vs_{ref}@{mk}"] = _pair_contrast_c3(rows, skey, cand, ref, mk, lower_better=True)

    verdict = _eval_c3_verdict(summary_slices["primary_b180_m16"], accept_summary["primary_b180_m16"]) if "primary_b180_m16" in summary_slices else {}
    return {
        "fold_admission": {
            "scored_fish": len(fish),
            "complete": len(rows) == len(protocol["fish"]),
            "all_spectral_radii_bounded": all_rho_ok,
            "all_transient_bounded": all_sv_ok,
        },
        "admission": admission or {},
        "summary_slices": summary_slices,
        "accept_summary": accept_summary,
        "verdict": verdict,
        "contrasts": contrasts,
        "rows": rows,
    }


def synthetic_validation() -> dict:
    """Verify Smith Lyapunov, low-param Q SPD, stability caps, error decomposition identity, Gramian, and no-update gate."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261234)
    d_z, m_d = 6, 3
    tot = d_z + m_d
    a = zsm.stabilize(0.22 * rng.normal(size=(d_z, d_z)), cap=0.80)
    b = 0.2 * rng.normal(size=(d_z, m_d))
    f = zsm.stabilize(0.28 * rng.normal(size=(m_d, m_d)), cap=0.75)
    m_np = np.zeros((tot, tot))
    m_np[:d_z, :d_z], m_np[:d_z, d_z:], m_np[d_z:, d_z:] = a, b, f

    qf = 0.25 * rng.normal(size=(tot, tot))
    q_np = 0.5 * (qf @ qf.T) + 0.02 * np.eye(tot)
    p_torch = solve_discrete_lyapunov_torch(torch.tensor(m_np, dtype=torch.float64), torch.tensor(q_np, dtype=torch.float64), n_doubling=14).numpy()
    p_scipy = solve_discrete_lyapunov(m_np, q_np)
    lyap_diff = float(np.max(np.abs(p_torch - 0.5 * (p_scipy + p_scipy.T))))

    c_obs = np.eye(4, tot)
    c_held = np.zeros((2, tot))
    c_held[:, 4:6] = np.eye(2)
    r_obs = 0.05 * np.eye(4)
    _, _, k_g, p_pl = c2m._steady_state_kf_torch(
        torch.tensor(m_np, dtype=torch.float64), torch.tensor(q_np, dtype=torch.float64),
        torch.tensor(c_obs, dtype=torch.float64), torch.tensor(r_obs, dtype=torch.float64),
        torch.tensor(p_torch, dtype=torch.float64), n_riccati=25
    )
    gram = closed_loop_recovery_gramian_np(m_np, k_g.detach().numpy(), c_obs, c_held, p_torch, p_pl.detach().numpy(), gap_len=15, rec_horizon=15)
    d0 = rng.normal(size=(tot,))
    rhs = sum(float(np.sum(np.square(c_held @ (np.linalg.matrix_power(gram["phi"], h) @ d0)))) for h in range(15))
    lhs = float(d0 @ gram["g_rec"] @ d0)
    return {"lyap_diff": lyap_diff, "gram_identity_diff": abs(lhs - rhs)}

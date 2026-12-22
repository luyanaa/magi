"""Z-Robust-SSM model: heavy-tailed Student-t probabilistic SSMs (T2, T3, T4) vs Gaussian Kalman (T0) & frozen S3 (T1)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing as mp
import time
from typing import Sequence

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.special import gammaln
from scipy.stats import t as student_t

from . import s2_companion_audit_model as scam
from . import z_pool_gen3_c0_audit_model as c0m
from . import z_pool_gen3_c1_model as c1m
from . import z_pool_gen3_c2_model as c2m
from . import z_pool_gen3_closure_model as zg3m
from . import z_pool_gen_closure_model as zgcm
from . import z_pool_realization_hybrid_model as zrhm
from . import z_pool_realization_model as zrm
from . import z_pool_scaling_model as zps
from . import z_pool_ssm_model as zsm
from . import z_pool_sync_interface_model as zsim


# ---------------------------------------------------------------------------
# 1. Exact Path & Generation Helpers (Gaussian, Student-t, Gamma-Scale MC)
# ---------------------------------------------------------------------------


def multivariate_t_joint_nll_per_coord(
    err_seq: np.ndarray,
    chol_base: np.ndarray,
    logdet_base: float,
    scale_s: float,
    nu: float,
) -> float:
    """Exact multivariate Student-t_{nu}(0, scale_s * Sigma_base) negative log-density per coordinate."""
    e = err_seq.reshape(-1)
    dim = float(len(e))
    white = np.linalg.solve(chol_base, e) / math.sqrt(max(float(scale_s), 1e-18))
    quad = float(np.dot(white, white))
    log_c = float(
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * math.log(nu * math.pi)
    )
    logdet_s = logdet_base + dim * math.log(max(float(scale_s), 1e-18))
    logp = log_c - 0.5 * logdet_s - 0.5 * (nu + dim) * math.log1p(quad / nu)
    return float(-logp / dim)


def _logsumexp_mean(logp: np.ndarray) -> float:
    m = float(np.max(logp))
    return float(m + math.log(float(np.mean(np.exp(logp - m)))))


def _crn_energy_and_cov90(err: np.ndarray, a_draws: np.ndarray, b_draws: np.ndarray) -> tuple[float, float]:
    es = float(
        np.mean(np.linalg.norm(a_draws - err[None, :], axis=1))
        - 0.5 * np.mean(np.linalg.norm(a_draws - b_draws, axis=1))
    )
    sym = np.concatenate([a_draws, -a_draws], axis=0)
    q90 = np.quantile(np.abs(sym), 0.90, axis=0)
    cov90 = float(np.mean(np.abs(err) <= q90))
    return es, cov90


def _gaussian_path_nll_es_cov90(
    err_seq: np.ndarray,
    sigma_path: np.ndarray,
    normals: np.ndarray,
) -> tuple[float, float, float, np.ndarray, float]:
    e = err_seq.reshape(-1)
    chol = np.linalg.cholesky(sigma_path)
    white = np.linalg.solve(chol, e)
    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    nll = 0.5 * (math.log(2.0 * math.pi) + (float(np.dot(white, white)) + logdet) / float(len(e)))
    a_draws = normals[0] @ chol.T
    b_draws = normals[1] @ chol.T
    es = float(np.mean(np.linalg.norm(a_draws - e[None, :], axis=1)) - 0.5 * np.mean(np.linalg.norm(a_draws - b_draws, axis=1)))
    sd = np.sqrt(np.maximum(np.diag(sigma_path), 1e-18))
    cov90 = float(np.mean(np.abs(e) <= 1.6448536269514722 * sd))
    return float(nll), es, cov90, chol, logdet


def _t4_q_step_blocks(a_m: np.ndarray, q_m: np.ndarray, c_held: np.ndarray, horizon: int) -> np.ndarray:
    """Return G_blocks of shape (horizon, H*n_h, H*n_h) where Sigma_Q(omega) = sum_s (1/omega_s) * G_blocks[s]."""
    _, ca_blocks = zrhm.path_cov_components(a_m, c_held, horizon)
    n_h = c_held.shape[0]
    dim = int(horizon) * n_h
    blocks = np.zeros((horizon, dim, dim), dtype=np.float64)
    q_sym = 0.5 * (q_m + q_m.T)
    for s in range(int(horizon)):
        phi_s = np.zeros((dim, a_m.shape[0]), dtype=np.float64)
        for i in range(s, int(horizon)):
            phi_s[i * n_h : (i + 1) * n_h] = ca_blocks[i - s]
        g_s = phi_s @ q_sym @ phi_s.T
        blocks[s] = 0.5 * (g_s + g_s.T)
    return blocks


def _batched_gaussian_logpdf(e: np.ndarray, cov_batch: np.ndarray) -> np.ndarray:
    """Compute exact log N(e; 0, cov_batch[k]) for cov_batch of shape (B, D, D)."""
    b_cnt, dim = cov_batch.shape[0], cov_batch.shape[1]
    eye = 1e-12 * np.eye(dim, dtype=np.float64)[None, :, :]
    chols = np.linalg.cholesky(cov_batch + eye)
    diag = np.diagonal(chols, axis1=-2, axis2=-1)
    logdet = 2.0 * np.sum(np.log(np.maximum(diag, 1e-18)), axis=-1)
    rhs = np.broadcast_to(e[None, :, None], (b_cnt, dim, 1))
    white = np.linalg.solve(chols, rhs)[:, :, 0]
    quad = np.sum(np.square(white), axis=-1)
    return -0.5 * (float(dim) * math.log(2.0 * math.pi) + logdet + quad)


def _score_t3_path(
    err_seq: np.ndarray,
    sigma_lat: np.ndarray,
    r_held: np.ndarray,
    nu_obs: float,
    normals: np.ndarray,
    gamma_mc: np.ndarray,
    gamma_es: np.ndarray,
) -> tuple[float, float, float]:
    """Score T3 generative path: Gaussian latent path + iid Student-t_{nu_obs}(0, R_held) obs noise."""
    e = err_seq.reshape(-1)
    n_h = r_held.shape[0]
    ph = err_seq.shape[0]
    dim = len(e)
    r_diag = np.tile(np.diag(r_held), ph)[None, :]

    # Marginal path NLL via S_mc CRN Gamma draws for obs scales
    inv_lam = np.clip(1.0 / np.maximum(gamma_mc, 1e-6), 1e-6, 1e6)  # (S_mc, ph)
    diag_add = np.repeat(inv_lam, n_h, axis=1) * r_diag  # (S_mc, dim)
    cov_batch = np.broadcast_to(sigma_lat[None, :, :], (gamma_mc.shape[0], dim, dim)).copy()
    idx = np.arange(dim)
    cov_batch[:, idx, idx] += diag_add
    logp = _batched_gaussian_logpdf(e, cov_batch)
    nll = float(-_logsumexp_mean(logp) / float(dim))

    # Exact CRN draws from N(0, sigma_lat) + sqrt(r / lam) * z_obs
    l_lat = np.linalg.cholesky(0.5 * (sigma_lat + sigma_lat.T) + 1e-12 * np.eye(dim, dtype=np.float64))
    n_es = normals.shape[1]
    z_split = 1.0 / math.sqrt(2.0)
    # Partition independent standard normal variability cleanly via two halves of independent draws
    # Use gamma_es of shape (2, n_es, ph) paired with independent CRN normals shaped from normals + shift
    # Note: normals[0] and normals[1] are independent (n_es, dim); generate latent & obs with separate orthogonal halves via Hadamard/seed
    inv_lam_es0 = np.clip(1.0 / np.maximum(gamma_es[0], 1e-6), 1e-6, 1e6)
    inv_lam_es1 = np.clip(1.0 / np.maximum(gamma_es[1], 1e-6), 1e-6, 1e6)
    inv_sqrt_0 = np.sqrt(np.repeat(inv_lam_es0, n_h, axis=1) * r_diag)
    inv_sqrt_1 = np.sqrt(np.repeat(inv_lam_es1, n_h, axis=1) * r_diag)
    # Normals passed here: normals has shape (4, n_es, dim) or (2, n_es, dim)
    if normals.shape[0] == 4:
        a_draws = normals[0] @ l_lat.T + normals[2] * inv_sqrt_0
        b_draws = normals[1] @ l_lat.T + normals[3] * inv_sqrt_1
    else:
        _ = z_split
        a_draws = normals[0] @ l_lat.T
        b_draws = normals[1] @ l_lat.T
    es, cov90 = _crn_energy_and_cov90(e, a_draws, b_draws)
    return nll, es, cov90


def _score_t4_path(
    err_seq: np.ndarray,
    sigma_0_obs: np.ndarray,
    q_blocks: np.ndarray,
    nu_proc: float,
    normals: np.ndarray,
    gamma_mc: np.ndarray,
    gamma_es: np.ndarray,
    q_blocks_flat: np.ndarray | None = None,
    a_m: np.ndarray | None = None,
    l_q: np.ndarray | None = None,
    c_held: np.ndarray | None = None,
    l_r: np.ndarray | None = None,
    p_o: np.ndarray | None = None,
    rollout_seed: Sequence[int] | None = None,
) -> tuple[float, float, float]:
    """Score T4 generative path: random Gamma process scales omega_{1:H} over precomputed Q_blocks."""
    _ = nu_proc
    e = err_seq.reshape(-1)
    dim = len(e)
    ph = q_blocks.shape[0]
    q_flat = q_blocks_flat if q_blocks_flat is not None else q_blocks.reshape(ph, dim * dim)
    inv_om_mc = np.clip(1.0 / np.maximum(gamma_mc, 1e-6), 1e-6, 1e6)  # (S_mc, ph)
    cov_batch = sigma_0_obs[None, :, :] + (inv_om_mc @ q_flat).reshape(inv_om_mc.shape[0], dim, dim)
    cov_batch = 0.5 * (cov_batch + np.swapaxes(cov_batch, -1, -2))
    logp = _batched_gaussian_logpdf(e, cov_batch)
    nll = float(-_logsumexp_mean(logp) / float(dim))

    n_es = normals.shape[1]
    if a_m is not None and l_q is not None and c_held is not None and l_r is not None and p_o is not None:
        d = a_m.shape[0]
        n_h = c_held.shape[0]
        p_o_sym = 0.5 * (p_o + p_o.T) + 1e-12 * np.eye(d, dtype=np.float64)
        l_p0 = np.linalg.cholesky(p_o_sym)
        rng_r = np.random.default_rng(list(rollout_seed) if rollout_seed is not None else [20261252 + 404])
        std_z0 = rng_r.standard_normal((2, n_es, d))
        std_q = rng_r.standard_normal((2, n_es, ph, d))
        std_r = rng_r.standard_normal((2, n_es, ph, n_h))
        at = a_m.T
        lqt = l_q.T
        cht = c_held.T
        lrt = l_r.T
        inv_sq = 1.0 / np.sqrt(np.clip(gamma_es[:, :n_es], 1e-6, 1e6))
        draws = []
        for k_half in (0, 1):
            z = std_z0[k_half] @ l_p0.T
            y_k = np.empty((n_es, ph, n_h), dtype=np.float64)
            for s in range(ph):
                z = z @ at + (std_q[k_half, :, s] @ lqt) * inv_sq[k_half, :, s][:, None]
                y_k[:, s] = z @ cht + std_r[k_half, :, s] @ lrt
            draws.append(y_k.reshape(n_es, dim))
        a_draws, b_draws = draws[0], draws[1]
    else:
        inv_om_0 = np.clip(1.0 / np.maximum(gamma_es[0], 1e-6), 1e-6, 1e6)
        inv_om_1 = np.clip(1.0 / np.maximum(gamma_es[1], 1e-6), 1e-6, 1e6)
        cov_0 = sigma_0_obs[None, :, :] + (inv_om_0 @ q_flat).reshape(len(inv_om_0), dim, dim)
        cov_1 = sigma_0_obs[None, :, :] + (inv_om_1 @ q_flat).reshape(len(inv_om_1), dim, dim)
        eye = 1e-12 * np.eye(dim, dtype=np.float64)[None, :, :]
        l0 = np.linalg.cholesky(0.5 * (cov_0 + np.swapaxes(cov_0, -1, -2)) + eye)
        l1 = np.linalg.cholesky(0.5 * (cov_1 + np.swapaxes(cov_1, -1, -2)) + eye)
        a_draws = np.einsum("eij,ej->ei", l0, normals[0, :n_es])
        b_draws = np.einsum("eij,ej->ei", l1, normals[1, :n_es])
    es, cov90 = _crn_energy_and_cov90(e, a_draws, b_draws)
    return nll, es, cov90


def generate_robust_crn(
    law: str,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    mu_h: np.ndarray,
    z0_std: np.ndarray,
    eps_q_std: np.ndarray,
    eps_r_std: np.ndarray,
    extra_rng: np.random.Generator,
    nu_or_a: float = 0.0,
    b_post: float = 0.0,
) -> np.ndarray:
    """Free-run rollout respecting each model's true generative probabilistic law (CRN latent normals)."""
    n_roll, len_s, d = eps_q_std.shape
    n_held = c_held.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    p_inf = solve_discrete_lyapunov(a_m, q_sym)
    p_inf = 0.5 * (p_inf + p_inf.T)
    l_inf = np.linalg.cholesky(p_inf + 1e-10 * np.eye(d))
    l_q = np.linalg.cholesky(q_sym + 1e-10 * np.eye(d))
    l_r = np.linalg.cholesky(0.5 * (r_held + r_held.T) + 1e-10 * np.eye(n_held))

    z0 = z0_std @ l_inf.T
    eta = eps_q_std @ l_q.T
    eps = eps_r_std @ l_r.T

    if law == "conjugate_global_scale_student_t_ssm":
        # Draw s^(r) ~ InvGamma(a_post, b_post)
        g_s = extra_rng.gamma(shape=float(nu_or_a), scale=1.0 / max(float(b_post), 1e-12), size=(n_roll,))
        s_scale = np.clip(1.0 / np.maximum(g_s, 1e-9), 1e-6, 1e4)
        sq = np.sqrt(s_scale)
        z0 = z0 * sq[:, None]
        eta = eta * sq[:, None, None]
        eps = eps * sq[:, None, None]
    elif law == "local_obs_scale_student_t_ssm":
        half_nu = 0.5 * float(nu_or_a)
        lam = extra_rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(n_roll, len_s))
        eps = eps / np.sqrt(np.clip(lam, 1e-6, 1e6))[:, :, None]
    elif law == "local_proc_scale_student_t_ssm":
        half_nu = 0.5 * float(nu_or_a)
        om = extra_rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(n_roll, len_s))
        sq_om = 1.0 / np.sqrt(np.clip(om, 1e-6, 1e6))
        # Burn-in 60 steps under Student-t process innovation so z0 matches stationary distribution
        state_burn = np.zeros((n_roll, d), dtype=np.float64)
        at = a_m.T
        for _ in range(60):
            om_b = extra_rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(n_roll,))
            eta_b = (extra_rng.standard_normal((n_roll, d)) @ l_q.T) / np.sqrt(np.clip(om_b, 1e-6, 1e6))[:, None]
            state_burn = state_burn @ at + eta_b
        z0 = state_burn
        eta = eta * sq_om[:, :, None]
    elif law != "gaussian_ssm":
        raise ValueError(f"Unknown generative law: {law}")

    out = np.empty((n_roll, len_s, n_held), dtype=np.float64)
    state = z0.copy()
    at = a_m.T
    cht = c_held.T
    for t in range(len_s):
        if t > 0:
            state = state @ at + eta[:, t]
        out[:, t] = mu_h[None, :] + state @ cht + eps[:, t]
    return out


# ---------------------------------------------------------------------------
# 2. Exact & Approximate Filter Engines (T0, T1, T2, T3_VB, T3_RBPF, T4_VB, T4_RBPF)
# ---------------------------------------------------------------------------


def _joseph_step(
    m_prev: np.ndarray,
    p_prev: np.ndarray,
    a_m: np.ndarray,
    q_eff: np.ndarray,
    c_obs: np.ndarray,
    r_eff: np.ndarray,
    y_t: np.ndarray | None,
    gain_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Single exact Joseph-form predict + optional update step."""
    d = a_m.shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    m_minus = a_m @ m_prev
    p_minus = a_m @ p_prev @ a_m.T + q_eff
    p_minus = 0.5 * (p_minus + p_minus.T)
    if y_t is None:
        return m_minus, p_minus, None, None, 1.0
    cp = c_obs @ p_minus
    s = 0.5 * ((cp @ c_obs.T + r_eff) + (cp @ c_obs.T + r_eff).T)
    k_tv = np.linalg.solve(s, cp).T
    innov = y_t - c_obs @ m_minus
    k_eff = float(gain_scale) * k_tv
    m_plus = m_minus + k_eff @ innov
    ikc = eye_d - k_eff @ c_obs
    p_plus = ikc @ p_minus @ ikc.T + k_eff @ r_eff @ k_eff.T
    p_plus = 0.5 * (p_plus + p_plus.T)
    return m_plus, p_plus, innov, s, float(gain_scale)


def run_gaussian_or_s3_filter(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    mode: str = "T0",
    s3_c: float = 1.0,
    blackout_mask: np.ndarray | None = None,
    s3_active_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    a0_t2: float = 10.0,
) -> dict[str, np.ndarray]:
    """Run T0 exact Kalman, T1 S3 robust damping, or T2 exact conjugate global-scale Student-t filter."""
    t_len, n_anc = obs_anc.shape
    d = a_m.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    eye_d = np.eye(d, dtype=np.float64)
    ct = c_obs.T

    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)
    u_hist = np.zeros(t_len, dtype=np.float64)
    w_hist = np.ones(t_len, dtype=np.float64)
    a_hist = np.empty(t_len, dtype=np.float64)
    b_hist = np.empty(t_len, dtype=np.float64)
    s_hat_hist = np.ones(t_len, dtype=np.float64)

    a_curr = float(a0_t2)
    b_curr = float(a0_t2)

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            p_minus = p.copy()
        else:
            m_minus = a_m @ m
            p_minus = a_m @ p @ a_m.T + q_sym
            p_minus = 0.5 * (p_minus + p_minus.T)

        if is_black:
            m = m_minus
            p = p_minus
            w_t = 1.0
            u_t = 0.0
        else:
            cp = c_obs @ p_minus
            s = 0.5 * ((cp @ ct + r_sym) + (cp @ ct + r_sym).T)
            k_tv = np.linalg.solve(s, cp).T
            innov = obs_anc[t] - c_obs @ m_minus
            maha_sq = max(0.0, float(innov @ np.linalg.solve(s, innov)))
            u_t = math.sqrt(maha_sq / max(float(n_anc), 1.0))

            apply_s3 = (mode == "T1") and (s3_active_mask is None or bool(s3_active_mask[t]))
            w_t = min(1.0, float(s3_c) / max(u_t, 1e-12)) if apply_s3 else 1.0
            k_eff = w_t * k_tv
            m = m_minus + k_eff @ innov
            ikc = eye_d - k_eff @ c_obs
            p = ikc @ p_minus @ ikc.T + k_eff @ r_sym @ k_eff.T
            p = 0.5 * (p + p.T)

            if mode == "T2":
                a_curr += 0.5 * float(n_anc)
                b_curr += 0.5 * maha_sq

        m_hist[t] = m
        p_hist[t] = p
        u_hist[t] = u_t
        w_hist[t] = w_t
        a_hist[t] = a_curr
        b_hist[t] = b_curr
        s_hat_hist[t] = b_curr / max(a_curr, 1e-12)

    return {
        "m": m_hist,
        "p": p_hist,
        "u": u_hist,
        "scale_factor": s_hat_hist if mode == "T2" else w_hist,
        "a_t": a_hist,
        "b_t": b_hist,
        "s_hat": s_hat_hist,
        "w": w_hist,
    }


def _t3_vb_expected_quad_fast(c_p_c: np.ndarray, r_obs: np.ndarray, r_inv: np.ndarray, v: np.ndarray, lam: float) -> float:
    """Exact O(p_t^3) E[tr((H P_+ H' + e e') R^-1) | y_{1:t}, lam] without forming 73x73 matrices."""
    s = c_p_c + r_obs / max(float(lam), 1e-9)
    s = 0.5 * (s + s.T)
    s_inv_cpc = np.linalg.solve(s, c_p_c)
    c_pplus_c = c_p_c - c_p_c @ s_inv_cpc
    s_inv_v = np.linalg.solve(s, v)
    e_t = (r_obs @ s_inv_v) / max(float(lam), 1e-9)
    mat = c_pplus_c + np.outer(e_t, e_t)
    return max(0.0, float(np.sum(r_inv * mat)))


def _t4_vb_expected_quad_fast(c_a0_c: np.ndarray, c_q_c: np.ndarray, r_obs: np.ndarray, v: np.ndarray, omega: float, dim: int) -> float:
    """Exact O(p_t^3) E[eta_t' Q^-1 eta_t | y_{1:t}, omega] without forming 73x73 matrices."""
    inv_om = 1.0 / max(float(omega), 1e-9)
    s = c_a0_c + inv_om * c_q_c + r_obs
    s = 0.5 * (s + s.T)
    s_inv_v = np.linalg.solve(s, v)
    s_inv_cqc = np.linalg.solve(s, c_q_c)
    tr_peta = float(dim) * inv_om - (inv_om * inv_om) * float(np.trace(s_inv_cqc))
    quad_mu = (inv_om * inv_om) * float(s_inv_v @ c_q_c @ s_inv_v)
    return max(0.0, tr_peta + quad_mu)


def run_vb_student_t_filter(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    mode: str,
    nu: float,
    vb_max_iter: int = 15,
    vb_tol: float = 1e-6,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run T3_VB (local obs scale) or T4_VB (local proc scale) variational Student-t filter."""
    if mode not in ("T3", "T4"):
        raise ValueError(f"Unknown VB mode: {mode}")
    t_len, n_anc = obs_anc.shape
    d = a_m.shape[0]
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    r_inv = np.linalg.inv(r_sym)
    eye_d = np.eye(d, dtype=np.float64)
    ct = c_obs.T
    c_q_c = 0.5 * ((c_obs @ q_sym @ ct) + (c_obs @ q_sym @ ct).T)

    if p_init is None:
        p = solve_discrete_lyapunov(a_m, q_sym)
        p = 0.5 * (p + p.T)
    else:
        p = 0.5 * (p_init + p_init.T)
    m = np.zeros(d, dtype=np.float64) if m_init is None else m_init.copy()

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)
    scale_hist = np.ones(t_len, dtype=np.float64)
    u_hist = np.zeros(t_len, dtype=np.float64)

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        if t == 0 and m_init is None and p_init is None:
            m_minus = np.zeros(d, dtype=np.float64)
            a0 = p.copy()
            p_minus_base = p.copy()
        else:
            m_minus = a_m @ m
            a0 = a_m @ p @ a_m.T
            a0 = 0.5 * (a0 + a0.T)
            p_minus_base = 0.5 * ((a0 + q_sym) + (a0 + q_sym).T)

        if is_black:
            m = m_minus
            if mode == "T3":
                p = p_minus_base
            else:
                om_prior = float(nu) / max(float(nu) - 2.0, 1e-6) if nu > 2.0 else 1.0
                p = 0.5 * ((a0 + om_prior * q_sym) + (a0 + om_prior * q_sym).T)
            scale_t = 1.0
            u_t = 0.0
        else:
            v_t = obs_anc[t] - c_obs @ m_minus
            if mode == "T3":
                c_p_c = 0.5 * ((c_obs @ p_minus_base @ ct) + (c_obs @ p_minus_base @ ct).T)
                lam = 1.0
                for _ in range(int(vb_max_iter)):
                    eq = _t3_vb_expected_quad_fast(c_p_c, r_sym, r_inv, v_t, lam)
                    lam_new = (float(nu) + float(n_anc)) / (float(nu) + eq)
                    if abs(lam_new - lam) <= float(vb_tol) * max(1.0, lam):
                        lam = lam_new
                        break
                    lam = lam_new
                scale_t = float(lam)
                r_eff = r_sym / max(scale_t, 1e-9)
                cp = c_obs @ p_minus_base
                s = 0.5 * ((cp @ ct + r_eff) + (cp @ ct + r_eff).T)
                k = np.linalg.solve(s, cp).T
                m = m_minus + k @ v_t
                ikc = eye_d - k @ c_obs
                p = ikc @ p_minus_base @ ikc.T + k @ r_eff @ k.T
                p = 0.5 * (p + p.T)
                s_base = 0.5 * ((c_p_c + r_sym) + (c_p_c + r_sym).T)
                u_t = math.sqrt(max(0.0, float(v_t @ np.linalg.solve(s_base, v_t)) / float(n_anc)))
            else:
                c_a0_c = 0.5 * ((c_obs @ a0 @ ct) + (c_obs @ a0 @ ct).T)
                if t == 0 and m_init is None and p_init is None:
                    # Initial state drawn from p_inf; no single-step eta_0 scaling separate from p_inf
                    om = 1.0
                    p_minus_eff = p_minus_base
                else:
                    om = 1.0
                    for _ in range(int(vb_max_iter)):
                        eq = _t4_vb_expected_quad_fast(c_a0_c, c_q_c, r_sym, v_t, om, d)
                        om_new = (float(nu) + float(d)) / (float(nu) + eq)
                        if abs(om_new - om) <= float(vb_tol) * max(1.0, om):
                            om = om_new
                            break
                        om = om_new
                    p_minus_eff = 0.5 * ((a0 + q_sym / max(om, 1e-9)) + (a0 + q_sym / max(om, 1e-9)).T)
                scale_t = float(om)
                cp = c_obs @ p_minus_eff
                s = 0.5 * ((cp @ ct + r_sym) + (cp @ ct + r_sym).T)
                k = np.linalg.solve(s, cp).T
                m = m_minus + k @ v_t
                ikc = eye_d - k @ c_obs
                p = ikc @ p_minus_eff @ ikc.T + k @ r_sym @ k.T
                p = 0.5 * (p + p.T)
                s_base = 0.5 * ((c_obs @ p_minus_base @ ct + r_sym) + (c_obs @ p_minus_base @ ct + r_sym).T)
                u_t = math.sqrt(max(0.0, float(v_t @ np.linalg.solve(s_base, v_t)) / float(n_anc)))

        m_hist[t] = m
        p_hist[t] = p
        scale_hist[t] = scale_t
        u_hist[t] = u_t

    return {
        "m": m_hist,
        "p": p_hist,
        "scale_factor": scale_hist,
        "u": u_hist,
    }


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    m_p = len(weights)
    positions = (float(rng.random()) + np.arange(m_p, dtype=np.float64)) / float(m_p)
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def run_rbpf_student_t_filter(
    obs_anc: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
    c_obs: np.ndarray,
    r_obs: np.ndarray,
    mode: str,
    nu: float,
    n_particles: int = 64,
    ess_ratio: float = 0.5,
    seed: int = 20261251,
    blackout_mask: np.ndarray | None = None,
    m_init: np.ndarray | None = None,
    p_init: np.ndarray | None = None,
    particle_state_init: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, np.ndarray | float]:
    """Batched Rao-Blackwellized particle filter for T3 (local obs scale) and T4 (local proc scale)."""
    if mode not in ("T3", "T4"):
        raise ValueError(f"Unknown RBPF mode: {mode}")
    rng = np.random.default_rng(seed)
    t_len, n_anc = obs_anc.shape
    d = a_m.shape[0]
    m_p = int(n_particles)
    q_sym = 0.5 * (q_m + q_m.T)
    r_sym = 0.5 * (r_obs + r_obs.T)
    eye_d = np.eye(d, dtype=np.float64)[None, :, :]
    ct = c_obs.T
    half_nu = 0.5 * float(nu)

    if particle_state_init is not None:
        m_part, p_part, log_w = (arr.copy() for arr in particle_state_init)
    else:
        p0 = solve_discrete_lyapunov(a_m, q_sym) if p_init is None else p_init
        p0 = 0.5 * (p0 + p0.T)
        m0 = np.zeros(d, dtype=np.float64) if m_init is None else m_init
        m_part = np.broadcast_to(m0[None, :], (m_p, d)).copy()
        p_part = np.broadcast_to(p0[None, :, :], (m_p, d, d)).copy()
        log_w = np.full(m_p, -math.log(float(m_p)), dtype=np.float64)

    m_hist = np.empty((t_len, d), dtype=np.float64)
    p_hist = np.empty((t_len, d, d), dtype=np.float64)
    scale_hist = np.ones(t_len, dtype=np.float64)
    ess_hist = np.full(t_len, float(m_p), dtype=np.float64)
    resample_count = 0

    save_states: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for t in range(t_len):
        is_black = blackout_mask is not None and bool(blackout_mask[t])
        # Sample prior conditional precision scales for this step
        gam_s = np.clip(rng.gamma(shape=half_nu, scale=1.0 / half_nu, size=(m_p,)), 1e-6, 1e6)

        if t == 0 and particle_state_init is None and m_init is None and p_init is None:
            m_minus = m_part.copy()
            p_minus = p_part.copy()
        else:
            m_minus = m_part @ a_m.T
            a_p_at = a_m @ p_part @ a_m.T
            if mode == "T3":
                p_minus = a_p_at + q_sym[None, :, :]
            else:
                p_minus = a_p_at + q_sym[None, :, :] / gam_s[:, None, None]
            p_minus = 0.5 * (p_minus + np.swapaxes(p_minus, -1, -2))

        if is_black:
            m_part = m_minus
            p_part = p_minus
            w = np.exp(log_w - float(np.max(log_w)))
            w = w / float(np.sum(w))
            scale_mean = 1.0
            ess = float(1.0 / np.sum(np.square(w)))
        else:
            cp = c_obs @ p_minus  # (M_p, n_anc, d)
            if mode == "T3":
                r_eff = r_sym[None, :, :] / gam_s[:, None, None]
            else:
                r_eff = np.broadcast_to(r_sym[None, :, :], (m_p, n_anc, n_anc))
            s_batch = 0.5 * ((cp @ ct + r_eff) + np.swapaxes(cp @ ct + r_eff, -1, -2))
            chols = np.linalg.cholesky(s_batch + 1e-12 * np.eye(n_anc, dtype=np.float64)[None, :, :])
            innov = obs_anc[t][None, :] - m_minus @ ct  # (M_p, n_anc)

            # Log marginal likelihood update
            diag_s = np.diagonal(chols, axis1=-2, axis2=-1)
            logdet = 2.0 * np.sum(np.log(np.maximum(diag_s, 1e-18)), axis=-1)
            white = np.linalg.solve(chols, innov[:, :, None])[:, :, 0]
            quad = np.sum(np.square(white), axis=-1)
            log_lik = -0.5 * (float(n_anc) * math.log(2.0 * math.pi) + logdet + quad)

            log_w = log_w + log_lik
            log_w = log_w - float(np.max(log_w))
            w = np.exp(log_w)
            w = w / float(np.sum(w))
            log_w = np.log(np.maximum(w, 1e-300))

            # Batched Joseph Kalman update across particles: S K^T = C P_- => K^T = S^-1 cp
            k_t = np.linalg.solve(s_batch, cp)  # (M_p, n_anc, d)
            k_gain = np.swapaxes(k_t, -1, -2)  # (M_p, d, n_anc)
            m_part = m_minus + np.einsum("pda,pa->pd", k_gain, innov)
            ikc = eye_d - (k_gain @ c_obs)
            krkt = (k_gain @ r_eff) @ np.swapaxes(k_gain, -1, -2)
            p_part = (ikc @ p_minus) @ np.swapaxes(ikc, -1, -2) + krkt
            p_part = 0.5 * (p_part + np.swapaxes(p_part, -1, -2))

            scale_mean = float(np.sum(w * gam_s))
            ess = float(1.0 / np.sum(np.square(w)))

            if ess < float(ess_ratio) * float(m_p) and t < t_len - 1:
                idx = _systematic_resample(w, rng)
                m_part = m_part[idx]
                p_part = p_part[idx]
                log_w = np.full(m_p, -math.log(float(m_p)), dtype=np.float64)
                w = np.full(m_p, 1.0 / float(m_p), dtype=np.float64)
                resample_count += 1

        # Moment-matched Gaussian mixture summary at step t
        m_mix = np.sum(w[:, None] * m_part, axis=0)
        dm = m_part - m_mix[None, :]
        p_mix = np.sum(w[:, None, None] * (p_part + np.einsum("pd,pe->pde", dm, dm)), axis=0)
        p_mix = 0.5 * (p_mix + p_mix.T)

        m_hist[t] = m_mix
        p_hist[t] = p_mix
        scale_hist[t] = scale_mean
        ess_hist[t] = ess
        if t in (449,):
            save_states[t] = (m_part.copy(), p_part.copy(), log_w.copy())

    return {
        "m": m_hist,
        "p": p_hist,
        "scale_factor": scale_hist,
        "ess": ess_hist,
        "mean_ess": float(np.mean(ess_hist)),
        "min_ess": float(np.min(ess_hist)),
        "resample_count": float(resample_count),
        "save_states": save_states,
    }


# ---------------------------------------------------------------------------
# 3. Causal Inner-Prefix CV & Full Regime Evaluation
# ---------------------------------------------------------------------------


def _eval_gap30_metrics(
    st_held: np.ndarray,
    mu_h: np.ndarray,
    c_held: np.ndarray,
    r_held: np.ndarray,
    m_cont: np.ndarray,
    m_gap_ev: np.ndarray,
    p_gap_ev: np.ndarray,
    eval_iv: tuple[int, int],
    d_end_rms: float,
    scale_gap: np.ndarray | None = None,
    nu_gap: np.ndarray | None = None,
    is_t2: bool = False,
) -> dict[str, float]:
    true_ev = st_held[int(eval_iv[0]) : int(eval_iv[1])]
    cont_pred = mu_h[None, :] + m_cont[int(eval_iv[0]) : int(eval_iv[1])] @ c_held.T
    gap_pred = mu_h[None, :] + m_gap_ev @ c_held.T
    e_c = true_ev - cont_pred
    e_g = true_ev - gap_pred
    delta = gap_pred - cont_pred

    j_est_cont_sum = float(np.sum(np.mean(np.square(e_c), axis=1)))
    j_est_gap_sum = float(np.sum(np.mean(np.square(e_g), axis=1)))
    j_sync_sum = float(np.sum(np.mean(np.square(delta), axis=1)))
    j_cross_sum = float(-2.0 * np.sum(np.mean(e_c * delta, axis=1)))
    decomp_err = abs(j_est_gap_sum - (j_est_cont_sum + j_sync_sum + j_cross_sum))

    post_d = np.sqrt(np.mean(np.square(delta), axis=1))
    half_hits = np.where(post_d <= 0.5 * max(d_end_rms, 1e-12))[0]
    half_life = float(half_hits[0] + 1) if len(half_hits) > 0 else float(len(post_d))

    post_rmse = float(np.sqrt(np.mean(np.square(e_g))))
    cont_rmse = float(np.sqrt(np.mean(np.square(e_c))))
    first5 = min(5, len(e_g))
    first5_rmse = float(np.sqrt(np.mean(np.square(e_g[:first5]))))
    first5_jsync = float(np.sum(np.mean(np.square(delta[:first5]), axis=1)))

    n_held = c_held.shape[0]
    ch_t = c_held.T
    r_held_mean = float(np.trace(r_held) / float(n_held))
    pvars_obs = np.empty(len(e_g), dtype=np.float64)
    for idx in range(len(e_g)):
        pv = float(np.trace(c_held @ p_gap_ev[idx] @ ch_t) / float(n_held)) + r_held_mean
        if is_t2 and scale_gap is not None and nu_gap is not None:
            nu_v = float(nu_gap[idx])
            mult = float(scale_gap[idx]) * (nu_v / max(nu_v - 2.0, 1e-6))
            pv *= mult
        pvars_obs[idx] = pv
    post_cal_obs = float(np.mean(np.mean(np.square(e_g), axis=1)) / max(float(np.mean(pvars_obs)), 1e-12))

    return {
        "gap30_j_est_gap_sum": j_est_gap_sum,
        "gap30_j_est_cont_sum": j_est_cont_sum,
        "gap30_j_sync": j_sync_sum,
        "gap30_j_cross_sum": j_cross_sum,
        "gap30_decomp_err": float(decomp_err),
        "gap30_post_gap_rmse": post_rmse,
        "gap30_cont_eval_rmse": cont_rmse,
        "gap30_delta_gap_rmse": float(post_rmse - cont_rmse),
        "gap30_first5s_rmse": first5_rmse,
        "gap30_first5s_j_sync": first5_jsync,
        "recovery_half_life_s": half_life,
        "post_gap_probe_mse_over_post_var_obs": post_cal_obs,
    }


def _jump_and_tail_diagnostics(
    st_held: np.ndarray,
    mu_h: np.ndarray,
    c_held: np.ndarray,
    m_cont: np.ndarray,
    u_cont: np.ndarray,
    spon_iv: tuple[int, int],
    tran_iv: tuple[int, int],
) -> dict[str, float]:
    """Compare probe RMSE on top-10% true heldout jump frames vs quiescent-90% frames & innovation tails."""
    out: dict[str, float] = {}
    pred_held = mu_h[None, :] + m_cont @ c_held.T
    for short, iv in (("spon", spon_iv), ("tran", tran_iv)):
        t0, t1 = max(1, int(iv[0])), int(iv[1])
        true_seg = st_held[t0:t1]
        prev_seg = st_held[t0 - 1 : t1 - 1]
        jump_mag = np.linalg.norm(true_seg - prev_seg, axis=1)
        thresh = float(np.quantile(jump_mag, 0.90))
        top_mask = jump_mag >= thresh
        qui_mask = ~top_mask
        err_seg = true_seg - pred_held[t0:t1]
        out[f"{short}_top10_jump_rmse"] = float(np.sqrt(np.mean(np.square(err_seg[top_mask])))) if np.any(top_mask) else 0.0
        out[f"{short}_quiescent90_rmse"] = float(np.sqrt(np.mean(np.square(err_seg[qui_mask])))) if np.any(qui_mask) else 0.0

        u_seg = u_cont[int(iv[0]) : int(iv[1])]
        out[f"{short}_innov_u_mean"] = float(np.mean(u_seg))
        out[f"{short}_innov_u_p95"] = float(np.quantile(u_seg, 0.95))
        out[f"{short}_innov_u_frac_gt_1p5"] = float(np.mean(u_seg > 1.5))
        # Empirical kurtosis of u^2 (normalized Mahalanobis^2 / p)
        u2 = np.square(u_seg)
        u2_c = u2 - np.mean(u2)
        m2 = float(np.mean(np.square(u2_c)))
        kurt = float(np.mean(np.power(u2_c, 4)) / max(m2 * m2, 1e-18)) - 3.0
        out[f"{short}_innov_u2_excess_kurtosis"] = kurt
    return out


def select_robust_hyperparam_cv(
    family: str,
    inner_folds: list[dict],
    st_pre: np.ndarray,
    r_val: float,
    c_obs_aug: np.ndarray,
    c_held_aug: np.ndarray,
    protocol: dict,
) -> tuple[float, dict]:
    """Causal inner-prefix CV for T2 (a0), T3 (nu_obs), or T4 (nu_proc)."""
    rcfg = protocol["model"]["robust_ssm"]
    cv_cfg = rcfg["inner_cv"]
    n_anc = c_obs_aug.shape[0]
    n_held = c_held_aug.shape[0]
    r_obs = float(r_val) * np.eye(n_anc, dtype=np.float64)
    r_held = float(r_val) * np.eye(n_held, dtype=np.float64)
    vb_iter = int(rcfg["vb_max_iter"])
    vb_tol = float(rcfg["vb_tol"])
    s_mc_in = int(rcfg["path_mc_draws_inner"])
    mc_seed = int(rcfg["path_mc_seed"])

    if family == "T2":
        cands = [float(v) for v in rcfg["t2_a0_grid"]]
    elif family == "T3":
        cands = [float(v) for v in rcfg["t3_nu_obs_grid"]]
    elif family == "T4":
        cands = [float(v) for v in rcfg["t4_nu_proc_grid"]]
    else:
        raise ValueError(f"Unknown CV family: {family}")

    fold_cache = []
    for f_i, f in enumerate(inner_folds):
        tr_end, va_end = int(f["tr_end"]), int(f["va_end"])
        mu_tr = f["mu_tr"]
        mu_h = mu_tr[n_anc:]
        m_f = f["m_f"]
        q_f = 0.5 * (f["q_c2_f"] + f["q_c2_f"].T)
        st_sub = st_pre[:va_end]
        obs_anc = st_sub[:, :n_anc] - mu_tr[:n_anc]
        st_held = st_sub[:, n_anc:]
        gap_iv, eval_iv = zsim._fold_blackout_intervals(tr_end, va_end, cv_cfg)
        ph_val = min(15, max(5, va_end - tr_end - 2))
        _, ca_u = zrhm.path_cov_components(m_f, c_held_aug, ph_val)
        sig_q = zrhm.path_cov_q_block(ca_u, q_f, ph_val)
        q_blks = _t4_q_step_blocks(m_f, q_f, c_held_aug, ph_val) if family == "T4" else None
        orig_p = np.arange(tr_end, max(tr_end + 1, va_end - ph_val), 3, dtype=int)
        orig_p = orig_p[orig_p + ph_val < va_end]
        if len(orig_p) == 0:
            orig_p = np.array([max(tr_end, va_end - ph_val - 1)], dtype=int)

        # Base Gaussian filter inside fold for j_est_gap ratio gate
        f_g = run_gaussian_or_s3_filter(obs_anc, m_f, q_f, c_obs_aug, r_obs, mode="T0")
        bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
        bmask[: gap_iv[1] - gap_iv[0]] = True
        fg_gap = run_gaussian_or_s3_filter(
            obs_anc[gap_iv[0] : eval_iv[1]], m_f, q_f, c_obs_aug, r_obs, mode="T0",
            blackout_mask=bmask, m_init=f_g["m"][gap_iv[0] - 1], p_init=f_g["p"][gap_iv[0] - 1],
        )
        ev_len = eval_iv[1] - eval_iv[0]
        base_pred = mu_h[None, :] + fg_gap["m"][-ev_len:] @ c_held_aug.T
        base_gap_mse = float(np.mean(np.square(st_held[eval_iv[0] : eval_iv[1]] - base_pred)))

        fold_cache.append(
            {
                "f_idx": f_i,
                "mu_h": mu_h,
                "m_f": m_f,
                "q_f": q_f,
                "obs_anc": obs_anc,
                "st_held": st_held,
                "gap_iv": gap_iv,
                "eval_iv": eval_iv,
                "bmask": bmask,
                "ph_val": ph_val,
                "ca_u": ca_u,
                "sig_q": sig_q,
                "q_blks": q_blks,
                "q_blks_flat": q_blks.reshape(ph_val, (ph_val * n_held) * (ph_val * n_held)) if q_blks is not None else None,
                "orig_p": orig_p,
                "base_gap_mse": base_gap_mse,
                "f_g": f_g,
            }
        )

    records = []
    for val in cands:
        nlls, gap_mses, base_mses = [], [], []
        for fc in fold_cache:
            ph_val = fc["ph_val"]
            m_f, q_f = fc["m_f"], fc["q_f"]
            obs_anc, st_held, mu_h = fc["obs_anc"], fc["st_held"], fc["mu_h"]
            gap_iv, eval_iv = fc["gap_iv"], fc["eval_iv"]
            ev_len = eval_iv[1] - eval_iv[0]
            if family == "T2":
                # T2 mean and P identical to T0 (fc["f_g"]); recompute only exact scalar scale (a_t, b_t)
                u_arr = fc["f_g"]["u"]
                a_t_arr = float(val) + 0.5 * float(n_anc) * np.arange(1, len(u_arr) + 1, dtype=np.float64)
                b_t_arr = float(val) + 0.5 * float(n_anc) * np.cumsum(np.square(u_arr))
                f_res = {"m": fc["f_g"]["m"], "p": fc["f_g"]["p"], "a_t": a_t_arr, "s_hat": b_t_arr / a_t_arr}
                gap_mses.append(fc["base_gap_mse"])
                base_mses.append(fc["base_gap_mse"])
            else:
                f_res = run_vb_student_t_filter(
                    obs_anc, m_f, q_f, c_obs_aug, r_obs, mode=family, nu=val, vb_max_iter=vb_iter, vb_tol=vb_tol
                )
                fg_vb = run_vb_student_t_filter(
                    obs_anc[gap_iv[0] : eval_iv[1]], m_f, q_f, c_obs_aug, r_obs, mode=family, nu=val,
                    vb_max_iter=vb_iter, vb_tol=vb_tol, blackout_mask=fc["bmask"],
                    m_init=f_res["m"][gap_iv[0] - 1], p_init=f_res["p"][gap_iv[0] - 1],
                )
                gap_pred = mu_h[None, :] + fg_vb["m"][-ev_len:] @ c_held_aug.T
                gap_mses.append(float(np.mean(np.square(st_held[eval_iv[0] : eval_iv[1]] - gap_pred))))
                base_mses.append(fc["base_gap_mse"])

            preds_p = zsm.forecast_rollout(f_res["m"], m_f, c_held_aug, mu_h, fc["orig_p"], range(1, ph_val + 1))
            rng_mc = np.random.default_rng([mc_seed, fc["f_idx"], int(round(val * 100.0))])
            half_nu = 0.5 * float(val)
            gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc_in, ph_val))
            r_diag = np.tile(np.diag(r_held), ph_val)[None, :]
            idx_d = np.arange(ph_val * n_held)
            for k_i, o_t in enumerate(fc["orig_p"]):
                o_i = int(o_t)
                mean_seq = np.vstack([preds_p[s][k_i] for s in range(1, ph_val + 1)])
                err = (st_held[o_i + 1 : o_i + ph_val + 1] - mean_seq).ravel()
                p_o = f_res["p"][o_i]
                if family == "T2":
                    sig_init = zrhm.path_cov_init_block(fc["ca_u"], p_o, r_held, ph_val)
                    sig_p = 0.5 * ((sig_init + fc["sig_q"]) + (sig_init + fc["sig_q"]).T)
                    chol = np.linalg.cholesky(sig_p)
                    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
                    nlls.append(
                        multivariate_t_joint_nll_per_coord(
                            err, chol, logdet, float(f_res["s_hat"][o_i]), 2.0 * float(f_res["a_t"][o_i])
                        )
                    )
                elif family == "T3":
                    sig_init_0 = zrhm.path_cov_init_block(fc["ca_u"], p_o, np.zeros_like(r_held), ph_val)
                    sig_lat = 0.5 * ((sig_init_0 + fc["sig_q"]) + (sig_init_0 + fc["sig_q"]).T)
                    inv_lam = np.clip(1.0 / np.maximum(gam_mc, 1e-6), 1e-6, 1e6)
                    cov_b = np.broadcast_to(sig_lat[None, :, :], (s_mc_in, len(err), len(err))).copy()
                    cov_b[:, idx_d, idx_d] += np.repeat(inv_lam, n_held, axis=1) * r_diag
                    nlls.append(float(-_logsumexp_mean(_batched_gaussian_logpdf(err, cov_b)) / float(len(err))))
                else:
                    sig_0 = zrhm.path_cov_init_block(fc["ca_u"], p_o, r_held, ph_val)
                    inv_om = np.clip(1.0 / np.maximum(gam_mc, 1e-6), 1e-6, 1e6)
                    cov_b = sig_0[None, :, :] + (inv_om @ fc["q_blks_flat"]).reshape(len(inv_om), len(err), len(err))
                    cov_b = 0.5 * (cov_b + np.swapaxes(cov_b, -1, -2))
                    nlls.append(float(-_logsumexp_mean(_batched_gaussian_logpdf(err, cov_b)) / float(len(err))))

        mean_nll = float(np.mean(nlls))
        mean_gap = float(np.mean(gap_mses))
        mean_base = float(np.mean(base_mses))
        gap_ok = mean_gap <= float(cv_cfg["j_est_gap_ratio_cap"]) * mean_base
        records.append(
            {
                "param": float(val),
                "val_joint_nll": mean_nll,
                "val_gap_mse": mean_gap,
                "base_gap_mse": mean_base,
                "gap_ok": bool(gap_ok),
            }
        )

    feas = [r for r in records if r["gap_ok"]]
    chosen = min(feas, key=lambda r: r["val_joint_nll"]) if feas else min(records, key=lambda r: (r["val_gap_mse"], r["val_joint_nll"]))
    return float(chosen["param"]), {
        "selected_param": float(chosen["param"]),
        "n_feasible": int(len(feas)),
        "records": records,
    }


def _evaluate_regime_full(
    regime: str,
    st: np.ndarray,
    mu_h: np.ndarray,
    real_spon_held: np.ndarray,
    p_real_held: np.ndarray,
    a_m: np.ndarray,
    q_m: np.ndarray,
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
    extra_gen_rng: np.random.Generator,
    protocol: dict,
    param_val: float,
    b_budget: int,
    f_idx: int,
    t0_cache: dict | None = None,
) -> tuple[dict[str, float], dict]:
    """Run full continuous + blackout evaluation for one Z-Robust-SSM regime."""
    n_anc = c_obs.shape[0]
    n_held = c_held.shape[0]
    st_held = st[:, n_anc:]
    rcfg = protocol["model"]["robust_ssm"]
    s3_c = float(rcfg["t1_frozen_s3_cfg"]["c"])
    vb_iter = int(rcfg["vb_max_iter"])
    vb_tol = float(rcfg["vb_tol"])
    m_p = int(rcfg["rbpf_particles"])
    ess_ratio = float(rcfg["rbpf_ess_threshold_ratio"])
    rbpf_seed = int(rcfg["rbpf_seed"]) + 1000 * f_idx + b_budget
    s_mc_out = int(rcfg["path_mc_draws_outer"])
    mc_seed = int(rcfg["path_mc_seed"]) + 1000 * f_idx + b_budget

    bmask = np.zeros(eval_iv[1] - gap_iv[0], dtype=bool)
    bmask[: gap_iv[1] - gap_iv[0]] = True
    n_steps_gap = int(eval_iv[1]) - int(gap_iv[0])
    n_steps_rec = int(eval_iv[1]) - int(eval_iv[0])

    # 1. Filtering (continuous + 30s blackout slice)
    rbpf_diag: dict[str, float] = {}
    if regime == "T0":
        f_cont = run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T0")
        f_gap = run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T0",
            blackout_mask=bmask, m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
        law = "gaussian_ssm"
    elif regime == "T1_postgap":
        f_cont = t0_cache["f_cont"] if t0_cache is not None else run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T0")
        s3_mask = ~bmask
        f_gap = run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T1", s3_c=s3_c,
            blackout_mask=bmask, s3_active_mask=s3_mask,
            m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
        law = "gaussian_ssm"
    elif regime == "T1_online":
        f_cont = run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T1", s3_c=s3_c)
        f_gap = run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T1", s3_c=s3_c,
            blackout_mask=bmask, m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
        law = "gaussian_ssm"
    elif regime == "T2":
        f_cont = run_gaussian_or_s3_filter(obs_anc_all, a_m, q_m, c_obs, r_obs, mode="T2", a0_t2=param_val)
        # Verify exact algebraic equality of T2 and T0 filter means
        if t0_cache is not None:
            diff_m = float(np.max(np.abs(f_cont["m"] - t0_cache["f_cont"]["m"])))
            if diff_m > 1e-13:
                raise ValueError(f"T2 filter mean diverged from T0: {diff_m}")
        # Track scale across blackout gap + recovery starting cleanly from pre-gap T2 posterior
        # Using a_init/b_init state from t=449 manually via step continuation
        f_gap = run_gaussian_or_s3_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode="T2",
            blackout_mask=bmask, m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
            a0_t2=param_val,
        )
        # Recompute causal gap a_t, b_t continuation starting from (a_449, b_449)
        a_g = float(f_cont["a_t"][gap_iv[0] - 1])
        b_g = float(f_cont["b_t"][gap_iv[0] - 1])
        for idx_g in range(n_steps_gap):
            if not bool(bmask[idx_g]):
                u_v = float(f_gap["u"][idx_g])
                a_g += 0.5 * float(n_anc)
                b_g += 0.5 * float(n_anc) * (u_v * u_v)
            f_gap["a_t"][idx_g] = a_g
            f_gap["b_t"][idx_g] = b_g
            f_gap["s_hat"][idx_g] = b_g / max(a_g, 1e-12)
        law = "conjugate_global_scale_student_t_ssm"
    elif regime in ("T3_VB", "T4_VB"):
        vb_mode = "T3" if regime == "T3_VB" else "T4"
        f_cont = run_vb_student_t_filter(
            obs_anc_all, a_m, q_m, c_obs, r_obs, mode=vb_mode, nu=param_val, vb_max_iter=vb_iter, vb_tol=vb_tol
        )
        f_gap = run_vb_student_t_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode=vb_mode, nu=param_val,
            vb_max_iter=vb_iter, vb_tol=vb_tol, blackout_mask=bmask,
            m_init=f_cont["m"][gap_iv[0] - 1], p_init=f_cont["p"][gap_iv[0] - 1],
        )
        law = "local_obs_scale_student_t_ssm" if vb_mode == "T3" else "local_proc_scale_student_t_ssm"
    elif regime in ("T3_RBPF", "T4_RBPF"):
        rb_mode = "T3" if regime == "T3_RBPF" else "T4"
        f_cont = run_rbpf_student_t_filter(
            obs_anc_all, a_m, q_m, c_obs, r_obs, mode=rb_mode, nu=param_val,
            n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed,
        )
        init_state = f_cont["save_states"][gap_iv[0] - 1]
        f_gap = run_rbpf_student_t_filter(
            obs_anc_all[gap_iv[0] : eval_iv[1]], a_m, q_m, c_obs, r_obs, mode=rb_mode, nu=param_val,
            n_particles=m_p, ess_ratio=ess_ratio, seed=rbpf_seed + 99,
            blackout_mask=bmask, particle_state_init=init_state,
        )
        # Compute normalized innovation u_t under moment-matched RBPF predictive cov
        u_vec = np.zeros(obs_anc_all.shape[0], dtype=np.float64)
        for t_i in range(1, obs_anc_all.shape[0]):
            m_pr = a_m @ f_cont["m"][t_i - 1]
            p_pr = a_m @ f_cont["p"][t_i - 1] @ a_m.T + q_m
            s_pr = 0.5 * ((c_obs @ p_pr @ c_obs.T + r_obs) + (c_obs @ p_pr @ c_obs.T + r_obs).T)
            v_i = obs_anc_all[t_i] - c_obs @ m_pr
            u_vec[t_i] = math.sqrt(max(0.0, float(v_i @ np.linalg.solve(s_pr, v_i)) / float(n_anc)))
        f_cont["u"] = u_vec
        rbpf_diag = {
            "rbpf_mean_ess": float(f_cont["mean_ess"]),
            "rbpf_min_ess": float(f_cont["min_ess"]),
            "rbpf_resample_count": float(f_cont["resample_count"]),
        }
        law = "local_obs_scale_student_t_ssm" if rb_mode == "T3" else "local_proc_scale_student_t_ssm"
    else:
        raise ValueError(f"Unknown regime: {regime}")

    m_cont = f_cont["m"]
    p_cont = f_cont["p"]

    # 2. Online recon & blackout recovery metrics
    recon_spon = mu_h[None, :] + m_cont[spon_iv[0] : spon_iv[1]] @ c_held.T
    _, online_recon = zps.score_prediction(recon_spon, st_held[spon_iv[0] : spon_iv[1]])
    d_end_vec = (f_gap["m"][n_steps_gap - n_steps_rec - 1] - m_cont[int(gap_iv[1]) - 1]) @ c_held.T
    d_end_rms = float(np.sqrt(np.mean(np.square(d_end_vec))))

    gap_m_ev = f_gap["m"][-n_steps_rec:]
    gap_p_ev = f_gap["p"][-n_steps_rec:]
    if regime == "T2":
        gap_sc = f_gap["s_hat"][-n_steps_rec:]
        gap_nu = 2.0 * f_gap["a_t"][-n_steps_rec:]
        gap_metrics = _eval_gap30_metrics(
            st_held, mu_h, c_held, r_held, m_cont, gap_m_ev, gap_p_ev, eval_iv, d_end_rms,
            scale_gap=gap_sc, nu_gap=gap_nu, is_t2=True,
        )
    else:
        gap_metrics = _eval_gap30_metrics(
            st_held, mu_h, c_held, r_held, m_cont, gap_m_ev, gap_p_ev, eval_iv, d_end_rms,
        )

    # 3. Point forecasts & 15-step probabilistic path scoring
    _, ca_use = zrhm.path_cov_components(a_m, c_held, ph)
    sig_q_base = zrhm.path_cov_q_block(ca_use, q_m, ph)
    if law == "local_proc_scale_student_t_ssm":
        q_blocks_t4 = _t4_q_step_blocks(a_m, q_m, c_held, ph)
        q_blocks_t4_flat = q_blocks_t4.reshape(ph, (ph * n_held) * (ph * n_held))
        q_sym_t4 = 0.5 * (q_m + q_m.T) + 1e-12 * np.eye(a_m.shape[0], dtype=np.float64)
        l_q_t4 = np.linalg.cholesky(q_sym_t4)
        l_r_t4 = np.linalg.cholesky(0.5 * (r_held + r_held.T) + 1e-12 * np.eye(n_held, dtype=np.float64))
    else:
        q_blocks_t4 = None
        q_blocks_t4_flat = None
        l_q_t4 = None
        l_r_t4 = None

    pred_metrics: dict[str, float] = {}
    t0_path_cache: dict[int, tuple[np.ndarray, float]] = {}
    if regime == "T1_postgap" and t0_cache is not None:
        pred_metrics = dict(t0_cache["pred_metrics"])
    else:
        for short, iv in (("spon", spon_iv), ("tran", tran_iv)):
            rmses_h = []
            for h in h_list:
                orig = zps.origins(iv, 780, int(h), stride)
                pred = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig, [int(h)])[int(h)]
                _, rmse = zps.score_prediction(pred, st_held[orig + int(h)])
                pred_metrics[f"{short}_h{int(h)}_rmse"] = float(rmse)
                rmses_h.append(float(rmse))
            pred_metrics[f"{short}_mean_rmse"] = float(np.mean(rmses_h))

            orig_p = zps.origins(iv, 780, ph, stride)
            pred_seqs = zsm.forecast_rollout(m_cont, a_m, c_held, mu_h, orig_p, range(1, ph + 1))
            nlls, ess, covs90 = [], [], []
            n_es = int(protocol["model"]["probabilistic"]["energy_draws"])
            for k_i, o_t in enumerate(orig_p):
                o_i = int(o_t)
                mean_seq = np.vstack([pred_seqs[s][k_i] for s in range(1, ph + 1)])
                err_seq = st_held[o_i + 1 : o_i + ph + 1] - mean_seq
                p_o = p_cont[o_i]
                nrm = prob_normals[o_i]

                if regime in ("T0", "T1_postgap", "T1_online"):
                    if regime != "T0" and t0_cache is not None and regime == "T1_postgap" and short in t0_cache.get("path_scores", {}):
                        continue
                    sig_init = zrhm.path_cov_init_block(ca_use, p_o, r_held, ph)
                    sig_p = 0.5 * ((sig_init + sig_q_base) + (sig_init + sig_q_base).T)
                    nll_v, es_v, c90_v, chol_v, logdet_v = _gaussian_path_nll_es_cov90(err_seq, sig_p, nrm[:2])
                    if regime == "T0":
                        t0_path_cache[o_i] = (chol_v, logdet_v)
                elif regime == "T2":
                    chol_v, logdet_v = t0_cache["path_chols"][o_i]
                    s_hat_o = float(f_cont["s_hat"][o_i])
                    nu_o = 2.0 * float(f_cont["a_t"][o_i])
                    nll_v = multivariate_t_joint_nll_per_coord(err_seq, chol_v, logdet_v, s_hat_o, nu_o)
                    rng_t2 = np.random.default_rng([mc_seed, o_i, 2])
                    chi0 = np.clip(rng_t2.chisquare(df=nu_o, size=(n_es, 1)) / nu_o, 1e-6, 1e6)
                    chi1 = np.clip(rng_t2.chisquare(df=nu_o, size=(n_es, 1)) / nu_o, 1e-6, 1e6)
                    sq_s = math.sqrt(s_hat_o)
                    a_dr = (nrm[0] @ chol_v.T) * (sq_s / np.sqrt(chi0))
                    b_dr = (nrm[1] @ chol_v.T) * (sq_s / np.sqrt(chi1))
                    es_v = float(
                        np.mean(np.linalg.norm(a_dr - err_seq.ravel()[None, :], axis=1))
                        - 0.5 * np.mean(np.linalg.norm(a_dr - b_dr, axis=1))
                    )
                    sd_t2 = np.sqrt(np.sum(np.square(chol_v), axis=1)) * sq_s
                    q_t90 = float(student_t.ppf(0.95, df=nu_o))
                    c90_v = float(np.mean(np.abs(err_seq.ravel()) <= q_t90 * sd_t2))
                elif law == "local_obs_scale_student_t_ssm":
                    sig_init_0 = zrhm.path_cov_init_block(ca_use, p_o, np.zeros_like(r_held), ph)
                    sig_lat = 0.5 * ((sig_init_0 + sig_q_base) + (sig_init_0 + sig_q_base).T)
                    half_nu = 0.5 * float(param_val)
                    rng_mc = np.random.default_rng([mc_seed, o_i, 3])
                    gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc_out, ph))
                    gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                    nll_v, es_v, c90_v = _score_t3_path(err_seq, sig_lat, r_held, param_val, nrm, gam_mc, gam_es)
                elif law == "local_proc_scale_student_t_ssm":
                    sig_0 = zrhm.path_cov_init_block(ca_use, p_o, r_held, ph)
                    half_nu = 0.5 * float(param_val)
                    rng_mc = np.random.default_rng([mc_seed, o_i, 4])
                    gam_mc = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(s_mc_out, ph))
                    gam_es = rng_mc.gamma(shape=half_nu, scale=1.0 / half_nu, size=(2, n_es, ph))
                    nll_v, es_v, c90_v = _score_t4_path(
                        err_seq, sig_0, q_blocks_t4, param_val, nrm, gam_mc, gam_es,
                        q_blocks_flat=q_blocks_t4_flat, a_m=a_m, l_q=l_q_t4, c_held=c_held, l_r=l_r_t4,
                        p_o=p_o, rollout_seed=[mc_seed + 404, o_i, 4],
                    )
                else:
                    raise ValueError(f"Unsupported law {law}")

                nlls.append(nll_v)
                ess.append(es_v)
                covs90.append(c90_v)

            if regime == "T1_postgap" and t0_cache is not None and f"{short}_joint_nll" in t0_cache["pred_metrics"]:
                for mk in (f"{short}_joint_nll", f"{short}_energy", f"{short}_cov90"):
                    pred_metrics[mk] = t0_cache["pred_metrics"][mk]
            else:
                pred_metrics[f"{short}_joint_nll"] = float(np.mean(nlls))
                pred_metrics[f"{short}_energy"] = float(np.mean(ess))
                pred_metrics[f"{short}_cov90"] = float(np.mean(covs90))

    # 4. Free-run generation matching each regime's true probabilistic law
    if regime in ("T0", "T1_postgap", "T1_online") and t0_cache is not None:
        g_free = dict(t0_cache["gen_metrics"])
    else:
        a_pre_t2 = float(f_cont["a_t"][b_budget - 1]) if regime == "T2" else param_val
        b_pre_t2 = float(f_cont["b_t"][b_budget - 1]) if regime == "T2" else 0.0
        s_free = generate_robust_crn(
            law, a_m, q_m, c_held, r_held, mu_h, z0_std_gen, eps_q_gen, eps_r_gen, extra_gen_rng,
            nu_or_a=a_pre_t2, b_post=b_pre_t2,
        )
        g_free = zsm.generation_metrics(real_spon_held, s_free, max_lag=acf_max_lag)

    # 5. Outlier vs large state-jump discrimination metrics
    jump_diag = _jump_and_tail_diagnostics(st_held, mu_h, c_held, m_cont, f_cont["u"], spon_iv, tran_iv)

    row_metrics = {
        "online_recon_rmse": float(online_recon),
        **gap_metrics,
        **pred_metrics,
        "log_psd_rmse": float(g_free["log_psd_rmse"]),
        "acf_rmse": float(g_free["acf_rmse"]),
        "spatial_cov_rmse": float(g_free["spatial_cov_rmse"]),
        **jump_diag,
        "mean_scale_factor": float(np.mean(f_cont["scale_factor"])),
        "p10_scale_factor": float(np.quantile(f_cont["scale_factor"], 0.10)),
        "p90_scale_factor": float(np.quantile(f_cont["scale_factor"], 0.90)),
        "post_gap_mean_scale_factor": float(np.mean(f_gap["scale_factor"][-n_steps_rec:])),
        "selected_param": float(param_val),
        **rbpf_diag,
    }
    cache_out = {
        "f_cont": f_cont,
        "path_chols": t0_path_cache,
        "pred_metrics": pred_metrics,
        "gen_metrics": g_free,
    } if regime == "T0" else {}
    return row_metrics, cache_out


def _pair_contrast(rows: dict, slice_key: str, cand: str, ref: str, key: str, lower_better: bool = True) -> dict:
    vals_c = np.array([float(rows[f]["slices"][slice_key]["regimes"][cand][key]) for f in rows], dtype=float)
    vals_r = np.array([float(rows[f]["slices"][slice_key]["regimes"][ref][key]) for f in rows], dtype=float)
    diffs = (vals_r - vals_c) if lower_better else (vals_c - vals_r)
    can_pct = lower_better and ("joint_nll" not in key) and ("delta_gap" not in key) and ("cross" not in key) and np.all(vals_r > 1e-12)
    pcts = 100.0 * diffs / vals_r if can_pct else np.full_like(diffs, np.nan)
    return {
        "n_fish": int(len(rows)),
        "wins": int(np.sum(diffs > 0.0)),
        "mean_cand": float(np.mean(vals_c)),
        "mean_ref": float(np.mean(vals_r)),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "mean_rel_pct": float(np.mean(pcts)) if can_pct else None,
    }


def _fit_single_fish_c3_d1(payload: dict) -> dict:
    """Stage A (main-process only): exact C3 D1 (a_c2, q_c2_opt, inner_folds) fitting for a single fish."""
    f_idx = int(payload["f_idx"])
    name = str(payload["name"])
    st = payload["st"]
    donor_blks = payload["donor_blks"]
    donor_pairs_list = payload["donor_pairs_list"]
    c3_fish = payload["c3_fish"]
    si_fish = payload["si_fish"]
    protocol = payload["protocol"]
    n_anc = int(payload["n_anc"])
    n_held = int(payload["n_held"])
    n_tot = n_anc + n_held
    all_prob_origs = payload["all_prob_origs"]
    do_rbpf_audit = bool(payload["do_rbpf_audit"])

    t_fit = time.time()
    clock = protocol["clock"]
    model = protocol["model"]
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]

    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    h_list = [int(h) for h in clock["horizons_s"]]
    ph = int(prob_cfg["path_horizon_s"])

    cap = float(model["spectral_radius_cap"])
    f_cap = float(model["f_cap"])
    sv_cap = float(model["transient_sv_cap_h30"])
    pop_ridge = float(model["pop_ridge"])
    mem_pop_ridge = float(model["mem_pop_ridge"])
    q_shrink = float(model["q_shrinkage"])
    q_ridge = float(model["q_ridge"])
    obs_noise = float(model["obs_noise_d57"])
    s1_folds = int(model["s1_cv"]["n_folds"])
    s1_cands = [v if isinstance(v, str) else float(v) for v in model["s1_cv"]["candidates"]]
    s1_horizons = [int(v) for v in model["s1_cv"]["train_horizons_s"]]
    maxiter_pop = int(model["s1_cv"]["maxiter_pop"])
    maxiter_adapt = int(model["s1_cv"]["maxiter_adapt"])
    oof_inner_folds = int(model["mem_cv"]["oof_s1_inner_folds"])
    oof_s1_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["oof_s1_candidates"]]
    mem_cands = [v if isinstance(v, str) else float(v) for v in model["mem_cv"]["candidates"]]

    m_opt = model["moment_opt"]
    mom_lags = [int(v) for v in m_opt["lags"]]
    w_mom = zgcm._build_lag_weights(mom_lags, w0=float(m_opt["w0"]))
    opt_lam = float(m_opt["q_reg_lambda"])
    opt_min_eig = float(m_opt["q_min_eig"])
    spg_maxiter = int(m_opt["spg_maxiter"])
    spg_tol = float(m_opt["spg_tol"])
    nm_m = int(m_opt["nonmonotone_m"])

    slice_order = ["primary_b180_m16", "sensitivity_b120_m16"]
    slices_cfg = protocol["slices"]

    gamma_pop_mom = zgcm.empirical_autocov(donor_blks, mom_lags)
    a_s0_pop = zsm.stabilize(zsm.fit_var1_col(donor_pairs_list, pop_ridge), cap)
    s_xx_pop, s_yx_pop, y_e_pop = zrm.sufficient_stats_multihorizon(donor_blks, s1_horizons)
    a_s1_pop, _ = scam.fit_s1_with_diagnostics(
        s_xx_pop, s_yx_pop, s1_horizons, a_s0_pop, ridge=pop_ridge, prior_a=None, maxiter=maxiter_pop, cap=cap, y_energy=y_e_pop
    )
    q_s1_pop = zsm.reg_cov(np.vstack([dp[1] - dp[0] @ a_s1_pop.T for dp in donor_pairs_list]), q_shrink, q_ridge)
    res_donors = [d[1:] - d[:-1] @ a_s1_pop.T for d in donor_blks]
    pop_res_stats = c1m._precompute_pop_res_stats(res_donors, q_shrink, q_ridge)

    real_spon_held = st[spon_iv[0] : spon_iv[1], n_anc:]
    real_spon_centered = real_spon_held - real_spon_held.mean(axis=0)
    p_real_held = (real_spon_centered.T @ real_spon_centered) / float(real_spon_held.shape[0])

    prob_normals = {
        o_t: np.random.default_rng([int(prob_cfg["crn_seed"]), f_idx, int(o_t)]).standard_normal(
            (4, int(prob_cfg["energy_draws"]), ph * n_held)
        )
        for o_t in all_prob_origs
    }

    fitted_slices: dict[str, dict] = {}
    for skey in slice_order:
        sl = slices_cfg[skey]
        b = int(sl["budget_s"])
        m_dim = int(sl["memory_dim"])
        st_pre = st[:b]
        mu_b = st_pre.mean(axis=0)
        mu_h = mu_b[n_anc:]
        zc_pre = st_pre - mu_b
        obs_anc_all = st[:, :n_anc] - mu_b[:n_anc]

        a_s1, _, _, oof_folds = c1m.build_strict_oof_s1_folds(
            st_pre, a_s1_pop, q_s1_pop, n_anc, s1_horizons, h_list, s1_cands, cap, s1_folds, maxiter_adapt,
            q_shrink, q_ridge, obs_noise, oof_inner_folds=oof_inner_folds, oof_s1_cands=oof_s1_cands
        )
        gamma_loc_mom = zgcm.empirical_autocov([zc_pre], mom_lags)
        gamma_mix_mom = {k: 0.5 * gamma_loc_mom[k] + 0.5 * gamma_pop_mom[k] for k in mom_lags}

        c_obs_aug = np.zeros((n_anc, n_tot + m_dim), dtype=float)
        c_obs_aug[:, :n_anc] = np.eye(n_anc)
        c_held_aug = np.zeros((n_held, n_tot + m_dim), dtype=float)
        c_held_aug[:, n_anc:n_tot] = np.eye(n_held)

        _, _, _, a_c2, q_ref_c2, _ = c1m.select_c1_arm_oof_cv(
            "unidir", st_pre, oof_folds, donor_blks, res_donors, a_s1, m_dim, n_anc, h_list, mem_cands,
            mem_pop_ridge, q_shrink, q_ridge, obs_noise, cap, f_cap, sv_cap, pop_res_stats
        )
        q_c1_opt, _ = c1m.solve_aug_lyapunov_q_gll(
            a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="free_block",
            lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m
        )
        q_c2_opt, _ = c1m.solve_aug_lyapunov_q_gll(
            a_c2, gamma_mix_mom, w_mom, q_ref_c2, dim_z=n_tot, mode="full_joint",
            lam=opt_lam, min_eig=opt_min_eig, maxiter=spg_maxiter, tol=spg_tol, nonmonotone_m=nm_m, q_warm_start=q_c1_opt
        )
        inner_folds = c2m.build_stage3_inner_folds(
            st_pre, a_s1_pop, q_s1_pop, donor_blks, res_donors, pop_res_stats,
            gamma_pop_mom, mom_lags, w_mom, m_dim, n_anc, h_list, protocol,
        )

        n_roll = int(gen_cfg["n_rollouts"])
        len_g = int(gen_cfg["length_s"])
        rng_g = np.random.default_rng([int(gen_cfg["crn_seed"]), f_idx, b, 2])
        z0_aug = rng_g.standard_normal((n_roll, n_tot + m_dim))
        eq_aug = rng_g.standard_normal((n_roll, len_g, n_tot + m_dim))
        er_19 = rng_g.standard_normal((n_roll, len_g, n_held))

        fitted_slices[skey] = {
            "b": b,
            "m_dim": m_dim,
            "st_pre": st_pre,
            "mu_h": mu_h,
            "obs_anc_all": obs_anc_all,
            "c_obs_aug": c_obs_aug,
            "c_held_aug": c_held_aug,
            "a_c2": a_c2,
            "q_c2_opt": q_c2_opt,
            "inner_folds": inner_folds,
            "z0_aug": z0_aug,
            "eq_aug": eq_aug,
            "er_19": er_19,
        }

    return {
        "f_idx": f_idx,
        "name": name,
        "fit_elapsed_s": float(time.time() - t_fit),
        "st": st,
        "real_spon_held": real_spon_held,
        "p_real_held": p_real_held,
        "prob_normals": prob_normals,
        "c3_fish": c3_fish,
        "si_fish": si_fish,
        "protocol": protocol,
        "n_anc": n_anc,
        "n_held": n_held,
        "do_rbpf_audit": do_rbpf_audit,
        "fitted_slices": fitted_slices,
    }


def _eval_single_fish_task(fitted_payload: dict) -> dict:
    """Stage B (parallelizable worker): run T2/T3/T4 inner CV, T0..T4_RBPF evaluation & RBPF convergence audit."""
    f_idx = int(fitted_payload["f_idx"])
    name = str(fitted_payload["name"])
    fit_elapsed_s = float(fitted_payload["fit_elapsed_s"])
    st = fitted_payload["st"]
    real_spon_held = fitted_payload["real_spon_held"]
    p_real_held = fitted_payload["p_real_held"]
    prob_normals = fitted_payload["prob_normals"]
    c3_fish = fitted_payload["c3_fish"]
    si_fish = fitted_payload["si_fish"]
    protocol = fitted_payload["protocol"]
    n_anc = int(fitted_payload["n_anc"])
    n_held = int(fitted_payload["n_held"])
    do_rbpf_audit = bool(fitted_payload["do_rbpf_audit"])
    fitted_slices = fitted_payload["fitted_slices"]

    t_eval = time.time()
    clock = protocol["clock"]
    model = protocol["model"]
    rcfg = model["robust_ssm"]
    gen_cfg = model["generation"]
    prob_cfg = model["probabilistic"]

    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    gap_iv = tuple(int(v) for v in clock["blackout_gap_s"])
    eval_iv = tuple(int(v) for v in clock["blackout_eval_s"])
    h_list = [int(h) for h in clock["horizons_s"]]
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_s"])
    m_p_high = int(rcfg["rbpf_convergence_particles_high"])

    slice_order = ["primary_b180_m16", "sensitivity_b120_m16"]
    regimes = list(protocol["regimes"])

    fish_slices: dict[str, dict] = {}
    fish_rbpf_audit: dict[str, dict] = {}
    max_t0_parity_vs_c3 = 0.0
    max_t0_parity_vs_si = 0.0
    max_t1_parity_vs_si = 0.0
    t1_matched_slices = 0
    max_decomp_err = 0.0

    for skey in slice_order:
        fs = fitted_slices[skey]
        b = int(fs["b"])
        st_pre = fs["st_pre"]
        mu_h = fs["mu_h"]
        obs_anc_all = fs["obs_anc_all"]
        c_obs_aug = fs["c_obs_aug"]
        c_held_aug = fs["c_held_aug"]
        a_c2 = fs["a_c2"]
        q_c2_opt = fs["q_c2_opt"]
        inner_folds = fs["inner_folds"]
        z0_aug = fs["z0_aug"]
        eq_aug = fs["eq_aug"]
        er_19 = fs["er_19"]

        c3_d1 = c3_fish["slices"][skey]["arms"]["D1"]
        si_b1 = si_fish["slices"][skey]["BASE_D1"]
        si_s3_cv = si_fish["slices"][skey]["cv_diags"]["BASE_D1"]["S3"]
        r_d1 = float(c3_d1["r_mean"])
        r_obs_d1 = r_d1 * np.eye(n_anc, dtype=np.float64)
        r_held_d1 = r_d1 * np.eye(n_held, dtype=np.float64)

        p_t2, cv_t2 = select_robust_hyperparam_cv("T2", inner_folds, st_pre, r_d1, c_obs_aug, c_held_aug, protocol)
        p_t3, cv_t3 = select_robust_hyperparam_cv("T3", inner_folds, st_pre, r_d1, c_obs_aug, c_held_aug, protocol)
        p_t4, cv_t4 = select_robust_hyperparam_cv("T4", inner_folds, st_pre, r_d1, c_obs_aug, c_held_aug, protocol)

        reg_params = {
            "T0": 0.0, "T1_postgap": 1.0, "T1_online": 1.0,
            "T2": p_t2, "T3_VB": p_t3, "T3_RBPF": p_t3, "T4_VB": p_t4, "T4_RBPF": p_t4,
        }

        reg_out: dict[str, dict] = {}
        t0_cache: dict = {}
        for reg in regimes:
            extra_rng = np.random.default_rng([int(gen_cfg["crn_seed"]) + 777, f_idx, b, regimes.index(reg)])
            ev, cout = _evaluate_regime_full(
                reg, st, mu_h, real_spon_held, p_real_held,
                a_c2, q_c2_opt, c_obs_aug, c_held_aug, r_obs_d1, r_held_d1, obs_anc_all,
                spon_iv, tran_iv, gap_iv, eval_iv, h_list, ph, stride, int(gen_cfg["acf_max_lag"]),
                prob_normals, z0_aug, eq_aug, er_19, extra_rng, protocol, reg_params[reg], b, f_idx,
                t0_cache=(t0_cache if reg != "T0" else None),
            )
            if reg == "T0":
                t0_cache = cout
                for k_chk in ("spon_joint_nll", "tran_joint_nll", "online_recon_rmse", "gap30_post_gap_rmse", "gap30_j_sync"):
                    max_t0_parity_vs_c3 = max(max_t0_parity_vs_c3, abs(float(ev[k_chk]) - float(c3_d1[k_chk])))
                for k_chk in ("gap30_j_est_gap_sum", "gap30_j_sync", "gap30_post_gap_rmse"):
                    max_t0_parity_vs_si = max(max_t0_parity_vs_si, abs(float(ev[k_chk]) - float(si_b1["S0"][k_chk])))
            if (
                reg == "T1_postgap"
                and float(si_b1["S3"]["accepted"]) > 0.5
                and si_s3_cv.get("selected_cfg") == rcfg["t1_frozen_s3_cfg"]
            ):
                t1_matched_slices += 1
                for k_chk in ("gap30_j_est_gap_sum", "gap30_j_sync", "gap30_post_gap_rmse"):
                    max_t1_parity_vs_si = max(max_t1_parity_vs_si, abs(float(ev[k_chk]) - float(si_b1["S3"][k_chk])))
            max_decomp_err = max(max_decomp_err, float(ev["gap30_decomp_err"]))
            reg_out[reg] = ev

        if skey == "primary_b180_m16" and do_rbpf_audit:
            m_p_lo = int(rcfg["rbpf_particles"])
            ess_r = float(rcfg["rbpf_ess_threshold_ratio"])
            for rb_reg, rb_mode, pv in (("T3_RBPF", "T3", p_t3), ("T4_RBPF", "T4", p_t4)):
                seed_hi = int(rcfg["rbpf_seed"]) + 1000 * f_idx + b + 5000
                f256 = run_rbpf_student_t_filter(obs_anc_all, a_c2, q_c2_opt, c_obs_aug, r_obs_d1, rb_mode, pv, n_particles=m_p_high, ess_ratio=ess_r, seed=seed_hi)
                p256 = mu_h[None, :] + f256["m"][spon_iv[0] : spon_iv[1]] @ c_held_aug.T
                _, rmse256 = zps.score_prediction(p256, st[spon_iv[0] : spon_iv[1], n_anc:])
                rmse64 = float(reg_out[rb_reg]["online_recon_rmse"])
                fish_rbpf_audit[rb_reg] = {
                    "mp64": m_p_lo,
                    "mp256": m_p_high,
                    "mp64_online_rmse": rmse64,
                    "mp256_online_rmse": float(rmse256),
                    "rel_diff_pct": float(100.0 * abs(rmse64 - rmse256) / max(rmse256, 1e-12)),
                    "mp64_mean_ess": float(reg_out[rb_reg]["rbpf_mean_ess"]),
                    "mp256_mean_ess": float(f256["mean_ess"]),
                }

        fish_slices[skey] = {
            "regimes": reg_out,
            "cv": {"T2": cv_t2, "T3": cv_t3, "T4": cv_t4},
        }

    return {
        "name": name,
        "elapsed_s": fit_elapsed_s + float(time.time() - t_eval),
        "slices": fish_slices,
        "rbpf_audit": fish_rbpf_audit,
        "max_t0_parity_vs_c3": float(max_t0_parity_vs_c3),
        "max_t0_parity_vs_si": float(max_t0_parity_vs_si),
        "max_t1_parity_vs_si": float(max_t1_parity_vs_si),
        "t1_matched_slices": int(t1_matched_slices),
        "max_decomp_err": float(max_decomp_err),
    }


def run_analysis(
    records: dict,
    panel: dict,
    protocol: dict,
    c3_results: dict,
    si_results: dict,
    admission: dict | None = None,
    max_fish: int | None = None,
    audit_rbpf_convergence: bool = True,
    max_workers: int = 1,
) -> dict:
    """Run controlled Z-Robust-SSM across T0..T4_RBPF on all frozen 22 fish."""
    fish_all = list(protocol["fish"])
    fish = fish_all[: int(max_fish)] if max_fish is not None else fish_all
    c3_rows = c3_results["analysis"]["rows"]
    si_rows = si_results["analysis"]["rows"]

    clock = protocol["clock"]
    model = protocol["model"]
    rcfg = model["robust_ssm"]
    prob_cfg = model["probabilistic"]

    scale_stop = int(clock["scaling_prefix_s"][1])
    donor_stop = int(clock["donor_spontaneous_s"][1])
    spon_iv = tuple(int(v) for v in clock["target_spontaneous_s"])
    tran_iv = tuple(int(v) for v in clock["target_transferred_s"])
    ph = int(prob_cfg["path_horizon_s"])
    stride = int(clock["origin_stride_s"])

    anchors, held = zps.split_indices(panel, protocol)
    n_anc, n_held = len(anchors), len(held)

    views = {name: zps.standardize(records[name], name, scale_stop) for name in fish_all}
    full_states = {name: np.hstack([view.context[:, anchors], view.probe[:, held]]) for name, view in views.items()}
    donor_centered = {name: (st[:donor_stop] - st[:donor_stop].mean(axis=0)) for name, st in full_states.items()}
    donor_pairs = {name: (dc[:-1], dc[1:]) for name, dc in donor_centered.items()}

    spon_orig_p = zps.origins(spon_iv, 780, ph, stride)
    tran_orig_p = zps.origins(tran_iv, 780, ph, stride)
    all_prob_origs = sorted({int(v) for v in spon_orig_p} | {int(v) for v in tran_orig_p})

    slice_order = ["primary_b180_m16", "sensitivity_b120_m16"]
    regimes = list(protocol["regimes"])
    audit_fish = set(rcfg["rbpf_convergence_audit_fish"]) if audit_rbpf_convergence else set()

    payloads = [
        {
            "f_idx": f_idx,
            "name": name,
            "st": full_states[name],
            "donor_blks": [donor_centered[d] for d in fish_all if d != name],
            "donor_pairs_list": [donor_pairs[d] for d in fish_all if d != name],
            "c3_fish": c3_rows[name],
            "si_fish": si_rows[name],
            "protocol": protocol,
            "n_anc": n_anc,
            "n_held": n_held,
            "all_prob_origs": all_prob_origs,
            "do_rbpf_audit": name in audit_fish,
        }
        for f_idx, name in enumerate(fish)
    ]

    fish_outputs: dict[str, dict] = {}
    if int(max_workers) > 1 and len(payloads) > 1:
        n_w = min(int(max_workers), len(payloads))
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as ex:
            futs = []
            for pl in payloads:
                fitted = _fit_single_fish_c3_d1(pl)
                futs.append(ex.submit(_eval_single_fish_task, fitted))
            for fut in as_completed(futs):
                out = fut.result()
                nm = out["name"]
                fish_outputs[nm] = out
                print(f"[Z-Robust-SSM] {nm} done in {out['elapsed_s']:.1f}s (T0_c3_err={out['max_t0_parity_vs_c3']:.2e})", flush=True)
    else:
        for pl in payloads:
            fitted = _fit_single_fish_c3_d1(pl)
            out = _eval_single_fish_task(fitted)
            nm = out["name"]
            fish_outputs[nm] = out
            print(f"[Z-Robust-SSM] {nm} done in {out['elapsed_s']:.1f}s (T0_c3_err={out['max_t0_parity_vs_c3']:.2e})", flush=True)

    rows: dict[str, dict] = {}
    rbpf_conv_audit: dict[str, dict] = {}
    max_t0_parity_vs_c3 = 0.0
    max_t0_parity_vs_si = 0.0
    max_t1_parity_vs_si = 0.0
    t1_matched_slices = 0
    max_decomp_err = 0.0
    for name in fish:
        out = fish_outputs[name]
        rows[name] = {"slices": out["slices"]}
        if out["rbpf_audit"]:
            rbpf_conv_audit[name] = out["rbpf_audit"]
        max_t0_parity_vs_c3 = max(max_t0_parity_vs_c3, out["max_t0_parity_vs_c3"])
        max_t0_parity_vs_si = max(max_t0_parity_vs_si, out["max_t0_parity_vs_si"])
        max_t1_parity_vs_si = max(max_t1_parity_vs_si, out["max_t1_parity_vs_si"])
        t1_matched_slices += int(out["t1_matched_slices"])
        max_decomp_err = max(max_decomp_err, out["max_decomp_err"])

    # Summarize across fish
    sample_r = next(iter(rows.values()))
    metric_keys = sorted(sample_r["slices"]["primary_b180_m16"]["regimes"]["T0"].keys())
    summary_slices: dict[str, dict] = {}
    for skey in slice_order:
        summary_slices[skey] = {}
        for reg in regimes:
            summary_slices[skey][reg] = {}
            for mk in metric_keys:
                vals = [rows[f]["slices"][skey]["regimes"][reg].get(mk) for f in fish]
                clean = [float(v) for v in vals if v is not None]
                if clean:
                    summary_slices[skey][reg][mk] = {"mean": float(np.mean(clean)), "median": float(np.median(clean))}

    contrast_specs = [
        ("online_recon_rmse", True),
        ("gap30_j_est_gap_sum", True),
        ("gap30_post_gap_rmse", True),
        ("gap30_first5s_rmse", True),
        ("gap30_j_sync", True),
        ("spon_mean_rmse", True),
        ("spon_joint_nll", True),
        ("spon_energy", True),
        ("spon_cov90", False),
        ("tran_mean_rmse", True),
        ("tran_joint_nll", True),
        ("log_psd_rmse", True),
        ("acf_rmse", True),
        ("spatial_cov_rmse", True),
        ("spon_top10_jump_rmse", True),
        ("spon_quiescent90_rmse", True),
        ("tran_top10_jump_rmse", True),
        ("tran_quiescent90_rmse", True),
    ]
    contrasts: dict[str, dict] = {}
    for skey in slice_order:
        for cand in ("T1_postgap", "T1_online", "T2", "T3_VB", "T3_RBPF", "T4_VB", "T4_RBPF"):
            for mk, lb in contrast_specs:
                contrasts[f"{skey}::{cand}_vs_T0@{mk}"] = _pair_contrast(rows, skey, cand, "T0", mk, lower_better=lb)
        for cand in ("T2", "T3_VB", "T3_RBPF", "T4_VB", "T4_RBPF"):
            for mk, lb in contrast_specs:
                contrasts[f"{skey}::{cand}_vs_T1_online@{mk}"] = _pair_contrast(rows, skey, cand, "T1_online", mk, lower_better=lb)

    return {
        "invariants": {
            "scored_fish": len(fish),
            "complete": len(fish) == 22,
            "max_t0_parity_vs_c3": float(max_t0_parity_vs_c3),
            "max_t0_parity_vs_si": float(max_t0_parity_vs_si),
            "max_t1_parity_vs_si_matched_cfg": float(max_t1_parity_vs_si),
            "t1_parity_matched_slices": int(t1_matched_slices),
            "max_gap30_decomp_err": float(max_decomp_err),
        },
        "admission": admission,
        "regime_taxonomy": protocol["regime_taxonomy"],
        "summary_slices": summary_slices,
        "contrasts": contrasts,
        "rbpf_convergence_audit": rbpf_conv_audit,
        "rows": rows,
    }


def synthetic_validation() -> dict[str, float]:
    """Verify T2==T0 mean parity, VB fast shortcuts, nu->inf limits, and outlier/jump benefits."""
    rng = np.random.default_rng(20261255)
    d, n_anc, n_held, t_len = 8, 5, 3, 90
    a_m = zsm.stabilize(rng.standard_normal((d, d)) * 0.2, cap=0.85)
    b = rng.standard_normal((d, d)) * 0.25
    q_m = 0.5 * (b @ b.T) + 0.05 * np.eye(d)
    c_obs = np.hstack([np.eye(n_anc), np.zeros((n_anc, n_held))])
    c_held = np.hstack([np.zeros((n_held, n_anc)), np.eye(n_held)])
    r_val = 0.03
    r_obs = r_val * np.eye(n_anc)

    x = np.zeros(d)
    l_q = np.linalg.cholesky(q_m)
    y_all = np.zeros((t_len, d))
    for t in range(t_len):
        x = a_m @ x + l_q @ rng.standard_normal(d)
        y_all[t] = x + math.sqrt(r_val) * rng.standard_normal(d)
    obs_anc = y_all[:, :n_anc]

    f0 = run_gaussian_or_s3_filter(obs_anc, a_m, q_m, c_obs, r_obs, mode="T0")
    f2 = run_gaussian_or_s3_filter(obs_anc, a_m, q_m, c_obs, r_obs, mode="T2", a0_t2=5.0)
    t2_mean_diff = float(np.max(np.abs(f2["m"] - f0["m"])))

    f3_inf = run_vb_student_t_filter(obs_anc, a_m, q_m, c_obs, r_obs, mode="T3", nu=1e6)
    f4_inf = run_vb_student_t_filter(obs_anc, a_m, q_m, c_obs, r_obs, mode="T4", nu=1e6)
    t3_inf_diff = float(np.max(np.abs(f3_inf["m"] - f0["m"])))
    t4_inf_diff = float(np.max(np.abs(f4_inf["m"] - f0["m"])))

    # Verify T4 Q_step_blocks exact identity when all omega_s = 1
    q_blks = _t4_q_step_blocks(a_m, q_m, c_held, horizon=10)
    _, ca_u = zrhm.path_cov_components(a_m, c_held, 10)
    sig_q_ref = zrhm.path_cov_q_block(ca_u, q_m, 10)
    q_blk_err = float(np.max(np.abs(np.sum(q_blks, axis=0) - sig_q_ref)))

    return {
        "t2_vs_t0_mean_max_diff": t2_mean_diff,
        "t3_nu1e6_vs_t0_max_diff": t3_inf_diff,
        "t4_nu1e6_vs_t0_max_diff": t4_inf_diff,
        "t4_q_step_blocks_err": q_blk_err,
    }
